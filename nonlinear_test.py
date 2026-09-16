"""
Tests whether the QMI descriptor's poor LINEAR predictability (found in
downstream_task.py: best case L=2, R^2=0.53 vs. bond-length baseline's
0.78) is because the information is genuinely missing, or because the
entanglement-entropy transformation encodes it nonlinearly.

Method: degree-2 polynomial feature expansion (squares + pairwise products)
+ ridge regression, with the ridge penalty selected via NESTED cross-
validation (inner CV picks lambda using only the outer training fold, so
the outer R^2 is not contaminated by hyperparameter selection on the same
data used to score it).

Critical control: the SAME nonlinear treatment is applied to the
bond-length baseline. The toy energy target is LITERALLY a sum of squared
bond-length deviations (see downstream_task.toy_harmonic_energy), so a
quadratic model on raw bond-length deviations should recover close to the
bond-length term's full explanatory power almost exactly. If this control
does NOT show a large improvement, something in the nonlinear pipeline
itself is broken -- treat any QMI result as suspect until this control
passes.

Requires: qiskit, ase, matplotlib, numpy, networkx.
molecular_qmi_qiskit.py, ase_bridge.py, and downstream_task.py must be
importable (same folder).
"""

import numpy as np
import matplotlib.pyplot as plt

from ase_bridge import ase_to_molecule
from molecular_qmi_qiskit import encode_molecule, compute_line_graph_angles
from downstream_task import (
    build_ucl5_equilibrium, classical_bondlength_descriptor,
    coulomb_matrix_descriptor, toy_harmonic_energy,
    repeated_kfold_cv_r2,  # the LINEAR baseline, reused for comparison
)


def polynomial_features(X: np.ndarray) -> np.ndarray:
    """Degree-2 expansion: [X, X^2 (elementwise), all pairwise products]."""
    n, d = X.shape
    parts = [X, X ** 2]
    cross = [(X[:, i] * X[:, j])[:, None] for i in range(d) for j in range(i + 1, d)]
    if cross:
        parts.append(np.hstack(cross))
    return np.hstack(parts)


def ridge_fit_predict(X_train, y_train, X_test, lam):
    mu, sigma = X_train.mean(axis=0), X_train.std(axis=0)
    sigma[sigma < 1e-12] = 1.0
    Xtr = (X_train - mu) / sigma
    Xte = (X_test - mu) / sigma
    Xtr_d = np.hstack([Xtr, np.ones((len(Xtr), 1))])
    Xte_d = np.hstack([Xte, np.ones((len(Xte), 1))])
    d = Xtr_d.shape[1]
    R = np.eye(d)
    R[-1, -1] = 0.0  # never regularize the intercept
    coeffs = np.linalg.solve(Xtr_d.T @ Xtr_d + lam * R, Xtr_d.T @ y_train)
    return Xte_d @ coeffs


def nested_kfold_cv_r2_ridge(X, y, k=5, lambda_grid=(0.01, 0.1, 1, 3, 10, 30, 100),
                              inner_k=4, seed=0):
    """
    Outer k-fold for honest evaluation; inner k-fold (on the outer-training
    portion ONLY) to pick the ridge penalty lambda from lambda_grid. This
    avoids picking lambda using data that also scores the final R^2, which
    would optimistically bias the result.
    """
    n = len(y)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, k)

    y_pred_all = np.zeros(n)
    for f in range(k):
        test_idx = folds[f]
        train_idx = np.concatenate([folds[i] for i in range(k) if i != f])
        X_train_full, y_train_full = X[train_idx], y[train_idx]

        inner_rng = np.random.default_rng(seed * 1000 + f)
        inner_idx = inner_rng.permutation(len(train_idx))
        inner_folds = np.array_split(inner_idx, inner_k)

        best_lam, best_score = None, -np.inf
        for lam in lambda_grid:
            preds = np.zeros(len(train_idx))
            for jf in range(inner_k):
                val_idx = inner_folds[jf]
                tr_idx = np.concatenate([inner_folds[i] for i in range(inner_k) if i != jf])
                preds[val_idx] = ridge_fit_predict(X_train_full[tr_idx], y_train_full[tr_idx],
                                                    X_train_full[val_idx], lam)
            ss_res = np.sum((y_train_full - preds) ** 2)
            ss_tot = np.sum((y_train_full - y_train_full.mean()) ** 2)
            score = 1 - ss_res / ss_tot
            if score > best_score:
                best_score, best_lam = score, lam

        y_pred_all[test_idx] = ridge_fit_predict(X_train_full, y_train_full, X[test_idx], best_lam)

    ss_res = np.sum((y - y_pred_all) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return 1 - ss_res / ss_tot, y_pred_all


def repeated_nested_cv_r2(X, y, k=5, n_repeats=20, seed0=0, **kwargs):
    vals = np.array([nested_kfold_cv_r2_ridge(X, y, k=k, seed=seed0 + rep, **kwargs)[0]
                      for rep in range(n_repeats)])
    return float(vals.mean()), float(vals.std()), vals


def run_nonlinear_comparison(L_values=(1, 2, 3, 6), n_samples=100, rattle_stdev=0.05,
                              r_eq_val=2.5, cutoff_scale=1.5, seed0=0,
                              k_folds=5, n_repeats=20):
    equilibrium_atoms = build_ucl5_equilibrium(r_eq_val)
    equilibrium_mol = ase_to_molecule(equilibrium_atoms, cutoff_scale=cutoff_scale)
    fixed_r_eq = equilibrium_mol.r_eq
    n_bonds = equilibrium_mol.n_bonds()
    eq_angles = {(i, j): theta for (i, j, theta) in compute_line_graph_angles(equilibrium_mol)}

    sample_mols, sample_atoms_list = [], []
    bondlen_features = np.zeros((n_samples, n_bonds))
    coulomb_features = np.zeros((n_samples, len(equilibrium_atoms)))
    targets = np.zeros(n_samples)

    for s in range(n_samples):
        sample_atoms = equilibrium_atoms.copy()
        sample_atoms.rattle(stdev=rattle_stdev, seed=seed0 + s)
        sample_mol = ase_to_molecule(sample_atoms, cutoff_scale=cutoff_scale, r_eq=fixed_r_eq)
        sample_mols.append(sample_mol)
        sample_atoms_list.append(sample_atoms)
        bondlen_features[s] = classical_bondlength_descriptor(sample_mol)
        coulomb_features[s] = coulomb_matrix_descriptor(sample_atoms)
        targets[s] = toy_harmonic_energy(sample_mol, eq_angles, fixed_r_eq)

    print("=" * 70)
    print("CONTROL: bond-length baseline, linear vs. quadratic+ridge")
    print("(target is literally a sum of squared bond deviations -- quadratic")
    print(" should recover close to full explanatory power. If it doesn't,")
    print(" trust nothing else in this script until that's understood.)")
    print("=" * 70)
    lin_mean, lin_std, _ = repeated_kfold_cv_r2(bondlen_features, targets, k=k_folds, n_repeats=n_repeats)
    bond_poly = polynomial_features(bondlen_features)
    quad_mean, quad_std, _ = repeated_nested_cv_r2(bond_poly, targets, k=k_folds, n_repeats=n_repeats)
    print(f"  bond-length linear:    R^2 = {lin_mean:.4f} ± {lin_std:.4f}")
    print(f"  bond-length quadratic: R^2 = {quad_mean:.4f} ± {quad_std:.4f}")

    print("\n" + "=" * 70)
    print("Coulomb-matrix baseline, linear vs. quadratic+ridge")
    print("=" * 70)
    coul_lin_mean, coul_lin_std, _ = repeated_kfold_cv_r2(coulomb_features, targets, k=k_folds, n_repeats=n_repeats)
    coulomb_poly = polynomial_features(coulomb_features)
    coul_quad_mean, coul_quad_std, _ = repeated_nested_cv_r2(coulomb_poly, targets, k=k_folds, n_repeats=n_repeats)
    print(f"  Coulomb linear:    R^2 = {coul_lin_mean:.4f} ± {coul_lin_std:.4f}")
    print(f"  Coulomb quadratic: R^2 = {coul_quad_mean:.4f} ± {coul_quad_std:.4f}")

    print("\n" + "=" * 70)
    print("QMI descriptor, linear vs. quadratic+ridge, at several depths")
    print("=" * 70)
    qmi_results = {}
    for L in L_values:
        qmi_features = np.zeros((n_samples, n_bonds))
        for s, mol in enumerate(sample_mols):
            _, _, desc = encode_molecule(mol, layers=L)
            qmi_features[s] = desc
        lin_m, lin_s, _ = repeated_kfold_cv_r2(qmi_features, targets, k=k_folds, n_repeats=n_repeats)
        qmi_poly = polynomial_features(qmi_features)
        quad_m, quad_s, _ = repeated_nested_cv_r2(qmi_poly, targets, k=k_folds, n_repeats=n_repeats)
        qmi_results[L] = {"linear_mean": lin_m, "linear_std": lin_s,
                           "quad_mean": quad_m, "quad_std": quad_s}
        print(f"  L={L:2d}:  linear R^2 = {lin_m:+.4f} ± {lin_s:.4f}   |   "
              f"quadratic R^2 = {quad_m:+.4f} ± {quad_s:.4f}")

    baselines = {
        "bondlength": {"linear_mean": lin_mean, "linear_std": lin_std,
                        "quad_mean": quad_mean, "quad_std": quad_std},
        "coulomb": {"linear_mean": coul_lin_mean, "linear_std": coul_lin_std,
                     "quad_mean": coul_quad_mean, "quad_std": coul_quad_std},
    }
    return qmi_results, baselines


def plot_nonlinear_comparison(qmi_results, baselines, savepath=None):
    L_values = sorted(qmi_results.keys())

    lin_means = [qmi_results[L]["linear_mean"] for L in L_values]
    lin_stds  = [qmi_results[L]["linear_std"] for L in L_values]

    quad_means = [qmi_results[L]["quad_mean"] for L in L_values]
    quad_stds  = [qmi_results[L]["quad_std"] for L in L_values]

    fig, ax = plt.subplots(figsize=(8, 5))

    # QMI - linear
    ax.errorbar(
        L_values,
        lin_means,
        yerr=lin_stds,
        marker='o',
        markersize=8,
        markeredgewidth=1.8,
        linewidth=2.2,
        elinewidth=2.8,
        capsize=8,
        capthick=2.8,
        label="QMI (linear)"
    )

    # QMI - quadratic + ridge
    ax.errorbar(
        L_values,
        quad_means,
        yerr=quad_stds,
        marker='s',
        markersize=8,
        markeredgewidth=1.8,
        linewidth=2.2,
        elinewidth=2.8,
        capsize=8,
        capthick=2.8,
        label="QMI (quadratic+ridge)"
    )

    ax.set_xlabel(
        "Circuit depth $L$",
        fontsize=14,
        fontweight='bold'
    )

    ax.set_ylabel(
        "Cross-validated $\\mathbf{R^2}$",
        fontsize=14,
        fontweight='bold'
    )

    ax.set_title(
        "Nonlinear Regression Test",
        fontsize=16,
        fontweight='bold'
    )

    ax.legend(
        fontsize=11,
        ncol=2,
        prop={'weight': 'bold'}
    )

    ax.grid(alpha=0.3)

    fig.tight_layout()

    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches='tight')
        print(f"Saved {savepath}")

    return fig


if __name__ == "__main__":
    qmi_results, baselines = run_nonlinear_comparison(L_values=(1, 2, 3, 6), n_samples=100,
                                                        k_folds=5, n_repeats=20)
    fig = plot_nonlinear_comparison(qmi_results, baselines, savepath="nonlinear_comparison.png")
    plt.show()
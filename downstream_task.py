"""
Downstream-task validation for the bond-qubit QMI descriptor.

Everything validated so far (permutation invariance, depth convergence,
sign-sensitivity) establishes that the descriptor is WELL-BEHAVED. It does
NOT establish that it is USEFUL -- i.e. that its features actually predict
anything. This script runs the first real test of that.

IMPORTANT: there is no internet/PySCF access in this environment, so the
target quantity here is a TOY harmonic potential energy,

    E = 0.5*k_r * sum_k (r_k - r_k^eq)^2 + 0.5*k_theta * sum_(i,j) (theta_ij - theta_ij^eq)^2

computed directly and deterministically from each perturbed geometry using
arbitrary force constants (k_r, k_theta below). This is NOT a real quantum-
chemical energy -- it is a smooth, known, geometry-dependent scalar used
ONLY to test whether the descriptor's features carry enough information to
regress a real target at all, before attempting anything with genuine
electronic-structure data. Do not read k_r/k_theta or the resulting energy
scale as physically meaningful.

Two classical baselines are used for a fair comparison:
  - sorted bond-length deviations (same dimensionality as the QMI descriptor)
  - a standard Coulomb matrix (Rupp et al. 2012), sorted eigenvalues as the
    permutation-invariant descriptor -- the standard classical baseline in
    this literature

Model: plain linear regression, k-fold cross-validated (implemented with
plain numpy, no sklearn dependency). If a descriptor can't support even a
linear fit in a small-sample setting, a fancier model is not the right fix
before understanding why.

Requires: qiskit, ase, matplotlib, numpy, networkx.
molecular_qmi_qiskit.py and ase_bridge.py must be importable (same folder).
"""

import numpy as np
import matplotlib.pyplot as plt
from ase import Atoms

from ase_bridge import ase_to_molecule
from molecular_qmi_qiskit import encode_molecule, compute_line_graph_angles

# toy force constants -- ARBITRARY, not physical. Bond stretch made stiffer
# than angle bending, matching the qualitative (not quantitative) trend in
# real force fields, purely so the target isn't dominated by one term only.
K_R = 10.0
K_THETA = 2.0

# atomic numbers, for the classical Coulomb-matrix baseline
Z_U = 92.0
Z_CL = 17.0


def build_ucl5_equilibrium(r_eq_val: float = 2.5) -> Atoms:
    directions = np.array([
        [1, 0, 0], [-1, 0, 0],
        [0, 1, 0], [0, -1, 0],
        [0, 0, 1],
    ], dtype=float)
    positions = [np.zeros(3)] + [d * r_eq_val for d in directions]
    return Atoms(symbols=['U'] + ['Cl'] * 5, positions=positions)


def toy_harmonic_energy(mol, eq_angles: dict, r_eq: dict, k_r=K_R, k_theta=K_THETA) -> float:
    """
    eq_angles: dict {(bond_i,bond_j): equilibrium_angle_radians}, precomputed
    once from the equilibrium geometry and reused for every sample so the
    "spring rest lengths" are fixed, not recomputed per sample.
    """
    bond_term = 0.0
    for k, (a, b) in enumerate(mol.bonds):
        r = np.linalg.norm(mol.positions[b] - mol.positions[a])
        bond_term += (r - r_eq[k]) ** 2

    angle_term = 0.0
    for (i, j, theta) in compute_line_graph_angles(mol):
        theta_eq = eq_angles[(i, j)]
        angle_term += (theta - theta_eq) ** 2

    return 0.5 * k_r * bond_term + 0.5 * k_theta * angle_term


def classical_bondlength_descriptor(mol) -> np.ndarray:
    """Sorted bond-length deviations -- permutation invariant, same
    dimensionality as the QMI descriptor for a direct comparison."""
    devs = np.array([np.linalg.norm(mol.positions[b] - mol.positions[a]) - mol.r_eq[k]
                      for k, (a, b) in enumerate(mol.bonds)])
    return np.sort(devs)


def coulomb_matrix_descriptor(atoms: Atoms) -> np.ndarray:
    """Standard Coulomb matrix (Rupp et al. 2012), sorted eigenvalues as the
    permutation-invariant descriptor. Charges: U=92, Cl=17."""
    positions = atoms.get_positions()
    charges = np.array([Z_U] + [Z_CL] * (len(positions) - 1))
    n = len(positions)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                M[i, j] = 0.5 * charges[i] ** 2.4
            else:
                d = np.linalg.norm(positions[i] - positions[j])
                M[i, j] = charges[i] * charges[j] / d
    return np.sort(np.linalg.eigvalsh(M))


def kfold_cv_r2(X: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 0) -> float:
    """
    Plain-numpy k-fold cross-validated R^2 for linear regression (with
    intercept). Features are standardized using TRAINING-fold statistics
    only (no leakage). Returns R^2 computed over all pooled held-out
    predictions (not averaged per-fold R^2, which is unstable for small
    folds).
    """
    n = len(y)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, k)

    y_pred_all = np.zeros(n)
    for f in range(k):
        test_idx = folds[f]
        train_idx = np.concatenate([folds[i] for i in range(k) if i != f])

        X_train, X_test = X[train_idx], X[test_idx]
        y_train = y[train_idx]

        mu, sigma = X_train.mean(axis=0), X_train.std(axis=0)
        sigma[sigma < 1e-12] = 1.0  # guard against a constant feature column
        X_train_s = (X_train - mu) / sigma
        X_test_s = (X_test - mu) / sigma

        X_train_design = np.hstack([X_train_s, np.ones((len(train_idx), 1))])
        X_test_design = np.hstack([X_test_s, np.ones((len(test_idx), 1))])

        coeffs, _, _, _ = np.linalg.lstsq(X_train_design, y_train, rcond=None)
        y_pred_all[test_idx] = X_test_design @ coeffs

    ss_res = np.sum((y - y_pred_all) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    return r2, y_pred_all


def repeated_kfold_cv_r2(X: np.ndarray, y: np.ndarray, k: int = 5,
                          n_repeats: int = 20, seed0: int = 0):
    """
    Repeats kfold_cv_r2 with n_repeats different random fold assignments
    (different seed each time) and returns (mean_r2, std_r2, all_r2_values).
    A single k-fold split's R^2 can shift noticeably just from which
    samples land in which fold, especially with n=100 and only 5 bonds'
    worth of features -- this quantifies that sampling variance so a
    single-seed R^2 isn't mistaken for a precise estimate.
    """
    r2_values = np.array([kfold_cv_r2(X, y, k=k, seed=seed0 + rep)[0]
                           for rep in range(n_repeats)])
    return float(r2_values.mean()), float(r2_values.std()), r2_values



def run_downstream_task(n_samples: int = 100, rattle_stdev: float = 0.05,
                         L: int = 9, r_eq_val: float = 2.5, cutoff_scale: float = 1.5,
                         seed0: int = 0, k_folds: int = 5):
    equilibrium_atoms = build_ucl5_equilibrium(r_eq_val)
    equilibrium_mol = ase_to_molecule(equilibrium_atoms, cutoff_scale=cutoff_scale)
    fixed_r_eq = equilibrium_mol.r_eq
    n_bonds = equilibrium_mol.n_bonds()

    # freeze equilibrium angles ONCE, reused as the harmonic "rest angles"
    eq_angles = {(i, j): theta for (i, j, theta) in compute_line_graph_angles(equilibrium_mol)}

    qmi_features = np.zeros((n_samples, n_bonds))
    bondlen_features = np.zeros((n_samples, n_bonds))
    coulomb_features = np.zeros((n_samples, len(equilibrium_atoms)))
    targets = np.zeros(n_samples)

    for s in range(n_samples):
        rng = np.random.default_rng(seed0 + s)
        sample_atoms = equilibrium_atoms.copy()
        sample_atoms.rattle(stdev=rattle_stdev, seed=seed0 + s)
        sample_mol = ase_to_molecule(sample_atoms, cutoff_scale=cutoff_scale, r_eq=fixed_r_eq)

        _, _, desc = encode_molecule(sample_mol, layers=L)
        qmi_features[s] = desc
        bondlen_features[s] = classical_bondlength_descriptor(sample_mol)
        coulomb_features[s] = coulomb_matrix_descriptor(sample_atoms)
        targets[s] = toy_harmonic_energy(sample_mol, eq_angles, fixed_r_eq)

    r2_qmi, pred_qmi = kfold_cv_r2(qmi_features, targets, k=k_folds, seed=0)
    r2_bond, pred_bond = kfold_cv_r2(bondlen_features, targets, k=k_folds, seed=0)
    r2_coulomb, pred_coulomb = kfold_cv_r2(coulomb_features, targets, k=k_folds, seed=0)

    print(f"n_samples={n_samples}, L={L}, k_folds={k_folds}")
    print(f"  QMI descriptor        (dim={n_bonds}):  CV R^2 = {r2_qmi:.4f}")
    print(f"  Bond-length baseline  (dim={n_bonds}):  CV R^2 = {r2_bond:.4f}")
    print(f"  Coulomb-matrix baseline (dim={coulomb_features.shape[1]}):  CV R^2 = {r2_coulomb:.4f}")

    return {
        "targets": targets,
        "qmi": {"features": qmi_features, "r2": r2_qmi, "pred": pred_qmi},
        "bondlength": {"features": bondlen_features, "r2": r2_bond, "pred": pred_bond},
        "coulomb": {"features": coulomb_features, "r2": r2_coulomb, "pred": pred_coulomb},
    }


def plot_downstream_results(results, savepath=None):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharex=True, sharey=True)
    targets = results["targets"]
    for ax, key, label in zip(axes, ["qmi", "bondlength", "coulomb"],
                               ["QMI descriptor", "Bond-length baseline", "Coulomb matrix baseline"]):
        pred = results[key]["pred"]
        r2 = results[key]["r2"]
        ax.scatter(targets, pred, s=15, alpha=0.7)
        lims = [min(targets.min(), pred.min()), max(targets.max(), pred.max())]
        ax.plot(lims, lims, 'k--', alpha=0.5, linewidth=1)
        ax.set_xlabel("toy target energy")
        ax.set_title(f"{label}\nCV $R^2$ = {r2:.3f}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("predicted (cross-validated)")
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150)
        print(f"Saved {savepath}")
    return fig


def run_downstream_task_depth_scan(L_values, n_samples: int = 100, rattle_stdev: float = 0.05,
                                    r_eq_val: float = 2.5, cutoff_scale: float = 1.5,
                                    seed0: int = 0, k_folds: int = 5, n_repeats: int = 20):
    """
    Same as run_downstream_task, but scans QMI predictability across several
    depths L, reusing the SAME 100 perturbed samples for every depth (only
    the QMI encoding step is re-run per L; classical baselines and the
    target don't depend on L, so they're computed once). Every R^2 is a
    repeated-k-fold mean +/- std (see repeated_kfold_cv_r2) rather than a
    single arbitrary fold split, since a single split's R^2 can shift
    substantially with n=100 and few features.
    """
    equilibrium_atoms = build_ucl5_equilibrium(r_eq_val)
    equilibrium_mol = ase_to_molecule(equilibrium_atoms, cutoff_scale=cutoff_scale)
    fixed_r_eq = equilibrium_mol.r_eq
    n_bonds = equilibrium_mol.n_bonds()
    eq_angles = {(i, j): theta for (i, j, theta) in compute_line_graph_angles(equilibrium_mol)}

    sample_mols = []
    bondlen_features = np.zeros((n_samples, n_bonds))
    coulomb_features = np.zeros((n_samples, len(equilibrium_atoms)))
    targets = np.zeros(n_samples)

    for s in range(n_samples):
        sample_atoms = equilibrium_atoms.copy()
        sample_atoms.rattle(stdev=rattle_stdev, seed=seed0 + s)
        sample_mol = ase_to_molecule(sample_atoms, cutoff_scale=cutoff_scale, r_eq=fixed_r_eq)
        sample_mols.append(sample_mol)
        bondlen_features[s] = classical_bondlength_descriptor(sample_mol)
        coulomb_features[s] = coulomb_matrix_descriptor(sample_atoms)
        targets[s] = toy_harmonic_energy(sample_mol, eq_angles, fixed_r_eq)

    bond_mean, bond_std, _ = repeated_kfold_cv_r2(bondlen_features, targets, k=k_folds, n_repeats=n_repeats)
    coulomb_mean, coulomb_std, _ = repeated_kfold_cv_r2(coulomb_features, targets, k=k_folds, n_repeats=n_repeats)

    qmi_mean_by_L, qmi_std_by_L = {}, {}
    for L in L_values:
        qmi_features = np.zeros((n_samples, n_bonds))
        for s, mol in enumerate(sample_mols):
            _, _, desc = encode_molecule(mol, layers=L)
            qmi_features[s] = desc
        mean_r2, std_r2, _ = repeated_kfold_cv_r2(qmi_features, targets, k=k_folds, n_repeats=n_repeats)
        qmi_mean_by_L[L] = mean_r2
        qmi_std_by_L[L] = std_r2
        print(f"L={L:2d}:  QMI CV R^2 = {mean_r2:+.4f} ± {std_r2:.4f}  (over {n_repeats} fold splits)")

    print(f"\nBond-length baseline CV R^2 = {bond_mean:.4f} ± {bond_std:.4f}  (does not depend on L)")
    print(f"Coulomb-matrix baseline CV R^2 = {coulomb_mean:.4f} ± {coulomb_std:.4f}  (does not depend on L)")

    return qmi_mean_by_L, qmi_std_by_L, (bond_mean, bond_std), (coulomb_mean, coulomb_std)


def plot_depth_scan_r2(qmi_mean_by_L, qmi_std_by_L, bond_stats, coulomb_stats, savepath=None):
    L_values = sorted(qmi_mean_by_L.keys())
    means = [qmi_mean_by_L[L] for L in L_values]
    stds = [qmi_std_by_L[L] for L in L_values]
    bond_mean, bond_std = bond_stats
    coulomb_mean, coulomb_std = coulomb_stats

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(L_values, means, yerr=stds, marker='o', capsize=3, label="QMI descriptor")

    ax.axhline(bond_mean, color='tab:orange', linestyle='--', label="bond-length baseline")
    ax.fill_between(L_values, bond_mean - bond_std, bond_mean + bond_std,
                     color='tab:orange', alpha=0.15)

    ax.axhline(coulomb_mean, color='tab:green', linestyle=':', label="Coulomb-matrix baseline")
    ax.fill_between(L_values, coulomb_mean - coulomb_std, coulomb_mean + coulomb_std,
                     color='tab:green', alpha=0.15)

    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xlabel("Circuit depth L")
    ax.set_ylabel("Cross-validated $R^2$ (mean ± std over repeated folds)")
    ax.set_title("QMI descriptor predictability vs. depth (toy harmonic energy target)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150)
        print(f"Saved {savepath}")
    return fig


if __name__ == "__main__":
    results = run_downstream_task(n_samples=100, L=9, k_folds=5)
    fig = plot_downstream_results(results, savepath="downstream_task_comparison.png")

    print("\n" + "=" * 60)
    print("Depth scan (repeated CV): is QMI predictability specific to L=9?")
    print("=" * 60)
    qmi_mean_by_L, qmi_std_by_L, bond_stats, coulomb_stats = run_downstream_task_depth_scan(
        L_values=list(range(1, 13)), n_samples=100, k_folds=5, n_repeats=20)
    fig2 = plot_depth_scan_r2(qmi_mean_by_L, qmi_std_by_L, bond_stats, coulomb_stats,
                               savepath="downstream_r2_vs_depth.png")

    plt.show()
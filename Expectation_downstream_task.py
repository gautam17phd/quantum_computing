"""
Reruns the exact same regression comparison as downstream_task.py /
nonlinear_test.py, but using the expectation-value readout
(expectation_descriptor.encode_molecule_expectation) in place of the
entropy-based QMI descriptor. Same circuit, same toy target, same
classical baselines, same nested-CV ridge protocol -- only the quantity
extracted from the final state differs. This is the direct test of
whether entropy was the bottleneck.

Requires: qiskit, ase, matplotlib, numpy, networkx.
molecular_qmi_qiskit.py, ase_bridge.py, downstream_task.py,
expectation_descriptor.py, and nonlinear_test.py must be importable
(same folder).
"""

import numpy as np
import matplotlib.pyplot as plt

from ase_bridge import ase_to_molecule
from molecular_qmi_qiskit import compute_line_graph_angles
from expectation_descriptor import encode_molecule_expectation
from downstream_task import (
    build_ucl5_equilibrium, classical_bondlength_descriptor,
    coulomb_matrix_descriptor, toy_harmonic_energy, repeated_kfold_cv_r2,
)
from nonlinear_test import polynomial_features, repeated_nested_cv_r2


def run_expectation_comparison(L_values=(1, 2, 3, 6, 9), n_samples=100, rattle_stdev=0.05,
                                r_eq_val=2.5, cutoff_scale=1.5, seed0=0,
                                k_folds=5, n_repeats=20):
    equilibrium_atoms = build_ucl5_equilibrium(r_eq_val)
    equilibrium_mol = ase_to_molecule(equilibrium_atoms, cutoff_scale=cutoff_scale)
    fixed_r_eq = equilibrium_mol.r_eq
    n_bonds = equilibrium_mol.n_bonds()
    eq_angles = {(i, j): theta for (i, j, theta) in compute_line_graph_angles(equilibrium_mol)}

    sample_mols = []
    targets = np.zeros(n_samples)
    bondlen_features = np.zeros((n_samples, n_bonds))

    for s in range(n_samples):
        sample_atoms = equilibrium_atoms.copy()
        sample_atoms.rattle(stdev=rattle_stdev, seed=seed0 + s)
        sample_mol = ase_to_molecule(sample_atoms, cutoff_scale=cutoff_scale, r_eq=fixed_r_eq)
        sample_mols.append(sample_mol)
        bondlen_features[s] = classical_bondlength_descriptor(sample_mol)
        targets[s] = toy_harmonic_energy(sample_mol, eq_angles, fixed_r_eq)

    bond_lin_mean, bond_lin_std, _ = repeated_kfold_cv_r2(bondlen_features, targets, k=k_folds, n_repeats=n_repeats)
    bond_poly = polynomial_features(bondlen_features)
    bond_quad_mean, bond_quad_std, _ = repeated_nested_cv_r2(bond_poly, targets, k=k_folds, n_repeats=n_repeats)
    print(f"Bond-length baseline: linear R^2={bond_lin_mean:.4f}±{bond_lin_std:.4f}   "
          f"quadratic R^2={bond_quad_mean:.4f}±{bond_quad_std:.4f}")

    print("\nExpectation-value descriptor, linear vs. quadratic+ridge, by depth:")
    results = {}
    for L in L_values:
        exp_features = np.zeros((n_samples, n_bonds))
        for s, mol in enumerate(sample_mols):
            _, _, desc = encode_molecule_expectation(mol, layers=L)
            exp_features[s] = desc
        lin_m, lin_s, _ = repeated_kfold_cv_r2(exp_features, targets, k=k_folds, n_repeats=n_repeats)
        exp_poly = polynomial_features(exp_features)
        quad_m, quad_s, _ = repeated_nested_cv_r2(exp_poly, targets, k=k_folds, n_repeats=n_repeats)
        results[L] = {"linear_mean": lin_m, "linear_std": lin_s,
                      "quad_mean": quad_m, "quad_std": quad_s}
        print(f"  L={L:2d}:  linear R^2 = {lin_m:+.4f} ± {lin_s:.4f}   |   "
              f"quadratic R^2 = {quad_m:+.4f} ± {quad_s:.4f}")

    baseline = {"linear_mean": bond_lin_mean, "linear_std": bond_lin_std,
                "quad_mean": bond_quad_mean, "quad_std": bond_quad_std}
    return results, baseline


def plot_expectation_comparison(results, baseline, savepath=None):
    L_values = sorted(results.keys())
    lin_means = [results[L]["linear_mean"] for L in L_values]
    lin_stds = [results[L]["linear_std"] for L in L_values]
    quad_means = [results[L]["quad_mean"] for L in L_values]
    quad_stds = [results[L]["quad_std"] for L in L_values]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(L_values, lin_means, yerr=lin_stds, marker='o', capsize=3,
                label="expectation-value descriptor (linear)")
    ax.errorbar(L_values, quad_means, yerr=quad_stds, marker='s', capsize=3,
                label="expectation-value descriptor (quadratic+ridge)")
    ax.axhline(baseline["linear_mean"], color='tab:orange', linestyle='--', alpha=0.7,
               label="bond-length baseline (linear)")
    ax.axhline(baseline["quad_mean"], color='tab:orange', linestyle='--', linewidth=2,
               label="bond-length baseline (quadratic)")
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xlabel("Circuit depth L")
    ax.set_ylabel("Cross-validated $R^2$")
    ax.set_title("Expectation-value readout vs. classical baseline (same target, same circuit)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150)
        print(f"Saved {savepath}")
    return fig


if __name__ == "__main__":
    results, baseline = run_expectation_comparison(L_values=list(range(1, 13)), n_samples=100,
                                                     k_folds=5, n_repeats=20)
    fig = plot_expectation_comparison(results, baseline, savepath="expectation_comparison_full.png")
    plt.show()
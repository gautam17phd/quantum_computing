"""
Extends the existing 2-way entanglement ablation (no_entanglement_downstream_test.py:
full descriptor vs. no-entanglement control) to the full 2x2 design, adding
the two intermediate conditions from entanglement_decomposition.py:
radial+angular (no mixer) and radial+mixer (no angular). All four
conditions are evaluated on the IDENTICAL sample ensemble, so any
difference between them reflects the circuit variant alone.

This directly answers what Section 3.4's existing ablation could not:
whether entanglement's measured benefit comes from the angular RZZ terms,
the CZ mixer, or genuinely requires both together (neither alone
sufficient).

Requires: qiskit, ase, matplotlib, numpy, networkx. molecular_qmi_qiskit.py,
ase_bridge.py, downstream_task.py, expectation_descriptor.py,
no_entanglement_control.py, and entanglement_decomposition.py must be
importable (same folder).
"""

import numpy as np
import matplotlib.pyplot as plt

from ase_bridge import ase_to_molecule
from molecular_qmi_qiskit import compute_line_graph_angles
from expectation_descriptor import encode_molecule_expectation
from no_entanglement_control import encode_molecule_no_entanglement
from entanglement_decomposition import (
    encode_molecule_radial_angular, encode_molecule_radial_mixer,
)
from downstream_task import (
    build_ucl5_equilibrium, classical_bondlength_descriptor,
    toy_harmonic_energy, repeated_kfold_cv_r2,
)


CONDITIONS = {
    "radial-only":    encode_molecule_no_entanglement,
    "radial+angular": encode_molecule_radial_angular,
    "radial+mixer":   encode_molecule_radial_mixer,
    "full":           encode_molecule_expectation,
}


def run_decomposition(L_values, n_samples: int = 100, rattle_stdev: float = 0.05,
                       r_eq_val: float = 2.5, cutoff_scale: float = 1.5,
                       seed0: int = 0, k_folds: int = 5, n_repeats: int = 20):
    """Returns {condition_name: {L: (mean_r2, std_r2)}}, all four conditions
    computed on the exact same sample_mols list."""
    equilibrium_atoms = build_ucl5_equilibrium(r_eq_val)
    equilibrium_mol = ase_to_molecule(equilibrium_atoms, cutoff_scale=cutoff_scale)
    fixed_r_eq = equilibrium_mol.r_eq
    n_bonds = equilibrium_mol.n_bonds()
    eq_angles = {(i, j): theta for (i, j, theta) in compute_line_graph_angles(equilibrium_mol)}

    sample_mols = []
    targets = np.zeros(n_samples)
    for s in range(n_samples):
        sample_atoms = equilibrium_atoms.copy()
        sample_atoms.rattle(stdev=rattle_stdev, seed=seed0 + s)
        sample_mol = ase_to_molecule(sample_atoms, cutoff_scale=cutoff_scale, r_eq=fixed_r_eq)
        sample_mols.append(sample_mol)
        targets[s] = toy_harmonic_energy(sample_mol, eq_angles, fixed_r_eq)

    bondlen_features = np.array([classical_bondlength_descriptor(m) for m in sample_mols])
    bond_mean, bond_std, _ = repeated_kfold_cv_r2(bondlen_features, targets, k=k_folds, n_repeats=n_repeats)
    print(f"Bond-length baseline: R^2 = {bond_mean:.4f} ± {bond_std:.4f}\n")

    results = {name: {} for name in CONDITIONS}
    header = "  ".join(f"{name:>16}" for name in CONDITIONS)
    print(f"{'L':>3}  {header}")
    for L in L_values:
        row_values = {}
        for name, encode_fn in CONDITIONS.items():
            features = np.zeros((n_samples, n_bonds))
            for s, mol in enumerate(sample_mols):
                _, _, desc = encode_fn(mol, layers=L)
                features[s] = desc
            mean_r2, std_r2, _ = repeated_kfold_cv_r2(features, targets, k=k_folds, n_repeats=n_repeats)
            results[name][L] = (mean_r2, std_r2)
            row_values[name] = f"{mean_r2:+.3f}±{std_r2:.3f}"
        row = "  ".join(f"{row_values[name]:>16}" for name in CONDITIONS)
        print(f"{L:>3}  {row}")

    return results, (bond_mean, bond_std)


def plot_decomposition(results, bond_stats, savepath=None):
    bond_mean, bond_std = bond_stats
    L_values = sorted(next(iter(results.values())).keys())

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    colors = {"radial-only": "tab:gray", "radial+angular": "tab:purple",
              "radial+mixer": "tab:red", "full": "tab:blue"}
    markers = {"radial-only": "x", "radial+angular": "^", "radial+mixer": "s", "full": "o"}

    for name, data in results.items():
        means = [data[L][0] for L in L_values]
        stds = [data[L][1] for L in L_values]
        ax.errorbar(L_values, means, yerr=stds, marker=markers[name], capsize=3,
                    color=colors[name], label=name, linewidth=1.5)

    ax.axhline(bond_mean, color='tab:orange', linestyle='--', label='bond-length baseline')
    ax.fill_between(L_values, bond_mean - bond_std, bond_mean + bond_std, color='tab:orange', alpha=0.15)
    ax.axhline(0, color='black', linewidth=0.6)
    ax.set_xlabel("Circuit depth $L$", fontsize=14, fontweight='bold')
    ax.set_ylabel(r"Cross-validated $\mathbf{R^2}$", fontsize=14, fontweight='bold')
    ax.set_title("Entanglement Decomposition", fontsize=14, fontweight='bold')
    ax.set_xticks(L_values)
    ax.legend(fontsize=11, prop={'weight': 'bold'})
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150, bbox_inches='tight')
        print(f"Saved {savepath}")
    return fig


def plot_full_vs_none(results, bond_stats, savepath=None):
    """Same plotting criteria as plot_decomposition (colors, markers, bold
    fonts, legend style, baseline overlay) but restricted to just
    'radial-only' (no entanglement) and 'full' (full entanglement) --
    the original two-condition ablation comparison, drawn with the same
    visual language as the four-condition figure."""
    bond_mean, bond_std = bond_stats
    L_values = sorted(next(iter(results.values())).keys())

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    colors = {"radial-only": "tab:gray", "radial+angular": "tab:purple",
              "radial+mixer": "tab:red", "full": "tab:blue"}
    markers = {"radial-only": "x", "radial+angular": "^", "radial+mixer": "s", "full": "o"}

    for name in ("radial-only", "full"):
        data = results[name]
        means = [data[L][0] for L in L_values]
        stds = [data[L][1] for L in L_values]
        ax.errorbar(L_values, means, yerr=stds, marker=markers[name], capsize=3,
                    color=colors[name], label=name, linewidth=1.5)

    ax.axhline(bond_mean, color='tab:orange', linestyle='--', label='bond-length baseline')
    ax.fill_between(L_values, bond_mean - bond_std, bond_mean + bond_std, color='tab:orange', alpha=0.15)
    ax.axhline(0, color='black', linewidth=0.6)
    ax.set_xlabel("Circuit depth $L$", fontsize=14, fontweight='bold')
    ax.set_ylabel(r"Cross-validated $\mathbf{R^2}$", fontsize=14, fontweight='bold')
    ax.set_title("Full Entanglement vs. No Entanglement", fontsize=14, fontweight='bold')
    ax.set_xticks(L_values)
    ax.legend(fontsize=11, prop={'weight': 'bold'})
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150, bbox_inches='tight')
        print(f"Saved {savepath}")
    return fig


if __name__ == "__main__":
    L_values = list(range(1, 13))
    results, bond_stats = run_decomposition(L_values, n_samples=100, k_folds=5, n_repeats=20)
    fig1 = plot_decomposition(results, bond_stats, savepath="entanglement_decomposition.png")
    fig2 = plot_full_vs_none(results, bond_stats, savepath="full_vs_none.png")
    plt.show()
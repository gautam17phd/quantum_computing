"""
Runs the entropy-based (QMI) readout and the Pauli expectation-value
readout side by side, on the IDENTICAL rattled-sample ensemble, against
the synthetic harmonic target -- the direct source of Table 1's combined
"Entropy R^2" / "Expectation-value R^2" columns, generated in one script
rather than by manually merging downstream_task.py's and
expectation_downstream_test.py's separate outputs.

Both readouts reuse the exact same equilibrium reference, the exact same
n_samples rattled geometries (identical seeds), and the exact same
classical baselines -- only the descriptor extracted from the final
circuit state differs between the two columns.

Requires: qiskit, ase, matplotlib, numpy, networkx. molecular_qmi_qiskit.py,
ase_bridge.py, downstream_task.py, and expectation_descriptor.py must be
importable (same folder).
"""

import numpy as np
import matplotlib.pyplot as plt

from ase_bridge import ase_to_molecule
from molecular_qmi_qiskit import encode_molecule, compute_line_graph_angles
from expectation_descriptor import encode_molecule_expectation
from downstream_task import (
    build_ucl5_equilibrium, classical_bondlength_descriptor,
    coulomb_matrix_descriptor, toy_harmonic_energy, repeated_kfold_cv_r2,
)


def run_both_readouts(L_values, n_samples: int = 100, rattle_stdev: float = 0.05,
                       r_eq_val: float = 2.5, cutoff_scale: float = 1.5,
                       seed0: int = 0, k_folds: int = 5, n_repeats: int = 20):
    """
    Returns (entropy_by_L, expectation_by_L, bond_stats, coulomb_stats),
    where entropy_by_L / expectation_by_L map L -> (mean_r2, std_r2).
    Both readouts are computed on the exact same sample_mols list, so any
    difference between the two columns reflects the readout choice alone,
    not sampling variation.
    """
    equilibrium_atoms = build_ucl5_equilibrium(r_eq_val)
    equilibrium_mol = ase_to_molecule(equilibrium_atoms, cutoff_scale=cutoff_scale)
    fixed_r_eq = equilibrium_mol.r_eq
    n_bonds = equilibrium_mol.n_bonds()
    eq_angles = {(i, j): theta for (i, j, theta) in compute_line_graph_angles(equilibrium_mol)}

    sample_mols = []
    sample_atoms_list = []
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

    bond_mean, bond_std, _ = repeated_kfold_cv_r2(bondlen_features, targets, k=k_folds, n_repeats=n_repeats)
    coulomb_mean, coulomb_std, _ = repeated_kfold_cv_r2(coulomb_features, targets, k=k_folds, n_repeats=n_repeats)
    print(f"Bond-length baseline: R^2 = {bond_mean:.4f} ± {bond_std:.4f}")
    print(f"Coulomb-matrix baseline: R^2 = {coulomb_mean:.4f} ± {coulomb_std:.4f}\n")

    entropy_by_L, expectation_by_L = {}, {}
    print(f"{'L':>3}  {'Entropy R^2':>18}  {'Expectation-value R^2':>22}")
    for L in L_values:
        entropy_features = np.zeros((n_samples, n_bonds))
        expectation_features = np.zeros((n_samples, n_bonds))
        for s, mol in enumerate(sample_mols):
            _, _, d_entropy = encode_molecule(mol, layers=L)
            _, _, d_expectation = encode_molecule_expectation(mol, layers=L)
            entropy_features[s] = d_entropy
            expectation_features[s] = d_expectation

        ent_mean, ent_std, _ = repeated_kfold_cv_r2(entropy_features, targets, k=k_folds, n_repeats=n_repeats)
        exp_mean, exp_std, _ = repeated_kfold_cv_r2(expectation_features, targets, k=k_folds, n_repeats=n_repeats)
        entropy_by_L[L] = (ent_mean, ent_std)
        expectation_by_L[L] = (exp_mean, exp_std)

        print(f"{L:>3}  {ent_mean:+.4f} ± {ent_std:.4f}    {exp_mean:+.4f} ± {exp_std:.4f}")

    return entropy_by_L, expectation_by_L, (bond_mean, bond_std), (coulomb_mean, coulomb_std)


def _draw_readout_panel(ax, data, L_values, bond_stats, coulomb_stats,
                         title=None, quantum_label="Quantum readout"):
    """Shared styling helper -- draws one readout's curve + both classical
    baselines onto a given axis. Used by both the combined two-panel figure
    and the two standalone single-panel figures, so the styling only needs
    to be defined once and can't drift between the combined and individual
    versions."""
    bond_mean, bond_std = bond_stats
    coulomb_mean, coulomb_std = coulomb_stats

    means = [data[L][0] for L in L_values]
    stds = [data[L][1] for L in L_values]

    ax.errorbar(
        L_values, means, yerr=stds,
        marker='o', markersize=8, markeredgewidth=1.8,
        linewidth=2.2, elinewidth=2.8, capsize=8, capthick=2.8,
        label=quantum_label,
    )
    ax.axhline(bond_mean, color='tab:orange', linestyle='--', linewidth=2.2,
               alpha=0.9, label="Bond-length baseline")
    ax.fill_between(L_values, bond_mean - bond_std, bond_mean + bond_std,
                     color='tab:orange', alpha=0.15)
    ax.axhline(coulomb_mean, color='tab:green', linestyle=':', linewidth=2.4,
               alpha=0.9, label="Coulomb-matrix baseline")
    ax.fill_between(L_values, coulomb_mean - coulomb_std, coulomb_mean + coulomb_std,
                     color='tab:green', alpha=0.15)
    ax.axhline(0, color='black', linewidth=1.0)

    ax.set_xlabel("Circuit depth $L$", fontsize=14, fontweight='bold')
    if title:
        ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xticks(L_values)
    ax.grid(alpha=0.25)


def plot_both_readouts(entropy_by_L, expectation_by_L, bond_stats, coulomb_stats, savepath=None):
    """Two-panel figure matching Figure 2's manuscript layout:
    (a) entropy readout, (b) expectation-value readout, both vs. depth,
    with classical baselines overlaid as reference lines/bands.
    """
    L_values = sorted(entropy_by_L.keys())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)

    for ax, data, label in [
        (axes[0], entropy_by_L, "(a) Entanglement-entropy readout"),
        (axes[1], expectation_by_L, "(b) Expectation-value readout"),
    ]:
        _draw_readout_panel(ax, data, L_values, bond_stats, coulomb_stats, title=label)

    axes[0].set_ylabel("Cross-validated $R^2$", fontsize=14, fontweight='bold')

    # Legend inside the right panel, upper-left -- stays clear of the
    # right edge and generally avoids covering the depth-dependent data.
    axes[1].legend(
        loc='upper left', fontsize=9, prop={'weight': 'bold'},
        frameon=True, framealpha=0.9, edgecolor='black',
    )

    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches='tight')
        print(f"Saved {savepath}")
    return fig


def plot_single_readout(data, L_values, bond_stats, coulomb_stats, title, savepath=None):
    """Standalone single-panel version of one readout's curve, same styling
    as the combined figure's panels (via _draw_readout_panel), but as its
    own figure with its own legend -- for saving entropy and
    expectation-value plots as two separate files."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    _draw_readout_panel(ax, data, L_values, bond_stats, coulomb_stats, title=title)
    ax.set_ylabel("Cross-validated $\mathbf{R^2}$", fontsize=14, fontweight='bold')
    ax.legend(
        loc='upper right', fontsize=9, prop={'weight': 'bold'},
        frameon=True, framealpha=0.4, edgecolor='black',
    )
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches='tight')
        print(f"Saved {savepath}")
    return fig


if __name__ == "__main__":
    L_values = list(range(1, 13))
    entropy_by_L, expectation_by_L, bond_stats, coulomb_stats = run_both_readouts(
        L_values, n_samples=100, k_folds=5, n_repeats=20,
    )

    # Combined two-panel figure (as before)
    fig_combined = plot_both_readouts(entropy_by_L, expectation_by_L, bond_stats, coulomb_stats,
                                       savepath="both_readouts_depth_scan.png")

    # Two separate standalone figures, same styling, one per readout
    fig_entropy = plot_single_readout(
        entropy_by_L, L_values, bond_stats, coulomb_stats,
        title="Entanglement-entropy readout",
        savepath="entropy_readout_depth_scan.png",
    )
    fig_expectation = plot_single_readout(
        expectation_by_L, L_values, bond_stats, coulomb_stats,
        title="Expectation-value readout",
        savepath="expectation_readout_depth_scan.png",
    )

    plt.show()
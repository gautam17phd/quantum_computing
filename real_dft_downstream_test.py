"""
Reruns the same regression comparison used throughout this project, but
with REAL PySCF single-point energies as the target, in place of the toy
harmonic energy. ClF5 (chlorine pentafluoride) ONLY -- a real, existing,
square-pyramidal AX5 molecule with the SAME topology as the UCl5 test
system used elsewhere in this project, but closed-shell, all light atoms,
no ECP needed, fast SCF.

This is the exact molecule and method reported in Section 3.5 / Figure 4
of the manuscript. There is deliberately no UCl5 code in this file --
UCl5 is open-shell (5f^1, needs spin=1), requires an ECP, and has real
SCF-convergence risk; none of that has been attempted or verified, and
keeping it out of this file removes any ambiguity about which molecule a
given run corresponds to.

IMPORTANT: I (Claude) do not have PySCF installed in this sandbox (no
network access here), so I have not executed this script myself. Every
number this script has ever produced came from being run in your own
environment -- re-run it there to get the authoritative current numbers
before updating anything in the manuscript.

Requires: pyscf, ase, numpy. ase_bridge.py, ase_pyscf_bridge.py,
expectation_descriptor.py, molecular_qmi_qiskit.py, and downstream_task.py
must be importable (same folder).
"""

import numpy as np
from ase import Atoms

from ase_pyscf_bridge import compute_scf_energy
from ase_bridge import ase_to_molecule
from expectation_descriptor import encode_molecule_expectation
from downstream_task import (
    classical_bondlength_descriptor, coulomb_matrix_descriptor, repeated_kfold_cv_r2,
)


def build_clf5_equilibrium() -> Atoms:
    """
    Approximate square-pyramidal ClF5 geometry (literature-representative,
    NOT a PySCF-optimized minimum). Axial Cl-F ~1.62 A, equatorial Cl-F
    ~1.72 A. Exact values are not critical here: we rattle around this
    point and use PySCF's own energy for whatever geometry results, so
    this only needs to be "reasonable," not a true stationary point.
    For a more rigorous version, geometry-optimize this first (e.g. via
    pyscf's geometric/pyberny interface) and rattle around the true
    minimum instead.
    """
    r_ax = 1.62
    r_eq = 1.72
    directions_eq = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=float)
    positions = [np.zeros(3)]
    positions += [d * r_eq for d in directions_eq]
    positions.append(np.array([0.0, 0.0, r_ax]))
    return Atoms(symbols=['Cl'] + ['F'] * 5, positions=positions)


def run_real_dft_task(n_samples=400, rattle_stdev=0.05, cutoff_scale=1.5,
                       seed0=0, L=2, k_folds=5, n_repeats=20,
                       basis='def2-svp', method='hf'):
    equilibrium_atoms = build_clf5_equilibrium()
    equilibrium_mol = ase_to_molecule(equilibrium_atoms, cutoff_scale=cutoff_scale)
    fixed_r_eq = equilibrium_mol.r_eq
    n_bonds = equilibrium_mol.n_bonds()
    print(f"Detected bonds: {equilibrium_mol.bonds}  (n_bonds={n_bonds})")

    exp_features = np.zeros((n_samples, n_bonds))
    bondlen_features = np.zeros((n_samples, n_bonds))
    coulomb_features = np.zeros((n_samples, len(equilibrium_atoms)))
    targets = np.zeros(n_samples)

    for s in range(n_samples):
        sample_atoms = equilibrium_atoms.copy()
        sample_atoms.rattle(stdev=rattle_stdev, seed=seed0 + s)
        sample_mol = ase_to_molecule(sample_atoms, cutoff_scale=cutoff_scale, r_eq=fixed_r_eq)

        _, _, desc = encode_molecule_expectation(sample_mol, layers=L)
        exp_features[s] = desc
        bondlen_features[s] = classical_bondlength_descriptor(sample_mol)
        coulomb_features[s] = coulomb_matrix_descriptor(sample_atoms)

        # REAL electronic-structure target -- replaces toy_harmonic_energy
        targets[s] = compute_scf_energy(sample_atoms, basis=basis, method=method)
        print(f"  sample {s + 1}/{n_samples}: E = {targets[s]:.6f} Ha")

    exp_mean, exp_std, _ = repeated_kfold_cv_r2(exp_features, targets, k=k_folds, n_repeats=n_repeats)
    bond_mean, bond_std, _ = repeated_kfold_cv_r2(bondlen_features, targets, k=k_folds, n_repeats=n_repeats)
    coulomb_mean, coulomb_std, _ = repeated_kfold_cv_r2(coulomb_features, targets, k=k_folds, n_repeats=n_repeats)

    print(f"\nReal {method.upper()}/{basis} energy target, ClF5, L={L}, n_samples={n_samples}")
    print(f"  Expectation-value descriptor: R^2 = {exp_mean:.4f} ± {exp_std:.4f}")
    print(f"  Bond-length baseline:         R^2 = {bond_mean:.4f} ± {bond_std:.4f}")
    print(f"  Coulomb-matrix baseline:      R^2 = {coulomb_mean:.4f} ± {coulomb_std:.4f}")

    stats = {
        "expectation-value descriptor": (exp_mean, exp_std),
        "bond-length baseline": (bond_mean, bond_std),
        "Coulomb-matrix baseline": (coulomb_mean, coulomb_std),
    }
    return targets, exp_features, bondlen_features, coulomb_features, stats


def plot_real_dft_comparison(stats, L, n_samples, savepath=None):
    """Bar chart matching Figure 4's style in the manuscript: one bar per
    descriptor, error bars, and the R^2 value annotated above each bar."""
    import matplotlib.pyplot as plt

    labels = list(stats.keys())
    wrapped_labels = [name.replace(" ", "\n", 1) for name in labels]
    means = [stats[name][0] for name in labels]
    stds = [stats[name][1] for name in labels]
    colors = ['tab:blue', 'tab:orange', 'tab:green']

    fig, ax = plt.subplots(figsize=(7.5, 5))
    bars = ax.bar(wrapped_labels, means, yerr=stds, capsize=6, color=colors, alpha=0.85,
                   edgecolor='black', linewidth=1.2)

    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2 + + 0.15, bar.get_height() + 0.02,
                f"{mean:.3f}", ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_ylim(0, max(means) + 0.1)
    ax.set_ylabel(r"Cross-validated $\mathbf{R^2}$ (HF/def2-SVP energies)",
                   fontsize=12, fontweight='bold')
    ax.set_title(f"$ClF_5$, $L={L}$, $n={n_samples}$", fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', labelsize=10)
    for label in ax.get_xticklabels():
        label.set_fontweight('bold')
    ax.axhline(0, color='black', linewidth=0.8)
    ax.grid(alpha=0.25, axis='y')
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150, bbox_inches='tight')
        print(f"Saved {savepath}")
    return fig


if __name__ == "__main__":
    n_samples = 1000
    targets, exp_features, bondlen_features, coulomb_features, stats = run_real_dft_task(
        n_samples=n_samples, L=2,
    )
    fig = plot_real_dft_comparison(stats, L=2, n_samples=n_samples, savepath="clf5_real_hf_comparison.png")
    import matplotlib.pyplot as plt
    plt.show()
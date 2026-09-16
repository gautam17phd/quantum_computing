"""
Controlled bond-length sweep: unlike the rattle() ensemble (which perturbs
all ~15 geometric coordinates simultaneously, making any single-coordinate
correlation hard to detect against that confounding noise), this holds
every atom at its exact equilibrium position except ONE ligand, whose bond
length is swept deterministically. No averaging or statistics needed here
-- each point is an exact circuit evaluation, not a noisy sample.

This directly tests whether the descriptor is sensitive to bond length at
all, decoupled from the angular-embedding period-4 aliasing issue found
earlier: bond length only enters through the RADIAL (RY/RX) gates, not the
angular (RZZ) gates, so this sweep isolates a genuinely different part of
the circuit than the depth-scan analysis did.

Two ligands are compared:
  - the axial (+z) ligand: NOT part of any 180-degree pair
  - an equatorial (+x) ligand: part of the (+x,-x) 180-degree pair that
    drives the angular-embedding aliasing

If the descriptor is sensitive to bond length in general, both should show
a real dependence on delta (the radial embedding doesn't care whether the
ligand is axial or equatorial). If only one shows sensitivity, that's a
real, reportable asymmetry in what the descriptor can detect.

Requires: qiskit, ase, matplotlib, numpy, networkx.
molecular_qmi_qiskit.py and ase_bridge.py must be importable (same folder).
"""

import numpy as np
import matplotlib.pyplot as plt
from ase import Atoms

from ase_bridge import ase_to_molecule
from molecular_qmi_qiskit import encode_molecule

# ligand directions, ASE atom index 1..5 corresponds to DIRECTIONS[0..4]
DIRECTIONS = np.array([
    [1, 0, 0], [-1, 0, 0],
    [0, 1, 0], [0, -1, 0],
    [0, 0, 1],
], dtype=float)


def build_single_bond_sweep_atoms(delta: float, ligand_atom_index: int, r_eq_val: float = 2.5) -> Atoms:
    """
    All atoms at exact equilibrium EXCEPT ligand_atom_index (ASE index 1..5),
    whose bond length is set to r_eq_val + delta along its original
    direction -- a pure radial perturbation, no angle changes.
    """
    positions = [np.zeros(3)]
    for k, d in enumerate(DIRECTIONS, start=1):
        r = r_eq_val + delta if k == ligand_atom_index else r_eq_val
        positions.append(d * r)
    return Atoms(symbols=['U'] + ['Cl'] * 5, positions=positions)


def run_bond_sweep(ligand_atom_index: int, deltas, L_values,
                    r_eq_val: float = 2.5, cutoff_scale: float = 1.5):
    """Returns (results, n_bonds). results[L] is an array (len(deltas), n_bonds)."""
    equilibrium_atoms = build_single_bond_sweep_atoms(0.0, ligand_atom_index, r_eq_val)
    equilibrium_mol = ase_to_molecule(equilibrium_atoms, cutoff_scale=cutoff_scale)
    fixed_r_eq = equilibrium_mol.r_eq  # freeze; reuse for every delta so normalization is consistent
    n_bonds = equilibrium_mol.n_bonds()

    results = {L: np.zeros((len(deltas), n_bonds)) for L in L_values}
    for i, delta in enumerate(deltas):
        atoms = build_single_bond_sweep_atoms(delta, ligand_atom_index, r_eq_val)
        mol = ase_to_molecule(atoms, cutoff_scale=cutoff_scale, r_eq=fixed_r_eq)
        for L in L_values:
            _, _, desc = encode_molecule(mol, layers=L)
            results[L][i] = desc

    return results, n_bonds


def plot_sweep(results, deltas, n_bonds, ligand_label, savepath=None):
    L_values = sorted(results.keys())
    fig, axes = plt.subplots(1, len(L_values), figsize=(4 * len(L_values), 4), sharey=False)
    if len(L_values) == 1:
        axes = [axes]
    for ax, L in zip(axes, L_values):
        for eig_idx in range(n_bonds):
            ax.plot(deltas, results[L][:, eig_idx], marker='o', markersize=3,
                    label=f"eig {eig_idx + 1}")
        ax.set_title(f"L={L}")
        ax.set_xlabel("bond-length deviation (Å)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("QMI-matrix eigenvalue")
    axes[-1].legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.02, 1))
    fig.suptitle(f"Controlled bond-length sweep: {ligand_label} ligand")
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150, bbox_inches='tight')
        print(f"Saved {savepath}")
    return fig


def compute_quadratic_fit(results, deltas, n_bonds):
    """
    For each L, fit y = a2*delta^2 + a1*delta + a0 per eigenvalue.
    a2 (curvature) captures the even-order "distance from equilibrium in
    either direction" response seen in the sweep plots -- this is the
    correct sensitivity measure here, since a linear fit through a
    symmetric parabola centered at delta=0 always returns ~0 slope.
    a1 (linear term) captures any genuine asymmetry -- i.e. whether the
    descriptor can tell a stretched bond from a compressed one, not just
    "how far from equilibrium". Returns dict {L: {"a2": array, "a1": array}}.
    """
    L_values = sorted(results.keys())
    fits = {}
    for L in L_values:
        a2 = np.zeros(n_bonds)
        a1 = np.zeros(n_bonds)
        for i in range(n_bonds):
            coeffs = np.polyfit(deltas, results[L][:, i], 2)  # [a2, a1, a0]
            a2[i], a1[i] = coeffs[0], coeffs[1]
        fits[L] = {"a2": a2, "a1": a1}
    return L_values, fits


def curvature_sensitivity(L_values, fits):
    """max |a2| across eigenvalues per L -- the even-order sensitivity metric."""
    return [float(np.max(np.abs(fits[L]["a2"]))) for L in L_values]


def asymmetry_fraction(L_values, fits, delta_max):
    """
    For each L, compare the linear (odd, stretch-vs-compression-sensitive)
    contribution to the quadratic (even) contribution, both evaluated at
    the edge of the sweep range (delta_max). Returns, per L, the fraction
    max(|a1|*delta_max) / (max(|a1|*delta_max) + max(|a2|*delta_max^2))
    across eigenvalues -- 0 means purely even (can't distinguish stretch
    from compression at all), higher values mean more real asymmetry.
    Uses the SAME eigenvalue index for both terms at a given L, not the
    argmax of each separately, so the fraction reflects one coherent
    eigenvalue's behavior rather than mixing two different eigenvalues.
    """
    fractions = []
    for L in L_values:
        a1 = fits[L]["a1"]
        a2 = fits[L]["a2"]
        linear_contrib = np.abs(a1) * delta_max
        quad_contrib = np.abs(a2) * delta_max ** 2
        total = linear_contrib + quad_contrib
        # pick the eigenvalue with the largest total response at this L,
        # then report its linear/(linear+quad) fraction
        idx = int(np.argmax(total))
        denom = total[idx]
        frac = float(linear_contrib[idx] / denom) if denom > 1e-12 else 0.0
        fractions.append(frac)
    return fractions


def plot_sensitivity_comparison(L_values, curv_axial, curv_eq, savepath=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(L_values, curv_axial, marker='o', label="axial (+z), no 180° partner")
    ax.plot(L_values, curv_eq, marker='s', label="equatorial (+x), has 180° partner")
    ax.set_xlabel("Circuit depth L")
    ax.set_ylabel("max |a2|  (curvature, per Å²)")
    ax.set_title("Descriptor curvature-sensitivity to bond length: axial vs. equatorial")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150)
        print(f"Saved {savepath}")
    return fig


def plot_asymmetry_comparison(L_values, asym_axial, asym_eq, savepath=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(L_values, asym_axial, marker='o', label="axial (+z)")
    ax.plot(L_values, asym_eq, marker='s', label="equatorial (+x)")
    ax.set_xlabel("Circuit depth L")
    ax.set_ylabel("linear / (linear + quadratic) contribution at sweep edge")
    ax.set_title("Stretch-vs-compression asymmetry (0 = cannot distinguish sign)")
    ax.set_ylim(-0.02, 1.02)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150)
        print(f"Saved {savepath}")
    return fig


if __name__ == "__main__":
    deltas = np.linspace(-0.2, 0.2, 21)  # Angstrom
    delta_max = float(deltas.max())
    L_detail = [1, 4, 7, 9, 12]
    L_full = list(range(1, 13))

    print("Running axial-ligand (+z) sweep...")
    results_axial_detail, n_bonds = run_bond_sweep(ligand_atom_index=5, deltas=deltas, L_values=L_detail)
    plot_sweep(results_axial_detail, deltas, n_bonds, "axial (+z)", savepath="sweep_axial_detail.png")

    results_axial_full, _ = run_bond_sweep(ligand_atom_index=5, deltas=deltas, L_values=L_full)
    L_values, fits_axial = compute_quadratic_fit(results_axial_full, deltas, n_bonds)
    curv_axial = curvature_sensitivity(L_values, fits_axial)
    asym_axial = asymmetry_fraction(L_values, fits_axial, delta_max)

    print("Running equatorial-ligand (+x) sweep...")
    results_eq_detail, _ = run_bond_sweep(ligand_atom_index=1, deltas=deltas, L_values=L_detail)
    plot_sweep(results_eq_detail, deltas, n_bonds, "equatorial (+x)", savepath="sweep_equatorial_detail.png")

    results_eq_full, _ = run_bond_sweep(ligand_atom_index=1, deltas=deltas, L_values=L_full)
    _, fits_eq = compute_quadratic_fit(results_eq_full, deltas, n_bonds)
    curv_eq = curvature_sensitivity(L_values, fits_eq)
    asym_eq = asymmetry_fraction(L_values, fits_eq, delta_max)

    plot_sensitivity_comparison(L_values, curv_axial, curv_eq, savepath="sensitivity_comparison.png")
    plot_asymmetry_comparison(L_values, asym_axial, asym_eq, savepath="asymmetry_comparison.png")

    print("\nCurvature sensitivity (max |a2|) by depth:")
    print(f"{'L':>3}  {'axial':>10}  {'equatorial':>10}")
    for L, sa, se in zip(L_values, curv_axial, curv_eq):
        print(f"{L:>3}  {sa:>10.4f}  {se:>10.4f}")

    print("\nAsymmetry fraction (0=purely even, 1=purely linear) by depth:")
    print(f"{'L':>3}  {'axial':>10}  {'equatorial':>10}")
    for L, aa, ae in zip(L_values, asym_axial, asym_eq):
        print(f"{L:>3}  {aa:>10.4f}  {ae:>10.4f}")

    plt.show()
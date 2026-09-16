"""
Depth scan for the bond-qubit QMI descriptor on a UCl5-like square-pyramidal
test molecule, extended with two analyses beyond the raw eigenvalue-vs-L scan:

  1. Convergence distance: ||mean(L) - mean(L_max)|| vs. L. Quantifies the
     "plateau" behavior observed empirically (ensemble means for L >~ 7
     settling into a stable band while the noiseless single-point value
     keeps cycling with period 4) instead of eyeballing it from raw numbers.

  2. Correlation with a real structural order parameter: for each L, the
     Pearson correlation between each QMI eigenvalue (across the 50 rattled
     samples) and the axial ligand's bond-length deviation from equilibrium.
     This is the first real test of whether the descriptor still carries
     usable structural information once it reaches the depth-independent
     plateau, versus just being a stable but uninformative number.

IMPORTANT CAVEATS carried over from earlier in this project, still unresolved:
  - n_samples=50 is a reasonable start but is still a fairly small sample for
    a Pearson correlation to be robust -- treat correlation values here as
    indicative, not final; consider bootstrapping or increasing n_samples
    before quoting a specific correlation coefficient anywhere.
  - The axial ligand (index 5 in the atom list) was chosen as the order
    parameter because it's the one bond NOT part of a 180-degree pair, so
    it's the "least aliased" single structural coordinate in this geometry.
    This is one reasonable choice, not the only one -- consider also
    correlating against an equatorial bond's deviation, or against a more
    global order parameter (e.g. total RMSD from equilibrium), since a
    descriptor that only tracks the axial ligand and is blind to equatorial
    perturbations would itself be a limitation worth knowing about.

Requires: qiskit, ase, matplotlib, numpy, networkx.
molecular_qmi_qiskit.py and ase_bridge.py must be importable (same folder).
"""

import numpy as np
import matplotlib.pyplot as plt
from ase import Atoms

from ase_bridge import ase_to_molecule, reorder_atoms
from molecular_qmi_qiskit import encode_molecule


def build_ucl5_equilibrium(r_eq_val: float = 2.5) -> Atoms:
    """Square-pyramidal-like UCl5: ligands at +x,-x,+y,-y,+z (no -z)."""
    directions = np.array([
        [1, 0, 0], [-1, 0, 0],
        [0, 1, 0], [0, -1, 0],
        [0, 0, 1],
    ], dtype=float)
    positions = [np.zeros(3)] + [d * r_eq_val for d in directions]
    return Atoms(symbols=['U'] + ['Cl'] * 5, positions=positions)


def axial_bond_length_deviation(atoms: Atoms, r_eq_val: float, axial_index: int = 5) -> float:
    """Bond-length deviation of the unpaired axial ligand (atom index 5,
    the +z Cl with no -z partner) from its equilibrium value. Used as the
    real structural order parameter for the correlation analysis."""
    center = atoms.positions[0]
    axial = atoms.positions[axial_index]
    return float(np.linalg.norm(axial - center) - r_eq_val)


def run_depth_scan(L_values, n_samples: int = 50, rattle_stdev: float = 0.05,
                    r_eq_val: float = 2.5, cutoff_scale: float = 1.5,
                    seed0: int = 0, axial_index: int = 5):
    """
    Returns (results, n_bonds, order_params) where results[L] holds:
        mean, std                : ensemble stats of the eigenvalue descriptor
        invariance_max_diff      : ligand-swap invariance check for this L
        single_point              : descriptor at the exact equilibrium geometry
        order_param_corr         : per-eigenvalue Pearson r vs. order_params
    order_params is the (n_samples,) array of axial bond-length deviations,
    identical across all L since the same rattle seeds are reused for every
    depth -- this guarantees every L is evaluated on the exact same set of
    perturbed geometries, which is required for the cross-L comparisons here.
    """
    equilibrium_atoms = build_ucl5_equilibrium(r_eq_val)
    equilibrium_mol = ase_to_molecule(equilibrium_atoms, cutoff_scale=cutoff_scale)
    fixed_r_eq = equilibrium_mol.r_eq  # freeze once, reuse for every sample/depth
    n_bonds = equilibrium_mol.n_bonds()
    print(f"Equilibrium bonds detected: {equilibrium_mol.bonds}  (n_bonds={n_bonds})")

    # swap two ligand atom labels -- a pure relabeling test, doesn't require
    # the swapped ligands to be geometrically equivalent
    swap_order = [0, 2, 1, 3, 4, 5]
    swapped_atoms = reorder_atoms(equilibrium_atoms, swap_order)

    # Pre-generate the perturbed geometries ONCE, reused at every depth L,
    # so cross-L comparisons are on identical samples, not independent draws.
    sample_atoms_list = []
    order_params = np.zeros(n_samples)
    for s in range(n_samples):
        a = equilibrium_atoms.copy()
        a.rattle(stdev=rattle_stdev, seed=seed0 + s)
        sample_atoms_list.append(a)
        order_params[s] = axial_bond_length_deviation(a, r_eq_val, axial_index)

    results = {}
    for L in L_values:
        mol = ase_to_molecule(equilibrium_atoms, cutoff_scale=cutoff_scale, r_eq=fixed_r_eq)
        mol_swapped = ase_to_molecule(swapped_atoms, cutoff_scale=cutoff_scale, r_eq=fixed_r_eq)
        _, _, desc = encode_molecule(mol, layers=L)
        _, _, desc_s = encode_molecule(mol_swapped, layers=L)
        invariance_max_diff = float(np.max(np.abs(desc - desc_s)))

        descriptors = np.zeros((n_samples, n_bonds))
        for s, a in enumerate(sample_atoms_list):
            sample_mol = ase_to_molecule(a, cutoff_scale=cutoff_scale, r_eq=fixed_r_eq)
            _, _, d = encode_molecule(sample_mol, layers=L)
            descriptors[s] = d

        mean = descriptors.mean(axis=0)
        std = descriptors.std(axis=0)

        corr = np.zeros(n_bonds)
        for i in range(n_bonds):
            if std[i] > 1e-10:
                corr[i] = np.corrcoef(order_params, descriptors[:, i])[0, 1]

        results[L] = {
            "mean": mean, "std": std,
            "invariance_max_diff": invariance_max_diff,
            "single_point": desc,
            "order_param_corr": corr,
        }

        print(f"\nL={L}  (invariance check max|diff|={invariance_max_diff:.2e})")
        print("  single-point descriptor:", np.round(desc, 5))
        print("  ensemble mean:          ", np.round(mean, 4))
        print("  ensemble std:           ", np.round(std, 4))
        print("  corr vs. axial bond dev:", np.round(corr, 3))

    return results, n_bonds, order_params


def plot_depth_scan(results, n_bonds, title="UCl5 (square pyramidal) depth scan", savepath=None):
    L_values = sorted(results.keys())
    fig, ax = plt.subplots(figsize=(8, 5))
    for eig_idx in range(n_bonds):
        means = [results[L]["mean"][eig_idx] for L in L_values]
        stds = [results[L]["std"][eig_idx] for L in L_values]
        ax.errorbar(L_values, means, yerr=stds, marker='o', capsize=3,
                    label=f"eigenvalue {eig_idx + 1}")
    ax.set_xlabel("Circuit depth L")
    ax.set_ylabel("QMI-matrix eigenvalue (mean ± std, rattled ensemble)")
    ax.set_title(title)
    for x in np.arange(min(L_values) + 3.5, max(L_values), 4):
        ax.axvline(x, color='gray', linestyle=':', alpha=0.4)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150)
        print(f"\nSaved plot to {savepath}")
    return fig


def plot_convergence(results, savepath=None):
    """||mean(L) - mean(L_max)|| vs. L -- quantifies the plateau."""
    L_values = sorted(results.keys())
    reference = results[L_values[-1]]["mean"]
    dists = [float(np.linalg.norm(results[L]["mean"] - reference)) for L in L_values]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(L_values, dists, marker='o')
    ax.set_xlabel("Circuit depth L")
    ax.set_ylabel(f"||mean(L) − mean(L={L_values[-1]})||")
    ax.set_title("Convergence of ensemble-mean descriptor toward its asymptotic value")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150)
        print(f"Saved plot to {savepath}")
    return fig, dists


def plot_correlation(results, n_bonds, savepath=None):
    """Per-eigenvalue Pearson correlation with the axial bond-length
    deviation order parameter, vs. depth L."""
    L_values = sorted(results.keys())
    fig, ax = plt.subplots(figsize=(8, 5))
    for eig_idx in range(n_bonds):
        vals = [results[L]["order_param_corr"][eig_idx] for L in L_values]
        ax.plot(L_values, vals, marker='o', label=f"eigenvalue {eig_idx + 1}")
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xlabel("Circuit depth L")
    ax.set_ylabel("Pearson r vs. axial bond-length deviation")
    ax.set_title("Descriptor sensitivity to a real structural order parameter")
    ax.set_ylim(-1.05, 1.05)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150)
        print(f"Saved plot to {savepath}")
    return fig


if __name__ == "__main__":
    L_values = list(range(1, 13))
    results, n_bonds, order_params = run_depth_scan(L_values)

    fig1 = plot_depth_scan(results, n_bonds, savepath="ucl5_depth_scan.png")
    fig2, conv_dists = plot_convergence(results, savepath="ucl5_convergence.png")
    fig3 = plot_correlation(results, n_bonds, savepath="ucl5_correlation.png")

    print("\nConvergence distance ||mean(L) - mean(L_max)|| by depth:")
    for L, d in zip(sorted(results.keys()), conv_dists):
        print(f"  L={L}: {d:.4f}")

    plt.show()
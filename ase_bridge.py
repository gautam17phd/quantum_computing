"""
Bridge from ASE Atoms objects to the Molecule class in molecular_qmi_qiskit.py,
plus two things ASE makes easy that are directly useful for this project:

  1. Testing permutation invariance by literally reordering atoms in the
     Atoms object (ASE supports this natively via fancy indexing), instead
     of manually swapping dict entries.
  2. Generating an ensemble of perturbed geometries via atoms.rattle(), which
     is relevant to the sample-size problem flagged earlier: correlating QMI
     against geometry on a SINGLE structure only gives you as many points as
     there are ligand pairs (3 for UCl3, 15 for UCl6) -- far too few. Rattling
     one equilibrium structure N times gives you N independent perturbed
     samples per molecule, which is what you actually want for a defensible
     correlation/statistics analysis.

I do not have network access in this sandbox to install ASE, so this file is
syntax-checked but NOT executed against the real ASE API. The ASE API used
here (Atoms, get_positions, get_all_distances, neighborlist.neighbor_list,
natural_cutoffs, rattle, fancy-indexing to reorder atoms) is stable across
recent ASE versions, but run this yourself and check the printed bond list
before trusting it on a real system -- particularly the bond-cutoff step,
which is the one part most likely to need tuning for actinide/heavy-element
bonding (default covalent radii are tuned for main-group chemistry and can
misjudge U-Cl-type bonds).
"""

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list, natural_cutoffs

from molecular_qmi_qiskit import Molecule, encode_molecule


def ase_to_molecule(atoms: Atoms, cutoff_scale: float = 1.25, r_eq: dict | None = None) -> Molecule:

    positions = {i: pos.copy() for i, pos in enumerate(atoms.get_positions())}

    cutoffs = natural_cutoffs(atoms, mult=cutoff_scale)
    i_idx, j_idx = neighbor_list('ij', atoms, cutoffs)
    bonds = sorted({(min(int(a), int(b)), max(int(a), int(b)))
                    for a, b in zip(i_idx, j_idx)})

    if r_eq is None:
        r_eq = {k: np.linalg.norm(positions[b] - positions[a])
                for k, (a, b) in enumerate(bonds)}

    return Molecule(positions=positions, bonds=bonds, r_eq=r_eq)


def reorder_atoms(atoms: Atoms, new_order: list) -> Atoms:
    return atoms[new_order]


# --------------------------------------------------------------------------
# Example 1: build the same octahedral UCl6-like test molecule via ASE,
# run it through the pipeline, and repeat the permutation-invariance check
# using ASE's own reordering instead of manual dict-swapping.
# --------------------------------------------------------------------------

# if __name__ == "__main__":
#     rng = np.random.default_rng(0)
#     layer = 8
#     directions = np.array([
#         [1, 0, 0], [-1, 0, 0],
#         [0, 1, 0], [0, -1, 0],
#         #[0, 0, 1], [0, 0, -1],
#     ], dtype=float)
#     r_eq_val = 2.5
#     positions = [np.zeros(3)]
#     for d in directions:
#         perturb = 1.0 + 0.03 * rng.standard_normal()
#         positions.append(d * r_eq_val * perturb)

#     atoms = Atoms(symbols=['U'] + ['Cl'] * 4, positions=positions)

#     mol = ase_to_molecule(atoms, cutoff_scale=1.5,
#                            r_eq={i: r_eq_val for i in range(5)})
#     print("Detected bonds:", mol.bonds)

#     _, M, descriptor = encode_molecule(mol, layers=layer)
#     print("Descriptor (original order):", np.round(descriptor, 5))

#     # swap ligand atoms 1 and 3 (ASE indices; atom 0 is the U center)
#     swapped_atoms = reorder_atoms(atoms, [0, 3, 2, 1, 4])
#     mol_swapped = ase_to_molecule(swapped_atoms, cutoff_scale=1.5,
#                                    r_eq={i: r_eq_val for i in range(5)})
#     print("Detected bonds (swapped):", mol_swapped.bonds)

#     _, M_s, descriptor_s = encode_molecule(mol_swapped, layers=layer)
#     print("Descriptor (atoms 1,3 swapped):", np.round(descriptor_s, 5))
#     print("Max |difference|:", np.max(np.abs(descriptor - descriptor_s)))

#     # ----------------------------------------------------------------------
#     # Example 2: generate a perturbation ensemble with rattle(), for the
#     # sample-size problem flagged earlier -- one equilibrium geometry, many
#     # independent perturbed samples, all normalized against the SAME r_eq.
#     # ----------------------------------------------------------------------
#     equilibrium_atoms = Atoms(symbols=['U'] + ['Cl'] * 4,
#                                positions=[np.zeros(3)] + [d * r_eq_val for d in directions])
#     equilibrium_mol = ase_to_molecule(equilibrium_atoms, cutoff_scale=1.5)
#     fixed_r_eq = equilibrium_mol.r_eq  # freeze this; reuse for every sample

#     n_samples = 50
#     descriptors = []
#     for s in range(n_samples):
#         sample_atoms = equilibrium_atoms.copy()
#         sample_atoms.rattle(stdev=0.05, seed=s)  # Gaussian perturbation, Angstrom
#         sample_mol = ase_to_molecule(sample_atoms, cutoff_scale=1.5, r_eq=fixed_r_eq)
#         _, _, desc = encode_molecule(sample_mol, layers=layer)
#         descriptors.append(desc)

#     descriptors = np.array(descriptors)  # shape (n_samples, n_bonds)
#     print(f"\nGenerated {n_samples} perturbed-geometry descriptors, shape {descriptors.shape}")
#     print("Per-eigenvalue mean and std across the ensemble:")
#     print("mean:", np.round(descriptors.mean(axis=0), 4))
#     print("std: ", np.round(descriptors.std(axis=0), 4))
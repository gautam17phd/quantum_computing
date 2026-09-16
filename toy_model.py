"""
Run this alongside molecular_qmi_qiskit.py to test the dihedral (3-qubit ZZZ)
pathway specifically -- the UCl6 example never exercises it, since a
single-center octahedral complex has no 4-atom dihedral chains.

Molecule: B(0)-C(1) central bond, with branch A(2) and A'(3) off B, and
branch D(4) off C. This creates two real dihedral chains: A-B-C-D and
A'-B-C-D, both routed through the shared B-C bond.

Expected result if the implementation is correct: the permutation-invariant
descriptor (sorted QMI eigenvalues) is identical, to floating-point
precision, before and after swapping which physical atom sits at index 2
vs. index 3 -- exactly as it was for the earlier ligand-swap test, just
now exercising the dihedral ladder instead of only the angle/mixer terms.

NOTE (found while verifying this in numpy first): compute_dihedral_triples
will emit both (i,j,k) and (k,j,i) for the same physical dihedral -- i.e.
each real dihedral gets its ZZZ rotation applied twice. This did not break
invariance in testing, but it does mean each dihedral's contribution to
circuit depth/entanglement is doubled. Consider filtering to i < k if you
want one rotation per physical dihedral:
    dihedral_triples = [(i,j,k,phi) for (i,j,k,phi) in dihedral_triples if i < k]
"""

import numpy as np
from molecular_qmi_qiskit import Molecule, encode_molecule, compute_dihedral_triples, compute_line_graph_angles

rng = np.random.default_rng(0)

def build_positions(swap23=False):
    pos = {
        0: np.array([0.0, 0.0, 0.0]),                                   # B
        1: np.array([1.5, 0.0, 0.0]),                                   # C
        2: np.array([-0.4, 0.9, 0.3])  + 0.05 * rng.standard_normal(3), # A
        3: np.array([-0.4, -0.7, 0.6]) + 0.05 * rng.standard_normal(3), # A' (asymmetric on purpose)
        4: np.array([2.0, 0.6, -0.8])  + 0.05 * rng.standard_normal(3), # D
    }
    if swap23:
        pos[2], pos[3] = pos[3].copy(), pos[2].copy()
    return pos

bonds = [(0, 1), (0, 2), (0, 3), (1, 4)]
r_eq = {i: 1.6 for i in range(len(bonds))}

# use the SAME rng draw for both by rebuilding from a fresh seeded generator,
# so the only difference between the two molecules is the atom-2/atom-3 swap
rng = np.random.default_rng(0)
pos = build_positions(swap23=False)
rng = np.random.default_rng(0)
pos_swapped = build_positions(swap23=True)

mol = Molecule(positions=pos, bonds=bonds, r_eq=r_eq)
mol_swapped = Molecule(positions=pos_swapped, bonds=bonds, r_eq=r_eq)

print("Angle pairs:", compute_line_graph_angles(mol))
print("Dihedral triples:", compute_dihedral_triples(mol))

qc, M, descriptor = encode_molecule(mol, layers=2)
qc_s, M_s, descriptor_s = encode_molecule(mol_swapped, layers=2)

print("\nDescriptor (original):        ", np.round(descriptor, 6))
print("Descriptor (atoms 2,3 swapped):", np.round(descriptor_s, 6))
print("Max |difference|:", np.max(np.abs(descriptor - descriptor_s)))
"""
Bond-qubit Quantum Mutual Information (QMI) molecular descriptor.

Design (fixes vs. the original ring-mixer version):
  - Each qubit = one chemical bond (not one atom).
  - Angle interactions (2-qubit ZZ) are placed only on pairs of bonds that
    share an atom -- i.e. edges of the "line graph" of the molecular bond
    graph -- instead of an arbitrary fixed ring. This ties circuit topology
    to real chemistry instead of qubit index proximity.
  - Dihedral interactions (3-qubit ZZZ) are placed only on chains of three
    bonds that are pairwise atom-sharing in sequence (a real dihedral).
  - Bond-length inputs are normalized as (r - r_eq)/r_eq so the radial
    rotation angles are dimensionless.
  - The raw per-qubit QMI matrix is NOT permutation invariant under
    relabeling of symmetry-equivalent bonds. The invariant descriptor is
    the sorted eigenvalue spectrum of the QMI matrix -- always use that as
    the feature vector, never the raw matrix elements, for anything that
    will be compared across molecules or across relabelings.

Requires: qiskit, qiskit-aer (for Statevector this is not strictly needed --
qiskit.quantum_info.Statevector.from_instruction works without Aer), networkx, numpy.
"""

from __future__ import annotations
import itertools
from dataclasses import dataclass, field

import numpy as np
import networkx as nx

from qiskit import QuantumCircuit
from qiskit.circuit.library import RZZGate
from qiskit.quantum_info import Statevector, partial_trace, entropy


# --------------------------------------------------------------------------
# Molecule representation
# --------------------------------------------------------------------------

@dataclass
class Molecule:
    """Minimal molecule container.

    positions: dict[atom_index] -> np.array([x, y, z])
    bonds:     list of (atom_i, atom_j) tuples, atom_i < atom_j
    r_eq:      dict[bond_index] -> equilibrium bond length used for
               normalization (defaults to the bond's own length if omitted,
               which is fine for single-molecule perturbation studies but
               should be a fixed reference value, e.g. from an equilibrium
               geometry, when comparing across many perturbed samples)
    """
    positions: dict
    bonds: list
    r_eq: dict = field(default_factory=dict)

    def n_bonds(self):
        return len(self.bonds)

    def bond_vector(self, bond):
        a, b = bond
        return self.positions[b] - self.positions[a]

    def bond_length(self, bond):
        return np.linalg.norm(self.bond_vector(bond))


# --------------------------------------------------------------------------
# Geometry -> internal coordinates, using the bond graph's line graph
# --------------------------------------------------------------------------

def build_bond_graph(mol: Molecule) -> nx.Graph:
    G = nx.Graph()
    for idx, bond in enumerate(mol.bonds):
        G.add_edge(*bond, bond_index=idx)
    return G


def angle_between(v1, v2):
    cos_t = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    cos_t = np.clip(cos_t, -1.0, 1.0)
    return np.arccos(cos_t)


def compute_line_graph_angles(mol: Molecule):
    """
    Returns list of (bond_qubit_i, bond_qubit_j, angle_radians) for every
    pair of bonds that share a common atom. This is the line graph of the
    molecular bond graph -- topology is dictated by chemistry, not by
    qubit-index adjacency.
    """
    pairs = []
    n = mol.n_bonds()
    for i, j in itertools.combinations(range(n), 2):
        bi, bj = mol.bonds[i], mol.bonds[j]
        shared = set(bi) & set(bj)
        if not shared:
            continue
        c = shared.pop()
        # vectors pointing away from the shared atom c
        other_i = bi[0] if bi[1] == c else bi[1]
        other_j = bj[0] if bj[1] == c else bj[1]
        v1 = mol.positions[other_i] - mol.positions[c]
        v2 = mol.positions[other_j] - mol.positions[c]
        theta = angle_between(v1, v2)
        pairs.append((i, j, theta))
    return pairs


def compute_dihedral_triples(mol: Molecule):
    """
    Returns list of (bond_i, bond_j, bond_k, dihedral_radians) for chains
    of three bonds b_i - b_j - b_k where b_i,b_j share an atom, b_j,b_k
    share a *different* atom (a genuine 4-atom dihedral chain), b_i and b_k
    are distinct bonds. Standard dihedral definition via the two normal
    vectors of the planes (a,b,c) and (b,c,d) for chain atoms a-b-c-d.
    """
    G = build_bond_graph(mol)
    triples = []
    n = mol.n_bonds()
    for j in range(n):
        bj = mol.bonds[j]
        for i in range(n):
            if i == j:
                continue
            bi = mol.bonds[i]
            shared_ij = set(bi) & set(bj)
            if not shared_ij:
                continue
            for k in range(n):
                if k in (i, j):
                    continue
                bk = mol.bonds[k]
                shared_jk = set(bj) & set(bk)
                # must share an atom with bj, and it must be the *other*
                # atom of bj (not the one shared with bi) to form a chain
                if not shared_jk or shared_jk == shared_ij:
                    continue
                atom_b = next(iter(shared_ij))
                atom_c = next(iter(shared_jk))
                if atom_b == atom_c:
                    continue
                atom_a = bi[0] if bi[1] == atom_b else bi[1]
                atom_d = bk[0] if bk[1] == atom_c else bk[1]
                if len({atom_a, atom_b, atom_c, atom_d}) < 4:
                    continue
                phi = dihedral_angle(mol.positions[atom_a], mol.positions[atom_b],
                                      mol.positions[atom_c], mol.positions[atom_d])
                triples.append((i, j, k, phi))
    return triples


def dihedral_angle(p0, p1, p2, p3):
    b0 = p1 - p0
    b1 = p2 - p1
    b2 = p3 - p2
    b1_norm = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1_norm) * b1_norm
    w = b2 - np.dot(b2, b1_norm) * b1_norm
    x = np.dot(v, w)
    y = np.dot(np.cross(b1_norm, v), w)
    return np.arctan2(y, x)


# --------------------------------------------------------------------------
# Circuit construction
# --------------------------------------------------------------------------

def normalized_bond_lengths(mol: Molecule):
    r = np.array([mol.bond_length(b) for b in mol.bonds])
    r_eq = np.array([mol.r_eq.get(i, r[i]) for i in range(len(r))])
    return (r - r_eq) / r_eq


def build_circuit(mol: Molecule, layers: int = 2) -> QuantumCircuit:
    n = mol.n_bonds()
    qc = QuantumCircuit(n, name="mol_qmi_encoder")
    qc.h(range(n))  # |+>^n

    bond_r_norm = normalized_bond_lengths(mol)
    angle_pairs = compute_line_graph_angles(mol)
    dihedral_triples = compute_dihedral_triples(mol)

    for l in range(1, layers + 1):
        # radial embedding (dimensionless, bond-length-normalized)
        for q in range(n):
            qc.ry((l * np.pi / 4) * bond_r_norm[q], q)
            qc.rx((l * np.pi / 2) * bond_r_norm[q], q)

        # angular phase embedding -- only on chemically bonded (line-graph) pairs
        for (i, j, theta) in angle_pairs:
            qc.append(RZZGate(l * (theta - np.pi / 2)), [i, j])

        # dihedral embedding -- only on genuine bonded triples
        for (i, j, k, phi) in dihedral_triples:
            angle = l * (phi - np.pi)
            qc.cx(i, j)
            qc.cx(j, k)
            qc.rz(angle, k)
            qc.cx(j, k)
            qc.cx(i, j)

        # data-dependent mixer restricted to the SAME chemical topology
        # (line graph), not a fixed ring over arbitrary qubit indices.
        # Uses CZ, not CX: CZ(i,j) = CZ(j,i) is manifestly symmetric, so it
        # carries no "lower index = control" artifact. CX would silently
        # break permutation invariance whenever a relabeling changes which
        # physical bond sits at which qubit index (confirmed empirically --
        # see find_and_fix_mixer_bug.py: CX gives a ~2.6e-3 spurious
        # difference after a ligand swap, CZ gives ~1e-15).
        for (i, j, _) in angle_pairs:
            qc.cz(i, j)

    return qc


# --------------------------------------------------------------------------
# QMI matrix + permutation-invariant descriptor
# --------------------------------------------------------------------------

def qmi_matrix(state: Statevector, n: int) -> np.ndarray:
    single_S = [entropy(partial_trace(state, [q for q in range(n) if q != i]))
                for i in range(n)]
    M = np.zeros((n, n))
    for i, j in itertools.combinations(range(n), 2):
        trace_out = [q for q in range(n) if q not in (i, j)]
        rho_ij = partial_trace(state, trace_out)
        s_ij = entropy(rho_ij)
        val = single_S[i] + single_S[j] - s_ij
        M[i, j] = M[j, i] = val
    return M


def invariant_descriptor(M: np.ndarray) -> np.ndarray:
    """Permutation-invariant feature vector: sorted eigenvalues of the QMI matrix.
    Use this (never raw matrix elements) as input to any downstream ML model
    or cross-molecule comparison."""
    return np.sort(np.linalg.eigvalsh(M))


def encode_molecule(mol: Molecule, layers: int = 2):
    qc = build_circuit(mol, layers)
    state = Statevector.from_instruction(qc)
    M = qmi_matrix(state, mol.n_bonds())
    descriptor = invariant_descriptor(M)
    return qc, M, descriptor


# --------------------------------------------------------------------------
# Example: idealized octahedral UCl6-like complex, C1 perturbation
# --------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # central atom 0 = U, atoms 1..6 = Cl, octahedral arrangement, C1-perturbed
    directions = np.array([
        [ 1, 0, 0], [-1, 0, 0],
        [ 0, 1, 0], [ 0,-1, 0],
        [ 0, 0, 1], [ 0, 0,-1],
    ], dtype=float)
    r_eq_val = 2.5
    positions = {0: np.array([0.0, 0.0, 0.0])}
    for k, d in enumerate(directions, start=1):
        perturb = 1.0 + 0.03 * rng.standard_normal()  # C1 bond-length perturbation
        positions[k] = d * r_eq_val * perturb

    bonds = [(0, k) for k in range(1, 7)]
    mol = Molecule(positions=positions, bonds=bonds,
                    r_eq={i: r_eq_val for i in range(len(bonds))})

    qc, M, descriptor = encode_molecule(mol, layers=2)
    print("Circuit:\n", qc.draw(output="text"))
    print("\nQMI matrix:\n", np.round(M, 4))
    print("\nPermutation-invariant descriptor (sorted eigenvalues):\n",
          np.round(descriptor, 6))

    # --- permutation invariance check: relabel two symmetry-equivalent Cl atoms ---
    swapped_positions = dict(positions)
    swapped_positions[1], swapped_positions[3] = positions[3], positions[1]
    mol_swapped = Molecule(positions=swapped_positions, bonds=bonds,
                            r_eq={i: r_eq_val for i in range(len(bonds))})
    _, M_swapped, descriptor_swapped = encode_molecule(mol_swapped, layers=2)

    print("\nAfter swapping two ligand labels:")
    print("Descriptor:\n", np.round(descriptor_swapped, 6))
    print("Max |difference| vs. original descriptor:",
          np.max(np.abs(descriptor - descriptor_swapped)))
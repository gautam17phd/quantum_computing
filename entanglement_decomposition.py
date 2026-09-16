"""
Decomposes the existing entanglement-ablation control (no_entanglement_control.py,
Section 3.4) into two INTERMEDIATE conditions, isolating the angular RZZ terms'
and the CZ mixer's individual contributions -- the existing ablation only
compares "all entangling structure" against "none," and cannot say which of
the two entangling mechanisms is responsible for the effect found there.

Full 2x2 design (this file implements the two NEW conditions marked *NEW*;
the other two corners already exist elsewhere):

                    CZ mixer absent         CZ mixer present
  RZZ absent        radial-only             radial+mixer  *NEW*
                     (no_entanglement_       ("mixer only")
                     control.py)
  RZZ present        radial+angular  *NEW*   full descriptor
                     ("angular only")        (expectation_descriptor.py)

One conceptual wrinkle worth testing directly, motivating the radial+mixer
condition specifically: CZ's rotation itself carries no continuous
molecular-geometry parameter (unlike RZZ, whose angle depends on theta_ij)
-- CZ always applies the same fixed phase flip regardless of Delta r or
theta; only WHICH qubit pairs receive it depends on the molecule's
line-graph topology. It is not obvious a priori whether a mixer with no
continuous geometric parameter of its own can improve predictive
performance at all, or whether any benefit it has requires the angular
terms already being present for it to redistribute.

Permutation invariance was verified numerically for both new circuits
before this file was written (same ligand-swap protocol used throughout
this project) -- both give ligand-swap discrepancies at the ~1e-15 floor,
consistent with the fact that both are built entirely from gate types
(H, RY, RX per-qubit; RZZ(i,j)=RZZ(j,i); CZ(i,j)=CZ(j,i)) that are
individually relabeling-covariant, so removing either one from the full
circuit does not break invariance.

Requires: qiskit. molecular_qmi_qiskit.py must be importable (same folder).
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import RZZGate
from qiskit.quantum_info import Statevector, partial_trace

from molecular_qmi_qiskit import (
    Molecule, normalized_bond_lengths, compute_line_graph_angles,
    compute_dihedral_triples, invariant_descriptor,
)

Z = np.array([[1, 0], [0, -1]], dtype=complex)


def build_circuit_radial_angular(mol: Molecule, layers: int = 2) -> QuantumCircuit:
    """Radial embedding + angular RZZ (+ dihedral ZZZ where applicable),
    with the CZ mixer removed. Isolates the angular terms' contribution
    without the mixer."""
    n = mol.n_bonds()
    qc = QuantumCircuit(n, name="radial_angular_only")
    qc.h(range(n))
    bond_r_norm = normalized_bond_lengths(mol)
    angle_pairs = compute_line_graph_angles(mol)
    dihedral_triples = compute_dihedral_triples(mol)

    for l in range(1, layers + 1):
        for q in range(n):
            qc.ry((l * np.pi / 4) * bond_r_norm[q], q)
            qc.rx((l * np.pi / 2) * bond_r_norm[q], q)
        for (i, j, theta) in angle_pairs:
            qc.append(RZZGate(l * (theta - np.pi / 2)), [i, j])
        for (i, j, k, phi) in dihedral_triples:
            angle = l * (phi - np.pi)
            qc.cx(i, j)
            qc.cx(j, k)
            qc.rz(angle, k)
            qc.cx(j, k)
            qc.cx(i, j)
        # NO CZ mixer here -- this is the only difference from build_circuit()
    return qc


def build_circuit_radial_mixer(mol: Molecule, layers: int = 2) -> QuantumCircuit:
    """Radial embedding + CZ mixer, with the angular RZZ (and dihedral)
    terms removed. Isolates the mixer's contribution when no angular/
    dihedral geometric information is ever encoded -- the mixer still
    follows the molecule's line-graph topology (same qubit pairs as the
    full circuit), it just never receives an RZZ before it."""
    n = mol.n_bonds()
    qc = QuantumCircuit(n, name="radial_mixer_only")
    qc.h(range(n))
    bond_r_norm = normalized_bond_lengths(mol)
    angle_pairs = compute_line_graph_angles(mol)  # topology only; theta value unused here

    for l in range(1, layers + 1):
        for q in range(n):
            qc.ry((l * np.pi / 4) * bond_r_norm[q], q)
            qc.rx((l * np.pi / 2) * bond_r_norm[q], q)
        # NO angular RZZ, NO dihedral here -- this is the only difference
        # from build_circuit()
        for (i, j, _) in angle_pairs:
            qc.cz(i, j)
    return qc


def _expectation_matrix(state: Statevector, n: int) -> np.ndarray:
    """Same C_ii=<Z_i>, C_ij=<Z_iZ_j> construction as expectation_descriptor.py,
    duplicated here rather than imported so this file has no dependency on
    the full circuit's construction, only on molecular_qmi_qiskit.py's
    geometry/topology helpers."""
    C = np.zeros((n, n))
    for i in range(n):
        rho_i = partial_trace(state, [q for q in range(n) if q != i]).data
        C[i, i] = float(np.real(np.trace(rho_i @ Z)))
    for i in range(n):
        for j in range(i + 1, n):
            trace_out = [q for q in range(n) if q not in (i, j)]
            rho_ij = partial_trace(state, trace_out).data
            val = float(np.real(np.trace(rho_ij @ np.kron(Z, Z))))
            C[i, j] = C[j, i] = val
    return C


def encode_molecule_radial_angular(mol: Molecule, layers: int = 2):
    qc = build_circuit_radial_angular(mol, layers)
    state = Statevector.from_instruction(qc)
    n = mol.n_bonds()
    C = _expectation_matrix(state, n)
    descriptor = invariant_descriptor(C)
    return qc, C, descriptor


def encode_molecule_radial_mixer(mol: Molecule, layers: int = 2):
    qc = build_circuit_radial_mixer(mol, layers)
    state = Statevector.from_instruction(qc)
    n = mol.n_bonds()
    C = _expectation_matrix(state, n)
    descriptor = invariant_descriptor(C)
    return qc, C, descriptor
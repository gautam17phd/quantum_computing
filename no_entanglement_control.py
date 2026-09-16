"""
Control experiment: removes ALL entangling gates (RZZ angular embedding,
CZ mixer, dihedral ladder) from the circuit, leaving ONLY the per-qubit
radial (bond-length) embedding. Since qubits never interact, they remain
in an exact product state throughout, so <Z_i Z_j> = <Z_i><Z_j> trivially
and the resulting "expectation matrix" is exactly diagonal -- this
descriptor is mathematically nothing more than [<Z_i> for each qubit],
sorted.

This directly tests whether the earlier apparent regression improvement
of the (full) expectation-value readout over the classical bond-length
baseline reflects genuine angular/entanglement information reaching the
readout, or is fully explained by the marginal nonlinear (sin/cos)
recoding of each qubit's own bond length alone -- motivated by the
mechanistic finding (see the L=1 angle-independence check) that a diagonal
entangling gate applied last in a layer is invisible to a Z/ZZ-expectation
readout, and every layer here ends with a diagonal (CZ) gate.

Requires: qiskit. molecular_qmi_qiskit.py must be importable (same folder).
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, partial_trace

from molecular_qmi_qiskit import Molecule, normalized_bond_lengths, invariant_descriptor

Z = np.array([[1, 0], [0, -1]], dtype=complex)


def build_circuit_no_entanglement(mol: Molecule, layers: int = 2) -> QuantumCircuit:
    n = mol.n_bonds()
    qc = QuantumCircuit(n, name="no_entanglement_control")
    qc.h(range(n))
    bond_r_norm = normalized_bond_lengths(mol)
    for l in range(1, layers + 1):
        for q in range(n):
            qc.ry((l * np.pi / 4) * bond_r_norm[q], q)
            qc.rx((l * np.pi / 2) * bond_r_norm[q], q)
        # NO angular RZZ, NO dihedral ladder, NO CZ mixer -- qubits never interact
    return qc


def encode_molecule_no_entanglement(mol: Molecule, layers: int = 2):
    qc = build_circuit_no_entanglement(mol, layers)
    state = Statevector.from_instruction(qc)
    n = mol.n_bonds()
    C = np.zeros((n, n))
    for i in range(n):
        rho_i = partial_trace(state, [q for q in range(n) if q != i]).data
        C[i, i] = float(np.real(np.trace(rho_i @ Z)))
    # off-diagonal is exactly zero by construction (no entangling gate is
    # ever applied); kept in the matrix shape only for a consistent
    # eigenvalue-descriptor step, not because it carries information
    descriptor = invariant_descriptor(C)
    return qc, C, descriptor
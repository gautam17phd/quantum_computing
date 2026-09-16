"""
Alternative readout for the SAME bond-qubit circuit defined in
molecular_qmi_qiskit.build_circuit. Instead of the entanglement-entropy-
based QMI matrix (bounded, saturating -- shown in downstream_task.py and
nonlinear_test.py to discard information relevant to a toy regression
target, even after allowing for nonlinear regression), this extracts a
matrix of Pauli-Z expectation values:

    C[i,i] = <Z_i>        (single-qubit expectation)
    C[i,j] = <Z_i Z_j>    (i != j, pairwise correlator)

Both quantities are smooth, non-saturating trigonometric functions of the
circuit's rotation angles, unlike von Neumann entropy which compresses
through a bounded, non-injective function -- the hypothesis being tested
is that this readout retains more directly usable geometric information.

The circuit itself (and therefore all invariance guarantees already
established -- see verify_expectation_invariance.py, confirming exact
invariance to ~1e-16 using the same CZ-fixed mixer) is unchanged; only the
final measurement/readout step differs. The same "matrix -> sorted
eigenvalues" invariant-descriptor pattern is reused.

Requires: qiskit. molecular_qmi_qiskit.py must be importable (same folder).
"""

import numpy as np
import itertools

from qiskit.quantum_info import Statevector, partial_trace

from molecular_qmi_qiskit import Molecule, build_circuit, invariant_descriptor

Z = np.array([[1, 0], [0, -1]], dtype=complex)
ZZ = np.kron(Z, Z)


def expectation_matrix(state: Statevector, n: int) -> np.ndarray:
    """C[i,i] = <Z_i>, C[i,j] = <Z_i Z_j> for i != j."""
    C = np.zeros((n, n))
    for i in range(n):
        rho_i = partial_trace(state, [q for q in range(n) if q != i]).data
        C[i, i] = float(np.real(np.trace(rho_i @ Z)))
    for i, j in itertools.combinations(range(n), 2):
        trace_out = [q for q in range(n) if q not in (i, j)]
        rho_ij = partial_trace(state, trace_out).data
        val = float(np.real(np.trace(rho_ij @ ZZ)))
        C[i, j] = C[j, i] = val
    return C


def encode_molecule_expectation(mol: Molecule, layers: int = 2):
    """Same circuit as molecular_qmi_qiskit.encode_molecule, different readout.
    Returns (circuit, expectation_matrix, invariant_descriptor)."""
    qc = build_circuit(mol, layers)
    state = Statevector.from_instruction(qc)
    C = expectation_matrix(state, mol.n_bonds())
    descriptor = invariant_descriptor(C)
    return qc, C, descriptor
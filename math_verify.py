import numpy as np
import itertools

# ---------- basic single/two/three-qubit gates as N-qubit unitaries ----------

I2 = np.eye(2)
X = np.array([[0,1],[1,0]], dtype=complex)
Z = np.array([[1,0],[0,-1]], dtype=complex)
H = (1/np.sqrt(2))*np.array([[1,1],[1,-1]], dtype=complex)

def RX(theta):
    return np.array([[np.cos(theta/2), -1j*np.sin(theta/2)],
                      [-1j*np.sin(theta/2), np.cos(theta/2)]], dtype=complex)

def RY(theta):
    return np.array([[np.cos(theta/2), -np.sin(theta/2)],
                      [np.sin(theta/2),  np.cos(theta/2)]], dtype=complex)

def embed_1q(gate, qubit, n):
    ops = [I2]*n
    ops[qubit] = gate
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out

def embed_2q_diag(qubit_a, qubit_b, n, diag_func):
    # builds a diagonal unitary in the computational basis for exp(-i*phase(bits)/1)
    dim = 2**n
    diag = np.zeros(dim, dtype=complex)
    for idx in range(dim):
        bits = [(idx >> (n-1-q)) & 1 for q in range(n)]
        diag[idx] = diag_func(bits)
    return np.diag(diag)

def rzz(theta, qa, qb, n):
    # exp(-i * theta/2 * Z_a Z_b)
    def f(bits):
        za = 1 - 2*bits[qa]
        zb = 1 - 2*bits[qb]
        return np.exp(-1j*theta/2*za*zb)
    return embed_2q_diag(qa, qb, n, f)

def rzzz(theta, qa, qb, qc, n):
    # exp(-i * theta/2 * Z_a Z_b Z_c)
    def f(bits):
        za = 1 - 2*bits[qa]
        zb = 1 - 2*bits[qb]
        zc = 1 - 2*bits[qc]
        return np.exp(-1j*theta/2*za*zb*zc)
    return embed_2q_diag(qa, qb, n, f)  # embed_2q_diag is really an N-qubit diag builder

def cx(control, target, n):
    dim = 2**n
    U = np.zeros((dim, dim), dtype=complex)
    for idx in range(dim):
        bits = [(idx >> (n-1-q)) & 1 for q in range(n)]
        if bits[control] == 1:
            bits[target] ^= 1
        new_idx = 0
        for b in bits:
            new_idx = (new_idx << 1) | b
        U[new_idx, idx] = 1.0
    return U

def von_neumann_entropy(rho, tol=1e-12):
    evals = np.linalg.eigvalsh(rho)
    evals = np.clip(evals.real, tol, None)
    return -np.sum(evals * np.log2(evals))

def reduced_density_matrix(state, keep_qubits, n):
    dim = 2**n
    rho_full = np.outer(state, state.conj())
    rho_full = rho_full.reshape([2]*n + [2]*n)
    trace_out = [q for q in range(n) if q not in keep_qubits]
    # move axes: current shape has n "row" indices then n "col" indices
    for q in sorted(trace_out, reverse=True):
        rho_full = np.trace(rho_full, axis1=q, axis2=q+n - trace_out.index(q) if False else None) if False else rho_full
    # simpler: do explicit partial trace via reshape/einsum
    rho_full = np.outer(state, state.conj()).reshape([2]*n + [2]*n)
    keep = sorted(keep_qubits)
    trace_out = sorted(trace_out)
    # build einsum subscript
    row_labels = list(range(n))
    col_labels = list(range(n, 2*n))
    for q in trace_out:
        col_labels[q] = row_labels[q]  # tie row and col index for traced-out qubits
    subscript_in = row_labels + col_labels
    letters = [chr(ord('a')+i) for i in range(2*n)]
    label_map = {}
    used = []
    sub_chars = []
    for lab in subscript_in:
        if lab not in label_map:
            label_map[lab] = letters[len(label_map)]
        sub_chars.append(label_map[lab])
    in_str = ''.join(sub_chars)
    out_row = [label_map[q] for q in keep]
    out_col = [label_map[n+q] for q in keep]
    out_str = ''.join(out_row+out_col)
    rho_reduced = np.einsum(f'{in_str}->{out_str}', rho_full)
    dim_keep = 2**len(keep)
    return rho_reduced.reshape(dim_keep, dim_keep)


def qmi_matrix(state, n):
    single_entropy = {}
    for q in range(n):
        rho_q = reduced_density_matrix(state, [q], n)
        single_entropy[q] = von_neumann_entropy(rho_q)
    M = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            rho_ij = reduced_density_matrix(state, [i,j], n)
            s_ij = von_neumann_entropy(rho_ij)
            M[i,j] = single_entropy[i] + single_entropy[j] - s_ij
    return M


# ---------- toy octahedral-like molecule: 6 bond-qubits, all pairs share the center ----------

def build_circuit_statevector(n, bond_r_norm, angle_pairs, dihedral_triples, layers):
    """
    bond_r_norm: array length n of normalized (r-req)/req per bond-qubit
    angle_pairs: list of (i, j, theta_ij)
    dihedral_triples: list of (i, j, k, phi_ijk)
    """
    dim = 2**n
    state = np.ones(dim, dtype=complex)/np.sqrt(dim)  # |+>^n
    for l in range(1, layers+1):
        # radial embedding
        for q in range(n):
            g = RY((l*np.pi/4)*bond_r_norm[q]) @ RX((l*np.pi/2)*bond_r_norm[q])
            U = embed_1q(g, q, n)
            state = U @ state
        # angular phase embedding (line-graph edges only)
        for (i,j,theta) in angle_pairs:
            U = rzz(l*(theta - np.pi/2), i, j, n)
            state = U @ state
        # dihedral 3-qubit embedding (bonded triples only)
        for (i,j,k,phi) in dihedral_triples:
            U = rzzz(l*(phi - np.pi), i, j, k, n)
            state = U @ state
        # data-independent mixer over the SAME topology as angle_pairs (line graph), not a fixed ring
        for (i,j,_) in angle_pairs:
            state = cx(i, j, n) @ state
    return state


def sorted_eigs(M):
    return np.sort(np.linalg.eigvalsh(M))


# ---------- construct an idealized octahedron and test permutation invariance ----------

# place 6 ligands at +/-x, +/-y, +/-z around a center; bonds are (center, ligand_k)
n = 6
np.random.seed(0)
base_r = 2.5 + 0.08*np.random.randn(n)         # C1-perturbed bond lengths (breaks symmetry)
r_eq = 2.5
bond_r_norm = (base_r - r_eq)/r_eq

# all pairs of bonds share the center atom -> complete line graph
# angle between any two orthogonal axes in ideal octahedron = 90 deg, opposite pairs = 180 deg
axes = {0:'+x',1:'-x',2:'+y',3:'-y',4:'+z',5:'-z'}
def ideal_angle(i,j):
    ai, aj = axes[i], axes[j]
    if ai[1] == aj[1]:  # same axis label (x,x)/(y,y)/(z,z) but opposite direction
        return np.pi
    return np.pi/2

angle_perturb = 0.05*np.random.randn(n, n)
angle_pairs = [(i,j, ideal_angle(i,j) + angle_perturb[i,j]) for i in range(n) for j in range(i+1,n)]
dihedral_triples = []  # none in a simple octahedron (no 4-atom chain)

layers = 2
state = build_circuit_statevector(n, bond_r_norm, angle_pairs, dihedral_triples, layers)
M = qmi_matrix(state, n)
eigs = sorted_eigs(M)
print("QMI matrix (ideal octahedron):\n", np.round(M,4))
print("Sorted eigenvalues (invariant descriptor):\n", np.round(eigs,6))

# now relabel: apply a C4 rotation about z that permutes +x->+y->-x->-y->+x, leaves +/-z fixed
perm = {0:2, 2:1, 1:3, 3:0, 4:4, 5:5}  # 0:+x,1:-x,2:+y,3:-y,4:+z,5:-z
inv_perm = {v:k for k,v in perm.items()}

# relabeled bond_r_norm and angle_pairs
bond_r_norm_p = np.zeros(n)
for old,new in perm.items():
    bond_r_norm_p[new] = bond_r_norm[old]

# IMPORTANT: preserve control/target roles under relabeling -- do NOT re-sort
# to (min,max) after permuting, since CX(a,b) != CX(b,a). The gate acts on
# specific physical wires; renaming a wire must not change which one was
# control vs target.
angle_pairs_p = [(perm[i], perm[j], theta) for (i,j,theta) in angle_pairs]

state_p = build_circuit_statevector(n, bond_r_norm_p, angle_pairs_p, dihedral_triples, layers)
M_p = qmi_matrix(state_p, n)
eigs_p = sorted_eigs(M_p)

print("\nAfter relabeling equivalent ligands (C4 rotation):")
print("Sorted eigenvalues:\n", np.round(eigs_p,6))
print("\nMax abs difference between eigenvalue descriptors:", np.max(np.abs(eigs-eigs_p)))
print("Raw QMI matrices identical (should be FALSE, order changed)?", np.allclose(M, M_p))
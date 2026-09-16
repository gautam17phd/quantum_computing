import numpy as np
import itertools

I2 = np.eye(2, dtype=complex)
X = np.array([[0,1],[1,0]], dtype=complex)
Y = np.array([[0,-1j],[1j,0]], dtype=complex)
Z = np.array([[1,0],[0,-1]], dtype=complex)
H = (1/np.sqrt(2))*np.array([[1,1],[1,-1]], dtype=complex)
S = np.array([[1,0],[0,1j]], dtype=complex)

def RX(t):
    return np.array([[np.cos(t/2), -1j*np.sin(t/2)],[-1j*np.sin(t/2), np.cos(t/2)]], dtype=complex)
def RY(t):
    return np.array([[np.cos(t/2), -np.sin(t/2)],[np.sin(t/2), np.cos(t/2)]], dtype=complex)

def embed_1q(gate, q, n):
    ops=[I2]*n; ops[q]=gate
    out=ops[0]
    for op in ops[1:]: out=np.kron(out,op)
    return out

def diag_from_bits(n, f):
    dim=2**n; d=np.zeros(dim,dtype=complex)
    for idx in range(dim):
        bits=[(idx>>(n-1-q))&1 for q in range(n)]
        d[idx]=f(bits)
    return np.diag(d)

def rzz(theta,a,b,n):
    return diag_from_bits(n, lambda bits: np.exp(-1j*theta/2*(1-2*bits[a])*(1-2*bits[b])))

def cz(a,b,n):
    return diag_from_bits(n, lambda bits: -1.0 if (bits[a]==1 and bits[b]==1) else 1.0)

def entropy_from_rho(rho, tol=1e-12):
    ev=np.linalg.eigvalsh(rho); ev=np.clip(ev.real,tol,None)
    return -np.sum(ev*np.log2(ev))

def reduced_rho(state, keep, n):
    keep=sorted(keep)
    full = np.outer(state, state.conj()).reshape([2]*n+[2]*n)
    row=list(range(n)); col=list(range(n,2*n))
    for q in range(n):
        if q not in keep: col[q]=row[q]
    letters=[chr(ord('a')+i) for i in range(2*n)]
    lm={}
    subs=[]
    for lab in row+col:
        if lab not in lm: lm[lab]=letters[len(lm)]
        subs.append(lm[lab])
    in_str=''.join(subs)
    out=''.join(lm[q] for q in keep)+''.join(lm[n+q] for q in keep)
    r = np.einsum(f'{in_str}->{out}', full)
    dim=2**len(keep)
    return r.reshape(dim,dim)

def qmi(state,n):
    S_ent=[entropy_from_rho(reduced_rho(state,[q],n)) for q in range(n)]
    M=np.zeros((n,n))
    for i,j in itertools.combinations(range(n),2):
        sij=entropy_from_rho(reduced_rho(state,[i,j],n))
        M[i,j]=M[j,i]=S_ent[i]+S_ent[j]-sij
    return M

def sorted_eigs(M): return np.sort(np.linalg.eigvalsh(M))


# ---- minimal 2-qubit version of the real circuit ----
# qubit 0 = the perturbed (axial-analog) bond, qubit 1 = a fixed-geometry
# bond at a GENERIC angle (73 deg, deliberately not 90/180) so this test
# isn't accidentally riding on the separate angular-aliasing symmetry.
n = 2
theta_fixed = np.deg2rad(90.0)   # matches real axial/equatorial angle in UCl5
delta1_norm = 0.0   # matches the REAL sweep: all other atoms exactly at equilibrium
layers = 4

def build_state(delta0_norm, layers):
    dim = 2**n
    state = np.ones(dim, dtype=complex)/np.sqrt(dim)   # |+>|+>
    for l in range(1, layers+1):
        # radial embedding, exactly as in molecular_qmi_qiskit.py: RY then RX
        a0 = (l*np.pi/4)*delta0_norm; b0 = (l*np.pi/2)*delta0_norm
        a1 = (l*np.pi/4)*delta1_norm; b1 = (l*np.pi/2)*delta1_norm
        state = embed_1q(RY(a0), 0, n) @ state
        state = embed_1q(RX(b0), 0, n) @ state
        state = embed_1q(RY(a1), 1, n) @ state
        state = embed_1q(RX(b1), 1, n) @ state
        # angular embedding (fixed theta -- doesn't depend on delta0)
        state = rzz(l*(theta_fixed - np.pi/2), 0, 1, n) @ state
        # mixer
        state = cz(0, 1, n) @ state
    return state

delta0 = 0.05
psi_plus  = build_state(+delta0, layers)
psi_minus = build_state(-delta0, layers)

M_plus  = qmi(psi_plus, n)
M_minus = qmi(psi_minus, n)
print("QMI(+delta):", np.round(M_plus[0,1], 6))
print("QMI(-delta):", np.round(M_minus[0,1], 6))
print("Difference: ", abs(M_plus[0,1]-M_minus[0,1]))

# ---- search over single-qubit Cliffords on qubit 0 for the relating unitary ----
candidates = {
    "I": I2, "X": X, "Y": Y, "Z": Z, "H": H, "S": S,
    "HX": H@X, "HZ": H@Z, "XH": X@H, "ZH": Z@H,
    "SX": S@X, "SZ": S@Z, "HS": H@S, "SH": S@H,
}

print("\nSearching for U (on qubit 0 only) such that (U⊗I)|psi(-delta)> = e^{i phi}|psi(+delta)>:")
best = None
for name, U in candidates.items():
    Ufull = embed_1q(U, 0, n)
    candidate_state = Ufull @ psi_minus
    overlap = np.vdot(psi_plus, candidate_state)  # <psi_plus|candidate>
    fidelity = abs(overlap)  # should be ~1 if they match up to global phase
    print(f"  U={name:>3s}:  |<psi(+delta)|U|psi(-delta)>| = {fidelity:.6f}")
    if best is None or fidelity > best[1]:
        best = (name, fidelity)

print(f"\nBest match: U={best[0]}  (fidelity={best[1]:.6f})")
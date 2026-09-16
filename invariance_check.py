import numpy as np
import itertools

I2 = np.eye(2, dtype=complex)
X = np.array([[0,1],[1,0]], dtype=complex)
Z = np.array([[1,0],[0,-1]], dtype=complex)
ZZ = np.kron(Z, Z)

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

def reduced_rho(state, keep, n):
    keep=sorted(keep)
    full = np.outer(state, state.conj()).reshape([2]*n+[2]*n)
    row=list(range(n)); col=list(range(n,2*n))
    for q in range(n):
        if q not in keep: col[q]=row[q]
    letters=[chr(ord('a')+i) for i in range(2*n)]
    lm={}; subs=[]
    for lab in row+col:
        if lab not in lm: lm[lab]=letters[len(lm)]
        subs.append(lm[lab])
    in_str=''.join(subs)
    out=''.join(lm[q] for q in keep)+''.join(lm[n+q] for q in keep)
    r = np.einsum(f'{in_str}->{out}', full)
    dim=2**len(keep)
    return r.reshape(dim,dim)

def expectation_matrix(state, n):
    C = np.zeros((n,n))
    for i in range(n):
        rho_i = reduced_rho(state, [i], n)
        C[i,i] = np.real(np.trace(rho_i @ Z))
    for i,j in itertools.combinations(range(n),2):
        rho_ij = reduced_rho(state, [i,j], n)
        C[i,j] = C[j,i] = np.real(np.trace(rho_ij @ ZZ))
    return C

def sorted_eigs(M): return np.sort(np.linalg.eigvalsh(M))


# ---- same octahedral UCl6-like test as before, with the CZ-fixed mixer ----
def build_state(bond_r_norm, angle_pairs, layers, n):
    dim = 2**n
    state = np.ones(dim, dtype=complex)/np.sqrt(dim)
    for l in range(1, layers+1):
        for q in range(n):
            g = RX((l*np.pi/2)*bond_r_norm[q]) @ RY((l*np.pi/4)*bond_r_norm[q])
            state = embed_1q(g, q, n) @ state
        for (i,j,theta) in angle_pairs:
            state = rzz(l*(theta-np.pi/2), i, j, n) @ state
        for (i,j,_) in angle_pairs:
            state = cz(i, j, n) @ state
    return state

n = 6
rng = np.random.default_rng(0)
base_r = 2.5 + 0.08*rng.standard_normal(n)
r_eq = 2.5
bond_r_norm = (base_r - r_eq)/r_eq

axes = {0:'+x',1:'-x',2:'+y',3:'-y',4:'+z',5:'-z'}
def ideal_angle(i,j):
    ai, aj = axes[i], axes[j]
    return np.pi if ai[1]==aj[1] else np.pi/2

angle_perturb = 0.05*rng.standard_normal((n,n))
angle_pairs = [(i,j, ideal_angle(i,j)+angle_perturb[i,j]) for i in range(n) for j in range(i+1,n)]

layers = 3
state = build_state(bond_r_norm, angle_pairs, layers, n)
C = expectation_matrix(state, n)
descriptor = sorted_eigs(C)
print("Expectation matrix:\n", np.round(C,4))
print("Descriptor (sorted eigenvalues):\n", np.round(descriptor,6))

# relabel: swap qubits 1 and 3 (same style as earlier tests -- swap physical
# entities, preserving control/target-style identities properly this time
# since we already know how that bug bites)
perm = {0:0, 1:3, 3:1, 2:2, 4:4, 5:5}
bond_r_norm_p = np.zeros(n)
for old,new in perm.items():
    bond_r_norm_p[new] = bond_r_norm[old]
angle_pairs_p = [(perm[i], perm[j], theta) for (i,j,theta) in angle_pairs]

state_p = build_state(bond_r_norm_p, angle_pairs_p, layers, n)
C_p = expectation_matrix(state_p, n)
descriptor_p = sorted_eigs(C_p)

print("\nAfter relabeling (swap qubits 1,3):")
print("Descriptor:\n", np.round(descriptor_p,6))
print("Max |difference|:", np.max(np.abs(descriptor-descriptor_p)))
print("Raw matrices identical (should be False)?", np.allclose(C, C_p))
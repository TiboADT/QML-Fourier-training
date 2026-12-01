# Exact checks (n = 2, k = 2), ansatz = r i.i.d. repetitions, no closing layer:
#  (T)  DeltaF(r) = ||(M_L - P)^r||^2                                  r >= 1
#  (D)  DeltaF(r) = (dim V_per - 2) + ||M_L^r (I - E)||^2               r >= 1
#  (M)  DeltaF(r) non-increasing;  (R) slope of log(DeltaF - plateau) = 2 log rho'
import numpy as np
d = 4; D = d**4; I2 = np.eye(2); Id = np.eye(D)
def rx(t): c,s=np.cos(t/2),np.sin(t/2); return np.array([[c,-1j*s],[-1j*s,c]])
def ry(t): c,s=np.cos(t/2),np.sin(t/2); return np.array([[c,-s],[s,c]], dtype=complex)
def rz(t): return np.diag([np.exp(-1j*t/2), np.exp(1j*t/2)])
def on(g, q): return np.kron(g, I2) if q == 0 else np.kron(I2, g)
CX = np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]], dtype=complex)
CZ = np.diag([1,1,1,-1]).astype(complex)
def tau(U): return np.kron(np.kron(U, U), np.kron(U.conj(), U.conj()))
GRID = np.arange(5) * 2*np.pi/5          # exact quadrature (trig. degree <= 2 per angle)
def M_rot(g, q): return sum(tau(on(g(t), q)) for t in GRID) / len(GRID)
S = np.zeros((d*d, d*d))
for i in range(d):
    for j in range(d): S[i*d+j, j*d+i] = 1
Q,_ = np.linalg.qr(np.stack([np.eye(d*d).reshape(-1), S.reshape(-1)], 1)); P = Q @ Q.conj().T

def M_layer(rots, ent):
    M = Id.astype(complex)
    for g in rots:
        for q in (0, 1):
            M = M_rot(g, q) @ M
    for U in ent:
        M = tau(U) @ M
    return M

def analyse(name, rots, ent, R=14):
    ML = M_layer(rots, ent)
    w, V = np.linalg.eig(ML)
    uni = np.abs(w) > 1 - 1e-9
    Qp, _ = np.linalg.qr(V[:, uni]); E = Qp @ Qp.conj().T
    rest = np.abs(w[~uni]); rho_p = rest.max() if len(rest) else 0.0
    plateau = uni.sum() - 2
    A = ML - P
    dF, eT, eD = [], 0.0, 0.0
    for r in range(1, R + 1):
        Mr = np.linalg.matrix_power(ML, r)
        f = np.real(np.trace(Mr.conj().T @ Mr)) - 2
        dF.append(f)
        eT = max(eT, abs(f - np.linalg.norm(np.linalg.matrix_power(A, r))**2))
        eD = max(eD, abs(f - plateau - np.linalg.norm(Mr @ (Id - E))**2))
    dF = np.array(dF); rs = np.arange(1, R + 1)
    ph = sorted(set(np.round(np.angle(w[uni]) / np.pi, 6) + 0.0))
    print(f"\n{name}")
    print(f"  unimodular eigenvalues: {uni.sum()} (phases/pi {ph}), eigenvalue-1 multiplicity {(np.abs(w-1)<1e-9).sum()}")
    print(f"  rho' = {rho_p:.6f}, plateau dim(V_per) - 2 = {plateau}")
    print(f"  DeltaF(r), r=1,2,3,6,14: {np.round(dF[[0,1,2,5,13]], 8)}")
    print(f"  max error (T) {eT:.1e}, (D) {eD:.1e}, non-increasing: {bool(np.all(np.diff(dF) <= 1e-10))}")
    tail = dF - plateau
    ok = tail > 1e-11
    if rho_p > 0 and ok.sum() >= 4:
        sl = np.polyfit(rs[ok][2:], np.log(tail[ok][2:]), 1)[0]
        print(f"  slope log(DeltaF - plateau) = {sl:.4f}  vs 2 log rho' = {2*np.log(rho_p):.4f}")

analyse("21010-like: RX RZ + CNOT", [rx, rz], [CX])
analyse("31010-like: RZ RY RZ + CNOT", [rz, ry, rz], [CX])
analyse("11010-like: RY + CNOT (real, periodic)", [ry], [CX])
analyse("local, a=2: RX RZ, no entangler (or all-to-all CZ)", [rx, rz], [])
analyse("local, a=1: RY, no entangler", [ry], [])

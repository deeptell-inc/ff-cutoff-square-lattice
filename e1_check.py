"""E1: explicit frustration-free cutoff N=4 for qubits on the open square lattice.

Checks the theorem of e1_qubit_ff_cutoff.md on an enumerated pool of instances:
  * exact kernel dimension of H_{Lx x Ly} (linear algebra mod a prime, Gaussian-integer data;
    kernel = 0 mod p is a rigorous proof of non-FF),
  * an independent dense float diagonalisation at 3x3 (physics definition h = 1 - P_K),
  * the product-state certificate from the proof, verified bond by bond on a 12x12 lattice.

An instance is a pair (Kx, Ky) of allowed subspaces K = ker h of C^2 (x) C^2,
ordered left(x)right for horizontal bonds and bottom(x)top for vertical bonds.

Run:  python e1_check.py          (full pool, a few minutes on 8 cores)
      python e1_check.py --quick  (every 7th instance)
"""
import itertools
import sys
from multiprocessing import Pool

import numpy as np

# ---------------------------------------------------------------- arithmetic mod p
def _prime_1mod4(start):
    n = start
    while True:
        if n % 4 == 1 and all(n % q for q in range(2, int(n**0.5) + 1)):
            return n
        n += 1

P = _prime_1mod4(1 << 22)  # small enough that int64 sums of products never overflow
IOTA = next(x for x in (pow(g, (P - 1) // 4, P) for g in range(2, 100)) if x * x % P == P - 1)


def to_mod(A):
    """Gaussian-integer complex array -> GF(P) via i -> IOTA (a ring homomorphism)."""
    A = np.asarray(A, dtype=complex)
    return (np.rint(A.real).astype(np.int64) + IOTA * np.rint(A.imag).astype(np.int64)) % P


def null_mod(M):
    """Basis (n x k) of {x : M x = 0} over GF(P)."""
    M = np.array(M, dtype=np.int64) % P
    rows, n = M.shape
    piv, r = [], 0
    for c in range(n):
        if r == rows:
            break
        nz = np.nonzero(M[r:, c])[0]
        if len(nz) == 0:
            continue
        M[[r, r + nz[0]]] = M[[r + nz[0], r]]
        M[r] = M[r] * pow(int(M[r, c]), P - 2, P) % P
        oth = np.nonzero(M[:, c])[0]
        oth = oth[oth != r]
        M[oth] = (M[oth] - np.outer(M[oth, c], M[r])) % P
        piv.append(c)
        r += 1
    free = [c for c in range(n) if c not in set(piv)]
    B = np.zeros((n, len(free)), dtype=np.int64)
    for k, f in enumerate(free):
        B[f, k] = 1
        B[piv, k] = (-M[: len(piv), f]) % P
    return B


def chain_kernel(W, d, n):
    """Kernel basis (d^n x k) of an open n-site chain; W = annihilator rows (r x d*d) of the
    allowed two-site subspace, acting on (site j) (x) (site j+1)."""
    N = np.eye(d, dtype=np.int64)
    for j in range(1, n):
        cand = np.kron(N, np.eye(d, dtype=np.int64))
        if W.shape[0] == 0:
            N = cand
            continue
        T = cand.reshape(d ** (j - 1), d * d, cand.shape[1])
        M = (np.einsum("rq,aqc->arc", W, T) % P).reshape(-1, cand.shape[1])
        N = cand @ null_mod(M) % P
        if N.shape[1] == 0:
            break
    return N


def kernel_dim(Kx, Ky, Lx, Ly):
    """dim of the common kernel on the Lx x Ly open lattice, over GF(P) (>= true dim)."""
    Wx, Wy = null_mod(to_mod(Kx).T).T, null_mod(to_mod(Ky).T).T
    # "kernel = 0 mod p  =>  kernel = 0" needs K to keep its rank mod p (W is then the reduction of K's annihilator)
    assert Wx.shape[0] == 4 - np.linalg.matrix_rank(Kx) and Wy.shape[0] == 4 - np.linalg.matrix_rank(Ky)
    Bx, By = chain_kernel(Wx, 2, Lx), chain_kernel(Wy, 2, Ly)
    if Bx.shape[1] == 0 or By.shape[1] == 0:
        return 0
    # treat one row (or column) as an effective site; pick the cheaper orientation
    if Bx.shape[1] ** Ly > By.shape[1] ** Lx:
        Bx, Wy, Lx, Ly = By, Wx, Ly, Lx
    m = Bx.shape[1]
    pair = (np.kron(Bx, Bx) % P).reshape((2,) * (2 * Lx) + (m * m,))
    rows = []
    for i in range(Lx):  # bond between qubit i of the lower row and qubit i of the upper row
        T = np.moveaxis(pair, (i, Lx + i), (0, 1)).reshape(4, -1, m * m)
        rows.append((np.einsum("rq,qac->rac", Wy, T) % P).reshape(-1, m * m))
    K2 = null_mod(np.vstack(rows))
    W2 = null_mod(K2.T).T
    return chain_kernel(W2, m, Ly).shape[1]


# ---------------------------------------------------------------- float side
def h_of(K):
    """Projector onto the forbidden subspace K^perp (Hermitian complement): the local term."""
    Q, _ = np.linalg.qr(np.asarray(K, dtype=complex))
    return np.eye(4) - Q @ Q.conj().T


def ed_dim(Kx, Ky, Lx, Ly, tol=1e-8):
    """Ground-space dimension at energy 0 by dense diagonalisation (independent of the mod-p path)."""
    n = Lx * Ly
    eye = np.eye(2**n, dtype=complex).reshape((2,) * n + (2**n,))
    H = np.zeros((2**n, 2**n), dtype=complex)
    for j in range(Ly):
        for i in range(Lx):
            s = i + Lx * j
            for K, t, ok in ((Kx, s + 1, i + 1 < Lx), (Ky, s + Lx, j + 1 < Ly)):
                if ok:
                    out = np.tensordot(h_of(K).reshape(2, 2, 2, 2), eye, axes=([2, 3], [s, t]))
                    H += np.moveaxis(out, (0, 1), (s, t)).reshape(2**n, 2**n)
    return int(np.sum(np.linalg.eigvalsh(H) < tol))


J = np.array([[0, 1], [-1, 0]], dtype=complex)
TOL = 1e-6


def eq(a, b):
    return abs(a[0] * b[1] - a[1] * b[0]) < TOL * np.linalg.norm(a) * np.linalg.norm(b)


def _ab(m):
    """rank-1 matrix a b^T -> rays (a, b)."""
    return m[:, np.argmax(np.linalg.norm(m, axis=0))], m[np.argmax(np.linalg.norm(m, axis=1)), :]


def classify(K):
    """R(K) = {(a,b) in P^1 x P^1 : a (x) b in K}, from a float basis K (4 x k) only."""
    k = K.shape[1]
    if k == 4:
        return ("all",)
    if k == 0:
        return ("empty",)
    if k == 3:
        M = np.linalg.svd(K.T)[2][3].conj().reshape(2, 2)  # a^T M b = 0  <=>  a (x) b in K
        if abs(np.linalg.det(M)) > 1e-9 * np.linalg.norm(M) ** 2:
            return ("mob", J @ M.T)  # b = T a
        u, v = _ab(M)
        return ("cross", J @ u, J @ v)  # a = p or b = q
    if k == 1:
        m = K[:, 0].reshape(2, 2)
        if abs(np.linalg.det(m)) > 1e-9 * np.linalg.norm(m) ** 2:
            return ("empty",)
        return ("fin", [_ab(m)])
    k1, k2 = K[:, 0].reshape(2, 2), K[:, 1].reshape(2, 2)
    al, ga = np.linalg.det(k1), np.linalg.det(k2)
    be = np.linalg.det(k1 + k2) - al - ga  # det(s k1 + t k2) = al s^2 + be s t + ga t^2
    scale = abs(al) + abs(be) + abs(ga)
    if scale < 1e-9:  # every vector of K is a product: a (x) C^2 or C^2 (x) b
        if np.linalg.matrix_rank(np.hstack([k1, k2]), tol=1e-9) == 1:
            return ("half", "L", _ab(k1)[0])
        return ("half", "R", _ab(k1)[1])
    disc = be * be - 4 * al * ga
    if abs(disc) < 1e-9 * scale**2:
        roots = [(-be, 2 * al) if abs(al) + abs(be) > 1e-9 * scale else (1, 0)]
    else:
        sq = np.sqrt(disc)
        roots = [max(((-be + e * sq, 2 * al), (2 * ga, -be - e * sq)), key=lambda r: abs(r[0]) + abs(r[1]))
                 for e in (1, -1)]
    return ("fin", [_ab(s * k1 + t * k2) for s, t in roots])


def rel(t, a, b):
    if t[0] == "all":
        return True
    if t[0] == "mob":
        return eq(t[1] @ a, b)
    if t[0] == "cross":
        return eq(a, t[1]) or eq(b, t[2])
    if t[0] == "fin":
        return any(eq(a, x) and eq(b, y) for x, y in t[1])
    if t[0] == "half":
        return eq(a if t[1] == "L" else b, t[2])
    return False


def _orbit(A, r, n):
    out = [np.asarray(r, dtype=complex)]
    for _ in range(n - 1):
        w = A @ out[-1]
        out.append(w / np.linalg.norm(w))
    return out


def _uniform(r):
    return lambda Lx, Ly: np.tile(np.asarray(r, dtype=complex), (Lx, Ly, 1))


def _transpose(g):
    return g and (lambda Lx, Ly: g(Ly, Lx).transpose(1, 0, 2))


def _fin_case(tx, ty):
    """ty finite: columns live on the cycles Z of the digraph a_i -> b_i (proof, Lemma 4)."""
    pairs = ty[1]
    Z, sig = [], []
    for a, b in pairs:
        if eq(a, b):
            Z.append(a)
            sig.append(len(Z) - 1)
    if len(pairs) == 2 and eq(pairs[0][1], pairs[1][0]) and eq(pairs[1][1], pairs[0][0]) and not Z:
        Z, sig = [pairs[0][0], pairs[1][0]], [1, 0]
    ok = lambda u, v: rel(tx, Z[u], Z[v]) and rel(tx, Z[sig[u]], Z[sig[v]])
    idx = range(len(Z))
    w = next(([u] for u in idx if ok(u, u)), None) or next(
        ([u, v] for u in idx for v in idx if ok(u, v) and ok(v, u)), None)
    if w is None:
        return None

    def grid(Lx, Ly):
        g = np.zeros((Lx, Ly, 2), dtype=complex)
        for i in range(Lx):
            z = w[i % len(w)]
            for j in range(Ly):
                g[i, j] = Z[z]
                z = sig[z]
        return g
    return grid


def _mob_mob(A, B):
    C = np.linalg.inv(B @ A) @ A @ B
    if np.linalg.norm(C - np.trace(C) / 2 * np.eye(2)) < 1e-9 * np.linalg.norm(C):
        cands = [np.array([1, 0], dtype=complex)]
        E = None
    else:
        E = list(np.linalg.eig(C)[1].T)
        cands = E
    for r in cands:
        if E is None or all(any(eq(x, e) for e in E) for x in (A @ r, B @ r, A @ B @ r)):
            return lambda Lx, Ly, r=r: np.array([_orbit(B, x, Ly) for x in _orbit(A, r, Lx)])
    return None


def _mob_cross(A, p, q):
    """x: b = A a;  y: bottom = p or top = q."""
    if eq(A @ p, p):
        return _uniform(p)
    if eq(A @ q, q):
        return _uniform(q)
    if eq(A @ p, q) and eq(A @ q, p):
        return lambda Lx, Ly: np.array([[x] * Ly for x in _orbit(A, q, Lx)])
    if eq(p, q) and eq(A @ A @ p, p):
        return lambda Lx, Ly: np.array([[(p, A @ p)[(i + j) % 2] for j in range(Ly)] for i in range(Lx)])
    return None


def certificate(tx, ty):
    """Product assignment valid for every Lx x Ly, as grid(Lx, Ly) -> rays, or None."""
    kx, ky = tx[0], ty[0]
    if "empty" in (kx, ky):
        return None
    for t, other in ((ty, tx), (tx, ty)):
        if t[0] == "half":
            return _uniform(t[2]) if rel(other, t[2], t[2]) else None
    if ky == "fin":
        return _fin_case(tx, ty)
    if kx == "fin":
        return _transpose(_fin_case(ty, tx))
    e0 = np.array([1, 0], dtype=complex)
    if ky == "all":
        return {"all": lambda: _uniform(e0), "cross": lambda: _uniform(tx[1]),
                "mob": lambda: (lambda Lx, Ly: np.array([[x] * Ly for x in _orbit(tx[1], e0, Lx)]))}[kx]()
    if kx == "all":
        return _transpose(certificate(ty, tx))
    if (kx, ky) == ("mob", "mob"):
        return _mob_mob(tx[1], ty[1])
    if (kx, ky) == ("mob", "cross"):
        return _mob_cross(tx[1], ty[1], ty[2])
    if (kx, ky) == ("cross", "mob"):
        return _transpose(_mob_cross(ty[1], tx[1], tx[2]))
    p, q, p2, q2 = tx[1], tx[2], ty[1], ty[2]
    if eq(p, p2) or eq(p, q2):
        return _uniform(p)
    if eq(q, p2) or eq(q, q2):
        return _uniform(q)
    if eq(p, q) and eq(p2, q2):
        return lambda Lx, Ly: np.array([[(p, p2)[(i + j) % 2] for j in range(Ly)] for i in range(Lx)])
    return None


def certificate_ok(Kx, Ky, grid):
    """Every bond of the product state lies in K (checked against K itself, not the classification)."""
    hx, hy = h_of(Kx), h_of(Ky)
    g = grid / np.linalg.norm(grid, axis=2, keepdims=True)
    Lx, Ly, _ = g.shape
    res = [np.linalg.norm(hx @ np.kron(g[i, j], g[i + 1, j])) for i in range(Lx - 1) for j in range(Ly)]
    res += [np.linalg.norm(hy @ np.kron(g[i, j], g[i, j + 1])) for i in range(Lx) for j in range(Ly - 1)]
    return max(res) < 1e-6


# ---------------------------------------------------------------- instance pool
E0, E1, U, V, W = (np.array(r, dtype=complex) for r in ((1, 0), (0, 1), (1, 1), (1, -1), (1, 1j)))
RAYS3, RAYS4 = [E0, E1, U], [E0, E1, U, V, W]
MOBS = {"I": [[1, 0], [0, 1]], "X": [[0, 1], [1, 0]], "Z": [[1, 0], [0, -1]], "S": [[1, 0], [0, 1j]],
        "D": [[1, 0], [0, 2]], "U": [[1, 1], [0, 1]], "H": [[1, 1], [1, -1]], "Y2": [[0, 1], [2, 0]],
        "G": [[1, 2], [3, 4 + 1j]], "R3": [[0, -1], [1, -1]]}
NAMES = {0: "e0", 1: "e1", 2: "u", 3: "v", 4: "w"}


def _ann3(w):
    """3-dim subspace {k : w . k = 0} (bilinear), Gaussian-integer basis."""
    pi = int(np.argmax(np.abs(w) > 0))
    cols = []
    for n in range(4):
        if n != pi:
            c = np.zeros(4, dtype=complex)
            c[n], c[pi] = w[pi], -w[n]
            cols.append(c)
    return np.array(cols).T


def relations():
    out = [("all", np.eye(4, dtype=complex)),
           ("ent3", np.array([[0, 1, -1, 0]], dtype=complex).T)]
    for name, T in MOBS.items():
        out.append((f"mob[{name}]", _ann3((np.array(T, dtype=complex).T @ J).flatten())))
    for (i, p), (j, q) in itertools.product(enumerate(RAYS4), repeat=2):
        out.append((f"cross[{NAMES[i]},{NAMES[j]}]", _ann3(np.outer(J @ p, J @ q).flatten())))
    pts = list(itertools.product(range(3), repeat=2))
    for (a1, b1), (a2, b2) in itertools.combinations(pts, 2):
        if a1 != a2 and b1 != b2:
            out.append((f"two[{NAMES[a1]}>{NAMES[b1]},{NAMES[a2]}>{NAMES[b2]}]",
                        np.array([np.kron(RAYS3[a1], RAYS3[b1]), np.kron(RAYS3[a2], RAYS3[b2])]).T))
    for a, b in pts:
        A, B, A2, B2 = RAYS3[a], RAYS3[b], RAYS3[(a + 1) % 3], RAYS3[(b + 1) % 3]
        out.append((f"one3[{NAMES[a]}>{NAMES[b]}]", np.kron(A, B).reshape(4, 1)))
        out.append((f"one2[{NAMES[a]}>{NAMES[b]}]", np.array([np.kron(A, B), np.kron(A, B2) + np.kron(A2, B)]).T))
    for a in range(3):
        out.append((f"halfL[{NAMES[a]}]", np.array([np.kron(RAYS3[a], E0), np.kron(RAYS3[a], E1)]).T))
        out.append((f"halfR[{NAMES[a]}]", np.array([np.kron(E0, RAYS3[a]), np.kron(E1, RAYS3[a])]).T))
    return out


def check(args):
    (nx, Kx), (ny, Ky), seed = args
    rng = np.random.default_rng(seed)
    mix = lambda K: K @ (rng.normal(size=(K.shape[1],) * 2) + 1j * rng.normal(size=(K.shape[1],) * 2))
    tx, ty = classify(mix(Kx)), classify(mix(Ky))  # the predictor sees only a scrambled basis of K
    cert = certificate(tx, ty)
    fin = (tx[0] == "fin", ty[0] == "fin")
    d33, d44 = kernel_dim(Kx, Ky, 3, 3), kernel_dim(Kx, Ky, 4, 4)
    errs = []
    if d33 != ed_dim(Kx, Ky, 3, 3):
        errs.append("mod-p vs float kernel dimension differ at 3x3")
    if (d44 > 0) != (cert is not None):
        errs.append("FF(4x4) != certificate")
    if cert is not None and not certificate_ok(Kx, Ky, cert(12, 12)):
        errs.append("certificate fails on 12x12")
    # sharper thresholds: 4 is needed only along a direction of finite type
    need = (4 if fin[0] else 3, 4 if fin[1] else 3)
    if need != (4, 4) and (kernel_dim(Kx, Ky, *need) > 0) != (cert is not None):
        errs.append(f"FF{need} != certificate")
    # a half-type kernel forces pure product factors directly, so its threshold 2 needs no Lemma 1
    if "half" in (tx[0], ty[0]) and (kernel_dim(Kx, Ky, 2, 2) > 0) != (cert is not None):
        errs.append("FF(2x2) != certificate (half type)")
    return nx, ny, tx[0], ty[0], d33, d44, cert is not None, errs


def main(quick=False):
    rels = relations()
    jobs = [(a, b, s) for s, (a, b) in enumerate(itertools.product(rels, repeat=2))]
    if quick:
        jobs = jobs[::7]
    with Pool() as pool:
        results = pool.map(check, jobs, chunksize=16)

    bad = [r for r in results if r[7]]
    for r in bad[:20]:
        print("MISMATCH", r[0], r[1], r[7])
    sectors, late = {}, []
    for nx, ny, kx, ky, d33, d44, cert, _ in results:
        s = sectors.setdefault(tuple(sorted((kx, ky))), [0, 0, 0])
        s[0] += 1
        s[1] += cert
        s[2] += d33 > 0 and d44 == 0
        if d33 > 0 and d44 == 0:
            late.append((nx, ny))
    print(f"prime p = {P},  instances = {len(results)},  mismatches = {len(bad)}")
    print(f"{'sector':22s} {'n':>5s} {'FF all L':>9s} {'FF(3x3) & not FF(4x4)':>22s}")
    for k, (n, c, l) in sorted(sectors.items()):
        print(f"{'/'.join(k):22s} {n:5d} {c:9d} {l:22d}")
    print(f"FF(3x3) but not FF(4x4): {len(late)} instances, e.g. {late[:3]}")

    # lower bound N >= 4 with both interactions nonzero: h_x = singlet projector, K_y = span{e0 e1, e1 u}
    d = dict(rels)
    Kx, Ky = d["mob[I]"], d["two[e0>e1,e1>u]"]
    lb = [kernel_dim(Kx, Ky, L, L) for L in (2, 3, 4)]
    print("lower-bound instance, kernel dim at L=2,3,4:", lb, "| column chain 1x4:", kernel_dim(Kx, Ky, 1, 4))
    # rank-3 entangled kernel: dimers survive only when no two bonds of that direction share a site
    dm = [kernel_dim(d["ent3"], d["all"], 2, 2), kernel_dim(d["ent3"], d["all"], 3, 3)]
    print("singlet-dimer instance, kernel dim at 2x2, 3x3:", dm)

    assert not bad
    assert all(l == 0 for k, (n, c, l) in sectors.items() if "fin" not in k), "late failure outside finite sectors"
    assert lb[1] > 0 and lb[2] == 0 and dm[0] > 0 and dm[1] == 0
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)

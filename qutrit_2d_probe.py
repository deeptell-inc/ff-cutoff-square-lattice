"""Qutrit (d = 3) nearest-neighbour pairs (K_x, K_y) on the open square lattice with both chains
frustration-free (FF) at every length and a FINITE two-dimensional lifetime T (L x L is FF iff L <= T).

Best certified value: T = 9 (classical d = 3: 2, classical d = 4: 5), for interaction ranks
(r_x, r_y) = (9 - dim K_x, 9 - dim K_y) = (2, 4), (2, 3), (2, 2) and (2, 1).
  rays    a(t) = (1, t, t^2) on the conic y^2 = xz            [ray(p, q) = (q^2, pq, p^2), t = p/q]
  K_y   = span{a(t) (x) a(t)} = Hankel tensors v_ij = h_(i+j), dim 5.  A product a (x) b lies in K_y only
          for a = b on the conic, so product columns are constant.  (K_Y[3], K_Y[2], K_Y[1] enlarge it.)
  K_x   = span{a(t_k) (x) a(t_k+1) : k = 1..8} along PATH9.  The 8 products span only 7 dimensions because
          t -> -t reverses the path (invariant pencil of (2,2)-forms through 8 points of P^1 x P^1).  Two
          (2,2)-forms without common curve meet in at most 8 points, which suggests (not proved here) that
          9 rays is the limit of this mechanism.
Nature of the obstruction: the witness has constant columns and works at any height, and the 2-row strip
of width T+1 is already frustrated, so Lx x Ly is FF iff Lx <= T or Ly = 1.  It is the classical "path
symbols + one loop symbol, constant columns" mechanism (d symbols give T = d-1) with 10 non-orthogonal
rays packed into C^3: finite T with both chains infinite, but a width threshold seen on two rows.
Certificates (default run):
  chains     c (x) c in K_x for c = (1, 1, -1);  a (x) a in K_y for a on the conic       [exact integers]
  FF T x T   product state, column i = a(t_i) on every site, checked bond by bond        [exact integers]
  (T+1)^2    the 2-row strip with T+1 columns already has kernel 0 (restriction: a zero-energy vector of
             the square restricts to zero-energy vectors of the strip).  Kernel 0 modulo two primes at
             which K_x, K_y keep their exact ranks [rigorous], and for r_y >= 2 also EXACTLY over Q
             (quadratic-algebra recursion on column super-sites, sympy integer null spaces).
Shorter paths + c (x) c give the table of T per rank profile.  One example outside the family (four rays
in general position = compressed classical 4-symbol tiling, T = 4) documents the other route.

Run:  python qutrit_2d_probe.py      (under a minute)
"""
import numpy as np

import e1_check
from e1_check import chain_kernel, null_mod
from qutrit_long_paths import _int_null     # exact primitive integer basis of a rational null space

PRIMES = (e1_check.P, 4194301)              # < 2^22.1: int64 sums of < 5e5 products cannot overflow


# ------------------------------------------------------------------ data
def ray(p, q):
    return [q * q, p * q, p * p]


def kron(a, b):
    return [x * y for x in a for y in b]


PATH9 = [ray(*t) for t in ((2, 1), (1, 2), (3, 1), (1, 3), (0, 1), (-1, 3), (-3, 1), (-1, 2), (-2, 1))]
C_OFF = [1, 1, -1]                          # off the conic; c (x) c lies in the span of the PATH9 products
HANKEL = [[1, 0, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 1, 0, 1, 0, 0],
          [0, 0, 0, 0, 0, 1, 0, 1, 0], [0, 0, 0, 0, 0, 0, 0, 0, 1]]
A01, A02 = [0, 1, 0, -1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, -1, 0, 0]
W1 = [0, 0, 1, 0, -2, 1, 1, -1, 0]          # conic form (e02 + e20 - 2 e11) + (e12 - e21); annihilates K_Y[2]
K_Y = {6: [kron(a, a) for a in PATH9[:3]], 5: [kron(a, a) for a in PATH9[:4]],      # key = rank r_y
       4: HANKEL, 3: HANKEL + [A01], 2: HANKEL + [A01, A02], 1: _int_null([W1], 9)}
N_X = {2: 9, 3: 6, 4: 5, 5: 4, 6: 3}        # r_x -> number of path rays


def K_X(n):
    """Products along the first n rays of PATH9, plus c (x) c (already in the span for n = 9)."""
    return [kron(PATH9[k], PATH9[k + 1]) for k in range(n - 1)] + ([kron(C_OFF, C_OFF)] if n < 9 else [])


# four rays in general position; classical tiling H (left -> right), V (bottom -> top), largest square 4
R4 = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]
H4 = [(0, 1), (0, 3), (1, 0), (1, 1), (2, 2), (3, 0)]
V4 = [(0, 0), (0, 3), (1, 2), (2, 0), (2, 3), (3, 1)]
TILING4 = [[1, 1, 1, 1], [2, 2, 2, 2], [0, 3, 0, 3], [0, 1, 0, 1]]    # rows bottom -> top


# ------------------------------------------------------------------ exact side (Python integers)
def ann(K):
    return _int_null([list(map(int, r)) for r in K], 9)


def inside(W, v):
    return all(sum(x * y for x, y in zip(w, v)) == 0 for w in W)


def witness_ok(Wx, Wy, g):
    """g[i][j] = integer ray at column i, row j; every bond of the product state lies in K."""
    n, m = len(g), len(g[0])
    return (all(any(g[i][j]) for i in range(n) for j in range(m))
            and all(inside(Wx, kron(g[i][j], g[i + 1][j])) for i in range(n - 1) for j in range(m))
            and all(inside(Wy, kron(g[i][j], g[i][j + 1])) for i in range(n) for j in range(m - 1)))


def cycle_ok(W, rays):
    return all(any(a) and inside(W, kron(a, rays[(k + 1) % len(rays)])) for k, a in enumerate(rays))


def chain_dims_exact(W, k, nmax):
    """Exact kernel dimensions (n = 1..nmax, stop at 0) of a chain of k-dimensional sites with integer
    relations W (rows of length k*k, index k*first + second): qutrit_long_paths.algebra_dims_exact, 3 -> k."""
    Q, Dprev, dims = [[int(i == j) for j in range(k)] for i in range(k)], 1, [k]
    while dims[-1] and len(dims) < nmax:
        D = len(Q)
        rel = [[sum(w[k * i + j] * Q[b][k * a + i] for i in range(k)) for b in range(D) for j in range(k)]
               for w in W for a in range(Dprev)]
        Q, Dprev = _int_null(rel, k * D), D
        dims.append(len(Q))
    return dims


def strip2_relations(Kx, Ky):
    """2-row strip as a chain: a column is a super-site with space K_y (index 3*bottom + top); two
    neighbouring columns must have both horizontal bonds in K_x.  Returns the exact integer relations
    (rows of length k*k) of the allowed two-column space, or None if that space is 0."""
    Wx, k = ann(Kx), len(Ky)
    assert len(ann(Ky)) == 9 - k, "rows of K_y must be independent"
    rows = []
    for w in Wx:
        for top in (0, 1):
            def comp(u, s, r):      # component of the column vector u: constrained row in state s, other row r
                return u[3 * r + s] if top else u[3 * s + r]
            for r1 in range(3):
                for r2 in range(3):
                    rows.append([sum(w[3 * s1 + s2] * comp(Ky[a], s1, r1) * comp(Ky[b], s2, r2)
                                     for s1 in range(3) for s2 in range(3)) for a in range(k) for b in range(k)])
    K2 = _int_null(rows, k * k)
    return _int_null(K2, k * k) if K2 else None


def strip2_dims_exact(Kx, Ky, nmax):
    """Exact kernel dimensions of the 2-row, n-column lattice, n = 1..nmax (stop at 0)."""
    W2 = strip2_relations(Kx, Ky)
    return chain_dims_exact(W2, len(Ky), nmax) if W2 else [len(Ky), 0]


# ------------------------------------------------------------------ modular side (GF(p), p = e1_check.P)
def ann_mod(K, r):
    W = null_mod(np.array([[int(x) % e1_check.P for x in v] for v in K], dtype=np.int64)).T
    assert W.shape[0] == r, "K changes rank mod p"
    return W


def pair_kernel(B, W, L):
    """Two neighbouring super-sites, each an L-site chain with kernel basis B (3^L x k), coupled site by
    site through W: kernel inside B (x) B, as a (k*k x m) matrix (index k*first + second)."""
    k, p = B.shape[1], e1_check.P
    N = np.eye(k * k, dtype=np.int64)
    for c in range(L):
        Bc = np.moveaxis(B.reshape((3,) * L + (k,)), c, 0).reshape(3, -1, k)               # s, rest, basis
        C = null_mod(null_mod(Bc.transpose(1, 0, 2).reshape(-1, 3 * k)).T).T.reshape(-1, 3, k)  # row space of 'rest'
        for Xw in np.einsum("wst,asb->watb", W.reshape(-1, 3, 3), C) % p:
            E = (np.einsum("atb,ctd->acbd", Xw, C) % p).reshape(-1, k * k)
            N = N @ null_mod(E @ N % p) % p
    return N


def lattice_dims(Win, Wbetween, L, nmax):
    """Kernel dimensions over GF(p) of n = 1..nmax coupled L-site chains (stop at the first 0);
    qutrit_long_paths.algebra_dims with super-sites of dimension k."""
    B, p = chain_kernel(Win, 3, L), e1_check.P
    k = B.shape[1]
    if k == 0:
        return [0]
    K2 = pair_kernel(B, Wbetween, L)
    if K2.shape[1] == 0:
        return [k, 0]
    Wt = null_mod(K2.T).T.reshape(-1, k, k)
    Q, Dprev, dims = np.eye(k, dtype=np.int64), 1, [k]
    while dims[-1] and len(dims) < nmax:
        D = Q.shape[0]
        rel = (np.einsum("wij,bai->wabj", Wt, Q.reshape(D, Dprev, k)) % p).reshape(-1, k * D)
        Q, Dprev = null_mod(rel).T, D
        dims.append(Q.shape[0])
    return dims


def strip_dims(Kx, Ky, h, nmax, columns=True):
    """[dim kernel of n super-sites, n = 1..nmax] mod both primes (must agree).  Super-site = column of
    height h (columns=True, n columns) or row of width h (n rows)."""
    out = []
    for p in PRIMES:
        e1_check.P = p
        try:
            Wx, Wy = ann_mod(Kx, len(ann(Kx))), ann_mod(Ky, len(ann(Ky)))
            out.append(lattice_dims(Wy, Wx, h, nmax) if columns else lattice_dims(Wx, Wy, h, nmax))
        finally:
            e1_check.P = PRIMES[0]
    assert out[0] == out[1]
    return out[0]


def brute_dim(Wx, Wy, Lx, Ly):
    """Kernel dimension mod p from the full constraint matrix (3^(Lx*Ly) columns): self-check only."""
    n = Lx * Ly
    idx = np.arange(3**n).reshape((3,) * n)          # axis s = Lx*row + column
    rows = []
    for s in range(n):
        for W, t, ok in ((Wx, s + 1, s % Lx + 1 < Lx), (Wy, s + Lx, s + Lx < n)):
            if ok:
                cols = np.moveaxis(idx, (s, t), (0, 1)).reshape(9, -1)
                for w in W:
                    M = np.zeros((cols.shape[1], 3**n), dtype=np.int64)
                    for q in range(9):
                        M[np.arange(cols.shape[1]), cols[q]] = w[q]
                    rows.append(M)
    return null_mod(np.vstack(rows)).shape[1]


# ------------------------------------------------------------------ report
def certify(Kx, Ky, T, grid, cx, cy, h=2, columns=True, exact=False):
    """Asserts all three certificates and returns (r_x, r_y, text)."""
    Wx, Wy = ann(Kx), ann(Ky)
    assert cycle_ok(Wx, cx) and cycle_ok(Wy, cy), "chain certificate fails"
    assert witness_ok(Wx, Wy, grid) and len(grid) == T == len(grid[0]), "product witness fails"
    dims = strip_dims(Kx, Ky, h, T + 1, columns)
    assert dims[-1] == 0 and len(dims) <= T + 1, "kernel not 0"
    if exact:
        assert strip2_dims_exact(Kx, Ky, T + 1) == dims and h == 2 and columns
    what = f"{h} x n strip" if columns else f"n x {h} strip"
    return len(Wx), len(Wy), (f"T = {T}: witness {T} x {T} ok; {what}, n = 1.. : {dims}  "
                              f"[mod {PRIMES[0]}, {PRIMES[1]}{'; exact over Q' if exact else ''}]")


def main():
    # self-check of the three kernel routines against the full constraint matrix
    Kx, Ky = K_X(9), HANKEL
    Wx, Wy = ann_mod(Kx, 2), ann_mod(Ky, 4)
    assert lattice_dims(Wy, Wx, 2, 3) == [brute_dim(Wx, Wy, n, 2) for n in (1, 2, 3)] == strip2_dims_exact(Kx, Ky, 3)
    assert lattice_dims(Wx, Wy, 3, 2)[-1] == brute_dim(Wx, Wy, 3, 2)
    print("self-check: column super-sites, row super-sites, exact strip recursion agree with the full constraint matrix")

    print("\n=== best example: T = 9, ranks (2, 4) ===")
    Kx, Ky = K_X(9), HANKEL
    print("rays of PATH9 (t = 2, 1/2, 3, 1/3, 0, -1/3, -3, -1/2, -2):", PATH9)
    print("K_y rows (Hankel):", Ky)
    print("K_x = span of the 8 products of consecutive rays; exact rank", 9 - len(ann(Kx)))
    print("    annihilator of K_x (2 forms):", ann(Kx))
    print("    chains [exact]: c (x) c in K_x, c =", C_OFF, "; a (x) a in K_y, a =", PATH9[4])
    grid = [[PATH9[i]] * 9 for i in range(9)]
    print("   ", certify(Kx, Ky, 9, grid, [C_OFF], [PATH9[4]], exact=True)[2])
    print("    cross-check, full squares mod both primes: 9 x n:", strip_dims(Kx, Ky, 9, 9),
          " 10 x n:", strip_dims(Kx, Ky, 10, 10), flush=True)
    # recursion-free: explicit kernel vectors of the chain of 5-dimensional column super-sites (5^n components)
    W2 = np.array([[x % PRIMES[0] for x in w] for w in strip2_relations(Kx, Ky)], dtype=np.int64)
    d9, d10 = chain_kernel(W2, 5, 9).shape[1], chain_kernel(W2, 5, 10).shape[1]
    assert (d9, d10) == (1, 0)
    print(f"    cross-check without the recursion (explicit vectors, mod {PRIMES[0]}): 2 x 9 strip dim {d9}, 2 x 10 strip dim {d10}",
          flush=True)

    print("\n=== conic family: K_x = first n rays of PATH9 (+ c (x) c), K_y = K_Y[r_y]; witness = constant columns ===")
    print("K_Y[3] = Hankel + (e01 - e10);  K_Y[2] = K_Y[3] + (e02 - e20);  K_Y[1] = annihilator of", W1)
    print("K_Y[5], K_Y[6] = squares of the first 4, 3 rays (only those conic rays are allowed)")
    best = {}
    for ry in (4, 3, 2, 1, 5, 6):
        for rx, n in N_X.items():
            T = min(n, {5: 4, 6: 3}.get(ry, n))
            grid = [[PATH9[i]] * T for i in range(T)]
            a, b, text = certify(K_X(n), K_Y[ry], T, grid, [C_OFF], [PATH9[0]], exact=ry >= 2)
            assert (a, b) == (rx, ry)
            best[(rx, ry)] = T
            print(f"    (r_x, r_y) = ({rx}, {ry}): {text}", flush=True)

    print("\n=== four rays in general position (compressed classical 4-symbol tiling) ===")
    Kx, Ky = [kron(R4[a], R4[b]) for a, b in H4], [kron(R4[a], R4[b]) for a, b in V4]
    assert all((a, b) in H4 for r in TILING4 for a, b in zip(r, r[1:]))
    assert all((a, b) in V4 for r, s in zip(TILING4, TILING4[1:]) for a, b in zip(r, s))
    grid = [[R4[TILING4[j][i]] for j in range(4)] for i in range(4)]
    a, b, text = certify(Kx, Ky, 4, grid, [R4[1]], [R4[0]], h=5, columns=False)
    print(f"    H = {H4}\n    V = {V4}\n    (r_x, r_y) = ({a}, {b}): {text}")

    print("\n=== best certified finite T per rank profile (rows r_x, columns r_y; transpose the lattice for r_x <-> r_y) ===")
    print("          " + "".join(f"r_y={ry:<4d}" for ry in range(1, 7)))
    for rx in N_X:
        print(f"    r_x={rx} " + "".join(f"{best[(rx, ry)]:<8d}" for ry in range(1, 7)))
    print(SEARCH_LOG)
    print("ALL CERTIFICATES VERIFIED")


SEARCH_LOG = """
=== notes ===
exactness: chain cycles, product witnesses and ranks of K are exact integer checks.  "mod p1, p2": kernel
    dimension over GF(p) at two primes where K_x, K_y keep their exact ranks; a 0 is a proof of kernel 0
    over Q (hence C), nonzero values are upper bounds only.  "exact over Q": sympy integer null spaces.
    Non-FF of the (T+1) x (T+1) square follows from the strip by restriction.  Nothing here is floating point.
general: r_x + r_y <= 2 forces T = infinity (fill the lattice site by site: each new ray of C^3 meets at most
    2 linear conditions), so (2, 1) is the smallest total rank that can have a finite T.
r_x = 1: transpose the lattice (swap K_x, K_y), e.g. ranks (1, 2) also have T = 9.
obstruction: in the conic family the witness has constant columns (valid at any height) and the 2-row strip
    of width T+1 is frustrated, so Lx x Ly is FF iff Lx <= T or Ly = 1: both chains are FF at every length
    and T is finite, but the frustration is a width threshold already visible on two rows (classical analogue:
    path symbols + one loop symbol, d symbols give T = d-1; here 10 non-orthogonal rays sit in C^3).
not proved: that the kernels equal the span of the product walks (observed: dims = number of walks), and
    that 9 rays is the limit of the conic mechanism (Bezout heuristic).

=== search log (throwaway drivers; kernel dimensions modulo the single prime 4194329; classical counts exhaustive) ===
1. Non-orthogonal symbols, 4 rays e0, e1, e2, (1,1,1) (unique up to PGL3), K = span{a_i (x) a_j : allowed};
   classical lifetimes from classical_d4.c (pairs mode), H reduced by S4 x transpose, both H and V cyclic.
   a. <= 5 allowed pairs each: 189 H-classes x 6,366 V = 1,203,174 pairs; classical T: inf 503,263,
      T=1 291,567, T=2 400,164, T=3 8,180, T>=4 none.  Quantum 4 x 4 kernel of the 8,180: zero for 7,689
      (T = 3, dim K from (3,3) to (5,5)), nonzero for 491 (T >= 3, not resolved).
   b. <= 8 allowed pairs each: 1,010 H-classes x 38,660 V = 39,046,600 pairs; classical T=4: 4,361, T=5: 34.
      Quantum 5 x 5 kernel of the 166 T=4 pairs with <= 12 allowed pairs in total: zero for 57 (T = 4,
      dim K (5,6), (5,7), (6,6) and transposes; H4, V4 above is one), nonzero for 109 (dims frozen at 2..10
      or growing, not resolved).  Quantum 6 x 6 kernel of the 34 T=5 pairs: 12 computed, all nonzero (frozen
      at 2 or growing), 22 skipped (both chain kernels > 40).  The classical d = 4 extremal instances do NOT
      compress: 8 products of 4 rays span a hyperplane, which admits extra rays.  Best of this route: T = 4.
2. Conic family, K_y = Hankel, K_x = products along a path of conic points:
   - 6 random orders of the 8 points t in {0, 1, -1, 2, -2, 1/2, -1/2, inf} (7 products, rank 2): all give
     L x n dims 2L+1, 8, 6, 5, 4, 3, 2, 1, 0, i.e. T = 8 (the 8th base point of the pencil is off the path).
   - 9-ray paths symmetric under t -> -t: 3 orders tried, 2 give T = 9, 1 (t = 2, 1, 1/2, 1/3, 0, ...) has a
     growing kernel.  240 symmetric orders (4 of the 5 values {1, 2, 1/2, 3, 1/3} in order, middle 0 or inf;
     those with rank K_x = 7) examined exactly for a rational ray c off the conic with c (x) c in K_x:
     10 have one; PATH9 is the first of them.
   - K_y = Hankel + random sparse integer vectors, K_x = PATH9, 2 x 10 strip: +1 vector: kernel 0 for 22 of
     24 (2 growing); +2 vectors: 0 for 25 of 36 (4 dependent draws, 2 frozen at 2, 5 growing); +3 vectors
     (rank 1): 0 for 4 of 24 (6 dependent, 4 frozen at 2, 10 growing).
   - rank-1 K_y = annihilator of w = (e02 + e20 - 2 e11) + a (e01 - e10) + b (e02 - e20) + c (e12 - e21),
     a, b, c in {0, 1, -1, 2} (64 forms) and 4 purely antisymmetric w: for n = 3, 4, 5, 6 path rays all 64 give
     kernel 0 on the 2 x (n+1) strip, the 4 antisymmetric ones stay alive (K_y contains every c (x) c);
     for n = 9, 46 of 68 give kernel 0 on 2 x 10 (the conic form alone, a = b = c = 0, does not).
3. Not searched: random or hill-climbing search over K without product structure; compressions with 5-7
   rays; ranks 7 and 8; any mechanism beyond the 8-point limit of two (2,2)-forms.  T = 9 is therefore a
   certified lower bound for the largest finite genuinely two-dimensional qutrit lifetime, not a maximum.
"""

if __name__ == "__main__":
    main()

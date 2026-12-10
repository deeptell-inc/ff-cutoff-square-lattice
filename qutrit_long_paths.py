"""Qutrit chains that are frustration-free up to N+1 sites and frustrated at N+2, for N = 8, 9, 10.

K = span{a_k (x) a_{k+1} : k = 1..N} is 6-dimensional although it contains N > 6 product vectors
along a path of N+1 rays.  The product state a_1 (x) ... (x) a_{N+1} is a zero-energy state on N+1
sites; on N+2 sites the kernel is 0.  Hence L(3) >= N+2.

Certificate (exact, no floating point), for a small prime p:
  * basis rays b_0..b_6 with integer entries except m = N-6 unknowns theta; W(theta) = annihilator
    of span{b_i (x) b_{i+1}};  the path is extended to the right/left by null vectors of the 3x3
    matrices R(a) = W(a (x) .), L(b) = W(. (x) b), which requires m determinants F(theta) = 0;
  * theta0 with F(theta0) = 0 mod p and Jacobian of F nonsingular mod p (computed from values
    mod p^2).  Hensel's lemma gives a root theta* in Z_p^m reducing to theta0; it is an isolated
    root of a polynomial system over Z, hence algebraic, so the example lives in a number field
    and (after an embedding) over C;
  * all ranks used (rank K = 6, rank 2 of each singular 3x3 matrix) hold mod p, so the reduction
    of the true example is the computed one, and "kernel 0 mod p" at N+2 sites implies kernel 0.

Third family (SQ_CERTS): product paths of 13 rays when z (x) z is forbidden (same kind of Hensel
certificate, polynomial system written out in the section "product paths in the z (x) z family").

Second family (INT_EXAMPLES): K with integer entries and no product structure; the kernel
dimensions are computed exactly over Q in the quadratic algebra (algebra_dims_exact) and the last
zero-energy vector is reconstructed as an integer vector.  The r = 3 example lives to 13 sites.

Run:  python qutrit_long_paths.py            verify the stored certificates
      python qutrit_long_paths.py --find 9   brute-force search for new ones (minutes for N = 10)
      python qutrit_long_paths.py --sqfind --p 13 --seeds 3   search for 13-ray paths in the z (x) z family
      python qutrit_long_paths.py --roots11  all roots mod 23 of the N = 11 path system, by chain lifetime
      python qutrit_long_paths.py --census2 3  every algebra with 3 relations over F_2 (exhaustive)
      python qutrit_long_paths.py --probe    lifetimes of random sparse integer K (no product structure)
      python qutrit_long_paths.py --climb 6  hill climbing on the lifetime among 6-dimensional integer K
"""
import itertools
import sys
from multiprocessing import Pool

import numpy as np

import e1_check

# N: (p, fixed integer entries of b_0..b_6, theta0)   -- filled in by --find
CERTS = {
    8: (31, [[1, 25, 2], [1, 5, 7], [1, 5, 24], [1, 26, 18], [1, 1, 2], [1, 10, 13], [1, 19, 14]], [4, 2]),
    9: (31, [[1, 14, 15], [1, 23, 29], [1, 1, 4], [1, 25, 29], [1, 7, 9], [1, 26, 13], [1, 8, 25]], [20, 7, 23]),
    10: (31, [[1, 20, 24], [1, 0, 25], [1, 14, 15], [1, 19, 8], [1, 30, 1], [1, 8, 11], [1, 17, 12]], [2, 2, 19, 18]),
}


def ann(vecs, q, p):
    """Rows w (reduced form) with w . v = 0 mod q for all v in vecs (6 vectors of length 9);
    None if the vectors are dependent mod p.  Pivots are units, so this works for q = p^2."""
    M = [list(v) for v in vecs]
    piv = []
    for c in range(9):
        r = len(piv)
        if r == len(M):
            break
        k = next((i for i in range(r, len(M)) if M[i][c] % p), None)
        if k is None:
            continue
        M[r], M[k] = M[k], M[r]
        inv = pow(M[r][c], -1, q)
        M[r] = [x * inv % q for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c]:
                f = M[i][c]
                M[i] = [(x - f * y) % q for x, y in zip(M[i], M[r])]
        piv.append(c)
    if len(piv) < len(M):
        return None
    out = []
    for f in (c for c in range(9) if c not in piv):
        w = [0] * 9
        w[f] = 1
        for i, c in enumerate(piv):
            w[c] = -M[i][f] % q
        out.append(w)
    return out


def det3(A, q):
    return (A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
            + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0])) % q


def null3(A, q, p):
    """Cross product of two rows: the null vector when det A = 0 and rank A = 2 (None if rank < 2 mod p)."""
    for i, j in ((0, 1), (0, 2), (1, 2)):
        u, v = A[i], A[j]
        c = [(u[1] * v[2] - u[2] * v[1]) % q, (u[2] * v[0] - u[0] * v[2]) % q, (u[0] * v[1] - u[1] * v[0]) % q]
        if any(x % p for x in c):
            return c
    return None


def rmat(W, a, q):   # R c = W (a (x) c)
    return [[sum(w[3 * s + j] * a[s] for s in range(3)) % q for j in range(3)] for w in W]


def lmat(W, b, q):   # L x = W (x (x) b)
    return [[sum(w[3 * j + t] * b[t] for t in range(3)) % q for j in range(3)] for w in W]


FREE = [(6, 1), (0, 1), (6, 2), (0, 2), (5, 1), (1, 1)]  # (ray, coordinate) of the unknowns theta_1..


def system(fixed, theta, q, p, stop_at_nonzero=False):
    """F(theta) mod q and the full ray path (left extensions, b_0..b_6, right extensions)."""
    b = [list(r) for r in fixed]
    for (i, c), t in zip(FREE, theta):
        b[i][c] = t
    W = ann([[x * y % q for x in b[i] for y in b[i + 1]] for i in range(6)], q, p)
    if W is None:
        return None, None
    F, left, right = [], [], []
    for k in range(len(theta)):  # alternate: right, left, right, left
        if k % 2 == 0:
            A = rmat(W, (right[-1] if right else b[6]), q)
        else:
            A = lmat(W, (left[-1] if left else b[0]), q)
        F.append(det3(A, q))
        if stop_at_nonzero and F[-1] % p:
            return F, None
        c = null3(A, q, p)
        if c is None:
            return None, None
        (right if k % 2 == 0 else left).append(c)
    return F, left[::-1] + b + right


def chain_dims(path, p, nmax):
    """Kernel dimensions mod p of the chain with K = span of the path's product vectors."""
    e1_check.P = p  # ponytail: reuse the mod-P helpers of e1_check with another prime (module global)
    try:
        K = np.array([[x * y % p for x in path[k] for y in path[k + 1]] for k in range(len(path) - 1)], dtype=np.int64).T
        W = e1_check.null_mod(K.T).T
        out = []
        for n in range(1, nmax + 1):
            out.append(e1_check.chain_kernel(W, 3, n).shape[1])
            if out[-1] == 0 or (n >= 6 and out[-1] >= out[-2]):  # not shrinking: a cycle, FF forever
                break
        return W.shape[0], out
    finally:
        e1_check.P = P0


P0 = e1_check.P


def certify(N, p, fixed, theta0, verbose=True):
    """All checks of the docstring; returns the kernel dimensions or None."""
    m = N - 6
    assert m == len(theta0) and all(0 <= x < p for r in fixed for x in r)
    F, path = system(fixed, theta0, p, p)
    if F is None or any(F):
        return None
    q = p * p
    F0, _ = system(fixed, theta0, q, p)
    J = []
    for i in range(m):
        Fi, _ = system(fixed, [t + p * (j == i) for j, t in enumerate(theta0)], q, p)
        J.append([((a - b) % q) // p for a, b in zip(Fi, F0)])  # column i of the Jacobian mod p
    if _det_mod(J, p) == 0:  # det J = det J^T
        return None
    assert len(path) == N + 1
    r, dims = chain_dims(path, p, N + 3)
    if r != 3 or len(dims) != N + 2 or dims[-1] != 0:   # rank K = 6, alive at N+1 sites, dead at N+2
        return None
    if verbose:
        print(f"N = {N}, p = {p}: theta0 = {theta0}, det(Jacobian) = {_det_mod(J, p)} mod p != 0")
        print(f"   kernel dims mod p, n = 1.. : {dims}")
        print(f"   => FF at {N + 1} sites (product state), not FF at {N + 2} sites:  L(3) >= {N + 2}")
    return dims


def _det_mod(J, p):
    M, d = [list(r) for r in J], 1
    for c in range(len(M)):
        k = next((i for i in range(c, len(M)) if M[i][c] % p), None)
        if k is None:
            return 0
        if k != c:
            M[c], M[k], d = M[k], M[c], -d
        d = d * M[c][c] % p
        inv = pow(M[c][c], -1, p)
        for i in range(c + 1, len(M)):
            f = M[i][c] * inv % p
            M[i] = [(x - f * y) % p for x, y in zip(M[i], M[c])]
    return d % p


def _scan(args):
    N, p, fixed, t1 = args
    hits = []
    for rest in itertools.product(range(p), repeat=N - 7):
        theta = (t1,) + rest
        F, path = system(fixed, theta, p, p, stop_at_nonzero=True)
        if F is not None and path is not None and not any(F):
            hits.append(list(theta))
    return hits


def roots11(p=23, seeds=3):
    """Every root mod p of the N = 11 system (isolated or not), classified by chain lifetime mod p."""
    with Pool() as pool:
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            fixed = [[1] + [int(x) for x in rng.integers(0, p, size=2)] for _ in range(7)]
            hits = [h for hs in pool.map(_scan, [(11, p, fixed, t) for t in range(p)]) for h in hs]
            count, series = {}, {}
            for h in hits:
                dims = chain_dims(system(fixed, h, p, p)[1], p, 15)[1]
                key = len(dims) - 1 if dims[-1] == 0 else "alive"
                count[key] = count.get(key, 0) + 1
                if key != "alive":
                    series[tuple(dims)] = series.get(tuple(dims), 0) + 1
            print(f"seed {seed}: {len(hits)} roots mod {p}; lifetime mod p: {count}", flush=True)
            for d, c in sorted(series.items()):
                print(f"    {c:3d} x dims {list(d)}", flush=True)


def find(N, p, seeds):
    """Brute force over theta in F_p^m for random fixed rays; prints certificates that pass."""
    total = 0
    with Pool() as pool:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            fixed = [[1] + [int(x) for x in rng.integers(0, p, size=2)] for _ in range(7)]
            hits = [h for hs in pool.map(_scan, [(N, p, fixed, t) for t in range(p)]) for h in hs]
            good = [h for h in hits if certify(N, p, fixed, h, verbose=False)]
            total += len(hits)
            print(f"seed {seed}: {len(hits)} roots mod {p}, {len(good)} pass all checks", flush=True)
            for h in good[:1]:
                print(f"    {N}: ({p}, {fixed}, {h}),", flush=True)
    print(f"N = {N}, p = {p}: {total} roots mod p over {len(seeds)} random systems")


# ------------------------------------------------------------------ integer examples, exact over Q
# rows span K (index 3*i + j for e_i (x) e_j); found by --climb / --probe below
INT_EXAMPLES = {  # r: (lifetime, rows of K)
    3: (13, [[0, 0, 2, 1, 0, 0, -1, 0, 0], [2, -1, 0, 0, 0, 0, 0, -1, 0], [-1, 0, 0, 0, 1, 2, 0, 0, 0],
             [0, 0, -1, 1, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, -1, 0, 0], [0, 2, 0, 0, 0, 0, 0, 0, 0]]),
    4: (7, [[2, 0, 1, 0, 0, 0, 0, 1, 0], [0, 0, 0, 1, 0, 0, 0, 0, 0], [0, -1, 0, 1, 0, 2, 0, 0, 0],
            [2, 0, 0, 0, 0, -1, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 1, 0]]),
    5: (5, [[2, 2, 0, 0, 0, 0, 0, 0, 0], [-1, 0, 0, 0, 0, 0, 0, 0, 1], [2, 0, 0, 0, 0, 2, 0, 0, -1],
            [1, 0, 0, 0, 0, 0, -1, 0, 0]]),
}


def _primes_below(n, count):
    out = []
    while len(out) < count:
        n -= 1
        if all(n % q for q in range(2, int(n**0.5) + 1)):
            out.append(n)
    return out


def _rref_first(M, p):
    """First row of the reduced row echelon form of M over GF(p) (depends only on the row space)."""
    M = M.copy()
    for r in range(len(M)):
        lead = [np.flatnonzero(row)[0] for row in M[r:]]
        k = r + int(np.argmin(lead))
        M[[r, k]] = M[[k, r]]
        c = min(lead)
        M[r] = M[r] * pow(int(M[r, c]), -1, p) % p
        for i in range(len(M)):
            if i != r and M[i, c]:
                M[i] = (M[i] - M[i, c] * M[r]) % p
    return M[0]


def exact_integer_example(r, life, rows, nprimes=8):
    """K with integer entries: FF at `life` sites by an explicit integer zero-energy vector
    (reconstructed from several primes by CRT; exact by the size bound in the code), and not
    FF at life+1 sites (kernel 0 modulo a prime at which K keeps its rank)."""
    import sympy as sp

    W = np.array([[int(x) for x in v * sp.ilcm(*[y.q for y in v])] for v in sp.Matrix(rows).nullspace()], dtype=np.int64)
    assert W.shape == (r, 9) and not (W @ np.array(rows).T).any()
    vec, mod = None, 1
    for p in _primes_below(P0, nprimes):
        e1_check.P = p
        try:
            assert e1_check.null_mod(np.array(rows) % p).shape[1] == r, "K drops rank mod p"
            N = e1_check.chain_kernel(W % p, 3, life)
            dead = e1_check.chain_kernel(W % p, 3, life + 1).shape[1]
        finally:
            e1_check.P = P0
        assert dead == 0 and N.shape[1] >= 1
        v = _rref_first(N.T % p, p)                                   # canonical vector of the kernel
        if N.shape[1] == 1:   # one-site supports of the unique ground state: mod-p rank <= true rank <= 3
            e1_check.P = p
            supp = [3 - e1_check.null_mod(np.moveaxis(v.reshape((3,) * life), i, 0).reshape(3, -1).T).shape[1] for i in range(life)]
            e1_check.P = P0
        if vec is None:
            vec, mod = v.astype(object), p
        else:
            vec = vec + mod * ((v - vec % p) * pow(mod, -1, p) % p)   # CRT
            mod *= p
    bound = int((mod // 2) ** 0.5)

    def ratrec(x):
        a, b, u, w = mod, int(x), 0, 1
        while b > bound:
            qq = a // b
            a, b, u, w = b, a - qq * b, w, u - qq * w
        assert abs(w) <= bound and w != 0, "rational reconstruction failed"
        return (b, w) if w > 0 else (-b, -w)

    nz = np.flatnonzero(vec)
    fr = [ratrec(vec[i]) for i in nz]
    den = int(np.lcm.reduce(np.array([d for _, d in fr], dtype=object)))
    z = np.zeros(3**life, dtype=object)
    z[nz] = [n_ * (den // d) for n_, d in fr]
    zmax = max(abs(int(x)) for x in z[nz])
    # Exactness: z = den * (kernel vector) modulo every prime used, so W z = 0 modulo their product
    # `mod`; each entry of W z is smaller than mod / 2 in absolute value, hence W z = 0 over Z.
    assert 2 * 9 * int(np.abs(W).max()) * zmax < mod
    for q_ in _primes_below(P0 - 10**5, 3):                         # safeguard: direct check, fresh primes
        zq = np.array([int(x) % q_ for x in z], dtype=np.int64).reshape((3,) * life)
        for j in range(life - 1):
            t = np.moveaxis(zq, (j, j + 1), (0, 1)).reshape(9, -1)
            assert not ((W % q_) @ t % q_).any(), "the reconstructed vector is not annihilated"
    z = z.astype(float).reshape((3,) * life)
    cut = [int(np.linalg.matrix_rank(z.reshape(3**j, -1))) for j in range(1, life)]  # floating point, indicative
    print(f"r = {r}: integer K, exact integer zero-energy vector on {life} sites ({len(nz)} nonzero entries, "
          f"max |entry| {zmax}); kernel 0 at {life + 1} sites  =>  lifetime exactly {life}")
    print(f"       Schmidt ranks of that vector across the cuts: {cut}")
    if N.shape[1] == 1:
        print(f"       one-site support dimensions (lower bounds; 3 is exact): {supp}"
              + ("  => a square lattice of this size forces h_y = 0" if 3 in supp else ""))



def algebra_dims(W, nmax=60, dmax=400):
    """Kernel dimensions D_1.. of the chain, computed in the quadratic algebra A = T(V)/(relations W):
    D_n = dim A_n, A_{n+1} = (A_n (x) V) / (A_{n-1} (x) R).  All matrices have size O(D_n), not 3^n.
    Arithmetic is mod e1_check.P.  Stops at the first 0, at nmax, or when D_n > dmax."""
    Pm = e1_check.P
    Wt = np.asarray(W, dtype=np.int64).reshape(-1, 3, 3) % Pm       # Wt[k, i, j]
    Q, Dprev, dims = np.eye(3, dtype=np.int64), 1, [3]              # Q: A_n <- A_{n-1} (x) V, columns 3*alpha + i
    while dims[-1] and len(dims) < nmax and dims[-1] <= dmax:
        D = Q.shape[0]
        Qt = Q.reshape(D, Dprev, 3)
        rel = (np.einsum("kij,bai->kabj", Wt, Qt) % Pm).reshape(-1, 3 * D)  # rows: relation k, basis a of A_{n-1}
        Q, Dprev = e1_check.null_mod(rel).T, D
        dims.append(Q.shape[0])
    return dims



def _int_null(rows, ncols):
    """Primitive integer basis of {x : rows x = 0} over Q (exact)."""
    import sympy as sp
    from sympy import ZZ
    from sympy.polys.matrices import DomainMatrix

    if not rows:
        return [[int(i == j) for j in range(ncols)] for i in range(ncols)]
    ns = DomainMatrix(rows, (len(rows), ncols), ZZ).to_field().nullspace().to_Matrix()
    out = []
    for i in range(ns.rows):
        v = ns.row(i)
        w = [int(x * sp.ilcm(*[y.q for y in v])) for x in v]
        g = sp.igcd(*w)
        out.append([x // g for x in w])
    return out


def algebra_dims_exact(rowsK, nmax=80):
    """The recursion of algebra_dims in exact rational arithmetic: the true kernel dimensions
    D_1, D_2, ... of the chain for an integer K (rows span K), up to the first 0."""
    W = _int_null([list(map(int, r)) for r in rowsK], 9)
    Q, Dprev, dims = [[int(i == j) for j in range(3)] for i in range(3)], 1, [3]
    while dims[-1] and len(dims) < nmax:
        D = len(Q)
        rel = [[sum(w[3 * i + j] * Q[b][3 * a + i] for i in range(3)) for b in range(D) for j in range(3)]
               for w in W for a in range(Dprev)]
        Q, Dprev = _int_null(rel, 3 * D), D
        dims.append(len(Q))
    return dims


# ------------------------------------------------------------------ search beyond product paths
def lifetime(rows, nmax=45, dmax=60):
    """Largest n with a nonzero n-site kernel mod P (None if still alive at the caps)."""
    rows = np.asarray(rows, dtype=np.int64)
    W = e1_check.null_mod(rows).T
    if W.shape[0] != 9 - len(rows):
        return None, None                      # rows dependent mod P
    dims = algebra_dims(W, nmax, dmax)
    return (len(dims) - 1 if dims[-1] == 0 else None), dims


def _random_K(rng, dimK):
    K = np.zeros((dimK, 9), dtype=np.int64)
    for c in range(dimK):
        idx = rng.choice(9, size=rng.integers(1, 4), replace=False)
        K[c, idx] = rng.choice([-1, 1, 2], size=len(idx))
    return K


def _probe(args):
    """Chain lifetimes of random sparse integer K (not built from product paths).  A probe, not a
    proof: 'alive' means the kernel was still nonzero at the caps (45 sites or dimension 60)."""
    dimK, seed, count = args
    rng, hist, best = np.random.default_rng(seed), {}, (0, None)
    for _ in range(count):
        K = _random_K(rng, dimK)
        life, dims = lifetime(K)
        if dims is None:
            continue
        hist[life if life is not None else "alive"] = hist.get(life if life is not None else "alive", 0) + 1
        if life is not None and life > best[0]:
            best = (life, K.tolist(), dims)
    return dimK, hist, best


def probe(count=4000, dims=(3, 4, 5, 6), seeds=16):
    with Pool() as pool:
        res = pool.map(_probe, [(k, 100 * k + s, count) for k in dims for s in range(seeds)])
    for k in dims:
        tot = {}
        for kk, h, _ in res:
            if kk == k:
                for a, b in h.items():
                    tot[a] = tot.get(a, 0) + b
        life, K, dd = max((b for kk, _, b in res if kk == k), key=lambda b: b[0])
        print(f"dim K = {k} (r = {9 - k}): lifetime histogram {dict(sorted(tot.items(), key=str))}")
        print(f"    longest: lifetime {life}, dims {dd}\n    K rows = {K}", flush=True)


def _climb(args):
    """Hill climbing on the lifetime: change one entry of one spanning vector at a time."""
    dimK, seed, iters = args
    rng = np.random.default_rng(seed)
    K, cur = None, 0
    while K is None:
        C = _random_K(rng, dimK)
        life, _ = lifetime(C)
        if life is not None:
            K, cur = C, life
    for _ in range(iters):
        C = K.copy()
        C[rng.integers(dimK), rng.integers(9)] = rng.integers(-2, 3)
        life, _ = lifetime(C)
        if life is not None and life >= cur:
            K, cur = C, life
    return cur, K.tolist(), lifetime(K)[1]


def climb(dimK, iters=3000, seeds=32):
    best, lives = 0, []
    with Pool() as pool:
        for life, K, dd in pool.imap_unordered(_climb, [(dimK, s, iters) for s in range(seeds)]):
            lives.append(life)
            if life > best:
                best = life
                print(f"    lifetime {life}, dims {dd}\n    K rows = {K}", flush=True)
    print(f"dim K = {dimK}: final lifetimes of {seeds} climbs ({iters} steps each): {sorted(lives, reverse=True)}")


# ------------------------------------------------------------------ product paths in the z (x) z family
# Forbidden space K^perp = span{z(x)z, W2, W3}.  A pair a (x) b is allowed iff a_z b_z = 0 and a^T W2 b =
# a^T W3 b = 0, so two consecutive rays cannot both lie off the line l = {z = 0}.
#   from a on l:   the successor phi(a) = cross(a^T W2, a^T W3) always exists          (step "f": no condition;
#                                                              step "Z": condition  phi(a)_z = 0, stay on l)
#   from b off l:  the successor psi(b) on l exists iff C(b) := det of the two forms b^T W restricted to l
#                  vanishes                                                            (step "C")
# Interior rays off l lie on two conics (C = 0 and phi(l)), hence at most 4 of them; interior rays on l
# reached from l lie on l and phi(l), at most 2.  The longest pattern has 13 rays:
SQ_PATTERN = "CZfCfCfCZfCf"   # b_s, a, a', b1, a, b2, a, b3, a, a', b4, a, b_e   (7 conditions)
SQ_FREE = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0), (1, 0, 1)]   # (form, row, column) of 5 unknown entries
SQ_CERTS = [    # (p, [W2, W3], theta0 = 5 entries + the coordinates (u, v) of b_s = (u, v, 1))
    (13, [[[6, 6, 9], [12, 0, 1], [10, 12, 0]], [[4, 11, 5], [3, 10, 3], [5, 8, 0]]], [9, 4, 12, 6, 10, 4, 8]),
]


def sq_system(Wfix, theta, q, p, stop=False):
    W = [[list(r) for r in M] for M in Wfix]
    for (f, i, j), t in zip(SQ_FREE, theta):
        W[f][i][j] = t
    x, F, path = [theta[5], theta[6], 1], [], None
    path = [x]
    for step in SQ_PATTERN:
        r = [[sum(x[i] * M[i][k] for i in range(3)) % q for k in range(3)] for M in W]     # x^T W2, x^T W3
        if step == "C":
            F.append((r[0][0] * r[1][1] - r[0][1] * r[1][0]) % q)
            x = next(([-y[1] % q, y[0], 0] for y in r if y[0] % p or y[1] % p), None)
        else:
            x = [(r[0][1] * r[1][2] - r[0][2] * r[1][1]) % q, (r[0][2] * r[1][0] - r[0][0] * r[1][2]) % q,
                 (r[0][0] * r[1][1] - r[0][1] * r[1][0]) % q]
            if step == "Z":
                F.append(x[2])
                x = [x[0], x[1], 0]
        if stop and F and F[-1] % p:
            return F, None, W
        if x is None or not any(y % p for y in x):
            return None, None, W
        path.append(x)
    return F, path, W


def sq_certify(p, Wfix, theta0, verbose=True):
    F, path, W = sq_system(Wfix, theta0, p, p)
    if F is None or any(F):
        return None
    q, m = p * p, len(theta0)
    F0 = sq_system(Wfix, theta0, q, p)[0]
    J = [[((a - b) % q) // p for a, b in zip(sq_system(Wfix, [t + p * (j == i) for j, t in enumerate(theta0)], q, p)[0], F0)]
         for i in range(m)]
    if _det_mod(J, p) == 0:
        return None
    rel = np.array([[0] * 8 + [1]] + [[x for r in M for x in r] for M in W], dtype=np.int64)
    for k in range(len(path) - 1):       # every bond of the product state is annihilated by the three forms
        if (rel @ np.array([x * y for x in path[k] for y in path[k + 1]]) % p).any():
            return None
    e1_check.P = p
    try:
        if e1_check.null_mod(rel).shape[1] != 6:
            return None
        dims = algebra_dims(rel, len(path) + 4, 200)
    finally:
        e1_check.P = P0
    if dims[-1] != 0 or len(dims) - 1 != len(path):
        return None
    if verbose:
        print(f"z(x)z family, p = {p}: theta0 = {theta0}, det(Jacobian) = {_det_mod(J, p)} mod p != 0")
        print(f"   product path of {len(path)} rays; kernel dims mod p, n = 1.. : {dims}")
        print(f"   => FF at {len(path)} sites (product state), not FF at {len(path) + 1} sites:  L(3) >= {len(path) + 1}")
    return dims


def _sq_scan(args):
    p, Wfix, t1 = args
    import itertools

    hits = []
    for rest in itertools.product(range(p), repeat=6):
        th = [t1] + list(rest)
        F, path, _ = sq_system(Wfix, th, p, p, stop=True)
        if path is not None and not any(F):
            hits.append(th)
    return hits


def sq_find(p, seeds):
    with Pool() as pool:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            Wfix = [[[int(x) for x in rng.integers(0, p, size=3)] for _ in range(3)] for _ in range(2)]
            for M in Wfix:
                M[2][2] = 0
            hits = [h for hs in pool.map(_sq_scan, [(p, Wfix, t) for t in range(p)]) for h in hs]
            good = [h for h in hits if sq_certify(p, Wfix, h, verbose=False)]
            print(f"seed {seed}: {len(hits)} roots mod {p}, {len(good)} pass all checks", flush=True)
            for h in good[:1]:
                print(f"    ({p}, {Wfix}, {h}),", flush=True)


# ------------------------------------------------------------------ exhaustive census over F_2
def _rref_spaces(r, n=9):
    """All r-dimensional subspaces of F_2^n as reduced row echelon bases (lists of bitmasks)."""
    import itertools

    for piv in itertools.combinations(range(n), r):
        free = [[c for c in range(pv + 1, n) if c not in piv] for pv in piv]
        for bits in itertools.product(*[range(1 << len(f)) for f in free]):
            yield [[1 if c == pv else (b >> f.index(c)) & 1 if c in f else 0 for c in range(n)]
                   for pv, f, b in zip(piv, free, bits)]


def _census_job(chunk):
    e1_check.P = 2
    out = {}
    for W in chunk:
        d = algebra_dims(np.array(W, dtype=np.int64), 40, 80)
        key = tuple(d) if d[-1] == 0 else ("alive", len(d), d[-1])
        out[key] = out.get(key, 0) + 1
    return out


def census2(r):
    """Hilbert series of ALL quadratic algebras with 3 generators and r relations over F_2.
    Finite ones are exact; 'alive' = nonzero at the caps (40 sites or dimension 80), not proved infinite."""
    import itertools

    gen, tot, n = _rref_spaces(r), {}, 0
    with Pool() as pool:
        chunks = iter(lambda: list(itertools.islice(gen, 2000)), [])
        for out in pool.imap_unordered(_census_job, chunks):
            for k, v in out.items():
                tot[k] = tot.get(k, 0) + v
                n += v
    fin = {k: v for k, v in tot.items() if k[0] != "alive"}
    top = max(len(k) - 1 for k in fin)
    print(f"F_2, r = {r}: {n} subspaces; finite-dimensional: {sum(fin.values())} with {len(fin)} distinct series; "
          f"alive at the caps: {n - sum(fin.values())}")
    print(f"   largest finite lifetime: {top}; series attaining it:")
    for k, v in sorted(fin.items()):
        if len(k) - 1 == top:
            print(f"      {list(k)}  x {v}")
    life = {}
    for k, v in fin.items():
        life[len(k) - 1] = life.get(len(k) - 1, 0) + v
    print(f"   count by lifetime: {dict(sorted(life.items()))}")
    alive = sorted({k[1:] for k in tot if k[0] == 'alive'})
    print(f"   alive cases stopped at (sites, dimension): {alive[:12]}{' ...' if len(alive) > 12 else ''}", flush=True)


if __name__ == "__main__":
    if "--sqfind" in sys.argv:
        sq_find(int(sys.argv[sys.argv.index("--p") + 1]) if "--p" in sys.argv else 11,
                range(int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 2))
    elif "--census2" in sys.argv:
        census2(int(sys.argv[sys.argv.index("--census2") + 1]))
    elif "--roots11" in sys.argv:
        roots11()
    elif "--climb" in sys.argv:
        it = int(sys.argv[sys.argv.index("--iters") + 1]) if "--iters" in sys.argv else 3000
        sd = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 32
        climb(int(sys.argv[sys.argv.index("--climb") + 1]), it, sd)
    elif "--probe" in sys.argv:
        probe()
    elif "--find" in sys.argv:
        N = int(sys.argv[sys.argv.index("--find") + 1])
        p = int(sys.argv[sys.argv.index("--p") + 1]) if "--p" in sys.argv else 31
        n = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 4
        find(N, p, range(n))
    else:
        for N, (p, fixed, theta0) in sorted(CERTS.items()):
            assert certify(N, p, fixed, theta0) is not None, f"certificate for N = {N} failed"
        for cert in SQ_CERTS:
            assert sq_certify(*cert) is not None, "certificate in the z(x)z family failed"
        for r, (life, rows) in sorted(INT_EXAMPLES.items()):
            dims = algebra_dims_exact(rows)
            assert len(dims) == life + 1 and dims[-1] == 0 and dims[-2] > 0
            print(f"r = {r}: exact kernel dimensions over Q, n = 1.. : {dims}")
            if life <= 13:
                exact_integer_example(r, life, rows)
        print("ALL CERTIFICATES VERIFIED")

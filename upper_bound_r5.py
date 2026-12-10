"""Upper bound on the top degree of finite-dimensional quadratic algebras with 3 generators and
5 relations (dim A_1 = 3, dim A_2 = 4).  Companion to upper_bound_r5.md.

    python upper_bound_r5.py            # self-checks + exhaustive F_2 census + searches over Q
    python upper_bound_r5.py --quick    # self-checks only

K (4-dimensional, in F^3 (x) F^3, index 3*i + j for e_i (x) e_j) is the allowed two-site space,
K_n = intersection of V^i K V^(n-2-i), D_n = dim K_n = dim A_n for A = T(V*)/(K^perp).

Everything printed here is COMPUTATION.  What is rigorous about it:
  * a finite Hilbert series is exact (the recursion is exact linear algebra over the stated field);
  * 'infinite' is printed only with a certificate: (cycle) a cycle of product vectors a_1 (x) a_2,
    ..., a_m (x) a_1 in K over F_2 / F_4 / F_8, or (tail) D_n = k <= 3 at some n >= 3 with
    D_(n+k) != 0, which by Iyudu-Shkarin (MPIM 2021-45, Thms 1.1-1.3) excludes a finite tail;
  * 'alive at cap' is NOT a certificate of anything.
A census over F_2 says nothing about characteristic 0 except through the semicontinuity
D_n(K over Q) <= D_n(K mod p) (see the .md).
"""
import itertools
import sys
from collections import Counter
from multiprocessing import Pool

NCAP, DCAP = 40, 120          # caps for the F_2 recursion


# ------------------------------------------------------------------ F_2 linear algebra on int bitmasks
def null2(rows, n):
    """Basis of {x in F_2^n : <r, x> = 0 for all r in rows}; vectors are int bitmasks."""
    piv = []                                   # (pivot bit index, fully reduced row)
    for r in rows:
        for c, pr in piv:
            if r >> c & 1:
                r ^= pr
        if r:
            c = (r & -r).bit_length() - 1
            piv = [(c2, pr ^ r if pr >> c & 1 else pr) for c2, pr in piv]
            piv.append((c, r))
    pc = {c for c, _ in piv}
    out = []
    for f in range(n):
        if f not in pc:
            x = 1 << f
            for c, pr in piv:
                if pr >> f & 1:
                    x |= 1 << c
            out.append(x)
    return out


def steps2(K):
    """Yield Q_1, Q_2, ...: Q_n is a basis of K_n written inside K_(n-1) (x) V (bit 3*a + i for
    basis vector a of K_(n-1) and letter i on the new last site), over F_2.
    K_(n+1) = {t in K_n (x) V : last two sites in K}; matrices have size O(D_n), not 3^n."""
    T = []                                     # T[k][q] = 3-bit mask over j of sum_i W_k[i, j] q_i
    for w in null2(K, 9):
        rows3 = [(w >> 3 * i) & 7 for i in range(3)]
        T.append([(rows3[0] if q & 1 else 0) ^ (rows3[1] if q & 2 else 0) ^ (rows3[2] if q & 4 else 0)
                  for q in range(8)])
    Q, Dprev = [1, 2, 4], 1
    while True:
        yield Q
        D = len(Q)
        rel = []
        for a in range(Dprev):
            qa = [(q >> 3 * a) & 7 for q in Q]
            for Tk in T:
                r = 0
                for b in range(D):
                    r |= Tk[qa[b]] << 3 * b
                if r:
                    rel.append(r)
        Q, Dprev = null2(rel, 3 * D), D


def dims2(K, ncap=NCAP, dcap=DCAP):
    """[D_1, D_2, ...] over F_2 for K given by 9-bit ints, up to the first 0 or the caps."""
    dims = []
    for Q in steps2(K):
        dims.append(len(Q))
        if not Q or len(dims) >= ncap or len(Q) > dcap:
            return dims


def normal_words(K, nmax):
    """NW[n-1] = set of normal words of degree n (n = 1..nmax) for A = T(V*)/(K^perp) over F_2, for
    the degree-lexicographic order comparing the LAST letter first (word i_1..i_n <-> integer
    sum i_e 3^(e-1)).  Computed by linear algebra: a word is normal iff, as a coordinate function
    on K_n, it is not a combination of smaller words, i.e. iff it is a pivot (lowest set bit) of
    the echelon form of a basis of K_n in the full coordinates of (F_2^3)^(x n)."""
    full, size, NW = [1], 1, []
    for Q in steps2(K):
        if len(NW) == nmax or not Q:
            break
        new = []
        for t in Q:
            v = 0
            for j in range(3):
                x = 0
                for b in range(len(full)):
                    if t >> (3 * b + j) & 1:
                        x ^= full[b]
                v |= x << (j * size)
            new.append(v)
        full, size = new, 3 * size
        piv = []
        for r in full:
            for pr in piv:
                if r >> ((pr & -pr).bit_length() - 1) & 1:
                    r ^= pr
            assert r
            piv = [pr ^ r if pr & (r & -r) else pr for pr in piv] + [r]
        NW.append({(r & -r).bit_length() - 1 for r in piv})
    return NW


def gb_verdict(K, ncheck=11):
    """Rigorous decision finite / infinite when the reduced Groebner basis is finite and visible:
    let O_n be the degree-n obstructions (non-normal words whose two (n-1)-subwords are normal) and
    d the largest n <= ncheck with O_n nonempty.  If 2d - 1 <= ncheck then no Groebner basis element
    has degree in (d, 2d-1], every overlap of two elements of degree <= d has degree <= 2d - 1, so by
    the diamond lemma the Groebner basis is complete in degree d; normal words are then exactly the
    walks in the graph {prefix -> suffix of a normal word of degree d} on normal words of degree
    d - 1, and A is infinite-dimensional iff that graph has a cycle.  Returns None if 2d - 1 > ncheck."""
    return gb_from_nw(normal_words(K, ncheck), ncheck)


def gb_from_nw(NW, ncheck):
    if len(NW) < ncheck:
        return "finite"
    d = 2
    for n in range(2, ncheck + 1):
        p3 = 3 ** (n - 1)
        if any(w not in NW[n - 1] for u in NW[n - 2] for w in (u + j * p3 for j in range(3)) if w // 3 in NW[n - 2]):
            d = n
    if 2 * d - 1 > ncheck:
        return None
    return "infinite" if has_cycle({(w % 3 ** (d - 1), w // 3) for w in NW[d - 1]}) else "finite"


def relabel(K, perm, flip):
    """Image of K under a permutation of the basis of V and optionally the swap of the two sites."""
    def f(v):
        r = 0
        for i in range(3):
            for j in range(3):
                if v >> (3 * i + j) & 1:
                    a, b = perm[i], perm[j]
                    r |= 1 << (3 * b + a if flip else 3 * a + b)
        return r
    return [f(v) for v in K]


def gb_any(K):
    for flip in (0, 1):
        for perm in itertools.permutations(range(3)):
            v = gb_verdict(relabel(K, perm, flip))
            if v:
                return v
    return None


def dims2_brute(K, nmax):
    """Independent check: D_n as the dimension of the intersection inside F_2^(3^n)."""
    W = null2(K, 9)
    out = []
    for n in range(1, nmax + 1):
        rows = []
        for pos in range(n - 1):
            for rest in itertools.product(range(3), repeat=n - 2):
                for w in W:
                    r = 0
                    for i in range(3):
                        for j in range(3):
                            if w >> (3 * i + j) & 1:
                                idx = list(rest[:pos]) + [i, j] + list(rest[pos:])
                                r |= 1 << sum(d * 3**e for e, d in enumerate(idx))
                    rows.append(r)
        out.append(len(null2(rows, 3**n)))
    return out


# ------------------------------------------------------------------ certificates of infinite dimension
PROD = {}                                      # 9-bit product vector a (x) b -> (a, b), a, b in 1..7
for _a in range(1, 8):
    for _b in range(1, 8):
        PROD[sum(1 << (3 * i + j) for i in range(3) for j in range(3) if _a >> i & 1 and _b >> j & 1)] = (_a, _b)


def span2(K):
    vs = {0}
    for k in K:
        vs |= {v ^ k for v in vs}
    return vs


def has_cycle(edges):
    """Directed cycle (loops included) in a digraph given as a set of pairs."""
    nodes = {a for a, _ in edges} | {b for _, b in edges}
    while True:
        srcs = {a for a, _ in edges}
        dead = {v for v in nodes if v not in srcs}
        if not dead:
            return bool(nodes)
        nodes -= dead
        edges = {(a, b) for a, b in edges if b in nodes}


def cycle_F2(K):
    return has_cycle({PROD[v] for v in span2(K) if v in PROD})


def tail_verdict(dims):
    """Iyudu-Shkarin tails.  Returns 'finite' (first 0 reached), 'infinite' (D_n = k <= 3 at some
    n >= 3 and D_(n+k) != 0: no finite tail of Thms 1.1-1.3 fits), or None (undecided)."""
    if dims[-1] == 0:
        return "finite"
    for n in range(3, len(dims) + 1):
        k = dims[n - 1]
        if k <= 3 and n + k <= len(dims) and dims[n + k - 1] != 0:
            return "infinite"
    return None


# ------------------------------------------------------------------ enumeration of all 4-dim subspaces of F_2^9
def rref_tasks(dim=4, n=9):
    for piv in itertools.combinations(range(n), dim):
        free0 = [c for c in range(piv[0] + 1, n) if c not in piv]
        for m0 in range(1 << len(free0)):
            yield piv, m0


def rref_subspaces(piv, m0, n=9):
    free = [[c for c in range(p + 1, n) if c not in piv] for p in piv]
    row0 = (1 << piv[0]) | sum(1 << c for e, c in enumerate(free[0]) if m0 >> e & 1)
    opts = [[(1 << p) | sum(1 << c for e, c in enumerate(f) if m >> e & 1) for m in range(1 << len(f))]
            for p, f in zip(piv[1:], free[1:])]
    for rest in itertools.product(*opts):
        yield (row0,) + rest


def _census_task(task):
    cnt, keep = Counter(), []
    for K in rref_subspaces(*task):
        d = dims2(K, ncap=7)                    # D_1 .. D_7 at most
        if d[-1] == 0 and len(d) <= 6:          # A_6 = 0: finite, top degree <= 5
            cnt[("finite", tuple(d[:-1]))] += 1
            continue
        if cycle_F2(K):
            cnt[("infinite: product cycle over F_2", tuple(d[:3]))] += 1
            continue
        d = dims2(K)
        v = tail_verdict(d)
        if v == "finite":
            cnt[("finite", tuple(d[:-1]))] += 1
            keep.append((K, tuple(d)))
        elif v == "infinite":
            cnt[("infinite: Iyudu-Shkarin tail", tuple(d[:8]))] += 1
        elif gb_any(K) == "infinite":
            cnt[("infinite: finite Groebner basis, cycle", tuple(d[:8]))] += 1
        else:
            cnt[("UNDECIDED (alive at cap)", tuple(d[:8]))] += 1
            keep.append((K, tuple(d)))
    return cnt, keep


def census():
    tasks = list(rref_tasks())
    cnt, keep = Counter(), []
    with Pool() as pool:
        for c, k in pool.imap_unordered(_census_task, tasks, chunksize=8):
            cnt.update(c)
            keep.extend(k)
    return cnt, keep


# ------------------------------------------------------------------ any prime p (numpy): F_3 census
# Same recursion with the mod-p null space of e1_check (its modulus is patched inside the worker).
def steps_p(K, p):
    import e1_check
    import numpy as np
    Wt = e1_check.null_mod(K).T.reshape(-1, 3, 3)
    Q, Dprev = np.eye(3, dtype=np.int64), 1
    while True:
        yield Q
        D = Q.shape[0]
        if D == 0:
            return
        rel = (np.einsum("kij,bai->kabj", Wt, Q.reshape(D, Dprev, 3)) % p).reshape(-1, 3 * D)
        Q, Dprev = e1_check.null_mod(rel).T, D


def dims_p(K, p, ncap=16, dcap=40):
    dims = []
    for Q in steps_p(K, p):
        dims.append(Q.shape[0])
        if not dims[-1] or len(dims) >= ncap or dims[-1] > dcap:
            return dims


def normal_words_p(K, p, nmax):
    """As normal_words, over F_p."""
    import numpy as np
    full, size, NW = np.ones((1, 1), dtype=np.int64), 1, []
    for Q in steps_p(K, p):
        D = Q.shape[0]
        if len(NW) == nmax or D == 0:
            break
        full = (np.einsum("tbj,bx->tjx", Q.reshape(D, full.shape[0], 3), full) % p).reshape(D, 3 * size)
        size *= 3
        rows, piv = [], []
        for r in full:
            for c, pr in zip(piv, rows):
                if r[c]:
                    r = (r - r[c] * pr) % p
            c = int(np.flatnonzero(r)[0])
            r = r * pow(int(r[c]), -1, p) % p
            rows = [(pr - pr[c] * r) % p for pr in rows] + [r]
            piv.append(c)
        NW.append(set(piv))
    return NW


def classify_p(K, p, points, krons):
    """Verdict for one K (4 x 9 integer array) over F_p."""
    import e1_check
    import numpy as np
    W = e1_check.null_mod(K).T
    z = ~((W @ krons.T) % p).any(axis=0)
    cyc = has_cycle({(i // len(points), i % len(points)) for i in np.flatnonzero(z)})
    d = dims_p(K, p)
    if d[-1] == 0:
        return "finite", tuple(d[:-1])
    if cyc:
        return f"infinite: product cycle over F_{p}", tuple(d[:3])
    if tail_verdict(d) == "infinite":
        return "infinite: Iyudu-Shkarin tail", tuple(d[:8])
    K3 = np.asarray(K).reshape(4, 3, 3)
    for ncheck in (5, 7, 9):
        for flip in (0, 1):
            for perm in itertools.permutations(range(3)):
                Kr = K3[:, perm][:, :, perm]
                v = gb_from_nw(normal_words_p((Kr.transpose(0, 2, 1) if flip else Kr).reshape(4, 9), p, ncheck), ncheck)
                if v == "infinite":
                    return "infinite: finite Groebner basis, cycle", tuple(d[:8])
    return "UNDECIDED (alive at cap)", tuple(d[:8])


def batch_rank(M, p):
    """Ranks over F_p of a batch of matrices (B, R, C), by vectorised Gaussian elimination (in place)."""
    import numpy as np
    B, R, C = M.shape
    inv = np.array([0] + [pow(x, -1, p) for x in range(1, p)], dtype=M.dtype)
    rank, ar, rowidx = np.zeros(B, dtype=np.int64), np.arange(B), np.arange(R)[None, :]
    for c in range(C):
        cand = (M[:, :, c] != 0) & (rowidx >= rank[:, None])
        has = cand.any(axis=1)
        if not has.any():
            continue
        hb, prh, rk = ar[has], cand.argmax(axis=1)[has], rank[has]
        tmp = M[hb, prh].copy()
        M[hb, prh] = M[hb, rk]
        prow = tmp * inv[tmp[:, c]][:, None] % p
        sub = M[hb]
        f = sub[:, :, c].copy()
        sub = (sub - f[:, :, None] * prow[:, None, :]) % p
        sub[np.arange(len(hb)), rk] = prow
        M[hb] = sub
        rank[has] += 1
    return rank


def singular_reps(p):
    """Representatives of the nonzero singular 3x3 matrices over F_p modulo N -> g N g^T (g in GL_3),
    transposition and scalars, EXCLUDING the orbit of e_0 (x) e_0 (K containing some a (x) a gives an
    infinite-dimensional algebra).  Every 4-dimensional K contains a nonzero singular matrix
    (Chevalley-Warning: det is a cubic form in 4 variables), hence is equivalent to some K containing
    one of these representatives, unless it contains some a (x) a."""
    import numpy as np
    gens = []
    for i in range(3):
        for j in range(3):
            if i != j:
                g = np.eye(3, dtype=np.int64)
                g[i, j] = 1
                gens.append(g)
    for x in range(2, p):
        gens.append(np.diag([x, 1, 1]))
    key = lambda N: tuple(int(v) for v in N.reshape(9))
    det = lambda N: int(round(np.linalg.det(N))) % p
    todo = {t for t in itertools.product(range(p), repeat=9) if any(t) and det(np.array(t).reshape(3, 3)) == 0}
    reps = []
    while todo:
        start = min(todo)
        orb, stack = {start}, [start]
        while stack:
            N = np.array(stack.pop()).reshape(3, 3)
            for M in [g @ N @ g.T % p for g in gens] + [N.T] + [x * N % p for x in range(2, p)]:
                if key(M) not in orb:
                    orb.add(key(M))
                    stack.append(key(M))
        todo -= orb
        if (1, 0, 0, 0, 0, 0, 0, 0, 0) not in orb:
            reps.append(start)
    return reps


def _census_p_task(task):
    import e1_check
    import numpy as np
    p, N, piv, h, k = task
    P_old, e1_check.P = e1_check.P, p
    try:
        N = np.array(N, dtype=np.int64)
        c0 = int(np.flatnonzero(N)[0])
        co = [c for c in range(9) if c != c0]
        pc = [co[i] for i in piv]
        slots = [(r, co[j]) for r in range(3) for j in range(piv[r] + 1, 8) if j not in piv]
        idx = h * p**k + np.arange(p**k, dtype=np.int64)
        B = len(idx)
        Kb = np.zeros((B, 4, 9), dtype=np.int8)
        for r in range(3):
            Kb[:, r + 1, pc[r]] = 1
        for e, (r, c) in enumerate(slots):
            Kb[:, r + 1, c] = idx // p**e % p
        Kb[:, 0] = N * pow(int(N[c0]), -1, p) % p
        for r in range(3):
            Kb[:, 0] = (Kb[:, 0] - Kb[:, 0, pc[r]][:, None] * Kb[:, r + 1]) % p
        pivcols = [c0] + pc
        free = [c for c in range(9) if c not in pivcols]
        W = np.zeros((B, 5, 9), dtype=np.int8)
        for e, f in enumerate(free):
            W[:, e, f] = 1
            for r in range(4):
                W[:, e, pivcols[r]] = (-Kb[:, r, f]) % p
        rel = (np.einsum("nkij,nbai->nkabj", W.reshape(B, 5, 3, 3), Kb.reshape(B, 4, 3, 3)) % p).reshape(B, 15, 12)
        surv = np.flatnonzero(batch_rank(rel, p) <= 8)             # D_3 = 12 - rank >= 4
        pts = [v for v in itertools.product(range(p), repeat=3) if any(v) and next(x for x in v if x) == 1]
        krons = np.array([np.kron(a, b) for a in pts for b in pts])
        cnt, und = Counter(), []
        for n in surv:
            K = Kb[n].astype(np.int64)
            v = classify_p(K, p, pts, krons)
            cnt[v] += 1
            if v[0].startswith("UNDEC"):
                und.append(K.tolist())
        return B, cnt, und
    finally:
        e1_check.P = P_old


def census_p(p, kmax=11):
    reps = singular_reps(p)
    tasks = []
    for N in reps:
        for piv in itertools.combinations(range(8), 3):
            nfree = sum(1 for r in range(3) for j in range(piv[r] + 1, 8) if j not in piv)
            k = min(nfree, kmax)
            tasks += [(p, N, piv, h, k) for h in range(p ** (nfree - k))]
    tot, cnt, und = 0, Counter(), []
    with Pool() as pool:
        for B, c, u in pool.imap_unordered(_census_p_task, tasks, chunksize=1):
            tot += B
            cnt.update(c)
            und += u
    return reps, tot, cnt, und


def report_p(p):
    reps, tot, cnt, und = census_p(p)
    print(f"F_{p} census: {len(reps)} classes of nonzero singular matrices N (other than a (x) a); "
          f"{tot} subspaces K containing a representative N enumerated")
    print(f"    (families overlap and are not orbit representatives: counts below are with repetition)")
    print(f"    D_3 <= 3 (covered by Theorem A): {tot - sum(cnt.values())};  D_3 >= 4: {sum(cnt.values())}, of which")
    for (kind, d), c in sorted(cnt.items(), key=lambda t: (t[0][0], t[0][1])):
        print(f"      {kind:40s} D = {list(d)}: {c}")
    fin = sorted({d for (kind, d) in cnt if kind == "finite"})
    print(f"    undecided: {len(und)};  finite Hilbert series with D_3 >= 4 over F_{p}: {[list(d) for d in fin]}")
    for K in und[:10]:
        print("      undecided K rows:", K)
    return fin, und


# ------------------------------------------------------------------ searches in characteristic 0
# Arithmetic modulo the 22-bit prime of e1_check (functions reused from qutrit_long_paths.py).
# For integer K of full rank mod P one has D_n(K over Q) <= D_n(K mod P), so "top degree <= 5 mod P"
# is rigorous over Q; a hit with top degree >= 6 would be re-checked with algebra_dims_exact.
def score(rows):
    """(top degree, D_top, D_(top-1), ...) for a finite algebra mod P, None if not certified finite."""
    from qutrit_long_paths import lifetime
    life, dims = lifetime(rows)
    return None if life is None else (life,) + tuple(reversed(dims[:-1]))


def _seed(rng, kind):
    import numpy as np
    if kind == 0:                                 # random sparse integer K
        K = np.zeros((4, 9), dtype=np.int64)
        for c in range(4):
            idx = rng.choice(9, size=rng.integers(1, 4), replace=False)
            K[c, idx] = rng.choice([-1, 1, 2], size=len(idx))
        return K
    if kind == 1:                                 # signed lift of a finite F_2 algebra with top degree >= 4
        while True:
            K2 = [int(rng.integers(1, 512)) for _ in range(4)]
            d = dims2(K2, ncap=8)
            if len(null2(K2, 9)) == 5 and d[-1] == 0 and len(d) >= 5:
                return np.array([[(k >> b & 1) * int(rng.choice([-1, 1, 1, 2])) for b in range(9)] for k in K2])
    pts = rng.integers(-2, 3, size=(5, 3))         # product path p0 -> p1 -> p2 -> p3 -> p4
    return np.array([np.kron(pts[i], pts[i + 1]) for i in range(4)], dtype=np.int64)


def _climb(args):
    """Hill climbing on the lexicographic score; neutral moves accepted."""
    import numpy as np
    seed, restarts, iters = args
    rng, tops, best = np.random.default_rng(seed), Counter(), None
    for _ in range(restarts):
        K, cur = None, None
        while cur is None:
            K = _seed(rng, int(rng.integers(3)))
            cur = score(K)
        for _ in range(iters):
            C = K.copy()
            m, r = rng.integers(3), rng.integers(4)
            if m == 0:
                C[r, rng.integers(9)] = rng.integers(-2, 3)
            elif m == 1:
                C[r, rng.integers(9)] += rng.choice([-1, 1])
            else:
                C[r] = np.kron(rng.integers(-1, 3, size=3), rng.integers(-1, 3, size=3))
            sc = score(C)
            if sc is not None and sc >= cur:
                K, cur = C, sc
        tops[cur[0]] += 1
        if best is None or cur > best[0]:
            best = (cur, K.tolist())
    return tops, best, restarts * iters


def _h5_extensions(args):
    """Evidence only (Lemma 2 of the .md already excludes the relevant extensions): K = S + <c (x) p>, S three-dimensional with Hilbert series
    1 + 3t + 3t^2 + 2t^3 + t^4 (found by mutation from the Iyudu-Shkarin algebra A_5), c, p with
    entries in {-2..2}."""
    import numpy as np
    seed, nS = args
    rng, tops, best = np.random.default_rng(seed), Counter(), None
    S = np.array([[1, 0, 0, 1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1, 0]])  # A_5^perp
    assert score(S) == (4, 1, 2, 3, 3)
    vecs = [v for v in itertools.product(range(-2, 3), repeat=3) if any(v)]
    vecs = [v for v in vecs if next(x for x in v if x) > 0]              # up to sign
    for _ in range(nS):
        for _ in range(20):                                            # random walk inside the H_5 stratum
            C = S.copy()
            C[rng.integers(3), rng.integers(9)] = rng.integers(-2, 3)
            if score(C) == (4, 1, 2, 3, 3):
                S = C
        for c in vecs:
            for q in vecs:
                sc = score(np.vstack([S, np.kron(c, q)]))
                if sc is None:
                    tops["infinite or rank < 4"] += 1
                    continue
                tops[sc[0]] += 1
                if best is None or sc > best[0]:
                    best = (sc, np.vstack([S, np.kron(c, q)]).tolist())
    return tops, best, nS * len(vecs) ** 2


def searches(workers=16, restarts=60, iters=1500, nS=15):
    from qutrit_long_paths import algebra_dims_exact
    for name, fn, tasks in (("hill climbing (lexicographic score; seeds: sparse / F_2 lifts / product paths)",
                             _climb, [(s, restarts, iters) for s in range(workers)]),
                            ("extensions S + <c (x) p> of H_5-type S", _h5_extensions,
                             [(1000 + s, nS) for s in range(workers)])):
        tops, best, n = Counter(), None, 0
        with Pool(workers) as pool:
            for t, b, k in pool.imap_unordered(fn, tasks):
                tops.update(t)
                n += k
                if b and (best is None or b[0] > best[0]):
                    best = b
        print(f"search over Q (mod P): {name}")
        print(f"    {n} algebras evaluated; top degrees reached: {dict(sorted(tops.items(), key=str))}")
        print(f"    best: top degree {best[0][0]}, (D_top, D_top-1, ...) = {best[0][1:]}\n    K rows = {best[1]}")
        ex = algebra_dims_exact(best[1])
        print(f"    exact over Q: D = {ex}")
        if len(ex) - 1 >= 6 and ex[-1] == 0:
            print("    *** COUNTEREXAMPLE TO (C5) OVER Q ***")


if __name__ == "__main__":
    import random
    rng = random.Random(1)
    for _ in range(40):                          # self-check of the recursion against brute force
        K = [rng.randrange(1, 512) for _ in range(4)]
        if len(null2(K, 9)) == 5:
            a, b = dims2(K, ncap=6), dims2_brute(K, 5)
            assert a[:5] == b[:len(a[:5])], (K, a, b)
        for Kt, want in ((K, None), ((1, 2, 4, 8), "infinite"), ((2, 9, 208, 224), "finite")):
            if len(null2(Kt, 9)) == 5:
                d, g = dims2(Kt, ncap=30), gb_any(Kt)
                assert g != "finite" or d[-1] == 0, (Kt, d, g)
                assert g != "infinite" or d[-1] != 0, (Kt, d, g)
                assert want is None or g == want
                nw = normal_words(Kt, 6)
                assert [len(x) for x in nw] == d[:len(nw)]
    print("self-check: recursion == brute-force intersection for n <= 5 on random K over F_2;")
    print("            Groebner verdicts consistent with the dimension recursion")
    if "--quick" in sys.argv:
        sys.exit()
    cnt, keep = census()
    tot = sum(cnt.values())
    print(f"F_2 census: {tot} four-dimensional subspaces of F_2^9 (expected 3309747)")
    assert tot == 3309747
    for (kind, d), c in sorted(cnt.items(), key=lambda t: (t[0][0], t[0][1])):
        print(f"  {kind:36s} D = {list(d)}: {c}")
    und = [k for k in keep if k[1][-1] != 0]
    print(f"undecided (alive at cap): {len(und)}")
    fin = sorted({d for (kind, d) in cnt if kind == "finite"})
    print(f"finite Hilbert series over F_2 (D_1, D_2, ...): {[list(d) for d in fin]}")
    print(f"max top degree among finite algebras over F_2: {max(len(d) for d in fin)}")
    assert not und and max(len(d) for d in fin) == 5
    fin2, und2 = report_p(2)                     # cross-check of the generic-p pipeline against the above
    assert fin2 == [d for d in fin if len(d) > 2 and d[2] >= 4] and not und2
    if "--no-f3" not in sys.argv:
        fin3, und3 = report_p(3)
        print(f"    => over F_3: every finite algebra has A_6 = 0: {not und3 and all(len(d) <= 5 for d in fin3)}")
    from qutrit_long_paths import INT_EXAMPLES, algebra_dims_exact
    print("exact Hilbert series over Q (D_1, D_2, ..., first 0):")
    print(f"    INT_EXAMPLES[5] of qutrit_long_paths.py: {algebra_dims_exact(INT_EXAMPLES[5][1])}")
    for K2 in ((2, 4, 9, 208), (2, 9, 208, 224)):   # the two F_2 orbits with series 3,4,4,3,1, read as 0/1 integer matrices
        rows = [[k >> b & 1 for b in range(9)] for k in K2]
        print(f"    0/1 lift of the F_2 subspace {K2}: over F_2 {dims2(K2)}, over Q {algebra_dims_exact(rows)}")
    searches()

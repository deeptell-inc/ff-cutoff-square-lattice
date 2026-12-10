"""Quadratic algebras with 3 generators and 4 relations (dim A_1 = 3, dim A_2 = 5): top degree of
the finite-dimensional ones.  Companion to upper_bound_r4r5_round2.md.

    python upper_bound_r4.py            # everything, 8 worker processes, about 15 minutes
    python upper_bound_r4.py --quick    # self-checks only

Sections of the output:
  1. exhaustive census over F_2 of all 3,309,747 five-dimensional K (certified, see below);
  2. product states (product vectors p_0 (x) ... (x) p_(n-1) in K_n) in random product-path spaces
     over F_7, F_11 and over Q, with a tabulation of every quantity the proof of Theorem P4 of the
     .md branches on (these are tests of the intermediate claims, on seven-site examples);
  3. hill climbing over Q (evidence only);
  4. a PARTIAL census over F_3: all K containing e_0 (x) e_1 and e_1 (x) c, c in {e_2, e_0 + e_1};
  5. addendum for 5 relations (dim K = 4): shortest product cycle when D_3 >= 5, over F_2.
Sections 1 and 5 also contain the test of Lemmas T and T' of the .md: for every finite algebra over
F_2 whose series ends in 2, 1 the cut ranks of the top state are tabulated.

K (5-dimensional, in F^3 (x) F^3, index 3*i + j for e_i (x) e_j) is the allowed two-site space and
D_n = dim K_n = dim A_n.  The F_2 machinery (bitmask linear algebra, dimension recursion, certificates
of infinite dimension) is imported from upper_bound_r5.py, where it is documented and self-checked.

Everything printed is COMPUTATION.  'infinite' is printed only with a certificate (product cycle;
Iyudu-Shkarin tail; finite Groebner basis with a cycle of normal words; a subspace K' of K that is
itself certified infinite, since K_n(K') is contained in K_n(K)).  'Alive at the cap' is reported
as UNDECIDED.  A census over a finite field proves nothing in characteristic 0.
"""
import itertools
import sys
from collections import Counter
from multiprocessing import Pool

from upper_bound_r5 import (PROD, cycle_F2, dims2, gb_verdict, null2, relabel, rref_subspaces,
                            rref_tasks, span2, steps2, tail_verdict)

WORKERS = 8


def gb_cert(K, checks=(5, 7, 9), dmax=150):
    """'infinite' if some relabelling of K has a visibly finite Groebner basis with a cycle."""
    for ncheck in checks:
        if max(dims2(K, ncap=ncheck, dcap=10**9)) > dmax:      # keep the full-coordinate vectors small
            return None
        for flip in (0, 1):
            for perm in itertools.permutations(range(3)):
                if gb_verdict(relabel(K, perm, flip), ncheck) == "infinite":
                    return "infinite"
    return None


def hyperplanes(K):
    """All subspaces of codimension 1 of span(K), as bases (lists of ints)."""
    n = len(K)
    for f in range(1, 1 << n):                                   # functional on coordinates w.r.t. K
        piv = (f & -f).bit_length() - 1
        yield [K[i] ^ (K[piv] if f >> i & 1 else 0) for i in range(n) if i != piv]


def infinite_cert(K, depth=1):
    """Name of a certificate that A(K) is infinite-dimensional over F_2, or None."""
    if cycle_F2(K):
        return "product cycle over F_2"
    if tail_verdict(dims2(K)) == "infinite":
        return "Iyudu-Shkarin tail"
    if gb_cert(K) == "infinite":
        return "finite Groebner basis, cycle"
    if depth:
        for H in hyperplanes(K):
            if infinite_cert(H, depth - 1):
                return "contains a certified infinite subspace of codimension 1"
    return None


def top_state_ranks(K, n):
    """Cut ranks (cut after site 1, ..., n-1) over F_2 of the first basis vector of K_n."""
    full, size = [1], 1
    for i, Q in enumerate(steps2(K), 1):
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
        if i == n:
            break
    out = []
    for j in range(1, n):
        m, rows, t = 3**j, {}, full[0]
        while t:
            low = t & -t
            i = low.bit_length() - 1
            rows[i % m] = rows.get(i % m, 0) ^ (1 << (i // m))
            t ^= low
        basis = []
        for r in rows.values():
            for x in basis:
                r = min(r, r ^ x)
            if r:
                basis.append(r)
        out.append(len(basis))
    return tuple(out)


def lemma_T_test(K, d, cnt):
    """d = [D_1, ..., D_top, 0].  If the series ends in 2, 1 record the cut ranks of the top state."""
    if len(d) >= 5 and d[-3:] == [2, 1, 0]:
        r = top_state_ranks(K, len(d) - 1)
        assert r[0] == r[-1] == 1, (K, d, r)                              # Lemma T:  top state = p (x) mu (x) q
        assert d[-4] != 3 or len(d) < 6 or r[1] == r[-2] == 1, (K, d, r)   # Lemma T': top state = p (x) a (x) nu (x) b (x) q
        cnt[("test of Lemmas T, T' [series; cut ranks of the top state]", tuple(d[:-1]) + ("|",) + r)] += 1


def longest_product_path(K):
    """Number of sites of the longest product vector a_1 (x) ... (x) a_n in K_n with all a_i in F_2^3
    (the product digraph is acyclic when this is called)."""
    E = [PROD[v] for v in span2(K) if v in PROD]
    memo = {}

    def f(v):
        if v not in memo:
            memo[v] = 1 + max([f(b) for a, b in E if a == v], default=0)
        return memo[v]
    return max([f(a) for a, _ in E], default=1)


def _task(task):
    cnt, und = Counter(), []
    for K in rref_subspaces(task[1], task[2]):
        d = dims2(K, ncap=10, dcap=60)
        if d[-1] == 0:
            cnt[("finite", tuple(d[:-1]))] += 1
            cnt[("finite: longest F_2 product state (sites)", (longest_product_path(K),))] += 1
            lemma_T_test(K, d, cnt)
            continue
        if cycle_F2(K):
            cnt[("infinite: product cycle over F_2", tuple(d[:3]))] += 1
            continue
        d = dims2(K)
        if d[-1] == 0:
            cnt[("finite", tuple(d[:-1]))] += 1
            continue
        c = infinite_cert(K)
        if c:
            cnt[("infinite: " + c, tuple(d[:8]))] += 1
        else:
            cnt[("UNDECIDED (alive at cap)", tuple(d[:10]))] += 1
            und.append((K, tuple(d[:14])))
    return cnt, und


def census2(dim=5):
    tasks = [(dim,) + t for t in rref_tasks(dim)]
    cnt, und = Counter(), []
    with Pool(WORKERS) as pool:
        for c, u in pool.imap_unordered(_task, tasks, chunksize=8):
            cnt.update(c)
            und += u
    return cnt, und



FIN_TAILS = {(1,), (2, 1), (2,), (3, 2, 1), (3, 2), (3, 1), (3,)}     # Iyudu-Shkarin: finite tails after D_n <= 3


def tail_ok(d):
    """A finite series (D_1, ..., D_top) is consistent with the Iyudu-Shkarin tail theorems."""
    return all(tuple(d[n:]) in FIN_TAILS for n in range(2, len(d)) if d[n] <= 3)


# ------------------------------------------------------------------ product states (any prime p)
def _points(p, mode):
    if mode == "all":                                # all points of P^2(F_p)
        return [v for v in itertools.product(range(p), repeat=3) if any(v) and next(x for x in v if x) == 1]
    from math import gcd                             # mode "int": primitive integer vectors, entries in -2..2, up to sign
    return [v for v in itertools.product(range(-2, 3), repeat=3)
            if any(v) and next(x for x in v if x) > 0 and gcd(gcd(abs(v[0]), abs(v[1])), abs(v[2])) == 1]


def _rank(M, p_unused=None):
    import e1_check
    import numpy as np
    M = np.atleast_2d(M)
    return M.shape[1] - e1_check.null_mod(M).shape[1]


def _pp_task(args):
    """Random K = span of the 5 edges p_i (x) p_(i+1) of 6 random points; all product vectors of K with
    factors in the point set; longest product state; and, on finite algebras with a 7-site product
    state p_0..p_6, the quantities used in the proof of Theorem P4."""
    import e1_check
    import numpy as np
    from upper_bound_r5 import has_cycle
    p, seed, n, mode = args
    P_old, e1_check.P = e1_check.P, p
    try:
        from qutrit_long_paths import algebra_dims
        pts = _points(p, mode)
        P, m = np.array(pts, dtype=np.int64), len(pts)
        krons = np.einsum("ai,bj->abij", P, P).reshape(m * m, 9)
        kmod = krons % p
        rng, hist, chk, example = np.random.default_rng(seed), Counter(), Counter(), None
        for _ in range(n):
            idx = rng.integers(0, m, size=6)
            K = kmod[idx[:-1] * m + idx[1:]]
            W = e1_check.null_mod(K).T
            if W.shape[0] != 4:
                hist["edges dependent"] += 1
                continue
            E = {(int(i) // m, int(i) % m) for i in np.flatnonzero(~((W @ kmod.T) % p).any(axis=0))}
            if has_cycle(set(E)):
                hist["product cycle (infinite)"] += 1
                continue
            memo = {}

            def f(v):
                if v not in memo:
                    memo[v] = max([(1 + f(b)[0], b) for a, b in E if a == v], default=(1, None))
                return memo[v]
            L, v = max((f(a)[0], a) for a, _ in E)
            path = []
            while v is not None:
                path.append(v)
                v = memo[v][1]
            d = algebra_dims(W, 30, 80)
            fin = d[-1] == 0
            hist[(f"longest product state: {L} sites", f"finite, top degree {len(d) - 1}" if fin else "alive at cap")] += 1
            if L >= 8:                                                   # mechanism of the proof of Theorem P4
                q = P[path[:8]] % p
                M = np.array([[sum(int(np.linalg.det([np.eye(3)[kk], q[i + 2], np.eye(3)[b]])) for _ in (0,)) * q[i][c]
                               for b in range(3) for c in range(3)] for i in range(6) for kk in range(3)], dtype=np.int64)
                G = e1_check.null_mod(M)                               # g with g p_i parallel to p_(i+2), i = 0..5
                ok = False
                if G.shape[1] == 1:
                    g = G[:, 0].reshape(3, 3)
                    KG = K @ np.kron(g, g).T % p
                    ok = int(round(np.linalg.det(g))) % p != 0 and _rank(np.vstack([K, KG])) == 5
                e8 = np.array([kmod[path[i] * m + path[i + 1]] for i in range(7)])
                indep = all(_rank(e8[i:i + 5]) == 5 for i in range(3))
                za, zb = e1_check.null_mod(e8[:6].T), e1_check.null_mod(e8[1:].T)
                za = tuple(int(i) for i in np.flatnonzero(za[:, 0] == 0)) if za.shape[1] == 1 else "dim != 1"
                zb = tuple(int(i) for i in np.flatnonzero(zb[:, 0] == 0)) if zb.shape[1] == 1 else "dim != 1"
                chk[("8 sites: [5 consecutive edges independent, zero coeffs of relation on E_0..E_5, on E_1..E_6, "
                     "exists g: g p_i ~ p_(i+2) and (g (x) g) K = K, verdict]", indep, za, zb, ok,
                     "finite" if fin else "alive at cap")] += 1
            if L == 7 and fin:
                edges = np.array([kmod[path[i] * m + path[i + 1]] for i in range(6)])
                rel = e1_check.null_mod(edges.T)                       # relations among E_0..E_5
                zeros = tuple(int(i) for i in np.flatnonzero(rel[:, 0] == 0)) if rel.shape[1] == 1 else "dim != 1"
                chk[("zero coefficients of the relation among E_0..E_5", zeros)] += 1
                chk[("every 5 consecutive edges independent", all(_rank(edges[i:i + 5]) == 5 for i in range(2)))] += 1
                chk[("rank of [p_0..p_5], [p_1..p_6]", (_rank(P[path[:6]] % p), _rank(P[path[1:]] % p)))] += 1
                chk[("points pairwise distinct", len(set(path)) == 7)] += 1
                chk[("4 consecutive points in a plane", any(_rank(P[path[i:i + 4]] % p) < 3 for i in range(4)))] += 1
                chk[("series", tuple(d[:-1]))] += 1
                if example is None and mode == "int":
                    example = (krons[idx[:-1] * m + idx[1:]].tolist(), [pts[j] for j in path], d)
        return hist, chk, (seed, example)
    finally:
        e1_check.P = P_old


def product_states(p, n, mode):
    tot, chk, exs = Counter(), Counter(), {}
    with Pool(WORKERS) as pool:
        for h, c, (seed, ex) in pool.imap_unordered(_pp_task, [(p, s, n, mode) for s in range(WORKERS)]):
            tot.update(h)
            chk.update(c)
            if ex:
                exs[seed] = ex
    example = exs[min(exs)] if exs else None                     # deterministic choice
    name = f"F_{p}" if mode == "all" else "Q (integer points with entries in -2..2, arithmetic mod the 22-bit prime)"
    print(f"product states over {name}: {WORKERS * n} random 6-point product-path spaces K (dim K = 5 required)")
    for k, v in sorted(tot.items(), key=str):
        print(f"    {k}: {v}")
    print("  checks on product states of 7 sites in finite algebras / of 8 sites (test bed for the proof of Theorem P4):")
    for k, v in sorted(chk.items(), key=str):
        print(f"    {k}: {v}")
    assert not any(k[0].split()[3] not in "1234567" for k in tot if isinstance(k, tuple) and k[1].startswith("finite"))
    return example


# ------------------------------------------------------------------ hill climbing over Q, dim K = 5
def _climb5(args):
    import numpy as np
    from qutrit_long_paths import INT_EXAMPLES
    from upper_bound_r5 import score
    seed, restarts, iters = args
    rng, tops, best = np.random.default_rng(seed), Counter(), None
    small = np.array(_points(3, "int"))
    for _ in range(restarts):
        K, cur = None, None
        while cur is None:
            kind = int(rng.integers(3))
            if kind == 0:
                K = np.zeros((5, 9), dtype=np.int64)
                for c in range(5):
                    idx = rng.choice(9, size=rng.integers(1, 4), replace=False)
                    K[c, idx] = rng.choice([-1, 1, 2], size=len(idx))
            elif kind == 1:
                K = np.array(INT_EXAMPLES[4][1], dtype=np.int64)
            else:
                q = small[rng.integers(0, len(small), size=6)]
                K = np.array([np.kron(q[i], q[i + 1]) for i in range(5)], dtype=np.int64)
            cur = score(K)
        for _ in range(iters):
            C = K.copy()
            mv, r = rng.integers(3), rng.integers(5)
            if mv == 0:
                C[r, rng.integers(9)] = rng.integers(-2, 3)
            elif mv == 1:
                C[r, rng.integers(9)] += rng.choice([-1, 1])
            else:
                C[r] = np.kron(rng.integers(-1, 3, size=3), rng.integers(-1, 3, size=3))
            sc = score(C)
            if sc is not None and sc >= cur:
                K, cur = C, sc
        tops[cur[0]] += 1
        if best is None or cur > best[0]:
            best = (cur, K.tolist())
    return tops, best


def climb5(restarts=40, iters=1500):
    from qutrit_long_paths import algebra_dims_exact
    tops, best = Counter(), None
    with Pool(WORKERS) as pool:
        for t, b in pool.imap_unordered(_climb5, [(s, restarts, iters) for s in range(WORKERS)]):
            tops.update(t)
            if best is None or b[0] > best[0]:
                best = b
    print(f"hill climbing over Q (mod P), dim K = 5: {WORKERS * restarts} climbs of {iters} steps "
          f"({WORKERS * restarts * iters} algebras); final top degrees: {dict(sorted(tops.items()))}")
    print(f"    best: (top, D_top, D_top-1, ...) = {best[0]}\n    K rows = {best[1]}")
    ex = algebra_dims_exact(best[1])
    print(f"    exact over Q: D = {ex}")
    if ex[-1] == 0 and len(ex) - 1 >= 8:
        print("    *** COUNTEREXAMPLE TO (C4) OVER Q ***")


# ------------------------------------------------------------------ partial census over F_3
def classify5_p(K, p, npts, krons):
    """Verdict for one K (5 x 9 integer array) over F_p; same certificates as over F_2."""
    import e1_check
    import numpy as np
    from upper_bound_r5 import dims_p, gb_from_nw, has_cycle, normal_words_p
    W = e1_check.null_mod(K).T
    if has_cycle({(int(i) // npts, int(i) % npts) for i in np.flatnonzero(~((W @ krons.T) % p).any(axis=0))}):
        return f"infinite: product cycle over F_{p}", ()
    d = dims_p(K, p, ncap=24, dcap=60)
    if d[-1] == 0:
        return "finite", tuple(d[:-1])
    if tail_verdict(d) == "infinite":
        return "infinite: Iyudu-Shkarin tail", tuple(d[:8])
    K3 = np.asarray(K).reshape(5, 3, 3)
    for ncheck in (5, 7, 9):
        if max(dims_p(K, p, ncap=ncheck, dcap=10**9)) > 150:
            break
        for flip in (0, 1):
            for perm in itertools.permutations(range(3)):
                Kr = K3[:, perm][:, :, perm]
                Kr = (Kr.transpose(0, 2, 1) if flip else Kr).reshape(5, 9)
                if gb_from_nw(normal_words_p(Kr, p, ncheck), ncheck) == "infinite":
                    return "infinite: finite Groebner basis, cycle", tuple(d[:8])
    return "UNDECIDED (alive at cap)", tuple(d[:10])


def _f3_task(task):
    import e1_check
    import numpy as np
    p, N2, piv, h, k = task
    P_old, e1_check.P = e1_check.P, p
    try:
        N1 = [0, 1, 0, 0, 0, 0, 0, 0, 0]                                 # e_0 (x) e_1
        c2 = next(i for i, x in enumerate(N2) if x)
        co = [c for c in range(9) if c not in (1, c2)]
        slots = [(r, co[j]) for r in range(3) for j in range(piv[r] + 1, 7) if j not in piv]
        pts = _points(p, "all")
        P = np.array(pts)
        krons = np.einsum("ai,bj->abij", P, P).reshape(len(pts) ** 2, 9) % p
        cnt, und = Counter(), []
        for idx in range(h * p**k, (h + 1) * p**k):
            K = np.zeros((5, 9), dtype=np.int64)
            K[0], K[1] = N1, N2
            for r in range(3):
                K[r + 2, co[piv[r]]] = 1
            for e, (r, c) in enumerate(slots):
                K[r + 2, c] = idx // p**e % p
            v = classify5_p(K, p, len(pts), krons)
            cnt[v] += 1
            if v[0].startswith("UNDEC"):
                und.append(K.tolist())
        return cnt, und
    finally:
        e1_check.P = P_old


def census_f3_partial(k=7):
    p, tasks = 3, []
    for N2 in ([0, 0, 0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 1, 0, 0, 0, 0]):   # e_1 (x) e_2, e_1 (x) (e_0 + e_1)
        for piv in itertools.combinations(range(7), 3):
            nfree = sum(1 for r in range(3) for j in range(piv[r] + 1, 7) if j not in piv)
            kk = min(nfree, k)
            tasks += [(p, N2, piv, h, kk) for h in range(p ** (nfree - kk))]
    cnt, und = Counter(), []
    with Pool(WORKERS) as pool:
        for c, u in pool.imap_unordered(_f3_task, tasks, chunksize=1):
            cnt.update(c)
            und += u
    tot = sum(cnt.values())
    print(f"PARTIAL census over F_3, dim K = 5: all {tot} subspaces K containing e_0 (x) e_1 and e_1 (x) c, "
          f"c = e_2 or e_0 + e_1 (expected 2 x 925771)")
    assert tot == 2 * 925771
    agg = Counter()
    for (kind, d), c in cnt.items():
        agg[kind if not kind.startswith("finite") else (kind, d)] += c
    for kind, c in sorted(agg.items(), key=str):
        print(f"    {kind}: {c}")
    fin = sorted(d for (kind, d) in cnt if kind == "finite")
    assert all(tail_ok(d) for d in fin)
    print(f"    finite series: {len(fin)} distinct, max top degree {max(len(d) for d in fin)}; undecided: {len(und)}")
    for K in und[:10]:
        print("      undecided K rows:", K)


# ------------------------------------------------------------------ addendum, dim K = 4
def _girth_task(task):
    cnt = Counter()
    for K in rref_subspaces(task[0], task[1]):
        d = dims2(K, ncap=10, dcap=60)
        if d[-1] == 0:
            lemma_T_test(K, d, cnt)
        if len(d) >= 3 and d[2] >= 5:
            E = {PROD[v] for v in span2(K) if v in PROD}
            best = None
            for s in range(1, 8):                                # shortest closed walk through s
                front, seen, n = {s}, set(), 0
                while front and best is None or (front and n + 1 < best):
                    n += 1
                    front = {b for a, b in E if a in front} - seen
                    if s in front:
                        best = n if best is None else min(best, n)
                        break
                    seen |= front
            cnt[("D_3, shortest product cycle", (d[2], best))] += 1
    return cnt


def girth_table():
    cnt = Counter()
    with Pool(WORKERS) as pool:
        for c in pool.imap_unordered(_girth_task, list(rref_tasks(4)), chunksize=8):
            cnt.update(c)
    print("addendum (dim K = 4, F_2): subspaces with D_3 >= 5, by (D_3, length of the shortest product cycle over F_2; "
          "None = no cycle); and the test of Lemmas T, T' on all finite algebras with series ending in 2, 1")
    for (kind, k), v in sorted(cnt.items(), key=str):
        print(f"    {kind} {list(k)}: {v}")


if __name__ == "__main__":
    K = (2, 9, 208, 224)                                       # self-check of the helpers on a known K
    hs = list(hyperplanes(K))
    assert len(hs) == 15 and len({tuple(sorted(span2(h))) for h in hs}) == 15
    assert all(len(null2(h, 9)) == 6 and span2(h) <= span2(K) for h in hs)
    assert longest_product_path(K) == 5 and infinite_cert((1, 2, 4, 8, 16)) == "product cycle over F_2"
    assert top_state_ranks(K, 5) == (1, 1, 1, 1)                # K_5 of this K is a product vector
    assert tail_ok((3, 5, 6, 6, 5, 3, 1)) and not tail_ok((3, 5, 4, 3, 3)) and not tail_ok((3, 5, 2, 2))
    import random

    import e1_check
    import numpy as np
    from qutrit_long_paths import algebra_dims
    rng, P_old = random.Random(7), e1_check.P
    e1_check.P = 2                                             # independent implementation (numpy, mod 2)
    for _ in range(3000):
        K = [rng.randrange(1, 512) for _ in range(5)]
        if len(null2(K, 9)) == 4:
            W = e1_check.null_mod(np.array([[k >> b & 1 for b in range(9)] for k in K])).T
            assert dims2(K, ncap=10, dcap=60) == algebra_dims(W, 10, 60), K
    e1_check.P = P_old
    nrng, pp = np.random.default_rng(3), e1_check.P             # linear-algebra step of Theorem P4 (association twice = shift)
    for _ in range(20):
        P1, A, B = nrng.integers(0, pp, size=(3, 6)), nrng.integers(1, pp, size=6), nrng.integers(1, pp, size=6)
        P0, P2 = e1_check.null_mod(P1 * A).T, e1_check.null_mod(P1 * B).T          # P0 A P1^T = 0, P1 B P2^T = 0
        D = np.array([a * pow(int(b), -1, pp) % pp for a, b in zip(A, B)])
        assert P0.shape == P2.shape == (3, 6) and not (P0 * A % pp @ P1.T % pp).any() and not (P1 * B % pp @ P2.T % pp).any()
        assert _rank(np.vstack([P2, P0 * D % pp])) == 3            # row space(P2) = row space(P0 D), i.e. P2 = g P0 D
    print("self-check: helpers; bitmask recursion == numpy recursion mod 2 on 3000 random five-dimensional K;")
    print("            P0 A P1^T = 0 and P1 B P2^T = 0 (A, B invertible diagonal, ranks 3) imply P2 = g P0 (B^-1 A)")
    if "--quick" in sys.argv:
        sys.exit()
    cnt, und = census2()
    tot = sum(c for (kind, _), c in cnt.items() if not kind.startswith(("finite: longest", "test")))
    print(f"F_2 census, dim K = 5 (4 relations): {tot} subspaces (expected 3309747)")
    assert tot == 3309747
    for (kind, d), c in sorted(cnt.items(), key=lambda t: (t[0][0], str(t[0][1]))):
        print(f"  {kind:58s} {list(d)}: {c}")
    fin = sorted(d for (kind, d) in cnt if kind == "finite")
    assert all(tail_ok(d) for d in fin)
    print(f"finite: {sum(c for (kind, _), c in cnt.items() if kind == 'finite')} subspaces, {len(fin)} distinct Hilbert series, "
          f"all with tails in the Iyudu-Shkarin lists; max top degree: {max(len(d) for d in fin)}")
    print(f"undecided: {len(und)}")
    for K, d in und[:30]:
        print("   ", K, list(d))
    sys.stdout.flush()
    product_states(7, 60000, "all")
    product_states(11, 20000, "all")
    ex = product_states(e1_check.P, 100000, "int")
    if ex:
        import sympy as sp
        from qutrit_long_paths import algebra_dims_exact
        rows, path, d = ex
        edges = [list(np.kron(path[i], path[i + 1])) for i in range(6)]
        assert sp.Matrix(rows).rank() == 5 and sp.Matrix(rows + edges).rank() == 5       # exact, over Q
        print(f"  explicit example over Q: points p_0..p_6 = {path}")
        print(f"    K rows = {rows}")
        print(f"    all six edges p_i (x) p_(i+1) lie in K (exact rank check); exact series over Q: {algebra_dims_exact(rows)}")
    import sympy as sp
    from qutrit_long_paths import algebra_dims_exact
    path = [(2, 0, -1), (0, 1, 0), (1, 0, 1), (0, 1, -1), (1, 0, -2), (0, 0, 1), (0, 1, -2)]   # fixed example, found by this search
    edges = [[int(x) for x in np.kron(path[i], path[i + 1])] for i in range(6)]
    assert sp.Matrix(edges[:5]).rank() == 5 and sp.Matrix(edges).rank() == 5                   # exact, over Q
    print(f"  fixed example over Q: points p_0..p_6 = {path}, K = span of p_i (x) p_(i+1), i = 0..4 (dim 5, contains p_5 (x) p_6:")
    print(f"    exact rank check); exact series over Q: {algebra_dims_exact(edges[:5])}")
    sys.stdout.flush()
    climb5()
    sys.stdout.flush()
    census_f3_partial()
    girth_table()

"""Chain lifetimes for local dimension d (d = 4 here): kernel dimensions D_n of the translation-invariant
chain with r forbidden two-site vectors (relations), computed in the quadratic algebra
A_{n+1} = (A_n (x) V) / (A_{n-1} (x) R) with matrices of size O(D_n).

  python qudit_chain_probe.py               self-check on d = 3 (generic series, the lifetime-13 example), generic
                                            series for d = 4, and exact re-verification of the stored d = 4 examples
  python qudit_chain_probe.py climb R [square]   hill climbing on the lifetime for d = 4 with R relations
                                            (integer entries; "square": the relation e_3 (x) e_3 is kept fixed)
Mod-P dimensions are upper bounds (a 0 is exact when the relations keep their rank); "exact" = over Q.
Searches are evidence: a maximum found by search is not a proved maximum.
"""
import sys
from multiprocessing import Pool

import numpy as np

import e1_check
import qutrit_long_paths as q

P = e1_check.P
# d = 4 examples found by `climb` (relations as rows of length 16, index 4*i + j): (r, family) -> (lifetime, relations);
# family "z2": the relation e_3 (x) e_3 is among them, "free": unrestricted
EXAMPLES4 = {
    (5, 'free'): (14, [[0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [-2, -1, -2, 0, -1, 0, 0, 0, 0, 0, -2, 0, -2, 0, -2, 0], [0, 1, -2, 1, -2, 0, 0, 0, 0, -2, -2, -1, 2, 0, -2, -2], [-2, -2, 2, 0, 1, 2, 0, 1, -1, -2, 0, 0, 1, 0, 0, 0], [1, 2, -2, 0, -2, 2, 0, 1, -1, -2, 0, 0, -2, 0, 0, 0]]),
    (5, 'z2'): (16, [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], [0, 0, -2, 1, 0, 0, 0, 0, 0, 0, -2, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, -2, 0, 2, 0, 0, 0, 0], [1, -2, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0], [0, 0, 0, -1, 2, -2, 0, 0, 0, -1, 0, 1, 0, 2, 0, 0]]),
    (6, 'free'): (10, [[-1, 0, -1, 2, -1, -1, -2, 1, -1, 2, 2, 1, -2, 2, -2, 2], [-2, 0, -2, 1, 0, 2, 0, 2, 0, 0, 0, 1, -1, -2, -1, 2], [-2, 0, -1, -2, 0, 1, 0, 2, 0, 0, 0, 0, -1, 1, 0, -2], [0, 0, -2, 1, 0, 2, 0, 1, 0, 0, 0, 0, -1, 1, 1, 2], [-1, 0, -1, -1, 0, 1, 0, 0, 0, 0, 0, -1, 0, 2, 0, -2], [0, 0, 2, 2, 0, -2, 0, -2, 0, 0, 0, 2, 0, -2, -1, 2]]),
    (6, 'z2'): (14, [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 1, 0, 1, -1, 1, 2, 0, 2, 0, -2, -2, 0, 0], [0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 2, 0, 0, 0], [0, 0, 0, -1, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, -1, 0], [1, 0, 0, -1, 0, 0, 0, 1, -1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]),
    (7, 'z2'): (11, [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], [0, -1, 0, 0, 0, 0, 0, 2, 0, 0, 0, 2, 2, 0, 0, 0], [0, 0, -2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0], [1, -1, -2, 0, 1, 0, 2, -1, -1, -1, -1, 1, 0, 0, 0, 0], [-1, -1, 1, 0, 1, -1, 0, 0, 1, 0, 0, -2, -2, 0, 0, 0], [0, -2, -2, 0, 0, 0, 0, 2, 0, 0, 0, 2, 2, 0, 0, 0], [0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]]),
    (8, 'z2'): (6, [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], [0, -2, -2, 0, 0, -1, 0, 1, 0, 0, -2, -2, 0, -1, 0, 0], [0, 0, -2, 0, 0, 2, -2, 2, 0, 0, 2, 1, 0, -1, 0, 0], [0, 0, -2, 0, 0, -1, 1, -2, 0, 0, 2, -1, -2, 1, 0, 0], [1, 1, 2, 0, 2, 1, -2, 2, 1, 0, 1, -1, -1, -2, 0, 0], [0, 0, 1, 0, 0, 2, -1, -1, 0, 0, 1, 2, -2, -2, 0, 0], [0, 0, 0, 0, 0, 1, 0, -2, 0, 0, -1, 2, 2, 0, 0, 0], [0, -2, 0, 0, 0, 1, -1, 0, 0, 0, -2, 1, 2, -1, 0, 0]]),
}


def dims_mod(W, d, nmax=60, dmax=160):
    """D_1, D_2, ... mod P for relations W (r x d^2); stops at the first 0, at nmax, or above dmax."""
    Wt = np.asarray(W, dtype=np.int64).reshape(-1, d, d) % P
    Q, Dprev, dims = np.eye(d, dtype=np.int64), 1, [d]
    while dims[-1] and len(dims) < nmax and dims[-1] <= dmax:
        D = Q.shape[0]
        rel = (np.einsum("kij,bai->kabj", Wt, Q.reshape(D, Dprev, d)) % P).reshape(-1, d * D)
        Q, Dprev = e1_check.null_mod(rel).T, D
        dims.append(Q.shape[0])
    return dims


def dims_exact(W, d, nmax=60):
    """The same recursion over Q (exact kernel dimensions)."""
    W = [list(map(int, w)) for w in W]
    Q, Dprev, dims = [[int(i == j) for j in range(d)] for i in range(d)], 1, [d]
    while dims[-1] and len(dims) < nmax:
        D = len(Q)
        rel = [[sum(w[d * i + j] * Q[b][d * a + i] for i in range(d)) for b in range(D) for j in range(d)]
               for w in W for a in range(Dprev)]
        Q, Dprev = q._int_null(rel, d * D), D
        dims.append(len(Q))
    return dims


def life(W, d):
    W = np.asarray(W, dtype=np.int64)
    if e1_check.null_mod(W % P).shape[1] != d * d - len(W):
        return None, None
    dd = dims_mod(W, d)
    return (len(dd) - 1 if dd[-1] == 0 else None), dd


def _climb(args):
    d, r, seed, iters, square, amp = args
    rng = np.random.default_rng(seed)
    lo = 1 if square else 0

    def fresh():   # sparse start: 1-3 nonzero entries per relation (dense starts never left the generic series)
        W = np.zeros((r, d * d), dtype=np.int64)
        for k in range(r):
            idx = rng.choice(d * d, size=rng.integers(1, 4), replace=False)
            W[k, idx] = rng.choice([-1, 1, 2], size=len(idx))
        if square:
            W[0] = 0
            W[0, d * d - 1] = 1
            W[1:, d * d - 1] = 0
        return W

    W, cur = None, None
    while cur is None:
        W = fresh()
        cur, _ = life(W, d)
    for _ in range(iters):
        C = W.copy()
        C[rng.integers(lo, r), rng.integers(d * d - (1 if square else 0))] = rng.integers(-amp, amp + 1)
        l, _ = life(C, d)
        if l is not None and l >= cur:
            W, cur = C, l
    return cur, W.tolist(), life(W, d)[1]


def climb(d, r, square, iters=1200, seeds=18, amp=2):
    best = (0, None, None)
    lives = []
    with Pool(6) as pool:
        for l, W, dd in pool.imap_unordered(_climb, [(d, r, s, iters, square, amp) for s in range(seeds)]):
            lives.append(l)
            if l > best[0]:
                best = (l, W, dd)
                print(f"    lifetime {l}, dims {dd}\n    relations {W}", flush=True)
    print(f"d = {d}, r = {r}{', e3(x)e3 forbidden' if square else ''}: final lifetimes of {seeds} climbs ({iters} steps): {sorted(lives, reverse=True)}")
    if best[1] is not None:
        print(f"    exact dims over Q of the best: {dims_exact(best[1], d)}", flush=True)


def self_check():
    rng = np.random.default_rng(0)
    assert dims_mod(rng.integers(-3, 4, size=(3, 9)), 3) == [3, 6, 9, 9, 0]
    rel13 = q._int_null(q.INT_EXAMPLES[3][1], 9)
    s13 = [3, 6, 10, 14, 16, 17, 17, 16, 14, 11, 7, 3, 1, 0]
    assert dims_mod(rel13, 3) == s13 and dims_exact(rel13, 3) == s13
    print("self-check (d = 3): generic series 3,6,9,9,0 and the lifetime-13 example reproduced (mod P and over Q)")
    # embedding of the d = 3 example into d = 4: forbid every pair that involves the new level e_3
    emb = [[0] * 16 for _ in rel13]
    for k, w in enumerate(rel13):
        for i in range(3):
            for j in range(3):
                emb[k][4 * i + j] = w[3 * i + j]
    emb += [[int(t == 4 * i + j) for t in range(16)] for i in range(4) for j in range(4) if 3 in (i, j)]
    print("d = 4, embedded d = 3 example (10 relations): exact dims", dims_exact(emb, 4))
    for r in (5, 6, 7, 8):
        print(f"d = 4, generic r = {r}: dims mod P {dims_mod(rng.integers(-3, 4, size=(r, 16)), 4)}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "climb":
        climb(4, int(sys.argv[2]), "square" in sys.argv)
    else:
        self_check()
        for (r, name), (lifetime, W) in sorted(EXAMPLES4.items()):
            dd = dims_exact(W, 4)
            assert len(dd) - 1 == lifetime and dd[-1] == 0
            print(f"d = 4, r = {r} ({name}): exact dims over Q {dd}  =>  lifetime {lifetime}")
        print("DONE")

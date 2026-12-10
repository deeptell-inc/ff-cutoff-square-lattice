"""Classical (product-basis-diagonal) frustration-free cutoff on the open square lattice.

A diagonal projector Hamiltonian with allowed horizontal pairs H and vertical pairs V over d
symbols is FF on L x L iff an L x L tiling exists (its kernel is spanned by the allowed
configurations).  For each (H, V) we compute T = sup{L : an L x L tiling exists}:
  * T = inf is certified by a tiling that is periodic in x and eventually periodic in y;
  * T finite is certified by exhaustive transfer (no (T+1) x (T+1) tiling).
The classical cutoff is  max over finite T of (T + 1).  Instances with neither certificate are
reported as unresolved.

Run:  python classical_cutoff.py        (d = 2 and d = 3 exhaustively, d = 4 sampled)
The exhaustive d = 4 computation is classical_d4.c (cutoff 6); the d = 4 sample here only gives the
lower bound 5 and leaves pairs with period-5 tilings unresolved (PMAX = 4).
"""
import itertools
import sys
from multiprocessing import Pool

import numpy as np

INF = 10**9
PMAX = {2: 6, 3: 6, 4: 4}   # horizontal periods tried for the periodic certificate
LMAX = {2: 10, 3: 12, 4: 8}  # largest square tried before declaring "unresolved"


def tiles(H, V, Lx, Ly):
    """Does an Lx x Ly tiling exist?  Broken-line transfer; H[a,b]: a left of b, V[a,b]: a below b."""
    d = H.shape[0]
    F = np.ones((d,) * Lx, dtype=bool)  # set of realisable frontiers (last Lx cells)
    for k in range(Lx - 1):
        F &= H.reshape((1,) * k + (d, d) + (1,) * (Lx - k - 2))
    Vt = V.T.astype(np.uint8)
    for _ in range(1, Ly):
        if not F.any():
            return False
        for k in range(Lx):
            G = np.moveaxis(F, k, 0).reshape(d, -1).astype(np.uint8)
            F = np.moveaxis(((Vt @ G) > 0).reshape((d,) * Lx), 0, k)
            if k > 0:
                F = F & H.reshape((1,) * (k - 1) + (d, d) + (1,) * (Lx - k - 1))
    return bool(F.any())


def periodic(H, V, pmax):
    """Smallest horizontal period p <= pmax admitting a tiling of every size, else 0."""
    d = H.shape[0]
    for p in range(1, pmax + 1):
        R = np.array([r for r in itertools.product(range(d), repeat=p)
                      if all(H[r[k], r[(k + 1) % p]] for k in range(p))], dtype=int)
        if len(R) == 0:
            continue
        T = np.ones((len(R), len(R)), dtype=bool)
        for k in range(p):
            T &= V[R[:, k][:, None], R[:, k][None, :]]
        alive = np.ones(len(R), dtype=bool)
        while True:  # trim rows without a successor; survivors lie on or lead into a cycle
            new = alive & T[:, alive].any(axis=1)
            if new.sum() == alive.sum():
                break
            alive = new
        if alive.any():
            return p
    return 0


def lifetime(H, V):
    """(T, period): T = INF with a periodic certificate, a finite T, or -1 if unresolved."""
    d = H.shape[0]
    p = periodic(H, V, PMAX[d])
    if p:
        return INF, p
    for L in range(1, LMAX[d] + 1):
        if not tiles(H, V, L, L):
            return L - 1, 0
    return -1, 0


def unpack(code, d):
    n = d * d
    bits = [(code >> i) & 1 for i in range(2 * n)]
    return (np.array(bits[n:], dtype=bool).reshape(d, d), np.array(bits[:n], dtype=bool).reshape(d, d))


def job(args):
    code, d = args
    return code, lifetime(*unpack(code, d))


def canonical_codes(d):
    """Canonical representative of every (H, V) under relabelling, transposition x<->y and reflections."""
    n = d * d
    masks = np.arange(1 << n)
    bit = lambda a, b: d * a + b

    def table(f):  # action on n-bit masks of a map on pairs (a,b)
        out = np.zeros(1 << n, dtype=np.int64)
        for a in range(d):
            for b in range(d):
                out |= ((masks >> bit(a, b)) & 1) << bit(*f(a, b))
        return out

    tr = table(lambda a, b: (b, a))
    perms = [table(lambda a, b, s=s: (s[a], s[b])) for s in itertools.permutations(range(d))]
    Hs, Vs = np.meshgrid(masks, masks, indexing="ij")
    Hs, Vs = Hs.ravel(), Vs.ravel()
    best = np.full(Hs.shape, np.iinfo(np.int64).max)
    for pt in perms:
        for fx in (False, True):
            for fy in (False, True):
                h = pt[tr[Hs]] if fx else pt[Hs]
                v = pt[tr[Vs]] if fy else pt[Vs]
                best = np.minimum(best, np.minimum((h << n) | v, (v << n) | h))
    return (Hs << n) | Vs, best


def exhaustive(d):
    codes, canon = canonical_codes(d)
    reps, counts = np.unique(canon, return_counts=True)
    with Pool() as pool:
        res = dict(pool.imap_unordered(job, [(int(c), d) for c in reps], chunksize=32))
    hist = {}
    for c, n in zip(reps, counts):
        hist[res[int(c)][0]] = hist.get(res[int(c)][0], 0) + int(n)
    # validate the symmetry reduction on a random unreduced sample
    rng = np.random.default_rng(0)
    for i in rng.choice(len(codes), size=min(len(codes), 400), replace=False):
        assert lifetime(*unpack(int(codes[i]), d))[0] == res[int(canon[i])][0], "symmetry reduction broken"
    return res, hist, len(reps)


def report(d):
    res, hist, norb = exhaustive(d)
    finite = [t for t in hist if 0 <= t < INF]
    Tmax = max(finite)
    print(f"d = {d}: {sum(hist.values())} pairs (H,V), {norb} symmetry classes")
    for t in sorted(hist):
        name = {INF: "all sizes (periodic certificate)", -1: "UNRESOLVED"}.get(t, f"largest tileable square {t}")
        print(f"   {name:36s} {hist[t]:8d}")
    print(f"   max horizontal period needed: {max(p for _, p in res.values())}")
    print(f"   classical cutoff = {Tmax + 1}" + ("" if -1 not in hist else "  (lower bound only: unresolved instances)"))
    for c, (t, _) in res.items():
        if t == Tmax:
            H, V = unpack(c, d)
            print("   an extremal instance:  H =", H.astype(int).tolist(), " V =", V.astype(int).tolist())
            break
    return Tmax + 1, hist


def sample(d, n, seed=1):
    """Random search: a lower bound on the classical cutoff for larger d."""
    rng = np.random.default_rng(seed)
    codes = set()
    while len(codes) < n:
        dens = rng.uniform(0.2, 0.7, size=2)
        bits = np.concatenate([rng.random(d * d) < dens[0], rng.random(d * d) < dens[1]])
        codes.add(int(sum(int(b) << i for i, b in enumerate(bits))))
    with Pool() as pool:
        res = dict(pool.imap_unordered(job, [(c, d) for c in codes], chunksize=64))
    finite = {c: t for c, (t, _) in res.items() if 0 <= t < INF}
    c = max(finite, key=finite.get)
    H, V = unpack(c, d)
    unres = sum(t == -1 for t, _ in res.values())
    print(f"d = {d}: sampled {n} pairs; longest finite lifetime {finite[c]} -> classical cutoff >= {finite[c] + 1}"
          f"; unresolved {unres}")
    print("   H =", H.astype(int).tolist(), " V =", V.astype(int).tolist())


def self_check():
    # a d-vertex directed path with the other direction unconstrained lives exactly to L = d
    for d in (2, 3, 4):
        H = np.zeros((d, d), dtype=bool)
        H[np.arange(d - 1), np.arange(1, d)] = True
        assert lifetime(H, np.ones((d, d), dtype=bool))[0] == d
    # brute force agrees with the transfer on tiny cases
    rng = np.random.default_rng(2)
    for _ in range(200):
        H, V = rng.random((3, 3)) < 0.5, rng.random((3, 3)) < 0.5
        brute = any(all(H[g[i][j], g[i + 1][j]] for i in range(2) for j in range(3)) and
                    all(V[g[i][j], g[i][j + 1]] for i in range(3) for j in range(2))
                    for flat in itertools.product(range(3), repeat=9)
                    for g in [[flat[0:3], flat[3:6], flat[6:9]]])
        assert brute == tiles(H, V, 3, 3)


if __name__ == "__main__":
    if "--sample4" in sys.argv:
        sample(4, 20000)
        sys.exit()
    self_check()
    c2, _ = report(2)
    assert c2 == 3, "regression: the classical qubit cutoff must be 3"
    c3, h3 = report(3)
    if "--no-sample" not in sys.argv:
        sample(4, 20000)
    print("DONE")

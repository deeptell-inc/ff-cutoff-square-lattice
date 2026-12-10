"""Quadratic algebras A = k<x,y,z>/(zz, f, g): coverage, the factor [m], census over F_q, certificates.

Conventions: a quadratic form is a 9-vector, index 3*i + j for x_i x_j (x, y, z = 0, 1, 2); W = 3 x 9 rows
spanning R.  D_n = dim A_n.  All dimensions computed here are exact over the stated field F_p
(for integer data reduced mod p they are upper bounds for the dimensions over Q; a 0 is exact).

  python z2_family.py                 default run (a few minutes): WP1, WP2, census F_2 (two ways), F_3, F_5
  python z2_family.py census 7        census over F_7 up to symmetry (4 minutes); census 11 is long (Z2_DEADLINE seconds)
  python z2_family.py brute 3         brute-force census over F_3 (all 896,260 subspaces), compared with the reduced one
  python z2_family.py wp2 211         the scan of WP2 over another prime
  python z2_family.py lines 5         three-line / free-module structure of all long-lived census members over F_5
  python z2_family.py find 5 3,6,10,14,16,17,17,16,14,11,7,3,1      representatives over F_5 with a given series
See z2_family.md for the statements and proofs behind every certificate.
"""
import itertools
import sys
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np

import e1_check
import qutrit_long_paths as qlp

NPROC = 8
XY, ZP = [0, 1, 3, 4], [2, 5, 6, 7]          # coordinates of xx,xy,yx,yy and of xz,yz,zx,zy


def null(M, p):
    e1_check.P = p                            # ponytail: e1_check keeps its modulus in a module global
    return e1_check.null_mod(np.asarray(M, dtype=np.int64).reshape(-1, np.shape(M)[-1]) % p)


def rank(M, p):
    M = np.asarray(M, dtype=np.int64)
    return M.shape[1] - null(M, p).shape[1] if M.size else 0


def tower(W, p, nmax=40, dmax=150, d=3):
    """dims [D_1, D_2, ...] and Qs with Qs[n-1] = matrix of A_{n-1} (x) V -> A_n (D_n x d*D_{n-1},
    column d*a + j = (basis vector a) * x_j).  Same recursion as qutrit_long_paths.algebra_dims."""
    Wt = np.asarray(W, dtype=np.int64).reshape(-1, d, d) % p
    Q, Dprev, dims, Qs = np.eye(d, dtype=np.int64), 1, [d], []
    Qs.append(Q)
    while dims[-1] and len(dims) < nmax and dims[-1] <= dmax:
        D = Q.shape[0]
        rel = (np.einsum("kij,bai->kabj", Wt, Q.reshape(D, Dprev, d)) % p).reshape(-1, d * D)
        Q, Dprev = null(rel, p).T, D
        dims.append(Q.shape[0])
        Qs.append(Q)
    return dims, Qs


def rmul(Qs, n, u, p, d=3):
    """Matrix of right multiplication by u = sum u_j x_j : A_{n-1} -> A_n."""
    Q = Qs[n - 1]
    return (Q.reshape(Q.shape[0], -1, d) @ np.asarray(u, dtype=np.int64)) % p


def opposite(W, d=3):
    return np.asarray(W).reshape(-1, d, d).transpose(0, 2, 1).reshape(-1, d * d)


# ------------------------------------------------------------------ certificates of infinite dimension
def b_dims(W, p):
    """Series of B = A/(z) = k<x,y>/(R0) up to degree 4 (R0 = the x,y-part of the relations)."""
    R0 = np.asarray(W)[:, XY] % p
    return tower(R0, p, nmax=4, dmax=99, d=2)[0] if R0.any() else [2, 4, 8, 16]


def product_cycle(W, p):
    """A closed walk in the graph on P^2(F_p): a -> b iff every relation vanishes on a (x) b."""
    pts = np.array([v for v in itertools.product(range(p), repeat=3) if any(v) and v[next(i for i in range(3) if v[i])] == 1])
    Wt = np.asarray(W).reshape(-1, 3, 3)
    adj = ~(np.einsum("ai,kij,bj->kab", pts, Wt, pts) % p).any(axis=0)
    reach = adj.copy()
    for _ in range(len(pts).bit_length()):
        reach = reach | ((reach.astype(np.int64) @ reach.astype(np.int64)) > 0)
    return bool(np.diag(reach).any())


def surjection(dims, Qs, p, rng, maxunk=2500, tries=6):
    """n < n' and an onto map phi: A_n' -> A_n with (phi (x) 1)(I_n') inside I_n, I_m = ker(A_m (x) V -> A_{m+1}).
    Then D_{n'+k} >= D_{n+k} for all k (z2_family.md, Lemma C), so A is infinite-dimensional."""
    N = len(dims) - 1                          # degrees with A_{n+1} computed: n = 1 .. N
    per = [(0, N - k, N) for k in range(1, min(25, N - 3)) if dims[N - k - 1] == dims[N - 1] <= 90]   # periodic tails first
    gen = sorted((dims[n - 1] * dims[m - 1], n, m) for n in range(1, min(N, 9)) for m in range(n + 1, min(N, n + 9) + 1)
                 if dims[m - 1] >= dims[n - 1] and dims[n - 1] * dims[m - 1] <= maxunk)
    for _, n, m in per + gen[:40]:
        Dn, Dm = dims[n - 1], dims[m - 1]
        Qn = Qs[n].reshape(-1, Dn, 3)                              # A_n (x) V -> A_{n+1}
        Im = null(Qs[m], p).T.reshape(-1, Dm, 3)                   # basis of I_m
        E = np.einsum("cbj,maj->cmba", Qn, Im).reshape(-1, Dn * Dm) % p
        S = null(E, p) if E.size else np.eye(Dn * Dm, dtype=np.int64)
        if S.shape[1] == 0:
            continue
        for _ in range(tries):
            phi = (S @ rng.integers(0, p, size=S.shape[1]) % p).reshape(Dn, Dm)
            if rank(phi.T, p) == Dn:
                assert not (np.einsum("cbj,ba,maj->cm", Qn, phi, Im) % p).any()   # the certificate itself
                return n, m
    return None


def _irreducible(m, p):
    """Is t^e + m[e-1] t^(e-1) + ... + m[0] irreducible over F_p?  Trial division by all monic divisors of degree <= e/2."""
    e = len(m)
    for dg in range(1, e // 2 + 1):
        for low in itertools.product(range(p), repeat=dg):
            r, dv = list(m) + [1], list(low) + [1]
            for k in range(e, dg - 1, -1):
                c = r[k]
                for i in range(dg + 1):
                    r[k - dg + i] = (r[k - dg + i] - c * dv[i]) % p
            if not any(r):
                return False
    return True


def gf_tables(p, e):
    """Addition and multiplication tables of F_{p^e}; element = integer whose base-p digits are the
    coefficients (constant term lowest), so 0..p-1 is the prime field."""
    q, pw = p**e, p ** np.arange(e)
    dig = (np.arange(q)[:, None] // pw) % p
    add = (((dig[:, None, :] + dig[None, :, :]) % p) @ pw).astype(np.int32)
    m = np.array(next(m for m in itertools.product(range(p), repeat=e) if _irreducible(m, p)))
    C = np.zeros((q, q, 2 * e - 1), dtype=np.int32)
    for i in range(e):
        for j in range(e):
            C[:, :, i + j] += (dig[:, None, i] * dig[None, :, j]).astype(np.int32)
    C %= p
    for k in range(2 * e - 2, e - 1, -1):                      # t^k = -(m . t^(k-e..k-1))
        C[:, :, k - e:k] = (C[:, :, k - e:k] - C[:, :, k:k + 1] * m) % p
    mul = (C[:, :, :e] @ pw).astype(np.int32)
    assert (mul[1:, 1:] != 0).all()                            # no zero divisors: a field
    return add, mul


_GF = {}


def product_cycle_ext(W, p, e):
    """product_cycle over F_{p^e}: a periodic product vector over an extension field is a nonzero
    element of G_n (x) F_{p^e} for every n, and D_n does not change under field extension.
    Only points a with a successor matter: det[W_k(a (x) e_j)] = 0."""
    if (p, e) not in _GF:
        add, mul = gf_tables(p, e)
        q = p**e
        r = np.arange(q)
        pts = np.concatenate([np.stack([np.ones(q * q, dtype=np.int64), np.repeat(r, q), np.tile(r, q)], 1),
                              np.stack([np.zeros(q, dtype=np.int64), np.ones(q, dtype=np.int64), r], 1), [[0, 0, 1]]])
        _GF[(p, e)] = add, mul, pts
    add, mul, pts = _GF[(p, e)]
    Wt = np.asarray(W).reshape(-1, 3, 3) % p

    def lin(k, j, P):                                          # sum_i W[k,i,j] a_i
        acc = np.zeros(len(P), dtype=np.int64)
        for i in range(3):
            if Wt[k, i, j]:
                acc = add[acc, mul[int(Wt[k, i, j]), P[:, i]]]
        return acc

    Rm = [[lin(k, j, pts) for j in range(3)] for k in range(3)]
    det = np.zeros(len(pts), dtype=np.int64)
    for perm, sign in (((0, 1, 2), 1), ((1, 2, 0), 1), ((2, 0, 1), 1), ((0, 2, 1), p - 1), ((2, 1, 0), p - 1), ((1, 0, 2), p - 1)):
        det = add[det, mul[sign, mul[mul[Rm[0][perm[0]], Rm[1][perm[1]]], Rm[2][perm[2]]]]]
    X = pts[det == 0]
    if len(X) == len(pts):
        return True                                            # every point has a successor
    if len(X) > 8000:
        return False                                           # ponytail: skip huge curves instead of a 64M-pair table
    bad = np.zeros((len(X), len(X)), dtype=bool)
    for k in range(3):
        acc = np.zeros((len(X), len(X)), dtype=np.int64)
        for i in range(3):
            for j in range(3):
                if Wt[k, i, j]:
                    acc = add[acc, mul[int(Wt[k, i, j]), mul[X[:, i][:, None], X[:, j][None, :]]]]
        bad |= acc != 0
    adj, alive = ~bad, np.ones(len(X), dtype=bool)
    while True:                                                # strip vertices without a successor
        nxt = alive & (adj[:, alive].any(axis=1))
        if (nxt == alive).all():
            return bool(alive.any())
        alive = nxt


def linear_quotient(W, p):
    """Some C = A/(u), u a linear form over F_p, with C_4 != 0 (then C, hence A, is infinite: Lemma A)."""
    Wt = np.asarray(W).reshape(-1, 3, 3)
    for u in itertools.product(range(p), repeat=3):
        if any(u) and u[next(i for i in range(3) if u[i])] == 1:
            T = null([list(u)], p).T                           # 2 x 3, T u = 0: the map V -> V/ku
            R = np.einsum("ai,kij,bj->kab", T, Wt, T).reshape(-1, 4) % p
            d = tower(R, p, nmax=4, dmax=99, d=2)[0] if R.any() else [2, 4, 8, 16]
            if len(d) >= 4 and d[3] > 0:
                return True
    return False


def certify_infinite(W, p, dims, Qs, rng, deep=True):
    """Name of the first certificate that fires, or None.  Cheapest first.  (B infinite is tested in classify.)"""
    for n in range(3, len(dims)):              # dims[n-1] = D_n
        if 1 <= dims[n - 1] <= 3 and dims[n] >= dims[n - 1]:
            return "tail"                      # [IS21] Theorems 1.1-1.3
    if product_cycle(W, p):
        return "cycle"
    if surjection(dims, Qs, p, rng):
        return "surj"
    if linear_quotient(W, p):
        return "lin"
    for e in (2, 3, 4, 5, 6) if deep else ():
        if p**e <= 2500 and product_cycle_ext(W, p, e):
            return f"cycle/F_{p}^{e}"
    return None


def classify(W, p, rng=None, nmax=40, dmax=150):
    """(kind, data, D_3, series of B): kind 'fin' (data = series), 'inf' (data = certificate) or 'open'."""
    b = b_dims(W, p)
    extra = (tower(W, p, nmax=3)[0][2], tuple(b))
    if len(b) >= 4 and b[3] > 0:
        return "inf", "B", *extra              # B = A/(z) has B_4 != 0, hence is infinite (Lemma A)
    dims, Qs = tower(W, p, nmax, dmax)
    if dims[-1] == 0:
        return "fin", tuple(dims[:-1]), *extra
    c = certify_infinite(W, p, dims, Qs, rng or np.random.default_rng(0))
    return ("inf", c, *extra) if c else ("open", (len(dims), dims[-1]), *extra)


# ------------------------------------------------------------------ enumeration
def subspaces2(n, q):
    """All 2-dimensional subspaces of F_q^n as reduced row echelon bases."""
    for i, j in itertools.combinations(range(n), 2):
        f1 = [c for c in range(i + 1, n) if c != j]
        f2 = list(range(j + 1, n))
        for a in itertools.product(range(q), repeat=len(f1)):
            r1 = [0] * n
            r1[i] = 1
            for c, v in zip(f1, a):
                r1[c] = v
            for b in itertools.product(range(q), repeat=len(f2)):
                r2 = [0] * n
                r2[j] = 1
                for c, v in zip(f2, b):
                    r2[c] = v
                yield r1, r2


def member(f8, g8):
    """W = [zz, f, g] from two 8-vectors (coordinates 0..7 of the 9, the zz coordinate omitted)."""
    return np.array([[0] * 8 + [1], list(f8) + [0], list(g8) + [0]], dtype=np.int64)


def _job(args):
    p, chunk, control = args
    rng, out = np.random.default_rng(1), Counter()
    for i, (f, g, mult) in enumerate(chunk):
        W = member(f, g)
        res = classify(W, p, rng)
        out[res] += mult
        kind = res[0]
        if kind == "fin" and control and i % control == 0:   # negative control: no certificate may fire on a finite algebra
            out[("control", 0, 0, ())] += 1
            dims, Qs = tower(W, p)
            assert certify_infinite(W, p, dims, Qs, rng, deep=p <= 3) is None, (W.tolist(), dims)
    return out


def run(p, items, control, deadline, label):
    """items: iterable of (f8, g8, multiplicity).  Prints the census table; returns the Counter."""
    t0, tot, done = time.time(), Counter(), True
    it = iter(items)
    chunks = iter(lambda: (p, list(itertools.islice(it, 200)), control), (p, [], control))
    with Pool(NPROC) as pool:
        for out in pool.imap_unordered(_job, chunks):
            tot.update(out)
            if time.time() - t0 > deadline:
                done = False
                pool.terminate()
                break
    report(p, tot, label + ("" if done else "  [STOPPED AT THE DEADLINE: PARTIAL]"), time.time() - t0)
    return tot


def mform(series):
    """m if H = [m] * c with c = (1 - t) H cut at its first non-positive coefficient, else None."""
    full = [1] + list(series) + [0]
    delta = [1] + [full[n] - full[n - 1] for n in range(1, len(full))]
    d = next(i for i, x in enumerate(delta) if x <= 0)
    c = delta[:d]
    for m in range(2, len(full)):
        if all(delta[n] == (c[n] if n < d else 0) - (c[n - m] if 0 <= n - m < d else 0) for n in range(len(delta))) and d + m == len(full):
            return m
    return None


def report(p, tot, label, secs):
    ctl = tot.pop(("control", 0, 0, ()), 0)
    n = sum(tot.values())
    fin, inf, opn, d3 = Counter(), Counter(), Counter(), Counter()
    for k, v in tot.items():
        {"fin": fin, "inf": inf, "open": opn}[k[0]][k[1]] += v
        d3[(k[2], k[3][:3], k[0] if k[0] != "inf" else "inf:" + k[1])] += v
    print(f"\n=== F_{p}: {label}: {n} members ({secs:.0f} s) ===")
    print(f"  finite-dimensional: {sum(fin.values())} members, {len(fin)} distinct series; "
          f"maximal lifetime {max((len(k) for k in fin), default=0)}")
    for k, v in sorted(fin.items(), key=lambda kv: (len(kv[0]), kv[0])):
        print(f"    lifetime {len(k):2d}  x {v:11d}  {list(k)}" + (f"   = [{mform(k)}] * c" if mform(k) else ""))
    print(f"  infinite-dimensional (certified): {sum(inf.values())}  by certificate {dict(inf)}")
    print(f"  UNDECIDED (alive at the cap, no certificate): {sum(opn.values())}  {dict(sorted(opn.items())) if opn else ''}")
    if ctl:
        print(f"  negative control: all certificates were run on {ctl} finite representatives; none fired")
    print("  by (D_3, first degrees of B = A/(z), outcome), members with B finite only:")
    for k, v in sorted(d3.items(), key=str):
        if k[2] != "inf:B":
            print(f"    D_3 = {k[0]}, B = {list(k[1])}, {k[2]}: {v}")
    sys.stdout.flush()


def brute(p, deadline=3000, control=True):
    return run(p, ((f, g, 1) for f, g in subspaces2(8, p)), control, deadline, "brute force, all 2-dim subspaces of forms mod zz")


def rref(rows, p):
    """Reduced row echelon form mod p as a tuple of tuples (zero rows dropped), and the pivot columns."""
    M, piv = [[int(x) % p for x in r] for r in rows], []
    for c in range(len(M[0])):
        k = next((i for i in range(len(piv), len(M)) if M[i][c]), None)
        if k is None:
            continue
        r = len(piv)
        M[r], M[k] = M[k], M[r]
        inv = pow(M[r][c], -1, p)
        M[r] = [x * inv % p for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c]:
                M[i] = [(x - M[i][c] * y) % p for x, y in zip(M[i], M[r])]
        piv.append(c)
    return tuple(tuple(r) for r in M[:len(piv)]), piv


def subst(W, S, p):
    """The relations after the substitution x_i -> sum_j S[i][j] x_j: forms F -> S^T F S."""
    S = np.asarray(S, dtype=np.int64)
    return (np.einsum("ia,kij,jb->kab", S, np.asarray(W).reshape(-1, 3, 3), S) % p).reshape(-1, 9)


def reduced_items(p):
    """Representatives of all members with B = A/(z) finite, with multiplicities (z2_family.md, WP3):
    R0 up to GL_2(F_p) (orbits found by brute force on Gr(2,4)), lifts of R0 up to the translations
    x -> x + sz, y -> y + tz and the scaling of z.  Returns (items, number of members covered)."""
    g0 = next(a for a in range(1, p) if len({pow(a, k, p) for k in range(p - 1)}) == p - 1)
    gens = [[[1, 1], [0, 1]], [[0, 1], [1, 0]], [[g0, 0], [0, 1]]]          # generators of GL_2(F_p)
    act = lambda sp, g: rref([list((np.array(g).T @ np.array(r).reshape(2, 2) @ np.array(g) % p).reshape(4)) for r in sp], p)[0]
    seen, items, covered = set(), [], 0
    for sp in subspaces2(4, p):
        sp = rref(sp, p)[0]
        if sp in seen:
            continue
        orbit, todo = {sp}, [sp]
        while todo:
            cur = todo.pop()
            for g in gens:
                nb = act(cur, g)
                if nb not in orbit:
                    orbit.add(nb)
                    todo.append(nb)
        seen |= orbit
        emb = lambda r, phi=(0, 0, 0, 0): [r[0], r[1], phi[0], r[2], r[3], phi[1], phi[2], phi[3]]   # 8 coords, ZP <- phi
        W0 = member(emb(sp[0]), emb(sp[1]))
        b = b_dims(W0, p)
        if len(b) >= 4 and b[3] > 0:
            continue                                                         # B infinite: all q^8 lifts are infinite
        tau = []
        for s_, t_ in ((1, 0), (0, 1)):
            W1 = subst(W0, [[1, 0, s_], [0, 1, t_], [0, 0, 1]], p)
            assert (W1[1:, XY] == W0[1:, XY]).all() and not W1[0, :8].any()
            tau.append(list(W1[1, ZP]) + list(W1[2, ZP]))
        _, piv = rref(tau, p) if any(any(t) for t in tau) else ((), [])
        free = [c for c in range(8) if c not in piv]
        base = len(orbit) * p ** len(piv)
        for v in itertools.product(range(p), repeat=len(free)):
            lead = next((x for x in v if x), None)
            if lead not in (None, 1):
                continue                                                     # projective representatives
            phi = [0] * 8
            for c, x in zip(free, v):
                phi[c] = x
            items.append((emb(sp[0], phi[:4]), emb(sp[1], phi[4:]), base * (1 if lead is None else p - 1)))
        covered += len(orbit) * p**8
    return items, covered


def census(p, deadline=3000, control=False):
    """Every member of the family over F_p: B-infinite members are counted, the others are computed
    up to the symmetries of reduced_items."""
    items, covered = reduced_items(p)
    total = (p**8 - 1) * (p**7 - 1) // ((p * p - 1) * (p - 1))
    assert sum(m for _, _, m in items) == covered
    tot = run(p, items, control, deadline, f"all {total} members; {total - covered} have B infinite (not listed below), "
              f"{covered} have B finite and are computed on {len(items)} representatives")
    return tot, total - covered


# ------------------------------------------------------------------ WP1: coverage; WP2: the factor [m]
S1 = [[0, 0, 0, 0, 0, 0, 0, 0, 1], [0, 0, 1, -2, -6, 3, 0, 0, 0], [1, 0, 0, 0, 1, 0, 0, 2, 0]]
_K10 = [[-1, 1, 1, 0, 0, 2, 1, 0, -1], [0, 0, 0, 0, 0, 1, 2, 0, 0], [1, 0, 0, -1, 0, -1, 2, 0, -2], [2, -2, 0, -1, 0, 1, 2, 1, 2], [0, 0, -1, 0, 0, -2, 2, 0, 1], [2, -2, -2, 0, 0, 2, -1, 0, 2]]
_K11 = [[-2, 0, -2, 2, 0, 0, 0, 1, 0], [-2, 0, 0, 0, 0, 0, 2, 0, 0], [1, -1, 2, 1, 0, -1, 1, 0, 0], [1, 2, 0, 0, 1, -1, 2, 0, 0], [2, 0, 2, 0, 0, 0, 1, 0, 0], [0, 0, 0, 1, -1, 0, -1, 0, 0]]
_K13 = [[0, 0, 0, 0, -1, 0, 0, -1, 0], [0, 0, 0, -2, -1, -2, 0, -1, 0], [0, 1, 1, 1, 1, 0, 0, 2, -1], [-1, 0, 0, 0, -1, 0, 0, -1, 1], [1, 0, 0, 1, 1, -1, 0, 2, -1], [0, -2, 0, -1, -2, -1, -1, -1, 1]]
# (name, field: 0 = Q or a prime, relations, linear form whose square lies in R, source)
EXAMPLES = [
    ("S1", 0, S1, (0, 0, 1), "certificates_data.md part A"),
    ("lifetime 13, hill climb in the family", 0, [[0, 0, 0, 0, 0, 0, 0, 0, 1], [-2, 3, 2, -1, 1, -2, -3, -1, 0], [0, -1, 2, 0, 1, -1, 0, 2, 0]], (0, 0, 1), "qutrit_structure_output.txt"),
    ("lifetime 13, unrestricted hill climb", 0, qlp._int_null(_K13, 9), (1, 0, 1), "qutrit_long_paths_search_output.txt"),
    ("L11", 0, qlp._int_null(_K11, 9), (0, 0, 1), "qutrit_long_paths_search_output.txt"),
    ("L10", 0, qlp._int_null(_K10, 9), (0, 1, 0), "qutrit_long_paths_search_output.txt"),
    ("S2", 13, [[0, 0, 0, 0, 0, 0, 0, 0, 1], [9, 4, 9, 12, 0, 1, 10, 12, 0], [6, 10, 5, 3, 10, 3, 5, 8, 0]], (0, 0, 1), "certificates_data.md part D"),
    ("lifetime 13 over F_5", 5, [[0, 0, 0, 0, 0, 0, 0, 0, 1], [4, 4, 1, 4, 1, 2, 3, 2, 0], [3, 1, 1, 3, 2, 2, 1, 2, 0]], (0, 0, 1), "qutrit_structure_output.txt"),
    ("lifetime 13 over F_7", 7, [[0, 0, 0, 0, 0, 0, 0, 0, 1], [3, 5, 4, 4, 3, 2, 1, 2, 0], [1, 4, 3, 1, 3, 4, 6, 5, 0]], (0, 0, 1), "qutrit_structure_output.txt"),
    ("lifetime 13 over F_11", 11, [[0, 0, 0, 0, 0, 0, 0, 0, 1], [2, 9, 5, 0, 0, 0, 8, 5, 0], [5, 3, 9, 6, 9, 10, 8, 8, 0]], (0, 0, 1), "qutrit_structure_output.txt"),
    ("lifetime 13 over F_13", 13, [[0, 0, 0, 0, 0, 0, 0, 0, 1], [1, 8, 10, 8, 3, 10, 5, 12, 0], [6, 9, 8, 2, 0, 6, 1, 4, 0]], (0, 0, 1), "qutrit_structure_output.txt"),
    ("lifetime 13 over F_17", 17, [[0, 0, 0, 0, 0, 0, 0, 0, 1], [15, 9, 2, 12, 12, 13, 1, 11, 0], [6, 0, 13, 3, 1, 9, 14, 3, 0]], (0, 0, 1), "qutrit_structure_output.txt"),
    ("lifetime 13 over F_19", 19, [[0, 0, 0, 0, 0, 0, 0, 0, 1], [10, 15, 2, 10, 18, 14, 18, 10, 0], [5, 13, 14, 6, 8, 18, 1, 14, 0]], (0, 0, 1), "qutrit_structure_output.txt"),
]
PBIG = e1_check._prime_1mod4(1 << 22)          # the large prime of e1_check, used for mod-p work on integer data


def r0_type(W, sq, p):
    """Move the square to z, return (dim R0, type in Lemma 2.3 of arXiv:1806.06844, alpha^2, invariant I).
    Exact: Fractions when p = 0, integers mod p otherwise.  I = disc(q) / q(v0) for the pencil
    M(s,t) = s F0 + t G0, q = det M, eps = M_12 - M_21, v0 = kernel of eps (z2_family.md, WP1)."""
    from fractions import Fraction as Fr
    sq = list(sq)
    k = next(i for i in range(3) if sq[i])
    S = np.zeros((3, 3), dtype=object)             # columns 0,1 orthogonal to sq, column 2 . sq = 1
    others = [i for i in range(3) if i != k]
    for c, i in enumerate(others):
        S[i, c], S[k, c] = Fr(1), -Fr(sq[i], sq[k])
    S[k, 2] = Fr(1, sq[k])
    conv = (lambda x: x) if p == 0 else (lambda x: x.numerator * pow(x.denominator, -1, p) % p)
    inv = (lambda x: 1 / x) if p == 0 else (lambda x: pow(int(x), -1, p))
    red = (lambda x: x) if p == 0 else (lambda x: x % p)
    S = np.array([[conv(Fr(x)) for x in r] for r in S], dtype=object)
    forms = [[red(x) for x in (S.T @ np.array(w, dtype=object).reshape(3, 3) @ S).reshape(9)] for w in W]
    order = [8] + list(range(8))                   # eliminate zz first
    M, piv = [[f[c] for c in order] for f in forms], []
    for c in range(9):
        j = next((i for i in range(len(piv), 3) if M[i][c] != 0), None)
        if j is None:
            continue
        r = len(piv)
        M[r], M[j] = M[j], M[r]
        M[r] = [red(x * inv(M[r][c])) for x in M[r]]
        for i in range(3):
            if i != r and M[i][c] != 0:
                M[i] = [red(x - M[i][c] * y) for x, y in zip(M[i], M[r])]
        piv.append(c)
    assert piv[0] == 0 and not any(M[0][1:]), "the given square is not in R"
    back = lambda row: [row[order.index(c)] for c in range(9)]
    f, g = back(M[1]), back(M[2])
    F0, G0 = [f[c] for c in XY], [g[c] for c in XY]
    dimR0 = sum(1 for v in (F0, G0) if any(v)) if any(F0) and any(G0) and any(red(F0[i] * G0[j] - F0[j] * G0[i]) for i in range(4) for j in range(4)) else (1 if any(F0) or any(G0) else 0)
    Wn = [[0] * 8 + [1], f, g]
    if dimR0 < 2:
        return dimR0, "dim R0 < 2: B infinite", None, None, Wn
    det = lambda m: red(m[0] * m[3] - m[1] * m[2])
    a, c = det(F0), det(G0)
    b = red(det([x + y for x, y in zip(F0, G0)]) - a - c)
    eF, eG = red(F0[1] - F0[2]), red(G0[1] - G0[2])
    qv0, disc = red(a * eG * eG - b * eG * eF + c * eF * eF), red(b * b - 4 * a * c)
    if eF == 0 and eG == 0:
        return 2, "II.1 (symmetric pencil)", None, None, Wn
    if qv0 == 0:
        return 2, ("II.2" if disc != 0 else "II.3-II.5 (B infinite)"), None, None, Wn
    I = red(disc * inv(qv0))
    if red(I + 1) == 0:
        return 2, "II.6/II.7 (B infinite)", None, I, Wn
    return 2, "II.8 = family (9.12)", red(-I * inv(red(1 + I))), I, Wn


def wp1():
    print("\n=== WP1: coverage (exact: over Q for field 0, over F_p otherwise) ===")
    for name, p, W, sq, src in EXAMPLES:
        dimR0, typ, al2, I, Wn = r0_type(W, sq, p)
        pp = p or PBIG
        Wm = np.array([[int(x.numerator * pow(x.denominator, -1, pp) % pp) if p == 0 else int(x) for x in r] for r in Wn])
        dims = tower(Wm, pp)[0]
        print(f"  {name} [{'Q' if p == 0 else f'F_{p}'}; {src}]: dim R0 = {dimR0}, type {typ}, alpha^2 = {al2}"
              f"{'' if p else ' (exact over Q)'}; B series {b_dims(Wm, pp)[:-1]}; D_n {'mod ' + str(pp) if p == 0 else ''} = {dims[:-1]}")
    # D_3 in the two finite types: hand proof in z2_family.md, random check over F_101
    rng, p = np.random.default_rng(3), 101
    for trial in range(400):
        fz, gz = rng.integers(0, p, 4), rng.integers(0, p, 4)
        al = int(rng.integers(0, p))
        if (al * al + 1) % p:
            W = member([1, -al, fz[0], 0, -1, fz[1], fz[2], fz[3]], [0, 0, gz[0], 1, 0, gz[1], gz[2], gz[3]])   # II.8
            assert tower(W, p, nmax=3)[0][2] == 10
        if trial % 2:
            gz = np.array([0, gz[1], 0, gz[1]])                                                                # g1 = c (yz + zy)
        W = member([1, 0, fz[0], -1, 0, fz[1], fz[2], fz[3]], [0, 0, gz[0], 0, 1, gz[1], gz[2], gz[3]])       # II.2
        two_squares = gz[0] == 0 and gz[2] == 0 and gz[1] == gz[3]
        assert tower(W, p, nmax=3)[0][2] == (11 if two_squares else 10)
    print("  D_3 check over F_101 (400 random members): type II.8 always 10; type II.2: 11 iff g = (y + cz)^2 mod zz, else 10")


def _words(Qs, k, p):
    """Coordinates in A_k of all 3^k words (rows; the first letter is the least significant digit of the index)."""
    M = np.eye(3, dtype=np.int64)
    for n in range(2, k + 1):
        M = np.concatenate([(rmul(Qs, n, e, p) @ M.T % p).T for e in np.eye(3, dtype=np.int64)])
    return M


def _lmul(Qs, ww, k, n, p, full):
    """Matrix of a -> a.w : A_n -> A_{n+k}, w = sum of (word index, coefficient)."""
    out = 0
    for idx, c in ww:
        M = np.eye(full[n], dtype=np.int64)
        for t in range(k):
            M = rmul(Qs, n + t + 1, np.eye(3, dtype=np.int64)[(idx // 3**t) % 3], p).reshape(-1, M.shape[0]) @ M % p
        out = (out + c * M) % p
    return out


def wp2(p=101):
    print(f"\n=== WP2: the factor [m] (ranks over F_{p}; the series mod {p} equal the series over Q) ===")
    for name, W, m, side in (("S1", S1, 8, "right"), ("L11", qlp._int_null(_K11, 9), 7, "left"), ("L10", qlp._int_null(_K10, 9), 6, "right")):
        W = np.array(W) if side == "right" else opposite(W)          # left multiplication = right multiplication in A^op
        dims, Qs = tower(W, p)
        dims = dims[:-1]
        N, full = len(dims), [1] + dims[:-1] + [dims[-1]]
        cof = [1] + [d for d in (full[n] - full[n - 1] for n in range(1, N + 1)) if d > 0]
        assert len(cof) == N - m + 2 and all(full[n] - full[n - 1] == (cof[n] if n < len(cof) else 0) - (cof[n - m] if n >= m else 0) for n in range(1, N + 2) if n <= N), name
        cok = lambda u: [1] + [dims[n - 1] - rank(rmul(Qs, n, u, p).reshape(dims[n - 1], -1), p) for n in range(1, N + 1)]

        def index(u):
            v, k = np.array(u) % p, 1
            while v.any() and k <= N:
                k += 1
                v = rmul(Qs, k, u, p) @ v % p if k <= N else v * 0
            return k

        pts = [u for u in itertools.product(range(p), repeat=3) if any(u) and u[next(i for i in range(3) if u[i])] == 1]
        idx = {u: index(u) for u in pts}
        cnt = Counter(idx.values())
        print(f"  {name}: series {dims} = [{m}] * {cof}; {side} multiplication by a linear form u")
        print(f"    nilpotency index of u over the {len(pts)} points of P^2(F_{p}): {dict(sorted(cnt.items()))}")
        for k in sorted(cnt):
            if p - 5 <= cnt[k] <= 2 * p + 5:                         # a curve: which lines?
                P = np.array([u for u in pts if idx[u] == k])
                lines = Counter(tuple(int(x) for x in rref([np.cross(P[i], P[j]) % p], p)[0][0]) for i in range(0, len(P), 7) for j in range(i + 1, len(P), 5))
                print(f"      index {k}: {cnt[k]} points, on the line(s) " + ", ".join(f"{l[0]}a+{l[1]}b+{l[2]}c=0" for l, c in lines.most_common(2) if c > 20))
        free = [u for u in pts if idx[u] == m and sum(cok(u)) == sum(cof)]
        low = Counter(sum(cok(u)) for u in pts if idx[u] == m)
        print(f"    u with u^{m} = 0, u^{m - 1} != 0: {cnt[m]}; dim coker of multiplication by them: {dict(sorted(low.items()))}; "
              f"A free over k[u]/(u^{m}) (needs dim coker = {sum(cof)}): {len(free)} such u")
        rng, gen = np.random.default_rng(1), Counter()
        for _ in range(200):
            gen[tuple(cok(tuple(int(x) for x in rng.integers(0, p, 3))))] += 1
        (top, ntop), = gen.most_common(1)
        print(f"    200 random u: coker series {list(top[:len(cof) + 1])} for {ntop} of them (= cofactor: {list(top[:len(cof)]) == cof and not any(top[len(cof):])})")
        u = next(u for u in [(1, 2, 3)] + pts[1000::37] if idx[u] == N + 1 and list(cok(u)[:len(cof)]) == cof)
        K = null(rmul(Qs, m, u, p).reshape(full[m], -1), p)           # ker(.u) on A_{m-1}
        w = K[:, 0]
        WM = _words(Qs, m - 1, p)
        sol = null(np.vstack([WM, (-w[None, :]) % p]).T, p)
        v = next(sol[:, i] for i in range(sol.shape[1]) if sol[-1, i])
        v = v * pow(int(v[-1]), -1, p) % p
        ww = [(i, int(x)) for i, x in enumerate(v[:-1]) if x]
        ser = [rank(_lmul(Qs, ww, m - 1, n, p, full).reshape(-1, full[n]), p) for n in range(0, N - m + 2)]
        print(f"    u = {u}: ker(.u) in degree {m - 1} is spanned by one element w; series of A.w (from degree {m - 1}) = {ser}; "
              f"equals the cofactor, so ann(u) = A.w: {ser == cof}")


U0 = [  # (name, relations, m, side, u0): found by the scan in wp2 at p = 101, 211, 307 and lifted to Q
    ("S1", S1, 8, "right", (3, -1, -2)),
    ("lifetime 13, hill climb in the family", EXAMPLES[1][2], 8, "right", (2, 1, 3)),
    ("lifetime 13, unrestricted hill climb", EXAMPLES[2][2], 8, "left", (1, 2, -1)),
    ("L11", EXAMPLES[3][2], 7, "left", (2, -2, -3)),
    ("L10", EXAMPLES[4][2], 6, "right", (1, 0, 1)),
]


def tower_exact(W):
    """The recursion over Q with integer matrices (as qutrit_long_paths.algebra_dims_exact, keeping the maps)."""
    W = [list(map(int, w)) for w in W]
    Q, Dprev, dims, Qs = [[int(i == j) for j in range(3)] for i in range(3)], 1, [3], []
    Qs.append(np.array(Q, dtype=object))
    while dims[-1]:
        D = len(Q)
        rel = [[sum(w[3 * i + j] * Q[b][3 * a + i] for i in range(3)) for b in range(D) for j in range(3)]
               for w in W for a in range(Dprev)]
        Q, Dprev = qlp._int_null(rel, 3 * D), D
        dims.append(len(Q))
        Qs.append(np.array(Q, dtype=object).reshape(len(Q), 3 * D))
    return dims[:-1], Qs[:-1]


def wp2_exact():
    """Exact over Q: u0^m = 0, u0^(m-1) != 0, and A is a free module of rank dim A / m over k[u0]/(u0^m)."""
    import sympy as sp
    print("\n=== WP2, exact over Q: the distinguished linear form u0 ===")
    a = sp.Matrix(sp.symbols("x y z"))
    for name, W, m, side, u0 in U0:
        Wm = [sp.Matrix(3, 3, list(w)) for w in W]
        detR = sp.factor(sp.Matrix([list(a.T * M) for M in Wm]).det())       # left factors a with a successor
        detL = sp.factor(sp.Matrix([list((M * a).T) for M in Wm]).det())
        dims, Qs = tower_exact(W if side == "right" else opposite(W).tolist())
        N, total = len(dims), 1 + sum(dims)
        rho = [None] + [Qs[n - 1].reshape(dims[n - 1], -1, 3) @ np.array(u0, dtype=object) for n in range(1, N + 1)]
        v, k = np.array(u0, dtype=object), 1
        while any(v) and k < N:
            k += 1
            v = rho[k] @ v
        index = k if not any(v) else N + 1
        cok = [1] + [dims[n - 1] - rank(np.array(rho[n] % PBIG, dtype=np.int64).reshape(dims[n - 1], -1), PBIG) for n in range(1, N + 1)]
        # rank mod p <= rank over Q, so sum(cok) >= dim coker over Q; u0^m = 0 forces dim coker >= total / m
        ok = index == m and sum(cok) * m == total
        lin = sp.expand(sum(c * x for c, x in zip(u0, a)))
        print(f"  {name}: u0 = {lin}, {side} multiplication; D_n over Q = {dims}")
        print(f"    u0^{m} = 0 and u0^{m - 1} != 0 exactly: {index == m}; coker series {cok[:N - m + 2]} (sum {sum(cok)}), dim A = {total} = {m} * {total // m}"
              f"  =>  A free of rank {total // m} over k[u0]/(u0^{m}): {ok}")
        print(f"    Lemma E: (A/Au0)_n = 0 for n >= {N - m + 2} and u0^{m} = 0 give A_n = 0 for n >= {N + 1}: the bound is attained (lifetime {N})")
        print(f"    det R = {detR};  det L = {detL};  u0 divides det {'R' if side == 'right' else 'L'}: "
              f"{sp.rem(sp.expand(detR if side == 'right' else detL), lin, a[0]) == 0}")
        assert ok


def wp4(p=10007):
    """Data for WP4 (ranks over F_p; the series mod p equal the series over Q for the integer examples):
    the cyclic modules A/Az, A/zA, and the z-adic pieces (z)^k/(z)^(k+1) in each degree."""
    print(f"\n=== WP4 data: A/Az, A/zA and the (z)-adic filtration (ranks over F_p, p = {p} unless stated) ===")
    gen = member([1, 3, 2, 5, 1, 4, 6, 2], [2, 1, 5, 3, 6, 1, 1, 4])
    for name, W, q in (("S1", np.array(S1), p), ("L11", np.array(EXAMPLES[3][2]), p), ("S2 (p = 13)", np.array(EXAMPLES[5][2]), 13), ("a random member", gen, p)):
        dims, Qs = tower(W, q)
        dims = dims[:-1]
        N, E = len(dims), np.eye(3, dtype=np.int64)
        _, Qo = tower(opposite(W), q)
        cok = lambda QQ: [1] + [dims[n - 1] - rank(rmul(QQ, n, E[2], q).reshape(dims[n - 1], -1), q) for n in range(1, N + 1)]
        cur, gr = [(int(i == 2), E[i]) for i in range(3)], []        # (number of letters z, vector): bases of span(words with exactly k z's)
        for n in range(1, N + 1):
            if n > 1:
                nxt = {}
                for k, v in cur:
                    for j in range(3):
                        nxt.setdefault(k + (j == 2), []).append(rmul(Qs, n, E[j], q) @ v % q)
                cur = [(k, b) for k, vs in nxt.items() for b in rref(vs, q)[0]]
            acc, prev, row = [], 0, {}
            for k in sorted({k for k, _ in cur}, reverse=True):      # (z)^k = span of the words with at least k letters z
                acc += [v for kk, v in cur if kk == k]
                r = len(rref(acc, q)[0])
                row[k], prev = r - prev, r
            gr.append({k: v for k, v in sorted(row.items()) if v})
        print(f"  {name}: D = {dims}\n    A/Az: {cok(Qs)}   A/zA: {cok(Qo)}   (Lemma E with u = z: lifetime <= top degree of A/Az + 1)")
        print("    degree n -> {k: dim of (z)^k/(z)^(k+1)}: " + "; ".join(f"{n + 1}: {g}" for n, g in enumerate(gr)))


def subfamily(P=31, count=400):
    """Random members of (9.12) over F_P: all, with c = d = 0 (det R = three lines), and with c = d = p = 0."""
    print(f"\n=== family (9.12) over F_{P}: {count} random members per row (series exact over F_{P}; 'alive' = cap 20 sites / dim 60, not certified) ===")
    rng = np.random.default_rng(0)
    for label, cd0, p0 in (("all parameters", False, False), ("c = d = 0", True, False), ("c = d = p = 0", True, True)):
        cnt = Counter()
        for _ in range(count):
            al, a, b, c, d, pp, qq = (int(t) for t in rng.integers(0, P, 7))
            if (al * al + 1) % P == 0:
                continue
            if cd0:
                c = d = 0
            if p0:
                pp = 0
            dims = tower(member([1, -al, 0, 0, -1, 0, -a, -b], [0, 0, -pp, 1, 0, -qq, -c, -d]), P, 20, 60)[0]
            cnt[str(dims[:-1]) if dims[-1] == 0 else "alive"] += 1
        print(f"  {label}: " + "; ".join(f"{v} x {k}" for k, v in cnt.most_common(4)))


def _lines_job(args):
    p, chunk = args
    E, out = np.eye(3, dtype=np.int64), Counter()
    pts = [u for u in itertools.product(range(p), repeat=3) if any(u) and u[next(i for i in range(3) if u[i])] == 1]

    def conic_rank(W, left):                   # det R(a) = a_z * Q(a): rank of the conic Q (3 smooth, 2 two lines)
        Wt = np.asarray(W).reshape(3, 3, 3)
        Wt = Wt.transpose(0, 2, 1) if left else Wt

        def Q(a):
            R = np.einsum("kij,i->kj", Wt, a) % p
            return int(R[1][0] * R[2][1] - R[1][1] * R[2][0]) % p
        G = [[(2 * Q(E[i]) if i == j else Q(E[i] + E[j]) - Q(E[i]) - Q(E[j])) % p for j in range(3)] for i in range(3)]
        return rank(np.array(G), p)

    def free(W, m, total):                     # number of u in P^2(F_p) with u^m = 0 and A free over k[u]/(u^m) (right mult.)
        dims, Qs = tower(W, p)
        dims, n_free = dims[:-1], 0
        for u in pts:
            v, k = np.array(u), 1
            while v.any() and k < m:
                k += 1
                v = rmul(Qs, k, u, p) @ v % p
            if not v.any() and m * (1 + sum(dims[n - 1] - rank(rmul(Qs, n, u, p).reshape(dims[n - 1], -1), p) for n in range(1, len(dims) + 1))) == total:
                n_free += 1
        return n_free

    for f, g, mult in chunk:
        W = member(f, g)
        dims = tower(W, p, 20, 60)[0]
        if dims[-1] == 0 and len(dims) - 1 >= 9:
            ser = dims[:-1]
            m = mform(ser)
            key = (len(ser), f"[{m}]*c" if m else str(ser[5:]), conic_rank(W, False), conic_rank(W, True))
            out[key + ((free(W, m, 1 + sum(ser)), free(opposite(W), m, 1 + sum(ser))) if m else ())] += 1
    return out


def lines(p):
    """All census representatives over F_p with a finite series of lifetime >= 9: do the cubics det R, det L split
    into three lines, and (for the series of the form [m]*c) is there a linear form u with A free over k[u]/(u^m)?"""
    items, tot = reduced_items(p)[0], Counter()
    with Pool(NPROC) as pool:
        for out in pool.imap_unordered(_lines_job, [(p, items[i:i + 500]) for i in range(0, len(items), 500)]):
            tot.update(out)
    print(f"\n=== F_{p}: representatives with a finite series of lifetime >= 9 ===")
    print("  count  (lifetime, series from D_6 on, rank of the conic of det R, of det L[, number of free u on the right, on the left])")
    for k, v in sorted(tot.items(), key=str):
        print(f"  {v:5d}  {k}")


def _find_job(args):
    p, chunk, targets = args
    out = []
    for f, g, mult in chunk:
        d = tower(member(f, g), p, 16, 20)[0]
        if d[-1] == 0 and tuple(d[:-1]) in targets:
            out.append((tuple(d[:-1]), list(map(int, f)), list(map(int, g)), mult))
    return out


def find(p, targets):
    """Census representatives over F_p with one of the given finite series (dimensions <= 20, lifetime <= 15)."""
    items, found = reduced_items(p)[0], {}
    with Pool(NPROC) as pool:
        for out in pool.imap_unordered(_find_job, [(p, items[i:i + 2000], targets) for i in range(0, len(items), 2000)]):
            for ser, f, g, mult in out:
                found.setdefault(ser, []).append((f, g, mult))
    for ser, L in sorted(found.items()):
        print(f"\nF_{p}: series {list(ser)}: {len(L)} representatives, {sum(m for _, _, m in L)} members; first three"
              " (f, g in the coordinates xx,xy,xz,yx,yy,yz,zx,zy; R = span{zz, f, g}):")
        for f, g, _ in L[:3]:
            print(f"    f = {f}, g = {g}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "default"
    if mode == "time":
        S1 = [[0, 0, 1, -2, -6, 3, 0, 0, 0], [1, 0, 0, 0, 1, 0, 0, 2, 0], [0, 0, 0, 0, 0, 0, 0, 0, 1]]
        for p in (2, 3, 5, 7, 11, 13):
            t = time.time()
            d, _ = tower(S1, p)
            print(p, d, f"{time.time() - t:.3f}s", classify(np.array(S1), p))
    elif mode == "brute":
        q_ = int(sys.argv[2])
        t1 = brute(q_, deadline=3000, control=False)
        t2, binf = census(q_)
        fin = lambda t: sorted((k[1], v) for k, v in t.items() if k[0] == "fin")
        ok = fin(t1) == fin(t2) and sum(v for k, v in t1.items() if k[0] == "inf" and k[1] == "B") == binf
        print(f"\nF_{q_}: brute force and reduced enumeration agree (finite series with multiplicities, number of B-infinite members): {ok}")
    elif mode == "census":
        for q_ in sys.argv[2:]:
            census(int(q_), deadline=int(__import__('os').environ.get('Z2_DEADLINE', 2400)))
    elif mode == "check2":
        t1 = brute(2)
        t2, binf = census(2, control=True)
        fin = lambda t: sorted((k[1], v) for k, v in t.items() if k[0] == "fin")
        assert fin(t1) == fin(t2), "brute force and reduced census disagree over F_2"
        assert sum(v for k, v in t1.items() if k[0] == "inf" and k[1] == "B") == binf
        print("\nF_2: brute force and reduced enumeration agree (finite series with multiplicities, number of B-infinite members)")
    elif mode == "wp1":
        wp1()
    elif mode == "wp2":
        wp2(int(sys.argv[2]) if len(sys.argv) > 2 else 101)
        wp2_exact()
    elif mode == "sub":
        subfamily()
    elif mode == "lines":
        lines(int(sys.argv[2]))
    elif mode == "find":
        find(int(sys.argv[2]), {tuple(int(x) for x in a.split(",")) for a in sys.argv[3:]})
    elif mode == "wp4":
        wp4()
    else:
        wp1()
        wp2()
        wp2_exact()
        subfamily()
        wp4()
        t1 = brute(2)
        t2, binf = census(2, control=True)
        fin = lambda t: sorted((k[1], v) for k, v in t.items() if k[0] == "fin")
        assert fin(t1) == fin(t2) and sum(v for k, v in t1.items() if k[0] == "inf" and k[1] == "B") == binf
        print("\nF_2: brute force and reduced enumeration agree (finite series with multiplicities, number of B-infinite members)")
        census(3, control=1)
        census(5, control=10)                  # every 10th finite representative of each chunk
        print("\nDEFAULT RUN COMPLETE")

"""Check of Proposition 5 (e1_followups.md): a qubit pair that is FF on 3x3 but not on 4x4 must have
a direction whose kernel is a path a -> b -> c of three distinct rays.

Tested here in the contrapositive form used in the proof: if K_y is of finite type and its graph has
a cycle (one loop, two loops, or a 2-cycle), then FF(3x3) implies FF(4x4), for every K_x.  K_y and
K_x are built from the same random Gaussian-integer rays (not the rays of the e1_check pool), with
K_x running over all types: everything, Mobius (identity, swap, diagonal, random), cross, half, finite.
Also: every path kernel span{a(x)b, b(x)c} with distinct random rays has chain kernel dimensions
2, 1, 0 at 2, 3, 4 sites.   Kernel dimensions are exact (mod-p linear algebra of e1_check).

Run:  python late_failure_check.py
"""
from multiprocessing import Pool

import numpy as np

from e1_check import chain_kernel, kernel_dim, null_mod, to_mod


def rays(rng, n):
    while True:
        r = rng.integers(-4, 5, size=(n, 2)) + 1j * rng.integers(-4, 5, size=(n, 2))
        if all(abs(r[i, 0] * r[j, 1] - r[i, 1] * r[j, 0]) > 0 for i in range(n) for j in range(i)):
            return r


def span(pairs):
    return np.array([np.kron(a, b) for a, b in pairs]).T


def x_kernels(rng):
    """K_x of every type, built from the rays a, b (those of K_y) and two more."""
    a, b, c, d = rays(rng, 4)
    B = np.array([a, b]).T                                   # columns a, b
    Bi = np.linalg.inv(B)
    mob = lambda T: span([(s, T @ s) for s in (a, b, a + b, a + 1j * b)])
    out = {"all": np.eye(4, dtype=complex), "mob id": mob(np.eye(2)),
           "mob swap a,b": mob(B @ np.array([[0, 1], [1, 0]]) @ Bi * np.linalg.det(B)),
           "mob fix a,b": mob(B @ np.diag([1, 2]) @ Bi * np.linalg.det(B)),
           "mob random": mob(np.array([c, d]).T)}
    e = np.eye(2, dtype=complex)
    for nm, (p, q) in {"cross[a,a]": (a, a), "cross[a,b]": (a, b), "cross[b,a]": (b, a), "cross[a,c]": (a, c), "cross[c,d]": (c, d)}.items():
        out[nm] = span([(p, e[0]), (p, e[1]), (e[0], q), (e[1], q)])
    for nm, p in {"half[a]": a, "half[c]": c}.items():
        out[nm] = span([(p, e[0]), (p, e[1])])
    for nm, pr in {"fin a>a": [(a, a)], "fin a>b": [(a, b)], "fin a>a,b>b": [(a, a), (b, b)], "fin a>b,b>a": [(a, b), (b, a)],
                   "fin a>a,b>c": [(a, a), (b, c)], "fin a>b,b>c": [(a, b), (b, c)], "fin b>b,c>a": [(b, b), (c, a)]}.items():
        out[nm] = span(pr)
    ky = {"one loop": span([(a, a)]), "loop + stray edge": span([(a, a), (b, c)]),
          "two loops": span([(a, a), (b, b)]), "2-cycle": span([(a, b), (b, a)])}
    return [((nx, Kx), s, Ky) for s, Ky in ky.items() for nx, Kx in out.items()]


def job(args):
    (nx, Kx), shape, Ky = args
    d3 = kernel_dim(Kx, Ky, 3, 3)
    d4 = kernel_dim(Kx, Ky, 4, 4) if d3 else 0
    return nx, shape, d3, d4


if __name__ == "__main__":
    rng = np.random.default_rng(5)
    jobs = [j for _ in range(6) for j in x_kernels(rng)]
    with Pool() as pool:
        res = pool.map(job, jobs, chunksize=8)
    bad = [r for r in res if r[2] > 0 and r[3] == 0]
    ff3 = sum(r[2] > 0 for r in res)
    print(f"cyclic finite-type K_y x K_x of all types: {len(res)} pairs, FF on 3x3: {ff3}, of these not FF on 4x4: {len(bad)}")
    for trial in range(50):
        a, b, c = rays(rng, 3)
        W = null_mod(to_mod(span([(a, b), (b, c)])).T).T
        assert [chain_kernel(W, 2, n).shape[1] for n in (2, 3, 4)] == [2, 1, 0]
    print("50 random path kernels span{a(x)b, b(x)c}: chain kernel dimensions 2, 1, 0 at 2, 3, 4 sites")
    assert not bad
    print("ALL CHECKS PASSED")

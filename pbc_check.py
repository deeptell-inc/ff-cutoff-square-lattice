"""Periodic boundary conditions, d = 2: FF on the 3 x 3 torus <=> a uniform product ground state.

For every pair (Kx, Ky) of the E1 pool this computes the exact kernel dimension of the 3 x 3
torus Hamiltonian (mod-p linear algebra; an independent dense float diagonalisation must agree)
and compares "kernel != 0" with "there is a ray z with z (x) z in Kx and in Ky".

Run:  python pbc_check.py
"""
import itertools
from multiprocessing import Pool

import numpy as np

from e1_check import P, classify, eq, h_of, null_mod, rel, relations, to_mod


def torus_bonds(L):
    """(site, site, direction) with site = i + L*j; ordered left->right and bottom->top, wrapping."""
    out = []
    for j in range(L):
        for i in range(L):
            out.append((i + L * j, (i + 1) % L + L * j, 0))
            out.append((i + L * j, i + L * ((j + 1) % L), 1))
    return out


def kernel_dim_bonds(n, bonds, Ws):
    """Exact (mod p) dimension of the common kernel; Ws[dir] = annihilator rows (r x 4) of K."""
    N = np.eye(2**n, dtype=np.int64)
    for s, t, a in bonds:
        if Ws[a].shape[0] == 0:
            continue
        T = np.moveaxis(N.reshape((2,) * n + (N.shape[1],)), (s, t), (0, 1)).reshape(4, -1, N.shape[1])
        M = (np.einsum("rq,qac->rac", Ws[a], T) % P).reshape(-1, N.shape[1])
        N = N @ null_mod(M) % P
        if N.shape[1] == 0:
            return 0
    return N.shape[1]


def ed_dim_bonds(n, bonds, hs, tol=1e-8):
    eye = np.eye(2**n, dtype=complex).reshape((2,) * n + (2**n,))
    H = np.zeros((2**n, 2**n), dtype=complex)
    for s, t, a in bonds:
        out = np.tensordot(hs[a].reshape(2, 2, 2, 2), eye, axes=([2, 3], [s, t]))
        H += np.moveaxis(out, (0, 1), (s, t)).reshape(2**n, 2**n)
    return int(np.sum(np.linalg.eigvalsh(H) < tol))


def uniform_ray(Kx, Ky, tx, ty):
    """A ray z with z (x) z in Kx and Ky, searched among the special rays of the two types."""
    cands = [np.array([1, 0], dtype=complex)]
    for t in (tx, ty):
        if t[0] == "mob":
            cands += list(np.linalg.eig(t[1])[1].T)
        elif t[0] == "cross":
            cands += [t[1], t[2]]
        elif t[0] == "fin":
            cands += [a for a, _ in t[1]]
        elif t[0] == "half":
            cands.append(t[2])
    for z in cands:
        if rel(tx, z, z) and rel(ty, z, z):
            zz = np.kron(z, z) / np.linalg.norm(z) ** 2
            assert np.linalg.norm(h_of(Kx) @ zz) < 1e-6 and np.linalg.norm(h_of(Ky) @ zz) < 1e-6
            return z
    return None


def check(args):
    (nx, Kx), (ny, Ky), seed = args
    rng = np.random.default_rng(seed)
    mix = lambda K: K @ (rng.normal(size=(K.shape[1],) * 2) + 1j * rng.normal(size=(K.shape[1],) * 2))
    tx, ty = classify(mix(Kx)), classify(mix(Ky))
    bonds = torus_bonds(3)
    Ws = [null_mod(to_mod(K).T).T for K in (Kx, Ky)]
    d = kernel_dim_bonds(9, bonds, Ws)
    uni = uniform_ray(Kx, Ky, tx, ty) is not None
    errs = []
    if d != ed_dim_bonds(9, bonds, [h_of(Kx), h_of(Ky)]):
        errs.append("mod-p vs float kernel dimension differ")
    if (d > 0) != uni:
        errs.append("FF(3x3 torus) != uniform product state")
    return nx, ny, tx[0], ty[0], d, uni, errs


def main():
    rels = relations()
    jobs = [(a, b, s) for s, (a, b) in enumerate(itertools.product(rels, repeat=2))]
    with Pool() as pool:
        results = pool.map(check, jobs, chunksize=16)
    bad = [r for r in results if r[6]]
    for r in bad[:20]:
        print("MISMATCH", r[0], r[1], r[6])
    sectors = {}
    for nx, ny, kx, ky, d, uni, _ in results:
        s = sectors.setdefault(tuple(sorted((kx, ky))), [0, 0])
        s[0] += 1
        s[1] += d > 0
    print(f"instances = {len(results)}, mismatches = {len(bad)}")
    print(f"{'sector':22s} {'n':>5s} {'FF on 3x3 torus':>16s}")
    for k, (n, c) in sorted(sectors.items()):
        print(f"{'/'.join(k):22s} {n:5d} {c:16d}")

    # even sizes can be FF without a uniform state: checkerboard of e0 / e1 for cross[e0,e0] x cross[e1,e1]
    d = dict(rels)
    Kx, Ky = d["cross[e0,e0]"], d["cross[e1,e1]"]
    e = np.eye(2, dtype=complex)
    for L in (2, 4, 6):
        g = lambda i, j: e[(i + j) % 2]
        res = max(max(np.linalg.norm(h_of(Kx) @ np.kron(g(i, j), g(i + 1, j))),
                      np.linalg.norm(h_of(Ky) @ np.kron(g(i, j), g(i, j + 1)))) for i in range(L) for j in range(L))  # g is 2-periodic, so i+1, j+1 wrap correctly
        assert res < 1e-12
    t3 = kernel_dim_bonds(9, torus_bonds(3), [null_mod(to_mod(K).T).T for K in (Kx, Ky)])
    print("checkerboard instance: zero-energy product state on the 2-, 4- and 6-torus; kernel dim on the 3-torus =", t3)
    assert not bad and t3 == 0
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()

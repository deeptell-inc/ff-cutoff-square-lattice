"""Hensel lift of the certified parameters theta* of the lattice examples and a search for minimal polynomials.

    python3 theta_star.py [width]        width = 16 (default) or 14

Fixed before running: precision K = 1500 digits base p, verification at K + 200, degree cap DMAX = 40.
A polynomial is reported only if it vanishes at the lift to precision K + 200; a miss proves nothing.
"""
import sys, time
from fpylll import IntegerMatrix, LLL
import qutrit_2d_round3 as r3
import qutrit_long_paths as qlp

K, KV, DMAX = 1500, 1700, 40


def inv_mod_matrix(J, p):
    n = len(J)
    A = [[x % p for x in row] + [int(i == j) for j in range(n)] for i, row in enumerate(J)]
    for c in range(n):
        r = next(i for i in range(c, n) if A[i][c])
        A[c], A[r] = A[r], A[c]
        iv = pow(A[c][c], -1, p)
        A[c] = [x * iv % p for x in A[c]]
        for i in range(n):
            if i != c and A[i][c]:
                f = A[i][c]
                A[i] = [(x - f * y) % p for x, y in zip(A[i], A[c])]
    return [row[n:] for row in A]


def lift(ex, k):
    """theta mod p^k with F(theta) = 0 mod p^k, by linear Hensel steps with the Jacobian inverse mod p."""
    p, th = ex["p"], list(ex["theta0"])
    n = len(th)
    F0 = r3.system(ex, th, p * p)[0]
    J = [[((a - b) % (p * p)) // p for a, b in zip(r3.system(ex, [t + p * (j == i) for j, t in enumerate(th)], p * p)[0], F0)]
         for i in range(n)]                      # J[i][e] = dF_e/dtheta_i
    Jt = [[J[i][e] for i in range(n)] for e in range(n)]
    Ji = inv_mod_matrix(Jt, p)
    q = p
    for _ in range(1, k):
        F = r3.system(ex, th, q * p)[0]
        assert all(f % q == 0 for f in F)
        c = [(f // q) % p for f in F]
        d = [-sum(Ji[i][e] * c[e] for e in range(n)) % p for i in range(n)]
        th = [t + q * x for t, x in zip(th, d)]
        q *= p
    assert not any(f % q for f in r3.system(ex, th, q)[0])
    return th


def minpoly(a, N, aV, NV, dmax, seconds):
    """Integer polynomial of degree <= dmax with root a mod N, confirmed at the higher precision; None if not found."""
    t0 = time.time()
    for d in range(1, dmax + 1):
        if time.time() - t0 > seconds:
            return None
        M = IntegerMatrix(d + 1, d + 1)
        M[0, 0] = N
        pw = 1
        for i in range(1, d + 1):
            pw = pw * a % N
            M[i, 0] = pw
            M[i, i] = 1
        LLL.reduction(M)
        row = [M[0, j] for j in range(d + 1)]      # row = (c0', c1, ..., cd) with c0' = sum c_i a^i mod N lattice combination
        c = [-row[0]] + row[1:]                    # sum_{i>=1} c_i a^i - c0' = 0 mod N
        if sum(ci * pow(aV, i, NV) for i, ci in enumerate(c)) % NV == 0 and any(c[1:]):
            return c
    return None


if __name__ == "__main__":
    ex = r3.EX14 if sys.argv[1:] == ["14"] else r3.EX16
    p = ex["p"]
    t = time.time()
    thV = lift(ex, KV)
    N, NV = p ** K, p ** KV
    print(f"width {ex['width']}: lifted to p^{KV} in {time.time() - t:.0f} s")
    print("theta* mod p^6 =", [x % p ** 6 for x in thV])
    for i, x in enumerate(thV):
        c = minpoly(x % N, N, x, NV, DMAX, 600)
        print(f"theta_{i + 1}:", "not determined (degree cap %d)" % DMAX if c is None else f"degree {len(c) - 1}, coefficients (constant first) {c}")

"""Round 3.  (1) A certified qutrit pair with both chains FF at every length and lattice lifetime T = 16.
(2) Checks that go with the proved width bound of qutrit_2d_round3.md (Theorem 1: two-row product strips of
the mechanism K_y^perp = {z (x) z}, K_x^perp = {W2, W3} have width <= 18): hypotheses (H1), (H2) for the certified
pairs, and the list of all on/off patterns of width 15..18 that the theorem allows.

Mechanism and certificate are those of qutrit_2d_round2.py (T = 14), with one more equation:
  orbit from b0 = (1, s, 0) with steps PATTERN (f: successor = (x^T W2) x (x^T W3); C: successor on the line
  l = {z = 0}, equation; Z: successor on l from a ray on l, equation); eight equations in eight unknowns
  theta = (seven entries of W2, W3; s);  Hensel root theta* over Z_17.
  Orbit positions -2..17 are on l exactly at 0, 2, 3, 5, 8, 10, 11, 13, 16.  Rows A = positions -2..13 and
  B = positions 2..17 have an on ray in every column, so A, B, A, B, ... is a product zero-energy state of
  width 16 at any height.  The 2-row strip with 17 columns has kernel 0 modulo 17.

Run:  python qutrit_2d_round3.py                       certificate + hypotheses + pattern list (1 to 4 minutes)
      python qutrit_2d_round3.py find p s0 s1 seconds  core-and-filter search used to find EX16 (needs cc; 6 workers);
                                                       "find 17 10 11 60" reproduces the core root of EX16
"""
import sys

import numpy as np

import e1_check
import qutrit_long_paths as qlp
from qutrit_2d_round2 import check_rows, cross, pred, proportional, strip2_dims, strip2_dims_direct

BASE6 = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0), (1, 0, 1), (1, 1, 0)]      # (form, row, column)
CORE = "fCZfCffCfCZfC"                                                         # the 8-on pattern of T = 14
# Wfix: fixed entries; the positions in `free` are the unknowns theta_1.., theta0 = their values mod p, then s.
EX16 = dict(p=17, pattern=CORE + "ffC", free=BASE6 + [(1, 2, 0)],
            Wfix=[[[15, 1, 5], [7, 13, 14], [9, 3, 0]], [[5, 14, 3], [16, 12, 7], [14, 1, 0]]],
            theta0=[15, 1, 7, 5, 14, 16, 14, 12], pre=2, post=1, shift=4, width=16)
EX14 = dict(p=11, pattern=CORE, free=BASE6,
            Wfix=[[[0, 2, 2], [0, 2, 9], [9, 6, 0]], [[9, 8, 5], [7, 5, 3], [2, 7, 0]]],
            theta0=[0, 2, 0, 9, 8, 7, 8], pre=2, post=2, shift=4, width=14)


# ------------------------------------------------------------------ orbit system
def system(ex, theta, q, pattern=None):
    """(F, rays at positions 0..len(pattern), W) modulo q; rays None if one vanishes mod p."""
    p, pattern = ex["p"], pattern or ex["pattern"]
    W = [[list(r) for r in M] for M in ex["Wfix"]]
    for (f, i, j), t in zip(ex["free"], theta):
        W[f][i][j] = t
    x, F = [1, theta[-1], 0], []
    path = [x]
    for step in pattern:
        r0, r1 = ([sum(x[i] * M[i][k] for i in range(3)) % q for k in range(3)] for M in W)   # x^T W2, x^T W3
        if step == "C":
            F.append((r0[0] * r1[1] - r0[1] * r1[0]) % q)
            y = r0 if (r0[0] % p or r0[1] % p) else r1
            x = [-y[1] % q, y[0], 0]
        else:
            x = cross(r0, r1, q)
            if step == "Z":
                F.append(x[2])
                x = [x[0], x[1], 0]
        if not any(c % p for c in x):
            return F, None, W
        path.append(x)
    return F, path, W


def jacobian_det(ex, theta):
    p = ex["p"]
    q = p * p
    F0 = system(ex, theta, q)[0]
    J = [[((a - b) % q) // p for a, b in zip(system(ex, [t + p * (j == i) for j, t in enumerate(theta)], q)[0], F0)]
         for i in range(len(theta))]
    return qlp._det_mod(J, p)


def extended(ex):
    """Rays at positions -pre .. len(pattern)+post mod p and which are on l BY CONSTRUCTION."""
    p = ex["p"]
    F, path, W = system(ex, ex["theta0"], p, ex["pattern"] + "f" * ex["post"])
    front = [path[0]]
    for _ in range(ex["pre"]):
        front.append(pred(W, front[-1], p))
    on = [False] * ex["pre"] + [True] + [c in "CZ" for c in ex["pattern"]] + [False] * ex["post"]
    return front[:0:-1] + path, on, W


# ------------------------------------------------------------------ hypotheses of Theorem 1
def hypotheses(W, p):
    """(H1) Q restricted to l is not identically zero; (H2) P, Q nonzero and coprime -- all modulo p.
    A common component of the lifted conics would reduce to a common factor mod p (Gauss lemma), so the
    checks mod p imply (H1), (H2) for the Hensel root."""
    import sympy as sp
    x, y, z = sp.symbols("x y z")
    b = sp.Matrix([x, y, z])
    W2, W3 = sp.Matrix(W[0]), sp.Matrix(W[1])
    H = sp.Matrix([[(W2 * b)[0], (W2 * b)[1]], [(W3 * b)[0], (W3 * b)[1]]])
    J = sp.Matrix([[(b.T * W2)[0], (b.T * W2)[1]], [(b.T * W3)[0], (b.T * W3)[1]]])
    P, Q = sp.Poly(H.det(), x, y, z, modulus=p), sp.Poly(J.det(), x, y, z, modulus=p)
    Ql = sp.Poly(J.det().subs(z, 0), x, y, modulus=p)
    assert not Ql.is_zero and not P.is_zero and not Q.is_zero
    g = sp.gcd(P, Q)
    assert g.total_degree() == 0, "P and Q share a component mod p"
    return P.as_expr(), Q.as_expr()


# ------------------------------------------------------------------ patterns allowed by Theorem 1
def patterns(L):
    """All (shift s, on-set) with: rows = positions 0..L-1 and s..s+L-1 of one injective orbit, an on ray in
    every column, at most 2 on->on bonds and at most 4 'on, off, on' triples among the positions used
    (each such bond / triple inside one row), and every on position needed for the cover.  Canonical form:
    the on positions inside 0..L+s-1."""
    found = []
    for s in range(1, L):
        n = L + s

        def rec(pos, on, e1, e2):
            if pos == n:
                found.append((s, tuple(sorted(on))))
                return
            for v in (1, 0):
                if v:
                    a1 = e1 + ((pos - 1) in on)
                    a2 = e2 + ((pos - 2) in on and (pos - 1) not in on and (pos <= L - 1 or pos - 2 >= s))
                    if a1 > 2 or a2 > 4:
                        continue
                    on.add(pos)
                    rec(pos + 1, on, a1, a2)
                    on.discard(pos)
                else:
                    c = pos - s                                # column c has rays at positions c and c + s = pos
                    if 0 <= c < L and c not in on:
                        continue                               # column c would have no on ray
                    rec(pos + 1, on, e1, e2)
        rec(0, set(), 0, 0)
    # keep only minimal on-sets (removing any on position breaks the cover)
    out = set()
    for s, on in found:
        ons = set(on)
        if all(any((c == u and (c + s) not in ons) or (c + s == u and c not in ons) for c in range(L)) for u in on):
            out.add((s, on))
    return sorted(out)


def gaps(on):
    return tuple(b - a for a, b in zip(on, on[1:]))


# ------------------------------------------------------------------ certificate
def certify(ex, name):
    p, pattern, theta0 = ex["p"], ex["pattern"], ex["theta0"]
    F, path, W = system(ex, theta0, p)
    assert path is not None and not any(F) and len(F) == len(theta0)
    jd = jacobian_det(ex, theta0)
    assert jd != 0
    rays, on, W = extended(ex)
    assert all((r[2] % p == 0) == o for r, o in zip(rays, on))
    assert not any(proportional(rays[i], rays[j], p) for i in range(len(rays)) for j in range(i))
    assert W[0][2][2] == W[1][2][2] == 0 and all((i, j) != (2, 2) for _, i, j in ex["free"])
    check_rows(rays, on, W, p, ex["shift"], ex["width"])
    n = ex["width"] + 1
    dims = strip2_dims(W, p, n)
    assert dims == strip2_dims(W, p, n, mirror=True) == strip2_dims_direct(W, p, n)
    assert dims[-1] == 0 and len(dims) == n
    hypotheses(W, p)
    marks = [[f"t{ex['free'].index((f, i, j)) + 1}" if (f, i, j) in ex["free"] else str(W[f][i][j]) for j in range(3)]
             for f in range(2) for i in range(3)]
    fmt = lambda rows: "[" + ", ".join("[" + ", ".join(r) + "]" for r in rows) + "]"
    k, pre, last = len(theta0), ex["pre"], len(pattern) + ex["post"]
    onpos = [i - pre for i, o in enumerate(on) if o]
    A, B = (-pre, -pre + ex["width"] - 1), (-pre + ex["shift"], -pre + ex["shift"] + ex["width"] - 1)
    print(f"""## {name}
Prime p = {p}. Forms are 3x3 matrices M with value a^T M b on a (x) b; coordinates (x, y, z) = (0, 1, 2);
l = the line z = 0.
    K_y^perp = span{{ z (x) z }}                     (vertical neighbours must not both have z != 0)
    K_x^perp = span{{ W2, W3 }},   W2 = {fmt(marks[:3])},   W3 = {fmt(marks[3:])}
with unknowns theta = (t1, ..., t{k - 1}, s). (dim K_x = 7, dim K_y = 8.)
Orbit. A ray x at which x^T W2, x^T W3 are independent has the unique horizontal successor
x' = (x^T W2) x (x^T W3) (cross product). Start at position 0 with b_0 = (1, s, 0) and apply the steps
"{' '.join(pattern)}" to get positions 1..{len(pattern)}:
  f : next ray = cross product, no equation;
  C : equation r2[0]*r3[1] - r2[1]*r3[0] = 0 where r2 = x^T W2, r3 = x^T W3; next ray (-r2[1], r2[0], 0)
      (use r3 instead of r2 if r2[0] = r2[1] = 0 mod p);
  Z : next ray = cross product, equation: its z-coordinate = 0; the next ray is taken with z-coordinate exactly 0.
{len(F)} equations F(theta) = 0 in {k} unknowns. Positions after {len(pattern)} up to {last}: plain successors (cross products).
Positions -1 down to {-pre}: predecessors, where the predecessor of b is (W2 b) x (W3 b).
Root mod {p}: theta_0 = ({', '.join(map(str, theta0))}).
Claims:
1. [exact] F(theta_0) = 0 mod {p} and the Jacobian is nonsingular mod {p} (determinant {jd}). Hence (Hensel) a root
   theta* in Z_{p}^{k}, algebraic: the example lives over a number field.
2. [exact] z (x) z lies in K_x (the zz-entries of W2, W3 are 0) and x (x) x lies in K_y: both chains have a uniform
   product zero-energy state at every length.
3. [exact] The {len(rays)} rays at positions {-pre}..{last} are nonzero and pairwise non-proportional mod {p}; exactly those at
   positions {', '.join(map(str, onpos))} lie on l (identically, for theta*). Rays mod {p}, in order:
   {rays}
   Row A = positions {A[0]}..{A[1]}, row B = positions {B[0]}..{B[1]} ({ex['width']} rays each). In every column the two rays are not
   both off l. Hence rows A, B, A, B, ... give a product zero-energy state on {ex['width']} columns and any number of rows:
   {ex['width']} x {ex['width']} is FF.
4. [exact: kernel 0 mod {p}, W2 and W3 independent mod {p}] The lattice with {n} columns and 2 rows has zero kernel.
   Kernel dimensions of the 2-row strip with 1..{n} columns: {dims}
   (three code paths agree: column super-sites, the mirrored strip, and the direct 36 x 64 two-column constraints
   with z2_family.tower). Therefore {n} x {n} is not FF, and the obstruction is visible on the 2-row strip.
5. Conclusion: both chains FF at every length, FF at {ex['width']} x {ex['width']}, not FF at {n} x {n}:  T = {ex['width']}.
   Lx x Ly (Lx columns) is FF iff Lx <= {ex['width']} or Ly = 1.
6. [exact] Hypotheses (H1), (H2) of Theorem 1 (qutrit_2d_round3.md) hold for this pair: Q|l != 0 and gcd(P, Q) = 1 mod {p}.
""", flush=True)
    return dims


# ------------------------------------------------------------------ search (finding only; throwaway quality)
SCAN_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {   /* scan p pattern m t0 [f i j]*(m-1) [18 entries]: theta in F_p^m, theta[0] = t0 */
    int p = atoi(argv[1]); const char *pat = argv[2]; int m = atoi(argv[3]); int t0 = atoi(argv[4]);
    int fr[9][3], W[2][3][3], th[10], a = 5, n = strlen(pat);
    for (int k = 0; k < m - 1; k++) for (int c = 0; c < 3; c++) fr[k][c] = atoi(argv[a++]);
    for (int f = 0; f < 2; f++) for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) W[f][i][j] = atoi(argv[a++]);
    memset(th, 0, sizeof th); th[0] = t0;
    for (;;) {
        for (int k = 0; k < m - 1; k++) W[fr[k][0]][fr[k][1]][fr[k][2]] = th[k];
        int x[3] = {1, th[m - 1], 0}, ok = 1;
        for (int s = 0; s < n && ok; s++) {
            int r0[3], r1[3];
            for (int k = 0; k < 3; k++) {
                r0[k] = (x[0] * W[0][0][k] + x[1] * W[0][1][k] + x[2] * W[0][2][k]) % p;
                r1[k] = (x[0] * W[1][0][k] + x[1] * W[1][1][k] + x[2] * W[1][2][k]) % p;
            }
            int cz = ((r0[0] * r1[1] - r0[1] * r1[0]) % p + p) % p;
            if (pat[s] == 'C') {
                if (cz) { ok = 0; break; }
                if (r0[0] || r0[1]) { x[0] = (p - r0[1]) % p; x[1] = r0[0]; }
                else if (r1[0] || r1[1]) { x[0] = (p - r1[1]) % p; x[1] = r1[0]; }
                else { ok = 0; break; }
                x[2] = 0;
            } else {
                int c0 = ((r0[1] * r1[2] - r0[2] * r1[1]) % p + p) % p, c1 = ((r0[2] * r1[0] - r0[0] * r1[2]) % p + p) % p;
                if (pat[s] == 'Z') { if (cz || (!c0 && !c1)) { ok = 0; break; } x[0] = c0; x[1] = c1; x[2] = 0; }
                else { if (!cz) { ok = 0; break; } x[0] = c0; x[1] = c1; x[2] = cz; }
            }
        }
        if (ok) { for (int k = 0; k < m; k++) printf("%d ", th[k]); printf("\n"); }
        int k = m - 1;
        while (k >= 1 && ++th[k] == p) th[k--] = 0;
        if (k < 1) break;
    }
    return 0;
}
"""


def find(p, s0, s1, seconds):
    """Non-degenerate roots of the 8-on core (unknowns BASE6 + s) for random fixed entries (seed = system number),
    then the return gap of the orbit after position 13 and before position 0; gap 3 after = width-16 candidate,
    gap 3 at both ends = width-18 candidate."""
    import os, subprocess, tempfile, time
    from multiprocessing.pool import ThreadPool
    tmp = tempfile.mkdtemp()
    open(os.path.join(tmp, "scan.c"), "w").write(SCAN_C)
    subprocess.run(["cc", "-O2", "-o", os.path.join(tmp, "scan"), os.path.join(tmp, "scan.c")], check=True)
    t0, nsys, nroot = time.time(), 0, 0
    for seed in range(s0, s1):
        if time.time() - t0 > seconds:
            break
        rng = np.random.default_rng(seed)
        Wfix = [[[int(v) for v in rng.integers(1, p, size=3)] for _ in range(3)] for _ in range(2)]
        Wfix[0][2][2] = Wfix[1][2][2] = 0
        ex = dict(p=p, pattern=CORE, free=BASE6, Wfix=Wfix)
        args = [os.path.join(tmp, "scan"), str(p), CORE, "7"]
        tail = [str(c) for f in BASE6 for c in f] + [str(v) for M in Wfix for r in M for v in r]
        with ThreadPool(6) as tp:
            outs = tp.map(lambda t: subprocess.run(args + [str(t)] + tail, capture_output=True, text=True).stdout, range(p))
        nsys += 1
        for line in "".join(outs).splitlines():
            th = [int(v) for v in line.split()]
            F, path, W = system(ex, th, p)
            if path is None or any(F) or any(proportional(path[i], path[j], p) for i in range(len(path)) for j in range(i)):
                continue
            nroot += 1
            x, b, after, before = path[-1], path[0], None, None
            for g in range(1, 5):
                x = cross(*([sum(x[i] * M[i][k] for i in range(3)) % p for k in range(3)] for M in W), p)
                b = pred(W, b, p)
                after = after or (g if any(x) and x[2] == 0 else None)
                before = before or (g if any(b) and b[2] == 0 else None)
            print("ROOT", (p, seed, Wfix, th), "gap after", after, "gap before", before, flush=True)
    print(f"p = {p}: systems {nsys}, non-degenerate core roots {nroot}, {time.time() - t0:.0f}s")


LOG = """
=== log (every item here is EVIDENCE unless marked [proved]; kernel dimensions are modulo the stated prime) ===
0. [proved, qutrit_2d_round3.md] Theorem 1: under (H1), (H2), a two-row product zero-energy strip whose rows have
   pairwise distinct rays has width <= 18 (<= 12 if the rows share no ray).  Proposition 4: a square in each
   direction (z (x) z vertical and w (x) w horizontal, plus one more form anywhere) always gives T = infinity.
   The theorem bounds product witnesses, not T itself.
1. CORRECTION of round 2, log item E.  "The width-16 pattern only has period-8 roots" is withdrawn: it described
   the scans at p = 11 and p = 13 only.  What was observed (no cause is claimed):
     - no admissible width-16 root at p = 11 or p = 13 (round 2);
     - a non-degenerate width-16 root exists at p = 17 (EX16);
     - at EX16 the 8 x 8 Jacobian is singular when the seventh unknown is W2[1][1] (the choice used in round 2)
       or W3[1][1], and nonsingular for the other 8 choices of the seventh entry;
     - 8-on core pattern, unknowns = 6 entries + s (random fixed entries, "find"):
       p = 11: 1583 systems, 224 non-degenerate roots; return gap after position 13 within 6 steps: 6 (82 roots),
               none (111), orbit hits a base point (31); never 3.  Same picture before position 0 (6: 76 roots).
       p = 13: 4 systems with 7 unknowns (round 2) and 6 systems with 8 unknowns (this round, each = 13 slices):
               no non-degenerate root at all.
       p = 17: 19 systems (seeds 0..18), 10 non-degenerate roots, ONE with gap 3 after position 13 = EX16 (seed 10).
       p = 19: 11 systems (seeds 0..10), 3 non-degenerate roots, none with gap 3.
2. Lattice lifetime of the 13 non-degenerate roots of the first scans (10 at p = 17, seeds 0..18; 3 at p = 19, seeds
   0..10): two-row strip computed for each.  12 roots: product cover width 14 (shift 4), strip dims 8, 32, 72, 96, 72, 48, 24, 14, 12, 10, 8, 6, 4, 2, 0,
   kernel 0 at 15 columns: T = 14.  1 root (EX16): cover width 16, kernel 0 at 17 columns: T = 16.  In every case
   the obstruction is visible on the 2-row strip.  (Only EX16 has the full certificate above; the other twelve
   are single-run numbers: Jacobian nonzero, strip by one code path.)
   Of the 13 further gap-3 roots of item 5, 7 were strip-tested in a 125 s box (3 with the gap after, 4 with the
   gap before): each has product cover width 16 and kernel 0 at 17 columns on the 2-row strip, i.e. T = 16; the
   other 6 were not computed.  The 224 core roots at p = 11, the remaining 79 at p = 17 (item 5) and the
   width-15 core roots of item 3 were not strip-tested.
3. Width 15 with the pattern 3,2,1,2,2,1,2,3: its 7-on core (gaps 2,1,2,2,1,2) has many roots (p = 13: 215 in 32
   systems); return gap 3 occurs after the core in 3 and before it in 8 of them (not cross-tabulated).  Not
   pursued: a width-15 witness is obtained by restricting the T = 16 witness; no pair with T = 15 exactly was sought.
4. Other row arrangements.  By Theorem 1 every product witness contains a two-row strip, so three or more
   distinct rows cannot be wider than the best two-row strip; two different orbits give at most 12 [proved].
   The enumeration above (a computation, for an injective orbit; not part of the proof) lists all minimal
   one-orbit patterns of width 15..18 (shifts 4 and 7 only).
5. Width 18 (the only pattern is 3 + core + 3) and more width-16 roots: core-and-filter at p = 17, seeds 100..323
   (224 systems, 6 workers, 2409 s): 92 non-degenerate core roots; return gap after position 13: 3 (6 roots),
   4 (3), 5 (10), 6 (1), none within 6 (72); before position 0: 3 (7 roots), 4 (4), 5 (3), 6 (2), none (76).
   Both kinds of gap-3 root are width-16 patterns (gaps 2,1,2,3,2,1,2,3 and its mirror image): 13 further
   width-16 candidates, none carried through the full certificate (see item 2).  No root has gap 3 at both ends, so no width-18 candidate.
   With these frequencies about 0.5 such roots were expected in 92, so this is NOT evidence against width 18.
   Width 17 has no pattern of its own with 10 on rays other than windows of the 18-pattern (shift 4); the
   shift-7 patterns need 11 on rays and were not searched.  T = 17 and T = 18 are open.
6. Floating-point Newton probe over C for the 18-pattern (evidence only, not a certificate):
   uninformative.  Random fixed real entries, random complex starts: every converged run lands on a degenerate
   solution (coinciding rays): 139 of 139 for the 14-pattern, 59 of 59 for the 16-pattern, 83 of 83 for the
   18-pattern.  Since the 14- and 16-patterns do have non-degenerate solutions (EX14, EX16), the probe cannot
   see them and says nothing about 18.
   "find 17 10 11 60" reproduces the core root of EX16 (seed 10: 4 non-degenerate roots, one with gap 3 after).
7. Part B, rank (1,2): K_x^perp = {W}, K_y^perp = {z (x) z, V} with random integer W, V (entries in [-3, 3]), kernel
   dimensions modulo 4194329 (upper bounds for the true dimensions): 3 instances, all with 32 at 2 x 2 and 406 at
   3 x 3; 4 x 4 was not computed (the super-site recursion needs matrices of about 11,000 x 18,000).  So no zero
   kernel was seen up to 3 x 3 and T is unknown for these pairs.  No product mechanism for a long finite
   lifetime was found for this splitting; it is unresolved.
8. Process: scans of at most 6 workers, time-boxed; exceptions: two 6-worker scans overlapped once for about a
   minute, and one probe (4 x 4 for item 7) had no time box and was stopped by hand.  Counts are single runs.
"""

if __name__ == "__main__":
    if sys.argv[1:2] == ["find"]:
        find(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]))
    else:
        certify(EX16, "G (proposed). A pair with both chains frustration-free at every length and lattice lifetime 16")
        print("=== hypotheses (H1), (H2) of Theorem 1 for the T = 14 pair of round 2 (mod 11) ===")
        P, Q = hypotheses(system(EX14, EX14["theta0"], 11)[2], 11)
        print("    P =", P, "\n    Q =", Q, "\n    Q|l != 0 and gcd(P, Q) = 1 mod 11  [exact]\n")
        print("=== on/off patterns allowed by Theorem 1 (rows = two windows of one orbit, shift s) ===")
        for L in (19, 18, 17, 16, 15):
            pats = patterns(L)
            print(f"width {L}: {len(pats)} minimal patterns" + ("" if pats else "   (none, as Theorem 1 says for L >= 19)"))
            for s, on in pats:
                print(f"    shift {s}, on positions {on}, gaps {gaps(on)}")
        print(LOG)
        print("\nALL CHECKS PASSED")

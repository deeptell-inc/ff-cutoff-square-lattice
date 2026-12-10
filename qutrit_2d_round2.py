"""Round 2: a qutrit pair (K_x, K_y) with both chains frustration-free (FF) at every length and lattice
lifetime T = 14 (FF at 14 x 14, not FF at 15 x 15).  Ranks (9 - dim K) = (2, 1).

Construction.  Forms are 3x3 matrices M with value a^T M b on a (x) b; x, y, z = coordinates 0, 1, 2;
l = the line z = 0 ("on" = ray on l, "off" = ray with z != 0).
  K_y^perp = span{ z (x) z }            vertical neighbours must not both be off l
  K_x^perp = span{ W2, W3 }, both with zz-entry 0   (so z (x) z lies in K_x)
Rank 2: a ray x at which x^T W2 and x^T W3 are independent has exactly one successor x' = (x^T W2) x (x^T W3)
with x (x) x' in K_x (this holds at the rays used here, not at every ray), so product rows are orbits.  The successor of an off ray is on l iff a determinant C(x) vanishes; the successor of an
on ray is on l iff the z-coordinate of the cross product vanishes.  PATTERN prescribes, from an on ray
b0 = (1, s, 0):   f = plain successor,  C = successor on l (equation C = 0),  Z = successor on l from l
(equation).  Seven equations F(theta) = 0 in seven unknowns theta = (six entries of W2, W3; s).
The orbit (positions -2..15, two predecessors and two more successors added) is on l at positions
0, 2, 3, 5, 8, 10, 11, 13.  Rows A = positions -2..11 and B = positions 2..15 never have two off rays in the
same column, so rows A, B, A, B, ... form a product zero-energy state of width 14 at ANY height.
A chain with z (x) z forbidden on every bond cannot use the off -> off step (positions 6 -> 7); the lattice can.

Certificate (same standard as certificates_data.md, parts B and D; default run checks every item):
  1. F(theta0) = 0 mod p and the Jacobian of F at theta0 is nonsingular mod p (from values mod p^2).  Hensel:
     a unique root theta* in Z_p^7 reduces to theta0; it is an isolated root of an integer polynomial
     system, hence algebraic: the example lives over a number field (embedded in Q_p).        [exact]
  2. chains: z (x) z in K_x (zz-entries of W2, W3 are the fixed integer 0);  x (x) x in K_y.      [exact]
  3. FF at 14 x 14: the product state above, for theta*.  Horizontal bonds hold identically (cross products)
     or by the equations F = 0; the on rays have z-coordinate identically 0 by construction, and every
     column of every two adjacent rows contains one of them.  The rays are nonzero mod p.       [exact]
  4. not FF at 15 x 15: the 2-row strip with 15 columns has kernel 0 modulo p for the forms reduced mod p
     (W2, W3 stay independent).  The constraint matrix of theta* has entries in Z_p and reduces to the
     computed one, so full column rank mod p implies kernel 0 for theta*; a 15 x 15 zero-energy vector
     would restrict to nonzero zero-energy vectors of the strip.                                 [exact]
Second example (T = 12): the three forms of the 13-ray chain path of certificates_data.md part D, split as
K_x^perp = {W2, W3}, K_y^perp = {z (x) z}; rows = positions 1..12 and 2..13 of that path.

Run:  python qutrit_2d_round2.py                 verify both examples (well under a minute)
      python qutrit_2d_round2.py find 11 0 48    re-run the search: prime, first seed, last seed + 1 (8 workers)
"""
import itertools
import sys

import numpy as np

import e1_check
import qutrit_long_paths as qlp
from qutrit_2d_probe import brute_dim, lattice_dims

FREE = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0), (1, 0, 1), (1, 1, 0)]     # (form, row, column) of theta_1..6
PATTERN = "fCZfCffCfCZfC"                                                    # positions 1..13
# p, fixed entries of W2 and W3 (the FREE positions are overwritten by theta), theta0 = 6 entries + s
EX14 = (11, [[[9, 1, 2], [3, 2, 9], [9, 6, 0]], [[1, 4, 5], [7, 5, 3], [2, 7, 0]]], [0, 2, 0, 9, 8, 7, 8])
PRE, POST, SHIFT, WIDTH = 2, 2, 4, 14           # rows: extended-orbit indices 0..13 and 4..17
P0 = e1_check.P


# ------------------------------------------------------------------ the orbit system
def cross(a, b, q):
    return [(a[1] * b[2] - a[2] * b[1]) % q, (a[2] * b[0] - a[0] * b[2]) % q, (a[0] * b[1] - a[1] * b[0]) % q]


def system(Wfix, theta, q, p, pattern, stop=False):
    """(F, rays at positions 0..len(pattern), W) modulo q;  (.., None, W) when a ray vanishes mod p
    or (stop=True) at the first equation that fails mod p."""
    W = [[list(r) for r in M] for M in Wfix]
    for (f, i, j), t in zip(FREE, theta):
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
        if (stop and F and F[-1] % p) or not any(c % p for c in x):
            return F, None, W
        path.append(x)
    return F, path, W


def pred(W, b, q):
    """The ray x with x^T W2 b = x^T W3 b = 0."""
    return cross(*([sum(M[i][j] * b[j] for j in range(3)) % q for i in range(3)] for M in W), q)


def jacobian_det(Wfix, theta, p, pattern):
    q = p * p
    F0 = system(Wfix, theta, q, p, pattern)[0]
    J = [[((a - b) % q) // p for a, b in zip(system(Wfix, [t + p * (j == i) for j, t in enumerate(theta)], q, p, pattern)[0], F0)]
         for i in range(len(theta))]
    return qlp._det_mod(J, p)


def proportional(a, b, p):
    return not any((a[i] * b[j] - a[j] * b[i]) % p for i in range(3) for j in range(i + 1, 3))


def extended(Wfix, theta, p, pattern):
    """Rays at positions -PRE .. len(pattern)+POST mod p, and which of them are on l BY CONSTRUCTION."""
    F, path, W = system(Wfix, theta, p, p, pattern + "f" * POST)
    pre = [path[0]]
    for _ in range(PRE):
        pre.append(pred(W, pre[-1], p))
    on = [False] * PRE + [True] + [c in "CZ" for c in pattern] + [False] * POST
    return pre[:0:-1] + path, on, W


# ------------------------------------------------------------------ strip kernel mod p
def strip2_dims(W, p, n, mirror=False):
    """Kernel dimensions mod p of the lattice with 2 rows and 1..n columns (stop at the first 0).
    mirror=True reflects the strip left-right (transposed forms): same dimensions, different matrices."""
    e1_check.P = p
    try:
        Wx = np.array([[(M[j][i] if mirror else M[i][j]) % p for i in range(3) for j in range(3)] for M in W], dtype=np.int64)
        Wy = np.array([[0] * 8 + [1]], dtype=np.int64)
        assert e1_check.null_mod(Wx).shape[1] == 7, "W2, W3 dependent mod p"
        dims = lattice_dims(Wy, Wx, 2, n)
        small = [brute_dim(Wx, Wy, m, 2) for m in (1, 2, 3)]             # full constraint matrix, 3^(2m) columns
        assert dims[:3] == small, "strip recursion disagrees with the full constraint matrix"
        return dims
    finally:
        e1_check.P = P0


def strip2_dims_direct(W, p, n):
    """The same dimensions by separate code: the two-column space from its 36 x 64 constraint matrix
    (column states = pairs (bottom, top) other than (z, z)), then z2_family.tower; explicit kernel vectors
    (e1_check.chain_kernel, no recursion on relations) for 4 and 5 columns."""
    import z2_family
    cols = [(b, t) for b in range(3) for t in range(3) if (b, t) != (2, 2)]
    rows = [[M[c1[top]][c2[top]] if (c1[1 - top], c2[1 - top]) == (r1, r2) else 0 for c1 in cols for c2 in cols]
            for M in W for top in (0, 1) for r1 in range(3) for r2 in range(3)]
    try:
        e1_check.P = p
        rel = e1_check.null_mod(e1_check.null_mod(np.array(rows, dtype=np.int64) % p).T).T
        dims = z2_family.tower(rel, p, nmax=n, dmax=10**6, d=8)[0]
        assert [e1_check.chain_kernel(rel, 8, m).shape[1] for m in (4, 5)] == dims[3:5]
        return dims
    finally:
        e1_check.P = P0


def check_rows(rays, on, W, p, shift, width):
    """Product state with rows rays[0:width] and rays[shift:shift+width], alternating: all bonds."""
    for a, b in zip(rays, rays[1:]):                                     # horizontal bonds (consecutive rays)
        assert all(sum(a[i] * M[i][j] * b[j] for i in range(3) for j in range(3)) % p == 0 for M in W)
    grid = [[c + shift * (j % 2) for j in range(width)] for c in range(width)]   # grid[column][row] = ray index
    assert all(on[grid[c][j]] or on[grid[c][j + 1]] for c in range(width) for j in range(width - 1))
    assert all(any(x % p for x in r) for r in rays)


def certify14():
    p, Wfix, theta0 = EX14
    F, path, W = system(Wfix, theta0, p, p, PATTERN)
    assert path is not None and not any(F) and len(F) == len(theta0) == 7
    jd = jacobian_det(Wfix, theta0, p, PATTERN)
    assert jd != 0
    rays, on, W = extended(Wfix, theta0, p, PATTERN)
    assert all((r[2] % p == 0) == o for r, o in zip(rays, on))          # mod p the on-pattern is exactly the designed one
    assert not any(proportional(rays[i], rays[j], p) for i in range(len(rays)) for j in range(i))
    assert W[0][2][2] == W[1][2][2] == 0 and (2, 2) not in [(i, j) for _, i, j in FREE]
    check_rows(rays, on, W, p, SHIFT, WIDTH)
    dims, dims_m = strip2_dims(W, p, WIDTH + 1), strip2_dims(W, p, WIDTH + 1, mirror=True)
    assert dims == dims_m == strip2_dims_direct(W, p, WIDTH + 1) and dims[-1] == 0 and len(dims) == WIDTH + 1
    print(f"=== T = 14, ranks (2, 1);  prime p = {p} ===")
    print("K_y^perp = span{z (x) z};  K_x^perp = span{W2, W3}, unknown entries marked by their value mod p:")
    print("    W2 =", W[0], "  W3 =", W[1])
    print("    unknowns theta = (W2[0][0], W2[0][1], W2[1][0], W3[0][0], W3[0][1], W3[1][0], s), start ray (1, s, 0)")
    print(f"1. [exact] F(theta0) = {F} mod {p}, theta0 = {theta0}; det(Jacobian) = {jd} mod {p} != 0  (Hensel root theta*)")
    print("2. [exact] z (x) z in K_x (zz-entries are the fixed 0), x (x) x in K_y: both chains FF at every length")
    print(f"3. [exact] pattern {PATTERN}: orbit positions {-PRE}..{len(PATTERN) + POST}, rays mod {p}:")
    print("      ", rays)
    print("       on l (z = 0 identically):", "".join("1" if o else "0" for o in on), " all rays nonzero and pairwise non-proportional mod p")
    print(f"       rows A = positions {-PRE}..{-PRE + WIDTH - 1}, B = positions {SHIFT - PRE}..{SHIFT - PRE + WIDTH - 1}; "
          f"A, B, A, B, ... is a product zero-energy state on {WIDTH} x {WIDTH}  =>  FF")
    print(f"4. [exact, kernel 0 mod {p}] kernel dims of the 2-row strip with n = 1.. columns: {dims}")
    print(f"       (mirrored strip: same; n <= 3 agree with the full constraint matrix; separate code path via the 36 x 64")
    print(f"       two-column constraints, z2_family.tower and explicit vectors: same)  =>  {WIDTH + 1} x {WIDTH + 1} is not FF")
    print("   T = 14 exactly; the example lives over the number field generated by theta*.")
    print("   Nature of the obstruction: the witness works at any height and the 2-row strip of width 15 is frustrated,")
    print("   so Lx x Ly (Lx columns) is FF iff Lx <= 14 or Ly = 1: a width threshold on two rows, i.e. a chain of")
    print("   two-qutrit super-sites (dimension 8) whose lifetime 14 exceeds the best known qutrit chain lifetime 13.\n")


def certify12():
    p, Wfix, theta0 = qlp.SQ_CERTS[0]
    assert qlp.sq_certify(p, Wfix, theta0, verbose=False) is not None      # F = 0, Jacobian, bonds, chain dims (part D)
    F, path, W = qlp.sq_system(Wfix, theta0, p, p)
    on = [False] + [c in "CZ" for c in qlp.SQ_PATTERN]
    check_rows(path, on, W, p, 1, 12)
    dims = strip2_dims(W, p, 13)
    assert dims == strip2_dims_direct(W, p, 13) and dims[-1] == 0 and len(dims) == 13 and W[0][2][2] == W[1][2][2] == 0
    print(f"=== T = 12, ranks (2, 1);  prime p = {p}: the forms of certificates_data.md part D, split between the directions ===")
    print("    K_x^perp = {W2, W3}, K_y^perp = {z (x) z};  Hensel certificate of part D re-verified [exact]")
    print("    on l:", "".join("1" if o else "0" for o in on), "; rows = positions 1..12 and 2..13 of the 13-ray path: FF at 12 x 12 [exact]")
    print(f"    [exact, kernel 0 mod {p}] 2-row strip, n = 1.. columns: {dims}  =>  13 x 13 is not FF;  T = 12\n")


# ------------------------------------------------------------------ search (finding only)
def _scan(args):
    p, seed = args
    rng = np.random.default_rng(seed)
    Wfix = [[[int(x) for x in rng.integers(1, p, size=3)] for _ in range(3)] for _ in range(2)]
    Wfix[0][2][2] = Wfix[1][2][2] = 0
    out = []
    for th in itertools.product(range(p), repeat=7):
        F, path, _ = system(Wfix, list(th), p, p, PATTERN, stop=True)
        if path is None or any(F) or any((x[2] % p == 0) != (c in "CZ") for x, c in zip(path[1:], PATTERN)):
            continue
        if any(proportional(path[i], path[j], p) for i in range(len(path)) for j in range(i)):
            continue
        if jacobian_det(Wfix, list(th), p, PATTERN):
            out.append((p, Wfix, list(th)))
    return out


def find(p, s0, s1):
    from multiprocessing import Pool
    with Pool(8) as pool:
        for out in pool.imap_unordered(_scan, [(p, s) for s in range(s0, s1)]):
            for r in out:
                print("ROOT", r, flush=True)


LOG = """=== log: mechanisms tried, and what limits each (statements marked [argument] are not machine-checked) ===
A. Twisted-symmetric columns, K_y = (1 (x) G) Sym^2 (columns a, Ga, G^2 a, ...).  [argument] Undoing the twist row
   by row makes every column state fully symmetric, so permuting rows is a symmetry and EVERY row satisfies
   every twisted copy of K_x: all rows lie in the chain kernel of K~ = intersection of (G^j (x) G^j) K_x.  A
   product witness is then a product path of the single chain subspace K~, so product witnesses of this route
   are capped by the product-path ceilings of chains (11 rays for two cubics, 13 in the z (x) z family); this
   is a ceiling on product witnesses, not a bound on T when the chain of K~ is itself infinite.
   It is worse in practice: K~ is G-invariant, the interior rays of a path and their G-images all lie in the
   intersection of the two cubics of K~ (9 points), which leaves about 6 rays for an involution G; and the
   G-invariant members of the z (x) z family (part D) are all infinite (parity of the forms).  Not pursued.
B. Columns constant on a conic (round 1, T = 9).  [argument] K_x^perp restricts to (2,2)-forms on conic x conic:
   one form gives a curve that meets the diagonal (a loop, T = infinity), two forms give at most 8 edges = 9 rays.
   A period-2 twist of the columns by a conic involution g leaves two g-symmetric paths of 5 rays.  Limit 9.
C. Splitting three forms between the directions: K_y^perp = {z (x) z}, K_x^perp = {W2, W3}.  z (x) z lies in K_x,
   so the horizontal chain is infinite, and the uniform z state cannot be stacked.  With the forms of part D
   (13-ray chain path, on-pattern 0110101011010) the rows are two windows of the path shifted by 1: T = 12,
   certified above.  A shift by 1 always costs one ray, so a chain path of n rays gives n - 1.
D. The same pair with orbits that a chain cannot use.  [argument] Rows are windows of ONE orbit; two adjacent
   windows shifted by s need an on-ray in every column.  Gaps between consecutive on-rays: 1 (at most 2,
   the on -> on edges), 2 (at most 4, the off rays on two conics), 3 or more (off -> off steps, forbidden in the
   chain, free in the lattice).  Exhaustive enumeration of gap sequences: 7 on-rays give width 12, 8 give 14
   (gaps 2,1,2,3,2,1,2, shift 4), 9 give 16, 10 give 18; n on-rays cost n - 1 equations and the family has 9
   parameters, so 18 is the limit of this count.  Two different orbits cannot reach width 13 (gap count).
   Search for the 8-on pattern (7 equations, 7 unknowns, brute force over F_p^7, roots required to have the
   exact on/off pattern, pairwise distinct rays and a nonsingular Jacobian):
     p = 13, 4 random systems: no root;  p = 7, 240 systems: no root (the line has only 8 points);
     p = 11, 48 systems (seeds 0..47 of "find"): 11 roots, all with cover width 14 at shift 4; EX14 is the
     root of seed 3 ("find 11 3 4" reproduces it; only EX14 was taken through the strip computation).
   Reversal-symmetric ansatz (forms invariant under W -> G W^T G, G = diag(1,-1,1), which halves the system):
   with one symmetric and one antisymmetric form the on -> on edge is forced to be its own mirror image and
   every root is degenerate (checked mod 13 on 40 systems); with two symmetric forms, 5 primes (11..23), no root.
E. Wider patterns (throwaway C scanner over F_p^8, same filters; all negative):
     9 on-rays, gaps 2,1,2,3,2,1,2,3 (width 16): p = 11, 120 systems and p = 13, 93 systems: no admissible root.
       In the 4 systems inspected (this pattern and its mirror image, 2,335 roots with the right on/off shape)
       EVERY root has the rays at positions i and i+8 equal for i = 3..8 (i = 2 as well in all but 68 roots,
       i = 0, 1 in most): the pattern closes up with period 8, which [argument] gives infinite rows and
       T = infinity instead of 16.
     9 on-rays, gaps 3,2,1,2,2,1,2,3 (the only pattern of width 15): p = 11, 86 systems; p = 13, 20 systems: none.
     10 on-rays (width 18, 9 equations): not scanned; it contains the periodic block of the 9-on pattern.
   So T = 15, 16, 18 are open targets of mechanism D, not results, and no bound above 14 was proved.
   No random or hill-climbing search over (K_x, K_y) without product structure was run.
Numbers: every certificate item above is exact in the sense stated in the docstring (arithmetic modulo p plus
Hensel's lemma); the counts in D and E are search bookkeeping (single runs, 8 workers; two scans overlapped
briefly twice), not part of any certificate."""

if __name__ == "__main__":
    if sys.argv[1:2] == ["find"]:
        find(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    else:
        certify14()
        certify12()
        print(LOG)
        print("\nALL CERTIFICATES VERIFIED")

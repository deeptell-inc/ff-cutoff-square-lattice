# Certificate data for the qutrit-chain lower bounds (self-contained)

Conventions. V = C^3 with basis e_0, e_1, e_2. A vector of V (x) V is written as 9 coordinates in the order
index = 3*i + j for e_i (x) e_j (left site i, right site j). A chain has the same allowed subspace K of V (x) V
on every bond (k, k+1); G_n = set of n-site vectors whose every bond lies in K; D_n = dim G_n. "Lifetime" = the
largest n with D_n > 0.

Square lattice. Two subspaces K_x, K_y of V (x) V (horizontal bonds: left (x) right; vertical bonds: bottom (x) top).
The Lx x Ly open lattice is frustration-free (FF) iff some nonzero vector has every horizontal bond in K_x and every
vertical bond in K_y. L(3) is defined as the smallest N such that, for all (K_x, K_y) with d = 3, FF on N x N
implies FF on L x L for every L. (K_x or K_y may be all of V (x) V, i.e. no interaction in that direction.) Hence a
pair that is FF on n x n and not FF on (n+1) x (n+1) shows L(3) >= n + 1; a chain with lifetime n gives such a pair
with K_y = V (x) V, because the lattice then splits into independent rows.

## A. Integer example with lifetime 13 (claim: L(3) >= 14)

K is spanned by the six integer vectors

    [0, 0, 2, 1, 0, 0, -1, 0, 0]
    [2, -1, 0, 0, 0, 0, 0, -1, 0]
    [-1, 0, 0, 0, 1, 2, 0, 0, 0]
    [0, 0, -1, 1, 0, 1, 0, 0, 0]
    [0, 0, 0, 0, 0, 0, -1, 0, 0]
    [0, 2, 0, 0, 0, 0, 0, 0, 0]

Equivalently K is the annihilator of the three forms (same coordinate order)

    [0, 0, 1, -2, -6, 3, 0, 0, 0]      (xz - 2yx - 6yy + 3yz)
    [1, 0, 0, 0, 1, 0, 0, 2, 0]        (xx + yy + 2zy)
    [0, 0, 0, 0, 0, 0, 0, 0, 1]        (zz)

Claims (all over Q, hence over C):
- D_1..D_14 = 3, 6, 10, 14, 16, 17, 17, 16, 14, 11, 7, 3, 1, 0.
- In particular the 13-site chain is frustration-free and the 14-site chain is not.
- The 13-site zero-energy vector is not a product state.

## B. Product-path examples with lifetime N+1 for N = 8, 9, 10 (claim: L(3) >= 12 from N = 10)

Common recipe, prime p = 31. Seven "basis rays" b_0..b_6 in F_p^3 are given below; the entries marked as
unknowns theta are, in this order: theta_1 = b_6[1], theta_2 = b_0[1], theta_3 = b_6[2], theta_4 = b_0[2]
(0-based coordinates; only the first m = N - 6 of them are unknowns, the listed value of an unknown position in
the "fixed" table is overwritten by theta). K(theta) = span{ b_i (x) b_{i+1} : i = 0..5 }, W(theta) = its
annihilator (3 x 9). For a ray a let R(a) be the 3x3 matrix with R(a) c = W (a (x) c), and for a ray b let
S(b) be the 3x3 matrix with S(b) x = W (x (x) b). The path is extended alternately: first to the right
(c_1 = null vector of R(b_6)), then to the left (c_{-1} = null vector of S(b_0)), then right again
(c_2 = null vector of R(c_1)), then left again (c_{-2} = null vector of S(c_{-1})), m extensions in total.
The m equations are F_k(theta) = determinant of the k-th of these 3x3 matrices = 0.

| N | fixed b_0..b_6 | theta_0 (root mod 31) |
|---|---|---|
| 8 | [1,25,2] [1,5,7] [1,5,24] [1,26,18] [1,1,2] [1,10,13] [1,19,14] | [4, 2] |
| 9 | [1,14,15] [1,23,29] [1,1,4] [1,25,29] [1,7,9] [1,26,13] [1,8,25] | [20, 7, 23] |
| 10 | [1,20,24] [1,0,25] [1,14,15] [1,19,8] [1,30,1] [1,8,11] [1,17,12] | [2, 2, 19, 18] |

Claims for each N:
1. F(theta_0) = 0 mod 31 and the Jacobian of F at theta_0 is nonsingular mod 31 (so by Hensel's lemma there is
   a root theta* in Z_31^m reducing to theta_0; it is an isolated root of a polynomial system over Z, hence
   algebraic).
2. Mod 31: rank K = 6, each singular 3x3 matrix has rank exactly 2, the N+1 rays of the extended path are
   nonzero, and the chain kernel dimensions are (N = 10) 3, 6, 9, 9, 7, 6, 5, 4, 3, 2, 1, 0, i.e. 0 at N+2 sites.
3. Conclusion: over a number field (so over C) there is K of dimension 6 with a product zero-energy state
   a_1 (x) ... (x) a_{N+1} on N+1 sites and zero kernel on N+2 sites.

## C. Proposition 4 (ceiling for product witnesses)

For K in C^d (x) C^d let X = {rays a : a (x) b in K for some b}, Y = {rays b : a (x) b in K for some a}.
If X ∩ Y is finite with m points and the n-site chain has a product zero-energy state with n >= m + 3, then the
chain is frustration-free at every length. For d = 3, dim K = 6: X and Y are plane cubics or the whole plane; if
both are cubics without common component then m <= 9, so a finite-lifetime chain has product witnesses on at
most 11 sites.

## D. Product path of 13 rays when z (x) z is forbidden (claim: L(3) >= 14 with a product witness)

Prime p = 13. Forbidden space K^perp = span{ z (x) z, W2, W3 } where a form is written as a 3x3 matrix M with
value a^T M b on a (x) b, and

    W2 = [[t1, t2, 9], [t3, 0, 1], [10, 12, 0]],     W3 = [[t4, t5, 5], [3, 10, 3], [5, 8, 0]],

with unknowns theta = (t1, t2, t3, t4, t5, u, v); the start ray is b_s = (u, v, 1). The path is built by the
steps "C Z f C f C f C Z f C f" applied to the current ray x, with r2 = x^T W2, r3 = x^T W3 (row vectors):
  C (x off the line z = 0): equation r2[0]*r3[1] - r2[1]*r3[0] = 0; next ray (-r2[1], r2[0], 0)
                            (use r3 instead of r2 if r2[0] = r2[1] = 0 mod p);
  f (x on the line):        next ray = cross product r2 x r3, no equation;
  Z (x on the line):        next ray = cross product r2 x r3, equation: its z-coordinate = 0; the next ray is
                            then taken with z-coordinate exactly 0 (first two coordinates of the cross product).
Seven equations F(theta) = 0 in seven unknowns; the path has 13 rays.

Root mod 13: theta_0 = (9, 4, 12, 6, 10, 4, 8).

Claims: F(theta_0) = 0 mod 13; the Jacobian is nonsingular mod 13 (determinant 8); the 13 rays are nonzero and
pairwise non-proportional mod 13; the three forms are independent mod 13; the chain kernel dimensions mod 13
are 3, 6, 10, 14, 16, 12, 7, 6, 5, 4, 3, 2, 1, 0. Conclusion (Hensel, as in part B): over a number field there
is K of dimension 6 with a product zero-energy state on 13 sites and zero kernel on 14 sites. Because the
witness is a product state, the square lattice with this K_x and K_y = symmetric subspace of C^3 (x) C^3 is
frustration-free at 13 x 13 and not at 14 x 14, with both interaction terms nonzero.

## E. A pair with both chains frustration-free at every length and a finite lattice lifetime 9

Rays a(t) = (1, t, t^2) (points of the conic y^2 = xz).
K_y = span{ a(t) (x) a(t) : all t } = the 5-dimensional space of tensors s with s_ij depending only on i + j.
K_x = span{ a(t_k) (x) a(t_{k+1}) : k = 1..8 } for (t_1, ..., t_9) = (2, 1/2, 3, 1/3, 0, -1/3, -3, -1/2, -2).

Claims:
1. dim K_x = 7, dim K_y = 5.
2. c (x) c lies in K_x for c = (1, 1, -1); a (x) a lies in K_y for a = a(t). So the horizontal chain and the vertical
   chain each have a uniform product zero-energy state at every length.
3. The 9 x 9 lattice is FF: put the ray a(t_i) on every site of column i.
4. The lattice with 10 columns and 2 rows has zero kernel (exactly, over Q). Hence 10 x 10 is not FF.
5. More generally Lx x Ly is FF iff Lx <= 9 or Ly = 1 (Lx = number of columns).

## F. A pair with both chains frustration-free at every length and lattice lifetime 14 (claim: L(3) >= 15)

Prime p = 11. Forms are 3x3 matrices M with value a^T M b on a (x) b; coordinates (x, y, z) = (0, 1, 2);
l = the line z = 0.
    K_y^perp = span{ z (x) z }                     (vertical neighbours must not both have z != 0)
    K_x^perp = span{ W2, W3 },   W2 = [[t1, t2, 2], [t3, 2, 9], [9, 6, 0]],   W3 = [[t4, t5, 5], [t6, 5, 3], [2, 7, 0]]
with unknowns theta = (t1, ..., t6, s). (dim K_x = 7, dim K_y = 8.)

Orbit. A ray x at which the two row vectors x^T W2, x^T W3 are independent has the unique horizontal successor
x' = (x^T W2) x (x^T W3) (their cross product); this independence holds at the 18 rays used below (it does not hold
at every ray of the plane).
Start at position 0 with b_0 = (1, s, 0) and apply the steps "f C Z f C f f C f C Z f C" to get positions 1..13:
  f : next ray = cross product, no equation;
  C : (current ray has z != 0) equation r2[0]*r3[1] - r2[1]*r3[0] = 0 where r2 = x^T W2, r3 = x^T W3; next ray
      (-r2[1], r2[0], 0)  (use r3 instead of r2 if r2[0] = r2[1] = 0 mod p) — this is the cross product when the
      equation holds;
  Z : (current ray on l) next ray = cross product, equation: its z-coordinate = 0; the next ray is taken with
      z-coordinate exactly 0.
Seven equations F(theta) = 0 in seven unknowns. Positions 14, 15: two more plain successors. Positions -1, -2: the
predecessors, where the predecessor of b is (W2 b) x (W3 b).

Root mod 11: theta_0 = (0, 2, 0, 9, 8, 7, 8).

Claims:
1. F(theta_0) = 0 mod 11 and the Jacobian is nonsingular mod 11 (determinant 5). Hence (Hensel) a root theta* in
   Z_11^7, algebraic, so the example lives over a number field.
2. z (x) z lies in K_x (the zz-entries of W2, W3 are 0) and x (x) x lies in K_y: the horizontal chain and the vertical
   chain each have a uniform product zero-energy state at every length.
3. The 18 rays at positions -2..15 are nonzero and pairwise non-proportional mod 11, and exactly those at positions
   0, 2, 3, 5, 8, 10, 11, 13 lie on l (identically, for theta*). Let row A = positions -2..11 and row B = positions
   2..15 (14 rays each). In every column j the two rays (position j-2 in A, position j+2 in B) are not both off l.
   Therefore the lattice with 14 columns and any number of rows, filled with rows A, B, A, B, ..., carries a
   product zero-energy state: 14 x 14 is FF.
4. The lattice with 15 columns and 2 rows has zero kernel (mod 11, with W2, W3 independent mod 11; hence for
   theta*). Therefore 15 x 15 is not FF.
5. Conclusion: a pair (K_x, K_y), both proper subspaces, both chains FF at every length, FF at 14 x 14 and not FF
   at 15 x 15. By the definition in the preamble, L(3) >= 15.

## G. A pair with both chains frustration-free at every length and lattice lifetime 16 (claim: L(3) >= 17)
Status: independently verified on 2026-12-03 by a separate implementation that read only this file
(audit_round5_t16.md; it also supplies the algebraicity, rank-transfer and sub-rectangle arguments).
Prime p = 17. Forms are 3x3 matrices M with value a^T M b on a (x) b; coordinates (x, y, z) = (0, 1, 2);
l = the line z = 0.
    K_y^perp = span{ z (x) z }                     (vertical neighbours must not both have z != 0)
    K_x^perp = span{ W2, W3 },   W2 = [[t1, t2, 5], [t3, 13, 14], [9, 3, 0]],   W3 = [[t4, t5, 3], [t6, 12, 7], [t7, 1, 0]]
with unknowns theta = (t1, ..., t7, s). (dim K_x = 7, dim K_y = 8.)
Orbit. A ray x at which x^T W2, x^T W3 are independent has the unique horizontal successor
x' = (x^T W2) x (x^T W3) (cross product). Start at position 0 with b_0 = (1, s, 0) and apply the steps
"f C Z f C f f C f C Z f C f f C" to get positions 1..16:
  f : next ray = cross product, no equation;
  C : equation r2[0]*r3[1] - r2[1]*r3[0] = 0 where r2 = x^T W2, r3 = x^T W3; next ray (-r2[1], r2[0], 0)
      (use r3 instead of r2 if r2[0] = r2[1] = 0 mod p);
  Z : next ray = cross product, equation: its z-coordinate = 0; the next ray is taken with z-coordinate exactly 0.
8 equations F(theta) = 0 in 8 unknowns. Positions after 16 up to 17: plain successors (cross products).
Positions -1 down to -2: predecessors, where the predecessor of b is (W2 b) x (W3 b).
Root mod 17: theta_0 = (15, 1, 7, 5, 14, 16, 14, 12).
Claims:
1. [exact] F(theta_0) = 0 mod 17 and the Jacobian is nonsingular mod 17 (determinant 5). Hence (Hensel) a root
   theta* in Z_17^8, algebraic: the example lives over a number field.
2. [exact] z (x) z lies in K_x (the zz-entries of W2, W3 are 0) and x (x) x lies in K_y: both chains have a uniform
   product zero-energy state at every length.
3. [exact] The 20 rays at positions -2..17 are nonzero and pairwise non-proportional mod 17; exactly those at
   positions 0, 2, 3, 5, 8, 10, 11, 13, 16 lie on l (identically, for theta*). Rays mod 17, in order:
   [[11, 15, 13], [13, 11, 6], [1, 12, 0], [10, 2, 13], [10, 9, 0], [4, 4, 0], [14, 8, 11], [2, 8, 0], [12, 12, 14], [2, 9, 12], [15, 14, 0], [6, 7, 2], [16, 4, 0], [0, 15, 0], [15, 3, 14], [6, 15, 0], [4, 15, 15], [7, 2, 9], [8, 13, 0], [10, 4, 4]]
   Row A = positions -2..13, row B = positions 2..17 (16 rays each). In every column the two rays are not
   both off l. Hence rows A, B, A, B, ... give a product zero-energy state on 16 columns and any number of rows:
   16 x 16 is FF.
4. [exact: kernel 0 mod 17, W2 and W3 independent mod 17] The lattice with 17 columns and 2 rows has zero kernel.
   Kernel dimensions of the 2-row strip with 1..17 columns: [8, 32, 72, 96, 72, 52, 32, 20, 16, 14, 12, 10, 8, 6, 4, 2, 0]
   (three code paths agree: column super-sites, the mirrored strip, and the direct 36 x 64 two-column constraints
   with z2_family.tower). Therefore 17 x 17 is not FF, and the obstruction is visible on the 2-row strip.
5. Conclusion: both chains FF at every length, FF at 16 x 16, not FF at 17 x 17:  T = 16.
   Lx x Ly (Lx columns) is FF iff Lx <= 16 or Ly = 1.
Note for a checker: at position 1 the two row vectors x^T W2 and x^T W3 coincide modulo 17, so modulo 17 the
successor of that ray is not unique and the cross product vanishes; the step "C" does not use the cross product
there but the explicit vector (-r2[1], r2[0], 0), which satisfies both bond equations exactly when the equation of
the step holds.

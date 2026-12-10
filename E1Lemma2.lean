/-
E1, Lemma 2 (classification of R(K) for a subspace K of F^2 ⊗ F^2) in coordinates
(e1_qubit_ff_cutoff.md, section 2).

Core Lean 4 only (no Mathlib).  Check with:  lean E1Lemma2.lean

F is an arbitrary field (`Lean.Grind.Field F`, any characteristic).  A vector of F^2 ⊗ F^2 is a
2×2 array m_ij; a ⊗ b has entries a_i b_j.  A subspace K is given by its annihilating bilinear
forms w, so  a ⊗ b ∈ K  iff  a^T w b = a0 (w00 b0 + w01 b1) + a1 (w10 b0 + w11 b1) = 0  for each
form.  A vector x of F^2 is nonzero iff `x0 ≠ 0 ∨ x1 ≠ 0`; two vectors x, y are proportional
(same ray, when both are nonzero) iff `x0 * y1 - x1 * y0 = 0`; see `prop_iff_smul`.

Contents (the cases dim K = 4 and dim K = 0 of Lemma 2 are trivial and not stated):
  dim K = 3   lemma2_mobius (type M),  lemma2_cross (type C)
  dim K = 1   lemma2_dim1_det (type ∅),  lemma2_dim1_product (type F, one point)
  dim K = 2   lemma2_dim2_trichotomy  (H-left / H-right / F),
              lemma2_dim2_half_left, lemma2_dim2_half_right (type H),
              lemma2_dim2_quadric, lemma2_dim2_unique_b, quadratic_two_rays (type F or ∅)
-/

open Lean.Grind

set_option linter.unusedVariables false

variable {F : Type} [Field F]

/-- For t ≠ 0:  det(b, t) = 0  iff  b is a scalar multiple of t. -/
theorem prop_iff_smul (t0 t1 b0 b1 : F) (ht : t0 ≠ 0 ∨ t1 ≠ 0) :
    b0 * t1 - b1 * t0 = 0 ↔ ∃ c : F, b0 = c * t0 ∧ b1 = c * t1 := by
  constructor
  · intro h
    rcases ht with ht | ht
    · exact ⟨b0 / t0, by grind, by grind⟩
    · exact ⟨b1 / t1, by grind, by grind⟩
  · rintro ⟨c, h0, h1⟩; grind

/-! ## dim K = 3: one nonzero form w -/

/-- Type M.  If det w ≠ 0, put T = [[-w01, -w11], [w00, w10]] (= J wᵀ).  Then det T ≠ 0, and for
every a ≠ 0: T a ≠ 0, and the b with aᵀ w b = 0 are exactly the scalar multiples of T a. -/
theorem lemma2_mobius (w00 w01 w10 w11 a0 a1 : F)
    (hdet : w00 * w11 - w01 * w10 ≠ 0) (ha : a0 ≠ 0 ∨ a1 ≠ 0) :
    (-w01) * w10 - (-w11) * w00 ≠ 0 ∧
    ((-w01) * a0 + (-w11) * a1 ≠ 0 ∨ w00 * a0 + w10 * a1 ≠ 0) ∧
    ∀ b0 b1 : F, (a0 * (w00 * b0 + w01 * b1) + a1 * (w10 * b0 + w11 * b1) = 0 ↔
      ∃ c : F, b0 = c * ((-w01) * a0 + (-w11) * a1) ∧ b1 = c * (w00 * a0 + w10 * a1)) := by
  have hT : (-w01) * a0 + (-w11) * a1 ≠ 0 ∨ w00 * a0 + w10 * a1 ≠ 0 := by grind
  refine ⟨by grind, hT, fun b0 b1 => ?_⟩
  rw [← prop_iff_smul _ _ b0 b1 hT]
  grind

/-- Type C.  If det w = 0 and w ≠ 0, there are nonzero p, q with
aᵀ w b = 0  ↔  a ∝ p  or  b ∝ q. -/
theorem lemma2_cross (w00 w01 w10 w11 : F)
    (hdet : w00 * w11 - w01 * w10 = 0) (hw : w00 ≠ 0 ∨ w01 ≠ 0 ∨ w10 ≠ 0 ∨ w11 ≠ 0) :
    ∃ p0 p1 q0 q1 : F, (p0 ≠ 0 ∨ p1 ≠ 0) ∧ (q0 ≠ 0 ∨ q1 ≠ 0) ∧
      ∀ a0 a1 b0 b1 : F, (a0 * (w00 * b0 + w01 * b1) + a1 * (w10 * b0 + w11 * b1) = 0 ↔
        (a0 * p1 - a1 * p0 = 0 ∨ b0 * q1 - b1 * q0 = 0)) := by
  rcases hw with h | h | h | h
  · refine ⟨-w10, w00, -w01, w00, by grind, by grind, fun a0 a1 b0 b1 => ?_⟩
    have key : w00 * (a0 * (w00 * b0 + w01 * b1) + a1 * (w10 * b0 + w11 * b1))
        = (a0 * w00 - a1 * (-w10)) * (b0 * w00 - b1 * (-w01)) := by grind
    grind
  · refine ⟨-w11, w01, -w01, w00, by grind, by grind, fun a0 a1 b0 b1 => ?_⟩
    have key : w01 * (a0 * (w00 * b0 + w01 * b1) + a1 * (w10 * b0 + w11 * b1))
        = (a0 * w01 - a1 * (-w11)) * (b0 * w00 - b1 * (-w01)) := by grind
    grind
  · refine ⟨-w10, w00, -w11, w10, by grind, by grind, fun a0 a1 b0 b1 => ?_⟩
    have key : w10 * (a0 * (w00 * b0 + w01 * b1) + a1 * (w10 * b0 + w11 * b1))
        = (a0 * w00 - a1 * (-w10)) * (b0 * w10 - b1 * (-w11)) := by grind
    grind
  · refine ⟨-w11, w01, -w11, w10, by grind, by grind, fun a0 a1 b0 b1 => ?_⟩
    have key : w11 * (a0 * (w00 * b0 + w01 * b1) + a1 * (w10 * b0 + w11 * b1))
        = (a0 * w01 - a1 * (-w11)) * (b0 * w10 - b1 * (-w11)) := by grind
    grind

/-! ## dim K = 1: K = span v, so a ⊗ b ∈ K iff a_i b_j = c v_ij for some scalar c -/

/-- Type ∅ (contrapositive).  A product vector a ⊗ b with a, b ≠ 0 in span v forces det v = 0. -/
theorem lemma2_dim1_det (v00 v01 v10 v11 a0 a1 b0 b1 c : F)
    (ha : a0 ≠ 0 ∨ a1 ≠ 0) (hb : b0 ≠ 0 ∨ b1 ≠ 0)
    (h00 : a0 * b0 = c * v00) (h01 : a0 * b1 = c * v01)
    (h10 : a1 * b0 = c * v10) (h11 : a1 * b1 = c * v11) :
    v00 * v11 - v01 * v10 = 0 := by
  have hc : c ≠ 0 := by grind
  have : c * c * (v00 * v11 - v01 * v10) = 0 := by grind
  grind

/-- Type F, one point.  If det v = 0 and v ≠ 0 then v = p ⊗ q with p, q ≠ 0, and every product
vector a ⊗ b (a, b ≠ 0) in span v has a ∝ p and b ∝ q. -/
theorem lemma2_dim1_product (v00 v01 v10 v11 : F)
    (hdet : v00 * v11 - v01 * v10 = 0) (hv : v00 ≠ 0 ∨ v01 ≠ 0 ∨ v10 ≠ 0 ∨ v11 ≠ 0) :
    ∃ p0 p1 q0 q1 : F, (p0 ≠ 0 ∨ p1 ≠ 0) ∧ (q0 ≠ 0 ∨ q1 ≠ 0) ∧
      v00 = p0 * q0 ∧ v01 = p0 * q1 ∧ v10 = p1 * q0 ∧ v11 = p1 * q1 ∧
      ∀ a0 a1 b0 b1 c : F, (a0 ≠ 0 ∨ a1 ≠ 0) → (b0 ≠ 0 ∨ b1 ≠ 0) →
        a0 * b0 = c * v00 → a0 * b1 = c * v01 → a1 * b0 = c * v10 → a1 * b1 = c * v11 →
        a0 * p1 - a1 * p0 = 0 ∧ b0 * q1 - b1 * q0 = 0 := by
  have main : ∀ p0 p1 q0 q1 : F, v00 = p0 * q0 → v01 = p0 * q1 → v10 = p1 * q0 → v11 = p1 * q1 →
      ∀ a0 a1 b0 b1 c : F, (a0 ≠ 0 ∨ a1 ≠ 0) → (b0 ≠ 0 ∨ b1 ≠ 0) →
        a0 * b0 = c * v00 → a0 * b1 = c * v01 → a1 * b0 = c * v10 → a1 * b1 = c * v11 →
        a0 * p1 - a1 * p0 = 0 ∧ b0 * q1 - b1 * q0 = 0 := by
    intro p0 p1 q0 q1 e00 e01 e10 e11 a0 a1 b0 b1 c ha hb h00 h01 h10 h11
    grind
  rcases hv with h | h | h | h
  · exact ⟨v00, v10, 1, v01 / v00, by grind, by grind, by grind, by grind, by grind, by grind,
      main _ _ _ _ (by grind) (by grind) (by grind) (by grind)⟩
  · exact ⟨v01, v11, v00 / v01, 1, by grind, by grind, by grind, by grind, by grind, by grind,
      main _ _ _ _ (by grind) (by grind) (by grind) (by grind)⟩
  · exact ⟨v00, v10, 1, v11 / v10, by grind, by grind, by grind, by grind, by grind, by grind,
      main _ _ _ _ (by grind) (by grind) (by grind) (by grind)⟩
  · exact ⟨v01, v11, v10 / v11, 1, by grind, by grind, by grind, by grind, by grind, by grind,
      main _ _ _ _ (by grind) (by grind) (by grind) (by grind)⟩

/-! ## dim K = 2: two linearly independent forms w, u

Linear independence is the hypothesis `hind`: l w + m u = 0 entrywise forces l = m = 0.
Write A, B, C for the coefficients of the binary quadratic
  q(a) = det[aᵀ w ; aᵀ u] = A a0² + B a0 a1 + C a1²,
  A = w00 u01 - w01 u00,  B = w00 u11 + w10 u01 - w01 u10 - w11 u00,  C = w10 u11 - w11 u10.
Note: H-left does NOT force q ≡ 0 (w = E00, u = E01 gives q = a0²), so the classification is a
trichotomy (`lemma2_dim2_trichotomy`), not the dichotomy "q ≡ 0 or not". -/

/-- Pivot case: q ≡ 0 and w00 ≠ 0 give a common right kernel vector. -/
theorem dim2_pivot (w00 w01 w10 w11 u00 u01 u10 u11 : F)
    (hind : ∀ l m : F, l * w00 + m * u00 = 0 → l * w01 + m * u01 = 0 →
      l * w10 + m * u10 = 0 → l * w11 + m * u11 = 0 → l = 0 ∧ m = 0)
    (hA : w00 * u01 - w01 * u00 = 0)
    (hB : w00 * u11 + w10 * u01 - w01 * u10 - w11 * u00 = 0)
    (hC : w10 * u11 - w11 * u10 = 0)
    (h : w00 ≠ 0) :
    ∃ r0 r1 : F, (r0 ≠ 0 ∨ r1 ≠ 0) ∧ w00 * r0 + w01 * r1 = 0 ∧ w10 * r0 + w11 * r1 = 0 ∧
      u00 * r0 + u01 * r1 = 0 ∧ u10 * r0 + u11 * r1 = 0 := by
  by_cases hd : w00 * w11 - w01 * w10 = 0
  · exact ⟨-w01, w00, by grind, by grind, by grind, by grind, by grind⟩
  · exfalso
    have := hind (-u00) w00 (by grind) (by grind) (by grind) (by grind)
    grind

/-- A binary quadratic form with a nonzero coefficient has at most two root rays: among any
three roots, two are proportional.  (Proved, not assumed.) -/
theorem quadratic_two_rays (A B C a0 a1 b0 b1 c0 c1 : F) (hq : A ≠ 0 ∨ B ≠ 0 ∨ C ≠ 0)
    (ha : A * (a0 * a0) + B * (a0 * a1) + C * (a1 * a1) = 0)
    (hb : A * (b0 * b0) + B * (b0 * b1) + C * (b1 * b1) = 0)
    (hc : A * (c0 * c0) + B * (c0 * c1) + C * (c1 * c1) = 0) :
    a0 * b1 - a1 * b0 = 0 ∨ a0 * c1 - a1 * c0 = 0 ∨ b0 * c1 - b1 * c0 = 0 := by
  grind

/-- Type F / ∅: if a ⊗ b ∈ K with b ≠ 0, then the left factor a is a root of the quadric q. -/
theorem lemma2_dim2_quadric (w00 w01 w10 w11 u00 u01 u10 u11 a0 a1 b0 b1 : F)
    (hb : b0 ≠ 0 ∨ b1 ≠ 0)
    (hw : a0 * (w00 * b0 + w01 * b1) + a1 * (w10 * b0 + w11 * b1) = 0)
    (hu : a0 * (u00 * b0 + u01 * b1) + a1 * (u10 * b0 + u11 * b1) = 0) :
    (w00 * u01 - w01 * u00) * (a0 * a0)
      + (w00 * u11 + w10 * u01 - w01 * u10 - w11 * u00) * (a0 * a1)
      + (w10 * u11 - w11 * u10) * (a1 * a1) = 0 := by
  grind

/-- Type H, left.  If p ≠ 0 with pᵀ w = pᵀ u = 0, then for a, b ≠ 0:  a ⊗ b ∈ K  ↔  a ∝ p.
So R(K) = {p} × P¹. -/
theorem lemma2_dim2_half_left (w00 w01 w10 w11 u00 u01 u10 u11 p0 p1 : F)
    (hind : ∀ l m : F, l * w00 + m * u00 = 0 → l * w01 + m * u01 = 0 →
      l * w10 + m * u10 = 0 → l * w11 + m * u11 = 0 → l = 0 ∧ m = 0)
    (hp : p0 ≠ 0 ∨ p1 ≠ 0)
    (k1 : p0 * w00 + p1 * w10 = 0) (k2 : p0 * w01 + p1 * w11 = 0)
    (k3 : p0 * u00 + p1 * u10 = 0) (k4 : p0 * u01 + p1 * u11 = 0)
    (a0 a1 b0 b1 : F) (ha : a0 ≠ 0 ∨ a1 ≠ 0) (hb : b0 ≠ 0 ∨ b1 ≠ 0) :
    (a0 * (w00 * b0 + w01 * b1) + a1 * (w10 * b0 + w11 * b1) = 0 ∧
     a0 * (u00 * b0 + u01 * b1) + a1 * (u10 * b0 + u11 * b1) = 0) ↔ a0 * p1 - a1 * p0 = 0 := by
  constructor
  · rintro ⟨hw, hu⟩
    apply Classical.byContradiction
    intro hd
    have e1 : w00 * b0 + w01 * b1 = 0 := by grind
    have e2 : w10 * b0 + w11 * b1 = 0 := by grind
    have e3 : u00 * b0 + u01 * b1 = 0 := by grind
    have e4 : u10 * b0 + u11 * b1 = 0 := by grind
    have m1 := hind u00 (-w00) (by grind) (by grind) (by grind) (by grind)
    have m2 := hind u01 (-w01) (by grind) (by grind) (by grind) (by grind)
    have m3 := hind u10 (-w10) (by grind) (by grind) (by grind) (by grind)
    have m4 := hind u11 (-w11) (by grind) (by grind) (by grind) (by grind)
    have m5 := hind 1 0 (by grind) (by grind) (by grind) (by grind)
    grind
  · intro h
    grind

/-- Type H, right.  Mirror image of `lemma2_dim2_half_left`: if r ≠ 0 with w r = u r = 0, then
for a, b ≠ 0:  a ⊗ b ∈ K  ↔  b ∝ r.  So R(K) = P¹ × {r}. -/
theorem lemma2_dim2_half_right (w00 w01 w10 w11 u00 u01 u10 u11 r0 r1 : F)
    (hind : ∀ l m : F, l * w00 + m * u00 = 0 → l * w01 + m * u01 = 0 →
      l * w10 + m * u10 = 0 → l * w11 + m * u11 = 0 → l = 0 ∧ m = 0)
    (hr : r0 ≠ 0 ∨ r1 ≠ 0)
    (k1 : w00 * r0 + w01 * r1 = 0) (k2 : w10 * r0 + w11 * r1 = 0)
    (k3 : u00 * r0 + u01 * r1 = 0) (k4 : u10 * r0 + u11 * r1 = 0)
    (a0 a1 b0 b1 : F) (ha : a0 ≠ 0 ∨ a1 ≠ 0) (hb : b0 ≠ 0 ∨ b1 ≠ 0) :
    (a0 * (w00 * b0 + w01 * b1) + a1 * (w10 * b0 + w11 * b1) = 0 ∧
     a0 * (u00 * b0 + u01 * b1) + a1 * (u10 * b0 + u11 * b1) = 0) ↔ b0 * r1 - b1 * r0 = 0 := by
  have h := lemma2_dim2_half_left w00 w10 w01 w11 u00 u10 u01 u11 r0 r1
    (fun l m h1 h2 h3 h4 => hind l m h1 h3 h2 h4) hr (by grind) (by grind) (by grind) (by grind)
    b0 b1 a0 a1 hb ha
  grind

/-- Type F: uniqueness of the right factor.  If a is a root of the quadric and the two rows
aᵀ w, aᵀ u are not both zero, there is t ≠ 0 such that the b with a ⊗ b ∈ K are exactly the
b ∝ t.  (So a carries exactly one ray b.) -/
theorem lemma2_dim2_unique_b (w00 w01 w10 w11 u00 u01 u10 u11 a0 a1 : F)
    (hN : a0 * w00 + a1 * w10 ≠ 0 ∨ a0 * w01 + a1 * w11 ≠ 0 ∨
          a0 * u00 + a1 * u10 ≠ 0 ∨ a0 * u01 + a1 * u11 ≠ 0)
    (hq : (w00 * u01 - w01 * u00) * (a0 * a0)
      + (w00 * u11 + w10 * u01 - w01 * u10 - w11 * u00) * (a0 * a1)
      + (w10 * u11 - w11 * u10) * (a1 * a1) = 0) :
    ∃ t0 t1 : F, (t0 ≠ 0 ∨ t1 ≠ 0) ∧ ∀ b0 b1 : F,
      (a0 * (w00 * b0 + w01 * b1) + a1 * (w10 * b0 + w11 * b1) = 0 ∧
       a0 * (u00 * b0 + u01 * b1) + a1 * (u10 * b0 + u11 * b1) = 0) ↔ b0 * t1 - b1 * t0 = 0 := by
  by_cases hc : a0 * w00 + a1 * w10 ≠ 0 ∨ a0 * w01 + a1 * w11 ≠ 0
  · refine ⟨-(a0 * w01 + a1 * w11), a0 * w00 + a1 * w10, by grind, fun b0 b1 => ?_⟩
    constructor
    · rintro ⟨hw, hu⟩; grind
    · intro h
      have hw : a0 * (w00 * b0 + w01 * b1) + a1 * (w10 * b0 + w11 * b1) = 0 := by grind
      refine ⟨hw, ?_⟩
      rcases hc with hc | hc
      · have : (a0 * w00 + a1 * w10) *
            (a0 * (u00 * b0 + u01 * b1) + a1 * (u10 * b0 + u11 * b1)) = 0 := by grind
        grind
      · have : (a0 * w01 + a1 * w11) *
            (a0 * (u00 * b0 + u01 * b1) + a1 * (u10 * b0 + u11 * b1)) = 0 := by grind
        grind
  · refine ⟨-(a0 * u01 + a1 * u11), a0 * u00 + a1 * u10, by grind, fun b0 b1 => ?_⟩
    have z1 : a0 * w00 + a1 * w10 = 0 := by grind
    have z2 : a0 * w01 + a1 * w11 = 0 := by grind
    constructor
    · rintro ⟨hw, hu⟩; grind
    · intro h; constructor <;> grind

/-- Trichotomy for dim K = 2 (w, u linearly independent).  Either
 (H-left)  some p ≠ 0 has pᵀ w = pᵀ u = 0, or
 (H-right) some r ≠ 0 has w r = u r = 0, or
 (F / ∅)   the quadric q(a) = det[aᵀ w ; aᵀ u] = A a0² + B a0 a1 + C a1² has a nonzero
           coefficient, and no a ≠ 0 kills both rows aᵀ w, aᵀ u. -/
theorem lemma2_dim2_trichotomy (w00 w01 w10 w11 u00 u01 u10 u11 : F)
    (hind : ∀ l m : F, l * w00 + m * u00 = 0 → l * w01 + m * u01 = 0 →
      l * w10 + m * u10 = 0 → l * w11 + m * u11 = 0 → l = 0 ∧ m = 0) :
    (∃ p0 p1 : F, (p0 ≠ 0 ∨ p1 ≠ 0) ∧ p0 * w00 + p1 * w10 = 0 ∧ p0 * w01 + p1 * w11 = 0 ∧
      p0 * u00 + p1 * u10 = 0 ∧ p0 * u01 + p1 * u11 = 0) ∨
    (∃ r0 r1 : F, (r0 ≠ 0 ∨ r1 ≠ 0) ∧ w00 * r0 + w01 * r1 = 0 ∧ w10 * r0 + w11 * r1 = 0 ∧
      u00 * r0 + u01 * r1 = 0 ∧ u10 * r0 + u11 * r1 = 0) ∨
    ((w00 * u01 - w01 * u00 ≠ 0 ∨ w00 * u11 + w10 * u01 - w01 * u10 - w11 * u00 ≠ 0 ∨
        w10 * u11 - w11 * u10 ≠ 0) ∧
      ∀ a0 a1 : F, (a0 ≠ 0 ∨ a1 ≠ 0) →
        (a0 * w00 + a1 * w10 ≠ 0 ∨ a0 * w01 + a1 * w11 ≠ 0 ∨
         a0 * u00 + a1 * u10 ≠ 0 ∨ a0 * u01 + a1 * u11 ≠ 0)) := by
  by_cases hL : ∃ p0 p1 : F, (p0 ≠ 0 ∨ p1 ≠ 0) ∧ p0 * w00 + p1 * w10 = 0 ∧
      p0 * w01 + p1 * w11 = 0 ∧ p0 * u00 + p1 * u10 = 0 ∧ p0 * u01 + p1 * u11 = 0
  · exact Or.inl hL
  right
  by_cases hq : w00 * u01 - w01 * u00 ≠ 0 ∨
      w00 * u11 + w10 * u01 - w01 * u10 - w11 * u00 ≠ 0 ∨ w10 * u11 - w11 * u10 ≠ 0
  · right
    refine ⟨hq, fun a0 a1 ha => ?_⟩
    apply Classical.byContradiction
    intro hn
    exact hL ⟨a0, a1, ha, by grind, by grind, by grind, by grind⟩
  left
  have hA : w00 * u01 - w01 * u00 = 0 := by grind
  have hB : w00 * u11 + w10 * u01 - w01 * u10 - w11 * u00 = 0 := by grind
  have hC : w10 * u11 - w11 * u10 = 0 := by grind
  by_cases h1 : w00 ≠ 0
  · exact dim2_pivot w00 w01 w10 w11 u00 u01 u10 u11 hind hA hB hC h1
  by_cases h2 : w01 ≠ 0
  · obtain ⟨r0, r1, hr, e1, e2, e3, e4⟩ := dim2_pivot w01 w00 w11 w10 u01 u00 u11 u10
      (fun l m a b c d => hind l m b a d c) (by grind) (by grind) (by grind) h2
    exact ⟨r1, r0, by grind, by grind, by grind, by grind, by grind⟩
  by_cases h3 : u00 ≠ 0
  · obtain ⟨r0, r1, hr, e1, e2, e3, e4⟩ := dim2_pivot u00 u01 u10 u11 w00 w01 w10 w11
      (fun l m a b c d => by
        have := hind m l (by grind) (by grind) (by grind) (by grind); grind)
      (by grind) (by grind) (by grind) h3
    exact ⟨r0, r1, hr, e3, e4, e1, e2⟩
  by_cases h4 : u01 ≠ 0
  · obtain ⟨r0, r1, hr, e1, e2, e3, e4⟩ := dim2_pivot u01 u00 u11 u10 w01 w00 w11 w10
      (fun l m a b c d => by
        have := hind m l (by grind) (by grind) (by grind) (by grind); grind)
      (by grind) (by grind) (by grind) h4
    exact ⟨r1, r0, by grind, by grind, by grind, by grind, by grind⟩
  exact absurd ⟨1, 0, by grind, by grind, by grind, by grind, by grind⟩ hL

#print axioms prop_iff_smul
#print axioms lemma2_mobius
#print axioms lemma2_cross
#print axioms lemma2_dim1_det
#print axioms lemma2_dim1_product
#print axioms dim2_pivot
#print axioms quadratic_two_rays
#print axioms lemma2_dim2_quadric
#print axioms lemma2_dim2_half_left
#print axioms lemma2_dim2_half_right
#print axioms lemma2_dim2_unique_b
#print axioms lemma2_dim2_trichotomy

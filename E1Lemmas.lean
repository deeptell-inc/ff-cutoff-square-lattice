/-
E1: machine-checked case analysis for the qubit square-lattice FF cutoff (e1_qubit_ff_cutoff.md).

Core Lean 4 only (no Mathlib).  Check with:  lean E1Lemmas.lean

Rays are elements of an arbitrary type α.  A Möbius-type relation is the graph of an
injective map; the only projective-geometry facts used are stated as hypotheses:
  * a Möbius map fixing three distinct rays is the identity            (fix3)
  * if AB and BA agree on three distinct rays they agree everywhere     (comm3)
What is proved here is the *necessity* half of Lemmas 4–7 ("a small assignment forces one
of the listed conditions").  The sufficiency half is an explicit periodic assignment in each
case and is checked numerically in e1_check.py.  Lemma 1 (reduction to assignments) is
not formalised; Lemma 2 (classification of kernels) is treated in E1Lemma2.lean.
-/

set_option linter.unusedVariables false

/-- Lemma 7 (C×C).  x: left = p or right = q;  y: bottom = p' or top = q'.
A 3×3 assignment forces a common ray, or p = q and p' = q' (checkerboard). -/
theorem lemma7_cross_cross {α : Type} (p q p' q' : α)
    (s11 s21 s31 s12 s22 s32 s13 s23 s33 : α)
    (h1 : s11 = p ∨ s21 = q) (h2 : s21 = p ∨ s31 = q)
    (h3 : s12 = p ∨ s22 = q) (h4 : s22 = p ∨ s32 = q)
    (h5 : s13 = p ∨ s23 = q) (h6 : s23 = p ∨ s33 = q)
    (v1 : s11 = p' ∨ s12 = q') (v2 : s12 = p' ∨ s13 = q')
    (v3 : s21 = p' ∨ s22 = q') (v4 : s22 = p' ∨ s23 = q')
    (v5 : s31 = p' ∨ s32 = q') (v6 : s32 = p' ∨ s33 = q') :
    p = p' ∨ p = q' ∨ q = p' ∨ q = q' ∨ (p = q ∧ p' = q') := by
  grind

/-- Lemma 6 (M×C).  x: right = A left (A injective);  y: bottom = p or top = q.
Rows are r_j, A r_j, A (A r_j).  A 3×3 assignment forces (a), (b), (c) or (d). -/
theorem lemma6_mob_cross {α : Type} (A : α → α) (hA : ∀ x y, A x = A y → x = y)
    (p q r1 r2 r3 : α)
    (v11 : r1 = p ∨ r2 = q) (v21 : A r1 = p ∨ A r2 = q) (v31 : A (A r1) = p ∨ A (A r2) = q)
    (v12 : r2 = p ∨ r3 = q) (v22 : A r2 = p ∨ A r3 = q) (v32 : A (A r2) = p ∨ A (A r3) = q) :
    A p = p ∨ A q = q ∨ (A p = q ∧ A q = p) ∨ (p = q ∧ A (A p) = p) := by
  grind

/-- Lemma 5 (M×M).  x: right = A left;  y: top = B bottom.  A 3×3 assignment with corner r
forces either AB = BA everywhere, or the set O = {r, A r, B r, A (B r)} is invariant under
A and B.  (All four elements of O satisfy AB x = BA x by hypothesis, so on an invariant O
the maps commute and s i j = A^i (B^j r) is an assignment of every size.) -/
theorem lemma5_mob_mob {α : Type} (A B : α → α)
    (hA : ∀ x y, A x = A y → x = y) (hB : ∀ x y, B x = B y → x = y)
    (fixA : ∀ a b c, a ≠ b → a ≠ c → b ≠ c → A a = a → A b = b → A c = c → ∀ x, A x = x)
    (fixB : ∀ a b c, a ≠ b → a ≠ c → b ≠ c → B a = a → B b = b → B c = c → ∀ x, B x = x)
    (comm3 : ∀ a b c, a ≠ b → a ≠ c → b ≠ c → A (B a) = B (A a) → A (B b) = B (A b) →
      A (B c) = B (A c) → ∀ x, A (B x) = B (A x))
    (r : α)
    (e1 : A (B r) = B (A r))                    -- plaquette at s11 = r
    (e2 : A (B (A r)) = B (A (A r)))            -- plaquette at s21 = A r
    (e3 : A (B (B r)) = B (A (B r)))            -- plaquette at s12 = B r
    (e4 : A (B (A (B r))) = B (A (A (B r)))) :  -- plaquette at s22 = A (B r)
    (∀ x, A (B x) = B (A x)) ∨
    ((A (A r) = r ∨ A (A r) = A r ∨ A (A r) = B r ∨ A (A r) = A (B r)) ∧
     (A (A (B r)) = r ∨ A (A (B r)) = A r ∨ A (A (B r)) = B r ∨ A (A (B r)) = A (B r)) ∧
     (B (B r) = r ∨ B (B r) = A r ∨ B (B r) = B r ∨ B (B r) = A (B r)) ∧
     (B (A (B r)) = r ∨ B (A (B r)) = A r ∨ B (A (B r)) = B r ∨ B (A (B r)) = A (B r))) := by
  by_cases hc : ∀ x, A (B x) = B (A x)
  · exact Or.inl hc
  · right
    -- at most two rays satisfy AB x = BA x; neither map fixes three distinct rays
    have K1 : ∀ a b c, A (B a) = B (A a) → A (B b) = B (A b) → A (B c) = B (A c) →
        a = b ∨ a = c ∨ b = c := by
      intro a b c ha hb hc'
      by_cases h1 : a = b
      · exact Or.inl h1
      by_cases h2 : a = c
      · exact Or.inr (Or.inl h2)
      by_cases h3 : b = c
      · exact Or.inr (Or.inr h3)
      exact absurd (comm3 a b c h1 h2 h3 ha hb hc') hc
    have KB : ∀ a b c, B a = a → B b = b → B c = c → a = b ∨ a = c ∨ b = c := by
      intro a b c ha hb hc'
      by_cases h1 : a = b
      · exact Or.inl h1
      by_cases h2 : a = c
      · exact Or.inr (Or.inl h2)
      by_cases h3 : b = c
      · exact Or.inr (Or.inr h3)
      have hid := fixB a b c h1 h2 h3 ha hb hc'
      exact absurd (fun x => by rw [hid (A x), hid x]) hc
    have KA : ∀ a b c, A a = a → A b = b → A c = c → a = b ∨ a = c ∨ b = c := by
      intro a b c ha hb hc'
      by_cases h1 : a = b
      · exact Or.inl h1
      by_cases h2 : a = c
      · exact Or.inr (Or.inl h2)
      by_cases h3 : b = c
      · exact Or.inr (Or.inr h3)
      have hid := fixA a b c h1 h2 h3 ha hb hc'
      exact absurd (fun x => by rw [hid (B x), hid x]) hc
    have i1 := K1 r (A r) (B r) e1 e2 e3
    have i2 := K1 r (A r) (A (B r)) e1 e2 e4
    have i3 := K1 r (B r) (A (B r)) e1 e3 e4
    have i4 := K1 (A r) (B r) (A (B r)) e2 e3 e4
    have j1 := KB r (A r) (A (A r))
    have j2 := KA r (B r) (B (B r))
    clear fixA fixB comm3 K1 KA KB hc
    grind

/-- Lemma 4 (F in y, two pairs), for an arbitrary horizontal relation Rx.
Vertical bonds: (bottom, top) = (a1, b1) or (a2, b2), a1 ≠ a2, b1 ≠ b2.
An assignment on 3 columns × 4 rows forces one of the periodic certificates:
  uniform on a loop; two loops alternating in x; or a 2-cycle with rows constant / checkerboard. -/
theorem lemma4_finite_two {α : Type} (Rx : α → α → Prop) (a1 b1 a2 b2 : α)
    (ha : a1 ≠ a2) (hb : b1 ≠ b2)
    (s11 s21 s31 s12 s22 s32 s13 s23 s33 s14 s24 s34 : α)
    (v11 : (s11 = a1 ∧ s12 = b1) ∨ (s11 = a2 ∧ s12 = b2))
    (v12 : (s12 = a1 ∧ s13 = b1) ∨ (s12 = a2 ∧ s13 = b2))
    (v13 : (s13 = a1 ∧ s14 = b1) ∨ (s13 = a2 ∧ s14 = b2))
    (v21 : (s21 = a1 ∧ s22 = b1) ∨ (s21 = a2 ∧ s22 = b2))
    (v22 : (s22 = a1 ∧ s23 = b1) ∨ (s22 = a2 ∧ s23 = b2))
    (v23 : (s23 = a1 ∧ s24 = b1) ∨ (s23 = a2 ∧ s24 = b2))
    (v31 : (s31 = a1 ∧ s32 = b1) ∨ (s31 = a2 ∧ s32 = b2))
    (v32 : (s32 = a1 ∧ s33 = b1) ∨ (s32 = a2 ∧ s33 = b2))
    (v33 : (s33 = a1 ∧ s34 = b1) ∨ (s33 = a2 ∧ s34 = b2))
    (h11 : Rx s11 s21) (h21 : Rx s21 s31) (h12 : Rx s12 s22) (h22 : Rx s22 s32)
    (h13 : Rx s13 s23) (h23 : Rx s23 s33) (h14 : Rx s14 s24) (h24 : Rx s24 s34) :
    (a1 = b1 ∧ Rx a1 a1) ∨ (a2 = b2 ∧ Rx a2 a2) ∨
    (a1 = b1 ∧ a2 = b2 ∧ Rx a1 a2 ∧ Rx a2 a1) ∨
    (b1 = a2 ∧ b2 = a1 ∧ ((Rx a1 a1 ∧ Rx a2 a2) ∨ (Rx a1 a2 ∧ Rx a2 a1))) := by
  grind

/-- Lemma 4 (F in y, one pair): three rows already force the loop a = b and (a, a) ∈ Rx. -/
theorem lemma4_finite_one {α : Type} (Rx : α → α → Prop) (a b : α)
    (s11 s21 s12 s22 s13 s23 : α)
    (v11 : s11 = a ∧ s12 = b) (v12 : s12 = a ∧ s13 = b)
    (v21 : s21 = a ∧ s22 = b) (v22 : s22 = a ∧ s23 = b)
    (h1 : Rx s11 s21) : a = b ∧ Rx a a := by
  grind

/-- Lemma 3 (H in y): if every non-top site is forced to a, then (a, a) ∈ Rx. -/
theorem lemma3_half {α : Type} (Rx : α → α → Prop) (a s11 s21 : α)
    (f1 : s11 = a) (f2 : s21 = a) (h : Rx s11 s21) : Rx a a := by
  grind

/-- i-fold iterate: iter f i x = f^i x. -/
def iter {α : Type} (f : α → α) : Nat → α → α
  | 0, a => a
  | n + 1, a => iter f n (f a)

/-- Extension step for Lemma 5: on a set O invariant under A and B on which they commute,
B (A^i x) = A^i (B x); hence s i j = A^i (B^j r) is consistent on every plaquette. -/
theorem lemma5_extend {α : Type} (A B : α → α) (O : α → Prop)
    (hOA : ∀ x, O x → O (A x)) (hc : ∀ x, O x → A (B x) = B (A x)) :
    ∀ i x, O x → O (iter A i x) ∧ B (iter A i x) = iter A i (B x) := by
  intro i
  induction i with
  | zero => intro x hx; exact ⟨hx, rfl⟩
  | succ n ih =>
    intro x hx
    have h := ih (A x) (hOA x hx)
    refine ⟨h.1, ?_⟩
    show B (iter A n (A x)) = iter A n (A (B x))
    rw [h.2, hc x hx]

#print axioms lemma7_cross_cross
#print axioms lemma6_mob_cross
#print axioms lemma5_mob_mob
#print axioms lemma4_finite_two
#print axioms lemma4_finite_one
#print axioms lemma3_half
#print axioms lemma5_extend

/-! ## Periodic boundary conditions: the 3 × 3 torus (rows and columns indexed mod 3)

Each statement says that an assignment on the 3 × 3 torus forces a *uniform* assignment
(a ray z with (z, z) in both relations).  The Möbius×Möbius case needs the existence of
eigenrays and is proved by hand in the note. -/

/-- Torus, C×C: a common ray of {p, q} and {p', q'} is forced (the checkerboard dies). -/
theorem torus_cross_cross {α : Type} (p q p' q' : α)
    (s11 s21 s31 s12 s22 s32 s13 s23 s33 : α)
    (h1 : s11 = p ∨ s21 = q) (h2 : s21 = p ∨ s31 = q) (h3 : s31 = p ∨ s11 = q)
    (h4 : s12 = p ∨ s22 = q) (h5 : s22 = p ∨ s32 = q) (h6 : s32 = p ∨ s12 = q)
    (h7 : s13 = p ∨ s23 = q) (h8 : s23 = p ∨ s33 = q) (h9 : s33 = p ∨ s13 = q)
    (v1 : s11 = p' ∨ s12 = q') (v2 : s12 = p' ∨ s13 = q') (v3 : s13 = p' ∨ s11 = q')
    (v4 : s21 = p' ∨ s22 = q') (v5 : s22 = p' ∨ s23 = q') (v6 : s23 = p' ∨ s21 = q')
    (v7 : s31 = p' ∨ s32 = q') (v8 : s32 = p' ∨ s33 = q') (v9 : s33 = p' ∨ s31 = q') :
    p = p' ∨ p = q' ∨ q = p' ∨ q = q' := by
  grind

/-- Torus, M×C: rows are closed A-orbits of length 3; then A fixes p or A fixes q. -/
theorem torus_mob_cross {α : Type} (A : α → α) (hA : ∀ x y, A x = A y → x = y)
    (p q r1 r2 r3 : α)
    (c1 : A (A (A r1)) = r1) (c2 : A (A (A r2)) = r2) (c3 : A (A (A r3)) = r3)
    (v11 : r1 = p ∨ r2 = q) (v21 : A r1 = p ∨ A r2 = q) (v31 : A (A r1) = p ∨ A (A r2) = q)
    (v12 : r2 = p ∨ r3 = q) (v22 : A r2 = p ∨ A r3 = q) (v32 : A (A r2) = p ∨ A (A r3) = q)
    (v13 : r3 = p ∨ r1 = q) (v23 : A r3 = p ∨ A r1 = q) (v33 : A (A r3) = p ∨ A (A r1) = q) :
    A p = p ∨ A q = q := by
  grind

/-- Torus, F in y (two pairs), arbitrary Rx: a loop z = a_k = b_k with (z, z) ∈ Rx is forced. -/
theorem torus_finite_two {α : Type} (Rx : α → α → Prop) (a1 b1 a2 b2 : α)
    (ha : a1 ≠ a2) (hb : b1 ≠ b2)
    (s11 s21 s31 s12 s22 s32 s13 s23 s33 : α)
    (v11 : (s11 = a1 ∧ s12 = b1) ∨ (s11 = a2 ∧ s12 = b2))
    (v12 : (s12 = a1 ∧ s13 = b1) ∨ (s12 = a2 ∧ s13 = b2))
    (v13 : (s13 = a1 ∧ s11 = b1) ∨ (s13 = a2 ∧ s11 = b2))
    (v21 : (s21 = a1 ∧ s22 = b1) ∨ (s21 = a2 ∧ s22 = b2))
    (v22 : (s22 = a1 ∧ s23 = b1) ∨ (s22 = a2 ∧ s23 = b2))
    (v23 : (s23 = a1 ∧ s21 = b1) ∨ (s23 = a2 ∧ s21 = b2))
    (v31 : (s31 = a1 ∧ s32 = b1) ∨ (s31 = a2 ∧ s32 = b2))
    (v32 : (s32 = a1 ∧ s33 = b1) ∨ (s32 = a2 ∧ s33 = b2))
    (v33 : (s33 = a1 ∧ s31 = b1) ∨ (s33 = a2 ∧ s31 = b2))
    (h11 : Rx s11 s21) (h21 : Rx s21 s31) (h31 : Rx s31 s11) :
    (a1 = b1 ∧ Rx a1 a1) ∨ (a2 = b2 ∧ Rx a2 a2) := by
  grind

#print axioms torus_cross_cross
#print axioms torus_mob_cross
#print axioms torus_finite_two

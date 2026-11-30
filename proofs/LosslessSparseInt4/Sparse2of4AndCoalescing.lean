/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  LosslessSparseInt4.Sparse2of4AndCoalescing
  ==========================================
  Machine-checked formalization of:
    1. `3`-mode `2:4` quad decomposition (`00` `0-Op`, `01` `1-Op` `0x00ED9C84`
       6-entry LUT bijection over all 6 ordered pairs `(i < j)` in `{0,1,2,3}`,
       and `10` `2-Op` `{0,1} + {2,3}` disjoint split with zero `-8` `INT4` nibble overflow).
    2. CDNA 3/4 (`gfx942`/`gfx950`) carry-rippled signed-`INT8` slice coalescing
       (`SMFMAC`, `B = ceil(S/2)` passes) and exact bilinear inner-product + `2:4`
       selector equivalence with RDNA 4 (`gfx1200`/`gfx1201`) `SWMMAC` (`S` mixed-sign
       `INT4`/`UINT4` slices).

  Used by:
    - `LosslessSparseInt4.EntropyAndAmortization`
    - `LosslessSparseInt4.Hadamard64AndResidualPeeling`
    - `LosslessSparseInt4.DirectMatrixCoreAndSuperacc`
    - `LosslessSparseInt4.AxiomAudit` and `LosslessSparseInt4`
    - Certifies `engine/src/codec/{dyadic_bijections, swizzled_matrix_tiles}.rs` and
      `gpu_amd/{rdna4, cdna}/{direct_matrix_core_gemm, dyadic_swar_matrix_core_gemm}.hpp`.

  Calls:
    - `LosslessSparseInt4.DyadicOctaveBijection`
-/

import LosslessSparseInt4.DyadicOctaveBijection

namespace LosslessSparseInt4

/-! ## 1. Hardware `2:4` Selector Semantics & `0x00ED9C84` 6-Entry LUT Bijection -/

/-- A 4-lane contiguous quad along the reduction dimension `K`. -/
abbrev QuadVec := Int × Int × Int × Int

def quadLane (q : QuadVec) : Nat → Int
  | 0 => q.1
  | 1 => q.2.1
  | 2 => q.2.2.1
  | _ => q.2.2.2

/-- Exact dense 4-lane dot product `q_0 x_0 + q_1 x_1 + q_2 x_2 + q_3 x_3`. -/
def denseQuadDot (q x : QuadVec) : Int :=
  q.1 * x.1 + q.2.1 * x.2.1 + q.2.2.1 * x.2.2.1 + q.2.2.2 * x.2.2.2

/-- Low 2-bit lane index `sel[1:0] in {0, 1, 2, 3}` of a 4-bit hardware `2:4` selector. -/
def selIdx0 (sel : BitVec 4) : Nat :=
  sel.toNat &&& 0x3

/-- High 2-bit lane index `sel[3:2] in {0, 1, 2, 3}` of a 4-bit hardware `2:4` selector. -/
def selIdx1 (sel : BitVec 4) : Nat :=
  (sel.toNat >>> 2) &&& 0x3

/-- Canonical strictly ordered `2:4` selector predicate `0 <= idx0 < idx1 < 4`. -/
def isCanonical2of4Sel (sel : BitVec 4) : Bool :=
  decide (selIdx0 sel < selIdx1 sel)

/-- Hardware `2:4` sparse matrix-core quad inner product (`SWMMAC` / `SMFMAC`). -/
def hwSparseQuadDot (w0 w1 : Int) (sel : BitVec 4) (x : QuadVec) : Int :=
  w0 * quadLane x (selIdx0 sel) + w1 * quadLane x (selIdx1 sel)

/-- Register-resident 6-nibble lookup table `0x00ED9C84` (`SPEC.md` §2.3):
    `(0,1)->0x4, (0,2)->0x8, (0,3)->0xC, (1,2)->0x9, (1,3)->0xD, (2,3)->0xE`. -/
def lut00ED9C84 (k : Fin 6) : BitVec 4 :=
  BitVec.ofNat 4 ((0x00ED9C84 >>> (4 * k.val)) &&& 0xF)

/-- Lexicographic enumeration of all `6 = C(4, 2)` strictly ordered lane pairs `(i < j)` in `{0,1,2,3}`. -/
def orderedPairOfFin6 : Fin 6 → Nat × Nat
  | ⟨0, _⟩ => (0, 1)
  | ⟨1, _⟩ => (0, 2)
  | ⟨2, _⟩ => (0, 3)
  | ⟨3, _⟩ => (1, 2)
  | ⟨4, _⟩ => (1, 3)
  | ⟨_, _⟩ => (2, 3)

/-- **`0x00ED9C84` `2:4` Selector LUT Bijection Theorem (`SPEC.md` §2.3):**
    1. Exact nibble table values `0x4, 0x8, 0xC, 0x9, 0xD, 0xE`,
    2. Exact lane-pair decoding `(selIdx0, selIdx1) = orderedPairOfFin6 k`,
    3. Injectivity over `Fin 6`,
    4. Exact surjectivity onto all canonical `BitVec 4` selectors (`idx0 < idx1`) and
       all 6 ordered pairs `0 <= i < j < 4`. -/
theorem lut_00ED9C84_bijection :
    (lut00ED9C84 ⟨0, by omega⟩ = 0x4#4 ∧
     lut00ED9C84 ⟨1, by omega⟩ = 0x8#4 ∧
     lut00ED9C84 ⟨2, by omega⟩ = 0xC#4 ∧
     lut00ED9C84 ⟨3, by omega⟩ = 0x9#4 ∧
     lut00ED9C84 ⟨4, by omega⟩ = 0xD#4 ∧
     lut00ED9C84 ⟨5, by omega⟩ = 0xE#4) ∧
    (∀ k : Fin 6,
      (selIdx0 (lut00ED9C84 k), selIdx1 (lut00ED9C84 k)) = orderedPairOfFin6 k ∧
      isCanonical2of4Sel (lut00ED9C84 k) = true) ∧
    (∀ k1 k2 : Fin 6, lut00ED9C84 k1 = lut00ED9C84 k2 → k1 = k2) ∧
    (∀ sel : BitVec 4, isCanonical2of4Sel sel = true ↔ ∃ k : Fin 6, lut00ED9C84 k = sel) ∧
    (∀ i j : Nat, i < j → j < 4 → ∃ k : Fin 6, orderedPairOfFin6 k = (i, j)) := by
  refine ⟨by decide, by decide, by decide, ?_, ?_⟩
  · have hFin16 : ∀ s : Fin 16,
        (isCanonical2of4Sel (BitVec.ofNat 4 s.val) ==
          decide (∃ k : Fin 6, lut00ED9C84 k = BitVec.ofNat 4 s.val)) = true := by
      decide
    intro sel
    have hEq : BitVec.ofNat 4 sel.toNat = sel := by
      apply BitVec.eq_of_toNat_eq
      simp
    have hInst := beq_iff_eq.mp (hFin16 ⟨sel.toNat, sel.isLt⟩)
    rw [hEq] at hInst
    constructor
    · intro hCan
      rw [hCan] at hInst
      exact of_decide_eq_true hInst.symm
    · intro hEx
      have hd : decide (∃ k : Fin 6, lut00ED9C84 k = sel) = true := decide_eq_true hEx
      rw [hd] at hInst
      exact hInst
  · intro i j hij hj4
    have hiFin : i < 4 := by omega
    have hCheck : ∀ a b : Fin 4,
        (decide (a.val < b.val) ==
          decide (∃ k : Fin 6, orderedPairOfFin6 k = (a.val, b.val))) = true := by
      decide
    have hInst := beq_iff_eq.mp (hCheck ⟨i, hiFin⟩ ⟨j, hj4⟩)
    have hd : decide (i < j) = true := decide_eq_true hij
    rw [hd] at hInst
    exact of_decide_eq_true hInst.symm

/-! ## 2. `3`-Mode `2:4` Quad Decomposition & Zero `-8` Nibble Overflow (`SPEC.md` §2.3) -/

/-- Encoded representation of a 4-lane dyadic octave-sliced quad:
    * `mode00` (`0-Op`): `nnz = 0`, `0` selector bits, `0` payload nibbles,
    * `mode01` (`1-Op`): `1 <= nnz <= 2`, `1` canonical `4`-bit selector from `0x00ED9C84`, `2` values,
    * `mode10` (`2-Op`): `nnz in {3, 4}`, implicit `{0,1}` (`0x4`) + `{2,3}` (`0xE`), `4` values. -/
inductive Quad3Mode where
  | mode00 : Quad3Mode
  | mode01 : BitVec 4 → Int → Int → Quad3Mode
  | mode10 : Int → Int → Int → Int → Quad3Mode
  deriving DecidableEq, Repr

/-- Count of non-zero lanes (`0..4`) in a quad. -/
def quadNnz (q : QuadVec) : Nat :=
  (if q.1 == 0 then 0 else 1) +
  (if q.2.1 == 0 then 0 else 1) +
  (if q.2.2.1 == 0 then 0 else 1) +
  (if q.2.2.2 == 0 then 0 else 1)

/-- Canonical `3`-mode `2:4` quad encoder (`SPEC.md` §2.3). -/
def encodeQuad3Mode (q : QuadVec) : Quad3Mode :=
  let (q0, q1, q2, q3) := q
  if q0 == 0 && q1 == 0 && q2 == 0 && q3 == 0 then
    .mode00
  else if q2 == 0 && q3 == 0 then
    .mode01 (lut00ED9C84 ⟨0, by omega⟩) q0 q1
  else if q1 == 0 && q3 == 0 then
    .mode01 (lut00ED9C84 ⟨1, by omega⟩) q0 q2
  else if q1 == 0 && q2 == 0 then
    .mode01 (lut00ED9C84 ⟨2, by omega⟩) q0 q3
  else if q0 == 0 && q3 == 0 then
    .mode01 (lut00ED9C84 ⟨3, by omega⟩) q1 q2
  else if q0 == 0 && q2 == 0 then
    .mode01 (lut00ED9C84 ⟨4, by omega⟩) q1 q3
  else if q0 == 0 && q1 == 0 then
    .mode01 (lut00ED9C84 ⟨5, by omega⟩) q2 q3
  else
    .mode10 q0 q1 q2 q3

/-- Hardware `2:4` sparse matrix-core execution of a `Quad3Mode` record against activations `x`. -/
def evalQuad3Mode (m : Quad3Mode) (x : QuadVec) : Int :=
  match m with
  | .mode00 => 0
  | .mode01 sel w0 w1 => hwSparseQuadDot w0 w1 sel x
  | .mode10 w0 w1 w2 w3 =>
    hwSparseQuadDot w0 w1 0x4#4 x + hwSparseQuadDot w2 w3 0xE#4 x

/-- Predicate asserting that every emitted payload lane in `Quad3Mode` stays within `[lo, hi]`. -/
def quad3ModePayloadInRange (lo hi : Int) : Quad3Mode → Prop
  | .mode00 => True
  | .mode01 _ w0 w1 => (lo ≤ w0 ∧ w0 ≤ hi) ∧ (lo ≤ w1 ∧ w1 ≤ hi)
  | .mode10 w0 w1 w2 w3 =>
    (lo ≤ w0 ∧ w0 ≤ hi) ∧ (lo ≤ w1 ∧ w1 ≤ hi) ∧
    (lo ≤ w2 ∧ w2 ≤ hi) ∧ (lo ≤ w3 ∧ w3 ≤ hi)

/-- **`3`-Mode `2:4` Quad Decomposition & Zero `-8` Nibble Overflow Theorem (`SPEC.md` §2.3):**
    1. Exact bilinear dot-product identity `evalQuad3Mode (encodeQuad3Mode q) x = denseQuadDot q x`,
    2. Exact mode dispatch (`nnz = 0 <-> mode00`, `1 <= nnz <= 2 <-> mode01`, `3 <= nnz <= 4 <-> mode10`),
    3. Zero `-8` signed-nibble / unsigned-nibble overflow: if `q_l in [-8, +7]` (including `-8`!) or
       `q_l in [0, 15]`, every emitted `2:4` operand stays inside `[-8, +7]` / `[0, 15]` verbatim. -/
theorem quad_3mode_2of4_decomposition_exact (q x : QuadVec) :
    evalQuad3Mode (encodeQuad3Mode q) x = denseQuadDot q x ∧
    (quadNnz q = 0 ↔ encodeQuad3Mode q = .mode00) ∧
    ((1 ≤ quadNnz q ∧ quadNnz q ≤ 2) ↔
      ∃ (k : Fin 6) (w0 w1 : Int), encodeQuad3Mode q = .mode01 (lut00ED9C84 k) w0 w1) ∧
    ((3 ≤ quadNnz q ∧ quadNnz q ≤ 4) ↔
      encodeQuad3Mode q = .mode10 q.1 q.2.1 q.2.2.1 q.2.2.2) ∧
    (∀ lo hi : Int,
      (lo ≤ q.1 ∧ q.1 ≤ hi) → (lo ≤ q.2.1 ∧ q.2.1 ≤ hi) →
      (lo ≤ q.2.2.1 ∧ q.2.2.1 ≤ hi) → (lo ≤ q.2.2.2 ∧ q.2.2.2 ≤ hi) →
      quad3ModePayloadInRange lo hi (encodeQuad3Mode q)) := by
  rcases q with ⟨q0, q1, q2, q3⟩
  rcases x with ⟨x0, x1, x2, x3⟩
  have hSel0 : ∀ h, selIdx0 (lut00ED9C84 ⟨0, h⟩) = 0 ∧ selIdx1 (lut00ED9C84 ⟨0, h⟩) = 1 :=
    fun _ => (by decide : selIdx0 (lut00ED9C84 ⟨0, by decide⟩) = 0 ∧ selIdx1 (lut00ED9C84 ⟨0, by decide⟩) = 1)
  have hSel1 : ∀ h, selIdx0 (lut00ED9C84 ⟨1, h⟩) = 0 ∧ selIdx1 (lut00ED9C84 ⟨1, h⟩) = 2 :=
    fun _ => (by decide : selIdx0 (lut00ED9C84 ⟨1, by decide⟩) = 0 ∧ selIdx1 (lut00ED9C84 ⟨1, by decide⟩) = 2)
  have hSel2 : ∀ h, selIdx0 (lut00ED9C84 ⟨2, h⟩) = 0 ∧ selIdx1 (lut00ED9C84 ⟨2, h⟩) = 3 :=
    fun _ => (by decide : selIdx0 (lut00ED9C84 ⟨2, by decide⟩) = 0 ∧ selIdx1 (lut00ED9C84 ⟨2, by decide⟩) = 3)
  have hSel3 : ∀ h, selIdx0 (lut00ED9C84 ⟨3, h⟩) = 1 ∧ selIdx1 (lut00ED9C84 ⟨3, h⟩) = 2 :=
    fun _ => (by decide : selIdx0 (lut00ED9C84 ⟨3, by decide⟩) = 1 ∧ selIdx1 (lut00ED9C84 ⟨3, by decide⟩) = 2)
  have hSel4 : ∀ h, selIdx0 (lut00ED9C84 ⟨4, h⟩) = 1 ∧ selIdx1 (lut00ED9C84 ⟨4, h⟩) = 3 :=
    fun _ => (by decide : selIdx0 (lut00ED9C84 ⟨4, by decide⟩) = 1 ∧ selIdx1 (lut00ED9C84 ⟨4, by decide⟩) = 3)
  have hSel5 : ∀ h, selIdx0 (lut00ED9C84 ⟨5, h⟩) = 2 ∧ selIdx1 (lut00ED9C84 ⟨5, h⟩) = 3 :=
    fun _ => (by decide : selIdx0 (lut00ED9C84 ⟨5, by decide⟩) = 2 ∧ selIdx1 (lut00ED9C84 ⟨5, by decide⟩) = 3)
  have h4 : selIdx0 0x4#4 = 0 ∧ selIdx1 0x4#4 = 1 := by decide
  have hE : selIdx0 0xE#4 = 2 ∧ selIdx1 0xE#4 = 3 := by decide
  have hIfT : ∀ {α : Type} (a b : α), (if true = true then a else b) = a := fun _ _ => rfl
  have hIfF : ∀ {α : Type} (a b : α), (if false = true then a else b) = b := fun _ _ => rfl
  unfold encodeQuad3Mode quadNnz denseQuadDot
  dsimp only []
  have hb : ∀ z : Int, (z == 0) = decide (z = 0) := by
    intro z; cases h : (z == 0) <;> simp_all
  simp only [hb]
  by_cases hq0 : q0 = 0 <;> by_cases hq1 : q1 = 0 <;> by_cases hq2 : q2 = 0 <;> by_cases hq3 : q3 = 0
  all_goals
    (try rw [decide_eq_true hq0, hq0])
    (try rw [decide_eq_false hq0])
    (try rw [decide_eq_true hq1, hq1])
    (try rw [decide_eq_false hq1])
    (try rw [decide_eq_true hq2, hq2])
    (try rw [decide_eq_false hq2])
    (try rw [decide_eq_true hq3, hq3])
    (try rw [decide_eq_false hq3])
    dsimp only [Bool.and]
    repeat (first | rw [hIfT] | rw [hIfF])
  · refine ⟨?_, by simp, ?_, by simp, ?_⟩
    · simp [evalQuad3Mode]
    · constructor
      · intro h; omega
      · rintro ⟨k, w0, w1, hEq⟩; cases hEq
    · intros; trivial
  · refine ⟨?_, by simp, ?_, by simp, ?_⟩
    · simp only [evalQuad3Mode, hwSparseQuadDot]; rw [(hSel2 _).1, (hSel2 _).2]; simp only [quadLane]; omega
    · exact ⟨fun _ => ⟨⟨2, by omega⟩, 0, q3, rfl⟩, fun _ => by omega⟩
    · intro lo hi h0 _ _ h3; exact ⟨h0, h3⟩
  · refine ⟨?_, by simp, ?_, by simp, ?_⟩
    · simp only [evalQuad3Mode, hwSparseQuadDot]; rw [(hSel1 _).1, (hSel1 _).2]; simp only [quadLane]; omega
    · exact ⟨fun _ => ⟨⟨1, by omega⟩, 0, q2, rfl⟩, fun _ => by omega⟩
    · intro lo hi h0 _ h2 _; exact ⟨h0, h2⟩
  · refine ⟨?_, by simp, ?_, by simp, ?_⟩
    · simp only [evalQuad3Mode, hwSparseQuadDot]; rw [(hSel5 _).1, (hSel5 _).2]; simp only [quadLane]; omega
    · exact ⟨fun _ => ⟨⟨5, by omega⟩, q2, q3, rfl⟩, fun _ => by omega⟩
    · intro lo hi _ _ h2 h3; exact ⟨h2, h3⟩
  · refine ⟨?_, by simp, ?_, by simp, ?_⟩
    · simp only [evalQuad3Mode, hwSparseQuadDot]; rw [(hSel0 _).1, (hSel0 _).2]; simp only [quadLane]; omega
    · exact ⟨fun _ => ⟨⟨0, by omega⟩, 0, q1, rfl⟩, fun _ => by omega⟩
    · intro lo hi h0 h1 _ _; exact ⟨h0, h1⟩
  · refine ⟨?_, by simp, ?_, by simp, ?_⟩
    · simp only [evalQuad3Mode, hwSparseQuadDot]; rw [(hSel4 _).1, (hSel4 _).2]; simp only [quadLane]; omega
    · exact ⟨fun _ => ⟨⟨4, by omega⟩, q1, q3, rfl⟩, fun _ => by omega⟩
    · intro lo hi _ h1 _ h3; exact ⟨h1, h3⟩
  · refine ⟨?_, by simp, ?_, by simp, ?_⟩
    · simp only [evalQuad3Mode, hwSparseQuadDot]; rw [(hSel3 _).1, (hSel3 _).2]; simp only [quadLane]; omega
    · exact ⟨fun _ => ⟨⟨3, by omega⟩, q1, q2, rfl⟩, fun _ => by omega⟩
    · intro lo hi _ h1 h2 _; exact ⟨h1, h2⟩
  · refine ⟨?_, by simp, ?_, by simp, ?_⟩
    · simp only [evalQuad3Mode, hwSparseQuadDot]; rw [h4.1, h4.2, hE.1, hE.2]; simp only [quadLane]; omega
    · constructor
      · intro h; omega
      · rintro ⟨k, w0, w1, hEq⟩; cases hEq
    · intro lo hi h0 h1 h2 h3; exact ⟨h0, h1, h2, h3⟩
  · refine ⟨?_, by simp, ?_, by simp, ?_⟩
    · simp only [evalQuad3Mode, hwSparseQuadDot]; rw [(hSel0 _).1, (hSel0 _).2]; simp only [quadLane]; omega
    · exact ⟨fun _ => ⟨⟨0, by omega⟩, q0, 0, rfl⟩, fun _ => by omega⟩
    · intro lo hi h0 h1 _ _; exact ⟨h0, h1⟩
  · refine ⟨?_, by simp, ?_, by simp, ?_⟩
    · simp only [evalQuad3Mode, hwSparseQuadDot]; rw [(hSel2 _).1, (hSel2 _).2]; simp only [quadLane]; omega
    · exact ⟨fun _ => ⟨⟨2, by omega⟩, q0, q3, rfl⟩, fun _ => by omega⟩
    · intro lo hi h0 _ _ h3; exact ⟨h0, h3⟩
  · refine ⟨?_, by simp, ?_, by simp, ?_⟩
    · simp only [evalQuad3Mode, hwSparseQuadDot]; rw [(hSel1 _).1, (hSel1 _).2]; simp only [quadLane]; omega
    · exact ⟨fun _ => ⟨⟨1, by omega⟩, q0, q2, rfl⟩, fun _ => by omega⟩
    · intro lo hi h0 _ h2 _; exact ⟨h0, h2⟩
  · refine ⟨?_, by simp, ?_, by simp, ?_⟩
    · simp only [evalQuad3Mode, hwSparseQuadDot]; rw [h4.1, h4.2, hE.1, hE.2]; simp only [quadLane]; omega
    · constructor
      · intro h; omega
      · rintro ⟨k, w0, w1, hEq⟩; cases hEq
    · intro lo hi h0 h1 h2 h3; exact ⟨h0, h1, h2, h3⟩
  · refine ⟨?_, by simp, ?_, by simp, ?_⟩
    · simp only [evalQuad3Mode, hwSparseQuadDot]; rw [(hSel0 _).1, (hSel0 _).2]; simp only [quadLane]; omega
    · exact ⟨fun _ => ⟨⟨0, by omega⟩, q0, q1, rfl⟩, fun _ => by omega⟩
    · intro lo hi h0 h1 _ _; exact ⟨h0, h1⟩
  · refine ⟨?_, by simp, ?_, by simp, ?_⟩
    · simp only [evalQuad3Mode, hwSparseQuadDot]; rw [h4.1, h4.2, hE.1, hE.2]; simp only [quadLane]; omega
    · constructor
      · intro h; omega
      · rintro ⟨k, w0, w1, hEq⟩; cases hEq
    · intro lo hi h0 h1 h2 h3; exact ⟨h0, h1, h2, h3⟩
  · refine ⟨?_, by simp, ?_, by simp, ?_⟩
    · simp only [evalQuad3Mode, hwSparseQuadDot]; rw [h4.1, h4.2, hE.1, hE.2]; simp only [quadLane]; omega
    · constructor
      · intro h; omega
      · rintro ⟨k, w0, w1, hEq⟩; cases hEq
    · intro lo hi h0 h1 h2 h3; exact ⟨h0, h1, h2, h3⟩
  · refine ⟨?_, by simp, ?_, by simp, ?_⟩
    · simp only [evalQuad3Mode, hwSparseQuadDot]; rw [h4.1, h4.2, hE.1, hE.2]; simp only [quadLane]; omega
    · constructor
      · intro h; omega
      · rintro ⟨k, w0, w1, hEq⟩; cases hEq
    · intro lo hi h0 h1 h2 h3; exact ⟨h0, h1, h2, h3⟩

/-! ## 3. CDNA 3/4 (`gfx942`/`gfx950`) Carry-Rippled Signed-`INT8` Slice Coalescing (`SMFMAC`) -/

/-- Signed 8-bit two's-complement extension `sign_extend_i8(b)` (`[-128, +127]`). -/
def sext8Byte (b : Nat) : Int :=
  if b < 128 then (b : Int) else (b : Int) - 256

/-- Carry-rippled signed-`INT8` slice `0` (`sign_extend_i8(Q & 0xFF)`). -/
def coalesceByte0 (Q : Int) : Int :=
  sext8Byte (Q % 256).toNat

/-- Carry-rippled next state `(Q >>_arith 8) + ((Q >> 7) & 1)` (`SPEC.md` §2.5). -/
def coalesceNextQ (Q : Int) : Int :=
  let lowByte := (Q % 256).toNat
  (Q / 256) + ((((lowByte >>> 7) &&& 1) : Nat) : Int)

/-- `q`-th carry-rippled signed-`INT8` byte slice (`0 <= q < B`). -/
def coalesceSlice : Int → Nat → Int
  | Q, 0 => coalesceByte0 Q
  | Q, q + 1 => coalesceSlice (coalesceNextQ Q) q

/-- Base-`256` place-value sum `\sum_{q=0}^{B-1} c(q) * 256^q`. -/
def bytePlaceSum : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | B + 1, c => bytePlaceSum B c + c B * ((256 ^ B : Nat) : Int)

/-- Geometric series `\sum_{q=0}^{B-1} 256^q = (256^B - 1) / 255`. -/
def geom256 : Nat → Nat
  | 0 => 0
  | B + 1 => 1 + 256 * geom256 B

/-- Coalesced `INT8` pass count `B = ceil(S / 2)`. -/
def ceilHalf (S : Nat) : Nat :=
  (S + 1) / 2

theorem bytePlaceSum_shift (B : Nat) (c : Nat → Int) :
    bytePlaceSum (B + 1) c = c 0 + 256 * bytePlaceSum B (fun q => c (q + 1)) := by
  induction B with
  | zero =>
    simp [bytePlaceSum]
  | succ B ih =>
    calc
      bytePlaceSum (B + 2) c
        = bytePlaceSum (B + 1) c + c (B + 1) * ((256 ^ (B + 1) : Nat) : Int) := rfl
      _ = (c 0 + 256 * bytePlaceSum B (fun q => c (q + 1))) +
            c (B + 1) * (((256 ^ B * 256 : Nat)) : Int) := by
            rw [ih, Nat.pow_succ]
      _ = c 0 + 256 * (bytePlaceSum B (fun q => c (q + 1)) +
            c (B + 1) * ((256 ^ B : Nat) : Int)) := by
            have h256 : ((256 : Nat) : Int) = 256 := rfl
            rw [Int.natCast_mul, h256, ← Int.mul_assoc,
                Int.mul_comm (c (B + 1) * ((256 ^ B : Nat) : Int)) (256 : Int)]
            omega
      _ = c 0 + 256 * bytePlaceSum (B + 1) (fun q => c (q + 1)) := rfl

theorem coalesce_step_exact (Q : Int) :
    -128 ≤ coalesceByte0 Q ∧ coalesceByte0 Q ≤ 127 ∧
    coalesceByte0 Q + 256 * coalesceNextQ Q = Q ∧
    (Q = 0 ↔ (coalesceByte0 Q = 0 ∧ coalesceNextQ Q = 0)) := by
  unfold coalesceByte0 coalesceNextQ sext8Byte
  have hModNonNeg : 0 ≤ Q % 256 := Int.emod_nonneg Q (by omega)
  have hModLt : Q % 256 < 256 := Int.emod_lt_of_pos Q (by omega)
  have hDivMod : 256 * (Q / 256) + Q % 256 = Q := by
    rw [Int.mul_comm]; exact Int.ediv_mul_add_emod Q 256
  let b := (Q % 256).toNat
  have hbLt : b < 256 := by dsimp [b]; omega
  have hbCast : (b : Int) = Q % 256 := Int.toNat_of_nonneg hModNonNeg
  have hBit7 : ((b >>> 7) &&& 1) = (if b < 128 then 0 else 1) := by
    have hTwo1 : (1 : Nat) = 2 ^ 1 - 1 := rfl
    rw [Nat.shiftRight_eq_div_pow, hTwo1, Nat.and_two_pow_sub_one_eq_mod]
    split <;> omega
  change -128 ≤ (if b < 128 then (b : Int) else (b : Int) - 256) ∧
    (if b < 128 then (b : Int) else (b : Int) - 256) ≤ 127 ∧
    (if b < 128 then (b : Int) else (b : Int) - 256) +
      256 * (Q / 256 + ((((b >>> 7) &&& 1) : Nat) : Int)) = Q ∧
    (Q = 0 ↔ ((if b < 128 then (b : Int) else (b : Int) - 256) = 0 ∧
      Q / 256 + ((((b >>> 7) &&& 1) : Nat) : Int) = 0))
  rw [hBit7]
  by_cases hLt128 : b < 128
  · simp only [hLt128, ↓reduceIte]
    omega
  · simp only [hLt128, ↓reduceIte]
    omega

/-- **Carry-Rippled Signed-`INT8` Coalescing Soundness & Sparsity Invariance (`SPEC.md` §2.5):**
    For all `B >= 1` and all `Q in [-128 * geom256 B, +127 * geom256 B]`:
    1. Every slice `c_q = coalesceSlice Q q` (`q < B`) lies in `[-128, +127]`,
    2. Exact place-value identity `\sum_{q=0}^{B-1} c_q * 256^q = Q`,
    3. Exact zero alignment `Q = 0 <-> ∀ q < B, c_q = 0` (`2:4` sparse selector invariance!),
    4. Every one of the 5 standard `8`..`32`-bit floating-point formats (`FP8` `E5M2`, `FP8` `E4M3`,
       `BF16`, `FP16`, `FP32`) satisfies `maxOctaveAbsQ fmt <= 127 * geom256 (ceil(S/2))`. -/
theorem cdna_int8_carry_rippled_coalescing_exact :
    (∀ (B : Nat) (Q : Int), 1 ≤ B →
      -128 * (geom256 B : Int) ≤ Q → Q ≤ 127 * (geom256 B : Int) →
      (∀ q, q < B → -128 ≤ coalesceSlice Q q ∧ coalesceSlice Q q ≤ 127) ∧
      bytePlaceSum B (coalesceSlice Q) = Q ∧
      (Q = 0 ↔ ∀ q, q < B → coalesceSlice Q q = 0)) ∧
    (ceilHalf fmtF8E5M2.sliceCount = 1 ∧ maxOctaveAbsQ fmtF8E5M2 ≤ 127 * geom256 1 ∧
     ceilHalf fmtF8E4M3.sliceCount = 1 ∧ maxOctaveAbsQ fmtF8E4M3 ≤ 127 * geom256 1 ∧
     ceilHalf fmtBF16.sliceCount = 2 ∧ maxOctaveAbsQ fmtBF16 ≤ 127 * geom256 2 ∧
     ceilHalf fmtF16.sliceCount = 2 ∧ maxOctaveAbsQ fmtF16 ≤ 127 * geom256 2 ∧
     ceilHalf fmtF32.sliceCount = 4 ∧ maxOctaveAbsQ fmtF32 ≤ 127 * geom256 4) := by
  refine ⟨?_, ?_⟩
  · intro B
    induction B with
    | zero => intros _ hB; omega
    | succ B' ih =>
      intro Q _ hLo hHi
      have hStep := coalesce_step_exact Q
      rcases hStep with ⟨hc0Lo, hc0Hi, hDecomp, hZeroStep⟩
      cases B' with
      | zero =>
        have hg1 : (geom256 1 : Int) = 1 := rfl
        rw [hg1] at hLo hHi
        have hNext0 : coalesceNextQ Q = 0 := by omega
        refine ⟨?_, ?_, ?_⟩
        · intro q hq
          have hq0 : q = 0 := by omega
          subst hq0; exact ⟨hc0Lo, hc0Hi⟩
        · simp [bytePlaceSum, coalesceSlice]; omega
        · constructor
          · intro hQ0 q hq
            have hq0 : q = 0 := by omega
            subst hq0; exact (hZeroStep.mp hQ0).1
          · intro hAll
            have hc0 : coalesceByte0 Q = 0 := hAll 0 (by omega)
            omega
      | succ B'' =>
        let G : Int := (geom256 (B'' + 1) : Int)
        have hgSucc : (geom256 (B'' + 2) : Int) = 1 + 256 * G := by
          unfold geom256; dsimp [G]
        rw [hgSucc] at hLo hHi
        have hNextLo : -128 * G ≤ coalesceNextQ Q := by omega
        have hNextHi : coalesceNextQ Q ≤ 127 * G := by omega
        have hSub := ih (coalesceNextQ Q) (by omega) hNextLo hNextHi
        refine ⟨?_, ?_, ?_⟩
        · intro q hq
          cases q with
          | zero => exact ⟨hc0Lo, hc0Hi⟩
          | succ q' => exact hSub.1 q' (by omega)
        · rw [bytePlaceSum_shift]
          change coalesceByte0 Q + 256 * bytePlaceSum (B'' + 1) (coalesceSlice (coalesceNextQ Q)) = Q
          rw [hSub.2.1]
          exact hDecomp
        · constructor
          · intro hQ0 q hq
            rcases hZeroStep.mp hQ0 with ⟨hc0, hNext0⟩
            cases q with
            | zero => exact hc0
            | succ q' => exact (hSub.2.2.mp hNext0) q' (by omega)
          · intro hAll
            have hc0 : coalesceByte0 Q = 0 := hAll 0 (by omega)
            have hNext0 : coalesceNextQ Q = 0 :=
              hSub.2.2.mpr (fun q' hq' => hAll (q' + 1) (by omega))
            exact hZeroStep.mpr ⟨hc0, hNext0⟩
  · simp [ceilHalf, geom256, maxOctaveAbsQ,
          fmtF8E5M2, fmtF8E4M3, fmtBF16, fmtF16, fmtF32]

/-! ## 4. RDNA 4 `SWMMAC` (`S` `IU4` Slices) == CDNA 3/4 `SMFMAC` (`ceil(S/2)` `INT8` Slices) -/

/-- Extract a 4-lane quad of unsigned lower nibble `r` across `q = (Q0, Q1, Q2, Q3)`. -/
def quadLowNibbleSlice (S r : Nat) (q : QuadVec) : QuadVec :=
  ((lowUnsignedNibble S q.1 r : Int),
   (lowUnsignedNibble S q.2.1 r : Int),
   (lowUnsignedNibble S q.2.2.1 r : Int),
   (lowUnsignedNibble S q.2.2.2 r : Int))

/-- Extract a 4-lane quad of top signed nibble `s_{S-1}` across `q = (Q0, Q1, Q2, Q3)`. -/
def quadTopSignedSlice (S : Nat) (q : QuadVec) : QuadVec :=
  (topSignedNibble S q.1,
   topSignedNibble S q.2.1,
   topSignedNibble S q.2.2.1,
   topSignedNibble S q.2.2.2)

/-- Extract a 4-lane quad of carry-rippled signed-`INT8` slice `k` across `q = (Q0, Q1, Q2, Q3)`. -/
def quadCoalescedByteSlice (k : Nat) (q : QuadVec) : QuadVec :=
  (coalesceSlice q.1 k,
   coalesceSlice q.2.1 k,
   coalesceSlice q.2.2.1 k,
   coalesceSlice q.2.2.2 k)

/-- Weighted lower-nibble `3`-mode sparse `SWMMAC` quad accumulator over slices `0 ..< n`. -/
def swmmacLowQuadAccum (S : Nat) : Nat → QuadVec → QuadVec → Int
  | 0, _, _ => 0
  | n + 1, q, x =>
    swmmacLowQuadAccum S n q x +
      evalQuad3Mode (encodeQuad3Mode (quadLowNibbleSlice S n q)) x * ((16 ^ n : Nat) : Int)

/-- Full RDNA 4 `SWMMAC` `S`-slice mixed-sign `3`-mode `2:4` sparse quad inner product. -/
def rdna4SwmmacQuadEval (S : Nat) (q x : QuadVec) : Int :=
  evalQuad3Mode (encodeQuad3Mode (quadTopSignedSlice S q)) x * ((16 ^ (S - 1) : Nat) : Int) +
    swmmacLowQuadAccum S (S - 1) q x

/-- Full CDNA 3/4 `SMFMAC` `B = ceil(S/2)`-slice carry-rippled `INT8` `3`-mode `2:4` sparse quad inner product. -/
def cdnaSmfmacQuadEval : Nat → QuadVec → QuadVec → Int
  | 0, _, _ => 0
  | B + 1, q, x =>
    cdnaSmfmacQuadEval B q x +
      evalQuad3Mode (encodeQuad3Mode (quadCoalescedByteSlice B q)) x * ((256 ^ B : Nat) : Int)

theorem swmmacLowQuadAccum_eq_dense (S n : Nat) (q x : QuadVec) :
    swmmacLowQuadAccum S n q x =
      (lowNibblePlaceSum n (lowUnsignedNibble S q.1) : Int) * x.1 +
      (lowNibblePlaceSum n (lowUnsignedNibble S q.2.1) : Int) * x.2.1 +
      (lowNibblePlaceSum n (lowUnsignedNibble S q.2.2.1) : Int) * x.2.2.1 +
      (lowNibblePlaceSum n (lowUnsignedNibble S q.2.2.2) : Int) * x.2.2.2 := by
  induction n with
  | zero =>
    simp [swmmacLowQuadAccum, lowNibblePlaceSum]
  | succ n ih =>
    unfold swmmacLowQuadAccum lowNibblePlaceSum
    rw [ih, (quad_3mode_2of4_decomposition_exact (quadLowNibbleSlice S n q) x).1]
    unfold denseQuadDot quadLowNibbleSlice
    simp only [Int.natCast_add, Int.natCast_mul, Int.add_mul]
    have hAssoc : ∀ (a b c : Int), (a * b) * c = (a * c) * b := by
      intro a b c
      rw [Int.mul_assoc, Int.mul_comm b c, ← Int.mul_assoc]
    rw [hAssoc (lowUnsignedNibble S q.1 n : Int) ((16 ^ n : Nat) : Int) x.1,
        hAssoc (lowUnsignedNibble S q.2.1 n : Int) ((16 ^ n : Nat) : Int) x.2.1,
        hAssoc (lowUnsignedNibble S q.2.2.1 n : Int) ((16 ^ n : Nat) : Int) x.2.2.1,
        hAssoc (lowUnsignedNibble S q.2.2.2 n : Int) ((16 ^ n : Nat) : Int) x.2.2.2]
    omega

theorem cdnaSmfmacQuadEval_eq_bytePlaceSum (B : Nat) (q x : QuadVec) :
    cdnaSmfmacQuadEval B q x =
      bytePlaceSum B (coalesceSlice q.1) * x.1 +
      bytePlaceSum B (coalesceSlice q.2.1) * x.2.1 +
      bytePlaceSum B (coalesceSlice q.2.2.1) * x.2.2.1 +
      bytePlaceSum B (coalesceSlice q.2.2.2) * x.2.2.2 := by
  induction B with
  | zero =>
    simp [cdnaSmfmacQuadEval, bytePlaceSum]
  | succ B ih =>
    unfold cdnaSmfmacQuadEval bytePlaceSum
    rw [ih, (quad_3mode_2of4_decomposition_exact (quadCoalescedByteSlice B q) x).1]
    unfold denseQuadDot quadCoalescedByteSlice
    simp only [Int.add_mul]
    have hAssoc : ∀ (a b c : Int), (a * b) * c = (a * c) * b := by
      intro a b c
      rw [Int.mul_assoc, Int.mul_comm b c, ← Int.mul_assoc]
    rw [hAssoc (coalesceSlice q.1 B) ((256 ^ B : Nat) : Int) x.1,
        hAssoc (coalesceSlice q.2.1 B) ((256 ^ B : Nat) : Int) x.2.1,
        hAssoc (coalesceSlice q.2.2.1 B) ((256 ^ B : Nat) : Int) x.2.2.1,
        hAssoc (coalesceSlice q.2.2.2 B) ((256 ^ B : Nat) : Int) x.2.2.2]
    omega

/-- **Master Architecture Equivalence (`RDNA 4 SWMMAC == CDNA 3/4 SMFMAC == Exact Quad Dot`):**
    Whenever each lane `Q_l` of quad `q = (Q_0, Q_1, Q_2, Q_3)` lies in the intersection of the
    `S`-nibble range `[-2^(4S-1), 2^(4S-1) - 1]` and the `B = ceil(S/2)` carry-rippled `INT8`
    range `[-128 * geom256 B, +127 * geom256 B]` (which holds for ALL normal & zero dyadic-octave
    weights across `FP8` `E5M2`, `FP8` `E4M3`, `BF16`, `FP16`, and `FP32`!), RDNA 4 `SWMMAC` (`S` `INT4`/`UINT4`
    slices) and CDNA 3/4 `SMFMAC` (`ceil(S/2)` `INT8` slices) produce the **bit-identical**
    exact inner product `denseQuadDot q x` for ALL integer activations `x`. -/
theorem rdna4_swmmac_eq_cdna_smfmac_quad_dot
    (S : Nat) (hS : 1 ≤ S) (q x : QuadVec)
    (hNib0 : -((2 ^ (4 * S - 1) : Nat) : Int) ≤ q.1 ∧ q.1 ≤ ((2 ^ (4 * S - 1) : Nat) : Int) - 1)
    (hNib1 : -((2 ^ (4 * S - 1) : Nat) : Int) ≤ q.2.1 ∧ q.2.1 ≤ ((2 ^ (4 * S - 1) : Nat) : Int) - 1)
    (hNib2 : -((2 ^ (4 * S - 1) : Nat) : Int) ≤ q.2.2.1 ∧ q.2.2.1 ≤ ((2 ^ (4 * S - 1) : Nat) : Int) - 1)
    (hNib3 : -((2 ^ (4 * S - 1) : Nat) : Int) ≤ q.2.2.2 ∧ q.2.2.2 ≤ ((2 ^ (4 * S - 1) : Nat) : Int) - 1)
    (hByte0 : -128 * (geom256 (ceilHalf S) : Int) ≤ q.1 ∧ q.1 ≤ 127 * (geom256 (ceilHalf S) : Int))
    (hByte1 : -128 * (geom256 (ceilHalf S) : Int) ≤ q.2.1 ∧ q.2.1 ≤ 127 * (geom256 (ceilHalf S) : Int))
    (hByte2 : -128 * (geom256 (ceilHalf S) : Int) ≤ q.2.2.1 ∧ q.2.2.1 ≤ 127 * (geom256 (ceilHalf S) : Int))
    (hByte3 : -128 * (geom256 (ceilHalf S) : Int) ≤ q.2.2.2 ∧ q.2.2.2 ≤ 127 * (geom256 (ceilHalf S) : Int)) :
    rdna4SwmmacQuadEval S q x = denseQuadDot q x ∧
    cdnaSmfmacQuadEval (ceilHalf S) q x = denseQuadDot q x ∧
    rdna4SwmmacQuadEval S q x = cdnaSmfmacQuadEval (ceilHalf S) q x := by
  have hNibThm := (nibble_slice_soundness_and_zero_alignment S hS).1
  have hRec0 := (hNibThm q.1 hNib0.1 hNib0.2).2.2.2
  have hRec1 := (hNibThm q.2.1 hNib1.1 hNib1.2).2.2.2
  have hRec2 := (hNibThm q.2.2.1 hNib2.1 hNib2.2).2.2.2
  have hRec3 := (hNibThm q.2.2.2 hNib3.1 hNib3.2).2.2.2
  have hSwmmac : rdna4SwmmacQuadEval S q x = denseQuadDot q x := by
    unfold rdna4SwmmacQuadEval
    rw [(quad_3mode_2of4_decomposition_exact (quadTopSignedSlice S q) x).1,
        swmmacLowQuadAccum_eq_dense]
    unfold denseQuadDot quadTopSignedSlice
    let M : Int := ((16 ^ (S - 1) : Nat) : Int)
    have hAssoc : ∀ (a c : Int), (a * c) * M = (a * M) * c := by
      intro a c
      rw [Int.mul_assoc, Int.mul_comm c M, ← Int.mul_assoc]
    have hDist : (topSignedNibble S q.1 * x.1 + topSignedNibble S q.2.1 * x.2.1 +
          topSignedNibble S q.2.2.1 * x.2.2.1 + topSignedNibble S q.2.2.2 * x.2.2.2) * M =
        (topSignedNibble S q.1 * M) * x.1 + (topSignedNibble S q.2.1 * M) * x.2.1 +
        (topSignedNibble S q.2.2.1 * M) * x.2.2.1 + (topSignedNibble S q.2.2.2 * M) * x.2.2.2 := by
      simp only [Int.add_mul]
      rw [hAssoc (topSignedNibble S q.1) x.1,
          hAssoc (topSignedNibble S q.2.1) x.2.1,
          hAssoc (topSignedNibble S q.2.2.1) x.2.2.1,
          hAssoc (topSignedNibble S q.2.2.2) x.2.2.2]
    change (topSignedNibble S q.1 * x.1 + topSignedNibble S q.2.1 * x.2.1 +
        topSignedNibble S q.2.2.1 * x.2.2.1 + topSignedNibble S q.2.2.2 * x.2.2.2) * M +
      ((lowNibblePlaceSum (S - 1) (lowUnsignedNibble S q.1) : Int) * x.1 +
       (lowNibblePlaceSum (S - 1) (lowUnsignedNibble S q.2.1) : Int) * x.2.1 +
       (lowNibblePlaceSum (S - 1) (lowUnsignedNibble S q.2.2.1) : Int) * x.2.2.1 +
       (lowNibblePlaceSum (S - 1) (lowUnsignedNibble S q.2.2.2) : Int) * x.2.2.2) = _
    rw [hDist]
    unfold reconstructFromNibbles at hRec0 hRec1 hRec2 hRec3
    have hComb : ∀ (t l xv qv : Int), t * M + l = qv → t * M * xv + l * xv = qv * xv := by
      intro t l xv qv hEq
      rw [← Int.add_mul, hEq]
    have hc0 := hComb _ _ x.1 q.1 hRec0
    have hc1 := hComb _ _ x.2.1 q.2.1 hRec1
    have hc2 := hComb _ _ x.2.2.1 q.2.2.1 hRec2
    have hc3 := hComb _ _ x.2.2.2 q.2.2.2 hRec3
    omega
  have hBPos : 1 ≤ ceilHalf S := by unfold ceilHalf; omega
  have hCdnaThm := cdna_int8_carry_rippled_coalescing_exact.1 (ceilHalf S)
  have hB0 := (hCdnaThm q.1 hBPos hByte0.1 hByte0.2).2.1
  have hB1 := (hCdnaThm q.2.1 hBPos hByte1.1 hByte1.2).2.1
  have hB2 := (hCdnaThm q.2.2.1 hBPos hByte2.1 hByte2.2).2.1
  have hB3 := (hCdnaThm q.2.2.2 hBPos hByte3.1 hByte3.2).2.1
  have hSmfmac : cdnaSmfmacQuadEval (ceilHalf S) q x = denseQuadDot q x := by
    rw [cdnaSmfmacQuadEval_eq_bytePlaceSum, hB0, hB1, hB2, hB3]
    rfl
  exact ⟨hSwmmac, hSmfmac, by rw [hSwmmac, hSmfmac]⟩

end LosslessSparseInt4

/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
BitLock/NextGenInt8SplitDraftSpec.lean

Pure `Init`-only Lean `4.35.0` formalization (`0` `sorry`, `0` `admit`, `0` `native_decide`)
of `FormatId::Int8Centered7BitSwarTile = 7` (Split-Draft `W8A8 INT8`, `Core Rule 13`):

  1. `int8_split_draft_bijection_exact`:
     Total lossless bijection across all `256` signed `int8` weights `w ∈ [-128, 127]` between
     `w` and `(code4 ∈ [0..15], r3 ∈ [0..7], esc4 : Option Nat)` where:
       - `w ∈ [-56, +55]`  ↔ `code4 ∈ [1..14]`, `esc4 = none` (`7` bits/weight)
       - `w ∈ [-128, -57]` ↔ `code4 = 0`,  `esc4 = some e` (`e ∈ [0..8]`, `11` bits/weight)
       - `w ∈ [+56, +127]` ↔ `code4 = 15`, `esc4 = some e` (`e ∈ [0..8]`, `11` bits/weight)
     with exact reconstruction `w = 8 * q + r3`.
  2. `int8_split_draft_swar_unpack_exact`:
     Exact equivalence between the branchless carry-free/borrow-free 4-lane SWAR Draft unpack
     `((shifted | 0x80) - 0x20) ^^^ 0x80` and the mathematical Draft weight `w_draft ∈ [-18, +18]`
     for all `code4 ∈ [0..15]` (with `shifted ∈ [14, 50]` guaranteeing zero cross-byte carry/borrow).
  3. `int8_split_draft_i32_dot_and_fold_no_overflow`:
     Exact `i32` inner-loop no-overflow for `K_tile = 64` (`|dot| ≤ 64 * 128 * 127 = 1,040,384 < 2^20`),
     `G ≤ 4` (`256`-col) Dual-Window `A0|A1` fold (`|128 * acc0 + acc1| < 2^30 < 2^31`),
     and `|128 * v_hi + v_lo| < 2^37 < 2^62` inside `StickyAccI64`.
  4. `int8_split_draft_row_scale_distributivity_and_byte_budget`:
     Exact distributivity of per-row `weight_scale[m]` over exact dyadic sums `∑ w[m, k] * x[k]`
     and strict compression law `7 * N + 4 * E < 8 * N ↔ 4 * E < N` (`p_esc < 25%`).
-/

namespace BitLock.NextGenInt8SplitDraftSpec

/-! ## Part 1: Total Bijection Across All 256 Signed `int8` Weights -/

/-- Encode any signed `int8` weight `w ∈ [-128, 127]` into `(code4, r3, esc4)`. -/
def encodeInt8SplitDraft (w : Int) : Nat × Nat × Option Nat :=
  let q : Int := w / 8
  let r : Nat := (w % 8).toNat
  if q < -7 then
    (0, r, some ((-8 - q).toNat))
  else if q > 6 then
    (15, r, some ((q - 7).toNat))
  else
    ((q + 8).toNat, r, none)

/-- Decode `(code4, r3, esc4)` back to the exact signed `int8` weight `w ∈ [-128, 127]`. -/
def decodeInt8SplitDraft (code4 r3 : Nat) (esc4 : Option Nat) : Int :=
  let q : Int :=
    if code4 == 0 then
      -8 - (esc4.getD 0 : Int)
    else if code4 == 15 then
      7 + (esc4.getD 0 : Int)
    else
      (code4 : Int) - 8
  8 * q + (r3 : Int)

/-- Validity predicate for encoded Format-7 payloads. -/
def IsValidInt8SplitDraftCode (code4 r3 : Nat) (esc4 : Option Nat) : Prop :=
  code4 ≤ 15 ∧ r3 ≤ 7 ∧
  match code4, esc4 with
  | 0,  some e => e ≤ 8
  | 15, some e => e ≤ 8
  | c,  none   => 1 ≤ c ∧ c ≤ 14
  | _,  _      => False

/-- Primary Theorem 1: Total lossless bijection for all `256` signed `int8` values `w ∈ [-128, 127]`. -/
theorem int8_split_draft_bijection_exact (w : Int) (hLo : -128 ≤ w) (hHi : w ≤ 127) :
    let enc := encodeInt8SplitDraft w
    decodeInt8SplitDraft enc.1 enc.2.1 enc.2.2 = w ∧
    IsValidInt8SplitDraftCode enc.1 enc.2.1 enc.2.2 := by
  unfold encodeInt8SplitDraft decodeInt8SplitDraft IsValidInt8SplitDraftCode
  have hDivMod : 8 * (w / 8) + w % 8 = w := by omega
  have hModLo : 0 ≤ w % 8 := by omega
  have hModHi : w % 8 < 8 := by omega
  have hQlo : -16 ≤ w / 8 := by omega
  have hQhi : w / 8 ≤ 15 := by omega
  by_cases hNeg : w / 8 < -7
  · simp only [hNeg, ↓reduceIte, BEq.rfl, Option.getD_some]
    refine ⟨by omega, by omega, by omega, by omega⟩
  · by_cases hPos : w / 8 > 6
    · simp only [hNeg, hPos, ↓reduceIte, beq_self_eq_true, Option.getD_some]
      have hNe0 : (15 == 0) = false := rfl
      simp only [hNe0, Bool.false_eq_true, ↓reduceIte]
      refine ⟨by omega, by omega, by omega, by omega⟩
    · simp only [hNeg, hPos, ↓reduceIte]
      have hC1 : 1 ≤ (w / 8 + 8).toNat := by omega
      have hC14 : (w / 8 + 8).toNat ≤ 14 := by omega
      have hNe0 : ((w / 8 + 8).toNat == 0) = false := by
        simp only [beq_eq_false_iff_ne]; omega
      have hNe15 : ((w / 8 + 8).toNat == 15) = false := by
        simp only [beq_eq_false_iff_ne]; omega
      simp only [hNe0, hNe15, Bool.false_eq_true, ↓reduceIte]
      refine ⟨by omega, by omega, by omega, ?_⟩
      cases hc : (w / 8 + 8).toNat with
      | zero => omega
      | succ n =>
        cases n with
        | zero => exact ⟨by omega, by omega⟩
        | succ m =>
          match m with
          | 13 => omega
          | _ => exact ⟨by omega, by omega⟩

/-! ## Part 2: Branchless Carry-Free 4-Lane SWAR Draft Unpack Exactness -/

/-- Mathematical Draft weight `w_draft ∈ [-18, +18]` (representing `4 * w_draft`). -/
def draftWeightSpec (code4 : Nat) : Int :=
  if code4 == 0 then -18
  else if code4 == 15 then 18
  else 2 * (code4 : Int) - 15

/-- Single-lane model of `unpack_int8_draft_quad_swar`:
    `shifted = 2*code4 + 17 + 3*(code4==15) - 3*(code4==0)`,
    `byte = ((shifted ||| 0x80) - 0x20) ^^^ 0x80`. -/
def swarDraftShifted (code4 : Nat) : Nat :=
  2 * code4 + 17 + (if code4 == 15 then 3 else 0) - (if code4 == 0 then 3 else 0)

def swarDraftByteU8 (code4 : Nat) : Nat :=
  (((swarDraftShifted code4) ||| 128) - 32) ^^^ 128

def signExtendU8 (b : Nat) : Int :=
  if b < 128 then (b : Int) else (b : Int) - 256

private theorem swar_draft_unpack_fin16 (c : Fin 16) :
    14 ≤ swarDraftShifted c.val ∧
    swarDraftShifted c.val ≤ 50 ∧
    swarDraftByteU8 c.val < 256 ∧
    signExtendU8 (swarDraftByteU8 c.val) = draftWeightSpec c.val := by
  revert c
  decide

/-- Primary Theorem 2: Exactness & carry/borrow-freedom of `unpack_int8_draft_quad_swar` for all `code4 ∈ [0..15]`. -/
theorem int8_split_draft_swar_unpack_exact (code4 : Nat) (hc : code4 < 16) :
    14 ≤ swarDraftShifted code4 ∧
    swarDraftShifted code4 ≤ 50 ∧
    signExtendU8 (swarDraftByteU8 code4) = draftWeightSpec code4 := by
  have h := swar_draft_unpack_fin16 ⟨code4, hc⟩
  exact ⟨h.1, h.2.1, h.2.2.2⟩

/-! ## Part 3: `i32` Inner-Loop & Dual-Window Fold Overflow Safety -/

/-- Primary Theorem 3: Exact `i32` inner-loop and `G ≤ 4` Dual-Window fold bounds, plus `StickyAccI64` headroom. -/
theorem int8_split_draft_i32_dot_and_fold_no_overflow
    (gBlocks : Nat) (hG : 1 ≤ gBlocks ∧ gBlocks ≤ 4)
    (accHiA0 accHiA1 accLoA0 accLoA1 : Int)
    (hHi0 : accHiA0.natAbs ≤ gBlocks * 64 * 128 * 127)
    (hHi1 : accHiA1.natAbs ≤ gBlocks * 64 * 128 * 127)
    (hLo0 : accLoA0.natAbs ≤ gBlocks * 64 * 128 * 127)
    (hLo1 : accLoA1.natAbs ≤ gBlocks * 64 * 128 * 127) :
    (128 * accHiA0 + accHiA1).natAbs < 2 ^ 30 ∧
    (128 * accLoA0 + accLoA1).natAbs < 2 ^ 30 ∧
    (128 * (128 * accHiA0 + accHiA1) + (128 * accLoA0 + accLoA1)).natAbs < 2 ^ 37 := by
  have hLim : gBlocks * 64 * 128 * 127 ≤ 4 * 64 * 128 * 127 := by omega
  have h1 : (128 * accHiA0 + accHiA1).natAbs < 2 ^ 30 := by omega
  have h2 : (128 * accLoA0 + accLoA1).natAbs < 2 ^ 30 := by omega
  have h3 : (128 * (128 * accHiA0 + accHiA1) + (128 * accLoA0 + accLoA1)).natAbs < 2 ^ 37 := by omega
  exact ⟨h1, h2, h3⟩

/-! ## Part 4: Per-Row `weight_scale` Distributivity & Strict Compression Law -/

/-- Exact dyadic sum over a list of `(w_k, x_k)` pairs. -/
def exactDotSum : List (Int × Int) → Int
  | [] => 0
  | (w, x) :: rest => w * x + exactDotSum rest

/-- Exact dyadic sum where every term is pre-multiplied by row-constant `rowScale`. -/
def exactScaledDotSum (rowScale : Int) : List (Int × Int) → Int
  | [] => 0
  | (w, x) :: rest => (rowScale * w) * x + exactScaledDotSum rowScale rest

/-- Primary Theorem 4: Per-row `weight_scale` factors out identically from exact integer sums,
    and Format 7 strictly shrinks below 8 bits/weight iff escape count `4 * E < N` (`p_esc < 25%`). -/
theorem int8_split_draft_row_scale_distributivity_and_byte_budget
    (rowScale : Int) (terms : List (Int × Int)) (numElems numEscapes : Nat) :
    exactScaledDotSum rowScale terms = rowScale * exactDotSum terms ∧
    (7 * numElems + 4 * numEscapes < 8 * numElems ↔ 4 * numEscapes < numElems) := by
  constructor
  · induction terms with
    | nil => simp [exactScaledDotSum, exactDotSum]
    | cons head tail ih =>
      rcases head with ⟨w, x⟩
      simp only [exactScaledDotSum, exactDotSum, ih]
      rw [Int.mul_add, Int.mul_assoc]
  · omega

end BitLock.NextGenInt8SplitDraftSpec

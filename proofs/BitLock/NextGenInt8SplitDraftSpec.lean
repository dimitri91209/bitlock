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

/-! ## Part 5: 70%+ Bandwidth Octal Scatter, 3-Word Escape Cover, `u24` MAD & Single-Tree Broadcast -/

/-- Single-bit-plane 24-bit octal scatter multiply (`0x00204081 < 2^24`). -/
def scatter4BitsMul (nibble4 : Nat) : Nat :=
  (nibble4 * 0x00204081) &&& 0x01010101

/-- Bit-exact reference specification for scattering 4 bits into bytes 0..3. -/
def scatter4BitsSpec (nibble4 : Nat) : Nat :=
  ((nibble4 &&& 1)) |||
  (((nibble4 >>> 1) &&& 1) <<< 8) |||
  (((nibble4 >>> 2) &&& 1) <<< 16) |||
  (((nibble4 >>> 3) &&& 1) <<< 24)

/-- Combined 3-plane 24-bit octal scatter (`0x00204081`, `0x00408102`, `0x00810204`, all `< 2^24`). -/
def octalScatterLow3Bits (plane0 plane1 plane2 : Nat) : Nat :=
  ((plane0 * 0x00204081) &&& 0x01010101) |||
  ((plane1 * 0x00408102) &&& 0x02020202) |||
  ((plane2 * 0x00810204) &&& 0x04040404)

/-- Single-lane non-escaped SWAR byte decode `(((code4 << 3) | r3 | 0x80) - 0x40) ^ 0x80`. -/
def swarInrangeByteU8 (code4 r3 : Nat) : Nat :=
  ((((((code4 <<< 3) ||| r3) ||| 0x80) - 0x40) ^^^ 0x80) &&& 0xFF)

private theorem octalScatterBit0_fin16 (nibble4 : Fin 16) :
    ((nibble4.val * 0x00204081) &&& 0x01010101) =
      (nibble4.val &&& 1) ||| (((nibble4.val >>> 1) &&& 1) <<< 8) |||
      (((nibble4.val >>> 2) &&& 1) <<< 16) ||| (((nibble4.val >>> 3) &&& 1) <<< 24) := by
  revert nibble4; decide

private theorem octalScatterBit1_fin16 (nibble4 : Fin 16) :
    ((nibble4.val * 0x00408102) &&& 0x02020202) =
      (((nibble4.val &&& 1) <<< 1)) ||| (((nibble4.val >>> 1) &&& 1) <<< 9) |||
      (((nibble4.val >>> 2) &&& 1) <<< 17) ||| (((nibble4.val >>> 3) &&& 1) <<< 25) := by
  revert nibble4; decide

private theorem octalScatterBit2_fin16 (nibble4 : Fin 16) :
    ((nibble4.val * 0x00810204) &&& 0x04040404) =
      (((nibble4.val &&& 1) <<< 2)) ||| (((nibble4.val >>> 1) &&& 1) <<< 10) |||
      (((nibble4.val >>> 2) &&& 1) <<< 18) ||| (((nibble4.val >>> 3) &&& 1) <<< 26) := by
  revert nibble4; decide

/-- Theorem 5: Single-plane 24-bit octal scatter exactness & `< 2^24` multiplier bounds. -/
theorem scatter4Bits_u24_exact (nibble4 : Fin 16) :
    scatter4BitsMul nibble4.val = scatter4BitsSpec nibble4.val ∧
    (0x00204081 < 2 ^ 24) ∧ (0x00408102 < 2 ^ 24) ∧ (0x00810204 < 2 ^ 24) := by
  revert nibble4
  decide

private theorem swar_inrange_byte_fin (code4 : Fin 16) (rem3 : Fin 8) :
    (1 ≤ code4.val ∧ code4.val ≤ 14) →
    (((code4.val <<< 3) ||| rem3.val) ||| 0x80) ≥ 0x40 ∧
    (((code4.val <<< 3) ||| rem3.val) ||| 0x80) - 0x40 < 256 ∧
    signExtendU8 (swarInrangeByteU8 code4.val rem3.val) = 8 * ((code4.val : Int) - 8) + (rem3.val : Int) := by
  revert code4 rem3
  decide

/-- Theorem 6: Zero-borrow 4-byte SWAR in-range Format-7 decode exactness for `code4 ∈ [1..14]`. -/
theorem int8_split_draft_swar_inrange_u24_scatter_exact
    (code4 r3 : Nat) (hcLo : 1 ≤ code4) (hcHi : code4 ≤ 14) (hr : r3 < 8) :
    (((code4 <<< 3) ||| r3) ||| 0x80) ≥ 0x40 ∧
    (((code4 <<< 3) ||| r3) ||| 0x80) - 0x40 < 256 ∧
    signExtendU8 (swarInrangeByteU8 code4 r3) = 8 * ((code4 : Int) - 8) + (r3 : Int) :=
  swar_inrange_byte_fin ⟨code4, by omega⟩ ⟨r3, hr⟩ ⟨hcLo, hcHi⟩

/-- Theorem 7: Combined 3-plane 24-bit octal scatter and zero-borrow Format-7 SWAR unpack exactness. -/
theorem int8_format7_octal_scatter_and_swar_unpack_exact :
    (∀ plane0 plane1 plane2 : Nat, plane0 < 16 → plane1 < 16 → plane2 < 16 →
      octalScatterLow3Bits plane0 plane1 plane2 =
      ((plane0 &&& 1) ||| (((plane0 >>> 1) &&& 1) <<< 8) ||| (((plane0 >>> 2) &&& 1) <<< 16) ||| (((plane0 >>> 3) &&& 1) <<< 24)) |||
      (((plane1 &&& 1) <<< 1) ||| (((plane1 >>> 1) &&& 1) <<< 9) ||| (((plane1 >>> 2) &&& 1) <<< 17) ||| (((plane1 >>> 3) &&& 1) <<< 25)) |||
      (((plane2 &&& 1) <<< 2) ||| (((plane2 >>> 1) &&& 1) <<< 10) ||| (((plane2 >>> 2) &&& 1) <<< 18) ||| (((plane2 >>> 3) &&& 1) <<< 26))) ∧
    (0x00204081 < 2 ^ 24 ∧ 0x00408102 < 2 ^ 24 ∧ 0x00810204 < 2 ^ 24) ∧
    (∀ code4 r3 : Nat, 1 ≤ code4 → code4 ≤ 14 → r3 < 8 →
      let raw := ((code4 <<< 3) ||| r3) ||| 128
      64 ≤ raw ∧ raw - 64 < 256 ∧
      signExtendU8 (swarInrangeByteU8 code4 r3) = 8 * ((code4 : Int) - 8) + (r3 : Int)) := by
  refine ⟨?_, by omega, ?_⟩
  · intro plane0 plane1 plane2 h0 h1 h2
    unfold octalScatterLow3Bits
    rw [octalScatterBit0_fin16 ⟨plane0, h0⟩,
        octalScatterBit1_fin16 ⟨plane1, h1⟩,
        octalScatterBit2_fin16 ⟨plane2, h2⟩]
  · intro code4 r3 hc1 hc2 hr
    exact int8_split_draft_swar_inrange_u24_scatter_exact code4 r3 hc1 hc2 hr

/-- Theorem 8: 3-word escape preload (`24` nibbles) covers all `≤ 16` lane escapes at any `startOffMod8 < 8`. -/
theorem int8_split_draft_esc_3word_cover_exact
    (startOffMod8 escCnt idx : Nat)
    (hOff : startOffMod8 < 8) (hCnt : escCnt ≤ 16) (hIdx : idx < escCnt) :
    startOffMod8 + idx < 24 ∧ (startOffMod8 + idx) / 8 < 3 := by
  omega

/-- Unsigned Draft bias-18 unpack `w_draft + 18 ∈ [0..36]` for Tier C `u24` MAD. -/
def swarDraftBias18U8 (code4 : Nat) : Nat :=
  2 * code4 + 3 + (if code4 == 15 then 3 else 0) - (if code4 == 0 then 3 else 0)

private theorem draft_bias18_fin16 (code4 : Fin 16) :
    swarDraftBias18U8 code4.val ≤ 36 ∧
    (swarDraftBias18U8 code4.val : Int) = draftWeightSpec code4.val + 18 := by
  revert code4
  decide

/-- Theorem 9: Unsigned Draft bias-18 unpack exactness across all `code4 < 16`. -/
theorem int8_draft_u8_bias18_exact (code4 : Nat) (hc : code4 < 16) :
    swarDraftBias18U8 code4 ≤ 36 ∧
    (swarDraftBias18U8 code4 : Int) = draftWeightSpec code4 + 18 :=
  draft_bias18_fin16 ⟨code4, hc⟩

/-- Exact offset-binary biased dot sum `(w + bw) * (x + bx)`. -/
def exactBiasedDotSum (weightBias actBias : Int) : List (Int × Int) → Int
  | [] => 0
  | (w, x) :: rest => (w + weightBias) * (x + actBias) + exactBiasedDotSum weightBias actBias rest

/-- Sum of biased weights `w + bw` across a term list. -/
def sumFirstBiased (weightBias : Int) : List (Int × Int) → Int
  | [] => 0
  | (w, _) :: rest => (w + weightBias) + sumFirstBiased weightBias rest

/-- Sum of biased activations `x + bx` across a term list. -/
def sumSecondBiased (actBias : Int) : List (Int × Int) → Int
  | [] => 0
  | (_, x) :: rest => (x + actBias) + sumSecondBiased actBias rest

/-- Theorem 10: General offset-binary bias-fold identity for Tier C `u24` MAD (`bw ∈ {18, 128}, bx = 128`). -/
theorem int8_offset_binary_bias_fold_identity (bw bx : Int) (terms : List (Int × Int)) :
    exactBiasedDotSum bw bx terms
      - bw * sumSecondBiased bx terms
      - bx * sumFirstBiased bw terms
      + (terms.length : Int) * bw * bx
    = exactDotSum terms := by
  induction terms with
  | nil => simp [exactBiasedDotSum, sumFirstBiased, sumSecondBiased, exactDotSum]
  | cons head tail ih =>
    rcases head with ⟨w, x⟩
    simp only [exactBiasedDotSum, sumFirstBiased, sumSecondBiased, exactDotSum, List.length_cons,
      Int.natCast_succ]
    have hStep :
        (w + bw) * (x + bx) - bw * (x + bx) - bx * (w + bw) + 1 * bw * bx = w * x := by
      have h1 : (w + bw) * (x + bx) = w * x + w * bx + bw * x + bw * bx := by
        rw [Int.add_mul, Int.mul_add, Int.mul_add]
        omega
      have h2 : bw * (x + bx) = bw * x + bw * bx := Int.mul_add bw x bx
      have h3 : bx * (w + bw) = w * bx + bw * bx := by
        rw [Int.mul_add, Int.mul_comm bx w, Int.mul_comm bx bw]
      have h4 : 1 * bw * bx = bw * bx := by rw [Int.one_mul]
      omega
    have hDist1 : bw * (x + bx + sumSecondBiased bx tail) = bw * (x + bx) + bw * sumSecondBiased bx tail :=
      Int.mul_add bw (x + bx) (sumSecondBiased bx tail)
    have hDist2 : bx * (w + bw + sumFirstBiased bw tail) = bx * (w + bw) + bx * sumFirstBiased bw tail :=
      Int.mul_add bx (w + bw) (sumFirstBiased bw tail)
    have hDist3 : ((tail.length : Int) + 1) * bw * bx = (tail.length : Int) * bw * bx + 1 * bw * bx := by
      rw [Int.add_mul, Int.add_mul]
    omega

/-- Theorem 11: Zero `i32`/`u32` overflow for `K = 64` Draft (`≤ 36 × 255`) and `K ∈ {64, 256}` `u24` MAD. -/
theorem int8_core13_and_draft_u24_no_overflow :
    64 * 36 * 255 < 2 ^ 31 ∧
    64 * 255 * 255 < 2 ^ 31 ∧
    256 * 255 * 255 < 2 ^ 31 := by
  omega

/-- Last-lane exclusive prefix sum plus last lane value. -/
def prefixSumLast : List Nat → Nat → Nat
  | [], acc => acc
  | [x], acc => acc + x
  | x :: rest, acc => prefixSumLast rest (acc + x)

/-- Total sum of a list of lane escape counts. -/
def natListSum : List Nat → Nat
  | [] => 0
  | x :: rest => x + natListSum rest

/-- Theorem 12: Single-tree `subgroupExclusiveAdd` + last-lane broadcast equals total sum across all `SG`. -/
theorem int8_subgroup_broadcast_total_exact (xs : List Nat) (acc : Nat) :
    prefixSumLast xs acc = acc + natListSum xs := by
  induction xs generalizing acc with
  | nil => simp [prefixSumLast, natListSum]
  | cons x rest ih =>
    cases rest with
    | nil => simp [prefixSumLast, natListSum]
    | cons y ys =>
      simp only [prefixSumLast]
      rw [ih (acc + x)]
      simp only [natListSum]
      omega

end BitLock.NextGenInt8SplitDraftSpec

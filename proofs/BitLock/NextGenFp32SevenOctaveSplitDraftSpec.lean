/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
BitLock/NextGenFp32SevenOctaveSplitDraftSpec.lean

Pure `Init`-only Lean `4.35.0` formalization (`0` `sorry`, `0` `admit`, `0` `native_decide`)
of `FormatId::Fp32SevenOctaveSplitDraft = 12` (`Core Rules 13 & 14`):

  1. `fp32_virtual_normal_and_anchor_u16_bijection_exact`:
     Exact bijection between all finite non-zero `FP32` bit patterns (`e ∈ 1..254`, `m23 < 2^23`,
     and all `2^23 - 1` subnormals `e = 0, 1 ≤ m23 < 2^23` with `effective_exp ∈ [-22..0]`),
     plus `anchor_u16 = anchor_exp + 64` round-trip (`0xFFFF` = empty row sentinel).
  2. `fp32_draft_byte_and_mant_lo19_bijection_exact`:
     Exact `8 + 19 = 27`-bit (`-15.625%` Mode 0 / `-11.7%` Mode 1) bijection between
     `(sign_bit, delta ∈ 0..6, mantissa23 < 2^23)` and `(draft_byte < 256, mant_lo19 < 2^19)`,
     disjoint from `±0.0` (`delta3 = 7, mant_top4 = 0`) and deep-band escape (`delta3 = 7, mant_top4 = 1`),
     and exact aligned `30`-bit integer magnitude recovery (`1 ≤ aligned_mag < 2^30`).
  3. `fp32_signed_balanced_radix256_4limb_exact`:
     Exact `6`-instruction branchless signed-balanced Radix-`256` decomposition of any
     signed `31`-bit integer `w` with `|w| < 2^30` into `4` signed `int8` limbs
     `w0, w1, w2 ∈ [-128..127]`, `w3 ∈ [-64..64] ⊆ [-128..127]` satisfying
     `w = w3 * 2^24 + w2 * 2^16 + w1 * 2^8 + w0`.
  4. `fp32_seven_diagonal_product_and_u128_headroom_exact`:
     Exact bilinear `7`-diagonal convolution identity for `4 × 4` `CoopMat INT8` limbs,
     strict `i32` accumulator safety per diagonal (`|S_d| ≤ 2^23 < 2^31` for `K ≤ 128`),
     and strict `StickySuperAccI128` (`|total| < 2^67 < 2^126`) headroom per
     `ACCUMULATOR_WIDTH_REFERENCE.md` §3.4.
-/

namespace BitLock.NextGenFp32SevenOctaveSplitDraftSpec

/-! ## Part 1: IEEE-754 `FP32` Virtual-Normal & `anchor_u16` Bijection -/

/-- Pack `(sign, raw_exp, raw_mant)` into IEEE-754 `FP32` `u32` bits. -/
def packFp32Bits (sgn : Bool) (rawExp rawMant : Nat) : Nat :=
  (if sgn then 2 ^ 31 else 0) + rawExp * 2 ^ 23 + rawMant

/-- Biased `u16` anchor encoding (`anchor_u16 = anchor_exp + 64`, `0xFFFF` = empty). -/
def encodeFp32AnchorU16 (anchorExp : Int) : Nat :=
  (anchorExp + 64).toNat

/-- Inverse of `encodeFp32AnchorU16` for `anchor_u16 < 65535`. -/
def decodeFp32AnchorU16 (anchorU16 : Nat) : Int :=
  (anchorU16 : Int) - 64

/-- Normalize a finite non-zero `FP32` `(rawExp, rawMant)` with `msbIdx` (for subnormals, `2^msbIdx ≤ rawMant < 2^(msbIdx+1)`). -/
def normalizeFp32Finite (rawExp rawMant msbIdx : Nat) : Int × Nat :=
  if 1 ≤ rawExp then
    ((rawExp : Int), rawMant)
  else
    ((msbIdx : Int) - 22, (rawMant * 2 ^ (23 - msbIdx)) % 2 ^ 23)

/-- Exact inverse of `normalizeFp32Finite`. -/
def denormalizeFp32Finite (effExp normMant23 : Nat) (isNormal : Bool) (negShift : Nat) : Nat × Nat :=
  if isNormal then
    (effExp, normMant23)
  else
    (0, (2 ^ 23 + normMant23) / 2 ^ negShift)

theorem fp32_virtual_normal_and_anchor_u16_bijection_exact :
    (∀ (anchorExp : Int), -64 ≤ anchorExp → anchorExp ≤ 65470 →
      encodeFp32AnchorU16 anchorExp < 65535 ∧
      decodeFp32AnchorU16 (encodeFp32AnchorU16 anchorExp) = anchorExp) ∧
    (∀ (rawExp rawMant : Nat), 1 ≤ rawExp → rawExp ≤ 254 → rawMant < 2 ^ 23 →
      let p := normalizeFp32Finite rawExp rawMant 0;
      p.1 = (rawExp : Int) ∧ p.2 = rawMant ∧
      denormalizeFp32Finite rawExp p.2 true 0 = (rawExp, rawMant)) ∧
    (∀ (rawMant msbIdx : Nat), msbIdx ≤ 22 → 2 ^ msbIdx ≤ rawMant → rawMant < 2 ^ (msbIdx + 1) →
      let p := normalizeFp32Finite 0 rawMant msbIdx;
      -22 ≤ p.1 ∧ p.1 ≤ 0 ∧ p.2 < 2 ^ 23 ∧
      denormalizeFp32Finite 0 p.2 false (23 - msbIdx) = (0, rawMant)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro anchorExp hLo hHi
    unfold encodeFp32AnchorU16 decodeFp32AnchorU16
    omega
  · intro rawExp rawMant hLo _ hMant
    unfold normalizeFp32Finite denormalizeFp32Finite
    simp [hLo]
  · intro rawMant msbIdx hMsb hLo hHi
    unfold normalizeFp32Finite denormalizeFp32Finite
    simp only [Nat.not_le.mpr (by decide : 0 < 1), ↓reduceIte]
    have hShiftPos : 0 < 2 ^ (23 - msbIdx) := Nat.pow_pos (by decide)
    have hMulLo : 2 ^ 23 ≤ rawMant * 2 ^ (23 - msbIdx) := by
      have hEq : 2 ^ 23 = 2 ^ msbIdx * 2 ^ (23 - msbIdx) := by
        rw [← Nat.pow_add]; congr 1; omega
      rw [hEq]
      exact Nat.mul_le_mul_right _ hLo
    have hMulHi : rawMant * 2 ^ (23 - msbIdx) < 2 ^ 24 := by
      have hEq : 2 ^ 24 = 2 ^ (msbIdx + 1) * 2 ^ (23 - msbIdx) := by
        rw [← Nat.pow_add]; congr 1; omega
      rw [hEq]
      exact Nat.mul_lt_mul_of_pos_right hHi hShiftPos
    have hMod : (rawMant * 2 ^ (23 - msbIdx)) % 2 ^ 23 = rawMant * 2 ^ (23 - msbIdx) - 2 ^ 23 := by
      have h1 : 2 ^ 24 = 2 ^ 23 + 2 ^ 23 := by decide
      omega
    refine ⟨by omega, by omega, Nat.mod_lt _ (by decide), ?_⟩
    rw [hMod, show 2 ^ 23 + (rawMant * 2 ^ (23 - msbIdx) - 2 ^ 23) = rawMant * 2 ^ (23 - msbIdx) by omega]
    rw [Nat.mul_div_cancel _ hShiftPos]
    simp

/-! ## Part 2: `8 + 19 = 27`-Bit `draft_byte` + `mant_lo19` Bijection & Aligned `30`-Bit Recovery -/

/-- Pack `(sign_bit, delta ∈ 0..6, mantissa23 < 2^23)` into `(draft_byte < 256, mant_lo19 < 2^19)`. -/
def encodeFp32SevenOctaveSplit (sgn : Bool) (delta mant23 : Nat) : Nat × Nat :=
  let mantTop4 := mant23 / 2 ^ 19
  let mantLo19 := mant23 % 2 ^ 19
  let draftByte := (if sgn then 128 else 0) + delta * 16 + mantTop4
  (draftByte, mantLo19)

/-- Exact inverse of `encodeFp32SevenOctaveSplit`. -/
def decodeFp32SevenOctaveSplit (draftByte mantLo19 : Nat) : Bool × Nat × Nat :=
  let sgn := decide (128 ≤ draftByte)
  let delta := (draftByte / 16) % 8
  let mantTop4 := draftByte % 16
  let mant23 := mantTop4 * 2 ^ 19 + mantLo19
  (sgn, delta, mant23)

/-- Reconstruct exact aligned signed `30`-bit integer `w_s32` (`|w_s32| < 2^30`). -/
def reconstructAlignedS30 (draftByte mantLo19 : Nat) : Int :=
  let (sgn, delta, mant23) := decodeFp32SevenOctaveSplit draftByte mantLo19
  if delta ≥ 7 then 0
  else
    let mag : Nat := (2 ^ 23 + mant23) * 2 ^ (6 - delta)
    if sgn then -(mag : Int) else (mag : Int)

theorem fp32_draft_byte_and_mant_lo19_bijection_exact :
    (∀ (sgn : Bool) (delta mant23 : Nat), delta ≤ 6 → mant23 < 2 ^ 23 →
      let (db, lo19) := encodeFp32SevenOctaveSplit sgn delta mant23
      db < 256 ∧ lo19 < 2 ^ 19 ∧
      (db / 16) % 8 < 7 ∧
      decodeFp32SevenOctaveSplit db lo19 = (sgn, delta, mant23) ∧
      (reconstructAlignedS30 db lo19).natAbs = (2 ^ 23 + mant23) * 2 ^ (6 - delta) ∧
      1 ≤ (reconstructAlignedS30 db lo19).natAbs ∧
      (reconstructAlignedS30 db lo19).natAbs < 2 ^ 30) ∧
    (∀ (sgn : Bool),
      let zeroByte := (if sgn then 128 else 0) + 7 * 16 + 0
      let escByte  := (if sgn then 128 else 0) + 7 * 16 + 1
      zeroByte < 256 ∧ escByte < 256 ∧ zeroByte ≠ escByte ∧
      (zeroByte / 16) % 8 = 7 ∧ (escByte / 16) % 8 = 7 ∧
      reconstructAlignedS30 zeroByte 0 = 0 ∧ reconstructAlignedS30 escByte 0 = 0) := by
  refine ⟨?_, ?_⟩
  · intro sgn delta mant23 hDelta hMant
    unfold encodeFp32SevenOctaveSplit
    have hTop4 : mant23 / 2 ^ 19 < 16 := by omega
    have hLo19 : mant23 % 2 ^ 19 < 2 ^ 19 := Nat.mod_lt _ (by decide)
    have hPowLe : 2 ^ (6 - delta) ≤ 64 :=
      Nat.le_trans (Nat.pow_le_pow_right (by decide) (by omega : 6 - delta ≤ 6)) (by decide)
    have hPowPos : 0 < 2 ^ (6 - delta) := Nat.pow_pos (by decide)
    cases sgn <;> simp only [↓reduceIte, Bool.false_eq_true, Nat.zero_add]
    · have hDb : delta * 16 + mant23 / 2 ^ 19 < 128 := by omega
      have hDelEq : (delta * 16 + mant23 / 2 ^ 19) / 16 % 8 = delta := by omega
      have hTopEq : (delta * 16 + mant23 / 2 ^ 19) % 16 = mant23 / 2 ^ 19 := by omega
      have hMantEq : mant23 / 2 ^ 19 * 2 ^ 19 + mant23 % 2 ^ 19 = mant23 := by omega
      have hNotGe : ¬(delta ≥ 7) := by omega
      have hMagLt : (2 ^ 23 + mant23) * 2 ^ (6 - delta) < 2 ^ 30 := by
        have h1 : (2 ^ 23 + mant23) * 2 ^ (6 - delta) ≤ (2 ^ 24 - 1) * 64 :=
          Nat.mul_le_mul (by omega) hPowLe
        omega
      have hMagGe : 1 ≤ (2 ^ 23 + mant23) * 2 ^ (6 - delta) :=
        Nat.le_trans (by decide : 1 ≤ 2 ^ 23 * 1) (Nat.mul_le_mul (by omega) hPowPos)
      have hDec : decodeFp32SevenOctaveSplit (delta * 16 + mant23 / 2 ^ 19) (mant23 % 2 ^ 19) =
          (false, delta, mant23) := by
        unfold decodeFp32SevenOctaveSplit
        simp [hDelEq, hTopEq, hMantEq, show ¬(128 ≤ delta * 16 + mant23 / 2 ^ 19) by omega]
      have hRec : (reconstructAlignedS30 (delta * 16 + mant23 / 2 ^ 19) (mant23 % 2 ^ 19)).natAbs =
          (2 ^ 23 + mant23) * 2 ^ (6 - delta) := by
        unfold reconstructAlignedS30
        rw [hDec]
        simp only [hNotGe, ↓reduceIte, Bool.false_eq_true, Int.natAbs_natCast]
      refine ⟨by omega, hLo19, by omega, hDec, hRec, by rw [hRec]; exact hMagGe, by rw [hRec]; exact hMagLt⟩
    · have hDbGe : 128 ≤ 128 + delta * 16 + mant23 / 2 ^ 19 := by omega
      have hDbLt : 128 + delta * 16 + mant23 / 2 ^ 19 < 256 := by omega
      have hDelEq : (128 + delta * 16 + mant23 / 2 ^ 19) / 16 % 8 = delta := by omega
      have hTopEq : (128 + delta * 16 + mant23 / 2 ^ 19) % 16 = mant23 / 2 ^ 19 := by omega
      have hMantEq : mant23 / 2 ^ 19 * 2 ^ 19 + mant23 % 2 ^ 19 = mant23 := by omega
      have hNotGe : ¬(delta ≥ 7) := by omega
      have hMagLt : (2 ^ 23 + mant23) * 2 ^ (6 - delta) < 2 ^ 30 := by
        have h1 : (2 ^ 23 + mant23) * 2 ^ (6 - delta) ≤ (2 ^ 24 - 1) * 64 :=
          Nat.mul_le_mul (by omega) hPowLe
        omega
      have hMagGe : 1 ≤ (2 ^ 23 + mant23) * 2 ^ (6 - delta) :=
        Nat.le_trans (by decide : 1 ≤ 2 ^ 23 * 1) (Nat.mul_le_mul (by omega) hPowPos)
      have hDec : decodeFp32SevenOctaveSplit (128 + delta * 16 + mant23 / 2 ^ 19) (mant23 % 2 ^ 19) =
          (true, delta, mant23) := by
        unfold decodeFp32SevenOctaveSplit
        simp [hDelEq, hTopEq, hMantEq, hDbGe]
      have hRec : (reconstructAlignedS30 (128 + delta * 16 + mant23 / 2 ^ 19) (mant23 % 2 ^ 19)).natAbs =
          (2 ^ 23 + mant23) * 2 ^ (6 - delta) := by
        unfold reconstructAlignedS30
        rw [hDec]
        simp only [hNotGe, ↓reduceIte, Int.natAbs_neg, Int.natAbs_natCast]
      refine ⟨hDbLt, hLo19, by omega, hDec, hRec, by rw [hRec]; exact hMagGe, by rw [hRec]; exact hMagLt⟩
  · intro sgn
    cases sgn <;> unfold reconstructAlignedS30 decodeFp32SevenOctaveSplit <;> decide

/-! ## Part 3: Branchless `6`-Instruction Signed-Balanced Radix-`256` `4`-Limb Split -/

/-- Sign-extend the low `8` bits of an integer into `[-128..127]` (exact model of GLSL `bitfieldExtract(x, 0, 8)`). -/
def signExtLowByte (x : Int) : Int :=
  let b := x % 256
  if b ≥ 128 then b - 256 else b

/-- Branchless `4`-limb signed-balanced Radix-`256` decomposition matching `fp32_split_s30_to_4_sint8_limbs`. -/
def splitS30ToFourSint8Limbs (w : Int) : Int × Int × Int × Int :=
  let w0 := signExtLowByte w
  let r1 := (w - w0) / 256
  let w1 := signExtLowByte r1
  let r2 := (r1 - w1) / 256
  let w2 := signExtLowByte r2
  let w3 := (r2 - w2) / 256
  (w0, w1, w2, w3)

private theorem signExtLowByte_props (x : Int) :
    -128 ≤ signExtLowByte x ∧ signExtLowByte x ≤ 127 ∧
    ((x - signExtLowByte x) / 256) * 256 + signExtLowByte x = x := by
  unfold signExtLowByte
  have hModLo : 0 ≤ x % 256 := Int.emod_nonneg x (by decide)
  have hModHi : x % 256 < 256 := Int.emod_lt_of_pos x (by decide)
  dsimp only
  split <;> omega

theorem fp32_signed_balanced_radix256_4limb_exact (w : Int)
    (hLo : -(2 ^ 30 : Int) ≤ w) (hHi : w < (2 ^ 30 : Int)) :
    let (w0, w1, w2, w3) := splitS30ToFourSint8Limbs w
    (-128 ≤ w0 ∧ w0 ≤ 127) ∧
    (-128 ≤ w1 ∧ w1 ≤ 127) ∧
    (-128 ≤ w2 ∧ w2 ≤ 127) ∧
    (-64 ≤ w3 ∧ w3 ≤ 64) ∧
    w3 * 2 ^ 24 + w2 * 2 ^ 16 + w1 * 2 ^ 8 + w0 = w := by
  unfold splitS30ToFourSint8Limbs
  dsimp only
  have h0 := signExtLowByte_props w
  have h1 := signExtLowByte_props ((w - signExtLowByte w) / 256)
  have h2 := signExtLowByte_props (((w - signExtLowByte w) / 256 - signExtLowByte ((w - signExtLowByte w) / 256)) / 256)
  refine ⟨⟨h0.1, h0.2.1⟩, ⟨h1.1, h1.2.1⟩, ⟨h2.1, h2.2.1⟩, ?_, ?_⟩
  · omega
  · omega

/-! ## Part 4: `7`-Diagonal Bilinear Convolution, `i32` Safety & `StickySuperAccI128` Headroom -/

/-- Exact `7`-diagonal convolution of two `4`-limb Radix-`256` vectors. -/
theorem fp32_seven_diagonal_product_and_u128_headroom_exact
    (w0 w1 w2 w3 a0 a1 a2 a3 : Int) :
    let d0 := w0 * a0
    let d1 := w0 * a1 + w1 * a0
    let d2 := w0 * a2 + w1 * a1 + w2 * a0
    let d3 := w0 * a3 + w1 * a2 + w2 * a1 + w3 * a0
    let d4 := w1 * a3 + w2 * a2 + w3 * a1
    let d5 := w2 * a3 + w3 * a2
    let d6 := w3 * a3
    (w3 * 2 ^ 24 + w2 * 2 ^ 16 + w1 * 2 ^ 8 + w0) *
      (a3 * 2 ^ 24 + a2 * 2 ^ 16 + a1 * 2 ^ 8 + a0) =
      d6 * 2 ^ 48 + d5 * 2 ^ 40 + d4 * 2 ^ 32 + d3 * 2 ^ 24 +
      d2 * 2 ^ 16 + d1 * 2 ^ 8 + d0 ∧
    (4 * 128 * 128 * 128 < 2 ^ 31) ∧
    (128 * (2 ^ 30 : Nat) * (2 ^ 30 : Nat) < 2 ^ 126) := by
  refine ⟨?_, by decide, by decide⟩
  grind

/-! ## Part 5: 70%+ Bandwidth Unified 5-Limb Band-0/1 Split, 9-Diagonal `s96`, Branchless Draft & Karatsuba Refutation -/

/-- Pure 32-bit `fp32_split_s37_to_5_sint8_limbs`:
    `isBand0 = true` encodes `w_s30 * 128`, `isBand0 = false` encodes `w_s30`,
    reusing canonical `splitS30ToFourSint8Limbs`. -/
def splitS37ToFiveSint8Limbs (w : Int) (isBand0 : Bool) : Int × Int × Int × Int × Int :=
  if isBand0 then
    let isOdd : Int := w % 2
    let limb0 : Int := -128 * isOdd
    let rem1  : Int := (w + isOdd) / 2
    let (limb1, limb2, limb3, limb4) := splitS30ToFourSint8Limbs rem1
    (limb0, limb1, limb2, limb3, limb4)
  else
    let (limb0, limb1, limb2, limb3) := splitS30ToFourSint8Limbs w
    (limb0, limb1, limb2, limb3, 0)

private theorem splitS30ToFourSint8Limbs_inclusive (w : Int)
    (hLo : -(2 ^ 30 : Int) ≤ w) (hHi : w ≤ (2 ^ 30 : Int)) :
    let limbs := splitS30ToFourSint8Limbs w
    (-128 ≤ limbs.1 ∧ limbs.1 ≤ 127) ∧
    (-128 ≤ limbs.2.1 ∧ limbs.2.1 ≤ 127) ∧
    (-128 ≤ limbs.2.2.1 ∧ limbs.2.2.1 ≤ 127) ∧
    (-64 ≤ limbs.2.2.2 ∧ limbs.2.2.2 ≤ 64) ∧
    limbs.2.2.2 * 2 ^ 24 + limbs.2.2.1 * 2 ^ 16 + limbs.2.1 * 2 ^ 8 + limbs.1 = w := by
  unfold splitS30ToFourSint8Limbs
  dsimp only
  have h0 := signExtLowByte_props w
  have h1 := signExtLowByte_props ((w - signExtLowByte w) / 256)
  have h2 := signExtLowByte_props (((w - signExtLowByte w) / 256 - signExtLowByte ((w - signExtLowByte w) / 256)) / 256)
  refine ⟨⟨h0.1, h0.2.1⟩, ⟨h1.1, h1.2.1⟩, ⟨h2.1, h2.2.1⟩, ?_, ?_⟩
  · omega
  · omega

/-- Theorem 5: Pure 32-bit unified 14-octave 5-limb signed-balanced Radix-256 decomposition exactness. -/
theorem fp32_unified_14oct_5limb_pure32_exact (w : Int) (isBand0 : Bool)
    (hLo : -(2 ^ 30 : Int) ≤ w) (hHi : w < (2 ^ 30 : Int)) :
    let res := splitS37ToFiveSint8Limbs w isBand0
    (-128 ≤ res.1 ∧ res.1 ≤ 127) ∧
    (-128 ≤ res.2.1 ∧ res.2.1 ≤ 127) ∧
    (-128 ≤ res.2.2.1 ∧ res.2.2.1 ≤ 127) ∧
    (-128 ≤ res.2.2.2.1 ∧ res.2.2.2.1 ≤ 127) ∧
    (-32 ≤ res.2.2.2.2 ∧ res.2.2.2.2 ≤ 32) ∧
    res.2.2.2.2 * 2 ^ 32 + res.2.2.2.1 * 2 ^ 24 + res.2.2.1 * 2 ^ 16 + res.2.1 * 2 ^ 8 + res.1 =
      if isBand0 then w * 128 else w := by
  cases isBand0
  · unfold splitS37ToFiveSint8Limbs
    simp only [Bool.false_eq_true, ↓reduceIte]
    have hs := splitS30ToFourSint8Limbs_inclusive w hLo (by omega)
    rcases hsp : splitS30ToFourSint8Limbs w with ⟨w0, w1, w2, w3⟩
    rw [hsp] at hs
    dsimp only at hs ⊢
    omega
  · unfold splitS37ToFiveSint8Limbs
    simp only [↓reduceIte]
    have hMod0 : 0 ≤ w % 2 := Int.emod_nonneg w (by decide)
    have hMod1 : w % 2 < 2 := Int.emod_lt_of_pos w (by decide)
    have hs := splitS30ToFourSint8Limbs_inclusive ((w + w % 2) / 2) (by omega) (by omega)
    rcases hsp : splitS30ToFourSint8Limbs ((w + w % 2) / 2) with ⟨w1, w2, w3, w4⟩
    rw [hsp] at hs
    dsimp only at hs ⊢
    omega

/-- Theorem 6: Exact 9-diagonal 5×5 convolution identity, `G = 2` `i32` safety, `s96` & `StickySuperAccI128` headroom. -/
theorem fp32_5x5_nine_diagonal_convolution_and_s96_headroom_exact
    (w0 w1 w2 w3 w4 a0 a1 a2 a3 a4 : Int) :
    let d0 := w0 * a0
    let d1 := w0 * a1 + w1 * a0
    let d2 := w0 * a2 + w1 * a1 + w2 * a0
    let d3 := w0 * a3 + w1 * a2 + w2 * a1 + w3 * a0
    let d4 := w0 * a4 + w1 * a3 + w2 * a2 + w3 * a1 + w4 * a0
    let d5 := w1 * a4 + w2 * a3 + w3 * a2 + w4 * a1
    let d6 := w2 * a4 + w3 * a3 + w4 * a2
    let d7 := w3 * a4 + w4 * a3
    let d8 := w4 * a4
    (w4 * 2 ^ 32 + w3 * 2 ^ 24 + w2 * 2 ^ 16 + w1 * 2 ^ 8 + w0) *
      (a4 * 2 ^ 32 + a3 * 2 ^ 24 + a2 * 2 ^ 16 + a1 * 2 ^ 8 + a0) =
      d8 * 2 ^ 64 + d7 * 2 ^ 56 + d6 * 2 ^ 48 + d5 * 2 ^ 40 + d4 * 2 ^ 32 +
      d3 * 2 ^ 24 + d2 * 2 ^ 16 + d1 * 2 ^ 8 + d0 ∧
    (128 * (128 * 32 + 128 * 128 + 128 * 128 + 128 * 128 + 32 * 128) < 2 ^ 31) ∧
    (128 * (2 ^ 37 : Nat) * (2 ^ 37 : Nat) < 2 ^ 95) ∧
    (128 * (2 ^ 37 : Nat) * (2 ^ 37 : Nat) < 2 ^ 126) := by
  refine ⟨?_, by decide, by decide, by decide⟩
  grind

/-- Theorem 7: Combined unified Band-0/1 5-limb split, 9-diagonal convolution, and `s96` bounds. -/
theorem fp32_five_limb_unified_band01_and_s96_9diag_exact :
    (∀ (w : Int) (isBand0 : Bool), -(2 ^ 30 : Int) ≤ w → w < (2 ^ 30 : Int) →
      let (w0, w1, w2, w3, w4) := splitS37ToFiveSint8Limbs w isBand0
      (-128 ≤ w0 ∧ w0 ≤ 127) ∧ (-128 ≤ w1 ∧ w1 ≤ 127) ∧
      (-128 ≤ w2 ∧ w2 ≤ 127) ∧ (-128 ≤ w3 ∧ w3 ≤ 127) ∧ (-32 ≤ w4 ∧ w4 ≤ 32) ∧
      w4 * 2 ^ 32 + w3 * 2 ^ 24 + w2 * 2 ^ 16 + w1 * 2 ^ 8 + w0 = (if isBand0 then w * 128 else w)) ∧
    (∀ w0 w1 w2 w3 w4 a0 a1 a2 a3 a4 : Int,
      let d0 := w0 * a0
      let d1 := w0 * a1 + w1 * a0
      let d2 := w0 * a2 + w1 * a1 + w2 * a0
      let d3 := w0 * a3 + w1 * a2 + w2 * a1 + w3 * a0
      let d4 := w0 * a4 + w1 * a3 + w2 * a2 + w3 * a1 + w4 * a0
      let d5 := w1 * a4 + w2 * a3 + w3 * a2 + w4 * a1
      let d6 := w2 * a4 + w3 * a3 + w4 * a2
      let d7 := w3 * a4 + w4 * a3
      let d8 := w4 * a4
      (w4 * 2 ^ 32 + w3 * 2 ^ 24 + w2 * 2 ^ 16 + w1 * 2 ^ 8 + w0) *
      (a4 * 2 ^ 32 + a3 * 2 ^ 24 + a2 * 2 ^ 16 + a1 * 2 ^ 8 + a0) =
      d8 * 2 ^ 64 + d7 * 2 ^ 56 + d6 * 2 ^ 48 + d5 * 2 ^ 40 +
      d4 * 2 ^ 32 + d3 * 2 ^ 24 + d2 * 2 ^ 16 + d1 * 2 ^ 8 + d0) ∧
    (5 * 32 * 128 * 128 < 2 ^ 31 ∧
     (2 ^ 7 : Nat) * 2 ^ 37 * 2 ^ 37 < 2 ^ 95) := by
  refine ⟨?_, ?_, by omega, ?_⟩
  · intro w isBand0 hLo hHi
    exact fp32_unified_14oct_5limb_pure32_exact w isBand0 hLo hHi
  · intro w0 w1 w2 w3 w4 a0 a1 a2 a3 a4
    exact (fp32_5x5_nine_diagonal_convolution_and_s96_headroom_exact w0 w1 w2 w3 w4 a0 a1 a2 a3 a4).1
  · rw [← Nat.pow_add, ← Nat.pow_add]
    exact Nat.pow_lt_pow_right (by decide) (by decide)

/-- Theorem 8: Counterexamples refuting additive/subtractive `SINT8` Karatsuba on 4-limb Radix-256 `FP32`
    weights, plus `7`-diagonal `i32` (`K_chunk <= 128`) and `StickySuperAccI128` (`< 2^126`) bounds. -/
theorem fp32_radix256_karatsuba_sint8_refutation_and_7diag_bounds :
    (let wPos : Int := 63 * 2 ^ 24 + 127 * 2 ^ 16;
     let (_, _, w2, w3) := splitS30ToFourSint8Limbs wPos;
     -(2 ^ 30 : Int) ≤ wPos ∧ wPos < (2 ^ 30 : Int) ∧ w3 + w2 = 190 ∧ ¬(w3 + w2 ≤ 127)) ∧
    (let wNeg : Int := -64 * 2 ^ 24 + 127 * 2 ^ 16;
     let (_, _, w2, w3) := splitS30ToFourSint8Limbs wNeg;
     -(2 ^ 30 : Int) ≤ wNeg ∧ wNeg < (2 ^ 30 : Int) ∧ w3 - w2 = -191 ∧ ¬(-128 ≤ w3 - w2)) ∧
    (4 * 128 * 128 * 128 < 2 ^ 31 ∧
     (2 ^ 7 : Nat) * 2 ^ 30 * 2 ^ 30 < 2 ^ 126) := by
  refine ⟨?_, ?_, by omega, ?_⟩
  · decide
  · decide
  · rw [← Nat.pow_add, ← Nat.pow_add]
    exact Nat.pow_lt_pow_right (by decide) (by decide)

/-- Reference branched `fp32_draft_byte_to_sint8` decode. -/
def fp32DraftByteRef (draftByte : Nat) : Int :=
  let delta3 := (draftByte / 16) % 8
  if delta3 ≥ 7 then 0
  else
    let sig5Mid := ((16 + (draftByte % 16)) * 2) + 1
    let mag := if delta3 = 0 then sig5Mid * 2 else sig5Mid / (2 ^ (delta3 - 1))
    if draftByte ≥ 128 then -(mag : Int) else (mag : Int)

/-- Branchless single-shift `fp32_draft_byte_to_sint8` (`sig6 = 66 | ((db & 15) << 2); mag = sig6 >> d3`). -/
def fp32DraftByteBranchless (draftByte : Nat) : Int :=
  let delta3 := (draftByte / 16) % 8
  let sig6 := 66 + (draftByte % 16) * 4
  let mag := if delta3 < 7 then sig6 / (2 ^ delta3) else 0
  if draftByte ≥ 128 then -(mag : Int) else (mag : Int)

/-- Reference 4-lane Band-0 keep-mask expansion. -/
def fp32Band0KeepMaskRef (sel4 : Nat) : Nat :=
  (if sel4 % 2 = 0 then 0x000000FF else 0) +
  (if (sel4 / 2) % 2 = 0 then 0x0000FF00 else 0) +
  (if (sel4 / 4) % 2 = 0 then 0x00FF0000 else 0) +
  (if (sel4 / 8) % 2 = 0 then 0xFF000000 else 0)

/-- Zero-multiply `(e << 8) - e` Band-0 keep-mask expansion. -/
def fp32Band0KeepMaskZeroMul (sel4 : Nat) : Nat :=
  let keepBits := 15 - (sel4 % 16)
  let scattered :=
    (keepBits % 2) + ((keepBits / 2) % 2) * 256 +
    ((keepBits / 4) % 2) * 65536 + ((keepBits / 8) % 2) * 16777216
  scattered * 256 - scattered

private theorem div_pow2_shift (mant shift : Nat) (hShift : shift ≠ 0) :
    (mant * 2) / (2 ^ shift) = mant / (2 ^ (shift - 1)) := by
  cases shift with
  | zero => exact absurd rfl hShift
  | succ k =>
    simp only [Nat.add_sub_cancel, Nat.pow_succ]
    rw [Nat.mul_comm mant 2, Nat.mul_comm (2 ^ k) 2]
    exact Nat.mul_div_mul_left mant (2 ^ k) (by decide : 0 < 2)

/-- Theorem 9: Single-shift branchless `sig6 >> d3` matches `fp32DraftByteRef` across all `256` bytes. -/
theorem fp32_branchless_draft_byte_sig6_exact (db : Nat) (_hdb : db < 256) :
    fp32DraftByteBranchless db = fp32DraftByteRef db := by
  unfold fp32DraftByteBranchless fp32DraftByteRef
  dsimp only
  have hd3 : (db / 16) % 8 < 8 := Nat.mod_lt _ (by decide)
  by_cases h7 : (db / 16) % 8 = 7
  · simp [h7]
  · have hlt : (db / 16) % 8 < 7 := by omega
    have hnotge : ¬((db / 16) % 8 ≥ 7) := by omega
    simp only [hlt, hnotge, ↓reduceIte]
    have hsig : 66 + db % 16 * 4 = ((16 + db % 16) * 2 + 1) * 2 := by omega
    rw [hsig]
    by_cases hz : (db / 16) % 8 = 0
    · simp [hz]
    · simp only [hz, ↓reduceIte]
      rw [div_pow2_shift _ _ hz]

/-- Theorem 10: Universal equality of branchless `fp32_draft_byte_to_sint8` and 0-multiply `(e << 8) - e` keep-mask. -/
theorem fp32_branchless_draft_and_0mul_keep_mask_exact :
    (∀ db : Nat, db < 256 → fp32DraftByteBranchless db = fp32DraftByteRef db) ∧
    (∀ sel4 : Fin 16, fp32Band0KeepMaskZeroMul sel4.val = fp32Band0KeepMaskRef sel4.val) :=
  ⟨fp32_branchless_draft_byte_sig6_exact, by decide⟩

/-- Theorem 11: Offset-binary `+128` `u24` MAD Draft dot identity and `64`-element `u32` non-overflow. -/
theorem fp32_offset_binary_u24_draft_dot_exact
    (w x : Int) (hw : -128 ≤ w ∧ w ≤ 127) (hx : -128 ≤ x ∧ x ≤ 127) :
    let uw := w + 128
    let ux := x + 128
    (0 ≤ uw ∧ uw ≤ 255) ∧ (0 ≤ ux ∧ ux ≤ 255) ∧
    uw * ux - 128 * (uw + ux) + 16384 = w * x ∧
    (64 * 255 * 255 < 2 ^ 32) := by
  refine ⟨by omega, by omega, ?_, by decide⟩
  grind

/-- Theorem 12: Exact signed 96-bit two's-complement 3-word decomposition for `s96_add_shifted_byte`
    across all signed `32`-bit values `v` and all diagonals `diag ∈ 0..8`. -/
theorem fp32_s96_add_shifted_byte_int_exact (v : Int) (diag : Nat)
    (hvLo : -(2 ^ 31 : Int) ≤ v) (hvHi : v < (2 ^ 31 : Int)) (hd : diag ≤ 8) :
    let bitSh : Nat := (diag % 4) * 8
    let sgnW  : Int := (if v < 0 then (2 ^ 32 : Int) - 1 else 0)
    let loW   : Int := (v * (2 ^ bitSh : Int)) % (2 ^ 32 : Int)
    let hiW   : Int := if bitSh = 0 then sgnW else (v / (2 ^ (32 - bitSh) : Int)) % (2 ^ 32 : Int)
    let w0    : Int := if diag < 4 then loW else 0
    let w1    : Int := if diag < 4 then hiW else if diag < 8 then loW else 0
    let w2    : Int := if diag < 4 then sgnW else if diag < 8 then hiW else loW
    (w0 + w1 * (2 ^ 32 : Int) + w2 * (2 ^ 64 : Int)) % (2 ^ 96 : Int) =
      (v * (2 ^ (8 * diag) : Int)) % (2 ^ 96 : Int) := by
  have hd_cases : diag = 0 ∨ diag = 1 ∨ diag = 2 ∨ diag = 3 ∨ diag = 4 ∨ diag = 5 ∨ diag = 6 ∨ diag = 7 ∨ diag = 8 := by omega
  rcases hd_cases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    (simp only [Nat.reduceMod, Nat.reduceMul, Nat.reduceSub, Nat.reduceLT, Nat.reduceEqDiff,
                Int.reducePow, ↓reduceIte]; (try split) <;> omega)

end BitLock.NextGenFp32SevenOctaveSplitDraftSpec

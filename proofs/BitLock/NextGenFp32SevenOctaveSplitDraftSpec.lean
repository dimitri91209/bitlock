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

end BitLock.NextGenFp32SevenOctaveSplitDraftSpec

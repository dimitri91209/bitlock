/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  LosslessSparseInt4.NextGenBitNest1RKaratsuba
  ============================================
  Pure `Init`-only Lean 4.35.0 formal verification for the Wave 1.21 `BitNest-1R`
  (`5.355 bpw` Draft, `11.88 GB` full-36L `Qwen3-8B`) + zero-circularity
  `w0_b6`-tightened `1`-stream `findMSB` `W0` + Dual/Triple-Window Column-Packed
  `A0|A1` / `A0|A1|A2` `CoopMat` Verify + `16`-bit `Tail-CSR` + `MatrixBlockFibers`
  `lm_head` row-fiber argmax permutation architecture.

  Used by:
    - `proofs/LosslessSparseInt4.lean`
    - `proofs/LosslessSparseInt4/AxiomAudit.lean`
    - `engine/src/next_gen_codec/bitnest_1r.rs`
    - `gpu_vulkan/next_gen/gemm_bf16_mode_a_bitnest1r_coop.comp`
    - `gpu_vulkan/next_gen/gemv_bf16_draft_bitnest1r.comp`

  Calls:
    - `LosslessSparseInt4.NextGenCenteredRadix128Karatsuba`
    - `LosslessSparseInt4.NextGenHardWalls`
    - `LosslessSparseInt4.NextGenChainedPopcountAndBlockCauchySchwarz`
-/

import LosslessSparseInt4.NextGenCenteredRadix128Karatsuba
import LosslessSparseInt4.NextGenHardWalls
import LosslessSparseInt4.NextGenChainedPopcountAndBlockCauchySchwarz

namespace LosslessSparseInt4.NextGenBitNest1RKaratsuba

open LosslessSparseInt4.NextGenCenteredRadix128Karatsuba (
  centeredRadix128High
  centeredRadix128Low
  centered_radix128_sharp_sint8_iff_8383_8382
)
open LosslessSparseInt4.NextGenHardWalls (vecDot)

/-- `6`-octave pre-aligned signed `BF16` integer `(-1)^signBit * (128 + mantissa7) * 2^(5 - deltaExp)`. -/
def encodeSixOctaveBf16Signed (signBit : Bool) (deltaExp mantissa7 : Nat) : Int :=
  let magnitude : Int := ((128 + mantissa7 : Nat) : Int) * ((2 ^ (5 - deltaExp) : Nat) : Int)
  if signBit then -magnitude else magnitude

/-- `BitNest-1R` globally optimal nearest-multiple-of-`256` Draft quantizer `floor((weightSigned + 128) / 256)`. -/
def bitnest1rRoundedDraftQ6 (weightSigned : Int) : Int :=
  (weightSigned + 128) / 256

/-- `BitNest-1R` exact recovery of `centeredRadix128High` from `(draftQ6, highLimbLsb, lowLimbIsNeg)`. -/
def bitnest1rRecoverHighLimb (draftQ6 : Int) (highLimbLsb lowLimbIsNeg : Bool) : Int :=
  2 * draftQ6 + (if highLimbLsb then (if lowLimbIsNeg then 1 else -1) else 0)

/-- `BitNest-1R` branchless `BitVec 32` ALU recovery:
    `(draftQ6 << 1) + highLimbLsb * ((lowLimbIsNeg << 1) - 1)`. -/
def bitnest1rRecoverHighLimbBitVec32 (draftQ6Bv : BitVec 32) (highLimbLsb lowLimbIsNeg : Bool) : BitVec 32 :=
  let lsbWord : BitVec 32 := if highLimbLsb then 1#32 else 0#32
  let negWord : BitVec 32 := if lowLimbIsNeg then 1#32 else 0#32
  (draftQ6Bv <<< 1) + lsbWord * ((negWord <<< 1) - 1#32)

/-- `BitNest-1R` `6`-bit escape encoder for `16 <= |draftQ6| <= 32` (`code6 < 64`). -/
def encodeDraftQ6Escape6 (draftQ6 : Int) : Nat :=
  (if draftQ6 < 0 then 32 else 0) + (draftQ6.natAbs - 16)

/-- `BitNest-1R` `6`-bit escape decoder back to `[-32, -16] ∪ [+16, +32]`. -/
def decodeDraftQ6Escape6 (escapeCode6 : Nat) : Int :=
  let absEscaped : Int := ((16 + (escapeCode6 &&& 31) : Nat) : Int)
  if (escapeCode6 >>> 5) == 1 then -absEscaped else absEscaped

/-- **Theorem 1 (`bitnest1r_rounded_q6_and_esc6_bijection_exact`):**
    1. For ALL `weightSigned : Int`, `bitnest1rRecoverHighLimb` recovers `centeredRadix128High`
       identically, `draftQ6` is the globally optimal nearest multiple of `256`
       (`-128 <= weightSigned - 256 * draftQ6 <= 127`), `draftQ6 ∈ [-32, +32]` on `[-8160, +8160]`,
       and the branchless `BitVec 32` ALU expression matches `BitVec.ofInt 32 highLimb`.
    2. For ALL escaped values `16 <= |draftQ6| <= 32` (keeping `draftQ6 = ±32` inline),
       `encodeDraftQ6Escape6 draftQ6 < 64` and `decodeDraftQ6Escape6` round-trips identically. -/
theorem bitnest1r_rounded_q6_and_esc6_bijection_exact :
    (∀ weightSigned : Int,
      let highLimb := centeredRadix128High weightSigned;
      let lowLimb := centeredRadix128Low weightSigned;
      let draftQ6 := bitnest1rRoundedDraftQ6 weightSigned;
      let highLimbLsb := decide (highLimb % 2 = 1);
      let lowLimbIsNeg := decide (lowLimb < 0);
      bitnest1rRecoverHighLimb draftQ6 highLimbLsb lowLimbIsNeg = highLimb ∧
      (-128 ≤ weightSigned - 256 * draftQ6 ∧ weightSigned - 256 * draftQ6 ≤ 127) ∧
      (∀ candQ : Int, (weightSigned - 256 * draftQ6).natAbs ≤ (weightSigned - 256 * candQ).natAbs) ∧
      ((-8160 ≤ weightSigned ∧ weightSigned ≤ 8160) → -32 ≤ draftQ6 ∧ draftQ6 ≤ 32) ∧
      bitnest1rRecoverHighLimbBitVec32 (BitVec.ofInt 32 draftQ6) highLimbLsb lowLimbIsNeg =
        BitVec.ofInt 32 highLimb) ∧
    (∀ draftQ6 : Int, ((16 ≤ draftQ6 ∧ draftQ6 ≤ 32) ∨ (-32 ≤ draftQ6 ∧ draftQ6 ≤ -16)) →
      encodeDraftQ6Escape6 draftQ6 < 64 ∧
      decodeDraftQ6Escape6 (encodeDraftQ6Escape6 draftQ6) = draftQ6) := by
  constructor
  · intro weightSigned
    dsimp only []
    have hBase := centered_radix128_sharp_sint8_iff_8383_8382.1 weightSigned
    have hDecomp : weightSigned = 128 * centeredRadix128High weightSigned + centeredRadix128Low weightSigned :=
      hBase.1.symm
    have hLowLo : -64 ≤ centeredRadix128Low weightSigned := hBase.2.1
    have hLowHi : centeredRadix128Low weightSigned ≤ 63 := hBase.2.2
    have hRec : bitnest1rRecoverHighLimb (bitnest1rRoundedDraftQ6 weightSigned)
        (decide (centeredRadix128High weightSigned % 2 = 1))
        (decide (centeredRadix128Low weightSigned < 0)) = centeredRadix128High weightSigned := by
      unfold bitnest1rRecoverHighLimb bitnest1rRoundedDraftQ6
      have hMod2 : centeredRadix128High weightSigned % 2 = 0 ∨ centeredRadix128High weightSigned % 2 = 1 := by
        omega
      rcases hMod2 with hEven | hOdd
      · have hFalse : decide (centeredRadix128High weightSigned % 2 = 1) = false := by
          rw [hEven]; decide
        rw [hFalse]
        simp only [Bool.false_eq_true, ↓reduceIte, Int.add_zero]
        omega
      · have hTrue : decide (centeredRadix128High weightSigned % 2 = 1) = true := by
          rw [hOdd]; decide
        rw [hTrue]
        simp only [↓reduceIte]
        by_cases hNeg : centeredRadix128Low weightSigned < 0 <;> simp [hNeg] <;> omega
    refine ⟨hRec, ?_, ?_, ?_, ?_⟩
    · unfold bitnest1rRoundedDraftQ6; omega
    · intro candQ; unfold bitnest1rRoundedDraftQ6; omega
    · intro ⟨hLo, hHi⟩; unfold bitnest1rRoundedDraftQ6; omega
    · unfold bitnest1rRecoverHighLimbBitVec32
      have hShift : BitVec.ofInt 32 (bitnest1rRoundedDraftQ6 weightSigned) <<< 1 =
          BitVec.ofInt 32 (2 * bitnest1rRoundedDraftQ6 weightSigned) := by
        rw [BitVec.shiftLeft_eq_mul_twoPow]
        have hTwoPow : (BitVec.twoPow 32 1) = BitVec.ofInt 32 2 := by decide
        rw [hTwoPow, ← BitVec.ofInt_mul, Int.mul_comm]
      rw [hShift]
      cases hLsb : decide (centeredRadix128High weightSigned % 2 = 1) <;>
        cases hNeg : decide (centeredRadix128Low weightSigned < 0) <;>
        (have hRec' := hRec; rw [hLsb, hNeg] at hRec'; unfold bitnest1rRecoverHighLimb at hRec';
         simp only [Bool.false_eq_true, ↓reduceIte, Int.add_zero] at hRec' ⊢; rw [← hRec'])
      · rw [show (0#32 : BitVec 32) * ((0#32 <<< 1) - 1#32) = 0#32 by decide, BitVec.add_zero]
      · rw [show (0#32 : BitVec 32) * ((1#32 <<< 1) - 1#32) = 0#32 by decide, BitVec.add_zero]
      · rw [show (1#32 : BitVec 32) * ((0#32 <<< 1) - 1#32) = BitVec.ofInt 32 (-1) by decide, ← BitVec.ofInt_add]
      · rw [show (1#32 : BitVec 32) * ((1#32 <<< 1) - 1#32) = BitVec.ofInt 32 1 by decide, ← BitVec.ofInt_add]
  · intro draftQ6 hRange
    have hCheck : ∀ idx : Nat, idx < 65 →
        let candidateVal : Int := (idx : Int) - 32;
        ((16 ≤ candidateVal ∧ candidateVal ≤ 32) ∨ (-32 ≤ candidateVal ∧ candidateVal ≤ -16)) →
        encodeDraftQ6Escape6 candidateVal < 64 ∧
        decodeDraftQ6Escape6 (encodeDraftQ6Escape6 candidateVal) = candidateVal := by
      decide
    have hInst := hCheck (draftQ6 + 32).toNat (by omega)
    have hEq : ((draftQ6 + 32).toNat : Int) - 32 = draftQ6 := by omega
    rw [← hEq] at hRange ⊢
    exact hInst hRange

/-- `w0_b6`-tightened `1`-stream `findMSB` bit-width for `w0[5:0]`:
    `absHigh == 0 -> 0`, else `6 - Nat.log2 (absHigh - 1 + sameSignFlag)` (`Nat.log2 0 = 0` matches `max(findMSB(0), 0)`). -/
def bitnest1rTightLowMagBits (absHigh : Nat) (sameSignFlag : Bool) : Nat :=
  if absHigh = 0 then 0
  else 6 - Nat.log2 (absHigh - 1 + (if sameSignFlag then 1 else 0))

/-- Pack top `magBits` bits of `w0[5:0]` into `Buffer 2` single-stream `W0`. -/
def packBitnest1rLowMagBits (lowLimb : Int) (magBits : Nat) : Nat :=
  if magBits = 0 then 0
  else (((BitVec.ofInt 7 lowLimb).toNat &&& 63) >>> (6 - magBits))

/-- Exact Spec 04 §3 `BitVec 32` unpack of `radix128_low` from `(magBits, topMagBits, lowLimbIsNeg)`
    with mandatory `& 0x3Fu` mask and `shift < 32` shift-UB guard. -/
def unpackBitnest1rLowLimb (magBits topMagBits : Nat) (lowLimbIsNeg : Bool) : Int :=
  let lowU6 : Nat :=
    if magBits = 0 then 0
    else ((topMagBits <<< (6 - magBits)) &&& 63)
  (lowU6 : Int) - (if lowLimbIsNeg then 64 else 0)

/-- **Theorem 2 (`bitnest1r_w0_b6_tightened_findmsb_bitvec32_unpack_exact`):**
    Mechanically verifies across ALL `1,537` states (`1,536` `6`-octave `BF16` states + `z = 0`):
    1. `magBits = bitnest1rTightLowMagBits |w1| sameSign ≤ 6` (hence `6 - magBits < 32`, `0` shift-UB).
    2. `((2 ^ (6 - magBits) : Nat) : Int) ∣ lowLimb` (`w0_b6`-tightened divisibility with `0` circularity).
    3. `topMagBits < 2 ^ magBits` and `unpackBitnest1rLowLimb magBits topMagBits lowNeg = lowLimb`
       (`100%` bit-exact `w0` recovery matching Spec 04 §3 `L164–174`). -/
theorem bitnest1r_w0_b6_tightened_findmsb_bitvec32_unpack_exact :
    (∀ (signBit : Bool) (deltaExp mantissa7 : Nat), deltaExp ≤ 5 → mantissa7 < 128 →
      let weightSigned := encodeSixOctaveBf16Signed signBit deltaExp mantissa7;
      let highLimb := centeredRadix128High weightSigned;
      let lowLimb := centeredRadix128Low weightSigned;
      let lowNeg := decide (lowLimb < 0);
      let sameSign := decide (lowNeg = decide (highLimb < 0));
      let magBits := bitnest1rTightLowMagBits highLimb.natAbs sameSign;
      let topMagBits := packBitnest1rLowMagBits lowLimb magBits;
      magBits ≤ 6 ∧
      6 - magBits < 32 ∧
      ((2 ^ (6 - magBits) : Nat) : Int) ∣ lowLimb ∧
      topMagBits < 2 ^ magBits ∧
      unpackBitnest1rLowLimb magBits topMagBits lowNeg = lowLimb) ∧
    (let zeroHigh := centeredRadix128High 0;
     let zeroLow := centeredRadix128Low 0;
     let zeroNeg := decide (zeroLow < 0);
     let zeroSame := decide (zeroNeg = decide (zeroHigh < 0));
     let zeroBits := bitnest1rTightLowMagBits zeroHigh.natAbs zeroSame;
     zeroBits = 0 ∧ unpackBitnest1rLowLimb zeroBits 0 zeroNeg = zeroLow) := by
  refine ⟨?_, by decide⟩
  intro signBit deltaExp mantissa7 hDelta hMant
  have hAll : ∀ (sgn : Bool) (dFin : Fin 6) (mFin : Fin 128),
      let weightSigned := encodeSixOctaveBf16Signed sgn dFin.val mFin.val;
      let highLimb := centeredRadix128High weightSigned;
      let lowLimb := centeredRadix128Low weightSigned;
      let lowNeg := decide (lowLimb < 0);
      let sameSign := decide (lowNeg = decide (highLimb < 0));
      let magBits := bitnest1rTightLowMagBits highLimb.natAbs sameSign;
      let topMagBits := packBitnest1rLowMagBits lowLimb magBits;
      magBits ≤ 6 ∧
      6 - magBits < 32 ∧
      lowLimb % ((2 ^ (6 - magBits) : Nat) : Int) = 0 ∧
      topMagBits < 2 ^ magBits ∧
      unpackBitnest1rLowLimb magBits topMagBits lowNeg = lowLimb := by
    decide
  have hInst := hAll signBit ⟨deltaExp, by omega⟩ ⟨mantissa7, hMant⟩
  refine ⟨hInst.1, hInst.2.1, Int.dvd_of_emod_eq_zero hInst.2.2.1, hInst.2.2.2.1, hInst.2.2.2.2⟩

private theorem vecDot_linear_combine (numCols : Nat) (weightVec actVecA actVecB : Nat → Int)
    (scaleA scaleB : Int) :
    vecDot weightVec (fun colIdx => scaleA * actVecA colIdx + scaleB * actVecB colIdx) numCols =
      scaleA * vecDot weightVec actVecA numCols + scaleB * vecDot weightVec actVecB numCols := by
  induction numCols with
  | zero => simp [vecDot]
  | succ prevCols ih =>
    simp only [vecDot, ih]
    have hDist :
        weightVec prevCols * (scaleA * actVecA prevCols + scaleB * actVecB prevCols) =
          scaleA * (weightVec prevCols * actVecA prevCols) +
          scaleB * (weightVec prevCols * actVecB prevCols) := by
      rw [Int.mul_add]
      have hLeft : weightVec prevCols * (scaleA * actVecA prevCols) =
          scaleA * (weightVec prevCols * actVecA prevCols) := by
        rw [← Int.mul_assoc, Int.mul_comm (weightVec prevCols) scaleA, Int.mul_assoc]
      have hRight : weightVec prevCols * (scaleB * actVecB prevCols) =
          scaleB * (weightVec prevCols * actVecB prevCols) := by
        rw [← Int.mul_assoc, Int.mul_comm (weightVec prevCols) scaleB, Int.mul_assoc]
      rw [hLeft, hRight]
    rw [hDist, Int.mul_add, Int.mul_add]
    omega

/-- Pack `16`-bit `Tail-CSR` entry `(colInBlk64 << 10) | (signBit << 9) | ((deltaExp - 6) << 7) | mantissa7`. -/
def packTailCsrEntry16 (colInBlk64 : Nat) (signBit : Bool) (deltaExp mantissa7 : Nat) : Nat :=
  (colInBlk64 <<< 10) ||| ((if signBit then 1 else 0) <<< 9) ||| ((deltaExp - 6) <<< 7) ||| mantissa7

private theorem nat_shiftLeft_or_eq_add (hi lo shift : Nat) (hLo : lo < 2 ^ shift) :
    (hi <<< shift) ||| lo = hi * 2 ^ shift + lo := by
  apply Nat.eq_of_testBit_eq
  intro bitIdx
  rw [Nat.testBit_or, Nat.testBit_shiftLeft, Nat.testBit_eq_decide_div_mod_eq]
  by_cases hLt : bitIdx < shift
  · have hNotGe : ¬(shift ≤ bitIdx) := by omega
    simp only [hNotGe, decide_false, Bool.false_and, Bool.false_or, Nat.testBit_eq_decide_div_mod_eq]
    have hPow : 2 ^ shift = 2 ^ bitIdx * 2 ^ (shift - bitIdx) := by
      rw [← Nat.pow_add, show bitIdx + (shift - bitIdx) = shift by omega]
    have hDiv : (hi * 2 ^ shift + lo) / 2 ^ bitIdx = hi * 2 ^ (shift - bitIdx) + lo / 2 ^ bitIdx := by
      rw [hPow, ← Nat.mul_assoc, Nat.mul_comm hi (2 ^ bitIdx), Nat.mul_assoc,
          Nat.mul_add_div (Nat.pow_pos (by decide : 0 < 2))]
    have hEven : ∃ qPow, 2 ^ (shift - bitIdx) = 2 * qPow := by
      cases hDiff : shift - bitIdx with
      | zero => omega
      | succ rem => exact ⟨2 ^ rem, by rw [Nat.pow_succ']⟩
    rcases hEven with ⟨qPow, hqPow⟩
    rw [hDiv, hqPow, Nat.mul_left_comm]
    have hMod : (2 * (hi * qPow) + lo / 2 ^ bitIdx) % 2 = (lo / 2 ^ bitIdx) % 2 := by omega
    rw [hMod]
  · have hGe : shift ≤ bitIdx := by omega
    have hLoZero : lo.testBit bitIdx = false :=
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hLo (Nat.pow_le_pow_right (by decide) hGe))
    simp only [hGe, decide_true, Bool.true_and, hLoZero, Bool.or_false, Nat.testBit_eq_decide_div_mod_eq]
    have hPow : 2 ^ bitIdx = 2 ^ shift * 2 ^ (bitIdx - shift) := by
      rw [← Nat.pow_add, show shift + (bitIdx - shift) = bitIdx by omega]
    have hDiv : (hi * 2 ^ shift + lo) / 2 ^ bitIdx = hi / 2 ^ (bitIdx - shift) := by
      rw [hPow, ← Nat.div_div_eq_div_mul, Nat.mul_comm hi (2 ^ shift),
          Nat.mul_add_div (Nat.pow_pos (by decide : 0 < 2)), Nat.div_eq_of_lt hLo, Nat.add_zero]
    rw [hDiv]

/-- **Theorem 3 (`bitnest1r_colpacked_a0a1_coopmat_and_tail16_exact`):**
    1. **Dual-Window `A0|A1` Column-Packed `CoopMat` (`N <= 8`):** Packing `A0` into `cols 0..7`
       and `A1` into `cols 8..15` yields exact Phase-4 fold `64 * C[t] + C[t + 8]`.
    2. **Triple-Window `A0|A1|A2` Column-Packed `CoopMat` (`N <= 4`):** Packing `A0` (`0..3`),
       `A1` (`4..7`), `A2` (`8..11`) yields exact Phase-4 fold `4096 * C[t] + 64 * C[t + 4] + C[t + 8]`.
    3. **`16`-Bit `Tail-CSR` Bijection:** For `colInBlk64 < 64`, `6 <= deltaExp <= 9`, `mantissa7 < 128`,
       `packTailCsrEntry16 < 65536` and bit-field extraction recovers all `4` fields identically. -/
theorem bitnest1r_colpacked_a0a1_coopmat_and_tail16_exact
    (numCols : Nat) (weightVec : Nat → Int) (actWin0 actWin1 actWin2 : Nat → Nat → Int) :
    let packedDual : Nat → Nat → Int := fun colIdx matCol =>
      if matCol < 8 then actWin0 colIdx matCol else actWin1 colIdx (matCol - 8);
    let packedTriple : Nat → Nat → Int := fun colIdx matCol =>
      if matCol < 4 then actWin0 colIdx matCol
      else if matCol < 8 then actWin1 colIdx (matCol - 4)
      else actWin2 colIdx (matCol - 8);
    (∀ tokenCol : Nat, tokenCol < 8 →
      64 * vecDot weightVec (fun colIdx => packedDual colIdx tokenCol) numCols +
        vecDot weightVec (fun colIdx => packedDual colIdx (tokenCol + 8)) numCols =
        vecDot weightVec (fun colIdx => 64 * actWin0 colIdx tokenCol + actWin1 colIdx tokenCol) numCols) ∧
    (∀ tokenCol : Nat, tokenCol < 4 →
      4096 * vecDot weightVec (fun colIdx => packedTriple colIdx tokenCol) numCols +
        64 * vecDot weightVec (fun colIdx => packedTriple colIdx (tokenCol + 4)) numCols +
        vecDot weightVec (fun colIdx => packedTriple colIdx (tokenCol + 8)) numCols =
        vecDot weightVec (fun colIdx =>
          4096 * actWin0 colIdx tokenCol + 64 * actWin1 colIdx tokenCol + actWin2 colIdx tokenCol) numCols) ∧
    (∀ (colInBlk64 : Nat) (signBit : Bool) (deltaExp mantissa7 : Nat),
      colInBlk64 < 64 → 6 ≤ deltaExp → deltaExp ≤ 9 → mantissa7 < 128 →
      let entry16 := packTailCsrEntry16 colInBlk64 signBit deltaExp mantissa7;
      entry16 < 65536 ∧
      ((entry16 >>> 10) &&& 63) = colInBlk64 ∧
      (((entry16 >>> 9) &&& 1) = 1 ↔ signBit = true) ∧
      (((entry16 >>> 7) &&& 3) + 6) = deltaExp ∧
      (entry16 &&& 127) = mantissa7) := by
  dsimp only []
  refine ⟨?_, ?_, ?_⟩
  · intro tokenCol hTok
    have hWin0 : (fun colIdx => if tokenCol < 8 then actWin0 colIdx tokenCol
        else actWin1 colIdx (tokenCol - 8)) = (fun colIdx => actWin0 colIdx tokenCol) := by
      funext colIdx; simp [hTok]
    have hWin1 : (fun colIdx => if tokenCol + 8 < 8 then actWin0 colIdx (tokenCol + 8)
        else actWin1 colIdx (tokenCol + 8 - 8)) = (fun colIdx => actWin1 colIdx tokenCol) := by
      funext colIdx
      have hNotLt : ¬(tokenCol + 8 < 8) := by omega
      have hSub : tokenCol + 8 - 8 = tokenCol := by omega
      simp [hNotLt, hSub]
    rw [hWin0, hWin1]
    have hLin := vecDot_linear_combine numCols weightVec
      (fun colIdx => actWin0 colIdx tokenCol) (fun colIdx => actWin1 colIdx tokenCol) 64 1
    simpa [Int.one_mul] using hLin.symm
  · intro tokenCol hTok
    have hWin0 : (fun colIdx => if tokenCol < 4 then actWin0 colIdx tokenCol
        else if tokenCol < 8 then actWin1 colIdx (tokenCol - 4)
        else actWin2 colIdx (tokenCol - 8)) = (fun colIdx => actWin0 colIdx tokenCol) := by
      funext colIdx; simp [hTok]
    have hWin1 : (fun colIdx => if tokenCol + 4 < 4 then actWin0 colIdx (tokenCol + 4)
        else if tokenCol + 4 < 8 then actWin1 colIdx (tokenCol + 4 - 4)
        else actWin2 colIdx (tokenCol + 4 - 8)) = (fun colIdx => actWin1 colIdx tokenCol) := by
      funext colIdx
      have hNot4 : ¬(tokenCol + 4 < 4) := by omega
      have hLt8 : tokenCol + 4 < 8 := by omega
      have hSub : tokenCol + 4 - 4 = tokenCol := by omega
      simp [hNot4, hLt8, hSub]
    have hWin2 : (fun colIdx => if tokenCol + 8 < 4 then actWin0 colIdx (tokenCol + 8)
        else if tokenCol + 8 < 8 then actWin1 colIdx (tokenCol + 8 - 4)
        else actWin2 colIdx (tokenCol + 8 - 8)) = (fun colIdx => actWin2 colIdx tokenCol) := by
      funext colIdx
      have hNot4 : ¬(tokenCol + 8 < 4) := by omega
      have hNot8 : ¬(tokenCol + 8 < 8) := by omega
      have hSub : tokenCol + 8 - 8 = tokenCol := by omega
      simp [hNot4, hNot8, hSub]
    rw [hWin0, hWin1, hWin2]
    have hLin1 := vecDot_linear_combine numCols weightVec
      (fun colIdx => actWin0 colIdx tokenCol) (fun colIdx => actWin1 colIdx tokenCol) 4096 64
    have hLin2 := vecDot_linear_combine numCols weightVec
      (fun colIdx => 4096 * actWin0 colIdx tokenCol + 64 * actWin1 colIdx tokenCol)
      (fun colIdx => actWin2 colIdx tokenCol) 1 1
    rw [Int.one_mul, Int.one_mul] at hLin2
    rw [hLin1] at hLin2
    simpa [Int.one_mul] using hLin2.symm
  · intro colInBlk64 signBit deltaExp mantissa7 hCol hDeltaLo hDeltaHi hMant
    let signNat : Nat := if signBit then 1 else 0
    let deltaOff : Nat := deltaExp - 6
    have hSignLt : signNat < 2 := by dsimp [signNat]; cases signBit <;> decide
    have hOffLt : deltaOff < 4 := by omega
    have hEntryEq : packTailCsrEntry16 colInBlk64 signBit deltaExp mantissa7 =
        colInBlk64 * 1024 + signNat * 512 + deltaOff * 128 + mantissa7 := by
      unfold packTailCsrEntry16
      have hStep1 : (colInBlk64 <<< 1) ||| signNat = colInBlk64 * 2 + signNat :=
        nat_shiftLeft_or_eq_add colInBlk64 signNat 1 (by omega)
      have hStep2 : ((colInBlk64 * 2 + signNat) <<< 2) ||| deltaOff =
          (colInBlk64 * 2 + signNat) * 4 + deltaOff :=
        nat_shiftLeft_or_eq_add _ deltaOff 2 (by omega)
      have hStep3 : (((colInBlk64 * 2 + signNat) * 4 + deltaOff) <<< 7) ||| mantissa7 =
          ((colInBlk64 * 2 + signNat) * 4 + deltaOff) * 128 + mantissa7 :=
        nat_shiftLeft_or_eq_add _ mantissa7 7 (by omega)
      have hReassoc : ((colInBlk64 <<< 10) ||| (signNat <<< 9) ||| (deltaOff <<< 7) ||| mantissa7) =
          ((((colInBlk64 <<< 1) ||| signNat) <<< 2) ||| deltaOff) <<< 7 ||| mantissa7 := by
        apply Nat.eq_of_testBit_eq
        intro bitIdx
        simp only [Nat.testBit_or, Nat.testBit_shiftLeft]
        by_cases h10 : 10 ≤ bitIdx
        · simp [h10, show 9 ≤ bitIdx by omega, show 7 ≤ bitIdx by omega,
                show 2 ≤ bitIdx - 7 by omega, show bitIdx - 7 - 2 = bitIdx - 9 by omega,
                show 1 ≤ bitIdx - 9 by omega, show bitIdx - 9 - 1 = bitIdx - 10 by omega]
        · by_cases h9 : 9 ≤ bitIdx
          · simp [h10, h9, show 7 ≤ bitIdx by omega, show 2 ≤ bitIdx - 7 by omega,
                  show bitIdx - 7 - 2 = bitIdx - 9 by omega, show ¬(1 ≤ bitIdx - 9) by omega]
          · by_cases h7 : 7 ≤ bitIdx
            · simp [h10, h9, h7, show ¬(2 ≤ bitIdx - 7) by omega]
            · simp [h10, h9, h7]
      rw [hReassoc, hStep1, hStep2, hStep3]; omega
    rw [hEntryEq]
    have hAnd63 : ∀ x : Nat, x &&& 63 = x % 64 := fun x => Nat.and_two_pow_sub_one_eq_mod x 6
    have hAnd1 : ∀ x : Nat, x &&& 1 = x % 2 := fun x => Nat.and_two_pow_sub_one_eq_mod x 1
    have hAnd3 : ∀ x : Nat, x &&& 3 = x % 4 := fun x => Nat.and_two_pow_sub_one_eq_mod x 2
    have hAnd127 : ∀ x : Nat, x &&& 127 = x % 128 := fun x => Nat.and_two_pow_sub_one_eq_mod x 7
    rw [Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow,
        hAnd63, hAnd1, hAnd3, hAnd127]
    refine ⟨by omega, by omega, ?_, by omega, by omega⟩
    dsimp [signNat]; cases signBit <;> simp <;> omega

/-- **Theorem 4 (`bitnest1r_matrix_block_fibers_argmax_and_swar_add_exact`):**
    1. **`MatrixBlockFibers` `lm_head` Argmax Permutation Invariance (`0` Flips):**
       For any bijection `(perm, invPerm)` on `Fin vocabSize`, maximizing `score (perm rowIdx)`
       over sorted rows yields an exact global maximizer `perm sortedBest` of `score`.
    2. **`3`-Op Carry-Free `BitVec 8` Lane Addition (`0` Cross-Lane Carry):**
       `((byteA & 0x7F) + (byteB & 0x7F)) ^ ((byteA ^ byteB) & 0x80) = byteA + byteB`
       for all `byteA, byteB : BitVec 8` (hence `4` parallel lanes in `BitVec 32` have `0` cross-lane carry). -/
theorem bitnest1r_matrix_block_fibers_argmax_and_swar_add_exact :
    (∀ (vocabSize : Nat) (perm invPerm : Fin vocabSize → Fin vocabSize),
      (∀ origIdx : Fin vocabSize, perm (invPerm origIdx) = origIdx) →
      ∀ (score : Fin vocabSize → Int) (sortedBest : Fin vocabSize),
      (∀ sortedIdx : Fin vocabSize, score (perm sortedIdx) ≤ score (perm sortedBest)) →
      ∀ origIdx : Fin vocabSize, score origIdx ≤ score (perm sortedBest)) ∧
    (∀ (byteA byteB : BitVec 8),
      ((byteA &&& 0x7F#8) + (byteB &&& 0x7F#8)) ^^^ ((byteA ^^^ byteB) &&& 0x80#8) =
        byteA + byteB) := by
  constructor
  · intro vocabSize perm invPerm hRightInv score sortedBest hMax origIdx
    have hBound := hMax (invPerm origIdx)
    rw [hRightInv origIdx] at hBound
    exact hBound
  · intro byteA byteB
    apply BitVec.eq_of_toNat_eq
    apply Nat.eq_of_testBit_eq
    intro bitIdx
    have hA : byteA.toNat < 256 := byteA.isLt
    have hB : byteB.toNat < 256 := byteB.isLt
    have hAnd7F : ∀ x : BitVec 8, (x &&& 0x7F#8).toNat = x.toNat % 128 := fun x => by
      rw [BitVec.toNat_and]; exact Nat.and_two_pow_sub_one_eq_mod x.toNat 7
    rw [BitVec.toNat_xor, BitVec.toNat_and, BitVec.toNat_xor, BitVec.toNat_add, BitVec.toNat_add,
        hAnd7F, hAnd7F, Nat.testBit_xor, Nat.testBit_and, Nat.testBit_xor]
    by_cases hLt7 : bitIdx < 7
    · have h80Zero : (0x80#8).toNat.testBit bitIdx = false := by
        have hFin : ∀ i : Fin 7, (0x80#8).toNat.testBit i.val = false := by decide
        exact hFin ⟨bitIdx, hLt7⟩
      rw [h80Zero, Bool.and_false, Bool.xor_false,
          Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq]
      have hDivMod : ∀ n : Nat, (n / 2 ^ bitIdx) % 2 = ((n % 128) / 2 ^ bitIdx) % 2 := by
        intro n
        have h128 : 128 = 2 ^ bitIdx * 2 ^ (7 - bitIdx) := by
          rw [← Nat.pow_add, show bitIdx + (7 - bitIdx) = 7 by omega]
        have hEven : ∃ qPow, 2 ^ (7 - bitIdx) = 2 * qPow := by
          cases hDiff : 7 - bitIdx with
          | zero => omega
          | succ rem => exact ⟨2 ^ rem, by rw [Nat.pow_succ']⟩
        rcases hEven with ⟨qPow, hqPow⟩
        have hSplit : n = 2 ^ bitIdx * (2 * (qPow * (n / 128))) + n % 128 := by
          have hBase := (Nat.div_add_mod n 128).symm
          have hMul : 128 * (n / 128) = 2 ^ bitIdx * (2 * (qPow * (n / 128))) := by
            rw [h128, hqPow, Nat.mul_assoc, Nat.mul_assoc]
          rw [hMul] at hBase
          exact hBase
        have hDivEq : n / 2 ^ bitIdx = 2 * (qPow * (n / 128)) + (n % 128) / 2 ^ bitIdx := by
          have hStep := Nat.mul_add_div (Nat.pow_pos (by decide : 0 < 2) : 0 < 2 ^ bitIdx)
            (2 * (qPow * (n / 128))) (n % 128)
          rw [← hSplit] at hStep
          exact hStep
        rw [hDivEq]; omega
      rw [hDivMod ((byteA.toNat % 128 + byteB.toNat % 128) % 2 ^ 8),
          hDivMod ((byteA.toNat + byteB.toNat) % 2 ^ 8)]
      have hModEq : ((byteA.toNat % 128 + byteB.toNat % 128) % 2 ^ 8) % 128 =
          ((byteA.toNat + byteB.toNat) % 2 ^ 8) % 128 := by omega
      rw [hModEq]
    · by_cases hEq7 : bitIdx = 7
      · subst hEq7
        have h80One : (0x80#8).toNat.testBit 7 = true := by decide
        rw [h80One, Bool.and_true,
            Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq,
            Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq]
        have hA7 : byteA.toNat / 128 = 0 ∨ byteA.toNat / 128 = 1 := by omega
        have hB7 : byteB.toNat / 128 = 0 ∨ byteB.toNat / 128 = 1 := by omega
        have hC : (byteA.toNat % 128 + byteB.toNat % 128) / 128 = 0 ∨
            (byteA.toNat % 128 + byteB.toNat % 128) / 128 = 1 := by omega
        have hSum7 : ((byteA.toNat + byteB.toNat) % 2 ^ 8) / 128 =
            ((byteA.toNat % 128 + byteB.toNat % 128) / 128 +
              byteA.toNat / 128 + byteB.toNat / 128) % 2 := by omega
        have hLo7 : ((byteA.toNat % 128 + byteB.toNat % 128) % 2 ^ 8) / 128 =
            (byteA.toNat % 128 + byteB.toNat % 128) / 128 := by omega
        rw [show (2 ^ 7 : Nat) = 128 by decide, hSum7, hLo7]
        rcases hC with hC | hC <;> rcases hA7 with hA7 | hA7 <;> rcases hB7 with hB7 | hB7 <;>
          simp [hC, hA7, hB7]
      · have hGe8 : 8 ≤ bitIdx := by omega
        have h80Zero : (0x80#8).toNat.testBit bitIdx = false :=
          Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by decide : (0x80#8).toNat < 2 ^ 8)
            (Nat.pow_le_pow_right (by decide) hGe8))
        have hZero1 : ((byteA.toNat % 128 + byteB.toNat % 128) % 2 ^ 8).testBit bitIdx = false :=
          Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by omega) (Nat.pow_le_pow_right (by decide) hGe8))
        have hZero2 : ((byteA.toNat + byteB.toNat) % 2 ^ 8).testBit bitIdx = false :=
          Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by omega) (Nat.pow_le_pow_right (by decide) hGe8))
        rw [h80Zero, hZero1, hZero2]; simp

/-! ## 5. Zero-Straddle `5`-Bitplane Coalesced `Buffer 1` Bijection & `3`-Op Escape Mask (`Core Rule 13`) -/

/-- Recursive `Nat` bitplane accumulator for lanes `0 .. n - 1`. -/
def bitNest1RPackBitplaneNat (codes : Fin 32 → Nat) (planeIdx : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 =>
    let rest := bitNest1RPackBitplaneNat codes planeIdx n
    if hLt : n < 32 then
      if (codes ⟨n, hLt⟩).testBit planeIdx then rest + 2 ^ n else rest
    else rest

/-- Pack bit `planeIdx ∈ {0..4}` of `32` `5`-bit codes (`codes : Fin 32 → Nat`) into a `32`-bit word. -/
def bitNest1RPackBitplane32 (codes : Fin 32 → Nat) (planeIdx : Nat) : BitVec 32 :=
  BitVec.ofNat 32 (bitNest1RPackBitplaneNat codes planeIdx 32)

private theorem packBitplaneNat_lt (codes : Fin 32 → Nat) (planeIdx : Nat) :
    ∀ n : Nat, bitNest1RPackBitplaneNat codes planeIdx n < 2 ^ n
  | 0 => by simp [bitNest1RPackBitplaneNat]
  | n + 1 => by
    have ih := packBitplaneNat_lt codes planeIdx n
    have hPow : 2 ^ (n + 1) = 2 ^ n + 2 ^ n := by rw [Nat.pow_succ]; omega
    unfold bitNest1RPackBitplaneNat
    dsimp only []
    split <;> try split
    · omega
    · omega
    · omega

private theorem packBitplaneNat_testBit (codes : Fin 32 → Nat) (planeIdx : Nat) :
    ∀ (n i : Nat),
      (bitNest1RPackBitplaneNat codes planeIdx n).testBit i =
        if hIn : i < n ∧ i < 32 then (codes ⟨i, hIn.2⟩).testBit planeIdx else false
  | 0, i => by simp [bitNest1RPackBitplaneNat]
  | n + 1, i => by
    have ih := packBitplaneNat_testBit codes planeIdx n i
    have hRestLt : bitNest1RPackBitplaneNat codes planeIdx n < 2 ^ n :=
      packBitplaneNat_lt codes planeIdx n
    unfold bitNest1RPackBitplaneNat
    by_cases hLt32 : n < 32
    · simp only [hLt32, ↓reduceDIte]
      by_cases hBit : (codes ⟨n, hLt32⟩).testBit planeIdx = true
      · simp only [hBit, ↓reduceIte]
        have hAddBit : (bitNest1RPackBitplaneNat codes planeIdx n + 2 ^ n).testBit i =
            ((bitNest1RPackBitplaneNat codes planeIdx n).testBit i || decide (i = n)) := by
          have hOr : bitNest1RPackBitplaneNat codes planeIdx n + 2 ^ n =
              (bitNest1RPackBitplaneNat codes planeIdx n) ||| (2 ^ n) := by
            have hStep := Nat.two_pow_add_eq_or_of_lt hRestLt 1
            rw [Nat.mul_one] at hStep
            rw [Nat.add_comm, hStep, Nat.or_comm]
          rw [hOr, Nat.testBit_or, Nat.testBit_two_pow]
          have hEqSym : decide (n = i) = decide (i = n) := by
            by_cases hEq : i = n
            · subst hEq; rfl
            · have hNe : ¬(n = i) := fun h => hEq h.symm
              simp [hEq, hNe]
          rw [hEqSym]
        rw [hAddBit, ih]
        by_cases hEq : i = n
        · subst hEq
          have hNotLt : ¬(i < i) := by omega
          simp [hNotLt, hLt32, hBit]
        · have hDec : decide (i = n) = false := decide_eq_false hEq
          rw [hDec, Bool.or_false]
          by_cases hIn : i < n ∧ i < 32
          · have hIn' : i < n + 1 ∧ i < 32 := ⟨by omega, hIn.2⟩
            simp [hIn, hIn']
          · have hIn' : ¬(i < n + 1 ∧ i < 32) := by omega
            simp [hIn, hIn']
      · simp only [hBit, Bool.false_eq_true, ↓reduceIte]
        rw [ih]
        by_cases hEq : i = n
        · subst hEq
          have hNotLt : ¬(i < i) := by omega
          have hIn' : i < i + 1 ∧ i < 32 := ⟨by omega, hLt32⟩
          simp [hNotLt, hIn', hBit]
        · by_cases hIn : i < n ∧ i < 32
          · have hIn' : i < n + 1 ∧ i < 32 := ⟨by omega, hIn.2⟩
            simp [hIn, hIn']
          · have hIn' : ¬(i < n + 1 ∧ i < 32) := by omega
            simp [hIn, hIn']
    · simp only [hLt32, ↓reduceDIte]
      rw [ih]
      by_cases hIn : i < n ∧ i < 32
      · have hIn' : i < n + 1 ∧ i < 32 := ⟨by omega, hIn.2⟩
        simp [hIn, hIn']
      · have hIn' : ¬(i < n + 1 ∧ i < 32) := by omega
        simp [hIn, hIn']

/-- Extract bit `laneIdx` from `5` coalesced bitplane words (`0` word straddles) into a `5`-bit Nat. -/
def bitNest1RUnpack5Bitplanes (planes : Fin 5 → BitVec 32) (laneIdx : Fin 32) : Nat :=
  (if (planes 0).getLsbD laneIdx.val then 1 else 0) +
  (if (planes 1).getLsbD laneIdx.val then 2 else 0) +
  (if (planes 2).getLsbD laneIdx.val then 4 else 0) +
  (if (planes 3).getLsbD laneIdx.val then 8 else 0) +
  (if (planes 4).getLsbD laneIdx.val then 16 else 0)

/-- `3`-op SIMD escape-sentinel bitmask across `32` lanes:
    `escape_mask = plane4 & ~(plane3 | plane2 | plane1 | plane0)` detects `code5 == 16` (`-16` sentinel). -/
def bitNest1RBitplaneEscapeMask32 (planes : Fin 5 → BitVec 32) : BitVec 32 :=
  planes 4 &&& ~~~(planes 3 ||| planes 2 ||| planes 1 ||| planes 0)

/-- Tile word index inside `dense_q6_words[160]` for `(bitPlane, kHalf, rowLocal)`:
    `half_row_idx = (kHalf << 4) | rowLocal`, `word_idx = bitPlane * 32 + half_row_idx`. -/
def bitNest1RBitplaneWordIdx (bitPlane : Fin 5) (kHalf : Fin 2) (rowLocal : Fin 16) : Nat :=
  bitPlane.val * 32 + (kHalf.val * 16 + rowLocal.val)

private theorem nat_lt32_reconstruct_5bits (code5 : Nat) (hLt : code5 < 32) :
    (if code5.testBit 0 then 1 else 0) +
    (if code5.testBit 1 then 2 else 0) +
    (if code5.testBit 2 then 4 else 0) +
    (if code5.testBit 3 then 8 else 0) +
    (if code5.testBit 4 then 16 else 0) = code5 := by
  have hAll : ∀ c : Fin 32,
      (if c.val.testBit 0 then 1 else 0) +
      (if c.val.testBit 1 then 2 else 0) +
      (if c.val.testBit 2 then 4 else 0) +
      (if c.val.testBit 3 then 8 else 0) +
      (if c.val.testBit 4 then 16 else 0) = c.val := by decide
  exact hAll ⟨code5, hLt⟩

private theorem nat_lt32_escape16_iff (code5 : Nat) (hLt : code5 < 32) :
    (code5.testBit 4 && !(code5.testBit 3 || code5.testBit 2 || code5.testBit 1 || code5.testBit 0)) =
      decide (code5 = 16) := by
  have hAll : ∀ c : Fin 32,
      (c.val.testBit 4 && !(c.val.testBit 3 || c.val.testBit 2 || c.val.testBit 1 || c.val.testBit 0)) =
        decide (c.val = 16) := by decide
  exact hAll ⟨code5, hLt⟩

/-- **Theorem 5 (`bitnest1r_5bitplane_coalesced_pack_unpack_exact`):**
    Formalizes the `#845/#849/#851/#854` `0`-straddle `5`-bitplane coalesced `Buffer 1` layout:
    1. **Exact `0`-Straddle Round-Trip Bijection:** For every `32`-lane vector of `5`-bit codes
       `codes : Fin 32 → Nat` (`codes j < 32`), unpacking the `5` coalesced `BitVec 32` bitplanes
       recovers `codes laneIdx` identically for every `laneIdx : Fin 32`.
    2. **Exact `3`-Op Escape Sentinel Mask:** Bit `laneIdx` of
       `plane4 &&& ~~~(plane3 ||| plane2 ||| plane1 ||| plane0)` is `true` iff `codes laneIdx = 16`.
    3. **Exact `160`-Word Collision-Free Tile Indexing:** `bitPlane * 32 + (kHalf * 16 + rowLocal) < 160`
       and is injective across all `(bitPlane, kHalf, rowLocal) ∈ Fin 5 × Fin 2 × Fin 16`. -/
theorem bitnest1r_5bitplane_coalesced_pack_unpack_exact
    (codes : Fin 32 → Nat) (hCodes : ∀ laneIdx : Fin 32, codes laneIdx < 32) :
    let planes : Fin 5 → BitVec 32 := fun planeIdx => bitNest1RPackBitplane32 codes planeIdx.val
    (∀ laneIdx : Fin 32, bitNest1RUnpack5Bitplanes planes laneIdx = codes laneIdx) ∧
    (∀ laneIdx : Fin 32,
      (bitNest1RBitplaneEscapeMask32 planes).getLsbD laneIdx.val = decide (codes laneIdx = 16)) ∧
    (∀ (p1 p2 : Fin 5) (h1 h2 : Fin 2) (r1 r2 : Fin 16),
      bitNest1RBitplaneWordIdx p1 h1 r1 < 160 ∧
      (bitNest1RBitplaneWordIdx p1 h1 r1 = bitNest1RBitplaneWordIdx p2 h2 r2 →
        p1 = p2 ∧ h1 = h2 ∧ r1 = r2)) := by
  dsimp only []
  have hPlaneBit : ∀ (planeIdx : Fin 5) (laneIdx : Fin 32),
      (bitNest1RPackBitplane32 codes planeIdx.val).getLsbD laneIdx.val =
        (codes laneIdx).testBit planeIdx.val := by
    intro planeIdx laneIdx
    unfold bitNest1RPackBitplane32
    rw [BitVec.getLsbD_ofNat]
    simp only [laneIdx.isLt, decide_true, Bool.true_and]
    rw [packBitplaneNat_testBit]
    simp [laneIdx.isLt]
  refine ⟨?_, ?_, ?_⟩
  · intro laneIdx
    unfold bitNest1RUnpack5Bitplanes
    rw [hPlaneBit 0 laneIdx, hPlaneBit 1 laneIdx, hPlaneBit 2 laneIdx,
        hPlaneBit 3 laneIdx, hPlaneBit 4 laneIdx]
    exact nat_lt32_reconstruct_5bits (codes laneIdx) (hCodes laneIdx)
  · intro laneIdx
    unfold bitNest1RBitplaneEscapeMask32
    simp only [BitVec.getLsbD_and, BitVec.getLsbD_not, BitVec.getLsbD_or,
               laneIdx.isLt, decide_true, Bool.true_and]
    rw [hPlaneBit 4 laneIdx, hPlaneBit 3 laneIdx, hPlaneBit 2 laneIdx,
        hPlaneBit 1 laneIdx, hPlaneBit 0 laneIdx]
    exact nat_lt32_escape16_iff (codes laneIdx) (hCodes laneIdx)
  · intro p1 p2 h1 h2 r1 r2
    unfold bitNest1RBitplaneWordIdx
    refine ⟨by omega, ?_⟩
    intro hEq
    refine ⟨Fin.ext (by omega), Fin.ext (by omega), Fin.ext (by omega)⟩

/-! ## 6. `FlashProve` Ball-and-Box Common-Exponent `lm_head` Pruning Soundness (`0` Flips) -/

/-- **Theorem 6 (`flashprove_ball_box_common_exp_zero_flip_exact`):**
    Formalizes exact `0`-flip soundness of `FlashProve` Ball-and-Box `lm_head` Verify pruning
    under per-row common exponent `row_max_anchor_exp_u8[v]`:
    For any candidate row `v` and reference row `w` with exact integer logits
    `yExactV = yDraftV + yResV` and `yExactW = yDraftW + yResW`, if
    `yResV.natAbs ≤ boundV` and `yResW.natAbs ≤ boundW` (guaranteed by integer Cauchy–Schwarz
    plus `ceil` norm rounding across all `32` `noUp_G2` super-blocks + `Tail16`/`Row-CSR`), and
    `yDraftV + (boundV : Int) < yDraftW - (boundW : Int)`, then strictly
    `yExactV < yExactW` (`v` can never be the argmax -> `0` false prunings, `0` token flips). -/
theorem flashprove_ball_box_common_exp_zero_flip_exact
    (yDraftV yDraftW yResV yResW : Int) (boundV boundW : Nat)
    (hBoundV : yResV.natAbs ≤ boundV) (hBoundW : yResW.natAbs ≤ boundW)
    (hPrune : yDraftV + (boundV : Int) < yDraftW - (boundW : Int)) :
    yDraftV + yResV < yDraftW + yResW := by
  omega

/-! ## 7. `FlashProve` Ceiling-Norm Wrapper (Spec 04 §6 Queued Invariant 4)

Codec `row_residual_norm_ceil_u16` (`NORM_FRAC_BITS` fractional ceiling residuals + `isqrt_ceil`
+ final ceiling right-shift) times Stage A `16`-sub-block `u8` ceiling activation norms
(`isqrt_ceil(Σ actNormCeil²)`, scaled by `2^actShift`) upper-bounds the exact residual logit
`|Σ_k R[k] * a[k]|`, which is the `boundV` hypothesis of
`flashprove_ball_box_common_exp_zero_flip_exact`. -/

open LosslessSparseInt4.NextGenChainedPopcountAndBlockCauchySchwarz (
  blockDot
  blockNormSq
  sumSqNat
  int_cauchy_schwarz_sq
  int_sq_nonneg
  nat_le_of_sq_le_sq
  blockNormSq_nonneg
)

/-- Sum of squared norms over `subblockCount` contiguous `subblockLen`-column sub-blocks of `vec`. -/
def subblockNormSqSum (subblockLen : Nat) (vec : Nat → Int) : Nat → Int
  | 0 => 0
  | subblockCount + 1 => subblockNormSqSum subblockLen vec subblockCount +
      blockNormSq subblockLen (fun colIdx => vec (subblockCount * subblockLen + colIdx))

private theorem blockNormSq_append (headLen tailLen : Nat) (vec : Nat → Int) :
    blockNormSq (headLen + tailLen) vec =
      blockNormSq headLen vec + blockNormSq tailLen (fun colIdx => vec (headLen + colIdx)) := by
  induction tailLen with
  | zero => simp [blockNormSq]
  | succ prevLen ih =>
    show blockNormSq (headLen + prevLen) vec + vec (headLen + prevLen) * vec (headLen + prevLen) =
      blockNormSq headLen vec + (blockNormSq prevLen (fun colIdx => vec (headLen + colIdx)) +
        vec (headLen + prevLen) * vec (headLen + prevLen))
    rw [ih]
    omega

/-- A flat `subblockCount * subblockLen`-column squared norm splits exactly into its sub-block norms. -/
private theorem blockNormSq_eq_subblockNormSqSum (subblockLen subblockCount : Nat) (vec : Nat → Int) :
    blockNormSq (subblockCount * subblockLen) vec = subblockNormSqSum subblockLen vec subblockCount := by
  induction subblockCount with
  | zero => simp [blockNormSq, subblockNormSqSum]
  | succ prevCount ih =>
    rw [Nat.add_mul, Nat.one_mul, blockNormSq_append, ih]
    rfl

/-- Stage A sub-block ceiling norms bound the summed activation squared norm by `Σ actNormCeil² * 4^actShift`. -/
private theorem subblockNormSqSum_le_scaled_ceil (subblockLen actShift : Nat) (vec : Nat → Int)
    (actNormCeil : Nat → Nat) :
    ∀ subblockCount : Nat,
      (∀ subblockIdx, subblockIdx < subblockCount →
        blockNormSq subblockLen (fun colIdx => vec (subblockIdx * subblockLen + colIdx)) ≤
          ((actNormCeil subblockIdx * 2 ^ actShift : Nat) : Int) *
            ((actNormCeil subblockIdx * 2 ^ actShift : Nat) : Int)) →
      subblockNormSqSum subblockLen vec subblockCount ≤
        ((sumSqNat subblockCount actNormCeil * (2 ^ actShift * 2 ^ actShift) : Nat) : Int) := by
  intro subblockCount
  induction subblockCount with
  | zero => intro _; simp [subblockNormSqSum, sumSqNat]
  | succ prevCount ih =>
    intro hActSubblock
    have hPrev := ih (fun subblockIdx hIdx => hActSubblock subblockIdx (by omega))
    have hLast := hActSubblock prevCount (by omega)
    have hReorder :
        (actNormCeil prevCount * 2 ^ actShift) * (actNormCeil prevCount * 2 ^ actShift) =
          (actNormCeil prevCount * actNormCeil prevCount) * (2 ^ actShift * 2 ^ actShift) :=
      Nat.mul_mul_mul_comm _ _ _ _
    rw [← Int.natCast_mul, hReorder] at hLast
    show subblockNormSqSum subblockLen vec prevCount +
        blockNormSq subblockLen (fun colIdx => vec (prevCount * subblockLen + colIdx)) ≤
      (((sumSqNat prevCount actNormCeil + actNormCeil prevCount * actNormCeil prevCount) *
        (2 ^ actShift * 2 ^ actShift) : Nat) : Int)
    rw [Nat.add_mul, Int.natCast_add]
    omega

/-- Codec per-column ceilings `residualCeil[k] >= |R[k]| * 2^fracBits` bound `Σ R² * 4^fracBits`. -/
private theorem blockNormSq_scaled_le_sumSqNat (fracBits : Nat) (vec : Nat → Int)
    (residualCeil : Nat → Nat) :
    ∀ colCount : Nat,
      (∀ colIdx, colIdx < colCount → (vec colIdx).natAbs * 2 ^ fracBits ≤ residualCeil colIdx) →
      blockNormSq colCount vec * ((2 ^ fracBits * 2 ^ fracBits : Nat) : Int) ≤
        (sumSqNat colCount residualCeil : Int) := by
  intro colCount
  induction colCount with
  | zero => intro _; simp [blockNormSq, sumSqNat]
  | succ prevCount ih =>
    intro hCeil
    have hPrev := ih (fun colIdx hIdx => hCeil colIdx (by omega))
    have hLast := hCeil prevCount (by omega)
    have hLastSq :
        ((vec prevCount).natAbs * (vec prevCount).natAbs) * (2 ^ fracBits * 2 ^ fracBits) ≤
          residualCeil prevCount * residualCeil prevCount := by
      rw [← Nat.mul_mul_mul_comm]
      exact Nat.mul_le_mul hLast hLast
    have hLastSqInt :
        (vec prevCount * vec prevCount) * ((2 ^ fracBits * 2 ^ fracBits : Nat) : Int) ≤
          ((residualCeil prevCount * residualCeil prevCount : Nat) : Int) := by
      rw [← Int.natAbs_mul_self, ← Int.natCast_mul]
      exact Int.ofNat_le.mpr hLastSq
    show (blockNormSq prevCount vec + vec prevCount * vec prevCount) *
        ((2 ^ fracBits * 2 ^ fracBits : Nat) : Int) ≤
      ((sumSqNat prevCount residualCeil + residualCeil prevCount * residualCeil prevCount : Nat) : Int)
    rw [Int.add_mul, Int.natCast_add]
    omega

/-- **Theorem 7 (`flashprove_ceiling_norm_wrapper_exact`):**
    For a `K = subblockCount * subblockLen`-column `lm_head` row with exact integer residual
    `residualVec` (common-exponent frame) and activation `actVec`, if
    1. the codec stores per-column ceilings `residualCeil[k] >= |R[k]| * 2^fracBits`,
    2. `residualSumSqRoot = isqrt_ceil(Σ residualCeil²)` (`Σ residualCeil² <= root²`),
    3. `rowResidualNormCeil = ceil(root / 2^fracBits)` (`root <= rowResidualNormCeil * 2^fracBits`),
    4. Stage A sub-block norms satisfy `||a_g||² <= (actNormCeil[g] * 2^actShift)²`, and
    5. `actNormRoot = isqrt_ceil(Σ actNormCeil²)` (`Σ actNormCeil² <= actNormRoot²`),
    then `|Σ_k R[k] * a[k]| <= rowResidualNormCeil * actNormRoot * 2^actShift`
    (`0` false prunings in `flashprove_ball_box_common_exp_zero_flip_exact`). -/
theorem flashprove_ceiling_norm_wrapper_exact
    (subblockCount subblockLen fracBits actShift : Nat)
    (residualVec actVec : Nat → Int) (residualCeil actNormCeil : Nat → Nat)
    (residualSumSqRoot rowResidualNormCeil actNormRoot : Nat)
    (hResidualCeil : ∀ colIdx, colIdx < subblockCount * subblockLen →
      (residualVec colIdx).natAbs * 2 ^ fracBits ≤ residualCeil colIdx)
    (hResidualRoot : sumSqNat (subblockCount * subblockLen) residualCeil ≤
      residualSumSqRoot * residualSumSqRoot)
    (hRowNormCeil : residualSumSqRoot ≤ rowResidualNormCeil * 2 ^ fracBits)
    (hActSubblock : ∀ subblockIdx, subblockIdx < subblockCount →
      blockNormSq subblockLen (fun colIdx => actVec (subblockIdx * subblockLen + colIdx)) ≤
        ((actNormCeil subblockIdx * 2 ^ actShift : Nat) : Int) *
          ((actNormCeil subblockIdx * 2 ^ actShift : Nat) : Int))
    (hActRoot : sumSqNat subblockCount actNormCeil ≤ actNormRoot * actNormRoot) :
    (blockDot (subblockCount * subblockLen) residualVec actVec).natAbs ≤
      rowResidualNormCeil * actNormRoot * 2 ^ actShift := by
  let colCount := subblockCount * subblockLen
  let fracScale : Nat := 2 ^ fracBits * 2 ^ fracBits
  let actScale : Nat := 2 ^ actShift * 2 ^ actShift
  have hFracScalePos : 0 < fracScale := Nat.mul_pos (Nat.two_pow_pos fracBits) (Nat.two_pow_pos fracBits)
  -- (a) Residual side: `Σ R² <= rowResidualNormCeil²`.
  have hResidualScaled := blockNormSq_scaled_le_sumSqNat fracBits residualVec residualCeil colCount hResidualCeil
  have hRootSq : residualSumSqRoot * residualSumSqRoot ≤
      (rowResidualNormCeil * rowResidualNormCeil) * fracScale := by
    rw [Nat.mul_mul_mul_comm]
    exact Nat.mul_le_mul hRowNormCeil hRowNormCeil
  have hResidualNormSq : blockNormSq colCount residualVec ≤
      ((rowResidualNormCeil * rowResidualNormCeil : Nat) : Int) := by
    have hChain : blockNormSq colCount residualVec * (fracScale : Int) ≤
        ((rowResidualNormCeil * rowResidualNormCeil : Nat) : Int) * (fracScale : Int) := by
      rw [← Int.natCast_mul]
      have hNatChain := Nat.le_trans hResidualRoot hRootSq
      exact Int.le_trans hResidualScaled (Int.ofNat_le.mpr hNatChain)
    exact Int.le_of_mul_le_mul_right hChain (Int.ofNat_lt.mpr hFracScalePos)
  -- (b) Activation side: `Σ a² <= actNormRoot² * 4^actShift`.
  have hActSum := subblockNormSqSum_le_scaled_ceil subblockLen actShift actVec actNormCeil subblockCount hActSubblock
  rw [← blockNormSq_eq_subblockNormSqSum] at hActSum
  have hActNormSq : blockNormSq colCount actVec ≤
      (((actNormRoot * actNormRoot) * actScale : Nat) : Int) :=
    Int.le_trans hActSum (Int.ofNat_le.mpr (Nat.mul_le_mul_right actScale hActRoot))
  -- (c) Cauchy–Schwarz and monotone product of the two non-negative bounds.
  have hCauchySchwarz := int_cauchy_schwarz_sq colCount residualVec actVec
  have hProduct : blockNormSq colCount residualVec * blockNormSq colCount actVec ≤
      ((rowResidualNormCeil * rowResidualNormCeil : Nat) : Int) *
        (((actNormRoot * actNormRoot) * actScale : Nat) : Int) :=
    Int.mul_le_mul hResidualNormSq hActNormSq (blockNormSq_nonneg colCount actVec)
      (Int.natCast_nonneg _)
  have hBoundSqEq :
      (rowResidualNormCeil * rowResidualNormCeil) * ((actNormRoot * actNormRoot) * actScale) =
        (rowResidualNormCeil * actNormRoot * 2 ^ actShift) *
          (rowResidualNormCeil * actNormRoot * 2 ^ actShift) := by
    dsimp only [actScale]
    rw [Nat.mul_mul_mul_comm (rowResidualNormCeil * actNormRoot) (2 ^ actShift),
        Nat.mul_mul_mul_comm rowResidualNormCeil actNormRoot]
    exact (Nat.mul_assoc _ _ _).symm
  have hDotSqInt : blockDot colCount residualVec actVec * blockDot colCount residualVec actVec ≤
      (((rowResidualNormCeil * actNormRoot * 2 ^ actShift) *
        (rowResidualNormCeil * actNormRoot * 2 ^ actShift) : Nat) : Int) := by
    rw [← hBoundSqEq, Int.natCast_mul]
    exact Int.le_trans hCauchySchwarz hProduct
  have hDotSqNat : (blockDot colCount residualVec actVec).natAbs *
      (blockDot colCount residualVec actVec).natAbs ≤
        (rowResidualNormCeil * actNormRoot * 2 ^ actShift) *
          (rowResidualNormCeil * actNormRoot * 2 ^ actShift) := by
    rw [← Int.natAbs_mul_self] at hDotSqInt
    exact Int.ofNat_le.mp hDotSqInt
  exact nat_le_of_sq_le_sq hDotSqNat

/-! ## 8. Draft GEMV Escape-Correction Split (`OpSDot` Base + Sparse Escape Correction, `i32`)

The Draft shaders run the `SINT8` dot over the sign-extended `5`-bit codes, where every escaped
column reads as the sentinel `-16`. They then add a sparse correction `(draft_q6 + 16) * act` for
each escaped column. -/

/-- Base `OpSDot` operand per column: the sentinel `-16` on escaped columns, else the inline `draft_q6`. -/
def draftEscapeBaseCode (isEscaped : Nat → Bool) (draftQ6 : Nat → Int) (colIdx : Nat) : Int :=
  if isEscaped colIdx then -16 else draftQ6 colIdx

/-- Sparse escape correction per column: `draft_q6 + 16` on escaped columns, else `0`. -/
def draftEscapeCorrection (isEscaped : Nat → Bool) (draftQ6 : Nat → Int) (colIdx : Nat) : Int :=
  if isEscaped colIdx then draftQ6 colIdx + 16 else 0

/-- Keeps the column term iff `includeMask colIdx` (models any partial-sum schedule as a column subset). -/
def maskedColumnValue (includeMask : Nat → Bool) (columnValue : Nat → Int) (colIdx : Nat) : Int :=
  if includeMask colIdx then columnValue colIdx else 0

private theorem blockDot_escape_split (isEscaped : Nat → Bool) (draftQ6 actVec : Nat → Int) :
    ∀ colCount : Nat,
      blockDot colCount draftQ6 actVec =
        blockDot colCount (draftEscapeBaseCode isEscaped draftQ6) actVec +
          blockDot colCount (draftEscapeCorrection isEscaped draftQ6) actVec := by
  intro colCount
  induction colCount with
  | zero => simp [blockDot]
  | succ prevCount indHyp =>
    simp only [blockDot, indHyp, draftEscapeBaseCode, draftEscapeCorrection]
    cases isEscaped prevCount with
    | false => simp only [Bool.false_eq_true, ite_false, Int.zero_mul]; omega
    | true =>
      simp only [ite_true, Int.add_mul]
      have hNegMul : (-16 : Int) * actVec prevCount = -(16 * actVec prevCount) := Int.neg_mul _ _
      rw [hNegMul]
      omega

private theorem masked_blockDot_natAbs_le (includeMask : Nat → Bool) (columnValue actVec : Nat → Int)
    (termBound : Nat) :
    ∀ colCount : Nat,
      (∀ colIdx, colIdx < colCount → (columnValue colIdx * actVec colIdx).natAbs ≤ termBound) →
      (blockDot colCount (maskedColumnValue includeMask columnValue) actVec).natAbs ≤
        colCount * termBound := by
  intro colCount
  induction colCount with
  | zero => intro _; simp [blockDot]
  | succ prevCount indHyp =>
    intro hTerm
    have hPrev := indHyp (fun colIdx hColIdx => hTerm colIdx (by omega))
    have hLast := hTerm prevCount (by omega)
    have hTriangle := Int.natAbs_add_le
      (blockDot prevCount (maskedColumnValue includeMask columnValue) actVec)
      (maskedColumnValue includeMask columnValue prevCount * actVec prevCount)
    have hMaskedLast :
        (maskedColumnValue includeMask columnValue prevCount * actVec prevCount).natAbs ≤ termBound := by
      unfold maskedColumnValue
      cases includeMask prevCount with
      | false => simp
      | true => simpa using hLast
    show (blockDot prevCount (maskedColumnValue includeMask columnValue) actVec +
        maskedColumnValue includeMask columnValue prevCount * actVec prevCount).natAbs ≤
      (prevCount + 1) * termBound
    rw [Nat.add_mul, Nat.one_mul]
    omega

/-- **Theorem 8 (`draft_escape_correction_split_and_i32_partial_sum_exact`):**
    For `draftQ6[colIdx] ∈ [-32, +32]`, `B0_HI` activations `actVec[colIdx] ∈ [-128, +127]`, and ANY
    escape set `isEscaped`:
    1. `Σ draftQ6·act = Σ draftEscapeBaseCode·act + Σ draftEscapeCorrection·act` (exact split), and
    2. every partial sum of any schedule (any subset of base terms plus any subset of correction
       terms) has magnitude `<= colCount * 10,240` (`32·128 + 48·128`), so for `colCount <= 32`
       lanes it is `<= 327,680 < 2^19 < 2^31` (exact `i32`, `0` overflow). -/
theorem draft_escape_correction_split_and_i32_partial_sum_exact
    (colCount : Nat) (draftQ6 actVec : Nat → Int) (isEscaped baseMask correctionMask : Nat → Bool)
    (hDraftQ6 : ∀ colIdx, colIdx < colCount → (draftQ6 colIdx).natAbs ≤ 32)
    (hAct : ∀ colIdx, colIdx < colCount → -128 ≤ actVec colIdx ∧ actVec colIdx ≤ 127) :
    blockDot colCount draftQ6 actVec =
        blockDot colCount (draftEscapeBaseCode isEscaped draftQ6) actVec +
          blockDot colCount (draftEscapeCorrection isEscaped draftQ6) actVec ∧
      (blockDot colCount (maskedColumnValue baseMask (draftEscapeBaseCode isEscaped draftQ6)) actVec +
          blockDot colCount
            (maskedColumnValue correctionMask (draftEscapeCorrection isEscaped draftQ6)) actVec).natAbs ≤
        colCount * 10240 ∧
      (colCount ≤ 32 → colCount * 10240 < 2 ^ 19) := by
  have hActAbs : ∀ colIdx, colIdx < colCount → (actVec colIdx).natAbs ≤ 128 := by
    intro colIdx hColIdx
    have hRange := hAct colIdx hColIdx
    omega
  have hBaseTerm : ∀ colIdx, colIdx < colCount →
      (draftEscapeBaseCode isEscaped draftQ6 colIdx * actVec colIdx).natAbs ≤ 4096 := by
    intro colIdx hColIdx
    have hBaseAbs : (draftEscapeBaseCode isEscaped draftQ6 colIdx).natAbs ≤ 32 := by
      unfold draftEscapeBaseCode
      cases isEscaped colIdx with
      | false => simpa using hDraftQ6 colIdx hColIdx
      | true => simp only [ite_true]; decide
    rw [Int.natAbs_mul]
    exact Nat.le_trans (Nat.mul_le_mul hBaseAbs (hActAbs colIdx hColIdx)) (by decide)
  have hCorrectionTerm : ∀ colIdx, colIdx < colCount →
      (draftEscapeCorrection isEscaped draftQ6 colIdx * actVec colIdx).natAbs ≤ 6144 := by
    intro colIdx hColIdx
    have hCorrectionAbs : (draftEscapeCorrection isEscaped draftQ6 colIdx).natAbs ≤ 48 := by
      unfold draftEscapeCorrection
      have hDraftBound := hDraftQ6 colIdx hColIdx
      cases isEscaped colIdx with
      | false => simp
      | true => simp only [ite_true]; omega
    rw [Int.natAbs_mul]
    exact Nat.le_trans (Nat.mul_le_mul hCorrectionAbs (hActAbs colIdx hColIdx)) (by decide)
  have hBaseSum := masked_blockDot_natAbs_le baseMask (draftEscapeBaseCode isEscaped draftQ6) actVec
    4096 colCount hBaseTerm
  have hCorrectionSum := masked_blockDot_natAbs_le correctionMask
    (draftEscapeCorrection isEscaped draftQ6) actVec 6144 colCount hCorrectionTerm
  refine ⟨blockDot_escape_split isEscaped draftQ6 actVec colCount, ?_, ?_⟩
  · have hTriangle := Int.natAbs_add_le
      (blockDot colCount (maskedColumnValue baseMask (draftEscapeBaseCode isEscaped draftQ6)) actVec)
      (blockDot colCount (maskedColumnValue correctionMask (draftEscapeCorrection isEscaped draftQ6)) actVec)
    omega
  · intro hCols
    omega

/-! ## 9. Pass-1 Verify Sparse In-Register `OpSDot` `A2` (`32`-Col Half-Tile Exact `BitVec 32`)

Eliminates full-tile `A2` re-decode by running `4` `OpSDot` partial sums on centered radix-128
limbs over each `32`-column half-tile, recombining in `BitVec 32` (`int((uint(dot_high_high) << 14u)
+ (uint(dot_high_low + dot_low_high) << 7u) + uint(dot_low_low))`), and summing the two `32`-column
half-tiles into `StickyAccI64`. Note that `16384 * dotHighHigh` can reach `+2^31` at all-`+8160`
inputs, so the exact `BitVec 32` wrapping identity is proved explicitly alongside the strict
`|halfTotal| <= 2,130,739,200 < 2^31` bound. -/

private theorem vecDot_natAbs_le_of_pointwise (weightVec actVec : Nat → Int) (termBound : Nat) :
    ∀ colCount : Nat,
      (∀ colIdx, colIdx < colCount → (weightVec colIdx * actVec colIdx).natAbs ≤ termBound) →
      (vecDot weightVec actVec colCount).natAbs ≤ colCount * termBound := by
  intro colCount
  induction colCount with
  | zero => intro _; simp [vecDot]
  | succ prevCount indHyp =>
    intro hTerm
    have hPrev := indHyp (fun colIdx hColIdx => hTerm colIdx (by omega))
    have hLast := hTerm prevCount (by omega)
    have hTriangle := Int.natAbs_add_le
      (vecDot weightVec actVec prevCount)
      (weightVec prevCount * actVec prevCount)
    show (vecDot weightVec actVec prevCount + weightVec prevCount * actVec prevCount).natAbs ≤
      (prevCount + 1) * termBound
    rw [Nat.add_mul, Nat.one_mul]
    omega

private theorem vecDot_radix128_four_dot_split (weightVec actVec : Nat → Int) :
    ∀ colCount : Nat,
      vecDot weightVec actVec colCount =
        16384 * vecDot (fun colIdx => centeredRadix128High (weightVec colIdx))
                       (fun colIdx => centeredRadix128High (actVec colIdx)) colCount +
        128 * (vecDot (fun colIdx => centeredRadix128High (weightVec colIdx))
                      (fun colIdx => centeredRadix128Low (actVec colIdx)) colCount +
               vecDot (fun colIdx => centeredRadix128Low (weightVec colIdx))
                      (fun colIdx => centeredRadix128High (actVec colIdx)) colCount) +
        vecDot (fun colIdx => centeredRadix128Low (weightVec colIdx))
               (fun colIdx => centeredRadix128Low (actVec colIdx)) colCount := by
  intro colCount
  induction colCount with
  | zero => simp [vecDot]
  | succ prevCount indHyp =>
    simp only [vecDot, indHyp]
    have hWeightDecomp : weightVec prevCount =
        128 * centeredRadix128High (weightVec prevCount) +
        centeredRadix128Low (weightVec prevCount) := by
      have hSpec := centered_radix128_sharp_sint8_iff_8383_8382.1 (weightVec prevCount)
      omega
    have hActDecomp : actVec prevCount =
        128 * centeredRadix128High (actVec prevCount) +
        centeredRadix128Low (actVec prevCount) := by
      have hSpec := centered_radix128_sharp_sint8_iff_8383_8382.1 (actVec prevCount)
      omega
    have hProdExpand :
        weightVec prevCount * actVec prevCount =
          16384 * (centeredRadix128High (weightVec prevCount) * centeredRadix128High (actVec prevCount)) +
          128 * (centeredRadix128High (weightVec prevCount) * centeredRadix128Low (actVec prevCount) +
                 centeredRadix128Low (weightVec prevCount) * centeredRadix128High (actVec prevCount)) +
          centeredRadix128Low (weightVec prevCount) * centeredRadix128Low (actVec prevCount) := by
      calc weightVec prevCount * actVec prevCount
          = (128 * centeredRadix128High (weightVec prevCount) +
              centeredRadix128Low (weightVec prevCount)) * actVec prevCount :=
            congrArg (· * actVec prevCount) hWeightDecomp
        _ = (128 * centeredRadix128High (weightVec prevCount) +
              centeredRadix128Low (weightVec prevCount)) *
            (128 * centeredRadix128High (actVec prevCount) +
              centeredRadix128Low (actVec prevCount)) :=
            congrArg ((128 * centeredRadix128High (weightVec prevCount) +
              centeredRadix128Low (weightVec prevCount)) * ·) hActDecomp
        _ = 16384 * (centeredRadix128High (weightVec prevCount) * centeredRadix128High (actVec prevCount)) +
            128 * (centeredRadix128High (weightVec prevCount) * centeredRadix128Low (actVec prevCount) +
                   centeredRadix128Low (weightVec prevCount) * centeredRadix128High (actVec prevCount)) +
            centeredRadix128Low (weightVec prevCount) * centeredRadix128Low (actVec prevCount) := by
          rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_add]
          have hTermHH :
              (128 * centeredRadix128High (weightVec prevCount)) *
                (128 * centeredRadix128High (actVec prevCount)) =
              16384 * (centeredRadix128High (weightVec prevCount) *
                centeredRadix128High (actVec prevCount)) := by
            rw [Int.mul_assoc, Int.mul_left_comm (centeredRadix128High (weightVec prevCount)) 128,
                ← Int.mul_assoc 128 128]
            rfl
          have hTermHL :
              (128 * centeredRadix128High (weightVec prevCount)) *
                centeredRadix128Low (actVec prevCount) =
              128 * (centeredRadix128High (weightVec prevCount) *
                centeredRadix128Low (actVec prevCount)) := Int.mul_assoc _ _ _
          have hTermLH :
              centeredRadix128Low (weightVec prevCount) *
                (128 * centeredRadix128High (actVec prevCount)) =
              128 * (centeredRadix128Low (weightVec prevCount) *
                centeredRadix128High (actVec prevCount)) := by
            rw [← Int.mul_assoc, Int.mul_comm (centeredRadix128Low (weightVec prevCount)) 128,
                Int.mul_assoc]
          rw [hTermHH, hTermHL, hTermLH]
          omega
    rw [hProdExpand, Int.mul_add, Int.mul_add, Int.mul_add]
    omega

private theorem vecDot_append_split (weightVec actVec : Nat → Int) (headLen : Nat) :
    ∀ tailLen : Nat,
      vecDot weightVec actVec (headLen + tailLen) =
        vecDot weightVec actVec headLen +
          vecDot (fun colIdx => weightVec (headLen + colIdx))
                 (fun colIdx => actVec (headLen + colIdx)) tailLen := by
  intro tailLen
  induction tailLen with
  | zero => simp [vecDot]
  | succ prevTail indHyp =>
    have hAdd : headLen + (prevTail + 1) = (headLen + prevTail) + 1 := by omega
    rw [hAdd, vecDot, indHyp, vecDot]
    omega

private theorem bv32_ofInt_shiftLeft_eq_mul_pow2 (signedVal : Int) (shiftAmt : Nat) :
    BitVec.ofInt 32 signedVal <<< shiftAmt =
      BitVec.ofInt 32 (((2 ^ shiftAmt : Nat) : Int) * signedVal) := by
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_shiftLeft, BitVec.toNat_ofInt, Nat.shiftLeft_eq]
  have hNonNeg : 0 ≤ signedVal % ((2 ^ 32 : Nat) : Int) := Int.emod_nonneg signedVal (by decide)
  have hCast : ((signedVal % ((2 ^ 32 : Nat) : Int)).toNat : Int) = signedVal % ((2 ^ 32 : Nat) : Int) :=
    Int.toNat_of_nonneg hNonNeg
  apply Int.ofNat.inj
  simp only [Int.ofNat_eq_natCast]
  rw [Int.natCast_emod, Int.natCast_mul, hCast,
      Int.toNat_of_nonneg (Int.emod_nonneg _ (by decide)),
      Int.mul_comm _ ((2 ^ shiftAmt : Nat) : Int),
      Int.mul_emod, Int.emod_emod, ← Int.mul_emod]

/-- **Theorem 9 (`bitnest1r_sparse_a2_opsdot_half32_exact`):**
    Formal Core Rule 13 backing for Pass-1 Verify sparse in-register `OpSDot` `A2`
    (`bitnest1r_verify_tile_decode.glsl` + `gemm_bitnest1r_{colpacked_a0a1,n16}_verify_coop.comp`):
    For any `64`-column block of `6`-octave `BF16`/zero weights `weightVec` and `A2` activations
    `actVec` in `[-8160, +8160]`:
    1. All centered radix-128 limbs satisfy `weightHigh, actHigh ∈ [-64, +64]` and
       `weightLow, actLow ∈ [-64, +63]` (fitting in `SINT8 [-128, +127]`).
    2. Over a `32`-column half-tile, the `4` `OpSDot` sums `(dotHighHigh, dotHighLow, dotLowHigh,
       dotLowLow)` satisfy `halfTotal = 16384 * dotHighHigh + 128 * (dotHighLow + dotLowHigh) +
       dotLowLow = vecDot weightVec actVec 32`.
    3. Exact `Int` magnitude bounds: each `OpSDot` sum has magnitude `<= 131,072 < 2^18`,
       `|dotHighLow + dotLowHigh| <= 262,144`, `|128 * (dotHighLow + dotLowHigh)| <= 33,554,432`,
       and `|halfTotal| <= 2,130,739,200 < 2^31` (`InSint32`).
    4. Exact `BitVec 32` 2's-complement recovery (`int((uint(dot_high_high) << 14u) +
       (uint(dot_high_low + dot_low_high) << 7u) + uint(dot_low_low))`) equals
       `vecDot weightVec actVec 32` even at the all-`+8160` boundary where `16384 * dotHighHigh = 2^31`.
    5. Splitting `64` columns into two `32`-column half-tiles is exact (`vecDot 64 = half0 + half1`). -/
theorem bitnest1r_sparse_a2_opsdot_half32_exact
    (weightVec actVec : Nat → Int)
    (hWeight : ∀ colIdx, colIdx < 64 → -8160 ≤ weightVec colIdx ∧ weightVec colIdx ≤ 8160)
    (hAct : ∀ colIdx, colIdx < 64 → -8160 ≤ actVec colIdx ∧ actVec colIdx ≤ 8160) :
    let weightHigh := fun colIdx => centeredRadix128High (weightVec colIdx)
    let weightLow  := fun colIdx => centeredRadix128Low  (weightVec colIdx)
    let actHigh    := fun colIdx => centeredRadix128High (actVec colIdx)
    let actLow     := fun colIdx => centeredRadix128Low  (actVec colIdx)
    let dotHighHigh := vecDot weightHigh actHigh 32
    let dotHighLow  := vecDot weightHigh actLow  32
    let dotLowHigh  := vecDot weightLow  actHigh 32
    let dotLowLow   := vecDot weightLow  actLow  32
    let halfTotal   := 16384 * dotHighHigh + 128 * (dotHighLow + dotLowHigh) + dotLowLow
    (∀ colIdx, colIdx < 64 →
      -64 ≤ weightHigh colIdx ∧ weightHigh colIdx ≤ 64 ∧
      -64 ≤ weightLow  colIdx ∧ weightLow  colIdx ≤ 63 ∧
      -64 ≤ actHigh    colIdx ∧ actHigh    colIdx ≤ 64 ∧
      -64 ≤ actLow     colIdx ∧ actLow     colIdx ≤ 63) ∧
    halfTotal = vecDot weightVec actVec 32 ∧
    (dotHighHigh.natAbs ≤ 131072 ∧ dotHighLow.natAbs ≤ 131072 ∧
     dotLowHigh.natAbs  ≤ 131072 ∧ dotLowLow.natAbs  ≤ 131072 ∧
     (dotHighLow + dotLowHigh).natAbs ≤ 262144 ∧
     (128 * (dotHighLow + dotLowHigh)).natAbs ≤ 33554432 ∧
     halfTotal.natAbs ≤ 2130739200 ∧
     -(2 ^ 31 : Int) ≤ halfTotal ∧ halfTotal < (2 ^ 31 : Int)) ∧
    ((BitVec.ofInt 32 dotHighHigh <<< 14) +
      (BitVec.ofInt 32 (dotHighLow + dotLowHigh) <<< 7) +
      BitVec.ofInt 32 dotLowLow).toInt = vecDot weightVec actVec 32 ∧
    vecDot weightVec actVec 64 =
      vecDot weightVec actVec 32 +
      vecDot (fun colIdx => weightVec (32 + colIdx))
             (fun colIdx => actVec (32 + colIdx)) 32 := by
  intro weightHigh weightLow actHigh actLow dotHighHigh dotHighLow dotLowHigh dotLowLow halfTotal
  have hLimbs : ∀ colIdx, colIdx < 64 →
      -64 ≤ weightHigh colIdx ∧ weightHigh colIdx ≤ 64 ∧
      -64 ≤ weightLow  colIdx ∧ weightLow  colIdx ≤ 63 ∧
      -64 ≤ actHigh    colIdx ∧ actHigh    colIdx ≤ 64 ∧
      -64 ≤ actLow     colIdx ∧ actLow     colIdx ≤ 63 := by
    intro colIdx hColIdx
    have hWeightRange := hWeight colIdx hColIdx
    have hActRange := hAct colIdx hColIdx
    have hWeightSpec := centered_radix128_sharp_sint8_iff_8383_8382.1 (weightVec colIdx)
    have hActSpec := centered_radix128_sharp_sint8_iff_8383_8382.1 (actVec colIdx)
    change -64 ≤ centeredRadix128High (weightVec colIdx) ∧
      centeredRadix128High (weightVec colIdx) ≤ 64 ∧
      -64 ≤ centeredRadix128Low (weightVec colIdx) ∧
      centeredRadix128Low (weightVec colIdx) ≤ 63 ∧
      -64 ≤ centeredRadix128High (actVec colIdx) ∧
      centeredRadix128High (actVec colIdx) ≤ 64 ∧
      -64 ≤ centeredRadix128Low (actVec colIdx) ∧
      centeredRadix128Low (actVec colIdx) ≤ 63
    omega
  have hHalfEq : halfTotal = vecDot weightVec actVec 32 :=
    (vecDot_radix128_four_dot_split weightVec actVec 32).symm
  have hBoundHH : dotHighHigh.natAbs ≤ 131072 := by
    have hRes := vecDot_natAbs_le_of_pointwise weightHigh actHigh 4096 32 (by
      intro colIdx hColIdx
      have hLimb := hLimbs colIdx (by omega)
      rw [Int.natAbs_mul]
      have hAbsW : (weightHigh colIdx).natAbs ≤ 64 := by omega
      have hAbsA : (actHigh colIdx).natAbs ≤ 64 := by omega
      exact Nat.le_trans (Nat.mul_le_mul hAbsW hAbsA) (by decide))
    exact Nat.le_trans hRes (by decide)
  have hBoundHL : dotHighLow.natAbs ≤ 131072 := by
    have hRes := vecDot_natAbs_le_of_pointwise weightHigh actLow 4096 32 (by
      intro colIdx hColIdx
      have hLimb := hLimbs colIdx (by omega)
      rw [Int.natAbs_mul]
      have hAbsW : (weightHigh colIdx).natAbs ≤ 64 := by omega
      have hAbsA : (actLow colIdx).natAbs ≤ 64 := by omega
      exact Nat.le_trans (Nat.mul_le_mul hAbsW hAbsA) (by decide))
    exact Nat.le_trans hRes (by decide)
  have hBoundLH : dotLowHigh.natAbs ≤ 131072 := by
    have hRes := vecDot_natAbs_le_of_pointwise weightLow actHigh 4096 32 (by
      intro colIdx hColIdx
      have hLimb := hLimbs colIdx (by omega)
      rw [Int.natAbs_mul]
      have hAbsW : (weightLow colIdx).natAbs ≤ 64 := by omega
      have hAbsA : (actHigh colIdx).natAbs ≤ 64 := by omega
      exact Nat.le_trans (Nat.mul_le_mul hAbsW hAbsA) (by decide))
    exact Nat.le_trans hRes (by decide)
  have hBoundLL : dotLowLow.natAbs ≤ 131072 := by
    have hRes := vecDot_natAbs_le_of_pointwise weightLow actLow 4096 32 (by
      intro colIdx hColIdx
      have hLimb := hLimbs colIdx (by omega)
      rw [Int.natAbs_mul]
      have hAbsW : (weightLow colIdx).natAbs ≤ 64 := by omega
      have hAbsA : (actLow colIdx).natAbs ≤ 64 := by omega
      exact Nat.le_trans (Nat.mul_le_mul hAbsW hAbsA) (by decide))
    exact Nat.le_trans hRes (by decide)
  have hBoundCross : (dotHighLow + dotLowHigh).natAbs ≤ 262144 := by
    have hTriangle := Int.natAbs_add_le dotHighLow dotLowHigh
    omega
  have hBoundCrossScaled : (128 * (dotHighLow + dotLowHigh)).natAbs ≤ 33554432 := by
    rw [Int.natAbs_mul]
    have hAbs128 : (128 : Int).natAbs = 128 := by decide
    rw [hAbs128]
    omega
  have hBoundTotal : halfTotal.natAbs ≤ 2130739200 := by
    rw [hHalfEq]
    have hRes := vecDot_natAbs_le_of_pointwise weightVec actVec 66585600 32 (by
      intro colIdx hColIdx
      have hWeightBound := hWeight colIdx (by omega)
      have hActBound := hAct colIdx (by omega)
      rw [Int.natAbs_mul]
      have hAbsW : (weightVec colIdx).natAbs ≤ 8160 := by omega
      have hAbsA : (actVec colIdx).natAbs ≤ 8160 := by omega
      exact Nat.le_trans (Nat.mul_le_mul hAbsW hAbsA) (by decide))
    exact Nat.le_trans hRes (by decide)
  have hTotalSint32Lo : -(2 ^ 31 : Int) ≤ halfTotal := by omega
  have hTotalSint32Hi : halfTotal < (2 ^ 31 : Int) := by omega
  have hBitVecExact :
      ((BitVec.ofInt 32 dotHighHigh <<< 14) +
        (BitVec.ofInt 32 (dotHighLow + dotLowHigh) <<< 7) +
        BitVec.ofInt 32 dotLowLow).toInt = vecDot weightVec actVec 32 := by
    rw [bv32_ofInt_shiftLeft_eq_mul_pow2 dotHighHigh 14,
        bv32_ofInt_shiftLeft_eq_mul_pow2 (dotHighLow + dotLowHigh) 7]
    have hBvEq :
        BitVec.ofInt 32 (((2 ^ 14 : Nat) : Int) * dotHighHigh) +
          BitVec.ofInt 32 (((2 ^ 7 : Nat) : Int) * (dotHighLow + dotLowHigh)) +
          BitVec.ofInt 32 dotLowLow =
        BitVec.ofInt 32 halfTotal := by
      rw [← BitVec.ofInt_add, ← BitVec.ofInt_add]
      rfl
    rw [hBvEq, BitVec.toInt_ofInt, ← hHalfEq]
    unfold Int.bmod
    dsimp only
    split <;> omega
  refine ⟨hLimbs, hHalfEq,
    ⟨hBoundHH, hBoundHL, hBoundLH, hBoundLL, hBoundCross, hBoundCrossScaled,
     hBoundTotal, hTotalSint32Lo, hTotalSint32Hi⟩,
    hBitVecExact,
    vecDot_append_split weightVec actVec 32 32⟩

/-! ## 10. Pass-2 Epilogue Per-`blk64` `Tail16` Exact `i32` Pre-Accumulation

Every `16`-bit `Tail-CSR` entry has `delta = 6 + deltaOffset ∈ {6, 7, 8, 9}` (`deltaOffset < 4`)
and `mantissa7 < 128`, mapping bijectively to `tail16WeightSigned ∈ [-2040, +2040]` in common
`2^(rowAnchorExp - 16)` units. Against any `6`-octave `A0`/`A1`/`A2` activation (`[-8160, +8160]`),
all `<= 15` `Tail16` entries in a `blk64` (and up to `<= 30` across a `G = 2` super-block) accumulate
with `0` overflow in `32`-bit signed `i32` (`<= 249,696,000 < 2^28 << 2^31` per `blk64`,
`<= 499,392,000 < 2^29 << 2^31` per `G = 2` super-block), collapsing up to `15` `StickyAccI64`
merges into `1` single exact `StickyAccI64` merge per window. -/

/-- Signed `Tail16` integer mantissa `(-1)^signBit * (128 + mantissa7) * 2^(3 - deltaOffset)`
    for `delta = 6 + deltaOffset ∈ {6, 7, 8, 9}` in common `2^(rowAnchorExp - 16)` units. -/
def tail16WeightSigned (signBit : Bool) (deltaOffset mantissa7 : Nat) : Int :=
  let magnitude : Int := ((128 + mantissa7 : Nat) : Int) * ((2 ^ (3 - deltaOffset) : Nat) : Int)
  if signBit then -magnitude else magnitude

private theorem tail16WeightSigned_natAbs_bounds (signBit : Bool) (deltaOffset mantissa7 : Nat)
    (hDelta : deltaOffset < 4) (hMant : mantissa7 < 128) :
    128 ≤ (tail16WeightSigned signBit deltaOffset mantissa7).natAbs ∧
    (tail16WeightSigned signBit deltaOffset mantissa7).natAbs ≤ 2040 := by
  unfold tail16WeightSigned
  have hPowBounds : 1 ≤ 2 ^ (3 - deltaOffset) ∧ 2 ^ (3 - deltaOffset) ≤ 8 := by
    match deltaOffset, hDelta with
    | 0, _ => decide
    | 1, _ => decide
    | 2, _ => decide
    | 3, _ => decide
  have hMagNat :
      (128 + mantissa7) * 2 ^ (3 - deltaOffset) ≤ 2040 ∧
      128 ≤ (128 + mantissa7) * 2 ^ (3 - deltaOffset) := by
    have hUpper : (128 + mantissa7) * 2 ^ (3 - deltaOffset) ≤ 255 * 8 :=
      Nat.mul_le_mul (by omega) hPowBounds.2
    have hLower : 128 * 1 ≤ (128 + mantissa7) * 2 ^ (3 - deltaOffset) :=
      Nat.mul_le_mul (by omega) hPowBounds.1
    omega
  cases signBit with
  | false => simp only [Bool.false_eq_true, ite_false, Int.natAbs_mul, Int.natAbs_natCast]; omega
  | true  => simp only [ite_true, Int.natAbs_neg, Int.natAbs_mul, Int.natAbs_natCast]; omega

/-- **Theorem 10 (`bitnest1r_tail16_blk64_i32_preaccum_exact`):**
    For any `entryCount` `Tail16` entries (`deltaOffset < 4`, `mantissa7 < 128`) paired with
    `6`-octave `A0`/`A1`/`A2` integer activations `actInt ∈ [-8160, +8160]`:
    1. Each `Tail16` signed weight satisfies `128 <= |w| <= 2,040`.
    2. Each per-entry product satisfies `|w * a| <= 16,646,400 < 2^24`.
    3. Every partial sum over any `prefixCount <= entryCount` satisfies
       `|sum| <= prefixCount * 16,646,400`, which is `< 2^28 << 2^31` for `entryCount <= 15`
       (`1` `blk64`) and `< 2^29 << 2^31` for `entryCount <= 30` (`G = 2` super-block).
    4. Exact `BitVec 32` signed-`i32` recovery holds for every prefix `<= 30` with `0` overflow. -/
theorem bitnest1r_tail16_blk64_i32_preaccum_exact
    (entryCount : Nat)
    (entrySign : Nat → Bool) (entryDeltaOffset entryMantissa7 : Nat → Nat)
    (actInt : Nat → Int)
    (hDelta : ∀ entryIdx, entryIdx < entryCount → entryDeltaOffset entryIdx < 4)
    (hMant : ∀ entryIdx, entryIdx < entryCount → entryMantissa7 entryIdx < 128)
    (hAct : ∀ entryIdx, entryIdx < entryCount → -8160 ≤ actInt entryIdx ∧ actInt entryIdx ≤ 8160) :
    let tailWeight := fun entryIdx =>
      tail16WeightSigned (entrySign entryIdx) (entryDeltaOffset entryIdx) (entryMantissa7 entryIdx)
    (∀ entryIdx, entryIdx < entryCount →
      128 ≤ (tailWeight entryIdx).natAbs ∧ (tailWeight entryIdx).natAbs ≤ 2040 ∧
      (tailWeight entryIdx * actInt entryIdx).natAbs ≤ 16646400) ∧
    (∀ prefixCount, prefixCount ≤ entryCount →
      (vecDot tailWeight actInt prefixCount).natAbs ≤ prefixCount * 16646400) ∧
    (entryCount ≤ 15 → (vecDot tailWeight actInt entryCount).natAbs ≤ 249696000 ∧
      249696000 < 2 ^ 28) ∧
    (entryCount ≤ 30 →
      (vecDot tailWeight actInt entryCount).natAbs ≤ 499392000 ∧
      499392000 < 2 ^ 29 ∧
      (BitVec.ofInt 32 (vecDot tailWeight actInt entryCount)).toInt =
        vecDot tailWeight actInt entryCount) := by
  intro tailWeight
  have hPointwise : ∀ entryIdx, entryIdx < entryCount →
      128 ≤ (tailWeight entryIdx).natAbs ∧ (tailWeight entryIdx).natAbs ≤ 2040 ∧
      (tailWeight entryIdx * actInt entryIdx).natAbs ≤ 16646400 := by
    intro entryIdx hEntryIdx
    have hWeightBounds := tail16WeightSigned_natAbs_bounds
      (entrySign entryIdx) (entryDeltaOffset entryIdx) (entryMantissa7 entryIdx)
      (hDelta entryIdx hEntryIdx) (hMant entryIdx hEntryIdx)
    have hActRange := hAct entryIdx hEntryIdx
    have hActAbs : (actInt entryIdx).natAbs ≤ 8160 := by omega
    have hProdBound : (tailWeight entryIdx * actInt entryIdx).natAbs ≤ 16646400 := by
      rw [Int.natAbs_mul]
      exact Nat.le_trans (Nat.mul_le_mul hWeightBounds.2 hActAbs) (by decide)
    exact ⟨hWeightBounds.1, hWeightBounds.2, hProdBound⟩
  have hPrefixBound : ∀ prefixCount, prefixCount ≤ entryCount →
      (vecDot tailWeight actInt prefixCount).natAbs ≤ prefixCount * 16646400 := by
    intro prefixCount hPrefixLe
    exact vecDot_natAbs_le_of_pointwise tailWeight actInt 16646400 prefixCount (by
      intro entryIdx hEntryIdx
      exact (hPointwise entryIdx (by omega)).2.2)
  refine ⟨hPointwise, hPrefixBound, ?_, ?_⟩
  · intro hBlk15
    have hSumLe := hPrefixBound entryCount (Nat.le_refl entryCount)
    omega
  · intro hSuper30
    have hSumLe := hPrefixBound entryCount (Nat.le_refl entryCount)
    have hSumBound : (vecDot tailWeight actInt entryCount).natAbs ≤ 499392000 := by omega
    have hBitVecExact :
        (BitVec.ofInt 32 (vecDot tailWeight actInt entryCount)).toInt =
          vecDot tailWeight actInt entryCount := by
      rw [BitVec.toInt_ofInt]
      unfold Int.bmod
      dsimp only
      split <;> omega
    exact ⟨hSumBound, by decide, hBitVecExact⟩

end LosslessSparseInt4.NextGenBitNest1RKaratsuba

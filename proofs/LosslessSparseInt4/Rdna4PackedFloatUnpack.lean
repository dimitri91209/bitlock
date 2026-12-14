/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  LosslessSparseInt4.Rdna4PackedFloatUnpack
  =========================================
  Pure `Init`-only Lean `4.35.0` formalization of AMD RDNA 4 (`gfx1201`) full-32-bit
  VGPR `VOP3P` packed `2x16`-bit float unpackers, subnormal row prescaling, normalized
  `FP32` row scale exponent recovery, and NaN-safe `FP32 -> BF16` Round-to-Nearest-Even
  (`RNE`) conversion (`gpu_amd/rdna4/common/vop3p_float_unpack.hpp`):

    1. **`rdna4_swar_packed_bf16_pair_unpack_exact` (`subfmt 22` `BF16` `2x16`-bit SWAR):**
       Formalizes `unpack_bf16_8oct_11bit_pair_u32_rdna4` using `vPermB32` (`0x04010400` /
       `0x04030402`), packed guard-bit subtraction `((et2 ||| 0x01000100) - de2) &&& 0x00FF00FF`,
       and `zmask` zeroing, proving zero cross-lane borrow bleed between `[15:0]` and `[31:16]`
       and bit-exact `IEEE-754 BF16` reconstruction across `+0.0` sentinels and `8`-octave normals.
    2. **`rdna4_swar_packed_fp16_pair_unpack_exact` (`subfmt 23` `FP16` `2x16`-bit SWAR):**
       Formalizes `unpack_fp16_8oct_14bit_pair_u32_rdna4` with `((et2 ||| 0x00400040) - de2) &&& 0x001F001F`,
       `10`-bit mantissa reassembly `((sm2 &&& 0x007F007F) <<< 3) ||| mlo2`, and `zmask`, proving
       zero cross-lane borrow bleed and bit-exact `IEEE-754 FP16` reconstruction across `+0.0`
       sentinels and `8`-octave normals.
    3. **`rdna4_subnormal_row_prescale_and_fp16_bias91_exact` (`subfmt 21`, `19`, `16`):**
       Proves `2^8` prescaling on `BF16` rows (`1 <= e_top <= 14`) and `2^10` prescaling on `FP16`
       rows (`1 <= e_top <= 12`) lifts every subnormal (`exp == 0, mant != 0`) via `clz32` to a
       normal exponent `>= 1` (`0` flush) with exact `2^8` / `2^10` scale ratio, proves exact
       `(sc_b >>> 23) - 91 = e_top` recovery for normalized `FP32` `sc_b` encoding `2^(e_top - 36)`
       (`0 < e_top + 91 < 255`) plus `0.0` guard, and verifies the `eff_sub == 16` post-scale guard.
    4. **`rdna4_f32_bits_to_bf16_rne_exact` (`f32_bits_to_bf16_u16_rdna4`):**
       Proves `((u + 0x7FFF + ((u >>> 16) &&& 1)) >>> 16) &&& 0xFFFF` matches exact `rneGridIndex`
       ties-to-even (connecting directly to `fp32ToBf16RneBits`) across all finite `FP32` bit
       patterns and `±Inf` with zero 32-bit overflow or sign bleed, and preserves quiet `NaN`
       payloads (`mag > 0x7F800000`).

  Used by:
    - `LosslessSparseInt4` root library and `LosslessSparseInt4.AxiomAudit`
    - Certifies `gpu_amd/rdna4/common/vop3p_float_unpack.hpp` and `engine/src/codec/swizzled_matrix_tiles.rs`.

  Calls:
    - `LosslessSparseInt4.DyadicOctaveBijection` (`vPermB32`, `clz32`, `packFloatBits`, field extractors)
    - `LosslessSparseInt4.ZeroDivergenceExpDeltaAndFunnel` (`rneGridIndex`, `fp32ToBf16RneBits`)
    - `LosslessSparseInt4.DirectMatrixCoreAndSuperacc` (`bf16SignMant8EncodeLane`, `bf16ScaledExactInt`, `nat_or_one_eq`).
-/

import LosslessSparseInt4.DyadicOctaveBijection
import LosslessSparseInt4.ZeroDivergenceExpDeltaAndFunnel
import LosslessSparseInt4.DirectMatrixCoreAndSuperacc

namespace LosslessSparseInt4.Rdna4PackedFloatUnpack

open LosslessSparseInt4

/-! ## 1. Shared Packed `2x16`-Bit SWAR, Byte-Crossbar, `clz32` Subnormal & `RNE` Helpers -/

/-- Pack two `16`-bit lanes `(lo16, hi16)` into a `32`-bit word `lo16 + hi16 * 65536`.
    What it computes: linearizes `[15:0]` and `[31:16]` SWAR lanes without `True16` sub-registers.
    Why exact: when `lo16, hi16 < 2^16`, bit positions `< 16` belong exclusively to `lo16` and
    bit positions `16..31` belong exclusively to `hi16`. -/
def swarPair (lo16 hi16 : Nat) : Nat :=
  lo16 + hi16 * 65536

theorem swarPair_lt (lo16 hi16 : Nat) (hLo : lo16 < 65536) (hHi : hi16 < 65536) :
    swarPair lo16 hi16 < 4294967296 := by
  unfold swarPair
  omega

theorem swarPair_mod_div (lo16 hi16 : Nat) (hLo : lo16 < 65536) :
    swarPair lo16 hi16 % 65536 = lo16 ∧ swarPair lo16 hi16 / 65536 = hi16 := by
  unfold swarPair
  constructor <;> omega

theorem swarPair_testBit (lo16 hi16 i : Nat) (hLo : lo16 < 65536) :
    (swarPair lo16 hi16).testBit i = if i < 16 then lo16.testBit i else hi16.testBit (i - 16) := by
  unfold swarPair
  have hPow16 : (2 ^ 16 : Nat) = 65536 := by decide
  by_cases hi : i < 16
  · simp only [hi, ↓reduceIte]
    have hMod : (lo16 + hi16 * 65536) % 2 ^ 16 = lo16 := by
      rw [hPow16, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hLo]
    have hDec : decide (i < 16) = true := decide_eq_true hi
    conv => rhs; rw [← hMod, Nat.testBit_mod_two_pow, hDec, Bool.true_and]
  · simp only [hi, ↓reduceIte]
    have hEq : i = (i - 16) + 16 := by omega
    have hDiv : (lo16 + hi16 * 65536) / 2 ^ 16 = hi16 := by
      rw [hPow16, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hLo, Nat.zero_add]
    conv => lhs; rw [hEq, Nat.testBit_add, hDiv]

private theorem swarPair_lt_two_pow_32 (lo16 hi16 : Nat) (hLo : lo16 < 65536) (hHi : hi16 < 65536) :
    swarPair lo16 hi16 < 2 ^ 32 := by
  rw [show (2 ^ 32 : Nat) = 4294967296 by decide]
  unfold swarPair
  omega

private theorem bv_ofNat_beq_nat_iff (x c : Nat) (hx : x < 2 ^ 32) (hc : c < 2 ^ 32) :
    (BitVec.ofNat 32 x == BitVec.ofNat 32 c) = (x == c) := by
  apply Bool.eq_iff_iff.mpr
  constructor
  · intro h
    have hN := congrArg BitVec.toNat (beq_iff_eq.mp h)
    rw [BitVec.toNat_ofNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hc] at hN
    exact beq_iff_eq.mpr hN
  · intro h
    exact beq_iff_eq.mpr (BitVec.eq_of_toNat_eq (by
      rw [BitVec.toNat_ofNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hc]
      exact beq_iff_eq.mp h))

theorem swarPair_and (lo1 hi1 lo2 hi2 : Nat)
    (hLo1 : lo1 < 65536) (hLo2 : lo2 < 65536) :
    swarPair lo1 hi1 &&& swarPair lo2 hi2 = swarPair (lo1 &&& lo2) (hi1 &&& hi2) := by
  have hAndLo : (lo1 &&& lo2) < 65536 := by
    have : lo1 &&& lo2 ≤ lo1 := Nat.and_le_left
    omega
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_and, swarPair_testBit lo1 hi1 i hLo1, swarPair_testBit lo2 hi2 i hLo2,
      swarPair_testBit (lo1 &&& lo2) (hi1 &&& hi2) i hAndLo]
  by_cases hi : i < 16
  · simp only [hi, ↓reduceIte, Nat.testBit_and]
  · simp only [hi, ↓reduceIte, Nat.testBit_and]

theorem swarPair_or (lo1 hi1 lo2 hi2 : Nat)
    (hLo1 : lo1 < 65536) (hLo2 : lo2 < 65536) :
    swarPair lo1 hi1 ||| swarPair lo2 hi2 = swarPair (lo1 ||| lo2) (hi1 ||| hi2) := by
  have h65536 : (65536 : Nat) = 2 ^ 16 := by decide
  have hOrLo : (lo1 ||| lo2) < 65536 := by
    rw [h65536] at hLo1 hLo2 ⊢
    exact Nat.or_lt_two_pow hLo1 hLo2
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_or, swarPair_testBit lo1 hi1 i hLo1, swarPair_testBit lo2 hi2 i hLo2,
      swarPair_testBit (lo1 ||| lo2) (hi1 ||| hi2) i hOrLo]
  by_cases hi : i < 16
  · simp only [hi, ↓reduceIte, Nat.testBit_or]
  · simp only [hi, ↓reduceIte, Nat.testBit_or]

theorem swarPair_shl (lo hi s : Nat) :
    (swarPair lo hi) <<< s = swarPair (lo <<< s) (hi <<< s) := by
  unfold swarPair
  rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.add_mul,
      Nat.mul_assoc hi 65536 (2 ^ s), Nat.mul_comm 65536 (2 ^ s), ← Nat.mul_assoc]

/-- Shared guard-bit SWAR exponent subtraction lemma covering both `BF16` (`gBits = 8, wBits = 8`)
    and `FP16` (`gBits = 6, wBits = 5`).
    What it computes: `((et2 ||| (2^gBits * 0x00010001)) - de2) &&& ((2^wBits - 1) * 0x00010001)`.
    Why exact: since `deEven, deOdd < 8 <= 2^gBits`, `eTop + 2^gBits - deEven > 0` in lane `[15:0]`
    never borrows across bit 16 into lane `[31:16]`. -/
theorem swar_guard_exp_sub_exact (gBits wBits eTop deEven deOdd : Nat)
    (hgLo : 3 ≤ gBits) (hgHi : gBits ≤ 8) (_hwPos : 1 ≤ wBits) (hwLe : wBits ≤ gBits)
    (he : eTop < 2 ^ gBits) (hdE : deEven < 8) (hdO : deOdd < 8) :
    let guard := 2 ^ gBits
    let mask := 2 ^ wBits - 1
    let et2 := BitVec.ofNat 32 (eTop * 0x00010001)
    let guard2 := BitVec.ofNat 32 (guard * 0x00010001)
    let de2 := BitVec.ofNat 32 deEven ||| (BitVec.ofNat 32 deOdd <<< 16)
    let mask2 := BitVec.ofNat 32 (mask * 0x00010001)
    let diff := (et2 ||| guard2) - de2
    let exp2 := diff &&& mask2
    diff.toNat = swarPair (eTop + guard - deEven) (eTop + guard - deOdd) ∧
    exp2.toNat = swarPair ((eTop + guard - deEven) % 2 ^ wBits)
                          ((eTop + guard - deOdd) % 2 ^ wBits) ∧
    (deEven ≤ eTop → eTop - deEven < 2 ^ wBits → exp2.toNat % 65536 = eTop - deEven) ∧
    (deOdd ≤ eTop → eTop - deOdd < 2 ^ wBits → exp2.toNat / 65536 = eTop - deOdd) := by
  dsimp only []
  have hGuardLe256 : 2 ^ gBits ≤ 256 := by
    change 2 ^ gBits ≤ 2 ^ 8
    exact Nat.pow_le_pow_right (by omega : 0 < 2) hgHi
  have hGuardGe8 : 8 ≤ 2 ^ gBits := by
    change 2 ^ 3 ≤ 2 ^ gBits
    exact Nat.pow_le_pow_right (by omega : 0 < 2) hgLo
  have hMaskLe : 2 ^ wBits - 1 < 65536 := by
    have hWLeG : 2 ^ wBits ≤ 2 ^ gBits := Nat.pow_le_pow_right (by omega : 0 < 2) hwLe
    omega
  have hMul65537 : ∀ x : Nat, x * 0x00010001 = swarPair x x := by
    intro x
    unfold swarPair
    rw [show (0x00010001 : Nat) = 1 + 65536 by rfl, Nat.mul_add, Nat.mul_one]
  have hEtEq : eTop * 0x00010001 = swarPair eTop eTop := hMul65537 eTop
  have hGuardEq : 2 ^ gBits * 0x00010001 = swarPair (2 ^ gBits) (2 ^ gBits) :=
    hMul65537 (2 ^ gBits)
  have hMaskEq : (2 ^ wBits - 1) * 0x00010001 = swarPair (2 ^ wBits - 1) (2 ^ wBits - 1) :=
    hMul65537 (2 ^ wBits - 1)
  have hEt16 : eTop < 65536 := Nat.lt_of_lt_of_le (Nat.lt_of_lt_of_le he hGuardLe256) (by decide)
  have hGuard16 : 2 ^ gBits < 65536 := Nat.lt_of_le_of_lt hGuardLe256 (by decide)
  have hEtLt : eTop * 0x00010001 < 4294967296 := by
    rw [hEtEq]; exact swarPair_lt eTop eTop hEt16 hEt16
  have hGuardLt : 2 ^ gBits * 0x00010001 < 4294967296 := by
    rw [hGuardEq]; exact swarPair_lt (2 ^ gBits) (2 ^ gBits) hGuard16 hGuard16
  have hMaskLt : (2 ^ wBits - 1) * 0x00010001 < 4294967296 := by
    rw [hMaskEq]; exact swarPair_lt _ _ hMaskLe hMaskLe
  have hOr2Pow : eTop ||| 2 ^ gBits = eTop + 2 ^ gBits := by
    have hComm : (eTop ||| 2 ^ gBits) = (1 <<< gBits) ||| eTop := by
      rw [Nat.shiftLeft_eq, Nat.one_mul]
      apply Nat.eq_of_testBit_eq; intro i; simp [Nat.testBit_or, Bool.or_comm]
    rw [hComm, shiftLeft_or_eq_mul_add 1 eTop gBits he, Nat.one_mul, Nat.add_comm]
  have hOrEt : (BitVec.ofNat 32 (eTop * 0x00010001) |||
      BitVec.ofNat 32 (2 ^ gBits * 0x00010001)).toNat =
      swarPair (eTop + 2 ^ gBits) (eTop + 2 ^ gBits) := by
    rw [BitVec.toNat_or, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
        Nat.mod_eq_of_lt hEtLt, Nat.mod_eq_of_lt hGuardLt, hEtEq, hGuardEq,
        swarPair_or eTop eTop (2 ^ gBits) (2 ^ gBits) hEt16 hGuard16, hOr2Pow]
  have hDe2 : (BitVec.ofNat 32 deEven ||| (BitVec.ofNat 32 deOdd <<< 16)).toNat =
      swarPair deEven deOdd := by
    have h16 : (2 ^ 16 : Nat) = 65536 := by decide
    have hDeE32 : deEven < 2 ^ 32 := Nat.lt_trans hdE (by decide)
    have hDeO32 : deOdd < 2 ^ 32 := Nat.lt_trans hdO (by decide)
    have hDeOShl32 : deOdd * 65536 < 2 ^ 32 :=
      Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hdO (by decide : 0 < 65536)) (by decide)
    have hDeE16 : deEven < 2 ^ 16 := Nat.lt_trans hdE (by decide)
    rw [BitVec.toNat_or, BitVec.toNat_shiftLeft, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
        Nat.mod_eq_of_lt hDeE32, Nat.mod_eq_of_lt hDeO32,
        Nat.shiftLeft_eq, h16, Nat.mod_eq_of_lt hDeOShl32]
    have hComm : (deEven ||| deOdd * 65536) = ((deOdd <<< 16) ||| deEven) := by
      rw [Nat.shiftLeft_eq, h16]
      apply Nat.eq_of_testBit_eq; intro i; simp [Nat.testBit_or, Bool.or_comm]
    rw [hComm, shiftLeft_or_eq_mul_add deOdd deEven 16 hDeE16, h16]
    unfold swarPair
    exact Nat.add_comm _ _
  have hDiff : ((BitVec.ofNat 32 (eTop * 0x00010001) |||
      BitVec.ofNat 32 (2 ^ gBits * 0x00010001)) -
      (BitVec.ofNat 32 deEven ||| (BitVec.ofNat 32 deOdd <<< 16))).toNat =
      swarPair (eTop + 2 ^ gBits - deEven) (eTop + 2 ^ gBits - deOdd) := by
    rw [BitVec.toNat_sub, hOrEt, hDe2]
    unfold swarPair
    have hMulDist : (eTop + 2 ^ gBits - deOdd) * 65536 =
        (eTop + 2 ^ gBits) * 65536 - deOdd * 65536 :=
      Nat.mul_sub_right_distrib (eTop + 2 ^ gBits) deOdd 65536
    have hSumLt : (eTop + 2 ^ gBits - deEven) + (eTop + 2 ^ gBits - deOdd) * 65536 < 4294967296 := by
      omega
    have hSubNat :
        4294967296 - (deEven + deOdd * 65536) + ((eTop + 2 ^ gBits) + (eTop + 2 ^ gBits) * 65536) =
        ((eTop + 2 ^ gBits - deEven) + (eTop + 2 ^ gBits - deOdd) * 65536) + 1 * 4294967296 := by
      omega
    rw [hSubNat, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hSumLt]
  have hExp : (((BitVec.ofNat 32 (eTop * 0x00010001) |||
      BitVec.ofNat 32 (2 ^ gBits * 0x00010001)) -
      (BitVec.ofNat 32 deEven ||| (BitVec.ofNat 32 deOdd <<< 16))) &&&
      BitVec.ofNat 32 ((2 ^ wBits - 1) * 0x00010001)).toNat =
      swarPair ((eTop + 2 ^ gBits - deEven) % 2 ^ wBits)
               ((eTop + 2 ^ gBits - deOdd) % 2 ^ wBits) := by
    rw [BitVec.toNat_and, hDiff, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hMaskLt, hMaskEq,
        swarPair_and _ _ _ _ (by omega) hMaskLe,
        Nat.and_two_pow_sub_one_eq_mod, Nat.and_two_pow_sub_one_eq_mod]
  have hModDiv := swarPair_mod_div ((eTop + 2 ^ gBits - deEven) % 2 ^ wBits)
    ((eTop + 2 ^ gBits - deOdd) % 2 ^ wBits)
    (Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.two_pow_pos wBits)) (by omega))
  have hPowDiv : 2 ^ gBits = 2 ^ (gBits - wBits) * 2 ^ wBits := by
    rw [← Nat.pow_add]; congr 1; omega
  refine ⟨hDiff, hExp, ?_, ?_⟩
  · intro hLe hLtW
    rw [hExp, hModDiv.1]
    have hSplit : eTop + 2 ^ gBits - deEven = (eTop - deEven) + 2 ^ (gBits - wBits) * 2 ^ wBits := by
      rw [← hPowDiv]; omega
    rw [hSplit, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hLtW]
  · intro hLe hLtW
    rw [hExp, hModDiv.2]
    have hSplit : eTop + 2 ^ gBits - deOdd = (eTop - deOdd) + 2 ^ (gBits - wBits) * 2 ^ wBits := by
      rw [← hPowDiv]; omega
    rw [hSplit, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hLtW]

/-- `BitVec 32` byte-pair extraction of lanes `(2 * k, 2 * k + 1)` from `(w0, w1)` via
    `vPermB32 0#32 wSrc (if k % 2 == 0 then 0x04010400#32 else 0x04030402#32)`. -/
def readPackedByteFromPair (w0 w1 : BitVec 32) (idx : Nat) : Nat :=
  let w := if idx < 4 then w0 else w1
  let b := idx % 4
  (w.toNat / (2 ^ (8 * b))) % 256

theorem readPackedByteFromPair_lt (w0 w1 : BitVec 32) (idx : Nat) :
    readPackedByteFromPair w0 w1 idx < 256 := by
  unfold readPackedByteFromPair
  exact Nat.mod_lt _ (by omega)

theorem vPermB32_unpack_byte_pair (w0 w1 : BitVec 32) (k : Nat) (hk : k < 4) :
    let wSrc := if k < 2 then w0 else w1
    let sel := if k % 2 == 0 then 0x04010400#32 else 0x04030402#32
    let sm2 := vPermB32 0#32 wSrc sel
    sm2.toNat = swarPair (readPackedByteFromPair w0 w1 (2 * k))
                         (readPackedByteFromPair w0 w1 (2 * k + 1)) := by
  dsimp only []
  have hZero8 : (0#8 : BitVec 8).toNat = 0 := by decide
  have hkCases : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 := by omega
  rcases hkCases with rfl | rfl | rfl | rfl
  · have hb0 := getByte32_0_toNat w0
    have hb1 := getByte32_1_toNat w0
    have hs0 : getByte32 0x04010400#32 0 = 0#8 := by decide
    have hs1 : getByte32 0x04010400#32 1 = 4#8 := by decide
    have hs2 : getByte32 0x04010400#32 2 = 1#8 := by decide
    have hs3 : getByte32 0x04010400#32 3 = 4#8 := by decide
    have hp0 : vPermB32Byte 0#32 w0 0#8 = getByte32 w0 0 := rfl
    have hp1 : vPermB32Byte 0#32 w0 1#8 = getByte32 w0 1 := rfl
    have hp4 : vPermB32Byte 0#32 w0 4#8 = 0#8 := rfl
    have hComp := compose_four_bytes_toNat (getByte32 w0 0).toNat 0 (getByte32 w0 1).toNat 0
      hb0.2 (by decide) hb1.2 (by decide)
    unfold vPermB32 readPackedByteFromPair swarPair
    simp only [Nat.reduceLT, ↓reduceIte, Nat.zero_mod, beq_self_eq_true, Nat.mul_zero,
               Nat.pow_zero, Nat.div_one, Nat.reduceAdd]
    rw [hs0, hs1, hs2, hs3, hp0, hp1, hp4, hZero8, BitVec.toNat_ofNat,
        Nat.mod_eq_of_lt (by rw [hComp.1]; exact hComp.2), hComp.1, hb0.1, hb1.1]
    rw [show (8 * 1 : Nat) = 8 by rfl, show (2 ^ 8 : Nat) = 256 by decide]
    omega
  · have hb2 := getByte32_2_toNat w0
    have hb3 := getByte32_3_toNat w0
    have hs0 : getByte32 0x04030402#32 0 = 2#8 := by decide
    have hs1 : getByte32 0x04030402#32 1 = 4#8 := by decide
    have hs2 : getByte32 0x04030402#32 2 = 3#8 := by decide
    have hs3 : getByte32 0x04030402#32 3 = 4#8 := by decide
    have hp2 : vPermB32Byte 0#32 w0 2#8 = getByte32 w0 2 := rfl
    have hp3 : vPermB32Byte 0#32 w0 3#8 = getByte32 w0 3 := rfl
    have hp4 : vPermB32Byte 0#32 w0 4#8 = 0#8 := rfl
    have hComp := compose_four_bytes_toNat (getByte32 w0 2).toNat 0 (getByte32 w0 3).toNat 0
      hb2.2 (by decide) hb3.2 (by decide)
    unfold vPermB32 readPackedByteFromPair swarPair
    simp only [Nat.reduceLT, ↓reduceIte, Nat.one_mod, show ((1 : Nat) == 0) = false by decide,
               Bool.false_eq_true]
    rw [hs0, hs1, hs2, hs3, hp2, hp3, hp4, hZero8, BitVec.toNat_ofNat,
        Nat.mod_eq_of_lt (by rw [hComp.1]; exact hComp.2), hComp.1, hb2.1, hb3.1]
    simp only [Nat.reduceMul, Nat.reduceAdd, Nat.reduceLT, ↓reduceIte, Nat.reduceMod, Nat.reducePow]
    omega
  · have hb0 := getByte32_0_toNat w1
    have hb1 := getByte32_1_toNat w1
    have hs0 : getByte32 0x04010400#32 0 = 0#8 := by decide
    have hs1 : getByte32 0x04010400#32 1 = 4#8 := by decide
    have hs2 : getByte32 0x04010400#32 2 = 1#8 := by decide
    have hs3 : getByte32 0x04010400#32 3 = 4#8 := by decide
    have hp0 : vPermB32Byte 0#32 w1 0#8 = getByte32 w1 0 := rfl
    have hp1 : vPermB32Byte 0#32 w1 1#8 = getByte32 w1 1 := rfl
    have hp4 : vPermB32Byte 0#32 w1 4#8 = 0#8 := rfl
    have hComp := compose_four_bytes_toNat (getByte32 w1 0).toNat 0 (getByte32 w1 1).toNat 0
      hb0.2 (by decide) hb1.2 (by decide)
    unfold vPermB32 readPackedByteFromPair swarPair
    simp only [show ¬ (2 < 2) by omega, ↓reduceIte, Nat.reduceMod, beq_self_eq_true]
    rw [hs0, hs1, hs2, hs3, hp0, hp1, hp4, hZero8, BitVec.toNat_ofNat,
        Nat.mod_eq_of_lt (by rw [hComp.1]; exact hComp.2), hComp.1, hb0.1, hb1.1]
    simp only [Nat.reduceMul, Nat.reduceAdd, show ¬ (4 < 4) by omega, show ¬ (5 < 4) by omega,
               ↓reduceIte, Nat.reduceMod, Nat.mul_zero, Nat.pow_zero, Nat.div_one,
               Nat.mul_one, Nat.reducePow]
    omega
  · have hb2 := getByte32_2_toNat w1
    have hb3 := getByte32_3_toNat w1
    have hs0 : getByte32 0x04030402#32 0 = 2#8 := by decide
    have hs1 : getByte32 0x04030402#32 1 = 4#8 := by decide
    have hs2 : getByte32 0x04030402#32 2 = 3#8 := by decide
    have hs3 : getByte32 0x04030402#32 3 = 4#8 := by decide
    have hp2 : vPermB32Byte 0#32 w1 2#8 = getByte32 w1 2 := rfl
    have hp3 : vPermB32Byte 0#32 w1 3#8 = getByte32 w1 3 := rfl
    have hp4 : vPermB32Byte 0#32 w1 4#8 = 0#8 := rfl
    have hComp := compose_four_bytes_toNat (getByte32 w1 2).toNat 0 (getByte32 w1 3).toNat 0
      hb2.2 (by decide) hb3.2 (by decide)
    unfold vPermB32 readPackedByteFromPair swarPair
    simp only [show ¬ (3 < 2) by omega, ↓reduceIte, Nat.reduceMod,
               show ((1 : Nat) == 0) = false by decide, Bool.false_eq_true]
    rw [hs0, hs1, hs2, hs3, hp2, hp3, hp4, hZero8, BitVec.toNat_ofNat,
        Nat.mod_eq_of_lt (by rw [hComp.1]; exact hComp.2), hComp.1, hb2.1, hb3.1]
    simp only [Nat.reduceMul, Nat.reduceAdd, show ¬ (6 < 4) by omega, show ¬ (7 < 4) by omega,
               ↓reduceIte, Nat.reduceMod, Nat.reducePow]
    omega

theorem bv32_shr_and_pow_eq (x : BitVec 32) (sh width : Nat) (hw : width ≤ 31) :
    ((x >>> sh) &&& (BitVec.ofNat 32 (2 ^ width - 1))).toNat = (x.toNat / 2 ^ sh) % 2 ^ width := by
  have hPowLe : 2 ^ width ≤ 2 ^ 31 := Nat.pow_le_pow_right (by omega) hw
  have hPowSubLt : 2 ^ width - 1 < 4294967296 := by omega
  rw [BitVec.toNat_and, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt hPowSubLt, Nat.and_two_pow_sub_one_eq_mod]

theorem swarPair_lo_eq_zero_iff (smBv : BitVec 32) (smEven smOdd : Nat)
    (hSm : smBv.toNat = swarPair smEven smOdd) (hELt : smEven < 256) :
    ((smBv &&& 0xFF#32) == 0#32) = (smEven == 0) := by
  have hEq : (smBv &&& 0xFF#32).toNat = smEven := by
    have hFF : (0xFF#32 : BitVec 32).toNat = swarPair 255 0 := by decide
    rw [BitVec.toNat_and, hSm, hFF, swarPair_and _ _ _ _ (by omega) (by decide)]
    have h1 : smEven &&& 255 = smEven := by
      rw [show (255 : Nat) = 2 ^ 8 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod,
          Nat.mod_eq_of_lt hELt]
    rw [h1, Nat.and_zero]
    unfold swarPair; omega
  apply Bool.eq_iff_iff.mpr
  constructor
  · intro h; exact beq_iff_eq.mpr (by rw [← hEq]; exact congrArg BitVec.toNat (beq_iff_eq.mp h))
  · intro h; exact beq_iff_eq.mpr (BitVec.eq_of_toNat_eq (by rw [hEq]; exact beq_iff_eq.mp h))

theorem swarPair_hi_eq_zero_iff (smBv : BitVec 32) (smEven smOdd : Nat)
    (hSm : smBv.toNat = swarPair smEven smOdd) (hELt : smEven < 65536) :
    ((smBv >>> 16) == 0#32) = (smOdd == 0) := by
  have hEq : (smBv >>> 16).toNat = smOdd := by
    rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, hSm,
        show (2 ^ 16 : Nat) = 65536 by decide]
    exact (swarPair_mod_div smEven smOdd hELt).2
  apply Bool.eq_iff_iff.mpr
  constructor
  · intro h; exact beq_iff_eq.mpr (by rw [← hEq]; exact congrArg BitVec.toNat (beq_iff_eq.mp h))
  · intro h; exact beq_iff_eq.mpr (BitVec.eq_of_toNat_eq (by rw [hEq]; exact beq_iff_eq.mp h))

theorem exists_pow_range_of_pos :
    ∀ (w n : Nat), 1 ≤ n → n < 2 ^ w → ∃ d : Nat, 2 ^ d ≤ n ∧ n < 2 ^ (d + 1) := by
  intro w
  induction w with
  | zero =>
    intro n hn hLt
    simp at hLt
    omega
  | succ w ih =>
    intro n hn hLt
    by_cases hGe : 2 ^ w ≤ n
    · exact ⟨w, hGe, hLt⟩
    · exact ih n hn (by omega)

theorem bitLen_or_one (n : Nat) (hn : 1 ≤ n) :
    bitLen (n ||| 1) = bitLen n := by
  rcases exists_pow_range_of_pos n n hn (Nat.lt_pow_self (Nat.le_refl 2)) with ⟨d, hLo, hHi⟩
  have hBlN : bitLen n = d + 1 := bitLen_eq_of_two_pow_range d n hLo hHi
  rw [nat_or_one_eq n]
  by_cases hEv : n % 2 = 0
  · have hb : (n % 2 == 0) = true := beq_iff_eq.mpr hEv
    simp only [hb, ↓reduceIte]
    have hdPos : 1 ≤ d := by
      cases d with
      | zero => simp at hLo hHi; omega
      | succ _ => omega
    have hTwoPowEven : (2 ^ (d + 1)) % 2 = 0 := by
      rw [Nat.pow_succ]
      omega
    have hHiSucc : n + 1 < 2 ^ (d + 1) := by omega
    exact (bitLen_eq_of_two_pow_range d (n + 1) (by omega) hHiSucc).trans hBlN.symm
  · have hb : (n % 2 == 0) = false := beq_false_of_ne hEv
    simp only [hb, Bool.false_eq_true, ↓reduceIte]

/-- Parameterized `clz32` subnormal normalization lemma for `BF16` (`pBits = 7, prescaleExp = 8`)
    and `FP16` (`pBits = 10, prescaleExp = 10`). -/
theorem clz32_subnormal_prescale_exact
    (pBits prescaleExp mant : Nat)
    (hp : 1 ≤ pBits ∧ pBits ≤ 16)
    (hScaleGe : pBits ≤ prescaleExp)
    (hmPos : 1 ≤ mant) (hmLt : mant < 2 ^ pBits) :
    let lz := clz32 (BitVec.ofNat 32 (mant ||| 1)) - (31 - pBits)
    let expOut := (prescaleExp + 1) - lz
    let mantOut := (mant <<< lz) &&& (2 ^ pBits - 1)
    1 ≤ lz ∧ lz ≤ pBits ∧
    1 ≤ expOut ∧ expOut ≤ prescaleExp ∧
    mantOut < 2 ^ pBits ∧
    (2 ^ pBits + mantOut) * (2 ^ (expOut - 1)) = mant * (2 ^ prescaleExp) := by
  dsimp only []
  rcases exists_pow_range_of_pos pBits mant hmPos hmLt with ⟨d, hLo, hHi⟩
  have hdLtP : d < pBits := by
    by_cases hGe : pBits ≤ d
    · have := Nat.pow_le_pow_right (by omega : 0 < 2) hGe
      omega
    · omega
  have hmOrLt : (mant ||| 1) < 2 ^ 32 := by
    have h1 : (mant ||| 1) ≤ mant + 1 := by
      rw [nat_or_one_eq]; split <;> omega
    have h2 : 2 ^ pBits ≤ 2 ^ 16 := Nat.pow_le_pow_right (by omega) hp.2
    omega
  have hBv : (BitVec.ofNat 32 (mant ||| 1)).toNat = mant ||| 1 := by
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hmOrLt]
  have hBl : bitLen (mant ||| 1) = d + 1 := by
    rw [bitLen_or_one mant hmPos]
    exact bitLen_eq_of_two_pow_range d mant hLo hHi
  have hClz : clz32 (BitVec.ofNat 32 (mant ||| 1)) = 31 - d := by
    unfold clz32
    rw [hBv, hBl]
    omega
  have hLz : clz32 (BitVec.ofNat 32 (mant ||| 1)) - (31 - pBits) = pBits - d := by
    rw [hClz]; omega
  have hExp : (prescaleExp + 1) - (pBits - d) = (prescaleExp - pBits) + d + 1 := by omega
  rw [hLz]
  have hShiftLo : 2 ^ pBits ≤ mant * 2 ^ (pBits - d) := by
    have hPowEq : 2 ^ pBits = 2 ^ d * 2 ^ (pBits - d) := by
      rw [← Nat.pow_add]; congr 1; omega
    rw [hPowEq]
    exact Nat.mul_le_mul_right _ hLo
  have hShiftHi : mant * 2 ^ (pBits - d) < 2 * 2 ^ pBits := by
    have hPowEq : 2 * 2 ^ pBits = 2 ^ (d + 1) * 2 ^ (pBits - d) := by
      rw [← Nat.pow_succ', ← Nat.pow_add]; congr 1; omega
    rw [hPowEq]
    exact Nat.mul_lt_mul_of_pos_right hHi (Nat.two_pow_pos _)
  have hMantOut : ((mant <<< (pBits - d)) &&& (2 ^ pBits - 1)) =
      mant * 2 ^ (pBits - d) - 2 ^ pBits := by
    rw [Nat.and_two_pow_sub_one_eq_mod, Nat.shiftLeft_eq]
    have hSub : mant * 2 ^ (pBits - d) = (mant * 2 ^ (pBits - d) - 2 ^ pBits) + 1 * 2 ^ pBits := by
      omega
    have hRemLt : mant * 2 ^ (pBits - d) - 2 ^ pBits < 2 ^ pBits := by omega
    conv => lhs; rw [hSub]
    rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hRemLt]
  refine ⟨by omega, by omega, by omega, by omega, ?_, ?_⟩
  · rw [Nat.and_two_pow_sub_one_eq_mod]
    exact Nat.mod_lt _ (Nat.two_pow_pos pBits)
  · rw [hMantOut, hExp]
    have hAdd : 2 ^ pBits + (mant * 2 ^ (pBits - d) - 2 ^ pBits) = mant * 2 ^ (pBits - d) := by
      omega
    rw [hAdd, Nat.mul_assoc, ← Nat.pow_add]
    congr 2
    omega

/-- Shared helper for extracting sign bit `7` of `bf16SignMant8PackSm sign mant` into `[15]`. -/
theorem bf16SignMant8PackSm_and_128_shl8 (sign mant : Nat) (hs : sign < 2) (hm : mant < 128) :
    ((bf16SignMant8PackSm sign mant &&& 0x80) <<< 8) = sign * 32768 := by
  have hArith : bf16SignMant8PackSm sign mant = sign * 128 + mant := by
    unfold bf16SignMant8PackSm
    exact shiftLeft_or_eq_mul_add sign mant 7 hm
  have h128Mod : (0x80 : Nat) % 2 ^ 7 = 0 := by decide
  have hs01 : sign = 0 ∨ sign = 1 := by omega
  rcases hs01 with rfl | rfl
  · have hAnd : (0 * 128 + mant) &&& 0x80 = 0 := by
      apply Nat.eq_of_testBit_eq
      intro i
      rw [Nat.testBit_and, Nat.zero_mul, Nat.zero_add]
      have h0Bit : Nat.testBit 0 i = false :=
        Nat.testBit_lt_two_pow (Nat.two_pow_pos i)
      rw [h0Bit]
      by_cases hi7 : i < 7
      · have h128Bit : (0x80 : Nat).testBit i = false := by
          have ht := Nat.testBit_mod_two_pow 0x80 7 i
          rw [h128Mod, decide_eq_true hi7, Bool.true_and,
              Nat.testBit_lt_two_pow (Nat.two_pow_pos i)] at ht
          exact ht.symm
        rw [h128Bit, Bool.and_false]
      · have hM128 : mant < 2 ^ 7 := by
          simpa [show (2 ^ 7 : Nat) = 128 by decide] using hm
        have hM7 : mant.testBit i = false :=
          Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hM128
            (Nat.pow_le_pow_right (by omega : 0 < 2) (by omega : 7 ≤ i)))
        rw [hM7, Bool.false_and]
    rw [hArith, hAnd]; rfl
  · have hAnd : (1 * 128 + mant) &&& 0x80 = 128 := by
      have hOr : (1 * 128 + mant) = (1 <<< 7) ||| mant :=
        (shiftLeft_or_eq_mul_add 1 mant 7 hm).symm
      rw [hOr]
      apply Nat.eq_of_testBit_eq
      intro i
      rw [Nat.testBit_and, Nat.testBit_or, Nat.testBit_shiftLeft]
      by_cases hi7 : i = 7
      · subst hi7
        have hM7 : mant.testBit 7 = false :=
          Nat.testBit_lt_two_pow (by simpa [show (2 ^ 7 : Nat) = 128 by decide] using hm)
        rw [hM7, Bool.or_false]
        decide
      · have h80 : (0x80 : Nat).testBit i = false := by
          by_cases hiLt7 : i < 7
          · have ht := Nat.testBit_mod_two_pow 0x80 7 i
            rw [h128Mod, decide_eq_true hiLt7, Bool.true_and,
                Nat.testBit_lt_two_pow (Nat.two_pow_pos i)] at ht
            exact ht.symm
          · exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by decide : 0x80 < 2 ^ 8)
              (Nat.pow_le_pow_right (by omega : 0 < 2) (by omega : 8 ≤ i)))
        rw [h80, Bool.and_false]
    rw [hArith, hAnd]; decide

/-- Exact sign-antisymmetry of `rneGridIndex`: `rneGridIndex H (-y) = -rneGridIndex H y`
    for every positive half-ULP `H > 0` and integer `y : Int`. -/
theorem rneGridIndex_neg (H y : Int) (hH : 0 < H) :
    rneGridIndex H (-y) = -rneGridIndex H y := by
  unfold rneGridIndex
  dsimp only []
  let step : Int := 2 * H
  have hStepPos : 0 < step := by omega
  let q := y / step
  let r := y % step
  have hr0 : 0 ≤ r := Int.emod_nonneg y (by omega)
  have hrLt : r < step := Int.emod_lt_of_pos y hStepPos
  have hdm : step * q + r = y := by
    rw [Int.mul_comm]; exact Int.ediv_mul_add_emod y step
  by_cases hrZero : r = 0
  · have hyNeg : -y = step * (-q) + 0 := by
      rw [Int.add_zero, Int.mul_neg]; omega
    have hdmNeg := int_ediv_emod_of_eq (-y) step (-q) 0 hStepPos hyNeg (by omega) hStepPos
    change (if (-y) % step < H then (-y) / step
            else if H < (-y) % step then (-y) / step + 1
            else if ((-y) / step) % 2 == 0 then (-y) / step else (-y) / step + 1) =
           -(if r < H then q
             else if H < r then q + 1
             else if q % 2 == 0 then q else q + 1)
    rw [hdmNeg.1, hdmNeg.2, hrZero]
    simp [hH]
  · have hyNeg : -y = step * (-q - 1) + (step - r) := by
      have : step * (-q - 1) = -(step * q) - step := by
        have hSub : -q - 1 = -(q + 1) := by omega
        rw [hSub, Int.mul_neg, Int.mul_add, Int.mul_one]; omega
      omega
    have hdmNeg := int_ediv_emod_of_eq (-y) step (-q - 1) (step - r)
      hStepPos hyNeg (by omega) (by omega)
    change (if (-y) % step < H then (-y) / step
            else if H < (-y) % step then (-y) / step + 1
            else if ((-y) / step) % 2 == 0 then (-y) / step else (-y) / step + 1) =
           -(if r < H then q
             else if H < r then q + 1
             else if q % 2 == 0 then q else q + 1)
    rw [hdmNeg.1, hdmNeg.2]
    by_cases hrLtH : r < H
    · have hNegGt : H < step - r := by omega
      have hNegNotLt : ¬ (step - r < H) := by omega
      simp [hrLtH, hNegNotLt, hNegGt]
    · by_cases hrGtH : H < r
      · have hNegLt : step - r < H := by omega
        simp [hrLtH, hrGtH, hNegLt]; omega
      · have hrEqH : r = H := by omega
        have hNegEqH : step - H = H := by omega
        rw [hrEqH, hNegEqH]
        simp only [Int.lt_irrefl, ↓reduceIte]
        have hdm2 := Int.ediv_mul_add_emod q 2
        have hqMod0 : 0 ≤ q % 2 := Int.emod_nonneg q (by omega)
        have hqModLt : q % 2 < 2 := Int.emod_lt_of_pos q (by omega)
        by_cases hqEv : q % 2 = 0
        · have hbPos : (q % 2 == 0) = true := beq_iff_eq.mpr hqEv
          have hNegEq : -q - 1 = 2 * (-(q / 2) - 1) + 1 := by omega
          have hNegDm := int_ediv_emod_of_eq (-q - 1) 2 (-(q / 2) - 1) 1
            (by omega) hNegEq (by omega) (by omega)
          have hbNeg : ((-q - 1) % 2 == 0) = false := beq_false_of_ne (by rw [hNegDm.2]; omega)
          simp only [hbPos, hbNeg, Bool.false_eq_true, ↓reduceIte]
          omega
        · have hqOdd : q % 2 = 1 := by omega
          have hbPos : (q % 2 == 0) = false := beq_false_of_ne hqEv
          have hNegEq : -q - 1 = 2 * (-(q / 2) - 1) + 0 := by omega
          have hNegDm := int_ediv_emod_of_eq (-q - 1) 2 (-(q / 2) - 1) 0
            (by omega) hNegEq (by omega) (by omega)
          have hbNeg : ((-q - 1) % 2 == 0) = true := beq_iff_eq.mpr hNegDm.2
          simp only [hbPos, hbNeg, Bool.false_eq_true, ↓reduceIte]
          omega

/-! ## 2. `VOP3P` Packed `BF16` (`subfmt 22`) Pair Unpacker -/

/-- Exact Lean `BitVec 32` formalization of `unpack_bf16_8oct_11bit_pair_u32_rdna4`
    (`gpu_amd/rdna4/common/vop3p_float_unpack.hpp:62-84`).
    What it computes: unpacks even/odd `BF16` lanes `2 * k` and `2 * k + 1` in one 32-bit word
    via `vPermB32`, guard-bit exponent subtraction `((et2 ||| 0x01000100) - de2) &&& 0x00FF00FF`,
    and `zmask` sentinel masking.
    Why exact: guard bit `0x0100` in `[15:0]` absorbs `de_e <= 7` even when `e_top < de_e`
    (such as a `+0.0` sentinel), isolating `[15:0]` and `[31:16]` with zero borrow bleed. -/
def unpackBf16Subfmt22PairU32 (eTop w0 w1 cw16 hi8 : BitVec 32) (k : Nat) : BitVec 32 :=
  let et2 := (eTop &&& 0xFF#32) * 0x00010001#32
  let wSrc := if k < 2 then w0 else w1
  let sel := if k % 2 == 0 then 0x04010400#32 else 0x04030402#32
  let sm2 := vPermB32 0#32 wSrc sel
  let deEven := (((hi8 >>> (2 * k)) &&& 1#32) <<< 2) ||| ((cw16 >>> (4 * k)) &&& 3#32)
  let deOdd := (((hi8 >>> (2 * k + 1)) &&& 1#32) <<< 2) ||| ((cw16 >>> (4 * k + 2)) &&& 3#32)
  let de2 := deEven ||| (deOdd <<< 16)
  let exp2 := ((et2 ||| 0x01000100#32) - de2) &&& 0x00FF00FF#32
  let sgn2 := (sm2 &&& 0x00800080#32) <<< 8
  let mant2 := sm2 &&& 0x007F007F#32
  let raw2 := sgn2 ||| (exp2 <<< 7) ||| mant2
  let smEven := sm2 &&& 0xFF#32
  let smOdd := sm2 >>> 16
  let zmask :=
    (if eTop == 0#32 || (smEven == 0#32 && deEven == 7#32) then 0#32 else 0x0000FFFF#32) |||
    (if eTop == 0#32 || (smOdd == 0#32 && deOdd == 7#32) then 0#32 else 0xFFFF0000#32)
  raw2 &&& zmask

/-- Valid single-lane `subfmt 22` (`BF16` `8`-octave) encoded input predicate relative to row `eTop`:
    either the `+0.0` sentinel `(raw == 0, smByte == 0, expDelta == 7)`, or a normal `BF16`
    (`1 <= exp <= eTop <= 254`, `eTop - exp <= 7`, excluding the reserved `+0.0` sentinel slot). -/
def ValidBf16Subfmt22Lane (eTop raw smByte expDelta : Nat) : Prop :=
  eTop ≤ 254 ∧
  raw < 65536 ∧
  smByte < 256 ∧
  expDelta < 8 ∧
  ((raw = 0 ∧ smByte = 0 ∧ expDelta = 7) ∨
   (1 ≤ extractExp 8 7 raw ∧
    extractExp 8 7 raw ≤ eTop ∧
    eTop - extractExp 8 7 raw = expDelta ∧
    smByte = ((extractSign 8 7 raw) <<< 7) ||| (extractMan 7 raw) ∧
    ¬ (smByte = 0 ∧ expDelta = 7)))

private theorem unpack_bf16_8oct_11bit_pair_form (eTop w0 w1 cw16 hi8 : BitVec 32) (k : Nat)
    (hk : k < 4) :
    let smEven := readPackedByteFromPair w0 w1 (2 * k)
    let smOdd := readPackedByteFromPair w0 w1 (2 * k + 1)
    let deEven := ((hi8.toNat / 2 ^ (2 * k)) % 2) * 4 + (cw16.toNat / 2 ^ (4 * k)) % 4
    let deOdd := ((hi8.toNat / 2 ^ (2 * k + 1)) % 2) * 4 + (cw16.toNat / 2 ^ (4 * k + 2)) % 4
    let et := eTop.toNat % 256
    let expEven := (et + 256 - deEven) % 256
    let expOdd := (et + 256 - deOdd) % 256
    let laneEven :=
      if eTop == 0#32 || (smEven == 0 && deEven == 7) then 0
      else (((smEven &&& 128) * 256) ||| (expEven * 128) ||| (smEven &&& 127))
    let laneOdd :=
      if eTop == 0#32 || (smOdd == 0 && deOdd == 7) then 0
      else (((smOdd &&& 128) * 256) ||| (expOdd * 128) ||| (smOdd &&& 127))
    (unpackBf16Subfmt22PairU32 eTop w0 w1 cw16 hi8 k).toNat = swarPair laneEven laneOdd ∧
    laneEven < 65536 ∧ laneOdd < 65536 := by
  dsimp only []
  let smEven := readPackedByteFromPair w0 w1 (2 * k)
  let smOdd := readPackedByteFromPair w0 w1 (2 * k + 1)
  have hSmELt : smEven < 256 := readPackedByteFromPair_lt w0 w1 (2 * k)
  have hSmOLt : smOdd < 256 := readPackedByteFromPair_lt w0 w1 (2 * k + 1)
  have hSm2 : (vPermB32 0#32 (if k < 2 then w0 else w1)
      (if k % 2 == 0 then 0x04010400#32 else 0x04030402#32)).toNat = swarPair smEven smOdd :=
    vPermB32_unpack_byte_pair w0 w1 k hk
  have hEtLt : eTop.toNat % 256 < 256 := Nat.mod_lt _ (by omega)
  have hEt : (eTop &&& 0xFF#32).toNat = eTop.toNat % 256 := by
    have h1 : (0xFF#32 : BitVec 32).toNat = 2 ^ 8 - 1 := by decide
    rw [BitVec.toNat_and, h1, Nat.and_two_pow_sub_one_eq_mod]
  have hEtMulLt : (eTop.toNat % 256) * 0x00010001 < 2 ^ 32 := by omega
  have hEtMul : ((eTop &&& 0xFF#32) * 0x00010001#32).toNat =
      (eTop.toNat % 256) * 0x00010001 := by
    rw [BitVec.toNat_mul, hEt, show (0x00010001#32 : BitVec 32).toNat = 0x00010001 by decide,
        Nat.mod_eq_of_lt hEtMulLt]
  have hHiEMod : (hi8.toNat / 2 ^ (2 * k)) % 2 < 2 := Nat.mod_lt _ (by omega)
  have hHiOMod : (hi8.toNat / 2 ^ (2 * k + 1)) % 2 < 2 := Nat.mod_lt _ (by omega)
  have hCwEMod : (cw16.toNat / 2 ^ (4 * k)) % 4 < 4 := Nat.mod_lt _ (by omega)
  have hCwOMod : (cw16.toNat / 2 ^ (4 * k + 2)) % 4 < 4 := Nat.mod_lt _ (by omega)
  let deEven := ((hi8.toNat / 2 ^ (2 * k)) % 2) * 4 + (cw16.toNat / 2 ^ (4 * k)) % 4
  let deOdd := ((hi8.toNat / 2 ^ (2 * k + 1)) % 2) * 4 + (cw16.toNat / 2 ^ (4 * k + 2)) % 4
  have hDeELt : deEven < 8 := by dsimp [deEven]; omega
  have hDeOLt : deOdd < 8 := by dsimp [deOdd]; omega
  have hDeEvenEq : ((((hi8 >>> (2 * k)) &&& 1#32) <<< 2) ||| ((cw16 >>> (4 * k)) &&& 3#32)).toNat =
      deEven := by
    have hHiBit : ((hi8 >>> (2 * k)) &&& 1#32).toNat = (hi8.toNat / 2 ^ (2 * k)) % 2 := by
      simpa using bv32_shr_and_pow_eq hi8 (2 * k) 1 (by omega)
    have hCwCr : ((cw16 >>> (4 * k)) &&& 3#32).toNat = (cw16.toNat / 2 ^ (4 * k)) % 4 := by
      simpa using bv32_shr_and_pow_eq cw16 (4 * k) 2 (by omega)
    have hShlLt32 : ((hi8.toNat / 2 ^ (2 * k)) % 2) * 2 ^ 2 < 2 ^ 32 := by omega
    have hShlLt : (((hi8 >>> (2 * k)) &&& 1#32) <<< 2).toNat =
        ((hi8.toNat / 2 ^ (2 * k)) % 2) * 4 := by
      rw [BitVec.toNat_shiftLeft, hHiBit, Nat.shiftLeft_eq, Nat.mod_eq_of_lt hShlLt32]
    rw [BitVec.toNat_or, hShlLt, hCwCr]
    have hShl := shiftLeft_or_eq_mul_add ((hi8.toNat / 2 ^ (2 * k)) % 2)
      ((cw16.toNat / 2 ^ (4 * k)) % 4) 2 hCwEMod
    rw [Nat.shiftLeft_eq] at hShl
    exact hShl
  have hDeOddEq : ((((hi8 >>> (2 * k + 1)) &&& 1#32) <<< 2) ||| ((cw16 >>> (4 * k + 2)) &&& 3#32)).toNat =
      deOdd := by
    have hHiBit : ((hi8 >>> (2 * k + 1)) &&& 1#32).toNat = (hi8.toNat / 2 ^ (2 * k + 1)) % 2 := by
      simpa using bv32_shr_and_pow_eq hi8 (2 * k + 1) 1 (by omega)
    have hCwCr : ((cw16 >>> (4 * k + 2)) &&& 3#32).toNat = (cw16.toNat / 2 ^ (4 * k + 2)) % 4 := by
      simpa using bv32_shr_and_pow_eq cw16 (4 * k + 2) 2 (by omega)
    have hShlLt32 : ((hi8.toNat / 2 ^ (2 * k + 1)) % 2) * 2 ^ 2 < 2 ^ 32 := by omega
    have hShlLt : (((hi8 >>> (2 * k + 1)) &&& 1#32) <<< 2).toNat =
        ((hi8.toNat / 2 ^ (2 * k + 1)) % 2) * 4 := by
      rw [BitVec.toNat_shiftLeft, hHiBit, Nat.shiftLeft_eq, Nat.mod_eq_of_lt hShlLt32]
    rw [BitVec.toNat_or, hShlLt, hCwCr]
    have hShl := shiftLeft_or_eq_mul_add ((hi8.toNat / 2 ^ (2 * k + 1)) % 2)
      ((cw16.toNat / 2 ^ (4 * k + 2)) % 4) 2 hCwOMod
    rw [Nat.shiftLeft_eq] at hShl
    exact hShl
  have hDeEBv : (((hi8 >>> (2 * k)) &&& 1#32) <<< 2) ||| ((cw16 >>> (4 * k)) &&& 3#32) =
      BitVec.ofNat 32 deEven := by
    apply BitVec.eq_of_toNat_eq
    rw [hDeEvenEq, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : deEven < 2 ^ 32)]
  have hDeOBv : (((hi8 >>> (2 * k + 1)) &&& 1#32) <<< 2) ||| ((cw16 >>> (4 * k + 2)) &&& 3#32) =
      BitVec.ofNat 32 deOdd := by
    apply BitVec.eq_of_toNat_eq
    rw [hDeOddEq, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : deOdd < 2 ^ 32)]
  have hEt2Bv : ((eTop &&& 0xFF#32) * 0x00010001#32) =
      BitVec.ofNat 32 ((eTop.toNat % 256) * 0x00010001) := by
    apply BitVec.eq_of_toNat_eq
    rw [hEtMul, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hEtMulLt]
  have hSwarExp := swar_guard_exp_sub_exact 8 8 (eTop.toNat % 256) deEven deOdd
    (by omega) (by omega) (by omega) (by omega) hEtLt hDeELt hDeOLt
  let expEven := (eTop.toNat % 256 + 256 - deEven) % 256
  let expOdd := (eTop.toNat % 256 + 256 - deOdd) % 256
  have hExp2Nat : (((((eTop &&& 0xFF#32) * 0x00010001#32) ||| 0x01000100#32) -
      (((((hi8 >>> (2 * k)) &&& 1#32) <<< 2) ||| ((cw16 >>> (4 * k)) &&& 3#32)) |||
       (((((hi8 >>> (2 * k + 1)) &&& 1#32) <<< 2) ||| ((cw16 >>> (4 * k + 2)) &&& 3#32)) <<< 16))) &&&
      0x00FF00FF#32).toNat = swarPair expEven expOdd := by
    rw [hEt2Bv, hDeEBv, hDeOBv]
    exact hSwarExp.2.1
  let smBv := vPermB32 0#32 (if k < 2 then w0 else w1)
    (if k % 2 == 0 then 0x04010400#32 else 0x04030402#32)
  have hSgnMask : (0x00800080#32).toNat = swarPair 128 128 := by decide
  have hMantMask : (0x007F007F#32).toNat = swarPair 127 127 := by decide
  have hSmELt16 : smEven < 65536 := Nat.lt_trans hSmELt (by decide)
  have hSgnAnd : (smBv &&& 0x00800080#32).toNat = swarPair (smEven &&& 128) (smOdd &&& 128) := by
    rw [BitVec.toNat_and, hSm2, hSgnMask, swarPair_and _ _ _ _ hSmELt16 (by decide)]
  have hSgnAndELe : smEven &&& 128 ≤ 128 := Nat.and_le_right
  have hSgnAndOLe : smOdd &&& 128 ≤ 128 := Nat.and_le_right
  have hSgnLt1 : (smEven &&& 128) * 256 < 65536 :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul_right 256 Nat.and_le_right) (by decide)
  have hSgnLt2 : (smOdd &&& 128) * 256 < 65536 :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul_right 256 Nat.and_le_right) (by decide)
  have hSgnShl : ((smBv &&& 0x00800080#32) <<< 8).toNat =
      swarPair ((smEven &&& 128) * 256) ((smOdd &&& 128) * 256) := by
    rw [BitVec.toNat_shiftLeft, hSgnAnd, swarPair_shl, Nat.shiftLeft_eq, Nat.shiftLeft_eq,
        show (2 ^ 8 : Nat) = 256 by decide]
    exact Nat.mod_eq_of_lt (swarPair_lt_two_pow_32 _ _ hSgnLt1 hSgnLt2)
  have hExpELt : expEven < 256 := Nat.mod_lt _ (by decide)
  have hExpOLt : expOdd < 256 := Nat.mod_lt _ (by decide)
  have hExpELt128 : expEven * 128 < 65536 :=
    Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hExpELt (by decide : 0 < 128)) (by decide)
  have hExpOLt128 : expOdd * 128 < 65536 :=
    Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hExpOLt (by decide : 0 < 128)) (by decide)
  have hExpShl : (((((eTop &&& 0xFF#32) * 0x00010001#32 ||| 0x01000100#32) -
      (((((hi8 >>> (2 * k)) &&& 1#32) <<< 2) ||| ((cw16 >>> (4 * k)) &&& 3#32)) |||
       (((((hi8 >>> (2 * k + 1)) &&& 1#32) <<< 2) ||| ((cw16 >>> (4 * k + 2)) &&& 3#32)) <<< 16))) &&&
      0x00FF00FF#32) <<< 7).toNat = swarPair (expEven * 128) (expOdd * 128) := by
    rw [BitVec.toNat_shiftLeft, hExp2Nat, swarPair_shl, Nat.shiftLeft_eq, Nat.shiftLeft_eq,
        show (2 ^ 7 : Nat) = 128 by decide]
    exact Nat.mod_eq_of_lt (swarPair_lt_two_pow_32 _ _ hExpELt128 hExpOLt128)
  have hMantAnd : (smBv &&& 0x007F007F#32).toNat = swarPair (smEven &&& 127) (smOdd &&& 127) := by
    rw [BitVec.toNat_and, hSm2, hMantMask, swarPair_and _ _ _ _ hSmELt16 (by decide)]
  have hMantELe : smEven &&& 127 ≤ 127 := Nat.and_le_right
  have hMantOLe : smOdd &&& 127 ≤ 127 := Nat.and_le_right
  let rawEven := ((smEven &&& 128) * 256) ||| (expEven * 128) ||| (smEven &&& 127)
  let rawOdd := ((smOdd &&& 128) * 256) ||| (expOdd * 128) ||| (smOdd &&& 127)
  have h65536Pow : (65536 : Nat) = 2 ^ 16 := by decide
  have hExpELt216 : expEven * 128 < 2 ^ 16 := by rw [← h65536Pow]; exact hExpELt128
  have hExpOLt216 : expOdd * 128 < 2 ^ 16 := by rw [← h65536Pow]; exact hExpOLt128
  have hMantELt216 : smEven &&& 127 < 2 ^ 16 := Nat.lt_of_le_of_lt hMantELe (by decide)
  have hMantOLt216 : smOdd &&& 127 < 2 ^ 16 := Nat.lt_of_le_of_lt hMantOLe (by decide)
  have hMantELt16 : smEven &&& 127 < 65536 := Nat.lt_of_le_of_lt hMantELe (by decide)
  have hMidELt : (((smEven &&& 128) * 256) ||| (expEven * 128)) < 65536 := by
    rw [h65536Pow]
    exact Nat.or_lt_two_pow (by rw [← h65536Pow]; exact hSgnLt1) hExpELt216
  have hMidOLt : (((smOdd &&& 128) * 256) ||| (expOdd * 128)) < 65536 := by
    rw [h65536Pow]
    exact Nat.or_lt_two_pow (by rw [← h65536Pow]; exact hSgnLt2) hExpOLt216
  have hRawELt : rawEven < 65536 := by
    dsimp [rawEven]
    rw [h65536Pow]
    exact Nat.or_lt_two_pow (by rw [← h65536Pow]; exact hMidELt) hMantELt216
  have hRawOLt : rawOdd < 65536 := by
    dsimp [rawOdd]
    rw [h65536Pow]
    exact Nat.or_lt_two_pow (by rw [← h65536Pow]; exact hMidOLt) hMantOLt216
  have hRaw2 : (((smBv &&& 0x00800080#32) <<< 8) |||
      ((((((eTop &&& 0xFF#32) * 0x00010001#32 ||| 0x01000100#32) -
        (((((hi8 >>> (2 * k)) &&& 1#32) <<< 2) ||| ((cw16 >>> (4 * k)) &&& 3#32)) |||
         (((((hi8 >>> (2 * k + 1)) &&& 1#32) <<< 2) ||| ((cw16 >>> (4 * k + 2)) &&& 3#32)) <<< 16))) &&&
        0x00FF00FF#32) <<< 7)) ||| (smBv &&& 0x007F007F#32)).toNat =
      swarPair rawEven rawOdd := by
    rw [BitVec.toNat_or, BitVec.toNat_or, hSgnShl, hExpShl, hMantAnd,
        swarPair_or _ _ _ _ hSgnLt1 hExpELt128,
        swarPair_or _ _ _ _ hMidELt hMantELt16]
  have hSmEBool := swarPair_lo_eq_zero_iff smBv smEven smOdd hSm2 hSmELt
  have hSmOBool := swarPair_hi_eq_zero_iff smBv smEven smOdd hSm2 hSmELt16
  have hDeEBool : (((((hi8 >>> (2 * k)) &&& 1#32) <<< 2) ||| ((cw16 >>> (4 * k)) &&& 3#32)) == 7#32) =
      (deEven == 7) := by
    rw [hDeEBv]; exact bv_ofNat_beq_nat_iff deEven 7 (Nat.lt_trans hDeELt (by decide)) (by decide)
  have hDeOBool : (((((hi8 >>> (2 * k + 1)) &&& 1#32) <<< 2) ||| ((cw16 >>> (4 * k + 2)) &&& 3#32)) == 7#32) =
      (deOdd == 7) := by
    rw [hDeOBv]; exact bv_ofNat_beq_nat_iff deOdd 7 (Nat.lt_trans hDeOLt (by decide)) (by decide)
  let condE := eTop == 0#32 || (smEven == 0 && deEven == 7)
  let condO := eTop == 0#32 || (smOdd == 0 && deOdd == 7)
  let mEven := if condE then 0 else 65535
  let mOdd := if condO then 0 else 65535
  have hZmaskNat :
      ((if eTop == 0#32 || ((smBv &&& 0xFF#32) == 0#32 &&
          ((((hi8 >>> (2 * k)) &&& 1#32) <<< 2) ||| ((cw16 >>> (4 * k)) &&& 3#32)) == 7#32)
        then 0#32 else 0x0000FFFF#32) |||
       (if eTop == 0#32 || ((smBv >>> 16) == 0#32 &&
          ((((hi8 >>> (2 * k + 1)) &&& 1#32) <<< 2) ||| ((cw16 >>> (4 * k + 2)) &&& 3#32)) == 7#32)
        then 0#32 else 0xFFFF0000#32)).toNat = swarPair mEven mOdd := by
    have hC1 : (0x0000FFFF#32 : BitVec 32).toNat = swarPair 65535 0 := by decide
    have hC2 : (0xFFFF0000#32 : BitVec 32).toNat = swarPair 0 65535 := by decide
    rw [BitVec.toNat_or, hSmEBool, hSmOBool, hDeEBool, hDeOBool]
    change (if condE then 0#32 else 0x0000FFFF#32).toNat |||
           (if condO then 0#32 else 0xFFFF0000#32).toNat = swarPair mEven mOdd
    dsimp [mEven, mOdd]
    cases condE <;> cases condO
    · simp only [Bool.false_eq_true, ↓reduceIte]
      rw [hC1, hC2, swarPair_or 65535 0 0 65535 (by decide) (by decide)]; rfl
    · simp [swarPair]
    · simp [swarPair]
    · simp [swarPair]
  have hMEq : rawEven &&& mEven = (if condE then 0 else rawEven) := by
    dsimp [mEven]; split
    · simp
    · rw [show (65535 : Nat) = 2 ^ 16 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod,
          Nat.mod_eq_of_lt hRawELt]
  have hOEq : rawOdd &&& mOdd = (if condO then 0 else rawOdd) := by
    dsimp [mOdd]; split
    · simp
    · rw [show (65535 : Nat) = 2 ^ 16 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod,
          Nat.mod_eq_of_lt hRawOLt]
  have hMEven16 : mEven < 65536 := by
    dsimp [mEven]; by_cases hC : condE <;> simp [hC]
  unfold unpackBf16Subfmt22PairU32
  dsimp only []
  rw [BitVec.toNat_and, hRaw2, hZmaskNat,
      swarPair_and rawEven rawOdd mEven mOdd hRawELt hMEven16,
      hMEq, hOEq]
  refine ⟨rfl, ?_, ?_⟩
  · split
    · decide
    · exact hRawELt
  · split
    · decide
    · exact hRawOLt

/-- **Primary Theorem 1 (`rdna4_swar_packed_bf16_pair_unpack_exact`):**
    Complete formal verification of `unpack_bf16_8oct_11bit_pair_u32_rdna4` (`subfmt 22`):
    1. **Zero Cross-Lane Borrow Bleed:** For ALL `eTopByte < 256` and ALL `deEven, deOdd < 8`,
       `((et2 ||| 0x01000100) - de2) &&& 0x00FF00FF` never borrows between `[15:0]` and `[31:16]`,
       even when one lane is a `+0.0` sentinel (`de = 7`) with `eTopByte < 7`; changing `deEven`
       leaves `[31:16]` invariant and changing `deOdd` leaves `[15:0]` invariant.
    2. **Bit-Exact `2x16`-Bit `BF16` Reconstruction:** For ALL `k < 4`, `eTop <= 254`, and valid
       `subfmt 22` encoded lane pairs (`+0.0` sentinel or `8`-octave normal `de3 <= 7`),
       `unpackBf16Subfmt22PairU32` reconstructs exact `rawEven` in `[15:0]` and `rawOdd` in `[31:16]`
       with zero interference from the other `6` packed lanes in `(w0, w1, cw16, hi8)`. -/
theorem rdna4_swar_packed_bf16_pair_unpack_exact :
    -- (1) Zero cross-lane borrow bleed across all `eTopByte < 256`, `deEven < 8`, `deOdd < 8`
    ((∀ eTopByte deEven deOdd : Nat, eTopByte < 256 → deEven < 8 → deOdd < 8 →
        let et2 := BitVec.ofNat 32 (eTopByte * 0x00010001)
        let de2 := BitVec.ofNat 32 deEven ||| (BitVec.ofNat 32 deOdd <<< 16)
        let diff := (et2 ||| 0x01000100#32) - de2
        let exp2 := diff &&& 0x00FF00FF#32
        diff.toNat = swarPair (eTopByte + 256 - deEven) (eTopByte + 256 - deOdd) ∧
        exp2.toNat = swarPair ((eTopByte + 256 - deEven) % 256) ((eTopByte + 256 - deOdd) % 256) ∧
        (deEven ≤ eTopByte → exp2.toNat % 65536 = eTopByte - deEven) ∧
        (deOdd ≤ eTopByte → exp2.toNat / 65536 = eTopByte - deOdd)) ∧
     (∀ (eTop w0 w1 cw16 cw16' hi8 hi8' : BitVec 32) (k : Nat), k < 4 →
        ((cw16.toNat / 2 ^ (4 * k + 2)) % 4 = (cw16'.toNat / 2 ^ (4 * k + 2)) % 4 →
         (hi8.toNat / 2 ^ (2 * k + 1)) % 2 = (hi8'.toNat / 2 ^ (2 * k + 1)) % 2 →
         (unpackBf16Subfmt22PairU32 eTop w0 w1 cw16 hi8 k).toNat / 65536 =
           (unpackBf16Subfmt22PairU32 eTop w0 w1 cw16' hi8' k).toNat / 65536) ∧
        ((cw16.toNat / 2 ^ (4 * k)) % 4 = (cw16'.toNat / 2 ^ (4 * k)) % 4 →
         (hi8.toNat / 2 ^ (2 * k)) % 2 = (hi8'.toNat / 2 ^ (2 * k)) % 2 →
         (unpackBf16Subfmt22PairU32 eTop w0 w1 cw16 hi8 k).toNat % 65536 =
           (unpackBf16Subfmt22PairU32 eTop w0 w1 cw16' hi8' k).toNat % 65536))) ∧
    -- (2) Full bit-exact `IEEE-754 BF16` reconstruction of both `[15:0]` and `[31:16]` lanes
    (∀ (eTop w0 w1 cw16 hi8 : BitVec 32) (k rawEven rawOdd : Nat),
      k < 4 →
      eTop.toNat ≤ 254 →
      ValidBf16Subfmt22Lane eTop.toNat rawEven
        (readPackedByteFromPair w0 w1 (2 * k))
        (((hi8.toNat / 2 ^ (2 * k)) % 2) * 4 + (cw16.toNat / 2 ^ (4 * k)) % 4) →
      ValidBf16Subfmt22Lane eTop.toNat rawOdd
        (readPackedByteFromPair w0 w1 (2 * k + 1))
        (((hi8.toNat / 2 ^ (2 * k + 1)) % 2) * 4 + (cw16.toNat / 2 ^ (4 * k + 2)) % 4) →
      let out := unpackBf16Subfmt22PairU32 eTop w0 w1 cw16 hi8 k
      out = BitVec.ofNat 32 (swarPair rawEven rawOdd) ∧
      out.toNat % 65536 = rawEven ∧
      out.toNat / 65536 = rawOdd) := by
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · intro eTopByte deEven deOdd he hdE hdO
    have hG := swar_guard_exp_sub_exact 8 8 eTopByte deEven deOdd
      (by omega) (by omega) (by omega) (by omega) he hdE hdO
    dsimp only [] at hG
    exact ⟨hG.1, hG.2.1, fun hLe => hG.2.2.1 hLe (by omega), fun hLe => hG.2.2.2 hLe (by omega)⟩
  · intro eTop w0 w1 cw16 cw16' hi8 hi8' k hk
    have hA := unpack_bf16_8oct_11bit_pair_form eTop w0 w1 cw16 hi8 k hk
    have hB := unpack_bf16_8oct_11bit_pair_form eTop w0 w1 cw16' hi8' k hk
    dsimp only [] at hA hB
    constructor
    · intro hCw hHi
      rw [hA.1, hB.1, (swarPair_mod_div _ _ hA.2.1).2, (swarPair_mod_div _ _ hB.2.1).2, hCw, hHi]
    · intro hCw hHi
      rw [hA.1, hB.1, (swarPair_mod_div _ _ hA.2.1).1, (swarPair_mod_div _ _ hB.2.1).1, hCw, hHi]
  · intro eTop w0 w1 cw16 hi8 k rawEven rawOdd hk heTopMax hValidE hValidO
    have hU := unpack_bf16_8oct_11bit_pair_form eTop w0 w1 cw16 hi8 k hk
    dsimp only [] at hU
    have heTopLt256 : eTop.toNat < 256 := by omega
    have hbEt0 : (eTop == 0#32) = (eTop.toNat == 0) := by
      by_cases hz : eTop.toNat = 0
      · have h0 : eTop = 0#32 := BitVec.eq_of_toNat_eq hz
        simp [h0]
      · have hne : eTop ≠ 0#32 := fun h => hz (congrArg BitVec.toNat h)
        simp [beq_false_of_ne hne, beq_false_of_ne hz]
    have hLaneRec : ∀ raw sm expDelta : Nat,
        ValidBf16Subfmt22Lane eTop.toNat raw sm expDelta →
        (if eTop == 0#32 || (sm == 0 && expDelta == 7) then 0
         else (((sm &&& 128) * 256) ||| (((eTop.toNat % 256 + 256 - expDelta) % 256) * 128) |||
               (sm &&& 127))) = raw := by
      intro raw sm expDelta hVal
      rcases hVal with ⟨_, hRawLt, hSmLt, hDeLt, hCases⟩
      rw [hbEt0, Nat.mod_eq_of_lt heTopLt256]
      rcases hCases with ⟨rfl, rfl, rfl⟩ | ⟨hePos, heLe, rfl, rfl, hNotRes⟩
      · have hCond : (eTop.toNat == 0 || (0 == 0 && 7 == 7)) = true := by simp
        rw [hCond]; rfl
      · have heTopNe0 : eTop.toNat ≠ 0 := by omega
        have hbEtFalse : (eTop.toNat == 0) = false := beq_false_of_ne heTopNe0
        let smVal := (extractSign 8 7 raw <<< 7) ||| extractMan 7 raw
        let deVal := eTop.toNat - extractExp 8 7 raw
        have hbNotRes : (smVal == 0 && deVal == 7) = false := by
          by_cases hs0 : smVal = 0 <;> by_cases hd7 : deVal = 7
          · exfalso; exact hNotRes ⟨hs0, hd7⟩
          · simp [hs0, beq_false_of_ne hd7]
          · simp [beq_false_of_ne hs0]
          · simp [beq_false_of_ne hs0]
        change (if (eTop.toNat == 0 || (smVal == 0 && deVal == 7)) = true then 0
                else ((smVal &&& 128) * 256) ||| (((eTop.toNat + 256 - deVal) % 256) * 128) |||
                     (smVal &&& 127)) = raw
        rw [hbEtFalse, hbNotRes]
        simp only [Bool.or_self, Bool.false_eq_true, ↓reduceIte]
        have h65536 : 2 ^ (1 + 8 + 7) = 65536 := by decide
        have hFields := (packFloatBits_extract_bijection 8 7).1 raw (by rw [h65536]; exact hRawLt)
        rcases hFields with ⟨hsLt, _, hmLt, hRawRec⟩
        let s := extractSign 8 7 raw
        let e := extractExp 8 7 raw
        let m := extractMan 7 raw
        have hSmValEq : smVal = bf16SignMant8PackSm s m := rfl
        have hSmAnd128 : (smVal &&& 128) * 256 = s * 32768 := by
          have h := bf16SignMant8PackSm_and_128_shl8 s m hsLt hmLt
          rw [Nat.shiftLeft_eq, show (2 ^ 8 : Nat) = 256 by decide] at h
          rw [hSmValEq]
          exact h
        have hSmAnd127 : (smVal &&& 127) = m := by
          change (((s <<< 7) ||| m) &&& 127) = m
          rw [shiftLeft_or_eq_mul_add s m 7 hmLt, show (127 : Nat) = 2 ^ 7 - 1 by rfl,
              Nat.and_two_pow_sub_one_eq_mod, Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hmLt]
        have hExpRec : (eTop.toNat + 256 - deVal) % 256 = e := by
          have hSplit : eTop.toNat + 256 - deVal = e + 1 * 256 := by dsimp [deVal, e]; omega
          rw [hSplit, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (by omega)]
        rw [hSmAnd128, hSmAnd127, hExpRec]
        have hPack := packFloatBits_eq_shift_or 8 7 s e m (by omega) hmLt
        rw [← hPack.1, hRawRec] at hPack
        have hOr1 : s * 32768 ||| e * 128 = (s * 2 ^ 8 + e) * 2 ^ 7 := by
          have h1 : s * 32768 = s <<< 15 := by rw [Nat.shiftLeft_eq]
          have h2 : e * 128 = e <<< 7 := by rw [Nat.shiftLeft_eq]
          rw [h1, h2]
          have h3 := shiftLeft_or_eq_mul_add s e 8 (by omega)
          have h4 := shiftLeft_or_eq_mul_add (s * 2 ^ 8 + e) 0 7 (by omega)
          have hLhs : (s <<< 15) ||| (e <<< 7) = ((s <<< 8) ||| e) <<< 7 := by
            apply Nat.eq_of_testBit_eq
            intro i
            by_cases hi7 : i < 7
            · simp [Nat.testBit_or, Nat.testBit_shiftLeft, show ¬ (i ≥ 15) by omega,
                    show ¬ (i ≥ 7) by omega]
            · have hi15 : (i - 7 ≥ 8) ↔ (i ≥ 15) := by omega
              simp [Nat.testBit_or, Nat.testBit_shiftLeft, show i ≥ 7 by omega, hi15,
                    show (i - 7) - 8 = i - 15 by omega]
          rw [hLhs, h3]
          simpa [Nat.add_zero] using h4
        rw [hOr1]
        have hOr2 : (s * 2 ^ 8 + e) * 2 ^ 7 ||| m = (s * 2 ^ 8 + e) * 2 ^ 7 + m := by
          conv => lhs; arg 1; rw [← Nat.shiftLeft_eq]
          exact shiftLeft_or_eq_mul_add (s * 2 ^ 8 + e) m 7 hmLt
        rw [hOr2]
        exact hPack.2.symm
    have hE := hLaneRec rawEven _ _ hValidE
    have hO := hLaneRec rawOdd _ _ hValidO
    rw [hE, hO] at hU
    have hEqBv : unpackBf16Subfmt22PairU32 eTop w0 w1 cw16 hi8 k =
        BitVec.ofNat 32 (swarPair rawEven rawOdd) := by
      apply BitVec.eq_of_toNat_eq
      rw [hU.1, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (swarPair_lt rawEven rawOdd hValidE.2.1 hValidO.2.1)]
    have hMD := swarPair_mod_div rawEven rawOdd hValidE.2.1
    exact ⟨hEqBv, by rw [hU.1, hMD.1], by rw [hU.1, hMD.2]⟩

/-! ## 3. `VOP3P` Packed `FP16` (`subfmt 23`) Pair Unpacker -/

/-- Exact Lean `BitVec 32` formalization of `unpack_fp16_8oct_14bit_pair_u32_rdna4`
    (`gpu_amd/rdna4/common/vop3p_float_unpack.hpp:207-234`).
    What it computes: unpacks even/odd `FP16` lanes `2 * k` and `2 * k + 1` in one 32-bit word
    via `vPermB32`, guard-bit subtraction `((et2 ||| 0x00400040) - de2) &&& 0x001F001F`, `10`-bit
    mantissa reassembly `((sm2 &&& 0x007F007F) <<< 3) ||| mlo2`, and `zmask`.
    Why exact: guard bit `0x0040` absorbs `de <= 7` with zero cross-lane borrow bleed, and
    `mant2` occupies bits `[9:0]` / `[25:16]` disjoint from `exp2 << 10` and `sgn2`. -/
def unpackFp16Subfmt23PairU32 (eTop w0 w1 nw cw16 : BitVec 32) (k : Nat) : BitVec 32 :=
  let et2 := (eTop &&& 0x3F#32) * 0x00010001#32
  let wSrc := if k < 2 then w0 else w1
  let sel := if k % 2 == 0 then 0x04010400#32 else 0x04030402#32
  let sm2 := vPermB32 0#32 wSrc sel
  let nibEven := (nw >>> (8 * k)) &&& 0xF#32
  let nibOdd := (nw >>> (8 * k + 4)) &&& 0xF#32
  let crEven := (cw16 >>> (4 * k)) &&& 3#32
  let crOdd := (cw16 >>> (4 * k + 2)) &&& 3#32
  let deEven := (crEven <<< 1) ||| (nibEven >>> 3)
  let deOdd := (crOdd <<< 1) ||| (nibOdd >>> 3)
  let de2 := deEven ||| (deOdd <<< 16)
  let exp2 := ((et2 ||| 0x00400040#32) - de2) &&& 0x001F001F#32
  let sgn2 := (sm2 &&& 0x00800080#32) <<< 8
  let mlo2 := (nibEven &&& 7#32) ||| ((nibOdd &&& 7#32) <<< 16)
  let mant2 := ((sm2 &&& 0x007F007F#32) <<< 3) ||| mlo2
  let raw2 := sgn2 ||| (exp2 <<< 10) ||| mant2
  let smEven := sm2 &&& 0xFF#32
  let smOdd := sm2 >>> 16
  let zmask :=
    (if eTop == 0#32 || (smEven == 0#32 && (nibEven &&& 7#32) == 0#32 && deEven == 7#32)
     then 0#32 else 0x0000FFFF#32) |||
    (if eTop == 0#32 || (smOdd == 0#32 && (nibOdd &&& 7#32) == 0#32 && deOdd == 7#32)
     then 0#32 else 0xFFFF0000#32)
  raw2 &&& zmask

/-- Valid single-lane `subfmt 23` (`FP16` `8`-octave) encoded input predicate relative to row `eTop`:
    either the `+0.0` sentinel `(raw == 0, smByte == 0, nib4 == 8, cr2 == 3)`,
    or a normal `FP16` (`1 <= exp <= eTop <= 30`, `eTop - exp <= 7`, excluding `+0.0` sentinel). -/
def ValidFp16Subfmt23Lane (eTop raw smByte nib4 cr2 : Nat) : Prop :=
  let expDelta := (cr2 <<< 1) ||| (nib4 >>> 3)
  eTop ≤ 30 ∧
  raw < 65536 ∧
  smByte < 256 ∧
  nib4 < 16 ∧
  cr2 < 4 ∧
  ((raw = 0 ∧ smByte = 0 ∧ (nib4 &&& 7) = 0 ∧ expDelta = 7) ∨
   (1 ≤ extractExp 5 10 raw ∧
    extractExp 5 10 raw ≤ eTop ∧
    eTop - extractExp 5 10 raw = expDelta ∧
    smByte = ((extractSign 5 10 raw) <<< 7) ||| ((extractMan 10 raw) >>> 3) ∧
    nib4 = ((extractMan 10 raw) &&& 7) ||| ((expDelta &&& 1) <<< 3) ∧
    cr2 = expDelta >>> 1 ∧
    ¬ (smByte = 0 ∧ (nib4 &&& 7) = 0 ∧ expDelta = 7)))

private theorem unpack_fp16_8oct_14bit_pair_form (eTop w0 w1 nw cw16 : BitVec 32) (k : Nat)
    (hk : k < 4) :
    let smEven := readPackedByteFromPair w0 w1 (2 * k)
    let smOdd := readPackedByteFromPair w0 w1 (2 * k + 1)
    let nibEven := (nw.toNat / 2 ^ (8 * k)) % 16
    let nibOdd := (nw.toNat / 2 ^ (8 * k + 4)) % 16
    let crEven := (cw16.toNat / 2 ^ (4 * k)) % 4
    let crOdd := (cw16.toNat / 2 ^ (4 * k + 2)) % 4
    let deEven := crEven * 2 + nibEven / 8
    let deOdd := crOdd * 2 + nibOdd / 8
    let et := eTop.toNat % 64
    let expEven := (et + 64 - deEven) % 32
    let expOdd := (et + 64 - deOdd) % 32
    let mantEven := ((smEven &&& 127) * 8) ||| (nibEven &&& 7)
    let mantOdd := ((smOdd &&& 127) * 8) ||| (nibOdd &&& 7)
    let laneEven :=
      if eTop == 0#32 || (smEven == 0 && (nibEven &&& 7) == 0 && deEven == 7) then 0
      else (((smEven &&& 128) * 256) ||| (expEven * 1024) ||| mantEven)
    let laneOdd :=
      if eTop == 0#32 || (smOdd == 0 && (nibOdd &&& 7) == 0 && deOdd == 7) then 0
      else (((smOdd &&& 128) * 256) ||| (expOdd * 1024) ||| mantOdd)
    (unpackFp16Subfmt23PairU32 eTop w0 w1 nw cw16 k).toNat = swarPair laneEven laneOdd ∧
    laneEven < 65536 ∧ laneOdd < 65536 := by
  dsimp only []
  let smEven := readPackedByteFromPair w0 w1 (2 * k)
  let smOdd := readPackedByteFromPair w0 w1 (2 * k + 1)
  have hSmELt : smEven < 256 := readPackedByteFromPair_lt w0 w1 (2 * k)
  have hSmOLt : smOdd < 256 := readPackedByteFromPair_lt w0 w1 (2 * k + 1)
  have hSm2 : (vPermB32 0#32 (if k < 2 then w0 else w1)
      (if k % 2 == 0 then 0x04010400#32 else 0x04030402#32)).toNat = swarPair smEven smOdd :=
    vPermB32_unpack_byte_pair w0 w1 k hk
  have hEtLt : eTop.toNat % 64 < 64 := Nat.mod_lt _ (by omega)
  have hEt : (eTop &&& 0x3F#32).toNat = eTop.toNat % 64 := by
    have h1 : (0x3F#32 : BitVec 32).toNat = 2 ^ 6 - 1 := by decide
    rw [BitVec.toNat_and, h1, Nat.and_two_pow_sub_one_eq_mod]
  have hEtMulLt : (eTop.toNat % 64) * 0x00010001 < 2 ^ 32 := by omega
  have hEtMul : ((eTop &&& 0x3F#32) * 0x00010001#32).toNat =
      (eTop.toNat % 64) * 0x00010001 := by
    rw [BitVec.toNat_mul, hEt, show (0x00010001#32 : BitVec 32).toNat = 0x00010001 by decide,
        Nat.mod_eq_of_lt hEtMulLt]
  have hEt2Bv : ((eTop &&& 0x3F#32) * 0x00010001#32) =
      BitVec.ofNat 32 ((eTop.toNat % 64) * 0x00010001) := by
    apply BitVec.eq_of_toNat_eq
    rw [hEtMul, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hEtMulLt]
  have hNibEBv : ((nw >>> (8 * k)) &&& 0xF#32).toNat = (nw.toNat / 2 ^ (8 * k)) % 16 := by
    simpa using bv32_shr_and_pow_eq nw (8 * k) 4 (by omega)
  have hNibOBv : ((nw >>> (8 * k + 4)) &&& 0xF#32).toNat = (nw.toNat / 2 ^ (8 * k + 4)) % 16 := by
    simpa using bv32_shr_and_pow_eq nw (8 * k + 4) 4 (by omega)
  have hCrEBv : ((cw16 >>> (4 * k)) &&& 3#32).toNat = (cw16.toNat / 2 ^ (4 * k)) % 4 := by
    simpa using bv32_shr_and_pow_eq cw16 (4 * k) 2 (by omega)
  have hCrOBv : ((cw16 >>> (4 * k + 2)) &&& 3#32).toNat = (cw16.toNat / 2 ^ (4 * k + 2)) % 4 := by
    simpa using bv32_shr_and_pow_eq cw16 (4 * k + 2) 2 (by omega)
  let nibEven := (nw.toNat / 2 ^ (8 * k)) % 16
  let nibOdd := (nw.toNat / 2 ^ (8 * k + 4)) % 16
  let crEven := (cw16.toNat / 2 ^ (4 * k)) % 4
  let crOdd := (cw16.toNat / 2 ^ (4 * k + 2)) % 4
  let deEven := crEven * 2 + nibEven / 8
  let deOdd := crOdd * 2 + nibOdd / 8
  have hNibELt : nibEven < 16 := Nat.mod_lt _ (by omega)
  have hNibOLt : nibOdd < 16 := Nat.mod_lt _ (by omega)
  have hCrELt : crEven < 4 := Nat.mod_lt _ (by omega)
  have hCrOLt : crOdd < 4 := Nat.mod_lt _ (by omega)
  have hDeELt : deEven < 8 := by dsimp [deEven]; omega
  have hDeOLt : deOdd < 8 := by dsimp [deOdd]; omega
  have hDeEEq : ((((cw16 >>> (4 * k)) &&& 3#32) <<< 1) ||| (((nw >>> (8 * k)) &&& 0xF#32) >>> 3)).toNat =
      deEven := by
    rw [BitVec.toNat_or, BitVec.toNat_shiftLeft, BitVec.toNat_ushiftRight,
        hCrEBv, hNibEBv, Nat.shiftRight_eq_div_pow, Nat.shiftLeft_eq,
        show (2 ^ 1 : Nat) = 2 by rfl, show (2 ^ 3 : Nat) = 8 by rfl,
        Nat.mod_eq_of_lt (by omega : crEven * 2 < 2 ^ 32)]
    have hSh := shiftLeft_or_eq_mul_add crEven (nibEven / 8) 1 (by omega)
    rw [Nat.shiftLeft_eq] at hSh
    exact hSh
  have hDeOEq : ((((cw16 >>> (4 * k + 2)) &&& 3#32) <<< 1) ||| (((nw >>> (8 * k + 4)) &&& 0xF#32) >>> 3)).toNat =
      deOdd := by
    rw [BitVec.toNat_or, BitVec.toNat_shiftLeft, BitVec.toNat_ushiftRight,
        hCrOBv, hNibOBv, Nat.shiftRight_eq_div_pow, Nat.shiftLeft_eq,
        show (2 ^ 1 : Nat) = 2 by rfl, show (2 ^ 3 : Nat) = 8 by rfl,
        Nat.mod_eq_of_lt (by omega : crOdd * 2 < 2 ^ 32)]
    have hSh := shiftLeft_or_eq_mul_add crOdd (nibOdd / 8) 1 (by omega)
    rw [Nat.shiftLeft_eq] at hSh
    exact hSh
  have hDeEBv : ((((cw16 >>> (4 * k)) &&& 3#32) <<< 1) ||| (((nw >>> (8 * k)) &&& 0xF#32) >>> 3)) =
      BitVec.ofNat 32 deEven := by
    apply BitVec.eq_of_toNat_eq
    rw [hDeEEq, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : deEven < 2 ^ 32)]
  have hDeOBv : ((((cw16 >>> (4 * k + 2)) &&& 3#32) <<< 1) ||| (((nw >>> (8 * k + 4)) &&& 0xF#32) >>> 3)) =
      BitVec.ofNat 32 deOdd := by
    apply BitVec.eq_of_toNat_eq
    rw [hDeOEq, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : deOdd < 2 ^ 32)]
  have hSwarExp := swar_guard_exp_sub_exact 6 5 (eTop.toNat % 64) deEven deOdd
    (by omega) (by omega) (by omega) (by omega) hEtLt hDeELt hDeOLt
  let expEven := (eTop.toNat % 64 + 64 - deEven) % 32
  let expOdd := (eTop.toNat % 64 + 64 - deOdd) % 32
  let nibEBv := (nw >>> (8 * k)) &&& 0xF#32
  let nibOBv := (nw >>> (8 * k + 4)) &&& 0xF#32
  let deEBv := (((cw16 >>> (4 * k)) &&& 3#32) <<< 1) ||| (nibEBv >>> 3)
  let deOBv := (((cw16 >>> (4 * k + 2)) &&& 3#32) <<< 1) ||| (nibOBv >>> 3)
  have hExp2Nat : ((((eTop &&& 0x3F#32) * 0x00010001#32 ||| 0x00400040#32) -
      (deEBv ||| (deOBv <<< 16))) &&& 0x001F001F#32).toNat = swarPair expEven expOdd := by
    have hG : (2 ^ 6 : Nat) * 0x00010001 = 0x00400040 := by decide
    have hM : (2 ^ 5 - 1 : Nat) * 0x00010001 = 0x001F001F := by decide
    rw [hEt2Bv]
    change ((((BitVec.ofNat 32 (eTop.toNat % 64 * 0x00010001)) ||| 0x00400040#32) -
        (deEBv ||| (deOBv <<< 16))) &&& 0x001F001F#32).toNat = _
    have hDeE' : deEBv = BitVec.ofNat 32 deEven := hDeEBv
    have hDeO' : deOBv = BitVec.ofNat 32 deOdd := hDeOBv
    rw [hDeE', hDeO']
    simpa [hG, hM] using hSwarExp.2.1
  let smBv := vPermB32 0#32 (if k < 2 then w0 else w1)
    (if k % 2 == 0 then 0x04010400#32 else 0x04030402#32)
  have hSgnMask : (0x00800080#32).toNat = swarPair 128 128 := by decide
  have hMantMask : (0x007F007F#32).toNat = swarPair 127 127 := by decide
  have hSmELt16 : smEven < 65536 := Nat.lt_trans hSmELt (by decide)
  have hSgnAnd : (smBv &&& 0x00800080#32).toNat = swarPair (smEven &&& 128) (smOdd &&& 128) := by
    rw [BitVec.toNat_and, hSm2, hSgnMask, swarPair_and _ _ _ _ hSmELt16 (by decide)]
  have hSgnAndELe : smEven &&& 128 ≤ 128 := Nat.and_le_right
  have hSgnAndOLe : smOdd &&& 128 ≤ 128 := Nat.and_le_right
  have hSgnLt1 : (smEven &&& 128) * 256 < 65536 :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul_right 256 Nat.and_le_right) (by decide)
  have hSgnLt2 : (smOdd &&& 128) * 256 < 65536 :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul_right 256 Nat.and_le_right) (by decide)
  have hSgnShl : ((smBv &&& 0x00800080#32) <<< 8).toNat =
      swarPair ((smEven &&& 128) * 256) ((smOdd &&& 128) * 256) := by
    rw [BitVec.toNat_shiftLeft, hSgnAnd, swarPair_shl, Nat.shiftLeft_eq, Nat.shiftLeft_eq,
        show (2 ^ 8 : Nat) = 256 by decide]
    exact Nat.mod_eq_of_lt (swarPair_lt_two_pow_32 _ _ hSgnLt1 hSgnLt2)
  have hExpELt : expEven < 32 := Nat.mod_lt _ (by decide)
  have hExpOLt : expOdd < 32 := Nat.mod_lt _ (by decide)
  have hExpELt1024 : expEven * 1024 < 65536 :=
    Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hExpELt (by decide : 0 < 1024)) (by decide)
  have hExpOLt1024 : expOdd * 1024 < 65536 :=
    Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hExpOLt (by decide : 0 < 1024)) (by decide)
  have hExpShl : ((((((eTop &&& 0x3F#32) * 0x00010001#32 ||| 0x00400040#32) -
      (deEBv ||| (deOBv <<< 16))) &&& 0x001F001F#32)) <<< 10).toNat =
      swarPair (expEven * 1024) (expOdd * 1024) := by
    rw [BitVec.toNat_shiftLeft, hExp2Nat, swarPair_shl, Nat.shiftLeft_eq, Nat.shiftLeft_eq,
        show (2 ^ 10 : Nat) = 1024 by decide]
    exact Nat.mod_eq_of_lt (swarPair_lt_two_pow_32 _ _ hExpELt1024 hExpOLt1024)
  have hMantELe : smEven &&& 127 ≤ 127 := Nat.and_le_right
  have hMantOLe : smOdd &&& 127 ≤ 127 := Nat.and_le_right
  have hME8Lt : (smEven &&& 127) * 8 < 65536 :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul_right 8 Nat.and_le_right) (by decide)
  have hMO8Lt : (smOdd &&& 127) * 8 < 65536 :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul_right 8 Nat.and_le_right) (by decide)
  have hMantAndShl : ((smBv &&& 0x007F007F#32) <<< 3).toNat =
      swarPair ((smEven &&& 127) * 8) ((smOdd &&& 127) * 8) := by
    rw [BitVec.toNat_shiftLeft, BitVec.toNat_and, hSm2, hMantMask,
        swarPair_and _ _ _ _ hSmELt16 (by decide), swarPair_shl, Nat.shiftLeft_eq,
        Nat.shiftLeft_eq, show (2 ^ 3 : Nat) = 8 by decide]
    exact Nat.mod_eq_of_lt (swarPair_lt_two_pow_32 _ _ hME8Lt hMO8Lt)
  have hNibAndELe : nibEven &&& 7 ≤ 7 := Nat.and_le_right
  have hNibAndOLe : nibOdd &&& 7 ≤ 7 := Nat.and_le_right
  have hNibAndELt16 : nibEven &&& 7 < 65536 := Nat.lt_of_le_of_lt hNibAndELe (by decide)
  have hMlo2 : ((nibEBv &&& 7#32) ||| ((nibOBv &&& 7#32) <<< 16)).toNat =
      swarPair (nibEven &&& 7) (nibOdd &&& 7) := by
    have hE : (nibEBv &&& 7#32).toNat = nibEven &&& 7 := by
      rw [BitVec.toNat_and, hNibEBv, show (7#32 : BitVec 32).toNat = 7 by decide]
    have hO : (nibOBv &&& 7#32).toNat = nibOdd &&& 7 := by
      rw [BitVec.toNat_and, hNibOBv, show (7#32 : BitVec 32).toNat = 7 by decide]
    have h16 : (2 ^ 16 : Nat) = 65536 := by decide
    have hOLt32 : (nibOdd &&& 7) * 65536 < 2 ^ 32 :=
      Nat.lt_of_le_of_lt (Nat.mul_le_mul_right 65536 Nat.and_le_right) (by decide)
    have hELt16 : nibEven &&& 7 < 2 ^ 16 := Nat.lt_of_le_of_lt hNibAndELe (by decide)
    rw [BitVec.toNat_or, BitVec.toNat_shiftLeft, hE, hO, Nat.shiftLeft_eq, h16,
        Nat.mod_eq_of_lt hOLt32]
    have hComm : (nibEven &&& 7) ||| ((nibOdd &&& 7) * 65536) =
        (((nibOdd &&& 7) <<< 16) ||| (nibEven &&& 7)) := by
      rw [Nat.shiftLeft_eq, h16]
      apply Nat.eq_of_testBit_eq; intro i; simp [Nat.testBit_or, Bool.or_comm]
    rw [hComm, shiftLeft_or_eq_mul_add _ _ 16 hELt16, h16]
    unfold swarPair
    exact Nat.add_comm _ _
  let mantEven := ((smEven &&& 127) * 8) ||| (nibEven &&& 7)
  let mantOdd := ((smOdd &&& 127) * 8) ||| (nibOdd &&& 7)
  have h1024Pow : (1024 : Nat) = 2 ^ 10 := by decide
  have h65536Pow : (65536 : Nat) = 2 ^ 16 := by decide
  have hME8Lt10 : (smEven &&& 127) * 8 < 2 ^ 10 :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul_right 8 Nat.and_le_right) (by decide)
  have hMO8Lt10 : (smOdd &&& 127) * 8 < 2 ^ 10 :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul_right 8 Nat.and_le_right) (by decide)
  have hNE7Lt10 : nibEven &&& 7 < 2 ^ 10 := Nat.lt_of_le_of_lt hNibAndELe (by decide)
  have hNO7Lt10 : nibOdd &&& 7 < 2 ^ 10 := Nat.lt_of_le_of_lt hNibAndOLe (by decide)
  have hMantELt : mantEven < 1024 := by
    dsimp [mantEven]; rw [h1024Pow]; exact Nat.or_lt_two_pow hME8Lt10 hNE7Lt10
  have hMantOLt : mantOdd < 1024 := by
    dsimp [mantOdd]; rw [h1024Pow]; exact Nat.or_lt_two_pow hMO8Lt10 hNO7Lt10
  have hMant2 : (((smBv &&& 0x007F007F#32) <<< 3) |||
      ((nibEBv &&& 7#32) ||| ((nibOBv &&& 7#32) <<< 16))).toNat =
      swarPair mantEven mantOdd := by
    rw [BitVec.toNat_or, hMantAndShl, hMlo2]
    exact swarPair_or _ _ _ _ hME8Lt hNibAndELt16
  let rawEven := ((smEven &&& 128) * 256) ||| (expEven * 1024) ||| mantEven
  let rawOdd := ((smOdd &&& 128) * 256) ||| (expOdd * 1024) ||| mantOdd
  have hExpELt216 : expEven * 1024 < 2 ^ 16 := by rw [← h65536Pow]; exact hExpELt1024
  have hExpOLt216 : expOdd * 1024 < 2 ^ 16 := by rw [← h65536Pow]; exact hExpOLt1024
  have hMantELt16 : mantEven < 65536 := Nat.lt_trans hMantELt (by decide)
  have hMantELt216 : mantEven < 2 ^ 16 := Nat.lt_trans hMantELt (by decide)
  have hMantOLt216 : mantOdd < 2 ^ 16 := Nat.lt_trans hMantOLt (by decide)
  have hMidELt : (((smEven &&& 128) * 256) ||| (expEven * 1024)) < 65536 := by
    rw [h65536Pow]
    exact Nat.or_lt_two_pow (by rw [← h65536Pow]; exact hSgnLt1) hExpELt216
  have hMidOLt : (((smOdd &&& 128) * 256) ||| (expOdd * 1024)) < 65536 := by
    rw [h65536Pow]
    exact Nat.or_lt_two_pow (by rw [← h65536Pow]; exact hSgnLt2) hExpOLt216
  have hRawELt : rawEven < 65536 := by
    dsimp [rawEven]; rw [h65536Pow]
    exact Nat.or_lt_two_pow (by rw [← h65536Pow]; exact hMidELt) hMantELt216
  have hRawOLt : rawOdd < 65536 := by
    dsimp [rawOdd]; rw [h65536Pow]
    exact Nat.or_lt_two_pow (by rw [← h65536Pow]; exact hMidOLt) hMantOLt216
  have hRaw2 : (((smBv &&& 0x00800080#32) <<< 8) |||
      ((((((eTop &&& 0x3F#32) * 0x00010001#32 ||| 0x00400040#32) -
        (deEBv ||| (deOBv <<< 16))) &&& 0x001F001F#32)) <<< 10) |||
      (((smBv &&& 0x007F007F#32) <<< 3) |||
        ((nibEBv &&& 7#32) ||| ((nibOBv &&& 7#32) <<< 16)))).toNat =
      swarPair rawEven rawOdd := by
    rw [BitVec.toNat_or, BitVec.toNat_or, hSgnShl, hExpShl, hMant2,
        swarPair_or _ _ _ _ hSgnLt1 hExpELt1024,
        swarPair_or _ _ _ _ hMidELt hMantELt16]
  have hSmEBool := swarPair_lo_eq_zero_iff smBv smEven smOdd hSm2 hSmELt
  have hSmOBool := swarPair_hi_eq_zero_iff smBv smEven smOdd hSm2 hSmELt16
  have hNibEBool : ((nibEBv &&& 7#32) == 0#32) = ((nibEven &&& 7) == 0) := by
    have hEq : (nibEBv &&& 7#32).toNat = nibEven &&& 7 := by
      rw [BitVec.toNat_and, hNibEBv, show (7#32 : BitVec 32).toNat = 7 by decide]
    apply Bool.eq_iff_iff.mpr
    constructor
    · intro h; exact beq_iff_eq.mpr (by rw [← hEq]; exact congrArg BitVec.toNat (beq_iff_eq.mp h))
    · intro h; exact beq_iff_eq.mpr (BitVec.eq_of_toNat_eq (by rw [hEq]; exact beq_iff_eq.mp h))
  have hNibOBool : ((nibOBv &&& 7#32) == 0#32) = ((nibOdd &&& 7) == 0) := by
    have hEq : (nibOBv &&& 7#32).toNat = nibOdd &&& 7 := by
      rw [BitVec.toNat_and, hNibOBv, show (7#32 : BitVec 32).toNat = 7 by decide]
    apply Bool.eq_iff_iff.mpr
    constructor
    · intro h; exact beq_iff_eq.mpr (by rw [← hEq]; exact congrArg BitVec.toNat (beq_iff_eq.mp h))
    · intro h; exact beq_iff_eq.mpr (BitVec.eq_of_toNat_eq (by rw [hEq]; exact beq_iff_eq.mp h))
  have hDeEBool : (deEBv == 7#32) = (deEven == 7) := by
    rw [show deEBv = BitVec.ofNat 32 deEven from hDeEBv]
    exact bv_ofNat_beq_nat_iff deEven 7 (Nat.lt_trans hDeELt (by decide)) (by decide)
  have hDeOBool : (deOBv == 7#32) = (deOdd == 7) := by
    rw [show deOBv = BitVec.ofNat 32 deOdd from hDeOBv]
    exact bv_ofNat_beq_nat_iff deOdd 7 (Nat.lt_trans hDeOLt (by decide)) (by decide)
  let condE := eTop == 0#32 || (smEven == 0 && (nibEven &&& 7) == 0 && deEven == 7)
  let condO := eTop == 0#32 || (smOdd == 0 && (nibOdd &&& 7) == 0 && deOdd == 7)
  let mEven := if condE then 0 else 65535
  let mOdd := if condO then 0 else 65535
  have hZmaskNat :
      ((if eTop == 0#32 || ((smBv &&& 0xFF#32) == 0#32 && (nibEBv &&& 7#32) == 0#32 && deEBv == 7#32)
        then 0#32 else 0x0000FFFF#32) |||
       (if eTop == 0#32 || ((smBv >>> 16) == 0#32 && (nibOBv &&& 7#32) == 0#32 && deOBv == 7#32)
        then 0#32 else 0xFFFF0000#32)).toNat = swarPair mEven mOdd := by
    have hC1 : (0x0000FFFF#32 : BitVec 32).toNat = swarPair 65535 0 := by decide
    have hC2 : (0xFFFF0000#32 : BitVec 32).toNat = swarPair 0 65535 := by decide
    rw [BitVec.toNat_or, hSmEBool, hSmOBool, hNibEBool, hNibOBool, hDeEBool, hDeOBool]
    change (if condE then 0#32 else 0x0000FFFF#32).toNat |||
           (if condO then 0#32 else 0xFFFF0000#32).toNat = swarPair mEven mOdd
    dsimp [mEven, mOdd]
    cases condE <;> cases condO
    · simp only [Bool.false_eq_true, ↓reduceIte]
      rw [hC1, hC2, swarPair_or 65535 0 0 65535 (by decide) (by decide)]; rfl
    · simp [swarPair]
    · simp [swarPair]
    · simp [swarPair]
  have hMEq : rawEven &&& mEven = (if condE then 0 else rawEven) := by
    dsimp [mEven]; split
    · simp
    · rw [show (65535 : Nat) = 2 ^ 16 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod,
          Nat.mod_eq_of_lt hRawELt]
  have hOEq : rawOdd &&& mOdd = (if condO then 0 else rawOdd) := by
    dsimp [mOdd]; split
    · simp
    · rw [show (65535 : Nat) = 2 ^ 16 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod,
          Nat.mod_eq_of_lt hRawOLt]
  have hMEven16 : mEven < 65536 := by
    dsimp [mEven]; by_cases hC : condE <;> simp [hC]
  unfold unpackFp16Subfmt23PairU32
  dsimp only []
  rw [BitVec.toNat_and, hRaw2, hZmaskNat,
      swarPair_and rawEven rawOdd mEven mOdd hRawELt hMEven16,
      hMEq, hOEq]
  refine ⟨rfl, ?_, ?_⟩
  · split
    · decide
    · exact hRawELt
  · split
    · decide
    · exact hRawOLt

/-- **Primary Theorem 2 (`rdna4_swar_packed_fp16_pair_unpack_exact`):**
    Complete formal verification of `unpack_fp16_8oct_14bit_pair_u32_rdna4` (`subfmt 23`):
    1. **Zero Cross-Lane Borrow Bleed:** For ALL `eTop6 < 64` and ALL `deEven, deOdd < 8`,
       `((et2 ||| 0x00400040) - de2) &&& 0x001F001F` never borrows between `[15:0]` and `[31:16]`,
       and changing lane `2 * k` (`nibEven, crEven`) leaves `[31:16]` invariant while changing
       lane `2 * k + 1` (`nibOdd, crOdd`) leaves `[15:0]` invariant.
    2. **Bit-Exact `10`-Bit Mantissa & `2x16`-Bit `FP16` Reconstruction:** For ALL `k < 4`, `eTop <= 30`,
       and valid `subfmt 23` encoded lane pairs (`+0.0` sentinel or `8`-octave normal `de3 <= 7`),
       `unpackFp16Subfmt23PairU32` reassembles the exact `10`-bit mantissa `((mant >>> 3) <<< 3) ||| (mant &&& 7) = mant`
       without bit bleed and reconstructs exact `rawEven` in `[15:0]` and `rawOdd` in `[31:16]`. -/
theorem rdna4_swar_packed_fp16_pair_unpack_exact :
    -- (1) Zero cross-lane borrow bleed across all `eTop6 < 64`, `deEven < 8`, `deOdd < 8`
    ((∀ eTop6 deEven deOdd : Nat, eTop6 < 64 → deEven < 8 → deOdd < 8 →
        let et2 := BitVec.ofNat 32 (eTop6 * 0x00010001)
        let de2 := BitVec.ofNat 32 deEven ||| (BitVec.ofNat 32 deOdd <<< 16)
        let diff := (et2 ||| 0x00400040#32) - de2
        let exp2 := diff &&& 0x001F001F#32
        diff.toNat = swarPair (eTop6 + 64 - deEven) (eTop6 + 64 - deOdd) ∧
        exp2.toNat = swarPair ((eTop6 + 64 - deEven) % 32) ((eTop6 + 64 - deOdd) % 32) ∧
        (deEven ≤ eTop6 → eTop6 - deEven < 32 → exp2.toNat % 65536 = eTop6 - deEven) ∧
        (deOdd ≤ eTop6 → eTop6 - deOdd < 32 → exp2.toNat / 65536 = eTop6 - deOdd)) ∧
     (∀ (eTop w0 w1 nw nw' cw16 cw16' : BitVec 32) (k : Nat), k < 4 →
        ((nw.toNat / 2 ^ (8 * k + 4)) % 16 = (nw'.toNat / 2 ^ (8 * k + 4)) % 16 →
         (cw16.toNat / 2 ^ (4 * k + 2)) % 4 = (cw16'.toNat / 2 ^ (4 * k + 2)) % 4 →
         (unpackFp16Subfmt23PairU32 eTop w0 w1 nw cw16 k).toNat / 65536 =
           (unpackFp16Subfmt23PairU32 eTop w0 w1 nw' cw16' k).toNat / 65536) ∧
        ((nw.toNat / 2 ^ (8 * k)) % 16 = (nw'.toNat / 2 ^ (8 * k)) % 16 →
         (cw16.toNat / 2 ^ (4 * k)) % 4 = (cw16'.toNat / 2 ^ (4 * k)) % 4 →
         (unpackFp16Subfmt23PairU32 eTop w0 w1 nw cw16 k).toNat % 65536 =
           (unpackFp16Subfmt23PairU32 eTop w0 w1 nw' cw16' k).toNat % 65536))) ∧
    -- (2) Full `10`-bit mantissa reassembly & bit-exact `IEEE-754 FP16` reconstruction
    ((∀ mant : Nat, mant < 1024 → (((mant >>> 3) &&& 0x7F) <<< 3) ||| (mant &&& 7) = mant) ∧
     (∀ (eTop w0 w1 nw cw16 : BitVec 32) (k rawEven rawOdd : Nat),
       k < 4 →
       eTop.toNat ≤ 30 →
       ValidFp16Subfmt23Lane eTop.toNat rawEven
         (readPackedByteFromPair w0 w1 (2 * k))
         ((nw.toNat / 2 ^ (8 * k)) % 16)
         ((cw16.toNat / 2 ^ (4 * k)) % 4) →
       ValidFp16Subfmt23Lane eTop.toNat rawOdd
         (readPackedByteFromPair w0 w1 (2 * k + 1))
         ((nw.toNat / 2 ^ (8 * k + 4)) % 16)
         ((cw16.toNat / 2 ^ (4 * k + 2)) % 4) →
       let out := unpackFp16Subfmt23PairU32 eTop w0 w1 nw cw16 k
       out = BitVec.ofNat 32 (swarPair rawEven rawOdd) ∧
       out.toNat % 65536 = rawEven ∧
       out.toNat / 65536 = rawOdd)) := by
  have hMantReassm : ∀ mant : Nat, mant < 1024 →
      (((mant >>> 3) &&& 0x7F) <<< 3) ||| (mant &&& 7) = mant := by
    intro mant hM
    rw [Nat.shiftRight_eq_div_pow, show (0x7F : Nat) = 2 ^ 7 - 1 by rfl,
        Nat.and_two_pow_sub_one_eq_mod, show (7 : Nat) = 2 ^ 3 - 1 by rfl,
        Nat.and_two_pow_sub_one_eq_mod]
    have hDivMod : (mant / 2 ^ 3) % 2 ^ 7 = mant / 8 := by
      rw [show (2 ^ 3 : Nat) = 8 by rfl, show (2 ^ 7 : Nat) = 128 by rfl,
          Nat.mod_eq_of_lt (by omega)]
    rw [hDivMod, shiftLeft_or_eq_mul_add (mant / 8) (mant % 8) 3 (Nat.mod_lt _ (by omega))]
    omega
  refine ⟨⟨?_, ?_⟩, hMantReassm, ?_⟩
  · intro eTop6 deEven deOdd he hdE hdO
    have hG := swar_guard_exp_sub_exact 6 5 eTop6 deEven deOdd
      (by omega) (by omega) (by omega) (by omega) he hdE hdO
    dsimp only [] at hG
    exact ⟨hG.1, hG.2.1, hG.2.2.1, hG.2.2.2⟩
  · intro eTop w0 w1 nw nw' cw16 cw16' k hk
    have hA := unpack_fp16_8oct_14bit_pair_form eTop w0 w1 nw cw16 k hk
    have hB := unpack_fp16_8oct_14bit_pair_form eTop w0 w1 nw' cw16' k hk
    dsimp only [] at hA hB
    constructor
    · intro hNw hCw
      rw [hA.1, hB.1, (swarPair_mod_div _ _ hA.2.1).2, (swarPair_mod_div _ _ hB.2.1).2, hNw, hCw]
    · intro hNw hCw
      rw [hA.1, hB.1, (swarPair_mod_div _ _ hA.2.1).1, (swarPair_mod_div _ _ hB.2.1).1, hNw, hCw]
  · intro eTop w0 w1 nw cw16 k rawEven rawOdd hk heTopMax hValidE hValidO
    have hU := unpack_fp16_8oct_14bit_pair_form eTop w0 w1 nw cw16 k hk
    dsimp only [] at hU
    have heTopLt64 : eTop.toNat < 64 := by omega
    have hbEt0 : (eTop == 0#32) = (eTop.toNat == 0) := by
      by_cases hz : eTop.toNat = 0
      · have h0 : eTop = 0#32 := BitVec.eq_of_toNat_eq hz
        simp [h0]
      · have hne : eTop ≠ 0#32 := fun h => hz (congrArg BitVec.toNat h)
        simp [beq_false_of_ne hne, beq_false_of_ne hz]
    have hLaneRec : ∀ raw sm nib4 cr2 : Nat,
        ValidFp16Subfmt23Lane eTop.toNat raw sm nib4 cr2 →
        let de := cr2 * 2 + nib4 / 8
        (if eTop == 0#32 || (sm == 0 && (nib4 &&& 7) == 0 && de == 7) then 0
         else (((sm &&& 128) * 256) ||| (((eTop.toNat % 64 + 64 - de) % 32) * 1024) |||
               (((sm &&& 127) * 8) ||| (nib4 &&& 7)))) = raw := by
      intro raw sm nib4 cr2 hVal
      dsimp only [ValidFp16Subfmt23Lane] at hVal
      rcases hVal with ⟨_, hRawLt, hSmLt, hNibLt, hCrLt, hCases⟩
      have hDeEq : (cr2 <<< 1) ||| (nib4 >>> 3) = cr2 * 2 + nib4 / 8 := by
        rw [Nat.shiftRight_eq_div_pow]
        exact shiftLeft_or_eq_mul_add cr2 (nib4 / 8) 1 (by omega)
      rw [hDeEq] at hCases
      rw [hbEt0, Nat.mod_eq_of_lt heTopLt64]
      rcases hCases with ⟨rfl, rfl, hN0, hD7⟩ |
          ⟨hePos, heLe, hDeForm, hSmForm, hNibForm, hCrForm, hNotRes⟩
      · have hCond : (eTop.toNat == 0 || (0 == 0 && (nib4 &&& 7) == 0 && cr2 * 2 + nib4 / 8 == 7)) = true := by
          simp [hN0, hD7]
        change (if (eTop.toNat == 0 || (0 == 0 && (nib4 &&& 7) == 0 && cr2 * 2 + nib4 / 8 == 7)) = true
                then 0 else _) = 0
        rw [hCond]
        rfl
      · have heTopNe0 : eTop.toNat ≠ 0 := by omega
        have hbEtFalse : (eTop.toNat == 0) = false := beq_false_of_ne heTopNe0
        have hbNotRes : (sm == 0 && (nib4 &&& 7) == 0 && cr2 * 2 + nib4 / 8 == 7) = false := by
          by_cases hs0 : sm = 0
          · by_cases hn0 : (nib4 &&& 7) = 0
            · have hd7 : cr2 * 2 + nib4 / 8 ≠ 7 := fun h => hNotRes ⟨hs0, hn0, h⟩
              simp [hs0, hn0, beq_false_of_ne hd7]
            · simp [hs0, beq_false_of_ne hn0]
          · simp [beq_false_of_ne hs0]
        change (if (eTop.toNat == 0 || (sm == 0 && (nib4 &&& 7) == 0 && cr2 * 2 + nib4 / 8 == 7)) = true
                then 0
                else ((sm &&& 128) * 256) |||
                     (((eTop.toNat + 64 - (cr2 * 2 + nib4 / 8)) % 32) * 1024) |||
                     (((sm &&& 127) * 8) ||| (nib4 &&& 7))) = raw
        rw [hbEtFalse, hbNotRes]
        simp only [Bool.or_self, Bool.false_eq_true, ↓reduceIte]
        have h65536 : 2 ^ (1 + 5 + 10) = 65536 := by decide
        have hFields := (packFloatBits_extract_bijection 5 10).1 raw (by rw [h65536]; exact hRawLt)
        rcases hFields with ⟨hsLt, _, hmLt, hRawRec⟩
        let s := extractSign 5 10 raw
        let e := extractExp 5 10 raw
        let m := extractMan 10 raw
        have hMDivLt : m / 8 < 128 := by omega
        have hSmValEq : sm = bf16SignMant8PackSm s (m / 8) := by
          unfold bf16SignMant8PackSm
          rw [hSmForm, Nat.shiftRight_eq_div_pow]
        have hSmAnd128 : (sm &&& 128) * 256 = s * 32768 := by
          have h := bf16SignMant8PackSm_and_128_shl8 s (m / 8) hsLt hMDivLt
          rw [Nat.shiftLeft_eq, show (2 ^ 8 : Nat) = 256 by decide] at h
          rw [hSmValEq]
          exact h
        have hSmAnd127 : (sm &&& 127) = m / 8 := by
          rw [hSmForm, Nat.shiftRight_eq_div_pow, show (2 ^ 3 : Nat) = 8 by rfl,
              shiftLeft_or_eq_mul_add s (m / 8) 7 hMDivLt,
              show (127 : Nat) = 2 ^ 7 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod,
              Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hMDivLt]
        have hNibAnd7 : (nib4 &&& 7) = m % 8 := by
          rw [hNibForm, ← hDeForm]
          have hM7 : (m &&& 7) = m % 8 := by
            rw [show (7 : Nat) = 2 ^ 3 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod]
          change (((m &&& 7) ||| (((eTop.toNat - e) &&& 1) <<< 3)) &&& 7) = m % 8
          have hNibArith : ((m &&& 7) ||| (((eTop.toNat - e) &&& 1) <<< 3)) =
              ((eTop.toNat - e) &&& 1) * 8 + (m % 8) := by
            have hComm : (m &&& 7) ||| (((eTop.toNat - e) &&& 1) <<< 3) =
                (((eTop.toNat - e) &&& 1) <<< 3) ||| (m &&& 7) := by
              apply Nat.eq_of_testBit_eq; intro i; simp [Nat.testBit_or, Bool.or_comm]
            rw [hComm, hM7]
            exact shiftLeft_or_eq_mul_add _ _ 3 (Nat.mod_lt _ (by omega))
          rw [hNibArith, show (7 : Nat) = 2 ^ 3 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod,
              Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt (Nat.mod_lt _ (by omega))]
        have hMantEq : ((sm &&& 127) * 8) ||| (nib4 &&& 7) = m := by
          rw [hSmAnd127, hNibAnd7, show (8 : Nat) = 2 ^ 3 by decide, ← Nat.shiftLeft_eq,
              shiftLeft_or_eq_mul_add (m / 8) (m % 8) 3 (Nat.mod_lt _ (by omega))]
          omega
        have hExpRec : (eTop.toNat + 64 - (cr2 * 2 + nib4 / 8)) % 32 = e := by
          rw [← hDeForm]
          have hSplit : eTop.toNat + 64 - (eTop.toNat - e) = e + 2 * 32 := by omega
          rw [hSplit, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (by omega)]
        rw [hSmAnd128, hExpRec, hMantEq]
        have hPack := packFloatBits_eq_shift_or 5 10 s e m (by omega) hmLt
        rw [← hPack.1, hRawRec] at hPack
        have hOr1 : s * 32768 ||| e * 1024 = (s * 2 ^ 5 + e) * 2 ^ 10 := by
          have h1 : s * 32768 = s <<< 15 := by rw [Nat.shiftLeft_eq]
          have h2 : e * 1024 = e <<< 10 := by rw [Nat.shiftLeft_eq]
          rw [h1, h2]
          have h3 := shiftLeft_or_eq_mul_add s e 5 (by omega)
          have h4 := shiftLeft_or_eq_mul_add (s * 2 ^ 5 + e) 0 10 (by omega)
          have hLhs : (s <<< 15) ||| (e <<< 10) = ((s <<< 5) ||| e) <<< 10 := by
            apply Nat.eq_of_testBit_eq
            intro i
            by_cases hi10 : i < 10
            · simp [Nat.testBit_or, Nat.testBit_shiftLeft, show ¬ (i ≥ 15) by omega,
                    show ¬ (i ≥ 10) by omega]
            · have hi15 : (i - 10 ≥ 5) ↔ (i ≥ 15) := by omega
              simp [Nat.testBit_or, Nat.testBit_shiftLeft, show i ≥ 10 by omega, hi15,
                    show (i - 10) - 5 = i - 15 by omega]
          rw [hLhs, h3]
          simpa [Nat.add_zero] using h4
        rw [hOr1]
        have hOr2 : (s * 2 ^ 5 + e) * 2 ^ 10 ||| m = (s * 2 ^ 5 + e) * 2 ^ 10 + m := by
          conv => lhs; arg 1; rw [← Nat.shiftLeft_eq]
          exact shiftLeft_or_eq_mul_add (s * 2 ^ 5 + e) m 10 hmLt
        rw [hOr2]
        exact hPack.2.symm
    have hE := hLaneRec rawEven _ _ _ hValidE
    have hO := hLaneRec rawOdd _ _ _ hValidO
    rw [hE, hO] at hU
    have hEqBv : unpackFp16Subfmt23PairU32 eTop w0 w1 nw cw16 k =
        BitVec.ofNat 32 (swarPair rawEven rawOdd) := by
      apply BitVec.eq_of_toNat_eq
      rw [hU.1, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (swarPair_lt rawEven rawOdd hValidE.2.1 hValidO.2.1)]
    have hMD := swarPair_mod_div rawEven rawOdd hValidE.2.1
    exact ⟨hEqBv, by rw [hU.1, hMD.1], by rw [hU.1, hMD.2]⟩

/-! ## 4. Subnormal Row Prescaling (`2^8` `BF16`, `2^10` `FP16`) & `FP16` `-91` Scale Recovery -/

/-- Exact Lean formalization of `unpack_bf16_sign_mant8_or_16_pair_u32_rdna4` single-lane `subfmt 21`
    (`LSI4_GPU_TILE_SUBFMT_T5_MEMSAVER_SM8_SH4 = 21`, `split_part = 0`)
    (`gpu_amd/rdna4/common/vop3p_float_unpack.hpp:130, 140-152`). -/
def unpackBf16Subfmt21PrescaledLane (eTop smByte shNib : Nat) : Nat :=
  let prescale21 : Bool := decide (1 ≤ eTop ∧ eTop ≤ 14)
  let sgn15 : Nat := (smByte &&& 0x80) <<< 8
  let mant7 : Nat := smByte &&& 0x7F
  if eTop == 0 || shNib == 0 then
    sgn15
  else if shNib ≤ eTop then
    let exp8 : Nat := (eTop + 1 - shNib) + (if prescale21 then 8 else 0)
    sgn15 ||| ((exp8 &&& 0xFF) <<< 7) ||| mant7
  else if mant7 == 0 then
    sgn15
  else
    let lz : Nat := clz32 (BitVec.ofNat 32 (mant7 ||| 1)) - 24
    sgn15 ||| ((9 - lz) <<< 7) ||| ((mant7 <<< lz) &&& 0x7F)

/-- Exact signed dyadic integer value of any finite `FP16` bit pattern `raw` scaled by `2^24`. -/
def fp16ScaledExactInt (raw : Nat) : Int :=
  let sign := extractSign 5 10 raw
  let exp := extractExp 5 10 raw
  let mant := extractMan 10 raw
  let mag : Nat := if exp == 0 then mant else (1024 + mant) * (2 ^ (exp - 1))
  if sign == 1 then -(mag : Int) else (mag : Int)

/-- `subfmt 19` (`LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7 = 19`) single-lane encoder
    (`engine/src/codec/swizzled_matrix_tiles.rs:2475-2505`), returning `(sign1, code14)`. -/
def runtimeDyadicF16EncodeLane (eTop raw : Nat) : Nat × Nat :=
  let sign := extractSign 5 10 raw
  let exp := extractExp 5 10 raw
  let mant := extractMan 10 raw
  if eTop == 0 || (exp == 0 && mant == 0) then
    (0, 0)
  else if exp == 0 then
    (sign, (13 <<< 10) ||| mant)
  else
    (sign, ((eTop - exp + 1) <<< 10) ||| mant)

/-- Exact Lean formalization of `unpack_fp16_runtime_dyadic_pair_u32_rdna4` single-lane unpacker
    (`split_part = 0`, `gpu_amd/rdna4/common/vop3p_float_unpack.hpp:280, 290-304`). -/
def unpackFp16Subfmt19PrescaledLane (eTop sign code14 : Nat) : Nat :=
  let prescale19 : Bool := decide (1 ≤ eTop ∧ eTop ≤ 12)
  let sgn15 : Nat := (sign &&& 1) <<< 15
  let expDeltaPlus1 : Nat := (code14 >>> 10) &&& 0xF
  let m10 : Nat := code14 &&& 0x3FF
  if eTop == 0 || expDeltaPlus1 == 0 then
    0
  else if expDeltaPlus1 ≤ 12 then
    let exp5 : Nat := (eTop + 1 - expDeltaPlus1) + (if prescale19 then 10 else 0)
    sgn15 ||| ((exp5 &&& 0x1F) <<< 10) ||| m10
  else if m10 == 0 then
    0
  else
    let lz : Nat := clz32 (BitVec.ofNat 32 (m10 ||| 1)) - 21
    sgn15 ||| ((11 - lz) <<< 10) ||| ((m10 <<< lz) &&& 0x3FF)

/-- Exact Lean formalizations of `dyadic_1wmma_row_prescaled_rdna4`,
    `resolve_dyadic_1wmma_etop_from_raw_rdna4`, and `dyadic_1wmma_needs_ts_postscale21_rdna4`. -/
def dyadicRowPrescaled (isBf16 : Bool) (effSub eTop : Nat) : Bool :=
  if isBf16 then (effSub == 21) && decide (1 ≤ eTop ∧ eTop ≤ 14)
  else (effSub == 19) && decide (1 ≤ eTop ∧ eTop ≤ 12)

def resolveFp16Subfmt19ETopFromF32Scale (scB : BitVec 32) : BitVec 32 :=
  if (scB &&& 0x7FFFFFFF#32) == 0#32 then 0#32 else (scB >>> 23) - 91#32

def dyadicNeedsTsPostscale21 (effSub scaleFmt : Nat) : Bool :=
  (effSub == 16) && (scaleFmt != 5) && (scaleFmt != 0)

/-- Normalized `IEEE-754 FP32` bit pattern representing `2^(eTop - 36)`. -/
def encodeF32ScalePow2Subfmt19 (eTop : Nat) : BitVec 32 :=
  BitVec.ofNat 32 ((eTop + 91) <<< 23)

/-- **Primary Theorem 3 (`rdna4_subnormal_row_prescale_and_fp16_bias91_exact`):**
    Complete formal verification of subnormal row prescaling (`subfmt 21` `2^8`, `subfmt 19` `2^10`)
    and `FP16` `sc_b` (`-91` bias) scale recovery (`vop3p_float_unpack.hpp:130-152, 280-304, 376-432`). -/
theorem rdna4_subnormal_row_prescale_and_fp16_bias91_exact :
    -- (1) `BF16` (`subfmt 21`) `2^8` prescaling (`1 <= eTop <= 14`) & exact restoration
    ((∀ eTop raw : Nat, 1 ≤ eTop → eTop ≤ 14 → raw < 65536 →
        ((extractExp 8 7 raw = 0 ∧ extractMan 7 raw = 0) ∨
         (extractExp 8 7 raw = 0 ∧ 1 ≤ extractMan 7 raw) ∨
         (1 ≤ extractExp 8 7 raw ∧ extractExp 8 7 raw ≤ eTop)) →
        let (sm, sh) := bf16SignMant8EncodeLane eTop raw
        let out := unpackBf16Subfmt21PrescaledLane eTop sm sh
        out < 65536 ∧
        bf16ScaledExactInt out = 256 * bf16ScaledExactInt raw ∧
        (extractExp 8 7 raw = 0 ∧ extractMan 7 raw = 0 → out = raw) ∧
        (extractExp 8 7 raw = 0 ∧ 1 ≤ extractMan 7 raw →
          2 ≤ extractExp 8 7 out ∧ extractExp 8 7 out ≤ 8) ∧
        (1 ≤ extractExp 8 7 raw →
          extractSign 8 7 out = extractSign 8 7 raw ∧
          extractExp 8 7 out = extractExp 8 7 raw + 8 ∧
          extractMan 7 out = extractMan 7 raw ∧
          packFloatBits 8 7 (extractSign 8 7 out) (extractExp 8 7 out - 8) (extractMan 7 out) = raw)) ∧
     (∀ eTop raw : Nat, 15 ≤ eTop → eTop ≤ 254 → raw < 65536 →
        ((extractExp 8 7 raw = 0 ∧ extractMan 7 raw = 0) ∨
         (1 ≤ extractExp 8 7 raw ∧ extractExp 8 7 raw ≤ eTop ∧ eTop - extractExp 8 7 raw ≤ 14)) →
        let (sm, sh) := bf16SignMant8EncodeLane eTop raw
        unpackBf16Subfmt21PrescaledLane eTop sm sh = raw) ∧
     (∀ raw : Nat, (raw = 0x0000 ∨ raw = 0x8000) →
        let (sm, sh) := bf16SignMant8EncodeLane 0 raw
        unpackBf16Subfmt21PrescaledLane 0 sm sh = raw)) ∧
    -- (2) `FP16` (`subfmt 19`) `2^10` prescaling (`1 <= eTop <= 12`) & exact restoration
    ((∀ eTop raw : Nat, 1 ≤ eTop → eTop ≤ 12 → raw < 65536 →
        (raw = 0 ∨
         (extractExp 5 10 raw = 0 ∧ 1 ≤ extractMan 10 raw) ∨
         (1 ≤ extractExp 5 10 raw ∧ extractExp 5 10 raw ≤ eTop)) →
        let (sgn, code14) := runtimeDyadicF16EncodeLane eTop raw
        let out := unpackFp16Subfmt19PrescaledLane eTop sgn code14
        out < 65536 ∧
        fp16ScaledExactInt out = 1024 * fp16ScaledExactInt raw ∧
        (raw = 0 → out = 0) ∧
        (extractExp 5 10 raw = 0 ∧ 1 ≤ extractMan 10 raw →
          1 ≤ extractExp 5 10 out ∧ extractExp 5 10 out ≤ 10) ∧
        (1 ≤ extractExp 5 10 raw →
          extractSign 5 10 out = extractSign 5 10 raw ∧
          extractExp 5 10 out = extractExp 5 10 raw + 10 ∧
          extractMan 10 out = extractMan 10 raw ∧
          packFloatBits 5 10 (extractSign 5 10 out) (extractExp 5 10 out - 10) (extractMan 10 out) = raw)) ∧
     (∀ eTop raw : Nat, 13 ≤ eTop → eTop ≤ 30 → raw < 65536 →
        (raw = 0 ∨
         (1 ≤ extractExp 5 10 raw ∧ extractExp 5 10 raw ≤ eTop ∧ eTop - extractExp 5 10 raw ≤ 11)) →
        let (sgn, code14) := runtimeDyadicF16EncodeLane eTop raw
        unpackFp16Subfmt19PrescaledLane eTop sgn code14 = raw)) ∧
    -- (3) `FP16` `sc_b` (`2^(eTop - 36)`) `-91` bias recovery + `eff_sub == 16` post-scale guard
    ((∀ eTop m23 : Nat, 0 < eTop + 91 → eTop + 91 < 255 → m23 < 2 ^ 23 →
        let scB := BitVec.ofNat 32 (((eTop + 91) <<< 23) ||| m23)
        (scB &&& 0x7FFFFFFF#32) ≠ 0#32 ∧
        (scB >>> 23) - 91#32 = BitVec.ofNat 32 eTop ∧
        resolveFp16Subfmt19ETopFromF32Scale scB = BitVec.ofNat 32 eTop) ∧
     (∀ eTop : Nat, 0 < eTop + 91 → eTop + 91 < 255 →
        resolveFp16Subfmt19ETopFromF32Scale (encodeF32ScalePow2Subfmt19 eTop) = BitVec.ofNat 32 eTop) ∧
     (resolveFp16Subfmt19ETopFromF32Scale 0#32 = 0#32 ∧
      resolveFp16Subfmt19ETopFromF32Scale 0x80000000#32 = 0#32) ∧
     (∀ effSub scaleFmt : Nat,
        dyadicNeedsTsPostscale21 effSub scaleFmt = true ↔
          (effSub = 16 ∧ scaleFmt ≠ 5 ∧ scaleFmt ≠ 0)) ∧
     (∀ scaleFmt : Nat, dyadicNeedsTsPostscale21 19 scaleFmt = false) ∧
     (∀ eTop : Nat,
        dyadicRowPrescaled true 21 eTop = decide (1 ≤ eTop ∧ eTop ≤ 14) ∧
        dyadicRowPrescaled false 19 eTop = decide (1 ≤ eTop ∧ eTop ≤ 12))) := by
  have hBf16Prescale : ∀ eTop raw : Nat, 1 ≤ eTop → eTop ≤ 14 → raw < 65536 →
      ((extractExp 8 7 raw = 0 ∧ extractMan 7 raw = 0) ∨
       (extractExp 8 7 raw = 0 ∧ 1 ≤ extractMan 7 raw) ∨
       (1 ≤ extractExp 8 7 raw ∧ extractExp 8 7 raw ≤ eTop)) →
      let (sm, sh) := bf16SignMant8EncodeLane eTop raw
      let out := unpackBf16Subfmt21PrescaledLane eTop sm sh
      out < 65536 ∧
      bf16ScaledExactInt out = 256 * bf16ScaledExactInt raw ∧
      (extractExp 8 7 raw = 0 ∧ extractMan 7 raw = 0 → out = raw) ∧
      (extractExp 8 7 raw = 0 ∧ 1 ≤ extractMan 7 raw →
        2 ≤ extractExp 8 7 out ∧ extractExp 8 7 out ≤ 8) ∧
      (1 ≤ extractExp 8 7 raw →
        extractSign 8 7 out = extractSign 8 7 raw ∧
        extractExp 8 7 out = extractExp 8 7 raw + 8 ∧
        extractMan 7 out = extractMan 7 raw ∧
        packFloatBits 8 7 (extractSign 8 7 out) (extractExp 8 7 out - 8) (extractMan 7 out) = raw) := by
    intro eTop raw hePos he14 hRaw hCases
    have h65536 : 2 ^ (1 + 8 + 7) = 65536 := by decide
    have hFields := (packFloatBits_extract_bijection 8 7).1 raw (by rw [h65536]; exact hRaw)
    rcases hFields with ⟨hsLt, heLt, hmLt, hRawRec⟩
    have hbEt0 : (eTop == 0) = false := beq_false_of_ne (by omega)
    have hPresc : decide (1 ≤ eTop ∧ eTop ≤ 14) = true := decide_eq_true ⟨hePos, he14⟩
    generalize hSDef : extractSign 8 7 raw = sign at hsLt hRawRec ⊢
    generalize hEDef : extractExp 8 7 raw = exp at heLt hRawRec hCases ⊢
    generalize hMDef : extractMan 7 raw = mant at hmLt hRawRec hCases ⊢
    rcases hCases with ⟨rfl, rfl⟩ | ⟨rfl, hmPos⟩ | ⟨he1, heLe⟩
    · have hSm : bf16SignMant8PackSm sign 0 = (sign <<< 7) := by
        unfold bf16SignMant8PackSm
        rw [shiftLeft_or_eq_mul_add sign 0 7 (by omega), Nat.add_zero, Nat.shiftLeft_eq]
      have hEnc : bf16SignMant8EncodeLane eTop raw = (sign <<< 7, 0) := by
        unfold bf16SignMant8EncodeLane
        dsimp only []
        rw [hSDef, hEDef, hMDef, hSm]
        simp
      rw [hEnc]
      dsimp only []
      have hSgnShl : ((sign <<< 7) &&& 0x80) <<< 8 = sign * 32768 := by
        rw [Nat.shiftLeft_eq]
        have hs01 : sign = 0 ∨ sign = 1 := by omega
        rcases hs01 with rfl | rfl <;> decide
      have hOutEq : unpackBf16Subfmt21PrescaledLane eTop (sign <<< 7) 0 = raw := by
        unfold unpackBf16Subfmt21PrescaledLane
        simp only [beq_self_eq_true, Bool.or_true, ↓reduceIte, hSgnShl]
        have hPack := (packFloatBits_eq_shift_or 8 7 sign 0 0 (by omega) (by omega)).2
        rw [← hRawRec, hPack]
        omega
      rw [hOutEq]
      have hZeroVal : bf16ScaledExactInt raw = 0 := by
        unfold bf16ScaledExactInt
        dsimp only []
        rw [hEDef, hMDef]
        simp
      refine ⟨hRaw, by rw [hZeroVal]; simp, fun _ => rfl, fun h => by omega, fun h => by omega⟩
    · have hSmBij := bf16_sign_mant8_sm_byte_bijection.1 sign mant hsLt hmLt
      have hbMant0 : (mant == 0) = false := beq_false_of_ne (by omega)
      have hEnc : bf16SignMant8EncodeLane eTop raw = (bf16SignMant8PackSm sign mant, eTop + 1) := by
        unfold bf16SignMant8EncodeLane
        dsimp only []
        rw [hSDef, hEDef, hMDef]
        simp [hbEt0, hbMant0]
      rw [hEnc]
      dsimp only []
      let sm := bf16SignMant8PackSm sign mant
      have hSmAnd80 : (sm &&& 0x80) <<< 8 = sign * 32768 :=
        bf16SignMant8PackSm_and_128_shl8 sign mant hsLt hmLt
      have hSmAnd7F : (sm &&& 0x7F) = mant := hSmBij.2.2
      have hClzSub := clz32_subnormal_prescale_exact 7 8 mant ⟨by omega, by omega⟩ (by omega) hmPos hmLt
      dsimp only [] at hClzSub
      rcases hClzSub with ⟨hLzPos, hLzLe, hExpPos, hExpLe, hMantOutLt, hScaledEq⟩
      let lz := clz32 (BitVec.ofNat 32 (mant ||| 1)) - 24
      let expOut := 9 - lz
      let mantOut := (mant <<< lz) &&& 0x7F
      have hExpGe2 : 2 ≤ expOut := by dsimp [expOut, lz]; omega
      have hExpLe8 : expOut ≤ 8 := by dsimp [expOut, lz]; omega
      have hOutUnfold : unpackBf16Subfmt21PrescaledLane eTop sm (eTop + 1) =
          packFloatBits 8 7 sign expOut mantOut := by
        unfold unpackBf16Subfmt21PrescaledLane
        have hbSh0 : (eTop + 1 == 0) = false := beq_false_of_ne (by omega)
        have hNotLe : ¬ (eTop + 1 ≤ eTop) := by omega
        simp only [hbEt0, hbSh0, Bool.or_self, Bool.false_eq_true, ↓reduceIte,
                   hNotLe, hSmAnd7F, hbMant0, hSmAnd80]
        change (sign * 32768) ||| (expOut <<< 7) ||| mantOut = packFloatBits 8 7 sign expOut mantOut
        rw [(packFloatBits_eq_shift_or 8 7 sign expOut mantOut (by omega) hMantOutLt).1]
        have hS15 : sign * 32768 = sign <<< (8 + 7) := by rw [Nat.shiftLeft_eq]
        rw [hS15]
      rw [hOutUnfold]
      have hOutBij := (packFloatBits_extract_bijection 8 7).2 sign expOut mantOut
        hsLt (by omega) hMantOutLt
      dsimp only [] at hOutBij
      have hOutLt : packFloatBits 8 7 sign expOut mantOut < 65536 := by
        rw [← h65536]; exact hOutBij.1
      have hScaledInt : bf16ScaledExactInt (packFloatBits 8 7 sign expOut mantOut) =
          256 * bf16ScaledExactInt raw := by
        unfold bf16ScaledExactInt
        dsimp only []
        rw [hOutBij.2.1, hOutBij.2.2.1, hOutBij.2.2.2, hSDef, hEDef, hMDef]
        simp only [beq_self_eq_true, ↓reduceIte, beq_false_of_ne (by omega : expOut ≠ 0),
                   Bool.false_eq_true]
        have hMul2 : (128 + mantOut) * 2 ^ expOut = 256 * (2 * mant) := by
          have hPow : 2 ^ expOut = 2 * 2 ^ (expOut - 1) := by
            have hE : expOut = (expOut - 1) + 1 := by omega
            conv => lhs; rw [hE, Nat.pow_succ, Nat.mul_comm]
          rw [hPow, ← Nat.mul_assoc, Nat.mul_comm (128 + mantOut) 2, Nat.mul_assoc,
              show (128 : Nat) = 2 ^ 7 by rfl, hScaledEq]
          omega
        by_cases hs1 : sign = 1
        · simp only [hs1, beq_self_eq_true, ↓reduceIte, Int.mul_neg]
          apply congrArg Neg.neg
          rw [← show ((256 : Nat) : Int) = 256 by rfl, ← Int.natCast_mul, hMul2]
        · have hbS : (sign == 1) = false := beq_false_of_ne hs1
          simp only [hbS, Bool.false_eq_true, ↓reduceIte]
          rw [← show ((256 : Nat) : Int) = 256 by rfl, ← Int.natCast_mul, hMul2]
      refine ⟨hOutLt, hScaledInt, fun ⟨_, hm0⟩ => by omega, ?_, fun h => by omega⟩
      intro _
      rw [hOutBij.2.2.1]
      exact ⟨hExpGe2, hExpLe8⟩
    · have hSmBij := bf16_sign_mant8_sm_byte_bijection.1 sign mant hsLt hmLt
      have hbExp0 : (exp == 0) = false := beq_false_of_ne (by omega)
      have hEnc : bf16SignMant8EncodeLane eTop raw = (bf16SignMant8PackSm sign mant, eTop - exp + 1) := by
        unfold bf16SignMant8EncodeLane
        dsimp only []
        rw [hSDef, hEDef, hMDef]
        simp [hbEt0, hbExp0]
      rw [hEnc]
      dsimp only []
      let sm := bf16SignMant8PackSm sign mant
      have hSmAnd80 : (sm &&& 0x80) <<< 8 = sign * 32768 :=
        bf16SignMant8PackSm_and_128_shl8 sign mant hsLt hmLt
      have hSmAnd7F : (sm &&& 0x7F) = mant := hSmBij.2.2
      have hbSh0 : (eTop - exp + 1 == 0) = false := beq_false_of_ne (by omega)
      have hShLe : eTop - exp + 1 ≤ eTop := by omega
      have hExpVal : (eTop + 1 - (eTop - exp + 1)) + 8 = exp + 8 := by omega
      have hExpMod : (exp + 8) &&& 0xFF = exp + 8 := by
        rw [show (0xFF : Nat) = 2 ^ 8 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod,
            Nat.mod_eq_of_lt (by omega : exp + 8 < 2 ^ 8)]
      have hOutUnfold : unpackBf16Subfmt21PrescaledLane eTop sm (eTop - exp + 1) =
          packFloatBits 8 7 sign (exp + 8) mant := by
        unfold unpackBf16Subfmt21PrescaledLane
        simp only [hbEt0, hbSh0, Bool.or_self, Bool.false_eq_true, ↓reduceIte,
                   hShLe, hPresc, hExpVal, hExpMod, hSmAnd7F, hSmAnd80]
        change (sign * 32768) ||| ((exp + 8) <<< 7) ||| mant = packFloatBits 8 7 sign (exp + 8) mant
        rw [(packFloatBits_eq_shift_or 8 7 sign (exp + 8) mant (by omega) hmLt).1]
        have hS15 : sign * 32768 = sign <<< (8 + 7) := by rw [Nat.shiftLeft_eq]
        rw [hS15]
      rw [hOutUnfold]
      have hOutBij := (packFloatBits_extract_bijection 8 7).2 sign (exp + 8) mant
        hsLt (by omega) hmLt
      dsimp only [] at hOutBij
      have hOutLt : packFloatBits 8 7 sign (exp + 8) mant < 65536 := by
        rw [← h65536]; exact hOutBij.1
      have hScaledInt : bf16ScaledExactInt (packFloatBits 8 7 sign (exp + 8) mant) =
          256 * bf16ScaledExactInt raw := by
        unfold bf16ScaledExactInt
        dsimp only []
        rw [hOutBij.2.1, hOutBij.2.2.1, hOutBij.2.2.2, hSDef, hEDef, hMDef]
        simp only [hbExp0, beq_false_of_ne (by omega : exp + 8 ≠ 0), Bool.false_eq_true, ↓reduceIte]
        have hMul2 : (128 + mant) * 2 ^ (exp + 8) = 256 * ((128 + mant) * 2 ^ exp) := by
          rw [Nat.pow_add, show (2 ^ 8 : Nat) = 256 by rfl]
          ac_rfl
        have hMulCast : (((128 + mant) * 2 ^ (exp + 8) : Nat) : Int) =
            256 * (((128 + mant) * 2 ^ exp : Nat) : Int) := by
          rw [← show ((256 : Nat) : Int) = 256 by rfl, ← Int.natCast_mul, hMul2]
        by_cases hs1 : sign = 1
        · simp only [hs1, beq_self_eq_true, ↓reduceIte, Int.mul_neg]
          exact congrArg Neg.neg hMulCast
        · have hbS : (sign == 1) = false := beq_false_of_ne hs1
          simp only [hbS, Bool.false_eq_true, ↓reduceIte]
          exact hMulCast
      refine ⟨hOutLt, hScaledInt, fun ⟨hE0, _⟩ => by omega, fun ⟨hE0, _⟩ => by omega, ?_⟩
      intro _
      refine ⟨hOutBij.2.1, hOutBij.2.2.1, hOutBij.2.2.2, ?_⟩
      rw [hOutBij.2.1, hOutBij.2.2.1, hOutBij.2.2.2]
      simp only [Nat.add_sub_cancel]
      exact hRawRec
  have hFp16Prescale : ∀ eTop raw : Nat, 1 ≤ eTop → eTop ≤ 12 → raw < 65536 →
      (raw = 0 ∨
       (extractExp 5 10 raw = 0 ∧ 1 ≤ extractMan 10 raw) ∨
       (1 ≤ extractExp 5 10 raw ∧ extractExp 5 10 raw ≤ eTop)) →
      let (sgn, code14) := runtimeDyadicF16EncodeLane eTop raw
      let out := unpackFp16Subfmt19PrescaledLane eTop sgn code14
      out < 65536 ∧
      fp16ScaledExactInt out = 1024 * fp16ScaledExactInt raw ∧
      (raw = 0 → out = 0) ∧
      (extractExp 5 10 raw = 0 ∧ 1 ≤ extractMan 10 raw →
        1 ≤ extractExp 5 10 out ∧ extractExp 5 10 out ≤ 10) ∧
      (1 ≤ extractExp 5 10 raw →
        extractSign 5 10 out = extractSign 5 10 raw ∧
        extractExp 5 10 out = extractExp 5 10 raw + 10 ∧
        extractMan 10 out = extractMan 10 raw ∧
        packFloatBits 5 10 (extractSign 5 10 out) (extractExp 5 10 out - 10) (extractMan 10 out) = raw) := by
    intro eTop raw hePos he12 hRaw hCases
    have h65536 : 2 ^ (1 + 5 + 10) = 65536 := by decide
    have hFields := (packFloatBits_extract_bijection 5 10).1 raw (by rw [h65536]; exact hRaw)
    rcases hFields with ⟨hsLt, heLt, hmLt, hRawRec⟩
    have hbEt0 : (eTop == 0) = false := beq_false_of_ne (by omega)
    have hPresc : decide (1 ≤ eTop ∧ eTop ≤ 12) = true := decide_eq_true ⟨hePos, he12⟩
    generalize hSDef : extractSign 5 10 raw = sign at hsLt hRawRec ⊢
    generalize hEDef : extractExp 5 10 raw = exp at heLt hRawRec hCases ⊢
    generalize hMDef : extractMan 10 raw = mant at hmLt hRawRec hCases ⊢
    rcases hCases with rfl | ⟨rfl, hmPos⟩ | ⟨he1, heLe⟩
    · have h0 : runtimeDyadicF16EncodeLane eTop 0 = (0, 0) := by
        simp [runtimeDyadicF16EncodeLane, extractExp, extractMan]
      rw [h0]
      dsimp only []
      have hU0 : unpackFp16Subfmt19PrescaledLane eTop 0 0 = 0 := by
        simp [unpackFp16Subfmt19PrescaledLane]
      rw [hU0]
      have hFz : fp16ScaledExactInt 0 = 0 := by
        simp [fp16ScaledExactInt, extractSign, extractExp, extractMan]
      rw [hFz]
      exact ⟨by omega, by simp, fun _ => rfl,
             fun ⟨_, hm⟩ => by rw [← hMDef] at hm; exact absurd hm (by decide),
             fun h => by rw [← hEDef] at h; exact absurd h (by decide)⟩
    · have hbMant0 : (mant == 0) = false := beq_false_of_ne (by omega)
      have hEnc : runtimeDyadicF16EncodeLane eTop raw = (sign, (13 <<< 10) ||| mant) := by
        unfold runtimeDyadicF16EncodeLane; dsimp only []
        rw [hSDef, hEDef, hMDef]
        simp [hbEt0, hbMant0]
      rw [hEnc]
      dsimp only []
      have hCodeArith : (13 <<< 10) ||| mant = 13 * 1024 + mant :=
        shiftLeft_or_eq_mul_add 13 mant 10 hmLt
      have hEdp1 : (((13 <<< 10) ||| mant) >>> 10) &&& 0xF = 13 := by
        rw [hCodeArith, Nat.shiftRight_eq_div_pow, show (0xF : Nat) = 2 ^ 4 - 1 by rfl,
            Nat.and_two_pow_sub_one_eq_mod, show (2 ^ 10 : Nat) = 1024 by rfl]
        omega
      have hM10 : ((13 <<< 10) ||| mant) &&& 0x3FF = mant := by
        rw [hCodeArith, show (0x3FF : Nat) = 2 ^ 10 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod,
            show (2 ^ 10 : Nat) = 1024 by rfl]
        omega
      have hSgnAnd : sign &&& 1 = sign := by
        rw [show (1 : Nat) = 2 ^ 1 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hsLt]
      have hClzSub := clz32_subnormal_prescale_exact 10 10 mant ⟨by omega, by omega⟩ (by omega) hmPos hmLt
      dsimp only [] at hClzSub
      rcases hClzSub with ⟨hLzPos, hLzLe, hExpPos, hExpLe, hMantOutLt, hScaledEq⟩
      let lz := clz32 (BitVec.ofNat 32 (mant ||| 1)) - 21
      let expOut := 11 - lz
      let mantOut := (mant <<< lz) &&& 0x3FF
      have hOutUnfold : unpackFp16Subfmt19PrescaledLane eTop sign ((13 <<< 10) ||| mant) =
          packFloatBits 5 10 sign expOut mantOut := by
        unfold unpackFp16Subfmt19PrescaledLane
        simp only [hbEt0, hEdp1, hM10, hSgnAnd, Bool.false_or, ↓reduceIte,
                   show ¬ (13 ≤ 12) by omega, hbMant0, show (13 == 0) = false by decide]
        change (sign <<< 15) ||| (expOut <<< 10) ||| mantOut = packFloatBits 5 10 sign expOut mantOut
        rw [(packFloatBits_eq_shift_or 5 10 sign expOut mantOut (by omega) hMantOutLt).1]
      rw [hOutUnfold]
      have hOutBij := (packFloatBits_extract_bijection 5 10).2 sign expOut mantOut
        hsLt (by omega) hMantOutLt
      dsimp only [] at hOutBij
      have hOutLt : packFloatBits 5 10 sign expOut mantOut < 65536 := by
        rw [← h65536]; exact hOutBij.1
      have hScaledInt : fp16ScaledExactInt (packFloatBits 5 10 sign expOut mantOut) =
          1024 * fp16ScaledExactInt raw := by
        unfold fp16ScaledExactInt
        dsimp only []
        rw [hOutBij.2.1, hOutBij.2.2.1, hOutBij.2.2.2, hSDef, hEDef, hMDef]
        simp only [beq_self_eq_true, ↓reduceIte, beq_false_of_ne (by omega : expOut ≠ 0),
                   Bool.false_eq_true]
        have hEqNat : (1024 + mantOut) * 2 ^ (expOut - 1) = 1024 * mant := by
          rw [show (1024 : Nat) = 2 ^ 10 by rfl, hScaledEq, Nat.mul_comm]
        have hEqCast : (((1024 + mantOut) * 2 ^ (expOut - 1) : Nat) : Int) = 1024 * (mant : Int) := by
          rw [← show ((1024 : Nat) : Int) = 1024 by rfl, ← Int.natCast_mul, hEqNat]
        by_cases hs1 : sign = 1
        · simp only [hs1, beq_self_eq_true, ↓reduceIte, Int.mul_neg]
          exact congrArg Neg.neg hEqCast
        · have hbS : (sign == 1) = false := beq_false_of_ne hs1
          simp only [hbS, Bool.false_eq_true, ↓reduceIte]
          exact hEqCast
      refine ⟨hOutLt, hScaledInt, ?_, ?_, fun h => by omega⟩
      · intro hR0; subst hR0; exfalso; simp [extractMan] at hMDef; omega
      · intro _; rw [hOutBij.2.2.1]; exact ⟨hExpPos, hExpLe⟩
    · have hbExp0 : (exp == 0) = false := beq_false_of_ne (by omega)
      have hEnc : runtimeDyadicF16EncodeLane eTop raw = (sign, ((eTop - exp + 1) <<< 10) ||| mant) := by
        unfold runtimeDyadicF16EncodeLane; dsimp only []
        rw [hSDef, hEDef, hMDef]
        simp [hbEt0, hbExp0]
      rw [hEnc]
      dsimp only []
      have hCodeArith : ((eTop - exp + 1) <<< 10) ||| mant = (eTop - exp + 1) * 1024 + mant :=
        shiftLeft_or_eq_mul_add (eTop - exp + 1) mant 10 hmLt
      have hEdp1Val : (((eTop - exp + 1) <<< 10) ||| mant) >>> 10 &&& 0xF = eTop - exp + 1 := by
        rw [hCodeArith, Nat.shiftRight_eq_div_pow, show (0xF : Nat) = 2 ^ 4 - 1 by rfl,
            Nat.and_two_pow_sub_one_eq_mod, show (2 ^ 10 : Nat) = 1024 by rfl]
        omega
      have hM10 : (((eTop - exp + 1) <<< 10) ||| mant) &&& 0x3FF = mant := by
        rw [hCodeArith, show (0x3FF : Nat) = 2 ^ 10 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod,
            show (2 ^ 10 : Nat) = 1024 by rfl]
        omega
      have hSgnAnd : sign &&& 1 = sign := by
        rw [show (1 : Nat) = 2 ^ 1 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hsLt]
      have hEdp1Pos : (eTop - exp + 1 == 0) = false := beq_false_of_ne (by omega)
      have hEdp1Le12 : eTop - exp + 1 ≤ 12 := by omega
      have hExpVal : (eTop + 1 - (eTop - exp + 1)) + 10 = exp + 10 := by omega
      have hExpMod : (exp + 10) &&& 0x1F = exp + 10 := by
        rw [show (0x1F : Nat) = 2 ^ 5 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod,
            Nat.mod_eq_of_lt (by omega : exp + 10 < 2 ^ 5)]
      have hOutUnfold : unpackFp16Subfmt19PrescaledLane eTop sign (((eTop - exp + 1) <<< 10) ||| mant) =
          packFloatBits 5 10 sign (exp + 10) mant := by
        unfold unpackFp16Subfmt19PrescaledLane
        simp only [hbEt0, hEdp1Val, hM10, hSgnAnd, hEdp1Pos, Bool.or_self, Bool.false_eq_true,
                   ↓reduceIte, hEdp1Le12, hPresc, hExpVal, hExpMod]
        change (sign <<< 15) ||| ((exp + 10) <<< 10) ||| mant = packFloatBits 5 10 sign (exp + 10) mant
        rw [(packFloatBits_eq_shift_or 5 10 sign (exp + 10) mant (by omega) hmLt).1]
      rw [hOutUnfold]
      have hOutBij := (packFloatBits_extract_bijection 5 10).2 sign (exp + 10) mant
        hsLt (by omega) hmLt
      dsimp only [] at hOutBij
      have hOutLt : packFloatBits 5 10 sign (exp + 10) mant < 65536 := by
        rw [← h65536]; exact hOutBij.1
      have hScaledInt : fp16ScaledExactInt (packFloatBits 5 10 sign (exp + 10) mant) =
          1024 * fp16ScaledExactInt raw := by
        unfold fp16ScaledExactInt
        dsimp only []
        rw [hOutBij.2.1, hOutBij.2.2.1, hOutBij.2.2.2, hSDef, hEDef, hMDef]
        simp only [hbExp0, beq_false_of_ne (by omega : exp + 10 ≠ 0), Bool.false_eq_true, ↓reduceIte]
        have hEqNat : (1024 + mant) * 2 ^ ((exp + 10) - 1) = 1024 * ((1024 + mant) * 2 ^ (exp - 1)) := by
          have hExpSub : (exp + 10) - 1 = (exp - 1) + 10 := by omega
          rw [hExpSub, Nat.pow_add, show (2 ^ 10 : Nat) = 1024 by rfl]
          ac_rfl
        have hEqCast : (((1024 + mant) * 2 ^ (exp + 10 - 1) : Nat) : Int) =
            1024 * (((1024 + mant) * 2 ^ (exp - 1) : Nat) : Int) := by
          rw [← show ((1024 : Nat) : Int) = 1024 by rfl, ← Int.natCast_mul, hEqNat]
        by_cases hs1 : sign = 1
        · simp only [hs1, beq_self_eq_true, ↓reduceIte, Int.mul_neg]
          exact congrArg Neg.neg hEqCast
        · have hbS : (sign == 1) = false := beq_false_of_ne hs1
          simp only [hbS, Bool.false_eq_true, ↓reduceIte]
          exact hEqCast
      refine ⟨hOutLt, hScaledInt, fun hR0 => by subst hR0; exfalso; simp [extractExp] at hEDef; omega,
              fun ⟨hE0, _⟩ => by omega, ?_⟩
      intro _
      refine ⟨hOutBij.2.1, hOutBij.2.2.1, hOutBij.2.2.2, ?_⟩
      rw [hOutBij.2.1, hOutBij.2.2.1, hOutBij.2.2.2]
      simp only [Nat.add_sub_cancel]
      exact hRawRec
  refine ⟨⟨hBf16Prescale, ?_, ?_⟩, ⟨hFp16Prescale, ?_⟩, ⟨?_, ?_, ⟨by decide, by decide⟩, ?_, ?_, ?_⟩⟩
  · -- `BF16` `15 <= eTop <= 254` (`prescale21 = false`): exact round-trip
    intro eTop raw he15 he254 hRaw hCases
    have h65536 : 2 ^ (1 + 8 + 7) = 65536 := by decide
    have hFields := (packFloatBits_extract_bijection 8 7).1 raw (by rw [h65536]; exact hRaw)
    rcases hFields with ⟨hsLt, heLt, hmLt, hRawRec⟩
    have hbEt0 : (eTop == 0) = false := beq_false_of_ne (by omega)
    have hNoPresc : decide (1 ≤ eTop ∧ eTop ≤ 14) = false := by
      apply decide_eq_false; omega
    generalize hSDef : extractSign 8 7 raw = sign at hsLt hRawRec ⊢
    generalize hEDef : extractExp 8 7 raw = exp at heLt hRawRec hCases ⊢
    generalize hMDef : extractMan 7 raw = mant at hmLt hRawRec hCases ⊢
    rcases hCases with ⟨rfl, rfl⟩ | ⟨he1, heLe, hSpan⟩
    · have hSm : bf16SignMant8PackSm sign 0 = (sign <<< 7) := by
        unfold bf16SignMant8PackSm
        rw [shiftLeft_or_eq_mul_add sign 0 7 (by omega), Nat.add_zero, Nat.shiftLeft_eq]
      have hEnc : bf16SignMant8EncodeLane eTop raw = (sign <<< 7, 0) := by
        unfold bf16SignMant8EncodeLane; dsimp only []
        rw [hSDef, hEDef, hMDef, hSm]; simp
      rw [hEnc]; dsimp only []
      have hSgnShl : ((sign <<< 7) &&& 0x80) <<< 8 = sign * 32768 := by
        rw [Nat.shiftLeft_eq]
        have hs01 : sign = 0 ∨ sign = 1 := by omega
        rcases hs01 with rfl | rfl <;> decide
      unfold unpackBf16Subfmt21PrescaledLane
      simp only [beq_self_eq_true, Bool.or_true, ↓reduceIte, hSgnShl]
      have hPack := (packFloatBits_eq_shift_or 8 7 sign 0 0 (by omega) (by omega)).2
      rw [← hRawRec, hPack]; omega
    · have hSmBij := bf16_sign_mant8_sm_byte_bijection.1 sign mant hsLt hmLt
      have hbExp0 : (exp == 0) = false := beq_false_of_ne (by omega)
      have hEnc : bf16SignMant8EncodeLane eTop raw = (bf16SignMant8PackSm sign mant, eTop - exp + 1) := by
        unfold bf16SignMant8EncodeLane; dsimp only []
        rw [hSDef, hEDef, hMDef]; simp [hbEt0, hbExp0]
      rw [hEnc]; dsimp only []
      let sm := bf16SignMant8PackSm sign mant
      have hSmAnd80 : (sm &&& 0x80) <<< 8 = sign * 32768 :=
        bf16SignMant8PackSm_and_128_shl8 sign mant hsLt hmLt
      have hSmAnd7F : (sm &&& 0x7F) = mant := hSmBij.2.2
      have hbSh0 : (eTop - exp + 1 == 0) = false := beq_false_of_ne (by omega)
      have hShLe : eTop - exp + 1 ≤ eTop := by omega
      have hExpVal : (eTop + 1 - (eTop - exp + 1)) + 0 = exp := by omega
      have hExpMod : exp &&& 0xFF = exp := by
        rw [show (0xFF : Nat) = 2 ^ 8 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod,
            Nat.mod_eq_of_lt (by omega : exp < 2 ^ 8)]
      unfold unpackBf16Subfmt21PrescaledLane
      simp only [hbEt0, hbSh0, Bool.or_self, Bool.false_eq_true, ↓reduceIte,
                 hShLe, hNoPresc, hExpVal, hExpMod]
      rw [hSmAnd80, hSmAnd7F]
      have hPack := (packFloatBits_eq_shift_or 8 7 sign exp mant (by omega) hmLt).1
      rw [hRawRec] at hPack
      have hS15 : sign * 32768 = sign <<< (8 + 7) := by rw [Nat.shiftLeft_eq]
      rw [hS15]
      exact hPack.symm
  · intro raw hZ
    rcases hZ with rfl | rfl <;> decide
  · -- `FP16` `13 <= eTop <= 30` (`prescale19 = false`): exact round-trip
    intro eTop raw he13 he30 hRaw hCases
    have h65536 : 2 ^ (1 + 5 + 10) = 65536 := by decide
    have hFields := (packFloatBits_extract_bijection 5 10).1 raw (by rw [h65536]; exact hRaw)
    rcases hFields with ⟨hsLt, heLt, hmLt, hRawRec⟩
    have hbEt0 : (eTop == 0) = false := beq_false_of_ne (by omega)
    have hNoPresc : decide (1 ≤ eTop ∧ eTop ≤ 12) = false := by
      apply decide_eq_false; omega
    generalize hSDef : extractSign 5 10 raw = sign at hsLt hRawRec ⊢
    generalize hEDef : extractExp 5 10 raw = exp at heLt hRawRec hCases ⊢
    generalize hMDef : extractMan 10 raw = mant at hmLt hRawRec hCases ⊢
    rcases hCases with rfl | ⟨he1, heLe, hSpan⟩
    · simp [runtimeDyadicF16EncodeLane, unpackFp16Subfmt19PrescaledLane, extractExp, extractMan]
    · have hbExp0 : (exp == 0) = false := beq_false_of_ne (by omega)
      have hEnc : runtimeDyadicF16EncodeLane eTop raw = (sign, ((eTop - exp + 1) <<< 10) ||| mant) := by
        unfold runtimeDyadicF16EncodeLane; dsimp only []
        rw [hSDef, hEDef, hMDef]; simp [hbEt0, hbExp0]
      rw [hEnc]; dsimp only []
      have hCodeArith : ((eTop - exp + 1) <<< 10) ||| mant = (eTop - exp + 1) * 1024 + mant :=
        shiftLeft_or_eq_mul_add (eTop - exp + 1) mant 10 hmLt
      have hEdp1Val : (((eTop - exp + 1) <<< 10) ||| mant) >>> 10 &&& 0xF = eTop - exp + 1 := by
        rw [hCodeArith, Nat.shiftRight_eq_div_pow, show (0xF : Nat) = 2 ^ 4 - 1 by rfl,
            Nat.and_two_pow_sub_one_eq_mod, show (2 ^ 10 : Nat) = 1024 by rfl]
        omega
      have hM10 : (((eTop - exp + 1) <<< 10) ||| mant) &&& 0x3FF = mant := by
        rw [hCodeArith, show (0x3FF : Nat) = 2 ^ 10 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod,
            show (2 ^ 10 : Nat) = 1024 by rfl]
        omega
      have hSgnAnd : sign &&& 1 = sign := by
        rw [show (1 : Nat) = 2 ^ 1 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hsLt]
      have hEdp1Pos : (eTop - exp + 1 == 0) = false := beq_false_of_ne (by omega)
      have hEdp1Le12 : eTop - exp + 1 ≤ 12 := by omega
      have hExpVal : (eTop + 1 - (eTop - exp + 1)) + 0 = exp := by omega
      have hExpMod : exp &&& 0x1F = exp := by
        rw [show (0x1F : Nat) = 2 ^ 5 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod,
            Nat.mod_eq_of_lt (by omega : exp < 2 ^ 5)]
      unfold unpackFp16Subfmt19PrescaledLane
      simp only [hbEt0, hEdp1Val, hM10, hSgnAnd, hEdp1Pos, Bool.or_self, Bool.false_eq_true,
                 ↓reduceIte, hEdp1Le12, hNoPresc, hExpVal, hExpMod]
      have hPack := (packFloatBits_eq_shift_or 5 10 sign exp mant (by omega) hmLt).1
      rw [hRawRec] at hPack
      exact hPack.symm
  · -- `FP16` `sc_b` `-91` bias recovery
    intro eTop m23 hPos hLt255 hm23
    dsimp only []
    have hShl : ((eTop + 91) <<< 23) ||| m23 = (eTop + 91) * 8388608 + m23 := by
      have h := shiftLeft_or_eq_mul_add (eTop + 91) m23 23 hm23
      simpa [show (2 ^ 23 : Nat) = 8388608 by decide] using h
    have hScLt31 : ((eTop + 91) <<< 23) ||| m23 < 2147483648 := by rw [hShl]; omega
    have hScToNat : (BitVec.ofNat 32 (((eTop + 91) <<< 23) ||| m23)).toNat =
        (eTop + 91) * 8388608 + m23 := by
      rw [BitVec.toNat_ofNat, hShl, Nat.mod_eq_of_lt (by omega : (eTop + 91) * 8388608 + m23 < 2 ^ 32)]
    have hMaskNe : (BitVec.ofNat 32 (((eTop + 91) <<< 23) ||| m23) &&& 0x7FFFFFFF#32) ≠ 0#32 := by
      intro hEq0
      have hAndNat : (BitVec.ofNat 32 (((eTop + 91) <<< 23) ||| m23) &&& 0x7FFFFFFF#32).toNat = 0 :=
        congrArg BitVec.toNat hEq0
      rw [BitVec.toNat_and, hScToNat, show (0x7FFFFFFF#32 : BitVec 32).toNat = 2 ^ 31 - 1 by decide,
          Nat.and_two_pow_sub_one_eq_mod,
          Nat.mod_eq_of_lt (by rw [← hShl]; exact hScLt31)] at hAndNat
      omega
    have hShr23 : (BitVec.ofNat 32 (((eTop + 91) <<< 23) ||| m23) >>> 23) =
        BitVec.ofNat 32 (eTop + 91) := by
      apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, hScToNat,
          show (2 ^ 23 : Nat) = 8388608 by decide, BitVec.toNat_ofNat,
          Nat.mod_eq_of_lt (by omega : eTop + 91 < 2 ^ 32)]
      omega
    have hSub91 : BitVec.ofNat 32 (eTop + 91) - 91#32 = BitVec.ofNat 32 eTop := by
      apply BitVec.eq_of_toNat_eq
      simp only [BitVec.toNat_sub, BitVec.toNat_ofNat,
                 Nat.mod_eq_of_lt (by omega : eTop + 91 < 2 ^ 32),
                 Nat.mod_eq_of_lt (by omega : eTop < 2 ^ 32),
                 show (91 : Nat) % 2 ^ 32 = 91 by decide]
      omega
    have hSubEq : (BitVec.ofNat 32 (((eTop + 91) <<< 23) ||| m23) >>> 23) - 91#32 =
        BitVec.ofNat 32 eTop := by
      rw [hShr23, hSub91]
    have hbMask : ((BitVec.ofNat 32 (((eTop + 91) <<< 23) ||| m23) &&& 0x7FFFFFFF#32) == 0#32) = false :=
      beq_false_of_ne hMaskNe
    refine ⟨hMaskNe, hSubEq, ?_⟩
    unfold resolveFp16Subfmt19ETopFromF32Scale
    rw [hbMask]
    simpa using hSubEq
  · intro eTop hPos hLt255
    have hMaskNe : ((encodeF32ScalePow2Subfmt19 eTop) &&& 0x7FFFFFFF#32) ≠ 0#32 := by
      unfold encodeF32ScalePow2Subfmt19
      intro hEq0
      have hAndNat : (BitVec.ofNat 32 ((eTop + 91) <<< 23) &&& 0x7FFFFFFF#32).toNat = 0 :=
        congrArg BitVec.toNat hEq0
      rw [BitVec.toNat_and, BitVec.toNat_ofNat, Nat.shiftLeft_eq,
          show (2 ^ 23 : Nat) = 8388608 by decide,
          show (0x7FFFFFFF#32 : BitVec 32).toNat = 2 ^ 31 - 1 by decide,
          Nat.and_two_pow_sub_one_eq_mod,
          Nat.mod_eq_of_lt (by omega : (eTop + 91) * 8388608 < 2 ^ 32),
          Nat.mod_eq_of_lt (by omega : (eTop + 91) * 8388608 < 2 ^ 31)] at hAndNat
      omega
    have hShr23 : ((encodeF32ScalePow2Subfmt19 eTop) >>> 23) = BitVec.ofNat 32 (eTop + 91) := by
      unfold encodeF32ScalePow2Subfmt19
      apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, BitVec.toNat_ofNat, Nat.shiftLeft_eq,
          show (2 ^ 23 : Nat) = 8388608 by decide,
          Nat.mod_eq_of_lt (by omega : (eTop + 91) * 8388608 < 2 ^ 32),
          BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : eTop + 91 < 2 ^ 32)]
      omega
    have hSub91 : BitVec.ofNat 32 (eTop + 91) - 91#32 = BitVec.ofNat 32 eTop := by
      apply BitVec.eq_of_toNat_eq
      simp only [BitVec.toNat_sub, BitVec.toNat_ofNat,
                 Nat.mod_eq_of_lt (by omega : eTop + 91 < 2 ^ 32),
                 Nat.mod_eq_of_lt (by omega : eTop < 2 ^ 32),
                 show (91 : Nat) % 2 ^ 32 = 91 by decide]
      omega
    unfold resolveFp16Subfmt19ETopFromF32Scale
    rw [beq_false_of_ne hMaskNe]
    simpa [hShr23] using hSub91
  · intro effSub scaleFmt
    unfold dyadicNeedsTsPostscale21
    simp [Bool.and_eq_true, bne_iff_ne, and_assoc]
  · intro scaleFmt
    unfold dyadicNeedsTsPostscale21
    simp
  · intro eTop
    simp [dyadicRowPrescaled]

/-! ## 5. NaN-Safe `FP32 -> BF16` Round-to-Nearest-Even (`f32_bits_to_bf16_u16_rdna4`) -/

/-- Exact Lean `BitVec 32` formalization of `f32_bits_to_bf16_u16_rdna4` and
    `f32_bits_to_bf16_rne_int` (`vop3p_float_unpack.hpp:38-43`, `integer_float_bijections.hpp:572-576`). -/
def f32BitsToBf16U16Rdna4 (u : BitVec 32) : BitVec 32 :=
  let mag := u &&& 0x7FFFFFFF#32
  let nan16 := ((u >>> 16) ||| 0x0040#32) &&& 0xFFFF#32
  let rne16 := ((u + 0x7FFF#32 + ((u >>> 16) &&& 1#32)) >>> 16) &&& 0xFFFF#32
  if (0x7F800000#32).ult mag then nan16 else rne16

private theorem bv32_mag_split (u : BitVec 32) :
    (u &&& 0x7FFFFFFF#32).toNat = u.toNat % 2 ^ 31 ∧
    u.toNat = (u.toNat / 2 ^ 31) * 2 ^ 31 + (u &&& 0x7FFFFFFF#32).toNat ∧
    extractSign 8 23 u.toNat = u.toNat / 2 ^ 31 ∧
    extractExp 8 23 u.toNat = (u &&& 0x7FFFFFFF#32).toNat / 2 ^ 23 ∧
    extractMan 23 u.toNat = (u &&& 0x7FFFFFFF#32).toNat % 2 ^ 23 := by
  have hMag : (u &&& 0x7FFFFFFF#32).toNat = u.toNat % 2 ^ 31 := by
    rw [BitVec.toNat_and, show (0x7FFFFFFF#32 : BitVec 32).toNat = 2 ^ 31 - 1 by decide,
        Nat.and_two_pow_sub_one_eq_mod]
  have hSign : extractSign 8 23 u.toNat = u.toNat / 2 ^ 31 := by
    unfold extractSign
    rw [Nat.shiftRight_eq_div_pow, show (8 + 23 : Nat) = 31 by rfl,
        show (1 : Nat) = 2 ^ 1 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod]
    have hU := u.isLt
    rw [show (2 ^ 32 : Nat) = 2 * 2 ^ 31 by decide] at hU
    have hLt2 : u.toNat / 2 ^ 31 < 2 := by omega
    exact Nat.mod_eq_of_lt hLt2
  have hPow : (2 ^ 31 : Nat) = 2 ^ 8 * 2 ^ 23 := by decide
  have hEq : u.toNat = u.toNat % 2 ^ 31 + (u.toNat / 2 ^ 31 * 2 ^ 8) * 2 ^ 23 := by
    rw [Nat.mul_assoc, ← hPow, Nat.mul_comm (u.toNat / 2 ^ 31), Nat.add_comm, Nat.div_add_mod]
  have hExp : extractExp 8 23 u.toNat = (u &&& 0x7FFFFFFF#32).toNat / 2 ^ 23 := by
    unfold extractExp
    rw [hMag, Nat.shiftRight_eq_div_pow, show (2 ^ 8 - 1 : Nat) = 255 by rfl,
        show (255 : Nat) = 2 ^ 8 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod]
    have hDiv : u.toNat / 2 ^ 23 = (u.toNat % 2 ^ 31) / 2 ^ 23 + u.toNat / 2 ^ 31 * 2 ^ 8 := by
      conv => lhs; rw [hEq]
      exact Nat.add_mul_div_right _ _ (Nat.two_pow_pos 23)
    have hLt8 : (u.toNat % 2 ^ 31) / 2 ^ 23 < 2 ^ 8 := by
      have hM := Nat.mod_lt u.toNat (Nat.two_pow_pos 31)
      rw [hPow] at hM
      exact Nat.div_lt_of_lt_mul hM
    rw [hDiv, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hLt8]
  have hMan : extractMan 23 u.toNat = (u &&& 0x7FFFFFFF#32).toNat % 2 ^ 23 := by
    unfold extractMan
    rw [hMag, Nat.and_two_pow_sub_one_eq_mod]
    conv => lhs; rw [hEq]
    exact Nat.add_mul_mod_self_right _ _ _
  refine ⟨hMag, ?_, hSign, hExp, hMan⟩
  rw [hMag, Nat.mul_comm (u.toNat / 2 ^ 31)]
  exact (Nat.div_add_mod u.toNat (2 ^ 31)).symm

private theorem rdna4_f32_bits_to_bf16_finite_exact (u : BitVec 32)
    (hMagLe : (u &&& 0x7FFFFFFF#32).toNat ≤ 0x7F800000) :
    let mag := (u &&& 0x7FFFFFFF#32).toNat
    let sign := extractSign 8 23 u.toNat
    let out := f32BitsToBf16U16Rdna4 u
    u.toNat + 0x7FFF + ((u.toNat >>> 16) &&& 1) ≤ 0xFF807FFF ∧
    out.toNat < 65536 ∧
    out.toNat = fp32ToBf16RneBits u.toNat ∧
    (out.toNat : Int) = rneGridIndex 32768 (u.toNat : Int) ∧
    out.toNat = (sign <<< 15) ||| fp32ToBf16RneBits mag ∧
    out.toNat >>> 15 = sign ∧
    ((out.toNat &&& 0x7FFF : Nat) : Int) = rneGridIndex 32768 (mag : Int) ∧
    (let signedMag : Int := if sign == 1 then -(mag : Int) else (mag : Int)
     let signedOut : Int := if sign == 1 then -((out.toNat &&& 0x7FFF : Nat) : Int)
                            else ((out.toNat &&& 0x7FFF : Nat) : Int)
     signedOut = rneGridIndex 32768 signedMag) := by
  dsimp only []
  have hS := bv32_mag_split u
  rcases hS with ⟨_, hUDecomp, hSignEq, _, _⟩
  let mag := (u &&& 0x7FFFFFFF#32).toNat
  let sign := extractSign 8 23 u.toNat
  have hSignLt : sign < 2 := by
    have hU := u.isLt
    rw [show (2 ^ 32 : Nat) = 2 * 2 ^ 31 by decide] at hU
    have hDiv : u.toNat / 2 ^ 31 < 2 := by omega
    change extractSign 8 23 u.toNat < 2
    rw [hSignEq]; exact hDiv
  have hUltFalse : (0x7F800000#32).ult (u &&& 0x7FFFFFFF#32) = false := by
    change decide ((0x7F800000#32).toNat < mag) = false
    rw [show (0x7F800000#32 : BitVec 32).toNat = 0x7F800000 by decide]
    apply decide_eq_false; omega
  have hLsbEq : ((u >>> 16) &&& 1#32).toNat = (u.toNat >>> 16) &&& 1 := by
    rw [BitVec.toNat_and, BitVec.toNat_ushiftRight, show (1#32 : BitVec 32).toNat = 1 by decide]
  have hLsbVal : (u.toNat >>> 16) &&& 1 = (u.toNat / 65536) % 2 := by
    rw [Nat.shiftRight_eq_div_pow, show (1 : Nat) = 2 ^ 1 - 1 by rfl,
        Nat.and_two_pow_sub_one_eq_mod, show (2 ^ 16 : Nat) = 65536 by decide]
  have hMagLsbVal : (mag / 65536) % 2 = (u.toNat / 65536) % 2 := by
    have hPow31 : (2 ^ 31 : Nat) = 32768 * 65536 := by decide
    have hDiv : u.toNat / 65536 = (sign * 32768) + mag / 65536 := by
      have hEqU : u.toNat = mag + (sign * 32768) * 65536 := by
        have hU' : u.toNat = mag + sign * 2 ^ 31 := by
          dsimp [mag, sign]; rw [hSignEq, Nat.add_comm]; exact hUDecomp
        rw [hU', hPow31, Nat.mul_assoc]
      conv => lhs; rw [hEqU]
      rw [Nat.add_mul_div_right _ _ (by decide : 0 < 65536), Nat.add_comm]
    rw [hDiv, show (sign * 32768 : Nat) = (sign * 16384) * 2 by omega, Nat.mul_add_mod_self_right]
  have hNoOverflow : u.toNat + 0x7FFF + ((u.toNat >>> 16) &&& 1) ≤ 0xFF807FFF := by
    rw [hLsbVal, ← hMagLsbVal]
    have hUForm : u.toNat = sign * 2 ^ 31 + mag := by
      dsimp [sign, mag]; rw [hSignEq]; exact hUDecomp
    by_cases hInf : mag = 0x7F800000
    · have hMod0 : (0x7F800000 / 65536) % 2 = 0 := by decide
      rw [hUForm, hInf, hMod0]
      rcases (by omega : sign = 0 ∨ sign = 1) with hs0 | hs1
      · rw [hs0]; decide
      · rw [hs1]; decide
    · have hLt : mag ≤ 0x7F7FFFFF := by omega
      have hModLe : (mag / 65536) % 2 ≤ 1 := by
        have := Nat.mod_lt (mag / 65536) (by decide : 0 < 2); omega
      rw [hUForm]
      rcases (by omega : sign = 0 ∨ sign = 1) with hs0 | hs1
      · rw [hs0]; omega
      · rw [hs1]; omega
  have hLt32 : u.toNat + 0x7FFF + ((u.toNat >>> 16) &&& 1) < 4294967296 := by omega
  have hAddBv : (u + 0x7FFF#32 + ((u >>> 16) &&& 1#32)).toNat =
      u.toNat + 0x7FFF + ((u.toNat >>> 16) &&& 1) := by
    rw [BitVec.toNat_add, BitVec.toNat_add, BitVec.toNat_ofNat,
        show (0x7FFF : Nat) % 2 ^ 32 = 0x7FFF by decide, hLsbEq,
        Nat.mod_eq_of_lt (by omega : u.toNat + 0x7FFF < 2 ^ 32),
        Nat.mod_eq_of_lt hLt32]
  have hMagBound : fp32ToBf16RneBits mag ≤ 0x7F80 := by
    unfold fp32ToBf16RneBits
    rw [Nat.shiftRight_eq_div_pow, show (1 : Nat) = 2 ^ 1 - 1 by rfl,
        Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow,
        show (2 ^ 16 : Nat) = 65536 by decide]
    by_cases hInf : mag = 0x7F800000
    · rw [hInf]; decide
    · have hLt : mag ≤ 0x7F7FFFFF := by omega
      have hModLe : (mag / 65536) % 2 ≤ 1 := by
        have := Nat.mod_lt (mag / 65536) (by decide : 0 < 2); omega
      omega
  have hMagRneLt : fp32ToBf16RneBits mag < 2 ^ 15 :=
    Nat.lt_of_le_of_lt hMagBound (by decide)
  have hMagRneLt32768 : fp32ToBf16RneBits mag < 32768 :=
    Nat.lt_of_le_of_lt hMagBound (by decide)
  have hSplitRne : fp32ToBf16RneBits u.toNat = sign * 32768 + fp32ToBf16RneBits mag := by
    unfold fp32ToBf16RneBits
    rw [Nat.shiftRight_eq_div_pow, show (1 : Nat) = 2 ^ 1 - 1 by rfl,
        Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow,
        Nat.shiftRight_eq_div_pow, Nat.and_two_pow_sub_one_eq_mod,
        Nat.shiftRight_eq_div_pow, show (2 ^ 16 : Nat) = 65536 by decide, ← hMagLsbVal]
    have hEqU : u.toNat + 0x7FFF + (mag / 65536) % 2 =
        (mag + 0x7FFF + (mag / 65536) % 2) + (sign * 32768) * 65536 := by
      have hUForm : u.toNat = sign * 2 ^ 31 + mag := by
        dsimp [sign, mag]; rw [hSignEq]; exact hUDecomp
      rw [hUForm, show (2 ^ 31 : Nat) = 32768 * 65536 by decide]
      omega
    rw [hEqU, Nat.add_mul_div_right _ _ (by decide : 0 < 65536),
        show (2 ^ 1 : Nat) = 2 by rfl, Nat.add_comm]
  have hRneLt65536 : fp32ToBf16RneBits u.toNat < 65536 := by
    rw [hSplitRne]; omega
  have hOutEqRne : (f32BitsToBf16U16Rdna4 u).toNat = fp32ToBf16RneBits u.toNat := by
    unfold f32BitsToBf16U16Rdna4
    dsimp only []
    rw [hUltFalse]
    simp only [Bool.false_eq_true, ↓reduceIte]
    rw [BitVec.toNat_and, BitVec.toNat_ushiftRight, hAddBv,
        show (0xFFFF#32 : BitVec 32).toNat = 2 ^ 16 - 1 by decide,
        Nat.and_two_pow_sub_one_eq_mod]
    change fp32ToBf16RneBits u.toNat % 65536 = fp32ToBf16RneBits u.toNat
    exact Nat.mod_eq_of_lt hRneLt65536
  have hOutGrid : ((f32BitsToBf16U16Rdna4 u).toNat : Int) = rneGridIndex 32768 (u.toNat : Int) := by
    rw [hOutEqRne]
    exact fp32ToBf16RneBits_eq_rneGridIndex u.toNat
  have hOutSignMagOr : (f32BitsToBf16U16Rdna4 u).toNat = (sign <<< 15) ||| fp32ToBf16RneBits mag := by
    rw [hOutEqRne, hSplitRne]
    have hShift := shiftLeft_or_eq_mul_add sign (fp32ToBf16RneBits mag) 15 hMagRneLt
    rw [show (2 ^ 15 : Nat) = 32768 by decide] at hShift
    exact hShift.symm
  have hOutShr15 : (f32BitsToBf16U16Rdna4 u).toNat >>> 15 = sign := by
    rw [hOutEqRne, hSplitRne, Nat.shiftRight_eq_div_pow, show (2 ^ 15 : Nat) = 32768 by decide,
        Nat.add_comm, Nat.add_mul_div_right _ _ (by decide : 0 < 32768),
        Nat.div_eq_of_lt hMagRneLt32768, Nat.zero_add]
  have hOutAnd7FFF : (f32BitsToBf16U16Rdna4 u).toNat &&& 0x7FFF = fp32ToBf16RneBits mag := by
    rw [hOutEqRne, hSplitRne, show (0x7FFF : Nat) = 2 ^ 15 - 1 by decide,
        Nat.and_two_pow_sub_one_eq_mod, show (2 ^ 15 : Nat) = 32768 by decide,
        Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hMagRneLt32768]
  have hMagGrid : (((f32BitsToBf16U16Rdna4 u).toNat &&& 0x7FFF : Nat) : Int) =
      rneGridIndex 32768 (mag : Int) := by
    rw [hOutAnd7FFF]
    exact fp32ToBf16RneBits_eq_rneGridIndex mag
  have hSignedGrid :
      (if sign == 1 then -(((f32BitsToBf16U16Rdna4 u).toNat &&& 0x7FFF : Nat) : Int)
       else (((f32BitsToBf16U16Rdna4 u).toNat &&& 0x7FFF : Nat) : Int)) =
      rneGridIndex 32768 (if sign == 1 then -(mag : Int) else (mag : Int)) := by
    by_cases hs1 : sign = 1
    · simp only [hs1, beq_self_eq_true, ↓reduceIte]
      rw [hMagGrid, rneGridIndex_neg 32768 (mag : Int) (by decide)]
    · have hbS : (sign == 1) = false := beq_false_of_ne hs1
      simp only [hbS, Bool.false_eq_true, ↓reduceIte]
      exact hMagGrid
  exact ⟨hNoOverflow, by rw [hOutEqRne]; exact hRneLt65536, hOutEqRne, hOutGrid,
         hOutSignMagOr, hOutShr15, hMagGrid, hSignedGrid⟩

private theorem rdna4_f32_bits_to_bf16_nan_exact (u : BitVec 32)
    (hMagGt : 0x7F800000 < (u &&& 0x7FFFFFFF#32).toNat) :
    let out := f32BitsToBf16U16Rdna4 u
    out.toNat < 65536 ∧
    extractSign 8 7 out.toNat = extractSign 8 23 u.toNat ∧
    extractExp 8 7 out.toNat = 255 ∧
    extractMan 7 out.toNat = (0x40 ||| ((extractMan 23 u.toNat >>> 16) &&& 0x3F)) ∧
    64 ≤ extractMan 7 out.toNat ∧
    ((u.toNat >>> 22) &&& 1 = 1 → out.toNat = (u.toNat >>> 16) &&& 0xFFFF) := by
  dsimp only []
  have hS := bv32_mag_split u
  rcases hS with ⟨hMagEq, hUDecomp, hSignEq, hExpEq, hManEq⟩
  let mag := (u &&& 0x7FFFFFFF#32).toNat
  let sign := extractSign 8 23 u.toNat
  let mant23 := extractMan 23 u.toNat
  have hUltTrue : (0x7F800000#32).ult (u &&& 0x7FFFFFFF#32) = true := by
    change decide ((0x7F800000#32).toNat < mag) = true
    rw [show (0x7F800000#32 : BitVec 32).toNat = 0x7F800000 by decide]
    exact decide_eq_true hMagGt
  have hMagLt : mag < 2 ^ 31 := by
    change (u &&& 0x7FFFFFFF#32).toNat < 2 ^ 31
    rw [hMagEq]; exact Nat.mod_lt _ (Nat.two_pow_pos 31)
  have hSignLt : sign < 2 := by
    have hU := u.isLt
    rw [show (2 ^ 32 : Nat) = 2 * 2 ^ 31 by decide] at hU
    have hDiv : u.toNat / 2 ^ 31 < 2 := by omega
    change extractSign 8 23 u.toNat < 2
    rw [hSignEq]; exact hDiv
  have hManLt : mant23 < 2 ^ 23 := by
    change extractMan 23 u.toNat < 2 ^ 23
    rw [hManEq]; exact Nat.mod_lt _ (Nat.two_pow_pos 23)
  have hMagDecomp : mag = extractExp 8 23 u.toNat * 2 ^ 23 + mant23 := by
    change (u &&& 0x7FFFFFFF#32).toNat = extractExp 8 23 u.toNat * 2 ^ 23 + extractMan 23 u.toNat
    rw [hExpEq, hManEq, Nat.mul_comm ((u &&& 0x7FFFFFFF#32).toNat / 2 ^ 23)]
    exact (Nat.div_add_mod _ _).symm
  have hExp255 : extractExp 8 23 u.toNat = 255 := by
    have hExpLt : extractExp 8 23 u.toNat < 256 := by
      have hM := hMagLt
      rw [show (2 ^ 31 : Nat) = 256 * 2 ^ 23 by decide] at hM
      rw [hExpEq]
      exact Nat.div_lt_of_lt_mul hM
    have hBase : (0x7F800000 : Nat) = 255 * 2 ^ 23 := by decide
    omega
  have hUShr16 : u.toNat / 65536 = sign * 32768 + 255 * 128 + (mant23 / 65536) := by
    have hDecomp : mag = 255 * 2 ^ 23 + mant23 := by
      rw [← hExp255]; exact hMagDecomp
    have hUForm : u.toNat = sign * 2 ^ 31 + mag := by
      dsimp [sign, mag]; rw [hSignEq]; exact hUDecomp
    rw [hUForm, hDecomp, show (2 ^ 31 : Nat) = 32768 * 65536 by decide,
        show (2 ^ 23 : Nat) = 128 * 65536 by decide]
    omega
  have hMantHiLt : mant23 / 65536 < 128 := by
    have : (2 ^ 23 : Nat) = 128 * 65536 := by decide
    omega
  have hOutNat : (f32BitsToBf16U16Rdna4 u).toNat = ((u.toNat / 65536) ||| 0x0040) := by
    unfold f32BitsToBf16U16Rdna4
    dsimp only []
    rw [hUltTrue]
    simp only [↓reduceIte]
    rw [BitVec.toNat_and, BitVec.toNat_or, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow,
        show (2 ^ 16 : Nat) = 65536 by decide,
        show (0x0040#32 : BitVec 32).toNat = 0x0040 by decide,
        show (0xFFFF#32 : BitVec 32).toNat = 2 ^ 16 - 1 by decide,
        Nat.and_two_pow_sub_one_eq_mod]
    have hLt65536 : ((u.toNat / 65536) ||| 0x0040) < 65536 := by
      rw [show (65536 : Nat) = 2 ^ 16 by decide]
      apply Nat.or_lt_two_pow
      · have := u.isLt; rw [show (2 ^ 32 : Nat) = 65536 * 2 ^ 16 by decide] at this; omega
      · decide
    exact Nat.mod_eq_of_lt hLt65536
  have hMantOr : ((mant23 / 65536) ||| 0x40) = (0x40 ||| ((mant23 >>> 16) &&& 0x3F)) := by
    rw [Nat.shiftRight_eq_div_pow, show (2 ^ 16 : Nat) = 65536 by decide,
        show (0x3F : Nat) = 2 ^ 6 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_or, Nat.testBit_or]
    by_cases hi6 : i = 6
    · subst hi6
      rw [show (0x40 : Nat).testBit 6 = true by decide, Bool.or_true, Bool.true_or]
    · by_cases hi7 : i < 7
      · have hiLt6 : i < 6 := by omega
        have hMod : ((mant23 / 65536) % 64).testBit i = (mant23 / 65536).testBit i := by
          have ht := Nat.testBit_mod_two_pow (mant23 / 65536) 6 i
          simpa [hiLt6, show (2 ^ 6 : Nat) = 64 by decide] using ht
        rw [hMod, Bool.or_comm]
      · have h64 : (0x40 : Nat).testBit i = false :=
          Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by decide : 0x40 < 2 ^ 7)
            (Nat.pow_le_pow_right (by omega : 0 < 2) (by omega)))
        have hM1Lt : mant23 / 65536 < 2 ^ 7 := by
          rw [← show (128 : Nat) = 2 ^ 7 by decide]; exact hMantHiLt
        have hM1 : (mant23 / 65536).testBit i = false :=
          Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hM1Lt
            (Nat.pow_le_pow_right (by omega : 0 < 2) (by omega)))
        have hM2Lt : (mant23 / 65536) % 64 < 2 ^ 7 :=
          Nat.lt_of_lt_of_le (Nat.mod_lt _ (by decide : 0 < 64)) (by decide : 64 ≤ 2 ^ 7)
        have hM2 : ((mant23 / 65536) % 64).testBit i = false :=
          Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hM2Lt
            (Nat.pow_le_pow_right (by omega : 0 < 2) (by omega)))
        simp [h64, hM1, hM2]
  have hMantOrLt : (0x40 ||| ((mant23 >>> 16) &&& 0x3F)) < 128 := by
    rw [← hMantOr, show (128 : Nat) = 2 ^ 7 by decide]
    exact Nat.or_lt_two_pow (by rw [← show (128 : Nat) = 2 ^ 7 by decide]; exact hMantHiLt) (by decide)
  have hOutPack : (f32BitsToBf16U16Rdna4 u).toNat =
      packFloatBits 8 7 sign 255 (0x40 ||| ((mant23 >>> 16) &&& 0x3F)) := by
    rw [hOutNat, hUShr16, ← hMantOr]
    have hPack := (packFloatBits_eq_shift_or 8 7 sign 255 ((mant23 / 65536) ||| 0x40)
      (by omega) (by rw [hMantOr]; exact hMantOrLt)).2
    rw [hPack]
    have hDecomp128 : sign * 32768 + 255 * 128 + mant23 / 65536 =
        (sign * 256 + 255) * 128 + (mant23 / 65536) := by omega
    rw [hDecomp128]
    have hL1 : ((sign * 256 + 255) * 128 + mant23 / 65536) ||| 0x40 =
        ((sign * 256 + 255) <<< 7 ||| (mant23 / 65536)) ||| 0x40 := by
      rw [shiftLeft_or_eq_mul_add _ _ 7 hMantHiLt]
    have hAssoc : (((sign * 256 + 255) <<< 7 ||| (mant23 / 65536)) ||| 0x40) =
        ((sign * 256 + 255) <<< 7) ||| ((mant23 / 65536) ||| 0x40) := by
      apply Nat.eq_of_testBit_eq; intro i; simp [Nat.testBit_or, Bool.or_assoc]
    rw [hL1, hAssoc, shiftLeft_or_eq_mul_add _ _ 7 (by rw [hMantOr]; exact hMantOrLt)]
  have hOutBij := (packFloatBits_extract_bijection 8 7).2 sign 255
    (0x40 ||| ((mant23 >>> 16) &&& 0x3F)) hSignLt (by omega) hMantOrLt
  dsimp only [] at hOutBij
  have hOutLt : (f32BitsToBf16U16Rdna4 u).toNat < 65536 := by
    rw [hOutPack, ← show 2 ^ (1 + 8 + 7) = 65536 by decide]
    exact hOutBij.1
  have hGe64 : 64 ≤ extractMan 7 (f32BitsToBf16U16Rdna4 u).toNat := by
    rw [hOutPack, hOutBij.2.2.2]
    have hTest6 : (0x40 ||| ((mant23 >>> 16) &&& 0x3F)).testBit 6 = true := by
      rw [Nat.testBit_or, show (0x40 : Nat).testBit 6 = true by decide, Bool.true_or]
    by_cases hGe : 64 ≤ (0x40 ||| ((mant23 >>> 16) &&& 0x3F))
    · exact hGe
    · exfalso
      have hLt26 : (0x40 ||| ((mant23 >>> 16) &&& 0x3F)) < 2 ^ 6 := by
        have h64 : (2 ^ 6 : Nat) = 64 := by decide
        omega
      have hFalse := Nat.testBit_lt_two_pow hLt26
      rw [hTest6] at hFalse
      exact Bool.false_ne_true hFalse.symm
  refine ⟨hOutLt, ?_, ?_, ?_, hGe64, ?_⟩
  · rw [hOutPack, hOutBij.2.1]
  · rw [hOutPack, hOutBij.2.2.1]
  · rw [hOutPack, hOutBij.2.2.2]
  · intro hQuietBit
    rw [hOutNat]
    have hTest6 : (u.toNat / 65536).testBit 6 = true := by
      have hEq22 : (u.toNat >>> 22) &&& 1 = ((u.toNat / 65536) >>> 6) &&& 1 := by
        rw [Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow,
            show (2 ^ 22 : Nat) = 65536 * 2 ^ 6 by decide, ← Nat.div_div_eq_div_mul]
      rw [hEq22, Nat.shiftRight_eq_div_pow, show (1 : Nat) = 2 ^ 1 - 1 by rfl,
          Nat.and_two_pow_sub_one_eq_mod] at hQuietBit
      have ht := Nat.testBit_mod_two_pow ((u.toNat / 65536) / 2 ^ 6) 1 0
      rw [hQuietBit, show Nat.testBit 1 0 = true by decide,
          show decide (0 < 1) = true by decide, Bool.true_and] at ht
      have hAdd : (6 : Nat) = 0 + 6 := rfl
      rw [hAdd, Nat.testBit_add]
      exact ht.symm
    have hOrNoOp : (u.toNat / 65536) ||| 0x0040 = u.toNat / 65536 := by
      apply Nat.eq_of_testBit_eq
      intro i
      rw [Nat.testBit_or]
      by_cases hi6 : i = 6
      · subst hi6; rw [hTest6]; rfl
      · have h64 : (0x0040 : Nat).testBit i = false := by
          by_cases hiLt : i < 7
          · have : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 := by omega
            rcases this with rfl | rfl | rfl | rfl | rfl | rfl <;> decide
          · exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by decide : 0x0040 < 2 ^ 7)
              (Nat.pow_le_pow_right (by omega : 0 < 2) (by omega : 7 ≤ i)))
        rw [h64, Bool.or_false]
    rw [hOrNoOp, Nat.shiftRight_eq_div_pow, show (0xFFFF : Nat) = 2 ^ 16 - 1 by decide,
        Nat.and_two_pow_sub_one_eq_mod, show (2 ^ 16 : Nat) = 65536 by decide,
        Nat.mod_eq_of_lt (by have := u.isLt; omega)]

/-- **Primary Theorem 4 (`rdna4_f32_bits_to_bf16_rne_exact`):**
    Complete full-domain `BitVec 32` (`2^32` inputs) verification of `f32_bits_to_bf16_u16_rdna4`:
    1. **IEEE-754 `FP32` `NaN` Equivalence:** `(u &&& 0x7FFFFFFF#32) > 0x7F800000` holds if and
       only if `extractExp 8 23 u.toNat = 255 ∧ extractMan 23 u.toNat ≠ 0`.
    2. **All Finite `FP32` & `±Inf` Bit Patterns (`mag <= 0x7F800000`):**
       Zero 32-bit overflow, exact match with `fp32ToBf16RneBits u.toNat` and `rneGridIndex 32768`,
       exact sign-magnitude separation and signed grid antisymmetry `rneGridIndex 32768 signedMag`.
    3. **Boundary & Tie Witnesses (`+0.0`, `-0.0`, `±Inf`, `±FLT_MAX`, even/odd midpoint ties).**
    4. **All `NaN` Bit Patterns (`mag > 0x7F800000`):**
       Preserves sign, forces exponent `255` and quiet `NaN` bit `0x40`, preserves payload bits
       `[21:16]`, and preserves every quiet `NaN` (`bit 22 == 1`) upper `16` bits verbatim. -/
theorem rdna4_f32_bits_to_bf16_rne_exact :
    -- (1) Exact equivalence between `(u &&& 0x7FFFFFFF) > 0x7F800000` and IEEE-754 `FP32` `NaN`
    (∀ u : BitVec 32,
      (0x7F800000 < (u &&& 0x7FFFFFFF#32).toNat) ↔
        (extractExp 8 23 u.toNat = 255 ∧ extractMan 23 u.toNat ≠ 0)) ∧
    -- (2) Finite `FP32` + `±Inf` exact `RNE` equivalence (`fp32ToBf16RneBits` & `rneGridIndex`)
    (∀ u : BitVec 32,
      (u &&& 0x7FFFFFFF#32).toNat ≤ 0x7F800000 →
      let mag := (u &&& 0x7FFFFFFF#32).toNat
      let sign := extractSign 8 23 u.toNat
      let out := f32BitsToBf16U16Rdna4 u
      u.toNat + 0x7FFF + ((u.toNat >>> 16) &&& 1) ≤ 0xFF807FFF ∧
      out.toNat < 65536 ∧
      out.toNat = fp32ToBf16RneBits u.toNat ∧
      (out.toNat : Int) = rneGridIndex 32768 (u.toNat : Int) ∧
      out.toNat = (sign <<< 15) ||| fp32ToBf16RneBits mag ∧
      out.toNat >>> 15 = sign ∧
      ((out.toNat &&& 0x7FFF : Nat) : Int) = rneGridIndex 32768 (mag : Int) ∧
      (let signedMag : Int := if sign == 1 then -(mag : Int) else (mag : Int)
       let signedOut : Int := if sign == 1 then -((out.toNat &&& 0x7FFF : Nat) : Int)
                              else ((out.toNat &&& 0x7FFF : Nat) : Int)
       signedOut = rneGridIndex 32768 signedMag)) ∧
    -- (3) Boundary & midpoint tie witnesses (`+0.0`, `-0.0`, `±Inf`, `±FLT_MAX`, even/odd ties)
    (f32BitsToBf16U16Rdna4 0x00000000#32 = 0x0000#32 ∧
     f32BitsToBf16U16Rdna4 0x80000000#32 = 0x8000#32 ∧
     f32BitsToBf16U16Rdna4 0x7F800000#32 = 0x7F80#32 ∧
     f32BitsToBf16U16Rdna4 0xFF800000#32 = 0xFF80#32 ∧
     f32BitsToBf16U16Rdna4 0x7F7FFFFF#32 = 0x7F80#32 ∧
     f32BitsToBf16U16Rdna4 0xFF7FFFFF#32 = 0xFF80#32 ∧
     f32BitsToBf16U16Rdna4 0x3F808000#32 = 0x3F80#32 ∧
     f32BitsToBf16U16Rdna4 0x3F818000#32 = 0x3F82#32 ∧
     f32BitsToBf16U16Rdna4 0xBF808000#32 = 0xBF80#32 ∧
     f32BitsToBf16U16Rdna4 0xBF818000#32 = 0xBF82#32) ∧
    -- (4) `NaN` quietening (`0x0040`) & exact `qNaN` payload preservation (`mag > 0x7F800000`)
    (∀ u : BitVec 32,
      0x7F800000 < (u &&& 0x7FFFFFFF#32).toNat →
      let out := f32BitsToBf16U16Rdna4 u
      out.toNat < 65536 ∧
      extractSign 8 7 out.toNat = extractSign 8 23 u.toNat ∧
      extractExp 8 7 out.toNat = 255 ∧
      extractMan 7 out.toNat = (0x40 ||| ((extractMan 23 u.toNat >>> 16) &&& 0x3F)) ∧
      64 ≤ extractMan 7 out.toNat ∧
      ((u.toNat >>> 22) &&& 1 = 1 → out.toNat = (u.toNat >>> 16) &&& 0xFFFF)) := by
  refine ⟨?_, rdna4_f32_bits_to_bf16_finite_exact, by decide, rdna4_f32_bits_to_bf16_nan_exact⟩
  intro u
  rcases bv32_mag_split u with ⟨hMag, _, _, hExp, hMan⟩
  have hMagLt : (u &&& 0x7FFFFFFF#32).toNat < 2 ^ 31 := by
    rw [hMag]; exact Nat.mod_lt _ (Nat.two_pow_pos 31)
  have hDecomp : (u &&& 0x7FFFFFFF#32).toNat =
      extractExp 8 23 u.toNat * 2 ^ 23 + extractMan 23 u.toNat := by
    rw [hExp, hMan, Nat.mul_comm ((u &&& 0x7FFFFFFF#32).toNat / 2 ^ 23)]
    exact (Nat.div_add_mod _ _).symm
  have hExpLt : extractExp 8 23 u.toNat < 256 := by
    rw [show (2 ^ 31 : Nat) = 256 * 2 ^ 23 by decide] at hMagLt
    rw [hExp]
    exact Nat.div_lt_of_lt_mul hMagLt
  have hManLt : extractMan 23 u.toNat < 2 ^ 23 := by
    rw [hMan]; exact Nat.mod_lt _ (Nat.two_pow_pos 23)
  have hBase : (0x7F800000 : Nat) = 255 * 2 ^ 23 := by decide
  rw [hDecomp, hBase]
  constructor
  · intro hGt
    have hExp255 : extractExp 8 23 u.toNat = 255 := by omega
    have hManNe : extractMan 23 u.toNat ≠ 0 := by rw [hExp255] at hGt; omega
    exact ⟨hExp255, hManNe⟩
  · rintro ⟨hExp255, hManNe⟩
    rw [hExp255]; omega

end LosslessSparseInt4.Rdna4PackedFloatUnpack

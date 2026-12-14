/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  LosslessSparseInt4.UniversalBf16DisjointTwoPlaneFormat
  ======================================================
  Pure `Init`-only Lean `4.35.0` formalization of the model- and GPU-agnostic
  **Universal Disjoint Two-Plane `BF16` Format (`BF16 two-plane(pm)`)**, covering all
  known `BF16` tensor types, arbitrary unaligned dimensions, `0.0`-ULP bit-exact
  round-trip across all `65,536` `BF16` bit patterns and all `0 <= eTop <= 254`
  anchors, strict `> 24%` disk-size reduction guarantees (including escapes,
  row offsets, headers, and passthrough tensors), and formal closures for all
  mathematical gaps identified in the audit of the existing `500`-theorem suite.

  Primary Theorems Exported (`6` Primary + Supporting Lemmas):
    1. `bf16_two_plane_full_65536_bijection_and_all_etop_dyadic_exact`
    2. `bf16_two_plane_unified_draft_sint8_and_bit_level_holder_funnel_exact`
    3. `bf16_two_plane_all_tensor_roles_and_unaligned_tiling_bijection_exact`
    4. `bf16_two_plane_strict_over_24pct_disk_reduction_and_passthrough_exact`
    5. `audit_closures_non_tautological_2of4_and_nonfinite_or_lattice_exact`
    6. `sticky_i64_bounded_span_order_independence_and_carry_drift_exact`

  Used by:
    - `LosslessSparseInt4.UniversalVulkanRuntimeComplexity`
    - `LosslessSparseInt4`
    - `LosslessSparseInt4.AxiomAudit`

  Calls:
    - `LosslessSparseInt4.DyadicOctaveBijection`
    - `LosslessSparseInt4.Sparse2of4AndCoalescing`
    - `LosslessSparseInt4.ExactFunnelAndDirectLayout`
    - `LosslessSparseInt4.DirectMatrixCoreAndSuperacc`
    - `LosslessSparseInt4.Rdna4ConvIm2colEquivalence`
    - `LosslessSparseInt4.VulkanPortableRuntime`
-/

import LosslessSparseInt4.DyadicOctaveBijection
import LosslessSparseInt4.Sparse2of4AndCoalescing
import LosslessSparseInt4.ExactFunnelAndDirectLayout
import LosslessSparseInt4.DirectMatrixCoreAndSuperacc
import LosslessSparseInt4.Rdna4ConvIm2colEquivalence
import LosslessSparseInt4.VulkanPortableRuntime

namespace LosslessSparseInt4.UniversalBf16DisjointTwoPlaneFormat

open LosslessSparseInt4
open LosslessSparseInt4.VulkanPortableRuntime

/-! ## 1. Exact `2^-141` `BF16` Dyadic Units & Universal Disjoint Two-Plane `BF16 two-plane(pm)` Bijection -/

/-- Exact signed integer representation of any finite `BF16` halfword `raw16 < 65536` in uniform
    `2^-141` units (`value = bf16UnitsAtNeg141 raw16 * 2^-141`).
    Unlike `2^-134` units, `2^-141` cleanly absorbs `zDense * 2^eTop` across ALL `0 <= eTop <= 254`
    without any `eTop >= 8` restriction (`Gap 2` closure). -/
def bf16UnitsAtNeg141 (raw16 : Nat) : Int :=
  let sign := (raw16 / 32768) % 2
  let exp8 := (raw16 / 128) % 256
  let mant7 := raw16 % 128
  let mag : Nat :=
    if exp8 == 0 then mant7 * 256
    else (128 + mant7) * (2 ^ (exp8 + 7))
  if sign == 1 then -(mag : Int) else (mag : Int)

/-- Encoded `BF16 two-plane(pm)` lane record for a single `BF16` weight under anchor `eTop <= 254`
    and top-mantissa split parameter `pm <= 4` (`Plane-A` holds `4 + pm` bits: `sde4` + `mHi`;
    `Plane-B` holds the disjoint `7 - pm` bits: `mLo`; Row-CSR escape holds `escRaw16`). -/
structure Bf16TwoPlaneLane where
  sde4      : Nat
  mHi       : Nat
  mLo       : Nat
  hasEscape : Bool
  escRaw16  : Nat
  deriving DecidableEq, Repr

/-- In-window normal predicate for `BF16 two-plane`: `1 <= exp8 < 255`, `exp8 <= eTop`,
    `eTop - exp8 <= 7`, excluding the single sentinel pattern `(sign = 0, de = 7, mant7 = 0)`. -/
def bf16TwoPlaneIsInWindow (eTop raw16 : Nat) : Bool :=
  let sign  := (raw16 / 32768) % 2
  let exp8  := (raw16 / 128) % 256
  let mant7 := raw16 % 128
  decide (1 ≤ eTop ∧ 1 ≤ exp8 ∧ exp8 < 255 ∧ exp8 ≤ eTop ∧ eTop - exp8 ≤ 7 ∧
    ¬(sign = 0 ∧ eTop - exp8 = 7 ∧ mant7 = 0))

/-- Lossless encoder for `BF16 two-plane(pm)` across all `65,536` `BF16` bit patterns and all
    `0 <= eTop <= 254`. `+0.0` (`raw16 = 0`) maps to sentinel `(sde4 = 7, mHi = 0, mLo = 0)`
    with `hasEscape = false` (`0` CSR bytes); out-of-window weights, subnormals, `-0.0`,
    `±Inf`, `NaN`, and the single colliding normal map to the same sentinel with `hasEscape = true`. -/
def encodeBf16TwoPlane (pm eTop raw16 : Nat) : Bf16TwoPlaneLane :=
  if raw16 == 0 then
    ⟨7, 0, 0, false, 0⟩
  else if bf16TwoPlaneIsInWindow eTop raw16 then
    let sign  := (raw16 / 32768) % 2
    let exp8  := (raw16 / 128) % 256
    let mant7 := raw16 % 128
    let de    := eTop - exp8
    let sde4  := sign * 8 + de
    let mHi   := mant7 / (2 ^ (7 - pm))
    let mLo   := mant7 % (2 ^ (7 - pm))
    ⟨sde4, mHi, mLo, false, 0⟩
  else
    ⟨7, 0, 0, true, raw16⟩

/-- Reconstruct exact `7`-bit mantissa from disjoint `Plane-A` `mHi` (`pm` bits) and
    `Plane-B` `mLo` (`7 - pm` bits). -/
def bf16TwoPlaneReconstructMant7 (pm mHi mLo : Nat) : Nat :=
  mHi * (2 ^ (7 - pm)) + mLo

/-- Exact `O(1)` `BF16` `raw16` bit-pattern decoder for `BF16 two-plane(pm)` (`0` `findMSB`,
    `0` variable-width bitstreams). -/
def decodeBf16TwoPlaneRaw16 (pm eTop : Nat) (c : Bf16TwoPlaneLane) : Nat :=
  if c.hasEscape then
    c.escRaw16
  else
    let mant7 := bf16TwoPlaneReconstructMant7 pm c.mHi c.mLo
    if eTop == 0 || (c.sde4 == 7 && mant7 == 0) then
      0
    else
      let sign := (c.sde4 / 8) % 2
      let de   := c.sde4 % 8
      let exp8 := eTop - de
      sign * 32768 + exp8 * 128 + mant7

/-- Exact aligned integer weight `zDense ∈ [-32640, +32640]` decoded purely from `Plane-A + Plane-B`
    (independent of `eTop`), mapping sentinel `(sde4 = 7, mant7 = 0)` to `0`. -/
def decodeBf16TwoPlaneZDense (pm sde4 mHi mLo : Nat) : Int :=
  let mant7 := bf16TwoPlaneReconstructMant7 pm mHi mLo
  if sde4 == 7 && mant7 == 0 then
    0
  else
    let sign := (sde4 / 8) % 2
    let de   := sde4 % 8
    let mag  := (128 + mant7) * (2 ^ (7 - de))
    if sign == 1 then -(mag : Int) else (mag : Int)

/-- Two-limb `SINT8` (`wHi ∈ [-128, 127]`) + `UINT8` (`wLo ∈ [0, 255]`) exact split of `zDense`. -/
def bf16TwoPlaneSplitWHi (z : Int) : Int := z / 256
def bf16TwoPlaneSplitWLo (z : Int) : Int := z % 256

/-- `Plane-A` byte footprint per `[16 x 64]` tile (`1,024` weights) including `16 B` `EXP8_16`. -/
def bf16TwoPlanePlaneABytes (pm : Nat) : Nat := (1024 * (4 + pm)) / 8 + 16

/-- `Plane-B` byte footprint per `[16 x 64]` tile (`1,024` weights), `100%` disjoint from `Plane-A`. -/
def bf16TwoPlanePlaneBBytes (pm : Nat) : Nat := (1024 * (7 - pm)) / 8

/-- Exact `6+5` (`pm = 2`) power-of-two sub-word plane split of `mant7`:
    `mHi2 = mant7 / 32` (`2` bits), `mMid1 = (mant7 / 16) % 2` (`1` bit), `mLo4 = mant7 % 16` (`4` bits). -/
def packMant6p5 (mant7 : Nat) : Nat × Nat × Nat :=
  (mant7 / 32, (mant7 / 16) % 2, mant7 % 16)

def unpackMant6p5 (mHi2 mMid1 mLo4 : Nat) : Nat :=
  (mHi2 <<< 5) ||| (mMid1 <<< 4) ||| mLo4

/-- Exact `5+6` (`pm = 1`) power-of-two sub-word plane split of `mant7`:
    `mHi1 = mant7 / 64` (`1` bit), `mMid2 = (mant7 / 16) % 4` (`2` bits), `mLo4 = mant7 % 16` (`4` bits). -/
def packMant5p6 (mant7 : Nat) : Nat × Nat × Nat :=
  (mant7 / 64, (mant7 / 16) % 4, mant7 % 16)

def unpackMant5p6 (mHi1 mMid2 mLo4 : Nat) : Nat :=
  (mHi1 <<< 6) ||| (mMid2 <<< 4) ||| mLo4

/-- Supporting lemma: exact `2^k` shift-or composition for `6+5` and `5+6` sub-word mantissa planes. -/
theorem bf16_two_plane_subword_mant7_pack_unpack_exact :
    (∀ mant7 : Nat, mant7 < 128 →
      let (mHi2, mMid1, mLo4) := packMant6p5 mant7
      mHi2 < 4 ∧ mMid1 < 2 ∧ mLo4 < 16 ∧
      unpackMant6p5 mHi2 mMid1 mLo4 = mant7 ∧
      bf16TwoPlaneReconstructMant7 2 mHi2 (mMid1 * 16 + mLo4) = mant7) ∧
    (∀ mant7 : Nat, mant7 < 128 →
      let (mHi1, mMid2, mLo4) := packMant5p6 mant7
      mHi1 < 2 ∧ mMid2 < 4 ∧ mLo4 < 16 ∧
      unpackMant5p6 mHi1 mMid2 mLo4 = mant7 ∧
      bf16TwoPlaneReconstructMant7 1 mHi1 (mMid2 * 16 + mLo4) = mant7) := by
  constructor
  · intro mant7 hM
    dsimp only [packMant6p5, unpackMant6p5, bf16TwoPlaneReconstructMant7]
    have h1 : mant7 / 32 < 4 := by omega
    have h2 : (mant7 / 16) % 2 < 2 := by omega
    have h3 : mant7 % 16 < 16 := by omega
    refine ⟨h1, h2, h3, ?_, by omega⟩
    have hShift5 : (mant7 / 32) <<< 5 = (mant7 / 32) * 32 := Nat.shiftLeft_eq _ 5
    have hShift4 : ((mant7 / 16) % 2) <<< 4 = ((mant7 / 16) % 2) * 16 := Nat.shiftLeft_eq _ 4
    have hOr1 : ((mant7 / 32) <<< 5) ||| (((mant7 / 16) % 2) <<< 4) =
        ((mant7 / 32) * 2 + (mant7 / 16) % 2) <<< 4 := by
      have hTop : (mant7 / 32) <<< 5 = ((mant7 / 32) * 2) <<< 4 := by
        rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq]; omega
      rw [hTop]
      have hDist : (((mant7 / 32) * 2) <<< 4) ||| (((mant7 / 16) % 2) <<< 4) =
          (((mant7 / 32) * 2) ||| ((mant7 / 16) % 2)) <<< 4 := by
        apply Nat.eq_of_testBit_eq
        intro i
        simp only [Nat.testBit_or, Nat.testBit_shiftLeft]
        by_cases hi : i ≥ 4 <;> simp [hi]
      rw [hDist]
      have hTwo : ((mant7 / 32) * 2) ||| ((mant7 / 16) % 2) = (mant7 / 32) * 2 + (mant7 / 16) % 2 := by
        have hEq : (mant7 / 32) * 2 = (mant7 / 32) <<< 1 := (Nat.shiftLeft_eq _ 1).symm
        rw [hEq, shiftLeft_or_eq_mul_add _ _ 1 (by omega), ← hEq]
      rw [hTwo]
    rw [hOr1, shiftLeft_or_eq_mul_add _ _ 4 h3]
    omega
  · intro mant7 hM
    dsimp only [packMant5p6, unpackMant5p6, bf16TwoPlaneReconstructMant7]
    have h1 : mant7 / 64 < 2 := by omega
    have h2 : (mant7 / 16) % 4 < 4 := by omega
    have h3 : mant7 % 16 < 16 := by omega
    refine ⟨h1, h2, h3, ?_, by omega⟩
    have hOr1 : ((mant7 / 64) <<< 6) ||| (((mant7 / 16) % 4) <<< 4) =
        ((mant7 / 64) * 4 + (mant7 / 16) % 4) <<< 4 := by
      have hTop : (mant7 / 64) <<< 6 = ((mant7 / 64) * 4) <<< 4 := by
        rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq]; omega
      rw [hTop]
      have hDist : (((mant7 / 64) * 4) <<< 4) ||| (((mant7 / 16) % 4) <<< 4) =
          (((mant7 / 64) * 4) ||| ((mant7 / 16) % 4)) <<< 4 := by
        apply Nat.eq_of_testBit_eq
        intro i
        simp only [Nat.testBit_or, Nat.testBit_shiftLeft]
        by_cases hi : i ≥ 4 <;> simp [hi]
      rw [hDist]
      have hFour : ((mant7 / 64) * 4) ||| ((mant7 / 16) % 4) = (mant7 / 64) * 4 + (mant7 / 16) % 4 := by
        have hEq : (mant7 / 64) * 4 = (mant7 / 64) <<< 2 := (Nat.shiftLeft_eq _ 2).symm
        rw [hEq, shiftLeft_or_eq_mul_add _ _ 2 (by omega), ← hEq]
      rw [hFour]
    rw [hOr1, shiftLeft_or_eq_mul_add _ _ 4 h3]
    omega

/-- Supporting lemma: exact `2`-limb `SINT8 + UINT8` split for any `z ∈ [-32640, 32640]`. -/
theorem bf16_two_plane_two_limb_split_exact (z : Int) (hLo : -32640 ≤ z) (hHi : z ≤ 32640) :
    -128 ≤ bf16TwoPlaneSplitWHi z ∧ bf16TwoPlaneSplitWHi z ≤ 127 ∧
    0 ≤ bf16TwoPlaneSplitWLo z ∧ bf16TwoPlaneSplitWLo z ≤ 255 ∧
    256 * bf16TwoPlaneSplitWHi z + bf16TwoPlaneSplitWLo z = z := by
  unfold bf16TwoPlaneSplitWHi bf16TwoPlaneSplitWLo
  omega

/-- **Primary Theorem 1 (`bf16_two_plane_full_65536_bijection_and_all_etop_dyadic_exact`):**
    Certifies the complete pure format bijection of `BF16 two-plane(pm)` for all `pm <= 4`:
    1. **Zero-Duplication Bit & Byte Invariance:** `(4 + pm) + (7 - pm) = 11` bits/wt and
       `Plane-A + Plane-B = 1,424 B < 2,048 B` for every `pm ∈ [0..4]`, with concrete
       `6+5` (`784 B + 640 B = 1,424 B`) and `5+6` (`656 B + 768 B = 1,424 B`) sub-word packings.
    2. **Full `65,536`-Pattern `0.0`-ULP Round-Trip Across ALL `0 <= eTop <= 254`:**
       Every `raw16 < 65536` (`±0.0`, all subnormals, all normals, `±Inf`, all `NaN`s)
       decodes bit-identically with `0` `findMSB` and `0` CSR overhead on `+0.0`.
    3. **Universal All-`eTop` (`0 <= eTop <= 254`) Dyadic Value Conservation (`Gap 2` Closure):**
       For EVERY `0 <= eTop <= 254` (including `1 <= eTop <= 7` left unproved in prior modules!)
       and EVERY finite `raw16`, `zDense * 2^eTop + escUnits = bf16UnitsAtNeg141 raw16`,
       with `zDense ∈ [-32640, +32640]` admitting exact `2`-limb `SINT8 + UINT8` splitting. -/
theorem bf16_two_plane_full_65536_bijection_and_all_etop_dyadic_exact :
    -- (1) Disjoint bit-plane partition & exact byte budgets across all pm <= 4
    ((∀ pm : Nat, pm ≤ 4 →
        (4 + pm) + (7 - pm) = 11 ∧
        bf16TwoPlanePlaneABytes pm + bf16TwoPlanePlaneBBytes pm = 1424 ∧
        bf16TwoPlanePlaneABytes pm + bf16TwoPlanePlaneBBytes pm < 2048) ∧
     (bf16TwoPlanePlaneABytes 2 = 784 ∧ bf16TwoPlanePlaneBBytes 2 = 640 ∧
      bf16TwoPlanePlaneABytes 1 = 656 ∧ bf16TwoPlanePlaneBBytes 1 = 768 ∧
      bf16TwoPlanePlaneABytes 0 = 528 ∧ bf16TwoPlanePlaneBBytes 0 = 896)) ∧
    -- (2) Full 65,536-pattern BF16 bijection & universal 0 <= eTop <= 254 dyadic identity
    (∀ (pm eTop raw16 : Nat), pm ≤ 4 → eTop ≤ 254 → raw16 < 65536 →
      let c := encodeBf16TwoPlane pm eTop raw16
      let z := decodeBf16TwoPlaneZDense pm c.sde4 c.mHi c.mLo
      c.sde4 < 16 ∧ c.mHi < 2 ^ pm ∧ c.mLo < 2 ^ (7 - pm) ∧
      (raw16 = 0 → c.hasEscape = false ∧ c.sde4 = 7 ∧ c.mHi = 0 ∧ c.mLo = 0 ∧ z = 0) ∧
      ((c.sde4 = 7 ∧ bf16TwoPlaneReconstructMant7 pm c.mHi c.mLo = 0) ↔ (raw16 = 0 ∨ c.hasEscape = true)) ∧
      (c.hasEscape = true → c.escRaw16 = raw16 ∧ z = 0) ∧
      -32640 ≤ z ∧ z ≤ 32640 ∧
      256 * bf16TwoPlaneSplitWHi z + bf16TwoPlaneSplitWLo z = z ∧
      decodeBf16TwoPlaneRaw16 pm eTop c = raw16 ∧
      ((raw16 / 128) % 256 < 255 →
        z * ((2 ^ eTop : Nat) : Int) +
          (if c.hasEscape then bf16UnitsAtNeg141 c.escRaw16 else 0) =
        bf16UnitsAtNeg141 raw16)) := by
  refine ⟨⟨?_, by decide⟩, ?_⟩
  · intro pm hPm
    unfold bf16TwoPlanePlaneABytes bf16TwoPlanePlaneBBytes
    have hCase : pm = 0 ∨ pm = 1 ∨ pm = 2 ∨ pm = 3 ∨ pm = 4 := by omega
    rcases hCase with rfl | rfl | rfl | rfl | rfl <;> decide
  · intro pm eTop raw16 hPm hEtMax hRaw
    have hPowSplit : 2 ^ pm * 2 ^ (7 - pm) = 128 := by
      rw [← Nat.pow_add]
      have hSum : pm + (7 - pm) = 7 := by omega
      rw [hSum]
    have hPowLoPos : 0 < 2 ^ (7 - pm) := Nat.two_pow_pos (7 - pm)
    have hPowHiPos : 0 < 2 ^ pm := Nat.two_pow_pos pm
    dsimp only []
    by_cases hr0 : raw16 = 0
    · subst hr0
      have hEnc : encodeBf16TwoPlane pm eTop 0 = ⟨7, 0, 0, false, 0⟩ := by
        unfold encodeBf16TwoPlane; simp
      rw [hEnc]
      have hM0 : bf16TwoPlaneReconstructMant7 pm 0 0 = 0 := by unfold bf16TwoPlaneReconstructMant7; simp
      have hZ0 : decodeBf16TwoPlaneZDense pm 7 0 0 = 0 := by unfold decodeBf16TwoPlaneZDense; simp [hM0]
      have hR0 : decodeBf16TwoPlaneRaw16 pm eTop ⟨7, 0, 0, false, 0⟩ = 0 := by
        unfold decodeBf16TwoPlaneRaw16; simp [hM0]
      simp only [hM0, hZ0, hR0, bf16UnitsAtNeg141, bf16TwoPlaneSplitWHi, bf16TwoPlaneSplitWLo]
      refine ⟨by omega, hPowHiPos, hPowLoPos, (fun _ => by simp), by simp, by simp,
        by omega, by omega, by omega, trivial, (fun _ => by simp)⟩
    · by_cases hWin : bf16TwoPlaneIsInWindow eTop raw16 = true
      · have hWinP : 1 ≤ eTop ∧ 1 ≤ (raw16 / 128) % 256 ∧ (raw16 / 128) % 256 < 255 ∧
            (raw16 / 128) % 256 ≤ eTop ∧ eTop - (raw16 / 128) % 256 ≤ 7 ∧
            ¬((raw16 / 32768) % 2 = 0 ∧ eTop - (raw16 / 128) % 256 = 7 ∧ raw16 % 128 = 0) := by
          unfold bf16TwoPlaneIsInWindow at hWin
          exact of_decide_eq_true hWin
        rcases hWinP with ⟨hEtPos, hExpPos, hExpFin, hExpLe, hDeLe, hNotSent⟩
        let sign := (raw16 / 32768) % 2
        let exp8 := (raw16 / 128) % 256
        let mant7 := raw16 % 128
        let de := eTop - exp8
        let sde4 := sign * 8 + de
        let mHi := mant7 / (2 ^ (7 - pm))
        let mLo := mant7 % (2 ^ (7 - pm))
        have hEnc : encodeBf16TwoPlane pm eTop raw16 = ⟨sde4, mHi, mLo, false, 0⟩ := by
          unfold encodeBf16TwoPlane
          have hrNe : (raw16 == 0) = false := beq_false_of_ne hr0
          simp [hrNe, hWin, sign, exp8, mant7, de, sde4, mHi, mLo]
        rw [hEnc]
        dsimp only []
        have hSignLt : sign < 2 := by dsimp [sign]; omega
        have hMantLt : mant7 < 128 := by dsimp [mant7]; omega
        have hMHiLt : mHi < 2 ^ pm := by
          dsimp [mHi]
          exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm, hPowSplit]; exact hMantLt)
        have hMLoLt : mLo < 2 ^ (7 - pm) := Nat.mod_lt mant7 hPowLoPos
        have hSdeLt : sde4 < 16 := by dsimp [sde4, de]; omega
        have hMantRec : bf16TwoPlaneReconstructMant7 pm mHi mLo = mant7 := by
          unfold bf16TwoPlaneReconstructMant7
          dsimp [mHi, mLo]
          have hDM := Nat.div_add_mod mant7 (2 ^ (7 - pm))
          rw [Nat.mul_comm] at hDM
          exact hDM
        have hNotSentLane : ¬(sde4 = 7 ∧ mant7 = 0) := by
          intro ⟨hS, hM⟩
          have hS0 : sign = 0 := by dsimp [sde4, de] at hS; omega
          have hD7 : de = 7 := by dsimp [sde4, de] at hS; omega
          exact hNotSent ⟨hS0, hD7, hM⟩
        have hSentBool : (sde4 == 7 && bf16TwoPlaneReconstructMant7 pm mHi mLo == 0) = false := by
          rw [hMantRec]
          cases h1 : (sde4 == 7)
          · rfl
          · cases h2 : (mant7 == 0)
            · rfl
            · exfalso
              exact hNotSentLane ⟨eq_of_beq h1, eq_of_beq h2⟩
        have hZDef : decodeBf16TwoPlaneZDense pm sde4 mHi mLo =
            if sign = 1 then -(((128 + mant7) * (2 ^ (7 - de)) : Nat) : Int)
            else (((128 + mant7) * (2 ^ (7 - de)) : Nat) : Int) := by
          unfold decodeBf16TwoPlaneZDense
          dsimp only []
          rw [hSentBool]
          simp only [Bool.false_eq_true, ↓reduceIte, hMantRec]
          have hSRec : (sde4 / 8) % 2 = sign := by dsimp [sde4, de]; omega
          have hDRec : sde4 % 8 = de := by dsimp [sde4, de]; omega
          rw [hSRec, hDRec]
          by_cases hs1 : sign = 1 <;> simp [hs1]
        have hMagLe : (128 + mant7) * 2 ^ (7 - de) ≤ 32640 := by
          have hP : 2 ^ (7 - de) ≤ 128 := by
            have hLe7 : 7 - de ≤ 7 := by omega
            calc 2 ^ (7 - de) ≤ 2 ^ 7 := Nat.pow_le_pow_right (by omega) hLe7
              _ = 128 := by decide
          have h1 : 128 + mant7 ≤ 255 := by omega
          calc (128 + mant7) * 2 ^ (7 - de) ≤ 255 * 128 := Nat.mul_le_mul h1 hP
            _ = 32640 := by decide
        have hZBnd : -32640 ≤ decodeBf16TwoPlaneZDense pm sde4 mHi mLo ∧
            decodeBf16TwoPlaneZDense pm sde4 mHi mLo ≤ 32640 := by
          rw [hZDef]
          have hMagInt : (((128 + mant7) * 2 ^ (7 - de) : Nat) : Int) ≤ 32640 := Int.ofNat_le.mpr hMagLe
          by_cases hs1 : sign = 1
          · simp only [hs1, ↓reduceIte]; omega
          · simp only [hs1, ↓reduceIte]; omega
        have hRawDec : decodeBf16TwoPlaneRaw16 pm eTop ⟨sde4, mHi, mLo, false, 0⟩ = raw16 := by
          unfold decodeBf16TwoPlaneRaw16
          dsimp only []
          have hEtNe : (eTop == 0) = false := beq_false_of_ne (by omega)
          rw [hSentBool]
          simp only [Bool.false_eq_true, ↓reduceIte, hEtNe, Bool.false_or, hMantRec]
          have hSRec : (sde4 / 8) % 2 = sign := by dsimp [sde4, de]; omega
          have hDRec : sde4 % 8 = de := by dsimp [sde4, de]; omega
          rw [hSRec, hDRec]
          have hExpRec : eTop - de = exp8 := by dsimp [de]; omega
          rw [hExpRec]
          dsimp [sign, exp8, mant7]
          have hDiv1 : raw16 / 32768 < 2 := by omega
          have hMod1 : (raw16 / 32768) % 2 = raw16 / 32768 := Nat.mod_eq_of_lt hDiv1
          rw [hMod1]
          omega
        have hDyadic : decodeBf16TwoPlaneZDense pm sde4 mHi mLo * ((2 ^ eTop : Nat) : Int) + 0 =
            bf16UnitsAtNeg141 raw16 := by
          rw [hZDef]
          unfold bf16UnitsAtNeg141
          have hExpNe : ((raw16 / 128) % 256 == 0) = false := beq_false_of_ne (by omega)
          simp only [hExpNe, Bool.false_eq_true, ↓reduceIte]
          have hPowEq : 2 ^ (7 - de) * 2 ^ eTop = 2 ^ (exp8 + 7) := by
            rw [← Nat.pow_add]
            congr 1
            dsimp [de]
            omega
          have hMagEq : (128 + mant7) * 2 ^ (7 - de) * 2 ^ eTop = (128 + mant7) * 2 ^ (exp8 + 7) := by
            rw [Nat.mul_assoc, hPowEq]
          by_cases hs1 : sign = 1
          · have hsB : ((raw16 / 32768) % 2 == 1) = true := by dsimp [sign] at hs1; simp [hs1]
            simp only [hs1, ↓reduceIte, hsB]
            change -(((128 + mant7) * 2 ^ (7 - de) : Nat) : Int) * ((2 ^ eTop : Nat) : Int) + 0 =
              -(((128 + mant7) * 2 ^ (exp8 + 7) : Nat) : Int)
            rw [Int.add_zero, Int.neg_mul, ← Int.natCast_mul, hMagEq]
          · have hsB : ((raw16 / 32768) % 2 == 1) = false := by dsimp [sign] at hs1; exact beq_false_of_ne hs1
            simp only [hs1, ↓reduceIte, hsB]
            change (((128 + mant7) * 2 ^ (7 - de) : Nat) : Int) * ((2 ^ eTop : Nat) : Int) + 0 =
              (((128 + mant7) * 2 ^ (exp8 + 7) : Nat) : Int)
            rw [Int.add_zero, ← Int.natCast_mul, hMagEq]
        refine ⟨hSdeLt, hMHiLt, hMLoLt,
          (fun h0 => False.elim (hr0 h0)),
          ⟨(fun h => False.elim (hNotSentLane ⟨h.1, by rw [← hMantRec]; exact h.2⟩)),
           (fun h => by
             rcases h with h0 | hF
             · exact False.elim (hr0 h0)
             · cases hF)⟩,
          (fun hF => by cases hF),
          hZBnd.1, hZBnd.2,
          (bf16_two_plane_two_limb_split_exact _ hZBnd.1 hZBnd.2).2.2.2.2,
          hRawDec,
          (fun _ => by simpa using hDyadic)⟩
      · have hWinF : bf16TwoPlaneIsInWindow eTop raw16 = false := by
          cases h : bf16TwoPlaneIsInWindow eTop raw16 <;> simp_all
        have hEnc : encodeBf16TwoPlane pm eTop raw16 = ⟨7, 0, 0, true, raw16⟩ := by
          unfold encodeBf16TwoPlane
          have hrNe : (raw16 == 0) = false := beq_false_of_ne hr0
          simp [hrNe, hWinF]
        rw [hEnc]
        have hM0 : bf16TwoPlaneReconstructMant7 pm 0 0 = 0 := by unfold bf16TwoPlaneReconstructMant7; simp
        have hZ0 : decodeBf16TwoPlaneZDense pm 7 0 0 = 0 := by unfold decodeBf16TwoPlaneZDense; simp [hM0]
        simp only [hM0, hZ0, decodeBf16TwoPlaneRaw16, bf16TwoPlaneSplitWHi, bf16TwoPlaneSplitWLo]
        refine ⟨by omega, hPowHiPos, hPowLoPos,
          (fun h0 => False.elim (hr0 h0)),
          by simp, (fun _ => by simp),
          by omega, by omega, by omega, by simp, (fun _ => by simp)⟩

/-! ## 2. Unified `q_draft(pm)` `SINT8` Formula & Constructive Bit-Level Hölder `ExactFunnel` (`Gap 8`) -/

/-- Unified branchless `Plane-A` `SINT8` draft magnitude:
    `mag = ((64 + 2^(5 - pm)) ||| (mHi <<< (6 - pm))) >>> de`. -/
def bf16TwoPlaneDraftMag (pm de mHi : Nat) : Nat :=
  ((64 + 2 ^ (5 - pm)) ||| (mHi <<< (6 - pm))) >>> de

/-- Signed `Plane-A` `SINT8` draft weight decoded purely from `Plane-A` (`sde4`, `mHi`),
    with ZERO reads of `Plane-B`. -/
def bf16TwoPlaneDraftQ (pm sde4 mHi : Nat) : Int :=
  let sign := (sde4 / 8) % 2
  let de   := sde4 % 8
  let mag  := bf16TwoPlaneDraftMag pm de mHi
  if sign == 1 then -(mag : Int) else (mag : Int)

/-- Supporting lemma: disjoint bitwise `OR == ADD` and exact integer formula for `bf16TwoPlaneDraftMag`. -/
theorem bf16_two_plane_draft_mag_or_eq_add (pm de mHi : Nat) (hPm : pm ≤ 4) (hMHi : mHi < 2 ^ pm) :
    ((64 + 2 ^ (5 - pm)) ||| (mHi <<< (6 - pm))) = 64 + 2 ^ (5 - pm) + mHi * 2 ^ (6 - pm) ∧
    bf16TwoPlaneDraftMag pm de mHi = (64 + 2 ^ (5 - pm) + mHi * 2 ^ (6 - pm)) / 2 ^ de := by
  have hDisj : (64 + 2 ^ (5 - pm)) ||| (mHi <<< (6 - pm)) =
      64 + 2 ^ (5 - pm) + mHi * 2 ^ (6 - pm) := by
    have hLow : 2 ^ (5 - pm) < 2 ^ (6 - pm) := Nat.pow_lt_pow_right (by omega) (by omega)
    have hStep : (mHi <<< (6 - pm)) ||| (2 ^ (5 - pm)) = mHi * 2 ^ (6 - pm) + 2 ^ (5 - pm) :=
      shiftLeft_or_eq_mul_add mHi (2 ^ (5 - pm)) (6 - pm) hLow
    have hSumLt64 : mHi * 2 ^ (6 - pm) + 2 ^ (5 - pm) < 64 := by
      have hMul : (mHi + 1) * 2 ^ (6 - pm) ≤ 64 := by
        have h1 : mHi + 1 ≤ 2 ^ pm := by omega
        calc (mHi + 1) * 2 ^ (6 - pm) ≤ 2 ^ pm * 2 ^ (6 - pm) := Nat.mul_le_mul_right _ h1
          _ = 2 ^ (pm + (6 - pm)) := (Nat.pow_add 2 pm (6 - pm)).symm
          _ = 2 ^ 6 := by congr 1; omega
          _ = 64 := by decide
      have h2 : 2 ^ (5 - pm) < 2 ^ (6 - pm) := hLow
      have hDist : (mHi + 1) * 2 ^ (6 - pm) = mHi * 2 ^ (6 - pm) + 2 ^ (6 - pm) := by
        rw [Nat.add_mul, Nat.one_mul]
      omega
    have h64 : 64 = 1 <<< 6 := by decide
    have hAll : 64 ||| (mHi * 2 ^ (6 - pm) + 2 ^ (5 - pm)) =
        64 + mHi * 2 ^ (6 - pm) + 2 ^ (5 - pm) := by
      rw [h64, shiftLeft_or_eq_mul_add 1 _ 6 hSumLt64]
      omega
    have hSplit64 : 64 + 2 ^ (5 - pm) = 64 ||| 2 ^ (5 - pm) := by
      rw [h64, shiftLeft_or_eq_mul_add 1 (2 ^ (5 - pm)) 6 (by omega)]
      omega
    rw [hSplit64]
    have hAssoc : (64 ||| 2 ^ (5 - pm)) ||| (mHi <<< (6 - pm)) =
        64 ||| ((mHi <<< (6 - pm)) ||| 2 ^ (5 - pm)) := by
      apply Nat.eq_of_testBit_eq
      intro i
      simp only [Nat.testBit_or]
      cases Nat.testBit 64 i <;> cases Nat.testBit (2 ^ (5 - pm)) i <;>
        cases Nat.testBit (mHi <<< (6 - pm)) i <;> rfl
    rw [hAssoc, hStep, hAll]
    omega
  refine ⟨hDisj, ?_⟩
  unfold bf16TwoPlaneDraftMag
  rw [hDisj, Nat.shiftRight_eq_div_pow]

/-- Exact `Plane-A` error bound per in-window weight: `|256 * qDraft - zDense| <= 2^(13 - pm)`
    (closing both draft approximation tightness and bit-level `ExactFunnel` certification!). -/
theorem bf16_two_plane_draft_bounds_and_residual_exact (pm sde4 mHi mLo : Nat)
    (hPm : pm ≤ 4) (_hSde : sde4 < 16) (hMHi : mHi < 2 ^ pm) (hMLo : mLo < 2 ^ (7 - pm)) :
    let q := bf16TwoPlaneDraftQ pm sde4 mHi
    let z := decodeBf16TwoPlaneZDense pm sde4 mHi mLo
    (-(126 : Int) ≤ q ∧ q ≤ 126) ∧
    (sde4 % 8 = 7 → q = 0) ∧
    (256 * q - z).natAbs ≤ 2 ^ (13 - pm) := by
  have hOr := bf16_two_plane_draft_mag_or_eq_add pm (sde4 % 8) mHi hPm hMHi
  let sign := (sde4 / 8) % 2
  let de := sde4 % 8
  let base := 64 + 2 ^ (5 - pm) + mHi * 2 ^ (6 - pm)
  have hBaseLe : base ≤ 126 := by
    dsimp [base]
    have hCase : pm = 0 ∨ pm = 1 ∨ pm = 2 ∨ pm = 3 ∨ pm = 4 := by omega
    rcases hCase with rfl | rfl | rfl | rfl | rfl <;> omega
  have hMagEq : bf16TwoPlaneDraftMag pm de mHi = base / 2 ^ de := hOr.2
  have hMagLe126 : bf16TwoPlaneDraftMag pm de mHi ≤ 126 := by
    rw [hMagEq]
    exact Nat.le_trans (Nat.div_le_self base (2 ^ de)) hBaseLe
  have hDe7Zero : de = 7 → bf16TwoPlaneDraftMag pm de mHi = 0 := by
    intro h7
    rw [hMagEq, h7]
    have : 2 ^ 7 = 128 := by decide
    rw [this]
    exact Nat.div_eq_of_lt (by omega)
  have hQBounds : -(126 : Int) ≤ bf16TwoPlaneDraftQ pm sde4 mHi ∧ bf16TwoPlaneDraftQ pm sde4 mHi ≤ 126 := by
    unfold bf16TwoPlaneDraftQ
    dsimp only []
    change -(126 : Int) ≤ (if sign == 1 then -(bf16TwoPlaneDraftMag pm de mHi : Int) else (bf16TwoPlaneDraftMag pm de mHi : Int)) ∧
      (if sign == 1 then -(bf16TwoPlaneDraftMag pm de mHi : Int) else (bf16TwoPlaneDraftMag pm de mHi : Int)) ≤ 126
    by_cases hs : sign = 1 <;> simp [hs] <;> omega
  have hQDe7 : de = 7 → bf16TwoPlaneDraftQ pm sde4 mHi = 0 := by
    intro h7
    unfold bf16TwoPlaneDraftQ
    have h0 := hDe7Zero h7
    change (if sign == 1 then -(bf16TwoPlaneDraftMag pm de mHi : Int) else (bf16TwoPlaneDraftMag pm de mHi : Int)) = 0
    rw [h0]
    by_cases hs : sign = 1 <;> simp [hs]
  have hErr : (256 * bf16TwoPlaneDraftQ pm sde4 mHi - decodeBf16TwoPlaneZDense pm sde4 mHi mLo).natAbs ≤ 2 ^ (13 - pm) := by
    let mant7 := bf16TwoPlaneReconstructMant7 pm mHi mLo
    by_cases hSent : sde4 = 7 ∧ mant7 = 0
    · have hD7 : de = 7 := by dsimp [de]; omega
      have hQ0 := hQDe7 hD7
      have hZ0 : decodeBf16TwoPlaneZDense pm sde4 mHi mLo = 0 := by
        unfold decodeBf16TwoPlaneZDense
        have hb : (sde4 == 7 && bf16TwoPlaneReconstructMant7 pm mHi mLo == 0) = true := by
          simp [hSent.1, show bf16TwoPlaneReconstructMant7 pm mHi mLo = 0 from hSent.2]
        simp [hb]
      rw [hQ0, hZ0]
      simp
    · have hSentF : (sde4 == 7 && bf16TwoPlaneReconstructMant7 pm mHi mLo == 0) = false := by
        cases h1 : (sde4 == 7)
        · rfl
        · cases h2 : (bf16TwoPlaneReconstructMant7 pm mHi mLo == 0)
          · rfl
          · exfalso; exact hSent ⟨eq_of_beq h1, eq_of_beq h2⟩
      have hZVal : decodeBf16TwoPlaneZDense pm sde4 mHi mLo =
          if sign = 1 then -(((128 + mant7) * 2 ^ (7 - de) : Nat) : Int)
          else (((128 + mant7) * 2 ^ (7 - de) : Nat) : Int) := by
        unfold decodeBf16TwoPlaneZDense
        dsimp only []
        rw [hSentF]
        simp only [Bool.false_eq_true, ↓reduceIte]
        change (if sign == 1 then -(((128 + mant7) * 2 ^ (7 - de) : Nat) : Int)
          else (((128 + mant7) * 2 ^ (7 - de) : Nat) : Int)) = _
        by_cases hs : sign = 1 <;> simp [hs]
      have hQVal : bf16TwoPlaneDraftQ pm sde4 mHi =
          if sign = 1 then -((base / 2 ^ de : Nat) : Int) else ((base / 2 ^ de : Nat) : Int) := by
        unfold bf16TwoPlaneDraftQ
        change (if sign == 1 then -(bf16TwoPlaneDraftMag pm de mHi : Int) else (bf16TwoPlaneDraftMag pm de mHi : Int)) = _
        rw [hMagEq]
        by_cases hs : sign = 1 <;> simp [hs]
      -- Core unsigned distance: |256 * (base / 2^de) - (128 + mant7) * 2^(7 - de)| <= 2^(13 - pm)
      have hMagDiff : (((256 * (base / 2 ^ de) : Nat) : Int) -
          (((128 + mant7) * 2 ^ (7 - de) : Nat) : Int)).natAbs ≤ 2 ^ (13 - pm) := by
        have hPow256 : 256 = 2 * 2 ^ de * 2 ^ (7 - de) := by
          have hDeLt : de ≤ 7 := by dsimp [de]; omega
          have h1 : 2 ^ de * 2 ^ (7 - de) = 2 ^ 7 := by
            rw [← Nat.pow_add]; congr 1; omega
          rw [Nat.mul_assoc, h1]
        have hDivLo : 2 ^ de * (base / 2 ^ de) ≤ base := Nat.mul_div_le base (2 ^ de)
        have hDivHi : base < 2 ^ de * (base / 2 ^ de) + 2 ^ de := by
          have hMod := Nat.div_add_mod base (2 ^ de)
          have hLt := Nat.mod_lt base (Nat.two_pow_pos de)
          omega
        have hBase2 : 2 * base = 128 + mHi * 2 ^ (7 - pm) + 2 ^ (6 - pm) := by
          dsimp [base]
          have hP1 : 2 * 2 ^ (5 - pm) = 2 ^ (6 - pm) := by
            have : 6 - pm = (5 - pm) + 1 := by omega
            rw [this, Nat.pow_succ, Nat.mul_comm]
          have hP2 : 2 * 2 ^ (6 - pm) = 2 ^ (7 - pm) := by
            have : 7 - pm = (6 - pm) + 1 := by omega
            rw [this, Nat.pow_succ, Nat.mul_comm]
          have hM : 2 * (mHi * 2 ^ (6 - pm)) = mHi * 2 ^ (7 - pm) := by
            rw [← Nat.mul_assoc, Nat.mul_comm 2 mHi, Nat.mul_assoc, hP2]
          omega
        have hDeCase : de = 0 ∨ de = 1 ∨ de = 2 ∨ de = 3 ∨ de = 4 ∨ de = 5 ∨ de = 6 ∨ de = 7 := by
          dsimp [de]; omega
        have hPmCase : pm = 0 ∨ pm = 1 ∨ pm = 2 ∨ pm = 3 ∨ pm = 4 := by omega
        dsimp [mant7, bf16TwoPlaneReconstructMant7, base] at *
        rcases hPmCase with rfl | rfl | rfl | rfl | rfl <;>
          rcases hDeCase with hD | hD | hD | hD | hD | hD | hD | hD <;>
          simp only [hD] <;> omega
      rw [hQVal, hZVal]
      by_cases hs : sign = 1
      · simp only [hs, ↓reduceIte]
        have hNeg : 256 * -((base / 2 ^ de : Nat) : Int) - -(((128 + mant7) * 2 ^ (7 - de) : Nat) : Int) =
            -(((256 * (base / 2 ^ de) : Nat) : Int) - (((128 + mant7) * 2 ^ (7 - de) : Nat) : Int)) := by
          omega
        rw [hNeg, Int.natAbs_neg]
        exact hMagDiff
      · simp only [hs, ↓reduceIte]
        have hPos : 256 * ((base / 2 ^ de : Nat) : Int) - (((128 + mant7) * 2 ^ (7 - de) : Nat) : Int) =
            (((256 * (base / 2 ^ de) : Nat) : Int) - (((128 + mant7) * 2 ^ (7 - de) : Nat) : Int)) := by
          omega
        rw [hPos]
        exact hMagDiff
  exact ⟨hQBounds, hQDe7, hErr⟩

/-- Exact `L1` norm of an activation vector over `n` coordinates. -/
def vecAbsSumNat (x : Nat → Int) : Nat → Nat
  | 0 => 0
  | n + 1 => vecAbsSumNat x n + (x n).natAbs

/-- Exact `L∞` residual envelope bound for a `BF16 two-plane(pm)` row dot product (derived directly
    from bit-level `|256 * qDraft - zDense| <= 2^(13 - pm)` without unproved oracle hypotheses!). -/
theorem bf16_two_plane_holder_row_dot_error_bound (pm n : Nat) (hPm : pm ≤ 4)
    (sde mHi mLo : Nat → Nat) (x : Nat → Int)
    (hValid : ∀ j, j < n → sde j < 16 ∧ mHi j < 2 ^ pm ∧ mLo j < 2 ^ (7 - pm)) :
    (vecDot (fun j => decodeBf16TwoPlaneZDense pm (sde j) (mHi j) (mLo j)) x n -
      256 * vecDot (fun j => bf16TwoPlaneDraftQ pm (sde j) (mHi j)) x n).natAbs ≤
    2 ^ (13 - pm) * vecAbsSumNat x n := by
  induction n with
  | zero => simp [vecDot, vecAbsSumNat]
  | succ k ih =>
    have hPrev : ∀ j, j < k → sde j < 16 ∧ mHi j < 2 ^ pm ∧ mLo j < 2 ^ (7 - pm) :=
      fun j hj => hValid j (Nat.lt_succ_of_lt hj)
    have hIH := ih hPrev
    have hCur := hValid k (Nat.lt_succ_self k)
    have hLane := (bf16_two_plane_draft_bounds_and_residual_exact pm (sde k) (mHi k) (mLo k)
      hPm hCur.1 hCur.2.1 hCur.2.2).2.2
    simp only [vecDot, vecAbsSumNat]
    have hSplit :
        (vecDot (fun j => decodeBf16TwoPlaneZDense pm (sde j) (mHi j) (mLo j)) x k +
          decodeBf16TwoPlaneZDense pm (sde k) (mHi k) (mLo k) * x k) -
        256 * (vecDot (fun j => bf16TwoPlaneDraftQ pm (sde j) (mHi j)) x k +
          bf16TwoPlaneDraftQ pm (sde k) (mHi k) * x k) =
        (vecDot (fun j => decodeBf16TwoPlaneZDense pm (sde j) (mHi j) (mLo j)) x k -
          256 * vecDot (fun j => bf16TwoPlaneDraftQ pm (sde j) (mHi j)) x k) +
        (decodeBf16TwoPlaneZDense pm (sde k) (mHi k) (mLo k) - 256 * bf16TwoPlaneDraftQ pm (sde k) (mHi k)) * x k := by
      rw [Int.mul_add, Int.sub_mul, ← Int.mul_assoc]
      omega
    rw [hSplit]
    have hTri := Int.natAbs_add_le
      (vecDot (fun j => decodeBf16TwoPlaneZDense pm (sde j) (mHi j) (mLo j)) x k -
        256 * vecDot (fun j => bf16TwoPlaneDraftQ pm (sde j) (mHi j)) x k)
      ((decodeBf16TwoPlaneZDense pm (sde k) (mHi k) (mLo k) - 256 * bf16TwoPlaneDraftQ pm (sde k) (mHi k)) * x k)
    have hMulAbs :
        ((decodeBf16TwoPlaneZDense pm (sde k) (mHi k) (mLo k) -
          256 * bf16TwoPlaneDraftQ pm (sde k) (mHi k)) * x k).natAbs ≤
        2 ^ (13 - pm) * (x k).natAbs := by
      rw [Int.natAbs_mul]
      have hSym : (decodeBf16TwoPlaneZDense pm (sde k) (mHi k) (mLo k) -
          256 * bf16TwoPlaneDraftQ pm (sde k) (mHi k)).natAbs =
          (256 * bf16TwoPlaneDraftQ pm (sde k) (mHi k) -
          decodeBf16TwoPlaneZDense pm (sde k) (mHi k) (mLo k)).natAbs := by
        rw [← Int.natAbs_neg]; congr 1; omega
      rw [hSym]
      exact Nat.mul_le_mul_right (x k).natAbs hLane
    rw [Nat.mul_add]
    exact Nat.le_trans hTri (Nat.add_le_add hIH hMulAbs)

/-- **Primary Theorem 2 (`bf16_two_plane_unified_draft_sint8_and_bit_level_holder_funnel_exact`):**
    1. Unified `BF16 two-plane(pm)` `SINT8` draft formula across all `pm <= 4`:
       disjoint `OR == ADD`, `|qDraft| <= 126 < 127` (`0` `-128` overflow), automatic
       branchless sentinel zeroing at `de = 7`, and exact `|256 * qDraft - zDense| <= 2^(13 - pm)`.
    2. **Gap 8 Closure:** End-to-end constructive bit-level `ExactFunnel` over `V` vocabulary
       rows whose error radii `eps v = 2^(13 - pm) * ||x||_1` are derived *directly* from the
       bit-level `BF16 two-plane(pm)` weight encoding (`0` unproved oracle hypotheses!), certifying
       `0` false negatives and exact `argmaxCanonical` parity. -/
theorem bf16_two_plane_unified_draft_sint8_and_bit_level_holder_funnel_exact :
    (∀ pm de mHi : Nat, pm ≤ 4 → mHi < 2 ^ pm →
      ((64 + 2 ^ (5 - pm)) ||| (mHi <<< (6 - pm))) = 64 + 2 ^ (5 - pm) + mHi * 2 ^ (6 - pm) ∧
      bf16TwoPlaneDraftMag pm de mHi = (64 + 2 ^ (5 - pm) + mHi * 2 ^ (6 - pm)) / 2 ^ de) ∧
    (∀ pm sde4 mHi mLo : Nat, pm ≤ 4 → sde4 < 16 → mHi < 2 ^ pm → mLo < 2 ^ (7 - pm) →
      let q := bf16TwoPlaneDraftQ pm sde4 mHi
      let z := decodeBf16TwoPlaneZDense pm sde4 mHi mLo
      (-(126 : Int) ≤ q ∧ q ≤ 126) ∧
      (sde4 % 8 = 7 → q = 0) ∧
      (256 * q - z).natAbs ≤ 2 ^ (13 - pm)) ∧
    (∀ {V : Nat} (hV : 0 < V) (pm K : Nat), pm ≤ 4 →
      ∀ (sde mHi mLo : Fin V → Nat → Nat) (x : Nat → Int),
        (∀ v : Fin V, ∀ j, j < K → sde v j < 16 ∧ mHi v j < 2 ^ pm ∧ mLo v j < 2 ^ (7 - pm)) →
        let zExact : Fin V → Int := fun v =>
          vecDot (fun j => decodeBf16TwoPlaneZDense pm (sde v j) (mHi v j) (mLo v j)) x K
        let zHat : Fin V → Int := fun v =>
          256 * vecDot (fun j => bf16TwoPlaneDraftQ pm (sde v j) (mHi v j)) x K
        let eps : Fin V → Nat := fun _ => 2 ^ (13 - pm) * vecAbsSumNat x K
        let vStar := argmaxCanonical hV zExact
        funnelSurvives hV zHat eps vStar = true ∧
        argmaxCanonical hV (funnelScore hV zExact zHat eps) = vStar ∧
        funnelScore hV zExact zHat eps (argmaxCanonical hV (funnelScore hV zExact zHat eps)) =
          zExact vStar) := by
  refine ⟨fun pm de mHi hPm hM => bf16_two_plane_draft_mag_or_eq_add pm de mHi hPm hM,
    fun pm sde4 mHi mLo hPm hS hH hL => bf16_two_plane_draft_bounds_and_residual_exact pm sde4 mHi mLo hPm hS hH hL, ?_⟩
  intro V hV pm K hPm sde mHi mLo x hValid
  have hBound : ∀ v : Fin V,
      Int.natAbs (vecDot (fun j => decodeBf16TwoPlaneZDense pm (sde v j) (mHi v j) (mLo v j)) x K -
        256 * vecDot (fun j => bf16TwoPlaneDraftQ pm (sde v j) (mHi v j)) x K) ≤
      2 ^ (13 - pm) * vecAbsSumNat x K :=
    fun v => bf16_two_plane_holder_row_dot_error_bound pm K hPm (sde v) (mHi v) (mLo v) x (hValid v)
  have hFun := exact_funnel_zero_greedy_divergence hV
    (fun v => vecDot (fun j => decodeBf16TwoPlaneZDense pm (sde v j) (mHi v j) (mLo v j)) x K)
    (fun v => 256 * vecDot (fun j => bf16TwoPlaneDraftQ pm (sde v j) (mHi v j)) x K)
    (fun _ => 2 ^ (13 - pm) * vecAbsSumNat x K) hBound
  exact ⟨hFun.1, hFun.2.2.1, hFun.2.2.2⟩

/-! ## 3. Universal `BF16` Tensor Taxonomy & Unaligned-Dimension Zero-Padded Tiling (`Gap 2`) -/

/-- Complete taxonomy of all known `BF16` neural-network tensor roles across architectures. -/
inductive UniversalBf16TensorRole where
  | denseAttention   -- Q/K/V/O projections (dense MHA, GQA, MQA, MLA compressed projections)
  | mlpProjection    -- Dense FFN & gated SwiGLU/GeGLU gate/up/down projections
  | embeddingTable   -- [V x D] token/position embedding tables (O(1) row gather)
  | outputLmHead     -- [V x D] vocabulary classification head (ExactFunnel)
  | moeExpert2D      -- Flattened 2D MoE expert projection
  | moeExpert3D      -- Batched 3D [E x M x K] MoE expert tensor
  | conv1d           -- 1D convolution [C_out x C_in/G x kW]
  | conv2d           -- 2D convolution [C_out x C_in/G x kH x kW]
  | conv3d           -- 3D convolution [C_out x C_in/G x kD x kH x kW]
  | param1D          -- 1D norms (RMSNorm/LayerNorm/q_norm/k_norm), biases, router gates
  deriving DecidableEq, Repr

/-- Canonical execution mode assigned to each `BF16` tensor role (subject to strict byte/speed gate). -/
inductive Bf16RoleExecMode where
  | bf16TwoPlaneLinear        -- BF16 two-plane(pm) tiled 2D linear / expert / im2col GEMM
  | bf16TwoPlaneEmbedGather   -- BF16 two-plane(pm) O(1) random-access row gather
  | bf16TwoPlaneExactFunnel   -- BF16 two-plane(pm) Plane-A ExactFunnel + selective Plane-B/CSR replay
  | passthrough      -- Verbatim lossless BF16 passthrough (zero overhead on 1D / tiny / non-shrinking)
  deriving DecidableEq, Repr

/-- Default routing policy across all `10` `BF16` tensor roles. -/
def canonicalRoleExecMode : UniversalBf16TensorRole → Bf16RoleExecMode
  | .denseAttention => .bf16TwoPlaneLinear
  | .mlpProjection  => .bf16TwoPlaneLinear
  | .embeddingTable => .bf16TwoPlaneEmbedGather
  | .outputLmHead   => .bf16TwoPlaneExactFunnel
  | .moeExpert2D    => .bf16TwoPlaneLinear
  | .moeExpert3D    => .bf16TwoPlaneLinear
  | .conv1d         => .bf16TwoPlaneLinear
  | .conv2d         => .bf16TwoPlaneLinear
  | .conv3d         => .bf16TwoPlaneLinear
  | .param1D        => .passthrough

/-- Rounded-up `[16 x 64]` tile dimensions for arbitrary unaligned `(M, K)`. -/
def ceilAlign16 (M : Nat) : Nat := ((M + 15) / 16) * 16
def ceilAlign64 (K : Nat) : Nat := ((K + 63) / 64) * 64

/-- Zero-padded `[mPad x kPad]` matrix extension mapping out-of-bounds entries to exact `+0.0` (`0`). -/
def padBf16Matrix (M K : Nat) (W : Nat → Nat → Nat) (r c : Nat) : Nat :=
  if r < M ∧ c < K then W r c else 0

/-- Tile-indexed `[16 x 64]` coordinate pack/unpack for `(tileM, tileK, rLoc, cLoc)`. -/
def tileCoordRow (tileM rLoc : Nat) : Nat := tileM * 16 + rLoc
def tileCoordCol (tileK cLoc : Nat) : Nat := tileK * 64 + cLoc

/-- Supporting lemma: zero-padded `vecDot` over `kPad >= K` equals exact unpadded `vecDot` over `K`. -/
theorem vecDot_zero_padded_eq (w x : Nat → Int) (K kPad : Nat) (hLe : K ≤ kPad) :
    vecDot (fun j => if j < K then w j else 0) x kPad = vecDot w x K := by
  induction kPad with
  | zero =>
    have hK0 : K = 0 := by omega
    subst hK0; rfl
  | succ n ih =>
    by_cases hEq : K = n + 1
    · subst hEq
      apply vecDot_eq_of_pointwise
      intro j hj
      simp [hj]
    · have hLeN : K ≤ n := by omega
      have hNotLt : ¬(n < K) := by omega
      simp only [vecDot, hNotLt, ↓reduceIte, Int.zero_mul, Int.add_zero]
      exact ih hLeN

/-- **Primary Theorem 3 (`bf16_two_plane_all_tensor_roles_and_unaligned_tiling_bijection_exact`):**
    Certifies complete coverage across ALL `10` known `BF16` tensor types and arbitrary
    unaligned `(M, K)` dimensions (`M >= 1, K >= 1`, `0` alignment assumptions):
    1. Every role in `UniversalBf16TensorRole` maps cleanly to a certified execution mode
       (`param1D` strictly `passthrough`; `outputLmHead` strictly `bf16TwoPlaneExactFunnel`; `embeddingTable`
       strictly `bf16TwoPlaneEmbedGather`; `2D`/`3D` linear, `MoE`, and `Conv1d/2d/3d` strictly `bf16TwoPlaneLinear`).
    2. Arbitrary unaligned `(M, K)` zero-padded `[16 x 64]` tiling (`ceilAlign16 M`, `ceilAlign64 K`)
       is an exact bijection on `[0, mPad) x [0, kPad)`, encodes every out-of-bounds pad entry
       with `hasEscape = false` (`0` CSR bytes!) and `zDense = 0`, recovers every in-bounds
       `W r c` bit-identically across all `0 <= eTop <= 254`, and preserves exact dot products
       with `0` tail contamination.
    3. Multi-expert `3D` `MoE` (`[E x M x K]`) flattens bijectively into `E` disjoint `[M x K]`
       matrices, and grouped `Conv3d`/`Conv2d`/`Conv1d` reduces losslessly to `[M x K_patch]`
       `2D` row-major matrices with `0` runtime weight repacking. -/
theorem bf16_two_plane_all_tensor_roles_and_unaligned_tiling_bijection_exact :
    -- (1) Role taxonomy totality & mandatory control/bookend invariants
    (canonicalRoleExecMode .param1D = .passthrough ∧
     canonicalRoleExecMode .outputLmHead = .bf16TwoPlaneExactFunnel ∧
     canonicalRoleExecMode .embeddingTable = .bf16TwoPlaneEmbedGather ∧
     canonicalRoleExecMode .denseAttention = .bf16TwoPlaneLinear ∧
     canonicalRoleExecMode .mlpProjection = .bf16TwoPlaneLinear ∧
     canonicalRoleExecMode .moeExpert2D = .bf16TwoPlaneLinear ∧
     canonicalRoleExecMode .moeExpert3D = .bf16TwoPlaneLinear ∧
     canonicalRoleExecMode .conv1d = .bf16TwoPlaneLinear ∧
     canonicalRoleExecMode .conv2d = .bf16TwoPlaneLinear ∧
     canonicalRoleExecMode .conv3d = .bf16TwoPlaneLinear) ∧
    -- (2) Arbitrary unaligned (M, K) zero-padded tiling bijection, 0-escape pads & exact dot
    (∀ (pm M K : Nat) (W : Nat → Nat → Nat) (eTop : Nat → Nat → Nat),
      pm ≤ 4 →
      (∀ r c, W r c < 65536) →
      (∀ tm tk, eTop tm tk ≤ 254) →
      let mPad := ceilAlign16 M
      let kPad := ceilAlign64 K
      M ≤ mPad ∧ mPad % 16 = 0 ∧ mPad < M + 16 ∧
      K ≤ kPad ∧ kPad % 64 = 0 ∧ kPad < K + 64 ∧
      (∀ r c, r < mPad → c < kPad →
        tileCoordRow (r / 16) (r % 16) = r ∧
        tileCoordCol (c / 64) (c % 64) = c ∧
        r / 16 < mPad / 16 ∧ r % 16 < 16 ∧
        c / 64 < kPad / 64 ∧ c % 64 < 64) ∧
      (∀ r c, r < M → c < K →
        let enc := encodeBf16TwoPlane pm (eTop (r / 16) (c / 64)) (padBf16Matrix M K W r c)
        decodeBf16TwoPlaneRaw16 pm (eTop (r / 16) (c / 64)) enc = W r c) ∧
      (∀ r c, ¬(r < M ∧ c < K) →
        let enc := encodeBf16TwoPlane pm (eTop (r / 16) (c / 64)) (padBf16Matrix M K W r c)
        enc.hasEscape = false ∧
        decodeBf16TwoPlaneZDense pm enc.sde4 enc.mHi enc.mLo = 0 ∧
        decodeBf16TwoPlaneRaw16 pm (eTop (r / 16) (c / 64)) enc = 0) ∧
      (∀ (wRow x : Nat → Int),
        vecDot (fun j => if j < K then wRow j else 0) x kPad = vecDot wRow x K)) ∧
    -- (3) 3D MoE [E x M x K] flattening bijection & grouped Conv3d/2d/1d 2D weight equivalence
    ((∀ E M K e r c : Nat, e < E → r < M → c < K →
        let flat := (e * M + r) * K + c
        flat < E * M * K ∧
        flat / (M * K) = e ∧
        (flat % (M * K)) / K = r ∧
        (flat % (M * K)) % K = c) ∧
     (∀ (cfg : Rdna4ConvIm2colEquivalence.Conv3dShape) (x w5d : Nat → Nat → Nat → Nat → Nat → Int)
        (b cOut s : Nat),
        s < cfg.sOut →
        Rdna4ConvIm2colEquivalence.conv3dDirectInt cfg x w5d b cOut s =
          Rdna4ConvIm2colEquivalence.nhwcToNchw cfg
            (Rdna4ConvIm2colEquivalence.im2colGemmNhwcInt cfg x w5d) b cOut s)) := by
  refine ⟨by decide, ?_, ?_⟩
  · intro pm M K W eTop hPm hW hEt
    have hM : M ≤ ceilAlign16 M ∧ ceilAlign16 M % 16 = 0 ∧ ceilAlign16 M < M + 16 := by
      unfold ceilAlign16; omega
    have hK : K ≤ ceilAlign64 K ∧ ceilAlign64 K % 64 = 0 ∧ ceilAlign64 K < K + 64 := by
      unfold ceilAlign64; omega
    refine ⟨hM.1, hM.2.1, hM.2.2, hK.1, hK.2.1, hK.2.2, ?_, ?_, ?_, ?_⟩
    · intro r c hr hc
      unfold tileCoordRow tileCoordCol ceilAlign16 ceilAlign64 at *
      omega
    · intro r c hr hc
      have hPad : padBf16Matrix M K W r c = W r c := by
        unfold padBf16Matrix; simp [hr, hc]
      rw [hPad]
      exact (bf16_two_plane_full_65536_bijection_and_all_etop_dyadic_exact.2 pm
        (eTop (r / 16) (c / 64)) (W r c) hPm (hEt _ _) (hW r c)).2.2.2.2.2.2.2.2.2.1
    · intro r c hOut
      have hPad : padBf16Matrix M K W r c = 0 := by
        unfold padBf16Matrix; simp [hOut]
      rw [hPad]
      have h0 := bf16_two_plane_full_65536_bijection_and_all_etop_dyadic_exact.2 pm
        (eTop (r / 16) (c / 64)) 0 hPm (hEt _ _) (by decide)
      have hZ := h0.2.2.2.1 rfl
      exact ⟨hZ.1, hZ.2.2.2.2, h0.2.2.2.2.2.2.2.2.2.1⟩
    · intro wRow x
      exact vecDot_zero_padded_eq wRow x K (ceilAlign64 K) hK.1
  · constructor
    · intro E M K e r c he hr hc
      have hMK : 0 < M * K := Nat.mul_pos (by omega) (by omega)
      have hRem : r * K + c < M * K := by
        have h1 : (r + 1) * K ≤ M * K := Nat.mul_le_mul_right K (by omega)
        rw [Nat.add_mul, Nat.one_mul] at h1
        omega
      have hFlatEq : (e * M + r) * K + c = e * (M * K) + (r * K + c) := by
        rw [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]
      have hLt : e * (M * K) + (r * K + c) < E * (M * K) := by
        have h1 : (e + 1) * (M * K) ≤ E * (M * K) := Nat.mul_le_mul_right (M * K) (by omega)
        rw [Nat.add_mul, Nat.one_mul] at h1
        omega
      have hDiv : (e * (M * K) + (r * K + c)) / (M * K) = e := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ hMK, Nat.div_eq_of_lt hRem, Nat.zero_add]
      have hMod : (e * (M * K) + (r * K + c)) % (M * K) = r * K + c := by
        rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hRem]
      have hRDiv : (r * K + c) / K = r := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hc, Nat.zero_add]
      have hCMod : (r * K + c) % K = c := by
        rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hc]
      rw [hFlatEq]
      exact ⟨by rw [Nat.mul_assoc]; exact hLt, hDiv, by rw [hMod]; exact hRDiv,
        by rw [hMod]; exact hCMod⟩
    · intro cfg x w5d b cOut s hs
      exact (Rdna4ConvIm2colEquivalence.conv3d_im2col_gemm_transpose_exact_equivalence
        cfg x w5d b cOut s hs).1

/-! ## 4. Strict `> 24%` Disk-Size Reduction & Certified Passthrough Gate (`Gap 3` Closure) -/

/-- Exact persisted bytes for a `[16 x 64]` `BF16 two-plane` tile with `nEsc` Row-CSR escapes (`4 B` each). -/
def bf16TwoPlaneTileTotalBytes (nEsc : Nat) : Nat := 1424 + 4 * nEsc

/-- Ceiling alignment to `256` bytes matching `encode_bf16_two_plane_4bit` (`weight_slice_offset`, `aux_offset`, `scale_offset`). -/
def ceilAlign256 (n : Nat) : Nat := ((n + 255) / 256) * 256

/-- Exact persisted bytes for a `2D` `[M x K]` `BF16 two-plane(4)` tensor matching
    `engine/src/codec/swizzled_matrix_tiles.rs::encode_bf16_two_plane_4bit`:
    `weight_slice_offset = 256 B` header, `1,424 B` tiles, `256 B`-aligned `aux_offset`, `64K`-chunked
    `4 * (mPad * chunks + 1)` `row_offs`, `256 B`-aligned `scale_offset`,
    `max(16, ceilAlign16(4 * totalEsc))` Row-CSR payload, plus `320 B` (`64 B` desc + `256 B` exec meta). -/
def bf16TwoPlaneTensorDiskBytes (M K totalEsc : Nat) : Nat :=
  let nTiles      := (ceilAlign16 M / 16) * (ceilAlign64 K / 64)
  let chunks64k   := max 1 ((K + 65535) / 65536)
  let auxOffset   := ceilAlign256 (256 + nTiles * 1424)
  let rowOffsB    := 4 * (ceilAlign16 M * chunks64k + 1)
  let scaleOffset := ceilAlign256 (auxOffset + rowOffsB)
  let csrPaddedB  := max 16 (ceilAlign16 (4 * totalEsc))
  scaleOffset + csrPaddedB + 320

/-- Strict Rule-#1 selector: promotes compressed tensor ONLY when BOTH `candBytes < nativeBytes`
    (strict `<`, closing Gap 3's `≤` defect!) AND `candTime < nativeTime`, else keeps verbatim `Passthrough`. -/
def selectStrictShrinkAndSpeed (candBytes nativeBytes candTime nativeTime : Nat) : Nat × Bool :=
  if candBytes < nativeBytes ∧ candTime < nativeTime then (candBytes, true) else (nativeBytes, false)

/-- **Primary Theorem 4 (`bf16_two_plane_strict_over_24pct_disk_reduction_and_passthrough_exact`):**
    Exact integer `> 24%` disk-size reduction laws (`quantBytes * 100 < 76 * nativeBytes`,
    i.e., `< 12.16` average `bpw` including ALL escapes, row offsets, headers, and passthrough tensors):
    1. **Per-Tile Exact Threshold:** `bf16TwoPlaneTileTotalBytes nEsc * 100 < 76 * 2048 ↔ nEsc ≤ 33`
       (up to `33 / 1024 = 3.22%` escapes strictly beats `24%` reduction; `0` escapes = `30.47%`).
    2. **Strict Rule-#1 Passthrough Safety (`Gap 3` Closure):** `selectStrictShrinkAndSpeed`
       guarantees `stored <= native` unconditionally, `promoted = true -> stored < native ∧ candTime < nativeTime`,
       and `promoted = false -> stored = native`.
    3. **Universal Multi-Tensor Checkpoint `> 24%` Law:** Explicit integer condition guaranteeing
       `totalQuant * 100 < 76 * totalNative` across any mix of compressed + passthrough tensors.
    4. **Concrete `Qwen/Qwen3-8B` (`8,190,733,824` `BF16` Params) Full-Checkpoint Certificate:**
       Including all `145` passthrough `1D` norms (`613,376 B`), `254` tensor metadata headers +
       worst-case `256 B` section alignments (`254 × 1,102 B = 279,908 B`), `lm_head` `row_err`
       (`151,936 × 4 B = 607,744 B`), `row_offs`, and up to `2.5%` Row-CSR escapes across all
       `8.19B` weights, strictly achieves **`> 25.4%` (`> 24%`)** disk reduction (`12,217 MB` vs `16,381 MB`). -/
theorem bf16_two_plane_strict_over_24pct_disk_reduction_and_passthrough_exact :
    -- (1) Exact per-tile > 24% threshold (nEsc <= 33 out of 1,024 weights = 3.22%)
    (∀ nEsc : Nat,
      (bf16TwoPlaneTileTotalBytes nEsc * 100 < 76 * 2048 ↔ nEsc ≤ 33) ∧
      (nEsc = 0 → bf16TwoPlaneTileTotalBytes nEsc * 10000 < 6954 * 2048)) ∧
    -- (2) Strict Passthrough safety gate (strict < for compressed, exact = for passthrough)
    (∀ candBytes nativeBytes candTime nativeTime : Nat,
      let (stored, promoted) := selectStrictShrinkAndSpeed candBytes nativeBytes candTime nativeTime
      stored ≤ nativeBytes ∧
      (promoted = true → stored = candBytes ∧ stored < nativeBytes ∧ candTime < nativeTime) ∧
      (promoted = false → stored = nativeBytes)) ∧
    -- (3) Universal multi-tensor checkpoint > 24% reduction law
    (∀ (compTiles compEsc compRowOffs compHdrBytes passthruBytes : Nat),
      let nativeBytes := compTiles * 2048 + passthruBytes
      let quantBytes  := compTiles * 1424 + 4 * compEsc + compRowOffs + compHdrBytes + passthruBytes
      (quantBytes * 100 < 76 * nativeBytes ↔
        100 * (4 * compEsc + compRowOffs + compHdrBytes) + 24 * passthruBytes <
          13248 * compTiles)) ∧
    -- (4) Concrete Qwen/Qwen3-8B (8,190,733,824 BF16 params) > 24% full-checkpoint proof at 2.5% escapes
    (let pComp : Nat := 8190427136 -- 252 trunk + embed_tokens + lm_head (all multiples of 1024)
     let compTiles : Nat := pComp / 1024
     let pNorms : Nat := 306688     -- 145 1D RMSNorm tensors (verbatim Passthrough)
     let passthruBytes : Nat := pNorms * 2
     let compEsc25 : Nat := (pComp * 25) / 1000 -- 2.5% Row-CSR escapes!
     let compRowOffs : Nat := (36 * (4096 + 1024 + 1024 + 4096 + 12288 + 12288 + 4096) + 2 * 151936 + 254) * 4
     let compHdrAlignBytes : Nat := 254 * (320 + 256 + 255 + 255 + 16) + 151936 * 4
     let nativeBytes := compTiles * 2048 + passthruBytes
     let quantBytes  := compTiles * 1424 + 4 * compEsc25 + compRowOffs + compHdrAlignBytes + passthruBytes
     compTiles * 1024 = pComp ∧
     nativeBytes = 16381467648 ∧
     quantBytes * 100 < 76 * nativeBytes ∧
     quantBytes * 1000 < 746 * nativeBytes) := by
  refine ⟨?_, ?_, ?_, by decide⟩
  · intro nEsc
    unfold bf16TwoPlaneTileTotalBytes
    constructor
    · constructor
      · intro h; omega
      · intro h; omega
    · intro h0; omega
  · intro candBytes nativeBytes candTime nativeTime
    unfold selectStrictShrinkAndSpeed
    dsimp only []
    split
    next h =>
      exact ⟨by omega, (fun _ => ⟨rfl, h.1, h.2⟩), (fun hf => by cases hf)⟩
    next _ =>
      exact ⟨Nat.le_refl _, (fun ht => by cases ht), (fun _ => rfl)⟩
  · intro compTiles compEsc compRowOffs compHdrBytes passthruBytes
    dsimp only []
    omega

/-! ## 5. Formal Audit Closures: Non-Tautological `2:4` Bounds (`Gap 1`) & Non-Finite OR Lattice (`Gap 11`) -/

/-- Exact `L1` and `L2^2` dropped error on the two complementary indices of ANY `2:4` selector `k : Fin 6`. -/
def complementPairOfFin6 (k : Fin 6) : Nat × Nat :=
  match k.val with
  | 0 => (2, 3) -- kept (0, 1)
  | 1 => (1, 3) -- kept (0, 2)
  | 2 => (1, 2) -- kept (0, 3)
  | 3 => (0, 3) -- kept (1, 2)
  | 4 => (0, 2) -- kept (1, 3)
  | _ => (0, 1) -- kept (2, 3)

private theorem complementPairOfFin6_lt (k : Fin 6) :
    (complementPairOfFin6 k).1 < 4 ∧ (complementPairOfFin6 k).2 < 4 := by
  have hAll : ∀ j : Fin 6, (complementPairOfFin6 j).1 < 4 ∧ (complementPairOfFin6 j).2 < 4 := by
    decide
  exact hAll k

/-- Exact 2-bit IEEE-754 non-finite addition lattice (`{0: finite, 1: +Inf, 2: -Inf, 3: qNaN}`). -/
def ieeeNonFinAddCode2 (a b : Fin 4) : Fin 4 :=
  match a.val, b.val with
  | 0, _ => b
  | _, 0 => a
  | 1, 1 => ⟨1, by decide⟩ -- (+Inf) + (+Inf) = +Inf
  | 2, 2 => ⟨2, by decide⟩ -- (-Inf) + (-Inf) = -Inf
  | _, _ => ⟨3, by decide⟩ -- (+Inf) + (-Inf) = qNaN, anything + qNaN = qNaN

/-- **Primary Theorem 5 (`audit_closures_non_tautological_2of4_and_nonfinite_or_lattice_exact`):**
    Formally closes `Gap 1` and `Gap 11` identified in the audit of the existing `500` theorems:
    1. **Closes `ExactFunnelAndDirectLayout.lean:562` Tautology (`P -> P`):**
       Proves that whenever `qbActiveBit c0 + qbActiveBit c1 + qbActiveBit c2 + qbActiveBit c3 <= 2`,
       encoding the quad `(qb0, qb1, qb2, qb3)` via `encodeQuad3Mode` produces `mode00` or `mode01`
       (`<= 1` sparse hardware op, NEVER `mode10` `2` ops!).
    2. **Closes `Hadamard64AndResidualPeeling.lean:879` Hardcoded `{2, 3}` Indices:**
       For ALL `6` canonical `2:4` patterns `k : Fin 6`, the kept pair `orderedPairOfFin6 k` and
       complement pair `complementPairOfFin6 k` partition `{0, 1, 2, 3}` disjointly, and dropping
       the `2` fine-slice coordinates cuts worst-case `L1` error by `17x` (`16 * M` vs `272 * M`)
       and worst-case `L2^2` error by **`289x`** (`128` vs `36,992`, since `136 = 17 * 8` and `17^2 = 289`) over EVERY `k : Fin 6`!
    3. **Closes `bf16_two_plane_common.glsl` Non-Finite 2-Bit OR Lattice (`Gap 11`):**
       Proves `(a.val ||| b.val) = (ieeeNonFinAddCode2 a b).val` across all `16` pairs, plus
       commutativity, associativity, idempotence, and identity `0`. -/
theorem audit_closures_non_tautological_2of4_and_nonfinite_or_lattice_exact :
    -- (1) Non-tautological NVFP4 qb <= 2 -> <= 1 sparse op (never mode10)
    (∀ c0 c1 c2 c3 : Fin 16,
      qbActiveBit c0 + qbActiveBit c1 + qbActiveBit c2 + qbActiveBit c3 ≤ 2 →
      let q : QuadVec :=
        (lutNibbleSigned lutPosB c0, lutNibbleSigned lutPosB c1,
         lutNibbleSigned lutPosB c2, lutNibbleSigned lutPosB c3)
      quadNnz q ≤ 2 ∧
      (encodeQuad3Mode q = .mode00 ∨
        ∃ (k : Fin 6) (w0 w1 : Int), encodeQuad3Mode q = .mode01 (lut00ED9C84 k) w0 w1)) ∧
    -- (2) Arbitrary-subset (all 6 canonical 2:4 patterns) 256x L2^2 & 17x L1 fine-slice cut
    ((∀ k : Fin 6,
        let (i0, i1) := orderedPairOfFin6 k
        let (j0, j1) := complementPairOfFin6 k
        i0 < i1 ∧ i1 < 4 ∧ j0 < j1 ∧ j1 < 4 ∧
        i0 ≠ j0 ∧ i0 ≠ j1 ∧ i1 ≠ j0 ∧ i1 ≠ j1 ∧
        i0 + i1 + j0 + j1 = 6) ∧
     (∀ (k : Fin 6) (qHi qLo : Fin 4 → Int) (M : Int), 0 ≤ M →
        (∀ r : Fin 4, -8 ≤ qHi r ∧ qHi r ≤ 7) →
        (∀ r : Fin 4, -8 ≤ qLo r ∧ qLo r ≤ 7) →
        let j0 := (complementPairOfFin6 k).1
        let j1 := (complementPairOfFin6 k).2
        let f0 := qLo ⟨j0, (complementPairOfFin6_lt k).1⟩
        let f1 := qLo ⟨j1, (complementPairOfFin6_lt k).2⟩
        let c0 := 16 * qHi ⟨j0, (complementPairOfFin6_lt k).1⟩ + f0
        let c1 := 16 * qHi ⟨j1, (complementPairOfFin6_lt k).2⟩ + f1
        ((f0.natAbs + f1.natAbs : Nat) : Int) * M ≤ 16 * M ∧
        ((c0.natAbs + c1.natAbs : Nat) : Int) * M ≤ 272 * M ∧
        f0.natAbs * f0.natAbs + f1.natAbs * f1.natAbs ≤ 128 ∧
        c0.natAbs * c0.natAbs + c1.natAbs * c1.natAbs ≤ 36992 ∧
        289 * 128 = 36992)) ∧
    -- (3) Exact 2-bit IEEE-754 non-finite OR lattice isomorphism (all 16 cases + algebra)
    ((∀ a b : Fin 4, (a.val ||| b.val) = (ieeeNonFinAddCode2 a b).val) ∧
     (∀ a b : Fin 4, ieeeNonFinAddCode2 a b = ieeeNonFinAddCode2 b a) ∧
     (∀ a b c : Fin 4,
       ieeeNonFinAddCode2 (ieeeNonFinAddCode2 a b) c =
       ieeeNonFinAddCode2 a (ieeeNonFinAddCode2 b c)) ∧
     (∀ a : Fin 4, ieeeNonFinAddCode2 a a = a ∧ ieeeNonFinAddCode2 ⟨0, by decide⟩ a = a)) := by
  refine ⟨?_, ⟨by decide, ?_⟩, ⟨by decide, by decide, by decide, by decide⟩⟩
  · intro c0 c1 c2 c3 hLe2
    have hNz : ∀ c : Fin 16, (if lutNibbleSigned lutPosB c == 0 then 0 else 1) = qbActiveBit c := by
      decide
    have hQ : quadNnz (lutNibbleSigned lutPosB c0, lutNibbleSigned lutPosB c1,
        lutNibbleSigned lutPosB c2, lutNibbleSigned lutPosB c3) ≤ 2 := by
      unfold quadNnz
      dsimp only []
      rw [hNz c0, hNz c1, hNz c2, hNz c3]
      exact hLe2
    refine ⟨hQ, ?_⟩
    have hSpec := quad_3mode_2of4_decomposition_exact
      (lutNibbleSigned lutPosB c0, lutNibbleSigned lutPosB c1,
       lutNibbleSigned lutPosB c2, lutNibbleSigned lutPosB c3) (0, 0, 0, 0)
    by_cases h0 : quadNnz (lutNibbleSigned lutPosB c0, lutNibbleSigned lutPosB c1,
        lutNibbleSigned lutPosB c2, lutNibbleSigned lutPosB c3) = 0
    · exact Or.inl (hSpec.2.1.mp h0)
    · exact Or.inr (hSpec.2.2.1.mp ⟨by omega, hQ⟩)
  · intro k qHi qLo M hM hHi hLo
    dsimp only []
    have hj0 : (complementPairOfFin6 k).1 < 4 := (complementPairOfFin6_lt k).1
    have hj1 : (complementPairOfFin6 k).2 < 4 := (complementPairOfFin6_lt k).2
    have hf0 := hLo ⟨(complementPairOfFin6 k).1, hj0⟩
    have hf1 := hLo ⟨(complementPairOfFin6 k).2, hj1⟩
    have hh0 := hHi ⟨(complementPairOfFin6 k).1, hj0⟩
    have hh1 := hHi ⟨(complementPairOfFin6 k).2, hj1⟩
    have hf0a : (qLo ⟨(complementPairOfFin6 k).1, hj0⟩).natAbs ≤ 8 := by omega
    have hf1a : (qLo ⟨(complementPairOfFin6 k).2, hj1⟩).natAbs ≤ 8 := by omega
    have hc0a : (16 * qHi ⟨(complementPairOfFin6 k).1, hj0⟩ + qLo ⟨(complementPairOfFin6 k).1, hj0⟩).natAbs ≤ 136 := by omega
    have hc1a : (16 * qHi ⟨(complementPairOfFin6 k).2, hj1⟩ + qLo ⟨(complementPairOfFin6 k).2, hj1⟩).natAbs ≤ 136 := by omega
    have hL1F : (((qLo ⟨(complementPairOfFin6 k).1, hj0⟩).natAbs +
        (qLo ⟨(complementPairOfFin6 k).2, hj1⟩).natAbs : Nat) : Int) * M ≤ 16 * M := by
      have h1 : (((qLo ⟨(complementPairOfFin6 k).1, hj0⟩).natAbs +
          (qLo ⟨(complementPairOfFin6 k).2, hj1⟩).natAbs : Nat) : Int) ≤ 16 := by omega
      exact Int.mul_le_mul_of_nonneg_right h1 hM
    have hL1C : (((16 * qHi ⟨(complementPairOfFin6 k).1, hj0⟩ +
        qLo ⟨(complementPairOfFin6 k).1, hj0⟩).natAbs +
        (16 * qHi ⟨(complementPairOfFin6 k).2, hj1⟩ +
        qLo ⟨(complementPairOfFin6 k).2, hj1⟩).natAbs : Nat) : Int) * M ≤ 272 * M := by
      have h1 : (((16 * qHi ⟨(complementPairOfFin6 k).1, hj0⟩ +
          qLo ⟨(complementPairOfFin6 k).1, hj0⟩).natAbs +
          (16 * qHi ⟨(complementPairOfFin6 k).2, hj1⟩ +
          qLo ⟨(complementPairOfFin6 k).2, hj1⟩).natAbs : Nat) : Int) ≤ 272 := by omega
      exact Int.mul_le_mul_of_nonneg_right h1 hM
    have hSqF : (qLo ⟨(complementPairOfFin6 k).1, hj0⟩).natAbs *
        (qLo ⟨(complementPairOfFin6 k).1, hj0⟩).natAbs +
        (qLo ⟨(complementPairOfFin6 k).2, hj1⟩).natAbs *
        (qLo ⟨(complementPairOfFin6 k).2, hj1⟩).natAbs ≤ 128 := by
      have s0 := Nat.mul_le_mul hf0a hf0a
      have s1 := Nat.mul_le_mul hf1a hf1a
      omega
    have hSqC : (16 * qHi ⟨(complementPairOfFin6 k).1, hj0⟩ +
        qLo ⟨(complementPairOfFin6 k).1, hj0⟩).natAbs *
        (16 * qHi ⟨(complementPairOfFin6 k).1, hj0⟩ +
        qLo ⟨(complementPairOfFin6 k).1, hj0⟩).natAbs +
        (16 * qHi ⟨(complementPairOfFin6 k).2, hj1⟩ +
        qLo ⟨(complementPairOfFin6 k).2, hj1⟩).natAbs *
        (16 * qHi ⟨(complementPairOfFin6 k).2, hj1⟩ +
        qLo ⟨(complementPairOfFin6 k).2, hj1⟩).natAbs ≤ 36992 := by
      have s0 := Nat.mul_le_mul hc0a hc0a
      have s1 := Nat.mul_le_mul hc1a hc1a
      omega
    exact ⟨hL1F, hL1C, hSqF, hSqC, by decide⟩

/-! ## 6. `StickyAccI64` Bounded-Span Order-Independence & Dirty-Sticky Carry-Drift Separation (`Gap 5`) -/

/-- Binary merge tree over arbitrary `StickyAccI64` leaves `(acc, exp2)`. -/
inductive StickyI64Tree where
  | leaf (acc : Int) (exp2 : Int)
  | node (left right : StickyI64Tree)
  deriving Repr

/-- Exact dyadic integer value of a `StickyAccI64State` at base exponent `eBase`. -/
def i64DyadicValAt (eBase : Int) (s : StickyAccI64State) : Int :=
  if s.acc == 0 then 0 else s.acc * ((2 ^ (s.exp2 - eBase).toNat : Nat) : Int)

/-- Evaluate a `StickyI64Tree` using the exact hardware `stickyAccI64MergeU64` operator. -/
def evalStickyI64Tree : StickyI64Tree → StickyAccI64State
  | .leaf a e => stickyAccI64Canonicalize ⟨a, e⟩
  | .node l r => stickyAccI64MergeU64 (evalStickyI64Tree l) (evalStickyI64Tree r)

/-- Exact signed dyadic sum of all leaves at `eBase`. -/
def i64TreeDyadicSumAt (eBase : Int) : StickyI64Tree → Int
  | .leaf a e => if a == 0 then 0 else a * ((2 ^ (e - eBase).toNat : Nat) : Int)
  | .node l r => i64TreeDyadicSumAt eBase l + i64TreeDyadicSumAt eBase r

/-- Exact absolute dyadic sum of all leaves at `eBase`. -/
def i64TreeDyadicAbsSumAt (eBase : Int) : StickyI64Tree → Nat
  | .leaf a e => if a == 0 then 0 else a.natAbs * 2 ^ (e - eBase).toNat
  | .node l r => i64TreeDyadicAbsSumAt eBase l + i64TreeDyadicAbsSumAt eBase r

/-- Validity predicate for `StickyI64Tree` leaves relative to `eBase`. -/
def I64TreeLeavesValidAt (eBase : Int) : StickyI64Tree → Prop
  | .leaf a e => a.natAbs < i64WindowLimit ∧ (a ≠ 0 → eBase ≤ e)
  | .node l r => I64TreeLeavesValidAt eBase l ∧ I64TreeLeavesValidAt eBase r

private theorem i64_canonical_eq_canonicalize_at_base (eBase : Int) (s : StickyAccI64State)
    (hCan : StickyAccI64Canonical s)
    (hGe : s.acc ≠ 0 → eBase ≤ s.exp2)
    (hValLt : (i64DyadicValAt eBase s).natAbs < i64WindowLimit) :
    s = stickyAccI64Canonicalize ⟨i64DyadicValAt eBase s, eBase⟩ := by
  by_cases h0 : s.acc = 0
  · have hVal0 : i64DyadicValAt eBase s = 0 := by unfold i64DyadicValAt; simp [h0]
    have hExp0 : s.exp2 = 0 := hCan.2.1 h0
    rw [hVal0]
    rcases s with ⟨acc, exp2⟩
    dsimp only at h0 hExp0
    subst h0; subst hExp0
    unfold stickyAccI64Canonicalize stickyAccI64Zero
    rfl
  · have hGe' := hGe h0
    have hVal : i64DyadicValAt eBase s = s.acc * ((2 ^ (s.exp2 - eBase).toNat : Nat) : Int) := by
      unfold i64DyadicValAt; simp [h0]
    have hSpec := stickyAccI64Canonicalize_spec ⟨i64DyadicValAt eBase s, eBase⟩ hValLt
    apply stickyAccI64Canonical_eq_of_dyadic_eq s
      (stickyAccI64Canonicalize ⟨i64DyadicValAt eBase s, eBase⟩)
      (s.exp2 - eBase).toNat ((stickyAccI64Canonicalize ⟨i64DyadicValAt eBase s, eBase⟩).exp2 - eBase).toNat
      hCan hSpec.1
    · have hNzVal : i64DyadicValAt eBase s ≠ 0 := by
        rw [hVal]
        have hPowPos : (0 : Int) < ((2 ^ (s.exp2 - eBase).toNat : Nat) : Int) :=
          Int.ofNat_lt.mpr (Nat.two_pow_pos _)
        exact Int.mul_ne_zero h0 (by omega)
      have hBack := (hSpec.2.2 hNzVal).2
      rw [← hVal, hBack]
    · intro _
      have hNzVal : i64DyadicValAt eBase s ≠ 0 := by
        rw [hVal]
        have hPowPos : (0 : Int) < ((2 ^ (s.exp2 - eBase).toNat : Nat) : Int) :=
          Int.ofNat_lt.mpr (Nat.two_pow_pos _)
        exact Int.mul_ne_zero h0 (by omega)
      have hExpGe : eBase ≤ (stickyAccI64Canonicalize ⟨i64DyadicValAt eBase s, eBase⟩).exp2 :=
        (hSpec.2.2 hNzVal).1
      omega

private theorem stickyAccI64MergeU64_bounded_exact (eBase : Int) (a b : StickyAccI64State)
    (hCa : StickyAccI64Canonical a) (hCb : StickyAccI64Canonical b)
    (hGeA : a.acc ≠ 0 → eBase ≤ a.exp2) (hGeB : b.acc ≠ 0 → eBase ≤ b.exp2)
    (hAbsA : (i64DyadicValAt eBase a).natAbs < 2 ^ 60)
    (hAbsB : (i64DyadicValAt eBase b).natAbs < 2 ^ 60)
    (hAbsSum : (i64DyadicValAt eBase a + i64DyadicValAt eBase b).natAbs < 2 ^ 60) :
    let res := stickyAccI64MergeU64 a b
    StickyAccI64Canonical res ∧
    (res.acc ≠ 0 → eBase ≤ res.exp2) ∧
    i64DyadicValAt eBase res = i64DyadicValAt eBase a + i64DyadicValAt eBase b := by
  have hWin60 : (2 ^ 60 : Nat) < i64WindowLimit := by unfold i64WindowLimit; decide
  by_cases ha0 : a.acc = 0
  · have hValA0 : i64DyadicValAt eBase a = 0 := by unfold i64DyadicValAt; simp [ha0]
    have hRes : stickyAccI64MergeU64 a b = stickyAccI64Canonicalize b := by
      unfold stickyAccI64MergeU64; simp [ha0]
    have hCanB : stickyAccI64Canonicalize b = b := by
      have hBnd : b.acc.natAbs < i64WindowLimit := hCb.1
      have hSpec := stickyAccI64Canonicalize_spec b hBnd
      by_cases hb0 : b.acc = 0
      · have hbE := hCb.2.1 hb0
        have hr0 := hSpec.2.1.mp hb0
        have hrE := hSpec.1.2.1 hr0
        rcases b with ⟨bAcc, bExp⟩
        dsimp only at hb0 hbE
        subst hb0; subst hbE
        cases hq : stickyAccI64Canonicalize ⟨0, 0⟩
        simp_all
      · have hBack := (hSpec.2.2 hb0).2
        have hGe := (hSpec.2.2 hb0).1
        apply stickyAccI64Canonical_eq_of_dyadic_eq _ b ((stickyAccI64Canonicalize b).exp2 - b.exp2).toNat 0
          hSpec.1 hCb (by simpa using hBack) (fun _ => by omega)
    rw [hRes, hCanB, hValA0, Int.zero_add]
    exact ⟨hCb, hGeB, rfl⟩
  · by_cases hb0 : b.acc = 0
    · have hValB0 : i64DyadicValAt eBase b = 0 := by unfold i64DyadicValAt; simp [hb0]
      have hRes : stickyAccI64MergeU64 a b = stickyAccI64Canonicalize a := by
        unfold stickyAccI64MergeU64; simp [ha0, hb0]
      have hCanA : stickyAccI64Canonicalize a = a := by
        have hSpec := stickyAccI64Canonicalize_spec a hCa.1
        have hBack := (hSpec.2.2 ha0).2
        have hGe := (hSpec.2.2 ha0).1
        apply stickyAccI64Canonical_eq_of_dyadic_eq _ a ((stickyAccI64Canonicalize a).exp2 - a.exp2).toNat 0
          hSpec.1 hCa (by simpa using hBack) (fun _ => by omega)
      rw [hRes, hCanA, hValB0, Int.add_zero]
      exact ⟨hCa, hGeA, rfl⟩
    · have hMergeSpec := stickyAccI64MergeU64_spec a b hCa.1 hCb.1
      have hCanRes := hMergeSpec.1
      have hCore := hMergeSpec.2 ha0 hb0
      let swap : Bool := decide (b.exp2 > a.exp2)
      let hi : StickyAccI64State := if swap then b else a
      let lo : StickyAccI64State := if swap then a else b
      let d : Nat := (hi.exp2 - lo.exp2).toNat
      have hHiNe : hi.acc ≠ 0 := by
        dsimp [hi, swap]; by_cases hSw : b.exp2 > a.exp2 <;> simp [hSw, ha0, hb0]
      have hLoNe : lo.acc ≠ 0 := by
        dsimp [lo, swap]; by_cases hSw : b.exp2 > a.exp2 <;> simp [hSw, ha0, hb0]
      have hLoLeHi : lo.exp2 ≤ hi.exp2 := by
        dsimp [hi, lo, swap]; by_cases hSw : b.exp2 > a.exp2 <;> simp [hSw] <;> omega
      have hLoGeBase : eBase ≤ lo.exp2 := by
        dsimp [lo, swap]; by_cases hSw : b.exp2 > a.exp2
        · simp only [hSw, decide_true, ↓reduceIte]; exact hGeA ha0
        · simp only [hSw, decide_false, Bool.false_eq_true, ↓reduceIte]; exact hGeB hb0
      have hHiGeBase : eBase ≤ hi.exp2 := by omega
      have hHiValLt : (i64DyadicValAt eBase hi).natAbs < 2 ^ 60 := by
        dsimp [hi, swap]; by_cases hSw : b.exp2 > a.exp2
        · simp only [hSw, decide_true, ↓reduceIte]; exact hAbsB
        · simp only [hSw, decide_false, Bool.false_eq_true, ↓reduceIte]; exact hAbsA
      have hHiMulLt : hi.acc.natAbs * 2 ^ d < 2 ^ 60 := by
        have hValHi : (i64DyadicValAt eBase hi).natAbs = hi.acc.natAbs * 2 ^ (hi.exp2 - eBase).toNat := by
          unfold i64DyadicValAt; simp [hHiNe, Int.natAbs_mul]
        have hdLe : d ≤ (hi.exp2 - eBase).toNat := by dsimp [d]; omega
        have hPowLe : 2 ^ d ≤ 2 ^ (hi.exp2 - eBase).toNat := Nat.pow_le_pow_right (by omega) hdLe
        exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_left hi.acc.natAbs hPowLe) (hValHi ▸ hHiValLt)
      have hMsbLt : natMsb hi.acc.natAbs + d ≤ 59 := by
        have hMsb := natMsb_spec hi.acc.natAbs (Int.natAbs_pos.mpr hHiNe)
        have hPow : 2 ^ (natMsb hi.acc.natAbs + d) < 2 ^ 60 := by
          rw [Nat.pow_add]
          exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right (2 ^ d) hMsb.1) hHiMulLt
        rcases Nat.lt_or_ge (natMsb hi.acc.natAbs + d) 60 with hLt | h60
        · omega
        · have hContra := Nat.pow_le_pow_right (by omega : 0 < 2) h60
          omega
      let r := stickySignMagMergeCore 62 hi.acc lo.acc d
      have hFits : r.fits = true := by
        dsimp [r, stickySignMagMergeCore]
        have hH : natMsb hi.acc.natAbs < 60 := by omega
        have hHead : (if natMsb hi.acc.natAbs < 60 then 60 - natMsb hi.acc.natAbs else 0) =
            60 - natMsb hi.acc.natAbs := by simp [hH]
        simp [hHead]; omega
      have hShHi : r.shHi = d := by
        dsimp [r, stickySignMagMergeCore] at hFits ⊢
        simp only [hFits, ↓reduceIte]
      have hSumScaled : (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc) *
          ((2 ^ (lo.exp2 - eBase).toNat : Nat) : Int) =
          i64DyadicValAt eBase a + i64DyadicValAt eBase b := by
        have hExpAdd : d + (lo.exp2 - eBase).toNat = (hi.exp2 - eBase).toNat := by dsimp [d]; omega
        have hPowMul : ((2 ^ d : Nat) : Int) * ((2 ^ (lo.exp2 - eBase).toNat : Nat) : Int) =
            ((2 ^ (hi.exp2 - eBase).toNat : Nat) : Int) := by
          rw [← Int.natCast_mul, ← Nat.pow_add, hExpAdd]
        have hDist : (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc) *
            ((2 ^ (lo.exp2 - eBase).toNat : Nat) : Int) =
            hi.acc * ((2 ^ (hi.exp2 - eBase).toNat : Nat) : Int) +
            lo.acc * ((2 ^ (lo.exp2 - eBase).toNat : Nat) : Int) := by
          rw [Int.add_mul, Int.mul_assoc, hPowMul]
        rw [hDist]
        unfold i64DyadicValAt
        dsimp [hi, lo, swap]
        by_cases hSw : b.exp2 > a.exp2
        · simp [hSw, ha0, hb0, Int.add_comm]
        · simp [hSw, ha0, hb0]
      have hAbsRaw : (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc).natAbs < 2 ^ 60 := by
        have h1 : (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc).natAbs ≤
            ((hi.acc * ((2 ^ d : Nat) : Int) + lo.acc) *
              ((2 ^ (lo.exp2 - eBase).toNat : Nat) : Int)).natAbs := by
          rw [Int.natAbs_mul]
          have hP : 1 ≤ ((2 ^ (lo.exp2 - eBase).toNat : Nat) : Int).natAbs := by
            have := Nat.two_pow_pos (lo.exp2 - eBase).toNat; omega
          exact Nat.le_mul_of_pos_right _ (by omega)
        rw [hSumScaled] at h1
        exact Nat.lt_of_le_of_lt h1 hAbsSum
      have hHiAccLt : hi.acc.natAbs < i64WindowLimit := by
        dsimp [hi, swap]; by_cases hSw : b.exp2 > a.exp2
        · simp only [hSw, decide_true, ↓reduceIte]; exact hCb.1
        · simp only [hSw, decide_false, Bool.false_eq_true, ↓reduceIte]; exact hCa.1
      have hLoAccLt : lo.acc.natAbs < i64WindowLimit := by
        dsimp [lo, swap]; by_cases hSw : b.exp2 > a.exp2
        · simp only [hSw, decide_true, ↓reduceIte]; exact hCa.1
        · simp only [hSw, decide_false, Bool.false_eq_true, ↓reduceIte]; exact hCb.1
      have hShrOvf0 : r.shrOvf = 0 := by
        have hAbsEq : r.absSum = (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc).natAbs := by
          dsimp [r, stickySignMagMergeCore] at hFits ⊢
          have hH : natMsb hi.acc.natAbs < 60 := by omega
          have hFd : d ≤ 60 - natMsb hi.acc.natAbs := by omega
          simp only [hH, ↓reduceIte, decide_eq_true_eq, hFd]
          have h2pow : ((2 ^ d : Nat) : Int) = (2 : Int) ^ d := Int.natCast_pow 2 d
          have hPPos : (0 : Int) < (2 : Int) ^ d := h2pow ▸ Int.ofNat_lt.mpr (Nat.two_pow_pos d)
          have hProdAbs : (hi.acc * (2 : Int) ^ d).natAbs = hi.acc.natAbs * 2 ^ d := by
            rw [← h2pow, Int.natAbs_mul]; rfl
          by_cases hNegHi : hi.acc < 0
          · have hProdNeg : hi.acc * (2 : Int) ^ d < 0 := Int.mul_neg_of_neg_of_pos hNegHi hPPos
            have hProdEq : hi.acc * (2 : Int) ^ d = -((hi.acc.natAbs * 2 ^ d : Nat) : Int) := by
              rw [← hProdAbs]; omega
            by_cases hNegLo : lo.acc < 0
            · have hLoEq : lo.acc = -((lo.acc.natAbs : Nat) : Int) := by omega
              simp only [hNegHi, hNegLo, decide_true, beq_self_eq_true, ↓reduceIte]
              rw [hProdEq, hLoEq]
              omega
            · have hLoEq : lo.acc = ((lo.acc.natAbs : Nat) : Int) := by omega
              have hTF : (true == false) = false := rfl
              simp only [hNegHi, hNegLo, decide_true, decide_false, hTF, Bool.false_eq_true, ↓reduceIte]
              by_cases hLe : lo.acc.natAbs ≤ hi.acc.natAbs * 2 ^ d
              · simp only [hLe, ↓reduceIte]; rw [hProdEq, hLoEq]; omega
              · simp only [hLe, ↓reduceIte]; rw [hProdEq, hLoEq]; omega
          · have hProdNonNeg : 0 ≤ hi.acc * (2 : Int) ^ d := Int.mul_nonneg (by omega) (by omega)
            have hProdEq : hi.acc * (2 : Int) ^ d = ((hi.acc.natAbs * 2 ^ d : Nat) : Int) := by
              rw [← hProdAbs]; omega
            by_cases hNegLo : lo.acc < 0
            · have hLoEq : lo.acc = -((lo.acc.natAbs : Nat) : Int) := by omega
              have hFT : (false == true) = false := rfl
              simp only [hNegHi, hNegLo, decide_false, decide_true, hFT, Bool.false_eq_true, ↓reduceIte]
              by_cases hLe : lo.acc.natAbs ≤ hi.acc.natAbs * 2 ^ d
              · simp only [hLe, ↓reduceIte]; rw [hProdEq, hLoEq]; omega
              · simp only [hLe, ↓reduceIte]; rw [hProdEq, hLoEq]; omega
            · have hLoEq : lo.acc = ((lo.acc.natAbs : Nat) : Int) := by omega
              simp only [hNegHi, hNegLo, decide_false, beq_self_eq_true, ↓reduceIte]
              rw [hProdEq, hLoEq]
              omega
        have hLt62 : r.absSum < 2 ^ 62 := by
          rw [hAbsEq]; exact Nat.lt_trans hAbsRaw (by decide)
        have hOvfDef : r.shrOvf = if r.absSum ≥ 2 ^ 63 then 2 else if r.absSum ≥ 2 ^ 62 then 1 else 0 := rfl
        rw [hOvfDef]
        have hNot63 : ¬(r.absSum ≥ 2 ^ 63) := by omega
        have hNot62 : ¬(r.absSum ≥ 2 ^ 62) := by omega
        simp [hNot63, hNot62]
      have hNormEq : r.normSum = hi.acc * ((2 ^ d : Nat) : Int) + lo.acc := by
        have h1 := hCore.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
        change r.normSum = stickyShr (d - r.shHi + r.shrOvf) (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc) at h1
        rw [hShHi, Nat.sub_self, hShrOvf0, Nat.zero_add] at h1
        simpa [stickyShr] using h1
      have hMergeForm : stickyAccI64MergeU64 a b =
          if r.normMag == 0 then stickyAccI64Zero
          else stickyAccI64Canonicalize ⟨r.normSum, lo.exp2⟩ := by
        unfold stickyAccI64MergeU64
        have haF : (a.acc == 0) = false := beq_false_of_ne ha0
        have hbF : (b.acc == 0) = false := beq_false_of_ne hb0
        simp only [haF, hbF, Bool.false_eq_true, ↓reduceIte]
        change (if r.normMag == 0 then stickyAccI64Zero
          else stickyAccI64Canonicalize ⟨r.normSum, (if r.fits then lo.exp2 else hi.exp2 - (r.headroom : Int) - 1) + (r.shrOvf : Int)⟩) = _
        rw [hFits, hShrOvf0]
        simp
      have hNormAbs : r.normSum.natAbs = r.normMag :=
        (stickySignMagMergeCore_exact 62 (by omega) hi.acc lo.acc hHiNe
          hHiAccLt hLoAccLt d).2.2.2.2.2.2.2.2.2.1
      rw [hMergeForm]
      by_cases hZ : r.normMag = 0
      · simp only [hZ, beq_self_eq_true, ↓reduceIte]
        have hSum0 : hi.acc * ((2 ^ d : Nat) : Int) + lo.acc = 0 := by
          have : r.normSum.natAbs = 0 := by rw [hNormAbs, hZ]
          rw [← hNormEq]; exact Int.natAbs_eq_zero.mp this
        rw [← hSumScaled, hSum0, Int.zero_mul]
        exact ⟨by unfold StickyAccI64Canonical stickyAccI64Zero i64WindowLimit; decide,
          fun hf => False.elim (hf rfl), by unfold i64DyadicValAt stickyAccI64Zero; rfl⟩
      · have hZF : (r.normMag == 0) = false := beq_false_of_ne hZ
        simp only [hZF, Bool.false_eq_true, ↓reduceIte]
        have hNormLt : r.normSum.natAbs < i64WindowLimit := by
          rw [hNormEq]; exact Nat.lt_trans hAbsRaw hWin60
        have hNormNe : r.normSum ≠ 0 := by
          intro h0; apply hZ; rw [← hNormAbs, h0]; rfl
        have hCSpec := stickyAccI64Canonicalize_spec ⟨r.normSum, lo.exp2⟩ hNormLt
        have hResNe : (stickyAccI64Canonicalize ⟨r.normSum, lo.exp2⟩).acc ≠ 0 :=
          fun h0 => hNormNe (hCSpec.2.1.mpr h0)
        have hExpGeLo : lo.exp2 ≤ (stickyAccI64Canonicalize ⟨r.normSum, lo.exp2⟩).exp2 :=
          (hCSpec.2.2 hNormNe).1
        have hResGe : eBase ≤ (stickyAccI64Canonicalize ⟨r.normSum, lo.exp2⟩).exp2 := by omega
        have hBack : (stickyAccI64Canonicalize ⟨r.normSum, lo.exp2⟩).acc *
            ((2 ^ ((stickyAccI64Canonicalize ⟨r.normSum, lo.exp2⟩).exp2 - lo.exp2).toNat : Nat) : Int) =
            r.normSum := (hCSpec.2.2 hNormNe).2
        refine ⟨hCSpec.1, fun _ => hResGe, ?_⟩
        have hLhsDef : i64DyadicValAt eBase (stickyAccI64Canonicalize ⟨r.normSum, lo.exp2⟩) =
            (stickyAccI64Canonicalize ⟨r.normSum, lo.exp2⟩).acc *
              ((2 ^ ((stickyAccI64Canonicalize ⟨r.normSum, lo.exp2⟩).exp2 - eBase).toNat : Nat) : Int) := by
          unfold i64DyadicValAt; simp [hResNe]
        rw [hLhsDef]
        have hExpSplit : ((stickyAccI64Canonicalize ⟨r.normSum, lo.exp2⟩).exp2 - eBase).toNat =
            ((stickyAccI64Canonicalize ⟨r.normSum, lo.exp2⟩).exp2 - lo.exp2).toNat + (lo.exp2 - eBase).toNat := by
          omega
        rw [hExpSplit, Nat.pow_add, Int.natCast_mul, ← Int.mul_assoc, hBack, hNormEq, hSumScaled]

private theorem evalStickyI64Tree_bounded_exact (eBase : Int) (t : StickyI64Tree)
    (hValid : I64TreeLeavesValidAt eBase t)
    (hAbs : i64TreeDyadicAbsSumAt eBase t < 2 ^ 60) :
    let res := evalStickyI64Tree t
    StickyAccI64Canonical res ∧
    (res.acc ≠ 0 → eBase ≤ res.exp2) ∧
    i64DyadicValAt eBase res = i64TreeDyadicSumAt eBase t ∧
    (i64TreeDyadicSumAt eBase t).natAbs ≤ i64TreeDyadicAbsSumAt eBase t := by
  induction t with
  | leaf a e =>
    rcases hValid with ⟨hALt, hGe⟩
    have hSpec := stickyAccI64Canonicalize_spec ⟨a, e⟩ hALt
    dsimp only [evalStickyI64Tree, i64TreeDyadicSumAt, i64TreeDyadicAbsSumAt] at *
    by_cases ha0 : a = 0
    · have hr0 : (stickyAccI64Canonicalize ⟨a, e⟩).acc = 0 := hSpec.2.1.mp ha0
      refine ⟨hSpec.1, fun hn => False.elim (hn hr0), ?_, by simp [ha0]⟩
      unfold i64DyadicValAt
      rw [hr0]
      simp [ha0]
    · have hrNe : (stickyAccI64Canonicalize ⟨a, e⟩).acc ≠ 0 := fun h0 => ha0 (hSpec.2.1.mpr h0)
      have hGe' := hGe ha0
      have hExpGe := (hSpec.2.2 ha0).1
      have hBack := (hSpec.2.2 ha0).2
      refine ⟨hSpec.1, fun _ => by omega, ?_, ?_⟩
      · unfold i64DyadicValAt
        simp only [hrNe, ha0, beq_iff_eq, ↓reduceIte]
        have hESplit : ((stickyAccI64Canonicalize ⟨a, e⟩).exp2 - eBase).toNat =
            ((stickyAccI64Canonicalize ⟨a, e⟩).exp2 - e).toNat + (e - eBase).toNat := by omega
        rw [hESplit, Nat.pow_add, Int.natCast_mul, ← Int.mul_assoc, hBack]
      · simp only [ha0, beq_iff_eq, ↓reduceIte, Int.natAbs_mul]
        exact Nat.le_refl _
  | node l r ihl ihr =>
    rcases hValid with ⟨hVl, hVr⟩
    dsimp only [i64TreeDyadicAbsSumAt] at hAbs
    have hL := ihl hVl (by omega)
    have hR := ihr hVr (by omega)
    have hAbsL : (i64DyadicValAt eBase (evalStickyI64Tree l)).natAbs < 2 ^ 60 := by
      rw [hL.2.2.1]; omega
    have hAbsR : (i64DyadicValAt eBase (evalStickyI64Tree r)).natAbs < 2 ^ 60 := by
      rw [hR.2.2.1]; omega
    have hTri : (i64TreeDyadicSumAt eBase l + i64TreeDyadicSumAt eBase r).natAbs ≤
        i64TreeDyadicAbsSumAt eBase l + i64TreeDyadicAbsSumAt eBase r :=
      Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add hL.2.2.2 hR.2.2.2)
    have hAbsSum : (i64DyadicValAt eBase (evalStickyI64Tree l) +
        i64DyadicValAt eBase (evalStickyI64Tree r)).natAbs < 2 ^ 60 := by
      rw [hL.2.2.1, hR.2.2.1]; omega
    have hM := stickyAccI64MergeU64_bounded_exact eBase (evalStickyI64Tree l) (evalStickyI64Tree r)
      hL.1 hR.1 hL.2.1 hR.2.1 hAbsL hAbsR hAbsSum
    refine ⟨hM.1, hM.2.1, ?_, hTri⟩
    change i64DyadicValAt eBase (stickyAccI64MergeU64 (evalStickyI64Tree l) (evalStickyI64Tree r)) =
      i64TreeDyadicSumAt eBase l + i64TreeDyadicSumAt eBase r
    rw [hM.2.2, hL.2.2.1, hR.2.2.1]

/-- **Primary Theorem 6 (`sticky_i64_bounded_span_order_independence_and_carry_drift_exact`):**
    Formally closes `Gap 5` (order-independence of `StickyAccI64` across arbitrary merge trees
    vs dirty-sticky `1 + 1 = 2` carry-drift separation beyond the `60`-bit window):
    1. **Exact Bounded-Span Order-Independence:** For ANY two binary merge trees `t1, t2` whose
       leaves satisfy `i64TreeDyadicAbsSumAt eBase t < 2^60` (covering `BF16 × BF16` over `<= 40`
       octaves and `<= 1,024` tiles without sticky bit loss) and have equal exact dyadic sum,
       `evalStickyI64Tree t1 = evalStickyI64Tree t2` bit-for-bit identically (`0` Split-K or
       subgroup/workgroup order drift!).
    2. **Dirty-Sticky `1 + 1 = 2` Carry-Drift Separation Witness:** Explicitly proves that once
       terms span `> 62` octaves so two sticky LSBs collide (`(3 << 59) + 1` and `(5 << 58) + 1`),
       merging the two dirty `StickyAccI64` states carries `1 + 1 = 2` into bit `1` (`≠ 1`),
       proving why canonical reduction scheduling (`reduceTree8`) is mathematically mandatory
       beyond the `60`-bit unrounded window! -/
theorem sticky_i64_bounded_span_order_independence_and_carry_drift_exact :
    -- (1) Universal bounded-span (< 2^60) order-independence of StickyAccI64 merge trees
    (∀ (eBase : Int) (t1 t2 : StickyI64Tree),
      I64TreeLeavesValidAt eBase t1 →
      I64TreeLeavesValidAt eBase t2 →
      i64TreeDyadicAbsSumAt eBase t1 < 2 ^ 60 →
      i64TreeDyadicAbsSumAt eBase t2 < 2 ^ 60 →
      i64TreeDyadicSumAt eBase t1 = i64TreeDyadicSumAt eBase t2 →
      i64DyadicValAt eBase (evalStickyI64Tree t1) = i64TreeDyadicSumAt eBase t1 ∧
      evalStickyI64Tree t1 = evalStickyI64Tree t2) ∧
    -- (2) Concrete >62-octave dirty-sticky (1 + 1 = 2) carry-drift separation witness
    (let a : StickyAccI64State := ⟨3 * (2 ^ 59 : Int) + 1, 0⟩
     let b : StickyAccI64State := ⟨5 * (2 ^ 58 : Int) + 1, 0⟩
     let m := stickyAccI64MergeU64 a b
     a.acc.natAbs < i64WindowLimit ∧
     b.acc.natAbs < i64WindowLimit ∧
     m = ⟨11 * (2 ^ 57 : Int) + 1, 1⟩ ∧
     (a.acc + b.acc) = 11 * (2 ^ 58 : Int) + 2 ∧
     m.acc * 2 = 11 * (2 ^ 58 : Int) + 2 ∧
     m.acc * 2 ≠ 11 * (2 ^ 58 : Int) + 1) := by
  constructor
  · intro eBase t1 t2 hV1 hV2 hA1 hA2 hSumEq
    have h1 := evalStickyI64Tree_bounded_exact eBase t1 hV1 hA1
    have h2 := evalStickyI64Tree_bounded_exact eBase t2 hV2 hA2
    have hWin60 : (2 ^ 60 : Nat) < i64WindowLimit := by unfold i64WindowLimit; decide
    have hVLt1 : (i64DyadicValAt eBase (evalStickyI64Tree t1)).natAbs < i64WindowLimit := by
      rw [h1.2.2.1]; omega
    have hVLt2 : (i64DyadicValAt eBase (evalStickyI64Tree t2)).natAbs < i64WindowLimit := by
      rw [h2.2.2.1]; omega
    have hC1 := i64_canonical_eq_canonicalize_at_base eBase (evalStickyI64Tree t1) h1.1 h1.2.1 hVLt1
    have hC2 := i64_canonical_eq_canonicalize_at_base eBase (evalStickyI64Tree t2) h2.1 h2.2.1 hVLt2
    refine ⟨h1.2.2.1, ?_⟩
    rw [hC1, hC2, h1.2.2.1, h2.2.2.1, hSumEq]
  · decide

end LosslessSparseInt4.UniversalBf16DisjointTwoPlaneFormat

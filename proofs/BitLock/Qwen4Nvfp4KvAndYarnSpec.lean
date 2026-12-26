/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
BitLock/Qwen4Nvfp4KvAndYarnSpec.lean

Pure `Init`-only Lean `4.35.0` formalization (`0` `sorry`, `0` `admit`, `0` `native_decide`)
of `Qwen3.8-Flash-Next-NVFP4` §5 `NVFP4` SoA `148 B/head` KV cache, zero-division tie-to-even
quantization, `UE4M3` NaN-ban clamping, `StickyAccI64` `Q·K^T` block merge bounds, `8,256`-slot
MTP sink-safe ring routing, `uvec2` `1M`-context offset safety, and interleaved `M-RoPE [11,11,10]`
(`Core Rule 13`, Slice `L5`).

Reuses `InSint8`, `InSint32`, `InStickyI64` from `NextGenSubtractiveRadix128` and `decodeE2m1Twice`
from `NextGenNvfp4E2M1Delta4ScalesSpec` with zero duplicate primitives.
-/

import BitLock.NextGenNvfp4E2M1Delta4ScalesSpec

namespace BitLock.Qwen4Nvfp4KvAndYarnSpec

open BitLock.NextGenSubtractiveRadix128
open BitLock.NextGenNvfp4E2M1Delta4ScalesSpec

/-! ## Part 1: Zero-Div `s2` Exponent Bounds, `UE4M3` No-NaN Clamp, and Tie-to-Even `E2M1` Quant -/

/-- Exact doubled `E2M1` non-negative magnitudes (`2 * val`) for indices `0..7`:
    `[0, 1, 2, 3, 4, 6, 8, 12]`, equal to `decodeE2m1Twice` on `k < 8`. -/
def e2m1MagTwice (k : Nat) : Nat :=
  match k with
  | 0 => 0
  | 1 => 1
  | 2 => 2
  | 3 => 3
  | 4 => 4
  | 5 => 6
  | 6 => 8
  | _ => 12

/-- Zero-division, tie-to-even `E2M1` magnitude encoder using cross-multiplied midpoints
    `[1, 3, 5, 7, 10, 14, 20] = 4 * {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0}`.
    Uses `≤` at even outputs (`0, 2, 4, 6`) and `<` at odd outputs (`1, 3, 5, 7`). -/
def quantizeE2m1MagTieEven (lhs scale : Nat) : Nat :=
  if lhs ≤ 1 * scale then 0
  else if lhs < 3 * scale then 1
  else if lhs ≤ 5 * scale then 2
  else if lhs < 7 * scale then 3
  else if lhs ≤ 10 * scale then 4
  else if lhs < 14 * scale then 5
  else if lhs ≤ 20 * scale then 6
  else 7

/-- Scaled absolute distance `|2 * lhs - 4 * e2m1MagTwice(k) * scale|` (integer, zero division). -/
def scaledE2m1Dist (lhs scale k : Nat) : Nat :=
  let a := 2 * lhs
  let b := 4 * e2m1MagTwice k * scale
  if a ≥ b then a - b else b - a

/-- Clamp a candidate `UE4M3` (`E4M3FN` non-negative) byte strictly into `0x00..0x7E`,
    banning `0x7F` (NaN) and `0xFF` (negative NaN). -/
def clampUe4m3NoNan (b : Nat) : Nat :=
  min (b % 128) 0x7E

/-- Exact unsigned integer value of `UE4M3` byte `0x7E` (`exp=15, mant=6` → `14 * 2^5 = 448`). -/
def ue4m3MaxValue : Nat := (8 + 6) * 2 ^ (15 - 10)

/-- Zero-division power-of-2 `s2` scaled mantissa check for `BF16` (`m8 ∈ [128, 255]`). -/
def bf16ZeroDivS2Mant (m8 : Nat) : Nat :=
  if 16 * m8 > 2688 then 8 * m8 else 16 * m8

/-- Zero-division power-of-2 `s2` scaled mantissa check for `FP32` (`m24 ∈ [2^23, 2^24 - 1]`). -/
def fp32ZeroDivS2Mant (m24 : Nat) : Nat :=
  if m24 > 0xA80000 then m24 / 2 else m24

private theorem quantizeE2m1MagTieEven_nearest (lhs scale j : Nat) (hj : j < 8) :
    scaledE2m1Dist lhs scale (quantizeE2m1MagTieEven lhs scale) ≤ scaledE2m1Dist lhs scale j := by
  have hCases : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 ∨ j = 4 ∨ j = 5 ∨ j = 6 ∨ j = 7 := by omega
  have hBound :
      (quantizeE2m1MagTieEven lhs scale = 0 ∧ lhs ≤ 1 * scale) ∨
      (quantizeE2m1MagTieEven lhs scale = 1 ∧ 1 * scale < lhs ∧ lhs < 3 * scale) ∨
      (quantizeE2m1MagTieEven lhs scale = 2 ∧ 3 * scale ≤ lhs ∧ lhs ≤ 5 * scale) ∨
      (quantizeE2m1MagTieEven lhs scale = 3 ∧ 5 * scale < lhs ∧ lhs < 7 * scale) ∨
      (quantizeE2m1MagTieEven lhs scale = 4 ∧ 7 * scale ≤ lhs ∧ lhs ≤ 10 * scale) ∨
      (quantizeE2m1MagTieEven lhs scale = 5 ∧ 10 * scale < lhs ∧ lhs < 14 * scale) ∨
      (quantizeE2m1MagTieEven lhs scale = 6 ∧ 14 * scale ≤ lhs ∧ lhs ≤ 20 * scale) ∨
      (quantizeE2m1MagTieEven lhs scale = 7 ∧ 20 * scale < lhs) := by
    unfold quantizeE2m1MagTieEven
    by_cases h1 : lhs ≤ 1 * scale
    · exact Or.inl ⟨by rw [Nat.one_mul] at h1 ⊢; simp [h1], h1⟩
    · by_cases h2 : lhs < 3 * scale
      · exact Or.inr (Or.inl ⟨by rw [Nat.one_mul] at h1 ⊢; simp [h1, h2], by omega, h2⟩)
      · by_cases h3 : lhs ≤ 5 * scale
        · exact Or.inr (Or.inr (Or.inl ⟨by rw [Nat.one_mul] at h1 ⊢; simp [h1, h2, h3], by omega, h3⟩))
        · by_cases h4 : lhs < 7 * scale
          · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨by rw [Nat.one_mul] at h1 ⊢; simp [h1, h2, h3, h4], by omega, h4⟩)))
          · by_cases h5 : lhs ≤ 10 * scale
            · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by rw [Nat.one_mul] at h1 ⊢; simp [h1, h2, h3, h4, h5], by omega, h5⟩))))
            · by_cases h6 : lhs < 14 * scale
              · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by rw [Nat.one_mul] at h1 ⊢; simp [h1, h2, h3, h4, h5, h6], by omega, h6⟩)))))
              · by_cases h7 : lhs ≤ 20 * scale
                · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by rw [Nat.one_mul] at h1 ⊢; simp [h1, h2, h3, h4, h5, h6, h7], by omega, h7⟩))))))
                · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨by rw [Nat.one_mul] at h1 ⊢; simp [h1, h2, h3, h4, h5, h6, h7], by omega⟩))))))
  rcases hBound with ⟨hk, hb⟩ | ⟨hk, hb1, hb2⟩ | ⟨hk, hb1, hb2⟩ | ⟨hk, hb1, hb2⟩ |
                     ⟨hk, hb1, hb2⟩ | ⟨hk, hb1, hb2⟩ | ⟨hk, hb1, hb2⟩ | ⟨hk, hb⟩ <;>
    rw [hk] <;>
    rcases hCases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    simp only [scaledE2m1Dist, e2m1MagTwice] <;>
    repeat (first | split | omega)

/-- Theorem 1 (`L5a`): Zero-division `s2` keeps `100%` of `BF16` & `FP32` mantissas inside
    `(1344, 2688]` (zero clipping; `FP32` floor `≥ 0x540000`, exact dyadic `> 0x540000`),
    `clampUe4m3NoNan` strictly forbids NaN `0x7F`/`0xFF`, `max(E2M1) * max(UE4M3) = 6 * 448 = 2688`,
    and `quantizeE2m1MagTieEven` selects a globally nearest `E2M1` code with exact round-to-even
    tie breaking across all `7` midpoints. -/
theorem nvfp4_kv_quant_zero_div_midpoint_tie_even_and_ue4m3_no_nan_exact
    (m8 m24 rawByte lhs scale : Nat)
    (hm8Lo : 128 ≤ m8) (hm8Hi : m8 ≤ 255)
    (hm24Lo : 0x800000 ≤ m24) (hm24Hi : m24 ≤ 0xFFFFFF)
    (hscale : scale > 0) :
    (1344 < bf16ZeroDivS2Mant m8 ∧ bf16ZeroDivS2Mant m8 ≤ 2688) ∧
    (0x540000 ≤ fp32ZeroDivS2Mant m24 ∧ fp32ZeroDivS2Mant m24 ≤ 0xA80000) ∧
    (0xA80000 < (if m24 > 0xA80000 then m24 else 2 * m24)) ∧
    (clampUe4m3NoNan rawByte ≤ 0x7E ∧ clampUe4m3NoNan rawByte ≠ 0x7F ∧ clampUe4m3NoNan rawByte ≠ 0xFF) ∧
    (6 * ue4m3MaxValue = 2688) ∧
    (let k := quantizeE2m1MagTieEven lhs scale
     k < 8 ∧
     (∀ j : Nat, j < 8 → scaledE2m1Dist lhs scale k ≤ scaledE2m1Dist lhs scale j) ∧
     (quantizeE2m1MagTieEven (1 * scale) scale = 0) ∧
     (quantizeE2m1MagTieEven (3 * scale) scale = 2) ∧
     (quantizeE2m1MagTieEven (5 * scale) scale = 2) ∧
     (quantizeE2m1MagTieEven (7 * scale) scale = 4) ∧
     (quantizeE2m1MagTieEven (10 * scale) scale = 4) ∧
     (quantizeE2m1MagTieEven (14 * scale) scale = 6) ∧
     (quantizeE2m1MagTieEven (20 * scale) scale = 6)) := by
  refine ⟨?_, ?_, ?_, ?_, by decide, ?_, fun j hj => quantizeE2m1MagTieEven_nearest lhs scale j hj,
          ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold bf16ZeroDivS2Mant; split <;> omega
  · unfold fp32ZeroDivS2Mant; split <;> omega
  · split <;> omega
  · unfold clampUe4m3NoNan; omega
  · unfold quantizeE2m1MagTieEven
    repeat (first | split | decide | omega)
  · unfold quantizeE2m1MagTieEven; repeat (first | split | omega)
  · unfold quantizeE2m1MagTieEven; repeat (first | split | omega)
  · unfold quantizeE2m1MagTieEven; repeat (first | split | omega)
  · unfold quantizeE2m1MagTieEven; repeat (first | split | omega)
  · unfold quantizeE2m1MagTieEven; repeat (first | split | omega)
  · unfold quantizeE2m1MagTieEven; repeat (first | split | omega)
  · unfold quantizeE2m1MagTieEven; repeat (first | split | omega)

/-! ## Part 2: `Q·K^T` Block-16 `i32` Dot Bounds & `StickyAccI64` Cross-Block Merge Safety -/

/-- Exact worst-case `16`-element `E2M1_DOUBLED_SIGNED × BF16_mant8` block dot bound:
    `16 * 12 * 255 = 48,960`. -/
def kvBlock16DotMax : Int := 16 * 12 * 255

/-- Exact worst-case block-16 dot multiplied by `UE4M3` significand `≤ 15`: `734,400`. -/
def kvBlock16ScaledDotMax : Int := kvBlock16DotMax * 15

/-- Theorem 2 (`L5b`): Block-16 `Q·K^T` dot and its `UE4M3` mantissa product fit strictly inside
    `InSint32`, while a `15`-octave `UE4M3` cross-block span (`D = 256`, `16` blocks) overflows
    signed `i32` (`24,064,819,200 > 2^31`) yet fits with `27`+ guard bits inside `InStickyI64`.
    Also confirms `decodeE2m1Twice` matches `[-12, 12]` and `1 / sqrt(256) = 1 / 16 = 2^(-4)`. -/
theorem nvfp4_kv_qk_dot_i32_block_and_sticky_i64_merge_no_overflow
    (nib : Nat) (hnib : nib < 16) (qMant8 : Int) (hqLo : -255 ≤ qMant8) (hqHi : qMant8 ≤ 255)
    (sbMant : Nat) (hsb : sbMant ≤ 15) (sbExpDelta : Nat) (hexp : sbExpDelta ≤ 15) :
    let prod := decodeE2m1Twice nib * qMant8
    (-3060 ≤ prod ∧ prod ≤ 3060) ∧
    InSint32 kvBlock16DotMax ∧
    InSint32 (-kvBlock16DotMax) ∧
    InSint32 kvBlock16ScaledDotMax ∧
    InSint32 (-kvBlock16ScaledDotMax) ∧
    (kvBlock16DotMax * (sbMant : Int) ≤ kvBlock16ScaledDotMax) ∧
    (¬ InSint32 (kvBlock16ScaledDotMax * (2 ^ 15 : Int))) ∧
    InStickyI64 (kvBlock16ScaledDotMax * (2 ^ 15 : Int)) ∧
    InStickyI64 (-(kvBlock16ScaledDotMax * (2 ^ 15 : Int))) ∧
    InStickyI64 (16 * kvBlock16ScaledDotMax * (2 ^ sbExpDelta : Int)) ∧
    (16 * 16 = 256 ∧ 2 ^ 4 = 16) := by
  have hNib := (nvfp4_e2m1_bitplane_split_and_twice_value_exact nib hnib).2.2.2.2.1
  have hProdLo : -3060 ≤ decodeE2m1Twice nib * qMant8 := by
    have hAbs : (decodeE2m1Twice nib).natAbs ≤ 12 := by omega
    have hQAbs : qMant8.natAbs ≤ 255 := by omega
    have hMul : (decodeE2m1Twice nib * qMant8).natAbs ≤ 12 * 255 := by
      rw [Int.natAbs_mul]; exact Nat.mul_le_mul hAbs hQAbs
    omega
  have hProdHi : decodeE2m1Twice nib * qMant8 ≤ 3060 := by
    have hAbs : (decodeE2m1Twice nib).natAbs ≤ 12 := by omega
    have hQAbs : qMant8.natAbs ≤ 255 := by omega
    have hMul : (decodeE2m1Twice nib * qMant8).natAbs ≤ 12 * 255 := by
      rw [Int.natAbs_mul]; exact Nat.mul_le_mul hAbs hQAbs
    omega
  have hPowLe : (2 ^ sbExpDelta : Nat) ≤ 2 ^ 15 := Nat.pow_le_pow_right (by decide) hexp
  have hPowIntLe : (2 ^ sbExpDelta : Int) ≤ (2 ^ 15 : Int) := by exact_mod_cast hPowLe
  have hHeadBound : 16 * kvBlock16ScaledDotMax * (2 ^ sbExpDelta : Int) ≤
      16 * kvBlock16ScaledDotMax * (2 ^ 15 : Int) := by
    apply Int.mul_le_mul_of_nonneg_left hPowIntLe
    decide
  refine ⟨⟨hProdLo, hProdHi⟩, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, by decide⟩
  · unfold InSint32 kvBlock16DotMax; decide
  · unfold InSint32 kvBlock16DotMax; decide
  · unfold InSint32 kvBlock16ScaledDotMax kvBlock16DotMax; decide
  · unfold InSint32 kvBlock16ScaledDotMax kvBlock16DotMax; decide
  · unfold kvBlock16ScaledDotMax
    exact Int.mul_le_mul_of_nonneg_left (by exact_mod_cast hsb) (by unfold kvBlock16DotMax; decide)
  · unfold InSint32 kvBlock16ScaledDotMax kvBlock16DotMax; decide
  · unfold InStickyI64 kvBlock16ScaledDotMax kvBlock16DotMax; decide
  · unfold InStickyI64 kvBlock16ScaledDotMax kvBlock16DotMax; decide
  · unfold InStickyI64 kvBlock16ScaledDotMax kvBlock16DotMax at hHeadBound ⊢
    have hPos : 0 ≤ 16 * kvBlock16ScaledDotMax * (2 ^ sbExpDelta : Int) := by
      apply Int.mul_nonneg (by decide)
      exact_mod_cast Nat.zero_le (2 ^ sbExpDelta)
    unfold kvBlock16ScaledDotMax kvBlock16DotMax at hPos
    omega

/-! ## Part 3: `148 B/head` SoA Slab Geometry, `8,256`-Slot MTP Sink Safety, `1M` Offsets & `M-RoPE` -/

/-- Exact `NVFP4` SoA slot index for the MTP layer (`64` sink + `8,192` power-of-2 ring = `8,256`). -/
def mtpKvSlot (tok : Nat) : Nat :=
  if tok < 64 then tok else 64 + (tok % 8192)

/-- Exact logical-to-physical split KV address routing with runtime `ring_mask` and `ring_guard`. -/
def kvRouteIsVram (tok posEnd vramPrefix ringGuard : Nat) : Bool :=
  (tok < vramPrefix) || (posEnd ≥ tok && posEnd - tok < ringGuard)

/-- Interleaved `M-RoPE` stream selector for `pair ∈ [0, 32)` (`0=t, 1=h, 2=w`). -/
def mropeStreamOfPair (pair : Nat) : Nat := pair % 3

/-- Theorem 3 (`L5c`): `148 B/head` SoA slab sizes, `8,256`-slot MTP sink non-overwrite invariant,
    `1M`-context `i32` overflow vs `u64` safety, and interleaved `M-RoPE [11, 11, 10]` partition. -/
theorem nvfp4_kv_soa_148_mtp_ring_and_1m_u64_offsets_exact
    (tok : Nat) :
    -- 1. SoA 148 B/head geometry (zero padding, 12L = 7,104 B/tok, 8K slab = 4,849,664 B < 128 MiB)
    (128 + 16 + 4 = 148) ∧
    (4 * 148 = 592) ∧
    (12 * 592 = 7104) ∧
    (2 * (8192 * 2 * 128 + 8192 * 2 * 16 + 8192 * 2 * 4) = 4849664) ∧
    (4849664 < 128 * 1024 * 1024) ∧
    -- 2. MTP 8,256-slot slab: total bytes = 4,887,552; tok >= 64 never clobbers sink [0, 64)
    (8256 * 592 = 4887552) ∧
    (mtpKvSlot tok < 8256) ∧
    (tok ≥ 64 → mtpKvSlot tok ≥ 64) ∧
    (tok < 64 → mtpKvSlot tok = tok) ∧
    (mtpKvSlot 8192 = 64) ∧
    -- 3. 1M-context offset safety: i32 wraps at t = 174,763; u32 plane offset fits for 1M
    (174763 * 12288 ≥ 2 ^ 31) ∧
    ((1048575 * 2 + 1) * 128 < 2 ^ 32) ∧
    -- 4. Interleaved M-RoPE [11, 11, 10] partition over half_rot = 32
    ((List.range 32).countP (fun p => mropeStreamOfPair p == 0) = 11) ∧
    ((List.range 32).countP (fun p => mropeStreamOfPair p == 1) = 11) ∧
    ((List.range 32).countP (fun p => mropeStreamOfPair p == 2) = 10) := by
  refine ⟨by decide, by decide, by decide, by decide, by decide,
          by decide, ?_, ?_, ?_, by decide,
          by decide, by decide, by decide, by decide, by decide⟩
  · unfold mtpKvSlot; split <;> omega
  · intro h; unfold mtpKvSlot; split <;> omega
  · intro h; unfold mtpKvSlot; split <;> omega

end BitLock.Qwen4Nvfp4KvAndYarnSpec

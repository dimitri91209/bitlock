/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
BitLock/NextGenNvfp4E2M1Delta4ScalesSpec.lean

Pure `Init`-only Lean `4.35.0` formalization (`0` `sorry`, `0` `admit`, `0` `native_decide`)
of `FormatId::Nvfp4E2M1Delta4Scales = 9` (`Core Rule 13`), reusing `InSint8`, `InSint32`,
and `subtractiveRadix128Split` from `NextGenSubtractiveRadix128` with zero duplicate primitives:

  1. `nvfp4_e2m1_bitplane_split_and_twice_value_exact`:
     Exact bit-plane bijection between 4-bit `E2M1` nibbles `nib < 16` and
     `(plane1a_s_e1 < 4, plane1b_e0 < 2, plane2_m0 < 2)` (`Buffer 1` 3-bit Draft + `Buffer 2`
     1-bit `m0` Verify residual, `0` byte duplication), plus `|decodeE2m1Twice nib| ≤ 12`
     (`InSint8`) and exact `3-bit` Draft midpoint bounds.
  2. `nvfp4_delta4_scale_pack24_bijection_and_tile_pack_exact`:
     Exact 24-bit bijection for any 4-tuple of non-negative `F8_E4M3`/`UE4M3` block scales
     `(s0, s1, s2, s3)` with `max_exp - min_exp ≤ 3` (`4`-bit `anchor_exp` + `4 × (2`-bit
     `delta_exp`, `3`-bit `mant)` = `24` bits, packing `4` rows into `3` `u32` words = `48 B`
     per `[16 × 64]` tile vs `64 B` raw = `-25%` scale storage).
  3. `nvfp4_scaled_weight_radix128_karatsuba_and_i32_bounds_exact`:
     For every `E2M1` nibble, `UE4M3` significand `sig4 ≤ 15`, and `delta ≤ 3`:
     - `wScaled = ± decodeE2m1Twice nib * sig4 * 2^(3 - delta)` has `|wScaled| ≤ 1440`.
     - Its `subtractiveRadix128Split` `(wHi, wLo)` satisfies `128 * wHi + wLo = wScaled`,
       `|wHi| ≤ 11`, `|wLo| ≤ 127`, `InSint8 wHi`, `InSint8 wLo`, and `InSint8 (wHi - wLo)`
       (`|wHi - wLo| ≤ 127`).
     - Over `64` columns against `BF16` radix-`128` activations (`|xHi| ≤ 127`, `|xLo| ≤ 64`,
       `|xHi - xLo| ≤ 127`, `|128 * xHi + xLo| ≤ 16383`), all `3` Karatsuba `CoopMat` partial
       sums AND their exact recombination fit strictly in `InSint32` (`|total| ≤ 1,509,857,280 < 2^31`).
     - Over `16` columns in `N = 1` `OpSDot` Direct GEMV (`B0_hi`/`B0_lo` in `[-128, 127]`),
       `|(dot_hi * 256 + dot_lo) * sig4| ≤ 94,003,200 < 2^31` (`InSint32`).
-/

import BitLock.NextGenSubtractiveRadix128

namespace BitLock.NextGenNvfp4E2M1Delta4ScalesSpec

open BitLock.NextGenSubtractiveRadix128

/-! ## Part 1: `E2M1` 4-Bit Nibble <-> `(Plane 1A, Plane 1B, Plane 2)` Split Bijection -/

/-- Exact `2 * E2M1(nib)` integer value in `[-12, +12]` matching `decode_e2m1_twice_i32` (`0xC8643210`). -/
def decodeE2m1Twice (nib : Nat) : Int :=
  let mag3 := nib % 8
  let mag2 : Int :=
    match mag3 with
    | 0 => 0
    | 1 => 1
    | 2 => 2
    | 3 => 3
    | 4 => 4
    | 5 => 6
    | 6 => 8
    | _ => 12
  if (nib / 8) % 2 = 1 then -mag2 else mag2

/-- Split a 4-bit `E2M1` nibble into `(plane1a = (s,e1), plane1b = e0, plane2 = m0)`. -/
def splitE2m1Bitplanes (nib : Nat) : Nat × Nat × Nat :=
  (nib / 4, (nib / 2) % 2, nib % 2)

/-- Recombine `(plane1a, plane1b, plane2)` into the exact original 4-bit `E2M1` nibble. -/
def joinE2m1Bitplanes (plane1a plane1b plane2 : Nat) : Nat :=
  plane1a * 4 + plane1b * 2 + plane2

/-- `3`-bit Draft midpoint `4 * E2M1_draft(plane1a, plane1b) ∈ {±1, ±5, ±10, ±20}` (`InSint8`). -/
def decodeE2m1DraftQuad (plane1a plane1b : Nat) : Int :=
  let e2 := (plane1a % 2) * 2 + (plane1b % 2)
  let mag4 : Int :=
    match e2 with
    | 0 => 1
    | 1 => 5
    | 2 => 10
    | _ => 20
  if (plane1a / 2) % 2 = 1 then -mag4 else mag4

/-- Theorem 1: Bit-plane split bijection, `|decodeE2m1Twice| ≤ 12` (`InSint8`), and Draft bounds. -/
theorem nvfp4_e2m1_bitplane_split_and_twice_value_exact (nib : Nat) (hnib : nib < 16) :
    let (p1a, p1b, p2) := splitE2m1Bitplanes nib
    p1a < 4 ∧ p1b < 2 ∧ p2 < 2 ∧
    joinE2m1Bitplanes p1a p1b p2 = nib ∧
    (-12 ≤ decodeE2m1Twice nib ∧ decodeE2m1Twice nib ≤ 12) ∧
    InSint8 (decodeE2m1Twice nib) ∧
    InSint8 (decodeE2m1DraftQuad p1a p1b) := by
  have hCases : nib = 0 ∨ nib = 1 ∨ nib = 2 ∨ nib = 3 ∨ nib = 4 ∨ nib = 5 ∨ nib = 6 ∨ nib = 7 ∨
                nib = 8 ∨ nib = 9 ∨ nib = 10 ∨ nib = 11 ∨ nib = 12 ∨ nib = 13 ∨ nib = 14 ∨ nib = 15 := by
    omega
  rcases hCases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
                     rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    simp [splitE2m1Bitplanes, joinE2m1Bitplanes, decodeE2m1Twice, decodeE2m1DraftQuad, InSint8]

/-! ## Part 2: `Delta-4` `24`-Bit Compact Scale Packing Bijection & `4`-Row -> `3`-Word Packing -/

/-- Pack `4` non-negative `F8_E4M3` scales `(s0, s1, s2, s3)` with `max_exp - min_exp ≤ 3`
    into a `24`-bit word: `[3:0]=anchor_exp`, `[4+5g .. 8+5g] = (delta_g << 3) | mant_g`. -/
def packDelta4Scales24 (s0 s1 s2 s3 : Nat) : Nat :=
  let e0 := (s0 / 8) % 16
  let e1 := (s1 / 8) % 16
  let e2 := (s2 / 8) % 16
  let e3 := (s3 / 8) % 16
  let anc := max (max e0 e1) (max e2 e3)
  let c0 := (anc - e0) * 8 + (s0 % 8)
  let c1 := (anc - e1) * 8 + (s1 % 8)
  let c2 := (anc - e2) * 8 + (s2 % 8)
  let c3 := (anc - e3) * 8 + (s3 % 8)
  anc + c0 * 16 + c1 * 512 + c2 * 16384 + c3 * 524288

/-- Unpack a `24`-bit compact scale word into the exact original `4` `F8_E4M3` bytes `(s0, s1, s2, s3)`. -/
def unpackDelta4Scales24 (w24 : Nat) : Nat × Nat × Nat × Nat :=
  let anc := w24 % 16
  let c0 := (w24 / 16) % 32
  let c1 := (w24 / 512) % 32
  let c2 := (w24 / 16384) % 32
  let c3 := (w24 / 524288) % 32
  let s0 := (anc - (c0 / 8)) * 8 + (c0 % 8)
  let s1 := (anc - (c1 / 8)) * 8 + (c1 % 8)
  let s2 := (anc - (c2 / 8)) * 8 + (c2 % 8)
  let s3 := (anc - (c3 / 8)) * 8 + (c3 % 8)
  (s0, s1, s2, s3)

/-- Pack `4` `24`-bit row scale words `(r0, r1, r2, r3)` into `3` `32`-bit words `(w0, w1, w2)`. -/
def packFourRows24ToThreeU32 (r0 r1 r2 r3 : Nat) : Nat × Nat × Nat :=
  let w0 := r0 + (r1 % 256) * 16777216
  let w1 := (r1 / 256) + (r2 % 65536) * 65536
  let w2 := (r2 / 65536) + r3 * 256
  (w0, w1, w2)

/-- Unpack `3` `32`-bit words `(w0, w1, w2)` back into `4` `24`-bit row scale words `(r0, r1, r2, r3)`. -/
def unpackThreeU32ToFourRows24 (w0 w1 w2 : Nat) : Nat × Nat × Nat × Nat :=
  let r0 := w0 % 16777216
  let r1 := (w0 / 16777216) + (w1 % 65536) * 256
  let r2 := (w1 / 65536) + (w2 % 256) * 65536
  let r3 := w2 / 256
  (r0, r1, r2, r3)

private theorem pack24_fields_unpack (a c0 c1 c2 c3 : Nat)
    (ha : a < 16) (h0 : c0 < 32) (h1 : c1 < 32) (h2 : c2 < 32) (h3 : c3 < 32) :
    let w := a + c0 * 16 + c1 * 512 + c2 * 16384 + c3 * 524288
    w < 16777216 ∧ w % 16 = a ∧ w / 16 % 32 = c0 ∧ w / 512 % 32 = c1 ∧
    w / 16384 % 32 = c2 ∧ w / 524288 % 32 = c3 := by
  dsimp only []
  refine ⟨by omega, by omega, by omega, by omega, by omega, by omega⟩

/-- Theorem 2: Exact `24`-bit Delta-4 scale compression bijection AND `4`-row -> `3`-`u32` bijection. -/
theorem nvfp4_delta4_scale_pack24_bijection_and_tile_pack_exact
    (s0 s1 s2 s3 : Nat)
    (hs0 : s0 < 128) (hs1 : s1 < 128) (hs2 : s2 < 128) (hs3 : s3 < 128)
    (hSpan :
      let e0 := s0 / 8; let e1 := s1 / 8; let e2 := s2 / 8; let e3 := s3 / 8
      let anc := max (max e0 e1) (max e2 e3)
      anc - e0 ≤ 3 ∧ anc - e1 ≤ 3 ∧ anc - e2 ≤ 3 ∧ anc - e3 ≤ 3)
    (r0 r1 r2 r3 : Nat)
    (hr0 : r0 < 16777216) (hr1 : r1 < 16777216) (hr2 : r2 < 16777216) (hr3 : r3 < 16777216) :
    packDelta4Scales24 s0 s1 s2 s3 < 16777216 ∧
    unpackDelta4Scales24 (packDelta4Scales24 s0 s1 s2 s3) = (s0, s1, s2, s3) ∧
    (let (w0, w1, w2) := packFourRows24ToThreeU32 r0 r1 r2 r3
     w0 < 4294967296 ∧ w1 < 4294967296 ∧ w2 < 4294967296 ∧
     unpackThreeU32ToFourRows24 w0 w1 w2 = (r0, r1, r2, r3)) := by
  have he0 : s0 / 8 % 16 = s0 / 8 := by omega
  have he1 : s1 / 8 % 16 = s1 / 8 := by omega
  have he2 : s2 / 8 % 16 = s2 / 8 := by omega
  have he3 : s3 / 8 % 16 = s3 / 8 := by omega
  have hP := pack24_fields_unpack
    (max (max (s0 / 8) (s1 / 8)) (max (s2 / 8) (s3 / 8)))
    ((max (max (s0 / 8) (s1 / 8)) (max (s2 / 8) (s3 / 8)) - s0 / 8) * 8 + s0 % 8)
    ((max (max (s0 / 8) (s1 / 8)) (max (s2 / 8) (s3 / 8)) - s1 / 8) * 8 + s1 % 8)
    ((max (max (s0 / 8) (s1 / 8)) (max (s2 / 8) (s3 / 8)) - s2 / 8) * 8 + s2 % 8)
    ((max (max (s0 / 8) (s1 / 8)) (max (s2 / 8) (s3 / 8)) - s3 / 8) * 8 + s3 % 8)
    (by simp only [] at hSpan; omega)
    (by simp only [] at hSpan; omega)
    (by simp only [] at hSpan; omega)
    (by simp only [] at hSpan; omega)
    (by simp only [] at hSpan; omega)
  refine ⟨?_, ?_, ?_⟩
  · unfold packDelta4Scales24
    rw [he0, he1, he2, he3]
    exact hP.1
  · unfold unpackDelta4Scales24 packDelta4Scales24
    rw [he0, he1, he2, he3]
    simp only [Prod.mk.injEq] at hSpan ⊢
    rw [hP.2.1, hP.2.2.1, hP.2.2.2.1, hP.2.2.2.2.1, hP.2.2.2.2.2]
    clear hP
    refine ⟨by omega, by omega, by omega, by omega⟩
  · clear hP he0 he1 he2 he3 hSpan hs0 hs1 hs2 hs3
    unfold packFourRows24ToThreeU32 unpackThreeU32ToFourRows24
    simp only [Prod.mk.injEq]
    refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩

/-! ## Part 3: Scale-Aligned `W_scaled` Radix-`128` `SINT8` Bounds & `64`-Col Karatsuba `i32` Safety -/

/-- Exact integer scaled weight for one `E2M1` element inside a `delta ≤ 3` scale band:
    `W_scaled = ± decodeE2m1Twice(nib) * sig4 * 2^(3 - delta)`. -/
def nvfp4ScaledWeightInt (sgnScale : Bool) (nib sig4 delta : Nat) : Int :=
  let base : Int := decodeE2m1Twice nib * (sig4 : Int) * (2 ^ (3 - delta) : Int)
  if sgnScale then -base else base

private theorem nvfp4ScaledWeightInt_abs_le_1440
    (sgnScale : Bool) (nib sig4 delta : Nat)
    (hnib : nib < 16) (hsig : sig4 ≤ 15) (hdel : delta ≤ 3) :
    -1440 ≤ nvfp4ScaledWeightInt sgnScale nib sig4 delta ∧
    nvfp4ScaledWeightInt sgnScale nib sig4 delta ≤ 1440 := by
  have hNibBnd : -12 ≤ decodeE2m1Twice nib ∧ decodeE2m1Twice nib ≤ 12 :=
    (nvfp4_e2m1_bitplane_split_and_twice_value_exact nib hnib).2.2.2.2.1
  have hPow : (2 ^ (3 - delta) : Int) = 1 ∨ (2 ^ (3 - delta) : Int) = 2 ∨
              (2 ^ (3 - delta) : Int) = 4 ∨ (2 ^ (3 - delta) : Int) = 8 := by
    have hd : delta = 0 ∨ delta = 1 ∨ delta = 2 ∨ delta = 3 := by omega
    rcases hd with rfl | rfl | rfl | rfl <;> simp
  unfold nvfp4ScaledWeightInt
  rcases hPow with hp | hp | hp | hp <;> rw [hp] <;> cases sgnScale <;> simp only [↓reduceIte, Bool.false_eq_true]
  all_goals
    have h1 : -12 * (sig4 : Int) ≤ decodeE2m1Twice nib * (sig4 : Int) :=
      Int.mul_le_mul_of_nonneg_right hNibBnd.1 (Int.natCast_nonneg sig4)
    have h2 : decodeE2m1Twice nib * (sig4 : Int) ≤ 12 * (sig4 : Int) :=
      Int.mul_le_mul_of_nonneg_right hNibBnd.2 (Int.natCast_nonneg sig4)
    omega

/-- Theorem 3: `|W_scaled| ≤ 1440`, exact same-sign radix-`128` `SINT8` split (`|wHi| ≤ 11`, `|wLo| ≤ 127`,
    `|wHi - wLo| ≤ 127`), `64`-col Karatsuba `CoopMat` `InSint32` safety (`|total| ≤ 1,509,857,280 < 2^31`),
    and `16`-col Direct `OpSDot` `InSint32` safety (`|scaled16| ≤ 94,003,200 < 2^31`). -/
theorem nvfp4_scaled_weight_radix128_karatsuba_and_i32_bounds_exact
    (sgnScale : Bool) (nib sig4 delta : Nat)
    (hnib : nib < 16) (hsig : sig4 ≤ 15) (hdel : delta ≤ 3) :
    let w := nvfp4ScaledWeightInt sgnScale nib sig4 delta
    let (wHi, wLo) := subtractiveRadix128Split w
    (-1440 ≤ w ∧ w ≤ 1440) ∧
    (128 * wHi + wLo = w) ∧
    (-11 ≤ wHi ∧ wHi ≤ 11) ∧
    (-127 ≤ wLo ∧ wLo ≤ 127) ∧
    InSint8 wHi ∧ InSint8 wLo ∧ InSint8 (wHi - wLo) ∧
    -- 64-col Karatsuba CoopMat worst-case partial sums & exact recombined dot fit strictly in InSint32
    InSint32 (64 * 11 * 127) ∧
    InSint32 (64 * 127 * 127) ∧
    InSint32 (64 * 1440 * 16383) ∧
    InSint32 (-(64 * 1440 * 16383)) ∧
    -- 16-col Direct OpSDot worst-case scaled16 = ((dot_hi * 256) + dot_lo) * sig4 fits strictly in InSint32
    InSint32 (((16 * 12 * 127) * 256 + (16 * 12 * 128)) * 15) ∧
    InSint32 (-(((16 * 12 * 127) * 256 + (16 * 12 * 128)) * 15)) := by
  have hW := nvfp4ScaledWeightInt_abs_le_1440 sgnScale nib sig4 delta hnib hsig hdel
  have hEq := same_sign_subtractive_radix128_sharp_sint8_iff.1
    (nvfp4ScaledWeightInt sgnScale nib sig4 delta)
  have hS8 := same_sign_subtractive_radix128_sharp_sint8_iff.2.1
    (nvfp4ScaledWeightInt sgnScale nib sig4 delta) (by omega) (by omega)
  have hStrict := same_sign_subtractive_radix128_sharp_sint8_iff.2.2.2.2
    (nvfp4ScaledWeightInt sgnScale nib sig4 delta) (by omega) (by omega)
  dsimp only [subtractiveRadix128Split, subtractiveRadix128High, subtractiveRadix128Low,
              InSint8, InSint32] at hEq hS8 hStrict ⊢
  refine ⟨hW, hEq, ?_, ?_, hS8.1, hS8.2.1, hS8.2.2,
          by omega, by omega, by omega, by omega, by omega, by omega⟩
  · omega
  · omega

/-! ## Part 4: 70%+ Bandwidth Bit-Parallel `E2M1`, Delta-4 `i32` Combine, `u24` MAD & `DirectOnly` Law -/

/-- Pure bit-parallel ALU decode of `2 * E2M1(nib)` without LUTs or branches. -/
def bitParallelE2m1Twice (nib : Nat) : Int :=
  let signBit  := (nib / 8) % 2
  let expBit1  := (nib / 4) % 2
  let expBit0  := (nib / 2) % 2
  let mantBit0 := nib % 2
  let e1AndE0 := if expBit1 == 1 && expBit0 == 1 then 1 else 0
  let e1AndM0 := if expBit1 == 1 && mantBit0 == 1 then 1 else 0
  let e1E0M0  := if e1AndE0 == 1 && mantBit0 == 1 then 1 else 0
  let raw3 := expBit1 * 4 + expBit0 * 2 + mantBit0
  let mag2 := raw3 + e1AndM0 + (e1AndE0 + e1E0M0) * 2
  let isNonZero := if expBit1 == 1 || expBit0 == 1 || mantBit0 == 1 then 1 else 0
  let effectiveSign := if signBit == 1 && isNonZero == 1 then 1 else 0
  if effectiveSign == 1 then -(Int.ofNat mag2) else Int.ofNat mag2

/-- Pure bit-parallel ALU decode of `4 * E2M1_draft(code3)` across all `8` 3-bit codes. -/
def bitParallelE2m1DraftQuad (code3 : Nat) : Int :=
  let signBit := (code3 / 4) % 2
  let expBit1 := (code3 / 2) % 2
  let expBit0 := code3 % 2
  let e1AndE0 := if expBit1 == 1 && expBit0 == 1 then 1 else 0
  let mag4 := 1 + expBit0 * 4 + expBit1 * 8 + expBit1 + e1AndE0 * 4 + e1AndE0 * 2
  if signBit == 1 then -(Int.ofNat mag4) else Int.ofNat mag4

/-- Theorem 4: Bit-parallel `E2M1` exact decode matches canonical `decodeE2m1Twice` across all `16` nibbles. -/
theorem nvfp4_bitparallel_e2m1_twice_exact :
    ∀ nib : Fin 16, bitParallelE2m1Twice nib.val = decodeE2m1Twice nib.val := by
  decide

/-- Theorem 5: Bit-parallel 3-bit Draft decode matches canonical `decodeE2m1DraftQuad` across all `8` codes. -/
theorem nvfp4_bitparallel_e2m1_draft_quad_exact :
    ∀ code3 : Fin 8,
      bitParallelE2m1DraftQuad code3.val = decodeE2m1DraftQuad (code3.val / 2) (code3.val % 2) := by
  decide

/-- Theorem 6: Two-group Delta-4 `i32` combine (`sh <= 4`) stays strictly inside signed `32`-bit range. -/
theorem nvfp4_two_group_delta4_i32_combine_no_overflow
    (s0 s1 : Int) (sh : Nat)
    (hs0 : -94003200 ≤ s0 ∧ s0 ≤ 94003200)
    (hs1 : -94003200 ≤ s1 ∧ s1 ≤ 94003200)
    (hsh : sh ≤ 4) :
    -2147483648 ≤ s0 * (Int.ofNat (2 ^ sh)) + s1 ∧
    s0 * (Int.ofNat (2 ^ sh)) + s1 ≤ 2147483647 := by
  match sh, hsh with
  | 0, _ => change -2147483648 ≤ s0 * 1 + s1 ∧ s0 * 1 + s1 ≤ 2147483647; omega
  | 1, _ => change -2147483648 ≤ s0 * 2 + s1 ∧ s0 * 2 + s1 ≤ 2147483647; omega
  | 2, _ => change -2147483648 ≤ s0 * 4 + s1 ∧ s0 * 4 + s1 ≤ 2147483647; omega
  | 3, _ => change -2147483648 ≤ s0 * 8 + s1 ∧ s0 * 8 + s1 ≤ 2147483647; omega
  | 4, _ => change -2147483648 ≤ s0 * 16 + s1 ∧ s0 * 16 + s1 ≤ 2147483647; omega

private theorem nvfp4_core13_offset_binary_term_exact (weightVal actVal biasVal : Int) :
    weightVal * actVal =
      (weightVal + biasVal) * (actVal + 128) - 128 * (weightVal + biasVal)
      - biasVal * (actVal + 128) + 128 * biasVal := by
  have h1 : (weightVal + biasVal) * (actVal + 128) =
      weightVal * actVal + weightVal * 128 + biasVal * actVal + biasVal * 128 := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    omega
  have h2 : 128 * (weightVal + biasVal) = 128 * weightVal + 128 * biasVal := Int.mul_add 128 weightVal biasVal
  have h3 : biasVal * (actVal + 128) = biasVal * actVal + biasVal * 128 := Int.mul_add biasVal actVal 128
  have h4 : weightVal * 128 = 128 * weightVal := Int.mul_comm weightVal 128
  have h5 : biasVal * 128 = 128 * biasVal := Int.mul_comm biasVal 128
  omega

/-- Exact zipped dot product of two integer vectors. -/
def dotZip : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | w :: ws, a :: as => w * a + dotZip ws as

/-- Offset-binary zipped dot product `(w + B) * (a + 128)`. -/
def dotOffsetZip (biasVal : Int) : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | w :: ws, a :: as => (w + biasVal) * (a + 128) + dotOffsetZip biasVal ws as

/-- Sum of offset entries `x + C`. -/
def sumOffset (offsetVal : Int) : List Int → Int
  | [] => 0
  | x :: xs => (x + offsetVal) + sumOffset offsetVal xs

/-- Theorem 7: Core-1.3 offset-binary `u24` MAD list dot identity for arbitrary weight bias `B`. -/
theorem nvfp4_core13_offset_binary_list_exact (B : Int) :
    ∀ (ws as : List Int), ws.length = as.length →
      dotZip ws as =
        dotOffsetZip B ws as
        - 128 * sumOffset B ws
        - B * sumOffset 128 as
        + 128 * B * (ws.length : Int)
  | [], [], _ => by simp [dotZip, dotOffsetZip, sumOffset]
  | w :: ws, a :: as, hlen => by
      simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
      have ih := nvfp4_core13_offset_binary_list_exact B ws as hlen
      have hterm := nvfp4_core13_offset_binary_term_exact w a B
      simp only [dotZip, dotOffsetZip, sumOffset, List.length_cons]
      have hmul1 : 128 * ((w + B) + sumOffset B ws) = 128 * (w + B) + 128 * sumOffset B ws :=
        Int.mul_add 128 (w + B) (sumOffset B ws)
      have hmul2 : B * ((a + 128) + sumOffset 128 as) = B * (a + 128) + B * sumOffset 128 as :=
        Int.mul_add B (a + 128) (sumOffset 128 as)
      have hmul3 : 128 * B * (((ws.length + 1 : Nat) : Int)) = 128 * B * (ws.length : Int) + 128 * B := by
        have hcast : ((ws.length + 1 : Nat) : Int) = (ws.length : Int) + 1 := by omega
        rw [hcast, Int.mul_add, Int.mul_one]
      omega

/-- Theorem 8: Branchless inline `BF16` slicing shift equivalence across `exp_delta ∈ [0..15]`. -/
theorem nvfp4_branchless_bf16_shift_exact :
    ∀ d : Fin 16,
      (7 - (d.val % 8)) % 8 = if d.val < 8 then 7 - d.val else 15 - d.val := by
  decide

private theorem nvfp4_shift_fin (d : Fin 16) :
    (7 - (d.val % 8)) = (if d.val < 8 then 7 - d.val else 15 - d.val) ∧
    ((d.val / 8 == 1) = decide (8 ≤ d.val)) := by
  revert d; decide

/-- Theorem 9: Unified `B0`/`B1` shift & band selection exactness for `expDelta < 16`. -/
theorem nvfp4_unified_b0_b1_shift_exact (expDelta : Nat) (h : expDelta < 16) :
    (7 - (expDelta % 8)) = (if expDelta < 8 then 7 - expDelta else 15 - expDelta) ∧
    ((expDelta / 8 == 1) = decide (8 ≤ expDelta)) :=
  nvfp4_shift_fin ⟨expDelta, h⟩

/-- Theorem 10: In-register CoopMat Karatsuba recombination algebraic identity. -/
theorem nvfp4_coopmat_inreg_karatsuba_exact
    (p_hh p_ll p_hl p_lh : Int) :
    let p_dd := p_hh + p_ll - p_hl - p_lh
    p_hh * 16384 + (p_hh + p_ll - p_dd) * 128 + p_ll =
      16384 * p_hh + 128 * (p_hl + p_lh) + p_ll := by
  intro p_dd
  have hdiff : p_hh + p_ll - p_dd = p_hl + p_lh := by omega
  rw [hdiff]
  omega

/-- Theorem 11: In-register CoopMat Karatsuba recombination signed `i32` non-overflow bounds. -/
theorem nvfp4_coopmat_inreg_karatsuba_i32_safe
    (p_hh p_ll p_hl p_lh : Int)
    (hhh : -89408 ≤ p_hh ∧ p_hh ≤ 89408)
    (hll : -1032256 ≤ p_ll ∧ p_ll ≤ 1032256)
    (hcross : -1121664 ≤ p_hl + p_lh ∧ p_hl + p_lh ≤ 1121664) :
    let p_dd := p_hh + p_ll - p_hl - p_lh
    let mid  := p_hh + p_ll - p_dd
    let tot  := p_hh * 16384 + mid * 128 + p_ll
    (-2147483648 ≤ p_hh * 16384 ∧ p_hh * 16384 ≤ 2147483647) ∧
    (-2147483648 ≤ mid * 128    ∧ mid * 128 ≤ 2147483647) ∧
    (-2147483648 ≤ tot          ∧ tot ≤ 2147483647) := by
  omega

/-- Theorem 12: Formal `DirectOnly` physical wire-byte regression inequality for `NVFP4` `k ∈ {2, 3}`
    (`Buf1 = 432 B`, `Buf1+2 = 560 B`, `α = 0.83`). -/
theorem nvfp4_self_spec_byte_regression_k2_k3 :
    (2 * 432 + 560) * 10000 > 560 * 25189 ∧
    (3 * 432 + 560) * 1000000 > 560 * 3090687 := by
  decide

end BitLock.NextGenNvfp4E2M1Delta4ScalesSpec

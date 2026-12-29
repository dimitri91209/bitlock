/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
BitLock/NextGenSubtractiveSevenOctaveSpec.lean

Pure `Init`-only Lean `4.35.0` formalization (`0` `sorry`, `0` `admit`, `0` `native_decide`)
of the converged `STRICT_3PASS_6OCT_OFFLINE_SPEC.md` hardware/codec invariants (Theorem 11):

  11. `subtractive_seven_octave_gated_streams_inline_neg0_unbiased_anchor_and_accum_cutoffs_exact`:
      - Part 1: Complete lossless reconstruction & zero-underflow bit-plane gating for all
        three zero-bitstream Sign-Magnitude `SubtractiveSevenOctave` families (4-stream, 3-stream,
        and 2-stream) across `mag = 0` AND all `2,046` nonzero `7`-octave + `ctz` `BF16` states,
        including `effective_quotient = mag / 256 ≥ 0` and exact `bit0 = 0` tightening for
        `effective_quotient ≥ 1`.
      - Part 2: Inline `-0.0` (`0x8000`) bijection via `(sgn = true, mag = 0)` — strictly
        disjoint from `+0.0` and all `2,046` nonzero states, contributing exact `(0, 0, 0)`
        across all `3` Karatsuba passes with `0` extra storage bits.
      - Part 3: Unbiased `row_anchor_exp_u8 ∈ [0..254]` (`255 = empty`) — proves every finite
        non-zero `BF16` virtual exponent `e_v ∈ [-6..254]` maps into `[0..254]`, every pure
        subnormal block (`e = 0, m7 ∈ 1..127`) fits `100%` inline inside `Band 1` (`anchor = 0,
        delta ∈ 0..6`) with `0` deep-band chunks, and deep-band `deep_band_index = 0` explicit
        `chunk_row_anchor_exp_u8 ∈ [0..254]` covers arbitrary modal-anchor upper spikes up to `e = 254`.
      - Part 4: Exact `G`-super-block `SINT32` `A0|A1` `<< 7` pre-fold safety bound for
        `G ≤ 4` (`K ≤ 256`, strictly `< 2^31` and `|total_s64| < 2^47 < 2^48` for
        `sticky_i64_from_s64_lt48`), sharp `G = 8` (`K = 512`) `SINT32` overflow
        counterexample (`2,164,260,864 ≥ 2^31`), AND sharp Triple-Window `A0|A1|A2`
        `> 2^48` counterexample (`285,890,203,090,944 > 2^48` even at `G = 1`), proving why
        `A0|A1|A2` strictly requires `sticky_i64_from_s64` or GPU-indirect `act_pair_idx`.
-/

import BitLock.NextGenSubtractiveRadix128

namespace BitLock.NextGenSubtractiveSevenOctaveSpec

open BitLock.NextGenSubtractiveRadix128

/-! ## Part 1: `SubtractiveSevenOctave` 4-Stream, 3-Stream & 2-Stream Complete Lossless Gated Decoders -/

/-- `9`-bit two's-complement unsigned residue `(rem9 mod 512) ∈ [0, 511]`. -/
def signMagRemainder9Unsigned (mag : Nat) : Nat :=
  let r := signMagRemainder9Bit mag
  if r < 0 then (r + 512).toNat else r.toNat

/-- Flat `4`-bit packed `Buffer 2` residual low nibble `residual_low_nibble = rem9_u9[8:5] ∈ [0, 15]`. -/
def residualLowNibble (mag : Nat) : Nat := signMagRemainder9Unsigned mag / 32

/-- Sign bit of `rem9` extracted from `residual_low_nibble`: `rem_neg = residual_low_nibble >> 3 ∈ {0, 1}`. -/
def remainderSignFromNibble (mag : Nat) : Nat := residualLowNibble mag / 8

/-- Hardware `effective_quotient = (rounded_quotient << 1) - rem_neg` (computed purely in `Nat`/`uint`!). -/
def effectiveQuotientFromNibble (mag : Nat) : Nat :=
  2 * signMagRoundedQuotient512 mag - remainderSignFromNibble mag

/-- `low5 = mag % 32` residual bit planes (`bit4`, `bit3`, `bit2`, `bits32`, `low_pair`). -/
def residualBit4  (mag : Nat) : Nat := (mag % 32) / 16
def residualBit3  (mag : Nat) : Nat := ((mag % 32) / 8) % 2
def residualBit2  (mag : Nat) : Nat := ((mag % 32) / 4) % 2
def residualBits32 (mag : Nat) : Nat := ((mag % 32) / 4) % 4
def residualLowPair (mag : Nat) : Nat := mag % 4

/-- `SubtractiveSevenOctave` 4-stream decoder (`4b` flat `residual_low_nibble` + `4` `v_mbcnt` streams). -/
def decodeSubtractiveSevenOctaveFourStream (mag : Nat) : Nat :=
  let eff := effectiveQuotientFromNibble mag
  let nib := residualLowNibble mag
  let low5 :=
    (if eff < 16 then residualBit4 mag else 0) * 16 +
    (if eff < 8  then residualBit3 mag else 0) * 8 +
    (if eff < 4  then residualBit2 mag else 0) * 4 +
    (if eff < 2  then residualLowPair mag else 0)
  256 * eff + 32 * (nib % 8) + low5

/-- `SubtractiveSevenOctave` 3-stream decoder (`4b` flat `residual_low_nibble` + `3` `v_mbcnt` streams). -/
def decodeSubtractiveSevenOctaveThreeStream (mag : Nat) : Nat :=
  let eff := effectiveQuotientFromNibble mag
  let nib := residualLowNibble mag
  let low5 :=
    (if eff < 16 then residualBit4 mag else 0) * 16 +
    (if eff < 8  then residualBits32 mag else 0) * 4 +
    (if eff < 2  then residualLowPair mag else 0)
  256 * eff + 32 * (nib % 8) + low5

/-- `SubtractiveSevenOctave` 2-stream decoder (`5b` flat `[residual_low_nibble, bit4]` + `2` `v_mbcnt` streams). -/
def decodeSubtractiveSevenOctaveTwoStream (mag : Nat) : Nat :=
  let eff := effectiveQuotientFromNibble mag
  let nib := residualLowNibble mag
  let low5 :=
    residualBit4 mag * 16 +
    (if eff < 8 then residualBits32 mag else 0) * 4 +
    (if eff < 2 then residualLowPair mag else 0)
  256 * eff + 32 * (nib % 8) + low5

private theorem residual_low_nibble_decomp_exact (mag : Nat) :
    signMagRemainder9Unsigned mag < 512 ∧
    residualLowNibble mag < 16 ∧
    effectiveQuotientFromNibble mag = signMagEffectiveQuotient mag ∧
    effectiveQuotientFromNibble mag = mag / 256 ∧
    256 * effectiveQuotientFromNibble mag + 32 * (residualLowNibble mag % 8) + (mag % 32) = mag := by
  have hb := subtractive_seven_octave_sign_mag_nonneg_effective_quotient_exact.1 mag
  have hEq := hb.1
  have hLo := hb.2.1
  have hHi := hb.2.2.1
  have hQrPos := hb.2.2.2.1
  unfold effectiveQuotientFromNibble remainderSignFromNibble residualLowNibble signMagRemainder9Unsigned signMagEffectiveQuotient
  by_cases hlt : signMagRemainder9Bit mag < 0
  · simp only [hlt, ↓reduceIte]
    have hQr1 : 1 ≤ signMagRoundedQuotient512 mag := hQrPos hlt
    have hU9 : (signMagRemainder9Bit mag + 512).toNat < 512 ∧ 256 ≤ (signMagRemainder9Bit mag + 512).toNat := by omega
    have hNib : (signMagRemainder9Bit mag + 512).toNat / 32 < 16 ∧ 8 ≤ (signMagRemainder9Bit mag + 512).toNat / 32 := by omega
    have hNeg1 : (signMagRemainder9Bit mag + 512).toNat / 32 / 8 = 1 := by omega
    have hMod32 : (signMagRemainder9Bit mag + 512).toNat % 32 = mag % 32 := by omega
    omega
  · simp only [hlt, ↓reduceIte]
    have hU9 : (signMagRemainder9Bit mag).toNat < 256 := by omega
    have hNib : (signMagRemainder9Bit mag).toNat / 32 < 8 := by omega
    have hNeg0 : (signMagRemainder9Bit mag).toNat / 32 / 8 = 0 := by omega
    have hMod32 : (signMagRemainder9Bit mag).toNat % 32 = mag % 32 := by omega
    omega

/-! ## Part 2: Inline `-0.0` (`0x8000`) Bijection & Zero Contribution -/

/-- Unified Band-1 signed magnitude (`mag = 0` encodes `+0.0` for `false`, `-0.0` for `true`). -/
def band1SignedInt (sgn : Bool) (mag : Nat) : Int :=
  if sgn then -(mag : Int) else (mag : Int)

/-! ## Part 3: Unbiased `row_anchor_exp_u8 ∈ [0..254]` (`255 = empty`) & `deep_band_index == 0` Modal Anchor -/

/-- Unbiased `u8` row anchor (`0..254`; pure-subnormal blocks clamp `-6..0` to `0`, leaving `255` free as empty sentinel). -/
def unbiasedRowAnchorExpU8 (maxEv : Int) : Nat :=
  if maxEv < 0 then 0 else maxEv.toNat

/-! ## Part 4: Exact `G`-Super-Block `SINT32` `A0|A1` Fold Cutoff & `A0|A1|A2` `> 2^48` Wall -/

private theorem vecDot_abs_le_const (u v : Nat → Int) (K B : Nat)
    (hBound : ∀ k, k < K → (u k * v k).natAbs ≤ B) :
    (vecDot u v K).natAbs ≤ K * B := by
  induction K with
  | zero =>
    unfold vecDot
    simp
  | succ n ih =>
    unfold vecDot
    have hPrev : (vecDot u v n).natAbs ≤ n * B :=
      ih (fun k hk => hBound k (Nat.lt_succ_of_lt hk))
    have hCur : (u n * v n).natAbs ≤ B := hBound n (Nat.lt_succ_self n)
    have hTri := Int.natAbs_add_le (vecDot u v n) (u n * v n)
    have hMul : (n + 1) * B = n * B + B := Nat.succ_mul n B
    omega

private theorem prod_natAbs_le_of_bounds (a b : Int) (A B : Nat)
    (ha : a.natAbs ≤ A) (hb : b.natAbs ≤ B) :
    (a * b).natAbs ≤ A * B := by
  rw [Int.natAbs_mul]
  exact Nat.mul_le_mul ha hb

/-- Exact `3`-pass `A0|A1` dual-window fold across `K` columns. -/
def dualWindowA0A1Fold (w1 w0 a0h a0l a1h a1l : Nat → Int) (K : Nat) : Int × Int × Int × Int :=
  let wd := fun k => w1 k - w0 k
  let a0d := fun k => a0h k - a0l k
  let a1d := fun k => a1h k - a1l k
  let pHH0 := vecDot w1 a0h K
  let pHH1 := vecDot w1 a1h K
  let pLL0 := vecDot w0 a0l K
  let pLL1 := vecDot w0 a1l K
  let pMid0 := pHH0 + pLL0 - vecDot wd a0d K
  let pMid1 := pHH1 + pLL1 - vecDot wd a1d K
  let hhFold := 128 * pHH0 + pHH1
  let llFold := 128 * pLL0 + pLL1
  let midFold := 128 * pMid0 + pMid1
  let total64 := 16384 * hhFold + 128 * midFold + llFold
  (hhFold, llFold, midFold, total64)

private theorem vecDot_mid_eq (w1 w0 a1 a0 : Nat → Int) (K : Nat) :
    vecDot w1 a1 K + vecDot w0 a0 K - vecDot (fun k => w1 k - w0 k) (fun k => a1 k - a0 k) K =
    vecDot w1 a0 K + vecDot w0 a1 K := by
  induction K with
  | zero => unfold vecDot; rfl
  | succ n ih =>
    unfold vecDot
    have hStep : w1 n * a1 n + w0 n * a0 n - (w1 n - w0 n) * (a1 n - a0 n) =
        w1 n * a0 n + w0 n * a1 n := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]; omega
    omega

private theorem vecDot_karatsuba_general (w1 w0 a1 a0 : Nat → Int) (K : Nat) :
    16384 * vecDot w1 a1 K +
    128 * (vecDot w1 a1 K + vecDot w0 a0 K - vecDot (fun k => w1 k - w0 k) (fun k => a1 k - a0 k) K) +
    vecDot w0 a0 K =
    vecDot (fun k => 128 * w1 k + w0 k) (fun k => 128 * a1 k + a0 k) K := by
  induction K with
  | zero => unfold vecDot; rfl
  | succ n ih =>
    unfold vecDot
    have hStep :
        16384 * (w1 n * a1 n) +
        128 * (w1 n * a1 n + w0 n * a0 n - (w1 n - w0 n) * (a1 n - a0 n)) +
        w0 n * a0 n =
        (128 * w1 n + w0 n) * (128 * a1 n + a0 n) := by
      simp only [Int.sub_mul, Int.mul_sub, Int.add_mul, Int.mul_add]
      have h1 : 128 * w1 n * (128 * a1 n) = 16384 * (w1 n * a1 n) := by
        rw [Int.mul_assoc, Int.mul_left_comm (w1 n) 128 (a1 n), ← Int.mul_assoc]; rfl
      have h2 : 128 * w1 n * a0 n = 128 * (w1 n * a0 n) := Int.mul_assoc 128 (w1 n) (a0 n)
      have h3 : w0 n * (128 * a1 n) = 128 * (w0 n * a1 n) := Int.mul_left_comm (w0 n) 128 (a1 n)
      omega
    omega

def clampRoundedQuotientNibble4 (roundedQuotient : Nat) : Nat := min roundedQuotient 15
def encodeRoundedQuotientEscape5 (roundedQuotient : Nat) : Nat := roundedQuotient - 15
def decodeClampedQuotientWithEscape5 (quotientNibble4 escape5 : Nat) : Nat :=
  quotientNibble4 + (if quotientNibble4 == 15 then escape5 else 0)

/-- **Theorem 11b (`subtractive_seven_octave_qnib4_esc5_clamping_roundtrip_exact`):**
    Exact `4`-bit `q_nib = min(q_r, 15)` + `5`-bit `esc5 = q_r - 15` (emitted iff `q_nib == 15`)
    escape clamping round-trip across `q_r ∈ [0..32]` (`max mag = 16,320`) and `q_r ∈ [0..46]`. -/
theorem subtractive_seven_octave_qnib4_esc5_clamping_roundtrip_exact :
    (∀ qr : Nat, qr ≤ 46 →
      let qNib := clampRoundedQuotientNibble4 qr; let esc5 := encodeRoundedQuotientEscape5 qr
      qNib < 16 ∧ (qNib == 15) = decide (15 ≤ qr) ∧ esc5 < 32 ∧
      (qr ≤ 32 → esc5 ≤ 17) ∧ decodeClampedQuotientWithEscape5 qNib esc5 = qr) ∧
    (encodeRoundedQuotientEscape5 32 = 17 ∧ 17 < 32 ∧ encodeRoundedQuotientEscape5 47 = 32) ∧
    (signMagRoundedQuotient512 0 = 0 ∧
     decodeClampedQuotientWithEscape5 (clampRoundedQuotientNibble4 (signMagRoundedQuotient512 0))
       (encodeRoundedQuotientEscape5 (signMagRoundedQuotient512 0)) = 0 ∧
     signMagRoundedQuotient512 ((bf16SevenOctCtzInt false 0 127).natAbs) = 32 ∧
     ∀ (sgn : Bool) (delta m7 : Nat), IsValidSevenOctCtz delta m7 →
       let mag := (bf16SevenOctCtzInt sgn delta m7).natAbs; let qr := signMagRoundedQuotient512 mag
       let qNib := clampRoundedQuotientNibble4 qr; let esc5 := encodeRoundedQuotientEscape5 qr
       mag ≤ 16320 ∧ qr ≤ 32 ∧ qNib < 16 ∧ esc5 ≤ 17 ∧ esc5 < 32 ∧
       decodeClampedQuotientWithEscape5 qNib esc5 = qr) := by
  have hRange46 : ∀ qr : Nat, qr ≤ 46 →
      let qNib := clampRoundedQuotientNibble4 qr; let esc5 := encodeRoundedQuotientEscape5 qr
      qNib < 16 ∧ (qNib == 15) = decide (15 ≤ qr) ∧ esc5 < 32 ∧
      (qr ≤ 32 → esc5 ≤ 17) ∧ decodeClampedQuotientWithEscape5 qNib esc5 = qr := by
    intro qr hqr
    unfold clampRoundedQuotientNibble4 encodeRoundedQuotientEscape5 decodeClampedQuotientWithEscape5
    by_cases h15 : 15 ≤ qr
    · have hMin : min qr 15 = 15 := by omega
      have hB : (min qr 15 == 15) = true := by rw [hMin]; rfl
      refine ⟨by omega, hB.trans (decide_eq_true h15).symm, by omega, fun _ => by omega, ?_⟩
      rw [hB, hMin]; dsimp; omega
    · have hMin : min qr 15 = qr := by omega
      have hB : (min qr 15 == 15) = false := by rw [hMin]; exact beq_false_of_ne (by omega)
      refine ⟨by omega, hB.trans (decide_eq_false h15).symm, by omega, fun _ => by omega, ?_⟩
      rw [hB, hMin]; rfl
  refine ⟨hRange46, ⟨by decide, by decide, by decide⟩, ⟨by decide, by decide, by decide, ?_⟩⟩
  intro sgn delta m7 hV
  have h7 := seven_octave_plus_ctz_bf16_bijection_exact.1 sgn delta m7 hV; dsimp only [] at h7 ⊢
  have hMagLe : (bf16SevenOctCtzInt sgn delta m7).natAbs ≤ 16320 := by omega
  have hQrLe : signMagRoundedQuotient512 (bf16SevenOctCtzInt sgn delta m7).natAbs ≤ 32 := by
    unfold signMagRoundedQuotient512; omega
  have hC := hRange46 (signMagRoundedQuotient512 (bf16SevenOctCtzInt sgn delta m7).natAbs) (by omega)
  exact ⟨hMagLe, hQrLe, hC.1, hC.2.2.2.1 hQrLe, hC.2.2.1, hC.2.2.2.2⟩

/-- **Theorem 11 (`subtractive_seven_octave_gated_streams_inline_neg0_unbiased_anchor_and_accum_cutoffs_exact`):**
    Complete formal verification of the final converged `STRICT_3PASS_6OCT_OFFLINE_SPEC.md`
    codec, universal subnormal/modal anchor, and `SINT32` / `StickyAccI64` accumulator cutoffs. -/
theorem subtractive_seven_octave_gated_streams_inline_neg0_unbiased_anchor_and_accum_cutoffs_exact :
    -- Part 1: 4-stream, 3-stream, and 2-stream exact lossless recovery across mag = 0 AND all 2,046 7-oct+ctz states
    (decodeSubtractiveSevenOctaveFourStream 0 = 0 ∧ decodeSubtractiveSevenOctaveThreeStream 0 = 0 ∧ decodeSubtractiveSevenOctaveTwoStream 0 = 0) ∧
    (∀ (sgn : Bool) (delta m7 : Nat),
      IsValidSevenOctCtz delta m7 →
      let mag := (bf16SevenOctCtzInt sgn delta m7).natAbs
      effectiveQuotientFromNibble mag = mag / 256 ∧
      effectiveQuotientFromNibble mag ≤ 63 ∧
      decodeSubtractiveSevenOctaveFourStream mag = mag ∧
      decodeSubtractiveSevenOctaveThreeStream mag = mag ∧
      decodeSubtractiveSevenOctaveTwoStream mag = mag ∧
      (1 ≤ effectiveQuotientFromNibble mag → mag % 2 = 0)) ∧
    -- Part 2: Inline -0.0 (0x8000) bijection & exact (0,0,0) Karatsuba contribution
    (band1SignedInt false 0 = 0 ∧ band1SignedInt true 0 = 0 ∧
      subtractiveRadix128High (band1SignedInt true 0) = 0 ∧
      subtractiveRadix128Low (band1SignedInt true 0) = 0 ∧
      subtractiveRadix128High (band1SignedInt true 0) - subtractiveRadix128Low (band1SignedInt true 0) = 0 ∧
      ∀ (s1 s2 : Bool) (delta m7 : Nat),
        IsValidSevenOctCtz delta m7 →
        (s1, (0 : Nat)) ≠ (s2, (bf16SevenOctCtzInt s2 delta m7).natAbs)) ∧
    -- Part 3: Unbiased row_anchor_exp_u8 ∈ [0..254] (255 = empty), pure-subnormal Band-1 containment, & deep_band_index == 0 modal spike
    ((∀ maxEv : Int, -6 ≤ maxEv → maxEv ≤ 254 → unbiasedRowAnchorExpU8 maxEv ≤ 254) ∧
     (∀ (m7 : Nat), 1 ≤ m7 → m7 < 128 →
       let vn := bf16ToVirtualNormal 0 m7;
       (-6 : Int) ≤ vn.1 ∧ vn.1 ≤ 0 ∧ (0 - vn.1).toNat ≤ 6) ∧
     (∀ (e m7 : Nat), e ≤ 254 → m7 < 128 → (0 < e ∨ 0 < m7) →
       let vn := bf16ToVirtualNormal e m7;
       1 ≤ vn.1 →
       unbiasedRowAnchorExpU8 vn.1 ≤ 254 ∧ (unbiasedRowAnchorExpU8 vn.1 : Int) - 7 * 0 = vn.1)) ∧
    -- Part 4: G ≤ 4 SINT32 A0|A1 << 7 safety + < 2^47 i64 bound, G = 8 SINT32 overflow, & A0|A1|A2 > 2^48 wall
    ((∀ (G : Nat) (w1 w0 a0h a0l a1h a1l : Nat → Int),
        G ≤ 4 →
        (∀ k, k < 64 * G →
          InSint8 (w1 k) ∧ InSint8 (w0 k) ∧ InSint8 (w1 k - w0 k) ∧
          InSint8 (a0h k) ∧ InSint8 (a0l k) ∧ InSint8 (a0h k - a0l k) ∧
          InSint8 (a1h k) ∧ InSint8 (a1l k) ∧ InSint8 (a1h k - a1l k)) →
        let res := dualWindowA0A1Fold w1 w0 a0h a0l a1h a1l (64 * G)
        res.1.natAbs < 2 ^ 31 ∧
        res.2.1.natAbs < 2 ^ 31 ∧
        res.2.2.1.natAbs < 2 ^ 31 ∧
        res.2.2.2.natAbs < 2 ^ 47 ∧
        res.2.2.2 =
          128 * vecDot (fun k => 128 * w1 k + w0 k) (fun k => 128 * a0h k + a0l k) (64 * G) +
                vecDot (fun k => 128 * w1 k + w0 k) (fun k => 128 * a1h k + a1l k) (64 * G)) ∧
     -- Sharp G = 8 (K = 512) SINT32 overflow counterexample on midFold
     (let c : Nat → Int := fun _ => -128
      let res := dualWindowA0A1Fold c c c c c c (64 * 8)
      res.2.2.1 = 2164260864 ∧ (2 ^ 31 : Int) ≤ res.2.2.1) ∧
     -- Sharp Triple-Window A0|A1|A2 > 2^48 counterexample even at G = 1 (K = 64)
     (let zMax : Nat → Int := fun _ => -16512
      let zZero : Nat → Int := fun _ => 0
      let triple64 := 16384 * vecDot zMax zMax 64 + 128 * vecDot zMax zZero 64 + vecDot zMax zZero 64
      triple64 = 285890203090944 ∧ (2 ^ 48 : Int) < triple64)) ∧
    -- Part 4b: Exact 4-bit q_nib = min(q_r, 15) + 5-bit esc5 = q_r - 15 escape clamping round-trip
    (∀ qr : Nat, qr ≤ 46 →
      let qNib := clampRoundedQuotientNibble4 qr
      let esc5 := encodeRoundedQuotientEscape5 qr
      qNib < 16 ∧ (qNib == 15) = decide (15 ≤ qr) ∧ esc5 < 32 ∧
      (qr ≤ 32 → esc5 ≤ 17) ∧ decodeClampedQuotientWithEscape5 qNib esc5 = qr) := by
  refine ⟨⟨by decide, by decide, by decide⟩, ?_, ?_, ?_, ?_,
          subtractive_seven_octave_qnib4_esc5_clamping_roundtrip_exact.1⟩
  · -- Part 1: All 2,046 nonzero 7-oct+ctz states
    intro sgn delta m7 hV
    dsimp only []
    have hThm9 := subtractive_seven_octave_sign_mag_nonneg_effective_quotient_exact.2 sgn delta m7 hV
    dsimp only [] at hThm9
    have h7 := seven_octave_plus_ctz_bf16_bijection_exact.1 sgn delta m7 hV
    dsimp only [] at h7
    have hMagLe0 : (bf16SevenOctCtzInt sgn delta m7).natAbs ≤ 16320 := by omega
    generalize hMagEq : (bf16SevenOctCtzInt sgn delta m7).natAbs = mag at hThm9 hMagLe0 ⊢
    have hBase := subtractive_seven_octave_sign_mag_nonneg_effective_quotient_exact.1 mag
    have hEq512 : 512 * (signMagRoundedQuotient512 mag : Int) + signMagRemainder9Bit mag = (mag : Int) := hBase.1
    have hDecomp := residual_low_nibble_decomp_exact mag
    have hEffEq : effectiveQuotientFromNibble mag = signMagEffectiveQuotient mag := hDecomp.2.2.1
    have hEffDiv : effectiveQuotientFromNibble mag = mag / 256 := hDecomp.2.2.2.1
    have hRecon : 256 * effectiveQuotientFromNibble mag + 32 * (residualLowNibble mag % 8) + (mag % 32) = mag := hDecomp.2.2.2.2
    have hDiv32 : 16 ≤ effectiveQuotientFromNibble mag → mag % 32 = 0 := by
      intro h; rw [hEffEq] at h; have hr := hThm9.2.1 h; omega
    have hDiv16 : 8 ≤ effectiveQuotientFromNibble mag → mag % 16 = 0 := by
      intro h; rw [hEffEq] at h; have hr := hThm9.2.2.1 h; omega
    have hDiv8 : 4 ≤ effectiveQuotientFromNibble mag → mag % 8 = 0 := by
      intro h; rw [hEffEq] at h; have hr := hThm9.2.2.2.1 h; omega
    have hDiv4 : 2 ≤ effectiveQuotientFromNibble mag → mag % 4 = 0 := by
      intro h; rw [hEffEq] at h; have hr := hThm9.2.2.2.2.1 h; omega
    have hDiv2 : 1 ≤ effectiveQuotientFromNibble mag → mag % 2 = 0 := by
      intro h; rw [hEffEq] at h; have hr := hThm9.2.2.2.2.2 h; omega
    refine ⟨hEffDiv, by omega, ?_, ?_, ?_, hDiv2⟩
    · unfold decodeSubtractiveSevenOctaveFourStream residualBit4 residualBit3 residualBit2 residualLowPair
      dsimp only []
      by_cases h16 : effectiveQuotientFromNibble mag < 16
      · by_cases h8 : effectiveQuotientFromNibble mag < 8
        · by_cases h4 : effectiveQuotientFromNibble mag < 4
          · by_cases h2 : effectiveQuotientFromNibble mag < 2
            · simp only [h16, h8, h4, h2, ↓reduceIte]; omega
            · have hd := hDiv4 (by omega); simp only [h16, h8, h4, h2, ↓reduceIte]; omega
          · have hd := hDiv8 (by omega)
            simp only [h16, h8, h4, show ¬(effectiveQuotientFromNibble mag < 2) by omega, ↓reduceIte]; omega
        · have hd := hDiv16 (by omega)
          simp only [h16, h8, show ¬(effectiveQuotientFromNibble mag < 4) by omega,
                     show ¬(effectiveQuotientFromNibble mag < 2) by omega, ↓reduceIte]; omega
      · have hd := hDiv32 (by omega)
        simp only [h16, show ¬(effectiveQuotientFromNibble mag < 8) by omega,
                   show ¬(effectiveQuotientFromNibble mag < 4) by omega,
                   show ¬(effectiveQuotientFromNibble mag < 2) by omega, ↓reduceIte]; omega
    · unfold decodeSubtractiveSevenOctaveThreeStream residualBit4 residualBits32 residualLowPair
      dsimp only []
      by_cases h16 : effectiveQuotientFromNibble mag < 16
      · by_cases h8 : effectiveQuotientFromNibble mag < 8
        · by_cases h2 : effectiveQuotientFromNibble mag < 2
          · simp only [h16, h8, h2, ↓reduceIte]; omega
          · have hd := hDiv4 (by omega); simp only [h16, h8, h2, ↓reduceIte]; omega
        · have hd := hDiv16 (by omega)
          simp only [h16, h8, show ¬(effectiveQuotientFromNibble mag < 2) by omega, ↓reduceIte]; omega
      · have hd := hDiv32 (by omega)
        simp only [h16, show ¬(effectiveQuotientFromNibble mag < 8) by omega,
                   show ¬(effectiveQuotientFromNibble mag < 2) by omega, ↓reduceIte]; omega
    · unfold decodeSubtractiveSevenOctaveTwoStream residualBit4 residualBits32 residualLowPair
      dsimp only []
      by_cases h8 : effectiveQuotientFromNibble mag < 8
      · by_cases h2 : effectiveQuotientFromNibble mag < 2
        · simp only [h8, h2, ↓reduceIte]; omega
        · have hd := hDiv4 (by omega); simp only [h8, h2, ↓reduceIte]; omega
      · have hd := hDiv16 (by omega)
        simp only [h8, show ¬(effectiveQuotientFromNibble mag < 2) by omega, ↓reduceIte]; omega
  · -- Part 2: Inline -0.0 bijection & zero contribution
    refine ⟨by decide, by decide, by decide, by decide, by decide, ?_⟩
    intro s1 s2 delta m7 hV hEq
    have h7 := seven_octave_plus_ctz_bf16_bijection_exact.1 s2 delta m7 hV
    dsimp only [] at h7
    have hMagEq : (0 : Nat) = (bf16SevenOctCtzInt s2 delta m7).natAbs := congrArg Prod.snd hEq
    omega
  · -- Part 3: Unbiased row_anchor_exp_u8 ∈ [0..254], pure subnormals in Band 1, modal deep_band_index == 0
    refine ⟨?_, ?_, ?_⟩
    · intro maxEv hLo hHi
      unfold unbiasedRowAnchorExpU8
      by_cases hNeg : maxEv < 0
      · simp only [hNeg, ↓reduceIte]; omega
      · simp only [hNeg, ↓reduceIte]; omega
    · intro m7 hm1 hm7
      have hU := universal_finite_bf16_subnormal_multiband_3pass_exact.2.1 false 0 m7 (by omega) hm7 (Or.inr (by omega))
      dsimp only [] at hU ⊢
      unfold bf16ToVirtualNormal at hU ⊢
      simp only [↓reduceIte] at hU ⊢
      have hMsbLe : msb14 m7 ≤ 6 := by
        unfold msb14
        simp only [show ¬(8192 ≤ m7) by omega, show ¬(4096 ≤ m7) by omega,
                   show ¬(2048 ≤ m7) by omega, show ¬(1024 ≤ m7) by omega,
                   show ¬(512 ≤ m7) by omega, show ¬(256 ≤ m7) by omega,
                   show ¬(128 ≤ m7) by omega, ↓reduceIte]
        by_cases h64 : 64 ≤ m7
        · simp only [h64, ↓reduceIte]; omega
        · by_cases h32 : 32 ≤ m7
          · simp only [h64, h32, ↓reduceIte]; omega
          · by_cases h16 : 16 ≤ m7
            · simp only [h64, h32, h16, ↓reduceIte]; omega
            · by_cases h8 : 8 ≤ m7
              · simp only [h64, h32, h16, h8, ↓reduceIte]; omega
              · by_cases h4 : 4 ≤ m7
                · simp only [h64, h32, h16, h8, h4, ↓reduceIte]; omega
                · by_cases h2 : 2 ≤ m7 <;> simp only [h64, h32, h16, h8, h4, h2, ↓reduceIte] <;> omega
      omega
    · intro e m7 he hm7 hnz
      dsimp only []
      intro hPos
      have hU := universal_finite_bf16_subnormal_multiband_3pass_exact.2.1 false e m7 he hm7 (by omega)
      unfold unbiasedRowAnchorExpU8
      have hNotNeg : ¬((bf16ToVirtualNormal e m7).1 < 0) := by omega
      simp only [hNotNeg, ↓reduceIte]
      omega
  · -- Part 4: G ≤ 4 SINT32 & < 2^47 bounds, G = 8 counterexample, A0|A1|A2 > 2^48 counterexample
    refine ⟨?_, ?_, ?_⟩
    · intro G w1 w0 a0h a0l a1h a1l hG hBounds
      dsimp only [dualWindowA0A1Fold]
      have hK : 64 * G ≤ 256 := by omega
      have hP1 : ∀ u v : Nat → Int,
          (∀ k, k < 64 * G → InSint8 (u k) ∧ InSint8 (v k)) →
          (vecDot u v (64 * G)).natAbs ≤ 64 * G * 16384 := by
        intro u v huv
        exact vecDot_abs_le_const u v (64 * G) 16384 fun k hk => by
          have hb := huv k hk
          unfold InSint8 at hb
          exact prod_natAbs_le_of_bounds (u k) (v k) 128 128 (by omega) (by omega)
      have hHH0 := hP1 w1 a0h (fun k hk => ⟨(hBounds k hk).1, (hBounds k hk).2.2.2.1⟩)
      have hHH1 := hP1 w1 a1h (fun k hk => ⟨(hBounds k hk).1, (hBounds k hk).2.2.2.2.2.2.1⟩)
      have hLL0 := hP1 w0 a0l (fun k hk => ⟨(hBounds k hk).2.1, (hBounds k hk).2.2.2.2.1⟩)
      have hLL1 := hP1 w0 a1l (fun k hk => ⟨(hBounds k hk).2.1, (hBounds k hk).2.2.2.2.2.2.2.1⟩)
      have hMidBound : ∀ (ah al : Nat → Int),
          (∀ k, k < 64 * G → InSint8 (ah k) ∧ InSint8 (al k)) →
          (vecDot w1 ah (64 * G) + vecDot w0 al (64 * G) -
           vecDot (fun k => w1 k - w0 k) (fun k => ah k - al k) (64 * G)).natAbs ≤
          64 * G * 32768 := by
        intro ah al ha
        rw [vecDot_mid_eq w1 w0 ah al (64 * G)]
        have h1 := hP1 w1 al (fun k hk => ⟨(hBounds k hk).1, (ha k hk).2⟩)
        have h2 := hP1 w0 ah (fun k hk => ⟨(hBounds k hk).2.1, (ha k hk).1⟩)
        have hTri := Int.natAbs_add_le (vecDot w1 al (64 * G)) (vecDot w0 ah (64 * G))
        omega
      have hMid0 := hMidBound a0h a0l (fun k hk => ⟨(hBounds k hk).2.2.2.1, (hBounds k hk).2.2.2.2.1⟩)
      have hMid1 := hMidBound a1h a1l (fun k hk => ⟨(hBounds k hk).2.2.2.2.2.2.1, (hBounds k hk).2.2.2.2.2.2.2.1⟩)
      have hFoldBound : ∀ (x y : Int) (B : Nat),
          x.natAbs ≤ B → y.natAbs ≤ B → (128 * x + y).natAbs ≤ 129 * B := by
        intro x y B hx hy
        have hTri := Int.natAbs_add_le (128 * x) y
        have hMul : (128 * x).natAbs = 128 * x.natAbs := by
          rw [Int.natAbs_mul]; rfl
        omega
      have hFHH := hFoldBound _ _ (64 * G * 16384) hHH0 hHH1
      have hFLL := hFoldBound _ _ (64 * G * 16384) hLL0 hLL1
      have hFMid := hFoldBound _ _ (64 * G * 32768) hMid0 hMid1
      have hIdent0 := vecDot_karatsuba_general w1 w0 a0h a0l (64 * G)
      have hIdent1 := vecDot_karatsuba_general w1 w0 a1h a1l (64 * G)
      have hZBound : ∀ (ah al : Nat → Int),
          (∀ k, k < 64 * G → InSint8 (ah k) ∧ InSint8 (al k)) →
          (vecDot (fun k => 128 * w1 k + w0 k) (fun k => 128 * ah k + al k) (64 * G)).natAbs ≤
          64 * G * 272646144 := by
        intro ah al ha
        exact vecDot_abs_le_const _ _ (64 * G) 272646144 fun k hk => by
          have hw1 := (hBounds k hk).1; have hw0 := (hBounds k hk).2.1
          have hah := (ha k hk).1; have hal := (ha k hk).2
          unfold InSint8 at hw1 hw0 hah hal
          exact prod_natAbs_le_of_bounds (128 * w1 k + w0 k) (128 * ah k + al k) 16512 16512
            (by omega) (by omega)
      have hD0 := hZBound a0h a0l (fun k hk => ⟨(hBounds k hk).2.2.2.1, (hBounds k hk).2.2.2.2.1⟩)
      have hD1 := hZBound a1h a1l (fun k hk => ⟨(hBounds k hk).2.2.2.2.2.2.1, (hBounds k hk).2.2.2.2.2.2.2.1⟩)
      have hTotalEq :
          16384 * (128 * vecDot w1 a0h (64 * G) + vecDot w1 a1h (64 * G)) +
          128 * (128 * (vecDot w1 a0h (64 * G) + vecDot w0 a0l (64 * G) -
                        vecDot (fun k => w1 k - w0 k) (fun k => a0h k - a0l k) (64 * G)) +
                 (vecDot w1 a1h (64 * G) + vecDot w0 a1l (64 * G) -
                  vecDot (fun k => w1 k - w0 k) (fun k => a1h k - a1l k) (64 * G))) +
          (128 * vecDot w0 a0l (64 * G) + vecDot w0 a1l (64 * G)) =
          128 * vecDot (fun k => 128 * w1 k + w0 k) (fun k => 128 * a0h k + a0l k) (64 * G) +
                vecDot (fun k => 128 * w1 k + w0 k) (fun k => 128 * a1h k + a1l k) (64 * G) := by
        omega
      have hTotalAbs :
          (128 * vecDot (fun k => 128 * w1 k + w0 k) (fun k => 128 * a0h k + a0l k) (64 * G) +
                 vecDot (fun k => 128 * w1 k + w0 k) (fun k => 128 * a1h k + a1l k) (64 * G)).natAbs ≤
          129 * (64 * G * 272646144) :=
        hFoldBound _ _ (64 * G * 272646144) hD0 hD1
      refine ⟨by omega, by omega, by omega, ?_, hTotalEq⟩
      rw [hTotalEq]
      have hG4 : 129 * (64 * G * 272646144) ≤ 129 * (64 * 4 * 272646144) := by omega
      have hLt47 : 129 * (64 * 4 * 272646144) < 2 ^ 47 := by decide
      omega
    · -- Sharp G = 8 SINT32 overflow counterexample
      have hVecConst : ∀ (a b : Int) (n : Nat), vecDot (fun _ => a) (fun _ => b) n = (n : Int) * (a * b) := by
        intro a b n
        induction n with
        | zero => unfold vecDot; simp
        | succ m ih =>
          unfold vecDot; rw [ih, Int.natCast_succ, Int.add_mul, Int.one_mul]
      dsimp only [dualWindowA0A1Fold]
      rw [hVecConst (-128) (-128) (64 * 8), hVecConst ((-128) - (-128)) ((-128) - (-128)) (64 * 8)]
      constructor <;> decide
    · -- Sharp Triple-Window A0|A1|A2 > 2^48 counterexample at G = 1 (K = 64)
      have hVecConst : ∀ (a b : Int) (n : Nat), vecDot (fun _ => a) (fun _ => b) n = (n : Int) * (a * b) := by
        intro a b n
        induction n with
        | zero => unfold vecDot; simp
        | succ m ih =>
          unfold vecDot; rw [ih, Int.natCast_succ, Int.add_mul, Int.one_mul]
      dsimp only []
      rw [hVecConst (-16512) (-16512) 64, hVecConst (-16512) 0 64]
      constructor <;> decide

/-! ## Part 5 (Theorem 12): Quad-SWAR `Pass 1A` Bit-Vector Identities -/

/-- Pack 8 nibbles (`0..15`) into a `BitVec 32` in little-endian lane order (`lane i` at bits `4*i..4*i+3`). -/
def packEightNibbles (nibbles : Fin 8 → Nat) : BitVec 32 :=
  BitVec.ofNat 32
    (nibbles 0 + nibbles 1 * 16 + nibbles 2 * 256 + nibbles 3 * 4096 +
     nibbles 4 * 65536 + nibbles 5 * 1048576 + nibbles 6 * 16777216 + nibbles 7 * 268435456)

/-- Extract nibble `lane` (`0..15`) from a `BitVec 32`. -/
def extractNibble (word : BitVec 32) (lane : Fin 8) : Nat :=
  (word.toNat / (16 ^ lane.val)) % 16

/-- 3-step SWAR dense mask collapse packing bit `4*i` of `maskWord` into bit `i` (`0..7`). -/
def collapseEightNibbleLsbToByte (maskWord : BitVec 32) : BitVec 32 :=
  let step1 := (maskWord ||| (maskWord >>> 3)) &&& (0x03030303#32)
  let step2 := (step1 ||| (step1 >>> 6)) &&& (0x000F000F#32)
  (step2 ||| (step2 >>> 12)) &&& (0x000000FF#32)

/-- Pack 4 bytes (`0..255`) into a `BitVec 32` in little-endian lane order (`lane i` at bits `8*i..8*i+7`). -/
def packFourBytes (bytes : Fin 4 → Nat) : BitVec 32 :=
  BitVec.ofNat 32
    (bytes 0 + bytes 1 * 256 + bytes 2 * 65536 + bytes 3 * 16777216)

/-- Extract byte `lane` (`0..255`) from a `BitVec 32`. -/
def extractByte (word : BitVec 32) (lane : Fin 4) : Nat :=
  (word.toNat / (256 ^ lane.val)) % 256

/-- Signed 4-bit extension `sext4 : [0..15] → [-8..7]`. -/
def signExtendNibble4 (rNibble : Nat) : Int :=
  if rNibble < 8 then (rNibble : Int) else (rNibble : Int) - 16

/-- Exact unsigned magnitude reconstructed from `(qRounded, rNibble, bit4, bit3, bit2, lowPair)`. -/
def quadMagnitudeNat (qRounded rNibble bit4 bit3 bit2 lowPair : Nat) : Nat :=
  ((qRounded : Int) * 512 + signExtendNibble4 rNibble * 32).toNat +
    (bit4 * 16 + bit3 * 8 + bit2 * 4 + lowPair)

/-- Pack 3 per-lane bit counts `(nBit4, nBit3, nBit2)` (`0..16`) into 10-bit Wave32 prefix-sum fields. -/
def packWave32Bit432Counts (nBit4 nBit3 nBit2 : Nat) : BitVec 32 :=
  BitVec.ofNat 32 nBit4 ||| (BitVec.ofNat 32 nBit3 <<< 10) ||| (BitVec.ofNat 32 nBit2 <<< 20)

/-- Pack `(nLowPair << 1)` and `((nEscape * 5) << 11)` into disjoint Wave32 prefix-sum fields. -/
def packWave32LowPairEscapeCounts (nLowPair nEscape : Nat) : BitVec 32 :=
  (BitVec.ofNat 32 nLowPair <<< 1) ||| (BitVec.ofNat 32 (nEscape * 5) <<< 11)

/-- Prefix sum over the first `count` lanes (`0 ≤ count ≤ 32`) in `Nat`. -/
def wave32PrefixSumNat (values : Fin 32 → Nat) : Nat → Nat
  | 0 => 0
  | k + 1 =>
    if h : k < 32 then wave32PrefixSumNat values k + values ⟨k, h⟩
    else wave32PrefixSumNat values k

/-- Prefix sum over the first `count` lanes (`0 ≤ count ≤ 32`) in `BitVec 32`. -/
def wave32PrefixSumBv32 (values : Fin 32 → BitVec 32) : Nat → BitVec 32
  | 0 => 0#32
  | k + 1 =>
    if h : k < 32 then wave32PrefixSumBv32 values k + values ⟨k, h⟩
    else wave32PrefixSumBv32 values k

/-- Extract bit `k` (`0` or `1`) of a natural number. -/
def bitAtNat (x k : Nat) : Nat := (x / (2 ^ k)) % 2

/-- 2-step SWAR deinterleave collecting even bits `(0, 2, 4, 6)` of `bits8` into bits `(0, 1, 2, 3)`. -/
def deinterleaveEven4Bits (bits8 : BitVec 32) : BitVec 32 :=
  let step0 := bits8 &&& (0x55#32)
  let step1 := (step0 ||| (step0 >>> 1)) &&& (0x33#32)
  (step1 ||| (step1 >>> 2)) &&& (0x0F#32)

/-- 2-step SWAR deinterleave collecting odd bits `(1, 3, 5, 7)` of `bits8` into bits `(0, 1, 2, 3)`. -/
def deinterleaveOdd4Bits (bits8 : BitVec 32) : BitVec 32 :=
  deinterleaveEven4Bits (bits8 >>> 1)

/-- Single-lane `0x01010101` `pdep4` deposit of 4-bit `src4` under 4-bit `mask4` into byte `lane`. -/
def pdep4ByteLane (mask4 src4 : Nat) (lane : Fin 4) : Nat :=
  if bitAtNat mask4 lane.val = 1 then
    let rank :=
      (if 0 < lane.val then bitAtNat mask4 0 else 0) +
      (if 1 < lane.val then bitAtNat mask4 1 else 0) +
      (if 2 < lane.val then bitAtNat mask4 2 else 0)
    bitAtNat src4 rank
  else 0

/-- 4-byte `0x01010101` `pdep4` LUT depositing `src4` bits into LSBs of active bytes of a `BitVec 32`. -/
def pdep4ToFourBytes (mask4 src4 : BitVec 32) : BitVec 32 :=
  packFourBytes (fun i => pdep4ByteLane mask4.toNat src4.toNat i)

/-- Sequential 2-bit consumption reference for `low_pair` across 4 lanes packed into 4 bytes. -/
def sequentialLowPairFourBytes (mask4 bits8 : Nat) : BitVec 32 :=
  let b0 := if bitAtNat mask4 0 = 1 then bits8 % 4 else 0
  let p1 := if bitAtNat mask4 0 = 1 then 2 else 0
  let b1 := if bitAtNat mask4 1 = 1 then (bits8 / (2 ^ p1)) % 4 else 0
  let p2 := p1 + (if bitAtNat mask4 1 = 1 then 2 else 0)
  let b2 := if bitAtNat mask4 2 = 1 then (bits8 / (2 ^ p2)) % 4 else 0
  let p3 := p2 + (if bitAtNat mask4 2 = 1 then 2 else 0)
  let b3 := if bitAtNat mask4 3 = 1 then (bits8 / (2 ^ p3)) % 4 else 0
  BitVec.ofNat 32 (b0 + b1 * 256 + b2 * 65536 + b3 * 16777216)

private theorem nat_testBit_eq_mod2 (n k : Nat) : n.testBit k = ((n / 2 ^ k) % 2 == 1) := by
  rw [Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.and_comm, Nat.and_one_is_mod]
  have hm : (n / 2 ^ k) % 2 < 2 := Nat.mod_lt _ (by decide)
  revert hm; generalize (n / 2 ^ k) % 2 = m; intro hm
  match m, hm with | 0, _ => rfl | 1, _ => rfl

private theorem nat_or_eq_add_of_and_eq_zero : ∀ (x y : Nat), (x &&& y = 0) → (x ||| y) = x + y := by
  intro x
  induction x using Nat.strongRecOn with
  | ind x ih =>
    intro y h
    by_cases hx0 : x = 0
    · subst hx0; simp
    · have hLt : x / 2 < x := Nat.div_lt_self (Nat.pos_of_ne_zero hx0) (by decide)
      have hDiv : (x / 2) &&& (y / 2) = 0 := by
        have hEq : (x &&& y) / 2 = (x / 2) &&& (y / 2) := by
          apply Nat.eq_of_testBit_eq; intro k
          rw [Nat.testBit_and, Nat.testBit_div_two, Nat.testBit_div_two, Nat.testBit_div_two, Nat.testBit_and]
        rw [← hEq, h]
      have hMod : (x % 2 = 0 ∨ y % 2 = 0) := by
        have h0 := congrArg (fun n => n.testBit 0) h
        rw [Nat.testBit_and, Nat.zero_testBit, Nat.testBit_zero, Nat.testBit_zero] at h0
        have xm : x % 2 < 2 := Nat.mod_lt x (by decide)
        have ym : y % 2 < 2 := Nat.mod_lt y (by decide)
        revert h0; generalize x % 2 = a at xm; generalize y % 2 = b at ym; intro h0
        match a, b, xm, ym with
        | 0, 0, _, _ | 0, 1, _, _ => exact Or.inl rfl
        | 1, 0, _, _ => exact Or.inr rfl
        | 1, 1, _, _ => simp at h0
      have hRec := ih (x / 2) hLt (y / 2) hDiv
      have hOrDiv : (x ||| y) / 2 = (x / 2) ||| (y / 2) := by
        apply Nat.eq_of_testBit_eq; intro k
        rw [Nat.testBit_or, Nat.testBit_div_two, Nat.testBit_div_two, Nat.testBit_div_two, Nat.testBit_or]
      have hOrMod : (x ||| y) % 2 = (x % 2) + (y % 2) := by
        have h0 : (x ||| y).testBit 0 = (x.testBit 0 || y.testBit 0) := Nat.testBit_or x y 0
        rw [Nat.testBit_zero, Nat.testBit_zero, Nat.testBit_zero] at h0
        have xm : x % 2 < 2 := Nat.mod_lt x (by decide)
        have ym : y % 2 < 2 := Nat.mod_lt y (by decide)
        have om : (x ||| y) % 2 < 2 := Nat.mod_lt _ (by decide)
        revert h0 hMod
        generalize (x ||| y) % 2 = c at om
        generalize x % 2 = a at xm
        generalize y % 2 = b at ym
        intro hMod h0
        match a, b, c, xm, ym, om with
        | 0, 0, 0, _, _, _ | 0, 1, 1, _, _, _ | 1, 0, 1, _, _, _ => rfl
        | 0, 0, 1, _, _, _ | 0, 1, 0, _, _, _ | 1, 0, 0, _, _, _ => simp at h0
        | 1, 1, _, _, _, _ => rcases hMod with h1 | h1 <;> simp at h1
      omega

private theorem nat_testBit_false_of_lt (a k : Nat) (h : a < 2 ^ k) : a.testBit k = false := by
  rw [Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt h]; rfl

private theorem nat_and_pow2_mul_eq_zero (a b k : Nat) (ha : a < 2 ^ k) : a &&& (b * 2 ^ k) = 0 := by
  apply Nat.eq_of_testBit_eq; intro j
  simp only [Nat.testBit_and, Nat.zero_testBit]
  by_cases hj : j < k
  · have hR : (b * 2 ^ k).testBit j = false := by
      rw [Nat.mul_comm, Nat.testBit_two_pow_mul]; simp [show ¬(k ≤ j) by omega]
    simp [hR]
  · have hL : a.testBit j = false :=
      nat_testBit_false_of_lt a j (Nat.lt_of_lt_of_le ha (Nat.pow_le_pow_right (by decide) (by omega)))
    simp [hL]

private theorem mask11111111_getLsbD (k : Nat) (hk : k < 32) :
    (0x11111111#32).getLsbD k = (k % 4 == 0) := by
  match k, hk with
  | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _
  | 8, _ | 9, _ | 10, _ | 11, _ | 12, _ | 13, _ | 14, _ | 15, _
  | 16, _ | 17, _ | 18, _ | 19, _ | 20, _ | 21, _ | 22, _ | 23, _
  | 24, _ | 25, _ | 26, _ | 27, _ | 28, _ | 29, _ | 30, _ | 31, _ => decide
  | _ + 32, h => omega

private theorem packEightNibbles_toNat (f : Fin 8 → Nat) (hf : ∀ i, f i < 16) :
    (packEightNibbles f).toNat =
      f 0 + f 1 * 16 + f 2 * 256 + f 3 * 4096 +
      f 4 * 65536 + f 5 * 1048576 + f 6 * 16777216 + f 7 * 268435456 := by
  have h0 := hf 0; have h1 := hf 1; have h2 := hf 2; have h3 := hf 3
  have h4 := hf 4; have h5 := hf 5; have h6 := hf 6; have h7 := hf 7
  unfold packEightNibbles; rw [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega)

private theorem extractNibble_packEightNibbles (f : Fin 8 → Nat) (hf : ∀ i, f i < 16) (lane : Fin 8) :
    extractNibble (packEightNibbles f) lane = f lane := by
  have h0 := hf 0; have h1 := hf 1; have h2 := hf 2; have h3 := hf 3
  have h4 := hf 4; have h5 := hf 5; have h6 := hf 6; have h7 := hf 7
  unfold extractNibble; rw [packEightNibbles_toNat f hf]
  match lane with
  | ⟨0, _⟩ => change (_ / 1) % 16 = f 0; omega
  | ⟨1, _⟩ => change (_ / 16) % 16 = f 1; omega
  | ⟨2, _⟩ => change (_ / 256) % 16 = f 2; omega
  | ⟨3, _⟩ => change (_ / 4096) % 16 = f 3; omega
  | ⟨4, _⟩ => change (_ / 65536) % 16 = f 4; omega
  | ⟨5, _⟩ => change (_ / 1048576) % 16 = f 5; omega
  | ⟨6, _⟩ => change (_ / 16777216) % 16 = f 6; omega
  | ⟨7, _⟩ => change (_ / 268435456) % 16 = f 7; omega

private theorem packEightNibbles_getLsbD (f : Fin 8 → Nat) (hf : ∀ i, f i < 16)
    (lane : Fin 8) (bit : Fin 4) :
    (packEightNibbles f).getLsbD (4 * lane.val + bit.val) = ((f lane / (2 ^ bit.val)) % 2 == 1) := by
  rw [← BitVec.testBit_toNat, packEightNibbles_toNat f hf, nat_testBit_eq_mod2]
  have hNib : (f 0 + f 1 * 16 + f 2 * 256 + f 3 * 4096 +
      f 4 * 65536 + f 5 * 1048576 + f 6 * 16777216 + f 7 * 268435456) / 2 ^ (4 * lane.val) % 16 = f lane := by
    have hPow : 2 ^ (4 * lane.val) = 16 ^ lane.val := by rw [Nat.pow_mul]
    rw [hPow]; exact (by simpa [extractNibble, packEightNibbles_toNat f hf] using extractNibble_packEightNibbles f hf lane)
  have hDiv : (f 0 + f 1 * 16 + f 2 * 256 + f 3 * 4096 +
      f 4 * 65536 + f 5 * 1048576 + f 6 * 16777216 + f 7 * 268435456) / 2 ^ (4 * lane.val + bit.val) % 2 =
      (f lane / 2 ^ bit.val) % 2 := by
    rw [Nat.pow_add, ← Nat.div_div_eq_div_mul]
    rcases bit with ⟨b, hb⟩
    match b, hb with
    | 0, _ | 1, _ | 2, _ | 3, _ => simp only [Nat.pow_zero, Nat.pow_succ]; omega
  rw [hDiv]

private theorem nibbleMaskStep_exact (prev src : Fin 8 → Nat) (hp : ∀ i, prev i < 2) (hs : ∀ i, src i < 16)
    (sh : Fin 4) :
    (packEightNibbles prev &&& (packEightNibbles src >>> sh.val)) =
      packEightNibbles (fun i => if prev i = 1 ∧ (src i / 2 ^ sh.val) % 2 = 1 then 1 else 0) := by
  have hRes2 : ∀ i, (if prev i = 1 ∧ (src i / 2 ^ sh.val) % 2 = 1 then 1 else 0) < 16 := fun _ => by split <;> decide
  apply BitVec.eq_of_getLsbD_eq
  intro k hk
  have hL : k / 4 < 8 := by omega
  have hB : k % 4 < 4 := Nat.mod_lt k (by decide)
  have hK : k = 4 * (k / 4) + k % 4 := by omega
  rw [hK, BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight,
      packEightNibbles_getLsbD prev (fun i => Nat.lt_trans (hp i) (by decide)) ⟨k / 4, hL⟩ ⟨k % 4, hB⟩,
      packEightNibbles_getLsbD _ hRes2 ⟨k / 4, hL⟩ ⟨k % 4, hB⟩]
  have hpv := hp ⟨k / 4, hL⟩
  match hb : k % 4, hB with
  | 0, _ =>
    have hS := packEightNibbles_getLsbD src hs ⟨k / 4, hL⟩ sh
    rw [show sh.val + (4 * (k / 4) + 0) = 4 * (k / 4) + sh.val by omega, hS]
    have hsm : (src ⟨k / 4, hL⟩ / 2 ^ sh.val) % 2 < 2 := Nat.mod_lt _ (by decide)
    simp only [Nat.pow_zero, Nat.div_one]
    by_cases h1 : prev ⟨k / 4, hL⟩ = 1 <;> by_cases h2 : (src ⟨k / 4, hL⟩ / 2 ^ sh.val) % 2 = 1 <;>
      simp [h1, h2] <;> omega
  | 1, _ =>
    have h0 : prev ⟨k / 4, hL⟩ / 2 ^ 1 % 2 = 0 := by omega
    have h1 : (if prev ⟨k / 4, hL⟩ = 1 ∧ src ⟨k / 4, hL⟩ / 2 ^ sh.val % 2 = 1 then 1 else 0) / 2 ^ 1 % 2 = 0 := by split <;> omega
    simp [h0, h1]
  | 2, _ =>
    have h0 : prev ⟨k / 4, hL⟩ / 2 ^ 2 % 2 = 0 := by omega
    have h1 : (if prev ⟨k / 4, hL⟩ = 1 ∧ src ⟨k / 4, hL⟩ / 2 ^ sh.val % 2 = 1 then 1 else 0) / 2 ^ 2 % 2 = 0 := by split <;> omega
    simp [h0, h1]
  | 3, _ =>
    have h0 : prev ⟨k / 4, hL⟩ / 2 ^ 3 % 2 = 0 := by omega
    have h1 : (if prev ⟨k / 4, hL⟩ = 1 ∧ src ⟨k / 4, hL⟩ / 2 ^ sh.val % 2 = 1 then 1 else 0) / 2 ^ 3 % 2 = 0 := by split <;> omega
    simp [h0, h1]

private theorem collapseEightNibbleLsbToByte_exact (bits : Fin 8 → Nat) (hb : ∀ i, bits i < 2) :
    let collapsed := collapseEightNibbleLsbToByte (packEightNibbles bits)
    collapsed.toNat < 256 ∧ ∀ i : Fin 8, bitAtNat collapsed.toNat i.val = bits i := by
  have h16 : ∀ i, bits i < 16 := fun i => Nat.lt_trans (hb i) (by decide)
  have hMask : ∀ (k : Nat) (hk : k < 32), (packEightNibbles bits)[k] =
      if k % 4 = 0 then (bits ⟨k / 4, by omega⟩ == 1) else false := by
    intro k hk
    have hL : k / 4 < 8 := by omega
    have hB : k % 4 < 4 := Nat.mod_lt k (by decide)
    have hGet : (packEightNibbles bits)[k] = (packEightNibbles bits).getLsbD (4 * (k / 4) + k % 4) := by
      rw [show 4 * (k / 4) + k % 4 = k by omega]; rfl
    rw [hGet, packEightNibbles_getLsbD bits h16 ⟨k / 4, hL⟩ ⟨k % 4, hB⟩]
    have hbi := hb ⟨k / 4, hL⟩
    by_cases h0 : k % 4 = 0
    · simp only [h0, ↓reduceIte, Nat.pow_zero, Nat.div_one]
      have hm : bits ⟨k / 4, hL⟩ % 2 = bits ⟨k / 4, hL⟩ := by omega
      rw [hm]
    · simp only [h0, ↓reduceIte]
      have : (bits ⟨k / 4, hL⟩ / 2 ^ (k % 4)) % 2 = 0 := by
        match k % 4, hB, h0 with
        | 1, _, _ | 2, _, _ | 3, _, _ => simp only [Nat.pow_zero, Nat.pow_succ]; omega
      simp [this]
  refine ⟨by unfold collapseEightNibbleLsbToByte; rw [BitVec.toNat_and]; exact Nat.lt_of_le_of_lt Nat.and_le_right (by decide), ?_⟩
  intro lane
  have hBit : (collapseEightNibbleLsbToByte (packEightNibbles bits)).getLsbD lane.val = (bits lane == 1) := by
    unfold collapseEightNibbleLsbToByte
    match lane with
    | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ | ⟨4, _⟩ | ⟨5, _⟩ | ⟨6, _⟩ | ⟨7, _⟩ =>
      simp [hMask]
  rw [← BitVec.testBit_toNat, nat_testBit_eq_mod2] at hBit
  unfold bitAtNat
  have hbi := hb lane
  have hMod : ((collapseEightNibbleLsbToByte (packEightNibbles bits)).toNat / 2 ^ lane.val) % 2 < 2 := Nat.mod_lt _ (by decide)
  revert hBit; generalize ((collapseEightNibbleLsbToByte (packEightNibbles bits)).toNat / 2 ^ lane.val) % 2 = a at hMod
  intro hBit
  match a, hMod with
  | 0, _ => simp at hBit; omega
  | 1, _ => simp at hBit; omega

private theorem packFourBytes_toNat (f : Fin 4 → Nat) (hf : ∀ i, f i < 256) :
    (packFourBytes f).toNat = f 0 + f 1 * 256 + f 2 * 65536 + f 3 * 16777216 := by
  have h0 := hf 0; have h1 := hf 1; have h2 := hf 2; have h3 := hf 3
  unfold packFourBytes; rw [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega)

private theorem extractByte_packFourBytes (f : Fin 4 → Nat) (hf : ∀ i, f i < 256) (lane : Fin 4) :
    extractByte (packFourBytes f) lane = f lane := by
  have h0 := hf 0; have h1 := hf 1; have h2 := hf 2; have h3 := hf 3
  unfold extractByte; rw [packFourBytes_toNat f hf]
  match lane with
  | ⟨0, _⟩ => change (_ / 1) % 256 = f 0; omega
  | ⟨1, _⟩ => change (_ / 256) % 256 = f 1; omega
  | ⟨2, _⟩ => change (_ / 65536) % 256 = f 2; omega
  | ⟨3, _⟩ => change (_ / 16777216) % 256 = f 3; omega

private theorem packFourBytes_getLsbD (f : Fin 4 → Nat) (hf : ∀ i, f i < 256)
    (k : Nat) (hk : k < 32) :
    (packFourBytes f).getLsbD k = ((f ⟨k / 8, by omega⟩ / 2 ^ (k % 8)) % 2 == 1) := by
  rw [← BitVec.testBit_toNat, packFourBytes_toNat f hf, nat_testBit_eq_mod2]
  have hByte : (f 0 + f 1 * 256 + f 2 * 65536 + f 3 * 16777216) / 2 ^ (8 * (k / 8)) % 256 = f ⟨k / 8, by omega⟩ := by
    have hPow : 2 ^ (8 * (k / 8)) = 256 ^ (k / 8) := by rw [Nat.pow_mul]
    rw [hPow]; exact (by simpa [extractByte, packFourBytes_toNat f hf] using extractByte_packFourBytes f hf ⟨k / 8, by omega⟩)
  have hK : k = 8 * (k / 8) + k % 8 := by omega
  have hDiv : (f 0 + f 1 * 256 + f 2 * 65536 + f 3 * 16777216) / 2 ^ (8 * (k / 8) + k % 8) % 2 =
      (f ⟨k / 8, by omega⟩ / 2 ^ (k % 8)) % 2 := by
    rw [Nat.pow_add, ← Nat.div_div_eq_div_mul]
    have hB : k % 8 < 8 := Nat.mod_lt k (by decide)
    match k % 8, hB with
    | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _ => simp only [Nat.pow_zero, Nat.pow_succ]; omega
  rw [← hK] at hDiv
  rw [hDiv]

private theorem deinterleaveEven4Bits_exact (bits8 : Nat) (h8 : bits8 < 256) :
    (deinterleaveEven4Bits (BitVec.ofNat 32 bits8)).toNat < 16 ∧
    ∀ r : Fin 4, bitAtNat (deinterleaveEven4Bits (BitVec.ofNat 32 bits8)).toNat r.val =
      bitAtNat bits8 (2 * r.val) := by
  refine ⟨by unfold deinterleaveEven4Bits; rw [BitVec.toNat_and]; exact Nat.lt_of_le_of_lt Nat.and_le_right (by decide), ?_⟩
  intro r
  have hGet : (deinterleaveEven4Bits (BitVec.ofNat 32 bits8)).getLsbD r.val =
      (BitVec.ofNat 32 bits8).getLsbD (2 * r.val) := by
    unfold deinterleaveEven4Bits
    match r with | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ => simp
  rw [← BitVec.testBit_toNat, ← BitVec.testBit_toNat,
      BitVec.toNat_ofNat, Nat.mod_eq_of_lt (Nat.lt_trans h8 (by decide)),
      nat_testBit_eq_mod2, nat_testBit_eq_mod2] at hGet
  unfold bitAtNat
  have hModL : ((deinterleaveEven4Bits (BitVec.ofNat 32 bits8)).toNat / 2 ^ r.val) % 2 < 2 := Nat.mod_lt _ (by decide)
  have hModR : (bits8 / 2 ^ (2 * r.val)) % 2 < 2 := Nat.mod_lt _ (by decide)
  revert hGet
  generalize ((deinterleaveEven4Bits (BitVec.ofNat 32 bits8)).toNat / 2 ^ r.val) % 2 = a at hModL
  generalize (bits8 / 2 ^ (2 * r.val)) % 2 = b at hModR
  intro hGet
  match a, b, hModL, hModR with
  | 0, 0, _, _ | 1, 1, _, _ => rfl
  | 0, 1, _, _ | 1, 0, _, _ => simp at hGet

private theorem deinterleaveOdd4Bits_exact (bits8 : Nat) (h8 : bits8 < 256) :
    (deinterleaveOdd4Bits (BitVec.ofNat 32 bits8)).toNat < 16 ∧
    ∀ r : Fin 4, bitAtNat (deinterleaveOdd4Bits (BitVec.ofNat 32 bits8)).toNat r.val =
      bitAtNat bits8 (2 * r.val + 1) := by
  have hShift : (BitVec.ofNat 32 bits8 >>> 1) = BitVec.ofNat 32 (bits8 / 2) := by
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_ushiftRight, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
        Nat.mod_eq_of_lt (Nat.lt_trans h8 (by decide)), Nat.shiftRight_eq_div_pow, Nat.pow_one]
    exact (Nat.mod_eq_of_lt (by omega)).symm
  have hEven := deinterleaveEven4Bits_exact (bits8 / 2) (by omega)
  unfold deinterleaveOdd4Bits; rw [hShift]
  refine ⟨hEven.1, fun r => ?_⟩
  rw [hEven.2 r]; unfold bitAtNat
  rw [Nat.div_div_eq_div_mul, Nat.mul_comm 2 (2 ^ (2 * r.val)), ← Nat.pow_succ]

/-- **Theorem 12 (`quad_swar_pass1a_cutoffs_magnitude_split_wave32_prefix_and_low_pair_pdep_exact`):**
    Formal verification of all 3 Quad-SWAR `Pass 1A` bit-vector identities (`Core Rule 13`):
    1. Borrow-free 8-nibble SWAR `effective_quotient` cutoffs (`< 16 / 8 / 4 / 2`, `0` on `q = 15`)
       and 3-step dense mask collapse (`0x03030303 -> 0x000F000F -> 0xFF`).
    2. Borrow/carry-free 4-byte SWAR high/low magnitude split
       `(q4 <<< 2) + (r_hi2 ^^^ 0x02020202) - 0x02020202` and `mag &&& 127`.
    3. 2-scan packed Wave32 prefix-sum zero-carry/zero-borrow (`pack432`, `pack0e`) and
       2-step even/odd `low_pair` deinterleave + 4-byte `pdep4` sequential consumption equivalence. -/
theorem quad_swar_pass1a_cutoffs_magnitude_split_wave32_prefix_and_low_pair_pdep_exact :
    -- Part 1: Borrow-free 8-nibble SWAR cutoffs & 3-step dense mask collapse
    (∀ (qNibbles rNibbles : Fin 8 → Nat),
      (∀ i : Fin 8, qNibbles i < 16 ∧ rNibbles i < 16 ∧ (qNibbles i = 0 → rNibbles i < 8)) →
      let qWord := packEightNibbles qNibbles
      let rWord := packEightNibbles rNibbles
      let rNegNib := (rWord >>> 3) &&& (0x11111111#32)
      let diffWord := qWord - rNegNib
      let nq := ~~~diffWord
      let m4 := (nq >>> 3) &&& (0x11111111#32)
      let m3 := m4 &&& (nq >>> 2)
      let m2 := m3 &&& (nq >>> 1)
      let m0 := m2 &&& nq
      (∀ i : Fin 8,
        let rNeg := rNibbles i / 8
        let effQ := 2 * qNibbles i - rNeg
        extractNibble diffWord i = qNibbles i - rNeg ∧
        extractNibble m4 i = (if effQ < 16 then 1 else 0) ∧
        extractNibble m3 i = (if effQ < 8  then 1 else 0) ∧
        extractNibble m2 i = (if effQ < 4  then 1 else 0) ∧
        extractNibble m0 i = (if effQ < 2  then 1 else 0) ∧
        (qNibbles i = 15 →
          29 ≤ effQ ∧ extractNibble m4 i = 0 ∧ extractNibble m3 i = 0 ∧
          extractNibble m2 i = 0 ∧ extractNibble m0 i = 0)) ∧
      (∀ i : Fin 8,
        let effQ := 2 * qNibbles i - rNibbles i / 8
        bitAtNat (collapseEightNibbleLsbToByte m4).toNat i.val = (if effQ < 16 then 1 else 0) ∧
        bitAtNat (collapseEightNibbleLsbToByte m3).toNat i.val = (if effQ < 8  then 1 else 0) ∧
        bitAtNat (collapseEightNibbleLsbToByte m2).toNat i.val = (if effQ < 4  then 1 else 0) ∧
        bitAtNat (collapseEightNibbleLsbToByte m0).toNat i.val = (if effQ < 2  then 1 else 0))) ∧
    -- Part 2: Borrow/carry-free 4-byte SWAR high/low magnitude split
    (∀ (qRounded rNibble bit4 bit3 bit2 lowPair : Fin 4 → Nat),
      (∀ i : Fin 4,
        qRounded i ≤ 32 ∧ rNibble i < 16 ∧ bit4 i < 2 ∧ bit3 i < 2 ∧ bit2 i < 2 ∧ lowPair i < 4 ∧
        (qRounded i = 0 → rNibble i < 8) ∧
        quadMagnitudeNat (qRounded i) (rNibble i) (bit4 i) (bit3 i) (bit2 i) (lowPair i) ≤ 16320) →
      let q4 := packFourBytes qRounded
      let rHi2 := packFourBytes (fun i => rNibble i / 4)
      let magHi4 := (q4 <<< 2) + (rHi2 ^^^ (0x02020202#32)) - (0x02020202#32)
      ∀ i : Fin 4,
        let mag := quadMagnitudeNat (qRounded i) (rNibble i) (bit4 i) (bit3 i) (bit2 i) (lowPair i)
        let baseNonneg := ((qRounded i : Int) * 512 + signExtendNibble4 (rNibble i) * 32).toNat
        let magOr :=
          (BitVec.ofNat 32 baseNonneg ||| (BitVec.ofNat 32 (bit4 i) <<< 4) |||
           (BitVec.ofNat 32 (bit3 i) <<< 3) ||| (BitVec.ofNat 32 (bit2 i) <<< 2) |||
           BitVec.ofNat 32 (lowPair i)).toNat
        let magLoOr :=
          ((BitVec.ofNat 32 (rNibble i % 4) <<< 5) ||| (BitVec.ofNat 32 (bit4 i) <<< 4) |||
           (BitVec.ofNat 32 (bit3 i) <<< 3) ||| (BitVec.ofNat 32 (bit2 i) <<< 2) |||
           BitVec.ofNat 32 (lowPair i)).toNat
        magOr = mag ∧
        mag / 128 < 128 ∧
        mag / 128 = 4 * qRounded i + ((rNibble i / 4) ^^^ 2) - 2 ∧
        extractByte magHi4 i = mag / 128 ∧
        mag % 128 = magLoOr) ∧
    -- Part 3: 2-scan packed Wave32 prefix-sum zero-carry & low-pair even/odd pdep4 equivalence
    ((∀ (nBit4 nBit3 nBit2 nLowPair nEscape : Fin 32 → Nat),
        (∀ j : Fin 32, nBit4 j ≤ 16 ∧ nBit3 j ≤ 16 ∧ nBit2 j ≤ 16 ∧ nLowPair j ≤ 16 ∧ nEscape j ≤ 16) →
        let pack432 := fun j => packWave32Bit432Counts (nBit4 j) (nBit3 j) (nBit2 j)
        let pack0e := fun j => packWave32LowPairEscapeCounts (nLowPair j) (nEscape j)
        (∀ count : Nat, count ≤ 32 →
          let sum432 := wave32PrefixSumBv32 pack432 count
          let sum0e := wave32PrefixSumBv32 pack0e count
          wave32PrefixSumNat nBit4 count ≤ 512 ∧
          wave32PrefixSumNat nBit3 count ≤ 512 ∧
          wave32PrefixSumNat nBit2 count ≤ 512 ∧
          (sum432 &&& (0x3FF#32)).toNat = wave32PrefixSumNat nBit4 count ∧
          ((sum432 >>> 10) &&& (0x3FF#32)).toNat = wave32PrefixSumNat nBit3 count ∧
          (sum432 >>> 20).toNat = wave32PrefixSumNat nBit2 count ∧
          2 * wave32PrefixSumNat nLowPair count ≤ 1024 ∧
          5 * wave32PrefixSumNat nEscape count ≤ 2560 ∧
          (sum0e &&& (0x7FF#32)).toNat = 2 * wave32PrefixSumNat nLowPair count ∧
          (sum0e >>> 11).toNat = 5 * wave32PrefixSumNat nEscape count) ∧
        (∀ lane : Fin 32,
          wave32PrefixSumBv32 pack432 (lane.val + 1) - pack432 lane = wave32PrefixSumBv32 pack432 lane.val ∧
          wave32PrefixSumBv32 pack0e (lane.val + 1) - pack0e lane = wave32PrefixSumBv32 pack0e lane.val)) ∧
     (∀ (mask4 bits8 : Nat), mask4 < 16 → bits8 < 256 →
       let m := BitVec.ofNat 32 mask4
       let b := BitVec.ofNat 32 bits8
       let ev := deinterleaveEven4Bits b
       let od := deinterleaveOdd4Bits b
       (pdep4ToFourBytes m ev ||| (pdep4ToFourBytes m od <<< 1)) =
         sequentialLowPairFourBytes mask4 bits8)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · -- Part 1: 8-nibble SWAR cutoffs & dense mask collapse
    intro qNibbles rNibbles hValid
    dsimp only []
    have hQ16 : ∀ i, qNibbles i < 16 := fun i => (hValid i).1
    have hR16 : ∀ i, rNibbles i < 16 := fun i => (hValid i).2.1
    have hRNeg2 : ∀ i, rNibbles i / 8 < 2 := fun i => by have := hR16 i; omega
    have hRNeg16 : ∀ i, rNibbles i / 8 < 16 := fun i => Nat.lt_trans (hRNeg2 i) (by decide)
    have hDiff16 : ∀ i, qNibbles i - rNibbles i / 8 < 16 := fun i => by have := hQ16 i; omega
    have hNotDiff16 : ∀ i, 15 - (qNibbles i - rNibbles i / 8) < 16 := fun i => by omega
    have hRNegEq : ((packEightNibbles rNibbles >>> 3) &&& (0x11111111#32)) =
        packEightNibbles (fun i => rNibbles i / 8) := by
      apply BitVec.eq_of_getLsbD_eq; intro k hk
      have hL : k / 4 < 8 := by omega
      have hB : k % 4 < 4 := Nat.mod_lt k (by decide)
      have hK : k = 4 * (k / 4) + k % 4 := by omega
      rw [BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight, mask11111111_getLsbD k hk]
      rw [hK, packEightNibbles_getLsbD _ hRNeg16 ⟨k / 4, hL⟩ ⟨k % 4, hB⟩]
      have hr := hR16 ⟨k / 4, hL⟩
      match hb : k % 4, hB with
      | 0, _ =>
        have h3 := packEightNibbles_getLsbD rNibbles hR16 ⟨k / 4, hL⟩ ⟨3, by decide⟩
        rw [show 3 + (4 * (k / 4) + 0) = 4 * (k / 4) + 3 by omega, h3,
            show (4 * (k / 4) + 0) % 4 = 0 by omega]
        simp only [beq_self_eq_true, Bool.and_true, Nat.pow_zero, Nat.div_one, show (2 : Nat) ^ 3 = 8 by decide]
      | 1, _ =>
        have h0 : rNibbles ⟨k / 4, hL⟩ / 8 / 2 ^ 1 % 2 = 0 := by omega
        simp [h0]
      | 2, _ =>
        have h0 : rNibbles ⟨k / 4, hL⟩ / 8 / 2 ^ 2 % 2 = 0 := by omega
        simp [h0]
      | 3, _ =>
        have h0 : rNibbles ⟨k / 4, hL⟩ / 8 / 2 ^ 3 % 2 = 0 := by omega
        simp [h0]
    have hDiffEq : packEightNibbles qNibbles - ((packEightNibbles rNibbles >>> 3) &&& (0x11111111#32)) =
        packEightNibbles (fun i => qNibbles i - rNibbles i / 8) := by
      rw [hRNegEq]; apply BitVec.eq_of_toNat_eq
      have hGe : ∀ i, rNibbles i / 8 ≤ qNibbles i := fun i => by
        have hv := hValid i; by_cases h0 : qNibbles i = 0
        · have := hv.2.2 h0; omega
        · omega
      have g0 := hGe 0; have g1 := hGe 1; have g2 := hGe 2; have g3 := hGe 3
      have g4 := hGe 4; have g5 := hGe 5; have g6 := hGe 6; have g7 := hGe 7
      have hLe : packEightNibbles (fun i => rNibbles i / 8) ≤ packEightNibbles qNibbles := by
        rw [BitVec.le_def, packEightNibbles_toNat qNibbles hQ16, packEightNibbles_toNat _ hRNeg16]
        omega
      rw [BitVec.toNat_sub_of_le hLe, packEightNibbles_toNat qNibbles hQ16,
          packEightNibbles_toNat _ hRNeg16, packEightNibbles_toNat _ hDiff16]
      omega
    have hNotEq : ~~~(packEightNibbles qNibbles - ((packEightNibbles rNibbles >>> 3) &&& (0x11111111#32))) =
        packEightNibbles (fun i => 15 - (qNibbles i - rNibbles i / 8)) := by
      rw [hDiffEq]; apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_not, packEightNibbles_toNat _ hDiff16, packEightNibbles_toNat _ hNotDiff16]
      have d0 := hDiff16 0; have d1 := hDiff16 1; have d2 := hDiff16 2; have d3 := hDiff16 3
      have d4 := hDiff16 4; have d5 := hDiff16 5; have d6 := hDiff16 6; have d7 := hDiff16 7
      omega
    let nqFun : Fin 8 → Nat := fun i => 15 - (qNibbles i - rNibbles i / 8)
    let f4 : Fin 8 → Nat := fun i => if 2 * qNibbles i - rNibbles i / 8 < 16 then 1 else 0
    let f3 : Fin 8 → Nat := fun i => if 2 * qNibbles i - rNibbles i / 8 < 8  then 1 else 0
    let f2 : Fin 8 → Nat := fun i => if 2 * qNibbles i - rNibbles i / 8 < 4  then 1 else 0
    let f0 : Fin 8 → Nat := fun i => if 2 * qNibbles i - rNibbles i / 8 < 2  then 1 else 0
    have hf4b : ∀ i, f4 i < 2 := fun i => by dsimp only [f4]; split <;> omega
    have hf3b : ∀ i, f3 i < 2 := fun i => by dsimp only [f3]; split <;> omega
    have hf2b : ∀ i, f2 i < 2 := fun i => by dsimp only [f2]; split <;> omega
    have hf0b : ∀ i, f0 i < 2 := fun i => by dsimp only [f0]; split <;> omega
    have hM4Eq : ((packEightNibbles nqFun >>> 3) &&& (0x11111111#32)) = packEightNibbles f4 := by
      have hOne : (0x11111111#32) = packEightNibbles (fun _ => 1) := by decide
      rw [BitVec.and_comm, hOne, nibbleMaskStep_exact (fun _ => 1) nqFun (fun _ => by decide) hNotDiff16 ⟨3, by decide⟩]
      congr 1; funext i
      have hv := hValid i; dsimp only [nqFun, f4]
      simp only [show (2 : Nat) ^ 3 = 8 by decide]
      by_cases h16 : 2 * qNibbles i - rNibbles i / 8 < 16 <;> simp [h16] <;> omega
    have hM3Eq : (packEightNibbles f4 &&& (packEightNibbles nqFun >>> 2)) = packEightNibbles f3 := by
      rw [nibbleMaskStep_exact f4 nqFun hf4b hNotDiff16 ⟨2, by decide⟩]
      congr 1; funext i
      have hv := hValid i; dsimp only [nqFun, f4, f3]
      simp only [show (2 : Nat) ^ 2 = 4 by decide]
      by_cases h8 : 2 * qNibbles i - rNibbles i / 8 < 8
      · have h16 : 2 * qNibbles i - rNibbles i / 8 < 16 := by omega
        simp [h8, h16]; omega
      · by_cases h16 : 2 * qNibbles i - rNibbles i / 8 < 16 <;> simp [h8, h16] <;> omega
    have hM2Eq : (packEightNibbles f3 &&& (packEightNibbles nqFun >>> 1)) = packEightNibbles f2 := by
      rw [nibbleMaskStep_exact f3 nqFun hf3b hNotDiff16 ⟨1, by decide⟩]
      congr 1; funext i
      have hv := hValid i; dsimp only [nqFun, f3, f2]
      simp only [show (2 : Nat) ^ 1 = 2 by decide]
      by_cases h4 : 2 * qNibbles i - rNibbles i / 8 < 4
      · have h8 : 2 * qNibbles i - rNibbles i / 8 < 8 := by omega
        simp [h4, h8]; omega
      · by_cases h8 : 2 * qNibbles i - rNibbles i / 8 < 8 <;> simp [h4, h8] <;> omega
    have hM0Eq : (packEightNibbles f2 &&& packEightNibbles nqFun) = packEightNibbles f0 := by
      have hSh0 : packEightNibbles nqFun = (packEightNibbles nqFun >>> 0) := by simp
      rw [hSh0, nibbleMaskStep_exact f2 nqFun hf2b hNotDiff16 ⟨0, by decide⟩]
      congr 1; funext i
      have hv := hValid i; dsimp only [nqFun, f2, f0]
      simp only [Nat.pow_zero, Nat.div_one]
      by_cases h2 : 2 * qNibbles i - rNibbles i / 8 < 2
      · have h4 : 2 * qNibbles i - rNibbles i / 8 < 4 := by omega
        simp [h2, h4]; omega
      · by_cases h4 : 2 * qNibbles i - rNibbles i / 8 < 4 <;> simp [h2, h4] <;> omega
    constructor
    · intro i
      rw [hNotEq, show (fun i => 15 - (qNibbles i - rNibbles i / 8)) = nqFun from rfl,
          hM4Eq, hM3Eq, hM2Eq, hM0Eq, hDiffEq]
      rw [extractNibble_packEightNibbles _ hDiff16 i,
          extractNibble_packEightNibbles f4 (fun j => Nat.lt_trans (hf4b j) (by decide)) i,
          extractNibble_packEightNibbles f3 (fun j => Nat.lt_trans (hf3b j) (by decide)) i,
          extractNibble_packEightNibbles f2 (fun j => Nat.lt_trans (hf2b j) (by decide)) i,
          extractNibble_packEightNibbles f0 (fun j => Nat.lt_trans (hf0b j) (by decide)) i]
      refine ⟨rfl, rfl, rfl, rfl, rfl, fun hq15 => ?_⟩
      have hr := hR16 i; dsimp only [f4, f3, f2, f0]; rw [hq15]
      refine ⟨by omega, ?_, ?_, ?_, ?_⟩ <;> (split <;> omega)
    · intro i
      rw [hNotEq, show (fun i => 15 - (qNibbles i - rNibbles i / 8)) = nqFun from rfl,
          hM4Eq, hM3Eq, hM2Eq, hM0Eq]
      exact ⟨(collapseEightNibbleLsbToByte_exact f4 hf4b).2 i,
             (collapseEightNibbleLsbToByte_exact f3 hf3b).2 i,
             (collapseEightNibbleLsbToByte_exact f2 hf2b).2 i,
             (collapseEightNibbleLsbToByte_exact f0 hf0b).2 i⟩
  · -- Part 2: 4-byte SWAR high/low magnitude split
    intro qRounded rNibble bit4 bit3 bit2 lowPair hValid
    dsimp only []
    have hQ256 : ∀ i, qRounded i < 256 := fun i => by have := (hValid i).1; omega
    have hQShl256 : ∀ i, 4 * qRounded i < 256 := fun i => by have := (hValid i).1; omega
    have hRHi256 : ∀ i, rNibble i / 4 < 256 := fun i => by have := (hValid i).2.1; omega
    have hRHiXor256 : ∀ i, ((rNibble i / 4) ^^^ 2) < 256 := fun i => by
      have hr := (hValid i).2.1
      have hq : rNibble i / 4 < 4 := by omega
      match hVal : rNibble i / 4, hq with
      | 0, _ | 1, _ | 2, _ | 3, _ => decide
    have hXorVal : ∀ x : Nat, x < 4 → (x ^^^ 2) = if x < 2 then x + 2 else x - 2 := by
      intro x hx
      match x, hx with
      | 0, _ | 1, _ | 2, _ | 3, _ => decide
    have hSum256 : ∀ i, 4 * qRounded i + ((rNibble i / 4) ^^^ 2) < 256 := fun i => by
      have hq := (hValid i).1; have hr := (hValid i).2.1
      rw [hXorVal (rNibble i / 4) (by omega)]; split <;> omega
    have hGe2 : ∀ i, 2 ≤ 4 * qRounded i + ((rNibble i / 4) ^^^ 2) := fun i => by
      have hv := hValid i
      rw [hXorVal (rNibble i / 4) (by omega)]
      by_cases hq0 : qRounded i = 0
      · have hr8 := hv.2.2.2.2.2.2.1 hq0; split <;> omega
      · split <;> omega
    have hRes256 : ∀ i, 4 * qRounded i + ((rNibble i / 4) ^^^ 2) - 2 < 256 := fun i => by
      have := hSum256 i; omega
    have hShlEq : (packFourBytes qRounded <<< 2) = packFourBytes (fun i => 4 * qRounded i) := by
      apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_shiftLeft, packFourBytes_toNat qRounded hQ256,
          packFourBytes_toNat _ hQShl256, Nat.shiftLeft_eq]
      have q0 := (hValid 0).1; have q1 := (hValid 1).1; have q2 := (hValid 2).1; have q3 := (hValid 3).1
      have hMod : (qRounded 0 + qRounded 1 * 256 + qRounded 2 * 65536 + qRounded 3 * 16777216) * 2 ^ 2 < 2 ^ 32 := by omega
      rw [Nat.mod_eq_of_lt hMod]; omega
    have hXorEq : (packFourBytes (fun i => rNibble i / 4) ^^^ (0x02020202#32)) =
        packFourBytes (fun i => (rNibble i / 4) ^^^ 2) := by
      have hConst : (0x02020202#32) = packFourBytes (fun _ => 2) := by decide
      rw [hConst]
      apply BitVec.eq_of_getLsbD_eq; intro k hk
      rw [BitVec.getLsbD_xor, packFourBytes_getLsbD _ hRHi256 k hk,
          packFourBytes_getLsbD _ (fun _ => by decide) k hk,
          packFourBytes_getLsbD _ hRHiXor256 k hk]
      have hLane : rNibble ⟨k / 8, by omega⟩ / 4 < 4 := by have := (hValid ⟨k / 8, by omega⟩).2.1; omega
      have hB : k % 8 < 8 := Nat.mod_lt k (by decide)
      generalize rNibble ⟨k / 8, by omega⟩ / 4 = x at hLane ⊢
      generalize k % 8 = b at hB ⊢
      match x, hLane, b, hB with
      | 0, _, 0, _ | 0, _, 1, _ | 0, _, 2, _ | 0, _, 3, _ | 0, _, 4, _ | 0, _, 5, _ | 0, _, 6, _ | 0, _, 7, _
      | 1, _, 0, _ | 1, _, 1, _ | 1, _, 2, _ | 1, _, 3, _ | 1, _, 4, _ | 1, _, 5, _ | 1, _, 6, _ | 1, _, 7, _
      | 2, _, 0, _ | 2, _, 1, _ | 2, _, 2, _ | 2, _, 3, _ | 2, _, 4, _ | 2, _, 5, _ | 2, _, 6, _ | 2, _, 7, _
      | 3, _, 0, _ | 3, _, 1, _ | 3, _, 2, _ | 3, _, 3, _ | 3, _, 4, _ | 3, _, 5, _ | 3, _, 6, _ | 3, _, 7, _ =>
        decide
    have hMagHi4Eq :
        (packFourBytes qRounded <<< 2) + (packFourBytes (fun i => rNibble i / 4) ^^^ (0x02020202#32)) -
          (0x02020202#32) =
        packFourBytes (fun i => 4 * qRounded i + ((rNibble i / 4) ^^^ 2) - 2) := by
      rw [hShlEq, hXorEq]
      apply BitVec.eq_of_toNat_eq
      have s0 := hSum256 0; have s1 := hSum256 1; have s2 := hSum256 2; have s3 := hSum256 3
      have g0 := hGe2 0; have g1 := hGe2 1; have g2 := hGe2 2; have g3 := hGe2 3
      have cVal : (0x02020202#32).toNat = 2 + 2 * 256 + 2 * 65536 + 2 * 16777216 := by decide
      have hAddLt : (packFourBytes (fun i => 4 * qRounded i)).toNat +
          (packFourBytes (fun i => (rNibble i / 4) ^^^ 2)).toNat < 2 ^ 32 := by
        rw [packFourBytes_toNat _ hQShl256, packFourBytes_toNat _ hRHiXor256]; omega
      have hLe : (0x02020202#32) ≤
          packFourBytes (fun i => 4 * qRounded i) + packFourBytes (fun i => (rNibble i / 4) ^^^ 2) := by
        rw [BitVec.le_def, BitVec.toNat_add, Nat.mod_eq_of_lt hAddLt,
            packFourBytes_toNat _ hQShl256, packFourBytes_toNat _ hRHiXor256, cVal]; omega
      rw [BitVec.toNat_sub_of_le hLe, BitVec.toNat_add, Nat.mod_eq_of_lt hAddLt,
          packFourBytes_toNat _ hQShl256, packFourBytes_toNat _ hRHiXor256,
          packFourBytes_toNat _ hRes256, cVal]; omega
    intro i
    have hv := hValid i
    have hq := hv.1; have hr := hv.2.1; have hb4 := hv.2.2.1; have hb3 := hv.2.2.2.1
    have hb2 := hv.2.2.2.2.1; have hb10 := hv.2.2.2.2.2.1
    have hq0 := hv.2.2.2.2.2.2.1; have hMagLe := hv.2.2.2.2.2.2.2
    have hBaseNonneg : 0 ≤ (qRounded i : Int) * 512 + signExtendNibble4 (rNibble i) * 32 := by
      unfold signExtendNibble4
      by_cases hr8 : rNibble i < 8
      · simp only [hr8, ↓reduceIte]; omega
      · have hqPos : 1 ≤ qRounded i := by
          by_cases h0 : qRounded i = 0
          · exact absurd (hq0 h0) hr8
          · omega
        simp only [hr8, ↓reduceIte]; omega
    have hBaseMod32 : ((qRounded i : Int) * 512 + signExtendNibble4 (rNibble i) * 32).toNat % 32 = 0 := by
      unfold signExtendNibble4
      by_cases hr8 : rNibble i < 8
      · simp only [hr8, ↓reduceIte]; omega
      · have hqPos : 1 ≤ qRounded i := by
          by_cases h0 : qRounded i = 0
          · exact absurd (hq0 h0) hr8
          · omega
        simp only [hr8, ↓reduceIte]; omega
    have hBaseLt : ((qRounded i : Int) * 512 + signExtendNibble4 (rNibble i) * 32).toNat < 2 ^ 32 := by
      unfold quadMagnitudeNat at hMagLe; omega
    have hDisjointOr : ∀ (x y : Nat), x < 2 ^ 32 → y < 2 ^ 32 → (x &&& y = 0) →
        (BitVec.ofNat 32 x ||| BitVec.ofNat 32 y).toNat = x + y := by
      intro x y hx hy hDisj
      rw [BitVec.toNat_or, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
          Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy, nat_or_eq_add_of_and_eq_zero x y hDisj]
    have hLow5Or :
        ((BitVec.ofNat 32 (bit4 i) <<< 4) ||| (BitVec.ofNat 32 (bit3 i) <<< 3) |||
         (BitVec.ofNat 32 (bit2 i) <<< 2) ||| BitVec.ofNat 32 (lowPair i)).toNat =
        bit4 i * 16 + bit3 i * 8 + bit2 i * 4 + lowPair i := by
      rw [BitVec.toNat_or, BitVec.toNat_or, BitVec.toNat_or,
          BitVec.toNat_shiftLeft, BitVec.toNat_shiftLeft, BitVec.toNat_shiftLeft,
          BitVec.toNat_ofNat, BitVec.toNat_ofNat, BitVec.toNat_ofNat, BitVec.toNat_ofNat]
      simp only [Nat.shiftLeft_eq]
      rw [Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega),
          Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega),
          Nat.mod_eq_of_lt (by omega)]
      have h1 : (bit4 i * 2 ^ 4) ||| (bit3 i * 2 ^ 3) = bit4 i * 16 + bit3 i * 8 := by
        rw [Nat.or_comm, nat_or_eq_add_of_and_eq_zero _ _ (nat_and_pow2_mul_eq_zero _ _ 4 (by omega))]; omega
      have h2 : (bit4 i * 16 + bit3 i * 8) ||| (bit2 i * 2 ^ 2) = bit4 i * 16 + bit3 i * 8 + bit2 i * 4 := by
        have hEq : bit4 i * 16 + bit3 i * 8 = (bit4 i * 2 + bit3 i) * 2 ^ 3 := by omega
        rw [Nat.or_comm, hEq, nat_or_eq_add_of_and_eq_zero _ _ (nat_and_pow2_mul_eq_zero _ _ 3 (by omega))]; omega
      have h3 : (bit4 i * 16 + bit3 i * 8 + bit2 i * 4) ||| lowPair i = bit4 i * 16 + bit3 i * 8 + bit2 i * 4 + lowPair i := by
        have hEq : bit4 i * 16 + bit3 i * 8 + bit2 i * 4 = (bit4 i * 4 + bit3 i * 2 + bit2 i) * 2 ^ 2 := by omega
        rw [Nat.or_comm, hEq, nat_or_eq_add_of_and_eq_zero _ _ (nat_and_pow2_mul_eq_zero _ _ 2 (by omega))]; omega
      rw [h1, h2, h3]
    have hAndMod32 : ∀ (a b : Nat), a % 32 = 0 → b < 32 → a &&& b = 0 := by
      intro a b ha hb32
      rw [Nat.and_comm, show a = (a / 32) * 2 ^ 5 by omega]
      exact nat_and_pow2_mul_eq_zero b (a / 32) 5 (by omega)
    have hMagOrEq :
        (BitVec.ofNat 32 ((qRounded i : Int) * 512 + signExtendNibble4 (rNibble i) * 32).toNat |||
          (BitVec.ofNat 32 (bit4 i) <<< 4) ||| (BitVec.ofNat 32 (bit3 i) <<< 3) |||
          (BitVec.ofNat 32 (bit2 i) <<< 2) ||| BitVec.ofNat 32 (lowPair i)).toNat =
        quadMagnitudeNat (qRounded i) (rNibble i) (bit4 i) (bit3 i) (bit2 i) (lowPair i) := by
      have hAssoc :
          (BitVec.ofNat 32 ((qRounded i : Int) * 512 + signExtendNibble4 (rNibble i) * 32).toNat |||
            (BitVec.ofNat 32 (bit4 i) <<< 4) ||| (BitVec.ofNat 32 (bit3 i) <<< 3) |||
            (BitVec.ofNat 32 (bit2 i) <<< 2) ||| BitVec.ofNat 32 (lowPair i)) =
          (BitVec.ofNat 32 ((qRounded i : Int) * 512 + signExtendNibble4 (rNibble i) * 32).toNat |||
            BitVec.ofNat 32 (bit4 i * 16 + bit3 i * 8 + bit2 i * 4 + lowPair i)) := by
        simp only [BitVec.or_assoc]
        congr 1
        apply BitVec.eq_of_toNat_eq
        rw [← BitVec.or_assoc, ← BitVec.or_assoc, hLow5Or, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
      rw [hAssoc]
      unfold quadMagnitudeNat
      exact hDisjointOr _ _ hBaseLt (by omega) (hAndMod32 _ _ hBaseMod32 (by omega))
    have hMagLoOrEq :
        ((BitVec.ofNat 32 (rNibble i % 4) <<< 5) ||| (BitVec.ofNat 32 (bit4 i) <<< 4) |||
          (BitVec.ofNat 32 (bit3 i) <<< 3) ||| (BitVec.ofNat 32 (bit2 i) <<< 2) |||
          BitVec.ofNat 32 (lowPair i)).toNat =
        (rNibble i % 4) * 32 + (bit4 i * 16 + bit3 i * 8 + bit2 i * 4 + lowPair i) := by
      have hAssoc :
          ((BitVec.ofNat 32 (rNibble i % 4) <<< 5) ||| (BitVec.ofNat 32 (bit4 i) <<< 4) |||
            (BitVec.ofNat 32 (bit3 i) <<< 3) ||| (BitVec.ofNat 32 (bit2 i) <<< 2) |||
            BitVec.ofNat 32 (lowPair i)) =
          (BitVec.ofNat 32 ((rNibble i % 4) * 32) |||
            BitVec.ofNat 32 (bit4 i * 16 + bit3 i * 8 + bit2 i * 4 + lowPair i)) := by
        simp only [BitVec.or_assoc]
        congr 1
        · apply BitVec.eq_of_toNat_eq
          rw [BitVec.toNat_shiftLeft, BitVec.toNat_ofNat, BitVec.toNat_ofNat, Nat.shiftLeft_eq]
          have : rNibble i % 4 < 4 := Nat.mod_lt _ (by decide)
          rw [Nat.mod_eq_of_lt (by omega : rNibble i % 4 < 2 ^ 32),
              Nat.mod_eq_of_lt (by omega : (rNibble i % 4) * 2 ^ 5 < 2 ^ 32)]
        · apply BitVec.eq_of_toNat_eq
          rw [← BitVec.or_assoc, ← BitVec.or_assoc, hLow5Or, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
      rw [hAssoc]
      have hr4 : rNibble i % 4 < 4 := Nat.mod_lt _ (by decide)
      exact hDisjointOr _ _ (by omega) (by omega) (hAndMod32 _ _ (by omega) (by omega))
    have hMagHiEq :
        quadMagnitudeNat (qRounded i) (rNibble i) (bit4 i) (bit3 i) (bit2 i) (lowPair i) / 128 =
        4 * qRounded i + ((rNibble i / 4) ^^^ 2) - 2 := by
      rw [hXorVal (rNibble i / 4) (by omega)]
      unfold quadMagnitudeNat signExtendNibble4
      by_cases hr8 : rNibble i < 8
      · simp only [hr8, ↓reduceIte]; split <;> omega
      · have hqPos : 1 ≤ qRounded i := by
          by_cases h0 : qRounded i = 0
          · exact absurd (hq0 h0) hr8
          · omega
        simp only [hr8, ↓reduceIte]; split <;> omega
    have hMagLoEq :
        quadMagnitudeNat (qRounded i) (rNibble i) (bit4 i) (bit3 i) (bit2 i) (lowPair i) % 128 =
        (rNibble i % 4) * 32 + (bit4 i * 16 + bit3 i * 8 + bit2 i * 4 + lowPair i) := by
      unfold quadMagnitudeNat signExtendNibble4
      by_cases hr8 : rNibble i < 8
      · simp only [hr8, ↓reduceIte]; omega
      · have hqPos : 1 ≤ qRounded i := by
          by_cases h0 : qRounded i = 0
          · exact absurd (hq0 h0) hr8
          · omega
        simp only [hr8, ↓reduceIte]; omega
    rw [hMagHi4Eq, extractByte_packFourBytes _ hRes256 i, hMagLoOrEq]
    exact ⟨hMagOrEq, by omega, hMagHiEq, hMagHiEq.symm, hMagLoEq⟩
  · -- Part 3a: 2-scan packed Wave32 prefix-sum zero-carry & zero-borrow
    intro nBit4 nBit3 nBit2 nLowPair nEscape hBounds
    dsimp only []
    have hPrefixLe : ∀ (f : Fin 32 → Nat), (∀ j, f j ≤ 16) →
        ∀ count, count ≤ 32 → wave32PrefixSumNat f count ≤ count * 16 := by
      intro f hf count hC
      induction count with
      | zero => unfold wave32PrefixSumNat; omega
      | succ k ih =>
        unfold wave32PrefixSumNat
        have hk : k < 32 := by omega
        simp only [hk, ↓reduceDIte]
        have hPrev := ih (by omega)
        have hCur := hf ⟨k, hk⟩
        omega
    have hPack432ToNat : ∀ j : Fin 32,
        (packWave32Bit432Counts (nBit4 j) (nBit3 j) (nBit2 j)).toNat =
        nBit4 j + nBit3 j * 1024 + nBit2 j * 1048576 := by
      intro j; have hb := hBounds j; have h4 := hb.1; have h3 := hb.2.1; have h2 := hb.2.2.1
      unfold packWave32Bit432Counts
      rw [BitVec.toNat_or, BitVec.toNat_or, BitVec.toNat_shiftLeft, BitVec.toNat_shiftLeft,
          BitVec.toNat_ofNat, BitVec.toNat_ofNat, BitVec.toNat_ofNat]
      simp only [Nat.shiftLeft_eq]
      rw [Nat.mod_eq_of_lt (by omega : nBit4 j < 2 ^ 32),
          Nat.mod_eq_of_lt (by omega : nBit3 j < 2 ^ 32),
          Nat.mod_eq_of_lt (by omega : nBit3 j * 2 ^ 10 < 2 ^ 32),
          Nat.mod_eq_of_lt (by omega : nBit2 j < 2 ^ 32),
          Nat.mod_eq_of_lt (by omega : nBit2 j * 2 ^ 20 < 2 ^ 32)]
      rw [nat_or_eq_add_of_and_eq_zero _ _ (nat_and_pow2_mul_eq_zero _ _ 10 (by omega)),
          nat_or_eq_add_of_and_eq_zero _ _ (nat_and_pow2_mul_eq_zero _ _ 20 (by omega))]
    have hPack0eToNat : ∀ j : Fin 32,
        (packWave32LowPairEscapeCounts (nLowPair j) (nEscape j)).toNat =
        2 * nLowPair j + 5 * nEscape j * 2048 := by
      intro j; have hb := hBounds j; have h10 := hb.2.2.2.1; have hEsc := hb.2.2.2.2
      unfold packWave32LowPairEscapeCounts
      rw [BitVec.toNat_or, BitVec.toNat_shiftLeft, BitVec.toNat_shiftLeft,
          BitVec.toNat_ofNat, BitVec.toNat_ofNat]
      simp only [Nat.shiftLeft_eq]
      rw [Nat.mod_eq_of_lt (by omega : nLowPair j < 2 ^ 32),
          Nat.mod_eq_of_lt (by omega : nLowPair j * 2 ^ 1 < 2 ^ 32),
          Nat.mod_eq_of_lt (by omega : nEscape j * 5 < 2 ^ 32),
          Nat.mod_eq_of_lt (by omega : nEscape j * 5 * 2 ^ 11 < 2 ^ 32)]
      rw [nat_or_eq_add_of_and_eq_zero _ _ (nat_and_pow2_mul_eq_zero _ _ 11 (by omega))]; omega
    have hSum432Eq : ∀ count, count ≤ 32 →
        (wave32PrefixSumBv32 (fun j => packWave32Bit432Counts (nBit4 j) (nBit3 j) (nBit2 j)) count).toNat =
        wave32PrefixSumNat nBit4 count +
        wave32PrefixSumNat nBit3 count * 1024 +
        wave32PrefixSumNat nBit2 count * 1048576 := by
      intro count hC
      induction count with
      | zero => simp [wave32PrefixSumBv32, wave32PrefixSumNat]
      | succ k ih =>
        have hk : k < 32 := by omega
        simp only [wave32PrefixSumBv32, wave32PrefixSumNat, hk, ↓reduceDIte]
        rw [BitVec.toNat_add, ih (by omega), hPack432ToNat ⟨k, hk⟩]
        have b4 := hPrefixLe nBit4 (fun j => (hBounds j).1) k (by omega)
        have b3 := hPrefixLe nBit3 (fun j => (hBounds j).2.1) k (by omega)
        have b2 := hPrefixLe nBit2 (fun j => (hBounds j).2.2.1) k (by omega)
        have c4 := (hBounds ⟨k, hk⟩).1; have c3 := (hBounds ⟨k, hk⟩).2.1; have c2 := (hBounds ⟨k, hk⟩).2.2.1
        rw [Nat.mod_eq_of_lt (by omega)]; omega
    have hSum0eEq : ∀ count, count ≤ 32 →
        (wave32PrefixSumBv32 (fun j => packWave32LowPairEscapeCounts (nLowPair j) (nEscape j)) count).toNat =
        2 * wave32PrefixSumNat nLowPair count +
        5 * wave32PrefixSumNat nEscape count * 2048 := by
      intro count hC
      induction count with
      | zero => simp [wave32PrefixSumBv32, wave32PrefixSumNat]
      | succ k ih =>
        have hk : k < 32 := by omega
        simp only [wave32PrefixSumBv32, wave32PrefixSumNat, hk, ↓reduceDIte]
        rw [BitVec.toNat_add, ih (by omega), hPack0eToNat ⟨k, hk⟩]
        have b10 := hPrefixLe nLowPair (fun j => (hBounds j).2.2.2.1) k (by omega)
        have bE := hPrefixLe nEscape (fun j => (hBounds j).2.2.2.2) k (by omega)
        have c10 := (hBounds ⟨k, hk⟩).2.2.2.1; have cE := (hBounds ⟨k, hk⟩).2.2.2.2
        rw [Nat.mod_eq_of_lt (by omega)]; omega
    constructor
    · intro count hC
      have b4 := hPrefixLe nBit4 (fun j => (hBounds j).1) count hC
      have b3 := hPrefixLe nBit3 (fun j => (hBounds j).2.1) count hC
      have b2 := hPrefixLe nBit2 (fun j => (hBounds j).2.2.1) count hC
      have b10 := hPrefixLe nLowPair (fun j => (hBounds j).2.2.2.1) count hC
      have bE := hPrefixLe nEscape (fun j => (hBounds j).2.2.2.2) count hC
      have h432 := hSum432Eq count hC
      have h0e := hSum0eEq count hC
      refine ⟨by omega, by omega, by omega, ?_, ?_, ?_, by omega, by omega, ?_, ?_⟩
      · rw [BitVec.toNat_and, h432, show (0x3FF#32).toNat = 2 ^ 10 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]
        omega
      · rw [BitVec.toNat_and, BitVec.toNat_ushiftRight, h432, Nat.shiftRight_eq_div_pow,
            show (0x3FF#32).toNat = 2 ^ 10 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]
        omega
      · rw [BitVec.toNat_ushiftRight, h432, Nat.shiftRight_eq_div_pow]
        omega
      · rw [BitVec.toNat_and, h0e, show (0x7FF#32).toNat = 2 ^ 11 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]
        omega
      · rw [BitVec.toNat_ushiftRight, h0e, Nat.shiftRight_eq_div_pow]
        omega
    · intro lane
      have hSub : ∀ (f : Fin 32 → BitVec 32),
          wave32PrefixSumBv32 f (lane.val + 1) - f lane = wave32PrefixSumBv32 f lane.val := by
        intro f
        rw [wave32PrefixSumBv32]
        simp only [lane.isLt, ↓reduceDIte, Fin.eta]
        exact BitVec.add_sub_cancel _ _
      exact ⟨hSub _, hSub _⟩
  · -- Part 3b: Low-pair even/odd deinterleave + 4-byte pdep4 equivalence
    intro mask4 bits8 hM hB
    dsimp only []
    have hEv := deinterleaveEven4Bits_exact bits8 hB
    have hOd := deinterleaveOdd4Bits_exact bits8 hB
    have hEvLane2 : ∀ i : Fin 4, pdep4ByteLane (BitVec.ofNat 32 mask4).toNat (deinterleaveEven4Bits (BitVec.ofNat 32 bits8)).toNat i < 2 := by
      intro i; unfold pdep4ByteLane bitAtNat; split
      · exact Nat.mod_lt _ (by decide)
      · decide
    have hOdLane2 : ∀ i : Fin 4, pdep4ByteLane (BitVec.ofNat 32 mask4).toNat (deinterleaveOdd4Bits (BitVec.ofNat 32 bits8)).toNat i < 2 := by
      intro i; unfold pdep4ByteLane bitAtNat; split
      · exact Nat.mod_lt _ (by decide)
      · decide
    have hMToNat : (BitVec.ofNat 32 mask4).toNat = mask4 := by
      rw [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (Nat.lt_trans hM (by decide))
    have hPdepOr :
        (pdep4ToFourBytes (BitVec.ofNat 32 mask4) (deinterleaveEven4Bits (BitVec.ofNat 32 bits8)) |||
          (pdep4ToFourBytes (BitVec.ofNat 32 mask4) (deinterleaveOdd4Bits (BitVec.ofNat 32 bits8)) <<< 1)) =
        packFourBytes (fun i =>
          pdep4ByteLane mask4 (deinterleaveEven4Bits (BitVec.ofNat 32 bits8)).toNat i +
          2 * pdep4ByteLane mask4 (deinterleaveOdd4Bits (BitVec.ofNat 32 bits8)).toNat i) := by
      unfold pdep4ToFourBytes
      rw [hMToNat]
      have hEvLt : ∀ i, pdep4ByteLane mask4 (deinterleaveEven4Bits (BitVec.ofNat 32 bits8)).toNat i < 2 := by
        intro i; have := hEvLane2 i; rwa [hMToNat] at this
      have hOdLt : ∀ i, pdep4ByteLane mask4 (deinterleaveOdd4Bits (BitVec.ofNat 32 bits8)).toNat i < 2 := by
        intro i; have := hOdLane2 i; rwa [hMToNat] at this
      apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_or, BitVec.toNat_shiftLeft,
          packFourBytes_toNat _ (fun i => Nat.lt_trans (hEvLt i) (by decide)),
          packFourBytes_toNat _ (fun i => Nat.lt_trans (hOdLt i) (by decide)),
          packFourBytes_toNat _ (fun i => by have := hEvLt i; have := hOdLt i; omega),
          Nat.shiftLeft_eq]
      have e0 := hEvLt 0; have e1 := hEvLt 1; have e2 := hEvLt 2; have e3 := hEvLt 3
      have o0 := hOdLt 0; have o1 := hOdLt 1; have o2 := hOdLt 2; have o3 := hOdLt 3
      rw [Nat.mod_eq_of_lt (by omega)]
      have hDisj :
          (pdep4ByteLane mask4 (deinterleaveEven4Bits (BitVec.ofNat 32 bits8)).toNat 0 +
            pdep4ByteLane mask4 (deinterleaveEven4Bits (BitVec.ofNat 32 bits8)).toNat 1 * 256 +
            pdep4ByteLane mask4 (deinterleaveEven4Bits (BitVec.ofNat 32 bits8)).toNat 2 * 65536 +
            pdep4ByteLane mask4 (deinterleaveEven4Bits (BitVec.ofNat 32 bits8)).toNat 3 * 16777216) &&&
          ((pdep4ByteLane mask4 (deinterleaveOdd4Bits (BitVec.ofNat 32 bits8)).toNat 0 +
            pdep4ByteLane mask4 (deinterleaveOdd4Bits (BitVec.ofNat 32 bits8)).toNat 1 * 256 +
            pdep4ByteLane mask4 (deinterleaveOdd4Bits (BitVec.ofNat 32 bits8)).toNat 2 * 65536 +
            pdep4ByteLane mask4 (deinterleaveOdd4Bits (BitVec.ofNat 32 bits8)).toNat 3 * 16777216) * 2 ^ 1) = 0 := by
        revert e0 e1 e2 e3 o0 o1 o2 o3
        generalize pdep4ByteLane mask4 (deinterleaveEven4Bits (BitVec.ofNat 32 bits8)).toNat 0 = a0
        generalize pdep4ByteLane mask4 (deinterleaveEven4Bits (BitVec.ofNat 32 bits8)).toNat 1 = a1
        generalize pdep4ByteLane mask4 (deinterleaveEven4Bits (BitVec.ofNat 32 bits8)).toNat 2 = a2
        generalize pdep4ByteLane mask4 (deinterleaveEven4Bits (BitVec.ofNat 32 bits8)).toNat 3 = a3
        generalize pdep4ByteLane mask4 (deinterleaveOdd4Bits (BitVec.ofNat 32 bits8)).toNat 0 = b0
        generalize pdep4ByteLane mask4 (deinterleaveOdd4Bits (BitVec.ofNat 32 bits8)).toNat 1 = b1
        generalize pdep4ByteLane mask4 (deinterleaveOdd4Bits (BitVec.ofNat 32 bits8)).toNat 2 = b2
        generalize pdep4ByteLane mask4 (deinterleaveOdd4Bits (BitVec.ofNat 32 bits8)).toNat 3 = b3
        intro ha0 ha1 ha2 ha3 hb0 hb1 hb2 hb3
        apply Nat.eq_of_testBit_eq; intro k
        simp only [Nat.testBit_and, Nat.zero_testBit]
        by_cases hk : k < 32
        · have hR : ((b0 + b1 * 256 + b2 * 65536 + b3 * 16777216) * 2 ^ 1).testBit k =
              if k = 1 ∨ k = 9 ∨ k = 17 ∨ k = 25 then ((b0 + b1 * 256 + b2 * 65536 + b3 * 16777216) * 2 ^ 1).testBit k else false := by
            split
            · rfl
            · rw [nat_testBit_eq_mod2]
              have : ((b0 + b1 * 256 + b2 * 65536 + b3 * 16777216) * 2 ^ 1 / 2 ^ k) % 2 = 0 := by
                match k, hk with
                | 0, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _
                | 8, _ | 10, _ | 11, _ | 12, _ | 13, _ | 14, _ | 15, _
                | 16, _ | 18, _ | 19, _ | 20, _ | 21, _ | 22, _ | 23, _
                | 24, _ | 26, _ | 27, _ | 28, _ | 29, _ | 30, _ | 31, _ =>
                  simp only [Nat.pow_zero, Nat.pow_succ]; omega
                | 1, _ | 9, _ | 17, _ | 25, _ => omega
                | _ + 32, h => omega
              simp [this]
          have hL : (a0 + a1 * 256 + a2 * 65536 + a3 * 16777216).testBit k =
              if k = 0 ∨ k = 8 ∨ k = 16 ∨ k = 24 then (a0 + a1 * 256 + a2 * 65536 + a3 * 16777216).testBit k else false := by
            split
            · rfl
            · rw [nat_testBit_eq_mod2]
              have : ((a0 + a1 * 256 + a2 * 65536 + a3 * 16777216) / 2 ^ k) % 2 = 0 := by
                match k, hk with
                | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _
                | 9, _ | 10, _ | 11, _ | 12, _ | 13, _ | 14, _ | 15, _
                | 17, _ | 18, _ | 19, _ | 20, _ | 21, _ | 22, _ | 23, _
                | 25, _ | 26, _ | 27, _ | 28, _ | 29, _ | 30, _ | 31, _ =>
                  simp only [Nat.pow_zero, Nat.pow_succ]; omega
                | 0, _ | 8, _ | 16, _ | 24, _ => omega
                | _ + 32, h => omega
              simp [this]
          rw [hL, hR]; split <;> split <;> first | omega | simp
        · have hL0 : (a0 + a1 * 256 + a2 * 65536 + a3 * 16777216).testBit k = false :=
            nat_testBit_false_of_lt _ k (Nat.lt_of_lt_of_le (by omega : a0 + a1 * 256 + a2 * 65536 + a3 * 16777216 < 2 ^ 32) (Nat.pow_le_pow_right (by decide) (by omega)))
          simp [hL0]
      rw [nat_or_eq_add_of_and_eq_zero _ _ hDisj]; omega
    rw [hPdepOr]
    have hPair : ∀ r : Fin 4,
        bitAtNat (deinterleaveEven4Bits (BitVec.ofNat 32 bits8)).toNat r.val +
        2 * bitAtNat (deinterleaveOdd4Bits (BitVec.ofNat 32 bits8)).toNat r.val =
        (bits8 / (2 ^ (2 * r.val))) % 4 := by
      intro r
      rw [hEv.2 r, hOd.2 r]
      unfold bitAtNat
      have hPow : 2 ^ (2 * r.val + 1) = 2 ^ (2 * r.val) * 2 := Nat.pow_succ 2 (2 * r.val)
      rw [hPow, ← Nat.div_div_eq_div_mul]
      omega
    have hLaneEq : ∀ i : Fin 4,
        pdep4ByteLane mask4 (deinterleaveEven4Bits (BitVec.ofNat 32 bits8)).toNat i +
        2 * pdep4ByteLane mask4 (deinterleaveOdd4Bits (BitVec.ofNat 32 bits8)).toNat i =
        if bitAtNat mask4 i.val = 1 then
          let rank :=
            (if 0 < i.val then bitAtNat mask4 0 else 0) +
            (if 1 < i.val then bitAtNat mask4 1 else 0) +
            (if 2 < i.val then bitAtNat mask4 2 else 0)
          (bits8 / (2 ^ (2 * rank))) % 4
        else 0 := by
      intro i
      unfold pdep4ByteLane
      split
      · have hRankLt :
            (if 0 < i.val then bitAtNat mask4 0 else 0) +
            (if 1 < i.val then bitAtNat mask4 1 else 0) +
            (if 2 < i.val then bitAtNat mask4 2 else 0) < 4 := by
          have m0 : bitAtNat mask4 0 < 2 := Nat.mod_lt _ (by decide)
          have m1 : bitAtNat mask4 1 < 2 := Nat.mod_lt _ (by decide)
          have m2 : bitAtNat mask4 2 < 2 := Nat.mod_lt _ (by decide)
          split <;> split <;> split <;> omega
        exact hPair ⟨_, hRankLt⟩
      · rfl
    unfold packFourBytes sequentialLowPairFourBytes
    dsimp only []
    rw [hLaneEq 0, hLaneEq 1, hLaneEq 2, hLaneEq 3]
    simp only [show ((0 : Fin 4) : Nat) = 0 from rfl, show ((1 : Fin 4) : Nat) = 1 from rfl,
      show ((2 : Fin 4) : Nat) = 2 from rfl, show ((3 : Fin 4) : Nat) = 3 from rfl]
    have m0 : bitAtNat mask4 0 < 2 := Nat.mod_lt _ (by decide)
    have m1 : bitAtNat mask4 1 < 2 := Nat.mod_lt _ (by decide)
    have m2 : bitAtNat mask4 2 < 2 := Nat.mod_lt _ (by decide)
    have m3 : bitAtNat mask4 3 < 2 := Nat.mod_lt _ (by decide)
    -- Match on the 4 bits of mask4 (16 cases, symbolic in bits8)
    generalize bitAtNat mask4 0 = u0 at m0 ⊢
    generalize bitAtNat mask4 1 = u1 at m1 ⊢
    generalize bitAtNat mask4 2 = u2 at m2 ⊢
    generalize bitAtNat mask4 3 = u3 at m3 ⊢
    match u0, m0, u1, m1, u2, m2, u3, m3 with
    | 0, _, 0, _, 0, _, 0, _ | 0, _, 0, _, 0, _, 1, _ | 0, _, 0, _, 1, _, 0, _ | 0, _, 0, _, 1, _, 1, _
    | 0, _, 1, _, 0, _, 0, _ | 0, _, 1, _, 0, _, 1, _ | 0, _, 1, _, 1, _, 0, _ | 0, _, 1, _, 1, _, 1, _
    | 1, _, 0, _, 0, _, 0, _ | 1, _, 0, _, 0, _, 1, _ | 1, _, 0, _, 1, _, 0, _ | 1, _, 0, _, 1, _, 1, _
    | 1, _, 1, _, 0, _, 0, _ | 1, _, 1, _, 0, _, 1, _ | 1, _, 1, _, 1, _, 0, _ | 1, _, 1, _, 1, _, 1, _ =>
      simp

/-! ## Theorem 12b: `0`-`bitCount` Branchless `0xE994A550` LUT SWAR Deposit Equivalence (`Core Rule 13` S4b Gate) -/

def popcount4Nat (x : Nat) : Nat := bitAtNat x 0 + bitAtNat x 1 + bitAtNat x 2 + bitAtNat x 3
def zeroBitCountShift1 (mask4 : BitVec 32) : BitVec 32 := mask4 &&& 1#32
def zeroBitCountShift2 (mask4 : BitVec 32) : BitVec 32 := (0xE994A550#32 >>> ((mask4 &&& 7#32) <<< 2)) &&& 3#32
def zeroBitCountShift3 (mask4 : BitVec 32) : BitVec 32 := ((0xE994A550#32 >>> ((mask4 &&& 7#32) <<< 2)) >>> 2) &&& 3#32
def zeroBitCountPopcount4 (mask4 : BitVec 32) : BitVec 32 := zeroBitCountShift3 mask4 + ((mask4 >>> 3) &&& 1#32)
def zeroBitCountLaneMask1Bit (mask4 : BitVec 32) : BitVec 32 := ((mask4 &&& 0xF#32) * 0x00204081#32) &&& 0x01010101#32
def zeroBitCountLaneMask2Bit (mask4 : BitVec 32) : BitVec 32 := zeroBitCountLaneMask1Bit mask4 * 3#32

def zeroBitCountDeposit1BitSwar4 (mask4 streamBits : BitVec 32) : BitVec 32 :=
  let s := streamBits &&& 0xF#32
  (s ||| ((s >>> zeroBitCountShift1 mask4) <<< 8) |||
   ((s >>> zeroBitCountShift2 mask4) <<< 16) ||| ((s >>> zeroBitCountShift3 mask4) <<< 24)) &&&
    zeroBitCountLaneMask1Bit mask4

def zeroBitCountDeposit1BitPerLane (mask4 streamBits : BitVec 32) : BitVec 32 :=
  ((streamBits &&& 1#32) &&& (mask4 &&& 1#32)) |||
  ((((streamBits >>> zeroBitCountShift1 mask4) &&& 1#32) &&& ((mask4 >>> 1) &&& 1#32)) <<< 8) |||
  ((((streamBits >>> zeroBitCountShift2 mask4) &&& 1#32) &&& ((mask4 >>> 2) &&& 1#32)) <<< 16) |||
  ((((streamBits >>> zeroBitCountShift3 mask4) &&& 1#32) &&& ((mask4 >>> 3) &&& 1#32)) <<< 24)

def zeroBitCountDeposit2BitSwar8 (mask4 streamBits : BitVec 32) : BitVec 32 :=
  let s := streamBits &&& 0xFF#32
  (s ||| ((s >>> (zeroBitCountShift1 mask4 <<< 1)) <<< 8) |||
   ((s >>> (zeroBitCountShift2 mask4 <<< 1)) <<< 16) ||| ((s >>> (zeroBitCountShift3 mask4 <<< 1)) <<< 24)) &&&
    zeroBitCountLaneMask2Bit mask4

def zeroBitCountDeposit2BitPerLane (mask4 streamBits : BitVec 32) : BitVec 32 :=
  ((streamBits &&& 3#32) * (mask4 &&& 1#32)) |||
  ((((streamBits >>> (zeroBitCountShift1 mask4 <<< 1)) &&& 3#32) * ((mask4 >>> 1) &&& 1#32)) <<< 8) |||
  ((((streamBits >>> (zeroBitCountShift2 mask4 <<< 1)) &&& 3#32) * ((mask4 >>> 2) &&& 1#32)) <<< 16) |||
  ((((streamBits >>> (zeroBitCountShift3 mask4 <<< 1)) &&& 3#32) * ((mask4 >>> 3) &&& 1#32)) <<< 24)

/-- **Theorem 12b (`zero_bitcount_lut_0xE994A550_swar_deposit_eq_pdep4_exact`):**
    `Core Rule 13` verification of `0`-`bitCount` `0xE994A550#32` LUT prefix-popcount shifts `(sh1, sh2, sh3)`
    and `1`-bit / `2`-bit `4`-lane SWAR deposits vs. `pdep4ToFourBytes` & `sequentialLowPairFourBytes` (`0` `native_decide`). -/
theorem zero_bitcount_lut_0xE994A550_swar_deposit_eq_pdep4_exact :
    (∀ mask4 : Fin 16,
      let m := BitVec.ofNat 32 mask4.val; let nibShiftMul := (mask4.val &&& 7) * 4
      ((m &&& 7#32) <<< 2).toNat = nibShiftMul ∧
      (zeroBitCountShift1 m).toNat = popcount4Nat (mask4.val &&& 1) ∧ (zeroBitCountShift1 m).toNat ≤ 1 ∧
      ((0xE994A550#32 >>> nibShiftMul) &&& 3#32) = zeroBitCountShift2 m ∧
      (zeroBitCountShift2 m).toNat = popcount4Nat (mask4.val &&& 3) ∧ (zeroBitCountShift2 m).toNat ≤ 2 ∧
      (((0xE994A550#32 >>> nibShiftMul) >>> 2) &&& 3#32) = zeroBitCountShift3 m ∧
      (zeroBitCountShift3 m).toNat = popcount4Nat (mask4.val &&& 7) ∧ (zeroBitCountShift3 m).toNat ≤ 3 ∧
      (zeroBitCountPopcount4 m).toNat = popcount4Nat mask4.val ∧ (zeroBitCountPopcount4 m).toNat ≤ 4) ∧
    ((∀ (mask4 src4 : Fin 16), let m := BitVec.ofNat 32 mask4.val; let s := BitVec.ofNat 32 src4.val
        zeroBitCountDeposit1BitSwar4 m s = pdep4ToFourBytes m s ∧ zeroBitCountDeposit1BitPerLane m s = pdep4ToFourBytes m s) ∧
     (∀ (mask4 : Fin 16) (streamWord : BitVec 32), let m := BitVec.ofNat 32 mask4.val
        zeroBitCountDeposit1BitSwar4 m streamWord = pdep4ToFourBytes m (streamWord &&& 0xF#32))) ∧
    ((∀ (mask4 : Fin 16) (bits8 : Fin 256), let m := BitVec.ofNat 32 mask4.val; let b := BitVec.ofNat 32 bits8.val
        zeroBitCountDeposit2BitSwar8 m b = sequentialLowPairFourBytes mask4.val bits8.val ∧
        zeroBitCountDeposit2BitPerLane m b = sequentialLowPairFourBytes mask4.val bits8.val ∧
        zeroBitCountDeposit2BitSwar8 m b =
          (pdep4ToFourBytes m (deinterleaveEven4Bits b) ||| (pdep4ToFourBytes m (deinterleaveOdd4Bits b) <<< 1))) ∧
     (∀ (mask4 : Fin 16) (streamWord : BitVec 32), let m := BitVec.ofNat 32 mask4.val
        zeroBitCountDeposit2BitSwar8 m streamWord = sequentialLowPairFourBytes mask4.val (streamWord &&& 0xFF#32).toNat)) := by
  have hDep1Fin : ∀ (mask4 src4 : Fin 16),
      let m := BitVec.ofNat 32 mask4.val; let s := BitVec.ofNat 32 src4.val
      zeroBitCountDeposit1BitSwar4 m s = pdep4ToFourBytes m s ∧
      zeroBitCountDeposit1BitPerLane m s = pdep4ToFourBytes m s := by decide
  have hDep2Nibs : ∀ (mask4 loNib hiNib : Fin 16),
      let m := BitVec.ofNat 32 mask4.val; let b8 := loNib.val + 16 * hiNib.val; let b := BitVec.ofNat 32 b8
      zeroBitCountDeposit2BitSwar8 m b = sequentialLowPairFourBytes mask4.val b8 ∧
      zeroBitCountDeposit2BitPerLane m b = sequentialLowPairFourBytes mask4.val b8 ∧
      zeroBitCountDeposit2BitSwar8 m b =
        (pdep4ToFourBytes m (deinterleaveEven4Bits b) ||| (pdep4ToFourBytes m (deinterleaveOdd4Bits b) <<< 1)) := by
    decide
  have hDep2Fin : ∀ (mask4 : Fin 16) (bits8 : Fin 256),
      let m := BitVec.ofNat 32 mask4.val; let b := BitVec.ofNat 32 bits8.val
      zeroBitCountDeposit2BitSwar8 m b = sequentialLowPairFourBytes mask4.val bits8.val ∧
      zeroBitCountDeposit2BitPerLane m b = sequentialLowPairFourBytes mask4.val bits8.val ∧
      zeroBitCountDeposit2BitSwar8 m b =
        (pdep4ToFourBytes m (deinterleaveEven4Bits b) ||| (pdep4ToFourBytes m (deinterleaveOdd4Bits b) <<< 1)) := by
    intro mask4 bits8; dsimp only []
    have hN := hDep2Nibs mask4 ⟨bits8.val % 16, by omega⟩ ⟨bits8.val / 16, by omega⟩
    dsimp only [] at hN
    rwa [show bits8.val % 16 + 16 * (bits8.val / 16) = bits8.val by omega] at hN
  refine ⟨by decide, ⟨hDep1Fin, ?_⟩, ⟨hDep2Fin, ?_⟩⟩
  · intro mask4 streamWord; dsimp only []
    have hLt16 : (streamWord &&& 0xF#32).toNat < 16 := Nat.lt_of_le_of_lt Nat.and_le_right (by decide)
    have hF := (hDep1Fin mask4 ⟨(streamWord &&& 0xF#32).toNat, hLt16⟩).1; dsimp only [] at hF
    rw [BitVec.ofNat_toNat, BitVec.setWidth_eq] at hF
    have hMask : zeroBitCountDeposit1BitSwar4 (BitVec.ofNat 32 mask4.val) streamWord =
        zeroBitCountDeposit1BitSwar4 (BitVec.ofNat 32 mask4.val) (streamWord &&& 0xF#32) := by
      unfold zeroBitCountDeposit1BitSwar4; simp [BitVec.and_assoc]
    rw [hMask]; exact hF
  · intro mask4 streamWord; dsimp only []
    have hLt256 : (streamWord &&& 0xFF#32).toNat < 256 := Nat.lt_of_le_of_lt Nat.and_le_right (by decide)
    have hF := (hDep2Fin mask4 ⟨(streamWord &&& 0xFF#32).toNat, hLt256⟩).1; dsimp only [] at hF
    rw [BitVec.ofNat_toNat, BitVec.setWidth_eq] at hF
    have hMask : zeroBitCountDeposit2BitSwar8 (BitVec.ofNat 32 mask4.val) streamWord =
        zeroBitCountDeposit2BitSwar8 (BitVec.ofNat 32 mask4.val) (streamWord &&& 0xFF#32) := by
      unfold zeroBitCountDeposit2BitSwar8; simp [BitVec.and_assoc]
    rw [hMask]; exact hF

/-- Extract the 4-bit enable mask stored at bit `bitOff` of nibbles `0..3` of `packedMasks`
    (matches `bitfieldExtract(packed_masks, bitOff + 4*lane, 1)` in `subtractive_seven_octave_tile_decode.glsl`). -/
def extractNibbleStridedMask4 (packedMasks : BitVec 32) (bitOff : Nat) : BitVec 32 :=
  ((packedMasks >>> bitOff) &&& 1#32) |||
  (((packedMasks >>> (bitOff + 4)) &&& 1#32) <<< 1) |||
  (((packedMasks >>> (bitOff + 8)) &&& 1#32) <<< 2) |||
  (((packedMasks >>> (bitOff + 12)) &&& 1#32) <<< 3)

/-- Exact model of GLSL `deposit_four_1bit_nibble_strided`: returns `(deposited_word, advanced_stream)`. -/
def depositFour1BitNibbleStrided (packedMasks : BitVec 32) (bitOff dstBitPos : Nat)
    (streamBits : BitVec 32) : BitVec 32 × BitVec 32 :=
  let l0 := (packedMasks >>> bitOff) &&& 1#32
  let d0 := (streamBits &&& l0) <<< dstBitPos
  let s1 := streamBits >>> l0.toNat
  let l1 := (packedMasks >>> (bitOff + 4)) &&& 1#32
  let d1 := d0 ||| ((s1 &&& l1) <<< (dstBitPos + 8))
  let s2 := s1 >>> l1.toNat
  let l2 := (packedMasks >>> (bitOff + 8)) &&& 1#32
  let d2 := d1 ||| ((s2 &&& l2) <<< (dstBitPos + 16))
  let s3 := s2 >>> l2.toNat
  let l3 := (packedMasks >>> (bitOff + 12)) &&& 1#32
  let d3 := d2 ||| ((s3 &&& l3) <<< (dstBitPos + 24))
  let s4 := s3 >>> l3.toNat
  (d3, s4)

/-- Exact model of GLSL `deposit_four_2bit_nibble_strided`: returns `(deposited_word, advanced_stream)`. -/
def depositFour2BitNibbleStrided (packedMasks : BitVec 32) (bitOff : Nat)
    (streamBits : BitVec 32) : BitVec 32 × BitVec 32 :=
  let l0 := (packedMasks >>> bitOff) &&& 1#32
  let d0 := streamBits &&& (l0 * 3#32)
  let s1 := streamBits >>> (l0.toNat * 2)
  let l1 := (packedMasks >>> (bitOff + 4)) &&& 1#32
  let d1 := d0 ||| ((s1 &&& (l1 * 3#32)) <<< 8)
  let s2 := s1 >>> (l1.toNat * 2)
  let l2 := (packedMasks >>> (bitOff + 8)) &&& 1#32
  let d2 := d1 ||| ((s2 &&& (l2 * 3#32)) <<< 16)
  let s3 := s2 >>> (l2.toNat * 2)
  let l3 := (packedMasks >>> (bitOff + 12)) &&& 1#32
  let d3 := d2 ||| ((s3 &&& (l3 * 3#32)) <<< 24)
  let s4 := s3 >>> (l3.toNat * 2)
  (d3, s4)

private def deposit1BitFromLaneBits (b0 b1 b2 b3 : BitVec 32) (dstBitPos : Nat)
    (streamBits : BitVec 32) : BitVec 32 × BitVec 32 :=
  let d0 := (streamBits &&& b0) <<< dstBitPos
  let s1 := streamBits >>> b0.toNat
  let d1 := d0 ||| ((s1 &&& b1) <<< (dstBitPos + 8))
  let s2 := s1 >>> b1.toNat
  let d2 := d1 ||| ((s2 &&& b2) <<< (dstBitPos + 16))
  let s3 := s2 >>> b2.toNat
  let d3 := d2 ||| ((s3 &&& b3) <<< (dstBitPos + 24))
  let s4 := s3 >>> b3.toNat
  (d3, s4)

private def deposit2BitFromLaneBits (b0 b1 b2 b3 : BitVec 32)
    (streamBits : BitVec 32) : BitVec 32 × BitVec 32 :=
  let d0 := streamBits &&& (b0 * 3#32)
  let s1 := streamBits >>> (b0.toNat * 2)
  let d1 := d0 ||| ((s1 &&& (b1 * 3#32)) <<< 8)
  let s2 := s1 >>> (b1.toNat * 2)
  let d2 := d1 ||| ((s2 &&& (b2 * 3#32)) <<< 16)
  let s3 := s2 >>> (b2.toNat * 2)
  let d3 := d2 ||| ((s3 &&& (b3 * 3#32)) <<< 24)
  let s4 := s3 >>> (b3.toNat * 2)
  (d3, s4)

private theorem bv32_shr_and_1_eq_mask4 (s : BitVec 32) (k : Nat) (hk : k < 4) :
    ((s &&& 0xF#32) >>> k) &&& 1#32 = (s >>> k) &&& 1#32 := by
  apply BitVec.eq_of_getLsbD_eq; intro i _
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight]
  by_cases hi : i = 0
  · rw [hi]; simp only [Nat.add_zero]
    have hBit : (0xF#32).getLsbD k = true := by
      have : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 := by omega
      rcases this with rfl | rfl | rfl | rfl <;> decide
    simp [hBit]
  · simp [hi]

private theorem bv32_shr_and_3_eq_mask8 (s : BitVec 32) (k : Nat) (hk : k ≤ 6) :
    ((s &&& 0xFF#32) >>> k) &&& 3#32 = (s >>> k) &&& 3#32 := by
  apply BitVec.eq_of_getLsbD_eq; intro i _
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight]
  by_cases hi : i < 2
  · have hBit : (0xFF#32).getLsbD (k + i) = true := by
      have : k + i = 0 ∨ k + i = 1 ∨ k + i = 2 ∨ k + i = 3 ∨
             k + i = 4 ∨ k + i = 5 ∨ k + i = 6 ∨ k + i = 7 := by omega
      rcases this with h | h | h | h | h | h | h | h <;> rw [h] <;> decide
    simp [hBit]
  · have hF : (3#32).getLsbD i = false := by
      rw [BitVec.getLsbD_ofNat]; simp only [Nat.testBit, Nat.shiftRight_eq_div_pow]
      have hPow : 3 < 2 ^ i := by
        have h4 : 4 ≤ 2 ^ i := by
          have := Nat.pow_le_pow_right (by decide : 1 ≤ 2) (show 2 ≤ i by omega)
          simpa using this
        omega
      rw [Nat.div_eq_of_lt hPow]; simp
    simp [hF]

private theorem bv32_shiftRight_shiftRight (x : BitVec 32) (a b : Nat) :
    (x >>> a) >>> b = x >>> (a + b) := by
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, Nat.div_div_eq_div_mul, Nat.pow_add]

private theorem bv32_and_one_cases (x : BitVec 32) :
    x &&& 1#32 = 0#32 ∨ x &&& 1#32 = 1#32 := by
  have hLt : (x &&& 1#32).toNat < 2 := Nat.lt_of_le_of_lt Nat.and_le_right (by decide)
  have hC : (x &&& 1#32).toNat = 0 ∨ (x &&& 1#32).toNat = 1 := by omega
  rcases hC with h0 | h1
  · left; exact BitVec.eq_of_toNat_eq h0
  · right; exact BitVec.eq_of_toNat_eq h1

/-- **Theorem 12c (`deposit_four_nibble_strided_eq_pdep4_exact`):**
    `Core Rule 13` formal verification of `deposit_four_1bit_nibble_strided` (for `dstBitPos ∈ {2, 3, 4}`)
    and `deposit_four_2bit_nibble_strided` across ALL `packedMasks : BitVec 32`, `bitOff : Nat`, and
    `streamWord : BitVec 32` (`0` LUTs, `0` `sorry`, `0` `native_decide`). -/
theorem deposit_four_nibble_strided_eq_pdep4_exact :
    (∀ (packedMasks streamWord : BitVec 32) (bitOff : Nat) (dstBitPos : Nat),
      (dstBitPos = 2 ∨ dstBitPos = 3 ∨ dstBitPos = 4) →
      let m := extractNibbleStridedMask4 packedMasks bitOff
      let res := depositFour1BitNibbleStrided packedMasks bitOff dstBitPos streamWord
      res.1 = (pdep4ToFourBytes m (streamWord &&& 0xF#32) <<< dstBitPos) ∧
      res.2 = (streamWord >>> popcount4Nat m.toNat)) ∧
    (∀ (packedMasks streamWord : BitVec 32) (bitOff : Nat),
      let m := extractNibbleStridedMask4 packedMasks bitOff
      let res := depositFour2BitNibbleStrided packedMasks bitOff streamWord
      res.1 = sequentialLowPairFourBytes m.toNat (streamWord &&& 0xFF#32).toNat ∧
      res.2 = (streamWord >>> (2 * popcount4Nat m.toNat))) := by
  have h1Fin : ∀ (b0 b1 b2 b3 : Fin 2) (src4 : Fin 16) (dstIdx : Fin 3),
      let v0 := BitVec.ofNat 32 b0.val; let v1 := BitVec.ofNat 32 b1.val
      let v2 := BitVec.ofNat 32 b2.val; let v3 := BitVec.ofNat 32 b3.val
      let m := v0 ||| (v1 <<< 1) ||| (v2 <<< 2) ||| (v3 <<< 3)
      let dstBitPos := dstIdx.val + 2
      (deposit1BitFromLaneBits v0 v1 v2 v3 dstBitPos (BitVec.ofNat 32 src4.val)).1 =
        (pdep4ToFourBytes m (BitVec.ofNat 32 src4.val) <<< dstBitPos) ∧
      v0.toNat + v1.toNat + v2.toNat + v3.toNat = popcount4Nat m.toNat := by
    decide
  have h2Nibs : ∀ (b0 b1 b2 b3 : Fin 2) (loNib hiNib : Fin 16),
      let v0 := BitVec.ofNat 32 b0.val; let v1 := BitVec.ofNat 32 b1.val
      let v2 := BitVec.ofNat 32 b2.val; let v3 := BitVec.ofNat 32 b3.val
      let m := v0 ||| (v1 <<< 1) ||| (v2 <<< 2) ||| (v3 <<< 3)
      let b8 := loNib.val + 16 * hiNib.val
      (deposit2BitFromLaneBits v0 v1 v2 v3 (BitVec.ofNat 32 b8)).1 =
        sequentialLowPairFourBytes m.toNat b8 ∧
      v0.toNat * 2 + v1.toNat * 2 + v2.toNat * 2 + v3.toNat * 2 = 2 * popcount4Nat m.toNat := by
    decide
  have h1Mask : ∀ (v0 v1 v2 v3 : BitVec 32) (dstBitPos : Nat) (s : BitVec 32),
      (v0 = 0#32 ∨ v0 = 1#32) → (v1 = 0#32 ∨ v1 = 1#32) →
      (v2 = 0#32 ∨ v2 = 1#32) → (v3 = 0#32 ∨ v3 = 1#32) →
      (deposit1BitFromLaneBits v0 v1 v2 v3 dstBitPos s).1 =
        (deposit1BitFromLaneBits v0 v1 v2 v3 dstBitPos (s &&& 0xF#32)).1 := by
    intro v0 v1 v2 v3 dstBitPos s h0 h1 h2 h3
    rcases h0 with rfl | rfl <;> rcases h1 with rfl | rfl <;>
    rcases h2 with rfl | rfl <;> rcases h3 with rfl | rfl <;>
    · unfold deposit1BitFromLaneBits
      simp only [show (0#32).toNat = 0 from rfl, show (1#32).toNat = 1 from rfl,
                 BitVec.and_zero, bv32_shiftRight_shiftRight, BitVec.ushiftRight_zero]
      try simp only [show (s &&& 0xF#32) &&& 1#32 = s &&& 1#32 from by
                       simpa using bv32_shr_and_1_eq_mask4 s 0 (by decide),
                     bv32_shr_and_1_eq_mask4 s 1 (by decide),
                     bv32_shr_and_1_eq_mask4 s 2 (by decide),
                     bv32_shr_and_1_eq_mask4 s 3 (by decide)]
  have h2Mask : ∀ (v0 v1 v2 v3 s : BitVec 32),
      (v0 = 0#32 ∨ v0 = 1#32) → (v1 = 0#32 ∨ v1 = 1#32) →
      (v2 = 0#32 ∨ v2 = 1#32) → (v3 = 0#32 ∨ v3 = 1#32) →
      (deposit2BitFromLaneBits v0 v1 v2 v3 s).1 =
        (deposit2BitFromLaneBits v0 v1 v2 v3 (s &&& 0xFF#32)).1 := by
    intro v0 v1 v2 v3 s h0 h1 h2 h3
    rcases h0 with rfl | rfl <;> rcases h1 with rfl | rfl <;>
    rcases h2 with rfl | rfl <;> rcases h3 with rfl | rfl <;>
    · unfold deposit2BitFromLaneBits
      simp only [show (0#32).toNat = 0 from rfl, show (1#32).toNat = 1 from rfl,
                 Nat.zero_mul, Nat.one_mul, BitVec.zero_mul, BitVec.one_mul,
                 BitVec.and_zero, bv32_shiftRight_shiftRight, BitVec.ushiftRight_zero]
      try simp only [show (s &&& 0xFF#32) &&& 3#32 = s &&& 3#32 from by
                       simpa using bv32_shr_and_3_eq_mask8 s 0 (by decide),
                     bv32_shr_and_3_eq_mask8 s 2 (by decide),
                     bv32_shr_and_3_eq_mask8 s 4 (by decide),
                     bv32_shr_and_3_eq_mask8 s 6 (by decide)]
  constructor
  · intro packedMasks streamWord bitOff dstBitPos hDst
    dsimp only [extractNibbleStridedMask4, depositFour1BitNibbleStrided]
    have h0 := bv32_and_one_cases (packedMasks >>> bitOff)
    have h1 := bv32_and_one_cases (packedMasks >>> (bitOff + 4))
    have h2 := bv32_and_one_cases (packedMasks >>> (bitOff + 8))
    have h3 := bv32_and_one_cases (packedMasks >>> (bitOff + 12))
    generalize (packedMasks >>> bitOff) &&& 1#32 = v0 at h0 ⊢
    generalize (packedMasks >>> (bitOff + 4)) &&& 1#32 = v1 at h1 ⊢
    generalize (packedMasks >>> (bitOff + 8)) &&& 1#32 = v2 at h2 ⊢
    generalize (packedMasks >>> (bitOff + 12)) &&& 1#32 = v3 at h3 ⊢
    have hS4 : ((((streamWord >>> v0.toNat) >>> v1.toNat) >>> v2.toNat) >>> v3.toNat) =
        streamWord >>> (v0.toNat + v1.toNat + v2.toNat + v3.toNat) := by
      rw [bv32_shiftRight_shiftRight, bv32_shiftRight_shiftRight, bv32_shiftRight_shiftRight]
      congr 1; omega
    have hLt16 : (streamWord &&& 0xF#32).toNat < 16 := Nat.lt_of_le_of_lt Nat.and_le_right (by decide)
    have hDIdx : dstBitPos - 2 < 3 ∧ (dstBitPos - 2) + 2 = dstBitPos := by omega
    have hEq1 := h1Mask v0 v1 v2 v3 dstBitPos streamWord h0 h1 h2 h3
    change (deposit1BitFromLaneBits v0 v1 v2 v3 dstBitPos streamWord).1 = _ ∧ _
    rw [hEq1]
    have hEqS : BitVec.ofNat 32 (streamWord &&& 0xF#32).toNat = streamWord &&& 0xF#32 := by
      rw [BitVec.ofNat_toNat, BitVec.setWidth_eq]
    have hB0 : v0.toNat < 2 := by rcases h0 with rfl | rfl <;> decide
    have hB1 : v1.toNat < 2 := by rcases h1 with rfl | rfl <;> decide
    have hB2 : v2.toNat < 2 := by rcases h2 with rfl | rfl <;> decide
    have hB3 : v3.toNat < 2 := by rcases h3 with rfl | rfl <;> decide
    have hF := h1Fin ⟨v0.toNat, hB0⟩ ⟨v1.toNat, hB1⟩ ⟨v2.toNat, hB2⟩ ⟨v3.toNat, hB3⟩
                     ⟨(streamWord &&& 0xF#32).toNat, hLt16⟩ ⟨dstBitPos - 2, hDIdx.1⟩
    dsimp only [] at hF
    rw [BitVec.ofNat_toNat, BitVec.setWidth_eq, BitVec.ofNat_toNat, BitVec.setWidth_eq,
        BitVec.ofNat_toNat, BitVec.setWidth_eq, BitVec.ofNat_toNat, BitVec.setWidth_eq,
        hEqS, hDIdx.2] at hF
    exact ⟨hF.1, by rw [hS4, hF.2]⟩
  · intro packedMasks streamWord bitOff
    dsimp only [extractNibbleStridedMask4, depositFour2BitNibbleStrided]
    have h0 := bv32_and_one_cases (packedMasks >>> bitOff)
    have h1 := bv32_and_one_cases (packedMasks >>> (bitOff + 4))
    have h2 := bv32_and_one_cases (packedMasks >>> (bitOff + 8))
    have h3 := bv32_and_one_cases (packedMasks >>> (bitOff + 12))
    generalize (packedMasks >>> bitOff) &&& 1#32 = v0 at h0 ⊢
    generalize (packedMasks >>> (bitOff + 4)) &&& 1#32 = v1 at h1 ⊢
    generalize (packedMasks >>> (bitOff + 8)) &&& 1#32 = v2 at h2 ⊢
    generalize (packedMasks >>> (bitOff + 12)) &&& 1#32 = v3 at h3 ⊢
    have hS4 : ((((streamWord >>> (v0.toNat * 2)) >>> (v1.toNat * 2)) >>> (v2.toNat * 2)) >>> (v3.toNat * 2)) =
        streamWord >>> (v0.toNat * 2 + v1.toNat * 2 + v2.toNat * 2 + v3.toNat * 2) := by
      rw [bv32_shiftRight_shiftRight, bv32_shiftRight_shiftRight, bv32_shiftRight_shiftRight]
      congr 1; omega
    have hLt256 : (streamWord &&& 0xFF#32).toNat < 256 := Nat.lt_of_le_of_lt Nat.and_le_right (by decide)
    have hEq2 := h2Mask v0 v1 v2 v3 streamWord h0 h1 h2 h3
    change (deposit2BitFromLaneBits v0 v1 v2 v3 streamWord).1 = _ ∧ _
    rw [hEq2]
    have hEqS : BitVec.ofNat 32 (streamWord &&& 0xFF#32).toNat = streamWord &&& 0xFF#32 := by
      rw [BitVec.ofNat_toNat, BitVec.setWidth_eq]
    have hB0 : v0.toNat < 2 := by rcases h0 with rfl | rfl <;> decide
    have hB1 : v1.toNat < 2 := by rcases h1 with rfl | rfl <;> decide
    have hB2 : v2.toNat < 2 := by rcases h2 with rfl | rfl <;> decide
    have hB3 : v3.toNat < 2 := by rcases h3 with rfl | rfl <;> decide
    have hF := h2Nibs ⟨v0.toNat, hB0⟩ ⟨v1.toNat, hB1⟩ ⟨v2.toNat, hB2⟩ ⟨v3.toNat, hB3⟩
                      ⟨(streamWord &&& 0xFF#32).toNat % 16, by omega⟩
                      ⟨(streamWord &&& 0xFF#32).toNat / 16, by omega⟩
    dsimp only [] at hF
    rw [show (streamWord &&& 0xFF#32).toNat % 16 + 16 * ((streamWord &&& 0xFF#32).toNat / 16) =
          (streamWord &&& 0xFF#32).toNat by omega] at hF
    rw [BitVec.ofNat_toNat, BitVec.setWidth_eq, BitVec.ofNat_toNat, BitVec.setWidth_eq,
        BitVec.ofNat_toNat, BitVec.setWidth_eq, BitVec.ofNat_toNat, BitVec.setWidth_eq,
        hEqS] at hF
    exact ⟨hF.1, by rw [hS4, hF.2]⟩

end BitLock.NextGenSubtractiveSevenOctaveSpec

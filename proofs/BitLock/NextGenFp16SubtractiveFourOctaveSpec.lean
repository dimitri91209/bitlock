/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
BitLock/NextGenFp16SubtractiveFourOctaveSpec.lean

Pure `Init`-only Lean `4.35.0` formalization (`0` `sorry`, `0` `admit`, `0` `native_decide`)
of `FormatId::Fp16SubtractiveFourOctave = 11` (`Core Rule 13`), reusing the already-proved
Same-Sign Subtractive Radix-128 Karatsuba (`NextGenSubtractiveRadix128`) and `qnib4`/`esc5`
clamping (`NextGenSubtractiveSevenOctaveSpec`) primitives with zero duplicate definitions:

  1. `fp16_four_octave_plus_ctz_bijection_exact`:
     Exact bijection between valid `4`-octave (`delta ∈ 0..3`) + full `2`-adic `ctz`
     (`delta ∈ 4..13`, `(1024 + m10) % 2^(delta - 3) = 0`) `FP16` significands (`m10 < 1024`)
     and signed integers `z` with `1 ≤ |z| ≤ 16376 ≤ 16383`, proving `InSint8` on
     `(w1, w0, w1 - w0)`, `qr ∈ [0..32]`, `qnib4`/`esc5` round-trip, and exact `msb14` recovery.
  2. `fp16_subtractive_four_octave_gated_streams_anchor_deep_and_fold_exact`:
     - Part 1: Complete lossless reconstruction of the escape-free `2`-sparse-stream Buffer 2
       decoder (dense `residual_low_nibble` + dense `residual_pair43` + dense `residual_bit2`
       + sparse `bit1` gated by `eff_q < 16` + sparse `bit0` gated by `eff_q < 8`) across
       `mag = 0` (`±0.0` / deep-band slot) AND all valid `4`-octave + full `ctz` (`delta ∈ 0..13`)
       `FP16` states, plus proof that `eff_q < 16` implies `q_nibble ≤ 8 < 15` (zero escape dependency).
     - Part 2: Complete `FP16` virtual-normal bijection across all `63,486` finite non-zero `FP16`
       patterns (`e ∈ 0..30`, `m10 ∈ 0..1023`, including all `2,046` subnormals with `e_v ∈ [-9..0]`),
       `anchor_u8 = anchor_exp + 64 ∈ [55..94]` (`[0..254]` with `column_shift` headroom, `255 = empty`),
       and `11`-band (`deep_band_index ∈ 0..10`) coverage of all `40` finite `FP16` octaves.
     - Part 3: Disjoint `u32` `deep_bands` entry packing/unpacking bijection (`is_last_in_col`,
       `row_local`, `sign_bit`, `sub_delta ∈ {0..3, 7}`, `mantissa10 < 1024`).
     - Part 4: Exact `FP16` `4`-octave dual-window `A0|A1` (`<< 4`, i.e. `16 * p0 + p1`) fold
       identity and `SINT32` / `|total64| < 2^48` overflow safety across `G ≤ 4` (`K ≤ 256`).
-/

import BitLock.NextGenSubtractiveSevenOctaveSpec

namespace BitLock.NextGenFp16SubtractiveFourOctaveSpec

open BitLock.NextGenSubtractiveRadix128
open BitLock.NextGenSubtractiveSevenOctaveSpec

/-! ## Part 1: `4`-Octave (`delta 0..3`) + Full `2`-Adic `ctz` (`delta 4..13`) `FP16` Bijection -/

/-- Signed `14`-bit integer encoding for `FP16` `4`-octave (`delta 0..3`) + full `ctz` (`delta 4..13`). -/
def fp16FourOctCtzInt (sgn : Bool) (delta m10 : Nat) : Int :=
  let mag : Nat :=
    if delta ≤ 3 then (1024 + m10) * 2 ^ (3 - delta)
    else (1024 + m10) / 2 ^ (delta - 3)
  if sgn then -(mag : Int) else (mag : Int)

/-- Domain predicate for `FormatId::Fp16SubtractiveFourOctave` (`delta ∈ 0..13`, full `ctz` for `delta ≥ 4`). -/
def IsValidFp16FourOctCtz (delta m10 : Nat) : Prop :=
  m10 < 1024 ∧ delta ≤ 13 ∧ (4 ≤ delta → (1024 + m10) % 2 ^ (delta - 3) = 0)

/-- Exact inverse of `fp16FourOctCtzInt` using `msb14` (reused from `NextGenSubtractiveRadix128`). -/
def decodeFourOctCtzFp16 (z : Int) : Bool × Nat × Nat :=
  let sgn := decide (z < 0)
  let mag := z.natAbs
  let msb := msb14 mag
  let delta := 13 - msb
  let m10 := if 10 ≤ msb then (mag / 2 ^ (msb - 10)) - 1024 else (mag * 2 ^ (10 - msb)) - 1024
  (sgn, delta, m10)

private theorem msb14_eq_of_range (mag k : Nat) (hk : k ≤ 13) (hLo : 2 ^ k ≤ mag) (hHi : mag < 2 ^ (k + 1)) :
    msb14 mag = k := by
  have hCases : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨
                k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ k = 12 ∨ k = 13 := by omega
  rcases hCases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    · unfold msb14
      change _ ≤ mag at hLo
      change mag < _ at hHi
      repeat (first | rw [ite_eq_left (by omega)] | rw [ite_eq_right (by omega)])

private theorem fp16FourOctCtz_core_props (delta m10 : Nat) (h : IsValidFp16FourOctCtz delta m10) :
    let mag := if delta ≤ 3 then (1024 + m10) * 2 ^ (3 - delta) else (1024 + m10) / 2 ^ (delta - 3)
    1 ≤ mag ∧ mag ≤ 16376 ∧
    msb14 mag = 13 - delta ∧
    (if 10 ≤ msb14 mag then (mag / 2 ^ (msb14 mag - 10)) - 1024 else (mag * 2 ^ (10 - msb14 mag)) - 1024) = m10 := by
  rcases h with ⟨hm10, hDel, hDiv⟩
  by_cases hd3 : delta ≤ 3
  · simp only [hd3, ↓reduceIte]
    have hPowPos : 0 < 2 ^ (3 - delta) := Nat.pow_pos (by decide)
    have hPowLe : 2 ^ (3 - delta) ≤ 8 :=
      Nat.le_trans (Nat.pow_le_pow_right (by decide) (by omega : 3 - delta ≤ 3)) (by decide)
    have hLo : 2 ^ (13 - delta) ≤ (1024 + m10) * 2 ^ (3 - delta) := by
      have hSplit : 2 ^ (13 - delta) = 1024 * 2 ^ (3 - delta) := by
        rw [show (1024 : Nat) = 2 ^ 10 by decide, ← Nat.pow_add]; congr 1; omega
      rw [hSplit]; exact Nat.mul_le_mul_right _ (by omega)
    have hHi : (1024 + m10) * 2 ^ (3 - delta) < 2 ^ ((13 - delta) + 1) := by
      have hSplit : 2 ^ ((13 - delta) + 1) = 2048 * 2 ^ (3 - delta) := by
        rw [show (2048 : Nat) = 2 ^ 11 by decide, ← Nat.pow_add]; congr 1; omega
      rw [hSplit]; exact Nat.mul_lt_mul_of_pos_right (by omega) hPowPos
    have hMsb : msb14 ((1024 + m10) * 2 ^ (3 - delta)) = 13 - delta :=
      msb14_eq_of_range _ (13 - delta) (by omega) hLo hHi
    have hGe1 : 1 ≤ (1024 + m10) * 2 ^ (3 - delta) :=
      Nat.le_trans (Nat.pow_pos (by decide : 0 < 2)) hLo
    have hLe : (1024 + m10) * 2 ^ (3 - delta) ≤ 16376 :=
      Nat.le_trans (Nat.mul_le_mul (by omega : 1024 + m10 ≤ 2047) hPowLe) (by decide)
    refine ⟨hGe1, hLe, hMsb, ?_⟩
    rw [hMsb, ite_eq_left (by omega : 10 ≤ 13 - delta), show 13 - delta - 10 = 3 - delta by omega,
        Nat.mul_div_cancel _ hPowPos]
    omega
  · simp only [hd3, ↓reduceIte]
    have hDivE : (1024 + m10) % 2 ^ (delta - 3) = 0 := hDiv (by omega)
    have hPowPos : 0 < 2 ^ (delta - 3) := Nat.pow_pos (by decide)
    have hMulBack : (1024 + m10) / 2 ^ (delta - 3) * 2 ^ (delta - 3) = 1024 + m10 := by
      have hdm := Nat.div_add_mod (1024 + m10) (2 ^ (delta - 3))
      rw [hDivE, Nat.add_zero, Nat.mul_comm] at hdm
      exact hdm
    have hLo : 2 ^ (13 - delta) ≤ (1024 + m10) / 2 ^ (delta - 3) := by
      have hSplit : 2 ^ (13 - delta) * 2 ^ (delta - 3) = 1024 := by
        rw [← Nat.pow_add, show (13 - delta) + (delta - 3) = 10 by omega]
      exact Nat.le_of_mul_le_mul_right (by rw [hMulBack, hSplit]; omega) hPowPos
    have hHi : (1024 + m10) / 2 ^ (delta - 3) < 2 ^ ((13 - delta) + 1) := by
      have hSplit : 2 ^ ((13 - delta) + 1) * 2 ^ (delta - 3) = 2048 := by
        rw [← Nat.pow_add, show ((13 - delta) + 1) + (delta - 3) = 11 by omega]
      exact Nat.lt_of_mul_lt_mul_right (a := 2 ^ (delta - 3)) (by rw [hMulBack, hSplit]; omega)
    have hMsb : msb14 ((1024 + m10) / 2 ^ (delta - 3)) = 13 - delta :=
      msb14_eq_of_range _ (13 - delta) (by omega) hLo hHi
    have hGe1 : 1 ≤ (1024 + m10) / 2 ^ (delta - 3) :=
      Nat.le_trans (Nat.pow_pos (by decide : 0 < 2)) hLo
    have hLe : (1024 + m10) / 2 ^ (delta - 3) ≤ 16376 :=
      Nat.le_trans (Nat.div_le_self _ _) (by omega)
    refine ⟨hGe1, hLe, hMsb, ?_⟩
    rw [hMsb, ite_eq_right (by omega : ¬(10 ≤ 13 - delta)), show 10 - (13 - delta) = delta - 3 by omega,
        hMulBack]
    omega

/-- **Theorem 1 (`fp16_four_octave_plus_ctz_bijection_exact`):**
    Complete bijection, Same-Sign Subtractive Radix-128 `SINT8` limb safety (`1 ≤ |z| ≤ 16376 ≤ 16383`),
    and `qnib4`/`esc5` round-trip (`0 ≤ qr ≤ 32`) across all valid `4`-octave + full `ctz` `FP16` states. -/
theorem fp16_four_octave_plus_ctz_bijection_exact :
    (∀ (sgn : Bool) (delta m10 : Nat),
      IsValidFp16FourOctCtz delta m10 →
      let z := fp16FourOctCtzInt sgn delta m10
      let mag := z.natAbs
      let qr := signMagRoundedQuotient512 mag
      let qNib := clampRoundedQuotientNibble4 qr
      let esc5 := encodeRoundedQuotientEscape5 qr
      z ≠ 0 ∧ 1 ≤ mag ∧ mag ≤ 16376 ∧
      InSint8 (subtractiveRadix128High z) ∧
      InSint8 (subtractiveRadix128Low z) ∧
      InSint8 (subtractiveRadix128High z - subtractiveRadix128Low z) ∧
      qr ≤ 32 ∧ qNib < 16 ∧ esc5 ≤ 17 ∧
      decodeClampedQuotientWithEscape5 qNib esc5 = qr ∧
      decodeFourOctCtzFp16 z = (sgn, delta, m10)) ∧
    (∀ (s1 s2 : Bool) (d1 m1 d2 m2 : Nat),
      IsValidFp16FourOctCtz d1 m1 → IsValidFp16FourOctCtz d2 m2 →
      fp16FourOctCtzInt s1 d1 m1 = fp16FourOctCtzInt s2 d2 m2 →
      s1 = s2 ∧ d1 = d2 ∧ m1 = m2) := by
  have hRound : ∀ (sgn : Bool) (delta m10 : Nat),
      IsValidFp16FourOctCtz delta m10 →
      let z := fp16FourOctCtzInt sgn delta m10
      z ≠ 0 ∧ 1 ≤ z.natAbs ∧ z.natAbs ≤ 16376 ∧ decodeFourOctCtzFp16 z = (sgn, delta, m10) := by
    intro sgn delta m10 hV
    have hc := fp16FourOctCtz_core_props delta m10 hV
    dsimp only [fp16FourOctCtzInt, decodeFourOctCtzFp16]
    let mag : Nat := if delta ≤ 3 then (1024 + m10) * 2 ^ (3 - delta) else (1024 + m10) / 2 ^ (delta - 3)
    have hGe : 1 ≤ mag := hc.1
    have hLe : mag ≤ 16376 := hc.2.1
    have hMsb : msb14 mag = 13 - delta := hc.2.2.1
    have hM10 : (if 10 ≤ msb14 mag then mag / 2 ^ (msb14 mag - 10) - 1024 else mag * 2 ^ (10 - msb14 mag) - 1024) = m10 := hc.2.2.2
    have hDel : delta ≤ 13 := hV.2.1
    cases sgn
    · simp only [Bool.false_eq_true, ↓reduceIte, Int.natAbs_natCast]
      have hNeg : decide ((mag : Int) < 0) = false := decide_eq_false (by omega)
      refine ⟨by omega, hGe, hLe, ?_⟩
      rw [hNeg, hMsb, show 13 - (13 - delta) = delta by omega]
      rw [← hMsb, hM10]
    · simp only [↓reduceIte, Int.natAbs_neg, Int.natAbs_natCast]
      have hNeg : decide (-(mag : Int) < 0) = true := decide_eq_true (by omega)
      refine ⟨by omega, hGe, hLe, ?_⟩
      rw [hNeg, hMsb, show 13 - (13 - delta) = delta by omega]
      rw [← hMsb, hM10]
  refine ⟨?_, ?_⟩
  · intro sgn delta m10 hV
    have hr := hRound sgn delta m10 hV
    let z := fp16FourOctCtzInt sgn delta m10
    have hZBounds : -16512 ≤ z ∧ z ≤ 16383 := by
      have hAbs : z.natAbs ≤ 16376 := hr.2.2.1
      omega
    have hSub := same_sign_subtractive_radix128_sharp_sint8_iff.2.1 z hZBounds.1 hZBounds.2
    have hQrLe : signMagRoundedQuotient512 z.natAbs ≤ 32 := by
      unfold signMagRoundedQuotient512
      have h2 := hr.2.2.1; omega
    have hClamp := subtractive_seven_octave_qnib4_esc5_clamping_roundtrip_exact.1
      (signMagRoundedQuotient512 z.natAbs) (by omega)
    exact ⟨hr.1, hr.2.1, hr.2.2.1, hSub.1, hSub.2.1, hSub.2.2,
      hQrLe, hClamp.1, hClamp.2.2.2.1 hQrLe, hClamp.2.2.2.2, hr.2.2.2⟩
  · intro s1 s2 d1 m1 d2 m2 h1 h2 hEq
    have hd1 := (hRound s1 d1 m1 h1).2.2.2
    have hd2 := (hRound s2 d2 m2 h2).2.2.2
    rw [hEq] at hd1
    have hPair : (s1, d1, m1) = (s2, d2, m2) := hd1.symm.trans hd2
    cases hPair
    exact ⟨rfl, rfl, rfl⟩

/-! ## Part 2: Escape-Free Dense-`bits[4:2]` + `2`-Sparse-Stream `FP16` Buffer 2 Decoder -/

/-- `bits 4..3` (dense `2`-bit plane `pair43`), `bit2` (dense `1`-bit plane), `bit1`, `bit0`. -/
def fp16ResidualPair43 (mag : Nat) : Nat := (mag % 32) / 8
def fp16ResidualBit2   (mag : Nat) : Nat := ((mag % 32) / 4) % 2
def fp16ResidualBit1   (mag : Nat) : Nat := ((mag % 32) / 2) % 2
def fp16ResidualBit0   (mag : Nat) : Nat := mag % 2

/-- Escape-free `FormatId::Fp16SubtractiveFourOctave` Buffer 2 decoder:
    - dense `residual_low_nibble` (`4` bpe, bits `8..5`)
    - dense `residual_pair43` (`2` bpe, bits `4..3`) & dense `residual_bit2` (`1` bpe, bit `2`)
    - sparse `bit1` (`1` bit, gated by `eff_q < 16` -> `q_nibble ≤ 8 < 15`)
    - sparse `bit0` (`1` bit, gated by `eff_q < 8`  -> `q_nibble ≤ 4 < 15`) -/
def decodeFp16SubtractiveFourOctave (mag : Nat) : Nat :=
  let eff := effectiveQuotientFromNibble mag
  let nib := residualLowNibble mag
  let low5 :=
    fp16ResidualPair43 mag * 8 +
    fp16ResidualBit2 mag * 4 +
    (if eff < 16 then fp16ResidualBit1 mag else 0) * 2 +
    (if eff < 8  then fp16ResidualBit0 mag else 0)
  256 * eff + 32 * (nib % 8) + low5

/-! ## Part 3: Universal Finite `FP16` Virtual-Normal Bijection & `anchor_u8 = anchor_exp + 64` -/

/-- `msb10` (`0..9`) for normalizing `10`-bit `FP16` subnormal mantissas `m10 ∈ [1..1023]`. -/
def msb10 (m : Nat) : Nat :=
  if 512 ≤ m then 9 else if 256 ≤ m then 8 else if 128 ≤ m then 7
  else if 64 ≤ m then 6 else if 32 ≤ m then 5 else if 16 ≤ m then 4
  else if 8 ≤ m then 3 else if 4 ≤ m then 2 else if 2 ≤ m then 1 else 0

/-- Virtual-normal projection of any finite non-zero `FP16` `(e, m10)` into `(e_v ∈ [-9..30], m10' < 1024)`. -/
def fp16ToVirtualNormal (e m10 : Nat) : Int × Nat :=
  if e = 0 then
    let b := msb10 m10
    ((b : Int) - 9, m10 * 2 ^ (10 - b) - 1024)
  else
    ((e : Int), m10)

/-- Exact inverse of `fp16ToVirtualNormal`. -/
def virtualNormalToFp16 (ev : Int) (m10' : Nat) : Nat × Nat :=
  if 1 ≤ ev then (ev.toNat, m10')
  else (0, (1024 + m10') / 2 ^ (1 - ev).toNat)

/-- Biased `u8` row anchor for `FP16`: `anchor_u8 = anchor_exp + 64 ∈ [0..254]` (`255 = empty`).
    Gives `55` octaves of negative `column_shift` headroom below subnormal `e_v = -9` (`55..94` unshifted). -/
def fp16BiasedAnchorU8 (anchorExp : Int) : Nat := (anchorExp + 64).toNat

/-! ## Part 4: `u32` `deep_bands` Entry Packing & `FP16` `4`-Octave Dual-Window (`<< 4`) Fold -/

/-- Pack one `FP16` `deep_bands` `u32` entry (disjoint bitfields: bit `31`, `19..16`, `13`, `12..10`, `9..0`). -/
def packFp16DeepBandEntryU32 (isLast : Bool) (rowLocal : Nat) (sgn : Bool) (subDelta m10 : Nat) : Nat :=
  (if isLast then 1 else 0) * 2 ^ 31 +
  (rowLocal % 16) * 2 ^ 16 +
  (if sgn then 1 else 0) * 2 ^ 13 +
  (subDelta % 8) * 2 ^ 10 +
  (m10 % 1024)

def unpackFp16DeepBandEntryU32 (w : Nat) : Bool × Nat × Bool × Nat × Nat :=
  (decide (w / 2 ^ 31 % 2 = 1),
   w / 2 ^ 16 % 16,
   decide (w / 2 ^ 13 % 2 = 1),
   w / 2 ^ 10 % 8,
   w % 1024)

/-- Exact `3`-pass `FP16` `4`-octave dual-window `A0|A1` fold (`16 * p0 + p1`, `<< 4`) across `K` columns. -/
def fp16DualWindowA0A1Fold (w1 w0 a0h a0l a1h a1l : Nat → Int) (K : Nat) : Int × Int × Int × Int :=
  let wd  := fun k => w1 k - w0 k
  let a0d := fun k => a0h k - a0l k
  let a1d := fun k => a1h k - a1l k
  let pHH0 := vecDot w1 a0h K
  let pHH1 := vecDot w1 a1h K
  let pLL0 := vecDot w0 a0l K
  let pLL1 := vecDot w0 a1l K
  let pMid0 := pHH0 + pLL0 - vecDot wd a0d K
  let pMid1 := pHH1 + pLL1 - vecDot wd a1d K
  let hhFold  := 16 * pHH0 + pHH1
  let llFold  := 16 * pLL0 + pLL1
  let midFold := 16 * pMid0 + pMid1
  let total64 := 16384 * hhFold + 128 * midFold + llFold
  (hhFold, llFold, midFold, total64)

private theorem vecDot_abs_le_const_fp16 (u v : Nat → Int) (K B : Nat)
    (hBound : ∀ k, k < K → (u k * v k).natAbs ≤ B) :
    (vecDot u v K).natAbs ≤ K * B := by
  induction K with
  | zero => unfold vecDot; simp
  | succ n ih =>
    unfold vecDot
    have hPrev := ih (fun k hk => hBound k (Nat.lt_succ_of_lt hk))
    have hCur := hBound n (Nat.lt_succ_self n)
    have hTri := Int.natAbs_add_le (vecDot u v n) (u n * v n)
    have hMul : (n + 1) * B = n * B + B := Nat.succ_mul n B
    omega

private theorem vecDot_karatsuba_fp16 (w1 w0 a1 a0 : Nat → Int) (K : Nat) :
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

private theorem vecDot_linear_comb_16 (w a0 a1 : Nat → Int) (K : Nat) :
    16 * vecDot w a0 K + vecDot w a1 K = vecDot w (fun k => 16 * a0 k + a1 k) K := by
  induction K with
  | zero => unfold vecDot; rfl
  | succ n ih =>
    unfold vecDot
    have hStep : 16 * (w n * a0 n) + w n * a1 n = w n * (16 * a0 n + a1 n) := by
      rw [Int.mul_add, Int.mul_left_comm 16 (w n) (a0 n)]
    omega

private theorem fp16_subnormal_msb10_roundtrip (m10 : Nat) (hPos : 1 ≤ m10) (hLt : m10 < 1024) :
    let b := msb10 m10
    b ≤ 9 ∧ 2 ^ b ≤ m10 ∧ m10 < 2 ^ (b + 1) ∧
    1024 ≤ m10 * 2 ^ (10 - b) ∧ m10 * 2 ^ (10 - b) < 2048 ∧
    (1024 + (m10 * 2 ^ (10 - b) - 1024)) / 2 ^ (10 - b) = m10 := by
  dsimp only [msb10]
  repeat (split <;> try exact ⟨by omega, by omega, by omega, by omega, by omega, by omega⟩)

/-- **Theorem 2 (`fp16_subtractive_four_octave_gated_streams_anchor_deep_and_fold_exact`):**
    Complete formal verification of `FormatId::Fp16SubtractiveFourOctave = 11`:
    1. Escape-free dense-`bits[4:2]` + `2`-sparse-stream Buffer 2 decoder round-trips `mag = 0`
       AND all valid `4`-octave + full `ctz` (`delta ∈ 0..13`) `FP16` magnitudes, with
       `eff_q < 16 → q_nibble ≤ 8 < 15`.
    2. Universal finite `FP16` virtual-normal bijection across all `63,486` finite non-zero patterns
       (`e_v ∈ [-9..30]`), `anchor_u8 = anchor_exp + 64 ∈ [55..94]` (`< 255`), and `11`-band (`0..10`) coverage.
    3. Exact `u32` `deep_bands` entry packing/unpacking bijection.
    4. Exact `4`-octave dual-window `A0|A1` (`<< 4`) fold identity and `SINT32` / `|total64| < 2^48`
       safety for `G ≤ 4` (`K ≤ 256`). -/
theorem fp16_subtractive_four_octave_gated_streams_anchor_deep_and_fold_exact :
    -- Part 1: Escape-free Buffer 2 decoder round-trip & q_nibble < 15 isolation
    (decodeFp16SubtractiveFourOctave 0 = 0 ∧
     (∀ (sgn : Bool) (delta m10 : Nat),
       IsValidFp16FourOctCtz delta m10 →
       let mag := (fp16FourOctCtzInt sgn delta m10).natAbs
       decodeFp16SubtractiveFourOctave mag = mag) ∧
     (∀ mag : Nat, effectiveQuotientFromNibble mag < 16 →
       clampRoundedQuotientNibble4 (signMagRoundedQuotient512 mag) ≤ 8)) ∧
    -- Part 2: Universal finite FP16 virtual-normal bijection, anchor_u8 in [55..94], & 11-band coverage
    (∀ (e m10 : Nat), e ≤ 30 → m10 < 1024 → (e ≠ 0 ∨ m10 ≠ 0) →
      let ev := (fp16ToVirtualNormal e m10).1;
      let m10' := (fp16ToVirtualNormal e m10).2;
      -9 ≤ ev ∧ ev ≤ 30 ∧ m10' < 1024 ∧
      55 ≤ fp16BiasedAnchorU8 ev ∧ fp16BiasedAnchorU8 ev ≤ 94 ∧ fp16BiasedAnchorU8 ev < 255 ∧
      virtualNormalToFp16 ev m10' = (e, m10) ∧
      ((30 : Int) - ev).toNat / 4 ≤ 10) ∧
    -- Part 3: Exact u32 deep_bands entry packing bijection
    (∀ (isLast : Bool) (rowLocal : Nat) (sgn : Bool) (subDelta m10 : Nat),
      rowLocal < 16 → subDelta < 8 → m10 < 1024 →
      let w := packFp16DeepBandEntryU32 isLast rowLocal sgn subDelta m10
      w < 2 ^ 32 ∧ unpackFp16DeepBandEntryU32 w = (isLast, rowLocal, sgn, subDelta, m10)) ∧
    -- Part 4: Exact 4-octave dual-window A0|A1 (<< 4) fold & SINT32 / i64 < 2^48 bounds for G ≤ 4
    (∀ (w1 w0 a0h a0l a1h a1l : Nat → Int) (K : Nat),
      K ≤ 256 →
      (∀ k, k < K →
        (w1 k).natAbs ≤ 127 ∧ (w0 k).natAbs ≤ 127 ∧ (w1 k - w0 k).natAbs ≤ 127 ∧
        (a0h k).natAbs ≤ 127 ∧ (a0l k).natAbs ≤ 127 ∧ (a0h k - a0l k).natAbs ≤ 127 ∧
        (a1h k).natAbs ≤ 127 ∧ (a1l k).natAbs ≤ 127 ∧ (a1h k - a1l k).natAbs ≤ 127) →
      let (hhFold, llFold, midFold, total64) := fp16DualWindowA0A1Fold w1 w0 a0h a0l a1h a1l K
      InSint32 hhFold ∧ InSint32 llFold ∧ InSint32 midFold ∧
      total64.natAbs < 2 ^ 48 ∧ InStickyI64 total64 ∧
      total64 = vecDot (fun k => 128 * w1 k + w0 k)
                       (fun k => 16 * (128 * a0h k + a0l k) + (128 * a1h k + a1l k)) K) := by
  refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_, ?_⟩
  · -- Part 1a: mag = 0
    decide
  · -- Part 1b: all valid 4-octave + full ctz FP16 magnitudes
    intro sgn delta m10 hV
    have hBij := fp16_four_octave_plus_ctz_bijection_exact.1 sgn delta m10 hV
    dsimp only [] at hBij ⊢
    let mag := (fp16FourOctCtzInt sgn delta m10).natAbs
    have hDecomp : effectiveQuotientFromNibble mag = mag / 256 ∧
        256 * effectiveQuotientFromNibble mag + 32 * (residualLowNibble mag % 8) + (mag % 32) = mag := by
      have hb := subtractive_seven_octave_sign_mag_nonneg_effective_quotient_exact.1 mag
      unfold effectiveQuotientFromNibble remainderSignFromNibble residualLowNibble signMagRemainder9Unsigned signMagEffectiveQuotient at *
      have hEq := hb.1; have hLo := hb.2.1; have hHi := hb.2.2.1; have hQrPos := hb.2.2.2.1
      by_cases hlt : signMagRemainder9Bit mag < 0
      · simp only [hlt, ↓reduceIte]; have := hQrPos hlt; omega
      · simp only [hlt, ↓reduceIte]; omega
    have hMagMod : (effectiveQuotientFromNibble mag ≥ 16 → mag % 4 = 0) ∧
                   (effectiveQuotientFromNibble mag ≥ 8 → mag % 2 = 0) := by
      have hDef : mag = if delta ≤ 3 then (1024 + m10) * 2 ^ (3 - delta) else (1024 + m10) / 2 ^ (delta - 3) := by
        dsimp only [mag, fp16FourOctCtzInt]; cases sgn <;> simp
      have hm10 : m10 < 1024 := hV.1
      constructor
      · intro hGe16
        have hMagGe : 4096 ≤ mag := by omega
        have hd1 : delta ≤ 1 := by
          by_cases h1 : delta ≤ 1
          · exact h1
          · exfalso
            by_cases hd3 : delta ≤ 3
            · rw [hDef, ite_eq_left hd3] at hMagGe
              have hPow : 2 ^ (3 - delta) ≤ 2 :=
                Nat.le_trans (Nat.pow_le_pow_right (by decide) (by omega : 3 - delta ≤ 1)) (by decide)
              have hBound : (1024 + m10) * 2 ^ (3 - delta) ≤ 2047 * 2 := Nat.mul_le_mul (by omega) hPow
              omega
            · rw [hDef, ite_eq_right hd3] at hMagGe
              have hBound : (1024 + m10) / 2 ^ (delta - 3) ≤ 2047 := Nat.le_trans (Nat.div_le_self _ _) (by omega)
              omega
        rw [hDef, ite_eq_left (by omega : delta ≤ 3)]
        have h4Div : 4 ∣ 2 ^ (3 - delta) := by
          have : 3 - delta = 2 + (1 - delta) := by omega
          rw [this, Nat.pow_add]; exact Nat.dvd_mul_right 4 _
        exact Nat.mod_eq_zero_of_dvd (Nat.dvd_mul_left_of_dvd h4Div _)
      · intro hGe8
        have hMagGe : 2048 ≤ mag := by omega
        have hd2 : delta ≤ 2 := by
          by_cases h2 : delta ≤ 2
          · exact h2
          · exfalso
            by_cases hd3 : delta ≤ 3
            · rw [hDef, ite_eq_left hd3] at hMagGe
              have hPow : 2 ^ (3 - delta) = 1 := by rw [show 3 - delta = 0 by omega]
              rw [hPow, Nat.mul_one] at hMagGe; omega
            · rw [hDef, ite_eq_right hd3] at hMagGe
              have hBound : (1024 + m10) / 2 ^ (delta - 3) ≤ 2047 := Nat.le_trans (Nat.div_le_self _ _) (by omega)
              omega
        rw [hDef, ite_eq_left (by omega : delta ≤ 3)]
        have h2Div : 2 ∣ 2 ^ (3 - delta) := by
          have : 3 - delta = 1 + (2 - delta) := by omega
          rw [this, Nat.pow_add]; exact Nat.dvd_mul_right 2 _
        exact Nat.mod_eq_zero_of_dvd (Nat.dvd_mul_left_of_dvd h2Div _)
    change decodeFp16SubtractiveFourOctave mag = mag
    unfold decodeFp16SubtractiveFourOctave fp16ResidualPair43 fp16ResidualBit2 fp16ResidualBit1 fp16ResidualBit0
    by_cases h16 : effectiveQuotientFromNibble mag < 16
    · by_cases h8 : effectiveQuotientFromNibble mag < 8
      · simp only [h16, h8, ↓reduceIte]; omega
      · have hMod2 := hMagMod.2 (by omega)
        simp only [h16, h8, ↓reduceIte]; omega
    · have hMod4 := hMagMod.1 (by omega)
      have hMod2 := hMagMod.2 (by omega)
      have hNot8 : ¬effectiveQuotientFromNibble mag < 8 := by omega
      simp only [h16, hNot8, ↓reduceIte]; omega
  · -- Part 1c: eff_q < 16 -> q_nibble ≤ 8 (never touches escaped 15)
    intro mag hEffLt16
    have hEffEq : effectiveQuotientFromNibble mag = mag / 256 := by
      have hb := subtractive_seven_octave_sign_mag_nonneg_effective_quotient_exact.1 mag
      unfold effectiveQuotientFromNibble remainderSignFromNibble residualLowNibble signMagRemainder9Unsigned signMagEffectiveQuotient at *
      have hEq := hb.1; have hLo := hb.2.1; have hHi := hb.2.2.1; have hQrPos := hb.2.2.2.1
      by_cases hlt : signMagRemainder9Bit mag < 0
      · simp only [hlt, ↓reduceIte]; have := hQrPos hlt; omega
      · simp only [hlt, ↓reduceIte]; omega
    unfold clampRoundedQuotientNibble4 signMagRoundedQuotient512
    omega
  · -- Part 2: Universal finite FP16 virtual-normal bijection & anchor_u8 in [55..94]
    intro e m10 he hm hNz
    by_cases he0 : e = 0
    · subst he0
      have hmPos : 1 ≤ m10 := by omega
      have hSub := fp16_subnormal_msb10_roundtrip m10 hmPos hm
      dsimp only [fp16ToVirtualNormal, virtualNormalToFp16, fp16BiasedAnchorU8]
      simp only [↓reduceIte]
      have hNotGe1 : ¬(1 ≤ (msb10 m10 : Int) - 9) := by omega
      simp only [hNotGe1, ↓reduceIte]
      have hExpEq : (1 - ((msb10 m10 : Int) - 9)).toNat = 10 - msb10 m10 := by omega
      rw [hExpEq]
      refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, ?_, by omega⟩
      congr 1
      exact hSub.2.2.2.2.2
    · dsimp only [fp16ToVirtualNormal, virtualNormalToFp16, fp16BiasedAnchorU8]
      simp only [he0, ↓reduceIte]
      have hGe1 : (1 : Int) ≤ (e : Int) := by omega
      simp only [hGe1, ↓reduceIte, Int.toNat_natCast]
      exact ⟨by omega, by omega, hm, by omega, by omega, by omega, trivial, by omega⟩
  · -- Part 3: u32 deep_bands entry packing bijection
    intro isLast rowLocal sgn subDelta m10 hRow hSub hM
    unfold packFp16DeepBandEntryU32 unpackFp16DeepBandEntryU32
    cases isLast <;> cases sgn <;> simp only [↓reduceIte, Bool.false_eq_true]
    all_goals
      refine ⟨by omega, ?_⟩
      simp only [Prod.mk.injEq, decide_eq_true_eq, decide_eq_false_iff_not]
      exact ⟨by omega, by omega, by omega, by omega, by omega⟩
  · -- Part 4: FP16 4-octave dual-window A0|A1 (<< 4) fold & SINT32 / i64 < 2^48 bounds
    intro w1 w0 a0h a0l a1h a1l K hK hB
    dsimp only [fp16DualWindowA0A1Fold]
    have hDot127 : ∀ (u v : Nat → Int),
        (∀ k, k < K → (u k).natAbs ≤ 127 ∧ (v k).natAbs ≤ 127) →
        (vecDot u v K).natAbs ≤ K * 16129 := by
      intro u v huv
      exact vecDot_abs_le_const_fp16 u v K 16129 (fun k hk => by
        rw [Int.natAbs_mul]
        exact Nat.mul_le_mul (huv k hk).1 (huv k hk).2)
    have hpHH0 := hDot127 w1 a0h (fun k hk => ⟨(hB k hk).1, (hB k hk).2.2.2.1⟩)
    have hpHH1 := hDot127 w1 a1h (fun k hk => ⟨(hB k hk).1, (hB k hk).2.2.2.2.2.2.1⟩)
    have hpLL0 := hDot127 w0 a0l (fun k hk => ⟨(hB k hk).2.1, (hB k hk).2.2.2.2.1⟩)
    have hpLL1 := hDot127 w0 a1l (fun k hk => ⟨(hB k hk).2.1, (hB k hk).2.2.2.2.2.2.2.1⟩)
    have hpDD0 := hDot127 (fun k => w1 k - w0 k) (fun k => a0h k - a0l k)
      (fun k hk => ⟨(hB k hk).2.2.1, (hB k hk).2.2.2.2.2.1⟩)
    have hpDD1 := hDot127 (fun k => w1 k - w0 k) (fun k => a1h k - a1l k)
      (fun k hk => ⟨(hB k hk).2.2.1, (hB k hk).2.2.2.2.2.2.2.2⟩)
    have hKBound : K * 16129 ≤ 4129024 := by omega
    have hId :
        16384 * (16 * vecDot w1 a0h K + vecDot w1 a1h K) +
        128 * (16 * (vecDot w1 a0h K + vecDot w0 a0l K - vecDot (fun k => w1 k - w0 k) (fun k => a0h k - a0l k) K) +
               (vecDot w1 a1h K + vecDot w0 a1l K - vecDot (fun k => w1 k - w0 k) (fun k => a1h k - a1l k) K)) +
        (16 * vecDot w0 a0l K + vecDot w0 a1l K) =
        vecDot (fun k => 128 * w1 k + w0 k)
               (fun k => 16 * (128 * a0h k + a0l k) + (128 * a1h k + a1l k)) K := by
      have hK0 := vecDot_karatsuba_fp16 w1 w0 a0h a0l K
      have hK1 := vecDot_karatsuba_fp16 w1 w0 a1h a1l K
      have hLin := vecDot_linear_comb_16 (fun k => 128 * w1 k + w0 k)
        (fun k => 128 * a0h k + a0l k) (fun k => 128 * a1h k + a1l k) K
      omega
    refine ⟨?_, ?_, ?_, ?_, ?_, hId⟩
    · unfold InSint32; omega
    · unfold InSint32; omega
    · unfold InSint32; omega
    · omega
    · unfold InStickyI64; omega

/-! ## Part 5: Exact `fast_fp16` `E_max`-Aligned `int64` Backbone Sums (`Q@K^T`, `P@V`, `LayerNorm` `mean`) -/

private def sumTerms (f : Nat → Int) : Nat → Int
  | 0     => 0
  | n + 1 => sumTerms f n + f n

private theorem sumTerms_natAbs_le (f : Nat → Int) (N B : Nat)
    (hB : ∀ i, i < N → (f i).natAbs ≤ B) :
    (sumTerms f N).natAbs ≤ N * B := by
  induction N with
  | zero => unfold sumTerms; simp
  | succ n ih =>
    unfold sumTerms
    have hPrev := ih (fun i hi => hB i (Nat.lt_succ_of_lt hi))
    have hCur := hB n (Nat.lt_succ_self n)
    have hTri := Int.natAbs_add_le (sumTerms f n) (f n)
    have hMul : (n + 1) * B = n * B + B := Nat.succ_mul n B
    omega

private theorem sumTerms_add (f g : Nat → Int) (N : Nat) :
    sumTerms f N + sumTerms g N = sumTerms (fun i => f i + g i) N := by
  induction N with
  | zero => unfold sumTerms; rfl
  | succ n ih => unfold sumTerms; omega

private theorem sumTerms_mul_left (c : Int) (f : Nat → Int) (N : Nat) :
    c * sumTerms f N = sumTerms (fun i => c * f i) N := by
  induction N with
  | zero => unfold sumTerms; simp
  | succ n ih =>
    unfold sumTerms
    rw [Int.mul_add, ih]

/-- **Theorem 3 (`fp16_fast_backbone_attn_and_layernorm_emax_i64_exact`):**
    Exact `E_max`-aligned `int64` (`|acc| < 2^61 < 2^62`) non-overflow and dyadic sum identities
    for `fast_fp16` paths in `gpu_vulkan/backbone/attention_ops.comp` and `norm_ops.comp`:
    1. `FP16 × FP16` `Q@K^T` (`head_dim ≤ 256`): 2-limb `W = 29 + 29 = 58` covers `100%` of finite
       `ep = max(qe, 1) + max(ke, 1) ∈ [2..60]` (`sh = emax - ep ∈ [0..58]`) with `|sum_hi| < 2^59`,
       `|sum_lo| < 2^58`, and `2^29 * sum_hi + sum_lo = ∑ sp * 2^(58 - sh)`.
    2. `FP32 × FP16` `P@V` (`tile_cnt ≤ 128`): 2-limb `W = 19 + 19 = 38` (`|sp| < 2^35`) gives
       `|sum_hi| < 2^61`, `|sum_lo| < 2^60`, and `2^19 * sum_hi + sum_lo = ∑_{sh ≤ 38} sp * 2^(38 - sh)`.
    3. `FP16` `LayerNorm` `mean` (`D ≤ 65536`): single-limb `W = 29` covers `100%` of finite
       `e_eff = max(e, 1) ∈ [1..30]` (`sh = emax - e_eff ∈ [0..29]`) with `|sum| < 2^56 < 2^61`. -/
theorem fp16_fast_backbone_attn_and_layernorm_emax_i64_exact :
    -- (1) FP16 x FP16 Q@K^T (head_dim <= 256, 2-limb W=29+29=58)
    (∀ (sp : Nat → Int) (sh : Nat → Nat) (D : Nat),
      D ≤ 256 →
      (∀ i, i < D → (sp i).natAbs ≤ 4190209 ∧ sh i ≤ 58) →
      let sumHi := sumTerms (fun i => if sh i ≤ 29 then sp i * ((2 ^ (29 - sh i) : Nat) : Int) else 0) D
      let sumLo := sumTerms (fun i => if sh i ≤ 29 then 0 else sp i * ((2 ^ (58 - sh i) : Nat) : Int)) D
      sumHi.natAbs < 2 ^ 59 ∧ sumLo.natAbs < 2 ^ 58 ∧
      InStickyI64 sumHi ∧ InStickyI64 sumLo ∧
      ((2 ^ 29 : Nat) : Int) * sumHi + sumLo =
        sumTerms (fun i => sp i * ((2 ^ (58 - sh i) : Nat) : Int)) D) ∧
    -- (2) FP32 x FP16 P@V (tile_cnt <= 128, 2-limb W=19+19=38)
    (∀ (sp : Nat → Int) (sh : Nat → Nat) (T : Nat),
      T ≤ 128 →
      (∀ i, i < T → (sp i).natAbs < 2 ^ 35) →
      let sumHi := sumTerms (fun i => if sh i ≤ 19 then sp i * ((2 ^ (19 - sh i) : Nat) : Int) else 0) T
      let sumLo := sumTerms (fun i => if 20 ≤ sh i ∧ sh i ≤ 38 then sp i * ((2 ^ (38 - sh i) : Nat) : Int) else 0) T
      sumHi.natAbs < 2 ^ 61 ∧ sumLo.natAbs < 2 ^ 60 ∧
      InStickyI64 sumHi ∧ InStickyI64 sumLo ∧
      ((2 ^ 19 : Nat) : Int) * sumHi + sumLo =
        sumTerms (fun i => if sh i ≤ 38 then sp i * ((2 ^ (38 - sh i) : Nat) : Int) else 0) T) ∧
    -- (3) FP16 LayerNorm mean (D <= 65536, single-limb W=29)
    (∀ (sx : Nat → Int) (sh : Nat → Nat) (D : Nat),
      D ≤ 65536 →
      (∀ i, i < D → (sx i).natAbs ≤ 2047 ∧ sh i ≤ 29) →
      let sumMean := sumTerms (fun i => sx i * ((2 ^ (29 - sh i) : Nat) : Int)) D
      sumMean.natAbs < 2 ^ 56 ∧ InStickyI64 sumMean) := by
  refine ⟨?_, ?_, ?_⟩
  · -- (1) Q@K^T
    intro sp sh D hD hB
    dsimp only []
    have hHiB : (sumTerms (fun i => if sh i ≤ 29 then sp i * ((2 ^ (29 - sh i) : Nat) : Int) else 0) D).natAbs ≤
        D * (4190209 * 2 ^ 29) := by
      refine sumTerms_natAbs_le _ D _ (fun i hi => ?_)
      by_cases h29 : sh i ≤ 29
      · simp only [h29, ↓reduceIte, Int.natAbs_mul, Int.natAbs_natCast]
        exact Nat.mul_le_mul (hB i hi).1 (Nat.pow_le_pow_right (by decide) (by omega))
      · simp only [h29, ↓reduceIte]; omega
    have hLoB : (sumTerms (fun i => if sh i ≤ 29 then 0 else sp i * ((2 ^ (58 - sh i) : Nat) : Int)) D).natAbs ≤
        D * (4190209 * 2 ^ 28) := by
      refine sumTerms_natAbs_le _ D _ (fun i hi => ?_)
      by_cases h29 : sh i ≤ 29
      · simp only [h29, ↓reduceIte]; omega
      · simp only [h29, ↓reduceIte, Int.natAbs_mul, Int.natAbs_natCast]
        have hSh := (hB i hi).2
        exact Nat.mul_le_mul (hB i hi).1 (Nat.pow_le_pow_right (by decide) (by omega))
    have hId :
        ((2 ^ 29 : Nat) : Int) * sumTerms (fun i => if sh i ≤ 29 then sp i * ((2 ^ (29 - sh i) : Nat) : Int) else 0) D +
        sumTerms (fun i => if sh i ≤ 29 then 0 else sp i * ((2 ^ (58 - sh i) : Nat) : Int)) D =
        sumTerms (fun i => sp i * ((2 ^ (58 - sh i) : Nat) : Int)) D := by
      rw [sumTerms_mul_left, sumTerms_add]
      have hExt : ∀ n, n ≤ D →
          sumTerms (fun i => ((2 ^ 29 : Nat) : Int) * (if sh i ≤ 29 then sp i * ((2 ^ (29 - sh i) : Nat) : Int) else 0) +
                             (if sh i ≤ 29 then 0 else sp i * ((2 ^ (58 - sh i) : Nat) : Int))) n =
          sumTerms (fun i => sp i * ((2 ^ (58 - sh i) : Nat) : Int)) n := by
        intro n hn
        induction n with
        | zero => rfl
        | succ k ih =>
          unfold sumTerms
          rw [ih (by omega)]
          congr 1
          by_cases h29 : sh k ≤ 29
          · simp only [h29, ↓reduceIte, Int.add_zero]
            rw [Int.mul_left_comm, ← Int.natCast_mul, ← Nat.pow_add, show 29 + (29 - sh k) = 58 - sh k by omega]
          · simp only [h29, ↓reduceIte, Int.mul_zero, Int.zero_add]
      exact hExt D (Nat.le_refl D)
    have hHiLt : (sumTerms (fun i => if sh i ≤ 29 then sp i * ((2 ^ (29 - sh i) : Nat) : Int) else 0) D).natAbs < 2 ^ 59 := by
      have : D * (4190209 * 2 ^ 29) ≤ 256 * (4190209 * 2 ^ 29) := Nat.mul_le_mul_right _ hD
      omega
    have hLoLt : (sumTerms (fun i => if sh i ≤ 29 then 0 else sp i * ((2 ^ (58 - sh i) : Nat) : Int)) D).natAbs < 2 ^ 58 := by
      have : D * (4190209 * 2 ^ 28) ≤ 256 * (4190209 * 2 ^ 28) := Nat.mul_le_mul_right _ hD
      omega
    refine ⟨hHiLt, hLoLt, ?_, ?_, hId⟩
    · unfold InStickyI64; omega
    · unfold InStickyI64; omega
  · -- (2) P@V
    intro sp sh T hT hB
    dsimp only []
    have hHiB : (sumTerms (fun i => if sh i ≤ 19 then sp i * ((2 ^ (19 - sh i) : Nat) : Int) else 0) T).natAbs ≤
        T * ((2 ^ 35 - 1) * 2 ^ 19) := by
      refine sumTerms_natAbs_le _ T _ (fun i hi => ?_)
      by_cases h19 : sh i ≤ 19
      · simp only [h19, ↓reduceIte, Int.natAbs_mul, Int.natAbs_natCast]
        have hSp := hB i hi
        exact Nat.mul_le_mul (by omega) (Nat.pow_le_pow_right (by decide) (by omega))
      · simp only [h19, ↓reduceIte]; omega
    have hLoB : (sumTerms (fun i => if 20 ≤ sh i ∧ sh i ≤ 38 then sp i * ((2 ^ (38 - sh i) : Nat) : Int) else 0) T).natAbs ≤
        T * ((2 ^ 35 - 1) * 2 ^ 18) := by
      refine sumTerms_natAbs_le _ T _ (fun i hi => ?_)
      by_cases hRng : 20 ≤ sh i ∧ sh i ≤ 38
      · simp only [hRng, and_self, ↓reduceIte, Int.natAbs_mul, Int.natAbs_natCast]
        have hSp := hB i hi
        exact Nat.mul_le_mul (by omega) (Nat.pow_le_pow_right (by decide) (by omega))
      · simp only [hRng, ↓reduceIte]; omega
    have hId :
        ((2 ^ 19 : Nat) : Int) * sumTerms (fun i => if sh i ≤ 19 then sp i * ((2 ^ (19 - sh i) : Nat) : Int) else 0) T +
        sumTerms (fun i => if 20 ≤ sh i ∧ sh i ≤ 38 then sp i * ((2 ^ (38 - sh i) : Nat) : Int) else 0) T =
        sumTerms (fun i => if sh i ≤ 38 then sp i * ((2 ^ (38 - sh i) : Nat) : Int) else 0) T := by
      rw [sumTerms_mul_left, sumTerms_add]
      have hExt : ∀ n,
          sumTerms (fun i => ((2 ^ 19 : Nat) : Int) * (if sh i ≤ 19 then sp i * ((2 ^ (19 - sh i) : Nat) : Int) else 0) +
                             (if 20 ≤ sh i ∧ sh i ≤ 38 then sp i * ((2 ^ (38 - sh i) : Nat) : Int) else 0)) n =
          sumTerms (fun i => if sh i ≤ 38 then sp i * ((2 ^ (38 - sh i) : Nat) : Int) else 0) n := by
        intro n
        induction n with
        | zero => rfl
        | succ k ih =>
          unfold sumTerms
          rw [ih]
          congr 1
          by_cases h19 : sh k ≤ 19
          · have h38 : sh k ≤ 38 := by omega
            have hNot20 : ¬(20 ≤ sh k) := by omega
            simp only [h19, h38, hNot20, false_and, ↓reduceIte, Int.add_zero]
            rw [Int.mul_left_comm, ← Int.natCast_mul, ← Nat.pow_add, show 19 + (19 - sh k) = 38 - sh k by omega]
          · by_cases h38 : sh k ≤ 38
            · have h20 : 20 ≤ sh k := by omega
              simp only [h19, h38, h20, and_self, ↓reduceIte, Int.mul_zero, Int.zero_add]
            · simp only [h19, h38, and_false, ↓reduceIte, Int.mul_zero, Int.add_zero]
      exact hExt T
    have hHiLt : (sumTerms (fun i => if sh i ≤ 19 then sp i * ((2 ^ (19 - sh i) : Nat) : Int) else 0) T).natAbs < 2 ^ 61 := by
      have : T * ((2 ^ 35 - 1) * 2 ^ 19) ≤ 128 * ((2 ^ 35 - 1) * 2 ^ 19) := Nat.mul_le_mul_right _ hT
      omega
    have hLoLt : (sumTerms (fun i => if 20 ≤ sh i ∧ sh i ≤ 38 then sp i * ((2 ^ (38 - sh i) : Nat) : Int) else 0) T).natAbs < 2 ^ 60 := by
      have : T * ((2 ^ 35 - 1) * 2 ^ 18) ≤ 128 * ((2 ^ 35 - 1) * 2 ^ 18) := Nat.mul_le_mul_right _ hT
      omega
    refine ⟨hHiLt, hLoLt, ?_, ?_, hId⟩
    · unfold InStickyI64; omega
    · unfold InStickyI64; omega
  · -- (3) LayerNorm mean
    intro sx sh D hD hB
    dsimp only []
    have hMeanB : (sumTerms (fun i => sx i * ((2 ^ (29 - sh i) : Nat) : Int)) D).natAbs ≤
        D * (2047 * 2 ^ 29) := by
      refine sumTerms_natAbs_le _ D _ (fun i hi => ?_)
      rw [Int.natAbs_mul, Int.natAbs_natCast]
      have hSh := (hB i hi).2
      exact Nat.mul_le_mul (hB i hi).1 (Nat.pow_le_pow_right (by decide) (by omega))
    have hMeanLt : (sumTerms (fun i => sx i * ((2 ^ (29 - sh i) : Nat) : Int)) D).natAbs < 2 ^ 56 := by
      have : D * (2047 * 2 ^ 29) ≤ 65536 * (2047 * 2 ^ 29) := Nat.mul_le_mul_right _ hD
      omega
    refine ⟨hMeanLt, ?_⟩
    unfold InStickyI64; omega

/-- **Theorem 4 (`layernorm_fp32_diff_sq_hi24_lo24_emax_u64_exact`):**
    Exact `hi24`/`lo24` 2-limb `uint64_t` `E_max`-aligned sum-of-squares identity for
    `gpu_vulkan/backbone/norm_ops.comp` `backbone_layernorm` `variance` (`D ≤ 4096`):
    For finite `FP32` `df_j` with `m24_j < 2^24`, `prod48_j = m24_j * m24_j < 2^48`,
    `hi24_j = prod48_j / 2^24 < 2^24`, `lo24_j = prod48_j % 2^24 < 2^24`, and `sh_j = emax_sq - 2*e_eff_j`:
    - `sum_hi = ∑_{sh ≤ 24} hi24_j * 2^(24 - sh_j) < 2^60 < 2^61 < 2^62` (at exp `emax_sq - 300`),
    - `sum_lo = ∑_{sh ≤ 24} lo24_j * 2^(24 - sh_j) < 2^60 < 2^61 < 2^62` (at exp `emax_sq - 324`),
    - `2^24 * sum_hi + sum_lo = ∑_{sh ≤ 24} prod48_j * 2^(24 - sh_j)` (`0` overflow, `0` rounding). -/
theorem layernorm_fp32_diff_sq_hi24_lo24_emax_u64_exact :
    ∀ (m24 sh : Nat → Nat) (D : Nat),
      D ≤ 4096 →
      (∀ i, i < D → m24 i < 2 ^ 24) →
      let prod48 := fun i => m24 i * m24 i
      let hi24   := fun i => prod48 i / 2 ^ 24
      let lo24   := fun i => prod48 i % 2 ^ 24
      let sumHi  := sumTerms (fun i => if sh i ≤ 24 then ((hi24 i * 2 ^ (24 - sh i) : Nat) : Int) else 0) D
      let sumLo  := sumTerms (fun i => if sh i ≤ 24 then ((lo24 i * 2 ^ (24 - sh i) : Nat) : Int) else 0) D
      sumHi.natAbs < 2 ^ 60 ∧ sumLo.natAbs < 2 ^ 60 ∧
      InStickyI64 sumHi ∧ InStickyI64 sumLo ∧
      ((2 ^ 24 : Nat) : Int) * sumHi + sumLo =
        sumTerms (fun i => if sh i ≤ 24 then ((prod48 i * 2 ^ (24 - sh i) : Nat) : Int) else 0) D := by
  intro m24 sh D hD hm
  dsimp only []
  have hProdLt : ∀ i, i < D → m24 i * m24 i < 2 ^ 48 := fun i hi => by
    have h1 := hm i hi
    have hMul : m24 i * m24 i ≤ (2 ^ 24 - 1) * (2 ^ 24 - 1) := Nat.mul_le_mul (by omega) (by omega)
    omega
  have hHiB : (sumTerms (fun i => if sh i ≤ 24 then (((m24 i * m24 i / 2 ^ 24) * 2 ^ (24 - sh i) : Nat) : Int) else 0) D).natAbs ≤
      D * ((2 ^ 24 - 1) * 2 ^ 24) := by
    refine sumTerms_natAbs_le _ D _ (fun i hi => ?_)
    by_cases h24 : sh i ≤ 24
    · simp only [h24, ↓reduceIte, Int.natAbs_natCast]
      have hp := hProdLt i hi
      exact Nat.mul_le_mul (by omega) (Nat.pow_le_pow_right (by decide) (by omega))
    · simp only [h24, ↓reduceIte]; omega
  have hLoB : (sumTerms (fun i => if sh i ≤ 24 then (((m24 i * m24 i % 2 ^ 24) * 2 ^ (24 - sh i) : Nat) : Int) else 0) D).natAbs ≤
      D * ((2 ^ 24 - 1) * 2 ^ 24) := by
    refine sumTerms_natAbs_le _ D _ (fun i hi => ?_)
    by_cases h24 : sh i ≤ 24
    · simp only [h24, ↓reduceIte, Int.natAbs_natCast]
      exact Nat.mul_le_mul (by omega) (Nat.pow_le_pow_right (by decide) (by omega))
    · simp only [h24, ↓reduceIte]; omega
  have hId :
      ((2 ^ 24 : Nat) : Int) * sumTerms (fun i => if sh i ≤ 24 then (((m24 i * m24 i / 2 ^ 24) * 2 ^ (24 - sh i) : Nat) : Int) else 0) D +
      sumTerms (fun i => if sh i ≤ 24 then (((m24 i * m24 i % 2 ^ 24) * 2 ^ (24 - sh i) : Nat) : Int) else 0) D =
      sumTerms (fun i => if sh i ≤ 24 then (((m24 i * m24 i) * 2 ^ (24 - sh i) : Nat) : Int) else 0) D := by
    rw [sumTerms_mul_left, sumTerms_add]
    have hExt : ∀ n,
        sumTerms (fun i =>
          ((2 ^ 24 : Nat) : Int) * (if sh i ≤ 24 then (((m24 i * m24 i / 2 ^ 24) * 2 ^ (24 - sh i) : Nat) : Int) else 0) +
          (if sh i ≤ 24 then (((m24 i * m24 i % 2 ^ 24) * 2 ^ (24 - sh i) : Nat) : Int) else 0)) n =
        sumTerms (fun i => if sh i ≤ 24 then (((m24 i * m24 i) * 2 ^ (24 - sh i) : Nat) : Int) else 0) n := by
      intro n
      induction n with
      | zero => rfl
      | succ k ih =>
        unfold sumTerms
        rw [ih]
        congr 1
        by_cases h24 : sh k ≤ 24
        · simp only [h24, ↓reduceIte]
          have hNat : 2 ^ 24 * ((m24 k * m24 k / 2 ^ 24) * 2 ^ (24 - sh k)) +
                      (m24 k * m24 k % 2 ^ 24) * 2 ^ (24 - sh k) =
                      (m24 k * m24 k) * 2 ^ (24 - sh k) := by
            rw [← Nat.mul_assoc, ← Nat.add_mul, Nat.div_add_mod]
          omega
        · simp only [h24, ↓reduceIte, Int.mul_zero, Int.add_zero]
    exact hExt D
  have hHiLt : (sumTerms (fun i => if sh i ≤ 24 then (((m24 i * m24 i / 2 ^ 24) * 2 ^ (24 - sh i) : Nat) : Int) else 0) D).natAbs < 2 ^ 60 := by
    have : D * ((2 ^ 24 - 1) * 2 ^ 24) ≤ 4096 * ((2 ^ 24 - 1) * 2 ^ 24) := Nat.mul_le_mul_right _ hD
    omega
  have hLoLt : (sumTerms (fun i => if sh i ≤ 24 then (((m24 i * m24 i % 2 ^ 24) * 2 ^ (24 - sh i) : Nat) : Int) else 0) D).natAbs < 2 ^ 60 := by
    have : D * ((2 ^ 24 - 1) * 2 ^ 24) ≤ 4096 * ((2 ^ 24 - 1) * 2 ^ 24) := Nat.mul_le_mul_right _ hD
    omega
  refine ⟨hHiLt, hLoLt, ?_, ?_, hId⟩
  · unfold InStickyI64; omega
  · unfold InStickyI64; omega

end BitLock.NextGenFp16SubtractiveFourOctaveSpec

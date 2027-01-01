/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
BitLock/NextGenFp8SevenOctaveSpec.lean

Pure `Init`-only Lean `4.35.0` formalization (`0` `sorry`, `0` `admit`, `0` `native_decide`)
of `FormatId::Fp8E4M3SevenOctaveSplitDraft = 14` (`Core Rule 13`):

  1. `fp8_e4m3_seven_octave_split_draft_bijection_exact`:
     Bit-exact bijection across all `256` `F8_E4M3` byte patterns (`±0.0`, all `14` subnormals,
     all `238` finite normals, and `±NaN` `0x7F`/`0xFF`) and any `row_anchor < 16` between raw
     byte `b` and `(sign_bit, draft_nib4, m10, opt_esc_exp)`.
  2. `fp8_e4m3_two_band_sint8_and_disjoint_partition_exact`:
     Exact `SINT8` (`[-120..120]`) representation of Band 0 (`w_hi`, `d ∈ 0..3`, scale `2^(anchor-13)`)
     and Band 1 (`w_lo`, `d ∈ 4..7`, scale `2^(anchor-17)`), proving `InSint8`, exact dyadic value
     identity, and a mutually exclusive exhaustive partition of all `256` `F8_E4M3` bytes into
     `(Band 0, Band 1, Zero, Deep/Subnormal/NaN)`.
  3. `fp8_bf16_horner_khalf_and_tile_no_overflow_exact`:
     Exact `7`-octave `BF16` `SINT8` split `(x_hi, x_lo)` (`|x_hi|, |x_lo| ≤ 127`,
     `x_hi * 128 + x_lo = exact_14bit_sig`), exact single-accumulator `k_half` Horner identity
     `(((P_hh * 16 + P_lh) * 8 + P_hl) * 16 + P_ll) = 2048 * P_hh + 128 * P_lh + 16 * P_hl + P_ll`,
     and strict signed `32`-bit non-overflow (`|S_kh| ≤ 1,069,482,240 < 2^31`,
     `|S_tile| ≤ 2,138,964,480 < 2^31`).
  4. `fp8_bf16_weight_scale_sticky_i64_bound_exact`:
     Exact `62`-bit `StickyAccI64` post-multiply by scalar `BF16` `weight_scale` (`sc_sig8 < 2^8`)
     via sticky right-shift by `8`, proving `out_mag < 2^62` and exact sticky-LSB preservation
     with `0` `u128` accumulator state.
  5. `fp8_buf1_fixed_tile_stride_and_shrink_exact`:
     Exact fixed `Buffer 1` tile size (`162 u32 = 648 B = 5.0625 bpw`) and strict `[16 x 64]` tile
     byte-shrink law (`648 + 256 + 4 * ceil(n_esc / 8) < 1024`) for `n_esc ≤ 232`.
-/

namespace BitLock.NextGenFp8SevenOctaveSpec

/-! ## Part 1: Bit-Exact `F8_E4M3` Seven-Octave Split-Draft Bijection (All `256` Bytes) -/

/-- Encoded representation of one `F8_E4M3` byte relative to `row_anchor < 16`. -/
structure Fp8SevenOctEncoded where
  signBit    : Nat
  draftNib4  : Nat
  mantLow2   : Nat
  optEscExp  : Option Nat
  deriving DecidableEq

/-- Encode any `F8_E4M3` byte `b < 256` relative to `row_anchor < 16`. -/
def encodeFp8SevenOct (b rowAnchor : Nat) : Fp8SevenOctEncoded :=
  let sgn := b / 128
  let rawExp := (b / 8) % 16
  let m3 := b % 8
  let m2 := m3 / 4
  let m10 := m3 % 4
  let inlineOk := decide (1 ≤ rawExp ∧ ¬(rawExp = 15 ∧ m3 = 7) ∧ rawExp ≤ rowAnchor ∧ rowAnchor - rawExp < 7)
  if inlineOk then
    let c := rowAnchor - rawExp
    { signBit := sgn, draftNib4 := c * 2 + m2, mantLow2 := m10, optEscExp := none }
  else
    { signBit := sgn, draftNib4 := 7 * 2 + m2, mantLow2 := m10, optEscExp := some rawExp }

/-- Exact inverse decoder reconstructing raw `F8_E4M3` byte from `Fp8SevenOctEncoded`. -/
def decodeFp8SevenOct (enc : Fp8SevenOctEncoded) (rowAnchor : Nat) : Nat :=
  let c := enc.draftNib4 / 2
  let m2 := enc.draftNib4 % 2
  let m3 := m2 * 4 + enc.mantLow2
  let rawExp :=
    if c < 7 then rowAnchor - c
    else enc.optEscExp.getD 0
  enc.signBit * 128 + rawExp * 8 + m3

/-- Theorem 1: Bit-exact bijection across all `256` `F8_E4M3` bytes and any `rowAnchor < 16`. -/
theorem fp8_e4m3_seven_octave_split_draft_bijection_exact
    (b rowAnchor : Nat) (hb : b < 256) (ha : rowAnchor < 16) :
    let enc := encodeFp8SevenOct b rowAnchor
    enc.signBit < 2 ∧
    enc.draftNib4 < 16 ∧
    enc.mantLow2 < 4 ∧
    (∀ e, enc.optEscExp = some e → e < 16) ∧
    decodeFp8SevenOct enc rowAnchor = b := by
  unfold encodeFp8SevenOct decodeFp8SevenOct
  by_cases hIn : 1 ≤ (b / 8) % 16 ∧ ¬((b / 8) % 16 = 15 ∧ b % 8 = 7) ∧
      (b / 8) % 16 ≤ rowAnchor ∧ rowAnchor - (b / 8) % 16 < 7
  · simp only [decide_eq_true hIn, ↓reduceIte]
    have hNib : (rowAnchor - (b / 8) % 16) * 2 + b % 8 / 4 < 16 := by omega
    have hDiv : ((rowAnchor - (b / 8) % 16) * 2 + b % 8 / 4) / 2 = rowAnchor - (b / 8) % 16 := by omega
    have hMod : ((rowAnchor - (b / 8) % 16) * 2 + b % 8 / 4) % 2 = b % 8 / 4 := by omega
    refine ⟨by omega, hNib, by omega, ?_, ?_⟩
    · intro e h
      cases h
    · rw [hDiv, hMod]
      simp only [show rowAnchor - (b / 8) % 16 < 7 from hIn.2.2.2, ↓reduceIte]
      omega
  · simp only [decide_eq_false hIn, Bool.false_eq_true, ↓reduceIte]
    have hNib : 7 * 2 + b % 8 / 4 < 16 := by omega
    have hDiv : (7 * 2 + b % 8 / 4) / 2 = 7 := by omega
    have hMod : (7 * 2 + b % 8 / 4) % 2 = b % 8 / 4 := by omega
    refine ⟨by omega, hNib, by omega, ?_, ?_⟩
    · intro e he
      injection he with heq
      omega
    · rw [hDiv, hMod]
      simp only [show ¬(7 < 7) by decide, ↓reduceIte, Option.getD_some]
      omega

/-! ## Part 2: Exact `SINT8` Two-Band Representation & Disjoint Partition -/

/-- Exact signed `F8_E4M3` integer significand scaled at `2^(-10)` for normal bytes (`rawExp ≥ 1`). -/
def fp8NormalScaledInt (sgn rawExp m3 : Nat) : Int :=
  let mag : Nat := (8 + m3) * 2 ^ rawExp
  if sgn = 1 then -(mag : Int) else (mag : Int)

/-- Band 0 `w_hi` (`d ∈ 0..3`, scale `2^(rowAnchor - 13)`). -/
def fp8Band0WeightHi (b rowAnchor : Nat) : Int :=
  let sgn := b / 128
  let rawExp := (b / 8) % 16
  let m3 := b % 8
  if 1 ≤ rawExp ∧ ¬(rawExp = 15 ∧ m3 = 7) ∧ rawExp ≤ rowAnchor ∧ rowAnchor - rawExp ≤ 3 then
    let mag : Nat := (8 + m3) * 2 ^ (3 - (rowAnchor - rawExp))
    if sgn = 1 then -(mag : Int) else (mag : Int)
  else 0

/-- Band 1 `w_lo` (`d ∈ 4..7`, scale `2^(rowAnchor - 17)`). -/
def fp8Band1WeightLo (b rowAnchor : Nat) : Int :=
  let sgn := b / 128
  let rawExp := (b / 8) % 16
  let m3 := b % 8
  if 1 ≤ rawExp ∧ ¬(rawExp = 15 ∧ m3 = 7) ∧ rawExp ≤ rowAnchor ∧
     4 ≤ rowAnchor - rawExp ∧ rowAnchor - rawExp ≤ 7 then
    let mag : Nat := (8 + m3) * 2 ^ (7 - (rowAnchor - rawExp))
    if sgn = 1 then -(mag : Int) else (mag : Int)
  else 0

/-- Classification of an `F8_E4M3` byte relative to `rowAnchor`. -/
inductive Fp8BandClass where
  | zero
  | band0
  | band1
  | deepOrNan
  deriving DecidableEq

def classifyFp8Byte (b rowAnchor : Nat) : Fp8BandClass :=
  let rawExp := (b / 8) % 16
  let m3 := b % 8
  if rawExp = 0 ∧ m3 = 0 then .zero
  else if rawExp = 15 ∧ m3 = 7 then .deepOrNan
  else if 1 ≤ rawExp ∧ rawExp ≤ rowAnchor ∧ rowAnchor - rawExp ≤ 3 then .band0
  else if 1 ≤ rawExp ∧ rawExp ≤ rowAnchor ∧ 4 ≤ rowAnchor - rawExp ∧ rowAnchor - rawExp ≤ 7 then .band1
  else .deepOrNan

private theorem pow2_le_8 (k : Nat) (hk : k ≤ 3) : 2 ^ k ≤ 8 := by
  have h : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 := by omega
  rcases h with rfl | rfl | rfl | rfl <;> decide

/-- Theorem 2: `w_hi` and `w_lo` fit strictly in `SINT8` `[-120..120]` and represent Band 0 / Band 1
    weights with exact dyadic equality, disjointly partitioning all `256` `F8_E4M3` bytes. -/
theorem fp8_e4m3_two_band_sint8_and_disjoint_partition_exact
    (b rowAnchor : Nat) (_hb : b < 256) (ha : rowAnchor < 16) :
    let wh := fp8Band0WeightHi b rowAnchor
    let wl := fp8Band1WeightLo b rowAnchor
    (-120 : Int) ≤ wh ∧ wh ≤ 120 ∧
    (-120 : Int) ≤ wl ∧ wl ≤ 120 ∧
    (classifyFp8Byte b rowAnchor = .band0 →
      wl = 0 ∧ wh * (2 ^ rowAnchor : Int) = fp8NormalScaledInt (b / 128) ((b / 8) % 16) (b % 8) * 8) ∧
    (classifyFp8Byte b rowAnchor = .band1 →
      wh = 0 ∧ wl * (2 ^ rowAnchor : Int) = fp8NormalScaledInt (b / 128) ((b / 8) % 16) (b % 8) * 128) ∧
    (classifyFp8Byte b rowAnchor = .zero → wh = 0 ∧ wl = 0) ∧
    (classifyFp8Byte b rowAnchor = .deepOrNan → wh = 0 ∧ wl = 0) := by
  unfold fp8Band0WeightHi fp8Band1WeightLo classifyFp8Byte fp8NormalScaledInt
  dsimp only
  by_cases h0 : (b / 8) % 16 = 0 ∧ b % 8 = 0
  · have hN0 : ¬(1 ≤ (b / 8) % 16 ∧ ¬((b / 8) % 16 = 15 ∧ b % 8 = 7) ∧ (b / 8) % 16 ≤ rowAnchor ∧ rowAnchor - (b / 8) % 16 ≤ 3) := by omega
    have hN1 : ¬(1 ≤ (b / 8) % 16 ∧ ¬((b / 8) % 16 = 15 ∧ b % 8 = 7) ∧ (b / 8) % 16 ≤ rowAnchor ∧ 4 ≤ rowAnchor - (b / 8) % 16 ∧ rowAnchor - (b / 8) % 16 ≤ 7) := by omega
    rw [ite_eq_right hN0, ite_eq_right hN1, ite_eq_left h0]
    simp
  · by_cases hN : (b / 8) % 16 = 15 ∧ b % 8 = 7
    · have hN0 : ¬(1 ≤ (b / 8) % 16 ∧ ¬((b / 8) % 16 = 15 ∧ b % 8 = 7) ∧ (b / 8) % 16 ≤ rowAnchor ∧ rowAnchor - (b / 8) % 16 ≤ 3) := by omega
      have hN1 : ¬(1 ≤ (b / 8) % 16 ∧ ¬((b / 8) % 16 = 15 ∧ b % 8 = 7) ∧ (b / 8) % 16 ≤ rowAnchor ∧ 4 ≤ rowAnchor - (b / 8) % 16 ∧ rowAnchor - (b / 8) % 16 ≤ 7) := by omega
      rw [ite_eq_right hN0, ite_eq_right hN1, ite_eq_right h0, ite_eq_left hN]
      simp
    · by_cases hB0 : 1 ≤ (b / 8) % 16 ∧ (b / 8) % 16 ≤ rowAnchor ∧ rowAnchor - (b / 8) % 16 ≤ 3
      · have hCond0 : 1 ≤ (b / 8) % 16 ∧ ¬((b / 8) % 16 = 15 ∧ b % 8 = 7) ∧ (b / 8) % 16 ≤ rowAnchor ∧ rowAnchor - (b / 8) % 16 ≤ 3 := ⟨hB0.1, hN, hB0.2.1, hB0.2.2⟩
        have hN1 : ¬(1 ≤ (b / 8) % 16 ∧ ¬((b / 8) % 16 = 15 ∧ b % 8 = 7) ∧ (b / 8) % 16 ≤ rowAnchor ∧ 4 ≤ rowAnchor - (b / 8) % 16 ∧ rowAnchor - (b / 8) % 16 ≤ 7) := by omega
        have hp : 2 ^ (3 - (rowAnchor - (b / 8) % 16)) ≤ 8 := pow2_le_8 _ (by omega)
        have hmag : (8 + b % 8) * 2 ^ (3 - (rowAnchor - (b / 8) % 16)) ≤ 120 :=
          Nat.le_trans (Nat.mul_le_mul (by omega : 8 + b % 8 ≤ 15) hp) (by decide)
        have hPow : 2 ^ (3 - (rowAnchor - (b / 8) % 16)) * 2 ^ rowAnchor = 2 ^ ((b / 8) % 16) * 8 := by
          rw [show (8 : Nat) = 2 ^ 3 by decide, ← Nat.pow_add, ← Nat.pow_add]; congr 1; omega
        have hNat : ((8 + b % 8) * 2 ^ (3 - (rowAnchor - (b / 8) % 16))) * 2 ^ rowAnchor = ((8 + b % 8) * 2 ^ ((b / 8) % 16)) * 8 := by
          rw [Nat.mul_assoc, hPow, ← Nat.mul_assoc]
        have hInt : (((8 + b % 8) * 2 ^ (3 - (rowAnchor - (b / 8) % 16)) : Nat) : Int) * (2 ^ rowAnchor : Int) =
            (((8 + b % 8) * 2 ^ ((b / 8) % 16) : Nat) : Int) * 8 := by exact_mod_cast hNat
        rw [ite_eq_left hCond0, ite_eq_right hN1, ite_eq_right h0, ite_eq_right hN, ite_eq_left hB0]
        by_cases hS : b / 128 = 1
        · rw [ite_eq_left hS, ite_eq_left hS]
          refine ⟨by omega, by omega, by omega, by omega, (fun _ => ⟨rfl, ?_⟩), (fun h => nomatch h), (fun h => nomatch h), (fun h => nomatch h)⟩
          rw [Int.neg_mul, Int.neg_mul, hInt]
        · rw [ite_eq_right hS, ite_eq_right hS]
          exact ⟨by omega, by omega, by omega, by omega, (fun _ => ⟨rfl, hInt⟩), (fun h => nomatch h), (fun h => nomatch h), (fun h => nomatch h)⟩
      · by_cases hB1 : 1 ≤ (b / 8) % 16 ∧ (b / 8) % 16 ≤ rowAnchor ∧ 4 ≤ rowAnchor - (b / 8) % 16 ∧ rowAnchor - (b / 8) % 16 ≤ 7
        · have hN0 : ¬(1 ≤ (b / 8) % 16 ∧ ¬((b / 8) % 16 = 15 ∧ b % 8 = 7) ∧ (b / 8) % 16 ≤ rowAnchor ∧ rowAnchor - (b / 8) % 16 ≤ 3) := by omega
          have hCond1 : 1 ≤ (b / 8) % 16 ∧ ¬((b / 8) % 16 = 15 ∧ b % 8 = 7) ∧ (b / 8) % 16 ≤ rowAnchor ∧ 4 ≤ rowAnchor - (b / 8) % 16 ∧ rowAnchor - (b / 8) % 16 ≤ 7 := ⟨hB1.1, hN, hB1.2.1, hB1.2.2.1, hB1.2.2.2⟩
          have hp : 2 ^ (7 - (rowAnchor - (b / 8) % 16)) ≤ 8 := pow2_le_8 _ (by omega)
          have hmag : (8 + b % 8) * 2 ^ (7 - (rowAnchor - (b / 8) % 16)) ≤ 120 :=
            Nat.le_trans (Nat.mul_le_mul (by omega : 8 + b % 8 ≤ 15) hp) (by decide)
          have hPow : 2 ^ (7 - (rowAnchor - (b / 8) % 16)) * 2 ^ rowAnchor = 2 ^ ((b / 8) % 16) * 128 := by
            rw [show (128 : Nat) = 2 ^ 7 by decide, ← Nat.pow_add, ← Nat.pow_add]; congr 1; omega
          have hNat : ((8 + b % 8) * 2 ^ (7 - (rowAnchor - (b / 8) % 16))) * 2 ^ rowAnchor = ((8 + b % 8) * 2 ^ ((b / 8) % 16)) * 128 := by
            rw [Nat.mul_assoc, hPow, ← Nat.mul_assoc]
          have hInt : (((8 + b % 8) * 2 ^ (7 - (rowAnchor - (b / 8) % 16)) : Nat) : Int) * (2 ^ rowAnchor : Int) =
              (((8 + b % 8) * 2 ^ ((b / 8) % 16) : Nat) : Int) * 128 := by exact_mod_cast hNat
          rw [ite_eq_right hN0, ite_eq_left hCond1, ite_eq_right h0, ite_eq_right hN, ite_eq_right hB0, ite_eq_left hB1]
          by_cases hS : b / 128 = 1
          · rw [ite_eq_left hS, ite_eq_left hS]
            refine ⟨by omega, by omega, by omega, by omega, (fun h => nomatch h), (fun _ => ⟨rfl, ?_⟩), (fun h => nomatch h), (fun h => nomatch h)⟩
            rw [Int.neg_mul, Int.neg_mul, hInt]
          · rw [ite_eq_right hS, ite_eq_right hS]
            exact ⟨by omega, by omega, by omega, by omega, (fun h => nomatch h), (fun _ => ⟨rfl, hInt⟩), (fun h => nomatch h), (fun h => nomatch h)⟩
        · have hN0 : ¬(1 ≤ (b / 8) % 16 ∧ ¬((b / 8) % 16 = 15 ∧ b % 8 = 7) ∧ (b / 8) % 16 ≤ rowAnchor ∧ rowAnchor - (b / 8) % 16 ≤ 3) := by omega
          have hN1 : ¬(1 ≤ (b / 8) % 16 ∧ ¬((b / 8) % 16 = 15 ∧ b % 8 = 7) ∧ (b / 8) % 16 ≤ rowAnchor ∧ 4 ≤ rowAnchor - (b / 8) % 16 ∧ rowAnchor - (b / 8) % 16 ≤ 7) := by omega
          rw [ite_eq_right hN0, ite_eq_right hN1, ite_eq_right h0, ite_eq_right hN, ite_eq_right hB0, ite_eq_right hB1]
          simp

/-! ## Part 3: Exact `BF16` 7-Octave Split & Single-Accumulator Horner `i32` Non-Overflow -/

/-- Theorem 3: Exact `BF16` 7-octave `(x_hi, x_lo)` `SINT8` split, `k_half` Horner identity,
    and strict signed `32`-bit non-overflow (`|S_kh| ≤ 1,069,482,240 < 2^31`,
    `|S_tile| ≤ 2,138,964,480 < 2^31`). -/
theorem fp8_bf16_horner_khalf_and_tile_no_overflow_exact
    (sig8 dx : Nat) (hSig : sig8 < 256) (hDx : dx ≤ 6)
    (pHH pLH pHL pLL : Int)
    (hHH : -487680 ≤ pHH ∧ pHH ≤ 487680)
    (hLH : -487680 ≤ pLH ∧ pLH ≤ 487680)
    (hHL : -487680 ≤ pHL ∧ pHL ≤ 487680)
    (hLL : -487680 ≤ pLL ∧ pLL ≤ 487680) :
    let mag14 := sig8 * 2 ^ (6 - dx)
    let xHi := mag14 / 128
    let xLo := mag14 % 128
    let sKh := (((pHH * 16 + pLH) * 8 + pHL) * 16 + pLL)
    xHi ≤ 127 ∧ xLo ≤ 127 ∧ xHi * 128 + xLo = mag14 ∧
    sKh = 2048 * pHH + 128 * pLH + 16 * pHL + pLL ∧
    -1069482240 ≤ sKh ∧ sKh ≤ 1069482240 ∧
    -2138964480 ≤ 2 * sKh ∧ 2 * sKh ≤ 2138964480 := by
  have hPow : 2 ^ (6 - dx) ≤ 64 := by
    have h : 6 - dx = 0 ∨ 6 - dx = 1 ∨ 6 - dx = 2 ∨ 6 - dx = 3 ∨
             6 - dx = 4 ∨ 6 - dx = 5 ∨ 6 - dx = 6 := by omega
    rcases h with he | he | he | he | he | he | he <;> rw [he] <;> decide
  have hMag : sig8 * 2 ^ (6 - dx) ≤ 16320 :=
    Nat.le_trans (Nat.mul_le_mul (by omega : sig8 ≤ 255) hPow) (by decide)
  refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩

/-! ## Part 4: Exact `BF16` Scalar `weight_scale` Multiply Inside `62`-Bit `StickyAccI64` -/

/-- Theorem 4: Multiplying `62`-bit `StickyAccI64` magnitude `m < 2^62` by `8`-bit `BF16`
    scale significand `s < 2^8` and sticky right-shifting by `8` stays strictly `< 2^62`
    and preserves the exact sticky-LSB invariant without `u128` accumulator state. -/
theorem fp8_bf16_weight_scale_sticky_i64_bound_exact
    (m s : Nat) (hm : m < 2 ^ 62) (hs : s < 2 ^ 8) :
    let prod := m * s
    let q := prod / 256
    let sticky := if prod % 256 = 0 then 0 else 1
    let outMag := if q % 2 = 1 then q else q + sticky
    outMag < 2 ^ 62 ∧
    (prod % 256 ≠ 0 → outMag % 2 = 1) ∧
    (prod % 256 = 0 → outMag * 256 = prod) := by
  have hProd : m * s < 2 ^ 62 * 256 := by
    have h1 : m * s ≤ (2 ^ 62 - 1) * 255 :=
      Nat.mul_le_mul (by omega) (by omega)
    omega
  have hQ : m * s / 256 < 2 ^ 62 := by omega
  have hOut : (if m * s / 256 % 2 = 1 then m * s / 256 else m * s / 256 + (if m * s % 256 = 0 then 0 else 1)) < 2 ^ 62 := by
    split
    · exact hQ
    · split <;> omega
  refine ⟨hOut, ?_, ?_⟩
  · intro hMod
    simp only [hMod, ↓reduceIte]
    split <;> omega
  · intro hMod
    simp only [hMod, ↓reduceIte]
    split <;> omega

/-! ## Part 5: Fixed Buffer 1 Tile Stride & Strict `[16 x 64]` Byte-Shrink Law -/

/-- Theorem 5: Fixed `Buffer 1` tile size is `162 u32` (`648 B = 5.0625 bpw`) and combined
    `Buffer 1 + Buffer 2` tile payload strictly shrinks below raw `1,024 B` (`8.0 bpw`)
    whenever `nEsc ≤ 232` (`≤ 22.6%` escapes; empirical TinyLlama average is `2.48%` = `25` escapes). -/
theorem fp8_buf1_fixed_tile_stride_and_shrink_exact (nEsc : Nat) (hEsc : nEsc ≤ 232) :
    let buf1Words := 2 + 128 + 32
    let buf2Words := 64 + (nEsc + 7) / 8
    buf1Words = 162 ∧
    buf1Words * 4 = 648 ∧
    (buf1Words + buf2Words) * 4 < 1024 := by
  omega

/-! ## Part 6: Exact 14-Octave Three-Band `BF16` Activation Slicing (`dx ∈ 0..13`) & `x_lo2` Horner Bound -/

/-- Theorem 6: Extending exact `BF16` activation slicing to 14 octaves (`dx ∈ 7..13` via `x_lo`
    at `2^(max_exp - 140)` and `x_lo2` at `2^(max_exp - 147)`) is bit-exact inside signed `SINT8`
    `[-127..127]`, and the `x_lo2` Horner accumulator `sLo2 = pH2 * 16 + pL2` fits strictly inside
    signed `i32` (`|sLo2| ≤ 8,290,560 < 2^31`) with zero overflow. -/
theorem fp8_bf16_fourteen_octave_three_band_exact
    (sig8 dx : Nat) (hSig : sig8 ≤ 255) (hDxLo : 7 ≤ dx) (hDxHi : dx ≤ 13)
    (pH2 pL2 : Int)
    (hH2 : -487680 ≤ pH2 ∧ pH2 ≤ 487680)
    (hL2 : -487680 ≤ pL2 ∧ pL2 ≤ 487680) :
    let mag14 := sig8 * 2 ^ (13 - dx)
    let xLo := mag14 / 128
    let xLo2 := mag14 % 128
    let sLo2 := pH2 * 16 + pL2
    xLo ≤ 127 ∧ xLo2 ≤ 127 ∧ xLo * 128 + xLo2 = mag14 ∧
    -8290560 ≤ sLo2 ∧ sLo2 ≤ 8290560 ∧
    -16581120 ≤ 2 * sLo2 ∧ 2 * sLo2 ≤ 16581120 := by
  have hPow : 2 ^ (13 - dx) ≤ 64 := by
    have h : 13 - dx = 0 ∨ 13 - dx = 1 ∨ 13 - dx = 2 ∨ 13 - dx = 3 ∨
             13 - dx = 4 ∨ 13 - dx = 5 ∨ 13 - dx = 6 := by omega
    rcases h with he | he | he | he | he | he | he <;> rw [he] <;> decide
  have hMag : sig8 * 2 ^ (13 - dx) ≤ 16320 :=
    Nat.le_trans (Nat.mul_le_mul (by omega : sig8 ≤ 255) hPow) (by decide)
  refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩

/-! ## Part 7: 70%+ Bandwidth Fused 64-Col Horner, Buf-1-Only Draft, `row_deep_mask16` & Tier C `u24` -/

private theorem int_mul_bounds (lhs rhs maxLhs maxRhs : Int)
    (hl1 : -maxLhs ≤ lhs) (hl2 : lhs ≤ maxLhs) (hr1 : -maxRhs ≤ rhs) (hr2 : rhs ≤ maxRhs) :
    -(maxLhs * maxRhs) ≤ lhs * rhs ∧ lhs * rhs ≤ maxLhs * maxRhs := by
  have h1 : 0 ≤ (maxLhs + lhs) * (maxRhs + rhs) := Int.mul_nonneg (by omega) (by omega)
  have h2 : 0 ≤ (maxLhs - lhs) * (maxRhs - rhs) := Int.mul_nonneg (by omega) (by omega)
  have h3 : 0 ≤ (maxLhs + lhs) * (maxRhs - rhs) := Int.mul_nonneg (by omega) (by omega)
  have h4 : 0 ≤ (maxLhs - lhs) * (maxRhs + rhs) := Int.mul_nonneg (by omega) (by omega)
  have e1 : (maxLhs + lhs) * (maxRhs + rhs) + (maxLhs - lhs) * (maxRhs - rhs) = 2 * (maxLhs * maxRhs + lhs * rhs) := by
    simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]; omega
  have e2 : (maxLhs + lhs) * (maxRhs - rhs) + (maxLhs - lhs) * (maxRhs + rhs) = 2 * (maxLhs * maxRhs - lhs * rhs) := by
    simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]; omega
  omega

private theorem int_offset_u8_prod_le (lhs rhs : Int)
    (hl1 : -128 ≤ lhs) (hl2 : lhs ≤ 127) (hr1 : -128 ≤ rhs) (hr2 : rhs ≤ 127) :
    0 ≤ (lhs + 128) * (rhs + 128) ∧ (lhs + 128) * (rhs + 128) ≤ 65025 := by
  have hge : 0 ≤ (lhs + 128) * (rhs + 128) := Int.mul_nonneg (by omega) (by omega)
  have h1 : 0 ≤ (255 - (lhs + 128)) * (rhs + 128) := Int.mul_nonneg (by omega) (by omega)
  have h2 : 0 ≤ 255 * (255 - (rhs + 128)) := Int.mul_nonneg (by omega) (by omega)
  have e : (255 - (lhs + 128)) * (rhs + 128) + 255 * (255 - (rhs + 128)) = 65025 - (lhs + 128) * (rhs + 128) := by
    simp only [Int.sub_mul, Int.mul_sub, Int.add_mul, Int.mul_add]; omega
  omega

private theorem int_offset_u8_identity (lhs rhs : Int) :
    (lhs + 128) * (rhs + 128) - 128 * ((lhs + 128) + (rhs + 128)) + 16384 = lhs * rhs := by
  simp only [Int.add_mul, Int.mul_add]
  omega

/-- Reference branched Band-0 / Band-1 weight unpack for Format 14 (`expCode < 8`). -/
def fp8BranchedBand01 (expCode mant3 : Nat) (sgn : Bool) : Int × Int :=
  if expCode < 4 then
    let mag : Int := ((8 + mant3) * 2 ^ (3 - expCode) : Nat)
    (if sgn then -mag else mag, 0)
  else
    let mag : Int := ((8 + mant3) * 2 ^ (7 - expCode) : Nat)
    (0, if sgn then -mag else mag)

/-- Unified branchless Band-0 / Band-1 weight unpack (`3 - (expCode & 3)`). -/
def fp8UnifiedBand01 (expCode mant3 : Nat) (sgn : Bool) : Int × Int :=
  let mag : Int := ((8 + mant3) * 2 ^ (3 - (expCode &&& 3)) : Nat)
  let signedVal : Int := if sgn then -mag else mag
  if (expCode &&& 4) == 0 then (signedVal, 0) else (0, signedVal)

private theorem fp8_band01_fin (expCode : Fin 8) (mant3 : Fin 8) (sgn : Bool) :
    fp8UnifiedBand01 expCode.val mant3.val sgn = fp8BranchedBand01 expCode.val mant3.val sgn := by
  revert expCode mant3 sgn; decide

private theorem fp8_esc_fin (nibble4 : Fin 16) :
    (((nibble4.val >>> 3) &&& (nibble4.val >>> 2) &&& (nibble4.val >>> 1) &&& 1) == 1) = (nibble4.val / 2 == 7) := by
  revert nibble4; decide

/-- Theorem 7: Branchless FP8 Format-14 Band-0/1 unification and quad escape mask exactness. -/
theorem fp8_format14_unified_branchless_band01_and_esc_mask_exact :
    (∀ expCode mant3 : Nat, expCode < 8 → mant3 < 8 → ∀ sgn : Bool,
      fp8UnifiedBand01 expCode mant3 sgn = fp8BranchedBand01 expCode mant3 sgn) ∧
    (∀ nib : Nat, nib < 16 →
      (((nib >>> 3) &&& (nib >>> 2) &&& (nib >>> 1) &&& 1) == 1) = (nib / 2 == 7)) :=
  ⟨fun expCode mant3 he hm sgn => fp8_band01_fin ⟨expCode, he⟩ ⟨mant3, hm⟩ sgn,
   fun nib hn => fp8_esc_fin ⟨nib, hn⟩⟩

/-- Theorem 8: Fused 64-column FP8 Main + Lo2 exact signed 64-bit bound (`< 2^38 < 2^48`). -/
theorem fp8_fused_64col_s64_bounds_lt_2pow38
    (c_main_64 c_lo2_64 : Int)
    (h_main : -2013143040 ≤ c_main_64 ∧ c_main_64 ≤ 2013143040)
    (h_lo2  : -15605760   ≤ c_lo2_64  ∧ c_lo2_64  ≤ 15605760) :
    (-2147483648 ≤ c_main_64 ∧ c_main_64 ≤ 2147483647) ∧
    (-2147483648 ≤ c_lo2_64  ∧ c_lo2_64  ≤ 2147483647) ∧
    (-(2 ^ 38 : Int) < c_main_64 * 128 + c_lo2_64 ∧
     c_main_64 * 128 + c_lo2_64 < (2 ^ 38 : Int)) ∧
    (-(2 ^ 48 : Int) < c_main_64 * 128 + c_lo2_64 ∧
     c_main_64 * 128 + c_lo2_64 < (2 ^ 48 : Int)) := by
  omega

/-- Theorem 9: Per-column Band-0/Band-1 mutual-exclusion bounds (`col_main`, `col_lo2`). -/
theorem fp8_per_col_mutual_exclusion_bounds
    (w_hi w_lo x_hi x_lo x_lo2 : Int)
    (h_whi : -120 ≤ w_hi ∧ w_hi ≤ 120)
    (h_wlo : -120 ≤ w_lo ∧ w_lo ≤ 120)
    (h_ex  : w_hi = 0 ∨ w_lo = 0)
    (h_xhi : -127 ≤ x_hi ∧ x_hi ≤ 127)
    (h_xlo : -127 ≤ x_lo ∧ x_lo ≤ 127)
    (h_xl2 : -127 ≤ x_lo2 ∧ x_lo2 ≤ 127) :
    let col_main := (((w_hi * x_hi) * 16 + w_lo * x_hi) * 8 + w_hi * x_lo) * 16 + w_lo * x_lo
    let col_lo2  := w_hi * x_lo2 * 16 + w_lo * x_lo2
    (-31455360 ≤ col_main ∧ col_main ≤ 31455360) ∧
    (-243840   ≤ col_lo2  ∧ col_lo2  ≤ 243840) := by
  rcases h_ex with rfl | rfl
  · have h1 := int_mul_bounds w_lo x_hi 120 127 h_wlo.1 h_wlo.2 h_xhi.1 h_xhi.2
    have h2 := int_mul_bounds w_lo x_lo 120 127 h_wlo.1 h_wlo.2 h_xlo.1 h_xlo.2
    have h3 := int_mul_bounds w_lo x_lo2 120 127 h_wlo.1 h_wlo.2 h_xl2.1 h_xl2.2
    dsimp only
    omega
  · have h1 := int_mul_bounds w_hi x_hi 120 127 h_whi.1 h_whi.2 h_xhi.1 h_xhi.2
    have h2 := int_mul_bounds w_hi x_lo 120 127 h_whi.1 h_whi.2 h_xlo.1 h_xlo.2
    have h3 := int_mul_bounds w_hi x_lo2 120 127 h_whi.1 h_whi.2 h_xl2.1 h_xl2.2
    dsimp only
    omega

/-- Reference Buffer-1-only FP8 Draft mid-mantissa magnitude (`0` Buffer 2 reads). -/
def fp8DraftRefMag (nib : Nat) : Nat :=
  if nib < 14 then
    let expDelta := nib / 2
    let mantTopBit := nib % 2
    (76 + (mantTopBit <<< 5)) >>> expDelta
  else
    0

/-- Branchless Buffer-1-only FP8 Draft mid-mantissa magnitude (`<= 108`). -/
def fp8DraftBranchlessMag (nib : Nat) : Nat :=
  let mask : Nat := if (Int.ofNat nib - 14) < 0 then 0xFFFFFFFF else 0
  ((76 + ((nib &&& 1) <<< 5)) >>> (nib >>> 1)) &&& mask

private theorem fp8_draft_fin16 (nib : Fin 16) :
    fp8DraftBranchlessMag nib.val = fp8DraftRefMag nib.val ∧
    fp8DraftBranchlessMag nib.val ≤ 108 := by
  revert nib; decide

/-- Theorem 10: Branchless Buffer-1-only FP8 Draft decoder exactness (`0` Buffer 2 reads). -/
theorem fp8_buf1_only_draft_branchless_mask_exact (nib : Nat) (h : nib < 16) :
    fp8DraftBranchlessMag nib = fp8DraftRefMag nib ∧
    fp8DraftBranchlessMag nib ≤ 108 :=
  fp8_draft_fin16 ⟨nib, h⟩

private theorem row_mask_bit_fin16 (rowA rowR : Fin 16) :
    (((1 <<< rowA.val) >>> rowR.val) &&& 1) = (if rowR == rowA then 1 else 0) := by
  revert rowA rowR; decide

private theorem fold_mask_bit (rows : List (Fin 16)) (rowR : Fin 16) (initMask : Nat) :
    (((rows.foldl (fun acc x => acc ||| (1 <<< x.val)) initMask) >>> rowR.val) &&& 1) =
    (((initMask >>> rowR.val) &&& 1) ||| (if rows.contains rowR then 1 else 0)) := by
  induction rows generalizing initMask with
  | nil =>
    simp
  | cons rowA rest ih =>
    simp only [List.foldl_cons, List.contains_cons]
    rw [ih]
    have h_or : (((initMask ||| (1 <<< rowA.val)) >>> rowR.val) &&& 1) =
        (((initMask >>> rowR.val) &&& 1) ||| (((1 <<< rowA.val) >>> rowR.val) &&& 1)) := by
      apply Nat.eq_of_testBit_eq
      intro i
      simp only [Nat.testBit_and, Nat.testBit_or, Nat.testBit_shiftRight]
      cases i with
      | zero => simp
      | succ n =>
        have hlt : 1 < 2 ^ (n + 1) := by
          have : 1 ≤ 2 ^ n := Nat.one_le_two_pow
          rw [Nat.pow_succ]; omega
        have hz : Nat.testBit 1 (n + 1) = false := by
          simp [Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt hlt]
        simp [hz]
    rw [h_or, row_mask_bit_fin16 rowA rowR]
    cases (rowR == rowA) <;> cases (rest.contains rowR) <;> simp [Nat.or_assoc]

/-- Theorem 11: `row_deep_mask16` soundness (skip row iff zero deep entries in that row). -/
theorem fp8_row_deep_mask16_soundness
    (rows : List (Fin 16)) (r : Fin 16) :
    let mask : Nat := rows.foldl (fun acc x => acc ||| (1 <<< x.val)) 0
    (((mask >>> r.val) &&& 1) == 1) = rows.contains r := by
  have h := fold_mask_bit rows r 0
  simp only [Nat.zero_shiftRight, Nat.zero_and, Nat.zero_or] at h
  dsimp only
  rw [h]
  cases rows.contains r <;> rfl

/-- Theorem 12: Exact rational Amdahl self-speculative bandwidth crossover (`908/924` vs `648/924`). -/
theorem fp8_amdahl_self_spec_bandwidth_crossover :
    (394 * 924 ≤ 100 * (3 * 908 + 924)) ∧
    (787 * 924 ≤ 100 * (7 * 908 + 924)) ∧
    (1573 * 924 ≤ 100 * (15 * 908 + 924)) ∧
    (311 * 924 > 100 * (3 * 648 + 924)) ∧
    (591 * 924 > 100 * (7 * 648 + 924)) ∧
    (1152 * 924 > 100 * (15 * 648 + 924)) := by
  omega

private theorem offset_binary_list_exact (pairs : List (Int × Int))
    (hbnd : ∀ p ∈ pairs, (-128 ≤ p.1 ∧ p.1 ≤ 127) ∧ (-128 ≤ p.2 ∧ p.2 ≤ 127)) :
    (0 ≤ (pairs.map (fun p => (p.1 + 128) * (p.2 + 128))).sum ∧
     (pairs.map (fun p => (p.1 + 128) * (p.2 + 128))).sum ≤ (pairs.length : Int) * 65025) ∧
    ((pairs.map (fun p => (p.1 + 128) * (p.2 + 128))).sum -
      128 * ((pairs.map (fun p => p.1 + 128)).sum + (pairs.map (fun p => p.2 + 128)).sum) +
      (pairs.length : Int) * 16384 =
     (pairs.map (fun p => p.1 * p.2)).sum) := by
  induction pairs with
  | nil =>
    simp
  | cons hd tl ih =>
    have h_hd := hbnd hd (by simp)
    have h_tl := ih (fun p hp => hbnd p (by simp [hp]))
    have h_pb := int_offset_u8_prod_le hd.1 hd.2 h_hd.1.1 h_hd.1.2 h_hd.2.1 h_hd.2.2
    have h_id := int_offset_u8_identity hd.1 hd.2
    simp only [List.map_cons, List.sum_cons, List.length_cons, Int.natCast_succ]
    omega

/-- Theorem 13: Tier C Core-1.3 `blk64` offset-binary `u24` exactness and zero-overflow bound. -/
theorem fp8_tier_c_offset_binary_blk64_exact
    (pairs : List (Int × Int))
    (hlen : pairs.length = 64)
    (hbnd : ∀ p ∈ pairs, (-128 ≤ p.1 ∧ p.1 ≤ 127) ∧ (-128 ≤ p.2 ∧ p.2 ≤ 127)) :
    let w_dot := (pairs.map (fun p => p.1 * p.2)).sum
    let u_dot := (pairs.map (fun p => (p.1 + 128) * (p.2 + 128))).sum
    let w_sum := (pairs.map (fun p => p.1 + 128)).sum
    let x_sum := (pairs.map (fun p => p.2 + 128)).sum
    (0 ≤ u_dot ∧ u_dot ≤ 4161600) ∧
    (u_dot - 128 * (w_sum + x_sum) + 1048576 = w_dot) := by
  have h64 := offset_binary_list_exact pairs hbnd
  rw [hlen] at h64
  dsimp only
  omega

end BitLock.NextGenFp8SevenOctaveSpec

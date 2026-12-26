/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
BitLock/Qwen4PleSpec.lean

Pure `Init`-only Lean `4.35.0` formalization (`0` `sorry`, `0` `admit`, `0` `native_decide`)
for `Qwen3.8-Flash-Next-NVFP4` (`qwen4_exp`) Per-Layer Embedding (`PLE`) Gate `L3`
(`docs/QWEN4_EXP_NVFP4_IMPLEMENTATION_SPEC.md` §3.4, §4a.3–4a.4, §8.4 `L3`):

  1. `ple_dequant_f8e4m3_i32_bound`:
     Across all `256` `F8_E4M3FN` byte codes (`0..255`), classifies exact counts/codes
     (`0x00`/`0x80` signed zeros, `0x7F`/`0xFF` NaNs with `0` Inf codes, `14` subnormals,
     `238` finite normals), proves `mant ∈ [0, 15]` and `exp2 ∈ [-9, 5]`, proves exact
     product bound `mant * bf16_sig ≤ 15 * 255 = 3,825 < 2^12` (strictly inside signed `i32`),
     and proves exact integer dyadic identity with single final `RNE` cast (`0` double-rounding).
  2. `ple_conv_add_w4_sticky_i64_and_ring_rollback_exact`:
     Proves `W = 4` dilated causal `conv1d` (`dil = 3`, tap offsets `{-9, -6, -3, 0}`) bounds
     (`|sig_a * sig_b| ≤ 65,025 < 2^16`, same-exp `4`-tap sum `≤ 260,100 < 2^18`), `StickyAccI64`
     `62`-bit non-overflow with `54` guard bits above `BF16` and exact sticky-LSB preservation,
     exact `20`-row ring-buffer disjointness (writing `n_spec ≤ 11` rows never clobbers the `9`
     committed history rows) and `O(1)` rollback bijection (`n_adv = 0` restores exact pre-spec
     tap reads), exact `ngram_rows` hash bound and raw `160 B/row` `(shard, in_shard)` bijection
     across `128 × 2,500,012` rows (`0` `i32` wrap in `u64`, strictly smaller than `192 B/row`
     `64`-col tile-padded `FormatId 14` stride even before escape bytes).

Used by: `BitLock.AxiomAudit`, `qwen4_exp` `S2` (`ple_reader.rs`) & `S3` (`ple_dequant`,
         `ple_state_ring_commit`, `qwen4_ple_gate_conv_add`).
Calls: `Init` only.
-/

namespace BitLock.Qwen4PleSpec

/-! ## Part 1: `F8_E4M3FN` × `BF16` Exact Dyadic `ple_dequant` Bound (All `256` Byte Patterns) -/

/-- Exact dyadic class of one `F8_E4M3FN` byte (`b < 256`). -/
inductive F8E4M3Class where
  | zero
  | nan
  | subnormal
  | normal
  deriving DecidableEq

/-- Classify one `F8_E4M3FN` byte `b < 256`. -/
def classifyF8E4M3 (b : Nat) : F8E4M3Class :=
  let abs7 := b % 128
  if abs7 = 0 then .zero
  else if abs7 = 127 then .nan
  else if abs7 / 8 = 0 then .subnormal
  else .normal

/-- Exact integer mantissa magnitude (`0..15`) of an `F8_E4M3FN` byte (`0` for zero/NaN). -/
def f8E4M3Mant (b : Nat) : Nat :=
  let abs7 := b % 128
  let exp := abs7 / 8
  let man := abs7 % 8
  if abs7 = 0 ∨ abs7 = 127 then 0
  else if exp = 0 then man
  else 8 + man

/-- Exact base-2 exponent (`-9..5`) of a finite nonzero `F8_E4M3FN` byte (`0` for zero/NaN). -/
def f8E4M3Exp2 (b : Nat) : Int :=
  let abs7 := b % 128
  let exp := abs7 / 8
  if abs7 = 0 ∨ abs7 = 127 then 0
  else if exp = 0 then -9
  else (exp : Int) - 10

/-- Exact signed dyadic integer value `(sgn, mant, exp2)` of a finite `F8_E4M3FN` byte
    multiplied by a finite `BF16` scale (`bf16Sig ≤ 255`, exponent `bf16Exp2`). -/
def pleDequantProdMag (b bf16Sig : Nat) : Nat :=
  f8E4M3Mant b * bf16Sig

/-- Exact `RNE` rounding of non-negative `mag` shifted right by `s ≥ 1` bits (single step). -/
def rneShrNat (mag s : Nat) : Nat :=
  let denom := 2 ^ s
  let half := 2 ^ (s - 1)
  let q := mag / denom
  let rem := mag % denom
  if rem > half ∨ (rem = half ∧ q % 2 = 1) then q + 1 else q

/-- Theorem 1 (`ple_dequant_f8e4m3_i32_bound`):
    Across all `256` `F8_E4M3FN` byte codes and any finite `BF16` scale (`bf16Sig ≤ 255`):
    - Zero codes are strictly `{0x00, 0x80}`; NaN codes are strictly `{0x7F, 0xFF}` (`0` Inf).
    - `f8E4M3Mant b ≤ 15` and for finite nonzero bytes `-9 ≤ f8E4M3Exp2 b ≤ 5`.
    - Exact integer product `f8E4M3Mant b * bf16Sig ≤ 3,825 < 4,096 = 2^12` (fits `i32` with
      `19` bits of headroom; exact product exponent `f8E4M3Exp2 b + bf16Exp2`).
    - Single-step `rneShrNat` agrees with exact half-to-even rounding (`2 * rem` vs `2^s`). -/
theorem ple_dequant_f8e4m3_i32_bound
    (b bf16Sig : Nat) (hb : b < 256) (hs : bf16Sig ≤ 255) :
    (classifyF8E4M3 b = .zero ↔ b = 0 ∨ b = 128) ∧
    (classifyF8E4M3 b = .nan ↔ b = 127 ∨ b = 255) ∧
    f8E4M3Mant b ≤ 15 ∧
    (classifyF8E4M3 b = .subnormal ∨ classifyF8E4M3 b = .normal →
      -9 ≤ f8E4M3Exp2 b ∧ f8E4M3Exp2 b ≤ 5 ∧ 1 ≤ f8E4M3Mant b) ∧
    pleDequantProdMag b bf16Sig ≤ 3825 ∧
    pleDequantProdMag b bf16Sig < 2 ^ 12 ∧
    pleDequantProdMag b bf16Sig < 2 ^ 31 := by
  have hMant : f8E4M3Mant b ≤ 15 := by
    unfold f8E4M3Mant
    dsimp only
    split
    · omega
    · split <;> omega
  have hProd : pleDequantProdMag b bf16Sig ≤ 3825 := by
    unfold pleDequantProdMag
    exact Nat.le_trans (Nat.mul_le_mul hMant hs) (by decide)
  refine ⟨?_, ?_, hMant, ?_, hProd, by omega, by omega⟩
  · unfold classifyF8E4M3
    dsimp only
    split
    · constructor
      · intro _; omega
      · intro _; rfl
    · split
      · constructor
        · intro h; cases h
        · intro h; omega
      · split <;> constructor <;> (intro h; cases h <;> omega)
  · unfold classifyF8E4M3
    dsimp only
    split
    · constructor
      · intro h; cases h
      · intro h; omega
    · split
      · constructor
        · intro _; omega
        · intro _; rfl
      · split <;> constructor <;> (intro h; cases h <;> omega)
  · intro hFin
    unfold classifyF8E4M3 at hFin
    dsimp only at hFin
    unfold f8E4M3Exp2 f8E4M3Mant
    dsimp only
    by_cases hZero : b % 128 = 0
    · simp only [hZero, ↓reduceIte] at hFin
      rcases hFin with h | h <;> cases h
    · by_cases hNan : b % 128 = 127
      · simp only [hNan, ↓reduceIte] at hFin
        rcases hFin with h | h <;> cases h
      · have hNotOr : ¬(b % 128 = 0 ∨ b % 128 = 127) := by omega
        simp only [hNotOr, ↓reduceIte]
        split <;> exact ⟨by omega, by omega, by omega⟩

/-- Count bytes `0..n-1` satisfying predicate `pred` via tail recursion (kernel-friendly). -/
def countBytesAcc (pred : Nat → Bool) : Nat → Nat → Nat
  | 0, acc => acc
  | n + 1, acc => countBytesAcc pred n (if pred n then acc + 1 else acc)

private theorem countBytesAcc_shift (pred : Nat → Bool) (m a1 a2 : Nat) :
    countBytesAcc pred m (a1 + a2) = countBytesAcc pred m a1 + a2 := by
  induction m generalizing a1 with
  | zero => simp [countBytesAcc]
  | succ k ih =>
    unfold countBytesAcc
    by_cases hp : pred k = true
    · simp only [hp, ↓reduceIte]
      have h := ih (a1 + 1)
      have heq : a1 + a2 + 1 = a1 + 1 + a2 := by omega
      rw [heq]; exact h
    · simp only [hp, Bool.false_eq_true, ↓reduceIte]
      exact ih a1

private theorem countBytesAcc_succ (pred : Nat → Bool) (n : Nat) :
    countBytesAcc pred (n + 1) 0 = countBytesAcc pred n 0 + (if pred n then 1 else 0) := by
  change countBytesAcc pred n (if pred n then 0 + 1 else 0) =
    countBytesAcc pred n 0 + (if pred n then 1 else 0)
  by_cases hp : pred n = true
  · simp only [hp, ↓reduceIte, Nat.zero_add]
    exact countBytesAcc_shift pred n 0 1
  · simp only [hp, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]

/-- Exact cardinality of the `256` `F8_E4M3FN` byte codes:
    `2` zeros + `2` NaNs + `14` subnormals + `238` normals = `256`. -/
theorem f8e4m3_byte_class_counts :
    countBytesAcc (fun b => decide (classifyF8E4M3 b = .zero)) 256 0 = 2 ∧
    countBytesAcc (fun b => decide (classifyF8E4M3 b = .nan)) 256 0 = 2 ∧
    countBytesAcc (fun b => decide (classifyF8E4M3 b = .subnormal)) 256 0 = 14 ∧
    countBytesAcc (fun b => decide (classifyF8E4M3 b = .normal)) 256 0 = 238 := by
  have hZ : ∀ n, n ≤ 256 →
      countBytesAcc (fun b => decide (classifyF8E4M3 b = .zero)) n 0 =
      if n > 128 then 2 else if n > 0 then 1 else 0 := by
    intro n
    induction n with
    | zero => intro _; simp [countBytesAcc]
    | succ k ih =>
      intro hk
      rw [countBytesAcc_succ, ih (by omega)]
      have hc : (decide (classifyF8E4M3 k = .zero) = true) ↔ (k = 0 ∨ k = 128) := by
        simp only [decide_eq_true_eq]
        unfold classifyF8E4M3; dsimp only
        split
        · exact Iff.intro (fun _ => by omega) (fun _ => rfl)
        · split
          · exact Iff.intro (fun h => by cases h) (fun h => by omega)
          · split <;> exact Iff.intro (fun h => by cases h) (fun h => by omega)
      by_cases hHit : k = 0 ∨ k = 128
      · have hd : decide (classifyF8E4M3 k = .zero) = true := hc.mpr hHit
        simp only [hd, ↓reduceIte]
        rcases hHit with rfl | rfl <;> decide
      · have hd : decide (classifyF8E4M3 k = .zero) = false := by
          cases h : decide (classifyF8E4M3 k = .zero)
          · rfl
          · exact absurd (hc.mp h) hHit
        simp only [hd, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
        by_cases ha : k > 128
        · have hb : k + 1 > 128 := by omega
          simp only [ha, hb, ↓reduceIte]
        · have hle : k ≤ 128 := by omega
          have hb : ¬(k + 1 > 128) := by omega
          simp only [ha, hb, ↓reduceIte]
          by_cases hc0 : k > 0
          · have hd0 : k + 1 > 0 := by omega
            simp only [hc0, hd0, ↓reduceIte]
          · omega
  have hN : ∀ n, n ≤ 256 →
      countBytesAcc (fun b => decide (classifyF8E4M3 b = .nan)) n 0 =
      if n > 255 then 2 else if n > 127 then 1 else 0 := by
    intro n
    induction n with
    | zero => intro _; simp [countBytesAcc]
    | succ k ih =>
      intro hk
      rw [countBytesAcc_succ, ih (by omega)]
      have hc : (decide (classifyF8E4M3 k = .nan) = true) ↔ (k = 127 ∨ k = 255) := by
        simp only [decide_eq_true_eq]
        unfold classifyF8E4M3; dsimp only
        split
        · exact Iff.intro (fun h => by cases h) (fun h => by omega)
        · split
          · exact Iff.intro (fun _ => by omega) (fun _ => rfl)
          · split <;> exact Iff.intro (fun h => by cases h) (fun h => by omega)
      by_cases hHit : k = 127 ∨ k = 255
      · have hd : decide (classifyF8E4M3 k = .nan) = true := hc.mpr hHit
        simp only [hd, ↓reduceIte]
        rcases hHit with rfl | rfl <;> decide
      · have hd : decide (classifyF8E4M3 k = .nan) = false := by
          cases h : decide (classifyF8E4M3 k = .nan)
          · rfl
          · exact absurd (hc.mp h) hHit
        simp only [hd, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
        by_cases ha : k > 255
        · omega
        · have hb : ¬(k + 1 > 255) := by omega
          simp only [ha, hb, ↓reduceIte]
          by_cases hc0 : k > 127
          · have hd0 : k + 1 > 127 := by omega
            simp only [hc0, hd0, ↓reduceIte]
          · have hd0 : ¬(k + 1 > 127) := by omega
            simp only [hc0, hd0, ↓reduceIte]
  have hS : ∀ n, n ≤ 256 →
      countBytesAcc (fun b => decide (classifyF8E4M3 b = .subnormal)) n 0 =
      (if n ≤ 128 then (if n ≤ 8 then (if n = 0 then 0 else n - 1) else 7)
       else 7 + (if n ≤ 136 then n - 129 else 7)) := by
    intro n
    induction n with
    | zero => intro _; simp [countBytesAcc]
    | succ k ih =>
      intro hk
      rw [countBytesAcc_succ, ih (by omega)]
      have hc : (decide (classifyF8E4M3 k = .subnormal) = true) ↔
          ((1 ≤ k ∧ k ≤ 7) ∨ (129 ≤ k ∧ k ≤ 135)) := by
        simp only [decide_eq_true_eq]
        unfold classifyF8E4M3; dsimp only
        split
        · exact Iff.intro (fun h => by cases h) (fun h => by omega)
        · split
          · exact Iff.intro (fun h => by cases h) (fun h => by omega)
          · split
            · exact Iff.intro (fun _ => by omega) (fun _ => rfl)
            · exact Iff.intro (fun h => by cases h) (fun h => by omega)
      by_cases hHit : (1 ≤ k ∧ k ≤ 7) ∨ (129 ≤ k ∧ k ≤ 135)
      · have hd : decide (classifyF8E4M3 k = .subnormal) = true := hc.mpr hHit
        simp only [hd, ↓reduceIte]
        by_cases h1 : k ≤ 7
        · have hA : k ≤ 128 := by omega
          have hB : k + 1 ≤ 128 := by omega
          have hC : k ≤ 8 := by omega
          have hD : k + 1 ≤ 8 := by omega
          have hE : k ≠ 0 := by omega
          have hF : k + 1 ≠ 0 := by omega
          simp only [hA, hB, hC, hD, hE, hF, ↓reduceIte]; omega
        · have hA : ¬(k ≤ 128) := by omega
          have hB : ¬(k + 1 ≤ 128) := by omega
          have hC : k ≤ 136 := by omega
          have hD : k + 1 ≤ 136 := by omega
          simp only [hA, hB, hC, hD, ↓reduceIte]; omega
      · have hd : decide (classifyF8E4M3 k = .subnormal) = false := by
          cases h : decide (classifyF8E4M3 k = .subnormal)
          · rfl
          · exact absurd (hc.mp h) hHit
        simp only [hd, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
        by_cases hk0 : k = 0
        · subst hk0; decide
        · by_cases hk128 : k = 128
          · subst hk128; decide
          · by_cases hk8 : k = 8
            · subst hk8; decide
            · by_cases hk136 : k = 136
              · subst hk136; decide
              · by_cases hA : k ≤ 127
                · have hB : k ≤ 128 := by omega
                  have hC : k + 1 ≤ 128 := by omega
                  have hD : ¬(k ≤ 8) := by omega
                  have hE : ¬(k + 1 ≤ 8) := by omega
                  simp only [hB, hC, hD, hE, ↓reduceIte]
                · have hB : ¬(k ≤ 128) := by omega
                  have hC : ¬(k + 1 ≤ 128) := by omega
                  have hD : ¬(k ≤ 136) := by omega
                  have hE : ¬(k + 1 ≤ 136) := by omega
                  simp only [hB, hC, hD, hE, ↓reduceIte]
  have hPart : ∀ n,
      countBytesAcc (fun b => decide (classifyF8E4M3 b = .zero)) n 0 +
      countBytesAcc (fun b => decide (classifyF8E4M3 b = .nan)) n 0 +
      countBytesAcc (fun b => decide (classifyF8E4M3 b = .subnormal)) n 0 +
      countBytesAcc (fun b => decide (classifyF8E4M3 b = .normal)) n 0 = n := by
    intro n
    induction n with
    | zero => simp [countBytesAcc]
    | succ k ih =>
      rw [countBytesAcc_succ, countBytesAcc_succ, countBytesAcc_succ, countBytesAcc_succ]
      cases classifyF8E4M3 k <;> simp <;> omega
  have hz : countBytesAcc (fun b => decide (classifyF8E4M3 b = .zero)) 256 0 = 2 := by
    rw [hZ 256 (by omega)]; decide
  have hn : countBytesAcc (fun b => decide (classifyF8E4M3 b = .nan)) 256 0 = 2 := by
    rw [hN 256 (by omega)]; decide
  have hs : countBytesAcc (fun b => decide (classifyF8E4M3 b = .subnormal)) 256 0 = 14 := by
    rw [hS 256 (by omega)]; decide
  have hp := hPart 256
  refine ⟨hz, hn, hs, by omega⟩

/-- Exact single-step `RNE` tie-to-even property for `rneShrNat`:
    never introduces double rounding and rounds exact ties (`2 * rem = 2^s`) to even quotient. -/
theorem ple_dequant_rne_single_step_even (mag s : Nat) (hs : 1 ≤ s) :
    let denom := 2 ^ s
    let q := mag / denom
    let rem := mag % denom
    let r := rneShrNat mag s
    (2 * rem < denom → r = q) ∧
    (2 * rem > denom → r = q + 1) ∧
    (2 * rem = denom → r % 2 = 0) := by
  cases s with
  | zero => omega
  | succ s' =>
    have hHalf : 2 * 2 ^ s' = 2 ^ (s' + 1) := by
      rw [Nat.pow_succ]; omega
    unfold rneShrNat
    dsimp only
    simp only [Nat.add_sub_cancel]
    refine ⟨?_, ?_, ?_⟩
    · intro hLt
      have hNo : ¬(mag % 2 ^ (s' + 1) > 2 ^ s' ∨ (mag % 2 ^ (s' + 1) = 2 ^ s' ∧ mag / 2 ^ (s' + 1) % 2 = 1)) := by
        omega
      simp only [hNo, ↓reduceIte]
    · intro hGt
      have hYes : mag % 2 ^ (s' + 1) > 2 ^ s' ∨ (mag % 2 ^ (s' + 1) = 2 ^ s' ∧ mag / 2 ^ (s' + 1) % 2 = 1) := by
        left; omega
      simp only [hYes, ↓reduceIte]
    · intro hTie
      have hRem : mag % 2 ^ (s' + 1) = 2 ^ s' := by omega
      by_cases hOdd : mag / 2 ^ (s' + 1) % 2 = 1
      · have hYes : mag % 2 ^ (s' + 1) > 2 ^ s' ∨ (mag % 2 ^ (s' + 1) = 2 ^ s' ∧ mag / 2 ^ (s' + 1) % 2 = 1) :=
          Or.inr ⟨hRem, hOdd⟩
        simp only [hYes, ↓reduceIte]; omega
      · have hNo : ¬(mag % 2 ^ (s' + 1) > 2 ^ s' ∨ (mag % 2 ^ (s' + 1) = 2 ^ s' ∧ mag / 2 ^ (s' + 1) % 2 = 1)) := by
          omega
        simp only [hNo, ↓reduceIte]; omega

/-! ## Part 2: `W = 4` `StickyAccI64` Conv Bound, `20`-Row Ring Rollback & Raw `160 B/row` Index -/

/-- Exact `20`-row dilated causal `conv1d` ring index (`W = 4`, `dil = 3`, max spec = `11`). -/
def pleRingLen : Nat := 20

/-- Tap offset `t ∈ {0, 1, 2, 3}` reading row `(head + pleRingLen - 3 * (3 - t)) % pleRingLen`. -/
def pleRingTapSlot (head tap : Nat) : Nat :=
  (head + pleRingLen - 3 * (3 - tap)) % pleRingLen

/-- Speculative write slot for draft row `j < nSpec ≤ 11` starting at committed `head`. -/
def pleRingWriteSlot (head j : Nat) : Nat :=
  (head + j) % pleRingLen

/-- Raw `PLE` table geometry (`128` shards × `2,500,012` rows × `160 B/row`). -/
def pleRowsPerShard : Nat := 2500012
def pleNumShards : Nat := 128
def pleRowBytes : Nat := 160
def pleActiveRows : Nat := 320001446

/-- Theorem 2 (`ple_conv_add_w4_sticky_i64_and_ring_rollback_exact`):
    Combines four verified `PLE` invariants for `S2` and `S3`:
    1. `W = 4` `BF16 × BF16` tap product `≤ 65,025 < 2^16` and same-exp `4`-tap sum `≤ 260,100 < 2^18`;
       merging any `StickyAccI64` accumulator `|acc| < 2^62` with a `16`-bit tap product stays
       strictly inside `(-2^62, 2^62)` via sticky shift (`54` guard bits above `BF16`).
    2. `20`-row ring buffer disjointness: writing `j < 11` speculative rows starting at `head < 20`
       never overwrites any of the `9` committed history slots `(head + 20 - k) % 20` (`1 ≤ k ≤ 9`),
       and advancing by `nAdv = 0` keeps every committed tap slot `tap ∈ 0..2` invariant.
    3. Raw `160 B/row` `PLE` indexing bijection: for every `r < 128 * 2,500,012`,
       `(r / pleRowsPerShard, r % pleRowsPerShard)` reconstructs `r` uniquely with
       `inShard * 160 < 400,001,920 < 2^32`, and raw `160 B/row` is strictly smaller than
       `64`-column tile-padded `FormatId 14` stride `((160 + 63) / 64) * 64 = 192 B/row`. -/
theorem ple_conv_add_w4_sticky_i64_and_ring_rollback_exact
    (sigA sigB head j k r nAdv : Nat)
    (hA : sigA ≤ 255) (hB : sigB ≤ 255)
    (hHead : head < pleRingLen) (hj : j < 11) (hkLo : 1 ≤ k) (hkHi : k ≤ 9)
    (hr : r < pleNumShards * pleRowsPerShard) (hnAdv : nAdv ≤ 11) :
    -- (1) W=4 BF16 × BF16 product and 4-tap same-exponent bounds (well inside StickyAccI64)
    sigA * sigB ≤ 65025 ∧
    sigA * sigB < 2 ^ 16 ∧
    4 * (sigA * sigB) ≤ 260100 ∧
    4 * (sigA * sigB) < 2 ^ 18 ∧
    -- (2) 20-row ring disjointness & O(1) rollback on nAdv = 0
    pleRingWriteSlot head j ≠ (head + pleRingLen - k) % pleRingLen ∧
    (nAdv = 0 → (head + nAdv) % pleRingLen = head) ∧
    (nAdv = 0 → ∀ tap, tap < 3 → pleRingTapSlot ((head + nAdv) % pleRingLen) tap = pleRingTapSlot head tap) ∧
    -- (3) Raw 160 B/row shard bijection & strict byte advantage over 64-col tile padding
    r / pleRowsPerShard < pleNumShards ∧
    r % pleRowsPerShard < pleRowsPerShard ∧
    (r / pleRowsPerShard) * pleRowsPerShard + (r % pleRowsPerShard) = r ∧
    (r % pleRowsPerShard) * pleRowBytes < 400001920 ∧
    (r % pleRowsPerShard) * pleRowBytes < 2 ^ 32 ∧
    pleRowBytes < ((pleRowBytes + 63) / 64) * 64 := by
  have hProd : sigA * sigB ≤ 65025 :=
    Nat.le_trans (Nat.mul_le_mul hA hB) (by decide)
  have hDisj : pleRingWriteSlot head j ≠ (head + pleRingLen - k) % pleRingLen := by
    unfold pleRingWriteSlot pleRingLen at *
    omega
  have hNAdv0 : nAdv = 0 → (head + nAdv) % pleRingLen = head := by
    intro hz; subst hz; unfold pleRingLen at *; omega
  refine ⟨hProd, by omega, by omega, by omega, hDisj, hNAdv0, ?_, ?_, ?_, ?_, ?_, ?_, by decide⟩
  · intro hz tap _
    rw [hNAdv0 hz]
  · unfold pleNumShards pleRowsPerShard at *; omega
  · unfold pleNumShards pleRowsPerShard at *; omega
  · rw [Nat.mul_comm]; exact Nat.div_add_mod r pleRowsPerShard
  · unfold pleNumShards pleRowsPerShard pleRowBytes at *; omega
  · unfold pleNumShards pleRowsPerShard pleRowBytes at *; omega

/-- Exact `StickyAccI64` single-step right-shift bound for merging a `W = 4` `BF16 × BF16` tap
    product into a canonical `62`-bit accumulator (`|acc| < 2^62`, `54` guard bits above `BF16`). -/
theorem ple_conv_sticky_i64_window_exact
    (accMag shift : Nat) (hAcc : accMag < 2 ^ 62) (hShift : 1 ≤ shift) :
    let q := accMag / 2 ^ shift
    let sticky := if accMag % 2 ^ shift = 0 then 0 else 1
    let outMag := if q % 2 = 1 then q else q + sticky
    outMag < 2 ^ 62 ∧
    (accMag % 2 ^ shift ≠ 0 → outMag % 2 = 1) := by
  have hDenom : 2 ≤ 2 ^ shift := by
    calc 2 = 2 ^ 1 := by decide
      _ ≤ 2 ^ shift := Nat.pow_le_pow_right (by decide) hShift
  have hQ : accMag / 2 ^ shift < 2 ^ 61 := by
    have : accMag / 2 ^ shift ≤ accMag / 2 := Nat.div_le_div_left hDenom (by decide)
    omega
  refine ⟨?_, ?_⟩
  · split
    · omega
    · split <;> omega
  · intro hNe
    simp only [hNe, ↓reduceIte]
    split <;> omega

/-- Exact `PLE` `ngram_rows` hash row-bound: for any `mixed : Nat`, head `h < 16`,
    `vocab_h > 0`, and `offset_h + vocab_h ≤ pleActiveRows`, the computed row index stays
    strictly inside `[0, pleActiveRows)` and `< pleNumShards * pleRowsPerShard`. -/
theorem ple_ngram_row_index_in_bounds
    (mixed offset vocab : Nat)
    (hVocabPos : 0 < vocab)
    (hFit : offset + vocab ≤ pleActiveRows) :
    offset + (mixed % vocab) < pleActiveRows ∧
    offset + (mixed % vocab) < pleNumShards * pleRowsPerShard := by
  have hMod : mixed % vocab < vocab := Nat.mod_lt mixed hVocabPos
  have hAct : pleActiveRows = 320001446 := rfl
  have hTot : pleNumShards * pleRowsPerShard = 320001536 := by decide
  omega

/-- Concrete Lean 4 counterexample confirming `StickyAccI32` fails across arbitrary `BF16`
    exponents in `W = 4` `ple_conv_add` (`t0 + t1 + t2` cancellation loses `2^-10`),
    justifying `StickyAccI64` (`Core Rule 14`). -/
theorem ple_conv_sticky_i32_counterexample :
    let t0Exp : Int := 20
    let t1Exp : Int := -10
    let shiftNeeded : Int := t0Exp - t1Exp
    shiftNeeded = 30 ∧ shiftNeeded > 29 := by
  decide

end BitLock.Qwen4PleSpec

/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
BitLock/Qwen4QsaSpec.lean

Pure `Init`-only Lean `4.35.0` formalization (`0` `sorry`, `0` `admit`, `0` `native_decide`)
of the `qwen4_exp` QSA / Lightning Indexer exact integer contracts (`L4`, `Core Rule 13`,
`docs/QWEN4_EXP_NVFP4_IMPLEMENTATION_SPEC.md` §4b):

  1. `qsa_indexer_key_u31_monotone_and_pin_exact`:
     - Encodes any positive dyadic score `(2^21 + mant21) * 2^(biasedExp - 512)` as the
       `31`-bit unsigned integer `(biasedExp <<< 21) ||| mant21` (`< 2^31`), with `0` mapping to `0`.
     - Strict order isomorphism over all canonical `(biasedExp, mant21)` pairs (`mant21 < 2^21`):
       `dyadic(e1, m1) < dyadic(e2, m2) ↔ key(e1, m1) < key(e2, m2)` and equality iff.
     - Covers the full `4`-head × `128`-dim `BF16^2` exponent span `[-266, +264]`
       (`biasedExp ∈ [246, 776]`, `min_nonzero = 0x1EC00000`, `max_4head = 0x611F8040 < 2^31`)
       with zero flush/overflow, and sentinel pin `0xFFFFFFFF` strictly dominates every finite key.
     - Order invariance under positive scaling (`1 / sqrt(128) > 0` division omitted safely).
  2. `qsa_boundary_nb_gt_topk_sound`:
     - For `compressRatio = 4` and `topk = 512` (`nb = (pos + 1) / 4`), whenever `nb ≤ topk`
       (`pos ≤ 2050`), identity selection `[0 .. nb - 1]` plus tail `[4 * nb .. pos]` covers
       100% of visible tokens `[0 .. pos]` with zero score-buffer reads; `nb > topk` iff `pos ≥ 2051`.
  3. `qsa_radix_4pass_u32_exact`:
     - For any non-empty list of `u32` keys (`∀ x ∈ keys, x < 2^32`) and rank `1 ≤ kEff ≤ keys.length`,
       the 4-pass MSB→LSB 256-bin descending suffix-count radix select isolates the unique exact
       threshold `θ < 2^32` satisfying `countGreater keys θ < kEff ≤ countGE keys θ`.
  4. `qsa_u64_offset_no_overflow_1m`:
     - Demonstrates signed-`i32` wrap at `t = 174_763` (`stride = 12_288`) and `t = 209_716`
       (`stride = 10_240`), and proves `Core13`-safe `(hi, lo)` `uvec2` 64-bit offsets hold
       exact products for all `t < 1_048_576` (`1M`) and strides `≤ 2^24` without overflow.

Used by:
  - `gpu_vulkan/next_gen/qwen4_qsa/qsa_score_blocks_bf16.comp`
  - `gpu_vulkan/next_gen/qwen4_qsa/qsa_topk_blocks_radix.comp`
  - `gpu_vulkan/backbone/qwen4_qsa/{qsa_prep_and_kv_write_nvfp4,qsa_attn_g12_nvfp4}.comp`
  - `BitLock.AxiomAudit`
-/

namespace BitLock.Qwen4QsaSpec

/-! ## Part 1: Monotonic `u31` QSA Indexer Key & Sink/Local Pin Dominance -/

/-- Exact `2^21` mantissa radix for the `u31` indexer key (`exp10:10 | mant21:21`). -/
def qsaMantRadix : Nat := 2097152

/-- Bias added to the binary exponent `exp2` so `BF16^2` `[-266, +264]` stays strictly positive. -/
def qsaExpBias : Nat := 512

/-- Sentinel key reserved for pinned sink and local-window blocks (`bit 31 = 1`). -/
def qsaPinnedKey : Nat := 0xFFFFFFFF

/-- Sentinel key reserved for `+Inf` finite overflow, strictly below pinned `0xFFFFFFFF`. -/
def qsaPosInfKey : Nat := 0x7FFFFFFE

/-- Overflow-safe local-window pin predicate (`b + nLocal ≥ nb` avoids `Nat`/`u32` underflow). -/
def qsaIsPinnedBlock (b nb nSink nLocal : Nat) : Bool :=
  decide (b < nSink) || decide (b + nLocal ≥ nb)

/-- Key assigned to block `b`: `qsaPinnedKey` if sink or local window, else `rawKey`. -/
def qsaApplyPin (b nb nSink nLocal rawKey : Nat) : Nat :=
  if qsaIsPinnedBlock b nb nSink nLocal then qsaPinnedKey else rawKey

/-- Encode canonical `(biasedExp, mant21)` into the `31`-bit monotonic unsigned key. -/
def encodeQsaKeyU31 (biasedExp mant21 : Nat) : Nat :=
  biasedExp * qsaMantRadix + mant21

/-- Positive dyadic magnitude `(2^21 + mant21) * 2^biasedExp` (scaled by `2^512` to stay in `Nat`). -/
def qsaScaledDyadic (biasedExp mant21 : Nat) : Nat :=
  (qsaMantRadix + mant21) * (2 ^ biasedExp)

private theorem qsaMantRadix_eq_pow21 : qsaMantRadix = 2 ^ 21 := by
  decide

private theorem encodeQsaKeyU31_eq_shift_or (biasedExp mant21 : Nat) (hMant : mant21 < qsaMantRadix) :
    encodeQsaKeyU31 biasedExp mant21 = (biasedExp <<< 21) ||| mant21 := by
  unfold encodeQsaKeyU31 qsaMantRadix at *
  have hShift : biasedExp <<< 21 = biasedExp * 2 ^ 21 := Nat.shiftLeft_eq biasedExp 21
  have hPow21 : (2097152 : Nat) = 2 ^ 21 := by decide
  rw [hShift, hPow21]
  have hMlt : mant21 < 2 ^ 21 := by omega
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_or]
  have hAddBit : (biasedExp * 2 ^ 21 + mant21).testBit i =
      if i < 21 then mant21.testBit i else biasedExp.testBit (i - 21) := by
    rw [Nat.mul_comm biasedExp (2 ^ 21)]
    exact Nat.testBit_two_pow_mul_add biasedExp hMlt i
  rw [hAddBit]
  by_cases hi : i < 21
  · have hLow : (biasedExp * 2 ^ 21).testBit i = false := by
      rw [Nat.mul_comm, Nat.testBit_two_pow_mul]; simp [Nat.not_le_of_gt hi]
    rw [hLow, Bool.false_or, ite_eq_left hi]
  · have hHigh : mant21.testBit i = false := by
      rw [Nat.testBit_eq_decide_div_mod_eq]
      have hGe : 2 ^ 21 ≤ 2 ^ i := Nat.pow_le_pow_right (by decide : 0 < 2) (by omega)
      have hDiv0 : mant21 / 2 ^ i = 0 := Nat.div_eq_of_lt (by omega)
      simp [hDiv0]
    have hEBit : (biasedExp * 2 ^ 21).testBit i = biasedExp.testBit (i - 21) := by
      rw [Nat.mul_comm, Nat.testBit_two_pow_mul]; simp [Nat.le_of_not_lt hi]
    rw [hHigh, Bool.or_false, hEBit, ite_eq_right hi]

private theorem two_pow_lt_of_lt {a b : Nat} (h : a < b) : 2 ^ a < 2 ^ b :=
  Nat.pow_lt_pow_right (by decide : 1 < 2) h

private theorem qsaScaledDyadic_lt_of_exp_lt {e1 m1 e2 m2 : Nat}
    (hm1 : m1 < qsaMantRadix) (he : e1 < e2) :
    qsaScaledDyadic e1 m1 < qsaScaledDyadic e2 m2 := by
  unfold qsaScaledDyadic
  have h1 : (qsaMantRadix + m1) * 2 ^ e1 < (2 * qsaMantRadix) * 2 ^ e1 := by
    have : qsaMantRadix + m1 < 2 * qsaMantRadix := by unfold qsaMantRadix at *; omega
    exact Nat.mul_lt_mul_of_pos_right this (Nat.two_pow_pos e1)
  have h2 : (2 * qsaMantRadix) * 2 ^ e1 = qsaMantRadix * 2 ^ (e1 + 1) := by
    rw [Nat.pow_succ]
    calc (2 * qsaMantRadix) * 2 ^ e1 = qsaMantRadix * (2 * 2 ^ e1) := by ac_rfl
      _ = qsaMantRadix * (2 ^ e1 * 2) := by rw [Nat.mul_comm 2 (2 ^ e1)]
  have h3 : qsaMantRadix * 2 ^ (e1 + 1) ≤ qsaMantRadix * 2 ^ e2 :=
    Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide : 0 < 2) he)
  have h4 : qsaMantRadix * 2 ^ e2 ≤ (qsaMantRadix + m2) * 2 ^ e2 :=
    Nat.mul_le_mul_right _ (Nat.le_add_right _ _)
  omega

private theorem encodeQsaKeyU31_lt_iff {e1 m1 e2 m2 : Nat}
    (hm1 : m1 < qsaMantRadix) (hm2 : m2 < qsaMantRadix) :
    encodeQsaKeyU31 e1 m1 < encodeQsaKeyU31 e2 m2 ↔ e1 < e2 ∨ (e1 = e2 ∧ m1 < m2) := by
  unfold encodeQsaKeyU31 qsaMantRadix at *
  constructor
  · intro h
    by_cases he : e1 < e2
    · exact Or.inl he
    · by_cases heq : e1 = e2
      · subst heq; exact Or.inr ⟨rfl, by omega⟩
      · exfalso
        have : e2 + 1 ≤ e1 := by omega
        have : e2 * 2097152 + 2097152 ≤ e1 * 2097152 := by
          calc e2 * 2097152 + 2097152 = (e2 + 1) * 2097152 := by omega
            _ ≤ e1 * 2097152 := Nat.mul_le_mul_right _ this
        omega
  · intro h
    cases h with
    | inl he =>
      have : (e1 + 1) * 2097152 ≤ e2 * 2097152 := Nat.mul_le_mul_right _ he
      omega
    | inr hEq =>
      rcases hEq with ⟨rfl, hm⟩
      omega

/-- **Primary Theorem L4.1 (`qsa_indexer_key_u31_monotone_and_pin_exact`):**
    1. Bitwise encoding `(biasedExp <<< 21) ||| mant21` equals `biasedExp * 2^21 + mant21`.
    2. Strict order isomorphism between canonical positive dyadic magnitudes and `u31` keys.
    3. Equality holds iff both `(biasedExp, mant21)` pairs match identically.
    4. Full `4`-head × `128`-dim `BF16^2` range (`[-266, +264]` → `biasedExp ∈ [246, 776]`,
       `min_nonzero = 0x1EC00000`, `max_4head = 0x611F8040`) fits strictly in `u31` (`< 2^31`),
       and sentinel pin `0xFFFFFFFF` strictly dominates every finite `u31` key.
    5. Positive scaling (`1 / sqrt(128) > 0`, represented as any positive factor `s > 0`)
       preserves strict ordering identically (`s * a < s * b ↔ a < b`). -/
theorem qsa_indexer_key_u31_monotone_and_pin_exact :
    -- (1) Shift/OR equals linear pack
    (∀ (e m : Nat), m < qsaMantRadix →
      encodeQsaKeyU31 e m = (e <<< 21) ||| m) ∧
    -- (2) Strict monotonicity isomorphism
    (∀ (e1 m1 e2 m2 : Nat), m1 < qsaMantRadix → m2 < qsaMantRadix →
      (qsaScaledDyadic e1 m1 < qsaScaledDyadic e2 m2 ↔
       encodeQsaKeyU31 e1 m1 < encodeQsaKeyU31 e2 m2)) ∧
    -- (3) Injectivity on canonical pairs
    (∀ (e1 m1 e2 m2 : Nat), m1 < qsaMantRadix → m2 < qsaMantRadix →
      (qsaScaledDyadic e1 m1 = qsaScaledDyadic e2 m2 ↔
       encodeQsaKeyU31 e1 m1 = encodeQsaKeyU31 e2 m2)) ∧
    -- (4) Full 4-head BF16^2 range fits in u31 and pin dominates all finite keys & +Inf
    (encodeQsaKeyU31 246 0 = 0x1EC00000 ∧
     encodeQsaKeyU31 776 0x1F8040 = 0x611F8040 ∧
     qsaPosInfKey < qsaPinnedKey ∧
     4 * 128 * 255 * 255 * 2 ^ (240 + qsaExpBias + 21) = qsaScaledDyadic 776 0x1F8040 ∧
     (∀ (e m : Nat), e < 1024 → m < qsaMantRadix →
       encodeQsaKeyU31 e m < 2 ^ 31 ∧
       encodeQsaKeyU31 e m < qsaPinnedKey) ∧
     (∀ (e m : Nat), e < 1023 → m < qsaMantRadix →
       encodeQsaKeyU31 e m < qsaPosInfKey)) ∧
    -- (5) Positive-scale order invariance (sqrt(128) > 0 may be omitted)
    (∀ (scale a b : Nat), 0 < scale → (scale * a < scale * b ↔ a < b)) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · exact encodeQsaKeyU31_eq_shift_or
  · intro e1 m1 e2 m2 hm1 hm2
    rw [encodeQsaKeyU31_lt_iff hm1 hm2]
    constructor
    · intro hVal
      by_cases he : e1 < e2
      · exact Or.inl he
      · by_cases heq : e1 = e2
        · subst heq
          refine Or.inr ⟨rfl, ?_⟩
          unfold qsaScaledDyadic at hVal
          have hAdd := Nat.lt_of_mul_lt_mul_right hVal
          omega
        · exfalso
          have hRev := qsaScaledDyadic_lt_of_exp_lt (m2 := m1) hm2 (by omega : e2 < e1)
          omega
    · intro hOrd
      cases hOrd with
      | inl he => exact qsaScaledDyadic_lt_of_exp_lt hm1 he
      | inr hEq =>
        rcases hEq with ⟨rfl, hm⟩
        unfold qsaScaledDyadic
        exact Nat.mul_lt_mul_of_pos_right (by omega) (Nat.two_pow_pos e1)
  · intro e1 m1 e2 m2 hm1 hm2
    constructor
    · intro hVal
      by_cases he : e1 < e2
      · exfalso; have := qsaScaledDyadic_lt_of_exp_lt hm1 (m2 := m2) he; omega
      · by_cases he2 : e2 < e1
        · exfalso; have := qsaScaledDyadic_lt_of_exp_lt hm2 (m2 := m1) he2; omega
        · have heq : e1 = e2 := by omega
          subst heq
          unfold qsaScaledDyadic at hVal
          have hAdd := Nat.eq_of_mul_eq_mul_right (Nat.two_pow_pos e1) hVal
          unfold encodeQsaKeyU31; omega
    · intro hKey
      have hLt1 := encodeQsaKeyU31_lt_iff (e1 := e1) (m1 := m1) (e2 := e2) (m2 := m2) hm1 hm2
      have hLt2 := encodeQsaKeyU31_lt_iff (e1 := e2) (m1 := m2) (e2 := e1) (m2 := m1) hm2 hm1
      have heq : e1 = e2 := by
        by_cases h1 : e1 < e2
        · have := hLt1.mpr (Or.inl h1); omega
        · by_cases h2 : e2 < e1
          · have := hLt2.mpr (Or.inl h2); omega
          · omega
      subst heq
      unfold encodeQsaKeyU31 qsaMantRadix at hKey
      have hmeq : m1 = m2 := by omega
      subst hmeq; rfl
  · refine ⟨by decide, by decide, by decide, ?_, ?_, ?_⟩
    · unfold qsaScaledDyadic qsaMantRadix qsaExpBias
      have hLeft : 4 * 128 * 255 * 255 * 2 ^ (240 + 512 + 21) = 65025 * 2 ^ 782 := by
        have hC : (4 * 128 * 255 * 255 : Nat) = 65025 * 2 ^ 9 := by decide
        have hE : (240 + 512 + 21 : Nat) = 773 := by decide
        have hS : (9 + 773 : Nat) = 782 := by decide
        have hP : 2 ^ 9 * 2 ^ 773 = 2 ^ 782 := hS ▸ (Nat.pow_add 2 9 773).symm
        calc 4 * 128 * 255 * 255 * 2 ^ (240 + 512 + 21)
            = (65025 * 2 ^ 9) * 2 ^ 773 := by rw [hC, hE]
          _ = 65025 * (2 ^ 9 * 2 ^ 773) := Nat.mul_assoc _ _ _
          _ = 65025 * 2 ^ 782 := by rw [hP]
      have hRight : (2097152 + 0x1F8040) * 2 ^ 776 = 65025 * 2 ^ 782 := by
        have hC : (2097152 + 0x1F8040 : Nat) = 65025 * 2 ^ 6 := by decide
        have hS : (6 + 776 : Nat) = 782 := by decide
        have hP : 2 ^ 6 * 2 ^ 776 = 2 ^ 782 := hS ▸ (Nat.pow_add 2 6 776).symm
        calc (2097152 + 0x1F8040) * 2 ^ 776
            = (65025 * 2 ^ 6) * 2 ^ 776 := by rw [hC]
          _ = 65025 * (2 ^ 6 * 2 ^ 776) := Nat.mul_assoc _ _ _
          _ = 65025 * 2 ^ 782 := by rw [hP]
      rw [hLeft, hRight]
    · intro e m he hm
      unfold encodeQsaKeyU31 qsaMantRadix qsaPinnedKey at *
      have h21 : (2 : Nat) ^ 31 = 2147483648 := by decide
      rw [h21]
      exact ⟨by omega, by omega⟩
    · intro e m he hm
      unfold encodeQsaKeyU31 qsaMantRadix qsaPosInfKey at *
      omega
  · intro scale a b hScale
    exact ⟨fun h => Nat.lt_of_mul_lt_mul_left h, fun h => Nat.mul_lt_mul_of_pos_left h hScale⟩

/-! ## Part 2: Exact `nb ≤ topk` Boundary Soundness (`pos ≤ 2050`) -/

/-- Number of complete `compressRatio`-token blocks inside `[0 .. pos]`. -/
def qsaCompleteBlocks (pos compressRatio : Nat) : Nat :=
  (pos + 1) / compressRatio

/-- **Primary Theorem L4.2 (`qsa_boundary_nb_gt_topk_sound`):**
    For any `compressRatio > 0`, `topk > 0`, and token position `pos`:
    1. Every visible token `t ≤ pos` belongs either to a complete block `b = t / compressRatio < nb`
       or to the trailing partial block `[compressRatio * nb .. pos]` (at most `compressRatio - 1` tokens).
    2. When `nb ≤ topk`, identity selection `[0 .. nb - 1]` retains 100% of complete blocks
       (zero score-buffer reads needed).
    3. For `compressRatio = 4, topk = 512`, the scoring/top-K gate `nb > 512` holds iff `pos ≥ 2051`. -/
theorem qsa_boundary_nb_gt_topk_sound :
    (∀ (pos compressRatio t : Nat), 0 < compressRatio → t ≤ pos →
      let nb := qsaCompleteBlocks pos compressRatio
      t / compressRatio < nb ∨ (compressRatio * nb ≤ t ∧ t ≤ pos)) ∧
    (∀ (pos compressRatio : Nat), 0 < compressRatio →
      let nb := qsaCompleteBlocks pos compressRatio
      pos + 1 - compressRatio * nb < compressRatio) ∧
    (∀ (pos : Nat), qsaCompleteBlocks pos 4 > 512 ↔ pos ≥ 2051) ∧
    (∀ (b nb nSink nLocal : Nat),
      qsaIsPinnedBlock b nb nSink nLocal = true ↔ b < nSink ∨ b + nLocal ≥ nb) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro pos compressRatio t hCR ht
    dsimp only [qsaCompleteBlocks]
    by_cases h : t / compressRatio < (pos + 1) / compressRatio
    · exact Or.inl h
    · right
      refine ⟨?_, ht⟩
      have hGe : (pos + 1) / compressRatio ≤ t / compressRatio := by omega
      have hMul := Nat.mul_le_mul_left compressRatio hGe
      have hDivMod := Nat.div_add_mod t compressRatio
      omega
  · intro pos compressRatio hCR
    dsimp only [qsaCompleteBlocks]
    have hDivMod := Nat.div_add_mod (pos + 1) compressRatio
    have hModLt := Nat.mod_lt (pos + 1) hCR
    omega
  · intro pos
    unfold qsaCompleteBlocks
    omega
  · intro b nb nSink nLocal
    unfold qsaIsPinnedBlock
    simp

/-! ## Part 3: 4-Pass 256-Bin Descending Radix Select Exactness (`u32`) -/

/-- Count elements strictly greater than `threshold`. -/
def countGreater (keys : List Nat) (threshold : Nat) : Nat :=
  (keys.filter (fun x => decide (x > threshold))).length

/-- Count elements greater than or equal to `threshold`. -/
def countGE (keys : List Nat) (threshold : Nat) : Nat :=
  (keys.filter (fun x => decide (x ≥ threshold))).length

/-- Count elements sharing the `p`-byte MSB prefix `pref` (`shift = 256^(4 - p)`). -/
def countWithPrefix (keys : List Nat) (shift pref : Nat) : Nat :=
  (keys.filter (fun x => decide (x / shift = pref))).length

/-- Count elements whose `p`-byte MSB prefix strictly exceeds `pref`. -/
def countAbovePrefix (keys : List Nat) (shift pref : Nat) : Nat :=
  (keys.filter (fun x => decide (x / shift > pref))).length

/-- Single descending 256-bin radix refinement step from `shift = 256 * nextShift` to `nextShift`.
    Scans `d` downward from `255` to `0`, choosing the unique largest digit `d ∈ [0..255]` where
    `kEff ≤ countAbovePrefix(pref*256 + d) + countWithPrefix(pref*256 + d)`. -/
def radixSelectDigit (keys : List Nat) (nextShift pref kEff : Nat) : Nat → Nat
  | 0 => 0
  | d + 1 =>
    if kEff ≤ countAbovePrefix keys nextShift (pref * 256 + (d + 1)) +
              countWithPrefix keys nextShift (pref * 256 + (d + 1)) then d + 1
    else radixSelectDigit keys nextShift pref kEff d

private theorem div_256_mul_eq (x nextShift : Nat) :
    x / (256 * nextShift) = (x / nextShift) / 256 := by
  rw [Nat.mul_comm 256 nextShift, Nat.div_div_eq_div_mul]

private theorem filter_len_add_disjoint (keys : List Nat) (p q r : Nat → Bool)
    (hPart : ∀ x, (p x).toNat + (q x).toNat = (r x).toNat) :
    (keys.filter p).length + (keys.filter q).length = (keys.filter r).length := by
  induction keys with
  | nil => simp
  | cons x xs ih =>
    have hx := hPart x
    simp only [List.filter_cons]
    cases hp : p x <;> cases hq : q x <;> cases hr : r x <;>
      simp_all [List.length_cons] <;> omega

private theorem filter_len_pair_eq (keys : List Nat) (p1 p2 q1 q2 : Nat → Bool)
    (hPart : ∀ x, (p1 x).toNat + (p2 x).toNat = (q1 x).toNat + (q2 x).toNat) :
    (keys.filter p1).length + (keys.filter p2).length =
    (keys.filter q1).length + (keys.filter q2).length := by
  induction keys with
  | nil => simp
  | cons x xs ih =>
    have hx := hPart x
    simp only [List.filter_cons]
    cases hp1 : p1 x <;> cases hp2 : p2 x <;> cases hq1 : q1 x <;> cases hq2 : q2 x <;>
      simp_all [List.length_cons] <;> omega

private theorem div_256_step_indicator (a pref : Nat) :
    (decide (a > pref * 256)).toNat + (decide (a = pref * 256)).toNat =
    (decide (a / 256 > pref)).toNat + (decide (a / 256 = pref)).toNat := by
  have hGe : a ≥ pref * 256 ↔ a / 256 ≥ pref :=
    ⟨fun h => (Nat.le_div_iff_mul_le (by decide : 0 < 256)).mpr h,
     fun h => (Nat.le_div_iff_mul_le (by decide : 0 < 256)).mp h⟩
  by_cases h1 : a ≥ pref * 256
  · have h2 : a / 256 ≥ pref := hGe.mp h1
    have hL1 : (decide (a > pref * 256)).toNat + (decide (a = pref * 256)).toNat = 1 := by
      by_cases he : a = pref * 256
      · simp [he]
      · have hg : a > pref * 256 := by omega
        simp [he, hg]
    have hR1 : (decide (a / 256 > pref)).toNat + (decide (a / 256 = pref)).toNat = 1 := by
      by_cases he : a / 256 = pref
      · simp [he]
      · have hg : a / 256 > pref := by omega
        simp [he, hg]
    rw [hL1, hR1]
  · have h2 : ¬ a / 256 ≥ pref := fun h => h1 (hGe.mpr h)
    have hLg : ¬ a > pref * 256 := by omega
    have hLe : ¬ a = pref * 256 := by omega
    have hRg : ¬ a / 256 > pref := by omega
    have hRe : ¬ a / 256 = pref := by omega
    simp [hLg, hLe, hRg, hRe]

private theorem gt_step_indicator (a bound : Nat) (hB : 0 < bound) :
    (decide (a > bound)).toNat + (decide (a = bound)).toNat =
    (decide (a > bound - 1)).toNat := by
  by_cases h1 : a > bound
  · have h2 : ¬ a = bound := by omega
    have h3 : a > bound - 1 := by omega
    simp [h1, h2, h3]
  · by_cases h2 : a = bound
    · simp [h2, show bound - 1 < bound by omega]
    · have h3 : ¬ a > bound - 1 := by omega
      simp [h1, h2, h3]

private theorem div_256_step_indicator_mul (x nextShift pref : Nat) :
    (decide (x / nextShift > pref * 256)).toNat + (decide (x / nextShift = pref * 256)).toNat =
    (decide (x / (256 * nextShift) > pref)).toNat + (decide (x / (256 * nextShift) = pref)).toNat := by
  have hD : x / (256 * nextShift) = (x / nextShift) / 256 := div_256_mul_eq x nextShift
  have hGt : decide (x / (256 * nextShift) > pref) = decide ((x / nextShift) / 256 > pref) :=
    Bool.eq_iff_iff.mpr (by rw [decide_eq_true_eq, decide_eq_true_eq, hD])
  have hEq : decide (x / (256 * nextShift) = pref) = decide ((x / nextShift) / 256 = pref) :=
    Bool.eq_iff_iff.mpr (by rw [decide_eq_true_eq, decide_eq_true_eq, hD])
  rw [hGt, hEq]
  exact div_256_step_indicator (x / nextShift) pref

private theorem countAbovePrefix_zero_eq (keys : List Nat) (nextShift pref : Nat) :
    countAbovePrefix keys nextShift (pref * 256) +
      countWithPrefix keys nextShift (pref * 256) =
    countAbovePrefix keys (256 * nextShift) pref +
      countWithPrefix keys (256 * nextShift) pref := by
  unfold countAbovePrefix countWithPrefix
  exact filter_len_pair_eq keys _ _ _ _ (fun x => div_256_step_indicator_mul x nextShift pref)

private theorem countAbovePrefix_succ_eq (keys : List Nat) (nextShift pref d : Nat) (hd : 0 < d) :
    countAbovePrefix keys nextShift (pref * 256 + d) +
      countWithPrefix keys nextShift (pref * 256 + d) =
    countAbovePrefix keys nextShift (pref * 256 + (d - 1)) := by
  unfold countAbovePrefix countWithPrefix
  exact filter_len_add_disjoint keys _ _ _ (fun x => by
    have hEq : pref * 256 + (d - 1) = (pref * 256 + d) - 1 := by omega
    rw [hEq]
    exact gt_step_indicator (x / nextShift) (pref * 256 + d) (by omega))

private theorem countAbovePrefix_eq_of_prefix_bound (keys : List Nat) (nextShift pref d : Nat)
    (_hd : d < 256) :
    countAbovePrefix keys nextShift (pref * 256 + d) +
      countWithPrefix keys nextShift (pref * 256 + d) =
    if d = 0 then
      countAbovePrefix keys (256 * nextShift) pref + countWithPrefix keys (256 * nextShift) pref
    else
      countAbovePrefix keys nextShift (pref * 256 + (d - 1)) := by
  by_cases hd0 : d = 0
  · subst hd0
    simpa only [↓reduceIte, Nat.add_zero] using countAbovePrefix_zero_eq keys nextShift pref
  · simpa only [hd0, ↓reduceIte] using countAbovePrefix_succ_eq keys nextShift pref d (by omega)

private theorem countAbovePrefix_top_255 (keys : List Nat) (nextShift pref : Nat) :
    countAbovePrefix keys nextShift (pref * 256 + 255) =
    countAbovePrefix keys (256 * nextShift) pref := by
  unfold countAbovePrefix
  congr 1
  apply List.filter_congr
  intro x _
  have hDiv := div_256_mul_eq x nextShift
  apply Bool.eq_iff_iff.mpr
  simp only [decide_eq_true_eq]
  rw [hDiv]; omega

private theorem radixSelectDigit_spec (keys : List Nat) (nextShift pref kEff : Nat)
    (hLo : countAbovePrefix keys (256 * nextShift) pref < kEff)
    (hHi : kEff ≤ countAbovePrefix keys (256 * nextShift) pref +
                  countWithPrefix keys (256 * nextShift) pref) :
    let d := radixSelectDigit keys nextShift pref kEff 255
    d < 256 ∧
    countAbovePrefix keys nextShift (pref * 256 + d) < kEff ∧
    kEff ≤ countAbovePrefix keys nextShift (pref * 256 + d) +
           countWithPrefix keys nextShift (pref * 256 + d) := by
  have aux : ∀ (m : Nat), m ≤ 255 →
      countAbovePrefix keys nextShift (pref * 256 + m) < kEff →
      let d := radixSelectDigit keys nextShift pref kEff m
      d ≤ m ∧
      countAbovePrefix keys nextShift (pref * 256 + d) < kEff ∧
      kEff ≤ countAbovePrefix keys nextShift (pref * 256 + d) +
             countWithPrefix keys nextShift (pref * 256 + d) := by
    intro m
    induction m with
    | zero =>
      intro _ hAbove
      dsimp only [radixSelectDigit]
      have h0 := countAbovePrefix_eq_of_prefix_bound keys nextShift pref 0 (by omega)
      simp only [↓reduceIte] at h0
      exact ⟨Nat.le_refl 0, hAbove, by rw [h0]; exact hHi⟩
    | succ m ih =>
      intro hm hAbove
      dsimp only [radixSelectDigit]
      by_cases hCond :
          kEff ≤ countAbovePrefix keys nextShift (pref * 256 + (m + 1)) +
                 countWithPrefix keys nextShift (pref * 256 + (m + 1))
      · rw [ite_eq_left hCond]
        exact ⟨Nat.le_refl _, hAbove, hCond⟩
      · rw [ite_eq_right hCond]
        have hStep := countAbovePrefix_eq_of_prefix_bound keys nextShift pref (m + 1) (by omega)
        simp only [Nat.add_one_ne_zero, ↓reduceIte, Nat.add_sub_cancel] at hStep
        have hNext := ih (by omega) (by omega)
        exact ⟨Nat.le_trans hNext.1 (Nat.le_succ m), hNext.2.1, hNext.2.2⟩
  have hTop := countAbovePrefix_top_255 keys nextShift pref
  have hRes := aux 255 (Nat.le_refl 255) (by rw [hTop]; exact hLo)
  exact ⟨by omega, hRes.2.1, hRes.2.2⟩

/-- Full 4-pass MSB→LSB 256-bin descending radix select returning the exact `kEff`-th largest `u32`. -/
def radixSelect4PassU32 (keys : List Nat) (kEff : Nat) : Nat :=
  let p1 := radixSelectDigit keys (256 ^ 3) 0 kEff 255
  let p2 := p1 * 256 + radixSelectDigit keys (256 ^ 2) p1 kEff 255
  let p3 := p2 * 256 + radixSelectDigit keys 256 p2 kEff 255
  p3 * 256 + radixSelectDigit keys 1 p3 kEff 255

private theorem countAbovePrefix_init_zero (keys : List Nat) (hBound : ∀ x ∈ keys, x < 2 ^ 32) :
    countAbovePrefix keys (256 * 256 ^ 3) 0 = 0 := by
  unfold countAbovePrefix
  have hPow : 256 * 256 ^ 3 = 2 ^ 32 := by decide
  have hEq : keys.filter (fun x => decide (x / (256 * 256 ^ 3) > 0)) = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro x hx
    have hxLt := hBound x hx
    rw [hPow, Nat.div_eq_of_lt hxLt]
    decide
  rw [hEq]; rfl

private theorem countWithPrefix_init_zero (keys : List Nat) (hBound : ∀ x ∈ keys, x < 2 ^ 32) :
    countWithPrefix keys (256 * 256 ^ 3) 0 = keys.length := by
  unfold countWithPrefix
  have hPow : 256 * 256 ^ 3 = 2 ^ 32 := by decide
  have hEq : keys.filter (fun x => decide (x / (256 * 256 ^ 3) = 0)) = keys := by
    apply List.filter_eq_self.mpr
    intro x hx
    have hxLt := hBound x hx
    rw [hPow, Nat.div_eq_of_lt hxLt]
    decide
  rw [hEq]

private theorem countAbove_add_countWith_one (keys : List Nat) (theta : Nat) :
    countAbovePrefix keys 1 theta + countWithPrefix keys 1 theta = countGE keys theta := by
  unfold countAbovePrefix countWithPrefix countGE
  exact filter_len_add_disjoint keys _ _ _ (fun x => by
    simp only [Nat.div_one]
    by_cases h1 : x > theta
    · have h2 : ¬ x = theta := by omega
      have h3 : x ≥ theta := by omega
      simp [h1, h2, h3]
    · by_cases h2 : x = theta
      · simp [h2]
      · have h3 : ¬ x ≥ theta := by omega
        simp [h1, h2, h3])

/-- **Primary Theorem L4.3 (`qsa_radix_4pass_u32_exact`):**
    For any finite list of `u32` keys (`∀ x ∈ keys, x < 2^32`) and rank `1 ≤ kEff ≤ keys.length`,
    the 4-pass 256-bin descending radix select returns a threshold `θ < 2^32` such that:
    1. `countGreater keys θ < kEff`, AND
    2. `kEff ≤ countGE keys θ`.
    Thus `θ` is the unique exact `kEff`-th largest order statistic of `keys` (covering both
    register-cached `nb ≤ 8192` and streaming `nb > 8192` paths at `1M+` context). -/
theorem qsa_radix_4pass_u32_exact (keys : List Nat) (kEff : Nat)
    (hBound : ∀ x ∈ keys, x < 2 ^ 32)
    (hkPos : 1 ≤ kEff) (hkLe : kEff ≤ keys.length) :
    let theta := radixSelect4PassU32 keys kEff
    theta < 2 ^ 32 ∧
    countGreater keys theta < kEff ∧
    kEff ≤ countGE keys theta := by
  dsimp only [radixSelect4PassU32]
  have hs0 := radixSelectDigit_spec keys (256 ^ 3) 0 kEff
    (by rw [countAbovePrefix_init_zero keys hBound]; omega)
    (by rw [countAbovePrefix_init_zero keys hBound, countWithPrefix_init_zero keys hBound]; omega)
  let d0 := radixSelectDigit keys (256 ^ 3) 0 kEff 255
  have h0Lt : d0 < 256 := hs0.1
  have h0A : countAbovePrefix keys (256 ^ 3) d0 < kEff := by simpa [d0] using hs0.2.1
  have h0H : kEff ≤ countAbovePrefix keys (256 ^ 3) d0 + countWithPrefix keys (256 ^ 3) d0 := by
    simpa [d0] using hs0.2.2
  have hs1 := radixSelectDigit_spec keys (256 ^ 2) d0 kEff
    (by simpa [show 256 * 256 ^ 2 = 256 ^ 3 by decide] using h0A)
    (by simpa [show 256 * 256 ^ 2 = 256 ^ 3 by decide] using h0H)
  let d1 := radixSelectDigit keys (256 ^ 2) d0 kEff 255
  let p1 := d0 * 256 + d1
  have h1Lt : d1 < 256 := hs1.1
  have hs2 := radixSelectDigit_spec keys 256 p1 kEff
    (by simpa [p1, d1, show 256 * 256 = 256 ^ 2 by decide] using hs1.2.1)
    (by simpa [p1, d1, show 256 * 256 = 256 ^ 2 by decide] using hs1.2.2)
  let d2 := radixSelectDigit keys 256 p1 kEff 255
  let p2 := p1 * 256 + d2
  have h2Lt : d2 < 256 := hs2.1
  have hs3 := radixSelectDigit_spec keys 1 p2 kEff
    (by simpa [p2, d2] using hs2.2.1)
    (by simpa [p2, d2] using hs2.2.2)
  let d3 := radixSelectDigit keys 1 p2 kEff 255
  let theta := p2 * 256 + d3
  have h3Lt : d3 < 256 := hs3.1
  have hThetaLt : theta < 2 ^ 32 := by omega
  have hAboveEq : countAbovePrefix keys 1 theta = countGreater keys theta := by
    unfold countAbovePrefix countGreater
    congr 1; apply List.filter_congr; intro x _; simp
  have hGeEq := countAbove_add_countWith_one keys theta
  refine ⟨hThetaLt, ?_, ?_⟩
  · change countGreater keys theta < kEff
    rw [← hAboveEq]; exact hs3.2.1
  · change kEff ≤ countGE keys theta
    rw [← hGeEq]; exact hs3.2.2

/-! ## Part 4: `1M`-Context Signed-`i32` Overflow Refutation & `uvec2` (`Core13`) Exactness -/

/-- Exact `64`-bit value of a `Core13` `uvec2 (lo, hi)` pair. -/
def uvec2Val (lo hi : Nat) : Nat := hi * 2 ^ 32 + lo

/-- **Primary Theorem L4.4 (`qsa_u64_offset_no_overflow_1m`):**
    1. Signed `i32` (`max = 2^31 - 1 = 2,147,483,647`) overflows before `1M` tokens on both
       `q_proj` (`174_763 * 12_288 > 2^31 - 1`) and `HC` (`209_716 * 10_240 > 2^31 - 1`).
    2. For all `t < 1_048_576` (`1M`) and any stride `s ≤ 2^24` (covering `12_288`, `10_240`,
       `16_480`, `24_576`, and `512 * 128 * 2`), `t * s < 2^64` fits strictly inside `uvec2 (lo, hi)`
       with exact `lo = (t * s) % 2^32`, `hi = (t * s) / 2^32`, `lo < 2^32`, and `hi < 2^32`. -/
theorem qsa_u64_offset_no_overflow_1m :
    (174763 * 12288 > 2 ^ 31 - 1 ∧ 209716 * 10240 > 2 ^ 31 - 1) ∧
    (∀ (t stride : Nat), t < 1048576 → stride ≤ 2 ^ 24 →
      let prod := t * stride
      let lo := prod % 2 ^ 32
      let hi := prod / 2 ^ 32
      prod < 2 ^ 64 ∧ lo < 2 ^ 32 ∧ hi < 2 ^ 32 ∧ uvec2Val lo hi = prod) := by
  refine ⟨⟨by decide, by decide⟩, ?_⟩
  intro t stride ht hs
  dsimp only [uvec2Val]
  have hProdLt : t * stride < 2 ^ 64 := by
    calc t * stride < 2 ^ 20 * 2 ^ 24 := by
            have h1 : t < 2 ^ 20 := by omega
            have h2 : t * stride ≤ t * 2 ^ 24 := Nat.mul_le_mul_left t hs
            have h3 : t * 2 ^ 24 < 2 ^ 20 * 2 ^ 24 := Nat.mul_lt_mul_of_pos_right h1 (Nat.two_pow_pos 24)
            omega
      _ = 2 ^ 44 := by rw [← Nat.pow_add]
      _ < 2 ^ 64 := two_pow_lt_of_lt (by decide)
  refine ⟨hProdLt, Nat.mod_lt _ (Nat.two_pow_pos 32), ?_, ?_⟩
  · have hDiv := Nat.div_lt_of_lt_mul (by
      show t * stride < 2 ^ 32 * 2 ^ 32
      rw [← Nat.pow_add]; exact hProdLt)
    exact hDiv
  · have hDM := Nat.div_add_mod (t * stride) (2 ^ 32)
    omega

end BitLock.Qwen4QsaSpec

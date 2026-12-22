/-
SPDX-License-Identifier: Apache-2.0
LosslessSparseInt4/NextGenChainedPopcountAndBlockCauchySchwarz.lean
=============================================================================
Pure `Init`-only Lean `4.35.0` formal verification (`0` Mathlib, `0` `sorry`, `0` `native_decide`)
of our two crowning post-`baseline 4-tier prefix-scan BF16`/`32` lossless breakthroughs:

  1. **`bit_planar_chained_popcount_zero_mask_bijection_exact` (`Bit-Planar Chained-Popcount 12-Octave BF16` / `Bit-Planar Chained-Popcount 20-Octave BF16`):**
     - **Zero-Byte Bit-Planar Extension Mask:** Across all `2^64` bit-planar `(expPlane0, expPlane1)` `u32` pairs
       and all `32` lanes, `((expPlane0 &&& expPlane1) >>> lane) &&& 1#32 == 1#32` iff `expCode2 == 3#32` (`0` mask bytes on disk!).
     - **Kraft-Saturated `Bit-Planar Chained-Popcount 12-Octave BF16` (`{2, 2, 2, 3, 6..6}`) Lossless Bijection:**
       `3 * 2^(6-2) + 1 * 2^(6-3) + 8 * 2^(6-6) = 64 = 2^6` (`100%` Kraft saturation!), encoding
       `de ∈ {1, 2, 3}` in `0` tail bits (`10` bits/weight), `de = primaryEscapeDelta ∈ {0, 4}` in `1` tail bit
       (`submask = 0`, **`0` Tier-1 payload stream!** = `11` bits/weight), and `+0.0` + `secondaryEscapeDelta` +
       `de ∈ {5..10}` in `1 + 3 = 4` tail bits (`submask = 1`, `3`-bit `expExtension3` = `14` bits/weight),
       with exact round-trip `decode (encode raw16) = raw16` across `raw16 = 0` and all `11`-octave
       normal `BF16` weights (`0` Hillis-Steele prefix scans!).
     - **Chained `OpBitCount` Disjoint Rank-Split Bijection:**
       For any `sub : Nat → Bool`, `tier1Rank(r) = r - tier2Rank(r)` (`0` second popcount for Tier-1!) and
       `tier2Rank(r) = countTrue sub r` satisfy `countFalse r + countTrue r = r`, strict monotonicity
       on Tier-1 (`sub r = false`) and Tier-2 (`sub r = true`), and upper bounds `tier1Rank(r) < K0`, `tier2Rank(r) < K2`
       with `K0 + K2 = K1` (`0` collisions, `0` subgroup shuffles!).

  2. **`four_opudot_dyadic_block_cauchy_schwarz_funnel_exact` (`4`-`OpUDot` `G = 16` Sub-Block `ExactFunnel`):**
     - **Pure-Integer Lagrange-Identity Cauchy-Schwarz (`(dot n u v)^2 <= normSq n u * normSq n v`)**
       proved constructively over `Int` & `Nat`.
     - **`4`-`OpUDot` Dyadic Ceiling Bound & `SINT32` Non-Overflow:**
       When each of `G` sub-blocks (`G = 16`) satisfies `blockNormSq Kg (r g) <= (weightNormByte g * 2^weightNormShift)^2`
       and `blockNormSq Kg (x g) <= (actNormByte g * 2^actNormShift)^2` with `weightNormByte g, actNormByte g <= 255`, then
       `|totalBlockDot G Kg r x| <= (∑_{g < G} weightNormByte g * actNormByte g) * 2^(weightNormShift + actNormShift)`,
       `∑_{g < 16} weightNormByte g * actNormByte g <= 1,040,400 < 2^20 < 2^31` (`0` `i32`/`u32` overflow in `4` `OpUDot`s!),
       and `ExactFunnel` preserves the true greedy argmax with **`0` false negatives**.
     - **Universal Block-CS Tightness Over Global `1`-Scalar CS + `5x` Pruning Separation Witness:**
       `(∑_{g < G} rho_g * chi_g)^2 <= (∑_{g < G} rho_g^2) * (∑_{g < G} chi_g^2)`, plus an explicit
       `2`-block witness where Global-CS (`err = 100`) cannot prune a competitor row while Block-CS
       (`err = 20`, `5x` tighter) strictly prunes it!
-/

namespace LosslessSparseInt4.NextGenChainedPopcountAndBlockCauchySchwarz

/-! ## Part 1. `Bit-Planar Chained-Popcount 12-Octave BF16` Zero-Mask Bit-Planar & Chained `OpBitCount` Bijection -/

/-- Extract `2`-bit code `expCode2 ∈ {0..3}` at `lane < 32` from bit-planes `(expPlane0, expPlane1)`. -/
def extractBitPlanarExpCode2 (expPlane0 expPlane1 : BitVec 32) (lane : Fin 32) : BitVec 32 :=
  (((expPlane1 >>> lane.val) &&& 1#32) <<< 1) ||| ((expPlane0 >>> lane.val) &&& 1#32)

/-- Zero-storage hardware extension mask: `1` scalar `AND` instruction `expPlane0 &&& expPlane1`! -/
def deriveBitPlanarExtensionMask (expPlane0 expPlane1 : BitVec 32) : BitVec 32 :=
  expPlane0 &&& expPlane1

theorem bit_planar_extension_mask_iff_exp_code2_eq_3 (expPlane0 expPlane1 : BitVec 32) (lane : Fin 32) :
    (((deriveBitPlanarExtensionMask expPlane0 expPlane1 >>> lane.val) &&& 1#32) == 1#32) =
      (extractBitPlanarExpCode2 expPlane0 expPlane1 lane == 3#32) := by
  unfold deriveBitPlanarExtensionMask extractBitPlanarExpCode2
  have h1And : ∀ u : Nat, (1 &&& u) = u % 2 := fun u => by
    rw [Nat.and_comm, Nat.and_two_pow_sub_one_eq_mod u 1]
  have hAnd1 : ∀ u : Nat, (u &&& 1) = u % 2 := fun u =>
    Nat.and_two_pow_sub_one_eq_mod u 1
  have hBit : ∀ x : BitVec 32, ((x >>> lane.val) &&& 1#32).toNat =
      if x.toNat.testBit lane.val then 1 else 0 := by
    intro x
    rw [BitVec.toNat_and, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow,
        show (1#32 : BitVec 32).toNat = 1 from rfl, hAnd1,
        Nat.testBit, Nat.shiftRight_eq_div_pow, h1And]
    by_cases h : (x.toNat / 2 ^ lane.val) % 2 = 1
    · rw [h]; rfl
    · have h0 : (x.toNat / 2 ^ lane.val) % 2 = 0 := by omega
      rw [h0]; rfl
  have hAndTest : (expPlane0 &&& expPlane1).toNat.testBit lane.val =
      (expPlane0.toNat.testBit lane.val && expPlane1.toNat.testBit lane.val) := by
    rw [BitVec.toNat_and, Nat.testBit_and]
  have hL := hBit (expPlane0 &&& expPlane1)
  have h0 := hBit expPlane0
  have h1 := hBit expPlane1
  rw [hAndTest] at hL
  have hR : ((((expPlane1 >>> lane.val) &&& 1#32) <<< 1) ||| ((expPlane0 >>> lane.val) &&& 1#32)).toNat =
      ((if expPlane1.toNat.testBit lane.val then 1 else 0) * 2) |||
        (if expPlane0.toNat.testBit lane.val then 1 else 0) := by
    rw [BitVec.toNat_or, BitVec.toNat_shiftLeft, h0, h1, Nat.shiftLeft_eq]
    have hMod : ((if expPlane1.toNat.testBit lane.val then 1 else 0) * 2 ^ 1) % 2 ^ 32 =
        (if expPlane1.toNat.testBit lane.val then 1 else 0) * 2 := by
      cases expPlane1.toNat.testBit lane.val <;> rfl
    rw [hMod]
  have hBvEq : ∀ (x : BitVec 32) (k : Nat), k < 2 ^ 32 →
      (x == BitVec.ofNat 32 k) = (x.toNat == k) := by
    intro x k hk
    by_cases hEq : x.toNat = k
    · have hx : x = BitVec.ofNat 32 k := BitVec.eq_of_toNat_eq (by rw [hEq, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hk])
      rw [hEq, hx]; simp
    · have hxNe : x ≠ BitVec.ofNat 32 k := fun h => hEq (by rw [h, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hk])
      rw [beq_false_of_ne hxNe, beq_false_of_ne hEq]
  rw [hBvEq _ 1 (by decide), hBvEq _ 3 (by decide), hL, hR]
  cases expPlane0.toNat.testBit lane.val <;> cases expPlane1.toNat.testBit lane.val <;> rfl

/-- Count indices `i < n` where `sub i = true` (models `OpBitCount(submask & ((1 << n) - 1))`). -/
def countTrue (sub : Nat → Bool) : Nat → Nat
  | 0 => 0
  | n + 1 => countTrue sub n + (if sub n then 1 else 0)

/-- Count indices `i < n` where `sub i = false` (derived in hardware as `escapedRank - tier2Rank` with `0` extra popcounts!). -/
def countFalse (sub : Nat → Bool) : Nat → Nat
  | 0 => 0
  | n + 1 => countFalse sub n + (if sub n then 0 else 1)

theorem countFalse_add_countTrue_eq (sub : Nat → Bool) (n : Nat) :
    countFalse sub n + countTrue sub n = n ∧
    countFalse sub n = n - countTrue sub n := by
  have hSum : countFalse sub n + countTrue sub n = n := by
    induction n with
    | zero => rfl
    | succ m ih =>
      simp only [countFalse, countTrue]
      cases sub m <;> simp only [↓reduceIte, Bool.false_eq_true] <;> omega
  exact ⟨hSum, by omega⟩

theorem countTrue_mono {sub : Nat → Bool} {a b : Nat} (hLe : a ≤ b) :
    countTrue sub a ≤ countTrue sub b := by
  induction b with
  | zero =>
    have ha0 : a = 0 := by omega
    subst ha0; exact Nat.le_refl 0
  | succ m ih =>
    by_cases hEq : a = m + 1
    · subst hEq; exact Nat.le_refl _
    · have hSub := ih (by omega)
      simp only [countTrue]
      cases sub m <;> simp only [↓reduceIte, Bool.false_eq_true] <;> omega

theorem countFalse_mono {sub : Nat → Bool} {a b : Nat} (hLe : a ≤ b) :
    countFalse sub a ≤ countFalse sub b := by
  induction b with
  | zero =>
    have ha0 : a = 0 := by omega
    subst ha0; exact Nat.le_refl 0
  | succ m ih =>
    by_cases hEq : a = m + 1
    · subst hEq; exact Nat.le_refl _
    · have hSub := ih (by omega)
      simp only [countFalse]
      cases sub m <;> simp only [↓reduceIte, Bool.false_eq_true] <;> omega

theorem chained_rank_split_strict_mono_and_bounded (sub : Nat → Bool) (K1 : Nat) :
    countFalse sub K1 + countTrue sub K1 = K1 ∧
    (∀ r : Nat, r < K1 → sub r = false →
      r - countTrue sub r < countFalse sub K1 ∧
      ∀ r2 : Nat, r < r2 → r2 ≤ K1 → r - countTrue sub r < r2 - countTrue sub r2) ∧
    (∀ r : Nat, r < K1 → sub r = true →
      countTrue sub r < countTrue sub K1 ∧
      ∀ r2 : Nat, r < r2 → r2 ≤ K1 → countTrue sub r < countTrue sub r2) := by
  refine ⟨(countFalse_add_countTrue_eq sub K1).1, ?_, ?_⟩
  · intro r hr hFalse
    have hEqR := (countFalse_add_countTrue_eq sub r).2
    have hStep : countFalse sub (r + 1) = countFalse sub r + 1 := by
      simp only [countFalse, hFalse, Bool.false_eq_true, ↓reduceIte]
    have hLtK : countFalse sub r < countFalse sub K1 := by
      have hMono := countFalse_mono (sub := sub) (a := r + 1) (b := K1) (by omega)
      omega
    refine ⟨by omega, ?_⟩
    intro r2 hLt _hLe
    have hEqR2 := (countFalse_add_countTrue_eq sub r2).2
    have hMono2 := countFalse_mono (sub := sub) (a := r + 1) (b := r2) (by omega)
    omega
  · intro r hr hTrue
    have hStep : countTrue sub (r + 1) = countTrue sub r + 1 := by
      simp only [countTrue, hTrue, ↓reduceIte]
    have hMonoK := countTrue_mono (sub := sub) (a := r + 1) (b := K1) (by omega)
    refine ⟨by omega, ?_⟩
    intro r2 hLt _hLe
    have hMono2 := countTrue_mono (sub := sub) (a := r + 1) (b := r2) (by omega)
    omega

/-- Encoded lane tuple of `Bit-Planar Chained-Popcount 12-Octave BF16` (`{2, 2, 2, 3, 6..6}` Kraft-saturated codec, `0` Tier-1 stream!). -/
structure ChainedPopcount12LaneCode where
  signBit : Nat
  expCode2 : Nat
  mantissaTop3 : Nat
  mantissaLow4 : Nat
  submaskBit : Bool
  expExtension3 : Nat
  escapedToCsr : Bool
  deriving DecidableEq, Repr

/-- Check whether `raw16` is a normal `BF16` weight inside the `11`-octave `anchorExp` window (`0 <= anchorExp - exp8 <= 10`). -/
def chainedPopcount12InWindow (anchorExp raw16 : Nat) : Bool :=
  let exp8 := (raw16 / 128) % 256
  decide (1 ≤ exp8 ∧ exp8 ≤ 254 ∧ exp8 ≤ anchorExp ∧ anchorExp - exp8 ≤ 10)

/-- Encode one `16`-bit `BF16` lane in `Bit-Planar Chained-Popcount 12-Octave BF16` (`useDelta4AsPrimary = false -> primary = 0`, `useDelta4AsPrimary = true -> primary = 4`). -/
def encodeChainedPopcount12Lane (anchorExp : Nat) (useDelta4AsPrimary : Bool) (raw16 : Nat) : ChainedPopcount12LaneCode :=
  let primaryEscapeDelta  := if useDelta4AsPrimary then 4 else 0
  let secondaryEscapeDelta := if useDelta4AsPrimary then 0 else 4
  if raw16 == 0 then
    -- Exact IEEE +0.0 inline (`expCode2 = 3, submaskBit = true, expExtension3 = 0`)
    { signBit := 0, expCode2 := 3, mantissaTop3 := 0, mantissaLow4 := 0, submaskBit := true, expExtension3 := 0, escapedToCsr := false }
  else if chainedPopcount12InWindow anchorExp raw16 then
    let sgn   := (raw16 / 32768) % 2
    let exp8  := (raw16 / 128) % 256
    let mant7 := raw16 % 128
    let mantissaHigh3  := (mant7 / 16) % 8
    let mantissaLow4  := mant7 % 16
    let de    := anchorExp - exp8
    if 1 ≤ de ∧ de ≤ 3 then
      { signBit := sgn, expCode2 := de - 1, mantissaTop3 := mantissaHigh3, mantissaLow4 := mantissaLow4, submaskBit := false, expExtension3 := 0, escapedToCsr := false }
    else if de == primaryEscapeDelta then
      { signBit := sgn, expCode2 := 3, mantissaTop3 := mantissaHigh3, mantissaLow4 := mantissaLow4, submaskBit := false, expExtension3 := 0, escapedToCsr := false }
    else if de == secondaryEscapeDelta then
      { signBit := sgn, expCode2 := 3, mantissaTop3 := mantissaHigh3, mantissaLow4 := mantissaLow4, submaskBit := true, expExtension3 := 1, escapedToCsr := false }
    else
      -- de in 5..10 -> expExtension3 = de - 3 in 2..7
      { signBit := sgn, expCode2 := 3, mantissaTop3 := mantissaHigh3, mantissaLow4 := mantissaLow4, submaskBit := true, expExtension3 := de - 3, escapedToCsr := false }
  else
    -- Out-of-window / -0.0 / subnormal / NaN / Inf: inline +0.0 slot + Row-CSR sparse entry
    { signBit := 0, expCode2 := 3, mantissaTop3 := 0, mantissaLow4 := 0, submaskBit := true, expExtension3 := 0, escapedToCsr := true }

/-- Hardware branchless `Bit-Planar Chained-Popcount 12-Octave BF16` lane decoder (`0` Tier-1 stream, `2` `OpBitCount`s!). -/
def decodeChainedPopcount12Lane (anchorExp : Nat) (useDelta4AsPrimary : Bool) (c : ChainedPopcount12LaneCode) (csrVal : Nat) : Nat :=
  let primaryEscapeDelta  := if useDelta4AsPrimary then 4 else 0
  let secondaryEscapeDelta := if useDelta4AsPrimary then 0 else 4
  let sgn   := c.signBit % 2
  let m7    := (c.mantissaTop3 % 8) * 16 + (c.mantissaLow4 % 16)
  if c.expCode2 < 3 then
    let de := c.expCode2 + 1
    sgn * 32768 + (anchorExp - de) * 128 + m7
  else if !c.submaskBit then
    sgn * 32768 + (anchorExp - primaryEscapeDelta) * 128 + m7
  else if c.expExtension3 == 0 then
    if c.escapedToCsr then csrVal else 0
  else
    let de := if c.expExtension3 == 1 then secondaryEscapeDelta else c.expExtension3 + 3
    sgn * 32768 + (anchorExp - de) * 128 + m7

/-- **Primary Theorem 8 (`bit_planar_chained_popcount_zero_mask_bijection_exact`):**
    1. Exact Kraft saturation of `Bit-Planar Chained-Popcount 12-Octave BF16` (`3 * 2^4 + 1 * 2^3 + 8 * 2^0 = 64 = 2^6`) &
       `Bit-Planar Chained-Popcount 20-Octave BF16` (`3 * 2^5 + 2 * 2^3 + 16 * 2^0 = 128 = 2^7`),
    2. Zero-byte bit-planar `ext_mask = expPlane0 &&& expPlane1` equivalence across all `32` lanes and `2^64` word pairs,
    3. Chained `OpBitCount` rank-split disjointness (`tier1Rank = escapedRank - tier2Rank`, `K0 + K2 = K1`, strict monotonicity),
    4. `100%` bit-for-bit lossless `Bit-Planar Chained-Popcount 12-Octave BF16` round-trip across all `65,536` `16`-bit `BF16` patterns
       (`0 <= anchorExp <= 255`, `useDelta4AsPrimary ∈ {false, true}`). -/
theorem bit_planar_chained_popcount_zero_mask_bijection_exact :
    (3 * 2 ^ (6 - 2) + 1 * 2 ^ (6 - 3) + 8 * 2 ^ (6 - 6) = 2 ^ 6 ∧
     3 * 2 ^ (7 - 2) + 2 * 2 ^ (7 - 4) + 16 * 2 ^ (7 - 7) = 2 ^ 7) ∧
    (∀ (expPlane0 expPlane1 : BitVec 32) (lane : Fin 32),
      (((deriveBitPlanarExtensionMask expPlane0 expPlane1 >>> lane.val) &&& 1#32) == 1#32) =
        (extractBitPlanarExpCode2 expPlane0 expPlane1 lane == 3#32)) ∧
    (∀ (sub : Nat → Bool) (K1 : Nat),
      countFalse sub K1 + countTrue sub K1 = K1 ∧
      (∀ r : Nat, r < K1 → sub r = false →
        r - countTrue sub r < countFalse sub K1 ∧
        ∀ r2 : Nat, r < r2 → r2 ≤ K1 → r - countTrue sub r < r2 - countTrue sub r2) ∧
      (∀ r : Nat, r < K1 → sub r = true →
        countTrue sub r < countTrue sub K1 ∧
        ∀ r2 : Nat, r < r2 → r2 ≤ K1 → countTrue sub r < countTrue sub r2)) ∧
    (∀ (anchorExp : Nat) (useDelta4AsPrimary : Bool) (raw16 : Nat),
      anchorExp ≤ 255 → raw16 < 65536 →
      let c := encodeChainedPopcount12Lane anchorExp useDelta4AsPrimary raw16
      c.signBit < 2 ∧ c.expCode2 < 4 ∧ c.mantissaTop3 < 8 ∧ c.mantissaLow4 < 16 ∧ c.expExtension3 < 8 ∧
      (c.escapedToCsr = false ↔ (raw16 = 0 ∨ chainedPopcount12InWindow anchorExp raw16 = true)) ∧
      decodeChainedPopcount12Lane anchorExp useDelta4AsPrimary c raw16 = raw16) := by
  refine ⟨by decide, bit_planar_extension_mask_iff_exp_code2_eq_3, chained_rank_split_strict_mono_and_bounded, ?_⟩
  intro anchorExp useDelta4AsPrimary raw16 hAnc hRaw
  dsimp only []
  unfold encodeChainedPopcount12Lane decodeChainedPopcount12Lane
  by_cases h0 : raw16 = 0
  · subst h0
    cases useDelta4AsPrimary <;> simp
  · have h0F : (raw16 == 0) = false := beq_false_of_ne h0
    simp only [h0F, Bool.false_eq_true, ↓reduceIte]
    by_cases hWin : chainedPopcount12InWindow anchorExp raw16 = true
    · simp only [hWin, ↓reduceIte]
      have hW : 1 ≤ (raw16 / 128) % 256 ∧ (raw16 / 128) % 256 ≤ 254 ∧
          (raw16 / 128) % 256 ≤ anchorExp ∧ anchorExp - (raw16 / 128) % 256 ≤ 10 := by
        unfold chainedPopcount12InWindow at hWin
        exact of_decide_eq_true hWin
      have hSgnLt  : ((raw16 / 32768) % 2) < 2 := by omega
      have hMHiLt  : (((raw16 % 128) / 16) % 8) < 8 := by omega
      have hMLoLt  : ((raw16 % 128) % 16) < 16 := by omega
      have hSgnMod : ((raw16 / 32768) % 2) % 2 = (raw16 / 32768) % 2 := by omega
      have hMantEq : (((raw16 % 128) / 16) % 8) % 8 * 16 + ((raw16 % 128) % 16) % 16 = raw16 % 128 := by omega
      have hRawEq  : (raw16 / 32768) % 2 * 32768 + ((raw16 / 128) % 256) * 128 + raw16 % 128 = raw16 := by omega
      have hExpSub : anchorExp - (anchorExp - (raw16 / 128) % 256) = (raw16 / 128) % 256 :=
        Nat.sub_sub_self hW.2.2.1
      by_cases hT0 : 1 ≤ anchorExp - (raw16 / 128) % 256 ∧ anchorExp - (raw16 / 128) % 256 ≤ 3
      · simp only [hT0, and_self, ↓reduceIte]
        have hC2Lt3 : anchorExp - (raw16 / 128) % 256 - 1 < 3 := by omega
        have hC2Lt4 : anchorExp - (raw16 / 128) % 256 - 1 < 4 := by omega
        have hAdd1  : anchorExp - (raw16 / 128) % 256 - 1 + 1 = anchorExp - (raw16 / 128) % 256 :=
          Nat.sub_add_cancel hT0.1
        refine ⟨hSgnLt, hC2Lt4, hMHiLt, hMLoLt, by decide, by simp [h0], ?_⟩
        simp only [hC2Lt3, ↓reduceIte, hSgnMod, hMantEq, hAdd1, hExpSub, hRawEq]
      · simp only [hT0, ↓reduceIte]
        cases useDelta4AsPrimary
        · -- useDelta4AsPrimary = false -> primaryEscapeDelta = 0, secondaryEscapeDelta = 4
          simp only [Bool.false_eq_true, ↓reduceIte]
          by_cases hDe0 : anchorExp - (raw16 / 128) % 256 = 0
          · simp only [hDe0, beq_self_eq_true, ↓reduceIte, show ¬(3 < 3) by decide, Bool.not_false]
            have hE0 : anchorExp - 0 = (raw16 / 128) % 256 := by rw [← hDe0]; exact hExpSub
            exact ⟨hSgnLt, by decide, hMHiLt, hMLoLt, by decide, by simp [h0],
                   by rw [hSgnMod, hMantEq, hE0, hRawEq]⟩
          · simp only [beq_false_of_ne hDe0, Bool.false_eq_true, ↓reduceIte]
            by_cases hDe4 : anchorExp - (raw16 / 128) % 256 = 4
            · simp only [hDe4, beq_self_eq_true, ↓reduceIte, show ¬(3 < 3) by decide,
                         Bool.not_true, Bool.false_eq_true, show (1 == 0) = false by decide]
              have hE4 : anchorExp - 4 = (raw16 / 128) % 256 := by rw [← hDe4]; exact hExpSub
              exact ⟨hSgnLt, by decide, hMHiLt, hMLoLt, by decide, by simp [h0],
                     by rw [hSgnMod, hMantEq, hE4, hRawEq]⟩
            · simp only [beq_false_of_ne hDe4, Bool.false_eq_true, ↓reduceIte,
                         show ¬(3 < 3) by decide, Bool.not_true]
              have hGe5 : 5 ≤ anchorExp - (raw16 / 128) % 256 := by omega
              have hExtLt8 : anchorExp - (raw16 / 128) % 256 - 3 < 8 := by omega
              have hNe0 : anchorExp - (raw16 / 128) % 256 - 3 ≠ 0 := by omega
              have hNe1 : anchorExp - (raw16 / 128) % 256 - 3 ≠ 1 := by omega
              have hAdd3 : anchorExp - (raw16 / 128) % 256 - 3 + 3 = anchorExp - (raw16 / 128) % 256 := by omega
              refine ⟨hSgnLt, by decide, hMHiLt, hMLoLt, hExtLt8, by simp [h0], ?_⟩
              simp only [beq_false_of_ne hNe0, beq_false_of_ne hNe1, Bool.false_eq_true, ↓reduceIte,
                         hSgnMod, hMantEq, hAdd3, hExpSub, hRawEq]
        · -- useDelta4AsPrimary = true -> primaryEscapeDelta = 4, secondaryEscapeDelta = 0
          simp only [↓reduceIte]
          by_cases hDe4 : anchorExp - (raw16 / 128) % 256 = 4
          · simp only [hDe4, beq_self_eq_true, ↓reduceIte, show ¬(3 < 3) by decide, Bool.not_false]
            have hE4 : anchorExp - 4 = (raw16 / 128) % 256 := by rw [← hDe4]; exact hExpSub
            exact ⟨hSgnLt, by decide, hMHiLt, hMLoLt, by decide, by simp [h0],
                   by rw [hSgnMod, hMantEq, hE4, hRawEq]⟩
          · simp only [beq_false_of_ne hDe4, Bool.false_eq_true, ↓reduceIte]
            by_cases hDe0 : anchorExp - (raw16 / 128) % 256 = 0
            · simp only [hDe0, beq_self_eq_true, ↓reduceIte, show ¬(3 < 3) by decide,
                         Bool.not_true, Bool.false_eq_true, show (1 == 0) = false by decide]
              have hE0 : anchorExp - 0 = (raw16 / 128) % 256 := by rw [← hDe0]; exact hExpSub
              exact ⟨hSgnLt, by decide, hMHiLt, hMLoLt, by decide, by simp [h0],
                     by rw [hSgnMod, hMantEq, hE0, hRawEq]⟩
            · simp only [beq_false_of_ne hDe0, Bool.false_eq_true, ↓reduceIte,
                         show ¬(3 < 3) by decide, Bool.not_true]
              have hGe5 : 5 ≤ anchorExp - (raw16 / 128) % 256 := by omega
              have hExtLt8 : anchorExp - (raw16 / 128) % 256 - 3 < 8 := by omega
              have hNe0 : anchorExp - (raw16 / 128) % 256 - 3 ≠ 0 := by omega
              have hNe1 : anchorExp - (raw16 / 128) % 256 - 3 ≠ 1 := by omega
              have hAdd3 : anchorExp - (raw16 / 128) % 256 - 3 + 3 = anchorExp - (raw16 / 128) % 256 := by omega
              refine ⟨hSgnLt, by decide, hMHiLt, hMLoLt, hExtLt8, by simp [h0], ?_⟩
              simp only [beq_false_of_ne hNe0, beq_false_of_ne hNe1, Bool.false_eq_true, ↓reduceIte,
                         hSgnMod, hMantEq, hAdd3, hExpSub, hRawEq]
    · have hWinF : chainedPopcount12InWindow anchorExp raw16 = false := Bool.eq_false_iff.mpr hWin
      simp [hWinF, h0]

/-! ## Part 2. Pure-Integer `4`-`OpUDot` Dyadic Sub-Block Cauchy-Schwarz `ExactFunnel` -/

/-- Exact integer inner product `∑_{k < n} u k * v k`. -/
def blockDot : Nat → (Nat → Int) → (Nat → Int) → Int
  | 0, _, _ => 0
  | n + 1, u, v => blockDot n u v + u n * v n

/-- Exact integer squared L2 norm `∑_{k < n} u k * u k`. -/
def blockNormSq : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, u => blockNormSq n u + u n * u n

/-- Sum of `G` sub-block inner products `∑_{g < G} blockDot Kg (r g) (x g)`. -/
def totalBlockDot : Nat → Nat → (Nat → Nat → Int) → (Nat → Nat → Int) → Int
  | 0, _, _, _ => 0
  | G + 1, Kg, r, x => totalBlockDot G Kg r x + blockDot Kg (r G) (x G)

/-- Natural-number dot product `∑_{g < G} weightNormByte g * actNormByte g` (models `4` `OpUDot` instructions for `G = 16`). -/
def sumProdNat : Nat → (Nat → Nat) → (Nat → Nat) → Nat
  | 0, _, _ => 0
  | G + 1, a, b => sumProdNat G a b + a G * b G

/-- Natural-number sum of squares `∑_{g < G} (a g)^2`. -/
def sumSqNat : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | G + 1, a => sumSqNat G a + a G * a G

/-- Cross-determinant sum of squares `∑_{i < n} (u i * b - v i * a)^2` for Lagrange's identity. -/
private def lagrangeCrossSq : Nat → (Nat → Int) → (Nat → Int) → Int → Int → Int
  | 0, _, _, _, _ => 0
  | n + 1, u, v, a, b =>
    lagrangeCrossSq n u v a b + (u n * b - v n * a) * (u n * b - v n * a)

theorem int_sq_nonneg (z : Int) : 0 ≤ z * z := by
  by_cases h : 0 ≤ z
  · exact Int.mul_nonneg h h
  · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)

private theorem lagrangeCrossSq_nonneg (n : Nat) (u v : Nat → Int) (a b : Int) :
    0 ≤ lagrangeCrossSq n u v a b := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ m ih =>
    unfold lagrangeCrossSq
    have hSq := int_sq_nonneg (u m * b - v m * a)
    omega

/-- Scalar 4-variable polynomial helper for the inductive Lagrange step (`0` Mathlib `ring` needed!). -/
private theorem scalar_lagrange_step (x y a b : Int) :
    (x * b - y * a) * (x * b - y * a) + 2 * (x * y) * (a * b) =
      (x * x) * (b * b) + (y * y) * (a * a) := by
  have hSub : ∀ p q : Int, (p - q) * (p - q) = p * p + q * q - 2 * (p * q) := by
    intro p q
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    have hComm : q * p = p * q := Int.mul_comm q p
    rw [hComm]
    omega
  rw [hSub (x * b) (y * a)]
  have h1 : (x * b) * (x * b) = (x * x) * (b * b) := by
    rw [Int.mul_assoc, ← Int.mul_assoc b x b, Int.mul_comm b x, Int.mul_assoc x b b, ← Int.mul_assoc]
  have h2 : (y * a) * (y * a) = (y * y) * (a * a) := by
    rw [Int.mul_assoc, ← Int.mul_assoc a y a, Int.mul_comm a y, Int.mul_assoc y a a, ← Int.mul_assoc]
  have h3 : (x * b) * (y * a) = (x * y) * (a * b) := by
    rw [Int.mul_assoc x b (y * a), ← Int.mul_assoc b y a, Int.mul_comm b y,
        Int.mul_assoc y b a, Int.mul_comm b a, ← Int.mul_assoc x y (a * b)]
  rw [h1, h2, h3, Int.mul_assoc 2 (x * y) (a * b)]
  omega

private theorem lagrangeCrossSq_identity (n : Nat) (u v : Nat → Int) (a b : Int) :
    lagrangeCrossSq n u v a b + 2 * blockDot n u v * (a * b) =
      blockNormSq n u * (b * b) + blockNormSq n v * (a * a) := by
  induction n with
  | zero =>
    simp [lagrangeCrossSq, blockDot, blockNormSq]
  | succ m ih =>
    unfold lagrangeCrossSq blockDot blockNormSq
    have hSc := scalar_lagrange_step (u m) (v m) a b
    rw [Int.mul_add 2 (blockDot m u v) (u m * v m),
        Int.add_mul (2 * blockDot m u v) (2 * (u m * v m)) (a * b),
        Int.add_mul (blockNormSq m u) (u m * u m) (b * b),
        Int.add_mul (blockNormSq m v) (v m * v m) (a * a)]
    omega

/-- Pure-integer Cauchy-Schwarz inequality over `Int`: `(blockDot n u v)^2 <= blockNormSq n u * blockNormSq n v`! -/
theorem int_cauchy_schwarz_sq (n : Nat) (u v : Nat → Int) :
    blockDot n u v * blockDot n u v ≤ blockNormSq n u * blockNormSq n v := by
  induction n with
  | zero => simp [blockDot, blockNormSq]
  | succ m ih =>
    unfold blockDot blockNormSq
    let D := blockDot m u v
    let A := blockNormSq m u
    let B := blockNormSq m v
    let a := u m
    let b := v m
    have hLag := lagrangeCrossSq_identity m u v a b
    have hNonNeg := lagrangeCrossSq_nonneg m u v a b
    have hExpandL : (D + a * b) * (D + a * b) = D * D + 2 * D * (a * b) + (a * b) * (a * b) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm (a * b) D, Int.two_mul, Int.add_mul]
      omega
    have hExpandR : (A + a * a) * (B + b * b) = A * B + A * (b * b) + B * (a * a) + (a * a) * (b * b) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm (a * a) B]
      omega
    have hAbSq : (a * b) * (a * b) = (a * a) * (b * b) := by
      rw [Int.mul_assoc, ← Int.mul_assoc b a b, Int.mul_comm b a, Int.mul_assoc a b b, ← Int.mul_assoc]
    rw [hExpandL, hExpandR, hAbSq]
    have hIH : D * D ≤ A * B := ih
    have hId : lagrangeCrossSq m u v a b + 2 * D * (a * b) = A * (b * b) + B * (a * a) := hLag
    omega

theorem nat_le_of_sq_le_sq {x y : Nat} (h : x * x ≤ y * y) : x ≤ y := by
  by_cases hLe : x ≤ y
  · exact hLe
  · exfalso
    have hGt : y + 1 ≤ x := by omega
    have hMul : (y + 1) * (y + 1) ≤ x * x := Nat.mul_le_mul hGt hGt
    have hExpand : (y + 1) * (y + 1) = y * y + 2 * y + 1 := by
      rw [Nat.add_mul, Nat.mul_add, Nat.one_mul, Nat.mul_one]; omega
    omega

theorem blockNormSq_nonneg (n : Nat) (u : Nat → Int) :
    0 ≤ blockNormSq n u := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ m ih =>
    unfold blockNormSq
    have hSq := int_sq_nonneg (u m)
    omega

theorem dyadic_subblock_dot_bound (G Kg weightNormShift actNormShift : Nat)
    (r x : Nat → Nat → Int) (weightNormByte actNormByte : Nat → Nat)
    (hW : ∀ g, g < G → blockNormSq Kg (r g) ≤ (((weightNormByte g * 2 ^ weightNormShift : Nat) : Int) * ((weightNormByte g * 2 ^ weightNormShift : Nat) : Int)))
    (hX : ∀ g, g < G → blockNormSq Kg (x g) ≤ (((actNormByte g * 2 ^ actNormShift : Nat) : Int) * ((actNormByte g * 2 ^ actNormShift : Nat) : Int))) :
    (totalBlockDot G Kg r x).natAbs ≤ sumProdNat G weightNormByte actNormByte * 2 ^ (weightNormShift + actNormShift) := by
  induction G with
  | zero => simp [totalBlockDot, sumProdNat]
  | succ m ih =>
    have hPrev := ih (fun g hg => hW g (by omega)) (fun g hg => hX g (by omega))
    have hCs := int_cauchy_schwarz_sq Kg (r m) (x m)
    have hWm := hW m (Nat.lt_succ_self m)
    have hXm := hX m (Nat.lt_succ_self m)
    have hN0W := blockNormSq_nonneg Kg (r m)
    have hN0X := blockNormSq_nonneg Kg (x m)
    let capW : Nat := weightNormByte m * 2 ^ weightNormShift
    let capX : Nat := actNormByte m * 2 ^ actNormShift
    have hProdLe : blockNormSq Kg (r m) * blockNormSq Kg (x m) ≤
        ((capW : Int) * (capW : Int)) * ((capX : Int) * (capX : Int)) := by
      have h1 : blockNormSq Kg (r m) * blockNormSq Kg (x m) ≤
          ((capW : Int) * (capW : Int)) * blockNormSq Kg (x m) :=
        Int.mul_le_mul_of_nonneg_right hWm hN0X
      have h2 : ((capW : Int) * (capW : Int)) * blockNormSq Kg (x m) ≤
          ((capW : Int) * (capW : Int)) * ((capX : Int) * (capX : Int)) :=
        Int.mul_le_mul_of_nonneg_left hXm (int_sq_nonneg (capW : Int))
      exact Int.le_trans h1 h2
    have hDotSqInt : blockDot Kg (r m) (x m) * blockDot Kg (r m) (x m) ≤
        ((capW * capX : Nat) : Int) * ((capW * capX : Nat) : Int) := by
      have hCast : ((capW * capX : Nat) : Int) = (capW : Int) * (capX : Int) :=
        Int.natCast_mul capW capX
      have hReord : ∀ p q : Int, (p * p) * (q * q) = (p * q) * (p * q) := by
        intro p q
        rw [Int.mul_assoc p p (q * q), ← Int.mul_assoc p q q, Int.mul_comm p q,
            Int.mul_assoc q p q, ← Int.mul_assoc p q (p * q), Int.mul_comm p q]
      rw [hCast, ← hReord (capW : Int) (capX : Int)]
      exact Int.le_trans hCs hProdLe
    have hDotSqNat : (blockDot Kg (r m) (x m)).natAbs * (blockDot Kg (r m) (x m)).natAbs ≤
        (capW * capX) * (capW * capX) := by
      have hL : (( (blockDot Kg (r m) (x m)).natAbs * (blockDot Kg (r m) (x m)).natAbs : Nat) : Int) =
          blockDot Kg (r m) (x m) * blockDot Kg (r m) (x m) := by
        rw [← Int.natAbs_mul]
        have hNonNeg := int_sq_nonneg (blockDot Kg (r m) (x m))
        omega
      have hR : (((capW * capX) * (capW * capX) : Nat) : Int) =
          ((capW * capX : Nat) : Int) * ((capW * capX : Nat) : Int) := Int.natCast_mul _ _
      omega
    have hBlkLe : (blockDot Kg (r m) (x m)).natAbs ≤ weightNormByte m * actNormByte m * 2 ^ (weightNormShift + actNormShift) := by
      have hLe := nat_le_of_sq_le_sq hDotSqNat
      have hCapEq : capW * capX = weightNormByte m * actNormByte m * 2 ^ (weightNormShift + actNormShift) := by
        dsimp only [capW, capX]
        rw [Nat.pow_add, Nat.mul_assoc (weightNormByte m) (2 ^ weightNormShift) (actNormByte m * 2 ^ actNormShift),
            ← Nat.mul_assoc (2 ^ weightNormShift) (actNormByte m) (2 ^ actNormShift),
            Nat.mul_comm (2 ^ weightNormShift) (actNormByte m),
            Nat.mul_assoc (actNormByte m) (2 ^ weightNormShift) (2 ^ actNormShift),
            ← Nat.mul_assoc (weightNormByte m) (actNormByte m)]
      rw [← hCapEq]; exact hLe
    unfold totalBlockDot sumProdNat
    have hTri := Int.natAbs_add_le (totalBlockDot m Kg r x) (blockDot Kg (r m) (x m))
    rw [Nat.add_mul]
    omega

theorem sumProd16_u8_nonOverflow (weightNormByte actNormByte : Nat → Nat)
    (hW : ∀ g, g < 16 → weightNormByte g ≤ 255) (hX : ∀ g, g < 16 → actNormByte g ≤ 255) :
    sumProdNat 16 weightNormByte actNormByte ≤ 1040400 ∧ 1040400 < 2 ^ 20 ∧ 1040400 < 2 ^ 31 := by
  have hBound : ∀ n : Nat, n ≤ 16 → sumProdNat n weightNormByte actNormByte ≤ n * 65025 := by
    intro n hn
    induction n with
    | zero => simp [sumProdNat]
    | succ m ih =>
      unfold sumProdNat
      have hPrev := ih (by omega)
      have hProd : weightNormByte m * actNormByte m ≤ 255 * 255 := Nat.mul_le_mul (hW m (by omega)) (hX m (by omega))
      rw [Nat.add_mul, Nat.one_mul]
      omega
  exact ⟨hBound 16 (Nat.le_refl 16), by decide, by decide⟩

theorem block_cs_tighter_than_global_cs_nat (G : Nat) (rho chi : Nat → Nat) :
    sumProdNat G rho chi * sumProdNat G rho chi ≤ sumSqNat G rho * sumSqNat G chi := by
  let u : Nat → Int := fun g => (rho g : Int)
  let v : Nat → Int := fun g => (chi g : Int)
  have hDotEq : ∀ n, blockDot n u v = (sumProdNat n rho chi : Int) := by
    intro n; induction n with
    | zero => rfl
    | succ m ih =>
      unfold blockDot sumProdNat; dsimp only [u, v]
      rw [ih, Int.natCast_add, Int.natCast_mul]
  have hSqU : ∀ n, blockNormSq n u = (sumSqNat n rho : Int) := by
    intro n; induction n with
    | zero => rfl
    | succ m ih =>
      unfold blockNormSq sumSqNat; dsimp only [u]
      rw [ih, Int.natCast_add, Int.natCast_mul]
  have hSqV : ∀ n, blockNormSq n v = (sumSqNat n chi : Int) := by
    intro n; induction n with
    | zero => rfl
    | succ m ih =>
      unfold blockNormSq sumSqNat; dsimp only [v]
      rw [ih, Int.natCast_add, Int.natCast_mul]
  have hCs := int_cauchy_schwarz_sq G u v
  rw [hDotEq, hSqU, hSqV, ← Int.natCast_mul, ← Int.natCast_mul] at hCs
  omega

/-- **Primary Theorem 9 (`four_opudot_dyadic_block_cauchy_schwarz_funnel_exact`):**
    1. Pure-integer Cauchy-Schwarz inequality `(blockDot n u v)^2 <= blockNormSq n u * blockNormSq n v`,
    2. `4`-`OpUDot` dyadic ceiling bound `|totalBlockDot| <= (∑ weightNormByte_g * actNormByte_g) * 2^(weightNormShift + actNormShift)` +
       `G = 16` `u8` `<= 1,040,400 < 2^20 < 2^31` non-overflow,
    3. Zero-false-negative `ExactFunnel` guarantee (`gold` argmax row always survives both pure `Pass-2`
       `yDraft leader - err leader` and `1`-row `yTrue draftLeader` thresholds!),
    4. Universal Block-CS tightness over Global `1`-Scalar CS (`(∑ rho_g * chi_g)^2 <= (∑ rho_g^2)(∑ chi_g^2)`) +
       explicit `2`-block separation witness where Global-CS (`err = 100`) fails to prune a suboptimal
       competitor (`950 + 100 >= 1000`) while Sub-Block-CS (`err = 20`, `5x` tighter!) strictly prunes it
       (`950 + 20 < 1000 - 20`)! -/
theorem four_opudot_dyadic_block_cauchy_schwarz_funnel_exact :
    -- (1) Pure-integer Cauchy-Schwarz
    (∀ (n : Nat) (u v : Nat → Int),
      blockDot n u v * blockDot n u v ≤ blockNormSq n u * blockNormSq n v) ∧
    -- (2) Dyadic sub-block bound & `G = 16` `4`-`OpUDot` `i32` non-overflow
    ((∀ (G Kg weightNormShift actNormShift : Nat) (r x : Nat → Nat → Int) (weightNormByte actNormByte : Nat → Nat),
        (∀ g, g < G → blockNormSq Kg (r g) ≤ (((weightNormByte g * 2 ^ weightNormShift : Nat) : Int) * ((weightNormByte g * 2 ^ weightNormShift : Nat) : Int))) →
        (∀ g, g < G → blockNormSq Kg (x g) ≤ (((actNormByte g * 2 ^ actNormShift : Nat) : Int) * ((actNormByte g * 2 ^ actNormShift : Nat) : Int))) →
        (totalBlockDot G Kg r x).natAbs ≤ sumProdNat G weightNormByte actNormByte * 2 ^ (weightNormShift + actNormShift)) ∧
     (∀ weightNormByte actNormByte : Nat → Nat,
        (∀ g, g < 16 → weightNormByte g ≤ 255) → (∀ g, g < 16 → actNormByte g ≤ 255) →
        sumProdNat 16 weightNormByte actNormByte ≤ 1040400 ∧ 1040400 < 2 ^ 20 ∧ 1040400 < 2 ^ 31)) ∧
    -- (3) Zero-false-negative `ExactFunnel` preservation of true greedy argmax
    (∀ (yTrue yDraft err : Nat → Int) (gold leader : Nat),
      (∀ row, (yTrue row - yDraft row).natAbs ≤ err row ∧ 0 ≤ err row) →
      yTrue leader ≤ yTrue gold →
      yDraft leader - err leader ≤ yDraft gold + err gold ∧
      yTrue leader ≤ yDraft gold + err gold) ∧
    -- (4) Universal Block-CS tightness over Global-CS + explicit `5x` pruning separation witness
    ((∀ (G : Nat) (rho chi : Nat → Nat),
        sumProdNat G rho chi * sumProdNat G rho chi ≤ sumSqNat G rho * sumSqNat G chi) ∧
     (let rho : Nat → Nat := fun g => if g == 0 then 10 else 1
      let chi : Nat → Nat := fun g => if g == 0 then 1 else 10
      let errBlock := sumProdNat 2 rho chi
      let normSqProd := sumSqNat 2 rho * sumSqNat 2 chi
      let yDraftGold : Int := 1000
      let errGold : Int := 20
      let yDraftBad : Int := 950
      errBlock = 20 ∧
      100 * 100 ≤ normSqProd ∧
      yDraftGold - errGold ≤ yDraftBad + 100 ∧
      yDraftBad + (errBlock : Int) < yDraftGold - errGold)) := by
  refine ⟨int_cauchy_schwarz_sq,
          ⟨dyadic_subblock_dot_bound, sumProd16_u8_nonOverflow⟩,
          ?_,
          ⟨block_cs_tighter_than_global_cs_nat, by decide⟩⟩
  intro yTrue yDraft err gold leader hBnd hBest
  have hG := hBnd gold
  have hL := hBnd leader
  omega

end LosslessSparseInt4.NextGenChainedPopcountAndBlockCauchySchwarz

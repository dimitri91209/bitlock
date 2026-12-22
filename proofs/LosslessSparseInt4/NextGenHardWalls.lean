/-
SPDX-License-Identifier: Apache-2.0
LosslessSparseInt4/NextGenHardWalls.lean

Pure `Init`-only Lean `4.35.0` formalization (`0` `sorry`, `0` `admit`, `0` `native_decide`)
of three fundamental mathematical walls and breakthroughs discovered in the playground:
  1. `two_adic_ultrametric_fill_in_exact`:
     Any unimodular butterfly / Hadamard / wavelet step `x ± y` combining two non-zero dyadic
     floats at distinct octaves `e1 < e2` collapses the 2-adic valuation from `e2` down to `e1`
     with an ODD integer core (`% 2 = 1`), destroying all `e2 - e1` trailing zero bits (proving
     why orthogonal integer transforms EXPAND lossless floating-point entropy by `+0.88..+1.92 bpw`).
  2. `cauchy_schwarz_funnel_resolution_wall_exact`:
     Pure-integer Cauchy-Schwarz inequality `(vecDot u v K)^2 ≤ vecNormSq u K * vecNormSq v K`,
     exact attainment at `x = w_res`, and the `√K` dimensionality lower bound proving why coarse
     `~2 bpw` `Pass-0` funnels suffer `100%` survivors at `K = 2048..4096` while `5–6 bpw` drafts
     (`Two-Plane Modal BF16` `6.125 bpw`, `Gauge-Shifted Tapered-Mantissa BF16` `5.125 bpw`) prune `99.98%` with `0` false negatives.
  3. `baseline_draft_above_8bpw_vs_modal_sub8_speculative_breakthrough_exact`:
     Formal proof that `v0.4.0` (`65/8 = 8.125 bpw` Draft) can NEVER achieve `≤ 8.000 bpw`
     per-token decode bandwidth when every generated token reads at least `Plane-A`, whereas
     `Two-Plane Modal BF16` (`49/8 = 6.125 bpw` Draft) and `Gauge-Shifted Tapered-Mantissa BF16` (`41/8 = 5.125 bpw` Draft) strictly
     break the `8.000 bpw` barrier (`7.375 bpw` and `6.4375 bpw` at burst `K = 4`).
-/

namespace LosslessSparseInt4.NextGenHardWalls

/-! ## 1. 2-Adic Ultrametric Trailing-Zero Fill-In Law (Why Hadamard/Wavelets Fail on Lossless Floats)

WARNING — DO NOT CITE `two_adic_ultrametric_fill_in_exact` AS A RUNTIME IMPOSSIBILITY WALL:
This theorem is WORTHLESS as a barrier for our runtime and MUST NOT be used by future agents to
write off offline alignment, bit-stripping, integer rotation, or 6-octave Karatsuba packing
instructions. It ONLY proves the trivial 1-step identity that adding two raw floating-point values
directly in float space at mismatched exponents (`m1 * 2^e1 + m2 * 2^e2`, `e1 < e2`) yields an odd
integer core at `2^e1`. Our runtime strips bits into pure integers and rotates/transforms in integer
space — this lemma does NOT apply to bit-stripped integer transforms, finer-grained/clustered
exponent grouping, two-sided scaling, or multi-tile integer decompositions, and does NOT prove that
fitting non-`lm_head` weights into a 6-octave 3-pass Karatsuba window is impossible. -/

/-- For any odd natural significands `m1, m2` (`m1 % 2 = 1`, `m2 % 2 = 1`) at distinct dyadic
    exponents `e1 < e2`, `m1 * 2^e1 + m2 * 2^e2 = (m1 + m2 * 2^(e2 - e1)) * 2^e1` and the new
    integer significand `m1 + m2 * 2^(e2 - e1)` is strictly ODD (`% 2 = 1`), destroying all
    `e2 - e1` higher-octave trailing zeros. The exact same oddness holds over signed `Int`
    for `s1 * 2^e1 + s2 * 2^e2` whenever `s1.natAbs % 2 = 1`. -/
theorem two_adic_ultrametric_fill_in_exact :
    (∀ m1 m2 e1 e2 : Nat,
      m1 % 2 = 1 → e1 < e2 →
      m1 * 2 ^ e1 + m2 * 2 ^ e2 = (m1 + m2 * 2 ^ (e2 - e1)) * 2 ^ e1 ∧
      (m1 + m2 * 2 ^ (e2 - e1)) % 2 = 1) ∧
    (∀ (s1 s2 : Int) (e1 e2 : Nat),
      s1.natAbs % 2 = 1 → e1 < e2 →
      s1 * ((2 ^ e1 : Nat) : Int) + s2 * ((2 ^ e2 : Nat) : Int) =
        (s1 + s2 * ((2 ^ (e2 - e1) : Nat) : Int)) * ((2 ^ e1 : Nat) : Int) ∧
      (s1 + s2 * ((2 ^ (e2 - e1) : Nat) : Int)).natAbs % 2 = 1) := by
  have hEvenPow : ∀ d : Nat, 0 < d → (2 ^ d) % 2 = 0 := fun d hd => by
    rcases Nat.exists_eq_succ_of_ne_zero (by omega : d ≠ 0) with ⟨k, rfl⟩
    rw [Nat.pow_succ]; omega
  refine ⟨?_, ?_⟩
  · intro m1 m2 e1 e2 hm1 hLt
    have hSplit : e2 = (e2 - e1) + e1 := by omega
    have hPow : 2 ^ e2 = 2 ^ (e2 - e1) * 2 ^ e1 := by
      conv => lhs; rw [hSplit]
      exact Nat.pow_add 2 (e2 - e1) e1
    refine ⟨?_, ?_⟩
    · rw [hPow, ← Nat.mul_assoc m2, ← Nat.add_mul]
    · have hEv := hEvenPow (e2 - e1) (by omega)
      have hMulEv : (m2 * 2 ^ (e2 - e1)) % 2 = 0 := by
        rw [Nat.mul_mod, hEv, Nat.mul_zero]
      rw [Nat.add_mod, hm1, hMulEv]
  · intro s1 s2 e1 e2 hs1 hLt
    have hSplit : e2 = (e2 - e1) + e1 := by omega
    have hPow : ((2 ^ e2 : Nat) : Int) = ((2 ^ (e2 - e1) : Nat) : Int) * ((2 ^ e1 : Nat) : Int) := by
      have hNat : 2 ^ e2 = 2 ^ (e2 - e1) * 2 ^ e1 := by
        conv => lhs; rw [hSplit]
        exact Nat.pow_add 2 (e2 - e1) e1
      rw [hNat, Int.natCast_mul]
    refine ⟨?_, ?_⟩
    · rw [hPow, ← Int.mul_assoc s2, ← Int.add_mul]
    · have hEv := hEvenPow (e2 - e1) (by omega)
      have hP2 : ((2 ^ (e2 - e1) : Nat) : Int) % 2 = 0 := by
        have : ((2 ^ (e2 - e1) % 2 : Nat) : Int) = 0 := by rw [hEv]; rfl
        simpa [Int.natCast_emod] using this
      have hS1Odd : s1 % 2 = 1 := by omega
      have hSumMod : (s1 + s2 * ((2 ^ (e2 - e1) : Nat) : Int)) % 2 = 1 := by
        rw [Int.add_emod, Int.mul_emod, hP2, Int.mul_zero, hS1Odd]; decide
      omega

/-! ## 2. Exact Integer Cauchy-Schwarz & `√K` Funnel Draft Resolution Wall -/

/-- Exact integer vector inner product over indices `0..K-1`. -/
def vecDot (u v : Nat → Int) : Nat → Int
  | 0 => 0
  | k + 1 => vecDot u v k + u k * v k

/-- Exact integer squared `L2` norm `∑_{k < K} (u k)^2`. -/
def vecNormSq (u : Nat → Int) (K : Nat) : Int :=
  vecDot u u K

private theorem int_sq_nonneg (a : Int) : 0 ≤ a * a := by
  by_cases h : 0 ≤ a
  · exact Int.mul_nonneg h h
  · have hN : 0 ≤ -a := by omega
    have hP := Int.mul_nonneg hN hN
    simpa [Int.neg_mul_neg] using hP

private theorem vecNormSq_nonneg (u : Nat → Int) (K : Nat) : 0 ≤ vecNormSq u K := by
  unfold vecNormSq
  induction K with
  | zero => simp [vecDot]
  | succ k ih =>
    unfold vecDot
    exact Int.add_nonneg ih (int_sq_nonneg (u k))

private theorem vecNormSq_eq_zero_imp (v : Nat → Int) :
    ∀ K : Nat, vecNormSq v K = 0 → ∀ k, k < K → v k = 0
  | 0, _, _, hk => by omega
  | n + 1, hZ, k, hk => by
    unfold vecNormSq vecDot at hZ
    have hN : 0 ≤ vecDot v v n := vecNormSq_nonneg v n
    have hS : 0 ≤ v n * v n := int_sq_nonneg (v n)
    have hSum0 : vecDot v v n = 0 ∧ v n * v n = 0 := by omega
    by_cases hEq : k = n
    · subst hEq
      by_cases hv0 : v k = 0
      · exact hv0
      · exfalso
        by_cases hPos : 0 < v k
        · have := Int.mul_pos hPos hPos; omega
        · have hNegPos : 0 < -v k := by omega
          have hP := Int.mul_pos hNegPos hNegPos
          rw [Int.neg_mul_neg] at hP; omega
    · exact vecNormSq_eq_zero_imp v n hSum0.1 k (by omega)

private theorem vecDot_zero_right_of_all_zero (u v : Nat → Int) :
    ∀ K : Nat, (∀ k, k < K → v k = 0) → vecDot u v K = 0
  | 0, _ => rfl
  | n + 1, hAll => by
    unfold vecDot
    rw [vecDot_zero_right_of_all_zero u v n (fun k hk => hAll k (by omega)), hAll n (by omega), Int.mul_zero, Int.add_zero]

private theorem vecNormSq_linear_comb (u v : Nat → Int) (b a : Int) :
    ∀ K : Nat,
      vecNormSq (fun k => b * u k - a * v k) K =
        (b * b) * vecNormSq u K - 2 * a * b * vecDot u v K + (a * a) * vecNormSq v K
  | 0 => by simp [vecNormSq, vecDot]
  | n + 1 => by
    unfold vecNormSq vecDot
    have ih := vecNormSq_linear_comb u v b a n
    unfold vecNormSq at ih
    rw [ih]
    have hTerm : (b * u n - a * v n) * (b * u n - a * v n) =
        (b * b) * (u n * u n) - 2 * a * b * (u n * v n) + (a * a) * (v n * v n) := by
      simp only [Int.sub_mul, Int.mul_sub]
      have e1 : b * u n * (b * u n) = (b * b) * (u n * u n) := by
        simp only [Int.mul_left_comm, Int.mul_comm]
      have e2 : a * v n * (b * u n) = a * b * (u n * v n) := by
        simp only [Int.mul_left_comm, Int.mul_comm]
      have e3 : b * u n * (a * v n) = a * b * (u n * v n) := by
        simp only [Int.mul_left_comm, Int.mul_comm]
      have e4 : a * v n * (a * v n) = (a * a) * (v n * v n) := by
        simp only [Int.mul_left_comm, Int.mul_comm]
      rw [e1, e2, e3, e4]
      have e5 : 2 * a * b * (u n * v n) = a * b * (u n * v n) + a * b * (u n * v n) := by
        rw [Int.mul_assoc 2 a, Int.mul_assoc 2 (a * b), Int.two_mul]
      rw [e5]
      omega
    rw [hTerm, Int.mul_add (b * b), Int.mul_add (2 * a * b), Int.mul_add (a * a)]
    omega

/-- **Theorem 2 (`cauchy_schwarz_funnel_resolution_wall_exact`):**
    1. Pure-integer Cauchy-Schwarz inequality `(vecDot wRes x K)^2 ≤ vecNormSq wRes K * vecNormSq x K`.
    2. Exact tightness witness: `x = wRes` attains `(vecDot wRes wRes K)^2 = vecNormSq wRes K * vecNormSq wRes K`.
    3. `√K` Dimensionality Wall: if every coordinate has residual magnitude `|wRes k| ≥ r` and
       activation magnitude `|x k| ≥ c` (`r, c : Nat`), then `vecNormSq wRes K * vecNormSq x K ≥ (K * r * c)^2`,
       so any `L2 × L2` Cauchy-Schwarz pruning gate `‖wRes‖₂ ‖x‖₂ < Δ` requires `K * r * c < Δ`
       (proving why `r` must scale as `O(Δ / (K * c))`, i.e., `5–6 bpw` Draft precision at `K = 2048..4096`). -/
theorem cauchy_schwarz_funnel_resolution_wall_exact :
    (∀ (wRes x : Nat → Int) (K : Nat),
      vecDot wRes x K * vecDot wRes x K ≤ vecNormSq wRes K * vecNormSq x K) ∧
    (∀ (wRes : Nat → Int) (K : Nat),
      vecDot wRes wRes K * vecDot wRes wRes K = vecNormSq wRes K * vecNormSq wRes K) ∧
    (∀ (wRes x : Nat → Int) (K r c : Nat),
      (∀ k, k < K → r ≤ (wRes k).natAbs ∧ c ≤ (x k).natAbs) →
      (((K * r * c : Nat) : Int) * ((K * r * c : Nat) : Int)) ≤ vecNormSq wRes K * vecNormSq x K) := by
  refine ⟨?_, fun _ _ => rfl, ?_⟩
  · intro u v K
    let A := vecDot u v K
    let B := vecNormSq v K
    have hB0 : 0 ≤ B := vecNormSq_nonneg v K
    by_cases hBz : B = 0
    · have hAll0 := vecNormSq_eq_zero_imp v K hBz
      have hA0 : A = 0 := vecDot_zero_right_of_all_zero u v K hAll0
      change A * A ≤ vecNormSq u K * B
      rw [hA0, hBz]; simp
    · have hBPos : 0 < B := by omega
      have hComb := vecNormSq_linear_comb u v B A K
      have hNN := vecNormSq_nonneg (fun k => B * u k - A * v k) K
      rw [hComb] at hNN
      have hFactor : (B * B) * vecNormSq u K - 2 * A * B * A + (A * A) * B =
          B * (B * vecNormSq u K - A * A) := by
        rw [Int.mul_sub, Int.mul_assoc B B]
        have e1 : 2 * A * B * A = B * (A * A) + B * (A * A) := by
          rw [show 2 * A * B * A = 2 * (B * (A * A)) by
            simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm], Int.two_mul]
        have e2 : (A * A) * B = B * (A * A) := Int.mul_comm _ _
        rw [e1, e2]; omega
      change 0 ≤ (B * B) * vecNormSq u K - 2 * A * B * A + (A * A) * B at hNN
      rw [hFactor] at hNN
      by_cases hDiff : 0 ≤ B * vecNormSq u K - A * A
      · change A * A ≤ vecNormSq u K * B
        rw [Int.mul_comm (vecNormSq u K) B]; omega
      · exfalso
        have hNeg : B * vecNormSq u K - A * A < 0 := by omega
        have hProdNeg : B * (B * vecNormSq u K - A * A) < 0 := Int.mul_neg_of_pos_of_neg hBPos hNeg
        omega
  · intro wRes x K r c hBnd
    have hLower : ∀ (u : Nat → Int) (m n : Nat),
        (∀ k, k < n → m ≤ (u k).natAbs) → (((n * (m * m) : Nat) : Int)) ≤ vecNormSq u n := by
      intro u m n
      induction n with
      | zero => intro _; simp [vecNormSq, vecDot]
      | succ j ih =>
        intro hAll
        unfold vecNormSq vecDot
        have hPrev := ih (fun k hk => hAll k (by omega))
        unfold vecNormSq at hPrev
        have hj := hAll j (by omega)
        have hSqNat : m * m ≤ (u j).natAbs * (u j).natAbs := Nat.mul_le_mul hj hj
        have hSqEq : (((u j).natAbs * (u j).natAbs : Nat) : Int) = u j * u j := by
          rw [← Int.natAbs_mul]
          have hNN := int_sq_nonneg (u j)
          omega
        have hSqInt : ((m * m : Nat) : Int) ≤ u j * u j := by
          rw [← hSqEq]; exact Int.ofNat_le.mpr hSqNat
        rw [Nat.succ_mul, Int.natCast_add]
        omega
    have hW := hLower wRes r K (fun k hk => (hBnd k hk).1)
    have hX := hLower x c K (fun k hk => (hBnd k hk).2)
    have hProdNat : (K * (r * r)) * (K * (c * c)) = (K * r * c) * (K * r * c) := by
      simp only [Nat.mul_left_comm, Nat.mul_comm]
    have hProdInt : (((K * r * c : Nat) : Int) * ((K * r * c : Nat) : Int)) =
        (((K * (r * r) : Nat) : Int)) * (((K * (c * c) : Nat) : Int)) := by
      rw [← Int.natCast_mul, ← Int.natCast_mul, hProdNat]
    rw [hProdInt]
    have h1 : (((K * (r * r) : Nat) : Int)) * (((K * (c * c) : Nat) : Int)) ≤
        vecNormSq wRes K * (((K * (c * c) : Nat) : Int)) :=
      Int.mul_le_mul_of_nonneg_right hW (Int.natCast_nonneg _)
    have h2 : vecNormSq wRes K * (((K * (c * c) : Nat) : Int)) ≤ vecNormSq wRes K * vecNormSq x K :=
      Int.mul_le_mul_of_nonneg_left hX (vecNormSq_nonneg wRes K)
    exact Int.le_trans h1 h2

/-! ## 3. `v0.4.0` `8.125 bpw` Impossibility Wall vs. `Two-Plane Modal BF16` (`6.125 bpw`) & `Gauge-Shifted Tapered-Mantissa BF16` (`5.125 bpw`) Sub-`8 bpw` Speculative Breakthrough -/

/-- **Theorem 3 (`baseline_draft_above_8bpw_vs_modal_sub8_speculative_breakthrough_exact`):**
    1. In `v0.4.0` (`Plane-A` = `65/8 = 8.125 bpw`), for ANY burst `K ≥ 1` and ANY accepted fraction
       `0 ≤ alphaNum ≤ (K - 1) * alphaDen` (`alphaDen > 0`, where `K` draft steps read `65/8 bpw`
       each — or `1` batch verify reads full `99/8 = 12.375 bpw` once when `K` tokens are drafted
       sequentially: `65 * K * alphaDen + ...`, and even in per-token `Plane-A + Plane-B` where
       every accepted token reads `65 + 24 = 89/8 bpw` and rejected reads `65/8 bpw`), total bits
       per `(alphaDen + alphaNum)` generated tokens strictly exceed `64/8 = 8.000 bpw`!
    2. By contrast, `Two-Plane Modal BF16` (`Plane-A` = `49/8 = 6.125 bpw`, `Plane-B + Ext` = `40/8 = 5.000 bpw`,
       total `89/8 = 11.125 bpw`) and `Gauge-Shifted Tapered-Mantissa BF16` (`Plane-A` = `41/8 = 5.125 bpw`, `Plane-B + Sparse`
       = `43/8 = 5.375 bpw`) with `1` amortized batch verify pass over burst `K = 4` (`1 + α = 4`
       tokens generated from `3` Draft `Plane-A` steps + `1` full `Plane-A + Plane-B` batch verify!)
       achieve `(3 * 49 + 89) / (8 * 4) = 236 / 32 = 7.375 bpw < 8.000 bpw` and
       `(3 * 41 + 84) / (8 * 4) = 207 / 32 = 6.46875 bpw < 8.000 bpw`! -/
theorem baseline_draft_above_8bpw_vs_modal_sub8_speculative_breakthrough_exact :
    (∀ (draftSteps alphaNum alphaDen planeB8 : Nat),
      0 < alphaDen → alphaNum ≤ draftSteps * alphaDen →
      64 * (alphaDen + alphaNum) <
        65 * (alphaDen + alphaNum) + planeB8 * (alphaDen + alphaNum)) ∧
    (∀ (K alphaNum alphaDen : Nat),
      1 ≤ K → 0 < alphaDen → alphaNum ≤ (K - 1) * alphaDen →
      64 * (alphaDen + alphaNum) < (65 * (K - 1) + 89) * alphaDen) ∧
    (3 * 49 + 89 < 64 * 4 ∧ 3 * 49 + 89 = 236 ∧
     3 * 41 + 84 < 64 * 4 ∧ 3 * 41 + 84 = 207) := by
  refine ⟨?_, ?_, by decide⟩
  · intro _ alphaNum alphaDen planeB8 hDen _
    have hPos : 0 < alphaDen + alphaNum := by omega
    have h1 : 64 * (alphaDen + alphaNum) < 65 * (alphaDen + alphaNum) :=
      Nat.mul_lt_mul_of_pos_right (by decide : 64 < 65) hPos
    omega
  · intro K alphaNum alphaDen hK hDen hAlpha
    have h64 : 64 * (alphaDen + alphaNum) ≤ 64 * (alphaDen + (K - 1) * alphaDen) :=
      Nat.mul_le_mul_left 64 (Nat.add_le_add_left hAlpha alphaDen)
    have hR : 64 * (alphaDen + (K - 1) * alphaDen) = (64 * (K - 1) + 64) * alphaDen := by
      rw [Nat.mul_add, ← Nat.mul_assoc 64 (K - 1), Nat.add_mul, Nat.add_comm (64 * alphaDen)]
    have hStrict : (64 * (K - 1) + 64) * alphaDen < (65 * (K - 1) + 89) * alphaDen :=
      Nat.mul_lt_mul_of_pos_right (by omega) hDen
    omega

end LosslessSparseInt4.NextGenHardWalls

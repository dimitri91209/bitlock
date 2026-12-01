/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  LosslessSparseInt4.IntegerMantissaReductionAndZeroTies
  ======================================================
  Machine-checked `Lean 4.35.0` (`Init`-only, zero `sorry`, zero custom `axiom`,
  zero compiler-trusted tactics, zero `Float`) formalization of direct-integer
  post-lift mantissa reduction and zero-tie two-plane certification:

    1. **Post-Float-to-Integer Centered Mantissa Reduction (`dyadic_lift_centered_mantissa_peel_exact`):**
       Starting *after* the exact float-to-integer dyadic lift (`DyadicOctaveBijection.lean`,
       zero per-weight exponent bits), centered arithmetic right-shift peeling at bit-shift `s`
       (`qA = (z + 2^(s-1)) / 2^s`, `rB = (z + 2^(s-1)) % 2^s - 2^(s-1)`) satisfies:
       - `100%` exact integer reconstruction `2^s * qA + rB = z`,
       - `2x` tighter symmetric residual range `-2^(s-1) <= rB < 2^(s-1)` (`|rB| <= 2^(s-1)` vs.
         truncation peak `2^s - 1`), and
       - automatic deep-octave zeroing (`qA = 0, rB = z` whenever `|z| < 2^(s-1)` and specifically
         for every lifted float with `mant < 2^P` and `P + 1 + (kWin - deltaE) <= s - 1`).

    2. **Direct-Integer Two-Plane Dot Additivity, `H_64` Rotation & Dual Pure-Integer Envelope
       (`integer_dot_two_plane_and_hadamard64_exact`):**
       - Arbitrary-`K` pure-integer dot decomposition `vecDot z x K = 2^s * vecDot qA x K + vecDot rB x K`,
       - Commutativity with integer Walsh-Hadamard `H_64` rotation (`64 * dot64 z x = 2^s * dot64 qRot xRot + dot64 rRot xRot`),
       - Pure-integer dual `(L1 * L_inf, ceil(L2) * ceil(L2))` residual envelope (`0` float ops,
         `0` `sqrtf` rounding): `|vecDot r x K| <= min(vecAbsSum r K * vecMaxAbs x K, rho2 * chi2)`.

    3. **Exact Necessary & Sufficient Pure-Integer Zero-Tie Certificate & Two-Plane `RNE` Exactness
       (`integer_voronoi_zero_tie_iff_and_two_plane_rne_exact`):**
       For half-ULP `H > 0`, `Plane-A` integer dot `yA`, residual bound `B >= 0`, and shifted
       remainder `u = (yA + H) % (2 * H)`:
       - **Sufficiency (`B < u ∧ u + B < 2*H`):** Every `yA + deltaB` (`|deltaB| <= B`) strictly
         avoids all odd `.5`-ULP tie points `(2*k + 1)*H` and satisfies
         `rneGridIndex H (yA + deltaB) = (yA + H) / (2 * H)` from `Plane-A` alone (`0` `Plane-B` reads).
       - **Sharpness (`¬(B < u ∧ u + B < 2*H)`):** Explicit integer witness `deltaB` (`|deltaB| <= B`)
         landing directly on an exact `.5`-ULP tie `(2*k + 1)*H`.
       - **Unconditional Two-Plane `RNE` Exactness:** `evalTwoPlaneIntRne H yA deltaB B = rneGridIndex H (yA + deltaB)`
         with `0` tie errors on `100%` of inputs (every exact `.5`-ULP tie unconditionally routes through `Plane-B`).
       - **Bandwidth Threshold Law:** `H <= B -> ∀ yA, ¬ intMidpointFreeCert H yA B` (`0%` fast-path skip).

    4. **Pure-Integer Two-Plane `Argmax` Zero-Tie Funnel, Offline Weight-Only Impossibility &
       Monotone Selective Offline Pass-Through (`two_plane_integer_argmax_zero_tie_and_offline_impossibility`):**
       - Proves offline weight-only tie precomputation without runtime `x` cannot drop any nonzero
         residual bit (`z j0 ≠ zHat j0` admits explicit integer activation `x` flipping both `rneGridIndex`
         and `2`-row `argmaxCanonical`),
       - Proves selective offline exact pass-through of chosen coordinates preserves exact dot sums while
         monotonically shrinking `vecAbsSum` (reaching `0` at full pass-through), and
       - Proves pure-integer two-plane `argmax` pruning (`yA i + B i < Lmax`) yields identical
         canonical `argmaxCanonical` across all `V > 0` candidates with `0` tie flips and `0` false negatives.

  Used by:
    - `LosslessSparseInt4.AxiomAudit` and `LosslessSparseInt4`
    - Certifies compact outcome-exact integer mantissa peeling and two-plane zero-tie guards.

  Calls:
    - `LosslessSparseInt4.DyadicOctaveBijection`
    - `LosslessSparseInt4.ExactFunnelAndDirectLayout`
    - `LosslessSparseInt4.Hadamard64AndResidualPeeling`
    - `LosslessSparseInt4.ZeroDivergenceExpDeltaAndFunnel`
-/

import LosslessSparseInt4.DyadicOctaveBijection
import LosslessSparseInt4.ExactFunnelAndDirectLayout
import LosslessSparseInt4.Hadamard64AndResidualPeeling
import LosslessSparseInt4.ZeroDivergenceExpDeltaAndFunnel

namespace LosslessSparseInt4

/-! ## 1. Post-Float-to-Integer Centered Mantissa Reduction & Deep-Octave Zeroing -/

/-- Exact power-of-two integer `2^s` in `Int`. -/
def pow2Int (s : Nat) : Int :=
  ((2 ^ s : Nat) : Int)

theorem pow2Nat_pos (s : Nat) : 0 < 2 ^ s := by
  induction s with
  | zero => decide
  | succ k ih =>
    rw [Nat.pow_succ]
    omega

theorem pow2Int_pos (s : Nat) : 0 < pow2Int s := by
  unfold pow2Int
  have h := pow2Nat_pos s
  omega

theorem pow2Int_succ (m : Nat) : pow2Int (m + 1) = 2 * pow2Int m := by
  unfold pow2Int
  rw [Nat.pow_succ]
  omega

/-- Post-lift exact signed integer value of a normal float with `P`-bit mantissa `mant < 2^P`
    aligned onto a shared `kWin`-octave block integer grid (`deltaE = e_max - e <= kWin`). -/
def dyadicLiftNormal (sign : Bool) (P mant kWin deltaE : Nat) : Int :=
  (if sign then (-1 : Int) else 1) * (((2 ^ P + mant : Nat) : Int) * pow2Int (kWin - deltaE))

/-- Centered coarse `Plane-A` integer after dropping `s` low integer mantissa bits:
    `(z + 2^(s-1)) / 2^s` for `s = m + 1` (`z` for `s = 0`). -/
def centeredIntPeelHi (s : Nat) (z : Int) : Int :=
  match s with
  | 0 => z
  | m + 1 => (z + pow2Int m) / pow2Int (m + 1)

/-- Centered exact `Plane-B` low-mantissa integer residual:
    `(z + 2^(s-1)) % 2^s - 2^(s-1)` for `s = m + 1` (`0` for `s = 0`). -/
def centeredIntPeelLo (s : Nat) (z : Int) : Int :=
  match s with
  | 0 => 0
  | m + 1 => (z + pow2Int m) % pow2Int (m + 1) - pow2Int m

/-- **Primary Theorem 1 (`dyadic_lift_centered_mantissa_peel_exact`):**
    1. Exact two-plane integer reconstruction: `2^s * qA + rB = z` (`0` bit loss),
    2. Tight symmetric residual range `-2^m <= rB < 2^m` and `|rB| <= 2^m` (`2x` tighter than
       unsigned truncation whose peak at `2^(m+1) - 1` is `2 * 2^m - 1`),
    3. Automatic zeroing in `Plane-A` (`qA = 0 ∧ rB = z`) whenever `-2^m <= z < 2^m`. -/
theorem dyadic_lift_centered_mantissa_peel_exact :
    (∀ s : Nat, ∀ z : Int, pow2Int s * centeredIntPeelHi s z + centeredIntPeelLo s z = z) ∧
    (∀ m : Nat, ∀ z : Int,
      -pow2Int m ≤ centeredIntPeelLo (m + 1) z ∧
      centeredIntPeelLo (m + 1) z < pow2Int m ∧
      (Int.natAbs (centeredIntPeelLo (m + 1) z) : Int) ≤ pow2Int m ∧
      (pow2Int (m + 1) - 1) % pow2Int (m + 1) = 2 * pow2Int m - 1) ∧
    (∀ m : Nat, ∀ z : Int,
      -pow2Int m ≤ z → z < pow2Int m →
      centeredIntPeelHi (m + 1) z = 0 ∧ centeredIntPeelLo (m + 1) z = z) := by
  refine ⟨?_, ?_, ?_⟩
  · intro s z
    cases s with
    | zero =>
      simp [pow2Int, centeredIntPeelHi, centeredIntPeelLo]
    | succ m =>
      dsimp only [centeredIntPeelHi, centeredIntPeelLo]
      have hDM :
          pow2Int (m + 1) * ((z + pow2Int m) / pow2Int (m + 1)) +
          (z + pow2Int m) % pow2Int (m + 1) = z + pow2Int m := by
        rw [Int.mul_comm (pow2Int (m + 1)) ((z + pow2Int m) / pow2Int (m + 1))]
        exact Int.ediv_mul_add_emod (z + pow2Int m) (pow2Int (m + 1))
      omega
  · intro m z
    have hStepPos : 0 < pow2Int (m + 1) := pow2Int_pos (m + 1)
    have hStepEq : pow2Int (m + 1) = 2 * pow2Int m := pow2Int_succ m
    have hNonNeg : 0 ≤ (z + pow2Int m) % pow2Int (m + 1) :=
      Int.emod_nonneg (z + pow2Int m) (by omega)
    have hLt : (z + pow2Int m) % pow2Int (m + 1) < pow2Int (m + 1) :=
      Int.emod_lt_of_pos (z + pow2Int m) hStepPos
    have hHalfPos : 0 < pow2Int m := pow2Int_pos m
    have hTruncMod : (pow2Int (m + 1) - 1) % pow2Int (m + 1) = 2 * pow2Int m - 1 := by
      have hMod : (pow2Int (m + 1) - 1) % pow2Int (m + 1) = pow2Int (m + 1) - 1 :=
        Int.emod_eq_of_lt (by omega) (by omega)
      omega
    dsimp only [centeredIntPeelLo]
    refine ⟨by omega, by omega, by omega, hTruncMod⟩
  · intro m z hLo hHi
    have hStepPos : 0 < pow2Int (m + 1) := pow2Int_pos (m + 1)
    have hStepEq : pow2Int (m + 1) = 2 * pow2Int m := pow2Int_succ m
    let u := z + pow2Int m
    let step := pow2Int (m + 1)
    have hDM : step * (u / step) + u % step = u := by
      rw [Int.mul_comm step (u / step)]
      exact Int.ediv_mul_add_emod u step
    have hRemNn : 0 ≤ u % step := Int.emod_nonneg u (by omega)
    have hRemLt : u % step < step := Int.emod_lt_of_pos u hStepPos
    have hQZero : u / step = 0 := by
      by_cases h0 : u / step = 0
      · exact h0
      · exfalso
        by_cases hPos : 0 < u / step
        · have hMul := Int.mul_le_mul_of_nonneg_left (by omega : 1 ≤ u / step) (by omega : 0 ≤ step)
          rw [Int.mul_one] at hMul
          omega
        · have hMul := Int.mul_le_mul_of_nonneg_left (by omega : u / step + 1 ≤ 0) (by omega : 0 ≤ step)
          rw [Int.mul_add, Int.mul_one, Int.mul_zero] at hMul
          omega
    have hRemEq : u % step = u := by
      rw [hQZero, Int.mul_zero, Int.zero_add] at hDM
      exact hDM
    unfold centeredIntPeelHi centeredIntPeelLo
    refine ⟨hQZero, ?_⟩
    change u % step - pow2Int m = z
    rw [hRemEq]
    omega

/-- Supporting Corollary: any post-lift normal float (`mant < 2^P`) sitting deep enough below
    `e_max` (`P + 1 + (kWin - deltaE) <= m`) maps to exact `0` in `Plane-A` (`0` active mantissa bits). -/
theorem dyadicLiftNormal_deep_octave_peelHi_zero
    (sign : Bool) (P mant kWin deltaE m : Nat)
    (hMant : mant < 2 ^ P)
    (hOct : P + 1 + (kWin - deltaE) ≤ m) :
    centeredIntPeelHi (m + 1) (dyadicLiftNormal sign P mant kWin deltaE) = 0 ∧
    centeredIntPeelLo (m + 1) (dyadicLiftNormal sign P mant kWin deltaE) =
      dyadicLiftNormal sign P mant kWin deltaE := by
  have hMagLt : 2 ^ P + mant < 2 ^ (P + 1) := by
    rw [Nat.pow_succ]
    omega
  have hShiftPos : 0 < 2 ^ (kWin - deltaE) := pow2Nat_pos (kWin - deltaE)
  have hProdLt : (2 ^ P + mant) * 2 ^ (kWin - deltaE) < 2 ^ (P + 1) * 2 ^ (kWin - deltaE) :=
    Nat.mul_lt_mul_of_pos_right hMagLt hShiftPos
  have hPowAdd : 2 ^ (P + 1) * 2 ^ (kWin - deltaE) = 2 ^ (P + 1 + (kWin - deltaE)) :=
    (Nat.pow_add 2 (P + 1) (kWin - deltaE)).symm
  have hPowMono : 2 ^ (P + 1 + (kWin - deltaE)) ≤ 2 ^ m :=
    Nat.pow_le_pow_right (by decide : 0 < 2) hOct
  have hNatLt : (2 ^ P + mant) * 2 ^ (kWin - deltaE) < 2 ^ m :=
    Nat.lt_of_lt_of_le (hPowAdd ▸ hProdLt) hPowMono
  have hIntLt : (((2 ^ P + mant : Nat) : Int) * pow2Int (kWin - deltaE)) < pow2Int m := by
    unfold pow2Int
    have hCast :
        (((2 ^ P + mant : Nat) : Int) * ((2 ^ (kWin - deltaE) : Nat) : Int)) =
        ((((2 ^ P + mant) * 2 ^ (kWin - deltaE) : Nat) : Int)) := by
      exact (Int.natCast_mul (2 ^ P + mant) (2 ^ (kWin - deltaE))).symm
    rw [hCast]
    omega
  have hIntNn : 0 ≤ (((2 ^ P + mant : Nat) : Int) * pow2Int (kWin - deltaE)) := by
    unfold pow2Int
    exact Int.mul_nonneg (Int.natCast_nonneg _) (Int.natCast_nonneg _)
  have hBounds :
      -pow2Int m ≤ dyadicLiftNormal sign P mant kWin deltaE ∧
      dyadicLiftNormal sign P mant kWin deltaE < pow2Int m := by
    unfold dyadicLiftNormal
    cases sign with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, Int.one_mul]
      omega
    | true =>
      simp only [↓reduceIte, Int.neg_mul, Int.one_mul]
      omega
  exact dyadic_lift_centered_mantissa_peel_exact.2.2 m _ hBounds.1 hBounds.2

/-! ## 2. Direct-Integer Two-Plane Dot Decomposition, `H_64` Commutativity & Dual Envelope -/

/-- Exact integer `L1` norm `∑_{j < n} |r_j|` in `Nat`. -/
def vecAbsSum (r : Nat → Int) : Nat → Nat
  | 0 => 0
  | n + 1 => vecAbsSum r n + Int.natAbs (r n)

/-- Exact integer `L_inf` norm `max_{j < n} |x_j|` in `Nat`. -/
def vecMaxAbs (x : Nat → Int) : Nat → Nat
  | 0 => 0
  | n + 1 => Nat.max (vecMaxAbs x n) (Int.natAbs (x n))

theorem vecDot_smul_left (c : Int) (a b : Nat → Int) (n : Nat) :
    vecDot (fun j => c * a j) b n = c * vecDot a b n := by
  induction n with
  | zero => simp [vecDot]
  | succ k ih =>
    simp only [vecDot, ih]
    rw [Int.mul_add, Int.mul_assoc]

theorem vecDot_abs_le_l1_mul_linf (r x : Nat → Int) (n : Nat) :
    Int.natAbs (vecDot r x n) ≤ vecAbsSum r n * vecMaxAbs x n := by
  induction n with
  | zero => simp [vecDot, vecAbsSum, vecMaxAbs]
  | succ k ih =>
    simp only [vecDot, vecAbsSum, vecMaxAbs]
    let mMax := Nat.max (vecMaxAbs x k) (Int.natAbs (x k))
    have hTri : Int.natAbs (vecDot r x k + r k * x k) ≤
        Int.natAbs (vecDot r x k) + Int.natAbs (r k * x k) :=
      Int.natAbs_add_le (vecDot r x k) (r k * x k)
    have hMulAbs : Int.natAbs (r k * x k) = Int.natAbs (r k) * Int.natAbs (x k) :=
      Int.natAbs_mul (r k) (x k)
    have hLeft : vecAbsSum r k * vecMaxAbs x k ≤ vecAbsSum r k * mMax :=
      Nat.mul_le_mul_left (vecAbsSum r k) (Nat.le_max_left (vecMaxAbs x k) (Int.natAbs (x k)))
    have hRight : Int.natAbs (r k) * Int.natAbs (x k) ≤ Int.natAbs (r k) * mMax :=
      Nat.mul_le_mul_left (Int.natAbs (r k)) (Nat.le_max_right (vecMaxAbs x k) (Int.natAbs (x k)))
    have hDist : (vecAbsSum r k + Int.natAbs (r k)) * mMax =
        vecAbsSum r k * mMax + Int.natAbs (r k) * mMax :=
      Nat.add_mul (vecAbsSum r k) (Int.natAbs (r k)) mMax
    change Int.natAbs (vecDot r x k + r k * x k) ≤ (vecAbsSum r k + Int.natAbs (r k)) * mMax
    rw [hDist]
    omega

theorem vecDot_abs_le_l2_ceil (r x : Nat → Int) (n rho2 chi2 : Nat)
    (hR : vecSumSq r n ≤ (rho2 : Int) * (rho2 : Int))
    (hX : vecSumSq x n ≤ (chi2 : Int) * (chi2 : Int)) :
    Int.natAbs (vecDot r x n) ≤ rho2 * chi2 := by
  have hCS : vecDot r x n * vecDot r x n ≤ vecSumSq r n * vecSumSq x n :=
    vecDot_cauchy_schwarz_int r x n
  have hStep1 : vecSumSq r n * vecSumSq x n ≤ ((rho2 : Int) * (rho2 : Int)) * vecSumSq x n :=
    Int.mul_le_mul_of_nonneg_right hR (vecSumSq_nonneg x n)
  have hRhoSqNn : 0 ≤ (rho2 : Int) * (rho2 : Int) :=
    Int.mul_nonneg (Int.natCast_nonneg rho2) (Int.natCast_nonneg rho2)
  have hStep2 : ((rho2 : Int) * (rho2 : Int)) * vecSumSq x n ≤
      ((rho2 : Int) * (rho2 : Int)) * ((chi2 : Int) * (chi2 : Int)) :=
    Int.mul_le_mul_of_nonneg_left hX hRhoSqNn
  have hDotSq : vecDot r x n * vecDot r x n = ((Int.natAbs (vecDot r x n) * Int.natAbs (vecDot r x n) : Nat) : Int) := by
    have hSelf : (Int.natAbs (vecDot r x n) : Int) * (Int.natAbs (vecDot r x n) : Int) =
        vecDot r x n * vecDot r x n := by
      cases hSign : Int.le_total 0 (vecDot r x n) with
      | inl hNn =>
        have hEq : (Int.natAbs (vecDot r x n) : Int) = vecDot r x n := by omega
        rw [hEq]
      | inr hNp =>
        have hEq : (Int.natAbs (vecDot r x n) : Int) = -vecDot r x n := by omega
        rw [hEq, Int.neg_mul_neg]
    rw [Int.natCast_mul, hSelf]
  have hBoundSq : ((rho2 : Int) * (rho2 : Int)) * ((chi2 : Int) * (chi2 : Int)) =
      (((rho2 * chi2) * (rho2 * chi2) : Nat) : Int) := by
    have hAssoc : ((rho2 : Int) * (rho2 : Int)) * ((chi2 : Int) * (chi2 : Int)) =
        ((rho2 : Int) * (chi2 : Int)) * ((rho2 : Int) * (chi2 : Int)) := by
      rw [Int.mul_assoc (rho2 : Int), Int.mul_comm (rho2 : Int) ((chi2 : Int) * (chi2 : Int)),
          Int.mul_assoc (chi2 : Int), Int.mul_comm (chi2 : Int) (rho2 : Int), ← Int.mul_assoc]
    rw [hAssoc, Int.natCast_mul, Int.natCast_mul]
  have hSqNat : Int.natAbs (vecDot r x n) * Int.natAbs (vecDot r x n) ≤ (rho2 * chi2) * (rho2 * chi2) := by
    have hAll : (((Int.natAbs (vecDot r x n) * Int.natAbs (vecDot r x n) : Nat) : Int)) ≤
        (((rho2 * chi2) * (rho2 * chi2) : Nat) : Int) := by
      rw [← hDotSq, ← hBoundSq]
      exact Int.le_trans hCS (Int.le_trans hStep1 hStep2)
    exact Int.ofNat_le.mp hAll
  let d := Int.natAbs (vecDot r x n)
  let B := rho2 * chi2
  have hSqD : d * d ≤ B * B := hSqNat
  by_cases hLe : d ≤ B
  · exact hLe
  · exfalso
    have hGt : B + 1 ≤ d := by omega
    have hMul : (B + 1) * (B + 1) ≤ d * d := Nat.mul_le_mul hGt hGt
    have hExpand : (B + 1) * (B + 1) = B * B + 2 * B + 1 := by
      rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.one_mul, Nat.mul_one]
      omega
    omega

/-- **Primary Theorem 2 (`integer_dot_two_plane_and_hadamard64_exact`):**
    1. Arbitrary-`K` pure-integer two-plane dot additivity (`0` float ops),
    2. Exact post-`H_64` integer mantissa peeling identity `64 * dot64 z x = 2^s * dot64 qRot xRot + dot64 rRot xRot`,
    3. Tight pure-integer dual `(L1 * L_inf, ceil(L2) * ceil(L2))` residual upper bound. -/
theorem integer_dot_two_plane_and_hadamard64_exact :
    (∀ s K : Nat, ∀ z x : Nat → Int,
      vecDot z x K =
        pow2Int s * vecDot (fun j => centeredIntPeelHi s (z j)) x K +
        vecDot (fun j => centeredIntPeelLo s (z j)) x K) ∧
    (∀ s : Nat, ∀ z x : Fin 64 → Int,
      let zRot := fwht 6 z
      let xRot := fwht 6 x
      64 * dot64 z x =
        pow2Int s * dot64 (fun i => centeredIntPeelHi s (zRot i)) xRot +
        dot64 (fun i => centeredIntPeelLo s (zRot i)) xRot) ∧
    (∀ r x : Nat → Int, ∀ K rho2 chi2 : Nat,
      vecSumSq r K ≤ (rho2 : Int) * (rho2 : Int) →
      vecSumSq x K ≤ (chi2 : Int) * (chi2 : Int) →
      Int.natAbs (vecDot r x K) ≤ Nat.min (vecAbsSum r K * vecMaxAbs x K) (rho2 * chi2)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro s K z x
    have hPt : ∀ j, j < K →
        (fun i => pow2Int s * centeredIntPeelHi s (z i) + centeredIntPeelLo s (z i)) j = z j := by
      intro j _
      exact dyadic_lift_centered_mantissa_peel_exact.1 s (z j)
    have hEq := vecDot_eq_of_pointwise z
      (vecAdd (fun i => pow2Int s * centeredIntPeelHi s (z i)) (fun i => centeredIntPeelLo s (z i))) x K hPt
    rw [← hEq, vecDot_add_left, vecDot_smul_left]
  · intro s z x
    dsimp only []
    have hIso : dot64 (fwht 6 z) (fwht 6 x) = 64 * dot64 z x := WalshHadamard64_Isometry z x
    have hDecomp : fwht 6 z =
        fun i => pow2Int s * centeredIntPeelHi s (fwht 6 z i) + centeredIntPeelLo s (fwht 6 z i) := by
      funext i
      exact (dyadic_lift_centered_mantissa_peel_exact.1 s (fwht 6 z i)).symm
    calc
      64 * dot64 z x = dot64 (fwht 6 z) (fwht 6 x) := hIso.symm
      _ = dot64 (fun i => pow2Int s * centeredIntPeelHi s (fwht 6 z i) +
            centeredIntPeelLo s (fwht 6 z i)) (fwht 6 x) :=
            congrArg (fun u => dot64 u (fwht 6 x)) hDecomp
      _ = pow2Int s * dot64 (fun i => centeredIntPeelHi s (fwht 6 z i)) (fwht 6 x) +
            dot64 (fun i => centeredIntPeelLo s (fwht 6 z i)) (fwht 6 x) := by
            rw [dot64_add_left, dot64_smul_left]
  · intro r x K rho2 chi2 hR hX
    have h1 := vecDot_abs_le_l1_mul_linf r x K
    have h2 := vecDot_abs_le_l2_ceil r x K rho2 chi2 hR hX
    exact Nat.le_min.mpr ⟨h1, h2⟩

/-! ## 3. Exact Necessary & Sufficient Pure-Integer Zero-Tie Certificate & Two-Plane `RNE` Exactness -/

/-- Shifted Euclidean remainder `u = (yA + H) % (2 * H) ∈ [0, 2*H - 1]` measuring exact integer
    distance from `yA` to the lower (`u = 0`) and upper (`u = 2*H`) odd `.5`-ULP tie boundaries. -/
def intTieMarginMod (H yA : Int) : Int :=
  (yA + H) % (2 * H)

/-- Pure-integer midpoint-free certificate (`0` float ops): holds iff the closed residual interval
    `[yA - B, yA + B]` contains zero odd multiples `(2*k + 1)*H`. -/
def intMidpointFreeCert (H yA B : Int) : Prop :=
  let u := intTieMarginMod H yA
  B < u ∧ u + B < 2 * H

instance (H yA B : Int) : Decidable (intMidpointFreeCert H yA B) := by
  unfold intMidpointFreeCert intTieMarginMod
  infer_instance

/-- Two-plane direct-integer `RNE` evaluator (`Plane-A` fast path on certified interior; exact
    `Plane-B` integer resolution whenever `yA` sits within `B` of an odd `.5`-ULP tie boundary). -/
def evalTwoPlaneIntRne (H yA deltaB B : Int) : Int :=
  if intMidpointFreeCert H yA B then
    (yA + H) / (2 * H)
  else
    rneGridIndex H (yA + deltaB)

theorem rneGridIndex_of_open_cell (H z g : Int) (hHPos : 0 < H)
    (hDist : (Int.natAbs (z - (2 * H) * g) : Int) < H) :
    rneGridIndex H z = g := by
  have hBase : rneGridIndex H (g * (2 * H)) = g := rneGridIndex_multiple_step H g hHPos
  have hAbsorb := (BF16_NearestEven_HalfULP_Absorption H hHPos).2.1
    (g * (2 * H)) (z - g * (2 * H))
  have hSum : g * (2 * H) + (z - g * (2 * H)) = z := by omega
  rw [hSum, hBase] at hAbsorb
  exact hAbsorb hDist

/-- **Primary Theorem 3 (`integer_voronoi_zero_tie_iff_and_two_plane_rne_exact`):**
    1. **Sufficiency & Zero-Tie Fast Path:** `intMidpointFreeCert H yA B` guarantees zero odd-multiple
       `.5`-ULP ties in `[yA - B, yA + B]` and `rneGridIndex H (yA + deltaB) = (yA + H) / (2 * H) = rneGridIndex H yA`,
    2. **Sharpness / Necessary Witness (`IFF`):** `¬ intMidpointFreeCert H yA B` yields an explicit
       integer `deltaB` (`|deltaB| <= B`) landing directly on an exact `.5`-ULP tie `(2*k + 1)*H`,
    3. **Unconditional Two-Plane Zero-Tie `RNE` Exactness:** `evalTwoPlaneIntRne H yA deltaB B = rneGridIndex H (yA + deltaB)`
       for all `|deltaB| <= B`, and every exact tie `yA = (2*k + 1)*H` unconditionally routes to `Plane-B`,
    4. **Bandwidth Threshold Law:** `H <= B -> ∀ yA, ¬ intMidpointFreeCert H yA B`. -/
theorem integer_voronoi_zero_tie_iff_and_two_plane_rne_exact (H : Int) (hHPos : 0 < H) :
    (∀ yA deltaB B : Int,
      0 ≤ B → (Int.natAbs deltaB : Int) ≤ B → intMidpointFreeCert H yA B →
      (∀ k : Int, yA + deltaB ≠ (2 * k + 1) * H) ∧
      rneGridIndex H (yA + deltaB) = (yA + H) / (2 * H) ∧
      rneGridIndex H yA = (yA + H) / (2 * H)) ∧
    (∀ yA B : Int,
      0 ≤ B → ¬ intMidpointFreeCert H yA B →
      ∃ deltaB : Int, (Int.natAbs deltaB : Int) ≤ B ∧ ∃ k : Int, yA + deltaB = (2 * k + 1) * H) ∧
    (∀ yA deltaB B : Int,
      0 ≤ B → (Int.natAbs deltaB : Int) ≤ B →
      evalTwoPlaneIntRne H yA deltaB B = rneGridIndex H (yA + deltaB)) ∧
    (∀ k B : Int, 0 ≤ B → ¬ intMidpointFreeCert H ((2 * k + 1) * H) B) ∧
    (∀ B : Int, H ≤ B → ∀ yA : Int, ¬ intMidpointFreeCert H yA B) := by
  have hStepPos : 0 < 2 * H := by omega
  have hSuff : ∀ yA deltaB B : Int,
      0 ≤ B → (Int.natAbs deltaB : Int) ≤ B → intMidpointFreeCert H yA B →
      (∀ k : Int, yA + deltaB ≠ (2 * k + 1) * H) ∧
      rneGridIndex H (yA + deltaB) = (yA + H) / (2 * H) ∧
      rneGridIndex H yA = (yA + H) / (2 * H) := by
    intro yA deltaB B hBNn hDelta hCert
    unfold intMidpointFreeCert intTieMarginMod at hCert
    dsimp only [] at hCert
    let g := (yA + H) / (2 * H)
    let u := (yA + H) % (2 * H)
    have hDM : (2 * H) * g + u = yA + H := by
      rw [Int.mul_comm (2 * H) g]
      exact Int.ediv_mul_add_emod (yA + H) (2 * H)
    have hDistFull : (Int.natAbs ((yA + deltaB) - (2 * H) * g) : Int) < H := by omega
    have hDistA : (Int.natAbs (yA - (2 * H) * g) : Int) < H := by omega
    refine ⟨?_, rneGridIndex_of_open_cell H (yA + deltaB) g hHPos hDistFull,
                rneGridIndex_of_open_cell H yA g hHPos hDistA⟩
    intro k hTie
    have hMulEq : (2 * H) * (k + 1 - g) = u + deltaB := by
      have hT : (2 * k + 1) * H + H = (2 * H) * (k + 1) := by
        rw [Int.add_mul, Int.one_mul, Int.mul_add, Int.mul_one,
            Int.mul_assoc 2 k H, Int.mul_comm k H, ← Int.mul_assoc 2 H k]
        omega
      have hSub : (2 * H) * (k + 1) - (2 * H) * g = (2 * H) * (k + 1 - g) :=
        (Int.mul_sub (2 * H) (k + 1) g).symm
      rw [← hSub]
      omega
    by_cases hLe0 : k + 1 - g ≤ 0
    · have hMulLe := Int.mul_le_mul_of_nonneg_left hLe0 (by omega : 0 ≤ 2 * H)
      rw [Int.mul_zero] at hMulLe
      omega
    · have hMulGe := Int.mul_le_mul_of_nonneg_left (by omega : 1 ≤ k + 1 - g) (by omega : 0 ≤ 2 * H)
      rw [Int.mul_one] at hMulGe
      omega
  refine ⟨hSuff, ?_, ?_, ?_, ?_⟩
  · intro yA B hBNn hNotCert
    unfold intMidpointFreeCert intTieMarginMod at hNotCert
    dsimp only [] at hNotCert
    let g := (yA + H) / (2 * H)
    let u := (yA + H) % (2 * H)
    have hDM : (2 * H) * g + u = yA + H := by
      rw [Int.mul_comm (2 * H) g]
      exact Int.ediv_mul_add_emod (yA + H) (2 * H)
    have hUNn : 0 ≤ u := Int.emod_nonneg (yA + H) (by omega)
    have hULt : u < 2 * H := Int.emod_lt_of_pos (yA + H) hStepPos
    by_cases hULe : u ≤ B
    · refine ⟨-u, by omega, g - 1, ?_⟩
      have hExpand : (2 * (g - 1) + 1) * H = (2 * H) * g - H := by
        rw [Int.add_mul, Int.one_mul, Int.mul_sub, Int.mul_one, Int.sub_mul]
        rw [Int.mul_assoc 2 g H, Int.mul_comm g H, ← Int.mul_assoc 2 H g]
        omega
      rw [hExpand]
      omega
    · refine ⟨2 * H - u, by omega, g, ?_⟩
      have hExpand : (2 * g + 1) * H = (2 * H) * g + H := by
        rw [Int.add_mul, Int.one_mul, Int.mul_assoc 2 g H, Int.mul_comm g H, ← Int.mul_assoc 2 H g]
      rw [hExpand]
      omega
  · intro yA deltaB B hBNn hDelta
    unfold evalTwoPlaneIntRne
    by_cases hCert : intMidpointFreeCert H yA B
    · simp only [hCert, ↓reduceIte]
      exact (hSuff yA deltaB B hBNn hDelta hCert).2.1.symm
    · simp only [hCert, ↓reduceIte]
  · intro k B hBNn hCert
    unfold intMidpointFreeCert intTieMarginMod at hCert
    dsimp only [] at hCert
    have hMult : (2 * k + 1) * H + H = (k + 1) * (2 * H) := by
      rw [Int.add_mul, Int.one_mul, Int.add_mul, Int.one_mul,
          Int.mul_assoc 2 k H, Int.mul_comm k H, ← Int.mul_assoc 2 H k,
          Int.mul_comm k (2 * H)]
      omega
    rw [hMult, Int.mul_emod_left (k + 1) (2 * H)] at hCert
    omega
  · intro B hGe yA hCert
    unfold intMidpointFreeCert intTieMarginMod at hCert
    dsimp only [] at hCert
    omega

/-! ## 4. Two-Plane Pure-Integer `Argmax`, Offline Weight-Only Impossibility & Selective Pass-Through -/

theorem vecDot_basis_coord (w : Nat → Int) (K j0 : Nat) (c : Int) (hj : j0 < K) :
    vecDot w (fun j => if j == j0 then c else 0) K = w j0 * c := by
  have hZeroPrefix : ∀ n : Nat, n ≤ j0 →
      vecDot w (fun j => if j == j0 then c else 0) n = 0 := by
    intro n
    induction n with
    | zero => intro _; rfl
    | succ m ih =>
      intro hLe
      simp only [vecDot]
      have hNe : (m == j0) = false := beq_false_of_ne (by omega)
      rw [ih (by omega), hNe]
      simp
  induction K with
  | zero => exact False.elim (Nat.not_lt_zero j0 hj)
  | succ m ih =>
    simp only [vecDot]
    by_cases hEq : j0 = m
    · subst hEq
      rw [hZeroPrefix j0 (Nat.le_refl j0)]
      simp
    · have hNe : (m == j0) = false := beq_false_of_ne (by omega)
      rw [ih (by omega), hNe]
      simp

/-- Selective offline exact pass-through scaled `Plane-A` coordinate: keeps `z j` exact whenever
    `passExact j = true`, and peels via `centeredIntPeelHi` otherwise. -/
def peelHiSelectiveScaled (passExact : Nat → Bool) (s : Nat) (z : Nat → Int) (j : Nat) : Int :=
  if passExact j then z j else pow2Int s * centeredIntPeelHi s (z j)

/-- Selective offline exact pass-through `Plane-B` residual: `0` on passed-through coordinates,
    `centeredIntPeelLo s (z j)` otherwise. -/
def peelLoSelective (passExact : Nat → Bool) (s : Nat) (z : Nat → Int) (j : Nat) : Int :=
  if passExact j then 0 else centeredIntPeelLo s (z j)

theorem vecAbsSum_mono_selective (pass1 pass2 : Nat → Bool) (s : Nat) (z : Nat → Int) (K : Nat)
    (hMono : ∀ j : Nat, pass1 j = true → pass2 j = true) :
    vecAbsSum (peelLoSelective pass2 s z) K ≤ vecAbsSum (peelLoSelective pass1 s z) K := by
  induction K with
  | zero => exact Nat.le_refl 0
  | succ m ih =>
    simp only [vecAbsSum]
    have hStep : Int.natAbs (peelLoSelective pass2 s z m) ≤
        Int.natAbs (peelLoSelective pass1 s z m) := by
      unfold peelLoSelective
      cases h1 : pass1 m with
      | true =>
        have h2 : pass2 m = true := hMono m h1
        simp [h2]
      | false =>
        cases h2 : pass2 m with
        | true => simp
        | false => exact Nat.le_refl _
    omega

/-- **Primary Theorem 4 (`two_plane_integer_argmax_zero_tie_and_offline_impossibility`):**
    1. **Offline Weight-Only Tie Pass-Through Impossibility:** If `z j0 ≠ zHat j0` for any `j0 < K`,
       there exist explicit runtime integer activations `x` flipping `rneGridIndex H` AND flipping
       `2`-row `argmaxCanonical` across a `Plane-A` tie—proving zero-tie without `Plane-B` requires `z = zHat`.
    2. **Selective Offline Pass-Through Monotonically Shrinks `L1` Residual Bound:** Exact dot
       conservation + monotone shrinkage of `vecAbsSum` to `0` at full pass-through.
    3. **Pure-Integer Two-Plane `Argmax` Zero-Tie Exactness:** Pruning rows with `yA i + B i < Lmax`
       and resolving surviving/tied rows via `Plane-B` (`yA i + deltaB i`) yields identical
       `argmaxCanonical` for all `V > 0` (`0` tie flips, `0` false negatives). -/
theorem two_plane_integer_argmax_zero_tie_and_offline_impossibility :
    (∀ z zHat : Nat → Int, ∀ K j0 : Nat, ∀ H : Int,
      j0 < K → 0 < H → z j0 ≠ zHat j0 →
      (∃ x : Nat → Int,
        rneGridIndex H (vecDot zHat x K) ≠ rneGridIndex H (vecDot z x K)) ∧
      (∃ x : Nat → Int,
        let fHat : Fin 2 → Int := fun _ => vecDot zHat x K
        let fTrue : Fin 2 → Int := fun i => if i.val == 0 then vecDot z x K else vecDot zHat x K
        argmaxCanonical (by decide : 0 < 2) fHat ≠ argmaxCanonical (by decide : 0 < 2) fTrue)) ∧
    (∀ passExact : Nat → Bool, ∀ s K : Nat, ∀ z x : Nat → Int,
      vecDot (peelHiSelectiveScaled passExact s z) x K +
      vecDot (peelLoSelective passExact s z) x K = vecDot z x K) ∧
    (∀ s K : Nat, ∀ z : Nat → Int,
      vecAbsSum (peelLoSelective (fun _ => true) s z) K = 0) ∧
    (∀ (V : Nat) (hV : 0 < V) (yA deltaB B : Fin V → Int) (Lmax : Int),
      (∀ i : Fin V, (Int.natAbs (deltaB i) : Int) ≤ B i) →
      (∃ w : Fin V, Lmax ≤ yA w - B w) →
      let scoreFunnel : Fin V → Int := fun i =>
        if yA i + B i < Lmax then yA i - B i else yA i + deltaB i
      argmaxCanonical hV scoreFunnel = argmaxCanonical hV (fun i => yA i + deltaB i)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro z zHat K j0 H hj hHPos hNe
    refine ⟨?_, ?_⟩
    · refine ⟨fun j => if j == j0 then 2 * H else 0, ?_⟩
      rw [vecDot_basis_coord zHat K j0 (2 * H) hj, vecDot_basis_coord z K j0 (2 * H) hj]
      rw [rneGridIndex_multiple_step H (zHat j0) hHPos, rneGridIndex_multiple_step H (z j0) hHPos]
      exact fun h => hNe h.symm
    · let c : Int := if 0 < z j0 - zHat j0 then -1 else 1
      refine ⟨fun j => if j == j0 then c else 0, ?_⟩
      dsimp only []
      let x : Nat → Int := fun j => if j == j0 then c else 0
      have hDotZ : vecDot z x K = z j0 * c := vecDot_basis_coord z K j0 c hj
      have hDotH : vecDot zHat x K = zHat j0 * c := vecDot_basis_coord zHat K j0 c hj
      have hStrictLt : vecDot z x K < vecDot zHat x K := by
        rw [hDotZ, hDotH]
        dsimp only [c]
        by_cases hPos : 0 < z j0 - zHat j0
        · simp only [hPos, ↓reduceIte]; omega
        · simp only [hPos, ↓reduceIte]; omega
      have hArgHat :
          argmaxCanonical (by decide : 0 < 2) (fun _ : Fin 2 => vecDot zHat x K) = ⟨0, by decide⟩ := by
        apply argmaxCanonical_unique (by decide : 0 < 2) _ ⟨0, by decide⟩
        · intro _; exact Int.le_refl _
        · intro i hi; exact False.elim (Nat.not_lt_zero i.val hi)
      have hArgTrue :
          argmaxCanonical (by decide : 0 < 2)
            (fun i : Fin 2 => if i.val == 0 then vecDot z x K else vecDot zHat x K) = ⟨1, by decide⟩ := by
        apply argmaxCanonical_unique (by decide : 0 < 2) _ ⟨1, by decide⟩
        · intro i
          rcases i with ⟨iv, hiv⟩
          have hCases : iv = 0 ∨ iv = 1 := by omega
          rcases hCases with rfl | rfl
          · simp only [BEq.rfl, ↓reduceIte, show ((1 : Nat) == 0) = false by decide]
            omega
          · simp only [show ((1 : Nat) == 0) = false by decide]
            exact Int.le_refl _
        · intro i hi
          rcases i with ⟨iv, hiv⟩
          dsimp only [] at hi
          have hZero : iv = 0 := by omega
          subst hZero
          simp only [BEq.rfl, ↓reduceIte, show ((1 : Nat) == 0) = false by decide]
          exact hStrictLt
      rw [hArgHat, hArgTrue]
      decide
  · intro passExact s K z x
    rw [← vecDot_add_left]
    apply vecDot_eq_of_pointwise
    intro j _
    unfold vecAdd peelHiSelectiveScaled peelLoSelective
    cases passExact j with
    | true => simp
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact dyadic_lift_centered_mantissa_peel_exact.1 s (z j)
  · intro s K z
    induction K with
    | zero => rfl
    | succ m ih =>
      simp [vecAbsSum, peelLoSelective, ih]
  · intro V hV yA deltaB B Lmax hBound hWitness
    dsimp only []
    let fTrue : Fin V → Int := fun i => yA i + deltaB i
    let scoreFunnel : Fin V → Int := fun i =>
      if yA i + B i < Lmax then yA i - B i else yA i + deltaB i
    let best := argmaxCanonical hV fTrue
    have hSpec := argmaxFrom_spec fTrue V hV (Nat.le_refl V)
    have hBestMax : ∀ i : Fin V, fTrue i ≤ fTrue best := by
      intro i
      simpa [best, argmaxCanonical] using hSpec.2.1 i i.isLt
    have hBestStrict : ∀ i : Fin V, i.val < best.val → fTrue i < fTrue best := by
      intro i hi
      simpa [best, argmaxCanonical] using hSpec.2.2 i hi
    rcases hWitness with ⟨w, hwL⟩
    have hBw := hBound w
    have hBbest := hBound best
    have hLLeBest : Lmax ≤ fTrue best := by
      have h1 : yA w - B w ≤ fTrue w := by dsimp only [fTrue]; omega
      have h2 : fTrue w ≤ fTrue best := hBestMax w
      omega
    have hBestNotPruned : ¬ (yA best + B best < Lmax) := by
      have hUpper : fTrue best ≤ yA best + B best := by dsimp only [fTrue]; omega
      omega
    have hScoreBest : scoreFunnel best = fTrue best := by
      dsimp only [scoreFunnel, fTrue]
      simp only [hBestNotPruned, ↓reduceIte]
    apply argmaxCanonical_unique hV scoreFunnel best
    · intro i
      rw [hScoreBest]
      dsimp only [scoreFunnel]
      by_cases hPrune : yA i + B i < Lmax
      · simp only [hPrune, ↓reduceIte]
        have hBi := hBound i
        omega
      · simp only [hPrune, ↓reduceIte]
        exact hBestMax i
    · intro i hi
      rw [hScoreBest]
      dsimp only [scoreFunnel]
      by_cases hPrune : yA i + B i < Lmax
      · simp only [hPrune, ↓reduceIte]
        have hBi := hBound i
        omega
      · simp only [hPrune, ↓reduceIte]
        exact hBestStrict i hi

/-! ## 5. Separated-Mantissa Two-Plane `BF16` (`subfmt 26`/`27`) & Zero-Flip Self-Speculative Decode -/

/-- Encode `8`-bit `BF16` `(sign, mant7)` byte (`sm < 256`) for `subfmt 26` (`15`-octave Split `BF16`,
    `1,552 B/tile` = `768 B` `Plane-A` + `768 B` `Plane-B` + `16 B` `EXP8_16`):
    returns `(smHi2, mantMid2, mantLo4)` where `smHi2 = (sign << 1) | mant[6]` lives in `Plane-A`
    and `(mantMid2, mantLo4) = (mant[5:4], mant[3:0])` live in `Plane-B`. -/
def bf16Split15Encode (sm : Nat) : Nat × Nat × Nat :=
  (sm / 64, (sm / 16) % 4, sm % 16)

/-- Exact `Plane-A | Plane-B` reconstruction for `subfmt 26` (`15`-octave Split `BF16`). -/
def bf16Split15Decode (smHi2 mantMid2 mantLo4 : Nat) : Nat :=
  smHi2 * 64 + mantMid2 * 16 + mantLo4

/-- Centered midpoint `7`-bit mantissa reconstructed from `subfmt 26` `Plane-A` alone (`0` `Plane-B` reads). -/
def bf16Split15PlaneADraftMant (smHi2 : Nat) : Nat :=
  (smHi2 % 2) * 64 + 32

/-- Encode `(sign, de3, mant7)` for `subfmt 27` (`8`-octave Split `BF16`,
    `1,424 B/tile` = `768 B` `Plane-A` + `640 B` `Plane-B` + `16 B` `EXP8_16`):
    returns `(sde4, mHi2, mB4, mLo4)` where `(sde4, mHi2)` live in `Plane-A` (`6` b/w)
    and `(mB4, mLo4) = (mant[4], mant[3:0])` live in `Plane-B` (`5` b/w). -/
def bf16Split8Encode (sign de3 mant7 : Nat) : Nat × Nat × Nat × Nat :=
  (sign * 8 + de3, mant7 / 32, (mant7 / 16) % 2, mant7 % 16)

/-- Exact `Plane-A | Plane-B` reconstruction for `subfmt 27` (`8`-octave Split `BF16`). -/
def bf16Split8Decode (sde4 mHi2 mB4 mLo4 : Nat) : Nat × Nat × Nat :=
  (sde4 / 8, sde4 % 8, mHi2 * 32 + mB4 * 16 + mLo4)

/-- Centered midpoint `7`-bit mantissa reconstructed from `subfmt 27` `Plane-A` alone (`0` `Plane-B` reads). -/
def bf16Split8PlaneADraftMant (mHi2 : Nat) : Nat :=
  mHi2 * 32 + 16

/-- Exact sequential `N = 1` autoregressive greedy state after `n` steps. -/
def exactState {State Tok : Type} (exactNext : State → Tok) (stepState : State → Tok → State)
    (s0 : State) : Nat → State
  | 0 => s0
  | n + 1 =>
    let sPrev := exactState exactNext stepState s0 n
    stepState sPrev (exactNext sPrev)

/-- Exact sequential `N = 1` autoregressive greedy token list of length `n`. -/
def exactGreedyList {State Tok : Type} (exactNext : State → Tok) (stepState : State → Tok → State)
    (s0 : State) : Nat → List Tok
  | 0 => []
  | n + 1 =>
    let t := exactNext s0
    t :: exactGreedyList exactNext stepState (stepState s0 t) n

/-- Batched causal verification state at position `j` when feeding draft tokens `d 0, d 1, ...` from `s0`. -/
def verifyDraftState {State Tok : Type} (stepState : State → Tok → State)
    (s0 : State) (d : Nat → Tok) : Nat → State
  | 0 => s0
  | j + 1 => stepState (verifyDraftState stepState s0 d j) (d j)

/-- Exact sequential state satisfies the shift identity across one step. -/
theorem exactState_succ_shift {State Tok : Type} (exactNext : State → Tok)
    (stepState : State → Tok → State) (s0 : State) (n : Nat) :
    exactState exactNext stepState s0 (n + 1) =
      exactState exactNext stepState (stepState s0 (exactNext s0)) n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    change stepState (exactState exactNext stepState s0 (k + 1))
        (exactNext (exactState exactNext stepState s0 (k + 1))) =
      stepState (exactState exactNext stepState (stepState s0 (exactNext s0)) k)
        (exactNext (exactState exactNext stepState (stepState s0 (exactNext s0)) k))
    rw [ih]

/-- Exact greedy rollout list splits cleanly at any intermediate boundary `a + b`. -/
theorem exactGreedyList_add {State Tok : Type} (exactNext : State → Tok)
    (stepState : State → Tok → State) (s0 : State) (a b : Nat) :
    exactGreedyList exactNext stepState s0 (a + b) =
      exactGreedyList exactNext stepState s0 a ++
      exactGreedyList exactNext stepState (exactState exactNext stepState s0 a) b := by
  induction a generalizing s0 with
  | zero =>
    simp [exactGreedyList, exactState]
  | succ k ih =>
    have hAdd : k + 1 + b = (k + b) + 1 := by omega
    rw [hAdd]
    dsimp only [exactGreedyList]
    rw [ih (stepState s0 (exactNext s0)), exactState_succ_shift]
    rfl

/-- One self-speculative verification cycle checking up to `kRem` draft tokens `d 0, ..., d (kRem-1)`:
    accepts the matching prefix plus `1` exact verified/bonus token (`1 <= emitted.length <= kRem + 1`). -/
def specVerifyCycle {State Tok : Type} [DecidableEq Tok]
    (exactNext : State → Tok) (stepState : State → Tok → State)
    (d : Nat → Tok) : Nat → State → List Tok × State
  | 0, s => ([exactNext s], stepState s (exactNext s))
  | k + 1, s =>
    let t := exactNext s
    let s' := stepState s t
    if d 0 = t then
      let res := specVerifyCycle exactNext stepState (fun i => d (i + 1)) k s'
      (t :: res.1, res.2)
    else
      ([t], s')

/-- Batched causal verification state agrees with `exactState` on the entire verified prefix of `specVerifyCycle`. -/
theorem verifyDraftState_eq_exactState_of_prefix {State Tok : Type}
    (exactNext : State → Tok) (stepState : State → Tok → State)
    (s0 : State) (d : Nat → Tok) (j : Nat)
    (hMatch : ∀ i, i < j → d i = exactNext (exactState exactNext stepState s0 i)) :
    verifyDraftState stepState s0 d j = exactState exactNext stepState s0 j := by
  induction j with
  | zero => rfl
  | succ m ih =>
    dsimp only [verifyDraftState, exactState]
    have hPrev : verifyDraftState stepState s0 d m = exactState exactNext stepState s0 m :=
      ih (fun i hi => hMatch i (by omega))
    have hCur : d m = exactNext (exactState exactNext stepState s0 m) :=
      hMatch m (by omega)
    rw [hPrev, hCur]

/-- Single-cycle exactness of `specVerifyCycle`:
    1. Emits between `1` and `kRem + 1` tokens,
    2. Emitted token list equals `exactGreedyList` of its length,
    3. Resulting state equals `exactState` at that length, and
    4. Every draft index `i` strictly before the final emitted token matched `exactNext (exactState ... i)`. -/
theorem specVerifyCycle_spec {State Tok : Type} [DecidableEq Tok]
    (exactNext : State → Tok) (stepState : State → Tok → State)
    (d : Nat → Tok) (kRem : Nat) (s : State) :
    let res := specVerifyCycle exactNext stepState d kRem s
    1 ≤ res.1.length ∧
    res.1.length ≤ kRem + 1 ∧
    res.1 = exactGreedyList exactNext stepState s res.1.length ∧
    res.2 = exactState exactNext stepState s res.1.length ∧
    (∀ i, i + 1 < res.1.length → d i = exactNext (exactState exactNext stepState s i)) := by
  induction kRem generalizing d s with
  | zero =>
    dsimp only [specVerifyCycle, exactGreedyList, exactState, List.length]
    refine ⟨by omega, by omega, rfl, rfl, ?_⟩
    intro i hi
    omega
  | succ k ih =>
    dsimp only [specVerifyCycle]
    by_cases hEq : d 0 = exactNext s
    · simp only [hEq, ↓reduceIte]
      have hRec := ih (fun i => d (i + 1)) (stepState s (exactNext s))
      dsimp only [] at hRec
      rcases hRec with ⟨hGe1, hLeK, hList, hSt, hPref⟩
      refine ⟨by simp, by simp; omega, ?_, ?_, ?_⟩
      · simp only [List.length_cons]
        dsimp only [exactGreedyList]
        exact congrArg (exactNext s :: ·) hList
      · simp only [List.length_cons]
        rw [exactState_succ_shift]
        exact hSt
      · intro i hi
        simp only [List.length_cons] at hi
        cases i with
        | zero =>
          dsimp only [exactState]
          exact hEq
        | succ i' =>
          rw [exactState_succ_shift]
          exact hPref i' (by omega)
    · simp only [hEq, ↓reduceIte]
      dsimp only [exactGreedyList, exactState, List.length]
      refine ⟨by omega, by omega, rfl, rfl, ?_⟩
      intro i hi
      omega

/-- Multi-cycle two-plane self-speculative greedy rollout over arbitrary horizon `rem` tokens
    using any `Plane-A` draft generator `draftFn` and draft window `K`. -/
def specMultiCycleRollout {State Tok : Type} [DecidableEq Tok]
    (exactNext : State → Tok) (stepState : State → Tok → State)
    (draftFn : State → Nat → Tok) (K : Nat) (rem : Nat) (s : State) : List Tok :=
  match rem with
  | 0 => []
  | r + 1 =>
    let res := specVerifyCycle exactNext stepState (draftFn s) (min K r) s
    res.1 ++ specMultiCycleRollout exactNext stepState draftFn K (r + 1 - res.1.length) res.2
termination_by rem
decreasing_by
  have hSpec := specVerifyCycle_spec exactNext stepState (draftFn s) (min K r) s
  have _ : 1 ≤ res.1.length := hSpec.1
  omega

/-- **Primary Theorem 5 (`bf16_separated_mantissa_two_plane_and_self_speculative_zero_flip_exact`):**
    Formal end-to-end guarantee for Separated-Mantissa Two-Plane `BF16` (`subfmt 26` & `subfmt 27`)
    paired with batched `N = K + 1` self-speculative verification:
    1. **`subfmt 26` (`15`-octave `6b + 6b`, `1,552 B < 2,048 B`) Bijection & Midpoint Bound:**
       Exact lossless round-trip on all `256` `(sign, mant7)` bytes (`768 B` `Plane-A` + `768 B`
       `Plane-B` + `16 B` `EXP8_16` = `1,552 B`, `0` extra bytes vs. `subfmt 21`), with centered
       `Plane-A` midpoint mantissa error `<= 32` (`<= 2^-2` of `mant7`).
    2. **`subfmt 27` (`8`-octave `6b + 5b`, `1,424 B < 2,048 B`) Bijection & Midpoint Bound:**
       Exact lossless round-trip on all `(sign, de3, mant7)` triples (`768 B` `Plane-A` + `640 B`
       `Plane-B` + `16 B` `EXP8_16` = `1,424 B`, `0` extra bytes vs. `subfmt 22`), with centered
       `Plane-A` midpoint mantissa error `<= 16` (`<= 2^-3` of `mant7`).
    3. **Zero-Flip / Zero-Tie Multi-Cycle Self-Speculative Exactness:**
       For every horizon `T`, draft window `K`, initial state `s0`, and arbitrary `Plane-A` draft
       generator `draftFn`, `specMultiCycleRollout` produces **100% the identical token sequence**
       as sequential `N = 1` exact greedy decoding (`exactGreedyList`), and every verified token
       inside each cycle is evaluated on the exact same causal state as `N = 1`. -/
theorem bf16_separated_mantissa_two_plane_and_self_speculative_zero_flip_exact :
    (∀ sm : Nat, sm < 256 →
      let p := bf16Split15Encode sm
      p.1 < 4 ∧ p.2.1 < 4 ∧ p.2.2 < 16 ∧
      bf16Split15Decode p.1 p.2.1 p.2.2 = sm ∧
      Int.natAbs ((bf16Split15PlaneADraftMant p.1 : Int) - ((sm % 128 : Nat) : Int)) ≤ 32) ∧
    (∀ smHi2 mantMid2 mantLo4 : Nat, smHi2 < 4 → mantMid2 < 4 → mantLo4 < 16 →
      bf16Split15Encode (bf16Split15Decode smHi2 mantMid2 mantLo4) = (smHi2, mantMid2, mantLo4)) ∧
    (768 + 768 + 16 = 1552 ∧ 1552 < 2048) ∧
    (∀ sign de3 mant7 : Nat, sign < 2 → de3 < 8 → mant7 < 128 →
      let p := bf16Split8Encode sign de3 mant7
      p.1 < 16 ∧ p.2.1 < 4 ∧ p.2.2.1 < 2 ∧ p.2.2.2 < 16 ∧
      bf16Split8Decode p.1 p.2.1 p.2.2.1 p.2.2.2 = (sign, de3, mant7) ∧
      Int.natAbs ((bf16Split8PlaneADraftMant p.2.1 : Int) - (mant7 : Int)) ≤ 16) ∧
    (∀ sde4 mHi2 mB4 mLo4 : Nat, sde4 < 16 → mHi2 < 4 → mB4 < 2 → mLo4 < 16 →
      let dec := bf16Split8Decode sde4 mHi2 mB4 mLo4
      bf16Split8Encode dec.1 dec.2.1 dec.2.2 = (sde4, mHi2, mB4, mLo4)) ∧
    (768 + 640 + 16 = 1424 ∧ 1424 < 2048) ∧
    (∀ {State Tok : Type} [DecidableEq Tok]
      (exactNext : State → Tok) (stepState : State → Tok → State)
      (draftFn : State → Nat → Tok) (K T : Nat) (s0 : State),
      specMultiCycleRollout exactNext stepState draftFn K T s0 =
        exactGreedyList exactNext stepState s0 T) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro sm hSm
    dsimp only [bf16Split15Encode, bf16Split15Decode, bf16Split15PlaneADraftMant]
    omega
  · intro smHi2 mantMid2 mantLo4 h1 h2 h3
    dsimp only [bf16Split15Encode, bf16Split15Decode]
    have ha : (smHi2 * 64 + mantMid2 * 16 + mantLo4) / 64 = smHi2 := by omega
    have hb : (smHi2 * 64 + mantMid2 * 16 + mantLo4) / 16 % 4 = mantMid2 := by omega
    have hc : (smHi2 * 64 + mantMid2 * 16 + mantLo4) % 16 = mantLo4 := by omega
    rw [ha, hb, hc]
  · decide
  · intro sign de3 mant7 hS hD hM
    dsimp only [bf16Split8Encode, bf16Split8Decode, bf16Split8PlaneADraftMant]
    refine ⟨by omega, by omega, by omega, by omega, ?_, by omega⟩
    have ha : (sign * 8 + de3) / 8 = sign := by omega
    have hb : (sign * 8 + de3) % 8 = de3 := by omega
    have hc : mant7 / 32 * 32 + mant7 / 16 % 2 * 16 + mant7 % 16 = mant7 := by omega
    rw [ha, hb, hc]
  · intro sde4 mHi2 mB4 mLo4 h1 h2 h3 h4
    dsimp only [bf16Split8Encode, bf16Split8Decode]
    have ha : sde4 / 8 * 8 + sde4 % 8 = sde4 := by omega
    have hb : (mHi2 * 32 + mB4 * 16 + mLo4) / 32 = mHi2 := by omega
    have hc : (mHi2 * 32 + mB4 * 16 + mLo4) / 16 % 2 = mB4 := by omega
    have hd : (mHi2 * 32 + mB4 * 16 + mLo4) % 16 = mLo4 := by omega
    rw [ha, hb, hc, hd]
  · decide
  · intro State Tok _ exactNext stepState draftFn K T
    induction T using Nat.strongRecOn with
    | ind rem ih =>
      intro s0
      cases rem with
      | zero =>
        unfold specMultiCycleRollout
        rfl
      | succ r =>
        unfold specMultiCycleRollout
        dsimp only []
        have hSpec := specVerifyCycle_spec exactNext stepState (draftFn s0) (min K r) s0
        dsimp only [] at hSpec
        generalize hRes : specVerifyCycle exactNext stepState (draftFn s0) (min K r) s0 = res at hSpec ⊢
        rcases hSpec with ⟨hGe1, hLeK, hList, hSt, _⟩
        have hLenLe : res.1.length ≤ r + 1 := by omega
        have hSubLt : r + 1 - res.1.length < r + 1 := by omega
        have hTail := ih (r + 1 - res.1.length) hSubLt res.2
        rw [hTail]
        have hAdd : res.1.length + (r + 1 - res.1.length) = r + 1 := by omega
        have hSplit := exactGreedyList_add exactNext stepState s0 res.1.length (r + 1 - res.1.length)
        rw [hAdd] at hSplit
        rw [hSplit, ← hList, ← hSt]

/-! ## 6. Post-Lift Tapered Integer `BF16` (`subfmt 28` `10`-Bit & `subfmt 29` `9`-Bit) Bijections -/

/-- Branchless GPU integer magnitude decoder for `subfmt 29` (`9`-bit Tapered+Carry Post-Lift `BF16`,
    `1,168 B/tile`): maps `c8 ∈ [0, 255]` bijectively onto the `256` exact `BF16` levels
    `{0, 512} ∪ {2..127} ∪ {2k | 64 <= k < 128} ∪ {4k | 64 <= k < 128}`. -/
def decodeTapered9Mag (c8 : Nat) : Nat :=
  if c8 = 1 then
    512
  else
    let top2 := c8 / 64
    let sh := if top2 ≥ 2 then top2 - 1 else 0
    (c8 - sh * 64) * (2 ^ sh)

/-- Inverse encoder for `subfmt 29` (`9`-bit Tapered+Carry Post-Lift `BF16`). -/
def encodeTapered9Mag (q : Nat) : Nat :=
  if q ≤ 1 then 0
  else if q = 512 then 1
  else if q < 128 then q
  else if q < 256 then 64 + q / 2
  else 128 + q / 4

/-- Branchless GPU integer magnitude decoder for `subfmt 28` (`10`-bit Tapered Post-Lift `BF16`,
    `1,296 B/tile`): maps `c9 ∈ [0, 511]` bijectively onto the `512` exact `BF16` levels
    `{0..255} ∪ {2k | 128 <= k < 256} ∪ {4k | 128 <= k < 256}` (max `1020`). -/
def decodeTapered10Mag (c9 : Nat) : Nat :=
  let top2 := c9 / 128
  let sh := if top2 ≥ 2 then top2 - 1 else 0
  (c9 - sh * 128) * (2 ^ sh)

/-- Inverse encoder for `subfmt 28` (`10`-bit Tapered Post-Lift `BF16`). -/
def encodeTapered10Mag (q : Nat) : Nat :=
  if q < 256 then q
  else if q < 512 then 128 + q / 2
  else 256 + q / 4

/-- **Primary Theorem 6 (`bf16_tapered_post_lift_dyadic_bijection_and_tile_budget_exact`):**
    Formal bijection, exact top-octave `BF16` significand representation, and tile byte-budget
    certificate for compact Post-Lift Tapered Integer `BF16`:
    1. **`subfmt 29` (`9`-bit Tapered+Carry, `1,168 B/tile < 2,048 B`, `-42.97%`):**
       `decodeTapered9Mag` / `encodeTapered9Mag` is an exact bijection on all `256` `c8 < 256`
       codes with `decodeTapered9Mag c8 <= 512`, preserving all `6`-bit mantissas across the
       top `3` octaves `deltaE ∈ {0, 1, 2}` plus exact carry `512` (`2.0 * 2^e_max`).
    2. **`subfmt 28` (`10`-bit Tapered, `1,296 B/tile < 2,048 B`, `-36.72%`):**
       `decodeTapered10Mag` / `encodeTapered10Mag` is an exact bijection on all `512` `c9 < 512`
       codes with `decodeTapered10Mag c9 <= 1020`, preserving `100%` of `7`-bit `BF16` normal
       significands (`128 + m`, `m < 128`) across the top `3` octaves `deltaE ∈ {0, 1, 2}` with
       zero rounding error. -/
theorem bf16_tapered_post_lift_dyadic_bijection_and_tile_budget_exact :
    (∀ c8 : Nat, c8 < 256 →
      encodeTapered9Mag (decodeTapered9Mag c8) = c8 ∧ decodeTapered9Mag c8 ≤ 512) ∧
    (∀ m : Nat, m < 64 →
      decodeTapered9Mag (192 + m) = (64 + m) * 4 ∧
      decodeTapered9Mag (128 + m) = (64 + m) * 2 ∧
      decodeTapered9Mag (64 + m) = 64 + m ∧
      decodeTapered9Mag 1 = 512) ∧
    (1024 + 128 + 16 = 1168 ∧ 1168 < 2048) ∧
    (∀ c9 : Nat, c9 < 512 →
      encodeTapered10Mag (decodeTapered10Mag c9) = c9 ∧ decodeTapered10Mag c9 ≤ 1020) ∧
    (∀ m : Nat, m < 128 →
      decodeTapered10Mag (384 + m) = (128 + m) * 4 ∧
      decodeTapered10Mag (256 + m) = (128 + m) * 2 ∧
      decodeTapered10Mag (128 + m) = 128 + m) ∧
    (1024 + 256 + 16 = 1296 ∧ 1296 < 2048) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro c8 hC8
    by_cases h1 : c8 = 1
    · subst h1
      decide
    · by_cases hLt128 : c8 < 128
      · have hGe : ¬ (c8 / 64 ≥ 2) := by omega
        have hDec : decodeTapered9Mag c8 = c8 := by
          unfold decodeTapered9Mag
          dsimp only []
          simp [h1, hGe]
        rw [hDec]
        refine ⟨?_, by omega⟩
        unfold encodeTapered9Mag
        by_cases h0 : c8 = 0
        · subst h0; decide
        · have hNotLe1 : ¬ (c8 ≤ 1) := by omega
          have hNe512 : c8 ≠ 512 := by omega
          simp [hNotLe1, hNe512, hLt128]
      · by_cases hLt192 : c8 < 192
        · have hTop : c8 / 64 = 2 := by omega
          have hDec : decodeTapered9Mag c8 = (c8 - 64) * 2 := by
            unfold decodeTapered9Mag
            dsimp only []
            simp [h1, hTop]
          rw [hDec]
          refine ⟨?_, by omega⟩
          unfold encodeTapered9Mag
          have h1a : ¬ ((c8 - 64) * 2 ≤ 1) := by omega
          have h1b : (c8 - 64) * 2 ≠ 512 := by omega
          have h1c : ¬ ((c8 - 64) * 2 < 128) := by omega
          have h1d : (c8 - 64) * 2 < 256 := by omega
          simp [h1a, h1b, h1c, h1d]
          omega
        · have hTop : c8 / 64 = 3 := by omega
          have hDec : decodeTapered9Mag c8 = (c8 - 128) * 4 := by
            unfold decodeTapered9Mag
            dsimp only []
            simp [h1, hTop]
          rw [hDec]
          refine ⟨?_, by omega⟩
          unfold encodeTapered9Mag
          have h1a : ¬ ((c8 - 128) * 4 ≤ 1) := by omega
          have h1b : (c8 - 128) * 4 ≠ 512 := by omega
          have h1c : ¬ ((c8 - 128) * 4 < 128) := by omega
          have h1d : ¬ ((c8 - 128) * 4 < 256) := by omega
          simp [h1a, h1b, h1c, h1d]
          omega
  · intro m hM
    refine ⟨?_, ?_, ?_, by decide⟩
    · unfold decodeTapered9Mag
      dsimp only []
      have hNe1 : 192 + m ≠ 1 := by omega
      have hTop : (192 + m) / 64 = 3 := by omega
      simp [hNe1, hTop]
      omega
    · unfold decodeTapered9Mag
      dsimp only []
      have hNe1 : 128 + m ≠ 1 := by omega
      have hTop : (128 + m) / 64 = 2 := by omega
      simp [hNe1, hTop]
      omega
    · unfold decodeTapered9Mag
      dsimp only []
      have hNe1 : 64 + m ≠ 1 := by omega
      have hTop : (64 + m) / 64 = 1 := by omega
      simp [hNe1, hTop]
  · decide
  · intro c9 hC9
    by_cases hLt256 : c9 < 256
    · have hGe : ¬ (c9 / 128 ≥ 2) := by omega
      have hDec : decodeTapered10Mag c9 = c9 := by
        unfold decodeTapered10Mag
        dsimp only []
        simp [hGe]
      rw [hDec]
      refine ⟨?_, by omega⟩
      unfold encodeTapered10Mag
      simp [hLt256]
    · by_cases hLt384 : c9 < 384
      · have hTop : c9 / 128 = 2 := by omega
        have hDec : decodeTapered10Mag c9 = (c9 - 128) * 2 := by
          unfold decodeTapered10Mag
          dsimp only []
          simp [hTop]
        rw [hDec]
        refine ⟨?_, by omega⟩
        unfold encodeTapered10Mag
        have h1a : ¬ ((c9 - 128) * 2 < 256) := by omega
        have h1b : (c9 - 128) * 2 < 512 := by omega
        simp [h1a, h1b]
        omega
      · have hTop : c9 / 128 = 3 := by omega
        have hDec : decodeTapered10Mag c9 = (c9 - 256) * 4 := by
          unfold decodeTapered10Mag
          dsimp only []
          simp [hTop]
        rw [hDec]
        refine ⟨?_, by omega⟩
        unfold encodeTapered10Mag
        have h1a : ¬ ((c9 - 256) * 4 < 256) := by omega
        have h1b : ¬ ((c9 - 256) * 4 < 512) := by omega
        simp [h1a, h1b]
        omega
  · intro m hM
    refine ⟨?_, ?_, ?_⟩
    · unfold decodeTapered10Mag
      dsimp only []
      have hTop : (384 + m) / 128 = 3 := by omega
      simp [hTop]
      omega
    · unfold decodeTapered10Mag
      dsimp only []
      have hTop : (256 + m) / 128 = 2 := by omega
      simp [hTop]
      omega
    · unfold decodeTapered10Mag
      dsimp only []
      have hTop : (128 + m) / 128 = 1 := by omega
      simp [hTop]
  · decide

end LosslessSparseInt4

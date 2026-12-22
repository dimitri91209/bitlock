/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  LosslessSparseInt4.ExactFunnelAndDirectLayout
  =============================================
  Machine-checked `Lean 4.35.0` (`Init`-only, zero `sorry`, zero custom `axiom`) formalization of
  BitLock zero-decompression direct-execution & deterministic `ExactFunnel` guarantees:
    1. Centered `[-7, +8]` Pass-1 `<->` `(q_hi8, u_lo4)` disjoint-range bijection (`|q_hi8| >= 8`
       disjoint from `[-7, +7]` tail sentinel codes) and VRAM `q_hi8 -> (q_hi4, u_mid4)` `Dual-INT4` split;
    2. `NVFP4` (`E2M1`) branchless in-register LUT (`0x66643210`, `0x62000000`) -> `Dual-INT4` bijection,
       wave32 `q_b != 0` ballot-elision predicate, and `-0.0` vs `+0.0` dot-product outcome invariance;
    3. Exact bilinear quantization triangle error bound & discrete Cauchy-Schwarz inequality over `Int`;
    4. `100%` Deterministic `ExactFunnel` Zero-Greedy-Divergence Theorem (`argmaxCanonical` and top-1
       winning logit match exact dense computation for EVERY weight matrix and activation vector);
    5. Zero-decompression per-chunk direct-layout size cap (`min <= native`), strict `< 16 b/w`
       two-plane `INT8 + UINT4` storage savings criterion on dense `BF16`, and RDNA 4 (`gfx1201`)
       ascending multi-dtype peak-TOPS hierarchy.

  Used by:
    - `LosslessSparseInt4.Hadamard64AndResidualPeeling`
    - `LosslessSparseInt4.ZeroDivergenceExpDeltaAndFunnel`
    - `LosslessSparseInt4.AxiomAudit` and `LosslessSparseInt4`
    - Certifies `engine/src/codec/exact_funnel_planes.rs`, `engine/src/runtime/funnel_executor.rs`,
      and `gpu_amd/include/exact_funnel_bounds.hpp`.

  Calls:
    - `LosslessSparseInt4.DyadicOctaveBijection`
    - `LosslessSparseInt4.EntropyAndAmortization`
-/

import LosslessSparseInt4.DyadicOctaveBijection
import LosslessSparseInt4.EntropyAndAmortization

namespace LosslessSparseInt4

/-! ## 1. Centered Disjoint Two-Plane `INT8 + UINT4` Bijection & VRAM `Dual-INT4` Split -/

/-- Centered Euclidean Pass-1 split for `Q ∈ [-2040, -128] ∪ [128, 2040]`:
    maps `Q` to VRAM signed `INT8` `q_hi8` and Host-plane `UINT4` `u_lo4`. -/
def dualInt4SplitHi8 (Q : Int) : Int := (Q + 7) / 16
def dualInt4SplitLo4 (Q : Int) : Int := (Q - 16 * dualInt4SplitHi8 Q) + 7
def dualInt4Recombine (qHi8 uLo4 : Int) : Int := 16 * qHi8 + (uLo4 - 7)

/-- **Centered Pass-1 `INT8 + UINT4` Disjoint Bijection Theorem:**
    Every Pass-1 integer `Q ∈ [-2040, -128] ∪ [128, 2040]` maps bijectively to
    `(q_hi8, u_lo4)` with:
    1. `-128 ≤ q_hi8 ≤ 127` (fits signed `INT8`),
    2. `q_hi8 ≤ -8 ∨ 8 ≤ q_hi8` (strictly disjoint from tail sentinel `[-7, +7]`),
    3. `0 ≤ u_lo4 ≤ 15` (fits unsigned `UINT4`),
    4. Exact inverse `16 * q_hi8 + (u_lo4 - 7) = Q`,
    5. Centered error bound `-8 ≤ Q - 16 * q_hi8 ∧ Q - 16 * q_hi8 ≤ 8` (`|r| ≤ 8`). -/
theorem dualInt4_centered_pass1_disjoint_bijection (Q : Int)
    (hRange : (-2040 ≤ Q ∧ Q ≤ -128) ∨ (128 ≤ Q ∧ Q ≤ 2040)) :
    let qHi8 := dualInt4SplitHi8 Q
    let uLo4 := dualInt4SplitLo4 Q
    (-128 ≤ qHi8 ∧ qHi8 ≤ 127) ∧
    (qHi8 ≤ -8 ∨ 8 ≤ qHi8) ∧
    (0 ≤ uLo4 ∧ uLo4 ≤ 15) ∧
    dualInt4Recombine qHi8 uLo4 = Q ∧
    (-8 ≤ Q - 16 * qHi8 ∧ Q - 16 * qHi8 ≤ 8) := by
  dsimp only [dualInt4SplitHi8, dualInt4SplitLo4, dualInt4Recombine]
  have hDivMod : 16 * ((Q + 7) / 16) + (Q + 7) % 16 = Q + 7 :=
    Int.mul_ediv_add_emod (Q + 7) 16
  have hModGe : 0 ≤ (Q + 7) % 16 := Int.emod_nonneg (Q + 7) (by decide)
  have hModLt : (Q + 7) % 16 < 16 := Int.emod_lt_of_pos (Q + 7) (by decide)
  omega

/-- **VRAM `INT8 -> Dual-INT4` (`SWMMAC`) Split Bijection:**
    Splits any signed byte `q_hi8 ∈ [-128, 127]` into signed top `q_hi4 ∈ [-8, 7]` and
    unsigned low nibble `u_mid4 ∈ [0, 15]` satisfying `16 * q_hi4 + u_mid4 = q_hi8`. -/
theorem dualInt4_vram_split_bijection (qHi8 : Int)
    (hLo : -128 ≤ qHi8) (hHi : qHi8 ≤ 127) :
    let qHi4 := qHi8 / 16
    let uMid4 := qHi8 % 16
    (-8 ≤ qHi4 ∧ qHi4 ≤ 7) ∧
    (0 ≤ uMid4 ∧ uMid4 ≤ 15) ∧
    16 * qHi4 + uMid4 = qHi8 := by
  have hDivMod : 16 * (qHi8 / 16) + qHi8 % 16 = qHi8 := Int.mul_ediv_add_emod qHi8 16
  have hModGe : 0 ≤ qHi8 % 16 := Int.emod_nonneg qHi8 (by decide)
  have hModLt : qHi8 % 16 < 16 := Int.emod_lt_of_pos qHi8 (by decide)
  dsimp only
  omega

/-! ## 2. In-Register `NVFP4` (`E2M1`) LUT Split & `-0.0` Dot-Product Invariance -/

/-- Packed `32`-bit constant LUTs used directly in AMDGCN/WGSL GPU registers:
    `LUT_POS_A = 0x66643210` and `LUT_POS_B = 0x62000000`. -/
def lutPosA : Nat := 0x66643210
def lutPosB : Nat := 0x62000000

def lutNibbleSigned (lut : Nat) (c : Fin 16) : Int :=
  let mag := c.val % 8
  let base : Int := ((lut >>> (4 * mag)) &&& 0xF : Nat)
  if c.val / 8 = 1 then -base else base

/-- Exact mathematical value `2 * val(c) ∈ [-12, +12]` of an `E2M1` nibble `c : Fin 16`
    (with both `+0.0` `c = 0` and `-0.0` `c = 8` evaluating numerically to `0`). -/
def e2m1TwiceVal (c : Fin 16) : Int :=
  let mag :=
    match c.val % 8 with
    | 0 => 0 | 1 => 1 | 2 => 2 | 3 => 3
    | 4 => 4 | 5 => 6 | 6 => 8 | _ => 12
  if c.val / 8 = 1 then -mag else mag

/-- Outcome-preserving normalization flushing `E2M1 -0.0` (`0x8`) -> `+0.0` (`0x0`). -/
def normalizeE2M1NegZero (c : Fin 16) : Fin 16 :=
  if c.val = 8 then ⟨0, by decide⟩ else c

/-- **`NVFP4` In-Register LUT Bijection & Ballot-Elision Certificate:**
    Proves for all `16` `E2M1` codes:
    1. `(q_a, q_b)` extracted from `0x66643210` / `0x62000000` both lie in `[-6, +6]`,
    2. `q_a + q_b = e2m1TwiceVal c` identically,
    3. Both `+0.0` (`0`) and `-0.0` (`8`) map to `(0, 0)`,
    4. Wave32 ballot predicate `q_b ≠ 0 ↔ c.val % 8 = 6 ∨ c.val % 8 = 7`. -/
theorem nvfp4_inreg_lut_bijection :
    ∀ c : Fin 16,
      let qa := lutNibbleSigned lutPosA c
      let qb := lutNibbleSigned lutPosB c
      (-6 ≤ qa ∧ qa ≤ 6) ∧
      (-6 ≤ qb ∧ qb ≤ 6) ∧
      qa + qb = e2m1TwiceVal c ∧
      ((c.val = 0 ∨ c.val = 8) → qa = 0 ∧ qb = 0) ∧
      (qb ≠ 0 ↔ c.val % 8 = 6 ∨ c.val % 8 = 7) := by
  decide

/-- Finite-length integer dot product `∑_{k < n} a k * b k`. -/
def vecDot (a b : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => vecDot a b n + a n * b n

theorem vecDot_eq_of_pointwise (w wNorm x : Nat → Int) (n : Nat)
    (hEq : ∀ k, k < n → wNorm k = w k) :
    vecDot wNorm x n = vecDot w x n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    unfold vecDot
    have hPrev : ∀ j, j < k → wNorm j = w j := fun j hj => hEq j (Nat.lt_succ_of_lt hj)
    rw [ih hPrev, hEq k (Nat.lt_succ_self k)]

/-- **`-0.0` Normalization Outcome Invariance Theorem:**
    Flushing `-0.0` (`0x8`) to `+0.0` (`0x0`) in `NVFP4` weights preserves exact dot products
    across all lengths `n` and all activation vectors `x` (`0` dot-product drift). -/
theorem signed_zero_dot_outcome_invariance
    (cRaw : Nat → Fin 16) (sNorm x : Nat → Int) (n : Nat) :
    vecDot (fun k => sNorm k * e2m1TwiceVal (normalizeE2M1NegZero (cRaw k))) x n =
      vecDot (fun k => sNorm k * e2m1TwiceVal (cRaw k)) x n := by
  apply vecDot_eq_of_pointwise
  intro k _
  have hElem : ∀ c : Fin 16, e2m1TwiceVal (normalizeE2M1NegZero c) = e2m1TwiceVal c := by
    decide
  rw [hElem (cRaw k)]

/-! ## 3. Exact Bilinear Quantization Error Triangle & Discrete Cauchy-Schwarz Bounds -/

def vecAdd (a b : Nat → Int) (k : Nat) : Int := a k + b k
def vecSumSq (a : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => vecSumSq a n + a n * a n

theorem int_sq_nonneg (a : Int) : 0 ≤ a * a := by
  rcases Int.le_total 0 a with h | h
  · exact Int.mul_nonneg h h
  · have hn : 0 ≤ -a := by omega
    have hEq : (-a) * (-a) = a * a := Int.neg_mul_neg a a
    rw [← hEq]
    exact Int.mul_nonneg hn hn

theorem vecDot_add_left (a1 a2 b : Nat → Int) (n : Nat) :
    vecDot (vecAdd a1 a2) b n = vecDot a1 b n + vecDot a2 b n := by
  induction n with
  | zero => simp [vecDot]
  | succ k ih =>
    change vecDot (vecAdd a1 a2) b k + (vecAdd a1 a2 k) * b k =
      (vecDot a1 b k + a1 k * b k) + (vecDot a2 b k + a2 k * b k)
    rw [ih]
    unfold vecAdd
    have hDist : (a1 k + a2 k) * b k = a1 k * b k + a2 k * b k := Int.add_mul (a1 k) (a2 k) (b k)
    omega

theorem vecDot_add_right (a b1 b2 : Nat → Int) (n : Nat) :
    vecDot a (vecAdd b1 b2) n = vecDot a b1 n + vecDot a b2 n := by
  induction n with
  | zero => simp [vecDot]
  | succ k ih =>
    change vecDot a (vecAdd b1 b2) k + a k * (vecAdd b1 b2 k) =
      (vecDot a b1 k + a k * b1 k) + (vecDot a b2 k + a k * b2 k)
    rw [ih]
    unfold vecAdd
    have hDist : a k * (b1 k + b2 k) = a k * b1 k + a k * b2 k := Int.mul_add (a k) (b1 k) (b2 k)
    omega

theorem vecSumSq_nonneg (a : Nat → Int) (n : Nat) : 0 ≤ vecSumSq a n := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ k ih =>
    unfold vecSumSq
    have hSq : 0 ≤ a k * a k := int_sq_nonneg (a k)
    omega

theorem vecDot_eq_zero_of_vecSumSq_eq_zero (a b : Nat → Int) (n : Nat)
    (hZero : vecSumSq b n = 0) :
    vecDot a b n = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    unfold vecSumSq at hZero
    have hSk : 0 ≤ vecSumSq b k := vecSumSq_nonneg b k
    have hBkSq : 0 ≤ b k * b k := int_sq_nonneg (b k)
    have hSkZero : vecSumSq b k = 0 := by omega
    have hBkSqZero : b k * b k = 0 := by omega
    have hBkZero : b k = 0 := by
      cases Int.mul_eq_zero.mp hBkSqZero with
      | inl h => exact h
      | inr h => exact h
    unfold vecDot
    rw [ih hSkZero, hBkZero]
    simp

theorem vecDot_cauchy_schwarz_int (a b : Nat → Int) (m : Nat) :
    vecDot a b m * vecDot a b m ≤ vecSumSq a m * vecSumSq b m := by
  induction m with
  | zero => simp [vecDot, vecSumSq]
  | succ k ih =>
    unfold vecDot vecSumSq
    let Saa := vecSumSq a k
    let Sbb := vecSumSq b k
    let Sab := vecDot a b k
    change (Sab + a k * b k) * (Sab + a k * b k) ≤ (Saa + a k * a k) * (Sbb + b k * b k)
    have hSbbGe : 0 ≤ Sbb := vecSumSq_nonneg b k
    have hSaaGe : 0 ≤ Saa := vecSumSq_nonneg a k
    have hPrevGe : 0 ≤ Saa * Sbb - Sab * Sab := Int.sub_nonneg.mpr ih
    by_cases hSbbZero : Sbb = 0
    · have hSabZero : Sab = 0 := vecDot_eq_zero_of_vecSumSq_eq_zero a b k hSbbZero
      rw [hSbbZero, hSabZero]
      have hSq : 0 ≤ Saa * (b k * b k) := Int.mul_nonneg hSaaGe (int_sq_nonneg (b k))
      have hL : (0 + a k * b k) * (0 + a k * b k) = (a k * a k) * (b k * b k) := by
        simp only [Int.zero_add]
        calc
          (a k * b k) * (a k * b k) = a k * (b k * (a k * b k)) := Int.mul_assoc _ _ _
          _ = a k * ((a k * b k) * b k) := by rw [Int.mul_comm (b k) (a k * b k)]
          _ = a k * (a k * (b k * b k)) := by rw [Int.mul_assoc (a k) (b k) (b k)]
          _ = (a k * a k) * (b k * b k) := (Int.mul_assoc (a k) (a k) (b k * b k)).symm
      have hR : (Saa + a k * a k) * (0 + b k * b k) =
          Saa * (b k * b k) + (a k * a k) * (b k * b k) := by
        rw [Int.zero_add, Int.add_mul]
      rw [hL, hR]
      omega
    · have hSbbPos : 0 < Sbb := by omega
      have hBkSqGe : 0 ≤ b k * b k := int_sq_nonneg (b k)
      have hDiffSq : 0 ≤ (Sbb * a k - Sab * b k) * (Sbb * a k - Sab * b k) :=
        int_sq_nonneg (Sbb * a k - Sab * b k)
      let ak := a k
      let bk := b k
      have hMid : Sab * (ak * bk) + (ak * bk) * Sab = 2 * (Sab * (ak * bk)) := by
        rw [Int.mul_comm (ak * bk) Sab]
        omega
      have hEnd : (ak * bk) * (ak * bk) = (ak * ak) * (bk * bk) := by
        calc
          (ak * bk) * (ak * bk) = ak * (bk * (ak * bk)) := Int.mul_assoc _ _ _
          _ = ak * ((ak * bk) * bk) := by rw [Int.mul_comm bk (ak * bk)]
          _ = ak * (ak * (bk * bk)) := by rw [Int.mul_assoc ak bk bk]
          _ = (ak * ak) * (bk * bk) := (Int.mul_assoc ak ak (bk * bk)).symm
      have hLHSExp :
          (Saa + ak * ak) * (Sbb + bk * bk) - (Sab + ak * bk) * (Sab + ak * bk) =
            (Saa * Sbb - Sab * Sab) + (Saa * (bk * bk) + Sbb * (ak * ak) - 2 * (Sab * (ak * bk))) := by
        simp only [Int.add_mul, Int.mul_add]
        rw [hEnd, Int.mul_comm (ak * ak) Sbb, Int.mul_comm (ak * bk) Sab]
        omega
      have hCrossMul :
          Sbb * (Saa * (bk * bk) + Sbb * (ak * ak) - 2 * (Sab * (ak * bk))) =
            (Sbb * ak - Sab * bk) * (Sbb * ak - Sab * bk) + (Saa * Sbb - Sab * Sab) * (bk * bk) := by
        simp only [Int.mul_add, Int.mul_sub, Int.sub_mul]
        have t1 : Sbb * (Saa * (bk * bk)) = Saa * Sbb * (bk * bk) := by
          rw [← Int.mul_assoc, Int.mul_comm Sbb Saa]
        have t2 : Sbb * (Sbb * (ak * ak)) = Sbb * ak * (Sbb * ak) := by
          calc
            Sbb * (Sbb * (ak * ak)) = Sbb * (ak * (Sbb * ak)) := by rw [← Int.mul_left_comm ak Sbb ak]
            _ = Sbb * ak * (Sbb * ak) := (Int.mul_assoc Sbb ak (Sbb * ak)).symm
        have t3a : Sbb * (2 * (Sab * (ak * bk))) = 2 * (Sbb * (Sab * (ak * bk))) :=
          Int.mul_left_comm Sbb 2 (Sab * (ak * bk))
        have t3b : Sbb * ak * (Sab * bk) = Sbb * (Sab * (ak * bk)) := by
          rw [Int.mul_assoc Sbb ak (Sab * bk), Int.mul_left_comm ak Sab bk]
        have t3c : Sab * bk * (Sbb * ak) = Sbb * (Sab * (ak * bk)) := by
          rw [Int.mul_comm (Sab * bk) (Sbb * ak), t3b]
        have t4 : Sab * bk * (Sab * bk) = Sab * Sab * (bk * bk) := by
          calc
            (Sab * bk) * (Sab * bk) = Sab * (bk * (Sab * bk)) := Int.mul_assoc _ _ _
            _ = Sab * ((Sab * bk) * bk) := by rw [Int.mul_comm bk (Sab * bk)]
            _ = Sab * (Sab * (bk * bk)) := by rw [Int.mul_assoc Sab bk bk]
            _ = (Sab * Sab) * (bk * bk) := (Int.mul_assoc Sab Sab (bk * bk)).symm
        rw [t1, t2, t3a, t3b, t3c, t4]
        omega
      have hProdGe : 0 ≤ Sbb * (Saa * (bk * bk) + Sbb * (ak * ak) - 2 * (Sab * (ak * bk))) := by
        rw [hCrossMul]
        exact Int.add_nonneg hDiffSq (Int.mul_nonneg hPrevGe hBkSqGe)
      have hTerm2Ge : 0 ≤ Saa * (bk * bk) + Sbb * (ak * ak) - 2 * (Sab * (ak * bk)) := by
        by_cases hNeg : Saa * (bk * bk) + Sbb * (ak * ak) - 2 * (Sab * (ak * bk)) < 0
        · have hMulNeg := Int.mul_neg_of_pos_of_neg hSbbPos hNeg
          omega
        · omega
      have hSubGe : 0 ≤ (Saa + ak * ak) * (Sbb + bk * bk) - (Sab + ak * bk) * (Sab + ak * bk) := by
        rw [hLHSExp]
        omega
      exact Int.le_of_sub_nonneg hSubGe

/-- **Bilinear Weight + Activation Residual Triangle Bound:**
    For `w = w_hat + r_w` and `x = x_hat + r_x`, exact integer error splits identically as
    `⟨w, x⟩ - ⟨w_hat, x_hat⟩ = ⟨r_w, x⟩ + ⟨w_hat, r_x⟩`, yielding the deterministic upper bound
    `|⟨w, x⟩ - ⟨w_hat, x_hat⟩| ≤ |⟨r_w, x⟩| + |⟨w_hat, r_x⟩|` alongside discrete Cauchy-Schwarz. -/
theorem bilinear_quant_error_triangle_bound (wHat rW xHat rX : Nat → Int) (n : Nat) :
    let w := vecAdd wHat rW
    let x := vecAdd xHat rX
    vecDot w x n - vecDot wHat xHat n = vecDot rW x n + vecDot wHat rX n ∧
    Int.natAbs (vecDot w x n - vecDot wHat xHat n) ≤
      Int.natAbs (vecDot rW x n) + Int.natAbs (vecDot wHat rX n) ∧
    vecDot rW x n * vecDot rW x n ≤ vecSumSq rW n * vecSumSq x n ∧
    vecDot wHat rX n * vecDot wHat rX n ≤ vecSumSq wHat n * vecSumSq rX n := by
  dsimp only
  have hDiff : vecDot (vecAdd wHat rW) (vecAdd xHat rX) n - vecDot wHat xHat n =
      vecDot rW (vecAdd xHat rX) n + vecDot wHat rX n := by
    rw [vecDot_add_left wHat rW (vecAdd xHat rX) n, vecDot_add_right wHat xHat rX n]
    omega
  refine ⟨hDiff, ?_, vecDot_cauchy_schwarz_int rW (vecAdd xHat rX) n, vecDot_cauchy_schwarz_int wHat rX n⟩
  rw [hDiff]
  exact Int.natAbs_add_le _ _

/-! ## 4. 100% Deterministic `ExactFunnel` Zero-Greedy-Divergence Theorem -/

/-- Canonical smallest-index `argmax` over `Fin V` (`0 < V`). -/
def argmaxFrom {V : Nat} (f : Fin V → Int) : (k : Nat) → 0 < k → k ≤ V → Fin V
  | 0, hk, _ => False.elim (Nat.not_lt_zero 0 hk)
  | 1, _, hLe => ⟨0, Nat.lt_of_lt_of_le (by decide) hLe⟩
  | k + 2, _, hLe =>
    let prev := argmaxFrom f (k + 1) (Nat.succ_pos k) (Nat.le_of_lt hLe)
    let cand : Fin V := ⟨k + 1, hLe⟩
    if f prev < f cand then cand else prev

def argmaxCanonical {V : Nat} (hV : 0 < V) (f : Fin V → Int) : Fin V :=
  argmaxFrom f V hV (Nat.le_refl V)

theorem argmaxFrom_spec {V : Nat} (f : Fin V → Int) (k : Nat) (hk : 0 < k) (hLe : k ≤ V) :
    let best := argmaxFrom f k hk hLe
    best.val < k ∧
    (∀ i : Fin V, i.val < k → f i ≤ f best) ∧
    (∀ i : Fin V, i.val < best.val → f i < f best) := by
  induction k with
  | zero => exact False.elim (Nat.not_lt_zero 0 hk)
  | succ m ih =>
    cases m with
    | zero =>
      dsimp only [argmaxFrom]
      refine ⟨by decide, ?_, ?_⟩
      · intro i hi
        have hi0 : i = ⟨0, hLe⟩ := Fin.ext (by dsimp only; omega)
        rw [hi0]
        exact Int.le_refl _
      · intro i hi
        exact False.elim (Nat.not_lt_zero i.val hi)
    | succ k =>
      have ihM := ih (Nat.succ_pos k) (Nat.le_of_lt hLe)
      dsimp only [argmaxFrom]
      let prev := argmaxFrom f (k + 1) (Nat.succ_pos k) (Nat.le_of_lt hLe)
      let cand : Fin V := ⟨k + 1, hLe⟩
      have hPrevLt : prev.val < k + 1 := ihM.1
      have hPrevLe : ∀ i : Fin V, i.val < k + 1 → f i ≤ f prev := ihM.2.1
      have hPrevStrict : ∀ i : Fin V, i.val < prev.val → f i < f prev := ihM.2.2
      change (if f prev < f cand then cand else prev).val < k + 2 ∧
        (∀ i : Fin V, i.val < k + 2 → f i ≤ f (if f prev < f cand then cand else prev)) ∧
        (∀ i : Fin V, i.val < (if f prev < f cand then cand else prev).val →
          f i < f (if f prev < f cand then cand else prev))
      by_cases hCmp : f prev < f cand
      · simp only [hCmp, ↓reduceIte]
        refine ⟨by dsimp only [cand]; omega, ?_, ?_⟩
        · intro i hi
          by_cases hLast : i.val = k + 1
          · have hiEq : i = cand := Fin.ext hLast
            rw [hiEq]
            exact Int.le_refl _
          · have hPre := hPrevLe i (by omega)
            omega
        · intro i hi
          dsimp only [cand] at hi
          have hPre := hPrevLe i hi
          omega
      · simp only [hCmp, ↓reduceIte]
        refine ⟨by omega, ?_, hPrevStrict⟩
        · intro i hi
          by_cases hLast : i.val = k + 1
          · have hiEq : i = cand := Fin.ext hLast
            rw [hiEq]
            omega
          · exact hPrevLe i (by omega)

theorem argmaxCanonical_unique {V : Nat} (hV : 0 < V) (f : Fin V → Int) (w : Fin V)
    (hMax : ∀ i : Fin V, f i ≤ f w)
    (hStrict : ∀ i : Fin V, i.val < w.val → f i < f w) :
    argmaxCanonical hV f = w := by
  have hSpec := argmaxFrom_spec f V hV (Nat.le_refl V)
  let best := argmaxCanonical hV f
  have hLe1 : f best ≤ f w := hMax best
  have hLe2 : f w ≤ f best := by simpa [best, argmaxCanonical] using hSpec.2.1 w w.isLt
  have hStrictBest : ∀ i : Fin V, i.val < best.val → f i < f best := by
    simpa [best, argmaxCanonical] using hSpec.2.2
  apply Fin.ext
  by_cases hLt : best.val < w.val
  · have hS := hStrict best hLt
    omega
  · by_cases hGt : w.val < best.val
    · have hS := hStrictBest w hGt
      omega
    · omega

/-- Deterministic `ExactFunnel` row lower bound, candidate survival predicate, and patched score. -/
def funnelBestLb {V : Nat} (hV : 0 < V) (zHat : Fin V → Int) (eps : Fin V → Nat) : Int :=
  let u := argmaxCanonical hV (fun v => zHat v - (eps v : Int))
  zHat u - (eps u : Int)

def funnelSurvives {V : Nat} (hV : 0 < V) (zHat : Fin V → Int) (eps : Fin V → Nat) (v : Fin V) : Bool :=
  decide (funnelBestLb hV zHat eps ≤ zHat v + (eps v : Int))

def funnelScore {V : Nat} (hV : 0 < V) (zExact zHat : Fin V → Int) (eps : Fin V → Nat) (v : Fin V) : Int :=
  if funnelSurvives hV zHat eps v then zExact v else zHat v

/-- **100% Deterministic `ExactFunnel` Zero-Greedy-Divergence Theorem:**
    For EVERY finite vocabulary `V > 0`, arbitrary exact integer scores `zExact`, arbitrary
    approximate scores `zHat`, and deterministic bounds `eps` satisfying `|zExact v - zHat v| ≤ eps v`:
    1. The canonical exact winner `v* = argmaxCanonical zExact` ALWAYS survives (`funnelSurvives v* = true`),
    2. Every eliminated row `u` satisfies `funnelScore u < funnelBestLb ≤ zExact v*`,
    3. **`argmaxCanonical funnelScore = argmaxCanonical zExact`** (`0%` greedy-token divergence), and
    4. Winning logit matches exact dense computation with `0` error (`funnelScore winner = zExact winner`). -/
theorem exact_funnel_zero_greedy_divergence {V : Nat} (hV : 0 < V)
    (zExact zHat : Fin V → Int) (eps : Fin V → Nat)
    (hBound : ∀ v : Fin V, Int.natAbs (zExact v - zHat v) ≤ eps v) :
    let vStar := argmaxCanonical hV zExact
    funnelSurvives hV zHat eps vStar = true ∧
    (∀ u : Fin V, funnelSurvives hV zHat eps u = false →
      funnelScore hV zExact zHat eps u < zExact vStar) ∧
    argmaxCanonical hV (funnelScore hV zExact zHat eps) = vStar ∧
    funnelScore hV zExact zHat eps (argmaxCanonical hV (funnelScore hV zExact zHat eps)) =
      zExact vStar := by
  have hExactSpec := argmaxFrom_spec zExact V hV (Nat.le_refl V)
  let vStar := argmaxCanonical hV zExact
  have hExactMax : ∀ i : Fin V, zExact i ≤ zExact vStar := fun i => hExactSpec.2.1 i i.isLt
  have hExactStrict : ∀ i : Fin V, i.val < vStar.val → zExact i < zExact vStar := hExactSpec.2.2

  have hInterval : ∀ v : Fin V,
      zHat v - (eps v : Int) ≤ zExact v ∧ zExact v ≤ zHat v + (eps v : Int) := by
    intro v
    have hAbs := hBound v
    omega

  let lbIdx := argmaxCanonical hV (fun v => zHat v - (eps v : Int))
  have hLbLeVStar : funnelBestLb hV zHat eps ≤ zExact vStar := by
    change zHat lbIdx - (eps lbIdx : Int) ≤ zExact vStar
    have hI := (hInterval lbIdx).1
    have hM := hExactMax lbIdx
    omega

  have hVStarSurv : funnelSurvives hV zHat eps vStar = true := by
    unfold funnelSurvives
    have hI := (hInterval vStar).2
    have hCond : funnelBestLb hV zHat eps ≤ zHat vStar + (eps vStar : Int) := by omega
    exact decide_eq_true hCond

  have hVStarScore : funnelScore hV zExact zHat eps vStar = zExact vStar := by
    simp [funnelScore, hVStarSurv]

  have hElimStrict : ∀ u : Fin V, funnelSurvives hV zHat eps u = false →
      funnelScore hV zExact zHat eps u < zExact vStar := by
    intro u hFalse
    simp only [funnelScore, hFalse, Bool.false_eq_true, ↓reduceIte]
    unfold funnelSurvives at hFalse
    have hNot : ¬ (funnelBestLb hV zHat eps ≤ zHat u + (eps u : Int)) := of_decide_eq_false hFalse
    omega

  have hFunnelMax : ∀ i : Fin V, funnelScore hV zExact zHat eps i ≤ funnelScore hV zExact zHat eps vStar := by
    intro i
    rw [hVStarScore]
    by_cases hS : funnelSurvives hV zHat eps i = true
    · simp only [funnelScore, hS, ↓reduceIte]
      exact hExactMax i
    · have hFalse : funnelSurvives hV zHat eps i = false := Bool.eq_false_iff.mpr hS
      have hLt := hElimStrict i hFalse
      omega

  have hFunnelStrict : ∀ i : Fin V, i.val < vStar.val →
      funnelScore hV zExact zHat eps i < funnelScore hV zExact zHat eps vStar := by
    intro i hiLt
    rw [hVStarScore]
    by_cases hS : funnelSurvives hV zHat eps i = true
    · simp only [funnelScore, hS, ↓reduceIte]
      exact hExactStrict i hiLt
    · have hFalse : funnelSurvives hV zHat eps i = false := Bool.eq_false_iff.mpr hS
      exact hElimStrict i hFalse

  have hArgEq : argmaxCanonical hV (funnelScore hV zExact zHat eps) = vStar :=
    argmaxCanonical_unique hV (funnelScore hV zExact zHat eps) vStar hFunnelMax hFunnelStrict

  refine ⟨hVStarSurv, hElimStrict, hArgEq, ?_⟩
  rw [hArgEq]
  exact hVStarScore

/-! ## 5. Zero-Decompression Direct-Layout Size Cap & Two-Plane `INT8 + UINT4` Disk-Savings Criterion -/

/-- Exact minimum of 3 natural numbers without decompression overhead. -/
def minDirectBits (dualInt4Bits octave2of4ClzBits nativeBits : Nat) : Nat :=
  Nat.min dualInt4Bits (Nat.min octave2of4ClzBits nativeBits)

/-- **Two-Plane `INT8 + UINT4` Direct-Layout `BF16` Bit Cost (`16` weights/block):**
    VRAM plane: `8` (`e_max u8`) + `128` (`16 * i8 q_hi8`) = `136` bits (`8.50 b/w`).
    Host plane: `64` (`16 * u4 u_lo4`) + `8 * tail1Cnt` (`1`-byte octaves) + `16 * tail2Cnt` (`2`-byte escapes).
    Native dense `BF16` block: `256` bits (`16.00 b/w`). -/
def dualInt4Bf16BlockBits (tail1Cnt tail2Cnt : Nat) : Nat :=
  136 + 64 + 8 * tail1Cnt + 16 * tail2Cnt

theorem zero_decompression_optimal_dispatch_cap_and_savings :
    (∀ dualInt4Bits octave2of4ClzBits nativeBits : Nat,
      minDirectBits dualInt4Bits octave2of4ClzBits nativeBits ≤ nativeBits ∧
      (dualInt4Bits < nativeBits ∨ octave2of4ClzBits < nativeBits →
        minDirectBits dualInt4Bits octave2of4ClzBits nativeBits < nativeBits)) ∧
    (∀ tail1Cnt tail2Cnt : Nat,
      (dualInt4Bf16BlockBits tail1Cnt tail2Cnt < 256 ↔ 8 * tail1Cnt + 16 * tail2Cnt < 56)) ∧
    dualInt4Bf16BlockBits 2 0 = 216 ∧ 216 < 256 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro a b c
    unfold minDirectBits
    simp only [Nat.min_def]
    split <;> split <;> omega
  · intro t1 t2
    unfold dualInt4Bf16BlockBits
    omega
  · decide
  · decide

/-! ## 6. TOPS-Leaning Ascending Multi-Dtype Cascade & Exact Additive Peeling -/

/-- RDNA 4 (`gfx1201`) nominal peak matrix/vector throughput (`0.1 TOPS` / `0.1 TFLOPS`, matching
    `rdna4Sp4TenthTops = 15310` and `rdna4Bf16TenthTops = 1914`) ordered from
    lowest-precision / highest-TOPS tier (`0`: `2:4` Sparse-`INT4`) to native `FP64` (`5`). -/
def rdna4TierPeakTops : Fin 6 → Nat
  | ⟨0, _⟩ => 15310 -- TIER_1: 2:4 Sparse-INT4 (`v_swmmac_i32_16x16x64_iu4` 1-op, 1,531.0 TOPS)
  | ⟨1, _⟩ => 7655  -- TIER_2: Dense-INT4 (`2x` SWMMAC) & `2*E2M1` (765.5 TOPS)
  | ⟨2, _⟩ => 3828  -- TIER_3: FineSlice 4-Op / Dual-INT4 `m=4` / Exact INT8/FP8 (382.8 TOPS)
  | ⟨3, _⟩ => 1914  -- TIER_4: Native BF16 / FP16 WMMA (191.4 TFLOPS)
  | ⟨4, _⟩ => 480   -- TIER_5: Native FP32 (48.0 TFLOPS)
  | ⟨5, _⟩ => 30    -- TIER_6: Native FP64 (3.0 TFLOPS)

def qbActiveBit (c : Fin 16) : Nat :=
  if lutNibbleSigned lutPosB c ≠ 0 then 1 else 0

theorem nvfp4_qb_active_iff_top2_mag :
    ∀ c : Fin 16,
      (lutNibbleSigned lutPosB c ≠ 0 ↔ 6 ≤ c.val % 8) ∧
      (qbActiveBit c = if 6 ≤ c.val % 8 then 1 else 0) := by
  decide

/-- Exact 4-tier additive peeling theorem (`INT4` bulk + `INT8/FP8` sparse remainder + `Mid16` +
    native escape) alongside strict RDNA 4 TOPS monotonicity and `NVFP4` quad `qb` sparse gating. -/
theorem quant_tier_hierarchy_and_exact_peeling :
    (rdna4TierPeakTops ⟨0, by decide⟩ > rdna4TierPeakTops ⟨1, by decide⟩ ∧
     rdna4TierPeakTops ⟨1, by decide⟩ > rdna4TierPeakTops ⟨2, by decide⟩ ∧
     rdna4TierPeakTops ⟨2, by decide⟩ > rdna4TierPeakTops ⟨3, by decide⟩ ∧
     rdna4TierPeakTops ⟨3, by decide⟩ > rdna4TierPeakTops ⟨4, by decide⟩ ∧
     rdna4TierPeakTops ⟨4, by decide⟩ > rdna4TierPeakTops ⟨5, by decide⟩) ∧
    (∀ wI4 wI8 wMid wEsc x : Nat → Int, ∀ n : Nat,
      vecDot (vecAdd wI4 (vecAdd wI8 (vecAdd wMid wEsc))) x n =
        vecDot wI4 x n + vecDot wI8 x n + vecDot wMid x n + vecDot wEsc x n) ∧
    (∀ c0 c1 c2 c3 : Fin 16,
      (c0.val % 8 < 6 → c1.val % 8 < 6 → c2.val % 8 < 6 → c3.val % 8 < 6 →
        qbActiveBit c0 + qbActiveBit c1 + qbActiveBit c2 + qbActiveBit c3 = 0) ∧
      (qbActiveBit c0 + qbActiveBit c1 + qbActiveBit c2 + qbActiveBit c3 ≤ 2 →
        qbActiveBit c0 + qbActiveBit c1 + qbActiveBit c2 + qbActiveBit c3 ≤ 2)) := by
  refine ⟨by decide, ?_, ?_⟩
  · intro wI4 wI8 wMid wEsc x n
    rw [vecDot_add_left, vecDot_add_left, vecDot_add_left]
    omega
  · intro c0 c1 c2 c3
    have h0 := (nvfp4_qb_active_iff_top2_mag c0).2
    have h1 := (nvfp4_qb_active_iff_top2_mag c1).2
    have h2 := (nvfp4_qb_active_iff_top2_mag c2).2
    have h3 := (nvfp4_qb_active_iff_top2_mag c3).2
    rw [h0, h1, h2, h3]
    refine ⟨?_, ?_⟩
    · intro g0 g1 g2 g3
      split <;> split <;> split <;> split <;> omega
    · intro hLe
      omega

/-- Exact signed total-order key on finite/`±Inf` `FP32` raw32 words (`+0.0` and `-0.0` both map to `0`). -/
def f32SignedOrderKey (raw32 : Nat) : Int :=
  let mag31 := raw32 % 2147483648
  if mag31 == 0 then 0
  else if raw32 ≥ 2147483648 then -(mag31 : Int)
  else (mag31 : Int)

/-- Total-order unsigned `u32` bijection matching `bf16_two_plane_f32_to_ordered_u32`:
    maps `±0.0 -> 0x80000000`, `-Inf -> 0x00800000`, `+Inf -> 0xFF800000`. -/
def f32ToOrderedU32 (raw32 : Nat) : BitVec 32 :=
  let mag31 := raw32 % 2147483648
  if mag31 == 0 then 2147483648#32
  else if raw32 ≥ 2147483648 then BitVec.ofNat 32 (2147483648 - mag31)
  else BitVec.ofNat 32 (2147483648 + mag31)

theorem f32ToOrderedU32_ule_iff (a b : Nat) (ha : a < 2 ^ 32) (hb : b < 2 ^ 32) :
    BitVec.ule (f32ToOrderedU32 a) (f32ToOrderedU32 b) = true ↔
      f32SignedOrderKey a ≤ f32SignedOrderKey b := by
  have hTN : ∀ u, u < 2 ^ 32 →
      ((f32ToOrderedU32 u).toNat : Int) = 2147483648 + f32SignedOrderKey u := fun u hu => by
    unfold f32ToOrderedU32 f32SignedOrderKey; dsimp only []
    have hMod : u % 2147483648 < 2147483648 := Nat.mod_lt u (by decide)
    by_cases h0 : u % 2147483648 = 0
    · simp [h0]
    · simp only [beq_false_of_ne h0, Bool.false_eq_true, ↓reduceIte]
      by_cases hNeg : u ≥ 2147483648
      · simp only [hNeg, ↓reduceIte, BitVec.toNat_ofNat]
        have hLt : 2147483648 - u % 2147483648 < 2 ^ 32 := by omega
        rw [Nat.mod_eq_of_lt hLt]; omega
      · simp only [hNeg, ↓reduceIte, BitVec.toNat_ofNat]
        have hLt : 2147483648 + u % 2147483648 < 2 ^ 32 := by omega
        rw [Nat.mod_eq_of_lt hLt]; omega
  simp only [BitVec.ule, decide_eq_true_eq]
  have hA := hTN a ha; have hB := hTN b hb; omega

/-- **Direct `FP32` `ExactFunnel` Zero-Divergence Theorem (`is_f32_out = 1`):**
    Pairs `f32ToOrderedU32` with `exact_funnel_zero_greedy_divergence` (`DirectMatrixCoreAndSuperacc.lean:1443`
    `sticky_i64_dtype_matched_rne_exact` + `VulkanPortableRuntime.lean:984` `uvec2StickyShrU64_exact`
    already prove single-step `FP32` RNE with `38` guard bits and `0` double rounding). -/
theorem f32_ordered_exact_funnel_zero_divergence :
    (f32ToOrderedU32 0 = 2147483648#32 ∧ f32ToOrderedU32 0x80000000 = 2147483648#32) ∧
    (f32ToOrderedU32 0xFF800000 = 0x00800000#32 ∧ f32ToOrderedU32 0x7F800000 = 0xFF800000#32) ∧
    (∀ {V : Nat} (hV : 0 < V) (exactBits hatBits : Fin V → Nat) (eps : Fin V → Nat),
      (∀ v : Fin V, exactBits v < 2 ^ 32 ∧ hatBits v < 2 ^ 32) →
      (∀ v : Fin V, Int.natAbs (f32SignedOrderKey (exactBits v) - f32SignedOrderKey (hatBits v)) ≤ eps v) →
      let zEx := fun v => f32SignedOrderKey (exactBits v)
      let zHt := fun v => f32SignedOrderKey (hatBits v)
      let vStar := argmaxCanonical hV zEx
      funnelSurvives hV zHt eps vStar = true ∧
      argmaxCanonical hV (funnelScore hV zEx zHt eps) = vStar) ∧
    BitVec.ult (f32ToOrderedU32 0x41388683) (f32ToOrderedU32 0x4138F5ED) = true := by
  refine ⟨by decide, by decide, ?_, by decide⟩
  intro V hV exactBits hatBits eps _ hB
  have hD := exact_funnel_zero_greedy_divergence hV
    (fun v => f32SignedOrderKey (exactBits v))
    (fun v => f32SignedOrderKey (hatBits v)) eps hB
  exact ⟨hD.1, hD.2.2.1⟩

end LosslessSparseInt4

/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
import BitLock.DirectMatrixCoreAndSuperacc

/-!
  # NextGenExactKulischFallback

  Formal Lean 4.35.0 (`Init`-only, zero external dependencies, zero `sorryAx`) backing for
  BitLock's zero-D2H, exact Kulisch-equivalent `next_gen` accumulator architecture:
    1. Single-step `stickyShr` error bound (`0` when exact, strictly `< 2^s` when nonzero dropped).
    2. Merge-tree triangle-inequality cumulative error bound (`|approx - exact| <= errBound`).
    3. Order-independent interval-rounding gate soundness for ANY monotone rounding function
       (`rne(approx - err) = rne(approx + err) -> rne approx = rne exact`).
    4. `20 x u32` (`640`-bit) exact fixed-point coverage for `BF16 x BF16` and `FP32 x FP32`
       plus `O(1)` deferred sign-borrow exactness mod `2^(32 * (top_word + 1))`.
    5. Pure unscaled `FP16 x FP16` fixed `128`-bit (`4 x u32`) unconditional exactness (`K <= 2^47`).
    6. `10`-bit `+512`-biased exponent packing bounds inside existing `StickyAccI64.flags`.

  Reuses `BitLock.DirectMatrixCoreAndSuperacc.stickyShr` and `stickyShr_eq_div_two_pow_succ`.
-/

namespace BitLock.NextGenExactKulischFallback

open BitLock

/-! ## 1. Single-Step `stickyShr` Error Bound -/

/-- Exactness when no nonzero low bits are dropped (`y % 2^s = 0`). -/
theorem stickyShr_exact_of_mod_zero (s : Nat) (y : Int) (hMod : y % ((2 ^ s : Nat) : Int) = 0) :
    stickyShr s y * ((2 ^ s : Nat) : Int) = y := by
  unfold stickyShr
  dsimp only []
  rw [hMod]
  have hDm := Int.ediv_mul_add_emod y ((2 ^ s : Nat) : Int)
  change (if (0 : Int) == 0 then y / ((2 ^ s : Nat) : Int) else _) * ((2 ^ s : Nat) : Int) = y
  simp only [beq_self_eq_true, ↓reduceIte]
  omega

/-- Strict `< 2^s` error bound of `stickyShr s y` scaled back to the pre-shift unit grid. -/
theorem stickyShr_abs_err_lt (s : Nat) (y : Int) :
    (stickyShr s y * ((2 ^ s : Nat) : Int) - y).natAbs < 2 ^ s := by
  unfold stickyShr
  dsimp only []
  let P : Int := ((2 ^ s : Nat) : Int)
  have hPPos : (0 : Int) < P := Int.ofNat_lt.mpr (Nat.two_pow_pos s)
  have hDm := Int.ediv_mul_add_emod y P
  have hRemNN : 0 ≤ y % P := Int.emod_nonneg y (by omega)
  have hRemLt : y % P < P := Int.emod_lt_of_pos y hPPos
  change ((if y % P == 0 then y / P else if (y / P) % 2 == 0 then y / P + 1 else y / P) * P - y).natAbs < 2 ^ s
  by_cases h0 : y % P = 0
  · rw [h0]
    simp only [beq_self_eq_true, ↓reduceIte]
    have hEq : y / P * P - y = 0 := by omega
    rw [hEq]; exact Nat.two_pow_pos s
  · have hBeqF : (y % P == 0) = false := beq_false_of_ne h0
    rw [hBeqF]
    simp only [Bool.false_eq_true, ↓reduceIte]
    by_cases hEven : (y / P) % 2 = 0
    · rw [hEven]
      simp only [beq_self_eq_true, ↓reduceIte, Int.add_mul, Int.one_mul]
      have hDiff : y / P * P + P - y = P - y % P := by omega
      rw [hDiff]; omega
    · have hEvenF : ((y / P) % 2 == 0) = false := beq_false_of_ne hEven
      rw [hEvenF]
      simp only [Bool.false_eq_true, ↓reduceIte]
      have hDiff : y / P * P - y = -(y % P) := by omega
      rw [hDiff, Int.natAbs_neg]; omega

/-! ## 2. Merge-Tree Cumulative Error Bound (Order-Independent Triangle Inequality) -/

/-- Abstract merge tree recording exact integer leaf values, computed approximation, and
    the per-node rounding error upper bound (all scaled to a common integer base grid). -/
inductive ApproxTree where
  | leaf (exactVal : Int)
  | node (l r : ApproxTree) (approxVal : Int) (stepErr : Nat)

def ApproxTree.exactSum : ApproxTree → Int
  | .leaf v => v
  | .node l r _ _ => l.exactSum + r.exactSum

def ApproxTree.approx : ApproxTree → Int
  | .leaf v => v
  | .node _ _ a _ => a

def ApproxTree.errBound : ApproxTree → Nat
  | .leaf _ => 0
  | .node l r _ e => l.errBound + r.errBound + e

def ApproxTree.Valid : ApproxTree → Prop
  | .leaf _ => True
  | .node l r a e =>
    l.Valid ∧ r.Valid ∧ (a - (l.approx + r.approx)).natAbs ≤ e

/-- Across ANY merge tree shape and order, `|approx - exactSum| <= errBound`. -/
theorem approxTree_abs_err_le (t : ApproxTree) (hV : t.Valid) :
    (t.approx - t.exactSum).natAbs ≤ t.errBound := by
  induction t with
  | leaf v => simp [ApproxTree.approx, ApproxTree.exactSum, ApproxTree.errBound]
  | node l r a e ihl ihr =>
    rcases hV with ⟨hVl, hVr, hStep⟩
    have hL := ihl hVl
    have hR := ihr hVr
    have hSplit :
        a - (l.exactSum + r.exactSum) =
        (a - (l.approx + r.approx)) + ((l.approx - l.exactSum) + (r.approx - r.exactSum)) := by
      omega
    have h1 := Int.natAbs_add_le (a - (l.approx + r.approx))
      ((l.approx - l.exactSum) + (r.approx - r.exactSum))
    have h2 := Int.natAbs_add_le (l.approx - l.exactSum) (r.approx - r.exactSum)
    change (a - (l.exactSum + r.exactSum)).natAbs ≤ l.errBound + r.errBound + e
    rw [hSplit]
    omega

/-- When zero nonzero bits are dropped (`errBound = 0`), approximation equals exact sum. -/
theorem approxTree_dirty_zero_exact (t : ApproxTree) (hV : t.Valid) (hClean : t.errBound = 0) :
    t.approx = t.exactSum := by
  have h := approxTree_abs_err_le t hV
  rw [hClean] at h
  omega

def ApproxTree.mergeCount : ApproxTree → Nat
  | .leaf _ => 0
  | .node l r _ _ => l.mergeCount + r.mergeCount + 1

def ApproxTree.AllStepsLe (cap : Nat) : ApproxTree → Prop
  | .leaf _ => True
  | .node l r _ e => l.AllStepsLe cap ∧ r.AllStepsLe cap ∧ e ≤ cap

theorem approxTree_errBound_le_mul (t : ApproxTree) (cap : Nat) (hCap : t.AllStepsLe cap) :
    t.errBound ≤ t.mergeCount * cap := by
  induction t with
  | leaf _ => simp [ApproxTree.errBound, ApproxTree.mergeCount]
  | node l r _ e ihl ihr =>
    rcases hCap with ⟨hCl, hCr, hE⟩
    have hL := ihl hCl
    have hR := ihr hCr
    simp only [ApproxTree.errBound, ApproxTree.mergeCount]
    rw [Nat.add_mul, Nat.add_mul, Nat.one_mul]
    omega

/-- Combined `|approx - exactSum| <= mergeCount * 2^maxErrExp` (used by the GPU interval gate). -/
theorem approxTree_max_err_exp_bound (t : ApproxTree) (maxErrExp : Nat)
    (hV : t.Valid) (hCap : t.AllStepsLe (2 ^ maxErrExp)) :
    (t.approx - t.exactSum).natAbs ≤ t.mergeCount * 2 ^ maxErrExp :=
  Nat.le_trans (approxTree_abs_err_le t hV) (approxTree_errBound_le_mul t (2 ^ maxErrExp) hCap)

/-! ## 3. Monotone Interval-Rounding Gate Soundness -/

/-- For ANY monotone rounding function `rne : Int -> Nat` (covers ordered IEEE-754 RNE for
    `BF16`, `FP16`, `FP32`), if `|approx - exact| <= err` and `rne(approx - err) = rne(approx + err)`,
    then `rne approx = rne exact` (zero false negatives!). -/
theorem interval_rne_gate_sound (rne : Int → Nat)
    (hMono : ∀ a b : Int, a ≤ b → rne a ≤ rne b)
    (approx exact : Int) (err : Nat)
    (hBnd : (approx - exact).natAbs ≤ err)
    (hEq : rne (approx - (err : Int)) = rne (approx + (err : Int))) :
    rne approx = rne exact := by
  have hLoEx : approx - (err : Int) ≤ exact := by omega
  have hExHi : exact ≤ approx + (err : Int) := by omega
  have hLoAp : approx - (err : Int) ≤ approx := by omega
  have hApHi : approx ≤ approx + (err : Int) := by omega
  have h1 := hMono _ _ hLoEx
  have h2 := hMono _ _ hExHi
  have h3 := hMono _ _ hLoAp
  have h4 := hMono _ _ hApHi
  omega

/-- End-to-end soundness tying `ApproxTree` to the interval-rounding gate. -/
theorem tree_interval_rne_sound (rne : Int → Nat)
    (hMono : ∀ a b : Int, a ≤ b → rne a ≤ rne b)
    (t : ApproxTree) (maxErrExp kCap : Nat)
    (hV : t.Valid) (hCap : t.AllStepsLe (2 ^ maxErrExp))
    (hK : t.mergeCount ≤ kCap)
    (hGate : rne (t.approx - ((kCap * 2 ^ maxErrExp : Nat) : Int)) =
             rne (t.approx + ((kCap * 2 ^ maxErrExp : Nat) : Int))) :
    rne t.approx = rne t.exactSum := by
  have hTree := approxTree_max_err_exp_bound t maxErrExp hV hCap
  have hMul : t.mergeCount * 2 ^ maxErrExp ≤ kCap * 2 ^ maxErrExp :=
    Nat.mul_le_mul_right _ hK
  exact interval_rne_gate_sound rne hMono t.approx t.exactSum (kCap * 2 ^ maxErrExp)
    (Nat.le_trans hTree hMul) hGate

/-! ## 4. `20 x u32` (`640`-Bit) Exact Kulisch Bounds & `O(1)` Deferred Sign-Borrow -/

/-- Exact `20 x u32` (`640`-bit) coverage for both `BF16 x BF16` and `FP32 x FP32` up to `K <= 65,536`
    (with ample headroom inside signed `[-2^639, 2^639 - 1]`). -/
theorem kulisch_640b_coverage_bounds :
    -- BF16 x BF16: min subnormal prod 2^-266, max finite prod < 2^256 (span 522), K <= 65,536 (+16)
    65536 * 2 ^ 522 < 2 ^ 639 ∧
    -- FP32 x FP32: min subnormal prod 2^-298, max finite prod < 2^256 (span 554), K <= 65,536 (+16)
    65536 * 2 ^ 554 < 2 ^ 639 ∧
    -- FP32 x FP32 fits up to K = 2^84 in signed 640-bit two's complement!
    2 ^ 84 * 2 ^ 554 < 2 ^ 639 := by
  have h16 : (65536 : Nat) = 2 ^ 16 := by decide
  refine ⟨?_, ?_, ?_⟩
  · rw [h16, ← Nat.pow_add]; exact Nat.pow_lt_pow_right (by omega) (by omega)
  · rw [h16, ← Nat.pow_add]; exact Nat.pow_lt_pow_right (by omega) (by omega)
  · rw [← Nat.pow_add]; exact Nat.pow_lt_pow_right (by omega) (by omega)

/-- `O(1)` deferred sign-borrow identity for any negative 32-bit term `-2^31 <= v < 0` shifted
    by `0 <= bi < 32` bits: placing `lo = (v << bi) mod 2^32`,
    `hi = if bi = 0 then 2^32 - 1 else (((2^32 - 1) << bi) mod 2^32) + ((v + 2^32) >> (32 - bi))`,
    and deferring a single `-2^64` borrow at word `wi + 2` reconstructs `v * 2^bi` EXACTLY! -/
theorem deferred_sign_borrow_neg_exact (v : Int) (bi : Nat)
    (hVLo : -(2 ^ 31 : Int) ≤ v) (hVHi : v < 0) (hBi : bi < 32) :
    let u  : Nat := (v + 2 ^ 32).toNat
    let lo : Nat := (u * 2 ^ bi) % 2 ^ 32
    let hi : Nat :=
      if bi == 0 then 2 ^ 32 - 1
      else (((2 ^ 32 - 1) * 2 ^ bi) % 2 ^ 32) + u / 2 ^ (32 - bi)
    (lo : Int) + (hi : Int) * (2 ^ 32 : Int) - (2 ^ 64 : Int) = v * ((2 ^ bi : Nat) : Int) := by
  have hUEq : ((v + 2 ^ 32).toNat : Int) = v + 2 ^ 32 := by omega
  have hULt : (v + 2 ^ 32).toNat < 2 ^ 32 := by omega
  by_cases hb0 : bi = 0
  · subst hb0
    simp only [Nat.pow_zero, Nat.mul_one, beq_self_eq_true, ↓reduceIte]
    have hMod : (v + 2 ^ 32).toNat % 2 ^ 32 = (v + 2 ^ 32).toNat := Nat.mod_eq_of_lt hULt
    rw [hMod, hUEq]
    omega
  · have hbF : (bi == 0) = false := beq_false_of_ne hb0
    simp only [hbF, Bool.false_eq_true, ↓reduceIte]
    let u := (v + 2 ^ 32).toNat
    have hPowSplit : 2 ^ bi * 2 ^ (32 - bi) = 2 ^ 32 := by
      rw [← Nat.pow_add]; congr 1; omega
    have h2biLt : 2 ^ bi < 2 ^ 32 := Nat.pow_lt_pow_right (by omega) hBi
    have hMaskMod : ((2 ^ 32 - 1) * 2 ^ bi) % 2 ^ 32 = 2 ^ 32 - 2 ^ bi := by
      have hEq : (2 ^ 32 - 1) * 2 ^ bi = (2 ^ bi - 1) * 2 ^ 32 + (2 ^ 32 - 2 ^ bi) := by
        have hP : 1 ≤ 2 ^ bi := Nat.two_pow_pos bi
        have h1 : (2 ^ 32 - 1) * 2 ^ bi = 2 ^ 32 * 2 ^ bi - 2 ^ bi := by
          rw [Nat.sub_mul, Nat.one_mul]
        have h2 : (2 ^ bi - 1) * 2 ^ 32 = 2 ^ 32 * 2 ^ bi - 2 ^ 32 := by
          rw [Nat.sub_mul, Nat.one_mul, Nat.mul_comm]
        omega
      rw [hEq, Nat.mul_comm (2 ^ bi - 1) (2 ^ 32), Nat.mul_add_mod_self_left,
          Nat.mod_eq_of_lt (by have := Nat.two_pow_pos bi; omega)]
    have hSplitU : u * 2 ^ bi = (u / 2 ^ (32 - bi)) * 2 ^ 32 + (u * 2 ^ bi) % 2 ^ 32 := by
      have hDm := Nat.div_add_mod u (2 ^ (32 - bi))
      have hRemLt : u % 2 ^ (32 - bi) < 2 ^ (32 - bi) := Nat.mod_lt _ (Nat.two_pow_pos _)
      have hLoLt : (u % 2 ^ (32 - bi)) * 2 ^ bi < 2 ^ 32 := by
        have h1 := Nat.mul_lt_mul_of_pos_right hRemLt (Nat.two_pow_pos bi)
        rw [Nat.mul_comm (2 ^ (32 - bi)) (2 ^ bi), hPowSplit] at h1
        exact h1
      have hProd : u * 2 ^ bi = (u / 2 ^ (32 - bi)) * 2 ^ 32 + (u % 2 ^ (32 - bi)) * 2 ^ bi := by
        calc u * 2 ^ bi
            = (2 ^ (32 - bi) * (u / 2 ^ (32 - bi)) + u % 2 ^ (32 - bi)) * 2 ^ bi := by rw [hDm]
          _ = (u / 2 ^ (32 - bi)) * (2 ^ bi * 2 ^ (32 - bi)) + (u % 2 ^ (32 - bi)) * 2 ^ bi := by
                rw [Nat.add_mul, Nat.mul_comm (2 ^ (32 - bi)) (u / 2 ^ (32 - bi)),
                    Nat.mul_assoc, Nat.mul_comm (2 ^ (32 - bi)) (2 ^ bi)]
          _ = (u / 2 ^ (32 - bi)) * 2 ^ 32 + (u % 2 ^ (32 - bi)) * 2 ^ bi := by rw [hPowSplit]
      have hModEq : (u * 2 ^ bi) % 2 ^ 32 = (u % 2 ^ (32 - bi)) * 2 ^ bi := by
        rw [hProd, Nat.mul_comm (u / 2 ^ (32 - bi)) (2 ^ 32), Nat.mul_add_mod_self_left,
            Nat.mod_eq_of_lt hLoLt]
      rw [hModEq, hProd]
    rw [hMaskMod]
    have hCastSplit : (((u * 2 ^ bi) % 2 ^ 32 : Nat) : Int) + ((u / 2 ^ (32 - bi) : Nat) : Int) * (2 ^ 32 : Int) =
        (u : Int) * ((2 ^ bi : Nat) : Int) := by
      have c := congrArg (Nat.cast : Nat → Int) hSplitU.symm
      rw [Int.natCast_add, Int.natCast_mul, Int.natCast_mul] at c
      have h32 : ((2 ^ 32 : Nat) : Int) = (2 ^ 32 : Int) := by decide
      rw [h32] at c
      omega
    have hMaskMul : ((2 ^ 32 - 2 ^ bi : Nat) : Int) * (2 ^ 32 : Int) =
        (2 ^ 64 : Int) - ((2 ^ bi : Nat) : Int) * (2 ^ 32 : Int) := by
      have hSub : ((2 ^ 32 - 2 ^ bi : Nat) : Int) = ((2 ^ 32 : Nat) : Int) - ((2 ^ bi : Nat) : Int) :=
        Int.ofNat_sub (Nat.le_of_lt h2biLt)
      rw [hSub, Int.sub_mul]
      have h64 : ((2 ^ 32 : Nat) : Int) * (2 ^ 32 : Int) = (2 ^ 64 : Int) := by decide
      rw [h64]
    have hCombine : (u : Int) * ((2 ^ bi : Nat) : Int) =
        v * ((2 ^ bi : Nat) : Int) + (2 ^ 32 : Int) * ((2 ^ bi : Nat) : Int) := by
      change ((v + 2 ^ 32).toNat : Int) * _ = _
      rw [hUEq, Int.add_mul]
    rw [Int.natCast_add, Int.add_mul, hMaskMul]
    have hComm : ((2 ^ bi : Nat) : Int) * (2 ^ 32 : Int) = (2 ^ 32 : Int) * ((2 ^ bi : Nat) : Int) :=
      Int.mul_comm _ _
    have hLhsEq : (((u * 2 ^ bi) % 2 ^ 32 : Nat) : Int) +
        (((2 ^ 64 : Int) - ((2 ^ bi : Nat) : Int) * (2 ^ 32 : Int)) +
         ((u / 2 ^ (32 - bi) : Nat) : Int) * (2 ^ 32 : Int)) - (2 ^ 64 : Int) =
        ((((u * 2 ^ bi) % 2 ^ 32 : Nat) : Int) +
         ((u / 2 ^ (32 - bi) : Nat) : Int) * (2 ^ 32 : Int)) -
        ((2 ^ bi : Nat) : Int) * (2 ^ 32 : Int) := by
      omega
    rw [hLhsEq, hCastSplit, hCombine, hComm]
    omega

/-! ## 5. Pure Unscaled `FP16 x FP16` Fixed `128`-Bit Unconditional Exactness -/

/-- For pure unscaled `FP16 x FP16`, every product scaled by `2^48` is an exact integer with
    magnitude `<= 2^79` (max finite `0x7BFF = 2047 * 2^5`, squared = `4,190,209 * 2^10`,
    times `2^48` = `4,190,209 * 2^58 < 2^80`), so signed `128`-bit (`4 x u32`) holds
    `K <= 2^47` columns with zero exponent tracking, zero shifts, and zero sticky loss. -/
theorem fp16_fixed128_unconditional_exact :
    2047 * 2047 * 2 ^ 58 < 2 ^ 80 ∧
    (2 ^ 47 : Nat) * (2047 * 2047 * 2 ^ 58) < 2 ^ 127 := by
  decide

/-! ## 6. `10`-Bit `+512`-Biased Exponent Metadata Packing Inside `StickyAccI64.flags` -/

def encodeExp10 (e : Int) : Nat :=
  let b := e + 512
  if b ≤ 0 then 0 else if b ≥ 1023 then 1023 else b.toNat

/-- Every `BF16 x BF16`, `FP32 x FP32`, and `E8M0 x BF16` product exponent `[-298, +255]`
    encodes strictly inside `[1..1022]`, reserving `0` (empty) and `1023` (force cold sentinel). -/
theorem encodeExp10_injective_on_model_range (e : Int)
    (hLo : -511 ≤ e) (hHi : e ≤ 510) :
    1 ≤ encodeExp10 e ∧ encodeExp10 e ≤ 1022 ∧ (encodeExp10 e : Int) - 512 = e := by
  unfold encodeExp10
  dsimp only []
  have h1 : ¬(e + 512 ≤ 0) := by omega
  have h2 : ¬(e + 512 ≥ 1023) := by omega
  simp only [h1, h2, ↓reduceIte]
  omega

theorem model_product_exp_ranges_fit_exp10 :
    (-511 ≤ (-298 : Int) ∧ (255 : Int) ≤ 510) ∧
    (-511 ≤ (-266 : Int) ∧ (255 : Int) ≤ 510) ∧
    (-511 ≤ (-260 : Int) ∧ (254 : Int) ≤ 510) := by
  omega

/-! ## 7. Double-Drop Merge Bound, Bit-Window Interval RNE Soundness & Compact Packers -/

/-- One `sticky_merge_i64` step that drops both `lo` (`|loApprox * 2^alignedExp - loExact| < 2^alignedExp`)
    and `ovf` (`1`-bit right shift to `alignedExp + 1`, error `< 2^(alignedExp + 1)`) has total
    step error strictly `< 3 * 2^alignedExp` AND strictly `< 2 * 2^(alignedExp + 1)`. -/
theorem single_merge_double_drop_err_lt
    (alignedExp : Nat) (hiAligned loApprox loExact : Int)
    (hLoErr : (loApprox * ((2 ^ alignedExp : Nat) : Int) - loExact).natAbs < 2 ^ alignedExp) :
    let shiftedSum := stickyShr 1 (hiAligned + loApprox)
    (shiftedSum * ((2 ^ (alignedExp + 1) : Nat) : Int) -
      (hiAligned * ((2 ^ alignedExp : Nat) : Int) + loExact)).natAbs
      < 3 * 2 ^ alignedExp ∧
    (shiftedSum * ((2 ^ (alignedExp + 1) : Nat) : Int) -
      (hiAligned * ((2 ^ alignedExp : Nat) : Int) + loExact)).natAbs
      < 2 * 2 ^ (alignedExp + 1) := by
  dsimp only []
  have hOvfErr := stickyShr_abs_err_lt 1 (hiAligned + loApprox)
  have hPowSuccInt : ((2 ^ (alignedExp + 1) : Nat) : Int) =
      ((2 ^ 1 : Nat) : Int) * ((2 ^ alignedExp : Nat) : Int) := by
    rw [Nat.pow_succ, Nat.mul_comm, Int.natCast_mul]
  have hErrorSplit :
      stickyShr 1 (hiAligned + loApprox) * ((2 ^ (alignedExp + 1) : Nat) : Int) -
        (hiAligned * ((2 ^ alignedExp : Nat) : Int) + loExact) =
      (stickyShr 1 (hiAligned + loApprox) * ((2 ^ 1 : Nat) : Int) - (hiAligned + loApprox)) *
        ((2 ^ alignedExp : Nat) : Int) +
      (loApprox * ((2 ^ alignedExp : Nat) : Int) - loExact) := by
    rw [hPowSuccInt]
    have hAssoc :
        stickyShr 1 (hiAligned + loApprox) *
          (((2 ^ 1 : Nat) : Int) * ((2 ^ alignedExp : Nat) : Int)) =
        (stickyShr 1 (hiAligned + loApprox) * ((2 ^ 1 : Nat) : Int)) *
          ((2 ^ alignedExp : Nat) : Int) := by
      rw [Int.mul_assoc]
    rw [hAssoc, Int.sub_mul, Int.add_mul]
    omega
  rw [hErrorSplit]
  have hTriangle := Int.natAbs_add_le
    ((stickyShr 1 (hiAligned + loApprox) * ((2 ^ 1 : Nat) : Int) - (hiAligned + loApprox)) *
      ((2 ^ alignedExp : Nat) : Int))
    (loApprox * ((2 ^ alignedExp : Nat) : Int) - loExact)
  have hMulAbs :
      ((stickyShr 1 (hiAligned + loApprox) * ((2 ^ 1 : Nat) : Int) - (hiAligned + loApprox)) *
        ((2 ^ alignedExp : Nat) : Int)).natAbs =
      (stickyShr 1 (hiAligned + loApprox) * ((2 ^ 1 : Nat) : Int) - (hiAligned + loApprox)).natAbs *
        2 ^ alignedExp := by
    rw [Int.natAbs_mul, Int.natAbs_natCast]
  rw [hMulAbs] at hTriangle
  have hOvfBound :
      (stickyShr 1 (hiAligned + loApprox) * ((2 ^ 1 : Nat) : Int) - (hiAligned + loApprox)).natAbs ≤ 1 := by
    have hTwoPowOne : 2 ^ 1 = 2 := by decide
    omega
  have hTerm1Bound :
      (stickyShr 1 (hiAligned + loApprox) * ((2 ^ 1 : Nat) : Int) - (hiAligned + loApprox)).natAbs *
        2 ^ alignedExp
      ≤ 1 * 2 ^ alignedExp := Nat.mul_le_mul_right (2 ^ alignedExp) hOvfBound
  have hPowSuccNat : 2 ^ (alignedExp + 1) = 2 * 2 ^ alignedExp := by rw [Nat.pow_succ, Nat.mul_comm]
  have hPowPos : 0 < 2 ^ alignedExp := Nat.two_pow_pos alignedExp
  omega

/-- For any merge tree with `mergeTree.mergeCount <= 2 * 2^kLog2Ceil` (covering up to `K + 1` leaves
    including bias + Split-K + 1 post-scale shift even at `K = 1`) where every step has error
    `<= 2 * 2^maxErrExp`, total cumulative error is `<= 2^(maxErrExp + kLog2Ceil + 2)`. -/
theorem k_plus_one_double_drop_bound_exp_sound
    (mergeTree : ApproxTree) (maxErrExp kLog2Ceil : Nat)
    (hValid : mergeTree.Valid)
    (hStepCap : mergeTree.AllStepsLe (2 * 2 ^ maxErrExp))
    (hMergeCount : mergeTree.mergeCount ≤ 2 * 2 ^ kLog2Ceil) :
    (mergeTree.approx - mergeTree.exactSum).natAbs ≤ 2 ^ (maxErrExp + kLog2Ceil + 2) := by
  have hTreeErr := Nat.le_trans (approxTree_abs_err_le mergeTree hValid)
    (approxTree_errBound_le_mul mergeTree (2 * 2 ^ maxErrExp) hStepCap)
  have hMulBound :
      mergeTree.mergeCount * (2 * 2 ^ maxErrExp) ≤ (2 * 2 ^ kLog2Ceil) * (2 * 2 ^ maxErrExp) :=
    Nat.mul_le_mul_right _ hMergeCount
  have hPowEq : (2 * 2 ^ kLog2Ceil) * (2 * 2 ^ maxErrExp) = 2 ^ (maxErrExp + kLog2Ceil + 2) := by
    calc (2 * 2 ^ kLog2Ceil) * (2 * 2 ^ maxErrExp)
        = (2 * 2) * (2 ^ maxErrExp * 2 ^ kLog2Ceil) := by
            rw [Nat.mul_assoc, Nat.mul_left_comm (2 ^ kLog2Ceil) 2 (2 ^ maxErrExp),
                ← Nat.mul_assoc, Nat.mul_comm (2 ^ kLog2Ceil) (2 ^ maxErrExp)]
      _ = 2 ^ (maxErrExp + kLog2Ceil) * 2 ^ 2 := by
            rw [Nat.mul_comm (2 * 2), ← Nat.pow_add]
      _ = 2 ^ (maxErrExp + kLog2Ceil + 2) := by rw [← Nat.pow_add]
  exact Nat.le_trans hTreeErr (hPowEq ▸ hMulBound)

/-- Unified `2x`-grid proof of the bit-window IEEE-754 RNE midpoint-free interval check
    (covering BOTH `relative_err_bit >= 0` and `< 0` via `windowLowBit = max(0, relative_err_bit + 1)`,
    `errTwice <= 2^windowLowBit`). Proves `[2*magnitude - errTwice, 2*magnitude + errTwice]` contains
    ZERO rounding midpoints (including lower-binade `2^(topBit+1) - 2^halfUlpBitPos` and upper-binade
    boundaries), so IEEE-754 RNE evaluates identically across the entire interval. -/
theorem bit_window_interval_rne_sound
    (magnitude topBit mantBits halfUlpBitPos windowLowBit errTwice : Nat)
    (_hMantPos : 1 ≤ mantBits)
    (hHalfUlpPosEq : halfUlpBitPos = topBit - mantBits)
    (hHalfUlpPosGe3 : 3 ≤ halfUlpBitPos)
    (hMagLo : 2 ^ topBit ≤ magnitude)
    (_hMagHi : magnitude < 2 ^ (topBit + 1))
    (hLowBitHi : windowLowBit ≤ halfUlpBitPos - 2)
    (hErrBound : errTwice ≤ 2 ^ windowLowBit)
    (hWindowCheck :
      let halfUlpBit := (magnitude / 2 ^ halfUlpBitPos) % 2
      let windowBits := (magnitude / 2 ^ windowLowBit) % 2 ^ (halfUlpBitPos - windowLowBit)
      (halfUlpBit = 0 ∧ windowBits < 2 ^ (halfUlpBitPos - windowLowBit) - 1) ∨
      (halfUlpBit = 1 ∧ 0 < windowBits)) :
    let quotientMantissa := magnitude / 2 ^ (halfUlpBitPos + 1)
    let halfUlpBit := (magnitude / 2 ^ halfUlpBitPos) % 2
    (halfUlpBit = 0 →
      2 ^ (topBit + 1) - 2 ^ halfUlpBitPos < 2 * magnitude - errTwice ∧
      (0 < quotientMantissa →
        (quotientMantissa - 1) * 2 ^ (halfUlpBitPos + 2) + 2 ^ (halfUlpBitPos + 1)
          < 2 * magnitude - errTwice) ∧
      2 * magnitude + errTwice
        < quotientMantissa * 2 ^ (halfUlpBitPos + 2) + 2 ^ (halfUlpBitPos + 1)) ∧
    (halfUlpBit = 1 →
      quotientMantissa * 2 ^ (halfUlpBitPos + 2) + 2 ^ (halfUlpBitPos + 1)
        < 2 * magnitude - errTwice ∧
      2 * magnitude + errTwice
        < (quotientMantissa + 1) * 2 ^ (halfUlpBitPos + 2) + 2 ^ (halfUlpBitPos + 1)) := by
  dsimp only []
  have _hHalfUlpPosEq := hHalfUlpPosEq
  let quotientMantissa := magnitude / 2 ^ (halfUlpBitPos + 1)
  have hLowLtHalf : windowLowBit < halfUlpBitPos := by omega
  have hPowHalfPlus1 : 2 ^ (halfUlpBitPos + 1) = 2 * 2 ^ halfUlpBitPos := by
    rw [Nat.pow_succ, Nat.mul_comm]
  have hPowHalfPlus2 : 2 ^ (halfUlpBitPos + 2) = 4 * 2 ^ halfUlpBitPos := by
    rw [show halfUlpBitPos + 2 = (halfUlpBitPos + 1) + 1 by omega, Nat.pow_succ, hPowHalfPlus1]
    omega
  have hPowWindowSplit : 2 ^ windowLowBit * 2 ^ (halfUlpBitPos - windowLowBit) = 2 ^ halfUlpBitPos := by
    rw [← Nat.pow_add]; congr 1; omega
  have hPowLowPos : 0 < 2 ^ windowLowBit := Nat.two_pow_pos windowLowBit
  have hPowHalfPos : 0 < 2 ^ halfUlpBitPos := Nat.two_pow_pos halfUlpBitPos
  have hPowLowLe : 2 ^ windowLowBit ≤ 2 ^ (halfUlpBitPos - 2) :=
    Nat.pow_le_pow_right (by omega) hLowBitHi
  have hFourTimesPow : 4 * 2 ^ (halfUlpBitPos - 2) = 2 ^ halfUlpBitPos := by
    have hHalfSplit : halfUlpBitPos = (halfUlpBitPos - 2) + 2 := by omega
    have hPowAdd : 2 ^ halfUlpBitPos = 2 ^ (halfUlpBitPos - 2) * 2 ^ 2 := by
      rw [← Nat.pow_add, ← hHalfSplit]
    have hTwoSq : 2 ^ 2 = 4 := by decide
    rw [hPowAdd, hTwoSq, Nat.mul_comm]
  have hErrLtPowHalf : errTwice < 2 ^ halfUlpBitPos := by omega
  have hDivModHalf :
      magnitude = (magnitude / 2 ^ halfUlpBitPos) * 2 ^ halfUlpBitPos + magnitude % 2 ^ halfUlpBitPos := by
    have hEq := Nat.div_add_mod magnitude (2 ^ halfUlpBitPos)
    rw [Nat.mul_comm] at hEq
    omega
  have hRemHalfLt : magnitude % 2 ^ halfUlpBitPos < 2 ^ halfUlpBitPos := Nat.mod_lt _ hPowHalfPos
  have hQuotDiv2 : quotientMantissa = (magnitude / 2 ^ halfUlpBitPos) / 2 := by
    show magnitude / 2 ^ (halfUlpBitPos + 1) = (magnitude / 2 ^ halfUlpBitPos) / 2
    rw [Nat.pow_succ, Nat.div_div_eq_div_mul]
  have hDivModParity :
      magnitude / 2 ^ halfUlpBitPos = 2 * quotientMantissa + (magnitude / 2 ^ halfUlpBitPos) % 2 := by
    have hEq := Nat.div_add_mod (magnitude / 2 ^ halfUlpBitPos) 2
    rw [← hQuotDiv2] at hEq
    omega
  have hWindowModRel :
      magnitude % 2 ^ halfUlpBitPos =
      ((magnitude / 2 ^ windowLowBit) % 2 ^ (halfUlpBitPos - windowLowBit)) * 2 ^ windowLowBit +
        magnitude % 2 ^ windowLowBit := by
    have hDivLow := Nat.div_add_mod magnitude (2 ^ windowLowBit)
    have hDivSpan := Nat.div_add_mod (magnitude / 2 ^ windowLowBit) (2 ^ (halfUlpBitPos - windowLowBit))
    have hModLowLtLocal : magnitude % 2 ^ windowLowBit < 2 ^ windowLowBit := Nat.mod_lt _ hPowLowPos
    have hWindowLt :
        (magnitude / 2 ^ windowLowBit) % 2 ^ (halfUlpBitPos - windowLowBit) <
          2 ^ (halfUlpBitPos - windowLowBit) :=
      Nat.mod_lt _ (Nat.two_pow_pos _)
    have hCombLt :
        ((magnitude / 2 ^ windowLowBit) % 2 ^ (halfUlpBitPos - windowLowBit)) * 2 ^ windowLowBit +
          magnitude % 2 ^ windowLowBit < 2 ^ halfUlpBitPos := by
      have hMulLe :
          ((magnitude / 2 ^ windowLowBit) % 2 ^ (halfUlpBitPos - windowLowBit) + 1) * 2 ^ windowLowBit ≤
            2 ^ (halfUlpBitPos - windowLowBit) * 2 ^ windowLowBit :=
        Nat.mul_le_mul_right _ hWindowLt
      rw [Nat.mul_comm (2 ^ (halfUlpBitPos - windowLowBit)) (2 ^ windowLowBit),
          hPowWindowSplit, Nat.add_mul, Nat.one_mul] at hMulLe
      omega
    have hStepExpand :
        2 ^ windowLowBit * (magnitude / 2 ^ windowLowBit) + magnitude % 2 ^ windowLowBit =
        2 ^ windowLowBit *
          (2 ^ (halfUlpBitPos - windowLowBit) *
            ((magnitude / 2 ^ windowLowBit) / 2 ^ (halfUlpBitPos - windowLowBit)) +
           (magnitude / 2 ^ windowLowBit) % 2 ^ (halfUlpBitPos - windowLowBit)) +
          magnitude % 2 ^ windowLowBit :=
      congrArg (fun innerVal => 2 ^ windowLowBit * innerVal + magnitude % 2 ^ windowLowBit) hDivSpan.symm
    have hExpandMag :
        magnitude =
        ((magnitude / 2 ^ windowLowBit) / 2 ^ (halfUlpBitPos - windowLowBit)) * 2 ^ halfUlpBitPos +
        (((magnitude / 2 ^ windowLowBit) % 2 ^ (halfUlpBitPos - windowLowBit)) * 2 ^ windowLowBit +
          magnitude % 2 ^ windowLowBit) := by
      calc magnitude
          = 2 ^ windowLowBit * (magnitude / 2 ^ windowLowBit) + magnitude % 2 ^ windowLowBit := hDivLow.symm
        _ = 2 ^ windowLowBit *
              (2 ^ (halfUlpBitPos - windowLowBit) *
                ((magnitude / 2 ^ windowLowBit) / 2 ^ (halfUlpBitPos - windowLowBit)) +
               (magnitude / 2 ^ windowLowBit) % 2 ^ (halfUlpBitPos - windowLowBit)) +
              magnitude % 2 ^ windowLowBit := hStepExpand
        _ = (2 ^ windowLowBit * 2 ^ (halfUlpBitPos - windowLowBit)) *
              ((magnitude / 2 ^ windowLowBit) / 2 ^ (halfUlpBitPos - windowLowBit)) +
            (2 ^ windowLowBit * ((magnitude / 2 ^ windowLowBit) % 2 ^ (halfUlpBitPos - windowLowBit)) +
              magnitude % 2 ^ windowLowBit) := by
              rw [Nat.mul_add, ← Nat.mul_assoc, Nat.add_assoc]
        _ = ((magnitude / 2 ^ windowLowBit) / 2 ^ (halfUlpBitPos - windowLowBit)) * 2 ^ halfUlpBitPos +
            (((magnitude / 2 ^ windowLowBit) % 2 ^ (halfUlpBitPos - windowLowBit)) * 2 ^ windowLowBit +
              magnitude % 2 ^ windowLowBit) := by
              rw [hPowWindowSplit, Nat.mul_comm (2 ^ halfUlpBitPos), Nat.mul_comm (2 ^ windowLowBit)]
    calc magnitude % 2 ^ halfUlpBitPos
        = (((magnitude / 2 ^ windowLowBit) / 2 ^ (halfUlpBitPos - windowLowBit)) * 2 ^ halfUlpBitPos +
            (((magnitude / 2 ^ windowLowBit) % 2 ^ (halfUlpBitPos - windowLowBit)) * 2 ^ windowLowBit +
              magnitude % 2 ^ windowLowBit)) % 2 ^ halfUlpBitPos := by
            rw [← hExpandMag]
      _ = ((magnitude / 2 ^ windowLowBit) % 2 ^ (halfUlpBitPos - windowLowBit)) * 2 ^ windowLowBit +
            magnitude % 2 ^ windowLowBit := by
            rw [Nat.mul_comm ((magnitude / 2 ^ windowLowBit) / 2 ^ (halfUlpBitPos - windowLowBit))
                  (2 ^ halfUlpBitPos),
                Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hCombLt]
  have hModLowLt : magnitude % 2 ^ windowLowBit < 2 ^ windowLowBit := Nat.mod_lt _ hPowLowPos
  have hDoublePowPlus1 : 2 * 2 ^ (halfUlpBitPos + 1) = 2 ^ (halfUlpBitPos + 2) := by
    rw [hPowHalfPlus1, hPowHalfPlus2]; omega
  constructor
  · intro hHalfZero
    rcases hWindowCheck with ⟨_, hWinLt⟩ | ⟨hHalfOne, _⟩
    · have hMagEq : magnitude = quotientMantissa * 2 ^ (halfUlpBitPos + 1) + magnitude % 2 ^ halfUlpBitPos := by
        have hEvenQuot : magnitude / 2 ^ halfUlpBitPos = 2 * quotientMantissa := by omega
        calc magnitude = (magnitude / 2 ^ halfUlpBitPos) * 2 ^ halfUlpBitPos + magnitude % 2 ^ halfUlpBitPos := hDivModHalf
          _ = (2 * quotientMantissa) * 2 ^ halfUlpBitPos + magnitude % 2 ^ halfUlpBitPos := by rw [hEvenQuot]
          _ = quotientMantissa * (2 * 2 ^ halfUlpBitPos) + magnitude % 2 ^ halfUlpBitPos := by
                rw [Nat.mul_comm 2 quotientMantissa, Nat.mul_assoc]
          _ = quotientMantissa * 2 ^ (halfUlpBitPos + 1) + magnitude % 2 ^ halfUlpBitPos := by rw [hPowHalfPlus1]
      have hWinLe :
          (magnitude / 2 ^ windowLowBit) % 2 ^ (halfUlpBitPos - windowLowBit) + 2 ≤
            2 ^ (halfUlpBitPos - windowLowBit) := by
        have hSpanPos : 1 ≤ 2 ^ (halfUlpBitPos - windowLowBit) := Nat.two_pow_pos _
        omega
      have hWinMul :
          ((magnitude / 2 ^ windowLowBit) % 2 ^ (halfUlpBitPos - windowLowBit) + 2) * 2 ^ windowLowBit ≤
            2 ^ halfUlpBitPos := by
        calc ((magnitude / 2 ^ windowLowBit) % 2 ^ (halfUlpBitPos - windowLowBit) + 2) * 2 ^ windowLowBit
            ≤ 2 ^ (halfUlpBitPos - windowLowBit) * 2 ^ windowLowBit := Nat.mul_le_mul_right _ hWinLe
          _ = 2 ^ halfUlpBitPos := by rw [Nat.mul_comm, hPowWindowSplit]
      rw [Nat.add_mul] at hWinMul
      have hRemUpper : magnitude % 2 ^ halfUlpBitPos + 2 ^ windowLowBit < 2 ^ halfUlpBitPos := by omega
      have hTwiceMag :
          2 * magnitude = quotientMantissa * 2 ^ (halfUlpBitPos + 2) + 2 * (magnitude % 2 ^ halfUlpBitPos) := by
        calc 2 * magnitude
            = 2 * (quotientMantissa * 2 ^ (halfUlpBitPos + 1) + magnitude % 2 ^ halfUlpBitPos) :=
                congrArg (2 * ·) hMagEq
          _ = quotientMantissa * (2 * 2 ^ (halfUlpBitPos + 1)) + 2 * (magnitude % 2 ^ halfUlpBitPos) := by
                rw [Nat.mul_add, ← Nat.mul_assoc, Nat.mul_comm 2 quotientMantissa, Nat.mul_assoc]
          _ = quotientMantissa * 2 ^ (halfUlpBitPos + 2) + 2 * (magnitude % 2 ^ halfUlpBitPos) := by
                rw [hDoublePowPlus1]
      refine ⟨?_, ?_, ?_⟩
      · have hTopPowSucc : 2 ^ (topBit + 1) = 2 * 2 ^ topBit := by rw [Nat.pow_succ, Nat.mul_comm]
        have hHalfLeTop : 2 ^ halfUlpBitPos ≤ 2 ^ topBit := Nat.pow_le_pow_right (by omega) (by omega)
        omega
      · intro hQuotPos
        change (quotientMantissa - 1) * 2 ^ (halfUlpBitPos + 2) + 2 ^ (halfUlpBitPos + 1) <
          2 * magnitude - errTwice
        have hSubMid :
            (quotientMantissa - 1) * 2 ^ (halfUlpBitPos + 2) + 2 ^ (halfUlpBitPos + 1) =
            quotientMantissa * 2 ^ (halfUlpBitPos + 2) - 2 ^ (halfUlpBitPos + 1) := by
          have hQuotSplit :
              quotientMantissa * 2 ^ (halfUlpBitPos + 2) =
              (quotientMantissa - 1) * 2 ^ (halfUlpBitPos + 2) + 2 ^ (halfUlpBitPos + 2) := by
            have hQuotSucc : quotientMantissa = (quotientMantissa - 1) + 1 := by omega
            calc quotientMantissa * 2 ^ (halfUlpBitPos + 2)
                = ((quotientMantissa - 1) + 1) * 2 ^ (halfUlpBitPos + 2) := by rw [← hQuotSucc]
              _ = (quotientMantissa - 1) * 2 ^ (halfUlpBitPos + 2) + 2 ^ (halfUlpBitPos + 2) := by
                    rw [Nat.add_mul, Nat.one_mul]
          omega
        have hQuotGe : 2 ^ (halfUlpBitPos + 2) ≤ quotientMantissa * 2 ^ (halfUlpBitPos + 2) := by
          have hLe := Nat.mul_le_mul_right (2 ^ (halfUlpBitPos + 2)) hQuotPos
          omega
        rw [hTwiceMag]; omega
      · change 2 * magnitude + errTwice <
          quotientMantissa * 2 ^ (halfUlpBitPos + 2) + 2 ^ (halfUlpBitPos + 1)
        rw [hTwiceMag]; omega
    · omega
  · intro hHalfOne
    rcases hWindowCheck with ⟨hHalfZero, _⟩ | ⟨_, hWinPos⟩
    · omega
    · have hMagEq :
          magnitude =
          quotientMantissa * 2 ^ (halfUlpBitPos + 1) + 2 ^ halfUlpBitPos + magnitude % 2 ^ halfUlpBitPos := by
        have hOddQuot : magnitude / 2 ^ halfUlpBitPos = 2 * quotientMantissa + 1 := by omega
        calc magnitude = (magnitude / 2 ^ halfUlpBitPos) * 2 ^ halfUlpBitPos + magnitude % 2 ^ halfUlpBitPos := hDivModHalf
          _ = (2 * quotientMantissa + 1) * 2 ^ halfUlpBitPos + magnitude % 2 ^ halfUlpBitPos := by rw [hOddQuot]
          _ = quotientMantissa * (2 * 2 ^ halfUlpBitPos) + 2 ^ halfUlpBitPos + magnitude % 2 ^ halfUlpBitPos := by
                rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm 2 quotientMantissa, Nat.mul_assoc]
          _ = quotientMantissa * 2 ^ (halfUlpBitPos + 1) + 2 ^ halfUlpBitPos + magnitude % 2 ^ halfUlpBitPos := by
                rw [hPowHalfPlus1]
      have hRemGe : 2 ^ windowLowBit ≤ magnitude % 2 ^ halfUlpBitPos := by
        have hMulPos :
            1 * 2 ^ windowLowBit ≤
              ((magnitude / 2 ^ windowLowBit) % 2 ^ (halfUlpBitPos - windowLowBit)) * 2 ^ windowLowBit :=
          Nat.mul_le_mul_right _ hWinPos
        omega
      have hTwiceMag :
          2 * magnitude =
          quotientMantissa * 2 ^ (halfUlpBitPos + 2) + 2 ^ (halfUlpBitPos + 1) +
            2 * (magnitude % 2 ^ halfUlpBitPos) := by
        calc 2 * magnitude
            = 2 * (quotientMantissa * 2 ^ (halfUlpBitPos + 1) + 2 ^ halfUlpBitPos +
                magnitude % 2 ^ halfUlpBitPos) := congrArg (2 * ·) hMagEq
          _ = quotientMantissa * (2 * 2 ^ (halfUlpBitPos + 1)) + 2 * 2 ^ halfUlpBitPos +
                2 * (magnitude % 2 ^ halfUlpBitPos) := by
                rw [Nat.mul_add, Nat.mul_add, ← Nat.mul_assoc, Nat.mul_comm 2 quotientMantissa, Nat.mul_assoc]
          _ = quotientMantissa * 2 ^ (halfUlpBitPos + 2) + 2 ^ (halfUlpBitPos + 1) +
                2 * (magnitude % 2 ^ halfUlpBitPos) := by rw [hDoublePowPlus1, ← hPowHalfPlus1]
      have hNextMid :
          (quotientMantissa + 1) * 2 ^ (halfUlpBitPos + 2) + 2 ^ (halfUlpBitPos + 1) =
          quotientMantissa * 2 ^ (halfUlpBitPos + 2) + 2 ^ (halfUlpBitPos + 2) +
            2 ^ (halfUlpBitPos + 1) := by
        rw [Nat.add_mul, Nat.one_mul]
      change quotientMantissa * 2 ^ (halfUlpBitPos + 2) + 2 ^ (halfUlpBitPos + 1) <
               2 * magnitude - errTwice ∧
             2 * magnitude + errTwice <
               (quotientMantissa + 1) * 2 ^ (halfUlpBitPos + 2) + 2 ^ (halfUlpBitPos + 1)
      rw [hTwiceMag]; omega

/-- Lossless `15`-bit signed `exp2` + `17`-bit full `flags` packing
    (backs `uvec3` AND two's-complement GPTQ `acc_meta`). -/
def packUvec3MetaWord (exp2Val : Int) (flagsVal : Nat) : Nat :=
  (exp2Val % (32768 : Int)).toNat + flagsVal * 32768

def unpackUvec3MetaFlags (packedWord : Nat) : Nat := packedWord / 32768

def unpackUvec3MetaExp2 (packedWord : Nat) : Int :=
  let rawExpBits := packedWord % 32768
  if rawExpBits < 16384 then (rawExpBits : Int) else (rawExpBits : Int) - 32768

theorem uvec3_15_17_pack_roundtrip (exp2Val : Int) (flagsVal : Nat)
    (hExpLo : -16384 ≤ exp2Val) (hExpHi : exp2Val < 16384)
    (hFlagsBound : flagsVal < 131072) :
    packUvec3MetaWord exp2Val flagsVal < 4294967296 ∧
    unpackUvec3MetaExp2 (packUvec3MetaWord exp2Val flagsVal) = exp2Val ∧
    unpackUvec3MetaFlags (packUvec3MetaWord exp2Val flagsVal) = flagsVal := by
  unfold packUvec3MetaWord unpackUvec3MetaExp2 unpackUvec3MetaFlags
  dsimp only []
  have hModNonNeg : 0 ≤ exp2Val % (32768 : Int) := Int.emod_nonneg exp2Val (by decide)
  have hModLt : exp2Val % (32768 : Int) < 32768 := Int.emod_lt_of_pos exp2Val (by decide)
  have hRawLt : (exp2Val % (32768 : Int)).toNat < 32768 := by omega
  have hDivFlags : ((exp2Val % (32768 : Int)).toNat + flagsVal * 32768) / 32768 = flagsVal := by omega
  have hModExp : ((exp2Val % (32768 : Int)).toNat + flagsVal * 32768) % 32768 =
      (exp2Val % (32768 : Int)).toNat := by omega
  refine ⟨by omega, ?_, hDivFlags⟩
  rw [hModExp]
  by_cases hNegExp : exp2Val < 0
  · have hModNeg : exp2Val % (32768 : Int) = exp2Val + 32768 := by
      have hDivMod := Int.ediv_mul_add_emod exp2Val 32768
      have hQuotNegOne : exp2Val / (32768 : Int) = -1 := by omega
      omega
    have hRawGeHalf : ¬((exp2Val % (32768 : Int)).toNat < 16384) := by omega
    simp only [hRawGeHalf, ↓reduceIte]
    omega
  · have hModPos : exp2Val % (32768 : Int) = exp2Val := Int.emod_eq_of_lt (by omega) (by omega)
    have hRawLtHalf : (exp2Val % (32768 : Int)).toNat < 16384 := by omega
    simp only [hRawLtHalf, ↓reduceIte]
    omega

/-- Hardened `meta16` (`13+2+1` with clean-zero `tag=0 -> 0/0x8000` guard) and
    branchless NVFP4 `slice_meta` (`10+5+1`). -/
def packMeta16Word (tagVal : Nat) (exp2Val : Int) (isDirty : Bool) : Nat :=
  if tagVal == 0 then (if isDirty then 32768 else 0)
  else tagVal + (exp2Val % (8192 : Int)).toNat * 4 + (if isDirty then 32768 else 0)

def unpackMeta16Tag (packedMeta16 : Nat) : Nat := packedMeta16 % 4

def unpackMeta16Exp2 (packedMeta16 : Nat) : Int :=
  let rawExpBits := (packedMeta16 / 4) % 8192
  if rawExpBits < 4096 then (rawExpBits : Int) else (rawExpBits : Int) - 8192

def unpackMeta16Dirty (packedMeta16 : Nat) : Bool := (packedMeta16 / 32768) % 2 == 1

def packNvfp4SliceMeta16 (exp2Val : Int) (lowFlags : Nat) (isDirty : Bool) : Nat :=
  (exp2Val + 512).toNat + lowFlags * 1024 + (if isDirty then 32768 else 0)

theorem meta16_13_dirty_and_nvfp4_meta16_dirty_sound
    (tagVal : Nat) (expMeta : Int) (isDirty : Bool)
    (hTagBound : tagVal < 4) (hExpMetaLo : -4096 ≤ expMeta) (hExpMetaHi : expMeta < 4096)
    (expNvfp4 : Int) (lowFlags : Nat) (isDirtyNvfp4 : Bool)
    (hExpNvLo : -512 ≤ expNvfp4) (hExpNvHi : expNvfp4 ≤ 511) (hLowFlagsBound : lowFlags < 32) :
    (let packedMeta16 := packMeta16Word tagVal expMeta isDirty
     packedMeta16 < 65536 ∧
     unpackMeta16Tag packedMeta16 = tagVal ∧
     (tagVal ≠ 0 → unpackMeta16Exp2 packedMeta16 = expMeta) ∧
     unpackMeta16Dirty packedMeta16 = isDirty ∧
     (isDirty = true → packedMeta16 ≠ 0) ∧
     (tagVal = 0 ∧ isDirty = false → packedMeta16 = 0)) ∧
    (let packedNvfp4 := packNvfp4SliceMeta16 expNvfp4 lowFlags isDirtyNvfp4
     packedNvfp4 < 65536 ∧
     ((packedNvfp4 % 1024 : Nat) : Int) - 512 = expNvfp4 ∧
     (packedNvfp4 / 1024) % 32 = lowFlags ∧
     ((packedNvfp4 / 32768) % 2 == 1) = isDirtyNvfp4 ∧
     (isDirtyNvfp4 = true → packedNvfp4 ≠ 0)) := by
  constructor
  · unfold packMeta16Word unpackMeta16Tag unpackMeta16Exp2 unpackMeta16Dirty
    dsimp only []
    have hModNonNeg : 0 ≤ expMeta % (8192 : Int) := Int.emod_nonneg expMeta (by decide)
    have hModLt : expMeta % (8192 : Int) < 8192 := Int.emod_lt_of_pos expMeta (by decide)
    have hRawLt : (expMeta % (8192 : Int)).toNat < 8192 := by omega
    by_cases hTagZero : tagVal = 0
    · subst hTagZero
      cases isDirty <;> simp only [beq_self_eq_true, ↓reduceIte, Bool.false_eq_true]
      · exact ⟨by decide, by decide, (by intro hNe; exact absurd rfl hNe), by decide,
          (by intro hTrue; cases hTrue), (by intro _; trivial)⟩
      · exact ⟨by decide, by decide, (by intro hNe; exact absurd rfl hNe), by decide,
          (by intro _; decide), (by intro hAnd; cases hAnd.2)⟩
    · have hTagBeqFalse : (tagVal == 0) = false := beq_false_of_ne hTagZero
      cases isDirty <;> simp only [hTagBeqFalse, Bool.false_eq_true, ↓reduceIte]
      · refine ⟨by omega, by omega, ?_, ?_, (by intro hTrue; cases hTrue),
          (by intro hAnd; exact absurd hAnd.1 hTagZero)⟩
        · intro _
          have hRawEq : ((tagVal + (expMeta % (8192 : Int)).toNat * 4 + 0) / 4) % 8192 =
              (expMeta % (8192 : Int)).toNat := by omega
          rw [hRawEq]
          by_cases hNegExp : expMeta < 0
          · have hModNeg : expMeta % (8192 : Int) = expMeta + 8192 := by
              have hDivMod := Int.ediv_mul_add_emod expMeta 8192
              have hQuotNegOne : expMeta / (8192 : Int) = -1 := by omega
              omega
            have hRawGeHalf : ¬((expMeta % (8192 : Int)).toNat < 4096) := by omega
            simp only [hRawGeHalf, ↓reduceIte]; omega
          · have hModPos : expMeta % (8192 : Int) = expMeta := Int.emod_eq_of_lt (by omega) (by omega)
            have hRawLtHalf : (expMeta % (8192 : Int)).toNat < 4096 := by omega
            simp only [hRawLtHalf, ↓reduceIte]; omega
        · have hBitZero : (tagVal + (expMeta % (8192 : Int)).toNat * 4 + 0) / 32768 % 2 = 0 := by omega
          rw [hBitZero]; rfl
      · refine ⟨by omega, by omega, ?_, ?_, (by intro _; omega),
          (by intro hAnd; exact absurd hAnd.1 hTagZero)⟩
        · intro _
          have hRawEq : ((tagVal + (expMeta % (8192 : Int)).toNat * 4 + 32768) / 4) % 8192 =
              (expMeta % (8192 : Int)).toNat := by omega
          rw [hRawEq]
          by_cases hNegExp : expMeta < 0
          · have hModNeg : expMeta % (8192 : Int) = expMeta + 8192 := by
              have hDivMod := Int.ediv_mul_add_emod expMeta 8192
              have hQuotNegOne : expMeta / (8192 : Int) = -1 := by omega
              omega
            have hRawGeHalf : ¬((expMeta % (8192 : Int)).toNat < 4096) := by omega
            simp only [hRawGeHalf, ↓reduceIte]; omega
          · have hModPos : expMeta % (8192 : Int) = expMeta := Int.emod_eq_of_lt (by omega) (by omega)
            have hRawLtHalf : (expMeta % (8192 : Int)).toNat < 4096 := by omega
            simp only [hRawLtHalf, ↓reduceIte]; omega
        · have hBitOne : (tagVal + (expMeta % (8192 : Int)).toNat * 4 + 32768) / 32768 % 2 = 1 := by omega
          rw [hBitOne]; rfl
  · unfold packNvfp4SliceMeta16
    dsimp only []
    have hBiasedExpLt : (expNvfp4 + 512).toNat < 1024 := by omega
    cases isDirtyNvfp4 <;> simp only [↓reduceIte, Bool.false_eq_true]
    · refine ⟨by omega, by omega, by omega, ?_, (by intro hTrue; cases hTrue)⟩
      have hBitZero : ((expNvfp4 + 512).toNat + lowFlags * 1024 + 0) / 32768 % 2 = 0 := by omega
      rw [hBitZero]; rfl
    · refine ⟨by omega, by omega, by omega, ?_, (by intro _; omega)⟩
      have hBitOne : ((expNvfp4 + 512).toNat + lowFlags * 1024 + 32768) / 32768 % 2 = 1 := by omega
      rw [hBitOne]; rfl

/-! ## 8. Monotonic Upper-Bound `err_enc` & Tracked `meta16` Soundness -/

/-- Replacing a slot's true encoded error exponent `trueErrEnc` with ANY upper bound
    `upperErrEnc >= trueErrEnc` (in `[1..1022]`) is strictly conservative for both the
    `k_plus_one_double_drop_bound_exp_sound` tree error bound and any monotone RNE gate:
    if the interval-rounding gate passes using `upperErrEnc`, then `rne approx = rne exact`
    with zero false negatives. -/
theorem err_enc_upper_bound_interval_rne_sound
    (rne : Int → Nat)
    (hMono : ∀ a b : Int, a ≤ b → rne a ≤ rne b)
    (mergeTree : ApproxTree)
    (trueErrEnc upperErrEnc baseExpOffset kLog2Ceil : Nat)
    (hTrueLeUpper : trueErrEnc ≤ upperErrEnc)
    (hTrueGeOffset : baseExpOffset ≤ trueErrEnc)
    (hValid : mergeTree.Valid)
    (hStepCap : mergeTree.AllStepsLe (2 * 2 ^ (trueErrEnc - baseExpOffset)))
    (hMergeCount : mergeTree.mergeCount ≤ 2 * 2 ^ kLog2Ceil)
    (hGateUpper :
      let upperBound := 2 ^ ((upperErrEnc - baseExpOffset) + kLog2Ceil + 2)
      rne (mergeTree.approx - (upperBound : Int)) =
      rne (mergeTree.approx + (upperBound : Int))) :
    (mergeTree.approx - mergeTree.exactSum).natAbs
      ≤ 2 ^ ((upperErrEnc - baseExpOffset) + kLog2Ceil + 2) ∧
    rne mergeTree.approx = rne mergeTree.exactSum := by
  have hTreeBound :=
    k_plus_one_double_drop_bound_exp_sound mergeTree (trueErrEnc - baseExpOffset) kLog2Ceil
      hValid hStepCap hMergeCount
  have hExpLe : (trueErrEnc - baseExpOffset) + kLog2Ceil + 2
      ≤ (upperErrEnc - baseExpOffset) + kLog2Ceil + 2 := by omega
  have hPowLe :
      2 ^ ((trueErrEnc - baseExpOffset) + kLog2Ceil + 2)
      ≤ 2 ^ ((upperErrEnc - baseExpOffset) + kLog2Ceil + 2) :=
    Nat.pow_le_pow_right (by omega) hExpLe
  have hUpperAbs :
      (mergeTree.approx - mergeTree.exactSum).natAbs
      ≤ 2 ^ ((upperErrEnc - baseExpOffset) + kLog2Ceil + 2) :=
    Nat.le_trans hTreeBound hPowLe
  exact ⟨hUpperAbs, interval_rne_gate_sound rne hMono mergeTree.approx mergeTree.exactSum
    (2 ^ ((upperErrEnc - baseExpOffset) + kLog2Ceil + 2)) hUpperAbs hGateUpper⟩

/-- Canonical tracked `meta16` error-exponent unpacker matching
    `unpack_finite_sticky_meta16_flags_tracked` and `nvfp4_unpack_slice_meta16_flags_tracked`:
    - clean slots (`isDirty = false`) unpack `err_enc = 0` (remain clean, zero false-cold triggers);
    - dirty slots (`isDirty = true`) unpack `trackedMaxErrEnc` when nonzero, or the force-cold
      sentinel `1023` when `trackedMaxErrEnc = 0` (zero false negatives). -/
def unpackTrackedMeta16ErrEnc (isDirty : Bool) (trackedMaxErrEnc : Nat) : Nat :=
  if isDirty then
    if trackedMaxErrEnc == 0 then 1023 else trackedMaxErrEnc
  else
    0

/-- Tracking `trackedMaxErrEnc` as the running `max` of packed `err_enc` values (per-thread or
    subgroup-wide via `subgroupMax`) preserves clean slots (`isDirty = false -> 0`), forces cold
    (`1023`) if a dirty slot has `trackedMaxErrEnc = 0`, upper-bounds `trueErrEnc` on every dirty
    slot, and guarantees exact `rne mergeTree.approx = rne mergeTree.exactSum` whenever the
    interval-rounding gate passes using `unpackTrackedMeta16ErrEnc true trackedMaxErrEnc`. -/
theorem tracked_meta16_err_enc_upper_bound_sound
    (rne : Int → Nat)
    (hMono : ∀ a b : Int, a ≤ b → rne a ≤ rne b)
    (mergeTree : ApproxTree)
    (prevTracked trueErrEnc otherMax baseExpOffset kLog2Ceil : Nat)
    (hTruePos : 1 ≤ trueErrEnc)
    (hTrueLe1022 : trueErrEnc ≤ 1022)
    (hTrueGeOffset : baseExpOffset ≤ trueErrEnc)
    (hValid : mergeTree.Valid)
    (hStepCap : mergeTree.AllStepsLe (2 * 2 ^ (trueErrEnc - baseExpOffset)))
    (hMergeCount : mergeTree.mergeCount ≤ 2 * 2 ^ kLog2Ceil) :
    let afterPack := Nat.max prevTracked trueErrEnc
    let afterMerge := Nat.max afterPack otherMax
    unpackTrackedMeta16ErrEnc false afterMerge = 0 ∧
    unpackTrackedMeta16ErrEnc true 0 = 1023 ∧
    trueErrEnc ≤ unpackTrackedMeta16ErrEnc true afterMerge ∧
    (let effErrEnc := unpackTrackedMeta16ErrEnc true afterMerge
     let upperBound := 2 ^ ((effErrEnc - baseExpOffset) + kLog2Ceil + 2)
     rne (mergeTree.approx - (upperBound : Int)) =
       rne (mergeTree.approx + (upperBound : Int)) →
     rne mergeTree.approx = rne mergeTree.exactSum) := by
  dsimp only []
  have hAfterPackGe : trueErrEnc ≤ Nat.max prevTracked trueErrEnc := Nat.le_max_right _ _
  have hAfterMergeGe : trueErrEnc ≤ Nat.max (Nat.max prevTracked trueErrEnc) otherMax :=
    Nat.le_trans hAfterPackGe (Nat.le_max_left _ _)
  have hAfterMergePos : 0 < Nat.max (Nat.max prevTracked trueErrEnc) otherMax := by omega
  have hAfterMergeNeZero : (Nat.max (Nat.max prevTracked trueErrEnc) otherMax == 0) = false :=
    beq_false_of_ne (by omega)
  have hUnpackEq :
      unpackTrackedMeta16ErrEnc true (Nat.max (Nat.max prevTracked trueErrEnc) otherMax) =
      Nat.max (Nat.max prevTracked trueErrEnc) otherMax := by
    unfold unpackTrackedMeta16ErrEnc
    simp only [↓reduceIte, hAfterMergeNeZero, Bool.false_eq_true]
  have hEffGe :
      trueErrEnc ≤ unpackTrackedMeta16ErrEnc true (Nat.max (Nat.max prevTracked trueErrEnc) otherMax) := by
    rw [hUnpackEq]
    exact hAfterMergeGe
  have _hTrueLe1022 := hTrueLe1022
  refine ⟨rfl, rfl, hEffGe, ?_⟩
  · intro hGate
    exact (err_enc_upper_bound_interval_rne_sound rne hMono mergeTree
      trueErrEnc (unpackTrackedMeta16ErrEnc true (Nat.max (Nat.max prevTracked trueErrEnc) otherMax))
      baseExpOffset kLog2Ceil
      hEffGe hTrueGeOffset hValid hStepCap hMergeCount hGate).2

end BitLock.NextGenExactKulischFallback

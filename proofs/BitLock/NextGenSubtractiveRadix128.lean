/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
BitLock/NextGenSubtractiveRadix128.lean

Pure `Init`-only Lean `4.35.0` formalization (`0` `sorry`, `0` `admit`, `0` `native_decide`)
of Route A + Route B Strict `3`-Pass Subtractive Radix-128 Karatsuba, Universal Finite `BF16`
(Normals + ALL `254` Subnormals + `±0.0`) Multi-Band `3`-Pass Decomposition (`0` `Tail16`,
`0` finite `Row-CSR`, `0` `Passthrough`), `Signed-Rounded-512` & Sign-Magnitude `SubtractiveSevenOctave`
Tightened Bit-Plane Gating, and `BitVec 32` Carry-Free `SINT8x4` Subtraction.
-/

namespace BitLock.NextGenSubtractiveRadix128

def vecDot (u v : Nat → Int) : Nat → Int
  | 0 => 0
  | k + 1 => vecDot u v k + u k * v k

def InSint8 (v : Int) : Prop := -128 ≤ v ∧ v ≤ 127
def InSint32 (v : Int) : Prop := -(2 ^ 31 : Int) ≤ v ∧ v < (2 ^ 31 : Int)
def InStickyI64 (v : Int) : Prop := -(2 ^ 62 : Int) < v ∧ v < (2 ^ 62 : Int)

def subtractiveRadix128Split (z : Int) : Int × Int :=
  if 0 ≤ z then
    (z / 128, z % 128)
  else if -16383 ≤ z then
    (-((-z) / 128), -((-z) % 128))
  else
    (-128, z + 16384)

def subtractiveRadix128High (z : Int) : Int := (subtractiveRadix128Split z).1
def subtractiveRadix128Low  (z : Int) : Int := (subtractiveRadix128Split z).2

private theorem vecDot_add_left (u1 u2 v : Nat → Int) :
    ∀ K : Nat, vecDot (fun k => u1 k + u2 k) v K = vecDot u1 v K + vecDot u2 v K
  | 0 => rfl
  | n + 1 => by unfold vecDot; rw [vecDot_add_left u1 u2 v n, Int.add_mul]; omega

private theorem vecDot_sub_left (u1 u2 v : Nat → Int) :
    ∀ K : Nat, vecDot (fun k => u1 k - u2 k) v K = vecDot u1 v K - vecDot u2 v K
  | 0 => rfl
  | n + 1 => by unfold vecDot; rw [vecDot_sub_left u1 u2 v n, Int.sub_mul]; omega

private theorem vecDot_add_right (u v1 v2 : Nat → Int) :
    ∀ K : Nat, vecDot u (fun k => v1 k + v2 k) K = vecDot u v1 K + vecDot u v2 K
  | 0 => rfl
  | n + 1 => by unfold vecDot; rw [vecDot_add_right u v1 v2 n, Int.mul_add]; omega

private theorem vecDot_sub_right (u v1 v2 : Nat → Int) :
    ∀ K : Nat, vecDot u (fun k => v1 k - v2 k) K = vecDot u v1 K - vecDot u v2 K
  | 0 => rfl
  | n + 1 => by unfold vecDot; rw [vecDot_sub_right u v1 v2 n, Int.mul_sub]; omega

private theorem vecDot_scale_pair (c d : Int) (u v : Nat → Int) :
    ∀ K : Nat, vecDot (fun k => c * u k) (fun k => d * v k) K = (c * d) * vecDot u v K
  | 0 => by simp [vecDot]
  | n + 1 => by
    unfold vecDot
    rw [vecDot_scale_pair c d u v n, Int.mul_add]
    have hTerm : (c * u n) * (d * v n) = (c * d) * (u n * v n) := by
      simp only [Int.mul_left_comm, Int.mul_comm]
    rw [hTerm]

private theorem vecDot_sint8_bounds (u v : Nat → Int) :
    ∀ K : Nat, (∀ k, k < K → InSint8 (u k) ∧ InSint8 (v k)) →
      (vecDot u v K).natAbs ≤ K * 16384
  | 0, _ => by simp [vecDot]
  | n + 1, hB => by
    unfold vecDot
    have ih := vecDot_sint8_bounds u v n (fun k hk => hB k (by omega))
    have hn := hB n (by omega)
    unfold InSint8 at hn
    have hU : (u n).natAbs ≤ 128 := by omega
    have hV : (v n).natAbs ≤ 128 := by omega
    have hMul : (u n * v n).natAbs ≤ 16384 := by
      rw [Int.natAbs_mul]; exact Nat.le_trans (Nat.mul_le_mul hU hV) (by decide)
    have hTri := Int.natAbs_add_le (vecDot u v n) (u n * v n)
    rw [Nat.succ_mul]
    omega

private theorem natAbs_le_to_bounds (x : Int) (B : Nat) (h : x.natAbs ≤ B) :
    -(B : Int) ≤ x ∧ x ≤ (B : Int) := by
  rcases Int.natAbs_eq x with hP | hN <;> omega

/-! ## Theorem 1: Sharp `[-16512, +16383]` Contiguous Range & Same-Sign Invariants -/

theorem same_sign_subtractive_radix128_sharp_sint8_iff :
    (∀ z : Int, 128 * subtractiveRadix128High z + subtractiveRadix128Low z = z) ∧
    (∀ z : Int, -16512 ≤ z → z ≤ 16383 →
      InSint8 (subtractiveRadix128High z) ∧ InSint8 (subtractiveRadix128Low z) ∧ InSint8 (subtractiveRadix128High z - subtractiveRadix128Low z)) ∧
    (∀ w1 w0 : Int, InSint8 w1 → InSint8 w0 → InSint8 (w1 - w0) →
      128 * w1 + w0 ≠ -16513 ∧ 128 * w1 + w0 ≠ 16384) ∧
    (subtractiveRadix128Split (-128) = (-1, 0) ∧ ¬ InSint8 (0 - (-128 : Int))) ∧
    (∀ z : Int, -16383 ≤ z → z ≤ 16383 →
      (0 < subtractiveRadix128High z → 0 ≤ subtractiveRadix128Low z ∧ subtractiveRadix128Low z ≤ 127) ∧
      (subtractiveRadix128High z < 0 → -127 ≤ subtractiveRadix128Low z ∧ subtractiveRadix128Low z ≤ 0) ∧
      -127 ≤ subtractiveRadix128High z ∧ subtractiveRadix128High z ≤ 127 ∧
      -127 ≤ subtractiveRadix128Low z ∧ subtractiveRadix128Low z ≤ 127 ∧
      -127 ≤ subtractiveRadix128High z - subtractiveRadix128Low z ∧ subtractiveRadix128High z - subtractiveRadix128Low z ≤ 127) := by
  have hRecon : ∀ z : Int, 128 * subtractiveRadix128High z + subtractiveRadix128Low z = z := by
    intro z
    unfold subtractiveRadix128High subtractiveRadix128Low subtractiveRadix128Split
    by_cases h0 : 0 ≤ z
    · simp only [h0, ↓reduceIte]; have hdm := Int.ediv_mul_add_emod z 128; omega
    · simp only [h0, ↓reduceIte]
      by_cases h1 : -16383 ≤ z
      · simp only [h1, ↓reduceIte]; have hdm := Int.ediv_mul_add_emod (-z) 128; omega
      · simp only [h1, ↓reduceIte]; omega
  refine ⟨hRecon, ?_, ?_, ⟨by decide, by unfold InSint8; decide⟩, ?_⟩
  · intro z hLo hHi
    unfold subtractiveRadix128High subtractiveRadix128Low subtractiveRadix128Split InSint8
    by_cases h0 : 0 ≤ z
    · simp only [h0, ↓reduceIte]
      have hdm := Int.ediv_mul_add_emod z 128
      have hm1 := Int.emod_nonneg z (by decide : (128 : Int) ≠ 0)
      have hm2 := Int.emod_lt_of_pos z (by decide : (0 : Int) < 128)
      omega
    · simp only [h0, ↓reduceIte]
      by_cases h1 : -16383 ≤ z
      · simp only [h1, ↓reduceIte]
        have hdm := Int.ediv_mul_add_emod (-z) 128
        have hm1 := Int.emod_nonneg (-z) (by decide : (128 : Int) ≠ 0)
        have hm2 := Int.emod_lt_of_pos (-z) (by decide : (0 : Int) < 128)
        omega
      · simp only [h1, ↓reduceIte]; omega
  · intro w1 w0 h1 h0 hd; unfold InSint8 at h1 h0 hd; omega
  · intro z hLo hHi
    unfold subtractiveRadix128High subtractiveRadix128Low subtractiveRadix128Split
    by_cases h0 : 0 ≤ z
    · simp only [h0, ↓reduceIte]
      have hdm := Int.ediv_mul_add_emod z 128
      have hm1 := Int.emod_nonneg z (by decide : (128 : Int) ≠ 0)
      have hm2 := Int.emod_lt_of_pos z (by decide : (0 : Int) < 128)
      omega
    · simp only [h0, ↓reduceIte]
      have h1 : -16383 ≤ z := hLo
      simp only [h1, ↓reduceIte]
      have hdm := Int.ediv_mul_add_emod (-z) 128
      have hm1 := Int.emod_nonneg (-z) (by decide : (128 : Int) ≠ 0)
      have hm2 := Int.emod_lt_of_pos (-z) (by decide : (0 : Int) < 128)
      omega

/-! ## Theorem 2: Strict `3`-Pass Subtractive Karatsuba, `A0|A1` `SINT32` Fold & `Band-1 + Band-2` `i64` Bound -/

theorem subtractive_3pass_karatsuba_dot_and_band12_accum_bounds :
    (∀ (zW zA : Nat → Int) (K : Nat),
      let w1 := fun k => subtractiveRadix128High (zW k)
      let w0 := fun k => subtractiveRadix128Low (zW k)
      let wd := fun k => w1 k - w0 k
      let a1 := fun k => subtractiveRadix128High (zA k)
      let a0 := fun k => subtractiveRadix128Low (zA k)
      let ad := fun k => a1 k - a0 k
      let pHH := vecDot w1 a1 K
      let pLL := vecDot w0 a0 K
      let pDD := vecDot wd ad K
      16384 * pHH + 128 * (pHH + pLL - pDD) + pLL = vecDot zW zA K ∧
      (K ≤ 2048 →
        (∀ k, k < K → -16512 ≤ zW k ∧ zW k ≤ 16383 ∧ -16512 ≤ zA k ∧ zA k ≤ 16383) →
        InSint32 pHH ∧ InSint32 pLL ∧ InSint32 pDD ∧ InSint32 (pHH + pLL - pDD))) ∧
    (∀ (zW zA0 zA1 : Nat → Int) (K : Nat),
      K ≤ 64 →
      (∀ k, k < K → -16512 ≤ zW k ∧ zW k ≤ 16383 ∧
                    -16512 ≤ zA0 k ∧ zA0 k ≤ 16383 ∧
                    -16512 ≤ zA1 k ∧ zA1 k ≤ 16383) →
      let w1 := fun k => subtractiveRadix128High (zW k); let w0 := fun k => subtractiveRadix128Low (zW k)
      let a01 := fun k => subtractiveRadix128High (zA0 k); let a00 := fun k => subtractiveRadix128Low (zA0 k)
      let a11 := fun k => subtractiveRadix128High (zA1 k); let a10 := fun k => subtractiveRadix128Low (zA1 k)
      let pHH := 128 * vecDot w1 a01 K + vecDot w1 a11 K
      let pLL := 128 * vecDot w0 a00 K + vecDot w0 a10 K
      let pDD := 128 * vecDot (fun k => w1 k - w0 k) (fun k => a01 k - a00 k) K +
                       vecDot (fun k => w1 k - w0 k) (fun k => a11 k - a10 k) K
      InSint32 pHH ∧ InSint32 pLL ∧ InSint32 pDD ∧ InSint32 (pHH + pLL - pDD) ∧
      16384 * pHH + 128 * (pHH + pLL - pDD) + pLL = vecDot zW (fun k => 128 * zA0 k + zA1 k) K) ∧
    (∀ (zB1 zB2 zA0 zA1 : Nat → Int) (K : Nat),
      K ≤ 64 →
      (∀ k, k < K → -16512 ≤ zB1 k ∧ zB1 k ≤ 16383 ∧
                    -16512 ≤ zB2 k ∧ zB2 k ≤ 16383 ∧
                    -16512 ≤ zA0 k ∧ zA0 k ≤ 16383 ∧
                    -16512 ≤ zA1 k ∧ zA1 k ≤ 16383) →
      let zA := fun k => 128 * zA0 k + zA1 k
      InStickyI64 (128 * vecDot zB1 zA K + vecDot zB2 zA K) ∧
      128 * vecDot zB1 zA K + vecDot zB2 zA K = vecDot (fun k => 128 * zB1 k + zB2 k) zA K) ∧
    (¬ InSint32 (128 * (128 * (64 * 127 * 127 : Int) + (64 * 127 * 127 : Int)))) := by
  have hMain := same_sign_subtractive_radix128_sharp_sint8_iff
  have hRecon := hMain.1
  have hS8 := hMain.2.1
  have hKar : ∀ (zW zA : Nat → Int) (K : Nat),
      16384 * vecDot (fun k => subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128High (zA k)) K +
      128 * (vecDot (fun k => subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128High (zA k)) K +
             vecDot (fun k => subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128Low (zA k)) K -
             vecDot (fun k => subtractiveRadix128High (zW k) - subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128High (zA k) - subtractiveRadix128Low (zA k)) K) +
      vecDot (fun k => subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128Low (zA k)) K = vecDot zW zA K := by
    intro zW zA K
    have hZEq : ∀ n, vecDot zW zA n = vecDot (fun k => 128 * subtractiveRadix128High (zW k) + subtractiveRadix128Low (zW k))
        (fun k => 128 * subtractiveRadix128High (zA k) + subtractiveRadix128Low (zA k)) n := by
      intro n; induction n with
      | zero => rfl
      | succ j ih => unfold vecDot; rw [ih, hRecon (zW j), hRecon (zA j)]
    have hExpDD : vecDot (fun k => subtractiveRadix128High (zW k) - subtractiveRadix128Low (zW k))
        (fun k => subtractiveRadix128High (zA k) - subtractiveRadix128Low (zA k)) K =
        vecDot (fun k => subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128High (zA k)) K -
        vecDot (fun k => subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128Low (zA k)) K -
        vecDot (fun k => subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128High (zA k)) K +
        vecDot (fun k => subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128Low (zA k)) K := by
      rw [vecDot_sub_left, vecDot_sub_right, vecDot_sub_right]; omega
    have hExpZ : vecDot (fun k => 128 * subtractiveRadix128High (zW k) + subtractiveRadix128Low (zW k))
        (fun k => 128 * subtractiveRadix128High (zA k) + subtractiveRadix128Low (zA k)) K =
        16384 * vecDot (fun k => subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128High (zA k)) K +
        128 * (vecDot (fun k => subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128Low (zA k)) K +
               vecDot (fun k => subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128High (zA k)) K) +
        vecDot (fun k => subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128Low (zA k)) K := by
      rw [vecDot_add_left, vecDot_add_right, vecDot_add_right,
          vecDot_scale_pair 128 128,
          show vecDot (fun k => 128 * subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128Low (zA k)) K =
               128 * vecDot (fun k => subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128Low (zA k)) K by
            simpa using vecDot_scale_pair 128 1 (fun k => subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128Low (zA k)) K,
          show vecDot (fun k => subtractiveRadix128Low (zW k)) (fun k => 128 * subtractiveRadix128High (zA k)) K =
               128 * vecDot (fun k => subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128High (zA k)) K by
            simpa using vecDot_scale_pair 1 128 (fun k => subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128High (zA k)) K]
      omega
    rw [hZEq K, hExpZ, hExpDD]; omega
  refine ⟨?_, ?_, ?_, by unfold InSint32; decide⟩
  · intro zW zA K
    dsimp only []
    refine ⟨hKar zW zA K, ?_⟩
    intro hK hRng
    have bHH := vecDot_sint8_bounds (fun k => subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128High (zA k)) K
      (fun k hk => ⟨(hS8 _ (hRng k hk).1 (hRng k hk).2.1).1, (hS8 _ (hRng k hk).2.2.1 (hRng k hk).2.2.2).1⟩)
    have bLL := vecDot_sint8_bounds (fun k => subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128Low (zA k)) K
      (fun k hk => ⟨(hS8 _ (hRng k hk).1 (hRng k hk).2.1).2.1, (hS8 _ (hRng k hk).2.2.1 (hRng k hk).2.2.2).2.1⟩)
    have bDD := vecDot_sint8_bounds
      (fun k => subtractiveRadix128High (zW k) - subtractiveRadix128Low (zW k))
      (fun k => subtractiveRadix128High (zA k) - subtractiveRadix128Low (zA k)) K
      (fun k hk => ⟨(hS8 _ (hRng k hk).1 (hRng k hk).2.1).2.2, (hS8 _ (hRng k hk).2.2.1 (hRng k hk).2.2.2).2.2⟩)
    have rHH := natAbs_le_to_bounds _ (2048 * 16384) (Nat.le_trans bHH (Nat.mul_le_mul_right 16384 hK))
    have rLL := natAbs_le_to_bounds _ (2048 * 16384) (Nat.le_trans bLL (Nat.mul_le_mul_right 16384 hK))
    have rDD := natAbs_le_to_bounds _ (2048 * 16384) (Nat.le_trans bDD (Nat.mul_le_mul_right 16384 hK))
    unfold InSint32; omega
  · intro zW zA0 zA1 K hK hRng
    dsimp only []
    have b0HH := natAbs_le_to_bounds _ (64 * 16384) (Nat.le_trans
      (vecDot_sint8_bounds (fun k => subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128High (zA0 k)) K
        (fun k hk => ⟨(hS8 _ (hRng k hk).1 (hRng k hk).2.1).1, (hS8 _ (hRng k hk).2.2.1 (hRng k hk).2.2.2.1).1⟩))
      (Nat.mul_le_mul_right 16384 hK))
    have b1HH := natAbs_le_to_bounds _ (64 * 16384) (Nat.le_trans
      (vecDot_sint8_bounds (fun k => subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128High (zA1 k)) K
        (fun k hk => ⟨(hS8 _ (hRng k hk).1 (hRng k hk).2.1).1, (hS8 _ (hRng k hk).2.2.2.2.1 (hRng k hk).2.2.2.2.2).1⟩))
      (Nat.mul_le_mul_right 16384 hK))
    have b0LL := natAbs_le_to_bounds _ (64 * 16384) (Nat.le_trans
      (vecDot_sint8_bounds (fun k => subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128Low (zA0 k)) K
        (fun k hk => ⟨(hS8 _ (hRng k hk).1 (hRng k hk).2.1).2.1, (hS8 _ (hRng k hk).2.2.1 (hRng k hk).2.2.2.1).2.1⟩))
      (Nat.mul_le_mul_right 16384 hK))
    have b1LL := natAbs_le_to_bounds _ (64 * 16384) (Nat.le_trans
      (vecDot_sint8_bounds (fun k => subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128Low (zA1 k)) K
        (fun k hk => ⟨(hS8 _ (hRng k hk).1 (hRng k hk).2.1).2.1, (hS8 _ (hRng k hk).2.2.2.2.1 (hRng k hk).2.2.2.2.2).2.1⟩))
      (Nat.mul_le_mul_right 16384 hK))
    have b0DD := natAbs_le_to_bounds _ (64 * 16384) (Nat.le_trans
      (vecDot_sint8_bounds (fun k => subtractiveRadix128High (zW k) - subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128High (zA0 k) - subtractiveRadix128Low (zA0 k)) K
        (fun k hk => ⟨(hS8 _ (hRng k hk).1 (hRng k hk).2.1).2.2, (hS8 _ (hRng k hk).2.2.1 (hRng k hk).2.2.2.1).2.2⟩))
      (Nat.mul_le_mul_right 16384 hK))
    have b1DD := natAbs_le_to_bounds _ (64 * 16384) (Nat.le_trans
      (vecDot_sint8_bounds (fun k => subtractiveRadix128High (zW k) - subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128High (zA1 k) - subtractiveRadix128Low (zA1 k)) K
        (fun k hk => ⟨(hS8 _ (hRng k hk).1 (hRng k hk).2.1).2.2, (hS8 _ (hRng k hk).2.2.2.2.1 (hRng k hk).2.2.2.2.2).2.2⟩))
      (Nat.mul_le_mul_right 16384 hK))
    have hK0 := hKar zW zA0 K
    have hK1 := hKar zW zA1 K
    have hLin : vecDot zW (fun k => 128 * zA0 k + zA1 k) K = 128 * vecDot zW zA0 K + vecDot zW zA1 K := by
      rw [vecDot_add_right, show vecDot zW (fun k => 128 * zA0 k) K = 128 * vecDot zW zA0 K by
        simpa using vecDot_scale_pair 1 128 zW zA0 K]
    unfold InSint32
    refine ⟨by omega, by omega, by omega, by omega, ?_⟩
    rw [hLin, ← hK0, ← hK1]; omega
  · intro zB1 zB2 zA0 zA1 K hK hRng
    dsimp only []
    have hLinW : vecDot (fun k => 128 * zB1 k + zB2 k) (fun k => 128 * zA0 k + zA1 k) K =
        128 * vecDot zB1 (fun k => 128 * zA0 k + zA1 k) K +
        vecDot zB2 (fun k => 128 * zA0 k + zA1 k) K := by
      rw [vecDot_add_left, show vecDot (fun k => 128 * zB1 k) (fun k => 128 * zA0 k + zA1 k) K =
          128 * vecDot zB1 (fun k => 128 * zA0 k + zA1 k) K by
        simpa using vecDot_scale_pair 128 1 zB1 (fun k => 128 * zA0 k + zA1 k) K]
    have hDotBnd : ∀ (u v : Nat → Int) (n : Nat),
        (∀ k, k < n → (u k).natAbs ≤ 16512 ∧ (v k).natAbs ≤ 2130048) →
        (vecDot u v n).natAbs ≤ n * (16512 * 2130048) := by
      intro u v n
      induction n with
      | zero => intro _; simp [vecDot]
      | succ j ih =>
        intro hB
        unfold vecDot
        have hPrev := ih (fun k hk => hB k (by omega))
        have hj := hB j (by omega)
        have hMul : (u j * v j).natAbs ≤ 16512 * 2130048 := by
          rw [Int.natAbs_mul]; exact Nat.mul_le_mul hj.1 hj.2
        have hTri := Int.natAbs_add_le (vecDot u v j) (u j * v j)
        rw [Nat.succ_mul]; omega
    have hABnd : ∀ k, k < K → (128 * zA0 k + zA1 k).natAbs ≤ 2130048 := by
      intro k hk
      have hr := hRng k hk
      have h0 : (zA0 k).natAbs ≤ 16512 := by omega
      have h1 : (zA1 k).natAbs ≤ 16512 := by omega
      have hTri := Int.natAbs_add_le (128 * zA0 k) (zA1 k)
      have hMul : (128 * zA0 k).natAbs = 128 * (zA0 k).natAbs := by rw [Int.natAbs_mul]; rfl
      omega
    have hB1 := natAbs_le_to_bounds _ (64 * (16512 * 2130048)) (Nat.le_trans
      (hDotBnd zB1 (fun k => 128 * zA0 k + zA1 k) K (fun k hk => ⟨by have hr := hRng k hk; omega, hABnd k hk⟩))
      (Nat.mul_le_mul_right _ hK))
    have hB2 := natAbs_le_to_bounds _ (64 * (16512 * 2130048)) (Nat.le_trans
      (hDotBnd zB2 (fun k => 128 * zA0 k + zA1 k) K (fun k hk => ⟨by have hr := hRng k hk; omega, hABnd k hk⟩))
      (Nat.mul_le_mul_right _ hK))
    refine ⟨?_, hLinW.symm⟩
    unfold InStickyI64
    have h64 : ((64 * (16512 * 2130048) : Nat) : Int) = 2250966564864 := by decide
    have h62 : (2 ^ 62 : Int) = 4611686018427387904 := by decide
    omega

/-! ## Theorem 2b: `4`-Pass Direct Subtractive Radix-128 (`W_high`/`W_low` Read-Only Reuse) & `G <= 4` (`K <= 256`) `A0|A1` Fold Bounds -/

theorem subtractive_4pass_direct_dot_and_a0a1_accum_bounds :
    (∀ (zW zA : Nat → Int) (K : Nat),
      let w1 := fun k => subtractiveRadix128High (zW k)
      let w0 := fun k => subtractiveRadix128Low (zW k)
      let a1 := fun k => subtractiveRadix128High (zA k)
      let a0 := fun k => subtractiveRadix128Low (zA k)
      let pHH := vecDot w1 a1 K
      let pLL := vecDot w0 a0 K
      let pHL := vecDot w1 a0 K
      let pLH := vecDot w0 a1 K
      16384 * pHH + 128 * (pHL + pLH) + pLL = vecDot zW zA K ∧
      (K ≤ 2048 →
        (∀ k, k < K → -16512 ≤ zW k ∧ zW k ≤ 16383 ∧ -16512 ≤ zA k ∧ zA k ≤ 16383) →
        InSint32 pHH ∧ InSint32 pLL ∧ InSint32 pHL ∧ InSint32 pLH ∧ InSint32 (pHL + pLH))) ∧
    (∀ (zW zA0 zA1 : Nat → Int) (K : Nat),
      K ≤ 256 →
      (∀ k, k < K → -16512 ≤ zW k ∧ zW k ≤ 16383 ∧
                    -16512 ≤ zA0 k ∧ zA0 k ≤ 16383 ∧
                    -16512 ≤ zA1 k ∧ zA1 k ≤ 16383) →
      let w1 := fun k => subtractiveRadix128High (zW k); let w0 := fun k => subtractiveRadix128Low (zW k)
      let a01 := fun k => subtractiveRadix128High (zA0 k); let a00 := fun k => subtractiveRadix128Low (zA0 k)
      let a11 := fun k => subtractiveRadix128High (zA1 k); let a10 := fun k => subtractiveRadix128Low (zA1 k)
      let mid0 := vecDot w1 a00 K + vecDot w0 a01 K
      let mid1 := vecDot w1 a10 K + vecDot w0 a11 K
      let pHH := 128 * vecDot w1 a01 K + vecDot w1 a11 K
      let pLL := 128 * vecDot w0 a00 K + vecDot w0 a10 K
      let pMid := 128 * mid0 + mid1
      let total := 16384 * pHH + 128 * pMid + pLL
      InSint32 mid0 ∧ InSint32 mid1 ∧ InSint32 pHH ∧ InSint32 pLL ∧ InSint32 pMid ∧
      (-(2 ^ 48 : Int) < total ∧ total < (2 ^ 48 : Int)) ∧
      total = vecDot zW (fun k => 128 * zA0 k + zA1 k) K) := by
  have hMain := same_sign_subtractive_radix128_sharp_sint8_iff
  have hRecon := hMain.1
  have hS8 := hMain.2.1
  have hDirect : ∀ (zW zA : Nat → Int) (K : Nat),
      16384 * vecDot (fun k => subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128High (zA k)) K +
      128 * (vecDot (fun k => subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128Low (zA k)) K +
             vecDot (fun k => subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128High (zA k)) K) +
      vecDot (fun k => subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128Low (zA k)) K = vecDot zW zA K := by
    intro zW zA K
    have hZEq : ∀ n, vecDot zW zA n = vecDot (fun k => 128 * subtractiveRadix128High (zW k) + subtractiveRadix128Low (zW k))
        (fun k => 128 * subtractiveRadix128High (zA k) + subtractiveRadix128Low (zA k)) n := by
      intro n; induction n with
      | zero => rfl
      | succ j ih => unfold vecDot; rw [ih, hRecon (zW j), hRecon (zA j)]
    rw [hZEq K, vecDot_add_left, vecDot_add_right, vecDot_add_right,
        vecDot_scale_pair 128 128,
        show vecDot (fun k => 128 * subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128Low (zA k)) K =
             128 * vecDot (fun k => subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128Low (zA k)) K by
          simpa using vecDot_scale_pair 128 1 (fun k => subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128Low (zA k)) K,
        show vecDot (fun k => subtractiveRadix128Low (zW k)) (fun k => 128 * subtractiveRadix128High (zA k)) K =
             128 * vecDot (fun k => subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128High (zA k)) K by
          simpa using vecDot_scale_pair 1 128 (fun k => subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128High (zA k)) K]
    omega
  constructor
  · intro zW zA K
    dsimp only []
    refine ⟨hDirect zW zA K, ?_⟩
    intro hK hRng
    have bHH := natAbs_le_to_bounds _ (2048 * 16384) (Nat.le_trans
      (vecDot_sint8_bounds (fun k => subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128High (zA k)) K
        (fun k hk => ⟨(hS8 _ (hRng k hk).1 (hRng k hk).2.1).1, (hS8 _ (hRng k hk).2.2.1 (hRng k hk).2.2.2).1⟩))
      (Nat.mul_le_mul_right 16384 hK))
    have bLL := natAbs_le_to_bounds _ (2048 * 16384) (Nat.le_trans
      (vecDot_sint8_bounds (fun k => subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128Low (zA k)) K
        (fun k hk => ⟨(hS8 _ (hRng k hk).1 (hRng k hk).2.1).2.1, (hS8 _ (hRng k hk).2.2.1 (hRng k hk).2.2.2).2.1⟩))
      (Nat.mul_le_mul_right 16384 hK))
    have bHL := natAbs_le_to_bounds _ (2048 * 16384) (Nat.le_trans
      (vecDot_sint8_bounds (fun k => subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128Low (zA k)) K
        (fun k hk => ⟨(hS8 _ (hRng k hk).1 (hRng k hk).2.1).1, (hS8 _ (hRng k hk).2.2.1 (hRng k hk).2.2.2).2.1⟩))
      (Nat.mul_le_mul_right 16384 hK))
    have bLH := natAbs_le_to_bounds _ (2048 * 16384) (Nat.le_trans
      (vecDot_sint8_bounds (fun k => subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128High (zA k)) K
        (fun k hk => ⟨(hS8 _ (hRng k hk).1 (hRng k hk).2.1).2.1, (hS8 _ (hRng k hk).2.2.1 (hRng k hk).2.2.2).1⟩))
      (Nat.mul_le_mul_right 16384 hK))
    unfold InSint32; omega
  · intro zW zA0 zA1 K hK hRng
    dsimp only []
    have b0HH := natAbs_le_to_bounds _ (256 * 16384) (Nat.le_trans
      (vecDot_sint8_bounds (fun k => subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128High (zA0 k)) K
        (fun k hk => ⟨(hS8 _ (hRng k hk).1 (hRng k hk).2.1).1, (hS8 _ (hRng k hk).2.2.1 (hRng k hk).2.2.2.1).1⟩))
      (Nat.mul_le_mul_right 16384 hK))
    have b1HH := natAbs_le_to_bounds _ (256 * 16384) (Nat.le_trans
      (vecDot_sint8_bounds (fun k => subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128High (zA1 k)) K
        (fun k hk => ⟨(hS8 _ (hRng k hk).1 (hRng k hk).2.1).1, (hS8 _ (hRng k hk).2.2.2.2.1 (hRng k hk).2.2.2.2.2).1⟩))
      (Nat.mul_le_mul_right 16384 hK))
    have b0LL := natAbs_le_to_bounds _ (256 * 16384) (Nat.le_trans
      (vecDot_sint8_bounds (fun k => subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128Low (zA0 k)) K
        (fun k hk => ⟨(hS8 _ (hRng k hk).1 (hRng k hk).2.1).2.1, (hS8 _ (hRng k hk).2.2.1 (hRng k hk).2.2.2.1).2.1⟩))
      (Nat.mul_le_mul_right 16384 hK))
    have b1LL := natAbs_le_to_bounds _ (256 * 16384) (Nat.le_trans
      (vecDot_sint8_bounds (fun k => subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128Low (zA1 k)) K
        (fun k hk => ⟨(hS8 _ (hRng k hk).1 (hRng k hk).2.1).2.1, (hS8 _ (hRng k hk).2.2.2.2.1 (hRng k hk).2.2.2.2.2).2.1⟩))
      (Nat.mul_le_mul_right 16384 hK))
    have b0HL := natAbs_le_to_bounds _ (256 * 16384) (Nat.le_trans
      (vecDot_sint8_bounds (fun k => subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128Low (zA0 k)) K
        (fun k hk => ⟨(hS8 _ (hRng k hk).1 (hRng k hk).2.1).1, (hS8 _ (hRng k hk).2.2.1 (hRng k hk).2.2.2.1).2.1⟩))
      (Nat.mul_le_mul_right 16384 hK))
    have b0LH := natAbs_le_to_bounds _ (256 * 16384) (Nat.le_trans
      (vecDot_sint8_bounds (fun k => subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128High (zA0 k)) K
        (fun k hk => ⟨(hS8 _ (hRng k hk).1 (hRng k hk).2.1).2.1, (hS8 _ (hRng k hk).2.2.1 (hRng k hk).2.2.2.1).1⟩))
      (Nat.mul_le_mul_right 16384 hK))
    have b1HL := natAbs_le_to_bounds _ (256 * 16384) (Nat.le_trans
      (vecDot_sint8_bounds (fun k => subtractiveRadix128High (zW k)) (fun k => subtractiveRadix128Low (zA1 k)) K
        (fun k hk => ⟨(hS8 _ (hRng k hk).1 (hRng k hk).2.1).1, (hS8 _ (hRng k hk).2.2.2.2.1 (hRng k hk).2.2.2.2.2).2.1⟩))
      (Nat.mul_le_mul_right 16384 hK))
    have b1LH := natAbs_le_to_bounds _ (256 * 16384) (Nat.le_trans
      (vecDot_sint8_bounds (fun k => subtractiveRadix128Low (zW k)) (fun k => subtractiveRadix128High (zA1 k)) K
        (fun k hk => ⟨(hS8 _ (hRng k hk).1 (hRng k hk).2.1).2.1, (hS8 _ (hRng k hk).2.2.2.2.1 (hRng k hk).2.2.2.2.2).1⟩))
      (Nat.mul_le_mul_right 16384 hK))
    have hD0 := hDirect zW zA0 K
    have hD1 := hDirect zW zA1 K
    have hLin : vecDot zW (fun k => 128 * zA0 k + zA1 k) K = 128 * vecDot zW zA0 K + vecDot zW zA1 K := by
      rw [vecDot_add_right, show vecDot zW (fun k => 128 * zA0 k) K = 128 * vecDot zW zA0 K by
        simpa using vecDot_scale_pair 1 128 zW zA0 K]
    have h48 : (2 ^ 48 : Int) = 281474976710656 := by decide
    unfold InSint32
    refine ⟨by omega, by omega, by omega, by omega, by omega, ⟨by omega, by omega⟩, ?_⟩
    rw [hLin, ← hD0, ← hD1]; omega

/-! ## Theorem 3: Exhaustive `7`-Octave (`delta 0..6`) + `2`-Adic `ctz` (`delta 7..13`) `BF16` Bijection -/

def bf16SevenOctCtzInt (sgn : Bool) (delta m7 : Nat) : Int :=
  let mag : Nat :=
    if delta ≤ 6 then (128 + m7) * 2 ^ (6 - delta)
    else (128 + m7) / 2 ^ (delta - 6)
  if sgn then -(mag : Int) else (mag : Int)

def IsValidSevenOctCtz (delta m7 : Nat) : Prop :=
  m7 < 128 ∧ delta ≤ 13 ∧ (7 ≤ delta → (128 + m7) % 2 ^ (delta - 6) = 0)

def msb14 (mag : Nat) : Nat :=
  if 8192 ≤ mag then 13
  else if 4096 ≤ mag then 12
  else if 2048 ≤ mag then 11
  else if 1024 ≤ mag then 10
  else if 512 ≤ mag then 9
  else if 256 ≤ mag then 8
  else if 128 ≤ mag then 7
  else if 64 ≤ mag then 6
  else if 32 ≤ mag then 5
  else if 16 ≤ mag then 4
  else if 8 ≤ mag then 3
  else if 4 ≤ mag then 2
  else if 2 ≤ mag then 1
  else 0

private theorem msb14_eq_of_bounds (mag k : Nat) (hk : k ≤ 13) (hLo : 2 ^ k ≤ mag) (hHi : mag < 2 ^ (k + 1)) :
    msb14 mag = k := by
  have hCases : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨
                k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ k = 12 ∨ k = 13 := by omega
  rcases hCases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    · unfold msb14
      change _ ≤ mag at hLo
      change mag < _ at hHi
      repeat (first | rw [ite_eq_left (by omega)] | rw [ite_eq_right (by omega)])

def decodeSevenOctCtzBf16 (z : Int) : Bool × Nat × Nat :=
  let sgn := decide (z < 0)
  let mag := z.natAbs
  let msb := msb14 mag
  let delta := 13 - msb
  let m7 := if 7 ≤ msb then (mag / 2 ^ (msb - 7)) - 128 else (mag * 2 ^ (7 - msb)) - 128
  (sgn, delta, m7)

private theorem bf16SevenOctCtz_core_props (delta m7 : Nat) (h : IsValidSevenOctCtz delta m7) :
    let mag := if delta ≤ 6 then (128 + m7) * 2 ^ (6 - delta) else (128 + m7) / 2 ^ (delta - 6)
    1 ≤ mag ∧ mag ≤ 16320 ∧
    msb14 mag = 13 - delta ∧
    (if 7 ≤ msb14 mag then (mag / 2 ^ (msb14 mag - 7)) - 128 else (mag * 2 ^ (7 - msb14 mag)) - 128) = m7 := by
  rcases h with ⟨hm7, hDel, hDiv⟩
  by_cases hd6 : delta ≤ 6
  · simp only [hd6, ↓reduceIte]
    have hPowPos : 0 < 2 ^ (6 - delta) := Nat.pow_pos (by decide)
    have hPowLe : 2 ^ (6 - delta) ≤ 64 :=
      Nat.le_trans (Nat.pow_le_pow_right (by decide) (by omega : 6 - delta ≤ 6)) (by decide)
    have hLo : 2 ^ (13 - delta) ≤ (128 + m7) * 2 ^ (6 - delta) := by
      have hSplit : 2 ^ (13 - delta) = 128 * 2 ^ (6 - delta) := by
        rw [show (128 : Nat) = 2 ^ 7 by decide, ← Nat.pow_add]; congr 1; omega
      rw [hSplit]; exact Nat.mul_le_mul_right _ (by omega)
    have hHi : (128 + m7) * 2 ^ (6 - delta) < 2 ^ ((13 - delta) + 1) := by
      have hSplit : 2 ^ ((13 - delta) + 1) = 256 * 2 ^ (6 - delta) := by
        rw [show (256 : Nat) = 2 ^ 8 by decide, ← Nat.pow_add]; congr 1; omega
      rw [hSplit]; exact Nat.mul_lt_mul_of_pos_right (by omega) hPowPos
    have hMsb : msb14 ((128 + m7) * 2 ^ (6 - delta)) = 13 - delta :=
      msb14_eq_of_bounds _ (13 - delta) (by omega) hLo hHi
    have hGe1 : 1 ≤ (128 + m7) * 2 ^ (6 - delta) :=
      Nat.le_trans (Nat.pow_pos (by decide : 0 < 2)) hLo
    have hLe : (128 + m7) * 2 ^ (6 - delta) ≤ 16320 :=
      Nat.le_trans (Nat.mul_le_mul (by omega : 128 + m7 ≤ 255) hPowLe) (by decide)
    refine ⟨hGe1, hLe, hMsb, ?_⟩
    rw [hMsb, ite_eq_left (by omega : 7 ≤ 13 - delta), show 13 - delta - 7 = 6 - delta by omega,
        Nat.mul_div_cancel _ hPowPos]
    omega
  · simp only [hd6, ↓reduceIte]
    have hDivE : (128 + m7) % 2 ^ (delta - 6) = 0 := hDiv (by omega)
    have hPowPos : 0 < 2 ^ (delta - 6) := Nat.pow_pos (by decide)
    have hMulBack : (128 + m7) / 2 ^ (delta - 6) * 2 ^ (delta - 6) = 128 + m7 := by
      have hdm := Nat.div_add_mod (128 + m7) (2 ^ (delta - 6))
      rw [hDivE, Nat.add_zero, Nat.mul_comm] at hdm
      exact hdm
    have hLo : 2 ^ (13 - delta) ≤ (128 + m7) / 2 ^ (delta - 6) := by
      have hSplit : 2 ^ (13 - delta) * 2 ^ (delta - 6) = 128 := by
        rw [← Nat.pow_add, show (13 - delta) + (delta - 6) = 7 by omega]
      exact Nat.le_of_mul_le_mul_right (by rw [hMulBack, hSplit]; omega) hPowPos
    have hHi : (128 + m7) / 2 ^ (delta - 6) < 2 ^ ((13 - delta) + 1) := by
      have hSplit : 2 ^ ((13 - delta) + 1) * 2 ^ (delta - 6) = 256 := by
        rw [← Nat.pow_add, show ((13 - delta) + 1) + (delta - 6) = 8 by omega]
      exact Nat.lt_of_mul_lt_mul_right (a := 2 ^ (delta - 6)) (by rw [hMulBack, hSplit]; omega)
    have hMsb : msb14 ((128 + m7) / 2 ^ (delta - 6)) = 13 - delta :=
      msb14_eq_of_bounds _ (13 - delta) (by omega) hLo hHi
    have hGe1 : 1 ≤ (128 + m7) / 2 ^ (delta - 6) :=
      Nat.le_trans (Nat.pow_pos (by decide : 0 < 2)) hLo
    have hLe : (128 + m7) / 2 ^ (delta - 6) ≤ 16320 :=
      Nat.le_trans (Nat.div_le_self _ _) (by omega)
    refine ⟨hGe1, hLe, hMsb, ?_⟩
    rw [hMsb, ite_eq_right (by omega : ¬(7 ≤ 13 - delta)), show 7 - (13 - delta) = delta - 6 by omega,
        hMulBack]
    omega

theorem seven_octave_plus_ctz_bf16_bijection_exact :
    (∀ (sgn : Bool) (delta m7 : Nat),
      IsValidSevenOctCtz delta m7 →
      let z := bf16SevenOctCtzInt sgn delta m7
      z ≠ 0 ∧ -16320 ≤ z ∧ z ≤ 16320 ∧
      InSint8 (subtractiveRadix128High z) ∧ InSint8 (subtractiveRadix128Low z) ∧ InSint8 (subtractiveRadix128High z - subtractiveRadix128Low z) ∧
      decodeSevenOctCtzBf16 z = (sgn, delta, m7)) ∧
    (∀ (s1 s2 : Bool) (d1 m1 d2 m2 : Nat),
      IsValidSevenOctCtz d1 m1 → IsValidSevenOctCtz d2 m2 →
      bf16SevenOctCtzInt s1 d1 m1 = bf16SevenOctCtzInt s2 d2 m2 →
      s1 = s2 ∧ d1 = d2 ∧ m1 = m2) := by
  have hRound : ∀ (sgn : Bool) (delta m7 : Nat),
      IsValidSevenOctCtz delta m7 →
      let z := bf16SevenOctCtzInt sgn delta m7
      z ≠ 0 ∧ -16320 ≤ z ∧ z ≤ 16320 ∧ decodeSevenOctCtzBf16 z = (sgn, delta, m7) := by
    intro sgn delta m7 hV
    have hc := bf16SevenOctCtz_core_props delta m7 hV
    dsimp only [bf16SevenOctCtzInt, decodeSevenOctCtzBf16]
    let mag : Nat := if delta ≤ 6 then (128 + m7) * 2 ^ (6 - delta) else (128 + m7) / 2 ^ (delta - 6)
    have hGe1 : 1 ≤ mag := hc.1
    have hLe : mag ≤ 16320 := hc.2.1
    have hMsb : msb14 mag = 13 - delta := hc.2.2.1
    have hM7 : (if 7 ≤ msb14 mag then mag / 2 ^ (msb14 mag - 7) - 128 else mag * 2 ^ (7 - msb14 mag) - 128) = m7 := hc.2.2.2
    have hDel : delta ≤ 13 := hV.2.1
    cases sgn
    · simp only [Bool.false_eq_true, ↓reduceIte]
      have hNegF : decide ((mag : Int) < 0) = false := by simp [decide_eq_false_iff_not]
      have hAbs : ((mag : Int)).natAbs = mag := Int.natAbs_natCast mag
      refine ⟨by omega, by omega, by omega, ?_⟩
      change (decide ((mag : Int) < 0), 13 - msb14 ((mag : Int)).natAbs,
              if 7 ≤ msb14 ((mag : Int)).natAbs then ((mag : Int)).natAbs / 2 ^ (msb14 ((mag : Int)).natAbs - 7) - 128
              else ((mag : Int)).natAbs * 2 ^ (7 - msb14 ((mag : Int)).natAbs) - 128) = (false, delta, m7)
      rw [hNegF, hAbs, hM7, hMsb, show 13 - (13 - delta) = delta by omega]
    · simp only [↓reduceIte]
      have hNegT : decide (-(mag : Int) < 0) = true := by simp; omega
      have hAbs : (-(mag : Int)).natAbs = mag := by rw [Int.natAbs_neg]; exact Int.natAbs_natCast mag
      refine ⟨by omega, by omega, by omega, ?_⟩
      change (decide (-(mag : Int) < 0), 13 - msb14 (-(mag : Int)).natAbs,
              if 7 ≤ msb14 (-(mag : Int)).natAbs then (-(mag : Int)).natAbs / 2 ^ (msb14 (-(mag : Int)).natAbs - 7) - 128
              else (-(mag : Int)).natAbs * 2 ^ (7 - msb14 (-(mag : Int)).natAbs) - 128) = (true, delta, m7)
      rw [hNegT, hAbs, hM7, hMsb, show 13 - (13 - delta) = delta by omega]
  refine ⟨?_, ?_⟩
  · intro sgn delta m7 hV
    have hr := hRound sgn delta m7 hV
    have hs8 := same_sign_subtractive_radix128_sharp_sint8_iff.2.1 (bf16SevenOctCtzInt sgn delta m7)
      (by omega) (by omega)
    exact ⟨hr.1, hr.2.1, hr.2.2.1, hs8.1, hs8.2.1, hs8.2.2, hr.2.2.2⟩
  · intro s1 s2 d1 m1 d2 m2 h1 h2 hEq
    have r1 := (hRound s1 d1 m1 h1).2.2.2
    have r2 := (hRound s2 d2 m2 h2).2.2.2
    rw [hEq] at r1
    have hPair : (s1, d1, m1) = (s2, d2, m2) := r1.symm.trans r2
    exact ⟨congrArg Prod.fst hPair, congrArg (fun p => p.2.1) hPair, congrArg (fun p => p.2.2) hPair⟩

/-! ## Theorem 4: Unconditional `BitVec 32` `3`-Op Carry-Free `SINT8x4` Subtraction -/

def pack4Signed8 (x0 x1 x2 x3 : Int) : BitVec 32 :=
  (BitVec.ofInt 8 x0).setWidth 32 |||
  ((BitVec.ofInt 8 x1).setWidth 32 <<< 8) |||
  ((BitVec.ofInt 8 x2).setWidth 32 <<< 16) |||
  ((BitVec.ofInt 8 x3).setWidth 32 <<< 24)

def swarSub4Signed8 (a b : BitVec 32) : BitVec 32 :=
  ((a ||| 0x80808080#32) - (b &&& 0x7F7F7F7F#32)) ^^^ ((a ^^^ ~~~b) &&& 0x80808080#32)

private theorem nat_add_mul_or (u v s : Nat) (hu : u < 2 ^ s) :
    u + v * 2 ^ s = (u ||| (v * 2 ^ s)) := by
  apply Nat.eq_of_testBit_eq; intro k
  rw [Nat.testBit_or]
  by_cases hk : k < s
  · have hSplit : 2 ^ s = 2 ^ k * 2 ^ (s - k) := by rw [← Nat.pow_add]; congr 1; omega
    have hEven : 2 ∣ 2 ^ (s - k) := by
      have : s - k = (s - k - 1) + 1 := by omega
      rw [this, Nat.pow_succ]; exact ⟨2 ^ (s - k - 1), by omega⟩
    rcases hEven with ⟨q, hq⟩
    have hLow : (v * 2 ^ s).testBit k = false := by
      rw [Nat.testBit_eq_decide_div_mod_eq, hSplit, ← Nat.mul_assoc, Nat.mul_comm v (2 ^ k), Nat.mul_assoc,
          Nat.mul_div_cancel_left _ (Nat.pow_pos (by decide : 0 < 2)), hq]
      have hMul : v * (2 * q) % 2 = 0 := by
        have : v * (2 * q) = 2 * (v * q) := by rw [← Nat.mul_assoc, Nat.mul_comm v 2, Nat.mul_assoc]
        rw [this]; omega
      rw [hMul]; decide
    rw [hLow, Bool.or_false, Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq,
        hSplit, ← Nat.mul_assoc, Nat.mul_comm v (2 ^ k), Nat.mul_assoc,
        Nat.add_mul_div_left _ _ (Nat.pow_pos (by decide : 0 < 2)), hq]
    have hMul : (u / 2 ^ k + v * (2 * q)) % 2 = u / 2 ^ k % 2 := by
      have : v * (2 * q) = 2 * (v * q) := by rw [← Nat.mul_assoc, Nat.mul_comm v 2, Nat.mul_assoc]
      rw [this]; omega
    rw [hMul]
  · have hHi : u.testBit k = false := by
      rw [Nat.testBit_eq_decide_div_mod_eq]
      have hPow : 2 ^ s ≤ 2 ^ k := Nat.pow_le_pow_right (by decide : 0 < 2) (by omega)
      rw [Nat.div_eq_of_lt (by omega)]; decide
    rw [hHi, Bool.false_or, Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq]
    have hSplit : 2 ^ k = 2 ^ s * 2 ^ (k - s) := by rw [← Nat.pow_add]; congr 1; omega
    rw [hSplit, ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul,
        Nat.add_mul_div_right _ _ (Nat.pow_pos (by decide : 0 < 2)),
        Nat.div_eq_of_lt hu, Nat.zero_add,
        Nat.mul_div_cancel _ (Nat.pow_pos (by decide : 0 < 2))]

private theorem nat_or_shift_add_sub (a b s : Nat) (ha : a < 2 ^ s) :
    (a ||| (b <<< s)) = a + b * 2 ^ s := by
  rw [Nat.shiftLeft_eq]
  exact (nat_add_mul_or a b s ha).symm

theorem nat_xor_128 (u : Nat) (hu : u < 256) :
    (u ^^^ 128) = if u < 128 then u + 128 else u - 128 := by
  apply Nat.eq_of_testBit_eq; intro k
  rw [Nat.testBit_xor]
  by_cases hk : k = 7
  · subst hk
    rw [show (128 : Nat).testBit 7 = true by decide]
    by_cases h128 : u < 128
    · simp only [h128, ↓reduceIte, Nat.testBit_eq_decide_div_mod_eq, show (2 ^ 7 : Nat) = 128 by decide]
      have h1 : u / 128 % 2 = 0 := by omega
      have h2 : (u + 128) / 128 % 2 = 1 := by omega
      rw [h1, h2]; decide
    · simp only [h128, ↓reduceIte, Nat.testBit_eq_decide_div_mod_eq, show (2 ^ 7 : Nat) = 128 by decide]
      have h1 : u / 128 % 2 = 1 := by omega
      have h2 : (u - 128) / 128 % 2 = 0 := by omega
      rw [h1, h2]; decide
  · have h128k : (128 : Nat).testBit k = false := by
      rw [show (128 : Nat) = 2 ^ 7 by decide, Nat.testBit_two_pow]; simp [Ne.symm hk]
    rw [h128k, Bool.xor_false]
    by_cases h128 : u < 128
    · simp only [h128, ↓reduceIte]
      have hOr := nat_add_mul_or u 1 7 (by omega)
      rw [Nat.one_mul, show (2 ^ 7 : Nat) = 128 by decide] at hOr
      rw [hOr, Nat.testBit_or, h128k, Bool.or_false]
    · simp only [h128, ↓reduceIte]
      have hOr := nat_add_mul_or (u - 128) 1 7 (by omega)
      rw [Nat.one_mul, show (2 ^ 7 : Nat) = 128 by decide] at hOr
      have huEq : u = (u - 128) + 128 := by omega
      conv => lhs; rw [huEq, hOr]
      rw [Nat.testBit_or, h128k, Bool.or_false]

private theorem swar_sub_byte_exact (x y : BitVec 8) :
    ((x ||| 0x80#8) - (y &&& 0x7F#8)) ^^^ ((x ^^^ ~~~y) &&& 0x80#8) = x - y := by
  have hx := x.isLt; have hy := y.isLt
  have hxOr : (x ||| 0x80#8).toNat = 128 + x.toNat % 128 := by
    rw [BitVec.toNat_or, show (0x80#8 : BitVec 8).toNat = 128 by decide]
    have hSplit : x.toNat = x.toNat % 128 + (x.toNat / 128) * 128 := by omega
    have hOr1 := nat_add_mul_or (x.toNat % 128) (x.toNat / 128) 7 (by omega)
    have hOr2 := nat_add_mul_or (x.toNat % 128) 1 7 (by omega)
    rw [show (2 ^ 7 : Nat) = 128 by decide] at hOr1 hOr2
    rw [Nat.one_mul] at hOr2
    have hEq : (x.toNat ||| 128) = (x.toNat % 128 ||| 128) := by
      apply Nat.eq_of_testBit_eq; intro k
      conv => lhs; rw [hSplit, hOr1]
      rw [Nat.testBit_or, Nat.testBit_or, Nat.testBit_or]
      by_cases hk : k = 7
      · subst hk; simp only [show (128 : Nat).testBit 7 = true by decide, Bool.or_true]
      · have h128k : (128 : Nat).testBit k = false := by
          rw [show (128 : Nat) = 2 ^ 7 by decide, Nat.testBit_two_pow]; simp [Ne.symm hk]
        have hDv : ((x.toNat / 128) * 128).testBit k = false := by
          by_cases h0 : x.toNat / 128 = 0
          · rw [h0, Nat.zero_mul]; simp
          · have h1 : x.toNat / 128 = 1 := by omega
            rw [h1, Nat.one_mul]; exact h128k
        simp [h128k, hDv]
    rw [hEq, ← hOr2]; omega
  have hyAnd : (y &&& 0x7F#8).toNat = y.toNat % 128 := by
    rw [BitVec.toNat_and, show (0x7F#8 : BitVec 8).toNat = 127 by decide,
        Nat.and_two_pow_sub_one_eq_mod y.toNat 7]
  have hDiff : ((x ||| 0x80#8) - (y &&& 0x7F#8)).toNat = 128 + x.toNat % 128 - y.toNat % 128 := by
    rw [BitVec.toNat_sub, hxOr, hyAnd]; omega
  have hNotY : (~~~y).toNat = 255 - y.toNat := by rw [BitVec.toNat_not]
  have hMask80 : ∀ v : BitVec 8, (v &&& 0x80#8).toNat = (v.toNat / 128) * 128 := by
    intro v; have hv := v.isLt
    apply Nat.eq_of_testBit_eq; intro k
    rw [BitVec.toNat_and, show (0x80#8 : BitVec 8).toNat = 128 by decide, Nat.testBit_and]
    by_cases hk : k = 7
    · subst hk
      rw [show (128 : Nat).testBit 7 = true by decide, Bool.and_true,
          Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq, show (2 ^ 7 : Nat) = 128 by decide]
      by_cases h0 : v.toNat / 128 = 0
      · rw [h0]
      · have h1 : v.toNat / 128 = 1 := by omega
        rw [h1]
    · have h128k : (128 : Nat).testBit k = false := by
        rw [show (128 : Nat) = 2 ^ 7 by decide, Nat.testBit_two_pow]; simp [Ne.symm hk]
      rw [h128k, Bool.and_false]
      by_cases h0 : v.toNat / 128 = 0
      · rw [h0, Nat.zero_mul]; simp
      · have h1 : v.toNat / 128 = 1 := by omega
        rw [h1, Nat.one_mul]; exact h128k.symm
  have hTopBit : (x ^^^ ~~~y).toNat / 128 = if (x.toNat / 128 = y.toNat / 128) then 1 else 0 := by
    have h7 : ((x ^^^ ~~~y).toNat).testBit 7 = (x.toNat.testBit 7 != (255 - y.toNat).testBit 7) := by
      rw [BitVec.toNat_xor, hNotY, Nat.testBit_xor]
    have hlt : (x ^^^ ~~~y).toNat < 256 := (x ^^^ ~~~y).isLt
    have htx : x.toNat.testBit 7 = decide (x.toNat / 128 = 1) := by
      rw [Nat.testBit_eq_decide_div_mod_eq, show (2 ^ 7 : Nat) = 128 by decide]
      by_cases h : x.toNat / 128 = 1 <;> simp [h] <;> omega
    have hty : (255 - y.toNat).testBit 7 = decide (y.toNat / 128 = 0) := by
      rw [Nat.testBit_eq_decide_div_mod_eq, show (2 ^ 7 : Nat) = 128 by decide]
      by_cases h : y.toNat / 128 = 0 <;> simp [h] <;> omega
    have htr : ((x ^^^ ~~~y).toNat).testBit 7 = decide ((x ^^^ ~~~y).toNat / 128 = 1) := by
      rw [Nat.testBit_eq_decide_div_mod_eq, show (2 ^ 7 : Nat) = 128 by decide]
      have hDivLt : (x ^^^ ~~~y).toNat / 128 < 2 := by omega
      by_cases h : (x ^^^ ~~~y).toNat / 128 = 1
      · rw [h]
      · have h0 : (x ^^^ ~~~y).toNat / 128 = 0 := by omega
        rw [h0]
    rw [htr, htx, hty] at h7
    by_cases hx1 : x.toNat / 128 = 1 <;> by_cases hy0 : y.toNat / 128 = 0
    · simp only [hx1, hy0, decide_true, bne_self_eq_false, decide_eq_false_iff_not] at h7
      have hNe : ¬(x.toNat / 128 = y.toNat / 128) := by omega
      simp only [hNe, ↓reduceIte]; omega
    · have hy1 : y.toNat / 128 = 1 := by omega
      simp only [hx1, hy0, decide_true, decide_false, Bool.bne_false, decide_eq_true_eq] at h7
      have hEq : x.toNat / 128 = y.toNat / 128 := by omega
      simp only [hEq, ↓reduceIte]; exact h7
    · have hx0 : x.toNat / 128 = 0 := by omega
      simp only [hx1, hy0, decide_false, decide_true, Bool.false_bne, decide_eq_true_eq] at h7
      have hEq : x.toNat / 128 = y.toNat / 128 := by omega
      simp only [hEq, ↓reduceIte]; exact h7
    · have hx0 : x.toNat / 128 = 0 := by omega
      have hy1 : y.toNat / 128 = 1 := by omega
      simp only [hx1, hy0, decide_false, bne_self_eq_false, decide_eq_false_iff_not] at h7
      have hNe : ¬(x.toNat / 128 = y.toNat / 128) := by omega
      simp only [hNe, ↓reduceIte]; omega
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_xor, hMask80, hTopBit, hDiff, BitVec.toNat_sub]
  have hxSp : x.toNat = (x.toNat / 128) * 128 + x.toNat % 128 := by omega
  have hySp : y.toNat = (y.toNat / 128) * 128 + y.toNat % 128 := by omega
  by_cases hSame : x.toNat / 128 = y.toNat / 128
  · simp only [hSame, ↓reduceIte, Nat.one_mul]
    rw [nat_xor_128 _ (by omega)]
    by_cases hLt : 128 + x.toNat % 128 - y.toNat % 128 < 128
    · simp only [hLt, ↓reduceIte]; omega
    · simp only [hLt, ↓reduceIte]; omega
  · simp only [hSame, ↓reduceIte, Nat.zero_mul, Nat.xor_zero]
    omega

private theorem ofInt_sub_bv8 (a b : Int) :
    BitVec.ofInt 8 (a - b) = BitVec.ofInt 8 a - BitVec.ofInt 8 b := by
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_ofInt, BitVec.toNat_sub]
  have hMod : (a - b) % (2 ^ 8 : Nat) = ((a % (2 ^ 8 : Nat)) - (b % (2 ^ 8 : Nat))) % (2 ^ 8 : Nat) :=
    Int.sub_emod a b 256
  have ha1 : 0 ≤ a % 256 := Int.emod_nonneg a (by decide)
  have ha2 : a % 256 < 256 := Int.emod_lt_of_pos a (by decide)
  have hb1 : 0 ≤ b % 256 := Int.emod_nonneg b (by decide)
  have hb2 : b % 256 < 256 := Int.emod_lt_of_pos b (by decide)
  have hEq256 : ((2 ^ 8 : Nat) : Int) = 256 := by decide
  rw [hMod, hEq256]
  omega

theorem swar_carry_free_sint8x4_sub_exact (a0 a1 a2 a3 b0 b1 b2 b3 : Int) :
    swarSub4Signed8 (pack4Signed8 a0 a1 a2 a3) (pack4Signed8 b0 b1 b2 b3) =
      pack4Signed8 (a0 - b0) (a1 - b1) (a2 - b2) (a3 - b3) := by
  have hPackToNat : ∀ (x0 x1 x2 x3 : BitVec 8),
      (x0.setWidth 32 ||| (x1.setWidth 32 <<< 8) ||| (x2.setWidth 32 <<< 16) ||| (x3.setWidth 32 <<< 24)).toNat =
        x0.toNat + x1.toNat * 256 + x2.toNat * 65536 + x3.toNat * 16777216 := by
    intro x0 x1 x2 x3
    have h0 := x0.isLt; have h1 := x1.isLt; have h2 := x2.isLt; have h3 := x3.isLt
    simp only [BitVec.toNat_or, BitVec.toNat_shiftLeft, BitVec.toNat_setWidth,
               Nat.mod_eq_of_lt (by omega : x0.toNat < 2 ^ 32),
               Nat.mod_eq_of_lt (by omega : x1.toNat < 2 ^ 32),
               Nat.mod_eq_of_lt (by omega : x2.toNat < 2 ^ 32),
               Nat.mod_eq_of_lt (by omega : x3.toNat < 2 ^ 32)]
    rw [Nat.mod_eq_of_lt (by rw [Nat.shiftLeft_eq]; omega : x1.toNat <<< 8 < 2 ^ 32),
        Nat.mod_eq_of_lt (by rw [Nat.shiftLeft_eq]; omega : x2.toNat <<< 16 < 2 ^ 32),
        Nat.mod_eq_of_lt (by rw [Nat.shiftLeft_eq]; omega : x3.toNat <<< 24 < 2 ^ 32)]
    rw [nat_or_shift_add_sub x0.toNat x1.toNat 8 (by omega),
        nat_or_shift_add_sub (x0.toNat + x1.toNat * 2 ^ 8) x2.toNat 16 (by omega),
        nat_or_shift_add_sub (x0.toNat + x1.toNat * 2 ^ 8 + x2.toNat * 2 ^ 16) x3.toNat 24 (by omega)]
  have hBv8Ge : ∀ (x : BitVec 8) (k : Nat), 8 ≤ k → x.getLsbD k = false := by
    intro x k hk
    change x.toNat.testBit k = false
    exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le x.isLt (Nat.pow_le_pow_right (by decide) hk))
  have hByteWise : ∀ (x0 x1 x2 x3 y0 y1 y2 y3 : BitVec 8),
      swarSub4Signed8
        (x0.setWidth 32 ||| (x1.setWidth 32 <<< 8) ||| (x2.setWidth 32 <<< 16) ||| (x3.setWidth 32 <<< 24))
        (y0.setWidth 32 ||| (y1.setWidth 32 <<< 8) ||| (y2.setWidth 32 <<< 16) ||| (y3.setWidth 32 <<< 24)) =
      ((x0 - y0).setWidth 32 ||| ((x1 - y1).setWidth 32 <<< 8) |||
       ((x2 - y2).setWidth 32 <<< 16) ||| ((x3 - y3).setWidth 32 <<< 24)) := by
    intro x0 x1 x2 x3 y0 y1 y2 y3
    have hPackBit : ∀ (u0 u1 u2 u3 : BitVec 8) (i : Nat), i < 32 →
        (u0.setWidth 32 ||| (u1.setWidth 32 <<< 8) ||| (u2.setWidth 32 <<< 16) ||| (u3.setWidth 32 <<< 24)).getLsbD i =
          if i < 8 then u0.getLsbD i
          else if i < 16 then u1.getLsbD (i - 8)
          else if i < 24 then u2.getLsbD (i - 16)
          else u3.getLsbD (i - 24) := by
      intro u0 u1 u2 u3 i hi
      simp only [BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_setWidth]
      by_cases h1 : i < 8
      · simp [hi, h1, show i < 16 by omega, show i < 24 by omega]
      · by_cases h2 : i < 16
        · simp [hi, h1, h2, show i < 24 by omega, show i - 8 < 32 by omega, hBv8Ge u0 i (by omega)]
        · by_cases h3 : i < 24
          · simp [hi, h1, h2, h3, show i - 8 < 32 by omega, show i - 16 < 32 by omega,
                  hBv8Ge u0 i (by omega), hBv8Ge u1 (i - 8) (by omega)]
          · simp [hi, h1, h2, h3, show i - 8 < 32 by omega, show i - 16 < 32 by omega, show i - 24 < 32 by omega,
                  hBv8Ge u0 i (by omega), hBv8Ge u1 (i - 8) (by omega), hBv8Ge u2 (i - 16) (by omega)]
    have hOrPack : ∀ (u0 u1 u2 u3 m : BitVec 8),
        (u0.setWidth 32 ||| (u1.setWidth 32 <<< 8) ||| (u2.setWidth 32 <<< 16) ||| (u3.setWidth 32 <<< 24)) |||
        (m.setWidth 32 ||| (m.setWidth 32 <<< 8) ||| (m.setWidth 32 <<< 16) ||| (m.setWidth 32 <<< 24)) =
        ((u0 ||| m).setWidth 32 ||| ((u1 ||| m).setWidth 32 <<< 8) ||| ((u2 ||| m).setWidth 32 <<< 16) ||| ((u3 ||| m).setWidth 32 <<< 24)) := by
      intro u0 u1 u2 u3 m; apply BitVec.eq_of_getLsbD_eq; intro i hi
      rw [BitVec.getLsbD_or, hPackBit _ _ _ _ i hi, hPackBit _ _ _ _ i hi, hPackBit _ _ _ _ i hi]
      by_cases h1 : i < 8
      · simp [h1]
      · by_cases h2 : i < 16
        · simp [h1, h2]
        · by_cases h3 : i < 24 <;> simp [h1, h2, h3]
    have hAndPack : ∀ (u0 u1 u2 u3 m : BitVec 8),
        (u0.setWidth 32 ||| (u1.setWidth 32 <<< 8) ||| (u2.setWidth 32 <<< 16) ||| (u3.setWidth 32 <<< 24)) &&&
        (m.setWidth 32 ||| (m.setWidth 32 <<< 8) ||| (m.setWidth 32 <<< 16) ||| (m.setWidth 32 <<< 24)) =
        ((u0 &&& m).setWidth 32 ||| ((u1 &&& m).setWidth 32 <<< 8) ||| ((u2 &&& m).setWidth 32 <<< 16) ||| ((u3 &&& m).setWidth 32 <<< 24)) := by
      intro u0 u1 u2 u3 m; apply BitVec.eq_of_getLsbD_eq; intro i hi
      rw [BitVec.getLsbD_and, hPackBit _ _ _ _ i hi, hPackBit _ _ _ _ i hi, hPackBit _ _ _ _ i hi]
      by_cases h1 : i < 8
      · simp [h1]
      · by_cases h2 : i < 16
        · simp [h1, h2]
        · by_cases h3 : i < 24 <;> simp [h1, h2, h3]
    have hXorPack : ∀ (u0 u1 u2 u3 v0 v1 v2 v3 : BitVec 8),
        (u0.setWidth 32 ||| (u1.setWidth 32 <<< 8) ||| (u2.setWidth 32 <<< 16) ||| (u3.setWidth 32 <<< 24)) ^^^
        (v0.setWidth 32 ||| (v1.setWidth 32 <<< 8) ||| (v2.setWidth 32 <<< 16) ||| (v3.setWidth 32 <<< 24)) =
        ((u0 ^^^ v0).setWidth 32 ||| ((u1 ^^^ v1).setWidth 32 <<< 8) ||| ((u2 ^^^ v2).setWidth 32 <<< 16) ||| ((u3 ^^^ v3).setWidth 32 <<< 24)) := by
      intro u0 u1 u2 u3 v0 v1 v2 v3; apply BitVec.eq_of_getLsbD_eq; intro i hi
      rw [BitVec.getLsbD_xor, hPackBit _ _ _ _ i hi, hPackBit _ _ _ _ i hi, hPackBit _ _ _ _ i hi]
      by_cases h1 : i < 8
      · simp [h1]
      · by_cases h2 : i < 16
        · simp [h1, h2]
        · by_cases h3 : i < 24 <;> simp [h1, h2, h3]
    have hNotPack : ∀ (v0 v1 v2 v3 : BitVec 8),
        ~~~(v0.setWidth 32 ||| (v1.setWidth 32 <<< 8) ||| (v2.setWidth 32 <<< 16) ||| (v3.setWidth 32 <<< 24)) =
        ((~~~v0).setWidth 32 ||| ((~~~v1).setWidth 32 <<< 8) ||| ((~~~v2).setWidth 32 <<< 16) ||| ((~~~v3).setWidth 32 <<< 24)) := by
      intro v0 v1 v2 v3; apply BitVec.eq_of_getLsbD_eq; intro i hi
      rw [BitVec.getLsbD_not, hPackBit _ _ _ _ i hi, hPackBit _ _ _ _ i hi]
      by_cases h1 : i < 8
      · simp [h1, hi]
      · by_cases h2 : i < 16
        · simp [h1, h2, hi, show i - 8 < 8 by omega]
        · by_cases h3 : i < 24
          · simp [h1, h2, h3, hi, show i - 16 < 8 by omega]
          · simp [h1, h2, h3, hi, show i - 24 < 8 by omega]
    have hNoBorrowSub : ∀ (u0 u1 u2 u3 v0 v1 v2 v3 : BitVec 8),
        128 ≤ u0.toNat → 128 ≤ u1.toNat → 128 ≤ u2.toNat → 128 ≤ u3.toNat →
        v0.toNat < 128 → v1.toNat < 128 → v2.toNat < 128 → v3.toNat < 128 →
        (u0.setWidth 32 ||| (u1.setWidth 32 <<< 8) ||| (u2.setWidth 32 <<< 16) ||| (u3.setWidth 32 <<< 24)) -
        (v0.setWidth 32 ||| (v1.setWidth 32 <<< 8) ||| (v2.setWidth 32 <<< 16) ||| (v3.setWidth 32 <<< 24)) =
        ((u0 - v0).setWidth 32 ||| ((u1 - v1).setWidth 32 <<< 8) ||| ((u2 - v2).setWidth 32 <<< 16) ||| ((u3 - v3).setWidth 32 <<< 24)) := by
      intro u0 u1 u2 u3 v0 v1 v2 v3 hu0 hu1 hu2 hu3 hv0 hv1 hv2 hv3
      apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_sub, hPackToNat, hPackToNat, hPackToNat]
      simp only [BitVec.toNat_sub]
      have lu0 := u0.isLt; have lu1 := u1.isLt; have lu2 := u2.isLt; have lu3 := u3.isLt
      omega
    have hOrGe128 : ∀ (x : BitVec 8), 128 ≤ (x ||| 0x80#8).toNat := by
      intro x
      rw [BitVec.toNat_or, show (0x80#8 : BitVec 8).toNat = 128 by decide]
      have htb : (x.toNat ||| 128).testBit 7 = true := by
        rw [Nat.testBit_or, show (128 : Nat).testBit 7 = true by decide, Bool.or_true]
      rw [Nat.testBit_eq_decide_div_mod_eq] at htb
      have hMod : (x.toNat ||| 128) / 128 % 2 = 1 := by
        simpa [show (2 ^ 7 : Nat) = 128 by decide] using of_decide_eq_true htb
      omega
    have hAndLt128 : ∀ (x : BitVec 8), (x &&& 0x7F#8).toNat < 128 := by
      intro x
      rw [BitVec.toNat_and, show (0x7F#8 : BitVec 8).toNat = 127 by decide,
          Nat.and_two_pow_sub_one_eq_mod x.toNat 7]
      omega
    have h7F : (0x7F7F7F7F#32 : BitVec 32) =
        (0x7F#8).setWidth 32 ||| ((0x7F#8).setWidth 32 <<< 8) ||| ((0x7F#8).setWidth 32 <<< 16) ||| ((0x7F#8).setWidth 32 <<< 24) := by decide
    have h80 : (0x80808080#32 : BitVec 32) =
        (0x80#8).setWidth 32 ||| ((0x80#8).setWidth 32 <<< 8) ||| ((0x80#8).setWidth 32 <<< 16) ||| ((0x80#8).setWidth 32 <<< 24) := by decide
    unfold swarSub4Signed8
    rw [h7F, h80, hOrPack, hAndPack, hNotPack, hXorPack, hAndPack,
        hNoBorrowSub _ _ _ _ _ _ _ _ (hOrGe128 x0) (hOrGe128 x1) (hOrGe128 x2) (hOrGe128 x3)
          (hAndLt128 y0) (hAndLt128 y1) (hAndLt128 y2) (hAndLt128 y3),
        hXorPack, swar_sub_byte_exact x0 y0, swar_sub_byte_exact x1 y1,
        swar_sub_byte_exact x2 y2, swar_sub_byte_exact x3 y3]
  unfold pack4Signed8
  rw [hByteWise, ← ofInt_sub_bv8, ← ofInt_sub_bv8, ← ofInt_sub_bv8, ← ofInt_sub_bv8]

/-! ## Theorem 5: `11`-Bit Zero-LUT `Band-2` Bijection (`delta ∈ 7..13` + `ctz` `14..20`) -/

def decodeBand2Val11 (sgn : Bool) (subOctaveDelta m7 : Nat) : Int :=
  let mag : Nat := if subOctaveDelta < 7 then (128 + m7) * 2 ^ (6 - subOctaveDelta) else m7
  if sgn then -(mag : Int) else (mag : Int)

def encodeBand2Val11 (sgn : Bool) (rel_delta m7 : Nat) : Bool × Nat × Nat :=
  if rel_delta < 7 then (sgn, rel_delta, m7)
  else (sgn, 7, (128 + m7) / 2 ^ (rel_delta - 6))

theorem band2_11bit_zero_lut_bijection_and_2x7oct_exact :
    (∀ (sgn : Bool) (rel_delta m7 : Nat),
      IsValidSevenOctCtz rel_delta m7 →
      let (rs, rsd, rm) := encodeBand2Val11 sgn rel_delta m7
      rsd ≤ 7 ∧ rm < 128 ∧ (rsd = 7 → 1 ≤ rm) ∧
      decodeBand2Val11 rs rsd rm = bf16SevenOctCtzInt sgn rel_delta m7) ∧
    (∀ (sgn : Bool) (subOctaveDelta m7 : Nat),
      subOctaveDelta ≤ 7 → m7 < 128 → (subOctaveDelta = 7 → 1 ≤ m7) →
      let z := decodeBand2Val11 sgn subOctaveDelta m7
      z ≠ 0 ∧ -16320 ≤ z ∧ z ≤ 16320 ∧
      InSint8 (subtractiveRadix128High z) ∧ InSint8 (subtractiveRadix128Low z) ∧ InSint8 (subtractiveRadix128High z - subtractiveRadix128Low z) ∧
      (let (ds, dd, dm) := decodeSevenOctCtzBf16 z
       encodeBand2Val11 ds dd dm = (sgn, subOctaveDelta, m7))) := by
  refine ⟨?_, ?_⟩
  · intro sgn rel_delta m7 hV
    unfold encodeBand2Val11 decodeBand2Val11 bf16SevenOctCtzInt
    rcases hV with ⟨hm7, hDel, hDiv⟩
    by_cases h7 : rel_delta < 7
    · simp only [h7, ↓reduceIte, show rel_delta ≤ 6 by omega]
      exact ⟨by omega, hm7, fun h => by omega, trivial⟩
    · simp only [h7, ↓reduceIte, show ¬(rel_delta ≤ 6) by omega, show ¬(7 < 7) by omega]
      have hc := bf16SevenOctCtz_core_props rel_delta m7 ⟨hm7, hDel, hDiv⟩
      have hMagGe1 : 1 ≤ (128 + m7) / 2 ^ (rel_delta - 6) := by
        simpa [show ¬(rel_delta ≤ 6) by omega] using hc.1
      have hPowGe2 : 2 ≤ 2 ^ (rel_delta - 6) :=
        Nat.le_trans (by decide : 2 ≤ 2 ^ 1) (Nat.pow_le_pow_right (by decide) (by omega : 1 ≤ rel_delta - 6))
      have hLt128 : (128 + m7) / 2 ^ (rel_delta - 6) < 128 :=
        Nat.div_lt_of_lt_mul (by have : 2 * 128 ≤ 2 ^ (rel_delta - 6) * 128 := Nat.mul_le_mul_right 128 hPowGe2; omega)
      exact ⟨Nat.le_refl 7, hLt128, fun _ => hMagGe1, trivial⟩
  · intro sgn subOctaveDelta m7 hsd hm7 hnz
    by_cases h7 : subOctaveDelta < 7
    · have hV : IsValidSevenOctCtz subOctaveDelta m7 := ⟨hm7, by omega, fun h => by omega⟩
      have hEq : decodeBand2Val11 sgn subOctaveDelta m7 = bf16SevenOctCtzInt sgn subOctaveDelta m7 := by
        unfold decodeBand2Val11 bf16SevenOctCtzInt
        simp [h7, show subOctaveDelta ≤ 6 by omega]
      rw [hEq]
      have hb := seven_octave_plus_ctz_bf16_bijection_exact.1 sgn subOctaveDelta m7 hV
      refine ⟨hb.1, hb.2.1, hb.2.2.1, hb.2.2.2.1, hb.2.2.2.2.1, hb.2.2.2.2.2.1, ?_⟩
      rw [hb.2.2.2.2.2.2]
      unfold encodeBand2Val11; simp [h7]
    · have hsd7 : subOctaveDelta = 7 := by omega
      subst hsd7
      have hm1 : 1 ≤ m7 := hnz rfl
      have hCore : ∀ (m : Nat), 1 ≤ m → m < 128 →
          msb14 m ≤ 6 ∧
          (128 + (m * 2 ^ (7 - msb14 m) - 128)) / 2 ^ (13 - msb14 m - 6) = m := by
        intro m hm1' hm2'
        have hPowBnd : ∃ k : Nat, k ≤ 6 ∧ 2 ^ k ≤ m ∧ m < 2 ^ (k + 1) := by
          by_cases h6 : 64 ≤ m
          · exact ⟨6, by omega, by omega, by omega⟩
          · by_cases h5 : 32 ≤ m
            · exact ⟨5, by omega, by omega, by omega⟩
            · by_cases h4 : 16 ≤ m
              · exact ⟨4, by omega, by omega, by omega⟩
              · by_cases h3 : 8 ≤ m
                · exact ⟨3, by omega, by omega, by omega⟩
                · by_cases h2 : 4 ≤ m
                  · exact ⟨2, by omega, by omega, by omega⟩
                  · by_cases h1 : 2 ≤ m
                    · exact ⟨1, by omega, by omega, by omega⟩
                    · exact ⟨0, by omega, by omega, by omega⟩
        rcases hPowBnd with ⟨k, hk, hLo, hHi⟩
        have hMsb : msb14 m = k := msb14_eq_of_bounds m k (by omega) hLo hHi
        rw [hMsb]
        refine ⟨hk, ?_⟩
        have hGe128 : 128 ≤ m * 2 ^ (7 - k) := by
          have hSplit : 128 = 2 ^ k * 2 ^ (7 - k) := by
            rw [← Nat.pow_add, show k + (7 - k) = 7 by omega]
          rw [hSplit]; exact Nat.mul_le_mul_right _ hLo
        rw [show 128 + (m * 2 ^ (7 - k) - 128) = m * 2 ^ (7 - k) by omega,
            show 13 - k - 6 = 7 - k by omega,
            Nat.mul_div_cancel _ (Nat.pow_pos (by decide : 0 < 2))]
      have hc := hCore m7 hm1 hm7
      have hzDef : decodeBand2Val11 sgn 7 m7 = if sgn then -(m7 : Int) else (m7 : Int) := by
        unfold decodeBand2Val11; simp
      have hzBounds : decodeBand2Val11 sgn 7 m7 ≠ 0 ∧ -16320 ≤ decodeBand2Val11 sgn 7 m7 ∧ decodeBand2Val11 sgn 7 m7 ≤ 16320 := by
        rw [hzDef]; cases sgn <;> simp <;> omega
      have hs8 := same_sign_subtractive_radix128_sharp_sint8_iff.2.1 (decodeBand2Val11 sgn 7 m7)
        (by omega) (by omega)
      refine ⟨hzBounds.1, hzBounds.2.1, hzBounds.2.2, hs8.1, hs8.2.1, hs8.2.2, ?_⟩
      rw [hzDef]
      unfold decodeSevenOctCtzBf16 encodeBand2Val11
      cases sgn
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have hNeg : decide ((m7 : Int) < 0) = false := by simp [decide_eq_false_iff_not]
        have hAbs : ((m7 : Int)).natAbs = m7 := Int.natAbs_natCast m7
        rw [hNeg, hAbs]
        simp only [show ¬(7 ≤ msb14 m7) by omega, ↓reduceIte, show ¬(13 - msb14 m7 < 7) by omega]
        exact congrArg (fun x => (false, 7, x)) hc.2
      · simp only [↓reduceIte]
        have hNeg : decide (-(m7 : Int) < 0) = true := by simp; omega
        have hAbs : (-(m7 : Int)).natAbs = m7 := by rw [Int.natAbs_neg]; exact Int.natAbs_natCast m7
        rw [hNeg, hAbs]
        simp only [show ¬(7 ≤ msb14 m7) by omega, ↓reduceIte, show ¬(13 - msb14 m7 < 7) by omega]
        exact congrArg (fun x => (true, 7, x)) hc.2

/-! ## Theorem 6: `Signed-Rounded-512` Signed `effective_quotient` Bit-Plane Gating & Free `rounded_quotient != 0 -> b0 = 0` Tightening -/

def signedRoundedQuotient512 (z : Int) : Int := (z + 256) / 512
def signedRemainder9Bit (z : Int) : Int := z - 512 * signedRoundedQuotient512 z

def signedEffectiveQuotient (z : Int) : Int :=
  let q5 := signedRoundedQuotient512 z
  let remNeg : Int := if signedRemainder9Bit z < 0 then 1 else 0
  let towardZero : Int :=
    if (decide (0 < q5) != decide (remNeg = 0)) then 1 else 0
  2 * (q5.natAbs : Int) - towardZero

private theorem sevenOctCtz_pow_div_of_mag (sgn : Bool) (delta m7 s : Nat)
    (hV : IsValidSevenOctCtz delta m7) (hs1 : 1 ≤ s) (hs5 : s ≤ 5)
    (hGe : 2 ^ (7 + s) ≤ (bf16SevenOctCtzInt sgn delta m7).natAbs) :
    ((2 ^ s : Nat) : Int) ∣ bf16SevenOctCtzInt sgn delta m7 := by
  have hzAbs : (bf16SevenOctCtzInt sgn delta m7).natAbs =
      if delta ≤ 6 then (128 + m7) * 2 ^ (6 - delta) else (128 + m7) / 2 ^ (delta - 6) := by
    unfold bf16SevenOctCtzInt; cases sgn <;> simp [Int.natAbs_neg]
  have hm7 := hV.1
  have hDelLe : delta ≤ 6 - s := by
    by_cases hd6 : delta ≤ 6
    · rw [hzAbs, ite_eq_left hd6] at hGe
      have hLt : (128 + m7) * 2 ^ (6 - delta) < 2 ^ (8 + (6 - delta)) := by
        calc (128 + m7) * 2 ^ (6 - delta) < 2 ^ 8 * 2 ^ (6 - delta) :=
              Nat.mul_lt_mul_of_pos_right (by omega) (Nat.pow_pos (by decide : 0 < 2))
          _ = 2 ^ (8 + (6 - delta)) := (Nat.pow_add 2 8 (6 - delta)).symm
      have hPowLt : 2 ^ (7 + s) < 2 ^ (8 + (6 - delta)) := Nat.lt_of_le_of_lt hGe hLt
      have hExpLt : 7 + s < 8 + (6 - delta) := by
        exact Nat.lt_of_not_le fun hNot => by
          have hP := Nat.pow_le_pow_right (by decide : 0 < 2) hNot
          omega
      omega
    · rw [hzAbs, ite_eq_right hd6] at hGe
      have hPowGe2 : 2 ≤ 2 ^ (delta - 6) :=
        Nat.le_trans (by decide : 2 ≤ 2 ^ 1) (Nat.pow_le_pow_right (by decide) (by omega))
      have hLt128 : (128 + m7) / 2 ^ (delta - 6) < 128 :=
        Nat.div_lt_of_lt_mul (by have : 2 * 128 ≤ 2 ^ (delta - 6) * 128 := Nat.mul_le_mul_right 128 hPowGe2; omega)
      have hGe256 : 256 ≤ 2 ^ (7 + s) :=
        Nat.le_trans (by decide : 256 ≤ 2 ^ 8) (Nat.pow_le_pow_right (by decide) (by omega))
      omega
  have hd6 : delta ≤ 6 := by omega
  have hZMag : (bf16SevenOctCtzInt sgn delta m7).natAbs = (128 + m7) * 2 ^ (6 - delta) := by
    rw [hzAbs, ite_eq_left hd6]
  have hDivBig : ((2 ^ (6 - delta) : Nat) : Int) ∣ bf16SevenOctCtzInt sgn delta m7 := by
    rcases Int.natAbs_eq (bf16SevenOctCtzInt sgn delta m7) with hP | hN
    · rw [hP, hZMag, Int.natCast_mul]
      exact ⟨((128 + m7 : Nat) : Int), by rw [Int.mul_comm]⟩
    · rw [hN, hZMag, Int.natCast_mul]
      exact ⟨-((128 + m7 : Nat) : Int), by rw [Int.mul_neg, Int.mul_comm]⟩
  have hStep : ((2 ^ s : Nat) : Int) ∣ ((2 ^ (6 - delta) : Nat) : Int) := by
    have hSplit : 6 - delta = s + (6 - delta - s) := by omega
    rw [hSplit, Nat.pow_add, Int.natCast_mul]
    exact ⟨((2 ^ (6 - delta - s) : Nat) : Int), rfl⟩
  exact Int.dvd_trans hStep hDivBig

theorem signed_rounded_effective_quotient_and_bit0_tightening_exact :
    (∀ z : Int,
      512 * signedRoundedQuotient512 z + signedRemainder9Bit z = z ∧
      -256 ≤ signedRemainder9Bit z ∧ signedRemainder9Bit z ≤ 255) ∧
    (∀ (sgn : Bool) (delta m7 : Nat),
      IsValidSevenOctCtz delta m7 →
      -32 ≤ signedRoundedQuotient512 (bf16SevenOctCtzInt sgn delta m7) ∧
      signedRoundedQuotient512 (bf16SevenOctCtzInt sgn delta m7) ≤ 32 ∧
      (16 ≤ signedEffectiveQuotient (bf16SevenOctCtzInt sgn delta m7) → signedRemainder9Bit (bf16SevenOctCtzInt sgn delta m7) % 32 = 0) ∧
      (8 ≤ signedEffectiveQuotient (bf16SevenOctCtzInt sgn delta m7) → signedRemainder9Bit (bf16SevenOctCtzInt sgn delta m7) % 16 = 0) ∧
      (4 ≤ signedEffectiveQuotient (bf16SevenOctCtzInt sgn delta m7) → signedRemainder9Bit (bf16SevenOctCtzInt sgn delta m7) % 8 = 0) ∧
      (2 ≤ signedEffectiveQuotient (bf16SevenOctCtzInt sgn delta m7) → signedRemainder9Bit (bf16SevenOctCtzInt sgn delta m7) % 4 = 0) ∧
      (signedRoundedQuotient512 (bf16SevenOctCtzInt sgn delta m7) ≠ 0 → signedRemainder9Bit (bf16SevenOctCtzInt sgn delta m7) % 2 = 0)) ∧
    (signedRoundedQuotient512 1 = 0 ∧ signedRemainder9Bit 1 = 1 ∧ signedEffectiveQuotient 1 = -1) := by
  have hBase : ∀ z : Int,
      512 * signedRoundedQuotient512 z + signedRemainder9Bit z = z ∧
      -256 ≤ signedRemainder9Bit z ∧ signedRemainder9Bit z ≤ 255 := by
    intro z
    unfold signedRemainder9Bit signedRoundedQuotient512
    have hdm := Int.ediv_mul_add_emod (z + 256) 512
    have hm1 := Int.emod_nonneg (z + 256) (by decide : (512 : Int) ≠ 0)
    have hm2 := Int.emod_lt_of_pos (z + 256) (by decide : (0 : Int) < 512)
    omega
  refine ⟨hBase, ?_, by decide⟩
  intro sgn delta m7 hV
  have hMod : ∀ (k : Nat), ((2 ^ k : Nat) : Int) ∣ (512 : Int) → ∀ z : Int,
      ((2 ^ k : Nat) : Int) ∣ z → signedRemainder9Bit z % ((2 ^ k : Nat) : Int) = 0 := by
    intro k hk z hz
    have hb := (hBase z).1
    rcases hk with ⟨c1, hc1⟩
    rcases hz with ⟨c2, hc2⟩
    have hr : signedRemainder9Bit z = ((2 ^ k : Nat) : Int) * (c2 - c1 * signedRoundedQuotient512 z) := by
      rw [Int.mul_sub, ← hc2, ← Int.mul_assoc ((2 ^ k : Nat) : Int) c1, ← hc1]
      omega
    rw [hr, Int.mul_emod_right]
  have hMag := bf16SevenOctCtz_core_props delta m7 hV
  have hzAbs : (bf16SevenOctCtzInt sgn delta m7).natAbs ≤ 16320 := by
    unfold bf16SevenOctCtzInt; cases sgn <;> simp [Int.natAbs_neg] <;> exact hMag.2.1
  have hb := hBase (bf16SevenOctCtzInt sgn delta m7)
  have hQ5B : -32 ≤ signedRoundedQuotient512 (bf16SevenOctCtzInt sgn delta m7) ∧
      signedRoundedQuotient512 (bf16SevenOctCtzInt sgn delta m7) ≤ 32 := by omega
  have hEffLb : ∀ z : Int,
      (16 ≤ signedEffectiveQuotient z → 4096 ≤ z.natAbs) ∧
      (8 ≤ signedEffectiveQuotient z → 2048 ≤ z.natAbs) ∧
      (4 ≤ signedEffectiveQuotient z → 1024 ≤ z.natAbs) ∧
      (2 ≤ signedEffectiveQuotient z → 512 ≤ z.natAbs) ∧
      (signedRoundedQuotient512 z ≠ 0 → 256 ≤ z.natAbs) := by
    intro z
    have hbz := hBase z
    unfold signedEffectiveQuotient
    have hEqZ := hbz.1; have hRL := hbz.2.1; have hRH := hbz.2.2
    by_cases hqp : 0 < signedRoundedQuotient512 z <;> by_cases hrn : signedRemainder9Bit z < 0 <;>
      simp [hqp, hrn] <;> omega
  have hE := hEffLb (bf16SevenOctCtzInt sgn delta m7)
  refine ⟨hQ5B.1, hQ5B.2, ?_, ?_, ?_, ?_, ?_⟩
  · intro h; exact hMod 5 (by decide) _ (sevenOctCtz_pow_div_of_mag sgn delta m7 5 hV (by omega) (by omega) (hE.1 h))
  · intro h; exact hMod 4 (by decide) _ (sevenOctCtz_pow_div_of_mag sgn delta m7 4 hV (by omega) (by omega) (hE.2.1 h))
  · intro h; exact hMod 3 (by decide) _ (sevenOctCtz_pow_div_of_mag sgn delta m7 3 hV (by omega) (by omega) (hE.2.2.1 h))
  · intro h; exact hMod 2 (by decide) _ (sevenOctCtz_pow_div_of_mag sgn delta m7 2 hV (by omega) (by omega) (hE.2.2.2.1 h))
  · intro h; exact hMod 1 (by decide) _ (sevenOctCtz_pow_div_of_mag sgn delta m7 1 hV (by omega) (by omega) (hE.2.2.2.2 h))

/-! ## Theorem 9: Sign-Magnitude `SubtractiveSevenOctave` Non-Negative `effective_quotient` (`0` Unsigned Underflow!) -/

def signMagRoundedQuotient512 (mag : Nat) : Nat := (mag + 256) / 512
def signMagRemainder9Bit (mag : Nat) : Int := (mag : Int) - 512 * (signMagRoundedQuotient512 mag : Int)

def signMagEffectiveQuotient (mag : Nat) : Nat :=
  let qr := signMagRoundedQuotient512 mag
  let remNeg : Nat := if signMagRemainder9Bit mag < 0 then 1 else 0
  2 * qr - remNeg

theorem subtractive_seven_octave_sign_mag_nonneg_effective_quotient_exact :
    (∀ mag : Nat,
      512 * (signMagRoundedQuotient512 mag : Int) + signMagRemainder9Bit mag = (mag : Int) ∧
      -256 ≤ signMagRemainder9Bit mag ∧ signMagRemainder9Bit mag ≤ 255 ∧
      (signMagRemainder9Bit mag < 0 → 1 ≤ signMagRoundedQuotient512 mag) ∧
      (signMagEffectiveQuotient mag = 0 ↔ signMagRoundedQuotient512 mag = 0)) ∧
    (∀ (sgn : Bool) (delta m7 : Nat),
      IsValidSevenOctCtz delta m7 →
      let mag := (bf16SevenOctCtzInt sgn delta m7).natAbs
      let qr := signMagRoundedQuotient512 mag
      let r9 := signMagRemainder9Bit mag
      let eq := signMagEffectiveQuotient mag
      qr ≤ 32 ∧
      (16 ≤ eq → r9 % 32 = 0) ∧
      (8 ≤ eq → r9 % 16 = 0) ∧
      (4 ≤ eq → r9 % 8 = 0) ∧
      (2 ≤ eq → r9 % 4 = 0) ∧
      (1 ≤ eq → r9 % 2 = 0)) := by
  have hBase : ∀ mag : Nat,
      512 * (signMagRoundedQuotient512 mag : Int) + signMagRemainder9Bit mag = (mag : Int) ∧
      -256 ≤ signMagRemainder9Bit mag ∧ signMagRemainder9Bit mag ≤ 255 ∧
      (signMagRemainder9Bit mag < 0 → 1 ≤ signMagRoundedQuotient512 mag) ∧
      (signMagEffectiveQuotient mag = 0 ↔ signMagRoundedQuotient512 mag = 0) := by
    intro mag
    unfold signMagEffectiveQuotient signMagRemainder9Bit signMagRoundedQuotient512
    have hdm := Nat.div_add_mod (mag + 256) 512
    have hm := Nat.mod_lt (mag + 256) (by decide : 0 < 512)
    refine ⟨by omega, by omega, by omega, by omega, ?_⟩
    by_cases hlt : (mag : Int) - 512 * (((mag + 256) / 512 : Nat) : Int) < 0
    · dsimp only []; rw [ite_eq_left hlt]; constructor <;> intro h <;> omega
    · dsimp only []; rw [ite_eq_right hlt]; constructor <;> intro h <;> omega
  refine ⟨hBase, ?_⟩
  intro sgn delta m7 hV
  dsimp only []
  have hMagP := bf16SevenOctCtz_core_props delta m7 hV
  have hMagLe : (bf16SevenOctCtzInt sgn delta m7).natAbs ≤ 16320 := by
    unfold bf16SevenOctCtzInt; cases sgn <;> simp [Int.natAbs_neg] <;> exact hMagP.2.1
  have hQrLe : signMagRoundedQuotient512 (bf16SevenOctCtzInt sgn delta m7).natAbs ≤ 32 := by unfold signMagRoundedQuotient512; omega
  have hEffLb : ∀ mag : Nat,
      (16 ≤ signMagEffectiveQuotient mag → 4096 ≤ mag) ∧
      (8 ≤ signMagEffectiveQuotient mag → 2048 ≤ mag) ∧
      (4 ≤ signMagEffectiveQuotient mag → 1024 ≤ mag) ∧
      (2 ≤ signMagEffectiveQuotient mag → 512 ≤ mag) ∧
      (1 ≤ signMagEffectiveQuotient mag → 256 ≤ mag) := by
    intro mag
    have hb := hBase mag
    unfold signMagEffectiveQuotient
    dsimp only []
    have h1 := hb.1; have h2 := hb.2.1; have h3 := hb.2.2.1
    split <;> omega
  have hDivRem : ∀ (s : Nat), 1 ≤ s → s ≤ 5 → 2 ^ (7 + s) ≤ (bf16SevenOctCtzInt sgn delta m7).natAbs →
      signMagRemainder9Bit (bf16SevenOctCtzInt sgn delta m7).natAbs % ((2 ^ s : Nat) : Int) = 0 := by
    intro s hs1 hs5 hGe
    have hDz : ((2 ^ s : Nat) : Int) ∣ bf16SevenOctCtzInt sgn delta m7 :=
      sevenOctCtz_pow_div_of_mag sgn delta m7 s hV hs1 hs5 hGe
    have hDmag : ((2 ^ s : Nat) : Int) ∣ ((bf16SevenOctCtzInt sgn delta m7).natAbs : Int) := by
      rcases Int.natAbs_eq (bf16SevenOctCtzInt sgn delta m7) with hP | hN
      · rwa [← hP]
      · rcases hDz with ⟨c, hc⟩
        exact ⟨-c, by rw [Int.mul_neg, ← hc]; omega⟩
    have hD512 : ((2 ^ s : Nat) : Int) ∣ (512 : Int) := by
      have hSplit : 9 = s + (9 - s) := by omega
      have hP : (512 : Nat) = 2 ^ s * 2 ^ (9 - s) := by
        rw [← Nat.pow_add, ← hSplit]
      exact ⟨((2 ^ (9 - s) : Nat) : Int), by rw [← Int.natCast_mul, ← hP]; rfl⟩
    rcases hDmag with ⟨cm, hcm⟩
    rcases hD512 with ⟨c5, hc5⟩
    have hr : signMagRemainder9Bit (bf16SevenOctCtzInt sgn delta m7).natAbs =
        ((2 ^ s : Nat) : Int) * (cm - c5 * (signMagRoundedQuotient512 (bf16SevenOctCtzInt sgn delta m7).natAbs : Int)) := by
      rw [Int.mul_sub, ← hcm, ← Int.mul_assoc ((2 ^ s : Nat) : Int) c5, ← hc5]
      unfold signMagRemainder9Bit; omega
    rw [hr, Int.mul_emod_right]
  have hE := hEffLb (bf16SevenOctCtzInt sgn delta m7).natAbs
  refine ⟨hQrLe,
    fun h => hDivRem 5 (by omega) (by omega) (hE.1 h),
    fun h => hDivRem 4 (by omega) (by omega) (hE.2.1 h),
    fun h => hDivRem 3 (by omega) (by omega) (hE.2.2.1 h),
    fun h => hDivRem 2 (by omega) (by omega) (hE.2.2.2.1 h),
    fun h => hDivRem 1 (by omega) (by omega) (hE.2.2.2.2 h)⟩

/-! ## Theorem 10: Universal Finite `BF16` (Normals + ALL `254` Subnormals + `±0.0`) Multi-Band `3`-Pass Exactness -/

def bf16FiniteUnit140 (sgn : Bool) (e m7 : Nat) : Int :=
  let mag : Nat :=
    if e = 0 then m7 * 128
    else (128 + m7) * 2 ^ (e + 6)
  if sgn then -(mag : Int) else (mag : Int)

def bf16ToVirtualNormal (e m7 : Nat) : Int × Nat :=
  if e = 0 then
    let k := msb14 m7
    ((k : Int) - 6, m7 * 2 ^ (7 - k) - 128)
  else
    ((e : Int), m7)

def virtualNormalToBf16 (e' : Int) (m7' : Nat) : Nat × Nat :=
  if 1 ≤ e' then
    (e'.toNat, m7')
  else
    (0, (128 + m7') / 2 ^ (7 - (e' + 6).toNat))

def Shifted39BandAndModalBand0Contract : Prop :=
  (∀ (sgn : Bool) (e m7 : Nat) (colShift primaryAnchor : Int),
    e ≤ 254 → m7 < 128 → (e ≠ 0 ∨ m7 ≠ 0) → -2 ≤ colShift → colShift ≤ 8 →
    (bf16ToVirtualNormal e m7).1 - colShift ≤ primaryAnchor → primaryAnchor ≤ 254 →
    let expDiff := (primaryAnchor - ((bf16ToVirtualNormal e m7).1 - colShift)).toNat
    let bandIdx := expDiff / 7; let subOctaveDelta := expDiff % 7
    let z := bf16SevenOctCtzInt sgn subOctaveDelta (bf16ToVirtualNormal e m7).2
    expDiff ≤ 268 ∧ 268 < 39 * 7 ∧ bandIdx ≤ 38 ∧ subOctaveDelta ≤ 6 ∧
    (7 ≤ expDiff → 1 ≤ bandIdx ∧ bandIdx ≤ 38) ∧
    InSint8 (subtractiveRadix128High z) ∧ InSint8 (subtractiveRadix128Low z) ∧
    InSint8 (subtractiveRadix128High z - subtractiveRadix128Low z) ∧
    decodeSevenOctCtzBf16 z = (sgn, subOctaveDelta, (bf16ToVirtualNormal e m7).2) ∧
    virtualNormalToBf16 ((primaryAnchor - ((7 * bandIdx + subOctaveDelta : Nat) : Int)) + colShift)
      (bf16ToVirtualNormal e m7).2 = (e, m7)) ∧
  (∀ delta : Nat, 1 ≤ delta → delta ≤ 268 →
    1 ≤ 1 + (delta - 1) / 7 ∧ 1 + (delta - 1) / 7 ≤ 39 ∧ (delta ≤ 266 → 1 + (delta - 1) / 7 ≤ 38) ∧
    (delta - 1) % 7 ≤ 6 ∧ 1 + 7 * ((delta - 1) / 7) + (delta - 1) % 7 = delta) ∧
  (∀ (sgn : Bool) (e m7 maxExp : Nat) (colShift primaryAnchor : Int),
    e ≤ 254 → m7 < 128 → (e ≠ 0 ∨ m7 ≠ 0) → maxExp ≤ 254 → -2 ≤ colShift → colShift ≤ 8 →
    primaryAnchor < (bf16ToVirtualNormal e m7).1 - colShift →
    (bf16ToVirtualNormal e m7).1 - colShift ≤ (maxExp : Int) →
    (maxExp : Int) - ((bf16ToVirtualNormal e m7).1 - colShift) ≤ 6 →
    let spikeDelta := ((maxExp : Int) - ((bf16ToVirtualNormal e m7).1 - colShift)).toNat
    let z0 := bf16SevenOctCtzInt sgn spikeDelta (bf16ToVirtualNormal e m7).2
    spikeDelta ≤ 6 ∧ InSint8 (subtractiveRadix128High z0) ∧ InSint8 (subtractiveRadix128Low z0) ∧
    InSint8 (subtractiveRadix128High z0 - subtractiveRadix128Low z0) ∧
    decodeSevenOctCtzBf16 z0 = (sgn, spikeDelta, (bf16ToVirtualNormal e m7).2) ∧
    virtualNormalToBf16 (((maxExp : Int) - 7 * 0 - (spikeDelta : Int)) + colShift)
      (bf16ToVirtualNormal e m7).2 = (e, m7))

theorem universal_finite_bf16_subnormal_multiband_3pass_exact :
    (bf16FiniteUnit140 false 0 0 = 0 ∧ bf16FiniteUnit140 true 0 0 = 0) ∧
    (∀ (sgn : Bool) (e m7 : Nat),
      e ≤ 254 → m7 < 128 → (e ≠ 0 ∨ m7 ≠ 0) →
      -6 ≤ (bf16ToVirtualNormal e m7).1 ∧ (bf16ToVirtualNormal e m7).1 ≤ 254 ∧
      (bf16ToVirtualNormal e m7).2 < 128 ∧
      virtualNormalToBf16 (bf16ToVirtualNormal e m7).1 (bf16ToVirtualNormal e m7).2 = (e, m7) ∧
      bf16FiniteUnit140 sgn e m7 =
        (if sgn then -(((128 + (bf16ToVirtualNormal e m7).2) * 2 ^ (((bf16ToVirtualNormal e m7).1 + 6).toNat) : Nat) : Int)
         else (((128 + (bf16ToVirtualNormal e m7).2) * 2 ^ (((bf16ToVirtualNormal e m7).1 + 6).toNat) : Nat) : Int))) ∧
    (∀ (sgn : Bool) (e m7 : Nat) (anchor : Int),
      e ≤ 254 → m7 < 128 → (e ≠ 0 ∨ m7 ≠ 0) →
      (bf16ToVirtualNormal e m7).1 ≤ anchor → anchor ≤ 254 →
      let diff := (anchor - (bf16ToVirtualNormal e m7).1).toNat
      let bandIdx := diff / 7
      let subOctaveDelta := diff % 7
      let z := bf16SevenOctCtzInt sgn subOctaveDelta (bf16ToVirtualNormal e m7).2
      bandIdx ≤ 37 ∧ subOctaveDelta ≤ 6 ∧
      InSint8 (subtractiveRadix128High z) ∧ InSint8 (subtractiveRadix128Low z) ∧ InSint8 (subtractiveRadix128High z - subtractiveRadix128Low z) ∧
      decodeSevenOctCtzBf16 z = (sgn, subOctaveDelta, (bf16ToVirtualNormal e m7).2) ∧
      virtualNormalToBf16 (anchor - ((7 * bandIdx + subOctaveDelta : Nat) : Int)) (bf16ToVirtualNormal e m7).2 = (e, m7)) ∧
    Shifted39BandAndModalBand0Contract := by
  have hSubCore : ∀ (m : Nat), 1 ≤ m → m < 128 →
      let k := msb14 m
      k ≤ 6 ∧
      128 ≤ m * 2 ^ (7 - k) ∧ m * 2 ^ (7 - k) < 256 ∧
      (128 + (m * 2 ^ (7 - k) - 128)) / 2 ^ (7 - k) = m ∧
      (128 + (m * 2 ^ (7 - k) - 128)) * 2 ^ k = m * 128 := by
    intro m hm1 hm2
    have hPowBnd : ∃ k : Nat, k ≤ 6 ∧ 2 ^ k ≤ m ∧ m < 2 ^ (k + 1) := by
      by_cases h6 : 64 ≤ m
      · exact ⟨6, by omega, by omega, by omega⟩
      · by_cases h5 : 32 ≤ m
        · exact ⟨5, by omega, by omega, by omega⟩
        · by_cases h4 : 16 ≤ m
          · exact ⟨4, by omega, by omega, by omega⟩
          · by_cases h3 : 8 ≤ m
            · exact ⟨3, by omega, by omega, by omega⟩
            · by_cases h2 : 4 ≤ m
              · exact ⟨2, by omega, by omega, by omega⟩
              · by_cases h1 : 2 ≤ m
                · exact ⟨1, by omega, by omega, by omega⟩
                · exact ⟨0, by omega, by omega, by omega⟩
    rcases hPowBnd with ⟨k, hk, hLo, hHi⟩
    have hMsb : msb14 m = k := msb14_eq_of_bounds m k (by omega) hLo hHi
    dsimp only []
    rw [hMsb]
    have hGe128 : 128 ≤ m * 2 ^ (7 - k) := by
      have hSplit : 128 = 2 ^ k * 2 ^ (7 - k) := by
        rw [← Nat.pow_add, show k + (7 - k) = 7 by omega]
      rw [hSplit]; exact Nat.mul_le_mul_right _ hLo
    have hLt256 : m * 2 ^ (7 - k) < 256 := by
      have hSplit : 256 = 2 ^ (k + 1) * 2 ^ (7 - k) := by
        rw [← Nat.pow_add, show (k + 1) + (7 - k) = 8 by omega]
      rw [hSplit]; exact Nat.mul_lt_mul_of_pos_right hHi (Nat.pow_pos (by decide))
    have hCancel : 128 + (m * 2 ^ (7 - k) - 128) = m * 2 ^ (7 - k) := by omega
    refine ⟨hk, hGe128, hLt256, ?_, ?_⟩
    · rw [hCancel, Nat.mul_div_cancel _ (Nat.pow_pos (by decide : 0 < 2))]
    · rw [hCancel, Nat.mul_assoc, ← Nat.pow_add, show (7 - k) + k = 7 by omega]
  have hPart2 : ∀ (sgn : Bool) (e m7 : Nat),
      e ≤ 254 → m7 < 128 → (e ≠ 0 ∨ m7 ≠ 0) →
      -6 ≤ (bf16ToVirtualNormal e m7).1 ∧ (bf16ToVirtualNormal e m7).1 ≤ 254 ∧
      (bf16ToVirtualNormal e m7).2 < 128 ∧
      virtualNormalToBf16 (bf16ToVirtualNormal e m7).1 (bf16ToVirtualNormal e m7).2 = (e, m7) ∧
      bf16FiniteUnit140 sgn e m7 =
        (if sgn then -(((128 + (bf16ToVirtualNormal e m7).2) * 2 ^ (((bf16ToVirtualNormal e m7).1 + 6).toNat) : Nat) : Int)
         else (((128 + (bf16ToVirtualNormal e m7).2) * 2 ^ (((bf16ToVirtualNormal e m7).1 + 6).toNat) : Nat) : Int)) := by
    intro sgn e m7 he hm7 hnz
    unfold bf16ToVirtualNormal virtualNormalToBf16 bf16FiniteUnit140
    by_cases he0 : e = 0
    · subst he0
      have hm1 : 1 ≤ m7 := by omega
      have hc := hSubCore m7 hm1 hm7
      simp only [↓reduceIte]
      have hNot1 : ¬(1 ≤ (msb14 m7 : Int) - 6) := by omega
      have hToNat : ((msb14 m7 : Int) - 6 + 6).toNat = msb14 m7 := by omega
      simp only [hNot1, ↓reduceIte, hToNat]
      refine ⟨by omega, by omega, by omega, congrArg (fun x => (0, x)) hc.2.2.2.1, ?_⟩
      rw [hc.2.2.2.2]
    · simp only [he0, ↓reduceIte]
      have hGe1 : 1 ≤ (e : Int) := by omega
      have hToNatE : (e : Int).toNat = e := Int.toNat_natCast e
      have hToNat6 : ((e : Int) + 6).toNat = e + 6 := by omega
      simp only [hGe1, ↓reduceIte, hToNatE, hToNat6]
      refine ⟨by omega, by omega, hm7, by simp, by cases sgn <;> simp⟩
  refine ⟨⟨by decide, by decide⟩, hPart2, ?_, ?_⟩
  · intro sgn e m7 anchor he hm7 hnz
    have hp := hPart2 sgn e m7 he hm7 hnz
    dsimp only [] at hp ⊢
    intro hLe hAnc
    have hDiffLe : (anchor - (bf16ToVirtualNormal e m7).1).toNat ≤ 260 := by omega
    have hBandLe : (anchor - (bf16ToVirtualNormal e m7).1).toNat / 7 ≤ 37 := by omega
    have hSubLe : (anchor - (bf16ToVirtualNormal e m7).1).toNat % 7 ≤ 6 := by omega
    have hVal : IsValidSevenOctCtz ((anchor - (bf16ToVirtualNormal e m7).1).toNat % 7) (bf16ToVirtualNormal e m7).2 :=
      ⟨hp.2.2.1, by omega, fun h => by omega⟩
    have hBij := seven_octave_plus_ctz_bf16_bijection_exact.1 sgn ((anchor - (bf16ToVirtualNormal e m7).1).toNat % 7)
      (bf16ToVirtualNormal e m7).2 hVal
    have hReconstE : anchor - (((7 * ((anchor - (bf16ToVirtualNormal e m7).1).toNat / 7) +
        (anchor - (bf16ToVirtualNormal e m7).1).toNat % 7 : Nat) : Int)) = (bf16ToVirtualNormal e m7).1 := by
      have hdm := Nat.div_add_mod (anchor - (bf16ToVirtualNormal e m7).1).toNat 7
      omega
    refine ⟨hBandLe, hSubLe, hBij.2.2.2.1, hBij.2.2.2.2.1, hBij.2.2.2.2.2.1, hBij.2.2.2.2.2.2, ?_⟩
    rw [hReconstE]
    exact hp.2.2.2.1
  · refine ⟨?_, fun delta _ _ => by have := Nat.div_add_mod (delta - 1) 7; exact ⟨by omega, by omega, fun _ => by omega, by omega, by omega⟩, ?_⟩
    · intro sgn e m7 colShift primaryAnchor he hm7 hnz _ _ _ _
      have hp := hPart2 sgn e m7 he hm7 hnz; dsimp only [] at hp ⊢
      have hBij := seven_octave_plus_ctz_bf16_bijection_exact.1 sgn
        ((primaryAnchor - ((bf16ToVirtualNormal e m7).1 - colShift)).toNat % 7)
        (bf16ToVirtualNormal e m7).2 ⟨hp.2.2.1, by omega, fun _ => by omega⟩
      have hReconstE : (primaryAnchor - (((7 * ((primaryAnchor - ((bf16ToVirtualNormal e m7).1 - colShift)).toNat / 7) +
          (primaryAnchor - ((bf16ToVirtualNormal e m7).1 - colShift)).toNat % 7 : Nat) : Int))) + colShift =
          (bf16ToVirtualNormal e m7).1 := by
        have := Nat.div_add_mod (primaryAnchor - ((bf16ToVirtualNormal e m7).1 - colShift)).toNat 7; omega
      refine ⟨by omega, by decide, by omega, by omega, fun _ => ⟨by omega, by omega⟩,
              hBij.2.2.2.1, hBij.2.2.2.2.1, hBij.2.2.2.2.2.1, hBij.2.2.2.2.2.2, ?_⟩
      rw [hReconstE]; exact hp.2.2.2.1
    · intro sgn e m7 maxExp colShift primaryAnchor he hm7 hnz _ _ _ _ _ _
      have hp := hPart2 sgn e m7 he hm7 hnz; dsimp only [] at hp ⊢
      have hBij := seven_octave_plus_ctz_bf16_bijection_exact.1 sgn
        (((maxExp : Int) - ((bf16ToVirtualNormal e m7).1 - colShift)).toNat)
        (bf16ToVirtualNormal e m7).2 ⟨hp.2.2.1, by omega, fun _ => by omega⟩
      have hReconstE : ((maxExp : Int) - 7 * 0 - ((((maxExp : Int) - ((bf16ToVirtualNormal e m7).1 - colShift)).toNat : Nat) : Int)) +
          colShift = (bf16ToVirtualNormal e m7).1 := by omega
      refine ⟨by omega, hBij.2.2.2.1, hBij.2.2.2.2.1, hBij.2.2.2.2.2.1, hBij.2.2.2.2.2.2, ?_⟩
      rw [hReconstE]; exact hp.2.2.2.1

/-- **Theorem 10b (`universal_finite_bf16_shifted_39band_and_modal_band0_3pass_exact`):**
    Shifted `col_shift ∈ [-2..+8]` `39`-band (`bandIdx ≤ 38`, `expDiff ≤ 268 < 39 * 7 = 273`) +
    `band_k == 0` explicit modal upper-spike (`maxExp ∈ [0..254]`) `3`-pass exactness contract. -/
theorem universal_finite_bf16_shifted_39band_and_modal_band0_3pass_exact :
    Shifted39BandAndModalBand0Contract :=
  universal_finite_bf16_subnormal_multiband_3pass_exact.2.2.2

/-! ## Part 11: 6-Op Carry-Free `swar_add_s8x4` Exact Bitwise Identity (`Core Rule 13`) -/

/-- Six-operation carry-free 4-byte SWAR addition `((a & 0x7F7F7F7F) + (b & 0x7F7F7F7F)) ^ ((a ^ b) & 0x80808080)`. -/
def swarAdd6OpNat (a b : Nat) : Nat :=
  (((a &&& 0x7F7F7F7F) + (b &&& 0x7F7F7F7F)) % 2 ^ 32) ^^^ ((a ^^^ b) &&& 0x80808080)

/-- Pack 4 unsigned bytes into a 32-bit little-endian natural word. -/
def pack4Bytes (b0 b1 b2 b3 : Nat) : Nat :=
  b0 + b1 * 256 + b2 * 65536 + b3 * 16777216

private theorem byte_add_7f_80_exact (x y : Nat) (hx : x < 256) (hy : y < 256) :
    let lo := (x % 128) + (y % 128)
    let hi := ((x / 128) ^^^ (y / 128)) * 128
    lo < 256 ∧ (lo ^^^ hi) = (x + y) % 256 := by
  have hlo : x % 128 + y % 128 < 256 := by omega
  refine ⟨hlo, ?_⟩
  rcases (show x / 128 = 0 ∨ x / 128 = 1 by omega) with h0 | h1 <;>
  rcases (show y / 128 = 0 ∨ y / 128 = 1 by omega) with k0 | k1
  · rw [h0, k0]; simp only [Nat.xor_self, Nat.zero_mul, Nat.xor_zero]; omega
  · rw [h0, k1]; simp only [Nat.zero_xor, Nat.one_mul, nat_xor_128 _ hlo]; split <;> omega
  · rw [h1, k0]; simp only [Nat.xor_zero, Nat.one_mul, nat_xor_128 _ hlo]; split <;> omega
  · rw [h1, k1]; simp only [Nat.xor_self, Nat.zero_mul, Nat.xor_zero]; omega

private theorem two_dvd_two_pow_swar {n : Nat} (hn : 0 < n) : 2 ∣ 2 ^ n := by
  cases n with
  | zero => omega
  | succ k => exact ⟨2 ^ k, by rw [Nat.pow_succ, Nat.mul_comm]⟩

private theorem testBit_add_mul_two_pow (u v k i : Nat) (hu : u < 2 ^ k) :
    (u + v * 2 ^ k).testBit i = if i < k then u.testBit i else v.testBit (i - k) := by
  rw [Nat.testBit, Nat.testBit, Nat.testBit]
  simp only [Nat.shiftRight_eq_div_pow]
  by_cases hik : i < k
  · simp only [hik, ↓reduceIte]
    have hp : 2 ^ k = 2 ^ i * 2 ^ (k - i) := by rw [← Nat.pow_add]; congr 1; omega
    have hpos : 0 < 2 ^ i := Nat.two_pow_pos i
    have hdiv : (u + v * 2 ^ k) / 2 ^ i = u / 2 ^ i + v * 2 ^ (k - i) := by
      rw [hp, ← Nat.mul_assoc, Nat.mul_comm v (2 ^ i), Nat.mul_assoc]
      exact Nat.add_mul_div_left u (v * 2 ^ (k - i)) hpos
    rw [hdiv]
    rcases two_dvd_two_pow_swar (by omega : 0 < k - i) with ⟨m, hm⟩
    rw [hm, ← Nat.mul_assoc, Nat.mul_comm v 2, Nat.mul_assoc, Nat.and_comm 1, Nat.and_comm 1]
    simp only [Nat.and_one_is_mod]
    have : (u / 2 ^ i + 2 * (v * m)) % 2 = (u / 2 ^ i) % 2 := by omega
    rw [this]
  · simp only [hik, ↓reduceIte]
    have hp : 2 ^ i = 2 ^ k * 2 ^ (i - k) := by rw [← Nat.pow_add]; congr 1; omega
    have hpos : 0 < 2 ^ k := Nat.two_pow_pos k
    rw [hp, ← Nat.div_div_eq_div_mul]
    have hdiv : (u + v * 2 ^ k) / 2 ^ k = v := by
      rw [Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt hu, Nat.zero_add]
    rw [hdiv]

private theorem pack4_testBit (x0 x1 x2 x3 i : Nat)
    (h0 : x0 < 256) (h1 : x1 < 256) (h2 : x2 < 256) (h3 : x3 < 256) :
    (pack4Bytes x0 x1 x2 x3).testBit i =
      if i < 8 then x0.testBit i
      else if i < 16 then x1.testBit (i - 8)
      else if i < 24 then x2.testBit (i - 16)
      else if i < 32 then x3.testBit (i - 24)
      else false := by
  unfold pack4Bytes
  have h01 : x0 + x1 * 256 < 2 ^ 16 := by omega
  have h012 : x0 + x1 * 256 + x2 * 65536 < 2 ^ 24 := by omega
  have step1 := testBit_add_mul_two_pow (x0 + x1 * 256 + x2 * 65536) x3 24 i h012
  rw [show (2 ^ 24 : Nat) = 16777216 by decide] at step1
  rw [step1]
  by_cases h24 : i < 24
  · simp only [h24, ↓reduceIte]
    have step2 := testBit_add_mul_two_pow (x0 + x1 * 256) x2 16 i h01
    rw [show (2 ^ 16 : Nat) = 65536 by decide] at step2
    rw [step2]
    by_cases h16 : i < 16
    · simp only [h16, ↓reduceIte]
      have step3 := testBit_add_mul_two_pow x0 x1 8 i (by omega)
      rw [show (2 ^ 8 : Nat) = 256 by decide] at step3
      exact step3
    · simp only [h16, ↓reduceIte]
      have h8 : ¬(i < 8) := by omega
      simp [h8]
  · simp only [h24, ↓reduceIte]
    have h8 : ¬(i < 8) := by omega
    have h16 : ¬(i < 16) := by omega
    simp only [h8, h16, ↓reduceIte]
    by_cases h32 : i < 32
    · simp [h32]
    · simp only [h32, ↓reduceIte]
      have hle : (2 ^ 8 : Nat) ≤ 2 ^ (i - 24) := Nat.pow_le_pow_right (by decide : 0 < 2) (by omega)
      exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by omega : x3 < 2 ^ 8) hle)

private theorem mask7f_testBit (k : Nat) (hk : k < 32) :
    (0x7F7F7F7F : Nat).testBit k = decide (k % 8 < 7) := by
  have hEq : (0x7F7F7F7F : Nat) = pack4Bytes 127 127 127 127 := by unfold pack4Bytes; omega
  rw [hEq, pack4_testBit 127 127 127 127 k (by omega) (by omega) (by omega) (by omega)]
  have h127 : ∀ j : Fin 8, (127 : Nat).testBit j.val = decide (j.val < 7) := by decide
  by_cases h8 : k < 8
  · simp only [h8, ↓reduceIte, h127 ⟨k, h8⟩, show k % 8 = k by omega]
  · by_cases h16 : k < 16
    · simp only [h8, h16, ↓reduceIte, h127 ⟨k - 8, by omega⟩, show k % 8 = k - 8 by omega]
    · by_cases h24 : k < 24
      · simp only [h8, h16, h24, ↓reduceIte, h127 ⟨k - 16, by omega⟩, show k % 8 = k - 16 by omega]
      · simp only [h8, h16, h24, hk, ↓reduceIte, h127 ⟨k - 24, by omega⟩, show k % 8 = k - 24 by omega]

private theorem mask80_testBit (k : Nat) (hk : k < 32) :
    (0x80808080 : Nat).testBit k = decide (k % 8 = 7) := by
  have hEq : (0x80808080 : Nat) = pack4Bytes 128 128 128 128 := by unfold pack4Bytes; omega
  rw [hEq, pack4_testBit 128 128 128 128 k (by omega) (by omega) (by omega) (by omega)]
  have h128 : ∀ j : Fin 8, (128 : Nat).testBit j.val = decide (j.val = 7) := by decide
  by_cases h8 : k < 8
  · simp only [h8, ↓reduceIte, h128 ⟨k, h8⟩, show k % 8 = k by omega]
  · by_cases h16 : k < 16
    · simp only [h8, h16, ↓reduceIte, h128 ⟨k - 8, by omega⟩, show k % 8 = k - 8 by omega]
    · by_cases h24 : k < 24
      · simp only [h8, h16, h24, ↓reduceIte, h128 ⟨k - 16, by omega⟩, show k % 8 = k - 16 by omega]
      · simp only [h8, h16, h24, hk, ↓reduceIte, h128 ⟨k - 24, by omega⟩, show k % 8 = k - 24 by omega]

private theorem pack4_and_7f (x0 x1 x2 x3 : Nat)
    (hx0 : x0 < 256) (hx1 : x1 < 256) (hx2 : x2 < 256) (hx3 : x3 < 256) :
    pack4Bytes x0 x1 x2 x3 &&& 0x7F7F7F7F =
    pack4Bytes (x0 % 128) (x1 % 128) (x2 % 128) (x3 % 128) := by
  have hMod7 : ∀ (u j : Nat), j < 8 → (u % 128).testBit j = (u.testBit j && decide (j < 7)) := by
    intro u j hj
    rw [show (128 : Nat) = 2 ^ 7 by decide, Nat.testBit_mod_two_pow]
    by_cases h7 : j < 7 <;> simp [h7]
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_and, pack4_testBit x0 x1 x2 x3 i hx0 hx1 hx2 hx3,
      pack4_testBit (x0 % 128) (x1 % 128) (x2 % 128) (x3 % 128) i (by omega) (by omega) (by omega) (by omega)]
  by_cases h8 : i < 8
  · simp only [h8, ↓reduceIte]; rw [mask7f_testBit i (by omega), hMod7 x0 i h8, show i % 8 = i by omega]
  · by_cases h16 : i < 16
    · simp only [h8, h16, ↓reduceIte]; rw [mask7f_testBit i (by omega), hMod7 x1 (i - 8) (by omega), show i % 8 = i - 8 by omega]
    · by_cases h24 : i < 24
      · simp only [h8, h16, h24, ↓reduceIte]; rw [mask7f_testBit i (by omega), hMod7 x2 (i - 16) (by omega), show i % 8 = i - 16 by omega]
      · by_cases h32 : i < 32
        · simp only [h8, h16, h24, h32, ↓reduceIte]; rw [mask7f_testBit i (by omega), hMod7 x3 (i - 24) (by omega), show i % 8 = i - 24 by omega]
        · simp only [h8, h16, h24, h32, ↓reduceIte, Bool.false_and]

private theorem xor_hi_lt_256 (x y : Nat) (hx : x < 256) (hy : y < 256) :
    ((x / 128) ^^^ (y / 128)) * 128 < 256 := by
  rcases (show x / 128 = 0 ∨ x / 128 = 1 by omega) with hx0 | hx1 <;>
  rcases (show y / 128 = 0 ∨ y / 128 = 1 by omega) with hy0 | hy1
  · rw [hx0, hy0]; decide
  · rw [hx0, hy1]; decide
  · rw [hx1, hy0]; decide
  · rw [hx1, hy1]; decide

private theorem xor_hi_testBit (x y j : Nat) (hx : x < 256) (hy : y < 256) (hj : j < 8) :
    ((((x / 128) ^^^ (y / 128)) * 128).testBit j) = (xor (x.testBit j) (y.testBit j) && decide (j = 7)) := by
  by_cases h7 : j = 7
  · subst h7
    simp only [decide_true, Bool.and_true]
    rw [Nat.testBit, Nat.testBit, Nat.testBit]
    simp only [Nat.shiftRight_eq_div_pow, show (2 ^ 7 : Nat) = 128 by decide, Nat.mul_div_cancel _ (by decide : 0 < 128)]
    rcases (show x / 128 = 0 ∨ x / 128 = 1 by omega) with hx0 | hx1 <;>
    rcases (show y / 128 = 0 ∨ y / 128 = 1 by omega) with hy0 | hy1
    · rw [hx0, hy0]; decide
    · rw [hx0, hy1]; decide
    · rw [hx1, hy0]; decide
    · rw [hx1, hy1]; decide
  · simp only [decide_eq_false h7, Bool.and_false]
    rw [Nat.testBit, Nat.shiftRight_eq_div_pow]
    have hp : 128 = 2 ^ j * 2 ^ (7 - j) := by rw [← Nat.pow_add, show j + (7 - j) = 7 by omega]
    rw [hp, ← Nat.mul_assoc, Nat.mul_comm _ (2 ^ j), Nat.mul_assoc, Nat.mul_div_cancel_left _ (Nat.two_pow_pos j)]
    rcases two_dvd_two_pow_swar (by omega : 0 < 7 - j) with ⟨m, hm⟩
    rw [hm, ← Nat.mul_assoc, Nat.mul_comm _ 2, Nat.mul_assoc, Nat.and_comm 1]
    simp only [Nat.and_one_is_mod, Nat.mul_mod_right]; rfl

private theorem pack4_xor_80 (a0 a1 a2 a3 b0 b1 b2 b3 : Nat)
    (ha0 : a0 < 256) (ha1 : a1 < 256) (ha2 : a2 < 256) (ha3 : a3 < 256)
    (hb0 : b0 < 256) (hb1 : b1 < 256) (hb2 : b2 < 256) (hb3 : b3 < 256) :
    ((pack4Bytes a0 a1 a2 a3 ^^^ pack4Bytes b0 b1 b2 b3) &&& 0x80808080) =
    pack4Bytes (((a0 / 128) ^^^ (b0 / 128)) * 128)
               (((a1 / 128) ^^^ (b1 / 128)) * 128)
               (((a2 / 128) ^^^ (b2 / 128)) * 128)
               (((a3 / 128) ^^^ (b3 / 128)) * 128) := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_and, Nat.testBit_xor,
      pack4_testBit a0 a1 a2 a3 i ha0 ha1 ha2 ha3,
      pack4_testBit b0 b1 b2 b3 i hb0 hb1 hb2 hb3,
      pack4_testBit _ _ _ _ i (xor_hi_lt_256 _ _ ha0 hb0) (xor_hi_lt_256 _ _ ha1 hb1)
        (xor_hi_lt_256 _ _ ha2 hb2) (xor_hi_lt_256 _ _ ha3 hb3)]
  by_cases h8 : i < 8
  · simp only [h8, ↓reduceIte]; rw [mask80_testBit i (by omega), xor_hi_testBit a0 b0 i ha0 hb0 h8, show i % 8 = i by omega]
  · by_cases h16 : i < 16
    · simp only [h8, h16, ↓reduceIte]; rw [mask80_testBit i (by omega), xor_hi_testBit a1 b1 (i - 8) ha1 hb1 (by omega), show i % 8 = i - 8 by omega]
    · by_cases h24 : i < 24
      · simp only [h8, h16, h24, ↓reduceIte]; rw [mask80_testBit i (by omega), xor_hi_testBit a2 b2 (i - 16) ha2 hb2 (by omega), show i % 8 = i - 16 by omega]
      · by_cases h32 : i < 32
        · simp only [h8, h16, h24, h32, ↓reduceIte]; rw [mask80_testBit i (by omega), xor_hi_testBit a3 b3 (i - 24) ha3 hb3 (by omega), show i % 8 = i - 24 by omega]
        · simp only [h8, h16, h24, h32, ↓reduceIte, Bool.xor_self, Bool.false_and]

private theorem pack4_add_no_carry (r0 r1 r2 r3 s0 s1 s2 s3 : Nat)
    (hr0 : r0 < 128) (hr1 : r1 < 128) (hr2 : r2 < 128) (hr3 : r3 < 128)
    (hs0 : s0 < 128) (hs1 : s1 < 128) (hs2 : s2 < 128) (hs3 : s3 < 128) :
    (pack4Bytes r0 r1 r2 r3 + pack4Bytes s0 s1 s2 s3) % 2 ^ 32 =
    pack4Bytes (r0 + s0) (r1 + s1) (r2 + s2) (r3 + s3) := by
  unfold pack4Bytes
  have hEq : (r0 + r1 * 256 + r2 * 65536 + r3 * 16777216) +
             (s0 + s1 * 256 + s2 * 65536 + s3 * 16777216) =
             (r0 + s0) + (r1 + s1) * 256 + (r2 + s2) * 65536 + (r3 + s3) * 16777216 := by omega
  rw [hEq]
  exact Nat.mod_eq_of_lt (by omega)

/-- **Theorem 11 (`swar_add_s8x4_6op_exact_bitwise`):**
    Across all 4 byte lanes `a0..a3, b0..b3 < 256`, the 6-op carry-free SWAR addition
    `((a & 0x7F7F7F7F) + (b & 0x7F7F7F7F)) ^ ((a ^ b) & 0x80808080)` equals
    `pack4Bytes ((a0+b0)%256) ((a1+b1)%256) ((a2+b2)%256) ((a3+b3)%256)` identically. -/
theorem swar_add_s8x4_6op_exact_bitwise
    (a0 a1 a2 a3 b0 b1 b2 b3 : Nat)
    (ha0 : a0 < 256) (ha1 : a1 < 256) (ha2 : a2 < 256) (ha3 : a3 < 256)
    (hb0 : b0 < 256) (hb1 : b1 < 256) (hb2 : b2 < 256) (hb3 : b3 < 256) :
    swarAdd6OpNat (pack4Bytes a0 a1 a2 a3) (pack4Bytes b0 b1 b2 b3) =
    pack4Bytes ((a0 + b0) % 256) ((a1 + b1) % 256) ((a2 + b2) % 256) ((a3 + b3) % 256) := by
  have hB0 := byte_add_7f_80_exact a0 b0 ha0 hb0
  have hB1 := byte_add_7f_80_exact a1 b1 ha1 hb1
  have hB2 := byte_add_7f_80_exact a2 b2 ha2 hb2
  have hB3 := byte_add_7f_80_exact a3 b3 ha3 hb3
  unfold swarAdd6OpNat
  rw [pack4_and_7f a0 a1 a2 a3 ha0 ha1 ha2 ha3,
      pack4_and_7f b0 b1 b2 b3 hb0 hb1 hb2 hb3,
      pack4_xor_80 a0 a1 a2 a3 b0 b1 b2 b3 ha0 ha1 ha2 ha3 hb0 hb1 hb2 hb3,
      pack4_add_no_carry (a0 % 128) (a1 % 128) (a2 % 128) (a3 % 128)
        (b0 % 128) (b1 % 128) (b2 % 128) (b3 % 128)
        (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))
        (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))]
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_xor,
      pack4_testBit _ _ _ _ i hB0.1 hB1.1 hB2.1 hB3.1,
      pack4_testBit _ _ _ _ i (xor_hi_lt_256 _ _ ha0 hb0) (xor_hi_lt_256 _ _ ha1 hb1)
        (xor_hi_lt_256 _ _ ha2 hb2) (xor_hi_lt_256 _ _ ha3 hb3),
      pack4_testBit _ _ _ _ i (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))
        (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))]
  by_cases h8 : i < 8
  · simp only [h8, ↓reduceIte, ← Nat.testBit_xor, hB0.2]
  · by_cases h16 : i < 16
    · simp only [h8, h16, ↓reduceIte, ← Nat.testBit_xor, hB1.2]
    · by_cases h24 : i < 24
      · simp only [h8, h16, h24, ↓reduceIte, ← Nat.testBit_xor, hB2.2]
      · by_cases h32 : i < 32
        · simp only [h8, h16, h24, h32, ↓reduceIte, ← Nat.testBit_xor, hB3.2]
        · simp only [h8, h16, h24, h32, ↓reduceIte, Bool.xor_self]

end BitLock.NextGenSubtractiveRadix128

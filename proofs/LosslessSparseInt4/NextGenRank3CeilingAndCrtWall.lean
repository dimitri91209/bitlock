/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
LosslessSparseInt4/NextGenRank3CeilingAndCrtWall.lean

Pure `Init`-only Lean `4.35.0` formalization (`0` `sorry`, `0` `admit`, `0` `native_decide`)
of two exact mathematical impossibility walls proving why `7` full octaves + `2`-adic `ctz`
(Same-Sign Subtractive `R=128` Karatsuba) + arbitrary-depth Multi-Band `3`-Pass `CoopMat`
is sharp:

  7. `rank3_karatsuba_hexagon_pigeonhole_8oct_impossibility`
  7b. `sparse_8oct_2049_bf16_lattice_rank3_impossibility_exact`
  8. `pure_3mod_crt_rns_impossibility_exact`
-/

namespace LosslessSparseInt4.NextGenRank3CeilingAndCrtWall

def sliceCountSub (lo x : Int) : Nat :=
  let yLo : Int := if 0 ≤ x - (lo + 255) then x - (lo + 255) else 0
  let yHi : Int := if x - lo ≤ 255 then x - lo else 255
  if yLo ≤ yHi then (yHi - yLo + 1).toNat else 0

def sliceCountAdd (lo x : Int) : Nat :=
  let yLo : Int := if 0 ≤ lo - x then lo - x else 0
  let yHi : Int := if lo + 255 - x ≤ 255 then lo + 255 - x else 255
  if yLo ≤ yHi then (yHi - yLo + 1).toNat else 0

def sumNat (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => sumNat f n + f n

def hexCountSub (lo : Int) : Nat := sumNat (fun x => sliceCountSub lo (x : Int)) 256
def hexCountAdd (lo : Int) : Nat := sumNat (fun x => sliceCountAdd lo (x : Int)) 256

private theorem sliceCountSub_out (lo : Int) (hOut : lo ≤ -511 ∨ 256 ≤ lo) (j : Nat) (hj : j < 256) :
    sliceCountSub lo (j : Int) = 0 := by
  unfold sliceCountSub
  dsimp only []
  rcases hOut with h | h <;> split <;> split <;> split <;> omega

private theorem sumNat_zero_of_out (lo : Int) (hOut : lo ≤ -511 ∨ 256 ≤ lo) :
    ∀ n : Nat, n ≤ 256 → sumNat (fun x => sliceCountSub lo (x : Int)) n = 0
  | 0, _ => rfl
  | j + 1, hj => by
    unfold sumNat
    rw [sumNat_zero_of_out lo hOut j (by omega), sliceCountSub_out lo hOut j (by omega)]

private theorem sliceCountSub_symm (lo : Int) (j : Nat) (hj : j < 256) :
    sliceCountSub lo (j : Int) = sliceCountSub (-255 - lo) ((255 - j : Nat) : Int) := by
  unfold sliceCountSub
  dsimp only []
  have hCast : ((255 - j : Nat) : Int) = 255 - (j : Int) := Int.ofNat_sub (by omega)
  rw [hCast]
  repeat (first | split | omega)

private theorem hexCountSub_symm (lo : Int) : hexCountSub lo = hexCountSub (-255 - lo) := by
  -- Both sum `sliceCountSub lo 0 + ... + sliceCountSub lo 255` in reverse order!
  have hRev : ∀ (f g : Nat → Nat) (N : Nat),
      (∀ i, i < N → f i = g (N - 1 - i)) → sumNat f N = sumNat g N := by
    intro f g N
    induction N generalizing f g with
    | zero => intro _; rfl
    | succ m ih =>
      intro hFG
      have hTail : ∀ (h : Nat → Nat) (n : Nat), sumNat h (n + 1) = h 0 + sumNat (fun k => h (k + 1)) n := by
        intro h n; induction n with
        | zero => simp [sumNat]
        | succ r ihr => unfold sumNat; rw [ihr, Nat.add_assoc]
      rw [hTail g m]
      conv => lhs; unfold sumNat
      rw [hFG m (Nat.lt_succ_self m), show m + 1 - 1 - m = 0 by omega, Nat.add_comm]
      congr 1
      apply ih f (fun k => g (k + 1))
      intro i hi
      rw [hFG i (Nat.lt_succ_of_lt hi)]
      congr 1; omega
  unfold hexCountSub
  apply hRev
  intro i hi
  exact sliceCountSub_symm lo i hi

private theorem sliceCountSub_nonneg (lo : Int) (h0 : 0 ≤ lo) (h255 : lo ≤ 255) (j : Nat) (hj : j < 256) :
    sliceCountSub lo (j : Int) = if j < lo.toNat then 0 else j - lo.toNat + 1 := by
  unfold sliceCountSub
  dsimp only []
  split <;> split <;> split <;> split <;> omega

private theorem sumNat_pos_closed (lo : Int) (h0 : 0 ≤ lo) (h255 : lo ≤ 255) :
    ∀ n : Nat, n ≤ 256 →
      2 * sumNat (fun x => sliceCountSub lo (x : Int)) n =
        if n ≤ lo.toNat then 0 else (n - lo.toNat) * (n - lo.toNat + 1)
  | 0, _ => by simp [sumNat]
  | j + 1, hj => by
    unfold sumNat
    rw [Nat.mul_add, sumNat_pos_closed lo h0 h255 j (by omega), sliceCountSub_nonneg lo h0 h255 j (by omega)]
    by_cases h1 : j + 1 ≤ lo.toNat
    · have h2 : j ≤ lo.toNat := by omega
      have h3 : j < lo.toNat := by omega
      simp [h1, h2, h3]
    · by_cases h2 : j ≤ lo.toNat
      · have heq : j = lo.toNat := by omega
        have h3 : ¬(j < lo.toNat) := by omega
        simp only [h1, h2, h3, ↓reduceIte]
        rw [heq, Nat.sub_self, Nat.zero_add]
        have hSub : lo.toNat + 1 - lo.toNat = 1 := by omega
        rw [hSub]
      · have h3 : ¬(j < lo.toNat) := by omega
        simp only [h1, h2, h3, ↓reduceIte]
        have hStep : j + 1 - lo.toNat = (j - lo.toNat) + 1 := by omega
        rw [hStep]
        have hAlg : ∀ t : Nat, t * (t + 1) + 2 * (t + 1) = (t + 1) * (t + 1 + 1) := by
          intro t; simp only [Nat.add_mul, Nat.mul_add]; omega
        exact hAlg (j - lo.toNat)

private theorem sliceCountSub_neg (k : Nat) (hk : k ≤ 255) (j : Nat) (hj : j < 256) :
    sliceCountSub (-(k : Int)) (j : Int) = if j ≤ 255 - k then j + k + 1 else 511 - j - k := by
  unfold sliceCountSub
  dsimp only []
  split <;> split <;> split <;> split <;> omega

private theorem sumNat_neg_closed (k : Nat) (hk : k ≤ 255) :
    ∀ n : Nat, n ≤ 256 →
      2 * sumNat (fun x => sliceCountSub (-(k : Int)) (x : Int)) n =
        if n ≤ 256 - k then n * (n + 2 * k + 1)
        else (256 - k) * (257 + k) + (n - (256 - k)) * (1023 - 2 * k - n - (256 - k))
  | 0, _ => by simp [sumNat]
  | j + 1, hj => by
    unfold sumNat
    rw [Nat.mul_add, sumNat_neg_closed k hk j (by omega), sliceCountSub_neg k hk j (by omega)]
    by_cases h1 : j + 1 ≤ 256 - k
    · have hj1 : j ≤ 255 - k := by omega
      have hj2 : j ≤ 256 - k := by omega
      simp only [h1, hj1, hj2, ↓reduceIte]
      have hA : j * (j + 2 * k + 1) + 2 * (j + k + 1) = (j + 1) * (j + 1 + 2 * k + 1) := by
        simp only [Nat.add_mul, Nat.mul_add]; omega
      exact hA
    · have hj1 : ¬(j ≤ 255 - k) := by omega
      simp only [h1, hj1, ↓reduceIte]
      by_cases hj2 : j ≤ 256 - k
      · have hEq : j = 256 - k := by omega
        simp only [hj2, ↓reduceIte]
        rw [hEq]
        have h1' : (256 - k) * (256 - k + 2 * k + 1) = (256 - k) * (257 + k) := by
          congr 1; omega
        have h2' : 256 - k + 1 - (256 - k) = 1 := by omega
        have h3' : 1023 - 2 * k - (256 - k + 1) - (256 - k) = 2 * (511 - (256 - k) - k) := by omega
        rw [h1', h2', h3', Nat.one_mul]
      · simp only [hj2, ↓reduceIte]
        have hd1 : j + 1 - (256 - k) = (j - (256 - k)) + 1 := by omega
        have h511 : 511 - j - k = 255 - (j - (256 - k)) := by omega
        have hC1 : 1023 - 2 * k - j - (256 - k) = 511 - (j - (256 - k)) := by omega
        have hC2 : 1023 - 2 * k - (j + 1) - (256 - k) = 510 - (j - (256 - k)) := by omega
        rw [hd1, h511, hC1, hC2]
        have hStep : ∀ d : Nat, d ≤ 255 → d * (511 - d) + 2 * (255 - d) = (d + 1) * (510 - d) := by
          intro d hd
          have hS1 : d * (511 - d) = d * (510 - d) + d := by
            have : 511 - d = (510 - d) + 1 := by omega
            rw [this, Nat.mul_add, Nat.mul_one]
          rw [hS1, Nat.add_mul, Nat.one_mul]
          omega
        have hD := hStep (j - (256 - k)) (by omega)
        omega

private theorem hexCountSub_neg_exact (k : Nat) (hk : 1 ≤ k) (hk2 : k ≤ 255) :
    2 * hexCountSub (-(k : Int)) = (256 - k) * (257 + k) + k * (511 - k) := by
  unfold hexCountSub
  have hEq := sumNat_neg_closed k hk2 256 (Nat.le_refl 256)
  have hNot : ¬(256 ≤ 256 - k) := by omega
  simp only [hNot, ↓reduceIte] at hEq
  have hSub : 256 - (256 - k) = k := by omega
  have hRem : 1023 - 2 * k - 256 - (256 - k) = 511 - k := by omega
  rw [hSub, hRem] at hEq
  exact hEq

private theorem hexCountSub_quad_le (k : Nat) (hk : k ≤ 255) :
    (256 - k) * (257 + k) + k * (511 - k) ≤ 98304 := by
  -- Prove in `Int` where subtraction never truncates!
  have hInt : (((256 - k) * (257 + k) + k * (511 - k) : Nat) : Int) ≤ (98304 : Int) := by
    have hCast : (((256 - k) * (257 + k) + k * (511 - k) : Nat) : Int) =
        (256 - (k : Int)) * (257 + (k : Int)) + (k : Int) * (511 - (k : Int)) := by
      rw [Int.natCast_add, Int.natCast_mul, Int.natCast_mul,
          Int.ofNat_sub (by omega : k ≤ 256), Int.ofNat_sub (by omega : k ≤ 511), Int.natCast_add]
      rfl
    rw [hCast]
    have hId : (256 - (k : Int)) * (257 + (k : Int)) + (k : Int) * (511 - (k : Int)) +
        2 * (((k : Int) - 127) * ((k : Int) - 128)) = 98304 := by
      simp only [Int.sub_mul, Int.mul_add, Int.mul_sub]
      have hc1 : (k : Int) * 256 = 256 * (k : Int) := Int.mul_comm _ _
      have hc2 : (k : Int) * 257 = 257 * (k : Int) := Int.mul_comm _ _
      have hc3 : (k : Int) * 511 = 511 * (k : Int) := Int.mul_comm _ _
      have hc4 : (k : Int) * 127 = 127 * (k : Int) := Int.mul_comm _ _
      have hc5 : (k : Int) * 128 = 128 * (k : Int) := Int.mul_comm _ _
      have hc6 : 2 * ((k : Int) * 128) = 256 * (k : Int) := by
        rw [Int.mul_comm (k : Int) 128, ← Int.mul_assoc]; rfl
      have hc7 : 2 * (127 * (k : Int)) = 254 * (k : Int) := by
        rw [← Int.mul_assoc]; rfl
      omega
    have hNN : 0 ≤ ((k : Int) - 127) * ((k : Int) - 128) := by
      by_cases h1 : k ≤ 127
      · have a : 0 ≤ 127 - (k : Int) := by omega
        have b : 0 ≤ 128 - (k : Int) := by omega
        have hp := Int.mul_nonneg a b
        have heq : (127 - (k : Int)) * (128 - (k : Int)) = ((k : Int) - 127) * ((k : Int) - 128) := by
          simp only [Int.sub_mul, Int.mul_sub, Int.mul_comm (k : Int)]; omega
        omega
      · exact Int.mul_nonneg (by omega) (by omega)
    omega
  exact Int.ofNat_le.mp hInt

private theorem hexCountSub_le_49152 (lo : Int) : hexCountSub lo ≤ 49152 := by
  have hCore : ∀ lo' : Int, -255 ≤ lo' → hexCountSub lo' ≤ 49152 := by
    intro lo' hLo'
    by_cases hOut : 256 ≤ lo'
    · unfold hexCountSub; rw [sumNat_zero_of_out lo' (Or.inr hOut) 256 (Nat.le_refl 256)]; omega
    · by_cases h0 : 0 ≤ lo'
      · unfold hexCountSub
        have hEq := sumNat_pos_closed lo' h0 (by omega) 256 (Nat.le_refl 256)
        have hSub : 256 - lo'.toNat ≤ 256 := by omega
        have hProd : (256 - lo'.toNat) * (256 - lo'.toNat + 1) ≤ 256 * 257 :=
          Nat.mul_le_mul hSub (by omega)
        split at hEq <;> omega
      · have hk1 : 1 ≤ (-lo').toNat := by omega
        have hk2 : (-lo').toNat ≤ 255 := by omega
        have hLoEq : lo' = -((-lo').toNat : Int) := by omega
        rw [hLoEq]
        have hEq := hexCountSub_neg_exact (-lo').toNat hk1 hk2
        have hQ := hexCountSub_quad_le (-lo').toNat hk2
        omega
  by_cases h1 : -255 ≤ lo
  · exact hCore lo h1
  · rw [hexCountSub_symm lo]
    exact hCore (-255 - lo) (by omega)

private theorem hexCountAdd_eq_hexCountSub (lo : Int) :
    hexCountAdd lo = hexCountSub (lo - 255) := by
  unfold hexCountAdd hexCountSub
  have hEach : ∀ x : Nat, sliceCountAdd lo (x : Int) = sliceCountSub (lo - 255) (x : Int) := by
    intro x
    unfold sliceCountAdd sliceCountSub
    dsimp only []
    repeat (first | split | omega)
  have hSum : ∀ n : Nat, sumNat (fun x => sliceCountAdd lo (x : Int)) n =
      sumNat (fun x => sliceCountSub (lo - 255) (x : Int)) n := by
    intro n; induction n with
    | zero => rfl
    | succ j ih => unfold sumNat; rw [ih, hEach j]
  exact hSum 256

private theorem pigeonhole_no_surj : ∀ (m n : Nat), m < n →
    ∀ (f : Fin m → Fin n), ¬ (∀ y : Fin n, ∃ x : Fin m, f x = y)
  | 0, n, hn, f, hSurj => by
    rcases hSurj ⟨0, hn⟩ with ⟨x, _⟩
    exact Nat.not_lt_zero x.1 x.2
  | m + 1, n, hn, f, hSurj => by
    let lastIdx : Fin (m + 1) := ⟨m, Nat.lt_succ_self m⟩
    let y0 : Fin n := f lastIdx
    have hn1 : m < n - 1 := by omega
    let g : Fin m → Fin (n - 1) := fun x =>
      let y := f ⟨x.1, Nat.lt_succ_of_lt x.2⟩
      if hLt : y.1 < y0.1 then ⟨y.1, by omega⟩
      else if hGt : y0.1 < y.1 then ⟨y.1 - 1, by omega⟩
      else ⟨0, by omega⟩
    apply pigeonhole_no_surj m (n - 1) hn1 g
    intro z
    have hzy : z.1 < n - 1 := z.2
    let y : Fin n := if h : z.1 < y0.1 then ⟨z.1, by omega⟩ else ⟨z.1 + 1, by omega⟩
    have hyVal : y.1 = if z.1 < y0.1 then z.1 else z.1 + 1 := by
      dsimp only [y]; split <;> rfl
    have hyNe : y.1 ≠ y0.1 := by rw [hyVal]; split <;> omega
    rcases hSurj y with ⟨x, hx⟩
    have hxLt : x.1 < m := by
      have hxLe : x.1 ≤ m := Nat.lt_succ_iff.mp x.2
      by_cases hEq : x.1 = m
      · exfalso
        have hxf : x = lastIdx := Fin.ext hEq
        rw [hxf] at hx
        exact hyNe (congrArg Fin.val hx).symm
      · omega
    refine ⟨⟨x.1, hxLt⟩, ?_⟩
    apply Fin.ext
    have hxSame : (⟨x.1, Nat.lt_succ_of_lt hxLt⟩ : Fin (m + 1)) = x := Fin.ext rfl
    have hfx : (f ⟨x.1, Nat.lt_succ_of_lt hxLt⟩).1 = y.1 := by rw [hxSame, hx]
    dsimp only [g]
    by_cases hz : z.1 < y0.1
    · have hyEq : y.1 = z.1 := by rw [hyVal, ite_eq_left hz]
      have hLt : (f ⟨x.1, Nat.lt_succ_of_lt hxLt⟩).1 < y0.1 := by omega
      simp only [hLt, ↓reduceDIte]
      omega
    · have hyEq : y.1 = z.1 + 1 := by rw [hyVal, ite_eq_right hz]
      have hNLt : ¬((f ⟨x.1, Nat.lt_succ_of_lt hxLt⟩).1 < y0.1) := by omega
      have hGt : y0.1 < (f ⟨x.1, Nat.lt_succ_of_lt hxLt⟩).1 := by omega
      simp only [hNLt, hGt, ↓reduceDIte]
      omega

/-- Exact `2,049`-point `8`-octave signed `BF16` integer lattice `S_8` on a shared block scale. -/
def InSparse8OctBf16Lattice (z : Int) : Prop :=
  z = 0 ∨ ∃ (sgn : Bool) (o m : Nat), o < 8 ∧ m < 128 ∧
    z = (if sgn then -(((128 + m) * 2 ^ o : Nat) : Int) else (((128 + m) * 2 ^ o : Nat) : Int))

/-- Bijective enumeration of all `1 + 2 * 8 * 128 = 2,049` distinct integer points of `S_8`. -/
def bf16EightOctavePoint (idx : Fin 2049) : Int :=
  if idx.val = 0 then 0
  else if idx.val ≤ 1024 then
    let k := idx.val - 1; (((128 + k % 128) * 2 ^ (k / 128) : Nat) : Int)
  else
    let k := idx.val - 1025; -(((128 + k % 128) * 2 ^ (k / 128) : Nat) : Int)

/-- Constructive `K = 8` `S_8 × S_8` dot-product witness taking `33,554,432 > 16,515,840` values. -/
def sparse8OctDot8Witness (idx : Fin 33554432) : Int :=
  let c := idx.val % 16; let b0 := (idx.val / 16) % 128
  let b1 := (idx.val / 2048) % 128; let b2 := (idx.val / 262144) % 128
  (((128 + c : Nat) : Int)) * 129 + (-128) * (((129 + c : Nat) : Int)) +
  (((128 + b0 : Nat) : Int)) * 128 + (-128) * 128 +
  (((128 + b1 : Nat) : Int)) * 16384 + (-128) * 16384 +
  ((((128 + b2) * 128 : Nat) : Int)) * 16384 + (-16384) * 16384

private theorem dyadic_mant8_octave_inj (o1 m1 o2 m2 : Nat)
    (hm1 : m1 < 128) (hm2 : m2 < 128) (hEq : (128 + m1) * 2 ^ o1 = (128 + m2) * 2 ^ o2) :
    o1 = o2 ∧ m1 = m2 := by
  have hLtImp : ∀ a ma b mb : Nat, ma < 128 → mb < 128 → a < b → (128 + ma) * 2 ^ a < (128 + mb) * 2 ^ b := by
    intro a ma b mb _ _ hab
    have hSplit : 2 ^ b = 2 ^ (b - a) * 2 ^ a := by rw [← Nat.pow_add, show (b - a) + a = b by omega]
    have hPow2 : 2 ≤ 2 ^ (b - a) := by simpa using Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : 1 ≤ b - a)
    have hLeft : 128 + ma < (128 + mb) * 2 ^ (b - a) := by have := Nat.mul_le_mul_left (128 + mb) hPow2; omega
    rw [hSplit, ← Nat.mul_assoc]; exact Nat.mul_lt_mul_of_pos_right hLeft (Nat.pow_pos (by decide))
  by_cases h1 : o1 < o2
  · exfalso; have := hLtImp o1 m1 o2 m2 hm1 hm2 h1; omega
  · by_cases h2 : o2 < o1
    · exfalso; have := hLtImp o2 m2 o1 m1 hm2 hm1 h2; omega
    · have ho : o1 = o2 := by omega
      subst ho; have hPos : 0 < 2 ^ o1 := Nat.pow_pos (by decide)
      have hDiv := congrArg (· / 2 ^ o1) hEq
      rw [Nat.mul_div_cancel _ hPos, Nat.mul_div_cancel _ hPos] at hDiv; exact ⟨rfl, by omega⟩

/-- **Theorem 7b (`sparse_8oct_2049_bf16_lattice_rank3_impossibility_exact`):**
    Sparse `2,049`-point `8`-octave signed `BF16` lattice `S_8` (`[-32640, +32640]`, span `65,280 > 49,152`)
    impossibility across `1`-anchor `Rank-3` radix-128 (`|128*h+l| ≤ 16,512 < 32,640`, shifted `c + 128*h+l`,
    radix-256 `256*h+l ≤ 32,639`), `3`-limb `SINT8` linear combinations `c_0*l_0 + c_1*l_1 + c_2*l_2`,
    and `3`-modulus `8`-bit CRT over `K = 8` `S_8 × S_8` dot products (`33,554,432 > 16,515,840`). -/
theorem sparse_8oct_2049_bf16_lattice_rank3_impossibility_exact :
    (1 + 2 * 8 * 128 = 2049 ∧ (∀ i j : Fin 2049, bf16EightOctavePoint i = bf16EightOctavePoint j → i = j) ∧
     (∀ z : Int, InSparse8OctBf16Lattice z ↔ ∃ i : Fin 2049, bf16EightOctavePoint i = z)) ∧
    (InSparse8OctBf16Lattice (-32640) ∧ InSparse8OctBf16Lattice 0 ∧ InSparse8OctBf16Lattice 32640 ∧
     (∀ z : Int, InSparse8OctBf16Lattice z → -32640 ≤ z ∧ z ≤ 32640) ∧
     32640 - (-32640) = (65280 : Int) ∧ 49152 < 65280) ∧
    ((∀ h l : Int, -128 ≤ h → h ≤ 127 → -128 ≤ l → l ≤ 127 →
        (128 * h + l).natAbs ≤ 16512 ∧ 128 * h + l ≠ 32640 ∧ 128 * h + l ≠ -32640 ∧
        256 * h + l ≤ 32639 ∧ 256 * h + l ≠ 32640) ∧
     (∀ c : Int, ¬ (∀ z : Int, InSparse8OctBf16Lattice z →
        ∃ h l : Int, -128 ≤ h ∧ h ≤ 127 ∧ -128 ≤ l ∧ l ≤ 127 ∧ c + 128 * h + l = z)) ∧
     (∀ c0 c1 c2 : Int, ((0 ≤ c0 ∧ 0 ≤ c1 ∧ 0 ≤ c2) ∨ (c0 ≤ 0 ∧ c1 ≤ 0 ∧ c2 ≤ 0)) →
        c0.natAbs + c1.natAbs + c2.natAbs ≤ 128 + 1 + 128 →
        ¬ (∀ z : Int, InSparse8OctBf16Lattice z → ∃ l0 l1 l2 : Int,
            -128 ≤ l0 ∧ l0 ≤ 127 ∧ -128 ≤ l1 ∧ l1 ≤ 127 ∧ -128 ≤ l2 ∧ l2 ≤ 127 ∧ c0 * l0 + c1 * l1 + c2 * l2 = z)) ∧
     (∀ w0 w1 w2 : Int, w0.natAbs + w1.natAbs + w2.natAbs ≤ 255 →
        ¬ (∀ z : Int, InSparse8OctBf16Lattice z → ∃ l0 l1 l2 : Int,
            -128 ≤ l0 ∧ l0 ≤ 127 ∧ -128 ≤ l1 ∧ l1 ≤ 127 ∧ -128 ≤ l2 ∧ l2 ≤ 127 ∧ w0 * l0 + w1 * l1 + w2 * l2 = z))) ∧
    ((∀ idx : Fin 33554432, ∃ (w0 w1 w2 w3 w4 w5 w6 w7 a0 a1 a2 a3 a4 a5 a6 a7 : Int),
        InSparse8OctBf16Lattice w0 ∧ InSparse8OctBf16Lattice w1 ∧ InSparse8OctBf16Lattice w2 ∧ InSparse8OctBf16Lattice w3 ∧
        InSparse8OctBf16Lattice w4 ∧ InSparse8OctBf16Lattice w5 ∧ InSparse8OctBf16Lattice w6 ∧ InSparse8OctBf16Lattice w7 ∧
        InSparse8OctBf16Lattice a0 ∧ InSparse8OctBf16Lattice a1 ∧ InSparse8OctBf16Lattice a2 ∧ InSparse8OctBf16Lattice a3 ∧
        InSparse8OctBf16Lattice a4 ∧ InSparse8OctBf16Lattice a5 ∧ InSparse8OctBf16Lattice a6 ∧ InSparse8OctBf16Lattice a7 ∧
        w0 * a0 + w1 * a1 + w2 * a2 + w3 * a3 + w4 * a4 + w5 * a5 + w6 * a6 + w7 * a7 = sparse8OctDot8Witness idx) ∧
     (∀ i1 i2 : Fin 33554432, sparse8OctDot8Witness i1 = sparse8OctDot8Witness i2 → i1 = i2) ∧
     (∀ (M : Nat), M ≤ 256 * 255 * 253 → ∀ (crtDecode : Fin M → Int),
        ¬ (∀ idx : Fin 33554432, ∃ r : Fin M, crtDecode r = sparse8OctDot8Witness idx))) := by
  have hPos : ∀ k : Nat, 0 < (((128 + k % 128) * 2 ^ (k / 128) : Nat) : Int) := fun k => by
    have : 0 < (128 + k % 128) * 2 ^ (k / 128) := Nat.mul_pos (by omega) (Nat.pow_pos (by decide)); omega
  have hKeyInj : ∀ k1 k2 : Nat, ((128 + k1 % 128) * 2 ^ (k1 / 128)) = ((128 + k2 % 128) * 2 ^ (k2 / 128)) → k1 = k2 := by
    intro k1 k2 hEq
    have ⟨_, _⟩ := dyadic_mant8_octave_inj _ _ _ _ (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide)) hEq
    have := Nat.div_add_mod k1 128; have := Nat.div_add_mod k2 128; omega
  have hInj : ∀ i j : Fin 2049, bf16EightOctavePoint i = bf16EightOctavePoint j → i = j := by
    intro i j hEq; apply Fin.ext; unfold bf16EightOctavePoint at hEq; dsimp only [] at hEq
    have := hPos (i.val - 1); have := hPos (i.val - 1025); have := hPos (j.val - 1); have := hPos (j.val - 1025)
    by_cases hi0 : i.val = 0 <;> by_cases hi1 : i.val ≤ 1024 <;>
      by_cases hj0 : j.val = 0 <;> by_cases hj1 : j.val ≤ 1024 <;>
      simp only [hi0, hi1, hj0, hj1, ↓reduceIte] at hEq
    all_goals try omega
    · have := hKeyInj (i.val - 1) (j.val - 1) (Int.ofNat.inj hEq); omega
    · have hNegEq : (((128 + (i.val - 1025) % 128) * 2 ^ ((i.val - 1025) / 128) : Nat) : Int) =
          (((128 + (j.val - 1025) % 128) * 2 ^ ((j.val - 1025) / 128) : Nat) : Int) := by omega
      have := hKeyInj (i.val - 1025) (j.val - 1025) (Int.ofNat.inj hNegEq); omega
  have hIff : ∀ z : Int, InSparse8OctBf16Lattice z ↔ ∃ i : Fin 2049, bf16EightOctavePoint i = z := by
    intro z; constructor
    · rintro (rfl | ⟨sgn, o, m, ho, hm, rfl⟩)
      · exact ⟨⟨0, by decide⟩, rfl⟩
      · cases sgn with
        | false =>
          refine ⟨⟨1 + (128 * o + m), by omega⟩, ?_⟩; unfold bf16EightOctavePoint; dsimp only []
          rw [ite_eq_right (by omega), ite_eq_left (by omega), show 1 + (128 * o + m) - 1 = 128 * o + m by omega,
              show (128 * o + m) % 128 = m by omega, show (128 * o + m) / 128 = o by omega]; rfl
        | true =>
          refine ⟨⟨1025 + (128 * o + m), by omega⟩, ?_⟩; unfold bf16EightOctavePoint; dsimp only []
          rw [ite_eq_right (by omega), ite_eq_right (by omega), show 1025 + (128 * o + m) - 1025 = 128 * o + m by omega,
              show (128 * o + m) % 128 = m by omega, show (128 * o + m) / 128 = o by omega]; rfl
    · rintro ⟨i, rfl⟩; unfold bf16EightOctavePoint InSparse8OctBf16Lattice; dsimp only []; have := i.2
      by_cases h0 : i.val = 0
      · rw [ite_eq_left h0]; exact Or.inl rfl
      · rw [ite_eq_right h0]; by_cases h1 : i.val ≤ 1024
        · rw [ite_eq_left h1]; exact Or.inr ⟨false, (i.val - 1) / 128, (i.val - 1) % 128, by omega, by omega, rfl⟩
        · rw [ite_eq_right h1]; exact Or.inr ⟨true, (i.val - 1025) / 128, (i.val - 1025) % 128, by omega, by omega, rfl⟩
  have hMinIn : InSparse8OctBf16Lattice (-32640) := Or.inr ⟨true, 7, 127, by decide, by decide, by decide⟩
  have hMaxIn : InSparse8OctBf16Lattice 32640 := Or.inr ⟨false, 7, 127, by decide, by decide, by decide⟩
  have hSpanBnd : ∀ z : Int, InSparse8OctBf16Lattice z → -32640 ≤ z ∧ z ≤ 32640 := by
    rintro z (rfl | ⟨sgn, o, m, ho, hm, rfl⟩)
    · omega
    · have hPow : 2 ^ o ≤ 128 := by simpa using Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : o ≤ 7)
      have : (128 + m) * 2 ^ o ≤ 255 * 128 := Nat.mul_le_mul (by omega) hPow
      cases sgn <;> simp only [Bool.false_eq_true, ↓reduceIte] <;> omega
  have hDot8Eq : ∀ idx : Fin 33554432, sparse8OctDot8Witness idx =
      ((idx.val % 16 + 128 * ((idx.val / 16) % 128) +
        16384 * ((idx.val / 2048) % 128) + 2097152 * ((idx.val / 262144) % 128) : Nat) : Int) := by
    intro idx; unfold sparse8OctDot8Witness; dsimp only []; simp only [Int.natCast_add, Int.natCast_mul]; omega
  refine ⟨⟨by decide, hInj, hIff⟩, ⟨hMinIn, Or.inl rfl, hMaxIn, hSpanBnd, by decide, by decide⟩,
          ⟨fun _ _ _ _ _ _ => ⟨by omega, by omega, by omega, by omega, by omega⟩, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩⟩
  · intro c hCover; rcases hCover 32640 hMaxIn with ⟨_, _, _, _, _, _, _⟩
    rcases hCover (-32640) hMinIn with ⟨_, _, _, _, _, _, _⟩; omega
  · intro c0 c1 c2 hSign hSum hCover
    rcases hSign with ⟨p0, p1, p2⟩ | ⟨n0, n1, n2⟩
    · rcases hCover 32640 hMaxIn with ⟨_, _, _, _, b0, _, b1, _, b2, _⟩
      have := Int.mul_le_mul_of_nonneg_left b0 p0; have := Int.mul_le_mul_of_nonneg_left b1 p1
      have := Int.mul_le_mul_of_nonneg_left b2 p2; omega
    · rcases hCover (-32640) hMinIn with ⟨l0, l1, l2, _, b0, _, b1, _, b2, _⟩
      have d0 : (-c0) * l0 ≤ (-c0) * 127 := Int.mul_le_mul_of_nonneg_left b0 (by omega)
      have d1 : (-c1) * l1 ≤ (-c1) * 127 := Int.mul_le_mul_of_nonneg_left b1 (by omega)
      have d2 : (-c2) * l2 ≤ (-c2) * 127 := Int.mul_le_mul_of_nonneg_left b2 (by omega)
      rw [Int.neg_mul, Int.neg_mul] at d0 d1 d2; omega
  · intro w0 w1 w2 hSum hCover
    rcases hCover 32640 hMaxIn with ⟨a0, a1, a2, ha0a, ha0b, ha1a, ha1b, ha2a, ha2b, _⟩
    rcases hCover (-32640) hMinIn with ⟨b0, b1, b2, hb0a, hb0b, hb1a, hb1b, hb2a, hb2b, _⟩
    have hDiff : ∀ w a b : Int, -128 ≤ a → a ≤ 127 → -128 ≤ b → b ≤ 127 → (w * a - w * b).natAbs ≤ w.natAbs * 255 :=
      fun w _ _ _ _ _ _ => by rw [← Int.mul_sub, Int.natAbs_mul]; exact Nat.mul_le_mul_left _ (by omega)
    have hSubEq : (65280 : Int) = (w0 * a0 - w0 * b0) + ((w1 * a1 - w1 * b1) + (w2 * a2 - w2 * b2)) := by omega
    have hAbs : (65280 : Int).natAbs ≤ (w0 * a0 - w0 * b0).natAbs + ((w1 * a1 - w1 * b1).natAbs + (w2 * a2 - w2 * b2).natAbs) := by
      rw [hSubEq]; exact Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add_left (Int.natAbs_add_le _ _) _)
    have := hDiff w0 a0 b0 ha0a ha0b hb0a hb0b; have := hDiff w1 a1 b1 ha1a ha1b hb1a hb1b
    have := hDiff w2 a2 b2 ha2a ha2b hb2a hb2b; have : (65280 : Int).natAbs = 65280 := rfl; omega
  · intro idx
    have hP0 : ∀ m : Nat, m < 128 → InSparse8OctBf16Lattice (((128 + m : Nat) : Int)) := fun m hm =>
      Or.inr ⟨false, 0, m, by decide, hm, by simp⟩
    have hP7 : ∀ m : Nat, m < 128 → InSparse8OctBf16Lattice ((((128 + m) * 128 : Nat) : Int)) := fun m hm =>
      Or.inr ⟨false, 7, m, by decide, hm, rfl⟩
    have hN128 : InSparse8OctBf16Lattice (-128) := Or.inr ⟨true, 0, 0, by decide, by decide, by decide⟩
    have hN16k : InSparse8OctBf16Lattice (-16384) := Or.inr ⟨true, 7, 0, by decide, by decide, by decide⟩
    refine ⟨_, -128, _, -128, _, -128, _, -16384, 129, _, 128, 128, 16384, 16384, 16384, 16384,
            hP0 _ (by omega), hN128, hP0 _ (by omega), hN128, hP0 _ (by omega), hN128, hP7 _ (by omega), hN16k,
            hP0 1 (by decide), ?_, hP0 0 (by decide), hP0 0 (by decide),
            hP7 0 (by decide), hP7 0 (by decide), hP7 0 (by decide), hP7 0 (by decide), rfl⟩
    rw [show (((129 + idx.val % 16 : Nat) : Int)) = (((128 + (1 + idx.val % 16) : Nat) : Int)) by omega]
    exact hP0 _ (by omega)
  · intro i1 i2 hEq; rw [hDot8Eq i1, hDot8Eq i2] at hEq
    have := Int.ofNat.inj hEq; have := i1.2; have := i2.2; apply Fin.ext; omega
  · intro M hM crtDecode hSurjDot
    let unrank : Int → Fin 33554432 := fun z =>
      let u := z.toNat
      ⟨u % 128 % 16 + 16 * ((u / 128) % 128) + 2048 * (((u / 128) / 128) % 128) +
        262144 * ((((u / 128) / 128) / 128) % 128), by omega⟩
    apply pigeonhole_no_surj M 33554432 (by omega) (fun r => unrank (crtDecode r))
    intro idx; rcases hSurjDot idx with ⟨r, hr⟩
    refine ⟨r, ?_⟩; apply Fin.ext; dsimp only [unrank]; rw [hr, hDot8Eq idx, Int.toNat_natCast]
    generalize hc : idx.val % 16 = c; generalize hb0 : (idx.val / 16) % 128 = b0
    generalize hb1 : (idx.val / 2048) % 128 = b1; generalize hb2 : (idx.val / 262144) % 128 = b2
    have : c < 16 := by rw [← hc]; omega
    have : b0 < 128 := by rw [← hb0]; omega
    have : b1 < 128 := by rw [← hb1]; omega
    have : b2 < 128 := by rw [← hb2]; omega
    rw [show (c + 128 * b0 + 16384 * b1 + 2097152 * b2) % 128 = c by omega,
        show (c + 128 * b0 + 16384 * b1 + 2097152 * b2) / 128 = b0 + 128 * b1 + 16384 * b2 by omega,
        show (b0 + 128 * b1 + 16384 * b2) % 128 = b0 by omega, show (b0 + 128 * b1 + 16384 * b2) / 128 = b1 + 128 * b2 by omega,
        show (b1 + 128 * b2) % 128 = b1 by omega, show (b1 + 128 * b2) / 128 = b2 by omega]
    subst hc hb0 hb1 hb2; have := idx.2; omega

/-- **Theorem 7 (`rank3_karatsuba_hexagon_pigeonhole_8oct_impossibility`):** -/
theorem rank3_karatsuba_hexagon_pigeonhole_8oct_impossibility :
    (∀ lo : Int, hexCountSub lo ≤ 49152 ∧ hexCountAdd lo ≤ 49152) ∧
    (hexCountSub (-128) = 49152 ∧ hexCountAdd 127 = 49152) ∧
    (49152 < 2 * 32640 + 1) ∧
    (∀ (f : Fin 49152 → Fin 65281), ¬ (∀ y : Fin 65281, ∃ x : Fin 49152, f x = y)) ∧
    ((∀ i j : Fin 2049, bf16EightOctavePoint i = bf16EightOctavePoint j → i = j) ∧
     (∀ c : Int, ¬ (∀ z : Int, InSparse8OctBf16Lattice z →
        ∃ h l : Int, -128 ≤ h ∧ h ≤ 127 ∧ -128 ≤ l ∧ l ≤ 127 ∧ c + 128 * h + l = z))) := by
  have hSub128 : hexCountSub (-128) = 49152 := by
    have h := hexCountSub_neg_exact 128 (by decide) (by decide)
    change hexCountSub (-((128 : Nat) : Int)) = 49152
    omega
  have hAdd127 : hexCountAdd 127 = 49152 := by
    rw [hexCountAdd_eq_hexCountSub 127]
    simpa using hSub128
  have hSparse := sparse_8oct_2049_bf16_lattice_rank3_impossibility_exact
  refine ⟨fun lo => ⟨hexCountSub_le_49152 lo, by rw [hexCountAdd_eq_hexCountSub]; exact hexCountSub_le_49152 _⟩,
          ⟨hSub128, hAdd127⟩, by decide, pigeonhole_no_surj 49152 65281 (by decide),
          ⟨hSparse.1.2.1, hSparse.2.2.1.2.1⟩⟩

/-- **Theorem 8 (`pure_3mod_crt_rns_impossibility_exact`):** -/
theorem pure_3mod_crt_rns_impossibility_exact :
    (∀ m1 m2 m3 : Nat,
      m1 ≤ 256 → m2 ≤ 256 → m3 ≤ 256 →
      Nat.gcd m1 m2 = 1 → Nat.gcd m1 m3 = 1 → Nat.gcd m2 m3 = 1 →
      m1 * m2 * m3 ≤ 256 * 255 * 253) ∧
    (256 * 255 * 253 = 16515840 ∧
     16515840 < 2 * 8160 * 8160 ∧
     129 * 16515840 < 2 * 16 * 8160 * 8160) := by
  refine ⟨?_, by decide⟩
  intro m1 m2 m3 h1 h2 h3 g12 g13 g23
  have hNotBothEven : ∀ a b : Nat, Nat.gcd a b = 1 → ¬(a % 2 = 0 ∧ b % 2 = 0) := by
    intro a b hab ⟨ha, hb⟩
    have h2 : 2 ∣ Nat.gcd a b := Nat.dvd_gcd (Nat.dvd_of_mod_eq_zero ha) (Nat.dvd_of_mod_eq_zero hb)
    rw [hab] at h2
    exact (by decide : ¬(2 ∣ 1)) h2
  have hNe255 : ∀ a b : Nat, Nat.gcd a b = 1 → ¬(a = 255 ∧ b = 255) := by
    intro a b hab ⟨ha, hb⟩; subst ha; subst hb; exact (by decide : Nat.gcd 255 255 ≠ 1) hab
  have hBound3 : ∀ a b c : Nat,
      a ≤ 256 → b ≤ 255 → c ≤ 253 → a * b * c ≤ 256 * 255 * 253 := fun a b c ha hb hc =>
    Nat.mul_le_mul (Nat.mul_le_mul ha hb) hc
  have e12 := hNotBothEven m1 m2 g12
  have e13 := hNotBothEven m1 m3 g13
  have e23 := hNotBothEven m2 m3 g23
  have n12 := hNe255 m1 m2 g12
  have n13 := hNe255 m1 m3 g13
  have n23 := hNe255 m2 m3 g23
  by_cases hm1 : m1 % 2 = 0
  · have hm2 : m2 ≤ 255 ∧ m2 % 2 = 1 := by omega
    have hm3 : m3 ≤ 255 ∧ m3 % 2 = 1 := by omega
    by_cases h255 : m2 = 255
    · exact hBound3 m1 m2 m3 h1 hm2.1 (by omega)
    · have hPerm : m1 * m2 * m3 = m1 * m3 * m2 := by rw [Nat.mul_right_comm]
      rw [hPerm]; exact hBound3 m1 m3 m2 h1 hm3.1 (by omega)
  · by_cases hm2 : m2 % 2 = 0
    · have hm1' : m1 ≤ 255 ∧ m1 % 2 = 1 := by omega
      have hm3' : m3 ≤ 255 ∧ m3 % 2 = 1 := by omega
      by_cases h255 : m1 = 255
      · have hPerm : m1 * m2 * m3 = m2 * m1 * m3 := by rw [Nat.mul_comm m1 m2]
        rw [hPerm]; exact hBound3 m2 m1 m3 h2 hm1'.1 (by omega)
      · have hPerm : m1 * m2 * m3 = m2 * m3 * m1 := by
          rw [Nat.mul_comm m1 m2, Nat.mul_right_comm]
        rw [hPerm]; exact hBound3 m2 m3 m1 h2 hm3'.1 (by omega)
    · have hm1' : m1 ≤ 255 ∧ m1 % 2 = 1 := by omega
      have hm2' : m2 ≤ 255 ∧ m2 % 2 = 1 := by omega
      by_cases h255 : m1 = 255
      · have hPerm : m1 * m2 * m3 = m3 * m1 * m2 := by
          rw [Nat.mul_comm (m1 * m2) m3, ← Nat.mul_assoc]
        rw [hPerm]; exact hBound3 m3 m1 m2 h3 hm1'.1 (by omega)
      · have hPerm : m1 * m2 * m3 = m3 * m2 * m1 := by
          rw [Nat.mul_comm (m1 * m2) m3, ← Nat.mul_assoc, Nat.mul_right_comm]
        rw [hPerm]; exact hBound3 m3 m2 m1 h3 hm2'.1 (by omega)

end LosslessSparseInt4.NextGenRank3CeilingAndCrtWall

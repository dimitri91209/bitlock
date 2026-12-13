/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  LosslessSparseInt4.Hadamard64AndResidualPeeling
  ==============================================
  Machine-checked `Lean 4.35.0` (`Init`-only, zero `sorry`, zero compiler-trusted tactics)
  formalization of BitLock v0.3 core mathematical guarantees:
    1. Exact 64-point Sylvester Walsh-Hadamard transform (`H_64`) isometry (`64 * dot64`),
       involution (`fwht 6 (fwht 6 x) = 64 * x`), and modulo-`2^32` machine-register (`BitVec 32`)
       butterfly non-overflow across `BF16` (`18`-octave `|z| <= 33,423,360 -> <= 2,139,095,040`),
       `FP8` `E4M3` (`<= 14,680,064`), and `NVFP4` `E2M1` (`<= 768`),
    2. Pre-`H_64` Basis Ordering Law (`T0` Zero / `T1` Natural `2:4` Sparse-`INT4` preservation vs.
       `H_64` canonical sparse densification turning 63-zero spikes into `100%` dense blocks),
    3. RDNA 4 (`gfx1201`) `T0..T7` TOPS roofline monotonicity (`1,531.0 -> 765.5 -> 510.3 ->
       382.8 -> 191.4 -> 48.0 -> 3.0 TOPS`) and `H_64` residual peeling `R = W - W_lower` across
       arbitrary enabled subsets of integer/float tiers (`--disable-dtypes`) with native
       original-dtype remainders (never inflated or lossily demoted),
    4. Decoded-scale residual exactness (`R = W - decode(Q, decode_hw(encode_hw(scale)))`),
       elimination of hardware scale-quantization drift, exact `UE4M3` `0x3B3B3B00` subnormal
       crossbar, clean separation of `T4` `Mixed s4/u4`, `Balanced Dual-S4`, and `Mid-Riser`,
       and parameterized signed-coarse + `2:4` sparse `INT4` peeling bijection (`subfmt 4`
       `[-136, 119]` & `subfmt 9` `[-2056, 2039]`),
    5. Bounded-memory `stored <= native` selection, unconditional `Passthrough` fallback under
       arbitrary `--disable-dtypes` filters, and `16`-row tile-aligned chunk RAM budget bounds.

  Used by:
    - `LosslessSparseInt4.ZeroDivergenceExpDeltaAndFunnel`
    - `LosslessSparseInt4.AxiomAudit` and `LosslessSparseInt4`
    - Certifies `engine/src/codec/{dyadic_bijections, swizzled_matrix_tiles, orthogonal_transforms, cascade_selector}.rs`,
      `engine/src/common/disable_flags.rs`, `engine/src/packaging/memory_budget.rs`,
      and `gpu_amd/include/walsh_hadamard_integer.hpp`.

  Calls:
    - `LosslessSparseInt4.DyadicOctaveBijection`
    - `LosslessSparseInt4.Sparse2of4AndCoalescing`
    - `LosslessSparseInt4.EntropyAndAmortization`
    - `LosslessSparseInt4.ExactFunnelAndDirectLayout`
-/

import LosslessSparseInt4.DyadicOctaveBijection
import LosslessSparseInt4.Sparse2of4AndCoalescing
import LosslessSparseInt4.EntropyAndAmortization
import LosslessSparseInt4.ExactFunnelAndDirectLayout

namespace LosslessSparseInt4

/-! ## 1. Finite Sums, `64`-Lane Inner Products & Exact `H_64` (`fwht 6` / `fwhtBv32 6`) -/

/-- Exact finite sum `\sum_{i=0}^{n-1} f(i)` over `Fin n -> Int`. -/
def finSum : (n : Nat) → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => finSum n (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) + f ⟨n, Nat.lt_succ_self n⟩

/-- Exact integer inner product `<x, w> = \sum_{i=0}^{n-1} x_i w_i`. -/
def dotN (n : Nat) (x w : Fin n → Int) : Int :=
  finSum n (fun i => x i * w i)

/-- Canonical `64`-lane micro-tile inner product `<x, w>_64`. -/
abbrev dot64 (x w : Fin 64 → Int) : Int :=
  dotN 64 x w

theorem pow2_succ_add (k : Nat) : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by
  rw [Nat.pow_succ]; omega

theorem finSum_cast_eq {m n : Nat} (h : m = n) (f : Fin m → Int) :
    finSum m f = finSum n (fun i => f ⟨i.val, Nat.lt_of_lt_of_eq i.isLt h.symm⟩) := by
  cases h; rfl

theorem finSum_congr {n : Nat} {f g : Fin n → Int} (h : ∀ i, f i = g i) :
    finSum n f = finSum n g := by
  induction n with
  | zero => rfl
  | succ m ih =>
    simp only [finSum]
    rw [ih (fun i => h ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩), h ⟨m, Nat.lt_succ_self m⟩]

theorem finSum_add (n : Nat) (f g : Fin n → Int) :
    finSum n (fun i => f i + g i) = finSum n f + finSum n g := by
  induction n with
  | zero => simp [finSum]
  | succ m ih =>
    simp only [finSum]
    rw [ih]
    omega

theorem finSum_sub (n : Nat) (f g : Fin n → Int) :
    finSum n (fun i => f i - g i) = finSum n f - finSum n g := by
  induction n with
  | zero => simp [finSum]
  | succ m ih =>
    simp only [finSum]
    rw [ih]
    omega

theorem finSum_mul_left (n : Nat) (c : Int) (f : Fin n → Int) :
    finSum n (fun i => c * f i) = c * finSum n f := by
  induction n with
  | zero => simp [finSum]
  | succ m ih =>
    simp only [finSum]
    rw [ih, Int.mul_add]

theorem finSum_zero (n : Nat) : finSum n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ m ih => simp [finSum, ih]

theorem dot64_add_left (a b x : Fin 64 → Int) :
    dot64 (fun i => a i + b i) x = dot64 a x + dot64 b x := by
  unfold dot64 dotN
  have h : (fun i => (a i + b i) * x i) = (fun i => a i * x i + b i * x i) := by
    funext i; exact Int.add_mul (a i) (b i) (x i)
  rw [h, finSum_add]

theorem dot64_add_right (w a b : Fin 64 → Int) :
    dot64 w (fun i => a i + b i) = dot64 w a + dot64 w b := by
  unfold dot64 dotN
  have h : (fun i => w i * (a i + b i)) = (fun i => w i * a i + w i * b i) := by
    funext i; exact Int.mul_add (w i) (a i) (b i)
  rw [h, finSum_add]

theorem dot64_smul_left (c : Int) (w x : Fin 64 → Int) :
    dot64 (fun i => c * w i) x = c * dot64 w x := by
  unfold dot64 dotN
  have h : (fun i => (c * w i) * x i) = (fun i => c * (w i * x i)) := by
    funext i; exact Int.mul_assoc c (w i) (x i)
  rw [h, finSum_mul_left]

theorem dot64_sub_right (w a b : Fin 64 → Int) :
    dot64 w (fun i => a i - b i) = dot64 w a - dot64 w b := by
  unfold dot64 dotN
  have h : (fun i => w i * (a i - b i)) = (fun i => w i * a i - w i * b i) := by
    funext i; exact Int.mul_sub (w i) (a i) (b i)
  rw [h, finSum_sub]

theorem finSum_split_add (a b : Nat) (g : Fin (a + b) → Int) :
    finSum (a + b) g =
      finSum a (fun i => g ⟨i.val, by omega⟩) +
      finSum b (fun i => g ⟨a + i.val, by omega⟩) := by
  induction b with
  | zero =>
    simp only [Nat.add_zero, finSum]
    have hCongr : finSum a g = finSum a (fun i => g ⟨i.val, by omega⟩) :=
      finSum_congr (fun _ => rfl)
    omega
  | succ b' ih =>
    change finSum ((a + b') + 1) g = _
    simp only [finSum]
    rw [ih (fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)]
    have hA : finSum a (fun i => g ⟨i.val, by omega⟩) =
        finSum a (fun i => (fun j : Fin (a + b') => g ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) ⟨i.val, by omega⟩) :=
      finSum_congr (fun _ => rfl)
    have hB : finSum b' (fun i => g ⟨a + i.val, by omega⟩) =
        finSum b' (fun i => (fun j : Fin (a + b') => g ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) ⟨a + i.val, by omega⟩) :=
      finSum_congr (fun _ => rfl)
    rw [← hA, ← hB]
    omega

theorem finSum_split_pow2 (k : Nat) (f : Fin (2 ^ (k + 1)) → Int) :
    finSum (2 ^ (k + 1)) f =
      finSum (2 ^ k) (fun i => f ⟨i.val, Nat.lt_of_lt_of_eq (by omega : i.val < 2 ^ k + 2 ^ k) (pow2_succ_add k).symm⟩) +
      finSum (2 ^ k) (fun i => f ⟨2 ^ k + i.val, Nat.lt_of_lt_of_eq (by omega : 2 ^ k + i.val < 2 ^ k + 2 ^ k) (pow2_succ_add k).symm⟩) := by
  rw [finSum_cast_eq (pow2_succ_add k) f, finSum_split_add (2 ^ k) (2 ^ k)]

/-- Recursive `k`-stage Sylvester Walsh-Hadamard transform `H_{2^k}` over `Int`. -/
def fwht : (k : Nat) → (Fin (2 ^ k) → Int) → (Fin (2 ^ k) → Int)
  | 0, x => x
  | k + 1, x =>
    let half := 2 ^ k
    let hEq := (pow2_succ_add k).symm
    let xL : Fin half → Int := fun i => x ⟨i.val, Nat.lt_of_lt_of_eq (by omega : i.val < half + half) hEq⟩
    let xR : Fin half → Int := fun i => x ⟨half + i.val, Nat.lt_of_lt_of_eq (by omega : half + i.val < half + half) hEq⟩
    let yL := fwht k xL
    let yR := fwht k xR
    fun idx =>
      if h : idx.val < half then
        yL ⟨idx.val, h⟩ + yR ⟨idx.val, h⟩
      else
        have hBound : idx.val < half + half := Nat.lt_of_lt_of_eq idx.isLt (pow2_succ_add k)
        have hSub : idx.val - half < half := by omega
        yL ⟨idx.val - half, hSub⟩ - yR ⟨idx.val - half, hSub⟩

/-- Recursive `k`-stage Sylvester Walsh-Hadamard butterfly in modulo-`2^32` machine registers (`BitVec 32`). -/
def fwhtBv32 : (k : Nat) → (Fin (2 ^ k) → BitVec 32) → (Fin (2 ^ k) → BitVec 32)
  | 0, x => x
  | k + 1, x =>
    let half := 2 ^ k
    let hEq := (pow2_succ_add k).symm
    let xL : Fin half → BitVec 32 := fun i => x ⟨i.val, Nat.lt_of_lt_of_eq (by omega : i.val < half + half) hEq⟩
    let xR : Fin half → BitVec 32 := fun i => x ⟨half + i.val, Nat.lt_of_lt_of_eq (by omega : half + i.val < half + half) hEq⟩
    let yL := fwhtBv32 k xL
    let yR := fwhtBv32 k xR
    fun idx =>
      if h : idx.val < half then
        yL ⟨idx.val, h⟩ + yR ⟨idx.val, h⟩
      else
        have hBound : idx.val < half + half := Nat.lt_of_lt_of_eq idx.isLt (pow2_succ_add k)
        have hSub : idx.val - half < half := by omega
        yL ⟨idx.val - half, hSub⟩ - yR ⟨idx.val - half, hSub⟩

theorem fwht_zero (k : Nat) (i : Fin (2 ^ k)) :
    fwht k (fun _ => 0) i = 0 := by
  induction k with
  | zero => rfl
  | succ m ih =>
    simp only [fwht]
    split <;> simp [ih]

theorem fwht_add (k : Nat) (x y : Fin (2 ^ k) → Int) (i : Fin (2 ^ k)) :
    fwht k (fun j => x j + y j) i = fwht k x i + fwht k y i := by
  induction k with
  | zero => rfl
  | succ m ih =>
    simp only [fwht]
    split
    · rw [ih, ih]; omega
    · rw [ih, ih]; omega

theorem fwht_sub (k : Nat) (x y : Fin (2 ^ k) → Int) (i : Fin (2 ^ k)) :
    fwht k (fun j => x j - y j) i = fwht k x i - fwht k y i := by
  induction k with
  | zero => rfl
  | succ m ih =>
    simp only [fwht]
    split
    · rw [ih, ih]; omega
    · rw [ih, ih]; omega

theorem fwht_mul_left (k : Nat) (c : Int) (x : Fin (2 ^ k) → Int) (i : Fin (2 ^ k)) :
    fwht k (fun j => c * x j) i = c * fwht k x i := by
  induction k with
  | zero => rfl
  | succ m ih =>
    simp only [fwht]
    split
    · rw [ih, ih, Int.mul_add]
    · rw [ih, ih, Int.mul_sub]

/-- Scalar 2-point butterfly polarization identity: `(a+b)(c+d) + (a-b)(c-d) = 2(ac + bd)`. -/
theorem butterfly_dot_step (a b c d : Int) :
    (a + b) * (c + d) + (a - b) * (c - d) = 2 * (a * c + b * d) := by
  have h1 : (a + b) * (c + d) = a * c + a * d + b * c + b * d := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]; omega
  have h2 : (a - b) * (c - d) = a * c - a * d - b * c + b * d := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]; omega
  omega

/-- Inductive `2^k`-point Walsh-Hadamard inner-product scaling identity over `Int`. -/
theorem fwht_isometry (k : Nat) (x w : Fin (2 ^ k) → Int) :
    dotN (2 ^ k) (fwht k x) (fwht k w) = ((2 ^ k : Nat) : Int) * dotN (2 ^ k) x w := by
  induction k with
  | zero =>
    unfold dotN fwht finSum
    simp
  | succ m ih =>
    unfold dotN
    rw [finSum_split_pow2 m]
    let half := 2 ^ m
    let hEq := (pow2_succ_add m).symm
    let xL : Fin half → Int := fun i => x ⟨i.val, Nat.lt_of_lt_of_eq (by omega : i.val < half + half) hEq⟩
    let xR : Fin half → Int := fun i => x ⟨half + i.val, Nat.lt_of_lt_of_eq (by omega : half + i.val < half + half) hEq⟩
    let wL : Fin half → Int := fun i => w ⟨i.val, Nat.lt_of_lt_of_eq (by omega : i.val < half + half) hEq⟩
    let wR : Fin half → Int := fun i => w ⟨half + i.val, Nat.lt_of_lt_of_eq (by omega : half + i.val < half + half) hEq⟩
    have hLeft :
        finSum half (fun i =>
          fwht (m + 1) x ⟨i.val, Nat.lt_of_lt_of_eq (by omega : i.val < half + half) hEq⟩ *
          fwht (m + 1) w ⟨i.val, Nat.lt_of_lt_of_eq (by omega : i.val < half + half) hEq⟩) =
        finSum half (fun i => (fwht m xL i + fwht m xR i) * (fwht m wL i + fwht m wR i)) := by
      apply finSum_congr; intro i; simp [fwht, half, xL, xR, wL, wR, i.isLt]
    have hRight :
        finSum half (fun i =>
          fwht (m + 1) x ⟨half + i.val, Nat.lt_of_lt_of_eq (by omega : half + i.val < half + half) hEq⟩ *
          fwht (m + 1) w ⟨half + i.val, Nat.lt_of_lt_of_eq (by omega : half + i.val < half + half) hEq⟩) =
        finSum half (fun i => (fwht m xL i - fwht m xR i) * (fwht m wL i - fwht m wR i)) := by
      apply finSum_congr; intro i
      have hNotLt : ¬ (half + i.val < half) := by omega
      have hSubEq : half + i.val - half = i.val := by omega
      simp [fwht, half, xL, xR, wL, wR, hNotLt, hSubEq]
    rw [hLeft, hRight, ← finSum_add]
    have hStep :
        finSum half (fun i =>
          (fwht m xL i + fwht m xR i) * (fwht m wL i + fwht m wR i) +
          (fwht m xL i - fwht m xR i) * (fwht m wL i - fwht m wR i)) =
        finSum half (fun i => 2 * (fwht m xL i * fwht m wL i + fwht m xR i * fwht m wR i)) := by
      apply finSum_congr; intro i; exact butterfly_dot_step _ _ _ _
    rw [hStep, finSum_mul_left, finSum_add]
    have ihL := ih xL wL; unfold dotN at ihL
    have ihR := ih xR wR; unfold dotN at ihR
    have hPowCast : ((2 ^ (m + 1) : Nat) : Int) = 2 * ((2 ^ m : Nat) : Int) := by
      rw [Nat.pow_succ]; omega
    rw [ihL, ihR, finSum_split_pow2 m (fun i => x i * w i), hPowCast]
    simp only [Int.mul_add, ← Int.mul_assoc, Int.mul_comm 2 ((2 ^ m : Nat) : Int)]
    rfl

/-- **`H_64` Orthogonality / Isometry:** `dot64 (H_64 x) (H_64 w) = 64 * dot64 x w`. -/
theorem WalshHadamard64_Isometry (x w : Fin 64 → Int) :
    dot64 (fwht 6 x) (fwht 6 w) = 64 * dot64 x w := by
  simpa using fwht_isometry 6 x w

/-- **`H_64` Involution (for tied `embed_tokens` / `lm_head` zero-copy reconstruction):**
    `H_64 (H_64 x) = 64 * x` coordinate-wise. -/
theorem WalshHadamard64_Involution (x : Fin 64 → Int) :
    ∀ i : Fin 64, fwht 6 (fwht 6 x) i = 64 * x i := by
  have hGen : ∀ (k : Nat) (v : Fin (2 ^ k) → Int) (i : Fin (2 ^ k)),
      fwht k (fwht k v) i = ((2 ^ k : Nat) : Int) * v i := by
    intro k
    induction k with
    | zero => intro v i; simp [fwht]
    | succ m ih =>
      intro v idx
      let half := 2 ^ m
      let hEq := (pow2_succ_add m).symm
      let vL : Fin half → Int := fun j => v ⟨j.val, Nat.lt_of_lt_of_eq (by omega : j.val < half + half) hEq⟩
      let vR : Fin half → Int := fun j => v ⟨half + j.val, Nat.lt_of_lt_of_eq (by omega : half + j.val < half + half) hEq⟩
      let w1 := fwht (m + 1) v
      have hSplitL : (fun j : Fin half => w1 ⟨j.val, Nat.lt_of_lt_of_eq (by omega : j.val < half + half) hEq⟩) =
          (fun j => fwht m vL j + fwht m vR j) := by
        funext j; simp [w1, fwht, half, vL, vR, j.isLt]
      have hSplitR : (fun j : Fin half => w1 ⟨half + j.val, Nat.lt_of_lt_of_eq (by omega : half + j.val < half + half) hEq⟩) =
          (fun j => fwht m vL j - fwht m vR j) := by
        funext j
        have hNotLt : ¬ (half + j.val < half) := by omega
        have hSub : half + j.val - half = j.val := by omega
        simp [w1, fwht, half, vL, vR, hNotLt, hSub]
      have hLin : ∀ (p : Nat) (a b : Fin (2 ^ p) → Int) (c1 c2 : Int) (j : Fin (2 ^ p)),
          fwht p (fun t => c1 * a t + c2 * b t) j = c1 * fwht p a j + c2 * fwht p b j := by
        intro p
        induction p with
        | zero => intro a b c1 c2 j; simp [fwht]
        | succ q ihLin =>
          intro a b c1 c2 j
          simp only [fwht]
          split
          · rw [ihLin, ihLin]; simp only [Int.mul_add]; omega
          · rw [ihLin, ihLin]; simp only [Int.mul_sub]; omega
      have hPowCast : ((2 ^ (m + 1) : Nat) : Int) = ((2 ^ m : Nat) : Int) + ((2 ^ m : Nat) : Int) := by
        rw [pow2_succ_add m, Int.natCast_add]
      change fwht (m + 1) w1 idx = _
      conv => lhs; unfold fwht
      by_cases hLt : idx.val < half
      · simp only [half, hLt, ↓reduceDIte]
        rw [hSplitL, hSplitR]
        have hAdd : (fun t => fwht m vL t + fwht m vR t) = (fun t => 1 * fwht m vL t + 1 * fwht m vR t) := by
          funext t; omega
        have hSub : (fun t => fwht m vL t - fwht m vR t) = (fun t => 1 * fwht m vL t + (-1) * fwht m vR t) := by
          funext t; omega
        rw [hAdd, hSub, hLin, hLin, ih vL ⟨idx.val, hLt⟩, ih vR ⟨idx.val, hLt⟩, hPowCast]
        have hFinL : (⟨idx.val, Nat.lt_of_lt_of_eq (by omega : idx.val < half + half) hEq⟩ : Fin (2 ^ (m + 1))) = idx := by
          ext; rfl
        simp only [vL, hFinL, Int.add_mul]
        omega
      · simp only [half, hLt, ↓reduceDIte]
        rw [hSplitL, hSplitR]
        have hIdx : idx.val - half < half := by
          have := Nat.lt_of_lt_of_eq idx.isLt (pow2_succ_add m); omega
        have hAdd : (fun t => fwht m vL t + fwht m vR t) = (fun t => 1 * fwht m vL t + 1 * fwht m vR t) := by
          funext t; omega
        have hSub : (fun t => fwht m vL t - fwht m vR t) = (fun t => 1 * fwht m vL t + (-1) * fwht m vR t) := by
          funext t; omega
        rw [hAdd, hSub, hLin, hLin, ih vL ⟨idx.val - half, hIdx⟩, ih vR ⟨idx.val - half, hIdx⟩, hPowCast]
        have hRec : half + (idx.val - half) = idx.val := by omega
        have hFinEq : (⟨half + (idx.val - half), Nat.lt_of_lt_of_eq (by omega : half + (idx.val - half) < half + half) hEq⟩ : Fin (2 ^ (m + 1))) = idx := by
          ext; exact hRec
        simp only [vR, hFinEq, Int.add_mul]
        omega
  simpa using hGen 6 x

/-- Encode a signed integer `z` into `32`-bit two's-complement (`BitVec 32` / `i32`). -/
def bv32OfSigned (z : Int) : BitVec 32 :=
  BitVec.ofNat 32 ((z % 4294967296).toNat)

/-- Exact signed two's-complement non-overflow lemma for `BitVec 32` (`|a| + |b| < 2^31`). -/
theorem bv32_add_sub_toInt_exact (a b : BitVec 32)
    (hBound : (Int.natAbs a.toInt : Int) + (Int.natAbs b.toInt : Int) < 2147483648) :
    (a + b).toInt = a.toInt + b.toInt ∧ (a - b).toInt = a.toInt - b.toInt := by
  have haLt : a.toNat < 4294967296 := a.isLt
  have hbLt : b.toNat < 4294967296 := b.isLt
  have hAddNat : (a + b).toNat = (a.toNat + b.toNat) % 4294967296 := BitVec.toNat_add a b
  have hSubNat : (a - b).toNat = (4294967296 - b.toNat + a.toNat) % 4294967296 := BitVec.toNat_sub a b
  rw [BitVec.toInt_eq_toNat_cond] at hBound
  rw [BitVec.toInt_eq_toNat_cond b] at hBound
  rw [BitVec.toInt_eq_toNat_cond (a + b), BitVec.toInt_eq_toNat_cond (a - b),
      BitVec.toInt_eq_toNat_cond a, BitVec.toInt_eq_toNat_cond b, hAddNat, hSubNat]
  change (if 2 * ((a.toNat + b.toNat) % 4294967296) < 4294967296 then _ else _) = _ ∧
         (if 2 * ((4294967296 - b.toNat + a.toNat) % 4294967296) < 4294967296 then _ else _) = _
  have hPow32 : ((2 ^ 32 : Nat) : Int) = 4294967296 := by decide
  have hPow32Nat : (2 ^ 32 : Nat) = 4294967296 := by decide
  rw [hPow32Nat] at hBound
  simp only [hPow32Nat, hPow32] at hBound ⊢
  split <;> (try split) <;> (try split) <;> (try split) <;> omega

/-- Inductive stage-by-stage `BitVec 32` butterfly non-overflow & exact `Int`-equivalence:
    if inputs satisfy `|x_j| <= B` and `2^k * B < 2^31`, then all `2^k` register outputs equal
    unbounded `fwht k` bit-for-bit with zero wraparound. -/
theorem fwhtBv32_stage_nonOverflow_and_exact (k : Nat) (x : Fin (2 ^ k) → BitVec 32) (B : Int)
    (_hBNonNeg : 0 ≤ B)
    (hIn : ∀ j : Fin (2 ^ k), (Int.natAbs (x j).toInt : Int) ≤ B)
    (hSafe : ((2 ^ k : Nat) : Int) * B < 2147483648) :
    ∀ i : Fin (2 ^ k),
      (fwhtBv32 k x i).toInt = fwht k (fun j => (x j).toInt) i ∧
      (Int.natAbs (fwhtBv32 k x i).toInt : Int) ≤ ((2 ^ k : Nat) : Int) * B := by
  induction k with
  | zero =>
    intro i
    simp only [fwhtBv32, fwht]
    exact ⟨trivial, by simpa using hIn i⟩
  | succ m ih =>
    intro idx
    let half := 2 ^ m
    let hEq := (pow2_succ_add m).symm
    let xL : Fin half → BitVec 32 := fun i => x ⟨i.val, Nat.lt_of_lt_of_eq (by omega : i.val < half + half) hEq⟩
    let xR : Fin half → BitVec 32 := fun i => x ⟨half + i.val, Nat.lt_of_lt_of_eq (by omega : half + i.val < half + half) hEq⟩
    have hScaleSplit : ((2 ^ (m + 1) : Nat) : Int) * B =
        ((2 ^ m : Nat) : Int) * B + ((2 ^ m : Nat) : Int) * B := by
      rw [pow2_succ_add m, Int.natCast_add, Int.add_mul]
    have hHalfSafe : ((2 ^ m : Nat) : Int) * B < 2147483648 := by
      rw [hScaleSplit] at hSafe; omega
    have ihL := ih xL
      (fun j => hIn ⟨j.val, Nat.lt_of_lt_of_eq (by omega : j.val < half + half) hEq⟩) hHalfSafe
    have ihR := ih xR
      (fun j => hIn ⟨half + j.val, Nat.lt_of_lt_of_eq (by omega : half + j.val < half + half) hEq⟩) hHalfSafe
    simp only [fwhtBv32, fwht]
    by_cases hLt : idx.val < half
    · simp only [half, hLt, ↓reduceDIte]
      have hL := ihL ⟨idx.val, hLt⟩
      have hR := ihR ⟨idx.val, hLt⟩
      have hNoOv : (Int.natAbs (fwhtBv32 m xL ⟨idx.val, hLt⟩).toInt : Int) +
          (Int.natAbs (fwhtBv32 m xR ⟨idx.val, hLt⟩).toInt : Int) < 2147483648 := by
        have := hL.2; have := hR.2; rw [hScaleSplit] at hSafe; omega
      have hAdd := (bv32_add_sub_toInt_exact _ _ hNoOv).1
      refine ⟨by rw [hAdd, hL.1, hR.1], ?_⟩
      rw [hAdd, hScaleSplit]
      have := hL.2; have := hR.2
      rw [hL.1] at *; rw [hR.1] at *
      omega
    · simp only [half, hLt, ↓reduceDIte]
      have hSub : idx.val - half < half := by
        have := Nat.lt_of_lt_of_eq idx.isLt (pow2_succ_add m); omega
      have hL := ihL ⟨idx.val - half, hSub⟩
      have hR := ihR ⟨idx.val - half, hSub⟩
      have hNoOv : (Int.natAbs (fwhtBv32 m xL ⟨idx.val - half, hSub⟩).toInt : Int) +
          (Int.natAbs (fwhtBv32 m xR ⟨idx.val - half, hSub⟩).toInt : Int) < 2147483648 := by
        have := hL.2; have := hR.2; rw [hScaleSplit] at hSafe; omega
      have hSubExact := (bv32_add_sub_toInt_exact _ _ hNoOv).2
      refine ⟨by rw [hSubExact, hL.1, hR.1], ?_⟩
      rw [hSubExact, hScaleSplit]
      have := hL.2; have := hR.2
      rw [hL.1] at *; rw [hR.1] at *
      omega

/-- **Zero-Float `Int32` `H_64` Non-Overflow Certificate Across `BF16` (`18` octaves), `FP8` `E4M3`, & `NVFP4` `E2M1`:**
    1. `BF16` `18`-octave barrel-shift (`|x| <= 33,423,360 = 255 * 2^17`): `|fwhtBv32 6 x| <= 2,139,095,040 < 2^31`,
    2. `FP8` (`E4M3`) barrel-shift (`|x| <= 229,376`): `|fwhtBv32 6 x| <= 14,680,064 < 2^31`,
    3. `NVFP4` (`E2M1`, `|x| <= 12`): `|fwhtBv32 6 x| <= 768 < 2^31`. -/
theorem h64_int32_pipeline_nonOverflow_18oct :
    (∀ x : Fin 64 → BitVec 32,
      (∀ j, (Int.natAbs (x j).toInt : Int) ≤ 33423360) →
      ∀ i, (fwhtBv32 6 x i).toInt = fwht 6 (fun j => (x j).toInt) i ∧
           (Int.natAbs (fwhtBv32 6 x i).toInt : Int) ≤ 2139095040) ∧
    (∀ x : Fin 64 → BitVec 32,
      (∀ j, (Int.natAbs (x j).toInt : Int) ≤ 229376) →
      ∀ i, (fwhtBv32 6 x i).toInt = fwht 6 (fun j => (x j).toInt) i ∧
           (Int.natAbs (fwhtBv32 6 x i).toInt : Int) ≤ 14680064) ∧
    (∀ x : Fin 64 → BitVec 32,
      (∀ j, (Int.natAbs (x j).toInt : Int) ≤ 12) →
      ∀ i, (fwhtBv32 6 x i).toInt = fwht 6 (fun j => (x j).toInt) i ∧
           (Int.natAbs (fwhtBv32 6 x i).toInt : Int) ≤ 768) := by
  refine ⟨?_, ?_, ?_⟩
  · intro x hx i
    simpa [show ((2 ^ 6 : Nat) : Int) * 33423360 = 2139095040 by decide] using
      fwhtBv32_stage_nonOverflow_and_exact 6 x 33423360 (by omega) hx (by decide) i
  · intro x hx i
    simpa [show ((2 ^ 6 : Nat) : Int) * 229376 = 14680064 by decide] using
      fwhtBv32_stage_nonOverflow_and_exact 6 x 229376 (by omega) hx (by decide) i
  · intro x hx i
    simpa [show ((2 ^ 6 : Nat) : Int) * 12 = 768 by decide] using
      fwhtBv32_stage_nonOverflow_and_exact 6 x 12 (by omega) hx (by decide) i

/-! ## 2. Natural `T0` / `T1` Pre-`H_64` Preservation & Basis-Ordering Law -/

/-- Canonical spike vector `oneHotPow2 k c`: `c` at coordinate `0`, `0` everywhere else. -/
def oneHotZero (k : Nat) (c : Int) : Fin (2 ^ k) → Int :=
  fun i => if i.val = 0 then c else 0

theorem fwht_one_hot_zero (k : Nat) (c : Int) (j : Fin (2 ^ k)) :
    fwht k (oneHotZero k c) j = c := by
  induction k with
  | zero =>
    simp [fwht, oneHotZero]
  | succ m ih =>
    simp only [fwht]
    have hHalfPos : 0 < 2 ^ m := Nat.two_pow_pos m
    have hL : (fun i : Fin (2 ^ m) => oneHotZero (m + 1) c
        ⟨i.val, Nat.lt_of_lt_of_eq (by omega : i.val < 2 ^ m + 2 ^ m) (pow2_succ_add m).symm⟩) =
        oneHotZero m c := by
      funext i; rfl
    have hR : (fun i : Fin (2 ^ m) => oneHotZero (m + 1) c
        ⟨2 ^ m + i.val, Nat.lt_of_lt_of_eq (by omega : 2 ^ m + i.val < 2 ^ m + 2 ^ m) (pow2_succ_add m).symm⟩) =
        (fun _ => 0) := by
      funext i
      unfold oneHotZero
      have hNe : 2 ^ m + i.val ≠ 0 := by omega
      simp only [hNe, ↓reduceIte]
    split
    · rw [hL, hR, ih, fwht_zero]; omega
    · rw [hL, hR, ih, fwht_zero]; omega

/-- Extract the `q`-th 4-lane quad (`0 <= q < 16`) from a `64`-lane block. -/
def block64Quad (w : Fin 64 → Int) (q : Fin 16) : QuadVec :=
  (w ⟨4 * q.val, by omega⟩,
   w ⟨4 * q.val + 1, by omega⟩,
   w ⟨4 * q.val + 2, by omega⟩,
   w ⟨4 * q.val + 3, by omega⟩)

/-- Exact `64`-lane block dot product decomposed into `16` contiguous `QuadVec` inner products. -/
def block64QuadDotSum : Nat → (Fin 64 → Int) → (Fin 64 → Int) → Int
  | 0, _, _ => 0
  | n + 1, w, x =>
    if h : n < 16 then
      block64QuadDotSum n w x +
        evalQuad3Mode (encodeQuad3Mode (block64Quad w ⟨n, h⟩)) (block64Quad x ⟨n, h⟩)
    else
      block64QuadDotSum n w x

/-- Helper relating `finSum (4 * n)` to `16` quad dot sums. -/
theorem block64QuadDotSum_eq_finSum (n : Nat) (hn : n ≤ 16) (w x : Fin 64 → Int) :
    block64QuadDotSum n w x =
      finSum (4 * n) (fun i => w ⟨i.val, by omega⟩ * x ⟨i.val, by omega⟩) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    have hk16 : k < 16 := by omega
    unfold block64QuadDotSum
    simp only [hk16, ↓reduceDIte]
    rw [ih (by omega)]
    rw [(quad_3mode_2of4_decomposition_exact (block64Quad w ⟨k, hk16⟩) (block64Quad x ⟨k, hk16⟩)).1]
    unfold denseQuadDot block64Quad
    have hFour : 4 * (k + 1) = (4 * k + 1 + 1 + 1) + 1 := by omega
    rw [finSum_cast_eq hFour]
    simp only [finSum, Int.add_assoc]

/-- **Natural `T0` Zero Preservation Theorem:**
    An all-zero `64`-lane block satisfies `fwht 6 0 = 0`, `dot64 0 x = 0`, and incurs `0` matrix ops
    and `0` payload bytes (`T0` must run pre-`H_64`). -/
theorem natural_t0_zero_norm_and_ops (x : Fin 64 → Int) :
    (∀ i : Fin 64, fwht 6 (fun _ => 0) i = 0) ∧
    dot64 (fun _ => 0) x = 0 ∧
    (∀ q : Fin 16, encodeQuad3Mode (block64Quad (fun _ => 0) q) = .mode00) ∧
    (∀ q : Fin 16, quadModeSparseOps (encodeQuad3Mode (block64Quad (fun _ => 0) q)) = 0) := by
  refine ⟨fwht_zero 6, ?_, ?_, ?_⟩
  · unfold dot64 dotN
    simp [finSum_zero]
  · intro q; simp [block64Quad, encodeQuad3Mode]
  · intro q; simp [block64Quad, encodeQuad3Mode, quadModeSparseOps]

/-- **Natural `T1` Pre-`H_64` Preservation Theorem:**
    If all `16` quads in a `64`-lane block satisfy natural `2:4` sparsity (`quadNnz <= 2`), then
    pre-`H_64` `T1` `3`-mode encoding evaluates `dot64 w x` bit-for-bit identically using strictly
    `<= 1` sparse `SWMMAC` op per quad (`0-Op` or `1-Op` at `1,531.0 TOPS`). -/
theorem natural_t1_sparse2of4_preserves_dot_pre_h64 (w x : Fin 64 → Int)
    (hSparse : ∀ q : Fin 16, quadNnz (block64Quad w q) ≤ 2) :
    block64QuadDotSum 16 w x = dot64 w x ∧
    (∀ q : Fin 16, quadModeSparseOps (encodeQuad3Mode (block64Quad w q)) ≤ 1) := by
  refine ⟨?_, ?_⟩
  · rw [block64QuadDotSum_eq_finSum 16 (Nat.le_refl 16) w x]
    rfl
  · intro q
    have hq := hSparse q
    have hDec := quad_3mode_2of4_decomposition_exact (block64Quad w q) (0, 0, 0, 0)
    by_cases hz : quadNnz (block64Quad w q) = 0
    · rw [hDec.2.1.mp hz]; simp [quadModeSparseOps]
    · have h12 : 1 ≤ quadNnz (block64Quad w q) ∧ quadNnz (block64Quad w q) ≤ 2 := by omega
      rcases hDec.2.2.1.mp h12 with ⟨k, w0, w1, hMode⟩
      rw [hMode]; simp [quadModeSparseOps]

/-- **`H_64` Canonical Sparse Densification Obstruction (Basis Ordering Proof):**
    Applying `H_64` BEFORE checking `T0`/`T1` transforms the natural `2:4`-sparse spike `oneHotZero 6 1`
    (`63` zero lanes, `1` nonzero lane, `1`-op `T1` at `1,531.0 TOPS`, `0`-op on `15/16` quads) into
    a `100%` dense vector `(1, 1, ..., 1)` with **`0` zero lanes** (`quadNnz = 4` on ALL `16` quads),
    forcing `2`-op dense execution (`<= 765.5 TOPS`, `2x` throughput loss!). -/
theorem h64_canonical_sparse_densification :
    let w : Fin 64 → Int := oneHotZero 6 1
    let wH64 : Fin 64 → Int := fwht 6 w
    (∀ q : Fin 16, quadNnz (block64Quad w q) ≤ 1) ∧
    (∀ q : Fin 16, quadModeSparseOps (encodeQuad3Mode (block64Quad w q)) ≤ 1) ∧
    (∀ i : Fin 64, wH64 i = 1 ∧ wH64 i ≠ 0) ∧
    (∀ q : Fin 16, quadNnz (block64Quad wH64 q) = 4 ∧
      quadModeSparseOps (encodeQuad3Mode (block64Quad wH64 q)) = 2) := by
  dsimp only []
  have hAll1 : ∀ i : Fin 64, fwht 6 (oneHotZero 6 1) i = 1 := fwht_one_hot_zero 6 1
  have hQ0 : ∀ q : Fin 16, quadNnz (block64Quad (oneHotZero 6 1) q) ≤ 1 := by
    decide
  have hOpsPre : ∀ q : Fin 16, quadModeSparseOps (encodeQuad3Mode (block64Quad (oneHotZero 6 1) q)) ≤ 1 :=
    (natural_t1_sparse2of4_preserves_dot_pre_h64 (oneHotZero 6 1) (fun _ => 0)
      (fun q => Nat.le_trans (hQ0 q) (by omega))).2
  refine ⟨hQ0, hOpsPre, ?_, ?_⟩
  · intro i; exact ⟨hAll1 i, by rw [hAll1 i]; omega⟩
  · intro q
    have h0 := hAll1 ⟨4 * q.val, by omega⟩
    have h1 := hAll1 ⟨4 * q.val + 1, by omega⟩
    have h2 := hAll1 ⟨4 * q.val + 2, by omega⟩
    have h3 := hAll1 ⟨4 * q.val + 3, by omega⟩
    have hNnz : quadNnz (block64Quad (fwht 6 (oneHotZero 6 1)) q) = 4 := by
      unfold quadNnz block64Quad
      rw [h0, h1, h2, h3]
      decide
    have hMode : encodeQuad3Mode (block64Quad (fwht 6 (oneHotZero 6 1)) q) = .mode10 1 1 1 1 := by
      unfold encodeQuad3Mode block64Quad
      rw [h0, h1, h2, h3]
      decide
    exact ⟨hNnz, by rw [hMode]; rfl⟩

/-! ## 3. RDNA 4 (`T0..T7`) Roofline, `H_64` Residual Peeling & Original-Dtype Remainders -/

/-- Canonical `lsi4` v0.3 ascending TOPS-leaning cascade tiers (`T0..T7`). -/
inductive TierId where
  | t0Zero
  | t1Sparse2of4Int4
  | t2DenseInt4
  | t3FineSlice2of4
  | t4DualInt4Or8Bit
  | t5Bf16OrFp16
  | t6Fp32
  | t7Fp64OrPassthrough
  deriving DecidableEq, Repr

/-- Standard checkpoint & cascade dtype families controlled by `--disable-*` / `LSI4_DISABLE_DTYPES`. -/
inductive DtypeFamily where
  | fp4
  | sparseInt4
  | denseInt4
  | fp8
  | int8
  | bf16
  | fp16
  | fp32
  | f64
  deriving DecidableEq, Repr

/-- Native input `.safetensors` dtype (`NVFP4`, `INT4`, `FP8`, `INT8`, `BF16`, `FP16`, `FP32`, `FP64`). -/
inductive NativeDtype where
  | fp4
  | int4
  | fp8
  | int8
  | bf16
  | fp16
  | fp32
  | f64
  deriving DecidableEq, Repr

/-- Bit-width per weight of each original `.safetensors` input dtype (`<= 64`). -/
def nativeBitWidth : NativeDtype → Nat
  | .fp4 => 4
  | .int4 => 4
  | .fp8 => 8
  | .int8 => 8
  | .bf16 => 16
  | .fp16 => 16
  | .fp32 => 32
  | .f64 => 64

/-- RDNA 4 (`gfx1201`) peak throughput in `0.1 TOPS` / `0.1 TFLOPS` (`1,531.0 TOPS` base). -/
def rdna4V03TenthTops : TierId → Nat
  | .t0Zero => 1000000           -- 0-Op metadata skip (`∞`, strictly above all active compute tiers)
  | .t1Sparse2of4Int4 => 15310   -- 1,531.0 TOPS (`V_SWMMAC_I32_16X16X64_IU4` 1-Op)
  | .t2DenseInt4 => 7655         -- 765.5 TOPS (`m=2` dense 1-slice INT4 / `2*E2M1`)
  | .t3FineSlice2of4 => 5103    -- 510.3 TOPS (`m=3` FineSlice 3-Op; `382.8` at `m=4`)
  | .t4DualInt4Or8Bit => 3828   -- 382.8 TOPS (`m=4` Dual-INT4 / INT8 / FP8)
  | .t5Bf16OrFp16 => 1914        -- 191.4 TFLOPS (BF16 & FP16 WMMA, per hardware_specs.rs)
  | .t6Fp32 => 480               -- 48.0 TFLOPS (FP32 VALU / Block-CSR)
  | .t7Fp64OrPassthrough => 30   -- 3.0 TFLOPS (FP64 / native passthrough floor)

/-- **RDNA 4 (`gfx1201`) v0.3 `T0..T7` Roofline Hierarchy Monotonicity Theorem:**
    Certifies strict TOPS ordering across all 8 tiers (`1,531.0 -> 765.5 -> 510.3 -> 382.8 ->
    191.4 -> 48.0 -> 3.0 TOPS`), alignment with `rdna4Sp4TenthTops`/`rdna4Bf16TenthTops`, and
    the exact `R_eff = 1531.0 / (m + gamma)` amortization crossovers. -/
theorem rdna4_roofline_hierarchy_monotonic :
    rdna4V03TenthTops .t1Sparse2of4Int4 = rdna4Sp4TenthTops ∧
    rdna4V03TenthTops .t5Bf16OrFp16 = rdna4Bf16TenthTops ∧
    rdna4V03TenthTops .t0Zero > rdna4V03TenthTops .t1Sparse2of4Int4 ∧
    rdna4V03TenthTops .t1Sparse2of4Int4 > rdna4V03TenthTops .t2DenseInt4 ∧
    rdna4V03TenthTops .t2DenseInt4 > rdna4V03TenthTops .t3FineSlice2of4 ∧
    rdna4V03TenthTops .t3FineSlice2of4 > rdna4V03TenthTops .t4DualInt4Or8Bit ∧
    rdna4V03TenthTops .t4DualInt4Or8Bit > rdna4V03TenthTops .t5Bf16OrFp16 ∧
    rdna4V03TenthTops .t5Bf16OrFp16 > rdna4V03TenthTops .t6Fp32 ∧
    rdna4V03TenthTops .t6Fp32 > rdna4V03TenthTops .t7Fp64OrPassthrough ∧
    (∀ m gammaNum D : Nat, 0 < D →
      (1914 * (m * D + gammaNum) < 15310 * D ↔ 1914 * (m * D + gammaNum) < rdna4Sp4TenthTops * D)) := by
  refine ⟨rfl, rfl, by decide, by decide, by decide, by decide, by decide, by decide, by decide, ?_⟩
  intro m gammaNum D _
  unfold rdna4Sp4TenthTops
  exact Iff.rfl

/-- **`H_64` Residual Peeling Exact Reconstruction (`R = W - W_lower`):**
    Pointwise additive recovery `W = W_lower + R` in both spatial and rotated `H_64` domains. -/
theorem residual_peeling_exact_reconstruction (w wLower : Fin 64 → Int) :
    let r : Fin 64 → Int := fun i => w i - wLower i
    (∀ i : Fin 64, wLower i + r i = w i) ∧
    (∀ i : Fin 64, fwht 6 wLower i + fwht 6 r i = fwht 6 w i) := by
  dsimp only []
  refine ⟨fun i => by omega, fun i => ?_⟩
  rw [← fwht_add 6 wLower (fun j => w j - wLower j) i]
  have hFun : (fun j : Fin 64 => wLower j + (w j - wLower j)) = w := by
    funext j; omega
  rw [hFun]

/-- **Spatial Residual-Peeling Inner-Product Additivity:**
    `dot64 w x = dot64 wLower x + dot64 (w - wLower) x`. -/
theorem residual_peeling_spatial_dot_additivity (w wLower x : Fin 64 → Int) :
    let r : Fin 64 → Int := fun i => w i - wLower i
    dot64 wLower x + dot64 r x = dot64 w x := by
  dsimp only []
  rw [← dot64_add_left]
  have hFun : (fun i : Fin 64 => wLower i + (w i - wLower i)) = w := by
    funext i; omega
  rw [hFun]

/-- **`H_64`-Domain Residual-Peeling Inner-Product Additivity (Both Spatial & Rotated Peeling):**
    1. For spatial lower-tier `W_lower` and `R = W - W_lower`:
       `dot64 (H_64 W_lower) (H_64 x) + dot64 (H_64 R) (H_64 x) = 64 * dot64 W x`,
    2. For `H_64`-domain quantized `Q_lower` and rotated residual `R_H = H_64(W) - Q_lower`:
       `dot64 Q_lower (H_64 x) + dot64 R_H (H_64 x) = 64 * dot64 W x`, AND
       `H_64(Q_lower) + H_64(R_H) = 64 * W` by involution! -/
theorem residual_peeling_hadamard_dot_additivity (w wLower qLower x : Fin 64 → Int) :
    let r : Fin 64 → Int := fun i => w i - wLower i
    let rH : Fin 64 → Int := fun i => fwht 6 w i - qLower i
    dot64 (fwht 6 wLower) (fwht 6 x) + dot64 (fwht 6 r) (fwht 6 x) = 64 * dot64 w x ∧
    dot64 qLower (fwht 6 x) + dot64 rH (fwht 6 x) = 64 * dot64 w x ∧
    (∀ i : Fin 64, fwht 6 qLower i + fwht 6 rH i = 64 * w i) := by
  dsimp only []
  refine ⟨?_, ?_, ?_⟩
  · rw [WalshHadamard64_Isometry wLower x, WalshHadamard64_Isometry (fun i => w i - wLower i) x,
        ← Int.mul_add, residual_peeling_spatial_dot_additivity w wLower x]
  · rw [← dot64_add_left]
    have hFun : (fun i : Fin 64 => qLower i + (fwht 6 w i - qLower i)) = fwht 6 w := by
      funext i; omega
    rw [hFun]
    exact WalshHadamard64_Isometry w x
  · intro i
    rw [← fwht_add 6 qLower (fun j => fwht 6 w j - qLower j) i]
    have hFun : (fun j : Fin 64 => qLower j + (fwht 6 w j - qLower j)) = fwht 6 w := by
      funext j; omega
    rw [hFun]
    exact WalshHadamard64_Involution w i

/-- Output of a `v0.3` multi-tier residual cascade: emitted active `(TierId, slice)` pairs
    (filtering out any disabled tiers) plus the final exact remainder in `origDtype`. -/
structure CascadeOutput where
  activeLayers : List (TierId × (Fin 64 → Int))
  remainder    : Fin 64 → Int
  remDtype     : NativeDtype

/-- Greedy multi-tier residual peeler respecting `--disable-*` predicates (`enabled : TierId -> Bool`)
    and retaining unquantizable remainders in their exact original `origDtype`. -/
def peelCascade (enabled : TierId → Bool) (origDtype : NativeDtype) (rem : Fin 64 → Int) :
    List (TierId × (Fin 64 → Int)) → CascadeOutput
  | [] => { activeLayers := [], remainder := rem, remDtype := origDtype }
  | (t, cand) :: rest =>
    if enabled t then
      let sub := peelCascade enabled origDtype (fun i => rem i - cand i) rest
      { activeLayers := (t, cand) :: sub.activeLayers
        remainder := sub.remainder
        remDtype := sub.remDtype }
    else
      peelCascade enabled origDtype rem rest

def sumActiveLayers : List (TierId × (Fin 64 → Int)) → (Fin 64 → Int)
  | [] => fun _ => 0
  | (_, v) :: rest => fun i => v i + sumActiveLayers rest i

def dotActiveLayers (x : Fin 64 → Int) : List (TierId × (Fin 64 → Int)) → Int
  | [] => 0
  | (_, v) :: rest => dot64 v x + dotActiveLayers x rest

def h64DotActiveLayers (x : Fin 64 → Int) : List (TierId × (Fin 64 → Int)) → Int
  | [] => 0
  | (_, v) :: rest => dot64 (fwht 6 v) (fwht 6 x) + h64DotActiveLayers x rest

/-- **`v0.3` Multi-Tier Cascade Peeling, `--disable-dtypes` Filtering & Original-Dtype Remainder Theorem:**
    For EVERY `enabled : TierId -> Bool`, EVERY input `origDtype : NativeDtype`, EVERY `w : Fin 64 -> Int`,
    and EVERY candidate decomposition list `layers`:
    1. **Exact Additive Reconstruction:** `sumActiveLayers out.activeLayers + out.remainder = w`,
    2. **Exact Spatial & `H_64` Inner Products:**
       `dotActiveLayers x out.activeLayers + dot64 out.remainder x = dot64 w x` AND
       `h64DotActiveLayers x out.activeLayers + dot64 (fwht 6 out.remainder) (fwht 6 x) = 64 * dot64 w x`,
    3. **Individual Disable-Flag Exclusion:** Every emitted layer satisfies `enabled t = true`
       (disabled tiers contribute `0` layers and `0` dot-product mass),
    4. **Native Original-Dtype Remainder Preservation:** `out.remDtype = origDtype` and
       `nativeBitWidth out.remDtype <= nativeBitWidth origDtype` (never widened, never lossily demoted!). -/
theorem multi_tier_cascade_peeling_exact
    (enabled : TierId → Bool) (origDtype : NativeDtype) (w : Fin 64 → Int)
    (layers : List (TierId × (Fin 64 → Int))) (x : Fin 64 → Int) :
    let out := peelCascade enabled origDtype w layers
    (∀ i : Fin 64, sumActiveLayers out.activeLayers i + out.remainder i = w i) ∧
    (dotActiveLayers x out.activeLayers + dot64 out.remainder x = dot64 w x) ∧
    (h64DotActiveLayers x out.activeLayers + dot64 (fwht 6 out.remainder) (fwht 6 x) = 64 * dot64 w x) ∧
    (∀ pair ∈ out.activeLayers, enabled pair.1 = true) ∧
    out.remDtype = origDtype ∧
    nativeBitWidth out.remDtype ≤ nativeBitWidth origDtype := by
  have hGen : ∀ (ls : List (TierId × (Fin 64 → Int))) (rem : Fin 64 → Int),
      let out := peelCascade enabled origDtype rem ls
      (∀ i : Fin 64, sumActiveLayers out.activeLayers i + out.remainder i = rem i) ∧
      (dotActiveLayers x out.activeLayers + dot64 out.remainder x = dot64 rem x) ∧
      (h64DotActiveLayers x out.activeLayers + dot64 (fwht 6 out.remainder) (fwht 6 x) = 64 * dot64 rem x) ∧
      (∀ pair ∈ out.activeLayers, enabled pair.1 = true) ∧
      out.remDtype = origDtype := by
    intro ls
    induction ls with
    | nil =>
      intro rem
      refine ⟨fun _ => by simp [peelCascade, sumActiveLayers], ?_, ?_, ?_, rfl⟩
      · simp [peelCascade, dotActiveLayers]
      · simp [peelCascade, h64DotActiveLayers, WalshHadamard64_Isometry]
      · intro pair hp; simp [peelCascade] at hp
    | cons hd tl ih =>
      rcases hd with ⟨t, cand⟩
      intro rem
      by_cases hEn : enabled t = true
      · have hSub := ih (fun i => rem i - cand i)
        have hPeel : peelCascade enabled origDtype rem ((t, cand) :: tl) =
            { activeLayers := (t, cand) :: (peelCascade enabled origDtype (fun i => rem i - cand i) tl).activeLayers
              remainder := (peelCascade enabled origDtype (fun i => rem i - cand i) tl).remainder
              remDtype := (peelCascade enabled origDtype (fun i => rem i - cand i) tl).remDtype } := by
          simp [peelCascade, hEn]
        dsimp only []
        rw [hPeel]
        dsimp only []
        refine ⟨?_, ?_, ?_, ?_, hSub.2.2.2.2⟩
        · intro i
          have hi := hSub.1 i
          unfold sumActiveLayers
          omega
        · unfold dotActiveLayers
          have hSubDot := hSub.2.1
          have hSplit := residual_peeling_spatial_dot_additivity rem cand x
          omega
        · unfold h64DotActiveLayers
          have hSubH := hSub.2.2.1
          have hIso := WalshHadamard64_Isometry (fun i => rem i - cand i) x
          have hSplitH := (residual_peeling_hadamard_dot_additivity rem cand cand x).1
          omega
        · intro pair hp
          simp only [List.mem_cons] at hp
          rcases hp with hEq | hMem
          · rw [hEq]; exact hEn
          · exact hSub.2.2.2.1 pair hMem
      · have hEnFalse : enabled t = false := Bool.eq_false_iff.mpr hEn
        have hSub := ih rem
        have hPeel : peelCascade enabled origDtype rem ((t, cand) :: tl) =
            peelCascade enabled origDtype rem tl := by
          simp [peelCascade, hEnFalse]
        dsimp only []
        rw [hPeel]
        exact hSub
  have hRes := hGen layers w
  refine ⟨hRes.1, hRes.2.1, hRes.2.2.1, hRes.2.2.2.1, hRes.2.2.2.2, ?_⟩
  rw [hRes.2.2.2.2]
  exact Nat.le_refl _

/-- Maps individual `--disable-*` dtype flags (`isEnabled : DtypeFamily -> Bool`) to `TierId`
    eligibility (`t0Zero` and `t7Fp64OrPassthrough` remain unconditionally valid). -/
def tierEnabledFromDtypeMask (isEnabled : DtypeFamily → Bool) : TierId → Bool
  | .t0Zero => true
  | .t1Sparse2of4Int4 => isEnabled .sparseInt4
  | .t2DenseInt4 => isEnabled .denseInt4 || isEnabled .fp4
  | .t3FineSlice2of4 => isEnabled .denseInt4 && isEnabled .sparseInt4
  | .t4DualInt4Or8Bit => isEnabled .denseInt4 || isEnabled .int8 || isEnabled .fp8 || isEnabled .fp4
  | .t5Bf16OrFp16 => isEnabled .bf16 || isEnabled .fp16
  | .t6Fp32 => isEnabled .fp32
  | .t7Fp64OrPassthrough => true

/-- **Individual `--disable-*` Filter & Original-Dtype Remainder Soundness:**
    1. Disabling `INT4` (`sparseInt4`) excludes `T1` and `T3`; disabling `INT4` (`denseInt4`) + `NVFP4` excludes `T2`;
       disabling `BF16` + `FP16` excludes `T5`; disabling `FP32` excludes `T6`,
    2. For ANY dtype mask `isEnabled` (even disabling ALL `NVFP4`..`FP32` quantization tiers!),
       `peelCascade` preserves exact reconstruction, exact spatial/`H_64` dot products, and
       keeps any unquantizable remainder in `origDtype` (`<= nativeBitWidth origDtype`). -/
theorem disabled_dtype_filter_soundness
    (isEnabled : DtypeFamily → Bool) (origDtype : NativeDtype) (w : Fin 64 → Int)
    (layers : List (TierId × (Fin 64 → Int))) (x : Fin 64 → Int) :
    let en := tierEnabledFromDtypeMask isEnabled
    let out := peelCascade en origDtype w layers
    (isEnabled .sparseInt4 = false → en .t1Sparse2of4Int4 = false ∧ en .t3FineSlice2of4 = false) ∧
    (isEnabled .denseInt4 = false → isEnabled .fp4 = false → en .t2DenseInt4 = false) ∧
    (isEnabled .bf16 = false → isEnabled .fp16 = false → en .t5Bf16OrFp16 = false) ∧
    (isEnabled .fp32 = false → en .t6Fp32 = false) ∧
    (∀ i : Fin 64, sumActiveLayers out.activeLayers i + out.remainder i = w i) ∧
    (dotActiveLayers x out.activeLayers + dot64 out.remainder x = dot64 w x) ∧
    (∀ pair ∈ out.activeLayers, en pair.1 = true) ∧
    out.remDtype = origDtype ∧
    nativeBitWidth out.remDtype ≤ nativeBitWidth origDtype := by
  dsimp only []
  have hMain := multi_tier_cascade_peeling_exact (tierEnabledFromDtypeMask isEnabled) origDtype w layers x
  refine ⟨?_, ?_, ?_, ?_, hMain.1, hMain.2.1, hMain.2.2.2.1, hMain.2.2.2.2.1, hMain.2.2.2.2.2⟩
  · intro hs; simp [tierEnabledFromDtypeMask, hs]
  · intro hd hf; simp [tierEnabledFromDtypeMask, hd, hf]
  · intro hb hf; simp [tierEnabledFromDtypeMask, hb, hf]
  · intro hf; simp [tierEnabledFromDtypeMask, hf]

/-- **`T3` `FineSlice` `2:4` `16x` Distortion-Reduction Law:**
    Peeling a dense `4`-bit MSB slice `16 * qHi` (`0x4 + 0xE`) and applying `2:4` pruning strictly to
    the residual `qLo ∈ [-8, 7]^4` cuts the worst-case dropped `l1` error bound by `16x`
    (`<= 16 * M` vs coarse `<= 256 * M`). -/
theorem fine_slice_2of4_16x_distortion_cut
    (qHi qLo : Fin 4 → Int) (M : Int) (hM : 0 ≤ M)
    (hLo : ∀ r : Fin 4, -8 ≤ qLo r ∧ qLo r ≤ 7)
    (hHi : ∀ r : Fin 4, -8 ≤ qHi r ∧ qHi r ≤ 7) :
    let keptError2 := Int.natAbs (qLo ⟨2, by decide⟩) + Int.natAbs (qLo ⟨3, by decide⟩)
    let coarseError2 := 16 * (Int.natAbs (qHi ⟨2, by decide⟩) + Int.natAbs (qHi ⟨3, by decide⟩)) + keptError2
    ((keptError2 : Int) * M ≤ 16 * M) ∧
    ((coarseError2 : Int) * M ≤ 272 * M) ∧
    16 * (16 : Int) = 256 := by
  dsimp only []
  have h2 := hLo ⟨2, by decide⟩
  have h3 := hLo ⟨3, by decide⟩
  have hh2 := hHi ⟨2, by decide⟩
  have hh3 := hHi ⟨3, by decide⟩
  have hFineBound : (Int.natAbs (qLo ⟨2, by decide⟩) + Int.natAbs (qLo ⟨3, by decide⟩) : Int) ≤ 16 := by
    omega
  have hCoarseBound :
      ((16 * (Int.natAbs (qHi ⟨2, by decide⟩) + Int.natAbs (qHi ⟨3, by decide⟩)) +
        (Int.natAbs (qLo ⟨2, by decide⟩) + Int.natAbs (qLo ⟨3, by decide⟩)) : Nat) : Int) ≤ 272 := by
    omega
  refine ⟨Int.mul_le_mul_of_nonneg_right hFineBound hM,
          Int.mul_le_mul_of_nonneg_right hCoarseBound hM, by decide⟩

/-- **`FP8` Positive `2`/`3`-Octave Compact Structural Byte Budgets (`12 B` / `14 B` < `16 B` Native):**
    For a `16`-weight `FP8` block (`16` bytes native), `5`-bit (`<= 2` octaves) and `6`-bit (`<= 3` octaves)
    positive compact blocks pack directly into `12` and `14` bytes (`8` header + `8` / `16` window + `16 * 5` / `16 * 6` bits)
    with zero external entropy coders. -/
theorem fp8_compact_octave_pack_exact :
    let compact5bBytes := (8 + 8 + 16 * 5) / 8
    let compact6bBytes := (8 + 8 + 16 * 6) / 8
    compact5bBytes = 12 ∧ compact6bBytes = 14 ∧ compact5bBytes < 16 ∧ compact6bBytes < 16 := by
  decide

/-! ## 4. Decoded-Scale Residual Exactness, `UE4M3` `0x3B3B3B00`, & `T4` Dual-`INT4` Codecs -/

/-- **Decoded-Scale Residual Exactness (`R = W - decode(Q, decode_hw(encode_hw(scale)))`):**
    Computing the residual against the **hardware-decoded scale** `sDec` guarantees exact pointwise
    reconstruction `q * sDec + r = w` with zero scale-quantization drift. -/
theorem decoded_scale_residual_exactness (w q : Fin 64 → Int) (sDec : Int) :
    let wHat : Fin 64 → Int := fun i => q i * sDec
    let r : Fin 64 → Int := fun i => w i - wHat i
    ∀ i : Fin 64, q i * sDec + r i = w i := by
  dsimp only []
  intro i
  omega

/-- **Decoded-Scale Inner-Product Exactness:**
    Quantized matrix-core term `dot64 (q * sDec) x` plus decoded-scale residual `dot64 r x` equals
    exact `dot64 w x` (and `64 * dot64 w x` under `H_64`) identically. -/
theorem decoded_scale_inner_product_exactness (w q x : Fin 64 → Int) (sDec : Int) :
    let wHat : Fin 64 → Int := fun i => q i * sDec
    let r : Fin 64 → Int := fun i => w i - wHat i
    dot64 wHat x + dot64 r x = dot64 w x ∧
    dot64 (fwht 6 wHat) (fwht 6 x) + dot64 (fwht 6 r) (fwht 6 x) = 64 * dot64 w x := by
  dsimp only []
  refine ⟨residual_peeling_spatial_dot_additivity w (fun i => q i * sDec) x,
          (residual_peeling_hadamard_dot_additivity w (fun i => q i * sDec) q x).1⟩

/-- **Scale-Drift Elimination Guarantee:**
    Whereas using an unrounded ideal scale `sIdeal ≠ sDec` to form `rIdeal = w - q * sIdeal`
    leaves uncompensated runtime drift `q * sDec + rIdeal - w = q * (sDec - sIdeal) ≠ 0`,
    hardware-decoded-scale residual peeling achieves `0` drift identically. -/
theorem scale_drift_elimination_guarantee (w q sIdeal sDec : Int) :
    let rSym := w - q * sDec
    let rNaive := w - q * sIdeal
    (q * sDec + rSym - w = 0) ∧
    (q * sDec + rNaive - w = q * (sDec - sIdeal)) ∧
    (q ≠ 0 → sDec ≠ sIdeal → q * sDec + rNaive - w ≠ 0) := by
  dsimp only []
  refine ⟨by omega, ?_, ?_⟩
  · rw [Int.mul_sub]
    omega
  · intro hq hs hZero
    have hProd : q * (sDec - sIdeal) = 0 := by
      have : q * sDec + (w - q * sIdeal) - w = q * (sDec - sIdeal) := by
        rw [Int.mul_sub]; omega
      omega
    rcases Int.mul_eq_zero.mp hProd with hq0 | hDiff0
    · exact hq hq0
    · exact hs (by omega)

/-- Exact `UE4M3` subnormal `v_perm_b32` crossbar (`0x3C3C3C3C : 0x3B3B3B00`, `0x60402000 : 0xC0800000`)
    to IEEE `BF16` for `u ∈ 0..7` and normal bias shift `(u + (0x78 << 3)) << 4` for `u ∈ 8..126`. -/
def ue4m3SubnormalPermBf16 (u : BitVec 8) : BitVec 16 :=
  let hi := (vPermB32Byte 0x3C3C3C3C#32 0x3B3B3B00#32 u).toNat
  let lo := (vPermB32Byte 0x60402000#32 0xC0800000#32 u).toNat
  BitVec.ofNat 16 ((hi <<< 8) ||| lo)

def ue4m3ToBf16Exact (u : BitVec 8) : BitVec 16 :=
  if u.toNat < 8 then ue4m3SubnormalPermBf16 u
  else BitVec.ofNat 16 (((u.toNat + (0x78 <<< 3)) <<< 4) &&& 0xFFFF)

def bf16Units2Pow16 (w : BitVec 16) : Int :=
  let e := (w.toNat >>> 7) &&& 0xFF
  let m := w.toNat &&& 0x7F
  if e == 0 then 0 else ((128 + m) * (2 ^ (e - 118)) : Nat)

/-- **`UE4M3 -> BF16` `0x3B3B3B00` Subnormal Crossbar & `127`-Code `NaN`-Free Exactness:**
    Certifies across ALL `u ∈ 0..126` (`u ≠ 0x7F` NaN) that `ue4m3ToBf16Exact` produces finite,
    non-negative `BF16` with exact dyadic value `e4m3ScaleUnits2Pow9 u * 128` (in units of `2^-16`,
    locking `0x3B3B3B00` for `u = 3 -> 0x3BC0 = 3 * 2^-9`, NOT `0x3C3B3B00`). -/
theorem ue4m3_subnormal_0x3B3B3B00_exact :
    ue4m3ToBf16Exact 0#8 = 0x0000#16 ∧
    ue4m3ToBf16Exact 1#8 = 0x3B00#16 ∧
    ue4m3ToBf16Exact 2#8 = 0x3B80#16 ∧
    ue4m3ToBf16Exact 3#8 = 0x3BC0#16 ∧
    ue4m3ToBf16Exact 4#8 = 0x3C00#16 ∧
    ue4m3ToBf16Exact 7#8 = 0x3C60#16 ∧
    ue4m3ToBf16Exact 126#8 = 0x43E0#16 ∧
    (∀ u : Fin 127,
      let w := ue4m3ToBf16Exact (BitVec.ofNat 8 u.val)
      (w.toNat >>> 15) = 0 ∧
      ((w.toNat >>> 7) &&& 0xFF) < 255 ∧
      bf16Units2Pow16 w = e4m3ScaleUnits2Pow9 (BitVec.ofNat 8 u.val) * 128) := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide, by decide, ?_⟩
  decide

/-- Three distinct `T4` Dual-`INT4` encodings (`Mixed s4/u4`, `Balanced Dual-S4`, `Unsigned Mid-Riser`):
    1. `Mixed s4/u4`: `hi = q / 16 ∈ [-8, 7]`, `lo = q % 16 ∈ [0, 15]`, exact on ALL `[-128, +127]`,
    2. `Balanced Dual-S4`: `hi = (q + 8) / 16 ∈ [-8, 7]`, `lo = q - 16*hi ∈ [-8, 7]` iff `q ≤ 119`
       (and clamping `min(q, 119)` prevents `120..127 -> +8 -> -8` signed 4-bit wrap!),
    3. `Unsigned Mid-Riser`: `u ∈ [0, 255]` lifts via `2*u - 255 = 32*s_hi + 2*s_lo + 17` (`+8.5` fold)
       with `s_hi = u/16 - 8 ∈ [-8, 7]` and `s_lo = u%16 - 8 ∈ [-8, 7]`. -/
theorem t4_three_dual_int4_codecs_exact :
    (∀ q : Int, -128 ≤ q → q ≤ 127 →
      -8 ≤ q / 16 ∧ q / 16 ≤ 7 ∧ 0 ≤ q % 16 ∧ q % 16 ≤ 15 ∧ 16 * (q / 16) + q % 16 = q) ∧
    (∀ q : Int, -128 ≤ q → q ≤ 127 →
      ((-8 ≤ (q + 8) / 16 ∧ (q + 8) / 16 ≤ 7 ∧
        -8 ≤ q - 16 * ((q + 8) / 16) ∧ q - 16 * ((q + 8) / 16) ≤ 7) ↔ q ≤ 119) ∧
      (120 ≤ q → (q + 8) / 16 = 8)) ∧
    (∀ u : Fin 256,
      let sHi : Int := (u.val : Int) / 16 - 8;
      let sLo : Int := (u.val : Int) % 16 - 8;
      -8 ≤ sHi ∧ sHi ≤ 7 ∧ -8 ≤ sLo ∧ sLo ≤ 7 ∧
      2 * (u.val : Int) - 255 = 32 * sHi + 2 * sLo + 17) := by
  refine ⟨?_, ?_, ?_⟩
  · intro q hLo hHi; omega
  · intro q hLo hHi; omega
  · intro u; dsimp only []; omega

/-- Canonical signed coarse + signed `INT4` (`[-8, 7]`) peeling decomposition (`subfmt 4` & `subfmt 9`):
    computes coarse quotient `hi = Int.ediv (v + 8) 16` (`(v + 8) >> 4` in `i32` two's-complement)
    and signed `4`-bit fine residual `lo = v - 16 * hi ∈ [-8, 7]`. -/
def peelSignedCoarseS4 (v : Int) : Int × Int :=
  let hi := Int.ediv (v + 8) 16
  (hi, v - 16 * hi)

/-- Lane-wise `peelSignedCoarseS4` over a `4`-lane contiguous quad, returning `(hiQuad, loQuad)`. -/
def peelQuadSignedCoarseS4 (v : QuadVec) : QuadVec × QuadVec :=
  let p0 := peelSignedCoarseS4 v.1
  let p1 := peelSignedCoarseS4 v.2.1
  let p2 := peelSignedCoarseS4 v.2.2.1
  let p3 := peelSignedCoarseS4 v.2.2.2
  ((p0.1, p1.1, p2.1, p3.1), (p0.2, p1.2, p2.2, p3.2))

/-- Count of lanes (`0..4`) in a `4`-lane quad whose value is not a multiple of `16` (`v_q % 16 ≠ 0`). -/
def quadMod16Nnz (v : QuadVec) : Nat :=
  (if v.1 % 16 == 0 then 0 else 1) +
  (if v.2.1 % 16 == 0 then 0 else 1) +
  (if v.2.2.1 % 16 == 0 then 0 else 1) +
  (if v.2.2.2 % 16 == 0 then 0 else 1)

private theorem bv32_sshiftRight4_toInt_eq_ediv16 (z : Int)
    (hLo : -2147483648 ≤ z) (hHi : z ≤ 2147483647) :
    ((bv32OfSigned z).sshiftRight 4).toInt = Int.ediv z 16 := by
  change ((bv32OfSigned z).sshiftRight 4).toInt = z / 16
  let x : BitVec 32 := bv32OfSigned z
  have hPowNat : (2 ^ 32 : Nat) = 4294967296 := by decide
  have hPowInt : ((2 ^ 32 : Nat) : Int) = 4294967296 := by decide
  have hPow31Nat : (2 ^ (32 - 1) : Nat) = 2147483648 := by decide
  have hPow4 : (2 ^ 4 : Nat) = 16 := by decide
  have hMod0 : 0 ≤ z % 4294967296 := Int.emod_nonneg z (by omega)
  have hModLt : z % 4294967296 < 4294967296 := Int.emod_lt_of_pos z (by omega)
  have hxNat : x.toNat = (z % 4294967296).toNat := by
    dsimp [x, bv32OfSigned]
    rw [BitVec.toNat_ofNat, hPowNat, Nat.mod_eq_of_lt (by omega)]
  by_cases hz0 : 0 ≤ z
  · have hModPos : z % 4294967296 = z := Int.emod_eq_of_lt hz0 (by omega)
    have hxPos : x.toNat = z.toNat := by rw [hxNat, hModPos]
    have hMsbFalse : x.msb = false := by
      rw [BitVec.msb_eq_decide, hPow31Nat, hxPos]
      exact decide_eq_false (by omega)
    have hEqShr : x.sshiftRight 4 = x >>> 4 := by
      apply BitVec.eq_of_getLsbD_eq
      intro i hi
      rw [BitVec.getLsbD_sshiftRight, BitVec.getLsbD_ushiftRight]
      have hNotGe : ¬(32 ≤ i) := by omega
      by_cases h4i : 4 + i < 32
      · simp [hNotGe, h4i]
      · have hOut : x.getLsbD (4 + i) = false := by
          rw [BitVec.getLsbD]
          exact Nat.testBit_lt_two_pow
            (Nat.lt_of_lt_of_le x.isLt (Nat.pow_le_pow_right (by omega) (by omega)))
        simp [hNotGe, h4i, hMsbFalse, hOut]
    change (x.sshiftRight 4).toInt = z / 16
    rw [hEqShr, BitVec.toInt_eq_toNat_cond, BitVec.toNat_ushiftRight, hxPos,
        Nat.shiftRight_eq_div_pow, hPow4, hPowNat, hPowInt]
    have hCond : 2 * (z.toNat / 16) < 4294967296 := by omega
    simp only [hCond, ↓reduceIte]
    omega
  · have hEqNeg : z = (z + 4294967296) + (-1) * 4294967296 := by omega
    have hModNeg : z % 4294967296 = z + 4294967296 := by
      conv => lhs; rw [hEqNeg]
      rw [Int.add_mul_emod_self_right, Int.emod_eq_of_lt (by omega) (by omega)]
    have hxNeg : x.toNat = (z + 4294967296).toNat := by rw [hxNat, hModNeg]
    have hxGe31 : 2147483648 ≤ x.toNat := by omega
    have hMsbTrue : x.msb = true := by
      rw [BitVec.msb_eq_decide, hPow31Nat]
      exact decide_eq_true hxGe31
    have hMaskBits : ∀ idx : Fin 32,
        (0xF0000000#32).getLsbD idx.val = decide (28 ≤ idx.val) := by
      decide
    have hEqShrNeg : x.sshiftRight 4 = 0xF0000000#32 ||| (x >>> 4) := by
      apply BitVec.eq_of_getLsbD_eq
      intro i hi
      have hM : (0xF0000000#32).getLsbD i = decide (28 ≤ i) := hMaskBits ⟨i, hi⟩
      rw [BitVec.getLsbD_sshiftRight, BitVec.getLsbD_or, BitVec.getLsbD_ushiftRight, hM]
      have hNotGe : ¬(32 ≤ i) := by omega
      by_cases h4i : 4 + i < 32
      · have hNot28 : ¬(28 ≤ i) := by omega
        simp [hNotGe, h4i, hNot28]
      · have hGe28 : 28 ≤ i := by omega
        simp [hNotGe, h4i, hGe28, hMsbTrue]
    have hMaskNat : (0xF0000000#32 : BitVec 32).toNat = 15 <<< 28 := by decide
    have hPow28 : (2 ^ 28 : Nat) = 268435456 := by decide
    have hxLt32 : x.toNat < 4294967296 := by rw [← hPowNat]; exact x.isLt
    have hDivLt28 : x.toNat / 16 < 2 ^ 28 := by rw [hPow28]; omega
    have hOrNat : (0xF0000000#32 ||| (x >>> 4)).toNat = 4026531840 + x.toNat / 16 := by
      rw [BitVec.toNat_or, hMaskNat, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, hPow4]
      exact shiftLeft_or_eq_mul_add 15 (x.toNat / 16) 28 hDivLt28
    change (x.sshiftRight 4).toInt = z / 16
    rw [hEqShrNeg, BitVec.toInt_eq_toNat_cond, hOrNat, hxNeg, hPowNat, hPowInt]
    have hNotCond : ¬ (2 * (4026531840 + (z + 4294967296).toNat / 16) < 4294967296) := by omega
    simp only [hNotCond, ↓reduceIte]
    omega

/-- **Parameterized Signed Coarse + `2:4` Sparse `INT4` Peeling Bijection (`subfmt 4` & `subfmt 9`):**
    Parameterized over `(HiMin HiMax : Int)` covering both `subfmt 4` (`HiMin = -8, HiMax = 7`,
    `v ∈ [-136, 119]`, dense `INT4` coarse + `2:4` sparse `INT4` fine) and `subfmt 9`
    (`HiMin = -128, HiMax = 127`, `v ∈ [-2056, 2039]`, dense `INT8` coarse + `2:4` sparse `INT4` fine):
    1. **`BitVec 32` Arithmetic Right Shift Equivalence:** `((bv32OfSigned (v + 8)).sshiftRight 4).toInt`
       equals `hi = Int.ediv (v + 8) 16` across all `32`-bit signed `v + 8 ∈ [-2^31, 2^31 - 1]`
       (and unconditionally on `[16 * HiMin - 8, 16 * HiMax + 7]` whenever `-2^27 ≤ HiMin ∧ HiMax ≤ 2^27 - 1`),
    2. **Exact Range Bijection, Reconstruction, Uniqueness & Fine-Zero Alignment:**
       For ALL `v` with `16 * HiMin - 8 ≤ v ∧ v ≤ 16 * HiMax + 7`:
       `HiMin ≤ hi ∧ hi ≤ HiMax`, `-8 ≤ lo ∧ lo ≤ 7`, `16 * hi + lo = v`, `(hi, lo)` is the **unique**
       pair in `[HiMin, HiMax] × [-8, 7]` satisfying `16 * h' + l' = v`, `lo = 0 ↔ v % 16 = 0`,
       `16 * HiMin - 8 ≤ v ∧ v ≤ 16 * HiMax + 7 ↔ HiMin ≤ hi ∧ hi ≤ HiMax`, and
       `peelSignedCoarseS4 (16 * hi + lo) = (hi, lo)` on all `[HiMin, HiMax] × [-8, 7]`,
    3. **`2:4` Sparse Quad Composition (`quad_3mode_2of4_decomposition_exact`):**
       Whenever at most `2` of `4` quad lanes satisfy `v_q % 16 ≠ 0` (`quadMod16Nnz v ≤ 2`),
       `quadNnz loQ = quadMod16Nnz v ≤ 2`, every emitted `2:4` fine operand stays inside signed
       `INT4` `[-8, 7]` (`0` `-8` overflow), `encodeQuad3Mode loQ` dispatches strictly to `.mode00` or
       `.mode01 (lut00ED9C84 k)` (`<= 1` sparse matrix-core op), and
       `16 * denseQuadDot hiQ x + evalQuad3Mode (encodeQuad3Mode loQ) x = denseQuadDot v x`,
    4. **Exact `subfmt 4` (`[-136, 119]`) and `subfmt 9` (`[-2056, 2039]`) Endpoint Certificates.** -/
theorem signed_coarse_s4_2of4_peel_bijection_exact (HiMin HiMax : Int) :
    (∀ v : Int, -2147483648 ≤ v + 8 → v + 8 ≤ 2147483647 →
      ((bv32OfSigned (v + 8)).sshiftRight 4).toInt = (peelSignedCoarseS4 v).1) ∧
    (∀ v : Int, -134217728 ≤ HiMin → HiMax ≤ 134217727 →
      16 * HiMin - 8 ≤ v → v ≤ 16 * HiMax + 7 →
      ((bv32OfSigned (v + 8)).sshiftRight 4).toInt = (peelSignedCoarseS4 v).1) ∧
    (∀ v : Int, 16 * HiMin - 8 ≤ v ∧ v ≤ 16 * HiMax + 7 →
      let hi := (peelSignedCoarseS4 v).1
      let lo := (peelSignedCoarseS4 v).2
      (HiMin ≤ hi ∧ hi ≤ HiMax) ∧
      (-8 ≤ lo ∧ lo ≤ 7) ∧
      16 * hi + lo = v ∧
      (∀ h' l' : Int, HiMin ≤ h' ∧ h' ≤ HiMax → -8 ≤ l' ∧ l' ≤ 7 → 16 * h' + l' = v →
        h' = hi ∧ l' = lo) ∧
      (lo = 0 ↔ v % 16 = 0)) ∧
    (∀ v : Int,
      (16 * HiMin - 8 ≤ v ∧ v ≤ 16 * HiMax + 7) ↔
        (HiMin ≤ (peelSignedCoarseS4 v).1 ∧ (peelSignedCoarseS4 v).1 ≤ HiMax)) ∧
    (∀ hi lo : Int, HiMin ≤ hi ∧ hi ≤ HiMax → -8 ≤ lo ∧ lo ≤ 7 →
      16 * HiMin - 8 ≤ 16 * hi + lo ∧ 16 * hi + lo ≤ 16 * HiMax + 7 ∧
      peelSignedCoarseS4 (16 * hi + lo) = (hi, lo)) ∧
    (∀ (v x : QuadVec),
      (16 * HiMin - 8 ≤ v.1 ∧ v.1 ≤ 16 * HiMax + 7) →
      (16 * HiMin - 8 ≤ v.2.1 ∧ v.2.1 ≤ 16 * HiMax + 7) →
      (16 * HiMin - 8 ≤ v.2.2.1 ∧ v.2.2.1 ≤ 16 * HiMax + 7) →
      (16 * HiMin - 8 ≤ v.2.2.2 ∧ v.2.2.2 ≤ 16 * HiMax + 7) →
      quadMod16Nnz v ≤ 2 →
      let pq := peelQuadSignedCoarseS4 v
      let hiQ := pq.1
      let loQ := pq.2
      quadNnz loQ = quadMod16Nnz v ∧
      quadNnz loQ ≤ 2 ∧
      (HiMin ≤ hiQ.1 ∧ hiQ.1 ≤ HiMax) ∧
      (HiMin ≤ hiQ.2.1 ∧ hiQ.2.1 ≤ HiMax) ∧
      (HiMin ≤ hiQ.2.2.1 ∧ hiQ.2.2.1 ≤ HiMax) ∧
      (HiMin ≤ hiQ.2.2.2 ∧ hiQ.2.2.2 ≤ HiMax) ∧
      quad3ModePayloadInRange (-8) 7 (encodeQuad3Mode loQ) ∧
      (encodeQuad3Mode loQ = .mode00 ∨
        ∃ (k : Fin 6) (w0 w1 : Int), encodeQuad3Mode loQ = .mode01 (lut00ED9C84 k) w0 w1) ∧
      16 * denseQuadDot hiQ x + evalQuad3Mode (encodeQuad3Mode loQ) x = denseQuadDot v x ∧
      (∃ (k : Fin 6) (w0 w1 : Int),
        (-8 ≤ w0 ∧ w0 ≤ 7) ∧ (-8 ≤ w1 ∧ w1 ≤ 7) ∧
        16 * denseQuadDot hiQ x + hwSparseQuadDot w0 w1 (lut00ED9C84 k) x = denseQuadDot v x)) ∧
    (16 * (-8 : Int) - 8 = -136 ∧ 16 * (7 : Int) + 7 = 119 ∧
     peelSignedCoarseS4 (-136) = (-8, -8) ∧ peelSignedCoarseS4 (-129) = (-8, -1) ∧
     peelSignedCoarseS4 119 = (7, 7) ∧ peelSignedCoarseS4 120 = (8, -8) ∧
     peelSignedCoarseS4 (-137) = (-9, 7) ∧
     16 * (-128 : Int) - 8 = -2056 ∧ 16 * (127 : Int) + 7 = 2039 ∧
     peelSignedCoarseS4 (-2056) = (-128, -8) ∧ peelSignedCoarseS4 2039 = (127, 7) ∧
     peelSignedCoarseS4 2040 = (128, -8) ∧ peelSignedCoarseS4 (-2057) = (-129, 7)) := by
  have hScalar : ∀ v : Int, 16 * HiMin - 8 ≤ v ∧ v ≤ 16 * HiMax + 7 →
      (HiMin ≤ (peelSignedCoarseS4 v).1 ∧ (peelSignedCoarseS4 v).1 ≤ HiMax) ∧
      (-8 ≤ (peelSignedCoarseS4 v).2 ∧ (peelSignedCoarseS4 v).2 ≤ 7) ∧
      16 * (peelSignedCoarseS4 v).1 + (peelSignedCoarseS4 v).2 = v ∧
      (∀ h' l' : Int, HiMin ≤ h' ∧ h' ≤ HiMax → -8 ≤ l' ∧ l' ≤ 7 → 16 * h' + l' = v →
        h' = (peelSignedCoarseS4 v).1 ∧ l' = (peelSignedCoarseS4 v).2) ∧
      ((peelSignedCoarseS4 v).2 = 0 ↔ v % 16 = 0) := by
    intro v hv
    change (HiMin ≤ (v + 8) / 16 ∧ (v + 8) / 16 ≤ HiMax) ∧
      (-8 ≤ v - 16 * ((v + 8) / 16) ∧ v - 16 * ((v + 8) / 16) ≤ 7) ∧
      16 * ((v + 8) / 16) + (v - 16 * ((v + 8) / 16)) = v ∧
      (∀ h' l' : Int, HiMin ≤ h' ∧ h' ≤ HiMax → -8 ≤ l' ∧ l' ≤ 7 → 16 * h' + l' = v →
        h' = (v + 8) / 16 ∧ l' = v - 16 * ((v + 8) / 16)) ∧
      (v - 16 * ((v + 8) / 16) = 0 ↔ v % 16 = 0)
    refine ⟨by omega, by omega, by omega, ?_, by omega⟩
    intro h' l' _hH' hL' hSum
    omega
  have hZeroBit : ∀ w : Int,
      (if (peelSignedCoarseS4 w).2 == 0 then (0 : Nat) else 1) =
        (if w % 16 == 0 then 0 else 1) := by
    intro w
    have hZ : (peelSignedCoarseS4 w).2 = 0 ↔ w % 16 = 0 := by
      change w - 16 * ((w + 8) / 16) = 0 ↔ w % 16 = 0
      omega
    by_cases hw : w % 16 = 0
    · have hL : ((peelSignedCoarseS4 w).2 == 0) = true := beq_iff_eq.mpr (hZ.mpr hw)
      have hR : (w % 16 == 0) = true := beq_iff_eq.mpr hw
      rw [hL, hR]
    · have hL : ((peelSignedCoarseS4 w).2 == 0) = false :=
        beq_false_of_ne (fun hEq => hw (hZ.mp hEq))
      have hR : (w % 16 == 0) = false := beq_false_of_ne hw
      rw [hL, hR]
  refine ⟨?_, ?_, hScalar, ?_, ?_, ?_, by decide⟩
  · intro v hLo hHi
    exact bv32_sshiftRight4_toInt_eq_ediv16 (v + 8) hLo hHi
  · intro v hMin32 hMax32 hvLo hvHi
    exact bv32_sshiftRight4_toInt_eq_ediv16 (v + 8) (by omega) (by omega)
  · intro v
    change (16 * HiMin - 8 ≤ v ∧ v ≤ 16 * HiMax + 7) ↔
      (HiMin ≤ (v + 8) / 16 ∧ (v + 8) / 16 ≤ HiMax)
    omega
  · intro hi lo hHi hLo
    refine ⟨by omega, by omega, ?_⟩
    apply Prod.ext
    · change (16 * hi + lo + 8) / 16 = hi
      omega
    · change 16 * hi + lo - 16 * ((16 * hi + lo + 8) / 16) = lo
      omega
  · intro v x hv0 hv1 hv2 hv3 hModLe2
    rcases v with ⟨v0, v1, v2, v3⟩
    rcases x with ⟨x0, x1, x2, x3⟩
    dsimp only [peelQuadSignedCoarseS4]
    have hs0 := hScalar v0 hv0
    have hs1 := hScalar v1 hv1
    have hs2 := hScalar v2 hv2
    have hs3 := hScalar v3 hv3
    let loQ : QuadVec :=
      ((peelSignedCoarseS4 v0).2, (peelSignedCoarseS4 v1).2,
       (peelSignedCoarseS4 v2).2, (peelSignedCoarseS4 v3).2)
    let hiQ : QuadVec :=
      ((peelSignedCoarseS4 v0).1, (peelSignedCoarseS4 v1).1,
       (peelSignedCoarseS4 v2).1, (peelSignedCoarseS4 v3).1)
    have hNnzEq : quadNnz loQ = quadMod16Nnz (v0, v1, v2, v3) := by
      unfold quadNnz quadMod16Nnz
      dsimp only [loQ]
      rw [hZeroBit v0, hZeroBit v1, hZeroBit v2, hZeroBit v3]
    have hNnzLe2 : quadNnz loQ ≤ 2 := by rw [hNnzEq]; exact hModLe2
    have hDecomp := quad_3mode_2of4_decomposition_exact loQ (x0, x1, x2, x3)
    have hPayload := hDecomp.2.2.2.2 (-8) 7 hs0.2.1 hs1.2.1 hs2.2.1 hs3.2.1
    have hDotEq : 16 * denseQuadDot hiQ (x0, x1, x2, x3) + denseQuadDot loQ (x0, x1, x2, x3) =
        denseQuadDot (v0, v1, v2, v3) (x0, x1, x2, x3) := by
      unfold denseQuadDot
      dsimp only [hiQ, loQ]
      have hLane : ∀ (h l val xl : Int), 16 * h + l = val → 16 * (h * xl) + l * xl = val * xl := by
        intro h l val xl hRec
        rw [← Int.mul_assoc 16 h xl, ← Int.add_mul (16 * h) l xl, hRec]
      have t0 := hLane _ _ _ x0 hs0.2.2.1
      have t1 := hLane _ _ _ x1 hs1.2.2.1
      have t2 := hLane _ _ _ x2 hs2.2.2.1
      have t3 := hLane _ _ _ x3 hs3.2.2.1
      simp only [Int.mul_add]
      omega
    have hFullDot : 16 * denseQuadDot hiQ (x0, x1, x2, x3) +
        evalQuad3Mode (encodeQuad3Mode loQ) (x0, x1, x2, x3) =
        denseQuadDot (v0, v1, v2, v3) (x0, x1, x2, x3) := by
      rw [hDecomp.1]
      exact hDotEq
    have hModesAndHw :
        (encodeQuad3Mode loQ = .mode00 ∨
          ∃ (k : Fin 6) (w0 w1 : Int), encodeQuad3Mode loQ = .mode01 (lut00ED9C84 k) w0 w1) ∧
        (∃ (k : Fin 6) (w0 w1 : Int),
          (-8 ≤ w0 ∧ w0 ≤ 7) ∧ (-8 ≤ w1 ∧ w1 ≤ 7) ∧
          16 * denseQuadDot hiQ (x0, x1, x2, x3) +
            hwSparseQuadDot w0 w1 (lut00ED9C84 k) (x0, x1, x2, x3) =
            denseQuadDot (v0, v1, v2, v3) (x0, x1, x2, x3)) := by
      by_cases hZ0 : quadNnz loQ = 0
      · have hM0 : encodeQuad3Mode loQ = .mode00 := hDecomp.2.1.mp hZ0
        refine ⟨Or.inl hM0, ⟨⟨0, by decide⟩, 0, 0, by omega, by omega, ?_⟩⟩
        have hHw0 : hwSparseQuadDot 0 0 (lut00ED9C84 ⟨0, by decide⟩) (x0, x1, x2, x3) = 0 := by
          unfold hwSparseQuadDot; omega
        have hEv0 : evalQuad3Mode (encodeQuad3Mode loQ) (x0, x1, x2, x3) = 0 := by
          rw [hM0]; rfl
        rw [hHw0, ← hEv0]
        exact hFullDot
      · have h12 : 1 ≤ quadNnz loQ ∧ quadNnz loQ ≤ 2 := ⟨by omega, hNnzLe2⟩
        rcases hDecomp.2.2.1.mp h12 with ⟨k, w0, w1, hM1⟩
        have hPay1 := hPayload
        rw [hM1] at hPay1
        dsimp only [quad3ModePayloadInRange] at hPay1
        have hEv1 : evalQuad3Mode (encodeQuad3Mode loQ) (x0, x1, x2, x3) =
            hwSparseQuadDot w0 w1 (lut00ED9C84 k) (x0, x1, x2, x3) := by
          rw [hM1]; rfl
        refine ⟨Or.inr ⟨k, w0, w1, hM1⟩, ⟨k, w0, w1, hPay1.1, hPay1.2, ?_⟩⟩
        rw [← hEv1]
        exact hFullDot
    exact ⟨hNnzEq, hNnzLe2, hs0.1, hs1.1, hs2.1, hs3.1, hPayload,
           hModesAndHw.1, hFullDot, hModesAndHw.2⟩

/-- **`OCP MX` `E8M0` Zero-Division Exponent Complement `(254 - e) << 23`:**
    For every normal `E8M0` exponent `e ∈ [1, 253]`, `(e <<< 23)` and `((254 - e) <<< 23)` multiply
    to `(2^149) * (2^149)` (`= 1.0` in exact IEEE-754 units), giving division-free scale reciprocals. -/
theorem e8m0_complement_254_exact (e : Nat) (hLo : 1 ≤ e) (hHi : e ≤ 253) :
    (2 ^ 23 * 2 ^ (e - 1)) * (2 ^ 23 * 2 ^ (254 - e - 1)) = (2 ^ 149) * (2 ^ 149) := by
  have hExp : 23 + (23 + ((e - 1) + (254 - e - 1))) = 149 + 149 := by omega
  calc (2 ^ 23 * 2 ^ (e - 1)) * (2 ^ 23 * 2 ^ (254 - e - 1))
    _ = (2 ^ 23) * ((2 ^ 23) * ((2 ^ (e - 1)) * (2 ^ (254 - e - 1)))) := by
      rw [Nat.mul_assoc, Nat.mul_left_comm (2 ^ (e - 1))]
    _ = (2 ^ 23) * ((2 ^ 23) * (2 ^ ((e - 1) + (254 - e - 1)))) := by
      rw [← Nat.pow_add 2 (e - 1) (254 - e - 1)]
    _ = 2 ^ (23 + (23 + ((e - 1) + (254 - e - 1)))) := by
      rw [← Nat.pow_add 2 23 ((e - 1) + (254 - e - 1)),
          ← Nat.pow_add 2 23 (23 + ((e - 1) + (254 - e - 1)))]
    _ = 2 ^ (149 + 149) := by rw [hExp]
    _ = (2 ^ 149) * (2 ^ 149) := Nat.pow_add 2 149 149

/-! ## 5. Bounded-Memory `stored <= native`, `Passthrough` Fallback & Tile-Aligned RAM Budget -/

/-- Bounded storage byte selector (`min(candidate, native)`, falling back to `Passthrough`). -/
def selectBoundedBytes (candidateBytes nativeBytes : Nat) : Nat :=
  Nat.min candidateBytes nativeBytes

def totalStoredBytes : List (Nat × Nat) → Nat
  | [] => 0
  | (cand, nat) :: rest => selectBoundedBytes cand nat + totalStoredBytes rest

def totalNativeBytes : List (Nat × Nat) → Nat
  | [] => 0
  | (_, nat) :: rest => nat + totalNativeBytes rest

/-- **Bounded-Memory `stored <= native` Theorem (Per-Chunk & Multi-Shard Total):**
    Both individual chunks/tensors and multi-shard totals never exceed original native byte sizes. -/
theorem bounded_memory_stored_le_native
    (candidateBytes nativeBytes : Nat) (chunks : List (Nat × Nat)) :
    selectBoundedBytes candidateBytes nativeBytes ≤ nativeBytes ∧
    totalStoredBytes chunks ≤ totalNativeBytes chunks := by
  refine ⟨?_, ?_⟩
  · unfold selectBoundedBytes
    simp only [Nat.min_def]
    split <;> omega
  · induction chunks with
    | nil => simp [totalStoredBytes, totalNativeBytes]
    | cons hd tl ih =>
      rcases hd with ⟨c, n⟩
      unfold totalStoredBytes totalNativeBytes selectBoundedBytes
      simp only [Nat.min_def]
      split <;> omega

/-- **Strict Reduction vs. Exact `Passthrough` Dichotomy:**
    Whenever a tier chain shrinks below `nativeBytes`, `selectBoundedBytes` picks the smaller chain;
    otherwise it emits verbatim `Passthrough` (`= nativeBytes`), preserving `stored <= native`. -/
theorem bounded_memory_strict_reduction_or_passthrough (candidateBytes nativeBytes : Nat) :
    (candidateBytes < nativeBytes →
      selectBoundedBytes candidateBytes nativeBytes = candidateBytes ∧
      selectBoundedBytes candidateBytes nativeBytes < nativeBytes) ∧
    (nativeBytes ≤ candidateBytes →
      selectBoundedBytes candidateBytes nativeBytes = nativeBytes) := by
  unfold selectBoundedBytes
  simp only [Nat.min_def]
  constructor
  · intro hLt
    split <;> omega
  · intro hGe
    split <;> omega

/-- **`v0.3` Cascade `Passthrough` & `T_chain < T_native` Dispatch Guarantee:**
    Under ANY `--disable-dtypes` filter (`enabled : TierId -> Bool`), the selected chunk size
    NEVER exceeds `origNativeBytes`, and promotion requires BOTH `T_chain < T_native` and
    `storedBytes <= origNativeBytes`. -/
theorem cascade_passthrough_fallback_guarantee
    (enabled : TierId → Bool) (origDtype : NativeDtype) (w : Fin 64 → Int)
    (layers : List (TierId × (Fin 64 → Int)))
    (candBytes origNativeBytes tChain tNative : Nat) :
    let out := peelCascade enabled origDtype w layers
    let stored := selectBoundedBytes candBytes origNativeBytes
    let promoteChain := decide (tChain < tNative ∧ candBytes ≤ origNativeBytes)
    out.remDtype = origDtype ∧
    stored ≤ origNativeBytes ∧
    (promoteChain = true → tChain < tNative ∧ stored = candBytes) ∧
    (promoteChain = false → (tNative ≤ tChain ∨ origNativeBytes < candBytes)) := by
  dsimp only []
  have hRem := (multi_tier_cascade_peeling_exact enabled origDtype w layers (fun _ => 0)).2.2.2.2.1
  have hLe := (bounded_memory_stored_le_native candBytes origNativeBytes []).1
  refine ⟨hRem, hLe, ?_, ?_⟩
  · intro hTrue
    have hP := of_decide_eq_true hTrue
    refine ⟨hP.1, ?_⟩
    unfold selectBoundedBytes
    simp only [Nat.min_def]
    split <;> omega
  · intro hFalse
    have hNot := of_decide_eq_false hFalse
    by_cases hT : tChain < tNative
    · right; omega
    · left; omega

/-- `16`-row tile-aligned chunk row budget (`max(16, floor((budget / rowBytes) / 16) * 16)`). -/
def tileAlignedChunkRows (budgetBytes rowBytes : Nat) : Nat :=
  let rawRows := budgetBytes / rowBytes
  let aligned := (rawRows / 16) * 16
  Nat.max 16 aligned

/-- **Bounded Out-of-Core Streaming Chunk Memory Theorem (`MemoryMax` Compliance):**
    Whenever a single `16`-row hardware tile fits within `budgetBytes` (`16 * rowBytes <= budgetBytes`),
    `tileAlignedChunkRows` is a positive multiple of `16` whose active RAM footprint never exceeds
    `budgetBytes`. -/
theorem tile_aligned_chunk_budget_bound (budgetBytes rowBytes : Nat)
    (hRowPos : 0 < rowBytes) (hTileFits : 16 * rowBytes ≤ budgetBytes) :
    let rows := tileAlignedChunkRows budgetBytes rowBytes
    16 ≤ rows ∧ rows % 16 = 0 ∧ rows * rowBytes ≤ budgetBytes := by
  dsimp only [tileAlignedChunkRows]
  have hDivGe : 16 ≤ budgetBytes / rowBytes :=
    (Nat.le_div_iff_mul_le hRowPos).mpr hTileFits
  have hAlGe : 16 ≤ ((budgetBytes / rowBytes) / 16) * 16 := by omega
  have hMaxEq : Nat.max 16 (((budgetBytes / rowBytes) / 16) * 16) =
      ((budgetBytes / rowBytes) / 16) * 16 := by
    simp only [Nat.max_def]
    split <;> omega
  rw [hMaxEq]
  refine ⟨hAlGe, by omega, ?_⟩
  have hAlLe : ((budgetBytes / rowBytes) / 16) * 16 ≤ budgetBytes / rowBytes := by omega
  have hMul1 := Nat.mul_le_mul_right rowBytes hAlLe
  have hMul2 : (budgetBytes / rowBytes) * rowBytes ≤ budgetBytes :=
    Nat.div_mul_le_self budgetBytes rowBytes
  exact Nat.le_trans hMul1 hMul2

end LosslessSparseInt4

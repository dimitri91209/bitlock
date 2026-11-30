/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  LosslessSparseInt4.Rdna4ConvIm2colEquivalence
  ============================================
  Pure `Init`-only Lean `4.35.0` formal verification of RDNA 4 (`gfx1201`/`gfx1200`)
  zero-unpack `3D`/`2D`/`1D` grouped convolution via branchless reciprocal `divmod`,
  zero-padded `im2col`, row-major `2D` `GEMM`, and bijective `NHWC <-> NCHW` transpose:

    1. **`divmod_u32_mul_hi_one_step_exact` & `bv32_divmod_mul_hi_one_step_exact`:**
       Proves for all `32`-bit unsigned operands `x < 2^32` and `1 <= d < 2^32` that the
       one-step reciprocal multiplier `recipM = min (2^32 / d) (2^32 - 1)` satisfies:
         - `x * recipM < 2^64` (`0` 64-bit product overflow in `__umulhi(x, recipM)`),
         - `q0 * d <= x` (`0` 32-bit multiply overflow or subtraction underflow in `r0 = x - q0 * d`),
         - `r0 < 2 * d` (`1` single correction step suffices unconditionally), and
         - `divmodStep x d = (x / d, x % d)`, matching both conditional and branchless
           mask-based `BitVec 32` / `BitVec 64` hardware arithmetic (`(x / d, x % d)`).
       Eliminates `v_rcp_iflag_f32` / `v_div_*` hazards when `lsi4_rdna4_conv3d_im2col_{b16,b32}`
       unpacks linear indices into `(b, od, oh, ow)` and `(icg, kd, kh, kw)`.

    2. **`conv3d_im2col_gemm_transpose_exact_equivalence` & `conv3d_patch_embed_non_overlapping_in_bounds`:**
       Formalizes grouped `3D` convolution (`Conv3d`, explicitly subsuming `Conv1d` and `Conv2d`)
       against zero-padded `im2col` + row-major `[G * M_g, C_in_g * K_d * K_h * K_w]` weight
       flattening (`0` runtime weight repacking) + `2D` `GEMM` + bijective `[G, B * S_out, M_g]
       <-> [B, G * M_g, S_out]` (`NHWC <-> NCHW`) transpose, proving:
         - Identical ordered `List.ofFn` reduction sequence along `[0 .. K_patch)` so even
           non-associative floating-point (`BF16`/`FP16`/`FP32`) and sticky-accumulator
           reductions evaluate identically between direct `Conv3d` and `im2col + GEMM`,
         - Exact `Int` equivalence across nested `(icg, kd, kh, kw)` sums with skipped
           out-of-bounds branches, `List.foldl (· + ·) 0`, and `nhwcToNchw (gemm (im2col X) W)`,
         - Unsigned `BitVec 32` wrap-around bounds-check equivalence `(u32)(raw - pad) < dim`,
         - Multi-dimensional `2D`/`3D`/`4D` row-major index bijections (both top-down and
           bottom-up `divmod` chains), and
         - Non-overlapping `patch_embed` (`pad = 0, dil = 1, stride = k, S_x * k_x <= Dim_in`)
           strict in-bounds execution (`0` zero-padding triggers) and `1:1` spatial partition.

  Used by:
    - `LosslessSparseInt4.Rdna4RuntimeAndSubformats`
    - `LosslessSparseInt4` root library and `LosslessSparseInt4.AxiomAudit`
    - Certifies RDNA 4 (`gfx1201`) zero-unpack `Conv1d`/`Conv2d`/`Conv3d` `im2col` and
      `NHWC -> NCHW` kernels (`Phase 6.5 Conv`).

  Calls:
    - `LosslessSparseInt4.Hadamard64AndResidualPeeling` (`finSum`, `finSum_congr`, `finSum_split_add`, `finSum_cast_eq`)
-/

import LosslessSparseInt4.Hadamard64AndResidualPeeling

namespace LosslessSparseInt4.Rdna4ConvIm2colEquivalence

open LosslessSparseInt4

/-! ## 1. Exact Branchless One-Step `u32` Reciprocal Division & Modulo -/

/-- `32`-bit reciprocal multiplier `min (2^32 / d) (2^32 - 1)` used by AMDGCN `v_mul_hi_u32`:
    equals `2^32 - 1` when `d = 1` and `2^32 / d` when `d >= 2`. -/
def divmodRecipCoeff (d : Nat) : Nat :=
  min (2 ^ 32 / d) (2 ^ 32 - 1)

/-- One-step reciprocal Euclidean division `(q0, r0)` with a single `[r0 >= d]` correction. -/
def divmodStep (x d : Nat) : Nat × Nat :=
  let recipM := divmodRecipCoeff d
  let q0 := (x * recipM) / 2 ^ 32
  let r0 := x - q0 * d
  if r0 ≥ d then (q0 + 1, r0 - d) else (q0, r0)

theorem divmodRecipCoeff_eq_cases (d : Nat) (hd : 1 ≤ d) :
    divmodRecipCoeff d = if d = 1 then 2 ^ 32 - 1 else 2 ^ 32 / d := by
  unfold divmodRecipCoeff
  by_cases hd1 : d = 1
  · subst hd1
    have hDiv1 : 2 ^ 32 / 1 = 2 ^ 32 := Nat.div_one (2 ^ 32)
    rw [hDiv1]
    simp only [↓reduceIte]
    omega
  · have hdGe2 : 2 ≤ d := by omega
    have hDivLe : 2 ^ 32 / d ≤ 2 ^ 32 / 2 := Nat.div_le_div_left hdGe2 (by decide)
    have hHalfLt : 2 ^ 32 / 2 ≤ 2 ^ 32 - 1 := by decide
    simp only [hd1, ↓reduceIte]
    omega

theorem divmodRecipCoeff_lt (d : Nat) :
    divmodRecipCoeff d < 2 ^ 32 := by
  unfold divmodRecipCoeff
  omega

theorem divmodRecipCoeff_mul_bounds (d : Nat) (hd : 1 ≤ d) :
    divmodRecipCoeff d * d ≤ 2 ^ 32 ∧ 2 ^ 32 ≤ divmodRecipCoeff d * d + d := by
  rw [divmodRecipCoeff_eq_cases d hd]
  by_cases hd1 : d = 1
  · subst hd1
    simp only [↓reduceIte, Nat.mul_one]
    omega
  · simp only [hd1, ↓reduceIte]
    have hDivAdd : d * (2 ^ 32 / d) + 2 ^ 32 % d = 2 ^ 32 := Nat.div_add_mod (2 ^ 32) d
    have hModLt : 2 ^ 32 % d < d := Nat.mod_lt (2 ^ 32) (by omega)
    rw [Nat.mul_comm (2 ^ 32 / d) d]
    omega

theorem nat_divmod_unique (x d q r : Nat) (hEq : q * d + r = x) (hr : r < d) :
    q = x / d ∧ r = x % d := by
  have hdPos : 0 < d := by omega
  constructor
  · rw [← hEq, Nat.mul_comm q d, Nat.mul_add_div hdPos, Nat.div_eq_of_lt hr, Nat.add_zero]
  · rw [← hEq, Nat.mul_comm q d, Nat.mul_add_mod, Nat.mod_eq_of_lt hr]

private theorem nat_le_of_mul_le_mul_right {a b c : Nat} (hc : 0 < c) (h : a * c ≤ b * c) :
    a ≤ b :=
  Nat.le_of_not_lt fun hLt =>
    have h1 : (b + 1) * c ≤ a * c := Nat.mul_le_mul_right c hLt
    have h2 : b * c + c ≤ b * c := by
      rw [Nat.add_mul, Nat.one_mul] at h1
      exact Nat.le_trans h1 h
    by omega

private theorem nat_lt_of_mul_lt_mul_right {a b c : Nat} (h : a * c < b * c) : a < b :=
  Nat.lt_of_not_le fun hLe =>
    have h1 : b * c ≤ a * c := Nat.mul_le_mul_right c hLe
    by omega

/-- Primary Theorem 1A: Exact one-step `u32` reciprocal division/modulo (`Nat` domain).
    For all `x < 2^32` and `1 <= d < 2^32`, `x * recipM < 2^64` (zero 64-bit overflow),
    `q0 * d <= x` (zero unsigned underflow), `r0 < 2 * d` (one single correction suffices),
    and `divmodStep x d = (x / d, x % d)`. -/
theorem divmod_u32_mul_hi_one_step_exact (x d : Nat)
    (hx : x < 2 ^ 32) (hdLo : 1 ≤ d) (_hdHi : d < 2 ^ 32) :
    let recipM := divmodRecipCoeff d
    let q0 := (x * recipM) / 2 ^ 32
    let r0 := x - q0 * d
    (x * recipM < 2 ^ 64) ∧
    (q0 * d ≤ x) ∧
    (r0 < 2 * d) ∧
    (divmodStep x d = (x / d, x % d)) := by
  intro recipM q0 r0
  have hRecipLt : recipM < 2 ^ 32 := divmodRecipCoeff_lt d
  have hPowPos : 0 < 2 ^ 32 := by decide
  have hProdLt : x * recipM < 2 ^ 64 := by
    have hLe : x * recipM ≤ (2 ^ 32 - 1) * (2 ^ 32 - 1) :=
      Nat.mul_le_mul (by omega) (by omega)
    have hCap : (2 ^ 32 - 1) * (2 ^ 32 - 1) < 2 ^ 64 := by decide
    omega
  have hMulBounds := divmodRecipCoeff_mul_bounds d hdLo
  have hDivAdd : 2 ^ 32 * q0 + (x * recipM) % 2 ^ 32 = x * recipM :=
    Nat.div_add_mod (x * recipM) (2 ^ 32)
  have hModLt : (x * recipM) % 2 ^ 32 < 2 ^ 32 := Nat.mod_lt (x * recipM) hPowPos
  have hQ0WLe : q0 * 2 ^ 32 ≤ x * recipM := by
    rw [Nat.mul_comm q0 (2 ^ 32)]
    omega
  have hQ0dLe : q0 * d ≤ x := by
    have hMulLe : (q0 * d) * 2 ^ 32 ≤ x * 2 ^ 32 := by
      calc
        (q0 * d) * 2 ^ 32
          = (q0 * 2 ^ 32) * d := by rw [Nat.mul_assoc, Nat.mul_comm d (2 ^ 32), ← Nat.mul_assoc]
        _ ≤ (x * recipM) * d := Nat.mul_le_mul_right d hQ0WLe
        _ = x * (recipM * d) := Nat.mul_assoc x recipM d
        _ ≤ x * 2 ^ 32 := Nat.mul_le_mul_left x hMulBounds.1
    exact nat_le_of_mul_le_mul_right hPowPos hMulLe
  have hR0Lt2d : r0 < 2 * d := by
    have hXRecipUpper : x * recipM ≤ q0 * 2 ^ 32 + (2 ^ 32 - 1) := by
      rw [Nat.mul_comm q0 (2 ^ 32)]
      omega
    have hTwoUpper : (2 ^ 32 - 1) * d + (2 ^ 32 - 1) * d + 2 * d = (2 * d) * 2 ^ 32 := by
      have hPowEq : 2 ^ 32 = (2 ^ 32 - 1) + 1 := by decide
      calc
        (2 ^ 32 - 1) * d + (2 ^ 32 - 1) * d + 2 * d
          = 2 * ((2 ^ 32 - 1) * d) + 2 * d := by omega
        _ = 2 * ((2 ^ 32 - 1) * d + d) := by rw [Nat.mul_add]
        _ = 2 * (((2 ^ 32 - 1) + 1) * d) := by rw [Nat.add_mul, Nat.one_mul]
        _ = 2 * (2 ^ 32 * d) := by rw [← hPowEq]
        _ = (2 * d) * 2 ^ 32 := by rw [Nat.mul_comm (2 ^ 32) d, ← Nat.mul_assoc]
    have hTailLt : (2 ^ 32 - 1) * d + (2 ^ 32 - 1) * d < (2 * d) * 2 ^ 32 := by
      rw [← hTwoUpper]
      omega
    have hStrictMul : x * 2 ^ 32 < (q0 * d + 2 * d) * 2 ^ 32 := by
      calc
        x * 2 ^ 32
          ≤ x * (recipM * d + d) := Nat.mul_le_mul_left x hMulBounds.2
        _ = (x * recipM) * d + x * d := by rw [Nat.mul_add, Nat.mul_assoc]
        _ ≤ (q0 * 2 ^ 32 + (2 ^ 32 - 1)) * d + (2 ^ 32 - 1) * d :=
              Nat.add_le_add (Nat.mul_le_mul_right d hXRecipUpper) (Nat.mul_le_mul_right d (by omega))
        _ = (q0 * d) * 2 ^ 32 + ((2 ^ 32 - 1) * d + (2 ^ 32 - 1) * d) := by
              rw [Nat.add_mul, Nat.mul_assoc, Nat.mul_comm (2 ^ 32) d, ← Nat.mul_assoc, Nat.add_assoc]
        _ < (q0 * d) * 2 ^ 32 + (2 * d) * 2 ^ 32 :=
              Nat.add_lt_add_left hTailLt ((q0 * d) * 2 ^ 32)
        _ = (q0 * d + 2 * d) * 2 ^ 32 := by rw [← Nat.add_mul]
    have hXLt : x < q0 * d + 2 * d := nat_lt_of_mul_lt_mul_right hStrictMul
    show x - q0 * d < 2 * d
    omega
  refine ⟨hProdLt, hQ0dLe, hR0Lt2d, ?_⟩
  change (if r0 ≥ d then (q0 + 1, r0 - d) else (q0, r0)) = (x / d, x % d)
  by_cases hGe : r0 ≥ d
  · have hIf : (if r0 ≥ d then (q0 + 1, r0 - d) else (q0, r0)) = (q0 + 1, r0 - d) := by simp [hGe]
    rw [hIf]
    have hEq : (q0 + 1) * d + (r0 - d) = x := by
      rw [Nat.add_mul, Nat.one_mul]
      omega
    have hRemLt : r0 - d < d := by omega
    have hU := nat_divmod_unique x d (q0 + 1) (r0 - d) hEq hRemLt
    exact Prod.ext hU.1 hU.2
  · have hIf : (if r0 ≥ d then (q0 + 1, r0 - d) else (q0, r0)) = (q0, r0) := by simp [hGe]
    rw [hIf]
    have hEq : q0 * d + r0 = x := by omega
    have hRemLt : r0 < d := by omega
    have hU := nat_divmod_unique x d q0 r0 hEq hRemLt
    exact Prod.ext hU.1 hU.2

/-- `BitVec 32` reciprocal coefficient computed in `64`-bit integer arithmetic (`1#32 -> 0xFFFFFFFF`). -/
def bv32DivmodRecipCoeff (d : BitVec 32) : BitVec 32 :=
  if d = 1#32 then 0xFFFFFFFF#32
  else (((BitVec.ofNat 64 (2 ^ 32)) / d.zeroExtend 64).truncate 32)

/-- AMDGCN `__umulhi(x, y)` / `(u32)(((u64)x * (u64)y) >> 32)`. -/
def bv32MulHi (x y : BitVec 32) : BitVec 32 :=
  (((x.zeroExtend 64 * y.zeroExtend 64) >>> 32).truncate 32)

/-- Conditional one-step reciprocal `divmod` in `BitVec 32` / `BitVec 64` hardware arithmetic. -/
def bv32DivmodStep (x d : BitVec 32) : BitVec 32 × BitVec 32 :=
  let recipM := bv32DivmodRecipCoeff d
  let q0 := bv32MulHi x recipM
  let r0 := x - q0 * d
  if d ≤ r0 then (q0 + 1#32, r0 - d) else (q0, r0)

/-- Branchless mask-based (`v_cmp_ge_u32` + `v_cndmask_b32`) one-step reciprocal `divmod`. -/
def bv32DivmodBranchlessStep (x d : BitVec 32) : BitVec 32 × BitVec 32 :=
  let recipM := bv32DivmodRecipCoeff d
  let q0 := bv32MulHi x recipM
  let r0 := x - q0 * d
  let mask : BitVec 32 := if d ≤ r0 then 0xFFFFFFFF#32 else 0#32
  (q0 + (mask &&& 1#32), r0 - (mask &&& d))

theorem bv32DivmodRecipCoeff_toNat (d : BitVec 32) (hd : 1 ≤ d.toNat) :
    (bv32DivmodRecipCoeff d).toNat = divmodRecipCoeff d.toNat := by
  have hdLt : d.toNat < 2 ^ 32 := d.isLt
  rw [divmodRecipCoeff_eq_cases d.toNat hd]
  unfold bv32DivmodRecipCoeff
  by_cases hd1 : d = 1#32
  · simp only [hd1, ↓reduceIte]
    decide
  · have hdNatNe1 : d.toNat ≠ 1 := by
      intro hEq
      apply hd1
      apply BitVec.eq_of_toNat_eq
      rw [hEq]
      decide
    have hdGe2 : 2 ≤ d.toNat := by omega
    simp only [hd1, ↓reduceIte, hdNatNe1]
    have hDivLt32 : 2 ^ 32 / d.toNat < 2 ^ 32 := by
      have hHalf : 2 ^ 32 / d.toNat ≤ 2 ^ 32 / 2 := Nat.div_le_div_left hdGe2 (by decide)
      have hCap : 2 ^ 32 / 2 < 2 ^ 32 := by decide
      omega
    have hPowLt64 : 2 ^ 32 < 2 ^ 64 := by decide
    have hExtToNat : (d.zeroExtend 64).toNat = d.toNat := by
      rw [BitVec.toNat_setWidth_of_le (by omega)]
    rw [BitVec.toNat_setWidth, BitVec.toNat_udiv, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hPowLt64,
        hExtToNat, Nat.mod_eq_of_lt hDivLt32]

theorem bv32MulHi_toNat (x y : BitVec 32) :
    (bv32MulHi x y).toNat = (x.toNat * y.toNat) / 2 ^ 32 := by
  have hxLt : x.toNat < 2 ^ 32 := x.isLt
  have hyLt : y.toNat < 2 ^ 32 := y.isLt
  have hProdLt64 : x.toNat * y.toNat < 2 ^ 64 := by
    have hLe : x.toNat * y.toNat ≤ (2 ^ 32 - 1) * (2 ^ 32 - 1) :=
      Nat.mul_le_mul (by omega) (by omega)
    have hCap : (2 ^ 32 - 1) * (2 ^ 32 - 1) < 2 ^ 64 := by decide
    omega
  have hDivLt32 : (x.toNat * y.toNat) / 2 ^ 32 < 2 ^ 32 :=
    Nat.div_lt_of_lt_mul (by simpa [show (2 ^ 32 : Nat) * 2 ^ 32 = 2 ^ 64 by decide] using hProdLt64)
  unfold bv32MulHi
  have hx64 : (x.zeroExtend 64).toNat = x.toNat := BitVec.toNat_setWidth_of_le (by omega)
  have hy64 : (y.zeroExtend 64).toNat = y.toNat := BitVec.toNat_setWidth_of_le (by omega)
  rw [BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, BitVec.toNat_mul, hx64, hy64,
      Nat.mod_eq_of_lt hProdLt64, Nat.shiftRight_eq_div_pow, Nat.mod_eq_of_lt hDivLt32]

/-- Primary Theorem 1B: Exact `BitVec 32` / `BitVec 64` one-step reciprocal division/modulo
    as executed by AMDGCN `v_mul_hi_u32` (`(u64)x * (u64)M >> 32`): proves zero 64-bit
    multiplication overflow, zero 32-bit `q0 * d` overflow and `x - q0 * d` underflow,
    `r0 < 2 * d`, and exact equality with `(x / d, x % d)` for both conditional and
    branchless mask forms. -/
theorem bv32_divmod_mul_hi_one_step_exact (x d : BitVec 32) (hd : 1#32 ≤ d) :
    let recipM := bv32DivmodRecipCoeff d
    let q0 := bv32MulHi x recipM
    let r0 := x - q0 * d
    ((x.zeroExtend 64).toNat * (recipM.zeroExtend 64).toNat < 2 ^ 64) ∧
    (q0.toNat * d.toNat ≤ x.toNat) ∧
    (r0.toNat < 2 * d.toNat) ∧
    (bv32DivmodStep x d = (x / d, x % d)) ∧
    (bv32DivmodBranchlessStep x d = (x / d, x % d)) ∧
    ((bv32DivmodStep x d).1.toNat = x.toNat / d.toNat ∧
     (bv32DivmodStep x d).2.toNat = x.toNat % d.toNat) := by
  intro recipM q0 r0
  have hdNat : 1 ≤ d.toNat := by
    rw [BitVec.le_def] at hd
    simpa [show (1#32 : BitVec 32).toNat = 1 by decide] using hd
  have hxLt : x.toNat < 2 ^ 32 := x.isLt
  have hdLt : d.toNat < 2 ^ 32 := d.isLt
  have hNat := divmod_u32_mul_hi_one_step_exact x.toNat d.toNat hxLt hdNat hdLt
  dsimp only at hNat
  rcases hNat with ⟨hProdLt64, hQ0dLe, hR0Lt2d, hStepEq⟩
  have hRecipToNat : recipM.toNat = divmodRecipCoeff d.toNat :=
    bv32DivmodRecipCoeff_toNat d hdNat
  have hQ0ToNat : q0.toNat = (x.toNat * divmodRecipCoeff d.toNat) / 2 ^ 32 := by
    rw [bv32MulHi_toNat x recipM, hRecipToNat]
  have hx64 : (x.zeroExtend 64).toNat = x.toNat := BitVec.toNat_setWidth_of_le (by omega)
  have hr64 : (recipM.zeroExtend 64).toNat = recipM.toNat := BitVec.toNat_setWidth_of_le (by omega)
  have hProd64 : (x.zeroExtend 64).toNat * (recipM.zeroExtend 64).toNat < 2 ^ 64 := by
    rw [hx64, hr64, hRecipToNat]
    exact hProdLt64
  have hQ0MulNoOv : q0.toNat * d.toNat < 2 ^ 32 := by
    rw [hQ0ToNat]
    omega
  have hQ0dToNat : (q0 * d).toNat = q0.toNat * d.toNat :=
    BitVec.toNat_mul_of_lt hQ0MulNoOv
  have hQ0dLeBv : q0 * d ≤ x := by
    rw [BitVec.le_def, hQ0dToNat, hQ0ToNat]
    exact hQ0dLe
  have hR0ToNat : r0.toNat = x.toNat - ((x.toNat * divmodRecipCoeff d.toNat) / 2 ^ 32) * d.toNat := by
    show (x - q0 * d).toNat = _
    rw [BitVec.toNat_sub_of_le hQ0dLeBv, hQ0dToNat, hQ0ToNat]
  have hR0Lt2dBv : r0.toNat < 2 * d.toNat := by
    rw [hR0ToNat]
    exact hR0Lt2d
  have hDivToNat : (x / d).toNat = x.toNat / d.toNat := BitVec.toNat_udiv
  have hModToNat : (x % d).toNat = x.toNat % d.toNat := BitVec.toNat_umod
  have hStepToNat :
      (bv32DivmodStep x d).1.toNat = x.toNat / d.toNat ∧
      (bv32DivmodStep x d).2.toNat = x.toNat % d.toNat := by
    unfold bv32DivmodStep
    dsimp only
    change (if d ≤ r0 then (q0 + 1#32, r0 - d) else (q0, r0)).1.toNat = x.toNat / d.toNat ∧
      (if d ≤ r0 then (q0 + 1#32, r0 - d) else (q0, r0)).2.toNat = x.toNat % d.toNat
    unfold divmodStep at hStepEq
    dsimp only at hStepEq
    by_cases hCmp : d ≤ r0
    · have hCmpNat : x.toNat - ((x.toNat * divmodRecipCoeff d.toNat) / 2 ^ 32) * d.toNat ≥ d.toNat := by
        rw [BitVec.le_def] at hCmp
        omega
      simp only [hCmp, ↓reduceIte]
      simp only [hCmpNat, ↓reduceIte] at hStepEq
      have hPair1 := congrArg Prod.fst hStepEq
      have hPair2 := congrArg Prod.snd hStepEq
      dsimp only at hPair1 hPair2
      have hQ1Lt : q0.toNat + 1 < 2 ^ 32 := by
        rw [hQ0ToNat, hPair1]
        exact Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hxLt
      have hAdd1 : (q0 + 1#32).toNat = q0.toNat + 1 := by
        rw [BitVec.toNat_add, show (1#32 : BitVec 32).toNat = 1 by decide, Nat.mod_eq_of_lt hQ1Lt]
      have hSub1 : (r0 - d).toNat = r0.toNat - d.toNat := BitVec.toNat_sub_of_le hCmp
      constructor
      · rw [hAdd1, hQ0ToNat]; exact hPair1
      · rw [hSub1, hR0ToNat]; exact hPair2
    · have hCmpNat : ¬ (x.toNat - ((x.toNat * divmodRecipCoeff d.toNat) / 2 ^ 32) * d.toNat ≥ d.toNat) := by
        rw [BitVec.le_def] at hCmp
        omega
      simp only [hCmp, ↓reduceIte]
      simp only [hCmpNat, ↓reduceIte] at hStepEq
      have hPair1 := congrArg Prod.fst hStepEq
      have hPair2 := congrArg Prod.snd hStepEq
      dsimp only at hPair1 hPair2
      constructor
      · rw [hQ0ToNat]; exact hPair1
      · rw [hR0ToNat]; exact hPair2
  have hStepEqBv : bv32DivmodStep x d = (x / d, x % d) := by
    apply Prod.ext
    · apply BitVec.eq_of_toNat_eq
      rw [hStepToNat.1, hDivToNat]
    · apply BitVec.eq_of_toNat_eq
      rw [hStepToNat.2, hModToNat]
  have hBranchlessEq : bv32DivmodBranchlessStep x d = bv32DivmodStep x d := by
    change (q0 + ((if d ≤ r0 then 0xFFFFFFFF#32 else 0#32) &&& 1#32),
            r0 - ((if d ≤ r0 then 0xFFFFFFFF#32 else 0#32) &&& d)) =
           if d ≤ r0 then (q0 + 1#32, r0 - d) else (q0, r0)
    by_cases hCmp : d ≤ r0
    · have hMask1 : (0xFFFFFFFF#32 &&& 1#32) = 1#32 := by decide
      have hMaskD : (0xFFFFFFFF#32 &&& d) = d := by
        apply BitVec.eq_of_toNat_eq
        rw [BitVec.toNat_and, show (0xFFFFFFFF#32 : BitVec 32).toNat = 2 ^ 32 - 1 by decide,
            Nat.and_comm, Nat.and_two_pow_sub_one_eq_mod d.toNat 32, Nat.mod_eq_of_lt d.isLt]
      simp only [hCmp, ↓reduceIte, hMask1, hMaskD]
    · have hMask0_1 : (0#32 &&& 1#32) = 0#32 := by decide
      have hMask0_d : (0#32 &&& d) = 0#32 := by
        apply BitVec.eq_of_toNat_eq
        simp
      simp only [hCmp, ↓reduceIte, hMask0_1, hMask0_d]
      apply Prod.ext <;> apply BitVec.eq_of_toNat_eq <;> simp
  refine ⟨hProd64, ?_, hR0Lt2dBv, hStepEqBv, ?_, hStepToNat⟩
  · rw [hQ0ToNat]
    exact hQ0dLe
  · rw [hBranchlessEq, hStepEqBv]

/-! ## 2. Multi-Dimensional Row-Major Index Bijections & `divmod` Chains -/

/-- Row-major `2D` encoding `(i0, i1) -> i0 * D1 + i1`. -/
def encode2D (d1 i0 i1 : Nat) : Nat :=
  i0 * d1 + i1

/-- Row-major `2D` decoding `flat -> (flat / D1, flat % D1)`. -/
def decode2D (d1 flat : Nat) : Nat × Nat :=
  (flat / d1, flat % d1)

theorem encode2D_decode2D_bijection (d0 d1 : Nat) :
    (∀ i0 i1 : Nat, i0 < d0 → i1 < d1 →
      encode2D d1 i0 i1 < d0 * d1 ∧
      decode2D d1 (encode2D d1 i0 i1) = (i0, i1)) ∧
    (∀ flat : Nat, flat < d0 * d1 →
      (decode2D d1 flat).1 < d0 ∧
      (decode2D d1 flat).2 < d1 ∧
      encode2D d1 (decode2D d1 flat).1 (decode2D d1 flat).2 = flat) := by
  constructor
  · intro i0 i1 hi0 hi1
    have hPos1 : 0 < d1 := by omega
    have hLt : i0 * d1 + i1 < d0 * d1 := by
      have hLe : (i0 + 1) * d1 ≤ d0 * d1 := Nat.mul_le_mul_right d1 hi0
      rw [Nat.add_mul, Nat.one_mul] at hLe
      omega
    refine ⟨hLt, ?_⟩
    unfold encode2D decode2D
    apply Prod.ext
    · rw [Nat.mul_comm i0 d1, Nat.mul_add_div hPos1, Nat.div_eq_of_lt hi1, Nat.add_zero]
    · rw [Nat.mul_comm i0 d1, Nat.mul_add_mod, Nat.mod_eq_of_lt hi1]
  · intro flat hFlat
    have hPos1 : 0 < d1 :=
      Nat.pos_of_ne_zero (fun hZ => by subst hZ; simp at hFlat)
    unfold encode2D decode2D
    have hQ : flat / d1 < d0 := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
    have hR : flat % d1 < d1 := Nat.mod_lt flat hPos1
    refine ⟨hQ, hR, ?_⟩
    rw [Nat.mul_comm (flat / d1) d1, Nat.div_add_mod]

/-- Row-major `3D` encoding `(i0, i1, i2) -> (i0 * D1 + i1) * D2 + i2`. -/
def encode3D (d1 d2 i0 i1 i2 : Nat) : Nat :=
  (i0 * d1 + i1) * d2 + i2

/-- Top-down `3D` Euclidean decoding `flat -> (flat / (D1 * D2), (flat % (D1 * D2)) / D2, ...)`. -/
def decode3DTopDown (d1 d2 flat : Nat) : Nat × Nat × Nat :=
  let rem := flat % (d1 * d2)
  (flat / (d1 * d2), rem / d2, rem % d2)

/-- Bottom-up `3D` `divmod` decoding `flat -> ((flat / D2) / D1, (flat / D2) % D1, flat % D2)`. -/
def decode3DBottomUp (d1 d2 flat : Nat) : Nat × Nat × Nat :=
  let t := flat / d2
  (t / d1, t % d1, flat % d2)

theorem encode3D_decode3D_bijection (d0 d1 d2 : Nat) :
    (∀ i0 i1 i2 : Nat, i0 < d0 → i1 < d1 → i2 < d2 →
      encode3D d1 d2 i0 i1 i2 < d0 * (d1 * d2) ∧
      decode3DTopDown d1 d2 (encode3D d1 d2 i0 i1 i2) = (i0, i1, i2) ∧
      decode3DBottomUp d1 d2 (encode3D d1 d2 i0 i1 i2) = (i0, i1, i2)) ∧
    (∀ flat : Nat, flat < d0 * (d1 * d2) →
      let t := decode3DTopDown d1 d2 flat
      t = decode3DBottomUp d1 d2 flat ∧
      t.1 < d0 ∧ t.2.1 < d1 ∧ t.2.2 < d2 ∧
      encode3D d1 d2 t.1 t.2.1 t.2.2 = flat) := by
  have hEncodeEq : ∀ i0 i1 i2,
      encode3D d1 d2 i0 i1 i2 = encode2D (d1 * d2) i0 (encode2D d2 i1 i2) := by
    intro i0 i1 i2
    unfold encode3D encode2D
    rw [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]
  constructor
  · intro i0 i1 i2 hi0 hi1 hi2
    have hInner := (encode2D_decode2D_bijection d1 d2).1 i1 i2 hi1 hi2
    have hOuter := (encode2D_decode2D_bijection d0 (d1 * d2)).1 i0 (encode2D d2 i1 i2) hi0 hInner.1
    have hLt : encode3D d1 d2 i0 i1 i2 < d0 * (d1 * d2) := by
      rw [hEncodeEq]; exact hOuter.1
    have hTop : decode3DTopDown d1 d2 (encode3D d1 d2 i0 i1 i2) = (i0, i1, i2) := by
      unfold decode3DTopDown
      rw [hEncodeEq]
      have hO := hOuter.2
      unfold decode2D at hO
      have hFst := congrArg Prod.fst hO
      have hSnd := congrArg Prod.snd hO
      dsimp only at hFst hSnd
      rw [hFst, hSnd]
      have hI := hInner.2
      unfold decode2D at hI
      have hIFst : encode2D d2 i1 i2 / d2 = i1 := congrArg Prod.fst hI
      have hISnd : encode2D d2 i1 i2 % d2 = i2 := congrArg Prod.snd hI
      dsimp only
      rw [hIFst, hISnd]
    have hBot : decode3DBottomUp d1 d2 (encode3D d1 d2 i0 i1 i2) = (i0, i1, i2) := by
      unfold decode3DBottomUp encode3D
      have hPos2 : 0 < d2 := by omega
      have hPos1 : 0 < d1 := by omega
      have hDiv2 : ((i0 * d1 + i1) * d2 + i2) / d2 = i0 * d1 + i1 := by
        rw [Nat.mul_comm (i0 * d1 + i1) d2, Nat.mul_add_div hPos2, Nat.div_eq_of_lt hi2, Nat.add_zero]
      have hMod2 : ((i0 * d1 + i1) * d2 + i2) % d2 = i2 := by
        rw [Nat.mul_comm (i0 * d1 + i1) d2, Nat.mul_add_mod, Nat.mod_eq_of_lt hi2]
      dsimp only
      rw [hDiv2, hMod2]
      have hDiv1 : (i0 * d1 + i1) / d1 = i0 := by
        rw [Nat.mul_comm i0 d1, Nat.mul_add_div hPos1, Nat.div_eq_of_lt hi1, Nat.add_zero]
      have hMod1 : (i0 * d1 + i1) % d1 = i1 := by
        rw [Nat.mul_comm i0 d1, Nat.mul_add_mod, Nat.mod_eq_of_lt hi1]
      rw [hDiv1, hMod1]
    exact ⟨hLt, hTop, hBot⟩
  · intro flat hFlat
    have hOuter := (encode2D_decode2D_bijection d0 (d1 * d2)).2 flat hFlat
    unfold decode2D at hOuter
    have hInner := (encode2D_decode2D_bijection d1 d2).2 (flat % (d1 * d2)) hOuter.2.1
    unfold decode2D at hInner
    have hi0 : flat / (d1 * d2) < d0 := hOuter.1
    have hi1 : (flat % (d1 * d2)) / d2 < d1 := hInner.1
    have hi2 : (flat % (d1 * d2)) % d2 < d2 := hInner.2.1
    have hRecomp : encode3D d1 d2 (flat / (d1 * d2)) ((flat % (d1 * d2)) / d2) ((flat % (d1 * d2)) % d2) = flat := by
      rw [hEncodeEq]
      unfold encode2D at hInner hOuter ⊢
      rw [hInner.2.2]
      exact hOuter.2.2
    have hTopIs : decode3DTopDown d1 d2 flat =
        (flat / (d1 * d2), (flat % (d1 * d2)) / d2, (flat % (d1 * d2)) % d2) := rfl
    have hPos2 : 0 < d2 := Nat.pos_of_ne_zero (fun hZ => by subst hZ; simp at hFlat)
    have hPos1 : 0 < d1 := Nat.pos_of_ne_zero (fun hZ => by subst hZ; simp at hFlat)
    have hBotRe : decode3DBottomUp d1 d2 flat =
        (flat / (d1 * d2), (flat % (d1 * d2)) / d2, (flat % (d1 * d2)) % d2) := by
      let i0 := flat / (d1 * d2)
      let i1 := (flat % (d1 * d2)) / d2
      let i2 := (flat % (d1 * d2)) % d2
      have hRound : decode3DBottomUp d1 d2 (encode3D d1 d2 i0 i1 i2) = (i0, i1, i2) := by
        unfold decode3DBottomUp encode3D
        have hDiv2 : ((i0 * d1 + i1) * d2 + i2) / d2 = i0 * d1 + i1 := by
          rw [Nat.mul_comm (i0 * d1 + i1) d2, Nat.mul_add_div hPos2, Nat.div_eq_of_lt hi2, Nat.add_zero]
        have hMod2 : ((i0 * d1 + i1) * d2 + i2) % d2 = i2 := by
          rw [Nat.mul_comm (i0 * d1 + i1) d2, Nat.mul_add_mod, Nat.mod_eq_of_lt hi2]
        dsimp only
        rw [hDiv2, hMod2]
        have hDiv1 : (i0 * d1 + i1) / d1 = i0 := by
          rw [Nat.mul_comm i0 d1, Nat.mul_add_div hPos1, Nat.div_eq_of_lt hi1, Nat.add_zero]
        have hMod1 : (i0 * d1 + i1) % d1 = i1 := by
          rw [Nat.mul_comm i0 d1, Nat.mul_add_mod, Nat.mod_eq_of_lt hi1]
        rw [hDiv1, hMod1]
      conv => lhs; rw [← hRecomp]
      exact hRound
    refine ⟨?_, hi0, hi1, hi2, hRecomp⟩
    rw [hTopIs, hBotRe]

/-- Row-major `4D` encoding `(i0, i1, i2, i3) -> ((i0 * D1 + i1) * D2 + i2) * D3 + i3`. -/
def encode4D (d1 d2 d3 i0 i1 i2 i3 : Nat) : Nat :=
  ((i0 * d1 + i1) * d2 + i2) * d3 + i3

/-- Outer-pair `4D` decoding `(i0, decode3D (flat % (D1 * D2 * D3)))`. -/
def decode4DFromPair (d1 d2 d3 flat : Nat) : Nat × Nat × Nat × Nat :=
  let s123 := d1 * (d2 * d3)
  let i0 := flat / s123
  let rem := flat % s123
  let (i1, i2, i3) := decode3DTopDown d2 d3 rem
  (i0, i1, i2, i3)

/-- Bottom-up `3`-step `divmod` chain decoding `4D` linear index `(b, od, oh, ow)` / `(icg, kd, kh, kw)`. -/
def decode4DBottomUpDivmod (d1 d2 d3 flat : Nat) : Nat × Nat × Nat × Nat :=
  let i3 := flat % d3
  let t1 := flat / d3
  let i2 := t1 % d2
  let t2 := t1 / d2
  let i1 := t2 % d1
  let i0 := t2 / d1
  (i0, i1, i2, i3)

/-- Exact `3`-call branchless reciprocal `divmodStep` chain for `4D` index unpacking. -/
def decode4DBottomUpRecipStep (d1 d2 d3 flat : Nat) : Nat × Nat × Nat × Nat :=
  let (t1, i3) := divmodStep flat d3
  let (t2, i2) := divmodStep t1 d2
  let (i0, i1) := divmodStep t2 d1
  (i0, i1, i2, i3)

theorem decode4D_bijection_and_divmod_chain (d0 d1 d2 d3 : Nat) :
    (∀ i0 i1 i2 i3 : Nat, i0 < d0 → i1 < d1 → i2 < d2 → i3 < d3 →
      encode4D d1 d2 d3 i0 i1 i2 i3 < d0 * (d1 * (d2 * d3)) ∧
      decode4DFromPair d1 d2 d3 (encode4D d1 d2 d3 i0 i1 i2 i3) = (i0, i1, i2, i3) ∧
      decode4DBottomUpDivmod d1 d2 d3 (encode4D d1 d2 d3 i0 i1 i2 i3) = (i0, i1, i2, i3)) ∧
    (∀ flat : Nat, flat < d0 * (d1 * (d2 * d3)) →
      let t := decode4DFromPair d1 d2 d3 flat
      t = decode4DBottomUpDivmod d1 d2 d3 flat ∧
      t.1 < d0 ∧ t.2.1 < d1 ∧ t.2.2.1 < d2 ∧ t.2.2.2 < d3 ∧
      encode4D d1 d2 d3 t.1 t.2.1 t.2.2.1 t.2.2.2 = flat ∧
      (d0 * (d1 * (d2 * d3)) ≤ 2 ^ 32 → 1 ≤ d1 → d1 < 2 ^ 32 →
       1 ≤ d2 → d2 < 2 ^ 32 → 1 ≤ d3 → d3 < 2 ^ 32 →
       decode4DBottomUpRecipStep d1 d2 d3 flat = t)) := by
  have hEncodeEq : ∀ i0 i1 i2 i3,
      encode4D d1 d2 d3 i0 i1 i2 i3 =
        encode2D (d1 * (d2 * d3)) i0 (encode3D d2 d3 i1 i2 i3) := by
    intro i0 i1 i2 i3
    unfold encode4D encode2D encode3D
    simp only [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]
  constructor
  · intro i0 i1 i2 i3 hi0 hi1 hi2 hi3
    have h3 := (encode3D_decode3D_bijection d1 d2 d3).1 i1 i2 i3 hi1 hi2 hi3
    have h2 := (encode2D_decode2D_bijection d0 (d1 * (d2 * d3))).1
      i0 (encode3D d2 d3 i1 i2 i3) hi0 h3.1
    have hLt : encode4D d1 d2 d3 i0 i1 i2 i3 < d0 * (d1 * (d2 * d3)) := by
      rw [hEncodeEq]; exact h2.1
    have hPair : decode4DFromPair d1 d2 d3 (encode4D d1 d2 d3 i0 i1 i2 i3) = (i0, i1, i2, i3) := by
      unfold decode4DFromPair
      rw [hEncodeEq]
      have hOut := h2.2
      unfold decode2D at hOut
      have hOutFst : encode2D (d1 * (d2 * d3)) i0 (encode3D d2 d3 i1 i2 i3) / (d1 * (d2 * d3)) = i0 :=
        congrArg Prod.fst hOut
      have hOutSnd : encode2D (d1 * (d2 * d3)) i0 (encode3D d2 d3 i1 i2 i3) % (d1 * (d2 * d3)) =
          encode3D d2 d3 i1 i2 i3 :=
        congrArg Prod.snd hOut
      dsimp only
      rw [hOutFst, hOutSnd, h3.2.1]
    have hBot : decode4DBottomUpDivmod d1 d2 d3 (encode4D d1 d2 d3 i0 i1 i2 i3) = (i0, i1, i2, i3) := by
      unfold decode4DBottomUpDivmod encode4D
      have hPos3 : 0 < d3 := by omega
      have hPos2 : 0 < d2 := by omega
      have hPos1 : 0 < d1 := by omega
      have hDiv3 : (((i0 * d1 + i1) * d2 + i2) * d3 + i3) / d3 = (i0 * d1 + i1) * d2 + i2 := by
        rw [Nat.mul_comm ((i0 * d1 + i1) * d2 + i2) d3, Nat.mul_add_div hPos3, Nat.div_eq_of_lt hi3, Nat.add_zero]
      have hMod3 : (((i0 * d1 + i1) * d2 + i2) * d3 + i3) % d3 = i3 := by
        rw [Nat.mul_comm ((i0 * d1 + i1) * d2 + i2) d3, Nat.mul_add_mod, Nat.mod_eq_of_lt hi3]
      have hDiv2 : ((i0 * d1 + i1) * d2 + i2) / d2 = i0 * d1 + i1 := by
        rw [Nat.mul_comm (i0 * d1 + i1) d2, Nat.mul_add_div hPos2, Nat.div_eq_of_lt hi2, Nat.add_zero]
      have hMod2 : ((i0 * d1 + i1) * d2 + i2) % d2 = i2 := by
        rw [Nat.mul_comm (i0 * d1 + i1) d2, Nat.mul_add_mod, Nat.mod_eq_of_lt hi2]
      have hDiv1 : (i0 * d1 + i1) / d1 = i0 := by
        rw [Nat.mul_comm i0 d1, Nat.mul_add_div hPos1, Nat.div_eq_of_lt hi1, Nat.add_zero]
      have hMod1 : (i0 * d1 + i1) % d1 = i1 := by
        rw [Nat.mul_comm i0 d1, Nat.mul_add_mod, Nat.mod_eq_of_lt hi1]
      dsimp only
      rw [hMod3, hDiv3, hMod2, hDiv2, hMod1, hDiv1]
    exact ⟨hLt, hPair, hBot⟩
  · intro flat hFlat
    have h2 := (encode2D_decode2D_bijection d0 (d1 * (d2 * d3))).2 flat hFlat
    unfold decode2D at h2
    have h3 := (encode3D_decode3D_bijection d1 d2 d3).2 (flat % (d1 * (d2 * d3))) h2.2.1
    dsimp only at h3
    let i0 := flat / (d1 * (d2 * d3))
    let rem := flat % (d1 * (d2 * d3))
    let i1 := (decode3DTopDown d2 d3 rem).1
    let i2 := (decode3DTopDown d2 d3 rem).2.1
    let i3 := (decode3DTopDown d2 d3 rem).2.2
    have hi0 : i0 < d0 := h2.1
    have hi1 : i1 < d1 := h3.2.1
    have hi2 : i2 < d2 := h3.2.2.1
    have hi3 : i3 < d3 := h3.2.2.2.1
    have hRecomp : encode4D d1 d2 d3 i0 i1 i2 i3 = flat := by
      rw [hEncodeEq]
      unfold encode2D at h2 ⊢
      rw [h3.2.2.2.2]
      exact h2.2.2
    have hPairIs : decode4DFromPair d1 d2 d3 flat = (i0, i1, i2, i3) := rfl
    have hPos3 : 0 < d3 := Nat.pos_of_ne_zero (fun hZ => by subst hZ; simp at hFlat)
    have hPos2 : 0 < d2 := Nat.pos_of_ne_zero (fun hZ => by subst hZ; simp at hFlat)
    have hPos1 : 0 < d1 := Nat.pos_of_ne_zero (fun hZ => by subst hZ; simp at hFlat)
    have hBotIs : decode4DBottomUpDivmod d1 d2 d3 flat = (i0, i1, i2, i3) := by
      have hRound : decode4DBottomUpDivmod d1 d2 d3 (encode4D d1 d2 d3 i0 i1 i2 i3) = (i0, i1, i2, i3) := by
        unfold decode4DBottomUpDivmod encode4D
        have hDiv3 : (((i0 * d1 + i1) * d2 + i2) * d3 + i3) / d3 = (i0 * d1 + i1) * d2 + i2 := by
          rw [Nat.mul_comm ((i0 * d1 + i1) * d2 + i2) d3, Nat.mul_add_div hPos3, Nat.div_eq_of_lt hi3, Nat.add_zero]
        have hMod3 : (((i0 * d1 + i1) * d2 + i2) * d3 + i3) % d3 = i3 := by
          rw [Nat.mul_comm ((i0 * d1 + i1) * d2 + i2) d3, Nat.mul_add_mod, Nat.mod_eq_of_lt hi3]
        have hDiv2 : ((i0 * d1 + i1) * d2 + i2) / d2 = i0 * d1 + i1 := by
          rw [Nat.mul_comm (i0 * d1 + i1) d2, Nat.mul_add_div hPos2, Nat.div_eq_of_lt hi2, Nat.add_zero]
        have hMod2 : ((i0 * d1 + i1) * d2 + i2) % d2 = i2 := by
          rw [Nat.mul_comm (i0 * d1 + i1) d2, Nat.mul_add_mod, Nat.mod_eq_of_lt hi2]
        have hDiv1 : (i0 * d1 + i1) / d1 = i0 := by
          rw [Nat.mul_comm i0 d1, Nat.mul_add_div hPos1, Nat.div_eq_of_lt hi1, Nat.add_zero]
        have hMod1 : (i0 * d1 + i1) % d1 = i1 := by
          rw [Nat.mul_comm i0 d1, Nat.mul_add_mod, Nat.mod_eq_of_lt hi1]
        dsimp only
        rw [hMod3, hDiv3, hMod2, hDiv2, hMod1, hDiv1]
      conv => lhs; rw [← hRecomp]
      exact hRound
    refine ⟨?_, hi0, hi1, hi2, hi3, hRecomp, ?_⟩
    · rw [hPairIs, hBotIs]
    · intro hFlatCap hd1Lo hd1Hi hd2Lo hd2Hi hd3Lo hd3Hi
      have hFlatLt32 : flat < 2 ^ 32 := Nat.lt_of_lt_of_le hFlat hFlatCap
      have hStep3 := (divmod_u32_mul_hi_one_step_exact flat d3 hFlatLt32 hd3Lo hd3Hi).2.2.2
      have ht1Lt32 : flat / d3 < 2 ^ 32 := Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hFlatLt32
      have hStep2 := (divmod_u32_mul_hi_one_step_exact (flat / d3) d2 ht1Lt32 hd2Lo hd2Hi).2.2.2
      have ht2Lt32 : (flat / d3) / d2 < 2 ^ 32 := Nat.lt_of_le_of_lt (Nat.div_le_self _ _) ht1Lt32
      have hStep1 := (divmod_u32_mul_hi_one_step_exact ((flat / d3) / d2) d1 ht2Lt32 hd1Lo hd1Hi).2.2.2
      unfold decode4DBottomUpRecipStep
      rw [hStep3]
      dsimp only
      rw [hStep2]
      dsimp only
      rw [hStep1]
      dsimp only
      change decode4DBottomUpDivmod d1 d2 d3 flat = decode4DFromPair d1 d2 d3 flat
      rw [hBotIs, hPairIs]

/-! ## 3. Grouped `3D` Convolution, Zero-Padded `im2col`, `GEMM`, & `NHWC <-> NCHW` -/

/-- Full `3D` grouped convolution shape & sampling parameters (`Conv1d` and `Conv2d` are exact
    unit-extent specializations). -/
structure Conv3dShape where
  batch : Nat
  groups : Nat
  cInPerGroup : Nat
  mOutPerGroup : Nat
  dIn : Nat
  hIn : Nat
  wIn : Nat
  dOut : Nat
  hOut : Nat
  wOut : Nat
  kD : Nat
  kH : Nat
  kW : Nat
  strideD : Nat
  strideH : Nat
  strideW : Nat
  padD : Nat
  padH : Nat
  padW : Nat
  dilD : Nat
  dilH : Nat
  dilW : Nat

namespace Conv3dShape

def sOut (cfg : Conv3dShape) : Nat :=
  cfg.dOut * (cfg.hOut * cfg.wOut)

def kPatch (cfg : Conv3dShape) : Nat :=
  cfg.cInPerGroup * (cfg.kD * (cfg.kH * cfg.kW))

def cInTotal (cfg : Conv3dShape) : Nat :=
  cfg.groups * cfg.cInPerGroup

def cOutTotal (cfg : Conv3dShape) : Nat :=
  cfg.groups * cfg.mOutPerGroup

def bsTotal (cfg : Conv3dShape) : Nat :=
  cfg.batch * cfg.sOut

end Conv3dShape

/-- Signed input spatial coordinates `(id, ih, iw)` accessed for `(od, oh, ow)` and `(kd, kh, kw)`. -/
def conv3dInputCoords (cfg : Conv3dShape) (od oh ow kd kh kw : Nat) : Int × Int × Int :=
  ( (od : Int) * (cfg.strideD : Int) + (kd : Int) * (cfg.dilD : Int) - (cfg.padD : Int),
    (oh : Int) * (cfg.strideH : Int) + (kh : Int) * (cfg.dilH : Int) - (cfg.padH : Int),
    (ow : Int) * (cfg.strideW : Int) + (kw : Int) * (cfg.dilW : Int) - (cfg.padW : Int) )

/-- Single-axis bounds check `0 <= coord < dim`. -/
def coordInBounds (c : Int) (dim : Nat) : Bool :=
  decide (0 ≤ c ∧ c < (dim : Int))

/-- `3D` spatial bounds check `(id, ih, iw) in [0..D_in) x [0..H_in) x [0..W_in)`. -/
def conv3dCoordsInBounds (cfg : Conv3dShape) (idInt ihInt iwInt : Int) : Bool :=
  coordInBounds idInt cfg.dIn && coordInBounds ihInt cfg.hIn && coordInBounds iwInt cfg.wIn

/-- Exact equivalence between signed coordinate bounds `0 <= raw - pad < dim` and the
    branchless unsigned `32`-bit subtraction check `(u32)(raw - pad) < (u32)dim`. -/
theorem coordInBounds_iff_unsigned_bv32 (raw pad dim : Nat)
    (hRaw : raw < 2 ^ 31) (hPad : pad < 2 ^ 31) (hDim : dim < 2 ^ 31) :
    (BitVec.ofNat 32 raw - BitVec.ofNat 32 pad < BitVec.ofNat 32 dim) ↔
      coordInBounds ((raw : Int) - (pad : Int)) dim = true := by
  have hRawLt32 : raw < 2 ^ 32 := by omega
  have hPadLt32 : pad < 2 ^ 32 := by omega
  have hDimLt32 : dim < 2 ^ 32 := by omega
  unfold coordInBounds
  rw [BitVec.lt_def, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hDimLt32]
  by_cases hLe : pad ≤ raw
  · have hLeBv : BitVec.ofNat 32 pad ≤ BitVec.ofNat 32 raw := by
      rw [BitVec.le_def, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
          Nat.mod_eq_of_lt hPadLt32, Nat.mod_eq_of_lt hRawLt32]
      exact hLe
    rw [BitVec.toNat_sub_of_le hLeBv, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
        Nat.mod_eq_of_lt hRawLt32, Nat.mod_eq_of_lt hPadLt32]
    simp only [decide_eq_true_eq]
    omega
  · have hLtBv : BitVec.ofNat 32 raw < BitVec.ofNat 32 pad := by
      rw [BitVec.lt_def, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
          Nat.mod_eq_of_lt hRawLt32, Nat.mod_eq_of_lt hPadLt32]
      omega
    rw [BitVec.toNat_sub_of_lt hLtBv, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
        Nat.mod_eq_of_lt hPadLt32, Nat.mod_eq_of_lt hRawLt32]
    have hBig : 2 ^ 32 - (pad - raw) ≥ dim := by omega
    simp only [decide_eq_true_eq]
    omega

/-- Flatten `5D` weight `[C_out, C_in_g, K_d, K_h, K_w]` directly into row-major `2D` `[C_out, K_patch]`. -/
def flattenWeight5dTo2d {α : Type} (cfg : Conv3dShape)
    (w5d : Nat → Nat → Nat → Nat → Nat → α) (cOut kPatch : Nat) : α :=
  let (icg, kd, kh, kw) := decode4DFromPair cfg.kD cfg.kH cfg.kW kPatch
  w5d cOut icg kd kh kw

/-- Row-major flat buffer indexing for `[C_out, C_in_g, K_d, K_h, K_w]` weights equals
    `2D` row-major `[C_out, K_patch]` indexing (`0` runtime weight repacking). -/
theorem conv3d_weight_row_major_5d_eq_2d (cfg : Conv3dShape)
    (cOut icg kd kh kw : Nat) :
    ((((cOut * cfg.cInPerGroup + icg) * cfg.kD + kd) * cfg.kH + kh) * cfg.kW + kw) =
      cOut * cfg.kPatch + encode4D cfg.kD cfg.kH cfg.kW icg kd kh kw := by
  unfold Conv3dShape.kPatch encode4D
  simp only [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]

/-- Zero-padded grouped `im2col` column map `col[g, bs, kPatch]` (`[G, B * S_out, K_patch]`). -/
def im2colCol {α : Type} (cfg : Conv3dShape) (zeroVal : α)
    (x : Nat → Nat → Nat → Nat → Nat → α)
    (g bs kPatch : Nat) : α :=
  let b := bs / cfg.sOut
  let s := bs % cfg.sOut
  let (od, oh, ow) := decode3DTopDown cfg.hOut cfg.wOut s
  let (icg, kd, kh, kw) := decode4DFromPair cfg.kD cfg.kH cfg.kW kPatch
  let (idInt, ihInt, iwInt) := conv3dInputCoords cfg od oh ow kd kh kw
  if conv3dCoordsInBounds cfg idInt ihInt iwInt then
    x b (g * cfg.cInPerGroup + icg) idInt.toNat ihInt.toNat iwInt.toNat
  else
    zeroVal

theorem im2colCol_access_in_bounds (cfg : Conv3dShape)
    (g bs kPatch : Nat)
    (hg : g < cfg.groups) (hbs : bs < cfg.bsTotal) (hk : kPatch < cfg.kPatch) :
    let b := bs / cfg.sOut
    let s := bs % cfg.sOut
    let (od, oh, ow) := decode3DTopDown cfg.hOut cfg.wOut s
    let (icg, kd, kh, kw) := decode4DFromPair cfg.kD cfg.kH cfg.kW kPatch
    let (idInt, ihInt, iwInt) := conv3dInputCoords cfg od oh ow kd kh kw
    b < cfg.batch ∧
    s < cfg.sOut ∧
    g * cfg.cInPerGroup + icg < cfg.cInTotal ∧
    (conv3dCoordsInBounds cfg idInt ihInt iwInt = true →
      idInt.toNat < cfg.dIn ∧ ihInt.toNat < cfg.hIn ∧ iwInt.toNat < cfg.wIn) := by
  have hbsPair := (encode2D_decode2D_bijection cfg.batch cfg.sOut).2 bs hbs
  have hk4 := (decode4D_bijection_and_divmod_chain cfg.cInPerGroup cfg.kD cfg.kH cfg.kW).2 kPatch hk
  unfold decode2D at hbsPair
  dsimp only at hk4 ⊢
  have hicg : (decode4DFromPair cfg.kD cfg.kH cfg.kW kPatch).1 < cfg.cInPerGroup := hk4.2.1
  have hcLt : g * cfg.cInPerGroup + (decode4DFromPair cfg.kD cfg.kH cfg.kW kPatch).1 < cfg.cInTotal := by
    unfold Conv3dShape.cInTotal
    have hLe : (g + 1) * cfg.cInPerGroup ≤ cfg.groups * cfg.cInPerGroup :=
      Nat.mul_le_mul_right cfg.cInPerGroup hg
    rw [Nat.add_mul, Nat.one_mul] at hLe
    omega
  refine ⟨hbsPair.1, hbsPair.2.1, hcLt, ?_⟩
  intro hBounds
  unfold conv3dCoordsInBounds coordInBounds at hBounds
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hBounds
  omega

/-- Direct `Conv3d` zero-padded pixel read at `(b, g, icg, od, oh, ow, kd, kh, kw)`. -/
def conv3dPaddedInput {α : Type} (cfg : Conv3dShape) (zeroVal : α)
    (x : Nat → Nat → Nat → Nat → Nat → α)
    (b g icg od oh ow kd kh kw : Nat) : α :=
  let (idInt, ihInt, iwInt) := conv3dInputCoords cfg od oh ow kd kh kw
  if conv3dCoordsInBounds cfg idInt ihInt iwInt then
    x b (g * cfg.cInPerGroup + icg) idInt.toNat ihInt.toNat iwInt.toNat
  else
    zeroVal

/-- Ordered row-major product list `[0 .. K_patch)` for direct `Conv3d` at `(b, g, mg, s)`. -/
def conv3dOrderedTermList {α : Type} (cfg : Conv3dShape) (zeroVal : α) (mulOp : α → α → α)
    (x : Nat → Nat → Nat → Nat → Nat → α)
    (w5d : Nat → Nat → Nat → Nat → Nat → α)
    (b g mg s : Nat) : List α :=
  let (od, oh, ow) := decode3DTopDown cfg.hOut cfg.wOut s
  (List.ofFn (fun icg : Fin cfg.cInPerGroup =>
    (List.ofFn (fun kd : Fin cfg.kD =>
      (List.ofFn (fun kh : Fin cfg.kH =>
        List.ofFn (fun kw : Fin cfg.kW =>
          mulOp
            (conv3dPaddedInput cfg zeroVal x b g icg.val od oh ow kd.val kh.val kw.val)
            (w5d (g * cfg.mOutPerGroup + mg) icg.val kd.val kh.val kw.val)
        ))).flatten
    )).flatten
  )).flatten

/-- Ordered product list `[0 .. K_patch)` for `im2col + GEMM` at `(g, bs, mg)`. -/
def im2colGemmTermList {α : Type} (cfg : Conv3dShape) (zeroVal : α) (mulOp : α → α → α)
    (x : Nat → Nat → Nat → Nat → Nat → α)
    (w5d : Nat → Nat → Nat → Nat → Nat → α)
    (g bs mg : Nat) : List α :=
  let col := im2colCol cfg zeroVal x g bs
  let w2d := flattenWeight5dTo2d cfg w5d
  List.ofFn (fun k : Fin cfg.kPatch =>
    mulOp (col k.val) (w2d (g * cfg.mOutPerGroup + mg) k.val))

/-- Direct `Conv3d` with an arbitrary ordered list reduction `reduce : List α -> β`. -/
def conv3dDirectOrdered {α β : Type} (cfg : Conv3dShape) (zeroVal : α) (mulOp : α → α → α)
    (reduce : List α → β)
    (x : Nat → Nat → Nat → Nat → Nat → α)
    (w5d : Nat → Nat → Nat → Nat → Nat → α)
    (b cOut s : Nat) : β :=
  let g := cOut / cfg.mOutPerGroup
  let mg := cOut % cfg.mOutPerGroup
  reduce (conv3dOrderedTermList cfg zeroVal mulOp x w5d b g mg s)

/-- `im2col + GEMM` producing `[G, B * S_out, M_g]` (`NHWC`) with arbitrary ordered reduction `reduce`. -/
def im2colGemmNhwcOrdered {α β : Type} (cfg : Conv3dShape) (zeroVal : α) (mulOp : α → α → α)
    (reduce : List α → β)
    (x : Nat → Nat → Nat → Nat → Nat → α)
    (w5d : Nat → Nat → Nat → Nat → Nat → α)
    (g bs mg : Nat) : β :=
  reduce (im2colGemmTermList cfg zeroVal mulOp x w5d g bs mg)

/-- Bijective `[G, B * S_out, M_g] -> [B, G * M_g, S_out]` (`NHWC -> NCHW`) transpose. -/
def nhwcToNchw {β : Type} (cfg : Conv3dShape) (yNhwc : Nat → Nat → Nat → β)
    (b cOut s : Nat) : β :=
  let g := cOut / cfg.mOutPerGroup
  let mg := cOut % cfg.mOutPerGroup
  let bs := b * cfg.sOut + s
  yNhwc g bs mg

/-- Inverse `[B, G * M_g, S_out] -> [G, B * S_out, M_g]` (`NCHW -> NHWC`) transpose. -/
def nchwToNhwc {β : Type} (cfg : Conv3dShape) (yNchw : Nat → Nat → Nat → β)
    (g bs mg : Nat) : β :=
  let b := bs / cfg.sOut
  let s := bs % cfg.sOut
  let cOut := g * cfg.mOutPerGroup + mg
  yNchw b cOut s

theorem nhwcToNchw_bijection {β : Type} (cfg : Conv3dShape) :
    (∀ (yNchw : Nat → Nat → Nat → β) (b cOut s : Nat),
      s < cfg.sOut →
      nhwcToNchw cfg (nchwToNhwc cfg yNchw) b cOut s = yNchw b cOut s) ∧
    (∀ (yNhwc : Nat → Nat → Nat → β) (g bs mg : Nat),
      mg < cfg.mOutPerGroup →
      nchwToNhwc cfg (nhwcToNchw cfg yNhwc) g bs mg = yNhwc g bs mg) ∧
    (∀ (g b s mg : Nat),
      g < cfg.groups → b < cfg.batch → s < cfg.sOut → mg < cfg.mOutPerGroup →
      encode3D cfg.bsTotal cfg.mOutPerGroup g (b * cfg.sOut + s) mg <
        cfg.groups * (cfg.bsTotal * cfg.mOutPerGroup) ∧
      encode3D cfg.cOutTotal cfg.sOut b (g * cfg.mOutPerGroup + mg) s <
        cfg.batch * (cfg.cOutTotal * cfg.sOut)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro yNchw b cOut s hs
    unfold nhwcToNchw nchwToNhwc
    have hSpos : 0 < cfg.sOut := by omega
    have hDivBs : (b * cfg.sOut + s) / cfg.sOut = b := by
      rw [Nat.mul_comm b cfg.sOut, Nat.mul_add_div hSpos, Nat.div_eq_of_lt hs, Nat.add_zero]
    have hModBs : (b * cfg.sOut + s) % cfg.sOut = s := by
      rw [Nat.mul_comm b cfg.sOut, Nat.mul_add_mod, Nat.mod_eq_of_lt hs]
    have hDivAddC : (cOut / cfg.mOutPerGroup) * cfg.mOutPerGroup + cOut % cfg.mOutPerGroup = cOut := by
      rw [Nat.mul_comm (cOut / cfg.mOutPerGroup) cfg.mOutPerGroup, Nat.div_add_mod]
    dsimp only
    rw [hDivBs, hModBs, hDivAddC]
  · intro yNhwc g bs mg hmg
    unfold nchwToNhwc nhwcToNchw
    have hMpos : 0 < cfg.mOutPerGroup := by omega
    have hDivC : (g * cfg.mOutPerGroup + mg) / cfg.mOutPerGroup = g := by
      rw [Nat.mul_comm g cfg.mOutPerGroup, Nat.mul_add_div hMpos, Nat.div_eq_of_lt hmg, Nat.add_zero]
    have hModC : (g * cfg.mOutPerGroup + mg) % cfg.mOutPerGroup = mg := by
      rw [Nat.mul_comm g cfg.mOutPerGroup, Nat.mul_add_mod, Nat.mod_eq_of_lt hmg]
    have hDivAddBs : (bs / cfg.sOut) * cfg.sOut + bs % cfg.sOut = bs := by
      rw [Nat.mul_comm (bs / cfg.sOut) cfg.sOut, Nat.div_add_mod]
    dsimp only
    rw [hDivC, hModC, hDivAddBs]
  · intro g b s mg hg hb hs hmg
    have hBsLt : b * cfg.sOut + s < cfg.bsTotal :=
      (encode2D_decode2D_bijection cfg.batch cfg.sOut).1 b s hb hs |>.1
    have hCOutLt : g * cfg.mOutPerGroup + mg < cfg.cOutTotal :=
      (encode2D_decode2D_bijection cfg.groups cfg.mOutPerGroup).1 g mg hg hmg |>.1
    exact ⟨(encode3D_decode3D_bijection cfg.groups cfg.bsTotal cfg.mOutPerGroup).1
             g (b * cfg.sOut + s) mg hg hBsLt hmg |>.1,
           (encode3D_decode3D_bijection cfg.batch cfg.cOutTotal cfg.sOut).1
             b (g * cfg.mOutPerGroup + mg) s hb hCOutLt hs |>.1⟩

/-! ## 4. Ordered List Flattening & `finSum` Decomposition Helpers -/

private theorem ofFn_cast_eq {α : Type} {m n : Nat} (h : m = n) (f : Fin m → α) :
    List.ofFn f = List.ofFn (fun i : Fin n => f ⟨i.val, Nat.lt_of_lt_of_eq i.isLt h.symm⟩) := by
  cases h
  rfl

private theorem pos_right_of_lt_mul {v A B : Nat} (h : v < A * B) : 0 < B :=
  Nat.pos_of_ne_zero (fun hB => by subst hB; rw [Nat.mul_zero] at h; omega)

private theorem flatten_append_singleton {α : Type} (xss : List (List α)) (ys : List α) :
    (xss ++ [ys]).flatten = xss.flatten ++ ys := by
  induction xss with
  | nil =>
    simp [List.flatten_cons, List.flatten_nil]
  | cons xs xss' ih =>
    simp [List.flatten_cons, ih, List.append_assoc]

private theorem append_congr {α : Type} {a₁ a₂ b₁ b₂ : List α} (h₁ : a₁ = a₂) (h₂ : b₁ = b₂) :
    a₁ ++ b₁ = a₂ ++ b₂ := by
  rw [h₁, h₂]

private theorem ofFn_add_split {α : Type} (m n : Nat) :
    ∀ (f : Fin (m + n) → α),
      List.ofFn f =
        List.ofFn (fun i : Fin m => f ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right m n)⟩) ++
        List.ofFn (fun j : Fin n => f ⟨m + j.val, Nat.add_lt_add_left j.isLt m⟩) := by
  induction n with
  | zero =>
    intro f
    rw [List.ofFn_zero, List.append_nil]
    apply congrArg List.ofFn
    funext i
    exact congrArg f (Fin.ext rfl)
  | succ n' ih =>
    intro f
    let g : Fin ((m + n') + 1) → α := f
    have h1 : List.ofFn g =
        List.ofFn (fun k : Fin (m + n') => g k.castSucc) ++ [g (Fin.last (m + n'))] := by
      rw [List.ofFn_succ_last]
    let r : Fin (n' + 1) → α := fun j => f ⟨m + j.val, Nat.add_lt_add_left j.isLt m⟩
    have h2 : List.ofFn r =
        List.ofFn (fun j : Fin n' => r j.castSucc) ++ [r (Fin.last n')] := by
      rw [List.ofFn_succ_last]
    change List.ofFn g =
      List.ofFn (fun i : Fin m => f ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right m (n' + 1))⟩) ++
      List.ofFn r
    rw [h1, ih (fun k : Fin (m + n') => g k.castSucc), List.append_assoc, h2]
    have hL :
        List.ofFn (fun i : Fin m => g (Fin.castSucc ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right m n')⟩)) =
        List.ofFn (fun i : Fin m => f ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right m (n' + 1))⟩) := by
      apply congrArg List.ofFn
      funext i
      exact congrArg f (Fin.ext rfl)
    have hM :
        List.ofFn (fun j : Fin n' => g (Fin.castSucc ⟨m + j.val, Nat.add_lt_add_left j.isLt m⟩)) =
        List.ofFn (fun j : Fin n' => r j.castSucc) := by
      apply congrArg List.ofFn
      funext j
      exact congrArg f (Fin.ext rfl)
    have hR : [g (Fin.last (m + n'))] = [r (Fin.last n')] := by
      apply congrArg (· :: [])
      exact congrArg f (Fin.ext rfl)
    rw [hL, hM, hR]

theorem flatten_ofFn_ofFn {α : Type} (A B : Nat) (f : Fin A → Fin B → α) :
    (List.ofFn (fun i : Fin A => List.ofFn (fun j : Fin B => f i j))).flatten =
      List.ofFn (fun k : Fin (A * B) =>
        f ⟨k.val / B, Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq k.isLt (Nat.mul_comm A B))⟩
          ⟨k.val % B, Nat.mod_lt k.val (pos_right_of_lt_mul k.isLt)⟩) := by
  revert f
  induction A with
  | zero =>
    intro f
    rw [ofFn_cast_eq (Nat.zero_mul B)]
    simp [List.ofFn_zero]
  | succ A' ih =>
    intro f
    have hMulSucc : (A' + 1) * B = A' * B + B := by
      rw [Nat.add_mul, Nat.one_mul]
    rw [List.ofFn_succ_last, flatten_append_singleton, ih (fun i j => f i.castSucc j)]
    rw [ofFn_cast_eq hMulSucc, ofFn_add_split (A' * B) B]
    refine append_congr ?_ ?_
    · apply congrArg List.ofFn
      funext k
      exact congr (congrArg f (Fin.ext rfl)) (Fin.ext rfl)
    · apply congrArg List.ofFn
      funext j
      have hjLt : j.val < B := j.isLt
      have hBPos : 0 < B := Nat.pos_of_ne_zero (fun h => by subst h; omega)
      have hDiv : (A' * B + j.val) / B = A' := by
        rw [Nat.mul_comm A' B, Nat.mul_add_div hBPos, Nat.div_eq_of_lt hjLt, Nat.add_zero]
      have hMod : (A' * B + j.val) % B = j.val := by
        rw [Nat.mul_comm A' B, Nat.mul_add_mod, Nat.mod_eq_of_lt hjLt]
      exact congr (congrArg f (Fin.ext hDiv.symm)) (Fin.ext hMod.symm)

theorem finSum_mul_split (A B : Nat) (f : Fin (A * B) → Int) :
    finSum (A * B) f =
      finSum A (fun i => finSum B (fun j =>
        f ⟨i.val * B + j.val,
           (encode2D_decode2D_bijection A B).1 i.val j.val i.isLt j.isLt |>.1⟩)) := by
  revert f
  induction A with
  | zero =>
    intro f
    rw [finSum_cast_eq (Nat.zero_mul B) f]
    rfl
  | succ A' ih =>
    intro f
    have hMulSucc : (A' + 1) * B = A' * B + B := by
      rw [Nat.add_mul, Nat.one_mul]
    rw [finSum_cast_eq hMulSucc f, finSum_split_add (A' * B) B]
    have hLeft : finSum (A' * B) (fun i => f ⟨i.val, Nat.lt_of_lt_of_eq (by omega : i.val < A' * B + B) hMulSucc.symm⟩) =
        finSum A' (fun i => finSum B (fun j =>
          f ⟨i.val * B + j.val,
             (encode2D_decode2D_bijection (A' + 1) B).1 i.val j.val (Nat.lt_succ_of_lt i.isLt) j.isLt |>.1⟩)) :=
      ih (fun i => f ⟨i.val, Nat.lt_of_lt_of_eq (by omega : i.val < A' * B + B) hMulSucc.symm⟩)
    have hRight : finSum B (fun j => f ⟨A' * B + j.val, Nat.lt_of_lt_of_eq (by omega : A' * B + j.val < A' * B + B) hMulSucc.symm⟩) =
        finSum B (fun j =>
          f ⟨A' * B + j.val,
             (encode2D_decode2D_bijection (A' + 1) B).1 A' j.val (Nat.lt_succ_self A') j.isLt |>.1⟩) := by
      apply finSum_congr
      intro j
      rfl
    rw [hLeft, hRight]
    rfl

theorem finSum_eq_list_foldl (n : Nat) (f : Fin n → Int) :
    finSum n f = (List.ofFn f).foldl (· + ·) 0 := by
  induction n with
  | zero =>
    simp [finSum, List.ofFn_zero]
  | succ m ih =>
    simp only [finSum]
    rw [List.ofFn_succ_last, List.foldl_append, List.foldl_cons, List.foldl_nil]
    have hCast : finSum m (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) =
        finSum m (fun i => f i.castSucc) := rfl
    rw [hCast, ih (fun i => f i.castSucc)]
    rfl

/-- Ordered reduction-list identity: for ANY value type `α`, ANY zero-padding sentinel `zeroVal`,
    and ANY binary product `mulOp` (no commutativity or associativity required), the flattened
    `[0 .. K_patch)` product list of direct `Conv3d` at `(b, g, mg, s)` is IDENTICAL
    element-for-element to `im2col + GEMM` at `(g, b * S_out + s, mg)`. -/
theorem conv3d_ordered_term_list_eq_im2col_gemm_list {α : Type}
    (cfg : Conv3dShape) (zeroVal : α) (mulOp : α → α → α)
    (x : Nat → Nat → Nat → Nat → Nat → α)
    (w5d : Nat → Nat → Nat → Nat → Nat → α)
    (b g mg s : Nat) (hs : s < cfg.sOut) :
    conv3dOrderedTermList cfg zeroVal mulOp x w5d b g mg s =
      im2colGemmTermList cfg zeroVal mulOp x w5d g (b * cfg.sOut + s) mg := by
  unfold conv3dOrderedTermList im2colGemmTermList im2colCol flattenWeight5dTo2d conv3dPaddedInput
  have hSpos : 0 < cfg.sOut := by omega
  have hDivBs : (b * cfg.sOut + s) / cfg.sOut = b := by
    rw [Nat.mul_comm b cfg.sOut, Nat.mul_add_div hSpos, Nat.div_eq_of_lt hs, Nat.add_zero]
  have hModBs : (b * cfg.sOut + s) % cfg.sOut = s := by
    rw [Nat.mul_comm b cfg.sOut, Nat.mul_add_mod, Nat.mod_eq_of_lt hs]
  dsimp only
  rw [hDivBs, hModBs]
  have hInner3 : ∀ (icg : Fin cfg.cInPerGroup) (kd : Fin cfg.kD),
      (List.ofFn (fun kh : Fin cfg.kH =>
        List.ofFn (fun kw : Fin cfg.kW =>
          mulOp
            (let p := conv3dInputCoords cfg
              (decode3DTopDown cfg.hOut cfg.wOut s).1
              (decode3DTopDown cfg.hOut cfg.wOut s).2.1
              (decode3DTopDown cfg.hOut cfg.wOut s).2.2
              kd.val kh.val kw.val
             if conv3dCoordsInBounds cfg p.1 p.2.1 p.2.2 then
               x b (g * cfg.cInPerGroup + icg.val) p.1.toNat p.2.1.toNat p.2.2.toNat
             else zeroVal)
            (w5d (g * cfg.mOutPerGroup + mg) icg.val kd.val kh.val kw.val)))).flatten =
      List.ofFn (fun k23 : Fin (cfg.kH * cfg.kW) =>
        mulOp
          (let p := conv3dInputCoords cfg
            (decode3DTopDown cfg.hOut cfg.wOut s).1
            (decode3DTopDown cfg.hOut cfg.wOut s).2.1
            (decode3DTopDown cfg.hOut cfg.wOut s).2.2
            kd.val (k23.val / cfg.kW) (k23.val % cfg.kW)
           if conv3dCoordsInBounds cfg p.1 p.2.1 p.2.2 then
             x b (g * cfg.cInPerGroup + icg.val) p.1.toNat p.2.1.toNat p.2.2.toNat
           else zeroVal)
          (w5d (g * cfg.mOutPerGroup + mg) icg.val kd.val (k23.val / cfg.kW) (k23.val % cfg.kW))) := by
    intro icg kd
    exact flatten_ofFn_ofFn cfg.kH cfg.kW _
  have hInner2 : ∀ icg : Fin cfg.cInPerGroup,
      (List.ofFn (fun kd : Fin cfg.kD =>
        (List.ofFn (fun kh : Fin cfg.kH =>
          List.ofFn (fun kw : Fin cfg.kW =>
            mulOp
              (let p := conv3dInputCoords cfg
                (decode3DTopDown cfg.hOut cfg.wOut s).1
                (decode3DTopDown cfg.hOut cfg.wOut s).2.1
                (decode3DTopDown cfg.hOut cfg.wOut s).2.2
                kd.val kh.val kw.val
               if conv3dCoordsInBounds cfg p.1 p.2.1 p.2.2 then
                 x b (g * cfg.cInPerGroup + icg.val) p.1.toNat p.2.1.toNat p.2.2.toNat
               else zeroVal)
              (w5d (g * cfg.mOutPerGroup + mg) icg.val kd.val kh.val kw.val)))).flatten)).flatten =
      List.ofFn (fun k123 : Fin (cfg.kD * (cfg.kH * cfg.kW)) =>
        let rem := k123.val % (cfg.kH * cfg.kW)
        mulOp
          (let p := conv3dInputCoords cfg
            (decode3DTopDown cfg.hOut cfg.wOut s).1
            (decode3DTopDown cfg.hOut cfg.wOut s).2.1
            (decode3DTopDown cfg.hOut cfg.wOut s).2.2
            (k123.val / (cfg.kH * cfg.kW)) (rem / cfg.kW) (rem % cfg.kW)
           if conv3dCoordsInBounds cfg p.1 p.2.1 p.2.2 then
             x b (g * cfg.cInPerGroup + icg.val) p.1.toNat p.2.1.toNat p.2.2.toNat
           else zeroVal)
          (w5d (g * cfg.mOutPerGroup + mg) icg.val
            (k123.val / (cfg.kH * cfg.kW)) (rem / cfg.kW) (rem % cfg.kW))) := by
    intro icg
    have hMap : List.ofFn (fun kd : Fin cfg.kD =>
        (List.ofFn (fun kh : Fin cfg.kH =>
          List.ofFn (fun kw : Fin cfg.kW =>
            mulOp
              (let p := conv3dInputCoords cfg
                (decode3DTopDown cfg.hOut cfg.wOut s).1
                (decode3DTopDown cfg.hOut cfg.wOut s).2.1
                (decode3DTopDown cfg.hOut cfg.wOut s).2.2
                kd.val kh.val kw.val
               if conv3dCoordsInBounds cfg p.1 p.2.1 p.2.2 then
                 x b (g * cfg.cInPerGroup + icg.val) p.1.toNat p.2.1.toNat p.2.2.toNat
               else zeroVal)
              (w5d (g * cfg.mOutPerGroup + mg) icg.val kd.val kh.val kw.val)))).flatten) =
        List.ofFn (fun kd : Fin cfg.kD =>
          List.ofFn (fun k23 : Fin (cfg.kH * cfg.kW) =>
            mulOp
              (let p := conv3dInputCoords cfg
                (decode3DTopDown cfg.hOut cfg.wOut s).1
                (decode3DTopDown cfg.hOut cfg.wOut s).2.1
                (decode3DTopDown cfg.hOut cfg.wOut s).2.2
                kd.val (k23.val / cfg.kW) (k23.val % cfg.kW)
               if conv3dCoordsInBounds cfg p.1 p.2.1 p.2.2 then
                 x b (g * cfg.cInPerGroup + icg.val) p.1.toNat p.2.1.toNat p.2.2.toNat
               else zeroVal)
              (w5d (g * cfg.mOutPerGroup + mg) icg.val kd.val (k23.val / cfg.kW) (k23.val % cfg.kW)))) := by
      apply congrArg List.ofFn
      funext kd
      exact hInner3 icg kd
    rw [hMap]
    exact flatten_ofFn_ofFn cfg.kD (cfg.kH * cfg.kW) _
  have hOuter :
      (List.ofFn (fun icg : Fin cfg.cInPerGroup =>
        (List.ofFn (fun kd : Fin cfg.kD =>
          (List.ofFn (fun kh : Fin cfg.kH =>
            List.ofFn (fun kw : Fin cfg.kW =>
              mulOp
                (let p := conv3dInputCoords cfg
                  (decode3DTopDown cfg.hOut cfg.wOut s).1
                  (decode3DTopDown cfg.hOut cfg.wOut s).2.1
                  (decode3DTopDown cfg.hOut cfg.wOut s).2.2
                  kd.val kh.val kw.val
                 if conv3dCoordsInBounds cfg p.1 p.2.1 p.2.2 then
                   x b (g * cfg.cInPerGroup + icg.val) p.1.toNat p.2.1.toNat p.2.2.toNat
                 else zeroVal)
                (w5d (g * cfg.mOutPerGroup + mg) icg.val kd.val kh.val kw.val)))).flatten)).flatten)).flatten =
      List.ofFn (fun k : Fin (cfg.cInPerGroup * (cfg.kD * (cfg.kH * cfg.kW))) =>
        let rem1 := k.val % (cfg.kD * (cfg.kH * cfg.kW))
        let rem2 := rem1 % (cfg.kH * cfg.kW)
        mulOp
          (let p := conv3dInputCoords cfg
            (decode3DTopDown cfg.hOut cfg.wOut s).1
            (decode3DTopDown cfg.hOut cfg.wOut s).2.1
            (decode3DTopDown cfg.hOut cfg.wOut s).2.2
            (rem1 / (cfg.kH * cfg.kW)) (rem2 / cfg.kW) (rem2 % cfg.kW)
           if conv3dCoordsInBounds cfg p.1 p.2.1 p.2.2 then
             x b (g * cfg.cInPerGroup + k.val / (cfg.kD * (cfg.kH * cfg.kW)))
               p.1.toNat p.2.1.toNat p.2.2.toNat
           else zeroVal)
          (w5d (g * cfg.mOutPerGroup + mg)
            (k.val / (cfg.kD * (cfg.kH * cfg.kW)))
            (rem1 / (cfg.kH * cfg.kW)) (rem2 / cfg.kW) (rem2 % cfg.kW))) := by
    have hMap : List.ofFn (fun icg : Fin cfg.cInPerGroup =>
        (List.ofFn (fun kd : Fin cfg.kD =>
          (List.ofFn (fun kh : Fin cfg.kH =>
            List.ofFn (fun kw : Fin cfg.kW =>
              mulOp
                (let p := conv3dInputCoords cfg
                  (decode3DTopDown cfg.hOut cfg.wOut s).1
                  (decode3DTopDown cfg.hOut cfg.wOut s).2.1
                  (decode3DTopDown cfg.hOut cfg.wOut s).2.2
                  kd.val kh.val kw.val
                 if conv3dCoordsInBounds cfg p.1 p.2.1 p.2.2 then
                   x b (g * cfg.cInPerGroup + icg.val) p.1.toNat p.2.1.toNat p.2.2.toNat
                 else zeroVal)
                (w5d (g * cfg.mOutPerGroup + mg) icg.val kd.val kh.val kw.val)))).flatten)).flatten) =
        List.ofFn (fun icg : Fin cfg.cInPerGroup =>
          List.ofFn (fun k123 : Fin (cfg.kD * (cfg.kH * cfg.kW)) =>
            let rem := k123.val % (cfg.kH * cfg.kW)
            mulOp
              (let p := conv3dInputCoords cfg
                (decode3DTopDown cfg.hOut cfg.wOut s).1
                (decode3DTopDown cfg.hOut cfg.wOut s).2.1
                (decode3DTopDown cfg.hOut cfg.wOut s).2.2
                (k123.val / (cfg.kH * cfg.kW)) (rem / cfg.kW) (rem % cfg.kW)
               if conv3dCoordsInBounds cfg p.1 p.2.1 p.2.2 then
                 x b (g * cfg.cInPerGroup + icg.val) p.1.toNat p.2.1.toNat p.2.2.toNat
               else zeroVal)
              (w5d (g * cfg.mOutPerGroup + mg) icg.val
                (k123.val / (cfg.kH * cfg.kW)) (rem / cfg.kW) (rem % cfg.kW)))) := by
      apply congrArg List.ofFn
      funext icg
      exact hInner2 icg
    rw [hMap]
    exact flatten_ofFn_ofFn cfg.cInPerGroup (cfg.kD * (cfg.kH * cfg.kW)) _
  exact hOuter

/-- Arbitrary ordered reduction equivalence (covers IEEE-754 non-associative `fp32` / `bf16` /
    sticky-accumulator reductions identically): direct `Conv3d` equals
    `nhwcToNchw (im2colGemmNhwcOrdered)` across every reduction function `reduce : List α -> β`. -/
theorem conv3d_ordered_reduction_eq_nhwc_to_nchw {α β : Type}
    (cfg : Conv3dShape) (zeroVal : α) (mulOp : α → α → α) (reduce : List α → β)
    (x : Nat → Nat → Nat → Nat → Nat → α)
    (w5d : Nat → Nat → Nat → Nat → Nat → α)
    (b cOut s : Nat) (hs : s < cfg.sOut) :
    conv3dDirectOrdered cfg zeroVal mulOp reduce x w5d b cOut s =
      nhwcToNchw cfg (im2colGemmNhwcOrdered cfg zeroVal mulOp reduce x w5d) b cOut s := by
  unfold conv3dDirectOrdered nhwcToNchw im2colGemmNhwcOrdered
  dsimp only
  rw [conv3d_ordered_term_list_eq_im2col_gemm_list cfg zeroVal mulOp x w5d b _ _ s hs]

/-! ## 5. Exact `3D` Grouped Convolution == `im2col` + `2D` `GEMM` + `NHWC -> NCHW` -/

/-- Direct `3D` grouped convolution over `Int` (`finSum` over `(icg, kd, kh, kw)`, skipping
    out-of-bounds coordinates). -/
def conv3dDirectInt (cfg : Conv3dShape)
    (x : Nat → Nat → Nat → Nat → Nat → Int)
    (w5d : Nat → Nat → Nat → Nat → Nat → Int)
    (b cOut s : Nat) : Int :=
  let g := cOut / cfg.mOutPerGroup
  let mg := cOut % cfg.mOutPerGroup
  let (od, oh, ow) := decode3DTopDown cfg.hOut cfg.wOut s
  finSum cfg.cInPerGroup (fun icg =>
    finSum cfg.kD (fun kd =>
      finSum cfg.kH (fun kh =>
        finSum cfg.kW (fun kw =>
          let (idInt, ihInt, iwInt) := conv3dInputCoords cfg od oh ow kd.val kh.val kw.val
          if conv3dCoordsInBounds cfg idInt ihInt iwInt then
            x b (g * cfg.cInPerGroup + icg.val) idInt.toNat ihInt.toNat iwInt.toNat *
              w5d (g * cfg.mOutPerGroup + mg) icg.val kd.val kh.val kw.val
          else
            0))))

/-- `im2col + GEMM` over `Int` producing `[G, B * S_out, M_g]` (`NHWC`). -/
def im2colGemmNhwcInt (cfg : Conv3dShape)
    (x : Nat → Nat → Nat → Nat → Nat → Int)
    (w5d : Nat → Nat → Nat → Nat → Nat → Int)
    (g bs mg : Nat) : Int :=
  let col := im2colCol cfg (0 : Int) x g bs
  let w2d := flattenWeight5dTo2d cfg w5d
  finSum cfg.kPatch (fun k =>
    col k.val * w2d (g * cfg.mOutPerGroup + mg) k.val)

/-- Primary Theorem 2A: Exact `3D` grouped convolution == zero-padded `im2col` + row-major `2D`
    matrix multiplication + bijective `[G, B * S_out, M_g] -> [B, G * M_g, S_out]` transpose.
    Establishes equality simultaneously for:
      1. Direct nested `(icg, kd, kh, kw)` `Int` summation with skipped out-of-bounds branches,
      2. `nhwcToNchw (im2colGemmNhwcInt X W)`,
      3. Ordered `List.ofFn` reduction (`foldl (· + ·) 0` and any arbitrary `reduce : List α -> β`),
      4. `5D -> 2D` row-major weight flattening (`0` runtime weight permutation), and
      5. `nhwcToNchw <-> nchwToNhwc` bijectivity. -/
theorem conv3d_im2col_gemm_transpose_exact_equivalence (cfg : Conv3dShape)
    (x : Nat → Nat → Nat → Nat → Nat → Int)
    (w5d : Nat → Nat → Nat → Nat → Nat → Int)
    (b cOut s : Nat) (hs : s < cfg.sOut) :
    conv3dDirectInt cfg x w5d b cOut s =
      nhwcToNchw cfg (im2colGemmNhwcInt cfg x w5d) b cOut s ∧
    conv3dDirectInt cfg x w5d b cOut s =
      conv3dDirectOrdered cfg (0 : Int) (· * ·) (List.foldl (· + ·) 0) x w5d b cOut s ∧
    nhwcToNchw cfg (im2colGemmNhwcInt cfg x w5d) b cOut s =
      nhwcToNchw cfg (im2colGemmNhwcOrdered cfg (0 : Int) (· * ·) (List.foldl (· + ·) 0) x w5d) b cOut s := by
  have hSpos : 0 < cfg.sOut := by omega
  have hDivBs : (b * cfg.sOut + s) / cfg.sOut = b := by
    rw [Nat.mul_comm b cfg.sOut, Nat.mul_add_div hSpos, Nat.div_eq_of_lt hs, Nat.add_zero]
  have hModBs : (b * cfg.sOut + s) % cfg.sOut = s := by
    rw [Nat.mul_comm b cfg.sOut, Nat.mul_add_mod, Nat.mod_eq_of_lt hs]
  have hMain : conv3dDirectInt cfg x w5d b cOut s =
      nhwcToNchw cfg (im2colGemmNhwcInt cfg x w5d) b cOut s := by
    unfold conv3dDirectInt nhwcToNchw im2colGemmNhwcInt Conv3dShape.kPatch
    dsimp only
    rw [finSum_mul_split cfg.cInPerGroup (cfg.kD * (cfg.kH * cfg.kW))]
    apply finSum_congr
    intro icg
    rw [finSum_mul_split cfg.kD (cfg.kH * cfg.kW)]
    apply finSum_congr
    intro kd
    rw [finSum_mul_split cfg.kH cfg.kW]
    apply finSum_congr
    intro kh
    apply finSum_congr
    intro kw
    have hFlatEq : icg.val * (cfg.kD * (cfg.kH * cfg.kW)) +
        (kd.val * (cfg.kH * cfg.kW) + (kh.val * cfg.kW + kw.val)) =
        encode4D cfg.kD cfg.kH cfg.kW icg.val kd.val kh.val kw.val := by
      unfold encode4D
      simp only [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]
    have hDec : decode4DFromPair cfg.kD cfg.kH cfg.kW
        (encode4D cfg.kD cfg.kH cfg.kW icg.val kd.val kh.val kw.val) =
        (icg.val, kd.val, kh.val, kw.val) :=
      (decode4D_bijection_and_divmod_chain cfg.cInPerGroup cfg.kD cfg.kH cfg.kW).1
        icg.val kd.val kh.val kw.val icg.isLt kd.isLt kh.isLt kw.isLt |>.2.1
    unfold im2colCol flattenWeight5dTo2d
    dsimp only
    rw [hDivBs, hModBs, hFlatEq, hDec]
    dsimp only
    by_cases hIn : conv3dCoordsInBounds cfg
        (conv3dInputCoords cfg
          (decode3DTopDown cfg.hOut cfg.wOut s).1
          (decode3DTopDown cfg.hOut cfg.wOut s).2.1
          (decode3DTopDown cfg.hOut cfg.wOut s).2.2
          kd.val kh.val kw.val).1
        (conv3dInputCoords cfg
          (decode3DTopDown cfg.hOut cfg.wOut s).1
          (decode3DTopDown cfg.hOut cfg.wOut s).2.1
          (decode3DTopDown cfg.hOut cfg.wOut s).2.2
          kd.val kh.val kw.val).2.1
        (conv3dInputCoords cfg
          (decode3DTopDown cfg.hOut cfg.wOut s).1
          (decode3DTopDown cfg.hOut cfg.wOut s).2.1
          (decode3DTopDown cfg.hOut cfg.wOut s).2.2
          kd.val kh.val kw.val).2.2 = true
    · simp only [hIn, ↓reduceIte]
    · simp only [hIn, Bool.false_eq_true, ↓reduceIte, Int.zero_mul]
  have hListEq : nhwcToNchw cfg (im2colGemmNhwcInt cfg x w5d) b cOut s =
      nhwcToNchw cfg (im2colGemmNhwcOrdered cfg (0 : Int) (· * ·) (List.foldl (· + ·) 0) x w5d) b cOut s := by
    unfold nhwcToNchw im2colGemmNhwcInt im2colGemmNhwcOrdered im2colGemmTermList
    dsimp only
    exact finSum_eq_list_foldl cfg.kPatch _
  have hOrdEq := conv3d_ordered_reduction_eq_nhwc_to_nchw cfg (0 : Int) (· * ·) (List.foldl (· + ·) 0) x w5d b cOut s hs
  refine ⟨hMain, ?_, hListEq⟩
  rw [hMain, hListEq, ← hOrdEq]

/-- Single-group (`G = 1`) `NHWC` `[B, S_out, C_out] -> NCHW [B, C_out, S_out]` specialization. -/
theorem conv3d_nhwc_1group_eq (cfg : Conv3dShape) (hG : cfg.groups = 1)
    (x : Nat → Nat → Nat → Nat → Nat → Int)
    (w5d : Nat → Nat → Nat → Nat → Nat → Int)
    (b cOut s : Nat) (hc : cOut < cfg.cOutTotal) (hs : s < cfg.sOut) :
    conv3dDirectInt cfg x w5d b cOut s =
      im2colGemmNhwcInt cfg x w5d 0 (b * cfg.sOut + s) cOut := by
  have hcLtM : cOut < cfg.mOutPerGroup := by
    unfold Conv3dShape.cOutTotal at hc
    rw [hG, Nat.one_mul] at hc
    exact hc
  have hMain := (conv3d_im2col_gemm_transpose_exact_equivalence cfg x w5d b cOut s hs).1
  unfold nhwcToNchw at hMain
  dsimp only at hMain
  rw [Nat.div_eq_of_lt hcLtM, Nat.mod_eq_of_lt hcLtM] at hMain
  exact hMain

/-! ## 6. Exact `Conv1d` and `Conv2d` Specializations of `Conv3d` -/

/-- Canonical `Conv1d` embedding into `Conv3d` (`dIn = dOut = kD = hIn = hOut = kH = 1`,
    `padD = padH = 0`, `strideD = strideH = 1`, `dilD = dilH = 1`). -/
def conv1dToConv3dShape (batch groups cInPerGroup mOutPerGroup wIn wOut kW strideW padW dilW : Nat) :
    Conv3dShape where
  batch := batch
  groups := groups
  cInPerGroup := cInPerGroup
  mOutPerGroup := mOutPerGroup
  dIn := 1
  hIn := 1
  wIn := wIn
  dOut := 1
  hOut := 1
  wOut := wOut
  kD := 1
  kH := 1
  kW := kW
  strideD := 1
  strideH := 1
  strideW := strideW
  padD := 0
  padH := 0
  padW := padW
  dilD := 1
  dilH := 1
  dilW := dilW

/-- Direct grouped `1D` convolution `[B, G * C_in_g, W_in] -> [B, G * M_g, W_out]`. -/
def conv1dDirectInt (_groups cInPerGroup mOutPerGroup wIn kW strideW padW dilW : Nat)
    (x1d : Nat → Nat → Nat → Int) (w3d : Nat → Nat → Nat → Int)
    (b cOut ow : Nat) : Int :=
  let g := cOut / mOutPerGroup
  let mg := cOut % mOutPerGroup
  finSum cInPerGroup (fun icg =>
    finSum kW (fun kw =>
      let iwInt : Int := (ow : Int) * (strideW : Int) + (kw.val : Int) * (dilW : Int) - (padW : Int)
      if coordInBounds iwInt wIn then
        x1d b (g * cInPerGroup + icg.val) iwInt.toNat *
          w3d (g * mOutPerGroup + mg) icg.val kw.val
      else
        0))

theorem conv3d_subsumes_conv1d_exact
    (batch groups cInPerGroup mOutPerGroup wIn wOut kW strideW padW dilW : Nat)
    (x1d : Nat → Nat → Nat → Int) (w3d : Nat → Nat → Nat → Int)
    (b cOut ow : Nat) (how : ow < wOut) :
    let cfg := conv1dToConv3dShape batch groups cInPerGroup mOutPerGroup wIn wOut kW strideW padW dilW
    let x5d : Nat → Nat → Nat → Nat → Nat → Int := fun bb cc _ _ iw => x1d bb cc iw
    let w5d : Nat → Nat → Nat → Nat → Nat → Int := fun co icg _ _ kw => w3d co icg kw
    conv3dDirectInt cfg x5d w5d b cOut ow =
      conv1dDirectInt groups cInPerGroup mOutPerGroup wIn kW strideW padW dilW x1d w3d b cOut ow ∧
    nhwcToNchw cfg (im2colGemmNhwcInt cfg x5d w5d) b cOut ow =
      conv1dDirectInt groups cInPerGroup mOutPerGroup wIn kW strideW padW dilW x1d w3d b cOut ow := by
  intro cfg x5d w5d
  have hsOut : cfg.sOut = wOut := by
    simp [cfg, conv1dToConv3dShape, Conv3dShape.sOut]
  have hsLt : ow < cfg.sOut := by rw [hsOut]; exact how
  have hDec : decode3DTopDown cfg.hOut cfg.wOut ow = (0, 0, ow) := by
    unfold decode3DTopDown
    have hH : cfg.hOut = 1 := rfl
    have hW : cfg.wOut = wOut := rfl
    dsimp only
    rw [hH, hW, Nat.one_mul, Nat.div_eq_of_lt how, Nat.mod_eq_of_lt how, Nat.div_eq_of_lt how,
        Nat.mod_eq_of_lt how]
  have hConvEq : conv3dDirectInt cfg x5d w5d b cOut ow =
      conv1dDirectInt groups cInPerGroup mOutPerGroup wIn kW strideW padW dilW x1d w3d b cOut ow := by
    unfold conv3dDirectInt conv1dDirectInt
    dsimp only
    rw [hDec]
    apply finSum_congr
    intro icg
    have hKd1 : cfg.kD = 1 := rfl
    have hKh1 : cfg.kH = 1 := rfl
    rw [hKd1, hKh1]
    simp only [finSum, Int.zero_add]
    apply finSum_congr
    intro kw
    have hBounds0 : coordInBounds ((0 : Int) * 1 + (0 : Int) * 1 - (0 : Int)) 1 = true := by
      unfold coordInBounds
      decide
    have hCoords : conv3dCoordsInBounds cfg
        (conv3dInputCoords cfg 0 0 ow 0 0 kw.val).1
        (conv3dInputCoords cfg 0 0 ow 0 0 kw.val).2.1
        (conv3dInputCoords cfg 0 0 ow 0 0 kw.val).2.2 =
        coordInBounds ((ow : Int) * (strideW : Int) + (kw.val : Int) * (dilW : Int) - (padW : Int)) wIn := by
      unfold conv3dCoordsInBounds conv3dInputCoords
      change (coordInBounds ((0 : Int) * 1 + (0 : Int) * 1 - 0) 1 &&
          coordInBounds ((0 : Int) * 1 + (0 : Int) * 1 - 0) 1 &&
          coordInBounds ((ow : Int) * (strideW : Int) + (kw.val : Int) * (dilW : Int) - (padW : Int)) wIn) = _
      rw [hBounds0]
      simp [Bool.true_and]
    rw [hCoords]
    by_cases hIn : coordInBounds ((ow : Int) * (strideW : Int) + (kw.val : Int) * (dilW : Int) - (padW : Int)) wIn = true
    · simp only [hIn, ↓reduceIte]
      rfl
    · simp only [hIn, Bool.false_eq_true, ↓reduceIte]
  have hMain := (conv3d_im2col_gemm_transpose_exact_equivalence cfg x5d w5d b cOut ow hsLt).1
  refine ⟨hConvEq, ?_⟩
  rw [← hMain, hConvEq]

/-- Canonical `Conv2d` embedding into `Conv3d` (`dIn = dOut = kD = 1`,
    `padD = 0`, `strideD = 1`, `dilD = 1`). -/
def conv2dToConv3dShape (batch groups cInPerGroup mOutPerGroup hIn wIn hOut wOut
    kH kW strideH strideW padH padW dilH dilW : Nat) : Conv3dShape where
  batch := batch
  groups := groups
  cInPerGroup := cInPerGroup
  mOutPerGroup := mOutPerGroup
  dIn := 1
  hIn := hIn
  wIn := wIn
  dOut := 1
  hOut := hOut
  wOut := wOut
  kD := 1
  kH := kH
  kW := kW
  strideD := 1
  strideH := strideH
  strideW := strideW
  padD := 0
  padH := padH
  padW := padW
  dilD := 1
  dilH := dilH
  dilW := dilW

/-- Direct grouped `2D` convolution `[B, G * C_in_g, H_in, W_in] -> [B, G * M_g, H_out * W_out]`. -/
def conv2dDirectInt (_groups cInPerGroup mOutPerGroup hIn wIn _hOut wOut
    kH kW strideH strideW padH padW dilH dilW : Nat)
    (x2d : Nat → Nat → Nat → Nat → Int) (w4d : Nat → Nat → Nat → Nat → Int)
    (b cOut s : Nat) : Int :=
  let g := cOut / mOutPerGroup
  let mg := cOut % mOutPerGroup
  let (oh, ow) := decode2D wOut s
  finSum cInPerGroup (fun icg =>
    finSum kH (fun kh =>
      finSum kW (fun kw =>
        let ihInt : Int := (oh : Int) * (strideH : Int) + (kh.val : Int) * (dilH : Int) - (padH : Int)
        let iwInt : Int := (ow : Int) * (strideW : Int) + (kw.val : Int) * (dilW : Int) - (padW : Int)
        if coordInBounds ihInt hIn && coordInBounds iwInt wIn then
          x2d b (g * cInPerGroup + icg.val) ihInt.toNat iwInt.toNat *
            w4d (g * mOutPerGroup + mg) icg.val kh.val kw.val
        else
          0)))

theorem conv3d_subsumes_conv2d_exact
    (batch groups cInPerGroup mOutPerGroup hIn wIn hOut wOut
     kH kW strideH strideW padH padW dilH dilW : Nat)
    (x2d : Nat → Nat → Nat → Nat → Int) (w4d : Nat → Nat → Nat → Nat → Int)
    (b cOut s : Nat) (hs : s < hOut * wOut) :
    let cfg := conv2dToConv3dShape batch groups cInPerGroup mOutPerGroup hIn wIn hOut wOut
      kH kW strideH strideW padH padW dilH dilW
    let x5d : Nat → Nat → Nat → Nat → Nat → Int := fun bb cc _ ih iw => x2d bb cc ih iw
    let w5d : Nat → Nat → Nat → Nat → Nat → Int := fun co icg _ kh kw => w4d co icg kh kw
    conv3dDirectInt cfg x5d w5d b cOut s =
      conv2dDirectInt groups cInPerGroup mOutPerGroup hIn wIn hOut wOut
        kH kW strideH strideW padH padW dilH dilW x2d w4d b cOut s ∧
    nhwcToNchw cfg (im2colGemmNhwcInt cfg x5d w5d) b cOut s =
      conv2dDirectInt groups cInPerGroup mOutPerGroup hIn wIn hOut wOut
        kH kW strideH strideW padH padW dilH dilW x2d w4d b cOut s := by
  intro cfg x5d w5d
  have hsOut : cfg.sOut = hOut * wOut := by
    simp [cfg, conv2dToConv3dShape, Conv3dShape.sOut]
  have hsLt : s < cfg.sOut := by rw [hsOut]; exact hs
  have hDec : decode3DTopDown cfg.hOut cfg.wOut s = (0, (decode2D wOut s).1, (decode2D wOut s).2) := by
    unfold decode3DTopDown decode2D
    have hH : cfg.hOut = hOut := rfl
    have hW : cfg.wOut = wOut := rfl
    rw [hH, hW, Nat.div_eq_of_lt hs, Nat.mod_eq_of_lt hs]
  have hConvEq : conv3dDirectInt cfg x5d w5d b cOut s =
      conv2dDirectInt groups cInPerGroup mOutPerGroup hIn wIn hOut wOut
        kH kW strideH strideW padH padW dilH dilW x2d w4d b cOut s := by
    unfold conv3dDirectInt conv2dDirectInt
    dsimp only
    rw [hDec]
    apply finSum_congr
    intro icg
    have hKd1 : cfg.kD = 1 := rfl
    rw [hKd1]
    simp only [finSum, Int.zero_add]
    apply finSum_congr
    intro kh
    apply finSum_congr
    intro kw
    have hBounds0 : coordInBounds ((0 : Int) * 1 + (0 : Int) * 1 - (0 : Int)) 1 = true := by
      unfold coordInBounds
      decide
    have hCoords : conv3dCoordsInBounds cfg
        (conv3dInputCoords cfg 0 (decode2D wOut s).1 (decode2D wOut s).2 0 kh.val kw.val).1
        (conv3dInputCoords cfg 0 (decode2D wOut s).1 (decode2D wOut s).2 0 kh.val kw.val).2.1
        (conv3dInputCoords cfg 0 (decode2D wOut s).1 (decode2D wOut s).2 0 kh.val kw.val).2.2 =
        (coordInBounds (((decode2D wOut s).1 : Int) * (strideH : Int) + (kh.val : Int) * (dilH : Int) - (padH : Int)) hIn &&
         coordInBounds (((decode2D wOut s).2 : Int) * (strideW : Int) + (kw.val : Int) * (dilW : Int) - (padW : Int)) wIn) := by
      unfold conv3dCoordsInBounds conv3dInputCoords
      change (coordInBounds ((0 : Int) * 1 + (0 : Int) * 1 - 0) 1 &&
          coordInBounds (((decode2D wOut s).1 : Int) * (strideH : Int) + (kh.val : Int) * (dilH : Int) - (padH : Int)) hIn &&
          coordInBounds (((decode2D wOut s).2 : Int) * (strideW : Int) + (kw.val : Int) * (dilW : Int) - (padW : Int)) wIn) = _
      rw [hBounds0]
      simp [Bool.true_and]
    rw [hCoords]
    by_cases hIn : (coordInBounds (((decode2D wOut s).1 : Int) * (strideH : Int) + (kh.val : Int) * (dilH : Int) - (padH : Int)) hIn &&
        coordInBounds (((decode2D wOut s).2 : Int) * (strideW : Int) + (kw.val : Int) * (dilW : Int) - (padW : Int)) wIn) = true
    · simp only [hIn, ↓reduceIte]
      rfl
    · simp only [hIn, Bool.false_eq_true, ↓reduceIte]
  have hMain := (conv3d_im2col_gemm_transpose_exact_equivalence cfg x5d w5d b cOut s hsLt).1
  refine ⟨hConvEq, ?_⟩
  rw [← hMain, hConvEq]

/-! ## 7. Non-Overlapping `patch_embed` In-Bounds & `1:1` Spatial Partition -/

/-- Single-axis non-overlapping patch-embedding lemma (`pad = 0, dil = 1, stride = k, S * k <= Dim_in`):
    every `(ox, kx) in [0..S) x [0..k)` maps strictly inside `[0..S*k) <= [0..Dim_in)` with
    zero padding never triggered, and `(ox, kx) <-> ox * k + kx` is a `1:1` bijection. -/
theorem patchEmbedAxis_in_bounds_and_bijection (sOut k dimIn : Nat)
    (_hkPos : 1 ≤ k) (hFits : sOut * k ≤ dimIn) :
    (∀ ox kx : Nat, ox < sOut → kx < k →
      let ixInt : Int := (ox : Int) * (k : Int) + (kx : Int) * (1 : Int) - (0 : Int)
      coordInBounds ixInt dimIn = true ∧
      ixInt.toNat = ox * k + kx ∧
      ox * k + kx < sOut * k ∧
      (ox * k + kx) / k = ox ∧
      (ox * k + kx) % k = kx) ∧
    (∀ ix : Nat, ix < sOut * k →
      ix / k < sOut ∧
      ix % k < k ∧
      (ix / k) * k + (ix % k) = ix) := by
  have hBij := encode2D_decode2D_bijection sOut k
  constructor
  · intro ox kx hox hkx
    have hFwd := hBij.1 ox kx hox hkx
    unfold encode2D decode2D at hFwd
    have hDiv : (ox * k + kx) / k = ox := congrArg Prod.fst hFwd.2
    have hMod : (ox * k + kx) % k = kx := congrArg Prod.snd hFwd.2
    have hLtDim : ox * k + kx < dimIn := Nat.lt_of_lt_of_le hFwd.1 hFits
    have hIntEq : (ox : Int) * (k : Int) + (kx : Int) * (1 : Int) - (0 : Int) = ((ox * k + kx : Nat) : Int) := by
      omega
    have hIn : coordInBounds ((ox : Int) * (k : Int) + (kx : Int) * (1 : Int) - (0 : Int)) dimIn = true := by
      unfold coordInBounds
      rw [hIntEq]
      simp only [decide_eq_true_eq]
      omega
    have hToNat : ((ox : Int) * (k : Int) + (kx : Int) * (1 : Int) - (0 : Int)).toNat = ox * k + kx := by
      rw [hIntEq]
      rfl
    exact ⟨hIn, hToNat, hFwd.1, hDiv, hMod⟩
  · intro ix hix
    have hRev := hBij.2 ix hix
    unfold encode2D decode2D at hRev
    exact hRev

/-- Primary Theorem 2B (`conv3d_patch_embed_non_overlapping_in_bounds`):
    When `pad = 0`, `dil = 1`, `stride_x = k_x`, `1 <= k_x`, and `S_x * k_x <= Dim_in` across
    `(D, H, W)`, every accessed input spatial coordinate `(id, ih, iw)` is strictly in bounds
    (`0` zero-padding branch ever triggered in `im2colCol` / `Conv3d`), and the spatial mapping
    `((od, oh, ow), (kd, kh, kw)) <-> (od * kD + kd, oh * kH + kh, ow * kW + kw)` is an exact
    `1:1` partition of `[0..dOut*kD) x [0..hOut*kH) x [0..wOut*kW) <= [0..dIn) x [0..hIn) x [0..wIn)`. -/
theorem conv3d_patch_embed_non_overlapping_in_bounds (cfg : Conv3dShape)
    (hPadD : cfg.padD = 0) (hPadH : cfg.padH = 0) (hPadW : cfg.padW = 0)
    (hDilD : cfg.dilD = 1) (hDilH : cfg.dilH = 1) (hDilW : cfg.dilW = 1)
    (hStrideD : cfg.strideD = cfg.kD) (hStrideH : cfg.strideH = cfg.kH) (hStrideW : cfg.strideW = cfg.kW)
    (hkD : 1 ≤ cfg.kD) (hkH : 1 ≤ cfg.kH) (hkW : 1 ≤ cfg.kW)
    (hFitD : cfg.dOut * cfg.kD ≤ cfg.dIn)
    (hFitH : cfg.hOut * cfg.kH ≤ cfg.hIn)
    (hFitW : cfg.wOut * cfg.kW ≤ cfg.wIn) :
    (∀ {α : Type} (zeroVal : α) (x : Nat → Nat → Nat → Nat → Nat → α)
        (g bs kPatch : Nat),
      bs < cfg.bsTotal → kPatch < cfg.kPatch →
      let b := bs / cfg.sOut
      let s := bs % cfg.sOut
      let (od, oh, ow) := decode3DTopDown cfg.hOut cfg.wOut s
      let (icg, kd, kh, kw) := decode4DFromPair cfg.kD cfg.kH cfg.kW kPatch
      let (idInt, ihInt, iwInt) := conv3dInputCoords cfg od oh ow kd kh kw
      conv3dCoordsInBounds cfg idInt ihInt iwInt = true ∧
      idInt.toNat = od * cfg.kD + kd ∧
      ihInt.toNat = oh * cfg.kH + kh ∧
      iwInt.toNat = ow * cfg.kW + kw ∧
      od * cfg.kD + kd < cfg.dIn ∧
      oh * cfg.kH + kh < cfg.hIn ∧
      ow * cfg.kW + kw < cfg.wIn ∧
      im2colCol cfg zeroVal x g bs kPatch =
        x b (g * cfg.cInPerGroup + icg)
          (od * cfg.kD + kd) (oh * cfg.kH + kh) (ow * cfg.kW + kw)) ∧
    (∀ ix iy iz : Nat,
      ix < cfg.dOut * cfg.kD → iy < cfg.hOut * cfg.kH → iz < cfg.wOut * cfg.kW →
      ix / cfg.kD < cfg.dOut ∧ ix % cfg.kD < cfg.kD ∧
      iy / cfg.kH < cfg.hOut ∧ iy % cfg.kH < cfg.kH ∧
      iz / cfg.kW < cfg.wOut ∧ iz % cfg.kW < cfg.kW ∧
      (ix / cfg.kD) * cfg.kD + (ix % cfg.kD) = ix ∧
      (iy / cfg.kH) * cfg.kH + (iy % cfg.kH) = iy ∧
      (iz / cfg.kW) * cfg.kW + (iz % cfg.kW) = iz) := by
  have hAxD := patchEmbedAxis_in_bounds_and_bijection cfg.dOut cfg.kD cfg.dIn hkD hFitD
  have hAxH := patchEmbedAxis_in_bounds_and_bijection cfg.hOut cfg.kH cfg.hIn hkH hFitH
  have hAxW := patchEmbedAxis_in_bounds_and_bijection cfg.wOut cfg.kW cfg.wIn hkW hFitW
  constructor
  · intro α zeroVal x g bs kPatch hbs hk
    have hbs2 := (encode2D_decode2D_bijection cfg.batch cfg.sOut).2 bs hbs
    unfold decode2D at hbs2
    have hs3 := (encode3D_decode3D_bijection cfg.dOut cfg.hOut cfg.wOut).2 (bs % cfg.sOut) hbs2.2.1
    have hk4 := (decode4D_bijection_and_divmod_chain cfg.cInPerGroup cfg.kD cfg.kH cfg.kW).2 kPatch hk
    dsimp only at hs3 hk4
    let b := bs / cfg.sOut
    let s := bs % cfg.sOut
    let od := (decode3DTopDown cfg.hOut cfg.wOut s).1
    let oh := (decode3DTopDown cfg.hOut cfg.wOut s).2.1
    let ow := (decode3DTopDown cfg.hOut cfg.wOut s).2.2
    let icg := (decode4DFromPair cfg.kD cfg.kH cfg.kW kPatch).1
    let kd := (decode4DFromPair cfg.kD cfg.kH cfg.kW kPatch).2.1
    let kh := (decode4DFromPair cfg.kD cfg.kH cfg.kW kPatch).2.2.1
    let kw := (decode4DFromPair cfg.kD cfg.kH cfg.kW kPatch).2.2.2
    have hD := hAxD.1 od kd hs3.2.1 hk4.2.2.1
    have hH := hAxH.1 oh kh hs3.2.2.1 hk4.2.2.2.1
    have hW := hAxW.1 ow kw hs3.2.2.2.1 hk4.2.2.2.2.1
    dsimp only at hD hH hW
    have hBounds : conv3dCoordsInBounds cfg
        (conv3dInputCoords cfg od oh ow kd kh kw).1
        (conv3dInputCoords cfg od oh ow kd kh kw).2.1
        (conv3dInputCoords cfg od oh ow kd kh kw).2.2 = true := by
      unfold conv3dCoordsInBounds conv3dInputCoords
      rw [hPadD, hPadH, hPadW, hDilD, hDilH, hDilW, hStrideD, hStrideH, hStrideW]
      simp only [Int.ofNat_one, Int.ofNat_zero]
      rw [hD.1, hH.1, hW.1]
      rfl
    have hIdToNat : (conv3dInputCoords cfg od oh ow kd kh kw).1.toNat = od * cfg.kD + kd := by
      unfold conv3dInputCoords
      rw [hPadD, hDilD, hStrideD]
      simp only [Int.ofNat_one, Int.ofNat_zero]
      exact hD.2.1
    have hIhToNat : (conv3dInputCoords cfg od oh ow kd kh kw).2.1.toNat = oh * cfg.kH + kh := by
      unfold conv3dInputCoords
      rw [hPadH, hDilH, hStrideH]
      simp only [Int.ofNat_one, Int.ofNat_zero]
      exact hH.2.1
    have hIwToNat : (conv3dInputCoords cfg od oh ow kd kh kw).2.2.toNat = ow * cfg.kW + kw := by
      unfold conv3dInputCoords
      rw [hPadW, hDilW, hStrideW]
      simp only [Int.ofNat_one, Int.ofNat_zero]
      exact hW.2.1
    have hCol : im2colCol cfg zeroVal x g bs kPatch =
        x b (g * cfg.cInPerGroup + icg)
          (od * cfg.kD + kd) (oh * cfg.kH + kh) (ow * cfg.kW + kw) := by
      unfold im2colCol
      dsimp only
      rw [hBounds, hIdToNat, hIhToNat, hIwToNat]
      simp only [↓reduceIte]
      rfl
    exact ⟨hBounds, hIdToNat, hIhToNat, hIwToNat,
      Nat.lt_of_lt_of_le hD.2.2.1 hFitD,
      Nat.lt_of_lt_of_le hH.2.2.1 hFitH,
      Nat.lt_of_lt_of_le hW.2.2.1 hFitW,
      hCol⟩
  · intro ix iy iz hix hiy hiz
    have rD := hAxD.2 ix hix
    have rH := hAxH.2 iy hiy
    have rW := hAxW.2 iz hiz
    exact ⟨rD.1, rD.2.1, rH.1, rH.2.1, rW.1, rW.2.1, rD.2.2, rH.2.2, rW.2.2⟩

end LosslessSparseInt4.Rdna4ConvIm2colEquivalence

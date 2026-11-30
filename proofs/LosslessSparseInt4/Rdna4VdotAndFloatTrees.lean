/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  LosslessSparseInt4.Rdna4VdotAndFloatTrees
  =========================================
  Pure `Init`-only Lean `4.35.0` formalization of RDNA 4 (`gfx1201`/`gfx1200`, Wave32)
  exact `FP32` pre-quantized products, non-contracted IEEE-754 pairwise float chunk
  reduction trees, Wave32 `V_DOT + permlanex16 == 16x16 WMMA` column-`0` equivalence,
  `OlmoeExperts` per-stage `BF16` RNE determinism, HIP-Graph self-resetting atomic
  counters, half-wave `8`-column `V_DOT` / masked-`WMMA` equivalence, and the
  `p8_seq32_w4seq` non-contracted reduction schedule:

    1. **`bf16_act_prequant_weight_product_fits_fp32_exact`:**
       Every `BF16` (`sig8`, `|m_x| <= 255`) × pre-quantized `<= sig15` weight product
       satisfies `|p_w * p_x| < 2^23 < 2^24`, and every `16`-lane (plus `64`-lane and
       `256`-lane) integer dot across signed `INT8`, unsigned `UINT8`, `GPTQ`
       (`INT4`/`UINT4`), and `NVFP4` (`2 * E2M1 in [-12, 12]`) satisfies `|sum| < 2^23 < 2^24`
       (`|16 * 128 * 255| < 2^19`), encoding bit-exactly into `24`-bit `IEEE-754 FP32`
       (`small_i32_exp2_to_f32_bits_int` and `rneGridIndex 64`) with `0` rounding error.

    2. **`noncontracted_pairwise_tree_schedule_deterministic_exact`:**
       Exact modeling of `ieee754_chunk_epilogue.hpp` non-contracted (`#pragma clang fp
       contract(off)`, `0` FMA fusion) Wave-0 LDS `reduce_alltree` (`b64_seq4_alltree` on
       `INT8`) and `((b0 + b1) + (b2 + b3))` + `8`-wave `reduce_w8_tree` (`b64_256_w8_tree`
       on `GPTQ`), proving in-place LDS halving has zero read-after-write aliasing hazards
       and produces the identical element-for-element value as the `.safetensors` reference
       tree schedule across all `K >= 0` chunks (`0` FMA / reassociation variance).

    3. **`rdna4_wave32_vdot_permlanex16_eq_wmma_col0_exact`:**
       Exact Wave32 `[16 x 64]` lane bijection `lane = half * 16 + row`, hardware
       `__builtin_amdgcn_permlanex16(..., 0x76543210, 0xFEDCBA98)` cross-half exchange,
       and proof that `V_DOT(half=0) + permlanex16(V_DOT(half=1))` equals `16x16` `WMMA`
       column `0` (`N=1` activation column with columns `1..15 == 0`) identically over
       `Int` (`sudot4` and `sudot8` across all 4 sign combinations), modulo-`2^32`
       `BitVec 32` (with zero `i32` overflow on valid lanes), and pairwise `FP32` `fdot2`
       for matching pairwise addition order.

    4. **`moe_stage_bf16_rne_and_self_resetting_counter_exact`:**
       Exact connection of `f32_bits_to_bf16_rne_int` / `f32_bits_to_bf16_u16_rdna4` to
       `fp32ToBf16RneBits` and `rneGridIndex 32768`, quiet-`NaN` bit `0x0040` preservation,
       `BF16 -> FP32 -> BF16` idempotence across finite, `±Inf`, and quiet-`NaN` words plus
       unconditional `FP32 -> BF16 -> BF16` composition, bit-exact equivalence of
       `OlmoeExperts` per-stage `BF16` RNE (`gate`, `up`, `silu(gate)`, `down_proj`, and
       `expert_bf16 * route_weight_bf16` combine, including the 4-phase rolled SwiGLU loop,
       `±0.0` canonicalization, and input/product `NaN` guards) against direct PyTorch
       reference stage order across the full unrestricted `FP32` domain, and inductive
       verification of the multi-WG `done == G -> reset 0` atomic counter state machine
       across `R` sequential HIP-Graph replays (`0` `hipMemsetAsync`, exclusive single-fire
       on arrival `G`).

    5. **`rdna4_halfwave_8col_vdot_eq_masked_wmma_col0`:**
       Half-wave `8`-column equivalence on Wave32 `[16 x 64]` swizzled tiles in
       `run_fused_gemv_prequant_gptq_gidx_rdna4`: unmerged per-lane
       `sudot4(va0, vb0, 0) + sudot4(va1, vb1, 0)` computes `cols 0..7` in `lane m`
       (`half = 0`) and `cols 8..15` in `lane (m + 16)` (`half = 1`, delivered to `lane m`
       via `permlanex16Mask 0x76543210 0xFEDCBA98`), matching half-wave-masked `vb` in
       `v_wmma_i32_16x16x16_iu8` (`c_out[0]` of `lane m`) and `wmma16x16Int` (`N > 1`
       column `0`, zero-padded columns `1..15`) across `Int`, `BitVec 32`, all `4`
       `(aSigned, bSigned)` sign modes, multi-limb `StickyAccI64`, and exact `FP32` RNE
       output words (`+0.0` `0x00000000` on zero).

    6. **`p8_seq32_w4seq_schedule_deterministic_exact`:**
       Exact determinism, left/right `+0.0` identity and closed non-`-0.0` `FP32`
       invariant (`ValidNonNegZeroFp32` for `encodeExactFp32FromInt`, `0`, and
       `ieeeF32AddBits`), intra-`256`-column `32`-step sequential fold equivalence
       (`p8Seq32Chunk = foldl1OrZero`), zero-hazard `8`-wave multi-batch LDS staging
       (`64 % 4 == 0`, arbitrary per-batch arrival permutations), and Wave-`0` `4`-stride
       sequential fold (`s_0..s_3`) + final combine matching `p8Seq32W4SeqRef` across all
       `n_chunks >= 0`.

    7. **`rdna4_cyclic_staggeru_prewmma_csr_and_moe_fp32_combine_exact`:**
       Division-free cyclic `StaggerU` `blk64` bijection (`wrapBlk64` / `unWrapBlk64`)
       and `MT128` `4`-wave workgroup uniformity (`((blk64_inter * 64 + wave_id * 16) >>> 7)
       = (blk64_inter >>> 1)`), `subfmt 21` subnormal-row zero-outlier invariant (`1 <= eTop
       <= 14 -> 0` `NAT_CSR` outliers; any finite `NAT_CSR` outlier implies `eTop >= 15`
       and `row_ps = false`), Wave32 `[16 x 64]` `wt_s8` coordinate bijection + pre-`WMMA`
       `BF16` `NAT_CSR` `short8` halfword register patch exactness (`0` cross-halfword /
       cross-lane bleed), and slot-ordered `FP32` accumulation -> single final `BF16` RNE
       MoE combine (`TORCH_STAGE_RNE`) matching PyTorch `sum(dim=1).to(bfloat16)` bitwise
       including `NaN`/`±0.0` guards and concrete separation witnesses.

    8. **`rdna4_sticky_acc_i32_no_overflow_and_single_final_rne_exact`:**
       `30`-bit signed dynamic sticky `i32` window (`StickyAccI32`, post-normalize
       `|acc| < 2^29`, transient sum `< 2^30 < 2^31`, zero signed `i32` overflow),
       `stickyShrU32` / `stickyShr32 == stickyShr` hardware equivalence, exact `64`-bit
       product compaction (`|prod| < 2^(29 + s) -> |stickyShr s prod| < 2^29` with exact
       `rneGridIndex` preservation), `21` (`BF16`) / `18` (`FP16`) normalized guard bits
       (`22` / `19` pre-renormalize) + `z = 16973823` double-rounding immunity before the
       single final `rneStickyI32ToBf16Bits` / `rneStickyI32ToF16Bits` cast, order-independent
       `StickyMergeTree` / `stickyAccI32Merge` dyadic equivalence (`top_k <= 8` `BF16` / `FP16`
       routes), and `OLMoE` `torch_stage_rne` `StickyAccI32` route unpacking and combine
       (`0` intra-step float rounding, contrasting against per-step `BF16` RNE, sequential
       `FP32` multi-term cancellation, and `FP32 -> BF16` positive double-rounding).

  Used by:
    - `LosslessSparseInt4` root library and `LosslessSparseInt4.AxiomAudit`
    - Certifies `gpu_amd/include/sticky_int128_accumulator.hpp`,
      `gpu_amd/rdna4/common/{vdot_and_wmma_ops, vop3p_float_unpack,
      ieee754_chunk_epilogue}.hpp`, `gpu_amd/rdna4/gemv/{gemv_prequant_vdot,
      gemv_bf16_fast}.hpp`, `gpu_amd/rdna4/gemm/gemm_bf16_fast_mc.hpp`, and
      `gpu_amd/rdna4/moe/{moe_bucket_and_swiglu_slice, moe_bf16_fast_mc,
      moe_dyadic_strict_fallback}.hpp`.

  Calls:
    - `LosslessSparseInt4.DirectMatrixCoreAndSuperacc`
-/

import LosslessSparseInt4.DirectMatrixCoreAndSuperacc

namespace LosslessSparseInt4.Rdna4VdotAndFloatTrees

/-! ## 1. Exact `FP32` Integer-Scaled Bounds & Zero-Rounding Representation -/

/-- Exact `24`-bit `IEEE-754 FP32` integer-scaled bit encoder matching
    `small_i32_exp2_to_f32_bits_int` (`gpu_amd/include/integer_float_bijections.hpp:383`):
    encodes `z * 2^exp2` when `|z| < 2^24` and `exp2` places the normalized exponent in
    `[1, 254]` (`+0.0` `0x00000000` when `z = 0`). -/
def encodeExactFp32FromInt (z : Int) (exp2 : Int) : Nat :=
  if z == 0 then 0
  else
    let sign : Nat := if z < 0 then 1 else 0
    let mag : Nat := z.natAbs
    let k : Nat := bitLen mag - 1
    let shift : Nat := 23 - k
    let sig24 : Nat := mag * 2 ^ shift
    let frac23 : Nat := sig24 - 2 ^ 23
    let eBiased : Nat := (exp2 + 127 + (k : Int)).toNat
    packFloatBits 8 23 sign eBiased frac23

/-- Exact `64`-bit RNE normalized `31`-bit significand representation matching
    `rne_i64_exp2_to_f32_bits_int` (`gpu_amd/include/integer_float_bijections.hpp:421`):
    for `0 < mag <= 2^24` with `k = bitLen mag - 1 <= 24`, left-aligns `mag` to bit `30`
    (`m31 = mag * 2^(30 - k)`), leaving all `7` sub-ULP rounding bits zero. -/
def normalized31SigFromMag (mag : Nat) : Nat :=
  let k : Nat := bitLen mag - 1
  mag * 2 ^ (30 - k)

/-- Decode the signed integer significand `(±(2^23 + m))` of a finite normal `FP32` word. -/
def decodeFp32NormalSignedSig (raw : Nat) : Int :=
  let s := extractSign 8 23 raw
  let m := extractMan 23 raw
  signedSignificand s 23 m

theorem bitLen_upper_lt_two_pow (w n : Nat) (h : bitLen n ≤ w) : n < 2 ^ w := by
  induction w generalizing n with
  | zero =>
    have hn0 : n = 0 := by
      by_cases h0 : n = 0
      · exact h0
      · exfalso; rw [bitLen] at h; simp [h0] at h
    subst hn0; decide
  | succ w ih =>
    by_cases h0 : n = 0
    · subst h0; exact Nat.two_pow_pos (w + 1)
    · rw [bitLen] at h
      simp only [h0, ↓reduceIte] at h
      have hSub := ih (n / 2) (by omega)
      rw [Nat.pow_succ]
      omega

theorem encodeExactFp32FromInt_exact (z exp2 : Int)
    (hZLt : z.natAbs < 2 ^ 24)
    (hExpRange : z = 0 ∨
      (1 ≤ exp2 + 127 + ((bitLen z.natAbs - 1 : Nat) : Int) ∧
       exp2 + 127 + ((bitLen z.natAbs - 1 : Nat) : Int) ≤ 254)) :
    let raw := encodeExactFp32FromInt z exp2
    raw < 2 ^ 32 ∧
    (z = 0 → raw = 0) ∧
    (z ≠ 0 →
      let k := bitLen z.natAbs - 1
      let eBiased := (exp2 + 127 + (k : Int)).toNat
      1 ≤ eBiased ∧ eBiased ≤ 254 ∧
      extractSign 8 23 raw = (if z < 0 then 1 else 0) ∧
      extractExp 8 23 raw = eBiased ∧
      (eBiased : Int) - 127 - 23 = exp2 - ((23 - k : Nat) : Int) ∧
      decodeFp32NormalSignedSig raw = z * ((2 ^ (23 - k) : Nat) : Int) ∧
      normalized31SigFromMag z.natAbs % 128 = 0 ∧
      rneGridIndex 64 (normalized31SigFromMag z.natAbs : Int) * 128 =
        (normalized31SigFromMag z.natAbs : Int)) := by
  by_cases hz0 : z = 0
  · subst hz0
    have hRaw0 : encodeExactFp32FromInt 0 exp2 = 0 := rfl
    refine ⟨by rw [hRaw0]; exact Nat.two_pow_pos 32, fun _ => rfl, fun hNe => False.elim (hNe rfl)⟩
  · have hMagPos : 0 < z.natAbs := Int.natAbs_pos.mpr hz0
    have hExpBounds : 1 ≤ exp2 + 127 + ((bitLen z.natAbs - 1 : Nat) : Int) ∧
        exp2 + 127 + ((bitLen z.natAbs - 1 : Nat) : Int) ≤ 254 := by
      rcases hExpRange with h0 | hB
      · exact False.elim (hz0 h0)
      · exact hB
    have hBitLenLe24 : bitLen z.natAbs ≤ 24 := bitLen_le_of_lt_two_pow 24 z.natAbs hZLt
    have hBitLenPos : 1 ≤ bitLen z.natAbs := by
      rw [bitLen]
      have hNe0 : z.natAbs ≠ 0 := by omega
      simp only [hNe0, ↓reduceIte]
      omega
    let k : Nat := bitLen z.natAbs - 1
    have hkLe23 : k ≤ 23 := by dsimp [k]; omega
    have hPowLower : 2 ^ k ≤ z.natAbs := by
      by_cases hGe : 2 ^ k ≤ z.natAbs
      · exact hGe
      · exfalso
        have hLeK := bitLen_le_of_lt_two_pow k z.natAbs (by omega)
        dsimp [k] at hLeK
        omega
    have hPowUpper : z.natAbs < 2 ^ (k + 1) :=
      bitLen_upper_lt_two_pow (k + 1) z.natAbs (by dsimp [k]; omega)
    let shift : Nat := 23 - k
    let sig24 : Nat := z.natAbs * 2 ^ shift
    have hPow23 : 2 ^ 23 = 2 ^ k * 2 ^ shift := by
      rw [← Nat.pow_add]; congr 1; dsimp [shift]; omega
    have hPow24 : 2 ^ 24 = 2 ^ (k + 1) * 2 ^ shift := by
      rw [← Nat.pow_add]; congr 1; dsimp [shift]; omega
    have hShiftPos : 0 < 2 ^ shift := Nat.two_pow_pos shift
    have hSigLo : 2 ^ 23 ≤ sig24 := by
      rw [hPow23]
      exact Nat.mul_le_mul_right (2 ^ shift) hPowLower
    have hSigHi : sig24 < 2 ^ 24 := by
      rw [hPow24]
      exact Nat.mul_lt_mul_of_pos_right hPowUpper hShiftPos
    let frac23 : Nat := sig24 - 2 ^ 23
    have hFracLt : frac23 < 2 ^ 23 := by
      have h24 : (2 ^ 24 : Nat) = 2 * 2 ^ 23 := by decide
      dsimp [frac23]
      omega
    let sign : Nat := if z < 0 then 1 else 0
    have hSignLt : sign < 2 := by dsimp [sign]; split <;> omega
    let eBiased : Nat := (exp2 + 127 + (k : Int)).toNat
    have heGe1 : 1 ≤ eBiased := by dsimp [eBiased]; omega
    have heLe254 : eBiased ≤ 254 := by dsimp [eBiased]; omega
    have heLt256 : eBiased < 2 ^ 8 := by
      have : (2 ^ 8 : Nat) = 256 := by decide
      omega
    have hZBeq : (z == 0) = false := beq_false_of_ne hz0
    have hPackBij := (packFloatBits_extract_bijection 8 23).2 sign eBiased frac23
      hSignLt heLt256 hFracLt
    have h32 : 2 ^ (1 + 8 + 23) = 2 ^ 32 := by decide
    have hRawDef : encodeExactFp32FromInt z exp2 = packFloatBits 8 23 sign eBiased frac23 := by
      unfold encodeExactFp32FromInt
      simp only [hZBeq, Bool.false_eq_true, ↓reduceIte]
      rfl
    have hM31Split : normalized31SigFromMag z.natAbs = (z.natAbs * 2 ^ (23 - k)) * 128 := by
      unfold normalized31SigFromMag
      change z.natAbs * 2 ^ (30 - k) = (z.natAbs * 2 ^ (23 - k)) * 128
      have hPow30 : 2 ^ (30 - k) = 2 ^ (23 - k) * 128 := by
        have h128 : (128 : Nat) = 2 ^ 7 := by decide
        rw [h128, ← Nat.pow_add]
        congr 1
        omega
      rw [hPow30, Nat.mul_assoc]
    have hM31Mod : normalized31SigFromMag z.natAbs % 128 = 0 := by
      rw [hM31Split]
      exact Nat.mul_mod_left _ 128
    have hRneZeroDrop : rneGridIndex 64 (normalized31SigFromMag z.natAbs : Int) * 128 =
        (normalized31SigFromMag z.natAbs : Int) := by
      have hMult := rneGridIndex_multiple_step 64 ((z.natAbs * 2 ^ (23 - k) : Nat) : Int) (by decide)
      have hCast : (normalized31SigFromMag z.natAbs : Int) =
          ((z.natAbs * 2 ^ (23 - k) : Nat) : Int) * (2 * 64) := by
        rw [hM31Split, Int.natCast_mul]
        rfl
      rw [hCast, hMult]
      rfl
    dsimp only []
    rw [hRawDef]
    refine ⟨by rw [← h32]; exact hPackBij.1, fun h0 => False.elim (hz0 h0), fun _ => ?_⟩
    refine ⟨heGe1, heLe254, hPackBij.2.1, hPackBij.2.2.1, ?_, ?_, hM31Mod, hRneZeroDrop⟩
    · change ((exp2 + 127 + ((bitLen z.natAbs - 1 : Nat) : Int)).toNat : Int) - 127 - 23 =
          exp2 - ((23 - (bitLen z.natAbs - 1) : Nat) : Int)
      have hkVal : bitLen z.natAbs - 1 = k := rfl
      rw [hkVal]
      omega
    · unfold decodeFp32NormalSignedSig signedSignificand
      dsimp only []
      rw [hPackBij.2.1, hPackBij.2.2.2]
      have hSigRec : 2 ^ 23 + frac23 = sig24 := by dsimp [frac23]; omega
      rw [hSigRec]
      have hSigCast : (sig24 : Int) = (z.natAbs : Int) * ((2 ^ shift : Nat) : Int) :=
        Int.natCast_mul z.natAbs (2 ^ shift)
      by_cases hzNeg : z < 0
      · have hS1 : sign = 1 := by dsimp [sign]; simp only [hzNeg, ↓reduceIte]
        have hAbsNeg : (z.natAbs : Int) = -z := by omega
        rw [hS1]
        simp only [beq_self_eq_true, ↓reduceIte]
        rw [hSigCast, hAbsNeg, Int.neg_mul, Int.neg_neg]
      · have hS0 : sign = 0 := by dsimp [sign]; simp only [hzNeg, ↓reduceIte]
        have hAbsPos : (z.natAbs : Int) = z := by omega
        have hb0 : ((0 : Nat) == 1) = false := rfl
        rw [hS0]
        simp only [hb0, Bool.false_eq_true, ↓reduceIte]
        rw [hSigCast, hAbsPos]

/-- Exact `FP32` endpoint certificate at `|z| = 2^24` (`[-2^24, 2^24]`): `m31 % 128 = 0` and
    `rneGridIndex 64` drops `0` bits across ALL `z : Int` with `z.natAbs <= 2^24`, plus
    `rneGridIndex 1 (z * 2) = z` (and `2^24 + 1` leaves half-ULP midpoint `64 != 0`). -/
theorem fp32_24bit_endpoint_exact (z : Int) (hZLe : z.natAbs ≤ 2 ^ 24) :
    (z ≠ 0 →
      normalized31SigFromMag z.natAbs % 128 = 0 ∧
      rneGridIndex 64 (normalized31SigFromMag z.natAbs : Int) * 128 =
        (normalized31SigFromMag z.natAbs : Int)) ∧
    rneGridIndex 1 (z * 2) = z ∧
    normalized31SigFromMag (2 ^ 24 + 1) % 128 = 64 := by
  refine ⟨?_, ?_, ?_⟩
  · intro hzNe
    have hBitLenPos : 1 ≤ bitLen z.natAbs := by
      rw [bitLen]
      have hNe0 : z.natAbs ≠ 0 := Nat.ne_of_gt (Int.natAbs_pos.mpr hzNe)
      simp only [hNe0, ↓reduceIte]
      omega
    let k : Nat := bitLen z.natAbs - 1
    by_cases hLt24 : z.natAbs < 2 ^ 24
    · have hkLe23 : k ≤ 23 := by
        have := bitLen_le_of_lt_two_pow 24 z.natAbs hLt24
        dsimp [k]; omega
      have hM31Split : normalized31SigFromMag z.natAbs = (z.natAbs * 2 ^ (23 - k)) * 128 := by
        unfold normalized31SigFromMag
        change z.natAbs * 2 ^ (30 - k) = (z.natAbs * 2 ^ (23 - k)) * 128
        have hPow30 : 2 ^ (30 - k) = 2 ^ (23 - k) * 128 := by
          have h128 : (128 : Nat) = 2 ^ 7 := by decide
          rw [h128, ← Nat.pow_add]; congr 1; omega
        rw [hPow30, Nat.mul_assoc]
      refine ⟨by rw [hM31Split]; exact Nat.mul_mod_left _ 128, ?_⟩
      have hMult := rneGridIndex_multiple_step 64 ((z.natAbs * 2 ^ (23 - k) : Nat) : Int) (by decide)
      have hCast : (normalized31SigFromMag z.natAbs : Int) =
          ((z.natAbs * 2 ^ (23 - k) : Nat) : Int) * (2 * 64) := by
        rw [hM31Split, Int.natCast_mul]; rfl
      rw [hCast, hMult]; rfl
    · have hEq : z.natAbs = 2 ^ 24 := by omega
      have hBl24 : bitLen (2 ^ 24) = 25 :=
        bitLen_eq_of_two_pow_range 24 (2 ^ 24) (Nat.le_refl _) (by decide)
      have hSigEnd : normalized31SigFromMag (2 ^ 24) = 2 ^ 23 * 128 := by
        unfold normalized31SigFromMag
        rw [hBl24]
      rw [hEq, hSigEnd]
      refine ⟨Nat.mul_mod_left _ 128, ?_⟩
      have hMult := rneGridIndex_multiple_step 64 (2 ^ 23 : Int) (by decide)
      have hCast : ((2 ^ 23 * 128 : Nat) : Int) = (2 ^ 23 : Int) * (2 * 64) := by decide
      rw [hCast, hMult]
      decide
  · have hMult := rneGridIndex_multiple_step 1 z (by decide)
    exact hMult
  · have hBl25 : bitLen (2 ^ 24 + 1) = 25 :=
      bitLen_eq_of_two_pow_range 24 (2 ^ 24 + 1) (by omega) (by decide)
    unfold normalized31SigFromMag
    rw [hBl25]
    decide

theorem dotN_natAbs_bound (n : Nat) (w x : Fin n → Int) (boundW boundX : Nat)
    (hw : ∀ i : Fin n, (w i).natAbs ≤ boundW)
    (hx : ∀ i : Fin n, (x i).natAbs ≤ boundX) :
    (dotN n w x).natAbs ≤ n * boundW * boundX := by
  have hElem : ∀ i : Fin n, -((boundW * boundX : Nat) : Int) ≤ w i * x i ∧
      w i * x i ≤ ((boundW * boundX : Nat) : Int) := by
    intro i
    have hp : (w i * x i).natAbs ≤ boundW * boundX := by
      rw [Int.natAbs_mul]
      exact Nat.mul_le_mul (hw i) (hx i)
    omega
  have hSum := finSum_bounds n (fun i => w i * x i)
    (-((boundW * boundX : Nat) : Int)) ((boundW * boundX : Nat) : Int)
    (fun i => (hElem i).1) (fun i => (hElem i).2)
  change (n : Int) * -((boundW * boundX : Nat) : Int) ≤ dotN n w x ∧
      dotN n w x ≤ (n : Int) * ((boundW * boundX : Nat) : Int) at hSum
  have hMulCast : (n : Int) * ((boundW * boundX : Nat) : Int) =
      ((n * boundW * boundX : Nat) : Int) := by
    rw [← Int.natCast_mul, Nat.mul_assoc]
  have hNegMul : (n : Int) * -((boundW * boundX : Nat) : Int) =
      -((n * boundW * boundX : Nat) : Int) := by
    rw [Int.mul_neg, hMulCast]
  rw [hMulCast, hNegMul] at hSum
  omega

/-- **Primary Theorem 1 (`bf16_act_prequant_weight_product_fits_fp32_exact`):**
    Complete `FP32` exact-significand fit certificate for `BF16` / pre-quantized `V_DOT`
    products and `16`-lane (plus `64`-lane and `256`-lane) integer dot products:
    1. **Single `BF16` (`sig8`, `|m_x| <= 255`) × `<= sig15` (`|m_w| <= 32,768`) Product:**
       `|p_w * p_x| <= 8,355,840 < 2^23 < 2^24`,
    2. **`16`-Lane Dot Bounds Across Hardware Pre-Quantized & Activation Formats:**
       - Signed `INT8` (`[-128, 127]`) × unsigned `u8` (`[0, 255]`): `<= 522,240 < 2^19 < 2^23`,
       - Signed `INT8` (`[-128, 127]`) × signed `INT8` (`[-128, 127]`): `<= 262,144 = 2^18 < 2^23`,
       - Unsigned `u8` (`[0, 255]`) × unsigned `u8` (`[0, 255]`): `<= 1,040,400 < 2^20 < 2^23`,
       - `GPTQ` `INT4`/`UINT4` (`|w_i| <= 15`) × `u8`/`i8` (`|x_i| <= 255`): `<= 61,200 < 2^16 < 2^23`,
       - `NVFP4` (`2 * E2M1 in [-12, 12]`) × `u8`/`BF16` (`|x_i| <= 255`): `<= 48,960 < 2^16 < 2^23`,
       - `64`-lane (`blk64`) `u8 × u8` (`<= 4,161,600 < 2^22 < 2^23`) & `256`-lane `INT8 × u8`
         (`<= 8,355,840 < 2^23`),
    3. **Zero-Rounding `24`-Bit `IEEE-754 FP32` Conversion:**
       Every integer `z` with `z.natAbs < 2^23` (and up to `<= 2^24`) encodes bit-exactly
       into `24`-bit `IEEE-754 FP32` (`small_i32_exp2_to_f32_bits_int` and `rneGridIndex 64`)
       with `0` rounding error (`normalized31SigFromMag z.natAbs % 128 = 0`). -/
theorem bf16_act_prequant_weight_product_fits_fp32_exact :
    -- (1) Single `sig8` (`BF16`) × `<= sig15` pre-quantized weight product `< 2^23 < 2^24`
    (∀ pW pX : Int, pW.natAbs ≤ 32768 → pX.natAbs ≤ 255 →
      (pW * pX).natAbs ≤ 8355840 ∧ (pW * pX).natAbs < 2 ^ 23 ∧ (pW * pX).natAbs < 2 ^ 24) ∧
    -- (2) `16`-lane `INT8 × u8`, `INT8 × INT8`, `u8 × u8`, `GPTQ`, and `NVFP4` dots `< 2^23`
    ((∀ w x : Fin 16 → Int,
        (∀ i, -128 ≤ w i ∧ w i ≤ 127) → (∀ i, 0 ≤ x i ∧ x i ≤ 255) →
        (dotN 16 w x).natAbs ≤ 522240 ∧ (dotN 16 w x).natAbs < 2 ^ 19 ∧
        (dotN 16 w x).natAbs < 2 ^ 23) ∧
     (∀ w x : Fin 16 → Int,
        (∀ i, -128 ≤ w i ∧ w i ≤ 127) → (∀ i, -128 ≤ x i ∧ x i ≤ 127) →
        (dotN 16 w x).natAbs ≤ 262144 ∧ (dotN 16 w x).natAbs ≤ 2 ^ 18 ∧
        (dotN 16 w x).natAbs < 2 ^ 23) ∧
     (∀ w x : Fin 16 → Int,
        (∀ i, 0 ≤ w i ∧ w i ≤ 255) → (∀ i, 0 ≤ x i ∧ x i ≤ 255) →
        (dotN 16 w x).natAbs ≤ 1040400 ∧ (dotN 16 w x).natAbs < 2 ^ 20 ∧
        (dotN 16 w x).natAbs < 2 ^ 23) ∧
     (∀ w x : Fin 16 → Int,
        (∀ i, (-8 ≤ w i ∧ w i ≤ 7) ∨ (0 ≤ w i ∧ w i ≤ 15)) → (∀ i, (x i).natAbs ≤ 255) →
        (dotN 16 w x).natAbs ≤ 61200 ∧ (dotN 16 w x).natAbs < 2 ^ 16 ∧
        (dotN 16 w x).natAbs < 2 ^ 23) ∧
     (∀ (c : Fin 16 → Fin 16) (x : Fin 16 → Int),
        (∀ i, (x i).natAbs ≤ 255) →
        (dotN 16 (fun i => e2m1TwiceVal (c i)) x).natAbs ≤ 48960 ∧
        (dotN 16 (fun i => e2m1TwiceVal (c i)) x).natAbs < 2 ^ 16 ∧
        (dotN 16 (fun i => e2m1TwiceVal (c i)) x).natAbs < 2 ^ 23) ∧
     (∀ w x : Fin 64 → Int,
        (∀ i, 0 ≤ w i ∧ w i ≤ 255) → (∀ i, 0 ≤ x i ∧ x i ≤ 255) →
        (dotN 64 w x).natAbs ≤ 4161600 ∧ (dotN 64 w x).natAbs < 2 ^ 22 ∧
        (dotN 64 w x).natAbs < 2 ^ 23) ∧
     (∀ w x : Fin 256 → Int,
        (∀ i, -128 ≤ w i ∧ w i ≤ 127) → (∀ i, 0 ≤ x i ∧ x i ≤ 255) →
        (dotN 256 w x).natAbs ≤ 8355840 ∧ (dotN 256 w x).natAbs < 2 ^ 23)) ∧
    -- (3) Exact `24`-bit `FP32` conversion with `0` rounding error across `|z| < 2^23` (and `<= 2^24`)
    ((∀ z exp2 : Int, z.natAbs < 2 ^ 23 →
        (z = 0 ∨
          (1 ≤ exp2 + 127 + ((bitLen z.natAbs - 1 : Nat) : Int) ∧
           exp2 + 127 + ((bitLen z.natAbs - 1 : Nat) : Int) ≤ 254)) →
        let raw := encodeExactFp32FromInt z exp2
        raw < 2 ^ 32 ∧
        (z = 0 → raw = 0) ∧
        (z ≠ 0 →
          let k := bitLen z.natAbs - 1
          let eBiased := (exp2 + 127 + (k : Int)).toNat
          1 ≤ eBiased ∧ eBiased ≤ 254 ∧
          extractSign 8 23 raw = (if z < 0 then 1 else 0) ∧
          extractExp 8 23 raw = eBiased ∧
          (eBiased : Int) - 127 - 23 = exp2 - ((23 - k : Nat) : Int) ∧
          decodeFp32NormalSignedSig raw = z * ((2 ^ (23 - k) : Nat) : Int) ∧
          normalized31SigFromMag z.natAbs % 128 = 0 ∧
          rneGridIndex 64 (normalized31SigFromMag z.natAbs : Int) * 128 =
            (normalized31SigFromMag z.natAbs : Int))) ∧
     (∀ z : Int, z.natAbs ≤ 2 ^ 24 →
        (z ≠ 0 → normalized31SigFromMag z.natAbs % 128 = 0 ∧
          rneGridIndex 64 (normalized31SigFromMag z.natAbs : Int) * 128 =
            (normalized31SigFromMag z.natAbs : Int)) ∧
        rneGridIndex 1 (z * 2) = z ∧
        normalized31SigFromMag (2 ^ 24 + 1) % 128 = 64)) := by
  refine ⟨?_, ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ⟨?_, fp32_24bit_endpoint_exact⟩⟩
  · intro pW pX hW hX
    have hMul : (pW * pX).natAbs ≤ 32768 * 255 := by
      rw [Int.natAbs_mul]; exact Nat.mul_le_mul hW hX
    exact ⟨by omega, by omega, by omega⟩
  · intro w x hw hx
    have hB := dotN_natAbs_bound 16 w x 128 255
      (fun i => by have := hw i; omega)
      (fun i => by have := hx i; omega)
    exact ⟨by omega, by omega, by omega⟩
  · intro w x hw hx
    have hB := dotN_natAbs_bound 16 w x 128 128
      (fun i => by have := hw i; omega)
      (fun i => by have := hx i; omega)
    exact ⟨by omega, by omega, by omega⟩
  · intro w x hw hx
    have hB := dotN_natAbs_bound 16 w x 255 255
      (fun i => by have := hw i; omega)
      (fun i => by have := hx i; omega)
    exact ⟨by omega, by omega, by omega⟩
  · intro w x hw hx
    have hB := dotN_natAbs_bound 16 w x 15 255
      (fun i => by rcases hw i with h1 | h2 <;> omega)
      hx
    exact ⟨by omega, by omega, by omega⟩
  · intro c x hx
    have hE2m1 : ∀ k : Fin 16, (e2m1TwiceVal (c k)).natAbs ≤ 12 := by
      intro k
      have hFin : ∀ d : Fin 16, (e2m1TwiceVal d).natAbs ≤ 12 := by decide
      exact hFin (c k)
    have hB := dotN_natAbs_bound 16 (fun i => e2m1TwiceVal (c i)) x 12 255 hE2m1 hx
    exact ⟨by omega, by omega, by omega⟩
  · intro w x hw hx
    have hB := dotN_natAbs_bound 64 w x 255 255
      (fun i => by have := hw i; omega)
      (fun i => by have := hx i; omega)
    exact ⟨by omega, by omega, by omega⟩
  · intro w x hw hx
    have hB := dotN_natAbs_bound 256 w x 128 255
      (fun i => by have := hw i; omega)
      (fun i => by have := hx i; omega)
    exact ⟨by omega, by omega⟩
  · intro z exp2 hZLt hExpRange
    exact encodeExactFp32FromInt_exact z exp2 (by omega) hExpRange

/-! ## 2. Non-Contracted Pairwise Float Chunk Reduction Trees (`b64_seq4_alltree` & `b64_256_w8_tree`) -/

/-- Single pairwise halving step of `reduce_pq_lds_alltree_rdna4`
    (`gpu_amd/rdna4/common/ieee754_chunk_epilogue.hpp:86`):
    pairs consecutive elements `(x_0, x_1), (x_2, x_3), ...` with `addOp` and carries an
    unpaired trailing element unmodified. -/
def pairwiseHalvingStep {α : Type} (addOp : α → α → α) : List α → List α
  | [] => []
  | [x] => [x]
  | x :: y :: rest => addOp x y :: pairwiseHalvingStep addOp rest

theorem pairwiseHalvingStep_length {α : Type} (addOp : α → α → α) (xs : List α) :
    (pairwiseHalvingStep addOp xs).length = (xs.length + 1) / 2 := by
  match xs with
  | [] => simp [pairwiseHalvingStep]
  | [_] => simp [pairwiseHalvingStep]
  | _ :: _ :: rest =>
    simp only [pairwiseHalvingStep, List.length_cons]
    rw [pairwiseHalvingStep_length addOp rest]
    omega

/-- Functional Wave-0 LDS binary halving tree `reduce_pq_lds_alltree_rdna4`
    (`ieee754_chunk_epilogue.hpp:86-108`) over arbitrary non-contracted binary operator
    `addOp` and zero element `zero`. -/
def reduceAllTree {α : Type} (addOp : α → α → α) (zero : α) (xs : List α) : α :=
  match xs with
  | [] => zero
  | [x] => x
  | x :: y :: rest =>
    have hLen : (pairwiseHalvingStep addOp (x :: y :: rest)).length < (x :: y :: rest).length := by
      rw [pairwiseHalvingStep_length]
      simp only [List.length_cons]
      omega
    reduceAllTree addOp zero (pairwiseHalvingStep addOp (x :: y :: rest))
termination_by xs.length

/-- Imperative in-place LDS buffer update modeling one `for (ti = 0; ti < next_len; ++ti)`
    pass of `reduce_pq_lds_alltree_rdna4` (`ieee754_chunk_epilogue.hpp:97-104`). -/
def ldsSequentialPassStep {α : Type} (addOp : α → α → α) (len : Nat) (buf : Nat → α) :
    Nat → (Nat → α)
  | 0, j => buf j
  | k + 1, j =>
    let cur := ldsSequentialPassStep addOp len buf k
    if j = k then
      if 2 * k + 1 < len then addOp (cur (2 * k)) (cur (2 * k + 1)) else cur (2 * k)
    else cur j

/-- Imperative multi-pass LDS `reduce_pq_lds_alltree_rdna4` execution over buffer `buf`
    and active length `len`. -/
def ldsAlltreeGpuLoop {α : Type} (addOp : α → α → α) (zero : α) (len : Nat) (buf : Nat → α) : α :=
  if h0 : len = 0 then zero
  else if h1 : len = 1 then buf 0
  else
    let nextLen := (len + 1) / 2
    have hDec : nextLen < len := by dsimp [nextLen]; omega
    ldsAlltreeGpuLoop addOp zero nextLen (ldsSequentialPassStep addOp len buf nextLen)
termination_by len

/-- Helper extracting `List` element `i` with default `zero`. -/
def listGetOr {α : Type} (zero : α) : List α → Nat → α
  | [], _ => zero
  | x :: _, 0 => x
  | _ :: xs, i + 1 => listGetOr zero xs i

theorem listGetOr_append_left {α : Type} (zero : α) (xs ys : List α) (k : Nat)
    (hk : k < xs.length) : listGetOr zero (xs ++ ys) k = listGetOr zero xs k := by
  induction xs generalizing k with
  | nil => simp at hk
  | cons _ _ ih =>
    cases k with
    | zero => rfl
    | succ k' => exact ih k' (by simp only [List.length_cons] at hk; omega)

theorem listGetOr_append_singleton_at {α : Type} (zero : α) (xs : List α) (y : α) :
    listGetOr zero (xs ++ [y]) xs.length = y := by
  induction xs with
  | nil => rfl
  | cons _ _ ih => exact ih

theorem ldsSequentialPassStep_unwritten_ge {α : Type} (addOp : α → α → α) (len : Nat)
    (buf : Nat → α) (k j : Nat) (hGe : k ≤ j) :
    ldsSequentialPassStep addOp len buf k j = buf j := by
  induction k generalizing j with
  | zero => rfl
  | succ k ih =>
    unfold ldsSequentialPassStep
    have hNe : j ≠ k := by omega
    simp only [hNe, ↓reduceIte]
    exact ih j (by omega)

theorem ldsSequentialPassStep_eq_pairwise_idx {α : Type} (addOp : α → α → α) (len : Nat)
    (buf : Nat → α) (k ti : Nat) (hLt : ti < k) :
    ldsSequentialPassStep addOp len buf k ti =
      (if 2 * ti + 1 < len then addOp (buf (2 * ti)) (buf (2 * ti + 1)) else buf (2 * ti)) := by
  induction k with
  | zero => omega
  | succ k ih =>
    unfold ldsSequentialPassStep
    by_cases hEq : ti = k
    · subst hEq
      simp only [↓reduceIte]
      have hRead0 : ldsSequentialPassStep addOp len buf ti (2 * ti) = buf (2 * ti) :=
        ldsSequentialPassStep_unwritten_ge addOp len buf ti (2 * ti) (by omega)
      have hRead1 : ldsSequentialPassStep addOp len buf ti (2 * ti + 1) = buf (2 * ti + 1) :=
        ldsSequentialPassStep_unwritten_ge addOp len buf ti (2 * ti + 1) (by omega)
      rw [hRead0, hRead1]
    · simp only [hEq, ↓reduceIte]
      exact ih (by omega)

theorem listGetOr_pairwiseHalvingStep_exact {α : Type} (addOp : α → α → α) (zero : α)
    (xs : List α) (ti : Nat) (hTi : ti < (xs.length + 1) / 2) :
    listGetOr zero (pairwiseHalvingStep addOp xs) ti =
      (if 2 * ti + 1 < xs.length then
        addOp (listGetOr zero xs (2 * ti)) (listGetOr zero xs (2 * ti + 1))
       else listGetOr zero xs (2 * ti)) := by
  suffices h : ∀ (n : Nat) (ys : List α) (ti : Nat),
      ys.length = n → ti < (ys.length + 1) / 2 →
      listGetOr zero (pairwiseHalvingStep addOp ys) ti =
        (if 2 * ti + 1 < ys.length then
          addOp (listGetOr zero ys (2 * ti)) (listGetOr zero ys (2 * ti + 1))
         else listGetOr zero ys (2 * ti)) from
    h xs.length xs ti rfl hTi
  intro n
  refine Nat.strongRecOn n (fun n ih => ?_)
  intro ys ti hLen hTi
  match ys with
  | [] => simp at hTi
  | [a] =>
    have h0 : ti = 0 := by simp at hTi; omega
    subst h0; rfl
  | a :: b :: rest =>
    cases ti with
    | zero => rfl
    | succ ti' =>
      have hRestLen : rest.length < n := by
        simp only [List.length_cons] at hLen; omega
      have hTi' : ti' < (rest.length + 1) / 2 := by
        simp only [List.length_cons] at hTi; omega
      have hRec := ih rest.length hRestLen rest ti' rfl hTi'
      change listGetOr zero (pairwiseHalvingStep addOp rest) ti' = _
      rw [hRec]
      have hLen2 : (a :: b :: rest).length = rest.length + 2 := rfl
      have hIdx0 : 2 * (ti' + 1) = 2 * ti' + 2 := by omega
      rw [hLen2, hIdx0]
      have hIdx1 : 2 * ti' + 2 + 1 = (2 * ti' + 1) + 2 := by omega
      rw [hIdx1]
      by_cases hLess : 2 * ti' + 1 < rest.length
      · have hLess2 : 2 * ti' + 1 + 2 < rest.length + 2 := by omega
        simp only [hLess, hLess2, ↓reduceIte]
        rfl
      · have hGe2 : ¬(2 * ti' + 1 + 2 < rest.length + 2) := by omega
        simp only [hLess, hGe2, ↓reduceIte]
        rfl

theorem ldsAlltreeGpuLoop_eq_reduceAllTree {α : Type} (addOp : α → α → α) (zero : α) :
    ∀ (n : Nat) (xs : List α) (buf : Nat → α),
      xs.length = n →
      (∀ i : Nat, i < n → buf i = listGetOr zero xs i) →
      ldsAlltreeGpuLoop addOp zero n buf = reduceAllTree addOp zero xs := by
  intro n
  refine Nat.strongRecOn n (fun n ih => ?_)
  intro xs buf hLen hBuf
  match xs with
  | [] =>
    have hn0 : n = 0 := by simp at hLen; omega
    subst hn0
    rw [ldsAlltreeGpuLoop]
    simp only [↓reduceDIte]
    rw [reduceAllTree]
  | [x] =>
    have hn1 : n = 1 := by simp at hLen; omega
    subst hn1
    rw [ldsAlltreeGpuLoop]
    simp only [Nat.reduceEqDiff, ↓reduceDIte]
    have h0 := hBuf 0 (by omega)
    rw [h0]
    rw [reduceAllTree]
    rfl
  | x :: y :: rest =>
    have hGe2 : 2 ≤ n := by simp only [List.length_cons] at hLen; omega
    have hNe0 : n ≠ 0 := by omega
    have hNe1 : n ≠ 1 := by omega
    rw [ldsAlltreeGpuLoop]
    simp only [hNe0, hNe1, ↓reduceDIte]
    let nextLen := (n + 1) / 2
    have hNextLt : nextLen < n := by dsimp [nextLen]; omega
    let xsNext := pairwiseHalvingStep addOp (x :: y :: rest)
    have hNextLen : xsNext.length = nextLen := by
      dsimp [xsNext, nextLen]
      rw [pairwiseHalvingStep_length, hLen]
    have hBufNext : ∀ i : Nat, i < nextLen →
        ldsSequentialPassStep addOp n buf nextLen i = listGetOr zero xsNext i := by
      intro i hi
      rw [ldsSequentialPassStep_eq_pairwise_idx addOp n buf nextLen i hi]
      have hiXs : i < ((x :: y :: rest).length + 1) / 2 := by rw [hLen]; exact hi
      rw [listGetOr_pairwiseHalvingStep_exact addOp zero (x :: y :: rest) i hiXs, hLen]
      by_cases hOdd : 2 * i + 1 < n
      · simp only [hOdd, ↓reduceIte]
        rw [hBuf (2 * i) (by omega), hBuf (2 * i + 1) (by omega)]
      · simp only [hOdd, ↓reduceIte]
        rw [hBuf (2 * i) (by omega)]
    have hRec := ih nextLen hNextLt xsNext (ldsSequentialPassStep addOp n buf nextLen) hNextLen hBufNext
    rw [hRec]
    rw [reduceAllTree]

/-- Partition a list into contiguous groups of length at most `k` (`k >= 1`). -/
def splitIntoGroupsOf {α : Type} (k : Nat) (hk : 0 < k) (xs : List α) : List (List α) :=
  match xs with
  | [] => []
  | x :: rest =>
    let cur := x :: rest
    have hDrop : (cur.drop k).length < cur.length := by
      simp only [cur, List.length_drop, List.length_cons]
      omega
    cur.take k :: splitIntoGroupsOf k hk (cur.drop k)
termination_by xs.length

/-- Reference `.safetensors` `b64_seq4_alltree` schedule (`gemv_prequant_vdot.hpp:1220`,
    `ieee754_chunk_epilogue.hpp:151`):
    1. Group `num_b64` `blk64` partials into `4`-block chunks (`foldl addOp zero`),
    2. Partition chunks into batches of `64`, reduce each batch via `reduceAllTree`,
    3. If `> 1` batch, reduce the batch sums via `reduceAllTree`. -/
def b64Seq4AlltreeChunks {α : Type} (addOp : α → α → α) (zero : α) (blocks : List α) : List α :=
  (splitIntoGroupsOf 4 (by decide) blocks).map (List.foldl addOp zero)

/-- Evaluate a partitioned list of `<= 64`-chunk batches via `reduceAllTree`. -/
def b64Seq4EvalBatches {α : Type} (addOp : α → α → α) (zero : α) : List (List α) → α
  | [] => zero
  | [b] => reduceAllTree addOp zero b
  | batches => reduceAllTree addOp zero (batches.map (reduceAllTree addOp zero))

def b64Seq4AlltreeRef {α : Type} (addOp : α → α → α) (zero : α) (chunks : List α) : α :=
  b64Seq4EvalBatches addOp zero (splitIntoGroupsOf 64 (by decide) chunks)

/-- Helper updating a single index of a `Nat → α` LDS buffer. -/
def ldsWriteAt {α : Type} (buf : Nat → α) (idx : Nat) (val : α) (j : Nat) : α :=
  if j = idx then val else buf j

/-- Top-level helper writing the first `k` elements of `batch` in permutation order `perm`
    into `ldsInit`. -/
def gpuWriteBatchLdsGo {α : Type} (zero : α) (batch : List α)
    (perm : Fin batch.length → Fin batch.length) (ldsInit : Nat → α) : Nat → (Nat → α)
  | 0 => ldsInit
  | k' + 1 =>
    if hk : k' < batch.length then
      let idx := (perm ⟨k', hk⟩).val
      ldsWriteAt (gpuWriteBatchLdsGo zero batch perm ldsInit k') idx (listGetOr zero batch idx)
    else gpuWriteBatchLdsGo zero batch perm ldsInit k'

/-- Model wave-parallel writes of `batch : List α` into `lds[0..batch.length)` in ANY
    wave-scheduling permutation `perm : Fin batch.length → Fin batch.length` before
    `_strict_barrier()`. -/
def gpuWriteBatchLds {α : Type} (zero : α) (batch : List α)
    (perm : Fin batch.length → Fin batch.length) (ldsInit : Nat → α) : Nat → α :=
  gpuWriteBatchLdsGo zero batch perm ldsInit batch.length

theorem gpuWriteBatchLdsGo_spec {α : Type} (zero : α) (batch : List α)
    (perm : Fin batch.length → Fin batch.length) (ldsInit : Nat → α)
    (k : Nat) (hkLe : k ≤ batch.length) (j : Nat) :
    gpuWriteBatchLdsGo zero batch perm ldsInit k j =
      if ∃ m : Fin batch.length, m.val < k ∧ (perm m).val = j then
        listGetOr zero batch j
      else ldsInit j := by
  induction k with
  | zero =>
    unfold gpuWriteBatchLdsGo
    simp
  | succ k' ih =>
    have hk : k' < batch.length := by omega
    unfold gpuWriteBatchLdsGo
    simp only [hk, ↓reduceDIte]
    unfold ldsWriteAt
    by_cases hj : j = (perm ⟨k', hk⟩).val
    · subst hj
      simp only [↓reduceIte]
      have hEx : ∃ m : Fin batch.length, m.val < k' + 1 ∧ (perm m).val = (perm ⟨k', hk⟩).val :=
        ⟨⟨k', hk⟩, Nat.lt_succ_self k', rfl⟩
      simp only [hEx, ↓reduceIte]
    · simp only [hj, ↓reduceIte]
      rw [ih (by omega)]
      have hIff : (∃ m : Fin batch.length, m.val < k' ∧ (perm m).val = j) ↔
          (∃ m : Fin batch.length, m.val < k' + 1 ∧ (perm m).val = j) := by
        constructor
        · rintro ⟨m, hmLt, hEq⟩
          exact ⟨m, Nat.lt_succ_of_lt hmLt, hEq⟩
        · rintro ⟨m, hmLt, hEq⟩
          by_cases hmk : m.val = k'
          · have hmFin : m = ⟨k', hk⟩ := Fin.ext hmk
            rw [hmFin] at hEq
            exact False.elim (hj hEq.symm)
          · exact ⟨m, by omega, hEq⟩
      by_cases hL : ∃ m : Fin batch.length, m.val < k' ∧ (perm m).val = j
      · have hR := hIff.mp hL
        simp [hL, hR]
      · have hR : ¬ ∃ m : Fin batch.length, m.val < k' + 1 ∧ (perm m).val = j :=
          fun h => hL (hIff.mpr h)
        simp [hL, hR]

theorem gpuWriteBatchLds_eq_on_range {α : Type} (zero : α) (batch : List α)
    (perm permInv : Fin batch.length → Fin batch.length)
    (hSurj : ∀ x, perm (permInv x) = x) (ldsInit : Nat → α) (i : Nat) (hi : i < batch.length) :
    gpuWriteBatchLds zero batch perm ldsInit i = listGetOr zero batch i := by
  unfold gpuWriteBatchLds
  rw [gpuWriteBatchLdsGo_spec zero batch perm ldsInit batch.length (Nat.le_refl _) i]
  have hHit : ∃ m : Fin batch.length, m.val < batch.length ∧ (perm m).val = i := by
    let p := permInv ⟨i, hi⟩
    exact ⟨p, p.isLt, congrArg Fin.val (hSurj ⟨i, hi⟩)⟩
  simp only [hHit, ↓reduceIte]

/-- Top-level multi-batch `b64_seq4_alltree` GPU execution loop. -/
def b64Seq4RunBatches {α : Type} (addOp : α → α → α) (zero : α)
    (batchPerms : ∀ (b : List α), Fin b.length → Fin b.length)
    (lds0 : Nat → α) (bIdx : Nat) (crossBuf : Nat → α) : List (List α) → α
  | [] => zero
  | [lastBatch] =>
    let filled := gpuWriteBatchLds zero lastBatch (batchPerms lastBatch) lds0
    let bSum := ldsAlltreeGpuLoop addOp zero lastBatch.length filled
    if bIdx = 0 then bSum
    else
      let finalCross := ldsWriteAt crossBuf (bIdx &&& 15) bSum
      ldsAlltreeGpuLoop addOp zero ((bIdx &&& 15) + 1) finalCross
  | b :: bs =>
    let filled := gpuWriteBatchLds zero b (batchPerms b) lds0
    let bSum := ldsAlltreeGpuLoop addOp zero b.length filled
    b64Seq4RunBatches addOp zero batchPerms lds0 (bIdx + 1) (ldsWriteAt crossBuf (bIdx &&& 15) bSum) bs

/-- Full GPU `b64_seq4_alltree` multi-batch execution (`b64_seq4_alltree_finish_batch_rdna4`,
    `ieee754_chunk_epilogue.hpp:151-178`) over `chunk_f32[0..64)` and cross-batch
    `chunk_f32[64..80)` with arbitrary per-batch wave arrival permutations (`chunks.length <= 1024`). -/
def b64Seq4AlltreeGpuExec {α : Type} (addOp : α → α → α) (zero : α)
    (chunks : List α)
    (batchPerms : ∀ (b : List α), Fin b.length → Fin b.length)
    (lds0 ldsCross : Nat → α) : α :=
  let batches := splitIntoGroupsOf 64 (by decide) chunks
  b64Seq4RunBatches addOp zero batchPerms lds0 0 ldsCross batches

theorem splitIntoGroupsOf_length_le_div_ceil {α : Type} (k : Nat) (hk : 0 < k) (xs : List α)
    (bound : Nat) (hLen : xs.length ≤ k * bound) :
    (splitIntoGroupsOf k hk xs).length ≤ bound := by
  induction bound generalizing xs with
  | zero =>
    have h0 : xs = [] := by
      cases xs with
      | nil => rfl
      | cons _ _ => simp at hLen
    subst h0; simp [splitIntoGroupsOf]
  | succ b ih =>
    match xs with
    | [] => simp [splitIntoGroupsOf]
    | x :: rest =>
      rw [splitIntoGroupsOf]
      simp only [List.length_cons]
      have hMul : k * (b + 1) = k * b + k := Nat.mul_succ k b
      rw [hMul] at hLen
      have hDropLe : ((x :: rest).drop k).length ≤ k * b := by
        simp only [List.length_drop, List.length_cons] at hLen ⊢
        omega
      have hSub := ih ((x :: rest).drop k) hDropLe
      omega

theorem b64Seq4AlltreeGpuExec_eq_ref {α : Type} (addOp : α → α → α) (zero : α)
    (chunks : List α) (hMax : chunks.length ≤ 1024)
    (batchPerms batchPermInvs : ∀ (b : List α), Fin b.length → Fin b.length)
    (hSurj : ∀ (b : List α) (x : Fin b.length), batchPerms b (batchPermInvs b x) = x)
    (lds0 ldsCross : Nat → α) :
    b64Seq4AlltreeGpuExec addOp zero chunks batchPerms lds0 ldsCross =
      b64Seq4AlltreeRef addOp zero chunks := by
  have hBatchesLe : (splitIntoGroupsOf 64 (by decide) chunks).length ≤ 16 :=
    splitIntoGroupsOf_length_le_div_ceil 64 (by decide) chunks 16 (by omega)
  have hNonEmptyStep : ∀ (bs : List (List α)) (b : List α) (prefixSums : List α) (crossBuf : Nat → α),
      prefixSums.length + bs.length + 1 ≤ 16 →
      (∀ i, i < prefixSums.length → crossBuf i = listGetOr zero prefixSums i) →
      b64Seq4RunBatches addOp zero batchPerms lds0 prefixSums.length crossBuf (b :: bs) =
        reduceAllTree addOp zero (prefixSums ++ (b :: bs).map (reduceAllTree addOp zero)) := by
    intro bs
    induction bs with
    | nil =>
      intro b prefixSums crossBuf hCap hCross
      have hbIdxLt : prefixSums.length < 16 := by simp at hCap; omega
      have hMask : (prefixSums.length &&& 15) = prefixSums.length := by
        have h15 : (15 : Nat) = 2 ^ 4 - 1 := rfl
        rw [h15, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hbIdxLt]
      unfold b64Seq4RunBatches
      dsimp only []
      have hBatchSum : ldsAlltreeGpuLoop addOp zero b.length
          (gpuWriteBatchLds zero b (batchPerms b) lds0) = reduceAllTree addOp zero b :=
        ldsAlltreeGpuLoop_eq_reduceAllTree addOp zero b.length b _ rfl
          (fun i hi => gpuWriteBatchLds_eq_on_range zero b (batchPerms b) (batchPermInvs b) (hSurj b) lds0 i hi)
      rw [hBatchSum, hMask]
      cases prefixSums with
      | nil =>
        simp only [List.length_nil, ↓reduceIte, List.nil_append, List.map_cons, List.map_nil]
        rw [reduceAllTree]
      | cons p ps =>
        have hNe0 : (p :: ps).length ≠ 0 := by simp
        simp only [hNe0, ↓reduceIte]
        have hLenNext : (p :: ps ++ [reduceAllTree addOp zero b]).length = (p :: ps).length + 1 := by
          simp
        have hCrossNext : ∀ i, i < (p :: ps).length + 1 →
            ldsWriteAt crossBuf (p :: ps).length (reduceAllTree addOp zero b) i =
              listGetOr zero (p :: ps ++ [reduceAllTree addOp zero b]) i := by
          intro i hi
          unfold ldsWriteAt
          by_cases hEq : i = (p :: ps).length
          · subst hEq
            simp only [↓reduceIte]
            rw [listGetOr_append_singleton_at]
          · simp only [hEq, ↓reduceIte]
            have hLt : i < (p :: ps).length := by omega
            rw [hCross i hLt, listGetOr_append_left zero (p :: ps) [reduceAllTree addOp zero b] i hLt]
        rw [ldsAlltreeGpuLoop_eq_reduceAllTree addOp zero ((p :: ps).length + 1)
            (p :: ps ++ [reduceAllTree addOp zero b])
            (ldsWriteAt crossBuf (p :: ps).length (reduceAllTree addOp zero b)) hLenNext hCrossNext]
        simp
    | cons b2 bs2 ih =>
      intro b prefixSums crossBuf hCap hCross
      have hbIdxLt : prefixSums.length < 16 := by simp at hCap; omega
      have hMask : (prefixSums.length &&& 15) = prefixSums.length := by
        have h15 : (15 : Nat) = 2 ^ 4 - 1 := rfl
        rw [h15, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hbIdxLt]
      unfold b64Seq4RunBatches
      dsimp only []
      have hBatchSum : ldsAlltreeGpuLoop addOp zero b.length
          (gpuWriteBatchLds zero b (batchPerms b) lds0) = reduceAllTree addOp zero b :=
        ldsAlltreeGpuLoop_eq_reduceAllTree addOp zero b.length b _ rfl
          (fun i hi => gpuWriteBatchLds_eq_on_range zero b (batchPerms b) (batchPermInvs b) (hSurj b) lds0 i hi)
      rw [hBatchSum, hMask]
      let pNext := prefixSums ++ [reduceAllTree addOp zero b]
      have hPLen : pNext.length = prefixSums.length + 1 := by simp [pNext]
      have hCrossNext : ∀ i, i < pNext.length →
          ldsWriteAt crossBuf prefixSums.length (reduceAllTree addOp zero b) i =
            listGetOr zero pNext i := by
        intro i hi
        rw [hPLen] at hi
        unfold ldsWriteAt
        by_cases hEq : i = prefixSums.length
        · subst hEq
          simp only [↓reduceIte]
          exact (listGetOr_append_singleton_at zero prefixSums (reduceAllTree addOp zero b)).symm
        · simp only [hEq, ↓reduceIte]
          have hLt : i < prefixSums.length := by omega
          rw [hCross i hLt]
          exact (listGetOr_append_left zero prefixSums [reduceAllTree addOp zero b] i hLt).symm
      have hCapNext : pNext.length + bs2.length + 1 ≤ 16 := by
        rw [hPLen]
        simp only [List.length_cons] at hCap
        omega
      have hRec := ih b2 pNext (ldsWriteAt crossBuf prefixSums.length (reduceAllTree addOp zero b))
        hCapNext hCrossNext
      rw [← hPLen, hRec]
      dsimp [pNext]
      simp [List.map_cons, List.append_assoc]
  unfold b64Seq4AlltreeGpuExec b64Seq4AlltreeRef
  dsimp only []
  cases hBat : splitIntoGroupsOf 64 (by decide) chunks with
  | nil => rfl
  | cons b bs =>
    have hCap0 : ([] : List α).length + bs.length + 1 ≤ 16 := by
      have : (b :: bs).length ≤ 16 := by rw [← hBat]; exact hBatchesLe
      simp only [List.length_nil, List.length_cons, Nat.zero_add] at this ⊢
      omega
    have hRes := hNonEmptyStep bs b [] ldsCross hCap0 (fun _ hi => False.elim (Nat.not_lt_zero _ hi))
    change b64Seq4RunBatches addOp zero batchPerms lds0 0 ldsCross (b :: bs) = _ at hRes
    rw [hRes]
    cases bs with
    | nil =>
      simp only [b64Seq4EvalBatches, List.nil_append, List.map_cons, List.map_nil]
      rw [reduceAllTree]
    | cons b2 bs2 =>
      simp only [b64Seq4EvalBatches, List.nil_append]

/-- Intra-`256`-col `4`-block pairwise tree `((b0 + b1) + (b2 + b3))` (`b64_256_w8_tree_quad_rdna4`,
    `ieee754_chunk_epilogue.hpp:111-128`). -/
def quadTree4 {α : Type} (addOp : α → α → α) (b0 b1 b2 b3 : α) : α :=
  addOp (addOp b0 b1) (addOp b2 b3)

/-- Unrolled `ts = 0..2` loop inside `b64_256_w8_tree_quad_rdna4` (`ieee754_chunk_epilogue.hpp:117-127`). -/
def b64256W8TreeQuadLoop {α : Type} (addOp : α → α → α) (b0 b1 b2 b3 : α) : α :=
  let x0 := b0
  let x1 := b1
  let x2 := b2
  let x3 := b3
  let x0 := addOp x0 x1
  let x1 := addOp x2 x3
  addOp x0 x1

theorem b64256W8TreeQuadLoop_eq_quadTree4 {α : Type} (addOp : α → α → α) (b0 b1 b2 b3 : α) :
    b64256W8TreeQuadLoop addOp b0 b1 b2 b3 = quadTree4 addOp b0 b1 b2 b3 :=
  rfl

/-- Left fold initialized by the first element (or `zero` if empty), matching
    `w_acc_f32 = (q == wave_id) ? x0 : addOp(w_acc_f32, x0)` (`gemv_prequant_vdot.hpp:317`). -/
def foldl1OrZero {α : Type} (addOp : α → α → α) (zero : α) : List α → α
  | [] => zero
  | x :: xs => xs.foldl addOp x

/-- Top-level helper building stride-`8` quad indices `q, q + 8, ... < nb256`. -/
def waveStride8QuadsGo (nb256 q : Nat) : List Nat :=
  if h : q < nb256 then
    have hDec : nb256 - (q + 8) < nb256 - q := by omega
    q :: waveStride8QuadsGo nb256 (q + 8)
  else []
termination_by nb256 - q

/-- Stride-`8` quad indices `q = w, w + 8, ... < nb256` assigned to Wave `w : Fin 8`. -/
def waveStride8Quads (nb256 w : Nat) : List Nat :=
  waveStride8QuadsGo nb256 w

/-- Reference `.safetensors` `b64_256_w8_tree` schedule (`ieee754_chunk_epilogue.hpp:111-147`
    & `gemv_prequant_vdot.hpp:185-325`) over `blocks : List α` (`num_b64 >= 0` blocks). -/
def b64256W8TreeRef {α : Type} (addOp : α → α → α) (zero : α) (blocks : List α) : α :=
  let nb256 := (blocks.length + 3) / 4
  let quadVal := fun q : Nat =>
    quadTree4 addOp
      (listGetOr zero blocks (4 * q))
      (listGetOr zero blocks (4 * q + 1))
      (listGetOr zero blocks (4 * q + 2))
      (listGetOr zero blocks (4 * q + 3))
  let waveAccs := (List.range 8).map (fun w =>
    foldl1OrZero addOp zero ((waveStride8Quads nb256 w).map quadVal))
  reduceAllTree addOp zero waveAccs

/-- Top-level helper executing the stride-`8` wave quad loop in `b64_256_w8_tree`. -/
def b64256W8TreeWaveLoop {α : Type} (addOp : α → α → α) (quadVal : Nat → α)
    (nb256 q : Nat) (isFirst : Bool) (acc : α) : α :=
  if h : q < nb256 then
    have hDec : nb256 - (q + 8) < nb256 - q := by omega
    let x0 := quadVal q
    let nextAcc := if isFirst then x0 else addOp acc x0
    b64256W8TreeWaveLoop addOp quadVal nb256 (q + 8) false nextAcc
  else acc
termination_by nb256 - q

/-- Exact GPU `8`-wave `b64_256_w8_tree` execution (wave quad loop + arbitrary `8`-wave LDS
    publish permutation `perm8` + Wave-0 `ldsAlltreeGpuLoop 8`). -/
def b64256W8TreeGpuExec {α : Type} (addOp : α → α → α) (zero : α) (blocks : List α)
    (perm8 : Fin 8 → Fin 8) (ldsInit : Nat → α) : α :=
  let nb256 := (blocks.length + 3) / 4
  let quadVal := fun q : Nat =>
    b64256W8TreeQuadLoop addOp
      (listGetOr zero blocks (4 * q))
      (listGetOr zero blocks (4 * q + 1))
      (listGetOr zero blocks (4 * q + 2))
      (listGetOr zero blocks (4 * q + 3))
  let waveAccs := (List.range 8).map (fun w => b64256W8TreeWaveLoop addOp quadVal nb256 w true zero)
  let filled := gpuWriteBatchLds zero waveAccs perm8 ldsInit
  ldsAlltreeGpuLoop addOp zero 8 filled

theorem waveLoop_eq_foldl1OrZero {α : Type} (addOp : α → α → α) (zero : α)
    (nb256 w : Nat) (quadVal : Nat → α) :
    b64256W8TreeWaveLoop addOp quadVal nb256 w true zero =
      foldl1OrZero addOp zero ((waveStride8Quads nb256 w).map quadVal) := by
  have hFoldAux : ∀ (k q : Nat) (acc : α), nb256 - q = k →
      b64256W8TreeWaveLoop addOp quadVal nb256 q false acc =
        ((waveStride8QuadsGo nb256 q).map quadVal).foldl addOp acc := by
    intro k
    refine Nat.strongRecOn k (fun k ih => ?_)
    intro q acc hEq
    rw [b64256W8TreeWaveLoop, waveStride8QuadsGo]
    by_cases hLt : q < nb256
    · simp only [hLt, ↓reduceDIte, List.map_cons, List.foldl_cons, Bool.false_eq_true, ↓reduceIte]
      have hSub : nb256 - (q + 8) < k := by omega
      exact ih (nb256 - (q + 8)) hSub (q + 8) (addOp acc (quadVal q)) rfl
    · simp only [hLt, ↓reduceDIte, List.map_nil, List.foldl_nil]
  rw [b64256W8TreeWaveLoop, waveStride8Quads, waveStride8QuadsGo]
  by_cases hLt : w < nb256
  · simp only [hLt, ↓reduceDIte, ↓reduceIte, List.map_cons, foldl1OrZero]
    exact hFoldAux (nb256 - (w + 8)) (w + 8) (quadVal w) rfl
  · simp only [hLt, ↓reduceDIte, List.map_nil, foldl1OrZero]

theorem b64256W8TreeGpuExec_eq_ref {α : Type} (addOp : α → α → α) (zero : α) (blocks : List α)
    (perm8 perm8Inv : Fin 8 → Fin 8) (hSurj : ∀ x, perm8 (perm8Inv x) = x)
    (ldsInit : Nat → α) :
    b64256W8TreeGpuExec addOp zero blocks perm8 ldsInit =
      b64256W8TreeRef addOp zero blocks := by
  unfold b64256W8TreeGpuExec b64256W8TreeRef
  dsimp only []
  let nb256 := (blocks.length + 3) / 4
  let quadVal := fun q : Nat =>
    quadTree4 addOp
      (listGetOr zero blocks (4 * q))
      (listGetOr zero blocks (4 * q + 1))
      (listGetOr zero blocks (4 * q + 2))
      (listGetOr zero blocks (4 * q + 3))
  let lhsList := (List.range 8).map (fun w => b64256W8TreeWaveLoop addOp quadVal nb256 w true zero)
  let waveAccs := (List.range 8).map (fun w => foldl1OrZero addOp zero ((waveStride8Quads nb256 w).map quadVal))
  have hWaveAccsEq : lhsList = waveAccs := by
    apply List.map_congr_left
    intro w _
    exact waveLoop_eq_foldl1OrZero addOp zero nb256 w quadVal
  have hWLen : waveAccs.length = 8 := by simp [waveAccs]
  have hFilled : ∀ i, i < 8 →
      gpuWriteBatchLds zero lhsList perm8 ldsInit i = listGetOr zero waveAccs i := by
    intro i hi
    have hLhs := gpuWriteBatchLds_eq_on_range zero lhsList perm8 perm8Inv hSurj ldsInit i hi
    have hRhs : listGetOr zero lhsList i = listGetOr zero waveAccs i :=
      congrArg (fun xs => listGetOr zero xs i) hWaveAccsEq
    exact hLhs.trans hRhs
  exact ldsAlltreeGpuLoop_eq_reduceAllTree addOp zero 8 waveAccs
    (gpuWriteBatchLds zero lhsList perm8 ldsInit) hWLen hFilled

/-- Concrete non-contracted `rneGridIndex 2` (`ULP = 4`, half-ULP `2`) rounding operator
    witnessing both FMA contraction drift (`0 != 4`) and non-associativity (`8 != 4`). -/
def rneStep4Add (a b : Int) : Int :=
  4 * rneGridIndex 2 (a + b)

def rneStep4Mul (a b : Int) : Int :=
  4 * rneGridIndex 2 (a * b)

def rneStep4Fma (a b c : Int) : Int :=
  4 * rneGridIndex 2 (a * b + c)

/-- **Primary Theorem 2 (`noncontracted_pairwise_tree_schedule_deterministic_exact`):**
    Complete formalization of RDNA 4 non-contracted (`#pragma clang fp contract(off)`)
    IEEE-754 pairwise chunk reduction trees across `ieee754_chunk_epilogue.hpp` and
    `gemv_prequant_vdot.hpp`:
    1. **Wave-0 LDS In-Place `reduce_alltree` (`reduce_pq_lds_alltree_rdna4`) Hazard Freedom & Exactness:**
       Sequential overwrite `buf[ti] := (2*ti+1 < len) ? addOp(buf[2*ti], buf[2*ti+1]) : buf[2*ti]`
       has zero read-after-write hazards (`ldsSequentialPassStep_unwritten_ge`) and matches
       functional `reduceAllTree addOp zero xs` for EVERY list length `K >= 0`,
    2. **`b64_seq4_alltree` (`INT8` / `subfmt 7`) GPU == `.safetensors` Reference Equivalence:**
       Across arbitrary `K` chunks (`<= 1,024`, `1..16` batches of `64`) and arbitrary per-batch
       wave scheduling permutations, GPU `b64Seq4AlltreeGpuExec` equals `b64Seq4AlltreeRef`
       element-for-element (and equals single `reduceAllTree` when `<= 64` chunks),
    3. **`b64_256_w8_tree` (`GPTQ`) GPU == `.safetensors` Reference Equivalence:**
       Across arbitrary `K >= 0` blocks (`nb256 = (K + 3) / 4` quads) and arbitrary `8`-wave
       scheduling permutations, GPU `b64256W8TreeGpuExec` (`((b0+b1)+(b2+b3))` + `8`-wave
       `reduce_w8_tree`) equals `b64256W8TreeRef` element-for-element, with `8`-wave tree
       expanding identically to `((w0+w1)+(w2+w3))+((w4+w5)+(w6+w7))`,
    4. **`0` FMA Contraction Drift & `0` Reassociation Variance Necessity Witness:**
       Non-contracted rounding separates FMA fusion (`0 != 4`) and reassociation (`8 != 4`). -/
theorem noncontracted_pairwise_tree_schedule_deterministic_exact :
    -- (1) In-place LDS `reduce_alltree` has zero RAW hazards & matches `reduceAllTree` for all `K >= 0`
    (∀ {α : Type} (addOp : α → α → α) (zero : α) (xs : List α) (buf : Nat → α),
      (∀ i, i < xs.length → buf i = listGetOr zero xs i) →
      ldsAlltreeGpuLoop addOp zero xs.length buf = reduceAllTree addOp zero xs) ∧
    -- (2) `b64_seq4_alltree` GPU == `.safetensors` reference across all `K <= 1024` chunks (`<= 64` = single tree)
    ((∀ {α : Type} (addOp : α → α → α) (zero : α) (chunks : List α)
        (batchPerms batchPermInvs : ∀ (b : List α), Fin b.length → Fin b.length)
        (_ : ∀ (b : List α) (x : Fin b.length), batchPerms b (batchPermInvs b x) = x)
        (lds0 ldsCross : Nat → α),
        chunks.length ≤ 1024 →
        b64Seq4AlltreeGpuExec addOp zero chunks batchPerms lds0 ldsCross =
          b64Seq4AlltreeRef addOp zero chunks) ∧
     (∀ {α : Type} (addOp : α → α → α) (zero : α) (chunks : List α),
        chunks.length ≤ 64 →
        b64Seq4AlltreeRef addOp zero chunks = reduceAllTree addOp zero chunks)) ∧
    -- (3) `b64_256_w8_tree` GPU == `.safetensors` reference across all `K >= 0` blocks + exact 8-wave tree shape
    ((∀ {α : Type} (addOp : α → α → α) (zero : α) (blocks : List α)
        (perm8 perm8Inv : Fin 8 → Fin 8)
        (_ : ∀ x, perm8 (perm8Inv x) = x) (ldsInit : Nat → α),
        b64256W8TreeGpuExec addOp zero blocks perm8 ldsInit =
          b64256W8TreeRef addOp zero blocks) ∧
     (∀ {α : Type} (addOp : α → α → α) (zero w0 w1 w2 w3 w4 w5 w6 w7 : α),
        reduceAllTree addOp zero [w0, w1, w2, w3, w4, w5, w6, w7] =
          addOp (addOp (addOp w0 w1) (addOp w2 w3))
                (addOp (addOp w4 w5) (addOp w6 w7)))) ∧
    -- (4) Concrete non-contracted FMA-drift & reassociation variance separation witness
    (rneStep4Add (rneStep4Mul 1 1) 2 ≠ rneStep4Fma 1 1 2 ∧
     rneStep4Add (rneStep4Add 3 3) (-1) ≠ rneStep4Add 3 (rneStep4Add 3 (-1))) := by
  refine ⟨?_, ⟨?_, ?_⟩, ⟨?_, ?_⟩, by decide⟩
  · intro α addOp zero xs buf hBuf
    exact ldsAlltreeGpuLoop_eq_reduceAllTree addOp zero xs.length xs buf rfl hBuf
  · intro α addOp zero chunks batchPerms batchPermInvs hSurj lds0 ldsCross hMax
    exact b64Seq4AlltreeGpuExec_eq_ref addOp zero chunks hMax batchPerms batchPermInvs hSurj lds0 ldsCross
  · intro α addOp zero chunks h64
    unfold b64Seq4AlltreeRef
    cases hCh : chunks with
    | nil =>
      rw [splitIntoGroupsOf, b64Seq4EvalBatches, reduceAllTree]
    | cons c cs =>
      have hTake : (c :: cs).take 64 = c :: cs := List.take_of_length_le (by rw [← hCh]; exact h64)
      have hDrop : (c :: cs).drop 64 = [] := List.drop_eq_nil_of_le (by rw [← hCh]; exact h64)
      rw [splitIntoGroupsOf, hTake, hDrop, splitIntoGroupsOf]
      rfl
  · intro α addOp zero blocks perm8 perm8Inv hSurj ldsInit
    exact b64256W8TreeGpuExec_eq_ref addOp zero blocks perm8 perm8Inv hSurj ldsInit
  · intro α addOp zero w0 w1 w2 w3 w4 w5 w6 w7
    rw [reduceAllTree]
    dsimp only [pairwiseHalvingStep]
    rw [reduceAllTree]
    dsimp only [pairwiseHalvingStep]
    rw [reduceAllTree]
    dsimp only [pairwiseHalvingStep]
    rw [reduceAllTree]

/-! ## 3. RDNA 4 Wave32 `V_DOT + permlanex16 == 16x16 WMMA` Column `0` -/

/-- Wave32 half index (`0` for lanes `0..15`, `1` for lanes `16..31`). -/
def wave32Half (lane : Fin 32) : Fin 2 :=
  ⟨lane.val / 16, by omega⟩

/-- Wave32 row index within half (`0..15`). -/
def wave32Row (lane : Fin 32) : Fin 16 :=
  ⟨lane.val % 16, by omega⟩

/-- Construct Wave32 lane `lane = half * 16 + row`. -/
def wave32Lane (half : Fin 2) (row : Fin 16) : Fin 32 :=
  ⟨half.val * 16 + row.val, by omega⟩

theorem wave32Half_wave32Lane (half : Fin 2) (row : Fin 16) :
    wave32Half (wave32Lane half row) = half := by
  apply Fin.ext
  dsimp [wave32Half, wave32Lane]
  omega

theorem wave32Row_wave32Lane (half : Fin 2) (row : Fin 16) :
    wave32Row (wave32Lane half row) = row := by
  apply Fin.ext
  dsimp [wave32Row, wave32Lane]
  omega

/-- Exact RDNA 4 `__builtin_amdgcn_permlanex16(v, v, s0, s1, false, true)` semantics:
    reads from the opposite 16-lane half (`1 - half`) at in-half index selected by nibble
    `row` of `s0` (`row < 8`) or `s1` (`row >= 8`). -/
def permlanex16Mask {α : Type} (s0 s1 : BitVec 32) (v : Fin 32 → α) (lane : Fin 32) : α :=
  let otherHalf : Nat := 1 - lane.val / 16
  let row : Nat := lane.val % 16
  let sel : Nat :=
    if row < 8 then (s0.toNat >>> (4 * row)) &&& 0xF
    else (s1.toNat >>> (4 * (row - 8))) &&& 0xF
  v ⟨otherHalf * 16 + sel, by
    have hO : otherHalf < 2 := by omega
    have hS : sel < 16 := by
      dsimp [sel]
      by_cases hR : row < 8
      · simp only [hR, ↓reduceIte]
        rw [show (0xF : Nat) = 2 ^ 4 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
        exact Nat.mod_lt _ (by decide)
      · simp only [hR, ↓reduceIte]
        rw [show (0xF : Nat) = 2 ^ 4 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
        exact Nat.mod_lt _ (by decide)
    omega⟩

theorem permlanex16_0x76543210_0xFEDCBA98_exact {α : Type} (v : Fin 32 → α) (lane : Fin 32) :
    permlanex16Mask 0x76543210#32 0xFEDCBA98#32 v lane =
      v (wave32Lane ⟨1 - (wave32Half lane).val, by dsimp [wave32Half]; omega⟩ (wave32Row lane)) := by
  have hCheck : ∀ row : Fin 16,
      (if row.val < 8 then ((0x76543210#32).toNat >>> (4 * row.val)) &&& 0xF
       else ((0xFEDCBA98#32).toNat >>> (4 * (row.val - 8))) &&& 0xF) = row.val := by
    decide
  unfold permlanex16Mask wave32Lane wave32Half wave32Row
  dsimp only []
  have hEq := hCheck ⟨lane.val % 16, by omega⟩
  dsimp only [] at hEq
  apply congrArg v
  apply Fin.ext
  dsimp only []
  rw [hEq]

/-- Extract `j`-th byte (`0..3`) from a `32`-bit packed word as signed `INT8` (`[-128, 127]`)
    when `isSigned = true` or unsigned `UINT8` (`[0, 255]`) when `isSigned = false`. -/
def unpackByteSigned (isSigned : Bool) (w : BitVec 32) (j : Fin 4) : Int :=
  let b := (w.toNat >>> (8 * j.val)) &&& 0xFF
  if isSigned then signExtendInt8 b else (b : Int)

/-- Extract `j`-th `4`-bit nibble (`0..7`) from a `32`-bit packed word as signed `INT4`
    (`[-8, 7]`) when `isSigned = true` or unsigned `UINT4` (`[0, 15]`) when `isSigned = false`. -/
def unpackNibbleSigned (isSigned : Bool) (w : BitVec 32) (j : Fin 8) : Int :=
  let nib := (w.toNat >>> (4 * j.val)) &&& 0xF
  if isSigned then signExtendInt4 nib else (nib : Int)

/-- Pack `4` raw bytes `b0, b1, b2, b3 < 256` into one little-endian `BitVec 32`. -/
def pack4BytesToU32 (b0 b1 b2 b3 : Nat) : BitVec 32 :=
  BitVec.ofNat 32 (b0 ||| (b1 <<< 8) ||| (b2 <<< 16) ||| (b3 <<< 24))

/-- Pack `8` raw nibbles `f 0 .. f 7 < 16` into one little-endian `BitVec 32`. -/
def pack8NibblesToU32 (f : Fin 8 → Nat) : BitVec 32 :=
  BitVec.ofNat 32
    ((f 0) ||| (f 1 <<< 4) ||| (f 2 <<< 8) ||| (f 3 <<< 12) |||
     (f 4 <<< 16) ||| (f 5 <<< 20) ||| (f 6 <<< 24) ||| (f 7 <<< 28))

/-- Encode signed or unsigned `8`-bit lane `v` into byte `0..255`. -/
def encodeByteSigned (isSigned : Bool) (v : Int) : Nat :=
  if isSigned then ((v + 256) % 256).toNat else v.toNat

/-- Encode signed or unsigned `4`-bit lane `v` into nibble `0..15`. -/
def encodeNibbleSigned (isSigned : Bool) (v : Int) : Nat :=
  if isSigned then ((v + 16) % 16).toNat else v.toNat

theorem nat_or_comm (a b : Nat) : a ||| b = b ||| a := by
  apply Nat.eq_of_testBit_eq; intro i; simp [Nat.testBit_or, Bool.or_comm]

theorem nat_or_assoc (a b c : Nat) : (a ||| b) ||| c = a ||| (b ||| c) := by
  apply Nat.eq_of_testBit_eq; intro i; simp [Nat.testBit_or, Bool.or_assoc]

theorem nat_or_shiftLeft_dist (a b k : Nat) : (a <<< k) ||| (b <<< k) = (a ||| b) <<< k := by
  apply Nat.eq_of_testBit_eq; intro i
  simp only [Nat.testBit_or, Nat.testBit_shiftLeft]
  by_cases h : k ≤ i <;> simp [h]

theorem nat_shiftLeft_add (a k m : Nat) : a <<< (k + m) = (a <<< m) <<< k := by
  apply Nat.eq_of_testBit_eq; intro i
  simp only [Nat.testBit_shiftLeft]
  by_cases hk : k ≤ i
  · have hSub : m ≤ i - k ↔ k + m ≤ i := by omega
    by_cases hkm : k + m ≤ i
    · have hm : m ≤ i - k := hSub.mpr hkm
      have hEq : i - (k + m) = i - k - m := by omega
      simp [hk, hkm, hm, hEq]
    · have hNm : ¬(m ≤ i - k) := fun hm => hkm (hSub.mp hm)
      simp [hk, hkm, hNm]
  · have hNkm : ¬(k + m ≤ i) := by omega
    simp [hk, hNkm]

theorem nat_or_shiftLeft8_eq_add_mul (lo hi : Nat) (hLo : lo < 256) :
    lo ||| (hi <<< 8) = lo + hi * 256 := by
  rw [nat_or_comm, shiftLeft_or_eq_mul_add hi lo 8 hLo]
  omega

theorem pack4BytesToU32_toNat (b0 b1 b2 b3 : Nat)
    (h0 : b0 < 256) (h1 : b1 < 256) (h2 : b2 < 256) (h3 : b3 < 256) :
    (pack4BytesToU32 b0 b1 b2 b3).toNat =
      b0 + b1 * 256 + b2 * 65536 + b3 * 16777216 := by
  unfold pack4BytesToU32
  rw [BitVec.toNat_ofNat]
  have h23 : b2 ||| (b3 <<< 8) = b2 + b3 * 256 :=
    nat_or_shiftLeft8_eq_add_mul b2 b3 h2
  have h23Shift : (b2 <<< 16) ||| (b3 <<< 24) = (b2 + b3 * 256) <<< 16 := by
    rw [show (24 : Nat) = 16 + 8 from rfl, nat_shiftLeft_add b3 16 8,
        nat_or_shiftLeft_dist, h23]
  have h123 : (b1 <<< 8) ||| ((b2 <<< 16) ||| (b3 <<< 24)) = (b1 + (b2 + b3 * 256) * 256) <<< 8 := by
    rw [h23Shift, show (16 : Nat) = 8 + 8 from rfl, nat_shiftLeft_add _ 8 8,
        nat_or_shiftLeft_dist, nat_or_shiftLeft8_eq_add_mul b1 _ h1]
  have h0123 : b0 ||| (b1 <<< 8) ||| (b2 <<< 16) ||| (b3 <<< 24) =
      b0 + b1 * 256 + b2 * 65536 + b3 * 16777216 := by
    rw [nat_or_assoc (b0 ||| (b1 <<< 8)) (b2 <<< 16) (b3 <<< 24),
        nat_or_assoc b0 (b1 <<< 8) _, h123, nat_or_shiftLeft8_eq_add_mul b0 _ h0]
    omega
  rw [h0123]
  have hPow32 : (2 ^ 32 : Nat) = 4294967296 := by decide
  rw [hPow32]
  exact Nat.mod_eq_of_lt (by omega)

theorem unpackByteSigned_pack4 (isSigned : Bool) (v0 v1 v2 v3 : Int)
    (hv0 : if isSigned then -128 ≤ v0 ∧ v0 ≤ 127 else 0 ≤ v0 ∧ v0 ≤ 255)
    (hv1 : if isSigned then -128 ≤ v1 ∧ v1 ≤ 127 else 0 ≤ v1 ∧ v1 ≤ 255)
    (hv2 : if isSigned then -128 ≤ v2 ∧ v2 ≤ 127 else 0 ≤ v2 ∧ v2 ≤ 255)
    (hv3 : if isSigned then -128 ≤ v3 ∧ v3 ≤ 127 else 0 ≤ v3 ∧ v3 ≤ 255) :
    let w := pack4BytesToU32 (encodeByteSigned isSigned v0) (encodeByteSigned isSigned v1)
               (encodeByteSigned isSigned v2) (encodeByteSigned isSigned v3)
    unpackByteSigned isSigned w 0 = v0 ∧
    unpackByteSigned isSigned w 1 = v1 ∧
    unpackByteSigned isSigned w 2 = v2 ∧
    unpackByteSigned isSigned w 3 = v3 := by
  have hEnc : ∀ v : Int, (if isSigned then -128 ≤ v ∧ v ≤ 127 else 0 ≤ v ∧ v ≤ 255) →
      encodeByteSigned isSigned v < 256 ∧
      (if isSigned then signExtendInt8 (encodeByteSigned isSigned v) else (encodeByteSigned isSigned v : Int)) = v := by
    intro v hv
    cases isSigned
    · simp only [Bool.false_eq_true, ↓reduceIte] at hv ⊢
      unfold encodeByteSigned
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact ⟨by omega, by omega⟩
    · simp only [↓reduceIte] at hv ⊢
      unfold encodeByteSigned
      simp only [↓reduceIte]
      have hm0 : 0 ≤ (v + 256) % 256 := Int.emod_nonneg (v + 256) (by decide)
      have hmLt : (v + 256) % 256 < 256 := Int.emod_lt_of_pos (v + 256) (by decide)
      have hLt : ((v + 256) % 256).toNat < 256 := by omega
      have hExt := (vnni_int8_xor128_bijection.2 v hv.1 hv.2).2.1
      exact ⟨hLt, hExt⟩
  have e0 := hEnc v0 hv0
  have e1 := hEnc v1 hv1
  have e2 := hEnc v2 hv2
  have e3 := hEnc v3 hv3
  have hPack := pack4BytesToU32_toNat _ _ _ _ e0.1 e1.1 e2.1 e3.1
  have hMask : (0xFF : Nat) = 2 ^ 8 - 1 := rfl
  have hF0 : (0 : Fin 4).val = 0 := rfl
  have hF1 : (1 : Fin 4).val = 1 := rfl
  have hF2 : (2 : Fin 4).val = 2 := rfl
  have hF3 : (3 : Fin 4).val = 3 := rfl
  unfold unpackByteSigned
  dsimp only []
  rw [hF0, hF1, hF2, hF3, hPack,
      Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow,
      Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow,
      hMask, Nat.and_two_pow_sub_one_eq_mod, Nat.and_two_pow_sub_one_eq_mod,
      Nat.and_two_pow_sub_one_eq_mod, Nat.and_two_pow_sub_one_eq_mod]
  have b0Lt := e0.1; have b1Lt := e1.1; have b2Lt := e2.1; have b3Lt := e3.1
  have hm0 : (encodeByteSigned isSigned v0 + encodeByteSigned isSigned v1 * 256 +
      encodeByteSigned isSigned v2 * 65536 + encodeByteSigned isSigned v3 * 16777216) / 2 ^ (8 * 0) % 2 ^ 8 =
      encodeByteSigned isSigned v0 := by omega
  have hm1 : (encodeByteSigned isSigned v0 + encodeByteSigned isSigned v1 * 256 +
      encodeByteSigned isSigned v2 * 65536 + encodeByteSigned isSigned v3 * 16777216) / 2 ^ (8 * 1) % 2 ^ 8 =
      encodeByteSigned isSigned v1 := by omega
  have hm2 : (encodeByteSigned isSigned v0 + encodeByteSigned isSigned v1 * 256 +
      encodeByteSigned isSigned v2 * 65536 + encodeByteSigned isSigned v3 * 16777216) / 2 ^ (8 * 2) % 2 ^ 8 =
      encodeByteSigned isSigned v2 := by omega
  have hm3 : (encodeByteSigned isSigned v0 + encodeByteSigned isSigned v1 * 256 +
      encodeByteSigned isSigned v2 * 65536 + encodeByteSigned isSigned v3 * 16777216) / 2 ^ (8 * 3) % 2 ^ 8 =
      encodeByteSigned isSigned v3 := by omega
  rw [hm0, hm1, hm2, hm3]
  exact ⟨e0.2, e1.2, e2.2, e3.2⟩

theorem unpackNibbleSigned_pack8 (isSigned : Bool) (f : Fin 8 → Int)
    (hf : ∀ j : Fin 8, if isSigned then -8 ≤ f j ∧ f j ≤ 7 else 0 ≤ f j ∧ f j ≤ 15) :
    let w := pack8NibblesToU32 (fun j => encodeNibbleSigned isSigned (f j))
    ∀ j : Fin 8, unpackNibbleSigned isSigned w j = f j := by
  dsimp only []
  have hEnc : ∀ v : Int, (if isSigned then -8 ≤ v ∧ v ≤ 7 else 0 ≤ v ∧ v ≤ 15) →
      encodeNibbleSigned isSigned v < 16 ∧
      (if isSigned then signExtendInt4 (encodeNibbleSigned isSigned v) else (encodeNibbleSigned isSigned v : Int)) = v := by
    intro v hv
    cases isSigned
    · simp only [Bool.false_eq_true, ↓reduceIte] at hv ⊢
      unfold encodeNibbleSigned
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact ⟨by omega, by omega⟩
    · simp only [↓reduceIte] at hv ⊢
      unfold encodeNibbleSigned
      simp only [↓reduceIte]
      have hm0 : 0 ≤ (v + 16) % 16 := Int.emod_nonneg (v + 16) (by decide)
      have hmLt : (v + 16) % 16 < 16 := Int.emod_lt_of_pos (v + 16) (by decide)
      have hExt := (vnni_int4_xor8_bijection.2 v hv.1 hv.2).2.1
      exact ⟨by omega, hExt⟩
  let g : Fin 8 → Nat := fun j => encodeNibbleSigned isSigned (f j)
  have hgLt : ∀ j : Fin 8, g j < 16 := fun j => (hEnc (f j) (hf j)).1
  have hgEq : ∀ j : Fin 8,
      (if isSigned then signExtendInt4 (g j) else (g j : Int)) = f j :=
    fun j => (hEnc (f j) (hf j)).2
  have hHit : ∀ (m k t : Nat), t < 4 → (m <<< k).testBit (k + t) = m.testBit t := by
    intro m k t _
    rw [Nat.testBit_shiftLeft]
    have hLe : k ≤ k + t := by omega
    have hSub : k + t - k = t := by omega
    simp [hLe, hSub]
  have hMiss0 : ∀ (m u : Nat), m < 16 → 4 ≤ u → m.testBit u = false := by
    intro m u hm hu
    have hPow : (2 ^ 4 : Nat) ≤ 2 ^ u := Nat.pow_le_pow_right (by decide : 0 < 2) hu
    exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by omega : m < 2 ^ 4) hPow)
  have hMiss : ∀ (m off u : Nat), m < 16 → (u < off ∨ off + 4 ≤ u) →
      (m <<< off).testBit u = false := by
    intro m off u hm hOut
    rw [Nat.testBit_shiftLeft]
    rcases hOut with hLt | hGe
    · simp [show ¬(off ≤ u) by omega]
    · by_cases hLe : off ≤ u
      · simp only [hLe, decide_true, Bool.true_and]
        exact hMiss0 m (u - off) hm (by omega)
      · simp [hLe]
  have hBit : ∀ (j : Fin 8) (t : Fin 4),
      (((pack8NibblesToU32 g).toNat >>> (4 * j.val)) &&& 0xF).testBit t.val = (g j).testBit t.val := by
    intro j t
    unfold pack8NibblesToU32
    rw [BitVec.toNat_ofNat]
    have hMask15 : (0xF : Nat) = 2 ^ 4 - 1 := rfl
    rw [hMask15, Nat.and_two_pow_sub_one_eq_mod]
    have htLt4 : t.val < 4 := t.isLt
    have hModTest : ∀ n : Nat, (n % 2 ^ 4).testBit t.val = n.testBit t.val := by
      intro n
      have h := Nat.testBit_mod_two_pow n 4 t.val
      simp only [htLt4] at h
      exact h
    rw [hModTest, Nat.testBit_shiftRight]
    have hMod32 : ∀ n : Nat, (n % 2 ^ 32).testBit (4 * j.val + t.val) = n.testBit (4 * j.val + t.val) := by
      intro n
      have hLt32 : 4 * j.val + t.val < 32 := by omega
      have h := Nat.testBit_mod_two_pow n 32 (4 * j.val + t.val)
      simp only [hLt32] at h
      exact h
    rw [hMod32]
    simp only [Nat.testBit_or]
    rcases j with ⟨jv, hjv⟩
    match jv with
    | 0 =>
      dsimp only [Fin.val_zero]
      rw [Nat.mul_zero, Nat.zero_add]
      rw [hMiss _ 4 _ (hgLt _) (by omega), hMiss _ 8 _ (hgLt _) (by omega),
          hMiss _ 12 _ (hgLt _) (by omega), hMiss _ 16 _ (hgLt _) (by omega),
          hMiss _ 20 _ (hgLt _) (by omega), hMiss _ 24 _ (hgLt _) (by omega),
          hMiss _ 28 _ (hgLt _) (by omega)]
      simp [Bool.or_false]
    | 1 =>
      dsimp only []
      rw [show (4 * 1 : Nat) = 4 from rfl]
      rw [hMiss0 _ _ (hgLt _) (by omega), hHit _ 4 t.val htLt4,
          hMiss _ 8 _ (hgLt _) (by omega), hMiss _ 12 _ (hgLt _) (by omega),
          hMiss _ 16 _ (hgLt _) (by omega), hMiss _ 20 _ (hgLt _) (by omega),
          hMiss _ 24 _ (hgLt _) (by omega), hMiss _ 28 _ (hgLt _) (by omega)]
      simp [Bool.false_or, Bool.or_false]
    | 2 =>
      dsimp only []
      rw [show (4 * 2 : Nat) = 8 from rfl]
      rw [hMiss0 _ _ (hgLt _) (by omega), hMiss _ 4 _ (hgLt _) (by omega),
          hHit _ 8 t.val htLt4, hMiss _ 12 _ (hgLt _) (by omega),
          hMiss _ 16 _ (hgLt _) (by omega), hMiss _ 20 _ (hgLt _) (by omega),
          hMiss _ 24 _ (hgLt _) (by omega), hMiss _ 28 _ (hgLt _) (by omega)]
      simp [Bool.false_or, Bool.or_false]
    | 3 =>
      dsimp only []
      rw [show (4 * 3 : Nat) = 12 from rfl]
      rw [hMiss0 _ _ (hgLt _) (by omega), hMiss _ 4 _ (hgLt _) (by omega),
          hMiss _ 8 _ (hgLt _) (by omega), hHit _ 12 t.val htLt4,
          hMiss _ 16 _ (hgLt _) (by omega), hMiss _ 20 _ (hgLt _) (by omega),
          hMiss _ 24 _ (hgLt _) (by omega), hMiss _ 28 _ (hgLt _) (by omega)]
      simp [Bool.false_or, Bool.or_false]
    | 4 =>
      dsimp only []
      rw [show (4 * 4 : Nat) = 16 from rfl]
      rw [hMiss0 _ _ (hgLt _) (by omega), hMiss _ 4 _ (hgLt _) (by omega),
          hMiss _ 8 _ (hgLt _) (by omega), hMiss _ 12 _ (hgLt _) (by omega),
          hHit _ 16 t.val htLt4, hMiss _ 20 _ (hgLt _) (by omega),
          hMiss _ 24 _ (hgLt _) (by omega), hMiss _ 28 _ (hgLt _) (by omega)]
      simp [Bool.false_or, Bool.or_false]
    | 5 =>
      dsimp only []
      rw [show (4 * 5 : Nat) = 20 from rfl]
      rw [hMiss0 _ _ (hgLt _) (by omega), hMiss _ 4 _ (hgLt _) (by omega),
          hMiss _ 8 _ (hgLt _) (by omega), hMiss _ 12 _ (hgLt _) (by omega),
          hMiss _ 16 _ (hgLt _) (by omega), hHit _ 20 t.val htLt4,
          hMiss _ 24 _ (hgLt _) (by omega), hMiss _ 28 _ (hgLt _) (by omega)]
      simp [Bool.false_or, Bool.or_false]
    | 6 =>
      dsimp only []
      rw [show (4 * 6 : Nat) = 24 from rfl]
      rw [hMiss0 _ _ (hgLt _) (by omega), hMiss _ 4 _ (hgLt _) (by omega),
          hMiss _ 8 _ (hgLt _) (by omega), hMiss _ 12 _ (hgLt _) (by omega),
          hMiss _ 16 _ (hgLt _) (by omega), hMiss _ 20 _ (hgLt _) (by omega),
          hHit _ 24 t.val htLt4, hMiss _ 28 _ (hgLt _) (by omega)]
      simp [Bool.false_or, Bool.or_false]
    | 7 =>
      dsimp only []
      rw [show (4 * 7 : Nat) = 28 from rfl]
      rw [hMiss0 _ _ (hgLt _) (by omega), hMiss _ 4 _ (hgLt _) (by omega),
          hMiss _ 8 _ (hgLt _) (by omega), hMiss _ 12 _ (hgLt _) (by omega),
          hMiss _ 16 _ (hgLt _) (by omega), hMiss _ 20 _ (hgLt _) (by omega),
          hMiss _ 24 _ (hgLt _) (by omega), hHit _ 28 t.val htLt4]
      simp [Bool.false_or]
    | _ + 8 => omega
  intro j
  unfold unpackNibbleSigned
  have hNibEq : ((pack8NibblesToU32 g).toNat >>> (4 * j.val)) &&& 0xF = g j := by
    apply Nat.eq_of_testBit_eq
    intro i
    by_cases hi4 : i < 4
    · exact hBit j ⟨i, hi4⟩
    · have hMask15 : (0xF : Nat) = 2 ^ 4 - 1 := rfl
      rw [hMask15, Nat.and_two_pow_sub_one_eq_mod]
      have hL : (((pack8NibblesToU32 g).toNat >>> (4 * j.val)) % 2 ^ 4).testBit i = false := by
        have hPow : (2 ^ 4 : Nat) ≤ 2 ^ i := Nat.pow_le_pow_right (by decide : 0 < 2) (by omega)
        exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (Nat.mod_lt _ (by decide)) hPow)
      have hR : (g j).testBit i = false := by
        have hPow : (2 ^ 4 : Nat) ≤ 2 ^ i := Nat.pow_le_pow_right (by decide : 0 < 2) (by omega)
        exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by have := hgLt j; omega : g j < 2 ^ 4) hPow)
      rw [hL, hR]
  change (if isSigned then signExtendInt4 (((pack8NibblesToU32 g).toNat >>> (4 * j.val)) &&& 0xF)
      else ((((pack8NibblesToU32 g).toNat >>> (4 * j.val)) &&& 0xF : Nat) : Int)) = f j
  rw [hNibEq, hgEq j]

/-- Exact RDNA 4 `v_dot4_i32_iu8` (`__builtin_amdgcn_sudot4`) semantics over `Int`. -/
def sudot4Int (aSigned : Bool) (a : BitVec 32) (bSigned : Bool) (b : BitVec 32) (acc : Int) : Int :=
  acc + finSum 4 (fun j => unpackByteSigned aSigned a j * unpackByteSigned bSigned b j)

/-- Exact RDNA 4 `v_dot8_i32_iu4` (`__builtin_amdgcn_sudot8`) semantics over `Int`. -/
def sudot8Int (aSigned : Bool) (a : BitVec 32) (bSigned : Bool) (b : BitVec 32) (acc : Int) : Int :=
  acc + finSum 8 (fun j => unpackNibbleSigned aSigned a j * unpackNibbleSigned bSigned b j)

/-- Modulo-`2^32` (`BitVec 32`) `v_dot4_i32_iu8` semantics. -/
def sudot4Bv32 (aSigned : Bool) (a : BitVec 32) (bSigned : Bool) (b : BitVec 32)
    (acc : BitVec 32) : BitVec 32 :=
  acc + bv32OfSigned (finSum 4 (fun j => unpackByteSigned aSigned a j * unpackByteSigned bSigned b j))

/-- Modulo-`2^32` (`BitVec 32`) `v_dot8_i32_iu4` semantics. -/
def sudot8Bv32 (aSigned : Bool) (a : BitVec 32) (bSigned : Bool) (b : BitVec 32)
    (acc : BitVec 32) : BitVec 32 :=
  acc + bv32OfSigned (finSum 8 (fun j => unpackNibbleSigned aSigned a j * unpackNibbleSigned bSigned b j))

theorem bv32OfSigned_add (a b : Int) :
    bv32OfSigned (a + b) = bv32OfSigned a + bv32OfSigned b := by
  unfold bv32OfSigned
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_add, BitVec.toNat_ofNat, BitVec.toNat_ofNat, BitVec.toNat_ofNat]
  have hPow : (2 ^ 32 : Nat) = 4294967296 := by decide
  rw [hPow]
  have hModA0 : 0 ≤ a % 4294967296 := Int.emod_nonneg a (by decide)
  have hModALt : a % 4294967296 < 4294967296 := Int.emod_lt_of_pos a (by decide)
  have hModB0 : 0 ≤ b % 4294967296 := Int.emod_nonneg b (by decide)
  have hModBLt : b % 4294967296 < 4294967296 := Int.emod_lt_of_pos b (by decide)
  have hModAB0 : 0 ≤ (a + b) % 4294967296 := Int.emod_nonneg (a + b) (by decide)
  have hModABLt : (a + b) % 4294967296 < 4294967296 := Int.emod_lt_of_pos (a + b) (by decide)
  have hDecomp : a + b = 4294967296 * (a / 4294967296 + b / 4294967296) +
      (a % 4294967296 + b % 4294967296) := by
    have ha := Int.mul_ediv_add_emod a 4294967296
    have hb := Int.mul_ediv_add_emod b 4294967296
    rw [Int.mul_add]
    omega
  have hModEq : (a + b) % 4294967296 = (a % 4294967296 + b % 4294967296) % 4294967296 := by
    conv => lhs; rw [hDecomp]
    rw [Int.add_comm (4294967296 * _), Int.mul_comm 4294967296 _, Int.add_mul_emod_self_right]
  have hNatModEq : ((a + b) % 4294967296).toNat =
      ((a % 4294967296).toNat + (b % 4294967296).toNat) % 4294967296 := by
    rw [hModEq]
    omega
  have hModHab : ((a + b) % 4294967296).toNat % 4294967296 = ((a + b) % 4294967296).toNat :=
    Nat.mod_eq_of_lt (by omega)
  have hModHa : (a % 4294967296).toNat % 4294967296 = (a % 4294967296).toNat :=
    Nat.mod_eq_of_lt (by omega)
  have hModHb : (b % 4294967296).toNat % 4294967296 = (b % 4294967296).toNat :=
    Nat.mod_eq_of_lt (by omega)
  rw [hModHab, hModHa, hModHb]
  exact hNatModEq

/-- Row/half helper for `vdot4_k8_i32_iu8_rdna4` over `Int` (avoids dependent `Fin.mk` motives). -/
def vdot4HalfRowInt (aSigned bSigned : Bool) (W : Fin 16 → Fin 16 → Int) (x : Fin 16 → Int)
    (h : Fin 2) (r : Fin 16) : Int :=
  let va0 := pack4BytesToU32
    (encodeByteSigned aSigned (W r ⟨8 * h.val + 0, by omega⟩))
    (encodeByteSigned aSigned (W r ⟨8 * h.val + 1, by omega⟩))
    (encodeByteSigned aSigned (W r ⟨8 * h.val + 2, by omega⟩))
    (encodeByteSigned aSigned (W r ⟨8 * h.val + 3, by omega⟩))
  let va1 := pack4BytesToU32
    (encodeByteSigned aSigned (W r ⟨8 * h.val + 4, by omega⟩))
    (encodeByteSigned aSigned (W r ⟨8 * h.val + 5, by omega⟩))
    (encodeByteSigned aSigned (W r ⟨8 * h.val + 6, by omega⟩))
    (encodeByteSigned aSigned (W r ⟨8 * h.val + 7, by omega⟩))
  let vb0 := pack4BytesToU32
    (encodeByteSigned bSigned (x ⟨8 * h.val + 0, by omega⟩))
    (encodeByteSigned bSigned (x ⟨8 * h.val + 1, by omega⟩))
    (encodeByteSigned bSigned (x ⟨8 * h.val + 2, by omega⟩))
    (encodeByteSigned bSigned (x ⟨8 * h.val + 3, by omega⟩))
  let vb1 := pack4BytesToU32
    (encodeByteSigned bSigned (x ⟨8 * h.val + 4, by omega⟩))
    (encodeByteSigned bSigned (x ⟨8 * h.val + 5, by omega⟩))
    (encodeByteSigned bSigned (x ⟨8 * h.val + 6, by omega⟩))
    (encodeByteSigned bSigned (x ⟨8 * h.val + 7, by omega⟩))
  sudot4Int aSigned va1 bSigned vb1 (sudot4Int aSigned va0 bSigned vb0 0)

/-- `vdot4_k8_i32_iu8_rdna4` (`vdot_and_wmma_ops.hpp:232`) followed by `sum_halves_i32_permlanex16_rdna4`
    over `Int` on Wave32 `[16 x 64]` layout (`lane = half * 16 + row`). -/
def vdot4HalfLaneInt (aSigned bSigned : Bool) (W : Fin 16 → Fin 16 → Int) (x : Fin 16 → Int)
    (lane : Fin 32) : Int :=
  vdot4HalfRowInt aSigned bSigned W x (wave32Half lane) (wave32Row lane)

def vdot4K16MergedInt (aSigned bSigned : Bool) (W : Fin 16 → Fin 16 → Int) (x : Fin 16 → Int)
    (lane : Fin 32) : Int :=
  let v := vdot4HalfLaneInt aSigned bSigned W x
  v lane + permlanex16Mask 0x76543210#32 0xFEDCBA98#32 v lane

def vdot4HalfRowBv32 (aSigned bSigned : Bool) (W : Fin 16 → Fin 16 → Int) (x : Fin 16 → Int)
    (h : Fin 2) (r : Fin 16) : BitVec 32 :=
  let va0 := pack4BytesToU32
    (encodeByteSigned aSigned (W r ⟨8 * h.val + 0, by omega⟩))
    (encodeByteSigned aSigned (W r ⟨8 * h.val + 1, by omega⟩))
    (encodeByteSigned aSigned (W r ⟨8 * h.val + 2, by omega⟩))
    (encodeByteSigned aSigned (W r ⟨8 * h.val + 3, by omega⟩))
  let va1 := pack4BytesToU32
    (encodeByteSigned aSigned (W r ⟨8 * h.val + 4, by omega⟩))
    (encodeByteSigned aSigned (W r ⟨8 * h.val + 5, by omega⟩))
    (encodeByteSigned aSigned (W r ⟨8 * h.val + 6, by omega⟩))
    (encodeByteSigned aSigned (W r ⟨8 * h.val + 7, by omega⟩))
  let vb0 := pack4BytesToU32
    (encodeByteSigned bSigned (x ⟨8 * h.val + 0, by omega⟩))
    (encodeByteSigned bSigned (x ⟨8 * h.val + 1, by omega⟩))
    (encodeByteSigned bSigned (x ⟨8 * h.val + 2, by omega⟩))
    (encodeByteSigned bSigned (x ⟨8 * h.val + 3, by omega⟩))
  let vb1 := pack4BytesToU32
    (encodeByteSigned bSigned (x ⟨8 * h.val + 4, by omega⟩))
    (encodeByteSigned bSigned (x ⟨8 * h.val + 5, by omega⟩))
    (encodeByteSigned bSigned (x ⟨8 * h.val + 6, by omega⟩))
    (encodeByteSigned bSigned (x ⟨8 * h.val + 7, by omega⟩))
  sudot4Bv32 aSigned va1 bSigned vb1 (sudot4Bv32 aSigned va0 bSigned vb0 0#32)

def vdot4HalfLaneBv32 (aSigned bSigned : Bool) (W : Fin 16 → Fin 16 → Int) (x : Fin 16 → Int)
    (lane : Fin 32) : BitVec 32 :=
  vdot4HalfRowBv32 aSigned bSigned W x (wave32Half lane) (wave32Row lane)

def vdot4K16MergedBv32 (aSigned bSigned : Bool) (W : Fin 16 → Fin 16 → Int) (x : Fin 16 → Int)
    (lane : Fin 32) : BitVec 32 :=
  let v := vdot4HalfLaneBv32 aSigned bSigned W x
  v lane + permlanex16Mask 0x76543210#32 0xFEDCBA98#32 v lane

def vdot8HalfRowInt (aSigned bSigned : Bool) (W : Fin 16 → Fin 16 → Int) (x : Fin 16 → Int)
    (h : Fin 2) (r : Fin 16) : Int :=
  let va := pack8NibblesToU32 (fun j => encodeNibbleSigned aSigned (W r ⟨8 * h.val + j.val, by omega⟩))
  let vb := pack8NibblesToU32 (fun j => encodeNibbleSigned bSigned (x ⟨8 * h.val + j.val, by omega⟩))
  sudot8Int aSigned va bSigned vb 0

/-- `vdot8_i32_iu4_rdna4` (`vdot_and_wmma_ops.hpp:265`) followed by `sum_halves_i32_permlanex16_rdna4`
    over `Int` and `BitVec 32` on Wave32 `[16 x 64]` layout (`lane = half * 16 + row`). -/
def vdot8HalfLaneInt (aSigned bSigned : Bool) (W : Fin 16 → Fin 16 → Int) (x : Fin 16 → Int)
    (lane : Fin 32) : Int :=
  vdot8HalfRowInt aSigned bSigned W x (wave32Half lane) (wave32Row lane)

def vdot8K16MergedInt (aSigned bSigned : Bool) (W : Fin 16 → Fin 16 → Int) (x : Fin 16 → Int)
    (lane : Fin 32) : Int :=
  let v := vdot8HalfLaneInt aSigned bSigned W x
  v lane + permlanex16Mask 0x76543210#32 0xFEDCBA98#32 v lane

def vdot8HalfRowBv32 (aSigned bSigned : Bool) (W : Fin 16 → Fin 16 → Int) (x : Fin 16 → Int)
    (h : Fin 2) (r : Fin 16) : BitVec 32 :=
  let va := pack8NibblesToU32 (fun j => encodeNibbleSigned aSigned (W r ⟨8 * h.val + j.val, by omega⟩))
  let vb := pack8NibblesToU32 (fun j => encodeNibbleSigned bSigned (x ⟨8 * h.val + j.val, by omega⟩))
  sudot8Bv32 aSigned va bSigned vb 0#32

def vdot8HalfLaneBv32 (aSigned bSigned : Bool) (W : Fin 16 → Fin 16 → Int) (x : Fin 16 → Int)
    (lane : Fin 32) : BitVec 32 :=
  vdot8HalfRowBv32 aSigned bSigned W x (wave32Half lane) (wave32Row lane)

def vdot8K16MergedBv32 (aSigned bSigned : Bool) (W : Fin 16 → Fin 16 → Int) (x : Fin 16 → Int)
    (lane : Fin 32) : BitVec 32 :=
  let v := vdot8HalfLaneBv32 aSigned bSigned W x
  v lane + permlanex16Mask 0x76543210#32 0xFEDCBA98#32 v lane

/-- Exact `16x16` `WMMA` integer matrix multiply `C[r, c] = sum_{k<16} W[r, k] * X[k, c]`. -/
def wmma16x16Int (W X : Fin 16 → Fin 16 → Int) (r c : Fin 16) : Int :=
  dotN 16 (W r) (fun k => X k c)

def fdot2HalfRowAcc {α : Type} (fdot2Step : α → (α × α) → (α × α) → α) (zero : α)
    (W : Fin 16 → Fin 16 → α) (x : Fin 16 → α) (h : Fin 2) (r : Fin 16) : α :=
  let p := fun (j : Nat) (hj : 8 * h.val + j < 16) =>
    ((W r ⟨8 * h.val + j, hj⟩), (x ⟨8 * h.val + j, hj⟩))
  let a0 := fdot2Step zero ((p 0 (by omega)).1, (p 1 (by omega)).1) ((p 0 (by omega)).2, (p 1 (by omega)).2)
  let a1 := fdot2Step a0   ((p 2 (by omega)).1, (p 3 (by omega)).1) ((p 2 (by omega)).2, (p 3 (by omega)).2)
  let a2 := fdot2Step a1   ((p 4 (by omega)).1, (p 5 (by omega)).1) ((p 4 (by omega)).2, (p 5 (by omega)).2)
  fdot2Step a2             ((p 6 (by omega)).1, (p 7 (by omega)).1) ((p 6 (by omega)).2, (p 7 (by omega)).2)

/-- Pairwise `FP32` `fdot2` half-wave accumulation (`fdot2_short8_rdna4` / `fdot2_half8_rdna4`,
    `vdot_and_wmma_ops.hpp:293-313`) + `sum_halves_f32_permlanex16_rdna4`. -/
def fdot2HalfAcc {α : Type} (fdot2Step : α → (α × α) → (α × α) → α) (zero : α)
    (W : Fin 16 → Fin 16 → α) (x : Fin 16 → α) (lane : Fin 32) : α :=
  fdot2HalfRowAcc fdot2Step zero W x (wave32Half lane) (wave32Row lane)

def vdotFdot2Merged {α : Type} (fdot2Step : α → (α × α) → (α × α) → α) (addOp : α → α → α)
    (zero : α) (W : Fin 16 → Fin 16 → α) (x : Fin 16 → α) (lane : Fin 32) : α :=
  let v := fdot2HalfAcc fdot2Step zero W x
  addOp (v lane) (permlanex16Mask 0x76543210#32 0xFEDCBA98#32 v lane)

/-- Matching pairwise `16x16` `WMMA` column `0` evaluation (`half 0` pairwise + `half 1` pairwise). -/
def wmmaCol0MatchingPairwise {α : Type} (fdot2Step : α → (α × α) → (α × α) → α)
    (addOp : α → α → α) (zero : α) (W X : Fin 16 → Fin 16 → α) (r : Fin 16) : α :=
  let x := fun k => X k 0
  addOp (fdot2HalfAcc fdot2Step zero W x (wave32Lane 0 r))
        (fdot2HalfAcc fdot2Step zero W x (wave32Lane 1 r))

theorem dot16_eq_sum_halves (f : Fin 16 → Int) :
    finSum 16 f =
      (finSum 4 (fun j => f ⟨j.val, by omega⟩) +
       finSum 4 (fun j => f ⟨4 + j.val, by omega⟩)) +
      (finSum 4 (fun j => f ⟨8 + j.val, by omega⟩) +
       finSum 4 (fun j => f ⟨12 + j.val, by omega⟩)) := by
  have h16 := finSum_split_add 8 8 (fun k => f k)
  have h0 := finSum_split_add 4 4 (fun k : Fin 8 => f ⟨k.val, by omega⟩)
  have h1 := finSum_split_add 4 4 (fun k : Fin 8 => f ⟨8 + k.val, by omega⟩)
  have h12 : (fun i : Fin 4 => f ⟨8 + (4 + i.val), by omega⟩) =
      (fun j : Fin 4 => f ⟨12 + j.val, by omega⟩) := by
    funext i; exact congrArg f (Fin.ext (by dsimp only []; omega))
  change finSum (8 + 8) f = _ at h16
  rw [h16, h0, h1, h12]

theorem dot16_eq_sum_octs (f : Fin 16 → Int) :
    finSum 16 f =
      finSum 8 (fun j => f ⟨j.val, by omega⟩) +
      finSum 8 (fun j => f ⟨8 + j.val, by omega⟩) :=
  finSum_split_add 8 8 f

/-- **Primary Theorem 3 (`rdna4_wave32_vdot_permlanex16_eq_wmma_col0_exact`):**
    Complete formalization of RDNA 4 Wave32 `[16 x 64]` `V_DOT + permlanex16 == 16x16 WMMA`
    column `0` equivalence across `Int` (`sudot4`/`sudot8`), modulo-`2^32` `BitVec 32`, and
    pairwise `FP32` `fdot2`:
    1. **Exact Wave32 Coordinate Bijection & `permlanex16` Hardware Semantics:**
       `lane = half * 16 + row` (`half in {0, 1}`, `row in {0..15}`), and
       `__builtin_amdgcn_permlanex16(..., 0x76543210, 0xFEDCBA98)` swaps `half 0 <-> half 1`
       preserving `row` across all `32` lanes,
    2. **Exact `Int` Equivalence (`sudot4` & `sudot8` across all `4` `(aSigned, bSigned)` modes):**
       `V_DOT(half=0) + permlanex16(V_DOT(half=1)) = wmma16x16Int W X row 0` (`X` has
       column `0` = `x` and columns `1..15 == 0`, so `wmma16x16Int W X row c = 0` for `c != 0`),
    3. **Exact Modulo-`2^32` `BitVec 32` Equivalence & Zero `i32` Overflow:**
       Unconditional equality in `BitVec 32` (`vdot4K16MergedBv32` & `vdot8K16MergedBv32`
       equal `bv32OfSigned (wmma16x16Int W X row 0)`), and exact `toInt` equivalence with
       `0` wraparound for all valid `8`-bit / `4`-bit lanes,
    4. **Pairwise `FP32` `fdot2` Equivalence:**
       For any `fdot2Step` and non-contracted `addOp`, `vdotFdot2Merged` equals
       `wmmaCol0MatchingPairwise` identically (`0` discrepancy across half-wave exchange),
       and agrees with `wmma16x16Int` over exact integers. -/
theorem rdna4_wave32_vdot_permlanex16_eq_wmma_col0_exact :
    -- (1) Wave32 lane bijection & `0x76543210`/`0xFEDCBA98` cross-half exchange
    ((∀ lane : Fin 32, wave32Lane (wave32Half lane) (wave32Row lane) = lane) ∧
     (∀ (half : Fin 2) (row : Fin 16),
        wave32Half (wave32Lane half row) = half ∧ wave32Row (wave32Lane half row) = row) ∧
     (∀ {α : Type} (v : Fin 32 → α) (row : Fin 16),
        permlanex16Mask 0x76543210#32 0xFEDCBA98#32 v (wave32Lane 0 row) = v (wave32Lane 1 row) ∧
        permlanex16Mask 0x76543210#32 0xFEDCBA98#32 v (wave32Lane 1 row) = v (wave32Lane 0 row))) ∧
    -- (2) `Int` & `BitVec 32` exact equivalence for `sudot4` (`8`-bit) across all 4 sign combinations
    (∀ (aSigned bSigned : Bool) (W X : Fin 16 → Fin 16 → Int),
      (∀ r k, if aSigned then -128 ≤ W r k ∧ W r k ≤ 127 else 0 ≤ W r k ∧ W r k ≤ 255) →
      (∀ k, if bSigned then -128 ≤ X k 0 ∧ X k 0 ≤ 127 else 0 ≤ X k 0 ∧ X k 0 ≤ 255) →
      (∀ k c, c ≠ 0 → X k c = 0) →
      ∀ row : Fin 16,
        vdot4K16MergedInt aSigned bSigned W (fun k => X k 0) (wave32Lane 0 row) = wmma16x16Int W X row 0 ∧
        vdot4K16MergedBv32 aSigned bSigned W (fun k => X k 0) (wave32Lane 0 row) =
          bv32OfSigned (wmma16x16Int W X row 0) ∧
        (vdot4K16MergedBv32 aSigned bSigned W (fun k => X k 0) (wave32Lane 0 row)).toInt =
          wmma16x16Int W X row 0 ∧
        (∀ c : Fin 16, c ≠ 0 → wmma16x16Int W X row c = 0)) ∧
    -- (3) `Int` & `BitVec 32` exact equivalence for `sudot8` (`4`-bit) across all 4 sign combinations
    (∀ (aSigned bSigned : Bool) (W X : Fin 16 → Fin 16 → Int),
      (∀ r k, if aSigned then -8 ≤ W r k ∧ W r k ≤ 7 else 0 ≤ W r k ∧ W r k ≤ 15) →
      (∀ k, if bSigned then -8 ≤ X k 0 ∧ X k 0 ≤ 7 else 0 ≤ X k 0 ∧ X k 0 ≤ 15) →
      (∀ k c, c ≠ 0 → X k c = 0) →
      ∀ row : Fin 16,
        vdot8K16MergedInt aSigned bSigned W (fun k => X k 0) (wave32Lane 0 row) = wmma16x16Int W X row 0 ∧
        vdot8K16MergedBv32 aSigned bSigned W (fun k => X k 0) (wave32Lane 0 row) =
          bv32OfSigned (wmma16x16Int W X row 0) ∧
        (vdot8K16MergedBv32 aSigned bSigned W (fun k => X k 0) (wave32Lane 0 row)).toInt =
          wmma16x16Int W X row 0) ∧
    -- (4) Pairwise `FP32` `fdot2` + `permlanex16` == `WMMA` column `0` for matching pairwise order
    ((∀ {α : Type} (fdot2Step : α → (α × α) → (α × α) → α) (addOp : α → α → α) (zero : α)
        (W X : Fin 16 → Fin 16 → α) (row : Fin 16),
        vdotFdot2Merged fdot2Step addOp zero W (fun k => X k 0) (wave32Lane 0 row) =
          wmmaCol0MatchingPairwise fdot2Step addOp zero W X row) ∧
     (∀ (W X : Fin 16 → Fin 16 → Int) (row : Fin 16),
        vdotFdot2Merged (fun acc a b => acc + (a.1 * b.1 + a.2 * b.2)) (· + ·) 0
          W (fun k => X k 0) (wave32Lane 0 row) = wmma16x16Int W X row 0)) := by
  have hPerm : ∀ {α : Type} (v : Fin 32 → α) (row : Fin 16),
      permlanex16Mask 0x76543210#32 0xFEDCBA98#32 v (wave32Lane 0 row) = v (wave32Lane 1 row) ∧
      permlanex16Mask 0x76543210#32 0xFEDCBA98#32 v (wave32Lane 1 row) = v (wave32Lane 0 row) := by
    intro α v row
    constructor <;>
    · rw [permlanex16_0x76543210_0xFEDCBA98_exact]
      apply congrArg v
      apply Fin.ext
      dsimp only [wave32Lane, wave32Half, wave32Row]
      omega
  refine ⟨⟨fun lane => by apply Fin.ext; simp [wave32Lane, wave32Half, wave32Row]; omega,
           fun half row => ⟨wave32Half_wave32Lane half row, wave32Row_wave32Lane half row⟩,
           hPerm⟩, ?_, ?_, ?_⟩
  · intro aSigned bSigned W X hW hX hXRest row
    have hHalfVal : ∀ (h : Fin 2),
        vdot4HalfLaneInt aSigned bSigned W (fun k => X k 0) (wave32Lane h row) =
          finSum 4 (fun j => W row ⟨8 * h.val + j.val, by omega⟩ * X ⟨8 * h.val + j.val, by omega⟩ 0) +
          finSum 4 (fun j => W row ⟨8 * h.val + 4 + j.val, by omega⟩ * X ⟨8 * h.val + 4 + j.val, by omega⟩ 0) := by
      intro h
      unfold vdot4HalfLaneInt
      rw [wave32Half_wave32Lane h row, wave32Row_wave32Lane h row]
      unfold vdot4HalfRowInt sudot4Int
      dsimp only []
      have hW0 := unpackByteSigned_pack4 aSigned
        (W row ⟨8 * h.val + 0, by omega⟩) (W row ⟨8 * h.val + 1, by omega⟩)
        (W row ⟨8 * h.val + 2, by omega⟩) (W row ⟨8 * h.val + 3, by omega⟩)
        (hW row _) (hW row _) (hW row _) (hW row _)
      have hW1 := unpackByteSigned_pack4 aSigned
        (W row ⟨8 * h.val + 4, by omega⟩) (W row ⟨8 * h.val + 5, by omega⟩)
        (W row ⟨8 * h.val + 6, by omega⟩) (W row ⟨8 * h.val + 7, by omega⟩)
        (hW row _) (hW row _) (hW row _) (hW row _)
      have hX0 := unpackByteSigned_pack4 bSigned
        (X ⟨8 * h.val + 0, by omega⟩ 0) (X ⟨8 * h.val + 1, by omega⟩ 0)
        (X ⟨8 * h.val + 2, by omega⟩ 0) (X ⟨8 * h.val + 3, by omega⟩ 0)
        (hX _) (hX _) (hX _) (hX _)
      have hX1 := unpackByteSigned_pack4 bSigned
        (X ⟨8 * h.val + 4, by omega⟩ 0) (X ⟨8 * h.val + 5, by omega⟩ 0)
        (X ⟨8 * h.val + 6, by omega⟩ 0) (X ⟨8 * h.val + 7, by omega⟩ 0)
        (hX _) (hX _) (hX _) (hX _)
      dsimp only [] at hW0 hW1 hX0 hX1
      simp only [finSum]
      have hw0_0 : unpackByteSigned aSigned (pack4BytesToU32 _ _ _ _) ⟨0, by decide⟩ = W row ⟨8 * h.val + 0, by omega⟩ := hW0.1
      have hw0_1 : unpackByteSigned aSigned (pack4BytesToU32 _ _ _ _) ⟨1, by decide⟩ = W row ⟨8 * h.val + 1, by omega⟩ := hW0.2.1
      have hw0_2 : unpackByteSigned aSigned (pack4BytesToU32 _ _ _ _) ⟨2, by decide⟩ = W row ⟨8 * h.val + 2, by omega⟩ := hW0.2.2.1
      have hw0_3 : unpackByteSigned aSigned (pack4BytesToU32 _ _ _ _) ⟨3, by decide⟩ = W row ⟨8 * h.val + 3, by omega⟩ := hW0.2.2.2
      have hw1_0 : unpackByteSigned aSigned (pack4BytesToU32 _ _ _ _) ⟨0, by decide⟩ = W row ⟨8 * h.val + 4, by omega⟩ := hW1.1
      have hw1_1 : unpackByteSigned aSigned (pack4BytesToU32 _ _ _ _) ⟨1, by decide⟩ = W row ⟨8 * h.val + 5, by omega⟩ := hW1.2.1
      have hw1_2 : unpackByteSigned aSigned (pack4BytesToU32 _ _ _ _) ⟨2, by decide⟩ = W row ⟨8 * h.val + 6, by omega⟩ := hW1.2.2.1
      have hw1_3 : unpackByteSigned aSigned (pack4BytesToU32 _ _ _ _) ⟨3, by decide⟩ = W row ⟨8 * h.val + 7, by omega⟩ := hW1.2.2.2
      have hx0_0 : unpackByteSigned bSigned (pack4BytesToU32 _ _ _ _) ⟨0, by decide⟩ = X ⟨8 * h.val + 0, by omega⟩ 0 := hX0.1
      have hx0_1 : unpackByteSigned bSigned (pack4BytesToU32 _ _ _ _) ⟨1, by decide⟩ = X ⟨8 * h.val + 1, by omega⟩ 0 := hX0.2.1
      have hx0_2 : unpackByteSigned bSigned (pack4BytesToU32 _ _ _ _) ⟨2, by decide⟩ = X ⟨8 * h.val + 2, by omega⟩ 0 := hX0.2.2.1
      have hx0_3 : unpackByteSigned bSigned (pack4BytesToU32 _ _ _ _) ⟨3, by decide⟩ = X ⟨8 * h.val + 3, by omega⟩ 0 := hX0.2.2.2
      have hx1_0 : unpackByteSigned bSigned (pack4BytesToU32 _ _ _ _) ⟨0, by decide⟩ = X ⟨8 * h.val + 4, by omega⟩ 0 := hX1.1
      have hx1_1 : unpackByteSigned bSigned (pack4BytesToU32 _ _ _ _) ⟨1, by decide⟩ = X ⟨8 * h.val + 5, by omega⟩ 0 := hX1.2.1
      have hx1_2 : unpackByteSigned bSigned (pack4BytesToU32 _ _ _ _) ⟨2, by decide⟩ = X ⟨8 * h.val + 6, by omega⟩ 0 := hX1.2.2.1
      have hx1_3 : unpackByteSigned bSigned (pack4BytesToU32 _ _ _ _) ⟨3, by decide⟩ = X ⟨8 * h.val + 7, by omega⟩ 0 := hX1.2.2.2
      have hc0 : (⟨8 * h.val + 4 + 0, by omega⟩ : Fin 16) = ⟨8 * h.val + 4, by omega⟩ := rfl
      have hc1 : (⟨8 * h.val + 4 + 1, by omega⟩ : Fin 16) = ⟨8 * h.val + 5, by omega⟩ := rfl
      have hc2 : (⟨8 * h.val + 4 + 2, by omega⟩ : Fin 16) = ⟨8 * h.val + 6, by omega⟩ := rfl
      have hc3 : (⟨8 * h.val + 4 + 3, by omega⟩ : Fin 16) = ⟨8 * h.val + 7, by omega⟩ := rfl
      rw [hw0_0, hw0_1, hw0_2, hw0_3, hw1_0, hw1_1, hw1_2, hw1_3,
          hx0_0, hx0_1, hx0_2, hx0_3, hx1_0, hx1_1, hx1_2, hx1_3,
          hc0, hc1, hc2, hc3]
      omega
    have hIntEq : vdot4K16MergedInt aSigned bSigned W (fun k => X k 0) (wave32Lane 0 row) =
        wmma16x16Int W X row 0 := by
      unfold vdot4K16MergedInt wmma16x16Int dotN
      dsimp only []
      rw [(hPerm _ row).1, hHalfVal 0, hHalfVal 1, dot16_eq_sum_halves]
      simp
    have hBvHalf : ∀ (h : Fin 2),
        vdot4HalfLaneBv32 aSigned bSigned W (fun k => X k 0) (wave32Lane h row) =
          bv32OfSigned (vdot4HalfLaneInt aSigned bSigned W (fun k => X k 0) (wave32Lane h row)) := by
      intro h
      unfold vdot4HalfLaneBv32 vdot4HalfLaneInt
      rw [wave32Half_wave32Lane h row, wave32Row_wave32Lane h row]
      unfold vdot4HalfRowBv32 vdot4HalfRowInt sudot4Bv32 sudot4Int
      dsimp only []
      have hZero : (0#32 : BitVec 32) = bv32OfSigned 0 := rfl
      rw [hZero, ← bv32OfSigned_add, ← bv32OfSigned_add, Int.zero_add]
    have hBvEq : vdot4K16MergedBv32 aSigned bSigned W (fun k => X k 0) (wave32Lane 0 row) =
        bv32OfSigned (wmma16x16Int W X row 0) := by
      unfold vdot4K16MergedBv32
      dsimp only []
      rw [(hPerm _ row).1, hBvHalf 0, hBvHalf 1, ← bv32OfSigned_add]
      have hAdd : vdot4HalfLaneInt aSigned bSigned W (fun k => X k 0) (wave32Lane 0 row) +
          vdot4HalfLaneInt aSigned bSigned W (fun k => X k 0) (wave32Lane 1 row) =
          wmma16x16Int W X row 0 := by
        rw [← hIntEq]
        unfold vdot4K16MergedInt
        dsimp only []
        rw [(hPerm _ row).1]
      rw [hAdd]
    have hDotBound : (wmma16x16Int W X row 0).natAbs ≤ 1040400 := by
      apply dotN_natAbs_bound 16 (W row) (fun k => X k 0) 255 255
      · intro k; have := hW row k; cases aSigned <;> simp at this <;> omega
      · intro k; have := hX k; cases bSigned <;> simp at this <;> omega
    have hNoOvf : (vdot4K16MergedBv32 aSigned bSigned W (fun k => X k 0) (wave32Lane 0 row)).toInt =
        wmma16x16Int W X row 0 := by
      rw [hBvEq]
      exact bv32OfSigned_toInt_exact _ (by omega) (by omega)
    refine ⟨hIntEq, hBvEq, hNoOvf, ?_⟩
    intro c hcNe
    unfold wmma16x16Int dotN
    have hZ : (fun k : Fin 16 => W row k * X k c) = (fun _ => 0) := by
      funext k; rw [hXRest k c hcNe, Int.mul_zero]
    rw [hZ, finSum_zero]
  · intro aSigned bSigned W X hW hX hXRest row
    have hHalfVal : ∀ (h : Fin 2),
        vdot8HalfLaneInt aSigned bSigned W (fun k => X k 0) (wave32Lane h row) =
          finSum 8 (fun j => W row ⟨8 * h.val + j.val, by omega⟩ * X ⟨8 * h.val + j.val, by omega⟩ 0) := by
      intro h
      unfold vdot8HalfLaneInt
      rw [wave32Half_wave32Lane h row, wave32Row_wave32Lane h row]
      unfold vdot8HalfRowInt sudot8Int
      dsimp only []
      rw [Int.zero_add]
      have hWu := unpackNibbleSigned_pack8 aSigned (fun j => W row ⟨8 * h.val + j.val, by omega⟩)
        (fun j => hW row _)
      have hXu := unpackNibbleSigned_pack8 bSigned (fun j => X ⟨8 * h.val + j.val, by omega⟩ 0)
        (fun j => hX _)
      apply finSum_congr
      intro j
      dsimp only [] at hWu hXu ⊢
      rw [hWu j, hXu j]
    have hIntEq : vdot8K16MergedInt aSigned bSigned W (fun k => X k 0) (wave32Lane 0 row) =
        wmma16x16Int W X row 0 := by
      unfold vdot8K16MergedInt wmma16x16Int dotN
      dsimp only []
      rw [(hPerm _ row).1, hHalfVal 0, hHalfVal 1, dot16_eq_sum_octs]
      simp
    have hBvHalf : ∀ (h : Fin 2),
        vdot8HalfLaneBv32 aSigned bSigned W (fun k => X k 0) (wave32Lane h row) =
          bv32OfSigned (vdot8HalfLaneInt aSigned bSigned W (fun k => X k 0) (wave32Lane h row)) := by
      intro h
      unfold vdot8HalfLaneBv32 vdot8HalfLaneInt
      rw [wave32Half_wave32Lane h row, wave32Row_wave32Lane h row]
      unfold vdot8HalfRowBv32 vdot8HalfRowInt sudot8Bv32 sudot8Int
      have hZero : (0#32 : BitVec 32) = bv32OfSigned 0 := rfl
      rw [hZero, ← bv32OfSigned_add, Int.zero_add]
    have hBvEq : vdot8K16MergedBv32 aSigned bSigned W (fun k => X k 0) (wave32Lane 0 row) =
        bv32OfSigned (wmma16x16Int W X row 0) := by
      unfold vdot8K16MergedBv32
      dsimp only []
      rw [(hPerm _ row).1, hBvHalf 0, hBvHalf 1, ← bv32OfSigned_add]
      have hAdd : vdot8HalfLaneInt aSigned bSigned W (fun k => X k 0) (wave32Lane 0 row) +
          vdot8HalfLaneInt aSigned bSigned W (fun k => X k 0) (wave32Lane 1 row) =
          wmma16x16Int W X row 0 := by
        rw [← hIntEq]
        unfold vdot8K16MergedInt
        dsimp only []
        rw [(hPerm _ row).1]
      rw [hAdd]
    have hDotBound : (wmma16x16Int W X row 0).natAbs ≤ 3600 := by
      apply dotN_natAbs_bound 16 (W row) (fun k => X k 0) 15 15
      · intro k; have := hW row k; cases aSigned <;> simp at this <;> omega
      · intro k; have := hX k; cases bSigned <;> simp at this <;> omega
    have hNoOvf : (vdot8K16MergedBv32 aSigned bSigned W (fun k => X k 0) (wave32Lane 0 row)).toInt =
        wmma16x16Int W X row 0 := by
      rw [hBvEq]
      exact bv32OfSigned_toInt_exact _ (by omega) (by omega)
    exact ⟨hIntEq, hBvEq, hNoOvf⟩
  · refine ⟨?_, ?_⟩
    · intro α fdot2Step addOp zero W X row
      unfold vdotFdot2Merged wmmaCol0MatchingPairwise
      dsimp only []
      rw [(hPerm _ row).1]
    · intro W X row
      unfold vdotFdot2Merged
      dsimp only []
      rw [(hPerm _ row).1]
      have hHalf : ∀ h : Fin 2,
          fdot2HalfAcc (fun acc a b => acc + (a.1 * b.1 + a.2 * b.2)) 0 W (fun k => X k 0) (wave32Lane h row) =
            finSum 8 (fun j => W row ⟨8 * h.val + j.val, by omega⟩ * X ⟨8 * h.val + j.val, by omega⟩ 0) := by
        intro h
        unfold fdot2HalfAcc
        rw [wave32Half_wave32Lane h row, wave32Row_wave32Lane h row]
        unfold fdot2HalfRowAcc
        dsimp only []
        simp only [finSum]
        omega
      unfold wmma16x16Int dotN
      rw [hHalf 0, hHalf 1, dot16_eq_sum_octs]
      simp

/-! ## 4. `OlmoeExperts` Per-Stage `BF16` RNE & Multi-WG Self-Resetting Atomic Counters -/

/-- Exact RDNA 4 / `integer_float_bijections.hpp:572` & `vop3p_float_unpack.hpp:38`
    `f32_bits_to_bf16_rne_int` / `f32_bits_to_bf16_u16_rdna4` converter. -/
def roundF32BitsToBf16U16 (u : Nat) : Nat :=
  let mag := u &&& 0x7FFFFFFF
  let nan16 := ((u >>> 16) ||| 0x0040) &&& 0xFFFF
  let rne16 := ((u + 0x7FFF + ((u >>> 16) &&& 1)) >>> 16) &&& 0xFFFF
  if mag > 0x7F800000 then nan16 else rne16

/-- Canonical `32`-bit `FP32` bit pattern representing a stage-rounded `BF16` value
    (`bf16_to_f32_bits_int(f32_bits_to_bf16_rne_int(u))`). -/
def roundF32BitsToBf16F32Bits (u : Nat) : Nat :=
  (roundF32BitsToBf16U16 u &&& 0xFFFF) <<< 16

theorem roundF32BitsToBf16U16_finite_eq_fp32ToBf16RneBits (u : Nat)
    (huLt : u < 2 ^ 32) (hFin : (u &&& 0x7FFFFFFF) ≤ 0x7F800000) :
    let sign := u >>> 31
    let mag := u &&& 0x7FFFFFFF
    roundF32BitsToBf16U16 u = (sign <<< 15) ||| fp32ToBf16RneBits mag ∧
    (fp32ToBf16RneBits mag : Int) = rneGridIndex 32768 (mag : Int) := by
  have hNotNan : ¬ ((u &&& 0x7FFFFFFF) > 0x7F800000) := by omega
  have hMask31 : (0x7FFFFFFF : Nat) = 2 ^ 31 - 1 := rfl
  have hMod31 : u &&& 0x7FFFFFFF = u % 2 ^ 31 := by
    rw [hMask31]; exact Nat.and_two_pow_sub_one_eq_mod u 31
  let sign := u >>> 31
  let mag := u &&& 0x7FFFFFFF
  have hSignEq : sign = u / 2 ^ 31 := Nat.shiftRight_eq_div_pow u 31
  have hSignLt2 : sign < 2 := by
    rw [hSignEq]
    have h2 : 2 ^ 32 = 2 * 2 ^ 31 := by decide
    rw [h2] at huLt
    omega
  have huDecomp : u = sign * 2 ^ 31 + mag := by
    dsimp only [mag]
    rw [hSignEq, hMod31]
    have h := Nat.div_add_mod u (2 ^ 31)
    rw [Nat.mul_comm (2 ^ 31)] at h
    exact h.symm
  have hShift16 : u >>> 16 = sign * 2 ^ 15 + mag / 2 ^ 16 := by
    rw [Nat.shiftRight_eq_div_pow, huDecomp]
    have h2 : 2 ^ 31 = 2 ^ 15 * 2 ^ 16 := by decide
    rw [h2, ← Nat.mul_assoc, Nat.mul_comm (sign * 2 ^ 15), Nat.mul_add_div (by decide)]
  have hOddBit : (u >>> 16) &&& 1 = (mag >>> 16) &&& 1 := by
    have h1 : (1 : Nat) = 2 ^ 1 - 1 := rfl
    rw [h1, Nat.and_two_pow_sub_one_eq_mod, Nat.and_two_pow_sub_one_eq_mod,
        hShift16, Nat.shiftRight_eq_div_pow]
    have hEvenSign : sign * 2 ^ 15 = (sign * 2 ^ 14) * 2 := by
      have : 2 ^ 15 = 2 ^ 14 * 2 := by decide
      rw [this, Nat.mul_assoc]
    rw [hEvenSign, Nat.add_comm, Nat.add_mul_mod_self_right]
  have hCarry : mag + 0x7FFF + ((mag >>> 16) &&& 1) < 2 ^ 31 := by
    by_cases hInf : mag = 0x7F800000
    · rw [hInf]; decide
    · have hBitLe : (mag >>> 16) &&& 1 ≤ 1 := by
        have h1 : (1 : Nat) = 2 ^ 1 - 1 := rfl
        rw [h1, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.le_of_lt_succ (Nat.mod_lt _ (by decide))
      have hMagLt : mag < 0x7F800000 := by omega
      have hLim : (0x7F800000 : Nat) + 0x7FFF + 1 < 2 ^ 31 := by decide
      omega
  have hRneSum : u + 0x7FFF + ((u >>> 16) &&& 1) =
      sign * 2 ^ 31 + (mag + 0x7FFF + ((mag >>> 16) &&& 1)) := by
    rw [hOddBit, huDecomp]; omega
  have hDiv16 : (u + 0x7FFF + ((u >>> 16) &&& 1)) >>> 16 =
      sign * 2 ^ 15 + fp32ToBf16RneBits mag := by
    unfold fp32ToBf16RneBits
    rw [Nat.shiftRight_eq_div_pow (u + 0x7FFF + ((u >>> 16) &&& 1)) 16, hRneSum]
    have h2 : 2 ^ 31 = 2 ^ 15 * 2 ^ 16 := by decide
    rw [h2, ← Nat.mul_assoc, Nat.mul_comm (sign * 2 ^ 15), Nat.mul_add_div (by decide)]
    rw [Nat.shiftRight_eq_div_pow (mag + 0x7FFF + ((mag >>> 16) &&& 1)) 16]
  have hRneMagLt : fp32ToBf16RneBits mag < 2 ^ 15 := by
    unfold fp32ToBf16RneBits
    rw [Nat.shiftRight_eq_div_pow]
    have h2 : 2 ^ 31 = 2 ^ 15 * 2 ^ 16 := by decide
    rw [h2] at hCarry
    omega
  have hMask16 : (0xFFFF : Nat) = 2 ^ 16 - 1 := rfl
  have hFullLt : sign * 2 ^ 15 + fp32ToBf16RneBits mag < 2 ^ 16 := by
    have h16 : (2 ^ 16 : Nat) = 2 * 2 ^ 15 := by decide
    omega
  unfold roundF32BitsToBf16U16
  dsimp only []
  simp only [hNotNan, ↓reduceIte]
  rw [hDiv16, hMask16, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hFullLt,
      shiftLeft_or_eq_mul_add sign (fp32ToBf16RneBits mag) 15 hRneMagLt]
  exact ⟨rfl, fp32ToBf16RneBits_eq_rneGridIndex mag⟩

theorem shiftRight_or_eq (x y n : Nat) : (x ||| y) >>> n = (x >>> n) ||| (y >>> n) := by
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [Nat.testBit_shiftRight, Nat.testBit_or]

theorem and_or_distrib_right (x y z : Nat) : (x ||| y) &&& z = (x &&& z) ||| (y &&& z) := by
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [Nat.testBit_and, Nat.testBit_or, Bool.and_or_distrib_right]

theorem and_assoc_eq (x y z : Nat) : (x &&& y) &&& z = x &&& (y &&& z) := by
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [Nat.testBit_and, Bool.and_assoc]

theorem or_and_self_right (x m : Nat) : (x ||| m) &&& m = m := by
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [Nat.testBit_and, Nat.testBit_or]
  cases x.testBit i <;> cases m.testBit i <;> rfl

theorem or_eq_left_of_and_eq_right (h m : Nat) (hAnd : (h &&& m) = m) :
    (h ||| m) = h := by
  apply Nat.eq_of_testBit_eq
  intro i
  have hi : (h &&& m).testBit i = m.testBit i := congrArg (fun x => x.testBit i) hAnd
  rw [Nat.testBit_and] at hi
  rw [Nat.testBit_or]
  cases hb : h.testBit i <;> cases mb : m.testBit i
  · rfl
  · rw [hb, mb] at hi; cases hi
  · rfl
  · rfl

theorem roundF32BitsToBf16U16_lt_65536 (u : Nat) :
    roundF32BitsToBf16U16 u < 65536 := by
  have hMask : (0xFFFF : Nat) = 2 ^ 16 - 1 := rfl
  unfold roundF32BitsToBf16U16
  dsimp only []
  split <;> (rw [hMask, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_lt _ (by decide))

theorem roundF32BitsToBf16F32Bits_eq_shiftLeft (u : Nat) :
    roundF32BitsToBf16F32Bits u = roundF32BitsToBf16U16 u <<< 16 := by
  have hMask : (0xFFFF : Nat) = 2 ^ 16 - 1 := rfl
  unfold roundF32BitsToBf16F32Bits
  rw [hMask, Nat.and_two_pow_sub_one_eq_mod,
      Nat.mod_eq_of_lt (roundF32BitsToBf16U16_lt_65536 u)]

theorem roundF32BitsToBf16F32Bits_shiftRight16 (u : Nat) :
    (roundF32BitsToBf16F32Bits u >>> 16) &&& 0xFFFF = roundF32BitsToBf16U16 u := by
  have hMask : (0xFFFF : Nat) = 2 ^ 16 - 1 := rfl
  rw [roundF32BitsToBf16F32Bits_eq_shiftLeft, Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow,
      Nat.mul_div_cancel _ (by decide : 0 < 2 ^ 16), hMask, Nat.and_two_pow_sub_one_eq_mod,
      Nat.mod_eq_of_lt (roundF32BitsToBf16U16_lt_65536 u)]

theorem shiftLeft16_and_7fffffff (h : Nat) :
    ((h <<< 16) &&& 0x7FFFFFFF) = (h &&& 0x7FFF) <<< 16 := by
  have h31 : (0x7FFFFFFF : Nat) = 2 ^ 31 - 1 := rfl
  have h15 : (0x7FFF : Nat) = 2 ^ 15 - 1 := rfl
  have h2 : 2 ^ 31 = 2 ^ 15 * 2 ^ 16 := by decide
  rw [h31, h15, Nat.and_two_pow_sub_one_eq_mod, Nat.and_two_pow_sub_one_eq_mod,
      Nat.shiftLeft_eq, Nat.shiftLeft_eq, h2]
  exact Nat.mul_mod_mul_right (2 ^ 16) h (2 ^ 15)

theorem roundF32BitsToBf16U16_idempotent_bf16 (h : Nat) (hhLt : h < 65536)
    (hFin : (h &&& 0x7FFF) ≤ 0x7F80) :
    roundF32BitsToBf16U16 (h <<< 16) = h ∧
    roundF32BitsToBf16F32Bits (h <<< 16) = h <<< 16 := by
  have hUAnd : ((h <<< 16) &&& 0x7FFFFFFF) ≤ 0x7F800000 := by
    rw [shiftLeft16_and_7fffffff, Nat.shiftLeft_eq]
    have h7F80 : (0x7F800000 : Nat) = 0x7F80 * 2 ^ 16 := by decide
    rw [h7F80]
    exact Nat.mul_le_mul_right (2 ^ 16) hFin
  have hNotNan : ¬ (((h <<< 16) &&& 0x7FFFFFFF) > 0x7F800000) := Nat.not_lt.mpr hUAnd
  have hSh16 : (h <<< 16) >>> 16 = h := by
    rw [Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow, Nat.mul_div_cancel _ (by decide : 0 < 2 ^ 16)]
  have hOddLe : (h &&& 1) ≤ 1 := by
    have h1 : (1 : Nat) = 2 ^ 1 - 1 := rfl
    rw [h1, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.le_of_lt_succ (Nat.mod_lt _ (by decide))
  have hSumDiv : ((h <<< 16) + 0x7FFF + (h &&& 1)) >>> 16 = h := by
    rw [Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow]
    have hLt16 : 0x7FFF + (h &&& 1) < 2 ^ 16 := by omega
    rw [Nat.mul_comm h (2 ^ 16), Nat.add_assoc,
        Nat.mul_add_div (by decide : 0 < 2 ^ 16), Nat.div_eq_of_lt hLt16, Nat.add_zero]
  have hMask16 : (0xFFFF : Nat) = 2 ^ 16 - 1 := rfl
  have hU16 : roundF32BitsToBf16U16 (h <<< 16) = h := by
    unfold roundF32BitsToBf16U16
    dsimp only []
    simp only [hNotNan, ↓reduceIte, hSh16]
    rw [hSumDiv, hMask16, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hhLt]
  refine ⟨hU16, ?_⟩
  unfold roundF32BitsToBf16F32Bits
  rw [hU16, hMask16, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hhLt]

/-- Idempotence of `BF16 -> FP32 -> BF16` across all finite, `±Inf`, and quiet-`NaN`
    `16`-bit `BF16` words (`(h &&& 0x7FFF) <= 0x7F80` or quiet bit `(h &&& 0x0040) = 0x0040`). -/
theorem roundF32BitsToBf16U16_idempotent_all_bf16 (h : Nat) (hhLt : h < 65536)
    (hValid : (h &&& 0x7FFF) ≤ 0x7F80 ∨ (h &&& 0x0040) = 0x0040) :
    roundF32BitsToBf16U16 (h <<< 16) = h ∧
    roundF32BitsToBf16F32Bits (h <<< 16) = h <<< 16 := by
  by_cases hFin : (h &&& 0x7FFF) ≤ 0x7F80
  · exact roundF32BitsToBf16U16_idempotent_bf16 h hhLt hFin
  · have hGt : (h &&& 0x7FFF) > 0x7F80 := by omega
    have hQuiet : (h &&& 0x0040) = 0x0040 := by
      rcases hValid with hF | hQ
      · exact False.elim (hFin hF)
      · exact hQ
    have hNan32 : ((h <<< 16) &&& 0x7FFFFFFF) > 0x7F800000 := by
      rw [shiftLeft16_and_7fffffff, Nat.shiftLeft_eq]
      omega
    have hSh16 : (h <<< 16) >>> 16 = h := by
      rw [Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow, Nat.mul_div_cancel _ (by decide : 0 < 2 ^ 16)]
    have hMask16 : (0xFFFF : Nat) = 2 ^ 16 - 1 := rfl
    have hU16 : roundF32BitsToBf16U16 (h <<< 16) = h := by
      unfold roundF32BitsToBf16U16
      dsimp only []
      simp only [hNan32, ↓reduceIte, hSh16]
      rw [or_eq_left_of_and_eq_right h 0x0040 hQuiet, hMask16,
          Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hhLt]
    refine ⟨hU16, ?_⟩
    unfold roundF32BitsToBf16F32Bits
    rw [hU16, hMask16, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hhLt]

theorem roundF32BitsToBf16_nonNan_of_nonNan (u : Nat)
    (hFin : (u &&& 0x7FFFFFFF) ≤ 0x7F800000) :
    roundF32BitsToBf16U16 u &&& 0x7FFF = fp32ToBf16RneBits (u &&& 0x7FFFFFFF) ∧
    (roundF32BitsToBf16U16 u &&& 0x7FFF) ≤ 0x7F80 ∧
    (roundF32BitsToBf16F32Bits u &&& 0x7FFFFFFF) ≤ 0x7F800000 := by
  have hNotNan : ¬ ((u &&& 0x7FFFFFFF) > 0x7F800000) := Nat.not_lt.mpr hFin
  have hMask31 : (0x7FFFFFFF : Nat) = 2 ^ 31 - 1 := rfl
  have hMod31 : u &&& 0x7FFFFFFF = u % 2 ^ 31 := by
    rw [hMask31]; exact Nat.and_two_pow_sub_one_eq_mod u 31
  let q := u / 2 ^ 31
  let mag := u &&& 0x7FFFFFFF
  have huDecomp : u = q * 2 ^ 31 + mag := by
    dsimp only [q, mag]
    rw [hMod31]
    have h := Nat.div_add_mod u (2 ^ 31)
    rw [Nat.mul_comm (2 ^ 31)] at h
    exact h.symm
  have hShift16 : u >>> 16 = q * 2 ^ 15 + mag / 2 ^ 16 := by
    rw [Nat.shiftRight_eq_div_pow, huDecomp]
    have h2 : 2 ^ 31 = 2 ^ 15 * 2 ^ 16 := by decide
    rw [h2, ← Nat.mul_assoc, Nat.mul_comm (q * 2 ^ 15), Nat.mul_add_div (by decide)]
  have hOddBit : (u >>> 16) &&& 1 = (mag >>> 16) &&& 1 := by
    have h1 : (1 : Nat) = 2 ^ 1 - 1 := rfl
    rw [h1, Nat.and_two_pow_sub_one_eq_mod, Nat.and_two_pow_sub_one_eq_mod,
        hShift16, Nat.shiftRight_eq_div_pow]
    have hEven : q * 2 ^ 15 = (q * 2 ^ 14) * 2 := by
      have : 2 ^ 15 = 2 ^ 14 * 2 := by decide
      rw [this, Nat.mul_assoc]
    rw [hEven, Nat.add_comm, Nat.add_mul_mod_self_right]
  have hRneSum : u + 0x7FFF + ((u >>> 16) &&& 1) =
      q * 2 ^ 31 + (mag + 0x7FFF + ((mag >>> 16) &&& 1)) := by
    rw [hOddBit, huDecomp]; omega
  have hDiv16 : (u + 0x7FFF + ((u >>> 16) &&& 1)) >>> 16 =
      q * 2 ^ 15 + fp32ToBf16RneBits mag := by
    unfold fp32ToBf16RneBits
    rw [Nat.shiftRight_eq_div_pow (u + 0x7FFF + ((u >>> 16) &&& 1)) 16, hRneSum]
    have h2 : 2 ^ 31 = 2 ^ 15 * 2 ^ 16 := by decide
    rw [h2, ← Nat.mul_assoc, Nat.mul_comm (q * 2 ^ 15), Nat.mul_add_div (by decide)]
    rw [Nat.shiftRight_eq_div_pow (mag + 0x7FFF + ((mag >>> 16) &&& 1)) 16]
  have hRneLe : fp32ToBf16RneBits mag ≤ 0x7F80 := by
    by_cases hInf : mag = 0x7F800000
    · rw [hInf]; decide
    · unfold fp32ToBf16RneBits
      rw [Nat.shiftRight_eq_div_pow]
      have hBitLe : (mag >>> 16) &&& 1 ≤ 1 := by
        have h1 : (1 : Nat) = 2 ^ 1 - 1 := rfl
        rw [h1, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.le_of_lt_succ (Nat.mod_lt _ (by decide))
      have hMagLt : mag < 0x7F800000 := by omega
      omega
  have hRneLt15 : fp32ToBf16RneBits mag < 2 ^ 15 := by omega
  have hAnd15 : roundF32BitsToBf16U16 u &&& 0x7FFF = fp32ToBf16RneBits mag := by
    unfold roundF32BitsToBf16U16
    dsimp only []
    simp only [hNotNan, ↓reduceIte]
    rw [and_assoc_eq]
    have hMasks : (0xFFFF : Nat) &&& 0x7FFF = 2 ^ 15 - 1 := by decide
    rw [hMasks, hDiv16, Nat.and_two_pow_sub_one_eq_mod,
        Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hRneLt15]
  have hU16Le : (roundF32BitsToBf16U16 u &&& 0x7FFF) ≤ 0x7F80 := by
    rw [hAnd15]; exact hRneLe
  refine ⟨hAnd15, hU16Le, ?_⟩
  rw [roundF32BitsToBf16F32Bits_eq_shiftLeft, shiftLeft16_and_7fffffff, Nat.shiftLeft_eq]
  have h7F80 : (0x7F800000 : Nat) = 0x7F80 * 2 ^ 16 := by decide
  rw [h7F80]
  exact Nat.mul_le_mul_right (2 ^ 16) hU16Le

theorem roundF32BitsToBf16_zero_of_zero (u : Nat)
    (hZero : (u &&& 0x7FFFFFFF) = 0) :
    (roundF32BitsToBf16F32Bits u &&& 0x7FFFFFFF) = 0 := by
  have hFin : (u &&& 0x7FFFFFFF) ≤ 0x7F800000 := by omega
  have hAnd15 := (roundF32BitsToBf16_nonNan_of_nonNan u hFin).1
  rw [roundF32BitsToBf16F32Bits_eq_shiftLeft, shiftLeft16_and_7fffffff, hAnd15, hZero]
  decide

theorem roundF32BitsToBf16_nan_of_nan (u : Nat)
    (hNan : (u &&& 0x7FFFFFFF) > 0x7F800000) :
    roundF32BitsToBf16U16 u = ((u >>> 16) ||| 0x0040) &&& 0xFFFF ∧
    (roundF32BitsToBf16U16 u &&& 0x0040) = 0x0040 ∧
    (roundF32BitsToBf16U16 u &&& 0x7FFF) ≥ 0x7FC0 ∧
    (roundF32BitsToBf16F32Bits u &&& 0x7FFFFFFF) > 0x7F800000 := by
  have hEqNan : roundF32BitsToBf16U16 u = ((u >>> 16) ||| 0x0040) &&& 0xFFFF := by
    unfold roundF32BitsToBf16U16
    simp only [hNan, ↓reduceIte]
  have hQuiet : (roundF32BitsToBf16U16 u &&& 0x0040) = 0x0040 := by
    rw [hEqNan, and_assoc_eq]
    have hM : (0xFFFF : Nat) &&& 0x0040 = 0x0040 := by decide
    rw [hM, or_and_self_right]
  have hMask31 : (0x7FFFFFFF : Nat) = 2 ^ 31 - 1 := rfl
  let q := u / 2 ^ 31
  let mag := u &&& 0x7FFFFFFF
  have hMagMod : mag = u % 2 ^ 31 := by
    dsimp only [mag]; rw [hMask31]; exact Nat.and_two_pow_sub_one_eq_mod u 31
  have hMagLt : mag < 2 ^ 31 := by
    rw [hMagMod]; exact Nat.mod_lt u (by decide)
  have huDecomp : u = q * 2 ^ 31 + mag := by
    dsimp only [q]; rw [hMagMod]
    have h := Nat.div_add_mod u (2 ^ 31)
    rw [Nat.mul_comm (2 ^ 31)] at h
    exact h.symm
  have hShift16 : u >>> 16 = q * 2 ^ 15 + mag / 2 ^ 16 := by
    rw [Nat.shiftRight_eq_div_pow, huDecomp]
    have h2 : 2 ^ 31 = 2 ^ 15 * 2 ^ 16 := by decide
    rw [h2, ← Nat.mul_assoc, Nat.mul_comm (q * 2 ^ 15), Nat.mul_add_div (by decide)]
  have hMag16Lt : mag / 2 ^ 16 < 2 ^ 15 := by omega
  have hAnd15Pre : (u >>> 16) &&& 0x7FFF = mag / 2 ^ 16 := by
    have h15 : (0x7FFF : Nat) = 2 ^ 15 - 1 := rfl
    rw [h15, Nat.and_two_pow_sub_one_eq_mod, hShift16,
        Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hMag16Lt]
  have hDiv6 : (mag / 2 ^ 16) >>> 6 = 510 ∨ (mag / 2 ^ 16) >>> 6 = 511 := by
    rw [Nat.shiftRight_eq_div_pow]
    omega
  have hOrDiv6 : (((mag / 2 ^ 16) ||| 0x0040) >>> 6) = 511 := by
    rw [shiftRight_or_eq]
    have h64 : (0x0040 : Nat) >>> 6 = 1 := by decide
    rw [h64]
    rcases hDiv6 with h510 | h511
    · rw [h510]; decide
    · rw [h511]; decide
  have hGe7FC0 : (roundF32BitsToBf16U16 u &&& 0x7FFF) ≥ 0x7FC0 := by
    rw [hEqNan, and_assoc_eq]
    have hM15 : (0xFFFF : Nat) &&& 0x7FFF = 0x7FFF := by decide
    have h0040 : (0x0040 : Nat) &&& 0x7FFF = 0x0040 := by decide
    rw [hM15, and_or_distrib_right, hAnd15Pre, h0040]
    rw [Nat.shiftRight_eq_div_pow] at hOrDiv6
    omega
  refine ⟨hEqNan, hQuiet, hGe7FC0, ?_⟩
  rw [roundF32BitsToBf16F32Bits_eq_shiftLeft, shiftLeft16_and_7fffffff, Nat.shiftLeft_eq]
  omega

/-- Unconditional `FP32 -> BF16 -> BF16` composition across ALL inputs `u : Nat`
    (finite, `±0.0`, `±Inf`, signaling `NaN`, and quiet `NaN`). -/
theorem roundF32BitsToBf16_compose_exact (u : Nat) :
    roundF32BitsToBf16U16 (roundF32BitsToBf16F32Bits u) = roundF32BitsToBf16U16 u ∧
    roundF32BitsToBf16F32Bits (roundF32BitsToBf16F32Bits u) = roundF32BitsToBf16F32Bits u := by
  let h := roundF32BitsToBf16U16 u
  have hhLt : h < 65536 := roundF32BitsToBf16U16_lt_65536 u
  have hValid : (h &&& 0x7FFF) ≤ 0x7F80 ∨ (h &&& 0x0040) = 0x0040 := by
    by_cases hNan : (u &&& 0x7FFFFFFF) > 0x7F800000
    · exact Or.inr (roundF32BitsToBf16_nan_of_nan u hNan).2.1
    · exact Or.inl (roundF32BitsToBf16_nonNan_of_nonNan u (Nat.le_of_not_lt hNan)).2.1
  rw [roundF32BitsToBf16F32Bits_eq_shiftLeft]
  exact roundF32BitsToBf16U16_idempotent_all_bf16 h hhLt hValid

/-- Elementary IEEE-754 `FP32` evaluators for `OlmoeExperts` (`mul`, `add`, `silu`),
    satisfying IEEE-754 `NaN` propagation on `f32Silu` and `f32Mul`. -/
structure OlmoeFp32Ops where
  f32Mul : Nat → Nat → Nat
  f32Add : Nat → Nat → Nat
  f32Silu : Nat → Nat
  silu_nan : ∀ x : Nat, (x &&& 0x7FFFFFFF) > 0x7F800000 →
    (f32Silu x &&& 0x7FFFFFFF) > 0x7F800000
  mul_nan_left : ∀ a b : Nat, (a &&& 0x7FFFFFFF) > 0x7F800000 →
    (f32Mul a b &&& 0x7FFFFFFF) > 0x7F800000
  mul_nan_right : ∀ a b : Nat, (b &&& 0x7FFFFFFF) > 0x7F800000 →
    (f32Mul a b &&& 0x7FFFFFFF) > 0x7F800000

/-- Exact translation of `mul_norm_sig24_to_f32_mag_int`
    (`gpu_amd/include/integer_float_bijections.hpp:448-468`). -/
def mulNormSig24ToF32Mag (sa : Nat) (ea : Int) (sb : Nat) (eb : Int) : Nat :=
  let ua := (sa <<< 8) &&& 0xFFFFFFFF
  let ub := (sb <<< 8) &&& 0xFFFFFFFF
  let prod64 := ua * ub
  let pHi := (prod64 >>> 32) &&& 0xFFFFFFFF
  let pLo := prod64 &&& 0xFFFFFFFF
  let hiBit := pHi >>> 31
  let p31 := (pHi >>> 1) ||| (pHi &&& 1) ||| (if pLo != 0 then 1 else 0)
  let eNorm : Int := ea + eb + 127 + (hiBit : Int)
  let subClamped : Nat := min (Int.toNat (max (1 - eNorm) 0)) 24
  let s : Nat := 6 + hiBit + subClamped
  let rneBias : Nat := ((1 <<< (s - 1)) - 1) + ((p31 >>> s) &&& 1)
  let q : Nat := if eNorm ≤ -24 then 0 else (p31 + rneBias) >>> s
  let baseExp : Nat := if eNorm < 1 then 0 else (Int.toNat (eNorm - 1)) <<< 23
  let comb : Nat := baseExp + q
  if eNorm > 254 || comb ≥ 0x7F800000 then 0x7F800000 else comb

/-- Exact translation of `ieee_f32_mul_bits_int`
    (`gpu_amd/include/integer_float_bijections.hpp:472-499`). -/
def ieeeF32MulBits (aBits bBits : Nat) : Nat :=
  let sign := (aBits ^^^ bBits) &&& 0x80000000
  let ma := aBits &&& 0x7FFFFFFF
  let mb := bBits &&& 0x7FFFFFFF
  let fa := ma &&& 0x007FFFFF
  let lza := clz32 (fa ||| 1) - 8
  let sa := if ma < 0x00800000 then fa <<< lza else 0x00800000 ||| fa
  let ea : Int := if ma < 0x00800000 then -126 - (lza : Int) else ((ma >>> 23 : Nat) : Int) - 127
  let fb := mb &&& 0x007FFFFF
  let lzb := clz32 (fb ||| 1) - 8
  let sb := if mb < 0x00800000 then fb <<< lzb else 0x00800000 ||| fb
  let eb : Int := if mb < 0x00800000 then -126 - (lzb : Int) else ((mb >>> 23 : Nat) : Int) - 127
  let finiteMag := mulNormSig24ToF32Mag sa ea sb eb
  let mMin := min ma mb
  let mMax := max ma mb
  let finOrZ := if mMin == 0 then sign else sign ||| finiteMag
  let infRes := if mMin == 0 then 0x7FC00000 else sign ||| 0x7F800000
  let res := if mMax == 0x7F800000 then infRes else finOrZ
  if mMax > 0x7F800000 then
    ((if ma > 0x7F800000 then aBits else bBits) ||| 0x00400000) &&& 0xFFFFFFFF
  else res

/-- Exact translation of `ieee_f32_add_bits_int`
    (`gpu_amd/include/integer_float_bijections.hpp:513-560`). -/
def ieeeF32AddBits (aBits bBits : Nat) : Nat :=
  let ma0 := aBits &&& 0x7FFFFFFF
  let mb0 := bBits &&& 0x7FFFFFFF
  let hi := if ma0 < mb0 then bBits else aBits
  let lo := if ma0 < mb0 then aBits else bBits
  let mHi := hi &&& 0x7FFFFFFF
  let mLo := lo &&& 0x7FFFFFFF
  let sHi := hi &&& 0x80000000
  let diffSign := ((hi ^^^ lo) >>> 31) &&& 1
  let sigHi := (if mHi < 0x00800000 then mHi &&& 0x007FFFFF else 0x00800000 ||| (mHi &&& 0x007FFFFF)) <<< 3
  let sigLoRaw := (if mLo < 0x00800000 then mLo &&& 0x007FFFFF else 0x00800000 ||| (mLo &&& 0x007FFFFF)) <<< 3
  let eHi : Int := if mHi < 0x00800000 then -126 else ((mHi >>> 23 : Nat) : Int) - 127
  let eLo : Int := if mLo < 0x00800000 then -126 else ((mLo >>> 23 : Nat) : Int) - 127
  let d : Nat := Int.toNat (eHi - eLo)
  let dClamp := min d 31
  let shiftedLo := if d ≥ 31 then 0 else sigLoRaw >>> dClamp
  let remMask := if d == 0 then 0 else if d ≥ 31 then 0xFFFFFFFF else (1 <<< dClamp) - 1
  let sigLo := shiftedLo ||| (if (sigLoRaw &&& remMask) != 0 then 1 else 0)
  let sum := if diffSign != 0 then sigHi - sigLo else sigHi + sigLo
  let lz := clz32 (sum ||| 1)
  let needLsh : Nat := Int.toNat (max ((lz : Int) - 5) 0)
  let maxLsh : Nat := Int.toNat (max (eHi + 126) 0)
  let lsh := min needLsh maxLsh
  let sum27 := if lz == 4 then (sum >>> 1) ||| (sum &&& 1) else sum <<< lsh
  let eRes : Int := if lz == 4 then eHi + 1 else eHi - (lsh : Int)
  let q24 := (sum27 + 3 + ((sum27 >>> 3) &&& 1)) >>> 3
  let expAdd : Nat := if -126 ≤ eRes ∧ eRes ≤ 127 then (Int.toNat (eRes + 126)) <<< 23 else 0
  let comb := expAdd + q24
  let finiteMag := if eRes > 127 ∨ comb ≥ 0x7F800000 then 0x7F800000 else comb
  let zeroBits := if diffSign != 0 then 0 else aBits &&& bBits &&& 0x80000000
  let finRes := if sum == 0 then zeroBits else sHi ||| finiteMag
  let infRes := if mLo == 0x7F800000 ∧ diffSign != 0 then 0x7FC00000 else hi &&& 0xFFFFFFFF
  let res := if mHi == 0x7F800000 then infRes else finRes
  if mHi > 0x7F800000 then
    ((if ma0 > 0x7F800000 then aBits else bBits) ||| 0x00400000) &&& 0xFFFFFFFF
  else res

/-- Reference `FP32` `SiLU` bit evaluator matching `moe_bucket_and_swiglu_slice.hpp:180-184`
    boundary regimes (`NaN` propagation, `±0.0` sign preservation, `g <= -88.722839f`
    `0xC2B17218` flush to `+0.0`, and `g >= 18.0f` `0x41900000` identity including `+Inf`). -/
def ieeeF32SiluBoundaryBits (gBits : Nat) : Nat :=
  let mag := gBits &&& 0x7FFFFFFF
  let sgn := (gBits >>> 31) &&& 1
  if mag > 0x7F800000 then
    (gBits ||| 0x00400000) &&& 0xFFFFFFFF
  else if mag == 0 then
    gBits &&& 0x80000000
  else if sgn != 0 ∧ mag ≥ 0x42B17218 then
    0
  else if sgn == 0 ∧ mag ≥ 0x41900000 then
    gBits &&& 0xFFFFFFFF
  else
    ieeeF32MulBits gBits 0x3F000000

theorem quietenF32Nan_nan (x : Nat) (hNan : (x &&& 0x7FFFFFFF) > 0x7F800000) :
    (((x ||| 0x00400000) &&& 0xFFFFFFFF) &&& 0x7FFFFFFF) > 0x7F800000 := by
  have hMask31 : (0x7FFFFFFF : Nat) = 2 ^ 31 - 1 := rfl
  let mag := x &&& 0x7FFFFFFF
  have hMagLt : mag < 2 ^ 31 := by
    dsimp only [mag]; rw [hMask31, Nat.and_two_pow_sub_one_eq_mod]
    exact Nat.mod_lt x (by decide)
  have hDiv22 : mag >>> 22 = 510 ∨ mag >>> 22 = 511 := by
    rw [Nat.shiftRight_eq_div_pow]; omega
  have hOrDiv22 : (mag ||| 0x00400000) >>> 22 = 511 := by
    rw [shiftRight_or_eq]
    have hBit22 : (0x00400000 : Nat) >>> 22 = 1 := by decide
    rw [hBit22]
    rcases hDiv22 with h510 | h511
    · rw [h510]; decide
    · rw [h511]; decide
  rw [and_assoc_eq]
  have hM31 : (0xFFFFFFFF : Nat) &&& 0x7FFFFFFF = 0x7FFFFFFF := by decide
  have hQ31 : (0x00400000 : Nat) &&& 0x7FFFFFFF = 0x00400000 := by decide
  rw [hM31, and_or_distrib_right, hQ31]
  change (mag ||| 0x00400000) > 0x7F800000
  rw [Nat.shiftRight_eq_div_pow] at hOrDiv22
  omega

/-- Concrete non-vacuous IEEE-754 `OlmoeFp32Ops` instance backed by `ieeeF32MulBits`,
    `ieeeF32AddBits`, and `ieeeF32SiluBoundaryBits`. -/
def ieeeOlmoeFp32Ops : OlmoeFp32Ops where
  f32Mul := ieeeF32MulBits
  f32Add := ieeeF32AddBits
  f32Silu := ieeeF32SiluBoundaryBits
  silu_nan := by
    intro x hNan
    unfold ieeeF32SiluBoundaryBits
    dsimp only []
    simp only [hNan, ↓reduceIte]
    exact quietenF32Nan_nan x hNan
  mul_nan_left := by
    intro a b hNan
    unfold ieeeF32MulBits
    dsimp only []
    have hMax : max (a &&& 0x7FFFFFFF) (b &&& 0x7FFFFFFF) > 0x7F800000 := by omega
    simp only [hMax, hNan, ↓reduceIte]
    exact quietenF32Nan_nan a hNan
  mul_nan_right := by
    intro a b hNan
    unfold ieeeF32MulBits
    dsimp only []
    have hMax : max (a &&& 0x7FFFFFFF) (b &&& 0x7FFFFFFF) > 0x7F800000 := by omega
    simp only [hMax, ↓reduceIte]
    by_cases hA : (a &&& 0x7FFFFFFF) > 0x7F800000
    · simp only [hA, ↓reduceIte]
      exact quietenF32Nan_nan a hA
    · simp only [hA, ↓reduceIte]
      exact quietenF32Nan_nan b hNan

/-- Active expert route record `(expertId, slot, downF32Val, routeWeightF32Bits)`. -/
structure OlmoeRouteEntry where
  expertId : Nat
  slot : Nat
  downF32 : Nat
  routeWeightF32 : Nat

/-- State of the 4-phase rolled hardware loop in `eval_swiglu_rounded_f32_bits_rdna4`
    (`moe_bucket_and_swiglu_slice.hpp:168-225`). -/
structure SwigluRolledState where
  valV : Nat
  resB : Nat
  gBits : Nat
  uBits : Nat
  done : Bool

/-- Single phase `ph ∈ {0, 1, 2, 3}` of `eval_swiglu_rounded_f32_bits_rdna4`
    (`moe_bucket_and_swiglu_slice.hpp:171-225`) with `inter_dtype = BF16`. -/
def swigluRolledPhaseStep (ops : OlmoeFp32Ops) (stageRne : Bool)
    (gateF32 upF32 ph : Nat) (st : SwigluRolledState) : SwigluRolledState :=
  if st.done then st
  else
    let cand := if ph == 0 then gateF32 else if ph == 1 then upF32 else st.valV
    let rnd := if ph == 3 || stageRne then roundF32BitsToBf16F32Bits cand else cand
    if ph == 0 then
      { st with gBits := rnd }
    else if ph == 1 then
      { st with uBits := rnd, valV := ops.f32Silu st.gBits }
    else if ph == 2 then
      let pb := ops.f32Mul rnd st.uBits
      let pmag := pb &&& 0x7FFFFFFF
      if pmag == 0 then
        { st with resB := 0, done := true }
      else if pmag > 0x7F800000 then
        { st with resB := 0x7FC00000, done := true }
      else
        { st with valV := pb }
    else
      let out := if (rnd &&& 0x7FFFFFFF) == 0 then 0 else rnd
      { st with resB := out }

/-- Exact 4-phase rolled hardware loop `eval_swiglu_rounded_f32_bits_rdna4`
    (`moe_bucket_and_swiglu_slice.hpp:157-227`) with `inter_dtype = BF16`. -/
def gpuSwigluRolledLoopBf16 (ops : OlmoeFp32Ops) (stageRne : Bool)
    (gateF32 upF32 : Nat) : Nat :=
  if (gateF32 &&& 0x7FFFFFFF) > 0x7F800000 ∨ (upF32 &&& 0x7FFFFFFF) > 0x7F800000 then
    0x7FC00000
  else
    let st0 : SwigluRolledState :=
      { valV := 0, resB := 0, gBits := 0, uBits := 0, done := false }
    ([0, 1, 2, 3].foldl
      (fun st ph => swigluRolledPhaseStep ops stageRne gateF32 upF32 ph st) st0).resB

/-- GPU `eval_swiglu_rounded_f32_bits_rdna4` (`moe_bucket_and_swiglu_slice.hpp:157-227`)
    with `inter_dtype = BF16` and `stage_rne = true` (`LSI4_MOE_DTYPE_FLAG_TORCH_STAGE_RNE`),
    including the exact input `NaN` guard (`L165-167`), zero-product early exit (`L213-216`),
    product `NaN` early exit (`L217-220`), and output `±0.0 -> +0.0` canonicalization (`L223`). -/
def gpuSwigluStageRne (ops : OlmoeFp32Ops) (gateF32 upF32 : Nat) : Nat :=
  if (gateF32 &&& 0x7FFFFFFF) > 0x7F800000 ∨ (upF32 &&& 0x7FFFFFFF) > 0x7F800000 then
    0x7FC00000
  else
    let gRnd := roundF32BitsToBf16F32Bits gateF32
    let uRnd := roundF32BitsToBf16F32Bits upF32
    let siluF32 := ops.f32Silu gRnd
    let siluRnd := roundF32BitsToBf16F32Bits siluF32
    let prodF32 := ops.f32Mul siluRnd uRnd
    let pmag := prodF32 &&& 0x7FFFFFFF
    if pmag == 0 then 0
    else if pmag > 0x7F800000 then 0x7FC00000
    else
      let outRnd := roundF32BitsToBf16F32Bits prodF32
      if (outRnd &&& 0x7FFFFFFF) == 0 then 0 else outRnd

/-- Canonicalize IEEE-754 `FP32` signed zeros (`±0.0 -> 0x00000000`) and `NaN` payloads
    (`mag > 0x7F800000 -> 0x7FC00000`) to canonical `FP32` bit patterns. -/
def canonicalizeF32ZeroAndNan (u : Nat) : Nat :=
  let mag := u &&& 0x7FFFFFFF
  if mag == 0 then 0
  else if mag > 0x7F800000 then 0x7FC00000
  else u

/-- Direct PyTorch reference `BF16` per-stage SwiGLU (`silu(gate.bfloat16()).bfloat16() * up.bfloat16()`
    rounded to `BF16`, with canonical `+0.0` and quiet-`NaN` representation). -/
def pytorchRefSwigluBf16 (ops : OlmoeFp32Ops) (gateF32 upF32 : Nat) : Nat :=
  let gBf16 := roundF32BitsToBf16F32Bits gateF32
  let uBf16 := roundF32BitsToBf16F32Bits upF32
  let sBf16 := roundF32BitsToBf16F32Bits (ops.f32Silu gBf16)
  let pBf16 := roundF32BitsToBf16F32Bits (ops.f32Mul sBf16 uBf16)
  canonicalizeF32ZeroAndNan pBf16

theorem gpuSwigluRolledLoopBf16_eq_gpuSwigluStageRne (ops : OlmoeFp32Ops)
    (gateF32 upF32 : Nat) :
    gpuSwigluRolledLoopBf16 ops true gateF32 upF32 = gpuSwigluStageRne ops gateF32 upF32 := by
  unfold gpuSwigluRolledLoopBf16 gpuSwigluStageRne
  by_cases hInNan : (gateF32 &&& 0x7FFFFFFF) > 0x7F800000 ∨ (upF32 &&& 0x7FFFFFFF) > 0x7F800000
  · simp only [hInNan, ↓reduceIte]
  · simp only [hInNan, ↓reduceIte, List.foldl_cons, List.foldl_nil, swigluRolledPhaseStep]
    have h00 : (0 == 0) = true := rfl
    have h03 : ((0 == 3) || true) = true := rfl
    have h10 : (1 == 0) = false := rfl
    have h11 : (1 == 1) = true := rfl
    have h13 : ((1 == 3) || true) = true := rfl
    have h20 : (2 == 0) = false := rfl
    have h21 : (2 == 1) = false := rfl
    have h22 : (2 == 2) = true := rfl
    have h23 : ((2 == 3) || true) = true := rfl
    have h30 : (3 == 0) = false := rfl
    have h31 : (3 == 1) = false := rfl
    have h32 : (3 == 2) = false := rfl
    have h33 : ((3 == 3) || true) = true := rfl
    simp only [h00, h03, h10, h11, h13, h20, h21, h22, h23, Bool.false_eq_true, ↓reduceIte]
    cases hbZ : (ops.f32Mul
        (roundF32BitsToBf16F32Bits (ops.f32Silu (roundF32BitsToBf16F32Bits gateF32)))
        (roundF32BitsToBf16F32Bits upF32) &&& 0x7FFFFFFF) == 0
    · simp only [Bool.false_eq_true, ↓reduceIte]
      by_cases hP : (ops.f32Mul
          (roundF32BitsToBf16F32Bits (ops.f32Silu (roundF32BitsToBf16F32Bits gateF32)))
          (roundF32BitsToBf16F32Bits upF32) &&& 0x7FFFFFFF) > 0x7F800000
      · simp only [hP, ↓reduceIte]
      · simp only [hP, h30, h31, h32, h33, Bool.false_eq_true, ↓reduceIte]
    · simp only [↓reduceIte]

theorem gpuSwigluStageRne_eq_pytorchRefSwigluBf16 (ops : OlmoeFp32Ops)
    (gateF32 upF32 : Nat) :
    gpuSwigluStageRne ops gateF32 upF32 = pytorchRefSwigluBf16 ops gateF32 upF32 := by
  unfold gpuSwigluStageRne pytorchRefSwigluBf16 canonicalizeF32ZeroAndNan
  dsimp only []
  let gBf16 := roundF32BitsToBf16F32Bits gateF32
  let uBf16 := roundF32BitsToBf16F32Bits upF32
  let sBf16 := roundF32BitsToBf16F32Bits (ops.f32Silu gBf16)
  let prodF32 := ops.f32Mul sBf16 uBf16
  let pBf16 := roundF32BitsToBf16F32Bits prodF32
  by_cases hG : (gateF32 &&& 0x7FFFFFFF) > 0x7F800000
  · have hIn : (gateF32 &&& 0x7FFFFFFF) > 0x7F800000 ∨ (upF32 &&& 0x7FFFFFFF) > 0x7F800000 :=
      Or.inl hG
    have hgNan : (gBf16 &&& 0x7FFFFFFF) > 0x7F800000 :=
      (roundF32BitsToBf16_nan_of_nan gateF32 hG).2.2.2
    have hsRawNan : (ops.f32Silu gBf16 &&& 0x7FFFFFFF) > 0x7F800000 :=
      ops.silu_nan gBf16 hgNan
    have hsNan : (sBf16 &&& 0x7FFFFFFF) > 0x7F800000 :=
      (roundF32BitsToBf16_nan_of_nan (ops.f32Silu gBf16) hsRawNan).2.2.2
    have hpRawNan : (prodF32 &&& 0x7FFFFFFF) > 0x7F800000 :=
      ops.mul_nan_left sBf16 uBf16 hsNan
    have hpNan : (pBf16 &&& 0x7FFFFFFF) > 0x7F800000 :=
      (roundF32BitsToBf16_nan_of_nan prodF32 hpRawNan).2.2.2
    have hpNe0 : ((pBf16 &&& 0x7FFFFFFF) == 0) = false :=
      beq_false_of_ne (by omega)
    dsimp only [pBf16, prodF32, sBf16, uBf16, gBf16] at hpNan hpNe0
    simp only [hIn, hpNe0, Bool.false_eq_true, hpNan, ↓reduceIte]
  · by_cases hU : (upF32 &&& 0x7FFFFFFF) > 0x7F800000
    · have hIn : (gateF32 &&& 0x7FFFFFFF) > 0x7F800000 ∨ (upF32 &&& 0x7FFFFFFF) > 0x7F800000 :=
        Or.inr hU
      have huNan : (uBf16 &&& 0x7FFFFFFF) > 0x7F800000 :=
        (roundF32BitsToBf16_nan_of_nan upF32 hU).2.2.2
      have hpRawNan : (prodF32 &&& 0x7FFFFFFF) > 0x7F800000 :=
        ops.mul_nan_right sBf16 uBf16 huNan
      have hpNan : (pBf16 &&& 0x7FFFFFFF) > 0x7F800000 :=
        (roundF32BitsToBf16_nan_of_nan prodF32 hpRawNan).2.2.2
      have hpNe0 : ((pBf16 &&& 0x7FFFFFFF) == 0) = false :=
        beq_false_of_ne (by omega)
      dsimp only [pBf16, prodF32, sBf16, uBf16, gBf16] at hpNan hpNe0
      simp only [hIn, hpNe0, Bool.false_eq_true, hpNan, ↓reduceIte]
    · have hNotIn : ¬ ((gateF32 &&& 0x7FFFFFFF) > 0x7F800000 ∨
          (upF32 &&& 0x7FFFFFFF) > 0x7F800000) := by
        rintro (h1 | h2)
        · exact hG h1
        · exact hU h2
      simp only [hNotIn, ↓reduceIte]
      by_cases hZero : (prodF32 &&& 0x7FFFFFFF) = 0
      · have hbZ : ((prodF32 &&& 0x7FFFFFFF) == 0) = true := beq_iff_eq.mpr hZero
        have hpZero : (pBf16 &&& 0x7FFFFFFF) = 0 :=
          roundF32BitsToBf16_zero_of_zero prodF32 hZero
        have hbpZ : ((pBf16 &&& 0x7FFFFFFF) == 0) = true := beq_iff_eq.mpr hpZero
        dsimp only [pBf16, prodF32, sBf16, uBf16, gBf16] at hbZ hbpZ
        simp only [hbZ, hbpZ, ↓reduceIte]
      · have hbZ : ((prodF32 &&& 0x7FFFFFFF) == 0) = false := beq_false_of_ne hZero
        dsimp only [prodF32, sBf16, uBf16, gBf16] at hbZ
        simp only [hbZ, Bool.false_eq_true, ↓reduceIte]
        by_cases hPNan : (prodF32 &&& 0x7FFFFFFF) > 0x7F800000
        · have hpNan : (pBf16 &&& 0x7FFFFFFF) > 0x7F800000 :=
            (roundF32BitsToBf16_nan_of_nan prodF32 hPNan).2.2.2
          have hpNe0 : ((pBf16 &&& 0x7FFFFFFF) == 0) = false :=
            beq_false_of_ne (by omega)
          dsimp only [pBf16, prodF32, sBf16, uBf16, gBf16] at hPNan hpNan hpNe0
          simp only [hPNan, hpNe0, Bool.false_eq_true, hpNan, ↓reduceIte]
        · have hpNonNan : ¬ ((pBf16 &&& 0x7FFFFFFF) > 0x7F800000) :=
            Nat.not_lt.mpr (roundF32BitsToBf16_nonNan_of_nonNan prodF32 (Nat.le_of_not_lt hPNan)).2.2
          dsimp only [pBf16, prodF32, sBf16, uBf16, gBf16] at hPNan hpNonNan
          simp only [hPNan, hpNonNan, ↓reduceIte]

/-- GPU `lsi4_rdna4_moe_combine_rne` / `lsi4_rdna4_moe_combine_u128_rne`
    (`moe_dyadic_strict_fallback.hpp:926-1030, 1076-1270`)
    with `torch_stage_rne = true` over pre-sorted active routes in ascending `(expertId, slot)` order. -/
def gpuCombineStageRne (ops : OlmoeFp32Ops) (sortedActiveRoutes : List OlmoeRouteEntry) : Nat :=
  let step := fun (acc : Nat) (r : OlmoeRouteEntry) =>
    let ewRnd := roundF32BitsToBf16F32Bits r.routeWeightF32
    let expRnd := roundF32BitsToBf16F32Bits r.downF32
    let termRnd := roundF32BitsToBf16F32Bits (ops.f32Mul expRnd ewRnd)
    roundF32BitsToBf16F32Bits (ops.f32Add acc termRnd)
  (sortedActiveRoutes.foldl step 0 >>> 16) &&& 0xFFFF

/-- Direct PyTorch reference `OlmoeExperts` route combine (`expert_bf16 * route_weight_bf16`
    accumulated sequentially in ascending `(expertId, slot)` order with `BF16` RNE after each step). -/
def pytorchRefCombineBf16 (ops : OlmoeFp32Ops) (sortedActiveRoutes : List OlmoeRouteEntry) : Nat :=
  let step := fun (acc : Nat) (r : OlmoeRouteEntry) =>
    let expBf16 := roundF32BitsToBf16F32Bits r.downF32
    let rwBf16 := roundF32BitsToBf16F32Bits r.routeWeightF32
    let weighted := roundF32BitsToBf16F32Bits (ops.f32Mul expBf16 rwBf16)
    roundF32BitsToBf16F32Bits (ops.f32Add acc weighted)
  roundF32BitsToBf16U16 (sortedActiveRoutes.foldl step 0)

theorem roundF32BitsToBf16F32Bits_foldl_canon (ops : OlmoeFp32Ops) (routes : List OlmoeRouteEntry)
    (init : Nat) (hInit : init = 0 ∨ ∃ u : Nat, init = roundF32BitsToBf16F32Bits u) :
    let finalAcc := routes.foldl (fun acc r =>
      let expBf16 := roundF32BitsToBf16F32Bits r.downF32
      let rwBf16 := roundF32BitsToBf16F32Bits r.routeWeightF32
      let weighted := roundF32BitsToBf16F32Bits (ops.f32Mul expBf16 rwBf16)
      roundF32BitsToBf16F32Bits (ops.f32Add acc weighted)) init
    roundF32BitsToBf16U16 finalAcc = (finalAcc >>> 16) &&& 0xFFFF := by
  induction routes generalizing init with
  | nil =>
    rcases hInit with rfl | ⟨u, rfl⟩
    · simp only [List.foldl_nil]
      decide
    · dsimp only [List.foldl_nil]
      rw [(roundF32BitsToBf16_compose_exact u).1, roundF32BitsToBf16F32Bits_shiftRight16]
  | cons r rs ih =>
    simp only [List.foldl_cons]
    exact ih _ (Or.inr ⟨_, rfl⟩)

/-- **Multi-Workgroup Self-Resetting `grid_z` Split-K Atomic Counter State Machine**
    (`splitk_gridz_reduce_{f32, sticky_i64, sticky_u128}_row16_rdna4`,
    `gpu_amd/rdna4/common/ieee754_chunk_epilogue.hpp:1076-1228`). -/
structure SplitKCounterState (G : Nat) where
  counter : Nat
  partialsWritten : Fin G → Bool
  winnerFires : Nat
  lastWinner : Option (Fin G)

/-- Single workgroup arrival step modeling:
    1. Store partial slot `wg` (`__scoped_atomic_store_n`),
    2. Atomic fetch-add `prev := counter; counter := prev + 1` (`__ATOMIC_ACQ_REL`),
    3. Guard check `done == G` (`prev + 1 == G`): fires exclusively on `G`-th arrival,
       reduces all `G` slots, and resets `counter := 0` (`__ATOMIC_RELEASE`). -/
def wgArriveAndReduce (G : Nat) (st : SplitKCounterState G) (wg : Fin G) :
    SplitKCounterState G × Bool :=
  let written' : Fin G → Bool := fun i => if i = wg then true else st.partialsWritten i
  let prev := st.counter
  let done := prev + 1
  if done == G then
    ({ counter := 0
     , partialsWritten := written'
     , winnerFires := st.winnerFires + 1
     , lastWinner := some wg }, true)
  else
    ({ counter := done
     , partialsWritten := written'
     , winnerFires := st.winnerFires
     , lastWinner := st.lastWinner }, false)

/-- Execute `k` consecutive arrivals `perm 0, ..., perm (k - 1)` in one replay. -/
def runReplayPrefix (G : Nat) (perm : Fin G → Fin G) :
    Nat → SplitKCounterState G → SplitKCounterState G × List (Nat × Bool)
  | 0, st => (st, [])
  | k + 1, st =>
    let (stPrev, log) := runReplayPrefix G perm k st
    if hk : k < G then
      let prevCnt := stPrev.counter
      let (stNext, isWin) := wgArriveAndReduce G stPrev (perm ⟨k, hk⟩)
      (stNext, log ++ [(prevCnt + 1, isWin)])
    else (stPrev, log)

/-- One complete replay of `G` workgroups arriving in permutation `perm` (`G >= 1`). -/
def runSingleReplay (G : Nat) (perm : Fin G → Fin G) (counterInit firesInit : Nat) :
    SplitKCounterState G × List (Nat × Bool) :=
  let st0 : SplitKCounterState G :=
    { counter := counterInit
    , partialsWritten := fun _ => false
    , winnerFires := firesInit
    , lastWinner := none }
  runReplayPrefix G perm G st0

/-- `R` sequential HIP-Graph replays carrying ONLY `counter` from replay `r` to `r + 1`
    (`0` `hipMemsetAsync` resets between replays!). -/
def runSequentialReplays (G : Nat) (perms : Nat → (Fin G → Fin G)) :
    Nat → Nat × Nat
  | 0 => (0, 0)
  | r + 1 =>
    let (cntPrev, firesPrev) := runSequentialReplays G perms r
    let (stEnd, _) := runSingleReplay G (perms r) cntPrev firesPrev
    (stEnd.counter, stEnd.winnerFires)

theorem runReplayPrefix_invariant (G : Nat) (hG : 1 ≤ G)
    (perm permInv : Fin G → Fin G) (hSurj : ∀ x, perm (permInv x) = x)
    (firesInit : Nat) (k : Nat) (hk : k ≤ G) :
    let st0 : SplitKCounterState G :=
      { counter := 0, partialsWritten := fun _ => false, winnerFires := firesInit, lastWinner := none }
    let (st, log) := runReplayPrefix G perm k st0
    (k < G → st.counter = k ∧ st.winnerFires = firesInit) ∧
    (k = G → st.counter = 0 ∧ st.winnerFires = firesInit + 1 ∧
      (∀ w : Fin G, st.partialsWritten w = true)) ∧
    log.length = k ∧
    (∀ idx : Nat, idx < k →
      listGetOr (0, false) log idx = (idx + 1, decide (idx + 1 = G))) ∧
    (∀ w : Fin G, st.partialsWritten w = true ↔
      ∃ m : Fin G, m.val < k ∧ perm m = w) := by
  induction k with
  | zero =>
    simp only [runReplayPrefix, List.length_nil]
    refine ⟨fun _ => ⟨trivial, trivial⟩, fun hEq => by omega, trivial, fun _ h0 => by omega, ?_⟩
    intro w; constructor <;> intro h
    · simp at h
    · rcases h with ⟨m, hm0, _⟩; omega
  | succ k' ih =>
    have hk'Lt : k' < G := by omega
    have ihSub := ih (by omega)
    dsimp only [] at ihSub ⊢
    rcases ihSub with ⟨hLtPre, _, hLogLen, hLogGet, hWrittenPre⟩
    have hPreState := hLtPre hk'Lt
    unfold runReplayPrefix
    simp only [hk'Lt, ↓reduceDIte]
    let stPrev := (runReplayPrefix G perm k'
      { counter := 0, partialsWritten := fun _ => false, winnerFires := firesInit, lastWinner := none }).1
    let logPrev := (runReplayPrefix G perm k'
      { counter := 0, partialsWritten := fun _ => false, winnerFires := firesInit, lastWinner := none }).2
    have hCntPre : stPrev.counter = k' := hPreState.1
    have hFiresPre : stPrev.winnerFires = firesInit := hPreState.2
    have hLogLenPre : logPrev.length = k' := hLogLen
    have hWrittenNext : ∀ w : Fin G,
        ((wgArriveAndReduce G stPrev (perm ⟨k', hk'Lt⟩)).1.partialsWritten w = true) ↔
          (∃ m : Fin G, m.val < k' + 1 ∧ perm m = w) := by
      intro w
      unfold wgArriveAndReduce
      dsimp only []
      split <;> dsimp only []
      all_goals
      · by_cases hEq : w = perm ⟨k', hk'Lt⟩
        · subst hEq
          simp only [↓reduceIte, true_iff]
          exact ⟨⟨k', hk'Lt⟩, Nat.lt_succ_self k', rfl⟩
        · simp only [hEq, ↓reduceIte]
          rw [hWrittenPre w]
          constructor
          · rintro ⟨m, hmLt, hmEq⟩; exact ⟨m, Nat.lt_succ_of_lt hmLt, hmEq⟩
          · rintro ⟨m, hmLt, hmEq⟩
            by_cases hmk : m.val = k'
            · have hmFin : m = ⟨k', hk'Lt⟩ := Fin.ext hmk
              rw [hmFin] at hmEq
              exact False.elim (hEq hmEq.symm)
            · exact ⟨m, by omega, hmEq⟩
    have hLogNextLen : (logPrev ++ [(stPrev.counter + 1, (wgArriveAndReduce G stPrev (perm ⟨k', hk'Lt⟩)).2)]).length =
        k' + 1 := by
      rw [List.length_append, List.length_singleton]
      exact congrArg (· + 1) hLogLenPre
    have hAppendAt : ∀ (e : Nat × Bool),
        listGetOr (0, false) (logPrev ++ [e]) k' = e := by
      intro e
      rw [← hLogLenPre]
      exact listGetOr_append_singleton_at (0, false) logPrev e
    have hLogNextGet : ∀ idx : Nat, idx < k' + 1 →
        listGetOr (0, false) (logPrev ++ [(stPrev.counter + 1, (wgArriveAndReduce G stPrev (perm ⟨k', hk'Lt⟩)).2)]) idx =
          (idx + 1, decide (idx + 1 = G)) := by
      intro idx hIdx
      by_cases hEq : idx = k'
      · subst hEq
        rw [hAppendAt]
        unfold wgArriveAndReduce
        dsimp only []
        rw [hCntPre]
        by_cases hWin : idx + 1 = G
        · simp [hWin]
        · simp [hWin]
      · have hLt : idx < logPrev.length := by rw [hLogLenPre]; omega
        rw [listGetOr_append_left (0, false) logPrev _ idx hLt]
        exact hLogGet idx (by omega)
    refine ⟨?_, ?_, hLogNextLen, hLogNextGet, hWrittenNext⟩
    · intro hkNextLt
      unfold wgArriveAndReduce
      dsimp only []
      rw [hPreState.1, hPreState.2]
      have hDoneNe : k' + 1 ≠ G := by omega
      have hb : (k' + 1 == G) = false := beq_false_of_ne hDoneNe
      simp only [hb, Bool.false_eq_true, ↓reduceIte]
      exact ⟨trivial, trivial⟩
    · intro hkNextEq
      refine ⟨?_, ?_, ?_⟩
      · unfold wgArriveAndReduce
        dsimp only []
        rw [hPreState.1]
        have hDoneEq : k' + 1 = G := by omega
        have hb : (k' + 1 == G) = true := beq_iff_eq.mpr hDoneEq
        simp only [hb, ↓reduceIte]
      · unfold wgArriveAndReduce
        dsimp only []
        rw [hPreState.1, hPreState.2]
        have hDoneEq : k' + 1 = G := by omega
        have hb : (k' + 1 == G) = true := beq_iff_eq.mpr hDoneEq
        simp only [hb, ↓reduceIte]
      · intro w
        change (wgArriveAndReduce G stPrev (perm ⟨k', hk'Lt⟩)).1.partialsWritten w = true
        rw [hWrittenNext w]
        let p := permInv w
        exact ⟨p, by omega, hSurj w⟩

/-- **Primary Theorem 4 (`moe_stage_bf16_rne_and_self_resetting_counter_exact`):**
    Complete formalization of `OlmoeExperts` per-stage `BF16` RNE determinism and
    HIP-Graph-safe self-resetting `grid_z` Split-K atomic counters:
    1. **Hardware `f32_bits_to_bf16_rne_int` / `f32_bits_to_bf16_u16_rdna4` == `fp32ToBf16RneBits`:**
       Agrees bit-for-bit with `fp32ToBf16RneBits` & `rneGridIndex 32768` across all finite
       & infinite `FP32` inputs, preserves quiet `NaN` bit `0x0040` and `NaN` magnitude across
       all `NaN` inputs, satisfies exact `BF16 -> FP32 -> BF16` idempotence on all finite,
       infinite, and quiet-`NaN` `BF16` words, and satisfies unconditional `FP32 -> BF16 -> BF16`
       composition across all `u : Nat`,
    2. **`OlmoeExperts` Per-Stage `BF16` RNE == PyTorch Reference Stage Order (Full Domain):**
       Both `eval_swiglu_rounded_f32_bits_rdna4` (`gpuSwigluRolledLoopBf16` and `gpuSwigluStageRne`,
       including `±0.0` canonicalization and input/product `NaN` guards) and
       `lsi4_rdna4_moe_combine_rne` / `lsi4_rdna4_moe_combine_u128_rne` (`gpuCombineStageRne`)
       match `pytorchRefSwigluBf16` and `pytorchRefCombineBf16` unconditionally across all
       `gateF32, upF32 : Nat` (`0`, `-0`, finite, `±Inf`, and `NaN`) and all sorted active
       routes (plus concrete `ieeeOlmoeFp32Ops` edge-case and double-rounding separation witnesses),
    3. **Self-Resetting `grid_z` Atomic Counter State Machine Across `R` Sequential HIP-Graph Replays:**
       For ANY `G >= 1`, ANY `R >= 0`, and ANY sequence of arrival permutations `(perms, permInvs)`:
       - Every arrival `0 .. G - 2` observes `done < G` and returns `isWinner = false`
         (never touches final output reduction or counter reset),
       - The `G`-th arrival observes `done = G`, sees all `G` partials written, fires
         exclusively once (`winnerFires` increments by `1`), and resets `counter := 0`,
       - Across all `R` sequential HIP-Graph replays (`0` `hipMemsetAsync` between launches),
         `counter = 0` holds after every replay with `winnerFires = R` total reductions. -/
theorem moe_stage_bf16_rne_and_self_resetting_counter_exact :
    -- (1) Exact `f32_bits_to_bf16_rne_int` == `fp32ToBf16RneBits`, `NaN` quietening & `BF16` RNE idempotence
    ((∀ u : Nat, u < 2 ^ 32 → (u &&& 0x7FFFFFFF) ≤ 0x7F800000 →
        roundF32BitsToBf16U16 u = ((u >>> 31) <<< 15) ||| fp32ToBf16RneBits (u &&& 0x7FFFFFFF) ∧
        (fp32ToBf16RneBits (u &&& 0x7FFFFFFF) : Int) = rneGridIndex 32768 ((u &&& 0x7FFFFFFF : Nat) : Int)) ∧
     (∀ u : Nat, (u &&& 0x7FFFFFFF) > 0x7F800000 →
        roundF32BitsToBf16U16 u = ((u >>> 16) ||| 0x0040) &&& 0xFFFF ∧
        (roundF32BitsToBf16U16 u &&& 0x0040) = 0x0040 ∧
        (roundF32BitsToBf16F32Bits u &&& 0x7FFFFFFF) > 0x7F800000) ∧
     (∀ h : Nat, h < 65536 → ((h &&& 0x7FFF) ≤ 0x7F80 ∨ (h &&& 0x0040) = 0x0040) →
        roundF32BitsToBf16U16 (h <<< 16) = h ∧ roundF32BitsToBf16F32Bits (h <<< 16) = h <<< 16) ∧
     (∀ u : Nat,
        roundF32BitsToBf16U16 (roundF32BitsToBf16F32Bits u) = roundF32BitsToBf16U16 u ∧
        roundF32BitsToBf16F32Bits (roundF32BitsToBf16F32Bits u) = roundF32BitsToBf16F32Bits u)) ∧
    -- (2) Unconditional `OlmoeExperts` per-stage `BF16` RNE (`SwiGLU` + `combine`) == PyTorch reference + witnesses
    ((∀ (ops : OlmoeFp32Ops) (gateF32 upF32 : Nat),
        gpuSwigluRolledLoopBf16 ops true gateF32 upF32 = gpuSwigluStageRne ops gateF32 upF32 ∧
        gpuSwigluStageRne ops gateF32 upF32 = pytorchRefSwigluBf16 ops gateF32 upF32) ∧
     (∀ (ops : OlmoeFp32Ops) (routes : List OlmoeRouteEntry),
        gpuCombineStageRne ops routes = pytorchRefCombineBf16 ops routes) ∧
     (gpuSwigluStageRne ieeeOlmoeFp32Ops 0 0x3F800000 = 0 ∧
      gpuSwigluStageRne ieeeOlmoeFp32Ops 0x80000000 0x3F800000 = 0 ∧
      gpuSwigluStageRne ieeeOlmoeFp32Ops 0xC2C00000 0x3F800000 = 0 ∧
      gpuSwigluStageRne ieeeOlmoeFp32Ops 0x7F800000 0 = 0x7FC00000 ∧
      gpuSwigluStageRne ieeeOlmoeFp32Ops 0x7F800001 0x3F800000 = 0x7FC00000) ∧
     (let zWitness : Int := 16973823;
      let fp32Rounded : Int := 2 * rneGridIndex 1 zWitness;
      rneGridIndex 65536 fp32Rounded ≠ rneGridIndex 65536 zWitness)) ∧
    -- (3) Multi-WG `done == G -> reset 0` atomic counter across `R` sequential HIP-Graph replays (`0` `hipMemsetAsync`)
    (∀ (G : Nat), 1 ≤ G → ∀ (R : Nat)
        (perms permInvs : Nat → (Fin G → Fin G)),
      (∀ r x, perms r (permInvs r x) = x) →
      (∀ r,
        let (stEnd, log) := runSingleReplay G (perms r) 0 0
        stEnd.counter = 0 ∧
        stEnd.winnerFires = 1 ∧
        (∀ w : Fin G, stEnd.partialsWritten w = true) ∧
        log.length = G ∧
        (∀ idx : Nat, idx + 1 < G → listGetOr (0, false) log idx = (idx + 1, false)) ∧
        listGetOr (0, false) log (G - 1) = (G, true)) ∧
      runSequentialReplays G perms R = (0, R)) := by
  refine ⟨⟨roundF32BitsToBf16U16_finite_eq_fp32ToBf16RneBits,
           fun u hNan => ⟨(roundF32BitsToBf16_nan_of_nan u hNan).1,
                          (roundF32BitsToBf16_nan_of_nan u hNan).2.1,
                          (roundF32BitsToBf16_nan_of_nan u hNan).2.2.2⟩,
           roundF32BitsToBf16U16_idempotent_all_bf16,
           roundF32BitsToBf16_compose_exact⟩,
          ⟨fun ops gateF32 upF32 =>
             ⟨gpuSwigluRolledLoopBf16_eq_gpuSwigluStageRne ops gateF32 upF32,
              gpuSwigluStageRne_eq_pytorchRefSwigluBf16 ops gateF32 upF32⟩,
           ?_,
           by decide,
           sticky_i64_dtype_matched_rne_exact.2.2.2.1.2.2.2⟩,
          ?_⟩
  · intro ops routes
    unfold gpuCombineStageRne pytorchRefCombineBf16
    exact (roundF32BitsToBf16F32Bits_foldl_canon ops routes 0 (Or.inl rfl)).symm
  · intro G hG R perms permInvs hSurj
    constructor
    · intro r
      have hInv := runReplayPrefix_invariant G hG (perms r) (permInvs r) (hSurj r) 0 G (Nat.le_refl G)
      dsimp only [runSingleReplay] at hInv ⊢
      refine ⟨(hInv.2.1 rfl).1, (hInv.2.1 rfl).2.1, (hInv.2.1 rfl).2.2, hInv.2.2.1, ?_, ?_⟩
      · intro idx hIdx
        have hG := hInv.2.2.2.1 idx (by omega)
        have hNe : idx + 1 ≠ G := by omega
        simp only [hNe, decide_false] at hG
        exact hG
      · have hG1 := hInv.2.2.2.1 (G - 1) (by omega)
        have hEq : G - 1 + 1 = G := by omega
        simp only [hEq, decide_true] at hG1
        exact hG1
    · induction R with
      | zero => rfl
      | succ r ih =>
        unfold runSequentialReplays
        rw [ih]
        dsimp only []
        have hInv := runReplayPrefix_invariant G hG (perms r) (permInvs r) (hSurj r) r G (Nat.le_refl G)
        change ((runSingleReplay G (perms r) 0 r).1.counter,
                (runSingleReplay G (perms r) 0 r).1.winnerFires) = (0, r + 1)
        exact Prod.ext (hInv.2.1 rfl).1 (hInv.2.1 rfl).2.1

/-! ## 5. Half-Wave `8`-Column `V_DOT + permlanex16 == Masked WMMA` Column-`0` Equivalence -/

theorem ite_of_pos {c : Prop} [Decidable c] {α : Sort _} {a b : α} (h : c) :
    (if c then a else b) = a := by simp [h]

theorem ite_of_neg {c : Prop} [Decidable c] {α : Sort _} {a b : α} (h : ¬ c) :
    (if c then a else b) = b := by simp [h]

theorem dite_of_pos {c : Prop} [Decidable c] {α : Sort _} {t : c → α} {e : ¬ c → α} (h : c) :
    (if hc : c then t hc else e hc) = t h := by simp [h]

theorem dite_of_neg {c : Prop} [Decidable c] {α : Sort _} {t : c → α} {e : ¬ c → α} (h : ¬ c) :
    (if hc : c then t hc else e hc) = e h := by simp [h]

/-- Exact `8`-column integer dot product for Wave32 half `h : Fin 2` (`cols 0..7` when `h = 0`,
    `cols 8..15` when `h = 1`) and row `r : Fin 16`. -/
def halfDot8Int (W : Fin 16 → Fin 16 → Int) (x : Fin 16 → Int) (h : Fin 2) (r : Fin 16) : Int :=
  finSum 8 (fun j => W r ⟨8 * h.val + j.val, by omega⟩ * x ⟨8 * h.val + j.val, by omega⟩)

/-- Pack `8` signed or unsigned `8`-bit lanes `f 0 .. f 7` into a pair of `32`-bit words `(w0, w1)`. -/
def pack8BytesPair (isSigned : Bool) (f : Fin 8 → Int) : BitVec 32 × BitVec 32 :=
  (pack4BytesToU32 (encodeByteSigned isSigned (f 0)) (encodeByteSigned isSigned (f 1))
     (encodeByteSigned isSigned (f 2)) (encodeByteSigned isSigned (f 3)),
   pack4BytesToU32 (encodeByteSigned isSigned (f 4)) (encodeByteSigned isSigned (f 5))
     (encodeByteSigned isSigned (f 6)) (encodeByteSigned isSigned (f 7)))

/-- Two chained `v_dot4_i32_iu8` (`sudot4(va0, vb0, 0) + sudot4(va1, vb1, 0)`) over `Int`. -/
def sudot4PairInt (aSigned : Bool) (va : BitVec 32 × BitVec 32)
    (bSigned : Bool) (vb : BitVec 32 × BitVec 32) : Int :=
  sudot4Int aSigned va.2 bSigned vb.2 (sudot4Int aSigned va.1 bSigned vb.1 0)

/-- Two chained `v_dot4_i32_iu8` (`sudot4(va0, vb0, 0) + sudot4(va1, vb1, 0)`) over `BitVec 32`. -/
def sudot4PairBv32 (aSigned : Bool) (va : BitVec 32 × BitVec 32)
    (bSigned : Bool) (vb : BitVec 32 × BitVec 32) : BitVec 32 :=
  sudot4Bv32 aSigned va.2 bSigned vb.2 (sudot4Bv32 aSigned va.1 bSigned vb.1 0#32)

/-- Unmerged `sudot4(va0, vb0, 0) + sudot4(va1, vb1, 0)` in `run_fused_gemv_prequant_gptq_gidx_rdna4`
    (`gemv_prequant_vdot.hpp:249-265`) operand order `(va = x, vb = W)` over `Int`. -/
def vdot4HalfRowActWtInt (aSigned bSigned : Bool) (x : Fin 16 → Int) (W : Fin 16 → Fin 16 → Int)
    (h : Fin 2) (r : Fin 16) : Int :=
  sudot4PairInt aSigned
    (pack8BytesPair aSigned (fun j => x ⟨8 * h.val + j.val, by omega⟩))
    bSigned
    (pack8BytesPair bSigned (fun j => W r ⟨8 * h.val + j.val, by omega⟩))

def vdot4HalfLaneActWtInt (aSigned bSigned : Bool) (x : Fin 16 → Int) (W : Fin 16 → Fin 16 → Int)
    (lane : Fin 32) : Int :=
  vdot4HalfRowActWtInt aSigned bSigned x W (wave32Half lane) (wave32Row lane)

/-- Unmerged `sudot4(va0, vb0, 0) + sudot4(va1, vb1, 0)` in `(va = x, vb = W)` order over `BitVec 32`. -/
def vdot4HalfRowActWtBv32 (aSigned bSigned : Bool) (x : Fin 16 → Int) (W : Fin 16 → Fin 16 → Int)
    (h : Fin 2) (r : Fin 16) : BitVec 32 :=
  sudot4PairBv32 aSigned
    (pack8BytesPair aSigned (fun j => x ⟨8 * h.val + j.val, by omega⟩))
    bSigned
    (pack8BytesPair bSigned (fun j => W r ⟨8 * h.val + j.val, by omega⟩))

def vdot4HalfLaneActWtBv32 (aSigned bSigned : Bool) (x : Fin 16 → Int) (W : Fin 16 → Fin 16 → Int)
    (lane : Fin 32) : BitVec 32 :=
  vdot4HalfRowActWtBv32 aSigned bSigned x W (wave32Half lane) (wave32Row lane)

/-- Exact Wave32 hardware instruction `v_wmma_i32_16x16x16_iu8` over `Int`, matching
    `hw_rdna4_v_wmma_i32_16x16x16_iu8` (`cdna_wave64_semantic_audit.rs:916-949`):
    for `lane = half * 16 + col` and output register `r : Fin 8` (`row = half * 8 + r`),
    accumulates `kh ∈ {0, 1}` over `aLane = wave32Lane kh row` and `bLane = wave32Lane kh col`. -/
def wmma16x16x16Iu8HwLaneElemInt (aSigned bSigned : Bool)
    (va vb : Fin 32 → BitVec 32 × BitVec 32) (lane : Fin 32) (r : Fin 8) : Int :=
  let half := lane.val / 16
  let col : Fin 16 := ⟨lane.val % 16, by omega⟩
  let row : Fin 16 := ⟨half * 8 + r.val, by omega⟩
  finSum 2 (fun kh =>
    let aLane := wave32Lane kh row
    let bLane := wave32Lane kh col
    sudot4PairInt aSigned (va aLane) bSigned (vb bLane))

/-- Exact Wave32 hardware instruction `v_wmma_i32_16x16x16_iu8` over `BitVec 32`. -/
def wmma16x16x16Iu8HwLaneElemBv32 (aSigned bSigned : Bool)
    (va vb : Fin 32 → BitVec 32 × BitVec 32) (lane : Fin 32) (r : Fin 8) : BitVec 32 :=
  let half := lane.val / 16
  let col : Fin 16 := ⟨lane.val % 16, by omega⟩
  let row : Fin 16 := ⟨half * 8 + r.val, by omega⟩
  finSumBv32 2 (fun kh =>
    let aLane := wave32Lane kh row
    let bLane := wave32Lane kh col
    sudot4PairBv32 aSigned (va aLane) bSigned (vb bLane))

/-- Mask a Wave32 `BitVec 32 × BitVec 32` operand by half-wave:
    `h = 0` keeps `lane < 16` and zeros `lane >= 16`; `h = 1` keeps `lane >= 16` and zeros `lane < 16`. -/
def maskWaveHalfBv32Pair (h : Fin 2) (vb : Fin 32 → BitVec 32 × BitVec 32) (lane : Fin 32) :
    BitVec 32 × BitVec 32 :=
  if lane.val / 16 = h.val then vb lane else (0#32, 0#32)

/-- Swizzled `[16 x 64]` weight tile `vb` assignment (`lane = 16 * kh + m` holds row `m`, cols `8*kh..8*kh+7`). -/
def wmmaWtVb (bSigned : Bool) (W : Fin 16 → Fin 16 → Int) (lane : Fin 32) : BitVec 32 × BitVec 32 :=
  pack8BytesPair bSigned (fun j => W (wave32Row lane) ⟨8 * (wave32Half lane).val + j.val, by omega⟩)

/-- Broadcast activation `va` assignment matching `pack_16lanes_limb_to_wmma_va_rdna4`
    (`raw_act_loaders.hpp:615-627`): all rows `r` in half `kh` hold `x[8*kh..8*kh+7]`. -/
def wmmaActVaBroadcast (aSigned : Bool) (x : Fin 16 → Int) (lane : Fin 32) : BitVec 32 × BitVec 32 :=
  pack8BytesPair aSigned (fun j => x ⟨8 * (wave32Half lane).val + j.val, by omega⟩)

/-- Single-token row-`0` activation `va` assignment (row `0` holds `x`, rows `1..15` zero-padded). -/
def wmmaActVaRow0 (aSigned : Bool) (x : Fin 16 → Int) (lane : Fin 32) : BitVec 32 × BitVec 32 :=
  if (wave32Row lane).val = 0 then
    pack8BytesPair aSigned (fun j => x ⟨8 * (wave32Half lane).val + j.val, by omega⟩)
  else (0#32, 0#32)

/-- Algebraic `wmma16x16Int` half-wave column mask on `W` (`k < 8` for `h = 0`, `k >= 8` for `h = 1`). -/
def wMaskHalf (h : Fin 2) (W : Fin 16 → Fin 16 → Int) (r k : Fin 16) : Int :=
  if k.val / 8 = h.val then W r k else 0

/-- Algebraic `wmma16x16Int` half-wave `k`-mask on `X` (`k < 8` for `h = 0`, `k >= 8` for `h = 1`). -/
def xMaskHalf (h : Fin 2) (X : Fin 16 → Fin 16 → Int) (k c : Fin 16) : Int :=
  if k.val / 8 = h.val then X k c else 0

/-- Multi-limb `8`-column Horner integer accumulation for one `(act_p)` peel pass across `nLimbs`
    weight limbs (`b2 * 256 + b1`, shifted by `8` + `b0` when `b0Any = true`). -/
def evalLimbsRowDot8 (nLimbs : Nat) (dotB2 dotB1 dotB0 : Fin nLimbs → Int)
    (skipB1 b0Any : Bool) : Int :=
  (List.finRange nLimbs).foldl (fun acc ul =>
    let hiC := 256 * dotB2 ul + (if skipB1 then 0 else dotB1 ul)
    let limbDot := (if b0Any then 256 else 1) * hiC + (if b0Any then dotB0 ul else 0)
    acc * 256 + limbDot) 0

/-- Exact Lean model of `rne_i64_exp2_to_f32_fast_rdna4`
    (`gpu_amd/rdna4/common/ieee754_chunk_epilogue.hpp:661-676`) returning `0` (`+0.0f`) on `z = 0`. -/
def rneI64Exp2ToF32FastBits (z : Int) (exp2 : Int) : Nat :=
  if z == 0 then 0
  else
    let mag : Nat := z.natAbs
    let sign : Nat := if z < 0 then 0x80000000 else 0
    let lz : Nat := clz64 (BitVec.ofNat 64 mag)
    let m64 : Nat := (mag <<< lz) &&& 0xFFFFFFFFFFFFFFFF
    let m31 : Nat := (m64 >>> 33) ||| (if (m64 &&& 0x1FFFFFFFF) != 0 then 1 else 0)
    let eNorm : Int := exp2 + (190 - (lz : Int))
    let subClamped : Nat := min (Int.toNat (max (1 - eNorm) 0)) 24
    let s : Nat := 7 + subClamped
    let rneBias : Nat := ((1 <<< (s - 1)) - 1) + ((m31 >>> s) &&& 1)
    let q : Nat := if eNorm ≤ -24 then 0 else (m31 + rneBias) >>> s
    let baseExp : Nat := if eNorm ≥ 1 then (Int.toNat (eNorm - 1)) <<< 23 else 0
    let comb : Nat := baseExp + q
    let clamped : Nat := if eNorm > 254 ∨ comb ≥ 0x7F800000 then 0x7F800000 else comb
    sign ||| clamped

theorem sudot4Pair_pack8_exact (aSigned bSigned : Bool) (f g : Fin 8 → Int)
    (hf : ∀ j : Fin 8, if aSigned then -128 ≤ f j ∧ f j ≤ 127 else 0 ≤ f j ∧ f j ≤ 255)
    (hg : ∀ j : Fin 8, if bSigned then -128 ≤ g j ∧ g j ≤ 127 else 0 ≤ g j ∧ g j ≤ 255) :
    let va := pack8BytesPair aSigned f
    let vb := pack8BytesPair bSigned g
    sudot4PairInt aSigned va bSigned vb = finSum 8 (fun j => f j * g j) ∧
    sudot4PairBv32 aSigned va bSigned vb = bv32OfSigned (finSum 8 (fun j => f j * g j)) ∧
    (sudot4PairBv32 aSigned va bSigned vb).toInt = finSum 8 (fun j => f j * g j) := by
  dsimp only []
  have hf0 := unpackByteSigned_pack4 aSigned (f 0) (f 1) (f 2) (f 3) (hf 0) (hf 1) (hf 2) (hf 3)
  have hf1 := unpackByteSigned_pack4 aSigned (f 4) (f 5) (f 6) (f 7) (hf 4) (hf 5) (hf 6) (hf 7)
  have hg0 := unpackByteSigned_pack4 bSigned (g 0) (g 1) (g 2) (g 3) (hg 0) (hg 1) (hg 2) (hg 3)
  have hg1 := unpackByteSigned_pack4 bSigned (g 4) (g 5) (g 6) (g 7) (hg 4) (hg 5) (hg 6) (hg 7)
  have hf0_0 : unpackByteSigned aSigned (pack8BytesPair aSigned f).1 ⟨0, by decide⟩ = f 0 := hf0.1
  have hf0_1 : unpackByteSigned aSigned (pack8BytesPair aSigned f).1 ⟨1, by decide⟩ = f 1 := hf0.2.1
  have hf0_2 : unpackByteSigned aSigned (pack8BytesPair aSigned f).1 ⟨2, by decide⟩ = f 2 := hf0.2.2.1
  have hf0_3 : unpackByteSigned aSigned (pack8BytesPair aSigned f).1 ⟨3, by decide⟩ = f 3 := hf0.2.2.2
  have hf1_0 : unpackByteSigned aSigned (pack8BytesPair aSigned f).2 ⟨0, by decide⟩ = f 4 := hf1.1
  have hf1_1 : unpackByteSigned aSigned (pack8BytesPair aSigned f).2 ⟨1, by decide⟩ = f 5 := hf1.2.1
  have hf1_2 : unpackByteSigned aSigned (pack8BytesPair aSigned f).2 ⟨2, by decide⟩ = f 6 := hf1.2.2.1
  have hf1_3 : unpackByteSigned aSigned (pack8BytesPair aSigned f).2 ⟨3, by decide⟩ = f 7 := hf1.2.2.2
  have hg0_0 : unpackByteSigned bSigned (pack8BytesPair bSigned g).1 ⟨0, by decide⟩ = g 0 := hg0.1
  have hg0_1 : unpackByteSigned bSigned (pack8BytesPair bSigned g).1 ⟨1, by decide⟩ = g 1 := hg0.2.1
  have hg0_2 : unpackByteSigned bSigned (pack8BytesPair bSigned g).1 ⟨2, by decide⟩ = g 2 := hg0.2.2.1
  have hg0_3 : unpackByteSigned bSigned (pack8BytesPair bSigned g).1 ⟨3, by decide⟩ = g 3 := hg0.2.2.2
  have hg1_0 : unpackByteSigned bSigned (pack8BytesPair bSigned g).2 ⟨0, by decide⟩ = g 4 := hg1.1
  have hg1_1 : unpackByteSigned bSigned (pack8BytesPair bSigned g).2 ⟨1, by decide⟩ = g 5 := hg1.2.1
  have hg1_2 : unpackByteSigned bSigned (pack8BytesPair bSigned g).2 ⟨2, by decide⟩ = g 6 := hg1.2.2.1
  have hg1_3 : unpackByteSigned bSigned (pack8BytesPair bSigned g).2 ⟨3, by decide⟩ = g 7 := hg1.2.2.2
  have hInt : sudot4PairInt aSigned (pack8BytesPair aSigned f) bSigned (pack8BytesPair bSigned g) =
      finSum 8 (fun j => f j * g j) := by
    unfold sudot4PairInt sudot4Int
    simp only [finSum]
    rw [hf0_0, hf0_1, hf0_2, hf0_3,
        hf1_0, hf1_1, hf1_2, hf1_3,
        hg0_0, hg0_1, hg0_2, hg0_3,
        hg1_0, hg1_1, hg1_2, hg1_3]
    have hF0 : (⟨0, by decide⟩ : Fin 8) = 0 := rfl
    have hF1 : (⟨1, by decide⟩ : Fin 8) = 1 := rfl
    have hF2 : (⟨2, by decide⟩ : Fin 8) = 2 := rfl
    have hF3 : (⟨3, by decide⟩ : Fin 8) = 3 := rfl
    have hF4 : (⟨4, by decide⟩ : Fin 8) = 4 := rfl
    have hF5 : (⟨5, by decide⟩ : Fin 8) = 5 := rfl
    have hF6 : (⟨6, by decide⟩ : Fin 8) = 6 := rfl
    have hF7 : (⟨7, by decide⟩ : Fin 8) = 7 := rfl
    rw [hF0, hF1, hF2, hF3, hF4, hF5, hF6, hF7]
    omega
  have hBv : sudot4PairBv32 aSigned (pack8BytesPair aSigned f) bSigned (pack8BytesPair bSigned g) =
      bv32OfSigned (finSum 8 (fun j => f j * g j)) := by
    unfold sudot4PairBv32 sudot4Bv32
    have hZero : (0#32 : BitVec 32) = bv32OfSigned 0 := rfl
    rw [hZero, ← bv32OfSigned_add, ← bv32OfSigned_add]
    apply congrArg bv32OfSigned
    simpa [sudot4PairInt, sudot4Int] using hInt
  have hDotBound : (finSum 8 (fun j => f j * g j)).natAbs ≤ 520200 := by
    have hb := dotN_natAbs_bound 8 f g 255 255
      (fun j => by have := hf j; cases aSigned <;> simp at this <;> omega)
      (fun j => by have := hg j; cases bSigned <;> simp at this <;> omega)
    unfold dotN at hb
    omega
  have hNoOvf : (sudot4PairBv32 aSigned (pack8BytesPair aSigned f) bSigned (pack8BytesPair bSigned g)).toInt =
      finSum 8 (fun j => f j * g j) := by
    rw [hBv]
    exact bv32OfSigned_toInt_exact _ (by omega) (by omega)
  exact ⟨hInt, hBv, hNoOvf⟩

theorem sudot4Pair_zero_right (aSigned bSigned : Bool) (va : BitVec 32 × BitVec 32) :
    sudot4PairInt aSigned va bSigned (0#32, 0#32) = 0 ∧
    sudot4PairBv32 aSigned va bSigned (0#32, 0#32) = 0#32 := by
  have hUnpackZero : ∀ j : Fin 4, unpackByteSigned bSigned 0#32 j = 0 := by
    intro j
    unfold unpackByteSigned signExtendInt8
    have hZ : ((0#32 : BitVec 32).toNat >>> (8 * j.val)) &&& 0xFF = 0 := by
      rw [BitVec.toNat_ofNat]
      simp
    rw [hZ]
    cases bSigned <;> simp
  have hS0 : sudot4Int aSigned va.1 bSigned 0#32 0 = 0 := by
    unfold sudot4Int
    have hZ : (fun j : Fin 4 => unpackByteSigned aSigned va.1 j * unpackByteSigned bSigned 0#32 j) =
        (fun _ => 0) := by
      funext j; rw [hUnpackZero j, Int.mul_zero]
    rw [hZ, finSum_zero, Int.zero_add]
  have hS1 : sudot4Int aSigned va.2 bSigned 0#32 0 = 0 := by
    unfold sudot4Int
    have hZ : (fun j : Fin 4 => unpackByteSigned aSigned va.2 j * unpackByteSigned bSigned 0#32 j) =
        (fun _ => 0) := by
      funext j; rw [hUnpackZero j, Int.mul_zero]
    rw [hZ, finSum_zero, Int.zero_add]
  have hInt : sudot4PairInt aSigned va bSigned (0#32, 0#32) = 0 := by
    unfold sudot4PairInt
    rw [hS0, hS1]
  have hBv : sudot4PairBv32 aSigned va bSigned (0#32, 0#32) = 0#32 := by
    unfold sudot4PairBv32 sudot4Bv32
    have hZ0 : finSum 4 (fun j : Fin 4 => unpackByteSigned aSigned va.1 j * unpackByteSigned bSigned 0#32 j) = 0 := by
      have := hS0; unfold sudot4Int at this; omega
    have hZ1 : finSum 4 (fun j : Fin 4 => unpackByteSigned aSigned va.2 j * unpackByteSigned bSigned 0#32 j) = 0 := by
      have := hS1; unfold sudot4Int at this; omega
    rw [hZ0, hZ1]
    rfl
  exact ⟨hInt, hBv⟩

theorem vdot4Half_unmerged_exact (aSigned bSigned : Bool)
    (W : Fin 16 → Fin 16 → Int) (x : Fin 16 → Int)
    (hW : ∀ r k, if bSigned then -128 ≤ W r k ∧ W r k ≤ 127 else 0 ≤ W r k ∧ W r k ≤ 255)
    (hx : ∀ k, if aSigned then -128 ≤ x k ∧ x k ≤ 127 else 0 ≤ x k ∧ x k ≤ 255)
    (m : Fin 16) :
    vdot4HalfLaneActWtInt aSigned bSigned x W (wave32Lane 0 m) = halfDot8Int W x 0 m ∧
    vdot4HalfLaneActWtInt aSigned bSigned x W (wave32Lane 1 m) = halfDot8Int W x 1 m ∧
    permlanex16Mask 0x76543210#32 0xFEDCBA98#32
      (vdot4HalfLaneActWtInt aSigned bSigned x W) (wave32Lane 0 m) = halfDot8Int W x 1 m ∧
    vdot4HalfLaneActWtBv32 aSigned bSigned x W (wave32Lane 0 m) =
      bv32OfSigned (halfDot8Int W x 0 m) ∧
    (vdot4HalfLaneActWtBv32 aSigned bSigned x W (wave32Lane 0 m)).toInt = halfDot8Int W x 0 m ∧
    vdot4HalfLaneActWtBv32 aSigned bSigned x W (wave32Lane 1 m) =
      bv32OfSigned (halfDot8Int W x 1 m) ∧
    (vdot4HalfLaneActWtBv32 aSigned bSigned x W (wave32Lane 1 m)).toInt = halfDot8Int W x 1 m ∧
    permlanex16Mask 0x76543210#32 0xFEDCBA98#32
      (vdot4HalfLaneActWtBv32 aSigned bSigned x W) (wave32Lane 0 m) =
      bv32OfSigned (halfDot8Int W x 1 m) := by
  have hRow : ∀ h : Fin 2,
      vdot4HalfRowActWtInt aSigned bSigned x W h m = halfDot8Int W x h m ∧
      vdot4HalfRowActWtBv32 aSigned bSigned x W h m = bv32OfSigned (halfDot8Int W x h m) ∧
      (vdot4HalfRowActWtBv32 aSigned bSigned x W h m).toInt = halfDot8Int W x h m := by
    intro h
    have hP := sudot4Pair_pack8_exact aSigned bSigned
      (fun j => x ⟨8 * h.val + j.val, by omega⟩)
      (fun j => W m ⟨8 * h.val + j.val, by omega⟩)
      (fun j => hx _) (fun j => hW m _)
    have hComm : finSum 8 (fun j : Fin 8 =>
        x ⟨8 * h.val + j.val, by omega⟩ * W m ⟨8 * h.val + j.val, by omega⟩) =
        halfDot8Int W x h m := by
      unfold halfDot8Int
      apply finSum_congr
      intro j
      exact Int.mul_comm _ _
    dsimp only [] at hP
    rw [hComm] at hP
    exact hP
  have hL0 : vdot4HalfLaneActWtInt aSigned bSigned x W (wave32Lane 0 m) = halfDot8Int W x 0 m := by
    unfold vdot4HalfLaneActWtInt
    rw [wave32Half_wave32Lane 0 m, wave32Row_wave32Lane 0 m]
    exact (hRow 0).1
  have hL1 : vdot4HalfLaneActWtInt aSigned bSigned x W (wave32Lane 1 m) = halfDot8Int W x 1 m := by
    unfold vdot4HalfLaneActWtInt
    rw [wave32Half_wave32Lane 1 m, wave32Row_wave32Lane 1 m]
    exact (hRow 1).1
  have hmLt : m.val < 16 := m.isLt
  have hPermInt : permlanex16Mask 0x76543210#32 0xFEDCBA98#32
      (vdot4HalfLaneActWtInt aSigned bSigned x W) (wave32Lane 0 m) = halfDot8Int W x 1 m := by
    rw [permlanex16_0x76543210_0xFEDCBA98_exact]
    have hLane1 : wave32Lane ⟨1 - (wave32Half (wave32Lane 0 m)).val, by dsimp [wave32Half]; omega⟩
        (wave32Row (wave32Lane 0 m)) = wave32Lane 1 m := by
      apply Fin.ext
      simp [wave32Lane, wave32Half, wave32Row]
      omega
    rw [hLane1, hL1]
  have hB0 : vdot4HalfLaneActWtBv32 aSigned bSigned x W (wave32Lane 0 m) =
      bv32OfSigned (halfDot8Int W x 0 m) := by
    unfold vdot4HalfLaneActWtBv32
    rw [wave32Half_wave32Lane 0 m, wave32Row_wave32Lane 0 m]
    exact (hRow 0).2.1
  have hB0Int : (vdot4HalfLaneActWtBv32 aSigned bSigned x W (wave32Lane 0 m)).toInt =
      halfDot8Int W x 0 m := by
    unfold vdot4HalfLaneActWtBv32
    rw [wave32Half_wave32Lane 0 m, wave32Row_wave32Lane 0 m]
    exact (hRow 0).2.2
  have hB1 : vdot4HalfLaneActWtBv32 aSigned bSigned x W (wave32Lane 1 m) =
      bv32OfSigned (halfDot8Int W x 1 m) := by
    unfold vdot4HalfLaneActWtBv32
    rw [wave32Half_wave32Lane 1 m, wave32Row_wave32Lane 1 m]
    exact (hRow 1).2.1
  have hB1Int : (vdot4HalfLaneActWtBv32 aSigned bSigned x W (wave32Lane 1 m)).toInt =
      halfDot8Int W x 1 m := by
    unfold vdot4HalfLaneActWtBv32
    rw [wave32Half_wave32Lane 1 m, wave32Row_wave32Lane 1 m]
    exact (hRow 1).2.2
  have hPermBv : permlanex16Mask 0x76543210#32 0xFEDCBA98#32
      (vdot4HalfLaneActWtBv32 aSigned bSigned x W) (wave32Lane 0 m) =
      bv32OfSigned (halfDot8Int W x 1 m) := by
    rw [permlanex16_0x76543210_0xFEDCBA98_exact]
    have hLane1 : wave32Lane ⟨1 - (wave32Half (wave32Lane 0 m)).val, by dsimp [wave32Half]; omega⟩
        (wave32Row (wave32Lane 0 m)) = wave32Lane 1 m := by
      apply Fin.ext
      simp [wave32Lane, wave32Half, wave32Row]
      omega
    rw [hLane1, hB1]
  exact ⟨hL0, hL1, hPermInt, hB0, hB0Int, hB1, hB1Int, hPermBv⟩

theorem wmma16x16x16Iu8Hw_masked_vb_col0_exact (aSigned bSigned : Bool)
    (W : Fin 16 → Fin 16 → Int) (x : Fin 16 → Int)
    (hW : ∀ r k, if bSigned then -128 ≤ W r k ∧ W r k ≤ 127 else 0 ≤ W r k ∧ W r k ≤ 255)
    (hx : ∀ k, if aSigned then -128 ≤ x k ∧ x k ≤ 127 else 0 ≤ x k ∧ x k ≤ 255)
    (va : Fin 32 → BitVec 32 × BitVec 32)
    (hVaRow0 : ∀ kh : Fin 2, va (wave32Lane kh 0) =
      pack8BytesPair aSigned (fun j => x ⟨8 * kh.val + j.val, by omega⟩))
    (h : Fin 2) (m : Fin 16) :
    let vbMasked := maskWaveHalfBv32Pair h (wmmaWtVb bSigned W)
    wmma16x16x16Iu8HwLaneElemInt aSigned bSigned va vbMasked (wave32Lane 0 m) 0 =
      halfDot8Int W x h m ∧
    wmma16x16x16Iu8HwLaneElemBv32 aSigned bSigned va vbMasked (wave32Lane 0 m) 0 =
      bv32OfSigned (halfDot8Int W x h m) ∧
    (wmma16x16x16Iu8HwLaneElemBv32 aSigned bSigned va vbMasked (wave32Lane 0 m) 0).toInt =
      halfDot8Int W x h m := by
  dsimp only []
  have hActive : ∀ kh : Fin 2,
      (if kh = h then
        (pack8BytesPair aSigned (fun j => x ⟨8 * kh.val + j.val, by omega⟩),
         wmmaWtVb bSigned W (wave32Lane kh m))
       else (pack8BytesPair aSigned (fun j => x ⟨8 * kh.val + j.val, by omega⟩), (0#32, 0#32))).2 =
      maskWaveHalfBv32Pair h (wmmaWtVb bSigned W) (wave32Lane kh m) := by
    intro kh
    unfold maskWaveHalfBv32Pair wave32Lane
    dsimp only []
    have hDiv : (kh.val * 16 + m.val) / 16 = kh.val := by omega
    rw [hDiv]
    by_cases hEq : kh = h
    · subst hEq; simp
    · have hNe : kh.val ≠ h.val := fun hv => hEq (Fin.ext hv)
      simp [hEq, hNe]
  have hPair := sudot4Pair_pack8_exact aSigned bSigned
    (fun j => x ⟨8 * h.val + j.val, by omega⟩)
    (fun j => W m ⟨8 * h.val + j.val, by omega⟩)
    (fun j => hx _) (fun j => hW m _)
  have hComm : finSum 8 (fun j : Fin 8 =>
      x ⟨8 * h.val + j.val, by omega⟩ * W m ⟨8 * h.val + j.val, by omega⟩) =
      halfDot8Int W x h m := by
    unfold halfDot8Int
    apply finSum_congr; intro j; exact Int.mul_comm _ _
  dsimp only [] at hPair
  rw [hComm] at hPair
  have hWmWtEq : ∀ kh : Fin 2, wmmaWtVb bSigned W (wave32Lane kh m) =
      pack8BytesPair bSigned (fun j => W m ⟨8 * kh.val + j.val, by omega⟩) := by
    intro kh
    unfold wmmaWtVb
    apply congrArg (pack8BytesPair bSigned)
    funext j
    rw [wave32Row_wave32Lane kh m]
    congr 1
    exact Fin.ext (by dsimp only []; rw [wave32Half_wave32Lane kh m])
  have hTermInt : ∀ kh : Fin 2,
      sudot4PairInt aSigned (va (wave32Lane kh 0)) bSigned
        (maskWaveHalfBv32Pair h (wmmaWtVb bSigned W) (wave32Lane kh m)) =
      if kh = h then halfDot8Int W x h m else 0 := by
    intro kh
    have hDiv : (wave32Lane kh m).val / 16 = kh.val := by
      unfold wave32Lane; dsimp only []; omega
    unfold maskWaveHalfBv32Pair
    rw [hDiv]
    by_cases hEq : kh = h
    · subst hEq
      simp only [↓reduceIte]
      rw [hVaRow0 kh, hWmWtEq kh]
      exact hPair.1
    · have hNe : kh.val ≠ h.val := fun hv => hEq (Fin.ext hv)
      simp only [hEq, hNe, ↓reduceIte]
      exact (sudot4Pair_zero_right aSigned bSigned _).1
  have hTermBv : ∀ kh : Fin 2,
      sudot4PairBv32 aSigned (va (wave32Lane kh 0)) bSigned
        (maskWaveHalfBv32Pair h (wmmaWtVb bSigned W) (wave32Lane kh m)) =
      if kh = h then bv32OfSigned (halfDot8Int W x h m) else 0#32 := by
    intro kh
    have hDiv : (wave32Lane kh m).val / 16 = kh.val := by
      unfold wave32Lane; dsimp only []; omega
    unfold maskWaveHalfBv32Pair
    rw [hDiv]
    by_cases hEq : kh = h
    · subst hEq
      simp only [↓reduceIte]
      rw [hVaRow0 kh, hWmWtEq kh]
      exact hPair.2.1
    · have hNe : kh.val ≠ h.val := fun hv => hEq (Fin.ext hv)
      simp only [hEq, hNe, ↓reduceIte]
      exact (sudot4Pair_zero_right aSigned bSigned _).2
  have hLane0Div : (wave32Lane 0 m).val / 16 = 0 := by unfold wave32Lane; dsimp only []; omega
  have hLane0Mod : (wave32Lane 0 m).val % 16 = m.val := by unfold wave32Lane; dsimp only []; omega
  have hColEq : (⟨(wave32Lane 0 m).val % 16, by omega⟩ : Fin 16) = m := Fin.ext hLane0Mod
  have hRowEq : (⟨(wave32Lane 0 m).val / 16 * 8 + (0 : Fin 8).val, by omega⟩ : Fin 16) = 0 :=
    Fin.ext (by dsimp only []; rw [hLane0Div]; rfl)
  have hInt : wmma16x16x16Iu8HwLaneElemInt aSigned bSigned va
      (maskWaveHalfBv32Pair h (wmmaWtVb bSigned W)) (wave32Lane 0 m) 0 = halfDot8Int W x h m := by
    unfold wmma16x16x16Iu8HwLaneElemInt
    dsimp only []
    rw [hColEq, hRowEq]
    simp only [finSum]
    rw [hTermInt ⟨0, by decide⟩, hTermInt ⟨1, by decide⟩]
    by_cases hh0 : h.val = 0
    · have h0 : h = 0 := Fin.ext hh0
      subst h0; simp
    · have h1 : h = 1 := Fin.ext (by have := h.isLt; omega)
      subst h1; simp
  have hBv : wmma16x16x16Iu8HwLaneElemBv32 aSigned bSigned va
      (maskWaveHalfBv32Pair h (wmmaWtVb bSigned W)) (wave32Lane 0 m) 0 =
      bv32OfSigned (halfDot8Int W x h m) := by
    unfold wmma16x16x16Iu8HwLaneElemBv32
    dsimp only []
    rw [hColEq, hRowEq]
    simp only [finSumBv32]
    have h0Bv := hTermBv ⟨0, by decide⟩
    have h1Bv := hTermBv ⟨1, by decide⟩
    change (0#32 + sudot4PairBv32 aSigned (va (wave32Lane ⟨0, by decide⟩ 0)) bSigned
        (maskWaveHalfBv32Pair h (wmmaWtVb bSigned W) (wave32Lane ⟨0, by decide⟩ m))) +
      sudot4PairBv32 aSigned (va (wave32Lane ⟨1, by decide⟩ 0)) bSigned
        (maskWaveHalfBv32Pair h (wmmaWtVb bSigned W) (wave32Lane ⟨1, by decide⟩ m)) =
      bv32OfSigned (halfDot8Int W x h m)
    rw [h0Bv, h1Bv]
    by_cases hh0 : h.val = 0
    · have h0 : h = 0 := Fin.ext hh0
      subst h0; simp
    · have h1 : h = 1 := Fin.ext (by have := h.isLt; omega)
      subst h1; simp
  have hDotBound : (halfDot8Int W x h m).natAbs ≤ 520200 := by
    have hb := dotN_natAbs_bound 8
      (fun j => W m ⟨8 * h.val + j.val, by omega⟩)
      (fun j => x ⟨8 * h.val + j.val, by omega⟩)
      255 255
      (fun j => by have := hW m ⟨8 * h.val + j.val, by omega⟩; cases bSigned <;> simp at this <;> omega)
      (fun j => by have := hx ⟨8 * h.val + j.val, by omega⟩; cases aSigned <;> simp at this <;> omega)
    unfold halfDot8Int; unfold dotN at hb; omega
  have hNoOvf : (wmma16x16x16Iu8HwLaneElemBv32 aSigned bSigned va
      (maskWaveHalfBv32Pair h (wmmaWtVb bSigned W)) (wave32Lane 0 m) 0).toInt =
      halfDot8Int W x h m := by
    rw [hBv]
    exact bv32OfSigned_toInt_exact _ (by omega) (by omega)
  exact ⟨hInt, hBv, hNoOvf⟩

theorem wmma16x16Int_masked_half_exact (W X : Fin 16 → Fin 16 → Int) (h : Fin 2) (m : Fin 16) :
    wmma16x16Int (wMaskHalf h W) X m 0 = halfDot8Int W (fun k => X k 0) h m ∧
    wmma16x16Int W (xMaskHalf h X) m 0 = halfDot8Int W (fun k => X k 0) h m ∧
    ((∀ k c, c ≠ 0 → X k c = 0) → ∀ c : Fin 16, c ≠ 0 →
      wmma16x16Int (wMaskHalf h W) X m c = 0 ∧
      wmma16x16Int W (xMaskHalf h X) m c = 0) := by
  have hSplitW : wmma16x16Int (wMaskHalf h W) X m 0 = halfDot8Int W (fun k => X k 0) h m := by
    unfold wmma16x16Int dotN halfDot8Int wMaskHalf
    have hSplit := finSum_split_add 8 8 (fun k : Fin 16 =>
      (if k.val / 8 = h.val then W m k else 0) * X k 0)
    change finSum 16 _ = _ at hSplit
    rw [hSplit]
    rcases h with ⟨hv, hLt⟩
    match hv with
    | 0 =>
      have h0 : finSum 8 (fun i : Fin 8 =>
          (if i.val / 8 = 0 then W m ⟨i.val, by omega⟩ else 0) * X ⟨i.val, by omega⟩ 0) =
          finSum 8 (fun j : Fin 8 => W m ⟨8 * 0 + j.val, by omega⟩ * X ⟨8 * 0 + j.val, by omega⟩ 0) := by
        apply finSum_congr; intro j
        have hd : j.val / 8 = 0 := by omega
        simp [hd]
      have h1 : finSum 8 (fun i : Fin 8 =>
          (if (8 + i.val) / 8 = 0 then W m ⟨8 + i.val, by omega⟩ else 0) * X ⟨8 + i.val, by omega⟩ 0) = 0 := by
        have hz : (fun i : Fin 8 =>
            (if (8 + i.val) / 8 = 0 then W m ⟨8 + i.val, by omega⟩ else 0) *
              X ⟨8 + i.val, by omega⟩ 0) = (fun _ => 0) := by
          funext i; have hd : (8 + i.val) / 8 ≠ 0 := by omega
          rw [ite_of_neg hd, Int.zero_mul]
        rw [hz, finSum_zero]
      rw [h0, h1, Int.add_zero]
    | 1 =>
      have h0 : finSum 8 (fun i : Fin 8 =>
          (if i.val / 8 = 1 then W m ⟨i.val, by omega⟩ else 0) * X ⟨i.val, by omega⟩ 0) = 0 := by
        have hz : (fun i : Fin 8 =>
            (if i.val / 8 = 1 then W m ⟨i.val, by omega⟩ else 0) * X ⟨i.val, by omega⟩ 0) =
            (fun _ => 0) := by
          funext i; have hd : i.val / 8 ≠ 1 := by omega
          simp [hd]
        rw [hz, finSum_zero]
      have h1 : finSum 8 (fun i : Fin 8 =>
          (if (8 + i.val) / 8 = 1 then W m ⟨8 + i.val, by omega⟩ else 0) * X ⟨8 + i.val, by omega⟩ 0) =
          finSum 8 (fun j : Fin 8 => W m ⟨8 * 1 + j.val, by omega⟩ * X ⟨8 * 1 + j.val, by omega⟩ 0) := by
        apply finSum_congr; intro j
        have hd : (8 + j.val) / 8 = 1 := by omega
        simp [hd]
      rw [h0, h1, Int.zero_add]
    | _ + 2 => omega
  have hEqX : wmma16x16Int W (xMaskHalf h X) m 0 = wmma16x16Int (wMaskHalf h W) X m 0 := by
    unfold wmma16x16Int dotN
    apply finSum_congr; intro k
    unfold wMaskHalf xMaskHalf
    by_cases hk : k.val / 8 = h.val <;> simp [hk]
  refine ⟨hSplitW, hEqX.trans hSplitW, ?_⟩
  intro hXRest c hcNe
  constructor
  · unfold wmma16x16Int dotN
    have hz : (fun k : Fin 16 => wMaskHalf h W m k * X k c) = (fun _ => 0) := by
      funext k; rw [hXRest k c hcNe, Int.mul_zero]
    rw [hz, finSum_zero]
  · unfold wmma16x16Int dotN
    have hz : (fun k : Fin 16 => W m k * xMaskHalf h X k c) = (fun _ => 0) := by
      funext k; unfold xMaskHalf; rw [hXRest k c hcNe]; split <;> simp
    rw [hz, finSum_zero]

theorem rneI64Exp2ToF32FastBits_eq_encodeExactFp32FromInt (z exp2 : Int)
    (hZLt : z.natAbs < 2 ^ 24)
    (hExpRange : z = 0 ∨
      (1 ≤ exp2 + 127 + ((bitLen z.natAbs - 1 : Nat) : Int) ∧
       exp2 + 127 + ((bitLen z.natAbs - 1 : Nat) : Int) ≤ 254)) :
    rneI64Exp2ToF32FastBits z exp2 = encodeExactFp32FromInt z exp2 := by
  by_cases hz0 : z = 0
  · subst hz0
    have hZ0 : ((0 : Int) == 0) = true := rfl
    rw [rneI64Exp2ToF32FastBits, encodeExactFp32FromInt, ite_of_pos hZ0, ite_of_pos hZ0]
  · have hMagPos : 0 < z.natAbs := Int.natAbs_pos.mpr hz0
    have hExpBounds : 1 ≤ exp2 + 127 + ((bitLen z.natAbs - 1 : Nat) : Int) ∧
        exp2 + 127 + ((bitLen z.natAbs - 1 : Nat) : Int) ≤ 254 := by
      rcases hExpRange with h0 | hB
      · exact False.elim (hz0 h0)
      · exact hB
    have hBitLenLe24 : bitLen z.natAbs ≤ 24 := bitLen_le_of_lt_two_pow 24 z.natAbs hZLt
    have hBitLenPos : 1 ≤ bitLen z.natAbs := by
      rw [bitLen]
      have hNe0 : z.natAbs ≠ 0 := by omega
      simp only [hNe0, ↓reduceIte]
      omega
    let k : Nat := bitLen z.natAbs - 1
    have hkLe23 : k ≤ 23 := by dsimp [k]; omega
    have hPowLower : 2 ^ k ≤ z.natAbs := by
      by_cases hGe : 2 ^ k ≤ z.natAbs
      · exact hGe
      · exfalso
        have hLeK := bitLen_le_of_lt_two_pow k z.natAbs (by omega)
        dsimp [k] at hLeK
        omega
    have hPowUpper : z.natAbs < 2 ^ (k + 1) :=
      bitLen_upper_lt_two_pow (k + 1) z.natAbs (by dsimp [k]; omega)
    have hMagLt64 : z.natAbs < 2 ^ 64 := by
      have : 2 ^ 24 < 2 ^ 64 := by decide
      omega
    have hBitLenEq : bitLen z.natAbs = k + 1 := bitLen_eq_of_two_pow_range k z.natAbs hPowLower hPowUpper
    have hClz : clz64 (BitVec.ofNat 64 z.natAbs) = 63 - k := by
      unfold clz64
      rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hMagLt64, hBitLenEq]
      omega
    have hShiftLt64 : z.natAbs * 2 ^ (63 - k) < 2 ^ 64 := by
      have h1 : z.natAbs * 2 ^ (63 - k) < 2 ^ (k + 1) * 2 ^ (63 - k) :=
        Nat.mul_lt_mul_of_pos_right hPowUpper (Nat.two_pow_pos (63 - k))
      have hExp : 2 ^ (k + 1) * 2 ^ (63 - k) = 2 ^ 64 := by
        rw [← Nat.pow_add]; congr 1; omega
      omega
    have hm64Eq : ((z.natAbs <<< (63 - k)) &&& 0xFFFFFFFFFFFFFFFF) = z.natAbs * 2 ^ (63 - k) := by
      have hMask : (0xFFFFFFFFFFFFFFFF : Nat) = 2 ^ 64 - 1 := rfl
      rw [Nat.shiftLeft_eq, hMask, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hShiftLt64]
    have hShiftSplit : 2 ^ (63 - k) = 2 ^ (30 - k) * 2 ^ 33 := by
      rw [← Nat.pow_add]; congr 1; omega
    have hRem33 : (z.natAbs * 2 ^ (63 - k)) &&& 0x1FFFFFFFF = 0 := by
      have hMask : (0x1FFFFFFFF : Nat) = 2 ^ 33 - 1 := rfl
      rw [hMask, Nat.and_two_pow_sub_one_eq_mod, hShiftSplit, ← Nat.mul_assoc]
      exact Nat.mul_mod_left _ (2 ^ 33)
    have hm31Eq : (z.natAbs * 2 ^ (63 - k)) >>> 33 = z.natAbs * 2 ^ (30 - k) := by
      rw [Nat.shiftRight_eq_div_pow, hShiftSplit, ← Nat.mul_assoc,
          Nat.mul_div_cancel _ (by decide : 0 < 2 ^ 33)]
    have hm31Split : z.natAbs * 2 ^ (30 - k) = (z.natAbs * 2 ^ (23 - k)) * 128 := by
      have hPow30 : 2 ^ (30 - k) = 2 ^ (23 - k) * 128 := by
        have h128 : (128 : Nat) = 2 ^ 7 := by decide
        rw [h128, ← Nat.pow_add]; congr 1; omega
      rw [hPow30, Nat.mul_assoc]
    have heNormEq : exp2 + (190 - ((63 - k : Nat) : Int)) = exp2 + 127 + (k : Int) := by
      omega
    have heBiasedEq : Int.toNat (exp2 + 127 + (k : Int) - 1) =
        (exp2 + 127 + (k : Int)).toNat - 1 := by
      omega
    let sig24 := z.natAbs * 2 ^ (23 - k)
    have hSigLo : 2 ^ 23 ≤ sig24 := by
      change 2 ^ 23 ≤ z.natAbs * 2 ^ (23 - k)
      have hPow23 : 2 ^ 23 = 2 ^ k * 2 ^ (23 - k) := by rw [← Nat.pow_add]; congr 1; omega
      rw [hPow23]
      exact Nat.mul_le_mul_right _ hPowLower
    have hSigHi : sig24 < 2 ^ 24 := by
      change z.natAbs * 2 ^ (23 - k) < 2 ^ 24
      have hPow24 : 2 ^ 24 = 2 ^ (k + 1) * 2 ^ (23 - k) := by rw [← Nat.pow_add]; congr 1; omega
      rw [hPow24]
      exact Nat.mul_lt_mul_of_pos_right hPowUpper (Nat.two_pow_pos (23 - k))
    have hBiasLt128 : ((1 <<< (7 - 1)) - 1) + (((sig24 * 128) >>> 7) &&& 1) < 128 := by
      have h1 : ((sig24 * 128) >>> 7) &&& 1 ≤ 1 := by
        have : (1 : Nat) = 2 ^ 1 - 1 := rfl
        rw [this, Nat.and_two_pow_sub_one_eq_mod]
        exact Nat.le_of_lt_succ (Nat.mod_lt _ (by decide))
      have h63 : (1 <<< (7 - 1)) - 1 = 63 := by decide
      omega
    have hqEq : ((sig24 * 128 + (((1 <<< (7 - 1)) - 1) + (((sig24 * 128) >>> 7) &&& 1))) >>> 7) = sig24 := by
      rw [Nat.shiftRight_eq_div_pow]
      have h2_7 : (2 ^ 7 : Nat) = 128 := by decide
      have hBiasLt128' : ((1 <<< (7 - 1)) - 1) + (((128 * sig24) >>> 7) &&& 1) < 128 := by
        rw [Nat.mul_comm 128 sig24]; exact hBiasLt128
      rw [h2_7, Nat.mul_comm sig24 128, Nat.mul_add_div (by decide : 0 < 128),
          Nat.div_eq_of_lt hBiasLt128', Nat.add_zero]
    let eBiased := (exp2 + 127 + (k : Int)).toNat
    let frac23 := sig24 - 2 ^ 23
    have hFracLt : frac23 < 2 ^ 23 := by
      have h24 : (2 ^ 24 : Nat) = 2 * 2 ^ 23 := by decide
      dsimp [frac23]; omega
    have hCombEq : (eBiased - 1) <<< 23 + sig24 = eBiased * 2 ^ 23 + frac23 := by
      rw [Nat.shiftLeft_eq]
      have he1 : 1 ≤ eBiased := by dsimp [eBiased]; omega
      have hSucc : eBiased = (eBiased - 1) + 1 := by omega
      have hMul : (eBiased - 1) * 2 ^ 23 + 2 ^ 23 = eBiased * 2 ^ 23 := by
        calc (eBiased - 1) * 2 ^ 23 + 2 ^ 23
            = ((eBiased - 1) + 1) * 2 ^ 23 := by rw [Nat.succ_mul]
          _ = eBiased * 2 ^ 23 := by rw [← hSucc]
      dsimp [frac23]
      omega
    have hCombLt : eBiased * 2 ^ 23 + frac23 < 0x7F800000 := by
      have heLe : eBiased ≤ 254 := by dsimp [eBiased]; omega
      have h0x : (0x7F800000 : Nat) = 255 * 2 ^ 23 := by decide
      rw [h0x]
      have h1 : eBiased * 2 ^ 23 + frac23 < (eBiased + 1) * 2 ^ 23 := by
        rw [Nat.succ_mul]; omega
      have h2 : (eBiased + 1) * 2 ^ 23 ≤ 255 * 2 ^ 23 := Nat.mul_le_mul_right _ (by omega)
      exact Nat.lt_of_lt_of_le h1 h2
    have hZBeq : (z == 0) = false := beq_false_of_ne hz0
    have hZNeFalse : ¬ ((z == 0) = true) := by simp [hZBeq]
    have hMax0 : max (1 - (exp2 + 127 + (k : Int))) 0 = 0 := by omega
    have hNotNeg24 : ¬ (exp2 + 127 + (k : Int) ≤ -24) := by omega
    have hGe1 : exp2 + 127 + (k : Int) ≥ 1 := by omega
    have hNotGt254 : ¬ (exp2 + 127 + (k : Int) > 254) := by omega
    have hNotGe : ¬ (eBiased * 2 ^ 23 + frac23 ≥ 0x7F800000) := Nat.not_le.mpr hCombLt
    have hNotOr : ¬ (exp2 + 127 + (k : Int) > 254 ∨ eBiased * 2 ^ 23 + frac23 ≥ 0x7F800000) := by
      rintro (hA | hB)
      · exact hNotGt254 hA
      · exact hNotGe hB
    have hSub0 : min (Int.toNat 0) 24 = 0 := rfl
    have hAdd0 : (7 + 0 : Nat) = 7 := rfl
    have hNe0R : ((0 : Nat) != 0) = false := rfl
    have hFalseNotTrue : ¬ (false = true) := by decide
    have hLhsEq : rneI64Exp2ToF32FastBits z exp2 =
        (if z < 0 then 0x80000000 else 0) ||| (eBiased * 2 ^ 23 + frac23) := by
      unfold rneI64Exp2ToF32FastBits
      rw [ite_of_neg hZNeFalse]
      dsimp only []
      rw [hClz, hm64Eq, hRem33, hm31Eq, hNe0R]
      rw [ite_of_neg hFalseNotTrue, Nat.or_zero, heNormEq, hMax0, hSub0, hAdd0]
      rw [hm31Split, ite_of_neg hNotNeg24, hqEq, ite_of_pos hGe1, heBiasedEq, hCombEq, ite_of_neg hNotOr]
    have hRhsEq : encodeExactFp32FromInt z exp2 =
        packFloatBits 8 23 (if z < 0 then 1 else 0) eBiased frac23 := by
      unfold encodeExactFp32FromInt
      rw [ite_of_neg hZNeFalse]
    rw [hLhsEq, hRhsEq]
    have hPack0 : packFloatBits 8 23 0 eBiased frac23 = eBiased * 2 ^ 23 + frac23 := by
      have h := (packFloatBits_eq_shift_or 8 23 0 eBiased frac23 (by omega) hFracLt).2
      simpa using h
    have hPack1 : packFloatBits 8 23 1 eBiased frac23 = 0x80000000 ||| (eBiased * 2 ^ 23 + frac23) := by
      have h := (packFloatBits_eq_shift_or 8 23 1 eBiased frac23 (by omega) hFracLt).2
      have hMulPow : (1 * 2 ^ 8 + eBiased) * 2 ^ 23 + frac23 =
          0x80000000 + (eBiased * 2 ^ 23 + frac23) := by
        rw [Nat.add_mul, Nat.mul_assoc]
        have hP : 2 ^ 8 * 2 ^ 23 = 0x80000000 := by decide
        rw [Nat.one_mul, hP, Nat.add_assoc]
      have hSumLt31 : eBiased * 2 ^ 23 + frac23 < 2 ^ 31 := by
        have h0x : (0x7F800000 : Nat) < 2 ^ 31 := by decide
        omega
      have hOr := shiftLeft_or_eq_mul_add 1 (eBiased * 2 ^ 23 + frac23) 31 hSumLt31
      have h1Shl : (1 <<< 31 : Nat) = 0x80000000 := by decide
      rw [h1Shl] at hOr
      rw [hMulPow] at h
      omega
    by_cases hzNeg : z < 0
    · simp only [hzNeg, ↓reduceIte, hPack1]
    · simp only [hzNeg, ↓reduceIte, hPack0, Nat.zero_or]

/-- **Primary Theorem 5 (`rdna4_halfwave_8col_vdot_eq_masked_wmma_col0`):**
    Complete formalization of half-wave `8`-column equivalence in
    `run_fused_gemv_prequant_gptq_gidx_rdna4` (`gpu_amd/rdna4/gemv/gemv_prequant_vdot.hpp`):
    1. **Unmerged `N = 1` `sudot4(va0, vb0, 0) + sudot4(va1, vb1, 0)` + `permlanex16`:**
       Computes the exact `8`-column integer dot of `cols 0..7` in `lane m` (`half = 0`) and
       `cols 8..15` in `lane (m + 16)` (`half = 1`, delivered to `lane m` via
       `permlanex16Mask 0x76543210#32 0xFEDCBA98#32`) over BOTH `Int` and `BitVec 32` (with
       `0` `i32` overflow: `|dot8| <= 520,200 < 2^31`) across all `4` `(aSigned, bSigned)` sign
       combinations,
    2. **Half-Wave Masked `N > 1` `v_wmma_i32_16x16x16_iu8` & `wmma16x16Int` Column-`0` Equivalence:**
       Masking `vb` by half-wave (`vb_h0 = if lane < 16 then vb else 0` for `half = 0`,
       `vb_h1 = if lane >= 16 then vb else 0` for `half = 1`) in `wmma16x16x16Iu8HwLaneElem*`
       (`c_out[0]` of `lane m`) AND masking `wMaskHalf`/`xMaskHalf` in `wmma16x16Int` (`N > 1`,
       token in col `0` with cols `1..15` zero-padded or broadcast) produces the identical
       `8`-column integer dot across all `4` `(aSigned, bSigned)` combinations (`Int` & `BitVec 32`),
    3. **Identical Multi-Limb `StickyAccI64` & `FP32` RNE Word `p8[s]` (`+0.0f` on Zero):**
       Across arbitrary `nLimbs` weight limbs and `act_p` peel passes, `N = 1` unmerged
       `sudot4` (+ `permlanex16` for `half = 1`) and `N > 1` half-wave masked `WMMA` produce
       identical `StickyAccI64` states and bit-identical `FP32` RNE words `p8[s]`
       (`rneI64Exp2ToF32FastBits`, matching `encodeExactFp32FromInt` on `24`-bit normals with
       `0x00000000` `+0.0f` on zero). -/
theorem rdna4_halfwave_8col_vdot_eq_masked_wmma_col0 :
    -- (1) Unmerged `sudot4` (`N = 1`, `Int` & `BitVec 32`) + `permlanex16` across all 4 sign modes
    (∀ (aSigned bSigned : Bool) (W : Fin 16 → Fin 16 → Int) (x : Fin 16 → Int),
      (∀ r k, if bSigned then -128 ≤ W r k ∧ W r k ≤ 127 else 0 ≤ W r k ∧ W r k ≤ 255) →
      (∀ k, if aSigned then -128 ≤ x k ∧ x k ≤ 127 else 0 ≤ x k ∧ x k ≤ 255) →
      ∀ m : Fin 16,
        vdot4HalfLaneActWtInt aSigned bSigned x W (wave32Lane 0 m) = halfDot8Int W x 0 m ∧
        vdot4HalfLaneActWtInt aSigned bSigned x W (wave32Lane 1 m) = halfDot8Int W x 1 m ∧
        permlanex16Mask 0x76543210#32 0xFEDCBA98#32
          (vdot4HalfLaneActWtInt aSigned bSigned x W) (wave32Lane 0 m) = halfDot8Int W x 1 m ∧
        vdot4HalfLaneActWtBv32 aSigned bSigned x W (wave32Lane 0 m) =
          bv32OfSigned (halfDot8Int W x 0 m) ∧
        (vdot4HalfLaneActWtBv32 aSigned bSigned x W (wave32Lane 0 m)).toInt = halfDot8Int W x 0 m ∧
        permlanex16Mask 0x76543210#32 0xFEDCBA98#32
          (vdot4HalfLaneActWtBv32 aSigned bSigned x W) (wave32Lane 0 m) =
          bv32OfSigned (halfDot8Int W x 1 m) ∧
        (permlanex16Mask 0x76543210#32 0xFEDCBA98#32
          (vdot4HalfLaneActWtBv32 aSigned bSigned x W) (wave32Lane 0 m)).toInt =
          halfDot8Int W x 1 m) ∧
    -- (2) Half-wave masked `vb` in `WMMA` `c_out[0]` (`lane m`) & `wmma16x16Int` col-`0` equivalence
    ((∀ (aSigned bSigned : Bool) (W : Fin 16 → Fin 16 → Int) (x : Fin 16 → Int),
        (∀ r k, if bSigned then -128 ≤ W r k ∧ W r k ≤ 127 else 0 ≤ W r k ∧ W r k ≤ 255) →
        (∀ k, if aSigned then -128 ≤ x k ∧ x k ≤ 127 else 0 ≤ x k ∧ x k ≤ 255) →
        ∀ (va : Fin 32 → BitVec 32 × BitVec 32),
          (∀ kh : Fin 2, va (wave32Lane kh 0) =
            pack8BytesPair aSigned (fun j => x ⟨8 * kh.val + j.val, by omega⟩)) →
        ∀ (h : Fin 2) (m : Fin 16),
          let vbMasked := maskWaveHalfBv32Pair h (wmmaWtVb bSigned W)
          wmma16x16x16Iu8HwLaneElemInt aSigned bSigned va vbMasked (wave32Lane 0 m) 0 =
            (if h = 0 then vdot4HalfLaneActWtInt aSigned bSigned x W (wave32Lane 0 m)
             else permlanex16Mask 0x76543210#32 0xFEDCBA98#32
                    (vdot4HalfLaneActWtInt aSigned bSigned x W) (wave32Lane 0 m)) ∧
          wmma16x16x16Iu8HwLaneElemBv32 aSigned bSigned va vbMasked (wave32Lane 0 m) 0 =
            (if h = 0 then vdot4HalfLaneActWtBv32 aSigned bSigned x W (wave32Lane 0 m)
             else permlanex16Mask 0x76543210#32 0xFEDCBA98#32
                    (vdot4HalfLaneActWtBv32 aSigned bSigned x W) (wave32Lane 0 m)) ∧
          (wmma16x16x16Iu8HwLaneElemBv32 aSigned bSigned va vbMasked (wave32Lane 0 m) 0).toInt =
            halfDot8Int W x h m) ∧
     (∀ (W X : Fin 16 → Fin 16 → Int) (h : Fin 2) (m : Fin 16),
        wmma16x16Int (wMaskHalf h W) X m 0 = halfDot8Int W (fun k => X k 0) h m ∧
        wmma16x16Int W (xMaskHalf h X) m 0 = halfDot8Int W (fun k => X k 0) h m ∧
        ((∀ k c, c ≠ 0 → X k c = 0) → ∀ c : Fin 16, c ≠ 0 →
          wmma16x16Int (wMaskHalf h W) X m c = 0 ∧
          wmma16x16Int W (xMaskHalf h X) m c = 0))) ∧
    -- (3) Multi-limb `StickyAccI64` & `FP32` RNE word `p8[s]` equality (`+0.0f` `0x00000000` on zero)
    ((∀ (nLimbs : Nat) (bSigned : Bool)
        (WLimbs : Fin nLimbs → Fin 16 → Fin 16 → Int) (xB2 xB1 xB0 : Fin 16 → Int)
        (vaB2 vaB1 vaB0 : Fin 32 → BitVec 32 × BitVec 32),
        (∀ ul r k, if (if ul.val = 0 then bSigned else false)
            then -128 ≤ WLimbs ul r k ∧ WLimbs ul r k ≤ 127
            else 0 ≤ WLimbs ul r k ∧ WLimbs ul r k ≤ 255) →
        (∀ k, -128 ≤ xB2 k ∧ xB2 k ≤ 127) →
        (∀ k, 0 ≤ xB1 k ∧ xB1 k ≤ 255) →
        (∀ k, 0 ≤ xB0 k ∧ xB0 k ≤ 255) →
        (∀ kh : Fin 2,
          vaB2 (wave32Lane kh 0) = pack8BytesPair true (fun j => xB2 ⟨8 * kh.val + j.val, by omega⟩) ∧
          vaB1 (wave32Lane kh 0) = pack8BytesPair false (fun j => xB1 ⟨8 * kh.val + j.val, by omega⟩) ∧
          vaB0 (wave32Lane kh 0) = pack8BytesPair false (fun j => xB0 ⟨8 * kh.val + j.val, by omega⟩)) →
        ∀ (skipB1 b0Any : Bool) (h : Fin 2) (m : Fin 16)
          (stickyLift : Int → Int × Int) (toF32 : Int × Int → Nat),
        let n1RowDot := evalLimbsRowDot8 nLimbs
          (fun ul => if h = 0
            then vdot4HalfLaneActWtInt true (if ul.val = 0 then bSigned else false) xB2 (WLimbs ul) (wave32Lane 0 m)
            else permlanex16Mask 0x76543210#32 0xFEDCBA98#32
              (vdot4HalfLaneActWtInt true (if ul.val = 0 then bSigned else false) xB2 (WLimbs ul)) (wave32Lane 0 m))
          (fun ul => if h = 0
            then vdot4HalfLaneActWtInt false (if ul.val = 0 then bSigned else false) xB1 (WLimbs ul) (wave32Lane 0 m)
            else permlanex16Mask 0x76543210#32 0xFEDCBA98#32
              (vdot4HalfLaneActWtInt false (if ul.val = 0 then bSigned else false) xB1 (WLimbs ul)) (wave32Lane 0 m))
          (fun ul => if h = 0
            then vdot4HalfLaneActWtInt false (if ul.val = 0 then bSigned else false) xB0 (WLimbs ul) (wave32Lane 0 m)
            else permlanex16Mask 0x76543210#32 0xFEDCBA98#32
              (vdot4HalfLaneActWtInt false (if ul.val = 0 then bSigned else false) xB0 (WLimbs ul)) (wave32Lane 0 m))
          skipB1 b0Any
        let wmmaRowDot := evalLimbsRowDot8 nLimbs
          (fun ul => wmma16x16x16Iu8HwLaneElemInt true (if ul.val = 0 then bSigned else false)
            vaB2 (maskWaveHalfBv32Pair h (wmmaWtVb (if ul.val = 0 then bSigned else false) (WLimbs ul)))
            (wave32Lane 0 m) 0)
          (fun ul => wmma16x16x16Iu8HwLaneElemInt false (if ul.val = 0 then bSigned else false)
            vaB1 (maskWaveHalfBv32Pair h (wmmaWtVb (if ul.val = 0 then bSigned else false) (WLimbs ul)))
            (wave32Lane 0 m) 0)
          (fun ul => wmma16x16x16Iu8HwLaneElemInt false (if ul.val = 0 then bSigned else false)
            vaB0 (maskWaveHalfBv32Pair h (wmmaWtVb (if ul.val = 0 then bSigned else false) (WLimbs ul)))
            (wave32Lane 0 m) 0)
          skipB1 b0Any
        n1RowDot = wmmaRowDot ∧
        stickyLift n1RowDot = stickyLift wmmaRowDot ∧
        toF32 (stickyLift n1RowDot) = toF32 (stickyLift wmmaRowDot)) ∧
     (∀ exp2 : Int, rneI64Exp2ToF32FastBits 0 exp2 = 0 ∧ encodeExactFp32FromInt 0 exp2 = 0) ∧
     (∀ z exp2 : Int, z.natAbs < 2 ^ 24 →
        (z = 0 ∨ (1 ≤ exp2 + 127 + ((bitLen z.natAbs - 1 : Nat) : Int) ∧
                  exp2 + 127 + ((bitLen z.natAbs - 1 : Nat) : Int) ≤ 254)) →
        rneI64Exp2ToF32FastBits z exp2 = encodeExactFp32FromInt z exp2)) := by
  refine ⟨?_, ⟨?_, wmma16x16Int_masked_half_exact⟩, ⟨?_, fun _ => ⟨rfl, rfl⟩, rneI64Exp2ToF32FastBits_eq_encodeExactFp32FromInt⟩⟩
  · intro aSigned bSigned W x hW hx m
    have hV := vdot4Half_unmerged_exact aSigned bSigned W x hW hx m
    have hPermToInt : (permlanex16Mask 0x76543210#32 0xFEDCBA98#32
        (vdot4HalfLaneActWtBv32 aSigned bSigned x W) (wave32Lane 0 m)).toInt = halfDot8Int W x 1 m := by
      rw [permlanex16_0x76543210_0xFEDCBA98_exact]
      have hLane1 : wave32Lane ⟨1 - (wave32Half (wave32Lane 0 m)).val, by dsimp [wave32Half]; omega⟩
          (wave32Row (wave32Lane 0 m)) = wave32Lane 1 m := by
        have hmLt : m.val < 16 := m.isLt
        apply Fin.ext; simp [wave32Lane, wave32Half, wave32Row]; omega
      rw [hLane1]
      exact hV.2.2.2.2.2.2.1
    exact ⟨hV.1, hV.2.1, hV.2.2.1, hV.2.2.2.1, hV.2.2.2.2.1, hV.2.2.2.2.2.2.2, hPermToInt⟩
  · intro aSigned bSigned W x hW hx va hVaRow0 h m
    have hWmma := wmma16x16x16Iu8Hw_masked_vb_col0_exact aSigned bSigned W x hW hx va hVaRow0 h m
    have hV := vdot4Half_unmerged_exact aSigned bSigned W x hW hx m
    dsimp only [] at hWmma ⊢
    refine ⟨?_, ?_, hWmma.2.2⟩
    · rw [hWmma.1]
      rcases h with ⟨hv, hLt⟩
      match hv with
      | 0 => exact hV.1.symm
      | 1 => exact hV.2.2.1.symm
      | _ + 2 => omega
    · rw [hWmma.2.1]
      rcases h with ⟨hv, hLt⟩
      match hv with
      | 0 => exact hV.2.2.2.1.symm
      | 1 => exact hV.2.2.2.2.2.2.2.symm
      | _ + 2 => omega
  · intro nLimbs bSigned WLimbs xB2 xB1 xB0 vaB2 vaB1 vaB0 hW hB2 hB1 hB0 hVa
      skipB1 b0Any h m stickyLift toF32
    dsimp only []
    have hEq2 : (fun ul : Fin nLimbs =>
        if h = 0
        then vdot4HalfLaneActWtInt true (if ul.val = 0 then bSigned else false) xB2 (WLimbs ul) (wave32Lane 0 m)
        else permlanex16Mask 0x76543210#32 0xFEDCBA98#32
          (vdot4HalfLaneActWtInt true (if ul.val = 0 then bSigned else false) xB2 (WLimbs ul)) (wave32Lane 0 m)) =
        (fun ul : Fin nLimbs =>
          wmma16x16x16Iu8HwLaneElemInt true (if ul.val = 0 then bSigned else false)
            vaB2 (maskWaveHalfBv32Pair h (wmmaWtVb (if ul.val = 0 then bSigned else false) (WLimbs ul)))
            (wave32Lane 0 m) 0) := by
      funext ul
      have hWm := (wmma16x16x16Iu8Hw_masked_vb_col0_exact true (if ul.val = 0 then bSigned else false)
        (WLimbs ul) xB2 (hW ul) hB2 vaB2 (fun kh => (hVa kh).1) h m).1
      have hVd := vdot4Half_unmerged_exact true (if ul.val = 0 then bSigned else false)
        (WLimbs ul) xB2 (hW ul) hB2 m
      rw [hWm]
      split
      · next h0 => subst h0; exact hVd.1
      · have h1 : h = 1 := by rcases h with ⟨hv, hLt⟩; apply Fin.ext; omega
        subst h1; exact hVd.2.2.1
    have hEq1 : (fun ul : Fin nLimbs =>
        if h = 0
        then vdot4HalfLaneActWtInt false (if ul.val = 0 then bSigned else false) xB1 (WLimbs ul) (wave32Lane 0 m)
        else permlanex16Mask 0x76543210#32 0xFEDCBA98#32
          (vdot4HalfLaneActWtInt false (if ul.val = 0 then bSigned else false) xB1 (WLimbs ul)) (wave32Lane 0 m)) =
        (fun ul : Fin nLimbs =>
          wmma16x16x16Iu8HwLaneElemInt false (if ul.val = 0 then bSigned else false)
            vaB1 (maskWaveHalfBv32Pair h (wmmaWtVb (if ul.val = 0 then bSigned else false) (WLimbs ul)))
            (wave32Lane 0 m) 0) := by
      funext ul
      have hWm := (wmma16x16x16Iu8Hw_masked_vb_col0_exact false (if ul.val = 0 then bSigned else false)
        (WLimbs ul) xB1 (hW ul) hB1 vaB1 (fun kh => (hVa kh).2.1) h m).1
      have hVd := vdot4Half_unmerged_exact false (if ul.val = 0 then bSigned else false)
        (WLimbs ul) xB1 (hW ul) hB1 m
      rw [hWm]
      split
      · next h0 => subst h0; exact hVd.1
      · have h1 : h = 1 := by rcases h with ⟨hv, hLt⟩; apply Fin.ext; omega
        subst h1; exact hVd.2.2.1
    have hEq0 : (fun ul : Fin nLimbs =>
        if h = 0
        then vdot4HalfLaneActWtInt false (if ul.val = 0 then bSigned else false) xB0 (WLimbs ul) (wave32Lane 0 m)
        else permlanex16Mask 0x76543210#32 0xFEDCBA98#32
          (vdot4HalfLaneActWtInt false (if ul.val = 0 then bSigned else false) xB0 (WLimbs ul)) (wave32Lane 0 m)) =
        (fun ul : Fin nLimbs =>
          wmma16x16x16Iu8HwLaneElemInt false (if ul.val = 0 then bSigned else false)
            vaB0 (maskWaveHalfBv32Pair h (wmmaWtVb (if ul.val = 0 then bSigned else false) (WLimbs ul)))
            (wave32Lane 0 m) 0) := by
      funext ul
      have hWm := (wmma16x16x16Iu8Hw_masked_vb_col0_exact false (if ul.val = 0 then bSigned else false)
        (WLimbs ul) xB0 (hW ul) hB0 vaB0 (fun kh => (hVa kh).2.2) h m).1
      have hVd := vdot4Half_unmerged_exact false (if ul.val = 0 then bSigned else false)
        (WLimbs ul) xB0 (hW ul) hB0 m
      rw [hWm]
      split
      · next h0 => subst h0; exact hVd.1
      · have h1 : h = 1 := by rcases h with ⟨hv, hLt⟩; apply Fin.ext; omega
        subst h1; exact hVd.2.2.1
    have hDot : evalLimbsRowDot8 nLimbs
        (fun ul => if h = 0
          then vdot4HalfLaneActWtInt true (if ul.val = 0 then bSigned else false) xB2 (WLimbs ul) (wave32Lane 0 m)
          else permlanex16Mask 0x76543210#32 0xFEDCBA98#32
            (vdot4HalfLaneActWtInt true (if ul.val = 0 then bSigned else false) xB2 (WLimbs ul)) (wave32Lane 0 m))
        (fun ul => if h = 0
          then vdot4HalfLaneActWtInt false (if ul.val = 0 then bSigned else false) xB1 (WLimbs ul) (wave32Lane 0 m)
          else permlanex16Mask 0x76543210#32 0xFEDCBA98#32
            (vdot4HalfLaneActWtInt false (if ul.val = 0 then bSigned else false) xB1 (WLimbs ul)) (wave32Lane 0 m))
        (fun ul => if h = 0
          then vdot4HalfLaneActWtInt false (if ul.val = 0 then bSigned else false) xB0 (WLimbs ul) (wave32Lane 0 m)
          else permlanex16Mask 0x76543210#32 0xFEDCBA98#32
            (vdot4HalfLaneActWtInt false (if ul.val = 0 then bSigned else false) xB0 (WLimbs ul)) (wave32Lane 0 m))
        skipB1 b0Any =
        evalLimbsRowDot8 nLimbs
          (fun ul => wmma16x16x16Iu8HwLaneElemInt true (if ul.val = 0 then bSigned else false)
            vaB2 (maskWaveHalfBv32Pair h (wmmaWtVb (if ul.val = 0 then bSigned else false) (WLimbs ul)))
            (wave32Lane 0 m) 0)
          (fun ul => wmma16x16x16Iu8HwLaneElemInt false (if ul.val = 0 then bSigned else false)
            vaB1 (maskWaveHalfBv32Pair h (wmmaWtVb (if ul.val = 0 then bSigned else false) (WLimbs ul)))
            (wave32Lane 0 m) 0)
          (fun ul => wmma16x16x16Iu8HwLaneElemInt false (if ul.val = 0 then bSigned else false)
            vaB0 (maskWaveHalfBv32Pair h (wmmaWtVb (if ul.val = 0 then bSigned else false) (WLimbs ul)))
            (wave32Lane 0 m) 0)
          skipB1 b0Any := by
      rw [hEq2, hEq1, hEq0]
    exact ⟨hDot, congrArg stickyLift hDot, congrArg (fun d => toF32 (stickyLift d)) hDot⟩

/-! ## 6. `p8_seq32_w4seq` Non-Contracted Reduction Schedule & Closed Non-`-0.0` `FP32` Invariant -/

/-- Closed `32`-bit `FP32` invariant excluding `-0.0` (`0x80000000`) and signaling `NaN`s:
    every finite/infinite float except `-0.0`, plus every quiet `NaN` (`bit 22 = 1`). -/
def ValidNonNegZeroFp32 (u : Nat) : Prop :=
  u < 2 ^ 32 ∧ u ≠ 0x80000000 ∧ ((u &&& 0x7FFFFFFF) ≤ 0x7F800000 ∨ (u &&& 0x00400000) = 0x00400000)

theorem validNonNegZeroFp32_zero : ValidNonNegZeroFp32 0 := by
  refine ⟨by decide, by decide, Or.inl (by decide)⟩

theorem encodeExactFp32FromInt_validNonNegZero (z exp2 : Int)
    (hZLt : z.natAbs < 2 ^ 24)
    (hExpRange : z = 0 ∨
      (1 ≤ exp2 + 127 + ((bitLen z.natAbs - 1 : Nat) : Int) ∧
       exp2 + 127 + ((bitLen z.natAbs - 1 : Nat) : Int) ≤ 254)) :
    ValidNonNegZeroFp32 (encodeExactFp32FromInt z exp2) := by
  have hEx := encodeExactFp32FromInt_exact z exp2 hZLt hExpRange
  dsimp only [] at hEx
  by_cases hz0 : z = 0
  · rw [hEx.2.1 hz0]
    exact validNonNegZeroFp32_zero
  · have hPos := hEx.2.2 hz0
    have hExpEq := hPos.2.2.2.1
    have heLe := hPos.2.1
    have hMask31 : (0x7FFFFFFF : Nat) = 2 ^ 31 - 1 := rfl
    let raw := encodeExactFp32FromInt z exp2
    have hRawLt : raw < 2 ^ 32 := hEx.1
    have hDecomp : raw = extractSign 8 23 raw * 2 ^ 31 +
        (extractExp 8 23 raw * 2 ^ 23 + extractMan 23 raw) := by
      have hF := (packFloatBits_extract_bijection 8 23).1 raw (by
        have h32 : 2 ^ (1 + 8 + 23) = 2 ^ 32 := by decide
        rw [h32]; exact hRawLt)
      have hEq := (packFloatBits_eq_shift_or 8 23 (extractSign 8 23 raw) (extractExp 8 23 raw)
        (extractMan 23 raw) hF.2.1 hF.2.2.1).2
      rw [hF.2.2.2] at hEq
      have hMulPow : (extractSign 8 23 raw * 2 ^ 8 + extractExp 8 23 raw) * 2 ^ 23 =
          extractSign 8 23 raw * 2 ^ 31 + extractExp 8 23 raw * 2 ^ 23 := by
        rw [Nat.add_mul, Nat.mul_assoc]
      conv => lhs; rw [hEq, hMulPow, Nat.add_assoc]
    have hMagEq : raw &&& 0x7FFFFFFF = extractExp 8 23 raw * 2 ^ 23 + extractMan 23 raw := by
      have hF := (packFloatBits_extract_bijection 8 23).1 raw (by
        have h32 : 2 ^ (1 + 8 + 23) = 2 ^ 32 := by decide
        rw [h32]; exact hRawLt)
      have hMagLt : extractExp 8 23 raw * 2 ^ 23 + extractMan 23 raw < 2 ^ 31 := by
        have heLt256 : extractExp 8 23 raw < 256 := hF.2.1
        have hmLt : extractMan 23 raw < 2 ^ 23 := hF.2.2.1
        have h2_31 : (2 ^ 31 : Nat) = 256 * 2 ^ 23 := by decide
        rw [h2_31]
        have h1 : extractExp 8 23 raw * 2 ^ 23 + extractMan 23 raw < (extractExp 8 23 raw + 1) * 2 ^ 23 := by
          rw [Nat.succ_mul]; omega
        have h2 : (extractExp 8 23 raw + 1) * 2 ^ 23 ≤ 256 * 2 ^ 23 := Nat.mul_le_mul_right _ (by omega)
        exact Nat.lt_of_lt_of_le h1 h2
      conv => lhs; rw [hMask31, Nat.and_two_pow_sub_one_eq_mod, hDecomp,
          Nat.mul_comm (extractSign 8 23 raw) (2 ^ 31), Nat.mul_add_mod_self_left,
          Nat.mod_eq_of_lt hMagLt]
    have hMagLo : 0x00800000 ≤ raw &&& 0x7FFFFFFF := by
      rw [hMagEq, hExpEq]
      have h1 : 1 ≤ (exp2 + 127 + ((bitLen z.natAbs - 1 : Nat) : Int)).toNat := hPos.1
      have hMul : 1 * 2 ^ 23 ≤ (exp2 + 127 + ((bitLen z.natAbs - 1 : Nat) : Int)).toNat * 2 ^ 23 :=
        Nat.mul_le_mul_right _ h1
      have h08 : (0x00800000 : Nat) = 1 * 2 ^ 23 := by decide
      rw [h08]
      exact Nat.le_trans hMul (Nat.le_add_right _ _)
    have hMagHi : raw &&& 0x7FFFFFFF ≤ 0x7F800000 := by
      have hF := (packFloatBits_extract_bijection 8 23).1 raw (by
        have h32 : 2 ^ (1 + 8 + 23) = 2 ^ 32 := by decide
        rw [h32]; exact hRawLt)
      rw [hMagEq, hExpEq]
      have h7F8 : (0x7F800000 : Nat) = 255 * 2 ^ 23 := by decide
      rw [h7F8]
      have hmLt := hF.2.2.1
      have h1 : (exp2 + 127 + ((bitLen z.natAbs - 1 : Nat) : Int)).toNat * 2 ^ 23 + extractMan 23 raw <
          ((exp2 + 127 + ((bitLen z.natAbs - 1 : Nat) : Int)).toNat + 1) * 2 ^ 23 := by
        rw [Nat.succ_mul]; omega
      have h2 : ((exp2 + 127 + ((bitLen z.natAbs - 1 : Nat) : Int)).toNat + 1) * 2 ^ 23 ≤ 255 * 2 ^ 23 :=
        Nat.mul_le_mul_right _ (by omega)
      exact Nat.le_of_lt (Nat.lt_of_lt_of_le h1 h2)
    have hNeNeg0 : raw ≠ 0x80000000 := by
      intro hEq
      rw [hEq] at hMagLo
      have hBad : (0x80000000 &&& 0x7FFFFFFF : Nat) = 0 := by decide
      rw [hBad] at hMagLo
      omega
    exact ⟨hRawLt, hNeNeg0, Or.inl hMagHi⟩

theorem ieeeF32AddBits_add0_helpers (x : Nat) (hxLt : x < 2 ^ 32)
    (hmPos : 0 < x &&& 0x7FFFFFFF) (hmLt : x &&& 0x7FFFFFFF < 0x7F800000) :
    let m := x &&& 0x7FFFFFFF
    let s := x &&& 0x80000000
    let sigHi := (if m < 0x00800000 then m &&& 0x007FFFFF else 0x00800000 ||| (m &&& 0x007FFFFF)) <<< 3
    let eHi : Int := if m < 0x00800000 then -126 else ((m >>> 23 : Nat) : Int) - 127
    let lz := clz32 (BitVec.ofNat 32 (sigHi ||| 1))
    let needLsh := Int.toNat (max ((lz : Int) - 5) 0)
    let maxLsh := Int.toNat (max (eHi + 126) 0)
    let lsh := min needLsh maxLsh
    let sum27 := if lz == 4 then (sigHi >>> 1) ||| (sigHi &&& 1) else sigHi <<< lsh
    let eRes : Int := if lz == 4 then eHi + 1 else eHi - (lsh : Int)
    let q24 := (sum27 + 3 + ((sum27 >>> 3) &&& 1)) >>> 3
    let expAdd := if -126 ≤ eRes ∧ eRes ≤ 127 then (Int.toNat (eRes + 126)) <<< 23 else 0
    let comb := expAdd + q24
    let finiteMag := if eRes > 127 ∨ comb ≥ 0x7F800000 then 0x7F800000 else comb
    sigHi ≠ 0 ∧ s ||| finiteMag = x := by
  dsimp only []
  let m := x &&& 0x7FFFFFFF
  let s := x &&& 0x80000000
  have hxSplit : s ||| m = x := by
    apply Nat.eq_of_testBit_eq
    intro i
    dsimp [s, m]
    simp only [Nat.testBit_or, Nat.testBit_and]
    by_cases hi31 : i = 31
    · subst hi31
      have hb0 : (0x80000000 : Nat).testBit 31 = true := by decide
      have hb1 : (0x7FFFFFFF : Nat).testBit 31 = false := by decide
      rw [hb0, hb1]; simp
    · by_cases hiLt : i < 31
      · have h31 : Nat.testBit 0x80000000 i = false := by
          have : (0x80000000 : Nat) = 1 <<< 31 := by decide
          rw [this, Nat.testBit_shiftLeft]
          simp [show ¬(31 ≤ i) by omega]
        have h7f : Nat.testBit 0x7FFFFFFF i = true := by
          have : (0x7FFFFFFF : Nat) = 2 ^ 31 - 1 := rfl
          rw [this, Nat.testBit_two_pow_sub_one]; simp [hiLt]
        rw [h31, h7f]; simp
      · have hGe32 : 32 ≤ i := by omega
        have hxF : x.testBit i = false :=
          Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hxLt (Nat.pow_le_pow_right (by decide : 0 < 2) hGe32))
        rw [hxF]; simp
  by_cases hmSub : m < 0x00800000
  · have hMask23 : m &&& 0x007FFFFF = m := by
      have h23 : (0x007FFFFF : Nat) = 2 ^ 23 - 1 := rfl
      rw [h23, Nat.and_two_pow_sub_one_eq_mod]
      exact Nat.mod_eq_of_lt hmSub
    have hSigEq : ((if m < 0x00800000 then m &&& 0x007FFFFF else 0x00800000 ||| (m &&& 0x007FFFFF)) <<< 3) =
        m * 8 := by
      simp only [hmSub, ↓reduceIte, hMask23, Nat.shiftLeft_eq]
    have hSumOr1 : (m * 8 ||| 1) = m * 8 + 1 := by
      have hShift : (m <<< 3) ||| 1 = m * 8 + 1 := by
        have h1 : 1 < 2 ^ 3 := by decide
        exact shiftLeft_or_eq_mul_add m 1 3 h1
      rw [Nat.shiftLeft_eq] at hShift
      exact hShift
    have hOrLt26 : m * 8 + 1 < 2 ^ 26 := by
      have h23 : (0x00800000 : Nat) = 2 ^ 23 := by decide
      have h26 : 2 ^ 26 = 2 ^ 23 * 8 := by decide
      omega
    have hOrLt32 : m * 8 + 1 < 2 ^ 32 := by
      have : 2 ^ 26 < 2 ^ 32 := by decide
      omega
    have hBlLe26 : bitLen (m * 8 + 1) ≤ 26 := bitLen_le_of_lt_two_pow 26 (m * 8 + 1) hOrLt26
    have hLzGe6 : 6 ≤ clz32 (BitVec.ofNat 32 (m * 8 ||| 1)) := by
      unfold clz32
      rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega), hSumOr1]
      omega
    have hLzNe4 : (clz32 (BitVec.ofNat 32 (m * 8 ||| 1)) == 4) = false := beq_false_of_ne (by omega)
    have hNotLz4 : ¬ ((clz32 (BitVec.ofNat 32 (m * 8 ||| 1)) == 4) = true) := fun h => by
      rw [hLzNe4] at h; cases h
    have hMaxLsh0 : Int.toNat (max (-126 + 126) 0) = 0 := by decide
    have hBit0Mod : (((m * 8) >>> 3) &&& 1) = m % 2 := by
      rw [Nat.shiftRight_eq_div_pow]
      have hDiv : (m * 8) / 2 ^ 3 = m := by omega
      have h1 : (1 : Nat) = 2 ^ 1 - 1 := rfl
      rw [hDiv, h1, Nat.and_two_pow_sub_one_eq_mod]
    have hQ24 : (m * 8 + 3 + (((m * 8) >>> 3) &&& 1)) >>> 3 = m := by
      rw [hBit0Mod, Nat.shiftRight_eq_div_pow]
      have h8 : (2 ^ 3 : Nat) = 8 := by decide
      have hRemLt8 : 3 + m % 2 < 8 := by omega
      rw [h8, Nat.mul_comm m 8, Nat.add_assoc, Nat.mul_add_div (by decide : 0 < 8),
          Nat.div_eq_of_lt hRemLt8, Nat.add_zero]
    have hmSub' : x &&& 0x7FFFFFFF < 0x00800000 := hmSub
    have heHiEq : (if (x &&& 0x7FFFFFFF) < 0x00800000 then (-126 : Int)
        else (((x &&& 0x7FFFFFFF) >>> 23 : Nat) : Int) - 127) = -126 := ite_of_pos hmSub'
    have hExpAdd0 : (Int.toNat ((-126 : Int) + 126)) <<< 23 = 0 := by decide
    have hSubZero : (-126 : Int) - ((0 : Nat) : Int) = -126 := rfl
    have hExpBounds : (-126 : Int) ≤ -126 ∧ (-126 : Int) ≤ 127 := by omega
    have hNotOr : ¬ ((-126 : Int) > 127 ∨ 0 + m ≥ 0x7F800000) := by omega
    rw [hSigEq, heHiEq, ite_of_neg hNotLz4, ite_of_neg hNotLz4, hMaxLsh0, Nat.min_zero, Nat.shiftLeft_zero]
    rw [hQ24, hSubZero, ite_of_pos hExpBounds, hExpAdd0, ite_of_neg hNotOr, Nat.zero_add]
    exact ⟨by omega, hxSplit⟩
  · have hmGe23 : 0x00800000 ≤ m := Nat.le_of_not_lt hmSub
    let e := m >>> 23
    let man := m &&& 0x007FFFFF
    have hMask23 : (0x007FFFFF : Nat) = 2 ^ 23 - 1 := rfl
    have hManLt : man < 2 ^ 23 := by
      dsimp [man]; rw [hMask23, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_lt m (by decide)
    have hmDecomp : m = e * 2 ^ 23 + man := by
      dsimp [e, man]
      rw [Nat.shiftRight_eq_div_pow, hMask23, Nat.and_two_pow_sub_one_eq_mod]
      have h := Nat.div_add_mod m (2 ^ 23)
      rw [Nat.mul_comm (2 ^ 23)] at h
      exact h.symm
    have hePos : 1 ≤ e := by
      dsimp [e]; rw [Nat.shiftRight_eq_div_pow]
      have h23 : (2 ^ 23 : Nat) = 0x00800000 := by decide
      omega
    have heLe254 : e ≤ 254 := by
      dsimp [e]; rw [Nat.shiftRight_eq_div_pow]
      have h23 : (2 ^ 23 : Nat) = 0x00800000 := by decide
      have h7F8 : (0x7F800000 : Nat) = 255 * 2 ^ 23 := by decide
      omega
    have hOr23 : 0x00800000 ||| man = 2 ^ 23 + man := by
      have hSh : (1 <<< 23) ||| man = 2 ^ 23 + man := by
        have h := shiftLeft_or_eq_mul_add 1 man 23 hManLt
        simpa using h
      exact hSh
    have hSigEq : ((if m < 0x00800000 then man else 0x00800000 ||| man) <<< 3) = (2 ^ 23 + man) * 8 := by
      simp only [hmSub, ↓reduceIte, hOr23, Nat.shiftLeft_eq]
    have hSumOr1 : ((2 ^ 23 + man) * 8 ||| 1) = (2 ^ 23 + man) * 8 + 1 := by
      have h := shiftLeft_or_eq_mul_add (2 ^ 23 + man) 1 3 (by decide)
      rw [Nat.shiftLeft_eq] at h
      exact h
    have hOrLo : 2 ^ 26 ≤ (2 ^ 23 + man) * 8 + 1 := by
      have : (2 ^ 26 : Nat) = 2 ^ 23 * 8 := by decide
      omega
    have hOrHi : (2 ^ 23 + man) * 8 + 1 < 2 ^ 27 := by
      have : (2 ^ 27 : Nat) = (2 ^ 23 + 2 ^ 23) * 8 := by decide
      omega
    have hOrLt32 : (2 ^ 23 + man) * 8 + 1 < 2 ^ 32 := by
      have : 2 ^ 27 < 2 ^ 32 := by decide
      omega
    have hBl27 : bitLen ((2 ^ 23 + man) * 8 + 1) = 27 :=
      bitLen_eq_of_two_pow_range 26 ((2 ^ 23 + man) * 8 + 1) hOrLo hOrHi
    have hLz5 : clz32 (BitVec.ofNat 32 ((2 ^ 23 + man) * 8 ||| 1)) = 5 := by
      unfold clz32
      rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega), hSumOr1, hBl27]
    have hNotLz5 : ¬ ((5 == 4) = true) := by decide
    have hNeed0 : Int.toNat (max (((5 : Nat) : Int) - 5) 0) = 0 := by decide
    have hBit0Mod : ((((2 ^ 23 + man) * 8) >>> 3) &&& 1) = (2 ^ 23 + man) % 2 := by
      rw [Nat.shiftRight_eq_div_pow]
      have hDiv : ((2 ^ 23 + man) * 8) / 2 ^ 3 = 2 ^ 23 + man := by omega
      have h1 : (1 : Nat) = 2 ^ 1 - 1 := rfl
      rw [hDiv, h1, Nat.and_two_pow_sub_one_eq_mod]
    have hQ24 : ((2 ^ 23 + man) * 8 + 3 + ((((2 ^ 23 + man) * 8) >>> 3) &&& 1)) >>> 3 = 2 ^ 23 + man := by
      rw [hBit0Mod, Nat.shiftRight_eq_div_pow]
      have h8 : (2 ^ 3 : Nat) = 8 := by decide
      have hRemLt8 : 3 + (2 ^ 23 + man) % 2 < 8 := by omega
      rw [h8, Nat.mul_comm (2 ^ 23 + man) 8, Nat.add_assoc,
          Nat.mul_add_div (by decide : 0 < 8), Nat.div_eq_of_lt hRemLt8, Nat.add_zero]
    have hmNotSub : ¬ ((x &&& 0x7FFFFFFF) < 0x00800000) := hmSub
    have heHiEq : (if (x &&& 0x7FFFFFFF) < 0x00800000 then (-126 : Int)
        else (((x &&& 0x7FFFFFFF) >>> 23 : Nat) : Int) - 127) = (e : Int) - 127 := ite_of_neg hmNotSub
    have heRange : -126 ≤ ((e : Int) - 127) ∧ ((e : Int) - 127) ≤ 127 := by omega
    have hNotGt : ¬ (((e : Int) - 127) > 127) := by omega
    have heAddEq : Int.toNat (((e : Int) - 127) + 126) = e - 1 := by omega
    have hCombEq : ((e - 1) <<< 23) + (2 ^ 23 + man) = m := by
      rw [Nat.shiftLeft_eq]
      have hSucc : e = (e - 1) + 1 := by omega
      have hMul : (e - 1) * 2 ^ 23 + 2 ^ 23 = e * 2 ^ 23 := by
        calc (e - 1) * 2 ^ 23 + 2 ^ 23
            = ((e - 1) + 1) * 2 ^ 23 := by rw [Nat.succ_mul]
          _ = e * 2 ^ 23 := by rw [← hSucc]
      rw [hmDecomp]
      omega
    have hNotGe : ¬ (m ≥ 0x7F800000) := Nat.not_le.mpr hmLt
    have hNotOr : ¬ ((e : Int) - 127 > 127 ∨ m ≥ 0x7F800000) := fun hOr => by
      rcases hOr with hA | hB
      · exact hNotGt hA
      · exact hNotGe hB
    rw [hSigEq]
    refine ⟨by omega, ?_⟩
    rw [heHiEq, hLz5, ite_of_neg hNotLz5, ite_of_neg hNotLz5, hNeed0, Nat.zero_min, Nat.shiftLeft_zero, hQ24]
    rw [show ((e : Int) - 127) - ((0 : Nat) : Int) = (e : Int) - 127 from Int.sub_zero _]
    rw [ite_of_pos heRange, heAddEq, hCombEq, ite_of_neg hNotOr]
    exact hxSplit

theorem ieeeF32AddBits_left_right_id_of_valid (x : Nat) (hx : ValidNonNegZeroFp32 x) :
    ieeeF32AddBits 0 x = x ∧ ieeeF32AddBits x 0 = x := by
  rcases hx with ⟨hxLt, hxNeNeg0, hxNonSNaN⟩
  let m := x &&& 0x7FFFFFFF
  have hmLt31 : m < 2 ^ 31 := by
    dsimp [m]; rw [show (0x7FFFFFFF : Nat) = 2 ^ 31 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
    exact Nat.mod_lt x (by decide)
  by_cases hm0 : m = 0
  · have hx0 : x = 0 := by
      have hSignLt : x / 2 ^ 31 < 2 := by
        have h2 : 2 ^ 32 = 2 * 2 ^ 31 := by decide
        omega
      have hxDecomp : x = (x / 2 ^ 31) * 2 ^ 31 + m := by
        dsimp [m]; rw [show (0x7FFFFFFF : Nat) = 2 ^ 31 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
        have h := Nat.div_add_mod x (2 ^ 31)
        rw [Nat.mul_comm (2 ^ 31)] at h
        exact h.symm
      have hCases : x / 2 ^ 31 = 0 ∨ x / 2 ^ 31 = 1 := by omega
      rcases hCases with hZ | hO
      · rw [hZ, hm0] at hxDecomp; exact hxDecomp
      · rw [hO, hm0] at hxDecomp
        have h80 : (1 * 2 ^ 31 + 0 : Nat) = 0x80000000 := by decide
        rw [h80] at hxDecomp
        exact False.elim (hxNeNeg0 hxDecomp)
    subst hx0
    exact ⟨by decide, by decide⟩
  · have hmPos : 0 < m := Nat.pos_of_ne_zero hm0
    have h0LtX : 0 < x &&& 0x7FFFFFFF := hmPos
    have hNotXLt0 : ¬ ((x &&& 0x7FFFFFFF) < 0) := Nat.not_lt_zero _
    have hxMask32 : x &&& 0xFFFFFFFF = x := by
      rw [show (0xFFFFFFFF : Nat) = 2 ^ 32 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
      exact Nat.mod_eq_of_lt hxLt
    by_cases hmGt : m > 0x7F800000
    · have hQ : (x &&& 0x00400000) = 0x00400000 := by
        rcases hxNonSNaN with hLe | hQ
        · exact False.elim (by omega)
        · exact hQ
      have hOrQ : ((x ||| 0x00400000) &&& 0xFFFFFFFF) = x := by
        rw [or_eq_left_of_and_eq_right x 0x00400000 hQ, hxMask32]
      have hmGt' : (x &&& 0x7FFFFFFF) > 0x7F800000 := hmGt
      have hNot0Gt : ¬ ((0 : Nat) > 0x7F800000) := by decide
      have hMa0 : (0 &&& 0x7FFFFFFF : Nat) = 0 := rfl
      have hLeft : ieeeF32AddBits 0 x = x := by
        unfold ieeeF32AddBits
        dsimp only []
        simp only [hMa0, h0LtX, hmGt', hNot0Gt, ↓reduceIte, hOrQ]
      have hRight : ieeeF32AddBits x 0 = x := by
        unfold ieeeF32AddBits
        dsimp only []
        simp only [hMa0, hNotXLt0, hmGt', ↓reduceIte, hOrQ]
      exact ⟨hLeft, hRight⟩
    · by_cases hmInf : m = 0x7F800000
      · have hNotGt' : ¬ ((x &&& 0x7FFFFFFF) > 0x7F800000) := hmGt
        have hmInf' : ((x &&& 0x7FFFFFFF) == 0x7F800000) = true := beq_iff_eq.mpr hmInf
        have hNotInf0 : ((0 : Nat) == 0x7F800000) = false := rfl
        have hMa0 : (0 &&& 0x7FFFFFFF : Nat) = 0 := rfl
        have hLeft : ieeeF32AddBits 0 x = x := by
          unfold ieeeF32AddBits
          dsimp only []
          simp only [hMa0, h0LtX, hNotGt', hmInf', hNotInf0, ↓reduceIte,
                     Bool.false_eq_true, false_and, hxMask32]
        have hRight : ieeeF32AddBits x 0 = x := by
          unfold ieeeF32AddBits
          dsimp only []
          simp only [hMa0, hNotXLt0, hNotGt', hmInf', hNotInf0, ↓reduceIte,
                     Bool.false_eq_true, false_and, hxMask32]
        exact ⟨hLeft, hRight⟩
      · have hmLt : m < 0x7F800000 := by omega
        have hHelp := ieeeF32AddBits_add0_helpers x hxLt hmPos hmLt
        have hNotGt' : ¬ ((x &&& 0x7FFFFFFF) > 0x7F800000) := hmGt
        have hNeInf' : ((x &&& 0x7FFFFFFF) == 0x7F800000) = false := beq_false_of_ne hmInf
        have hSigNe0 : ((if (x &&& 0x7FFFFFFF) < 0x00800000
            then (x &&& 0x7FFFFFFF) &&& 0x007FFFFF
            else 0x00800000 ||| ((x &&& 0x7FFFFFFF) &&& 0x007FFFFF)) <<< 3 == 0) = false :=
          beq_false_of_ne hHelp.1
        have hMa0 : (0 &&& 0x7FFFFFFF : Nat) = 0 := rfl
        have h0Lt23 : (0 : Nat) < 0x00800000 := by decide
        have hIf0 : ∀ (c : Prop) [Decidable c], (if c then (0 : Nat) else 0) = 0 := fun _ _ => by
          split <;> rfl
        have hCastOr : ∀ n : Nat, ((n : BitVec 32) ||| 1) = BitVec.ofNat 32 (n ||| 1) := by
          intro n
          apply BitVec.eq_of_toNat_eq
          apply Nat.eq_of_testBit_eq
          intro i
          simp [BitVec.toNat_or, Nat.testBit_or]
        have hRem0 : ∀ a : Nat, (0 &&& a) = 0 := Nat.zero_and
        have hSubAdd0 : ∀ (sig : Nat) (c : Bool), (if c = true then sig - 0 else sig + 0) = sig := by
          intro sig c; cases c <;> simp
        have hLeft : ieeeF32AddBits 0 x = x := by
          unfold ieeeF32AddBits
          dsimp only []
          simp only [hMa0, h0LtX, hNotGt', hNeInf', h0Lt23, hRem0, Nat.zero_shiftLeft,
                     Nat.zero_shiftRight, hIf0, hCastOr, hSubAdd0, hSigNe0, bne_self_eq_false,
                     Bool.false_eq_true, ↓reduceIte, Nat.or_zero]
          exact hHelp.2
        have hRight : ieeeF32AddBits x 0 = x := by
          unfold ieeeF32AddBits
          dsimp only []
          simp only [hMa0, hNotXLt0, hNotGt', hNeInf', h0Lt23, hRem0, Nat.zero_shiftLeft,
                     Nat.zero_shiftRight, hIf0, hCastOr, hSubAdd0, hSigNe0, bne_self_eq_false,
                     Bool.false_eq_true, ↓reduceIte, Nat.or_zero]
          exact hHelp.2
        exact ⟨hLeft, hRight⟩

private theorem int_natCast_shiftRight_div23 (x : Nat) :
    ((x : Int) >>> (23 : Nat)) = ((x / 2 ^ 23 : Nat) : Int) := by
  have h1 : ((x : Int) >>> (23 : Nat)) = ((x >>> 23 : Nat) : Int) := rfl
  rw [h1, Nat.shiftRight_eq_div_pow]

private theorem ieeeF32AddBits_pack_valid (hi finiteMag : Nat)
    (hHiLt : hi < 2 ^ 32) (hLo : 1 ≤ finiteMag) (hHi : finiteMag ≤ 0x7F800000) :
    ValidNonNegZeroFp32 ((hi &&& 0x80000000) ||| finiteMag) := by
  have hSHiSplit : (hi &&& 0x80000000) = (hi >>> 31) * 2 ^ 31 := by
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_and, (Nat.shiftLeft_eq _ 31).symm, Nat.testBit_shiftLeft]
    by_cases h31 : 31 ≤ i
    · by_cases hEq : i = 31
      · subst hEq
        have hM : (0x80000000 : Nat).testBit 31 = true := by decide
        simp [hM]
      · have hGt31 : 32 ≤ i := by omega
        have hHiF : hi.testBit i = false :=
          Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hHiLt (Nat.pow_le_pow_right (by decide : 0 < 2) hGt31))
        have hMaskF : (0x80000000 : Nat).testBit i = false := by
          have hM : (0x80000000 : Nat) < 2 ^ 32 := by decide
          exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hM (Nat.pow_le_pow_right (by decide : 0 < 2) hGt31))
        have hShF : (hi >>> 31).testBit (i - 31) = false := by
          rw [Nat.testBit_shiftRight]
          have hGe32' : 32 ≤ 31 + (i - 31) := by omega
          exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hHiLt (Nat.pow_le_pow_right (by decide : 0 < 2) hGe32'))
        simp [hMaskF, h31, hShF]
    · have hMaskF : (0x80000000 : Nat).testBit i = false := by
        have hM : (0x80000000 : Nat) = 1 <<< 31 := by decide
        rw [hM, Nat.testBit_shiftLeft]; simp [h31]
      simp [h31, hMaskF]
  have hFinLt31 : finiteMag < 2 ^ 31 := by
    have : (0x7F800000 : Nat) < 2 ^ 31 := by decide
    omega
  have hOrEq : (hi &&& 0x80000000) ||| finiteMag = (hi >>> 31) * 2 ^ 31 + finiteMag := by
    rw [hSHiSplit]
    conv => lhs; lhs; rw [← Nat.shiftLeft_eq]
    exact shiftLeft_or_eq_mul_add (hi >>> 31) finiteMag 31 hFinLt31
  have hResLt : (hi &&& 0x80000000) ||| finiteMag < 2 ^ 32 := by
    have hSignLt : hi >>> 31 < 2 := by
      rw [Nat.shiftRight_eq_div_pow]
      have h2 : 2 ^ 32 = 2 * 2 ^ 31 := by decide
      omega
    have h2 : 2 ^ 32 = 2 * 2 ^ 31 := by decide
    rw [hOrEq]
    omega
  have hResMag : ((hi &&& 0x80000000) ||| finiteMag) &&& 0x7FFFFFFF = finiteMag := by
    rw [show (0x7FFFFFFF : Nat) = 2 ^ 31 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod, hOrEq,
        Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hFinLt31]
  have hResNe : ((hi &&& 0x80000000) ||| finiteMag) ≠ 0x80000000 := by
    intro hEq; rw [hEq] at hResMag
    have hBad : (0x80000000 &&& 0x7FFFFFFF : Nat) = 0 := by decide
    rw [hBad] at hResMag
    omega
  exact ⟨hResLt, hResNe, Or.inl (by rw [hResMag]; exact hHi)⟩

theorem ieeeF32AddBits_preserves_valid (a b : Nat) (ha : ValidNonNegZeroFp32 a) (hb : b < 2 ^ 32) :
    ValidNonNegZeroFp32 (ieeeF32AddBits a b) := by
  rcases ha with ⟨haLt, haNeNeg0, _⟩
  unfold ieeeF32AddBits
  dsimp only []
  let ma0 := a &&& 0x7FFFFFFF
  let mb0 := b &&& 0x7FFFFFFF
  let hi := if ma0 < mb0 then b else a
  let lo := if ma0 < mb0 then a else b
  let mHi := hi &&& 0x7FFFFFFF
  let mLo := lo &&& 0x7FFFFFFF
  let sHi := hi &&& 0x80000000
  have hHiLt : hi < 2 ^ 32 := by dsimp [hi]; split <;> assumption
  have hLoLt : lo < 2 ^ 32 := by dsimp [lo]; split <;> assumption
  have hMHiLt : mHi < 2 ^ 31 := by
    dsimp [mHi]; rw [show (0x7FFFFFFF : Nat) = 2 ^ 31 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
    exact Nat.mod_lt _ (by decide)
  have hMLoLe : mLo ≤ mHi := by
    dsimp [mLo, mHi, lo, hi, ma0, mb0]
    by_cases hLt : a &&& 0x7FFFFFFF < b &&& 0x7FFFFFFF
    · simp only [hLt, ↓reduceIte]; exact Nat.le_of_lt hLt
    · simp only [hLt, ↓reduceIte]; exact Nat.le_of_not_lt hLt
  by_cases hmGt : mHi > 0x7F800000
  · have hmGt' := hmGt
    dsimp only [mHi, hi, ma0, mb0] at hmGt'
    simp only [hmGt', ↓reduceIte]
    let res := ((if ma0 > 0x7F800000 then a else b) ||| 0x00400000) &&& 0xFFFFFFFF
    have hResLt : res < 2 ^ 32 := by
      dsimp [res]; rw [show (0xFFFFFFFF : Nat) = 2 ^ 32 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
      exact Nat.mod_lt _ (by decide)
    have hQ : (res &&& 0x00400000) = 0x00400000 := by
      dsimp [res]
      rw [and_assoc_eq]
      have hM : (0xFFFFFFFF : Nat) &&& 0x00400000 = 0x00400000 := by decide
      rw [hM, or_and_self_right]
    have hNe : res ≠ 0x80000000 := by
      intro hEq; rw [hEq] at hQ
      have hBad : (0x80000000 &&& 0x00400000 : Nat) = 0 := by decide
      rw [hBad] at hQ; exact absurd hQ (by decide)
    exact ⟨hResLt, hNe, Or.inr hQ⟩
  · have hmGt' := hmGt
    dsimp only [mHi, hi, ma0, mb0] at hmGt'
    simp only [hmGt', ↓reduceIte]
    by_cases hmInf : mHi = 0x7F800000
    · have hbInf : (mHi == 0x7F800000) = true := beq_iff_eq.mpr hmInf
      dsimp only [mHi, hi, ma0, mb0] at hbInf
      simp only [hbInf, ↓reduceIte]
      by_cases hInfCond : ((mLo == 0x7F800000) = true ∧ ((((hi ^^^ lo) >>> 31) &&& 1 != 0) = true))
      · dsimp only [mLo, hi, lo, ma0, mb0] at hInfCond
        simp only [hInfCond, and_self, ↓reduceIte]
        refine ⟨by decide, by decide, Or.inr (by decide)⟩
      · dsimp only [mLo, hi, lo, ma0, mb0] at hInfCond
        simp only [hInfCond, ↓reduceIte]
        have hLt : (hi &&& 0xFFFFFFFF) < 2 ^ 32 := by
          rw [show (0xFFFFFFFF : Nat) = 2 ^ 32 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
          exact Nat.mod_lt _ (by decide)
        have hMag : ((hi &&& 0xFFFFFFFF) &&& 0x7FFFFFFF) = 0x7F800000 := by
          rw [and_assoc_eq, show (0xFFFFFFFF : Nat) &&& 0x7FFFFFFF = 0x7FFFFFFF from by decide]
          exact hmInf
        have hNe : (hi &&& 0xFFFFFFFF) ≠ 0x80000000 := by
          intro hEq; rw [hEq] at hMag
          have hBad : (0x80000000 &&& 0x7FFFFFFF : Nat) = 0 := by decide
          rw [hBad] at hMag; exact absurd hMag (by decide)
        exact ⟨hLt, hNe, Or.inl (Nat.le_of_eq hMag)⟩
    · have hmLt : mHi < 0x7F800000 := by omega
      have hbInfFalse : (mHi == 0x7F800000) = false := beq_false_of_ne hmInf
      dsimp only [mHi, hi, ma0, mb0] at hbInfFalse
      simp only [hbInfFalse, Bool.false_eq_true, ↓reduceIte]
      let diffSign := ((hi ^^^ lo) >>> 31) &&& 1
      let sigHi := (if mHi < 0x00800000 then mHi &&& 0x007FFFFF else 0x00800000 ||| (mHi &&& 0x007FFFFF)) <<< 3
      let sigLoRaw := (if mLo < 0x00800000 then mLo &&& 0x007FFFFF else 0x00800000 ||| (mLo &&& 0x007FFFFF)) <<< 3
      let eHi : Int := if mHi < 0x00800000 then -126 else ((mHi >>> 23 : Nat) : Int) - 127
      let eLo : Int := if mLo < 0x00800000 then -126 else ((mLo >>> 23 : Nat) : Int) - 127
      let d : Nat := Int.toNat (eHi - eLo)
      let dClamp := min d 31
      let shiftedLo := if d ≥ 31 then 0 else sigLoRaw >>> dClamp
      let remMask := if d == 0 then 0 else if d ≥ 31 then 0xFFFFFFFF else (1 <<< dClamp) - 1
      let sigLo := shiftedLo ||| (if (sigLoRaw &&& remMask) != 0 then 1 else 0)
      let sum := if diffSign != 0 then sigHi - sigLo else sigHi + sigLo
      by_cases hSum0 : sum = 0
      · have hbSum0 : (sum == 0) = true := beq_iff_eq.mpr hSum0
        dsimp only [sum, diffSign, sigHi, sigLo, shiftedLo, remMask, d, dClamp, eHi, eLo, sigLoRaw, mHi, mLo, hi, lo, ma0, mb0] at hbSum0
        simp only [hbSum0, ↓reduceIte]
        by_cases hDs : diffSign ≠ 0
        · have hbDsPos : (diffSign != 0) = true := bne_iff_ne.mpr hDs
          dsimp only [diffSign, hi, lo, ma0, mb0] at hbDsPos
          simp only [hbDsPos, ↓reduceIte]
          exact validNonNegZeroFp32_zero
        · have hDs0 : diffSign = 0 := Classical.not_not.mp hDs
          have hbDs : (diffSign != 0) = false := by simp [hDs0]
          have hbDs' := hbDs
          dsimp only [diffSign, hi, lo, ma0, mb0] at hbDs'
          simp only [hbDs', Bool.false_eq_true, ↓reduceIte]
          have hSumAdd : sigHi + sigLo = 0 := by
            simpa [sum, hbDs] using hSum0
          have hSigHi0 : sigHi = 0 := by omega
          have hmHiSub : mHi < 0x00800000 := by
            by_cases hmSub : mHi < 0x00800000
            · exact hmSub
            · exfalso
              have hGe' : 0x00800000 ≤ mHi := Nat.le_of_not_lt hmSub
              have hNotSub : ¬ (mHi < 0x00800000) := Nat.not_lt.mpr hGe'
              have hMaskLt : mHi &&& 0x007FFFFF < 2 ^ 23 := by
                rw [show (0x007FFFFF : Nat) = 2 ^ 23 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
                exact Nat.mod_lt _ (by decide)
              have hOrEq : 0x00800000 ||| (mHi &&& 0x007FFFFF) = 2 ^ 23 + (mHi &&& 0x007FFFFF) := by
                have h := shiftLeft_or_eq_mul_add 1 (mHi &&& 0x007FFFFF) 23 hMaskLt
                simpa using h
              have hSigVal : sigHi = (2 ^ 23 + (mHi &&& 0x007FFFFF)) * 8 := by
                dsimp [sigHi]
                simp only [hNotSub, ↓reduceIte, hOrEq, Nat.shiftLeft_eq]
              omega
          have hMaskSub : mHi &&& 0x007FFFFF = mHi := by
            rw [show (0x007FFFFF : Nat) = 2 ^ 23 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
            exact Nat.mod_eq_of_lt hmHiSub
          have hSigVal : sigHi = mHi * 8 := by
            dsimp [sigHi]
            simp only [hmHiSub, ↓reduceIte, hMaskSub, Nat.shiftLeft_eq]
          have hmHi0 : mHi = 0 := by omega
          have hMa0 : ma0 = 0 := by
            dsimp [mHi, hi] at hmHi0
            by_cases hLt : ma0 < mb0 <;> simp [hLt] at hmHi0 <;> omega
          have ha0 : a = 0 := by
            have hSignLt : a / 2 ^ 31 < 2 := by
              have h2 : 2 ^ 32 = 2 * 2 ^ 31 := by decide
              omega
            have haDecomp : a = (a / 2 ^ 31) * 2 ^ 31 + ma0 := by
              dsimp [ma0]
              rw [show (0x7FFFFFFF : Nat) = 2 ^ 31 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
              have h := Nat.div_add_mod a (2 ^ 31)
              rw [Nat.mul_comm (2 ^ 31)] at h
              exact h.symm
            have hCases : a / 2 ^ 31 = 0 ∨ a / 2 ^ 31 = 1 := by omega
            rcases hCases with h0 | h1
            · rw [h0, hMa0] at haDecomp; exact haDecomp
            · rw [h1, hMa0] at haDecomp
              have h80 : (1 * 2 ^ 31 + 0 : Nat) = 0x80000000 := by decide
              rw [h80] at haDecomp
              exact False.elim (haNeNeg0 haDecomp)
          have hZeroBits : (a &&& b &&& 0x80000000) = 0 := by
            rw [ha0]; simp
          rw [hZeroBits]
          exact validNonNegZeroFp32_zero
      · have hbSumFalse : (sum == 0) = false := beq_false_of_ne hSum0
        dsimp only [sum, diffSign, sigHi, sigLo, shiftedLo, remMask, d, dClamp, eHi, eLo, sigLoRaw, mHi, mLo, hi, lo, ma0, mb0] at hbSumFalse
        simp only [hbSumFalse, Bool.false_eq_true, ↓reduceIte]
        have hmHiPos : 0 < mHi := by
          by_cases hmPos : 0 < mHi
          · exact hmPos
          · exfalso
            have hmZ' : mHi = 0 := by omega
            have hmLoZ : mLo = 0 := by omega
            have hSigH0 : sigHi = 0 := by dsimp [sigHi]; rw [hmZ']; decide
            have hSigL0 : sigLo = 0 := by
              have hSLR0 : sigLoRaw = 0 := by dsimp [sigLoRaw]; rw [hmLoZ]; decide
              dsimp [sigLo, shiftedLo]
              rw [hSLR0]
              split <;> simp
            have hSumZ : sum = 0 := by
              dsimp [sum]; rw [hSigH0, hSigL0]; split <;> simp
            exact hSum0 hSumZ
        have hSigBounds : ∀ m : Nat, m < 0x7F800000 →
            let sg := (if m < 0x00800000 then m &&& 0x007FFFFF else 0x00800000 ||| (m &&& 0x007FFFFF)) <<< 3
            (m > 0 → 8 ≤ sg) ∧ sg < 2 ^ 27 ∧ sg % 8 = 0 := by
          intro m hm
          dsimp only []
          by_cases hSub : m < 0x00800000
          · have hM : m &&& 0x007FFFFF = m := by
              rw [show (0x007FFFFF : Nat) = 2 ^ 23 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
              exact Nat.mod_eq_of_lt hSub
            have hEq : ((if m < 0x00800000 then m &&& 0x007FFFFF else 0x00800000 ||| (m &&& 0x007FFFFF)) <<< 3) = m * 8 := by
              simp only [hSub, ↓reduceIte, hM, Nat.shiftLeft_eq]
            rw [hEq]
            have h23 : (0x00800000 : Nat) = 2 ^ 23 := by decide
            have h27 : (2 ^ 27 : Nat) = 2 ^ 24 * 8 := by decide
            refine ⟨fun hp => by omega, by omega, Nat.mul_mod_left m 8⟩
          · have hMLt : m &&& 0x007FFFFF < 2 ^ 23 := by
              rw [show (0x007FFFFF : Nat) = 2 ^ 23 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
              exact Nat.mod_lt _ (by decide)
            have hOrEq : 0x00800000 ||| (m &&& 0x007FFFFF) = 2 ^ 23 + (m &&& 0x007FFFFF) := by
              have h := shiftLeft_or_eq_mul_add 1 (m &&& 0x007FFFFF) 23 hMLt
              simpa using h
            have hEq : ((if m < 0x00800000 then m &&& 0x007FFFFF else 0x00800000 ||| (m &&& 0x007FFFFF)) <<< 3) =
                (2 ^ 23 + (m &&& 0x007FFFFF)) * 8 := by
              simp only [hSub, ↓reduceIte, hOrEq, Nat.shiftLeft_eq]
            rw [hEq]
            have h27 : (2 ^ 27 : Nat) = (2 ^ 23 + 2 ^ 23) * 8 := by decide
            refine ⟨fun _ => by omega, by omega, Nat.mul_mod_left _ 8⟩
        have hBHi := hSigBounds mHi hmLt
        have hBLo := hSigBounds mLo (by omega)
        dsimp only [] at hBHi hBLo
        have hSigHiGe8 : 8 ≤ sigHi := hBHi.1 hmHiPos
        have hSigHiLt27 : sigHi < 2 ^ 27 := hBHi.2.1
        have hSigLoRawLt27 : sigLoRaw < 2 ^ 27 := hBLo.2.1
        have hSigLoRawMod8 : sigLoRaw % 8 = 0 := hBLo.2.2
        have hSigLoRawLe : sigLoRaw ≤ 2 ^ 27 - 8 := by omega
        let lz := clz32 (sum ||| 1)
        let needLsh : Nat := Int.toNat (max ((lz : Int) - 5) 0)
        let maxLsh : Nat := Int.toNat (max (eHi + 126) 0)
        let lsh := min needLsh maxLsh
        let sum27 := if lz == 4 then (sum >>> 1) ||| (sum &&& 1) else sum <<< lsh
        let eRes : Int := if lz == 4 then eHi + 1 else eHi - (lsh : Int)
        let q24 := (sum27 + 3 + ((sum27 >>> 3) &&& 1)) >>> 3
        let expAdd : Nat := if -126 ≤ eRes ∧ eRes ≤ 127 then (Int.toNat (eRes + 126)) <<< 23 else 0
        let comb := expAdd + q24
        let finiteMag := if eRes > 127 ∨ comb ≥ 0x7F800000 then 0x7F800000 else comb
        have hSum27Ge5 : 5 ≤ sum27 := by
          by_cases hDs : diffSign = 0
          · have hbDs : (diffSign != 0) = false := by simp [hDs]
            have hSumAdd : sum = sigHi + sigLo := by dsimp [sum]; simp [hbDs]
            have hSigLoLe : sigLo ≤ 2 ^ 27 - 1 := by
              dsimp [sigLo, shiftedLo]
              by_cases hD31 : d ≥ 31
              · simp only [hD31, ↓reduceIte, Nat.zero_or]
                split <;> omega
              · simp only [hD31, ↓reduceIte]
                have hShLe : sigLoRaw >>> dClamp ≤ sigLoRaw := by
                  rw [Nat.shiftRight_eq_div_pow]
                  exact Nat.div_le_self _ _
                have hOrLe : ∀ x y : Nat, y ≤ 1 → x ||| y ≤ x + 1 := by
                  intro x y hy
                  rcases (by omega : y = 0 ∨ y = 1) with rfl | rfl
                  · simp
                  · rw [nat_or_one_eq]; split <;> omega
                have hOr1 : (sigLoRaw >>> dClamp) ||| (if (sigLoRaw &&& remMask) != 0 then 1 else 0) ≤
                    (sigLoRaw >>> dClamp) + 1 := by
                  apply hOrLe; split <;> omega
                omega
            have hSumGe8 : 8 ≤ sum := by omega
            have hSumLt28 : sum < 2 ^ 28 := by
              have : 2 ^ 27 + (2 ^ 27 - 1) < 2 ^ 28 := by decide
              omega
            have hClzNat : (sum ||| 1) < 2 ^ 32 → lz = 32 - bitLen (sum ||| 1) := by
              intro hLt32
              have hCast : (BitVec.ofNat 32 sum ||| BitVec.ofNat 32 1) = BitVec.ofNat 32 (sum ||| 1) := by
                apply BitVec.eq_of_toNat_eq; apply Nat.eq_of_testBit_eq; intro i
                simp [BitVec.toNat_or, Nat.testBit_or]
              dsimp [lz]; rw [hCast]; unfold clz32
              rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hLt32]
            by_cases hLz4 : lz = 4
            · have hOrLt32 : (sum ||| 1) < 2 ^ 32 := by
                have hO : sum ||| 1 ≤ sum + 1 := by
                  rw [nat_or_one_eq]; split <;> omega
                have : 2 ^ 28 + 1 < 2 ^ 32 := by decide
                omega
              have hBl28 : bitLen (sum ||| 1) = 28 := by
                have hClzEq := hClzNat hOrLt32
                omega
              have hGe27 : 2 ^ 27 ≤ sum ||| 1 := by
                by_cases hGe : 2 ^ 27 ≤ sum ||| 1
                · exact hGe
                · exfalso
                  have hLe27 := bitLen_le_of_lt_two_pow 27 (sum ||| 1) (by omega)
                  omega
              have hSumGe27 : 2 ^ 27 - 1 ≤ sum := by
                have hO : sum ||| 1 ≤ sum + 1 := by
                  rw [nat_or_one_eq]; split <;> omega
                omega
              have hDiv2 : 2 ^ 26 - 1 ≤ sum >>> 1 := by
                rw [Nat.shiftRight_eq_div_pow]
                have h27 : (2 ^ 27 : Nat) = 2 * 2 ^ 26 := by decide
                omega
              have hOrGe : sum >>> 1 ≤ (sum >>> 1) ||| (sum &&& 1) := by
                by_cases hBit : (sum &&& 1) = 0
                · rw [hBit]; simp
                · have h1 : (sum &&& 1) = 1 := by
                    rw [show (1 : Nat) = 2 ^ 1 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod] at hBit ⊢
                    omega
                  rw [h1, nat_or_one_eq]; split <;> omega
              have h26 : 5 ≤ 2 ^ 26 - 1 := by decide
              have hbLz4 : (lz == 4) = true := beq_iff_eq.mpr hLz4
              dsimp [sum27]
              simp only [hbLz4, ↓reduceIte]
              omega
            · have hbLz4 : (lz == 4) = false := beq_false_of_ne hLz4
              dsimp [sum27]
              simp only [hbLz4, Bool.false_eq_true, ↓reduceIte, Nat.shiftLeft_eq]
              have hPowPos : 1 ≤ 2 ^ lsh := Nat.two_pow_pos lsh
              have hMul : sum * 1 ≤ sum * 2 ^ lsh := Nat.mul_le_mul_left sum hPowPos
              omega
          · have hbDs : (diffSign != 0) = true := by simp [hDs]
            have hSumSub : sum = sigHi - sigLo := by dsimp [sum]; simp [hbDs]
            have heLe : eLo ≤ eHi := by
              dsimp [eHi, eLo]
              by_cases hSubHi : mHi < 0x00800000
              · have hSubLo : mLo < 0x00800000 := by omega
                simp [hSubHi, hSubLo]
              · by_cases hSubLo : mLo < 0x00800000
                · simp only [hSubHi, hSubLo, ↓reduceIte]
                  rw [int_natCast_shiftRight_div23]
                  have : (2 ^ 23 : Nat) = 0x00800000 := by decide
                  omega
                · simp only [hSubHi, hSubLo, ↓reduceIte]
                  rw [int_natCast_shiftRight_div23, int_natCast_shiftRight_div23]
                  have : mLo / 2 ^ 23 ≤ mHi / 2 ^ 23 := Nat.div_le_div_right hMLoLe
                  omega
            have heLoGe : -126 ≤ eLo := by
              dsimp [eLo]
              split
              · omega
              · rw [int_natCast_shiftRight_div23]
                have : (2 ^ 23 : Nat) = 0x00800000 := by decide
                omega
            have hSumGe4_and_Lt27 : (8 ≤ sum ∨ (4 ≤ sum ∧ 1 ≤ maxLsh)) ∧ sum < 2 ^ 27 := by
              by_cases hd0 : d = 0
              · have hDClamp0 : dClamp = 0 := by dsimp [dClamp]; omega
                have hRem0 : remMask = 0 := by dsimp [remMask]; simp [hd0]
                have hSigLoEq : sigLo = sigLoRaw := by
                  dsimp [sigLo, shiftedLo]
                  rw [hRem0]
                  have hF1 : ¬ (d ≥ 31) := by omega
                  simp [hF1, hDClamp0]
                have heEq : eHi = eLo := by dsimp [d] at hd0; omega
                have hSigGe : sigLo < sigHi := by
                  by_cases hSubHi : mHi < 0x00800000
                  · have hSubLo : mLo < 0x00800000 := by omega
                    have hMH : sigHi = mHi * 8 := by
                      dsimp [sigHi]
                      have hM : mHi &&& 0x007FFFFF = mHi := by
                        rw [show (0x007FFFFF : Nat) = 2 ^ 23 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
                        exact Nat.mod_eq_of_lt hSubHi
                      simp only [hSubHi, ↓reduceIte, hM, Nat.shiftLeft_eq]
                    have hML : sigLo = mLo * 8 := by
                      rw [hSigLoEq]; dsimp [sigLoRaw]
                      have hM : mLo &&& 0x007FFFFF = mLo := by
                        rw [show (0x007FFFFF : Nat) = 2 ^ 23 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
                        exact Nat.mod_eq_of_lt hSubLo
                      simp only [hSubLo, ↓reduceIte, hM, Nat.shiftLeft_eq]
                    have hNe : mLo ≠ mHi := by
                      intro hEq; rw [hEq] at hML
                      have : sum = 0 := by omega
                      exact hSum0 this
                    omega
                  · by_cases hSubLo : mLo < 0x00800000
                    · have hML : sigLo = mLo * 8 := by
                        rw [hSigLoEq]; dsimp [sigLoRaw]
                        have hM : mLo &&& 0x007FFFFF = mLo := by
                          rw [show (0x007FFFFF : Nat) = 2 ^ 23 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
                          exact Nat.mod_eq_of_lt hSubLo
                        simp only [hSubLo, ↓reduceIte, hM, Nat.shiftLeft_eq]
                      have h26 : (2 ^ 23 : Nat) * 8 = 2 ^ 26 := by decide
                      have hLo26 : sigLo ≤ 2 ^ 26 - 8 := by
                        have : (0x00800000 : Nat) = 2 ^ 23 := by decide
                        omega
                      have hMH : 2 ^ 26 ≤ sigHi := by
                        dsimp [sigHi]
                        have hMLt : mHi &&& 0x007FFFFF < 2 ^ 23 := by
                          rw [show (0x007FFFFF : Nat) = 2 ^ 23 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
                          exact Nat.mod_lt _ (by decide)
                        have hOr : 0x00800000 ||| (mHi &&& 0x007FFFFF) = 2 ^ 23 + (mHi &&& 0x007FFFFF) := by
                          have h := shiftLeft_or_eq_mul_add 1 (mHi &&& 0x007FFFFF) 23 hMLt
                          simpa using h
                        simp only [hSubHi, ↓reduceIte, hOr, Nat.shiftLeft_eq]
                        omega
                      omega
                    · have hE : mHi >>> 23 = mLo >>> 23 := by
                        dsimp [eHi, eLo] at heEq
                        simp only [hSubHi, hSubLo, ↓reduceIte] at heEq
                        rw [int_natCast_shiftRight_div23 mHi, int_natCast_shiftRight_div23 mLo] at heEq
                        rw [Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow]
                        omega
                      have hDecomp : ∀ m : Nat, m = (m >>> 23) * 2 ^ 23 + (m &&& 0x007FFFFF) := by
                        intro m
                        rw [Nat.shiftRight_eq_div_pow,
                            show (0x007FFFFF : Nat) = 2 ^ 23 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
                        have h := Nat.div_add_mod m (2 ^ 23)
                        rw [Nat.mul_comm (2 ^ 23)] at h
                        exact h.symm
                      have hManLe : mLo &&& 0x007FFFFF ≤ mHi &&& 0x007FFFFF := by
                        have h1 := hDecomp mHi
                        have h2 := hDecomp mLo
                        rw [hE] at h1
                        omega
                      have hMH : sigHi = (2 ^ 23 + (mHi &&& 0x007FFFFF)) * 8 := by
                        dsimp [sigHi]
                        have hMLt : mHi &&& 0x007FFFFF < 2 ^ 23 := by
                          rw [show (0x007FFFFF : Nat) = 2 ^ 23 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
                          exact Nat.mod_lt _ (by decide)
                        have hOr : 0x00800000 ||| (mHi &&& 0x007FFFFF) = 2 ^ 23 + (mHi &&& 0x007FFFFF) := by
                          have h := shiftLeft_or_eq_mul_add 1 (mHi &&& 0x007FFFFF) 23 hMLt
                          simpa using h
                        simp only [hSubHi, ↓reduceIte, hOr, Nat.shiftLeft_eq]
                      have hML : sigLo = (2 ^ 23 + (mLo &&& 0x007FFFFF)) * 8 := by
                        rw [hSigLoEq]; dsimp [sigLoRaw]
                        have hMLt : mLo &&& 0x007FFFFF < 2 ^ 23 := by
                          rw [show (0x007FFFFF : Nat) = 2 ^ 23 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
                          exact Nat.mod_lt _ (by decide)
                        have hOr : 0x00800000 ||| (mLo &&& 0x007FFFFF) = 2 ^ 23 + (mLo &&& 0x007FFFFF) := by
                          have h := shiftLeft_or_eq_mul_add 1 (mLo &&& 0x007FFFFF) 23 hMLt
                          simpa using h
                        simp only [hSubLo, ↓reduceIte, hOr, Nat.shiftLeft_eq]
                      have hManNe : mLo &&& 0x007FFFFF ≠ mHi &&& 0x007FFFFF := by
                        intro hEq; rw [hEq] at hML
                        have : sum = 0 := by omega
                        exact hSum0 this
                      omega
                refine ⟨Or.inl ?_, by omega⟩
                have hModSum : sum % 8 = 0 := by
                  rw [hSumSub]
                  have hModH : sigHi % 8 = 0 := hBHi.2.2
                  have hModL : sigLo % 8 = 0 := by rw [hSigLoEq]; exact hSigLoRawMod8
                  omega
                omega
              · have hdPos : 1 ≤ d := Nat.pos_of_ne_zero hd0
                have heHiGt : -125 ≤ eHi := by dsimp [d] at hdPos; omega
                have hmHiGe : 0x00800000 ≤ mHi := by
                  by_cases hmGe : 0x00800000 ≤ mHi
                  · exact hmGe
                  · exfalso
                    have hE : eHi = -126 := by dsimp [eHi]; simp [Nat.lt_of_not_ge hmGe]
                    omega
                have hSigHiGe26 : 2 ^ 26 ≤ sigHi := by
                  dsimp [sigHi]
                  have hNSub : ¬ (mHi < 0x00800000) := Nat.not_lt.mpr hmHiGe
                  have hMLt : mHi &&& 0x007FFFFF < 2 ^ 23 := by
                    rw [show (0x007FFFFF : Nat) = 2 ^ 23 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
                    exact Nat.mod_lt _ (by decide)
                  have hOr : 0x00800000 ||| (mHi &&& 0x007FFFFF) = 2 ^ 23 + (mHi &&& 0x007FFFFF) := by
                    have h := shiftLeft_or_eq_mul_add 1 (mHi &&& 0x007FFFFF) 23 hMLt
                    simpa using h
                  simp only [hNSub, ↓reduceIte, hOr, Nat.shiftLeft_eq]
                  have h26 : (2 ^ 26 : Nat) = 2 ^ 23 * 8 := by decide
                  omega
                by_cases hd1 : d = 1
                · have hNot31 : ¬ (d ≥ 31) := by omega
                  have hDClamp1 : dClamp = 1 := by dsimp [dClamp]; omega
                  have hRemMask1 : remMask = 1 := by dsimp [remMask]; simp [hd1, hDClamp1]
                  have hBit0 : sigLoRaw &&& 1 = 0 := by
                    rw [show (1 : Nat) = 2 ^ 1 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
                    omega
                  have hSigLoLe : sigLo ≤ 2 ^ 26 - 4 := by
                    dsimp [sigLo, shiftedLo]
                    simp only [hNot31, ↓reduceIte, hDClamp1, hRemMask1, hBit0, bne_self_eq_false, Bool.false_eq_true, Nat.or_zero]
                    rw [Nat.shiftRight_eq_div_pow]
                    have h27 : 2 ^ 27 = 2 * 2 ^ 26 := by decide
                    omega
                  have hMaxLshPos : 1 ≤ maxLsh := by dsimp [maxLsh]; omega
                  exact ⟨Or.inr ⟨by omega, hMaxLshPos⟩, by omega⟩
                · have hdGe2 : 2 ≤ d := by omega
                  have hSigLoLe : sigLo ≤ 2 ^ 25 - 1 := by
                    dsimp [sigLo, shiftedLo]
                    by_cases hD31 : d ≥ 31
                    · simp only [hD31, ↓reduceIte, Nat.zero_or]
                      have : (2 ^ 25 - 1 : Nat) ≥ 1 := by decide
                      split <;> omega
                    · simp only [hD31, ↓reduceIte]
                      have hDcGe2 : 2 ≤ dClamp := by dsimp [dClamp]; omega
                      have hPowGe4 : 4 ≤ 2 ^ dClamp := by
                        have : 2 ^ 2 ≤ 2 ^ dClamp := Nat.pow_le_pow_right (by omega) hDcGe2
                        omega
                      have hDiv : sigLoRaw >>> dClamp ≤ 2 ^ 25 - 2 := by
                        rw [Nat.shiftRight_eq_div_pow]
                        have hDiv1 : sigLoRaw / 2 ^ dClamp ≤ sigLoRaw / 4 := Nat.div_le_div_left hPowGe4 (by decide)
                        have h27 : (2 ^ 27 - 8) / 4 = 2 ^ 25 - 2 := by decide
                        omega
                      have hOrLe : ∀ x : Nat, (x ||| (if (sigLoRaw &&& remMask) != 0 then 1 else 0)) ≤ x + 1 := by
                        intro x
                        split
                        · rw [nat_or_one_eq]; split <;> omega
                        · simp
                      exact Nat.le_trans (hOrLe _) (by omega)
                  have h26 : 2 ^ 26 - (2 ^ 25 - 1) ≥ 8 := by decide
                  exact ⟨Or.inl (by omega), by omega⟩
            have hSumLt27 : sum < 2 ^ 27 := hSumGe4_and_Lt27.2
            have hOrLt27 : sum ||| 1 < 2 ^ 27 := by
              have hO : sum ||| 1 ≤ sum + 1 := by rw [nat_or_one_eq]; split <;> omega
              have hEven : ∀ n : Nat, n < 2 ^ 27 → n % 2 = 0 → n + 1 < 2 ^ 27 := by
                intro n hn hEv
                have : 2 ^ 27 % 2 = 0 := by decide
                omega
              by_cases hOdd : sum % 2 = 0
              · rw [nat_or_one_eq]; simp [hOdd]; exact hEven sum hSumLt27 hOdd
              · rw [nat_or_one_eq]; simp [hOdd]; exact hSumLt27
            have hOrLt32 : sum ||| 1 < 2 ^ 32 := by
              have : 2 ^ 27 < 2 ^ 32 := by decide
              omega
            have hBlLe27 : bitLen (sum ||| 1) ≤ 27 := bitLen_le_of_lt_two_pow 27 (sum ||| 1) hOrLt27
            have hClzNat : (sum ||| 1) < 2 ^ 32 → lz = 32 - bitLen (sum ||| 1) := by
              intro hLt32
              have hCast : (BitVec.ofNat 32 sum ||| BitVec.ofNat 32 1) = BitVec.ofNat 32 (sum ||| 1) := by
                apply BitVec.eq_of_toNat_eq; apply Nat.eq_of_testBit_eq; intro i
                simp [BitVec.toNat_or, Nat.testBit_or]
              dsimp [lz]; rw [hCast]; unfold clz32
              rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hLt32]
            have hLzGe5 : 5 ≤ lz := by
              have := hClzNat hOrLt32
              omega
            have hLzNe4 : (lz == 4) = false := beq_false_of_ne (by omega)
            have hSum27Eq : sum27 = sum <<< lsh := by
              dsimp [sum27]; simp [hLzNe4]
            rw [hSum27Eq, Nat.shiftLeft_eq]
            rcases hSumGe4_and_Lt27.1 with hGe8 | ⟨hGe4, hMaxPos⟩
            · have h1 : 1 ≤ 2 ^ lsh := Nat.two_pow_pos lsh
              have hM : sum * 1 ≤ sum * 2 ^ lsh := Nat.mul_le_mul_left sum h1
              omega
            · by_cases hGe5 : 5 ≤ sum
              · have h1 : 1 ≤ 2 ^ lsh := Nat.two_pow_pos lsh
                have hM : sum * 1 ≤ sum * 2 ^ lsh := Nat.mul_le_mul_left sum h1
                omega
              · have hEq4 : sum = 4 := by omega
                have hBl3 : bitLen (4 ||| 1) = 3 :=
                  bitLen_eq_of_two_pow_range 2 (4 ||| 1) (by decide) (by decide)
                have hLz29 : lz = 29 := by
                  have hClzEq := hClzNat hOrLt32
                  rw [hEq4, hBl3] at hClzEq
                  exact hClzEq
                have hNeed24 : needLsh = 24 := by dsimp [needLsh]; rw [hLz29]; decide
                have hLshPos : 1 ≤ lsh := by dsimp [lsh]; omega
                have hPow2 : 2 ≤ 2 ^ lsh := by
                  have : 2 ^ 1 ≤ 2 ^ lsh := Nat.pow_le_pow_right (by omega) hLshPos
                  omega
                have hM : 4 * 2 ≤ sum * 2 ^ lsh := Nat.mul_le_mul (by omega) hPow2
                omega
        have hQ24Pos : 1 ≤ q24 := by
          dsimp [q24]
          rw [Nat.shiftRight_eq_div_pow]
          have h8 : (2 ^ 3 : Nat) = 8 := by decide
          rw [h8]
          omega
        have hFinMagBounds : 1 ≤ finiteMag ∧ finiteMag ≤ 0x7F800000 := by
          dsimp [finiteMag]
          split
          · exact ⟨by decide, by decide⟩
          · next hNotOvf =>
            have hLt : comb < 0x7F800000 := Nat.lt_of_not_ge (fun h => hNotOvf (Or.inr h))
            dsimp [comb] at hLt ⊢
            omega
        exact ieeeF32AddBits_pack_valid hi finiteMag hHiLt hFinMagBounds.1 hFinMagBounds.2

theorem foldl_ieeeF32AddBits_preserves_valid (xs : List Nat) (init : Nat)
    (hInit : ValidNonNegZeroFp32 init) (hXs : ∀ x ∈ xs, x < 2 ^ 32) :
    ValidNonNegZeroFp32 (xs.foldl ieeeF32AddBits init) := by
  induction xs generalizing init with
  | nil => exact hInit
  | cons x xs ih =>
    simp only [List.foldl_cons]
    exact ih (ieeeF32AddBits init x)
      (ieeeF32AddBits_preserves_valid init x hInit (hXs x (by simp)))
      (fun y hy => hXs y (by simp [hy]))

/-- Intra-`256`-column `p8_seq32` left-to-right fold starting from `zero`. -/
def p8Seq32Chunk {α : Type} (addOp : α → α → α) (zero : α) (p8 : List α) : α :=
  p8.foldl addOp zero

theorem p8Seq32Chunk_eq_foldl1OrZero {α : Type} (addOp : α → α → α) (zero : α) (p8 : List α)
    (hLeftId : ∀ h t, p8 = h :: t → addOp zero h = h) :
    p8Seq32Chunk addOp zero p8 = foldl1OrZero addOp zero p8 := by
  cases p8 with
  | nil => rfl
  | cons h t =>
    unfold p8Seq32Chunk foldl1OrZero
    simp only [List.foldl_cons]
    rw [hLeftId h t rfl]

/-- Top-level helper generating stride-`4` chunk indices `q, q + 4, ... < nChunks`. -/
def stride4IndicesGo (nChunks q : Nat) : List Nat :=
  if h : q < nChunks then
    have hDec : nChunks - (q + 4) < nChunks - q := by omega
    q :: stride4IndicesGo nChunks (q + 4)
  else []
termination_by nChunks - q

/-- Stride-`4` chunk index stream `{q < nChunks | q % 4 = r}` in ascending order (`r ∈ 0..3`). -/
def stride4Indices (nChunks r : Nat) : List Nat :=
  stride4IndicesGo nChunks r

/-- Final `w4seq` combine of the `4` strided accumulators `(s0, s1, s2, s3)`. -/
def w4seqCombine {α : Type} (addOp : α → α → α) (zero : α) (nChunks : Nat)
    (s0 s1 s2 s3 : α) : α :=
  match nChunks with
  | 0 => zero
  | 1 => s0
  | 2 => addOp s0 s1
  | 3 => addOp (addOp s0 s1) s2
  | _ => addOp (addOp (addOp s0 s1) s2) s3

/-- Deterministic `w4seq` reference reduction over `chunks : List α` (`foldl addOp zero` per stream). -/
def w4seqRef {α : Type} (addOp : α → α → α) (zero : α) (chunks : List α) : α :=
  let s0 := ((stride4Indices chunks.length 0).map (listGetOr zero chunks)).foldl addOp zero
  let s1 := ((stride4Indices chunks.length 1).map (listGetOr zero chunks)).foldl addOp zero
  let s2 := ((stride4Indices chunks.length 2).map (listGetOr zero chunks)).foldl addOp zero
  let s3 := ((stride4Indices chunks.length 3).map (listGetOr zero chunks)).foldl addOp zero
  w4seqCombine addOp zero chunks.length s0 s1 s2 s3

/-- Deterministic `w4seq` reference reduction using `foldl1OrZero` per stream. -/
def w4seqRefFoldl1 {α : Type} (addOp : α → α → α) (zero : α) (chunks : List α) : α :=
  let s0 := foldl1OrZero addOp zero ((stride4Indices chunks.length 0).map (listGetOr zero chunks))
  let s1 := foldl1OrZero addOp zero ((stride4Indices chunks.length 1).map (listGetOr zero chunks))
  let s2 := foldl1OrZero addOp zero ((stride4Indices chunks.length 2).map (listGetOr zero chunks))
  let s3 := foldl1OrZero addOp zero ((stride4Indices chunks.length 3).map (listGetOr zero chunks))
  w4seqCombine addOp zero chunks.length s0 s1 s2 s3

/-- Full `p8_seq32_w4seq` deterministic reference over `chunkBlocks : List (List α)`. -/
def p8Seq32W4SeqRef {α : Type} (addOp : α → α → α) (zero : α) (chunkBlocks : List (List α)) : α :=
  w4seqRef addOp zero (chunkBlocks.map (p8Seq32Chunk addOp zero))

/-- Full `p8_seq32_w4seq` reference using `foldl1OrZero` at both intra-chunk and `w4seq` levels. -/
def p8Seq32W4SeqRefFoldl1 {α : Type} (addOp : α → α → α) (zero : α) (chunkBlocks : List (List α)) : α :=
  w4seqRefFoldl1 addOp zero (chunkBlocks.map (foldl1OrZero addOp zero))

/-- Wave-`0` `4`-accumulator VGPR state `(s0, s1, s2, s3)`. -/
structure W4SeqAcc (α : Type) where
  s0 : α
  s1 : α
  s2 : α
  s3 : α

/-- Update accumulator `(idx % 4)` with value `v`. -/
def w4seqUpdateMod4 {α : Type} (addOp : α → α → α) (st : W4SeqAcc α) (idx : Nat) (v : α) :
    W4SeqAcc α :=
  match idx % 4 with
  | 0 => { st with s0 := addOp st.s0 v }
  | 1 => { st with s1 := addOp st.s1 v }
  | 2 => { st with s2 := addOp st.s2 v }
  | _ => { st with s3 := addOp st.s3 v }

/-- Wave-`0` single-pass sequential LDS fold over `lds[0..len)`. -/
def w4seqFoldBatchLds {α : Type} (addOp : α → α → α) (lds : Nat → α) (len : Nat)
    (st : W4SeqAcc α) : W4SeqAcc α :=
  (List.range len).foldl (fun acc i => w4seqUpdateMod4 addOp acc i (lds i)) st

/-- Wave-`0` `4`-separate-stride loops over `lds[0..len)` (`r ∈ 0..3`, `i = r, r+4, ... < len`). -/
def w4seqFoldBatchStride4 {α : Type} (addOp : α → α → α) (lds : Nat → α) (len : Nat)
    (st : W4SeqAcc α) : W4SeqAcc α :=
  { s0 := ((stride4Indices len 0).map lds).foldl addOp st.s0
  , s1 := ((stride4Indices len 1).map lds).foldl addOp st.s1
  , s2 := ((stride4Indices len 2).map lds).foldl addOp st.s2
  , s3 := ((stride4Indices len 3).map lds).foldl addOp st.s3 }

/-- Multi-batch `8`-wave LDS staging (`gpuWriteBatchLds`) + Wave-`0` sequential `w4seq` fold,
    passing each batch's overwritten LDS buffer into the subsequent batch. -/
def w4seqRunBatches {α : Type} (addOp : α → α → α) (zero : α)
    (batchPerms : Nat → ∀ (b : List α), Fin b.length → Fin b.length)
    (bIdx : Nat) (ldsCur : Nat → α) (st : W4SeqAcc α) : List (List α) → W4SeqAcc α
  | [] => st
  | b :: bs =>
    let filled := gpuWriteBatchLds zero b (batchPerms bIdx b) ldsCur
    let stNext := w4seqFoldBatchLds addOp filled b.length st
    w4seqRunBatches addOp zero batchPerms (bIdx + 1) filled stNext bs

/-- Complete `8`-wave multi-batch `w4seq` GPU execution across arbitrary `chunks : List α`. -/
def w4seqGpuExec {α : Type} (addOp : α → α → α) (zero : α) (chunks : List α)
    (batchPerms : Nat → ∀ (b : List α), Fin b.length → Fin b.length)
    (ldsInit : Nat → α) : α :=
  let batches := splitIntoGroupsOf 64 (by decide) chunks
  let stFinal := w4seqRunBatches addOp zero batchPerms 0 ldsInit ⟨zero, zero, zero, zero⟩ batches
  w4seqCombine addOp zero chunks.length stFinal.s0 stFinal.s1 stFinal.s2 stFinal.s3

/-- Full `p8_seq32_w4seq` GPU execution across arbitrary `chunkBlocks : List (List α)`. -/
def p8Seq32W4SeqGpuExec {α : Type} (addOp : α → α → α) (zero : α)
    (chunkBlocks : List (List α))
    (batchPerms : Nat → ∀ (b : List α), Fin b.length → Fin b.length)
    (ldsInit : Nat → α) : α :=
  w4seqGpuExec addOp zero (chunkBlocks.map (p8Seq32Chunk addOp zero)) batchPerms ldsInit

private theorem stride4IndicesGo_unfold (n q : Nat) :
    stride4IndicesGo n q = if q < n then q :: stride4IndicesGo n (q + 4) else [] :=
  stride4IndicesGo.eq_def n q

theorem stride4IndicesGo_succ (n q : Nat) :
    stride4IndicesGo (n + 1) q =
      if q ≤ n ∧ q % 4 = n % 4 then stride4IndicesGo n q ++ [n] else stride4IndicesGo n q := by
  have hAux : ∀ k q : Nat, n + 1 - q = k →
      stride4IndicesGo (n + 1) q =
        if q ≤ n ∧ q % 4 = n % 4 then stride4IndicesGo n q ++ [n] else stride4IndicesGo n q := by
    intro k
    refine Nat.strongRecOn k (fun k ih q hK => ?_)
    rw [stride4IndicesGo_unfold (n + 1) q, stride4IndicesGo_unfold n q]
    by_cases hLtN : q < n
    · have hLtSucc : q < n + 1 := by omega
      rw [ite_of_pos hLtSucc, ite_of_pos hLtN]
      have hRec := ih (n + 1 - (q + 4)) (by omega) (q + 4) rfl
      rw [hRec]
      have hMod : (q + 4) % 4 = n % 4 ↔ q % 4 = n % 4 := by omega
      by_cases hLe4 : q + 4 ≤ n
      · by_cases hm : q % 4 = n % 4
        · simp [hLe4, hm, Nat.le_of_lt hLtN]
        · have hm4 : (q + 4) % 4 ≠ n % 4 := fun h => hm (hMod.mp h)
          simp [hLe4, hm, Nat.le_of_lt hLtN]
      · have hNot4 : ¬ (q + 4 ≤ n) := hLe4
        have hNotEq : ¬ (q ≤ n ∧ q % 4 = n % 4) := by
          rintro ⟨_, hm⟩; omega
        simp [hNot4, hNotEq]
    · by_cases hEq : q = n
      · subst hEq
        have hLtSucc : q < q + 1 := by omega
        have hNotLt : ¬ (q < q) := by omega
        have hSucc : stride4IndicesGo (q + 1) (q + 4) = [] := by
          rw [stride4IndicesGo_unfold (q + 1) (q + 4), ite_of_neg (by omega)]
        have hCond : q ≤ q ∧ q % 4 = q % 4 := ⟨Nat.le_refl q, rfl⟩
        rw [ite_of_pos hLtSucc, ite_of_neg hNotLt, ite_of_pos hCond, hSucc, List.nil_append]
      · have hNotLt : ¬ (q < n + 1) := by omega
        have hNotLtN : ¬ (q < n) := hLtN
        have hNotLe : ¬ (q ≤ n ∧ q % 4 = n % 4) := by rintro ⟨h1, _⟩; omega
        rw [ite_of_neg hNotLt, ite_of_neg hNotLtN, ite_of_neg hNotLe]
  exact hAux (n + 1 - q) q rfl

theorem stride4Indices_succ (n : Nat) (r : Fin 4) :
    stride4Indices (n + 1) r.val =
      if n % 4 = r.val then stride4Indices n r.val ++ [n] else stride4Indices n r.val := by
  unfold stride4Indices
  rw [stride4IndicesGo_succ n r.val]
  by_cases hEq : n % 4 = r.val
  · have hrLe : r.val ≤ n := by omega
    have hrMod : r.val % 4 = n % 4 := by omega
    simp [hEq, hrLe, hrMod]
  · have hNot : ¬ (r.val ≤ n ∧ r.val % 4 = n % 4) := by
      rintro ⟨_, hm⟩; apply hEq; omega
    simp [hEq, hNot]

theorem foldl_w4seqUpdateMod4_range_eq {α : Type} (addOp : α → α → α) (f : Nat → α)
    (n : Nat) (st : W4SeqAcc α) :
    (List.range n).foldl (fun acc i => w4seqUpdateMod4 addOp acc i (f i)) st =
      { s0 := ((stride4Indices n 0).map f).foldl addOp st.s0
      , s1 := ((stride4Indices n 1).map f).foldl addOp st.s1
      , s2 := ((stride4Indices n 2).map f).foldl addOp st.s2
      , s3 := ((stride4Indices n 3).map f).foldl addOp st.s3 } := by
  induction n with
  | zero => simp [stride4Indices, stride4IndicesGo]
  | succ n ih =>
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, ih]
    have h0 := stride4Indices_succ n ⟨0, by decide⟩
    have h1 := stride4Indices_succ n ⟨1, by decide⟩
    have h2 := stride4Indices_succ n ⟨2, by decide⟩
    have h3 := stride4Indices_succ n ⟨3, by decide⟩
    dsimp only [] at h0 h1 h2 h3
    rw [h0, h1, h2, h3]
    unfold w4seqUpdateMod4
    have hCases : n % 4 = 0 ∨ n % 4 = 1 ∨ n % 4 = 2 ∨ n % 4 = 3 := by omega
    rcases hCases with hm | hm | hm | hm <;> simp [hm, List.map_append, List.foldl_append]

theorem w4seqFoldBatchLds_eq_stride4 {α : Type} (addOp : α → α → α) (lds : Nat → α)
    (len : Nat) (st : W4SeqAcc α) :
    w4seqFoldBatchLds addOp lds len st = w4seqFoldBatchStride4 addOp lds len st := by
  unfold w4seqFoldBatchLds w4seqFoldBatchStride4
  exact foldl_w4seqUpdateMod4_range_eq addOp lds len st

theorem wave32_stride8_disjoint_ownership (w1 k1 w2 k2 : Nat)
    (hw1 : w1 < 8) (hw2 : w2 < 8) (hEq : w1 + 8 * k1 = w2 + 8 * k2) :
    w1 = w2 ∧ k1 = k2 := by
  omega

theorem w4seqFoldBatchLds_shift_offset {α : Type} (addOp : α → α → α) (f g : Nat → α)
    (offset len : Nat) (hMod : offset % 4 = 0)
    (hFg : ∀ i, i < len → f i = g (offset + i)) (st : W4SeqAcc α) :
    w4seqFoldBatchLds addOp f len st =
      (List.range len).foldl (fun acc i => w4seqUpdateMod4 addOp acc (offset + i) (g (offset + i))) st := by
  unfold w4seqFoldBatchLds
  have hStep : ∀ (xs : List Nat) (acc0 : W4SeqAcc α),
      (∀ i ∈ xs, i < len) →
      xs.foldl (fun acc i => w4seqUpdateMod4 addOp acc i (f i)) acc0 =
        xs.foldl (fun acc i => w4seqUpdateMod4 addOp acc (offset + i) (g (offset + i))) acc0 := by
    intro xs acc0 hIn
    induction xs generalizing acc0 with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.foldl_cons]
      have hx : x < len := hIn x (by simp)
      have hUpd : w4seqUpdateMod4 addOp acc0 x (f x) =
          w4seqUpdateMod4 addOp acc0 (offset + x) (g (offset + x)) := by
        unfold w4seqUpdateMod4
        have hm : (offset + x) % 4 = x % 4 := by omega
        rw [hm, hFg x hx]
      rw [hUpd]
      exact ih (w4seqUpdateMod4 addOp acc0 (offset + x) (g (offset + x))) (fun y hy => hIn y (by simp [hy]))
  exact hStep (List.range len) st (fun i hi => List.mem_range.mp hi)

theorem splitIntoGroupsOf_nonempty {α : Type} (k : Nat) (hk : 0 < k) (xs : List α)
    (g : List α) (hg : g ∈ splitIntoGroupsOf k hk xs) : g ≠ [] := by
  have hAux : ∀ (n : Nat) (ys : List α), ys.length = n →
      ∀ g ∈ splitIntoGroupsOf k hk ys, g ≠ [] := by
    intro n
    refine Nat.strongRecOn n (fun n ih ys hLen g hgMem => ?_)
    match ys with
    | [] =>
      rw [splitIntoGroupsOf.eq_def] at hgMem
      cases hgMem
    | y :: rest =>
      rw [splitIntoGroupsOf.eq_def] at hgMem
      dsimp only [] at hgMem
      rcases List.mem_cons.mp hgMem with rfl | hgTail
      · intro hNil
        have hL := congrArg List.length hNil
        simp [List.length_take] at hL
        omega
      · have hDropLt : ((y :: rest).drop k).length < n := by
          simp only [List.length_drop, List.length_cons] at hLen ⊢; omega
        exact ih _ hDropLt ((y :: rest).drop k) rfl g hgTail
  exact hAux xs.length xs rfl g hg

theorem w4seqGpuExec_eq_ref {α : Type} (addOp : α → α → α) (zero : α) (chunks : List α)
    (batchPerms batchPermInvs : Nat → ∀ (b : List α), Fin b.length → Fin b.length)
    (hSurj : ∀ (bIdx : Nat) (b : List α) (x : Fin b.length),
      batchPerms bIdx b (batchPermInvs bIdx b x) = x)
    (ldsInit : Nat → α) :
    w4seqGpuExec addOp zero chunks batchPerms ldsInit = w4seqRef addOp zero chunks := by
  have hGroups : ∀ (bs : List (List α)) (bIdx : Nat) (pref : List α) (ldsCur : Nat → α) (st : W4SeqAcc α),
      pref.length = 64 * bIdx →
      bs = splitIntoGroupsOf 64 (by decide) ((pref ++ bs.flatten).drop (64 * bIdx)) →
      st = (List.range pref.length).foldl
        (fun acc q => w4seqUpdateMod4 addOp acc q (listGetOr zero (pref ++ bs.flatten) q))
        ⟨zero, zero, zero, zero⟩ →
      w4seqRunBatches addOp zero batchPerms bIdx ldsCur st bs =
        (List.range (pref ++ bs.flatten).length).foldl
          (fun acc q => w4seqUpdateMod4 addOp acc q (listGetOr zero (pref ++ bs.flatten) q))
          ⟨zero, zero, zero, zero⟩ := by
    intro bs
    induction bs with
    | nil =>
      intro bIdx pref ldsCur st _ _ hSt
      simpa [w4seqRunBatches] using hSt
    | cons b bs ih =>
      intro bIdx pref ldsCur st hPrefLen hBsEq hSt
      have hMod4 : pref.length % 4 = 0 := by rw [hPrefLen]; omega
      let filled := gpuWriteBatchLds zero b (batchPerms bIdx b) ldsCur
      have hFilled : ∀ i, i < b.length → filled i = listGetOr zero (pref ++ (b :: bs).flatten) (pref.length + i) := by
        intro i hi
        have hW := gpuWriteBatchLds_eq_on_range zero b (batchPerms bIdx b) (batchPermInvs bIdx b)
          (hSurj bIdx b) ldsCur i hi
        have hDropPref : ∀ (p xs : List α) (k : Nat), listGetOr zero (p ++ xs) (p.length + k) = listGetOr zero xs k := by
          intro p xs k
          induction p with
          | nil => simp
          | cons _ _ ihp =>
            simp only [List.cons_append, List.length_cons, Nat.succ_add, listGetOr]
            exact ihp
        have hGetApp : listGetOr zero (pref ++ (b ++ bs.flatten)) (pref.length + i) = listGetOr zero b i := by
          rw [hDropPref pref (b ++ bs.flatten) i, listGetOr_append_left zero b bs.flatten i hi]
        simpa [filled, List.flatten_cons] using hW.trans hGetApp.symm
      have hFoldStep : w4seqFoldBatchLds addOp filled b.length st =
          (List.range (pref.length + b.length)).foldl
            (fun acc q => w4seqUpdateMod4 addOp acc q (listGetOr zero (pref ++ (b :: bs).flatten) q))
            ⟨zero, zero, zero, zero⟩ := by
        rw [w4seqFoldBatchLds_shift_offset addOp filled (listGetOr zero (pref ++ (b :: bs).flatten))
          pref.length b.length hMod4 hFilled st, hSt]
        rw [List.range_add, List.foldl_append, List.foldl_map]
      have hNextDrop : bs = splitIntoGroupsOf 64 (by decide) ((pref ++ b ++ bs.flatten).drop (64 * (bIdx + 1))) := by
        cases bs with
        | nil =>
          have hGe : (pref ++ b ++ [].flatten).length ≤ 64 * (bIdx + 1) := by
            have hDropEq : (pref ++ (b :: []).flatten).drop (64 * bIdx) = b := by
              have hL : (pref ++ (b :: []).flatten) = pref ++ b := by simp
              rw [hL, ← hPrefLen, List.drop_left]
            rw [hDropEq] at hBsEq
            have hBNe : b ≠ [] := splitIntoGroupsOf_nonempty 64 (by decide) b b (by rw [← hBsEq]; simp)
            have hbLe64 : b.length ≤ 64 := by
              cases hB : b with
              | nil => exact False.elim (hBNe hB)
              | cons x xs =>
                rw [hB] at hBsEq
                rw [splitIntoGroupsOf.eq_def] at hBsEq
                dsimp only [] at hBsEq
                have hTailNil : splitIntoGroupsOf 64 (by decide) ((x :: xs).drop 64) = [] :=
                  (List.cons.inj hBsEq).2.symm
                have hDropNil : (x :: xs).drop 64 = [] := by
                  cases hD : (x :: xs).drop 64 with
                  | nil => rfl
                  | cons y ys =>
                    rw [hD, splitIntoGroupsOf.eq_def] at hTailNil
                    cases hTailNil
                by_cases hLe : (x :: xs).length ≤ 64
                · exact hLe
                · exfalso
                  have hPos : 0 < ((x :: xs).drop 64).length := by
                    simp only [List.length_drop]; omega
                  rw [hDropNil] at hPos; simp at hPos
            simp only [List.flatten_nil, List.append_nil, List.length_append]
            omega
          have hEmptyDrop : ((pref ++ b ++ [].flatten).drop (64 * (bIdx + 1))) = [] :=
            List.drop_eq_nil_of_le hGe
          rw [hEmptyDrop, splitIntoGroupsOf.eq_def]
        | cons b2 bs2 =>
          have hDropEq : (pref ++ (b :: b2 :: bs2).flatten).drop (64 * bIdx) = b ++ (b2 :: bs2).flatten := by
            have hL : pref ++ (b :: b2 :: bs2).flatten = pref ++ (b ++ (b2 :: bs2).flatten) := by
              simp [List.flatten_cons]
            rw [hL, ← hPrefLen, List.drop_left]
          rw [hDropEq] at hBsEq
          have hBNe : b ≠ [] := splitIntoGroupsOf_nonempty 64 (by decide) _ b (by rw [← hBsEq]; simp)
          have hNotNil : b ++ (b2 :: bs2).flatten ≠ [] := by
            intro hE
            cases b with
            | nil => exact hBNe rfl
            | cons _ _ => simp at hE
          have hb64 : b.length = 64 := by
            cases hCur : b ++ (b2 :: bs2).flatten with
            | nil => exact False.elim (hNotNil hCur)
            | cons y ys =>
              rw [hCur, splitIntoGroupsOf.eq_def] at hBsEq
              dsimp only [] at hBsEq
              have hHead : b = (y :: ys).take 64 := (List.cons.inj hBsEq).1
              have hTail : b2 :: bs2 = splitIntoGroupsOf 64 (by decide) ((y :: ys).drop 64) := (List.cons.inj hBsEq).2
              have hGe64 : 64 ≤ (y :: ys).length := by
                by_cases hGe : 64 ≤ (y :: ys).length
                · exact hGe
                · exfalso
                  have hDropNil : (y :: ys).drop 64 = [] := List.drop_eq_nil_of_le (by omega)
                  rw [hDropNil, splitIntoGroupsOf.eq_def] at hTail
                  cases hTail
              rw [hHead, List.length_take]
              omega
          have hDropApp : ∀ (p q : List α) (k : Nat), (p ++ q).drop (p.length + k) = q.drop k := by
            intro p q k
            induction p with
            | nil => simp
            | cons _ _ ihp => simp [Nat.succ_add, ihp]
          have hLNext : (pref ++ b ++ (b2 :: bs2).flatten).drop (64 * (bIdx + 1)) =
              (b ++ (b2 :: bs2).flatten).drop 64 := by
            have hAssoc : pref ++ b ++ (b2 :: bs2).flatten = pref ++ (b ++ (b2 :: bs2).flatten) := by
              simp [List.append_assoc]
            rw [hAssoc, show 64 * (bIdx + 1) = pref.length + 64 from by omega, hDropApp]
          rw [hLNext]
          cases hCur : b ++ (b2 :: bs2).flatten with
          | nil => exact False.elim (hNotNil hCur)
          | cons y ys =>
            rw [hCur, splitIntoGroupsOf.eq_def] at hBsEq
            dsimp only [] at hBsEq
            exact (List.cons.inj hBsEq).2
      have hbLenNext : (pref ++ b).length = 64 * (bIdx + 1) ∨ bs = [] := by
        cases bs with
        | nil => exact Or.inr rfl
        | cons b2 bs2 =>
          left
          have hDropEq : (pref ++ (b :: b2 :: bs2).flatten).drop (64 * bIdx) = b ++ (b2 :: bs2).flatten := by
            have hL : pref ++ (b :: b2 :: bs2).flatten = pref ++ (b ++ (b2 :: bs2).flatten) := by
              simp [List.flatten_cons]
            rw [hL, ← hPrefLen, List.drop_left]
          rw [hDropEq] at hBsEq
          cases hCur : b ++ (b2 :: bs2).flatten with
          | nil =>
            have hL := congrArg List.length hCur
            simp [List.flatten_cons] at hL
            rw [hCur, splitIntoGroupsOf.eq_def] at hBsEq
            cases hBsEq
          | cons y ys =>
            rw [hCur, splitIntoGroupsOf.eq_def] at hBsEq
            dsimp only [] at hBsEq
            have hHead : b = (y :: ys).take 64 := (List.cons.inj hBsEq).1
            have hTail : b2 :: bs2 = splitIntoGroupsOf 64 (by decide) ((y :: ys).drop 64) := (List.cons.inj hBsEq).2
            have hGe64 : 64 ≤ (y :: ys).length := by
              by_cases hGe : 64 ≤ (y :: ys).length
              · exact hGe
              · exfalso
                have hDropNil : (y :: ys).drop 64 = [] := List.drop_eq_nil_of_le (by omega)
                rw [hDropNil, splitIntoGroupsOf.eq_def] at hTail
                cases hTail
            have hb64 : b.length = 64 := by rw [hHead, List.length_take]; omega
            simp [List.length_append, hPrefLen, hb64, Nat.mul_succ]
      unfold w4seqRunBatches
      dsimp only []
      change w4seqRunBatches addOp zero batchPerms (bIdx + 1) filled
          (w4seqFoldBatchLds addOp filled b.length st) bs = _
      rw [hFoldStep]
      cases bs with
      | nil =>
        simp only [w4seqRunBatches, List.flatten_cons, List.flatten_nil, List.append_nil, List.length_append]
      | cons b2 bs2 =>
        have hP : (pref ++ b).length = 64 * (bIdx + 1) := by
          rcases hbLenNext with h | h
          · exact h
          · cases h
        have hAssoc : pref ++ (b :: b2 :: bs2).flatten = (pref ++ b) ++ (b2 :: bs2).flatten := by
          simp [List.flatten_cons, List.append_assoc]
        have hStNext : (List.range (pref.length + b.length)).foldl
            (fun acc q => w4seqUpdateMod4 addOp acc q (listGetOr zero (pref ++ (b :: b2 :: bs2).flatten) q))
            ⟨zero, zero, zero, zero⟩ =
            (List.range (pref ++ b).length).foldl
              (fun acc q => w4seqUpdateMod4 addOp acc q (listGetOr zero ((pref ++ b) ++ (b2 :: bs2).flatten) q))
              ⟨zero, zero, zero, zero⟩ := by
          rw [hAssoc, List.length_append]
        rw [hStNext]
        have hRec := ih (bIdx + 1) (pref ++ b) filled _ hP hNextDrop rfl
        simpa [hAssoc] using hRec
  have hFlat : ∀ xs : List α, (splitIntoGroupsOf 64 (by decide) xs).flatten = xs := by
    intro xs
    have hAux : ∀ (n : Nat) (ys : List α), ys.length = n →
        (splitIntoGroupsOf 64 (by decide) ys).flatten = ys := by
      intro n
      refine Nat.strongRecOn n (fun n ih => ?_)
      intro ys hLen
      match ys with
      | [] => simp [splitIntoGroupsOf]
      | y :: rest =>
        rw [splitIntoGroupsOf, List.flatten_cons]
        have hDropLt : ((y :: rest).drop 64).length < n := by
          simp only [List.length_drop, List.length_cons] at hLen ⊢; omega
        rw [ih _ hDropLt _ rfl]
        exact List.take_append_drop 64 (y :: rest)
    exact hAux xs.length xs rfl
  unfold w4seqGpuExec w4seqRef
  dsimp only []
  have hRun := hGroups (splitIntoGroupsOf 64 (by decide) chunks) 0 [] ldsInit ⟨zero, zero, zero, zero⟩
    rfl (by rw [List.nil_append, hFlat]; simp) rfl
  rw [List.nil_append, hFlat] at hRun
  rw [hRun, foldl_w4seqUpdateMod4_range_eq]

theorem w4seqRef_eq_foldl1 {α : Type} (addOp : α → α → α) (zero : α) (chunks : List α)
    (hLeft : ∀ r : Fin 4, r.val < chunks.length →
      addOp zero (listGetOr zero chunks r.val) = listGetOr zero chunks r.val) :
    w4seqRef addOp zero chunks = w4seqRefFoldl1 addOp zero chunks := by
  have hStream : ∀ r : Fin 4,
      ((stride4Indices chunks.length r.val).map (listGetOr zero chunks)).foldl addOp zero =
        foldl1OrZero addOp zero ((stride4Indices chunks.length r.val).map (listGetOr zero chunks)) := by
    intro r
    unfold stride4Indices
    rw [stride4IndicesGo]
    by_cases hLt : r.val < chunks.length
    · simp only [hLt, ↓reduceDIte, List.map_cons, List.foldl_cons, foldl1OrZero]
      rw [hLeft r hLt]
    · simp only [hLt, ↓reduceDIte, List.map_nil, List.foldl_nil, foldl1OrZero]
  unfold w4seqRef w4seqRefFoldl1
  rw [hStream ⟨0, by decide⟩, hStream ⟨1, by decide⟩, hStream ⟨2, by decide⟩, hStream ⟨3, by decide⟩]

theorem w4seqCombine_eq_uncond_of_right_id {α : Type} (addOp : α → α → α) (zero : α)
    (chunks : List α)
    (hRightId : ∀ x, (x = zero ∨ ∃ a b, x = addOp a b) → addOp x zero = x) :
    let s0 := ((stride4Indices chunks.length 0).map (listGetOr zero chunks)).foldl addOp zero
    let s1 := ((stride4Indices chunks.length 1).map (listGetOr zero chunks)).foldl addOp zero
    let s2 := ((stride4Indices chunks.length 2).map (listGetOr zero chunks)).foldl addOp zero
    let s3 := ((stride4Indices chunks.length 3).map (listGetOr zero chunks)).foldl addOp zero
    w4seqRef addOp zero chunks = addOp (addOp (addOp s0 s1) s2) s3 := by
  dsimp only []
  have hZeroS : ∀ r : Fin 4, chunks.length ≤ r.val →
      ((stride4Indices chunks.length r.val).map (listGetOr zero chunks)).foldl addOp zero = zero := by
    intro r hr
    unfold stride4Indices
    rw [stride4IndicesGo]
    have hNot : ¬ (r.val < chunks.length) := by omega
    simp [hNot]
  have hFoldInv : ∀ (xs : List α) (init : α), (init = zero ∨ ∃ a b, init = addOp a b) →
      xs.foldl addOp init = zero ∨ ∃ a b, xs.foldl addOp init = addOp a b := by
    intro xs init hi
    induction xs generalizing init with
    | nil => exact hi
    | cons y ys ih =>
      simp only [List.foldl_cons]
      exact ih (addOp init y) (Or.inr ⟨init, y, rfl⟩)
  have hS0Form := hFoldInv ((stride4Indices chunks.length 0).map (listGetOr zero chunks)) zero (Or.inl rfl)
  unfold w4seqRef w4seqCombine
  dsimp only []
  match hLen : chunks.length with
  | 0 =>
    have h0 := hZeroS ⟨0, by decide⟩ (by rw [hLen]; decide)
    have h1 := hZeroS ⟨1, by decide⟩ (by rw [hLen]; decide)
    have h2 := hZeroS ⟨2, by decide⟩ (by rw [hLen]; decide)
    have h3 := hZeroS ⟨3, by decide⟩ (by rw [hLen]; decide)
    dsimp only [] at h0 h1 h2 h3
    rw [hLen] at h0 h1 h2 h3
    rw [h0, h1, h2, h3, hRightId zero (Or.inl rfl), hRightId zero (Or.inl rfl), hRightId zero (Or.inl rfl)]
    rfl
  | 1 =>
    have h1 := hZeroS ⟨1, by decide⟩ (by rw [hLen]; decide)
    have h2 := hZeroS ⟨2, by decide⟩ (by rw [hLen]; decide)
    have h3 := hZeroS ⟨3, by decide⟩ (by rw [hLen]; decide)
    dsimp only [] at h1 h2 h3
    rw [hLen] at h1 h2 h3 hS0Form
    rw [h1, h2, h3, hRightId _ hS0Form, hRightId _ hS0Form, hRightId _ hS0Form]
    rfl
  | 2 =>
    have h2 := hZeroS ⟨2, by decide⟩ (by rw [hLen]; decide)
    have h3 := hZeroS ⟨3, by decide⟩ (by rw [hLen]; decide)
    dsimp only [] at h2 h3
    rw [hLen] at h2 h3
    rw [h2, h3, hRightId _ (Or.inr ⟨_, _, rfl⟩), hRightId _ (Or.inr ⟨_, _, rfl⟩)]
    rfl
  | 3 =>
    have h3 := hZeroS ⟨3, by decide⟩ (by rw [hLen]; decide)
    dsimp only [] at h3
    rw [hLen] at h3
    rw [h3, hRightId _ (Or.inr ⟨_, _, rfl⟩)]
    rfl
  | n + 4 => rfl

private theorem clz32_natCast_or_one_range (s d : Nat) (hk32 : s ||| 1 < 2 ^ 32)
    (hkLo : 2 ^ d ≤ s ||| 1) (hkHi : s ||| 1 < 2 ^ (d + 1)) :
    clz32 ((s : BitVec 32) ||| 1) = 32 - (d + 1) := by
  have hCastOr : ((s : BitVec 32) ||| 1) = BitVec.ofNat 32 (s ||| 1) := by
    apply BitVec.eq_of_toNat_eq
    apply Nat.eq_of_testBit_eq
    intro i
    simp [BitVec.toNat_or, Nat.testBit_or]
  unfold clz32
  rw [hCastOr, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hk32, bitLen_eq_of_two_pow_range d (s ||| 1) hkLo hkHi]

theorem ieeeF32AddBits_of_sum_range (a b d expected : Nat)
    (hSumRange :
      let ma0 := a &&& 0x7FFFFFFF; let mb0 := b &&& 0x7FFFFFFF
      let hi := if ma0 < mb0 then b else a; let lo := if ma0 < mb0 then a else b
      let mHi := hi &&& 0x7FFFFFFF; let mLo := lo &&& 0x7FFFFFFF
      let diffSign := ((hi ^^^ lo) >>> 31) &&& 1
      let sigHi := (if mHi < 0x00800000 then mHi &&& 0x007FFFFF else 0x00800000 ||| (mHi &&& 0x007FFFFF)) <<< 3
      let sigLoRaw := (if mLo < 0x00800000 then mLo &&& 0x007FFFFF else 0x00800000 ||| (mLo &&& 0x007FFFFF)) <<< 3
      let eHi : Int := if mHi < 0x00800000 then -126 else ((mHi >>> 23 : Nat) : Int) - 127
      let eLo : Int := if mLo < 0x00800000 then -126 else ((mLo >>> 23 : Nat) : Int) - 127
      let dShift : Nat := Int.toNat (eHi - eLo)
      let dClamp := min dShift 31
      let shiftedLo := if dShift ≥ 31 then 0 else sigLoRaw >>> dClamp
      let remMask := if dShift == 0 then 0 else if dShift ≥ 31 then 0xFFFFFFFF else (1 <<< dClamp) - 1
      let sigLo := shiftedLo ||| (if (sigLoRaw &&& remMask) != 0 then 1 else 0)
      let sum := if diffSign != 0 then sigHi - sigLo else sigHi + sigLo
      let k := sum ||| 1
      k < 2 ^ 32 ∧ 2 ^ d ≤ k ∧ k < 2 ^ (d + 1))
    (hEval :
      let ma0 := a &&& 0x7FFFFFFF; let mb0 := b &&& 0x7FFFFFFF
      let hi := if ma0 < mb0 then b else a; let lo := if ma0 < mb0 then a else b
      let mHi := hi &&& 0x7FFFFFFF; let mLo := lo &&& 0x7FFFFFFF
      let sHi := hi &&& 0x80000000
      let diffSign := ((hi ^^^ lo) >>> 31) &&& 1
      let sigHi := (if mHi < 0x00800000 then mHi &&& 0x007FFFFF else 0x00800000 ||| (mHi &&& 0x007FFFFF)) <<< 3
      let sigLoRaw := (if mLo < 0x00800000 then mLo &&& 0x007FFFFF else 0x00800000 ||| (mLo &&& 0x007FFFFF)) <<< 3
      let eHi : Int := if mHi < 0x00800000 then -126 else ((mHi >>> 23 : Nat) : Int) - 127
      let eLo : Int := if mLo < 0x00800000 then -126 else ((mLo >>> 23 : Nat) : Int) - 127
      let dShift : Nat := Int.toNat (eHi - eLo)
      let dClamp := min dShift 31
      let shiftedLo := if dShift ≥ 31 then 0 else sigLoRaw >>> dClamp
      let remMask := if dShift == 0 then 0 else if dShift ≥ 31 then 0xFFFFFFFF else (1 <<< dClamp) - 1
      let sigLo := shiftedLo ||| (if (sigLoRaw &&& remMask) != 0 then 1 else 0)
      let sum := if diffSign != 0 then sigHi - sigLo else sigHi + sigLo
      let lz := 32 - (d + 1)
      let needLsh : Nat := Int.toNat (max ((lz : Int) - 5) 0)
      let maxLsh : Nat := Int.toNat (max (eHi + 126) 0)
      let lsh := min needLsh maxLsh
      let sum27 := if lz == 4 then (sum >>> 1) ||| (sum &&& 1) else sum <<< lsh
      let eRes : Int := if lz == 4 then eHi + 1 else eHi - (lsh : Int)
      let q24 := (sum27 + 3 + ((sum27 >>> 3) &&& 1)) >>> 3
      let expAdd : Nat := if -126 ≤ eRes ∧ eRes ≤ 127 then (Int.toNat (eRes + 126)) <<< 23 else 0
      let comb := expAdd + q24
      let finiteMag := if eRes > 127 ∨ comb ≥ 0x7F800000 then 0x7F800000 else comb
      let zeroBits := if diffSign != 0 then 0 else a &&& b &&& 0x80000000
      let finRes := if sum == 0 then zeroBits else sHi ||| finiteMag
      let infRes := if mLo == 0x7F800000 ∧ diffSign != 0 then 0x7FC00000 else hi &&& 0xFFFFFFFF
      let res := if mHi == 0x7F800000 then infRes else finRes
      (if mHi > 0x7F800000 then ((if ma0 > 0x7F800000 then a else b) ||| 0x00400000) &&& 0xFFFFFFFF else res) = expected) :
    ieeeF32AddBits a b = expected := by
  rcases hSumRange with ⟨hk32, hkLo, hkHi⟩
  dsimp only [] at hk32 hkLo hkHi hEval
  unfold ieeeF32AddBits
  dsimp only []
  rw [clz32_natCast_or_one_range _ d hk32 hkLo hkHi]
  exact hEval

private theorem p8_seq32_w4seq_witness_exact :
    let wSeq : List Nat := [0x40000000, 0x4C000000, 0xCC000000, 0x3F800000, 0x40000000];
    w4seqRef ieeeF32AddBits 0 wSeq = 0x40A00000 ∧
    b64Seq4AlltreeRef ieeeF32AddBits 0 wSeq = 0x40000000 ∧
    wSeq.foldl ieeeF32AddBits 0 = 0x40400000 ∧
    w4seqRef ieeeF32AddBits 0 wSeq ≠ b64Seq4AlltreeRef ieeeF32AddBits 0 wSeq ∧
    w4seqRef ieeeF32AddBits 0 wSeq ≠ wSeq.foldl ieeeF32AddBits 0 := by
  let wSeq : List Nat := [0x40000000, 0x4C000000, 0xCC000000, 0x3F800000, 0x40000000]
  have hAdd0_1 : ieeeF32AddBits 0 0x3F800000 = 0x3F800000 :=
    (ieeeF32AddBits_left_right_id_of_valid 0x3F800000 ⟨by decide, by decide, Or.inl (by decide)⟩).1
  have hAdd0_2 : ieeeF32AddBits 0 0x40000000 = 0x40000000 :=
    (ieeeF32AddBits_left_right_id_of_valid 0x40000000 ⟨by decide, by decide, Or.inl (by decide)⟩).1
  have hAdd0_2p25 : ieeeF32AddBits 0 0x4C000000 = 0x4C000000 :=
    (ieeeF32AddBits_left_right_id_of_valid 0x4C000000 ⟨by decide, by decide, Or.inl (by decide)⟩).1
  have hAdd0_n2p25 : ieeeF32AddBits 0 0xCC000000 = 0xCC000000 :=
    (ieeeF32AddBits_left_right_id_of_valid 0xCC000000 ⟨by decide, by decide, Or.inl (by decide)⟩).1
  have hAdd2_2 : ieeeF32AddBits 0x40000000 0x40000000 = 0x40800000 :=
    ieeeF32AddBits_of_sum_range 0x40000000 0x40000000 27 0x40800000 (by decide) (by decide)
  have hAdd2_2p25 : ieeeF32AddBits 0x40000000 0x4C000000 = 0x4C000000 :=
    ieeeF32AddBits_of_sum_range 0x40000000 0x4C000000 26 0x4C000000 (by decide) (by decide)
  have hAddn2p25_1 : ieeeF32AddBits 0xCC000000 0x3F800000 = 0xCC000000 :=
    ieeeF32AddBits_of_sum_range 0xCC000000 0x3F800000 25 0xCC000000 (by decide) (by decide)
  have hAdd2p25_n2p25 : ieeeF32AddBits 0x4C000000 0xCC000000 = 0 :=
    ieeeF32AddBits_of_sum_range 0x4C000000 0xCC000000 0 0 (by decide) (by decide)
  have hAdd4_2p25 : ieeeF32AddBits 0x40800000 0x4C000000 = 0x4C000001 :=
    ieeeF32AddBits_of_sum_range 0x40800000 0x4C000000 26 0x4C000001 (by decide) (by decide)
  have hAdd2p25p4_n2p25 : ieeeF32AddBits 0x4C000001 0xCC000000 = 0x40800000 :=
    ieeeF32AddBits_of_sum_range 0x4C000001 0xCC000000 3 0x40800000 (by decide) (by decide)
  have hAdd4_1 : ieeeF32AddBits 0x40800000 0x3F800000 = 0x40A00000 :=
    ieeeF32AddBits_of_sum_range 0x40800000 0x3F800000 26 0x40A00000 (by decide) (by decide)
  have hAdd1_2 : ieeeF32AddBits 0x3F800000 0x40000000 = 0x40400000 :=
    ieeeF32AddBits_of_sum_range 0x3F800000 0x40000000 26 0x40400000 (by decide) (by decide)
  have hLen : wSeq.length = 5 := rfl
  have hS0 : stride4Indices wSeq.length 0 = [0, 4] := by
    unfold stride4Indices; rw [hLen]
    rw [stride4IndicesGo_unfold 5 0, ite_of_pos (by decide)]
    rw [stride4IndicesGo_unfold 5 4, ite_of_pos (by decide)]
    rw [stride4IndicesGo_unfold 5 8, ite_of_neg (by decide)]
  have hS1 : stride4Indices wSeq.length 1 = [1] := by
    unfold stride4Indices; rw [hLen]
    rw [stride4IndicesGo_unfold 5 1, ite_of_pos (by decide)]
    rw [stride4IndicesGo_unfold 5 5, ite_of_neg (by decide)]
  have hS2 : stride4Indices wSeq.length 2 = [2] := by
    unfold stride4Indices; rw [hLen]
    rw [stride4IndicesGo_unfold 5 2, ite_of_pos (by decide)]
    rw [stride4IndicesGo_unfold 5 6, ite_of_neg (by decide)]
  have hS3 : stride4Indices wSeq.length 3 = [3] := by
    unfold stride4Indices; rw [hLen]
    rw [stride4IndicesGo_unfold 5 3, ite_of_pos (by decide)]
    rw [stride4IndicesGo_unfold 5 7, ite_of_neg (by decide)]
  have hW4 : w4seqRef ieeeF32AddBits 0 wSeq = 0x40A00000 := by
    unfold w4seqRef
    dsimp only []
    rw [hS0, hS1, hS2, hS3, hLen]
    dsimp only [wSeq]
    simp only [List.map_cons, List.map_nil, listGetOr, List.foldl_cons, List.foldl_nil,
               hAdd0_2, hAdd2_2, hAdd0_2p25, hAdd0_n2p25, hAdd0_1, w4seqCombine,
               hAdd4_2p25, hAdd2p25p4_n2p25, hAdd4_1]
  have hSplit : splitIntoGroupsOf 64 (by decide) wSeq = [wSeq] := by
    dsimp only [wSeq]
    rw [splitIntoGroupsOf.eq_def]
    dsimp only []
    have hDrop : ([0x40000000, 0x4C000000, 0xCC000000, 0x3F800000, 0x40000000] : List Nat).drop 64 = [] := rfl
    have hTake : ([0x40000000, 0x4C000000, 0xCC000000, 0x3F800000, 0x40000000] : List Nat).take 64 =
        [0x40000000, 0x4C000000, 0xCC000000, 0x3F800000, 0x40000000] := rfl
    rw [hDrop, hTake, splitIntoGroupsOf.eq_def]
  have hB64 : b64Seq4AlltreeRef ieeeF32AddBits 0 wSeq = 0x40000000 := by
    unfold b64Seq4AlltreeRef
    rw [hSplit]
    unfold b64Seq4EvalBatches
    dsimp only [wSeq]
    rw [reduceAllTree.eq_def]; dsimp only []
    simp only [pairwiseHalvingStep, hAdd2_2p25, hAddn2p25_1]
    rw [reduceAllTree.eq_def]; dsimp only []
    simp only [pairwiseHalvingStep, hAdd2p25_n2p25]
    rw [reduceAllTree.eq_def]; dsimp only []
    simp only [pairwiseHalvingStep, hAdd0_2]
    rw [reduceAllTree.eq_def]
  have hFold : wSeq.foldl ieeeF32AddBits 0 = 0x40400000 := by
    dsimp only [wSeq]
    simp only [List.foldl_cons, List.foldl_nil,
               hAdd0_2, hAdd2_2p25, hAdd2p25_n2p25, hAdd0_1, hAdd1_2]
  exact ⟨hW4, hB64, hFold, by rw [hW4, hB64]; decide, by rw [hW4, hFold]; decide⟩

/-- **Primary Theorem 6 (`p8_seq32_w4seq_schedule_deterministic_exact`):**
    Complete formalization of the `p8_seq32_w4seq` non-contracted IEEE-754 reduction
    schedule (`gpu_amd/rdna4/common/ieee754_chunk_epilogue.hpp` &
    `gpu_amd/rdna4/gemv/gemv_prequant_vdot.hpp`):
    1. **Closed Non-`-0.0f` `FP32` Invariant & `+0.0f` Left/Right Identity:**
       `0` (`+0.0f`) and `encodeExactFp32FromInt z exp2` satisfy `ValidNonNegZeroFp32` (never
       `-0.0f` `0x80000000` and never signaling `NaN`), `ieeeF32AddBits 0 x = x` and
       `ieeeF32AddBits x 0 = x` hold for all `ValidNonNegZeroFp32 x`, `ieeeF32AddBits`
       preserves `ValidNonNegZeroFp32` starting from `+0.0f` (even with arbitrary `< 2^32`
       RHS inputs), and `ieeeF32AddBits 0 0x80000000 = 0 ≠ 0x80000000`,
    2. **Intra-`256`-Column `32`-Step Sequential Fold (`p8_seq32`):**
       `p8Seq32Chunk addOp zero p8` equals `foldl1OrZero addOp zero p8` for any `p8` (including
       `32`-element lists) whose head satisfies `addOp zero h = h`, and preserves
       `ValidNonNegZeroFp32` under `ieeeF32AddBits`,
    3. **Zero LDS Hazards & Exact Multi-Batch `w4seq` Equivalence Across ALL `n_chunks >= 0`:**
       `8`-wave stride-`8` LDS writes are pairwise disjoint (`0` WAW hazards),
       `gpuWriteBatchLds` overwrites stale prior-batch slots under ANY per-batch wave arrival
       permutation before `_strict_barrier()` (`0` RAW/WAR hazards), Wave-`0` single-pass
       `w4seqFoldBatchLds` matches `4` separate stride-`4` loops `w4seqFoldBatchStride4`, and
       `w4seqGpuExec` matches `w4seqRef` (and `w4seqRefFoldl1`) for ALL `chunks : List α`,
    4. **End-to-End `p8_seq32_w4seq` Equivalence & Non-Associative Schedule Witness:**
       Both abstract `addOp` and concrete `ieeeF32AddBits` satisfy `p8Seq32W4SeqGpuExec =
       p8Seq32W4SeqRef = p8Seq32W4SeqRefFoldl1` across arbitrary `n_chunks`, and concrete
       `ieeeF32AddBits` on `[2.0, 2^25, -2^25, 1.0, 2.0]` separates `w4seqRef` (`0x40A00000`,
       `5.0f`) from `b64Seq4AlltreeRef` (`0x40000000`, `2.0f`) and sequential `foldl`
       (`0x40400000`, `3.0f`). -/
theorem p8_seq32_w4seq_schedule_deterministic_exact :
    -- (1) Closed non-`-0.0f` invariant, `encodeExactFp32FromInt`, & `ieeeF32AddBits` identity
    (ValidNonNegZeroFp32 0 ∧
     (∀ z exp2 : Int, z.natAbs < 2 ^ 24 →
        (z = 0 ∨ (1 ≤ exp2 + 127 + ((bitLen z.natAbs - 1 : Nat) : Int) ∧
                  exp2 + 127 + ((bitLen z.natAbs - 1 : Nat) : Int) ≤ 254)) →
        ValidNonNegZeroFp32 (encodeExactFp32FromInt z exp2)) ∧
     (∀ x : Nat, ValidNonNegZeroFp32 x → ieeeF32AddBits 0 x = x ∧ ieeeF32AddBits x 0 = x) ∧
     (∀ a b : Nat, ValidNonNegZeroFp32 a → b < 2 ^ 32 →
        ValidNonNegZeroFp32 (ieeeF32AddBits a b)) ∧
     (ieeeF32AddBits 0 0x80000000 = 0 ∧ (0 : Nat) ≠ 0x80000000)) ∧
    -- (2) Intra-`256` chunk `p8_seq32` fold equivalence (`32`-element lists & `ieeeF32AddBits`)
    ((∀ {α : Type} (addOp : α → α → α) (zero : α) (p8 : List α),
        (∀ h t, p8 = h :: t → addOp zero h = h) →
        p8Seq32Chunk addOp zero p8 = foldl1OrZero addOp zero p8) ∧
     (∀ p8 : List Nat, p8.length = 32 → (∀ x ∈ p8, ValidNonNegZeroFp32 x) →
        p8Seq32Chunk ieeeF32AddBits 0 p8 = foldl1OrZero ieeeF32AddBits 0 p8 ∧
        ValidNonNegZeroFp32 (p8Seq32Chunk ieeeF32AddBits 0 p8))) ∧
    -- (3) Zero LDS hazards & exact multi-batch `w4seq` equivalence for ALL `n_chunks >= 0`
    ((∀ w1 k1 w2 k2 : Nat, w1 < 8 → w2 < 8 → w1 + 8 * k1 = w2 + 8 * k2 → w1 = w2 ∧ k1 = k2) ∧
     (∀ {α : Type} (addOp : α → α → α) (lds : Nat → α) (len : Nat) (st : W4SeqAcc α),
        w4seqFoldBatchLds addOp lds len st = w4seqFoldBatchStride4 addOp lds len st) ∧
     (∀ {α : Type} (addOp : α → α → α) (zero : α) (chunks : List α)
        (batchPerms batchPermInvs : Nat → ∀ (b : List α), Fin b.length → Fin b.length),
        (∀ bIdx b x, batchPerms bIdx b (batchPermInvs bIdx b x) = x) →
        ∀ ldsInit : Nat → α,
        w4seqGpuExec addOp zero chunks batchPerms ldsInit = w4seqRef addOp zero chunks)) ∧
    -- (4) End-to-end `p8_seq32_w4seq` (`addOp` & `ieeeF32AddBits`) + schedule separation witness
    ((∀ {α : Type} (addOp : α → α → α) (zero : α) (chunkBlocks : List (List α))
        (batchPerms batchPermInvs : Nat → ∀ (b : List α), Fin b.length → Fin b.length),
        (∀ bIdx b x, batchPerms bIdx b (batchPermInvs bIdx b x) = x) →
        (∀ b ∈ chunkBlocks, ∀ h t, b = h :: t → addOp zero h = h) →
        (∀ b ∈ chunkBlocks,
          addOp zero (foldl1OrZero addOp zero b) = foldl1OrZero addOp zero b) →
        ∀ ldsInit : Nat → α,
        p8Seq32W4SeqGpuExec addOp zero chunkBlocks batchPerms ldsInit =
          p8Seq32W4SeqRef addOp zero chunkBlocks ∧
        p8Seq32W4SeqGpuExec addOp zero chunkBlocks batchPerms ldsInit =
          p8Seq32W4SeqRefFoldl1 addOp zero chunkBlocks) ∧
     (∀ (chunkBlocks : List (List Nat))
        (batchPerms batchPermInvs : Nat → ∀ (b : List Nat), Fin b.length → Fin b.length),
        (∀ bIdx b x, batchPerms bIdx b (batchPermInvs bIdx b x) = x) →
        (∀ b ∈ chunkBlocks, ∀ x ∈ b, ValidNonNegZeroFp32 x) →
        ∀ ldsInit : Nat → Nat,
        p8Seq32W4SeqGpuExec ieeeF32AddBits 0 chunkBlocks batchPerms ldsInit =
          p8Seq32W4SeqRef ieeeF32AddBits 0 chunkBlocks ∧
        p8Seq32W4SeqGpuExec ieeeF32AddBits 0 chunkBlocks batchPerms ldsInit =
          p8Seq32W4SeqRefFoldl1 ieeeF32AddBits 0 chunkBlocks ∧
        ValidNonNegZeroFp32 (p8Seq32W4SeqGpuExec ieeeF32AddBits 0 chunkBlocks batchPerms ldsInit)) ∧
     (let wSeq : List Nat := [0x40000000, 0x4C000000, 0xCC000000, 0x3F800000, 0x40000000];
      w4seqRef ieeeF32AddBits 0 wSeq = 0x40A00000 ∧
      b64Seq4AlltreeRef ieeeF32AddBits 0 wSeq = 0x40000000 ∧
      wSeq.foldl ieeeF32AddBits 0 = 0x40400000 ∧
      w4seqRef ieeeF32AddBits 0 wSeq ≠ b64Seq4AlltreeRef ieeeF32AddBits 0 wSeq ∧
      w4seqRef ieeeF32AddBits 0 wSeq ≠ wSeq.foldl ieeeF32AddBits 0)) := by
  refine ⟨⟨validNonNegZeroFp32_zero, encodeExactFp32FromInt_validNonNegZero,
           ieeeF32AddBits_left_right_id_of_valid, ieeeF32AddBits_preserves_valid,
           by decide⟩,
          ⟨fun addOp zero p8 hId => p8Seq32Chunk_eq_foldl1OrZero addOp zero p8 hId,
           fun p8 _ hVal =>
             ⟨p8Seq32Chunk_eq_foldl1OrZero ieeeF32AddBits 0 p8
                (fun h _ hEq => by
                  subst hEq
                  exact (ieeeF32AddBits_left_right_id_of_valid h (hVal h (by simp))).1),
              foldl_ieeeF32AddBits_preserves_valid p8 0 validNonNegZeroFp32_zero
                (fun x hx => (hVal x hx).1)⟩⟩,
          ⟨wave32_stride8_disjoint_ownership, w4seqFoldBatchLds_eq_stride4,
           fun addOp zero chunks bp bpi hSurj ldsInit =>
             w4seqGpuExec_eq_ref addOp zero chunks bp bpi hSurj ldsInit⟩,
          ⟨?_, ?_, ?_⟩⟩
  · intro α addOp zero chunkBlocks bp bpi hSurj hHead hChunkId ldsInit
    have hGpu := w4seqGpuExec_eq_ref addOp zero (chunkBlocks.map (p8Seq32Chunk addOp zero))
      bp bpi hSurj ldsInit
    have hMapEq : chunkBlocks.map (p8Seq32Chunk addOp zero) =
        chunkBlocks.map (foldl1OrZero addOp zero) := by
      apply List.map_congr_left
      intro b hb
      exact p8Seq32Chunk_eq_foldl1OrZero addOp zero b (hHead b hb)
    have hRefEq : w4seqRef addOp zero (chunkBlocks.map (foldl1OrZero addOp zero)) =
        w4seqRefFoldl1 addOp zero (chunkBlocks.map (foldl1OrZero addOp zero)) := by
      apply w4seqRef_eq_foldl1
      intro r hr
      have hGet : listGetOr zero (chunkBlocks.map (foldl1OrZero addOp zero)) r.val =
          foldl1OrZero addOp zero (listGetOr [] chunkBlocks r.val) := by
        clear hHead hChunkId hMapEq hGpu
        have hAux : ∀ (xs : List (List α)) (i : Nat), i < xs.length →
            listGetOr zero (xs.map (foldl1OrZero addOp zero)) i =
              foldl1OrZero addOp zero (listGetOr [] xs i) := by
          intro xs
          induction xs with
          | nil => intro i hi; simp at hi
          | cons c cs ihc =>
            intro i hi
            cases i with
            | zero => rfl
            | succ i' => exact ihc i' (by simp at hi; omega)
        exact hAux chunkBlocks r.val (by simpa using hr)
      have hMem : listGetOr [] chunkBlocks r.val ∈ chunkBlocks := by
        have hAux : ∀ (xs : List (List α)) (i : Nat), i < xs.length → listGetOr [] xs i ∈ xs := by
          intro xs; induction xs with
          | nil => intro i hi; simp at hi
          | cons c cs ihc =>
            intro i hi
            cases i with
            | zero => exact List.mem_cons.mpr (Or.inl rfl)
            | succ i' => exact List.mem_cons_of_mem c (ihc i' (by simp at hi; omega))
        exact hAux chunkBlocks r.val (by simpa using hr)
      rw [hGet]
      exact hChunkId _ hMem
    refine ⟨hGpu, ?_⟩
    unfold p8Seq32W4SeqGpuExec p8Seq32W4SeqRefFoldl1
    rw [hGpu, hMapEq]
    exact hRefEq
  · intro chunkBlocks bp bpi hSurj hVal ldsInit
    have hHead : ∀ b ∈ chunkBlocks, ∀ h t, b = h :: t → ieeeF32AddBits 0 h = h := by
      intro b hb h t hEq
      subst hEq
      exact (ieeeF32AddBits_left_right_id_of_valid h (hVal (h :: t) hb h (by simp))).1
    have hChunkVal : ∀ b ∈ chunkBlocks, ValidNonNegZeroFp32 (foldl1OrZero ieeeF32AddBits 0 b) := by
      intro b hb
      have hEq := (p8Seq32Chunk_eq_foldl1OrZero ieeeF32AddBits 0 b (hHead b hb)).symm
      rw [hEq]
      exact foldl_ieeeF32AddBits_preserves_valid b 0 validNonNegZeroFp32_zero
        (fun x hx => (hVal b hb x hx).1)
    have hGpu := w4seqGpuExec_eq_ref ieeeF32AddBits 0
      (chunkBlocks.map (p8Seq32Chunk ieeeF32AddBits 0)) bp bpi hSurj ldsInit
    have hMapEq : chunkBlocks.map (p8Seq32Chunk ieeeF32AddBits 0) =
        chunkBlocks.map (foldl1OrZero ieeeF32AddBits 0) := by
      apply List.map_congr_left
      intro b hb
      exact p8Seq32Chunk_eq_foldl1OrZero ieeeF32AddBits 0 b (hHead b hb)
    have hRefEq : w4seqRef ieeeF32AddBits 0 (chunkBlocks.map (foldl1OrZero ieeeF32AddBits 0)) =
        w4seqRefFoldl1 ieeeF32AddBits 0 (chunkBlocks.map (foldl1OrZero ieeeF32AddBits 0)) := by
      apply w4seqRef_eq_foldl1
      intro r hr
      have hAux : ∀ (xs : List (List Nat)) (i : Nat), i < xs.length →
          listGetOr 0 (xs.map (foldl1OrZero ieeeF32AddBits 0)) i =
            foldl1OrZero ieeeF32AddBits 0 (listGetOr [] xs i) ∧
          listGetOr [] xs i ∈ xs := by
        intro xs; induction xs with
        | nil => intro i hi; simp at hi
        | cons c cs ihc =>
          intro i hi
          cases i with
          | zero => exact ⟨rfl, List.mem_cons.mpr (Or.inl rfl)⟩
          | succ i' =>
            have hSub := ihc i' (by simp at hi; omega)
            exact ⟨hSub.1, List.mem_cons_of_mem c hSub.2⟩
      have hG := hAux chunkBlocks r.val (by simpa using hr)
      rw [hG.1]
      exact (ieeeF32AddBits_left_right_id_of_valid _ (hChunkVal _ hG.2)).1
    have hValidOut : ValidNonNegZeroFp32
        (p8Seq32W4SeqGpuExec ieeeF32AddBits 0 chunkBlocks bp ldsInit) := by
      unfold p8Seq32W4SeqGpuExec
      rw [hGpu]
      unfold w4seqRef
      dsimp only []
      let chunks := chunkBlocks.map (p8Seq32Chunk ieeeF32AddBits 0)
      have hChunksLt : ∀ x ∈ chunks, x < 2 ^ 32 := by
        intro x hx
        rcases List.mem_map.mp hx with ⟨b, hb, rfl⟩
        exact (foldl_ieeeF32AddBits_preserves_valid b 0 validNonNegZeroFp32_zero
          (fun y hy => (hVal b hb y hy).1)).1
      have hGetLt : ∀ idx : Nat, listGetOr 0 chunks idx < 2 ^ 32 := by
        intro idx
        have hAux : ∀ (xs : List Nat) (i : Nat), (∀ x ∈ xs, x < 2 ^ 32) → listGetOr 0 xs i < 2 ^ 32 := by
          intro xs; induction xs with
          | nil => intro _ _; simp [listGetOr]
          | cons y ys ihy =>
            intro i hys
            cases i with
            | zero => exact hys y (by simp)
            | succ i' => exact ihy i' (fun z hz => hys z (by simp [hz]))
        exact hAux chunks idx hChunksLt
      have hSLt : ∀ (xs : List Nat), (∀ i ∈ xs, listGetOr 0 chunks i < 2 ^ 32) →
          (xs.map (listGetOr 0 chunks)).foldl ieeeF32AddBits 0 < 2 ^ 32 ∧
          ValidNonNegZeroFp32 ((xs.map (listGetOr 0 chunks)).foldl ieeeF32AddBits 0) := by
        intro xs hxs
        have hV := foldl_ieeeF32AddBits_preserves_valid (xs.map (listGetOr 0 chunks)) 0
          validNonNegZeroFp32_zero (fun v hv => by
            rcases List.mem_map.mp hv with ⟨i, hi, rfl⟩; exact hxs i hi)
        exact ⟨hV.1, hV⟩
      have hs0 := hSLt (stride4Indices chunks.length 0) (fun i _ => hGetLt i)
      have hs1 := hSLt (stride4Indices chunks.length 1) (fun i _ => hGetLt i)
      have hs2 := hSLt (stride4Indices chunks.length 2) (fun i _ => hGetLt i)
      have hs3 := hSLt (stride4Indices chunks.length 3) (fun i _ => hGetLt i)
      unfold w4seqCombine
      split
      · exact validNonNegZeroFp32_zero
      · exact hs0.2
      · exact ieeeF32AddBits_preserves_valid _ _ hs0.2 hs1.1
      · exact ieeeF32AddBits_preserves_valid _ _ (ieeeF32AddBits_preserves_valid _ _ hs0.2 hs1.1) hs2.1
      · exact ieeeF32AddBits_preserves_valid _ _
          (ieeeF32AddBits_preserves_valid _ _ (ieeeF32AddBits_preserves_valid _ _ hs0.2 hs1.1) hs2.1)
          hs3.1
    refine ⟨hGpu, ?_, hValidOut⟩
    unfold p8Seq32W4SeqGpuExec p8Seq32W4SeqRefFoldl1
    rw [hGpu, hMapEq]
    exact hRefEq
  · exact p8_seq32_w4seq_witness_exact

/-! ## 7. Cyclic `StaggerU` `blk64` Bijection, Pre-`WMMA` `NAT_CSR` Patch & `TORCH_STAGE_RNE` MoE Combine -/

/-- Division-free cyclic `StaggerU` `blk64` step map (`0` hardware division/modulo):
    wraps `blk_start + step` modulo `num_b64` via a single subtraction when `blk_start + step >= num_b64`. -/
def wrapBlk64 (num_b64 blk_start step : Nat) : Nat :=
  if blk_start + step < num_b64 then blk_start + step else blk_start + step - num_b64

/-- Division-free inverse of `wrapBlk64`, recovering `step < num_b64` from `blk64 < num_b64`. -/
def unWrapBlk64 (num_b64 blk_start blk64 : Nat) : Nat :=
  if blk_start ≤ blk64 then blk64 - blk_start else num_b64 + blk64 - blk_start

theorem wrapBlk64_lt (num_b64 blk_start step : Nat)
    (hB : blk_start < num_b64) (hS : step < num_b64) :
    wrapBlk64 num_b64 blk_start step < num_b64 := by
  unfold wrapBlk64
  split <;> omega

theorem unWrapBlk64_lt (num_b64 blk_start blk64 : Nat)
    (hB : blk_start < num_b64) (hK : blk64 < num_b64) :
    unWrapBlk64 num_b64 blk_start blk64 < num_b64 := by
  unfold unWrapBlk64
  split <;> omega

theorem wrapBlk64_eq_mod (num_b64 blk_start step : Nat)
    (hB : blk_start < num_b64) (hS : step < num_b64) :
    wrapBlk64 num_b64 blk_start step = (blk_start + step) % num_b64 := by
  unfold wrapBlk64
  by_cases hLt : blk_start + step < num_b64
  · simp only [hLt, ↓reduceIte]
    exact (Nat.mod_eq_of_lt hLt).symm
  · simp only [hLt, ↓reduceIte]
    have hGe : num_b64 ≤ blk_start + step := Nat.le_of_not_lt hLt
    have hSubLt : blk_start + step - num_b64 < num_b64 := by omega
    rw [Nat.mod_eq_sub_mod hGe, Nat.mod_eq_of_lt hSubLt]

theorem unWrapBlk64_wrapBlk64 (num_b64 blk_start step : Nat)
    (hB : blk_start < num_b64) (hS : step < num_b64) :
    unWrapBlk64 num_b64 blk_start (wrapBlk64 num_b64 blk_start step) = step := by
  unfold wrapBlk64 unWrapBlk64
  split <;> split <;> omega

theorem wrapBlk64_unWrapBlk64 (num_b64 blk_start blk64 : Nat)
    (hB : blk_start < num_b64) (hK : blk64 < num_b64) :
    wrapBlk64 num_b64 blk_start (unWrapBlk64 num_b64 blk_start blk64) = blk64 := by
  unfold wrapBlk64 unWrapBlk64
  split <;> split <;> omega

/-- Cyclic `StaggerU` `blk64` map lifted to `Fin num_b64 → Fin num_b64`. -/
def wrapBlk64Fin (num_b64 : Nat) (blk_start step : Fin num_b64) : Fin num_b64 :=
  ⟨wrapBlk64 num_b64 blk_start.val step.val,
   wrapBlk64_lt num_b64 blk_start.val step.val blk_start.isLt step.isLt⟩

/-- Inverse `unWrapBlk64` lifted to `Fin num_b64 → Fin num_b64`. -/
def unWrapBlk64Fin (num_b64 : Nat) (blk_start blk64 : Fin num_b64) : Fin num_b64 :=
  ⟨unWrapBlk64 num_b64 blk_start.val blk64.val,
   unWrapBlk64_lt num_b64 blk_start.val blk64.val blk_start.isLt blk64.isLt⟩

theorem wrapBlk64Fin_bijection (num_b64 : Nat) (blk_start : Fin num_b64) :
    (∀ step : Fin num_b64,
      unWrapBlk64Fin num_b64 blk_start (wrapBlk64Fin num_b64 blk_start step) = step) ∧
    (∀ blk64 : Fin num_b64,
      wrapBlk64Fin num_b64 blk_start (unWrapBlk64Fin num_b64 blk_start blk64) = blk64) ∧
    (∀ s1 s2 : Fin num_b64,
      wrapBlk64Fin num_b64 blk_start s1 = wrapBlk64Fin num_b64 blk_start s2 → s1 = s2) ∧
    (∀ blk64 : Fin num_b64, ∃ step : Fin num_b64, wrapBlk64Fin num_b64 blk_start step = blk64) := by
  have hLeft : ∀ step : Fin num_b64,
      unWrapBlk64Fin num_b64 blk_start (wrapBlk64Fin num_b64 blk_start step) = step := by
    intro step
    apply Fin.ext
    exact unWrapBlk64_wrapBlk64 num_b64 blk_start.val step.val blk_start.isLt step.isLt
  have hRight : ∀ blk64 : Fin num_b64,
      wrapBlk64Fin num_b64 blk_start (unWrapBlk64Fin num_b64 blk_start blk64) = blk64 := by
    intro blk64
    apply Fin.ext
    exact wrapBlk64_unWrapBlk64 num_b64 blk_start.val blk64.val blk_start.isLt blk64.isLt
  refine ⟨hLeft, hRight, ?_, ?_⟩
  · intro s1 s2 hEq
    have hL1 := hLeft s1
    have hL2 := hLeft s2
    rw [hEq] at hL1
    exact hL1.symm.trans hL2
  · intro blk64
    exact ⟨unWrapBlk64Fin num_b64 blk_start blk64, hRight blk64⟩

theorem wrapBlk64_pow2_eq_and (num_b64 p blk_start step : Nat)
    (hPow : num_b64 = 2 ^ p) (hB : blk_start < num_b64) (hS : step < num_b64) :
    wrapBlk64 num_b64 blk_start step = (blk_start + step) &&& (num_b64 - 1) := by
  rw [wrapBlk64_eq_mod num_b64 blk_start step hB hS, hPow, Nat.and_two_pow_sub_one_eq_mod]

theorem mt128_wave_uniformity (blk64_inter wave_id : Nat) (hWave : wave_id < 4) :
    ((blk64_inter * 64 + wave_id * 16) >>> 7) = (blk64_inter >>> 1) := by
  rw [Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow]
  have h128 : (2 ^ 7 : Nat) = 128 := by decide
  have h2 : (2 ^ 1 : Nat) = 2 := by decide
  rw [h128, h2]
  omega

/-- Exact `subfmt 21` lane admissibility predicate matching Rust
    `subfmt21_encode_lane(e_top, raw_bf16).is_some()` (`swizzled_matrix_tiles.rs:2182-2206`). -/
def subfmt21InWindow (eTop raw : Nat) : Bool :=
  let exp := extractExp 8 7 raw
  let mant := extractMan 7 raw
  if exp == 255 || eTop == 255 then false
  else if exp == 0 && mant == 0 then true
  else if eTop == 0 then false
  else if exp == 0 then eTop ≤ 14
  else exp ≤ eTop && eTop - exp ≤ 14

/-- Hardware `dyadic_1wmma_row_prescaled_rdna4<true>(21, eTop)` predicate
    (`vop3p_float_unpack.hpp:453`): `true` iff `1 <= eTop <= 14`. -/
def subfmt21RowPrescaled (eTop : Nat) : Bool :=
  (1 ≤ eTop) && (eTop ≤ 14)

theorem subfmt21_low_etop_zero_outliers (eTop raw : Nat)
    (hePos : 1 ≤ eTop) (heMax : eTop ≤ 14) (hRaw : raw < 65536)
    (hExpLe : extractExp 8 7 raw ≤ eTop) :
    let (sm, sh) := subfmt21EncodeLane eTop raw
    subfmt21InWindow eTop raw = true ∧
    sm < 256 ∧ sh < 16 ∧
    subfmt21DecodeRaw eTop sm sh = raw ∧
    subfmt21DecodeDyadicInt eTop sm sh * ((2 ^ eTop : Nat) : Int) =
      bf16ScaledExactInt raw * ((2 ^ 14 : Nat) : Int) ∧
    (extractExp 8 7 raw = 0 ∧ 1 ≤ extractMan 7 raw → sh = eTop + 1 ∧ sh ≤ 15) ∧
    (raw = 0x8000 → sm = 0x80 ∧ sh = 0) := by
  let exp := extractExp 8 7 raw
  let mant := extractMan 7 raw
  have hWin : subfmt21InWindow eTop raw = true := by
    unfold subfmt21InWindow
    dsimp only []
    have hbExp255 : (extractExp 8 7 raw == 255) = false := beq_false_of_ne (by omega)
    have hbETop255 : (eTop == 255) = false := beq_false_of_ne (by omega)
    have hbETop0 : (eTop == 0) = false := beq_false_of_ne (by omega)
    simp only [hbExp255, hbETop255, hbETop0, Bool.or_self, Bool.false_eq_true, ↓reduceIte]
    by_cases hE0 : extractExp 8 7 raw = 0
    · by_cases hM0 : extractMan 7 raw = 0
      · simp [hE0, hM0]
      · have hbM0 : (extractMan 7 raw == 0) = false := beq_false_of_ne hM0
        simp [hE0, hbM0, heMax]
    · have hbE0 : (extractExp 8 7 raw == 0) = false := beq_false_of_ne hE0
      simp only [hbE0, Bool.false_and, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq]
      omega
  have hDom : (extractExp 8 7 raw = 0 ∧ extractMan 7 raw = 0) ∨
      (extractExp 8 7 raw = 0 ∧ 1 ≤ extractMan 7 raw ∧ eTop ≤ 14) ∨
      (1 ≤ extractExp 8 7 raw ∧ extractExp 8 7 raw ≤ eTop ∧ eTop - extractExp 8 7 raw ≤ 14) := by
    by_cases hE0 : extractExp 8 7 raw = 0
    · by_cases hM0 : extractMan 7 raw = 0
      · exact Or.inl ⟨hE0, hM0⟩
      · exact Or.inr (Or.inl ⟨hE0, Nat.pos_of_ne_zero hM0, heMax⟩)
    · exact Or.inr (Or.inr ⟨Nat.pos_of_ne_zero hE0, hExpLe, by omega⟩)
  have hBij := subfmt21_byte_sm_nib_sh_bijection_exact.2.2.1 eTop raw hePos (by omega) hRaw hDom
  dsimp only [] at hBij ⊢
  refine ⟨hWin, hBij.1, hBij.2.1, hBij.2.2.1, hBij.2.2.2, ?_, ?_⟩
  · rintro ⟨hE0, hMPos⟩
    have hbETop0 : (eTop == 0) = false := beq_false_of_ne (by omega)
    have hbM0 : (extractMan 7 raw == 0) = false := beq_false_of_ne (by omega)
    have hSh : (subfmt21EncodeLane eTop raw).2 = eTop + 1 := by
      unfold subfmt21EncodeLane
      simp [hbETop0, hE0, hbM0]
    rw [hSh]
    omega
  · intro hNeg0
    subst hNeg0
    have hbETop0 : (eTop == 0) = false := beq_false_of_ne (by omega)
    have hSign80 : extractSign 8 7 0x8000 = 1 := by decide
    have hExp80 : extractExp 8 7 0x8000 = 0 := by decide
    have hMan80 : extractMan 7 0x8000 = 0 := by decide
    have hPack80 : subfmt21PackSm 1 0 = 0x80 := by decide
    unfold subfmt21EncodeLane
    simp [hbETop0, hSign80, hExp80, hMan80, hPack80]

theorem subfmt21_nat_csr_outlier_implies_eTop_ge_15 (eTop raw : Nat)
    (hRaw : raw < 65536) (_hFin : extractExp 8 7 raw < 255)
    (hRowEnv : extractExp 8 7 raw ≤ eTop)
    (hZeroRow : eTop = 0 → extractMan 7 raw = 0)
    (hOutlier : subfmt21InWindow eTop raw = false) :
    15 ≤ eTop ∧ subfmt21RowPrescaled eTop = false := by
  have heGe15 : 15 ≤ eTop := by
    by_cases hLt15 : eTop < 15
    · exfalso
      by_cases hE0 : eTop = 0
      · have hExp0 : extractExp 8 7 raw = 0 := by omega
        have hMan0 : extractMan 7 raw = 0 := hZeroRow hE0
        have hWinTrue : subfmt21InWindow eTop raw = true := by
          unfold subfmt21InWindow
          simp [hE0, hExp0, hMan0]
        rw [hWinTrue] at hOutlier
        cases hOutlier
      · have hWinTrue := (subfmt21_low_etop_zero_outliers eTop raw (by omega) (by omega) hRaw hRowEnv).1
        rw [hWinTrue] at hOutlier
        cases hOutlier
    · omega
  have hPresFalse : subfmt21RowPrescaled eTop = false := by
    unfold subfmt21RowPrescaled
    simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
    right
    omega
  exact ⟨heGe15, hPresFalse⟩

/-- Sub-tile `g ∈ {0..3}` of `[16 x 64]` Wave32 `wt_s8` tile for column `col_in64 < 64`. -/
def wtTileG (col_in64 : Nat) : Nat :=
  (col_in64 >>> 4) &&& 3

/-- Wave32 `lane ∈ {0..31}` of `[16 x 64]` `wt_s8` tile for `(r < 16, col_in64 < 64)`. -/
def wtTileLane (r col_in64 : Nat) : Nat :=
  ((col_in64 >>> 3) &&& 1) * 16 + r

/-- In-lane `BF16` element index `k8 ∈ {0..7}` for `col_in64 < 64`. -/
def wtTileK8 (col_in64 : Nat) : Nat :=
  col_in64 &&& 7

/-- Packed `u32` word index `pairIdx ∈ {0..3}` inside `short8` `wt_s8` for `col_in64 < 64`. -/
def wtTilePairIdx (col_in64 : Nat) : Nat :=
  wtTileK8 col_in64 >>> 1

/-- Packed halfword index `hiHalf ∈ {0, 1}` inside `u32` word `pairIdx` for `col_in64 < 64`. -/
def wtTileHiHalf (col_in64 : Nat) : Nat :=
  wtTileK8 col_in64 &&& 1

/-- Inverse row `r ∈ {0..15}` from Wave32 `lane < 32`. -/
def wtTileInvR (lane : Nat) : Nat :=
  lane &&& 15

/-- Inverse column `col_in64 ∈ {0..63}` from `(g < 4, lane < 32, pairIdx < 4, hiHalf < 2)`. -/
def wtTileInvCol (g lane pairIdx hiHalf : Nat) : Nat :=
  g * 16 + ((lane >>> 4) &&& 1) * 8 + pairIdx * 2 + hiHalf

theorem wtTile_coord_bounds (r col_in64 g lane pairIdx hiHalf : Nat)
    (hr : r < 16) (_hcol : col_in64 < 64)
    (hg : g < 4) (_hlane : lane < 32) (hp : pairIdx < 4) (hh : hiHalf < 2) :
    wtTileG col_in64 < 4 ∧
    wtTileLane r col_in64 < 32 ∧
    wtTileK8 col_in64 < 8 ∧
    wtTilePairIdx col_in64 < 4 ∧
    wtTileHiHalf col_in64 < 2 ∧
    wtTileInvR lane < 16 ∧
    wtTileInvCol g lane pairIdx hiHalf < 64 := by
  have hAnd1 : ∀ n : Nat, n &&& 1 = n % 2 := fun n => by
    rw [show (1 : Nat) = 2 ^ 1 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
  have hAnd3 : ∀ n : Nat, n &&& 3 = n % 4 := fun n => by
    rw [show (3 : Nat) = 2 ^ 2 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
  have hAnd7 : ∀ n : Nat, n &&& 7 = n % 8 := fun n => by
    rw [show (7 : Nat) = 2 ^ 3 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
  have hAnd15 : ∀ n : Nat, n &&& 15 = n % 16 := fun n => by
    rw [show (15 : Nat) = 2 ^ 4 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
  simp only [wtTileG, wtTileLane, wtTilePairIdx, wtTileHiHalf, wtTileK8, wtTileInvR, wtTileInvCol,
             Nat.shiftRight_eq_div_pow, hAnd1, hAnd3, hAnd7, hAnd15]
  simp only [show (2 ^ 1 : Nat) = 2 from rfl, show (2 ^ 3 : Nat) = 8 from rfl,
             show (2 ^ 4 : Nat) = 16 from rfl]
  refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩

theorem wtTile_coord_bijection (r col_in64 g lane pairIdx hiHalf : Nat)
    (hr : r < 16) (hcol : col_in64 < 64)
    (hg : g < 4) (hlane : lane < 32) (hp : pairIdx < 4) (hh : hiHalf < 2) :
    wtTileInvR (wtTileLane r col_in64) = r ∧
    wtTileInvCol (wtTileG col_in64) (wtTileLane r col_in64)
      (wtTilePairIdx col_in64) (wtTileHiHalf col_in64) = col_in64 ∧
    wtTileG (wtTileInvCol g lane pairIdx hiHalf) = g ∧
    wtTileLane (wtTileInvR lane) (wtTileInvCol g lane pairIdx hiHalf) = lane ∧
    wtTilePairIdx (wtTileInvCol g lane pairIdx hiHalf) = pairIdx ∧
    wtTileHiHalf (wtTileInvCol g lane pairIdx hiHalf) = hiHalf ∧
    wtTileLane r col_in64 =
      (wave32Lane ⟨(col_in64 >>> 3) &&& 1, by
        rw [Nat.shiftRight_eq_div_pow, show (1 : Nat) = 2 ^ 1 - 1 from rfl,
            Nat.and_two_pow_sub_one_eq_mod]; omega⟩ ⟨r, hr⟩).val := by
  have hWaveEq : wtTileLane r col_in64 =
      (wave32Lane ⟨(col_in64 >>> 3) &&& 1, by
        rw [Nat.shiftRight_eq_div_pow, show (1 : Nat) = 2 ^ 1 - 1 from rfl,
            Nat.and_two_pow_sub_one_eq_mod]; omega⟩ ⟨r, hr⟩).val := rfl
  have hAnd1 : ∀ n : Nat, n &&& 1 = n % 2 := fun n => by
    rw [show (1 : Nat) = 2 ^ 1 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
  have hAnd3 : ∀ n : Nat, n &&& 3 = n % 4 := fun n => by
    rw [show (3 : Nat) = 2 ^ 2 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
  have hAnd7 : ∀ n : Nat, n &&& 7 = n % 8 := fun n => by
    rw [show (7 : Nat) = 2 ^ 3 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
  have hAnd15 : ∀ n : Nat, n &&& 15 = n % 16 := fun n => by
    rw [show (15 : Nat) = 2 ^ 4 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, hWaveEq⟩
  all_goals
    simp only [wtTileG, wtTileLane, wtTilePairIdx, wtTileHiHalf, wtTileK8, wtTileInvR, wtTileInvCol,
               Nat.shiftRight_eq_div_pow, hAnd1, hAnd3, hAnd7, hAnd15]
    simp only [show (2 ^ 1 : Nat) = 2 from rfl, show (2 ^ 3 : Nat) = 8 from rfl,
               show (2 ^ 4 : Nat) = 16 from rfl]
    omega

/-- Read halfword `hiHalf ∈ {0, 1}` (`bits [15:0]` or `[31:16]`) from a `32`-bit `u32` word. -/
def readU32Halfword (w hiHalf : Nat) : Nat :=
  (w >>> (hiHalf * 16)) &&& 0xFFFF

/-- Pre-`WMMA` `BF16` `NAT_CSR` `u32` halfword register patcher matching C++:
    `(pair & (hiHalf == 0 ? 0xFFFF0000 : 0x0000FFFF)) | (((csr_cv >> 16) & 0xFFFF) << (hiHalf * 16))`. -/
def patchWtS8Pair (pair hiHalf csr_cv : Nat) : Nat :=
  (pair &&& (if hiHalf == 0 then 0xFFFF0000 else 0x0000FFFF)) |||
    (((csr_cv >>> 16) &&& 0xFFFF) <<< (hiHalf * 16))

private theorem nat_and_ffff0000_of_lt (x : Nat) (hx : x < 2 ^ 32) :
    x &&& 0xFFFF0000 = (x / 65536) * 65536 := by
  have hBv := and_ffff0000_toNat (BitVec.ofNat 32 x)
  rw [BitVec.toNat_and, BitVec.toNat_ofNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hx] at hBv
  have hMaskMod : (0xFFFF0000 : Nat) % 2 ^ 32 = 0xFFFF0000 := by decide
  rw [hMaskMod] at hBv
  exact hBv

theorem patchWtS8Pair_spec (pair hiHalf raw_bf16 : Nat)
    (hPair : pair < 2 ^ 32) (hHalf : hiHalf < 2) :
    let csr_cv := (raw_bf16 &&& 0xFFFF) <<< 16
    let patched := patchWtS8Pair pair hiHalf csr_cv
    patched < 2 ^ 32 ∧
    readU32Halfword patched hiHalf = raw_bf16 &&& 0xFFFF ∧
    (∀ h : Nat, h < 2 → h ≠ hiHalf → readU32Halfword patched h = readU32Halfword pair h) := by
  dsimp only []
  have h2p16 : (2 ^ 16 : Nat) = 65536 := by decide
  have h16 : (0xFFFF : Nat) = 2 ^ 16 - 1 := rfl
  have hAnd65535 : ∀ n : Nat, n &&& 0xFFFF = n % 65536 := fun n => by
    rw [h16, Nat.and_two_pow_sub_one_eq_mod, h2p16]
  have hValLt : raw_bf16 &&& 0xFFFF < 65536 := by
    rw [hAnd65535]; exact Nat.mod_lt _ (by decide)
  have hCsrShift : (((raw_bf16 &&& 0xFFFF) <<< 16) >>> 16) &&& 0xFFFF = raw_bf16 &&& 0xFFFF := by
    rw [Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow, Nat.mul_div_cancel _ (by decide : 0 < 2 ^ 16),
        hAnd65535, Nat.mod_eq_of_lt hValLt]
  have hPairLoEq : pair &&& 0x0000FFFF = pair % 65536 := hAnd65535 pair
  by_cases h0 : hiHalf = 0
  · subst h0
    have hPatEq : patchWtS8Pair pair 0 ((raw_bf16 &&& 0xFFFF) <<< 16) =
        (pair / 65536) * 65536 + raw_bf16 % 65536 := by
      unfold patchWtS8Pair
      simp only [beq_self_eq_true, ↓reduceIte, Nat.zero_mul, Nat.shiftLeft_zero, hCsrShift]
      rw [nat_and_ffff0000_of_lt pair hPair]
      have hSh := shiftLeft_or_eq_mul_add (pair / 65536) (raw_bf16 &&& 0xFFFF) 16 (by omega)
      rw [Nat.shiftLeft_eq, h2p16, hAnd65535] at hSh
      rw [hAnd65535]
      exact hSh
    rw [hPatEq]
    refine ⟨by omega, ?_, ?_⟩
    · unfold readU32Halfword
      simp only [Nat.zero_mul, Nat.shiftRight_zero, hAnd65535]
      omega
    · intro h hh hNe
      have hh1 : h = 1 := by omega
      subst hh1
      unfold readU32Halfword
      simp only [Nat.one_mul, Nat.shiftRight_eq_div_pow, hAnd65535, h2p16]
      omega
  · have h1 : hiHalf = 1 := by omega
    subst h1
    have hPatEq : patchWtS8Pair pair 1 ((raw_bf16 &&& 0xFFFF) <<< 16) =
        (raw_bf16 % 65536) * 65536 + (pair % 65536) := by
      unfold patchWtS8Pair
      have hB : ((1 : Nat) == 0) = false := rfl
      simp only [hB, Bool.false_eq_true, ↓reduceIte, Nat.one_mul, hCsrShift]
      rw [nat_or_comm, hPairLoEq]
      have hSh := shiftLeft_or_eq_mul_add (raw_bf16 &&& 0xFFFF) (pair % 65536) 16 (by omega)
      rw [hSh, hAnd65535, h2p16]
    rw [hPatEq]
    refine ⟨by omega, ?_, ?_⟩
    · unfold readU32Halfword
      simp only [Nat.one_mul, Nat.shiftRight_eq_div_pow, hAnd65535, h2p16]
      omega
    · intro h hh hNe
      have hh0 : h = 0 := by omega
      subst hh0
      unfold readU32Halfword
      simp only [Nat.zero_mul, Nat.shiftRight_zero, hAnd65535]
      omega

/-- Wave32 `[16 x 64]` `wt_s8` register state across `(g : Fin 4, lane : Fin 32, pairIdx : Fin 4)`. -/
abbrev WtS8TileState := Fin 4 → Fin 32 → Fin 4 → Nat

/-- Pack a `[16 x 64]` `BF16` matrix into Wave32 `wt_s8` `u32` registers across `(g, lane, pairIdx)`. -/
def wtS8FromMatrix (mat : Fin 16 → Fin 64 → Nat) : WtS8TileState :=
  fun g lane pairIdx =>
    let r : Fin 16 := ⟨wtTileInvR lane.val,
      (wtTile_coord_bounds 0 0 g.val lane.val pairIdx.val 0 (by decide) (by decide)
        g.isLt lane.isLt pairIdx.isLt (by decide)).2.2.2.2.2.1⟩
    let col0 : Fin 64 := ⟨wtTileInvCol g.val lane.val pairIdx.val 0,
      (wtTile_coord_bounds 0 0 g.val lane.val pairIdx.val 0 (by decide) (by decide)
        g.isLt lane.isLt pairIdx.isLt (by decide)).2.2.2.2.2.2⟩
    let col1 : Fin 64 := ⟨wtTileInvCol g.val lane.val pairIdx.val 1,
      (wtTile_coord_bounds 0 0 g.val lane.val pairIdx.val 1 (by decide) (by decide)
        g.isLt lane.isLt pairIdx.isLt (by decide)).2.2.2.2.2.2⟩
    (mat r col0 &&& 0xFFFF) ||| ((mat r col1 &&& 0xFFFF) <<< 16)

/-- Read the `16`-bit `BF16` element at `(r, col_in64)` from Wave32 `wt_s8` `u32` state. -/
def readWtS8TileElem (st : WtS8TileState) (r : Fin 16) (col_in64 : Fin 64) : Nat :=
  let b := wtTile_coord_bounds r.val col_in64.val 0 0 0 0 r.isLt col_in64.isLt
    (by decide) (by decide) (by decide) (by decide)
  let g : Fin 4 := ⟨wtTileG col_in64.val, b.1⟩
  let lane : Fin 32 := ⟨wtTileLane r.val col_in64.val, b.2.1⟩
  let pairIdx : Fin 4 := ⟨wtTilePairIdx col_in64.val, b.2.2.2.1⟩
  readU32Halfword (st g lane pairIdx) (wtTileHiHalf col_in64.val)

/-- Apply one pre-`WMMA` `NAT_CSR` patch `(r, col_in64, raw_bf16)` to `WtS8TileState`
    using `csr_cv = (raw_bf16 &&& 0xFFFF) <<< 16`. -/
def patchWtS8Tile (st : WtS8TileState) (r : Fin 16) (col_in64 : Fin 64) (raw_bf16 : Nat) :
    WtS8TileState :=
  fun g lane pairIdx =>
    if g.val = wtTileG col_in64.val ∧
       lane.val = wtTileLane r.val col_in64.val ∧
       pairIdx.val = wtTilePairIdx col_in64.val then
      patchWtS8Pair (st g lane pairIdx) (wtTileHiHalf col_in64.val) ((raw_bf16 &&& 0xFFFF) <<< 16)
    else st g lane pairIdx

theorem wtS8FromMatrix_spec (mat : Fin 16 → Fin 64 → Nat) :
    (∀ g lane pairIdx, wtS8FromMatrix mat g lane pairIdx < 2 ^ 32) ∧
    (∀ (r : Fin 16) (col : Fin 64),
      readWtS8TileElem (wtS8FromMatrix mat) r col = mat r col &&& 0xFFFF) := by
  have h2p16 : (2 ^ 16 : Nat) = 65536 := by decide
  have h16 : (0xFFFF : Nat) = 2 ^ 16 - 1 := rfl
  have hMaskLt : ∀ v : Nat, v &&& 0xFFFF < 2 ^ 16 := fun v => by
    rw [h16, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_lt _ (by decide)
  refine ⟨?_, ?_⟩
  · intro g lane pairIdx
    unfold wtS8FromMatrix
    dsimp only []
    rw [nat_or_comm]
    let r : Fin 16 := ⟨wtTileInvR lane.val,
      (wtTile_coord_bounds 0 0 g.val lane.val pairIdx.val 0 (by decide) (by decide)
        g.isLt lane.isLt pairIdx.isLt (by decide)).2.2.2.2.2.1⟩
    let col0 : Fin 64 := ⟨wtTileInvCol g.val lane.val pairIdx.val 0,
      (wtTile_coord_bounds 0 0 g.val lane.val pairIdx.val 0 (by decide) (by decide)
        g.isLt lane.isLt pairIdx.isLt (by decide)).2.2.2.2.2.2⟩
    let col1 : Fin 64 := ⟨wtTileInvCol g.val lane.val pairIdx.val 1,
      (wtTile_coord_bounds 0 0 g.val lane.val pairIdx.val 1 (by decide) (by decide)
        g.isLt lane.isLt pairIdx.isLt (by decide)).2.2.2.2.2.2⟩
    have hSh := shiftLeft_or_eq_mul_add
      (mat r col1 &&& 0xFFFF) (mat r col0 &&& 0xFFFF) 16 (hMaskLt _)
    change (mat r col1 &&& 0xFFFF) <<< 16 ||| (mat r col0 &&& 0xFFFF) < 2 ^ 32
    rw [hSh, h2p16]
    have hA := hMaskLt (mat r col1)
    have hB := hMaskLt (mat r col0)
    rw [h2p16] at hA hB
    omega
  · intro r col
    unfold readWtS8TileElem wtS8FromMatrix readU32Halfword
    dsimp only []
    have hBij := wtTile_coord_bijection r.val col.val 0 0 0 0 r.isLt col.isLt
      (by decide) (by decide) (by decide) (by decide)
    have hBnd := wtTile_coord_bounds r.val col.val 0 0 0 0 r.isLt col.isLt
      (by decide) (by decide) (by decide) (by decide)
    let r' : Fin 16 := ⟨wtTileInvR (wtTileLane r.val col.val),
      (wtTile_coord_bounds 0 0 (wtTileG col.val) (wtTileLane r.val col.val)
        (wtTilePairIdx col.val) 0 (by decide) (by decide)
        hBnd.1 hBnd.2.1 hBnd.2.2.2.1 (by decide)).2.2.2.2.2.1⟩
    let col0' : Fin 64 := ⟨wtTileInvCol (wtTileG col.val) (wtTileLane r.val col.val)
        (wtTilePairIdx col.val) 0,
      (wtTile_coord_bounds 0 0 (wtTileG col.val) (wtTileLane r.val col.val)
        (wtTilePairIdx col.val) 0 (by decide) (by decide)
        hBnd.1 hBnd.2.1 hBnd.2.2.2.1 (by decide)).2.2.2.2.2.2⟩
    let col1' : Fin 64 := ⟨wtTileInvCol (wtTileG col.val) (wtTileLane r.val col.val)
        (wtTilePairIdx col.val) 1,
      (wtTile_coord_bounds 0 0 (wtTileG col.val) (wtTileLane r.val col.val)
        (wtTilePairIdx col.val) 1 (by decide) (by decide)
        hBnd.1 hBnd.2.1 hBnd.2.2.2.1 (by decide)).2.2.2.2.2.2⟩
    have hR : r' = r := Fin.ext hBij.1
    rw [nat_or_comm]
    have hSh := shiftLeft_or_eq_mul_add
      (mat r' col1' &&& 0xFFFF) (mat r' col0' &&& 0xFFFF) 16 (hMaskLt (mat r' col0'))
    change ((((mat r' col1' &&& 0xFFFF) <<< 16) ||| (mat r' col0' &&& 0xFFFF)) >>>
      (wtTileHiHalf col.val * 16)) &&& 0xFFFF = mat r col &&& 0xFFFF
    rw [hSh]
    have hHalfLt : wtTileHiHalf col.val < 2 := hBnd.2.2.2.2.1
    by_cases h0 : wtTileHiHalf col.val = 0
    · have hCol0 : col0' = col := by
        apply Fin.ext; dsimp only [col0']; rw [← h0]; exact hBij.2.1
      have hOuter : ∀ x : Nat, x &&& 0xFFFF = x % 2 ^ 16 := fun x => by
        rw [h16, Nat.and_two_pow_sub_one_eq_mod]
      rw [h0, Nat.zero_mul, Nat.shiftRight_zero,
          hOuter ((mat r' col1' &&& 0xFFFF) * 2 ^ 16 + (mat r' col0' &&& 0xFFFF)),
          Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt (hMaskLt (mat r' col0')), hR, hCol0]
    · have h1 : wtTileHiHalf col.val = 1 := by omega
      have hCol1 : col1' = col := by
        apply Fin.ext; dsimp only [col1']; rw [← h1]; exact hBij.2.1
      rw [h1, Nat.one_mul, Nat.shiftRight_eq_div_pow, h16, Nat.and_two_pow_sub_one_eq_mod,
          hR, hCol1]
      have hA := hMaskLt (mat r col)
      have hB := hMaskLt (mat r col0')
      rw [h2p16] at hA hB ⊢
      have hDiv : ((mat r col &&& 0xFFFF) * 65536 + (mat r col0' &&& 0xFFFF)) / 65536 =
          mat r col &&& 0xFFFF := by
        omega
      rw [hDiv, Nat.mod_eq_of_lt hA]

theorem patchWtS8Tile_exact (st : WtS8TileState)
    (hSt : ∀ g lane pairIdx, st g lane pairIdx < 2 ^ 32)
    (r : Fin 16) (col_in64 : Fin 64) (raw_bf16 : Nat) :
    let st' := patchWtS8Tile st r col_in64 raw_bf16
    (∀ g lane pairIdx, st' g lane pairIdx < 2 ^ 32) ∧
    readWtS8TileElem st' r col_in64 = raw_bf16 &&& 0xFFFF ∧
    (∀ r' : Fin 16, ∀ col' : Fin 64, (r' ≠ r ∨ col' ≠ col_in64) →
      readWtS8TileElem st' r' col' = readWtS8TileElem st r' col') ∧
    (∀ g' : Fin 4, ∀ lane' : Fin 32, ∀ pairIdx' : Fin 4,
      (g'.val ≠ wtTileG col_in64.val ∨ lane'.val ≠ wtTileLane r.val col_in64.val ∨
       pairIdx'.val ≠ wtTilePairIdx col_in64.val) →
      st' g' lane' pairIdx' = st g' lane' pairIdx') := by
  have hBnd := wtTile_coord_bounds r.val col_in64.val 0 0 0 0 r.isLt col_in64.isLt
    (by decide) (by decide) (by decide) (by decide)
  have hP := patchWtS8Pair_spec
    (st ⟨wtTileG col_in64.val, hBnd.1⟩ ⟨wtTileLane r.val col_in64.val, hBnd.2.1⟩
      ⟨wtTilePairIdx col_in64.val, hBnd.2.2.2.1⟩)
    (wtTileHiHalf col_in64.val) raw_bf16 (hSt _ _ _) hBnd.2.2.2.2.1
  dsimp only [] at hP
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro g lane pairIdx
    unfold patchWtS8Tile
    split
    · next hMatch =>
      have hg : g = ⟨wtTileG col_in64.val, hBnd.1⟩ := Fin.ext hMatch.1
      have hl : lane = ⟨wtTileLane r.val col_in64.val, hBnd.2.1⟩ := Fin.ext hMatch.2.1
      have hp : pairIdx = ⟨wtTilePairIdx col_in64.val, hBnd.2.2.2.1⟩ := Fin.ext hMatch.2.2
      rw [hg, hl, hp]
      exact hP.1
    · exact hSt g lane pairIdx
  · unfold readWtS8TileElem patchWtS8Tile
    simp only [and_self, ↓reduceIte]
    exact hP.2.1
  · intro r' col' hNe
    unfold readWtS8TileElem patchWtS8Tile
    dsimp only []
    by_cases hSameWord :
        wtTileG col'.val = wtTileG col_in64.val ∧
        wtTileLane r'.val col'.val = wtTileLane r.val col_in64.val ∧
        wtTilePairIdx col'.val = wtTilePairIdx col_in64.val
    · simp only [hSameWord]
      have hHalfNe : wtTileHiHalf col'.val ≠ wtTileHiHalf col_in64.val := by
        intro hHalfEq
        have hBij1 := wtTile_coord_bijection r'.val col'.val 0 0 0 0 r'.isLt col'.isLt
          (by decide) (by decide) (by decide) (by decide)
        have hBij2 := wtTile_coord_bijection r.val col_in64.val 0 0 0 0 r.isLt col_in64.isLt
          (by decide) (by decide) (by decide) (by decide)
        have hrEq : r' = r := Fin.ext (by rw [← hBij1.1, ← hBij2.1, hSameWord.2.1])
        have hcEq : col' = col_in64 := Fin.ext (by
          rw [← hBij1.2.1, ← hBij2.2.1, hSameWord.1, hSameWord.2.1, hSameWord.2.2, hHalfEq])
        rcases hNe with hNr | hNc
        · exact hNr hrEq
        · exact hNc hcEq
      have hg : (⟨wtTileG col'.val, (wtTile_coord_bounds r'.val col'.val 0 0 0 0 r'.isLt col'.isLt
          (by decide) (by decide) (by decide) (by decide)).1⟩ : Fin 4) =
          ⟨wtTileG col_in64.val, hBnd.1⟩ := Fin.ext hSameWord.1
      have hl : (⟨wtTileLane r'.val col'.val, (wtTile_coord_bounds r'.val col'.val 0 0 0 0 r'.isLt col'.isLt
          (by decide) (by decide) (by decide) (by decide)).2.1⟩ : Fin 32) =
          ⟨wtTileLane r.val col_in64.val, hBnd.2.1⟩ := Fin.ext hSameWord.2.1
      have hp : (⟨wtTilePairIdx col'.val, (wtTile_coord_bounds r'.val col'.val 0 0 0 0 r'.isLt col'.isLt
          (by decide) (by decide) (by decide) (by decide)).2.2.2.1⟩ : Fin 4) =
          ⟨wtTilePairIdx col_in64.val, hBnd.2.2.2.1⟩ := Fin.ext hSameWord.2.2
      exact hP.2.2 (wtTileHiHalf col'.val) (wtTile_coord_bounds r'.val col'.val 0 0 0 0 r'.isLt col'.isLt
        (by decide) (by decide) (by decide) (by decide)).2.2.2.2.1 hHalfNe
    · simp only [hSameWord, ↓reduceIte]
  · intro g' lane' pairIdx' hNe
    unfold patchWtS8Tile
    split
    · next hEq =>
      exfalso
      rcases hNe with hG | hL | hP'
      · exact hG hEq.1
      · exact hL hEq.2.1
      · exact hP' hEq.2.2
    · rfl

theorem patchWtS8TileList_exact (st : WtS8TileState)
    (hSt : ∀ g lane pairIdx, st g lane pairIdx < 2 ^ 32)
    (patches : List (Fin 16 × Fin 64 × Nat))
    (hDisjoint : patches.Pairwise (fun a b => a.1 ≠ b.1 ∨ a.2.1 ≠ b.2.1)) :
    let st' := patches.foldl (fun acc p => patchWtS8Tile acc p.1 p.2.1 p.2.2) st
    (∀ g lane pairIdx, st' g lane pairIdx < 2 ^ 32) ∧
    (∀ p ∈ patches, readWtS8TileElem st' p.1 p.2.1 = p.2.2 &&& 0xFFFF) ∧
    (∀ r' : Fin 16, ∀ col' : Fin 64,
      (∀ p ∈ patches, p.1 ≠ r' ∨ p.2.1 ≠ col') →
      readWtS8TileElem st' r' col' = readWtS8TileElem st r' col') := by
  induction patches generalizing st with
  | nil =>
    exact ⟨hSt, fun _ hp => False.elim (List.not_mem_nil hp), fun _ _ _ => rfl⟩
  | cons hd tl ih =>
    have hHead := patchWtS8Tile_exact st hSt hd.1 hd.2.1 hd.2.2
    rcases List.pairwise_cons.mp hDisjoint with ⟨hHdNotInTl, hTlDisj⟩
    have hIh := ih (patchWtS8Tile st hd.1 hd.2.1 hd.2.2) hHead.1 hTlDisj
    dsimp only [] at hHead hIh ⊢
    simp only [List.foldl_cons]
    refine ⟨hIh.1, ?_, ?_⟩
    · intro p hp
      rcases List.mem_cons.mp hp with rfl | hpTl
      · have hNotInTl : ∀ q ∈ tl, q.1 ≠ p.1 ∨ q.2.1 ≠ p.2.1 := fun q hq => by
          have h := hHdNotInTl q hq
          rcases h with h1 | h2
          · exact Or.inl h1.symm
          · exact Or.inr h2.symm
        rw [hIh.2.2 p.1 p.2.1 hNotInTl]
        exact hHead.2.1
      · exact hIh.2.1 p hpTl
    · intro r' col' hNotMem
      rw [hIh.2.2 r' col' (fun p hp => hNotMem p (List.mem_cons_of_mem hd hp))]
      exact hHead.2.2.1 r' col' (by
        rcases hNotMem hd (List.mem_cons.mpr (Or.inl rfl)) with h1 | h2
        · exact Or.inl h1.symm
        · exact Or.inr h2.symm)

/-- Per-route `BF16` weighted term in `OlmoeExperts` / `run_rdna4_moe_combine_rne_common`:
    `round_bf16(round_bf16(down_f32) * round_bf16(route_weight_f32))` as `FP32` bits. -/
def bf16WeightedRouteTerm (ops : OlmoeFp32Ops) (r : OlmoeRouteEntry) : Nat :=
  let expRnd := roundF32BitsToBf16F32Bits r.downF32
  let ewRnd := roundF32BitsToBf16F32Bits r.routeWeightF32
  roundF32BitsToBf16F32Bits (ops.f32Mul expRnd ewRnd)

/-- Direct PyTorch reference `OlmoeExperts` combine:
    `weighted_out.view(num_tokens, top_k, hidden_dim).sum(dim=1).to(bfloat16)` — accumulates
    `bf16WeightedRouteTerm` sequentially in slot order `0 .. top_k - 1` using non-contracted
    `FP32` addition and applies ONE final `FP32 -> BF16` RNE rounding. -/
def pytorchRefCombineFp32SumBf16 (ops : OlmoeFp32Ops) (routes : List OlmoeRouteEntry) : Nat :=
  roundF32BitsToBf16U16 (routes.foldl (fun acc r => ops.f32Add acc (bf16WeightedRouteTerm ops r)) 0)

/-- Single slot step of the rolled GPU `run_rdna4_moe_combine_rne_common`
    (`torch_stage_rne = true`, `BF16` output) loop (`moe_dyadic_strict_fallback.hpp`):
    skips invalid/zero-weight slots (`!(eid < numExperts) ∨ (ew &&& 0x7FFFFFFF) == 0`),
    otherwise accumulates `bf16WeightedRouteTerm` directly in `FP32`. -/
def gpuCombineFp32SlotStep (ops : OlmoeFp32Ops) (numExperts : Nat) (acc : Nat)
    (r : OlmoeRouteEntry) : Nat :=
  if r.expertId < numExperts && (r.routeWeightF32 &&& 0x7FFFFFFF) != 0 then
    ops.f32Add acc (bf16WeightedRouteTerm ops r)
  else acc

/-- Rolled `slot = 0 .. routes.length - 1` loop matching `for (u32 slot = 0u; slot < top_k; ++slot)`
    in `run_rdna4_moe_combine_rne_common`. -/
def gpuCombineFp32SlotLoopGo (ops : OlmoeFp32Ops) (numExperts : Nat)
    (routes : List OlmoeRouteEntry) (slot acc : Nat) : Nat :=
  if h : slot < routes.length then
    let nextAcc := gpuCombineFp32SlotStep ops numExperts acc (listGetOr ⟨0, 0, 0, 0⟩ routes slot)
    gpuCombineFp32SlotLoopGo ops numExperts routes (slot + 1) nextAcc
  else acc
termination_by routes.length - slot

/-- Rolled GPU `run_rdna4_moe_combine_rne_common` (`torch_stage_rne = true`, `BF16` output)
    combine result after ONE final `f32_bits_to_bf16_u16_rdna4`. -/
def gpuCombineFp32TorchStageRne (ops : OlmoeFp32Ops) (numExperts : Nat)
    (routes : List OlmoeRouteEntry) : Nat :=
  roundF32BitsToBf16U16 (gpuCombineFp32SlotLoopGo ops numExperts routes 0 0)

private theorem listGetOr_append_right_zero {α : Type} (d : α) (ys xs : List α) (h : α) :
    listGetOr d (ys ++ (h :: xs)) ys.length = h := by
  induction ys with
  | nil => rfl
  | cons y ys' ih =>
    simp only [List.cons_append, List.length_cons]
    exact ih

theorem gpuCombineFp32SlotLoopGo_eq_foldl (ops : OlmoeFp32Ops) (numExperts : Nat)
    (routes : List OlmoeRouteEntry) :
    gpuCombineFp32SlotLoopGo ops numExperts routes 0 0 =
      routes.foldl (gpuCombineFp32SlotStep ops numExperts) 0 := by
  have hAux : ∀ (xs ys : List OlmoeRouteEntry) (acc : Nat),
      gpuCombineFp32SlotLoopGo ops numExperts (ys ++ xs) ys.length acc =
        xs.foldl (gpuCombineFp32SlotStep ops numExperts) acc := by
    intro xs
    induction xs with
    | nil =>
      intro ys acc
      rw [gpuCombineFp32SlotLoopGo]
      simp
    | cons r rs ih =>
      intro ys acc
      rw [gpuCombineFp32SlotLoopGo]
      have hLt : ys.length < (ys ++ (r :: rs)).length := by simp
      simp only [hLt, ↓reduceDIte]
      rw [listGetOr_append_right_zero]
      have hApp : ys ++ (r :: rs) = (ys ++ [r]) ++ rs := by simp
      have hLen : ys.length + 1 = (ys ++ [r]).length := by simp
      rw [hApp, hLen]
      exact ih (ys ++ [r]) (gpuCombineFp32SlotStep ops numExperts acc r)
  simpa using hAux routes [] 0

theorem gpuCombineFp32TorchStageRne_eq_pytorch_active (ops : OlmoeFp32Ops) (numExperts : Nat)
    (routes : List OlmoeRouteEntry)
    (hActive : ∀ r ∈ routes, r.expertId < numExperts ∧ (r.routeWeightF32 &&& 0x7FFFFFFF) ≠ 0) :
    gpuCombineFp32TorchStageRne ops numExperts routes = pytorchRefCombineFp32SumBf16 ops routes := by
  unfold gpuCombineFp32TorchStageRne pytorchRefCombineFp32SumBf16
  rw [gpuCombineFp32SlotLoopGo_eq_foldl]
  have hFoldEq : ∀ (xs : List OlmoeRouteEntry) (init : Nat),
      (∀ r ∈ xs, r.expertId < numExperts ∧ (r.routeWeightF32 &&& 0x7FFFFFFF) ≠ 0) →
      xs.foldl (gpuCombineFp32SlotStep ops numExperts) init =
        xs.foldl (fun acc r => ops.f32Add acc (bf16WeightedRouteTerm ops r)) init := by
    intro xs
    induction xs with
    | nil => intro init _; rfl
    | cons hd tl ih =>
      intro init hXs
      have hHd := hXs hd (List.mem_cons.mpr (Or.inl rfl))
      have hStep : gpuCombineFp32SlotStep ops numExperts init hd =
          ops.f32Add init (bf16WeightedRouteTerm ops hd) := by
        unfold gpuCombineFp32SlotStep
        simp [hHd.1, hHd.2]
      simp only [List.foldl_cons, hStep]
      exact ih _ (fun r hr => hXs r (List.mem_cons_of_mem hd hr))
  rw [hFoldEq routes 0 hActive]

theorem ieeeF32AddBits_negZero_right_of_valid (x : Nat) (hx : ValidNonNegZeroFp32 x) :
    ieeeF32AddBits x 0x80000000 = x := by
  rcases hx with ⟨hxLt, hxNeNeg0, hxNonSNaN⟩
  let m := x &&& 0x7FFFFFFF
  have hmLt31 : m < 2 ^ 31 := by
    dsimp [m]; rw [show (0x7FFFFFFF : Nat) = 2 ^ 31 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
    exact Nat.mod_lt x (by decide)
  by_cases hm0 : m = 0
  · have hx0 : x = 0 := by
      have hxDecomp : x = (x / 2 ^ 31) * 2 ^ 31 + m := by
        dsimp [m]; rw [show (0x7FFFFFFF : Nat) = 2 ^ 31 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
        have h := Nat.div_add_mod x (2 ^ 31)
        rw [Nat.mul_comm (2 ^ 31)] at h
        exact h.symm
      have hCases : x / 2 ^ 31 = 0 ∨ x / 2 ^ 31 = 1 := by
        have h2 : 2 ^ 32 = 2 * 2 ^ 31 := by decide
        omega
      rcases hCases with hZ | hO
      · rw [hZ, hm0] at hxDecomp; exact hxDecomp
      · rw [hO, hm0] at hxDecomp
        have h80 : (1 * 2 ^ 31 + 0 : Nat) = 0x80000000 := by decide
        rw [h80] at hxDecomp
        exact False.elim (hxNeNeg0 hxDecomp)
    subst hx0
    decide
  · have hmPos : 0 < m := Nat.pos_of_ne_zero hm0
    have hNotXLt0 : ¬ ((x &&& 0x7FFFFFFF) < (0x80000000 &&& 0x7FFFFFFF)) := by
      have hMb0 : (0x80000000 &&& 0x7FFFFFFF : Nat) = 0 := by decide
      rw [hMb0]
      exact Nat.not_lt_zero _
    have hxMask32 : x &&& 0xFFFFFFFF = x := by
      rw [show (0xFFFFFFFF : Nat) = 2 ^ 32 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
      exact Nat.mod_eq_of_lt hxLt
    by_cases hmGt : m > 0x7F800000
    · have hQ : (x &&& 0x00400000) = 0x00400000 := by
        rcases hxNonSNaN with hLe | hQ
        · exact False.elim (by omega)
        · exact hQ
      have hOrQ : ((x ||| 0x00400000) &&& 0xFFFFFFFF) = x := by
        rw [or_eq_left_of_and_eq_right x 0x00400000 hQ, hxMask32]
      have hmGt' : (x &&& 0x7FFFFFFF) > 0x7F800000 := hmGt
      unfold ieeeF32AddBits
      dsimp only []
      simp only [hNotXLt0, hmGt', ↓reduceIte, hOrQ]
    · by_cases hmInf : m = 0x7F800000
      · have hNotGt' : ¬ ((x &&& 0x7FFFFFFF) > 0x7F800000) := hmGt
        have hmInf' : ((x &&& 0x7FFFFFFF) == 0x7F800000) = true := beq_iff_eq.mpr hmInf
        have hNotInf0 : ((0x80000000 &&& 0x7FFFFFFF : Nat) == 0x7F800000) = false := by decide
        unfold ieeeF32AddBits
        dsimp only []
        simp only [hNotXLt0, hNotGt', hmInf', hNotInf0, ↓reduceIte,
                   Bool.false_eq_true, false_and, hxMask32]
      · have hmLt : m < 0x7F800000 := by omega
        have hHelp := ieeeF32AddBits_add0_helpers x hxLt hmPos hmLt
        have hNotGt' : ¬ ((x &&& 0x7FFFFFFF) > 0x7F800000) := hmGt
        have hNeInf' : ((x &&& 0x7FFFFFFF) == 0x7F800000) = false := beq_false_of_ne hmInf
        have hSigNe0 : ((if (x &&& 0x7FFFFFFF) < 0x00800000
            then (x &&& 0x7FFFFFFF) &&& 0x007FFFFF
            else 0x00800000 ||| ((x &&& 0x7FFFFFFF) &&& 0x007FFFFF)) <<< 3 == 0) = false :=
          beq_false_of_ne hHelp.1
        have hMb0 : (0x80000000 &&& 0x7FFFFFFF : Nat) = 0 := by decide
        have h0Lt23 : (0 : Nat) < 0x00800000 := by decide
        have hIf0 : ∀ (c : Prop) [Decidable c], (if c then (0 : Nat) else 0) = 0 := fun _ _ => by
          split <;> rfl
        have hCastOr : ∀ n : Nat, ((n : BitVec 32) ||| 1) = BitVec.ofNat 32 (n ||| 1) := by
          intro n
          apply BitVec.eq_of_toNat_eq
          apply Nat.eq_of_testBit_eq
          intro i
          simp [BitVec.toNat_or, Nat.testBit_or]
        have hRem0 : ∀ a : Nat, (0 &&& a) = 0 := Nat.zero_and
        have hSubAdd0 : ∀ (sig : Nat) (c : Bool), (if c = true then sig - 0 else sig + 0) = sig := by
          intro sig c; cases c <;> simp
        unfold ieeeF32AddBits
        dsimp only []
        have hNotXLt0_z : ¬ ((x &&& 0x7FFFFFFF) < 0) := Nat.not_lt_zero _
        simp only [hMb0, hNotXLt0_z, hNotGt', hNeInf', h0Lt23, hRem0, Nat.zero_shiftLeft,
                   Nat.zero_shiftRight, hIf0, hCastOr, hSubAdd0, hSigNe0, bne_self_eq_false,
                   Bool.false_eq_true, ↓reduceIte, Nat.or_zero]
        exact hHelp.2

theorem ieeeF32AddBits_nan_left (a b : Nat)
    (hNan : (a &&& 0x7FFFFFFF) > 0x7F800000) :
    (ieeeF32AddBits a b &&& 0x7FFFFFFF) > 0x7F800000 ∧
    (ieeeF32AddBits a b &&& 0x00400000) = 0x00400000 := by
  unfold ieeeF32AddBits
  dsimp only []
  have hmGt : (if (a &&& 0x7FFFFFFF) < (b &&& 0x7FFFFFFF) then b else a) &&& 0x7FFFFFFF >
      0x7F800000 := by
    split <;> omega
  simp only [hmGt, hNan, ↓reduceIte]
  refine ⟨quietenF32Nan_nan a hNan, ?_⟩
  rw [and_assoc_eq]
  have hM : (0xFFFFFFFF : Nat) &&& 0x00400000 = 0x00400000 := by decide
  rw [hM, or_and_self_right]

theorem ieeeF32AddBits_nan_right (a b : Nat)
    (hNan : (b &&& 0x7FFFFFFF) > 0x7F800000) :
    (ieeeF32AddBits a b &&& 0x7FFFFFFF) > 0x7F800000 ∧
    (ieeeF32AddBits a b &&& 0x00400000) = 0x00400000 := by
  unfold ieeeF32AddBits
  dsimp only []
  have hmGt : (if (a &&& 0x7FFFFFFF) < (b &&& 0x7FFFFFFF) then b else a) &&& 0x7FFFFFFF >
      0x7F800000 := by
    split <;> omega
  simp only [hmGt, ↓reduceIte]
  by_cases hA : (a &&& 0x7FFFFFFF) > 0x7F800000
  · simp only [hA, ↓reduceIte]
    refine ⟨quietenF32Nan_nan a hA, ?_⟩
    rw [and_assoc_eq]
    have hM : (0xFFFFFFFF : Nat) &&& 0x00400000 = 0x00400000 := by decide
    rw [hM, or_and_self_right]
  · simp only [hA, ↓reduceIte]
    refine ⟨quietenF32Nan_nan b hNan, ?_⟩
    rw [and_assoc_eq]
    have hM : (0xFFFFFFFF : Nat) &&& 0x00400000 = 0x00400000 := by decide
    rw [hM, or_and_self_right]

theorem bf16WeightedRouteTerm_lt_two_pow_32 (ops : OlmoeFp32Ops) (r : OlmoeRouteEntry) :
    bf16WeightedRouteTerm ops r < 2 ^ 32 := by
  unfold bf16WeightedRouteTerm
  rw [roundF32BitsToBf16F32Bits_eq_shiftLeft, Nat.shiftLeft_eq]
  have hLt := roundF32BitsToBf16U16_lt_65536
    (ops.f32Mul (roundF32BitsToBf16F32Bits r.downF32) (roundF32BitsToBf16F32Bits r.routeWeightF32))
  omega

theorem bf16WeightedRouteTerm_ieee_zero_of_zero_weight (r : OlmoeRouteEntry)
    (hZeroW : (r.routeWeightF32 &&& 0x7FFFFFFF) = 0)
    (hDownFin : (roundF32BitsToBf16F32Bits r.downF32 &&& 0x7FFFFFFF) < 0x7F800000) :
    bf16WeightedRouteTerm ieeeOlmoeFp32Ops r = 0 ∨
    bf16WeightedRouteTerm ieeeOlmoeFp32Ops r = 0x80000000 := by
  unfold bf16WeightedRouteTerm
  dsimp only [ieeeOlmoeFp32Ops]
  let expRnd := roundF32BitsToBf16F32Bits r.downF32
  let ewRnd := roundF32BitsToBf16F32Bits r.routeWeightF32
  have hEwZero : (ewRnd &&& 0x7FFFFFFF) = 0 :=
    roundF32BitsToBf16_zero_of_zero r.routeWeightF32 hZeroW
  have hMulZero : (ieeeF32MulBits expRnd ewRnd &&& 0x7FFFFFFF) = 0 := by
    unfold ieeeF32MulBits
    dsimp only []
    have hmA : (expRnd &&& 0x7FFFFFFF) < 0x7F800000 := hDownFin
    have hmB : (ewRnd &&& 0x7FFFFFFF) = 0 := hEwZero
    have hMin0 : min (expRnd &&& 0x7FFFFFFF) (ewRnd &&& 0x7FFFFFFF) = 0 := by omega
    have hMaxLt : max (expRnd &&& 0x7FFFFFFF) (ewRnd &&& 0x7FFFFFFF) < 0x7F800000 := by omega
    have hMaxNotGt : ¬ (max (expRnd &&& 0x7FFFFFFF) (ewRnd &&& 0x7FFFFFFF) > 0x7F800000) := by omega
    have hMaxNeInf : (max (expRnd &&& 0x7FFFFFFF) (ewRnd &&& 0x7FFFFFFF) == 0x7F800000) = false :=
      beq_false_of_ne (by omega)
    dsimp only [expRnd, ewRnd] at hMin0 hMaxLt hMaxNotGt hMaxNeInf ⊢
    simp only [hMaxNotGt, hMaxNeInf, hMin0, beq_self_eq_true, ↓reduceIte, Bool.false_eq_true]
    rw [and_assoc_eq]
    have hAnd0 : (0x80000000 : Nat) &&& 0x7FFFFFFF = 0 := by decide
    rw [hAnd0, Nat.and_zero]
  have hTermZero := roundF32BitsToBf16_zero_of_zero (ieeeF32MulBits expRnd ewRnd) hMulZero
  have hTermLt := roundF32BitsToBf16U16_lt_65536 (ieeeF32MulBits expRnd ewRnd)
  rw [roundF32BitsToBf16F32Bits_eq_shiftLeft, shiftLeft16_and_7fffffff, Nat.shiftLeft_eq] at hTermZero
  have hPowPos : 0 < 2 ^ 16 := by decide
  have hAnd15Zero : (roundF32BitsToBf16U16 (ieeeF32MulBits expRnd ewRnd) &&& 0x7FFF) = 0 :=
    (Nat.mul_eq_zero.mp hTermZero).resolve_right (Nat.ne_of_gt hPowPos)
  have hMask15 : (0x7FFF : Nat) = 2 ^ 15 - 1 := rfl
  rw [hMask15, Nat.and_two_pow_sub_one_eq_mod] at hAnd15Zero
  have hCases : roundF32BitsToBf16U16 (ieeeF32MulBits expRnd ewRnd) = 0 ∨
      roundF32BitsToBf16U16 (ieeeF32MulBits expRnd ewRnd) = 2 ^ 15 := by omega
  rw [roundF32BitsToBf16F32Bits_eq_shiftLeft, Nat.shiftLeft_eq]
  rcases hCases with h0 | h8000
  · left; rw [h0]
  · right; rw [h8000]

theorem gpuCombineFp32TorchStageRne_eq_pytorch_ieee (numExperts : Nat)
    (routes : List OlmoeRouteEntry)
    (hValid : ∀ r ∈ routes, r.expertId < numExperts ∧
      ((r.routeWeightF32 &&& 0x7FFFFFFF) = 0 →
        (roundF32BitsToBf16F32Bits r.downF32 &&& 0x7FFFFFFF) < 0x7F800000)) :
    gpuCombineFp32TorchStageRne ieeeOlmoeFp32Ops numExperts routes =
      pytorchRefCombineFp32SumBf16 ieeeOlmoeFp32Ops routes := by
  unfold gpuCombineFp32TorchStageRne pytorchRefCombineFp32SumBf16
  rw [gpuCombineFp32SlotLoopGo_eq_foldl]
  have hFoldEq : ∀ (xs : List OlmoeRouteEntry) (acc : Nat),
      ValidNonNegZeroFp32 acc →
      (∀ r ∈ xs, r.expertId < numExperts ∧
        ((r.routeWeightF32 &&& 0x7FFFFFFF) = 0 →
          (roundF32BitsToBf16F32Bits r.downF32 &&& 0x7FFFFFFF) < 0x7F800000)) →
      xs.foldl (gpuCombineFp32SlotStep ieeeOlmoeFp32Ops numExperts) acc =
        xs.foldl (fun a r => ieeeOlmoeFp32Ops.f32Add a (bf16WeightedRouteTerm ieeeOlmoeFp32Ops r)) acc := by
    intro xs
    induction xs with
    | nil => intro acc _ _; rfl
    | cons hd tl ih =>
      intro acc hAcc hXs
      have hHd := hXs hd (List.mem_cons.mpr (Or.inl rfl))
      have hNextAcc : gpuCombineFp32SlotStep ieeeOlmoeFp32Ops numExperts acc hd =
          ieeeOlmoeFp32Ops.f32Add acc (bf16WeightedRouteTerm ieeeOlmoeFp32Ops hd) := by
        unfold gpuCombineFp32SlotStep
        by_cases hW0 : (hd.routeWeightF32 &&& 0x7FFFFFFF) = 0
        · simp [hHd.1, hW0]
          rcases bf16WeightedRouteTerm_ieee_zero_of_zero_weight hd hW0 (hHd.2 hW0) with hZ | hNegZ
          · rw [hZ]
            exact (ieeeF32AddBits_left_right_id_of_valid acc hAcc).2.symm
          · rw [hNegZ]
            exact (ieeeF32AddBits_negZero_right_of_valid acc hAcc).symm
        · simp [hHd.1, bne_iff_ne.mpr hW0]
      simp only [List.foldl_cons, hNextAcc]
      have hAccNext : ValidNonNegZeroFp32
          (ieeeOlmoeFp32Ops.f32Add acc (bf16WeightedRouteTerm ieeeOlmoeFp32Ops hd)) :=
        ieeeF32AddBits_preserves_valid acc _ hAcc (bf16WeightedRouteTerm_lt_two_pow_32 _ hd)
      exact ih _ hAccNext (fun r hr => hXs r (List.mem_cons_of_mem hd hr))
  rw [hFoldEq routes 0 validNonNegZeroFp32_zero hValid]

theorem combineFp32_valid_nonNegZero_and_guards (numExperts : Nat)
    (routes : List OlmoeRouteEntry) :
    ValidNonNegZeroFp32
      (routes.foldl (fun acc r => ieeeOlmoeFp32Ops.f32Add acc (bf16WeightedRouteTerm ieeeOlmoeFp32Ops r)) 0) ∧
    ValidNonNegZeroFp32 (gpuCombineFp32SlotLoopGo ieeeOlmoeFp32Ops numExperts routes 0 0) ∧
    pytorchRefCombineFp32SumBf16 ieeeOlmoeFp32Ops routes < 65536 ∧
    gpuCombineFp32TorchStageRne ieeeOlmoeFp32Ops numExperts routes < 65536 ∧
    ((∀ r ∈ routes, (bf16WeightedRouteTerm ieeeOlmoeFp32Ops r &&& 0x7FFFFFFF) = 0) →
      pytorchRefCombineFp32SumBf16 ieeeOlmoeFp32Ops routes = 0 ∧
      gpuCombineFp32TorchStageRne ieeeOlmoeFp32Ops numExperts routes = 0) ∧
    ((∃ r ∈ routes, (r.downF32 &&& 0x7FFFFFFF) > 0x7F800000 ∨
        (r.routeWeightF32 &&& 0x7FFFFFFF) > 0x7F800000) →
      let out := pytorchRefCombineFp32SumBf16 ieeeOlmoeFp32Ops routes
      (out &&& 0x7FFF) ≥ 0x7FC0 ∧ (out &&& 0x0040) = 0x0040) ∧
    ((∃ r ∈ routes, r.expertId < numExperts ∧
        (r.routeWeightF32 &&& 0x7FFFFFFF) ≠ 0 ∧
        ((r.downF32 &&& 0x7FFFFFFF) > 0x7F800000 ∨
         (r.routeWeightF32 &&& 0x7FFFFFFF) > 0x7F800000)) →
      let out := gpuCombineFp32TorchStageRne ieeeOlmoeFp32Ops numExperts routes
      (out &&& 0x7FFF) ≥ 0x7FC0 ∧ (out &&& 0x0040) = 0x0040) := by
  have hFoldValid : ∀ (xs : List OlmoeRouteEntry) (init : Nat),
      ValidNonNegZeroFp32 init →
      ValidNonNegZeroFp32 (xs.foldl (fun acc r => ieeeF32AddBits acc (bf16WeightedRouteTerm ieeeOlmoeFp32Ops r)) init) := by
    intro xs init hInit
    induction xs generalizing init with
    | nil => exact hInit
    | cons hd tl ih =>
      exact ih _ (ieeeF32AddBits_preserves_valid init _ hInit (bf16WeightedRouteTerm_lt_two_pow_32 _ hd))
  have hSlotValid : ∀ (xs : List OlmoeRouteEntry) (init : Nat),
      ValidNonNegZeroFp32 init →
      ValidNonNegZeroFp32 (xs.foldl (gpuCombineFp32SlotStep ieeeOlmoeFp32Ops numExperts) init) := by
    intro xs init hInit
    induction xs generalizing init with
    | nil => exact hInit
    | cons hd tl ih =>
      apply ih
      unfold gpuCombineFp32SlotStep
      split
      · exact ieeeF32AddBits_preserves_valid init _ hInit (bf16WeightedRouteTerm_lt_two_pow_32 _ hd)
      · exact hInit
  have hZeroFold : ∀ (xs : List OlmoeRouteEntry),
      (∀ r ∈ xs, (bf16WeightedRouteTerm ieeeOlmoeFp32Ops r &&& 0x7FFFFFFF) = 0) →
      xs.foldl (fun acc r => ieeeF32AddBits acc (bf16WeightedRouteTerm ieeeOlmoeFp32Ops r)) 0 = 0 ∧
      xs.foldl (gpuCombineFp32SlotStep ieeeOlmoeFp32Ops numExperts) 0 = 0 := by
    intro xs hZs
    have hAux : ∀ (ys : List OlmoeRouteEntry) (acc : Nat), acc = 0 →
        (∀ r ∈ ys, (bf16WeightedRouteTerm ieeeOlmoeFp32Ops r &&& 0x7FFFFFFF) = 0) →
        ys.foldl (fun a r => ieeeF32AddBits a (bf16WeightedRouteTerm ieeeOlmoeFp32Ops r)) acc = 0 ∧
        ys.foldl (gpuCombineFp32SlotStep ieeeOlmoeFp32Ops numExperts) acc = 0 := by
      intro ys
      induction ys with
      | nil => intro acc hAcc _; exact ⟨hAcc, hAcc⟩
      | cons hd tl ih =>
        intro acc hAcc hYs
        subst hAcc
        have hHdZ := hYs hd (List.mem_cons.mpr (Or.inl rfl))
        have hTermCases : bf16WeightedRouteTerm ieeeOlmoeFp32Ops hd = 0 ∨
            bf16WeightedRouteTerm ieeeOlmoeFp32Ops hd = 0x80000000 := by
          have hLt := bf16WeightedRouteTerm_lt_two_pow_32 ieeeOlmoeFp32Ops hd
          have hDecomp : bf16WeightedRouteTerm ieeeOlmoeFp32Ops hd =
              (bf16WeightedRouteTerm ieeeOlmoeFp32Ops hd / 2 ^ 31) * 2 ^ 31 +
              (bf16WeightedRouteTerm ieeeOlmoeFp32Ops hd &&& 0x7FFFFFFF) := by
            rw [show (0x7FFFFFFF : Nat) = 2 ^ 31 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
            have h := Nat.div_add_mod (bf16WeightedRouteTerm ieeeOlmoeFp32Ops hd) (2 ^ 31)
            rw [Nat.mul_comm (2 ^ 31)] at h
            exact h.symm
          have hDiv : bf16WeightedRouteTerm ieeeOlmoeFp32Ops hd / 2 ^ 31 = 0 ∨
              bf16WeightedRouteTerm ieeeOlmoeFp32Ops hd / 2 ^ 31 = 1 := by
            have h2 : 2 ^ 32 = 2 * 2 ^ 31 := by decide
            omega
          rcases hDiv with h0 | h1
          · left; rw [hDecomp, h0, hHdZ]
          · right; rw [hDecomp, h1, hHdZ]
        have hAdd0 : ieeeF32AddBits 0 (bf16WeightedRouteTerm ieeeOlmoeFp32Ops hd) = 0 := by
          rcases hTermCases with hZ | hNZ
          · rw [hZ]; decide
          · rw [hNZ]; decide
        have hStep0 : gpuCombineFp32SlotStep ieeeOlmoeFp32Ops numExperts 0 hd = 0 := by
          unfold gpuCombineFp32SlotStep
          split
          · exact hAdd0
          · rfl
        have hSub := ih 0 rfl (fun r hr => hYs r (List.mem_cons_of_mem hd hr))
        simp only [List.foldl_cons]
        rw [hAdd0, hStep0]
        exact hSub
    exact hAux xs 0 rfl hZs
  have hNanTerm : ∀ r : OlmoeRouteEntry,
      ((r.downF32 &&& 0x7FFFFFFF) > 0x7F800000 ∨
       (r.routeWeightF32 &&& 0x7FFFFFFF) > 0x7F800000) →
      (bf16WeightedRouteTerm ieeeOlmoeFp32Ops r &&& 0x7FFFFFFF) > 0x7F800000 := by
    intro r hNan
    unfold bf16WeightedRouteTerm
    rcases hNan with hD | hW
    · have hD1 := (roundF32BitsToBf16_nan_of_nan r.downF32 hD).2.2.2
      have hM := ieeeOlmoeFp32Ops.mul_nan_left (roundF32BitsToBf16F32Bits r.downF32)
        (roundF32BitsToBf16F32Bits r.routeWeightF32) hD1
      exact (roundF32BitsToBf16_nan_of_nan _ hM).2.2.2
    · have hW1 := (roundF32BitsToBf16_nan_of_nan r.routeWeightF32 hW).2.2.2
      have hM := ieeeOlmoeFp32Ops.mul_nan_right (roundF32BitsToBf16F32Bits r.downF32)
        (roundF32BitsToBf16F32Bits r.routeWeightF32) hW1
      exact (roundF32BitsToBf16_nan_of_nan _ hM).2.2.2
  have hNanFold : ∀ (xs : List OlmoeRouteEntry) (acc : Nat),
      ValidNonNegZeroFp32 acc →
      ((acc &&& 0x7FFFFFFF) > 0x7F800000 ∨
       ∃ r ∈ xs, (r.downF32 &&& 0x7FFFFFFF) > 0x7F800000 ∨
         (r.routeWeightF32 &&& 0x7FFFFFFF) > 0x7F800000) →
      (xs.foldl (fun a r => ieeeF32AddBits a (bf16WeightedRouteTerm ieeeOlmoeFp32Ops r)) acc &&&
        0x7FFFFFFF) > 0x7F800000 := by
    intro xs
    induction xs with
    | nil =>
      intro acc _ hOr
      rcases hOr with hAcc | ⟨_, hp, _⟩
      · exact hAcc
      · cases hp
    | cons hd tl ih =>
      intro acc hAccVal hOr
      have hTermLt := bf16WeightedRouteTerm_lt_two_pow_32 ieeeOlmoeFp32Ops hd
      have hNextVal : ValidNonNegZeroFp32
          (ieeeF32AddBits acc (bf16WeightedRouteTerm ieeeOlmoeFp32Ops hd)) :=
        ieeeF32AddBits_preserves_valid acc _ hAccVal hTermLt
      simp only [List.foldl_cons]
      apply ih _ hNextVal
      rcases hOr with hAccNan | ⟨r, hr, hrNan⟩
      · left
        exact (ieeeF32AddBits_nan_left acc (bf16WeightedRouteTerm ieeeOlmoeFp32Ops hd) hAccNan).1
      · rcases List.mem_cons.mp hr with rfl | hrTl
        · left
          exact (ieeeF32AddBits_nan_right acc (bf16WeightedRouteTerm ieeeOlmoeFp32Ops r)
            (hNanTerm r hrNan)).1
        · right; exact ⟨r, hrTl, hrNan⟩
  have hNanSlotFold : ∀ (xs : List OlmoeRouteEntry) (acc : Nat),
      ValidNonNegZeroFp32 acc →
      ((acc &&& 0x7FFFFFFF) > 0x7F800000 ∨
       ∃ r ∈ xs, r.expertId < numExperts ∧
         (r.routeWeightF32 &&& 0x7FFFFFFF) ≠ 0 ∧
         ((r.downF32 &&& 0x7FFFFFFF) > 0x7F800000 ∨
          (r.routeWeightF32 &&& 0x7FFFFFFF) > 0x7F800000)) →
      (xs.foldl (gpuCombineFp32SlotStep ieeeOlmoeFp32Ops numExperts) acc &&&
        0x7FFFFFFF) > 0x7F800000 := by
    intro xs
    induction xs with
    | nil =>
      intro acc _ hOr
      rcases hOr with hAcc | ⟨_, hp, _⟩
      · exact hAcc
      · cases hp
    | cons hd tl ih =>
      intro acc hAccVal hOr
      have hTermLt := bf16WeightedRouteTerm_lt_two_pow_32 ieeeOlmoeFp32Ops hd
      have hNextVal : ValidNonNegZeroFp32
          (gpuCombineFp32SlotStep ieeeOlmoeFp32Ops numExperts acc hd) := by
        unfold gpuCombineFp32SlotStep
        split
        · exact ieeeF32AddBits_preserves_valid acc _ hAccVal hTermLt
        · exact hAccVal
      simp only [List.foldl_cons]
      apply ih _ hNextVal
      rcases hOr with hAccNan | ⟨r, hr, hEid, hW0, hrNan⟩
      · left
        unfold gpuCombineFp32SlotStep
        split
        · exact (ieeeF32AddBits_nan_left acc (bf16WeightedRouteTerm ieeeOlmoeFp32Ops hd) hAccNan).1
        · exact hAccNan
      · rcases List.mem_cons.mp hr with rfl | hrTl
        · left
          unfold gpuCombineFp32SlotStep
          simp [hEid, bne_iff_ne.mpr hW0]
          exact (ieeeF32AddBits_nan_right acc (bf16WeightedRouteTerm ieeeOlmoeFp32Ops r)
            (hNanTerm r hrNan)).1
        · right; exact ⟨r, hrTl, hEid, hW0, hrNan⟩
  refine ⟨hFoldValid routes 0 validNonNegZeroFp32_zero, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [gpuCombineFp32SlotLoopGo_eq_foldl]
    exact hSlotValid routes 0 validNonNegZeroFp32_zero
  · exact roundF32BitsToBf16U16_lt_65536 _
  · exact roundF32BitsToBf16U16_lt_65536 _
  · intro hZs
    have hZ := hZeroFold routes hZs
    refine ⟨?_, ?_⟩
    · unfold pytorchRefCombineFp32SumBf16
      change roundF32BitsToBf16U16
        (List.foldl (fun acc r => ieeeF32AddBits acc (bf16WeightedRouteTerm ieeeOlmoeFp32Ops r)) 0 routes) = 0
      rw [hZ.1]
      decide
    · unfold gpuCombineFp32TorchStageRne
      rw [gpuCombineFp32SlotLoopGo_eq_foldl, hZ.2]
      decide
  · intro hNan
    have hAccNan := hNanFold routes 0 validNonNegZeroFp32_zero (Or.inr hNan)
    have hOut := roundF32BitsToBf16_nan_of_nan _ hAccNan
    exact ⟨hOut.2.2.1, hOut.2.1⟩
  · intro hNan
    have hAccNan := hNanSlotFold routes 0 validNonNegZeroFp32_zero (Or.inr hNan)
    unfold gpuCombineFp32TorchStageRne
    rw [gpuCombineFp32SlotLoopGo_eq_foldl]
    have hOut := roundF32BitsToBf16_nan_of_nan _ hAccNan
    exact ⟨hOut.2.2.1, hOut.2.1⟩

private theorem combineFp32_witness_exact :
    (let routesStage : List OlmoeRouteEntry :=
       [⟨0, 0, 0x3F810000, 0x3F800000⟩,
        ⟨1, 1, 0x3B000000, 0x3F800000⟩,
        ⟨2, 2, 0x3B000000, 0x3F800000⟩];
     pytorchRefCombineFp32SumBf16 ieeeOlmoeFp32Ops routesStage = 0x3F82 ∧
     pytorchRefCombineBf16 ieeeOlmoeFp32Ops routesStage = 0x3F81 ∧
     pytorchRefCombineFp32SumBf16 ieeeOlmoeFp32Ops routesStage ≠
       pytorchRefCombineBf16 ieeeOlmoeFp32Ops routesStage) ∧
    (let routesSlot : List OlmoeRouteEntry :=
       [⟨10, 0, 0x4C000000, 0x3F800000⟩,
        ⟨5, 1, 0xCC000000, 0x3F800000⟩,
        ⟨1, 2, 0x3F800000, 0x3F800000⟩];
     let routesEid : List OlmoeRouteEntry :=
       [⟨1, 2, 0x3F800000, 0x3F800000⟩,
        ⟨5, 1, 0xCC000000, 0x3F800000⟩,
        ⟨10, 0, 0x4C000000, 0x3F800000⟩];
     pytorchRefCombineFp32SumBf16 ieeeOlmoeFp32Ops routesSlot = 0x3F80 ∧
     pytorchRefCombineFp32SumBf16 ieeeOlmoeFp32Ops routesEid = 0x0000 ∧
     pytorchRefCombineFp32SumBf16 ieeeOlmoeFp32Ops routesSlot ≠
       pytorchRefCombineFp32SumBf16 ieeeOlmoeFp32Ops routesEid) := by
  have hId1 : ieeeF32AddBits 0 0x3F800000 = 0x3F800000 :=
    (ieeeF32AddBits_left_right_id_of_valid 0x3F800000 ⟨by decide, by decide, Or.inl (by decide)⟩).1
  have hId1_2p7 : ieeeF32AddBits 0 0x3F810000 = 0x3F810000 :=
    (ieeeF32AddBits_left_right_id_of_valid 0x3F810000 ⟨by decide, by decide, Or.inl (by decide)⟩).1
  have hId2p25 : ieeeF32AddBits 0 0x4C000000 = 0x4C000000 :=
    (ieeeF32AddBits_left_right_id_of_valid 0x4C000000 ⟨by decide, by decide, Or.inl (by decide)⟩).1
  have hMul_1_1 : ieeeF32MulBits 0x3F800000 0x3F800000 = 0x3F800000 := by decide
  have hMul_1p7_1 : ieeeF32MulBits 0x3F810000 0x3F800000 = 0x3F810000 := by decide
  have hMul_2m9_1 : ieeeF32MulBits 0x3B000000 0x3F800000 = 0x3B000000 := by decide
  have hMul_2p25_1 : ieeeF32MulBits 0x4C000000 0x3F800000 = 0x4C000000 := by decide
  have hMul_n2p25_1 : ieeeF32MulBits 0xCC000000 0x3F800000 = 0xCC000000 := by decide
  have hAdd_1p7_2m9 : ieeeF32AddBits 0x3F810000 0x3B000000 = 0x3F814000 :=
    ieeeF32AddBits_of_sum_range 0x3F810000 0x3B000000 26 0x3F814000 (by decide) (by decide)
  have hAdd_1p7_4_2m9 : ieeeF32AddBits 0x3F814000 0x3B000000 = 0x3F818000 :=
    ieeeF32AddBits_of_sum_range 0x3F814000 0x3B000000 26 0x3F818000 (by decide) (by decide)
  have hAdd_2p25_n2p25 : ieeeF32AddBits 0x4C000000 0xCC000000 = 0 :=
    ieeeF32AddBits_of_sum_range 0x4C000000 0xCC000000 0 0 (by decide) (by decide)
  have hAdd_1_n2p25 : ieeeF32AddBits 0x3F800000 0xCC000000 = 0xCC000000 :=
    ieeeF32AddBits_of_sum_range 0x3F800000 0xCC000000 25 0xCC000000 (by decide) (by decide)
  have hAdd_n2p25_2p25 : ieeeF32AddBits 0xCC000000 0x4C000000 = 0 :=
    ieeeF32AddBits_of_sum_range 0xCC000000 0x4C000000 0 0 (by decide) (by decide)
  have hRnd1 : roundF32BitsToBf16F32Bits 0x3F800000 = 0x3F800000 := by decide
  have hRnd1p7 : roundF32BitsToBf16F32Bits 0x3F810000 = 0x3F810000 := by decide
  have hRnd2m9 : roundF32BitsToBf16F32Bits 0x3B000000 = 0x3B000000 := by decide
  have hRnd1p7_4 : roundF32BitsToBf16F32Bits 0x3F814000 = 0x3F810000 := by decide
  have hRnd2p25 : roundF32BitsToBf16F32Bits 0x4C000000 = 0x4C000000 := by decide
  have hRndn2p25 : roundF32BitsToBf16F32Bits 0xCC000000 = 0xCC000000 := by decide
  have hU16_1 : roundF32BitsToBf16U16 0x3F800000 = 0x3F80 := by decide
  have hU16_1p7 : roundF32BitsToBf16U16 0x3F810000 = 0x3F81 := by decide
  have hU16_1p7_8 : roundF32BitsToBf16U16 0x3F818000 = 0x3F82 := by decide
  have hU16_0 : roundF32BitsToBf16U16 0 = 0 := by decide
  refine ⟨?_, ?_⟩
  · unfold pytorchRefCombineFp32SumBf16 pytorchRefCombineBf16 bf16WeightedRouteTerm
    dsimp only [ieeeOlmoeFp32Ops]
    simp only [List.foldl_cons, List.foldl_nil, hRnd1, hRnd1p7, hRnd2m9,
               hMul_1p7_1, hMul_2m9_1, hId1_2p7, hAdd_1p7_2m9, hAdd_1p7_4_2m9,
               hRnd1p7_4, hU16_1p7_8, hU16_1p7]
    exact ⟨trivial, trivial, by decide⟩
  · unfold pytorchRefCombineFp32SumBf16 bf16WeightedRouteTerm
    dsimp only [ieeeOlmoeFp32Ops]
    simp only [List.foldl_cons, List.foldl_nil, hRnd1, hRnd2p25, hRndn2p25,
               hMul_2p25_1, hMul_n2p25_1, hMul_1_1, hId2p25, hId1,
               hAdd_2p25_n2p25, hAdd_1_n2p25, hAdd_n2p25_2p25, hU16_1, hU16_0]
    exact ⟨trivial, trivial, by decide⟩

/-- **Primary Theorem 7 (`rdna4_cyclic_staggeru_prewmma_csr_and_moe_fp32_combine_exact`):**
    Complete formalization of the `0/189` OLMoE RDNA 4 (`gfx1201`/`gfx1200`, Wave32) exactness fixes:
    1. **Division-Free Cyclic `StaggerU` `blk64` Bijection & `MT128` 4-Wave Uniformity:**
       For all `num_b64 >= 1`, `blk_start < num_b64`, `step < num_b64`, `wrapBlk64` satisfies
       `wrapBlk64 num_b64 blk_start step = (blk_start + step) % num_b64 < num_b64` (`0` hardware
       division/modulo ops), lifts to a bijection `wrapBlk64Fin : Fin num_b64 -> Fin num_b64` with
       inverse `unWrapBlk64Fin`, equals `(blk_start + step) &&& (num_b64 - 1)` when
       `num_b64 = 2^p`, and satisfies `((blk64_inter * 64 + wave_id * 16) >>> 7) = (blk64_inter >>> 1)`
       uniformly across all `4` waves (`wave_id < 4`) of an `MT128` workgroup,
    2. **Pre-`WMMA` `BF16` `NAT_CSR` `short8` Register Patch Exactness & `subfmt 21` Subnormal-Row Zero-Outlier Invariant:**
       Every `subfmt 21` row with `1 <= eTop <= 14` encodes ALL in-range lanes (`extractExp 8 7 raw <= eTop`,
       including IEEE subnormals `exp = 0` via `sh = eTop + 1 <= 15` and `-0.0` `0x8000`) with `0`
       out-of-window outliers (`subfmt21InWindow = true`), so any `subfmt 21` row having a finite
       `NAT_CSR` outlier necessarily has `eTop >= 15` (`subfmt21RowPrescaled eTop = false`). On Wave32
       `[16 x 64]` `wt_s8` registers `(g : Fin 4, lane : Fin 32, pairIdx : Fin 4)`, the coordinate
       map `(r < 16, col_in64 < 64) <-> (g, lane, pairIdx, hiHalf)` is an exact bijection and patching
       `csr_cv = (raw_bf16 &&& 0xFFFF) <<< 16` reconstructs `raw_bf16 &&& 0xFFFF` at `(r, col_in64)`
       with `0` cross-halfword / cross-lane bleed across all other `7` halfwords of `wt_s8` and all
       other `(g', lane')` before `v_wmma_f32_16x16x16_bf16`,
    3. **Slot-Ordered `FP32` Accumulation -> Single Final `BF16` RNE MoE Combine (`TORCH_STAGE_RNE`):**
       The rolled GPU `run_rdna4_moe_combine_rne_common` (`torch_stage_rne = true`) slot loop
       matches PyTorch `weighted_out.view(num_tokens, top_k, hidden_dim).sum(dim=1).to(bfloat16)`
       bitwise across all active routes (`OlmoeFp32Ops`) and across all valid routes including
       zero-weight finite slots (`ieeeOlmoeFp32Ops`), preserves `ValidNonNegZeroFp32`, satisfies exact
       `±0.0 -> +0.0` and quiet-`NaN` guards, and separates `FP32` accumulation + slot ordering from
       per-step `BF16` RNE and `(expertId, slot)` ordering via concrete witnesses. -/
theorem rdna4_cyclic_staggeru_prewmma_csr_and_moe_fp32_combine_exact :
    -- (1) Division-free cyclic `StaggerU` `blk64` bijection & `MT128` 4-wave uniformity
    ((∀ num_b64 blk_start step : Nat, 1 ≤ num_b64 → blk_start < num_b64 → step < num_b64 →
        wrapBlk64 num_b64 blk_start step < num_b64 ∧
        wrapBlk64 num_b64 blk_start step = (blk_start + step) % num_b64 ∧
        unWrapBlk64 num_b64 blk_start (wrapBlk64 num_b64 blk_start step) = step) ∧
     (∀ (num_b64 : Nat) (_ : 1 ≤ num_b64) (blk_start : Fin num_b64),
        (∀ step : Fin num_b64,
          unWrapBlk64Fin num_b64 blk_start (wrapBlk64Fin num_b64 blk_start step) = step) ∧
        (∀ blk64 : Fin num_b64,
          wrapBlk64Fin num_b64 blk_start (unWrapBlk64Fin num_b64 blk_start blk64) = blk64) ∧
        (∀ s1 s2 : Fin num_b64,
          wrapBlk64Fin num_b64 blk_start s1 = wrapBlk64Fin num_b64 blk_start s2 → s1 = s2) ∧
        (∀ blk64 : Fin num_b64, ∃ step : Fin num_b64, wrapBlk64Fin num_b64 blk_start step = blk64)) ∧
     (∀ num_b64 p blk_start step : Nat,
        num_b64 = 2 ^ p → blk_start < num_b64 → step < num_b64 →
        wrapBlk64 num_b64 blk_start step = (blk_start + step) &&& (num_b64 - 1)) ∧
     (∀ blk64_inter wave_id : Nat, wave_id < 4 →
        ((blk64_inter * 64 + wave_id * 16) >>> 7) = (blk64_inter >>> 1))) ∧
    -- (2) `subfmt 21` subnormal-row zero-outlier invariant & pre-`WMMA` `NAT_CSR` `wt_s8` patch exactness
    ((∀ eTop raw : Nat, 1 ≤ eTop → eTop ≤ 14 → raw < 65536 → extractExp 8 7 raw ≤ eTop →
        let (sm, sh) := subfmt21EncodeLane eTop raw;
        subfmt21InWindow eTop raw = true ∧ sm < 256 ∧ sh < 16 ∧
        subfmt21DecodeRaw eTop sm sh = raw ∧
        (extractExp 8 7 raw = 0 ∧ 1 ≤ extractMan 7 raw → sh = eTop + 1 ∧ sh ≤ 15) ∧
        (raw = 0x8000 → sm = 0x80 ∧ sh = 0)) ∧
     (∀ eTop raw : Nat, raw < 65536 → extractExp 8 7 raw < 255 →
        extractExp 8 7 raw ≤ eTop → (eTop = 0 → extractMan 7 raw = 0) →
        subfmt21InWindow eTop raw = false →
        15 ≤ eTop ∧ subfmt21RowPrescaled eTop = false) ∧
     (∀ r col_in64 g lane pairIdx hiHalf : Nat,
        r < 16 → col_in64 < 64 → g < 4 → lane < 32 → pairIdx < 4 → hiHalf < 2 →
        wtTileG col_in64 < 4 ∧ wtTileLane r col_in64 < 32 ∧
        wtTilePairIdx col_in64 < 4 ∧ wtTileHiHalf col_in64 < 2 ∧
        wtTileInvR (wtTileLane r col_in64) = r ∧
        wtTileInvCol (wtTileG col_in64) (wtTileLane r col_in64)
          (wtTilePairIdx col_in64) (wtTileHiHalf col_in64) = col_in64 ∧
        wtTileG (wtTileInvCol g lane pairIdx hiHalf) = g ∧
        wtTileLane (wtTileInvR lane) (wtTileInvCol g lane pairIdx hiHalf) = lane ∧
        wtTilePairIdx (wtTileInvCol g lane pairIdx hiHalf) = pairIdx ∧
        wtTileHiHalf (wtTileInvCol g lane pairIdx hiHalf) = hiHalf) ∧
     (∀ (st : WtS8TileState), (∀ g lane pairIdx, st g lane pairIdx < 2 ^ 32) →
        ∀ (r : Fin 16) (col_in64 : Fin 64) (raw_bf16 : Nat),
        let st' := patchWtS8Tile st r col_in64 raw_bf16;
        (∀ g lane pairIdx, st' g lane pairIdx < 2 ^ 32) ∧
        readWtS8TileElem st' r col_in64 = raw_bf16 &&& 0xFFFF ∧
        (∀ r' : Fin 16, ∀ col' : Fin 64, (r' ≠ r ∨ col' ≠ col_in64) →
          readWtS8TileElem st' r' col' = readWtS8TileElem st r' col') ∧
        (∀ g' : Fin 4, ∀ lane' : Fin 32, ∀ pairIdx' : Fin 4,
          (g'.val ≠ wtTileG col_in64.val ∨ lane'.val ≠ wtTileLane r.val col_in64.val ∨
           pairIdx'.val ≠ wtTilePairIdx col_in64.val) →
          st' g' lane' pairIdx' = st g' lane' pairIdx')) ∧
     (∀ (baseMat : Fin 16 → Fin 64 → Nat) (patches : List (Fin 16 × Fin 64 × Nat)),
        patches.Pairwise (fun a b => a.1 ≠ b.1 ∨ a.2.1 ≠ b.2.1) →
        let st0 := wtS8FromMatrix baseMat;
        let st' := patches.foldl (fun acc p => patchWtS8Tile acc p.1 p.2.1 p.2.2) st0;
        (∀ p ∈ patches, readWtS8TileElem st' p.1 p.2.1 = p.2.2 &&& 0xFFFF) ∧
        (∀ r' : Fin 16, ∀ col' : Fin 64, (∀ p ∈ patches, p.1 ≠ r' ∨ p.2.1 ≠ col') →
          readWtS8TileElem st' r' col' = baseMat r' col' &&& 0xFFFF))) ∧
    -- (3) Slot-ordered `FP32` accumulation -> single final `BF16` RNE MoE combine + guards + witnesses
    ((∀ (ops : OlmoeFp32Ops) (numExperts : Nat) (routes : List OlmoeRouteEntry),
        (∀ r ∈ routes, r.expertId < numExperts ∧ (r.routeWeightF32 &&& 0x7FFFFFFF) ≠ 0) →
        gpuCombineFp32TorchStageRne ops numExperts routes =
          pytorchRefCombineFp32SumBf16 ops routes) ∧
     (∀ (numExperts : Nat) (routes : List OlmoeRouteEntry),
        (∀ r ∈ routes, r.expertId < numExperts ∧
          ((r.routeWeightF32 &&& 0x7FFFFFFF) = 0 →
            (roundF32BitsToBf16F32Bits r.downF32 &&& 0x7FFFFFFF) < 0x7F800000)) →
        gpuCombineFp32TorchStageRne ieeeOlmoeFp32Ops numExperts routes =
          pytorchRefCombineFp32SumBf16 ieeeOlmoeFp32Ops routes) ∧
     (∀ (numExperts : Nat) (routes : List OlmoeRouteEntry),
        ValidNonNegZeroFp32
          (routes.foldl (fun acc r => ieeeOlmoeFp32Ops.f32Add acc
            (bf16WeightedRouteTerm ieeeOlmoeFp32Ops r)) 0) ∧
        ValidNonNegZeroFp32 (gpuCombineFp32SlotLoopGo ieeeOlmoeFp32Ops numExperts routes 0 0) ∧
        ((∀ r ∈ routes, (bf16WeightedRouteTerm ieeeOlmoeFp32Ops r &&& 0x7FFFFFFF) = 0) →
          pytorchRefCombineFp32SumBf16 ieeeOlmoeFp32Ops routes = 0 ∧
          gpuCombineFp32TorchStageRne ieeeOlmoeFp32Ops numExperts routes = 0) ∧
        ((∃ r ∈ routes, (r.downF32 &&& 0x7FFFFFFF) > 0x7F800000 ∨
            (r.routeWeightF32 &&& 0x7FFFFFFF) > 0x7F800000) →
          let out := pytorchRefCombineFp32SumBf16 ieeeOlmoeFp32Ops routes;
          (out &&& 0x7FFF) ≥ 0x7FC0 ∧ (out &&& 0x0040) = 0x0040) ∧
        ((∃ r ∈ routes, r.expertId < numExperts ∧
            (r.routeWeightF32 &&& 0x7FFFFFFF) ≠ 0 ∧
            ((r.downF32 &&& 0x7FFFFFFF) > 0x7F800000 ∨
             (r.routeWeightF32 &&& 0x7FFFFFFF) > 0x7F800000)) →
          let out := gpuCombineFp32TorchStageRne ieeeOlmoeFp32Ops numExperts routes;
          (out &&& 0x7FFF) ≥ 0x7FC0 ∧ (out &&& 0x0040) = 0x0040)) ∧
     ((let routesStage : List OlmoeRouteEntry :=
         [⟨0, 0, 0x3F810000, 0x3F800000⟩,
          ⟨1, 1, 0x3B000000, 0x3F800000⟩,
          ⟨2, 2, 0x3B000000, 0x3F800000⟩];
       pytorchRefCombineFp32SumBf16 ieeeOlmoeFp32Ops routesStage = 0x3F82 ∧
       pytorchRefCombineBf16 ieeeOlmoeFp32Ops routesStage = 0x3F81 ∧
       pytorchRefCombineFp32SumBf16 ieeeOlmoeFp32Ops routesStage ≠
         pytorchRefCombineBf16 ieeeOlmoeFp32Ops routesStage) ∧
      (let routesSlot : List OlmoeRouteEntry :=
         [⟨10, 0, 0x4C000000, 0x3F800000⟩,
          ⟨5, 1, 0xCC000000, 0x3F800000⟩,
          ⟨1, 2, 0x3F800000, 0x3F800000⟩];
       let routesEid : List OlmoeRouteEntry :=
         [⟨1, 2, 0x3F800000, 0x3F800000⟩,
          ⟨5, 1, 0xCC000000, 0x3F800000⟩,
          ⟨10, 0, 0x4C000000, 0x3F800000⟩];
       pytorchRefCombineFp32SumBf16 ieeeOlmoeFp32Ops routesSlot = 0x3F80 ∧
       pytorchRefCombineFp32SumBf16 ieeeOlmoeFp32Ops routesEid = 0x0000 ∧
       pytorchRefCombineFp32SumBf16 ieeeOlmoeFp32Ops routesSlot ≠
         pytorchRefCombineFp32SumBf16 ieeeOlmoeFp32Ops routesEid))) := by
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩
  · intro num_b64 blk_start step _ hB hS
    exact ⟨wrapBlk64_lt num_b64 blk_start step hB hS,
           wrapBlk64_eq_mod num_b64 blk_start step hB hS,
           unWrapBlk64_wrapBlk64 num_b64 blk_start step hB hS⟩
  · intro num_b64 _ blk_start
    exact wrapBlk64Fin_bijection num_b64 blk_start
  · exact wrapBlk64_pow2_eq_and
  · exact mt128_wave_uniformity
  · intro eTop raw hePos heMax hRaw hExpLe
    have h := subfmt21_low_etop_zero_outliers eTop raw hePos heMax hRaw hExpLe
    dsimp only [] at h ⊢
    exact ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2⟩
  · exact subfmt21_nat_csr_outlier_implies_eTop_ge_15
  · intro r col_in64 g lane pairIdx hiHalf hr hcol hg hlane hp hh
    have hB := wtTile_coord_bounds r col_in64 g lane pairIdx hiHalf hr hcol hg hlane hp hh
    have hBij := wtTile_coord_bijection r col_in64 g lane pairIdx hiHalf hr hcol hg hlane hp hh
    exact ⟨hB.1, hB.2.1, hB.2.2.2.1, hB.2.2.2.2.1,
           hBij.1, hBij.2.1, hBij.2.2.1, hBij.2.2.2.1, hBij.2.2.2.2.1, hBij.2.2.2.2.2.1⟩
  · exact patchWtS8Tile_exact
  · intro baseMat patches hDisj
    have hInit := wtS8FromMatrix_spec baseMat
    have hList := patchWtS8TileList_exact (wtS8FromMatrix baseMat) hInit.1 patches hDisj
    dsimp only [] at hList ⊢
    refine ⟨hList.2.1, ?_⟩
    intro r' col' hNotMem
    rw [hList.2.2 r' col' hNotMem, hInit.2 r' col']
  · exact gpuCombineFp32TorchStageRne_eq_pytorch_active
  · exact gpuCombineFp32TorchStageRne_eq_pytorch_ieee
  · intro numExperts routes
    have hG := combineFp32_valid_nonNegZero_and_guards numExperts routes
    exact ⟨hG.1, hG.2.1, hG.2.2.2.2.1, hG.2.2.2.2.2.1, hG.2.2.2.2.2.2⟩
  · exact combineFp32_witness_exact

/-! ## 8. `30`-Bit Signed Dynamic Sticky `i32` Window (`StickyAccI32`) & Single-Final-RNE MoE Combine -/

/-- Dynamic `30`-bit signed pre-renormalization sum limit `2^30` (`< 2^31`), leaving bit `30`
    as overflow-free signed headroom and bit `31` for two's-complement sign inside `32`-bit `i32`. -/
def i30WindowLimit : Nat :=
  2 ^ 30

/-- Normalized `29`-bit signed `StickyAccI32` magnitude limit `2^29` (`|acc| < 2^29`), ensuring
    every sum of two normalized states satisfies `|a + b| < 2^30 = i30WindowLimit < 2^31`. -/
def i29NormLimit : Nat :=
  2 ^ 29

/-- Unsigned `32`-bit hardware sticky right-shift matching `sticky_shr_u32(val, shift)`:
    shifts `u < 2^32` right by `s` bits and ORs `1` into bit `0` whenever any dropped bit is non-zero. -/
def stickyShrU32 (s u : Nat) : Nat :=
  if s == 0 then u
  else
    let shClamp : Nat := if s < 31 then s else 31
    let q : Nat := if s ≥ 32 then 0 else u >>> shClamp
    let mask : Nat := if s ≥ 32 then 0xFFFFFFFF else (1 <<< shClamp) - 1
    let st : Nat := if (u &&& mask) != 0 then 1 else 0
    q ||| st

/-- Signed `32`-bit sticky right-shift matching `sticky_shr_i32(val, shift)` via sign-magnitude
    `stickyShrU32` and odd symmetry `stickyShr s (-y) = -stickyShr s y`. -/
def stickyShr32 (s : Nat) (y : Int) : Int :=
  if s == 0 || y == 0 then y
  else
    let sm : Int := (stickyShrU32 s y.natAbs : Int)
    if y < 0 then -sm else sm

/-- Count trailing zero bits of `u` up to `fuel` bits (`0` when `u = 0`), via structural recursion. -/
def natCtz : Nat → Nat → Nat
  | 0, _ => 0
  | fuel + 1, u =>
    if u == 0 then 0
    else if u % 2 == 0 then 1 + natCtz fuel (u / 2)
    else 0

/-- `32`-bit MSB index `31 - clz32` implemented via structural top-down scan `clz32ScanAux _ 32`
    so both kernel `decide` and algebraic `clz32` proofs reduce without `WellFounded.fix`. -/
def msb32 (mag : Nat) : Nat :=
  31 - clz32ScanAux (BitVec.ofNat 32 mag) 32

/-- `32`-bit signed dynamic sticky integer accumulator (`1`-VGPR `i32` `acc` + `i32` `exp2`)
    representing `acc * 2^exp2` with post-normalize invariant `|acc| < 2^29` (`i29NormLimit`). -/
structure StickyAccI32State where
  acc : Int
  exp2 : Int
  deriving DecidableEq, Repr

/-- Canonical zero state `0 * 2^0` of `StickyAccI32State`. -/
def stickyAccI32Zero : StickyAccI32State :=
  ⟨0, 0⟩

/-- Canonical post-normalize invariant on `StickyAccI32State`:
    `|acc| < 2^29`, canonical zero `(0, 0)`, and odd significand `|acc| % 2 = 1` whenever `acc != 0`. -/
def StickyAccI32Canonical (st : StickyAccI32State) : Prop :=
  st.acc.natAbs < i29NormLimit ∧
  (st.acc = 0 → st.exp2 = 0) ∧
  (st.acc ≠ 0 → st.acc.natAbs % 2 = 1)

/-- Exact integer value of `st` scaled at base exponent `eBase <= st.exp2` (`st.acc * 2^(st.exp2 - eBase)`). -/
def dyadicValAt (eBase : Int) (st : StickyAccI32State) : Int :=
  if st.acc == 0 then 0
  else st.acc * ((2 ^ (st.exp2 - eBase).toNat : Nat) : Int)

/-- Branchless odd-significand canonicalizer for `StickyAccI32State` matching
    `sticky_acc_i32_canonicalize`: strips trailing zero bits via `ctz32` whenever bit `0 == 0`
    (which guarantees zero sticky bits were ever compacted into bit `0`). -/
def stickyAccI32Canonicalize (v : StickyAccI32State) : StickyAccI32State :=
  if v.acc == 0 then stickyAccI32Zero
  else
    let mag : Nat := v.acc.natAbs
    let tz : Nat := natCtz 32 mag
    let cMag : Nat := mag / 2 ^ tz
    let cOut : Int := if v.acc < 0 then -(cMag : Int) else (cMag : Int)
    ⟨cOut, v.exp2 + (tz : Int)⟩

/-- Branchless `32`-bit unsigned RNE shift kernel inside `rneU32Exp2ToIeeeBits`. -/
def rneU32QRne (magSafe : Nat) (shrEff : Int) : Nat :=
  let lsh : Nat := if shrEff < 0 ∧ shrEff > -32 then (-shrEff).toNat else 0
  let sClamp : Nat := if 1 ≤ shrEff ∧ shrEff ≤ 31 then shrEff.toNat else 1
  let q : Nat := magSafe >>> sClamp
  let rem : Nat := magSafe &&& ((1 <<< sClamp) - 1)
  let half : Nat := 1 <<< (sClamp - 1)
  let qShr : Nat := q + (if rem > half || (rem == half && (q &&& 1) != 0) then 1 else 0)
  let q32 : Nat := if magSafe > 0x80000000 then 1 else 0
  if shrEff ≤ 0 then
    if shrEff ≤ -32 then 0 else magSafe <<< lsh
  else
    if shrEff ≥ 33 then 0 else if shrEff == 32 then q32 else qShr

/-- Single-step branchless `32`-bit unsigned integer-to-IEEE-754 RNE encoder matching
    `rne_u32_exp2_to_ieee_bits` (the `32`-bit hardware specialization of
    `sticky_int128_accumulator.hpp:531-561`). -/
def rneU32Exp2ToIeeeBits (signBit mag : Nat) (exp2 : Int)
    (eBits pBits : Nat) (bias maxNormExp : Int) : Nat :=
  let magSafe : Nat := if mag != 0 then mag else 1
  let msb : Nat := msb32 magSafe
  let eBiased : Int := exp2 + (msb : Int) + bias
  let shrEff : Int :=
    if 1 ≤ eBiased then (msb : Int) - (pBits : Int)
    else (1 - bias - (pBits : Int)) - exp2
  let qRne : Nat := rneU32QRne magSafe shrEff
  let baseExp : Nat :=
    if 1 ≤ eBiased ∧ eBiased ≤ maxNormExp then (eBiased - 1).toNat <<< pBits else 0
  let infBits : Nat := ((1 <<< eBits) - 1) <<< pBits
  let comb : Nat := if eBiased > maxNormExp then infBits else baseExp + qRne
  let clamped : Nat := if comb ≥ infBits then infBits else comb
  if mag == 0 then signBit else signBit ||| clamped

/-- Single-step integer RNE from `StickyAccI32State` to `16`-bit `BF16` bits (`+0.0` on exact zero),
    matching `rne_sticky_i32_to_bf16_bits`. -/
def rneStickyI32ToBf16Bits (a : StickyAccI32State) : Nat :=
  if a.acc == 0 then 0
  else
    let sign16 : Nat := if a.acc < 0 then 0x8000 else 0
    rneU32Exp2ToIeeeBits sign16 a.acc.natAbs a.exp2 8 7 127 254

/-- Single-step integer RNE from `StickyAccI32State` to `16`-bit `FP16` bits (`+0.0` on exact zero),
    matching `rne_sticky_i32_to_f16_bits`. -/
def rneStickyI32ToF16Bits (a : StickyAccI32State) : Nat :=
  if a.acc == 0 then 0
  else
    let sign16 : Nat := if a.acc < 0 then 0x8000 else 0
    rneU32Exp2ToIeeeBits sign16 a.acc.natAbs a.exp2 5 10 15 30

/-- Merge two `StickyAccI32State` values `(a + b)` in `32`-bit signed `i32` arithmetic without
    overflow (`|hiAligned| < 2^30`, `|loAligned| < 2^29`, `|sum| < 3 * 2^29 < 2^31`) and with a
    single canonicalize exit maintaining `StickyAccI32Canonical` (`|acc| < 2^29`). -/
def stickyAccI32Merge (a b : StickyAccI32State) : StickyAccI32State :=
  if a.acc == 0 then stickyAccI32Canonicalize b
  else if b.acc == 0 then stickyAccI32Canonicalize a
  else
    let swap : Bool := decide (b.exp2 > a.exp2)
    let hi : StickyAccI32State := if swap then b else a
    let lo : StickyAccI32State := if swap then a else b
    let magHi : Nat := hi.acc.natAbs
    let msbHi : Nat := msb32 magHi
    let headroom : Nat := 28 - msbHi
    let d : Nat := (hi.exp2 - lo.exp2).toNat
    let fits : Bool := decide (d ≤ headroom)
    let shHi : Nat := if fits then d else 29 - msbHi
    let eOut : Int := if fits then lo.exp2 else hi.exp2 - ((29 - msbHi : Nat) : Int)
    let loAligned : Int := if fits then lo.acc else stickyShr32 (d - (29 - msbHi)) lo.acc
    let hiAligned : Int := hi.acc * ((2 ^ shHi : Nat) : Int)
    let sum : Int := hiAligned + loAligned
    if sum == 0 then stickyAccI32Zero
    else
      let shrOvf : Nat :=
        if 2 ^ 30 ≤ sum.natAbs then 2
        else if 2 ^ 29 ≤ sum.natAbs then 1
        else 0
      let normSum : Int := stickyShr32 shrOvf sum
      let normExp : Int := eOut + (shrOvf : Int)
      stickyAccI32Canonicalize ⟨normSum, normExp⟩

/-- Construct a normalized `StickyAccI32State` (`|acc| < 2^29`) from a dyadic pair `(c, exp2)`
    satisfying `|c| < 2^29`. -/
def stickyAccI32OfPair (t : Int × Int) : StickyAccI32State :=
  stickyAccI32Canonicalize ⟨t.1, t.2⟩

/-- Sequential left-fold merge of a list of dyadic terms `(c, exp2)` via `stickyAccI32Merge`. -/
def stickyAccI32MergeList (xs : List (Int × Int)) : StickyAccI32State :=
  xs.foldl (fun acc t => stickyAccI32Merge acc (stickyAccI32OfPair t)) stickyAccI32Zero

/-- General binary reduction tree over dyadic `(c, exp2)` leaves (encompassing sequential `foldl`,
    `foldr`, Wave32 DPP/LDS butterfly trees, and `Split-K` partial merges). -/
inductive StickyMergeTree where
  | empty : StickyMergeTree
  | leaf : Int → Int → StickyMergeTree
  | node : StickyMergeTree → StickyMergeTree → StickyMergeTree

/-- Evaluate a `StickyMergeTree` using `stickyAccI32Merge`. -/
def evalStickyMergeTree : StickyMergeTree → StickyAccI32State
  | .empty => stickyAccI32Zero
  | .leaf c e => stickyAccI32OfPair (c, e)
  | .node l r => stickyAccI32Merge (evalStickyMergeTree l) (evalStickyMergeTree r)

/-- Exact infinite-precision integer sum of a `StickyMergeTree` scaled at base exponent `eBase`. -/
def treeDyadicSumAt (eBase : Int) : StickyMergeTree → Int
  | .empty => 0
  | .leaf c e => if c == 0 then 0 else c * ((2 ^ (e - eBase).toNat : Nat) : Int)
  | .node l r => treeDyadicSumAt eBase l + treeDyadicSumAt eBase r

/-- Sum of leaf absolute magnitudes scaled at base exponent `eBase` (`\sum |c_i| * 2^(e_i - eBase)`). -/
def treeDyadicAbsSumAt (eBase : Int) : StickyMergeTree → Nat
  | .empty => 0
  | .leaf c e => if c == 0 then 0 else c.natAbs * 2 ^ (e - eBase).toNat
  | .node l r => treeDyadicAbsSumAt eBase l + treeDyadicAbsSumAt eBase r

/-- Predicate asserting all non-zero leaves of a `StickyMergeTree` have `|c| < 2^29` and `eBase <= e`. -/
def TreeLeavesValidAt (eBase : Int) : StickyMergeTree → Prop
  | .empty => True
  | .leaf c e => c.natAbs < i29NormLimit ∧ (c ≠ 0 → eBase ≤ e)
  | .node l r => TreeLeavesValidAt eBase l ∧ TreeLeavesValidAt eBase r

/-- Lift a list `xs : List (Int × Int)` to its left-folded `StickyMergeTree`. -/
def listToLeftStickyTree (xs : List (Int × Int)) : StickyMergeTree :=
  xs.foldl (fun t x => .node t (.leaf x.1 x.2)) .empty

/-- Exact dyadic integer sum of `xs : List (Int × Int)` at base exponent `eBase`. -/
def dyadicListSumAt (eBase : Int) : List (Int × Int) → Int
  | [] => 0
  | (c, e) :: rest =>
    (if c == 0 then 0 else c * ((2 ^ (e - eBase).toNat : Nat) : Int)) + dyadicListSumAt eBase rest

/-- Sum of absolute magnitudes of `xs : List (Int × Int)` at base exponent `eBase`. -/
def dyadicListAbsSumAt (eBase : Int) : List (Int × Int) → Nat
  | [] => 0
  | (c, e) :: rest =>
    (if c == 0 then 0 else c.natAbs * 2 ^ (e - eBase).toNat) + dyadicListAbsSumAt eBase rest

/-- Unpack a `16`-bit `BF16` word `h < 65536` into its raw `8`-bit signed significand inside
    `StickyAccI32State` (`|sig8| in 2^7..2^8-1` on normals, `1..2^7-1` on subnormals, `0` on `±0.0`/non-finite). -/
def unpackBf16U16RawToStickyI32 (h : Nat) : StickyAccI32State :=
  let mag15 : Nat := h &&& 0x7FFF
  if mag15 == 0 || mag15 ≥ 0x7F80 then stickyAccI32Zero
  else
    let sign : Nat := (h >>> 15) &&& 1
    let expRaw : Nat := (mag15 >>> 7) &&& 0xFF
    let frac7 : Nat := mag15 &&& 0x7F
    let sig8 : Nat := if expRaw == 0 then frac7 else (0x80 ||| frac7)
    let exp2 : Int := if expRaw == 0 then -133 else (expRaw : Int) - 134
    let signedSig : Int := if sign != 0 then -(sig8 : Int) else (sig8 : Int)
    ⟨signedSig, exp2⟩

/-- Canonicalized `StickyAccI32State` unpacking of a `16`-bit `BF16` word `h`. -/
def unpackBf16U16ToStickyI32 (h : Nat) : StickyAccI32State :=
  stickyAccI32Canonicalize (unpackBf16U16RawToStickyI32 h)

/-- Unpack an `FP32`-carried `BF16` bit pattern `u` (`h <<< 16`, such as `bf16WeightedRouteTerm`)
    into `StickyAccI32State`. -/
def unpackBf16F32BitsToStickyI32 (u : Nat) : StickyAccI32State :=
  unpackBf16U16ToStickyI32 ((u >>> 16) &&& 0xFFFF)

/-- Unpack a `16`-bit `FP16` word `h < 65536` into its raw `11`-bit signed significand inside
    `StickyAccI32State` (`|sig11| in 2^10..2^11-1` on normals, `1..2^10-1` on subnormals, `0` on `±0.0`/non-finite). -/
def unpackF16U16RawToStickyI32 (h : Nat) : StickyAccI32State :=
  let mag15 : Nat := h &&& 0x7FFF
  if mag15 == 0 || mag15 ≥ 0x7C00 then stickyAccI32Zero
  else
    let sign : Nat := (h >>> 15) &&& 1
    let expRaw : Nat := (mag15 >>> 10) &&& 0x1F
    let frac10 : Nat := mag15 &&& 0x3FF
    let sig11 : Nat := if expRaw == 0 then frac10 else (0x400 ||| frac10)
    let exp2 : Int := if expRaw == 0 then -24 else (expRaw : Int) - 25
    let signedSig : Int := if sign != 0 then -(sig11 : Int) else (sig11 : Int)
    ⟨signedSig, exp2⟩

/-- Canonicalized `StickyAccI32State` unpacking of a `16`-bit `FP16` word `h`. -/
def unpackF16U16ToStickyI32 (h : Nat) : StickyAccI32State :=
  stickyAccI32Canonicalize (unpackF16U16RawToStickyI32 h)

/-- Single slot step of the `StickyAccI32` `OLMoE` combine (`0` intra-step float rounding):
    skips invalid or zero-weight slots and merges finite `bf16WeightedRouteTerm` in `StickyAccI32State`. -/
def gpuCombineStickyI32SlotStep (ops : OlmoeFp32Ops) (numExperts : Nat)
    (acc : StickyAccI32State) (r : OlmoeRouteEntry) : StickyAccI32State :=
  if r.expertId < numExperts && (r.routeWeightF32 &&& 0x7FFFFFFF) != 0 then
    stickyAccI32Merge acc (unpackBf16F32BitsToStickyI32 (bf16WeightedRouteTerm ops r))
  else acc

/-- Rolled `slot = 0 .. routes.length - 1` `StickyAccI32` combine loop. -/
def gpuCombineStickyI32SlotLoopGo (ops : OlmoeFp32Ops) (numExperts : Nat)
    (routes : List OlmoeRouteEntry) (slot : Nat) (acc : StickyAccI32State) : StickyAccI32State :=
  if _ : slot < routes.length then
    let nextAcc := gpuCombineStickyI32SlotStep ops numExperts acc (listGetOr ⟨0, 0, 0, 0⟩ routes slot)
    gpuCombineStickyI32SlotLoopGo ops numExperts routes (slot + 1) nextAcc
  else acc
termination_by routes.length - slot

/-- Rolled GPU `StickyAccI32` `OLMoE` `torch_stage_rne` combine (`0` intra-step float rounding,
    single final `rneStickyI32ToBf16Bits` cast). -/
def gpuCombineStickyI32TorchStageRne (ops : OlmoeFp32Ops) (numExperts : Nat)
    (routes : List OlmoeRouteEntry) : Nat :=
  rneStickyI32ToBf16Bits (gpuCombineStickyI32SlotLoopGo ops numExperts routes 0 stickyAccI32Zero)

/-- Reference fold-all `StickyAccI32` `OLMoE` combine over `routes` followed by one final `BF16` RNE cast. -/
def refCombineStickyI32SumBf16 (ops : OlmoeFp32Ops) (routes : List OlmoeRouteEntry) : Nat :=
  rneStickyI32ToBf16Bits
    (routes.foldl
      (fun acc r => stickyAccI32Merge acc (unpackBf16F32BitsToStickyI32 (bf16WeightedRouteTerm ops r)))
      stickyAccI32Zero)

/-- Exact odd symmetry of `stickyShr`: `stickyShr s (-y) = -stickyShr s y` across all `s : Nat` and `y : Int`. -/
theorem stickyShr_neg (s : Nat) (y : Int) :
    stickyShr s (-y) = -stickyShr s y := by
  rw [stickyShr_eq_div_two_pow_succ s (-y), stickyShr_eq_div_two_pow_succ s y]
  let P1 : Int := ((2 ^ (s + 1) : Nat) : Int)
  have hP1Pos : 0 < P1 := Int.ofNat_lt.mpr (Nat.two_pow_pos (s + 1))
  let q : Int := y / P1
  let r : Int := y % P1
  have hr0 : 0 ≤ r := Int.emod_nonneg y (by omega)
  have hrLt : r < P1 := Int.emod_lt_of_pos y hP1Pos
  have hdm : P1 * q + r = y := by
    rw [Int.mul_comm]; exact Int.ediv_mul_add_emod y P1
  change 2 * ((-y) / P1) + (if (-y) % P1 == 0 then 0 else 1) =
    -(2 * q + (if r == 0 then 0 else 1))
  by_cases hrZero : r = 0
  · have hyNeg : -y = P1 * (-q) + 0 := by
      rw [Int.add_zero, Int.mul_neg]; omega
    have hdmNeg := int_ediv_emod_of_eq (-y) P1 (-q) 0 hP1Pos hyNeg (by omega) hP1Pos
    rw [hdmNeg.1, hdmNeg.2, hrZero]
    simp only [beq_self_eq_true, ↓reduceIte, Int.add_zero]
    omega
  · have hyNeg : -y = P1 * (-q - 1) + (P1 - r) := by
      have hSub : -q - 1 = -(q + 1) := by omega
      have hMul : P1 * (-q - 1) = -(P1 * q) - P1 := by
        rw [hSub, Int.mul_neg, Int.mul_add, Int.mul_one]; omega
      omega
    have hdmNeg := int_ediv_emod_of_eq (-y) P1 (-q - 1) (P1 - r) hP1Pos hyNeg (by omega) (by omega)
    have hb1 : (P1 - r == 0) = false := beq_false_of_ne (by omega)
    have hb2 : (r == 0) = false := beq_false_of_ne hrZero
    rw [hdmNeg.1, hdmNeg.2]
    simp only [hb1, hb2, Bool.false_eq_true, ↓reduceIte]
    omega

/-- Hardware `sticky_shr_u32` bitwise equivalence: `(stickyShrU32 s u : Int) = stickyShr s (u : Int)`
    across all shifts `s : Nat` and `32`-bit unsigned words `u < 2^32`. -/
theorem stickyShrU32_eq_stickyShr (s u : Nat) (hU : u < 2 ^ 32) :
    (stickyShrU32 s u : Int) = stickyShr s (u : Int) ∧
    stickyShrU32 s u < 2 ^ 32 := by
  have hEqNat : stickyShrU32 s u = stickyShrNat s u := by
    unfold stickyShrU32 stickyShrNat
    by_cases hs0 : s = 0
    · subst hs0
      have hOr0 : u ||| 0 = u := by apply Nat.eq_of_testBit_eq; intro i; simp
      simp [hOr0]
    · have hbS0 : (s == 0) = false := beq_false_of_ne hs0
      simp only [hbS0, Bool.false_eq_true, ↓reduceIte]
      by_cases hs32 : 32 ≤ s
      · have hPowLe : 2 ^ 32 ≤ 2 ^ s := Nat.pow_le_pow_right (by omega) hs32
        have huLtS : u < 2 ^ s := Nat.lt_of_lt_of_le hU hPowLe
        have hShr0 : u >>> s = 0 := by
          rw [Nat.shiftRight_eq_div_pow]; exact Nat.div_eq_of_lt huLtS
        have hMask32 : u &&& 0xFFFFFFFF = u := by
          rw [show (0xFFFFFFFF : Nat) = 2 ^ 32 - 1 from rfl,
              Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hU]
        have hMaskS : u &&& (2 ^ s - 1) = u := by
          rw [Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt huLtS]
        simp only [hs32, ↓reduceIte, hShr0, hMask32, hMaskS]
        by_cases hu0 : u = 0 <;> simp [hu0]
      · have hNot32 : ¬ (32 ≤ s) := hs32
        have hClamp : (if s < 31 then s else 31) = s := by split <;> omega
        have hShl : (1 <<< s) = 2 ^ s := by rw [Nat.shiftLeft_eq, Nat.one_mul]
        simp only [hNot32, ↓reduceIte, hClamp, hShl]
        by_cases hRem0 : (u &&& (2 ^ s - 1)) = 0 <;> simp [hRem0]
  rw [hEqNat]
  refine ⟨stickyShrNat_eq_stickyShr s u, ?_⟩
  unfold stickyShrNat
  have hDivLt : u >>> s < 2 ^ 32 := by
    rw [Nat.shiftRight_eq_div_pow]
    exact Nat.lt_of_le_of_lt (Nat.div_le_self u (2 ^ s)) hU
  have hStLt : (if (u &&& (2 ^ s - 1)) == 0 then 0 else 1) < 2 ^ 32 := by
    split <;> decide
  exact Nat.or_lt_two_pow hDivLt hStLt

/-- Hardware `sticky_shr_i32` equivalence: `stickyShr32 s y = stickyShr s y` across all `s : Nat`
    and all `y : Int` with `|y| < 2^32` (covering the entire signed `32`-bit `i32` domain). -/
theorem stickyShr32_eq_stickyShr (s : Nat) (y : Int) (hY : y.natAbs < 2 ^ 32) :
    stickyShr32 s y = stickyShr s y := by
  unfold stickyShr32
  by_cases hs0 : s = 0
  · subst hs0; simp [stickyShr]
  · have hbS0 : (s == 0) = false := beq_false_of_ne hs0
    by_cases hy0 : y = 0
    · subst hy0; simp [stickyShr]
    · have hbY0 : (y == 0) = false := beq_false_of_ne hy0
      simp only [hbS0, hbY0, Bool.or_self, Bool.false_eq_true, ↓reduceIte]
      rw [(stickyShrU32_eq_stickyShr s y.natAbs hY).1]
      by_cases hyNeg : y < 0
      · have hyEq : y = -(y.natAbs : Int) := by omega
        simp only [hyNeg, ↓reduceIte]
        rw [← stickyShr_neg s (y.natAbs : Int), ← hyEq]
      · have hyEq : y = (y.natAbs : Int) := by omega
        simp only [hyNeg, ↓reduceIte, ← hyEq]

/-- **`StickyAccI32` Overflow-Free Addition & `1`-Bit Renormalization (`sticky_acc_i32_sum_no_overflow`):**
    For any normalized `a, b : Int` with `|a| < 2^29` and `|b| < 2^29`, `|(a + b)| < 2^30 = i30WindowLimit < 2^31`
    (`32`-bit signed `BitVec 32` / `i32` addition NEVER overflows), and `1`-bit sticky renormalization
    `stickyShr 1 (a + b)` when `|a + b| >= 2^29` yields `< 2^29` while preserving exact `rneGridIndex` equivalence. -/
theorem sticky_acc_i32_sum_no_overflow (a b : Int)
    (ha : a.natAbs < i29NormLimit) (hb : b.natAbs < i29NormLimit) :
    let s : Int := a + b
    let norm : Int := if i29NormLimit ≤ s.natAbs then stickyShr32 1 s else s
    let sOvf : Nat := if i29NormLimit ≤ s.natAbs then 1 else 0
    s.natAbs < i30WindowLimit ∧
    s.natAbs < 2 ^ 31 ∧
    -2147483648 ≤ s ∧ s ≤ 2147483647 ∧
    (bv32OfSigned a + bv32OfSigned b).toInt = s ∧
    (stickyShr 1 s).natAbs < i29NormLimit ∧
    (stickyShr32 1 s).natAbs < i29NormLimit ∧
    norm.natAbs < i29NormLimit ∧
    (∀ K : Int, 0 < K →
      rneGridIndex (2 * K) norm =
        rneGridIndex ((2 * K) * ((2 ^ sOvf : Nat) : Int)) s) := by
  dsimp only []
  unfold i29NormLimit at ha hb ⊢
  unfold i30WindowLimit
  have hTri := Int.natAbs_add_le a b
  have hPow29 : (2 ^ 29 : Nat) = 536870912 := rfl
  have hPow30 : (2 ^ 30 : Nat) = 1073741824 := rfl
  have hPow31 : (2 ^ 31 : Nat) = 2147483648 := rfl
  have hSLt30 : (a + b).natAbs < 2 ^ 30 := by omega
  have hSLt31 : (a + b).natAbs < 2 ^ 31 := by omega
  have hSLt32 : (a + b).natAbs < 2 ^ 32 := by omega
  have hSLo : -2147483648 ≤ a + b := by omega
  have hSHi : a + b ≤ 2147483647 := by omega
  have hBvAdd : (bv32OfSigned a + bv32OfSigned b).toInt = a + b := by
    rw [← bv32OfSigned_add]
    exact bv32OfSigned_toInt_exact (a + b) hSLo hSHi
  have hShr1Lt : (stickyShr 1 (a + b)).natAbs < 2 ^ 29 :=
    stickyShr_window_bound 29 1 (by omega) (a + b) hSLt30
  have hShr32Eq : stickyShr32 1 (a + b) = stickyShr 1 (a + b) :=
    stickyShr32_eq_stickyShr 1 (a + b) hSLt32
  have hShr32Lt : (stickyShr32 1 (a + b)).natAbs < 2 ^ 29 := by
    rw [hShr32Eq]; exact hShr1Lt
  refine ⟨hSLt30, hSLt31, hSLo, hSHi, hBvAdd, hShr1Lt, hShr32Lt, ?_, ?_⟩
  · by_cases hOvf : 2 ^ 29 ≤ (a + b).natAbs
    · simp only [hOvf, ↓reduceIte]; exact hShr32Lt
    · simp only [hOvf, ↓reduceIte]; omega
  · intro K hKPos
    by_cases hOvf : 2 ^ 29 ≤ (a + b).natAbs
    · simp only [hOvf, ↓reduceIte, hShr32Eq]
      exact (rneGridIndex_stickyShr_exact K hKPos 1 (a + b)).symm
    · simp only [hOvf, ↓reduceIte]
      have hOne : ((2 ^ 0 : Nat) : Int) = 1 := rfl
      rw [hOne, Int.mul_one]

/-- **Exact `64`-Bit Product Compaction into `StickyAccI32` (`sticky_acc_i32_from_sig64_compact_bound`):**
    Compacting any intermediate product/significand `prod` with `|prod| < 2^(29 + s)` via `stickyShr s prod`
    stays strictly inside `|c| < 2^29 < 2^31` (`BitVec 32` / `i32` exact) AND preserves exact single-step
    `rneGridIndex` equivalence (including `sig24 < 2^24` transient `i64` post-scales `|acc * sig24| < 2^53 < 2^63`). -/
theorem sticky_acc_i32_from_sig64_compact_bound (s : Nat) (prod : Int)
    (hBound : prod.natAbs < 2 ^ (29 + s)) :
    let c : Int := stickyShr s prod
    c.natAbs < i29NormLimit ∧
    c.natAbs < 2 ^ 31 ∧
    (bv32OfSigned c).toInt = c ∧
    (∀ K : Int, 0 < K →
      rneGridIndex (2 * K) c =
        rneGridIndex ((2 * K) * ((2 ^ s : Nat) : Int)) prod) ∧
    (∀ (acc : Int) (sig24 : Nat),
      acc.natAbs < i29NormLimit → sig24 < 2 ^ 24 →
      (acc * (sig24 : Int)).natAbs < 2 ^ 53 ∧
      (stickyShr 24 (acc * (sig24 : Int))).natAbs < i29NormLimit ∧
      (∀ K : Int, 0 < K →
        rneGridIndex (2 * K) (stickyShr 24 (acc * (sig24 : Int))) =
          rneGridIndex ((2 * K) * ((2 ^ 24 : Nat) : Int)) (acc * (sig24 : Int)))) := by
  dsimp only []
  unfold i29NormLimit
  have hcLt29 : (stickyShr s prod).natAbs < 2 ^ 29 :=
    stickyShr_window_bound 29 s (by omega) prod hBound
  have hPow29 : (2 ^ 29 : Nat) = 536870912 := rfl
  have hPow31 : (2 ^ 31 : Nat) = 2147483648 := rfl
  have hcLt31 : (stickyShr s prod).natAbs < 2 ^ 31 := by omega
  have hcBv : (bv32OfSigned (stickyShr s prod)).toInt = stickyShr s prod :=
    bv32OfSigned_toInt_exact (stickyShr s prod) (by omega) (by omega)
  refine ⟨hcLt29, hcLt31, hcBv,
          fun K hKPos => (rneGridIndex_stickyShr_exact K hKPos s prod).symm, ?_⟩
  intro acc sig24 hAcc hSig
  have hProdLt : (acc * (sig24 : Int)).natAbs < 2 ^ (29 + 24) := by
    rw [Int.natAbs_mul, Int.natAbs_natCast, Nat.pow_add]
    exact Nat.mul_lt_mul_of_lt_of_lt hAcc hSig
  have h53 : 29 + 24 = 53 := rfl
  refine ⟨by rw [← h53]; exact hProdLt,
          stickyShr_window_bound 29 24 (by omega) (acc * (sig24 : Int)) hProdLt,
          fun K hKPos => (rneGridIndex_stickyShr_exact K hKPos 24 (acc * (sig24 : Int))).symm⟩

/-- Exact division-and-oddness specification of structural trailing-zero count `natCtz`. -/
theorem natCtz_spec (fuel u : Nat) :
    (u / 2 ^ natCtz fuel u) * 2 ^ natCtz fuel u = u ∧
    (0 < u → u < 2 ^ fuel →
      (u / 2 ^ natCtz fuel u) % 2 = 1 ∧
      0 < u / 2 ^ natCtz fuel u ∧
      u / 2 ^ natCtz fuel u ≤ u) := by
  induction fuel generalizing u with
  | zero =>
    simp only [natCtz, Nat.pow_zero, Nat.div_one, Nat.mul_one]
    exact ⟨trivial, fun hPos hLt => by omega⟩
  | succ fuel ih =>
    unfold natCtz
    by_cases hu0 : u = 0
    · subst hu0; simp
    · have hb0 : (u == 0) = false := beq_false_of_ne hu0
      simp only [hb0, Bool.false_eq_true, ↓reduceIte]
      by_cases hEv : u % 2 = 0
      · have hbEv : (u % 2 == 0) = true := beq_iff_eq.mpr hEv
        simp only [hbEv, ↓reduceIte]
        have hSub := ih (u / 2)
        have hPow : 2 ^ (1 + natCtz fuel (u / 2)) = 2 * 2 ^ natCtz fuel (u / 2) := by
          rw [Nat.add_comm, Nat.pow_succ, Nat.mul_comm]
        have hDiv : u / 2 ^ (1 + natCtz fuel (u / 2)) = (u / 2) / 2 ^ natCtz fuel (u / 2) := by
          rw [hPow, ← Nat.div_div_eq_div_mul]
        rw [hDiv, hPow]
        refine ⟨?_, ?_⟩
        · calc
            ((u / 2) / 2 ^ natCtz fuel (u / 2)) * (2 * 2 ^ natCtz fuel (u / 2))
              = 2 * (((u / 2) / 2 ^ natCtz fuel (u / 2)) * 2 ^ natCtz fuel (u / 2)) := by
                rw [← Nat.mul_assoc, Nat.mul_comm _ 2, Nat.mul_assoc]
            _ = 2 * (u / 2) := by rw [hSub.1]
            _ = u := by omega
        · intro hPos hLt
          have hHalfPos : 0 < u / 2 := by omega
          have hHalfLt : u / 2 < 2 ^ fuel := by
            rw [Nat.pow_succ] at hLt; omega
          have hSubOdd := hSub.2 hHalfPos hHalfLt
          exact ⟨hSubOdd.1, hSubOdd.2.1, Nat.le_trans hSubOdd.2.2 (Nat.div_le_self u 2)⟩
      · have hbEv : (u % 2 == 0) = false := beq_false_of_ne hEv
        simp only [hbEv, Bool.false_eq_true, ↓reduceIte, Nat.pow_zero, Nat.div_one, Nat.mul_one]
        exact ⟨trivial, fun hPos _ => ⟨by omega, hPos, Nat.le_refl u⟩⟩

/-- `stickyAccI32Canonicalize` establishes `StickyAccI32Canonical` while preserving exact `dyadicValAt eBase`. -/
theorem stickyAccI32Canonicalize_spec (v : StickyAccI32State)
    (hBnd : v.acc.natAbs < i29NormLimit) :
    let res := stickyAccI32Canonicalize v
    StickyAccI32Canonical res ∧
    (v.acc = 0 ↔ res.acc = 0) ∧
    (v.acc ≠ 0 → v.exp2 ≤ res.exp2) ∧
    (∀ eBase : Int, (v.acc ≠ 0 → eBase ≤ v.exp2) →
      (res.acc ≠ 0 → eBase ≤ res.exp2) ∧
      dyadicValAt eBase res = dyadicValAt eBase v) := by
  dsimp only []
  unfold stickyAccI32Canonicalize
  by_cases hv0 : v.acc = 0
  · have hb0 : (v.acc == 0) = true := beq_iff_eq.mpr hv0
    simp only [hb0, ↓reduceIte]
    refine ⟨⟨by decide, fun _ => rfl, fun hNe => False.elim (hNe rfl)⟩,
            ⟨fun _ => rfl, fun _ => hv0⟩,
            fun hNe => False.elim (hNe hv0), ?_⟩
    intro eBase _
    refine ⟨fun hNe => False.elim (hNe rfl), ?_⟩
    unfold dyadicValAt stickyAccI32Zero
    simp [hb0]
  · have hb0 : (v.acc == 0) = false := beq_false_of_ne hv0
    simp only [hb0, Bool.false_eq_true, ↓reduceIte]
    let mag : Nat := v.acc.natAbs
    have hMagPos : 0 < mag := Int.natAbs_pos.mpr hv0
    have hMagLt29 : mag < i29NormLimit := hBnd
    have hMagLt32 : mag < 2 ^ 32 := Nat.lt_trans hMagLt29 (by decide)
    let tz : Nat := natCtz 32 mag
    let cMag : Nat := mag / 2 ^ tz
    have hCtz := natCtz_spec 32 mag
    have hOdd := hCtz.2 hMagPos hMagLt32
    let cOut : Int := if v.acc < 0 then -(cMag : Int) else (cMag : Int)
    have hcAbs : cOut.natAbs = cMag := by
      dsimp only [cOut]; split <;> simp
    have hcNe0 : cOut ≠ 0 := by
      intro hEq
      have hAbs0 : cOut.natAbs = 0 := by rw [hEq]; rfl
      rw [hcAbs] at hAbs0
      have hPosC : 0 < cMag := hOdd.2.1
      omega
    have hMulInt : (cMag : Int) * ((2 ^ tz : Nat) : Int) = (mag : Int) := by
      rw [← Int.natCast_mul, hCtz.1]
    have hcMul : cOut * ((2 ^ tz : Nat) : Int) = v.acc := by
      dsimp only [cOut]
      by_cases hNeg : v.acc < 0
      · have hvEq : v.acc = -(mag : Int) := by dsimp only [mag]; omega
        simp only [hNeg, ↓reduceIte]
        rw [Int.neg_mul, hMulInt, ← hvEq]
      · have hvEq : v.acc = (mag : Int) := by dsimp only [mag]; omega
        simp only [hNeg, ↓reduceIte]
        rw [hMulInt, ← hvEq]
    have hCanon : StickyAccI32Canonical ⟨cOut, v.exp2 + (tz : Int)⟩ := by
      refine ⟨?_, fun hZ => False.elim (hcNe0 hZ), fun _ => ?_⟩
      · change cOut.natAbs < i29NormLimit
        rw [hcAbs]; exact Nat.lt_of_le_of_lt hOdd.2.2 hMagLt29
      · change cOut.natAbs % 2 = 1
        rw [hcAbs]; exact hOdd.1
    refine ⟨hCanon,
            ⟨fun hZ => False.elim (hv0 hZ), fun hZ => False.elim (hcNe0 hZ)⟩,
            fun _ => by omega, ?_⟩
    intro eBase hBase
    have hVE : eBase ≤ v.exp2 := hBase hv0
    refine ⟨fun _ => by omega, ?_⟩
    change dyadicValAt eBase ⟨cOut, v.exp2 + (tz : Int)⟩ = dyadicValAt eBase v
    unfold dyadicValAt
    dsimp only []
    have hbc0 : (cOut == 0) = false := beq_false_of_ne hcNe0
    simp only [hb0, hbc0, Bool.false_eq_true, ↓reduceIte]
    have hExpSplit : (v.exp2 + (tz : Int) - eBase).toNat = tz + (v.exp2 - eBase).toNat := by
      omega
    rw [hExpSplit, Nat.pow_add, Int.natCast_mul, ← Int.mul_assoc, hcMul]

private theorem odd_mul_two_pow_unique (m1 m2 k1 k2 : Nat)
    (hOdd1 : m1 % 2 = 1) (hOdd2 : m2 % 2 = 1)
    (hEq : m1 * 2 ^ k1 = m2 * 2 ^ k2) :
    m1 = m2 ∧ k1 = k2 := by
  by_cases hLt1 : k1 < k2
  · exfalso
    have hSplit : 2 ^ k2 = 2 ^ (k2 - k1) * 2 ^ k1 := by
      rw [← Nat.pow_add]; congr 1; omega
    rw [hSplit, ← Nat.mul_assoc] at hEq
    have hmEq : m1 = m2 * 2 ^ (k2 - k1) := by
      have hDiv := congrArg (· / 2 ^ k1) hEq
      rw [Nat.mul_div_cancel _ (Nat.two_pow_pos k1),
          Nat.mul_div_cancel _ (Nat.two_pow_pos k1)] at hDiv
      exact hDiv
    have hEv : 2 ^ (k2 - k1) = 2 * 2 ^ (k2 - k1 - 1) := by
      have hk : k2 - k1 = (k2 - k1 - 1) + 1 := by omega
      calc
        2 ^ (k2 - k1) = 2 ^ ((k2 - k1 - 1) + 1) := congrArg (2 ^ ·) hk
        _ = 2 * 2 ^ (k2 - k1 - 1) := by rw [Nat.pow_succ, Nat.mul_comm]
    rw [hEv, ← Nat.mul_assoc, Nat.mul_comm m2 2, Nat.mul_assoc] at hmEq
    omega
  · by_cases hLt2 : k2 < k1
    · exfalso
      have hSplit : 2 ^ k1 = 2 ^ (k1 - k2) * 2 ^ k2 := by
        rw [← Nat.pow_add]; congr 1; omega
      rw [hSplit, ← Nat.mul_assoc] at hEq
      have hmEq : m2 = m1 * 2 ^ (k1 - k2) := by
        have hDiv := congrArg (· / 2 ^ k2) hEq.symm
        rw [Nat.mul_div_cancel _ (Nat.two_pow_pos k2),
            Nat.mul_div_cancel _ (Nat.two_pow_pos k2)] at hDiv
        exact hDiv
      have hEv : 2 ^ (k1 - k2) = 2 * 2 ^ (k1 - k2 - 1) := by
        have hk : k1 - k2 = (k1 - k2 - 1) + 1 := by omega
        calc
          2 ^ (k1 - k2) = 2 ^ ((k1 - k2 - 1) + 1) := congrArg (2 ^ ·) hk
          _ = 2 * 2 ^ (k1 - k2 - 1) := by rw [Nat.pow_succ, Nat.mul_comm]
      rw [hEv, ← Nat.mul_assoc, Nat.mul_comm m1 2, Nat.mul_assoc] at hmEq
      omega
    · have hkEq : k1 = k2 := by omega
      subst hkEq
      have hmEq : m1 = m2 := by
        have hDiv := congrArg (· / 2 ^ k1) hEq
        rw [Nat.mul_div_cancel _ (Nat.two_pow_pos k1),
            Nat.mul_div_cancel _ (Nat.two_pow_pos k1)] at hDiv
        exact hDiv
      exact ⟨hmEq, rfl⟩

/-- **Canonical Odd-Significand Uniqueness (`stickyAccI32Canonical_unique`):**
    Any two `StickyAccI32Canonical` states with the same exact dyadic value `dyadicValAt eBase`
    are equal bit-for-bit (`s1 = s2`, identical `acc` and `exp2`). -/
theorem stickyAccI32Canonical_unique (s1 s2 : StickyAccI32State) (eBase : Int)
    (hC1 : StickyAccI32Canonical s1) (hC2 : StickyAccI32Canonical s2)
    (hB1 : s1.acc ≠ 0 → eBase ≤ s1.exp2) (hB2 : s2.acc ≠ 0 → eBase ≤ s2.exp2)
    (hVal : dyadicValAt eBase s1 = dyadicValAt eBase s2) :
    s1 = s2 := by
  unfold dyadicValAt at hVal
  by_cases hs1 : s1.acc = 0
  · have hb1 : (s1.acc == 0) = true := beq_iff_eq.mpr hs1
    rw [hb1] at hVal
    simp only [↓reduceIte] at hVal
    by_cases hs2 : s2.acc = 0
    · cases s1; cases s2
      dsimp only [] at hs1 hs2
      have he1 := hC1.2.1 hs1
      have he2 := hC2.2.1 hs2
      dsimp only [] at he1 he2
      subst hs1 hs2 he1 he2; rfl
    · exfalso
      have hb2 : (s2.acc == 0) = false := beq_false_of_ne hs2
      rw [hb2] at hVal
      simp only [Bool.false_eq_true, ↓reduceIte] at hVal
      have hPPos : (0 : Int) < ((2 ^ (s2.exp2 - eBase).toNat : Nat) : Int) :=
        Int.ofNat_lt.mpr (Nat.two_pow_pos _)
      have hAcc0 : s2.acc = 0 := by
        have hDiv := congrArg (· / ((2 ^ (s2.exp2 - eBase).toNat : Nat) : Int)) hVal.symm
        rw [Int.mul_ediv_cancel s2.acc (by omega), Int.zero_ediv] at hDiv
        exact hDiv
      exact hs2 hAcc0
  · have hb1 : (s1.acc == 0) = false := beq_false_of_ne hs1
    rw [hb1] at hVal
    simp only [Bool.false_eq_true, ↓reduceIte] at hVal
    by_cases hs2 : s2.acc = 0
    · exfalso
      have hb2 : (s2.acc == 0) = true := beq_iff_eq.mpr hs2
      rw [hb2] at hVal
      simp only [↓reduceIte] at hVal
      have hPPos : (0 : Int) < ((2 ^ (s1.exp2 - eBase).toNat : Nat) : Int) :=
        Int.ofNat_lt.mpr (Nat.two_pow_pos _)
      have hAcc0 : s1.acc = 0 := by
        have hDiv := congrArg (· / ((2 ^ (s1.exp2 - eBase).toNat : Nat) : Int)) hVal
        rw [Int.mul_ediv_cancel s1.acc (by omega), Int.zero_ediv] at hDiv
        exact hDiv
      exact hs1 hAcc0
    · have hb2 : (s2.acc == 0) = false := beq_false_of_ne hs2
      rw [hb2] at hVal
      simp only [Bool.false_eq_true, ↓reduceIte] at hVal
      have hNatEq : s1.acc.natAbs * 2 ^ (s1.exp2 - eBase).toNat =
          s2.acc.natAbs * 2 ^ (s2.exp2 - eBase).toNat := by
        have hAbs := congrArg Int.natAbs hVal
        rw [Int.natAbs_mul, Int.natAbs_mul, Int.natAbs_natCast, Int.natAbs_natCast] at hAbs
        exact hAbs
      have hUniq := odd_mul_two_pow_unique _ _ _ _ (hC1.2.2 hs1) (hC2.2.2 hs2) hNatEq
      have he1 := hB1 hs1
      have he2 := hB2 hs2
      have hExpEq : s1.exp2 = s2.exp2 := by
        have hkEq := hUniq.2; omega
      rw [hUniq.2] at hVal
      have hPPos : (0 : Int) < ((2 ^ (s2.exp2 - eBase).toNat : Nat) : Int) :=
        Int.ofNat_lt.mpr (Nat.two_pow_pos _)
      have hAccEq : s1.acc = s2.acc := by
        have hDiv := congrArg (· / ((2 ^ (s2.exp2 - eBase).toNat : Nat) : Int)) hVal
        rw [Int.mul_ediv_cancel s1.acc (by omega),
            Int.mul_ediv_cancel s2.acc (by omega)] at hDiv
        exact hDiv
      cases s1; cases s2
      dsimp only [] at hAccEq hExpEq
      subst hAccEq hExpEq; rfl

/-- Scale invariance of `rneGridIndex`: multiplying both half-ULP `H > 0` and input `y` by `P > 0`
    leaves `rneGridIndex` invariant (`rneGridIndex (H * P) (y * P) = rneGridIndex H y`). -/
theorem rneGridIndex_mul_scale (H P y : Int) (hH : 0 < H) (hP : 0 < P) :
    rneGridIndex (H * P) (y * P) = rneGridIndex H y := by
  unfold rneGridIndex
  dsimp only []
  let step : Int := 2 * H
  have hStepPos : 0 < step := by omega
  let q : Int := y / step
  let r : Int := y % step
  have hr0 : 0 ≤ r := Int.emod_nonneg y (by omega)
  have hrLt : r < step := Int.emod_lt_of_pos y hStepPos
  have hdm : step * q + r = y := by
    rw [Int.mul_comm]; exact Int.ediv_mul_add_emod y step
  have hStepMul : 2 * (H * P) = (step * P) := by
    dsimp only [step]; rw [Int.mul_assoc]
  have hyMul : y * P = (step * P) * q + r * P := by
    calc
      y * P = (step * q + r) * P := by rw [hdm]
      _ = (step * P) * q + r * P := by
        rw [Int.add_mul, Int.mul_assoc, Int.mul_comm q P, ← Int.mul_assoc]
  have hrP0 : 0 ≤ r * P := Int.mul_nonneg hr0 (by omega)
  have hrPLt : r * P < step * P := by
    have hm := Int.mul_le_mul_of_nonneg_right (by omega : r + 1 ≤ step) (by omega : 0 ≤ P)
    rw [Int.add_mul, Int.one_mul] at hm
    omega
  have hdmP := int_ediv_emod_of_eq (y * P) (step * P) q (r * P)
    (Int.mul_pos hStepPos hP) hyMul hrP0 hrPLt
  change (if (y * P) % (2 * (H * P)) < H * P then (y * P) / (2 * (H * P))
          else if H * P < (y * P) % (2 * (H * P)) then (y * P) / (2 * (H * P)) + 1
          else if ((y * P) / (2 * (H * P))) % 2 == 0 then (y * P) / (2 * (H * P))
          else (y * P) / (2 * (H * P)) + 1) =
         (if r < H then q else if H < r then q + 1 else if q % 2 == 0 then q else q + 1)
  rw [hStepMul, hdmP.1, hdmP.2]
  by_cases hrLtH : r < H
  · have hRP : r * P < H * P := by
      have hm := Int.mul_le_mul_of_nonneg_right (by omega : r + 1 ≤ H) (by omega : 0 ≤ P)
      rw [Int.add_mul, Int.one_mul] at hm; omega
    simp [hrLtH, hRP]
  · by_cases hrGtH : H < r
    · have hRP : H * P < r * P := by
        have hm := Int.mul_le_mul_of_nonneg_right (by omega : H + 1 ≤ r) (by omega : 0 ≤ P)
        rw [Int.add_mul, Int.one_mul] at hm; omega
      have hNRP : ¬ (r * P < H * P) := by omega
      simp [hrLtH, hrGtH, hNRP, hRP]
    · have hrEq : r = H := by omega
      rw [hrEq]
      simp [Int.lt_irrefl]

/-- Hardware `rneU32QRne` equals textbook `rneGridIndex (2^(shrEff - 1)) mag` across all `1 <= mag < 2^32`
    and all right-shifts `1 <= shrEff`. -/
theorem rneU32_qRne_eq_rneGridIndex (mag : Nat) (shrEff : Int)
    (hPos : 1 ≤ mag) (hLt32 : mag < 2 ^ 32) (hShr : 1 ≤ shrEff) :
    (rneU32QRne mag shrEff : Int) =
      rneGridIndex ((2 ^ (shrEff.toNat - 1) : Nat) : Int) (mag : Int) := by
  unfold rneU32QRne
  have hNotLe0 : ¬ (shrEff ≤ 0) := by omega
  simp only [hNotLe0, ↓reduceIte]
  by_cases hGe33 : shrEff ≥ 33
  · simp only [hGe33, ↓reduceIte]
    have hsGe32 : 32 ≤ shrEff.toNat - 1 := by omega
    have hHGe : 2 ^ 32 ≤ 2 ^ (shrEff.toNat - 1) := Nat.pow_le_pow_right (by omega) hsGe32
    let H : Int := ((2 ^ (shrEff.toNat - 1) : Nat) : Int)
    have hMagLtH : (mag : Int) < H := Int.ofNat_lt.mpr (Nat.lt_of_lt_of_le hLt32 hHGe)
    have hHPos : 0 < H := Int.ofNat_lt.mpr (Nat.two_pow_pos _)
    have hdm := int_ediv_emod_of_eq (mag : Int) (2 * H) 0 (mag : Int)
      (by omega) (by simp) (by omega) (by omega)
    unfold rneGridIndex; dsimp only []
    change (0 : Int) = (if (mag : Int) % (2 * H) < H then (mag : Int) / (2 * H) else _)
    rw [hdm.1, hdm.2]
    simp [hMagLtH]
  · simp only [hGe33, ↓reduceIte]
    by_cases hEq32 : shrEff = 32
    · subst hEq32
      have hb32 : ((32 : Int) == 32) = true := rfl
      simp only [hb32, ↓reduceIte]
      have hToNat : (32 : Int).toNat - 1 = 31 := rfl
      rw [hToNat]
      have hStepEq : (2 : Int) * ((2 ^ 31 : Nat) : Int) = ((2 ^ 32 : Nat) : Int) := by decide
      have hdm := int_ediv_emod_of_eq (mag : Int) (2 * ((2 ^ 31 : Nat) : Int)) 0 (mag : Int)
        (by decide) (by simp) (by omega) (by rw [hStepEq]; exact Int.ofNat_lt.mpr hLt32)
      unfold rneGridIndex; dsimp only []
      rw [hdm.1, hdm.2]
      have hHVal : ((2 ^ 31 : Nat) : Int) = 0x80000000 := by decide
      rw [hHVal]
      by_cases hGt : mag > 0x80000000
      · have hNotLt : ¬ ((mag : Int) < 0x80000000) := by omega
        have hGtI : (0x80000000 : Int) < (mag : Int) := by omega
        simp only [hGt, hNotLt, hGtI, ↓reduceIte]; rfl
      · simp only [hGt, ↓reduceIte]
        by_cases hLt : (mag : Int) < 0x80000000
        · simp only [hLt, ↓reduceIte]; rfl
        · have hNotGtI : ¬ ((0x80000000 : Int) < (mag : Int)) := by omega
          have hEv0 : ((0 : Int) % 2 == 0) = true := rfl
          simp only [hLt, hNotGtI, hEv0, ↓reduceIte]; rfl
    · have hb32 : (shrEff == 32) = false := beq_false_of_ne hEq32
      have hRange : 1 ≤ shrEff ∧ shrEff ≤ 31 := by omega
      simp only [hb32, Bool.false_eq_true, hRange, and_self, ↓reduceIte]
      let s : Nat := shrEff.toNat
      have hsRange : 1 ≤ s ∧ s ≤ 31 := by dsimp only [s]; omega
      let HNat : Nat := 2 ^ (s - 1)
      let stepNat : Nat := 2 ^ s
      have hStep2H : stepNat = 2 * HNat := by
        dsimp only [stepNat, HNat]
        have hsEq : s = (s - 1) + 1 := by omega
        calc
          2 ^ s = 2 ^ ((s - 1) + 1) := congrArg (2 ^ ·) hsEq
          _ = 2 * 2 ^ (s - 1) := by rw [Nat.pow_succ, Nat.mul_comm]
      have hShlS : (1 <<< s) = stepNat := by rw [Nat.shiftLeft_eq, Nat.one_mul]
      have hShlH : (1 <<< (s - 1)) = HNat := by rw [Nat.shiftLeft_eq, Nat.one_mul]
      change (((mag >>> s) + (if (mag &&& ((1 <<< s) - 1)) > (1 <<< (s - 1)) ||
          ((mag &&& ((1 <<< s) - 1)) == (1 <<< (s - 1)) && ((mag >>> s) &&& 1) != 0)
          then 1 else 0) : Nat) : Int) =
        rneGridIndex (HNat : Int) (mag : Int)
      rw [hShlS, hShlH, Nat.shiftRight_eq_div_pow, Nat.and_two_pow_sub_one_eq_mod,
          show (1 : Nat) = 2 ^ 1 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
      unfold rneGridIndex; dsimp only []
      have h2HInt : 2 * (HNat : Int) = (stepNat : Int) := by
        rw [hStep2H, Int.natCast_mul]; rfl
      have hDivCast : (mag : Int) / (2 * (HNat : Int)) = ((mag / stepNat : Nat) : Int) := by
        rw [h2HInt]; rfl
      have hModCast : (mag : Int) % (2 * (HNat : Int)) = ((mag % stepNat : Nat) : Int) := by
        rw [h2HInt]; rfl
      change (((mag / stepNat) + (if mag % stepNat > HNat ||
          (mag % stepNat == HNat && (mag / stepNat) % 2 != 0) then 1 else 0) : Nat) : Int) =
        (if (mag : Int) % (2 * (HNat : Int)) < (HNat : Int) then (mag : Int) / (2 * (HNat : Int))
         else if (HNat : Int) < (mag : Int) % (2 * (HNat : Int)) then
           (mag : Int) / (2 * (HNat : Int)) + 1
         else if ((mag : Int) / (2 * (HNat : Int))) % 2 == 0 then
           (mag : Int) / (2 * (HNat : Int))
         else (mag : Int) / (2 * (HNat : Int)) + 1)
      rw [hDivCast, hModCast]
      by_cases hLt : mag % stepNat < HNat
      · have hLtI : ((mag % stepNat : Nat) : Int) < (HNat : Int) := Int.ofNat_lt.mpr hLt
        have hNotGt : ¬ (mag % stepNat > HNat) := by omega
        have hbEq : (mag % stepNat == HNat) = false := beq_false_of_ne (by omega)
        have hCond : (decide (mag % stepNat > HNat) ||
            (mag % stepNat == HNat && (mag / stepNat) % 2 != 0)) = false := by
          simp [hNotGt, hbEq]
        rw [hCond]
        simp only [Bool.false_eq_true, hLtI, ↓reduceIte, Nat.add_zero]
      · by_cases hGt : HNat < mag % stepNat
        · have hNotLtI : ¬ (((mag % stepNat : Nat) : Int) < (HNat : Int)) := by omega
          have hGtI : (HNat : Int) < ((mag % stepNat : Nat) : Int) := Int.ofNat_lt.mpr hGt
          have hGtB : mag % stepNat > HNat := hGt
          have hCond : (decide (mag % stepNat > HNat) ||
              (mag % stepNat == HNat && (mag / stepNat) % 2 != 0)) = true := by
            simp [hGtB]
          rw [hCond]
          simp only [hNotLtI, hGtI, ↓reduceIte, Int.natCast_add]
          rfl
        · have hEq : mag % stepNat = HNat := by omega
          rw [hEq]
          have hCond : (decide (HNat > HNat) || (HNat == HNat && (mag / stepNat) % 2 != 0)) =
              ((mag / stepNat) % 2 != 0) := by simp
          rw [hCond]
          simp only [Int.lt_irrefl, ↓reduceIte]
          by_cases hEv : (mag / stepNat) % 2 = 0
          · have hb1 : ((mag / stepNat) % 2 != 0) = false := by simp [hEv]
            have hb2 : ((((mag / stepNat : Nat) : Int) % 2) == 0) = true :=
              beq_iff_eq.mpr (by omega)
            rw [hb1, hb2]
            simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
          · have hb1 : ((mag / stepNat) % 2 != 0) = true := bne_iff_ne.mpr hEv
            have hb2 : ((((mag / stepNat : Nat) : Int) % 2) == 0) = false :=
              beq_false_of_ne (by omega)
            rw [hb1, hb2]
            simp only [Bool.false_eq_true, ↓reduceIte, Int.natCast_add]
            rfl

private theorem bitLen_bounds_aux : ∀ (w n : Nat), 0 < n → n < 2 ^ w →
    1 ≤ bitLen n ∧ 2 ^ (bitLen n - 1) ≤ n ∧ n < 2 ^ bitLen n
  | 0, _, hPos, hLt => by simp at hLt; omega
  | w + 1, n, hPos, hLt => by
    by_cases hn1 : n = 1
    · subst hn1
      have hb1 : bitLen 1 = 1 := by unfold bitLen; simp [bitLen]
      rw [hb1]; decide
    · have hn0 : n ≠ 0 := by omega
      have hDivPos : 0 < n / 2 := by omega
      have hDivLt : n / 2 < 2 ^ w := by
        rw [Nat.pow_succ] at hLt; omega
      have ih := bitLen_bounds_aux w (n / 2) hDivPos hDivLt
      have hbl : bitLen n = 1 + bitLen (n / 2) := by
        conv => lhs; unfold bitLen
        simp [hn0]
      rw [hbl]
      have hSub : (1 + bitLen (n / 2)) - 1 = bitLen (n / 2) := by omega
      rw [hSub]
      have hPowLo : 2 ^ bitLen (n / 2) = 2 * 2 ^ (bitLen (n / 2) - 1) := by
        have hEq : bitLen (n / 2) = (bitLen (n / 2) - 1) + 1 := by omega
        calc
          2 ^ bitLen (n / 2) = 2 ^ ((bitLen (n / 2) - 1) + 1) := congrArg (2 ^ ·) hEq
          _ = 2 * 2 ^ (bitLen (n / 2) - 1) := by rw [Nat.pow_succ, Nat.mul_comm]
      have hPowHi : 2 ^ (1 + bitLen (n / 2)) = 2 * 2 ^ bitLen (n / 2) := by
        rw [Nat.add_comm, Nat.pow_succ, Nat.mul_comm]
      rw [hPowLo, hPowHi]
      omega

private theorem msb32_spec (mag : Nat) (hPos : 0 < mag) (hLt32 : mag < 2 ^ 32) :
    msb32 mag = bitLen mag - 1 ∧
    2 ^ msb32 mag ≤ mag ∧
    mag < 2 ^ (msb32 mag + 1) ∧
    (mag < i29NormLimit → msb32 mag ≤ 28) := by
  unfold msb32
  rw [← clz32_eq_msb_scan]
  have hToNat : (BitVec.ofNat 32 mag).toNat = mag := by
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hLt32]
  have hBnd := bitLen_bounds_aux 32 mag hPos hLt32
  have hLe32 : bitLen mag ≤ 32 := bitLen_le_of_lt_two_pow 32 mag hLt32
  have hClz : clz32 (BitVec.ofNat 32 mag) = 32 - bitLen mag := by
    unfold clz32; rw [hToNat]
  rw [hClz]
  have hMsbEq : 31 - (32 - bitLen mag) = bitLen mag - 1 := by omega
  rw [hMsbEq]
  have hSucc : (bitLen mag - 1) + 1 = bitLen mag := by omega
  refine ⟨rfl, hBnd.2.1, ?_, ?_⟩
  · rw [hSucc]; exact hBnd.2.2
  · intro h29
    unfold i29NormLimit at h29
    have hLe29 := bitLen_le_of_lt_two_pow 29 mag h29
    omega

private theorem bitLen_mul_two_pow (mag tz : Nat) (hPos : 0 < mag) :
    bitLen (mag * 2 ^ tz) = bitLen mag + tz := by
  induction tz with
  | zero => simp
  | succ tz ih =>
    have hPow : mag * 2 ^ (tz + 1) = (mag * 2 ^ tz) * 2 := by
      rw [Nat.pow_succ, ← Nat.mul_assoc]
    have hProdPos : 0 < mag * 2 ^ tz := Nat.mul_pos hPos (Nat.two_pow_pos tz)
    have hNe0 : (mag * 2 ^ tz) * 2 ≠ 0 := by omega
    rw [hPow]
    conv => lhs; unfold bitLen
    simp only [hNe0, ↓reduceIte, Nat.mul_div_cancel _ (by omega : 0 < 2)]
    rw [ih]
    omega

/-- Invariance of `rneU32Exp2ToIeeeBits` under exact dyadic rescaling `(mag * 2^tz, exp2 - tz)`
    and under `stickyAccI32Canonicalize` for both `BF16` and `FP16`. -/
theorem rneU32Exp2ToIeeeBits_shiftLeft_eq (signBit mag tz : Nat) (exp2 : Int)
    (eBits pBits : Nat) (bias maxNormExp : Int)
    (hPos : 1 ≤ mag) (hScaledLt : mag * 2 ^ tz < 2 ^ 32) (hPBits : pBits ≤ 31) :
    rneU32Exp2ToIeeeBits signBit (mag * 2 ^ tz) (exp2 - (tz : Int)) eBits pBits bias maxNormExp =
      rneU32Exp2ToIeeeBits signBit mag exp2 eBits pBits bias maxNormExp ∧
    (∀ v : StickyAccI32State, v.acc.natAbs < i29NormLimit →
      rneStickyI32ToBf16Bits (stickyAccI32Canonicalize v) = rneStickyI32ToBf16Bits v ∧
      rneStickyI32ToF16Bits (stickyAccI32Canonicalize v) = rneStickyI32ToF16Bits v) := by
  have hCore : ∀ (sb m t : Nat) (e : Int) (eb pb : Nat) (bi mx : Int),
      1 ≤ m → m * 2 ^ t < 2 ^ 32 → pb ≤ 31 →
      rneU32Exp2ToIeeeBits sb (m * 2 ^ t) (e - (t : Int)) eb pb bi mx =
        rneU32Exp2ToIeeeBits sb m e eb pb bi mx := by
    intro sb m t e eb pb bi mx hmPos hmScaledLt hpb
    have hmLt : m < 2 ^ 32 :=
      Nat.lt_of_le_of_lt (Nat.le_mul_of_pos_right m (Nat.two_pow_pos t)) hmScaledLt
    have hmScaledPos : 1 ≤ m * 2 ^ t := Nat.mul_pos hmPos (Nat.two_pow_pos t)
    have hMsb1 := (msb32_spec m hmPos hmLt).1
    have hMsb2 := (msb32_spec (m * 2 ^ t) hmScaledPos hmScaledLt).1
    have hBit1 := (bitLen_bounds_aux 32 m hmPos hmLt).1
    have hMsbShift : msb32 (m * 2 ^ t) = msb32 m + t := by
      rw [hMsb2, hMsb1, bitLen_mul_two_pow m t hmPos]; omega
    unfold rneU32Exp2ToIeeeBits
    have hNe1 : (m != 0) = true := bne_iff_ne.mpr (by omega)
    have hNe2 : (m * 2 ^ t != 0) = true := bne_iff_ne.mpr (by omega)
    have hEqZ1 : (m == 0) = false := beq_false_of_ne (by omega)
    have hEqZ2 : (m * 2 ^ t == 0) = false := beq_false_of_ne (by omega)
    simp only [hNe1, hNe2, hEqZ1, hEqZ2, Bool.false_eq_true, ↓reduceIte, hMsbShift]
    have hEBiasedEq : (e - (t : Int)) + ((msb32 m + t : Nat) : Int) + bi =
        e + (msb32 m : Int) + bi := by omega
    let shrBase : Int :=
      if 1 ≤ e + (msb32 m : Int) + bi then (msb32 m : Int) - (pb : Int)
      else (1 - bi - (pb : Int)) - e
    have hShrEq :
        (if 1 ≤ e + (msb32 m : Int) + bi then
          ((msb32 m + t : Nat) : Int) - (pb : Int)
         else (1 - bi - (pb : Int)) - (e - (t : Int))) = shrBase + (t : Int) := by
      dsimp only [shrBase]
      split <;> omega
    have hShrLo : -31 ≤ shrBase := by
      dsimp only [shrBase]; split <;> omega
    have hQRneEq : rneU32QRne (m * 2 ^ t) (shrBase + (t : Int)) = rneU32QRne m shrBase := by
      by_cases hShr2Le0 : shrBase + (t : Int) ≤ 0
      · have hShr1Le0 : shrBase ≤ 0 := by omega
        unfold rneU32QRne
        have hN1 : ¬ (shrBase ≤ -32) := by omega
        have hN2 : ¬ (shrBase + (t : Int) ≤ -32) := by omega
        simp only [hShr2Le0, hShr1Le0, hN1, hN2, ↓reduceIte]
        by_cases hZero2 : shrBase + (t : Int) = 0
        · by_cases ht0 : t = 0
          · subst ht0; simp
          · have hNeg1 : shrBase < 0 ∧ shrBase > -32 := by omega
            have hNeg2 : ¬ (shrBase + (t : Int) < 0 ∧ shrBase + (t : Int) > -32) := by omega
            have hLsh1 : (-shrBase).toNat = t := by omega
            simp only [hNeg2, hNeg1, and_self, ↓reduceIte, hLsh1, Nat.shiftLeft_eq, Nat.pow_zero,
                       Nat.mul_one]
        · have hNeg2 : shrBase + (t : Int) < 0 ∧ shrBase + (t : Int) > -32 := by omega
          have hNeg1 : shrBase < 0 ∧ shrBase > -32 := by omega
          have hLshEq : t + (-(shrBase + (t : Int))).toNat = (-shrBase).toNat := by omega
          simp only [hNeg2, hNeg1, and_self, ↓reduceIte, Nat.shiftLeft_eq]
          rw [Nat.mul_assoc, ← Nat.pow_add, hLshEq]
      · by_cases hShr1Le0 : shrBase ≤ 0
        · have hShr2Ge1 : 1 ≤ shrBase + (t : Int) := by omega
          have hLHS := rneU32_qRne_eq_rneGridIndex (m * 2 ^ t) (shrBase + (t : Int))
            hmScaledPos hmScaledLt hShr2Ge1
          let lsh : Nat := (-shrBase).toNat
          let s' : Nat := (shrBase + (t : Int)).toNat
          have htSplit : t = lsh + s' := by dsimp only [lsh, s']; omega
          have hs'Pos : 1 ≤ s' := by dsimp only [s']; omega
          have hStepSplit : 2 ^ s' = 2 * 2 ^ (s' - 1) := by
            have hsEq : s' = (s' - 1) + 1 := by omega
            calc
              2 ^ s' = 2 ^ ((s' - 1) + 1) := congrArg (2 ^ ·) hsEq
              _ = 2 * 2 ^ (s' - 1) := by rw [Nat.pow_succ, Nat.mul_comm]
          have hMulRewrite : ((m * 2 ^ t : Nat) : Int) =
              ((m * 2 ^ lsh : Nat) : Int) * (2 * ((2 ^ (s' - 1) : Nat) : Int)) := by
            rw [htSplit, Nat.pow_add, ← Nat.mul_assoc, hStepSplit,
                Int.natCast_mul, Int.natCast_mul]
            rfl
          change _ = _ at hLHS
          rw [hMulRewrite,
              rneGridIndex_multiple_step ((2 ^ (s' - 1) : Nat) : Int)
                ((m * 2 ^ lsh : Nat) : Int) (Int.ofNat_lt.mpr (Nat.two_pow_pos _))] at hLHS
          have hRHS : rneU32QRne m shrBase = m * 2 ^ lsh := by
            unfold rneU32QRne
            have hN1 : ¬ (shrBase ≤ -32) := by omega
            simp only [hShr1Le0, hN1, ↓reduceIte, Nat.shiftLeft_eq]
            by_cases hZ : shrBase = 0
            · have hL0 : lsh = 0 := by dsimp only [lsh]; rw [hZ]; rfl
              rw [hZ, hL0]; simp
            · have hNeg : shrBase < 0 ∧ shrBase > -32 := by omega
              simp only [hNeg, and_self, ↓reduceIte]; rfl
          rw [hRHS]
          exact Int.ofNat.inj hLHS
        · have hShr1Ge1 : 1 ≤ shrBase := by omega
          have hShr2Ge1 : 1 ≤ shrBase + (t : Int) := by omega
          have h1 := rneU32_qRne_eq_rneGridIndex (m * 2 ^ t) (shrBase + (t : Int))
            hmScaledPos hmScaledLt hShr2Ge1
          have h2 := rneU32_qRne_eq_rneGridIndex m shrBase hmPos hmLt hShr1Ge1
          have hSubEq : (shrBase + (t : Int)).toNat - 1 = (shrBase.toNat - 1) + t := by omega
          rw [hSubEq, Nat.pow_add, Int.natCast_mul, Int.natCast_mul,
              rneGridIndex_mul_scale _ _ _ (Int.ofNat_lt.mpr (Nat.two_pow_pos _))
                (Int.ofNat_lt.mpr (Nat.two_pow_pos _))] at h1
          exact Int.ofNat.inj (h1.trans h2.symm)
    rw [hEBiasedEq, hShrEq, hQRneEq]
  refine ⟨hCore signBit mag tz exp2 eBits pBits bias maxNormExp hPos hScaledLt hPBits, ?_⟩
  intro v hVBnd
  by_cases hv0 : v.acc = 0
  · have hb0 : (v.acc == 0) = true := beq_iff_eq.mpr hv0
    unfold stickyAccI32Canonicalize rneStickyI32ToBf16Bits rneStickyI32ToF16Bits stickyAccI32Zero
    simp [hb0]
  · have hb0 : (v.acc == 0) = false := beq_false_of_ne hv0
    let magV : Nat := v.acc.natAbs
    have hMagPos : 1 ≤ magV := Int.natAbs_pos.mpr hv0
    have hMagLt32 : magV < 2 ^ 32 := Nat.lt_trans hVBnd (by decide)
    let tzV : Nat := natCtz 32 magV
    let cMag : Nat := magV / 2 ^ tzV
    have hCtz := natCtz_spec 32 magV
    have hcPos : 1 ≤ cMag := (hCtz.2 hMagPos hMagLt32).2.1
    have hcMulEq : cMag * 2 ^ tzV = magV := hCtz.1
    have hcMulLt : cMag * 2 ^ tzV < 2 ^ 32 := by rw [hcMulEq]; exact hMagLt32
    let cOut : Int := if v.acc < 0 then -(cMag : Int) else (cMag : Int)
    have hcNe0 : cOut ≠ 0 := by
      dsimp only [cOut]; split <;> omega
    have hbc0 : (cOut == 0) = false := beq_false_of_ne hcNe0
    have hcAbs : cOut.natAbs = cMag := by dsimp only [cOut]; split <;> simp
    have hcSign : (cOut < 0) ↔ (v.acc < 0) := by
      dsimp only [cOut]
      by_cases hNeg : v.acc < 0
      · simp only [hNeg, ↓reduceIte, iff_true]; omega
      · simp only [hNeg, ↓reduceIte, iff_false]; omega
    have hSign16Eq : (if cOut < 0 then (0x8000 : Nat) else 0) =
        (if v.acc < 0 then 0x8000 else 0) := by
      by_cases hNeg : v.acc < 0
      · simp [hNeg, hcSign.mpr hNeg]
      · have hNNeg : ¬ (cOut < 0) := fun hc => hNeg (hcSign.mp hc)
        simp [hNeg, hNNeg]
    have hExpSub : (v.exp2 + (tzV : Int)) - (tzV : Int) = v.exp2 := by omega
    have hCanonEq : stickyAccI32Canonicalize v = ⟨cOut, v.exp2 + (tzV : Int)⟩ := by
      unfold stickyAccI32Canonicalize
      simp only [hb0, Bool.false_eq_true, ↓reduceIte]
      rfl
    rw [hCanonEq]
    unfold rneStickyI32ToBf16Bits rneStickyI32ToF16Bits
    dsimp only []
    simp only [hb0, hbc0, Bool.false_eq_true, ↓reduceIte, hcAbs, hSign16Eq]
    have hBf := hCore (if v.acc < 0 then 0x8000 else 0) cMag tzV (v.exp2 + (tzV : Int))
      8 7 127 254 hcPos hcMulLt (by decide)
    have hF16 := hCore (if v.acc < 0 then 0x8000 else 0) cMag tzV (v.exp2 + (tzV : Int))
      5 10 15 30 hcPos hcMulLt (by decide)
    rw [hcMulEq, hExpSub] at hBf hF16
    exact ⟨hBf.symm, hF16.symm⟩

/-- **`29`-Bit Normalized Window Guard-Bit Sufficiency & Zero Double-Rounding (`BF16` & `FP16`):**
    Proves `29 - 8 = 21` (`20` intermediate + `1` sticky LSB; `30 - 8 = 22` pre-renormalize) guard bits
    for `BF16` and `29 - 11 = 18` (`17` intermediate + `1` sticky LSB; `30 - 11 = 19` pre-renormalize)
    guard bits for `FP16`, and proves concrete immunity on the `FP32 -> BF16` double-rounding witness
    `z = 16,973,823` (`129 = 129 != 130` and `0x3F81 = 0x3F81 != 0x3F82`). -/
theorem sticky_acc_i32_guard_bits_and_double_rounding_immunity :
    (29 - 8 = 21 ∧ 21 = 20 + 1 ∧ 30 - 8 = 22 ∧
     29 - 11 = 18 ∧ 18 = 17 + 1 ∧ 30 - 11 = 19) ∧
    (let zWitness : Int := 16973823;
     let fp32Rounded : Int := 2 * rneGridIndex 1 zWitness;
     zWitness.natAbs < i29NormLimit ∧
     (stickyShr 15 zWitness).natAbs < i29NormLimit ∧
     rneGridIndex 2 (stickyShr 15 zWitness) = 129 ∧
     rneGridIndex 65536 zWitness = 129 ∧
     rneGridIndex 65536 fp32Rounded = 130 ∧
     rneGridIndex 2 (stickyShr 15 zWitness) = rneGridIndex 65536 zWitness ∧
     rneGridIndex 2 (stickyShr 15 zWitness) ≠ rneGridIndex 65536 fp32Rounded ∧
     rneStickyI32ToBf16Bits ⟨zWitness, -24⟩ = 0x3F81 ∧
     rneStickyI32ToBf16Bits ⟨stickyShr32 15 zWitness, -9⟩ = 0x3F81 ∧
     roundF32BitsToBf16U16 0x3F818000 = 0x3F82 ∧
     rneStickyI32ToBf16Bits ⟨zWitness, -24⟩ ≠ roundF32BitsToBf16U16 0x3F818000) := by
  decide

/-- **Unconditional `32`-Bit `i32` Non-Overflow & Canonical Closure of `stickyAccI32Merge`:**
    Across ALL normalized states `|a.acc| < 2^29`, `|b.acc| < 2^29` and ALL term lists `xs : List (Int × Int)`
    with `|c| < 2^29` (including arbitrary `top_k` `BF16` or `FP16` route terms of any exponent span):
    1. Every internal aligned operand and sum inside `stickyAccI32Merge` stays strictly inside signed
       `32`-bit `i32` (`|hiAligned| < 2^30`, `|loAligned| < 2^29`, `|sum| < 3 * 2^29 < 2^31`,
       `(bv32OfSigned hiAligned + bv32OfSigned loAligned).toInt = sum`),
    2. `stickyAccI32Merge a b` and `stickyAccI32MergeList xs` satisfy `StickyAccI32Canonical` (`|acc| < 2^29`). -/
theorem stickyAccI32Merge_no_overflow_and_canonical :
    (∀ a b : StickyAccI32State,
      a.acc.natAbs < i29NormLimit → b.acc.natAbs < i29NormLimit →
      StickyAccI32Canonical (stickyAccI32Merge a b) ∧
      (a.acc ≠ 0 → b.acc ≠ 0 →
        let swap : Bool := decide (b.exp2 > a.exp2)
        let hi : StickyAccI32State := if swap then b else a
        let lo : StickyAccI32State := if swap then a else b
        let msbHi : Nat := msb32 hi.acc.natAbs
        let d : Nat := (hi.exp2 - lo.exp2).toNat
        let fits : Bool := decide (d ≤ 28 - msbHi)
        let shHi : Nat := if fits then d else 29 - msbHi
        let loAligned : Int := if fits then lo.acc else stickyShr32 (d - (29 - msbHi)) lo.acc
        let hiAligned : Int := hi.acc * ((2 ^ shHi : Nat) : Int)
        let sum : Int := hiAligned + loAligned
        hiAligned.natAbs < i30WindowLimit ∧
        loAligned.natAbs < i29NormLimit ∧
        sum.natAbs < 2 ^ 31 ∧
        (bv32OfSigned hiAligned + bv32OfSigned loAligned).toInt = sum)) ∧
    (∀ xs : List (Int × Int),
      (∀ t ∈ xs, t.1.natAbs < i29NormLimit) →
      StickyAccI32Canonical (stickyAccI32MergeList xs)) := by
  have hPair : ∀ a b : StickyAccI32State,
      a.acc.natAbs < i29NormLimit → b.acc.natAbs < i29NormLimit →
      StickyAccI32Canonical (stickyAccI32Merge a b) ∧
      (a.acc ≠ 0 → b.acc ≠ 0 →
        let swap : Bool := decide (b.exp2 > a.exp2)
        let hi : StickyAccI32State := if swap then b else a
        let lo : StickyAccI32State := if swap then a else b
        let msbHi : Nat := msb32 hi.acc.natAbs
        let d : Nat := (hi.exp2 - lo.exp2).toNat
        let fits : Bool := decide (d ≤ 28 - msbHi)
        let shHi : Nat := if fits then d else 29 - msbHi
        let loAligned : Int := if fits then lo.acc else stickyShr32 (d - (29 - msbHi)) lo.acc
        let hiAligned : Int := hi.acc * ((2 ^ shHi : Nat) : Int)
        let sum : Int := hiAligned + loAligned
        hiAligned.natAbs < i30WindowLimit ∧
        loAligned.natAbs < i29NormLimit ∧
        sum.natAbs < 2 ^ 31 ∧
        (bv32OfSigned hiAligned + bv32OfSigned loAligned).toInt = sum) := by
    intro a b ha hb
    by_cases ha0 : a.acc = 0
    · have hba0 : (a.acc == 0) = true := beq_iff_eq.mpr ha0
      unfold stickyAccI32Merge
      simp only [hba0, ↓reduceIte]
      exact ⟨(stickyAccI32Canonicalize_spec b hb).1, fun hNe => False.elim (hNe ha0)⟩
    · have hba0 : (a.acc == 0) = false := beq_false_of_ne ha0
      by_cases hb0 : b.acc = 0
      · have hbb0 : (b.acc == 0) = true := beq_iff_eq.mpr hb0
        unfold stickyAccI32Merge
        simp only [hba0, hbb0, Bool.false_eq_true, ↓reduceIte]
        exact ⟨(stickyAccI32Canonicalize_spec a ha).1, fun _ hNe => False.elim (hNe hb0)⟩
      · have hbb0 : (b.acc == 0) = false := beq_false_of_ne hb0
        let swap : Bool := decide (b.exp2 > a.exp2)
        let hi : StickyAccI32State := if swap then b else a
        let lo : StickyAccI32State := if swap then a else b
        have hHiNe : hi.acc ≠ 0 := by dsimp only [hi]; cases swap <;> assumption
        have hHiLt29 : hi.acc.natAbs < i29NormLimit := by dsimp only [hi]; cases swap <;> assumption
        have hLoLt29 : lo.acc.natAbs < i29NormLimit := by dsimp only [lo]; cases swap <;> assumption
        have hHiPos : 0 < hi.acc.natAbs := Int.natAbs_pos.mpr hHiNe
        have hHiLt32 : hi.acc.natAbs < 2 ^ 32 := Nat.lt_trans hHiLt29 (by decide)
        have hLoLt32 : lo.acc.natAbs < 2 ^ 32 := Nat.lt_trans hLoLt29 (by decide)
        have hMsb := msb32_spec hi.acc.natAbs hHiPos hHiLt32
        have hMsbLe28 : msb32 hi.acc.natAbs ≤ 28 := hMsb.2.2.2 hHiLt29
        let msbHi : Nat := msb32 hi.acc.natAbs
        let d : Nat := (hi.exp2 - lo.exp2).toNat
        let fits : Bool := decide (d ≤ 28 - msbHi)
        let shHi : Nat := if fits then d else 29 - msbHi
        let eOut : Int := if fits then lo.exp2 else hi.exp2 - ((29 - msbHi : Nat) : Int)
        let loAligned : Int := if fits then lo.acc else stickyShr32 (d - (29 - msbHi)) lo.acc
        let hiAligned : Int := hi.acc * ((2 ^ shHi : Nat) : Int)
        let sum : Int := hiAligned + loAligned
        have hHiAlLt30 : hiAligned.natAbs < i30WindowLimit := by
          dsimp only [hiAligned]
          rw [Int.natAbs_mul, Int.natAbs_natCast]
          unfold i30WindowLimit
          have hBoundHi : hi.acc.natAbs < 2 ^ (msbHi + 1) := hMsb.2.2.1
          have hShLe : (msbHi + 1) + shHi ≤ 30 := by
            dsimp only [shHi, fits]
            by_cases hd : d ≤ 28 - msbHi <;> simp [hd] <;> omega
          have hMulLt : hi.acc.natAbs * 2 ^ shHi < 2 ^ ((msbHi + 1) + shHi) := by
            rw [Nat.pow_add]
            exact Nat.mul_lt_mul_of_pos_right hBoundHi (Nat.two_pow_pos shHi)
          exact Nat.lt_of_lt_of_le hMulLt (Nat.pow_le_pow_right (by omega) hShLe)
        have hLoAlLt29 : loAligned.natAbs < i29NormLimit := by
          dsimp only [loAligned]
          by_cases hf : fits = true
          · simp only [hf, ↓reduceIte]; exact hLoLt29
          · simp only [hf, Bool.false_eq_true, ↓reduceIte]
            rw [stickyShr32_eq_stickyShr _ lo.acc hLoLt32]
            unfold i29NormLimit at hLoLt29 ⊢
            have hWiden : lo.acc.natAbs < 2 ^ (29 + (d - (29 - msbHi))) :=
              Nat.lt_of_lt_of_le hLoLt29 (Nat.pow_le_pow_right (by omega) (by omega))
            exact stickyShr_window_bound 29 (d - (29 - msbHi)) (by omega) lo.acc hWiden
        have hSumLt31 : sum.natAbs < 2 ^ 31 := by
          dsimp only [sum]
          have hTri := Int.natAbs_add_le hiAligned loAligned
          unfold i30WindowLimit at hHiAlLt30
          unfold i29NormLimit at hLoAlLt29
          have hPow29 : (2 ^ 29 : Nat) = 536870912 := rfl
          have hPow30 : (2 ^ 30 : Nat) = 1073741824 := rfl
          have hPow31 : (2 ^ 31 : Nat) = 2147483648 := rfl
          omega
        have hSumLt32 : sum.natAbs < 2 ^ 32 := Nat.lt_trans hSumLt31 (by decide)
        have hBvSum : (bv32OfSigned hiAligned + bv32OfSigned loAligned).toInt = sum := by
          rw [← bv32OfSigned_add]
          change (bv32OfSigned sum).toInt = sum
          have hPow31 : (2 ^ 31 : Nat) = 2147483648 := rfl
          exact bv32OfSigned_toInt_exact sum (by omega) (by omega)
        have hMergeCanon : StickyAccI32Canonical (stickyAccI32Merge a b) := by
          unfold stickyAccI32Merge
          simp only [hba0, hbb0, Bool.false_eq_true, ↓reduceIte]
          change StickyAccI32Canonical (if sum == 0 then stickyAccI32Zero else _)
          by_cases hSum0 : sum = 0
          · have hbs0 : (sum == 0) = true := beq_iff_eq.mpr hSum0
            simp only [hbs0, ↓reduceIte]
            exact ⟨by decide, fun _ => rfl, fun hNe => False.elim (hNe rfl)⟩
          · have hbs0 : (sum == 0) = false := beq_false_of_ne hSum0
            simp only [hbs0, Bool.false_eq_true, ↓reduceIte]
            let shrOvf : Nat :=
              if 2 ^ 30 ≤ sum.natAbs then 2
              else if 2 ^ 29 ≤ sum.natAbs then 1
              else 0
            have hNormLt29 : (stickyShr32 shrOvf sum).natAbs < i29NormLimit := by
              rw [stickyShr32_eq_stickyShr shrOvf sum hSumLt32]
              unfold i29NormLimit
              dsimp only [shrOvf]
              by_cases h30 : 2 ^ 30 ≤ sum.natAbs
              · simp only [h30, ↓reduceIte]
                exact stickyShr_window_bound 29 2 (by omega) sum hSumLt31
              · simp only [h30, ↓reduceIte]
                by_cases h29 : 2 ^ 29 ≤ sum.natAbs
                · simp only [h29, ↓reduceIte]
                  exact stickyShr_window_bound 29 1 (by omega) sum (Nat.lt_of_not_le h30)
                · simp only [h29, ↓reduceIte]
                  have hZ0 : stickyShr 0 sum = sum := by
                    unfold stickyShr
                    change (if sum % 1 == 0 then sum / 1 else _) = sum
                    rw [Int.emod_one, Int.ediv_one]
                    rfl
                  rw [hZ0]
                  exact Nat.lt_of_not_le h29
            exact (stickyAccI32Canonicalize_spec _ hNormLt29).1
        exact ⟨hMergeCanon, fun _ _ => ⟨hHiAlLt30, hLoAlLt29, hSumLt31, hBvSum⟩⟩
  refine ⟨hPair, ?_⟩
  intro xs hXs
  unfold stickyAccI32MergeList
  have hAux : ∀ (ys : List (Int × Int)) (acc : StickyAccI32State),
      StickyAccI32Canonical acc →
      (∀ t ∈ ys, t.1.natAbs < i29NormLimit) →
      StickyAccI32Canonical (ys.foldl (fun s t => stickyAccI32Merge s (stickyAccI32OfPair t)) acc) := by
    intro ys
    induction ys with
    | nil => intro acc hAcc _; exact hAcc
    | cons hd tl ih =>
      intro acc hAcc hYs
      have hHd := hYs hd (List.mem_cons.mpr (Or.inl rfl))
      have hLeaf := (stickyAccI32Canonicalize_spec ⟨hd.1, hd.2⟩ hHd).1
      have hNext := (hPair acc (stickyAccI32OfPair hd) hAcc.1 hLeaf.1).1
      exact ih _ hNext (fun t ht => hYs t (List.mem_cons_of_mem hd ht))
  exact hAux xs stickyAccI32Zero ⟨by decide, fun _ => rfl, fun hNe => False.elim (hNe rfl)⟩ hXs

private theorem stickyAccI32Merge_dyadic_exact (a b : StickyAccI32State) (eBase : Int)
    (ha : a.acc.natAbs < i29NormLimit) (hb : b.acc.natAbs < i29NormLimit)
    (hBa : a.acc ≠ 0 → eBase ≤ a.exp2) (hBb : b.acc ≠ 0 → eBase ≤ b.exp2)
    (hValA : (dyadicValAt eBase a).natAbs < i29NormLimit)
    (hValB : (dyadicValAt eBase b).natAbs < i29NormLimit)
    (hValSum : (dyadicValAt eBase a + dyadicValAt eBase b).natAbs < i29NormLimit) :
    let res := stickyAccI32Merge a b
    StickyAccI32Canonical res ∧
    (res.acc ≠ 0 → eBase ≤ res.exp2) ∧
    dyadicValAt eBase res = dyadicValAt eBase a + dyadicValAt eBase b := by
  dsimp only []
  by_cases ha0 : a.acc = 0
  · have hba0 : (a.acc == 0) = true := beq_iff_eq.mpr ha0
    have hValA0 : dyadicValAt eBase a = 0 := by unfold dyadicValAt; simp [hba0]
    unfold stickyAccI32Merge
    simp only [hba0, ↓reduceIte]
    have hSpec := stickyAccI32Canonicalize_spec b hb
    have hPres := hSpec.2.2.2 eBase hBb
    rw [hValA0, Int.zero_add]
    exact ⟨hSpec.1, hPres.1, hPres.2⟩
  · have hba0 : (a.acc == 0) = false := beq_false_of_ne ha0
    by_cases hb0 : b.acc = 0
    · have hbb0 : (b.acc == 0) = true := beq_iff_eq.mpr hb0
      have hValB0 : dyadicValAt eBase b = 0 := by unfold dyadicValAt; simp [hbb0]
      unfold stickyAccI32Merge
      simp only [hba0, hbb0, Bool.false_eq_true, ↓reduceIte]
      have hSpec := stickyAccI32Canonicalize_spec a ha
      have hPres := hSpec.2.2.2 eBase hBa
      rw [hValB0, Int.add_zero]
      exact ⟨hSpec.1, hPres.1, hPres.2⟩
    · have hbb0 : (b.acc == 0) = false := beq_false_of_ne hb0
      let swap : Bool := decide (b.exp2 > a.exp2)
      let hi : StickyAccI32State := if swap then b else a
      let lo : StickyAccI32State := if swap then a else b
      have hHiNe : hi.acc ≠ 0 := by dsimp only [hi]; cases swap <;> assumption
      have hLoNe : lo.acc ≠ 0 := by dsimp only [lo]; cases swap <;> assumption
      have hbHi0 : (hi.acc == 0) = false := beq_false_of_ne hHiNe
      have hbLo0 : (lo.acc == 0) = false := beq_false_of_ne hLoNe
      have hHiLt29 : hi.acc.natAbs < i29NormLimit := by dsimp only [hi]; cases swap <;> assumption
      have hLoBase : eBase ≤ lo.exp2 := by
        dsimp only [lo]; cases swap
        · exact hBb hb0
        · exact hBa ha0
      have hLoLeHi : lo.exp2 ≤ hi.exp2 := by
        dsimp only [hi, lo, swap]
        by_cases hGt : b.exp2 > a.exp2 <;> simp [hGt] <;> omega
      have hValHiLt : (dyadicValAt eBase hi).natAbs < i29NormLimit := by
        dsimp only [hi]; cases swap <;> assumption
      have hSumComm : dyadicValAt eBase hi + dyadicValAt eBase lo =
          dyadicValAt eBase a + dyadicValAt eBase b := by
        dsimp only [hi, lo]; cases swap
        · rfl
        · exact Int.add_comm _ _
      let d : Nat := (hi.exp2 - lo.exp2).toNat
      let kLo : Nat := (lo.exp2 - eBase).toNat
      have hkHi : (hi.exp2 - eBase).toNat = d + kLo := by dsimp only [d, kLo]; omega
      have hMsb := msb32_spec hi.acc.natAbs (Int.natAbs_pos.mpr hHiNe)
        (Nat.lt_trans hHiLt29 (by decide))
      let msbHi : Nat := msb32 hi.acc.natAbs
      have hMsbLe28 : msbHi ≤ 28 := hMsb.2.2.2 hHiLt29
      have hFitsProp : d ≤ 28 - msbHi := by
        unfold dyadicValAt at hValHiLt
        simp only [hbHi0, Bool.false_eq_true, ↓reduceIte, hkHi,
                   Int.natAbs_mul, Int.natAbs_natCast] at hValHiLt
        unfold i29NormLimit at hValHiLt
        have hPowLe1 : 2 ^ msbHi * 2 ^ d ≤ hi.acc.natAbs * 2 ^ d :=
          Nat.mul_le_mul_right (2 ^ d) hMsb.2.1
        have hPowLe2 : hi.acc.natAbs * 2 ^ d ≤ hi.acc.natAbs * 2 ^ (d + kLo) := by
          rw [Nat.pow_add, ← Nat.mul_assoc]
          exact Nat.le_mul_of_pos_right _ (Nat.two_pow_pos kLo)
        have hPowLt29 : 2 ^ (msbHi + d) < 2 ^ 29 := by
          rw [Nat.pow_add]
          exact Nat.lt_of_le_of_lt (Nat.le_trans hPowLe1 hPowLe2) hValHiLt
        by_cases hdOk : d ≤ 28 - msbHi
        · exact hdOk
        · exfalso
          have hGe29 : 29 ≤ msbHi + d := by omega
          have hGePow : 2 ^ 29 ≤ 2 ^ (msbHi + d) := Nat.pow_le_pow_right (by omega) hGe29
          omega
      have hFits : decide (d ≤ 28 - msbHi) = true := decide_eq_true hFitsProp
      let sum : Int := hi.acc * ((2 ^ d : Nat) : Int) + lo.acc
      have hSumScaled : sum * ((2 ^ kLo : Nat) : Int) =
          dyadicValAt eBase a + dyadicValAt eBase b := by
        rw [← hSumComm]
        unfold dyadicValAt
        simp only [hbHi0, hbLo0, Bool.false_eq_true, ↓reduceIte, hkHi]
        dsimp only [sum]
        rw [Int.add_mul, Int.mul_assoc, ← Int.natCast_mul, ← Nat.pow_add]
      have hSumLt29 : sum.natAbs < i29NormLimit := by
        have hAbsEq : sum.natAbs * 2 ^ kLo = (dyadicValAt eBase a + dyadicValAt eBase b).natAbs := by
          rw [← hSumScaled, Int.natAbs_mul, Int.natAbs_natCast]
        have hLe : sum.natAbs ≤ sum.natAbs * 2 ^ kLo :=
          Nat.le_mul_of_pos_right _ (Nat.two_pow_pos kLo)
        exact Nat.lt_of_le_of_lt hLe (by rw [hAbsEq]; exact hValSum)
      have hMergeEq : stickyAccI32Merge a b =
          (if sum == 0 then stickyAccI32Zero
           else
             let shrOvf : Nat :=
               if 2 ^ 30 ≤ sum.natAbs then 2
               else if 2 ^ 29 ≤ sum.natAbs then 1
               else 0
             stickyAccI32Canonicalize ⟨stickyShr32 shrOvf sum, lo.exp2 + (shrOvf : Int)⟩) := by
        unfold stickyAccI32Merge
        simp only [hba0, hbb0, Bool.false_eq_true, ↓reduceIte]
        change (let fits : Bool := decide (d ≤ 28 - msbHi)
                let shHi : Nat := if fits then d else 29 - msbHi
                let eOut : Int := if fits then lo.exp2 else hi.exp2 - ((29 - msbHi : Nat) : Int)
                let loAligned : Int := if fits then lo.acc else stickyShr32 (d - (29 - msbHi)) lo.acc
                let hiAligned : Int := hi.acc * ((2 ^ shHi : Nat) : Int)
                let s0 : Int := hiAligned + loAligned
                if s0 == 0 then stickyAccI32Zero
                else
                  let shrOvf : Nat := if 2 ^ 30 ≤ s0.natAbs then 2 else if 2 ^ 29 ≤ s0.natAbs then 1 else 0
                  stickyAccI32Canonicalize ⟨stickyShr32 shrOvf s0, eOut + (shrOvf : Int)⟩) = _
        simp only [hFits, ↓reduceIte]
        rfl
      rw [hMergeEq]
      by_cases hSum0 : sum = 0
      · have hbs0 : (sum == 0) = true := beq_iff_eq.mpr hSum0
        simp only [hbs0, ↓reduceIte]
        have hRhs0 : dyadicValAt eBase a + dyadicValAt eBase b = 0 := by
          rw [← hSumScaled, hSum0, Int.zero_mul]
        rw [hRhs0]
        exact ⟨⟨by decide, fun _ => rfl, fun hNe => False.elim (hNe rfl)⟩,
               fun hNe => False.elim (hNe rfl),
               by unfold dyadicValAt stickyAccI32Zero; simp⟩
      · have hbs0 : (sum == 0) = false := beq_false_of_ne hSum0
        unfold i29NormLimit at hSumLt29
        have hNot30 : ¬ (2 ^ 30 ≤ sum.natAbs) := by omega
        have hNot29 : ¬ (2 ^ 29 ≤ sum.natAbs) := by omega
        simp only [hbs0, Bool.false_eq_true, hNot30, hNot29, ↓reduceIte,
                   Int.natCast_zero, Int.add_zero]
        have hShr0 : stickyShr32 0 sum = sum := by simp [stickyShr32]
        rw [hShr0]
        have hSpec := stickyAccI32Canonicalize_spec ⟨sum, lo.exp2⟩ hSumLt29
        have hPres := hSpec.2.2.2 eBase (fun _ => hLoBase)
        refine ⟨hSpec.1, hPres.1, ?_⟩
        rw [hPres.2]
        unfold dyadicValAt
        simp only [hbs0, Bool.false_eq_true, ↓reduceIte]
        exact hSumScaled

private theorem evalStickyMergeTree_dyadic_exact (eBase : Int) (t : StickyMergeTree)
    (hValid : TreeLeavesValidAt eBase t)
    (hAbsBnd : treeDyadicAbsSumAt eBase t < i29NormLimit) :
    let res := evalStickyMergeTree t
    StickyAccI32Canonical res ∧
    (res.acc ≠ 0 → eBase ≤ res.exp2) ∧
    dyadicValAt eBase res = treeDyadicSumAt eBase t ∧
    (treeDyadicSumAt eBase t).natAbs ≤ treeDyadicAbsSumAt eBase t := by
  induction t with
  | empty =>
    refine ⟨⟨by decide, fun _ => rfl, fun hNe => False.elim (hNe rfl)⟩,
            fun hNe => False.elim (hNe rfl), ?_,
            by simp [treeDyadicSumAt, treeDyadicAbsSumAt]⟩
    unfold evalStickyMergeTree treeDyadicSumAt dyadicValAt stickyAccI32Zero
    simp
  | leaf c e =>
    rcases hValid with ⟨hcLt, hcBase⟩
    dsimp only [evalStickyMergeTree, stickyAccI32OfPair]
    have hSpec := stickyAccI32Canonicalize_spec ⟨c, e⟩ hcLt
    have hPres := hSpec.2.2.2 eBase hcBase
    refine ⟨hSpec.1, hPres.1, ?_, ?_⟩
    · rw [hPres.2]
      unfold dyadicValAt treeDyadicSumAt
      rfl
    · unfold treeDyadicSumAt treeDyadicAbsSumAt
      by_cases hc0 : c = 0
      · subst hc0; simp
      · have hbc0 : (c == 0) = false := beq_false_of_ne hc0
        simp only [hbc0, Bool.false_eq_true, ↓reduceIte, Int.natAbs_mul, Int.natAbs_natCast]
        exact Nat.le_refl _
  | node l r ihl ihr =>
    rcases hValid with ⟨hVL, hVR⟩
    unfold treeDyadicAbsSumAt at hAbsBnd
    have hAbsL : treeDyadicAbsSumAt eBase l < i29NormLimit := by omega
    have hAbsR : treeDyadicAbsSumAt eBase r < i29NormLimit := by omega
    have hL := ihl hVL hAbsL
    have hR := ihr hVR hAbsR
    dsimp only [] at hL hR ⊢
    have hValLLt : (dyadicValAt eBase (evalStickyMergeTree l)).natAbs < i29NormLimit := by
      rw [hL.2.2.1]; exact Nat.lt_of_le_of_lt hL.2.2.2 hAbsL
    have hValRLt : (dyadicValAt eBase (evalStickyMergeTree r)).natAbs < i29NormLimit := by
      rw [hR.2.2.1]; exact Nat.lt_of_le_of_lt hR.2.2.2 hAbsR
    have hSumAbsLe : (treeDyadicSumAt eBase l + treeDyadicSumAt eBase r).natAbs ≤
        treeDyadicAbsSumAt eBase l + treeDyadicAbsSumAt eBase r := by
      have hTri := Int.natAbs_add_le (treeDyadicSumAt eBase l) (treeDyadicSumAt eBase r)
      have h1 := hL.2.2.2
      have h2 := hR.2.2.2
      omega
    have hValSumLt : (dyadicValAt eBase (evalStickyMergeTree l) +
        dyadicValAt eBase (evalStickyMergeTree r)).natAbs < i29NormLimit := by
      rw [hL.2.2.1, hR.2.2.1]
      exact Nat.lt_of_le_of_lt hSumAbsLe hAbsBnd
    have hM := stickyAccI32Merge_dyadic_exact (evalStickyMergeTree l) (evalStickyMergeTree r)
      eBase hL.1.1 hR.1.1 hL.2.1 hR.2.1 hValLLt hValRLt hValSumLt
    dsimp only [evalStickyMergeTree, treeDyadicSumAt, treeDyadicAbsSumAt]
    rw [hL.2.2.1, hR.2.2.1] at hM
    exact ⟨hM.1, hM.2.1, hM.2.2, hSumAbsLe⟩

private theorem listToLeftStickyTree_equiv (eBase : Int) (xs : List (Int × Int)) :
    evalStickyMergeTree (listToLeftStickyTree xs) = stickyAccI32MergeList xs ∧
    treeDyadicSumAt eBase (listToLeftStickyTree xs) = dyadicListSumAt eBase xs ∧
    treeDyadicAbsSumAt eBase (listToLeftStickyTree xs) = dyadicListAbsSumAt eBase xs ∧
    ((∀ t ∈ xs, t.1.natAbs < i29NormLimit ∧ (t.1 ≠ 0 → eBase ≤ t.2)) →
      TreeLeavesValidAt eBase (listToLeftStickyTree xs)) := by
  unfold listToLeftStickyTree stickyAccI32MergeList
  have hAux : ∀ (ys : List (Int × Int)) (tr : StickyMergeTree),
      evalStickyMergeTree (ys.foldl (fun t x => .node t (.leaf x.1 x.2)) tr) =
        ys.foldl (fun acc x => stickyAccI32Merge acc (stickyAccI32OfPair x)) (evalStickyMergeTree tr) ∧
      treeDyadicSumAt eBase (ys.foldl (fun t x => .node t (.leaf x.1 x.2)) tr) =
        treeDyadicSumAt eBase tr + dyadicListSumAt eBase ys ∧
      treeDyadicAbsSumAt eBase (ys.foldl (fun t x => .node t (.leaf x.1 x.2)) tr) =
        treeDyadicAbsSumAt eBase tr + dyadicListAbsSumAt eBase ys ∧
      (TreeLeavesValidAt eBase tr →
        (∀ t ∈ ys, t.1.natAbs < i29NormLimit ∧ (t.1 ≠ 0 → eBase ≤ t.2)) →
        TreeLeavesValidAt eBase (ys.foldl (fun t x => .node t (.leaf x.1 x.2)) tr)) := by
    intro ys
    induction ys with
    | nil =>
      intro tr
      simp [dyadicListSumAt, dyadicListAbsSumAt]
    | cons hd tl ih =>
      intro tr
      rcases hd with ⟨c, e⟩
      simp only [List.foldl_cons, dyadicListSumAt, dyadicListAbsSumAt]
      have hSub := ih (.node tr (.leaf c e))
      refine ⟨hSub.1, ?_, ?_, ?_⟩
      · rw [hSub.2.1]
        have hNode : treeDyadicSumAt eBase (.node tr (.leaf c e)) =
            treeDyadicSumAt eBase tr +
              (if c == 0 then 0 else c * ((2 ^ (e - eBase).toNat : Nat) : Int)) := rfl
        rw [hNode]; omega
      · rw [hSub.2.2.1]
        have hNode : treeDyadicAbsSumAt eBase (.node tr (.leaf c e)) =
            treeDyadicAbsSumAt eBase tr +
              (if c == 0 then 0 else c.natAbs * 2 ^ (e - eBase).toNat) := rfl
        rw [hNode]; omega
      · intro hTr hAll
        apply hSub.2.2.2
        · exact ⟨hTr, hAll (c, e) (List.mem_cons.mpr (Or.inl rfl))⟩
        · intro t ht; exact hAll t (List.mem_cons_of_mem (c, e) ht)
  have h0 := hAux xs .empty
  refine ⟨h0.1, ?_, ?_, fun hAll => h0.2.2.2 trivial hAll⟩
  · rw [h0.2.1]; simp [treeDyadicSumAt]
  · rw [h0.2.2.1]; simp [treeDyadicAbsSumAt]

/-- **Order-Independent Dyadic Equivalence of `stickyAccI32Merge` (`stickyAccI32Merge_dyadic_order_independent`):**
    1. Across ANY two binary reduction trees `t1, t2 : StickyMergeTree` (arbitrary permutations,
       `foldl`/`foldr`, Wave32 trees, or `Split-K` merges) with `treeDyadicAbsSumAt eBase < 2^29`
       and equal exact sum `treeDyadicSumAt eBase t1 = treeDyadicSumAt eBase t2`, `evalStickyMergeTree t1`
       and `evalStickyMergeTree t2` perform zero sticky truncation and produce the **exact same**
       `StickyAccI32State` AND identical `BF16` / `FP16` RNE bit patterns,
    2. Specifically, any two lists `xs1, xs2 : List (Int × Int)` with equal `dyadicListSumAt eBase`
       and `dyadicListAbsSumAt eBase < 2^29` satisfy `stickyAccI32MergeList xs1 = stickyAccI32MergeList xs2`,
       including `top_k <= 8` `BF16` route terms spanning `<= 18` octaves (`8 * 255 * 2^18 < 2^29`) and
       `top_k <= 8` `FP16` route terms spanning `<= 15` octaves (`8 * 2047 * 2^15 < 2^29`). -/
theorem stickyAccI32Merge_dyadic_order_independent :
    (∀ (eBase : Int) (t1 t2 : StickyMergeTree),
      TreeLeavesValidAt eBase t1 → TreeLeavesValidAt eBase t2 →
      treeDyadicAbsSumAt eBase t1 < i29NormLimit →
      treeDyadicAbsSumAt eBase t2 < i29NormLimit →
      treeDyadicSumAt eBase t1 = treeDyadicSumAt eBase t2 →
      dyadicValAt eBase (evalStickyMergeTree t1) = treeDyadicSumAt eBase t1 ∧
      evalStickyMergeTree t1 = evalStickyMergeTree t2 ∧
      rneStickyI32ToBf16Bits (evalStickyMergeTree t1) =
        rneStickyI32ToBf16Bits (evalStickyMergeTree t2) ∧
      rneStickyI32ToF16Bits (evalStickyMergeTree t1) =
        rneStickyI32ToF16Bits (evalStickyMergeTree t2)) ∧
    (∀ (eBase : Int) (xs1 xs2 : List (Int × Int)),
      (∀ t ∈ xs1, t.1.natAbs < i29NormLimit ∧ (t.1 ≠ 0 → eBase ≤ t.2)) →
      (∀ t ∈ xs2, t.1.natAbs < i29NormLimit ∧ (t.1 ≠ 0 → eBase ≤ t.2)) →
      dyadicListAbsSumAt eBase xs1 < i29NormLimit →
      dyadicListAbsSumAt eBase xs2 < i29NormLimit →
      dyadicListSumAt eBase xs1 = dyadicListSumAt eBase xs2 →
      stickyAccI32MergeList xs1 = stickyAccI32MergeList xs2 ∧
      rneStickyI32ToBf16Bits (stickyAccI32MergeList xs1) =
        rneStickyI32ToBf16Bits (stickyAccI32MergeList xs2) ∧
      rneStickyI32ToF16Bits (stickyAccI32MergeList xs1) =
        rneStickyI32ToF16Bits (stickyAccI32MergeList xs2)) ∧
    (8 * 255 * 2 ^ 18 < i29NormLimit ∧ 8 * 2047 * 2 ^ 15 < i29NormLimit) := by
  have hTree : ∀ (eBase : Int) (t1 t2 : StickyMergeTree),
      TreeLeavesValidAt eBase t1 → TreeLeavesValidAt eBase t2 →
      treeDyadicAbsSumAt eBase t1 < i29NormLimit →
      treeDyadicAbsSumAt eBase t2 < i29NormLimit →
      treeDyadicSumAt eBase t1 = treeDyadicSumAt eBase t2 →
      dyadicValAt eBase (evalStickyMergeTree t1) = treeDyadicSumAt eBase t1 ∧
      evalStickyMergeTree t1 = evalStickyMergeTree t2 ∧
      rneStickyI32ToBf16Bits (evalStickyMergeTree t1) =
        rneStickyI32ToBf16Bits (evalStickyMergeTree t2) ∧
      rneStickyI32ToF16Bits (evalStickyMergeTree t1) =
        rneStickyI32ToF16Bits (evalStickyMergeTree t2) := by
    intro eBase t1 t2 hV1 hV2 hA1 hA2 hSumEq
    have hE1 := evalStickyMergeTree_dyadic_exact eBase t1 hV1 hA1
    have hE2 := evalStickyMergeTree_dyadic_exact eBase t2 hV2 hA2
    have hStEq : evalStickyMergeTree t1 = evalStickyMergeTree t2 :=
      stickyAccI32Canonical_unique _ _ eBase hE1.1 hE2.1 hE1.2.1 hE2.2.1
        (hE1.2.2.1.trans (hSumEq.trans hE2.2.2.1.symm))
    exact ⟨hE1.2.2.1, hStEq, congrArg rneStickyI32ToBf16Bits hStEq,
           congrArg rneStickyI32ToF16Bits hStEq⟩
  refine ⟨hTree, ?_, by decide⟩
  intro eBase xs1 xs2 hV1 hV2 hA1 hA2 hSumEq
  have hEq1 := listToLeftStickyTree_equiv eBase xs1
  have hEq2 := listToLeftStickyTree_equiv eBase xs2
  have hT := hTree eBase (listToLeftStickyTree xs1) (listToLeftStickyTree xs2)
    (hEq1.2.2.2 hV1) (hEq2.2.2.2 hV2)
    (by rw [hEq1.2.2.1]; exact hA1)
    (by rw [hEq2.2.2.1]; exact hA2)
    (by rw [hEq1.2.1, hEq2.2.1]; exact hSumEq)
  rw [hEq1.1, hEq2.1] at hT
  exact ⟨hT.2.1, hT.2.2.1, hT.2.2.2⟩

/-- **Exact `BF16` (`sig8`) & `FP16` (`sig11`) Unpacking into `StickyAccI32` & Single-Step RNE Round-Trip:**
    1. Every finite `16`-bit `BF16` word unpacks with `|sig8| in 2^7..2^8-1` (`128..255 < 2^29`) on normals
       and `< 2^7 < 2^29` on subnormals, canonicalizes into `StickyAccI32Canonical`, and round-trips
       bit-exactly through `rneStickyI32ToBf16Bits` (`±0.0 -> +0.0`),
    2. Every finite `16`-bit `FP16` word unpacks with `|sig11| in 2^10..2^11-1` (`1024..2047 < 2^29`) on normals
       and `< 2^10 < 2^29` on subnormals, canonicalizes into `StickyAccI32Canonical`, and round-trips
       bit-exactly through `rneStickyI32ToF16Bits` (`±0.0 -> +0.0`),
    3. Every `OLMoE` `bf16WeightedRouteTerm ops r` unpacks into `StickyAccI32Canonical` (`< 2^29`), with
       `rneStickyI32ToBf16Bits` outputting `< 65536` across all `StickyAccI32State`. -/
theorem unpackBf16AndF16ToStickyI32_exact :
    (∀ h : Nat, h < 65536 → (h &&& 0x7FFF) < 0x7F80 →
      let rawSt := unpackBf16U16RawToStickyI32 h
      let st := unpackBf16U16ToStickyI32 h
      rawSt.acc.natAbs < 2 ^ 8 ∧
      rawSt.acc.natAbs < i29NormLimit ∧
      (1 ≤ ((h &&& 0x7FFF) >>> 7) → 2 ^ 7 ≤ rawSt.acc.natAbs ∧ rawSt.acc.natAbs ≤ 2 ^ 8 - 1) ∧
      StickyAccI32Canonical st ∧
      rneStickyI32ToBf16Bits st = (if (h &&& 0x7FFF) == 0 then 0 else h)) ∧
    (∀ h : Nat, h < 65536 → (h &&& 0x7FFF) < 0x7C00 →
      let rawSt := unpackF16U16RawToStickyI32 h
      let st := unpackF16U16ToStickyI32 h
      rawSt.acc.natAbs < 2 ^ 11 ∧
      rawSt.acc.natAbs < i29NormLimit ∧
      (1 ≤ ((h &&& 0x7FFF) >>> 10) → 2 ^ 10 ≤ rawSt.acc.natAbs ∧ rawSt.acc.natAbs ≤ 2 ^ 11 - 1) ∧
      StickyAccI32Canonical st ∧
      rneStickyI32ToF16Bits st = (if (h &&& 0x7FFF) == 0 then 0 else h)) ∧
    (∀ (ops : OlmoeFp32Ops) (r : OlmoeRouteEntry) (a : StickyAccI32State),
      StickyAccI32Canonical (unpackBf16F32BitsToStickyI32 (bf16WeightedRouteTerm ops r)) ∧
      rneStickyI32ToBf16Bits a < 65536 ∧
      rneStickyI32ToF16Bits a < 65536) := by
  refine ⟨?_, ?_, ?_⟩
  · intro h hhLt hFin
    dsimp only []
    let mag15 : Nat := h &&& 0x7FFF
    have hMask15 : (0x7FFF : Nat) = 2 ^ 15 - 1 := rfl
    have hMagMod : mag15 = h % 2 ^ 15 := by dsimp only [mag15]; rw [hMask15, Nat.and_two_pow_sub_one_eq_mod]
    have hMagLt15 : mag15 < 2 ^ 15 := Nat.lt_trans hFin (by decide)
    let sign : Nat := (h >>> 15) &&& 1
    have hSignDiv : sign = h / 2 ^ 15 := by
      dsimp only [sign]
      rw [Nat.shiftRight_eq_div_pow, show (1 : Nat) = 2 ^ 1 - 1 from rfl,
          Nat.and_two_pow_sub_one_eq_mod]
      have hDivLt2 : h / 2 ^ 15 < 2 := by omega
      exact Nat.mod_eq_of_lt hDivLt2
    have hDecompH : sign * 32768 + mag15 = h := by
      rw [hSignDiv, hMagMod, show (32768 : Nat) = 2 ^ 15 from rfl, Nat.mul_comm]
      exact Nat.div_add_mod h (2 ^ 15)
    have hNotGe : ¬ (mag15 ≥ 0x7F80) := by omega
    by_cases hm0 : mag15 = 0
    · have hbm0 : (mag15 == 0) = true := beq_iff_eq.mpr hm0
      have hRaw0 : unpackBf16U16RawToStickyI32 h = stickyAccI32Zero := by
        unfold unpackBf16U16RawToStickyI32
        change (if mag15 == 0 || decide (mag15 ≥ 0x7F80) then stickyAccI32Zero else _) = _
        simp only [hbm0, Bool.true_or, ↓reduceIte]
      have hSt0 : unpackBf16U16ToStickyI32 h = stickyAccI32Zero := by
        unfold unpackBf16U16ToStickyI32; rw [hRaw0]; decide
      rw [hRaw0, hSt0]
      refine ⟨by decide, by decide, fun h1 => ?_, ?_, ?_⟩
      · change 1 ≤ (mag15 >>> 7) at h1; rw [hm0] at h1; simp at h1
      · exact ⟨by decide, fun _ => rfl, fun hNe => False.elim (hNe rfl)⟩
      · change rneStickyI32ToBf16Bits stickyAccI32Zero = (if mag15 == 0 then 0 else h)
        rw [hbm0]; simp [rneStickyI32ToBf16Bits, stickyAccI32Zero]
    · have hbm0 : (mag15 == 0) = false := beq_false_of_ne hm0
      let expRaw : Nat := (mag15 >>> 7) &&& 0xFF
      let frac7 : Nat := mag15 &&& 0x7F
      have hExpDiv : expRaw = mag15 / 128 := by
        dsimp only [expRaw]
        rw [Nat.shiftRight_eq_div_pow, show (0xFF : Nat) = 2 ^ 8 - 1 from rfl,
            Nat.and_two_pow_sub_one_eq_mod, show (2 ^ 7 : Nat) = 128 from rfl]
        exact Nat.mod_eq_of_lt (by omega)
      have hFracMod : frac7 = mag15 % 128 := by
        dsimp only [frac7]; rw [show (0x7F : Nat) = 2 ^ 7 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
      have hFracLt : frac7 < 128 := by rw [hFracMod]; exact Nat.mod_lt _ (by decide)
      have hExpLe : expRaw ≤ 254 := by rw [hExpDiv]; omega
      have hDecompMag : expRaw * 128 + frac7 = mag15 := by
        rw [hExpDiv, hFracMod, Nat.mul_comm]; exact Nat.div_add_mod mag15 128
      let sig8 : Nat := if expRaw == 0 then frac7 else (0x80 ||| frac7)
      have hOr80 : (0x80 ||| frac7) = 128 + frac7 := by
        have h := shiftLeft_or_eq_mul_add 1 frac7 7 hFracLt
        simpa using h
      have hSigBounds : 1 ≤ sig8 ∧ sig8 < 256 := by
        dsimp only [sig8]; rw [hOr80]
        by_cases he0 : expRaw = 0
        · have hb : (expRaw == 0) = true := beq_iff_eq.mpr he0
          simp only [hb, ↓reduceIte]; omega
        · have hb : (expRaw == 0) = false := beq_false_of_ne he0
          simp only [hb, Bool.false_eq_true, ↓reduceIte]; omega
      let exp2 : Int := if expRaw == 0 then -133 else (expRaw : Int) - 134
      let signedSig : Int := if sign != 0 then -(sig8 : Int) else (sig8 : Int)
      have hRawEq : unpackBf16U16RawToStickyI32 h = ⟨signedSig, exp2⟩ := by
        unfold unpackBf16U16RawToStickyI32
        change (if mag15 == 0 || decide (mag15 ≥ 0x7F80) then stickyAccI32Zero else ⟨signedSig, exp2⟩) = _
        simp only [hbm0, hNotGe, decide_false, Bool.or_self, Bool.false_eq_true, ↓reduceIte]
      have hSigAbs : signedSig.natAbs = sig8 := by dsimp only [signedSig]; split <;> simp
      have hSigNe0 : signedSig ≠ 0 := by dsimp only [signedSig]; split <;> omega
      have hbSig0 : (signedSig == 0) = false := beq_false_of_ne hSigNe0
      have hRawLt29 : (unpackBf16U16RawToStickyI32 h).acc.natAbs < i29NormLimit := by
        rw [hRawEq]; dsimp only []; rw [hSigAbs]; unfold i29NormLimit
        exact Nat.lt_trans hSigBounds.2 (by decide)
      have hSign16 : (if signedSig < 0 then (0x8000 : Nat) else 0) = sign <<< 15 := by
        by_cases hs0 : sign = 0
        · have hbS : (sign != 0) = false := by rw [hs0]; rfl
          have hN : ¬ (signedSig < 0) := by
            dsimp only [signedSig]; rw [hbS]; simp only [Bool.false_eq_true, ↓reduceIte]; omega
          simp only [hN, ↓reduceIte, hs0, Nat.zero_shiftLeft]
        · have hs1 : sign = 1 := by rw [hSignDiv] at hs0 ⊢; omega
          have hbS : (sign != 0) = true := bne_iff_ne.mpr hs0
          have hY : signedSig < 0 := by
            dsimp only [signedSig]; rw [hbS]; simp only [↓reduceIte]; have := hSigBounds.1; omega
          simp only [hY, ↓reduceIte, hs1]; decide
      have hCanon := stickyAccI32Canonicalize_spec (unpackBf16U16RawToStickyI32 h) hRawLt29
      have hRneShift := (rneU32Exp2ToIeeeBits_shiftLeft_eq 0 1 0 0 8 7 127 254
        (by decide) (by decide) (by decide)).2 (unpackBf16U16RawToStickyI32 h) hRawLt29
      refine ⟨?_, hRawLt29, ?_, hCanon.1, ?_⟩
      · rw [hRawEq]; dsimp only []; rw [hSigAbs]; exact hSigBounds.2
      · intro hNorm
        have heGe1 : 1 ≤ expRaw := by
          rw [hExpDiv]; rw [Nat.shiftRight_eq_div_pow] at hNorm; exact hNorm
        have hbe0 : (expRaw == 0) = false := beq_false_of_ne (by omega)
        rw [hRawEq]; dsimp only []; rw [hSigAbs]
        dsimp only [sig8]; rw [hOr80]; simp only [hbe0, Bool.false_eq_true, ↓reduceIte]; omega
      · unfold unpackBf16U16ToStickyI32
        change rneStickyI32ToBf16Bits (stickyAccI32Canonicalize (unpackBf16U16RawToStickyI32 h)) =
          (if mag15 == 0 then 0 else h)
        rw [hRneShift.1, hbm0, hRawEq]
        simp only [Bool.false_eq_true, ↓reduceIte]
        unfold rneStickyI32ToBf16Bits
        dsimp only []
        simp only [hbSig0, Bool.false_eq_true, ↓reduceIte, hSigAbs, hSign16]
        unfold rneU32Exp2ToIeeeBits
        have hbSigNZ : (sig8 != 0) = true := bne_iff_ne.mpr (by omega)
        have hbSigZ : (sig8 == 0) = false := beq_false_of_ne (by omega)
        simp only [hbSigNZ, hbSigZ, Bool.false_eq_true, ↓reduceIte]
        have hInfBits : (((1 <<< 8) - 1) <<< 7 : Nat) = 0x7F80 := by decide
        rw [hInfBits]
        by_cases he0 : expRaw = 0
        · have hbe0 : (expRaw == 0) = true := beq_iff_eq.mpr he0
          have hSigSub : sig8 = frac7 := by dsimp only [sig8]; simp only [hbe0, ↓reduceIte]
          have hExpSub : exp2 = -133 := by dsimp only [exp2]; simp only [hbe0, ↓reduceIte]
          have hMsbSub : msb32 frac7 ≤ 6 := by
            have hm := (msb32_spec frac7 (by omega) (by omega)).1
            have hbl := bitLen_le_of_lt_two_pow 7 frac7 hFracLt
            omega
          rw [hSigSub, hExpSub]
          have hNot1 : ¬ (1 ≤ (-133 : Int) + (msb32 frac7 : Int) + 127) := by omega
          have hNotGt : ¬ ((-133 : Int) + (msb32 frac7 : Int) + 127 > 254) := by omega
          have hShr0 : ((1 : Int) - 127 - ((7 : Nat) : Int)) - (-133) = 0 := rfl
          have hQ0 : rneU32QRne frac7 0 = frac7 := by unfold rneU32QRne; simp
          have hNotGeInf : ¬ (frac7 ≥ 0x7F80) := by omega
          simp only [hNot1, false_and, hNotGt, ↓reduceIte, Nat.zero_add]
          rw [hShr0, hQ0]
          simp only [hNotGeInf, ↓reduceIte]
          have hMagEq : frac7 = mag15 := by rw [← hDecompMag, he0]; simp
          rw [shiftLeft_or_eq_mul_add sign frac7 15 (by omega), show (2 ^ 15 : Nat) = 32768 from rfl, hMagEq]
          exact hDecompH
        · have hbe0 : (expRaw == 0) = false := beq_false_of_ne he0
          have hSigNorm : sig8 = 128 + frac7 := by
            dsimp only [sig8]; rw [hOr80]; simp only [hbe0, Bool.false_eq_true, ↓reduceIte]
          have hExpNorm : exp2 = (expRaw : Int) - 134 := by
            dsimp only [exp2]; simp only [hbe0, Bool.false_eq_true, ↓reduceIte]
          have hMsb7 : msb32 (128 + frac7) = 7 := by
            have hm := (msb32_spec (128 + frac7) (by omega) (by omega)).1
            have hbl := bitLen_eq_of_two_pow_range 7 (128 + frac7) (by omega) (by omega)
            omega
          rw [hSigNorm, hExpNorm, hMsb7]
          have hEB : (expRaw : Int) - 134 + ((7 : Nat) : Int) + 127 = (expRaw : Int) := by omega
          rw [hEB]
          have h1 : 1 ≤ (expRaw : Int) := by omega
          have h254 : (expRaw : Int) ≤ 254 := by omega
          have hNotGt : ¬ ((expRaw : Int) > 254) := by omega
          have hShr0 : ((7 : Nat) : Int) - ((7 : Nat) : Int) = 0 := rfl
          have hQ0 : rneU32QRne (128 + frac7) 0 = 128 + frac7 := by unfold rneU32QRne; simp
          have hToNat : ((expRaw : Int) - 1).toNat = expRaw - 1 := by omega
          simp only [h1, h254, and_self, hNotGt, ↓reduceIte]
          rw [hShr0, hQ0, hToNat, Nat.shiftLeft_eq (expRaw - 1) 7, show (2 ^ 7 : Nat) = 128 from rfl]
          have hComb : (expRaw - 1) * 128 + (128 + frac7) = mag15 := by
            have hSucc : (expRaw - 1).succ = expRaw := by omega
            have hMul := Nat.succ_mul (expRaw - 1) 128
            rw [hSucc] at hMul
            rw [← Nat.add_assoc, ← hMul, hDecompMag]
          rw [hComb]
          have hNotGeInf : ¬ (mag15 ≥ 0x7F80) := by omega
          simp only [hNotGeInf, ↓reduceIte]
          rw [shiftLeft_or_eq_mul_add sign mag15 15 hMagLt15, show (2 ^ 15 : Nat) = 32768 from rfl]
          exact hDecompH
  · intro h hhLt hFin
    dsimp only []
    let mag15 : Nat := h &&& 0x7FFF
    have hMask15 : (0x7FFF : Nat) = 2 ^ 15 - 1 := rfl
    have hMagMod : mag15 = h % 2 ^ 15 := by dsimp only [mag15]; rw [hMask15, Nat.and_two_pow_sub_one_eq_mod]
    have hMagLt15 : mag15 < 2 ^ 15 := Nat.lt_trans hFin (by decide)
    let sign : Nat := (h >>> 15) &&& 1
    have hSignDiv : sign = h / 2 ^ 15 := by
      dsimp only [sign]
      rw [Nat.shiftRight_eq_div_pow, show (1 : Nat) = 2 ^ 1 - 1 from rfl,
          Nat.and_two_pow_sub_one_eq_mod]
      exact Nat.mod_eq_of_lt (by omega)
    have hDecompH : sign * 32768 + mag15 = h := by
      rw [hSignDiv, hMagMod, show (32768 : Nat) = 2 ^ 15 from rfl, Nat.mul_comm]
      exact Nat.div_add_mod h (2 ^ 15)
    have hNotGe : ¬ (mag15 ≥ 0x7C00) := by omega
    by_cases hm0 : mag15 = 0
    · have hbm0 : (mag15 == 0) = true := beq_iff_eq.mpr hm0
      have hRaw0 : unpackF16U16RawToStickyI32 h = stickyAccI32Zero := by
        unfold unpackF16U16RawToStickyI32
        change (if mag15 == 0 || decide (mag15 ≥ 0x7C00) then stickyAccI32Zero else _) = _
        simp only [hbm0, Bool.true_or, ↓reduceIte]
      have hSt0 : unpackF16U16ToStickyI32 h = stickyAccI32Zero := by
        unfold unpackF16U16ToStickyI32; rw [hRaw0]; decide
      rw [hRaw0, hSt0]
      refine ⟨by decide, by decide, fun h1 => ?_, ?_, ?_⟩
      · change 1 ≤ (mag15 >>> 10) at h1; rw [hm0] at h1; simp at h1
      · exact ⟨by decide, fun _ => rfl, fun hNe => False.elim (hNe rfl)⟩
      · change rneStickyI32ToF16Bits stickyAccI32Zero = (if mag15 == 0 then 0 else h)
        rw [hbm0]; simp [rneStickyI32ToF16Bits, stickyAccI32Zero]
    · have hbm0 : (mag15 == 0) = false := beq_false_of_ne hm0
      let expRaw : Nat := (mag15 >>> 10) &&& 0x1F
      let frac10 : Nat := mag15 &&& 0x3FF
      have hExpDiv : expRaw = mag15 / 1024 := by
        dsimp only [expRaw]
        rw [Nat.shiftRight_eq_div_pow, show (0x1F : Nat) = 2 ^ 5 - 1 from rfl,
            Nat.and_two_pow_sub_one_eq_mod, show (2 ^ 10 : Nat) = 1024 from rfl]
        exact Nat.mod_eq_of_lt (by omega)
      have hFracMod : frac10 = mag15 % 1024 := by
        dsimp only [frac10]; rw [show (0x3FF : Nat) = 2 ^ 10 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
      have hFracLt : frac10 < 1024 := by rw [hFracMod]; exact Nat.mod_lt _ (by decide)
      have hExpLe : expRaw ≤ 30 := by rw [hExpDiv]; omega
      have hDecompMag : expRaw * 1024 + frac10 = mag15 := by
        rw [hExpDiv, hFracMod, Nat.mul_comm]; exact Nat.div_add_mod mag15 1024
      let sig11 : Nat := if expRaw == 0 then frac10 else (0x400 ||| frac10)
      have hOr400 : (0x400 ||| frac10) = 1024 + frac10 := by
        have h := shiftLeft_or_eq_mul_add 1 frac10 10 hFracLt
        simpa using h
      have hSigBounds : 1 ≤ sig11 ∧ sig11 < 2048 := by
        dsimp only [sig11]; rw [hOr400]
        by_cases he0 : expRaw = 0
        · have hb : (expRaw == 0) = true := beq_iff_eq.mpr he0
          simp only [hb, ↓reduceIte]; omega
        · have hb : (expRaw == 0) = false := beq_false_of_ne he0
          simp only [hb, Bool.false_eq_true, ↓reduceIte]; omega
      let exp2 : Int := if expRaw == 0 then -24 else (expRaw : Int) - 25
      let signedSig : Int := if sign != 0 then -(sig11 : Int) else (sig11 : Int)
      have hRawEq : unpackF16U16RawToStickyI32 h = ⟨signedSig, exp2⟩ := by
        unfold unpackF16U16RawToStickyI32
        change (if mag15 == 0 || decide (mag15 ≥ 0x7C00) then stickyAccI32Zero else ⟨signedSig, exp2⟩) = _
        simp only [hbm0, hNotGe, decide_false, Bool.or_self, Bool.false_eq_true, ↓reduceIte]
      have hSigAbs : signedSig.natAbs = sig11 := by dsimp only [signedSig]; split <;> simp
      have hSigNe0 : signedSig ≠ 0 := by dsimp only [signedSig]; split <;> omega
      have hbSig0 : (signedSig == 0) = false := beq_false_of_ne hSigNe0
      have hRawLt29 : (unpackF16U16RawToStickyI32 h).acc.natAbs < i29NormLimit := by
        rw [hRawEq]; dsimp only []; rw [hSigAbs]; unfold i29NormLimit
        exact Nat.lt_trans hSigBounds.2 (by decide)
      have hSign16 : (if signedSig < 0 then (0x8000 : Nat) else 0) = sign <<< 15 := by
        by_cases hs0 : sign = 0
        · have hbS : (sign != 0) = false := by rw [hs0]; rfl
          have hN : ¬ (signedSig < 0) := by
            dsimp only [signedSig]; rw [hbS]; simp only [Bool.false_eq_true, ↓reduceIte]; omega
          simp only [hN, ↓reduceIte, hs0, Nat.zero_shiftLeft]
        · have hs1 : sign = 1 := by rw [hSignDiv] at hs0 ⊢; omega
          have hbS : (sign != 0) = true := bne_iff_ne.mpr hs0
          have hY : signedSig < 0 := by
            dsimp only [signedSig]; rw [hbS]; simp only [↓reduceIte]; have := hSigBounds.1; omega
          simp only [hY, ↓reduceIte, hs1]; decide
      have hCanon := stickyAccI32Canonicalize_spec (unpackF16U16RawToStickyI32 h) hRawLt29
      have hRneShift := (rneU32Exp2ToIeeeBits_shiftLeft_eq 0 1 0 0 5 10 15 30
        (by decide) (by decide) (by decide)).2 (unpackF16U16RawToStickyI32 h) hRawLt29
      refine ⟨?_, hRawLt29, ?_, hCanon.1, ?_⟩
      · rw [hRawEq]; dsimp only []; rw [hSigAbs]; exact hSigBounds.2
      · intro hNorm
        have heGe1 : 1 ≤ expRaw := by
          rw [hExpDiv]; rw [Nat.shiftRight_eq_div_pow] at hNorm; exact hNorm
        have hbe0 : (expRaw == 0) = false := beq_false_of_ne (by omega)
        rw [hRawEq]; dsimp only []; rw [hSigAbs]
        dsimp only [sig11]; rw [hOr400]; simp only [hbe0, Bool.false_eq_true, ↓reduceIte]; omega
      · unfold unpackF16U16ToStickyI32
        change rneStickyI32ToF16Bits (stickyAccI32Canonicalize (unpackF16U16RawToStickyI32 h)) =
          (if mag15 == 0 then 0 else h)
        rw [hRneShift.2, hbm0, hRawEq]
        simp only [Bool.false_eq_true, ↓reduceIte]
        unfold rneStickyI32ToF16Bits
        dsimp only []
        simp only [hbSig0, Bool.false_eq_true, ↓reduceIte, hSigAbs, hSign16]
        unfold rneU32Exp2ToIeeeBits
        have hbSigNZ : (sig11 != 0) = true := bne_iff_ne.mpr (by omega)
        have hbSigZ : (sig11 == 0) = false := beq_false_of_ne (by omega)
        simp only [hbSigNZ, hbSigZ, Bool.false_eq_true, ↓reduceIte]
        have hInfBits : (((1 <<< 5) - 1) <<< 10 : Nat) = 0x7C00 := by decide
        rw [hInfBits]
        by_cases he0 : expRaw = 0
        · have hbe0 : (expRaw == 0) = true := beq_iff_eq.mpr he0
          have hSigSub : sig11 = frac10 := by dsimp only [sig11]; simp only [hbe0, ↓reduceIte]
          have hExpSub : exp2 = -24 := by dsimp only [exp2]; simp only [hbe0, ↓reduceIte]
          have hMsbSub : msb32 frac10 ≤ 9 := by
            have hm := (msb32_spec frac10 (by omega) (by omega)).1
            have hbl := bitLen_le_of_lt_two_pow 10 frac10 hFracLt
            omega
          rw [hSigSub, hExpSub]
          have hNot1 : ¬ (1 ≤ (-24 : Int) + (msb32 frac10 : Int) + 15) := by omega
          have hNotGt : ¬ ((-24 : Int) + (msb32 frac10 : Int) + 15 > 30) := by omega
          have hShr0 : ((1 : Int) - 15 - ((10 : Nat) : Int)) - (-24) = 0 := rfl
          have hQ0 : rneU32QRne frac10 0 = frac10 := by unfold rneU32QRne; simp
          have hNotGeInf : ¬ (frac10 ≥ 0x7C00) := by omega
          simp only [hNot1, false_and, hNotGt, ↓reduceIte, Nat.zero_add]
          rw [hShr0, hQ0]
          simp only [hNotGeInf, ↓reduceIte]
          have hMagEq : frac10 = mag15 := by rw [← hDecompMag, he0]; simp
          rw [shiftLeft_or_eq_mul_add sign frac10 15 (by omega), show (2 ^ 15 : Nat) = 32768 from rfl, hMagEq]
          exact hDecompH
        · have hbe0 : (expRaw == 0) = false := beq_false_of_ne he0
          have hSigNorm : sig11 = 1024 + frac10 := by
            dsimp only [sig11]; rw [hOr400]; simp only [hbe0, Bool.false_eq_true, ↓reduceIte]
          have hExpNorm : exp2 = (expRaw : Int) - 25 := by
            dsimp only [exp2]; simp only [hbe0, Bool.false_eq_true, ↓reduceIte]
          have hMsb10 : msb32 (1024 + frac10) = 10 := by
            have hm := (msb32_spec (1024 + frac10) (by omega) (by omega)).1
            have hbl := bitLen_eq_of_two_pow_range 10 (1024 + frac10) (by omega) (by omega)
            omega
          rw [hSigNorm, hExpNorm, hMsb10]
          have hEB : (expRaw : Int) - 25 + ((10 : Nat) : Int) + 15 = (expRaw : Int) := by omega
          rw [hEB]
          have h1 : 1 ≤ (expRaw : Int) := by omega
          have h30 : (expRaw : Int) ≤ 30 := by omega
          have hNotGt : ¬ ((expRaw : Int) > 30) := by omega
          have hShr0 : ((10 : Nat) : Int) - ((10 : Nat) : Int) = 0 := rfl
          have hQ0 : rneU32QRne (1024 + frac10) 0 = 1024 + frac10 := by unfold rneU32QRne; simp
          have hToNat : ((expRaw : Int) - 1).toNat = expRaw - 1 := by omega
          simp only [h1, h30, and_self, hNotGt, ↓reduceIte]
          rw [hShr0, hQ0, hToNat, Nat.shiftLeft_eq (expRaw - 1) 10, show (2 ^ 10 : Nat) = 1024 from rfl]
          have hComb : (expRaw - 1) * 1024 + (1024 + frac10) = mag15 := by
            have hSucc : (expRaw - 1).succ = expRaw := by omega
            have hMul := Nat.succ_mul (expRaw - 1) 1024
            rw [hSucc] at hMul
            rw [← Nat.add_assoc, ← hMul, hDecompMag]
          rw [hComb]
          have hNotGeInf : ¬ (mag15 ≥ 0x7C00) := by omega
          simp only [hNotGeInf, ↓reduceIte]
          rw [shiftLeft_or_eq_mul_add sign mag15 15 hMagLt15, show (2 ^ 15 : Nat) = 32768 from rfl]
          exact hDecompH
  · intro ops r a
    have hRawBnd : ∀ x : Nat, (unpackBf16U16RawToStickyI32 x).acc.natAbs < i29NormLimit := by
      intro x
      unfold unpackBf16U16RawToStickyI32
      dsimp only []
      split
      · decide
      · dsimp only []
        have hFracLt : ((x &&& 0x7FFF) &&& 0x7F) < 128 := by
          rw [show (0x7F : Nat) = 2 ^ 7 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
          exact Nat.mod_lt _ (by decide)
        have h128Lt8 : (0x80 : Nat) < 2 ^ 8 := by decide
        have hFracLt8 : ((x &&& 0x7FFF) &&& 0x7F) < 2 ^ 8 :=
          Nat.lt_trans hFracLt (by decide)
        have hOrLt : (0x80 ||| ((x &&& 0x7FFF) &&& 0x7F)) < 2 ^ 8 :=
          Nat.or_lt_two_pow h128Lt8 hFracLt8
        have h256Lt : (2 ^ 8 : Nat) < i29NormLimit := by decide
        split <;> simp only [Int.natAbs_neg, Int.natAbs_natCast] <;> split
        · exact Nat.lt_trans hFracLt8 h256Lt
        · exact Nat.lt_trans hOrLt h256Lt
        · exact Nat.lt_trans hFracLt8 h256Lt
        · exact Nat.lt_trans hOrLt h256Lt
    have hCanonTerm := (stickyAccI32Canonicalize_spec _
      (hRawBnd (((bf16WeightedRouteTerm ops r) >>> 16) &&& 0xFFFF))).1
    have hClampLt : ∀ (c inf : Nat), inf < 2 ^ 16 → (if c ≥ inf then inf else c) < 2 ^ 16 := by
      intro c inf hI; split <;> omega
    have hBfLt : rneStickyI32ToBf16Bits a < 65536 := by
      show rneStickyI32ToBf16Bits a < 2 ^ 16
      unfold rneStickyI32ToBf16Bits
      split
      · decide
      · unfold rneU32Exp2ToIeeeBits
        dsimp only []
        have hSignLt : (if a.acc < 0 then (0x8000 : Nat) else 0) < 2 ^ 16 := by split <;> decide
        split
        · exact hSignLt
        · exact Nat.or_lt_two_pow hSignLt (hClampLt _ (((1 <<< 8) - 1) <<< 7) (by decide))
    have hF16Lt : rneStickyI32ToF16Bits a < 65536 := by
      show rneStickyI32ToF16Bits a < 2 ^ 16
      unfold rneStickyI32ToF16Bits
      split
      · decide
      · unfold rneU32Exp2ToIeeeBits
        dsimp only []
        have hSignLt : (if a.acc < 0 then (0x8000 : Nat) else 0) < 2 ^ 16 := by split <;> decide
        split
        · exact hSignLt
        · exact Nat.or_lt_two_pow hSignLt (hClampLt _ (((1 <<< 5) - 1) <<< 10) (by decide))
    exact ⟨hCanonTerm, hBfLt, hF16Lt⟩

private theorem gpuCombineStickyI32SlotLoopGo_eq_foldl (ops : OlmoeFp32Ops) (numExperts : Nat)
    (routes : List OlmoeRouteEntry) :
    gpuCombineStickyI32SlotLoopGo ops numExperts routes 0 stickyAccI32Zero =
      routes.foldl (gpuCombineStickyI32SlotStep ops numExperts) stickyAccI32Zero := by
  have hAux : ∀ (xs ys : List OlmoeRouteEntry) (acc : StickyAccI32State),
      gpuCombineStickyI32SlotLoopGo ops numExperts (ys ++ xs) ys.length acc =
        xs.foldl (gpuCombineStickyI32SlotStep ops numExperts) acc := by
    intro xs
    induction xs with
    | nil =>
      intro ys acc
      rw [gpuCombineStickyI32SlotLoopGo]
      simp
    | cons r rs ih =>
      intro ys acc
      rw [gpuCombineStickyI32SlotLoopGo]
      have hLt : ys.length < (ys ++ (r :: rs)).length := by simp
      simp only [hLt, ↓reduceDIte]
      rw [listGetOr_append_right_zero]
      have hApp : ys ++ (r :: rs) = (ys ++ [r]) ++ rs := by simp
      have hLen : ys.length + 1 = (ys ++ [r]).length := by simp
      rw [hApp, hLen]
      exact ih (ys ++ [r]) (gpuCombineStickyI32SlotStep ops numExperts acc r)
  simpa using hAux routes [] stickyAccI32Zero

/-- **`OLMoE` `torch_stage_rne` `StickyAccI32` Combine Exactness & Separation Witnesses (`gpuCombineStickyI32TorchStageRne_exact`):**
    1. Matches `refCombineStickyI32SumBf16` across all active routes (`OlmoeFp32Ops`) and across all
       valid routes including zero-weight finite slots (`ieeeOlmoeFp32Ops`), while preserving
       `StickyAccI32Canonical` (`|acc| < 2^29`), `< 65536` `BF16` output, and `+0.0` on zero routes,
    2. Contrasts `StickyAccI32` (`0` intra-step float rounding, `100%` order-independent across
       `routesCancelSlot`, `routesEid`, and `routesSlot` = `0x3F80`) against:
       - Per-step `BF16` RNE (`routesStage`: `StickyAccI32` = `0x3F82` vs `pytorchRefCombineBf16` = `0x3F81`),
       - Sequential `FP32` multi-term cancellation (`routesCancelSlot` `+2^25 + 1 - 2^25` and
         `routesEid` `+1 - 2^25 + 2^25`: `StickyAccI32` = `0x3F80` vs `gpuCombineFp32TorchStageRne` = `0x0000`),
       - All-positive `FP32 -> BF16` double-rounding (`routesDblRnd` `16,973,823 * 2^-24`:
         `StickyAccI32` = `0x3F81` vs `gpuCombineFp32TorchStageRne` = `0x3F82`). -/
theorem gpuCombineStickyI32TorchStageRne_exact :
    -- (1) Active-route & zero-weight-safe equivalence + `i32` canonical non-overflow
    ((∀ (ops : OlmoeFp32Ops) (numExperts : Nat) (routes : List OlmoeRouteEntry),
        (∀ r ∈ routes, r.expertId < numExperts ∧ (r.routeWeightF32 &&& 0x7FFFFFFF) ≠ 0) →
        gpuCombineStickyI32TorchStageRne ops numExperts routes =
          refCombineStickyI32SumBf16 ops routes) ∧
     (∀ (numExperts : Nat) (routes : List OlmoeRouteEntry),
        (∀ r ∈ routes, r.expertId < numExperts ∧
          ((r.routeWeightF32 &&& 0x7FFFFFFF) = 0 →
            (roundF32BitsToBf16F32Bits r.downF32 &&& 0x7FFFFFFF) < 0x7F800000)) →
        gpuCombineStickyI32TorchStageRne ieeeOlmoeFp32Ops numExperts routes =
          refCombineStickyI32SumBf16 ieeeOlmoeFp32Ops routes) ∧
     (∀ (ops : OlmoeFp32Ops) (numExperts : Nat) (routes : List OlmoeRouteEntry),
        StickyAccI32Canonical
          (gpuCombineStickyI32SlotLoopGo ops numExperts routes 0 stickyAccI32Zero) ∧
        gpuCombineStickyI32TorchStageRne ops numExperts routes < 65536)) ∧
    -- (2) Concrete witnesses separating `StickyAccI32` from per-step `BF16` RNE, `FP32` cancellation, & `FP32 -> BF16` double rounding
    (let routesStage : List OlmoeRouteEntry :=
       [⟨0, 0, 0x3F810000, 0x3F800000⟩,
        ⟨1, 1, 0x3B000000, 0x3F800000⟩,
        ⟨2, 2, 0x3B000000, 0x3F800000⟩];
     let routesCancelSlot : List OlmoeRouteEntry :=
       [⟨10, 0, 0x4C000000, 0x3F800000⟩,
        ⟨1, 1, 0x3F800000, 0x3F800000⟩,
        ⟨5, 2, 0xCC000000, 0x3F800000⟩];
     let routesEid : List OlmoeRouteEntry :=
       [⟨1, 2, 0x3F800000, 0x3F800000⟩,
        ⟨5, 1, 0xCC000000, 0x3F800000⟩,
        ⟨10, 0, 0x4C000000, 0x3F800000⟩];
     let routesSlot : List OlmoeRouteEntry :=
       [⟨10, 0, 0x4C000000, 0x3F800000⟩,
        ⟨5, 1, 0xCC000000, 0x3F800000⟩,
        ⟨1, 2, 0x3F800000, 0x3F800000⟩];
     let routesDblRnd : List OlmoeRouteEntry :=
       [⟨0, 0, 0x3F810000, 0x3F800000⟩,
        ⟨1, 1, 0x3B7F0000, 0x3F800000⟩,
        ⟨2, 2, 0x377F0000, 0x3F800000⟩];
     gpuCombineStickyI32TorchStageRne ieeeOlmoeFp32Ops 64 routesStage = 0x3F82 ∧
     pytorchRefCombineBf16 ieeeOlmoeFp32Ops routesStage = 0x3F81 ∧
     gpuCombineStickyI32TorchStageRne ieeeOlmoeFp32Ops 64 routesCancelSlot = 0x3F80 ∧
     gpuCombineStickyI32TorchStageRne ieeeOlmoeFp32Ops 64 routesEid = 0x3F80 ∧
     gpuCombineStickyI32TorchStageRne ieeeOlmoeFp32Ops 64 routesSlot = 0x3F80 ∧
     gpuCombineFp32TorchStageRne ieeeOlmoeFp32Ops 64 routesCancelSlot = 0x0000 ∧
     gpuCombineFp32TorchStageRne ieeeOlmoeFp32Ops 64 routesEid = 0x0000 ∧
     gpuCombineStickyI32TorchStageRne ieeeOlmoeFp32Ops 64 routesCancelSlot ≠
       gpuCombineFp32TorchStageRne ieeeOlmoeFp32Ops 64 routesCancelSlot ∧
     gpuCombineStickyI32TorchStageRne ieeeOlmoeFp32Ops 64 routesDblRnd = 0x3F81 ∧
     gpuCombineFp32TorchStageRne ieeeOlmoeFp32Ops 64 routesDblRnd = 0x3F82 ∧
     gpuCombineStickyI32TorchStageRne ieeeOlmoeFp32Ops 64 routesDblRnd ≠
       gpuCombineFp32TorchStageRne ieeeOlmoeFp32Ops 64 routesDblRnd) := by
  refine ⟨⟨?_, ?_, ?_⟩, ?_⟩
  · intro ops numExperts routes hActive
    unfold gpuCombineStickyI32TorchStageRne refCombineStickyI32SumBf16
    rw [gpuCombineStickyI32SlotLoopGo_eq_foldl]
    have hFold : ∀ (xs : List OlmoeRouteEntry) (acc : StickyAccI32State),
        (∀ r ∈ xs, r.expertId < numExperts ∧ (r.routeWeightF32 &&& 0x7FFFFFFF) ≠ 0) →
        xs.foldl (gpuCombineStickyI32SlotStep ops numExperts) acc =
          xs.foldl (fun a r =>
            stickyAccI32Merge a (unpackBf16F32BitsToStickyI32 (bf16WeightedRouteTerm ops r))) acc := by
      intro xs
      induction xs with
      | nil => intro _ _; rfl
      | cons hd tl ih =>
        intro acc hXs
        have hHd := hXs hd (List.mem_cons.mpr (Or.inl rfl))
        have hStep : gpuCombineStickyI32SlotStep ops numExperts acc hd =
            stickyAccI32Merge acc (unpackBf16F32BitsToStickyI32 (bf16WeightedRouteTerm ops hd)) := by
          unfold gpuCombineStickyI32SlotStep
          simp [hHd.1, hHd.2]
        simp only [List.foldl_cons, hStep]
        exact ih _ (fun r hr => hXs r (List.mem_cons_of_mem hd hr))
    rw [hFold routes stickyAccI32Zero hActive]
  · intro numExperts routes hValid
    unfold gpuCombineStickyI32TorchStageRne refCombineStickyI32SumBf16
    rw [gpuCombineStickyI32SlotLoopGo_eq_foldl]
    have hMergeZ : ∀ (acc : StickyAccI32State), StickyAccI32Canonical acc →
        stickyAccI32Merge acc stickyAccI32Zero = acc := by
      intro acc hCanon
      unfold stickyAccI32Merge stickyAccI32Zero
      by_cases ha0 : acc.acc = 0
      · have hba0 : (acc.acc == 0) = true := beq_iff_eq.mpr ha0
        simp only [hba0, ↓reduceIte]
        have he0 := hCanon.2.1 ha0
        cases acc; dsimp only [] at ha0 he0; subst ha0 he0; decide
      · have hba0 : (acc.acc == 0) = false := beq_false_of_ne ha0
        simp only [hba0, Bool.false_eq_true, beq_self_eq_true, ↓reduceIte]
        have hSpec := stickyAccI32Canonicalize_spec acc hCanon.1
        exact stickyAccI32Canonical_unique _ _ acc.exp2 hSpec.1 hCanon
          (fun _ => hSpec.2.2.1 ha0)
          (fun _ => Int.le_refl _)
          (hSpec.2.2.2 acc.exp2 (fun _ => Int.le_refl _)).2
    have hFold : ∀ (xs : List OlmoeRouteEntry) (acc : StickyAccI32State),
        StickyAccI32Canonical acc →
        (∀ r ∈ xs, r.expertId < numExperts ∧
          ((r.routeWeightF32 &&& 0x7FFFFFFF) = 0 →
            (roundF32BitsToBf16F32Bits r.downF32 &&& 0x7FFFFFFF) < 0x7F800000)) →
        xs.foldl (gpuCombineStickyI32SlotStep ieeeOlmoeFp32Ops numExperts) acc =
          xs.foldl (fun a r =>
            stickyAccI32Merge a
              (unpackBf16F32BitsToStickyI32 (bf16WeightedRouteTerm ieeeOlmoeFp32Ops r))) acc := by
      intro xs
      induction xs with
      | nil => intro _ _ _; rfl
      | cons hd tl ih =>
        intro acc hCanon hXs
        have hHd := hXs hd (List.mem_cons.mpr (Or.inl rfl))
        have hTermCanon := (unpackBf16AndF16ToStickyI32_exact.2.2 ieeeOlmoeFp32Ops hd acc).1
        have hNextCanon := (stickyAccI32Merge_no_overflow_and_canonical.1 acc _ hCanon.1 hTermCanon.1).1
        by_cases hW0 : (hd.routeWeightF32 &&& 0x7FFFFFFF) = 0
        · have hTermZ : unpackBf16F32BitsToStickyI32 (bf16WeightedRouteTerm ieeeOlmoeFp32Ops hd) =
              stickyAccI32Zero := by
            rcases bf16WeightedRouteTerm_ieee_zero_of_zero_weight hd hW0 (hHd.2 hW0) with hZ | hNZ
            · rw [hZ]; decide
            · rw [hNZ]; decide
          have hStepZ : gpuCombineStickyI32SlotStep ieeeOlmoeFp32Ops numExperts acc hd = acc := by
            unfold gpuCombineStickyI32SlotStep; simp [hHd.1, hW0]
          simp only [List.foldl_cons, hStepZ, hTermZ, hMergeZ acc hCanon]
          exact ih acc hCanon (fun r hr => hXs r (List.mem_cons_of_mem hd hr))
        · have hStep : gpuCombineStickyI32SlotStep ieeeOlmoeFp32Ops numExperts acc hd =
              stickyAccI32Merge acc
                (unpackBf16F32BitsToStickyI32 (bf16WeightedRouteTerm ieeeOlmoeFp32Ops hd)) := by
            unfold gpuCombineStickyI32SlotStep; simp [hHd.1, bne_iff_ne.mpr hW0]
          simp only [List.foldl_cons, hStep]
          exact ih _ hNextCanon (fun r hr => hXs r (List.mem_cons_of_mem hd hr))
    rw [hFold routes stickyAccI32Zero
      ⟨by decide, fun _ => rfl, fun hNe => False.elim (hNe rfl)⟩ hValid]
  · intro ops numExperts routes
    rw [gpuCombineStickyI32SlotLoopGo_eq_foldl]
    have hInv : ∀ (xs : List OlmoeRouteEntry) (acc : StickyAccI32State),
        StickyAccI32Canonical acc →
        StickyAccI32Canonical (xs.foldl (gpuCombineStickyI32SlotStep ops numExperts) acc) := by
      intro xs
      induction xs with
      | nil => intro acc hAcc; exact hAcc
      | cons hd tl ih =>
        intro acc hAcc
        apply ih
        unfold gpuCombineStickyI32SlotStep
        split
        · have hTerm := (unpackBf16AndF16ToStickyI32_exact.2.2 ops hd acc).1
          exact (stickyAccI32Merge_no_overflow_and_canonical.1 acc _ hAcc.1 hTerm.1).1
        · exact hAcc
    refine ⟨hInv routes stickyAccI32Zero ⟨by decide, fun _ => rfl, fun hNe => False.elim (hNe rfl)⟩, ?_⟩
    unfold gpuCombineStickyI32TorchStageRne
    exact (unpackBf16AndF16ToStickyI32_exact.2.2 ops ⟨0, 0, 0, 0⟩ _).2.1
  · dsimp only []
    have hW := combineFp32_witness_exact
    dsimp only [] at hW
    unfold gpuCombineStickyI32TorchStageRne
    rw [gpuCombineStickyI32SlotLoopGo_eq_foldl, gpuCombineStickyI32SlotLoopGo_eq_foldl,
        gpuCombineStickyI32SlotLoopGo_eq_foldl, gpuCombineStickyI32SlotLoopGo_eq_foldl,
        gpuCombineStickyI32SlotLoopGo_eq_foldl]
    have hFpCancelSlot :
        gpuCombineFp32TorchStageRne ieeeOlmoeFp32Ops 64
          [⟨10, 0, 0x4C000000, 0x3F800000⟩,
           ⟨1, 1, 0x3F800000, 0x3F800000⟩,
           ⟨5, 2, 0xCC000000, 0x3F800000⟩] = 0x0000 := by
      rw [gpuCombineFp32TorchStageRne_eq_pytorch_active _ _ _
        (fun r hr => by
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
          rcases hr with rfl | rfl | rfl <;> decide)]
      have hId2p25 : ieeeF32AddBits 0 0x4C000000 = 0x4C000000 :=
        (ieeeF32AddBits_left_right_id_of_valid 0x4C000000 ⟨by decide, by decide, Or.inl (by decide)⟩).1
      have hAdd1 : ieeeF32AddBits 0x4C000000 0x3F800000 = 0x4C000000 :=
        ieeeF32AddBits_of_sum_range 0x4C000000 0x3F800000 26 0x4C000000 (by decide) (by decide)
      have hAdd2 : ieeeF32AddBits 0x4C000000 0xCC000000 = 0 :=
        ieeeF32AddBits_of_sum_range 0x4C000000 0xCC000000 0 0 (by decide) (by decide)
      have hM1 : bf16WeightedRouteTerm ieeeOlmoeFp32Ops ⟨10, 0, 0x4C000000, 0x3F800000⟩ = 0x4C000000 := by decide
      have hM2 : bf16WeightedRouteTerm ieeeOlmoeFp32Ops ⟨1, 1, 0x3F800000, 0x3F800000⟩ = 0x3F800000 := by decide
      have hM3 : bf16WeightedRouteTerm ieeeOlmoeFp32Ops ⟨5, 2, 0xCC000000, 0x3F800000⟩ = 0xCC000000 := by decide
      unfold pytorchRefCombineFp32SumBf16
      simp only [List.foldl_cons, List.foldl_nil, hM1, hM2, hM3]
      dsimp only [ieeeOlmoeFp32Ops]
      rw [hId2p25, hAdd1, hAdd2]
      decide
    have hFpEid :
        gpuCombineFp32TorchStageRne ieeeOlmoeFp32Ops 64
          [⟨1, 2, 0x3F800000, 0x3F800000⟩,
           ⟨5, 1, 0xCC000000, 0x3F800000⟩,
           ⟨10, 0, 0x4C000000, 0x3F800000⟩] = 0x0000 := by
      rw [gpuCombineFp32TorchStageRne_eq_pytorch_active _ _ _
        (fun r hr => by
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
          rcases hr with rfl | rfl | rfl <;> decide)]
      exact hW.2.2.1
    have hFpDbl :
        gpuCombineFp32TorchStageRne ieeeOlmoeFp32Ops 64
          [⟨0, 0, 0x3F810000, 0x3F800000⟩,
           ⟨1, 1, 0x3B7F0000, 0x3F800000⟩,
           ⟨2, 2, 0x377F0000, 0x3F800000⟩] = 0x3F82 := by
      rw [gpuCombineFp32TorchStageRne_eq_pytorch_active _ _ _
        (fun r hr => by
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
          rcases hr with rfl | rfl | rfl <;> decide)]
      have hId : ieeeF32AddBits 0 0x3F810000 = 0x3F810000 :=
        (ieeeF32AddBits_left_right_id_of_valid 0x3F810000 ⟨by decide, by decide, Or.inl (by decide)⟩).1
      have hAdd1 : ieeeF32AddBits 0x3F810000 0x3B7F0000 = 0x3F817F80 :=
        ieeeF32AddBits_of_sum_range 0x3F810000 0x3B7F0000 26 0x3F817F80 (by decide) (by decide)
      have hAdd2 : ieeeF32AddBits 0x3F817F80 0x377F0000 = 0x3F818000 :=
        ieeeF32AddBits_of_sum_range 0x3F817F80 0x377F0000 26 0x3F818000 (by decide) (by decide)
      have hM1 : bf16WeightedRouteTerm ieeeOlmoeFp32Ops ⟨0, 0, 0x3F810000, 0x3F800000⟩ = 0x3F810000 := by decide
      have hM2 : bf16WeightedRouteTerm ieeeOlmoeFp32Ops ⟨1, 1, 0x3B7F0000, 0x3F800000⟩ = 0x3B7F0000 := by decide
      have hM3 : bf16WeightedRouteTerm ieeeOlmoeFp32Ops ⟨2, 2, 0x377F0000, 0x3F800000⟩ = 0x377F0000 := by decide
      unfold pytorchRefCombineFp32SumBf16
      simp only [List.foldl_cons, List.foldl_nil, hM1, hM2, hM3]
      dsimp only [ieeeOlmoeFp32Ops]
      rw [hId, hAdd1, hAdd2]
      decide
    have hSt1 :
        rneStickyI32ToBf16Bits
          (([⟨0, 0, 0x3F810000, 0x3F800000⟩,
             ⟨1, 1, 0x3B000000, 0x3F800000⟩,
             ⟨2, 2, 0x3B000000, 0x3F800000⟩] : List OlmoeRouteEntry).foldl
            (gpuCombineStickyI32SlotStep ieeeOlmoeFp32Ops 64) stickyAccI32Zero) = 0x3F82 := by decide
    have hSt2 :
        rneStickyI32ToBf16Bits
          (([⟨10, 0, 0x4C000000, 0x3F800000⟩,
             ⟨1, 1, 0x3F800000, 0x3F800000⟩,
             ⟨5, 2, 0xCC000000, 0x3F800000⟩] : List OlmoeRouteEntry).foldl
            (gpuCombineStickyI32SlotStep ieeeOlmoeFp32Ops 64) stickyAccI32Zero) = 0x3F80 := by decide
    have hSt3 :
        rneStickyI32ToBf16Bits
          (([⟨1, 2, 0x3F800000, 0x3F800000⟩,
             ⟨5, 1, 0xCC000000, 0x3F800000⟩,
             ⟨10, 0, 0x4C000000, 0x3F800000⟩] : List OlmoeRouteEntry).foldl
            (gpuCombineStickyI32SlotStep ieeeOlmoeFp32Ops 64) stickyAccI32Zero) = 0x3F80 := by decide
    have hSt4 :
        rneStickyI32ToBf16Bits
          (([⟨10, 0, 0x4C000000, 0x3F800000⟩,
             ⟨5, 1, 0xCC000000, 0x3F800000⟩,
             ⟨1, 2, 0x3F800000, 0x3F800000⟩] : List OlmoeRouteEntry).foldl
            (gpuCombineStickyI32SlotStep ieeeOlmoeFp32Ops 64) stickyAccI32Zero) = 0x3F80 := by decide
    have hSt5 :
        rneStickyI32ToBf16Bits
          (([⟨0, 0, 0x3F810000, 0x3F800000⟩,
             ⟨1, 1, 0x3B7F0000, 0x3F800000⟩,
             ⟨2, 2, 0x377F0000, 0x3F800000⟩] : List OlmoeRouteEntry).foldl
            (gpuCombineStickyI32SlotStep ieeeOlmoeFp32Ops 64) stickyAccI32Zero) = 0x3F81 := by decide
    refine ⟨hSt1, hW.1.2.1, hSt2, hSt3, hSt4, hFpCancelSlot, hFpEid, ?_, hSt5, hFpDbl, ?_⟩
    · rw [hSt2, hFpCancelSlot]; decide
    · rw [hSt5, hFpDbl]; decide

/-- **Primary Theorem 8 (`rdna4_sticky_acc_i32_no_overflow_and_single_final_rne_exact`):**
    Complete `Core Rule 13` / `Core Rule 14` formal verification of the `30`-bit signed dynamic
    sticky `i32` accumulator (`StickyAccI32`) and single-final-RNE equivalence on AMD RDNA 4 (`gfx1201`/`gfx1200`):
    1. **`30`-Bit Signed Dynamic Sticky Window (`StickyAccI32`, Zero `i32` Overflow) & `64`-Bit Compaction:**
       - `stickyShrU32` (`sticky_shr_u32`) and `stickyShr32` (`sticky_shr_i32`) equal `stickyShr s y`
         across all `u < 2^32` and all `|y| < 2^32` (`stickyShr s (-y) = -stickyShr s y`),
       - For any `|a| < 2^29` and `|b| < 2^29`, `|(a + b)| < 2^30 = i30WindowLimit < 2^31`
         (`(bv32OfSigned a + bv32OfSigned b).toInt = a + b`, zero `i32` overflow), and `1`-bit
         sticky renormalization `stickyShr 1 (a + b)` stays `< 2^29` with exact `rneGridIndex` equivalence,
       - Compacting any `64`-bit product `|prod| < 2^(29 + s)` (including `sig24 < 2^24` transient
         `i64` post-scales `|acc * sig24| < 2^53 < 2^63`) via `stickyShr s prod` stays strictly
         inside `< 2^29 < 2^31` while preserving exact `rneGridIndex` equivalence,
    2. **`29`-Bit Normalized Window Guard-Bit Sufficiency & Zero Double-Rounding (`BF16` & `FP16`):**
       - Provides `29 - 8 = 21` (`20` intermediate + `1` sticky OR; `30 - 8 = 22` pre-renormalize)
         guard bits for `BF16` and `29 - 11 = 18` (`17` intermediate + `1` sticky OR; `30 - 11 = 19`
         pre-renormalize) guard bits for `FP16`,
       - Hardware `rneU32QRne` equals `rneGridIndex (2^(shrEff - 1))` across all `1 <= mag < 2^32`
         and `1 <= shrEff`, and `rneStickyI32ToBf16Bits` / `rneStickyI32ToF16Bits` are invariant under
         `stickyAccI32Canonicalize`,
       - Concretely refutes `FP32 -> BF16` double-rounding on `z = 16,973,823`:
         `rneGridIndex 2 (stickyShr 15 z) = 129 = rneGridIndex 65536 z != 130` (`0x3F81 != 0x3F82`),
    3. **Order-Independent / Slot-Ordered `StickyAccI32` MoE Combine (`0` Intra-Step Float Rounding):**
       - `stickyAccI32Merge` and `stickyAccI32MergeList` never overflow signed `32`-bit `i32` across
         arbitrary `top_k` `BF16` or `FP16` route terms of any exponent span,
       - Across ANY two `StickyMergeTree`s or permutations with `dyadicAbsSumAt eBase < 2^29`
         (including `top_k <= 8` `BF16` routes spanning `<= 18` octaves and `top_k <= 8` `FP16`
         routes spanning `<= 15` octaves), `StickyAccI32` computes the exact infinite-precision
         dyadic sum with `100%` order-identical `StickyAccI32State` and `BF16` / `FP16` RNE output,
       - Finite `BF16` (`|sig8| in 2^7..2^8-1` normal, `< 2^8 < 2^29`) and `FP16` (`|sig11| in 2^10..2^11-1`
         normal, `< 2^11 < 2^29`) words unpack cleanly into `StickyAccI32` and round-trip bit-exactly,
         and `OLMoE` `gpuCombineStickyI32TorchStageRne` eliminates per-step `BF16` rounding (`0x3F82` vs
         `0x3F81`), sequential `FP32` multi-term cancellation loss (`0x3F80` across all route orders vs
         `0x0000`), and `exact -> FP32 -> BF16` positive double-rounding (`0x3F81` vs `0x3F82`). -/
theorem rdna4_sticky_acc_i32_no_overflow_and_single_final_rne_exact :
    -- (1) `30`-bit signed dynamic sticky `i32` window, `stickyShr32 == stickyShr`, & `64`-bit product compaction
    ((∀ s : Nat, ∀ y : Int, stickyShr s (-y) = -stickyShr s y) ∧
     (∀ s u : Nat, u < 2 ^ 32 →
        (stickyShrU32 s u : Int) = stickyShr s (u : Int) ∧ stickyShrU32 s u < 2 ^ 32) ∧
     (∀ s : Nat, ∀ y : Int, y.natAbs < 2 ^ 32 → stickyShr32 s y = stickyShr s y) ∧
     (∀ a b : Int, a.natAbs < i29NormLimit → b.natAbs < i29NormLimit →
        let s : Int := a + b
        let norm : Int := if i29NormLimit ≤ s.natAbs then stickyShr32 1 s else s
        let sOvf : Nat := if i29NormLimit ≤ s.natAbs then 1 else 0
        s.natAbs < i30WindowLimit ∧ s.natAbs < 2 ^ 31 ∧
        (bv32OfSigned a + bv32OfSigned b).toInt = s ∧
        (stickyShr 1 s).natAbs < i29NormLimit ∧
        norm.natAbs < i29NormLimit ∧
        (∀ K : Int, 0 < K →
          rneGridIndex (2 * K) norm = rneGridIndex ((2 * K) * ((2 ^ sOvf : Nat) : Int)) s)) ∧
     (∀ s : Nat, ∀ prod : Int, prod.natAbs < 2 ^ (29 + s) →
        let c : Int := stickyShr s prod
        c.natAbs < i29NormLimit ∧ c.natAbs < 2 ^ 31 ∧ (bv32OfSigned c).toInt = c ∧
        (∀ K : Int, 0 < K →
          rneGridIndex (2 * K) c = rneGridIndex ((2 * K) * ((2 ^ s : Nat) : Int)) prod))) ∧
    -- (2) `21`/`18`-bit guard sufficiency, single-step `rneU32QRne == rneGridIndex`, & `z = 16973823` immunity
    ((29 - 8 = 21 ∧ 21 = 20 + 1 ∧ 30 - 8 = 22 ∧
      29 - 11 = 18 ∧ 18 = 17 + 1 ∧ 30 - 11 = 19) ∧
     (∀ mag : Nat, ∀ shrEff : Int, 1 ≤ mag → mag < 2 ^ 32 → 1 ≤ shrEff →
        (rneU32QRne mag shrEff : Int) =
          rneGridIndex ((2 ^ (shrEff.toNat - 1) : Nat) : Int) (mag : Int)) ∧
     (let zWitness : Int := 16973823;
      let fp32Rounded : Int := 2 * rneGridIndex 1 zWitness;
      rneGridIndex 2 (stickyShr 15 zWitness) = 129 ∧
      rneGridIndex 65536 zWitness = 129 ∧
      rneGridIndex 65536 fp32Rounded = 130 ∧
      rneGridIndex 2 (stickyShr 15 zWitness) = rneGridIndex 65536 zWitness ∧
      rneGridIndex 2 (stickyShr 15 zWitness) ≠ rneGridIndex 65536 fp32Rounded ∧
      rneStickyI32ToBf16Bits ⟨zWitness, -24⟩ = 0x3F81 ∧
      rneStickyI32ToBf16Bits ⟨stickyShr32 15 zWitness, -9⟩ = 0x3F81 ∧
      rneStickyI32ToBf16Bits ⟨zWitness, -24⟩ ≠ roundF32BitsToBf16U16 0x3F818000)) ∧
    -- (3) `StickyAccI32` non-overflow, order-independent dyadic merge, `BF16`/`FP16` unpacking & `OLMoE` combine
    ((∀ xs : List (Int × Int), (∀ t ∈ xs, t.1.natAbs < i29NormLimit) →
        StickyAccI32Canonical (stickyAccI32MergeList xs)) ∧
     (∀ (eBase : Int) (t1 t2 : StickyMergeTree),
        TreeLeavesValidAt eBase t1 → TreeLeavesValidAt eBase t2 →
        treeDyadicAbsSumAt eBase t1 < i29NormLimit →
        treeDyadicAbsSumAt eBase t2 < i29NormLimit →
        treeDyadicSumAt eBase t1 = treeDyadicSumAt eBase t2 →
        dyadicValAt eBase (evalStickyMergeTree t1) = treeDyadicSumAt eBase t1 ∧
        evalStickyMergeTree t1 = evalStickyMergeTree t2 ∧
        rneStickyI32ToBf16Bits (evalStickyMergeTree t1) =
          rneStickyI32ToBf16Bits (evalStickyMergeTree t2) ∧
        rneStickyI32ToF16Bits (evalStickyMergeTree t1) =
          rneStickyI32ToF16Bits (evalStickyMergeTree t2)) ∧
     (8 * 255 * 2 ^ 18 < i29NormLimit ∧ 8 * 2047 * 2 ^ 15 < i29NormLimit) ∧
     (∀ h : Nat, h < 65536 → (h &&& 0x7FFF) < 0x7F80 →
        let rawSt := unpackBf16U16RawToStickyI32 h
        let st := unpackBf16U16ToStickyI32 h
        rawSt.acc.natAbs < 2 ^ 8 ∧ rawSt.acc.natAbs < i29NormLimit ∧
        (1 ≤ ((h &&& 0x7FFF) >>> 7) → 2 ^ 7 ≤ rawSt.acc.natAbs ∧ rawSt.acc.natAbs ≤ 2 ^ 8 - 1) ∧
        StickyAccI32Canonical st ∧
        rneStickyI32ToBf16Bits st = (if (h &&& 0x7FFF) == 0 then 0 else h)) ∧
     (∀ h : Nat, h < 65536 → (h &&& 0x7FFF) < 0x7C00 →
        let rawSt := unpackF16U16RawToStickyI32 h
        let st := unpackF16U16ToStickyI32 h
        rawSt.acc.natAbs < 2 ^ 11 ∧ rawSt.acc.natAbs < i29NormLimit ∧
        (1 ≤ ((h &&& 0x7FFF) >>> 10) → 2 ^ 10 ≤ rawSt.acc.natAbs ∧ rawSt.acc.natAbs ≤ 2 ^ 11 - 1) ∧
        StickyAccI32Canonical st ∧
        rneStickyI32ToF16Bits st = (if (h &&& 0x7FFF) == 0 then 0 else h)) ∧
     ((∀ (ops : OlmoeFp32Ops) (numExperts : Nat) (routes : List OlmoeRouteEntry),
         (∀ r ∈ routes, r.expertId < numExperts ∧ (r.routeWeightF32 &&& 0x7FFFFFFF) ≠ 0) →
         gpuCombineStickyI32TorchStageRne ops numExperts routes =
           refCombineStickyI32SumBf16 ops routes) ∧
      (∀ (numExperts : Nat) (routes : List OlmoeRouteEntry),
         (∀ r ∈ routes, r.expertId < numExperts ∧
           ((r.routeWeightF32 &&& 0x7FFFFFFF) = 0 →
             (roundF32BitsToBf16F32Bits r.downF32 &&& 0x7FFFFFFF) < 0x7F800000)) →
         gpuCombineStickyI32TorchStageRne ieeeOlmoeFp32Ops numExperts routes =
           refCombineStickyI32SumBf16 ieeeOlmoeFp32Ops routes)) ∧
     (let routesStage : List OlmoeRouteEntry :=
        [⟨0, 0, 0x3F810000, 0x3F800000⟩,
         ⟨1, 1, 0x3B000000, 0x3F800000⟩,
         ⟨2, 2, 0x3B000000, 0x3F800000⟩];
      let routesCancelSlot : List OlmoeRouteEntry :=
        [⟨10, 0, 0x4C000000, 0x3F800000⟩,
         ⟨1, 1, 0x3F800000, 0x3F800000⟩,
         ⟨5, 2, 0xCC000000, 0x3F800000⟩];
      let routesEid : List OlmoeRouteEntry :=
        [⟨1, 2, 0x3F800000, 0x3F800000⟩,
         ⟨5, 1, 0xCC000000, 0x3F800000⟩,
         ⟨10, 0, 0x4C000000, 0x3F800000⟩];
      let routesDblRnd : List OlmoeRouteEntry :=
        [⟨0, 0, 0x3F810000, 0x3F800000⟩,
         ⟨1, 1, 0x3B7F0000, 0x3F800000⟩,
         ⟨2, 2, 0x377F0000, 0x3F800000⟩];
      gpuCombineStickyI32TorchStageRne ieeeOlmoeFp32Ops 64 routesStage = 0x3F82 ∧
      pytorchRefCombineBf16 ieeeOlmoeFp32Ops routesStage = 0x3F81 ∧
      gpuCombineStickyI32TorchStageRne ieeeOlmoeFp32Ops 64 routesCancelSlot = 0x3F80 ∧
      gpuCombineStickyI32TorchStageRne ieeeOlmoeFp32Ops 64 routesEid = 0x3F80 ∧
      gpuCombineFp32TorchStageRne ieeeOlmoeFp32Ops 64 routesCancelSlot = 0x0000 ∧
      gpuCombineStickyI32TorchStageRne ieeeOlmoeFp32Ops 64 routesDblRnd = 0x3F81 ∧
      gpuCombineFp32TorchStageRne ieeeOlmoeFp32Ops 64 routesDblRnd = 0x3F82)) := by
  refine ⟨⟨stickyShr_neg, stickyShrU32_eq_stickyShr, stickyShr32_eq_stickyShr, ?_, ?_⟩,
          ⟨sticky_acc_i32_guard_bits_and_double_rounding_immunity.1, rneU32_qRne_eq_rneGridIndex, ?_⟩,
          ⟨stickyAccI32Merge_no_overflow_and_canonical.2,
           stickyAccI32Merge_dyadic_order_independent.1,
           stickyAccI32Merge_dyadic_order_independent.2.2,
           unpackBf16AndF16ToStickyI32_exact.1,
           unpackBf16AndF16ToStickyI32_exact.2.1,
           ⟨gpuCombineStickyI32TorchStageRne_exact.1.1,
            gpuCombineStickyI32TorchStageRne_exact.1.2.1⟩,
           ?_⟩⟩
  · intro a b ha hb
    have h := sticky_acc_i32_sum_no_overflow a b ha hb
    exact ⟨h.1, h.2.1, h.2.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2⟩
  · intro s prod hBnd
    have h := sticky_acc_i32_from_sig64_compact_bound s prod hBnd
    exact ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1⟩
  · have hG := sticky_acc_i32_guard_bits_and_double_rounding_immunity.2
    exact ⟨hG.2.2.1, hG.2.2.2.1, hG.2.2.2.2.1, hG.2.2.2.2.2.1, hG.2.2.2.2.2.2.1,
           hG.2.2.2.2.2.2.2.1, hG.2.2.2.2.2.2.2.2.1, hG.2.2.2.2.2.2.2.2.2.2⟩
  · have hC := gpuCombineStickyI32TorchStageRne_exact.2
    dsimp only [] at hC ⊢
    exact ⟨hC.1, hC.2.1, hC.2.2.1, hC.2.2.2.1, hC.2.2.2.2.2.1,
           hC.2.2.2.2.2.2.2.2.1, hC.2.2.2.2.2.2.2.2.2.1⟩

end LosslessSparseInt4.Rdna4VdotAndFloatTrees

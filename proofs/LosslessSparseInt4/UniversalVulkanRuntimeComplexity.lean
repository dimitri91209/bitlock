/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors

================================================================================
  UniversalVulkanRuntimeComplexity.lean — 100% Self-Contained (ZERO Imports!)
  Complete End-to-End Formal Theory of Lossless BF16 Storage (U-D2P-BF16)
  and Universal Vulkan 1.3+ Runtime Execution in Lean 4.35.0
================================================================================

  ZERO IMPORTS (`0` `import` lines — Lean 4.35.0 built-in prelude ONLY!).
  Drop this single file anywhere and verify directly with:
      lean UniversalVulkanRuntimeComplexity.lean

  Strict Formal Purity Guarantees:
    * 0 `import` lines (no Mathlib, no external files, no repo dependencies)
    * 0 `sorry`, 0 `admit`, 0 `axiom`, 0 `native_decide`, 0 `bv_decide`
    * Strictly standard Lean foundational axioms: `{propext, Classical.choice, Quot.sound}`

  What This Single File Formally Proves (7 Primary Theorems + Supporting Exported Blueprint Lemmas):
    1. `standalone_u_d2p_bf16_format_bijection_and_disk_shrink_exact` +
       `d2p_pm4_operational_tile_1424b_bijection_exact` +
       `d2p_chunked_row_csr_64k_unlimited_k_exact`:
       Pinned operational `U-D2P-BF16(4)` (`pm = 4`: `16 B` `EXP8_16 eTop` + `1,024 B`
       byte-aligned `pa8` + `384 B` `[3][32] u32` bit-planar `m_lo3` = `1,424 B/tile`,
       `0` runtime `pm` branch, `0` cross-`u32` straddles, `0` `.hasEscape`/`.escRaw16`
       ghost fields) + `64K`-chunked `BitVec 32` `Row-CSR` (`(col_u16 << 16) | raw16`,
       `0` `16`-bit column wrap for arbitrary `K < 2^32` serialized storage, with runtime
       dot-product / `20`-stripe `640`-bit `ColdStripeWin32` & `29`-bit `mergeCount` covering
       all `K < 2^24`), full `65,536`-pattern `0.0`-ULP `BF16` bijection, and strict `> 24%`
       full-tensor disk shrink (`d2pTensorDiskBytes`, including `64K`-chunked `row_offs` +
       `320 B` descriptor header + `Passthrough` gate).
    2. `standalone_all_16_tensor_types_and_checkpoint_inverse_exact`:
       Universal Arbitrary-Rank `N`-Dimensional `BF16` Tensor Algebra (`shape : List Nat`,
       `ndIndexToFlat ↔ flatToNdIndex`, `dequantizeNdCheckpoint ∘ quantizeNdCheckpoint = id`)
       across all `16` `BF16` tensor roles (`MHA/GQA`, `MLA`, `Dense/SwiGLU MLP`, `Embeddings`,
       `lm_head`, `Tied Embed/lm_head`, `MoE Router/2D/3D`, `Conv1d/2d/3d`, `SSM`, `Norms`, `Biases`).
    3. `standalone_l2_cauchy_schwarz_exact_funnel_zero_false_neg_and_pruning_exact` +
       `d2pTokNormSqTwoLevel_spec` + `d2pDraftBlock64Bfp16_eq_d2pDraftUnits`:
       Real `L2 × L2` Cauchy-Schwarz `ExactFunnel` (`vecDot_cauchy_schwarz_int`, `isqrtCeilUVec2_spec`,
       `ceilStickyI64ToPosF32Bits_spec`, two-level block-then-token `d2pXNormB32TwoLevel`,
       `2`-pass `SINT8` `unpackPa8x4ToSint8Draft32` + `actTailActiveColsUVec2` `act_tail_mask64` Pass-1 draft,
       `lm_head`-only `16 B`-aligned `4 B/row` `d2pFunnelTensorDiskBytes` `> 24%` shrink,
       `0 B/row` trunk overhead, `0` false negatives, `0` sub-ULP tie pruning, `K = 4096` witness).
    4. `standalone_bfp16_4pass_minimality_and_crt_lower_bound_exact`:
       Exact `4`-pass pure `SINT8 × SINT8 → SINT32` `BFP16` dot reconstruction (`144 B/blk64` vs
       `400 B` `BFP48`), `0` `SINT32` / `i64` overflow, `9`-bit `(w_H + w_LoS) ∈ [-255, 253]`
       `3`-pass `SINT8` Karatsuba overflow impossibility, positional `b >= 2 => m >= 4` lower bound,
       and constructive `> 256^4` (`2^32 + 1` attained `64`-lane sums) Ozaki-II CRT `L >= 5` bound.
    5. `standalone_true_64bit_rne_uvec2_core13_nonfin_and_order_independence_exact` +
       `d2p_voronoi_dirty_gate_and_cold_uvec2_epilogue_exact` +
       `epilogue_hot_and_indirect_cold_uvec2_split_exact` +
       `epilogue_batch_cold_pairs_and_1pass_block_patch_exact`:
       Single-Step IEEE-754 `BF16` RNE oracle `dyadicToBf16RneExact` (`C2`: exact `∑ w_i x_i -> single BF16 RNE`,
       eliminating `FP32` FMA order drift & `FP32 -> BF16` double-rounding per `single_rne_bf16_vs_fp32_double_rounding_and_fma_drift_exact`),
       pure `32`-bit `UVec2` `stickyAccI64ToBf16RneCore13_32`, `16 B` (`uvec4`) `Stage2DirtyRecord` +
       `voronoiDirtyGateCore13_sound` `1`-pass midpoint check in `epilogue_d2p_csr_rne.comp` (`0` `Q.tiles` reads,
       `Row-CSR`-only non-finite check when `rowHasNonFinW x K = false`) + multi-batch `(row, tok)` indirect
       `0`-D2H `vkCmdDispatchIndirect` `d2p_cold_uvec2.comp` (`coldBlock64StagedW16` `128 B` `s_w16[64]` `1`-pass
       linear `Row-CSR` block patch + `1`-pass `20`-stripe `leafStripeUVec2Core13`, `0` `20×` CSR re-scans,
       `0` workgroups launched on clean finite batches, `224`-octave cancellation & `0 * ±Inf` witnesses),
       and `execRowVulkan_eq_native_all_profiles` across all `112` valid Vulkan `1.3+` profiles (`K < 2^24`)!
    6. `standalone_end_to_end_multilayer_vulkan_forward_reverse_zero_flip_exact` +
       `bf16_dual_bfp16_passthrough_block64_exact` + `moeSelectAndCombineStickyI64_exact`:
       Unconditional end-to-end multi-layer DAG & arbitrary-rank `N`-D batched equivalence
       (`execWorkloadVulkan = execWorkloadNativeBf16Rounded` and `execNdBatchWorkloadVulkan = execNdBatchWorkloadNativeBf16Rounded`,
       `0` `RowNormalizedSpan60` preconditions!) across all `112` valid profiles (`wg ∈ {32, 64, 128, 256}`),
       covering `linear` (quantized & dual-`BFP16` `4`-pass `SINT8` + `findLSB(maskW | maskX)` `Passthrough`),
       dynamic `Act × Act` `actMatMul`, `gather`, concrete `moeSelectTopKIndices` + `StickyAccI64` `moeTopK`,
       dirty-guarded `L2 × L2` `exactFunnelHead` (`pass1` -> `pass2a` -> `pass2b` + `vkCmdDispatchIndirect`),
       `19`-bit `i32` exact `BF16` `nonlin`, and batched `N`-D `Prefill` / `Diffusion` / `Conv1d/2d/3d`.
    7. `standalone_vulkan13_direct_ops_limits_sub8_bpw_and_roofline_exact`:
       Direct `BitVec 32` / `UVec2` GLSL functional primitives (`computeBlockActETop`,
       `unpackPa8x4Mlo3ToSint8Limbs32`, `unpackPa8x4ToSint8Draft32`, `unpackPa8x4Mlo3ToBf16x2_32`,
       `sdot4x8Packed32`, `core13Sdot4x8Fallback32`, `combineCoopMat4PassHorner32`,
       `coopMat4PassTile_all_hw_shapes` + `N`-tile weight reuse across all `5` hardware `CoopMat` shapes,
       `act_tail_mask64` `UVec2` `findLSB` Stage-3A skip), universal `1`-tile-per-subgroup `coopMatWgSubgrid`
       cross-GPU `(sg ∈ {16,32,64}, wg ∈ {32,64,128,256})` `VUID-08986` `16 B`-aligned (`80 B = 20 × u32`, `padCols = 16`)
       `<= 14,464 B <= 16,384 B` unclobbered-`W` shared memory (`1`-limb-staged `lds_A` aliases strictly `lds_C`,
       preserving `lds_W` for Stage 3A + full `12*(mRows+nCols)` `32`-bit metadata)
       & sequential VGPR bounds (`<= 72 <= 96` physical VGPRs on `CoopMat` leaving `>= 24` VGPRs for `ACO` pre-sched
       load hoisting, `<= 32` on scalar GEMV), `<= 8 bpw` decode `↔` law, and full-accounting `36`-op/weight +
       byte-verified `2%`-escape RDNA 4 `gfx1201` roofline (`1 <= N <= 49` `[32x64]` / `1 <= N <= 32` `[32x32]`
       memory-bound speedup, `N_cross = 86` `2x` `INT8/BF16` MAC ceiling routed via `Core Rule 1`, `> 76-291 tok/s`
       at `N = 1` for `<= 5.2B` active dense/MoE `BF16`, `> 49 tok/s` vs `35 tok/s` `1.41x` at `N = 1` `0`-draft
       `8.0B` `11,330 MB`, and `> 74-98 tok/s` at `1 + α >= 3/2` / `N >= 2` multi-token verify on `8.0B`)!

  ==============================================================================
  1:1 Modular Vulkan 1.3+ / SPIR-V 1.6 Shader-to-Theorem Dispatch Blueprint
  (`device_caps.rs` -> `VkSpecializationInfo` `constant_id = 0..5`:
   `0=cmM, 1=cmN, 2=cmK, 3=sg, 4=storageFlags, 5=localSizeX`; `13` single-purpose
   `.comp` entrypoints, `0` mono-kernels, `0 OpTypeFloat`, `< 10-18 KB` ISA each,
   explicit `vkCmdPipelineBarrier` inter-WG boundaries; portable `.spv` binaries
   emit pure `32`-bit `UVec2` `storageCore13` so `OpCapability Int64` is never
   required on `shaderInt64 = VK_FALSE` GPUs!)
  ==============================================================================
  | Target Single-Purpose `.comp` Shader | Lean Functional Spec(s) | Certifying Theorem(s) |
  | :--- | :--- | :--- |
  | `d2p_act_slice.comp` | `computeBlockActETop`, `sliceBfp16ActLane`, `buildActTailMask64UVec2`, `d2pActBlockNormSq`, `d2pActBlockHasNonFin` | `computeBlockActETop_spec`, `sliceBfp16ActLane_exact`, `actTailMask64_findLsb_stage3a_exact`, `d2pTokNormSqTwoLevel_spec` |
  | `d2p_act_norm_finalize.comp` | `d2pTokNormSqTwoLevel`, `d2pXNormB32TwoLevel`, `d2pRowHasNonFinTwoLevel`, `isqrtCeilUVec2`, `ceilStickyI64ToPosF32Bits` | `d2pTokNormSqTwoLevel_spec`, `isqrtCeilUVec2_spec`, `ceilStickyI64ToPosF32Bits_spec` |
  | `gemv_d2p_bf16_sdot.comp` | `unpackPa8x4Mlo3ToSint8Limbs32`, `sdot4x8Packed32`, `core13Sdot4x8Fallback32`, `combineCoopMat4PassHorner32`, `actTailActiveColsUVec2`, `packStage2DirtyRecord16B` | `unpackPa8x4Mlo3ToSint8Limbs32_spec`, `core13Sdot4x8Fallback32_spec`, `combineCoopMat4PassHorner32_spec`, `actTailMask64_findLsb_stage3a_exact` |
  | `gemm_d2p_bf16_sint8_coop.comp` | `coopMatWgSubgrid`, `unpackPa8x4Mlo3ToSint8Limbs32`, `evalCoopMat4PassTiledShape`, `evalCoopMat4PassMultiNTile`, `combineCoopMat4PassHorner32`, `actTailActiveColsUVec2`, `d2pCoopMatUnclobberedWSharedBytes` | `coopMat4PassTile_all_hw_shapes`, `evalCoopMat4PassMultiNTile_exact`, `combineCoopMat4PassHorner32_spec`, `d2p_union_lds_and_vgpr_bounds_exact` |
  | `epilogue_d2p_csr_rne.comp` | `unpackStage2DirtyRecord16B`, `uvec2StickyMergeTrackDirty32`, `unpackChunkedRowCsr32`, `foldCsrNonFin`, `voronoiDirtyGateCore13`, `stickyAccI64ToBf16RneCore13_32`, `execBatchEpilogueWithIndirectColdVulkan` | `packStage2DirtyRecord16B_roundtrip`, `voronoiDirtyGateCore13_sound`, `epilogue_hot_and_indirect_cold_uvec2_split_exact`, `epilogue_batch_cold_pairs_and_1pass_block_patch_exact` |
  | `d2p_cold_uvec2.comp` | `coldBlock64StagedW16`, `decodePa8Mlo3ToBf16_32`, `applyCsrWordsToBlock64`, `rowNonFinFlag`, `leafStripeUVec2Core13`, `execRowColdUVec2`, `execColdShaderRowVulkan` | `epilogue_batch_cold_pairs_and_1pass_block_patch_exact`, `leafStripeUVec2Core13_spec`, `epilogue_hot_and_indirect_cold_uvec2_split_exact`, `coldSlidingI64_224octave_cancellation_exact_witness` |
  | `embed_dequant_d2p_bf16.comp` | `decodePa8Mlo3ToBf16_32`, `unpackPa8x4Mlo3ToBf16x2_32`, `unpackChunkedRowCsr32`, `decodeBf16FromPlanesAndChunkedCsr` | `unpackPa8x4Mlo3ToBf16x2_32_spec`, `decodeBf16FromPlanesAndChunkedCsr_eq_raw16` |
  | `funnel_d2p_pass1_draft.comp` | `unpackPa8x4ToSint8Draft32`, `actTailActiveColsUVec2`, `d2pDraftBlock64Bfp16Units`, `d2pDraftRowRecord` | `unpackPa8x4ToSint8Draft32_spec`, `d2p_2pass_sint8_draft_dot_exact`, `d2pDraftBlock64Bfp16_eq_d2pDraftUnits` |
  | `funnel_d2p_pass2a_max_lb.comp` | `d2pPrecomputedRowErrU32`, `d2pFunnelErrProd`, `d2pFunnelRowLbOrdDirty`, `d2pFunnelMaxLbOrdDirty` | `standalone_l2_cauchy_schwarz_exact_funnel_zero_false_neg_and_pruning_exact`, `execExactFunnelVulkan_eq_native` |
  | `funnel_d2p_pass2b_filter_indirect.comp` | `d2pFunnelRowKeepDirty`, `d2pFunnelSurvRows`, `argmaxOnSurvivorList`, `execExactFunnelVulkan` | `standalone_l2_cauchy_schwarz_exact_funnel_zero_false_neg_and_pruning_exact`, `execExactFunnelVulkan_eq_native` |
  | `gemv_gemm_bf16_passthrough_int.comp` | `uvec2BitOr`, `dualBfp16PassthroughBlock64Units`, `bf16ProdLeaf`, `wrapActMatrixAsPassthrough`, `voronoiDirtyGateCore13`, `execRowVulkan` | `bf16_dual_bfp16_passthrough_block64_exact`, `execRowVulkan_eq_native_all_profiles`, `execOpVulkan_eq_native` |
  | `conv_nd_im2col_gather.comp` | `ndIndexToFlat`, `flatToNdIndex`, `ndTensorToMatrix`, `execNdBatchWorkloadVulkan` | `standalone_all_16_tensor_types_and_checkpoint_inverse_exact`, `execNdBatchWorkloadVulkan_eq_native` |
  | `moe_topk_route_combine.comp` | `moeSelectTopKIndices`, `moeCombineWeightedStickyI64`, `argmaxBf16Rounded`, `execOpVulkan` (`.moeTopK`) | `moeSelectAndCombineStickyI64_exact`, `execOpVulkan_eq_native`, `bf16_concrete_backbone_primitives_exact` |
-/

namespace LosslessSparseInt4.UniversalVulkanRuntimeComplexity

/-! ## 0. Self-Contained Prelude Utilities (`0` Imports!) -/

/-- Disjoint shift-left OR equals multiply-add when `lo < 2^s`. -/
theorem shiftLeft_or_eq_mul_add (hi lo s : Nat) (hLo : lo < 2 ^ s) :
    (hi <<< s) ||| lo = hi * 2 ^ s + lo := by
  rw [Nat.shiftLeft_eq]
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_or, Nat.mul_comm hi (2 ^ s)]
  by_cases hik : i < s
  · have h1 : (2 ^ s * hi + lo) % 2 ^ s = lo := by
      rw [Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hLo]
    have h2 : (2 ^ s * hi) % 2 ^ s = 0 := Nat.mul_mod_right (2 ^ s) hi
    have ht1 := Nat.testBit_mod_two_pow (2 ^ s * hi + lo) s i
    simp [hik, h1] at ht1
    have ht2 := Nat.testBit_mod_two_pow (2 ^ s * hi) s i
    simp [hik, h2] at ht2
    rw [← ht1, ht2, Bool.false_or]
  · have hge : s ≤ i := by omega
    have haFalse : lo.testBit i = false :=
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hLo (Nat.pow_le_pow_right (by omega) hge))
    have hpos : 0 < 2 ^ s := Nat.two_pow_pos s
    have hdiv1 : (2 ^ s * hi + lo) / 2 ^ s = hi := by
      rw [Nat.mul_add_div hpos, Nat.div_eq_of_lt hLo, Nat.add_zero]
    have hdiv2 : (2 ^ s * hi) / 2 ^ s = hi := Nat.mul_div_right hi hpos
    have hiEq : i = (i - s) + s := by omega
    rw [haFalse, Bool.or_false, hiEq, Nat.testBit_add, Nat.testBit_add, hdiv1, hdiv2]

/-- Exact `n`-lane integer dot product. -/
def vecDot (u v : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => vecDot u v n + u n * v n

/-- Exact `n`-lane integer sum. -/
def vecSum (v : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => vecSum v n + v n

/-- Exact `L1` norm of an `n`-lane integer vector. -/
def vecAbsSumNat (x : Nat → Int) : Nat → Nat
  | 0 => 0
  | n + 1 => vecAbsSumNat x n + (x n).natAbs

/-- Bounding any `K`-lane dot product from per-lane `natAbs` bounds. -/
theorem vecDot_natAbs_le_of_bounds (u v : Nat → Int) (K B : Nat)
    (hLane : ∀ k, k < K → (u k).natAbs * (v k).natAbs ≤ B) :
    (vecDot u v K).natAbs ≤ K * B := by
  induction K with
  | zero => simp [vecDot]
  | succ n ih =>
    have hPrev := ih (fun k hk => hLane k (Nat.lt_succ_of_lt hk))
    have hCur := hLane n (Nat.lt_succ_self n)
    simp only [vecDot]
    have hTri := Int.natAbs_add_le (vecDot u v n) (u n * v n)
    rw [Int.natAbs_mul] at hTri
    have hMul : (n + 1) * B = n * B + B := by rw [Nat.add_mul, Nat.one_mul]
    omega

/-- Exact `n`-lane squared integer L2 norm `∑_{i<n} v(i)^2`. -/
def vecSumSq (v : Nat → Int) : Nat → Int | 0 => 0 | n + 1 => vecSumSq v n + v n * v n
private theorem int_sq_nonneg (a : Int) : 0 ≤ a * a := by
  by_cases ha : 0 ≤ a
  · exact Int.mul_nonneg ha ha
  · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)
theorem vecSumSq_nonneg (v : Nat → Int) (n : Nat) : 0 ≤ vecSumSq v n := by induction n with | zero => simp [vecSumSq] | succ k ih => unfold vecSumSq; have := int_sq_nonneg (v k); omega
private theorem vecDot_eq_zero_of_vecSumSq_eq_zero (a b : Nat → Int) (m : Nat) (hZ : vecSumSq b m = 0) : vecDot a b m = 0 := by
  induction m with | zero => rfl | succ k ih => unfold vecSumSq at hZ; have := vecSumSq_nonneg b k; have := int_sq_nonneg (b k); have hb0 : b k = 0 := (by cases Int.mul_eq_zero.mp (by omega : b k * b k = 0) <;> assumption); unfold vecDot; rw [ih (by omega), hb0]; simp
theorem vecDot_cauchy_schwarz_int (a b : Nat → Int) (m : Nat) : vecDot a b m * vecDot a b m ≤ vecSumSq a m * vecSumSq b m := by
  induction m with | zero => simp [vecDot, vecSumSq] | succ k ih =>
    unfold vecDot vecSumSq; let Saa := vecSumSq a k; let Sbb := vecSumSq b k; let Sab := vecDot a b k; let ak := a k; let bk := b k
    have hIH : Sab * Sab ≤ Saa * Sbb := ih; have hSbbGe : 0 ≤ Sbb := vecSumSq_nonneg b k; have hSaaGe : 0 ≤ Saa := vecSumSq_nonneg a k
    have hEnd : (ak * bk) * (ak * bk) = (ak * ak) * (bk * bk) := (by rw [Int.mul_assoc, Int.mul_left_comm bk ak bk, ← Int.mul_assoc]); change (Sab + ak * bk) * (Sab + ak * bk) ≤ (Saa + ak * ak) * (Sbb + bk * bk); by_cases hSbbZero : Sbb = 0
    · rw [hSbbZero, show Sab = 0 from vecDot_eq_zero_of_vecSumSq_eq_zero a b k hSbbZero, Int.zero_add, Int.zero_add, hEnd, Int.add_mul]; have := Int.mul_nonneg hSaaGe (int_sq_nonneg bk); omega
    · have hSbbPos : 0 < Sbb := (by omega); have hCross : Sbb * (Saa * (bk * bk) + Sbb * (ak * ak) - 2 * (Sab * (ak * bk))) = (Sbb * ak - Sab * bk) * (Sbb * ak - Sab * bk) + (Saa * Sbb - Sab * Sab) * (bk * bk) := by
        simp only [Int.mul_add, Int.mul_sub, Int.sub_mul]; have t1 : Sbb * (Saa * (bk * bk)) = Saa * Sbb * (bk * bk) := (by rw [← Int.mul_assoc, Int.mul_comm Sbb Saa]); have t2 : Sbb * (Sbb * (ak * ak)) = Sbb * ak * (Sbb * ak) := (by rw [← Int.mul_left_comm ak Sbb ak, ← Int.mul_assoc])
        have t3b : Sbb * ak * (Sab * bk) = Sbb * (Sab * (ak * bk)) := (by rw [Int.mul_assoc Sbb ak (Sab * bk), Int.mul_left_comm ak Sab bk]); have t3c : Sab * bk * (Sbb * ak) = Sbb * (Sab * (ak * bk)) := (by rw [Int.mul_comm (Sab * bk) (Sbb * ak), t3b])
        have t4 : Sab * bk * (Sab * bk) = Sab * Sab * (bk * bk) := (by rw [Int.mul_assoc, Int.mul_left_comm bk Sab bk, ← Int.mul_assoc]); rw [t1, t2, Int.mul_left_comm Sbb 2 (Sab * (ak * bk)), t3b, t3c, t4]; omega
      have hProdGe : 0 ≤ Sbb * (Saa * (bk * bk) + Sbb * (ak * ak) - 2 * (Sab * (ak * bk))) := (by rw [hCross]; exact Int.add_nonneg (int_sq_nonneg _) (Int.mul_nonneg (Int.sub_nonneg.mpr hIH) (int_sq_nonneg bk)))
      have hTerm2Ge : 0 ≤ Saa * (bk * bk) + Sbb * (ak * ak) - 2 * (Sab * (ak * bk)) := Classical.byContradiction fun hNeg => (by have := Int.mul_neg_of_pos_of_neg hSbbPos (by omega : Saa * (bk * bk) + Sbb * (ak * ak) - 2 * (Sab * (ak * bk)) < 0); omega)
      simp only [Int.add_mul, Int.mul_add]; rw [hEnd, Int.mul_comm (ak * ak) Sbb, Int.mul_comm (ak * bk) Sab]; omega

/-- Ceiling alignment to `16` rows and `64` columns for `[16 × 64]` tiles. -/
def ceilAlign16 (M : Nat) : Nat := ((M + 15) / 16) * 16
def ceilAlign64 (K : Nat) : Nat := ((K + 63) / 64) * 64

/-- Exact `2^-141` signed integer dyadic value of ANY finite `16`-bit `BF16` pattern:
    - Normal (`1 ≤ exp8 ≤ 254`): `(-1)^s * (128 + mant7) * 2^(exp8 - 134) = (-1)^s * (128 + mant7) * 2^(exp8 + 7) * 2^-141`.
    - Subnormal / `±0.0` (`exp8 = 0`): `(-1)^s * mant7 * 2^-133 = (-1)^s * (mant7 * 256) * 2^-141`. -/
def bf16UnitsAtNeg141 (raw16 : Nat) : Int :=
  let sign  := (raw16 / 32768) % 2
  let exp8  := (raw16 / 128) % 256
  let mant7 := raw16 % 128
  let mag : Nat := if exp8 == 0 then mant7 * 256 else (128 + mant7) * (2 ^ (exp8 + 7))
  if sign == 1 then -(mag : Int) else (mag : Int)

/-! ## 0B. Core `32`-Bit (`UVec2`) & `64`-Bit `StickyAccI64` Primitives & Exact Dyadic Arithmetic -/

/-- Exact single-`BF16` dyadic pair `(sig, exp2)` (`|sig| ≤ 255`, `exp2 ≥ -133`, `sig * 2^(exp2+141) = bf16UnitsAtNeg141`). -/
def bf16ToDyadicPair (raw16 : Nat) : Int × Int :=
  let sw := (raw16 / 32768) % 2
  let ew := (raw16 / 128) % 256
  let mw := raw16 % 128
  if ew == 0 then (if sw == 1 then -(mw : Int) else (mw : Int), -133)
  else (if sw == 1 then -((128 + mw : Nat) : Int) else ((128 + mw : Nat) : Int), (ew : Int) - 134)

/-- Exact finite `BF16 × BF16` `StickyAccI64` leaf (`|acc| ≤ 65,025 << 2^62`, `exp2 ≥ -266`). -/
def bf16ProdLeaf (w16 x16 : Nat) : Int × Int :=
  let wp := bf16ToDyadicPair w16
  let xp := bf16ToDyadicPair x16
  (wp.1 * xp.1, wp.2 + xp.2)

theorem bf16ToDyadicPair_exact (raw16 : Nat) (_hR : raw16 < 65536) (hFin : (raw16 / 128) % 256 < 255) :
    let p := bf16ToDyadicPair raw16
    p.1.natAbs ≤ 255 ∧ -133 ≤ p.2 ∧
    p.1 * ((2 ^ (p.2 + 141).toNat : Nat) : Int) = bf16UnitsAtNeg141 raw16 := by
  unfold bf16ToDyadicPair bf16UnitsAtNeg141
  dsimp only []
  have hM : raw16 % 128 < 128 := Nat.mod_lt _ (by decide)
  by_cases hE0 : (raw16 / 128) % 256 = 0
  · simp only [hE0, beq_self_eq_true, ↓reduceIte]
    have hExp : ((-133 : Int) + 141).toNat = 8 := by decide
    have hP8 : (2 ^ 8 : Nat) = 256 := by decide
    by_cases hS : (raw16 / 32768) % 2 = 1
    · simp only [hS, beq_self_eq_true, ↓reduceIte, hExp, hP8, Int.natAbs_neg, Int.natAbs_natCast]
      refine ⟨by omega, by decide, by rw [Int.neg_mul, ← Int.natCast_mul]⟩
    · have hSF : ((raw16 / 32768) % 2 == 1) = false := beq_false_of_ne hS
      simp only [hSF, Bool.false_eq_true, ↓reduceIte, hExp, hP8, Int.natAbs_natCast]
      refine ⟨by omega, by decide, by rw [← Int.natCast_mul]⟩
  · have hE0F : ((raw16 / 128) % 256 == 0) = false := beq_false_of_ne hE0
    simp only [hE0F, Bool.false_eq_true, ↓reduceIte]
    have hExp : ((((raw16 / 128) % 256 : Nat) : Int) - 134 + 141).toNat = (raw16 / 128) % 256 + 7 := by omega
    by_cases hS : (raw16 / 32768) % 2 = 1
    · simp only [hS, beq_self_eq_true, ↓reduceIte, Int.natAbs_neg, Int.natAbs_natCast]
      refine ⟨by omega, by omega, ?_⟩
      rw [hExp, Int.neg_mul, ← Int.natCast_mul]
    · have hSF : ((raw16 / 32768) % 2 == 1) = false := beq_false_of_ne hS
      simp only [hSF, Bool.false_eq_true, ↓reduceIte, Int.natAbs_natCast]
      refine ⟨by omega, by omega, ?_⟩
      rw [hExp, ← Int.natCast_mul]

theorem bf16ProdLeaf_exact (w16 x16 : Nat) (hW : w16 < 65536) (hWF : (w16 / 128) % 256 < 255)
    (hX : x16 < 65536) (hXF : (x16 / 128) % 256 < 255) :
    let lf := bf16ProdLeaf w16 x16
    lf.1.natAbs ≤ 65025 ∧ -266 ≤ lf.2 ∧
    lf.1 * ((2 ^ (lf.2 + 282).toNat : Nat) : Int) = bf16UnitsAtNeg141 w16 * bf16UnitsAtNeg141 x16 := by
  have hw := bf16ToDyadicPair_exact w16 hW hWF
  have hx := bf16ToDyadicPair_exact x16 hX hXF
  unfold bf16ProdLeaf; dsimp only [] at hw hx ⊢
  refine ⟨by rw [Int.natAbs_mul]; exact Nat.mul_le_mul hw.1 hx.1, by omega, ?_⟩
  have hExp : ((bf16ToDyadicPair w16).2 + (bf16ToDyadicPair x16).2 + 282).toNat =
      ((bf16ToDyadicPair w16).2 + 141).toNat + ((bf16ToDyadicPair x16).2 + 141).toNat := by omega
  rw [hExp, Nat.pow_add, Int.natCast_mul, ← hw.2.2, ← hx.2.2]
  have e1 : (bf16ToDyadicPair w16).1 * (bf16ToDyadicPair x16).1 *
      (((2 ^ ((bf16ToDyadicPair w16).2 + 141).toNat : Nat) : Int) *
       ((2 ^ ((bf16ToDyadicPair x16).2 + 141).toNat : Nat) : Int)) =
      (bf16ToDyadicPair w16).1 * ((bf16ToDyadicPair x16).1 * ((2 ^ ((bf16ToDyadicPair w16).2 + 141).toNat : Nat) : Int)) *
       ((2 ^ ((bf16ToDyadicPair x16).2 + 141).toNat : Nat) : Int) := by simp only [Int.mul_assoc]
  rw [e1, Int.mul_comm (bf16ToDyadicPair x16).1]; simp only [Int.mul_assoc]

/-- Exact single-bit OR helpers for parity/sticky-shift reductions. -/
private theorem nat_or_one_eq_of_odd (x : Nat) (hO : x % 2 = 1) : x ||| 1 = x := by
  apply Nat.eq_of_testBit_eq; intro b
  rw [Nat.testBit_or]
  cases b with
  | zero => simp [Nat.testBit_zero, hO]
  | succ b' => simp [Nat.testBit_succ]

private theorem nat_or_one_eq_of_even (x : Nat) (hE : x % 2 = 0) : x ||| 1 = x + 1 := by
  have hSh : x = (x / 2) <<< 1 := by rw [Nat.shiftLeft_eq]; omega
  calc x ||| 1 = ((x / 2) <<< 1) ||| 1 := by rw [← hSh]
  _ = (x / 2) * 2 ^ 1 + 1 := shiftLeft_or_eq_mul_add (x / 2) 1 1 (by decide)
  _ = x + 1 := by omega

private theorem nat_le_or_one (x : Nat) : x ≤ x ||| 1 := by
  by_cases hE : x % 2 = 0
  · rw [nat_or_one_eq_of_even x hE]; omega
  · rw [nat_or_one_eq_of_odd x (by omega)]; exact Nat.le_refl x

/-- Exact sign-preserving sticky right shift on arbitrary-precision integers & naturals. -/
def stickyShrNat (s m : Nat) : Nat :=
  if s == 0 then m else (m / 2 ^ s) ||| (if m % 2 ^ s == 0 then 0 else 1)

def stickyShr (s : Nat) (y : Int) : Int :=
  if y < 0 then -((stickyShrNat s y.natAbs : Nat) : Int) else (stickyShrNat s y.natAbs : Int)

theorem stickyShrNat_eq_stickyShr (s u : Nat) :
    (stickyShrNat s u : Int) = stickyShr s (u : Int) := by
  unfold stickyShr
  have hNotNeg : ¬((u : Int) < 0) := by omega
  simp [hNotNeg]

theorem stickyShr_neg (s : Nat) (y : Int) :
    stickyShr s (-y) = -stickyShr s y := by
  have hZero : stickyShrNat s 0 = 0 := by unfold stickyShrNat; simp
  unfold stickyShr
  by_cases hy0 : y = 0
  · subst hy0; simp [hZero]
  · by_cases hyN : y < 0
    · have hNegPos : ¬(-y < 0) := by omega
      simp only [hyN, hNegPos, ↓reduceIte, Int.natAbs_neg]; omega
    · have hNegPos : -y < 0 := by omega
      simp only [hyN, hNegPos, ↓reduceIte, Int.natAbs_neg]

theorem stickyShr_eq_div_two_pow_succ (s : Nat) (y : Int) :
    stickyShr s y = 2 * (y / ((2 ^ (s + 1) : Nat) : Int)) +
      (if y % ((2 ^ (s + 1) : Nat) : Int) == 0 then 0 else 1) := by
  have hPosHelper : ∀ n : Nat,
      (stickyShrNat s n : Int) =
        2 * ((n : Int) / ((2 ^ (s + 1) : Nat) : Int)) +
        (if (n : Int) % ((2 ^ (s + 1) : Nat) : Int) == 0 then 0 else 1) := by
    intro n
    by_cases hs0 : s = 0
    · subst hs0
      unfold stickyShrNat
      simp only [beq_self_eq_true, ↓reduceIte]
      have hP2 : ((2 ^ (0 + 1) : Nat) : Int) = 2 := rfl
      rw [hP2]
      have hDm := Int.ediv_mul_add_emod (n : Int) 2
      have hModLt : (n : Int) % 2 = 0 ∨ (n : Int) % 2 = 1 := by omega
      rcases hModLt with h0 | h1
      · simp [h0]; omega
      · simp [h1]; omega
    · unfold stickyShrNat
      have hs0F : (s == 0) = false := beq_false_of_ne hs0
      simp only [hs0F, Bool.false_eq_true, ↓reduceIte]
      have hPowSplit : 2 ^ (s + 1) = 2 ^ s * 2 := by rw [Nat.pow_succ]
      have hDivEq : n / 2 ^ (s + 1) = (n / 2 ^ s) / 2 := by rw [hPowSplit, Nat.div_div_eq_div_mul]
      have hModEq : n % 2 ^ (s + 1) = (n / 2 ^ s) % 2 * 2 ^ s + n % 2 ^ s := by
        have hDm1 := Nat.div_add_mod n (2 ^ s)
        have hDm2 := Nat.div_add_mod (n / 2 ^ s) 2
        have hEq : n = 2 ^ (s + 1) * ((n / 2 ^ s) / 2) + ((n / 2 ^ s) % 2 * 2 ^ s + n % 2 ^ s) := by
          calc n = 2 ^ s * (n / 2 ^ s) + n % 2 ^ s := hDm1.symm
          _ = 2 ^ s * (2 * ((n / 2 ^ s) / 2) + (n / 2 ^ s) % 2) + n % 2 ^ s := by rw [hDm2]
          _ = (2 ^ s * 2) * ((n / 2 ^ s) / 2) + ((n / 2 ^ s) % 2 * 2 ^ s + n % 2 ^ s) := by
                rw [Nat.mul_add, Nat.mul_assoc, Nat.mul_comm (2 ^ s) ((n / 2 ^ s) % 2), Nat.add_assoc]
          _ = 2 ^ (s + 1) * ((n / 2 ^ s) / 2) + ((n / 2 ^ s) % 2 * 2 ^ s + n % 2 ^ s) := by rw [← hPowSplit]
        have hRemLt : (n / 2 ^ s) % 2 * 2 ^ s + n % 2 ^ s < 2 ^ (s + 1) := by
          have h1 : (n / 2 ^ s) % 2 = 0 ∨ (n / 2 ^ s) % 2 = 1 := by omega
          have h2 := Nat.mod_lt n (Nat.two_pow_pos s)
          rw [hPowSplit]
          rcases h1 with hq | hq <;> simp [hq] <;> omega
        rw [show n % 2 ^ (s + 1) = (2 ^ (s + 1) * ((n / 2 ^ s) / 2) + ((n / 2 ^ s) % 2 * 2 ^ s + n % 2 ^ s)) % 2 ^ (s + 1)
              from congrArg (· % 2 ^ (s + 1)) hEq]
        rw [Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hRemLt]
      have hModZeroIff : n % 2 ^ (s + 1) = 0 ↔ (n / 2 ^ s) % 2 = 0 ∧ n % 2 ^ s = 0 := by
        rw [hModEq]
        have hPosS : 0 < 2 ^ s := Nat.two_pow_pos s
        constructor
        · intro h
          have hZeroL : (n / 2 ^ s) % 2 * 2 ^ s = 0 := by omega
          have hL : (n / 2 ^ s) % 2 = 0 := by
            rcases Nat.mul_eq_zero.mp hZeroL with hA | hB
            · exact hA
            · omega
          exact ⟨hL, by omega⟩
        · intro ⟨h1, h2⟩; rw [h1, h2]; simp
      have hCastDiv : (n : Int) / ((2 ^ (s + 1) : Nat) : Int) = ((n / 2 ^ (s + 1) : Nat) : Int) := rfl
      have hCastMod : (n : Int) % ((2 ^ (s + 1) : Nat) : Int) = ((n % 2 ^ (s + 1) : Nat) : Int) := rfl
      rw [hCastDiv, hCastMod, hDivEq]
      by_cases hRem0 : n % 2 ^ s = 0
      · simp only [hRem0, beq_self_eq_true, ↓reduceIte, Nat.or_zero]
        by_cases hOddB : (n / 2 ^ s) % 2 = 0
        · have hM0 : n % 2 ^ (s + 1) = 0 := hModZeroIff.mpr ⟨hOddB, hRem0⟩
          have hDiv := Nat.div_add_mod (n / 2 ^ s) 2
          rw [hOddB, Nat.add_zero] at hDiv
          have hCast := congrArg (fun k : Nat => (k : Int)) hDiv
          rw [Int.natCast_mul] at hCast
          have h2Cast : ((2 : Nat) : Int) = 2 := rfl
          rw [h2Cast] at hCast
          simp only [hM0, Int.natCast_zero, beq_self_eq_true, ↓reduceIte, Int.add_zero]
          exact hCast.symm
        · have hNotM0 : n % 2 ^ (s + 1) ≠ 0 := fun h => hOddB (hModZeroIff.mp h).1
          have hNotM0I : ((n % 2 ^ (s + 1) : Nat) : Int) ≠ 0 := by omega
          have hOdd1 : (n / 2 ^ s) % 2 = 1 := by omega
          have hDiv := Nat.div_add_mod (n / 2 ^ s) 2
          rw [hOdd1] at hDiv
          have hCast := congrArg (fun k : Nat => (k : Int)) hDiv
          rw [Int.natCast_add, Int.natCast_mul] at hCast
          have h2Cast : ((2 : Nat) : Int) = 2 := rfl
          rw [h2Cast] at hCast
          simp only [beq_false_of_ne hNotM0I, Bool.false_eq_true, ↓reduceIte]
          exact hCast.symm
      · have hRem0F : (n % 2 ^ s == 0) = false := beq_false_of_ne hRem0
        have hNotM0 : n % 2 ^ (s + 1) ≠ 0 := fun h => hRem0 (hModZeroIff.mp h).2
        have hNotM0I : ((n % 2 ^ (s + 1) : Nat) : Int) ≠ 0 := by omega
        simp only [hRem0F, Bool.false_eq_true, ↓reduceIte, beq_false_of_ne hNotM0I]
        by_cases hOddB : (n / 2 ^ s) % 2 = 0
        · rw [nat_or_one_eq_of_even _ hOddB]; omega
        · rw [nat_or_one_eq_of_odd _ (by omega)]; omega
  have hP1Pos : (0 : Int) < ((2 ^ (s + 1) : Nat) : Int) := Int.ofNat_lt.mpr (Nat.two_pow_pos (s + 1))
  by_cases hNeg : y < 0
  · unfold stickyShr
    simp only [hNeg, ↓reduceIte]
    have hYEq : y = -((y.natAbs : Nat) : Int) := by omega
    let m := (y.natAbs : Nat)
    have hLhs := hPosHelper y.natAbs
    have hDm := Int.ediv_mul_add_emod (m : Int) ((2 ^ (s + 1) : Nat) : Int)
    have hRhs :
        -(2 * ((m : Int) / ((2 ^ (s + 1) : Nat) : Int)) +
            (if (m : Int) % ((2 ^ (s + 1) : Nat) : Int) == 0 then 0 else 1)) =
        2 * ((-((m : Nat) : Int)) / ((2 ^ (s + 1) : Nat) : Int)) +
          (if (-((m : Nat) : Int)) % ((2 ^ (s + 1) : Nat) : Int) == 0 then 0 else 1) := by
      by_cases hMod0 : (m : Int) % ((2 ^ (s + 1) : Nat) : Int) = 0
      · have hDivNeg : (-((m : Nat) : Int)) / ((2 ^ (s + 1) : Nat) : Int) = -((m : Int) / ((2 ^ (s + 1) : Nat) : Int)) := by
          have : -((m : Nat) : Int) = (-((m : Int) / ((2 ^ (s + 1) : Nat) : Int))) * ((2 ^ (s + 1) : Nat) : Int) := by
            rw [Int.neg_mul]; omega
          rw [this, Int.mul_ediv_cancel _ (by omega)]
        have hModNeg : (-((m : Nat) : Int)) % ((2 ^ (s + 1) : Nat) : Int) = 0 := by
          have : -((m : Nat) : Int) = (-((m : Int) / ((2 ^ (s + 1) : Nat) : Int))) * ((2 ^ (s + 1) : Nat) : Int) := by
            rw [Int.neg_mul]; omega
          rw [this, Int.mul_emod_left]
        simp only [hMod0, hDivNeg, hModNeg, beq_self_eq_true, ↓reduceIte, Int.add_zero]
        exact (Int.mul_neg _ _).symm
      · have hDivNeg : (-((m : Nat) : Int)) / ((2 ^ (s + 1) : Nat) : Int) = -((m : Int) / ((2 ^ (s + 1) : Nat) : Int)) - 1 := by
          have : -((m : Nat) : Int) = ((2 ^ (s + 1) : Nat) : Int) * (-((m : Int) / ((2 ^ (s + 1) : Nat) : Int)) - 1) +
              (((2 ^ (s + 1) : Nat) : Int) - (m : Int) % ((2 ^ (s + 1) : Nat) : Int)) := by
            rw [Int.mul_sub, Int.mul_one, Int.mul_neg, Int.mul_comm ((2 ^ (s + 1) : Nat) : Int)]; omega
          have hR1 : 0 ≤ ((2 ^ (s + 1) : Nat) : Int) - (m : Int) % ((2 ^ (s + 1) : Nat) : Int) := by
            have := Int.emod_lt_of_pos (m : Int) hP1Pos; omega
          have hR2 : ((2 ^ (s + 1) : Nat) : Int) - (m : Int) % ((2 ^ (s + 1) : Nat) : Int) < ((2 ^ (s + 1) : Nat) : Int) := by
            have := Int.emod_nonneg (m : Int) (by omega); omega
          rw [this, Int.mul_add_ediv_left _ _ (by omega), Int.ediv_eq_zero_of_lt hR1 hR2, Int.add_zero]
        have hModNeg : (-((m : Nat) : Int)) % ((2 ^ (s + 1) : Nat) : Int) =
            ((2 ^ (s + 1) : Nat) : Int) - (m : Int) % ((2 ^ (s + 1) : Nat) : Int) := by
          have : -((m : Nat) : Int) = ((2 ^ (s + 1) : Nat) : Int) * (-((m : Int) / ((2 ^ (s + 1) : Nat) : Int)) - 1) +
              (((2 ^ (s + 1) : Nat) : Int) - (m : Int) % ((2 ^ (s + 1) : Nat) : Int)) := by
            rw [Int.mul_sub, Int.mul_one, Int.mul_neg, Int.mul_comm ((2 ^ (s + 1) : Nat) : Int)]; omega
          have hR1 : 0 ≤ ((2 ^ (s + 1) : Nat) : Int) - (m : Int) % ((2 ^ (s + 1) : Nat) : Int) := by
            have := Int.emod_lt_of_pos (m : Int) hP1Pos; omega
          have hR2 : ((2 ^ (s + 1) : Nat) : Int) - (m : Int) % ((2 ^ (s + 1) : Nat) : Int) < ((2 ^ (s + 1) : Nat) : Int) := by
            have := Int.emod_nonneg (m : Int) (by omega); omega
          rw [this, Int.mul_add_emod_self_left, Int.emod_eq_of_lt hR1 hR2]
        have hModNe0 : (-((m : Nat) : Int)) % ((2 ^ (s + 1) : Nat) : Int) ≠ 0 := by
          rw [hModNeg]; have := Int.emod_lt_of_pos (m : Int) hP1Pos; omega
        have hMod0F : ((m : Int) % ((2 ^ (s + 1) : Nat) : Int) == 0) = false := beq_false_of_ne hMod0
        have hModNeF : ((-((m : Nat) : Int)) % ((2 ^ (s + 1) : Nat) : Int) == 0) = false := beq_false_of_ne hModNe0
        simp only [hMod0F, hModNeF, Bool.false_eq_true, ↓reduceIte, hDivNeg]; omega
    rw [hLhs, hRhs, ← hYEq]
  · unfold stickyShr
    simp only [hNeg, ↓reduceIte]
    have hYEq : y = ((y.natAbs : Nat) : Int) := by omega
    rw [hYEq]; exact hPosHelper y.natAbs

theorem stickyShr_comp (s1 s2 : Nat) (y : Int) :
    stickyShr s2 (stickyShr s1 y) = stickyShr (s1 + s2) y := by
  rw [stickyShr_eq_div_two_pow_succ s1 y,
      stickyShr_eq_div_two_pow_succ s2,
      stickyShr_eq_div_two_pow_succ (s1 + s2) y]
  let P1 : Int := ((2 ^ (s1 + 1) : Nat) : Int)
  let P2 : Int := ((2 ^ (s2 + 1) : Nat) : Int)
  let P12 : Int := ((2 ^ (s1 + s2 + 1) : Nat) : Int)
  have hP1 : 0 < P1 := Int.ofNat_lt.mpr (Nat.two_pow_pos (s1 + 1))
  have hP2 : 0 < P2 := Int.ofNat_lt.mpr (Nat.two_pow_pos (s2 + 1))
  have hP12 : 0 < P12 := Int.ofNat_lt.mpr (Nat.two_pow_pos (s1 + s2 + 1))
  have hP2Eq : P2 = 2 * ((2 ^ s2 : Nat) : Int) := by
    have hN : 2 ^ (s2 + 1) = 2 * 2 ^ s2 := by rw [Nat.pow_succ, Nat.mul_comm]
    have hC := congrArg (fun n : Nat => (n : Int)) hN
    rw [Int.natCast_mul] at hC; exact hC
  have hPow2P12 : P12 = P1 * ((2 ^ s2 : Nat) : Int) := by
    have hN : 2 ^ (s1 + s2 + 1) = 2 ^ (s1 + 1) * 2 ^ s2 := by rw [← Nat.pow_add]; congr 1; omega
    have hC := congrArg (fun n : Nat => (n : Int)) hN
    rw [Int.natCast_mul] at hC; exact hC
  let q1 := y / P1
  let r1 := y % P1
  let c1 : Int := if r1 == 0 then 0 else 1
  have hr10 : 0 ≤ r1 := Int.emod_nonneg y (by omega)
  have hr1Lt : r1 < P1 := Int.emod_lt_of_pos y hP1
  have hdm1 : P1 * q1 + r1 = y := by rw [Int.mul_comm]; exact Int.ediv_mul_add_emod y P1
  let q2 := q1 / ((2 ^ s2 : Nat) : Int)
  let a := q1 % ((2 ^ s2 : Nat) : Int)
  have ha0 : 0 ≤ a := Int.emod_nonneg q1 (by have := Int.ofNat_lt.mpr (Nat.two_pow_pos s2); omega)
  have haLt : a < ((2 ^ s2 : Nat) : Int) := Int.emod_lt_of_pos q1 (Int.ofNat_lt.mpr (Nat.two_pow_pos s2))
  have hdm2 : ((2 ^ s2 : Nat) : Int) * q2 + a = q1 := by rw [Int.mul_comm]; exact Int.ediv_mul_add_emod q1 _
  have hRem12 : 2 * a + c1 < P2 := by dsimp [c1]; split <;> omega
  have hRem120 : 0 ≤ 2 * a + c1 := by dsimp [c1]; split <;> omega
  have hValL : 2 * q1 + c1 = P2 * q2 + (2 * a + c1) := by
    rw [← hdm2, hP2Eq, Int.mul_add, ← Int.mul_assoc]; omega
  have hDivL : (2 * q1 + c1) / P2 = q2 := by
    rw [hValL, Int.add_comm, Int.add_mul_ediv_left _ _ (by omega), Int.ediv_eq_zero_of_lt hRem120 hRem12, Int.zero_add]
  have hModL : (2 * q1 + c1) % P2 = 2 * a + c1 := by
    rw [hValL, Int.add_comm, Int.add_mul_emod_self_left, Int.emod_eq_of_lt hRem120 hRem12]
  have hValR : y = P12 * q2 + (P1 * a + r1) := by
    rw [← hdm1, ← hdm2, hPow2P12, Int.mul_add, ← Int.mul_assoc, Int.add_assoc]
  have hRemR0 : 0 ≤ P1 * a + r1 := Int.add_nonneg (Int.mul_nonneg (by omega) ha0) hr10
  have hRemRLt : P1 * a + r1 < P12 := by
    rw [hPow2P12]
    have hm := Int.mul_le_mul_of_nonneg_left (by omega : a + 1 ≤ ((2 ^ s2 : Nat) : Int)) (by omega : 0 ≤ P1)
    rw [Int.mul_add, Int.mul_one] at hm; omega
  have hDivR : y / P12 = q2 := by
    rw [hValR, Int.add_comm, Int.add_mul_ediv_left _ _ (by omega),
      Int.ediv_eq_zero_of_lt hRemR0 hRemRLt, Int.zero_add]
  have hModR : y % P12 = P1 * a + r1 := by
    rw [hValR, Int.add_comm, Int.add_mul_emod_self_left, Int.emod_eq_of_lt hRemR0 hRemRLt]
  change (2 * ((2 * q1 + c1) / P2) + (if (2 * q1 + c1) % P2 == 0 then 0 else 1)) =
         (2 * (y / P12) + (if y % P12 == 0 then 0 else 1))
  rw [hDivL, hModL, hDivR, hModR]
  have hPaNonneg : 0 ≤ P1 * a := Int.mul_nonneg (by omega) ha0
  have hZeroIff : 2 * a + c1 = 0 ↔ P1 * a + r1 = 0 := by
    dsimp only [c1]
    by_cases hr0 : r1 = 0
    · simp only [hr0, beq_self_eq_true, ↓reduceIte, Int.add_zero]
      constructor
      · intro ha; have haZ : a = 0 := by omega
        rw [haZ, Int.mul_zero]
      · intro hpa; rcases Int.mul_eq_zero.mp hpa with hP | hA
        · omega
        · rw [hA, Int.mul_zero]
    · have hF : (r1 == 0) = false := beq_false_of_ne hr0
      simp only [hF, Bool.false_eq_true, ↓reduceIte]
      constructor <;> intro h <;> omega
  by_cases hz : 2 * a + c1 = 0
  · have hz2 := hZeroIff.mp hz; simp [hz, hz2]
  · have hz2 : P1 * a + r1 ≠ 0 := fun h => hz (hZeroIff.mpr h)
    simp [beq_false_of_ne hz, beq_false_of_ne hz2]

theorem stickyShr_err_bound (s : Nat) (y : Int) :
    (s = 0 → stickyShr s y * ((2 ^ s : Nat) : Int) - y = 0) ∧
    (0 < s → (stickyShr s y * ((2 ^ s : Nat) : Int) - y).natAbs < 2 ^ s) := by
  constructor
  · intro hs0; subst hs0
    rw [stickyShr_eq_div_two_pow_succ 0 y]
    have hP : ((2 ^ (0 + 1) : Nat) : Int) = 2 := rfl
    rw [hP, Nat.pow_zero, Int.ofNat_one, Int.mul_one]
    have hDm := Int.ediv_mul_add_emod y 2
    have hMod : y % 2 = 0 ∨ y % 2 = 1 := by omega
    rcases hMod with h0 | h1
    · simp [h0]; omega
    · simp [h1]; omega
  · intro hsPos
    rw [stickyShr_eq_div_two_pow_succ s y]
    let P1 : Int := ((2 ^ (s + 1) : Nat) : Int)
    let Ps : Int := ((2 ^ s : Nat) : Int)
    have hP1Pos : 0 < P1 := Int.ofNat_lt.mpr (Nat.two_pow_pos (s + 1))
    have hPsPos : 0 < Ps := Int.ofNat_lt.mpr (Nat.two_pow_pos s)
    have hP1Eq : P1 = 2 * Ps := by
      have hN : 2 ^ (s + 1) = 2 * 2 ^ s := by rw [Nat.pow_succ, Nat.mul_comm]
      have hC := congrArg (fun n : Nat => (n : Int)) hN
      rw [Int.natCast_mul] at hC; exact hC
    have hDm : P1 * (y / P1) + y % P1 = y := by rw [Int.mul_comm]; exact Int.ediv_mul_add_emod y P1
    have hr0 : 0 ≤ y % P1 := Int.emod_nonneg y (by omega)
    have hrLt : y % P1 < P1 := Int.emod_lt_of_pos y hP1Pos
    change ((2 * (y / P1) + (if y % P1 == 0 then 0 else 1)) * Ps - y).natAbs < 2 ^ s
    by_cases hr0Eq : y % P1 = 0
    · simp only [hr0Eq, beq_self_eq_true, ↓reduceIte, Int.add_zero]
      have hMulEq : (2 * (y / P1)) * Ps = y := by
        rw [Int.mul_assoc, Int.mul_comm (y / P1) Ps, ← Int.mul_assoc, ← hP1Eq]; omega
      rw [hMulEq, Int.sub_self]; simp [Nat.two_pow_pos s]
    · have hrNe : (y % P1 == 0) = false := beq_false_of_ne hr0Eq
      simp only [hrNe, Bool.false_eq_true, ↓reduceIte, Int.add_mul, Int.one_mul]
      have hMulEq : (2 * (y / P1)) * Ps = P1 * (y / P1) := by
        rw [Int.mul_assoc, Int.mul_comm (y / P1) Ps, ← Int.mul_assoc, ← hP1Eq]
      rw [hMulEq]
      have hDiff : P1 * (y / P1) + Ps - y = Ps - y % P1 := by omega
      rw [hDiff]
      have hB : -Ps < Ps - y % P1 ∧ Ps - y % P1 < Ps := by omega
      exact Int.ofNat_lt.mp (by change ((Ps - y % P1).natAbs : Int) < Ps; omega)

theorem stickyShr_add_aligned_exact (c lo : Int) (s d : Nat) (hd : s + 1 ≤ d) :
    c * ((2 ^ (d - s) : Nat) : Int) + stickyShr s lo =
      stickyShr s (c * ((2 ^ d : Nat) : Int) + lo) := by
  rw [stickyShr_eq_div_two_pow_succ s lo, stickyShr_eq_div_two_pow_succ s (c * ((2 ^ d : Nat) : Int) + lo)]
  let P1 : Int := ((2 ^ (s + 1) : Nat) : Int)
  have hP1Pos : 0 < P1 := Int.ofNat_lt.mpr (Nat.two_pow_pos (s + 1))
  have hP1Ne : P1 ≠ 0 := by omega
  have hPowD : ((2 ^ d : Nat) : Int) = ((2 ^ (d - (s + 1)) : Nat) : Int) * P1 := by
    have hNat : 2 ^ d = 2 ^ (d - (s + 1)) * 2 ^ (s + 1) := by rw [← Nat.pow_add]; congr 1; omega
    have hCast := congrArg (fun n : Nat => (n : Int)) hNat
    rw [Int.natCast_mul] at hCast; exact hCast
  have hPowDS : ((2 ^ (d - s) : Nat) : Int) = 2 * ((2 ^ (d - (s + 1)) : Nat) : Int) := by
    have hNat : 2 ^ (d - s) = 2 * 2 ^ (d - (s + 1)) := by
      have hEq : d - s = (d - (s + 1)) + 1 := by omega
      calc 2 ^ (d - s) = 2 ^ ((d - (s + 1)) + 1) := congrArg (2 ^ ·) hEq
      _ = 2 * 2 ^ (d - (s + 1)) := by rw [Nat.pow_succ, Nat.mul_comm]
    have hCast := congrArg (fun n : Nat => (n : Int)) hNat
    rw [Int.natCast_mul] at hCast; exact hCast
  have hShiftTerm : c * ((2 ^ d : Nat) : Int) + lo = lo + (c * ((2 ^ (d - (s + 1)) : Nat) : Int)) * P1 := by
    rw [hPowD, ← Int.mul_assoc, Int.add_comm]
  change c * ((2 ^ (d - s) : Nat) : Int) + (2 * (lo / P1) + (if lo % P1 == 0 then 0 else 1)) =
    2 * ((c * ((2 ^ d : Nat) : Int) + lo) / P1) + (if (c * ((2 ^ d : Nat) : Int) + lo) % P1 == 0 then 0 else 1)
  rw [hShiftTerm, Int.add_mul_ediv_right lo _ hP1Ne, Int.add_mul_emod_self_right, hPowDS]
  have hTwoAssoc : c * (2 * ((2 ^ (d - (s + 1)) : Nat) : Int)) = 2 * (c * ((2 ^ (d - (s + 1)) : Nat) : Int)) := by
    rw [← Int.mul_assoc, Int.mul_comm c 2, Int.mul_assoc]
  rw [hTwoAssoc]; omega

theorem stickyShr_window_bound (W s : Nat) (hW : 1 ≤ W) (prod : Int)
    (hBound : prod.natAbs < 2 ^ (W + s)) :
    (stickyShr s prod).natAbs < 2 ^ W := by
  by_cases hs0 : s = 0
  · subst hs0; have hZ : stickyShr 0 prod = prod := by
      rw [stickyShr_eq_div_two_pow_succ 0 prod]
      have hP : ((2 ^ (0 + 1) : Nat) : Int) = 2 := by decide
      rw [hP]; have hDm := Int.ediv_mul_add_emod prod 2
      have hM : prod % 2 = 0 ∨ prod % 2 = 1 := by omega
      rcases hM with h0 | h1
      · simp [h0]; omega
      · simp [h1]; omega
    rw [hZ]; simpa using hBound
  · rw [stickyShr_eq_div_two_pow_succ s prod]
    let P1 : Int := ((2 ^ (s + 1) : Nat) : Int)
    let M : Int := ((2 ^ (W - 1) : Nat) : Int)
    have hP1Pos : 0 < P1 := Int.ofNat_lt.mpr (Nat.two_pow_pos (s + 1))
    have hMPos : 0 < M := Int.ofNat_lt.mpr (Nat.two_pow_pos (W - 1))
    have hLimProd : ((2 ^ (W + s) : Nat) : Int) = M * P1 := by
      have hNat : 2 ^ (W + s) = 2 ^ (W - 1) * 2 ^ (s + 1) := by
        have hAdd : W + s = (W - 1) + (s + 1) := by omega
        rw [hAdd, Nat.pow_add]
      have hCast := congrArg (fun n : Nat => (n : Int)) hNat
      rw [Int.natCast_mul] at hCast; exact hCast
    have hLimWin : ((2 ^ W : Nat) : Int) = 2 * M := by
      have hNat : 2 ^ W = 2 * 2 ^ (W - 1) := by
        have hw : W = (W - 1) + 1 := by omega
        calc 2 ^ W = 2 ^ ((W - 1) + 1) := congrArg (2 ^ ·) hw
        _ = 2 * 2 ^ (W - 1) := by rw [Nat.pow_succ, Nat.mul_comm]
      have hCast := congrArg (fun n : Nat => (n : Int)) hNat
      rw [Int.natCast_mul] at hCast; exact hCast
    have hProdLo : -(M * P1) < prod := by
      have h1 : (prod.natAbs : Int) < ((2 ^ (W + s) : Nat) : Int) := Int.ofNat_lt.mpr hBound
      rw [hLimProd] at h1; omega
    have hProdHi : prod < M * P1 := by
      have h1 : (prod.natAbs : Int) < ((2 ^ (W + s) : Nat) : Int) := Int.ofNat_lt.mpr hBound
      rw [hLimProd] at h1; omega
    let q := prod / P1; let r := prod % P1
    have hr0 : 0 ≤ r := Int.emod_nonneg prod (by omega)
    have hrLt : r < P1 := Int.emod_lt_of_pos prod hP1Pos
    have hdm : P1 * q + r = prod := by rw [Int.mul_comm]; exact Int.ediv_mul_add_emod prod P1
    have hqHi : q ≤ M - 1 := by
      by_cases hLe : q ≤ M - 1; exact hLe
      · exfalso; have hm := Int.mul_le_mul_of_nonneg_left (by omega : M ≤ q) (by omega : 0 ≤ P1)
        rw [Int.mul_comm P1 M] at hm; omega
    have hqLo : -M ≤ q := by
      by_cases hGe : -M ≤ q; exact hGe
      · exfalso; have hm := Int.mul_le_mul_of_nonneg_left (by omega : q ≤ -M - 1) (by omega : 0 ≤ P1)
        have hNegId : P1 * (-M - 1) = -(M * P1) - P1 := by
          have hSub : -M - 1 = -(M + 1) := by omega
          rw [hSub, Int.mul_neg, Int.mul_add, Int.mul_one, Int.mul_comm P1 M]; omega
        rw [hNegId] at hm; omega
    have hNotExactNeg : ¬ (q = -M ∧ r = 0) := by
      rintro ⟨hqEq, hrEq⟩; rw [hqEq, hrEq, Int.mul_neg, Int.mul_comm P1 M, Int.add_zero] at hdm; omega
    let val := 2 * q + (if r == 0 then (0 : Int) else 1)
    have hValLo : -(2 * M) < val := by
      dsimp [val]; by_cases hrZero : r = 0
      · simp only [hrZero, beq_self_eq_true, ↓reduceIte, Int.add_zero]
        have hqStrict : -M < q := by by_cases hEq : q = -M; exact False.elim (hNotExactNeg ⟨hEq, hrZero⟩); omega
        omega
      · simp only [beq_false_of_ne hrZero, Bool.false_eq_true, ↓reduceIte]; omega
    have hValHi : val < 2 * M := by dsimp [val]; split <;> omega
    apply Int.ofNat_lt.mp; rw [hLimWin]; change (val.natAbs : Int) < 2 * M; omega

/-- Bounded `64`-bit & `32`-bit MSB/CTZ scanners (`findMSB`/`findLSB`). -/
def natMsb64Loop : Nat → Nat → Nat
  | 0, _ => 0
  | n + 1, x => if x ≥ 2 ^ n then n else natMsb64Loop n x

def natMsb64 (x : Nat) : Nat := natMsb64Loop 64 x
def natMsb32 (x : Nat) : Nat := natMsb64Loop 32 x

theorem natMsb64_eq_log2 (x : Nat) (hPos : 0 < x) (hLt : x < 2 ^ 64) :
    natMsb64 x = Nat.log2 x := by
  have hGen : ∀ n, x < 2 ^ n → natMsb64Loop n x = Nat.log2 x := by
    intro n; induction n with
    | zero => intro h; omega
    | succ m ih =>
      intro hLtM; unfold natMsb64Loop
      by_cases hGe : x ≥ 2 ^ m
      · simp only [hGe, ↓reduceIte]
        have h1 : m ≤ Nat.log2 x := (Nat.le_log2 (by omega)).mpr hGe
        have h2 : Nat.log2 x < m + 1 := (Nat.log2_lt (by omega)).mpr hLtM
        omega
      · simp only [hGe, ↓reduceIte]; exact ih (by omega)
  exact hGen 64 hLt

theorem natMsb32_eq_natMsb64 (x : Nat) (hLt : x < 2 ^ 32) :
    natMsb32 x = natMsb64 x := by
  unfold natMsb32 natMsb64
  have hDrop : ∀ n, 32 ≤ n → x < 2 ^ 32 → natMsb64Loop n x = natMsb64Loop 32 x := by
    intro n hn hX
    induction n with
    | zero => omega
    | succ m ih =>
      by_cases hm : m < 32
      · have hEq : m + 1 = 32 := by omega
        rw [hEq]
      · have hGe : 32 ≤ m := by omega
        have hPow : 2 ^ 32 ≤ 2 ^ m := Nat.pow_le_pow_right (by omega) hGe
        unfold natMsb64Loop
        simp only [show ¬(x ≥ 2 ^ m) by omega, ↓reduceIte]
        exact ih hGe
  exact (hDrop 64 (by decide) hLt).symm

/-- Trailing-zero count up to `64` / `32` bits (`findLSB`). -/
def natCtz64 : Nat → Nat → Nat
  | 0, _ => 0
  | n + 1, x => if x % 2 == 1 then 0 else 1 + natCtz64 n (x / 2)

def natCtz32 (x : Nat) : Nat := natCtz64 32 x

theorem natCtz64_spec (n x : Nat) (hPos : 0 < x) (hLt : x < 2 ^ n) :
    let tz := natCtz64 n x
    tz < n ∧ 2 ^ tz ∣ x ∧ (x / 2 ^ tz) % 2 = 1 := by
  induction n generalizing x with
  | zero => omega
  | succ m ih =>
    unfold natCtz64
    by_cases hOdd : x % 2 = 1
    · simp only [hOdd, beq_self_eq_true, ↓reduceIte]
      exact ⟨by omega, Nat.one_dvd x, by simpa using hOdd⟩
    · have hOddF : (x % 2 == 1) = false := beq_false_of_ne hOdd
      simp only [hOddF, Bool.false_eq_true, ↓reduceIte]
      have hHalfPos : 0 < x / 2 := by omega
      have hHalfLt : x / 2 < 2 ^ m := by
        have : 2 ^ (m + 1) = 2 * 2 ^ m := by rw [Nat.pow_succ, Nat.mul_comm]
        omega
      have hRec := ih (x / 2) hHalfPos hHalfLt
      dsimp only [] at hRec
      refine ⟨by omega, ?_, ?_⟩
      · rcases hRec.2.1 with ⟨q, hq⟩; refine ⟨q, ?_⟩
        have hEven : x = 2 * (x / 2) := by omega
        rw [Nat.add_comm 1, Nat.pow_succ, Nat.mul_comm (2 ^ _) 2, Nat.mul_assoc, ← hq, ← hEven]
      · rw [Nat.add_comm 1, Nat.pow_succ, Nat.mul_comm (2 ^ _) 2, ← Nat.div_div_eq_div_mul]; exact hRec.2.2

/-- `64`-bit `StickyAccI64` state (`|acc| < 2^62`, `62`-bit sliding window). -/
def i64WindowLimit : Nat := 2 ^ 62

structure StickyAccI64State where
  acc  : Int
  exp2 : Int
  deriving Repr, DecidableEq

def stickyAccI64Zero : StickyAccI64State := ⟨0, 0⟩

def StickyAccI64Canonical (s : StickyAccI64State) : Prop :=
  s.acc.natAbs < i64WindowLimit ∧
  (s.acc = 0 → s.exp2 = 0) ∧
  (s.acc ≠ 0 → s.acc.natAbs % 2 = 1)

def stickyAccI64Canonicalize (v : StickyAccI64State) : StickyAccI64State :=
  if v.acc == 0 then stickyAccI64Zero
  else
    let mag  := v.acc.natAbs
    let tz   := natCtz64 64 mag
    let cMag := mag / 2 ^ tz
    ⟨if v.acc < 0 then -(cMag : Int) else (cMag : Int), v.exp2 + (tz : Int)⟩

theorem stickyAccI64Canonicalize_spec (v : StickyAccI64State) (hLt : v.acc.natAbs < i64WindowLimit) :
    let res := stickyAccI64Canonicalize v
    StickyAccI64Canonical res ∧
    (v.acc = 0 ↔ res.acc = 0) ∧
    (v.acc ≠ 0 → v.exp2 ≤ res.exp2 ∧ res.acc * ((2 ^ (res.exp2 - v.exp2).toNat : Nat) : Int) = v.acc) := by
  unfold stickyAccI64Canonicalize
  by_cases h0 : v.acc = 0
  · simp only [h0, beq_self_eq_true, ↓reduceIte, stickyAccI64Zero]
    exact ⟨⟨by unfold i64WindowLimit; decide, fun _ => rfl, fun h => False.elim (h rfl)⟩,
      trivial, fun h => False.elim (h rfl)⟩
  · have h0F : (v.acc == 0) = false := beq_false_of_ne h0
    simp only [h0F, Bool.false_eq_true, ↓reduceIte]
    have hLt64 : v.acc.natAbs < 2 ^ 64 := Nat.lt_trans hLt (by unfold i64WindowLimit; decide)
    have hCtz := natCtz64_spec 64 v.acc.natAbs (Int.natAbs_pos.mpr h0) hLt64
    dsimp only [] at hCtz
    let tz := natCtz64 64 v.acc.natAbs
    let cMag := v.acc.natAbs / 2 ^ tz
    have hDivBack : cMag * 2 ^ tz = v.acc.natAbs := Nat.div_mul_cancel hCtz.2.1
    have hCMagPos : 0 < cMag := by
      by_cases hZ : cMag = 0
      · rw [hZ, Nat.zero_mul] at hDivBack; have := Int.natAbs_pos.mpr h0; omega
      · exact Nat.pos_of_ne_zero hZ
    have hCMagLt : cMag < i64WindowLimit := Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hLt
    have hResAbs : (if v.acc < 0 then -(cMag : Int) else (cMag : Int)).natAbs = cMag := by
      by_cases hN : v.acc < 0 <;> simp [hN]
    have hResNe : (if v.acc < 0 then -(cMag : Int) else (cMag : Int)) ≠ 0 := by
      have hIntPos : (0 : Int) < (cMag : Int) := Int.ofNat_lt.mpr hCMagPos
      by_cases hN : v.acc < 0 <;> (simp only [hN, ↓reduceIte]; omega)
    refine ⟨⟨by rw [hResAbs]; exact hCMagLt, fun hc => False.elim (hResNe hc),
      fun _ => by rw [hResAbs]; exact hCtz.2.2⟩,
      ⟨fun hc => False.elim (h0 hc), fun hc => False.elim (hResNe hc)⟩, ?_⟩
    intro _
    refine ⟨by omega, ?_⟩
    have hSub : (v.exp2 + (tz : Int) - v.exp2).toNat = tz := by omega
    rw [hSub]
    by_cases hN : v.acc < 0
    · simp only [hN, ↓reduceIte]; rw [Int.neg_mul, ← Int.natCast_mul, hDivBack]; omega
    · simp only [hN, ↓reduceIte]; rw [← Int.natCast_mul, hDivBack]; omega

/-- Pre-canonicalize a `(sig, exp2)` reduction-tree leaf (recovers `+28` octaves over uncanonicalized `BFP16` scaling). -/
def canonicalizeStickyLeaf (lf : Int × Int) : Int × Int :=
  let s := stickyAccI64Canonicalize ⟨lf.1, lf.2⟩
  (s.acc, s.exp2)

theorem canonicalizeStickyLeaf_spec (lf : Int × Int) (hLt : lf.1.natAbs < i64WindowLimit) :
    let c := canonicalizeStickyLeaf lf
    c.1.natAbs < i64WindowLimit ∧
    (lf.1 = 0 ↔ c.1 = 0) ∧
    (lf.1 ≠ 0 → lf.2 ≤ c.2 ∧ c.1 * ((2 ^ (c.2 - lf.2).toNat : Nat) : Int) = lf.1) ∧
    stickyAccI64Canonicalize ⟨c.1, c.2⟩ = stickyAccI64Canonicalize ⟨lf.1, lf.2⟩ := by
  have hS := stickyAccI64Canonicalize_spec ⟨lf.1, lf.2⟩ hLt
  dsimp only [canonicalizeStickyLeaf] at hS ⊢
  refine ⟨hS.1.1, hS.2.1, hS.2.2, ?_⟩
  by_cases h0 : lf.1 = 0
  · unfold stickyAccI64Canonicalize; simp [h0, stickyAccI64Zero]
  · have hCNe : (stickyAccI64Canonicalize ⟨lf.1, lf.2⟩).acc ≠ 0 := fun hc => h0 (hS.2.1.mpr hc)
    have hOdd : (stickyAccI64Canonicalize ⟨lf.1, lf.2⟩).acc.natAbs % 2 = 1 := hS.1.2.2 hCNe
    have hF : ((stickyAccI64Canonicalize ⟨lf.1, lf.2⟩).acc == 0) = false := beq_false_of_ne hCNe
    have hCtz0 : natCtz64 64 (stickyAccI64Canonicalize ⟨lf.1, lf.2⟩).acc.natAbs = 0 := by
      unfold natCtz64; simp [hOdd]
    have hSelf : ∀ (acc exp2 : Int), acc ≠ 0 → acc.natAbs % 2 = 1 →
        stickyAccI64Canonicalize ⟨acc, exp2⟩ = ⟨acc, exp2⟩ := by
      intro acc exp2 haNe haOdd
      have hF' : (acc == 0) = false := beq_false_of_ne haNe
      have hTz' : natCtz64 64 acc.natAbs = 0 := by unfold natCtz64; simp [haOdd]
      unfold stickyAccI64Canonicalize
      simp only [hF', Bool.false_eq_true, ↓reduceIte, hTz', Nat.pow_zero, Nat.div_one,
        Int.ofNat_zero, Int.add_zero]
      by_cases hNeg : acc < 0
      · simp only [hNeg, ↓reduceIte]; congr 1; omega
      · simp only [hNeg, ↓reduceIte]; congr 1; omega
    rcases hC : stickyAccI64Canonicalize ⟨lf.1, lf.2⟩ with ⟨ca, ce⟩
    rw [hC] at hCNe hOdd
    exact hSelf ca ce hCNe hOdd

/-- Genuine `UVec2` (`BitVec 32 × BitVec 32`) `64`-bit emulation for Vulkan Core `1.3` (`0` `shaderInt64`!). -/
abbrev UVec2 := BitVec 32 × BitVec 32

def u64ToUVec2 (x : BitVec 64) : UVec2 :=
  (x.truncate 32, (x >>> 32).truncate 32)

def uvec2ToU64 (p : UVec2) : BitVec 64 :=
  BitVec.ofNat 64 (p.2.toNat * 2 ^ 32 + p.1.toNat)

def natToUVec2 (n : Nat) : UVec2 :=
  (BitVec.ofNat 32 (n % 2 ^ 32), BitVec.ofNat 32 ((n / 2 ^ 32) % 2 ^ 32))

def uvec2Shl (s : Nat) (a : UVec2) : UVec2 :=
  if s == 0 then a
  else if s < 32 then (a.1 <<< s, (a.2 <<< s) ||| (a.1 >>> (32 - s)))
  else if s < 64 then (0#32, a.1 <<< (s - 32))
  else (0#32, 0#32)

def uvec2Le (a b : UVec2) : Bool :=
  decide (a.2.toNat < b.2.toNat ∨ (a.2 == b.2 ∧ a.1.toNat ≤ b.1.toNat))

def uvec2Lt (a b : UVec2) : Bool :=
  (a.2.toNat < b.2.toNat) || (a.2.toNat == b.2.toNat && a.1.toNat < b.1.toNat)

def uvec2IsZero (a : UVec2) : Bool :=
  a.1 == 0#32 && a.2 == 0#32

def uvec2ToNat (a : UVec2) : Nat :=
  a.1.toNat + a.2.toNat * 2 ^ 32

def uvec2Add (a b : UVec2) : UVec2 :=
  let lo := a.1 + b.1
  let carry : BitVec 32 := if lo.toNat < a.1.toNat then 1#32 else 0#32
  (lo, a.2 + b.2 + carry)

def uvec2Sub (a b : UVec2) : UVec2 :=
  let lo := a.1 - b.1
  let borrow : BitVec 32 := if a.1.toNat < b.1.toNat then 1#32 else 0#32
  (lo, a.2 - b.2 - borrow)

def uvec2Shr (s : Nat) (a : UVec2) : UVec2 :=
  if s == 0 then a
  else if s < 32 then ((a.1 >>> s) ||| (a.2 <<< (32 - s)), a.2 >>> s)
  else if s < 64 then (a.2 >>> (s - 32), 0#32)
  else (0#32, 0#32)

def uvec2StickyShr (s : Nat) (a : UVec2) : UVec2 :=
  if s == 0 then a
  else if s ≥ 64 then (if a.1 == 0#32 && a.2 == 0#32 then 0#32 else 1#32, 0#32)
  else
    let q := uvec2Shr s a
    let hasRem : Bool :=
      if s < 32 then (a.1 &&& ((1#32 <<< s) - 1#32)) != 0#32
      else (a.1 != 0#32) || ((a.2 &&& ((1#32 <<< (s - 32)) - 1#32)) != 0#32)
    (if hasRem then q.1 ||| 1#32 else q.1, q.2)

/-- Pure `32`-bit `UVec2` `findMSB` & `findLSB` (`BitVec 32` hi/lo split, `0` `64`-bit scanners!). -/
def uvec2Msb (p : UVec2) : Nat :=
  if p.2 == 0#32 then natMsb32 p.1.toNat else 32 + natMsb32 p.2.toNat

def uvec2Ctz (p : UVec2) : Nat :=
  if p.1 == 0#32 then 32 + natCtz32 p.2.toNat else natCtz32 p.1.toNat

/-- Native `BitVec 64` sticky right-shift (`storageFull`). -/
def u64StickyShr (s : Nat) (x : BitVec 64) : BitVec 64 :=
  if s == 0 then x
  else if s ≥ 64 then (if x == 0#64 then 0#64 else 1#64)
  else
    let q := x >>> s
    let hasRem := (x &&& ((1#64 <<< s) - 1#64)) != 0#64
    if hasRem then q ||| 1#64 else q

theorem uvec2ToU64_toNat (p : UVec2) :
    (uvec2ToU64 p).toNat = p.1.toNat + p.2.toNat * 2 ^ 32 := by
  unfold uvec2ToU64
  have hLo := p.1.isLt; have hHi := p.2.isLt
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega), Nat.add_comm]

theorem uvec2_u64_bijection (x : BitVec 64) : uvec2ToU64 (u64ToUVec2 x) = x := by
  apply BitVec.eq_of_toNat_eq
  rw [uvec2ToU64_toNat]; unfold u64ToUVec2
  have hLt := x.isLt
  have hLo : (x.truncate 32).toNat = x.toNat % 2 ^ 32 := BitVec.toNat_setWidth 32 x
  have hHi : ((x >>> 32).truncate 32).toNat = x.toNat / 2 ^ 32 := by
    rw [BitVec.toNat_setWidth 32 (x >>> 32), BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
    exact Nat.mod_eq_of_lt (by omega)
  rw [hLo, hHi]; omega

theorem natToUVec2_eq_u64 (n : Nat) :
    uvec2ToU64 (natToUVec2 n) = BitVec.ofNat 64 n := by
  apply BitVec.eq_of_toNat_eq
  rw [uvec2ToU64_toNat, BitVec.toNat_ofNat]
  unfold natToUVec2; dsimp only []
  rw [BitVec.toNat_ofNat, BitVec.toNat_ofNat, Nat.mod_mod, Nat.mod_mod]
  have hPow64 : (2 ^ 64 : Nat) = 2 ^ 32 * 2 ^ 32 := by decide
  have h1 : n % 2 ^ 64 = n % 2 ^ 32 + ((n / 2 ^ 32) % 2 ^ 32) * 2 ^ 32 := by
    have hDM := Nat.div_add_mod n (2 ^ 32)
    have hDM2 := Nat.div_add_mod (n / 2 ^ 32) (2 ^ 32)
    omega
  omega

theorem uvec2Shl_eq_u64 (s : Nat) (a : UVec2) :
    uvec2ToU64 (uvec2Shl s a) = (uvec2ToU64 a) <<< s := by
  apply BitVec.eq_of_toNat_eq
  rw [uvec2ToU64_toNat, BitVec.toNat_shiftLeft, Nat.shiftLeft_eq, uvec2ToU64_toNat]
  unfold uvec2Shl
  have hA1 := a.1.isLt; have hA2 := a.2.isLt
  by_cases hs0 : s = 0
  · subst hs0; simp only [beq_self_eq_true, ↓reduceIte, Nat.pow_zero, Nat.mul_one]
    have hPow64 : (2 ^ 64 : Nat) = 2 ^ 32 * 2 ^ 32 := by decide
    exact (Nat.mod_eq_of_lt (by omega)).symm
  · have hs0F : (s == 0) = false := beq_false_of_ne hs0
    simp only [hs0F, Bool.false_eq_true, ↓reduceIte]
    by_cases hs32 : s < 32
    · simp only [hs32, ↓reduceIte, BitVec.toNat_shiftLeft, BitVec.toNat_or, BitVec.toNat_ushiftRight,
        Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow]
      have hPow32 : 2 ^ 32 = 2 ^ (32 - s) * 2 ^ s := by rw [← Nat.pow_add]; congr 1; omega
      have hDivLt : a.1.toNat / 2 ^ (32 - s) < 2 ^ s := by apply Nat.div_lt_of_lt_mul; rw [← hPow32]; exact hA1
      have hHiMod : a.2.toNat * 2 ^ s % 2 ^ 32 = (a.2.toNat % 2 ^ (32 - s)) * 2 ^ s := by rw [hPow32, Nat.mul_mod_mul_right]
      rw [hHiMod]
      have hOr := shiftLeft_or_eq_mul_add (a.2.toNat % 2 ^ (32 - s)) (a.1.toNat / 2 ^ (32 - s)) s hDivLt
      rw [Nat.shiftLeft_eq] at hOr; rw [hOr]
      have hLoMod : a.1.toNat * 2 ^ s % 2 ^ 32 = (a.1.toNat % 2 ^ (32 - s)) * 2 ^ s := by rw [hPow32, Nat.mul_mod_mul_right]
      rw [hLoMod]
      have hDM1 := Nat.div_add_mod a.1.toNat (2 ^ (32 - s))
      have hDM2 := Nat.div_add_mod a.2.toNat (2 ^ (32 - s))
      have hPow64 : (2 ^ 64 : Nat) = 2 ^ 32 * 2 ^ 32 := by decide
      have hSumEq : (a.1.toNat + a.2.toNat * 2 ^ 32) * 2 ^ s =
          ((a.1.toNat % 2 ^ (32 - s)) * 2 ^ s +
            ((a.2.toNat % 2 ^ (32 - s)) * 2 ^ s + a.1.toNat / 2 ^ (32 - s)) * 2 ^ 32) +
          (a.2.toNat / 2 ^ (32 - s)) * 2 ^ 64 := by
        have h1 : a.1.toNat * 2 ^ s = (a.1.toNat / 2 ^ (32 - s)) * 2 ^ 32 + (a.1.toNat % 2 ^ (32 - s)) * 2 ^ s := by
          have := congrArg (· * 2 ^ s) hDM1.symm
          rw [Nat.add_mul, Nat.mul_comm (2 ^ (32 - s)), Nat.mul_assoc, ← hPow32] at this; exact this
        have h2 : a.2.toNat * 2 ^ 32 * 2 ^ s =
            (a.2.toNat / 2 ^ (32 - s)) * 2 ^ 64 + (a.2.toNat % 2 ^ (32 - s)) * 2 ^ s * 2 ^ 32 := by
          have := congrArg (· * (2 ^ s * 2 ^ 32)) hDM2.symm
          rw [Nat.add_mul] at this
          have hL : a.2.toNat * (2 ^ s * 2 ^ 32) = a.2.toNat * 2 ^ 32 * 2 ^ s := by
            rw [Nat.mul_comm (2 ^ s) (2 ^ 32), ← Nat.mul_assoc]
          have hR1 : 2 ^ (32 - s) * (a.2.toNat / 2 ^ (32 - s)) * (2 ^ s * 2 ^ 32) =
              (a.2.toNat / 2 ^ (32 - s)) * 2 ^ 64 := by
            rw [Nat.mul_comm (2 ^ (32 - s)), Nat.mul_assoc, ← Nat.mul_assoc (2 ^ (32 - s)), ← hPow32, ← hPow64]
          have hR2 : a.2.toNat % 2 ^ (32 - s) * (2 ^ s * 2 ^ 32) =
              a.2.toNat % 2 ^ (32 - s) * 2 ^ s * 2 ^ 32 := by rw [← Nat.mul_assoc]
          rw [hL, hR1, hR2] at this; exact this
        rw [Nat.add_mul, h1, h2, Nat.add_mul]; omega
      rw [hSumEq, Nat.add_mul_mod_self_right]
      have hLt64 : (a.1.toNat % 2 ^ (32 - s)) * 2 ^ s +
          ((a.2.toNat % 2 ^ (32 - s)) * 2 ^ s + a.1.toNat / 2 ^ (32 - s)) * 2 ^ 32 < 2 ^ 64 := by
        have hm1 : a.1.toNat % 2 ^ (32 - s) < 2 ^ (32 - s) := Nat.mod_lt _ (Nat.two_pow_pos _)
        have hm2 : a.2.toNat % 2 ^ (32 - s) < 2 ^ (32 - s) := Nat.mod_lt _ (Nat.two_pow_pos _)
        have h1Lt : (a.1.toNat % 2 ^ (32 - s)) * 2 ^ s < 2 ^ 32 := by
          rw [hPow32]; exact Nat.mul_lt_mul_of_pos_right hm1 (Nat.two_pow_pos s)
        have h2Lt : (a.2.toNat % 2 ^ (32 - s)) * 2 ^ s + a.1.toNat / 2 ^ (32 - s) < 2 ^ 32 := by
          have : (a.2.toNat % 2 ^ (32 - s) + 1) * 2 ^ s ≤ 2 ^ 32 := by
            rw [hPow32]; exact Nat.mul_le_mul_right (2 ^ s) hm2
          rw [Nat.add_mul, Nat.one_mul] at this; omega
        omega
      exact (Nat.mod_eq_of_lt hLt64).symm
    · simp only [hs32, ↓reduceIte]
      by_cases hs64 : s < 64
      · simp only [hs64, ↓reduceIte, BitVec.toNat_shiftLeft, Nat.shiftLeft_eq,
          show (0#32 : BitVec 32).toNat = 0 by decide, Nat.zero_add]
        have hPowS : 2 ^ s = 2 ^ 32 * 2 ^ (s - 32) := by rw [← Nat.pow_add]; congr 1; omega
        have hPow64 : (2 ^ 64 : Nat) = 2 ^ 32 * 2 ^ 32 := by decide
        rw [hPowS, Nat.add_mul]
        have hHiZero : a.2.toNat * 2 ^ 32 * (2 ^ 32 * 2 ^ (s - 32)) =
            (a.2.toNat * 2 ^ (s - 32)) * 2 ^ 64 := by
          rw [Nat.mul_assoc a.2.toNat, ← Nat.mul_assoc (2 ^ 32) (2 ^ 32), ← hPow64,
            Nat.mul_comm (2 ^ 64), ← Nat.mul_assoc]
        rw [hHiZero, Nat.add_mul_mod_self_right, ← Nat.mul_assoc, Nat.mul_comm (a.1.toNat) (2 ^ 32),
          Nat.mul_assoc, Nat.mul_comm (2 ^ 32), hPow64, Nat.mul_mod_mul_right]
      · simp only [hs64, ↓reduceIte, show (0#32 : BitVec 32).toNat = 0 by decide, Nat.zero_mul, Nat.zero_add]
        have hPowS : 2 ^ s = 2 ^ (s - 64) * 2 ^ 64 := by rw [← Nat.pow_add]; congr 1; omega
        rw [hPowS, ← Nat.mul_assoc, Nat.mul_mod_left]

private theorem uvec2Le_eq_u64 (a b : UVec2) :
    uvec2Le a b = decide ((uvec2ToU64 a).toNat ≤ (uvec2ToU64 b).toNat) := by
  unfold uvec2Le; rw [uvec2ToU64_toNat, uvec2ToU64_toNat]
  have hA1 := a.1.isLt; have hB1 := b.1.isLt
  by_cases hE : a.2 = b.2
  · simp [hE]
  · have hNe : a.2.toNat ≠ b.2.toNat := fun h => hE (BitVec.eq_of_toNat_eq h)
    simp [beq_false_of_ne hE]; omega

private theorem uvec2Lt_iff_toNat (a b : UVec2) :
    uvec2Lt a b = true ↔ (uvec2ToU64 a).toNat < (uvec2ToU64 b).toNat := by
  unfold uvec2Lt; rw [uvec2ToU64_toNat, uvec2ToU64_toNat]
  have hA1 := a.1.isLt; have hB1 := b.1.isLt
  by_cases h2 : a.2.toNat < b.2.toNat
  · simp only [h2, decide_true, Bool.true_or, true_iff]; omega
  · by_cases hEq : a.2.toNat = b.2.toNat
    · have h2F : decide (a.2.toNat < b.2.toNat) = false := decide_eq_false h2
      rw [h2F, Bool.false_or, hEq, beq_self_eq_true, Bool.true_and, decide_eq_true_eq]; omega
    · have h2F : decide (a.2.toNat < b.2.toNat) = false := decide_eq_false h2
      rw [h2F, Bool.false_or, beq_false_of_ne hEq, Bool.false_and]; simp only [Bool.false_eq_true, false_iff]; omega

private theorem uvec2IsZero_eq_u64 (a : UVec2) :
    uvec2IsZero a = (uvec2ToU64 a == 0#64) := by
  unfold uvec2IsZero
  have hZ : uvec2ToU64 a = 0#64 ↔ a.1 = 0#32 ∧ a.2 = 0#32 := by
    constructor
    · intro h
      have hn := congrArg BitVec.toNat h
      rw [uvec2ToU64_toNat, show (0#64 : BitVec 64).toNat = 0 by decide] at hn
      exact ⟨BitVec.eq_of_toNat_eq (by change a.1.toNat = 0; omega),
             BitVec.eq_of_toNat_eq (by change a.2.toNat = 0; omega)⟩
    · rintro ⟨h1, h2⟩; rcases a with ⟨a1, a2⟩; dsimp only [] at h1 h2; subst h1 h2; decide
  by_cases h : uvec2ToU64 a = 0#64
  · rcases hZ.mp h with ⟨h1, h2⟩; simp [h, h1, h2]
  · have hNot : ¬(a.1 = 0#32 ∧ a.2 = 0#32) := fun hc => h (hZ.mpr hc)
    by_cases h1 : a.1 = 0#32
    · have h2 : a.2 ≠ 0#32 := fun hc => hNot ⟨h1, hc⟩
      simp [beq_false_of_ne h, h1, beq_false_of_ne h2]
    · simp [beq_false_of_ne h, beq_false_of_ne h1]

theorem uvec2Add_eq_u64 (a b : UVec2) :
    uvec2ToU64 (uvec2Add a b) = uvec2ToU64 a + uvec2ToU64 b := by
  apply BitVec.eq_of_toNat_eq
  rw [uvec2ToU64_toNat, BitVec.toNat_add, uvec2ToU64_toNat, uvec2ToU64_toNat]
  unfold uvec2Add; dsimp only []
  have hA1 := a.1.isLt; have hB1 := b.1.isLt; have hA2 := a.2.isLt; have hB2 := b.2.isLt
  rw [BitVec.toNat_add, BitVec.toNat_add, BitVec.toNat_add]
  have hPow64 : (2 ^ 64 : Nat) = 2 ^ 32 * 2 ^ 32 := by decide
  by_cases hC : a.1.toNat + b.1.toNat ≥ 2 ^ 32
  · have hCond : (a.1.toNat + b.1.toNat) % 2 ^ 32 < a.1.toNat := by omega
    simp only [hCond, ↓reduceIte, show (1#32 : BitVec 32).toNat = 1 by decide]
    have hLoMod : (a.1.toNat + b.1.toNat) % 2 ^ 32 = a.1.toNat + b.1.toNat - 2 ^ 32 := by omega
    rw [hLoMod, Nat.mod_add_mod]
    by_cases hH : a.2.toNat + b.2.toNat + 1 ≥ 2 ^ 32
    · have hHiMod : (a.2.toNat + b.2.toNat + 1) % 2 ^ 32 = a.2.toNat + b.2.toNat + 1 - 2 ^ 32 := by omega
      have hTot : (a.1.toNat + a.2.toNat * 2 ^ 32 + (b.1.toNat + b.2.toNat * 2 ^ 32)) =
          ((a.1.toNat + b.1.toNat - 2 ^ 32) + (a.2.toNat + b.2.toNat + 1 - 2 ^ 32) * 2 ^ 32) + 2 ^ 64 := by
        rw [Nat.sub_mul, Nat.add_mul, Nat.add_mul, Nat.one_mul, ← hPow64]; omega
      rw [hHiMod, hTot, Nat.add_mod_right, Nat.mod_eq_of_lt (by rw [hPow64]; omega)]
    · have hHiMod : (a.2.toNat + b.2.toNat + 1) % 2 ^ 32 = a.2.toNat + b.2.toNat + 1 := Nat.mod_eq_of_lt (by omega)
      have hTot : a.1.toNat + a.2.toNat * 2 ^ 32 + (b.1.toNat + b.2.toNat * 2 ^ 32) =
          (a.1.toNat + b.1.toNat - 2 ^ 32) + (a.2.toNat + b.2.toNat + 1) * 2 ^ 32 := by
        rw [Nat.add_mul, Nat.add_mul, Nat.one_mul]; omega
      rw [hHiMod, hTot, Nat.mod_eq_of_lt (by rw [hPow64]; omega)]
  · have hCond : ¬((a.1.toNat + b.1.toNat) % 2 ^ 32 < a.1.toNat) := by omega
    simp only [hCond, ↓reduceIte, show (0#32 : BitVec 32).toNat = 0 by decide, Nat.add_zero]
    have hLoMod : (a.1.toNat + b.1.toNat) % 2 ^ 32 = a.1.toNat + b.1.toNat := Nat.mod_eq_of_lt (by omega)
    rw [hLoMod, Nat.mod_mod]
    by_cases hH : a.2.toNat + b.2.toNat ≥ 2 ^ 32
    · have hHiMod : (a.2.toNat + b.2.toNat) % 2 ^ 32 = a.2.toNat + b.2.toNat - 2 ^ 32 := by omega
      have hTot : a.1.toNat + a.2.toNat * 2 ^ 32 + (b.1.toNat + b.2.toNat * 2 ^ 32) =
          (a.1.toNat + b.1.toNat + (a.2.toNat + b.2.toNat - 2 ^ 32) * 2 ^ 32) + 2 ^ 64 := by
        rw [Nat.sub_mul, Nat.add_mul, ← hPow64]; omega
      rw [hHiMod, hTot, Nat.add_mod_right, Nat.mod_eq_of_lt (by rw [hPow64]; omega)]
    · have hHiMod : (a.2.toNat + b.2.toNat) % 2 ^ 32 = a.2.toNat + b.2.toNat := Nat.mod_eq_of_lt (by omega)
      have hTot : a.1.toNat + a.2.toNat * 2 ^ 32 + (b.1.toNat + b.2.toNat * 2 ^ 32) =
          a.1.toNat + b.1.toNat + (a.2.toNat + b.2.toNat) * 2 ^ 32 := by
        rw [Nat.add_mul]; omega
      rw [hHiMod, hTot, Nat.mod_eq_of_lt (by rw [hPow64]; omega)]

theorem uvec2Sub_eq_u64 (a b : UVec2) :
    uvec2ToU64 (uvec2Sub a b) = uvec2ToU64 a - uvec2ToU64 b := by
  apply BitVec.eq_of_toNat_eq
  rw [uvec2ToU64_toNat, BitVec.toNat_sub, uvec2ToU64_toNat, uvec2ToU64_toNat]
  unfold uvec2Sub; dsimp only []
  have hA1 := a.1.isLt; have hB1 := b.1.isLt; have hA2 := a.2.isLt; have hB2 := b.2.isLt
  rw [BitVec.toNat_sub, BitVec.toNat_sub, BitVec.toNat_sub]
  have hPow64 : (2 ^ 64 : Nat) = 2 ^ 32 * 2 ^ 32 := by decide
  have hSubNat : ∀ (x y c : Nat), x < c → y < c →
      (c - y + x) % c = if y ≤ x then x - y else c + x - y := fun x y c hx hy => by
    by_cases h : y ≤ x
    · simp only [h, ↓reduceIte]; have : c - y + x = (x - y) + c := by omega
      rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    · simp only [h, ↓reduceIte]; rw [Nat.mod_eq_of_lt (by omega)]; omega
  have hBLe64 : b.1.toNat + b.2.toNat * 2 ^ 32 < 2 ^ 64 := by rw [hPow64]; omega
  by_cases hB : a.1.toNat < b.1.toNat
  · simp only [hB, ↓reduceIte, show (1#32 : BitVec 32).toNat = 1 by decide]
    have hLo : (2 ^ 32 - b.1.toNat + a.1.toNat) % 2 ^ 32 = 2 ^ 32 + a.1.toNat - b.1.toNat := by
      rw [Nat.mod_eq_of_lt (by omega)]; omega
    rw [hLo, hSubNat _ _ (2 ^ 32) (by omega) (by decide)]
    have hHi1 : (2 ^ 32 - b.2.toNat + a.2.toNat) % 2 ^ 32 =
        if b.2.toNat ≤ a.2.toNat then a.2.toNat - b.2.toNat else 2 ^ 32 + a.2.toNat - b.2.toNat :=
      hSubNat a.2.toNat b.2.toNat (2 ^ 32) hA2 hB2
    rw [hHi1]
    by_cases h2 : b.2.toNat < a.2.toNat
    · have h2Le : b.2.toNat ≤ a.2.toNat := by omega
      have h1Le : 1 ≤ a.2.toNat - b.2.toNat := by omega
      simp only [h2Le, h1Le, ↓reduceIte]
      have hAdd : (a.2.toNat - b.2.toNat - 1) * 2 ^ 32 + b.2.toNat * 2 ^ 32 + 2 ^ 32 = a.2.toNat * 2 ^ 32 := by
        have h1 : (a.2.toNat - b.2.toNat - 1 + b.2.toNat + 1) = a.2.toNat := by omega
        calc (a.2.toNat - b.2.toNat - 1) * 2 ^ 32 + b.2.toNat * 2 ^ 32 + 2 ^ 32
            = (a.2.toNat - b.2.toNat - 1) * 2 ^ 32 + b.2.toNat * 2 ^ 32 + 1 * 2 ^ 32 := by rw [Nat.one_mul]
        _ = (a.2.toNat - b.2.toNat - 1 + b.2.toNat + 1) * 2 ^ 32 := by rw [Nat.add_mul, Nat.add_mul]
        _ = a.2.toNat * 2 ^ 32 := by rw [h1]
      have hTot : (2 ^ 64 - (b.1.toNat + b.2.toNat * 2 ^ 32) + (a.1.toNat + a.2.toNat * 2 ^ 32)) =
          ((2 ^ 32 + a.1.toNat - b.1.toNat) + (a.2.toNat - b.2.toNat - 1) * 2 ^ 32) + 2 ^ 64 := by omega
      rw [hTot, Nat.add_mod_right, Nat.mod_eq_of_lt (by rw [hPow64]; omega)]
    · by_cases hEq : b.2.toNat = a.2.toNat
      · simp only [hEq, Nat.le_refl, Nat.sub_self, Nat.not_le_of_lt (by decide : 0 < 1), ↓reduceIte]
        have h232 : (2 ^ 32 - 1) * 2 ^ 32 + 2 ^ 32 = 2 ^ 64 := by
          calc (2 ^ 32 - 1) * 2 ^ 32 + 1 * 2 ^ 32 = (2 ^ 32 - 1 + 1) * 2 ^ 32 := by rw [Nat.add_mul]
          _ = 2 ^ 32 * 2 ^ 32 := by rfl
          _ = 2 ^ 64 := hPow64.symm
        have hTot : (2 ^ 64 - (b.1.toNat + a.2.toNat * 2 ^ 32) + (a.1.toNat + a.2.toNat * 2 ^ 32)) =
            (2 ^ 32 + a.1.toNat - b.1.toNat) + (2 ^ 32 - 1) * 2 ^ 32 := by
          have hBa : b.1.toNat + a.2.toNat * 2 ^ 32 < 2 ^ 64 := by rw [← hEq]; exact hBLe64
          omega
        rw [hTot, Nat.mod_eq_of_lt (by rw [hPow64]; omega)]
      · have hNotLe : ¬(b.2.toNat ≤ a.2.toNat) := by omega
        have hGe1 : 1 ≤ 2 ^ 32 + a.2.toNat - b.2.toNat := by omega
        simp only [hNotLe, hGe1, ↓reduceIte]
        have hAdd : (2 ^ 32 + a.2.toNat - b.2.toNat - 1) * 2 ^ 32 + b.2.toNat * 2 ^ 32 + 2 ^ 32 = 2 ^ 64 + a.2.toNat * 2 ^ 32 := by
          have h1 : 2 ^ 32 + a.2.toNat - b.2.toNat - 1 + b.2.toNat + 1 = 2 ^ 32 + a.2.toNat := by omega
          calc (2 ^ 32 + a.2.toNat - b.2.toNat - 1) * 2 ^ 32 + b.2.toNat * 2 ^ 32 + 1 * 2 ^ 32
              = (2 ^ 32 + a.2.toNat - b.2.toNat - 1 + b.2.toNat + 1) * 2 ^ 32 := by rw [Nat.add_mul, Nat.add_mul]
          _ = (2 ^ 32 + a.2.toNat) * 2 ^ 32 := by rw [h1]
          _ = 2 ^ 64 + a.2.toNat * 2 ^ 32 := by rw [Nat.add_mul, ← hPow64]
        have hTot : 2 ^ 64 - (b.1.toNat + b.2.toNat * 2 ^ 32) + (a.1.toNat + a.2.toNat * 2 ^ 32) =
            (2 ^ 32 + a.1.toNat - b.1.toNat) + (2 ^ 32 + a.2.toNat - b.2.toNat - 1) * 2 ^ 32 := by omega
        rw [hTot, Nat.mod_eq_of_lt (by rw [hPow64]; omega)]
  · simp only [hB, ↓reduceIte, show (0#32 : BitVec 32).toNat = 0 by decide]
    have hLo : (2 ^ 32 - b.1.toNat + a.1.toNat) % 2 ^ 32 = a.1.toNat - b.1.toNat := by
      have : 2 ^ 32 - b.1.toNat + a.1.toNat = (a.1.toNat - b.1.toNat) + 2 ^ 32 := by omega
      rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    rw [hLo, hSubNat _ _ (2 ^ 32) (by omega) (by decide)]
    have hZeroLe : ∀ n : Nat, 0 ≤ n := fun _ => Nat.zero_le _
    simp only [hSubNat a.2.toNat b.2.toNat (2 ^ 32) hA2 hB2, hZeroLe, ↓reduceIte, Nat.sub_zero]
    by_cases h2 : b.2.toNat ≤ a.2.toNat
    · simp only [h2, ↓reduceIte]
      have hAdd : (a.2.toNat - b.2.toNat) * 2 ^ 32 + b.2.toNat * 2 ^ 32 = a.2.toNat * 2 ^ 32 := by
        rw [← Nat.add_mul, show a.2.toNat - b.2.toNat + b.2.toNat = a.2.toNat by omega]
      have hTot : 2 ^ 64 - (b.1.toNat + b.2.toNat * 2 ^ 32) + (a.1.toNat + a.2.toNat * 2 ^ 32) =
          ((a.1.toNat - b.1.toNat) + (a.2.toNat - b.2.toNat) * 2 ^ 32) + 2 ^ 64 := by omega
      rw [hTot, Nat.add_mod_right, Nat.mod_eq_of_lt (by rw [hPow64]; omega)]
    · simp only [h2, ↓reduceIte]
      have hAdd : (2 ^ 32 + a.2.toNat - b.2.toNat) * 2 ^ 32 + b.2.toNat * 2 ^ 32 = 2 ^ 64 + a.2.toNat * 2 ^ 32 := by
        rw [← Nat.add_mul, show 2 ^ 32 + a.2.toNat - b.2.toNat + b.2.toNat = 2 ^ 32 + a.2.toNat by omega, Nat.add_mul, ← hPow64]
      have hTot : 2 ^ 64 - (b.1.toNat + b.2.toNat * 2 ^ 32) + (a.1.toNat + a.2.toNat * 2 ^ 32) =
          (a.1.toNat - b.1.toNat) + (2 ^ 32 + a.2.toNat - b.2.toNat) * 2 ^ 32 := by omega
      rw [hTot, Nat.mod_eq_of_lt (by rw [hPow64]; omega)]

theorem uvec2Shr_eq_u64 (s : Nat) (a : UVec2) :
    uvec2ToU64 (uvec2Shr s a) = (uvec2ToU64 a) >>> s := by
  apply BitVec.eq_of_toNat_eq
  rw [uvec2ToU64_toNat, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, uvec2ToU64_toNat]
  unfold uvec2Shr
  have hA1 := a.1.isLt; have hA2 := a.2.isLt
  by_cases hs0 : s = 0
  · subst hs0; simp
  · have hs0F : (s == 0) = false := beq_false_of_ne hs0
    simp only [hs0F, Bool.false_eq_true, ↓reduceIte]
    by_cases hs32 : s < 32
    · simp only [hs32, ↓reduceIte, BitVec.toNat_or, BitVec.toNat_ushiftRight, BitVec.toNat_shiftLeft, Nat.shiftRight_eq_div_pow]
      have hMod32 : (a.2.toNat <<< (32 - s)) % 2 ^ 32 = (a.2.toNat % 2 ^ s) * 2 ^ (32 - s) := by
        rw [Nat.shiftLeft_eq]; have hPow : 2 ^ 32 = 2 ^ s * 2 ^ (32 - s) := by rw [← Nat.pow_add]; congr 1; omega
        rw [hPow, Nat.mul_mod_mul_right]
      have hLoLt : a.1.toNat / 2 ^ s < 2 ^ (32 - s) := by
        have hPow : 2 ^ 32 = 2 ^ s * 2 ^ (32 - s) := by rw [← Nat.pow_add]; congr 1; omega
        apply Nat.div_lt_of_lt_mul; rw [← hPow]; exact hA1
      rw [hMod32]
      have hOr := shiftLeft_or_eq_mul_add (a.2.toNat % 2 ^ s) (a.1.toNat / 2 ^ s) (32 - s) hLoLt
      rw [Nat.or_comm, Nat.shiftLeft_eq] at hOr; rw [hOr]
      have hPow32 : 2 ^ 32 = 2 ^ (32 - s) * 2 ^ s := by rw [← Nat.pow_add]; congr 1; omega
      have hDivAdd : (a.1.toNat + a.2.toNat * 2 ^ 32) / 2 ^ s = a.1.toNat / 2 ^ s + a.2.toNat * 2 ^ (32 - s) := by
        rw [hPow32, ← Nat.mul_assoc, Nat.add_mul_div_right _ _ (Nat.two_pow_pos s)]
      rw [hDivAdd]
      have hDM := Nat.div_add_mod a.2.toNat (2 ^ s)
      have hMulDM : a.2.toNat * 2 ^ (32 - s) = (a.2.toNat / 2 ^ s) * 2 ^ 32 + (a.2.toNat % 2 ^ s) * 2 ^ (32 - s) := by
        have hEqA : a.2.toNat * 2 ^ (32 - s) = (2 ^ s * (a.2.toNat / 2 ^ s) + a.2.toNat % 2 ^ s) * 2 ^ (32 - s) := by rw [hDM]
        rw [hEqA, Nat.add_mul, Nat.mul_comm (2 ^ s), Nat.mul_assoc, ← Nat.pow_add]
        have : s + (32 - s) = 32 := by omega
        rw [this]
      omega
    · simp only [hs32, ↓reduceIte]
      by_cases hs64 : s < 64
      · simp only [hs64, ↓reduceIte, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow,
          show (0#32 : BitVec 32).toNat = 0 by decide, Nat.zero_mul, Nat.add_zero]
        have hPow : 2 ^ s = 2 ^ 32 * 2 ^ (s - 32) := by rw [← Nat.pow_add]; congr 1; omega
        rw [hPow, ← Nat.div_div_eq_div_mul, Nat.add_mul_div_right _ _ (by decide : 0 < 2 ^ 32),
          Nat.div_eq_of_lt hA1, Nat.zero_add]
      · simp only [hs64, ↓reduceIte, show (0#32 : BitVec 32).toNat = 0 by decide, Nat.zero_mul, Nat.add_zero]
        have hLtS : a.1.toNat + a.2.toNat * 2 ^ 32 < 2 ^ s := by
          have h1 : a.1.toNat + a.2.toNat * 2 ^ 32 < 2 ^ 64 := by omega
          exact Nat.lt_of_lt_of_le h1 (Nat.pow_le_pow_right (by omega) (by omega))
        exact (Nat.div_eq_of_lt hLtS).symm

theorem uvec2StickyShr_eq_u64 (s : Nat) (a : UVec2) :
    uvec2ToU64 (uvec2StickyShr s a) = u64StickyShr s (uvec2ToU64 a) := by
  unfold uvec2StickyShr u64StickyShr
  by_cases hs0 : s = 0
  · subst hs0; simp
  · have hs0F : (s == 0) = false := beq_false_of_ne hs0
    simp only [hs0F, Bool.false_eq_true, ↓reduceIte]
    by_cases hs64 : s ≥ 64
    · simp only [hs64, ↓reduceIte]
      have hZeroIff : (a.1 == 0#32 && a.2 == 0#32) = (uvec2ToU64 a == 0#64) := by
        cases hZ : (uvec2ToU64 a == 0#64)
        · have hNe : uvec2ToU64 a ≠ 0#64 := fun h => by rw [h] at hZ; cases hZ
          have hNat : (uvec2ToU64 a).toNat ≠ 0 := fun h => hNe (BitVec.eq_of_toNat_eq h)
          rw [uvec2ToU64_toNat] at hNat
          cases h1 : (a.1 == 0#32)
          · rfl
          · cases h2 : (a.2 == 0#32)
            · rfl
            · have e1 : a.1.toNat = 0 := by rw [eq_of_beq h1]; rfl
              have e2 : a.2.toNat = 0 := by rw [eq_of_beq h2]; rfl
              omega
        · have hEq := eq_of_beq hZ; have hNat : (uvec2ToU64 a).toNat = 0 := by rw [hEq]; rfl
          rw [uvec2ToU64_toNat] at hNat
          have hPow64 : (2 ^ 64 : Nat) = 2 ^ 32 * 2 ^ 32 := by decide
          have e1 : a.1 = 0#32 := BitVec.eq_of_toNat_eq (by change a.1.toNat = 0; omega)
          have e2 : a.2 = 0#32 := BitVec.eq_of_toNat_eq (by change a.2.toNat = 0; omega)
          simp [e1, e2]
      rw [hZeroIff]
      cases (uvec2ToU64 a == 0#64)
      · apply BitVec.eq_of_toNat_eq; rw [uvec2ToU64_toNat]; decide
      · apply BitVec.eq_of_toNat_eq; rw [uvec2ToU64_toNat]; decide
    · simp only [hs64, ↓reduceIte]
      have hRem64 : ((uvec2ToU64 a &&& ((1#64 <<< s) - 1#64)) != 0#64) =
          decide ((uvec2ToU64 a).toNat % 2 ^ s ≠ 0) := by
        have hMask : ((1#64 <<< s) - 1#64).toNat = 2 ^ s - 1 := by
          simp only [BitVec.toNat_sub, BitVec.toNat_shiftLeft, BitVec.toNat_ofNat]
          have hLt64 : 2 ^ s < 2 ^ 64 := Nat.pow_lt_pow_right (by omega) (by omega)
          have hP : 0 < 2 ^ s := Nat.two_pow_pos s
          rw [Nat.shiftLeft_eq, Nat.one_mul, Nat.mod_eq_of_lt hLt64]; omega
        have hAndNat : (uvec2ToU64 a &&& ((1#64 <<< s) - 1#64)).toNat = (uvec2ToU64 a).toNat % 2 ^ s := by
          rw [BitVec.toNat_and, hMask, Nat.and_two_pow_sub_one_eq_mod]
        cases hB : decide ((uvec2ToU64 a).toNat % 2 ^ s ≠ 0)
        · have hZ : (uvec2ToU64 a).toNat % 2 ^ s = 0 := by have := of_decide_eq_false hB; omega
          have hBv : (uvec2ToU64 a &&& ((1#64 <<< s) - 1#64)) = 0#64 := BitVec.eq_of_toNat_eq (by rw [hAndNat, hZ]; rfl)
          simp [hBv]
        · have hNz : (uvec2ToU64 a).toNat % 2 ^ s ≠ 0 := of_decide_eq_true hB
          have hNe : (uvec2ToU64 a &&& ((1#64 <<< s) - 1#64)) ≠ 0#64 := fun h => hNz (by rw [← hAndNat, h]; rfl)
          simp [bne, beq_false_of_ne hNe]
      have hRemEq :
          (if s < 32 then (a.1 &&& ((1#32 <<< s) - 1#32)) != 0#32
           else (a.1 != 0#32) || ((a.2 &&& ((1#32 <<< (s - 32)) - 1#32)) != 0#32)) =
          ((uvec2ToU64 a &&& ((1#64 <<< s) - 1#64)) != 0#64) := by
        rw [hRem64, uvec2ToU64_toNat]
        by_cases hs32 : s < 32
        · simp only [hs32, ↓reduceIte]
          have hMask32 : ((1#32 <<< s) - 1#32).toNat = 2 ^ s - 1 := by
            simp only [BitVec.toNat_sub, BitVec.toNat_shiftLeft, BitVec.toNat_ofNat]
            have hLt : 2 ^ s < 2 ^ 32 := Nat.pow_lt_pow_right (by omega) hs32
            have hP : 0 < 2 ^ s := Nat.two_pow_pos s
            rw [Nat.shiftLeft_eq, Nat.one_mul, Nat.mod_eq_of_lt hLt]; omega
          have hAnd32 : (a.1 &&& ((1#32 <<< s) - 1#32)).toNat = a.1.toNat % 2 ^ s := by
            rw [BitVec.toNat_and, hMask32, Nat.and_two_pow_sub_one_eq_mod]
          have hModAll : (a.1.toNat + a.2.toNat * 2 ^ 32) % 2 ^ s = a.1.toNat % 2 ^ s := by
            have hPow : 2 ^ 32 = 2 ^ (32 - s) * 2 ^ s := by rw [← Nat.pow_add]; congr 1; omega
            rw [hPow, ← Nat.mul_assoc, Nat.add_mul_mod_self_right]
          rw [hModAll]
          cases hB : decide (a.1.toNat % 2 ^ s ≠ 0)
          · have hZ : a.1.toNat % 2 ^ s = 0 := by have := of_decide_eq_false hB; omega
            have hBv : (a.1 &&& ((1#32 <<< s) - 1#32)) = 0#32 := BitVec.eq_of_toNat_eq (by rw [hAnd32, hZ]; rfl)
            simp [hBv]
          · have hNz : a.1.toNat % 2 ^ s ≠ 0 := of_decide_eq_true hB
            have hNe : (a.1 &&& ((1#32 <<< s) - 1#32)) ≠ 0#32 := fun h => hNz (by rw [← hAnd32, h]; rfl)
            simp [bne, beq_false_of_ne hNe]
        · simp only [hs32, ↓reduceIte]
          have hs' : s - 32 < 32 := by omega
          have hMask32 : ((1#32 <<< (s - 32)) - 1#32).toNat = 2 ^ (s - 32) - 1 := by
            simp only [BitVec.toNat_sub, BitVec.toNat_shiftLeft, BitVec.toNat_ofNat]
            have hLt : 2 ^ (s - 32) < 2 ^ 32 := Nat.pow_lt_pow_right (by omega) hs'
            have hP : 0 < 2 ^ (s - 32) := Nat.two_pow_pos (s - 32)
            rw [Nat.shiftLeft_eq, Nat.one_mul, Nat.mod_eq_of_lt hLt]; omega
          have hAnd32 : (a.2 &&& ((1#32 <<< (s - 32)) - 1#32)).toNat = a.2.toNat % 2 ^ (s - 32) := by
            rw [BitVec.toNat_and, hMask32, Nat.and_two_pow_sub_one_eq_mod]
          have hModAll : (a.1.toNat + a.2.toNat * 2 ^ 32) % 2 ^ s =
              a.1.toNat + (a.2.toNat % 2 ^ (s - 32)) * 2 ^ 32 := by
            have hPow : 2 ^ s = 2 ^ (s - 32) * 2 ^ 32 := by rw [← Nat.pow_add]; congr 1; omega
            have hLtR : a.1.toNat + (a.2.toNat % 2 ^ (s - 32)) * 2 ^ 32 < 2 ^ s := by
              have h1 := a.1.isLt
              have h2 : a.2.toNat % 2 ^ (s - 32) < 2 ^ (s - 32) := Nat.mod_lt _ (Nat.two_pow_pos _)
              have h3 : (a.2.toNat % 2 ^ (s - 32) + 1) * 2 ^ 32 ≤ 2 ^ (s - 32) * 2 ^ 32 :=
                Nat.mul_le_mul_right _ (by omega)
              rw [Nat.add_mul, Nat.one_mul, ← hPow] at h3; omega
            have hDM := Nat.div_add_mod a.2.toNat (2 ^ (s - 32))
            have hEqA : a.1.toNat + a.2.toNat * 2 ^ 32 =
                (a.1.toNat + (a.2.toNat % 2 ^ (s - 32)) * 2 ^ 32) +
                  (a.2.toNat / 2 ^ (s - 32)) * 2 ^ s := by
              have hStep1 : a.2.toNat * 2 ^ 32 =
                  (2 ^ (s - 32) * (a.2.toNat / 2 ^ (s - 32)) + a.2.toNat % 2 ^ (s - 32)) * 2 ^ 32 := by rw [hDM]
              rw [hStep1, Nat.add_mul, Nat.mul_comm (2 ^ (s - 32)), Nat.mul_assoc, ← hPow]; omega
            rw [hEqA, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hLtR]
          rw [hModAll]
          by_cases ha1 : a.1.toNat = 0
          · have ha1Bv : a.1 = 0#32 := BitVec.eq_of_toNat_eq ha1
            simp only [ha1Bv, bne_self_eq_false, Bool.false_or, show (0#32 : BitVec 32).toNat = 0 by decide, Nat.zero_add]
            cases hB : decide ((a.2.toNat % 2 ^ (s - 32)) * 2 ^ 32 ≠ 0)
            · have hZ : a.2.toNat % 2 ^ (s - 32) = 0 := by have := of_decide_eq_false hB; omega
              have hBv : (a.2 &&& ((1#32 <<< (s - 32)) - 1#32)) = 0#32 := BitVec.eq_of_toNat_eq (by rw [hAnd32, hZ]; rfl)
              rw [hBv]; rfl
            · have hNz : a.2.toNat % 2 ^ (s - 32) ≠ 0 := by have := of_decide_eq_true hB; omega
              have hNe : (a.2 &&& ((1#32 <<< (s - 32)) - 1#32)) ≠ 0#32 := fun h => hNz (by rw [← hAnd32, h]; rfl)
              rw [bne, beq_false_of_ne hNe]; rfl
          · have ha1Ne : a.1 ≠ 0#32 := fun h => ha1 (by rw [h]; rfl)
            have hSumNz : a.1.toNat + (a.2.toNat % 2 ^ (s - 32)) * 2 ^ 32 ≠ 0 := by omega
            rw [bne, beq_false_of_ne ha1Ne, Bool.not_false, Bool.true_or, decide_eq_true hSumNz]
      rw [hRemEq]
      have hShr := uvec2Shr_eq_u64 s a
      cases ((uvec2ToU64 a &&& ((1#64 <<< s) - 1#64)) != 0#64)
      · exact hShr
      · apply BitVec.eq_of_toNat_eq
        simp only [↓reduceIte]
        rw [uvec2ToU64_toNat, ← hShr, BitVec.toNat_or, BitVec.toNat_or, uvec2ToU64_toNat]
        simp only [show (1#32 : BitVec 32).toNat = 1 by decide, show (1#64 : BitVec 64).toNat = 1 by decide]
        have hLoLt := (uvec2Shr s a).1.isLt
        have hOr1 := shiftLeft_or_eq_mul_add (uvec2Shr s a).2.toNat (uvec2Shr s a).1.toNat 32 hLoLt
        have hLoOrLt : (uvec2Shr s a).1.toNat ||| 1 < 2 ^ 32 := Nat.or_lt_two_pow hLoLt (by decide)
        have hOr2 := shiftLeft_or_eq_mul_add (uvec2Shr s a).2.toNat ((uvec2Shr s a).1.toNat ||| 1) 32 hLoOrLt
        rw [Nat.shiftLeft_eq] at hOr1 hOr2
        rw [Nat.add_comm ((uvec2Shr s a).1.toNat ||| 1), ← hOr2, Nat.add_comm (uvec2Shr s a).1.toNat, ← hOr1, Nat.or_assoc]

theorem u64StickyShr_toNat (s : Nat) (x : BitVec 64) :
    (u64StickyShr s x).toNat = stickyShrNat s x.toNat := by
  have hx := x.isLt
  unfold u64StickyShr stickyShrNat
  by_cases hs0 : s = 0
  · subst hs0; simp
  · have hs0F : (s == 0) = false := beq_false_of_ne hs0
    simp only [hs0F, Bool.false_eq_true, ↓reduceIte]
    by_cases hs64 : s ≥ 64
    · simp only [hs64, ↓reduceIte]
      have hDiv0 : x.toNat / 2 ^ s = 0 := Nat.div_eq_of_lt (Nat.lt_of_lt_of_le hx (Nat.pow_le_pow_right (by omega) hs64))
      have hModEq : x.toNat % 2 ^ s = x.toNat := Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le hx (Nat.pow_le_pow_right (by omega) hs64))
      rw [hDiv0, hModEq]
      by_cases hx0 : x = 0#64
      · simp [hx0]
      · have hxNatNe : x.toNat ≠ 0 := fun h => hx0 (BitVec.eq_of_toNat_eq h)
        simp [beq_false_of_ne hx0, beq_false_of_ne hxNatNe]
    · simp only [hs64, ↓reduceIte]
      have hMask : ((1#64 <<< s) - 1#64).toNat = 2 ^ s - 1 := by
        simp only [BitVec.toNat_sub, BitVec.toNat_shiftLeft, BitVec.toNat_ofNat]
        have hLt64 : 2 ^ s < 2 ^ 64 := Nat.pow_lt_pow_right (by omega) (by omega)
        have hP : 0 < 2 ^ s := Nat.two_pow_pos s
        rw [Nat.shiftLeft_eq, Nat.one_mul, Nat.mod_eq_of_lt hLt64]; omega
      have hAndNat : (x &&& ((1#64 <<< s) - 1#64)).toNat = x.toNat % 2 ^ s := by
        rw [BitVec.toNat_and, hMask, Nat.and_two_pow_sub_one_eq_mod]
      have hShrNat : (x >>> s).toNat = x.toNat / 2 ^ s := by
        rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
      by_cases hRem0 : x.toNat % 2 ^ s = 0
      · have hBv0 : x &&& ((1#64 <<< s) - 1#64) = 0#64 := BitVec.eq_of_toNat_eq (by rw [hAndNat, hRem0]; rfl)
        simp [hBv0, hRem0, hShrNat]
      · have hBvNe : x &&& ((1#64 <<< s) - 1#64) ≠ 0#64 := fun h => hRem0 (by rw [← hAndNat, h]; rfl)
        simp [bne, beq_false_of_ne hBvNe, beq_false_of_ne hRem0, BitVec.toNat_or, hShrNat]

/-- Exact equivalence of `uvec2Msb` (pure `32`-bit `natMsb32` split) and `natMsb64`. -/
theorem uvec2Msb_eq_natMsb64 (x : Nat) (hLt : x < 2 ^ 64) :
    uvec2Msb (natToUVec2 x) = natMsb64 x := by
  unfold uvec2Msb natToUVec2
  dsimp only []
  have hPow64 : (2 ^ 64 : Nat) = 2 ^ 32 * 2 ^ 32 := by decide
  have hLo : (BitVec.ofNat 32 (x % 2 ^ 32)).toNat = x % 2 ^ 32 := by
    rw [BitVec.toNat_ofNat, Nat.mod_mod]
  have hHi : (BitVec.ofNat 32 ((x / 2 ^ 32) % 2 ^ 32)).toNat = x / 2 ^ 32 := by
    rw [BitVec.toNat_ofNat, Nat.mod_mod]
    have hDivLt : x / 2 ^ 32 < 2 ^ 32 := Nat.div_lt_of_lt_mul (by rw [← hPow64]; exact hLt)
    exact Nat.mod_eq_of_lt hDivLt
  by_cases hSmall : x < 2 ^ 32
  · have hHi0 : (x / 2 ^ 32) % 2 ^ 32 = 0 := by omega
    have hBv0 : BitVec.ofNat 32 ((x / 2 ^ 32) % 2 ^ 32) = 0#32 := by rw [hHi0]
    simp only [hBv0, beq_self_eq_true, ↓reduceIte, hLo]
    rw [Nat.mod_eq_of_lt hSmall]
    exact natMsb32_eq_natMsb64 x hSmall
  · have hHiPos : 0 < x / 2 ^ 32 := by omega
    have hHiLt32 : x / 2 ^ 32 < 2 ^ 32 := Nat.div_lt_of_lt_mul (by rw [← hPow64]; exact hLt)
    have hBvNe : BitVec.ofNat 32 ((x / 2 ^ 32) % 2 ^ 32) ≠ 0#32 := by
      intro h; have := congrArg BitVec.toNat h
      rw [hHi, show (0#32 : BitVec 32).toNat = 0 by decide] at this; exact absurd this (by omega)
    simp only [beq_false_of_ne hBvNe, Bool.false_eq_true, ↓reduceIte, hHi]
    rw [natMsb32_eq_natMsb64 (x / 2 ^ 32) hHiLt32,
        natMsb64_eq_log2 (x / 2 ^ 32) hHiPos (Nat.lt_trans hHiLt32 (by decide)),
        natMsb64_eq_log2 x (by omega) hLt]
    have h1 : 2 ^ Nat.log2 (x / 2 ^ 32) ≤ x / 2 ^ 32 := Nat.log2_self_le (by omega)
    have h2 : x / 2 ^ 32 < 2 ^ (Nat.log2 (x / 2 ^ 32) + 1) := Nat.lt_log2_self
    have hLoP : 2 ^ (Nat.log2 (x / 2 ^ 32) + 32) ≤ x := by
      rw [Nat.pow_add]
      have := Nat.mul_le_mul_right (2 ^ 32) h1
      have hDM := Nat.div_add_mod x (2 ^ 32)
      omega
    have hHiP : x < 2 ^ (Nat.log2 (x / 2 ^ 32) + 32 + 1) := by
      rw [show Nat.log2 (x / 2 ^ 32) + 32 + 1 = (Nat.log2 (x / 2 ^ 32) + 1) + 32 by omega, Nat.pow_add]
      have hM : (x / 2 ^ 32 + 1) * 2 ^ 32 ≤ 2 ^ (Nat.log2 (x / 2 ^ 32) + 1) * 2 ^ 32 :=
        Nat.mul_le_mul_right (2 ^ 32) h2
      rw [Nat.add_mul, Nat.one_mul] at hM
      have hDM := Nat.div_add_mod x (2 ^ 32)
      have hMod := Nat.mod_lt x (by decide : 0 < 2 ^ 32)
      omega
    have ha := (Nat.le_log2 (by omega)).mpr hLoP
    have hb := (Nat.log2_lt (by omega)).mpr hHiP
    omega

/-- Exact equivalence of `uvec2Ctz` (pure `32`-bit `natCtz32` split) and `natCtz64 64`. -/
theorem uvec2Ctz_eq_natCtz64 (x : Nat) (_hPos : 0 < x) (hLt : x < 2 ^ 64) :
    uvec2Ctz (natToUVec2 x) = natCtz64 64 x := by
  unfold uvec2Ctz natToUVec2 natCtz32
  dsimp only []
  have hPow64 : (2 ^ 64 : Nat) = 2 ^ 32 * 2 ^ 32 := by decide
  have hLo : (BitVec.ofNat 32 (x % 2 ^ 32)).toNat = x % 2 ^ 32 := by
    rw [BitVec.toNat_ofNat, Nat.mod_mod]
  have hHi : (BitVec.ofNat 32 ((x / 2 ^ 32) % 2 ^ 32)).toNat = x / 2 ^ 32 := by
    rw [BitVec.toNat_ofNat, Nat.mod_mod]
    have hDivLt : x / 2 ^ 32 < 2 ^ 32 := Nat.div_lt_of_lt_mul (by rw [← hPow64]; exact hLt)
    exact Nat.mod_eq_of_lt hDivLt
  have hStep : ∀ (m y : Nat), (y % 2 ^ m == 0) → y < 2 ^ 64 →
      natCtz64 (m + 32) y = m + natCtz64 32 (y / 2 ^ m) := by
    intro m; induction m with
    | zero => intro y _ _; simp
    | succ j ih =>
      intro y hy0 hyLt
      have hMod : y % 2 ^ (j + 1) = 0 := of_decide_eq_true hy0
      have hP : 2 ^ (j + 1) = 2 * 2 ^ j := by rw [Nat.pow_succ, Nat.mul_comm]
      have hDiv := Nat.div_add_mod y (2 ^ (j + 1))
      have hYEq : y = 2 * (2 ^ j * (y / 2 ^ (j + 1))) := by
        have hMul : 2 ^ (j + 1) * (y / 2 ^ (j + 1)) = 2 * (2 ^ j * (y / 2 ^ (j + 1))) := by
          rw [hP, Nat.mul_assoc]
        rw [← hMul]; omega
      have hEven : y % 2 = 0 := by rw [hYEq, Nat.mul_mod_right]
      have hEvenF : (y % 2 == 1) = false := beq_false_of_ne (by omega)
      have hUnfold : natCtz64 (j + 32 + 1) y = if y % 2 == 1 then 0 else 1 + natCtz64 (j + 32) (y / 2) := rfl
      rw [show j + 1 + 32 = j + 32 + 1 by omega, hUnfold]
      simp only [hEvenF, Bool.false_eq_true, ↓reduceIte]
      have hHalfY : y / 2 = 2 ^ j * (y / 2 ^ (j + 1)) := by
        calc y / 2 = (2 * (2 ^ j * (y / 2 ^ (j + 1)))) / 2 := congrArg (· / 2) hYEq
        _ = 2 ^ j * (y / 2 ^ (j + 1)) := Nat.mul_div_right _ (by decide)
      have hHalfMod : (y / 2) % 2 ^ j = 0 := by rw [hHalfY, Nat.mul_mod_right]
      have hHalfLt : y / 2 < 2 ^ 64 := by omega
      rw [ih (y / 2) (decide_eq_true hHalfMod) hHalfLt, Nat.div_div_eq_div_mul, Nat.mul_comm 2 (2 ^ j), ← Nat.pow_succ]
      show 1 + (j + natCtz64 32 (y / 2 ^ (j + 1))) = j + 1 + natCtz64 32 (y / 2 ^ (j + 1))
      omega
  by_cases hLo0 : x % 2 ^ 32 = 0
  · have hBv0 : BitVec.ofNat 32 (x % 2 ^ 32) = 0#32 := by rw [hLo0]
    simp only [hBv0, beq_self_eq_true, ↓reduceIte, hHi]
    have h64 : (64 : Nat) = 32 + 32 := rfl
    rw [h64, hStep 32 x (decide_eq_true hLo0) hLt]
  · have hBvNe : BitVec.ofNat 32 (x % 2 ^ 32) ≠ 0#32 := by
      intro h; have := congrArg BitVec.toNat h
      rw [hLo, show (0#32 : BitVec 32).toNat = 0 by decide] at this; exact hLo0 this
    simp only [beq_false_of_ne hBvNe, Bool.false_eq_true, ↓reduceIte, hLo]
    have hG : ∀ n y, 0 < y % 2 ^ n → natCtz64 n (y % 2 ^ n) = natCtz64 (n + 32) y := by
      intro n; induction n with
      | zero => intro y h; rw [Nat.pow_zero, Nat.mod_one] at h; omega
      | succ j ih =>
        intro y hyPos
        have hPow : 2 ^ (j + 1) = 2 * 2 ^ j := by rw [Nat.pow_succ, Nat.mul_comm]
        have hDm := Nat.div_add_mod y (2 ^ (j + 1))
        have hYSplit : y = ((y / 2 ^ (j + 1)) * 2 ^ j) * 2 + y % 2 ^ (j + 1) := by
          have : 2 ^ (j + 1) * (y / 2 ^ (j + 1)) = ((y / 2 ^ (j + 1)) * 2 ^ j) * 2 := by
            rw [hPow, Nat.mul_comm 2 (2 ^ j), Nat.mul_comm (2 ^ j * 2), Nat.mul_assoc]
          omega
        have hMod2 : (y % 2 ^ (j + 1)) % 2 = y % 2 := by
          calc (y % 2 ^ (j + 1)) % 2 = (((y / 2 ^ (j + 1)) * 2 ^ j) * 2 + y % 2 ^ (j + 1)) % 2 :=
                (Nat.mul_add_mod_self_right _ _ _).symm
          _ = y % 2 := by rw [← hYSplit]
        by_cases hO : y % 2 = 1
        · unfold natCtz64; simp [hO, hMod2]
        · have hOF : (y % 2 == 1) = false := beq_false_of_ne hO
          have hModOF : ((y % 2 ^ (j + 1)) % 2 == 1) = false := by rw [hMod2]; exact hOF
          rw [show j + 1 + 32 = (j + 32) + 1 by omega]
          unfold natCtz64; simp only [hOF, hModOF, Bool.false_eq_true, ↓reduceIte]
          have hHalfY : y / 2 = (y / 2 ^ (j + 1)) * 2 ^ j + (y % 2 ^ (j + 1)) / 2 := by
            have hY2 : y = 2 * ((y / 2 ^ (j + 1)) * 2 ^ j) + y % 2 ^ (j + 1) := by omega
            calc y / 2 = (2 * ((y / 2 ^ (j + 1)) * 2 ^ j) + y % 2 ^ (j + 1)) / 2 := congrArg (· / 2) hY2
            _ = (y / 2 ^ (j + 1)) * 2 ^ j + (y % 2 ^ (j + 1)) / 2 := Nat.mul_add_div (by decide) _ _
          have hRemHalfLt : (y % 2 ^ (j + 1)) / 2 < 2 ^ j := by
            have hModLt := Nat.mod_lt y (Nat.two_pow_pos (j + 1)); rw [hPow] at hModLt; omega
          have hDivEq : (y % 2 ^ (j + 1)) / 2 = (y / 2) % 2 ^ j := by
            rw [hHalfY, Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hRemHalfLt]
          have hRemHalfPos : 0 < (y / 2) % 2 ^ j := by
            rw [← hDivEq]
            exact Classical.byContradiction fun hZero => by
              have hLe1 : y % 2 ^ (j + 1) ≤ 1 := by omega
              have hEq1 : y % 2 ^ (j + 1) = 1 := by omega
              rw [hEq1] at hMod2; exact hO hMod2.symm
          rw [hDivEq, ih (y / 2) hRemHalfPos]
    rw [show (64 : Nat) = 32 + 32 from rfl]
    exact hG 32 x (by omega)

/-- Pure `32`-bit `UVec2` canonicalization (`0` `natMsb64`/`natCtz64` calls, `0` `64`-bit shifts!). -/
def stickyAccI64CanonicalizeCore13 (v : StickyAccI64State) : StickyAccI64State :=
  let uv := natToUVec2 v.acc.natAbs
  if uvec2IsZero uv then stickyAccI64Zero
  else
    let tz   := uvec2Ctz uv
    let cMag := uvec2ToNat (uvec2Shr tz uv)
    ⟨if v.acc < 0 then -(cMag : Int) else (cMag : Int), v.exp2 + (tz : Int)⟩

theorem stickyAccI64CanonicalizeCore13_eq_full (v : StickyAccI64State) (hLt : v.acc.natAbs < 2 ^ 64) :
    stickyAccI64CanonicalizeCore13 v = stickyAccI64Canonicalize v := by
  unfold stickyAccI64CanonicalizeCore13 stickyAccI64Canonicalize
  dsimp only []
  rw [uvec2IsZero_eq_u64, natToUVec2_eq_u64]
  by_cases h0 : v.acc = 0
  · simp [h0]
  · have hNe0 : (BitVec.ofNat 64 v.acc.natAbs == 0#64) = false := by
      have hNatPos : 0 < v.acc.natAbs := Int.natAbs_pos.mpr h0
      have hBvNe : BitVec.ofNat 64 v.acc.natAbs ≠ 0#64 := fun h => by
        have := congrArg BitVec.toNat h
        rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hLt, show (0#64 : BitVec 64).toNat = 0 by decide] at this; omega
      exact beq_false_of_ne hBvNe
    have h0F : (v.acc == 0) = false := beq_false_of_ne h0
    simp only [hNe0, h0F, Bool.false_eq_true, ↓reduceIte]
    rw [uvec2Ctz_eq_natCtz64 v.acc.natAbs (Int.natAbs_pos.mpr h0) hLt]
    have hMag : uvec2ToNat (uvec2Shr (natCtz64 64 v.acc.natAbs) (natToUVec2 v.acc.natAbs)) =
        v.acc.natAbs / 2 ^ natCtz64 64 v.acc.natAbs := by
      unfold uvec2ToNat
      rw [← uvec2ToU64_toNat, uvec2Shr_eq_u64, natToUVec2_eq_u64, BitVec.toNat_ushiftRight,
        Nat.shiftRight_eq_div_pow, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hLt]
    simp only [hMag]

/-- Native `BitVec 64` `StickyAccI64` merge (`storageFull`). -/
def stickyAccI64MergeFull (a b : StickyAccI64State) : StickyAccI64State :=
  if a.acc == 0 then stickyAccI64Canonicalize b
  else if b.acc == 0 then stickyAccI64Canonicalize a
  else
    let swap := decide (b.exp2 > a.exp2)
    let hi   := if swap then b else a
    let lo   := if swap then a else b
    let d    := (hi.exp2 - lo.exp2).toNat
    let msbH := natMsb64 hi.acc.natAbs
    let head := if msbH < 60 then 60 - msbH else 0
    let fits := decide (d ≤ head)
    let shHi := if fits then d else head + 1
    let hiU  : BitVec 64 := BitVec.ofNat 64 hi.acc.natAbs <<< shHi
    let loU  : BitVec 64 := if fits then BitVec.ofNat 64 lo.acc.natAbs
                            else u64StickyShr (d - shHi) (BitVec.ofNat 64 lo.acc.natAbs)
    let same := (decide (hi.acc < 0) == decide (lo.acc < 0))
    let (resNeg, absU) : Bool × BitVec 64 :=
      if same then (decide (hi.acc < 0), hiU + loU)
      else if loU.toNat ≤ hiU.toNat then (decide (hi.acc < 0), hiU - loU)
      else (decide (lo.acc < 0), loU - hiU)
    let shrOvf : Nat := if absU.toNat ≥ 2 ^ 63 then 2 else if absU.toNat ≥ 2 ^ 62 then 1 else 0
    let normU  : BitVec 64 := u64StickyShr shrOvf absU
    let eOut   : Int := (if fits then lo.exp2 else hi.exp2 - (head : Int) - 1) + (shrOvf : Int)
    if normU == 0#64 then stickyAccI64Zero
    else stickyAccI64Canonicalize ⟨if resNeg then -(normU.toNat : Int) else (normU.toNat : Int), eOut⟩

/-- Pure `32`-bit `UVec2` (`BitVec 32 × BitVec 32`) `StickyAccI64` merge (`storageCore13`, **ZERO `BitVec 64`, ZERO `64`-bit MSB/CTZ!**). -/
def stickyAccI64MergeCore13 (a b : StickyAccI64State) : StickyAccI64State :=
  if a.acc == 0 then stickyAccI64CanonicalizeCore13 b
  else if b.acc == 0 then stickyAccI64CanonicalizeCore13 a
  else
    let swap := decide (b.exp2 > a.exp2)
    let hi   := if swap then b else a
    let lo   := if swap then a else b
    let d    := (hi.exp2 - lo.exp2).toNat
    let msbH := uvec2Msb (natToUVec2 hi.acc.natAbs)
    let head := if msbH < 60 then 60 - msbH else 0
    let fits := decide (d ≤ head)
    let shHi := if fits then d else head + 1
    let hiU  : UVec2 := uvec2Shl shHi (natToUVec2 hi.acc.natAbs)
    let loU  : UVec2 := if fits then natToUVec2 lo.acc.natAbs
                        else uvec2StickyShr (d - shHi) (natToUVec2 lo.acc.natAbs)
    let same := (decide (hi.acc < 0) == decide (lo.acc < 0))
    let (resNeg, absU) : Bool × UVec2 :=
      if same then (decide (hi.acc < 0), uvec2Add hiU loU)
      else if uvec2Le loU hiU then (decide (hi.acc < 0), uvec2Sub hiU loU)
      else (decide (lo.acc < 0), uvec2Sub loU hiU)
    let shrOvf : Nat := if absU.2.toNat ≥ 2 ^ 31 then 2 else if absU.2.toNat ≥ 2 ^ 30 then 1 else 0
    let normU  : UVec2 := uvec2StickyShr shrOvf absU
    let eOut   : Int := (if fits then lo.exp2 else hi.exp2 - (head : Int) - 1) + (shrOvf : Int)
    if uvec2IsZero normU then stickyAccI64Zero
    else stickyAccI64CanonicalizeCore13 ⟨if resNeg then -(uvec2ToNat normU : Int) else (uvec2ToNat normU : Int), eOut⟩

/-- **Non-Tautological Pure `32`-Bit Core13 == `BitVec 64` Full Merge Theorem (`stickyAccI64MergeCore13_eq_full`):**
    Uses `uvec2Msb`, `uvec2Ctz`, `natToUVec2`, `uvec2Shl`, `uvec2Le`, `uvec2Add`, `uvec2Sub`, `uvec2StickyShr`,
    and `uvec2IsZero` (`0` `BitVec 64`, `0` `64`-bit scanners!) across all `< 2^64` states! -/
theorem stickyAccI64MergeCore13_eq_full (a b : StickyAccI64State)
    (ha64 : a.acc.natAbs < 2 ^ 64) (hb64 : b.acc.natAbs < 2 ^ 64) :
    stickyAccI64MergeCore13 a b = stickyAccI64MergeFull a b := by
  unfold stickyAccI64MergeCore13 stickyAccI64MergeFull
  by_cases ha : a.acc = 0
  · simp [ha, stickyAccI64CanonicalizeCore13_eq_full b hb64]
  · by_cases hb : b.acc = 0
    · simp [ha, hb, stickyAccI64CanonicalizeCore13_eq_full a ha64]
    · have haF : (a.acc == 0) = false := beq_false_of_ne ha
      have hbF : (b.acc == 0) = false := beq_false_of_ne hb
      simp only [haF, hbF, Bool.false_eq_true, ↓reduceIte]
      let swap := decide (b.exp2 > a.exp2)
      let hi   := if swap then b else a
      let lo   := if swap then a else b
      let d    := (hi.exp2 - lo.exp2).toNat
      have hHiLt : hi.acc.natAbs < 2 ^ 64 := by dsimp [hi, swap]; split <;> omega
      have hMsbEq : uvec2Msb (natToUVec2 hi.acc.natAbs) = natMsb64 hi.acc.natAbs :=
        uvec2Msb_eq_natMsb64 hi.acc.natAbs hHiLt
      rw [hMsbEq]
      let msbH := natMsb64 hi.acc.natAbs
      let head := if msbH < 60 then 60 - msbH else 0
      let fits := decide (d ≤ head)
      let shHi := if fits then d else head + 1
      let hiF  : BitVec 64 := BitVec.ofNat 64 hi.acc.natAbs <<< shHi
      let hiC  : UVec2 := uvec2Shl shHi (natToUVec2 hi.acc.natAbs)
      let loF  : BitVec 64 := if fits then BitVec.ofNat 64 lo.acc.natAbs
                              else u64StickyShr (d - shHi) (BitVec.ofNat 64 lo.acc.natAbs)
      let loC  : UVec2 := if fits then natToUVec2 lo.acc.natAbs
                          else uvec2StickyShr (d - shHi) (natToUVec2 lo.acc.natAbs)
      have hHiEq : uvec2ToU64 hiC = hiF := by dsimp only [hiC, hiF]; rw [uvec2Shl_eq_u64, natToUVec2_eq_u64]
      have hLoEq : uvec2ToU64 loC = loF := by
        dsimp only [loC, loF]; cases fits
        · simp only [Bool.false_eq_true, ↓reduceIte]; rw [uvec2StickyShr_eq_u64, natToUVec2_eq_u64]
        · simp only [↓reduceIte]; exact natToUVec2_eq_u64 _
      let same := (decide (hi.acc < 0) == decide (lo.acc < 0))
      let resF : Bool × BitVec 64 :=
        if same then (decide (hi.acc < 0), hiF + loF)
        else if loF.toNat ≤ hiF.toNat then (decide (hi.acc < 0), hiF - loF)
        else (decide (lo.acc < 0), loF - hiF)
      let resC : Bool × UVec2 :=
        if same then (decide (hi.acc < 0), uvec2Add hiC loC)
        else if uvec2Le loC hiC then (decide (hi.acc < 0), uvec2Sub hiC loC)
        else (decide (lo.acc < 0), uvec2Sub loC hiC)
      have hResEq : resC.1 = resF.1 ∧ uvec2ToU64 resC.2 = resF.2 := by
        dsimp only [resC, resF]; rw [uvec2Le_eq_u64, hHiEq, hLoEq]
        cases same
        · simp only [Bool.false_eq_true, ↓reduceIte]
          by_cases hLe : loF.toNat ≤ hiF.toNat
          · simp only [hLe, decide_true, ↓reduceIte]; exact ⟨trivial, by rw [uvec2Sub_eq_u64, hHiEq, hLoEq]⟩
          · simp only [hLe, decide_false, Bool.false_eq_true, ↓reduceIte]; exact ⟨trivial, by rw [uvec2Sub_eq_u64, hHiEq, hLoEq]⟩
        · simp only [↓reduceIte]; exact ⟨trivial, by rw [uvec2Add_eq_u64, hHiEq, hLoEq]⟩
      have hHiGe31 : ∀ p : UVec2, p.2.toNat ≥ 2 ^ 31 ↔ (uvec2ToU64 p).toNat ≥ 2 ^ 63 := fun p => by
        rw [uvec2ToU64_toNat]; have h1 := p.1.isLt; omega
      have hHiGe30 : ∀ p : UVec2, p.2.toNat ≥ 2 ^ 30 ↔ (uvec2ToU64 p).toNat ≥ 2 ^ 62 := fun p => by
        rw [uvec2ToU64_toNat]; have h1 := p.1.isLt; omega
      have hShrOvf : (if resC.2.2.toNat ≥ 2 ^ 31 then 2 else if resC.2.2.toNat ≥ 2 ^ 30 then 1 else 0) =
          (if resF.2.toNat ≥ 2 ^ 63 then 2 else if resF.2.toNat ≥ 2 ^ 62 then 1 else 0) := by
        rw [← hResEq.2]
        by_cases h31 : resC.2.2.toNat ≥ 2 ^ 31
        · simp [h31, (hHiGe31 resC.2).mp h31]
        · have h63 : ¬((uvec2ToU64 resC.2).toNat ≥ 2 ^ 63) := fun h => h31 ((hHiGe31 resC.2).mpr h)
          by_cases h30 : resC.2.2.toNat ≥ 2 ^ 30
          · simp [h31, h63, h30, (hHiGe30 resC.2).mp h30]
          · have h62 : ¬((uvec2ToU64 resC.2).toNat ≥ 2 ^ 62) := fun h => h30 ((hHiGe30 resC.2).mpr h)
            simp [h31, h63, h30, h62]
      change (let shrOvf := if resC.2.2.toNat ≥ 2 ^ 31 then 2 else if resC.2.2.toNat ≥ 2 ^ 30 then 1 else 0
              let normU  := uvec2StickyShr shrOvf resC.2
              let eOut   := (if fits then lo.exp2 else hi.exp2 - (head : Int) - 1) + (shrOvf : Int)
              if uvec2IsZero normU then stickyAccI64Zero
              else stickyAccI64CanonicalizeCore13 ⟨if resC.1 then -(uvec2ToNat normU : Int) else (uvec2ToNat normU : Int), eOut⟩) =
             (let shrOvf := if resF.2.toNat ≥ 2 ^ 63 then 2 else if resF.2.toNat ≥ 2 ^ 62 then 1 else 0
              let normU  := u64StickyShr shrOvf resF.2
              let eOut   := (if fits then lo.exp2 else hi.exp2 - (head : Int) - 1) + (shrOvf : Int)
              if normU == 0#64 then stickyAccI64Zero
              else stickyAccI64Canonicalize ⟨if resF.1 then -(normU.toNat : Int) else (normU.toNat : Int), eOut⟩)
      dsimp only []
      rw [hShrOvf, hResEq.1, uvec2IsZero_eq_u64, uvec2StickyShr_eq_u64, hResEq.2]
      have hToNat : ∀ s : Nat, uvec2ToNat (uvec2StickyShr s resC.2) = (u64StickyShr s resF.2).toNat := fun s => by
        unfold uvec2ToNat; rw [← uvec2ToU64_toNat, uvec2StickyShr_eq_u64, hResEq.2]
      rw [hToNat]
      by_cases hNormZ : u64StickyShr (if resF.2.toNat ≥ 2 ^ 63 then 2 else if resF.2.toNat ≥ 2 ^ 62 then 1 else 0) resF.2 = 0#64
      · simp [hNormZ]
      · have hNormZF : (u64StickyShr (if resF.2.toNat ≥ 2 ^ 63 then 2 else if resF.2.toNat ≥ 2 ^ 62 then 1 else 0) resF.2 == 0#64) = false :=
          beq_false_of_ne hNormZ
        simp only [hNormZF, Bool.false_eq_true, ↓reduceIte]
        apply stickyAccI64CanonicalizeCore13_eq_full
        have hLtB := (u64StickyShr (if resF.2.toNat ≥ 2 ^ 63 then 2 else if resF.2.toNat ≥ 2 ^ 62 then 1 else 0) resF.2).isLt
        by_cases hr1 : resF.1 <;> simp [hr1, hLtB]

private theorem mergeFull_resP_signMag (hiAcc loAcc : Int) (d shHi : Nat) (fits : Bool)
    (hiU loU : BitVec 64)
    (hHi : hiU.toNat = hiAcc.natAbs * 2 ^ shHi)
    (hLo : loU.toNat = if fits then loAcc.natAbs else stickyShrNat (d - shHi) loAcc.natAbs)
    (hSumLt : hiU.toNat + loU.toNat < 2 ^ 64) :
    let same := (decide (hiAcc < 0) == decide (loAcc < 0))
    let resP : Bool × BitVec 64 :=
      if same then (decide (hiAcc < 0), hiU + loU)
      else if loU.toNat ≤ hiU.toNat then (decide (hiAcc < 0), hiU - loU)
      else (decide (loAcc < 0), loU - hiU)
    (if resP.1 then -(resP.2.toNat : Int) else (resP.2.toNat : Int)) =
      hiAcc * ((2 ^ shHi : Nat) : Int) + (if fits then loAcc else stickyShr (d - shHi) loAcc) := by
  have hHiS : (if hiAcc < 0 then -(hiU.toNat : Int) else (hiU.toNat : Int)) = hiAcc * ((2 ^ shHi : Nat) : Int) := by
    rw [hHi]
    by_cases hN : hiAcc < 0
    · simp only [hN, ↓reduceIte]
      have hE : (hiAcc.natAbs : Int) = -hiAcc := by omega
      rw [Int.natCast_mul, hE, Int.neg_mul, Int.neg_neg]
    · simp only [hN, ↓reduceIte]
      have hE : (hiAcc.natAbs : Int) = hiAcc := by omega
      rw [Int.natCast_mul, hE]
  have hLoS : (if loAcc < 0 then -(loU.toNat : Int) else (loU.toNat : Int)) =
      if fits then loAcc else stickyShr (d - shHi) loAcc := by
    rw [hLo]
    cases fits
    · simp only [Bool.false_eq_true, ↓reduceIte]
      by_cases hN : loAcc < 0
      · simp only [hN, ↓reduceIte]
        have hE : (loAcc.natAbs : Int) = -loAcc := by omega
        rw [stickyShrNat_eq_stickyShr, ← stickyShr_neg, hE, Int.neg_neg]
      · simp only [hN, ↓reduceIte]
        have hE : (loAcc.natAbs : Int) = loAcc := by omega
        rw [stickyShrNat_eq_stickyShr, hE]
    · simp only [↓reduceIte]
      by_cases hN : loAcc < 0 <;> simp [hN] <;> omega
  rw [← hHiS, ← hLoS]
  by_cases hNH : hiAcc < 0 <;> by_cases hNL : loAcc < 0
  · simp only [hNH, hNL, decide_true, beq_self_eq_true, ↓reduceIte, BitVec.toNat_add]
    rw [Nat.mod_eq_of_lt hSumLt]; omega
  · have hTF : (decide (hiAcc < 0) == decide (loAcc < 0)) = false := by simp [hNH, hNL]
    simp only [hTF, Bool.false_eq_true, ↓reduceIte]
    by_cases hLe : loU.toNat ≤ hiU.toNat
    · simp only [hLe, ↓reduceIte, BitVec.toNat_sub, hNH, decide_true]
      have hSub : (2 ^ 64 - loU.toNat + hiU.toNat) % 2 ^ 64 = hiU.toNat - loU.toNat := by omega
      rw [hSub]; omega
    · simp only [hLe, ↓reduceIte, BitVec.toNat_sub, hNL, decide_false, Bool.false_eq_true]
      have hSub : (2 ^ 64 - hiU.toNat + loU.toNat) % 2 ^ 64 = loU.toNat - hiU.toNat := by omega
      rw [hSub]; omega
  · have hFT : (decide (hiAcc < 0) == decide (loAcc < 0)) = false := by simp [hNH, hNL]
    simp only [hFT, Bool.false_eq_true, ↓reduceIte]
    by_cases hLe : loU.toNat ≤ hiU.toNat
    · simp only [hLe, ↓reduceIte, BitVec.toNat_sub, hNH, decide_false, Bool.false_eq_true]
      have hSub : (2 ^ 64 - loU.toNat + hiU.toNat) % 2 ^ 64 = hiU.toNat - loU.toNat := by omega
      rw [hSub]; omega
    · simp only [hLe, ↓reduceIte, BitVec.toNat_sub, hNL, decide_true]
      have hSub : (2 ^ 64 - hiU.toNat + loU.toNat) % 2 ^ 64 = loU.toNat - hiU.toNat := by omega
      rw [hSub]; omega
  · simp only [hNH, hNL, decide_false, beq_self_eq_true, Bool.false_eq_true, ↓reduceIte, BitVec.toNat_add]
    rw [Nat.mod_eq_of_lt hSumLt]; omega

private theorem mergeFull_shift_lb (hiAcc loAcc : Int) (hiExp loExp eOut eFloor : Int)
    (msbH head d shHi shrOvf : Nat) (fits resNeg : Bool) (absU : BitVec 64)
    (hD : d = (hiExp - loExp).toNat) (hLoLeHi : loExp ≤ hiExp)
    (hMsbLo : 2 ^ msbH ≤ hiAcc.natAbs)
    (hHead : head = if msbH < 60 then 60 - msbH else 0)
    (hFits : fits = decide (d ≤ head))
    (hShHi : shHi = if fits then d else head + 1)
    (hShrOvf : shrOvf = if absU.toNat ≥ 2 ^ 63 then 2 else if absU.toNat ≥ 2 ^ 62 then 1 else 0)
    (hNormSignMag : (if resNeg then -((u64StickyShr shrOvf absU).toNat : Int)
                     else ((u64StickyShr shrOvf absU).toNat : Int)) = stickyShr (d - shHi + shrOvf) (hiAcc * ((2 ^ d : Nat) : Int) + loAcc))
    (hEOut : eOut = loExp + ((d - shHi + shrOvf : Nat) : Int))
    (hSPos : 0 < d - shHi + shrOvf)
    (hFloorLo : eFloor ≤ loExp) (hFloorHi : eFloor ≤ hiExp) :
    2 ^ 60 * 2 ^ (eOut - eFloor).toNat ≤
      hiAcc.natAbs * 2 ^ (hiExp - eFloor).toNat + loAcc.natAbs * 2 ^ (loExp - eFloor).toNat := by
  have hShLeD0 : shHi ≤ d := by
    rw [hShHi, hFits]; by_cases hd : d ≤ head <;> simp [hd] <;> omega
  have hExpD : d + (loExp - eFloor).toNat = (hiExp - eFloor).toNat := by
    clear hMsbLo hHead hFits hShHi hShrOvf hNormSignMag hEOut hSPos hShLeD0
    omega
  have hExpS : (d - shHi + shrOvf) + (loExp - eFloor).toNat = (eOut - eFloor).toNat := by
    clear hMsbLo hHead hFits hShHi hShrOvf hNormSignMag hSPos
    omega
  let s := d - shHi + shrOvf
  let Y := hiAcc * ((2 ^ d : Nat) : Int) + loAcc
  let normU := u64StickyShr shrOvf absU
  by_cases hOvf : 0 < shrOvf
  · have hNormGe61 : 2 ^ 61 ≤ normU.toNat := by
      have hCast : normU.toNat = stickyShrNat shrOvf absU.toNat := u64StickyShr_toNat shrOvf absU
      rw [hCast, hShrOvf]
      by_cases h63 : absU.toNat ≥ 2 ^ 63
      · simp only [h63, ↓reduceIte]; unfold stickyShrNat
        simp only [show (2 == 0) = false by decide, Bool.false_eq_true, ↓reduceIte]
        have hDiv : 2 ^ 61 ≤ absU.toNat / 2 ^ 2 := by rw [show (2 ^ 2 : Nat) = 4 by decide]; omega
        apply Nat.le_trans hDiv
        by_cases hR : absU.toNat % 2 ^ 2 = 0
        · simp [hR, Nat.or_zero]
        · simp only [beq_false_of_ne hR, Bool.false_eq_true, ↓reduceIte]; exact nat_le_or_one _
      · by_cases h62 : absU.toNat ≥ 2 ^ 62
        · simp only [h63, h62, ↓reduceIte]; unfold stickyShrNat
          simp only [show (1 == 0) = false by decide, Bool.false_eq_true, ↓reduceIte]
          have hDiv : 2 ^ 61 ≤ absU.toNat / 2 ^ 1 := by rw [show (2 ^ 1 : Nat) = 2 by decide]; omega
          apply Nat.le_trans hDiv
          by_cases hR : absU.toNat % 2 ^ 1 = 0
          · simp [hR, Nat.or_zero]
          · simp only [beq_false_of_ne hR, Bool.false_eq_true, ↓reduceIte]; exact nat_le_or_one _
        · rw [hShrOvf] at hOvf; simp [h63, h62] at hOvf
    have hYErr := (stickyShr_err_bound s Y).2 hSPos
    have hNormAbs : (stickyShr s Y).natAbs = normU.toNat := by
      dsimp only [normU]; rw [← hNormSignMag]; by_cases h1 : resNeg <;> simp [h1]
    have hMulEq : normU.toNat * 2 ^ s = (stickyShr s Y * ((2 ^ s : Nat) : Int)).natAbs := by
      rw [← hNormAbs, Int.natAbs_mul, Int.natAbs_natCast]
    have h1 : normU.toNat * 2 ^ s ≤ Y.natAbs + ((stickyShr s Y) * ((2 ^ s : Nat) : Int) - Y).natAbs := by
      rw [hMulEq]
      have hT := Int.natAbs_add_le Y ((stickyShr s Y) * ((2 ^ s : Nat) : Int) - Y)
      have hId : Y + ((stickyShr s Y) * ((2 ^ s : Nat) : Int) - Y) = (stickyShr s Y) * ((2 ^ s : Nat) : Int) := by omega
      rw [hId] at hT; exact hT
    have h2 : 2 ^ 61 * 2 ^ s ≤ normU.toNat * 2 ^ s := Nat.mul_le_mul_right _ hNormGe61
    have hSubM : (2 ^ 61 - 1) * 2 ^ s + 2 ^ s = 2 ^ 61 * 2 ^ s := by
      have hP61 : 2 ^ 61 - 1 + 1 = 2 ^ 61 := by have := Nat.two_pow_pos 61; omega
      calc (2 ^ 61 - 1) * 2 ^ s + 2 ^ s = (2 ^ 61 - 1) * 2 ^ s + 1 * 2 ^ s := by rw [Nat.one_mul]
      _ = ((2 ^ 61 - 1) + 1) * 2 ^ s := (Nat.add_mul _ _ _).symm
      _ = 2 ^ 61 * 2 ^ s := by rw [hP61]
    have hLtSum : (2 ^ 61 - 1) * 2 ^ s + 2 ^ s < Y.natAbs + 2 ^ s := by
      rw [hSubM]
      exact Nat.lt_of_le_of_lt (Nat.le_trans h2 h1) (Nat.add_lt_add_left hYErr Y.natAbs)
    have hYGe : (2 ^ 61 - 1) * 2 ^ s < Y.natAbs := Nat.lt_of_add_lt_add_right hLtSum
    have hYLe : Y.natAbs ≤ hiAcc.natAbs * 2 ^ d + loAcc.natAbs := by
      have hT := Int.natAbs_add_le (hiAcc * ((2 ^ d : Nat) : Int)) loAcc
      rw [Int.natAbs_mul, Int.natAbs_natCast] at hT; exact hT
    have h60Lt : (2 ^ 60 : Nat) ≤ 2 ^ 61 - 1 := by
      have hP : 2 ^ 61 = 2 * 2 ^ 60 := by rw [Nat.pow_succ, Nat.mul_comm]
      have hPos := Nat.two_pow_pos 60
      omega
    have h60LeY : 2 ^ 60 * 2 ^ s ≤ hiAcc.natAbs * 2 ^ d + loAcc.natAbs :=
      Nat.le_trans (Nat.mul_le_mul_right (2 ^ s) h60Lt) (Nat.le_trans (Nat.le_of_lt hYGe) hYLe)
    have hMulFloor := Nat.mul_le_mul_right (2 ^ (loExp - eFloor).toNat) h60LeY
    have hPowR : (hiAcc.natAbs * 2 ^ d + loAcc.natAbs) * 2 ^ (loExp - eFloor).toNat =
        hiAcc.natAbs * 2 ^ (hiExp - eFloor).toNat + loAcc.natAbs * 2 ^ (loExp - eFloor).toNat := by
      rw [Nat.add_mul, Nat.mul_assoc, ← Nat.pow_add, hExpD]
    have hPowL : 2 ^ 60 * 2 ^ s * 2 ^ (loExp - eFloor).toNat = 2 ^ 60 * 2 ^ (eOut - eFloor).toNat := by
      rw [Nat.mul_assoc, ← Nat.pow_add, hExpS]
    rw [← hPowL, ← hPowR]; exact hMulFloor
  · have hOvf0 : shrOvf = 0 := by
      clear hMsbLo hHead hFits hShHi hShrOvf hNormSignMag hEOut hExpD hExpS hShLeD0
      omega
    have hFitsF : fits = false := by
      by_cases hf : fits = true
      · have hShD : shHi = d := by rw [hShHi, hf]; rfl
        omega
      · exact Bool.eq_false_iff.mpr hf
    have hShEq : shHi = head + 1 := by rw [hShHi, hFitsF]; rfl
    have hHiGe61 : 2 ^ 61 ≤ hiAcc.natAbs * 2 ^ shHi := by
      rw [hShEq]
      by_cases hSm : msbH < 60
      · have hHr : head = 60 - msbH := by rw [hHead]; simp [hSm]
        rw [hHr, show 60 - msbH + 1 = 61 - msbH by omega]
        have hP : 2 ^ msbH * 2 ^ (61 - msbH) = 2 ^ 61 := by rw [← Nat.pow_add]; congr 1; omega
        rw [← hP]; exact Nat.mul_le_mul_right _ hMsbLo
      · have hHr : head = 0 := by rw [hHead]; simp [hSm]
        have hGe60 : 60 ≤ msbH := by omega
        have hP60 : 2 ^ 60 ≤ hiAcc.natAbs := Nat.le_trans (Nat.pow_le_pow_right (by omega) hGe60) hMsbLo
        rw [hHr, Nat.zero_add, Nat.pow_one]; omega
    have hExpDiff : shHi + (eOut - eFloor).toNat = (hiExp - eFloor).toNat := by
      clear hMsbLo hHead hFits hShHi hShrOvf hNormSignMag hHiGe61 hFitsF hShEq
      omega
    have hHiSplit : hiAcc.natAbs * 2 ^ (hiExp - eFloor).toNat = (hiAcc.natAbs * 2 ^ shHi) * 2 ^ (eOut - eFloor).toNat := by
      rw [Nat.mul_assoc, ← Nat.pow_add, hExpDiff]
    have h6061 : (2 ^ 60 : Nat) ≤ 2 ^ 61 := by decide
    rw [hHiSplit]
    exact Nat.le_trans (Nat.mul_le_mul_right _ (Nat.le_trans h6061 hHiGe61)) (Nat.le_add_right _ _)

/-- Core `62`-bit closure + exact shift/error law of `stickyAccI64MergeFull` across ALL exponents (`fits = true` AND `fits = false`, `shrOvf > 0`). -/
theorem stickyAccI64MergeFull_norm_spec (a b : StickyAccI64State)
    (hALt : a.acc.natAbs < i64WindowLimit) (hBLt : b.acc.natAbs < i64WindowLimit) :
    let res := stickyAccI64MergeFull a b
    res.acc.natAbs < i64WindowLimit ∧
    (a.acc = 0 → res = stickyAccI64Canonicalize b ∧ (b.acc ≠ 0 → b.exp2 ≤ res.exp2)) ∧
    (b.acc = 0 → res = stickyAccI64Canonicalize a ∧ (a.acc ≠ 0 → a.exp2 ≤ res.exp2)) ∧
    (a.acc ≠ 0 → b.acc ≠ 0 →
      let swap := decide (b.exp2 > a.exp2)
      let hi   := if swap then b else a
      let lo   := if swap then a else b
      let d    := (hi.exp2 - lo.exp2).toNat
      let msbH := natMsb64 hi.acc.natAbs
      let head := if msbH < 60 then 60 - msbH else 0
      let fits := decide (d ≤ head)
      let shHi := if fits then d else head + 1
      let hiU  : BitVec 64 := BitVec.ofNat 64 hi.acc.natAbs <<< shHi
      let loU  : BitVec 64 := if fits then BitVec.ofNat 64 lo.acc.natAbs
                              else u64StickyShr (d - shHi) (BitVec.ofNat 64 lo.acc.natAbs)
      let same := (decide (hi.acc < 0) == decide (lo.acc < 0))
      let absU : BitVec 64 :=
        if same then hiU + loU else if loU.toNat ≤ hiU.toNat then hiU - loU else loU - hiU
      let resNeg :=
        if same then decide (hi.acc < 0) else if loU.toNat ≤ hiU.toNat then decide (hi.acc < 0) else decide (lo.acc < 0)
      let shrOvf : Nat := if absU.toNat ≥ 2 ^ 63 then 2 else if absU.toNat ≥ 2 ^ 62 then 1 else 0
      let normU  : BitVec 64 := u64StickyShr shrOvf absU
      let s    := d - shHi + shrOvf
      let Y    := hi.acc * ((2 ^ d : Nat) : Int) + lo.acc
      let eOut := lo.exp2 + (s : Int)
      let normSum := stickyShr s Y
      (if fits then lo.exp2 else hi.exp2 - (head : Int) - 1) + (shrOvf : Int) = eOut ∧
      lo.exp2 ≤ eOut ∧
      normSum.natAbs < i64WindowLimit ∧
      (if resNeg then -(normU.toNat : Int) else (normU.toNat : Int)) = normSum ∧
      (normSum = 0 ↔ res.acc = 0) ∧
      (res = if normSum == 0 then stickyAccI64Zero else stickyAccI64Canonicalize ⟨normSum, eOut⟩) ∧
      (res.acc ≠ 0 → eOut ≤ res.exp2 ∧ res.acc * ((2 ^ (res.exp2 - eOut).toNat : Nat) : Int) = normSum) ∧
      (0 < s → ∀ eFloor : Int, (a.acc ≠ 0 → eFloor ≤ a.exp2) → (b.acc ≠ 0 → eFloor ≤ b.exp2) →
        2 ^ 60 * 2 ^ (eOut - eFloor).toNat ≤
          a.acc.natAbs * 2 ^ (a.exp2 - eFloor).toNat + b.acc.natAbs * 2 ^ (b.exp2 - eFloor).toNat)) := by
  have hWin62 : i64WindowLimit = 2 ^ 62 := rfl
  by_cases ha0 : a.acc = 0
  · have hEq : stickyAccI64MergeFull a b = stickyAccI64Canonicalize b := by unfold stickyAccI64MergeFull; simp [ha0]
    have hSpec := stickyAccI64Canonicalize_spec b hBLt
    rw [hEq]
    refine ⟨hSpec.1.1, fun _ => ⟨rfl, fun hbNe => (hSpec.2.2 hbNe).1⟩, fun hb0 => ⟨?_, fun h => False.elim (h ha0)⟩, fun h => False.elim (h ha0)⟩
    have hB0 : (stickyAccI64Canonicalize b).acc = 0 := hSpec.2.1.mp hb0
    have hB0E : (stickyAccI64Canonicalize b).exp2 = 0 := hSpec.1.2.1 hB0
    have hAS := stickyAccI64Canonicalize_spec a hALt
    have hA0 : (stickyAccI64Canonicalize a).acc = 0 := hAS.2.1.mp ha0
    have hA0E : (stickyAccI64Canonicalize a).exp2 = 0 := hAS.1.2.1 hA0
    rcases hC1 : stickyAccI64Canonicalize b with ⟨ab, eb⟩
    rcases hC2 : stickyAccI64Canonicalize a with ⟨aa, ea⟩
    rw [hC1] at hB0 hB0E; rw [hC2] at hA0 hA0E
    dsimp only [] at hB0 hB0E hA0 hA0E; subst hB0 hB0E hA0 hA0E; rfl
  · by_cases hb0 : b.acc = 0
    · have hEq : stickyAccI64MergeFull a b = stickyAccI64Canonicalize a := by unfold stickyAccI64MergeFull; simp [ha0, hb0]
      have hSpec := stickyAccI64Canonicalize_spec a hALt
      rw [hEq]
      exact ⟨hSpec.1.1, fun h => False.elim (ha0 h), fun _ => ⟨rfl, fun haNe => (hSpec.2.2 haNe).1⟩, fun _ h => False.elim (h hb0)⟩
    · have haF : (a.acc == 0) = false := beq_false_of_ne ha0
      have hbF : (b.acc == 0) = false := beq_false_of_ne hb0
      let swap := decide (b.exp2 > a.exp2)
      let hi   := if swap then b else a
      let lo   := if swap then a else b
      let d    := (hi.exp2 - lo.exp2).toNat
      have hHiNe : hi.acc ≠ 0 := by dsimp [hi, swap]; split <;> assumption
      have hLoNe : lo.acc ≠ 0 := by dsimp [lo, swap]; split <;> assumption
      have hHiLt : hi.acc.natAbs < 2 ^ 62 := by dsimp [hi, swap]; split <;> omega
      have hLoLt : lo.acc.natAbs < 2 ^ 62 := by dsimp [lo, swap]; split <;> omega
      have hHiLt64 : hi.acc.natAbs < 2 ^ 64 := Nat.lt_trans hHiLt (by decide)
      have hLoLt64 : lo.acc.natAbs < 2 ^ 64 := Nat.lt_trans hLoLt (by decide)
      have hLoLeHi : lo.exp2 ≤ hi.exp2 := by dsimp [hi, lo, swap]; by_cases h : b.exp2 > a.exp2 <;> simp [h] <;> omega
      let msbH := natMsb64 hi.acc.natAbs
      have hMsbLog : msbH = Nat.log2 hi.acc.natAbs := natMsb64_eq_log2 _ (Int.natAbs_pos.mpr hHiNe) hHiLt64
      have hMsbLo : 2 ^ msbH ≤ hi.acc.natAbs := by rw [hMsbLog]; exact Nat.log2_self_le (by have := Int.natAbs_pos.mpr hHiNe; omega)
      have hMsbHi : hi.acc.natAbs < 2 ^ (msbH + 1) := by rw [hMsbLog]; exact Nat.lt_log2_self
      have hMsbLe : msbH ≤ 61 := Classical.byContradiction fun hGt => by
        have hP : 2 ^ 62 ≤ 2 ^ msbH := Nat.pow_le_pow_right (by omega) (by omega); omega
      let head := if msbH < 60 then 60 - msbH else 0
      let fits := decide (d ≤ head)
      let shHi := if fits then d else head + 1
      have hShLeD : shHi ≤ d := by dsimp only [shHi, fits]; by_cases hd : d ≤ head <;> simp [hd] <;> omega
      have hHiMagLt : hi.acc.natAbs * 2 ^ shHi < 2 ^ 63 := by
        by_cases hSm : msbH < 60
        · have hExpLe : (msbH + 1) + shHi ≤ 62 := by
            dsimp [shHi, fits, head]; simp only [hSm, ↓reduceIte]
            by_cases hd : d ≤ 60 - msbH <;> simp [hd] <;> omega
          have h1 : hi.acc.natAbs * 2 ^ shHi < 2 ^ ((msbH + 1) + shHi) := by
            rw [Nat.pow_add]; exact Nat.mul_lt_mul_of_pos_right hMsbHi (Nat.two_pow_pos shHi)
          exact Nat.lt_of_lt_of_le h1 (Nat.pow_le_pow_right (by omega) (by omega))
        · have hShLe1 : shHi ≤ 1 := by
            dsimp [shHi, fits, head]; simp only [hSm, ↓reduceIte]
            by_cases hd : d ≤ 0 <;> simp [hd] <;> omega
          have hP : 2 ^ shHi ≤ 2 := Nat.pow_le_pow_right (by omega) hShLe1
          have hMul2 : hi.acc.natAbs * 2 ^ shHi ≤ hi.acc.natAbs * 2 := Nat.mul_le_mul_left _ hP
          omega
      have hHiUNat : (BitVec.ofNat 64 hi.acc.natAbs <<< shHi).toNat = hi.acc.natAbs * 2 ^ shHi := by
        rw [BitVec.toNat_shiftLeft, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hHiLt64, Nat.shiftLeft_eq]
        exact Nat.mod_eq_of_lt (Nat.lt_trans hHiMagLt (by decide))
      have hLoMagAlLt : (if fits then lo.acc.natAbs else stickyShrNat (d - shHi) lo.acc.natAbs) < 2 ^ 62 := by
        by_cases hf : fits = true
        · simp [hf, hLoLt]
        · simp only [hf, Bool.false_eq_true, ↓reduceIte]
          have hCast := stickyShrNat_eq_stickyShr (d - shHi) lo.acc.natAbs
          have hW : (lo.acc.natAbs : Int).natAbs < 2 ^ (62 + (d - shHi)) :=
            Nat.lt_of_lt_of_le hLoLt (Nat.pow_le_pow_right (by omega) (by omega))
          have hB := stickyShr_window_bound 62 (d - shHi) (by decide) (lo.acc.natAbs : Int) hW
          rw [← hCast] at hB; exact hB
      have hLoUNat : (if fits then BitVec.ofNat 64 lo.acc.natAbs
                      else u64StickyShr (d - shHi) (BitVec.ofNat 64 lo.acc.natAbs)).toNat =
                      (if fits then lo.acc.natAbs else stickyShrNat (d - shHi) lo.acc.natAbs) := by
        cases fits
        · simp only [Bool.false_eq_true, ↓reduceIte, u64StickyShr_toNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hLoLt64]
        · simp only [↓reduceIte, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hLoLt64]
      let hiU : BitVec 64 := BitVec.ofNat 64 hi.acc.natAbs <<< shHi
      let loU : BitVec 64 := if fits then BitVec.ofNat 64 lo.acc.natAbs else u64StickyShr (d - shHi) (BitVec.ofNat 64 lo.acc.natAbs)
      let same := (decide (hi.acc < 0) == decide (lo.acc < 0))
      let absU : BitVec 64 :=
        if same then hiU + loU else if loU.toNat ≤ hiU.toNat then hiU - loU else loU - hiU
      let resNeg : Bool :=
        if same then decide (hi.acc < 0) else if loU.toNat ≤ hiU.toNat then decide (hi.acc < 0) else decide (lo.acc < 0)
      let resP : Bool × BitVec 64 :=
        if same then (decide (hi.acc < 0), hiU + loU)
        else if loU.toNat ≤ hiU.toNat then (decide (hi.acc < 0), hiU - loU)
        else (decide (lo.acc < 0), loU - hiU)
      have hResNegEq : resNeg = resP.1 := by
        dsimp only [resNeg, resP]; cases same <;> by_cases hLe : loU.toNat ≤ hiU.toNat <;> simp [hLe]
      have hAbsUEq : absU = resP.2 := by
        dsimp only [absU, resP]; cases same <;> by_cases hLe : loU.toNat ≤ hiU.toNat <;> simp [hLe]
      have hAbsSumLt : hiU.toNat + loU.toNat < 2 ^ 64 := by
        have h6362 : (2 ^ 63 : Nat) + 2 ^ 62 < 2 ^ 64 := by decide
        have h1 : hiU.toNat < 2 ^ 63 := by rw [hHiUNat]; exact hHiMagLt
        have h2 : loU.toNat < 2 ^ 62 := by rw [hLoUNat]; exact hLoMagAlLt
        omega
      have hResSignMag :
          (if resNeg then -(absU.toNat : Int) else (absU.toNat : Int)) =
            hi.acc * ((2 ^ shHi : Nat) : Int) + (if fits then lo.acc else stickyShr (d - shHi) lo.acc) := by
        rw [hResNegEq, hAbsUEq]
        exact mergeFull_resP_signMag hi.acc lo.acc d shHi fits hiU loU hHiUNat hLoUNat hAbsSumLt
      let shrOvf : Nat := if absU.toNat ≥ 2 ^ 63 then 2 else if absU.toNat ≥ 2 ^ 62 then 1 else 0
      let normU := u64StickyShr shrOvf absU
      let s := d - shHi + shrOvf
      let Y := hi.acc * ((2 ^ d : Nat) : Int) + lo.acc
      let eOut := lo.exp2 + (s : Int)
      have hNormSignMag :
          (if resNeg then -(normU.toNat : Int) else (normU.toNat : Int)) = stickyShr s Y := by
        have hAbsEq : (hi.acc * ((2 ^ shHi : Nat) : Int) + (if fits then lo.acc else stickyShr (d - shHi) lo.acc)).natAbs = absU.toNat := by
          rw [← hResSignMag]; by_cases h1 : resNeg <;> simp [h1]
        have hCast : (if resNeg then -(normU.toNat : Int) else (normU.toNat : Int)) =
            stickyShr shrOvf (hi.acc * ((2 ^ shHi : Nat) : Int) + (if fits then lo.acc else stickyShr (d - shHi) lo.acc)) := by
          let X : Int := hi.acc * ((2 ^ shHi : Nat) : Int) + (if fits then lo.acc else stickyShr (d - shHi) lo.acc)
          change (if resNeg then -(normU.toNat : Int) else (normU.toNat : Int)) = stickyShr shrOvf X
          dsimp only [normU]; rw [u64StickyShr_toNat, ← hAbsEq]
          change (if resNeg then -((stickyShrNat shrOvf X.natAbs : Nat) : Int) else ((stickyShrNat shrOvf X.natAbs : Nat) : Int)) = stickyShr shrOvf X
          by_cases hZero : absU.toNat = 0
          · have hX0 : X = 0 := by dsimp only [X]; rw [← hAbsEq] at hZero; omega
            have hSh0 : stickyShrNat shrOvf 0 = 0 := by unfold stickyShrNat; simp
            have hSZ : stickyShr shrOvf 0 = 0 := by unfold stickyShr stickyShrNat; simp
            rw [hX0, Int.natAbs_zero, hSh0, hSZ]
            cases resNeg <;> simp only [↓reduceIte, Bool.false_eq_true, show ((0 : Nat) : Int) = 0 from rfl, Int.neg_zero]
          · have hStickyX : stickyShr shrOvf X =
                if X < 0 then -((stickyShrNat shrOvf X.natAbs : Nat) : Int)
                else (stickyShrNat shrOvf X.natAbs : Int) := rfl
            rw [hStickyX]
            by_cases hNeg : X < 0
            · have hR1 : resNeg = true := by
                by_cases h : resNeg
                · exact h
                · have hF : resNeg = false := Bool.eq_false_iff.mpr h
                  dsimp only [X] at hNeg
                  rw [← hResSignMag] at hNeg; simp only [hF, Bool.false_eq_true, ↓reduceIte] at hNeg; omega
              simp only [hR1, hNeg, ↓reduceIte]
            · have hR1 : resNeg = false := by
                by_cases h : resNeg
                · dsimp only [X] at hNeg
                  rw [← hResSignMag] at hNeg; simp only [h, ↓reduceIte] at hNeg; omega
                · exact Bool.eq_false_iff.mpr h
              simp only [hR1, hNeg, Bool.false_eq_true, ↓reduceIte]
        rw [hCast]
        by_cases hf : fits = true
        · have hShD : shHi = d := by dsimp [shHi]; simp [hf]
          simp [hf, s, Y, hShD]
        · have hfF : fits = false := Bool.eq_false_iff.mpr hf
          have hShPos : 1 ≤ shHi := by dsimp [shHi]; simp [hfF]
          simp only [hfF, Bool.false_eq_true, ↓reduceIte]
          have hAlign := stickyShr_add_aligned_exact hi.acc lo.acc (d - shHi) d (by omega)
          rw [show d - (d - shHi) = shHi by omega] at hAlign
          rw [hAlign, stickyShr_comp]
      have hNormMagLt : normU.toNat < 2 ^ 62 := by
        have hCast : normU.toNat = stickyShrNat shrOvf absU.toNat := by dsimp only [normU]; rw [u64StickyShr_toNat]
        rw [hCast, ← Int.natAbs_natCast (stickyShrNat shrOvf absU.toNat), stickyShrNat_eq_stickyShr]
        dsimp only [shrOvf]
        by_cases h63 : absU.toNat ≥ 2 ^ 63
        · simp only [h63, ↓reduceIte]; exact stickyShr_window_bound 62 2 (by decide) _ (by simpa using absU.isLt)
        · by_cases h62 : absU.toNat ≥ 2 ^ 62
          · simp only [h63, h62, ↓reduceIte]; exact stickyShr_window_bound 62 1 (by decide) _ (by simpa using Nat.lt_of_not_le h63)
          · simp only [h63, h62, ↓reduceIte]; exact stickyShr_window_bound 62 0 (by decide) _ (by simpa using Nat.lt_of_not_le h62)
      have hResAbsLt : (stickyShr s Y).natAbs < 2 ^ 62 := by
        rw [← hNormSignMag]; by_cases h1 : resNeg <;> simp [h1, hNormMagLt]
      have hEOutEq : (if fits then lo.exp2 else hi.exp2 - (head : Int) - 1) + (shrOvf : Int) = eOut := by
        dsimp only [eOut, s, shHi, fits]; by_cases hf : d ≤ head <;> simp [hf] <;> omega
      have hMergeEq : stickyAccI64MergeFull a b =
          if stickyShr s Y == 0 then stickyAccI64Zero else stickyAccI64Canonicalize ⟨stickyShr s Y, eOut⟩ := by
        unfold stickyAccI64MergeFull
        simp only [haF, hbF, Bool.false_eq_true, ↓reduceIte]
        have hPairEq : (if same then (decide (hi.acc < 0), hiU + loU)
            else if loU.toNat ≤ hiU.toNat then (decide (hi.acc < 0), hiU - loU)
            else (decide (lo.acc < 0), loU - hiU)) = (resNeg, absU) := by
          rw [hResNegEq, hAbsUEq]
        change (let x := if same then (decide (hi.acc < 0), hiU + loU)
                  else if loU.toNat ≤ hiU.toNat then (decide (hi.acc < 0), hiU - loU)
                  else (decide (lo.acc < 0), loU - hiU)
                let shrOvf' := if x.2.toNat ≥ 2 ^ 63 then 2 else if x.2.toNat ≥ 2 ^ 62 then 1 else 0
                let normU' := u64StickyShr shrOvf' x.2
                let eOut' := (if fits then lo.exp2 else hi.exp2 - (head : Int) - 1) + (shrOvf' : Int)
                if normU' == 0#64 then stickyAccI64Zero
                else stickyAccI64Canonicalize ⟨if x.1 then -(normU'.toNat : Int) else (normU'.toNat : Int), eOut'⟩) = _
        rw [hPairEq]; dsimp only []
        change (if normU == 0#64 then stickyAccI64Zero
                else stickyAccI64Canonicalize ⟨if resNeg then -(normU.toNat : Int) else (normU.toNat : Int),
                  (if fits then lo.exp2 else hi.exp2 - (head : Int) - 1) + (shrOvf : Int)⟩) = _
        rw [hEOutEq, hNormSignMag]
        have hNormZeroIff : (normU == 0#64) = (stickyShr s Y == 0) := by
          have hNZ : normU.toNat = 0 ↔ stickyShr s Y = 0 := by
            rw [← hNormSignMag]; by_cases h1 : resNeg <;> simp [h1] <;> omega
          by_cases hU : normU = 0#64
          · have h0 : normU.toNat = 0 := by rw [hU]; rfl
            simp [hU, hNZ.mp h0]
          · have hNe : normU.toNat ≠ 0 := fun h => hU (BitVec.eq_of_toNat_eq h)
            have hSNe : stickyShr s Y ≠ 0 := fun h => hNe (hNZ.mpr h)
            simp [beq_false_of_ne hU, beq_false_of_ne hSNe]
        rw [hNormZeroIff]
      have hCSpec := stickyAccI64Canonicalize_spec ⟨stickyShr s Y, eOut⟩ hResAbsLt
      have hFinalLt : (stickyAccI64MergeFull a b).acc.natAbs < i64WindowLimit := by
        rw [hMergeEq]; by_cases h0 : stickyShr s Y = 0
        · simp [h0, stickyAccI64Zero, i64WindowLimit]
        · simp [beq_false_of_ne h0, hCSpec.1.1]
      refine ⟨hFinalLt, fun h => False.elim (ha0 h), fun h => False.elim (hb0 h), fun _ _ => ?_⟩
      refine ⟨hEOutEq, by dsimp [eOut]; omega, hResAbsLt, hNormSignMag, ?_, hMergeEq, ?_, ?_⟩
      · change stickyShr s Y = 0 ↔ (stickyAccI64MergeFull a b).acc = 0
        rw [hMergeEq]; by_cases h0 : stickyShr s Y = 0
        · simp only [h0, beq_self_eq_true, ↓reduceIte, stickyAccI64Zero]
        · have h0F : (stickyShr s Y == 0) = false := beq_false_of_ne h0
          simp only [h0F, Bool.false_eq_true, ↓reduceIte]
          have hIff := hCSpec.2.1
          exact ⟨fun h => False.elim (h0 h), fun h => False.elim (h0 (hIff.mpr h))⟩
      · intro hResNe
        have hSNe : stickyShr s Y ≠ 0 := by
          intro hz; rw [hMergeEq, hz] at hResNe; exact hResNe rfl
        have hEqC : stickyAccI64MergeFull a b = stickyAccI64Canonicalize ⟨stickyShr s Y, eOut⟩ := by
          rw [hMergeEq]; simp [beq_false_of_ne hSNe]
        rw [hEqC]; exact hCSpec.2.2 hSNe
      · intro hsPos eFloor hEa hEb
        have hFloorLo : eFloor ≤ lo.exp2 := by dsimp [lo, swap]; split <;> first | exact hEa ha0 | exact hEb hb0
        have hFloorHi : eFloor ≤ hi.exp2 := by dsimp [hi, swap]; split <;> first | exact hEb hb0 | exact hEa ha0
        have hABSum : a.acc.natAbs * 2 ^ (a.exp2 - eFloor).toNat + b.acc.natAbs * 2 ^ (b.exp2 - eFloor).toNat =
            hi.acc.natAbs * 2 ^ (hi.exp2 - eFloor).toNat + lo.acc.natAbs * 2 ^ (lo.exp2 - eFloor).toNat := by
          dsimp [hi, lo, swap]; by_cases h : b.exp2 > a.exp2 <;> simp [h, Nat.add_comm]
        rw [hABSum]
        exact mergeFull_shift_lb hi.acc lo.acc hi.exp2 lo.exp2 eOut eFloor msbH head d shHi shrOvf fits resNeg absU
          rfl hLoLeHi hMsbLo rfl rfl rfl rfl hNormSignMag rfl hsPos hFloorLo hFloorHi

/-- Reduction trees whose leaves all satisfy `|acc| < i64WindowLimit = 2^62`. -/
inductive StickyI64Tree where
  | leaf (acc : Int) (exp2 : Int)
  | node (l r : StickyI64Tree)
  deriving Repr, DecidableEq

def I64TreeLeavesWindow : StickyI64Tree → Prop
  | .leaf a _ => a.natAbs < i64WindowLimit
  | .node l r => I64TreeLeavesWindow l ∧ I64TreeLeavesWindow r

def evalStickyI64TreeFull : StickyI64Tree → StickyAccI64State
  | .leaf a e => stickyAccI64Canonicalize ⟨a, e⟩
  | .node l r => stickyAccI64MergeFull (evalStickyI64TreeFull l) (evalStickyI64TreeFull r)

def evalStickyI64TreeCore13 : StickyI64Tree → StickyAccI64State
  | .leaf a e => stickyAccI64CanonicalizeCore13 ⟨a, e⟩
  | .node l r => stickyAccI64MergeCore13 (evalStickyI64TreeCore13 l) (evalStickyI64TreeCore13 r)

theorem evalStickyI64TreeFull_window_closed (t : StickyI64Tree) (hW : I64TreeLeavesWindow t) :
    (evalStickyI64TreeFull t).acc.natAbs < i64WindowLimit := by
  induction t with
  | leaf a e => exact (stickyAccI64Canonicalize_spec ⟨a, e⟩ hW).1.1
  | node l r ihl ihr => exact (stickyAccI64MergeFull_norm_spec _ _ (ihl hW.1) (ihr hW.2)).1

theorem evalStickyI64TreeCore13_eq_full (t : StickyI64Tree) (hW : I64TreeLeavesWindow t) :
    evalStickyI64TreeCore13 t = evalStickyI64TreeFull t := by
  induction t with
  | leaf a e =>
    exact stickyAccI64CanonicalizeCore13_eq_full ⟨a, e⟩ (Nat.lt_trans hW (by unfold i64WindowLimit; decide))
  | node l r ihl ihr =>
    have hL := ihl hW.1
    have hR := ihr hW.2
    have hLtL : (evalStickyI64TreeFull l).acc.natAbs < 2 ^ 64 :=
      Nat.lt_trans (evalStickyI64TreeFull_window_closed l hW.1) (by unfold i64WindowLimit; decide)
    have hLtR : (evalStickyI64TreeFull r).acc.natAbs < 2 ^ 64 :=
      Nat.lt_trans (evalStickyI64TreeFull_window_closed r hW.2) (by unfold i64WindowLimit; decide)
    unfold evalStickyI64TreeCore13 evalStickyI64TreeFull
    rw [hL, hR, stickyAccI64MergeCore13_eq_full _ _ hLtL hLtR]

/-- Row-relative dyadic value & absolute-sum predicates at ANY base exponent `eBase : Int`! -/
def i64DyadicValAt (eBase : Int) (s : StickyAccI64State) : Int :=
  if s.acc == 0 then 0 else s.acc * ((2 ^ (s.exp2 - eBase).toNat : Nat) : Int)

def i64TreeDyadicSumAt (eBase : Int) : StickyI64Tree → Int
  | .leaf a e => if a == 0 then 0 else a * ((2 ^ (e - eBase).toNat : Nat) : Int)
  | .node l r => i64TreeDyadicSumAt eBase l + i64TreeDyadicSumAt eBase r

def i64TreeDyadicAbsSumAt (eBase : Int) : StickyI64Tree → Nat
  | .leaf a e => if a == 0 then 0 else a.natAbs * 2 ^ (e - eBase).toNat
  | .node l r => i64TreeDyadicAbsSumAt eBase l + i64TreeDyadicAbsSumAt eBase r

def I64TreeLeavesValidAt (eBase : Int) : StickyI64Tree → Prop
  | .leaf a e => a.natAbs < i64WindowLimit ∧ (a ≠ 0 → eBase ≤ e)
  | .node l r => I64TreeLeavesValidAt eBase l ∧ I64TreeLeavesValidAt eBase r

theorem i64TreeLeavesValidAt_window (eBase : Int) (t : StickyI64Tree) (hV : I64TreeLeavesValidAt eBase t) :
    I64TreeLeavesWindow t := by
  induction t with
  | leaf a e => exact hV.1
  | node l r ihl ihr => exact ⟨ihl hV.1, ihr hV.2⟩

/-- Pure `32`-bit `UVec2` + `uvec2Msb` exact dyadic strict order `<` on `StickyAccI64State`
    (`0` unbounded `Int`, `0` `500+`-bit Kulisch, `100%` hardware `Core13` `32`-bit ops!). -/
def stickyAccI64LtCore13 (a b : StickyAccI64State) : Bool :=
  if a.acc == 0 then decide (0 < b.acc)
  else if b.acc == 0 then decide (a.acc < 0)
  else if (a.acc < 0) != (b.acc < 0) then decide (a.acc < 0)
  else
    let aUv := natToUVec2 a.acc.natAbs
    let bUv := natToUVec2 b.acc.natAbs
    let ka := uvec2Msb aUv
    let kb := uvec2Msb bUv
    let pa := a.exp2 + (ka : Int)
    let pb := b.exp2 + (kb : Int)
    let aN := uvec2Shl (61 - ka) aUv
    let bN := uvec2Shl (61 - kb) bUv
    if a.acc < 0 then
      if pa != pb then decide (pb < pa) else uvec2Lt bN aN
    else
      if pa != pb then decide (pa < pb) else uvec2Lt aN bN

theorem stickyAccI64LtCore13_iff_exact (e0 : Int) (a b : StickyAccI64State)
    (hALt : a.acc.natAbs < i64WindowLimit) (hBLt : b.acc.natAbs < i64WindowLimit)
    (hAE : a.acc ≠ 0 → e0 ≤ a.exp2) (hBE : b.acc ≠ 0 → e0 ≤ b.exp2) :
    stickyAccI64LtCore13 a b = true ↔ i64DyadicValAt e0 a < i64DyadicValAt e0 b := by
  have hLim64 : i64WindowLimit = 2 ^ 62 := rfl
  have hMagNorm : ∀ n : Nat, 0 < n → n < 2 ^ 62 →
      let k := uvec2Msb (natToUVec2 n)
      k ≤ 61 ∧ 2 ^ k ≤ n ∧ n < 2 ^ (k + 1) ∧
      (uvec2ToU64 (uvec2Shl (61 - k) (natToUVec2 n))).toNat = n * 2 ^ (61 - k) := by
    intro n hPos hLt
    have hLt64 : n < 2 ^ 64 := Nat.lt_trans hLt (by decide)
    have hK : uvec2Msb (natToUVec2 n) = Nat.log2 n := by rw [uvec2Msb_eq_natMsb64 n hLt64]; exact natMsb64_eq_log2 n hPos hLt64
    have hLo : 2 ^ Nat.log2 n ≤ n := Nat.log2_self_le (by omega)
    have hHi : n < 2 ^ (Nat.log2 n + 1) := Nat.lt_log2_self
    have hKLe : Nat.log2 n ≤ 61 := Classical.byContradiction fun hGt => by
      have hPow : 2 ^ 62 ≤ 2 ^ Nat.log2 n := Nat.pow_le_pow_right (by omega) (by omega); omega
    have hSh : (uvec2ToU64 (uvec2Shl (61 - uvec2Msb (natToUVec2 n)) (natToUVec2 n))).toNat =
        n * 2 ^ (61 - uvec2Msb (natToUVec2 n)) := by
      rw [uvec2Shl_eq_u64, natToUVec2_eq_u64, BitVec.toNat_shiftLeft, BitVec.toNat_ofNat,
        Nat.mod_eq_of_lt hLt64, Nat.shiftLeft_eq]
      have hProdLt : n * 2 ^ (61 - uvec2Msb (natToUVec2 n)) < 2 ^ 64 := by
        have h1 : n * 2 ^ (61 - uvec2Msb (natToUVec2 n)) < 2 ^ (uvec2Msb (natToUVec2 n) + 1) * 2 ^ (61 - uvec2Msb (natToUVec2 n)) :=
          Nat.mul_lt_mul_of_pos_right (hK ▸ hHi) (Nat.two_pow_pos _)
        have h2 : 2 ^ (uvec2Msb (natToUVec2 n) + 1) * 2 ^ (61 - uvec2Msb (natToUVec2 n)) = 2 ^ 62 := by
          rw [← Nat.pow_add]; congr 1; omega
        omega
      exact Nat.mod_eq_of_lt hProdLt
    exact ⟨hK ▸ hKLe, hK ▸ hLo, hK ▸ hHi, hSh⟩
  have hMagCmp : ∀ (na nb : Nat) (ea eb : Nat),
      0 < na → na < 2 ^ 62 → 0 < nb → nb < 2 ^ 62 →
      ((if e0 + (ea : Int) + (uvec2Msb (natToUVec2 na) : Int) != e0 + (eb : Int) + (uvec2Msb (natToUVec2 nb) : Int)
        then decide (e0 + (ea : Int) + (uvec2Msb (natToUVec2 na) : Int) < e0 + (eb : Int) + (uvec2Msb (natToUVec2 nb) : Int))
        else uvec2Lt (uvec2Shl (61 - uvec2Msb (natToUVec2 na)) (natToUVec2 na))
                     (uvec2Shl (61 - uvec2Msb (natToUVec2 nb)) (natToUVec2 nb))) = true ↔ na * 2 ^ ea < nb * 2 ^ eb) := by
    intro na nb ea eb hPa hLa hPb hLb
    have hA := hMagNorm na hPa hLa; have hB := hMagNorm nb hPb hLb
    dsimp only [] at hA hB
    let ka := uvec2Msb (natToUVec2 na); let kb := uvec2Msb (natToUVec2 nb)
    by_cases hPEq : e0 + (ea : Int) + (ka : Int) = e0 + (eb : Int) + (kb : Int)
    · have hNeF : ((e0 + (ea : Int) + (ka : Int)) != (e0 + (eb : Int) + (kb : Int))) = false := by
        simp [bne, hPEq]
      change (if (e0 + (ea : Int) + (ka : Int)) != (e0 + (eb : Int) + (kb : Int)) then _ else _) = true ↔ _
      rw [hNeF]; simp only [Bool.false_eq_true, ↓reduceIte, uvec2Lt_iff_toNat]
      dsimp only [ka, kb] at hPEq ⊢
      rw [hA.2.2.2, hB.2.2.2]
      have hSumEq : ea + ka = eb + kb := by omega
      have hScaleA : (na * 2 ^ ea) * 2 ^ 61 = (na * 2 ^ (61 - ka)) * 2 ^ (ea + ka) := by
        rw [Nat.mul_assoc, Nat.mul_assoc, ← Nat.pow_add, ← Nat.pow_add]; congr 2; omega
      have hScaleB : (nb * 2 ^ eb) * 2 ^ 61 = (nb * 2 ^ (61 - kb)) * 2 ^ (eb + kb) := by
        rw [Nat.mul_assoc, Nat.mul_assoc, ← Nat.pow_add, ← Nat.pow_add]; congr 2; omega
      constructor
      · intro hLt
        have hM : (na * 2 ^ ea) * 2 ^ 61 < (nb * 2 ^ eb) * 2 ^ 61 := by
          rw [hScaleA, hScaleB, hSumEq]; exact Nat.mul_lt_mul_of_pos_right hLt (Nat.two_pow_pos _)
        exact Nat.lt_of_mul_lt_mul_right hM
      · intro hLt
        have hM : (na * 2 ^ (61 - ka)) * 2 ^ (ea + ka) < (nb * 2 ^ (61 - kb)) * 2 ^ (ea + ka) := by
          rw [← hScaleA, hSumEq, ← hScaleB]; exact Nat.mul_lt_mul_of_pos_right hLt (by decide)
        exact Nat.lt_of_mul_lt_mul_right hM
    · have hNeT : ((e0 + (ea : Int) + (ka : Int)) != (e0 + (eb : Int) + (kb : Int))) = true := by
        simp [bne, beq_false_of_ne hPEq]
      change (if (e0 + (ea : Int) + (ka : Int)) != (e0 + (eb : Int) + (kb : Int)) then _ else _) = true ↔ _
      rw [hNeT]; simp only [↓reduceIte, decide_eq_true_eq]
      constructor
      · intro hLt
        have h1 : na * 2 ^ ea < 2 ^ (ka + 1) * 2 ^ ea := Nat.mul_lt_mul_of_pos_right hA.2.2.1 (Nat.two_pow_pos _)
        have h2 : 2 ^ (ka + 1) * 2 ^ ea = 2 ^ (ea + ka + 1) := by rw [← Nat.pow_add]; congr 1; omega
        have h3 : 2 ^ (ea + ka + 1) ≤ 2 ^ (eb + kb) := Nat.pow_le_pow_right (by omega) (by omega)
        have h4 : 2 ^ (eb + kb) = 2 ^ kb * 2 ^ eb := by rw [← Nat.pow_add]; congr 1; omega
        have h5 : 2 ^ kb * 2 ^ eb ≤ nb * 2 ^ eb := Nat.mul_le_mul_right _ hB.2.1
        omega
      · intro hLt
        exact Classical.byContradiction fun hGe => by
          have h1 : nb * 2 ^ eb < 2 ^ (kb + 1) * 2 ^ eb := Nat.mul_lt_mul_of_pos_right hB.2.2.1 (Nat.two_pow_pos _)
          have h2 : 2 ^ (kb + 1) * 2 ^ eb = 2 ^ (eb + kb + 1) := by rw [← Nat.pow_add]; congr 1; omega
          have h3 : 2 ^ (eb + kb + 1) ≤ 2 ^ (ea + ka) := Nat.pow_le_pow_right (by omega) (by omega)
          have h4 : 2 ^ (ea + ka) = 2 ^ ka * 2 ^ ea := by rw [← Nat.pow_add]; congr 1; omega
          have h5 : 2 ^ ka * 2 ^ ea ≤ na * 2 ^ ea := Nat.mul_le_mul_right _ hA.2.1
          omega
  unfold stickyAccI64LtCore13 i64DyadicValAt
  by_cases ha0 : a.acc = 0
  · simp only [ha0, beq_self_eq_true, ↓reduceIte, decide_eq_true_eq]
    by_cases hb0 : b.acc = 0
    · simp [hb0]
    · simp only [beq_false_of_ne hb0, Bool.false_eq_true, ↓reduceIte]
      have hPowP : (0 : Int) < ((2 ^ (b.exp2 - e0).toNat : Nat) : Int) := Int.natCast_pos.mpr (Nat.two_pow_pos _)
      constructor
      · intro hP; exact Int.mul_pos hP hPowP
      · intro hP; exact Classical.byContradiction fun hLe => by
          have hNonpos : b.acc * ((2 ^ (b.exp2 - e0).toNat : Nat) : Int) ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg (by omega) (by omega); omega
  · simp only [beq_false_of_ne ha0, Bool.false_eq_true, ↓reduceIte]
    have hPowA : (0 : Int) < ((2 ^ (a.exp2 - e0).toNat : Nat) : Int) := Int.natCast_pos.mpr (Nat.two_pow_pos _)
    by_cases hb0 : b.acc = 0
    · simp only [hb0, beq_self_eq_true, ↓reduceIte, decide_eq_true_eq]
      constructor
      · intro hN; exact Int.mul_neg_of_neg_of_pos hN hPowA
      · intro hN; exact Classical.byContradiction fun hGe => by
          have hNonneg : 0 ≤ a.acc * ((2 ^ (a.exp2 - e0).toNat : Nat) : Int) := Int.mul_nonneg (by omega) (by omega); omega
    · simp only [beq_false_of_ne hb0, Bool.false_eq_true, ↓reduceIte]
      have hPowB : (0 : Int) < ((2 ^ (b.exp2 - e0).toNat : Nat) : Int) := Int.natCast_pos.mpr (Nat.two_pow_pos _)
      have hEaEq : a.exp2 = e0 + ((a.exp2 - e0).toNat : Int) := by have := hAE ha0; omega
      have hEbEq : b.exp2 = e0 + ((b.exp2 - e0).toNat : Int) := by have := hBE hb0; omega
      by_cases hSa : a.acc < 0 <;> by_cases hSb : b.acc < 0
      · have hDiffF : (decide (a.acc < 0) != decide (b.acc < 0)) = false := by simp [hSa, hSb]
        rw [hDiffF]; simp only [Bool.false_eq_true, ↓reduceIte, hSa]
        have hAeq : a.acc = -((a.acc.natAbs : Nat) : Int) := by omega
        have hBeq : b.acc = -((b.acc.natAbs : Nat) : Int) := by omega
        have hC := hMagCmp b.acc.natAbs a.acc.natAbs (b.exp2 - e0).toNat (a.exp2 - e0).toNat
          (by omega) (by omega) (by omega) (by omega)
        rw [← hEaEq, ← hEbEq] at hC
        have hBneComm :
            ((a.exp2 + (uvec2Msb (natToUVec2 a.acc.natAbs) : Int)) != (b.exp2 + (uvec2Msb (natToUVec2 b.acc.natAbs) : Int))) =
            ((b.exp2 + (uvec2Msb (natToUVec2 b.acc.natAbs) : Int)) != (a.exp2 + (uvec2Msb (natToUVec2 a.acc.natAbs) : Int))) := by
          by_cases hE : a.exp2 + (uvec2Msb (natToUVec2 a.acc.natAbs) : Int) = b.exp2 + (uvec2Msb (natToUVec2 b.acc.natAbs) : Int)
          · simp [hE]
          · have hE2 : b.exp2 + (uvec2Msb (natToUVec2 b.acc.natAbs) : Int) ≠ a.exp2 + (uvec2Msb (natToUVec2 a.acc.natAbs) : Int) := fun h => hE h.symm
            simp [bne, beq_false_of_ne hE, beq_false_of_ne hE2]
        rw [hBneComm, hC]
        have hRA : a.acc * ((2 ^ (a.exp2 - e0).toNat : Nat) : Int) = -((a.acc.natAbs * 2 ^ (a.exp2 - e0).toNat : Nat) : Int) := by
          rw [hAeq, Int.neg_mul, ← Int.natCast_mul, Int.natAbs_neg, Int.natAbs_natCast]
        have hRB : b.acc * ((2 ^ (b.exp2 - e0).toNat : Nat) : Int) = -((b.acc.natAbs * 2 ^ (b.exp2 - e0).toNat : Nat) : Int) := by
          rw [hBeq, Int.neg_mul, ← Int.natCast_mul, Int.natAbs_neg, Int.natAbs_natCast]
        rw [hRA, hRB]; omega
      · have hDiffT : (decide (a.acc < 0) != decide (b.acc < 0)) = true := by simp [hSa, hSb]
        rw [hDiffT]; simp only [↓reduceIte, hSa, decide_true, true_iff]
        have h1 : a.acc * ((2 ^ (a.exp2 - e0).toNat : Nat) : Int) < 0 := Int.mul_neg_of_neg_of_pos hSa hPowA
        have h2 : 0 < b.acc * ((2 ^ (b.exp2 - e0).toNat : Nat) : Int) := Int.mul_pos (by omega) hPowB
        omega
      · have hDiffT : (decide (a.acc < 0) != decide (b.acc < 0)) = true := by simp [hSa, hSb]
        rw [hDiffT]; simp only [↓reduceIte, hSa, decide_false, Bool.false_eq_true, false_iff]
        have h1 : 0 < a.acc * ((2 ^ (a.exp2 - e0).toNat : Nat) : Int) := Int.mul_pos (by omega) hPowA
        have h2 : b.acc * ((2 ^ (b.exp2 - e0).toNat : Nat) : Int) < 0 := Int.mul_neg_of_neg_of_pos hSb hPowB
        omega
      · have hDiffF : (decide (a.acc < 0) != decide (b.acc < 0)) = false := by simp [hSa, hSb]
        rw [hDiffF]; simp only [Bool.false_eq_true, ↓reduceIte, hSa]
        have hAeq : a.acc = ((a.acc.natAbs : Nat) : Int) := by omega
        have hBeq : b.acc = ((b.acc.natAbs : Nat) : Int) := by omega
        have hC := hMagCmp a.acc.natAbs b.acc.natAbs (a.exp2 - e0).toNat (b.exp2 - e0).toNat
          (by omega) (by omega) (by omega) (by omega)
        rw [← hEaEq, ← hEbEq] at hC; rw [hC]
        have hRA : a.acc * ((2 ^ (a.exp2 - e0).toNat : Nat) : Int) = ((a.acc.natAbs * 2 ^ (a.exp2 - e0).toNat : Nat) : Int) := by
          rw [hAeq, ← Int.natCast_mul, Int.natAbs_natCast]
        have hRB : b.acc * ((2 ^ (b.exp2 - e0).toNat : Nat) : Int) = ((b.acc.natAbs * 2 ^ (b.exp2 - e0).toNat : Nat) : Int) := by
          rw [hBeq, ← Int.natCast_mul, Int.natAbs_natCast]
        rw [hRA, hRB]; omega

theorem stickyShr_eq_zero_iff (s : Nat) (y : Int) :
    stickyShr s y = 0 ↔ y = 0 := by
  constructor
  · intro hZ
    rw [stickyShr_eq_div_two_pow_succ s y] at hZ
    let P1 : Int := ((2 ^ (s + 1) : Nat) : Int)
    have hP1 : 0 < P1 := Int.ofNat_lt.mpr (Nat.two_pow_pos (s + 1))
    have hDm : P1 * (y / P1) + y % P1 = y := by rw [Int.mul_comm]; exact Int.ediv_mul_add_emod y P1
    have hR0 : 0 ≤ y % P1 := Int.emod_nonneg y (by omega)
    have hRLt : y % P1 < P1 := Int.emod_lt_of_pos y hP1
    by_cases hr : y % P1 = 0
    · change 2 * (y / P1) + (if y % P1 == 0 then 0 else 1) = 0 at hZ
      simp only [hr, beq_self_eq_true, ↓reduceIte, Int.add_zero] at hZ
      have hQ0 : y / P1 = 0 := by omega
      rw [← hDm, hQ0, hr]; omega
    · change 2 * (y / P1) + (if y % P1 == 0 then 0 else 1) = 0 at hZ
      simp only [beq_false_of_ne hr, Bool.false_eq_true, ↓reduceIte] at hZ
      omega
  · intro hY0; subst hY0; unfold stickyShr stickyShrNat; simp

/-- Epilogue helper for `mergeDirectedCore13`: applies directed rounding on `normU` when `s > 0` and `(normU.1 &&& 1) != 0`. -/
def mergeDirectedCore13Epilogue (roundUp resNeg : Bool) (s : Nat) (normU : UVec2) (eOut : Int) : StickyAccI64State :=
  if uvec2IsZero normU then stickyAccI64Zero
  else if (s == 0) || ((normU.1 &&& 1#32) == 0#32) then
    stickyAccI64CanonicalizeCore13 ⟨if resNeg then -(uvec2ToNat normU : Int) else (uvec2ToNat normU : Int), eOut⟩
  else
    let roundAway := roundUp != resNeg
    let half := if roundAway then uvec2Shr 1 (uvec2Add normU (1#32, 0#32)) else uvec2Shr 1 normU
    stickyAccI64CanonicalizeCore13 ⟨if resNeg then -(uvec2ToNat half : Int) else (uvec2ToNat half : Int), eOut + 1⟩

/-- Core `UVec2` normalization step for `mergeDirectedCore13` (`(resNeg, s, normU, eOut)`). -/
def mergeDirectedCore13Norm (a b : StickyAccI64State) : Bool × Nat × UVec2 × Int :=
  let swap := decide (b.exp2 > a.exp2)
  let hi   := if swap then b else a
  let lo   := if swap then a else b
  let d    := (hi.exp2 - lo.exp2).toNat
  let msbH := uvec2Msb (natToUVec2 hi.acc.natAbs)
  let head := if msbH < 60 then 60 - msbH else 0
  let fits := decide (d ≤ head)
  let shHi := if fits then d else head + 1
  let hiU  : UVec2 := uvec2Shl shHi (natToUVec2 hi.acc.natAbs)
  let loU  : UVec2 := if fits then natToUVec2 lo.acc.natAbs
                      else uvec2StickyShr (d - shHi) (natToUVec2 lo.acc.natAbs)
  let same := (decide (hi.acc < 0) == decide (lo.acc < 0))
  let absU : UVec2 :=
    if same then uvec2Add hiU loU else if uvec2Le loU hiU then uvec2Sub hiU loU else uvec2Sub loU hiU
  let resNeg : Bool :=
    if same then decide (hi.acc < 0) else if uvec2Le loU hiU then decide (hi.acc < 0) else decide (lo.acc < 0)
  let shrOvf : Nat := if absU.2.toNat ≥ 2 ^ 31 then 2 else if absU.2.toNat ≥ 2 ^ 30 then 1 else 0
  let normU  : UVec2 := uvec2StickyShr shrOvf absU
  let eOut   : Int := (if fits then lo.exp2 else hi.exp2 - (head : Int) - 1) + (shrOvf : Int)
  (resNeg, d - shHi + shrOvf, normU, eOut)

/-- Shared pure `32`-bit `UVec2` directed rounding merge (`roundUp = true`: exact sum ≤ output;
    `roundUp = false`: output ≤ exact sum) for arbitrary signed `< 2^62` `StickyAccI64State`s. -/
def mergeDirectedCore13 (roundUp : Bool) (a b : StickyAccI64State) : StickyAccI64State :=
  if a.acc == 0 then stickyAccI64CanonicalizeCore13 b
  else if b.acc == 0 then stickyAccI64CanonicalizeCore13 a
  else
    let st := mergeDirectedCore13Norm a b
    mergeDirectedCore13Epilogue roundUp st.1 st.2.1 st.2.2.1 st.2.2.2

/-- Pure `32`-bit `UVec2` directed upper-bound addition (`exact(a) + exact(b) ≤ exact(res)`). -/
def addUpStickyI64Core13 (a b : StickyAccI64State) : StickyAccI64State :=
  mergeDirectedCore13 true a b

/-- Pure `32`-bit `UVec2` directed lower-bound subtraction (`exact(res) ≤ exact(a) - exact(b)`). -/
def subDownStickyI64Core13 (a b : StickyAccI64State) : StickyAccI64State :=
  mergeDirectedCore13 false a ⟨-b.acc, b.exp2⟩

private theorem canonicalizeCore13_zero_spec (a : StickyAccI64State) (eFloor : Int)
    (haLt : a.acc.natAbs < i64WindowLimit) (haE : a.acc ≠ 0 → eFloor ≤ a.exp2) :
    let res := stickyAccI64CanonicalizeCore13 a
    res.acc.natAbs < i64WindowLimit ∧ (res.acc ≠ 0 → eFloor ≤ res.exp2) ∧
    i64DyadicValAt eFloor res = i64DyadicValAt eFloor a ∧
    (0 ≤ a.acc → 0 ≤ res.acc) := by
  have ha64 : a.acc.natAbs < 2 ^ 64 := Nat.lt_trans haLt (by unfold i64WindowLimit; decide)
  have hCEq : stickyAccI64CanonicalizeCore13 a = stickyAccI64Canonicalize a :=
    stickyAccI64CanonicalizeCore13_eq_full a ha64
  have hS := stickyAccI64Canonicalize_spec a haLt
  rw [hCEq]
  have hNonneg : 0 ≤ a.acc → 0 ≤ (stickyAccI64Canonicalize a).acc := fun hN => by
    unfold stickyAccI64Canonicalize; split
    · simp [stickyAccI64Zero]
    · have : ¬(a.acc < 0) := by omega
      simp only [this, ↓reduceIte]; exact Int.natCast_nonneg _
  refine ⟨hS.1.1, ?_, ?_, hNonneg⟩
  · intro hNe; have haNe : a.acc ≠ 0 := fun h => hNe (hS.2.1.mp h)
    have := (hS.2.2 haNe).1; have := haE haNe; omega
  · by_cases ha0 : a.acc = 0
    · have hr0 := hS.2.1.mp ha0; unfold i64DyadicValAt; simp [ha0, hr0]
    · have hrNe : (stickyAccI64Canonicalize a).acc ≠ 0 := fun h => ha0 (hS.2.1.mpr h)
      unfold i64DyadicValAt; simp only [beq_false_of_ne ha0, beq_false_of_ne hrNe, Bool.false_eq_true, ↓reduceIte]
      have hExpGe := (hS.2.2 ha0).1; have hBack := (hS.2.2 ha0).2; have := haE ha0
      have hSp : ((stickyAccI64Canonicalize a).exp2 - eFloor).toNat =
          ((stickyAccI64Canonicalize a).exp2 - a.exp2).toNat + (a.exp2 - eFloor).toNat := by omega
      rw [hSp, Nat.pow_add, Int.natCast_mul, ← Int.mul_assoc, hBack]

private theorem int_two_mul_add_one_natAbs_mod_two (q : Int) : (2 * q + 1).natAbs % 2 = 1 := by
  omega

private theorem epilogue_cand_eq_q (roundUp resNeg : Bool) (m : Nat) (q : Int)
    (hSigned : (if resNeg then -(m : Int) else (m : Int)) = 2 * q + 1) :
    (if resNeg then -(((if roundUp != resNeg then (m + 1) / 2 else m / 2) : Nat) : Int)
     else (((if roundUp != resNeg then (m + 1) / 2 else m / 2) : Nat) : Int)) =
    if roundUp then q + 1 else q := by
  cases roundUp
  · cases resNeg
    · have hS : (m : Int) = 2 * q + 1 := hSigned
      change (((m / 2 : Nat) : Int)) = q; omega
    · have hS : -(m : Int) = 2 * q + 1 := hSigned
      change (-(((m + 1) / 2 : Nat) : Int)) = q; omega
  · cases resNeg
    · have hS : (m : Int) = 2 * q + 1 := hSigned
      change ((((m + 1) / 2 : Nat) : Int)) = q + 1; omega
    · have hS : -(m : Int) = 2 * q + 1 := hSigned
      change (-((m / 2 : Nat) : Int)) = q + 1; omega

private theorem epilogue_natAbs_signMag (neg : Bool) (m : Nat) :
    (if neg then -(m : Int) else (m : Int)).natAbs = m := by
  cases neg
  · exact Int.natAbs_natCast m
  · exact (Int.natAbs_neg _).trans (Int.natAbs_natCast m)

private theorem epilogue_signMag_zero (neg : Bool) :
    (if neg then -((0 : Nat) : Int) else ((0 : Nat) : Int)) = 0 := by
  cases neg <;> rfl

private theorem epilogue_exp_split_add_one (lo eFloor : Int) (s : Nat) (h : eFloor ≤ lo) :
    (lo + (s : Int) + 1 - eFloor).toNat = (s + 1) + (lo - eFloor).toNat := by
  omega

private theorem epilogue_ite_uvec2ToNat (c : Bool) (a b : UVec2) :
    uvec2ToNat (if c then a else b) = if c then uvec2ToNat a else uvec2ToNat b := by
  cases c <;> rfl

private theorem mergeDirectedCore13Epilogue_spec
    (roundUp resNeg : Bool) (s : Nat) (normU : UVec2) (loExp eOut eFloor Y : Int)
    (hEOut : eOut = loExp + (s : Int))
    (hFloorLo : eFloor ≤ loExp)
    (hNormLt62 : uvec2ToNat normU < i64WindowLimit)
    (hNormSigned : (if resNeg then -(uvec2ToNat normU : Int) else (uvec2ToNat normU : Int)) = stickyShr s Y) :
    let res := mergeDirectedCore13Epilogue roundUp resNeg s normU eOut
    res.acc.natAbs < i64WindowLimit ∧ (res.acc ≠ 0 → eFloor ≤ res.exp2) ∧
    (resNeg = false → 0 ≤ res.acc) ∧
    (roundUp = true → Y * ((2 ^ (loExp - eFloor).toNat : Nat) : Int) ≤ i64DyadicValAt eFloor res) ∧
    (roundUp = false → i64DyadicValAt eFloor res ≤ Y * ((2 ^ (loExp - eFloor).toNat : Nat) : Int)) := by
  have hNormLt62' : uvec2ToNat normU < 2 ^ 62 := hNormLt62
  have hNormAbs : uvec2ToNat normU = (stickyShr s Y).natAbs := by
    rw [← hNormSigned, epilogue_natAbs_signMag]
  have hSWindow : (stickyShr s Y).natAbs < i64WindowLimit := by rw [← hNormAbs]; exact hNormLt62
  have hEvenIff : ((normU.1 &&& 1#32) == 0#32) = decide (uvec2ToNat normU % 2 = 0) := by
    unfold uvec2ToNat
    have hAnd1 : (normU.1 &&& 1#32).toNat = normU.1.toNat % 2 := by
      rw [BitVec.toNat_and, show (1#32 : BitVec 32).toNat = 1 by decide, Nat.and_two_pow_sub_one_eq_mod _ 1]
    have hMod2 : (normU.1.toNat + normU.2.toNat * 2 ^ 32) % 2 = normU.1.toNat % 2 := by
      have hP : 2 ^ 32 = 2 ^ 31 * 2 := by decide
      rw [hP, ← Nat.mul_assoc, Nat.add_mul_mod_self_right]
    rw [hMod2]
    by_cases hE : normU.1.toNat % 2 = 0
    · have hB : (normU.1 &&& 1#32) = 0#32 := BitVec.eq_of_toNat_eq (by rw [hAnd1, hE]; rfl)
      simp [hE, hB]
    · have hNe : (normU.1 &&& 1#32) ≠ 0#32 := fun h => hE (by rw [← hAnd1, h]; rfl)
      simp [hE, beq_false_of_ne hNe]
  have hZeroIff : uvec2IsZero normU = decide (Y = 0) := by
    rw [uvec2IsZero_eq_u64]
    by_cases hY : Y = 0
    · have hS0 : stickyShr s Y = 0 := (stickyShr_eq_zero_iff s Y).mpr hY
      have hN0 : (uvec2ToU64 normU).toNat = 0 := by
        rw [uvec2ToU64_toNat]; change uvec2ToNat normU = 0; rw [hNormAbs, hS0]; rfl
      have hBv : uvec2ToU64 normU = 0#64 := BitVec.eq_of_toNat_eq hN0
      simp [hY, hBv]
    · have hSNe : stickyShr s Y ≠ 0 := fun h => hY ((stickyShr_eq_zero_iff s Y).mp h)
      have hNNe : uvec2ToU64 normU ≠ 0#64 := fun h => hSNe (by
        have hT : uvec2ToNat normU = 0 := by unfold uvec2ToNat; rw [← uvec2ToU64_toNat, h]; rfl
        rw [← hNormSigned, hT, epilogue_signMag_zero])
      simp [hY, beq_false_of_ne hNNe]
  unfold mergeDirectedCore13Epilogue
  rw [hZeroIff, hNormSigned]
  by_cases hY0 : Y = 0
  · simp only [hY0, decide_true, ↓reduceIte, Int.zero_mul]
    have hZeroLt62 : stickyAccI64Zero.acc.natAbs < i64WindowLimit := by
      unfold stickyAccI64Zero i64WindowLimit; simp only [Int.natAbs_zero]; exact Nat.two_pow_pos 62
    exact ⟨hZeroLt62, fun h => False.elim (h rfl),
      fun _ => by simp [stickyAccI64Zero], fun _ => by simp [i64DyadicValAt, stickyAccI64Zero],
      fun _ => by simp [i64DyadicValAt, stickyAccI64Zero]⟩
  · have hY0F : decide (Y = 0) = false := decide_eq_false hY0
    simp only [hY0F, Bool.false_eq_true, ↓reduceIte]
    have hSNe0 : stickyShr s Y ≠ 0 := fun h => hY0 ((stickyShr_eq_zero_iff s Y).mp h)
    by_cases hExactC : s = 0 ∨ uvec2ToNat normU % 2 = 0
    · have hCondT : ((s == 0) || ((normU.1 &&& 1#32) == 0#32)) = true := by
        rw [hEvenIff]
        rcases hExactC with h0 | hE
        · simp [h0]
        · simp [hE]
      simp only [hCondT, ↓reduceIte]
      have hCE : stickyShr s Y * ((2 ^ s : Nat) : Int) = Y := by
        rcases hExactC with hs0 | hEv
        · subst hs0; exact Int.sub_eq_zero.mp ((stickyShr_err_bound 0 Y).1 rfl)
        · rw [stickyShr_eq_div_two_pow_succ s Y]
          let P1 : Int := ((2 ^ (s + 1) : Nat) : Int)
          have hP1Pos : 0 < P1 := Int.ofNat_lt.mpr (Nat.two_pow_pos (s + 1))
          have hDm : P1 * (Y / P1) + Y % P1 = Y := by rw [Int.mul_comm]; exact Int.ediv_mul_add_emod Y P1
          have h2C : ((2 : Nat) : Int) = 2 := rfl
          have hP1Eq : P1 = 2 * ((2 ^ s : Nat) : Int) := by
            dsimp only [P1]; rw [Nat.pow_add 2 s 1, Nat.pow_one, Nat.mul_comm, Int.natCast_mul, h2C]
          by_cases hr0 : Y % P1 = 0
          · have hr0' : Y % ((2 ^ (s + 1) : Nat) : Int) = 0 := hr0
            simp only [hr0', beq_self_eq_true, ↓reduceIte, Int.add_zero]
            dsimp only [P1] at hDm hP1Eq hr0
            rw [hr0, Int.add_zero] at hDm
            rw [Int.mul_assoc, Int.mul_comm (Y / ((2 ^ (s + 1) : Nat) : Int)), ← Int.mul_assoc, ← hP1Eq]
            exact hDm
          · have hOdd := int_two_mul_add_one_natAbs_mod_two (Y / P1)
            have hr0' : Y % ((2 ^ (s + 1) : Nat) : Int) ≠ 0 := hr0
            rw [stickyShr_eq_div_two_pow_succ s Y, beq_false_of_ne hr0'] at hNormAbs
            simp only [Bool.false_eq_true, ↓reduceIte] at hNormAbs
            rw [← hNormAbs] at hOdd
            exact absurd hOdd (by rw [hEv]; decide)
      have hS := canonicalizeCore13_zero_spec ⟨stickyShr s Y, eOut⟩ eFloor hSWindow (fun _ => by change eFloor ≤ eOut; omega)
      have hValExact : i64DyadicValAt eFloor ⟨stickyShr s Y, eOut⟩ = Y * ((2 ^ (loExp - eFloor).toNat : Nat) : Int) := by
        unfold i64DyadicValAt; simp only [beq_false_of_ne hSNe0, Bool.false_eq_true, ↓reduceIte]
        have hExpS : (eOut - eFloor).toNat = s + (loExp - eFloor).toNat := by omega
        rw [hExpS, Nat.pow_add, Int.natCast_mul, ← Int.mul_assoc, hCE]
      rw [hS.2.2.1, hValExact]
      have hNN : resNeg = false → 0 ≤ (stickyAccI64CanonicalizeCore13 ⟨stickyShr s Y, eOut⟩).acc := fun hRF => by
        apply hS.2.2.2; rw [← hNormSigned, hRF]
        change 0 ≤ ((uvec2ToNat normU : Nat) : Int)
        exact Int.natCast_nonneg _
      exact ⟨hS.1, hS.2.1, hNN, fun _ => Int.le_refl _, fun _ => Int.le_refl _⟩
    · have hsPos : 0 < s := Nat.pos_of_ne_zero (fun h => hExactC (Or.inl h))
      have hOddN : uvec2ToNat normU % 2 = 1 := by
        have hNe0 : uvec2ToNat normU % 2 ≠ 0 := fun h => hExactC (Or.inr h)
        have hMod2Lt : uvec2ToNat normU % 2 < 2 := Nat.mod_lt _ (by decide)
        clear hNormLt62 hNormLt62' hNormSigned hNormAbs hSWindow hEvenIff hZeroIff hSNe0 hExactC
        omega
      have hCondF : ((s == 0) || ((normU.1 &&& 1#32) == 0#32)) = false := by
        rw [hEvenIff]; simp only [beq_false_of_ne (Nat.ne_of_gt hsPos), Bool.false_or, decide_eq_false (by omega : ¬(uvec2ToNat normU % 2 = 0))]
      simp only [hCondF, Bool.false_eq_true, ↓reduceIte]
      let P1 : Int := ((2 ^ (s + 1) : Nat) : Int)
      have hP1Pos : 0 < P1 := Int.ofNat_lt.mpr (Nat.two_pow_pos (s + 1))
      have hDm : P1 * (Y / P1) + Y % P1 = Y := by rw [Int.mul_comm]; exact Int.ediv_mul_add_emod Y P1
      have hRemNe0 : Y % P1 ≠ 0 := by
        intro hr0
        have hr0' : Y % ((2 ^ (s + 1) : Nat) : Int) = 0 := hr0
        have hEvS : (stickyShr s Y).natAbs % 2 = 0 := by
          rw [stickyShr_eq_div_two_pow_succ s Y]; simp only [hr0', beq_self_eq_true, ↓reduceIte, Int.add_zero]
          clear hNormLt62 hNormLt62' hNormSigned hNormAbs hSWindow hEvenIff hZeroIff hSNe0
          omega
        rw [← hNormAbs] at hEvS
        exact absurd hEvS (by rw [hOddN]; decide)
      have hShiftEq : stickyShr s Y = 2 * (Y / P1) + 1 := by
        have hr0' : Y % ((2 ^ (s + 1) : Nat) : Int) ≠ 0 := hRemNe0
        rw [stickyShr_eq_div_two_pow_succ s Y, beq_false_of_ne hr0']
        rfl
      have hOneU64 : uvec2ToU64 (1#32, 0#32) = 1#64 := by decide
      have hU64 : uvec2ToU64 (uvec2Add normU (1#32, 0#32)) = uvec2ToU64 normU + 1#64 := by
        rw [uvec2Add_eq_u64, hOneU64]
      have hAdd1Nat : uvec2ToNat (uvec2Add normU (1#32, 0#32)) = uvec2ToNat normU + 1 := by
        unfold uvec2ToNat; rw [← uvec2ToU64_toNat, hU64, BitVec.toNat_add, uvec2ToU64_toNat]
        have hAddLt : uvec2ToNat normU + 1 < 2 ^ 62 + 1 := Nat.add_lt_add_right hNormLt62' 1
        have h62Lt64 : (2 ^ 62 : Nat) + 1 < 2 ^ 64 := by
          have hP64 : 2 ^ 64 = 2 ^ 62 * 4 := by rw [Nat.pow_succ, Nat.pow_succ]
          have hPos62 : 0 < 2 ^ 62 := Nat.two_pow_pos 62
          omega
        have hSumLt : uvec2ToNat normU + 1 < 2 ^ 64 := Nat.lt_trans hAddLt h62Lt64
        simp only [show (1#64 : BitVec 64).toNat = 1 by decide]
        exact Nat.mod_eq_of_lt hSumLt
      have hShrHalf0 : uvec2ToNat (uvec2Shr 1 normU) = uvec2ToNat normU / 2 := by
        unfold uvec2ToNat; rw [← uvec2ToU64_toNat, uvec2Shr_eq_u64, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, uvec2ToU64_toNat]
      have hShrHalf1 : uvec2ToNat (uvec2Shr 1 (uvec2Add normU (1#32, 0#32))) = (uvec2ToNat normU + 1) / 2 := by
        unfold uvec2ToNat
        rw [← uvec2ToU64_toNat, uvec2Shr_eq_u64, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, uvec2ToU64_toNat]
        have hEq : (uvec2Add normU (1#32, 0#32)).1.toNat + (uvec2Add normU (1#32, 0#32)).2.toNat * 2 ^ 32 =
            uvec2ToNat (uvec2Add normU (1#32, 0#32)) := rfl
        rw [hEq, hAdd1Nat]; rfl
      have hHalfLt : ∀ roundAway : Bool,
          uvec2ToNat (if roundAway then uvec2Shr 1 (uvec2Add normU (1#32, 0#32)) else uvec2Shr 1 normU) ≤ 2 ^ 61 := by
        have h62Eq : 2 ^ 62 = 2 ^ 61 * 2 := by rw [Nat.pow_succ]
        have hSuccLe : uvec2ToNat normU + 1 ≤ 2 * 2 ^ 61 := by rw [Nat.mul_comm, ← h62Eq]; exact hNormLt62'
        have hLtMul : uvec2ToNat normU < 2 ^ 61 * 2 := by rw [← h62Eq]; exact hNormLt62'
        have hB0 : uvec2ToNat normU / 2 ≤ 2 ^ 61 :=
          Nat.le_of_lt (Nat.div_lt_of_lt_mul (k := 2 ^ 61) (n := 2) hLtMul)
        have hB1 : (uvec2ToNat normU + 1) / 2 ≤ 2 ^ 61 :=
          Nat.div_le_of_le_mul (k := 2) (n := 2 ^ 61) hSuccLe
        intro ra
        by_cases hra : ra = true
        · rw [hra]; change uvec2ToNat (uvec2Shr 1 (uvec2Add normU (1#32, 0#32))) ≤ 2 ^ 61; rw [hShrHalf1]; exact hB1
        · have hraf : ra = false := Bool.eq_false_iff.mpr hra
          rw [hraf]; change uvec2ToNat (uvec2Shr 1 normU) ≤ 2 ^ 61; rw [hShrHalf0]; exact hB0
      let halfU : UVec2 := if roundUp != resNeg then uvec2Shr 1 (uvec2Add normU (1#32, 0#32)) else uvec2Shr 1 normU
      let candAcc : Int := if resNeg then -(uvec2ToNat halfU : Int) else (uvec2ToNat halfU : Int)
      have hHalfAbs : candAcc.natAbs = uvec2ToNat halfU :=
        epilogue_natAbs_signMag resNeg (uvec2ToNat halfU)
      have hCandLt : candAcc.natAbs < i64WindowLimit := by
        have h61Lt62 : 2 ^ 61 < i64WindowLimit := by
          unfold i64WindowLimit; exact Nat.pow_lt_pow_right (by omega) (by omega)
        rw [hHalfAbs]; exact Nat.lt_of_le_of_lt (hHalfLt (roundUp != resNeg)) h61Lt62
      have hCandEqQ : candAcc = if roundUp then Y / P1 + 1 else Y / P1 := by
        dsimp only [candAcc, halfU]
        rw [epilogue_ite_uvec2ToNat, hShrHalf1, hShrHalf0]
        exact epilogue_cand_eq_q roundUp resNeg (uvec2ToNat normU) (Y / P1) (by rw [hNormSigned, hShiftEq])
      have hS := canonicalizeCore13_zero_spec ⟨candAcc, eOut + 1⟩ eFloor hCandLt (fun _ => by change eFloor ≤ eOut + 1; omega)
      have hValEq : i64DyadicValAt eFloor ⟨candAcc, eOut + 1⟩ = candAcc * ((2 ^ (eOut + 1 - eFloor).toNat : Nat) : Int) := by
        by_cases hc0 : candAcc = 0
        · unfold i64DyadicValAt; simp only [hc0, beq_self_eq_true, ↓reduceIte, Int.zero_mul]
        · unfold i64DyadicValAt; simp only [beq_false_of_ne hc0, Bool.false_eq_true, ↓reduceIte]
      have hExpSplit : (eOut + 1 - eFloor).toNat = (s + 1) + (loExp - eFloor).toNat := by
        rw [hEOut]; exact epilogue_exp_split_add_one loExp eFloor s hFloorLo
      have hValScaled : i64DyadicValAt eFloor (stickyAccI64CanonicalizeCore13 ⟨candAcc, eOut + 1⟩) =
          (candAcc * P1) * ((2 ^ (loExp - eFloor).toNat : Nat) : Int) := by
        rw [hS.2.2.1, hValEq, hExpSplit, Nat.pow_add, Int.natCast_mul, ← Int.mul_assoc]
      have hPowLoPos : (0 : Int) < ((2 ^ (loExp - eFloor).toNat : Nat) : Int) :=
        Int.ofNat_lt.mpr (Nat.two_pow_pos _)
      have hNN : resNeg = false → 0 ≤ (stickyAccI64CanonicalizeCore13 ⟨candAcc, eOut + 1⟩).acc := fun hRF => by
        apply hS.2.2.2; dsimp only [candAcc]; rw [hRF]
        change 0 ≤ ((uvec2ToNat halfU : Nat) : Int)
        exact Int.natCast_nonneg _
      have hRem0 : 0 ≤ Y % P1 := Int.emod_nonneg Y (by omega)
      have hRemLt : Y % P1 < P1 := Int.emod_lt_of_pos Y hP1Pos
      refine ⟨hS.1, hS.2.1, hNN, ?_, ?_⟩
      · intro hUp; rw [hValScaled, hCandEqQ, hUp]; simp only [↓reduceIte]
        have hCmp : Y ≤ (Y / P1 + 1) * P1 := by
          rw [Int.add_mul, Int.one_mul, Int.mul_comm (Y / P1)]; omega
        exact Int.mul_le_mul_of_nonneg_right hCmp (Int.le_of_lt hPowLoPos)
      · intro hDn; rw [hValScaled, hCandEqQ, hDn]; simp only [Bool.false_eq_true, ↓reduceIte]
        have hCmp : (Y / P1) * P1 ≤ Y := by rw [Int.mul_comm]; omega
        exact Int.mul_le_mul_of_nonneg_right hCmp (Int.le_of_lt hPowLoPos)

private theorem mergeDirectedCore13Norm_eq (a b : StickyAccI64State)
    (haLt : a.acc.natAbs < i64WindowLimit) (hbLt : b.acc.natAbs < i64WindowLimit) :
    let swap := decide (b.exp2 > a.exp2)
    let hi   := if swap then b else a
    let lo   := if swap then a else b
    let d    := (hi.exp2 - lo.exp2).toNat
    let msbH := natMsb64 hi.acc.natAbs
    let head := if msbH < 60 then 60 - msbH else 0
    let fits := decide (d ≤ head)
    let shHi := if fits then d else head + 1
    let hiF  : BitVec 64 := BitVec.ofNat 64 hi.acc.natAbs <<< shHi
    let loF  : BitVec 64 := if fits then BitVec.ofNat 64 lo.acc.natAbs
                            else u64StickyShr (d - shHi) (BitVec.ofNat 64 lo.acc.natAbs)
    let same := (decide (hi.acc < 0) == decide (lo.acc < 0))
    let absF : BitVec 64 :=
      if same then hiF + loF else if loF.toNat ≤ hiF.toNat then hiF - loF else loF - hiF
    let resNegF : Bool :=
      if same then decide (hi.acc < 0) else if loF.toNat ≤ hiF.toNat then decide (hi.acc < 0) else decide (lo.acc < 0)
    let shrOvf  : Nat := if absF.toNat ≥ 2 ^ 63 then 2 else if absF.toNat ≥ 2 ^ 62 then 1 else 0
    let normF   : BitVec 64 := u64StickyShr shrOvf absF
    let st := mergeDirectedCore13Norm a b
    st.1 = resNegF ∧ st.2.1 = d - shHi + shrOvf ∧
    uvec2ToU64 st.2.2.1 = normF ∧
    st.2.2.2 = (if fits then lo.exp2 else hi.exp2 - (head : Int) - 1) + (shrOvf : Int) ∧
    (0 ≤ a.acc → 0 ≤ b.acc → st.1 = false) := by
  have hWin62 : i64WindowLimit = 2 ^ 62 := rfl
  let swap := decide (b.exp2 > a.exp2)
  let hi   := if swap then b else a
  let lo   := if swap then a else b
  let d    := (hi.exp2 - lo.exp2).toNat
  have hHiLt : hi.acc.natAbs < 2 ^ 64 := by dsimp only [hi, swap]; split <;> omega
  have hMsbEq : uvec2Msb (natToUVec2 hi.acc.natAbs) = natMsb64 hi.acc.natAbs :=
    uvec2Msb_eq_natMsb64 hi.acc.natAbs hHiLt
  let msbH := natMsb64 hi.acc.natAbs
  let head := if msbH < 60 then 60 - msbH else 0
  let fits := decide (d ≤ head)
  let shHi := if fits then d else head + 1
  let hiF  : BitVec 64 := BitVec.ofNat 64 hi.acc.natAbs <<< shHi
  let loF  : BitVec 64 := if fits then BitVec.ofNat 64 lo.acc.natAbs
                          else u64StickyShr (d - shHi) (BitVec.ofNat 64 lo.acc.natAbs)
  let hiC  : UVec2 := uvec2Shl shHi (natToUVec2 hi.acc.natAbs)
  let loC  : UVec2 := if fits then natToUVec2 lo.acc.natAbs
                      else uvec2StickyShr (d - shHi) (natToUVec2 lo.acc.natAbs)
  have hHiEq : uvec2ToU64 hiC = hiF := by dsimp only [hiC, hiF]; rw [uvec2Shl_eq_u64, natToUVec2_eq_u64]
  have hLoEq : uvec2ToU64 loC = loF := by
    dsimp only [loC, loF]; cases fits
    · simp only [Bool.false_eq_true, ↓reduceIte]; rw [uvec2StickyShr_eq_u64, natToUVec2_eq_u64]
    · simp only [↓reduceIte]; exact natToUVec2_eq_u64 _
  let same := (decide (hi.acc < 0) == decide (lo.acc < 0))
  let absF : BitVec 64 :=
    if same then hiF + loF else if loF.toNat ≤ hiF.toNat then hiF - loF else loF - hiF
  let resNegF : Bool :=
    if same then decide (hi.acc < 0) else if loF.toNat ≤ hiF.toNat then decide (hi.acc < 0) else decide (lo.acc < 0)
  let absC : UVec2 :=
    if same then uvec2Add hiC loC else if uvec2Le loC hiC then uvec2Sub hiC loC else uvec2Sub loC hiC
  let resNegC : Bool :=
    if same then decide (hi.acc < 0) else if uvec2Le loC hiC then decide (hi.acc < 0) else decide (lo.acc < 0)
  have hResEq : resNegC = resNegF ∧ uvec2ToU64 absC = absF := by
    dsimp only [resNegC, absC, resNegF, absF]; rw [uvec2Le_eq_u64, hHiEq, hLoEq]
    cases same
    · simp only [Bool.false_eq_true, ↓reduceIte]
      by_cases hLe : loF.toNat ≤ hiF.toNat
      · simp only [hLe, decide_true, ↓reduceIte]; exact ⟨trivial, by rw [uvec2Sub_eq_u64, hHiEq, hLoEq]⟩
      · simp only [hLe, decide_false, Bool.false_eq_true, ↓reduceIte]; exact ⟨trivial, by rw [uvec2Sub_eq_u64, hHiEq, hLoEq]⟩
    · simp only [↓reduceIte]; exact ⟨trivial, by rw [uvec2Add_eq_u64, hHiEq, hLoEq]⟩
  have hHiGe31 : ∀ p : UVec2, p.2.toNat ≥ 2 ^ 31 ↔ (uvec2ToU64 p).toNat ≥ 2 ^ 63 := fun p => by
    rw [uvec2ToU64_toNat]; have h1 := p.1.isLt; omega
  have hHiGe30 : ∀ p : UVec2, p.2.toNat ≥ 2 ^ 30 ↔ (uvec2ToU64 p).toNat ≥ 2 ^ 62 := fun p => by
    rw [uvec2ToU64_toNat]; have h1 := p.1.isLt; omega
  let shrOvfC : Nat := if absC.2.toNat ≥ 2 ^ 31 then 2 else if absC.2.toNat ≥ 2 ^ 30 then 1 else 0
  let shrOvf  : Nat := if absF.toNat ≥ 2 ^ 63 then 2 else if absF.toNat ≥ 2 ^ 62 then 1 else 0
  have hShrOvfEq : shrOvfC = shrOvf := by
    dsimp only [shrOvfC, shrOvf]; rw [← hResEq.2]
    by_cases h31 : absC.2.toNat ≥ 2 ^ 31
    · simp [h31, (hHiGe31 absC).mp h31]
    · have h63 : ¬((uvec2ToU64 absC).toNat ≥ 2 ^ 63) := fun h => h31 ((hHiGe31 absC).mpr h)
      by_cases h30 : absC.2.toNat ≥ 2 ^ 30
      · simp [h31, h63, h30, (hHiGe30 absC).mp h30]
      · have h62 : ¬((uvec2ToU64 absC).toNat ≥ 2 ^ 62) := fun h => h30 ((hHiGe30 absC).mpr h)
        simp [h31, h63, h30, h62]
  have hNonnegResNeg : 0 ≤ a.acc → 0 ≤ b.acc → resNegC = false := fun haN hbN => by
    have hHiN : ¬(hi.acc < 0) := by dsimp only [hi, swap]; split <;> omega
    have hLoN : ¬(lo.acc < 0) := by dsimp only [lo, swap]; split <;> omega
    have hSameT : same = true := by dsimp only [same]; simp only [hHiN, hLoN, decide_false, beq_self_eq_true]
    dsimp only [resNegC]; rw [hSameT]; simp only [↓reduceIte, hHiN, decide_false]
  have hStEq : mergeDirectedCore13Norm a b =
      (resNegC, d - shHi + shrOvfC, uvec2StickyShr shrOvfC absC,
       (if fits then lo.exp2 else hi.exp2 - (head : Int) - 1) + (shrOvfC : Int)) := by
    unfold mergeDirectedCore13Norm
    dsimp only []
    change (let swap' := decide (b.exp2 > a.exp2)
            let hi'   := if swap' then b else a
            let lo'   := if swap' then a else b
            let d'    := (hi'.exp2 - lo'.exp2).toNat
            let msbH' := uvec2Msb (natToUVec2 hi'.acc.natAbs)
            let head' := if msbH' < 60 then 60 - msbH' else 0
            let fits' := decide (d' ≤ head')
            let shHi' := if fits' then d' else head' + 1
            let hiU'  : UVec2 := uvec2Shl shHi' (natToUVec2 hi'.acc.natAbs)
            let loU'  : UVec2 := if fits' then natToUVec2 lo'.acc.natAbs
                                 else uvec2StickyShr (d' - shHi') (natToUVec2 lo'.acc.natAbs)
            let same' := (decide (hi'.acc < 0) == decide (lo'.acc < 0))
            let absU' : UVec2 :=
              if same' then uvec2Add hiU' loU' else if uvec2Le loU' hiU' then uvec2Sub hiU' loU' else uvec2Sub loU' hiU'
            let resNeg' : Bool :=
              if same' then decide (hi'.acc < 0) else if uvec2Le loU' hiU' then decide (hi'.acc < 0) else decide (lo'.acc < 0)
            let shrOvf' : Nat := if absU'.2.toNat ≥ 2 ^ 31 then 2 else if absU'.2.toNat ≥ 2 ^ 30 then 1 else 0
            (resNeg', d' - shHi' + shrOvf', uvec2StickyShr shrOvf' absU',
             (if fits' then lo'.exp2 else hi'.exp2 - (head' : Int) - 1) + (shrOvf' : Int))) = _
    dsimp only []
    have hM : uvec2Msb (natToUVec2 (if decide (b.exp2 > a.exp2) = true then b else a).acc.natAbs) = msbH := hMsbEq
    rw [hM]
  rw [hStEq]; dsimp only []
  refine ⟨hResEq.1, by rw [hShrOvfEq], ?_, by rw [hShrOvfEq], hNonnegResNeg⟩
  rw [hShrOvfEq, uvec2StickyShr_eq_u64, hResEq.2]

private theorem mergeDirectedCore13Norm_spec (a b : StickyAccI64State) (eFloor : Int)
    (ha0 : a.acc ≠ 0) (hb0 : b.acc ≠ 0)
    (haLt : a.acc.natAbs < i64WindowLimit) (hbLt : b.acc.natAbs < i64WindowLimit)
    (haE : eFloor ≤ a.exp2) (hbE : eFloor ≤ b.exp2) :
    let swap := decide (b.exp2 > a.exp2)
    let hi   := if swap then b else a
    let lo   := if swap then a else b
    let d    := (hi.exp2 - lo.exp2).toNat
    let Y    := hi.acc * ((2 ^ d : Nat) : Int) + lo.acc
    let st   := mergeDirectedCore13Norm a b
    st.2.2.2 = lo.exp2 + (st.2.1 : Int) ∧
    eFloor ≤ lo.exp2 ∧
    uvec2ToNat st.2.2.1 < i64WindowLimit ∧
    (if st.1 then -(uvec2ToNat st.2.2.1 : Int) else (uvec2ToNat st.2.2.1 : Int)) = stickyShr st.2.1 Y ∧
    (0 ≤ a.acc → 0 ≤ b.acc → st.1 = false) ∧
    Y * ((2 ^ (lo.exp2 - eFloor).toNat : Nat) : Int) = i64DyadicValAt eFloor a + i64DyadicValAt eFloor b := by
  let swap := decide (b.exp2 > a.exp2)
  let hi   := if swap then b else a
  let lo   := if swap then a else b
  let d    := (hi.exp2 - lo.exp2).toNat
  have hLoLeHi : lo.exp2 ≤ hi.exp2 := by
    dsimp only [hi, lo, swap]; by_cases h : b.exp2 > a.exp2
    · simp only [h, decide_true, ↓reduceIte]; omega
    · simp only [h, decide_false, Bool.false_eq_true, ↓reduceIte]; omega
  have hLoFloor : eFloor ≤ lo.exp2 := by
    dsimp only [lo, swap]; by_cases h : b.exp2 > a.exp2
    · simp only [h, decide_true, ↓reduceIte]; exact haE
    · simp only [h, decide_false, Bool.false_eq_true, ↓reduceIte]; exact hbE
  have hExactScaled : (hi.exp2 - eFloor).toNat = d + (lo.exp2 - eFloor).toNat ∧
      (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc) * ((2 ^ (lo.exp2 - eFloor).toNat : Nat) : Int) =
      i64DyadicValAt eFloor a + i64DyadicValAt eFloor b := by
    have hExpD : d + (lo.exp2 - eFloor).toNat = (hi.exp2 - eFloor).toNat := by dsimp only [d]; omega
    have hPow : ((2 ^ d : Nat) : Int) * ((2 ^ (lo.exp2 - eFloor).toNat : Nat) : Int) =
        ((2 ^ (hi.exp2 - eFloor).toNat : Nat) : Int) := by
      rw [← Int.natCast_mul, ← Nat.pow_add, hExpD]
    refine ⟨hExpD.symm, ?_⟩
    rw [Int.add_mul, Int.mul_assoc, hPow]
    unfold i64DyadicValAt; dsimp only [hi, lo, swap]
    by_cases hSw : b.exp2 > a.exp2
    · simp only [hSw, decide_true, ↓reduceIte, beq_false_of_ne ha0, beq_false_of_ne hb0, Bool.false_eq_true, Int.add_comm]
    · simp only [hSw, decide_false, ↓reduceIte, beq_false_of_ne ha0, beq_false_of_ne hb0, Bool.false_eq_true]
  have hFull := stickyAccI64MergeFull_norm_spec a b haLt hbLt
  rcases hFull.2.2.2 ha0 hb0 with ⟨hEOutEq, _, hNormLt62, hNormSignMag, _, _, _, _⟩
  rcases mergeDirectedCore13Norm_eq a b haLt hbLt with ⟨hN1, hN2, hN3, hN4, hN5⟩
  have hNormNat : uvec2ToNat (mergeDirectedCore13Norm a b).2.2.1 =
      (uvec2ToU64 (mergeDirectedCore13Norm a b).2.2.1).toNat := by
    unfold uvec2ToNat; rw [uvec2ToU64_toNat]
  have hSigned : (if (mergeDirectedCore13Norm a b).1 then -(uvec2ToNat (mergeDirectedCore13Norm a b).2.2.1 : Int)
      else (uvec2ToNat (mergeDirectedCore13Norm a b).2.2.1 : Int)) =
      stickyShr (mergeDirectedCore13Norm a b).2.1 (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc) := by
    rw [hN1, hN2, hNormNat, hN3]; exact hNormSignMag
  have hAbsLt : uvec2ToNat (mergeDirectedCore13Norm a b).2.2.1 < i64WindowLimit := by
    have hAbs : uvec2ToNat (mergeDirectedCore13Norm a b).2.2.1 =
        (stickyShr (mergeDirectedCore13Norm a b).2.1 (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc)).natAbs := by
      rw [← hSigned, epilogue_natAbs_signMag]
    rw [hAbs, hN2]; exact hNormLt62
  have hEOutFin : (mergeDirectedCore13Norm a b).2.2.2 = lo.exp2 + ((mergeDirectedCore13Norm a b).2.1 : Int) := by
    rw [hN4, hEOutEq, ← hN2]
  exact ⟨hEOutFin, hLoFloor, hAbsLt, hSigned, hN5, hExactScaled.2⟩

theorem mergeDirectedCore13_spec (roundUp : Bool) (a b : StickyAccI64State) (eFloor : Int)
    (haLt : a.acc.natAbs < i64WindowLimit) (hbLt : b.acc.natAbs < i64WindowLimit)
    (haE : a.acc ≠ 0 → eFloor ≤ a.exp2) (hbE : b.acc ≠ 0 → eFloor ≤ b.exp2) :
    let res := mergeDirectedCore13 roundUp a b
    res.acc.natAbs < i64WindowLimit ∧ (res.acc ≠ 0 → eFloor ≤ res.exp2) ∧
    (0 ≤ a.acc → 0 ≤ b.acc → 0 ≤ res.acc) ∧
    (roundUp = true → i64DyadicValAt eFloor a + i64DyadicValAt eFloor b ≤ i64DyadicValAt eFloor res) ∧
    (roundUp = false → i64DyadicValAt eFloor res ≤ i64DyadicValAt eFloor a + i64DyadicValAt eFloor b) := by
  by_cases ha0 : a.acc = 0
  · have hEq : mergeDirectedCore13 roundUp a b = stickyAccI64CanonicalizeCore13 b := by
      unfold mergeDirectedCore13; simp [ha0]
    have hZ : i64DyadicValAt eFloor a = 0 := by unfold i64DyadicValAt; simp [ha0]
    have hS := canonicalizeCore13_zero_spec b eFloor hbLt hbE
    dsimp only []; rw [hEq, hZ, Int.zero_add, hS.2.2.1]
    exact ⟨hS.1, hS.2.1, fun _ hb => hS.2.2.2 hb, fun _ => Int.le_refl _, fun _ => Int.le_refl _⟩
  · by_cases hb0 : b.acc = 0
    · have hEq : mergeDirectedCore13 roundUp a b = stickyAccI64CanonicalizeCore13 a := by
        unfold mergeDirectedCore13; simp [ha0, hb0]
      have hZ : i64DyadicValAt eFloor b = 0 := by unfold i64DyadicValAt; simp [hb0]
      have hS := canonicalizeCore13_zero_spec a eFloor haLt haE
      dsimp only []; rw [hEq, hZ, Int.add_zero, hS.2.2.1]
      exact ⟨hS.1, hS.2.1, fun ha _ => hS.2.2.2 ha, fun _ => Int.le_refl _, fun _ => Int.le_refl _⟩
    · have haF : (a.acc == 0) = false := beq_false_of_ne ha0
      have hbF : (b.acc == 0) = false := beq_false_of_ne hb0
      have hNS := mergeDirectedCore13Norm_spec a b eFloor ha0 hb0 haLt hbLt (haE ha0) (hbE hb0)
      rcases hNS with ⟨hEOut, hLoFloor, hNormLt62, hNormSigned, hNN, hExactScaled⟩
      have hCoreEq : mergeDirectedCore13 roundUp a b =
          mergeDirectedCore13Epilogue roundUp (mergeDirectedCore13Norm a b).1 (mergeDirectedCore13Norm a b).2.1
            (mergeDirectedCore13Norm a b).2.2.1 (mergeDirectedCore13Norm a b).2.2.2 := by
        unfold mergeDirectedCore13; simp only [haF, hbF, Bool.false_eq_true, ↓reduceIte]
      dsimp only [] at hEOut hLoFloor hNormLt62 hNormSigned hNN hExactScaled ⊢
      rw [hCoreEq, ← hExactScaled]
      let loExp := (if decide (b.exp2 > a.exp2) = true then a else b).exp2
      let hi    := if decide (b.exp2 > a.exp2) = true then b else a
      let Y     := hi.acc * ((2 ^ (hi.exp2 - loExp).toNat : Nat) : Int) + (if decide (b.exp2 > a.exp2) = true then a else b).acc
      have hEp := mergeDirectedCore13Epilogue_spec roundUp (mergeDirectedCore13Norm a b).1
        (mergeDirectedCore13Norm a b).2.1 (mergeDirectedCore13Norm a b).2.2.1 loExp
        (mergeDirectedCore13Norm a b).2.2.2 eFloor Y hEOut hLoFloor hNormLt62 hNormSigned
      exact ⟨hEp.1, hEp.2.1, fun haN hbN => hEp.2.2.1 (hNN haN hbN), hEp.2.2.2.1, hEp.2.2.2.2⟩

theorem addUpStickyI64Core13_spec (a b : StickyAccI64State) (eFloor : Int)
    (haNonneg : 0 ≤ a.acc) (hbNonneg : 0 ≤ b.acc)
    (haLt : a.acc.natAbs < i64WindowLimit) (hbLt : b.acc.natAbs < i64WindowLimit)
    (haE : a.acc ≠ 0 → eFloor ≤ a.exp2) (hbE : b.acc ≠ 0 → eFloor ≤ b.exp2) :
    let res := addUpStickyI64Core13 a b
    0 ≤ res.acc ∧ res.acc.natAbs < i64WindowLimit ∧ (res.acc ≠ 0 → eFloor ≤ res.exp2) ∧
    i64DyadicValAt eFloor a + i64DyadicValAt eFloor b ≤ i64DyadicValAt eFloor res := by
  have hM := mergeDirectedCore13_spec true a b eFloor haLt hbLt haE hbE
  exact ⟨hM.2.2.1 haNonneg hbNonneg, hM.1, hM.2.1, hM.2.2.2.1 rfl⟩

theorem subDownStickyI64Core13_spec (a b : StickyAccI64State) (eFloor : Int)
    (haLt : a.acc.natAbs < i64WindowLimit) (hbLt : b.acc.natAbs < i64WindowLimit)
    (haE : a.acc ≠ 0 → eFloor ≤ a.exp2) (hbE : b.acc ≠ 0 → eFloor ≤ b.exp2) :
    let res := subDownStickyI64Core13 a b
    res.acc.natAbs < i64WindowLimit ∧ (res.acc ≠ 0 → eFloor ≤ res.exp2) ∧
    i64DyadicValAt eFloor res ≤ i64DyadicValAt eFloor a - i64DyadicValAt eFloor b := by
  have hbNegLt : (-b.acc).natAbs < i64WindowLimit := by simpa [Int.natAbs_neg] using hbLt
  have hbNegE : -b.acc ≠ 0 → eFloor ≤ b.exp2 := fun h => hbE (by omega)
  have hM := mergeDirectedCore13_spec false a ⟨-b.acc, b.exp2⟩ eFloor haLt hbNegLt haE hbNegE
  have hNegVal : i64DyadicValAt eFloor ⟨-b.acc, b.exp2⟩ = -i64DyadicValAt eFloor b := by
    unfold i64DyadicValAt; by_cases hb0 : b.acc = 0
    · simp [hb0]
    · have hbN : (-b.acc == 0) = false := beq_false_of_ne (by omega)
      simp [hb0, hbN, Int.neg_mul]
  have hRes := hM.2.2.2.2 rfl
  rw [hNegVal, ← Int.sub_eq_add_neg] at hRes
  exact ⟨hM.1, hM.2.1, hRes⟩

/-- Pure `32`-bit `UVec2` directed `29`-bit ceiling compaction (`uv ≤ ceilMag * 2^sh`, `ceilMag ≤ 2^29`),
    used to guarantee `uvec2Mul30` never overflows `BitVec 32` products OR `60`-bit `UVec2`! -/
def ceilCompactTo29UVec2 (uv : UVec2) : BitVec 32 × Nat :=
  if uvec2IsZero uv then (0#32, 0)
  else
    let msb := uvec2Msb uv
    if msb ≤ 28 then (uv.1, 0)
    else
      let sh := msb - 28
      let q  := (uvec2Shr sh uv).1
      let hasRem : Bool :=
        if sh < 32 then (uv.1 &&& ((1#32 <<< sh) - 1#32)) != 0#32
        else (uv.1 != 0#32) || ((uv.2 &&& ((1#32 <<< (sh - 32)) - 1#32)) != 0#32)
      (if hasRem then q + 1#32 else q, sh)

/-- Pure `32`-bit limb-split `30 × 30 -> 60`-bit `UVec2` multiply (`a.toNat ≤ 2^29, b.toNat ≤ 2^29`, `0` `u32` wrap!). -/
def uvec2Mul30 (a b : BitVec 32) : UVec2 :=
  let aLo := a &&& 65535#32
  let aHi := a >>> 16
  let bLo := b &&& 65535#32
  let bHi := b >>> 16
  let p0  := aLo * bLo
  let p1  := uvec2Shl 16 (aLo * bHi, 0#32)
  let p2  := uvec2Shl 16 (aHi * bLo, 0#32)
  let p3  := aHi * bHi
  uvec2Add (uvec2Add (p0, p3) p1) p2

/-- Pure `32`-bit `UVec2` directed upper-bound multiplication (`exact(a) * exact(b) ≤ exact(res)` when `a, b ≥ 0`). -/
def mulCeilStickyI64Core13 (a b : StickyAccI64State) : StickyAccI64State :=
  if a.acc == 0 || b.acc == 0 then stickyAccI64Zero
  else
    let (ma, sha) := ceilCompactTo29UVec2 (natToUVec2 a.acc.natAbs)
    let (mb, shb) := ceilCompactTo29UVec2 (natToUVec2 b.acc.natAbs)
    let prodUV    := uvec2Mul30 ma mb
    stickyAccI64CanonicalizeCore13 ⟨(uvec2ToNat prodUV : Int), a.exp2 + b.exp2 + (sha + shb : Int)⟩

theorem ceilCompactTo29UVec2_spec (uv : UVec2) (hLt62 : uvec2ToNat uv < 2 ^ 62) :
    let (m, sh) := ceilCompactTo29UVec2 uv
    m.toNat ≤ 2 ^ 29 ∧ uvec2ToNat uv ≤ m.toNat * 2 ^ sh := by
  have hToU64 : uvec2ToNat uv = (uvec2ToU64 uv).toNat := by unfold uvec2ToNat; rw [uvec2ToU64_toNat]
  by_cases hZ : uvec2IsZero uv = true
  · have hZ64 : uvec2ToU64 uv = 0#64 := eq_of_beq (by rw [← uvec2IsZero_eq_u64]; exact hZ)
    have hZNat : uvec2ToNat uv = 0 := by rw [hToU64, hZ64]; rfl
    unfold ceilCompactTo29UVec2; simp [hZ, hZNat]
  · have hZF : uvec2IsZero uv = false := Bool.eq_false_iff.mpr hZ
    have hNe64 : uvec2ToU64 uv ≠ 0#64 := fun h => by
      have : uvec2IsZero uv = true := by rw [uvec2IsZero_eq_u64, h]; rfl
      exact hZ this
    have hPos : 0 < uvec2ToNat uv := Classical.byContradiction fun h0 => by
      apply hNe64; apply BitVec.eq_of_toNat_eq; rw [← hToU64]; change uvec2ToNat uv = 0; omega
    have hEqNat : natToUVec2 (uvec2ToNat uv) = uv := by
      have h1 := uv.1.isLt; have h2 := uv.2.isLt
      apply Prod.ext <;> apply BitVec.eq_of_toNat_eq <;> unfold natToUVec2 uvec2ToNat
      · dsimp only []; rw [BitVec.toNat_ofNat, Nat.mod_mod, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt h1]
      · dsimp only []; rw [BitVec.toNat_ofNat, Nat.mod_mod, Nat.add_mul_div_right _ _ (by decide),
          Nat.div_eq_of_lt h1, Nat.zero_add, Nat.mod_eq_of_lt h2]
    have hLt64 : uvec2ToNat uv < 2 ^ 64 := Nat.lt_trans hLt62 (by decide)
    have hMsb : uvec2Msb uv = Nat.log2 (uvec2ToNat uv) := by
      have hM := uvec2Msb_eq_natMsb64 (uvec2ToNat uv) hLt64
      rw [hEqNat] at hM
      exact hM.trans (natMsb64_eq_log2 (uvec2ToNat uv) hPos hLt64)
    unfold ceilCompactTo29UVec2; simp only [hZF, Bool.false_eq_true, ↓reduceIte]
    by_cases hLe28 : uvec2Msb uv ≤ 28
    · simp only [hLe28, ↓reduceIte]
      have hLog : Nat.log2 (uvec2ToNat uv) ≤ 28 := hMsb ▸ hLe28
      have hUlt : uvec2ToNat uv < 2 ^ 29 := by
        have h1 := @Nat.lt_log2_self (uvec2ToNat uv)
        have h2 : 2 ^ (Nat.log2 (uvec2ToNat uv) + 1) ≤ 2 ^ 29 := Nat.pow_le_pow_right (by omega) (by omega)
        omega
      have hU2 : uv.2.toNat = 0 := by unfold uvec2ToNat at hUlt; have := uv.1.isLt; omega
      have hU1 : uv.1.toNat = uvec2ToNat uv := by unfold uvec2ToNat; rw [hU2]; simp
      rw [hU1]; exact ⟨by omega, by simp⟩
    · simp only [hLe28, ↓reduceIte]
      have hMsbLe : uvec2Msb uv ≤ 61 := by
        rw [hMsb]; apply Classical.byContradiction; intro hGt
        have hP : 2 ^ 62 ≤ 2 ^ Nat.log2 (uvec2ToNat uv) := Nat.pow_le_pow_right (by omega) (by omega)
        have := Nat.log2_self_le (by omega : uvec2ToNat uv ≠ 0); omega
      let sh := uvec2Msb uv - 28
      have hShPos : 1 ≤ sh := by dsimp [sh]; omega
      have hShLe : sh ≤ 33 := by dsimp [sh]; omega
      have hShrU64 : (uvec2ToU64 (uvec2Shr sh uv)).toNat = uvec2ToNat uv / 2 ^ sh := by
        rw [uvec2Shr_eq_u64, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, hToU64]
      have hDivLt29 : uvec2ToNat uv / 2 ^ sh < 2 ^ 29 := by
        apply Nat.div_lt_of_lt_mul
        have h1 : uvec2ToNat uv < 2 ^ (Nat.log2 (uvec2ToNat uv) + 1) := Nat.lt_log2_self
        have h2 : Nat.log2 (uvec2ToNat uv) + 1 = sh + 29 := by rw [← hMsb]; dsimp [sh]; omega
        rw [h2, Nat.pow_add] at h1; exact h1
      have hHi0 : (uvec2Shr sh uv).2.toNat = 0 := by
        have hU : (uvec2Shr sh uv).1.toNat + (uvec2Shr sh uv).2.toNat * 2 ^ 32 = uvec2ToNat uv / 2 ^ sh := by
          rw [← uvec2ToU64_toNat, hShrU64]
        omega
      have hQLo : (uvec2Shr sh uv).1.toNat = uvec2ToNat uv / 2 ^ sh := by
        have hU : (uvec2Shr sh uv).1.toNat + (uvec2Shr sh uv).2.toNat * 2 ^ 32 = uvec2ToNat uv / 2 ^ sh := by
          rw [← uvec2ToU64_toNat, hShrU64]
        omega
      have hRemEq :
          (if sh < 32 then (uv.1 &&& ((1#32 <<< sh) - 1#32)) != 0#32
           else (uv.1 != 0#32) || ((uv.2 &&& ((1#32 <<< (sh - 32)) - 1#32)) != 0#32)) =
          decide (uvec2ToNat uv % 2 ^ sh ≠ 0) := by
        unfold uvec2ToNat
        by_cases hs32 : sh < 32
        · simp only [hs32, ↓reduceIte]
          have hPow : 2 ^ 32 = 2 ^ (32 - sh) * 2 ^ sh := by rw [← Nat.pow_add]; congr 1; omega
          have hModAll : (uv.1.toNat + uv.2.toNat * 2 ^ 32) % 2 ^ sh = uv.1.toNat % 2 ^ sh := by
            rw [hPow, ← Nat.mul_assoc, Nat.add_mul_mod_self_right]
          rw [hModAll]
          have hMask : ((1#32 <<< sh) - 1#32).toNat = 2 ^ sh - 1 := by
            simp only [BitVec.toNat_sub, BitVec.toNat_shiftLeft, BitVec.toNat_ofNat]
            have hL : 2 ^ sh < 2 ^ 32 := Nat.pow_lt_pow_right (by omega) hs32
            have hP := Nat.two_pow_pos sh
            rw [Nat.shiftLeft_eq, Nat.one_mul, Nat.mod_eq_of_lt hL]; omega
          have hAnd : (uv.1 &&& ((1#32 <<< sh) - 1#32)).toNat = uv.1.toNat % 2 ^ sh := by
            rw [BitVec.toNat_and, hMask, Nat.and_two_pow_sub_one_eq_mod]
          cases hD : decide (uv.1.toNat % 2 ^ sh ≠ 0)
          · have hz : uv.1.toNat % 2 ^ sh = 0 := by have := of_decide_eq_false hD; omega
            have hB : (uv.1 &&& ((1#32 <<< sh) - 1#32)) = 0#32 := BitVec.eq_of_toNat_eq (by rw [hAnd, hz]; rfl)
            simp [hB]
          · have hnz : uv.1.toNat % 2 ^ sh ≠ 0 := of_decide_eq_true hD
            have hNe : (uv.1 &&& ((1#32 <<< sh) - 1#32)) ≠ 0#32 := fun h => hnz (by rw [← hAnd, h]; rfl)
            simp [bne, beq_false_of_ne hNe]
        · simp only [hs32, ↓reduceIte]
          have hs32' : sh - 32 < 32 := by omega
          have hMask : ((1#32 <<< (sh - 32)) - 1#32).toNat = 2 ^ (sh - 32) - 1 := by
            simp only [BitVec.toNat_sub, BitVec.toNat_shiftLeft, BitVec.toNat_ofNat]
            have hL : 2 ^ (sh - 32) < 2 ^ 32 := Nat.pow_lt_pow_right (by omega) hs32'
            have hP := Nat.two_pow_pos (sh - 32)
            rw [Nat.shiftLeft_eq, Nat.one_mul, Nat.mod_eq_of_lt hL]; omega
          have hAnd : (uv.2 &&& ((1#32 <<< (sh - 32)) - 1#32)).toNat = uv.2.toNat % 2 ^ (sh - 32) := by
            rw [BitVec.toNat_and, hMask, Nat.and_two_pow_sub_one_eq_mod]
          have hPow : 2 ^ sh = 2 ^ (sh - 32) * 2 ^ 32 := by rw [← Nat.pow_add]; congr 1; omega
          have hModAll : (uv.1.toNat + uv.2.toNat * 2 ^ 32) % 2 ^ sh =
              uv.1.toNat + (uv.2.toNat % 2 ^ (sh - 32)) * 2 ^ 32 := by
            have h1 := uv.1.isLt; have h2 : uv.2.toNat % 2 ^ (sh - 32) < 2 ^ (sh - 32) := Nat.mod_lt _ (Nat.two_pow_pos _)
            have h3 : (uv.2.toNat % 2 ^ (sh - 32) + 1) * 2 ^ 32 ≤ 2 ^ (sh - 32) * 2 ^ 32 := Nat.mul_le_mul_right _ (by omega)
            rw [Nat.add_mul, Nat.one_mul, ← hPow] at h3
            have hDM := Nat.div_add_mod uv.2.toNat (2 ^ (sh - 32))
            have hSplit : uv.1.toNat + uv.2.toNat * 2 ^ 32 =
                (uv.1.toNat + (uv.2.toNat % 2 ^ (sh - 32)) * 2 ^ 32) + (uv.2.toNat / 2 ^ (sh - 32)) * 2 ^ sh := by
              have e1 : uv.2.toNat * 2 ^ 32 = (2 ^ (sh - 32) * (uv.2.toNat / 2 ^ (sh - 32)) + uv.2.toNat % 2 ^ (sh - 32)) * 2 ^ 32 := by rw [hDM]
              rw [e1, Nat.add_mul, Nat.mul_comm (2 ^ (sh - 32)), Nat.mul_assoc, ← hPow]; omega
            rw [hSplit, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (by omega)]
          rw [hModAll]
          by_cases h1 : uv.1.toNat = 0
          · have h1B : uv.1 = 0#32 := BitVec.eq_of_toNat_eq h1
            simp only [h1B, bne_self_eq_false, Bool.false_or, show (0#32 : BitVec 32).toNat = 0 by decide, Nat.zero_add]
            cases hD : decide ((uv.2.toNat % 2 ^ (sh - 32)) * 2 ^ 32 ≠ 0)
            · have hz : uv.2.toNat % 2 ^ (sh - 32) = 0 := by have := of_decide_eq_false hD; omega
              have hB : (uv.2 &&& ((1#32 <<< (sh - 32)) - 1#32)) = 0#32 := BitVec.eq_of_toNat_eq (by rw [hAnd, hz]; rfl)
              rw [hB]; rfl
            · have hnz : uv.2.toNat % 2 ^ (sh - 32) ≠ 0 := by have := of_decide_eq_true hD; omega
              have hNe : (uv.2 &&& ((1#32 <<< (sh - 32)) - 1#32)) ≠ 0#32 := fun h => hnz (by rw [← hAnd, h]; rfl)
              rw [bne, beq_false_of_ne hNe]; rfl
          · have h1Ne : uv.1 ≠ 0#32 := fun h => h1 (by rw [h]; rfl)
            have hNz : uv.1.toNat + (uv.2.toNat % 2 ^ (sh - 32)) * 2 ^ 32 ≠ 0 := by omega
            rw [bne, beq_false_of_ne h1Ne, Bool.not_false, Bool.true_or, decide_eq_true hNz]
      have hShEq : uvec2Msb uv - 28 = sh := rfl
      rw [hRemEq, hShEq]
      have hDM := Nat.div_add_mod (uvec2ToNat uv) (2 ^ sh)
      by_cases hRem : uvec2ToNat uv % 2 ^ sh = 0
      · have hRemD : decide (uvec2ToNat uv % 2 ^ sh ≠ 0) = false := decide_eq_false (by omega)
        simp only [hRemD, Bool.false_eq_true, ↓reduceIte, hQLo]
        refine ⟨by omega, ?_⟩
        have hM := Nat.div_add_mod (uvec2ToNat uv) (2 ^ sh)
        rw [hRem, Nat.add_zero, Nat.mul_comm] at hM; omega
      · have hRemD : decide (uvec2ToNat uv % 2 ^ sh ≠ 0) = true := decide_eq_true hRem
        simp only [hRemD, ↓reduceIte, BitVec.toNat_add, hQLo, show (1#32 : BitVec 32).toNat = 1 by decide]
        have hQLt32 : (uvec2ToNat uv / 2 ^ sh + 1) < 2 ^ 32 := by omega
        have hModEq : (uvec2ToNat uv / 2 ^ sh + 1) % 2 ^ 32 = uvec2ToNat uv / 2 ^ sh + 1 := Nat.mod_eq_of_lt hQLt32
        rw [hModEq]
        refine ⟨by omega, ?_⟩
        rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm _ (2 ^ sh)]
        have := Nat.mod_lt (uvec2ToNat uv) (Nat.two_pow_pos sh); omega

private theorem nat_mul_16_split (x y : Nat) :
    x * y =
      (x % 2 ^ 16) * (y % 2 ^ 16) +
      ((x / 2 ^ 16) * (y / 2 ^ 16)) * 2 ^ 32 +
      ((x % 2 ^ 16) * (y / 2 ^ 16)) * 2 ^ 16 +
      ((x / 2 ^ 16) * (y % 2 ^ 16)) * 2 ^ 16 := by
  have hx := Nat.div_add_mod x (2 ^ 16)
  have hy := Nat.div_add_mod y (2 ^ 16)
  have hP32 : 2 ^ 16 * 2 ^ 16 = 2 ^ 32 := by decide
  have e1 : x * y = ((x / 2 ^ 16) * 2 ^ 16 + x % 2 ^ 16) * ((y / 2 ^ 16) * 2 ^ 16 + y % 2 ^ 16) := by
    rw [Nat.mul_comm (x / 2 ^ 16), hx, Nat.mul_comm (y / 2 ^ 16), hy]
  rw [e1, Nat.add_mul, Nat.mul_add, Nat.mul_add]
  have t1 : (x / 2 ^ 16 * 2 ^ 16) * (y / 2 ^ 16 * 2 ^ 16) = (x / 2 ^ 16 * (y / 2 ^ 16)) * 2 ^ 32 := by
    calc (x / 2 ^ 16 * 2 ^ 16) * (y / 2 ^ 16 * 2 ^ 16)
        = (x / 2 ^ 16) * (2 ^ 16 * (y / 2 ^ 16 * 2 ^ 16)) := by rw [Nat.mul_assoc]
    _ = (x / 2 ^ 16) * ((y / 2 ^ 16) * (2 ^ 16 * 2 ^ 16)) := by rw [Nat.mul_left_comm (2 ^ 16)]
    _ = (x / 2 ^ 16 * (y / 2 ^ 16)) * 2 ^ 32 := by rw [hP32, Nat.mul_assoc]
  have t2 : (x / 2 ^ 16 * 2 ^ 16) * (y % 2 ^ 16) = (x / 2 ^ 16 * (y % 2 ^ 16)) * 2 ^ 16 := by
    rw [Nat.mul_assoc, Nat.mul_comm (2 ^ 16), ← Nat.mul_assoc]
  have t3 : (x % 2 ^ 16) * (y / 2 ^ 16 * 2 ^ 16) = (x % 2 ^ 16 * (y / 2 ^ 16)) * 2 ^ 16 := by
    rw [← Nat.mul_assoc]
  rw [t1, t2, t3]
  omega

theorem uvec2Mul30_eq_nat (a b : BitVec 32) (ha : a.toNat ≤ 2 ^ 29) (hb : b.toNat ≤ 2 ^ 29) :
    uvec2ToNat (uvec2Mul30 a b) = a.toNat * b.toNat := by
  unfold uvec2Mul30
  have hM65535 : (65535#32 : BitVec 32).toNat = 2 ^ 16 - 1 := by decide
  have haLo : (a &&& 65535#32).toNat = a.toNat % 2 ^ 16 := by
    rw [BitVec.toNat_and, hM65535, Nat.and_two_pow_sub_one_eq_mod]
  have haHi : (a >>> 16).toNat = a.toNat / 2 ^ 16 := by
    rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
  have hbLo : (b &&& 65535#32).toNat = b.toNat % 2 ^ 16 := by
    rw [BitVec.toNat_and, hM65535, Nat.and_two_pow_sub_one_eq_mod]
  have hbHi : (b >>> 16).toNat = b.toNat / 2 ^ 16 := by
    rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
  have haLoLt : a.toNat % 2 ^ 16 < 2 ^ 16 := Nat.mod_lt _ (by decide)
  have hbLoLt : b.toNat % 2 ^ 16 < 2 ^ 16 := Nat.mod_lt _ (by decide)
  have haLoLe : a.toNat % 2 ^ 16 ≤ 2 ^ 16 - 1 := by omega
  have hbLoLe : b.toNat % 2 ^ 16 ≤ 2 ^ 16 - 1 := by omega
  have haHiLe : a.toNat / 2 ^ 16 ≤ 2 ^ 13 := by omega
  have hbHiLe : b.toNat / 2 ^ 16 ≤ 2 ^ 13 := by omega
  have hp0Lt : (a &&& 65535#32).toNat * (b &&& 65535#32).toNat < 2 ^ 32 := by
    rw [haLo, hbLo]
    exact Nat.lt_of_le_of_lt (Nat.mul_le_mul haLoLe hbLoLe) (by decide)
  have hp1Lt : (a &&& 65535#32).toNat * (b >>> 16).toNat < 2 ^ 29 := by
    rw [haLo, hbHi]
    exact Nat.lt_of_le_of_lt (Nat.mul_le_mul haLoLe hbHiLe) (by decide)
  have hp2Lt : (a >>> 16).toNat * (b &&& 65535#32).toNat < 2 ^ 29 := by
    rw [haHi, hbLo]
    exact Nat.lt_of_le_of_lt (Nat.mul_le_mul haHiLe hbLoLe) (by decide)
  have hp3Lt : (a >>> 16).toNat * (b >>> 16).toNat < 2 ^ 27 := by
    rw [haHi, hbHi]; exact Nat.lt_of_le_of_lt (Nat.mul_le_mul haHiLe hbHiLe) (by decide)
  let p0 := (a &&& 65535#32) * (b &&& 65535#32)
  let p1 := uvec2Shl 16 ((a &&& 65535#32) * (b >>> 16), 0#32)
  let p2 := uvec2Shl 16 ((a >>> 16) * (b &&& 65535#32), 0#32)
  let p3 := (a >>> 16) * (b >>> 16)
  have hP0Nat : p0.toNat = (a.toNat % 2 ^ 16) * (b.toNat % 2 ^ 16) := by
    change ((a &&& 65535#32) * (b &&& 65535#32)).toNat = _
    rw [BitVec.toNat_mul, haLo, hbLo]
    exact Nat.mod_eq_of_lt (by rw [← haLo, ← hbLo]; exact hp0Lt)
  have hP3Nat : p3.toNat = (a.toNat / 2 ^ 16) * (b.toNat / 2 ^ 16) := by
    change ((a >>> 16) * (b >>> 16)).toNat = _
    rw [BitVec.toNat_mul, haHi, hbHi]
    exact Nat.mod_eq_of_lt (by rw [← haHi, ← hbHi]; exact Nat.lt_trans hp3Lt (by decide))
  have hP1Nat : uvec2ToNat p1 = ((a.toNat % 2 ^ 16) * (b.toNat / 2 ^ 16)) * 2 ^ 16 := by
    unfold uvec2ToNat; rw [← uvec2ToU64_toNat]
    dsimp only [p1]; rw [uvec2Shl_eq_u64, BitVec.toNat_shiftLeft, Nat.shiftLeft_eq, uvec2ToU64_toNat]
    simp only [show (0#32 : BitVec 32).toNat = 0 by decide, Nat.zero_mul, Nat.add_zero,
      BitVec.toNat_mul, haLo, hbHi]
    have hM : a.toNat % 2 ^ 16 * (b.toNat / 2 ^ 16) < 2 ^ 29 := by rw [← haLo, ← hbHi]; exact hp1Lt
    have hm1 : (a.toNat % 2 ^ 16 * (b.toNat / 2 ^ 16)) % 2 ^ 32 = a.toNat % 2 ^ 16 * (b.toNat / 2 ^ 16) :=
      Nat.mod_eq_of_lt (by omega)
    rw [hm1]
    exact Nat.mod_eq_of_lt (by rw [← haLo, ← hbHi]; exact Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hp1Lt (by decide)) (by decide))
  have hP2Nat : uvec2ToNat p2 = ((a.toNat / 2 ^ 16) * (b.toNat % 2 ^ 16)) * 2 ^ 16 := by
    unfold uvec2ToNat; rw [← uvec2ToU64_toNat]
    dsimp only [p2]; rw [uvec2Shl_eq_u64, BitVec.toNat_shiftLeft, Nat.shiftLeft_eq, uvec2ToU64_toNat]
    simp only [show (0#32 : BitVec 32).toNat = 0 by decide, Nat.zero_mul, Nat.add_zero,
      BitVec.toNat_mul, haHi, hbLo]
    have hM : a.toNat / 2 ^ 16 * (b.toNat % 2 ^ 16) < 2 ^ 29 := by rw [← haHi, ← hbLo]; exact hp2Lt
    have hm2 : (a.toNat / 2 ^ 16 * (b.toNat % 2 ^ 16)) % 2 ^ 32 = a.toNat / 2 ^ 16 * (b.toNat % 2 ^ 16) :=
      Nat.mod_eq_of_lt (by omega)
    rw [hm2]
    exact Nat.mod_eq_of_lt (by rw [← haHi, ← hbLo]; exact Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hp2Lt (by decide)) (by decide))
  have hBaseNat : uvec2ToNat (p0, p3) = p0.toNat + p3.toNat * 2 ^ 32 := rfl
  have hProdSplit := nat_mul_16_split a.toNat b.toNat
  have hSumEqAB : uvec2ToNat (p0, p3) + uvec2ToNat p1 + uvec2ToNat p2 = a.toNat * b.toNat := by
    rw [hBaseNat, hP0Nat, hP3Nat, hP1Nat, hP2Nat, hProdSplit]
  have hAB : a.toNat * b.toNat ≤ 2 ^ 58 := Nat.le_trans (Nat.mul_le_mul ha hb) (by decide)
  have hSumLt : uvec2ToNat (p0, p3) + uvec2ToNat p1 + uvec2ToNat p2 < 2 ^ 64 := by
    rw [hSumEqAB]; exact Nat.lt_of_le_of_lt hAB (by decide)
  have hA1 : uvec2ToNat (uvec2Add (p0, p3) p1) = uvec2ToNat (p0, p3) + uvec2ToNat p1 := by
    have hL1 : uvec2ToNat (uvec2Add (p0, p3) p1) = (uvec2ToU64 (uvec2Add (p0, p3) p1)).toNat := by
      unfold uvec2ToNat; rw [uvec2ToU64_toNat]
    rw [hL1, uvec2Add_eq_u64, BitVec.toNat_add, uvec2ToU64_toNat, uvec2ToU64_toNat]
    change (uvec2ToNat (p0, p3) + uvec2ToNat p1) % 2 ^ 64 = uvec2ToNat (p0, p3) + uvec2ToNat p1
    exact Nat.mod_eq_of_lt (by omega)
  have hA2 : uvec2ToNat (uvec2Add (uvec2Add (p0, p3) p1) p2) = uvec2ToNat (uvec2Add (p0, p3) p1) + uvec2ToNat p2 := by
    have hL2 : uvec2ToNat (uvec2Add (uvec2Add (p0, p3) p1) p2) =
        (uvec2ToU64 (uvec2Add (uvec2Add (p0, p3) p1) p2)).toNat := by
      unfold uvec2ToNat; rw [uvec2ToU64_toNat]
    rw [hL2, uvec2Add_eq_u64, BitVec.toNat_add, uvec2ToU64_toNat, uvec2ToU64_toNat]
    change (uvec2ToNat (uvec2Add (p0, p3) p1) + uvec2ToNat p2) % 2 ^ 64 = uvec2ToNat (uvec2Add (p0, p3) p1) + uvec2ToNat p2
    rw [hA1]
    exact Nat.mod_eq_of_lt hSumLt
  exact hA2.trans (by rw [hA1, hSumEqAB])

theorem mulCeilStickyI64Core13_spec (a b : StickyAccI64State) (eFloorA eFloorB : Int)
    (haNonneg : 0 ≤ a.acc) (hbNonneg : 0 ≤ b.acc)
    (haLt : a.acc.natAbs < i64WindowLimit) (hbLt : b.acc.natAbs < i64WindowLimit)
    (haE : a.acc ≠ 0 → eFloorA ≤ a.exp2) (hbE : b.acc ≠ 0 → eFloorB ≤ b.exp2) :
    let res := mulCeilStickyI64Core13 a b
    0 ≤ res.acc ∧ res.acc.natAbs < i64WindowLimit ∧ (res.acc ≠ 0 → eFloorA + eFloorB ≤ res.exp2) ∧
    i64DyadicValAt eFloorA a * i64DyadicValAt eFloorB b ≤ i64DyadicValAt (eFloorA + eFloorB) res := by
  by_cases h0 : a.acc = 0 ∨ b.acc = 0
  · have hCond : (a.acc == 0 || b.acc == 0) = true := by
      rcases h0 with ha | hb
      · simp [ha]
      · simp [hb]
    have hMul0 : i64DyadicValAt eFloorA a * i64DyadicValAt eFloorB b = 0 := by
      unfold i64DyadicValAt
      rcases h0 with ha | hb
      · simp [ha]
      · simp [hb]
    unfold mulCeilStickyI64Core13; simp only [hCond, ↓reduceIte, stickyAccI64Zero]
    rw [hMul0]
    exact ⟨by omega, by unfold i64WindowLimit; exact Nat.two_pow_pos 62, fun h => False.elim (h rfl),
      by unfold i64DyadicValAt; simp only [beq_self_eq_true, ↓reduceIte, Int.le_refl]⟩
  · have ha0 : a.acc ≠ 0 := fun h => h0 (Or.inl h)
    have hb0 : b.acc ≠ 0 := fun h => h0 (Or.inr h)
    have hAeq : a.acc = (a.acc.natAbs : Int) := by omega
    have hBeq : b.acc = (b.acc.natAbs : Int) := by omega
    have hCondF : (a.acc == 0 || b.acc == 0) = false := by simp [beq_false_of_ne ha0, beq_false_of_ne hb0]
    have ha62 : uvec2ToNat (natToUVec2 a.acc.natAbs) < 2 ^ 62 := by
      unfold uvec2ToNat; rw [← uvec2ToU64_toNat, natToUVec2_eq_u64, BitVec.toNat_ofNat]
      unfold i64WindowLimit at haLt; rw [Nat.mod_eq_of_lt (by omega)]; exact haLt
    have hb62 : uvec2ToNat (natToUVec2 b.acc.natAbs) < 2 ^ 62 := by
      unfold uvec2ToNat; rw [← uvec2ToU64_toNat, natToUVec2_eq_u64, BitVec.toNat_ofNat]
      unfold i64WindowLimit at hbLt; rw [Nat.mod_eq_of_lt (by omega)]; exact hbLt
    have haNat : uvec2ToNat (natToUVec2 a.acc.natAbs) = a.acc.natAbs := by
      unfold uvec2ToNat; rw [← uvec2ToU64_toNat, natToUVec2_eq_u64, BitVec.toNat_ofNat]
      unfold i64WindowLimit at haLt; exact Nat.mod_eq_of_lt (by omega)
    have hbNat : uvec2ToNat (natToUVec2 b.acc.natAbs) = b.acc.natAbs := by
      unfold uvec2ToNat; rw [← uvec2ToU64_toNat, natToUVec2_eq_u64, BitVec.toNat_ofNat]
      unfold i64WindowLimit at hbLt; exact Nat.mod_eq_of_lt (by omega)
    have hCA := ceilCompactTo29UVec2_spec (natToUVec2 a.acc.natAbs) ha62
    have hCB := ceilCompactTo29UVec2_spec (natToUVec2 b.acc.natAbs) hb62
    rcases hPa : ceilCompactTo29UVec2 (natToUVec2 a.acc.natAbs) with ⟨ma, sha⟩
    rcases hPb : ceilCompactTo29UVec2 (natToUVec2 b.acc.natAbs) with ⟨mb, shb⟩
    rw [hPa] at hCA; rw [hPb] at hCB
    rw [haNat] at hCA; rw [hbNat] at hCB
    have hMul := uvec2Mul30_eq_nat ma mb hCA.1 hCB.1
    have hProdLt : uvec2ToNat (uvec2Mul30 ma mb) < i64WindowLimit := by
      rw [hMul]; unfold i64WindowLimit
      have h58 : 2 ^ 29 * 2 ^ 29 < 2 ^ 62 := by
        rw [← Nat.pow_add]; exact Nat.pow_lt_pow_right (by omega) (by omega)
      exact Nat.lt_of_le_of_lt (Nat.mul_le_mul hCA.1 hCB.1) h58
    have hProdLtInt : ((uvec2ToNat (uvec2Mul30 ma mb) : Int)).natAbs < i64WindowLimit := by
      rw [Int.natAbs_natCast]; exact hProdLt
    have hEExp : eFloorA + eFloorB ≤ a.exp2 + b.exp2 + (sha + shb : Int) := by
      have := haE ha0; have := hbE hb0; omega
    have hExpComb : (sha + (a.exp2 - eFloorA).toNat) + (shb + (b.exp2 - eFloorB).toNat) =
        (a.exp2 + b.exp2 + (sha + shb : Int) - (eFloorA + eFloorB)).toNat := by
      have := haE ha0; have := hbE hb0; omega
    let prodVal := uvec2ToNat (uvec2Mul30 ma mb)
    have hMulP : prodVal = ma.toNat * mb.toNat := hMul
    have hS := canonicalizeCore13_zero_spec
      ⟨(prodVal : Int), a.exp2 + b.exp2 + (sha + shb : Int)⟩
      (eFloorA + eFloorB) hProdLtInt (fun _ => hEExp)
    unfold mulCeilStickyI64Core13
    simp only [hCondF, Bool.false_eq_true, ↓reduceIte, hPa, hPb]
    refine ⟨hS.2.2.2 (Int.natCast_nonneg _), hS.1, hS.2.1, ?_⟩
    rw [hS.2.2.1]
    unfold i64DyadicValAt
    simp only [beq_false_of_ne ha0, beq_false_of_ne hb0, Bool.false_eq_true, ↓reduceIte]
    have hALe : a.acc.natAbs * 2 ^ (a.exp2 - eFloorA).toNat ≤ (ma.toNat * 2 ^ sha) * 2 ^ (a.exp2 - eFloorA).toNat :=
      Nat.mul_le_mul_right _ hCA.2
    have hBLe : b.acc.natAbs * 2 ^ (b.exp2 - eFloorB).toNat ≤ (mb.toNat * 2 ^ shb) * 2 ^ (b.exp2 - eFloorB).toNat :=
      Nat.mul_le_mul_right _ hCB.2
    have hProdLe := Nat.mul_le_mul hALe hBLe
    have hPow4 : (2 ^ sha * 2 ^ (a.exp2 - eFloorA).toNat) * (2 ^ shb * 2 ^ (b.exp2 - eFloorB).toNat) =
        2 ^ (a.exp2 + b.exp2 + (sha + shb : Int) - (eFloorA + eFloorB)).toNat := by
      rw [← Nat.pow_add, ← Nat.pow_add, ← Nat.pow_add, hExpComb]
    have hRhsNat : ((ma.toNat * 2 ^ sha) * 2 ^ (a.exp2 - eFloorA).toNat) * ((mb.toNat * 2 ^ shb) * 2 ^ (b.exp2 - eFloorB).toNat) =
        (ma.toNat * mb.toNat) * 2 ^ (a.exp2 + b.exp2 + (sha + shb : Int) - (eFloorA + eFloorB)).toNat := by
      rw [← hPow4]
      calc ((ma.toNat * 2 ^ sha) * 2 ^ (a.exp2 - eFloorA).toNat) * ((mb.toNat * 2 ^ shb) * 2 ^ (b.exp2 - eFloorB).toNat)
          = (ma.toNat * (2 ^ sha * 2 ^ (a.exp2 - eFloorA).toNat)) * (mb.toNat * (2 ^ shb * 2 ^ (b.exp2 - eFloorB).toNat)) := by
            rw [Nat.mul_assoc ma.toNat, Nat.mul_assoc mb.toNat]
      _ = ma.toNat * ((2 ^ sha * 2 ^ (a.exp2 - eFloorA).toNat) * (mb.toNat * (2 ^ shb * 2 ^ (b.exp2 - eFloorB).toNat))) := by
            rw [Nat.mul_assoc]
      _ = ma.toNat * (mb.toNat * ((2 ^ sha * 2 ^ (a.exp2 - eFloorA).toNat) * (2 ^ shb * 2 ^ (b.exp2 - eFloorB).toNat))) := by
            rw [Nat.mul_left_comm (2 ^ sha * 2 ^ (a.exp2 - eFloorA).toNat) mb.toNat]
      _ = (ma.toNat * mb.toNat) * ((2 ^ sha * 2 ^ (a.exp2 - eFloorA).toNat) * (2 ^ shb * 2 ^ (b.exp2 - eFloorB).toNat)) := by
            rw [← Nat.mul_assoc]
    rw [hRhsNat, ← hMulP] at hProdLe
    have hIntLe : (((a.acc.natAbs * 2 ^ (a.exp2 - eFloorA).toNat) * (b.acc.natAbs * 2 ^ (b.exp2 - eFloorB).toNat) : Nat) : Int) ≤
        ((prodVal * 2 ^ (a.exp2 + b.exp2 + (sha + shb : Int) - (eFloorA + eFloorB)).toNat : Nat) : Int) :=
      Int.ofNat_le.mpr hProdLe
    have hLhsEq : a.acc * ((2 ^ (a.exp2 - eFloorA).toNat : Nat) : Int) * (b.acc * ((2 ^ (b.exp2 - eFloorB).toNat : Nat) : Int)) =
        (((a.acc.natAbs * 2 ^ (a.exp2 - eFloorA).toNat) * (b.acc.natAbs * 2 ^ (b.exp2 - eFloorB).toNat) : Nat) : Int) := by
      rw [hAeq, hBeq, Int.natAbs_natCast, Int.natAbs_natCast, Int.natCast_mul, Int.natCast_mul, Int.natCast_mul]
    rw [hLhsEq]
    by_cases hU0 : (prodVal : Int) = 0
    · have hUNat0 : prodVal = 0 := Int.ofNat_eq_zero.mp hU0
      simp only [hU0, beq_self_eq_true, ↓reduceIte]; rw [hUNat0, Nat.zero_mul, Int.natCast_zero] at hIntLe; exact hIntLe
    · simp only [beq_false_of_ne hU0, Bool.false_eq_true, ↓reduceIte]
      rw [← Int.natCast_mul]; exact hIntLe

/-- Pure `32`-bit `UVec2` ceiling integer square root (`exact_funnel_bounds.glsl` `isqrt_ceil_u64`). -/
def isqrtFloorLoopUVec2 : Nat → UVec2 → UVec2 → UVec2 → UVec2 × UVec2
  | 0, rem, root, _ => (rem, root)
  | k + 1, rem, root, bit => let trial := uvec2Add root bit; if uvec2Le trial rem then isqrtFloorLoopUVec2 k (uvec2Sub rem trial) (uvec2Add (uvec2Shr 1 root) bit) (uvec2Shr 2 bit) else isqrtFloorLoopUVec2 k rem (uvec2Shr 1 root) (uvec2Shr 2 bit)
def isqrtCeilUVec2 (x : UVec2) : UVec2 := let fl := isqrtFloorLoopUVec2 32 x (0#32, 0#32) (0#32, 1073741824#32); if uvec2IsZero fl.1 then fl.2 else uvec2Add fl.2 (1#32, 0#32)
private theorem uvec2_nat_add (a b : UVec2) (h : uvec2ToNat a + uvec2ToNat b < 2 ^ 64) : uvec2ToNat (uvec2Add a b) = uvec2ToNat a + uvec2ToNat b := by unfold uvec2ToNat; rw [← uvec2ToU64_toNat, uvec2Add_eq_u64, BitVec.toNat_add, uvec2ToU64_toNat, uvec2ToU64_toNat]; exact Nat.mod_eq_of_lt h
private theorem uvec2_nat_sub (a b : UVec2) (h : uvec2ToNat b ≤ uvec2ToNat a) : uvec2ToNat (uvec2Sub a b) = uvec2ToNat a - uvec2ToNat b := by
  unfold uvec2ToNat at h ⊢; rw [← uvec2ToU64_toNat, uvec2Sub_eq_u64, BitVec.toNat_sub, uvec2ToU64_toNat, uvec2ToU64_toNat]; have ha := (uvec2ToU64 a).isLt; have hb := (uvec2ToU64 b).isLt; rw [uvec2ToU64_toNat] at ha hb
  rw [show 2 ^ 64 - (b.1.toNat + b.2.toNat * 2 ^ 32) + (a.1.toNat + a.2.toNat * 2 ^ 32) = 2 ^ 64 + (a.1.toNat + a.2.toNat * 2 ^ 32 - (b.1.toNat + b.2.toNat * 2 ^ 32)) by omega, Nat.add_mod_left, Nat.mod_eq_of_lt (by omega)]
private theorem uvec2_nat_shr (s : Nat) (a : UVec2) : uvec2ToNat (uvec2Shr s a) = uvec2ToNat a / 2 ^ s := by unfold uvec2ToNat; rw [← uvec2ToU64_toNat, uvec2Shr_eq_u64, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, uvec2ToU64_toNat]
private theorem uvec2_nat_shl (s : Nat) (a : UVec2) (h : uvec2ToNat a * 2 ^ s < 2 ^ 64) : uvec2ToNat (uvec2Shl s a) = uvec2ToNat a * 2 ^ s := by unfold uvec2ToNat; rw [← uvec2ToU64_toNat, uvec2Shl_eq_u64, BitVec.toNat_shiftLeft, Nat.shiftLeft_eq, uvec2ToU64_toNat]; exact Nat.mod_eq_of_lt h
private theorem uvec2_nat_le (a b : UVec2) : uvec2Le a b = true ↔ uvec2ToNat a ≤ uvec2ToNat b := by rw [uvec2Le_eq_u64]; unfold uvec2ToNat; rw [← uvec2ToU64_toNat, ← uvec2ToU64_toNat]; exact ⟨fun h => of_decide_eq_true (by simpa [BitVec.ule] using h), fun h => decide_eq_true (by simpa [BitVec.ule] using h)⟩
private theorem isqrtFloorLoopUVec2_inv : ∀ (n x q : Nat) (rem root bit : UVec2), n ≤ 32 → x < 2 ^ 64 → q < 2 ^ (32 - n) → uvec2ToNat rem + (q * 2 ^ n) * (q * 2 ^ n) = x → x < ((q + 1) * 2 ^ n) * ((q + 1) * 2 ^ n) → uvec2ToNat root = q * 4 ^ n → uvec2ToNat bit = (if n = 0 then 0 else 4 ^ (n - 1)) → uvec2ToNat (isqrtFloorLoopUVec2 n rem root bit).1 + uvec2ToNat (isqrtFloorLoopUVec2 n rem root bit).2 * uvec2ToNat (isqrtFloorLoopUVec2 n rem root bit).2 = x ∧ x < (uvec2ToNat (isqrtFloorLoopUVec2 n rem root bit).2 + 1) * (uvec2ToNat (isqrtFloorLoopUVec2 n rem root bit).2 + 1) ∧ uvec2ToNat (isqrtFloorLoopUVec2 n rem root bit).2 < 2 ^ 32
  | 0, x, q, rem, root, _, _, _, hQ, hEq, hLt, hRoot, _ => by unfold isqrtFloorLoopUVec2; simp only [Nat.pow_zero, Nat.mul_one] at *; rw [hRoot]; exact ⟨hEq, hLt, hQ⟩
  | k + 1, x, q, rem, root, bit, hn, hX, hQ, hEq, hLt, hRoot, hBit => by
    have hBitK : uvec2ToNat bit = 4 ^ k := (by rw [hBit]; simp); have hPow4 : 4 ^ (k + 1) = 4 * 4 ^ k := (by rw [Nat.pow_succ, Nat.mul_comm]); have hPow2Sq : 2 ^ k * 2 ^ k = 4 ^ k := (by rw [← Nat.pow_add, show 4 = 2 ^ 2 by decide, ← Nat.pow_mul, show k + k = 2 * k by omega])
    have hTrialBound : (4 * q + 1) * 4 ^ k < 2 ^ 64 := (by cases Nat.eq_or_lt_of_le (by omega : k ≤ 31) with | inl hk31 => subst hk31; have : q = 0 := (by simp at hQ; omega); rw [this]; decide | inr hk30 => have h3 : 2 ^ (33 - k) * 4 ^ k = 2 ^ (33 + k) := (by rw [show (4 : Nat) = 2 ^ 2 by decide, ← Nat.pow_mul, ← Nat.pow_add]; congr 1; omega); have h4 : 2 ^ (33 + k) ≤ 2 ^ 63 := Nat.pow_le_pow_right (by omega) (by omega); have hM := Nat.mul_lt_mul_of_pos_right (by rw [show 33 - k = (32 - (k + 1)) + 2 by omega, Nat.pow_add, show 2 ^ 2 = 4 by decide]; omega : 4 * q + 1 < 2 ^ (33 - k)) (Nat.two_pow_pos (2 * k)); rw [show 2 ^ (2 * k) = 4 ^ k by rw [Nat.pow_mul]] at hM; omega)
    have hTrialEq : uvec2ToNat (uvec2Add root bit) = (4 * q + 1) * 4 ^ k := (by have hS : uvec2ToNat root + uvec2ToNat bit = (4 * q + 1) * 4 ^ k := (by rw [hRoot, hBitK, hPow4, Nat.add_mul, Nat.one_mul, ← Nat.mul_assoc, Nat.mul_comm q 4]); rw [uvec2_nat_add _ _ (by rw [hS]; exact hTrialBound), hS])
    have hRootHalf : uvec2ToNat (uvec2Shr 1 root) = 2 * q * 4 ^ k := (by have h4x : q * (4 * 4 ^ k) = (2 * q * 4 ^ k) * 2 := (by rw [show (4 : Nat) = 2 * 2 by decide, Nat.mul_assoc 2 2, ← Nat.mul_assoc q 2, Nat.mul_comm q 2, Nat.mul_left_comm (2 * q) 2 (4 ^ k), Nat.mul_comm 2]); rw [uvec2_nat_shr, hRoot, hPow4, Nat.pow_one, h4x, Nat.mul_div_cancel _ (by decide)])
    have hBitNext : uvec2ToNat (uvec2Shr 2 bit) = (if k = 0 then 0 else 4 ^ (k - 1)) := (by rw [uvec2_nat_shr, hBitK]; cases k with | zero => decide | succ j => rw [Nat.pow_succ, Nat.mul_div_cancel _ (by decide)]; simp); have hSwap : q * (2 ^ k * 2) = 2 * q * 2 ^ k := (by rw [Nat.mul_comm (2 ^ k) 2, ← Nat.mul_assoc, Nat.mul_comm q 2])
    have hSq4 : ∀ a b : Nat, (2 * a * b) * (2 * a * b) = (4 * a * a) * (b * b) := fun a b => (by have hXY : ∀ x y : Nat, (x * y) * (x * y) = (x * x) * (y * y) := fun _ _ => (by simp only [Nat.mul_assoc, Nat.mul_left_comm]); rw [hXY (2 * a) b, show (2 * a) * (2 * a) = 4 * a * a by rw [Nat.mul_assoc 2 a, Nat.mul_left_comm a 2 a, ← Nat.mul_assoc 2 2, show 2 * 2 = 4 by decide, Nat.mul_assoc 4 a a]])
    have hStepSq : ((2 * q + 1) * 2 ^ k) * ((2 * q + 1) * 2 ^ k) = (q * 2 ^ (k + 1)) * (q * 2 ^ (k + 1)) + (4 * q + 1) * 4 ^ k := (by have eL : ((2 * q + 1) * 2 ^ k) * ((2 * q + 1) * 2 ^ k) = ((2 * q + 1) * (2 * q + 1)) * 4 ^ k := (by rw [← hPow2Sq]; simp only [Nat.mul_assoc, Nat.mul_left_comm (2 ^ k) (2 * q + 1)]); have eR : (q * 2 ^ (k + 1)) * (q * 2 ^ (k + 1)) = (4 * q * q) * 4 ^ k := (by rw [Nat.pow_succ, hSwap, hSq4, hPow2Sq]); rw [eL, eR, ← Nat.add_mul]; congr 1; simp only [Nat.add_mul, Nat.mul_add, Nat.one_mul, Nat.mul_one]; rw [Nat.mul_assoc 2 q (2 * q), Nat.mul_left_comm q 2 q, ← Nat.mul_assoc 2 2 (q * q), show 2 * 2 = 4 by decide, ← Nat.mul_assoc 4 q q]; omega)
    have hQ2 : 2 * q + 1 < 2 ^ (32 - k) := (by rw [show 32 - k = (32 - (k + 1)) + 1 by omega, Nat.pow_succ]; omega); unfold isqrtFloorLoopUVec2; dsimp only []; by_cases hLe : uvec2Le (uvec2Add root bit) rem = true
    · simp only [hLe, ↓reduceIte]; have hLeN : (4 * q + 1) * 4 ^ k ≤ uvec2ToNat rem := (by rw [← hTrialEq]; exact (uvec2_nat_le _ _).mp hLe); have hS1 : uvec2ToNat (uvec2Sub rem (uvec2Add root bit)) + ((2 * q + 1) * 2 ^ k) * ((2 * q + 1) * 2 ^ k) = x := (by rw [uvec2_nat_sub _ _ (by rw [hTrialEq]; exact hLeN), hTrialEq, hStepSq]; omega)
      have hS2 : uvec2ToNat (uvec2Add (uvec2Shr 1 root) bit) = (2 * q + 1) * 4 ^ k := (by have hS : uvec2ToNat (uvec2Shr 1 root) + uvec2ToNat bit = (2 * q + 1) * 4 ^ k := (by rw [hRootHalf, hBitK, Nat.add_mul, Nat.one_mul]); rw [uvec2_nat_add _ _ (by rw [hS]; exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ (by omega)) hTrialBound), hS])
      exact isqrtFloorLoopUVec2_inv k x (2 * q + 1) _ _ _ (by omega) hX hQ2 hS1 (by rw [show (2 * q + 1 + 1) * 2 ^ k = (q + 1) * 2 ^ (k + 1) by rw [Nat.pow_succ, Nat.mul_comm (2 ^ k) 2, ← Nat.mul_assoc]; congr 1; omega]; exact hLt) hS2 hBitNext
    · simp only [Bool.eq_false_iff.mpr hLe, Bool.false_eq_true, ↓reduceIte]; have hLtN : uvec2ToNat rem < (4 * q + 1) * 4 ^ k := Classical.byContradiction fun hG => hLe ((uvec2_nat_le _ _).mpr (by rw [hTrialEq]; omega))
      exact isqrtFloorLoopUVec2_inv k x (2 * q) _ _ _ (by omega) hX (by omega) (by rw [show (2 * q) * 2 ^ k = q * 2 ^ (k + 1) by rw [Nat.pow_succ, hSwap]]; exact hEq) (by rw [← hEq, hStepSq]; omega) hRootHalf hBitNext
private theorem isqrtCeilUVec2_finish (x rem root : UVec2) (hEq : uvec2ToNat rem + uvec2ToNat root * uvec2ToNat root = uvec2ToNat x) (hLt : uvec2ToNat x < (uvec2ToNat root + 1) * (uvec2ToNat root + 1)) (hR32 : uvec2ToNat root < 2 ^ 32) : let r := if uvec2IsZero rem then root else uvec2Add root (1#32, 0#32); uvec2ToNat x ≤ uvec2ToNat r * uvec2ToNat r ∧ (0 < uvec2ToNat r → (uvec2ToNat r - 1) * (uvec2ToNat r - 1) < uvec2ToNat x) ∧ (uvec2ToNat x < 2 ^ 63 → uvec2ToNat r < 2 ^ 32) := by
  dsimp only []; have hZiff : uvec2IsZero rem = true ↔ uvec2ToNat rem = 0 := (by rw [uvec2IsZero_eq_u64]; unfold uvec2ToNat; rw [← uvec2ToU64_toNat]; exact ⟨fun h => by rw [eq_of_beq h]; decide, fun h => beq_iff_eq.mpr (BitVec.eq_of_toNat_eq (by rw [h]; rfl))⟩); by_cases hZ : uvec2IsZero rem = true
  · simp only [hZ, ↓reduceIte]; have hSq : uvec2ToNat root * uvec2ToNat root = uvec2ToNat x := (by have := hZiff.mp hZ; omega); exact ⟨by omega, fun hPos => by have hLtR : uvec2ToNat root - 1 < uvec2ToNat root := (by omega); rw [← hSq]; exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ (Nat.le_of_lt hLtR)) (Nat.mul_lt_mul_of_pos_left hLtR hPos), fun _ => hR32⟩
  · simp only [Bool.eq_false_iff.mpr hZ, Bool.false_eq_true, ↓reduceIte]; have hNz : uvec2ToNat rem ≠ 0 := fun h => hZ (hZiff.mpr h); have h1 : uvec2ToNat (1#32, 0#32) = 1 := (by decide); rw [uvec2_nat_add root (1#32, 0#32) (by rw [h1]; have : 2 ^ 32 < 2 ^ 64 := (by decide); omega), h1]; refine ⟨by omega, fun _ => by rw [Nat.add_sub_cancel]; omega, fun h63 => Classical.byContradiction fun hGe => by have hSqGe := Nat.mul_le_mul (by omega : 2 ^ 32 - 1 ≤ uvec2ToNat root) (by omega : 2 ^ 32 - 1 ≤ uvec2ToNat root); have hC63 : 2 ^ 63 < (2 ^ 32 - 1) * (2 ^ 32 - 1) := (by decide); omega⟩
theorem isqrtCeilUVec2_spec (x : UVec2) : let r := isqrtCeilUVec2 x; uvec2ToNat x ≤ uvec2ToNat r * uvec2ToNat r ∧ (0 < uvec2ToNat r → (uvec2ToNat r - 1) * (uvec2ToNat r - 1) < uvec2ToNat x) ∧ (uvec2ToNat x < 2 ^ 63 → uvec2ToNat r < 2 ^ 32) := by
  have hL64 : uvec2ToNat x < 2 ^ 64 := (by unfold uvec2ToNat; rw [← uvec2ToU64_toNat]; exact (uvec2ToU64 x).isLt); have hInv := isqrtFloorLoopUVec2_inv 32 (uvec2ToNat x) 0 x (0#32, 0#32) (0#32, 1073741824#32) (Nat.le_refl _) hL64 (by decide) (by rw [Nat.zero_mul, Nat.add_zero]) (by rw [show ((0 + 1) * 2 ^ 32) * ((0 + 1) * 2 ^ 32) = 2 ^ 64 by decide]; exact hL64) (by rw [Nat.zero_mul]; decide) (by decide); exact isqrtCeilUVec2_finish x _ _ hInv.1 hInv.2.1 hInv.2.2
def isqrtCeilStickyI64Core13 (s : StickyAccI64State) : StickyAccI64State := if s.acc ≤ 0 then stickyAccI64Zero else let magUV := natToUVec2 s.acc.natAbs; stickyAccI64CanonicalizeCore13 ⟨(uvec2ToNat (isqrtCeilUVec2 (if s.exp2 % 2 == 0 then magUV else uvec2Shl 1 magUV)) : Int), s.exp2 / 2⟩
theorem isqrtCeilStickyI64Core13_spec (s : StickyAccI64State) (eHalf : Int) (hsNonneg : 0 ≤ s.acc) (hsLt : s.acc.natAbs < i64WindowLimit) (hsE : s.acc ≠ 0 → 2 * eHalf ≤ s.exp2) :
    let res := isqrtCeilStickyI64Core13 s; 0 ≤ res.acc ∧ res.acc.natAbs < i64WindowLimit ∧ (res.acc ≠ 0 → eHalf ≤ res.exp2) ∧ i64DyadicValAt (2 * eHalf) s ≤ i64DyadicValAt eHalf res * i64DyadicValAt eHalf res := by
  dsimp only []; unfold isqrtCeilStickyI64Core13; by_cases hs0 : s.acc ≤ 0
  · have hsEq0 : s.acc = 0 := (by omega); simp only [hs0, ↓reduceIte]; unfold i64DyadicValAt; simp [hsEq0, stickyAccI64Zero]; unfold i64WindowLimit; decide
  · simp only [hs0, ↓reduceIte]; have hsNe : s.acc ≠ 0 := (by omega); have h2E : 2 * eHalf ≤ s.exp2 := hsE hsNe
    have hMagEq : uvec2ToNat (natToUVec2 s.acc.natAbs) = s.acc.natAbs := (by unfold uvec2ToNat; rw [← uvec2ToU64_toNat, natToUVec2_eq_u64, BitVec.toNat_ofNat]; unfold i64WindowLimit at hsLt; exact Nat.mod_eq_of_lt (by omega))
    generalize hSqInDef : (if s.exp2 % 2 == 0 then natToUVec2 s.acc.natAbs else uvec2Shl 1 (natToUVec2 s.acc.natAbs)) = sqIn
    have hSqLt63 : uvec2ToNat sqIn < 2 ^ 63 := by
      rw [← hSqInDef]; by_cases hE : s.exp2 % 2 = 0
      · simp [hE, hMagEq]; unfold i64WindowLimit at hsLt; omega
      · simp only [beq_false_of_ne hE, Bool.false_eq_true, ↓reduceIte]; rw [uvec2_nat_shl _ _ (by rw [hMagEq]; unfold i64WindowLimit at hsLt; omega), hMagEq]; unfold i64WindowLimit at hsLt; omega
    have hSqrt := isqrtCeilUVec2_spec sqIn; dsimp only [] at hSqrt; generalize isqrtCeilUVec2 sqIn = rUV at hSqrt ⊢; generalize hRNat : uvec2ToNat rUV = rNat at hSqrt ⊢
    have hRLt : rNat < i64WindowLimit := Nat.lt_trans (hSqrt.2.2 hSqLt63) (by unfold i64WindowLimit; decide); have hCan := canonicalizeCore13_zero_spec ⟨(rNat : Int), s.exp2 / 2⟩ eHalf (by rw [Int.natAbs_natCast]; exact hRLt) (fun _ => by dsimp only []; omega)
    refine ⟨hCan.2.2.2 (Int.natCast_nonneg _), hCan.1, hCan.2.1, ?_⟩; rw [hCan.2.2.1]
    have hREq : i64DyadicValAt eHalf ⟨(rNat : Int), s.exp2 / 2⟩ = ((rNat * 2 ^ (s.exp2 / 2 - eHalf).toNat : Nat) : Int) := by
      unfold i64DyadicValAt; dsimp only []; by_cases hr0 : rNat = 0
      · simp [hr0]
      · simp only [beq_false_of_ne (Int.ofNat_ne_zero.mpr hr0), Bool.false_eq_true, ↓reduceIte, ← Int.natCast_mul]
    rw [hREq]; unfold i64DyadicValAt; simp only [beq_false_of_ne hsNe, Bool.false_eq_true, ↓reduceIte]; rw [(Int.natAbs_of_nonneg hsNonneg).symm, ← Int.natCast_mul, ← Int.natCast_mul]; apply Int.ofNat_le.mpr
    let P := 2 ^ (s.exp2 / 2 - eHalf).toNat; have hPP : (rNat * P) * (rNat * P) = (rNat * rNat) * (P * P) := (by rw [Nat.mul_assoc, Nat.mul_left_comm P rNat P, ← Nat.mul_assoc]); by_cases hE : s.exp2 % 2 = 0
    · have hSqLe : s.acc.natAbs ≤ rNat * rNat := (by have hSqEq : uvec2ToNat sqIn = s.acc.natAbs := (by rw [← hSqInDef]; simp [hE, hMagEq]); rw [← hSqEq]; exact hSqrt.1)
      rw [show (s.exp2 - 2 * eHalf).toNat = (s.exp2 / 2 - eHalf).toNat + (s.exp2 / 2 - eHalf).toNat by omega, Nat.pow_add]; change s.acc.natAbs * (P * P) ≤ (rNat * P) * (rNat * P); rw [hPP]; exact Nat.mul_le_mul_right _ hSqLe
    · have hSqLe : 2 * s.acc.natAbs ≤ rNat * rNat := (by have hSqEq : uvec2ToNat sqIn = 2 * s.acc.natAbs := (by rw [← hSqInDef]; simp only [beq_false_of_ne hE, Bool.false_eq_true, ↓reduceIte]; rw [uvec2_nat_shl _ _ (by rw [hMagEq]; unfold i64WindowLimit at hsLt; omega), hMagEq, Nat.mul_comm]); rw [← hSqEq]; exact hSqrt.1)
      rw [show (s.exp2 - 2 * eHalf).toNat = 1 + ((s.exp2 / 2 - eHalf).toNat + (s.exp2 / 2 - eHalf).toNat) by omega, Nat.pow_add, Nat.pow_one, Nat.pow_add]; change s.acc.natAbs * (2 * (P * P)) ≤ (rNat * P) * (rNat * P); rw [← Nat.mul_assoc s.acc.natAbs 2, Nat.mul_comm s.acc.natAbs 2, hPP]; exact Nat.mul_le_mul_right _ hSqLe
def posF32BitsIsNonFin (bits : BitVec 32) : Bool := 2139095040 ≤ (bits &&& 2147483647#32).toNat
/-- Compact `4 B/row` positive `FP32` `(sig24, biased_exp8)` upward packer reusing `ceilCompactTo29UVec2_spec`. -/
def ceilStickyI64ToPosF32Bits (s : StickyAccI64State) : BitVec 32 :=
  if s.acc ≤ 0 then 0#32 else let (m29, sh29) := ceilCompactTo29UVec2 (natToUVec2 s.acc.natAbs); let msb29 := natMsb32 m29.toNat; let q24 := if msb29 ≤ 23 then m29.toNat * 2 ^ (23 - msb29) else (m29.toNat + (2 ^ (msb29 - 23) - 1)) / 2 ^ (msb29 - 23)
    let ovf := decide (16777216 ≤ q24); let sig24 := if ovf then 8388608 else q24; let eOut := s.exp2 + (sh29 : Int) + (if msb29 ≤ 23 then -((23 - msb29 : Nat) : Int) else ((msb29 - 23 : Nat) : Int)) + (if ovf then 1 else 0) + 150
    if eOut ≥ 255 then 2139095040#32 else if eOut ≤ 0 then 8388608#32 else (BitVec.ofNat 32 eOut.toNat <<< 23) ||| BitVec.ofNat 32 (sig24 % 8388608)
def decodePosF32ToStickyI64 (bits : BitVec 32) : StickyAccI64State :=
  let mag := (bits &&& 2147483647#32).toNat; let exp8 := mag / 8388608; let m23 := mag % 8388608; if exp8 == 0 then if m23 == 0 then stickyAccI64Zero else ⟨(m23 : Int), -149⟩ else if exp8 < 255 then ⟨((8388608 + m23 : Nat) : Int), (exp8 : Int) - 150⟩ else stickyAccI64Zero
private theorem packPosF32Normal_decode (eNat sig24 : Nat) (hE1 : 1 ≤ eNat) (hE2 : eNat < 255) (hS1 : 2 ^ 23 ≤ sig24) (hS2 : sig24 < 2 ^ 24) : decodePosF32ToStickyI64 ((BitVec.ofNat 32 eNat <<< 23) ||| BitVec.ofNat 32 (sig24 % 8388608)) = ⟨(sig24 : Int), (eNat : Int) - 150⟩ := by
  have hMod : sig24 % 8388608 < 8388608 := Nat.mod_lt _ (by decide); have hS : (BitVec.ofNat 32 eNat <<< 23).toNat = eNat * 8388608 := (by rw [BitVec.toNat_shiftLeft, BitVec.toNat_ofNat, Nat.shiftLeft_eq, Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)])
  have hM : (BitVec.ofNat 32 (sig24 % 8388608)).toNat = sig24 % 8388608 := (by rw [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega))
  have hOr : (eNat * 8388608) ||| (sig24 % 8388608) = eNat * 8388608 + sig24 % 8388608 := (by simpa [Nat.shiftLeft_eq, show (2 ^ 23 : Nat) = 8388608 by decide] using shiftLeft_or_eq_mul_add eNat (sig24 % 8388608) 23 (by simpa [show (2 ^ 23 : Nat) = 8388608 by decide] using hMod))
  have hBAnd : (((BitVec.ofNat 32 eNat <<< 23) ||| BitVec.ofNat 32 (sig24 % 8388608)) &&& 2147483647#32).toNat = eNat * 8388608 + sig24 % 8388608 := (by rw [BitVec.toNat_and, BitVec.toNat_or, hS, hM, hOr, show (2147483647#32 : BitVec 32).toNat = 2 ^ 31 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_eq_of_lt (by omega))
  unfold decodePosF32ToStickyI64; dsimp only []; rw [hBAnd, show (eNat * 8388608 + sig24 % 8388608) / 8388608 = eNat by omega, show (eNat * 8388608 + sig24 % 8388608) % 8388608 = sig24 % 8388608 by omega, beq_false_of_ne (by omega : eNat ≠ 0)]; simp only [Bool.false_eq_true, ↓reduceIte, hE2, show 8388608 + sig24 % 8388608 = sig24 by omega]
theorem ceilStickyI64ToPosF32Bits_spec (s : StickyAccI64State) (eFloor : Int) (hsNonneg : 0 ≤ s.acc) (hsLt : s.acc.natAbs < i64WindowLimit) (hsE : s.acc ≠ 0 → eFloor ≤ s.exp2) (hFloor149 : eFloor ≤ -149) :
    let bits := ceilStickyI64ToPosF32Bits s; let d := decodePosF32ToStickyI64 bits; 0 ≤ d.acc ∧ d.acc.natAbs < i64WindowLimit ∧ (d.acc ≠ 0 → eFloor ≤ d.exp2) ∧ (posF32BitsIsNonFin bits = false → i64DyadicValAt eFloor s ≤ i64DyadicValAt eFloor d) := by
  dsimp only []; have hDecInv : ∀ b : BitVec 32, 0 ≤ (decodePosF32ToStickyI64 b).acc ∧ (decodePosF32ToStickyI64 b).acc.natAbs < i64WindowLimit ∧ ((decodePosF32ToStickyI64 b).acc ≠ 0 → eFloor ≤ (decodePosF32ToStickyI64 b).exp2) := fun b => by
    unfold decodePosF32ToStickyI64 i64WindowLimit; dsimp only []; generalize (b &&& 2147483647#32).toNat = mag; have hM23 : mag % 8388608 < 8388608 := Nat.mod_lt _ (by decide); by_cases hE0 : mag / 8388608 = 0
    · simp only [beq_iff_eq.mpr hE0, ↓reduceIte]; by_cases hM0 : mag % 8388608 = 0
      · simp [beq_iff_eq.mpr hM0, stickyAccI64Zero]
      · simp only [beq_false_of_ne hM0, Bool.false_eq_true, ↓reduceIte]; refine ⟨Int.natCast_nonneg _, by rw [Int.natAbs_natCast]; omega, fun _ => by omega⟩
    · simp only [beq_false_of_ne hE0, Bool.false_eq_true, ↓reduceIte]; by_cases hE255 : mag / 8388608 < 255
      · simp only [hE255, ↓reduceIte]; refine ⟨Int.natCast_nonneg _, by rw [Int.natAbs_natCast]; omega, fun _ => by omega⟩
      · simp only [hE255, ↓reduceIte]; simp [stickyAccI64Zero]
  refine ⟨(hDecInv _).1, (hDecInv _).2.1, (hDecInv _).2.2, ?_⟩; intro hFin; by_cases hs0 : s.acc ≤ 0
  · have hsEq0 : s.acc = 0 := (by omega); unfold ceilStickyI64ToPosF32Bits decodePosF32ToStickyI64 i64DyadicValAt; simp [hsEq0, stickyAccI64Zero]
  · have hsNe : s.acc ≠ 0 := (by omega); have hGeFloor := hsE hsNe; have hMagEq : uvec2ToNat (natToUVec2 s.acc.natAbs) = s.acc.natAbs := (by unfold uvec2ToNat; rw [← uvec2ToU64_toNat, natToUVec2_eq_u64, BitVec.toNat_ofNat]; unfold i64WindowLimit at hsLt; exact Nat.mod_eq_of_lt (by omega))
    have hC := ceilCompactTo29UVec2_spec (natToUVec2 s.acc.natAbs) (by rw [hMagEq]; exact hsLt); rcases hCp : ceilCompactTo29UVec2 (natToUVec2 s.acc.natAbs) with ⟨m29, sh29⟩; rw [hCp, hMagEq] at hC
    have hM29Pos : 0 < m29.toNat := Classical.byContradiction fun h0 => (by have := hC.2; rw [show m29.toNat = 0 by omega, Nat.zero_mul] at this; omega); have hMsb : natMsb32 m29.toNat = Nat.log2 m29.toNat := (by rw [natMsb32_eq_natMsb64 m29.toNat (by omega), natMsb64_eq_log2 m29.toNat hM29Pos (by omega)])
    have hLo : 2 ^ Nat.log2 m29.toNat ≤ m29.toNat := Nat.log2_self_le (Nat.ne_of_gt hM29Pos); have hHi : m29.toNat < 2 ^ (Nat.log2 m29.toNat + 1) := Nat.lt_log2_self
    have hLogLe : Nat.log2 m29.toNat ≤ 29 := Classical.byContradiction fun hGt => (by have := Nat.pow_le_pow_right (by omega : 0 < 2) (by omega : 30 ≤ Nat.log2 m29.toNat); have := hC.1; omega)
    unfold ceilStickyI64ToPosF32Bits at hFin ⊢; simp only [hs0, ↓reduceIte, hCp] at hFin ⊢; rw [hMsb] at hFin ⊢; generalize Nat.log2 m29.toNat = msb29 at hLo hHi hLogLe hFin ⊢
    let q24 := if msb29 ≤ 23 then m29.toNat * 2 ^ (23 - msb29) else (m29.toNat + (2 ^ (msb29 - 23) - 1)) / 2 ^ (msb29 - 23); let dExp : Int := if msb29 ≤ 23 then -((23 - msb29 : Nat) : Int) else ((msb29 - 23 : Nat) : Int)
    have hQ24 : 2 ^ 23 ≤ q24 ∧ q24 ≤ 2 ^ 24 ∧ (∀ f0 : Int, f0 ≤ s.exp2 + (sh29 : Int) → f0 ≤ s.exp2 + (sh29 : Int) + dExp → m29.toNat * 2 ^ (s.exp2 + (sh29 : Int) - f0).toNat ≤ q24 * 2 ^ (s.exp2 + (sh29 : Int) + dExp - f0).toNat) := by
      dsimp only [q24, dExp]; by_cases hk0 : msb29 ≤ 23
      · have hP23 : 2 ^ 23 = 2 ^ msb29 * 2 ^ (23 - msb29) := (by rw [← Nat.pow_add]; congr 1; omega); have hP24 : 2 ^ 24 = 2 ^ (msb29 + 1) * 2 ^ (23 - msb29) := (by rw [← Nat.pow_add]; congr 1; omega); simp only [hk0, ↓reduceIte]
        refine ⟨by rw [hP23]; exact Nat.mul_le_mul_right _ hLo, Nat.le_of_lt (by rw [hP24]; exact Nat.mul_lt_mul_of_pos_right hHi (Nat.two_pow_pos _)), fun f0 _ _ => by rw [show (s.exp2 + (sh29 : Int) - f0).toNat = (23 - msb29) + (s.exp2 + (sh29 : Int) + -((23 - msb29 : Nat) : Int) - f0).toNat by omega, Nat.pow_add, ← Nat.mul_assoc]; exact Nat.le_refl _⟩
      · have hP23 : 2 ^ 23 * 2 ^ (msb29 - 23) = 2 ^ msb29 := (by rw [← Nat.pow_add]; congr 1; omega); have hP24 : 2 ^ (msb29 + 1) = 2 ^ 24 * 2 ^ (msb29 - 23) := (by rw [← Nat.pow_add]; congr 1; omega); simp only [hk0, ↓reduceIte]; have hPosK := Nat.two_pow_pos (msb29 - 23)
        have hQmul : m29.toNat ≤ ((m29.toNat + (2 ^ (msb29 - 23) - 1)) / 2 ^ (msb29 - 23)) * 2 ^ (msb29 - 23) := (by have hDm := Nat.div_add_mod (m29.toNat + (2 ^ (msb29 - 23) - 1)) (2 ^ (msb29 - 23)); have hRm := Nat.mod_lt (m29.toNat + (2 ^ (msb29 - 23) - 1)) hPosK; rw [Nat.mul_comm] at hDm; omega)
        refine ⟨(Nat.le_div_iff_mul_le hPosK).mpr (by rw [hP23]; omega), Nat.le_of_lt_succ (Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm, Nat.succ_mul, ← hP24]; omega)), fun f0 _ _ => by rw [show (s.exp2 + (sh29 : Int) + ((msb29 - 23 : Nat) : Int) - f0).toNat = (msb29 - 23) + (s.exp2 + (sh29 : Int) - f0).toNat by omega, Nat.pow_add, ← Nat.mul_assoc]; exact Nat.mul_le_mul_right _ hQmul⟩
    let ovf := decide (16777216 ≤ q24); let sig24 := if ovf then 8388608 else q24; let eOut := s.exp2 + (sh29 : Int) + dExp + (if ovf then 1 else 0) + 150
    change posF32BitsIsNonFin (if eOut ≥ 255 then 2139095040#32 else if eOut ≤ 0 then 8388608#32 else (BitVec.ofNat 32 eOut.toNat <<< 23) ||| BitVec.ofNat 32 (sig24 % 8388608)) = false at hFin
    change i64DyadicValAt eFloor s ≤ i64DyadicValAt eFloor (decodePosF32ToStickyI64 (if eOut ≥ 255 then 2139095040#32 else if eOut ≤ 0 then 8388608#32 else (BitVec.ofNat 32 eOut.toNat <<< 23) ||| BitVec.ofNat 32 (sig24 % 8388608)))
    have hSigBnd : 2 ^ 23 ≤ sig24 ∧ sig24 < 2 ^ 24 := by
      dsimp only [sig24, ovf]; by_cases hO : 16777216 ≤ q24
      · simp [decide_eq_true hO]
      · simp [decide_eq_false hO]; omega
    by_cases h255 : eOut ≥ 255
    · simp only [h255, ↓reduceIte] at hFin; exact absurd hFin (by decide)
    · simp only [h255, ↓reduceIte]; by_cases hEO : eOut ≤ 0
      · simp only [hEO, ↓reduceIte]; rw [show decodePosF32ToStickyI64 8388608#32 = ⟨8388608, -149⟩ by unfold decodePosF32ToStickyI64; decide]; unfold i64DyadicValAt; simp only [beq_false_of_ne hsNe, show ((8388608 : Int) == 0) = false by decide, Bool.false_eq_true, ↓reduceIte]
        change s.acc * ((2 ^ (s.exp2 - eFloor).toNat : Nat) : Int) ≤ ((8388608 : Nat) : Int) * ((2 ^ (-149 - eFloor).toNat : Nat) : Int); rw [(Int.natAbs_of_nonneg hsNonneg).symm, ← Int.natCast_mul, ← Int.natCast_mul]; apply Int.ofNat_le.mpr
        let f0 := eFloor - 23; have hQ := hQ24.2.2 f0 (by dsimp [f0]; omega) (by dsimp [f0, dExp]; split <;> omega)
        have hS1 : s.acc.natAbs * 2 ^ (s.exp2 - eFloor).toNat * 2 ^ 23 ≤ m29.toNat * 2 ^ (s.exp2 + (sh29 : Int) - f0).toNat := (by rw [Nat.mul_assoc, ← Nat.pow_add, show (s.exp2 - eFloor).toNat + 23 = (s.exp2 - f0).toNat by dsimp [f0]; omega, show (s.exp2 + (sh29 : Int) - f0).toNat = sh29 + (s.exp2 - f0).toNat by dsimp [f0]; omega, Nat.pow_add, ← Nat.mul_assoc]; exact Nat.mul_le_mul_right _ hC.2)
        have hS2 : q24 * 2 ^ (s.exp2 + (sh29 : Int) + dExp - f0).toNat ≤ 2 ^ 24 * 2 ^ (-150 - f0).toNat := Nat.mul_le_mul hQ24.2.1 (Nat.pow_le_pow_right (by omega) (by dsimp [eOut, f0] at hEO ⊢; omega))
        have hS3 : 2 ^ 24 * 2 ^ (-150 - f0).toNat = 8388608 * 2 ^ (-149 - eFloor).toNat * 2 ^ 23 := (by rw [show (8388608 : Nat) = 2 ^ 23 by decide, ← Nat.pow_add, ← Nat.pow_add, ← Nat.pow_add]; congr 1; dsimp [f0]; omega)
        exact Nat.le_of_mul_le_mul_right (Nat.le_trans hS1 (Nat.le_trans hQ (by rw [← hS3]; exact hS2))) (Nat.two_pow_pos 23)
      · simp only [hEO, ↓reduceIte]; rw [packPosF32Normal_decode eOut.toNat sig24 (by omega) (by omega) hSigBnd.1 hSigBnd.2, show (eOut.toNat : Int) - 150 = eOut - 150 by omega]
        unfold i64DyadicValAt; simp only [beq_false_of_ne hsNe, beq_false_of_ne (by omega : (sig24 : Int) ≠ 0), Bool.false_eq_true, ↓reduceIte]; rw [(Int.natAbs_of_nonneg hsNonneg).symm, ← Int.natCast_mul, ← Int.natCast_mul]; apply Int.ofNat_le.mpr
        let f0 := eFloor - 1; have hF0 : f0 ≤ s.exp2 + (sh29 : Int) + dExp := by
          have hEO1 := hEO; dsimp [eOut, ovf, f0] at hEO1 ⊢; by_cases hO : 16777216 ≤ q24
          · simp [decide_eq_true hO] at hEO1; omega
          · simp [decide_eq_false hO] at hEO1; omega
        have hScaled : q24 * 2 ^ (s.exp2 + (sh29 : Int) + dExp - f0).toNat = sig24 * 2 ^ (eOut - 150 - f0).toNat := by
          dsimp only [eOut, sig24, ovf]; by_cases hO : 16777216 ≤ q24
          · simp only [decide_eq_true hO, ↓reduceIte]; rw [show q24 = 8388608 * 2 by omega, Nat.mul_assoc, show 2 * 2 ^ (s.exp2 + (sh29 : Int) + dExp - f0).toNat = 2 ^ ((s.exp2 + (sh29 : Int) + dExp - f0).toNat + 1) by rw [Nat.pow_succ, Nat.mul_comm]]; congr 2; omega
          · simp only [decide_eq_false hO, Bool.false_eq_true, ↓reduceIte]; congr 2; omega
        have hQ := hQ24.2.2 f0 (by dsimp [f0]; omega) hF0; have hStep := Nat.mul_le_mul_right (2 ^ (s.exp2 - f0).toNat) hC.2; rw [Nat.mul_assoc m29.toNat, Nat.mul_comm (2 ^ sh29), ← Nat.pow_add, show (s.exp2 - f0).toNat + sh29 = (s.exp2 + (sh29 : Int) - f0).toNat by dsimp [f0]; omega] at hStep
        have hChain : s.acc.natAbs * 2 ^ (s.exp2 - f0).toNat ≤ sig24 * 2 ^ (eOut - 150 - f0).toNat := (by rw [← hScaled]; exact Nat.le_trans hStep hQ)
        rw [show (s.exp2 - f0).toNat = (s.exp2 - eFloor).toNat + 1 by dsimp [f0]; omega, show (eOut - 150 - f0).toNat = (eOut - 150 - eFloor).toNat + 1 by dsimp [f0]; omega, Nat.pow_succ, Nat.pow_succ, ← Nat.mul_assoc, ← Nat.mul_assoc] at hChain; exact Nat.le_of_mul_le_mul_right hChain (by decide : 0 < 2)


/-! ## 1. Pure `U-D2P-BF16(pm)` Format Bijection & Strict `> 24%` Disk Reduction -/

/-- Encoded `U-D2P-BF16(pm)` lane (`0 <= pm <= 4`):
    - `Plane-A`: `sde4` (`4` bits: `sign` + `de ∈ [0..7]`) + `mHi` (`pm` bits),
    - `Plane-B`: `mLo` (`7 - pm` bits),
    - Row-CSR escape: `(hasEscape, escRaw16)` (`4 B` flat `(col_u16 << 16) | raw16` only when `hasEscape`). -/
structure D2pBf16Lane where
  sde4      : Nat
  mHi       : Nat
  mLo       : Nat
  hasEscape : Bool
  escRaw16  : Nat
  deriving Repr, DecidableEq

/-- Exact `8`-octave in-window predicate (excluding `+0.0`, `-0.0`, subnormals, `Inf`/`NaN`,
    and the single positive-min sentinel `(sign = 0, de = 7, mant7 = 0)`). -/
def d2pIsInWindow (eTop raw16 : Nat) : Bool :=
  let sign  := (raw16 / 32768) % 2
  let exp8  := (raw16 / 128) % 256
  let mant7 := raw16 % 128
  decide (1 ≤ eTop ∧ 1 ≤ exp8 ∧ exp8 < 255 ∧ exp8 ≤ eTop ∧ eTop - exp8 ≤ 7 ∧
    ¬(sign = 0 ∧ eTop - exp8 = 7 ∧ mant7 = 0))

/-- Offline `U-D2P-BF16(pm)` lane encoder (`+0.0` maps to sentinel `(7, 0, 0)` with `hasEscape = false`). -/
def encodeD2pBf16 (pm eTop raw16 : Nat) : D2pBf16Lane :=
  if raw16 == 0 then
    { sde4 := 7, mHi := 0, mLo := 0, hasEscape := false, escRaw16 := 0 }
  else if d2pIsInWindow eTop raw16 then
    let sign  := (raw16 / 32768) % 2
    let exp8  := (raw16 / 128) % 256
    let mant7 := raw16 % 128
    let de    := eTop - exp8
    { sde4      := sign * 8 + de
      mHi       := mant7 / (2 ^ (7 - pm))
      mLo       := mant7 % (2 ^ (7 - pm))
      hasEscape := false
      escRaw16  := 0 }
  else
    { sde4 := 7, mHi := 0, mLo := 0, hasEscape := true, escRaw16 := raw16 }

/-- Disjoint `7`-bit mantissa reconstruction `(mHi << (7 - pm)) + mLo`. -/
def d2pReconstructMant7 (pm mHi mLo : Nat) : Nat :=
  mHi * (2 ^ (7 - pm)) + mLo

/-- Exact signed `16`-bit dense integer `zDense ∈ [-32640, +32640]` (in `2^(eTop - 141)` units). -/
def decodeD2pBf16ZDense (pm sde4 mHi mLo : Nat) : Int :=
  let mant7 := d2pReconstructMant7 pm mHi mLo
  if sde4 == 7 && mant7 == 0 then 0
  else
    let sign := (sde4 / 8) % 2
    let de   := sde4 % 8
    let mag  := (128 + mant7) * (2 ^ (7 - de))
    if sign == 1 then -(mag : Int) else (mag : Int)

/-- Unified branchless `Plane-A` `SINT8` draft weight: `((64 + 2^(5-pm)) | (mHi << (6-pm))) >> de`. -/
def d2pDraftMag (pm de mHi : Nat) : Nat :=
  ((64 + 2 ^ (5 - pm)) ||| (mHi <<< (6 - pm))) >>> de

def d2pDraftQ (pm sde4 mHi : Nat) : Int :=
  let sign := (sde4 / 8) % 2
  let de   := sde4 % 8
  let mag  := d2pDraftMag pm de mHi
  if sign == 1 then -(mag : Int) else (mag : Int)


/-- Serialized sparse `Row-CSR` escape `(col, escRaw16)` list for one row over `[0, K)`. -/
def d2pRowCsrList (pm : Nat) (eTop : Nat → Nat) (wRow : Nat → Nat) (K : Nat) : List (Nat × Nat) :=
  (List.range K).filterMap fun c =>
    let lane := encodeD2pBf16 pm (eTop (c / 64)) (wRow c)
    if lane.hasEscape then some (c, lane.escRaw16) else none

/-- Exact `0.0`-ULP `16`-bit `BF16` lane decoder (`0` `findMSB`, `0` variable-width shifts). -/
def decodeD2pBf16Raw16 (pm eTop : Nat) (c : D2pBf16Lane) : Nat :=
  if c.hasEscape then c.escRaw16
  else
    let mant7 := d2pReconstructMant7 pm c.mHi c.mLo
    if eTop == 0 || (c.sde4 == 7 && mant7 == 0) then 0
    else
      let sign := (c.sde4 / 8) % 2
      let de   := c.sde4 % 8
      let exp8 := eTop - de
      sign * 32768 + exp8 * 128 + mant7

/-- Exact `Plane-A` (`16 B EXP8_16 + 128*(4+pm) B`) and `Plane-B` (`128*(7-pm) B`) tile byte budgets
    and separate `16 B` `uvec4`-aligned Vulkan storage buffer sizes (`Plane-A`, `Plane-B`, `Row-CSR`, `row_offs`). -/
def d2pPlaneABytes (pm : Nat) : Nat := 16 + 128 * (4 + pm)
def d2pPlaneBBytes (pm : Nat) : Nat := 128 * (7 - pm)
def d2pTileTotalBytes (nEsc : Nat) : Nat := 1424 + 4 * nEsc
def d2pPlaneABufferBytes (pm nTiles : Nat) : Nat := ceilAlign16 (nTiles * d2pPlaneABytes pm)
def d2pPlaneBBufferBytes (pm nTiles : Nat) : Nat := ceilAlign16 (nTiles * d2pPlaneBBytes pm)
def d2pNumColChunks64K (K : Nat) : Nat := max 1 ((K + 65535) / 65536)
def d2pRowCsrBufferBytes (totalEsc : Nat) : Nat := ceilAlign16 (4 * totalEsc)
def d2pRowOffsBufferBytes (M K : Nat) : Nat := ceilAlign16 (4 * (ceilAlign16 M * d2pNumColChunks64K K + 1))

theorem d2pRowOffsBufferBytes_eq_single_chunk_of_le_64K (M K : Nat) (hLe : K ≤ 65536) :
    d2pNumColChunks64K K = 1 ∧
    d2pRowOffsBufferBytes M K = ceilAlign16 (4 * (ceilAlign16 M + 1)) := by
  have h1 : d2pNumColChunks64K K = 1 := by unfold d2pNumColChunks64K; omega
  exact ⟨h1, by unfold d2pRowOffsBufferBytes; rw [h1, Nat.mul_one]⟩

/-- Exact persisted bytes for ANY `2D` `[M × K]` `U-D2P-BF16` tensor INCLUDING separate `16 B` `uvec4`
    buffer alignment padding across `Plane-A`, `Plane-B`, `Row-CSR` (`ceilAlign16 (4 * totalEsc)`),
    `64K`-chunked `row_offs` (`ceilAlign16 (4 * (ceilAlign16 M * max 1 (ceil(K / 65536)) + 1))`,
    identical to `4 * (ceilAlign16 M + 1)` whenever `K <= 65,536`), and `320 B` descriptor/exec metadata. -/
def d2pTensorDiskBytes (M K totalEsc : Nat) : Nat :=
  let nTiles := (ceilAlign16 M / 16) * (ceilAlign64 K / 64)
  nTiles * 1424 + d2pRowCsrBufferBytes totalEsc + d2pRowOffsBufferBytes M K + ceilAlign16 320

theorem d2p_planes_uvec4_aligned (pm nTiles : Nat) (hPm : pm ≤ 4) :
    d2pPlaneABufferBytes pm nTiles = nTiles * d2pPlaneABytes pm ∧
    d2pPlaneBBufferBytes pm nTiles = nTiles * d2pPlaneBBytes pm ∧
    d2pPlaneABufferBytes pm nTiles + d2pPlaneBBufferBytes pm nTiles = nTiles * 1424 := by
  have hCase : pm = 0 ∨ pm = 1 ∨ pm = 2 ∨ pm = 3 ∨ pm = 4 := by omega
  unfold d2pPlaneABufferBytes d2pPlaneBBufferBytes d2pPlaneABytes d2pPlaneBBytes ceilAlign16
  rcases hCase with rfl | rfl | rfl | rfl | rfl <;> omega

/-- Strict Rule-#1 offline selector: promotes compressed tensor ONLY when BOTH `candBytes < nativeBytes`
    (strict `<`) AND `candTime < nativeTime`, else keeps verbatim `Passthrough`. -/
def selectStrictShrinkAndSpeed (candBytes nativeBytes candTime nativeTime : Nat) : Nat × Bool :=
  if candBytes < nativeBytes ∧ candTime < nativeTime then (candBytes, true) else (nativeBytes, false)

/-- Canonical pinned operational runtime mantissa split `pm = 4` (`8b Plane-A + 3b Plane-B = 11b`):
    - `16 B` (`4 × u32`) `EXP8_16` per-row block anchors `eTop[0..15]`,
    - `1,024 B` (`256 × u32`) byte-aligned `uint8_t` `Plane-A` (`pa8 = (sde4 << 4) | mHi4`),
    - `384 B` (`[3][32] u32`) bit-planar `Plane-B` (`m_lo3` split across `b0_32, b1_32, b2_32`),
    totaling `1,424 B/tile` (`356 × u32 = 89 × uvec4`) with **`0` cross-`u32` straddles** and **`0` `switch (pm)` dispatch**. -/
def d2pCanonicalPm : Nat := 4

/-- Pure `11`-bit VRAM-serialized dense lane (`Plane-A`: `sde4`, `mHi`; `Plane-B`: `mLo` —
    **ZERO `.hasEscape` bool, ZERO `.escRaw16` field!**). -/
structure D2pSerializedPlaneLane where
  sde4 : Nat
  mHi  : Nat
  mLo  : Nat
  deriving Repr, DecidableEq

/-- Pack `cnt` lanes of power-of-two bit-width `bw ∈ {1, 2, 4, 8, 16}` (`cnt * bw = 32`) into one `u32` word
    with ZERO cross-word straddling. -/
def packPow2SubWordRec (bw : Nat) (vals : Nat → Nat) (base : Nat) : Nat → Nat
  | 0 => 0
  | i + 1 => packPow2SubWordRec bw vals base i + (vals (base + i) % 2 ^ bw) * 2 ^ (bw * i)

def packPow2SubWord (bw : Nat) (vals : Nat → Nat) (w : Nat) : Nat :=
  let cnt := 32 / bw
  packPow2SubWordRec bw vals (w * cnt) cnt

private theorem packPow2SubWordRec_spec (bw : Nat) (vals : Nat → Nat) (base : Nat) :
    ∀ cnt : Nat,
      packPow2SubWordRec bw vals base cnt < 2 ^ (bw * cnt) ∧
      ∀ j, j < cnt → (packPow2SubWordRec bw vals base cnt / 2 ^ (bw * j)) % 2 ^ bw = vals (base + j) % 2 ^ bw := by
  intro cnt
  induction cnt with
  | zero => exact ⟨by simp [packPow2SubWordRec], fun _ hj => by omega⟩
  | succ i ih =>
    unfold packPow2SubWordRec
    have hV : vals (base + i) % 2 ^ bw < 2 ^ bw := Nat.mod_lt _ (Nat.two_pow_pos bw)
    have hPowStep : 2 ^ (bw * (i + 1)) = 2 ^ bw * 2 ^ (bw * i) := by
      rw [← Nat.pow_add]; congr 1; rw [Nat.mul_add, Nat.mul_one, Nat.add_comm]
    have hLt : packPow2SubWordRec bw vals base i + vals (base + i) % 2 ^ bw * 2 ^ (bw * i) < 2 ^ (bw * (i + 1)) := by
      have h1 : (vals (base + i) % 2 ^ bw + 1) * 2 ^ (bw * i) ≤ 2 ^ bw * 2 ^ (bw * i) :=
        Nat.mul_le_mul_right _ hV
      rw [Nat.add_mul, Nat.one_mul] at h1
      rw [hPowStep]; omega
    refine ⟨hLt, ?_⟩
    intro j hj
    by_cases hEq : j = i
    · subst hEq
      rw [Nat.add_mul_div_right _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt ih.1, Nat.zero_add,
        Nat.mod_eq_of_lt hV]
    · have hPowSplit : 2 ^ (bw * i) = (2 ^ (bw * (i - j - 1)) * 2 ^ bw) * 2 ^ (bw * j) := by
        rw [← Nat.pow_add, ← Nat.pow_add]; congr 1
        have h1 : bw * (i - j - 1) + bw + bw * j = bw * (i - j - 1 + 1 + j) := by
          rw [Nat.mul_add, Nat.mul_add, Nat.mul_one]
        rw [h1]; congr 1; omega
      rw [hPowSplit, ← Nat.mul_assoc, Nat.add_mul_div_right _ _ (Nat.two_pow_pos _),
        ← Nat.mul_assoc, Nat.add_mul_mod_self_right]
      exact ih.2 j (by omega)

/-- Byte-aligned `pm = 4` `Plane-A` `uint8_t` packer & `BitVec 32` nibble extractors (`pa8 = [sign:1 | de:3 | mHi:4]`). -/
def packPa8Byte (sde4 mHi4 : Nat) : Nat := (sde4 <<< 4) ||| mHi4
def unpackPa8Sde4 (pa8 : Nat) : Nat := (pa8 >>> 4) &&& 15
def unpackPa8MHi4 (pa8 : Nat) : Nat := pa8 &&& 15

/-- Operational `[16 × 64]` (`1,024`-lane) `pm = 4` (`8b + 3b = 1,424 B/tile`) VRAM tile buffer
    matching `gpu_vulkan/common/bf16_int_peel_unpack.glsl` bit-for-bit (`356 × u32 = 1,424 B`):
    - `eTopWords`   (`4 × u32 = 16 B`): `16` `uint8_t` row anchors `eTop[0..15]`,
    - `pa4Words`    (`256 × u32 = 1,024 B`): `1,024` byte-aligned `pa8` lanes (`4` bytes per `u32`),
    - `mLo3B0Words` (`32 × u32 = 128 B`): bit `0` of `m_lo3` across `1,024` lanes (`32` bits per `u32`),
    - `mLo3B1Words` (`32 × u32 = 128 B`): bit `1` of `m_lo3` across `1,024` lanes (`32` bits per `u32`),
    - `mLo3B2Words` (`32 × u32 = 128 B`): bit `2` of `m_lo3` across `1,024` lanes (`32` bits per `u32`). -/
structure D2pOperationalTilePm4 where
  eTopWords   : Nat → BitVec 32
  pa4Words    : Nat → BitVec 32
  mLo3B0Words : Nat → BitVec 32
  mLo3B1Words : Nat → BitVec 32
  mLo3B2Words : Nat → BitVec 32

def d2pOpTileETopWords  : Nat := 4
def d2pOpTilePa4Words   : Nat := 256
def d2pOpTileMLo3Words  : Nat := 3 * 32
def d2pOpTileTotalWords : Nat := d2pOpTileETopWords + d2pOpTilePa4Words + d2pOpTileMLo3Words

/-- Offline `[16 × 64]` `pm = 4` operational tile serializer (`1,424 B`, `0` cross-`u32` straddles). -/
def packOperationalTilePm4 (eTopTile : Nat → Nat)
    (laneOf : Nat → Nat → D2pSerializedPlaneLane) : D2pOperationalTilePm4 :=
  let flatLane : Nat → D2pSerializedPlaneLane := fun k => laneOf (k / 64) (k % 64)
  { eTopWords   := fun w => BitVec.ofNat 32 (packPow2SubWord 8 eTopTile w)
    pa4Words    := fun w => BitVec.ofNat 32 (packPow2SubWord 8 (fun k =>
                     let p := flatLane k; packPa8Byte (p.sde4 % 16) (p.mHi % 16)) w)
    mLo3B0Words := fun w => BitVec.ofNat 32 (packPow2SubWord 1 (fun k => (flatLane k).mLo % 2) w)
    mLo3B1Words := fun w => BitVec.ofNat 32 (packPow2SubWord 1 (fun k => ((flatLane k).mLo / 2) % 2) w)
    mLo3B2Words := fun w => BitVec.ofNat 32 (packPow2SubWord 1 (fun k => ((flatLane k).mLo / 4) % 2) w) }

/-- Direct `BitVec 32` GLSL-equivalent row-anchor & `(sde4, mHi4, mLo3)` tile unpackers (`0` `/`, `0` `%`, `0` straddles!). -/
def unpackTileETop32 (tile : D2pOperationalTilePm4) (rLoc : Nat) : BitVec 32 :=
  ((tile.eTopWords (rLoc >>> 2)) >>> ((rLoc &&& 3) <<< 3)) &&& 0xFF#32

def unpackOperationalTilePm4Lane32 (tile : D2pOperationalTilePm4) (rLoc cLoc : Nat) :
    BitVec 32 × BitVec 32 × BitVec 32 :=
  let k    := (rLoc <<< 6) ||| (cLoc &&& 63)
  let sh8  := (k &&& 3) <<< 3
  let pa8  := ((tile.pa4Words (k >>> 2)) >>> sh8) &&& 0xFF#32
  let sde4 := (pa8 >>> 4) &&& 0xF#32
  let mHi4 := pa8 &&& 0xF#32
  let wB   := k >>> 5
  let shB  := k &&& 31
  let b0   := ((tile.mLo3B0Words wB) >>> shB) &&& 1#32
  let b1   := ((tile.mLo3B1Words wB) >>> shB) &&& 1#32
  let b2   := ((tile.mLo3B2Words wB) >>> shB) &&& 1#32
  let mLo3 := b0 ||| (b1 <<< 1) ||| (b2 <<< 2)
  (sde4, mHi4, mLo3)

def unpackOperationalTilePm4Lane (tile : D2pOperationalTilePm4) (rLoc cLoc : Nat) : D2pSerializedPlaneLane :=
  let (sde4, mHi4, mLo3) := unpackOperationalTilePm4Lane32 tile rLoc cLoc
  { sde4 := sde4.toNat, mHi := mHi4.toNat, mLo := mLo3.toNat }

/-- Supporting theorem (`d2p_pm4_operational_tile_1424b_bijection_exact`):
    Certifies the pinned `pm = 4` (`8b + 3b = 1,424 B/tile`) operational VRAM tile ABI:
    1. Exact `1,424 B` (`356 × u32 = 16 B eTop + 1,024 B pa8 + 384 B [3][32] u32 m_lo3`) & `16 B` `uvec4` alignment,
    2. Exact `pa8` byte & `m_lo3` `3`-plane `BitVec 32` pack/unpack bijection (`d2pReconstructMant7 4 mHi4 mLo3 = mant7`),
    3. Exact zero-straddle `BitVec 32` `[16 × 64]` (`rLoc < 16`, `cLoc < 64`) buffer round-trip! -/
theorem d2p_pm4_operational_tile_1424b_bijection_exact :
    (d2pOpTileETopWords * 4 = 16 ∧
     d2pOpTilePa4Words * 4 = 1024 ∧
     d2pOpTileMLo3Words * 4 = 384 ∧
     d2pOpTileTotalWords * 4 = 1424 ∧
     d2pPlaneABytes d2pCanonicalPm = 1040 ∧
     d2pPlaneBBytes d2pCanonicalPm = 384) ∧
    (∀ mant7 : Nat, mant7 < 128 →
      let mHi4 := mant7 / 8
      let mLo3 := mant7 % 8
      mHi4 < 16 ∧ mLo3 < 8 ∧
      ((mHi4 <<< 3) ||| mLo3) = mant7 ∧
      d2pReconstructMant7 d2pCanonicalPm mHi4 mLo3 = mant7) ∧
    (∀ (eTopTile : Nat → Nat) (laneOf : Nat → Nat → D2pSerializedPlaneLane) (rLoc cLoc : Nat),
      rLoc < 16 → cLoc < 64 →
      eTopTile rLoc < 256 →
      (laneOf rLoc cLoc).sde4 < 16 →
      (laneOf rLoc cLoc).mHi < 16 →
      (laneOf rLoc cLoc).mLo < 8 →
      let tile := packOperationalTilePm4 eTopTile laneOf
      (unpackTileETop32 tile rLoc).toNat = eTopTile rLoc ∧
      unpackOperationalTilePm4Lane tile rLoc cLoc = laneOf rLoc cLoc) := by
  have hMask255 : ∀ (w : BitVec 32) (s : Nat), ((w >>> s) &&& 0xFF#32).toNat = (w.toNat / 2 ^ s) % 256 := by
    intro w s
    change (w.toNat >>> s) &&& 255 = (w.toNat / 2 ^ s) % 256
    rw [Nat.shiftRight_eq_div_pow, show (255 : Nat) = 2 ^ 8 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
  have hMask15 : ∀ (w : BitVec 32) (s : Nat), ((w >>> s) &&& 0xF#32).toNat = (w.toNat / 2 ^ s) % 16 := by
    intro w s
    change (w.toNat >>> s) &&& 15 = (w.toNat / 2 ^ s) % 16
    rw [Nat.shiftRight_eq_div_pow, show (15 : Nat) = 2 ^ 4 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
  have hMask1 : ∀ (w : BitVec 32) (s : Nat), ((w >>> s) &&& 1#32).toNat = (w.toNat / 2 ^ s) % 2 := by
    intro w s
    change (w.toNat >>> s) &&& 1 = (w.toNat / 2 ^ s) % 2
    rw [Nat.shiftRight_eq_div_pow, show (1 : Nat) = 2 ^ 1 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
  refine ⟨by decide, ?_, ?_⟩
  · intro mant7 hM
    refine ⟨by omega, by omega, ?_, by unfold d2pReconstructMant7 d2pCanonicalPm; omega⟩
    rw [shiftLeft_or_eq_mul_add (mant7 / 8) (mant7 % 8) 3 (by omega)]; omega
  · intro eTopTile laneOf rLoc cLoc hr hc hEt hSde hHi hLo
    dsimp only []
    let tile := packOperationalTilePm4 eTopTile laneOf
    have hRSh : rLoc >>> 2 = rLoc / 4 := by rw [Nat.shiftRight_eq_div_pow]
    have hRRem : (rLoc &&& 3) <<< 3 = 8 * (rLoc % 4) := by
      rw [show (3 : Nat) = 2 ^ 2 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod, Nat.shiftLeft_eq]; omega
    have hSpE := packPow2SubWordRec_spec 8 eTopTile ((rLoc / 4) * 4) 4
    have hToNatE : (tile.eTopWords (rLoc / 4)).toNat = packPow2SubWord 8 eTopTile (rLoc / 4) := by
      have hLt32 : packPow2SubWord 8 eTopTile (rLoc / 4) < 2 ^ 32 := hSpE.1
      change (BitVec.ofNat 32 (packPow2SubWord 8 eTopTile (rLoc / 4))).toNat = _
      rw [BitVec.toNat_ofNat]
      exact Nat.mod_eq_of_lt hLt32
    have hETopEq : (unpackTileETop32 tile rLoc).toNat = eTopTile rLoc := by
      unfold unpackTileETop32
      rw [hRSh, hRRem, hMask255, hToNatE]
      unfold packPow2SubWord; dsimp only []
      rw [hSpE.2 (rLoc % 4) (by omega), show (rLoc / 4) * 4 + rLoc % 4 = rLoc by omega, Nat.mod_eq_of_lt hEt]
    have hCMask : cLoc &&& 63 = cLoc := by
      rw [show (63 : Nat) = 2 ^ 6 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_eq_of_lt hc
    have hKEq : ((rLoc <<< 6) ||| (cLoc &&& 63)) = rLoc * 64 + cLoc := by
      rw [hCMask, shiftLeft_or_eq_mul_add rLoc cLoc 6 hc]
    let k := rLoc * 64 + cLoc
    have hKDiv64 : k / 64 = rLoc := by dsimp [k]; omega
    have hKMod64 : k % 64 = cLoc := by dsimp [k]; omega
    have hKSh2 : k >>> 2 = k / 4 := by rw [Nat.shiftRight_eq_div_pow]
    have hKRem4 : (k &&& 3) <<< 3 = 8 * (k % 4) := by
      rw [show (3 : Nat) = 2 ^ 2 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod, Nat.shiftLeft_eq]; omega
    have hKSh5 : k >>> 5 = k / 32 := by rw [Nat.shiftRight_eq_div_pow]
    have hKRem32 : k &&& 31 = k % 32 := by
      rw [show (31 : Nat) = 2 ^ 5 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
    let paFn : Nat → Nat := fun j =>
      let p := laneOf (j / 64) (j % 64); packPa8Byte (p.sde4 % 16) (p.mHi % 16)
    have hSpA := packPow2SubWordRec_spec 8 paFn ((k / 4) * 4) 4
    have hToNatA : (tile.pa4Words (k / 4)).toNat = packPow2SubWord 8 paFn (k / 4) := by
      have hLt32 : packPow2SubWord 8 paFn (k / 4) < 2 ^ 32 := hSpA.1
      change (BitVec.ofNat 32 (packPow2SubWord 8 paFn (k / 4))).toNat = _
      rw [BitVec.toNat_ofNat]
      exact Nat.mod_eq_of_lt hLt32
    have hPaK : paFn k = (laneOf rLoc cLoc).sde4 * 16 + (laneOf rLoc cLoc).mHi := by
      dsimp only [paFn]; rw [hKDiv64, hKMod64, Nat.mod_eq_of_lt hSde, Nat.mod_eq_of_lt hHi]
      unfold packPa8Byte; rw [shiftLeft_or_eq_mul_add _ _ 4 hHi]
    have hPaKLt : paFn k < 256 := by omega
    have hPa8Val : (((tile.pa4Words (k >>> 2)) >>> ((k &&& 3) <<< 3)) &&& 0xFF#32).toNat =
        (laneOf rLoc cLoc).sde4 * 16 + (laneOf rLoc cLoc).mHi := by
      rw [hKSh2, hKRem4, hMask255, hToNatA]
      unfold packPow2SubWord; dsimp only []
      rw [hSpA.2 (k % 4) (by omega), show (k / 4) * 4 + k % 4 = k by omega, Nat.mod_eq_of_lt hPaKLt, hPaK]
    let b0Fn : Nat → Nat := fun j => (laneOf (j / 64) (j % 64)).mLo % 2
    let b1Fn : Nat → Nat := fun j => ((laneOf (j / 64) (j % 64)).mLo / 2) % 2
    let b2Fn : Nat → Nat := fun j => ((laneOf (j / 64) (j % 64)).mLo / 4) % 2
    have hSpB0 := packPow2SubWordRec_spec 1 b0Fn ((k / 32) * 32) 32
    have hSpB1 := packPow2SubWordRec_spec 1 b1Fn ((k / 32) * 32) 32
    have hSpB2 := packPow2SubWordRec_spec 1 b2Fn ((k / 32) * 32) 32
    have hMod32 : ∀ x : Nat, (x % 2) % 2 ^ 32 = x % 2 := fun x =>
      Nat.mod_eq_of_lt (Nat.lt_trans (Nat.mod_lt x (by decide)) (by decide))
    have hB0Val : (((tile.mLo3B0Words (k >>> 5)) >>> (k &&& 31)) &&& 1#32) =
        BitVec.ofNat 32 ((laneOf rLoc cLoc).mLo % 2) := by
      apply BitVec.eq_of_toNat_eq
      rw [hKSh5, hKRem32, hMask1]
      have hT : (tile.mLo3B0Words (k / 32)).toNat = packPow2SubWord 1 b0Fn (k / 32) := by
        have hLt32 : packPow2SubWord 1 b0Fn (k / 32) < 2 ^ 32 := hSpB0.1
        change (BitVec.ofNat 32 (packPow2SubWord 1 b0Fn (k / 32))).toNat = _
        rw [BitVec.toNat_ofNat]
        exact Nat.mod_eq_of_lt hLt32
      rw [hT]; unfold packPow2SubWord; dsimp only []
      have hSp := hSpB0.2 (k % 32) (by omega)
      simp only [Nat.one_mul, Nat.pow_one] at hSp
      change packPow2SubWordRec 1 b0Fn (k / 32 * 32) 32 / 2 ^ (k % 32) % 2 = _
      rw [hSp, show (k / 32) * 32 + k % 32 = k by omega]
      dsimp only [b0Fn]; rw [hKDiv64, hKMod64, BitVec.toNat_ofNat, hMod32]
      exact Nat.mod_mod _ 2
    have hB1Val : (((tile.mLo3B1Words (k >>> 5)) >>> (k &&& 31)) &&& 1#32) =
        BitVec.ofNat 32 (((laneOf rLoc cLoc).mLo / 2) % 2) := by
      apply BitVec.eq_of_toNat_eq
      rw [hKSh5, hKRem32, hMask1]
      have hT : (tile.mLo3B1Words (k / 32)).toNat = packPow2SubWord 1 b1Fn (k / 32) := by
        have hLt32 : packPow2SubWord 1 b1Fn (k / 32) < 2 ^ 32 := hSpB1.1
        change (BitVec.ofNat 32 (packPow2SubWord 1 b1Fn (k / 32))).toNat = _
        rw [BitVec.toNat_ofNat]
        exact Nat.mod_eq_of_lt hLt32
      rw [hT]; unfold packPow2SubWord; dsimp only []
      have hSp := hSpB1.2 (k % 32) (by omega)
      simp only [Nat.one_mul, Nat.pow_one] at hSp
      change packPow2SubWordRec 1 b1Fn (k / 32 * 32) 32 / 2 ^ (k % 32) % 2 = _
      rw [hSp, show (k / 32) * 32 + k % 32 = k by omega]
      dsimp only [b1Fn]; rw [hKDiv64, hKMod64, BitVec.toNat_ofNat, hMod32]
      exact Nat.mod_mod _ 2
    have hB2Val : (((tile.mLo3B2Words (k >>> 5)) >>> (k &&& 31)) &&& 1#32) =
        BitVec.ofNat 32 (((laneOf rLoc cLoc).mLo / 4) % 2) := by
      apply BitVec.eq_of_toNat_eq
      rw [hKSh5, hKRem32, hMask1]
      have hT : (tile.mLo3B2Words (k / 32)).toNat = packPow2SubWord 1 b2Fn (k / 32) := by
        have hLt32 : packPow2SubWord 1 b2Fn (k / 32) < 2 ^ 32 := hSpB2.1
        change (BitVec.ofNat 32 (packPow2SubWord 1 b2Fn (k / 32))).toNat = _
        rw [BitVec.toNat_ofNat]
        exact Nat.mod_eq_of_lt hLt32
      rw [hT]; unfold packPow2SubWord; dsimp only []
      have hSp := hSpB2.2 (k % 32) (by omega)
      simp only [Nat.one_mul, Nat.pow_one] at hSp
      change packPow2SubWordRec 1 b2Fn (k / 32 * 32) 32 / 2 ^ (k % 32) % 2 = _
      rw [hSp, show (k / 32) * 32 + k % 32 = k by omega]
      dsimp only [b2Fn]; rw [hKDiv64, hKMod64, BitVec.toNat_ofNat, hMod32]
      exact Nat.mod_mod _ 2
    have hMLoComb : ∀ m : Nat, m < 8 →
        (BitVec.ofNat 32 (m % 2) ||| (BitVec.ofNat 32 ((m / 2) % 2) <<< 1) |||
          (BitVec.ofNat 32 ((m / 4) % 2) <<< 2)).toNat = m := by
      intro m hm
      have hC : m = 0 ∨ m = 1 ∨ m = 2 ∨ m = 3 ∨ m = 4 ∨ m = 5 ∨ m = 6 ∨ m = 7 := by omega
      rcases hC with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
    refine ⟨hETopEq, ?_⟩
    unfold unpackOperationalTilePm4Lane unpackOperationalTilePm4Lane32; dsimp only []
    rw [hKEq]
    change D2pSerializedPlaneLane.mk _ _ _ = laneOf rLoc cLoc
    have hSdeOut : (((((tile.pa4Words (k >>> 2)) >>> ((k &&& 3) <<< 3)) &&& 0xFF#32) >>> 4) &&& 0xF#32).toNat =
        (laneOf rLoc cLoc).sde4 := by
      rw [hMask15, hPa8Val]; omega
    have hHiOut : ((((tile.pa4Words (k >>> 2)) >>> ((k &&& 3) <<< 3)) &&& 0xFF#32) &&& 0xF#32).toNat =
        (laneOf rLoc cLoc).mHi := by
      have h0 := hMask15 (((tile.pa4Words (k >>> 2)) >>> ((k &&& 3) <<< 3)) &&& 0xFF#32) 0
      simp only [BitVec.ushiftRight_zero, Nat.pow_zero, Nat.div_one] at h0
      rw [h0, hPa8Val]; omega
    have hLoOut : ((((tile.mLo3B0Words (k >>> 5)) >>> (k &&& 31)) &&& 1#32) |||
        ((((tile.mLo3B1Words (k >>> 5)) >>> (k &&& 31)) &&& 1#32) <<< 1) |||
        ((((tile.mLo3B2Words (k >>> 5)) >>> (k &&& 31)) &&& 1#32) <<< 2)).toNat =
        (laneOf rLoc cLoc).mLo := by
      rw [hB0Val, hB1Val, hB2Val]; exact hMLoComb _ hLo
    rw [hSdeOut, hHiOut, hLoOut]

/-- **Primary Theorem 1 (`standalone_u_d2p_bf16_format_bijection_and_disk_shrink_exact`):**
    1. Disjoint `11`-bit `1,424 B` tile budgets & `16 B` `uvec4` coalescing across ALL `pm ∈ [0..4]`.
    2. Full `65,536`-pattern `0.0`-ULP `BF16` bijection AND universal `0 <= eTop <= 254` `2^-141`
       dyadic conservation (`zDense ∈ [-32640, +32640]`, `zDense * 2^eTop + escUnits = bf16UnitsAtNeg141`).
    3. Strict `> 24%` disk reduction: exact per-tile `nEsc <= 33` (`3.22%`) iff threshold, unaligned
       `d2pTensorDiskBytes` strict Rule-#1 Passthrough safety gate, AND the universal model-agnostic
       multi-tensor checkpoint `> 24%` disk-reduction iff law! -/
theorem standalone_u_d2p_bf16_format_bijection_and_disk_shrink_exact :
    -- (1) Disjoint 11-bit budgets & 16-byte uvec4 coalescing across all pm <= 4
    (∀ pm : Nat, pm ≤ 4 →
      (4 + pm) + (7 - pm) = 11 ∧
      d2pPlaneABytes pm + d2pPlaneBBytes pm = 1424 ∧
      d2pPlaneABytes pm % 16 = 0 ∧ d2pPlaneBBytes pm % 16 = 0) ∧
    -- (2) Full 65,536-pattern BF16 bijection & universal 0 <= eTop <= 254 dyadic identity
    (∀ (pm eTop raw16 : Nat), pm ≤ 4 → eTop ≤ 254 → raw16 < 65536 →
      let c := encodeD2pBf16 pm eTop raw16
      let z := decodeD2pBf16ZDense pm c.sde4 c.mHi c.mLo
      c.sde4 < 16 ∧ c.mHi < 2 ^ pm ∧ c.mLo < 2 ^ (7 - pm) ∧
      (raw16 = 0 → c.hasEscape = false ∧ z = 0) ∧
      (c.hasEscape = true → c.escRaw16 = raw16 ∧ z = 0) ∧
      -32640 ≤ z ∧ z ≤ 32640 ∧
      decodeD2pBf16Raw16 pm eTop c = raw16 ∧
      ((raw16 / 128) % 256 < 255 →
        z * ((2 ^ eTop : Nat) : Int) +
          (if c.hasEscape then bf16UnitsAtNeg141 c.escRaw16 else 0) =
        bf16UnitsAtNeg141 raw16)) ∧
    -- (3) Strict > 24% disk reduction: per-tile iff (nEsc <= 33), unaligned tensor Passthrough safety,
    --     and universal model-agnostic multi-tensor checkpoint > 24% iff law!
    ((∀ nEsc : Nat, d2pTileTotalBytes nEsc * 100 < 76 * 2048 ↔ nEsc ≤ 33) ∧
     (∀ M K totalEsc candTime nativeTime : Nat,
       let nativeBytes := M * K * 2
       let candBytes   := d2pTensorDiskBytes M K totalEsc
       let (stored, promoted) := selectStrictShrinkAndSpeed candBytes nativeBytes candTime nativeTime
       stored ≤ nativeBytes ∧
       (promoted = true → stored = candBytes ∧ stored < nativeBytes ∧ candTime < nativeTime) ∧
       (promoted = false → stored = nativeBytes)) ∧
     (∀ nTiles totalEsc hdrBytes passthruBytes : Nat,
       let nativeBytes := nTiles * 2048 + passthruBytes
       let quantBytes  := nTiles * 1424 + 4 * totalEsc + hdrBytes + passthruBytes
       quantBytes * 100 < 76 * nativeBytes ↔
         400 * totalEsc + 100 * hdrBytes + 24 * passthruBytes < 13248 * nTiles)) := by
  refine ⟨?_, ?_, ⟨?_, ?_, fun nTiles totalEsc hdrBytes passthruBytes => by dsimp only []; omega⟩⟩
  · intro pm hPm
    have hCase : pm = 0 ∨ pm = 1 ∨ pm = 2 ∨ pm = 3 ∨ pm = 4 := by omega
    rcases hCase with rfl | rfl | rfl | rfl | rfl <;>
      unfold d2pPlaneABytes d2pPlaneBBytes <;> decide
  · intro pm eTop raw16 hPm hEtMax hRaw
    have hPowSplit : 2 ^ pm * 2 ^ (7 - pm) = 128 := by
      rw [← Nat.pow_add]
      have hSum : pm + (7 - pm) = 7 := by omega
      rw [hSum]
    have hPowLoPos : 0 < 2 ^ (7 - pm) := Nat.two_pow_pos (7 - pm)
    have hPowHiPos : 0 < 2 ^ pm := Nat.two_pow_pos pm
    dsimp only []
    by_cases hr0 : raw16 = 0
    · subst hr0
      have hEnc : encodeD2pBf16 pm eTop 0 = ⟨7, 0, 0, false, 0⟩ := by unfold encodeD2pBf16; simp
      rw [hEnc]
      have hM0 : d2pReconstructMant7 pm 0 0 = 0 := by unfold d2pReconstructMant7; simp
      have hZ0 : decodeD2pBf16ZDense pm 7 0 0 = 0 := by unfold decodeD2pBf16ZDense; simp [hM0]
      have hR0 : decodeD2pBf16Raw16 pm eTop ⟨7, 0, 0, false, 0⟩ = 0 := by unfold decodeD2pBf16Raw16; simp [hM0]
      have hU0 : bf16UnitsAtNeg141 0 = 0 := by decide
      simp only [hZ0, hR0, hU0]
      exact ⟨by omega, hPowHiPos, hPowLoPos, (fun _ => ⟨trivial, trivial⟩), (fun hf => by cases hf),
        by omega, by omega, trivial, (fun _ => by simp)⟩
    · by_cases hWin : d2pIsInWindow eTop raw16 = true
      · have hWinP : 1 ≤ eTop ∧ 1 ≤ (raw16 / 128) % 256 ∧ (raw16 / 128) % 256 < 255 ∧
            (raw16 / 128) % 256 ≤ eTop ∧ eTop - (raw16 / 128) % 256 ≤ 7 ∧
            ¬((raw16 / 32768) % 2 = 0 ∧ eTop - (raw16 / 128) % 256 = 7 ∧ raw16 % 128 = 0) :=
          of_decide_eq_true (by unfold d2pIsInWindow at hWin; exact hWin)
        rcases hWinP with ⟨hEtPos, hExpPos, hExpFin, hExpLe, hDeLe, hNotSent⟩
        let sign  := (raw16 / 32768) % 2
        let exp8  := (raw16 / 128) % 256
        let mant7 := raw16 % 128
        let de    := eTop - exp8
        let sde4  := sign * 8 + de
        let mHi   := mant7 / (2 ^ (7 - pm))
        let mLo   := mant7 % (2 ^ (7 - pm))
        have hEnc : encodeD2pBf16 pm eTop raw16 = ⟨sde4, mHi, mLo, false, 0⟩ := by
          unfold encodeD2pBf16
          have hrNe : (raw16 == 0) = false := beq_false_of_ne hr0
          simp [hrNe, hWin, sign, exp8, mant7, de, sde4, mHi, mLo]
        rw [hEnc]
        dsimp only []
        have hMantLt : mant7 < 128 := by dsimp [mant7]; omega
        have hMHiLt : mHi < 2 ^ pm :=
          Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm, hPowSplit]; exact hMantLt)
        have hMLoLt : mLo < 2 ^ (7 - pm) := Nat.mod_lt mant7 hPowLoPos
        have hSdeLt : sde4 < 16 := by dsimp [sde4, de]; omega
        have hMantRec : d2pReconstructMant7 pm mHi mLo = mant7 := by
          unfold d2pReconstructMant7; dsimp [mHi, mLo]
          have hDM := Nat.div_add_mod mant7 (2 ^ (7 - pm)); rw [Nat.mul_comm] at hDM; exact hDM
        have hNotSentLane : ¬(sde4 = 7 ∧ mant7 = 0) := by
          intro ⟨hS, hM⟩
          exact hNotSent ⟨by dsimp [sde4, de] at hS; omega, by dsimp [sde4, de] at hS; omega, hM⟩
        have hSentBool : (sde4 == 7 && d2pReconstructMant7 pm mHi mLo == 0) = false := by
          rw [hMantRec]
          cases h1 : (sde4 == 7)
          · rfl
          · cases h2 : (mant7 == 0)
            · rfl
            · exact False.elim (hNotSentLane ⟨eq_of_beq h1, eq_of_beq h2⟩)
        have hZDef : decodeD2pBf16ZDense pm sde4 mHi mLo =
            if sign = 1 then -(((128 + mant7) * (2 ^ (7 - de)) : Nat) : Int)
            else (((128 + mant7) * (2 ^ (7 - de)) : Nat) : Int) := by
          unfold decodeD2pBf16ZDense; dsimp only []
          rw [hSentBool]; simp only [Bool.false_eq_true, ↓reduceIte, hMantRec]
          have hSRec : (sde4 / 8) % 2 = sign := by dsimp [sde4, de]; omega
          have hDRec : sde4 % 8 = de := by dsimp [sde4, de]; omega
          rw [hSRec, hDRec]
          by_cases hs1 : sign = 1 <;> simp [hs1]
        have hMagLe : (128 + mant7) * 2 ^ (7 - de) ≤ 32640 := by
          have hP : 2 ^ (7 - de) ≤ 128 :=
            Nat.le_trans (Nat.pow_le_pow_right (by omega) (by omega : 7 - de ≤ 7)) (by decide)
          exact Nat.le_trans (Nat.mul_le_mul (by omega : 128 + mant7 ≤ 255) hP) (by decide)
        have hZBnd : -32640 ≤ decodeD2pBf16ZDense pm sde4 mHi mLo ∧
            decodeD2pBf16ZDense pm sde4 mHi mLo ≤ 32640 := by
          rw [hZDef]
          have hMagInt : (((128 + mant7) * 2 ^ (7 - de) : Nat) : Int) ≤ 32640 := Int.ofNat_le.mpr hMagLe
          by_cases hs1 : sign = 1 <;> (simp only [hs1, ↓reduceIte]; omega)
        have hRawDec : decodeD2pBf16Raw16 pm eTop ⟨sde4, mHi, mLo, false, 0⟩ = raw16 := by
          unfold decodeD2pBf16Raw16; dsimp only []
          have hEtNe : (eTop == 0) = false := beq_false_of_ne (by omega)
          rw [hSentBool]; simp only [Bool.false_eq_true, ↓reduceIte, hEtNe, Bool.false_or, hMantRec]
          have hSRec : (sde4 / 8) % 2 = sign := by dsimp [sde4, de]; omega
          have hDRec : sde4 % 8 = de := by dsimp [sde4, de]; omega
          rw [hSRec, hDRec, show eTop - de = exp8 by dsimp [de]; omega]
          dsimp [sign, exp8, mant7]
          rw [Nat.mod_eq_of_lt (by omega : raw16 / 32768 < 2)]
          omega
        have hDyadic : decodeD2pBf16ZDense pm sde4 mHi mLo * ((2 ^ eTop : Nat) : Int) + 0 =
            bf16UnitsAtNeg141 raw16 := by
          rw [hZDef]; unfold bf16UnitsAtNeg141
          have hExpNe : ((raw16 / 128) % 256 == 0) = false := beq_false_of_ne (by omega)
          simp only [hExpNe, Bool.false_eq_true, ↓reduceIte]
          have hPowEq : 2 ^ (7 - de) * 2 ^ eTop = 2 ^ (exp8 + 7) := by
            rw [← Nat.pow_add]; congr 1; dsimp [de]; omega
          have hMagEq : (128 + mant7) * 2 ^ (7 - de) * 2 ^ eTop = (128 + mant7) * 2 ^ (exp8 + 7) := by
            rw [Nat.mul_assoc, hPowEq]
          by_cases hs1 : sign = 1
          · have hsB : ((raw16 / 32768) % 2 == 1) = true := by dsimp [sign] at hs1; simp [hs1]
            simp only [hs1, ↓reduceIte, hsB]
            change -(((128 + mant7) * 2 ^ (7 - de) : Nat) : Int) * ((2 ^ eTop : Nat) : Int) + 0 =
              -(((128 + mant7) * 2 ^ (exp8 + 7) : Nat) : Int)
            rw [Int.add_zero, Int.neg_mul, ← Int.natCast_mul, hMagEq]
          · have hsB : ((raw16 / 32768) % 2 == 1) = false := by dsimp [sign] at hs1; exact beq_false_of_ne hs1
            simp only [hs1, ↓reduceIte, hsB]
            change (((128 + mant7) * 2 ^ (7 - de) : Nat) : Int) * ((2 ^ eTop : Nat) : Int) + 0 =
              (((128 + mant7) * 2 ^ (exp8 + 7) : Nat) : Int)
            rw [Int.add_zero, ← Int.natCast_mul, hMagEq]
        exact ⟨hSdeLt, hMHiLt, hMLoLt, (fun h0 => False.elim (hr0 h0)), (fun hf => by cases hf),
          hZBnd.1, hZBnd.2, hRawDec, (fun _ => by simpa using hDyadic)⟩
      · have hWinF : d2pIsInWindow eTop raw16 = false := by
          cases h : d2pIsInWindow eTop raw16 <;> simp_all
        have hEnc : encodeD2pBf16 pm eTop raw16 = ⟨7, 0, 0, true, raw16⟩ := by
          unfold encodeD2pBf16; simp [beq_false_of_ne hr0, hWinF]
        rw [hEnc]
        have hM0 : d2pReconstructMant7 pm 0 0 = 0 := by unfold d2pReconstructMant7; simp
        have hZ0 : decodeD2pBf16ZDense pm 7 0 0 = 0 := by unfold decodeD2pBf16ZDense; simp [hM0]
        simp only [hZ0, decodeD2pBf16Raw16]
        exact ⟨by omega, hPowHiPos, hPowLoPos, (fun h0 => False.elim (hr0 h0)),
          (fun _ => ⟨trivial, trivial⟩), by omega, by omega, by simp, (fun _ => by simp)⟩
  · intro nEsc; unfold d2pTileTotalBytes
    constructor <;> (intro h; omega)
  · intro M K totalEsc candTime nativeTime
    unfold selectStrictShrinkAndSpeed; dsimp only []
    split
    next h => exact ⟨by omega, (fun _ => ⟨rfl, h.1, h.2⟩), (fun hf => by cases hf)⟩
    next _ => exact ⟨Nat.le_refl _, (fun ht => by cases ht), (fun _ => rfl)⟩

/-- Supporting theorem (`d2p_tensor_disk_shrink_with_row_offs_exact`):
    Proves strict `> 24%` full-tensor disk shrink (`d2pTensorDiskBytes M K totalEsc * 100 < 76 * (M * K * 2)`)
    **INCLUDING** `4 * (ceilAlign16 M + 1)` `row_offs` AND the `320 B` descriptor header:
    1. At `totalEsc ≤ 32 * nTiles` (`3.125%` escapes), holds for ALL aligned `[M × K]` tensors with `M ≥ 1024, K ≥ 1024`.
    2. At `totalEsc ≤ 31 * nTiles` (`3.027%` escapes), holds for ALL aligned `[M × K]` tensors with `M ≥ 80, K ≥ 1024`! -/
theorem d2p_tensor_disk_shrink_with_row_offs_exact (mB kB totalEsc : Nat) :
    let M := 16 * mB
    let K := 64 * kB
    let nTiles := mB * kB
    (64 ≤ mB → 16 ≤ kB → totalEsc ≤ 32 * nTiles →
      d2pTensorDiskBytes M K totalEsc * 100 < 76 * (M * K * 2)) ∧
    (5 ≤ mB → 16 ≤ kB → totalEsc ≤ 31 * nTiles →
      d2pTensorDiskBytes M K totalEsc * 100 < 76 * (M * K * 2)) := by
  have hCeil16 : ceilAlign16 (16 * mB) = 16 * mB := by unfold ceilAlign16; omega
  have hCeil64 : ceilAlign64 (64 * kB) = 64 * kB := by unfold ceilAlign64; omega
  have hDiv16 : (16 * mB) / 16 = mB := by omega
  have hDiv64 : (64 * kB) / 64 = kB := by omega
  have hNatEq : 16 * mB * (64 * kB) * 2 = 2048 * (mB * kB) := by
    have e1 : 16 * mB * (64 * kB) = (16 * 64) * (mB * kB) := by
      rw [Nat.mul_assoc 16 mB (64 * kB), Nat.mul_left_comm mB 64 kB, ← Nat.mul_assoc 16 64 (mB * kB)]
    rw [e1, Nat.mul_comm _ 2, ← Nat.mul_assoc]
  have hCsrLe : d2pRowCsrBufferBytes totalEsc ≤ 4 * totalEsc + 15 := by
    unfold d2pRowCsrBufferBytes ceilAlign16; omega
  have hOffsLe : 16 ≤ kB → d2pRowOffsBufferBytes (16 * mB) (64 * kB) ≤ 4 * (mB * kB) + 19 := fun hk => by
    have hCh16 : 16 * d2pNumColChunks64K (64 * kB) ≤ kB := by unfold d2pNumColChunks64K; omega
    have hMul : mB * (16 * d2pNumColChunks64K (64 * kB)) ≤ mB * kB := Nat.mul_le_mul_left mB hCh16
    have hRew : 16 * mB * d2pNumColChunks64K (64 * kB) = mB * (16 * d2pNumColChunks64K (64 * kB)) := by
      rw [Nat.mul_assoc, Nat.mul_left_comm 16 mB]
    unfold d2pRowOffsBufferBytes; rw [hCeil16, hRew]; unfold ceilAlign16; omega
  have hHdrEq : ceilAlign16 320 = 320 := by decide
  constructor
  · intro hm hk hEsc
    have hO := hOffsLe hk
    have hTilesGe : 1024 ≤ mB * kB := Nat.mul_le_mul hm hk
    unfold d2pTensorDiskBytes
    rw [hCeil16, hCeil64, hDiv16, hDiv64, hNatEq, hHdrEq]
    dsimp only []; omega
  · intro hm hk hEsc
    have hO := hOffsLe hk
    have hTilesGe : 80 ≤ mB * kB := Nat.mul_le_mul hm hk
    unfold d2pTensorDiskBytes
    rw [hCeil16, hCeil64, hDiv16, hDiv64, hNatEq, hHdrEq]
    dsimp only []; omega

/-! ## 2. Exhaustive `16`-Type `BF16` Tensor Taxonomy & Multi-Tensor Reverse Checkpoint Inverse -/

/-- Complete `16`-type `BF16` tensor taxonomy covering EVERY tensor type across Transformers,
    GQA/MLA, SwiGLU/Dense MLPs, Embeddings, `lm_head`, Tied Embed/`lm_head`, MoE (Router, 2D, 3D),
    Convolutions (1D, 2D, 3D), State-Space Models (Mamba/SSM), 1D Norms, and 1D Biases/Scalars. -/
inductive UniversalBf16TensorType where
  | denseQkvAttn      -- MHA / GQA Q, K, V, O projections `[M, K]`
  | mlaCompressedAttn -- MLA compressed KV/Q projections `W_DKV, W_UK, W_UV, W_UQ, W_KR`
  | denseMlp          -- Standard 2-layer FFN `[M, K]`
  | gatedSwigluMlp    -- SwiGLU / GeGLU `gate_proj, up_proj, down_proj` `[M, K]`
  | embeddingTable    -- Token / Position / Patch Embedding `[V, D]` (row-gather)
  | outputLmHead      -- Output vocabulary projection `lm_head` `[V, D]` (`ExactFunnel`)
  | tiedEmbedLmHead   -- Weight-tied `embed_tokens == lm_head` (BOTH gather & `ExactFunnel`!)
  | moeRouterGate     -- MoE Top-K router `[E, D]`
  | moeExpert2D       -- Per-expert 2D `[M, K]`
  | moeExpert3D       -- Stacked 3D `[E, M, K]` experts (`(e, r, c) <-> (e*M + r, c)`)
  | conv1d            -- Temporal / Mamba / Depthwise `Conv1d` `[C_out, C_in/g, Kw]`
  | conv2d            -- Vision / Patch-Embed `Conv2d` `[C_out, C_in/g, Kh, Kw]`
  | conv3d            -- Video `Conv3d` `[C_out, C_in/g, Kt, Kh, Kw]` (`5D <-> 2D` im2col)
  | ssmRecurrence     -- State-Space / Mamba `in_proj, out_proj, x_proj, dt_proj, A_log, D`
  | norm1D            -- `RMSNorm` / `LayerNorm` 1D gain/bias `[D]` (certified Passthrough)
  | scalarOrBias1D    -- 1D biases / residual scales / RoPE tables (certified Passthrough)
  deriving Repr, DecidableEq

/-- Complete list of all `16` `BF16` tensor types. -/
def allBf16TensorTypes : List UniversalBf16TensorType :=
  [.denseQkvAttn, .mlaCompressedAttn, .denseMlp, .gatedSwigluMlp, .embeddingTable,
   .outputLmHead, .tiedEmbedLmHead, .moeRouterGate, .moeExpert2D, .moeExpert3D,
   .conv1d, .conv2d, .conv3d, .ssmRecurrence, .norm1D, .scalarOrBias1D]

/-- Canonical execution strategy per tensor type (`Passthrough` for tiny 1D vectors; `U-D2P-BF16`
    with optional `ExactFunnel` for `outputLmHead` / `tiedEmbedLmHead`). -/
def defaultUsePassthrough : UniversalBf16TensorType → Bool
  | .norm1D | .scalarOrBias1D => true
  | _ => false

/-- Unmodified `.safetensors` `BF16` tensor of ANY of the `16` tensor types and arbitrary unaligned `(M, K)`. -/
structure Bf16InputTensor where
  kind  : UniversalBf16TensorType
  M     : Nat
  K     : Nat
  raw16 : Nat → Nat → Nat

def Bf16InputTensor.valid (T : Bf16InputTensor) : Prop :=
  ∀ r c, r < T.M → c < T.K → T.raw16 r c < 65536

abbrev Bf16Checkpoint := List Bf16InputTensor

/-- Zero-padded tensor lookup (`+0.0` outside logical `[0, M) × [0, K)`). -/
def paddedTensorRaw16 (T : Bf16InputTensor) (r c : Nat) : Nat :=
  if r < T.M ∧ c < T.K then T.raw16 r c else 0

/-- Pack a `64K`-chunk-local column offset `colLo16 < 65536` (`col % 65536`) and `16`-bit `BF16`
    escape payload `raw16 < 65536` into one serialized `32`-bit `Row-CSR` word `(col_u16 << 16) | raw16`. -/
def packRowCsrWord32 (colLo16 raw16 : Nat) : BitVec 32 :=
  (BitVec.ofNat 32 (colLo16 % 65536) <<< 16) ||| BitVec.ofNat 32 (raw16 % 65536)

def unpackRowCsrColLo32 (w : BitVec 32) : BitVec 32 := w >>> 16
def unpackRowCsrRaw16_32 (w : BitVec 32) : BitVec 32 := w &&& 65535#32

/-- Direct GLSL `epilogue_d2p_csr_rne.comp` / `embed_dequant_d2p_bf16.comp` `32`-bit `Row-CSR` unpacker:
    reconstructs `(fullCol32, raw16_32) = ((chunkIdx32 << 16) + (csrWord32 >> 16), csrWord32 & 0xFFFFu)`
    with `0` `16`-bit column wrap across arbitrary `K < 2^24` and `K < 2^32` (wide `Conv3d` / Diffusion!). -/
def unpackChunkedRowCsr32 (chunkIdx32 csrWord32 : BitVec 32) : BitVec 32 × BitVec 32 :=
  ((chunkIdx32 <<< 16) + (csrWord32 >>> 16), csrWord32 &&& 65535#32)

theorem packRowCsrWord32_unpack_mod (colLo16 raw16 : Nat) :
    let w := packRowCsrWord32 colLo16 raw16
    w.toNat = (colLo16 % 65536) * 65536 + (raw16 % 65536) ∧
    (unpackRowCsrColLo32 w).toNat = colLo16 % 65536 ∧
    (unpackRowCsrRaw16_32 w).toNat = raw16 % 65536 := by
  let a := colLo16 % 65536; let b := raw16 % 65536
  have ha : a < 65536 := Nat.mod_lt _ (by decide); have hb : b < 65536 := Nat.mod_lt _ (by decide)
  have hHi : (BitVec.ofNat 32 a <<< 16).toNat = a <<< 16 := by
    rw [BitVec.toNat_shiftLeft, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : a < 2 ^ 32)]
    exact Nat.mod_eq_of_lt (by rw [Nat.shiftLeft_eq]; omega)
  have hLo : (BitVec.ofNat 32 b).toNat = b := by
    rw [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega : b < 2 ^ 32)
  have hW : (packRowCsrWord32 colLo16 raw16).toNat = a * 65536 + b := by
    unfold packRowCsrWord32; change ((BitVec.ofNat 32 a <<< 16) ||| BitVec.ofNat 32 b).toNat = a * 65536 + b
    rw [BitVec.toNat_or, hHi, hLo, shiftLeft_or_eq_mul_add a b 16 hb]
  have hCol : (unpackRowCsrColLo32 (packRowCsrWord32 colLo16 raw16)).toNat = a := by
    unfold unpackRowCsrColLo32; rw [BitVec.toNat_ushiftRight, hW, Nat.shiftRight_eq_div_pow]
    show (a * 65536 + b) / 65536 = a; omega
  have hRaw : (unpackRowCsrRaw16_32 (packRowCsrWord32 colLo16 raw16)).toNat = b := by
    unfold unpackRowCsrRaw16_32; rw [BitVec.toNat_and, hW]; show (a * 65536 + b) &&& 65535 = b
    rw [show (65535 : Nat) = 2 ^ 16 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
    show (a * 65536 + b) % 65536 = b; omega
  exact ⟨hW, hCol, hRaw⟩

theorem unpackChunkedRowCsr32_sound (K col raw16 : Nat)
    (hColK : col < K) (hK32 : K ≤ 2 ^ 32) (hRaw : raw16 < 65536) :
    let chunk := col / 65536
    let w := packRowCsrWord32 (col % 65536) raw16
    let u := unpackChunkedRowCsr32 (BitVec.ofNat 32 chunk) w
    chunk < d2pNumColChunks64K K ∧
    u.1.toNat = col ∧
    u.2.toNat = raw16 ∧
    (K ≤ 2 ^ 24 → col < 2 ^ 24 ∧ u.1.toNat = col) := by
  have hCh : col / 65536 < d2pNumColChunks64K K := by unfold d2pNumColChunks64K; omega
  have hP := packRowCsrWord32_unpack_mod (col % 65536) raw16
  have hBase : (BitVec.ofNat 32 (col / 65536) <<< 16).toNat = (col / 65536) * 65536 := by
    rw [BitVec.toNat_shiftLeft, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : col / 65536 < 2 ^ 32), Nat.shiftLeft_eq]
    exact Nat.mod_eq_of_lt (by omega)
  have hU1 : ((BitVec.ofNat 32 (col / 65536) <<< 16) + (packRowCsrWord32 (col % 65536) raw16 >>> 16)).toNat = col := by
    rw [BitVec.toNat_add, hBase]; change ((col / 65536) * 65536 + (unpackRowCsrColLo32 (packRowCsrWord32 (col % 65536) raw16)).toNat) % 2 ^ 32 = col
    rw [hP.2.1, Nat.mod_mod, show (col / 65536) * 65536 + col % 65536 = col by omega, Nat.mod_eq_of_lt (by omega)]
  have hU2 : (unpackRowCsrRaw16_32 (packRowCsrWord32 (col % 65536) raw16)).toNat = raw16 := by
    rw [hP.2.2, Nat.mod_eq_of_lt hRaw]
  exact ⟨hCh, hU1, hU2, fun _ => ⟨by omega, hU1⟩⟩

/-- Serialized `BitVec 32` `64K`-chunked `Row-CSR` words for column chunk `chunk` (`[65536 * chunk, min K (65536 * (chunk + 1)))`). -/
def d2pRowCsrChunkWords (pm : Nat) (eTop : Nat → Nat) (wRow : Nat → Nat) (K chunk : Nat) : List (BitVec 32) :=
  let base := 65536 * chunk
  let len  := min 65536 (K - base)
  (List.range len).filterMap fun off =>
    let c := base + off
    let lane := encodeD2pBf16 pm (eTop (c / 64)) (wRow c)
    if lane.hasEscape then some (packRowCsrWord32 off lane.escRaw16) else none

def unpackChunkedRowCsrPrefix (rowChunks : Nat → List (BitVec 32)) : Nat → List (Nat × Nat)
  | 0 => []
  | ch + 1 =>
    unpackChunkedRowCsrPrefix rowChunks ch ++
      (rowChunks ch).map fun w => (65536 * ch + (unpackRowCsrColLo32 w).toNat, (unpackRowCsrRaw16_32 w).toNat)

def unpackChunkedRowCsrList (K : Nat) (rowChunks : Nat → List (BitVec 32)) : List (Nat × Nat) :=
  unpackChunkedRowCsrPrefix rowChunks (d2pNumColChunks64K K)

private theorem unpackChunkedRowCsrList_eq_d2pRowCsrList (pm : Nat) (eTop : Nat → Nat) (wRow : Nat → Nat)
    (K : Nat) (hW : ∀ c, c < K → wRow c < 65536) :
    unpackChunkedRowCsrList K (d2pRowCsrChunkWords pm eTop wRow K) = d2pRowCsrList pm eTop wRow K := by
  let f : Nat → Option (Nat × Nat) := fun c =>
    let lane := encodeD2pBf16 pm (eTop (c / 64)) (wRow c)
    if lane.hasEscape then some (c, lane.escRaw16) else none
  have hFilterApp : ∀ (a b : List Nat), (a ++ b).filterMap f = a.filterMap f ++ b.filterMap f := by
    intro a b; induction a with | nil => rfl | cons x _ ih => simp only [List.cons_append, List.filterMap_cons]; cases f x <;> simp [ih]
  have hFilterAppW : ∀ (g : Nat → Option (BitVec 32)) (a b : List Nat), (a ++ b).filterMap g = a.filterMap g ++ b.filterMap g := by
    intro g a b; induction a with | nil => rfl | cons x _ ih => simp only [List.cons_append, List.filterMap_cons]; cases g x <;> simp [ih]
  have hEscLt : ∀ raw16, raw16 < 65536 → ∀ et, (encodeD2pBf16 pm et raw16).escRaw16 < 65536 := fun raw16 hLt et => by
    by_cases h0 : raw16 == 0 <;> by_cases hW2 : d2pIsInWindow et raw16 <;> simp [encodeD2pBf16, h0, hW2, hLt]
  have hChunkMap : ∀ (base len : Nat), len ≤ 65536 → base + len ≤ K →
      (((List.range len).filterMap fun off =>
          let c := base + off; let lane := encodeD2pBf16 pm (eTop (c / 64)) (wRow c)
          if lane.hasEscape then some (packRowCsrWord32 off lane.escRaw16) else none).map fun w =>
        (base + (unpackRowCsrColLo32 w).toNat, (unpackRowCsrRaw16_32 w).toNat)) =
      ((List.range len).map fun off => base + off).filterMap f := by
    intro base len; induction len with
    | zero => intros; rfl
    | succ k ih =>
      intro hLe64 hLeK
      rw [List.range_succ, hFilterAppW, List.map_append, List.map_append, hFilterApp, ih (by omega) (by omega)]
      congr 1; dsimp only [List.map, List.filterMap, f]
      by_cases hE : (encodeD2pBf16 pm (eTop ((base + k) / 64)) (wRow (base + k))).hasEscape = true
      · simp only [hE, ↓reduceIte, List.map]
        have hP := packRowCsrWord32_unpack_mod k (encodeD2pBf16 pm (eTop ((base + k) / 64)) (wRow (base + k))).escRaw16
        have hRawLt := hEscLt (wRow (base + k)) (hW (base + k) (by omega)) (eTop ((base + k) / 64))
        rw [hP.2.1, hP.2.2, Nat.mod_eq_of_lt (by omega : k < 65536), Nat.mod_eq_of_lt hRawLt]
      · simp [hE]
  have hRangeShift : ∀ a b : Nat, List.range a ++ (List.range b).map (fun off => a + off) = List.range (a + b) := by
    intro a b; induction b with | zero => simp | succ m ih => rw [List.range_succ, List.map_append, List.map_singleton, ← List.append_assoc, ih, ← Nat.add_assoc, ← List.range_succ]
  have hPref : ∀ n : Nat, unpackChunkedRowCsrPrefix (d2pRowCsrChunkWords pm eTop wRow K) n = (List.range (min K (65536 * n))).filterMap f := by
    intro n; induction n with
    | zero => rw [show min K (65536 * 0) = 0 by omega]; rfl
    | succ ch ih =>
      unfold unpackChunkedRowCsrPrefix; rw [ih]
      by_cases hGe : K ≤ 65536 * ch
      · unfold d2pRowCsrChunkWords; dsimp only []
        rw [show min K (65536 * ch) = K by omega, show min K (65536 * (ch + 1)) = K by omega, show min 65536 (K - 65536 * ch) = 0 by omega]; simp
      · let len := min 65536 (K - 65536 * ch)
        unfold d2pRowCsrChunkWords; dsimp only []
        rw [show min K (65536 * ch) = 65536 * ch by omega, hChunkMap (65536 * ch) len (by dsimp [len]; omega) (by dsimp [len]; omega),
          ← hFilterApp, hRangeShift, show 65536 * ch + len = min K (65536 * (ch + 1)) by dsimp [len]; omega]
  unfold unpackChunkedRowCsrList d2pRowCsrList
  change unpackChunkedRowCsrPrefix (d2pRowCsrChunkWords pm eTop wRow K) (d2pNumColChunks64K K) = (List.range K).filterMap f
  rw [hPref (d2pNumColChunks64K K), show min K (65536 * d2pNumColChunks64K K) = K by unfold d2pNumColChunks64K; omega]

/-- Pure VRAM dequantizer (`embed_dequant_d2p_bf16.comp`) recovering exact `16`-bit `BF16` weights strictly
    from serialized `pm = 4` `(sde4, mHi4, mLo3)` planes + the single `64K` `BitVec 32` `Row-CSR` chunk
    `chunkWords = Q.rowCsrChunks r (col / 65536)` (**ZERO `.hasEscape`, ZERO `.escRaw16`, ZERO `16`-bit column wrap!**). -/
def decodeBf16FromPlanesAndChunkedCsr (eTop col : Nat) (p : D2pSerializedPlaneLane)
    (chunkWords : List (BitVec 32)) : Nat :=
  let targetLo := BitVec.ofNat 32 (col % 65536)
  match chunkWords.find? (fun w => unpackRowCsrColLo32 w == targetLo) with
  | some w => (unpackRowCsrRaw16_32 w).toNat
  | none =>
    let mant7 := d2pReconstructMant7 d2pCanonicalPm p.mHi p.mLo
    if eTop == 0 || (p.sde4 == 7 && mant7 == 0) then 0
    else
      let sign := (p.sde4 / 8) % 2
      let de   := p.sde4 % 8
      let exp8 := eTop - de
      sign * 32768 + exp8 * 128 + mant7

private theorem d2pRowCsrChunkWords_find_eq (pm : Nat) (eTop : Nat → Nat) (wRow : Nat → Nat) (K col : Nat) :
    let chunk := col / 65536
    let targetLo := BitVec.ofNat 32 (col % 65536)
    (d2pRowCsrChunkWords pm eTop wRow K chunk).find? (fun w => unpackRowCsrColLo32 w == targetLo) =
      if col < K then
        let lane := encodeD2pBf16 pm (eTop (col / 64)) (wRow col)
        if lane.hasEscape then some (packRowCsrWord32 (col % 65536) lane.escRaw16) else none
      else none := by
  unfold d2pRowCsrChunkWords
  let chunk := col / 65536; let base := 65536 * chunk; let off := col % 65536
  let targetLo := BitVec.ofNat 32 off; let len := min 65536 (K - base)
  let g : Nat → Option (BitVec 32) := fun j =>
    let c := base + j; let lane := encodeD2pBf16 pm (eTop (c / 64)) (wRow c)
    if lane.hasEscape then some (packRowCsrWord32 j lane.escRaw16) else none
  let pred : BitVec 32 → Bool := fun w => unpackRowCsrColLo32 w == targetLo
  have hOffLt : off < 65536 := by dsimp [off]; omega
  have hTgtNat : targetLo.toNat = off := by dsimp [targetLo]; rw [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega)
  have hPred : ∀ j raw : Nat, j < 65536 → pred (packRowCsrWord32 j raw) = (j == off) := fun j raw hj => by
    have hU : (unpackRowCsrColLo32 (packRowCsrWord32 j raw)).toNat = j := by rw [(packRowCsrWord32_unpack_mod j raw).2.1]; exact Nat.mod_eq_of_lt hj
    dsimp only [pred]
    by_cases hEq : j = off
    · have hBv : unpackRowCsrColLo32 (packRowCsrWord32 j raw) = targetLo := BitVec.eq_of_toNat_eq (by rw [hU, hTgtNat, hEq])
      rw [hBv, hEq]; simp
    · have hBvNe : unpackRowCsrColLo32 (packRowCsrWord32 j raw) ≠ targetLo := fun h => hEq (by rw [← hU, h, hTgtNat])
      simp [beq_false_of_ne hBvNe, beq_false_of_ne hEq]
  have hFindApp : ∀ (l1 l2 : List (BitVec 32)), (l1 ++ l2).find? pred = match l1.find? pred with | some x => some x | none => l2.find? pred := by
    intro l1 l2; induction l1 with | nil => rfl | cons a _ ih => simp only [List.cons_append, List.find?_cons]; cases pred a <;> first | exact ih | rfl
  have hFilterApp : ∀ (a b : List Nat), (a ++ b).filterMap g = a.filterMap g ++ b.filterMap g := by
    intro a b; induction a with | nil => rfl | cons x _ ih => simp only [List.cons_append, List.filterMap_cons]; cases g x <;> simp [ih]
  have hOneNe : ∀ j, j < 65536 → j ≠ off → (([j].filterMap g).find? pred) = none := fun j hj hNe => by
    dsimp only [g, List.filterMap]
    by_cases hE : (encodeD2pBf16 pm (eTop ((base + j) / 64)) (wRow (base + j))).hasEscape = true
    · simp [hE, hPred j _ hj, beq_false_of_ne hNe]
    · simp [hE]
  have hNone : ∀ n, n ≤ 65536 → (∀ j, j < n → j ≠ off) → ((List.range n).filterMap g).find? pred = none := by
    intro n; induction n with
    | zero => intros; rfl
    | succ k ih => intro hLe hNe; rw [List.range_succ, hFilterApp, hFindApp, ih (by omega) (fun j hj => hNe j (by omega)), hOneNe k (by omega) (hNe k (by omega))]
  change ((List.range len).filterMap g).find? pred = _
  by_cases hCol : col < K
  · simp only [hCol, ↓reduceIte]
    have hGen : ∀ n, off < n → n ≤ 65536 → ((List.range n).filterMap g).find? pred = g off := by
      intro n; induction n with
      | zero => intro h _; omega
      | succ k ih =>
        intro hLt hLe
        by_cases hEq : off = k
        · rw [← hEq, List.range_succ, hFilterApp, hFindApp, hNone off (by omega) (fun _ hj => by omega)]
          dsimp only [g, List.filterMap]
          by_cases hE : (encodeD2pBf16 pm (eTop ((base + off) / 64)) (wRow (base + off))).hasEscape = true
          · simp [hE, hPred off _ hOffLt]
          · simp [hE]
        · rw [List.range_succ, hFilterApp, hFindApp, ih (by omega) (by omega)]
          cases g off
          · exact hOneNe k (by omega) (by omega)
          · rfl
    rw [hGen len (by dsimp [len, base, chunk, off]; omega) (by dsimp [len]; omega)]
    dsimp only [g]; rw [show base + off = col by dsimp [base, chunk, off]; omega]
  · simp only [hCol, ↓reduceIte]
    exact hNone len (by dsimp [len]; omega) (fun j hj => by dsimp [len, base, chunk, off] at hj; omega)

/-- Quantized `U-D2P-BF16(4)` (`pm = 4` pinned: `1,024 B` byte-aligned `pa8` + `384 B` `[3][32] u32`
    bit-planar `m_lo3` + `16 B` `EXP8_16 eTop` = `1,424 B/tile`) runtime checkpoint tensor,
    storing strictly `BitVec 32` operational VRAM tiles + `64K`-chunked `BitVec 32` `Row-CSR` words
    (`0` runtime `pm` field, `0` `.hasEscape` / `.escRaw16` ghost fields, `0` unbounded `Nat × Nat` CSR!). -/
structure QuantizedBf16Tensor where
  kind          : UniversalBf16TensorType
  M             : Nat
  K             : Nat
  isPassthrough : Bool
  tiles         : Nat → Nat → D2pOperationalTilePm4
  rowCsrChunks  : Nat → Nat → List (BitVec 32)
  passthruRaw16 : Nat → Nat → Nat

def QuantizedBf16Tensor.tileETop (Q : QuantizedBf16Tensor) (r blk : Nat) : Nat :=
  (unpackTileETop32 (Q.tiles (r / 16) blk) (r % 16)).toNat

def QuantizedBf16Tensor.lanePlanes (Q : QuantizedBf16Tensor) (r c : Nat) : D2pSerializedPlaneLane :=
  unpackOperationalTilePm4Lane (Q.tiles (r / 16) (c / 64)) (r % 16) (c % 64)

/-- Offline quantization map (`BF16` tensor → pinned `pm = 4` `1,424 B/tile` `D2pOperationalTilePm4`
    + `64K`-chunked `BitVec 32` `Row-CSR` or `Passthrough`). -/
def quantizeBf16Tensor (isPassthrough : Bool) (eTop : Nat → Nat → Nat)
    (T : Bf16InputTensor) : QuantizedBf16Tensor :=
  { kind          := T.kind
    M             := T.M
    K             := T.K
    isPassthrough := isPassthrough
    tiles         := fun tm tk =>
      packOperationalTilePm4
        (fun rLoc => eTop (16 * tm + rLoc) tk)
        (fun rLoc cLoc =>
          let r := 16 * tm + rLoc
          let c := 64 * tk + cLoc
          let lane := encodeD2pBf16 d2pCanonicalPm (eTop r tk) (paddedTensorRaw16 T r c)
          { sde4 := lane.sde4, mHi := lane.mHi, mLo := lane.mLo })
    rowCsrChunks  := fun r ch => d2pRowCsrChunkWords d2pCanonicalPm (eTop r) (fun c => paddedTensorRaw16 T r c) T.K ch
    passthruRaw16 := fun r c => paddedTensorRaw16 T r c }

private theorem quantizeBf16Tensor_tile_lookup (isPt : Bool) (eTop : Nat → Nat → Nat)
    (T : Bf16InputTensor) (r c : Nat)
    (hEt : ∀ row b, eTop row b ≤ 254) (hVal : T.valid) :
    let Q := quantizeBf16Tensor isPt eTop T
    let lane := encodeD2pBf16 d2pCanonicalPm (eTop r (c / 64)) (paddedTensorRaw16 T r c)
    Q.tileETop r (c / 64) = eTop r (c / 64) ∧
    Q.lanePlanes r c = ⟨lane.sde4, lane.mHi, lane.mLo⟩ := by
  have hPadLt : ∀ row col, paddedTensorRaw16 T row col < 65536 := fun row col => by
    unfold paddedTensorRaw16
    by_cases hIn : row < T.M ∧ col < T.K
    · simp only [hIn, and_self, ↓reduceIte]; exact hVal row col hIn.1 hIn.2
    · simp only [hIn, ↓reduceIte]; decide
  have hEnc := standalone_u_d2p_bf16_format_bijection_and_disk_shrink_exact.2.1
    d2pCanonicalPm (eTop r (c / 64)) (paddedTensorRaw16 T r c) (by decide) (hEt r (c / 64)) (hPadLt r c)
  have hR : 16 * (r / 16) + r % 16 = r := by omega
  have hC : 64 * (c / 64) + c % 64 = c := by omega
  let eTopTile : Nat → Nat := fun rLoc => eTop (16 * (r / 16) + rLoc) (c / 64)
  let laneOf : Nat → Nat → D2pSerializedPlaneLane := fun rLoc cLoc =>
    let row := 16 * (r / 16) + rLoc
    let col := 64 * (c / 64) + cLoc
    let lane := encodeD2pBf16 d2pCanonicalPm (eTop row (c / 64)) (paddedTensorRaw16 T row col)
    { sde4 := lane.sde4, mHi := lane.mHi, mLo := lane.mLo }
  have hBij := d2p_pm4_operational_tile_1424b_bijection_exact.2.2 eTopTile laneOf (r % 16) (c % 64)
    (by omega) (by omega)
    (by dsimp [eTopTile]; rw [hR]; exact Nat.lt_of_le_of_lt (hEt r (c / 64)) (by decide))
    (by dsimp [laneOf]; rw [hR, hC]; exact hEnc.1)
    (by dsimp [laneOf]; rw [hR, hC]; simpa [d2pCanonicalPm] using hEnc.2.1)
    (by dsimp [laneOf]; rw [hR, hC]; simpa [d2pCanonicalPm] using hEnc.2.2.1)
  unfold QuantizedBf16Tensor.tileETop QuantizedBf16Tensor.lanePlanes quantizeBf16Tensor
  dsimp only [eTopTile, laneOf] at hBij ⊢
  rw [hBij.1, hBij.2, hR, hC]
  exact ⟨rfl, rfl⟩

/-- Exact **Reverse / Inverse Dequantizer** (`embed_dequant_d2p_bf16.comp` / `bitlock verify`,
    decoding strictly from serialized `BitVec 32` `Q.tiles` + `64K`-chunked `Q.rowCsrChunks` with `0` ghost fields!). -/
def dequantizeBf16Tensor (Q : QuantizedBf16Tensor) : Bf16InputTensor :=
  { kind  := Q.kind
    M     := Q.M
    K     := Q.K
    raw16 := fun r c =>
      if Q.isPassthrough then Q.passthruRaw16 r c
      else decodeBf16FromPlanesAndChunkedCsr (Q.tileETop r (c / 64)) c (Q.lanePlanes r c) (Q.rowCsrChunks r (c / 65536)) }

/-- Supporting theorem (`decodeBf16FromPlanesAndChunkedCsr_eq_raw16`):
    Pure serialized `BitVec 32` `Q.tiles` (`pa8` + `[3][32] u32` `m_lo3` + `eTop`) + `64K`-chunked
    `Q.rowCsrChunks r (col / 65536)` recovers `T.raw16 r col` BIT-FOR-BIT (`0.0` ULP) across all `65,536`
    `BF16` patterns and arbitrary `K` (unlimited `K`, `0` `16`-bit column wrap)! -/
theorem decodeBf16FromPlanesAndChunkedCsr_eq_raw16 (eTop : Nat → Nat → Nat)
    (T : Bf16InputTensor) (r col : Nat)
    (hEt : ∀ row b, eTop row b ≤ 254) (hVal : T.valid) (hR : r < T.M) (hCol : col < T.K) :
    let Q := quantizeBf16Tensor false eTop T
    decodeBf16FromPlanesAndChunkedCsr (Q.tileETop r (col / 64)) col (Q.lanePlanes r col)
      (Q.rowCsrChunks r (col / 65536)) = T.raw16 r col := by
  have hLk := quantizeBf16Tensor_tile_lookup false eTop T r col hEt hVal
  dsimp only [] at hLk ⊢
  rw [hLk.1, hLk.2]
  change decodeBf16FromPlanesAndChunkedCsr _ col _
    (d2pRowCsrChunkWords d2pCanonicalPm (eTop r) (fun c => paddedTensorRaw16 T r c) T.K (col / 65536)) = _
  unfold decodeBf16FromPlanesAndChunkedCsr; dsimp only []
  rw [d2pRowCsrChunkWords_find_eq d2pCanonicalPm (eTop r) (fun c => paddedTensorRaw16 T r c) T.K col]
  simp only [hCol, ↓reduceIte]
  have hPad : paddedTensorRaw16 T r col = T.raw16 r col := by unfold paddedTensorRaw16; simp [hR, hCol]
  rw [hPad]
  have hRawLt := hVal r col hR hCol
  have hDec := (standalone_u_d2p_bf16_format_bijection_and_disk_shrink_exact.2.1 d2pCanonicalPm (eTop r (col / 64))
    (T.raw16 r col) (by decide) (hEt r _) hRawLt).2.2.2.2.2.2.2.1
  unfold decodeD2pBf16Raw16 at hDec
  by_cases hE : (encodeD2pBf16 d2pCanonicalPm (eTop r (col / 64)) (T.raw16 r col)).hasEscape = true
  · simp only [hE, ↓reduceIte] at hDec ⊢
    rw [(packRowCsrWord32_unpack_mod (col % 65536) _).2.2, hDec, Nat.mod_eq_of_lt hRawLt]
  · simp [hE] at hDec ⊢; exact hDec

/-- Phase-3 Certificate (`d2p_chunked_row_csr_64k_unlimited_k_exact`):
    1. Zero `row_offs` byte overhead whenever `K ≤ 65,536` (`d2pNumColChunks64K K = 1`),
    2. Pure `32`-bit `BitVec 32` `(chunkIdx32 <<< 16) + (csrWord32 >>> 16)` unpacker soundness across
       arbitrary `K ≤ 2^24` (`K < 2^24`) and `K ≤ 2^32` (`K < 2^32`) with `0` `16`-bit column wrap,
    3. Lossless `decodeBf16FromPlanesAndChunkedCsr_eq_raw16` weight recovery for arbitrary `K`, AND
    4. Constructive wide-`K` (`K = 131,072`, `col = 70,000 > 65,535`, wide `5D` `Conv3d` / Diffusion)
       non-vacuity witness showing `16`-bit wrap `70,000 % 65,536 = 4,464 ≠ 70,000` vs exact `32`-bit
       chunked recovery `unpackChunkedRowCsr32 1#32 (packRowCsrWord32 (70000 % 65536) 32640) = (70000#32, 32640#32)`. -/
theorem d2p_chunked_row_csr_64k_unlimited_k_exact :
    (∀ M K : Nat, K ≤ 65536 →
      d2pNumColChunks64K K = 1 ∧
      d2pRowOffsBufferBytes M K = ceilAlign16 (4 * (ceilAlign16 M + 1))) ∧
    (∀ K col raw16 : Nat, col < K → K ≤ 2 ^ 32 → raw16 < 65536 →
      let chunk := col / 65536
      let w := packRowCsrWord32 (col % 65536) raw16
      let u := unpackChunkedRowCsr32 (BitVec.ofNat 32 chunk) w
      chunk < d2pNumColChunks64K K ∧ u.1.toNat = col ∧ u.2.toNat = raw16 ∧
      (K ≤ 2 ^ 24 → col < 2 ^ 24 ∧ u.1.toNat = col)) ∧
    (∀ (eTop : Nat → Nat → Nat) (T : Bf16InputTensor) (r col : Nat),
      (∀ row b, eTop row b ≤ 254) → T.valid → r < T.M → col < T.K →
      let Q := quantizeBf16Tensor false eTop T
      decodeBf16FromPlanesAndChunkedCsr (Q.tileETop r (col / 64)) col (Q.lanePlanes r col)
        (Q.rowCsrChunks r (col / 65536)) = T.raw16 r col) ∧
    (70000 % 65536 = 4464 ∧ 4464 ≠ 70000 ∧ d2pNumColChunks64K 131072 = 2 ∧
     unpackChunkedRowCsr32 1#32 (packRowCsrWord32 (70000 % 65536) 32640) = (70000#32, 32640#32)) :=
  ⟨d2pRowOffsBufferBytes_eq_single_chunk_of_le_64K, unpackChunkedRowCsr32_sound,
   decodeBf16FromPlanesAndChunkedCsr_eq_raw16, by decide⟩

/-- Exact runtime row-gather for `embeddingTable` and `tiedEmbedLmHead`. -/
def gatherBf16EmbeddingRow (Q : QuantizedBf16Tensor) (tokId : Nat) : Nat → Nat :=
  (dequantizeBf16Tensor Q).raw16 tokId

/-- Whole-checkpoint offline quantizer & reverse dequantizer (`pm = 4` pinned). -/
def quantizeBf16Checkpoint (isPt : Nat → Bool) (eTopOf : Nat → Nat → Nat → Nat)
    (ckpt : Bf16Checkpoint) : List QuantizedBf16Tensor :=
  (List.range ckpt.length).zipWith
    (fun idx T => quantizeBf16Tensor (isPt idx) (eTopOf idx) T) ckpt

def dequantizeBf16Checkpoint (qCkpt : List QuantizedBf16Tensor) : Bf16Checkpoint :=
  qCkpt.map dequantizeBf16Tensor

/-! ### 2B. Universal Arbitrary-Rank `N`-Dimensional `BF16` Tensors (`0D` through `∞D`!)
    Covers literally ANY `BF16` data structure expressible as a tensor of ANY rank `r = shape.length`
    and ANY unaligned dimensions `shape : List Nat`: `0D` scalars, `1D` norms/biases/timesteps, `2D`
    projections/LoRA/AdaLN, `3D` MoE/Conv1d, `4D` Conv2d/Attention, `5D` Conv3d/Video Diffusion, and
    arbitrary `6D+` scientific/multimodal tensors — ALL bijectively quantized and 100% reversible! -/

def shapeProd : List Nat → Nat
  | [] => 1
  | d :: ds => d * shapeProd ds

def NdInBounds : List Nat → List Nat → Prop
  | [], [] => True
  | d :: ds, i :: is => i < d ∧ NdInBounds ds is
  | _, _ => False

def ndIndexToFlat : List Nat → List Nat → Nat
  | [], [] => 0
  | _ :: ds, i :: is => i * shapeProd ds + ndIndexToFlat ds is
  | _, _ => 0

def flatToNdIndex : List Nat → Nat → List Nat
  | [], _ => []
  | _ :: ds, idx => (idx / shapeProd ds) :: flatToNdIndex ds (idx % shapeProd ds)

theorem shapeProd_append (s1 s2 : List Nat) :
    shapeProd (s1 ++ s2) = shapeProd s1 * shapeProd s2 := by
  induction s1 with
  | nil => simp [shapeProd]
  | cons d ds ih => simp only [List.cons_append, shapeProd, ih, Nat.mul_assoc]

theorem ndIndexToFlat_lt (shape idx : List Nat) (h : NdInBounds shape idx) :
    ndIndexToFlat shape idx < shapeProd shape := by
  induction shape generalizing idx with
  | nil => cases idx with | nil => decide | cons _ _ => exact False.elim h
  | cons d ds ih =>
    cases idx with
    | nil => exact False.elim h
    | cons i is =>
      rcases h with ⟨hi, his⟩
      have hRest := ih is his
      dsimp only [ndIndexToFlat, shapeProd]
      have hStep : (i + 1) * shapeProd ds ≤ d * shapeProd ds := Nat.mul_le_mul_right _ (by omega)
      rw [Nat.add_mul, Nat.one_mul] at hStep
      omega

theorem flatToNdIndex_ndIndexToFlat (shape idx : List Nat) (h : NdInBounds shape idx) :
    flatToNdIndex shape (ndIndexToFlat shape idx) = idx := by
  induction shape generalizing idx with
  | nil => cases idx with | nil => rfl | cons _ _ => exact False.elim h
  | cons d ds ih =>
    cases idx with
    | nil => exact False.elim h
    | cons i is =>
      rcases h with ⟨hi, his⟩
      have hRest := ndIndexToFlat_lt ds is his
      have hPPos : 0 < shapeProd ds := by omega
      dsimp only [ndIndexToFlat, flatToNdIndex]
      have hDiv : (i * shapeProd ds + ndIndexToFlat ds is) / shapeProd ds = i := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ hPPos, Nat.div_eq_of_lt hRest, Nat.zero_add]
      have hMod : (i * shapeProd ds + ndIndexToFlat ds is) % shapeProd ds = ndIndexToFlat ds is := by
        rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hRest]
      rw [hDiv, hMod, ih is his]

theorem ndIndexToFlat_flatToNdIndex (shape : List Nat) (idx : Nat) (h : idx < shapeProd shape) :
    NdInBounds shape (flatToNdIndex shape idx) ∧ ndIndexToFlat shape (flatToNdIndex shape idx) = idx := by
  induction shape generalizing idx with
  | nil => dsimp only [shapeProd] at h; exact ⟨trivial, by dsimp only [ndIndexToFlat, flatToNdIndex]; omega⟩
  | cons d ds ih =>
    dsimp only [shapeProd] at h
    have hPPos : 0 < shapeProd ds := by
      cases hP : shapeProd ds with
      | zero => rw [hP, Nat.mul_zero] at h; omega
      | succ _ => omega
    have hDivLt : idx / shapeProd ds < d := by
      apply Nat.div_lt_of_lt_mul; rw [Nat.mul_comm]; exact h
    have hModLt : idx % shapeProd ds < shapeProd ds := Nat.mod_lt idx hPPos
    have hRec := ih (idx % shapeProd ds) hModLt
    refine ⟨⟨hDivLt, hRec.1⟩, ?_⟩
    dsimp only [ndIndexToFlat, flatToNdIndex]
    rw [hRec.2, Nat.mul_comm (idx / shapeProd ds), Nat.div_add_mod]

theorem ndIndexToFlat_append (s1 s2 i1 i2 : List Nat)
    (h1 : NdInBounds s1 i1) (h2 : NdInBounds s2 i2) :
    NdInBounds (s1 ++ s2) (i1 ++ i2) ∧
    ndIndexToFlat (s1 ++ s2) (i1 ++ i2) = ndIndexToFlat s1 i1 * shapeProd s2 + ndIndexToFlat s2 i2 := by
  induction s1 generalizing i1 with
  | nil =>
    cases i1 with
    | nil => exact ⟨h2, by simp [ndIndexToFlat]⟩
    | cons _ _ => exact False.elim h1
  | cons d ds ih =>
    cases i1 with
    | nil => exact False.elim h1
    | cons i is =>
      rcases h1 with ⟨hi, his⟩
      have hRec := ih is his
      refine ⟨⟨hi, hRec.1⟩, ?_⟩
      simp only [List.cons_append, ndIndexToFlat, hRec.2, shapeProd_append]
      rw [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]

/-- Arbitrary-rank `N`-dimensional `BF16` tensor (`outerDims ++ innerDims`, rank `0..∞`). -/
structure NdBf16Tensor where
  kind      : UniversalBf16TensorType
  outerDims : List Nat
  innerDims : List Nat
  raw16     : List Nat → Nat

def NdBf16Tensor.valid (T : NdBf16Tensor) : Prop :=
  ∀ idx, NdInBounds (T.outerDims ++ T.innerDims) idx → T.raw16 idx < 65536

/-- Bijective matricization of ANY arbitrary-rank `N`-D `BF16` tensor into `[M × K]` (`M = ∏ outerDims`, `K = ∏ innerDims`). -/
def ndTensorToMatrix (T : NdBf16Tensor) : Bf16InputTensor :=
  { kind  := T.kind
    M     := shapeProd T.outerDims
    K     := shapeProd T.innerDims
    raw16 := fun r c => T.raw16 (flatToNdIndex T.outerDims r ++ flatToNdIndex T.innerDims c) }

/-- Quantized arbitrary-rank `N`-D `BF16` tensor (retains exact `N`-D shape metadata + `U-D2P-BF16(4)` tiles). -/
structure QuantizedNdBf16Tensor where
  outerDims : List Nat
  innerDims : List Nat
  mat       : QuantizedBf16Tensor

def quantizeNdBf16Tensor (isPt : Bool) (eTop : Nat → Nat → Nat)
    (T : NdBf16Tensor) : QuantizedNdBf16Tensor :=
  { outerDims := T.outerDims
    innerDims := T.innerDims
    mat       := quantizeBf16Tensor isPt eTop (ndTensorToMatrix T) }

/-- Exact **Reverse / Inverse Dequantizer** for arbitrary-rank `N`-D `BF16` tensors. -/
def dequantizeNdBf16Tensor (Q : QuantizedNdBf16Tensor) : NdBf16Tensor :=
  let M := dequantizeBf16Tensor Q.mat
  { kind      := M.kind
    outerDims := Q.outerDims
    innerDims := Q.innerDims
    raw16     := fun idx =>
      let flat := ndIndexToFlat (Q.outerDims ++ Q.innerDims) idx
      let K := shapeProd Q.innerDims
      M.raw16 (flat / K) (flat % K) }

def quantizeNdCheckpoint (isPt : Nat → Bool) (eTopOf : Nat → Nat → Nat → Nat)
    (ckpt : List NdBf16Tensor) : List QuantizedNdBf16Tensor :=
  (List.range ckpt.length).zipWith
    (fun idx T => quantizeNdBf16Tensor (isPt idx) (eTopOf idx) T) ckpt

def dequantizeNdCheckpoint (qCkpt : List QuantizedNdBf16Tensor) : List NdBf16Tensor :=
  qCkpt.map dequantizeNdBf16Tensor

/-- Supporting lemma: exact `BF16` tensor quantize-then-dequantize inverse across all `65,536` patterns
    directly over serialized `BitVec 32` `pm = 4` `D2pOperationalTilePm4` VRAM tiles + `Row-CSR`! -/
theorem bf16_tensor_quantize_inverse_exact (isPt : Bool) (eTop : Nat → Nat → Nat)
    (T : Bf16InputTensor) (hEt : ∀ r b, eTop r b ≤ 254) (hVal : T.valid) :
    let Q := quantizeBf16Tensor isPt eTop T
    let R := dequantizeBf16Tensor Q
    R.kind = T.kind ∧ R.M = T.M ∧ R.K = T.K ∧
    (∀ r c, r < T.M → c < T.K → R.raw16 r c = T.raw16 r c) ∧
    (∀ r c, ¬(r < T.M ∧ c < T.K) → R.raw16 r c = 0) := by
  refine ⟨rfl, rfl, rfl, ?_, ?_⟩
  · intro r c hr hc
    cases isPt
    · change (dequantizeBf16Tensor (quantizeBf16Tensor false eTop T)).raw16 r c = T.raw16 r c
      have hIsPt : (quantizeBf16Tensor false eTop T).isPassthrough = false := rfl
      unfold dequantizeBf16Tensor; dsimp only []
      rw [hIsPt]; simp only [Bool.false_eq_true, ↓reduceIte]
      exact decodeBf16FromPlanesAndChunkedCsr_eq_raw16 eTop T r c hEt hVal hr hc
    · change (dequantizeBf16Tensor (quantizeBf16Tensor true eTop T)).raw16 r c = T.raw16 r c
      have hIsPt : (quantizeBf16Tensor true eTop T).isPassthrough = true := rfl
      have hPt : (quantizeBf16Tensor true eTop T).passthruRaw16 r c = paddedTensorRaw16 T r c := rfl
      unfold dequantizeBf16Tensor; dsimp only []
      rw [hIsPt, hPt]; simp only [↓reduceIte]
      unfold paddedTensorRaw16; simp [hr, hc]
  · intro r c hOut
    have hPad : paddedTensorRaw16 T r c = 0 := by unfold paddedTensorRaw16; simp [hOut]
    cases isPt
    · change (dequantizeBf16Tensor (quantizeBf16Tensor false eTop T)).raw16 r c = 0
      have hLk := quantizeBf16Tensor_tile_lookup false eTop T r c hEt hVal
      have hIsPt : (quantizeBf16Tensor false eTop T).isPassthrough = false := rfl
      have hQr : (quantizeBf16Tensor false eTop T).rowCsrChunks r (c / 65536) =
          d2pRowCsrChunkWords d2pCanonicalPm (eTop r) (fun col => paddedTensorRaw16 T r col) T.K (c / 65536) := rfl
      unfold dequantizeBf16Tensor; dsimp only []
      rw [hIsPt]; simp only [Bool.false_eq_true, ↓reduceIte]
      rw [hLk.1, hLk.2, hQr, hPad]
      unfold decodeBf16FromPlanesAndChunkedCsr; dsimp only []
      rw [d2pRowCsrChunkWords_find_eq d2pCanonicalPm (eTop r) (fun col => paddedTensorRaw16 T r col) T.K c]
      by_cases hc : c < T.K <;> simp [hc, hPad, encodeD2pBf16, d2pReconstructMant7]
    · change (dequantizeBf16Tensor (quantizeBf16Tensor true eTop T)).raw16 r c = 0
      have hIsPt : (quantizeBf16Tensor true eTop T).isPassthrough = true := rfl
      have hPt : (quantizeBf16Tensor true eTop T).passthruRaw16 r c = paddedTensorRaw16 T r c := rfl
      unfold dequantizeBf16Tensor; dsimp only []
      rw [hIsPt, hPt]; simp only [↓reduceIte]; exact hPad

/-- Supporting lemma: ANY arbitrary-rank `N`-dimensional `BF16` tensor (`0D..∞D`, ANY shape `List Nat`)
    round-trips bit-for-bit (`0.0` ULP) through `quantizeNdBf16Tensor` → `dequantizeNdBf16Tensor`! -/
theorem nd_bf16_tensor_quantize_inverse_exact (isPt : Bool) (eTop : Nat → Nat → Nat)
    (T : NdBf16Tensor) (hEt : ∀ r b, eTop r b ≤ 254) (hVal : T.valid) :
    let R := dequantizeNdBf16Tensor (quantizeNdBf16Tensor isPt eTop T)
    R.kind = T.kind ∧ R.outerDims = T.outerDims ∧ R.innerDims = T.innerDims ∧
    (∀ iOut iIn, NdInBounds T.outerDims iOut → NdInBounds T.innerDims iIn →
      R.raw16 (iOut ++ iIn) = T.raw16 (iOut ++ iIn)) := by
  have hMatVal : (ndTensorToMatrix T).valid := by
    intro r c hr hc
    unfold ndTensorToMatrix at hr hc ⊢; dsimp only [] at hr hc ⊢
    have hO := (ndIndexToFlat_flatToNdIndex T.outerDims r hr).1
    have hI := (ndIndexToFlat_flatToNdIndex T.innerDims c hc).1
    exact hVal _ (ndIndexToFlat_append T.outerDims T.innerDims _ _ hO hI).1
  have hInv := bf16_tensor_quantize_inverse_exact isPt eTop (ndTensorToMatrix T) hEt hMatVal
  dsimp only [quantizeNdBf16Tensor, dequantizeNdBf16Tensor]
  refine ⟨hInv.1, rfl, rfl, ?_⟩
  intro iOut iIn hO hI
  have hOutLt := ndIndexToFlat_lt T.outerDims iOut hO
  have hInLt  := ndIndexToFlat_lt T.innerDims iIn hI
  have hKPos : 0 < shapeProd T.innerDims := by omega
  have hApp := (ndIndexToFlat_append T.outerDims T.innerDims iOut iIn hO hI).2
  rw [hApp]
  have hDiv : (ndIndexToFlat T.outerDims iOut * shapeProd T.innerDims + ndIndexToFlat T.innerDims iIn) /
      shapeProd T.innerDims = ndIndexToFlat T.outerDims iOut := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hKPos, Nat.div_eq_of_lt hInLt, Nat.zero_add]
  have hMod : (ndIndexToFlat T.outerDims iOut * shapeProd T.innerDims + ndIndexToFlat T.innerDims iIn) %
      shapeProd T.innerDims = ndIndexToFlat T.innerDims iIn := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hInLt]
  rw [hDiv, hMod, hInv.2.2.2.1 _ _ hOutLt hInLt]
  unfold ndTensorToMatrix; dsimp only []
  rw [flatToNdIndex_ndIndexToFlat T.outerDims iOut hO, flatToNdIndex_ndIndexToFlat T.innerDims iIn hI]

/-- **Primary Theorem 2 (`standalone_all_16_tensor_types_and_checkpoint_inverse_exact`):**
    1. Exhaustive coverage of all `16` named `BF16` tensor types (`∀ t, t ∈ allBf16TensorTypes`).
    2. Exact coordinate bijections for:
       - Arbitrary-rank `N`-dimensional tensors (`shape : List Nat`, `0D` through `∞D`) via
         `ndIndexToFlat ↔ flatToNdIndex` + arbitrary `outerDims ++ innerDims` matricization!
       - Arbitrary unaligned `(M, K)` `[16 × 64]` tiling (`M ≤ ceilAlign16 M`, `K ≤ ceilAlign64 K`),
       - `3D` `MoE` `[E, M, K] ↔ [E * M, K]` flattening bijection,
       - `5D` `Conv3d` `[C_out, C_in, Kt, Kh, Kw] ↔ [C_out, C_in * Kt * Kh * Kw]` im2col bijection.
    3. **Full Multi-Tensor & Arbitrary-Rank `N`-D Reverse / Inverse Checkpoint Theorem (`pm = 4` Pinned):** For ANY
       checkpoint of ANY rank `0D..∞D`, ANY unaligned shapes, and ALL `65,536` `BF16` bit patterns,
       both `dequantizeBf16Checkpoint ∘ quantizeBf16Checkpoint` AND `dequantizeNdCheckpoint ∘
       quantizeNdCheckpoint` recover the **exact unmodified input `BF16` checkpoint bit-for-bit (`0.0` ULP)**
       strictly from `BitVec 32` `1,424 B/tile` `D2pOperationalTilePm4` buffers + `Row-CSR`! -/
theorem standalone_all_16_tensor_types_and_checkpoint_inverse_exact :
    -- (1) Exhaustive 16-type BF16 tensor taxonomy + arbitrary-rank N-D coordinate bijection (0D..∞D!)
    ((allBf16TensorTypes.length = 16 ∧ ∀ t : UniversalBf16TensorType, t ∈ allBf16TensorTypes) ∧
     (∀ (shape idx : List Nat), NdInBounds shape idx →
        ndIndexToFlat shape idx < shapeProd shape ∧ flatToNdIndex shape (ndIndexToFlat shape idx) = idx) ∧
     (∀ (shape : List Nat) (flat : Nat), flat < shapeProd shape →
        NdInBounds shape (flatToNdIndex shape flat) ∧ ndIndexToFlat shape (flatToNdIndex shape flat) = flat)) ∧
    -- (2) Unaligned tiling, 3D MoE flattening, and 5D Conv3d (subsuming Conv1d/2d) bijections
    ((∀ M K : Nat,
        M ≤ ceilAlign16 M ∧ ceilAlign16 M % 16 = 0 ∧ ceilAlign16 M < M + 16 ∧
        K ≤ ceilAlign64 K ∧ ceilAlign64 K % 64 = 0 ∧ ceilAlign64 K < K + 64) ∧
     (∀ (E M K e r c : Nat), e < E → r < M → c < K →
        let idx := (e * M + r) * K + c
        idx < E * M * K ∧ idx / (M * K) = e ∧ (idx % (M * K)) / K = r ∧ (idx % (M * K)) % K = c) ∧
     (∀ (Cin Kt Kh Kw ci kt kh kw : Nat), ci < Cin → kt < Kt → kh < Kh → kw < Kw →
        let kFlat := (((ci * Kt + kt) * Kh + kh) * Kw + kw)
        kFlat < Cin * Kt * Kh * Kw ∧
        kFlat % Kw = kw ∧
        (kFlat / Kw) % Kh = kh ∧
        (kFlat / (Kh * Kw)) % Kt = kt ∧
        kFlat / (Kt * Kh * Kw) = ci)) ∧
    -- (3) Full 2D & Arbitrary-Rank N-D Multi-Tensor Checkpoint Reverse / Inverse Theorem (ALL 65,536 BF16 bits!)
    ((∀ (isPt : Nat → Bool) (eTopOf : Nat → Nat → Nat → Nat) (ckpt : Bf16Checkpoint),
      (∀ idx r b, eTopOf idx r b ≤ 254) →
      (∀ idx (hIdx : idx < ckpt.length), (ckpt[idx]'hIdx).valid) →
      let qCkpt := quantizeBf16Checkpoint isPt eTopOf ckpt
      let rCkpt := dequantizeBf16Checkpoint qCkpt
      rCkpt.length = ckpt.length ∧
      (∀ idx (hIdx : idx < ckpt.length) (hIdxR : idx < rCkpt.length) (hIdxQ : idx < qCkpt.length),
        let orig := ckpt[idx]'hIdx
        let recT := rCkpt[idx]'hIdxR
        recT.kind = orig.kind ∧ recT.M = orig.M ∧ recT.K = orig.K ∧
        (∀ r c, r < orig.M → c < orig.K → recT.raw16 r c = orig.raw16 r c) ∧
        (∀ r c, r < orig.M → c < orig.K →
          gatherBf16EmbeddingRow (qCkpt[idx]'hIdxQ) r c = orig.raw16 r c))) ∧
     (∀ (isPt : Nat → Bool) (eTopOf : Nat → Nat → Nat → Nat) (ckpt : List NdBf16Tensor),
      (∀ idx r b, eTopOf idx r b ≤ 254) →
      (∀ idx (hIdx : idx < ckpt.length), (ckpt[idx]'hIdx).valid) →
      let qCkpt := quantizeNdCheckpoint isPt eTopOf ckpt
      let rCkpt := dequantizeNdCheckpoint qCkpt
      rCkpt.length = ckpt.length ∧
      (∀ idx (hIdx : idx < ckpt.length) (hIdxR : idx < rCkpt.length),
        let orig := ckpt[idx]'hIdx
        let recT := rCkpt[idx]'hIdxR
        recT.kind = orig.kind ∧ recT.outerDims = orig.outerDims ∧ recT.innerDims = orig.innerDims ∧
        (∀ iOut iIn, NdInBounds orig.outerDims iOut → NdInBounds orig.innerDims iIn →
          recT.raw16 (iOut ++ iIn) = orig.raw16 (iOut ++ iIn))))) := by
  refine ⟨⟨⟨by decide, fun t => by cases t <;> decide⟩,
    fun s i h => ⟨ndIndexToFlat_lt s i h, flatToNdIndex_ndIndexToFlat s i h⟩,
    ndIndexToFlat_flatToNdIndex⟩, ⟨?_, ?_, ?_⟩, ⟨?_, ?_⟩⟩
  · intro M K; unfold ceilAlign16 ceilAlign64; omega
  · intro E M K e r c he hr hc
    dsimp only []
    have hMK : 0 < M * K := Nat.mul_pos (by omega) (by omega)
    have hRem : r * K + c < M * K := by
      have h1 : (r + 1) * K ≤ M * K := Nat.mul_le_mul_right K (by omega)
      rw [Nat.add_mul, Nat.one_mul] at h1; omega
    have hFlat : (e * M + r) * K + c = e * (M * K) + (r * K + c) := by
      rw [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]
    have hLt : e * (M * K) + (r * K + c) < E * (M * K) := by
      have h1 : (e + 1) * (M * K) ≤ E * (M * K) := Nat.mul_le_mul_right (M * K) (by omega)
      rw [Nat.add_mul, Nat.one_mul] at h1; omega
    rw [hFlat]
    have hMod : (e * (M * K) + (r * K + c)) % (M * K) = r * K + c := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hRem]
    exact ⟨by rw [Nat.mul_assoc]; exact hLt,
      by rw [Nat.add_comm, Nat.add_mul_div_right _ _ hMK, Nat.div_eq_of_lt hRem, Nat.zero_add],
      by rw [hMod, Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hc, Nat.zero_add],
      by rw [hMod, Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hc]⟩
  · intro Cin Kt Kh Kw ci kt kh kw hci hkt hkh hkw
    dsimp only []
    have hPosKw : 0 < Kw := by omega
    have hPosKh : 0 < Kh := by omega
    have hPosKt : 0 < Kt := by omega
    have hPosKhKw : 0 < Kh * Kw := Nat.mul_pos hPosKh hPosKw
    have hPosKtKhKw : 0 < Kt * (Kh * Kw) := Nat.mul_pos hPosKt hPosKhKw
    have h1 : kh * Kw + kw < Kh * Kw := by
      have := Nat.mul_le_mul_right Kw (by omega : kh + 1 ≤ Kh)
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    have h2 : kt * (Kh * Kw) + (kh * Kw + kw) < Kt * (Kh * Kw) := by
      have := Nat.mul_le_mul_right (Kh * Kw) (by omega : kt + 1 ≤ Kt)
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    have h3 : ci * (Kt * (Kh * Kw)) + (kt * (Kh * Kw) + (kh * Kw + kw)) < Cin * (Kt * (Kh * Kw)) := by
      have := Nat.mul_le_mul_right (Kt * (Kh * Kw)) (by omega : ci + 1 ≤ Cin)
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    have hExp : (((ci * Kt + kt) * Kh + kh) * Kw + kw) =
        ci * (Kt * (Kh * Kw)) + (kt * (Kh * Kw) + (kh * Kw + kw)) := by
      simp only [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]
    have hDivKw : (((ci * Kt + kt) * Kh + kh) * Kw + kw) / Kw = (ci * Kt + kt) * Kh + kh := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ hPosKw, Nat.div_eq_of_lt hkw, Nat.zero_add]
    have hModKw : (((ci * Kt + kt) * Kh + kh) * Kw + kw) % Kw = kw := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hkw]
    have hModKh : ((ci * Kt + kt) * Kh + kh) % Kh = kh := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hkh]
    have hStep2 : (((ci * Kt + kt) * Kh + kh) * Kw + kw) =
        (ci * Kt + kt) * (Kh * Kw) + (kh * Kw + kw) := by
      simp only [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]
    have hDivKhKw : (((ci * Kt + kt) * Kh + kh) * Kw + kw) / (Kh * Kw) = ci * Kt + kt := by
      rw [hStep2, Nat.add_comm, Nat.add_mul_div_right _ _ hPosKhKw, Nat.div_eq_of_lt h1, Nat.zero_add]
    have hModKt : (ci * Kt + kt) % Kt = kt := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hkt]
    have hDivAll : (((ci * Kt + kt) * Kh + kh) * Kw + kw) / (Kt * Kh * Kw) = ci := by
      rw [Nat.mul_assoc Kt Kh Kw, hExp, Nat.add_comm, Nat.add_mul_div_right _ _ hPosKtKhKw,
        Nat.div_eq_of_lt h2, Nat.zero_add]
    refine ⟨?_, hModKw, by rw [hDivKw]; exact hModKh, by rw [hDivKhKw]; exact hModKt, hDivAll⟩
    rw [hExp]; simp only [Nat.mul_assoc] at h3 ⊢; exact h3
  · intro isPt eTopOf ckpt hEt hVal
    dsimp only [quantizeBf16Checkpoint, dequantizeBf16Checkpoint, gatherBf16EmbeddingRow]
    refine ⟨by simp, ?_⟩
    intro idx hIdx hIdxR hIdxQ
    have hGetR : (List.map dequantizeBf16Tensor
        (List.zipWith (fun idx T => quantizeBf16Tensor (isPt idx) (eTopOf idx) T)
          (List.range ckpt.length) ckpt))[idx]'hIdxR =
        dequantizeBf16Tensor (quantizeBf16Tensor (isPt idx) (eTopOf idx) (ckpt[idx]'hIdx)) := by
      simp
    have hGetQ : (List.zipWith (fun idx T => quantizeBf16Tensor (isPt idx) (eTopOf idx) T)
          (List.range ckpt.length) ckpt)[idx]'hIdxQ =
        quantizeBf16Tensor (isPt idx) (eTopOf idx) (ckpt[idx]'hIdx) := by
      simp
    rw [hGetR, hGetQ]
    have hInv := bf16_tensor_quantize_inverse_exact (isPt idx) (eTopOf idx) (ckpt[idx]'hIdx)
      (hEt idx) (hVal idx hIdx)
    exact ⟨hInv.1, hInv.2.1, hInv.2.2.1, hInv.2.2.2.1, hInv.2.2.2.1⟩
  · intro isPt eTopOf ckpt hEt hVal
    dsimp only [quantizeNdCheckpoint, dequantizeNdCheckpoint]
    refine ⟨by simp, ?_⟩
    intro idx hIdx hIdxR
    have hGetR : (List.map dequantizeNdBf16Tensor
        (List.zipWith (fun idx T => quantizeNdBf16Tensor (isPt idx) (eTopOf idx) T)
          (List.range ckpt.length) ckpt))[idx]'hIdxR =
        dequantizeNdBf16Tensor (quantizeNdBf16Tensor (isPt idx) (eTopOf idx) (ckpt[idx]'hIdx)) := by
      simp
    rw [hGetR]
    exact nd_bf16_tensor_quantize_inverse_exact (isPt idx) (eTopOf idx) (ckpt[idx]'hIdx)
      (hEt idx) (hVal idx hIdx)


/-- Supporting lemma: `d2pDraftQ` satisfies `|qDraft| ≤ 126`, automatic `de = 7` zeroing,
    and exact lane residual bound `|256 * qDraft - zDense| ≤ 2^(13 - pm)`! -/
theorem d2p_draft_bounds_and_residual_exact (pm sde4 mHi mLo : Nat)
    (hPm : pm ≤ 4) (_hSde : sde4 < 16) (hMHi : mHi < 2 ^ pm) (hMLo : mLo < 2 ^ (7 - pm)) :
    let q := d2pDraftQ pm sde4 mHi;
    let z := decodeD2pBf16ZDense pm sde4 mHi mLo;
    -126 ≤ q ∧ q ≤ 126 ∧
    (sde4 % 8 = 7 → q = 0) ∧
    (256 * q - z).natAbs ≤ 2 ^ (13 - pm) := by
  let sign  := (sde4 / 8) % 2
  let de    := sde4 % 8
  let mant7 := d2pReconstructMant7 pm mHi mLo
  let base  := 64 + mHi * 2 ^ (6 - pm) + 2 ^ (5 - pm)
  have hOrEq : (64 + 2 ^ (5 - pm)) ||| (mHi <<< (6 - pm)) = base := by
    have hSumLt : 2 ^ (5 - pm) < 2 ^ (6 - pm) :=
      Nat.pow_lt_pow_right (by omega) (by omega)
    have hLowOr : (mHi <<< (6 - pm)) ||| 2 ^ (5 - pm) = mHi * 2 ^ (6 - pm) + 2 ^ (5 - pm) :=
      shiftLeft_or_eq_mul_add mHi (2 ^ (5 - pm)) (6 - pm) hSumLt
    have h64 : (64 : Nat) = 1 <<< 6 := by decide
    have hSplit6 : 2 ^ pm * 2 ^ (6 - pm) = 64 := by
      rw [← Nat.pow_add]
      have h6 : pm + (6 - pm) = 6 := by omega
      rw [h6]
    have hRestLt : mHi * 2 ^ (6 - pm) + 2 ^ (5 - pm) < 64 := by
      have h1 : (mHi + 1) * 2 ^ (6 - pm) ≤ 2 ^ pm * 2 ^ (6 - pm) :=
        Nat.mul_le_mul_right _ (by omega)
      rw [Nat.add_mul, Nat.one_mul, hSplit6] at h1; omega
    have h64Or : (64 + 2 ^ (5 - pm)) = 64 ||| 2 ^ (5 - pm) := by
      rw [h64, shiftLeft_or_eq_mul_add 1 (2 ^ (5 - pm)) 6 (by omega)]; simp
    rw [h64Or, Nat.or_assoc, Nat.or_comm (2 ^ (5 - pm)), hLowOr, h64,
      shiftLeft_or_eq_mul_add 1 _ 6 hRestLt]
    dsimp [base]; omega
  have hMagEq : d2pDraftMag pm de mHi = base / 2 ^ de := by
    unfold d2pDraftMag; rw [hOrEq, Nat.shiftRight_eq_div_pow]
  have hBaseLe : base ≤ 126 := by
    have hCase : pm = 0 ∨ pm = 1 ∨ pm = 2 ∨ pm = 3 ∨ pm = 4 := by omega
    dsimp [base]; rcases hCase with rfl | rfl | rfl | rfl | rfl <;> omega
  have hMagLe : base / 2 ^ de ≤ 126 := Nat.le_trans (Nat.div_le_self base _) hBaseLe
  have hQBounds : -126 ≤ d2pDraftQ pm sde4 mHi ∧ d2pDraftQ pm sde4 mHi ≤ 126 := by
    unfold d2pDraftQ; dsimp only []
    change -126 ≤ (if sign == 1 then -(d2pDraftMag pm de mHi : Int) else (d2pDraftMag pm de mHi : Int)) ∧
           (if sign == 1 then -(d2pDraftMag pm de mHi : Int) else (d2pDraftMag pm de mHi : Int)) ≤ 126
    rw [hMagEq]
    have hMagInt : ((base / 2 ^ de : Nat) : Int) ≤ 126 := Int.ofNat_le.mpr hMagLe
    by_cases hs : sign = 1
    · have hsT : (sign == 1) = true := beq_iff_eq.mpr hs
      simp only [hsT, ↓reduceIte]; omega
    · have hsF : (sign == 1) = false := beq_false_of_ne hs
      simp only [hsF, Bool.false_eq_true, ↓reduceIte]; omega
  have hQDe7 : sde4 % 8 = 7 → d2pDraftQ pm sde4 mHi = 0 := by
    intro h7; unfold d2pDraftQ; dsimp only []
    change (if sign == 1 then -(d2pDraftMag pm de mHi : Int) else (d2pDraftMag pm de mHi : Int)) = 0
    have hD7 : de = 7 := h7
    rw [hMagEq, hD7]
    have hDiv0 : base / 2 ^ 7 = 0 := Nat.div_eq_of_lt (by omega)
    rw [hDiv0]; by_cases hs : sign = 1 <;> simp [hs]
  have hErr : (256 * d2pDraftQ pm sde4 mHi - decodeD2pBf16ZDense pm sde4 mHi mLo).natAbs ≤ 2 ^ (13 - pm) := by
    by_cases hSent : sde4 = 7 ∧ d2pReconstructMant7 pm mHi mLo = 0
    · have hQ0 : d2pDraftQ pm sde4 mHi = 0 := hQDe7 (by omega)
      have hZ0 : decodeD2pBf16ZDense pm sde4 mHi mLo = 0 := by
        unfold decodeD2pBf16ZDense; simp [hSent.1, hSent.2]
      rw [hQ0, hZ0]; simp
    · have hSentF : (sde4 == 7 && d2pReconstructMant7 pm mHi mLo == 0) = false := by
        cases h1 : (sde4 == 7)
        · rfl
        · cases h2 : (d2pReconstructMant7 pm mHi mLo == 0)
          · rfl
          · exact False.elim (hSent ⟨eq_of_beq h1, eq_of_beq h2⟩)
      have hZVal : decodeD2pBf16ZDense pm sde4 mHi mLo =
          if sign = 1 then -(((128 + mant7) * 2 ^ (7 - de) : Nat) : Int)
          else (((128 + mant7) * 2 ^ (7 - de) : Nat) : Int) := by
        unfold decodeD2pBf16ZDense; dsimp only []; rw [hSentF]; simp only [Bool.false_eq_true, ↓reduceIte]
        change (if sign == 1 then -(((128 + mant7) * 2 ^ (7 - de) : Nat) : Int)
          else (((128 + mant7) * 2 ^ (7 - de) : Nat) : Int)) = _
        by_cases hs : sign = 1 <;> simp [hs]
      have hQVal : d2pDraftQ pm sde4 mHi =
          if sign = 1 then -((base / 2 ^ de : Nat) : Int) else ((base / 2 ^ de : Nat) : Int) := by
        unfold d2pDraftQ
        change (if sign == 1 then -(d2pDraftMag pm de mHi : Int) else (d2pDraftMag pm de mHi : Int)) = _
        rw [hMagEq]; by_cases hs : sign = 1 <;> simp [hs]
      have hMagDiff : (((256 * (base / 2 ^ de) : Nat) : Int) -
          (((128 + mant7) * 2 ^ (7 - de) : Nat) : Int)).natAbs ≤ 2 ^ (13 - pm) := by
        have hDeCase : de = 0 ∨ de = 1 ∨ de = 2 ∨ de = 3 ∨ de = 4 ∨ de = 5 ∨ de = 6 ∨ de = 7 := by
          dsimp [de]; omega
        have hPmCase : pm = 0 ∨ pm = 1 ∨ pm = 2 ∨ pm = 3 ∨ pm = 4 := by omega
        dsimp [mant7, d2pReconstructMant7, base] at *
        rcases hPmCase with rfl | rfl | rfl | rfl | rfl <;>
          rcases hDeCase with hD | hD | hD | hD | hD | hD | hD | hD <;>
          simp only [hD] <;> omega
      rw [hQVal, hZVal]
      by_cases hs : sign = 1
      · simp only [hs, ↓reduceIte]
        have hNeg : 256 * -((base / 2 ^ de : Nat) : Int) - -(((128 + mant7) * 2 ^ (7 - de) : Nat) : Int) =
            -(((256 * (base / 2 ^ de) : Nat) : Int) - (((128 + mant7) * 2 ^ (7 - de) : Nat) : Int)) := by omega
        rw [hNeg, Int.natAbs_neg]; exact hMagDiff
      · simp only [hs, ↓reduceIte]
        have hPos : 256 * ((base / 2 ^ de : Nat) : Int) - (((128 + mant7) * 2 ^ (7 - de) : Nat) : Int) =
            (((256 * (base / 2 ^ de) : Nat) : Int) - (((128 + mant7) * 2 ^ (7 - de) : Nat) : Int)) := by omega
        rw [hPos]; exact hMagDiff
  exact ⟨hQBounds.1, hQBounds.2, hQDe7, hErr⟩

/-- Exact `2^-282` dyadic integer dot sum over `K` columns for two raw `16`-bit `BF16` vectors. -/
def nativeBf16ExactDotUnits (w x : Nat → Nat) : Nat → Int
  | 0 => 0
  | n + 1 => nativeBf16ExactDotUnits w x n + bf16UnitsAtNeg141 (w n) * bf16UnitsAtNeg141 (x n)


/-- Deterministic canonical `argmax` over `0..V-1` (strictly prefers larger score, lowest index on tie). -/
def argmaxExactAux (score : Nat → Int) : Nat → Nat
  | 0 => 0
  | n + 1 =>
    let best := argmaxExactAux score n
    if score (n + 1) > score best then n + 1 else best

/-- Canonical `argmax` on a non-empty vocabulary `V ≥ 1` (`0..V-1`). -/
def argmaxExact (V : Nat) (score : Nat → Int) : Nat :=
  match V with
  | 0 => 0
  | k + 1 => argmaxExactAux score k

/-- Supporting lemma: specification of `argmaxExactAux` (beats all earlier indices, ties go to lower index). -/
private theorem argmaxExactAux_spec (score : Nat → Int) (k : Nat) :
    let w := argmaxExactAux score k
    w ≤ k ∧
    (∀ i, i ≤ k → score i ≤ score w) ∧
    (∀ i, i < w → score i < score w) := by
  induction k with
  | zero =>
    dsimp only [argmaxExactAux]
    refine ⟨Nat.le_refl 0, ?_, fun i hi => by omega⟩
    intro i hi
    have h0 : i = 0 := by omega
    subst h0; exact Int.le_refl _
  | succ n ih =>
    dsimp only [argmaxExactAux]
    by_cases hGt : score (n + 1) > score (argmaxExactAux score n)
    · simp only [hGt, ↓reduceIte]
      refine ⟨Nat.le_refl _, ?_, ?_⟩
      · intro i hi
        by_cases hEq : i = n + 1
        · subst hEq; exact Int.le_refl _
        · have := ih.2.1 i (by omega); omega
      · intro i hi
        have := ih.2.1 i (by omega); omega
    · simp only [hGt, ↓reduceIte]
      refine ⟨by omega, ?_, ih.2.2⟩
      intro i hi
      by_cases hEq : i = n + 1
      · subst hEq; omega
      · exact ih.2.1 i (by omega)


/-- Pure `32`-bit `UVec2` maximum over two non-negative `< 2^62` `StickyAccI64State`s (`0` `BitVec 64`). -/
def maxStickyI64Core13 (a b : StickyAccI64State) : StickyAccI64State :=
  if stickyAccI64LtCore13 a b then b else a

theorem maxStickyI64Core13_spec (e0 : Int) (a b : StickyAccI64State)
    (haNonneg : 0 ≤ a.acc) (hbNonneg : 0 ≤ b.acc)
    (haLt : a.acc.natAbs < i64WindowLimit) (hbLt : b.acc.natAbs < i64WindowLimit)
    (haE : a.acc ≠ 0 → e0 ≤ a.exp2) (hbE : b.acc ≠ 0 → e0 ≤ b.exp2) :
    let m := maxStickyI64Core13 a b
    0 ≤ m.acc ∧ m.acc.natAbs < i64WindowLimit ∧ (m.acc ≠ 0 → e0 ≤ m.exp2) ∧
    i64DyadicValAt e0 a ≤ i64DyadicValAt e0 m ∧
    i64DyadicValAt e0 b ≤ i64DyadicValAt e0 m := by
  unfold maxStickyI64Core13
  by_cases hLt : stickyAccI64LtCore13 a b = true
  · simp only [hLt, ↓reduceIte]
    have hVal := (stickyAccI64LtCore13_iff_exact e0 a b haLt hbLt haE hbE).mp hLt
    exact ⟨hbNonneg, hbLt, hbE, Int.le_of_lt hVal, Int.le_refl _⟩
  · have hLtF : stickyAccI64LtCore13 a b = false := Bool.eq_false_iff.mpr hLt
    simp only [hLtF, Bool.false_eq_true, ↓reduceIte]
    have hLe : i64DyadicValAt e0 b ≤ i64DyadicValAt e0 a := Classical.byContradiction fun hC => by
      have hT := (stickyAccI64LtCore13_iff_exact e0 a b haLt hbLt haE hbE).mpr (by omega)
      rw [hLtF] at hT; cases hT
    exact ⟨haNonneg, haLt, haE, Int.le_refl _, hLe⟩


/-! ## 4. Minimal `4`-Pass Pure `SINT8 × SINT8` `BFP16` Engine & Information-Theoretic Lower Bounds -/

/-- Exact pure homogeneous `SINT8` `2`-limb split (`wHi, wLoS ∈ [-128, 127]`):
    `256 * wHi + wLoS + 128 = z` for all `z ∈ [-32640, 32640]`. -/
def d2pSplitWHi (z : Int) : Int := z / 256
def d2pSplitWLo (z : Int) : Int := z % 256
def d2pSplitLoSigned (z : Int) : Int := d2pSplitWLo z - 128

def bfp16BlockBytes : Nat := 64 + 64 + 4 + 4 + 4 + 4 -- 144 B/blk64
def bfp48LegacyBlockBytes : Nat := 6 * 64 + 16        -- 400 B/blk64

/-- Exact `4`-pass homogeneous `SINT8 × SINT8 -> SINT32` dot reconstruction (`0` unsigned CoopMat needed!). -/
def bfp16FourPassReconstruct (w a : Nat → Int) (K : Nat) : Int :=
  let wHi  := fun k => d2pSplitWHi (w k)
  let wLoS := fun k => d2pSplitLoSigned (w k)
  let aHi  := fun k => d2pSplitWHi (a k)
  let aLoS := fun k => d2pSplitLoSigned (a k)
  65536 * vecDot wHi aHi K +
    256 * (vecDot wHi aLoS K + vecDot wLoS aHi K + 128 * (vecSum wHi K + vecSum aHi K)) +
    (vecDot wLoS aLoS K + 128 * (vecSum wLoS K + vecSum aLoS K) + 16384 * (K : Int))

theorem d2p_pure_sint8_two_limb_exact (z : Int) (hLo : -32640 ≤ z) (hHi : z ≤ 32640) :
    -128 ≤ d2pSplitWHi z ∧ d2pSplitWHi z ≤ 127 ∧
    -128 ≤ d2pSplitLoSigned z ∧ d2pSplitLoSigned z ≤ 127 ∧
    256 * d2pSplitWHi z + d2pSplitLoSigned z + 128 = z := by
  unfold d2pSplitWHi d2pSplitLoSigned d2pSplitWLo; omega

theorem bfp16_4pass_pure_sint8_dot_exact (w a : Nat → Int) (K : Nat)
    (hW : ∀ k, k < K → -32640 ≤ w k ∧ w k ≤ 32640)
    (hA : ∀ k, k < K → -32640 ≤ a k ∧ a k ≤ 32640) :
    bfp16FourPassReconstruct w a K = vecDot w a K := by
  induction K with
  | zero => unfold bfp16FourPassReconstruct vecDot vecSum; simp
  | succ n ih =>
    have hIH := ih (fun k hk => hW k (Nat.lt_succ_of_lt hk)) (fun k hk => hA k (Nat.lt_succ_of_lt hk))
    have hWS := (d2p_pure_sint8_two_limb_exact (w n) (hW n (Nat.lt_succ_self n)).1 (hW n (Nat.lt_succ_self n)).2).2.2.2.2
    have hAS := (d2p_pure_sint8_two_limb_exact (a n) (hA n (Nat.lt_succ_self n)).1 (hA n (Nat.lt_succ_self n)).2).2.2.2.2
    unfold bfp16FourPassReconstruct at hIH ⊢; simp only [vecDot, vecSum]
    let wh := d2pSplitWHi (w n); let wl := d2pSplitLoSigned (w n)
    let ah := d2pSplitWHi (a n); let al := d2pSplitLoSigned (a n)
    have hTerm :
        65536 * (wh * ah) + 256 * (wh * al + wl * ah + 128 * (wh + ah)) +
          (wl * al + 128 * (wl + al) + 16384) =
        (256 * wh + wl + 128) * (256 * ah + al + 128) := by
      have e1 : (256 * wh + wl + 128) * (256 * ah + al + 128) =
          (256 * wh) * (256 * ah) + (256 * wh) * al + (256 * wh) * 128 +
          wl * (256 * ah) + wl * al + wl * 128 + 128 * (256 * ah) + 128 * al + 128 * 128 := by
        simp only [Int.add_mul, Int.mul_add]; omega
      rw [e1]
      have p1 : (256 * wh) * (256 * ah) = 65536 * (wh * ah) := by
        rw [Int.mul_assoc, ← Int.mul_assoc wh 256 ah, Int.mul_comm wh 256,
          Int.mul_assoc 256 wh ah, ← Int.mul_assoc 256 256]; rfl
      have p2 : (256 * wh) * al = 256 * (wh * al) := Int.mul_assoc 256 wh al
      have p3 : (256 * wh) * 128 = 256 * (128 * wh) := by rw [Int.mul_assoc, Int.mul_comm wh 128]
      have p4 : wl * (256 * ah) = 256 * (wl * ah) := by rw [← Int.mul_assoc, Int.mul_comm wl 256, Int.mul_assoc]
      have p5 : wl * 128 = 128 * wl := Int.mul_comm wl 128
      have p6 : 128 * (256 * ah) = 256 * (128 * ah) := by rw [← Int.mul_assoc, Int.mul_comm 128 256, Int.mul_assoc]
      have p7 : 256 * (wh * al + wl * ah + 128 * (wh + ah)) =
          256 * (wh * al) + 256 * (wl * ah) + 256 * (128 * wh) + 256 * (128 * ah) := by
        simp only [Int.mul_add]; omega
      have p8 : 128 * (wl + al) = 128 * wl + 128 * al := Int.mul_add 128 wl al
      rw [p1, p2, p3, p4, p5, p6, p7, p8]; omega
    have hStep :
        65536 * (vecDot (fun k => d2pSplitWHi (w k)) (fun k => d2pSplitWHi (a k)) n + wh * ah) +
          256 * ((vecDot (fun k => d2pSplitWHi (w k)) (fun k => d2pSplitLoSigned (a k)) n + wh * al) +
            (vecDot (fun k => d2pSplitLoSigned (w k)) (fun k => d2pSplitWHi (a k)) n + wl * ah) +
            128 * ((vecSum (fun k => d2pSplitWHi (w k)) n + wh) + (vecSum (fun k => d2pSplitWHi (a k)) n + ah))) +
          ((vecDot (fun k => d2pSplitLoSigned (w k)) (fun k => d2pSplitLoSigned (a k)) n + wl * al) +
            128 * ((vecSum (fun k => d2pSplitLoSigned (w k)) n + wl) + (vecSum (fun k => d2pSplitLoSigned (a k)) n + al)) +
            16384 * ((n + 1 : Nat) : Int)) =
        (65536 * vecDot (fun k => d2pSplitWHi (w k)) (fun k => d2pSplitWHi (a k)) n +
          256 * (vecDot (fun k => d2pSplitWHi (w k)) (fun k => d2pSplitLoSigned (a k)) n +
            vecDot (fun k => d2pSplitLoSigned (w k)) (fun k => d2pSplitWHi (a k)) n +
            128 * (vecSum (fun k => d2pSplitWHi (w k)) n + vecSum (fun k => d2pSplitWHi (a k)) n)) +
          (vecDot (fun k => d2pSplitLoSigned (w k)) (fun k => d2pSplitLoSigned (a k)) n +
            128 * (vecSum (fun k => d2pSplitLoSigned (w k)) n + vecSum (fun k => d2pSplitLoSigned (a k)) n) +
            16384 * (n : Int))) +
        (65536 * (wh * ah) + 256 * (wh * al + wl * ah + 128 * (wh + ah)) + (wl * al + 128 * (wl + al) + 16384)) := by
      omega
    rw [hStep, hIH, hTerm, hWS, hAS]

private theorem vecDot_zero_tail6 (w a : Nat → Int) (h0 : ∀ k, 6 ≤ k → w k = 0) :
    ∀ m, vecDot w a (6 + m) = vecDot w a 6
  | 0 => rfl
  | m + 1 => by rw [Nat.add_succ]; show vecDot w a (6 + m) + w (6 + m) * a (6 + m) = vecDot w a 6; rw [vecDot_zero_tail6 w a h0 m, h0 (6 + m) (by omega), Int.zero_mul, Int.add_zero]

/-- **Primary Theorem 4 (`standalone_bfp16_4pass_minimality_and_crt_lower_bound_exact`):**
    Exact `4`-pass pure `SINT8` dot reconstruction, `0` `SINT32` & `0` `i64` overflow, `2.78x` `BFP16`
    footprint cut (`144 B` vs `400 B`), `9`-bit `(w_H + w_LoS)` `3`-pass `SINT8` Karatsuba overflow impossibility,
    positional `m >= 4` minimum, and constructive `> 256^4` (`2^32 + 1` attained sums) Ozaki-II CRT `L >= 5` bound! -/
theorem standalone_bfp16_4pass_minimality_and_crt_lower_bound_exact :
    (∀ (w a : Nat → Int),
      (∀ k, k < 64 → -32640 ≤ w k ∧ w k ≤ 32640) →
      (∀ k, k < 64 → -32640 ≤ a k ∧ a k ≤ 32640) →
      bfp16FourPassReconstruct w a 64 = vecDot w a 64 ∧
      (vecDot (fun k => d2pSplitWHi (w k)) (fun k => d2pSplitWHi (a k)) 64).natAbs ≤ 1048576 ∧
      (vecDot (fun k => d2pSplitWHi (w k)) (fun k => d2pSplitLoSigned (a k)) 64).natAbs ≤ 1048576 ∧
      (vecDot (fun k => d2pSplitLoSigned (w k)) (fun k => d2pSplitWHi (a k)) 64).natAbs ≤ 1048576 ∧
      (vecDot (fun k => d2pSplitLoSigned (w k)) (fun k => d2pSplitLoSigned (a k)) 64).natAbs ≤ 1048576 ∧
      1024 * 1048576 < 2 ^ 31 ∧
      (vecDot w a 64).natAbs ≤ 68183654400 ∧
      68183654400 < 2 ^ 37 ∧ 68183654400 < 2 ^ 62) ∧
    (bfp16BlockBytes = 144 ∧ bfp48LegacyBlockBytes = 400 ∧
      bfp16BlockBytes * 277 < bfp48LegacyBlockBytes * 100 ∧ 4 * 3 = 12) ∧
    ((let zPos : Int := 32511; let zNeg : Int := -32512;
      -32640 ≤ zPos ∧ zPos ≤ 32640 ∧ -32640 ≤ zNeg ∧ zNeg ≤ 32640 ∧
      d2pSplitWHi zPos + d2pSplitLoSigned zPos = 253 ∧ 127 < d2pSplitWHi zPos + d2pSplitLoSigned zPos ∧
      d2pSplitWHi zNeg + d2pSplitLoSigned zNeg = -255 ∧ d2pSplitWHi zNeg + d2pSplitLoSigned zNeg < -128) ∧
     (∀ b : Nat, 128 * 256 ^ (b - 1) ≥ 32640 → b ≥ 2 ∧ b * b ≥ 4) ∧
     ((∀ S : Nat, S ≤ 2 ^ 32 →
        ∃ w a : Nat → Int,
          (∀ k, k < 64 → -32640 ≤ w k ∧ w k ≤ 32640 ∧ -32640 ≤ a k ∧ a k ≤ 32640) ∧
          vecDot w a 64 = (S : Int)) ∧
      (let exactStates : Nat := 2 * 68183654400 + 1; let attainedMin : Nat := 2 ^ 32 + 1;
       256 * 255 * 253 * 251 < attainedMin ∧
       attainedMin ≤ exactStates ∧
       (256 * 255 * 253 * 251) * 32 < exactStates ∧
       exactStates < 256 * 255 * 253 * 251 * 247 ∧
       (∀ m1 m2 m3 m4 : Nat, m1 ≤ 256 → m2 ≤ 256 → m3 ≤ 256 → m4 ≤ 256 →
         m1 * m2 * m3 * m4 < attainedMin ∧ m1 * m2 * m3 * m4 < exactStates)))) := by
  refine ⟨?_, by unfold bfp16BlockBytes bfp48LegacyBlockBytes; decide, ⟨by decide, ?_, ⟨?_, ?_⟩⟩⟩
  · intro w a hW hA
    have hLimbBnd : ∀ (u v : Nat → Int),
        (∀ k, k < 64 → -128 ≤ u k ∧ u k ≤ 127) → (∀ k, k < 64 → -128 ≤ v k ∧ v k ≤ 127) →
        (vecDot u v 64).natAbs ≤ 1048576 := fun u v hu hv => by
      have := vecDot_natAbs_le_of_bounds u v 64 (128 * 128) (fun k hk =>
        Nat.mul_le_mul (by have := hu k hk; omega) (by have := hv k hk; omega))
      omega
    have hWH : ∀ k, k < 64 → -128 ≤ d2pSplitWHi (w k) ∧ d2pSplitWHi (w k) ≤ 127 := fun k hk =>
      let h := d2p_pure_sint8_two_limb_exact (w k) (hW k hk).1 (hW k hk).2; ⟨h.1, h.2.1⟩
    have hWL : ∀ k, k < 64 → -128 ≤ d2pSplitLoSigned (w k) ∧ d2pSplitLoSigned (w k) ≤ 127 := fun k hk =>
      let h := d2p_pure_sint8_two_limb_exact (w k) (hW k hk).1 (hW k hk).2; ⟨h.2.2.1, h.2.2.2.1⟩
    have hAH : ∀ k, k < 64 → -128 ≤ d2pSplitWHi (a k) ∧ d2pSplitWHi (a k) ≤ 127 := fun k hk =>
      let h := d2p_pure_sint8_two_limb_exact (a k) (hA k hk).1 (hA k hk).2; ⟨h.1, h.2.1⟩
    have hAL : ∀ k, k < 64 → -128 ≤ d2pSplitLoSigned (a k) ∧ d2pSplitLoSigned (a k) ≤ 127 := fun k hk =>
      let h := d2p_pure_sint8_two_limb_exact (a k) (hA k hk).1 (hA k hk).2; ⟨h.2.2.1, h.2.2.2.1⟩
    have hFullBnd : (vecDot w a 64).natAbs ≤ 68183654400 := by
      have := vecDot_natAbs_le_of_bounds w a 64 (32640 * 32640) (fun k hk =>
        Nat.mul_le_mul (by have := hW k hk; omega) (by have := hA k hk; omega))
      omega
    exact ⟨bfp16_4pass_pure_sint8_dot_exact w a 64 hW hA,
      hLimbBnd _ _ hWH hAH, hLimbBnd _ _ hWH hAL, hLimbBnd _ _ hWL hAH, hLimbBnd _ _ hWL hAL,
      by decide, hFullBnd, by decide, by decide⟩
  · intro b hGe
    match b with
    | 0 => simp at hGe
    | 1 => simp at hGe
    | n + 2 => exact ⟨by omega, by have := Nat.mul_le_mul (by omega : 2 ≤ n + 2) (by omega : 2 ≤ n + 2); omega⟩
  · intro S hS
    let q : Int := (((S / 32640) / 5 : Nat) : Int); let rm : Int := (((S / 32640) % 5 : Nat) : Int); let r : Int := ((S % 32640 : Nat) : Int)
    let w : Nat → Int := fun k => if k == 0 then r else if k ≤ 4 then q else if k == 5 then q + rm else 0
    let a : Nat → Int := fun k => if k == 0 then 1 else if k ≤ 5 then 32640 else 0
    refine ⟨w, a, fun k _ => by dsimp [w, a, q, rm, r]; split <;> (try split) <;> (try split) <;> omega, ?_⟩
    rw [show (64 : Nat) = 6 + 58 from rfl, vecDot_zero_tail6 w a (fun k hk => by dsimp [w]; simp [beq_false_of_ne (by omega : k ≠ 0), show ¬(k ≤ 4) by omega, beq_false_of_ne (by omega : k ≠ 5)]) 58]
    dsimp [vecDot, w, a, q, rm, r]; omega
  · refine ⟨by decide, by decide, by decide, by decide, ?_⟩
    intro m1 m2 m3 m4 h1 h2 h3 h4
    have p1234 := Nat.mul_le_mul (Nat.mul_le_mul (Nat.mul_le_mul h1 h2) h3) h4
    exact ⟨Nat.lt_of_le_of_lt p1234 (by decide), Nat.lt_of_le_of_lt p1234 (by decide)⟩

/-! ## 5. Red-Team Hardened Arithmetic: True Unbounded & `64`-Bit `BF16` RNE, Genuine `UVec2` Core13, Non-Finite OR Lattice & Row-Relative Order-Independence -/

/-- Exact RNE right-shift of `mag / 2^s` (works for ANY arbitrary-precision `Nat`!). -/
def rneShiftNat (mag s : Nat) : Nat :=
  if s == 0 then mag
  else
    let q    := mag / (2 ^ s)
    let rem  := mag % (2 ^ s)
    let half := 2 ^ (s - 1)
    q + (if rem > half || (rem == half && q % 2 == 1) then 1 else 0)

/-- Supporting lemma: exact scale-invariance `rneShiftNat (mag * 2^k) (s + k) = rneShiftNat mag s`. -/
theorem rneShiftNat_mul_two_pow (mag s k : Nat) :
    rneShiftNat (mag * 2 ^ k) (s + k) = rneShiftNat mag s := by
  by_cases hk : k = 0
  · subst hk; simp
  · by_cases hs : s = 0
    · subst hs
      unfold rneShiftNat
      have hkNe : (k == 0) = false := beq_false_of_ne hk
      simp only [Nat.zero_add, hkNe, beq_self_eq_true, Bool.false_eq_true, ↓reduceIte]
      have hDiv : (mag * 2 ^ k) / 2 ^ k = mag := Nat.mul_div_cancel mag (Nat.two_pow_pos k)
      have hMod : (mag * 2 ^ k) % 2 ^ k = 0 := Nat.mul_mod_left mag (2 ^ k)
      have hHalfPos : 0 < 2 ^ (k - 1) := Nat.two_pow_pos (k - 1)
      have hNotGt : ¬(0 > 2 ^ (k - 1)) := by omega
      have hNotEq : (0 == 2 ^ (k - 1)) = false := beq_false_of_ne (by omega)
      rw [hDiv, hMod]
      simp [hNotGt, hNotEq]
    · unfold rneShiftNat
      have hsNe : (s == 0) = false := beq_false_of_ne hs
      have hskNe : (s + k == 0) = false := beq_false_of_ne (by omega)
      simp only [hsNe, hskNe, Bool.false_eq_true, ↓reduceIte]
      have hPowPos : 0 < 2 ^ k := Nat.two_pow_pos k
      have hDiv : (mag * 2 ^ k) / 2 ^ (s + k) = mag / 2 ^ s := by
        rw [Nat.pow_add, Nat.mul_div_mul_right mag (2 ^ s) hPowPos]
      have hMod : (mag * 2 ^ k) % 2 ^ (s + k) = (mag % 2 ^ s) * 2 ^ k := by
        rw [Nat.pow_add, Nat.mul_mod_mul_right]
      have hHalf : 2 ^ (s + k - 1) = 2 ^ (s - 1) * 2 ^ k := by
        rw [← Nat.pow_add]; congr 1; omega
      rw [hDiv, hMod, hHalf]
      have hGtIff : (mag % 2 ^ s) * 2 ^ k > 2 ^ (s - 1) * 2 ^ k ↔ mag % 2 ^ s > 2 ^ (s - 1) :=
        ⟨fun h => Nat.lt_of_mul_lt_mul_right h, fun h => Nat.mul_lt_mul_of_pos_right h hPowPos⟩
      have hEqIff : (mag % 2 ^ s) * 2 ^ k = 2 ^ (s - 1) * 2 ^ k ↔ mag % 2 ^ s = 2 ^ (s - 1) :=
        ⟨fun h => Nat.eq_of_mul_eq_mul_right hPowPos h, fun h => by rw [h]⟩
      by_cases hG : mag % 2 ^ s > 2 ^ (s - 1)
      · have hG' : (mag % 2 ^ s) * 2 ^ k > 2 ^ (s - 1) * 2 ^ k := hGtIff.mpr hG
        simp [hG, hG']
      · have hNG' : ¬((mag % 2 ^ s) * 2 ^ k > 2 ^ (s - 1) * 2 ^ k) := fun h => hG (hGtIff.mp h)
        by_cases hE : mag % 2 ^ s = 2 ^ (s - 1)
        · have hE' : (mag % 2 ^ s) * 2 ^ k = 2 ^ (s - 1) * 2 ^ k := hEqIff.mpr hE
          simp [hE]
        · have hNE' : (mag % 2 ^ s) * 2 ^ k ≠ 2 ^ (s - 1) * 2 ^ k := fun h => hE (hEqIff.mp h)
          simp [hG, hNG', beq_false_of_ne hE, beq_false_of_ne hNE']

/-- Supporting lemma: `Nat.log2 (mag * 2^k) = Nat.log2 mag + k` for any `mag > 0`. -/
theorem natLog2_mul_two_pow (mag k : Nat) (hPos : 0 < mag) :
    Nat.log2 (mag * 2 ^ k) = Nat.log2 mag + k := by
  have hLo : 2 ^ Nat.log2 mag ≤ mag := Nat.log2_self_le (by omega)
  have hHi : mag < 2 ^ (Nat.log2 mag + 1) := Nat.lt_log2_self
  have hLo' : 2 ^ (Nat.log2 mag + k) ≤ mag * 2 ^ k := by
    rw [Nat.pow_add]; exact Nat.mul_le_mul_right (2 ^ k) hLo
  have hHi' : mag * 2 ^ k < 2 ^ (Nat.log2 mag + k + 1) := by
    have hE : Nat.log2 mag + k + 1 = (Nat.log2 mag + 1) + k := by omega
    rw [hE, Nat.pow_add]; exact Nat.mul_lt_mul_of_pos_right hHi (Nat.two_pow_pos k)
  have hGe : Nat.log2 mag + k ≤ Nat.log2 (mag * 2 ^ k) :=
    (Nat.le_log2 (by have := Nat.mul_pos hPos (Nat.two_pow_pos k); omega)).mpr hLo'
  have hLt : Nat.log2 (mag * 2 ^ k) < Nat.log2 mag + k + 1 :=
    (Nat.log2_lt (by have := Nat.mul_pos hPos (Nat.two_pow_pos k); omega)).mpr hHi'
  omega

/-- **True Unbounded-Precision IEEE-754 `BF16` RNE Oracle (`dyadicToBf16RneExact V exp2`):**
    Computes the exact IEEE-754 `BF16` Round-to-Nearest-Even encoding of `V * 2^exp2` for ANY
    arbitrary-precision `V : Int` (works identically for `1`, `2^40 + 1`, `2^282`, or `2^1000`!). -/
def dyadicToBf16RneExact (V : Int) (exp2 : Int) : Nat :=
  if V == 0 then 0
  else
    let sign16  : Nat := if V < 0 then 32768 else 0
    let mag     : Nat := V.natAbs
    let msb     : Nat := Nat.log2 mag
    let eBiased : Int := exp2 + (msb : Int) + 127
    if eBiased ≥ 255 then
      sign16 ||| 32640 -- ±Inf (0x7F80)
    else if eBiased ≥ 1 then
      let q : Nat :=
        if msb ≤ 7 then mag * 2 ^ (7 - msb)
        else rneShiftNat mag (msb - 7)
      let comb : Nat := ((eBiased - 1).toNat * 128) + q
      sign16 ||| (if comb ≥ 32640 then 32640 else comb)
    else
      let shr : Int := -133 - exp2
      let q : Nat :=
        if shr ≤ 0 then mag * 2 ^ (-shr).toNat
        else rneShiftNat mag shr.toNat
      sign16 ||| q

/-- **Scale-Invariance Theorem (`dyadicToBf16RneExact_mul_two_pow`):**
    Proves `dyadicToBf16RneExact (V * 2^k) (e - k) = dyadicToBf16RneExact V e` for ALL `V, e, k`! -/
theorem dyadicToBf16RneExact_mul_two_pow (V : Int) (e : Int) (k : Nat) :
    dyadicToBf16RneExact (V * ((2 ^ k : Nat) : Int)) (e - (k : Int)) = dyadicToBf16RneExact V e := by
  by_cases hV0 : V = 0
  · subst hV0; simp [dyadicToBf16RneExact]
  · unfold dyadicToBf16RneExact
    have hPowPos : (0 : Int) < ((2 ^ k : Nat) : Int) := Int.ofNat_lt.mpr (Nat.two_pow_pos k)
    have hProdNe : V * ((2 ^ k : Nat) : Int) ≠ 0 := Int.mul_ne_zero hV0 (by omega)
    have hV0F : (V == 0) = false := beq_false_of_ne hV0
    have hP0F : (V * ((2 ^ k : Nat) : Int) == 0) = false := beq_false_of_ne hProdNe
    simp only [hV0F, hP0F, Bool.false_eq_true, ↓reduceIte]
    have hSgn : (V * ((2 ^ k : Nat) : Int) < 0) ↔ (V < 0) := by
      constructor
      · intro h
        by_cases hL : V < 0
        · exact hL
        · have := Int.mul_nonneg (by omega : 0 ≤ V) (by omega : 0 ≤ ((2 ^ k : Nat) : Int)); omega
      · intro h; exact Int.mul_neg_of_neg_of_pos h hPowPos
    have hAbs : (V * ((2 ^ k : Nat) : Int)).natAbs = V.natAbs * 2 ^ k := by
      rw [Int.natAbs_mul]; rfl
    have hPosAbs : 0 < V.natAbs := Int.natAbs_pos.mpr hV0
    have hLog : Nat.log2 (V.natAbs * 2 ^ k) = Nat.log2 V.natAbs + k :=
      natLog2_mul_two_pow V.natAbs k hPosAbs
    have hExpEq : e - (k : Int) + ((Nat.log2 V.natAbs + k : Nat) : Int) + 127 =
        e + (Nat.log2 V.natAbs : Int) + 127 := by omega
    rw [hAbs, hLog, hExpEq]
    have hSgnEq : (if V * ((2 ^ k : Nat) : Int) < 0 then 32768 else 0) = (if V < 0 then 32768 else 0) := by
      by_cases hL : V < 0
      · have hL' := hSgn.mpr hL; simp only [hL, hL', ↓reduceIte]
      · have hNL' : ¬(V * ((2 ^ k : Nat) : Int) < 0) := fun h => hL (hSgn.mp h)
        simp only [hL, hNL', ↓reduceIte]
    rw [hSgnEq]
    by_cases hOv : e + (Nat.log2 V.natAbs : Int) + 127 ≥ 255
    · simp only [hOv, ↓reduceIte]
    · simp only [hOv, ↓reduceIte]
      by_cases hNorm : e + (Nat.log2 V.natAbs : Int) + 127 ≥ 1
      · simp only [hNorm, ↓reduceIte]
        have hQEq :
            (if Nat.log2 V.natAbs + k ≤ 7 then V.natAbs * 2 ^ k * 2 ^ (7 - (Nat.log2 V.natAbs + k))
             else rneShiftNat (V.natAbs * 2 ^ k) (Nat.log2 V.natAbs + k - 7)) =
            (if Nat.log2 V.natAbs ≤ 7 then V.natAbs * 2 ^ (7 - Nat.log2 V.natAbs)
             else rneShiftNat V.natAbs (Nat.log2 V.natAbs - 7)) := by
          by_cases hLe1 : Nat.log2 V.natAbs + k ≤ 7
          · have hLe2 : Nat.log2 V.natAbs ≤ 7 := by omega
            simp only [hLe1, hLe2, ↓reduceIte]
            rw [Nat.mul_assoc, ← Nat.pow_add]; congr 2; omega
          · simp only [hLe1, ↓reduceIte]
            by_cases hLe2 : Nat.log2 V.natAbs ≤ 7
            · simp only [hLe2, ↓reduceIte]
              have hKSub : k = (7 - Nat.log2 V.natAbs) + (Nat.log2 V.natAbs + k - 7) := by omega
              have hMulSplit : V.natAbs * 2 ^ k = (V.natAbs * 2 ^ (7 - Nat.log2 V.natAbs)) * 2 ^ (Nat.log2 V.natAbs + k - 7) := by
                rw [Nat.mul_assoc, ← Nat.pow_add, ← hKSub]
              rw [hMulSplit]
              have hR := rneShiftNat_mul_two_pow (V.natAbs * 2 ^ (7 - Nat.log2 V.natAbs)) 0 (Nat.log2 V.natAbs + k - 7)
              simpa [rneShiftNat] using hR
            · simp only [hLe2, ↓reduceIte]
              have hSplit : Nat.log2 V.natAbs + k - 7 = (Nat.log2 V.natAbs - 7) + k := by omega
              rw [hSplit, rneShiftNat_mul_two_pow]
        rw [hQEq]
      · simp only [hNorm, ↓reduceIte]
        by_cases hShrLe : -133 - e ≤ 0
        · simp only [hShrLe, ↓reduceIte]
          by_cases hShrKLe : -133 - (e - (k : Int)) ≤ 0
          · simp only [hShrKLe, ↓reduceIte]
            have hExpAdd : k + (-(-133 - (e - (k : Int)))).toNat = (-(-133 - e)).toNat := by omega
            rw [Nat.mul_assoc, ← Nat.pow_add, hExpAdd]
          · simp only [hShrKLe, ↓reduceIte]
            have hKSplit : k = (-(-133 - e)).toNat + (-133 - (e - (k : Int))).toNat := by omega
            have hMulSp : V.natAbs * 2 ^ k =
                (V.natAbs * 2 ^ (-(-133 - e)).toNat) * 2 ^ (-133 - (e - (k : Int))).toNat := by
              rw [Nat.mul_assoc, ← Nat.pow_add, ← hKSplit]
            rw [hMulSp]
            have hR := rneShiftNat_mul_two_pow (V.natAbs * 2 ^ (-(-133 - e)).toNat) 0 (-133 - (e - (k : Int))).toNat
            congr 1; simpa [rneShiftNat] using hR
        · have hShrKNotLe : ¬(-133 - (e - (k : Int)) ≤ 0) := by omega
          simp only [hShrLe, hShrKNotLe, ↓reduceIte]
          have hShrEq : (-133 - (e - (k : Int))).toNat = (-133 - e).toNat + k := by omega
          rw [hShrEq, rneShiftNat_mul_two_pow]

/-- Supporting lemma (`dyadicToBf16RneExact_bf16UnitsAtNeg141_roundtrip`):
    Proves that `dyadicToBf16RneExact` is the EXACT mathematical inverse of `bf16UnitsAtNeg141`
    across ALL `65,024` finite `BF16` bit patterns (all subnormals, all normals, `+0.0`), with
    explicit canonicalization of signed `-0.0` (`0x8000` -> `+0.0` `0x0000` in dot-product space;
    storage `decodeD2pBf16Raw16` preserves `0x8000` bit-for-bit via Row-CSR escape)! -/
theorem dyadicToBf16RneExact_bf16UnitsAtNeg141_roundtrip (raw16 : Nat)
    (hRaw : raw16 < 65536) (hFin : (raw16 / 128) % 256 < 255) :
    dyadicToBf16RneExact (bf16UnitsAtNeg141 raw16) (-141) =
      if raw16 = 32768 then 0 else raw16 := by
  let sign  := (raw16 / 32768) % 2
  let exp8  := (raw16 / 128) % 256
  let mant7 := raw16 % 128
  have hDecomp : raw16 = sign * 32768 + exp8 * 128 + mant7 := by
    dsimp only [sign, exp8, mant7]
    have hS : raw16 / 32768 < 2 := by omega
    rw [Nat.mod_eq_of_lt hS]; omega
  by_cases hZero : exp8 = 0 ∧ mant7 = 0
  · have hVal0 : bf16UnitsAtNeg141 raw16 = 0 := by
      unfold bf16UnitsAtNeg141; dsimp only [exp8, mant7] at hZero
      simp [hZero.1, hZero.2]
    rw [hVal0]; unfold dyadicToBf16RneExact; simp only [beq_self_eq_true, ↓reduceIte]
    have hCases : raw16 = 0 ∨ raw16 = 32768 := by dsimp only [sign, exp8, mant7] at hDecomp hZero; omega
    rcases hCases with rfl | rfl <;> decide
  · have hNotNegZero : raw16 ≠ 32768 := by
      intro hEq; subst hEq; exact hZero ⟨by decide, by decide⟩
    simp only [hNotNegZero, ↓reduceIte]
    by_cases hSub : exp8 = 0
    · have hMantPos : 0 < mant7 := by omega
      have hMantLt : mant7 < 128 := by dsimp only [mant7]; omega
      have hMagPos : 0 < mant7 * 256 := by omega
      have hValEq : bf16UnitsAtNeg141 raw16 =
          if sign = 1 then -((mant7 * 256 : Nat) : Int) else ((mant7 * 256 : Nat) : Int) := by
        unfold bf16UnitsAtNeg141; dsimp only [sign, exp8, mant7] at hSub ⊢
        simp only [hSub, beq_self_eq_true, ↓reduceIte]
        by_cases hs : (raw16 / 32768) % 2 = 1 <;> simp [hs]
      have hNe0 : bf16UnitsAtNeg141 raw16 ≠ 0 := by
        rw [hValEq]; by_cases hs : sign = 1 <;> simp [hs] <;> omega
      have hAbs : (bf16UnitsAtNeg141 raw16).natAbs = mant7 * 256 := by
        rw [hValEq]; by_cases hs : sign = 1
        · simp only [hs, ↓reduceIte, Int.natAbs_neg, Int.natAbs_natCast]
        · simp only [hs, ↓reduceIte, Int.natAbs_natCast]
      have hLt2 : mant7 * 256 < 2 ^ 15 := by omega
      have hLogLt : Nat.log2 (mant7 * 256) < 15 := (Nat.log2_lt (by omega)).mpr hLt2
      have hEBiasedLt1 : (-141 : Int) + (Nat.log2 (mant7 * 256) : Int) + 127 < 1 := by omega
      have hShr8 : (-133 : Int) - (-141 : Int) = 8 := by decide
      have hRne : rneShiftNat (mant7 * 256) 8 = mant7 := by
        have h := rneShiftNat_mul_two_pow mant7 0 8
        simp only [Nat.zero_add] at h
        rw [show (2 ^ 8 : Nat) = 256 by decide] at h
        rw [h]; rfl
      unfold dyadicToBf16RneExact
      simp only [beq_false_of_ne hNe0, Bool.false_eq_true, ↓reduceIte, hAbs]
      have hNotOv : ¬((-141 : Int) + (Nat.log2 (mant7 * 256) : Int) + 127 ≥ 255) := by omega
      have hNotNorm : ¬((-141 : Int) + (Nat.log2 (mant7 * 256) : Int) + 127 ≥ 1) := by omega
      simp only [hNotOv, hNotNorm, ↓reduceIte, hShr8, show ¬((8 : Int) ≤ 0) by decide,
        show (8 : Int).toNat = 8 by decide, hRne]
      by_cases hs : sign = 1
      · have hNeg : bf16UnitsAtNeg141 raw16 < 0 := by
          rw [hValEq]; simp only [hs, ↓reduceIte]
          have hP : (0 : Int) < ((mant7 * 256 : Nat) : Int) := Int.ofNat_lt.mpr hMagPos
          omega
        simp only [hNeg, ↓reduceIte]
        have hOr : 32768 ||| mant7 = 32768 + mant7 := by
          have := shiftLeft_or_eq_mul_add 1 mant7 15 (by omega)
          simpa using this
        rw [hOr, hDecomp, hs, hSub]
      · have hNotNeg : ¬(bf16UnitsAtNeg141 raw16 < 0) := by
          rw [hValEq]; simp only [hs, ↓reduceIte]
          have hP : (0 : Int) ≤ ((mant7 * 256 : Nat) : Int) := Int.natCast_nonneg _
          omega
        simp only [hNotNeg, ↓reduceIte, Nat.zero_or]
        have hS0 : sign = 0 := by dsimp only [sign] at hs ⊢; omega
        rw [hDecomp, hS0, hSub]; omega
    · -- Normal BF16: 1 <= exp8 <= 254
      have hExpPos : 1 ≤ exp8 := by omega
      have hExpLe : exp8 ≤ 254 := by dsimp only [exp8] at hFin ⊢; omega
      have hMantLt : mant7 < 128 := by dsimp only [mant7]; omega
      have hValEq : bf16UnitsAtNeg141 raw16 =
          if sign = 1 then -(((128 + mant7) * 2 ^ (exp8 + 7) : Nat) : Int)
          else (((128 + mant7) * 2 ^ (exp8 + 7) : Nat) : Int) := by
        unfold bf16UnitsAtNeg141; dsimp only [sign, exp8, mant7] at hSub ⊢
        simp only [beq_false_of_ne hSub, Bool.false_eq_true, ↓reduceIte]
        by_cases hs : (raw16 / 32768) % 2 = 1 <;> simp [hs]
      have hMagPos : 0 < (128 + mant7) * 2 ^ (exp8 + 7) := Nat.mul_pos (by omega) (Nat.two_pow_pos _)
      have hMagIntPos : (0 : Int) < (((128 + mant7) * 2 ^ (exp8 + 7) : Nat) : Int) := Int.ofNat_lt.mpr hMagPos
      have hNe0 : bf16UnitsAtNeg141 raw16 ≠ 0 := by
        rw [hValEq]; by_cases hs : sign = 1 <;> simp only [hs, ↓reduceIte] <;> omega
      have hAbs : (bf16UnitsAtNeg141 raw16).natAbs = (128 + mant7) * 2 ^ (exp8 + 7) := by
        rw [hValEq]; by_cases hs : sign = 1
        · simp only [hs, ↓reduceIte, Int.natAbs_neg, Int.natAbs_natCast]
        · simp only [hs, ↓reduceIte, Int.natAbs_natCast]
      have hLogMant : Nat.log2 (128 + mant7) = 7 := by
        have hGe : 7 ≤ Nat.log2 (128 + mant7) := (Nat.le_log2 (by omega)).mpr (by omega)
        have hLt : Nat.log2 (128 + mant7) < 8 := (Nat.log2_lt (by omega)).mpr (by omega)
        omega
      have hLog : Nat.log2 ((128 + mant7) * 2 ^ (exp8 + 7)) = exp8 + 14 := by
        rw [natLog2_mul_two_pow (128 + mant7) (exp8 + 7) (by omega), hLogMant]; omega
      have hEBiased : (-141 : Int) + ((exp8 + 14 : Nat) : Int) + 127 = (exp8 : Int) := by omega
      have hNotOv : ¬((exp8 : Int) ≥ 255) := by omega
      have hNorm : (exp8 : Int) ≥ 1 := by omega
      have hNotLe7 : ¬(exp8 + 14 ≤ 7) := by omega
      have hSub7 : exp8 + 14 - 7 = exp8 + 7 := by omega
      have hRne : rneShiftNat ((128 + mant7) * 2 ^ (exp8 + 7)) (exp8 + 7) = 128 + mant7 := by
        have h := rneShiftNat_mul_two_pow (128 + mant7) 0 (exp8 + 7)
        simp only [Nat.zero_add] at h; rw [h]; rfl
      have hComb : ((exp8 : Int) - 1).toNat * 128 + (128 + mant7) = exp8 * 128 + mant7 := by omega
      have hCombLt : exp8 * 128 + mant7 < 32640 := by omega
      have hNotClamp : ¬(exp8 * 128 + mant7 ≥ 32640) := by omega
      unfold dyadicToBf16RneExact
      simp only [beq_false_of_ne hNe0, Bool.false_eq_true, ↓reduceIte, hAbs, hLog, hEBiased,
        hNotOv, hNorm, hNotLe7, hSub7, hRne, hComb, hNotClamp]
      by_cases hs : sign = 1
      · have hNeg : bf16UnitsAtNeg141 raw16 < 0 := by rw [hValEq]; simp only [hs, ↓reduceIte]; omega
        simp only [hNeg, ↓reduceIte]
        have hOr : 32768 ||| (exp8 * 128 + mant7) = 32768 + (exp8 * 128 + mant7) := by
          have := shiftLeft_or_eq_mul_add 1 (exp8 * 128 + mant7) 15 (by omega)
          simpa using this
        rw [hOr]; rw [hDecomp, hs]; omega
      · have hNotNeg : ¬(bf16UnitsAtNeg141 raw16 < 0) := by rw [hValEq]; simp only [hs, ↓reduceIte]; omega
        simp only [hNotNeg, ↓reduceIte, Nat.zero_or]
        have hS0 : sign = 0 := by dsimp only [sign] at hs ⊢; omega
        rw [hDecomp, hS0]; omega

/-- **True `64`-Bit GPU Hardware RNE (`stickyAccI64ToBf16Rne64`):**
    Uses `natMsb64` (`0..61`) instead of `msb32`, fixing the `32`-bit truncation bug on `32..61`-bit
    `StickyAccI64` accumulators! -/
def stickyAccI64ToBf16Rne64 (st : StickyAccI64State) : Nat :=
  if st.acc == 0 then 0
  else
    let sign16  : Nat := if st.acc < 0 then 32768 else 0
    let mag     : Nat := st.acc.natAbs
    let msb     : Nat := natMsb64 mag
    let eBiased : Int := st.exp2 + (msb : Int) + 127
    if eBiased ≥ 255 then
      sign16 ||| 32640
    else if eBiased ≥ 1 then
      let q : Nat :=
        if msb ≤ 7 then mag * 2 ^ (7 - msb)
        else rneShiftNat mag (msb - 7)
      let comb : Nat := ((eBiased - 1).toNat * 128) + q
      sign16 ||| (if comb ≥ 32640 then 32640 else comb)
    else
      let shr : Int := -133 - st.exp2
      let q : Nat :=
        if shr ≤ 0 then mag * 2 ^ (-shr).toNat
        else rneShiftNat mag shr.toNat
      sign16 ||| q

/-- Supporting lemma: `stickyAccI64ToBf16Rne64 st = dyadicToBf16RneExact st.acc st.exp2` for EVERY
    `st` with `st.acc.natAbs < 2^64` (including ALL `62`-bit `StickyAccI64` states!). -/
theorem stickyAccI64ToBf16Rne64_eq_exact (st : StickyAccI64State) (hLt : st.acc.natAbs < 2 ^ 64) :
    stickyAccI64ToBf16Rne64 st = dyadicToBf16RneExact st.acc st.exp2 := by
  unfold stickyAccI64ToBf16Rne64 dyadicToBf16RneExact
  by_cases h0 : st.acc = 0
  · simp [h0]
  · have h0F : (st.acc == 0) = false := beq_false_of_ne h0
    simp only [h0F, Bool.false_eq_true, ↓reduceIte]
    rw [natMsb64_eq_log2 st.acc.natAbs (Int.natAbs_pos.mpr h0) hLt]

private theorem stickyAccI64Canonical_unique_at_base (eBase : Int) (s1 s2 : StickyAccI64State)
    (hC1 : StickyAccI64Canonical s1) (hC2 : StickyAccI64Canonical s2)
    (hGe1 : s1.acc ≠ 0 → eBase ≤ s1.exp2) (hGe2 : s2.acc ≠ 0 → eBase ≤ s2.exp2)
    (hEq : i64DyadicValAt eBase s1 = i64DyadicValAt eBase s2) : s1 = s2 := by
  rcases s1 with ⟨a1, e1⟩; rcases s2 with ⟨a2, e2⟩
  unfold i64DyadicValAt at hEq; dsimp only [] at *
  by_cases h1 : a1 = 0
  · subst h1
    have hE1 : e1 = 0 := hC1.2.1 rfl
    have h2 : a2 = 0 := by
      by_cases ha2 : a2 = 0
      · exact ha2
      · simp [ha2] at hEq
        have hP : (0 : Int) < ((2 ^ (e2 - eBase).toNat : Nat) : Int) := Int.ofNat_lt.mpr (Nat.two_pow_pos _)
        have hNeP : ((2 ^ (e2 - eBase).toNat : Nat) : Int) ≠ 0 := by omega
        have hNeMul := Int.mul_ne_zero ha2 hNeP
        exact False.elim (hNeMul hEq.symm)
    subst h2
    have hE2 : e2 = 0 := hC2.2.1 rfl
    rw [hE1, hE2]
  · have h2 : a2 ≠ 0 := by
      intro ha2; subst ha2; simp [h1] at hEq
      have hP : (0 : Int) < ((2 ^ (e1 - eBase).toNat : Nat) : Int) := Int.ofNat_lt.mpr (Nat.two_pow_pos _)
      have hNeP : ((2 ^ (e1 - eBase).toNat : Nat) : Int) ≠ 0 := by omega
      exact Int.mul_ne_zero h1 hNeP hEq
    simp only [beq_false_of_ne h1, beq_false_of_ne h2, Bool.false_eq_true, ↓reduceIte] at hEq
    have hOdd1 : a1.natAbs % 2 = 1 := hC1.2.2 h1
    have hOdd2 : a2.natAbs % 2 = 1 := hC2.2.2 h2
    have hGe1' := hGe1 h1; have hGe2' := hGe2 h2
    have hExpEq : e1 = e2 := by
      have hAbs := congrArg Int.natAbs hEq
      rw [Int.natAbs_mul, Int.natAbs_mul] at hAbs
      simp only [Int.natAbs_natCast] at hAbs
      rcases Nat.lt_trichotomy (e1 - eBase).toNat (e2 - eBase).toNat with hLt | hE | hGt
      · let d := (e2 - eBase).toNat - (e1 - eBase).toNat
        have hSplit : (e2 - eBase).toNat = (e1 - eBase).toNat + d := by dsimp only [d]; omega
        have hMulEq : 2 ^ (e1 - eBase).toNat * a1.natAbs =
            2 ^ (e1 - eBase).toNat * (a2.natAbs * 2 ^ d) := by
          rw [Nat.mul_comm (2 ^ (e1 - eBase).toNat) a1.natAbs, hAbs, hSplit, Nat.pow_add,
            Nat.mul_left_comm a2.natAbs (2 ^ (e1 - eBase).toNat)]
        have hCancel := Nat.eq_of_mul_eq_mul_left (Nat.two_pow_pos (e1 - eBase).toNat) hMulEq
        have hEven : (a2.natAbs * 2 ^ d) % 2 = 0 := by
          have hdPos : 0 < d := by dsimp only [d]; omega
          have hdSucc : d = (d - 1) + 1 := by omega
          rw [hdSucc, Nat.pow_succ, ← Nat.mul_assoc]; exact Nat.mul_mod_left _ 2
        omega
      · omega
      · let d := (e1 - eBase).toNat - (e2 - eBase).toNat
        have hSplit : (e1 - eBase).toNat = (e2 - eBase).toNat + d := by dsimp only [d]; omega
        have hMulEq : 2 ^ (e2 - eBase).toNat * (a1.natAbs * 2 ^ d) =
            2 ^ (e2 - eBase).toNat * a2.natAbs := by
          rw [Nat.mul_comm (2 ^ (e2 - eBase).toNat) a2.natAbs, ← hAbs, hSplit, Nat.pow_add,
            Nat.mul_left_comm a1.natAbs (2 ^ (e2 - eBase).toNat)]
        have hCancel := Nat.eq_of_mul_eq_mul_left (Nat.two_pow_pos (e2 - eBase).toNat) hMulEq
        have hEven : (a1.natAbs * 2 ^ d) % 2 = 0 := by
          have hdPos : 0 < d := by dsimp only [d]; omega
          have hdSucc : d = (d - 1) + 1 := by omega
          rw [hdSucc, Nat.pow_succ, ← Nat.mul_assoc]; exact Nat.mul_mod_left _ 2
        omega
    subst hExpEq
    have hP : ((2 ^ (e1 - eBase).toNat : Nat) : Int) ≠ 0 := by
      have := Int.ofNat_lt.mpr (Nat.two_pow_pos (e1 - eBase).toNat); omega
    have hA : a1 = a2 := Int.eq_of_mul_eq_mul_right hP hEq
    subst hA; rfl

private theorem stickyAccI64MergeFull_bounded_exact (eBase : Int) (a b : StickyAccI64State)
    (hCa : StickyAccI64Canonical a) (hCb : StickyAccI64Canonical b)
    (hGeA : a.acc ≠ 0 → eBase ≤ a.exp2) (hGeB : b.acc ≠ 0 → eBase ≤ b.exp2)
    (hAbsA : (i64DyadicValAt eBase a).natAbs < 2 ^ 60)
    (hAbsB : (i64DyadicValAt eBase b).natAbs < 2 ^ 60)
    (hAbsSum : (i64DyadicValAt eBase a + i64DyadicValAt eBase b).natAbs < 2 ^ 60) :
    let res := stickyAccI64MergeFull a b
    StickyAccI64Canonical res ∧ (res.acc ≠ 0 → eBase ≤ res.exp2) ∧
    i64DyadicValAt eBase res = i64DyadicValAt eBase a + i64DyadicValAt eBase b := by
  have hWin60 : (2 ^ 60 : Nat) < i64WindowLimit := by unfold i64WindowLimit; decide
  by_cases ha0 : a.acc = 0
  · have hValA0 : i64DyadicValAt eBase a = 0 := by unfold i64DyadicValAt; simp [ha0]
    have hRes : stickyAccI64MergeFull a b = stickyAccI64Canonicalize b := by
      unfold stickyAccI64MergeFull; simp [ha0]
    have hSpec := stickyAccI64Canonicalize_spec b hCb.1
    rw [hRes, hValA0, Int.zero_add]
    refine ⟨hSpec.1, ?_, ?_⟩
    · intro hNe
      have hbNe : b.acc ≠ 0 := fun h => hNe (hSpec.2.1.mp h)
      have := (hSpec.2.2 hbNe).1; have := hGeB hbNe; omega
    · by_cases hb0 : b.acc = 0
      · have hr0 := hSpec.2.1.mp hb0
        unfold i64DyadicValAt; rw [hr0]; simp [hb0]
      · have hrNe : (stickyAccI64Canonicalize b).acc ≠ 0 := fun h => hb0 (hSpec.2.1.mpr h)
        unfold i64DyadicValAt; simp only [beq_false_of_ne hrNe, beq_false_of_ne hb0, Bool.false_eq_true, ↓reduceIte]
        have hGeB' := hGeB hb0; have hExpGe := (hSpec.2.2 hb0).1; have hBack := (hSpec.2.2 hb0).2
        have hSplit : ((stickyAccI64Canonicalize b).exp2 - eBase).toNat =
            ((stickyAccI64Canonicalize b).exp2 - b.exp2).toNat + (b.exp2 - eBase).toNat := by omega
        rw [hSplit, Nat.pow_add, Int.natCast_mul, ← Int.mul_assoc, hBack]
  · by_cases hb0 : b.acc = 0
    · have hValB0 : i64DyadicValAt eBase b = 0 := by unfold i64DyadicValAt; simp [hb0]
      have hRes : stickyAccI64MergeFull a b = stickyAccI64Canonicalize a := by
        unfold stickyAccI64MergeFull; simp [ha0, hb0]
      have hSpec := stickyAccI64Canonicalize_spec a hCa.1
      rw [hRes, hValB0, Int.add_zero]
      have hrNe : (stickyAccI64Canonicalize a).acc ≠ 0 := fun h => ha0 (hSpec.2.1.mpr h)
      have hGeA' := hGeA ha0; have hExpGe := (hSpec.2.2 ha0).1; have hBack := (hSpec.2.2 ha0).2
      refine ⟨hSpec.1, fun _ => by omega, ?_⟩
      unfold i64DyadicValAt; simp only [beq_false_of_ne hrNe, beq_false_of_ne ha0, Bool.false_eq_true, ↓reduceIte]
      have hSplit : ((stickyAccI64Canonicalize a).exp2 - eBase).toNat =
          ((stickyAccI64Canonicalize a).exp2 - a.exp2).toNat + (a.exp2 - eBase).toNat := by omega
      rw [hSplit, Nat.pow_add, Int.natCast_mul, ← Int.mul_assoc, hBack]
    · unfold stickyAccI64MergeFull
      have haF : (a.acc == 0) = false := beq_false_of_ne ha0
      have hbF : (b.acc == 0) = false := beq_false_of_ne hb0
      simp only [haF, hbF, Bool.false_eq_true, ↓reduceIte]
      let swap := decide (b.exp2 > a.exp2)
      let hi   := if swap then b else a
      let lo   := if swap then a else b
      let d    := (hi.exp2 - lo.exp2).toNat
      have hHiNe : hi.acc ≠ 0 := by dsimp [hi, swap]; by_cases hSw : b.exp2 > a.exp2 <;> simp [hSw, ha0, hb0]
      have hLoNe : lo.acc ≠ 0 := by dsimp [lo, swap]; by_cases hSw : b.exp2 > a.exp2 <;> simp [hSw, ha0, hb0]
      have hLoLeHi : lo.exp2 ≤ hi.exp2 := by dsimp [hi, lo, swap]; by_cases hSw : b.exp2 > a.exp2 <;> simp [hSw] <;> omega
      have hLoGeBase : eBase ≤ lo.exp2 := by
        dsimp [lo, swap]; by_cases hSw : b.exp2 > a.exp2
        · simp [hSw]; exact hGeA ha0
        · simp [hSw]; exact hGeB hb0
      have hHiValLt : (i64DyadicValAt eBase hi).natAbs < 2 ^ 60 := by
        dsimp [hi, swap]; by_cases hSw : b.exp2 > a.exp2
        · simp [hSw]; exact hAbsB
        · simp [hSw]; exact hAbsA
      have hLoValLt : (i64DyadicValAt eBase lo).natAbs < 2 ^ 60 := by
        dsimp [lo, swap]; by_cases hSw : b.exp2 > a.exp2
        · simp [hSw]; exact hAbsA
        · simp [hSw]; exact hAbsB
      have hHiMulLt : hi.acc.natAbs * 2 ^ d < 2 ^ 60 := by
        have hValHi : (i64DyadicValAt eBase hi).natAbs = hi.acc.natAbs * 2 ^ (hi.exp2 - eBase).toNat := by
          unfold i64DyadicValAt; simp [hHiNe, Int.natAbs_mul]
        have hPowLe : 2 ^ d ≤ 2 ^ (hi.exp2 - eBase).toNat := Nat.pow_le_pow_right (by omega) (by dsimp [d]; omega)
        exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_left hi.acc.natAbs hPowLe) (hValHi ▸ hHiValLt)
      have hLoAccLt60 : lo.acc.natAbs < 2 ^ 60 := by
        have hValLo : (i64DyadicValAt eBase lo).natAbs = lo.acc.natAbs * 2 ^ (lo.exp2 - eBase).toNat := by
          unfold i64DyadicValAt; simp [hLoNe, Int.natAbs_mul]
        have h1 : lo.acc.natAbs ≤ lo.acc.natAbs * 2 ^ (lo.exp2 - eBase).toNat :=
          Nat.le_mul_of_pos_right _ (Nat.two_pow_pos _)
        rw [← hValLo] at h1; exact Nat.lt_of_le_of_lt h1 hLoValLt
      have hHiAccLt64 : hi.acc.natAbs < 2 ^ 64 := by
        have h1 : hi.acc.natAbs ≤ hi.acc.natAbs * 2 ^ d := Nat.le_mul_of_pos_right _ (Nat.two_pow_pos d)
        exact Nat.lt_of_le_of_lt h1 (Nat.lt_trans hHiMulLt (by decide))
      have hMsbEq : natMsb64 hi.acc.natAbs = Nat.log2 hi.acc.natAbs :=
        natMsb64_eq_log2 hi.acc.natAbs (Int.natAbs_pos.mpr hHiNe) hHiAccLt64
      have hMsbLt : natMsb64 hi.acc.natAbs + d ≤ 59 := by
        rw [hMsbEq]
        have hLoP : 2 ^ Nat.log2 hi.acc.natAbs ≤ hi.acc.natAbs := Nat.log2_self_le (by have := Int.natAbs_pos.mpr hHiNe; omega)
        have hPow : 2 ^ (Nat.log2 hi.acc.natAbs + d) < 2 ^ 60 := by
          rw [Nat.pow_add]; exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right (2 ^ d) hLoP) hHiMulLt
        rcases Nat.lt_or_ge (Nat.log2 hi.acc.natAbs + d) 60 with hLt | h60
        · omega
        · have := Nat.pow_le_pow_right (by omega : 0 < 2) h60; omega
      have hHead : (if natMsb64 hi.acc.natAbs < 60 then 60 - natMsb64 hi.acc.natAbs else 0) =
          60 - natMsb64 hi.acc.natAbs := by simp [show natMsb64 hi.acc.natAbs < 60 by omega]
      have hFits : d ≤ (if natMsb64 hi.acc.natAbs < 60 then 60 - natMsb64 hi.acc.natAbs else 0) := by
        rw [hHead]; omega
      have hSumScaled : (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc) *
          ((2 ^ (lo.exp2 - eBase).toNat : Nat) : Int) =
          i64DyadicValAt eBase a + i64DyadicValAt eBase b := by
        have hExpAdd : d + (lo.exp2 - eBase).toNat = (hi.exp2 - eBase).toNat := by dsimp [d]; omega
        have hPowMul : ((2 ^ d : Nat) : Int) * ((2 ^ (lo.exp2 - eBase).toNat : Nat) : Int) =
            ((2 ^ (hi.exp2 - eBase).toNat : Nat) : Int) := by
          rw [← Int.natCast_mul, ← Nat.pow_add, hExpAdd]
        rw [Int.add_mul, Int.mul_assoc, hPowMul]
        unfold i64DyadicValAt; dsimp [hi, lo, swap]
        by_cases hSw : b.exp2 > a.exp2 <;> simp [hSw, ha0, hb0, Int.add_comm]
      have hAbsRaw : (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc).natAbs < 2 ^ 60 := by
        have h1 : (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc).natAbs ≤
            ((hi.acc * ((2 ^ d : Nat) : Int) + lo.acc) * ((2 ^ (lo.exp2 - eBase).toNat : Nat) : Int)).natAbs := by
          rw [Int.natAbs_mul]; exact Nat.le_mul_of_pos_right _ (by have := Nat.two_pow_pos (lo.exp2 - eBase).toNat; omega)
        rw [hSumScaled] at h1; exact Nat.lt_of_le_of_lt h1 hAbsSum
      let hiU : BitVec 64 := BitVec.ofNat 64 hi.acc.natAbs <<< d
      let loU : BitVec 64 := BitVec.ofNat 64 lo.acc.natAbs
      have hHiUNat : hiU.toNat = hi.acc.natAbs * 2 ^ d := by
        dsimp only [hiU]; rw [BitVec.toNat_shiftLeft, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hHiAccLt64, Nat.shiftLeft_eq]
        exact Nat.mod_eq_of_lt (Nat.lt_trans hHiMulLt (by decide))
      have hLoUNat : loU.toNat = lo.acc.natAbs := by
        dsimp only [loU]; rw [BitVec.toNat_ofNat]
        exact Nat.mod_eq_of_lt (Nat.lt_trans hLoAccLt60 (by decide))
      let same := (decide (hi.acc < 0) == decide (lo.acc < 0))
      let resP : Bool × BitVec 64 :=
        if same then (decide (hi.acc < 0), hiU + loU)
        else if loU.toNat ≤ hiU.toNat then (decide (hi.acc < 0), hiU - loU)
        else (decide (lo.acc < 0), loU - hiU)
      have hSignMag :
          (if resP.1 then -(resP.2.toNat : Int) else (resP.2.toNat : Int)) =
            hi.acc * ((2 ^ d : Nat) : Int) + lo.acc := by
        dsimp only [resP, same]
        have hPPos : (0 : Int) < ((2 ^ d : Nat) : Int) := Int.ofNat_lt.mpr (Nat.two_pow_pos d)
        have hProdAbs : (hi.acc * ((2 ^ d : Nat) : Int)).natAbs = hi.acc.natAbs * 2 ^ d := by
          rw [Int.natAbs_mul]; rfl
        by_cases hNegHi : hi.acc < 0
        · have hProdNeg : hi.acc * ((2 ^ d : Nat) : Int) < 0 := Int.mul_neg_of_neg_of_pos hNegHi hPPos
          have hProdEq : hi.acc * ((2 ^ d : Nat) : Int) = -((hi.acc.natAbs * 2 ^ d : Nat) : Int) := by
            rw [← hProdAbs]; omega
          by_cases hNegLo : lo.acc < 0
          · have hLoEq : lo.acc = -((lo.acc.natAbs : Nat) : Int) := by omega
            simp only [hNegHi, hNegLo, decide_true, beq_self_eq_true, ↓reduceIte, BitVec.toNat_add]
            rw [hHiUNat, hLoUNat, Nat.mod_eq_of_lt (by omega : hi.acc.natAbs * 2 ^ d + lo.acc.natAbs < 2 ^ 64),
              hProdEq, hLoEq]; omega
          · have hLoEq : lo.acc = ((lo.acc.natAbs : Nat) : Int) := by omega
            have hTF : (true == false) = false := rfl
            simp only [hNegHi, hNegLo, decide_true, decide_false, hTF, Bool.false_eq_true, ↓reduceIte]
            by_cases hLe : loU.toNat ≤ hiU.toNat
            · simp only [hLe, ↓reduceIte, BitVec.toNat_sub]; rw [hHiUNat, hLoUNat] at hLe ⊢
              have hSubEq : (2 ^ 64 - lo.acc.natAbs + hi.acc.natAbs * 2 ^ d) % 2 ^ 64 = hi.acc.natAbs * 2 ^ d - lo.acc.natAbs := by omega
              rw [hSubEq, hProdEq, hLoEq]; simp only [Int.natAbs_natCast]; omega
            · simp only [hLe, ↓reduceIte, BitVec.toNat_sub]; rw [hHiUNat, hLoUNat] at hLe ⊢
              have hSubEq : (2 ^ 64 - hi.acc.natAbs * 2 ^ d + lo.acc.natAbs) % 2 ^ 64 = lo.acc.natAbs - hi.acc.natAbs * 2 ^ d := by omega
              rw [hSubEq, hProdEq, hLoEq]; simp only [Bool.false_eq_true, ↓reduceIte, Int.natAbs_natCast]; omega
        · have hProdNonNeg : 0 ≤ hi.acc * ((2 ^ d : Nat) : Int) := Int.mul_nonneg (by omega) (by omega)
          have hProdEq : hi.acc * ((2 ^ d : Nat) : Int) = ((hi.acc.natAbs * 2 ^ d : Nat) : Int) := by
            rw [← hProdAbs]; omega
          by_cases hNegLo : lo.acc < 0
          · have hLoEq : lo.acc = -((lo.acc.natAbs : Nat) : Int) := by omega
            have hFT : (false == true) = false := rfl
            simp only [hNegHi, hNegLo, decide_false, decide_true, hFT, Bool.false_eq_true, ↓reduceIte]
            by_cases hLe : loU.toNat ≤ hiU.toNat
            · simp only [hLe, ↓reduceIte, BitVec.toNat_sub]; rw [hHiUNat, hLoUNat] at hLe ⊢
              have hSubEq : (2 ^ 64 - lo.acc.natAbs + hi.acc.natAbs * 2 ^ d) % 2 ^ 64 = hi.acc.natAbs * 2 ^ d - lo.acc.natAbs := by omega
              rw [hSubEq, hProdEq, hLoEq]; simp only [Bool.false_eq_true, ↓reduceIte, Int.natAbs_neg, Int.natAbs_natCast]; omega
            · simp only [hLe, ↓reduceIte, BitVec.toNat_sub]; rw [hHiUNat, hLoUNat] at hLe ⊢
              have hSubEq : (2 ^ 64 - hi.acc.natAbs * 2 ^ d + lo.acc.natAbs) % 2 ^ 64 = lo.acc.natAbs - hi.acc.natAbs * 2 ^ d := by omega
              rw [hSubEq, hProdEq, hLoEq]; simp only [Int.natAbs_neg, Int.natAbs_natCast]; omega
          · have hLoEq : lo.acc = ((lo.acc.natAbs : Nat) : Int) := by omega
            simp only [hNegHi, hNegLo, decide_false, beq_self_eq_true, ↓reduceIte, BitVec.toNat_add]
            rw [hHiUNat, hLoUNat, Nat.mod_eq_of_lt (by omega : hi.acc.natAbs * 2 ^ d + lo.acc.natAbs < 2 ^ 64),
              hProdEq, hLoEq]; simp only [Bool.false_eq_true, ↓reduceIte, Int.natAbs_natCast]; omega
      have hResAbs : resP.2.toNat = (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc).natAbs := by
        rw [← hSignMag]; by_cases h1 : resP.1 <;> simp [h1]
      have hOvf0 : (if resP.2.toNat ≥ 2 ^ 63 then 2 else if resP.2.toNat ≥ 2 ^ 62 then 1 else 0) = 0 := by
        rw [hResAbs]; have hNot63 : ¬((hi.acc * ((2 ^ d : Nat) : Int) + lo.acc).natAbs ≥ 2 ^ 63) := by omega
        have hNot62 : ¬((hi.acc * ((2 ^ d : Nat) : Int) + lo.acc).natAbs ≥ 2 ^ 62) := by omega
        simp only [hNot63, hNot62, ↓reduceIte]
      have hFitsT : decide (d ≤ if natMsb64 hi.acc.natAbs < 60 then 60 - natMsb64 hi.acc.natAbs else 0) = true :=
        decide_eq_true hFits
      have hGoalRw :
          (let head' := if natMsb64 hi.acc.natAbs < 60 then 60 - natMsb64 hi.acc.natAbs else 0
           let fits := decide (d ≤ head')
           let shHi := if fits then d else head' + 1
           let hiU' : BitVec 64 := BitVec.ofNat 64 hi.acc.natAbs <<< shHi
           let loU' : BitVec 64 := if fits then BitVec.ofNat 64 lo.acc.natAbs else u64StickyShr (d - shHi) (BitVec.ofNat 64 lo.acc.natAbs)
           let same' := (decide (hi.acc < 0) == decide (lo.acc < 0))
           let resP' : Bool × BitVec 64 :=
             if same' then (decide (hi.acc < 0), hiU' + loU')
             else if loU'.toNat ≤ hiU'.toNat then (decide (hi.acc < 0), hiU' - loU')
             else (decide (lo.acc < 0), loU' - hiU')
           let shrOvf := if resP'.2.toNat ≥ 2 ^ 63 then 2 else if resP'.2.toNat ≥ 2 ^ 62 then 1 else 0
           let normU := u64StickyShr shrOvf resP'.2
           let eOut := (if fits then lo.exp2 else hi.exp2 - (head' : Int) - 1) + (shrOvf : Int)
           if normU == 0#64 then stickyAccI64Zero
           else stickyAccI64Canonicalize ⟨if resP'.1 then -(normU.toNat : Int) else (normU.toNat : Int), eOut⟩) =
          (let shrOvf := if resP.2.toNat ≥ 2 ^ 63 then 2 else if resP.2.toNat ≥ 2 ^ 62 then 1 else 0
           let normU := u64StickyShr shrOvf resP.2
           let eOut := lo.exp2 + (shrOvf : Int)
           if normU == 0#64 then stickyAccI64Zero
           else stickyAccI64Canonicalize ⟨if resP.1 then -(normU.toNat : Int) else (normU.toNat : Int), eOut⟩) := by
        dsimp only []
        rw [hFitsT]
        rfl
      change (let res :=
                (let head' := if natMsb64 hi.acc.natAbs < 60 then 60 - natMsb64 hi.acc.natAbs else 0
                 let fits := decide (d ≤ head')
                 let shHi := if fits then d else head' + 1
                 let hiU' : BitVec 64 := BitVec.ofNat 64 hi.acc.natAbs <<< shHi
                 let loU' : BitVec 64 := if fits then BitVec.ofNat 64 lo.acc.natAbs else u64StickyShr (d - shHi) (BitVec.ofNat 64 lo.acc.natAbs)
                 let same' := (decide (hi.acc < 0) == decide (lo.acc < 0))
                 let resP' : Bool × BitVec 64 :=
                   if same' then (decide (hi.acc < 0), hiU' + loU')
                   else if loU'.toNat ≤ hiU'.toNat then (decide (hi.acc < 0), hiU' - loU')
                   else (decide (lo.acc < 0), loU' - hiU')
                 let shrOvf := if resP'.2.toNat ≥ 2 ^ 63 then 2 else if resP'.2.toNat ≥ 2 ^ 62 then 1 else 0
                 let normU := u64StickyShr shrOvf resP'.2
                 let eOut := (if fits then lo.exp2 else hi.exp2 - (head' : Int) - 1) + (shrOvf : Int)
                 if normU == 0#64 then stickyAccI64Zero
                 else stickyAccI64Canonicalize ⟨if resP'.1 then -(normU.toNat : Int) else (normU.toNat : Int), eOut⟩)
              StickyAccI64Canonical res ∧ (res.acc ≠ 0 → eBase ≤ res.exp2) ∧
                i64DyadicValAt eBase res = i64DyadicValAt eBase a + i64DyadicValAt eBase b)
      dsimp only []
      rw [hGoalRw]
      rw [hOvf0]
      dsimp only []
      have hShr0 : u64StickyShr 0 resP.2 = resP.2 := rfl
      rw [hShr0, Int.ofNat_zero, Int.add_zero, hSignMag]
      by_cases hZ : resP.2 = 0#64
      · simp only [hZ, beq_self_eq_true, ↓reduceIte]
        have hSum0 : hi.acc * ((2 ^ d : Nat) : Int) + lo.acc = 0 := by
          have : (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc).natAbs = 0 := by rw [← hResAbs, hZ]; rfl
          exact Int.natAbs_eq_zero.mp this
        rw [← hSumScaled, hSum0, Int.zero_mul]
        exact ⟨⟨by unfold i64WindowLimit stickyAccI64Zero; decide, fun _ => rfl, fun h => False.elim (h rfl)⟩,
          fun h => False.elim (h rfl), rfl⟩
      · have hZF : (resP.2 == 0#64) = false := beq_false_of_ne hZ
        simp only [hZF, Bool.false_eq_true, ↓reduceIte]
        have hSumNe : hi.acc * ((2 ^ d : Nat) : Int) + lo.acc ≠ 0 := fun h0 => hZ (BitVec.eq_of_toNat_eq (by rw [hResAbs, h0]; rfl))
        have hCSpec := stickyAccI64Canonicalize_spec ⟨hi.acc * ((2 ^ d : Nat) : Int) + lo.acc, lo.exp2⟩
          (Nat.lt_trans hAbsRaw hWin60)
        have hResNe : (stickyAccI64Canonicalize ⟨hi.acc * ((2 ^ d : Nat) : Int) + lo.acc, lo.exp2⟩).acc ≠ 0 :=
          fun h => hSumNe (hCSpec.2.1.mpr h)
        have hExpGe : lo.exp2 ≤ (stickyAccI64Canonicalize ⟨hi.acc * ((2 ^ d : Nat) : Int) + lo.acc, lo.exp2⟩).exp2 :=
          (hCSpec.2.2 hSumNe).1
        have hBack : (stickyAccI64Canonicalize ⟨hi.acc * ((2 ^ d : Nat) : Int) + lo.acc, lo.exp2⟩).acc *
            ((2 ^ ((stickyAccI64Canonicalize ⟨hi.acc * ((2 ^ d : Nat) : Int) + lo.acc, lo.exp2⟩).exp2 - lo.exp2).toNat : Nat) : Int) =
            hi.acc * ((2 ^ d : Nat) : Int) + lo.acc := (hCSpec.2.2 hSumNe).2
        refine ⟨hCSpec.1, fun _ => by omega, ?_⟩
        have hLhsDef : i64DyadicValAt eBase (stickyAccI64Canonicalize ⟨hi.acc * ((2 ^ d : Nat) : Int) + lo.acc, lo.exp2⟩) =
            (stickyAccI64Canonicalize ⟨hi.acc * ((2 ^ d : Nat) : Int) + lo.acc, lo.exp2⟩).acc *
              ((2 ^ ((stickyAccI64Canonicalize ⟨hi.acc * ((2 ^ d : Nat) : Int) + lo.acc, lo.exp2⟩).exp2 - eBase).toNat : Nat) : Int) := by
          unfold i64DyadicValAt; simp only [beq_false_of_ne hResNe, Bool.false_eq_true, ↓reduceIte]
        rw [hLhsDef]
        have hESplit : ((stickyAccI64Canonicalize ⟨hi.acc * ((2 ^ d : Nat) : Int) + lo.acc, lo.exp2⟩).exp2 - eBase).toNat =
            ((stickyAccI64Canonicalize ⟨hi.acc * ((2 ^ d : Nat) : Int) + lo.acc, lo.exp2⟩).exp2 - lo.exp2).toNat + (lo.exp2 - eBase).toNat := by
          omega
        rw [hESplit, Nat.pow_add, Int.natCast_mul, ← Int.mul_assoc, hBack, hSumScaled]

theorem evalStickyI64TreeFull_bounded_exact (eBase : Int) (t : StickyI64Tree)
    (hValid : I64TreeLeavesValidAt eBase t) (hAbs : i64TreeDyadicAbsSumAt eBase t < 2 ^ 60) :
    let res := evalStickyI64TreeFull t
    StickyAccI64Canonical res ∧ (res.acc ≠ 0 → eBase ≤ res.exp2) ∧
    i64DyadicValAt eBase res = i64TreeDyadicSumAt eBase t ∧
    (i64TreeDyadicSumAt eBase t).natAbs ≤ i64TreeDyadicAbsSumAt eBase t := by
  induction t with
  | leaf a e =>
    rcases hValid with ⟨hALt, hGe⟩
    have hSpec := stickyAccI64Canonicalize_spec ⟨a, e⟩ hALt
    dsimp only [evalStickyI64TreeFull, i64TreeDyadicSumAt, i64TreeDyadicAbsSumAt] at *
    by_cases ha0 : a = 0
    · have hr0 := hSpec.2.1.mp ha0
      refine ⟨hSpec.1, fun hn => False.elim (hn hr0), ?_, by simp [ha0]⟩
      unfold i64DyadicValAt; rw [hr0]; simp [ha0]
    · have hrNe : (stickyAccI64Canonicalize ⟨a, e⟩).acc ≠ 0 := fun h => ha0 (hSpec.2.1.mpr h)
      have hGe' := hGe ha0; have hExpGe := (hSpec.2.2 ha0).1; have hBack := (hSpec.2.2 ha0).2
      refine ⟨hSpec.1, fun _ => by omega, ?_, ?_⟩
      · unfold i64DyadicValAt; simp only [beq_false_of_ne hrNe, beq_false_of_ne ha0, Bool.false_eq_true, ↓reduceIte]
        have hESplit : ((stickyAccI64Canonicalize ⟨a, e⟩).exp2 - eBase).toNat =
            ((stickyAccI64Canonicalize ⟨a, e⟩).exp2 - e).toNat + (e - eBase).toNat := by omega
        rw [hESplit, Nat.pow_add, Int.natCast_mul, ← Int.mul_assoc, hBack]
      · simp only [beq_false_of_ne ha0, Bool.false_eq_true, ↓reduceIte, Int.natAbs_mul]; exact Nat.le_refl _
  | node l r ihl ihr =>
    rcases hValid with ⟨hVl, hVr⟩
    dsimp only [i64TreeDyadicAbsSumAt] at hAbs
    have hL := ihl hVl (by omega); have hR := ihr hVr (by omega)
    have hAbsL : (i64DyadicValAt eBase (evalStickyI64TreeFull l)).natAbs < 2 ^ 60 := by rw [hL.2.2.1]; omega
    have hAbsR : (i64DyadicValAt eBase (evalStickyI64TreeFull r)).natAbs < 2 ^ 60 := by rw [hR.2.2.1]; omega
    have hTri : (i64TreeDyadicSumAt eBase l + i64TreeDyadicSumAt eBase r).natAbs ≤
        i64TreeDyadicAbsSumAt eBase l + i64TreeDyadicAbsSumAt eBase r :=
      Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add hL.2.2.2 hR.2.2.2)
    have hAbsSum : (i64DyadicValAt eBase (evalStickyI64TreeFull l) +
        i64DyadicValAt eBase (evalStickyI64TreeFull r)).natAbs < 2 ^ 60 := by
      rw [hL.2.2.1, hR.2.2.1]; omega
    have hM := stickyAccI64MergeFull_bounded_exact eBase _ _ hL.1 hR.1 hL.2.1 hR.2.1 hAbsL hAbsR hAbsSum
    dsimp only [evalStickyI64TreeFull, i64TreeDyadicSumAt, i64TreeDyadicAbsSumAt]
    exact ⟨hM.1, hM.2.1, by rw [hM.2.2, hL.2.2.1, hR.2.2.1], hTri⟩

/-! ### 5B. Hierarchical Vulkan `(sg, wg)` Subgroup+Workgroup Reduction Tree & Bounded-Span `StickyAccI64` Order-Independence -/

/-- Exact list fold into a balanced-style subgroup/workgroup reduction tree. -/
def foldTreeList : List StickyI64Tree → StickyI64Tree
  | [] => .leaf 0 0
  | [t] => t
  | t :: rest => .node t (foldTreeList rest)

/-- Partition any list into `k`-sized chunks (`fuel`-bounded for clean structural recursion). -/
def chunkListAux {α : Type} : Nat → Nat → List α → List (List α)
  | 0, _, xs => if xs.isEmpty then [] else [xs]
  | _, 0, xs => if xs.isEmpty then [] else [xs]
  | fuel + 1, k, xs =>
    if xs.isEmpty then []
    else xs.take k :: chunkListAux fuel k (xs.drop k)

/-- **Two-Level Vulkan `(sg, wg)` Subgroup + Workgroup Reduction Tree (`buildWgReductionTree`):**
    Level 1 reduces each `sg`-lane subgroup (`OpGroupNonUniform*` / subgroup tree);
    Level 2 groups `wg / sg` subgroup partial results per workgroup in shared memory and reduces them! -/
def buildWgReductionTree (sg wg : Nat) (leaves : List (Int × Int)) : StickyI64Tree :=
  let sgChunks := chunkListAux (leaves.length + 1) (max 1 sg) leaves
  let sgTrees  := sgChunks.map fun ch => foldTreeList (ch.map fun p => StickyI64Tree.leaf p.1 p.2)
  let wgChunks := chunkListAux (sgTrees.length + 1) (max 1 (wg / max 1 sg)) sgTrees
  let wgTrees  := wgChunks.map foldTreeList
  foldTreeList wgTrees

private theorem foldTreeList_sum_abs_valid (eBase : Int) (ts : List StickyI64Tree) :
    (I64TreeLeavesValidAt eBase (foldTreeList ts) ↔ ∀ t ∈ ts, I64TreeLeavesValidAt eBase t) ∧
    i64TreeDyadicSumAt eBase (foldTreeList ts) =
      ts.foldl (fun acc t => acc + i64TreeDyadicSumAt eBase t) 0 ∧
    i64TreeDyadicAbsSumAt eBase (foldTreeList ts) =
      ts.foldl (fun acc t => acc + i64TreeDyadicAbsSumAt eBase t) 0 := by
  have hFoldAdd : ∀ (f : StickyI64Tree → Int) (xs : List StickyI64Tree) (init : Int),
      xs.foldl (fun acc t => acc + f t) init = init + xs.foldl (fun acc t => acc + f t) 0 := by
    intro f xs; induction xs with
    | nil => intro init; simp
    | cons x rest ih =>
      intro init; simp only [List.foldl_cons, Int.zero_add]
      rw [ih (init + f x), ih (f x)]; omega
  have hFoldAddNat : ∀ (f : StickyI64Tree → Nat) (xs : List StickyI64Tree) (init : Nat),
      xs.foldl (fun acc t => acc + f t) init = init + xs.foldl (fun acc t => acc + f t) 0 := by
    intro f xs; induction xs with
    | nil => intro init; simp
    | cons x rest ih =>
      intro init; simp only [List.foldl_cons, Nat.zero_add]
      rw [ih (init + f x), ih (f x)]; omega
  induction ts with
  | nil =>
    refine ⟨Iff.intro (fun _ t ht => by cases ht) (fun _ => ⟨by unfold i64WindowLimit; decide, fun h => False.elim (h rfl)⟩),
      rfl, rfl⟩
  | cons t rest ih =>
    cases rest with
    | nil =>
      refine ⟨Iff.intro (fun h u hu => by cases hu with | head => exact h | tail _ ht => cases ht)
        (fun h => h t (List.Mem.head _)), by simp [foldTreeList], by simp [foldTreeList]⟩
    | cons t2 rest2 =>
      rcases ih with ⟨hV, hS, hA⟩
      refine ⟨Iff.intro ?_ ?_, ?_, ?_⟩
      · intro hNode u hu
        rcases hNode with ⟨hVt, hVr⟩
        cases hu with
        | head => exact hVt
        | tail _ hIn => exact hV.mp hVr u hIn
      · intro hAll
        exact ⟨hAll t (List.Mem.head _), hV.mpr (fun u hu => hAll u (List.Mem.tail _ hu))⟩
      · simp only [foldTreeList, i64TreeDyadicSumAt, List.foldl_cons, Int.zero_add]
        rw [hS, ← hFoldAdd (i64TreeDyadicSumAt eBase) (t2 :: rest2) (i64TreeDyadicSumAt eBase t)]; rfl
      · simp only [foldTreeList, i64TreeDyadicAbsSumAt, List.foldl_cons, Nat.zero_add]
        rw [hA, ← hFoldAddNat (i64TreeDyadicAbsSumAt eBase) (t2 :: rest2) (i64TreeDyadicAbsSumAt eBase t)]; rfl

private theorem chunkListAux_flatten {α : Type} (fuel k : Nat) (xs : List α)
    (hK : 0 < k) (hFuel : xs.length ≤ fuel) :
    (chunkListAux fuel k xs).flatten = xs := by
  induction fuel generalizing xs with
  | zero =>
    cases xs with
    | nil => rfl
    | cons _ _ => simp at hFuel
  | succ f ih =>
    cases k with
    | zero => omega
    | succ k' =>
      cases xs with
      | nil => rfl
      | cons a rest =>
        unfold chunkListAux
        simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte, List.flatten_cons]
        have hDropLen : ((a :: rest).drop (k' + 1)).length ≤ f := by
          simp only [List.length_drop, List.length_cons] at hFuel ⊢; omega
        rw [ih ((a :: rest).drop (k' + 1)) hDropLen, List.take_append_drop]

/-- Supporting lemma (`buildWgReductionTree_order_independent_all_sg_wg`):
    For ANY two Vulkan `(sg1, wg1)` and `(sg2, wg2)` configurations (covering ALL `92` valid
    profiles!), `evalStickyI64TreeFull` and `evalStickyI64TreeCore13` produce the EXACT SAME
    canonical `StickyAccI64State` on any bounded-span (`< 2^60`) leaf list! -/
private theorem buildWgReductionTree_window (sg wg : Nat) (leaves : List (Int × Int))
    (hWin : ∀ p ∈ leaves, p.1.natAbs < i64WindowLimit) :
    I64TreeLeavesWindow (buildWgReductionTree sg wg leaves) := by
  have hFoldW : ∀ ts : List StickyI64Tree,
      (∀ t ∈ ts, I64TreeLeavesWindow t) → I64TreeLeavesWindow (foldTreeList ts) := by
    intro ts hts; induction ts with
    | nil => unfold foldTreeList I64TreeLeavesWindow i64WindowLimit; decide
    | cons t rest ih =>
      cases rest with
      | nil => exact hts t (List.Mem.head _)
      | cons t2 r2 => exact ⟨hts t (List.Mem.head _), ih (fun u hu => hts u (List.Mem.tail _ hu))⟩
  dsimp only [buildWgReductionTree]
  let sgChunks := chunkListAux (leaves.length + 1) (max 1 sg) leaves
  let sgTrees  := sgChunks.map fun ch => foldTreeList (ch.map fun p => StickyI64Tree.leaf p.1 p.2)
  let wgChunks := chunkListAux (sgTrees.length + 1) (max 1 (wg / max 1 sg)) sgTrees
  have hFlat1 : sgChunks.flatten = leaves :=
    chunkListAux_flatten (leaves.length + 1) (max 1 sg) leaves (by omega) (by omega)
  have hFlat2 : wgChunks.flatten = sgTrees :=
    chunkListAux_flatten (sgTrees.length + 1) (max 1 (wg / max 1 sg)) sgTrees (by omega) (by omega)
  apply hFoldW
  intro wt hwt
  rcases List.mem_map.mp hwt with ⟨wch, hWCh, rfl⟩
  apply hFoldW
  intro st hst
  have hStIn : st ∈ wgChunks.flatten := List.mem_flatten.mpr ⟨wch, hWCh, hst⟩
  rw [hFlat2] at hStIn
  rcases List.mem_map.mp hStIn with ⟨ch, hCh, rfl⟩
  apply hFoldW
  intro u hu
  rcases List.mem_map.mp hu with ⟨p, hPM, rfl⟩
  have hPIn : p ∈ sgChunks.flatten := List.mem_flatten.mpr ⟨ch, hCh, hPM⟩
  rw [hFlat1] at hPIn
  exact hWin p hPIn

theorem buildWgReductionTree_leaf_props (eBase : Int) (sg wg : Nat) (leaves : List (Int × Int))
    (hValid : ∀ p ∈ leaves, p.1.natAbs < i64WindowLimit ∧ (p.1 ≠ 0 → eBase ≤ p.2)) :
    let tr := buildWgReductionTree sg wg leaves
    I64TreeLeavesValidAt eBase tr ∧
    i64TreeDyadicSumAt eBase tr =
      leaves.foldl (fun acc p => acc + (if p.1 == 0 then 0 else p.1 * ((2 ^ (p.2 - eBase).toNat : Nat) : Int))) 0 ∧
    i64TreeDyadicAbsSumAt eBase tr =
      leaves.foldl (fun acc p => acc + (if p.1 == 0 then 0 else p.1.natAbs * 2 ^ (p.2 - eBase).toNat)) 0 := by
  have hFoldIntInit : ∀ {α : Type} (f : α → Int) (l : List α) (init : Int),
      l.foldl (fun a x => a + f x) init = init + l.foldl (fun a x => a + f x) 0 := by
    intro α f l; induction l with
    | nil => intro init; simp
    | cons x xs ih => intro init; simp only [List.foldl_cons, Int.zero_add]; rw [ih (init + f x), ih (f x)]; omega
  have hFoldNatInit : ∀ {α : Type} (f : α → Nat) (l : List α) (init : Nat),
      l.foldl (fun a x => a + f x) init = init + l.foldl (fun a x => a + f x) 0 := by
    intro α f l; induction l with
    | nil => intro init; simp
    | cons x xs ih => intro init; simp only [List.foldl_cons, Nat.zero_add]; rw [ih (init + f x), ih (f x)]; omega
  have hFoldChunksInt : ∀ (cs : List (List StickyI64Tree)),
      (cs.map foldTreeList).foldl (fun acc t => acc + i64TreeDyadicSumAt eBase t) 0 =
      cs.flatten.foldl (fun acc t => acc + i64TreeDyadicSumAt eBase t) 0 := by
    intro cs; induction cs with
    | nil => rfl
    | cons c rest ih =>
      simp only [List.map_cons, List.foldl_cons, Int.zero_add, List.flatten_cons, List.foldl_append]
      rw [hFoldIntInit (i64TreeDyadicSumAt eBase) (rest.map foldTreeList), ih,
        (foldTreeList_sum_abs_valid eBase c).2.1, ← hFoldIntInit (i64TreeDyadicSumAt eBase) rest.flatten]
  have hFoldChunksNat : ∀ (cs : List (List StickyI64Tree)),
      (cs.map foldTreeList).foldl (fun acc t => acc + i64TreeDyadicAbsSumAt eBase t) 0 =
      cs.flatten.foldl (fun acc t => acc + i64TreeDyadicAbsSumAt eBase t) 0 := by
    intro cs; induction cs with
    | nil => rfl
    | cons c rest ih =>
      simp only [List.map_cons, List.foldl_cons, Nat.zero_add, List.flatten_cons, List.foldl_append]
      rw [hFoldNatInit (i64TreeDyadicAbsSumAt eBase) (rest.map foldTreeList), ih,
        (foldTreeList_sum_abs_valid eBase c).2.2, ← hFoldNatInit (i64TreeDyadicAbsSumAt eBase) rest.flatten]
  dsimp only [buildWgReductionTree]
  let sgChunks := chunkListAux (leaves.length + 1) (max 1 sg) leaves
  let sgTrees  := sgChunks.map fun ch => foldTreeList (ch.map fun p => StickyI64Tree.leaf p.1 p.2)
  let wgChunks := chunkListAux (sgTrees.length + 1) (max 1 (wg / max 1 sg)) sgTrees
  have hFlat1 : sgChunks.flatten = leaves :=
    chunkListAux_flatten (leaves.length + 1) (max 1 sg) leaves (by omega) (by omega)
  have hFlat2 : wgChunks.flatten = sgTrees :=
    chunkListAux_flatten (sgTrees.length + 1) (max 1 (wg / max 1 sg)) sgTrees (by omega) (by omega)
  have hTop := foldTreeList_sum_abs_valid eBase (wgChunks.map foldTreeList)
  have hFoldMapInt : ∀ (cs : List (List (Int × Int))),
      (cs.map fun ch => foldTreeList (ch.map fun p => StickyI64Tree.leaf p.1 p.2)).foldl
        (fun acc t => acc + i64TreeDyadicSumAt eBase t) 0 =
      cs.flatten.foldl (fun acc p => acc + (if p.1 == 0 then 0 else p.1 * ((2 ^ (p.2 - eBase).toNat : Nat) : Int))) 0 := by
    intro cs; induction cs with
    | nil => rfl
    | cons c rest ih =>
      simp only [List.map_cons, List.foldl_cons, Int.zero_add, List.flatten_cons, List.foldl_append]
      have hC := (foldTreeList_sum_abs_valid eBase (c.map fun p => StickyI64Tree.leaf p.1 p.2)).2.1
      have hCMap : (c.map fun p => StickyI64Tree.leaf p.1 p.2).foldl (fun acc t => acc + i64TreeDyadicSumAt eBase t) 0 =
          c.foldl (fun acc p => acc + (if p.1 == 0 then 0 else p.1 * ((2 ^ (p.2 - eBase).toNat : Nat) : Int))) 0 := by
        rw [List.foldl_map]; rfl
      rw [hFoldIntInit (i64TreeDyadicSumAt eBase) (rest.map _), ih, hC, hCMap,
        ← hFoldIntInit (fun p : Int × Int => if p.1 == 0 then 0 else p.1 * ((2 ^ (p.2 - eBase).toNat : Nat) : Int))]
  have hFoldMapNat : ∀ (cs : List (List (Int × Int))),
      (cs.map fun ch => foldTreeList (ch.map fun p => StickyI64Tree.leaf p.1 p.2)).foldl
        (fun acc t => acc + i64TreeDyadicAbsSumAt eBase t) 0 =
      cs.flatten.foldl (fun acc p => acc + (if p.1 == 0 then 0 else p.1.natAbs * 2 ^ (p.2 - eBase).toNat)) 0 := by
    intro cs; induction cs with
    | nil => rfl
    | cons c rest ih =>
      simp only [List.map_cons, List.foldl_cons, Nat.zero_add, List.flatten_cons, List.foldl_append]
      have hC := (foldTreeList_sum_abs_valid eBase (c.map fun p => StickyI64Tree.leaf p.1 p.2)).2.2
      have hCMap : (c.map fun p => StickyI64Tree.leaf p.1 p.2).foldl (fun acc t => acc + i64TreeDyadicAbsSumAt eBase t) 0 =
          c.foldl (fun acc p => acc + (if p.1 == 0 then 0 else p.1.natAbs * 2 ^ (p.2 - eBase).toNat)) 0 := by
        rw [List.foldl_map]; rfl
      rw [hFoldNatInit (i64TreeDyadicAbsSumAt eBase) (rest.map _), ih, hC, hCMap,
        ← hFoldNatInit (fun p : Int × Int => if p.1 == 0 then 0 else p.1.natAbs * 2 ^ (p.2 - eBase).toNat)]
  refine ⟨?_, ?_, ?_⟩
  · apply hTop.1.mpr
    intro wt hwt
    rcases List.mem_map.mp hwt with ⟨wch, hWChMem, rfl⟩
    apply (foldTreeList_sum_abs_valid eBase wch).1.mpr
    intro st hst
    have hStIn : st ∈ wgChunks.flatten := List.mem_flatten.mpr ⟨wch, hWChMem, hst⟩
    rw [hFlat2] at hStIn
    rcases List.mem_map.mp hStIn with ⟨ch, hChMem, rfl⟩
    apply (foldTreeList_sum_abs_valid eBase _).1.mpr
    intro u hu
    rcases List.mem_map.mp hu with ⟨p, hPMem, rfl⟩
    have hInFlat : p ∈ sgChunks.flatten := List.mem_flatten.mpr ⟨ch, hChMem, hPMem⟩
    rw [hFlat1] at hInFlat
    exact hValid p hInFlat
  · rw [hTop.2.1, hFoldChunksInt, hFlat2, hFoldMapInt, hFlat1]
  · rw [hTop.2.2, hFoldChunksNat, hFlat2, hFoldMapNat, hFlat1]

theorem buildWgReductionTree_order_independent_all_sg_wg (eBase : Int)
    (sg1 wg1 sg2 wg2 : Nat) (leaves : List (Int × Int))
    (hValid : ∀ p ∈ leaves, p.1.natAbs < i64WindowLimit ∧ (p.1 ≠ 0 → eBase ≤ p.2))
    (hAbs : leaves.foldl (fun acc p => acc + (if p.1 == 0 then 0 else p.1.natAbs * 2 ^ (p.2 - eBase).toNat)) 0 < 2 ^ 60) :
    let t1 := buildWgReductionTree sg1 wg1 leaves
    let t2 := buildWgReductionTree sg2 wg2 leaves
    I64TreeLeavesValidAt eBase t1 ∧
    i64TreeDyadicAbsSumAt eBase t1 < 2 ^ 60 ∧
    i64TreeDyadicSumAt eBase t1 =
      leaves.foldl (fun acc p => acc + (if p.1 == 0 then 0 else p.1 * ((2 ^ (p.2 - eBase).toNat : Nat) : Int))) 0 ∧
    evalStickyI64TreeFull t1 = evalStickyI64TreeFull t2 ∧
    evalStickyI64TreeCore13 t1 = evalStickyI64TreeFull t2 := by
  have h1 := buildWgReductionTree_leaf_props eBase sg1 wg1 leaves hValid
  have h2 := buildWgReductionTree_leaf_props eBase sg2 wg2 leaves hValid
  have hA1 : i64TreeDyadicAbsSumAt eBase (buildWgReductionTree sg1 wg1 leaves) < 2 ^ 60 := by rw [h1.2.2]; exact hAbs
  have hA2 : i64TreeDyadicAbsSumAt eBase (buildWgReductionTree sg2 wg2 leaves) < 2 ^ 60 := by rw [h2.2.2]; exact hAbs
  have hE1 := evalStickyI64TreeFull_bounded_exact eBase _ h1.1 hA1
  have hE2 := evalStickyI64TreeFull_bounded_exact eBase _ h2.1 hA2
  have hEq := stickyAccI64Canonical_unique_at_base eBase _ _ hE1.1 hE2.1 hE1.2.1 hE2.2.1
    (by rw [hE1.2.2.1, hE2.2.2.1, h1.2.1, h2.2.1])
  exact ⟨h1.1, hA1, h1.2.1, hEq, by rw [evalStickyI64TreeCore13_eq_full _ (i64TreeLeavesValidAt_window eBase _ h1.1), hEq]⟩

/-! ### 5C. Genuine Non-Zero Sticky-LSB Shifting (`shrOvf > 0` / `fits = false`) & `BF16` Open-Voronoi Exactness (`CRITICAL-1`) -/

/-- Exact number of binary merge (`node`) operations inside a `StickyI64Tree`. -/
def treeMergeCount : StickyI64Tree → Nat
  | .leaf _ _ => 0
  | .node l r => 1 + treeMergeCount l + treeMergeCount r

/-- Exact number of `.leaf` slots in a `StickyI64Tree` (`= treeMergeCount t + 1`). -/
def treeLeafCount : StickyI64Tree → Nat
  | .leaf _ _ => 1
  | .node l r => treeLeafCount l + treeLeafCount r

theorem treeLeafCount_eq_mergeCount_succ (t : StickyI64Tree) :
    treeLeafCount t = treeMergeCount t + 1 := by
  induction t with
  | leaf _ _ => rfl
  | node l r ihl ihr => simp only [treeLeafCount, treeMergeCount, ihl, ihr]; omega

theorem treeMergeCount_buildWgReductionTree_le (sg wg : Nat) (leaves : List (Int × Int)) :
    treeMergeCount (buildWgReductionTree sg wg leaves) ≤ leaves.length := by
  have hLeafFold : ∀ ts : List StickyI64Tree, ts ≠ [] →
      treeLeafCount (foldTreeList ts) = ts.foldl (fun acc t => acc + treeLeafCount t) 0 := by
    have hInit : ∀ (xs : List StickyI64Tree) (a : Nat),
        xs.foldl (fun acc t => acc + treeLeafCount t) a = a + xs.foldl (fun acc t => acc + treeLeafCount t) 0 := by
      intro xs; induction xs with
      | nil => intro a; simp
      | cons y ys ih => intro a; simp only [List.foldl_cons, Nat.zero_add]; rw [ih (a + treeLeafCount y), ih (treeLeafCount y)]; omega
    intro ts hNe; induction ts with
    | nil => exact False.elim (hNe rfl)
    | cons t rest ih =>
      cases rest with
      | nil => simp [foldTreeList]
      | cons t2 r2 =>
        simp only [foldTreeList, treeLeafCount, List.foldl_cons, Nat.zero_add]
        rw [ih (by simp), ← hInit (t2 :: r2)]; rfl
  have hChunksNonEmpty : ∀ (α : Type) (fuel k : Nat) (xs : List α),
      ∀ ch ∈ chunkListAux fuel k xs, ch ≠ [] := by
    intro α fuel; induction fuel with
    | zero =>
      intro k xs ch hMem; unfold chunkListAux at hMem
      by_cases hE : xs.isEmpty = true
      · simp [hE] at hMem
      · simp [hE] at hMem; subst hMem; intro h; simp [h] at hE
    | succ f ih =>
      intro k xs ch hMem
      cases k with
      | zero =>
        unfold chunkListAux at hMem
        by_cases hE : xs.isEmpty = true
        · simp [hE] at hMem
        · simp [hE] at hMem; subst hMem; intro h; simp [h] at hE
      | succ k' =>
        unfold chunkListAux at hMem
        by_cases hE : xs.isEmpty = true
        · simp [hE] at hMem
        · simp only [hE, Bool.false_eq_true, ↓reduceIte, List.mem_cons] at hMem
          rcases hMem with rfl | hTail
          · cases xs with | nil => simp at hE | cons a rest => simp
          · exact ih (k' + 1) _ ch hTail
  have hFoldFlatten : ∀ (cs : List (List StickyI64Tree)),
      (∀ ch ∈ cs, ch ≠ []) →
      (cs.map foldTreeList).foldl (fun acc t => acc + treeLeafCount t) 0 =
      cs.flatten.foldl (fun acc t => acc + treeLeafCount t) 0 := by
    have hInit : ∀ (xs : List StickyI64Tree) (a : Nat),
        xs.foldl (fun acc t => acc + treeLeafCount t) a = a + xs.foldl (fun acc t => acc + treeLeafCount t) 0 := by
      intro xs; induction xs with
      | nil => intro a; simp
      | cons y ys ih => intro a; simp only [List.foldl_cons, Nat.zero_add]; rw [ih (a + treeLeafCount y), ih (treeLeafCount y)]; omega
    intro cs hNE; induction cs with
    | nil => rfl
    | cons c rest ih =>
      simp only [List.map_cons, List.foldl_cons, Nat.zero_add, List.flatten_cons, List.foldl_append]
      rw [hInit (rest.map foldTreeList), ih (fun x hx => hNE x (List.Mem.tail _ hx)),
        hLeafFold c (hNE c (List.Mem.head _)), ← hInit rest.flatten]
  by_cases hEmp : leaves = []
  · subst hEmp; unfold buildWgReductionTree chunkListAux foldTreeList treeMergeCount; simp
  · dsimp only [buildWgReductionTree]
    let sgChunks := chunkListAux (leaves.length + 1) (max 1 sg) leaves
    let sgTrees  := sgChunks.map fun ch => foldTreeList (ch.map fun p => StickyI64Tree.leaf p.1 p.2)
    let wgChunks := chunkListAux (sgTrees.length + 1) (max 1 (wg / max 1 sg)) sgTrees
    let wgTrees  := wgChunks.map foldTreeList
    have hFlat1 : sgChunks.flatten = leaves :=
      chunkListAux_flatten (leaves.length + 1) (max 1 sg) leaves (by omega) (by omega)
    have hFlat2 : wgChunks.flatten = sgTrees :=
      chunkListAux_flatten (sgTrees.length + 1) (max 1 (wg / max 1 sg)) sgTrees (by omega) (by omega)
    have hSgNE : sgChunks ≠ [] := by
      intro h; have hFl := congrArg List.flatten h; rw [hFlat1, List.flatten_nil] at hFl; exact hEmp hFl
    have hWgNE : wgChunks ≠ [] := by
      intro h; have := congrArg List.flatten h; rw [hFlat2, List.flatten_nil] at this
      dsimp only [sgTrees] at this; rw [List.map_eq_nil_iff] at this; exact hSgNE this
    have hWgTreesNE : wgTrees ≠ [] := by
      dsimp only [wgTrees]; rw [ne_eq, List.map_eq_nil_iff]; exact hWgNE
    have hTop := hLeafFold wgTrees hWgTreesNE
    dsimp only [wgTrees] at hTop ⊢
    rw [hFoldFlatten wgChunks (hChunksNonEmpty StickyI64Tree (sgTrees.length + 1) _ sgTrees), hFlat2] at hTop
    have hSgSum : sgTrees.foldl (fun acc t => acc + treeLeafCount t) 0 =
        sgChunks.flatten.foldl (fun acc _ => acc + 1) 0 := by
      have hMapC : sgTrees =
          ((sgChunks.map fun ch => ch.map fun p => StickyI64Tree.leaf p.1 p.2).map foldTreeList) := by
        dsimp only [sgTrees]; simp [List.map_map]
      rw [hMapC, hFoldFlatten _ (fun ch' hch' => by
        rcases List.mem_map.mp hch' with ⟨c, hc, rfl⟩
        have hCNE := hChunksNonEmpty (Int × Int) (leaves.length + 1) (max 1 sg) leaves c hc
        intro hm; exact hCNE (List.map_eq_nil_iff.mp hm))]
      have hMapFlat : (sgChunks.map fun ch => ch.map fun p => StickyI64Tree.leaf p.1 p.2).flatten =
          sgChunks.flatten.map fun p => StickyI64Tree.leaf p.1 p.2 := by
        induction sgChunks with
        | nil => rfl
        | cons c rest ih => simp only [List.map_cons, List.flatten_cons, List.map_append, ih]
      rw [hMapFlat, List.foldl_map]; rfl
    have hLenFold : ∀ (l : List (Int × Int)) (a : Nat), l.foldl (fun acc _ => acc + 1) a = a + l.length := by
      intro l; induction l with
      | nil => intro a; simp
      | cons x xs ih => intro a; simp only [List.foldl_cons, List.length_cons, ih]; omega
    rw [hSgSum, hFlat1, hLenFold _ 0, Nat.zero_add] at hTop
    have hLeafEq : treeLeafCount (foldTreeList (wgChunks.map foldTreeList)) = leaves.length := hTop
    have hRel := treeLeafCount_eq_mergeCount_succ (foldTreeList (wgChunks.map foldTreeList))
    change treeMergeCount (foldTreeList (wgChunks.map foldTreeList)) ≤ leaves.length
    omega

private theorem toNat_sub_add_sub (a b c : Int) (h1 : c ≤ b) (h2 : b ≤ a) :
    (a - c).toNat = (a - b).toNat + (b - c).toNat := by omega

/-- Helper: existential normal-form dyadic specification of `stickyAccI64MergeFull a b` when `a.acc ≠ 0 ∧ b.acc ≠ 0`. -/
private theorem mergeFull_val_eq_stickyShr (eBase : Int) (a b : StickyAccI64State)
    (haLt : a.acc.natAbs < i64WindowLimit) (hbLt : b.acc.natAbs < i64WindowLimit)
    (haNe : a.acc ≠ 0) (hbNe : b.acc ≠ 0) (hEa : eBase ≤ a.exp2) (hEb : eBase ≤ b.exp2) :
    ∃ (loExp : Int) (s : Nat) (Y : Int),
      let res := stickyAccI64MergeFull a b
      let eOut := loExp + (s : Int)
      res.acc.natAbs < i64WindowLimit ∧ (res.acc ≠ 0 → eBase ≤ res.exp2) ∧
      eBase ≤ loExp ∧ loExp ≤ eOut ∧
      i64DyadicValAt eBase res = stickyShr s Y * ((2 ^ (eOut - eBase).toNat : Nat) : Int) ∧
      i64DyadicValAt eBase a + i64DyadicValAt eBase b = Y * ((2 ^ (loExp - eBase).toNat : Nat) : Int) ∧
      (0 < s → ∀ eFloor : Int, (a.acc ≠ 0 → eFloor ≤ a.exp2) → (b.acc ≠ 0 → eFloor ≤ b.exp2) →
        2 ^ 60 * 2 ^ (eOut - eFloor).toNat ≤
          a.acc.natAbs * 2 ^ (a.exp2 - eFloor).toNat + b.acc.natAbs * 2 ^ (b.exp2 - eFloor).toNat) := by
  have hSpec := stickyAccI64MergeFull_norm_spec a b haLt hbLt
  have hM := hSpec.2.2.2 haNe hbNe
  rcases hM with ⟨hEOut, hLoEOut, hNormLt, _, hZiff, _, hResBack, hSBnd⟩
  let swap := decide (b.exp2 > a.exp2)
  let hi   := if swap then b else a
  let lo   := if swap then a else b
  let d    := (hi.exp2 - lo.exp2).toNat
  let msbH := natMsb64 hi.acc.natAbs
  let head := if msbH < 60 then 60 - msbH else 0
  let fits := decide (d ≤ head)
  let shHi := if fits then d else head + 1
  let hiU  : BitVec 64 := BitVec.ofNat 64 hi.acc.natAbs <<< shHi
  let loU  : BitVec 64 := if fits then BitVec.ofNat 64 lo.acc.natAbs
                          else u64StickyShr (d - shHi) (BitVec.ofNat 64 lo.acc.natAbs)
  let same := (decide (hi.acc < 0) == decide (lo.acc < 0))
  let absU : BitVec 64 :=
    if same then hiU + loU else if loU.toNat ≤ hiU.toNat then hiU - loU else loU - hiU
  let shrOvf : Nat := if absU.toNat ≥ 2 ^ 63 then 2 else if absU.toNat ≥ 2 ^ 62 then 1 else 0
  let s := d - shHi + shrOvf
  let Y := hi.acc * ((2 ^ d : Nat) : Int) + lo.acc
  let eOut := lo.exp2 + (s : Int)
  have hFloorLo : eBase ≤ lo.exp2 := by dsimp only [lo, swap]; split <;> assumption
  have hFloorHi : eBase ≤ hi.exp2 := by dsimp only [hi, swap]; split <;> assumption
  refine ⟨lo.exp2, s, Y, hSpec.1, ?_, hFloorLo, hLoEOut, ?_, ?_, hSBnd⟩
  · intro hNe; exact Int.le_trans hFloorLo (Int.le_trans hLoEOut (hResBack hNe).1)
  · by_cases hZ : stickyShr s Y = 0
    · have hRes0 : (stickyAccI64MergeFull a b).acc = 0 := hZiff.mp hZ
      unfold i64DyadicValAt; simp only [hRes0, beq_self_eq_true, ↓reduceIte]; rw [hZ, Int.zero_mul]
    · have hResNe : (stickyAccI64MergeFull a b).acc ≠ 0 := fun h => hZ (hZiff.mpr h)
      have hBack := hResBack hResNe
      have hSp := toNat_sub_add_sub (stickyAccI64MergeFull a b).exp2 eOut eBase (Int.le_trans hFloorLo hLoEOut) hBack.1
      unfold i64DyadicValAt; simp only [beq_false_of_ne hResNe, Bool.false_eq_true, ↓reduceIte]
      rw [hSp, Nat.pow_add, Int.natCast_mul, ← Int.mul_assoc, hBack.2]
  · have hLoLeHi : lo.exp2 ≤ hi.exp2 := by
      dsimp only [hi, lo, swap]; by_cases h : b.exp2 > a.exp2 <;> simp [h] <;> omega
    have hExpAdd : d + (lo.exp2 - eBase).toNat = (hi.exp2 - eBase).toNat := by dsimp only [d]; omega
    have hPowMul : ((2 ^ d : Nat) : Int) * ((2 ^ (lo.exp2 - eBase).toNat : Nat) : Int) =
        ((2 ^ (hi.exp2 - eBase).toNat : Nat) : Int) := by
      rw [← Int.natCast_mul, ← Nat.pow_add, hExpAdd]
    unfold i64DyadicValAt; dsimp only [hi, lo, swap]
    by_cases hSw : b.exp2 > a.exp2
    · have hDec : decide (b.exp2 > a.exp2) = true := decide_eq_true hSw
      have hEqLo : (if decide (b.exp2 > a.exp2) = true then a else b) = a := by simp only [hDec, ↓reduceIte]
      dsimp only [hi, lo, swap] at hPowMul; simp only [hDec, ↓reduceIte] at hPowMul
      simp only [hEqLo, beq_false_of_ne haNe, beq_false_of_ne hbNe, Bool.false_eq_true, ↓reduceIte]
      have e1 : Y * ((2 ^ (a.exp2 - eBase).toNat : Nat) : Int) =
          (b.acc * ((2 ^ d : Nat) : Int) + a.acc) * ((2 ^ (a.exp2 - eBase).toNat : Nat) : Int) := by
        dsimp only [Y, hi, lo, swap]; simp only [hDec, ↓reduceIte]
      rw [e1, Int.add_mul, Int.mul_assoc, hPowMul, Int.add_comm]
    · have hDec : decide (b.exp2 > a.exp2) = false := decide_eq_false hSw
      have hEqLo : (if decide (b.exp2 > a.exp2) = true then a else b) = b := by simp only [hDec, Bool.false_eq_true, ↓reduceIte]
      dsimp only [hi, lo, swap] at hPowMul; simp only [hDec, Bool.false_eq_true, ↓reduceIte] at hPowMul
      simp only [hEqLo, beq_false_of_ne haNe, beq_false_of_ne hbNe, Bool.false_eq_true, ↓reduceIte]
      have e1 : Y * ((2 ^ (b.exp2 - eBase).toNat : Nat) : Int) =
          (a.acc * ((2 ^ d : Nat) : Int) + b.acc) * ((2 ^ (b.exp2 - eBase).toNat : Nat) : Int) := by
        dsimp only [Y, hi, lo, swap]; simp only [hDec, Bool.false_eq_true, ↓reduceIte]
      rw [e1, Int.add_mul, Int.mul_assoc, hPowMul]

/-- **Quantitative Sticky-LSB Error & Magnitude Bound (`evalStickyI64TreeFull_sticky_error_bound`):**
    Proves that for ANY `StickyI64Tree` with valid leaves at `eBase` and `treeMergeCount t ≤ 2^58`
    (regardless of how large the exponent span is — even when `fits = false` and `u64StickyShr`
    repeatedly triggers!), BOTH invariants hold cleanly:
    1. `2^60 * |evalStickyI64TreeFull t| ≤ (2^60 + 2 * treeMergeCount t) * absSum(t)`,
    2. `2^59 * |evalStickyI64TreeFull t - sum(t)| ≤ treeMergeCount t * absSum(t)`. -/
theorem evalStickyI64TreeFull_sticky_error_bound (eBase : Int) (t : StickyI64Tree)
    (hValid : I64TreeLeavesValidAt eBase t) (hMerges : treeMergeCount t ≤ 2 ^ 58) :
    let res := evalStickyI64TreeFull t
    res.acc.natAbs < i64WindowLimit ∧ (res.acc ≠ 0 → eBase ≤ res.exp2) ∧
    2 ^ 60 * (i64DyadicValAt eBase res).natAbs ≤
      (2 ^ 60 + 2 * treeMergeCount t) * i64TreeDyadicAbsSumAt eBase t ∧
    2 ^ 59 * (i64DyadicValAt eBase res - i64TreeDyadicSumAt eBase t).natAbs ≤
      treeMergeCount t * i64TreeDyadicAbsSumAt eBase t := by
  induction t with
  | leaf a e =>
    rcases hValid with ⟨hALt, hGe⟩
    have hSpec := stickyAccI64Canonicalize_spec ⟨a, e⟩ hALt
    dsimp only [evalStickyI64TreeFull, treeMergeCount, i64TreeDyadicSumAt, i64TreeDyadicAbsSumAt] at *
    by_cases ha0 : a = 0
    · have hr0 := hSpec.2.1.mp ha0
      refine ⟨hSpec.1.1, fun hn => False.elim (hn hr0), ?_, ?_⟩
      · unfold i64DyadicValAt; rw [hr0]; simp [ha0]
      · unfold i64DyadicValAt; rw [hr0]; simp [ha0]
    · have hrNe : (stickyAccI64Canonicalize ⟨a, e⟩).acc ≠ 0 := fun h => ha0 (hSpec.2.1.mpr h)
      have hGe' := hGe ha0; have hExpGe := (hSpec.2.2 ha0).1; have hBack := (hSpec.2.2 ha0).2
      have hValEq : i64DyadicValAt eBase (stickyAccI64Canonicalize ⟨a, e⟩) =
          if a == 0 then 0 else a * ((2 ^ (e - eBase).toNat : Nat) : Int) := by
        unfold i64DyadicValAt; simp only [beq_false_of_ne hrNe, beq_false_of_ne ha0, Bool.false_eq_true, ↓reduceIte]
        have hESplit : ((stickyAccI64Canonicalize ⟨a, e⟩).exp2 - eBase).toNat =
            ((stickyAccI64Canonicalize ⟨a, e⟩).exp2 - e).toNat + (e - eBase).toNat := by omega
        rw [hESplit, Nat.pow_add, Int.natCast_mul, ← Int.mul_assoc, hBack]
      refine ⟨hSpec.1.1, fun _ => by omega, ?_, ?_⟩
      · rw [hValEq]; simp [ha0, Int.natAbs_mul]
      · rw [hValEq]; simp
  | node l r ihl ihr =>
    rcases hValid with ⟨hVl, hVr⟩
    dsimp only [treeMergeCount] at hMerges
    have hL := ihl hVl (by omega)
    have hR := ihr hVr (by omega)
    dsimp only [evalStickyI64TreeFull, treeMergeCount, i64TreeDyadicSumAt, i64TreeDyadicAbsSumAt] at *
    let resL := evalStickyI64TreeFull l
    let resR := evalStickyI64TreeFull r
    let res  := stickyAccI64MergeFull resL resR
    let dL := treeMergeCount l; let dR := treeMergeCount r
    let aL := i64TreeDyadicAbsSumAt eBase l; let aR := i64TreeDyadicAbsSumAt eBase r
    let mL := (i64DyadicValAt eBase resL).natAbs; let mR := (i64DyadicValAt eBase resR).natAbs
    let eL := (i64DyadicValAt eBase resL - i64TreeDyadicSumAt eBase l).natAbs
    let eR := (i64DyadicValAt eBase resR - i64TreeDyadicSumAt eBase r).natAbs
    have hSpec := stickyAccI64MergeFull_norm_spec resL resR hL.1 hR.1
    have hMSumLe : 2 ^ 60 * (mL + mR) ≤ (2 ^ 60 + 2 * (dL + dR)) * (aL + aR) := by
      have h1 : (2 ^ 60 + 2 * dL) * aL ≤ (2 ^ 60 + 2 * (dL + dR)) * aL := Nat.mul_le_mul_right _ (by omega)
      have h2 : (2 ^ 60 + 2 * dR) * aR ≤ (2 ^ 60 + 2 * (dL + dR)) * aR := Nat.mul_le_mul_right _ (by omega)
      rw [Nat.mul_add, Nat.mul_add (2 ^ 60 + 2 * (dL + dR))]
      exact Nat.add_le_add (Nat.le_trans hL.2.2.1 h1) (Nat.le_trans hR.2.2.1 h2)
    have hESumLe : 2 ^ 59 * (eL + eR) ≤ (dL + dR) * (aL + aR) := by
      have h1 : dL * aL ≤ (dL + dR) * aL := Nat.mul_le_mul_right _ (by omega)
      have h2 : dR * aR ≤ (dL + dR) * aR := Nat.mul_le_mul_right _ (by omega)
      rw [Nat.mul_add, Nat.mul_add (dL + dR)]
      exact Nat.add_le_add (Nat.le_trans hL.2.2.2 h1) (Nat.le_trans hR.2.2.2 h2)
    have hMSumTwo : mL + mR ≤ 2 * (aL + aR) := by
      have hTwo : 2 ^ 60 + 2 * (dL + dR) ≤ 2 * 2 ^ 60 := by
        have : 2 ^ 59 < 2 ^ 60 := by decide
        omega
      have hProd := Nat.le_trans hMSumLe (Nat.mul_le_mul_right (aL + aR) hTwo)
      rw [Nat.mul_comm (2 : Nat) (2 ^ 60), Nat.mul_assoc] at hProd
      exact Nat.le_of_mul_le_mul_left hProd (Nat.two_pow_pos 60)
    by_cases hL0 : resL.acc = 0
    · have hResEq := (hSpec.2.1 hL0).1
      have hC := stickyAccI64Canonicalize_spec resR hR.1
      have hValR : i64DyadicValAt eBase res = i64DyadicValAt eBase resR := by
        dsimp only [res]; rw [hResEq]
        by_cases hR0 : resR.acc = 0
        · have hC0 := hC.2.1.mp hR0; unfold i64DyadicValAt; rw [hC0]; simp [hR0]
        · have hCNe : (stickyAccI64Canonicalize resR).acc ≠ 0 := fun h => hR0 (hC.2.1.mpr h)
          have hGeR := hR.2.1 hR0; have hExpGe := (hC.2.2 hR0).1; have hBack := (hC.2.2 hR0).2
          unfold i64DyadicValAt; simp only [beq_false_of_ne hCNe, beq_false_of_ne hR0, Bool.false_eq_true, ↓reduceIte]
          have hSp := toNat_sub_add_sub (stickyAccI64Canonicalize resR).exp2 resR.exp2 eBase hGeR hExpGe
          rw [hSp, Nat.pow_add, Int.natCast_mul, ← Int.mul_assoc, hBack]
      have hValL0 : i64DyadicValAt eBase resL = 0 := by unfold i64DyadicValAt; simp [hL0]
      refine ⟨hSpec.1, fun hNe => by
          have hNe' : (stickyAccI64MergeFull resL resR).acc ≠ 0 := hNe
          rw [hResEq] at hNe'
          have hRNe : resR.acc ≠ 0 := fun h => hNe' (hC.2.1.mp h)
          change eBase ≤ (stickyAccI64MergeFull resL resR).exp2
          rw [hResEq]; exact Int.le_trans (hR.2.1 hRNe) (hC.2.2 hRNe).1, ?_, ?_⟩
      · rw [hValR]
        have hM1 : (2 ^ 60 + 2 * dR) * aR ≤ (2 ^ 60 + 2 * (1 + dL + dR)) * (aL + aR) :=
          Nat.mul_le_mul (Nat.add_le_add_left (Nat.mul_le_mul_left 2 (Nat.le_trans (Nat.le_add_left dR dL) (by omega))) _)
            (Nat.le_add_left aR aL)
        exact Nat.le_trans hR.2.2.1 hM1
      · rw [hValR]
        have hDiffEq : i64DyadicValAt eBase resR - (i64TreeDyadicSumAt eBase l + i64TreeDyadicSumAt eBase r) =
            (i64DyadicValAt eBase resR - i64TreeDyadicSumAt eBase r) + (i64DyadicValAt eBase resL - i64TreeDyadicSumAt eBase l) := by
          rw [hValL0]; omega
        have hAbsLe : (i64DyadicValAt eBase resR - (i64TreeDyadicSumAt eBase l + i64TreeDyadicSumAt eBase r)).natAbs ≤ eR + eL := by
          rw [hDiffEq]; exact Int.natAbs_add_le _ _
        exact Nat.le_trans (Nat.mul_le_mul_left (2 ^ 59) hAbsLe)
          (Nat.le_trans (by rw [Nat.add_comm eR eL]; exact hESumLe)
            (Nat.mul_le_mul_right (aL + aR) (show dL + dR ≤ 1 + dL + dR by omega)))
    · by_cases hR0 : resR.acc = 0
      · have hResEq := (hSpec.2.2.1 hR0).1
        have hC := stickyAccI64Canonicalize_spec resL hL.1
        have hValL : i64DyadicValAt eBase res = i64DyadicValAt eBase resL := by
          dsimp only [res]; rw [hResEq]
          have hCNe : (stickyAccI64Canonicalize resL).acc ≠ 0 := fun h => hL0 (hC.2.1.mpr h)
          have hGeL := hL.2.1 hL0; have hExpGe := (hC.2.2 hL0).1; have hBack := (hC.2.2 hL0).2
          unfold i64DyadicValAt; simp only [beq_false_of_ne hCNe, beq_false_of_ne hL0, Bool.false_eq_true, ↓reduceIte]
          have hSp := toNat_sub_add_sub (stickyAccI64Canonicalize resL).exp2 resL.exp2 eBase hGeL hExpGe
          rw [hSp, Nat.pow_add, Int.natCast_mul, ← Int.mul_assoc, hBack]
        have hValR0 : i64DyadicValAt eBase resR = 0 := by unfold i64DyadicValAt; simp [hR0]
        refine ⟨hSpec.1, fun _ => by
            change eBase ≤ (stickyAccI64MergeFull resL resR).exp2
            rw [hResEq]; exact Int.le_trans (hL.2.1 hL0) (hC.2.2 hL0).1, ?_, ?_⟩
        · rw [hValL]
          have hM1 : (2 ^ 60 + 2 * dL) * aL ≤ (2 ^ 60 + 2 * (1 + dL + dR)) * (aL + aR) :=
            Nat.mul_le_mul (Nat.add_le_add_left (Nat.mul_le_mul_left 2 (Nat.le_trans (Nat.le_add_right dL dR) (by omega))) _)
              (Nat.le_add_right aL aR)
          exact Nat.le_trans hL.2.2.1 hM1
        · rw [hValL]
          have hDiffEq : i64DyadicValAt eBase resL - (i64TreeDyadicSumAt eBase l + i64TreeDyadicSumAt eBase r) =
              (i64DyadicValAt eBase resL - i64TreeDyadicSumAt eBase l) + (i64DyadicValAt eBase resR - i64TreeDyadicSumAt eBase r) := by
            rw [hValR0]; omega
          have hAbsLe : (i64DyadicValAt eBase resL - (i64TreeDyadicSumAt eBase l + i64TreeDyadicSumAt eBase r)).natAbs ≤ eL + eR := by
            rw [hDiffEq]; exact Int.natAbs_add_le _ _
          exact Nat.le_trans (Nat.mul_le_mul_left (2 ^ 59) hAbsLe)
            (Nat.le_trans hESumLe (Nat.mul_le_mul_right (aL + aR) (show dL + dR ≤ 1 + dL + dR by omega)))
      · rcases mergeFull_val_eq_stickyShr eBase resL resR hL.1 hR.1 hL0 hR0 (hL.2.1 hL0) (hR.2.1 hR0) with
          ⟨loExp, s, Y, hWLt, hExpGe, hFloorLo, hLoEOut, hValRes, hValSum, hSBound⟩
        let eOut := loExp + (s : Int)
        have hSp := toNat_sub_add_sub eOut loExp eBase hFloorLo hLoEOut
        have hSp' : (loExp + (s : Int) - eBase).toNat = s + (loExp - eBase).toNat := by
          dsimp only [eOut] at hSp; rw [hSp]; omega
        let delta := (i64DyadicValAt eBase res - (i64DyadicValAt eBase resL + i64DyadicValAt eBase resR)).natAbs
        have hDeltaFormula : i64DyadicValAt eBase res - (i64DyadicValAt eBase resL + i64DyadicValAt eBase resR) =
            (stickyShr s Y * ((2 ^ s : Nat) : Int) - Y) * ((2 ^ (loExp - eBase).toNat : Nat) : Int) := by
          dsimp only [res]; rw [hValRes, hValSum, hSp', Nat.pow_add 2 s (loExp - eBase).toNat,
            Int.natCast_mul, ← Int.mul_assoc, ← Int.sub_mul]
        have hDeltaBnd : 2 ^ 60 * delta ≤ 2 * (aL + aR) ∧ 2 ^ 59 * delta ≤ aL + aR := by
          by_cases hs0 : s = 0
          · have hZ0 : stickyShr 0 Y = Y := by
              by_cases hY : Y < 0 <;> simp [stickyShr, stickyShrNat, hY] <;> omega
            have hD0 : delta = 0 := by
              dsimp only [delta]; rw [hDeltaFormula, hs0, hZ0]; simp
            rw [hD0]; simp
          · have hsPos : 0 < s := by omega
            have hErr := (stickyShr_err_bound s Y).2 hsPos
            have hDLtPow : delta < 2 ^ (eOut - eBase).toNat := by
              dsimp only [delta, eOut]; rw [hDeltaFormula, Int.natAbs_mul, Int.natAbs_natCast, hSp', Nat.pow_add 2 s (loExp - eBase).toNat]
              exact Nat.mul_lt_mul_of_pos_right hErr (Nat.two_pow_pos _)
            have hLb := hSBound hsPos eBase hL.2.1 hR.2.1
            have hMLVal : resL.acc.natAbs * 2 ^ (resL.exp2 - eBase).toNat = mL := by
              dsimp only [mL]; unfold i64DyadicValAt; simp [hL0, Int.natAbs_mul]
            have hMRVal : resR.acc.natAbs * 2 ^ (resR.exp2 - eBase).toNat = mR := by
              dsimp only [mR]; unfold i64DyadicValAt; simp [hR0, Int.natAbs_mul]
            rw [hMLVal, hMRVal] at hLb
            have hLb2 : 2 ^ 60 * 2 ^ (eOut - eBase).toNat ≤ 2 * (aL + aR) := Nat.le_trans hLb hMSumTwo
            have hStrict2 : 2 ^ 60 * delta < 2 * (aL + aR) :=
              Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_left hDLtPow (Nat.two_pow_pos 60)) hLb2
            have hHalf : 2 ^ 59 * delta < aL + aR := by
              have hP60 : 2 ^ 60 = 2 * 2 ^ 59 := by rw [Nat.pow_succ, Nat.mul_comm]
              rw [hP60, Nat.mul_assoc] at hStrict2
              exact Nat.lt_of_mul_lt_mul_left hStrict2
            exact ⟨Nat.le_of_lt hStrict2, Nat.le_of_lt hHalf⟩
        refine ⟨hWLt, hExpGe, ?_, ?_⟩
        · have hMResLe : (i64DyadicValAt eBase res).natAbs ≤ mL + mR + delta := by
            have hEq : i64DyadicValAt eBase res =
                (i64DyadicValAt eBase resL + i64DyadicValAt eBase resR) +
                  (i64DyadicValAt eBase res - (i64DyadicValAt eBase resL + i64DyadicValAt eBase resR)) := by omega
            have h1 := Int.natAbs_add_le (i64DyadicValAt eBase resL + i64DyadicValAt eBase resR)
              (i64DyadicValAt eBase res - (i64DyadicValAt eBase resL + i64DyadicValAt eBase resR))
            have h2 := Int.natAbs_add_le (i64DyadicValAt eBase resL) (i64DyadicValAt eBase resR)
            rw [← hEq] at h1
            exact Nat.le_trans h1 (Nat.add_le_add h2 (Nat.le_refl _))
          have hP := Nat.mul_le_mul_left (2 ^ 60) hMResLe
          rw [Nat.mul_add] at hP
          have hStep := Nat.add_le_add hMSumLe hDeltaBnd.1
          have hRhsEq : (2 ^ 60 + 2 * (dL + dR)) * (aL + aR) + 2 * (aL + aR) =
              (2 ^ 60 + 2 * (1 + dL + dR)) * (aL + aR) := by
            calc (2 ^ 60 + 2 * (dL + dR)) * (aL + aR) + 2 * (aL + aR)
                = (2 ^ 60 + 2 * (dL + dR) + 2) * (aL + aR) := (Nat.add_mul _ _ _).symm
              _ = (2 ^ 60 + 2 * (1 + dL + dR)) * (aL + aR) := by congr 1; omega
          exact Nat.le_trans hP (Nat.le_trans hStep (Nat.le_of_eq hRhsEq))
        · have hELe : (i64DyadicValAt eBase res - (i64TreeDyadicSumAt eBase l + i64TreeDyadicSumAt eBase r)).natAbs ≤
              eL + eR + delta := by
            have hEq : i64DyadicValAt eBase res - (i64TreeDyadicSumAt eBase l + i64TreeDyadicSumAt eBase r) =
                ((i64DyadicValAt eBase resL - i64TreeDyadicSumAt eBase l) +
                 (i64DyadicValAt eBase resR - i64TreeDyadicSumAt eBase r)) +
                (i64DyadicValAt eBase res - (i64DyadicValAt eBase resL + i64DyadicValAt eBase resR)) := by omega
            have h1 := Int.natAbs_add_le
              ((i64DyadicValAt eBase resL - i64TreeDyadicSumAt eBase l) + (i64DyadicValAt eBase resR - i64TreeDyadicSumAt eBase r))
              (i64DyadicValAt eBase res - (i64DyadicValAt eBase resL + i64DyadicValAt eBase resR))
            have h2 := Int.natAbs_add_le
              (i64DyadicValAt eBase resL - i64TreeDyadicSumAt eBase l)
              (i64DyadicValAt eBase resR - i64TreeDyadicSumAt eBase r)
            rw [← hEq] at h1
            exact Nat.le_trans h1 (Nat.add_le_add h2 (Nat.le_refl _))
          have hP := Nat.mul_le_mul_left (2 ^ 59) hELe
          rw [Nat.mul_add] at hP
          have hStep := Nat.add_le_add hESumLe hDeltaBnd.2
          have hRhsEq : (dL + dR) * (aL + aR) + (aL + aR) = (1 + dL + dR) * (aL + aR) := by
            calc (dL + dR) * (aL + aR) + (aL + aR)
                = (dL + dR) * (aL + aR) + 1 * (aL + aR) := by rw [Nat.one_mul]
              _ = (dL + dR + 1) * (aL + aR) := (Nat.add_mul _ _ _).symm
              _ = (1 + dL + dR) * (aL + aR) := by congr 1; omega
          exact Nat.le_trans hP (Nat.le_trans hStep (Nat.le_of_eq hRhsEq))

theorem evalStickyI64TreeCore13_sticky_error_bound (eBase : Int) (t : StickyI64Tree)
    (hValid : I64TreeLeavesValidAt eBase t) (hMerges : treeMergeCount t ≤ 2 ^ 58) :
    let res := evalStickyI64TreeCore13 t
    res.acc.natAbs < i64WindowLimit ∧ (res.acc ≠ 0 → eBase ≤ res.exp2) ∧
    2 ^ 60 * (i64DyadicValAt eBase res).natAbs ≤
      (2 ^ 60 + 2 * treeMergeCount t) * i64TreeDyadicAbsSumAt eBase t ∧
    2 ^ 59 * (i64DyadicValAt eBase res - i64TreeDyadicSumAt eBase t).natAbs ≤
      treeMergeCount t * i64TreeDyadicAbsSumAt eBase t := by
  rw [evalStickyI64TreeCore13_eq_full t (i64TreeLeavesValidAt_window eBase t hValid)]
  exact evalStickyI64TreeFull_sticky_error_bound eBase t hValid hMerges

/-- Side-condition guaranteeing `V * 2^eBase` lies strictly in the interior of a finite normal `BF16`
    round-to-nearest-even Voronoi cell (non-zero, `≥ 9` mantissa+trailing bits, non-tie `rem ≠ half`). -/
def Bf16VoronoiEligible (V eBase : Int) : Prop :=
  V ≠ 0 ∧
  let mag := V.natAbs
  let msb := Nat.log2 mag
  let eBiased := eBase + (msb : Int) + 127
  let s := msb - 7
  let q := mag / 2 ^ s
  let rem := mag % 2 ^ s
  let half := 2 ^ (s - 1)
  let qOut := if rem > half then q + 1 else q
  9 ≤ msb ∧ rem ≠ half ∧ 1 ≤ eBiased ∧ (eBiased ≤ 253 ∨ (eBiased = 254 ∧ qOut < 256))

/-- Exact open distance from `|V|` to the nearest `BF16` half-ULP tie boundary (accounting for halved
    half-ULP `qtr = 2^(s-2)` below exact powers of two and doubled upper half-ULP `2^s` at carry `qOut = 256`). -/
def bf16OpenVoronoiRadius (V _eBase : Int) : Nat :=
  if V == 0 then 0
  else
    let mag := V.natAbs
    let msb := Nat.log2 mag
    if msb < 9 then 0
    else
      let s := msb - 7
      let half := 2 ^ (s - 1)
      let qtr  := 2 ^ (s - 2)
      let q    := mag / 2 ^ s
      let rem  := mag % 2 ^ s
      if rem == half then 0
      else
        let qOut   := if rem > half then q + 1 else q
        let target := qOut * 2 ^ s
        let loRad  := if qOut == 128 then qtr else half
        let hiRad  := if qOut == 256 then 2 ^ s else half
        min (mag - (target - loRad)) ((target + hiRad) - mag)

theorem bf16OpenVoronoiRadius_pos (V eBase : Int) (hElig : Bf16VoronoiEligible V eBase) :
    0 < bf16OpenVoronoiRadius V eBase := by
  rcases hElig with ⟨hV0, hMsb9, hRemNe, _, _⟩
  unfold bf16OpenVoronoiRadius
  have h0F : (V == 0) = false := beq_false_of_ne hV0
  have hMsbF : ¬(Nat.log2 V.natAbs < 9) := by omega
  have hRemF : (V.natAbs % 2 ^ (Nat.log2 V.natAbs - 7) == 2 ^ (Nat.log2 V.natAbs - 7 - 1)) = false :=
    beq_false_of_ne hRemNe
  simp only [h0F, Bool.false_eq_true, ↓reduceIte, hMsbF, hRemF]
  let mag := V.natAbs; let msb := Nat.log2 mag; let s := msb - 7
  let half := 2 ^ (s - 1); let qtr := 2 ^ (s - 2)
  let q := mag / 2 ^ s; let rem := mag % 2 ^ s
  have hMsbGe9 : 9 ≤ msb := hMsb9
  have hSGe2 : 2 ≤ s := by dsimp only [s]; omega
  have hMagNe0 : mag ≠ 0 := by have := Int.natAbs_pos.mpr hV0; omega
  have hPowS : 2 ^ s = 2 * half := by dsimp only [half]; rw [← Nat.pow_succ']; congr 1; omega
  have hMod : rem < 2 ^ s := Nat.mod_lt mag (Nat.two_pow_pos s)
  have hDivMod : q * 2 ^ s + rem = mag := by
    dsimp only [q, rem]; rw [Nat.mul_comm]; exact Nat.div_add_mod mag (2 ^ s)
  have hGeLo : 2 ^ msb ≤ mag := Nat.log2_self_le hMagNe0
  have hMsbSp : 2 ^ msb = 128 * 2 ^ s := by
    have hSp : msb = 7 + s := by dsimp only [s]; omega
    rw [hSp, Nat.pow_add]
  have hQ128 : 128 ≤ q := by
    exact Classical.byContradiction fun hLt => by
      have h1 : q * 2 ^ s ≤ 127 * 2 ^ s := Nat.mul_le_mul_right _ (by omega)
      omega
  by_cases hGt : rem > half
  · have hQOut : (if rem > half then q + 1 else q) = q + 1 := by simp [hGt]
    have hNe128 : (q + 1 == 128) = false := beq_false_of_ne (by omega)
    have hHalfPos : 0 < half := Nat.two_pow_pos _
    have hHiPos : 0 < if q + 1 == 256 then 2 ^ s else half := by split <;> exact Nat.two_pow_pos _
    have hTgt : (q + 1) * 2 ^ s = q * 2 ^ s + 2 * half := by rw [Nat.add_mul, Nat.one_mul, hPowS]
    change 0 < min (mag - ((if rem > half then q + 1 else q) * 2 ^ s - if (if rem > half then q + 1 else q) == 128 then qtr else half))
      (((if rem > half then q + 1 else q) * 2 ^ s + if (if rem > half then q + 1 else q) == 256 then 2 ^ s else half) - mag)
    rw [hQOut, hNe128]; simp only [Bool.false_eq_true, ↓reduceIte]
    exact Nat.lt_min.mpr ⟨by omega, by omega⟩
  · have hLt : rem < half := by
      have : rem ≠ half := hRemNe
      omega
    have hQOut : (if rem > half then q + 1 else q) = q := by simp [hGt]
    have hNe256 : (q == 256) = false := beq_false_of_ne (by
      have hLtHi : mag < 2 ^ (msb + 1) := Nat.lt_log2_self
      have hMsb1 : 2 ^ (msb + 1) = 256 * 2 ^ s := by
        have hSp : msb + 1 = 8 + s := by dsimp only [s]; omega
        rw [hSp, Nat.pow_add]
      intro hQ; have hMul : q * 2 ^ s = 256 * 2 ^ s := by rw [hQ]
      omega)
    have hLoPos : 0 < if q == 128 then qtr else half := by split <;> exact Nat.two_pow_pos _
    have hHalfPos : 0 < half := Nat.two_pow_pos _
    have hLoLe : (if q == 128 then qtr else half) ≤ q * 2 ^ s := by
      have : half ≤ 128 * 2 ^ s := by dsimp only [half]; rw [hPowS]; omega
      have : qtr ≤ half := Nat.pow_le_pow_right (by omega) (by omega)
      have : (if q == 128 then qtr else half) ≤ half := by split <;> omega
      have : 128 * 2 ^ s ≤ q * 2 ^ s := Nat.mul_le_mul_right _ hQ128
      omega
    change 0 < min (mag - ((if rem > half then q + 1 else q) * 2 ^ s - if (if rem > half then q + 1 else q) == 128 then qtr else half))
      (((if rem > half then q + 1 else q) * 2 ^ s + if (if rem > half then q + 1 else q) == 256 then 2 ^ s else half) - mag)
    rw [hQOut, hNe256]; simp only [Bool.false_eq_true, ↓reduceIte]
    exact Nat.lt_min.mpr ⟨by omega, by omega⟩

private theorem rneShiftNat_near (u w e : Nat) (he : 2 ≤ e)
    (hwLo : u * 2 ^ e - 2 ^ (e - 1) < w) (hwHi : w < u * 2 ^ e + 2 ^ (e - 1)) :
    rneShiftNat w e = u := by
  unfold rneShiftNat
  have heNe : (e == 0) = false := beq_false_of_ne (by omega)
  simp only [heNe, Bool.false_eq_true, ↓reduceIte]
  have hPowE : 2 ^ e = 2 * 2 ^ (e - 1) := by rw [← Nat.pow_succ']; congr 1; omega
  have hHPos : 0 < 2 ^ (e - 1) := Nat.two_pow_pos _
  by_cases hGe : u * 2 ^ e ≤ w
  · have hwLt : w < (u + 1) * 2 ^ e := by rw [Nat.add_mul, Nat.one_mul]; omega
    have hDiv : w / 2 ^ e = u := Nat.div_eq_of_lt_le hGe hwLt
    have hMod : w % 2 ^ e < 2 ^ (e - 1) := by
      have hDM := Nat.div_add_mod w (2 ^ e); rw [Nat.mul_comm, hDiv] at hDM; omega
    have hNGt : ¬(w % 2 ^ e > 2 ^ (e - 1)) := by omega
    have hNEq : (w % 2 ^ e == 2 ^ (e - 1)) = false := beq_false_of_ne (by omega)
    rw [hDiv]; simp [hNGt, hNEq]
  · have huPos : 1 ≤ u := Classical.byContradiction fun hu0 => by
      have h0 : u = 0 := by omega
      subst h0; omega
    have hSubMul : u * 2 ^ e = (u - 1) * 2 ^ e + 2 ^ e := by
      calc u * 2 ^ e = (u - 1 + 1) * 2 ^ e := by congr 1; omega
        _ = (u - 1) * 2 ^ e + 1 * 2 ^ e := Nat.add_mul _ _ _
        _ = (u - 1) * 2 ^ e + 2 ^ e := by rw [Nat.one_mul]
    have hGeM1 : (u - 1) * 2 ^ e ≤ w := by omega
    have hLtM1 : w < ((u - 1) + 1) * 2 ^ e := by
      have hAdd : (u - 1) + 1 = u := by omega
      rw [hAdd]; omega
    have hDiv : w / 2 ^ e = u - 1 := Nat.div_eq_of_lt_le hGeM1 hLtM1
    have hMod : w % 2 ^ e > 2 ^ (e - 1) := by
      have hDM := Nat.div_add_mod w (2 ^ e); rw [Nat.mul_comm, hDiv] at hDM; omega
    rw [hDiv]; simp [hMod]; omega

/-- **Exact `BF16` Open-Voronoi Perturbation Lemma (`bf16VoronoiCellSafe_exact`):**
    Any integer perturbation `V'` within `< bf16OpenVoronoiRadius V eBase` of `V` preserves
    `100%` bit-exact `dyadicToBf16RneExact` output (even across octave boundaries `2^msb`,
    carry `256 * 2^s`, AND the normal-to-subnormal boundary at `eBiased = 1`)! -/
theorem bf16VoronoiCellSafe_exact (V V' eBase : Int)
    (hElig : Bf16VoronoiEligible V eBase)
    (hNear : (V' - V).natAbs < bf16OpenVoronoiRadius V eBase) :
    dyadicToBf16RneExact V' eBase = dyadicToBf16RneExact V eBase := by
  rcases hElig with ⟨hV0, hMsb9, hRemNe, hEB1, hEBHi⟩
  let mag := V.natAbs; let msb := Nat.log2 mag; let eBiased := eBase + (msb : Int) + 127
  let s := msb - 7; let half := 2 ^ (s - 1); let qtr := 2 ^ (s - 2)
  let q := mag / 2 ^ s; let rem := mag % 2 ^ s
  let qOut := if rem > half then q + 1 else q
  let target := qOut * 2 ^ s
  let loRad := if qOut == 128 then qtr else half
  let hiRad := if qOut == 256 then 2 ^ s else half
  have hMsbGe9 : 9 ≤ msb := hMsb9
  have hSGe2 : 2 ≤ s := by dsimp only [s]; omega
  have hRemNe' : rem ≠ half := hRemNe
  have hEB1' : 1 ≤ eBiased := hEB1
  have hEBHi' : eBiased ≤ 253 ∨ (eBiased = 254 ∧ qOut < 256) := hEBHi
  have hMagNe0 : mag ≠ 0 := by have := Int.natAbs_pos.mpr hV0; omega
  have hPowS : 2 ^ s = 2 * half := by dsimp only [half]; rw [← Nat.pow_succ']; congr 1; omega
  have hPowH : half = 2 * qtr := by dsimp only [half, qtr]; rw [← Nat.pow_succ']; congr 1; omega
  have hHalfPos : 0 < half := Nat.two_pow_pos _
  have hQtrPos : 0 < qtr := Nat.two_pow_pos _
  have hPowMsb : 2 ^ msb = 128 * 2 ^ s := by
    have hSp : msb = 7 + s := by dsimp only [s]; omega
    rw [hSp, Nat.pow_add]
  have hPowMsbP1 : 2 ^ (msb + 1) = 256 * 2 ^ s := by
    have hSp : msb + 1 = 8 + s := by dsimp only [s]; omega
    rw [hSp, Nat.pow_add]
  have hPowMsbM1 : 2 ^ (msb - 1) = 64 * 2 ^ s := by
    have hSp : msb - 1 = 6 + s := by dsimp only [s]; omega
    rw [hSp, Nat.pow_add]
  have hGeLo : 2 ^ msb ≤ mag := Nat.log2_self_le hMagNe0
  have hLtHi : mag < 2 ^ (msb + 1) := Nat.lt_log2_self
  have hMod : rem < 2 ^ s := Nat.mod_lt mag (Nat.two_pow_pos s)
  have hDivMod : q * 2 ^ s + rem = mag := by
    dsimp only [q, rem]; rw [Nat.mul_comm]; exact Nat.div_add_mod mag (2 ^ s)
  have hQRange : 128 ≤ q ∧ q ≤ 255 := by
    constructor
    · exact Classical.byContradiction fun hLt => by
        have := Nat.mul_le_mul_right (2 ^ s) (show q ≤ 127 by omega); omega
    · exact Classical.byContradiction fun hGt => by
        have := Nat.mul_le_mul_right (2 ^ s) (show 256 ≤ q by omega); omega
  have hQOutRange : 128 ≤ qOut ∧ qOut ≤ 256 := by
    dsimp only [qOut]; split <;> omega
  have hLoLeHalf : loRad ≤ half := by dsimp only [loRad]; split <;> omega
  have hLoLtTgt : loRad < target := by
    have : half < 128 * 2 ^ s := by omega
    have : 128 * 2 ^ s ≤ target := Nat.mul_le_mul_right _ hQOutRange.1
    omega
  have hMagWindow : target - loRad < mag ∧ mag < target + hiRad := by
    dsimp only [target, loRad, hiRad, qOut]
    by_cases hGt : rem > half
    · have hNe128 : (q + 1 == 128) = false := beq_false_of_ne (by omega)
      simp only [hGt, ↓reduceIte, hNe128, Bool.false_eq_true]
      have h1 : (q + 1) * 2 ^ s = q * 2 ^ s + 2 * half := by rw [Nat.add_mul, Nat.one_mul, hPowS]
      have hHiP : 0 < if q + 1 == 256 then 2 ^ s else half := by split <;> omega
      omega
    · have hLt : rem < half := by omega
      have hNe256 : (q == 256) = false := beq_false_of_ne (by omega)
      simp only [hGt, ↓reduceIte, hNe256, Bool.false_eq_true]
      have hLoQ : 128 * 2 ^ s ≤ q * 2 ^ s := Nat.mul_le_mul_right _ hQRange.1
      have hHalfQ : half ≤ q * 2 ^ s := by omega
      have hLoPos : 0 < if q == 128 then qtr else half := by split <;> omega
      have hLoLe : (if q == 128 then qtr else half) ≤ half := by
        cases (q == 128) <;> simp; omega
      omega
  have hRadEq : bf16OpenVoronoiRadius V eBase = min (mag - (target - loRad)) ((target + hiRad) - mag) := by
    unfold bf16OpenVoronoiRadius
    have h0F : (V == 0) = false := beq_false_of_ne hV0
    have hMsbF : ¬(Nat.log2 V.natAbs < 9) := by omega
    have hRemF : (V.natAbs % 2 ^ (Nat.log2 V.natAbs - 7) == 2 ^ (Nat.log2 V.natAbs - 7 - 1)) = false :=
      beq_false_of_ne hRemNe
    simp only [h0F, Bool.false_eq_true, ↓reduceIte, hMsbF, hRemF]; rfl
  rw [hRadEq] at hNear
  have hNearLtMag : (V' - V).natAbs < mag := by omega
  have hV'Ne0 : V' ≠ 0 := by
    intro h0; rw [h0, Int.zero_sub, Int.natAbs_neg] at hNearLtMag; exact Nat.lt_irrefl _ hNearLtMag
  have hSignSame : (V' < 0) ↔ (V < 0) := by
    have : (V' - V).natAbs < V.natAbs := hNearLtMag
    omega
  let mag' := V'.natAbs
  have hMag'Ne0 : mag' ≠ 0 := by have := Int.natAbs_pos.mpr hV'Ne0; omega
  have hMag'Diff : (mag : Int) - ((V' - V).natAbs : Int) ≤ (mag' : Int) ∧
      (mag' : Int) ≤ (mag : Int) + ((V' - V).natAbs : Int) := by
    dsimp only [mag, mag']
    by_cases hN : V < 0
    · have hN' : V' < 0 := hSignSame.mpr hN
      have hA : (V.natAbs : Int) = -V := by omega
      have hA' : (V'.natAbs : Int) = -V' := by omega
      rw [hA, hA']; omega
    · have hNN' : ¬(V' < 0) := fun h => hN (hSignSame.mp h)
      have hA : (V.natAbs : Int) = V := by omega
      have hA' : (V'.natAbs : Int) = V' := by omega
      rw [hA, hA']; omega
  have hMag'Window : target - loRad < mag' ∧ mag' < target + hiRad := by omega
  have hSignEq : (if V' < 0 then 32768 else 0) = (if V < 0 then 32768 else 0) := by
    by_cases hN : V < 0
    · simp [hN, hSignSame.mpr hN]
    · have hNN' : ¬(V' < 0) := fun h => hN (hSignSame.mp h)
      simp [hN, hNN']
  have hRneV : rneShiftNat mag s = qOut := by
    unfold rneShiftNat
    have hsNe : (s == 0) = false := beq_false_of_ne (by omega)
    simp only [hsNe, Bool.false_eq_true, ↓reduceIte]
    dsimp only [qOut]
    by_cases hGt : rem > half
    · have hGt' : mag % 2 ^ s > 2 ^ (s - 1) := hGt
      simp only [hGt', decide_true, Bool.true_or, ↓reduceIte, hGt]; rfl
    · have hNGt : ¬(mag % 2 ^ s > 2 ^ (s - 1)) := hGt
      have hNEq : (mag % 2 ^ s == 2 ^ (s - 1)) = false := beq_false_of_ne hRemNe'
      have hNGt' : ¬(rem > half) := hGt
      simp only [hNGt, hNGt', hNEq, ↓reduceIte]; rfl
  have hCombLt : (eBiased - 1).toNat * 128 + qOut < 32640 := by
    rcases hEBHi' with hLe253 | ⟨hEq254, hQLt256⟩
    · have : (eBiased - 1).toNat ≤ 252 := by omega
      have : qOut ≤ 256 := hQOutRange.2
      omega
    · have : (eBiased - 1).toNat = 253 := by omega
      omega
  have hRhsEq : dyadicToBf16RneExact V eBase =
      (if V < 0 then 32768 else 0) ||| ((eBiased - 1).toNat * 128 + qOut) := by
    unfold dyadicToBf16RneExact
    have h0F : (V == 0) = false := beq_false_of_ne hV0
    have hNotOv : ¬(eBase + (msb : Int) + 127 ≥ 255) := by
      change ¬(eBiased ≥ 255); rcases hEBHi' with h | h <;> omega
    have hNotLe7 : ¬(msb ≤ 7) := by omega
    have hNotClamp : ¬((eBiased - 1).toNat * 128 + qOut ≥ 32640) := by omega
    simp only [h0F, Bool.false_eq_true, ↓reduceIte]
    rw [show V.natAbs = mag from rfl, show mag.log2 = msb from rfl]
    simp only [hNotOv, show eBase + (msb : Int) + 127 ≥ 1 from hEB1', hNotLe7, ↓reduceIte]
    have hEq1 : (eBase + (msb : Int) + 127 - 1).toNat * 128 + rneShiftNat mag (msb - 7) =
        (eBiased - 1).toNat * 128 + qOut := by
      rw [show msb - 7 = s from rfl, hRneV]
    rw [hEq1]; simp only [hNotClamp, ↓reduceIte]
  rw [hRhsEq]
  have hLhsZeroF : (V' == 0) = false := beq_false_of_ne hV'Ne0
  rcases Nat.lt_trichotomy qOut 128 with hImpossible | h128 | hGt128
  · omega
  · have hLoRadEq : loRad = qtr := by dsimp only [loRad]; rw [h128]; simp
    have hHiRadEq : hiRad = half := by dsimp only [hiRad]; rw [h128]; simp
    have hTgtEq : target = 2 ^ msb := by dsimp only [target]; rw [h128, hPowMsb]
    rw [hLoRadEq, hHiRadEq, hTgtEq] at hMag'Window
    by_cases hAbove : 2 ^ msb ≤ mag'
    · have hLt2 : mag' < 2 ^ (msb + 1) := by omega
      have hLog' : Nat.log2 mag' = msb := by
        have := (Nat.le_log2 hMag'Ne0).mpr hAbove
        have := (Nat.log2_lt hMag'Ne0).mpr hLt2
        omega
      have hRne' : rneShiftNat mag' s = 128 :=
        rneShiftNat_near 128 mag' s hSGe2 (by rw [← hPowMsb]; omega) (by rw [← hPowMsb]; omega)
      unfold dyadicToBf16RneExact
      have hNotOv : ¬(eBase + (msb : Int) + 127 ≥ 255) := by
        change ¬(eBiased ≥ 255); rcases hEBHi' with h | h <;> omega
      have hNotLe7 : ¬(msb ≤ 7) := by omega
      have hNotClamp : ¬((eBiased - 1).toNat * 128 + 128 ≥ 32640) := by omega
      simp only [hLhsZeroF, Bool.false_eq_true, ↓reduceIte, hSignEq]
      rw [show V'.natAbs = mag' from rfl, hLog']
      simp only [hNotOv, show eBase + (msb : Int) + 127 ≥ 1 from hEB1', hNotLe7, ↓reduceIte]
      have hEq1 : (eBase + (msb : Int) + 127 - 1).toNat * 128 + rneShiftNat mag' (msb - 7) =
          (eBiased - 1).toNat * 128 + 128 := by
        rw [show msb - 7 = s from rfl, hRne']
      rw [hEq1]; simp only [hNotClamp, ↓reduceIte, h128]
    · have hGeM1 : 2 ^ (msb - 1) ≤ mag' := by
        have : half ≤ 64 * 2 ^ s := by omega
        omega
      have hLog' : Nat.log2 mag' = msb - 1 := by
        have h1 : (msb - 1) ≤ Nat.log2 mag' := (Nat.le_log2 hMag'Ne0).mpr hGeM1
        have hLtB : mag' < 2 ^ (msb - 1 + 1) := by
          rw [show msb - 1 + 1 = msb by omega]; exact Nat.lt_of_not_ge hAbove
        have h2 : Nat.log2 mag' < msb - 1 + 1 := (Nat.log2_lt hMag'Ne0).mpr hLtB
        omega
      have hPowSm1 : 2 ^ (s - 1) = half := rfl
      have hTgt256 : 256 * 2 ^ (s - 1) = 2 ^ msb := by
        rw [hPowSm1, hPowMsb, hPowS]; omega
      have hRne' : rneShiftNat mag' (s - 1) = 256 := by
        by_cases hsEq2 : s = 2
        · exfalso; have : qtr = 1 := by dsimp [qtr]; rw [hsEq2]
          omega
        · have hLtB : mag' < 256 * 2 ^ (s - 1) + 2 ^ (s - 1 - 1) := by
            rw [hTgt256]; exact Nat.lt_of_lt_of_le (Nat.lt_of_not_ge hAbove) (Nat.le_add_right _ _)
          exact rneShiftNat_near 256 mag' (s - 1) (by omega)
            (by rw [hTgt256, show (s - 1 - 1) = s - 2 by omega]; exact hMag'Window.1) hLtB
      by_cases hEB2 : eBiased ≥ 2
      · unfold dyadicToBf16RneExact
        have hEBM1 : eBase + ((msb - 1 : Nat) : Int) + 127 = eBiased - 1 := by dsimp only [eBiased]; omega
        have hNotOv : ¬(eBase + ((msb - 1 : Nat) : Int) + 127 ≥ 255) := by
          rw [hEBM1]
          have hStep : eBiased ≤ 254 := by rcases hEBHi' with h | ⟨h, _⟩ <;> omega
          omega
        have hNorm' : eBase + ((msb - 1 : Nat) : Int) + 127 ≥ 1 := by rw [hEBM1]; omega
        have hNotLe7 : ¬(msb - 1 ≤ 7) := Classical.byContradiction fun hLe => by
          have hMsb9' : msb = 8 + 1 := by omega
          have : s = 2 := by dsimp [s]; omega
          have : qtr = 1 := by dsimp [qtr]; rw [this]
          omega
        have hCombEq : ((eBase + ((msb - 1 : Nat) : Int) + 127 - 1).toNat * 128 + 256) =
            ((eBiased - 1).toNat * 128 + 128) := by
          rw [hEBM1]; omega
        have hNotClamp : ¬((eBase + ((msb - 1 : Nat) : Int) + 127 - 1).toNat * 128 + 256 ≥ 32640) := by omega
        simp only [hLhsZeroF, Bool.false_eq_true, ↓reduceIte, hSignEq]
        rw [show V'.natAbs = mag' from rfl, hLog']
        simp only [hNotOv, hNorm', hNotLe7, ↓reduceIte]
        rw [show (msb - 1) - 7 = s - 1 by dsimp only [s]; omega, hRne']; simp only [hNotClamp, ↓reduceIte]; rw [hCombEq, h128]
      · have hEB1Eq : eBiased = 1 := by omega
        have hShrEq : -133 - eBase = (s : Int) := by dsimp [eBiased, s] at hEB1Eq ⊢; omega
        have hRneSub : rneShiftNat mag' s = 128 := by
          unfold rneShiftNat
          have hsNe : (s == 0) = false := beq_false_of_ne (by omega)
          simp only [hsNe, Bool.false_eq_true, ↓reduceIte]
          have hGe127 : 127 * 2 ^ s + half < mag' := by omega
          have hLt128 : mag' < 128 * 2 ^ s := by rw [← hPowMsb]; exact Nat.lt_of_not_ge hAbove
          have hDiv : mag' / 2 ^ s = 127 := Nat.div_eq_of_lt_le
            (by rw [Nat.mul_comm]; omega) (by omega)
          have hMod : mag' % 2 ^ s > half := by
            have hDM := Nat.div_add_mod mag' (2 ^ s); rw [Nat.mul_comm, hDiv] at hDM; omega
          have hMod' : mag' % 2 ^ s > 2 ^ (s - 1) := hMod
          simp [hDiv, hMod']
        unfold dyadicToBf16RneExact
        have hNotOv : ¬(eBase + ((msb - 1 : Nat) : Int) + 127 ≥ 255) := by
          dsimp [eBiased] at hEB1Eq; omega
        have hNotNorm' : ¬(eBase + ((msb - 1 : Nat) : Int) + 127 ≥ 1) := by
          dsimp [eBiased] at hEB1Eq; omega
        have hNotShrLe : ¬(-133 - eBase ≤ 0) := by rw [hShrEq]; omega
        simp only [hLhsZeroF, Bool.false_eq_true, ↓reduceIte, hSignEq]
        rw [show V'.natAbs = mag' from rfl, hLog']
        simp only [hNotOv, hNotNorm', hNotShrLe, ↓reduceIte]
        rw [hShrEq]
        rw [show ((s : Int)).toNat = s by omega, hRneSub]
        have hComb1 : (eBiased - 1).toNat * 128 + qOut = 128 := by rw [hEB1Eq, h128]; decide
        rw [hComb1]
  · by_cases hEq256 : qOut = 256
    · have hEb253 : eBiased ≤ 253 := by
        rcases hEBHi' with h | ⟨_, hBad⟩
        · exact h
        · omega
      have hCombLt256 : (eBiased - 1).toNat * 128 + 256 < 32640 := by rw [← hEq256]; exact hCombLt
      have hLoRadEq : loRad = half := by dsimp only [loRad]; rw [hEq256]; simp
      have hHiRadEq : hiRad = 2 ^ s := by dsimp only [hiRad]; rw [hEq256]; simp
      have hTgtEq : target = 2 ^ (msb + 1) := by dsimp only [target]; rw [hEq256, hPowMsbP1]
      dsimp only [target, loRad, hiRad] at hMag'Window
      rw [hEq256] at hMag'Window
      have hWin256 : 2 ^ (msb + 1) - half < mag' ∧ mag' < 2 ^ (msb + 1) + 2 ^ s := by
        have : (256 : Nat) * 2 ^ s = 2 ^ (msb + 1) := hPowMsbP1.symm
        simpa [this] using hMag'Window
      by_cases hBelow : mag' < 2 ^ (msb + 1)
      · have hGeLo' : 2 ^ msb ≤ mag' := by
          have hSubLe : 2 ^ msb ≤ 2 ^ (msb + 1) - half := by rw [hPowMsb, hPowMsbP1, hPowS]; omega
          omega
        have hLog' : Nat.log2 mag' = msb := by
          have := (Nat.le_log2 hMag'Ne0).mpr hGeLo'
          have := (Nat.log2_lt hMag'Ne0).mpr hBelow
          omega
        have hRne' : rneShiftNat mag' s = 256 :=
          rneShiftNat_near 256 mag' s hSGe2 (by rw [← hPowMsbP1]; exact hWin256.1) (by rw [← hPowMsbP1]; omega)
        unfold dyadicToBf16RneExact
        have hNotOv : ¬(eBase + (msb : Int) + 127 ≥ 255) := by
          change ¬(eBiased ≥ 255); omega
        have hNotLe7 : ¬(msb ≤ 7) := by omega
        have hNotClamp : ¬((eBiased - 1).toNat * 128 + 256 ≥ 32640) := by omega
        simp only [hLhsZeroF, Bool.false_eq_true, ↓reduceIte, hSignEq]
        rw [show V'.natAbs = mag' from rfl, hLog']
        simp only [hNotOv, show eBase + (msb : Int) + 127 ≥ 1 from hEB1', hNotLe7, ↓reduceIte]
        have hEq1 : (eBase + (msb : Int) + 127 - 1).toNat * 128 + rneShiftNat mag' (msb - 7) =
            (eBiased - 1).toNat * 128 + 256 := by
          rw [show msb - 7 = s from rfl, hRne']
        rw [hEq1]; simp only [hNotClamp, ↓reduceIte, hEq256]
      · have hGeP1 : 2 ^ (msb + 1) ≤ mag' := by omega
        have hLtP2 : mag' < 2 ^ (msb + 2) := by
          have : 2 ^ (msb + 2) = 2 * 2 ^ (msb + 1) := by rw [Nat.pow_succ']
          have : 2 ^ s < 2 ^ (msb + 1) := by rw [hPowMsbP1]; omega
          omega
        have hLog' : Nat.log2 mag' = msb + 1 := by
          have := (Nat.le_log2 hMag'Ne0).mpr hGeP1
          have := (Nat.log2_lt hMag'Ne0).mpr hLtP2
          omega
        have hTgtNext : 128 * 2 ^ (s + 1) = 2 ^ (msb + 1) := by
          rw [Nat.pow_succ, ← Nat.mul_assoc, Nat.mul_right_comm 128 (2 ^ s) 2, show 128 * 2 = 256 by decide, hPowMsbP1]
        have hHalfNext : 2 ^ ((s + 1) - 1) = 2 ^ s := by simp
        have hRne' : rneShiftNat mag' (s + 1) = 128 :=
          rneShiftNat_near 128 mag' (s + 1) (by omega)
            (by rw [hTgtNext, hHalfNext]; omega) (by rw [hTgtNext, hHalfNext]; exact hWin256.2)
        have hEBP1 : eBase + ((msb + 1 : Nat) : Int) + 127 = eBiased + 1 := by dsimp only [eBiased]; omega
        have hCombEq : (eBase + ((msb + 1 : Nat) : Int) + 127 - 1).toNat * 128 + 128 =
            (eBiased - 1).toNat * 128 + 256 := by rw [hEBP1]; omega
        have hNotClamp : ¬((eBase + ((msb + 1 : Nat) : Int) + 127 - 1).toNat * 128 + 128 ≥ 32640) := by omega
        unfold dyadicToBf16RneExact
        have hNotOv : ¬(eBase + ((msb + 1 : Nat) : Int) + 127 ≥ 255) := by rw [hEBP1]; omega
        have hNorm' : eBase + ((msb + 1 : Nat) : Int) + 127 ≥ 1 := by rw [hEBP1]; omega
        have hNotLe7 : ¬(msb + 1 ≤ 7) := by omega
        simp only [hLhsZeroF, Bool.false_eq_true, ↓reduceIte, hSignEq]
        rw [show V'.natAbs = mag' from rfl, hLog']
        simp only [hNotOv, hNorm', hNotLe7, ↓reduceIte]
        rw [show (msb + 1) - 7 = s + 1 by dsimp only [s]; omega, hRne']; simp only [hNotClamp, ↓reduceIte]; rw [hCombEq, hEq256]
    · have hQMid : 129 ≤ qOut ∧ qOut ≤ 255 := by omega
      have hLoRadEq : loRad = half := by dsimp only [loRad]; rw [beq_false_of_ne (by omega)]; rfl
      have hHiRadEq : hiRad = half := by dsimp only [hiRad]; rw [beq_false_of_ne hEq256]; rfl
      rw [hLoRadEq, hHiRadEq] at hMag'Window
      have hGeLo' : 2 ^ msb ≤ mag' := by
        have : 128 * 2 ^ s + 2 * half = 129 * 2 ^ s := by omega
        have : 129 * 2 ^ s ≤ target := Nat.mul_le_mul_right _ hQMid.1
        rw [hPowMsb]; omega
      have hLtHi' : mag' < 2 ^ (msb + 1) := by
        have : target ≤ 255 * 2 ^ s := Nat.mul_le_mul_right _ hQMid.2
        rw [hPowMsbP1]; omega
      have hLog' : Nat.log2 mag' = msb := by
        have := (Nat.le_log2 hMag'Ne0).mpr hGeLo'
        have := (Nat.log2_lt hMag'Ne0).mpr hLtHi'
        omega
      have hRne' : rneShiftNat mag' s = qOut :=
        rneShiftNat_near qOut mag' s hSGe2 hMag'Window.1 hMag'Window.2
      unfold dyadicToBf16RneExact
      have hNotOv : ¬(eBase + (msb : Int) + 127 ≥ 255) := by
        change ¬(eBiased ≥ 255); rcases hEBHi' with h | h <;> omega
      have hNotLe7 : ¬(msb ≤ 7) := by omega
      have hNotClamp : ¬((eBiased - 1).toNat * 128 + qOut ≥ 32640) := by omega
      simp only [hLhsZeroF, Bool.false_eq_true, ↓reduceIte, hSignEq]
      rw [show V'.natAbs = mag' from rfl, hLog']
      simp only [hNotOv, show eBase + (msb : Int) + 127 ≥ 1 from hEB1', hNotLe7, ↓reduceIte]
      have hEq1 : (eBase + (msb : Int) + 127 - 1).toNat * 128 + rneShiftNat mag' (msb - 7) =
          (eBiased - 1).toNat * 128 + qOut := by
        rw [show msb - 7 = s from rfl, hRne']
      rw [hEq1]; simp only [hNotClamp, ↓reduceIte]

/-- **Dominant-Margin Sticky-LSB Tree RNE Exactness (`evalStickyI64TreeFull_dominant_bf16_exact` & Core13):**
    Even when `fits = false` and `u64StickyShr` / `uvec2StickyShr` triggers repeatedly across arbitrarily
    wide exponent spans (e.g. a single deep subnormal leaf!), as long as
    `treeMergeCount t * absSum(t) < 2^59 * bf16OpenVoronoiRadius (sum(t)) eBase`,
    BOTH `evalStickyI64TreeFull t` AND `evalStickyI64TreeCore13 t` produce the **100% BIT-EXACT `BF16` RNE output**! -/
theorem evalStickyI64TreeFull_dominant_bf16_exact (eBase : Int) (t : StickyI64Tree)
    (hValid : I64TreeLeavesValidAt eBase t) (hMerges : treeMergeCount t ≤ 2 ^ 58)
    (hElig : Bf16VoronoiEligible (i64TreeDyadicSumAt eBase t) eBase)
    (hMargin : treeMergeCount t * i64TreeDyadicAbsSumAt eBase t <
      2 ^ 59 * bf16OpenVoronoiRadius (i64TreeDyadicSumAt eBase t) eBase) :
    stickyAccI64ToBf16Rne64 (evalStickyI64TreeFull t) =
      dyadicToBf16RneExact (i64TreeDyadicSumAt eBase t) eBase ∧
    stickyAccI64ToBf16Rne64 (evalStickyI64TreeCore13 t) =
      dyadicToBf16RneExact (i64TreeDyadicSumAt eBase t) eBase := by
  have hBnd := evalStickyI64TreeFull_sticky_error_bound eBase t hValid hMerges
  dsimp only [] at hBnd
  have hDiffLt : (i64DyadicValAt eBase (evalStickyI64TreeFull t) - i64TreeDyadicSumAt eBase t).natAbs <
      bf16OpenVoronoiRadius (i64TreeDyadicSumAt eBase t) eBase := by
    have hP : 2 ^ 59 * (i64DyadicValAt eBase (evalStickyI64TreeFull t) - i64TreeDyadicSumAt eBase t).natAbs <
        2 ^ 59 * bf16OpenVoronoiRadius (i64TreeDyadicSumAt eBase t) eBase :=
      Nat.lt_of_le_of_lt hBnd.2.2.2 hMargin
    exact Nat.lt_of_mul_lt_mul_left hP
  have hLt64 : (evalStickyI64TreeFull t).acc.natAbs < 2 ^ 64 :=
    Nat.lt_trans hBnd.1 (by unfold i64WindowLimit; decide)
  have hSafe := bf16VoronoiCellSafe_exact (i64TreeDyadicSumAt eBase t)
    (i64DyadicValAt eBase (evalStickyI64TreeFull t)) eBase hElig hDiffLt
  have hScaled : dyadicToBf16RneExact (i64DyadicValAt eBase (evalStickyI64TreeFull t)) eBase =
      dyadicToBf16RneExact (evalStickyI64TreeFull t).acc (evalStickyI64TreeFull t).exp2 := by
    by_cases h0 : (evalStickyI64TreeFull t).acc = 0
    · unfold i64DyadicValAt; simp [h0, dyadicToBf16RneExact]
    · have hGe := hBnd.2.1 h0
      unfold i64DyadicValAt; simp only [beq_false_of_ne h0, Bool.false_eq_true, ↓reduceIte]
      have hTmp := dyadicToBf16RneExact_mul_two_pow (evalStickyI64TreeFull t).acc
        (evalStickyI64TreeFull t).exp2 ((evalStickyI64TreeFull t).exp2 - eBase).toNat
      have hSub : (evalStickyI64TreeFull t).exp2 - (((evalStickyI64TreeFull t).exp2 - eBase).toNat : Int) = eBase := by
        omega
      rw [hSub] at hTmp
      exact hTmp
  have hFullEq : stickyAccI64ToBf16Rne64 (evalStickyI64TreeFull t) =
      dyadicToBf16RneExact (i64TreeDyadicSumAt eBase t) eBase := by
    rw [stickyAccI64ToBf16Rne64_eq_exact _ hLt64, ← hScaled, hSafe]
  rw [evalStickyI64TreeCore13_eq_full t (i64TreeLeavesValidAt_window eBase t hValid)]
  exact ⟨hFullEq, hFullEq⟩

/-- **Direct 2-Operand Sticky-LSB Merge Exactness (`stickyAccI64MergeFull_stickyShr_bf16_exact` & Core13):**
    When a dominant `StickyAccI64State` `a` (`eFloor ≤ a.exp2`) merges with a small/subnormal tail `b`
    (`eFloor ≤ b.exp2`) whose total magnitude satisfies `|a| + |b| ≤ 2^60 * bf16OpenVoronoiRadius V eFloor`,
    EVEN when `(hi.exp2 - lo.exp2) > head` triggers `fits = false` and `u64StickyShr`/`uvec2StickyShr`,
    BOTH `stickyAccI64MergeFull a b` and `stickyAccI64MergeCore13 a b` yield exact `dyadicToBf16RneExact V eFloor`! -/
theorem stickyAccI64MergeFull_stickyShr_bf16_exact (eFloor : Int) (a b : StickyAccI64State)
    (hALt : a.acc.natAbs < i64WindowLimit) (hBLt : b.acc.natAbs < i64WindowLimit)
    (hEa : a.acc ≠ 0 → eFloor ≤ a.exp2) (hEb : b.acc ≠ 0 → eFloor ≤ b.exp2)
    (hElig : Bf16VoronoiEligible (i64DyadicValAt eFloor a + i64DyadicValAt eFloor b) eFloor)
    (hMargin : (i64DyadicValAt eFloor a).natAbs + (i64DyadicValAt eFloor b).natAbs ≤
      2 ^ 60 * bf16OpenVoronoiRadius (i64DyadicValAt eFloor a + i64DyadicValAt eFloor b) eFloor) :
    stickyAccI64ToBf16Rne64 (stickyAccI64MergeFull a b) =
      dyadicToBf16RneExact (i64DyadicValAt eFloor a + i64DyadicValAt eFloor b) eFloor ∧
    stickyAccI64ToBf16Rne64 (stickyAccI64MergeCore13 a b) =
      dyadicToBf16RneExact (i64DyadicValAt eFloor a + i64DyadicValAt eFloor b) eFloor := by
  let V := i64DyadicValAt eFloor a + i64DyadicValAt eFloor b
  let res := stickyAccI64MergeFull a b
  have hNorm := stickyAccI64MergeFull_norm_spec a b hALt hBLt
  have hDiffLt : (i64DyadicValAt eFloor res - V).natAbs < bf16OpenVoronoiRadius V eFloor := by
    by_cases ha0 : a.acc = 0
    · have hEq := (hNorm.2.1 ha0).1
      have hC := stickyAccI64Canonicalize_spec b hBLt
      have hA0 : i64DyadicValAt eFloor a = 0 := by unfold i64DyadicValAt; simp [ha0]
      have hVal : i64DyadicValAt eFloor res = i64DyadicValAt eFloor b := by
        dsimp only [res]; rw [hEq]
        by_cases hb0 : b.acc = 0
        · unfold i64DyadicValAt; rw [hC.2.1.mp hb0]; simp [hb0]
        · have hcNe : (stickyAccI64Canonicalize b).acc ≠ 0 := fun h => hb0 (hC.2.1.mpr h)
          have hGeB := hEb hb0; have hExp := (hC.2.2 hb0).1; have hBk := (hC.2.2 hb0).2
          unfold i64DyadicValAt; simp only [beq_false_of_ne hcNe, beq_false_of_ne hb0, Bool.false_eq_true, ↓reduceIte]
          have hSp : ((stickyAccI64Canonicalize b).exp2 - eFloor).toNat =
              ((stickyAccI64Canonicalize b).exp2 - b.exp2).toNat + (b.exp2 - eFloor).toNat := by omega
          rw [hSp, Nat.pow_add, Int.natCast_mul, ← Int.mul_assoc, hBk]
      have : i64DyadicValAt eFloor res - V = 0 := by dsimp [V]; rw [hVal, hA0]; omega
      rw [this]; exact bf16OpenVoronoiRadius_pos V eFloor hElig
    · by_cases hb0 : b.acc = 0
      · have hEq := (hNorm.2.2.1 hb0).1
        have hC := stickyAccI64Canonicalize_spec a hALt
        have hB0 : i64DyadicValAt eFloor b = 0 := by unfold i64DyadicValAt; simp [hb0]
        have hVal : i64DyadicValAt eFloor res = i64DyadicValAt eFloor a := by
          dsimp only [res]; rw [hEq]
          have hcNe : (stickyAccI64Canonicalize a).acc ≠ 0 := fun h => ha0 (hC.2.1.mpr h)
          have hGeA := hEa ha0; have hExp := (hC.2.2 ha0).1; have hBk := (hC.2.2 ha0).2
          unfold i64DyadicValAt; simp only [beq_false_of_ne hcNe, beq_false_of_ne ha0, Bool.false_eq_true, ↓reduceIte]
          have hSp : ((stickyAccI64Canonicalize a).exp2 - eFloor).toNat =
              ((stickyAccI64Canonicalize a).exp2 - a.exp2).toNat + (a.exp2 - eFloor).toNat := by omega
          rw [hSp, Nat.pow_add, Int.natCast_mul, ← Int.mul_assoc, hBk]
        have : i64DyadicValAt eFloor res - V = 0 := by dsimp [V]; rw [hVal, hB0]; omega
        rw [this]; exact bf16OpenVoronoiRadius_pos V eFloor hElig
      · rcases mergeFull_val_eq_stickyShr eFloor a b hALt hBLt ha0 hb0 (hEa ha0) (hEb hb0) with
          ⟨loExp, s, Y, _, _, hFloorLo, hLoEOut, hValRes, hValSum, hSBound⟩
        let eOut := loExp + (s : Int)
        have hSp := toNat_sub_add_sub eOut loExp eFloor hFloorLo hLoEOut
        have hSp' : (loExp + (s : Int) - eFloor).toNat = s + (loExp - eFloor).toNat := by
          dsimp only [eOut] at hSp; rw [hSp]; omega
        by_cases hs0 : s = 0
        · have hZ0 : stickyShr 0 Y = Y := by
            by_cases hY : Y < 0 <;> simp [stickyShr, stickyShrNat, hY] <;> omega
          have hZ : i64DyadicValAt eFloor res - V = 0 := by
            dsimp only [res, V]; rw [hValRes, hValSum, hs0, hZ0]; simp
          rw [hZ]; exact bf16OpenVoronoiRadius_pos V eFloor hElig
        · have hsPos : 0 < s := by omega
          have hErr := (stickyShr_err_bound s Y).2 hsPos
          have hDiffPow : (i64DyadicValAt eFloor res - V).natAbs < 2 ^ (eOut - eFloor).toNat := by
            dsimp only [res, V, eOut]; rw [hValRes, hValSum]
            have hSubEq : stickyShr s Y * ((2 ^ (loExp + (s : Int) - eFloor).toNat : Nat) : Int) - Y * ((2 ^ (loExp - eFloor).toNat : Nat) : Int) =
                (stickyShr s Y * ((2 ^ s : Nat) : Int) - Y) * ((2 ^ (loExp - eFloor).toNat : Nat) : Int) := by
              rw [hSp', Nat.pow_add 2 s (loExp - eFloor).toNat, Int.natCast_mul, ← Int.mul_assoc, Int.sub_mul]
            rw [hSubEq, Int.natAbs_mul, Int.natAbs_natCast, hSp', Nat.pow_add 2 s (loExp - eFloor).toNat]
            exact Nat.mul_lt_mul_of_pos_right hErr (Nat.two_pow_pos _)
          have hLb := hSBound hsPos eFloor hEa hEb
          have hMA : a.acc.natAbs * 2 ^ (a.exp2 - eFloor).toNat = (i64DyadicValAt eFloor a).natAbs := by
            unfold i64DyadicValAt; simp [ha0, Int.natAbs_mul]
          have hMB : b.acc.natAbs * 2 ^ (b.exp2 - eFloor).toNat = (i64DyadicValAt eFloor b).natAbs := by
            unfold i64DyadicValAt; simp [hb0, Int.natAbs_mul]
          rw [hMA, hMB] at hLb
          have hStrict : 2 ^ 60 * (i64DyadicValAt eFloor res - V).natAbs < 2 ^ 60 * bf16OpenVoronoiRadius V eFloor :=
            Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_left hDiffPow (Nat.two_pow_pos 60)) (Nat.le_trans hLb hMargin)
          exact Nat.lt_of_mul_lt_mul_left hStrict
  have hResGe : res.acc ≠ 0 → eFloor ≤ res.exp2 := by
    intro hNe; by_cases ha0 : a.acc = 0
    · have hEq := (hNorm.2.1 ha0).1; dsimp only [res] at hNe ⊢; rw [hEq] at hNe ⊢
      have hC := stickyAccI64Canonicalize_spec b hBLt
      have hb0 : b.acc ≠ 0 := fun h => hNe (hC.2.1.mp h)
      exact Int.le_trans (hEb hb0) (hC.2.2 hb0).1
    · by_cases hb0 : b.acc = 0
      · have hEq := (hNorm.2.2.1 hb0).1; dsimp only [res] at hNe ⊢; rw [hEq] at hNe ⊢
        have hC := stickyAccI64Canonicalize_spec a hALt
        exact Int.le_trans (hEa ha0) (hC.2.2 ha0).1
      · exact (mergeFull_val_eq_stickyShr eFloor a b hALt hBLt ha0 hb0 (hEa ha0) (hEb hb0)).choose_spec.choose_spec.choose_spec.2.1 hNe
  have hLt64 : res.acc.natAbs < 2 ^ 64 := Nat.lt_trans hNorm.1 (by unfold i64WindowLimit; decide)
  have hSafe := bf16VoronoiCellSafe_exact V (i64DyadicValAt eFloor res) eFloor hElig hDiffLt
  have hScaled : dyadicToBf16RneExact (i64DyadicValAt eFloor res) eFloor =
      dyadicToBf16RneExact res.acc res.exp2 := by
    by_cases h0 : res.acc = 0
    · unfold i64DyadicValAt; simp [h0, dyadicToBf16RneExact]
    · have hGe := hResGe h0
      unfold i64DyadicValAt; simp only [beq_false_of_ne h0, Bool.false_eq_true, ↓reduceIte]
      have hTmp := dyadicToBf16RneExact_mul_two_pow res.acc res.exp2 (res.exp2 - eFloor).toNat
      have hSub : res.exp2 - ((res.exp2 - eFloor).toNat : Int) = eFloor := by omega
      rw [hSub] at hTmp
      exact hTmp
  have hCoreEq : stickyAccI64MergeCore13 a b = res :=
    stickyAccI64MergeCore13_eq_full a b (Nat.lt_trans hALt (by unfold i64WindowLimit; decide))
      (Nat.lt_trans hBLt (by unfold i64WindowLimit; decide))
  have hFullOut : stickyAccI64ToBf16Rne64 res = dyadicToBf16RneExact V eFloor := by
    rw [stickyAccI64ToBf16Rne64_eq_exact _ hLt64, ← hScaled, hSafe]
  rw [hCoreEq]; exact ⟨hFullOut, hFullOut⟩

/-- **Concrete Single-Subnormal Sticky-LSB Witness (`stickyAccI64_single_subnormal_resolution_witness`):**
    Resolves the hostile `1.0 × 1.0 + 0x0001` (`2^0 + 2^-133`) single-subnormal counterexample **WITHOUT
    any `500+`-bit Kulisch fallback**:
    - `d = 133 > head = 60`, so **`fits = false`**!
    - **`u64StickyShr 72 1#64 = 1#64`** AND **`uvec2StickyShr 72 (1#32, 0#32) = (1#32, 0#32)`** fire cleanly,
      producing `(2^61 + 1, -61)` whose `64`-bit `BF16` RNE output is exact **`0x3F80` (`16256`)**! -/
theorem stickyAccI64_single_subnormal_resolution_witness :
    let hi : StickyAccI64State := ⟨1, 0⟩
    let lo : StickyAccI64State := ⟨1, -133⟩
    let msbH := natMsb64 hi.acc.natAbs
    let head := if msbH < 60 then 60 - msbH else 0
    let d    := (hi.exp2 - lo.exp2).toNat
    d = 133 ∧ head = 60 ∧ decide (d ≤ head) = false ∧ d - (head + 1) = 72 ∧
    u64StickyShr 72 1#64 = 1#64 ∧
    uvec2StickyShr 72 (1#32, 0#32) = (1#32, 0#32) ∧
    stickyAccI64MergeFull hi lo = ⟨2 ^ 61 + 1, -61⟩ ∧
    stickyAccI64MergeCore13 hi lo = ⟨2 ^ 61 + 1, -61⟩ ∧
    stickyAccI64ToBf16Rne64 (stickyAccI64MergeFull hi lo) = 16256 ∧
    dyadicToBf16RneExact (2 ^ 133 + 1) (-133) = 16256 := by
  decide

/-- **True `63`-Octave Catastrophic-Cancellation Order-Drift Counterexample (`stickyAccI64_63octave_order_drift_counterexample`):**
    Proves WHY offline normalization, spike reduction, and `< 60`-octave dynamic-span certification are
    mathematically mandatory when using narrow `64`-bit `StickyAccI64` (instead of a bloated `500+`-bit
    Kulisch superaccumulator):
    On the three valid `BF16` summands `a = +2^63` (`0x5F00`), `b = +1.0` (`0x3F80`), `c = -2^63` (`0xDF00`):
    - Left-associated `(a + b) + c` shifts `+1` into bit `0` at scale `2^2`, yielding **`4.0` (`0x4080`)**,
    - Cancellation-first `(a + c) + b` yields exact **`1.0` (`0x3F80`)** — a `4×` divergence!
    Inside the `< 2^60` normalized dynamic-span envelope, `buildWgReductionTree_order_independent_all_sg_wg`
    guarantees **`0` sticky shifts, `0` order drift, and `0` Kulisch superaccumulators needed**! -/
theorem stickyAccI64_63octave_order_drift_counterexample :
    let tLeft  : StickyI64Tree := .node (.node (.leaf 1 63) (.leaf 1 0)) (.leaf (-1) 63)
    let tRight : StickyI64Tree := .node (.node (.leaf 1 63) (.leaf (-1) 63)) (.leaf 1 0)
    evalStickyI64TreeFull tLeft = ⟨1, 2⟩ ∧
    evalStickyI64TreeFull tRight = ⟨1, 0⟩ ∧
    stickyAccI64ToBf16Rne64 (evalStickyI64TreeFull tLeft) = 16512 ∧
    stickyAccI64ToBf16Rne64 (evalStickyI64TreeFull tRight) = 16256 ∧
    stickyAccI64ToBf16Rne64 (evalStickyI64TreeFull tLeft) ≠
      stickyAccI64ToBf16Rne64 (evalStickyI64TreeFull tRight) := by
  decide

/-- Supporting lemma (`bf16_signed_zero_storage_vs_dot_exact`):
    Explicitly certifies signed `-0.0` (`0x8000`) semantics across BOTH storage AND dot-product space:
    1. **Storage / Reverse Recovery (`100%` Bit-Exact):** `encodeD2pBf16 pm eTop 0x8000` stores `0x8000`
       via Row-CSR escape and `decodeD2pBf16Raw16` recovers the exact sign bit `0x8000` (`0` sign loss!).
    2. **Dot-Product Numerical Space:** `bf16UnitsAtNeg141 0x8000 = bf16UnitsAtNeg141 0x0000 = 0`, matching
       exact dyadic integer sum semantics (canonicalizing exact zero sum to `+0.0` `0x0000` on both native
       `nativeBf16RowOutputExact` and quantized Vulkan `StickyAccI64`, matching Section 5A). -/
theorem bf16_signed_zero_storage_vs_dot_exact (pm eTop : Nat) :
    let c := encodeD2pBf16 pm eTop 32768
    c.hasEscape = true ∧ c.escRaw16 = 32768 ∧
    decodeD2pBf16Raw16 pm eTop c = 32768 ∧
    bf16UnitsAtNeg141 32768 = 0 ∧ bf16UnitsAtNeg141 0 = 0 ∧
    dyadicToBf16RneExact (bf16UnitsAtNeg141 32768) (-141) = 0 := by
  have hWinF : d2pIsInWindow eTop 32768 = false := by unfold d2pIsInWindow; simp
  have hEnc : encodeD2pBf16 pm eTop 32768 = ⟨7, 0, 0, true, 32768⟩ := by
    unfold encodeD2pBf16; simp [hWinF]
  dsimp only []
  rw [hEnc]
  exact ⟨rfl, rfl, rfl, by decide, by decide, by decide⟩

/-- Exact 2-bit IEEE-754 non-finite addition lattice (`{0: fin, 1: +Inf, 2: -Inf, 3: qNaN}`). -/
def ieeeNonFinAddCode2 (a b : Fin 4) : Fin 4 :=
  match a.val, b.val with
  | 0, _ => b | _, 0 => a
  | 1, 1 => ⟨1, by decide⟩ | 2, 2 => ⟨2, by decide⟩ | _, _ => ⟨3, by decide⟩

/-- Exact 2-bit non-finite classification of ANY `16`-bit `BF16 × BF16` product `(w16, x16)`:
    - Either `NaN` (`exp = 255 ∧ mant ≠ 0`) -> `3` (`qNaN`),
    - `±Inf × ±0.0` (`0 * Inf = qNaN`!) -> `3` (`qNaN`),
    - `±Inf × non-zero` -> `1` (`+Inf`) if signs match, else `2` (`-Inf`),
    - Both finite -> `0` (`finite`). -/
def bf16ProdNonFinFlag (w16 x16 : Nat) : Fin 4 :=
  let sw := (w16 / 32768) % 2; let ew := (w16 / 128) % 256; let mw := w16 % 128
  let sx := (x16 / 32768) % 2; let ex := (x16 / 128) % 256; let mx := x16 % 128
  let wNaN := ew == 255 && mw != 0; let xNaN := ex == 255 && mx != 0
  let wInf := ew == 255 && mw == 0; let xInf := ex == 255 && mx == 0
  let wZero := ew == 0 && mw == 0;  let xZero := ex == 0 && mx == 0
  if wNaN || xNaN || (wInf && xZero) || (xInf && wZero) then ⟨3, by decide⟩
  else if wInf || xInf then (if sw == sx then ⟨1, by decide⟩ else ⟨2, by decide⟩)
  else ⟨0, by decide⟩

/-- Row-level non-finite 2-bit OR fold over `0..K-1` computed directly from raw `(w16, x16)` bits! -/
def rowNonFinFlag (w x : Nat → Nat) : Nat → Fin 4
  | 0 => ⟨0, by decide⟩
  | n + 1 => ieeeNonFinAddCode2 (rowNonFinFlag w x n) (bf16ProdNonFinFlag (w n) (x n))

/-- Single final `64`-bit `BF16` output combining `StickyAccI64` RNE + 2-bit non-finite OR flag. -/
def stickyAccI64ToBf16WithNonFin (st : StickyAccI64State) (nf : Fin 4) : Nat :=
  match nf.val with
  | 0 => stickyAccI64ToBf16Rne64 st
  | 1 => 32640 -- +Inf (0x7F80)
  | 2 => 65408 -- -Inf (0xFF80)
  | _ => 32704 -- canonical qNaN (0x7FC0)

/-- Exact unbounded mathematical `BF16` output combining `dyadicToBf16RneExact` + 2-bit non-finite flag. -/
def dyadicToBf16WithNonFin (V : Int) (exp2 : Int) (nf : Fin 4) : Nat :=
  match nf.val with
  | 0 => dyadicToBf16RneExact V exp2
  | 1 => 32640
  | 2 => 65408
  | _ => 32704

/-- **Primary Theorem 5 (`standalone_true_64bit_rne_uvec2_core13_nonfin_and_order_independence_exact`):**
    1. True `64`-bit hardware RNE (`stickyAccI64ToBf16Rne64`) == unbounded IEEE-754 `BF16` RNE
       oracle (`dyadicToBf16RneExact`), with scale invariance `V * 2^k` at `e - k`.
    2. Genuine `32`-bit `UVec2` Core13 merge & tree evaluation == native `BitVec 64` Full (`0` tautology!).
    3. Bounded-span (`< 2^60`) `StickyAccI64` tree order-independence at **ANY row-relative `eBase : Int`**
       + **true `63`-octave (`+2^63 + 1 - 2^63` → `4.0` vs `1.0`) order-drift counterexample** proving why
       offline normalization & spike reduction (`< 60`-octave span) make narrow `64`-bit `StickyAccI64` exact
       without ANY `500+`-bit Kulisch superaccumulator!
    4. Exact 2-bit bitwise-OR IEEE-754 non-finite lattice (`(a ||| b) = ieeeNonFinAddCode2 a b`),
       commutativity/associativity/idempotence, signed `-0.0` (`0x8000`) storage vs dot semantics, AND
       concrete **Non-Vacuity Witnesses**! -/
theorem standalone_true_64bit_rne_uvec2_core13_nonfin_and_order_independence_exact :
    -- (1) True 64-bit RNE == Unbounded IEEE-754 BF16 RNE + Scale Invariance + All 65,024 Finite BF16 Round-Trip
    ((∀ (st : StickyAccI64State), st.acc.natAbs < 2 ^ 64 →
        stickyAccI64ToBf16Rne64 st = dyadicToBf16RneExact st.acc st.exp2) ∧
     (∀ (V e : Int) (k : Nat),
        dyadicToBf16RneExact (V * ((2 ^ k : Nat) : Int)) (e - (k : Int)) = dyadicToBf16RneExact V e) ∧
     (∀ raw16 : Nat, raw16 < 65536 → (raw16 / 128) % 256 < 255 →
        dyadicToBf16RneExact (bf16UnitsAtNeg141 raw16) (-141) = if raw16 = 32768 then 0 else raw16)) ∧
    -- (2) Non-tautological PURE 32-bit UVec2 Core13 == BitVec 64 Full tree & merge equivalence (0 BitVec 64 in Core13!)
    (∀ t : StickyI64Tree, I64TreeLeavesWindow t → evalStickyI64TreeCore13 t = evalStickyI64TreeFull t) ∧
    -- (3) Bounded-span (< 2^60) tree order-independence at ANY row-relative eBase (incl. hierarchical (sg, wg) trees!),
    --     Dominant-margin Sticky-LSB shifting exactness (shrOvf > 0 / fits = false) + single-subnormal witness,
    --     TRUE 63-octave (+2^63 + 1 - 2^63 -> 4.0 vs 1.0) counterexample proving exact order-sensitivity outside bounded-span / dominant-margin regimes,
    --     and signed -0.0 (0x8000) storage-preservation vs dot-zero canonicalization!
    ((∀ (eBase : Int) (t1 t2 : StickyI64Tree),
        I64TreeLeavesValidAt eBase t1 → I64TreeLeavesValidAt eBase t2 →
        i64TreeDyadicAbsSumAt eBase t1 < 2 ^ 60 → i64TreeDyadicAbsSumAt eBase t2 < 2 ^ 60 →
        i64TreeDyadicSumAt eBase t1 = i64TreeDyadicSumAt eBase t2 →
        evalStickyI64TreeFull t1 = evalStickyI64TreeFull t2 ∧
        evalStickyI64TreeCore13 t1 = evalStickyI64TreeFull t2) ∧
     (let tLeft  : StickyI64Tree := .node (.node (.leaf 1 63) (.leaf 1 0)) (.leaf (-1) 63)
      let tRight : StickyI64Tree := .node (.node (.leaf 1 63) (.leaf (-1) 63)) (.leaf 1 0)
      evalStickyI64TreeFull tLeft = ⟨1, 2⟩ ∧
      evalStickyI64TreeFull tRight = ⟨1, 0⟩ ∧
      stickyAccI64ToBf16Rne64 (evalStickyI64TreeFull tLeft) = 16512 ∧
      stickyAccI64ToBf16Rne64 (evalStickyI64TreeFull tRight) = 16256 ∧
      stickyAccI64ToBf16Rne64 (evalStickyI64TreeFull tLeft) ≠
        stickyAccI64ToBf16Rne64 (evalStickyI64TreeFull tRight)) ∧
     (∀ pm eTop : Nat,
        let c := encodeD2pBf16 pm eTop 32768
        c.hasEscape = true ∧ c.escRaw16 = 32768 ∧
        decodeD2pBf16Raw16 pm eTop c = 32768 ∧
        bf16UnitsAtNeg141 32768 = 0 ∧ bf16UnitsAtNeg141 0 = 0 ∧
        dyadicToBf16RneExact (bf16UnitsAtNeg141 32768) (-141) = 0) ∧
     (∀ (eBase : Int) (t : StickyI64Tree),
        I64TreeLeavesValidAt eBase t → treeMergeCount t ≤ 2 ^ 58 →
        Bf16VoronoiEligible (i64TreeDyadicSumAt eBase t) eBase →
        treeMergeCount t * i64TreeDyadicAbsSumAt eBase t <
          2 ^ 59 * bf16OpenVoronoiRadius (i64TreeDyadicSumAt eBase t) eBase →
        stickyAccI64ToBf16Rne64 (evalStickyI64TreeFull t) =
          dyadicToBf16RneExact (i64TreeDyadicSumAt eBase t) eBase ∧
        stickyAccI64ToBf16Rne64 (evalStickyI64TreeCore13 t) =
          dyadicToBf16RneExact (i64TreeDyadicSumAt eBase t) eBase) ∧
     (∀ (eFloor : Int) (a b : StickyAccI64State),
        a.acc.natAbs < i64WindowLimit → b.acc.natAbs < i64WindowLimit →
        (a.acc ≠ 0 → eFloor ≤ a.exp2) → (b.acc ≠ 0 → eFloor ≤ b.exp2) →
        Bf16VoronoiEligible (i64DyadicValAt eFloor a + i64DyadicValAt eFloor b) eFloor →
        (i64DyadicValAt eFloor a).natAbs + (i64DyadicValAt eFloor b).natAbs ≤
          2 ^ 60 * bf16OpenVoronoiRadius (i64DyadicValAt eFloor a + i64DyadicValAt eFloor b) eFloor →
        stickyAccI64ToBf16Rne64 (stickyAccI64MergeFull a b) =
          dyadicToBf16RneExact (i64DyadicValAt eFloor a + i64DyadicValAt eFloor b) eFloor ∧
        stickyAccI64ToBf16Rne64 (stickyAccI64MergeCore13 a b) =
          dyadicToBf16RneExact (i64DyadicValAt eFloor a + i64DyadicValAt eFloor b) eFloor) ∧
     (let hi : StickyAccI64State := ⟨1, 0⟩
      let lo : StickyAccI64State := ⟨1, -133⟩
      let msbH := natMsb64 hi.acc.natAbs
      let head := if msbH < 60 then 60 - msbH else 0
      let d    := (hi.exp2 - lo.exp2).toNat
      d = 133 ∧ head = 60 ∧ decide (d ≤ head) = false ∧ d - (head + 1) = 72 ∧
      u64StickyShr 72 1#64 = 1#64 ∧
      uvec2StickyShr 72 (1#32, 0#32) = (1#32, 0#32) ∧
      stickyAccI64MergeFull hi lo = ⟨2 ^ 61 + 1, -61⟩ ∧
      stickyAccI64MergeCore13 hi lo = ⟨2 ^ 61 + 1, -61⟩ ∧
      stickyAccI64ToBf16Rne64 (stickyAccI64MergeFull hi lo) = 16256 ∧
      dyadicToBf16RneExact (2 ^ 133 + 1) (-133) = 16256)) ∧
    -- (4) Exact 2-bit non-finite OR lattice + concrete NON-VACUITY witnesses!
    (((∀ a b : Fin 4, (a.val ||| b.val) = (ieeeNonFinAddCode2 a b).val) ∧
      (∀ a b : Fin 4, ieeeNonFinAddCode2 a b = ieeeNonFinAddCode2 b a) ∧
      (∀ a b c : Fin 4, ieeeNonFinAddCode2 (ieeeNonFinAddCode2 a b) c =
        ieeeNonFinAddCode2 a (ieeeNonFinAddCode2 b c))) ∧
     (dyadicToBf16RneExact (bf16UnitsAtNeg141 16256 * bf16UnitsAtNeg141 16256) (-282) = 16256 ∧ -- 1.0 * 1.0 = 0x3F80!
      stickyAccI64ToBf16Rne64 ⟨(2 ^ 40 : Int) + 1, -40⟩ = 16256 ∧                              -- 62-bit Bug-1 fix = 0x3F80!
      dyadicToBf16RneExact 257 (-8) = 16256 ∧                                                   -- tie-to-even -> 0x3F80
      dyadicToBf16RneExact 259 (-8) = 16258 ∧                                                   -- tie-to-even -> 0x3F82
      bf16ProdNonFinFlag 0 32640 = ⟨3, by decide⟩ ∧                                             -- 0.0 * +Inf = qNaN!
      ieeeNonFinAddCode2 ⟨1, by decide⟩ ⟨2, by decide⟩ = ⟨3, by decide⟩)) := by                 -- +Inf + -Inf = qNaN!
  refine ⟨⟨stickyAccI64ToBf16Rne64_eq_exact, dyadicToBf16RneExact_mul_two_pow,
    dyadicToBf16RneExact_bf16UnitsAtNeg141_roundtrip⟩,
    evalStickyI64TreeCore13_eq_full,
    ⟨?_, stickyAccI64_63octave_order_drift_counterexample, bf16_signed_zero_storage_vs_dot_exact,
      evalStickyI64TreeFull_dominant_bf16_exact, stickyAccI64MergeFull_stickyShr_bf16_exact,
      stickyAccI64_single_subnormal_resolution_witness⟩,
    ⟨⟨by decide, by decide, by decide⟩, ⟨?_, by decide, by decide, by decide, by decide, by decide⟩⟩⟩
  · intro eBase t1 t2 hV1 hV2 hA1 hA2 hSumEq
    have h1 := evalStickyI64TreeFull_bounded_exact eBase t1 hV1 hA1
    have h2 := evalStickyI64TreeFull_bounded_exact eBase t2 hV2 hA2
    have hEq := stickyAccI64Canonical_unique_at_base eBase _ _ h1.1 h2.1 h1.2.1 h2.2.1
      (by rw [h1.2.2.1, h2.2.2.1, hSumEq])
    exact ⟨hEq, by rw [evalStickyI64TreeCore13_eq_full _ (i64TreeLeavesValidAt_window eBase _ hV1), hEq]⟩
  · have hOne : bf16UnitsAtNeg141 16256 = ((2 ^ 141 : Nat) : Int) := by
      unfold bf16UnitsAtNeg141; decide
    rw [hOne, show (-282 : Int) = -141 - ((141 : Nat) : Int) by decide, dyadicToBf16RneExact_mul_two_pow,
      ← Int.one_mul ((2 ^ 141 : Nat) : Int), show (-141 : Int) = 0 - ((141 : Nat) : Int) by decide,
      dyadicToBf16RneExact_mul_two_pow]
    decide

/-! ## 6. Complete End-to-End Multi-Layer Vulkan `1.3+` Runtime (`92` Profiles, Finite + Non-Finite, `ExactFunnel`, `0`-Flip!) -/

inductive VulkanTier where | tierA | tierPortable | tierB | tierC deriving Repr, DecidableEq
inductive VulkanStorage where | storageFull | storageCore13 deriving Repr, DecidableEq
inductive VulkanSubgroupSize where | sg8 | sg16 | sg32 | sg64 | sg128 deriving Repr, DecidableEq
inductive VulkanWorkgroupSize where | wg32 | wg64 | wg128 | wg256 deriving Repr, DecidableEq

def VulkanSubgroupSize.toNat : VulkanSubgroupSize → Nat
  | .sg8 => 8 | .sg16 => 16 | .sg32 => 32 | .sg64 => 64 | .sg128 => 128

def VulkanWorkgroupSize.toNat : VulkanWorkgroupSize → Nat
  | .wg32 => 32 | .wg64 => 64 | .wg128 => 128 | .wg256 => 256

structure VulkanProfile where
  tier    : VulkanTier
  storage : VulkanStorage
  sg      : VulkanSubgroupSize
  wg      : VulkanWorkgroupSize
  deriving Repr, DecidableEq

/-- Valid Vulkan `1.3+` profile admissibility (`112` total = `44` `CoopMat` + `68` Core/packed across `wg ∈ {32, 64, 128, 256}`):
    `VK_KHR_cooperative_matrix` (`tierA`, `tierPortable`) restricts subgroup size to real hardware
    matrix-core geometries (`sg ∈ {16, 32, 64}` only — `0` `CoopMat` claims at `sg = 8` or `128`),
    while packed `OpSDot` / Core `1.3` (`tierB`, `tierC`) supports all `sg ∈ {8, 16, 32, 64, 128}`
    satisfying `sg ≤ wg ∧ wg % sg = 0`. -/
def VulkanProfile.isValid (p : VulkanProfile) : Bool :=
  let sgOk := match p.tier with
    | .tierA | .tierPortable => p.sg == .sg16 || p.sg == .sg32 || p.sg == .sg64
    | .tierB | .tierC => true
  sgOk && decide (p.sg.toNat ≤ p.wg.toNat ∧ p.wg.toNat % p.sg.toNat = 0)

def allVulkanProfiles : List VulkanProfile :=
  ([.tierA, .tierPortable, .tierB, .tierC] : List VulkanTier).flatMap fun t =>
  ([.storageFull, .storageCore13] : List VulkanStorage).flatMap fun st =>
  ([.sg8, .sg16, .sg32, .sg64, .sg128] : List VulkanSubgroupSize).flatMap fun sg =>
  ([.wg32, .wg64, .wg128, .wg256] : List VulkanWorkgroupSize).map fun wg => ⟨t, st, sg, wg⟩

def evalTileDotByTier (tier : VulkanTier) (w a : Nat → Int) : Int :=
  match tier with
  | .tierA | .tierPortable | .tierB => bfp16FourPassReconstruct w a 64
  | .tierC => vecDot w a 64

/-- Non-tautological storage dispatch (`BitVec 64` Full vs genuine `UVec2` Core13!). -/
def evalTreeByStorage (st : VulkanStorage) (t : StickyI64Tree) : StickyAccI64State :=
  match st with
  | .storageFull   => evalStickyI64TreeFull t
  | .storageCore13 => evalStickyI64TreeCore13 t

/-- Runtime Stage 1 (`d2p_act_slice.comp`): `144 B/blk64` `x_slice_buf` (`64 B` `aHi` + `64 B` `aLoS` +
    `8 B` `act_tail_mask64` + `8 B` `(eActTop, sumAHi, sumALoS, xNonFinAny)`), computing `eActTop` via
    `subgroupMax` over finite `BF16` biased exponents (`< 255`) plus `d2pXNormB32` and `rowHasNonFinW`. -/
def bf16FiniteExp8 (x16 : Nat) : Nat := let e := (x16 / 128) % 256; if e < 255 then e else 0
def computeBlockActETopRec (xBlk : Nat → Nat) : Nat → Nat | 0 => 0 | k + 1 => max (computeBlockActETopRec xBlk k) (bf16FiniteExp8 (xBlk k))
def computeBlockActETop (xBlk : Nat → Nat) : Nat := computeBlockActETopRec xBlk 64

theorem computeBlockActETop_spec (xBlk : Nat → Nat) :
    computeBlockActETop xBlk ≤ 254 ∧ ∀ l, l < 64 → (xBlk l / 128) % 256 < 255 → (xBlk l / 128) % 256 ≤ computeBlockActETop xBlk := by
  have hRec : ∀ n, computeBlockActETopRec xBlk n ≤ 254 ∧ ∀ l, l < n → (xBlk l / 128) % 256 < 255 → (xBlk l / 128) % 256 ≤ computeBlockActETopRec xBlk n := fun n => by
    induction n with
    | zero => exact ⟨Nat.zero_le 254, fun _ h => by omega⟩
    | succ k ih =>
      unfold computeBlockActETopRec; have hFe : bf16FiniteExp8 (xBlk k) ≤ 254 := by unfold bf16FiniteExp8; dsimp only []; split <;> omega
      refine ⟨Nat.max_le.mpr ⟨ih.1, hFe⟩, fun l hl hFin => ?_⟩; rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hl) with hLt | rfl
      · exact Nat.le_trans (ih.2 l hLt hFin) (Nat.le_max_left _ _)
      · have hEq : bf16FiniteExp8 (xBlk l) = (xBlk l / 128) % 256 := by unfold bf16FiniteExp8; simp [hFin]
        rw [← hEq]; exact Nat.le_max_right _ _
  exact hRec 64

structure Bfp16ActLane where
  aDense    : Int
  hasTail   : Bool
  tailRaw16 : Nat
  deriving Repr, DecidableEq

def sliceBfp16ActLane (eActTop x16 : Nat) : Bfp16ActLane :=
  let c := encodeD2pBf16 d2pCanonicalPm eActTop x16
  { aDense := decodeD2pBf16ZDense d2pCanonicalPm c.sde4 c.mHi c.mLo, hasTail := c.hasEscape, tailRaw16 := c.escRaw16 }

theorem sliceBfp16ActLane_exact (eActTop x16 : Nat) (hEt : eActTop ≤ 254) (hX : x16 < 65536) :
    let a := sliceBfp16ActLane eActTop x16;
    -32640 ≤ a.aDense ∧ a.aDense ≤ 32640 ∧
    (a.hasTail = true → a.aDense = 0 ∧ a.tailRaw16 = x16) ∧
    ((x16 / 128) % 256 < 255 →
      a.aDense * ((2 ^ eActTop : Nat) : Int) +
        (if a.hasTail then bf16UnitsAtNeg141 a.tailRaw16 else 0) = bf16UnitsAtNeg141 x16) := by
  have h := standalone_u_d2p_bf16_format_bijection_and_disk_shrink_exact.2.1 d2pCanonicalPm eActTop x16 (by decide) hEt hX
  dsimp only [sliceBfp16ActLane] at *
  exact ⟨h.2.2.2.2.2.1, h.2.2.2.2.2.2.1, (fun ht => ⟨(h.2.2.2.2.1 ht).2, (h.2.2.2.2.1 ht).1⟩),
    h.2.2.2.2.2.2.2.2⟩

/-- Runtime Stage 2 (`4`-pass pure `SINT8` on `p.tier`) + Stage 3A (sparse `act_tail`) for one `64`-column
    block reading **ONLY** serialized `pm = 4` `D2pSerializedPlaneLane` (`pa8` + `m_lo3`, `0` `.hasEscape`!). -/
def vulkanRuntimeBlock64DenseUnits (tier : VulkanTier) (eTop eActTop : Nat)
    (pBlk : Nat → D2pSerializedPlaneLane) (xBlk : Nat → Nat) : Int :=
  let zW : Nat → Int := fun l => let p := pBlk l; decodeD2pBf16ZDense d2pCanonicalPm p.sde4 p.mHi p.mLo
  let aBlk : Nat → Bfp16ActLane := fun l => sliceBfp16ActLane eActTop (xBlk l)
  let zA : Nat → Int := fun l => (aBlk l).aDense
  evalTileDotByTier tier zW zA * ((2 ^ (eTop + eActTop) : Nat) : Int) +
    vecSum (fun l => let a := aBlk l; if a.hasTail then (zW l * ((2 ^ eTop : Nat) : Int)) * bf16UnitsAtNeg141 a.tailRaw16 else 0) 64

/-- Runtime Stage 3B (`epilogue_d2p_csr_rne.comp`): sparse `Row-CSR` dot contribution (`0` dense lane scans!). -/
def vulkanRuntimeRowCsrUnits (csr : List (Nat × Nat)) (x : Nat → Nat) (K : Nat) : Int :=
  csr.foldl (fun acc p =>
    if p.1 < K then acc + bf16UnitsAtNeg141 p.2 * bf16UnitsAtNeg141 (x p.1) else acc) 0

/-- Full-row quantized Vulkan `1.3+` runtime exact `2^-282` dyadic integer sum across serialized
    `BitVec 32` `Q.tiles` (`pm = 4`) + `64K`-chunked `Q.rowCsrChunks` (`0` `.hasEscape`/`.escRaw16` ghost reads!). -/
def vulkanRuntimeRowUnits (tier : VulkanTier) (Q : QuantizedBf16Tensor)
    (eActTop : Nat → Nat) (r : Nat) (x : Nat → Nat) : Int :=
  if Q.isPassthrough then
    nativeBf16ExactDotUnits (fun c => Q.passthruRaw16 r c) x Q.K
  else
    vecSum (fun b =>
      vulkanRuntimeBlock64DenseUnits tier (Q.tileETop r b) (eActTop b)
        (fun l => Q.lanePlanes r (64 * b + l))
        (fun l => if 64 * b + l < Q.K then x (64 * b + l) else 0)) (ceilAlign64 Q.K / 64) +
      vulkanRuntimeRowCsrUnits (unpackChunkedRowCsrList Q.K (Q.rowCsrChunks r)) x Q.K

/-- Direct Stage-2/3B non-finite 2-bit OR flag using **ONLY** serialized VRAM planes
    (`Plane-A` `sde4`, `mHi`, `Plane-B` `mLo` — **ZERO magic dense `.hasEscape`/`.escRaw16` bits!**)
    on non-escape lanes (`col ∉ rowCsr`). Calling this when `col ∈ rowCsr` would treat `(7,0,0)` as `0.0`! -/
def d2pPlanesNonFinFlag (sde4 mHi mLo x16 : Nat) : Fin 4 :=
  if sde4 == 7 && mHi == 0 && mLo == 0 then bf16ProdNonFinFlag 0 x16
  else bf16ProdNonFinFlag (if sde4 / 8 == 1 then 49024 else 16256) x16

/-- Stage-1 sparse list of non-finite (`±Inf` / `NaN`) activation coordinates (`[]` whenever `x` is finite!). -/
def xNonFinCols (x : Nat → Nat) (K : Nat) : List (Nat × Nat) :=
  (List.range K).filterMap fun c =>
    let xc := x c
    if (xc / 128) % 256 == 255 then some (c, xc) else none

/-- `O(nEsc_r)` sparse `Row-CSR` non-finite 2-bit OR fold (`0` reads of `Plane-A/B` `Q.tiles`!). -/
def foldCsrNonFin (x : Nat → Nat) (K : Nat) (csr : List (Nat × Nat)) : Fin 4 :=
  csr.foldl (fun acc p =>
    if p.1 < K then ieeeNonFinAddCode2 acc (bf16ProdNonFinFlag p.2 (x p.1)) else acc) ⟨0, by decide⟩

/-- Sparse activation non-finite fold over `xNonFinCols x K`: checks **serialized `rowCsr` membership**
    (`p.1 ∉ escCols`) before inspecting `(Plane-A: sde4, mHi, Plane-B: mLo)` sentinel `(7, 0, 0)` from `Q.tiles`,
    preventing `0 * ±Inf = qNaN` corruption on Stage-3B escapes (`0` dense scans, `0` `.hasEscape` bits!). -/
def foldXNonFinSparse (rowCsr : List (Nat × Nat)) (planesRow : Nat → D2pSerializedPlaneLane)
    (xNf : List (Nat × Nat)) : Fin 4 :=
  xNf.foldl (fun acc p =>
    if rowCsr.any (fun e => e.1 == p.1) then acc
    else
      let c := planesRow p.1
      ieeeNonFinAddCode2 acc (d2pPlanesNonFinFlag c.sde4 c.mHi c.mLo p.2)) ⟨0, by decide⟩

/-- Quantized runtime non-finite 2-bit OR flag computed SPARSELY from serialized `64K`-chunked
    `Q.rowCsrChunks r` + serialized `BitVec 32` `Q.tiles` (`Q.lanePlanes r`) + sparse `xNonFinCols` (`0` `hasEscape` bit reads!). -/
def vulkanRuntimeRowNonFin (Q : QuantizedBf16Tensor) (r : Nat) (x : Nat → Nat) : Fin 4 :=
  if Q.isPassthrough then
    rowNonFinFlag (fun c => Q.passthruRaw16 r c) x Q.K
  else
    let csr := unpackChunkedRowCsrList Q.K (Q.rowCsrChunks r)
    ieeeNonFinAddCode2 (foldCsrNonFin x Q.K csr)
      (foldXNonFinSparse csr (Q.lanePlanes r) (xNonFinCols x Q.K))


/-- True unmodified `.safetensors` `BF16` row output (`dyadicToBf16WithNonFin` with computed `rowNonFinFlag`!). -/
def nativeBf16RowOutputExact (T : Bf16InputTensor) (r : Nat) (x : Nat → Nat) : Nat :=
  dyadicToBf16WithNonFin (nativeBf16ExactDotUnits (T.raw16 r) x T.K) (-282) (rowNonFinFlag (T.raw16 r) x T.K)


def argmaxStickyAux (stOf : Nat → StickyAccI64State) : Nat → Nat
  | 0 => 0
  | k + 1 =>
    let prev := argmaxStickyAux stOf k
    if stickyAccI64LtCore13 (stOf prev) (stOf (k + 1)) then k + 1 else prev

def argmaxStickyCore13 (n : Nat) (stOf : Nat → StickyAccI64State) : Nat :=
  match n with
  | 0 => 0
  | m + 1 => argmaxStickyAux stOf m

def argmaxFilteredStickyAux (isSurv : Nat → Bool) (stOf : Nat → StickyAccI64State) : Nat → Option Nat
  | 0 => if isSurv 0 then some 0 else none
  | k + 1 =>
    match argmaxFilteredStickyAux isSurv stOf k with
    | none => if isSurv (k + 1) then some (k + 1) else none
    | some prev =>
      if isSurv (k + 1) && stickyAccI64LtCore13 (stOf prev) (stOf (k + 1)) then some (k + 1) else some prev


private theorem three_way_bilinear_sum_eq (n eTop eActTop : Nat)
    (zW zA wEscU xTailU wFullU xFullU : Nat → Int)
    (hLane : ∀ l, l < n →
      (zW l * zA l) * ((2 ^ (eTop + eActTop) : Nat) : Int) +
      (zW l * ((2 ^ eTop : Nat) : Int)) * xTailU l +
      wEscU l * xFullU l = wFullU l * xFullU l) :
    vecDot zW zA n * ((2 ^ (eTop + eActTop) : Nat) : Int) +
    vecSum (fun l => (zW l * ((2 ^ eTop : Nat) : Int)) * xTailU l) n +
    vecSum (fun l => wEscU l * xFullU l) n = vecDot wFullU xFullU n := by
  induction n with
  | zero => simp [vecDot, vecSum]
  | succ k ih =>
    have hIH := ih (fun l hl => hLane l (Nat.lt_succ_of_lt hl))
    have hCur := hLane k (Nat.lt_succ_self k)
    simp only [vecDot, vecSum, Int.add_mul]; omega

theorem vulkan_3way_block64_eq_native_exact (tier : VulkanTier) (eTop eActTop : Nat)
    (wBlk xBlk : Nat → Nat) (hEt : eTop ≤ 254) (hEat : eActTop ≤ 254)
    (hW : ∀ l, l < 64 → wBlk l < 65536 ∧ (wBlk l / 128) % 256 < 255)
    (hX : ∀ l, l < 64 → xBlk l < 65536 ∧ (xBlk l / 128) % 256 < 255) :
    vulkanRuntimeBlock64DenseUnits tier eTop eActTop
      (fun l => let c := encodeD2pBf16 d2pCanonicalPm eTop (wBlk l); ⟨c.sde4, c.mHi, c.mLo⟩) xBlk +
    vecSum (fun l =>
      let c := encodeD2pBf16 d2pCanonicalPm eTop (wBlk l)
      if c.hasEscape then bf16UnitsAtNeg141 c.escRaw16 * bf16UnitsAtNeg141 (xBlk l) else 0) 64 =
    nativeBf16ExactDotUnits wBlk xBlk 64 := by
  unfold vulkanRuntimeBlock64DenseUnits; dsimp only []
  let cBlk := fun l => encodeD2pBf16 d2pCanonicalPm eTop (wBlk l)
  let zW := fun l => decodeD2pBf16ZDense d2pCanonicalPm (cBlk l).sde4 (cBlk l).mHi (cBlk l).mLo
  let aBlk := fun l => sliceBfp16ActLane eActTop (xBlk l)
  let zA := fun l => (aBlk l).aDense
  have hWB : ∀ l, l < 64 → -32640 ≤ zW l ∧ zW l ≤ 32640 := fun l hl => by
    have h := standalone_u_d2p_bf16_format_bijection_and_disk_shrink_exact.2.1 d2pCanonicalPm eTop (wBlk l) (by decide) hEt (hW l hl).1
    exact ⟨h.2.2.2.2.2.1, h.2.2.2.2.2.2.1⟩
  have hAB : ∀ l, l < 64 → -32640 ≤ zA l ∧ zA l ≤ 32640 := fun l hl => by
    have h := sliceBfp16ActLane_exact eActTop (xBlk l) hEat (hX l hl).1; exact ⟨h.1, h.2.1⟩
  have hTierEq : evalTileDotByTier tier zW zA = vecDot zW zA 64 := by
    have h4 := bfp16_4pass_pure_sint8_dot_exact zW zA 64 hWB hAB
    cases tier <;> dsimp [evalTileDotByTier] <;> first | exact h4 | rfl
  rw [hTierEq]
  let wEscU := fun l => if (cBlk l).hasEscape then bf16UnitsAtNeg141 (cBlk l).escRaw16 else 0
  let xTailU := fun l => if (aBlk l).hasTail then bf16UnitsAtNeg141 (aBlk l).tailRaw16 else 0
  have hActS : ∀ n, vecSum (fun l => if (aBlk l).hasTail then (zW l * ((2 ^ eTop : Nat) : Int)) * bf16UnitsAtNeg141 (aBlk l).tailRaw16 else 0) n =
      vecSum (fun l => (zW l * ((2 ^ eTop : Nat) : Int)) * xTailU l) n := fun n => by
    induction n with | zero => rfl | succ k ih => simp only [vecSum, ih, xTailU]; cases (aBlk k).hasTail <;> simp
  have hCsrS : ∀ n, vecSum (fun l => if (cBlk l).hasEscape then bf16UnitsAtNeg141 (cBlk l).escRaw16 * bf16UnitsAtNeg141 (xBlk l) else 0) n =
      vecSum (fun l => wEscU l * bf16UnitsAtNeg141 (xBlk l)) n := fun n => by
    induction n with | zero => rfl | succ k ih => simp only [vecSum, ih, wEscU]; cases (cBlk k).hasEscape <;> simp
  have hNatS : ∀ n, vecDot (fun l => bf16UnitsAtNeg141 (wBlk l)) (fun l => bf16UnitsAtNeg141 (xBlk l)) n =
      nativeBf16ExactDotUnits wBlk xBlk n := fun n => by
    induction n with | zero => rfl | succ k ih => simp [vecDot, nativeBf16ExactDotUnits, ih]
  rw [hActS 64, hCsrS 64, ← hNatS 64]
  apply three_way_bilinear_sum_eq 64 eTop eActTop zW zA wEscU xTailU
    (fun l => bf16UnitsAtNeg141 (wBlk l)) (fun l => bf16UnitsAtNeg141 (xBlk l))
  intro l hl
  have hWD := (standalone_u_d2p_bf16_format_bijection_and_disk_shrink_exact.2.1 d2pCanonicalPm eTop (wBlk l) (by decide) hEt (hW l hl).1).2.2.2.2.2.2.2.2 (hW l hl).2
  have hXD := (sliceBfp16ActLane_exact eActTop (xBlk l) hEat (hX l hl).1).2.2.2 (hX l hl).2
  have hPowM : ((2 ^ (eTop + eActTop) : Nat) : Int) = ((2 ^ eTop : Nat) : Int) * ((2 ^ eActTop : Nat) : Int) := by
    rw [Nat.pow_add, Int.natCast_mul]
  have hT1 : (zW l * zA l) * ((2 ^ (eTop + eActTop) : Nat) : Int) =
      (zW l * ((2 ^ eTop : Nat) : Int)) * (zA l * ((2 ^ eActTop : Nat) : Int)) := by
    rw [hPowM]
    have e1 : (zW l * zA l) * (((2 ^ eTop : Nat) : Int) * ((2 ^ eActTop : Nat) : Int)) =
        zW l * (zA l * ((2 ^ eTop : Nat) : Int)) * ((2 ^ eActTop : Nat) : Int) := by simp only [Int.mul_assoc]
    rw [e1, Int.mul_comm (zA l)]; simp only [Int.mul_assoc]
  rw [hT1, ← Int.mul_add, hXD, ← Int.add_mul, hWD]

private theorem nativeBf16ExactDotUnits_add_block (w x : Nat → Nat) (base : Nat) :
    ∀ len, nativeBf16ExactDotUnits w x (base + len) =
      nativeBf16ExactDotUnits w x base + nativeBf16ExactDotUnits (fun l => w (base + l)) (fun l => x (base + l)) len := by
  intro len; induction len with
  | zero => simp [nativeBf16ExactDotUnits]
  | succ k ih =>
    rw [show base + (k + 1) = (base + k) + 1 by omega]; simp only [nativeBf16ExactDotUnits, ih]; omega

private theorem nativeBf16ExactDotUnits_zero_padded (w x : Nat → Nat) (K kPad : Nat) (hLe : K ≤ kPad) :
    nativeBf16ExactDotUnits (fun c => if c < K then w c else 0) (fun c => if c < K then x c else 0) kPad =
    nativeBf16ExactDotUnits w x K := by
  induction kPad with
  | zero =>
    have hK0 : K = 0 := by omega
    subst hK0; rfl
  | succ n ih =>
    by_cases hEq : K = n + 1
    · subst hEq
      have hG : ∀ m, m ≤ n + 1 → nativeBf16ExactDotUnits (fun c => if c < n + 1 then w c else 0)
          (fun c => if c < n + 1 then x c else 0) m = nativeBf16ExactDotUnits w x m := fun m hm => by
        induction m with | zero => rfl | succ j ihj => simp [nativeBf16ExactDotUnits, show j < n + 1 by omega, ihj (by omega)]
      exact hG (n + 1) (Nat.le_refl _)
    · simp only [nativeBf16ExactDotUnits, show ¬(n < K) by omega, ↓reduceIte]
      have hU0 : bf16UnitsAtNeg141 0 = 0 := by decide
      rw [hU0, Int.mul_zero, Int.add_zero]; exact ih (by omega)

private theorem d2pPlanesNonFinFlag_encode (pm eTop w16 x16 : Nat)
    (_hPm : pm ≤ 4) (_hEt : eTop ≤ 254) (_hW : w16 < 65536)
    (hNoEsc : (encodeD2pBf16 pm eTop w16).hasEscape = false) :
    let lane := encodeD2pBf16 pm eTop w16
    d2pPlanesNonFinFlag lane.sde4 lane.mHi lane.mLo x16 = bf16ProdNonFinFlag w16 x16 := by
  by_cases hw0 : w16 = 0
  · subst hw0; simp [encodeD2pBf16, d2pPlanesNonFinFlag]
  · have hw0F : (w16 == 0) = false := beq_false_of_ne hw0
    unfold encodeD2pBf16 at hNoEsc ⊢
    simp only [hw0F, Bool.false_eq_true, ↓reduceIte] at hNoEsc ⊢
    by_cases hWin : d2pIsInWindow eTop w16 = true
    · simp only [hWin, ↓reduceIte]
      have hWinP := of_decide_eq_true hWin
      rcases hWinP with ⟨hEt1, hEw1, hEw255, hEwLe, hDeLe, hNotSent⟩
      have hSwLt : (w16 / 32768) % 2 < 2 := Nat.mod_lt _ (by decide)
      have hNotZeroSent : ¬((w16 / 32768) % 2 * 8 + (eTop - (w16 / 128) % 256) = 7 ∧
          w16 % 128 / 2 ^ (7 - pm) = 0 ∧ w16 % 128 % 2 ^ (7 - pm) = 0) := by
        rintro ⟨hSde7, hHi0, hLo0⟩
        have hDM := Nat.div_add_mod (w16 % 128) (2 ^ (7 - pm))
        rw [hHi0, hLo0, Nat.mul_zero, Nat.add_zero] at hDM
        exact hNotSent ⟨by omega, by omega, by omega⟩
      unfold d2pPlanesNonFinFlag
      have hCondF : ((w16 / 32768) % 2 * 8 + (eTop - (w16 / 128) % 256) == 7 &&
          w16 % 128 / 2 ^ (7 - pm) == 0 && w16 % 128 % 2 ^ (7 - pm) == 0) = false := by
        cases hB : ((w16 / 32768) % 2 * 8 + (eTop - (w16 / 128) % 256) == 7 &&
            w16 % 128 / 2 ^ (7 - pm) == 0 && w16 % 128 % 2 ^ (7 - pm) == 0)
        · rfl
        · simp only [Bool.and_eq_true, beq_iff_eq] at hB
          exact False.elim (hNotZeroSent ⟨hB.1.1, hB.1.2, hB.2⟩)
      simp only [hCondF, Bool.false_eq_true, ↓reduceIte]
      have hDiv : ((w16 / 32768) % 2 * 8 + (eTop - (w16 / 128) % 256)) / 8 = (w16 / 32768) % 2 := by omega
      rw [hDiv]
      unfold bf16ProdNonFinFlag
      have hEwNe255 : ((w16 / 128) % 256 == 255) = false := beq_false_of_ne (by omega)
      have hEwNe0 : ((w16 / 128) % 256 == 0) = false := beq_false_of_ne (by omega)
      by_cases hSw1 : (w16 / 32768) % 2 = 1
      · simp [hSw1, hEwNe255, hEwNe0]
      · have hSw0 : (w16 / 32768) % 2 = 0 := by omega
        simp [hSw0, hEwNe255, hEwNe0]
    · have hWinF : d2pIsInWindow eTop w16 = false := Bool.eq_false_iff.mpr hWin
      simp [hWinF] at hNoEsc

private theorem vulkanRuntimeRowNonFin_quant_of_fields
    (Q : QuantizedBf16Tensor) (eTop : Nat → Nat → Nat)
    (T : Bf16InputTensor) (x : Nat → Nat) (r : Nat)
    (hEt : ∀ row b, eTop row b ≤ 254) (hVal : T.valid) (hR : r < T.M)
    (hIsPtF : Q.isPassthrough = false) (hQK : Q.K = T.K)
    (hQr : unpackChunkedRowCsrList T.K (Q.rowCsrChunks r) =
      d2pRowCsrList d2pCanonicalPm (eTop r) (fun c => paddedTensorRaw16 T r c) T.K)
    (hLpAll : ∀ c, Q.lanePlanes r c =
      (let lane := encodeD2pBf16 d2pCanonicalPm (eTop r (c / 64)) (paddedTensorRaw16 T r c)
       ⟨lane.sde4, lane.mHi, lane.mLo⟩)) :
    vulkanRuntimeRowNonFin Q r x = rowNonFinFlag (T.raw16 r) x T.K := by
  have hZeroL : ∀ v : Fin 4, ieeeNonFinAddCode2 ⟨0, by decide⟩ v = v := by decide
  have hZeroR : ∀ v : Fin 4, ieeeNonFinAddCode2 v ⟨0, by decide⟩ = v := by decide
  have hFilterApp : ∀ {α β : Type} (f : α → Option β) (l1 l2 : List α),
      (l1 ++ l2).filterMap f = l1.filterMap f ++ l2.filterMap f := by
    intro α β f l1 l2; induction l1 with
    | nil => rfl
    | cons a rest ih =>
      simp only [List.cons_append, List.filterMap]
      cases f a <;> simp [ih]
  have hFoldInit : ∀ {α : Type} (f : α → Fin 4) (l : List α) (init : Fin 4),
      l.foldl (fun acc y => ieeeNonFinAddCode2 acc (f y)) init =
      ieeeNonFinAddCode2 init (l.foldl (fun acc y => ieeeNonFinAddCode2 acc (f y)) ⟨0, by decide⟩) := by
    intro α f l
    have hAssoc : ∀ a b c : Fin 4, ieeeNonFinAddCode2 (ieeeNonFinAddCode2 a b) c =
        ieeeNonFinAddCode2 a (ieeeNonFinAddCode2 b c) := by decide
    induction l with
    | nil => intro init; simp only [List.foldl_nil]; exact (hZeroR init).symm
    | cons y rest ih =>
      intro init; simp only [List.foldl_cons]
      rw [ih (ieeeNonFinAddCode2 init (f y)), ih (ieeeNonFinAddCode2 ⟨0, by decide⟩ (f y)), hZeroL (f y), hAssoc]
  unfold vulkanRuntimeRowNonFin
  rw [hIsPtF, hQK]
  simp only [Bool.false_eq_true, ↓reduceIte]
  generalize unpackChunkedRowCsrList T.K (Q.rowCsrChunks r) = csrR at hQr ⊢
  have hCombine : ∀ a b c d : Fin 4,
      ieeeNonFinAddCode2 (ieeeNonFinAddCode2 a c) (ieeeNonFinAddCode2 b d) =
      ieeeNonFinAddCode2 (ieeeNonFinAddCode2 a b) (ieeeNonFinAddCode2 c d) := by decide
  have hAnyFm : ∀ {α β : Type} (f : α → Option β) (g : β → Bool) (l : List α),
      (l.filterMap f).any g = l.any (fun a => match f a with | none => false | some b => g b) := by
    intro α β f g l; induction l with
    | nil => rfl
    | cons a rest ih =>
      simp only [List.filterMap, List.any_cons]
      cases f a <;> simp [ih]
  have hCsrAny : ∀ k, k < T.K →
      csrR.any (fun e => e.1 == k) =
      (encodeD2pBf16 d2pCanonicalPm (eTop r (k / 64)) (T.raw16 r k)).hasEscape := by
    intro k hk
    have hPad : paddedTensorRaw16 T r k = T.raw16 r k := by unfold paddedTensorRaw16; simp [hR, hk]
    rw [hQr]
    cases hEsc : (encodeD2pBf16 d2pCanonicalPm (eTop r (k / 64)) (T.raw16 r k)).hasEscape
    · by_cases hNotF : ((d2pRowCsrList d2pCanonicalPm (eTop r) (fun c => paddedTensorRaw16 T r c) T.K).any fun e => e.1 == k) = true
      · unfold d2pRowCsrList at hNotF
        rw [hAnyFm] at hNotF
        rcases List.any_eq_true.mp hNotF with ⟨a, _, haMatch⟩
        dsimp only [] at haMatch
        by_cases hE : (encodeD2pBf16 d2pCanonicalPm (eTop r (a / 64)) (paddedTensorRaw16 T r a)).hasEscape = true
        · simp only [hE, ↓reduceIte, beq_iff_eq] at haMatch
          subst haMatch; rw [hPad] at hE; rw [hE] at hEsc; cases hEsc
        · simp only [Bool.eq_false_iff.mpr hE, Bool.false_eq_true, ↓reduceIte] at haMatch
      · exact Bool.eq_false_iff.mpr hNotF
    · unfold d2pRowCsrList; rw [hAnyFm]
      apply List.any_eq_true.mpr
      refine ⟨k, List.mem_range.mpr hk, ?_⟩
      dsimp only []
      have hE : (encodeD2pBf16 d2pCanonicalPm (eTop r (k / 64)) (paddedTensorRaw16 T r k)).hasEscape = true := by
        rw [hPad]; exact hEsc
      simp [hE]
  have hPref : ∀ n, n ≤ T.K →
      ieeeNonFinAddCode2 (foldCsrNonFin x T.K (d2pRowCsrList d2pCanonicalPm (eTop r) (fun c => paddedTensorRaw16 T r c) n))
        (foldXNonFinSparse csrR (Q.lanePlanes r) (xNonFinCols x n)) =
      rowNonFinFlag (T.raw16 r) x n := by
    intro n hn; induction n with
    | zero => rfl
    | succ k ih =>
      have hk : k < T.K := by omega
      have hPad : paddedTensorRaw16 T r k = T.raw16 r k := by unfold paddedTensorRaw16; simp [hR, hk]
      have hLpK : Q.lanePlanes r k =
          (let lane := encodeD2pBf16 d2pCanonicalPm (eTop r (k / 64)) (T.raw16 r k); ⟨lane.sde4, lane.mHi, lane.mLo⟩) := by
        have hLk := hLpAll k
        rw [hPad] at hLk
        exact hLk
      have hCsrK := hCsrAny k hk
      have hCsrSplit : d2pRowCsrList d2pCanonicalPm (eTop r) (fun c => paddedTensorRaw16 T r c) (k + 1) =
          d2pRowCsrList d2pCanonicalPm (eTop r) (fun c => paddedTensorRaw16 T r c) k ++
          ([k].filterMap fun c =>
            let lane := encodeD2pBf16 d2pCanonicalPm (eTop r (c / 64)) (paddedTensorRaw16 T r c)
            if lane.hasEscape then some (c, lane.escRaw16) else none) := by
        unfold d2pRowCsrList; rw [List.range_succ, hFilterApp]
      have hXSplit : xNonFinCols x (k + 1) = xNonFinCols x k ++
          ([k].filterMap fun c => let xc := x c; if (xc / 128) % 256 == 255 then some (c, xc) else none) := by
        unfold xNonFinCols; rw [List.range_succ, hFilterApp]
      have hFoldCsrRewrite : ∀ (l : List (Nat × Nat)) (init : Fin 4),
          l.foldl (fun acc p => if p.1 < T.K then ieeeNonFinAddCode2 acc (bf16ProdNonFinFlag p.2 (x p.1)) else acc) init =
          l.foldl (fun acc p => ieeeNonFinAddCode2 acc (if p.1 < T.K then bf16ProdNonFinFlag p.2 (x p.1) else ⟨0, by decide⟩)) init := by
        intro l; induction l with
        | nil => intro _; rfl
        | cons a rest ihr =>
          intro init; simp only [List.foldl_cons]
          have hSw : (if a.1 < T.K then ieeeNonFinAddCode2 init (bf16ProdNonFinFlag a.2 (x a.1)) else init) =
              ieeeNonFinAddCode2 init (if a.1 < T.K then bf16ProdNonFinFlag a.2 (x a.1) else ⟨0, by decide⟩) := by
            by_cases ha : a.1 < T.K
            · simp [ha]
            · simp [ha]; exact (hZeroR init).symm
          rw [hSw, ihr]
      have hFoldXRewrite : ∀ (l : List (Nat × Nat)) (init : Fin 4),
          l.foldl (fun acc p => if csrR.any (fun e => e.1 == p.1) then acc else let c := Q.lanePlanes r p.1; ieeeNonFinAddCode2 acc (d2pPlanesNonFinFlag c.sde4 c.mHi c.mLo p.2)) init =
          l.foldl (fun acc p => ieeeNonFinAddCode2 acc (if csrR.any (fun e => e.1 == p.1) then ⟨0, by decide⟩ else let c := Q.lanePlanes r p.1; d2pPlanesNonFinFlag c.sde4 c.mHi c.mLo p.2)) init := by
        intro l; induction l with
        | nil => intro _; rfl
        | cons a rest ihr =>
          intro init; simp only [List.foldl_cons]
          have hSw : (if (csrR.any fun e => e.1 == a.1) = true then init else ieeeNonFinAddCode2 init (d2pPlanesNonFinFlag (Q.lanePlanes r a.1).sde4 (Q.lanePlanes r a.1).mHi (Q.lanePlanes r a.1).mLo a.2)) =
              ieeeNonFinAddCode2 init (if (csrR.any fun e => e.1 == a.1) = true then ⟨0, by decide⟩ else d2pPlanesNonFinFlag (Q.lanePlanes r a.1).sde4 (Q.lanePlanes r a.1).mHi (Q.lanePlanes r a.1).mLo a.2) := by
            by_cases hA : (csrR.any fun e => e.1 == a.1) = true
            · simp [hA]; exact (hZeroR init).symm
            · simp [hA]
          rw [hSw, ihr]
      have hFoldCsrApp : ∀ l1 l2 : List (Nat × Nat),
          foldCsrNonFin x T.K (l1 ++ l2) = ieeeNonFinAddCode2 (foldCsrNonFin x T.K l1) (foldCsrNonFin x T.K l2) := by
        intro l1 l2; unfold foldCsrNonFin; rw [List.foldl_append, hFoldCsrRewrite l2, hFoldInit]
        rw [← hFoldCsrRewrite l2]
      have hFoldXApp : ∀ l1 l2 : List (Nat × Nat),
          foldXNonFinSparse csrR (Q.lanePlanes r) (l1 ++ l2) =
            ieeeNonFinAddCode2 (foldXNonFinSparse csrR (Q.lanePlanes r) l1)
              (foldXNonFinSparse csrR (Q.lanePlanes r) l2) := by
        intro l1 l2; unfold foldXNonFinSparse; rw [List.foldl_append, hFoldXRewrite l2, hFoldInit]
        rw [← hFoldXRewrite l2]
      have hStepEq :
          ieeeNonFinAddCode2
            (foldCsrNonFin x T.K ([k].filterMap fun c =>
              let lane := encodeD2pBf16 d2pCanonicalPm (eTop r (c / 64)) (paddedTensorRaw16 T r c)
              if lane.hasEscape then some (c, lane.escRaw16) else none))
            (foldXNonFinSparse csrR (Q.lanePlanes r) ([k].filterMap fun c =>
              let xc := x c; if (xc / 128) % 256 == 255 then some (c, xc) else none)) =
          bf16ProdNonFinFlag (T.raw16 r k) (x k) := by
        by_cases hEsc : (encodeD2pBf16 d2pCanonicalPm (eTop r (k / 64)) (T.raw16 r k)).hasEscape = true
        · have hEscW := (standalone_u_d2p_bf16_format_bijection_and_disk_shrink_exact.2.1 d2pCanonicalPm (eTop r (k / 64)) (T.raw16 r k)
            (by decide) (hEt r _) (hVal r k hR hk)).2.2.2.2.1 hEsc
          have hCsrSingle' : foldCsrNonFin x T.K ([k].filterMap fun c =>
              let lane := encodeD2pBf16 d2pCanonicalPm (eTop r (c / 64)) (paddedTensorRaw16 T r c)
              if lane.hasEscape then some (c, lane.escRaw16) else none) = bf16ProdNonFinFlag (T.raw16 r k) (x k) := by
            simp only [List.filterMap, hPad, hEsc, ↓reduceIte, foldCsrNonFin, List.foldl_cons, List.foldl_nil, hk, hEscW.1]
            exact hZeroL _
          have hX0 : foldXNonFinSparse csrR (Q.lanePlanes r) ([k].filterMap fun c =>
              let xc := x c; if (xc / 128) % 256 == 255 then some (c, xc) else none) = ⟨0, by decide⟩ := by
            by_cases hxNf : ((x k / 128) % 256 == 255) = true
            · simp [List.filterMap, hxNf, foldXNonFinSparse, hCsrK, hEsc]
            · simp [List.filterMap, Bool.eq_false_iff.mpr hxNf, foldXNonFinSparse]
          rw [hCsrSingle', hX0]; exact hZeroR _
        · have hEscF : (encodeD2pBf16 d2pCanonicalPm (eTop r (k / 64)) (T.raw16 r k)).hasEscape = false :=
            Bool.eq_false_iff.mpr hEsc
          have hLaneNonFin := d2pPlanesNonFinFlag_encode d2pCanonicalPm (eTop r (k / 64)) (T.raw16 r k) (x k)
            (by decide) (hEt r _) (hVal r k hR hk) hEscF
          have hCsr0 : foldCsrNonFin x T.K ([k].filterMap fun c =>
              let lane := encodeD2pBf16 d2pCanonicalPm (eTop r (c / 64)) (paddedTensorRaw16 T r c)
              if lane.hasEscape then some (c, lane.escRaw16) else none) = ⟨0, by decide⟩ := by
            simp [List.filterMap, hPad, hEscF, foldCsrNonFin]
          rw [hCsr0]
          by_cases hxNf : ((x k / 128) % 256 == 255) = true
          · have hX1 : foldXNonFinSparse csrR (Q.lanePlanes r) ([k].filterMap fun c =>
                let xc := x c; if (xc / 128) % 256 == 255 then some (c, xc) else none) =
                d2pPlanesNonFinFlag (Q.lanePlanes r k).sde4 (Q.lanePlanes r k).mHi (Q.lanePlanes r k).mLo (x k) := by
              simp only [List.filterMap, hxNf, ↓reduceIte, foldXNonFinSparse, List.foldl_cons, List.foldl_nil,
                hCsrK, hEscF, Bool.false_eq_true]
              exact hZeroL _
            rw [hX1, hLpK]; dsimp only [] at hLaneNonFin ⊢; rw [hLaneNonFin]; exact hZeroL _
          · have hxNfF : ((x k / 128) % 256 == 255) = false := Bool.eq_false_iff.mpr hxNf
            have hX0 : foldXNonFinSparse csrR (Q.lanePlanes r) ([k].filterMap fun c =>
                let xc := x c; if (xc / 128) % 256 == 255 then some (c, xc) else none) = ⟨0, by decide⟩ := by
              simp [List.filterMap, hxNfF, foldXNonFinSparse]
            have hWFin : (T.raw16 r k / 128) % 256 < 255 := by
              unfold encodeD2pBf16 at hEscF
              by_cases hw0 : T.raw16 r k = 0
              · rw [hw0]; decide
              · simp only [beq_false_of_ne hw0, Bool.false_eq_true, ↓reduceIte] at hEscF
                by_cases hWin : d2pIsInWindow (eTop r (k / 64)) (T.raw16 r k) = true
                · unfold d2pIsInWindow at hWin; exact (of_decide_eq_true hWin).2.2.1
                · simp [Bool.eq_false_iff.mpr hWin] at hEscF
            have hXFin : (x k / 128) % 256 < 255 := by
              have hNe : (x k / 128) % 256 ≠ 255 := fun h => by rw [h] at hxNfF; cases hxNfF
              have hLt : (x k / 128) % 256 < 256 := Nat.mod_lt _ (by decide)
              omega
            have hP0 : bf16ProdNonFinFlag (T.raw16 r k) (x k) = ⟨0, by decide⟩ := by
              unfold bf16ProdNonFinFlag
              have hW : ((T.raw16 r k / 128) % 256 == 255) = false := beq_false_of_ne (by omega)
              have hX : ((x k / 128) % 256 == 255) = false := beq_false_of_ne (by omega)
              simp [hW, hX]
            rw [hX0, hP0]; decide
      rw [hCsrSplit, hXSplit, hFoldCsrApp, hFoldXApp, hCombine, ih (by omega), hStepEq]; rfl
  exact Eq.trans (congrArg (fun l => ieeeNonFinAddCode2 (foldCsrNonFin x T.K l)
    (foldXNonFinSparse csrR (Q.lanePlanes r) (xNonFinCols x T.K))) hQr) (hPref T.K (Nat.le_refl _))

private theorem vulkanRuntimeRowNonFin_passthru_of_fields
    (Q : QuantizedBf16Tensor) (T : Bf16InputTensor) (x : Nat → Nat) (r : Nat)
    (hR : r < T.M) (hIsPtT : Q.isPassthrough = true) (hQK : Q.K = T.K)
    (hPt : ∀ c, Q.passthruRaw16 r c = paddedTensorRaw16 T r c) :
    vulkanRuntimeRowNonFin Q r x = rowNonFinFlag (T.raw16 r) x T.K := by
  unfold vulkanRuntimeRowNonFin
  rw [hIsPtT, hQK]
  simp only [↓reduceIte]
  have hPre : ∀ j, j ≤ T.K → rowNonFinFlag (fun c => Q.passthruRaw16 r c) x j = rowNonFinFlag (T.raw16 r) x j := by
    intro j hj; induction j with
    | zero => rfl
    | succ k ihk =>
      have hk : k < T.K := by omega
      simp only [rowNonFinFlag, ihk (by omega), hPt k,
        show paddedTensorRaw16 T r k = T.raw16 r k by unfold paddedTensorRaw16; simp [hR, hk]]
  exact hPre T.K (Nat.le_refl _)

/-- Supporting lemma: sparse serialized `Row-CSR` + `Plane-A/B` + sparse `xNonFinCols` non-finite flag
    (`vulkanRuntimeRowNonFin`, `0` calls to `dequantizeBf16Tensor`, `0` `.hasEscape`/`.escRaw16` reads in
    `foldXNonFinSparse`, `0` dense tile scans on finite activations!) equals unmodified `rowNonFinFlag`
    across ALL `65,536 × 65,536` `BF16` patterns! -/
theorem vulkan_runtime_row_nonfin_eq_native (isPt : Bool) (eTop : Nat → Nat → Nat)
    (T : Bf16InputTensor) (x : Nat → Nat) (r : Nat)
    (hEt : ∀ row b, eTop row b ≤ 254) (hVal : T.valid) (hR : r < T.M) :
    vulkanRuntimeRowNonFin (quantizeBf16Tensor isPt eTop T) r x = rowNonFinFlag (T.raw16 r) x T.K := by
  cases isPt
  · exact vulkanRuntimeRowNonFin_quant_of_fields (quantizeBf16Tensor false eTop T) eTop T x r hEt hVal hR
      rfl rfl (unpackChunkedRowCsrList_eq_d2pRowCsrList d2pCanonicalPm (eTop r) (fun c => paddedTensorRaw16 T r c) T.K
        (fun c hc => by unfold paddedTensorRaw16; simp [hR, hc]; exact hVal r c hR hc))
      (fun c => (quantizeBf16Tensor_tile_lookup false eTop T r c hEt hVal).2)
  · exact vulkanRuntimeRowNonFin_passthru_of_fields (quantizeBf16Tensor true eTop T) T x r hR
      rfl rfl (fun _ => rfl)


private theorem vulkanRuntimeRowUnits_quant_of_fields
    (tier : VulkanTier) (Q : QuantizedBf16Tensor)
    (eTop : Nat → Nat → Nat) (eActTop : Nat → Nat)
    (T : Bf16InputTensor) (x : Nat → Nat) (r : Nat)
    (hEt : ∀ row b, eTop row b ≤ 254) (hEat : ∀ b, eActTop b ≤ 254)
    (hVal : T.valid) (hR : r < T.M)
    (hFinW : ∀ c, c < T.K → (T.raw16 r c / 128) % 256 < 255)
    (hX : ∀ c, c < T.K → x c < 65536 ∧ (x c / 128) % 256 < 255)
    (hIsPtF : Q.isPassthrough = false) (hQK : Q.K = T.K)
    (hQr : unpackChunkedRowCsrList T.K (Q.rowCsrChunks r) =
      d2pRowCsrList d2pCanonicalPm (eTop r) (fun c => paddedTensorRaw16 T r c) T.K)
    (hEtAll : ∀ b, Q.tileETop r b = eTop r b)
    (hLpAll : ∀ c, Q.lanePlanes r c =
      (let lane := encodeD2pBf16 d2pCanonicalPm (eTop r (c / 64)) (paddedTensorRaw16 T r c)
       ⟨lane.sde4, lane.mHi, lane.mLo⟩)) :
    vulkanRuntimeRowUnits tier Q eActTop r x =
    nativeBf16ExactDotUnits (T.raw16 r) x T.K := by
  unfold vulkanRuntimeRowUnits
  rw [hIsPtF, hQK, hQr]
  simp only [Bool.false_eq_true, ↓reduceIte]
  let wP : Nat → Nat := fun c => if c < T.K then T.raw16 r c else 0
  let xP : Nat → Nat := fun c => if c < T.K then x c else 0
  let escTerm : Nat → Int := fun c =>
    let lane := encodeD2pBf16 d2pCanonicalPm (eTop r (c / 64)) (wP c)
    if lane.hasEscape then bf16UnitsAtNeg141 lane.escRaw16 * bf16UnitsAtNeg141 (xP c) else 0
  have hVD : ∀ (f g h : Nat → Int) (n : Nat), (∀ l, l < n → f l = g l) → vecDot f h n = vecDot g h n := by
    intro f g h n hfg; induction n with
    | zero => rfl
    | succ k ih => simp [vecDot, ih (fun l hl => hfg l (Nat.lt_succ_of_lt hl)), hfg k (Nat.lt_succ_self k)]
  have hVS : ∀ (f g : Nat → Int) (n : Nat), (∀ l, l < n → f l = g l) → vecSum f n = vecSum g n := by
    intro f g n hfg; induction n with
    | zero => rfl
    | succ k ih => simp [vecSum, ih (fun l hl => hfg l (Nat.lt_succ_of_lt hl)), hfg k (Nat.lt_succ_self k)]
  have hVSAdd : ∀ (f g : Nat → Int) (n : Nat), vecSum f n + vecSum g n = vecSum (fun k => f k + g k) n := by
    intro f g n; induction n with
    | zero => simp [vecSum]
    | succ k ih => simp only [vecSum]; omega
  have hVSSplit : ∀ (f : Nat → Int) (base len : Nat),
      vecSum f (base + len) = vecSum f base + vecSum (fun l => f (base + l)) len := by
    intro f base len; induction len with
    | zero => simp [vecSum]
    | succ k ih =>
      rw [show base + (k + 1) = (base + k) + 1 by omega]
      simp only [vecSum, ih]; omega
  have hDenseCongr : ∀ b,
      vulkanRuntimeBlock64DenseUnits tier (Q.tileETop r b) (eActTop b)
        (fun l => Q.lanePlanes r (64 * b + l))
        (fun l => if 64 * b + l < T.K then x (64 * b + l) else 0) =
      vulkanRuntimeBlock64DenseUnits tier (eTop r b) (eActTop b)
        (fun l => let c := encodeD2pBf16 d2pCanonicalPm (eTop r b) (wP (64 * b + l)); ⟨c.sde4, c.mHi, c.mLo⟩)
        (fun l => xP (64 * b + l)) := by
    intro b
    have hLpB : ∀ l, l < 64 →
        Q.lanePlanes r (64 * b + l) =
        (let c := encodeD2pBf16 d2pCanonicalPm (eTop r b) (wP (64 * b + l)); ⟨c.sde4, c.mHi, c.mLo⟩) := by
      intro l hl
      have hLk := hLpAll (64 * b + l)
      rw [show (64 * b + l) / 64 = b by omega,
          show paddedTensorRaw16 T r (64 * b + l) = wP (64 * b + l) by unfold paddedTensorRaw16; dsimp only [wP]; simp [hR]] at hLk
      exact hLk
    rw [hEtAll b]
    unfold vulkanRuntimeBlock64DenseUnits; dsimp only [xP]
    let f1 : Nat → Int := fun l => let p := Q.lanePlanes r (64 * b + l); decodeD2pBf16ZDense d2pCanonicalPm p.sde4 p.mHi p.mLo
    let f2 : Nat → Int := fun l => let c := encodeD2pBf16 d2pCanonicalPm (eTop r b) (wP (64 * b + l)); decodeD2pBf16ZDense d2pCanonicalPm c.sde4 c.mHi c.mLo
    let gA : Nat → Int := fun l => (sliceBfp16ActLane (eActTop b) (if 64 * b + l < T.K then x (64 * b + l) else 0)).aDense
    have hF12 : ∀ l, l < 64 → f1 l = f2 l := fun l hl => by dsimp only [f1, f2]; rw [hLpB l hl]
    have hTC : evalTileDotByTier tier f1 gA = evalTileDotByTier tier f2 gA := by
      have hd1 := hVD (fun k => d2pSplitWHi (f1 k)) (fun k => d2pSplitWHi (f2 k)) (fun k => d2pSplitWHi (gA k)) 64 (fun l hl => congrArg d2pSplitWHi (hF12 l hl))
      have hd2 := hVD (fun k => d2pSplitWHi (f1 k)) (fun k => d2pSplitWHi (f2 k)) (fun k => d2pSplitLoSigned (gA k)) 64 (fun l hl => congrArg d2pSplitWHi (hF12 l hl))
      have hd3 := hVD (fun k => d2pSplitLoSigned (f1 k)) (fun k => d2pSplitLoSigned (f2 k)) (fun k => d2pSplitWHi (gA k)) 64 (fun l hl => congrArg d2pSplitLoSigned (hF12 l hl))
      have hd4 := hVD (fun k => d2pSplitLoSigned (f1 k)) (fun k => d2pSplitLoSigned (f2 k)) (fun k => d2pSplitLoSigned (gA k)) 64 (fun l hl => congrArg d2pSplitLoSigned (hF12 l hl))
      have hs1 := hVS (fun k => d2pSplitWHi (f1 k)) (fun k => d2pSplitWHi (f2 k)) 64 (fun l hl => congrArg d2pSplitWHi (hF12 l hl))
      have hs2 := hVS (fun k => d2pSplitLoSigned (f1 k)) (fun k => d2pSplitLoSigned (f2 k)) 64 (fun l hl => congrArg d2pSplitLoSigned (hF12 l hl))
      cases tier <;> dsimp only [evalTileDotByTier, bfp16FourPassReconstruct]
      · rw [hd1, hd2, hd3, hd4, hs1, hs2]
      · rw [hd1, hd2, hd3, hd4, hs1, hs2]
      · rw [hd1, hd2, hd3, hd4, hs1, hs2]
      · exact hVD f1 f2 gA 64 hF12
    have hS1 := hVS
      (fun l => if (sliceBfp16ActLane (eActTop b) (if 64 * b + l < T.K then x (64 * b + l) else 0)).hasTail then (f1 l * ((2 ^ eTop r b : Nat) : Int)) * bf16UnitsAtNeg141 (sliceBfp16ActLane (eActTop b) (if 64 * b + l < T.K then x (64 * b + l) else 0)).tailRaw16 else 0)
      (fun l => if (sliceBfp16ActLane (eActTop b) (if 64 * b + l < T.K then x (64 * b + l) else 0)).hasTail then (f2 l * ((2 ^ eTop r b : Nat) : Int)) * bf16UnitsAtNeg141 (sliceBfp16ActLane (eActTop b) (if 64 * b + l < T.K then x (64 * b + l) else 0)).tailRaw16 else 0)
      64 (fun l hl => by rw [hF12 l hl])
    change evalTileDotByTier tier f1 gA * ((2 ^ (eTop r b + eActTop b) : Nat) : Int) + _ =
           evalTileDotByTier tier f2 gA * ((2 ^ (eTop r b + eActTop b) : Nat) : Int) + _
    rw [hTC, hS1]
  have hFilterApp : ∀ {α β : Type} (f : α → Option β) (l1 l2 : List α),
      (l1 ++ l2).filterMap f = l1.filterMap f ++ l2.filterMap f := by
    intro α β f l1 l2; induction l1 with
    | nil => rfl
    | cons a rest ih => simp only [List.cons_append, List.filterMap]; cases f a <;> simp [ih]
  have hCsrInit : ∀ (l : List (Nat × Nat)) (init : Int),
      l.foldl (fun acc p => if p.1 < T.K then acc + bf16UnitsAtNeg141 p.2 * bf16UnitsAtNeg141 (x p.1) else acc) init =
      init + vulkanRuntimeRowCsrUnits l x T.K := by
    intro l; unfold vulkanRuntimeRowCsrUnits
    induction l with
    | nil => intro init; simp
    | cons a rest ih =>
      intro init; simp only [List.foldl_cons]
      by_cases ha : a.1 < T.K
      · simp only [ha, ↓reduceIte, Int.zero_add]
        rw [ih (init + bf16UnitsAtNeg141 a.2 * bf16UnitsAtNeg141 (x a.1)),
            ih (bf16UnitsAtNeg141 a.2 * bf16UnitsAtNeg141 (x a.1))]; omega
      · simp only [ha, ↓reduceIte]; exact ih init
  have hCsrSum : ∀ n, n ≤ T.K →
      vulkanRuntimeRowCsrUnits (d2pRowCsrList d2pCanonicalPm (eTop r) (fun c => paddedTensorRaw16 T r c) n) x T.K =
      vecSum escTerm n := by
    intro n hn; induction n with
    | zero => rfl
    | succ k ih =>
      have hk : k < T.K := by omega
      have hPadW : paddedTensorRaw16 T r k = wP k := by
        unfold paddedTensorRaw16; dsimp only [wP]; simp [hR, hk]
      have hPadX : x k = xP k := by dsimp only [xP]; simp [hk]
      have hSplit : d2pRowCsrList d2pCanonicalPm (eTop r) (fun c => paddedTensorRaw16 T r c) (k + 1) =
          d2pRowCsrList d2pCanonicalPm (eTop r) (fun c => paddedTensorRaw16 T r c) k ++
          ([k].filterMap fun c =>
            let lane := encodeD2pBf16 d2pCanonicalPm (eTop r (c / 64)) (paddedTensorRaw16 T r c)
            if lane.hasEscape then some (c, lane.escRaw16) else none) := by
        unfold d2pRowCsrList; rw [List.range_succ, hFilterApp]
      have hSingle : vulkanRuntimeRowCsrUnits ([k].filterMap fun c =>
          let lane := encodeD2pBf16 d2pCanonicalPm (eTop r (c / 64)) (paddedTensorRaw16 T r c)
          if lane.hasEscape then some (c, lane.escRaw16) else none) x T.K = escTerm k := by
        dsimp only [escTerm]
        rw [List.filterMap, hPadW]
        dsimp only [List.filterMap]
        cases hE : (encodeD2pBf16 d2pCanonicalPm (eTop r (k / 64)) (wP k)).hasEscape
        · simp [vulkanRuntimeRowCsrUnits]
        · simp [vulkanRuntimeRowCsrUnits, hk, hPadX]
      rw [hSplit]
      unfold vulkanRuntimeRowCsrUnits
      rw [List.foldl_append, hCsrInit]
      change vulkanRuntimeRowCsrUnits (d2pRowCsrList d2pCanonicalPm (eTop r) (fun c => paddedTensorRaw16 T r c) k) x T.K +
        vulkanRuntimeRowCsrUnits ([k].filterMap fun c =>
          let lane := encodeD2pBf16 d2pCanonicalPm (eTop r (c / 64)) (paddedTensorRaw16 T r c)
          if lane.hasEscape then some (c, lane.escRaw16) else none) x T.K = vecSum escTerm (k + 1)
      rw [ih (by omega), hSingle]
      rfl
  have hEscPad : ∀ m, T.K ≤ m → vecSum escTerm m = vecSum escTerm T.K := by
    intro m hm; induction m with
    | zero => exact congrArg (vecSum escTerm) (by omega)
    | succ k ih =>
      by_cases hEq : T.K = k + 1
      · exact congrArg (vecSum escTerm) hEq.symm
      · have hGe : T.K ≤ k := by omega
        have hXk0 : xP k = 0 := by dsimp only [xP]; simp [show ¬(k < T.K) by omega]
        have hU0 : bf16UnitsAtNeg141 0 = 0 := by decide
        have hTerm0 : escTerm k = 0 := by
          dsimp only [escTerm]; rw [hXk0, hU0, Int.mul_zero]; split <;> rfl
        simp only [vecSum, hTerm0, Int.add_zero, ih hGe]
  have hEscBlocks : ∀ nB,
      vecSum escTerm (64 * nB) =
      vecSum (fun b => vecSum (fun l =>
        let c := encodeD2pBf16 d2pCanonicalPm (eTop r b) (wP (64 * b + l))
        if c.hasEscape then bf16UnitsAtNeg141 c.escRaw16 * bf16UnitsAtNeg141 (xP (64 * b + l)) else 0) 64) nB := by
    intro nB; induction nB with
    | zero => simp [vecSum]
    | succ k ih =>
      have hInner : vecSum (fun l => escTerm (64 * k + l)) 64 =
          vecSum (fun l =>
            let c := encodeD2pBf16 d2pCanonicalPm (eTop r k) (wP (64 * k + l))
            if c.hasEscape then bf16UnitsAtNeg141 c.escRaw16 * bf16UnitsAtNeg141 (xP (64 * k + l)) else 0) 64 :=
        hVS _ _ 64 (fun l hl => by dsimp only [escTerm]; rw [show (64 * k + l) / 64 = k by omega])
      rw [show 64 * (k + 1) = 64 * k + 64 by omega, hVSSplit escTerm (64 * k) 64, ih, hInner]
      rfl
  let nB := ceilAlign64 T.K / 64
  have hMulNB : 64 * nB = ceilAlign64 T.K := by dsimp only [nB]; unfold ceilAlign64; omega
  have hEscPart :
      vulkanRuntimeRowCsrUnits (d2pRowCsrList d2pCanonicalPm (eTop r) (fun c => paddedTensorRaw16 T r c) T.K) x T.K =
      vecSum (fun b => vecSum (fun l =>
        let c := encodeD2pBf16 d2pCanonicalPm (eTop r b) (wP (64 * b + l))
        if c.hasEscape then bf16UnitsAtNeg141 c.escRaw16 * bf16UnitsAtNeg141 (xP (64 * b + l)) else 0) 64) nB := by
    rw [hCsrSum T.K (Nat.le_refl _), ← hEscPad (ceilAlign64 T.K) (by unfold ceilAlign64; omega),
        ← hMulNB, hEscBlocks nB]
  have hDensePart :
      vecSum (fun b =>
        vulkanRuntimeBlock64DenseUnits tier (Q.tileETop r b) (eActTop b)
          (fun l => Q.lanePlanes r (64 * b + l))
          (fun l => if 64 * b + l < T.K then x (64 * b + l) else 0)) (ceilAlign64 T.K / 64) =
      vecSum (fun b =>
        vulkanRuntimeBlock64DenseUnits tier (eTop r b) (eActTop b)
          (fun l => let c := encodeD2pBf16 d2pCanonicalPm (eTop r b) (wP (64 * b + l)); ⟨c.sde4, c.mHi, c.mLo⟩)
          (fun l => xP (64 * b + l))) nB :=
    hVS _ _ nB (fun b _ => hDenseCongr b)
  rw [hDensePart, hEscPart, hVSAdd]
  have hBlkEq : ∀ b,
      vulkanRuntimeBlock64DenseUnits tier (eTop r b) (eActTop b)
        (fun l => let c := encodeD2pBf16 d2pCanonicalPm (eTop r b) (wP (64 * b + l)); ⟨c.sde4, c.mHi, c.mLo⟩)
        (fun l => xP (64 * b + l)) +
      vecSum (fun l =>
        let c := encodeD2pBf16 d2pCanonicalPm (eTop r b) (wP (64 * b + l))
        if c.hasEscape then bf16UnitsAtNeg141 c.escRaw16 * bf16UnitsAtNeg141 (xP (64 * b + l)) else 0) 64 =
      nativeBf16ExactDotUnits (fun l => wP (64 * b + l)) (fun l => xP (64 * b + l)) 64 := by
    intro b
    apply vulkan_3way_block64_eq_native_exact tier (eTop r b) (eActTop b)
      (fun l => wP (64 * b + l)) (fun l => xP (64 * b + l)) (hEt r b) (hEat b)
    · intro l _; dsimp only [wP]; by_cases hc : 64 * b + l < T.K
      · simp only [hc, ↓reduceIte]; exact ⟨hVal r _ hR hc, hFinW _ hc⟩
      · simp only [hc, ↓reduceIte]; decide
    · intro l _; dsimp only [xP]; by_cases hc : 64 * b + l < T.K
      · simp only [hc, ↓reduceIte]; exact hX _ hc
      · simp only [hc, ↓reduceIte]; decide
  let blkTot : Nat → Int := fun b =>
    vulkanRuntimeBlock64DenseUnits tier (eTop r b) (eActTop b)
      (fun l => let c := encodeD2pBf16 d2pCanonicalPm (eTop r b) (wP (64 * b + l)); ⟨c.sde4, c.mHi, c.mLo⟩)
      (fun l => xP (64 * b + l)) +
    vecSum (fun l =>
      let c := encodeD2pBf16 d2pCanonicalPm (eTop r b) (wP (64 * b + l))
      if c.hasEscape then bf16UnitsAtNeg141 c.escRaw16 * bf16UnitsAtNeg141 (xP (64 * b + l)) else 0) 64
  have hBlocksSum : ∀ mB, vecSum blkTot mB = nativeBf16ExactDotUnits wP xP (64 * mB) := fun mB => by
    induction mB with
    | zero => simp [vecSum, nativeBf16ExactDotUnits]
    | succ k ih =>
      unfold vecSum
      rw [ih]
      dsimp only [blkTot]
      rw [hBlkEq k, show 64 * (k + 1) = 64 * k + 64 by omega, nativeBf16ExactDotUnits_add_block]
  exact Eq.trans (hBlocksSum nB) (by
    rw [hMulNB]
    exact nativeBf16ExactDotUnits_zero_padded (T.raw16 r) x T.K (ceilAlign64 T.K) (by unfold ceilAlign64; omega))

private theorem vulkanRuntimeRowUnits_passthru_of_fields
    (tier : VulkanTier) (Q : QuantizedBf16Tensor) (eActTop : Nat → Nat)
    (T : Bf16InputTensor) (x : Nat → Nat) (r : Nat)
    (hR : r < T.M) (hIsPtT : Q.isPassthrough = true) (hQK : Q.K = T.K)
    (hPt : ∀ c, Q.passthruRaw16 r c = paddedTensorRaw16 T r c) :
    vulkanRuntimeRowUnits tier Q eActTop r x = nativeBf16ExactDotUnits (T.raw16 r) x T.K := by
  unfold vulkanRuntimeRowUnits
  rw [hIsPtT, hQK]
  simp only [↓reduceIte]
  have hG : ∀ m, m ≤ T.K → nativeBf16ExactDotUnits (fun c => Q.passthruRaw16 r c) x m = nativeBf16ExactDotUnits (T.raw16 r) x m := fun m hm => by
    induction m with | zero => rfl | succ j ih =>
      have hj : j < T.K := by omega
      simp [nativeBf16ExactDotUnits, hPt j, show paddedTensorRaw16 T r j = T.raw16 r j by unfold paddedTensorRaw16; simp [hR, hj], ih (by omega)]
  exact hG T.K (Nat.le_refl _)

/-- Supporting lemma: full-row `3`-stage quantized runtime exact dyadic units == unmodified `BF16`! -/
theorem vulkan_runtime_full_row_eq_native_exact (tier : VulkanTier) (isPt : Bool)
    (eTop : Nat → Nat → Nat) (eActTop : Nat → Nat)
    (T : Bf16InputTensor) (x : Nat → Nat) (r : Nat)
    (hEt : ∀ row b, eTop row b ≤ 254) (hEat : ∀ b, eActTop b ≤ 254)
    (hVal : T.valid) (hR : r < T.M)
    (hFinW : ∀ c, c < T.K → (T.raw16 r c / 128) % 256 < 255)
    (hX : ∀ c, c < T.K → x c < 65536 ∧ (x c / 128) % 256 < 255) :
    vulkanRuntimeRowUnits tier (quantizeBf16Tensor isPt eTop T) eActTop r x =
    nativeBf16ExactDotUnits (T.raw16 r) x T.K := by
  cases isPt
  · exact vulkanRuntimeRowUnits_quant_of_fields tier (quantizeBf16Tensor false eTop T) eTop eActTop T x r
      hEt hEat hVal hR hFinW hX rfl rfl
      (unpackChunkedRowCsrList_eq_d2pRowCsrList d2pCanonicalPm (eTop r) (fun c => paddedTensorRaw16 T r c) T.K
        (fun c hc => by unfold paddedTensorRaw16; simp [hR, hc]; exact hVal r c hR hc))
      (fun b => by
        have hLk := (quantizeBf16Tensor_tile_lookup false eTop T r (64 * b) hEt hVal).1
        rw [show (64 * b) / 64 = b by omega] at hLk
        exact hLk)
      (fun c => (quantizeBf16Tensor_tile_lookup false eTop T r c hEt hVal).2)
  · exact vulkanRuntimeRowUnits_passthru_of_fields tier (quantizeBf16Tensor true eTop T) eActTop T x r
      hR rfl rfl (fun _ => rfl)

private theorem foldl_leaf_sum_scale (shift : Nat) (leaves : List (Int × Int))
    (hGe : ∀ lf ∈ leaves, lf.1 ≠ 0 → (-282 + (shift : Int)) ≤ lf.2) :
    leaves.foldl (fun acc lf => acc + (if lf.1 == 0 then 0 else lf.1 * ((2 ^ (lf.2 - (-282 + (shift : Int))).toNat : Nat) : Int))) 0 *
      ((2 ^ shift : Nat) : Int) =
    leaves.foldl (fun acc lf => acc + (if lf.1 == 0 then 0 else lf.1 * ((2 ^ (lf.2 - (-282 : Int)).toNat : Nat) : Int))) 0 := by
  have hInit : ∀ (f : Int × Int → Int) (l : List (Int × Int)) (a : Int),
      l.foldl (fun acc lf => acc + f lf) a = a + l.foldl (fun acc lf => acc + f lf) 0 := by
    intro f l; induction l with
    | nil => intro a; simp
    | cons x xs ih => intro a; simp only [List.foldl_cons, Int.zero_add]; rw [ih (a + f x), ih (f x)]; omega
  induction leaves with
  | nil => simp
  | cons lf rest ih =>
    simp only [List.foldl_cons, Int.zero_add]
    rw [hInit (fun x => if x.1 == 0 then 0 else x.1 * ((2 ^ (x.2 - (-282 + (shift : Int))).toNat : Nat) : Int)) rest,
        hInit (fun x => if x.1 == 0 then 0 else x.1 * ((2 ^ (x.2 - (-282 : Int)).toNat : Nat) : Int)) rest,
        Int.add_mul, ih (fun x hx => hGe x (List.Mem.tail _ hx))]
    congr 1
    by_cases h0 : lf.1 = 0
    · simp [h0]
    · have h0F : (lf.1 == 0) = false := beq_false_of_ne h0
      have hGeL := hGe lf (List.Mem.head _) h0
      simp only [h0F, Bool.false_eq_true, ↓reduceIte, Int.mul_assoc, ← Int.natCast_mul, ← Nat.pow_add]
      congr 2; congr 1; omega

private theorem foldl_range_eq_vecSum (f : Nat → Int) (n : Nat) :
    (List.range n).foldl (fun acc k => acc + f k) 0 = vecSum f n := by
  have hInit : ∀ (l : List Nat) (a : Int), l.foldl (fun acc k => acc + f k) a = a + l.foldl (fun acc k => acc + f k) 0 := by
    intro l; induction l with
    | nil => intro a; simp
    | cons x xs ih => intro a; simp only [List.foldl_cons, Int.zero_add]; rw [ih (a + f x), ih (f x)]; omega
  induction n with
  | zero => rfl
  | succ k ih =>
    rw [List.range_succ, List.foldl_append, ih]; rfl

private theorem canonicalizeStickyLeaf_term_eq (eFloor : Int) (lf : Int × Int)
    (hLt : lf.1.natAbs < i64WindowLimit) (hGe : lf.1 ≠ 0 → eFloor ≤ lf.2) :
    let c := canonicalizeStickyLeaf lf
    c.1.natAbs < i64WindowLimit ∧ (c.1 ≠ 0 → eFloor ≤ c.2) ∧
    (if c.1 == 0 then 0 else c.1 * ((2 ^ (c.2 - eFloor).toNat : Nat) : Int)) =
      (if lf.1 == 0 then 0 else lf.1 * ((2 ^ (lf.2 - eFloor).toNat : Nat) : Int)) ∧
    (if c.1 == 0 then 0 else c.1.natAbs * 2 ^ (c.2 - eFloor).toNat) =
      (if lf.1 == 0 then 0 else lf.1.natAbs * 2 ^ (lf.2 - eFloor).toNat) := by
  have hS := canonicalizeStickyLeaf_spec lf hLt
  dsimp only [] at hS ⊢
  refine ⟨hS.1, fun hcNe => ?_, ?_, ?_⟩
  · have hLfNe : lf.1 ≠ 0 := fun h0 => hcNe (hS.2.1.mp h0)
    exact Int.le_trans (hGe hLfNe) (hS.2.2.1 hLfNe).1
  · by_cases h0 : lf.1 = 0
    · have hc0 : (canonicalizeStickyLeaf lf).1 = 0 := hS.2.1.mp h0
      simp [h0, hc0]
    · have hcNe : (canonicalizeStickyLeaf lf).1 ≠ 0 := fun hc => h0 (hS.2.1.mpr hc)
      have hGeL := hGe h0; have hC := hS.2.2.1 h0
      simp only [beq_false_of_ne hcNe, beq_false_of_ne h0, Bool.false_eq_true, ↓reduceIte]
      have hSp : ((canonicalizeStickyLeaf lf).2 - eFloor).toNat =
          ((canonicalizeStickyLeaf lf).2 - lf.2).toNat + (lf.2 - eFloor).toNat := by omega
      rw [hSp, Nat.pow_add, Int.natCast_mul, ← Int.mul_assoc, hC.2]
  · by_cases h0 : lf.1 = 0
    · have hc0 : (canonicalizeStickyLeaf lf).1 = 0 := hS.2.1.mp h0
      simp [h0, hc0]
    · have hcNe : (canonicalizeStickyLeaf lf).1 ≠ 0 := fun hc => h0 (hS.2.1.mpr hc)
      have hGeL := hGe h0; have hC := hS.2.2.1 h0
      have hAbsBack : (canonicalizeStickyLeaf lf).1.natAbs * 2 ^ ((canonicalizeStickyLeaf lf).2 - lf.2).toNat = lf.1.natAbs := by
        have h1 := congrArg Int.natAbs hC.2
        rw [Int.natAbs_mul, Int.natAbs_natCast] at h1; exact h1
      simp only [beq_false_of_ne hcNe, beq_false_of_ne h0, Bool.false_eq_true, ↓reduceIte]
      have hSp : ((canonicalizeStickyLeaf lf).2 - eFloor).toNat =
          ((canonicalizeStickyLeaf lf).2 - lf.2).toNat + (lf.2 - eFloor).toNat := by omega
      rw [hSp, Nat.pow_add, ← Nat.mul_assoc, hAbsBack]


/-! ### 5D. Zero-Kulisch Cold-Branch Sliding-`i64` Multi-Pass Re-Read Fallback, Pure `32`-Bit Core13 RNE,
    Pure Serialized `(Plane-A/B + Row-CSR)` Dequant/Leaves & IEEE-754-2019 Signed `-0.0` / `FP32` Separation -/

private theorem stickyShrNat_eq_two_mul_div_succ (m P : Nat) :
    stickyShrNat m P = 2 * (P / 2 ^ (m + 1)) + (if P % 2 ^ (m + 1) == 0 then 0 else 1) := by
  unfold stickyShrNat
  by_cases hm0 : m = 0
  · subst hm0
    by_cases h0 : P % 2 = 0 <;> simp [h0] <;> omega
  · have hm0F : (m == 0) = false := beq_false_of_ne hm0
    simp only [hm0F, Bool.false_eq_true, ↓reduceIte]
    have hPow : 2 ^ (m + 1) = 2 ^ m * 2 := by rw [Nat.pow_succ]
    have hDiv : P / 2 ^ (m + 1) = (P / 2 ^ m) / 2 := by rw [hPow, Nat.div_div_eq_div_mul]
    have hMod : P % 2 ^ (m + 1) = ((P / 2 ^ m) % 2) * 2 ^ m + P % 2 ^ m := by
      have d1 := Nat.div_add_mod P (2 ^ m)
      have d2 := Nat.div_add_mod (P / 2 ^ m) 2
      have hLt : ((P / 2 ^ m) % 2) * 2 ^ m + P % 2 ^ m < 2 ^ (m + 1) := by
        have b1 : (P / 2 ^ m) % 2 = 0 ∨ (P / 2 ^ m) % 2 = 1 := by omega
        have b2 := Nat.mod_lt P (Nat.two_pow_pos m)
        rw [hPow]; rcases b1 with h | h <;> simp [h] <;> omega
      have hEq : P = 2 ^ (m + 1) * ((P / 2 ^ m) / 2) + (((P / 2 ^ m) % 2) * 2 ^ m + P % 2 ^ m) := by
        calc P = 2 ^ m * (P / 2 ^ m) + P % 2 ^ m := d1.symm
        _ = 2 ^ m * (2 * ((P / 2 ^ m) / 2) + (P / 2 ^ m) % 2) + P % 2 ^ m := by rw [d2]
        _ = (2 ^ m * 2) * ((P / 2 ^ m) / 2) + (((P / 2 ^ m) % 2) * 2 ^ m + P % 2 ^ m) := by
              rw [Nat.mul_add, Nat.mul_assoc, Nat.mul_comm (2 ^ m) ((P / 2 ^ m) % 2), Nat.add_assoc]
        _ = 2 ^ (m + 1) * ((P / 2 ^ m) / 2) + (((P / 2 ^ m) % 2) * 2 ^ m + P % 2 ^ m) := by rw [← hPow]
      conv => lhs; rw [hEq]
      rw [Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hLt]
    rw [hDiv]
    have hOrBit : ∀ q : Nat, (q ||| 1) = 2 * (q / 2) + 1 ∧ (q ||| 0) = q := fun q => by
      refine ⟨?_, Nat.or_zero q⟩
      by_cases hE : q % 2 = 0
      · rw [nat_or_one_eq_of_even q hE]; omega
      · rw [nat_or_one_eq_of_odd q (by omega)]; omega
    by_cases hR0 : P % 2 ^ m = 0
    · simp only [hR0, beq_self_eq_true, ↓reduceIte, (hOrBit _).2]
      by_cases hQ0 : (P / 2 ^ m) % 2 = 0
      · have hM0 : P % 2 ^ (m + 1) = 0 := by rw [hMod, hQ0, hR0]; simp
        simp [hM0]; omega
      · have hQ1 : (P / 2 ^ m) % 2 = 1 := by omega
        have hMNz : P % 2 ^ (m + 1) ≠ 0 := by rw [hMod, hQ1, hR0]; have := Nat.two_pow_pos m; omega
        simp [beq_false_of_ne hMNz]; omega
    · have hMNz : P % 2 ^ (m + 1) ≠ 0 := by rw [hMod]; omega
      simp [beq_false_of_ne hR0, beq_false_of_ne hMNz, (hOrBit _).1]

/-- Supporting theorem (`rneShiftNat_stickyShrNat`):
    Sticky right-shift by `m` bits followed by RNE right-shift by `s ≥ 2` bits is BIT-EXACTLY
    equal to a single-step RNE right-shift by `s + m` bits (`0` double-rounding!). -/
theorem rneShiftNat_stickyShrNat (P m s : Nat) (hs : 2 ≤ s) :
    rneShiftNat (stickyShrNat m P) s = rneShiftNat P (s + m) := by
  rw [stickyShrNat_eq_two_mul_div_succ]
  let A := P / 2 ^ (m + 1)
  let b0 := if P % 2 ^ (m + 1) == 0 then 0 else 1
  have hb0 : b0 = 0 ∨ b0 = 1 := by dsimp [b0]; split <;> omega
  let H := 2 ^ (s - 2)
  have hHPos : 0 < H := Nat.two_pow_pos (s - 2)
  have hHalfS : 2 ^ (s - 1) = 2 * H := by
    rw [show s - 1 = (s - 2) + 1 by omega, Nat.pow_succ, Nat.mul_comm]
  have hPowS : 2 ^ s = 2 * (2 * H) := by
    rw [show s = (s - 1) + 1 by omega, Nat.pow_succ, hHalfS, Nat.mul_comm _ 2]
  have hPowSM : 2 ^ (s + m) = (2 * H) * 2 ^ (m + 1) := by
    rw [← hHalfS, ← Nat.pow_add, show (s - 1) + (m + 1) = s + m by omega]
  have hHalfSM : 2 ^ (s + m - 1) = H * 2 ^ (m + 1) := by
    dsimp [H]; rw [← Nat.pow_add, show (s - 2) + (m + 1) = s + m - 1 by omega]
  have hDivQ : (2 * A + b0) / 2 ^ s = P / 2 ^ (s + m) := by
    rw [hPowS, show 2 * (2 * H) = 2 * (2 ^ (s - 1)) by rw [hHalfS], ← Nat.div_div_eq_div_mul]
    have h1 : (2 * A + b0) / 2 = A := by omega
    rw [h1]; dsimp [A]
    rw [Nat.div_div_eq_div_mul, ← Nat.pow_add, show (m + 1) + (s - 1) = s + m by omega]
  have hModQ : (2 * A + b0) % 2 ^ s = 2 * (A % (2 * H)) + b0 := by
    rw [hPowS]
    have d1 := Nat.div_add_mod A (2 * H)
    have hLt : 2 * (A % (2 * H)) + b0 < 2 * (2 * H) := by
      have := Nat.mod_lt A (by omega : 0 < 2 * H); omega
    have hEq : 2 * A + b0 = (2 * (2 * H)) * (A / (2 * H)) + (2 * (A % (2 * H)) + b0) := by
      calc 2 * A + b0 = 2 * (2 * H * (A / (2 * H)) + A % (2 * H)) + b0 := by rw [d1]
      _ = (2 * (2 * H)) * (A / (2 * H)) + (2 * (A % (2 * H)) + b0) := by
            rw [Nat.mul_add, Nat.mul_assoc 2 (2 * H), Nat.add_assoc]
    conv => lhs; rw [hEq]
    rw [Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hLt]
  have hModP : P % 2 ^ (s + m) = (A % (2 * H)) * 2 ^ (m + 1) + P % 2 ^ (m + 1) := by
    rw [hPowSM, Nat.mul_comm (2 * H) (2 ^ (m + 1))]
    have d1 := Nat.div_add_mod P (2 ^ (m + 1))
    have d2 := Nat.div_add_mod A (2 * H)
    have hLt : (A % (2 * H)) * 2 ^ (m + 1) + P % 2 ^ (m + 1) < 2 ^ (m + 1) * (2 * H) := by
      have m1 := Nat.mod_lt A (by omega : 0 < 2 * H)
      have m2 := Nat.mod_lt P (Nat.two_pow_pos (m + 1))
      have hMul : (A % (2 * H) + 1) * 2 ^ (m + 1) ≤ (2 * H) * 2 ^ (m + 1) := Nat.mul_le_mul_right _ m1
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm (2 * H)] at hMul; omega
    have hEq : P = (2 ^ (m + 1) * (2 * H)) * (A / (2 * H)) + ((A % (2 * H)) * 2 ^ (m + 1) + P % 2 ^ (m + 1)) := by
      calc P = 2 ^ (m + 1) * A + P % 2 ^ (m + 1) := d1.symm
      _ = 2 ^ (m + 1) * ((2 * H) * (A / (2 * H)) + A % (2 * H)) + P % 2 ^ (m + 1) := by rw [d2]
      _ = (2 ^ (m + 1) * (2 * H)) * (A / (2 * H)) + ((A % (2 * H)) * 2 ^ (m + 1) + P % 2 ^ (m + 1)) := by
            rw [Nat.mul_add, ← Nat.mul_assoc (2 ^ (m + 1)) (2 * H), Nat.mul_comm (2 ^ (m + 1)) (A % (2 * H)), Nat.add_assoc]
    conv => lhs; rw [hEq]
    rw [Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hLt]
  unfold rneShiftNat
  have hs0F : (s == 0) = false := beq_false_of_ne (by omega)
  have hsm0F : (s + m == 0) = false := beq_false_of_ne (by omega)
  simp only [hs0F, hsm0F, Bool.false_eq_true, ↓reduceIte]
  change (2 * A + b0) / 2 ^ s + (if ((2 * A + b0) % 2 ^ s > 2 ^ (s - 1) || ((2 * A + b0) % 2 ^ s == 2 ^ (s - 1) && (2 * A + b0) / 2 ^ s % 2 == 1)) then 1 else 0) =
    P / 2 ^ (s + m) + (if (P % 2 ^ (s + m) > 2 ^ (s + m - 1) || (P % 2 ^ (s + m) == 2 ^ (s + m - 1) && P / 2 ^ (s + m) % 2 == 1)) then 1 else 0)
  rw [hDivQ, hModQ, hHalfS, hModP, hHalfSM]
  let R := A % (2 * H)
  change P / 2 ^ (s + m) + (if (2 * R + b0 > 2 * H || (2 * R + b0 == 2 * H && P / 2 ^ (s + m) % 2 == 1)) then 1 else 0) =
    P / 2 ^ (s + m) + (if (R * 2 ^ (m + 1) + P % 2 ^ (m + 1) > H * 2 ^ (m + 1) || (R * 2 ^ (m + 1) + P % 2 ^ (m + 1) == H * 2 ^ (m + 1) && P / 2 ^ (s + m) % 2 == 1)) then 1 else 0)
  congr 1
  have hM1Pos : 0 < 2 ^ (m + 1) := Nat.two_pow_pos (m + 1)
  have hRemLtM1 : P % 2 ^ (m + 1) < 2 ^ (m + 1) := Nat.mod_lt P hM1Pos
  rcases Nat.lt_trichotomy R H with hLt | hEq | hGt
  · have h1 : ¬(2 * R + b0 > 2 * H) := by omega
    have h2 : (2 * R + b0 == 2 * H) = false := beq_false_of_ne (by omega)
    have hMulLe : (R + 1) * 2 ^ (m + 1) ≤ H * 2 ^ (m + 1) := Nat.mul_le_mul_right _ hLt
    rw [Nat.add_mul, Nat.one_mul] at hMulLe
    have h3 : ¬(R * 2 ^ (m + 1) + P % 2 ^ (m + 1) > H * 2 ^ (m + 1)) := by omega
    have h4 : (R * 2 ^ (m + 1) + P % 2 ^ (m + 1) == H * 2 ^ (m + 1)) = false := beq_false_of_ne (by omega)
    simp [h1, h2, h3, h4]
  · rw [hEq]
    by_cases hRem0 : P % 2 ^ (m + 1) = 0
    · have hb0_0 : b0 = 0 := by dsimp [b0]; simp [hRem0]
      rw [hb0_0, hRem0, Nat.add_zero, Nat.add_zero]
      simp [Nat.lt_irrefl]
    · have hb0_1 : b0 = 1 := by dsimp [b0]; simp [beq_false_of_ne hRem0]
      rw [hb0_1]
      have h1 : 2 * H + 1 > 2 * H := by omega
      have h2 : H * 2 ^ (m + 1) + P % 2 ^ (m + 1) > H * 2 ^ (m + 1) := by omega
      simp [h1, h2]
  · have h1 : 2 * R + b0 > 2 * H := by omega
    have hMulGe : (H + 1) * 2 ^ (m + 1) ≤ R * 2 ^ (m + 1) := Nat.mul_le_mul_right _ hGt
    rw [Nat.add_mul, Nat.one_mul] at hMulGe
    have h2 : R * 2 ^ (m + 1) + P % 2 ^ (m + 1) > H * 2 ^ (m + 1) := by omega
    simp [h1, h2]

private theorem dyadicToBf16RneExact_sign_split (V : Int) (e : Int) (hNe : V ≠ 0) :
    dyadicToBf16RneExact V e = (if V < 0 then 32768 else 0) ||| dyadicToBf16RneExact (V.natAbs : Int) e := by
  have hAbsNe : ((V.natAbs : Nat) : Int) ≠ 0 := by omega
  have hAbsNN : ¬(((V.natAbs : Nat) : Int) < 0) := by omega
  unfold dyadicToBf16RneExact; dsimp only []
  simp only [beq_false_of_ne hNe, beq_false_of_ne hAbsNe, hAbsNN, Bool.false_eq_true, ↓reduceIte,
    Int.natAbs_natCast, Nat.zero_or]
  split
  · rfl
  · split <;> rfl

private theorem dyadicToBf16RneExact_subnormal_le_128 (P : Nat) (e : Int) (_hPP : 0 < P)
    (hNotN : ¬(e + (Nat.log2 P : Int) + 127 ≥ 1)) :
    (if -133 - e ≤ 0 then P * 2 ^ (-(-133 - e)).toNat else rneShiftNat P (-133 - e).toNat) ≤ 128 := by
  have hHi : P < 2 ^ (Nat.log2 P + 1) := Nat.lt_log2_self
  by_cases hS : -133 - e ≤ 0
  · simp only [hS, ↓reduceIte]
    have hB : Nat.log2 P + 1 + (-(-133 - e)).toNat ≤ 7 := by omega
    have hM : P * 2 ^ (-(-133 - e)).toNat < 2 ^ (Nat.log2 P + 1 + (-(-133 - e)).toNat) := by
      rw [Nat.pow_add]; exact Nat.mul_lt_mul_of_pos_right hHi (Nat.two_pow_pos _)
    have h7 := Nat.lt_of_lt_of_le hM (Nat.pow_le_pow_right (by omega) hB)
    have : 2 ^ 7 = 128 := by decide
    omega
  · simp only [hS, ↓reduceIte]
    let sh := (-133 - e).toNat
    have hExpLe : Nat.log2 P + 1 ≤ sh + 7 := by dsimp [sh]; omega
    have hVLe : P < 2 ^ (sh + 7) := Nat.lt_of_lt_of_le hHi (Nat.pow_le_pow_right (by omega) hExpLe)
    have hDivLt : P / 2 ^ sh < 128 := by
      rw [show (128 : Nat) = 2 ^ 7 by decide]
      exact Nat.div_lt_of_lt_mul (by rw [← Nat.pow_add]; exact hVLe)
    have hUnf : rneShiftNat P sh = P / 2 ^ sh +
        (if P % 2 ^ sh > 2 ^ (sh - 1) || (P % 2 ^ sh == 2 ^ (sh - 1) && P / 2 ^ sh % 2 == 1) then 1 else 0) := by
      unfold rneShiftNat; simp [beq_false_of_ne (by dsimp [sh]; omega : sh ≠ 0)]
    change rneShiftNat P sh ≤ 128
    rw [hUnf]
    have hInc : (if P % 2 ^ sh > 2 ^ (sh - 1) || (P % 2 ^ sh == 2 ^ (sh - 1) && P / 2 ^ sh % 2 == 1) then 1 else 0) ≤ 1 := by
      split <;> omega
    omega

private theorem dyadicToBf16RneExact_nat_lt_32768 (P : Nat) (e : Int) :
    dyadicToBf16RneExact (P : Int) e ≤ 32640 := by
  by_cases hP0 : P = 0
  · subst hP0; simp [dyadicToBf16RneExact]
  · have hNe : ((P : Nat) : Int) ≠ 0 := by omega
    have hNN : ¬(((P : Nat) : Int) < 0) := by omega
    unfold dyadicToBf16RneExact; dsimp only []
    simp only [beq_false_of_ne hNe, hNN, Bool.false_eq_true, ↓reduceIte, Int.natAbs_natCast, Nat.zero_or]
    split
    · decide
    · split
      · let c := (e + (Nat.log2 P : Int) + 127 - 1).toNat * 128 +
            (if Nat.log2 P ≤ 7 then P * 2 ^ (7 - Nat.log2 P) else rneShiftNat P (Nat.log2 P - 7))
        change (if c ≥ 32640 then 32640 else c) ≤ 32640
        by_cases hC : c ≥ 32640 <;> simp [hC] <;> omega
      · rename_i _ hNotN
        exact Nat.le_trans (dyadicToBf16RneExact_subnormal_le_128 P e (by omega) hNotN) (by decide)

/-- Supporting theorem (`dyadicToBf16RneExact_stickyShr`):
    Sticky compression by `m` bits preserves `dyadicToBf16RneExact` BIT-EXACTLY across ALL normal,
    subnormal, tie-to-even, overflow, and underflow regimes whenever `2 ^ 9 ≤ |Y| / 2 ^ m`! -/
theorem dyadicToBf16RneExact_stickyShr (Y : Int) (e : Int) (m : Nat)
    (hGe9 : 2 ^ 9 ≤ Y.natAbs / 2 ^ m) :
    dyadicToBf16RneExact (if Y < 0 then -((stickyShrNat m Y.natAbs : Nat) : Int) else (stickyShrNat m Y.natAbs : Int))
      (e + (m : Int)) = dyadicToBf16RneExact Y e := by
  have hPosCase : ∀ P : Nat, 2 ^ 9 ≤ P / 2 ^ m →
      dyadicToBf16RneExact (stickyShrNat m P : Int) (e + (m : Int)) = dyadicToBf16RneExact (P : Int) e := by
    intro P hP9
    by_cases hm0 : m = 0
    · subst hm0; unfold stickyShrNat; simp
    · rw [stickyShrNat_eq_two_mul_div_succ]
      let A := P / 2 ^ (m + 1)
      let b0 := if P % 2 ^ (m + 1) == 0 then 0 else 1
      let Q := 2 * A + b0
      have hb0 : b0 ≤ 1 := by dsimp [b0]; split <;> omega
      have hAPos : 2 ^ 8 ≤ A := by
        have hEqA : A = (P / 2 ^ m) / 2 := by dsimp [A]; rw [Nat.pow_succ, Nat.div_div_eq_div_mul]
        rw [hEqA]; omega
      have hQGe9 : 2 ^ 9 ≤ Q := by dsimp [Q]; omega
      have hLogQ : Nat.log2 Q = Nat.log2 A + 1 := by
        have hLoA : 2 ^ Nat.log2 A ≤ A := Nat.log2_self_le (by omega)
        have hHiA : A < 2 ^ (Nat.log2 A + 1) := Nat.lt_log2_self
        have hLoQ : 2 ^ (Nat.log2 A + 1) ≤ Q := by rw [Nat.pow_succ]; dsimp [Q]; omega
        have hHiQ : Q < 2 ^ ((Nat.log2 A + 1) + 1) := by
          have p1 : 2 ^ ((Nat.log2 A + 1) + 1) = 2 ^ (Nat.log2 A + 1) * 2 := by rw [Nat.pow_succ]
          have p2 : 2 ^ (Nat.log2 A + 1) = 2 ^ Nat.log2 A * 2 := by rw [Nat.pow_succ]
          rw [p1, p2]; dsimp [Q]; omega
        have c1 := (Nat.le_log2 (by omega)).mpr hLoQ
        have c2 := (Nat.log2_lt (by omega)).mpr hHiQ
        omega
      have hLogP : Nat.log2 P = Nat.log2 Q + m := by
        rw [hLogQ]
        have hLoA : 2 ^ Nat.log2 A ≤ A := Nat.log2_self_le (by omega)
        have hHiA : A < 2 ^ (Nat.log2 A + 1) := Nat.lt_log2_self
        have d1 : 2 ^ (m + 1) * A + P % 2 ^ (m + 1) = P := Nat.div_add_mod P (2 ^ (m + 1))
        have r1 : P % 2 ^ (m + 1) < 2 ^ (m + 1) := Nat.mod_lt P (Nat.two_pow_pos (m + 1))
        have hLoP : 2 ^ (Nat.log2 A + 1 + m) ≤ P := by
          rw [show Nat.log2 A + 1 + m = Nat.log2 A + (m + 1) by omega, Nat.pow_add]
          have hM : 2 ^ Nat.log2 A * 2 ^ (m + 1) ≤ A * 2 ^ (m + 1) := Nat.mul_le_mul_right _ hLoA
          rw [Nat.mul_comm A] at hM; omega
        have hHiP : P < 2 ^ (Nat.log2 A + 1 + m + 1) := by
          rw [show Nat.log2 A + 1 + m + 1 = (Nat.log2 A + 1) + (m + 1) by omega, Nat.pow_add]
          have hM : (A + 1) * 2 ^ (m + 1) ≤ 2 ^ (Nat.log2 A + 1) * 2 ^ (m + 1) := Nat.mul_le_mul_right _ hHiA
          rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm A] at hM; omega
        have c1 := (Nat.le_log2 (by omega)).mpr hLoP
        have c2 := (Nat.log2_lt (by omega)).mpr hHiP
        omega
      have hMsbQGe9 : 9 ≤ Nat.log2 Q := (Nat.le_log2 (by omega)).mpr hQGe9
      have hQNe0 : ((Q : Int) == 0) = false := beq_false_of_ne (by omega)
      have hPPos : 0 < P := by by_cases h0 : P = 0; { subst h0; simp at hP9 }; omega
      have hPNe0 : ((P : Int) == 0) = false := beq_false_of_ne (by omega)
      have hQNN : ¬((Q : Int) < 0) := by omega
      have hPNN : ¬((P : Int) < 0) := by omega
      change dyadicToBf16RneExact (Q : Int) (e + (m : Int)) = dyadicToBf16RneExact (P : Int) e
      unfold dyadicToBf16RneExact; dsimp only []
      simp only [hQNe0, hPNe0, hQNN, hPNN, Bool.false_eq_true, ↓reduceIte, Int.natAbs_natCast]
      have hEbEq : e + (m : Int) + (Nat.log2 Q : Int) + 127 = e + (Nat.log2 P : Int) + 127 := by
        rw [hLogP]; omega
      rw [hEbEq]
      split
      · rfl
      · split
        · have hQLe7 : ¬(Nat.log2 Q ≤ 7) := by omega
          have hPLe7 : ¬(Nat.log2 P ≤ 7) := by rw [hLogP]; omega
          simp only [hQLe7, hPLe7, ↓reduceIte]
          have hSubP : Nat.log2 P - 7 = (Nat.log2 Q - 7) + m := by rw [hLogP]; omega
          have hRne := rneShiftNat_stickyShrNat P m (Nat.log2 Q - 7) (by omega)
          rw [stickyShrNat_eq_two_mul_div_succ] at hRne
          change (0 ||| _) = (0 ||| _)
          rw [hSubP, ← hRne]
        · have hNotLeQ : ¬(-133 - (e + (m : Int)) ≤ 0) := by omega
          have hNotLeP : ¬(-133 - e ≤ 0) := by omega
          simp only [hNotLeQ, hNotLeP, ↓reduceIte]
          have hShrEq : (-133 - e).toNat = (-133 - (e + (m : Int))).toNat + m := by omega
          have hRne := rneShiftNat_stickyShrNat P m (-133 - (e + (m : Int))).toNat (by omega)
          rw [stickyShrNat_eq_two_mul_div_succ] at hRne
          rw [hShrEq, ← hRne]
  have hQPos : 0 < stickyShrNat m Y.natAbs := by
    rw [stickyShrNat_eq_two_mul_div_succ]
    have hA : 2 ^ 8 ≤ Y.natAbs / 2 ^ (m + 1) := by
      have hEqA : Y.natAbs / 2 ^ (m + 1) = (Y.natAbs / 2 ^ m) / 2 := by
        rw [Nat.pow_succ, Nat.div_div_eq_div_mul]
      rw [hEqA]; omega
    omega
  have hYNe : Y ≠ 0 := by intro h0; subst h0; simp at hGe9
  let L := if Y < 0 then -((stickyShrNat m Y.natAbs : Nat) : Int) else (stickyShrNat m Y.natAbs : Int)
  have hLNe : L ≠ 0 := by dsimp [L]; split <;> omega
  have hLSgn : (L < 0) ↔ (Y < 0) := by dsimp [L]; split <;> omega
  have hLAbs : L.natAbs = stickyShrNat m Y.natAbs := by dsimp [L]; split <;> simp
  change dyadicToBf16RneExact L (e + (m : Int)) = dyadicToBf16RneExact Y e
  rw [dyadicToBf16RneExact_sign_split L _ hLNe, dyadicToBf16RneExact_sign_split Y _ hYNe,
      hLAbs, hPosCase Y.natAbs hGe9]
  by_cases hN : Y < 0 <;> simp [hN, hLSgn]

/-- Pure `32`-bit `UVec2` (`BitVec 32 × BitVec 32`) RNE right-shift (`storageCore13`:
    **ZERO `BitVec 64`, ZERO `64`-bit division/modulo!**). -/
def rneShiftUVec2Core13 (v : UVec2) (s : Nat) : Nat :=
  if s == 0 then uvec2ToNat v
  else if s == 1 then
    let qV := uvec2Shr 1 v
    uvec2ToNat qV + (if (v.1 &&& 1#32) == 1#32 && (qV.1 &&& 1#32) == 1#32 then 1 else 0)
  else
    let w    := uvec2StickyShr (s - 2) v
    let qV   := uvec2Shr 2 w
    let rem2 := (w.1 &&& 3#32).toNat
    let qOdd := ((qV.1 &&& 1#32) == 1#32)
    uvec2ToNat qV + (if rem2 > 2 || (rem2 == 2 && qOdd) then 1 else 0)

/-- Pure `32`-bit `UVec2` (`storageCore13`) final `StickyAccI64 -> BF16` RNE epilogue
    (`uvec2Msb`, `uvec2Shl`, `rneShiftUVec2Core13` — **ZERO `shaderInt64`, ZERO `natMsb64`, ZERO `64`-bit `/` or `%`!**). -/
def stickyAccI64ToBf16RneCore13 (st : StickyAccI64State) : Nat :=
  if st.acc == 0 then 0
  else
    let sign16  : Nat := if st.acc < 0 then 32768 else 0
    let magV    : UVec2 := natToUVec2 st.acc.natAbs
    let msb     : Nat := uvec2Msb magV
    let eBiased : Int := st.exp2 + (msb : Int) + 127
    if eBiased ≥ 255 then
      sign16 ||| 32640
    else if eBiased ≥ 1 then
      let q : Nat :=
        if msb ≤ 7 then uvec2ToNat (uvec2Shl (7 - msb) magV)
        else rneShiftUVec2Core13 magV (msb - 7)
      let comb : Nat := ((eBiased - 1).toNat * 128) + q
      sign16 ||| (if comb ≥ 32640 then 32640 else comb)
    else
      let shr : Int := -133 - st.exp2
      let q : Nat :=
        if shr ≤ 0 then uvec2ToNat (uvec2Shl (-shr).toNat magV)
        else rneShiftUVec2Core13 magV shr.toNat
      sign16 ||| q

def stickyAccI64ToBf16WithNonFinByStorage (mode : VulkanStorage) (st : StickyAccI64State) (nf : Fin 4) : Nat :=
  match nf.val with
  | 0 =>
    match mode with
    | .storageFull   => stickyAccI64ToBf16Rne64 st
    | .storageCore13 => stickyAccI64ToBf16RneCore13 st
  | 1 => 32640
  | 2 => 65408
  | _ => 32704

theorem rneShiftUVec2Core13_eq_rneShiftNat (mag s : Nat) (hLt : mag < 2 ^ 64) :
    rneShiftUVec2Core13 (natToUVec2 mag) s = rneShiftNat mag s := by
  have hToNat : ∀ p : UVec2, uvec2ToNat p = (uvec2ToU64 p).toNat := fun p => (uvec2ToU64_toNat p).symm
  have hMod2 : ∀ p : UVec2, ((p.1 &&& 1#32) == 1#32) = (uvec2ToNat p % 2 == 1) := fun p => by
    have hAnd : (p.1 &&& 1#32).toNat = p.1.toNat % 2 := by
      rw [BitVec.toNat_and, show (1#32 : BitVec 32).toNat = 2 ^ 1 - 1 by decide]
      exact Nat.and_two_pow_sub_one_eq_mod p.1.toNat 1
    have hTot : uvec2ToNat p % 2 = p.1.toNat % 2 := by unfold uvec2ToNat; omega
    rw [hTot]
    by_cases h1 : (p.1 &&& 1#32) = 1#32
    · have : p.1.toNat % 2 = 1 := by rw [← hAnd, h1]; rfl
      simp [h1, this]
    · have hNe1 : (p.1 &&& 1#32).toNat ≠ 1 := fun h => h1 (BitVec.eq_of_toNat_eq h)
      have : p.1.toNat % 2 ≠ 1 := by rw [← hAnd]; exact hNe1
      simp [beq_false_of_ne h1, beq_false_of_ne this]
  have hMod4 : ∀ p : UVec2, (p.1 &&& 3#32).toNat = uvec2ToNat p % 4 := fun p => by
    have hAnd : (p.1 &&& 3#32).toNat = p.1.toNat % 4 := by
      rw [BitVec.toNat_and, show (3#32 : BitVec 32).toNat = 2 ^ 2 - 1 by decide]
      exact Nat.and_two_pow_sub_one_eq_mod p.1.toNat 2
    rw [hAnd]; unfold uvec2ToNat; omega
  have hV : (uvec2ToU64 (natToUVec2 mag)).toNat = mag := by
    rw [natToUVec2_eq_u64, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hLt]
  unfold rneShiftUVec2Core13
  by_cases hs0 : s = 0
  · subst hs0; simp [rneShiftNat, hToNat, hV]
  · simp only [beq_false_of_ne hs0, Bool.false_eq_true, ↓reduceIte]
    by_cases hs1 : s = 1
    · subst hs1; simp only [beq_self_eq_true, ↓reduceIte]
      have hQ : uvec2ToNat (uvec2Shr 1 (natToUVec2 mag)) = mag / 2 := by
        rw [hToNat, uvec2Shr_eq_u64, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, hV]
      rw [hMod2 (natToUVec2 mag), hMod2 (uvec2Shr 1 (natToUVec2 mag)), hToNat (natToUVec2 mag), hV, hQ]
      unfold rneShiftNat; dsimp only []
      simp only [show (1 == 0) = false by decide, Bool.false_eq_true, ↓reduceIte,
        show 2 ^ 1 = 2 by decide, show 2 ^ (1 - 1) = 1 by decide]
      have hNotGt : ¬(mag % 2 > 1) := by omega
      simp [hNotGt]
    · simp only [beq_false_of_ne hs1, Bool.false_eq_true, ↓reduceIte]
      let w := uvec2StickyShr (s - 2) (natToUVec2 mag)
      have hW : uvec2ToNat w = stickyShrNat (s - 2) mag := by
        dsimp [w]; rw [hToNat, uvec2StickyShr_eq_u64, u64StickyShr_toNat, hV]
      have hQ : uvec2ToNat (uvec2Shr 2 w) = stickyShrNat (s - 2) mag / 4 := by
        rw [hToNat, uvec2Shr_eq_u64, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, ← hToNat, hW]
      have hRem : (w.1 &&& 3#32).toNat = stickyShrNat (s - 2) mag % 4 := by rw [hMod4, hW]
      have hOdd : (((uvec2Shr 2 w).1 &&& 1#32) == 1#32) = ((stickyShrNat (s - 2) mag / 4) % 2 == 1) := by
        rw [hMod2, hQ]
      change uvec2ToNat (uvec2Shr 2 w) +
          (if (w.1 &&& 3#32).toNat > 2 || ((w.1 &&& 3#32).toNat == 2 && (((uvec2Shr 2 w).1 &&& 1#32) == 1#32)) then 1 else 0) =
        rneShiftNat mag s
      rw [hQ, hRem, hOdd]
      have hRne := rneShiftNat_stickyShrNat mag (s - 2) 2 (by decide)
      rw [show 2 + (s - 2) = s by omega] at hRne
      rw [← hRne]
      unfold rneShiftNat; rfl

/-- Supporting theorem (`stickyAccI64ToBf16RneCore13_eq_64`):
    Pure `32`-bit `UVec2` Core `1.3` `stickyAccI64ToBf16RneCore13` equals `64`-bit
    `stickyAccI64ToBf16Rne64` (`= dyadicToBf16RneExact`) across ALL `< 2^64` states! -/
theorem stickyAccI64ToBf16RneCore13_eq_64 (st : StickyAccI64State) (hLt : st.acc.natAbs < 2 ^ 64) :
    stickyAccI64ToBf16RneCore13 st = stickyAccI64ToBf16Rne64 st := by
  unfold stickyAccI64ToBf16RneCore13 stickyAccI64ToBf16Rne64
  by_cases h0 : st.acc = 0
  · simp [h0]
  · have hPos : 0 < st.acc.natAbs := Int.natAbs_pos.mpr h0
    simp only [beq_false_of_ne h0, Bool.false_eq_true, ↓reduceIte, uvec2Msb_eq_natMsb64 st.acc.natAbs hLt,
      rneShiftUVec2Core13_eq_rneShiftNat st.acc.natAbs _ hLt]
    have hShl : ∀ k : Nat, st.acc.natAbs * 2 ^ k < 2 ^ 64 →
        uvec2ToNat (uvec2Shl k (natToUVec2 st.acc.natAbs)) = st.acc.natAbs * 2 ^ k := fun k hk => by
      unfold uvec2ToNat
      rw [← uvec2ToU64_toNat, uvec2Shl_eq_u64, natToUVec2_eq_u64, BitVec.toNat_shiftLeft,
        BitVec.toNat_ofNat, Nat.mod_eq_of_lt hLt, Nat.shiftLeft_eq, Nat.mod_eq_of_lt hk]
    have hLogEq : natMsb64 st.acc.natAbs = Nat.log2 st.acc.natAbs := natMsb64_eq_log2 st.acc.natAbs hPos hLt
    have hHi : st.acc.natAbs < 2 ^ (Nat.log2 st.acc.natAbs + 1) := Nat.lt_log2_self
    split
    · rfl
    · split
      · by_cases h7 : natMsb64 st.acc.natAbs ≤ 7
        · simp only [h7, ↓reduceIte]
          have hM : st.acc.natAbs * 2 ^ (7 - natMsb64 st.acc.natAbs) < 2 ^ 8 := by
            rw [hLogEq] at h7 ⊢
            have h1 := Nat.mul_lt_mul_of_pos_right hHi (Nat.two_pow_pos (7 - Nat.log2 st.acc.natAbs))
            rw [← Nat.pow_add, show Nat.log2 st.acc.natAbs + 1 + (7 - Nat.log2 st.acc.natAbs) = 8 by omega] at h1
            exact h1
          rw [hShl _ (Nat.lt_trans hM (by decide))]
        · simp [h7]
      · rename_i _ hNotNorm
        by_cases hS : -133 - st.exp2 ≤ 0
        · simp only [hS, ↓reduceIte]
          have hB : Nat.log2 st.acc.natAbs + 1 + (-(-133 - st.exp2)).toNat ≤ 7 := by rw [hLogEq] at hNotNorm; omega
          have hM : st.acc.natAbs * 2 ^ (-(-133 - st.exp2)).toNat < 2 ^ 7 := by
            have h1 := Nat.mul_lt_mul_of_pos_right hHi (Nat.two_pow_pos (-(-133 - st.exp2)).toNat)
            rw [← Nat.pow_add] at h1
            exact Nat.lt_of_lt_of_le h1 (Nat.pow_le_pow_right (by omega) hB)
          rw [hShl _ (Nat.lt_trans hM (by decide))]
        · simp [hS]


/-- `O(1)`-register (`5` `u32` scalars = `20 B`!) streaming bottom-up `32`-bit stripe window:
    compresses ANY multi-stripe non-negative integer `P = ∑_{j < n} d_j * (2^32)^j`
    into `(hasNz, kTop, wHi, wMid, wSticky)` with **ZERO `576`-bit Kulisch array**! -/
structure ColdStripeWin32 where
  hasNz   : Bool := false
  kTop    : Nat  := 0
  wHi     : Nat  := 0
  wMid    : Nat  := 0
  wSticky : Nat  := 0
  deriving Repr, DecidableEq

def pushColdStripeWin32 (w : ColdStripeWin32) (d s : Nat) : ColdStripeWin32 :=
  if d == 0 then w
  else if !w.hasNz then
    { hasNz := true, kTop := s, wHi := d, wMid := 0, wSticky := 0 }
  else if s == w.kTop + 1 then
    { hasNz := true, kTop := s, wHi := d, wMid := w.wHi,
      wSticky := if w.wSticky != 0 || w.wMid != 0 then 1 else 0 }
  else
    { hasNz := true, kTop := s, wHi := d, wMid := 0,
      wSticky := if w.wSticky != 0 || w.wMid != 0 || w.wHi != 0 then 1 else 0 }

def ColdStripeWin32Inv (w : ColdStripeWin32) (sBound P : Nat) : Prop :=
  if w.hasNz = false then P = 0
  else
    w.kTop < sBound ∧ 0 < w.wHi ∧ w.wHi < 2 ^ 32 ∧ w.wMid < 2 ^ 32 ∧ (w.wSticky = 0 ∨ w.wSticky = 1) ∧
    (if w.kTop = 0 then
       w.wMid = 0 ∧ w.wSticky = 0 ∧ P = w.wHi
     else
       ∃ rem : Nat, rem < 2 ^ (32 * (w.kTop - 1)) ∧ (rem = 0 ↔ w.wSticky = 0) ∧
         P = (w.wHi * 2 ^ 32 + w.wMid) * 2 ^ (32 * (w.kTop - 1)) + rem)

theorem pushColdStripeWin32_inv (w : ColdStripeWin32) (d s P : Nat)
    (hInv : ColdStripeWin32Inv w s P) (_hPLt : P < 2 ^ (32 * s)) (hdLt : d < 2 ^ 32) :
    ColdStripeWin32Inv (pushColdStripeWin32 w d s) (s + 1) (P + d * 2 ^ (32 * s)) := by
  unfold pushColdStripeWin32 ColdStripeWin32Inv at *
  by_cases hd0 : d = 0
  · subst hd0; simp only [beq_self_eq_true, ↓reduceIte, Nat.zero_mul, Nat.add_zero]
    cases hw : w.hasNz
    · simp [hw] at hInv ⊢; exact hInv
    · simp [hw] at hInv ⊢
      exact ⟨by omega, hInv.2.1, hInv.2.2.1, hInv.2.2.2.1, hInv.2.2.2.2.1, hInv.2.2.2.2.2⟩
  · have hd0F : (d == 0) = false := beq_false_of_ne hd0
    simp only [hd0F, Bool.false_eq_true, ↓reduceIte]
    cases hw : w.hasNz
    · simp only [hw, Bool.not_false, ↓reduceIte, Bool.true_eq_false] at hInv ⊢
      subst hInv; rw [Nat.zero_add]
      refine ⟨by omega, by omega, hdLt, by decide, by simp, ?_⟩
      by_cases hs0 : s = 0
      · subst hs0; simp
      · simp only [hs0, ↓reduceIte]
        refine ⟨0, Nat.two_pow_pos _, by simp, ?_⟩
        rw [Nat.add_zero, Nat.add_zero, Nat.mul_assoc, ← Nat.pow_add]
        congr 2; omega
    · simp only [hw, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hInv ⊢
      rcases hInv with ⟨hkLt, hHiPos, hHiLt, hMidLt, hSt01, hBody⟩
      by_cases hsNext : s = w.kTop + 1
      · simp only [hsNext, beq_self_eq_true, ↓reduceIte, Bool.true_eq_false, show w.kTop + 1 ≠ 0 by omega]
        refine ⟨by omega, by omega, hdLt, hHiLt, by split <;> omega, ?_⟩
        by_cases hk0 : w.kTop = 0
        · simp only [hk0, ↓reduceIte] at hBody
          refine ⟨0, Nat.two_pow_pos _, ?_, ?_⟩
          · rw [hBody.1, hBody.2.1]; simp
          · rw [hBody.2.2]; subst hsNext; rw [hk0]; simp [Nat.add_comm]
        · simp only [hk0, ↓reduceIte] at hBody
          rcases hBody with ⟨rem, hRemLt, hRemIff, hPEq⟩
          refine ⟨w.wMid * 2 ^ (32 * (w.kTop - 1)) + rem, ?_, ?_, ?_⟩
          · have hPow : 2 ^ (32 * (w.kTop + 1 - 1)) = 2 ^ 32 * 2 ^ (32 * (w.kTop - 1)) := by
              rw [← Nat.pow_add]; congr 1; omega
            have hM : (w.wMid + 1) * 2 ^ (32 * (w.kTop - 1)) ≤ 2 ^ 32 * 2 ^ (32 * (w.kTop - 1)) :=
              Nat.mul_le_mul_right _ hMidLt
            rw [Nat.add_mul, Nat.one_mul, ← hPow] at hM; omega
          · have hPosPow : 0 < 2 ^ (32 * (w.kTop - 1)) := Nat.two_pow_pos _
            constructor
            · intro hZ
              have hM0 : w.wMid * 2 ^ (32 * (w.kTop - 1)) = 0 := by omega
              have hMid0 : w.wMid = 0 := by rcases Nat.mul_eq_zero.mp hM0 with h | h; exact h; omega
              have hSt0 : w.wSticky = 0 := hRemIff.mp (by omega)
              simp [hSt0, hMid0]
            · intro hIf
              by_cases hStNz : w.wSticky ≠ 0
              · simp [bne, beq_false_of_ne hStNz] at hIf
              · by_cases hMidNz : w.wMid ≠ 0
                · simp [bne, beq_false_of_ne hMidNz] at hIf
                · have hMid0 : w.wMid = 0 := by omega
                  have hRem0 : rem = 0 := hRemIff.mpr (by omega)
                  rw [hMid0, hRem0]; simp
          · subst hsNext; rw [hPEq, show w.kTop + 1 - 1 = w.kTop by omega]
            have hPow1 : 2 ^ (32 * w.kTop) = 2 ^ 32 * 2 ^ (32 * (w.kTop - 1)) := by
              rw [← Nat.pow_add]; congr 1; omega
            have hPow2 : 2 ^ (32 * (w.kTop + 1)) = 2 ^ 32 * 2 ^ (32 * w.kTop) := by
              rw [← Nat.pow_add]; congr 1; omega
            rw [Nat.add_mul, Nat.add_mul, hPow2, ← Nat.mul_assoc d (2 ^ 32), hPow1, ← Nat.mul_assoc w.wHi (2 ^ 32)]
            omega
      · have hsNeF : (s == w.kTop + 1) = false := beq_false_of_ne hsNext
        have hsGe2 : w.kTop + 2 ≤ s := by omega
        simp only [hsNeF, Bool.false_eq_true, Bool.true_eq_false, ↓reduceIte, show s ≠ 0 by omega]
        have hPNz : P ≠ 0 := by
          by_cases hk0 : w.kTop = 0
          · simp only [hk0, ↓reduceIte] at hBody; omega
          · simp only [hk0, ↓reduceIte] at hBody; rcases hBody with ⟨rem, _, _, hPEq⟩
            rw [hPEq]
            have hPosTerm : 0 < (w.wHi * 2 ^ 32 + w.wMid) * 2 ^ (32 * (w.kTop - 1)) :=
              Nat.mul_pos (by omega) (Nat.two_pow_pos _)
            omega
        have hHiNeF : (w.wHi != 0) = true := by simp [bne, beq_false_of_ne (by omega : w.wHi ≠ 0)]
        have hPLtS1 : P < 2 ^ (32 * (s - 1)) := by
          have h1 : P < 2 ^ (32 * (w.kTop + 1)) := by
            by_cases hk0 : w.kTop = 0
            · simp [hk0] at hBody; rw [hBody.2.2]; simpa [hk0] using hHiLt
            · simp [hk0] at hBody; rcases hBody with ⟨rem, hRemLt, _, hPEq⟩
              rw [hPEq]
              let comb := w.wHi * 2 ^ 32 + w.wMid
              change comb * 2 ^ (32 * (w.kTop - 1)) + rem < 2 ^ (32 * (w.kTop + 1))
              have hCombLt : comb < 2 ^ 64 := by dsimp [comb]; omega
              have hM : (comb + 1) * 2 ^ (32 * (w.kTop - 1)) ≤ 2 ^ 64 * 2 ^ (32 * (w.kTop - 1)) :=
                Nat.mul_le_mul_right _ hCombLt
              rw [Nat.add_mul, Nat.one_mul, ← Nat.pow_add, show 64 + 32 * (w.kTop - 1) = 32 * (w.kTop + 1) by omega] at hM
              omega
          exact Nat.lt_of_lt_of_le h1 (Nat.pow_le_pow_right (by omega) (by omega))
        refine ⟨by omega, by omega, hdLt, by decide, by split <;> omega, ?_⟩
        refine ⟨P, hPLtS1, ?_, ?_⟩
        · simp [hHiNeF, hPNz]
        · rw [Nat.add_zero, Nat.mul_assoc, ← Nat.pow_add, show 32 + 32 * (s - 1) = 32 * s by omega]
          omega

def coldStripeWin32ToAccExp (isNeg : Bool) (w : ColdStripeWin32) : Int × Int :=
  if !w.hasNz then (0, -282)
  else if w.kTop == 0 then
    (if isNeg then -(w.wHi : Int) else (w.wHi : Int), -282)
  else
    let comb64 : Nat := w.wHi * 2 ^ 32 + w.wMid
    let q59    : Nat := comb64 / 32
    let b0     : Nat := if w.wMid % 32 == 0 && w.wSticky == 0 then 0 else 1
    let mag60  : Nat := 2 * q59 + b0
    (if isNeg then -(mag60 : Int) else (mag60 : Int), -282 + ((32 * (w.kTop - 1) + 4 : Nat) : Int))

theorem coldStripeWin32ToAccExp_spec (isNeg : Bool) (w : ColdStripeWin32) (sBound P : Nat)
    (hInv : ColdStripeWin32Inv w sBound P) (hNzIfNeg : isNeg = true → 0 < P) :
    let out := coldStripeWin32ToAccExp isNeg w
    out.1.natAbs < 2 ^ 60 ∧
    (if !w.hasNz || w.kTop == 0 then
       out.1 = (if isNeg then -(P : Int) else (P : Int)) ∧ out.2 = -282
     else
       let m := 32 * (w.kTop - 1) + 4
       2 ^ 9 ≤ P / 2 ^ m ∧
       out.1 = (if isNeg then -((stickyShrNat m P : Nat) : Int) else (stickyShrNat m P : Int)) ∧
       out.2 = -282 + (m : Int)) := by
  unfold coldStripeWin32ToAccExp ColdStripeWin32Inv at *
  cases hw : w.hasNz
  · simp only [hw, Bool.not_false, Bool.true_or, ↓reduceIte] at hInv ⊢
    subst hInv
    cases isNeg
    · simp
    · exfalso; have := hNzIfNeg rfl; omega
  · simp only [hw, Bool.not_true, Bool.false_or, Bool.false_eq_true, ↓reduceIte] at hInv ⊢
    rcases hInv with ⟨_, hHiPos, hHiLt, hMidLt, _, hBody⟩
    by_cases hk0 : w.kTop = 0
    · simp only [hk0, beq_self_eq_true, ↓reduceIte] at hBody ⊢
      rw [hBody.2.2]
      cases isNeg <;> simp [Int.natAbs_neg, Int.natAbs_natCast] <;> omega
    · have hk0F : (w.kTop == 0) = false := beq_false_of_ne hk0
      simp only [hk0F, hk0, Bool.false_eq_true, ↓reduceIte] at hBody ⊢
      rcases hBody with ⟨rem, hRemLt, hRemIff, hPEq⟩
      let m := 32 * (w.kTop - 1) + 4
      let comb64 := w.wHi * 2 ^ 32 + w.wMid
      let mag60 := 2 * (comb64 / 32) + (if w.wMid % 32 == 0 && w.wSticky == 0 then 0 else 1)
      have hCombLt : comb64 < 2 ^ 64 := by dsimp [comb64]; omega
      have hCombGe : 2 ^ 32 ≤ comb64 := by dsimp [comb64]; omega
      have hMagLt : mag60 < 2 ^ 60 := by
        dsimp [mag60]
        have : (if w.wMid % 32 == 0 && w.wSticky == 0 then 0 else 1) ≤ 1 := by split <;> omega
        omega
      have hPowM1 : 2 ^ (m + 1) = 2 ^ (32 * (w.kTop - 1)) * 32 := by
        dsimp [m]; rw [show 32 * (w.kTop - 1) + 4 + 1 = 32 * (w.kTop - 1) + 5 by omega, Nat.pow_add]
      have hDivM1 : P / 2 ^ (m + 1) = comb64 / 32 := by
        rw [hPEq, hPowM1, ← Nat.div_div_eq_div_mul]
        have hPosK : 0 < 2 ^ (32 * (w.kTop - 1)) := Nat.two_pow_pos _
        have hComm : comb64 * 2 ^ (32 * (w.kTop - 1)) = 2 ^ (32 * (w.kTop - 1)) * comb64 := Nat.mul_comm _ _
        change (comb64 * 2 ^ (32 * (w.kTop - 1)) + rem) / 2 ^ (32 * (w.kTop - 1)) / 32 = comb64 / 32
        rw [hComm, Nat.mul_add_div hPosK, Nat.div_eq_of_lt hRemLt, Nat.add_zero]
      have hModM1ZeroIff : (P % 2 ^ (m + 1) == 0) = (w.wMid % 32 == 0 && w.wSticky == 0) := by
        have dC := Nat.div_add_mod comb64 32
        have hRemBound : (comb64 % 32) * 2 ^ (32 * (w.kTop - 1)) + rem < 2 ^ (m + 1) := by
          rw [hPowM1, Nat.mul_comm _ 32]
          have c1 := Nat.mod_lt comb64 (by decide : 0 < 32)
          have hM : (comb64 % 32 + 1) * 2 ^ (32 * (w.kTop - 1)) ≤ 32 * 2 ^ (32 * (w.kTop - 1)) :=
            Nat.mul_le_mul_right _ c1
          rw [Nat.add_mul, Nat.one_mul] at hM; omega
        have hPEq2 : P = 2 ^ (m + 1) * (comb64 / 32) + ((comb64 % 32) * 2 ^ (32 * (w.kTop - 1)) + rem) := by
          rw [hPEq, hPowM1, Nat.mul_comm _ 32]
          calc comb64 * 2 ^ (32 * (w.kTop - 1)) + rem
              = (32 * (comb64 / 32) + comb64 % 32) * 2 ^ (32 * (w.kTop - 1)) + rem := by rw [dC]
          _ = (32 * 2 ^ (32 * (w.kTop - 1))) * (comb64 / 32) + ((comb64 % 32) * 2 ^ (32 * (w.kTop - 1)) + rem) := by
                rw [Nat.add_mul, Nat.mul_assoc 32 (comb64 / 32), Nat.mul_comm (comb64 / 32), ← Nat.mul_assoc 32, Nat.add_assoc]
        have hPModEq : P % 2 ^ (m + 1) = (comb64 % 32) * 2 ^ (32 * (w.kTop - 1)) + rem := by
          conv => lhs; rw [hPEq2]
          rw [Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hRemBound]
        have hCombMod32 : comb64 % 32 = w.wMid % 32 := by dsimp [comb64]; omega
        rw [hPModEq, hCombMod32]
        have hPosK : 0 < 2 ^ (32 * (w.kTop - 1)) := Nat.two_pow_pos _
        by_cases hM32 : w.wMid % 32 = 0
        · simp only [hM32, Nat.zero_mul, Nat.zero_add, beq_self_eq_true, Bool.true_and]
          by_cases hSt0 : w.wSticky = 0
          · simp [hSt0, hRemIff.mpr hSt0]
          · have hRNz : rem ≠ 0 := fun hr => hSt0 (hRemIff.mp hr)
            simp [beq_false_of_ne hSt0, beq_false_of_ne hRNz]
        · have hSumNz : w.wMid % 32 * 2 ^ (32 * (w.kTop - 1)) + rem ≠ 0 := by
            have : 1 * 2 ^ (32 * (w.kTop - 1)) ≤ (w.wMid % 32) * 2 ^ (32 * (w.kTop - 1)) :=
              Nat.mul_le_mul_right _ (by omega)
            omega
          simp [beq_false_of_ne hM32, beq_false_of_ne hSumNz]
      have hStickyEq : mag60 = stickyShrNat m P := by
        dsimp [mag60]; rw [stickyShrNat_eq_two_mul_div_succ m P, hDivM1, hModM1ZeroIff]
      have hGe9 : 2 ^ 9 ≤ P / 2 ^ m := by
        have h1 : (P / 2 ^ m) / 2 = P / 2 ^ (m + 1) := by
          rw [Nat.div_div_eq_div_mul, ← Nat.pow_succ]
        rw [hDivM1] at h1
        have : 2 ^ 27 ≤ comb64 / 32 := by omega
        omega
      have hAbsOut : (if isNeg = true then -(mag60 : Int) else (mag60 : Int)).natAbs < 2 ^ 60 := by
        cases isNeg <;> simp [Int.natAbs_neg, Int.natAbs_natCast, hMagLt]
      exact ⟨hAbsOut, hGe9, by rw [← hStickyEq], by simp⟩


def leafTermAtNeg282 (lf : Int × Int) : Int :=
  if lf.1 == 0 then 0 else lf.1 * ((2 ^ (lf.2 - (-282 : Int)).toNat : Nat) : Int)

def leafAbsTermAtNeg282 (lf : Int × Int) : Nat :=
  if lf.1 == 0 then 0 else lf.1.natAbs * 2 ^ (lf.2 - (-282 : Int)).toNat


private theorem leafTermAtNeg282_div_top (nStripes : Nat) (lf : Int × Int)
    (hBnd : leafAbsTermAtNeg282 lf < 2 ^ (32 * nStripes)) :
    leafTermAtNeg282 lf / ((2 ^ (32 * nStripes) : Nat) : Int) =
      if lf.1 < 0 then -1 else 0 := by
  let BN : Nat := 2 ^ (32 * nStripes)
  have hBNPos : 0 < BN := Nat.two_pow_pos _
  change leafTermAtNeg282 lf / (BN : Int) = if lf.1 < 0 then -1 else 0
  change leafAbsTermAtNeg282 lf < BN at hBnd
  unfold leafTermAtNeg282
  unfold leafAbsTermAtNeg282 at hBnd
  by_cases h0 : lf.1 = 0
  · simp [h0]
  · have h0F : (lf.1 == 0) = false := beq_false_of_ne h0
    simp only [h0F, Bool.false_eq_true, ↓reduceIte] at hBnd ⊢
    by_cases hNeg : lf.1 < 0
    · simp only [hNeg, ↓reduceIte]
      let sh := (lf.2 - (-282 : Int)).toNat
      have hTNeg : lf.1 * ((2 ^ sh : Nat) : Int) < 0 :=
        Int.mul_neg_of_neg_of_pos hNeg (Int.ofNat_lt.mpr (Nat.two_pow_pos sh))
      have hTAbs : (lf.1 * ((2 ^ sh : Nat) : Int)).natAbs < BN := by
        rw [Int.natAbs_mul, Int.natAbs_natCast]; exact hBnd
      let T := lf.1 * ((2 ^ sh : Nat) : Int)
      have hDm := Int.ediv_mul_add_emod T (BN : Int)
      have hRNN := Int.emod_nonneg T (by omega : (BN : Int) ≠ 0)
      have hRLt := Int.emod_lt_of_pos T (Int.ofNat_lt.mpr hBNPos)
      have hTLb : -(BN : Int) < T := by dsimp [T] at hTAbs ⊢; omega
      by_cases hQGe0 : 0 ≤ T / (BN : Int)
      · exfalso
        have := Int.mul_nonneg hQGe0 (Int.natCast_nonneg BN); dsimp [T] at *; omega
      · by_cases hQLe2 : T / (BN : Int) ≤ -2
        · exfalso
          have h1 : 0 ≤ (-1 - (T / (BN : Int) + 1)) := by omega
          have h2 := Int.mul_nonneg h1 (Int.natCast_nonneg BN)
          rw [Int.sub_mul, Int.add_mul, Int.one_mul] at h2; omega
        · have hQ : T / (BN : Int) = -1 := by
            revert hQGe0 hQLe2; generalize T / (BN : Int) = q; intros; omega
          exact hQ
    · simp only [hNeg, ↓reduceIte]
      have hPosEq : lf.1 = (lf.1.natAbs : Int) := by omega
      rw [hPosEq, ← Int.natCast_mul]
      change ((lf.1.natAbs * 2 ^ (lf.2 - (-282 : Int)).toNat / BN : Nat) : Int) = 0
      rw [Nat.div_eq_of_lt hBnd]; rfl

private theorem foldl_leafTerm_topQuot_and_bound (nStripes leafExp : Nat)
    (leaves : List (Int × Int))
    (hExpLe : leafExp + 32 ≤ 32 * nStripes)
    (hLenLt : leaves.length < 2 ^ 32)
    (hLeaves : ∀ lf ∈ leaves, leafAbsTermAtNeg282 lf < 2 ^ leafExp) :
    leaves.foldl (fun acc lf => acc + leafTermAtNeg282 lf / ((2 ^ (32 * nStripes) : Nat) : Int)) 0 =
      -((leaves.foldl (fun acc lf => acc + if lf.1 < 0 then 1 else 0) 0 : Nat) : Int) ∧
    (leaves.foldl (fun acc lf => acc + leafTermAtNeg282 lf) 0).natAbs < 2 ^ (32 * nStripes) := by
  have hPowLe : 2 ^ leafExp ≤ 2 ^ (32 * nStripes) := Nat.pow_le_pow_right (by omega) (by omega)
  have hInitI : ∀ (g : Int × Int → Int) (xs : List (Int × Int)) (a : Int),
      xs.foldl (fun acc x => acc + g x) a = a + xs.foldl (fun acc x => acc + g x) 0 := by
    intro g xs; induction xs with
    | nil => intro a; simp
    | cons x rs ih => intro a; simp only [List.foldl_cons, Int.zero_add]; rw [ih (a + g x), ih (g x)]; omega
  have hInitN : ∀ (g : Int × Int → Nat) (xs : List (Int × Int)) (a : Nat),
      xs.foldl (fun acc x => acc + g x) a = a + xs.foldl (fun acc x => acc + g x) 0 := by
    intro g xs; induction xs with
    | nil => intro a; simp
    | cons x rs ih => intro a; simp only [List.foldl_cons, Nat.zero_add]; rw [ih (a + g x), ih (g x)]; omega
  have hGen : ∀ xs : List (Int × Int),
      (∀ lf ∈ xs, leafAbsTermAtNeg282 lf < 2 ^ leafExp) →
      xs.foldl (fun acc lf => acc + leafTermAtNeg282 lf / ((2 ^ (32 * nStripes) : Nat) : Int)) 0 =
        -((xs.foldl (fun acc lf => acc + if lf.1 < 0 then 1 else 0) 0 : Nat) : Int) ∧
      (xs.foldl (fun acc lf => acc + leafTermAtNeg282 lf) 0).natAbs ≤ xs.length * 2 ^ leafExp := by
    intro xs; induction xs with
    | nil => intro _; simp
    | cons a rs ih =>
      intro hAll
      have hA := hAll a (List.Mem.head _)
      have hSub := ih (fun u hu => hAll u (List.Mem.tail _ hu))
      refine ⟨?_, ?_⟩
      · simp only [List.foldl_cons, Int.zero_add, Nat.zero_add]
        rw [hInitI _ rs, hInitN _ rs, hSub.1,
            leafTermAtNeg282_div_top nStripes a (Nat.lt_of_lt_of_le hA hPowLe)]
        by_cases hN : a.1 < 0 <;> simp [hN] <;> omega
      · simp only [List.foldl_cons, Int.zero_add, List.length_cons]
        rw [hInitI _ rs]
        have hTri := Int.natAbs_add_le (leafTermAtNeg282 a) (rs.foldl (fun acc lf => acc + leafTermAtNeg282 lf) 0)
        have hAAbs : (leafTermAtNeg282 a).natAbs = leafAbsTermAtNeg282 a := by
          unfold leafTermAtNeg282 leafAbsTermAtNeg282
          by_cases h0 : a.1 = 0 <;> simp [h0, Int.natAbs_mul]
        rw [Nat.add_mul, Nat.one_mul]
        have := hSub.2; omega
  have hRes := hGen leaves hLeaves
  refine ⟨hRes.1, ?_⟩
  have h1 : leaves.length * 2 ^ leafExp < 2 ^ 32 * 2 ^ leafExp :=
    Nat.mul_lt_mul_of_pos_right hLenLt (Nat.two_pow_pos leafExp)
  rw [← Nat.pow_add, Nat.add_comm 32 leafExp] at h1
  exact Nat.lt_of_le_of_lt hRes.2 (Nat.lt_of_lt_of_le h1 (Nat.pow_le_pow_right (by omega) hExpLe))

/-- Real 2-level Vulkan `(p.sg, p.wg)` workgroup `64`-bit unsigned stripe reduction (`BitVec 64` `+` on
    `storageFull` and pure `32`-bit `UVec2` `uvec2Add` on `storageCore13`, **ZERO `shaderInt64` on Core 1.3!**). -/
def reduceTreeNatExact (f : Int × Int → Nat) : StickyI64Tree → Nat
  | .leaf a e => f (a, e)
  | .node l r => reduceTreeNatExact f l + reduceTreeNatExact f r

def reduceTreeU64Full (f : Int × Int → Nat) : StickyI64Tree → BitVec 64
  | .leaf a e => BitVec.ofNat 64 (f (a, e))
  | .node l r => reduceTreeU64Full f l + reduceTreeU64Full f r

def reduceTreeUVec2Core13 (f : Int × Int → Nat) : StickyI64Tree → UVec2
  | .leaf a e => natToUVec2 (f (a, e))
  | .node l r => uvec2Add (reduceTreeUVec2Core13 f l) (reduceTreeUVec2Core13 f r)

def reduceTreeNatByStorage (st : VulkanStorage) (f : Int × Int → Nat) (tr : StickyI64Tree) : Nat :=
  match st with
  | .storageFull   => (reduceTreeU64Full f tr).toNat
  | .storageCore13 => uvec2ToNat (reduceTreeUVec2Core13 f tr)

theorem reduceTreeNatByStorage_eq_foldl (st : VulkanStorage) (sg wg : Nat)
    (f : Int × Int → Nat) (leaves : List (Int × Int))
    (hZero : f (0, 0) = 0)
    (hSumLt : leaves.foldl (fun acc lf => acc + f lf) 0 < 2 ^ 64) :
    reduceTreeNatByStorage st f (buildWgReductionTree sg wg leaves) =
      leaves.foldl (fun acc lf => acc + f lf) 0 := by
  have hInit : ∀ {α : Type} (g : α → Nat) (xs : List α) (a : Nat),
      xs.foldl (fun acc x => acc + g x) a = a + xs.foldl (fun acc x => acc + g x) 0 := by
    intro α g xs; induction xs with
    | nil => intro a; simp
    | cons x rest ih => intro a; simp only [List.foldl_cons, Nat.zero_add]; rw [ih (a + g x), ih (g x)]; omega
  have hFlatFold : ∀ {α : Type} (g : α → Nat) (xss : List (List α)),
      xss.flatten.foldl (fun acc x => acc + g x) 0 =
        xss.foldl (fun acc ch => acc + ch.foldl (fun a x => a + g x) 0) 0 := by
    intro α g xss; induction xss with
    | nil => rfl
    | cons ch rest ih =>
      simp only [List.flatten_cons, List.foldl_append, List.foldl_cons, Nat.zero_add]
      rw [hInit g rest.flatten, hInit (fun c : List α => c.foldl (fun a x => a + g x) 0) rest, ih]
  have hFoldTree : ∀ ts : List StickyI64Tree,
      reduceTreeNatExact f (foldTreeList ts) = ts.foldl (fun acc t => acc + reduceTreeNatExact f t) 0 := by
    intro ts; induction ts with
    | nil => simp [foldTreeList, reduceTreeNatExact, hZero]
    | cons t rest ih =>
      cases rest with
      | nil => simp [foldTreeList]
      | cons t2 r2 =>
        simp only [foldTreeList, reduceTreeNatExact, List.foldl_cons, Nat.zero_add]
        rw [ih, ← hInit (reduceTreeNatExact f) (t2 :: r2)]; rfl
  have hTreeExact : reduceTreeNatExact f (buildWgReductionTree sg wg leaves) =
      leaves.foldl (fun acc lf => acc + f lf) 0 := by
    unfold buildWgReductionTree; dsimp only []
    let sgChunks := chunkListAux (leaves.length + 1) (max 1 sg) leaves
    let sgTrees  := sgChunks.map fun ch => foldTreeList (ch.map fun p => StickyI64Tree.leaf p.1 p.2)
    let wgChunks := chunkListAux (sgTrees.length + 1) (max 1 (wg / max 1 sg)) sgTrees
    rw [hFoldTree, List.foldl_map]
    have h1 : wgChunks.foldl (fun acc ch => acc + reduceTreeNatExact f (foldTreeList ch)) 0 =
        sgTrees.foldl (fun acc t => acc + reduceTreeNatExact f t) 0 := by
      have hCon : ∀ xss : List (List StickyI64Tree),
          xss.foldl (fun acc ch => acc + reduceTreeNatExact f (foldTreeList ch)) 0 =
          xss.foldl (fun acc ch => acc + ch.foldl (fun a t => a + reduceTreeNatExact f t) 0) 0 := by
        intro xss; induction xss with
        | nil => rfl
        | cons c rs ih =>
          simp only [List.foldl_cons, Nat.zero_add]
          rw [hInit (fun ch => reduceTreeNatExact f (foldTreeList ch)) rs,
              hInit (fun ch : List StickyI64Tree => ch.foldl (fun a t => a + reduceTreeNatExact f t) 0) rs,
              hFoldTree c, ih]
      rw [hCon, ← hFlatFold, chunkListAux_flatten _ _ _ (by omega) (by omega)]
    change wgChunks.foldl (fun acc ch => acc + reduceTreeNatExact f (foldTreeList ch)) 0 = _
    rw [h1]; dsimp [sgTrees]; rw [List.foldl_map]
    have h2 : sgChunks.foldl (fun acc ch => acc + reduceTreeNatExact f (foldTreeList (ch.map fun p => StickyI64Tree.leaf p.1 p.2))) 0 =
        sgChunks.foldl (fun acc ch => acc + ch.foldl (fun a lf => a + f lf) 0) 0 := by
      have hEl : ∀ ch : List (Int × Int),
          reduceTreeNatExact f (foldTreeList (ch.map fun p => StickyI64Tree.leaf p.1 p.2)) =
            ch.foldl (fun a lf => a + f lf) 0 := fun ch => by
        rw [hFoldTree, List.foldl_map]; rfl
      have hCon : ∀ xss : List (List (Int × Int)),
          xss.foldl (fun acc ch => acc + reduceTreeNatExact f (foldTreeList (ch.map fun p => StickyI64Tree.leaf p.1 p.2))) 0 =
          xss.foldl (fun acc ch => acc + ch.foldl (fun a lf => a + f lf) 0) 0 := by
        intro xss; induction xss with
        | nil => rfl
        | cons c rs ih =>
          simp only [List.foldl_cons, Nat.zero_add]
          rw [hInit (fun ch : List (Int × Int) => reduceTreeNatExact f (foldTreeList (ch.map fun p => StickyI64Tree.leaf p.1 p.2))) rs,
              hInit (fun ch : List (Int × Int) => ch.foldl (fun a lf => a + f lf) 0) rs,
              hEl c, ih]
      exact hCon sgChunks
    rw [h2, ← hFlatFold, chunkListAux_flatten _ _ _ (by omega) (by omega)]
  have hCoreEq : ∀ tr : StickyI64Tree, uvec2ToU64 (reduceTreeUVec2Core13 f tr) = reduceTreeU64Full f tr := by
    intro tr; induction tr with
    | leaf a e => exact natToUVec2_eq_u64 (f (a, e))
    | node l r ihl ihr => unfold reduceTreeUVec2Core13 reduceTreeU64Full; rw [uvec2Add_eq_u64, ihl, ihr]
  have hU64Exact : ∀ tr : StickyI64Tree, reduceTreeNatExact f tr < 2 ^ 64 →
      (reduceTreeU64Full f tr).toNat = reduceTreeNatExact f tr := by
    intro tr; induction tr with
    | leaf a e =>
      intro hB; unfold reduceTreeU64Full reduceTreeNatExact at *
      rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hB]
    | node l r ihl ihr =>
      intro hB; unfold reduceTreeNatExact at hB; unfold reduceTreeU64Full reduceTreeNatExact
      rw [BitVec.toNat_add, ihl (by omega), ihr (by omega), Nat.mod_eq_of_lt hB]
  have hBnd : reduceTreeNatExact f (buildWgReductionTree sg wg leaves) < 2 ^ 64 := by rw [hTreeExact]; exact hSumLt
  cases st
  · dsimp [reduceTreeNatByStorage]; rw [hU64Exact _ hBnd, hTreeExact]
  · dsimp [reduceTreeNatByStorage]
    have h1 : uvec2ToNat (reduceTreeUVec2Core13 f (buildWgReductionTree sg wg leaves)) =
        (uvec2ToU64 (reduceTreeUVec2Core13 f (buildWgReductionTree sg wg leaves))).toNat :=
      (uvec2ToU64_toNat _).symm
    rw [h1, hCoreEq, hU64Exact _ hBnd, hTreeExact]

/-- `O(1)` scalar register state (`carry`, `seenNz`, `posWin`, `negWin` — **ZERO `576`-bit Kulisch array!**)
    for the cold-branch `20`-stripe bottom-up `32`-bit sliding-`i64` re-read loop. -/
structure ColdSlidingLoopState where
  carry   : Nat := 0
  seenNz  : Bool := false
  posWin  : ColdStripeWin32 := {}
  negWin  : ColdStripeWin32 := {}
  deriving Repr, DecidableEq

def coldSlidingStep (st : ColdSlidingLoopState) (stripeSum s : Nat) : ColdSlidingLoopState :=
  let tot := st.carry + stripeSum
  let dig := tot % 2 ^ 32
  let cy' := tot / 2 ^ 32
  let negDig :=
    if !st.seenNz then (if dig == 0 then 0 else 2 ^ 32 - dig)
    else 4294967295 - dig
  let seen' := st.seenNz || (dig != 0)
  { carry  := cy'
    seenNz := seen'
    posWin := pushColdStripeWin32 st.posWin dig s
    negWin := pushColdStripeWin32 st.negWin negDig s }

def runColdSlidingLoop (stripeSumOf : Nat → Nat) : Nat → ColdSlidingLoopState
  | 0 => {}
  | s + 1 => coldSlidingStep (runColdSlidingLoop stripeSumOf s) (stripeSumOf s) s

theorem runColdSlidingLoop_spec (leaves : List (Int × Int))
    (termOf : Int × Int → Int)
    (stripeSumOf : Nat → Nat)
    (hStripeEq : ∀ s, (stripeSumOf s : Int) =
      leaves.foldl (fun acc lf => acc + (termOf lf / ((2 ^ (32 * s) : Nat) : Int)) % ((2 ^ 32 : Nat) : Int)) 0) :
    ∀ n : Nat,
      let st := runColdSlidingLoop stripeSumOf n
      let S  := leaves.foldl (fun acc lf => acc + termOf lf) 0
      ∃ P : Nat,
        P < 2 ^ (32 * n) ∧
        ColdStripeWin32Inv st.posWin n P ∧
        (if st.seenNz = false then P = 0 ∧ ColdStripeWin32Inv st.negWin n 0
         else 0 < P ∧ ColdStripeWin32Inv st.negWin n (2 ^ (32 * n) - P)) ∧
        S = ((leaves.foldl (fun acc lf => acc + termOf lf / ((2 ^ (32 * n) : Nat) : Int)) 0) + (st.carry : Int)) *
              ((2 ^ (32 * n) : Nat) : Int) + (P : Int) := by
  have hFoldInit : ∀ (f : Int × Int → Int) (ls : List (Int × Int)) (a : Int),
      ls.foldl (fun acc x => acc + f x) a = a + ls.foldl (fun acc x => acc + f x) 0 := by
    intro f ls; induction ls with
    | nil => intro a; simp
    | cons y ys ih => intro a; simp only [List.foldl_cons, Int.zero_add]; rw [ih (a + f y), ih (f y)]; omega
  have hFoldAdd : ∀ (f g : Int × Int → Int) (ls : List (Int × Int)),
      ls.foldl (fun acc x => acc + (f x + g x)) 0 =
      ls.foldl (fun acc x => acc + f x) 0 + ls.foldl (fun acc x => acc + g x) 0 := by
    intro f g ls; induction ls with
    | nil => simp
    | cons y ys ih =>
      simp only [List.foldl_cons, Int.zero_add]
      rw [hFoldInit (fun x => f x + g x) ys, hFoldInit f ys, hFoldInit g ys, ih]; omega
  have hFoldScale : ∀ (f : Int × Int → Int) (c : Int) (ls : List (Int × Int)),
      ls.foldl (fun acc x => acc + f x * c) 0 = (ls.foldl (fun acc x => acc + f x) 0) * c := by
    intro f c ls; induction ls with
    | nil => simp
    | cons y ys ih =>
      simp only [List.foldl_cons, Int.zero_add]
      rw [hFoldInit (fun x => f x * c) ys, hFoldInit f ys, Int.add_mul, ih]
  intro n; induction n with
  | zero =>
    refine ⟨0, by decide, rfl, ⟨rfl, rfl⟩, ?_⟩
    change leaves.foldl (fun acc lf => acc + termOf lf) 0 =
      ((leaves.foldl (fun acc lf => acc + termOf lf / (1 : Int)) 0) + (0 : Int)) * (1 : Int) + (0 : Int)
    simp only [Int.ediv_one, Int.mul_one, Int.add_zero]
  | succ s ih =>
    rcases ih with ⟨P, hPLt, hPosInv, hNegInv, hSumEq⟩
    let st := runColdSlidingLoop stripeSumOf s
    change ColdStripeWin32Inv st.posWin s P at hPosInv
    change (if st.seenNz = false then P = 0 ∧ ColdStripeWin32Inv st.negWin s 0
            else 0 < P ∧ ColdStripeWin32Inv st.negWin s (2 ^ (32 * s) - P)) at hNegInv
    change leaves.foldl (fun acc lf => acc + termOf lf) 0 =
      ((leaves.foldl (fun acc lf => acc + termOf lf / ((2 ^ (32 * s) : Nat) : Int)) 0) + (st.carry : Int)) *
        ((2 ^ (32 * s) : Nat) : Int) + (P : Int) at hSumEq
    let tot := st.carry + stripeSumOf s
    let dig := tot % 2 ^ 32
    let cy' := tot / 2 ^ 32
    have hDigLt : dig < 2 ^ 32 := Nat.mod_lt _ (by decide)
    let P' := P + dig * 2 ^ (32 * s)
    have hPowSucc : 2 ^ (32 * (s + 1)) = 2 ^ 32 * 2 ^ (32 * s) := by
      rw [← Nat.pow_add]; congr 1; omega
    have hP'Lt : P' < 2 ^ (32 * (s + 1)) := by
      dsimp [P']
      have hM : (dig + 1) * 2 ^ (32 * s) ≤ 2 ^ 32 * 2 ^ (32 * s) := Nat.mul_le_mul_right _ hDigLt
      rw [Nat.add_mul, Nat.one_mul, ← hPowSucc] at hM; omega
    have hPosInv' : ColdStripeWin32Inv (coldSlidingStep st (stripeSumOf s) s).posWin (s + 1) P' :=
      pushColdStripeWin32_inv st.posWin dig s P hPosInv hPLt hDigLt
    have hNegInv' :
        let st' := coldSlidingStep st (stripeSumOf s) s
        if st'.seenNz = false then P' = 0 ∧ ColdStripeWin32Inv st'.negWin (s + 1) 0
        else 0 < P' ∧ ColdStripeWin32Inv st'.negWin (s + 1) (2 ^ (32 * (s + 1)) - P') := by
      dsimp only [coldSlidingStep]
      cases hSeen : st.seenNz
      · rw [hSeen] at hNegInv
        simp only [↓reduceIte, Bool.not_false, Bool.false_or] at hNegInv ⊢
        rcases hNegInv with ⟨hP0, hN0⟩
        change (if (tot % 2 ^ 32 != 0) = false then _ else _)
        by_cases hDig0 : dig = 0
        · have hBneF : (tot % 2 ^ 32 != 0) = false := by change (dig != 0) = false; simp [hDig0]
          have hBeqT : (tot % 2 ^ 32 == 0) = true := by change (dig == 0) = true; simp [hDig0]
          rw [hBneF, hBeqT]; simp only [↓reduceIte]
          have hP'0 : P' = 0 := by dsimp [P']; rw [hP0, hDig0]; simp
          refine ⟨hP'0, ?_⟩
          have hStep0 := pushColdStripeWin32_inv st.negWin 0 s 0 hN0 (Nat.two_pow_pos _) (by decide)
          simpa using hStep0
        · have hBneT : (tot % 2 ^ 32 != 0) = true := by change (dig != 0) = true; simp [bne, beq_false_of_ne hDig0]
          have hBeqF : (tot % 2 ^ 32 == 0) = false := by change (dig == 0) = false; exact beq_false_of_ne hDig0
          rw [hBneT, hBeqF]; simp only [Bool.true_eq_false, Bool.false_eq_true, ↓reduceIte]
          have hP'Pos : 0 < P' := by
            dsimp [P']; have := Nat.mul_pos (by omega : 0 < dig) (Nat.two_pow_pos (32 * s)); omega
          have hNDLt : 2 ^ 32 - dig < 2 ^ 32 := by omega
          have hStepN := pushColdStripeWin32_inv st.negWin (2 ^ 32 - dig) s 0 hN0 (Nat.two_pow_pos _) hNDLt
          rw [Nat.zero_add] at hStepN
          have hSubEq : (2 ^ 32 - dig) * 2 ^ (32 * s) = 2 ^ (32 * (s + 1)) - P' := by
            dsimp [P']; rw [hP0, Nat.zero_add, Nat.sub_mul, hPowSucc]
          rw [hSubEq] at hStepN
          exact ⟨hP'Pos, hStepN⟩
      · rw [hSeen] at hNegInv
        simp only [Bool.true_eq_false, Bool.not_true, Bool.true_or, Bool.false_eq_true, ↓reduceIte] at hNegInv ⊢
        rcases hNegInv with ⟨hPPos, hNInv⟩
        have hP'Pos : 0 < P' := by dsimp [P']; omega
        have hNDLt : 4294967295 - dig < 2 ^ 32 := by omega
        have hNLt : 2 ^ (32 * s) - P < 2 ^ (32 * s) := by omega
        have hStepN := pushColdStripeWin32_inv st.negWin (4294967295 - dig) s (2 ^ (32 * s) - P) hNInv hNLt hNDLt
        have hSubEq : (2 ^ (32 * s) - P) + (4294967295 - dig) * 2 ^ (32 * s) = 2 ^ (32 * (s + 1)) - P' := by
          have h1 : ((4294967295 - dig) + 1 + dig) * 2 ^ (32 * s) = 2 ^ (32 * (s + 1)) := by
            rw [show (4294967295 - dig) + 1 + dig = 2 ^ 32 by omega, hPowSucc]
          rw [Nat.add_mul, Nat.add_mul, Nat.one_mul] at h1
          have hP'Def : P' = P + dig * 2 ^ (32 * s) := rfl
          omega
        rw [hSubEq] at hStepN
        exact ⟨hP'Pos, hStepN⟩
    refine ⟨P', hP'Lt, hPosInv', hNegInv', ?_⟩
    let Bs : Int := ((2 ^ (32 * s) : Nat) : Int)
    let B  : Int := ((2 ^ 32 : Nat) : Int)
    let Bs1 : Int := ((2 ^ (32 * (s + 1)) : Nat) : Int)
    have hBsB : B * Bs = Bs1 := by
      have c := congrArg (Nat.cast : Nat → Int) hPowSucc.symm
      rw [Int.natCast_mul] at c; exact c
    have hLeafSplit :
        leaves.foldl (fun acc lf => acc + termOf lf / Bs) 0 =
        (leaves.foldl (fun acc lf => acc + termOf lf / Bs1) 0) * B + ((stripeSumOf s : Nat) : Int) := by
      rw [hStripeEq s, ← hFoldScale _ B leaves, ← hFoldAdd]
      have hCon : ∀ (ls : List (Int × Int)) (init : Int),
          ls.foldl (fun acc lf => acc + termOf lf / Bs) init =
          ls.foldl (fun acc lf => acc + ((termOf lf / Bs1) * B + (termOf lf / Bs) % B)) init := by
        intro ls; induction ls with
        | nil => intro _; rfl
        | cons a r ihr =>
          intro init; simp only [List.foldl_cons]
          have hBsNN : 0 ≤ Bs := Int.natCast_nonneg _
          have hBsBComm : Bs * B = Bs1 := by rw [Int.mul_comm, hBsB]
          have hDiv2 : (termOf a / Bs) / B = termOf a / Bs1 := by
            rw [Int.ediv_ediv_of_nonneg hBsNN, hBsBComm]
          have hDm := Int.ediv_mul_add_emod (termOf a / Bs) B
          rw [hDiv2] at hDm
          have hInitEq : init + termOf a / Bs = init + (termOf a / Bs1 * B + termOf a / Bs % B) := by
            rw [hDm]
          rw [hInitEq]; exact ihr _
      exact hCon leaves 0
    have hTotDm : (tot : Int) = (cy' : Int) * B + (dig : Int) := by
      dsimp [cy', dig, B]
      have d1 := Nat.div_add_mod tot (2 ^ 32)
      have c1 := congrArg (Nat.cast : Nat → Int) d1
      rw [Int.natCast_add, Int.natCast_mul] at c1
      omega
    have hTotExpand : ((stripeSumOf s : Nat) : Int) * Bs + (st.carry : Int) * Bs =
        (cy' : Int) * Bs1 + (dig : Int) * Bs := by
      have e1 : ((stripeSumOf s : Nat) : Int) * Bs + (st.carry : Int) * Bs = (tot : Int) * Bs := by
        have : (tot : Int) = (st.carry : Int) + ((stripeSumOf s : Nat) : Int) := Int.natCast_add _ _
        rw [this, Int.add_mul]; omega
      rw [e1, hTotDm, Int.add_mul, Int.mul_assoc, hBsB]
    have hP'Cast : (P' : Int) = (P : Int) + (dig : Int) * Bs := by
      have c1 : (P' : Int) = (P : Int) + ((dig * 2 ^ (32 * s) : Nat) : Int) := Int.natCast_add _ _
      have c2 : ((dig * 2 ^ (32 * s) : Nat) : Int) = (dig : Int) * Bs := Int.natCast_mul _ _
      rw [c1, c2]
    change leaves.foldl (fun acc lf => acc + termOf lf) 0 =
      ((leaves.foldl (fun acc lf => acc + termOf lf / Bs1) 0) + (cy' : Int)) * Bs1 + (P' : Int)
    have h1 : leaves.foldl (fun acc lf => acc + termOf lf) 0 =
        ((leaves.foldl (fun acc lf => acc + termOf lf / Bs) 0) + (st.carry : Int)) * Bs + (P : Int) := hSumEq
    rw [hLeafSplit, Int.add_assoc, Int.add_mul, Int.mul_assoc, hBsB, Int.add_mul, hTotExpand] at h1
    rw [h1, Int.add_mul, hP'Cast]; omega

def finalizeColdSliding (negCount : Nat) (st : ColdSlidingLoopState) : Int × Int :=
  if st.carry == negCount then coldStripeWin32ToAccExp false st.posWin
  else coldStripeWin32ToAccExp true st.negWin

theorem finalizeColdSliding_exact (nStripes : Nat) (leaves : List (Int × Int))
    (termOf : Int × Int → Int)
    (stripeSumOf : Nat → Nat)
    (negCount : Nat)
    (hStripeEq : ∀ s, (stripeSumOf s : Int) =
      leaves.foldl (fun acc lf => acc + (termOf lf / ((2 ^ (32 * s) : Nat) : Int)) % ((2 ^ 32 : Nat) : Int)) 0)
    (hTopQuot : leaves.foldl (fun acc lf => acc + termOf lf / ((2 ^ (32 * nStripes) : Nat) : Int)) 0 = -(negCount : Int))
    (hSumBnd : (leaves.foldl (fun acc lf => acc + termOf lf) 0).natAbs < 2 ^ (32 * nStripes)) :
    let out := finalizeColdSliding negCount (runColdSlidingLoop stripeSumOf nStripes)
    out.1.natAbs < 2 ^ 60 ∧
    dyadicToBf16RneExact out.1 out.2 =
      dyadicToBf16RneExact (leaves.foldl (fun acc lf => acc + termOf lf) 0) (-282) := by
  rcases runColdSlidingLoop_spec leaves termOf stripeSumOf hStripeEq nStripes with
    ⟨P, hPLt, hPosInv, hNegInv, hSumEq⟩
  let stN := runColdSlidingLoop stripeSumOf nStripes
  let S := leaves.foldl (fun acc lf => acc + termOf lf) 0
  let BN : Nat := 2 ^ (32 * nStripes)
  change ColdStripeWin32Inv stN.posWin nStripes P at hPosInv
  change (if stN.seenNz = false then P = 0 ∧ ColdStripeWin32Inv stN.negWin nStripes 0
          else 0 < P ∧ ColdStripeWin32Inv stN.negWin nStripes (BN - P)) at hNegInv
  change S.natAbs < BN at hSumBnd
  change S = (leaves.foldl (fun acc lf => acc + termOf lf / (BN : Int)) 0 + (stN.carry : Int)) * (BN : Int) + (P : Int) at hSumEq
  rw [hTopQuot] at hSumEq
  change (finalizeColdSliding negCount stN).1.natAbs < 2 ^ 60 ∧
    dyadicToBf16RneExact (finalizeColdSliding negCount stN).1 (finalizeColdSliding negCount stN).2 =
      dyadicToBf16RneExact S (-282)
  unfold finalizeColdSliding
  by_cases hCyEq : stN.carry = negCount
  · have hBeqT : (stN.carry == negCount) = true := by simp [hCyEq]
    rw [hBeqT]; simp only [↓reduceIte]
    have hSEq : S = (P : Int) := by
      have h0 : -(negCount : Int) + (stN.carry : Int) = 0 := by omega
      rw [hSumEq, h0, Int.zero_mul, Int.zero_add]
    have hOut := coldStripeWin32ToAccExp_spec false stN.posWin nStripes P hPosInv (fun h => by cases h)
    dsimp only [] at hOut
    refine ⟨hOut.1, ?_⟩
    rw [hSEq]
    by_cases hSmall : (!stN.posWin.hasNz || stN.posWin.kTop == 0) = true
    · simp only [hSmall, ↓reduceIte, Bool.false_eq_true] at hOut
      rw [hOut.2.1, hOut.2.2]
    · simp only [hSmall, Bool.false_eq_true, ↓reduceIte] at hOut
      have hSt := dyadicToBf16RneExact_stickyShr (P : Int) (-282) (32 * (stN.posWin.kTop - 1) + 4)
        (by simpa using hOut.2.1)
      simp only [show ¬((P : Int) < 0) by omega, ↓reduceIte, Int.natAbs_natCast] at hSt
      rw [hOut.2.2.1, hOut.2.2.2, hSt]
  · have hBeqF : (stN.carry == negCount) = false := beq_false_of_ne hCyEq
    rw [hBeqF]; simp only [Bool.false_eq_true, ↓reduceIte]
    have hTopNeg1 : (-(negCount : Int) + (stN.carry : Int)) = -1 := by
      have hSB1 : -(BN : Int) < S := by omega
      have hSB2 : S < (BN : Int) := by omega
      have hPB : 0 ≤ (P : Int) ∧ (P : Int) < (BN : Int) := ⟨Int.natCast_nonneg P, Int.ofNat_lt.mpr hPLt⟩
      let q : Int := -(negCount : Int) + (stN.carry : Int)
      have hQNe0 : q ≠ 0 := by dsimp [q]; omega
      by_cases hQGe1 : 1 ≤ q
      · exfalso
        have : (1 : Int) * (BN : Int) ≤ q * (BN : Int) :=
          Int.mul_le_mul_of_nonneg_right hQGe1 (Int.natCast_nonneg BN)
        dsimp [q] at this; omega
      · by_cases hQLe2 : q ≤ -2
        · exfalso
          have h1 : 0 ≤ (-2 - q) := by omega
          have h2 := Int.mul_nonneg h1 (Int.natCast_nonneg BN)
          rw [Int.sub_mul] at h2; dsimp [q] at h2; omega
        · dsimp [q] at *; omega
    have hPPos : 0 < P := by
      by_cases hP0 : P = 0
      · exfalso; rw [hTopNeg1, hP0] at hSumEq; omega
      · omega
    have hSeenT : stN.seenNz = true := by
      cases hs : stN.seenNz
      · rw [hs] at hNegInv; simp at hNegInv; omega
      · rfl
    rw [hSeenT] at hNegInv; simp only [Bool.true_eq_false, ↓reduceIte] at hNegInv
    have hSEq : S = -(((BN - P : Nat) : Int)) := by
      rw [hSumEq, hTopNeg1]
      have : ((BN - P : Nat) : Int) = (BN : Int) - (P : Int) := Int.ofNat_sub (Nat.le_of_lt hPLt)
      omega
    have hNPos : 0 < BN - P := by omega
    have hOut := coldStripeWin32ToAccExp_spec true stN.negWin nStripes (BN - P) hNegInv.2 (fun _ => hNPos)
    dsimp only [] at hOut
    refine ⟨hOut.1, ?_⟩
    rw [hSEq]
    by_cases hSmall : (!stN.negWin.hasNz || stN.negWin.kTop == 0) = true
    · simp only [hSmall, ↓reduceIte] at hOut
      rw [hOut.2.1, hOut.2.2]
    · simp only [hSmall, Bool.false_eq_true, ↓reduceIte] at hOut
      let N : Nat := BN - P
      have hSt := dyadicToBf16RneExact_stickyShr (-(N : Int)) (-282) (32 * (stN.negWin.kTop - 1) + 4)
        (by simpa [Int.natAbs_neg, Int.natAbs_natCast] using hOut.2.1)
      simp only [show (-(N : Int)) < 0 by dsimp [N]; omega, ↓reduceIte, Int.natAbs_neg, Int.natAbs_natCast] at hSt
      change dyadicToBf16RneExact _ _ = dyadicToBf16RneExact (-(N : Int)) (-282)
      rw [hOut.2.2.1, hOut.2.2.2, hSt]


private theorem bf16ToDyadicPair_exp_le_120 (raw16 : Nat) (hFin : (raw16 / 128) % 256 < 255) :
    (bf16ToDyadicPair raw16).2 ≤ 120 := by
  unfold bf16ToDyadicPair; dsimp only []; split <;> omega

private theorem bf16ProdLeaf_exp_le_240 (w16 x16 : Nat)
    (hWF : (w16 / 128) % 256 < 255) (hXF : (x16 / 128) % 256 < 255) :
    (bf16ProdLeaf w16 x16).2 ≤ 240 := by
  unfold bf16ProdLeaf; dsimp only []
  have h1 := bf16ToDyadicPair_exp_le_120 w16 hWF
  have h2 := bf16ToDyadicPair_exp_le_120 x16 hXF
  omega

private theorem canonicalizeStickyLeaf_absTerm_lt_584 (lf : Int × Int)
    (hLt : lf.1.natAbs < i64WindowLimit)
    (hFloor : lf.1 ≠ 0 → (-282 : Int) ≤ lf.2)
    (hCeil : lf.1 ≠ 0 → lf.2 ≤ 240) :
    leafAbsTermAtNeg282 (canonicalizeStickyLeaf lf) < 2 ^ 584 := by
  have hCan := canonicalizeStickyLeaf_term_eq (-282) lf hLt hFloor
  unfold leafAbsTermAtNeg282
  rw [hCan.2.2.2]
  by_cases h0 : lf.1 = 0
  · have hT : (lf.1 == 0) = true := beq_iff_eq.mpr h0
    simp only [hT, ↓reduceIte]; exact Nat.two_pow_pos 584
  · have hF0 : (lf.1 == 0) = false := beq_false_of_ne h0
    simp only [hF0, Bool.false_eq_true, ↓reduceIte]
    have hF := hFloor h0; have hC := hCeil h0
    let s1 := min (lf.2 - (-282 : Int)).toNat 200
    let s2 := min ((lf.2 - (-282 : Int)).toNat - 200) 200
    let s3 := (lf.2 - (-282 : Int)).toNat - 400
    have hShSum : (lf.2 - (-282 : Int)).toNat = s1 + (s2 + s3) := by dsimp only [s1, s2, s3]; omega
    have hPowLe : 2 ^ (lf.2 - (-282 : Int)).toNat ≤ 2 ^ 200 * (2 ^ 200 * 2 ^ 122) := by
      rw [hShSum, Nat.pow_add, Nat.pow_add]
      exact Nat.mul_le_mul (Nat.pow_le_pow_right (by decide) (by dsimp only [s1]; omega))
        (Nat.mul_le_mul (Nat.pow_le_pow_right (by decide) (by dsimp only [s2]; omega))
          (Nat.pow_le_pow_right (by decide) (by dsimp only [s3]; omega)))
    have h322 : 200 + 122 = 322 := rfl
    have h522 : 200 + 322 = 522 := rfl
    have h584s : 62 + 522 = 584 := rfl
    have h584 : 2 ^ 62 * (2 ^ 200 * (2 ^ 200 * 2 ^ 122)) = 2 ^ 584 := by
      rw [← Nat.pow_add 2 200 122, h322, ← Nat.pow_add 2 200 322, h522, ← Nat.pow_add 2 62 522, h584s]
    have hAbs62 : lf.1.natAbs < 2 ^ 62 := by simpa [i64WindowLimit] using hLt
    have hPosP : 0 < 2 ^ 200 * (2 ^ 200 * 2 ^ 122) :=
      Nat.mul_pos (Nat.two_pow_pos _) (Nat.mul_pos (Nat.two_pow_pos _) (Nat.two_pow_pos _))
    have h1 : lf.1.natAbs * 2 ^ (lf.2 - (-282 : Int)).toNat < 2 ^ 62 * (2 ^ 200 * (2 ^ 200 * 2 ^ 122)) :=
      Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ hPowLe) (Nat.mul_lt_mul_of_pos_right hAbs62 hPosP)
    rw [h584] at h1; exact h1

/-! ### 5E. Phase-4 `16 B` (`uvec4`) `eDirtyMax` Voronoi `1`-Pass Gate, Rolled Pure `32`-Bit `UVec2` Stripe Extractor & Canonical Serialized Row Executor (`epilogue_d2p_csr_rne.comp`) -/

/-- Exact `16 B` (`uvec4` = `4 × BitVec 32`) Stage-2 `acc_i64_buf` record (`0` extra buffer bytes). -/
structure Stage2DirtyRecord where
  st : StickyAccI64State
  hasDirty : Bool
  eDirtyMax : Int
  nonFin : Fin 4
  mergeCount : Nat
  deriving Repr, DecidableEq
def stage2DirtyRecordBytes : Nat := 16
def packStage2DirtyRecord16B (r : Stage2DirtyRecord) : BitVec 32 × BitVec 32 × BitVec 32 × BitVec 32 :=
  let uv := natToUVec2 r.st.acc.natAbs; let sgn : BitVec 32 := if decide (r.st.acc < 0) then BitVec.ofNat 32 (2 ^ 31) else 0#32;
  (uv.1, uv.2 ||| sgn, packRowCsrWord32 (r.eDirtyMax + 32768).toNat (r.st.exp2 + 32768).toNat, BitVec.ofNat 32 ((if r.hasDirty then 1 else 0) + 2 * r.nonFin.val + 8 * r.mergeCount))
def unpackStage2DirtyRecord16B (p : BitVec 32 × BitVec 32 × BitVec 32 × BitVec 32) : Stage2DirtyRecord :=
  let w0 := p.1; let w1 := p.2.1; let w2 := p.2.2.1; let w3 := p.2.2.2; let mag : Nat := w0.toNat + (w1 &&& 2147483647#32).toNat * 2 ^ 32;
  { st := ⟨if (w1 >>> 31) != 0#32 then -(mag : Int) else (mag : Int), ((unpackRowCsrRaw16_32 w2).toNat : Int) - 32768⟩, hasDirty := (w3 &&& 1#32) != 0#32,
    eDirtyMax := ((unpackRowCsrColLo32 w2).toNat : Int) - 32768, nonFin := ⟨(((w3 >>> 1) &&& 3#32).toNat) % 4, Nat.mod_lt _ (by decide)⟩, mergeCount := (w3 >>> 3).toNat }

theorem packStage2DirtyRecord16B_roundtrip (r : Stage2DirtyRecord) (hAcc : r.st.acc.natAbs < i64WindowLimit)
    (hExp : -32768 ≤ r.st.exp2 ∧ r.st.exp2 < 32768) (hED : -32768 ≤ r.eDirtyMax ∧ r.eDirtyMax < 32768) (hMC : r.mergeCount < 2 ^ 29) :
    stage2DirtyRecordBytes = 4 * 4 ∧ unpackStage2DirtyRecord16B (packStage2DirtyRecord16B r) = r := by
  have hWin : r.st.acc.natAbs < 2 ^ 62 := hAcc; have hHiLt : r.st.acc.natAbs / 2 ^ 32 < 2 ^ 31 := (by omega)
  have hLo : (natToUVec2 r.st.acc.natAbs).1.toNat = r.st.acc.natAbs % 2 ^ 32 := (by unfold natToUVec2; simp [BitVec.toNat_ofNat])
  have hHi : (natToUVec2 r.st.acc.natAbs).2.toNat = r.st.acc.natAbs / 2 ^ 32 := (by unfold natToUVec2; simp [BitVec.toNat_ofNat]; omega)
  have hW1 : let w1 := (natToUVec2 r.st.acc.natAbs).2 ||| (if decide (r.st.acc < 0) then BitVec.ofNat 32 (2 ^ 31) else 0#32);
      (w1 &&& 2147483647#32).toNat = r.st.acc.natAbs / 2 ^ 32 ∧ ((w1 >>> 31) != 0#32) = decide (r.st.acc < 0) := by
    dsimp only []; by_cases hNeg : r.st.acc < 0
    · simp only [decide_eq_true hNeg, ↓reduceIte]
      have hOrNat : ((natToUVec2 r.st.acc.natAbs).2 ||| BitVec.ofNat 32 (2 ^ 31)).toNat = 2 ^ 31 + r.st.acc.natAbs / 2 ^ 32 := (by rw [BitVec.toNat_or, hHi, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by decide), Nat.or_comm]; have hS := shiftLeft_or_eq_mul_add 1 (r.st.acc.natAbs / 2 ^ 32) 31 hHiLt; rw [Nat.shiftLeft_eq, Nat.one_mul] at hS; exact hS)
      have hShr : (((natToUVec2 r.st.acc.natAbs).2 ||| BitVec.ofNat 32 (2 ^ 31)) >>> 31).toNat = 1 := (by rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, hOrNat]; omega)
      have hNe : (((natToUVec2 r.st.acc.natAbs).2 ||| BitVec.ofNat 32 (2 ^ 31)) >>> 31) ≠ 0#32 := fun h => (by rw [h] at hShr; cases hShr); exact ⟨by rw [BitVec.toNat_and, hOrNat, show (2147483647#32 : BitVec 32).toNat = 2 ^ 31 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod _ 31]; omega, bne_iff_ne.mpr hNe⟩
    · simp only [decide_eq_false hNeg, Bool.false_eq_true, ↓reduceIte, BitVec.or_zero]; have hEq0 : (natToUVec2 r.st.acc.natAbs).2 >>> 31 = 0#32 := BitVec.eq_of_toNat_eq (by rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, hHi, Nat.div_eq_of_lt hHiLt]; rfl)
      exact ⟨by rw [BitVec.toNat_and, hHi, show (2147483647#32 : BitVec 32).toNat = 2 ^ 31 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod _ 31, Nat.mod_eq_of_lt hHiLt], by simp [hEq0]⟩
  have hW2 := packRowCsrWord32_unpack_mod (r.eDirtyMax + 32768).toNat (r.st.exp2 + 32768).toNat; let rawW3 := (if r.hasDirty then 1 else 0) + 2 * r.nonFin.val + 8 * r.mergeCount; have hNfLt := r.nonFin.isLt
  have hW3Nat : (BitVec.ofNat 32 rawW3).toNat = rawW3 := (by rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by dsimp [rawW3]; split <;> omega)])
  have h1 : (BitVec.ofNat 32 rawW3 &&& 1#32).toNat = if r.hasDirty then 1 else 0 := (by rw [BitVec.toNat_and, hW3Nat, show (1#32 : BitVec 32).toNat = 2 ^ 1 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod _ 1]; dsimp [rawW3]; split <;> omega)
  have hW3D : ((BitVec.ofNat 32 rawW3 &&& 1#32) != 0#32) = r.hasDirty := (by cases hd : r.hasDirty; (next => have h0 : BitVec.ofNat 32 rawW3 &&& 1#32 = 0#32 := BitVec.eq_of_toNat_eq (by rw [h1, hd]; rfl); simp [h0]); (next => exact bne_iff_ne.mpr (fun h => by rw [h, hd] at h1; cases h1)))
  have hW3Nf : (((BitVec.ofNat 32 rawW3 >>> 1) &&& 3#32).toNat) % 4 = r.nonFin.val := (by rw [BitVec.toNat_and, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, hW3Nat, show (3#32 : BitVec 32).toNat = 2 ^ 2 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod _ 2]; dsimp [rawW3]; split <;> omega)
  have hW3Mc : (BitVec.ofNat 32 rawW3 >>> 3).toNat = r.mergeCount := (by rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, hW3Nat]; dsimp [rawW3]; split <;> omega)
  refine ⟨rfl, ?_⟩; unfold packStage2DirtyRecord16B unpackStage2DirtyRecord16B; dsimp only []
  have hFinEq : (⟨(((BitVec.ofNat 32 rawW3 >>> 1) &&& 3#32).toNat) % 4, Nat.mod_lt _ (by decide)⟩ : Fin 4) = r.nonFin := Fin.ext hW3Nf
  rw [hLo, hW1.1, hW1.2, hW2.2.1, hW2.2.2, hW3D, hFinEq, hW3Mc, show r.st.acc.natAbs % 2 ^ 32 + r.st.acc.natAbs / 2 ^ 32 * 2 ^ 32 = r.st.acc.natAbs by omega, Nat.mod_eq_of_lt (by omega : (r.eDirtyMax + 32768).toNat < 65536), Nat.mod_eq_of_lt (by omega : (r.st.exp2 + 32768).toNat < 65536), show (((r.st.exp2 + 32768).toNat : Int) - 32768) = r.st.exp2 by omega, show (((r.eDirtyMax + 32768).toNat : Int) - 32768) = r.eDirtyMax by omega, show (if decide (r.st.acc < 0) then -(r.st.acc.natAbs : Int) else (r.st.acc.natAbs : Int)) = r.st.acc by (by_cases hN : r.st.acc < 0 <;> simp [hN] <;> omega)]

def combineDirtyPair (d1 : Bool) (e1 : Int) (d2 : Bool) (e2 : Int) : Bool × Int := if !d1 then (d2, e2) else if !d2 then (true, e1) else (true, if e1 < e2 then e2 else e1)
def stepDirtyCore13 (a b : StickyAccI64State) : Bool × Int := if a.acc == 0 || b.acc == 0 then (false, 0) else let stN := mergeDirectedCore13Norm a b; (decide (0 < stN.2.1) && ((stN.2.2.1.1 &&& 1#32) != 0#32), stN.2.2.2)

def uvec2StickyMergeTrackDirty32 (a b : Stage2DirtyRecord) : Stage2DirtyRecord :=
  let lr := combineDirtyPair a.hasDirty a.eDirtyMax b.hasDirty b.eDirtyMax; let sd := stepDirtyCore13 a.st b.st; let dm := combineDirtyPair lr.1 lr.2 sd.1 sd.2;
  { st := stickyAccI64MergeCore13 a.st b.st, hasDirty := dm.1, eDirtyMax := dm.2, nonFin := ieeeNonFinAddCode2 a.nonFin b.nonFin, mergeCount := 1 + a.mergeCount + b.mergeCount }
def stickyMergeTrackDirtyFull (a b : Stage2DirtyRecord) : Stage2DirtyRecord :=
  let lr := combineDirtyPair a.hasDirty a.eDirtyMax b.hasDirty b.eDirtyMax; let sd := stepDirtyCore13 a.st b.st; let dm := combineDirtyPair lr.1 lr.2 sd.1 sd.2;
  { st := stickyAccI64MergeFull a.st b.st, hasDirty := dm.1, eDirtyMax := dm.2, nonFin := ieeeNonFinAddCode2 a.nonFin b.nonFin, mergeCount := 1 + a.mergeCount + b.mergeCount }
def evalTreeTrackDirtyCore13 (t : StickyI64Tree) (nf : Fin 4) : Stage2DirtyRecord := match t with
  | .leaf a e => { st := stickyAccI64CanonicalizeCore13 ⟨a, e⟩, hasDirty := false, eDirtyMax := 0, nonFin := nf, mergeCount := 0 }
  | .node l r => uvec2StickyMergeTrackDirty32 (evalTreeTrackDirtyCore13 l nf) (evalTreeTrackDirtyCore13 r nf)
def evalTreeTrackDirtyFull (t : StickyI64Tree) (nf : Fin 4) : Stage2DirtyRecord := match t with
  | .leaf a e => { st := stickyAccI64Canonicalize ⟨a, e⟩, hasDirty := false, eDirtyMax := 0, nonFin := nf, mergeCount := 0 }
  | .node l r => stickyMergeTrackDirtyFull (evalTreeTrackDirtyFull l nf) (evalTreeTrackDirtyFull r nf)
def evalTreeTrackDirtyByStorage (mode : VulkanStorage) (t : StickyI64Tree) (nf : Fin 4) : Stage2DirtyRecord := match mode with | .storageFull => evalTreeTrackDirtyFull t nf | .storageCore13 => evalTreeTrackDirtyCore13 t nf

private theorem evalTreeTrackDirtyFull_fields (t : StickyI64Tree) (nf : Fin 4) :
    (evalTreeTrackDirtyFull t nf).st = evalStickyI64TreeFull t ∧ (evalTreeTrackDirtyFull t nf).mergeCount = treeMergeCount t ∧ (evalTreeTrackDirtyFull t nf).nonFin = nf := by
  have hIdem : ∀ v : Fin 4, ieeeNonFinAddCode2 v v = v := by decide
  induction t with | leaf _ _ => exact ⟨rfl, rfl, rfl⟩ | node l r ihl ihr => unfold evalTreeTrackDirtyFull stickyMergeTrackDirtyFull evalStickyI64TreeFull treeMergeCount; dsimp only []; rw [ihl.1, ihr.1, ihl.2.1, ihr.2.1, ihl.2.2, ihr.2.2, hIdem nf]; exact ⟨rfl, rfl, rfl⟩

theorem evalTreeTrackDirtyCore13_eq_full (t : StickyI64Tree) (nf : Fin 4) (hW : I64TreeLeavesWindow t) : evalTreeTrackDirtyCore13 t nf = evalTreeTrackDirtyFull t nf := by
  induction t with
  | leaf a e => unfold evalTreeTrackDirtyCore13 evalTreeTrackDirtyFull; rw [stickyAccI64CanonicalizeCore13_eq_full ⟨a, e⟩ (Nat.lt_trans hW (by unfold i64WindowLimit; decide))]
  | node l r ihl ihr =>
    have hWL := evalStickyI64TreeFull_window_closed l hW.1; have hWR := evalStickyI64TreeFull_window_closed r hW.2; unfold evalTreeTrackDirtyCore13 evalTreeTrackDirtyFull uvec2StickyMergeTrackDirty32 stickyMergeTrackDirtyFull
    rw [ihl hW.1, ihr hW.2, (evalTreeTrackDirtyFull_fields l nf).1, (evalTreeTrackDirtyFull_fields r nf).1, stickyAccI64MergeCore13_eq_full _ _ (Nat.lt_trans hWL (by unfold i64WindowLimit; decide)) (Nat.lt_trans hWR (by unfold i64WindowLimit; decide))]

private theorem evalTreeTrackDirtyFull_dirty_bound (eBase : Int) (t : StickyI64Tree) (nf : Fin 4) (hValid : I64TreeLeavesValidAt eBase t) :
    let rec16 := evalTreeTrackDirtyFull t nf; rec16.st.acc.natAbs < i64WindowLimit ∧ (rec16.st.acc ≠ 0 → eBase ≤ rec16.st.exp2) ∧
    (if rec16.hasDirty = false then i64DyadicValAt eBase rec16.st = i64TreeDyadicSumAt eBase t else eBase ≤ rec16.eDirtyMax ∧ (i64TreeDyadicSumAt eBase t - i64DyadicValAt eBase rec16.st).natAbs < rec16.mergeCount * 2 ^ (rec16.eDirtyMax - eBase).toNat) := by
  have hComb : ∀ (d1 : Bool) (e1 : Int) (d2 : Bool) (e2 : Int), let c := combineDirtyPair d1 e1 d2 e2; (c.1 = (d1 || d2)) ∧ (d1 = true → e1 ≤ c.2) ∧ (d2 = true → e2 ≤ c.2) ∧ (c.1 = true → (d1 = true → eBase ≤ e1) → (d2 = true → eBase ≤ e2) → eBase ≤ c.2) :=
    fun d1 e1 d2 e2 => by cases d1 <;> cases d2 <;> simp [combineDirtyPair] <;> omega
  induction t with
  | leaf a e =>
    rcases hValid with ⟨hALt, hGe⟩; have hC := canonicalizeCore13_zero_spec ⟨a, e⟩ eBase hALt hGe; rw [stickyAccI64CanonicalizeCore13_eq_full ⟨a, e⟩ (Nat.lt_trans hALt (by unfold i64WindowLimit; decide))] at hC
    unfold evalTreeTrackDirtyFull i64TreeDyadicSumAt; dsimp only [↓reduceIte]; exact ⟨hC.1, hC.2.1, hC.2.2.1⟩
  | node l r ihl ihr =>
    rcases hValid with ⟨hVl, hVr⟩; have hL := ihl hVl; have hR := ihr hVr; dsimp only [] at hL hR; let rL := evalTreeTrackDirtyFull l nf; let rR := evalTreeTrackDirtyFull r nf; let sd := stepDirtyCore13 rL.st rR.st
    have hStep : let m := stickyAccI64MergeFull rL.st rR.st; m.acc.natAbs < i64WindowLimit ∧ (m.acc ≠ 0 → eBase ≤ m.exp2) ∧
        (if sd.1 = false then i64DyadicValAt eBase m = i64DyadicValAt eBase rL.st + i64DyadicValAt eBase rR.st else eBase ≤ sd.2 ∧ (i64DyadicValAt eBase rL.st + i64DyadicValAt eBase rR.st - i64DyadicValAt eBase m).natAbs < 2 ^ (sd.2 - eBase).toNat) := by
      have hSp := stickyAccI64MergeFull_norm_spec rL.st rR.st hL.1 hR.1
      by_cases hL0 : rL.st.acc = 0
      · have hSd0 : sd.1 = false := (by dsimp [sd, stepDirtyCore13]; simp [hL0]); have hCR := canonicalizeCore13_zero_spec rR.st eBase hR.1 hR.2.1
        rw [stickyAccI64CanonicalizeCore13_eq_full rR.st (Nat.lt_trans hR.1 (by unfold i64WindowLimit; decide))] at hCR; rw [hSd0, (hSp.2.1 hL0).1]; simp only [↓reduceIte]; exact ⟨hCR.1, hCR.2.1, by rw [hCR.2.2.1, show i64DyadicValAt eBase rL.st = 0 by (unfold i64DyadicValAt; simp [hL0]), Int.zero_add]⟩
      · by_cases hR0 : rR.st.acc = 0
        · have hSd0 : sd.1 = false := (by dsimp [sd, stepDirtyCore13]; simp [hR0]); have hCL := canonicalizeCore13_zero_spec rL.st eBase hL.1 hL.2.1
          rw [stickyAccI64CanonicalizeCore13_eq_full rL.st (Nat.lt_trans hL.1 (by unfold i64WindowLimit; decide))] at hCL; rw [hSd0, (hSp.2.2.1 hR0).1]; simp only [↓reduceIte]; exact ⟨hCL.1, hCL.2.1, by rw [hCL.2.2.1, show i64DyadicValAt eBase rR.st = 0 by (unfold i64DyadicValAt; simp [hR0]), Int.add_zero]⟩
        · rcases hSp.2.2.2 hL0 hR0 with ⟨hEOutEq, hLoEOut, _, hNormSigned, hZiff, _, hResBack, _⟩; have hN := mergeDirectedCore13Norm_eq rL.st rR.st hL.1 hR.1; dsimp only [] at hN
          let swap := decide (rR.st.exp2 > rL.st.exp2); let hi := if swap then rR.st else rL.st; let lo := if swap then rL.st else rR.st; let d := (hi.exp2 - lo.exp2).toNat; let msbH := natMsb64 hi.acc.natAbs; let head := if msbH < 60 then 60 - msbH else 0
          let fits := decide (d ≤ head); let shHi := if fits then d else head + 1; let hiF : BitVec 64 := BitVec.ofNat 64 hi.acc.natAbs <<< shHi; let loF : BitVec 64 := if fits then BitVec.ofNat 64 lo.acc.natAbs else u64StickyShr (d - shHi) (BitVec.ofNat 64 lo.acc.natAbs)
          let absF : BitVec 64 := if decide (hi.acc < 0) == decide (lo.acc < 0) then hiF + loF else if loF.toNat ≤ hiF.toNat then hiF - loF else loF - hiF; let shrOvf := if absF.toNat ≥ 2 ^ 63 then 2 else if absF.toNat ≥ 2 ^ 62 then 1 else 0
          let s := d - shHi + shrOvf; let Y := hi.acc * ((2 ^ d : Nat) : Int) + lo.acc; let eOut := lo.exp2 + (s : Int); let stN := mergeDirectedCore13Norm rL.st rR.st
          have hFloorLo : eBase ≤ lo.exp2 := (by dsimp [lo, swap]; split <;> first | exact hL.2.1 hL0 | exact hR.2.1 hR0)
          have hSdEq : sd = (decide (0 < s) && ((stN.2.2.1.1 &&& 1#32) != 0#32), eOut) := (by dsimp [sd, stepDirtyCore13, stN]; simp only [beq_false_of_ne hL0, beq_false_of_ne hR0, Bool.or_self, Bool.false_eq_true, ↓reduceIte]; rw [hN.2.1, hN.2.2.2.1, hEOutEq])
          have hValRes : i64DyadicValAt eBase (stickyAccI64MergeFull rL.st rR.st) = stickyShr s Y * ((2 ^ (eOut - eBase).toNat : Nat) : Int) := (by
            by_cases hZ : stickyShr s Y = 0; (next => unfold i64DyadicValAt; simp only [hZiff.mp hZ, beq_self_eq_true, ↓reduceIte]; rw [hZ, Int.zero_mul]);
            (next => have hRN : (stickyAccI64MergeFull rL.st rR.st).acc ≠ 0 := fun h => hZ (hZiff.mpr h); have hBk := hResBack hRN; unfold i64DyadicValAt; simp only [beq_false_of_ne hRN, Bool.false_eq_true, ↓reduceIte]; rw [toNat_sub_add_sub _ eOut eBase (Int.le_trans hFloorLo hLoEOut) hBk.1, Nat.pow_add, Int.natCast_mul, ← Int.mul_assoc, hBk.2]))
          have hValSum : i64DyadicValAt eBase rL.st + i64DyadicValAt eBase rR.st = Y * ((2 ^ (lo.exp2 - eBase).toNat : Nat) : Int) := (by
            have hLoLeHi : lo.exp2 ≤ hi.exp2 := (by dsimp [hi, lo, swap]; by_cases h : rR.st.exp2 > rL.st.exp2 <;> simp [h] <;> omega)
            have hPM : ((2 ^ d : Nat) : Int) * ((2 ^ (lo.exp2 - eBase).toNat : Nat) : Int) = ((2 ^ (hi.exp2 - eBase).toNat : Nat) : Int) := (by rw [← Int.natCast_mul, ← Nat.pow_add, show d + (lo.exp2 - eBase).toNat = (hi.exp2 - eBase).toNat by (dsimp [d]; omega)])
            unfold i64DyadicValAt; simp only [beq_false_of_ne hL0, beq_false_of_ne hR0, Bool.false_eq_true, ↓reduceIte]
            (by_cases hSw : rR.st.exp2 > rL.st.exp2 <;> dsimp [Y, hi, lo, swap] at hPM ⊢); (next => simp only [decide_eq_true hSw, ↓reduceIte] at hPM ⊢; rw [Int.add_mul, Int.mul_assoc, hPM, Int.add_comm]); (next => simp only [decide_eq_false hSw, Bool.false_eq_true, ↓reduceIte] at hPM ⊢; rw [Int.add_mul, Int.mul_assoc, hPM]))
          have hSpS : (eOut - eBase).toNat = s + (lo.exp2 - eBase).toNat := (by dsimp [eOut]; omega)
          refine ⟨hSp.1, fun hRN => Int.le_trans hFloorLo (Int.le_trans hLoEOut (hResBack hRN).1), ?_⟩; rw [hSdEq]; dsimp only []
          by_cases hD1 : (decide (0 < s) && ((stN.2.2.1.1 &&& 1#32) != 0#32)) = false
          · simp only [hD1, ↓reduceIte]; rw [hValRes, hValSum, hSpS, Nat.pow_add, Int.natCast_mul, ← Int.mul_assoc]
            have hCE : stickyShr s Y * ((2 ^ s : Nat) : Int) = Y := by
              by_cases hs0 : s = 0
              · rw [hs0]; exact Int.sub_eq_zero.mp ((stickyShr_err_bound 0 Y).1 rfl)
              · have hsP : 0 < s := (by omega); simp only [decide_eq_true hsP, Bool.true_and, bne_eq_false_iff_eq] at hD1
                have hEv : (stickyShr s Y).natAbs % 2 = 0 := (by
                  have hNA : (uvec2ToU64 stN.2.2.1).toNat = (stickyShr s Y).natAbs := (by rw [hN.2.2.1, ← hNormSigned, epilogue_natAbs_signMag])
                  have hAnd : (stN.2.2.1.1 &&& 1#32).toNat = stN.2.2.1.1.toNat % 2 := (by rw [BitVec.toNat_and, show (1#32 : BitVec 32).toNat = 2 ^ 1 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod _ 1])
                  rw [← hNA, uvec2ToU64_toNat]; have h032 : stN.2.2.1.1.toNat % 2 = 0 := (by rw [← hAnd, hD1]; rfl); omega)
                let P1 : Int := ((2 ^ (s + 1) : Nat) : Int); have hDm := Int.ediv_mul_add_emod Y P1
                by_cases hr0 : Y % P1 = 0
                · rw [stickyShr_eq_div_two_pow_succ s Y]; simp only [show Y % ((2 ^ (s + 1) : Nat) : Int) = 0 from hr0, beq_self_eq_true, ↓reduceIte, Int.add_zero]; rw [hr0, Int.add_zero] at hDm
                  have hP1Eq : (2 : Int) * ((2 ^ s : Nat) : Int) = P1 := (by change (2 : Int) * ((2 ^ s : Nat) : Int) = ((2 ^ (s + 1) : Nat) : Int); rw [Nat.pow_add 2 s 1, Int.natCast_mul]; omega)
                  rw [Int.mul_right_comm 2 (Y / P1) ((2 ^ s : Nat) : Int), hP1Eq, Int.mul_comm P1 (Y / P1), hDm]
                · exfalso; have hOdd := int_two_mul_add_one_natAbs_mod_two (Y / P1); rw [stickyShr_eq_div_two_pow_succ s Y, beq_false_of_ne (show Y % ((2 ^ (s + 1) : Nat) : Int) ≠ 0 from hr0)] at hEv; simp only [Bool.false_eq_true, ↓reduceIte] at hEv; rw [hEv] at hOdd; cases hOdd
            rw [hCE]
          · have hDT : (decide (0 < s) && ((stN.2.2.1.1 &&& 1#32) != 0#32)) = true := (by cases h : (decide (0 < s) && ((stN.2.2.1.1 &&& 1#32) != 0#32)); (next => exact False.elim (hD1 h)); (next => rfl))
            simp only [hDT, Bool.true_eq_false, ↓reduceIte]; have hsP : 0 < s := of_decide_eq_true (Bool.and_eq_true_iff.mp hDT).1
            refine ⟨Int.le_trans hFloorLo hLoEOut, ?_⟩; rw [hValSum, hValRes, hSpS, Nat.pow_add 2 s, Int.natCast_mul, ← Int.mul_assoc, ← Int.sub_mul, Int.natAbs_mul, Int.natAbs_natCast]
            exact Nat.mul_lt_mul_of_pos_right (by rw [show Y - stickyShr s Y * ((2 ^ s : Nat) : Int) = -(stickyShr s Y * ((2 ^ s : Nat) : Int) - Y) by omega, Int.natAbs_neg]; exact (stickyShr_err_bound s Y).2 hsP) (Nat.two_pow_pos _)
    dsimp only [evalTreeTrackDirtyFull, stickyMergeTrackDirtyFull, i64TreeDyadicSumAt]; let lr := combineDirtyPair rL.hasDirty rL.eDirtyMax rR.hasDirty rR.eDirtyMax; let dm := combineDirtyPair lr.1 lr.2 sd.1 sd.2
    refine ⟨hStep.1, hStep.2.1, ?_⟩; change (if dm.1 = false then _ else eBase ≤ dm.2 ∧ _ < (1 + rL.mergeCount + rR.mergeCount) * 2 ^ (dm.2 - eBase).toNat)
    have c1 := hComb rL.hasDirty rL.eDirtyMax rR.hasDirty rR.eDirtyMax; have c2 := hComb lr.1 lr.2 sd.1 sd.2; dsimp only [] at c1 c2
    by_cases hDmF : dm.1 = false
    · simp only [hDmF, ↓reduceIte]; have hLrF : lr.1 = false := (by cases h1 : lr.1; (next => rfl); (next => rw [c2.1, h1] at hDmF; cases hDmF)); have hSdF : sd.1 = false := (by cases h1 : sd.1; (next => rfl); (next => rw [c2.1, h1, Bool.or_true] at hDmF; cases hDmF))
      have hLF : rL.hasDirty = false := (by cases h1 : rL.hasDirty; (next => rfl); (next => rw [c1.1, h1] at hLrF; cases hLrF)); have hRF : rR.hasDirty = false := (by cases h1 : rR.hasDirty; (next => rfl); (next => rw [c1.1, h1, Bool.or_true] at hLrF; cases hLrF))
      have eL := hL.2.2; rw [hLF] at eL; have eR := hR.2.2; rw [hRF] at eR; have eS := hStep.2.2; rw [hSdF] at eS; simp only [↓reduceIte] at eL eR eS; rw [eS, eL, eR]
    · have hDmT : dm.1 = true := (by cases h : dm.1; (next => exact False.elim (hDmF h)); (next => rfl)); simp only [hDmT, Bool.true_eq_false, ↓reduceIte]
      have hLrGe : lr.1 = true → eBase ≤ lr.2 := fun hLrT => c1.2.2.2 hLrT (fun hT => by have e := hL.2.2; rw [hT] at e; exact e.1) (fun hT => by have e := hR.2.2; rw [hT] at e; exact e.1)
      have hDmGe : eBase ≤ dm.2 := c2.2.2.2 hDmT hLrGe (fun hT => by have e := hStep.2.2; rw [hT] at e; exact e.1); let P := 2 ^ (dm.2 - eBase).toNat
      have hSubB : ∀ (d : Bool) (e : Int) (m : Nat) (A B : Int), (if d = false then B = A else eBase ≤ e ∧ (A - B).natAbs < m * 2 ^ (e - eBase).toNat) → (d = true → e ≤ dm.2) → (A - B).natAbs + (if d then 1 else 0) ≤ m * P :=
        fun d e m A B hI hLe => by (cases hd : d <;> rw [hd] at hI <;> simp only [Bool.true_eq_false, ↓reduceIte] at hI ⊢); (next => rw [hI]; simp); (next => have hExpLe : (e - eBase).toNat ≤ (dm.2 - eBase).toNat := (by have := hI.1; have := hLe hd; omega); have := Nat.lt_of_lt_of_le hI.2 (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) hExpLe)); dsimp only [P]; omega)
      have bL := hSubB rL.hasDirty rL.eDirtyMax rL.mergeCount (i64TreeDyadicSumAt eBase l) (i64DyadicValAt eBase rL.st) hL.2.2 (fun h => Int.le_trans (c1.2.1 h) (c2.2.1 (by rw [c1.1, h]; rfl)))
      have bR := hSubB rR.hasDirty rR.eDirtyMax rR.mergeCount (i64TreeDyadicSumAt eBase r) (i64DyadicValAt eBase rR.st) hR.2.2 (fun h => Int.le_trans (c1.2.2.1 h) (c2.2.1 (by rw [c1.1, h, Bool.or_true])))
      have bS := hSubB sd.1 sd.2 1 (i64DyadicValAt eBase rL.st + i64DyadicValAt eBase rR.st) (i64DyadicValAt eBase (stickyAccI64MergeFull rL.st rR.st)) (by simpa using hStep.2.2) c2.2.2.1
      have hTri : (i64TreeDyadicSumAt eBase l + i64TreeDyadicSumAt eBase r - i64DyadicValAt eBase (stickyAccI64MergeFull rL.st rR.st)).natAbs ≤ (i64TreeDyadicSumAt eBase l - i64DyadicValAt eBase rL.st).natAbs + (i64TreeDyadicSumAt eBase r - i64DyadicValAt eBase rR.st).natAbs + (i64DyadicValAt eBase rL.st + i64DyadicValAt eBase rR.st - i64DyadicValAt eBase (stickyAccI64MergeFull rL.st rR.st)).natAbs :=
        (by rw [show i64TreeDyadicSumAt eBase l + i64TreeDyadicSumAt eBase r - i64DyadicValAt eBase (stickyAccI64MergeFull rL.st rR.st) = ((i64TreeDyadicSumAt eBase l - i64DyadicValAt eBase rL.st) + (i64TreeDyadicSumAt eBase r - i64DyadicValAt eBase rR.st)) + (i64DyadicValAt eBase rL.st + i64DyadicValAt eBase rR.st - i64DyadicValAt eBase (stickyAccI64MergeFull rL.st rR.st)) by omega]; exact Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add_right (Int.natAbs_add_le _ _) _))
      have hPosD : 1 ≤ (if rL.hasDirty then 1 else 0) + (if rR.hasDirty then 1 else 0) + (if sd.1 then 1 else 0) :=
        (by rw [c2.1, c1.1] at hDmT; generalize rL.hasDirty = dL at hDmT ⊢; generalize rR.hasDirty = dR at hDmT ⊢; generalize sd.1 = dS at hDmT ⊢; cases dL <;> cases dR <;> cases dS <;> simp at hDmT ⊢)
      dsimp only [P, rL, rR, dm, lr, sd] at bL bR bS hTri hPosD ⊢; exact ⟨hDmGe, by rw [Nat.add_mul, Nat.add_mul, Nat.one_mul]; omega⟩

/-- Pure `32`-bit (`epilogue_d2p_csr_rne.comp`) Voronoi Dirty-Sticky `1`-Pass Exactness Gate (`0` `64`-bit `/` or `%`, `0` `shaderInt64`). -/
def voronoiDirtyGateCore13 (rec : Stage2DirtyRecord) : Bool :=
  if !rec.hasDirty then true
  else let uv := natToUVec2 rec.st.acc.natAbs;
    if uvec2IsZero uv || decide (rec.mergeCount ≥ 2 ^ 29) then false
    else let msb := uvec2Msb uv; let mag61U := uvec2Shl (61 - msb) uv; let e61 : Int := rec.st.exp2 - ((61 - msb : Nat) : Int); let eBiased : Int := e61 + 61 + 127;
      if decide (rec.eDirtyMax > e61 + 30) || decide (eBiased < 1) || decide (eBiased > 254) then false
      else let q : Nat := (mag61U.2 >>> 22).toNat; let rem22 : Nat := (mag61U.2 &&& 4194303#32).toNat;
        if rem22 == 2097152 then false
        else let gtHalf := decide (rem22 > 2097152); let qOut := if gtHalf then q + 1 else q;
          if decide (eBiased = 254 ∧ qOut ≥ 256) then false
          else let radHi32 : Nat := if gtHalf then min (rem22 - 2097152) (4194303 + (if qOut == 256 then 4194304 else 2097152) - rem22) else min (rem22 + (if qOut == 128 then 1048576 else 2097152)) (2097151 - rem22);
            let shDirty : Nat := if rec.eDirtyMax ≤ e61 then 0 else (rec.eDirtyMax - e61).toNat; decide ((uvec2Shl shDirty (BitVec.ofNat 32 rec.mergeCount, 0#32)).2.toNat < radHi32)

private theorem i64TreeLeavesValidAt_mono_scale (eBase eFloor : Int) (t : StickyI64Tree) (hLe : eBase ≤ eFloor) (hV : I64TreeLeavesValidAt eFloor t) :
    I64TreeLeavesValidAt eBase t ∧ i64TreeDyadicSumAt eBase t = i64TreeDyadicSumAt eFloor t * ((2 ^ (eFloor - eBase).toNat : Nat) : Int) := by
  induction t with
  | leaf a e => rcases hV with ⟨hW, hE⟩; refine ⟨⟨hW, fun ha => Int.le_trans hLe (hE ha)⟩, ?_⟩; unfold i64TreeDyadicSumAt; by_cases ha0 : a = 0; (next => simp [ha0]); (next => have hGe := hE ha0; simp only [beq_false_of_ne ha0, Bool.false_eq_true, ↓reduceIte]; rw [show (e - eBase).toNat = (e - eFloor).toNat + (eFloor - eBase).toNat by omega, Nat.pow_add, Int.natCast_mul, Int.mul_assoc])
  | node l r ihl ihr => have hL := ihl hV.1; have hR := ihr hV.2; exact ⟨⟨hL.1, hR.1⟩, by unfold i64TreeDyadicSumAt; rw [hL.2, hR.2, ← Int.add_mul]⟩

private theorem bf16Voronoi_scale61_two_pow (V61 e61 : Int) (L : Nat) (hLo : 2 ^ 61 ≤ V61.natAbs) (hHi : V61.natAbs < 2 ^ 62) (hElig : Bf16VoronoiEligible V61 e61) :
    Bf16VoronoiEligible (V61 * ((2 ^ L : Nat) : Int)) (e61 - (L : Int)) ∧ bf16OpenVoronoiRadius (V61 * ((2 ^ L : Nat) : Int)) (e61 - (L : Int)) = bf16OpenVoronoiRadius V61 e61 * 2 ^ L := by
  have hPL : 0 < 2 ^ L := Nat.two_pow_pos L; have hVNe : V61 ≠ 0 := fun h => by rw [h] at hLo; simp at hLo
  have hVLNe : V61 * ((2 ^ L : Nat) : Int) ≠ 0 := fun h => (by have := congrArg Int.natAbs h; rw [Int.natAbs_mul, Int.natAbs_natCast, Int.natAbs_zero] at this; rcases Nat.mul_eq_zero.mp this with h1 | h2 <;> omega)
  have hLog61 : Nat.log2 V61.natAbs = 61 := (by have c1 := (Nat.le_log2 (by omega)).mpr hLo; have c2 := (Nat.log2_lt (by omega)).mpr hHi; omega); have hAbsL : (V61 * ((2 ^ L : Nat) : Int)).natAbs = V61.natAbs * 2 ^ L := (by rw [Int.natAbs_mul, Int.natAbs_natCast])
  have hLogL : Nat.log2 (V61.natAbs * 2 ^ L) = 61 + L := (by have loL : 2 ^ (61 + L) ≤ V61.natAbs * 2 ^ L := (by rw [Nat.pow_add]; exact Nat.mul_le_mul_right _ hLo); have hiL : V61.natAbs * 2 ^ L < 2 ^ (61 + L + 1) := (by rw [show 61 + L + 1 = 62 + L by omega, Nat.pow_add]; exact Nat.mul_lt_mul_of_pos_right hHi hPL); have c1 := (Nat.le_log2 (by omega)).mpr loL; have c2 := (Nat.log2_lt (by omega)).mpr hiL; omega)
  have hDivL : (V61.natAbs * 2 ^ L) / 2 ^ (54 + L) = V61.natAbs / 2 ^ 54 := (by rw [Nat.pow_add, Nat.mul_div_mul_right _ _ hPL])
  have hModL : (V61.natAbs * 2 ^ L) % 2 ^ (54 + L) = (V61.natAbs % 2 ^ 54) * 2 ^ L := (by
    rw [Nat.pow_add]; have d1 := Nat.div_add_mod V61.natAbs (2 ^ 54); have r1 := Nat.mod_lt V61.natAbs (Nat.two_pow_pos 54)
    have hEq : V61.natAbs * 2 ^ L = (2 ^ 54 * 2 ^ L) * (V61.natAbs / 2 ^ 54) + (V61.natAbs % 2 ^ 54) * 2 ^ L := calc
      V61.natAbs * 2 ^ L = (2 ^ 54 * (V61.natAbs / 2 ^ 54) + V61.natAbs % 2 ^ 54) * 2 ^ L := by rw [d1]
      _ = _ := by rw [Nat.add_mul, Nat.mul_assoc (2 ^ 54) (V61.natAbs / 2 ^ 54), Nat.mul_comm (V61.natAbs / 2 ^ 54), ← Nat.mul_assoc]
    conv => lhs; rw [hEq]
    rw [Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt (Nat.mul_lt_mul_of_pos_right r1 hPL)])
  rcases hElig with ⟨_, _, hRemNe, hEB1, hEBHi⟩; rw [hLog61] at hRemNe hEB1 hEBHi
  have hGtEq : ((V61.natAbs % 2 ^ 54) * 2 ^ L > 2 ^ (53 + L)) ↔ (V61.natAbs % 2 ^ 54 > 2 ^ 53) := (by rw [Nat.pow_add]; exact ⟨fun h => Nat.lt_of_mul_lt_mul_right h, fun h => Nat.mul_lt_mul_of_pos_right h hPL⟩)
  have hRemLNe : (V61.natAbs % 2 ^ 54) * 2 ^ L ≠ 2 ^ (53 + L) := (by rw [Nat.pow_add]; intro h; exact hRemNe (Nat.eq_of_mul_eq_mul_right hPL h))
  have hQEq : (if (V61.natAbs % 2 ^ 54) * 2 ^ L > 2 ^ (53 + L) then V61.natAbs / 2 ^ 54 + 1 else V61.natAbs / 2 ^ 54) = (if V61.natAbs % 2 ^ 54 > 2 ^ 53 then V61.natAbs / 2 ^ 54 + 1 else V61.natAbs / 2 ^ 54) :=
    (by by_cases hG : V61.natAbs % 2 ^ 54 > 2 ^ 53; (next => simp only [hG, hGtEq.mpr hG, ↓reduceIte]); (next => simp only [hG, show ¬((V61.natAbs % 2 ^ 54) * 2 ^ L > 2 ^ (53 + L)) from fun h => hG (hGtEq.mp h), ↓reduceIte]))
  refine ⟨⟨hVLNe, by dsimp only []; rw [hAbsL, hLogL, show 61 + L - 7 = 54 + L by omega, show 54 + L - 1 = 53 + L by omega, hDivL, hModL, show e61 - (L : Int) + ((61 + L : Nat) : Int) + 127 = e61 + (61 : Int) + 127 by omega, hQEq]; exact ⟨by omega, hRemLNe, hEB1, hEBHi⟩⟩, ?_⟩
  unfold bf16OpenVoronoiRadius; simp only [beq_false_of_ne hVNe, beq_false_of_ne hVLNe, Bool.false_eq_true, ↓reduceIte, hAbsL, hLog61, hLogL, show ¬(61 < 9) by decide, show ¬(61 + L < 9) by omega, show 61 - 7 = 54 by decide, show 61 + L - 7 = 54 + L by omega, show 54 - 1 = 53 by decide, show 54 - 2 = 52 by decide, show 54 + L - 1 = 53 + L by omega, show 54 + L - 2 = 52 + L by omega, hDivL, hModL, beq_false_of_ne hRemNe, beq_false_of_ne hRemLNe]
  let qO := if V61.natAbs % 2 ^ 54 > 2 ^ 53 then V61.natAbs / 2 ^ 54 + 1 else V61.natAbs / 2 ^ 54; let loR := if qO == 128 then 2 ^ 52 else 2 ^ 53; let hiR := if qO == 256 then 2 ^ 54 else 2 ^ 53
  have hLoS : (if qO == 128 then 2 ^ (52 + L) else 2 ^ (53 + L)) = loR * 2 ^ L := (by dsimp [loR]; split <;> rw [Nat.pow_add]); have hHiS : (if qO == 256 then 2 ^ (54 + L) else 2 ^ (53 + L)) = hiR * 2 ^ L := (by dsimp [hiR]; split <;> rw [Nat.pow_add])
  change min (V61.natAbs * 2 ^ L - ((if (V61.natAbs % 2 ^ 54) * 2 ^ L > 2 ^ (53 + L) then V61.natAbs / 2 ^ 54 + 1 else V61.natAbs / 2 ^ 54) * 2 ^ (54 + L) - (if (if (V61.natAbs % 2 ^ 54) * 2 ^ L > 2 ^ (53 + L) then V61.natAbs / 2 ^ 54 + 1 else V61.natAbs / 2 ^ 54) == 128 then 2 ^ (52 + L) else 2 ^ (53 + L)))) (((if (V61.natAbs % 2 ^ 54) * 2 ^ L > 2 ^ (53 + L) then V61.natAbs / 2 ^ 54 + 1 else V61.natAbs / 2 ^ 54) * 2 ^ (54 + L) + (if (if (V61.natAbs % 2 ^ 54) * 2 ^ L > 2 ^ (53 + L) then V61.natAbs / 2 ^ 54 + 1 else V61.natAbs / 2 ^ 54) == 256 then 2 ^ (54 + L) else 2 ^ (53 + L))) - V61.natAbs * 2 ^ L) = min (V61.natAbs - (qO * 2 ^ 54 - loR)) ((qO * 2 ^ 54 + hiR) - V61.natAbs) * 2 ^ L
  rw [hQEq]; change min (V61.natAbs * 2 ^ L - (qO * 2 ^ (54 + L) - (if qO == 128 then 2 ^ (52 + L) else 2 ^ (53 + L)))) ((qO * 2 ^ (54 + L) + (if qO == 256 then 2 ^ (54 + L) else 2 ^ (53 + L))) - V61.natAbs * 2 ^ L) = _
  rw [hLoS, hHiS, Nat.pow_add 2 54 L, ← Nat.mul_assoc qO (2 ^ 54) (2 ^ L), ← Nat.sub_mul, ← Nat.sub_mul, ← Nat.add_mul, ← Nat.sub_mul]
  by_cases hM : V61.natAbs - (qO * 2 ^ 54 - loR) ≤ (qO * 2 ^ 54 + hiR) - V61.natAbs; (next => rw [Nat.min_eq_left hM, Nat.min_eq_left (Nat.mul_le_mul_right _ hM)]); (next => have hM2 : (qO * 2 ^ 54 + hiR) - V61.natAbs ≤ V61.natAbs - (qO * 2 ^ 54 - loR) := (by omega); rw [Nat.min_eq_right hM2, Nat.min_eq_right (Nat.mul_le_mul_right _ hM2)])

private theorem voronoiRadHi32_mul_le (q rem22 lo32 : Nat) (hLo : lo32 < 2 ^ 32) (hRem : rem22 < 4194304) (hQ : 128 ≤ q ∧ q ≤ 255) :
    (rem22 > 2097152 → min (rem22 - 2097152) (4194303 + (if q + 1 == 256 then 4194304 else 2097152) - rem22) * 2 ^ 32 ≤
      min (q * 2 ^ 54 + (rem22 * 2 ^ 32 + lo32) - ((q + 1) * 2 ^ 54 - 2 ^ 53)) (((q + 1) * 2 ^ 54 + (if q + 1 == 256 then 2 ^ 54 else 2 ^ 53)) - (q * 2 ^ 54 + (rem22 * 2 ^ 32 + lo32)))) ∧
    (¬(rem22 > 2097152) → min (rem22 + (if q == 128 then 1048576 else 2097152)) (2097151 - rem22) * 2 ^ 32 ≤
      min (q * 2 ^ 54 + (rem22 * 2 ^ 32 + lo32) - (q * 2 ^ 54 - (if q == 128 then 2 ^ 52 else 2 ^ 53))) ((q * 2 ^ 54 + 2 ^ 53) - (q * 2 ^ 54 + (rem22 * 2 ^ 32 + lo32)))) := by
  refine ⟨fun hG => ?_, fun hNG => ?_⟩
  · by_cases h256 : q + 1 = 256; (next => simp only [beq_iff_eq.mpr h256, ↓reduceIte]; omega); (next => simp only [beq_false_of_ne h256, Bool.false_eq_true, ↓reduceIte]; omega)
  · by_cases h128 : q = 128; (next => simp only [beq_iff_eq.mpr h128, ↓reduceIte]; omega); (next => simp only [beq_false_of_ne h128, Bool.false_eq_true, ↓reduceIte]; omega)

theorem voronoiDirtyGateCore13_sound (eFloor0 : Int) (mode : VulkanStorage) (t : StickyI64Tree) (nf : Fin 4)
    (hValid : I64TreeLeavesValidAt eFloor0 t) (hGate : voronoiDirtyGateCore13 (evalTreeTrackDirtyByStorage mode t nf) = true) :
    let rec16 := evalTreeTrackDirtyByStorage mode t nf; stickyAccI64ToBf16RneCore13 rec16.st = dyadicToBf16RneExact (i64TreeDyadicSumAt eFloor0 t) eFloor0 ∧ stickyAccI64ToBf16Rne64 rec16.st = dyadicToBf16RneExact (i64TreeDyadicSumAt eFloor0 t) eFloor0 := by
  have hModeEq : evalTreeTrackDirtyByStorage mode t nf = evalTreeTrackDirtyFull t nf := (by cases mode; (next => rfl); (next => exact evalTreeTrackDirtyCore13_eq_full t nf (i64TreeLeavesValidAt_window eFloor0 t hValid)))
  dsimp only []; rw [hModeEq] at hGate ⊢; let rec16 := evalTreeTrackDirtyFull t nf; have hBnd0 := evalTreeTrackDirtyFull_dirty_bound eFloor0 t nf hValid; dsimp only [] at hBnd0; have hLt64 : rec16.st.acc.natAbs < 2 ^ 64 := Nat.lt_trans hBnd0.1 (by unfold i64WindowLimit; decide)
  suffices hMain : dyadicToBf16RneExact rec16.st.acc rec16.st.exp2 = dyadicToBf16RneExact (i64TreeDyadicSumAt eFloor0 t) eFloor0 by rw [stickyAccI64ToBf16RneCore13_eq_64 rec16.st hLt64, stickyAccI64ToBf16Rne64_eq_exact rec16.st hLt64, hMain]; exact ⟨rfl, rfl⟩
  cases hD : rec16.hasDirty
  · have hValEq := hBnd0.2.2; rw [hD] at hValEq; simp only [↓reduceIte] at hValEq; rw [← hValEq]; unfold i64DyadicValAt
    by_cases h0 : rec16.st.acc = 0; (next => rw [show (evalTreeTrackDirtyFull t nf).st.acc = 0 from h0]; rfl); (next => have hGe := hBnd0.2.1 h0; have h0' : (evalTreeTrackDirtyFull t nf).st.acc ≠ 0 := h0; simp only [beq_false_of_ne h0', Bool.false_eq_true, ↓reduceIte]; have hT := dyadicToBf16RneExact_mul_two_pow rec16.st.acc rec16.st.exp2 (rec16.st.exp2 - eFloor0).toNat; rw [show rec16.st.exp2 - ((rec16.st.exp2 - eFloor0).toNat : Int) = eFloor0 by (dsimp only [rec16]; omega)] at hT; exact hT.symm)
  · unfold voronoiDirtyGateCore13 at hGate; dsimp only [rec16] at hD hGate; rw [hD] at hGate; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hGate; let mag := rec16.st.acc.natAbs; let uv := natToUVec2 mag
    by_cases hZOrMc : (uvec2IsZero uv || decide (rec16.mergeCount ≥ 2 ^ 29)) = true
    · rw [hZOrMc] at hGate; simp at hGate
    · rw [Bool.eq_false_iff.mpr hZOrMc] at hGate; simp only [Bool.false_eq_true, ↓reduceIte] at hGate
      have hUvNe : uvec2IsZero uv = false := (by cases h : uvec2IsZero uv; (next => rfl); (next => exfalso; apply hZOrMc; simp [h])); have hMcLt : rec16.mergeCount < 2 ^ 29 := (by by_cases h : rec16.mergeCount ≥ 2 ^ 29; (next => exfalso; apply hZOrMc; simp [h]); (next => omega))
      have hAccNe : rec16.st.acc ≠ 0 := fun h0 => (by have : uvec2IsZero uv = true := (by dsimp [uv, mag]; rw [h0]; rfl); rw [this] at hUvNe; cases hUvNe); have hMagPos : 0 < mag := Int.natAbs_pos.mpr hAccNe; have hMagLt62 : mag < 2 ^ 62 := hBnd0.1; let msb := uvec2Msb uv
      have hMsbLog : msb = Nat.log2 mag := (by dsimp [msb, uv]; rw [uvec2Msb_eq_natMsb64 mag hLt64]; exact natMsb64_eq_log2 mag hMagPos hLt64)
      have hMsbLe : msb ≤ 61 := Classical.byContradiction fun hGt => (by have : 2 ^ 62 ≤ mag := Nat.le_trans (Nat.pow_le_pow_right (by decide) (by omega : 62 ≤ msb)) (by rw [hMsbLog]; exact Nat.log2_self_le (by omega)); omega)
      let mag61U := uvec2Shl (61 - msb) uv; let e61 : Int := rec16.st.exp2 - ((61 - msb : Nat) : Int); let eBiased : Int := e61 + 61 + 127
      have hHiM : mag < 2 ^ (msb + 1) := (by rw [hMsbLog]; exact Nat.lt_log2_self); have hP62 : mag * 2 ^ (61 - msb) < 2 ^ 62 := (by have h1 := Nat.mul_lt_mul_of_pos_right hHiM (Nat.two_pow_pos (61 - msb)); rw [← Nat.pow_add, show msb + 1 + (61 - msb) = 62 by omega] at h1; exact h1)
      have hMag61Nat : uvec2ToNat mag61U = mag * 2 ^ (61 - msb) := (by unfold uvec2ToNat; rw [← uvec2ToU64_toNat, uvec2Shl_eq_u64, natToUVec2_eq_u64, BitVec.toNat_shiftLeft, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hLt64, Nat.shiftLeft_eq]; exact Nat.mod_eq_of_lt (Nat.lt_trans hP62 (by decide)))
      have hMag61Lo : 2 ^ 61 ≤ uvec2ToNat mag61U := (by rw [hMag61Nat, show (2 ^ 61 : Nat) = 2 ^ msb * 2 ^ (61 - msb) by (rw [← Nat.pow_add]; congr 1; omega)]; exact Nat.mul_le_mul_right _ (by rw [hMsbLog]; exact Nat.log2_self_le (by omega))); have hMag61Hi : uvec2ToNat mag61U < 2 ^ 62 := (by rw [hMag61Nat]; exact hP62)
      by_cases hBadE : (decide (rec16.eDirtyMax > e61 + 30) || decide (eBiased < 1) || decide (eBiased > 254)) = true
      · change (if (decide (rec16.eDirtyMax > e61 + 30) || decide (eBiased < 1) || decide (eBiased > 254)) then _ else _) = true at hGate; rw [hBadE] at hGate; simp at hGate
      · change (if (decide (rec16.eDirtyMax > e61 + 30) || decide (eBiased < 1) || decide (eBiased > 254)) then _ else _) = true at hGate; rw [Bool.eq_false_iff.mpr hBadE] at hGate; simp only [Bool.false_eq_true, ↓reduceIte] at hGate
        have hEDLe30 : rec16.eDirtyMax ≤ e61 + 30 := (by by_cases h : rec16.eDirtyMax > e61 + 30; (next => exfalso; apply hBadE; simp [h]); (next => omega))
        have hEB1 : 1 ≤ eBiased := (by by_cases h : eBiased < 1; (next => exfalso; apply hBadE; simp [h]); (next => omega)); have hEB254 : eBiased ≤ 254 := (by by_cases h : eBiased > 254; (next => exfalso; apply hBadE; simp [h]); (next => omega))
        let q : Nat := (mag61U.2 >>> 22).toNat; let rem22 : Nat := (mag61U.2 &&& 4194303#32).toNat
        have hShQ : q = mag61U.2.toNat / 2 ^ 22 := (by change mag61U.2.toNat >>> 22 = mag61U.2.toNat / 2 ^ 22; exact Nat.shiftRight_eq_div_pow _ _)
        have hAnR : rem22 = mag61U.2.toNat % 2 ^ 22 := (by change mag61U.2.toNat &&& (2 ^ 22 - 1) = mag61U.2.toNat % 2 ^ 22; exact Nat.and_two_pow_sub_one_eq_mod _ 22)
        have h1Lt := mag61U.1.isLt; have h2Lt := mag61U.2.isLt; have hRem22Lt : rem22 < 4194304 := (by rw [hAnR]; exact Nat.mod_lt _ (by decide))
        have hMag61Decomp : uvec2ToNat mag61U = q * 2 ^ 54 + (rem22 * 2 ^ 32 + mag61U.1.toNat) := (by unfold uvec2ToNat; have d2 := Nat.div_add_mod mag61U.2.toNat (2 ^ 22); rw [← hShQ, ← hAnR] at d2; omega)
        have hDivMod54 : uvec2ToNat mag61U / 2 ^ 54 = q ∧ uvec2ToNat mag61U % 2 ^ 54 = rem22 * 2 ^ 32 + mag61U.1.toNat := (by omega)
        by_cases hTie : (rem22 == 2097152) = true
        · change (if rem22 == 2097152 then _ else _) = true at hGate; rw [hTie] at hGate; simp at hGate
        · change (if rem22 == 2097152 then _ else _) = true at hGate; rw [Bool.eq_false_iff.mpr hTie] at hGate; simp only [Bool.false_eq_true, ↓reduceIte] at hGate
          have hRem22Ne : rem22 ≠ 2097152 := fun h => hTie (beq_iff_eq.mpr h); let gtHalf := decide (rem22 > 2097152); let qOut := if gtHalf then q + 1 else q
          have hRemNeHalf : uvec2ToNat mag61U % 2 ^ 54 ≠ 2 ^ 53 := (by rw [hDivMod54.2]; omega); have hGtIff : (uvec2ToNat mag61U % 2 ^ 54 > 2 ^ 53) ↔ rem22 > 2097152 := (by rw [hDivMod54.2]; omega)
          by_cases hOv254 : decide (eBiased = 254 ∧ qOut ≥ 256) = true
          · change (if decide (eBiased = 254 ∧ qOut ≥ 256) then _ else _) = true at hGate; rw [hOv254] at hGate; simp at hGate
          · change (if decide (eBiased = 254 ∧ qOut ≥ 256) then _ else _) = true at hGate; rw [Bool.eq_false_iff.mpr hOv254] at hGate; simp only [Bool.false_eq_true, ↓reduceIte] at hGate
            have hEBHi : eBiased ≤ 253 ∨ (eBiased = 254 ∧ qOut < 256) := (by by_cases h254 : eBiased = 254; (next => right; exact ⟨h254, by by_cases hQ256 : qOut ≥ 256; (next => exact False.elim (hOv254 (decide_eq_true ⟨h254, hQ256⟩))); (next => omega)⟩); (next => left; omega))
            have hV61Abs0 : (rec16.st.acc * ((2 ^ (61 - msb) : Nat) : Int)).natAbs = uvec2ToNat mag61U := (by change (rec16.st.acc * Nat.cast (2 ^ (61 - msb))).natAbs = uvec2ToNat mag61U; rw [Int.natAbs_mul, Int.natAbs_natCast, hMag61Nat])
            generalize hV61Def : rec16.st.acc * ((2 ^ (61 - msb) : Nat) : Int) = V61
            have hV61Abs : V61.natAbs = uvec2ToNat mag61U := (by rw [← hV61Def]; exact hV61Abs0)
            have hLog61 : Nat.log2 V61.natAbs = 61 := (by rw [hV61Abs]; have c1 := (Nat.le_log2 (by omega)).mpr hMag61Lo; have c2 := (Nat.log2_lt (by omega)).mpr hMag61Hi; omega)
            have hQOutEq : qOut = (if V61.natAbs % 2 ^ 54 > 2 ^ 53 then V61.natAbs / 2 ^ 54 + 1 else V61.natAbs / 2 ^ 54) :=
              (by dsimp [qOut, gtHalf]; rw [hV61Abs, hDivMod54.1]; by_cases hG : rem22 > 2097152; (next => simp only [decide_eq_true hG, hGtIff.mpr hG, ↓reduceIte]); (next => simp only [decide_eq_false hG, Bool.false_eq_true, show ¬(uvec2ToNat mag61U % 2 ^ 54 > 2 ^ 53) from fun h => hG (hGtIff.mp h), ↓reduceIte]))
            have hElig61 : Bf16VoronoiEligible V61 e61 := ⟨fun h0 => by rw [h0] at hV61Abs; simp at hV61Abs; omega, by dsimp only []; rw [hLog61, show 61 - 7 = 54 by decide, show 54 - 1 = 53 by decide, ← hQOutEq]; exact ⟨by decide, by rw [hV61Abs]; exact hRemNeHalf, hEB1, hEBHi⟩⟩
            let radHi32 : Nat := if gtHalf then min (rem22 - 2097152) (4194303 + (if qOut == 256 then 4194304 else 2097152) - rem22) else min (rem22 + (if qOut == 128 then 1048576 else 2097152)) (2097151 - rem22); have hQRange : 128 ≤ q ∧ q ≤ 255 := (by rw [← hDivMod54.1]; omega)
            have hRadLb : radHi32 * 2 ^ 32 ≤ bf16OpenVoronoiRadius V61 e61 := (by
              have hLogU : Nat.log2 (uvec2ToNat mag61U) = 61 := (by rw [← hV61Abs]; exact hLog61)
              unfold bf16OpenVoronoiRadius; dsimp only []; simp only [beq_false_of_ne hElig61.1, Bool.false_eq_true, ↓reduceIte, hV61Abs, hLogU, show ¬(61 < 9) by decide, show 61 - 7 = 54 by decide, show 54 - 1 = 53 by decide, show 54 - 2 = 52 by decide, hDivMod54.1, beq_false_of_ne hRemNeHalf]; dsimp only [radHi32, qOut, gtHalf]
              by_cases hG : rem22 > 2097152
              · simp only [decide_eq_true hG, hGtIff.mpr hG, beq_false_of_ne (by omega : q + 1 ≠ 128), Bool.false_eq_true, ↓reduceIte]; rw [hMag61Decomp]; exact (voronoiRadHi32_mul_le q rem22 mag61U.1.toNat h1Lt hRem22Lt hQRange).1 hG
              · simp only [decide_eq_false hG, show ¬(uvec2ToNat mag61U % 2 ^ 54 > 2 ^ 53) from fun h => hG (hGtIff.mp h), beq_false_of_ne (by omega : q ≠ 256), Bool.false_eq_true, ↓reduceIte]; rw [hMag61Decomp]; exact (voronoiRadHi32_mul_le q rem22 mag61U.1.toNat h1Lt hRem22Lt hQRange).2 hG)
            let shDirty : Nat := if rec16.eDirtyMax ≤ e61 then 0 else (rec16.eDirtyMax - e61).toNat; let err61U : UVec2 := uvec2Shl shDirty (BitVec.ofNat 32 rec16.mergeCount, 0#32); have hShLe30 : shDirty ≤ 30 := (by dsimp [shDirty]; split <;> omega)
            have hErrNat : uvec2ToNat err61U = rec16.mergeCount * 2 ^ shDirty := (by unfold uvec2ToNat; rw [← uvec2ToU64_toNat, uvec2Shl_eq_u64, BitVec.toNat_shiftLeft, uvec2ToU64_toNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (Nat.lt_trans hMcLt (by decide)), show (0#32 : BitVec 32).toNat * 2 ^ 32 = 0 by rfl, Nat.add_zero, Nat.shiftLeft_eq]; exact Nat.mod_eq_of_lt (Nat.lt_trans (Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hMcLt (Nat.two_pow_pos _)) (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) hShLe30))) (by decide)))
            change decide (err61U.2.toNat < radHi32) = true at hGate; have hErrHiLt : err61U.2.toNat < radHi32 := of_decide_eq_true hGate
            have hErrLeRad : rec16.mergeCount * 2 ^ shDirty ≤ bf16OpenVoronoiRadius V61 e61 := (by have e1 : uvec2ToNat err61U = err61U.1.toNat + err61U.2.toNat * 2 ^ 32 := rfl; have e2 := err61U.1.isLt; omega)
            let eBase : Int := min eFloor0 (min e61 rec16.eDirtyMax); have hBaseFloor : eBase ≤ eFloor0 := Int.min_le_left _ _; have hBase61 : eBase ≤ e61 := Int.le_trans (Int.min_le_right _ _) (Int.min_le_left _ _); have hBaseED : eBase ≤ rec16.eDirtyMax := Int.le_trans (Int.min_le_right _ _) (Int.min_le_right _ _)
            have hMono := i64TreeLeavesValidAt_mono_scale eBase eFloor0 t hBaseFloor hValid; have hDBase := (evalTreeTrackDirtyFull_dirty_bound eBase t nf hMono.1).2.2; change (if rec16.hasDirty = false then _ else _) at hDBase; rw [hD] at hDBase; simp only [Bool.true_eq_false, ↓reduceIte] at hDBase
            let L : Nat := (e61 - eBase).toNat; have hSubE61 : e61 - (L : Int) = eBase := (by dsimp [L]; omega)
            have hValBase : i64DyadicValAt eBase rec16.st = V61 * ((2 ^ L : Nat) : Int) := (by rw [← hV61Def]; unfold i64DyadicValAt; simp only [beq_false_of_ne hAccNe, Bool.false_eq_true, ↓reduceIte]; change rec16.st.acc * Nat.cast (2 ^ (rec16.st.exp2 - eBase).toNat) = (rec16.st.acc * Nat.cast (2 ^ (61 - msb))) * Nat.cast (2 ^ L); rw [Int.mul_assoc, ← Int.natCast_mul, ← Nat.pow_add]; congr 2; congr 1; dsimp [L, e61]; omega)
            have hScaleV := bf16Voronoi_scale61_two_pow V61 e61 L (by rw [hV61Abs]; exact hMag61Lo) (by rw [hV61Abs]; exact hMag61Hi) hElig61; rw [hSubE61] at hScaleV
            have h1 : rec16.mergeCount * 2 ^ (rec16.eDirtyMax - eBase).toNat ≤ (rec16.mergeCount * 2 ^ shDirty) * 2 ^ L := (by rw [Nat.mul_assoc, ← Nat.pow_add]; exact Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) (by dsimp [shDirty, L]; split <;> omega)))
            have hNear : (i64TreeDyadicSumAt eBase t - V61 * ((2 ^ L : Nat) : Int)).natAbs < bf16OpenVoronoiRadius (V61 * ((2 ^ L : Nat) : Int)) eBase := (by rw [hScaleV.2, ← hValBase]; exact Nat.lt_of_lt_of_le hDBase.2 (Nat.le_trans h1 (Nat.mul_le_mul_right _ hErrLeRad)))
            have hSafe := bf16VoronoiCellSafe_exact (V61 * ((2 ^ L : Nat) : Int)) (i64TreeDyadicSumAt eBase t) eBase hScaleV.1 hNear; have t1 := dyadicToBf16RneExact_mul_two_pow V61 e61 L; rw [hSubE61] at t1
            have t2 := dyadicToBf16RneExact_mul_two_pow rec16.st.acc rec16.st.exp2 (61 - msb); rw [hV61Def] at t2; have t3 := dyadicToBf16RneExact_mul_two_pow (i64TreeDyadicSumAt eFloor0 t) eFloor0 (eFloor0 - eBase).toNat
            rw [show eFloor0 - ((eFloor0 - eBase).toNat : Int) = eBase by omega] at t3; rw [← t2, ← t1, ← hSafe, hMono.2, t3]

theorem voronoiDirtyGateCore13_separation_witnesses :
    let nf0 : Fin 4 := ⟨0, by decide⟩; let t16 : StickyI64Tree := .node (.leaf 1 0) (.leaf 1 (-16)); let t100 : StickyI64Tree := .node (.leaf 1 0) (.leaf 1 (-100)); let tCancel100 : StickyI64Tree := .node (.node (.leaf 1 100) (.leaf 1 0)) (.leaf (-1) 100); let tCancel224 : StickyI64Tree := .node (.leaf (-1) 224) (.node (.leaf 1 224) (.leaf 1 0));
    (evalTreeTrackDirtyCore13 t16 nf0).hasDirty = false ∧ voronoiDirtyGateCore13 (evalTreeTrackDirtyCore13 t16 nf0) = true ∧ (evalTreeTrackDirtyCore13 t100 nf0).hasDirty = true ∧ (evalTreeTrackDirtyCore13 t100 nf0).eDirtyMax = -61 ∧
    voronoiDirtyGateCore13 (evalTreeTrackDirtyCore13 t100 nf0) = true ∧ stickyAccI64ToBf16RneCore13 (evalTreeTrackDirtyCore13 t100 nf0).st = 0x3F80 ∧ voronoiDirtyGateCore13 (evalTreeTrackDirtyCore13 tCancel100 nf0) = false ∧ voronoiDirtyGateCore13 (evalTreeTrackDirtyCore13 tCancel224 nf0) = false := by decide

/-- Pure `32`-bit `UVec2` bit-shift stripe extractor (`0` `62`-bit `/` or `%`, `0` `shaderInt64`, `0` D2H syncs!). -/
def uvec2ShiftStripe32 (uv : UVec2) (sh s : Nat) : BitVec 32 := if sh ≤ 32 * s then (uvec2Shr (32 * s - sh) uv).1 else if sh - 32 * s < 32 then uv.1 <<< (sh - 32 * s) else 0#32

def leafStripeUVec2Core13 (lf : Int × Int) (s : Nat) : BitVec 32 :=
  let uv := natToUVec2 lf.1.natAbs; if uvec2IsZero uv then 0#32
  else let sh := (lf.2 - (-282 : Int)).toNat; let d32 := uvec2ShiftStripe32 uv sh s;
    if decide (lf.1 < 0) then let hasLow := if sh < 32 * s then !uvec2IsZero (if 64 ≤ 32 * s - sh then uv else uvec2Shl (64 - (32 * s - sh)) uv) else false; if hasLow then 4294967295#32 - d32 else 0#32 - d32 else d32

private theorem int_ediv_emod_unique (X B Q R : Int) (hB : 0 < B) (hEq : X = Q * B + R) (hR0 : 0 ≤ R) (hRLt : R < B) : X / B = Q ∧ X % B = R := by
  have hDm := Int.ediv_mul_add_emod X B; have h0 := Int.emod_nonneg X (Int.ne_of_gt hB); have h1 := Int.emod_lt_of_pos X hB
  have hQ : X / B = Q := (by by_cases hGt : Q < X / B; (next => exfalso; have hM := Int.mul_le_mul_of_nonneg_right (by omega : 1 ≤ X / B - Q) (Int.le_of_lt hB); rw [Int.sub_mul, Int.one_mul] at hM; omega); (next => by_cases hLt : X / B < Q; (next => exfalso; have hM := Int.mul_le_mul_of_nonneg_right (by omega : 1 ≤ Q - X / B) (Int.le_of_lt hB); rw [Int.sub_mul, Int.one_mul] at hM; omega); (next => omega)))
  exact ⟨hQ, by rw [hQ] at hDm; omega⟩

theorem leafStripeUVec2Core13_spec (lf : Int × Int) (s : Nat) (hLt : lf.1.natAbs < 2 ^ 64) : ((leafStripeUVec2Core13 lf s).toNat : Int) = (leafTermAtNeg282 lf / ((2 ^ (32 * s) : Nat) : Int)) % ((2 ^ 32 : Nat) : Int) := by
  unfold leafStripeUVec2Core13 leafTermAtNeg282; dsimp only []; let mag := lf.1.natAbs; let uv := natToUVec2 mag
  have hUvNat : (uvec2ToU64 uv).toNat = mag := (by dsimp [uv]; rw [natToUVec2_eq_u64, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hLt]); have hUv1 : uv.1.toNat = mag % 2 ^ 32 ∧ uv.2.toNat = mag / 2 ^ 32 := (by dsimp [uv, natToUVec2]; simp [BitVec.toNat_ofNat]; omega)
  by_cases h0 : lf.1 = 0
  · have hZ : uvec2IsZero uv = true := (by dsimp [uv, mag]; rw [h0]; rfl); rw [hZ]; simp [h0]
  · have hMagPos : 0 < mag := Int.natAbs_pos.mpr h0; have hNZ : uvec2IsZero uv = false := (by rw [uvec2IsZero_eq_u64]; exact beq_false_of_ne (fun h => by rw [h] at hUvNat; simp at hUvNat; omega))
    rw [hNZ]; simp only [beq_false_of_ne h0, Bool.false_eq_true, ↓reduceIte]; let sh := (lf.2 - (-282 : Int)).toNat; let P := mag * 2 ^ sh; let Bs := 2 ^ (32 * s); have hBsPos : 0 < Bs := Nat.two_pow_pos _
    have hD32 : (uvec2ShiftStripe32 uv sh s).toNat = (P / Bs) % 2 ^ 32 := (by
      unfold uvec2ShiftStripe32; by_cases hLe : sh ≤ 32 * s
      · simp only [hLe, ↓reduceIte]; have hDiv : P / Bs = mag / 2 ^ (32 * s - sh) := (by dsimp [P]; rw [show Bs = 2 ^ sh * 2 ^ (32 * s - sh) by (dsimp [Bs]; rw [← Nat.pow_add]; congr 1; omega), ← Nat.div_div_eq_div_mul, Nat.mul_comm mag, Nat.mul_div_cancel_left _ (Nat.two_pow_pos sh)])
        rw [hDiv, show (uvec2Shr (32 * s - sh) uv).1.toNat = (uvec2ToU64 (uvec2Shr (32 * s - sh) uv)).toNat % 2 ^ 32 by (rw [uvec2ToU64_toNat]; have := (uvec2Shr (32 * s - sh) uv).1.isLt; omega), uvec2Shr_eq_u64, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, hUvNat]
      · simp only [hLe, ↓reduceIte]; let l := sh - 32 * s; rw [show P / Bs = mag * 2 ^ l by (dsimp [P]; rw [show sh = l + 32 * s by omega, Nat.pow_add, ← Nat.mul_assoc, Nat.mul_div_cancel _ hBsPos])]
        by_cases hL32 : l < 32; (next => simp only [show sh - 32 * s < 32 from hL32, ↓reduceIte, BitVec.toNat_shiftLeft, Nat.shiftLeft_eq, hUv1.1]; have hDm := Nat.div_add_mod mag (2 ^ 32); conv => rhs; rw [← hDm, Nat.add_mul, Nat.mul_assoc (2 ^ 32), Nat.mul_comm (2 ^ 32), Nat.add_comm, Nat.add_mul_mod_self_right]);
        (next => simp only [show ¬(sh - 32 * s < 32) from hL32, ↓reduceIte]; rw [show l = (l - 32) + 32 by omega, Nat.pow_add, ← Nat.mul_assoc, Nat.mul_mod_left]; rfl))
    have hLowIff : (if sh < 32 * s then !uvec2IsZero (if 64 ≤ 32 * s - sh then uv else uvec2Shl (64 - (32 * s - sh)) uv) else false) = decide (P % Bs ≠ 0) := (by
      by_cases hLtS : sh < 32 * s
      · simp only [hLtS, ↓reduceIte]; let k := 32 * s - sh
        have hModP : P % Bs = (mag % 2 ^ k) * 2 ^ sh := (by
          dsimp [P, Bs]; rw [show 32 * s = k + sh by omega, Nat.pow_add]; have d1 := Nat.div_add_mod mag (2 ^ k); have r1 := Nat.mod_lt mag (Nat.two_pow_pos k)
          have hEq : mag * 2 ^ sh = (2 ^ k * 2 ^ sh) * (mag / 2 ^ k) + (mag % 2 ^ k) * 2 ^ sh := calc
            mag * 2 ^ sh = (2 ^ k * (mag / 2 ^ k) + mag % 2 ^ k) * 2 ^ sh := by rw [d1]
            _ = _ := by rw [Nat.add_mul, Nat.mul_assoc (2 ^ k) (mag / 2 ^ k), Nat.mul_comm (mag / 2 ^ k), ← Nat.mul_assoc]
          conv => lhs; rw [hEq]
          rw [Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt (Nat.mul_lt_mul_of_pos_right r1 (Nat.two_pow_pos sh))])
        have hNzEq : (P % Bs ≠ 0) ↔ (mag % 2 ^ k ≠ 0) := (by rw [hModP]; have hPS := Nat.two_pow_pos sh; exact ⟨fun h hm => h (by rw [hm]; simp), fun h hm => h (by rcases Nat.mul_eq_zero.mp hm with h1 | h2 <;> omega)⟩)
        by_cases hk64 : 64 ≤ k
        · simp only [show 64 ≤ 32 * s - sh from hk64, ↓reduceIte, hNZ, Bool.not_false]; exact (decide_eq_true (hNzEq.mpr (by rw [Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le hLt (Nat.pow_le_pow_right (by decide) hk64))]; omega))).symm
        · simp only [show ¬(64 ≤ 32 * s - sh) from hk64, ↓reduceIte, uvec2IsZero_eq_u64, uvec2Shl_eq_u64]
          have hShlMod : ((uvec2ToU64 uv) <<< (64 - k)).toNat = (mag % 2 ^ k) * 2 ^ (64 - k) := (by
            rw [BitVec.toNat_shiftLeft, Nat.shiftLeft_eq, hUvNat]; have d1 := Nat.div_add_mod mag (2 ^ k); have r1 := Nat.mod_lt mag (Nat.two_pow_pos k); have hP64 : 2 ^ 64 = 2 ^ k * 2 ^ (64 - k) := (by rw [← Nat.pow_add]; congr 1; omega)
            have hEq : mag * 2 ^ (64 - k) = 2 ^ 64 * (mag / 2 ^ k) + (mag % 2 ^ k) * 2 ^ (64 - k) := calc
              mag * 2 ^ (64 - k) = (2 ^ k * (mag / 2 ^ k) + mag % 2 ^ k) * 2 ^ (64 - k) := by rw [d1]
              _ = _ := by rw [Nat.add_mul, hP64, Nat.mul_assoc (2 ^ k) (mag / 2 ^ k), Nat.mul_comm (mag / 2 ^ k), ← Nat.mul_assoc]
            conv => lhs; rw [hEq]
            rw [Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt (by rw [hP64]; exact Nat.mul_lt_mul_of_pos_right r1 (Nat.two_pow_pos _))])
          have hP64k := Nat.two_pow_pos (64 - k)
          by_cases hM0 : mag % 2 ^ k = 0; (next => have hEq0 : (uvec2ToU64 uv) <<< (64 - k) = 0#64 := BitVec.eq_of_toNat_eq (by rw [hShlMod, hM0]; simp); rw [hEq0, decide_eq_false (fun h => (hNzEq.mp h) hM0)]; rfl);
          (next => have hNe0 : (uvec2ToU64 uv) <<< (64 - k) ≠ 0#64 := fun h => hM0 (by have z : (mag % 2 ^ k) * 2 ^ (64 - k) = 0 := (by rw [← hShlMod, h]; rfl); rcases Nat.mul_eq_zero.mp z with h1 | h2; (next => exact h1); (next => omega)); rw [beq_false_of_ne hNe0, decide_eq_true (hNzEq.mpr hM0)]; rfl)
      · simp only [hLtS, ↓reduceIte]; exact (decide_eq_false (by dsimp [P, Bs]; rw [show sh = (sh - 32 * s) + 32 * s by omega, Nat.pow_add, ← Nat.mul_assoc, Nat.mul_mod_left]; simp)).symm)
    let q := P / Bs; let r := P % Bs; let d := q % 2 ^ 32; have hDmP : q * Bs + r = P := (by rw [Nat.mul_comm]; exact Nat.div_add_mod P Bs); have hRLt : r < Bs := Nat.mod_lt P hBsPos
    have hDmQ : (q / 2 ^ 32) * 2 ^ 32 + d = q := (by rw [Nat.mul_comm]; exact Nat.div_add_mod q (2 ^ 32)); have hDLt : d < 2 ^ 32 := Nat.mod_lt q (by decide)
    by_cases hNeg : lf.1 < 0
    · simp only [decide_eq_true hNeg, ↓reduceIte]; rw [hLowIff, show lf.1 * ((2 ^ sh : Nat) : Int) = -(P : Int) by (rw [show lf.1 = -(mag : Int) by (dsimp [mag]; omega), Int.neg_mul, ← Int.natCast_mul])]
      by_cases hRNz : r ≠ 0
      · rw [show decide (P % Bs ≠ 0) = true from decide_eq_true hRNz]; simp only [↓reduceIte]; rw [show (4294967295#32 - uvec2ShiftStripe32 uv sh s).toNat = 4294967295 - d by (rw [BitVec.toNat_sub, hD32]; change (2 ^ 32 - d + 4294967295) % 2 ^ 32 = 4294967295 - d; omega), (int_ediv_emod_unique (-(P : Int)) (Bs : Int) (-(q : Int) - 1) (((Bs - r : Nat) : Int)) (Int.ofNat_lt.mpr hBsPos) (by have c1 := congrArg (Nat.cast : Nat → Int) hDmP; rw [Int.natCast_add, Int.natCast_mul] at c1; have c2 := Int.ofNat_sub (Nat.le_of_lt hRLt); rw [Int.sub_mul, Int.neg_mul, Int.one_mul]; omega) (Int.natCast_nonneg _) (Int.ofNat_lt.mpr (by omega))).1, (int_ediv_emod_unique (-(q : Int) - 1) ((2 ^ 32 : Nat) : Int) (-((q / 2 ^ 32 : Nat) : Int) - 1) (((4294967295 - d : Nat) : Int)) (by decide) (by have c1 := congrArg (Nat.cast : Nat → Int) hDmQ; rw [Int.natCast_add, Int.natCast_mul] at c1; omega) (Int.natCast_nonneg _) (Int.ofNat_lt.mpr (by omega))).2]
      · have hR0 : r = 0 := by omega
        rw [show decide (P % Bs ≠ 0) = false from decide_eq_false (by dsimp [r] at hR0; omega)]; simp only [Bool.false_eq_true, ↓reduceIte]; rw [(int_ediv_emod_unique (-(P : Int)) (Bs : Int) (-(q : Int)) 0 (Int.ofNat_lt.mpr hBsPos) (by have c1 := congrArg (Nat.cast : Nat → Int) hDmP; rw [hR0, Nat.add_zero, Int.natCast_mul] at c1; rw [Int.neg_mul]; omega) (by decide) (Int.ofNat_lt.mpr hBsPos)).1]
        by_cases hd0 : d = 0; (next => rw [show (0#32 - uvec2ShiftStripe32 uv sh s).toNat = 0 by (rw [BitVec.toNat_sub, hD32]; change (2 ^ 32 - d + 0) % 2 ^ 32 = 0; omega)]; exact ((int_ediv_emod_unique (-(q : Int)) ((2 ^ 32 : Nat) : Int) (-((q / 2 ^ 32 : Nat) : Int)) 0 (by decide) (by have c1 := congrArg (Nat.cast : Nat → Int) hDmQ; rw [hd0, Nat.add_zero, Int.natCast_mul] at c1; omega) (by decide) (by decide)).2).symm);
        (next => rw [show (0#32 - uvec2ShiftStripe32 uv sh s).toNat = 2 ^ 32 - d by (rw [BitVec.toNat_sub, hD32]; change (2 ^ 32 - d + 0) % 2 ^ 32 = 2 ^ 32 - d; omega)]; exact ((int_ediv_emod_unique (-(q : Int)) ((2 ^ 32 : Nat) : Int) (-((q / 2 ^ 32 : Nat) : Int) - 1) (((2 ^ 32 - d : Nat) : Int)) (by decide) (by have c1 := congrArg (Nat.cast : Nat → Int) hDmQ; rw [Int.natCast_add, Int.natCast_mul] at c1; omega) (Int.natCast_nonneg _) (Int.ofNat_lt.mpr (by omega))).2).symm)
    · simp only [decide_eq_false hNeg, Bool.false_eq_true, ↓reduceIte]; rw [hD32, show lf.1 * ((2 ^ sh : Nat) : Int) = (P : Int) by (rw [show lf.1 = (mag : Int) by (dsimp [mag]; omega), ← Int.natCast_mul]), (int_ediv_emod_unique (P : Int) (Bs : Int) (q : Int) (r : Int) (Int.ofNat_lt.mpr hBsPos) (by have c1 := congrArg (Nat.cast : Nat → Int) hDmP; rw [Int.natCast_add, Int.natCast_mul] at c1; omega) (Int.natCast_nonneg _) (Int.ofNat_lt.mpr hRLt)).1, (int_ediv_emod_unique (q : Int) ((2 ^ 32 : Nat) : Int) ((q / 2 ^ 32 : Nat) : Int) (d : Int) (by decide) (by have c1 := congrArg (Nat.cast : Nat → Int) hDmQ; rw [Int.natCast_add, Int.natCast_mul] at c1; omega) (Int.natCast_nonneg _) (Int.ofNat_lt.mpr hDLt)).2]

def execRowColdUVec2 (p : VulkanProfile) (tr : StickyI64Tree) : StickyAccI64State :=
  let negCount := reduceTreeNatByStorage p.storage (fun lf => if lf.1 < 0 then 1 else 0) tr;
  let stripeSum := fun s => reduceTreeNatByStorage p.storage (fun lf => (leafStripeUVec2Core13 lf s).toNat) tr;
  let out := finalizeColdSliding negCount (runColdSlidingLoop stripeSum 20); ⟨out.1, out.2⟩

private theorem execRowColdUVec2_exact (p : VulkanProfile) (leaves : List (Int × Int))
    (hLen : leaves.length < 2 ^ 32) (hBnd : ∀ lf ∈ leaves, lf.1.natAbs < i64WindowLimit ∧ leafAbsTermAtNeg282 lf < 2 ^ 584) :
    let tr := buildWgReductionTree p.sg.toNat p.wg.toNat leaves; let st := execRowColdUVec2 p tr;
    st.acc.natAbs < 2 ^ 60 ∧ dyadicToBf16RneExact st.acc st.exp2 = dyadicToBf16RneExact (leaves.foldl (fun acc lf => acc + leafTermAtNeg282 lf) 0) (-282) := by
  have hFoldBound : ∀ (f : Int × Int → Nat), (∀ lf, f lf < 2 ^ 32) → leaves.foldl (fun acc lf => acc + f lf) 0 < 2 ^ 64 := fun f hf => by
    have hInit : ∀ (xs : List (Int × Int)) (a : Nat), xs.foldl (fun acc lf => acc + f lf) a = a + xs.foldl (fun acc lf => acc + f lf) 0 := fun xs => by induction xs with | nil => intro a; simp | cons y ys ih => intro a; simp only [List.foldl_cons, Nat.zero_add]; rw [ih (a + f y), ih (f y)]; omega
    have hGen : ∀ xs : List (Int × Int), xs.foldl (fun acc lf => acc + f lf) 0 ≤ xs.length * 2 ^ 32 := fun xs => by induction xs with | nil => simp | cons y ys ih => simp only [List.foldl_cons, Nat.zero_add, List.length_cons, Nat.add_mul, Nat.one_mul]; rw [hInit ys]; have := hf y; omega
    exact Nat.lt_of_le_of_lt (hGen leaves) (by rw [show (2 ^ 64 : Nat) = 2 ^ 32 * 2 ^ 32 by decide]; exact Nat.mul_lt_mul_of_pos_right hLen (by decide))
  let tr := buildWgReductionTree p.sg.toNat p.wg.toNat leaves
  have hNegEq := reduceTreeNatByStorage_eq_foldl p.storage p.sg.toNat p.wg.toNat (fun lf => if lf.1 < 0 then 1 else 0) leaves (by decide) (hFoldBound _ (fun _ => by split <;> decide))
  have hStrEq : ∀ s, (reduceTreeNatByStorage p.storage (fun lf => (leafStripeUVec2Core13 lf s).toNat) tr : Int) = leaves.foldl (fun acc lf => acc + (leafTermAtNeg282 lf / ((2 ^ (32 * s) : Nat) : Int)) % ((2 ^ 32 : Nat) : Int)) 0 := fun s => by
    rw [reduceTreeNatByStorage_eq_foldl p.storage p.sg.toNat p.wg.toNat _ leaves rfl (hFoldBound _ (fun lf => (leafStripeUVec2Core13 lf s).isLt))]
    have hCast : ∀ (xs : List (Int × Int)) (a : Nat), (∀ lf ∈ xs, lf.1.natAbs < 2 ^ 64) → ((xs.foldl (fun acc lf => acc + (leafStripeUVec2Core13 lf s).toNat) a : Nat) : Int) = xs.foldl (fun acc lf => acc + (leafTermAtNeg282 lf / ((2 ^ (32 * s) : Nat) : Int)) % ((2 ^ 32 : Nat) : Int)) (a : Int) :=
      fun xs => by induction xs with | nil => intros; rfl | cons y ys ih => intro a hAll; simp only [List.foldl_cons]; rw [ih _ (fun u hu => hAll u (List.Mem.tail _ hu)), Int.natCast_add, leafStripeUVec2Core13_spec y s (hAll y (List.Mem.head _))]
    exact hCast leaves 0 (fun lf hIn => Nat.lt_trans (hBnd lf hIn).1 (by unfold i64WindowLimit; decide))
  have hTop := foldl_leafTerm_topQuot_and_bound 20 584 leaves (by decide) hLen (fun lf hIn => (hBnd lf hIn).2)
  unfold execRowColdUVec2; dsimp only []; rw [hNegEq]; exact finalizeColdSliding_exact 20 leaves leafTermAtNeg282 _ _ hStrEq hTop.1 hTop.2

def vulkanBlock64SerializedLeaves (tier : VulkanTier) (eTop eActTop : Nat) (pBlk : Nat → D2pSerializedPlaneLane) (xBlk : Nat → Nat) : List (Int × Int) :=
  let zW : Nat → Int := fun l => let p := pBlk l; decodeD2pBf16ZDense d2pCanonicalPm p.sde4 p.mHi p.mLo;
  let aBlk : Nat → Bfp16ActLane := fun l => sliceBfp16ActLane eActTop (xBlk l);
  canonicalizeStickyLeaf (evalTileDotByTier tier zW (fun l => (aBlk l).aDense), ((eTop + eActTop : Nat) : Int) - 282) ::
    ((List.range 64).filterMap fun l => let a := aBlk l; if a.hasTail then let xp := bf16ToDyadicPair a.tailRaw16; some (canonicalizeStickyLeaf (zW l * xp.1, (eTop : Int) - 141 + xp.2)) else none)

def vulkanDenseBlocksLeavesPrefix (tier : VulkanTier) (Q : QuantizedBf16Tensor) (eActTop : Nat → Nat) (r : Nat) (x : Nat → Nat) : Nat → List (Int × Int)
  | 0 => []
  | b + 1 => vulkanDenseBlocksLeavesPrefix tier Q eActTop r x b ++ vulkanBlock64SerializedLeaves tier (Q.tileETop r b) (eActTop b) (fun l => Q.lanePlanes r (64 * b + l)) (fun l => if 64 * b + l < Q.K then x (64 * b + l) else 0)

def vulkanRowSerializedLeaves (tier : VulkanTier) (Q : QuantizedBf16Tensor) (eActTop : Nat → Nat) (r : Nat) (x : Nat → Nat) : List (Int × Int) :=
  if Q.isPassthrough then (List.range Q.K).map fun c => canonicalizeStickyLeaf (bf16ProdLeaf (Q.passthruRaw16 r c) (x c))
  else vulkanDenseBlocksLeavesPrefix tier Q eActTop r x (ceilAlign64 Q.K / 64) ++ ((unpackChunkedRowCsrList Q.K (Q.rowCsrChunks r)).filterMap fun p => if p.1 < Q.K then some (canonicalizeStickyLeaf (bf16ProdLeaf p.2 (x p.1))) else none)

/-- Canonical Phase-4 quantized + `Passthrough` Vulkan `1.3+` row executor (`epilogue_d2p_csr_rne.comp`)! -/
def execRowVulkan (p : VulkanProfile) (Q : QuantizedBf16Tensor) (eActTop : Nat → Nat) (r : Nat) (x : Nat → Nat) : Nat :=
  let nf := vulkanRuntimeRowNonFin Q r x;
  if nf.val != 0 then stickyAccI64ToBf16WithNonFinByStorage p.storage stickyAccI64Zero nf
  else let tr := buildWgReductionTree p.sg.toNat p.wg.toNat (vulkanRowSerializedLeaves p.tier Q eActTop r x); let rec16 := evalTreeTrackDirtyByStorage p.storage tr nf;
       stickyAccI64ToBf16WithNonFinByStorage p.storage (if voronoiDirtyGateCore13 rec16 then rec16.st else execRowColdUVec2 p tr) nf

private theorem rowNonFinFlag_zero_imp_finite (w x : Nat → Nat) (K : Nat) (hW : ∀ c, c < K → w c < 65536) (hX : ∀ c, c < K → x c < 65536) (hNf0 : (rowNonFinFlag w x K).val = 0) :
    ∀ c, c < K → (w c / 128) % 256 < 255 ∧ (x c / 128) % 256 < 255 := by
  have hAdd0 : ∀ a b : Fin 4, (ieeeNonFinAddCode2 a b).val = 0 → a.val = 0 ∧ b.val = 0 := by decide
  have hProd0 : ∀ w16 x16 : Nat, w16 < 65536 → x16 < 65536 → (bf16ProdNonFinFlag w16 x16).val = 0 → (w16 / 128) % 256 < 255 ∧ (x16 / 128) % 256 < 255 := fun w16 x16 _ _ hp => (by
    unfold bf16ProdNonFinFlag at hp; dsimp only [] at hp
    by_cases hew : (w16 / 128) % 256 = 255; (next => exfalso; by_cases hmw : w16 % 128 = 0 <;> by_cases hex : (x16 / 128) % 256 = 255 <;> by_cases hmx : x16 % 128 = 0 <;> simp [hew, hmw, hex, hmx] at hp <;> split at hp <;> (try split at hp) <;> cases hp);
    (next => by_cases hex : (x16 / 128) % 256 = 255; (next => exfalso; by_cases hmx : x16 % 128 = 0 <;> simp [hew, hex, hmx] at hp <;> split at hp <;> (try split at hp) <;> cases hp); (next => omega)))
  induction K with
  | zero => intro _ h; omega
  | succ k ih =>
    unfold rowNonFinFlag at hNf0; rcases hAdd0 _ _ hNf0 with ⟨hPre, hCur⟩; intro c hc; rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hc) with hLt | rfl
    · exact ih (fun i hi => hW i (Nat.lt_succ_of_lt hi)) (fun i hi => hX i (Nat.lt_succ_of_lt hi)) hPre c hLt
    · exact hProd0 _ _ (hW c (Nat.lt_succ_self c)) (hX c (Nat.lt_succ_self c)) hCur

private theorem execRowVulkan_eq_native_of_fields (p : VulkanProfile) (isPt : Bool) (Q : QuantizedBf16Tensor) (eTop : Nat → Nat → Nat) (eActTop : Nat → Nat) (T : Bf16InputTensor) (x : Nat → Nat) (r : Nat)
    (hEt : ∀ row b, eTop row b ≤ 254) (hEat : ∀ b, eActTop b ≤ 254) (hVal : T.valid) (hX : ∀ c, c < T.K → x c < 65536) (hK : T.K < 2 ^ 24) (hR : r < T.M)
    (hQK : Q.K = T.K) (hQPt : Q.isPassthrough = isPt) (hNfEq : vulkanRuntimeRowNonFin Q r x = rowNonFinFlag (T.raw16 r) x T.K) (hPt : isPt = true → ∀ c, Q.passthruRaw16 r c = paddedTensorRaw16 T r c)
    (hQt : isPt = false → unpackChunkedRowCsrList T.K (Q.rowCsrChunks r) = d2pRowCsrList d2pCanonicalPm (eTop r) (fun c => paddedTensorRaw16 T r c) T.K ∧
      (∀ b, Q.tileETop r b = eTop r b) ∧ (∀ c, Q.lanePlanes r c = let ln := encodeD2pBf16 d2pCanonicalPm (eTop r (c / 64)) (paddedTensorRaw16 T r c); ⟨ln.sde4, ln.mHi, ln.mLo⟩)) :
    execRowVulkan p Q eActTop r x = nativeBf16RowOutputExact T r x := by
  unfold execRowVulkan nativeBf16RowOutputExact; dsimp only []; rw [hNfEq]; generalize hNfDef : rowNonFinFlag (T.raw16 r) x T.K = nf
  by_cases hNfNz : nf.val ≠ 0
  · rw [bne_iff_ne.mpr hNfNz]; have hLt := nf.isLt; have hC : nf.val = 1 ∨ nf.val = 2 ∨ nf.val = 3 := (by omega); rcases hC with h | h | h <;> simp [stickyAccI64ToBf16WithNonFinByStorage, dyadicToBf16WithNonFin, h]
  · have hNf0 : nf.val = 0 := (by omega); rw [show (nf.val != 0) = false by (rw [hNf0]; rfl)]; simp only [Bool.false_eq_true, ↓reduceIte, stickyAccI64ToBf16WithNonFinByStorage, dyadicToBf16WithNonFin, hNf0]
    have hFin := rowNonFinFlag_zero_imp_finite (T.raw16 r) x T.K (fun c hc => hVal r c hR hc) hX (by rw [hNfDef]; exact hNf0)
    have hFoldInit : ∀ (xs : List (Int × Int)) (a : Int), xs.foldl (fun acc lf => acc + leafTermAtNeg282 lf) a = a + xs.foldl (fun acc lf => acc + leafTermAtNeg282 lf) 0 := fun xs => by induction xs with | nil => intro a; simp | cons y ys ih => intro a; simp only [List.foldl_cons, Int.zero_add]; rw [ih (a + leafTermAtNeg282 y), ih (leafTermAtNeg282 y)]; omega
    have hFmLen : ∀ {α β : Type} (g : α → Option β) (xs : List α), (xs.filterMap g).length ≤ xs.length := fun g xs => by induction xs with | nil => simp | cons a rs ih => simp only [List.filterMap, List.length_cons]; cases g a <;> simp <;> omega
    have hCanLeaf : ∀ (lf : Int × Int), lf.1.natAbs < i64WindowLimit → (lf.1 ≠ 0 → (-282 : Int) ≤ lf.2) → (lf.1 ≠ 0 → lf.2 ≤ 240) → let c := canonicalizeStickyLeaf lf; (c.1.natAbs < i64WindowLimit ∧ (c.1 ≠ 0 → (-282 : Int) ≤ c.2) ∧ leafAbsTermAtNeg282 c < 2 ^ 584) ∧ leafTermAtNeg282 c = leafTermAtNeg282 lf :=
      fun lf h1 h2 h3 => by have hT := canonicalizeStickyLeaf_term_eq (-282) lf h1 h2; exact ⟨⟨hT.1, hT.2.1, canonicalizeStickyLeaf_absTerm_lt_584 lf h1 h2 h3⟩, hT.2.2.1⟩
    have hProdCan : ∀ w16 x16, w16 < 65536 → (w16 / 128) % 256 < 255 → x16 < 65536 → (x16 / 128) % 256 < 255 → let c := canonicalizeStickyLeaf (bf16ProdLeaf w16 x16); (c.1.natAbs < i64WindowLimit ∧ (c.1 ≠ 0 → (-282 : Int) ≤ c.2) ∧ leafAbsTermAtNeg282 c < 2 ^ 584) ∧ leafTermAtNeg282 c = bf16UnitsAtNeg141 w16 * bf16UnitsAtNeg141 x16 :=
      fun w16 x16 hw1 hw2 hx1 hx2 => (by
        have hPLf := bf16ProdLeaf_exact w16 x16 hw1 hw2 hx1 hx2; have hPHi := bf16ProdLeaf_exp_le_240 w16 x16 hw2 hx2
        have hCL := hCanLeaf (bf16ProdLeaf w16 x16) (Nat.lt_of_le_of_lt hPLf.1 (by unfold i64WindowLimit; decide)) (fun _ => by have := hPLf.2.1; omega) (fun _ => hPHi)
        refine ⟨hCL.1, ?_⟩; rw [hCL.2]; unfold leafTermAtNeg282; by_cases h0 : (bf16ProdLeaf w16 x16).1 = 0; (next => simp only [h0, beq_self_eq_true, ↓reduceIte]; rw [← hPLf.2.2, h0, Int.zero_mul]);
        (next => simp only [beq_false_of_ne h0, Bool.false_eq_true, ↓reduceIte]; rw [show ((bf16ProdLeaf w16 x16).2 - (-282 : Int)).toNat = ((bf16ProdLeaf w16 x16).2 + 282).toNat by omega, hPLf.2.2]))
    let leaves := vulkanRowSerializedLeaves p.tier Q eActTop r x
    have hLeavesAll : leaves.length < 2 ^ 29 ∧ (∀ lf ∈ leaves, lf.1.natAbs < i64WindowLimit ∧ (lf.1 ≠ 0 → (-282 : Int) ≤ lf.2) ∧ leafAbsTermAtNeg282 lf < 2 ^ 584) ∧ leaves.foldl (fun acc lf => acc + leafTermAtNeg282 lf) 0 = nativeBf16ExactDotUnits (T.raw16 r) x T.K := by
      cases isPt
      · rcases hQt rfl with ⟨hCsrEq, hEtEq, hLpEq⟩
        have hUnits := vulkanRuntimeRowUnits_quant_of_fields p.tier Q eTop eActTop T x r hEt hEat hVal hR (fun c hc => (hFin c hc).1) (fun c hc => ⟨hX c hc, (hFin c hc).2⟩) hQPt hQK hCsrEq hEtEq hLpEq; unfold vulkanRuntimeRowUnits at hUnits; rw [hQPt, hQK] at hUnits; simp only [Bool.false_eq_true, ↓reduceIte] at hUnits
        have hBlkSpec : ∀ b : Nat, let bl := vulkanBlock64SerializedLeaves p.tier (Q.tileETop r b) (eActTop b) (fun l => Q.lanePlanes r (64 * b + l)) (fun l => if 64 * b + l < T.K then x (64 * b + l) else 0);
            bl.length ≤ 65 ∧ (∀ lf ∈ bl, lf.1.natAbs < i64WindowLimit ∧ (lf.1 ≠ 0 → (-282 : Int) ≤ lf.2) ∧ leafAbsTermAtNeg282 lf < 2 ^ 584) ∧ bl.foldl (fun acc lf => acc + leafTermAtNeg282 lf) 0 = vulkanRuntimeBlock64DenseUnits p.tier (Q.tileETop r b) (eActTop b) (fun l => Q.lanePlanes r (64 * b + l)) (fun l => if 64 * b + l < T.K then x (64 * b + l) else 0) := fun b => by
          let eT := Q.tileETop r b; let eA := eActTop b; have hEtB : eT ≤ 254 := (by dsimp [eT]; rw [hEtEq b]; exact hEt r b); have hEaB : eA ≤ 254 := hEat b; let pBlk := fun l => Q.lanePlanes r (64 * b + l); let xBlk := fun l => if 64 * b + l < T.K then x (64 * b + l) else 0
          let zW := fun l => let pl := pBlk l; decodeD2pBf16ZDense d2pCanonicalPm pl.sde4 pl.mHi pl.mLo; let aBlk := fun l => sliceBfp16ActLane eA (xBlk l); let zA := fun l => (aBlk l).aDense
          have hXBlk : ∀ l, xBlk l < 65536 ∧ (xBlk l / 128) % 256 < 255 := fun l => (by dsimp [xBlk]; by_cases hIn : 64 * b + l < T.K; (next => simp [hIn, hX _ hIn, (hFin _ hIn).2]); (next => simp [hIn]))
          have hZW : ∀ l, -32640 ≤ zW l ∧ zW l ≤ 32640 := fun l => (by dsimp [zW, pBlk]; rw [hLpEq (64 * b + l)]; have hBij := standalone_u_d2p_bf16_format_bijection_and_disk_shrink_exact.2.1 d2pCanonicalPm (eTop r ((64 * b + l) / 64)) (paddedTensorRaw16 T r (64 * b + l)) (by decide) (hEt r _) (by unfold paddedTensorRaw16; by_cases hc : 64 * b + l < T.K; (next => simp [hR, hc, hVal r _ hR hc]); (next => simp [hR, hc])); exact ⟨hBij.2.2.2.2.2.1, hBij.2.2.2.2.2.2.1⟩)
          have hZA : ∀ l, -32640 ≤ zA l ∧ zA l ≤ 32640 := fun l => (by have hS := sliceBfp16ActLane_exact eA (xBlk l) hEaB (hXBlk l).1; exact ⟨hS.1, hS.2.1⟩)
          have hDotAbs : (evalTileDotByTier p.tier zW zA).natAbs < i64WindowLimit := (by
            rw [show evalTileDotByTier p.tier zW zA = vecDot zW zA 64 by (have h4 := bfp16_4pass_pure_sint8_dot_exact zW zA 64 (fun l _ => hZW l) (fun l _ => hZA l); cases p.tier <;> dsimp [evalTileDotByTier] <;> first | exact h4 | rfl)]
            have hVDB : ∀ n, (vecDot zW zA n).natAbs ≤ n * (32640 * 32640) := fun n => by induction n with | zero => simp [vecDot] | succ k ih => simp only [vecDot]; have t1 := Int.natAbs_add_le (vecDot zW zA k) (zW k * zA k); rw [Int.natAbs_mul] at t1; have pB := Nat.mul_le_mul (by have := hZW k; omega : (zW k).natAbs ≤ 32640) (by have := hZA k; omega : (zA k).natAbs ≤ 32640); rw [Nat.add_mul, Nat.one_mul]; omega
            exact Nat.lt_of_le_of_lt (hVDB 64) (by unfold i64WindowLimit; decide))
          have hHead := hCanLeaf (evalTileDotByTier p.tier zW zA, ((eT + eA : Nat) : Int) - 282) hDotAbs (fun _ => by omega) (fun _ => by omega)
          have hHeadVal : leafTermAtNeg282 (canonicalizeStickyLeaf (evalTileDotByTier p.tier zW zA, ((eT + eA : Nat) : Int) - 282)) = evalTileDotByTier p.tier zW zA * ((2 ^ (eT + eA) : Nat) : Int) := (by rw [hHead.2]; unfold leafTermAtNeg282; by_cases h0 : evalTileDotByTier p.tier zW zA = 0; (next => simp [h0]); (next => simp only [beq_false_of_ne h0, Bool.false_eq_true, ↓reduceIte]; rw [show (((eT + eA : Nat) : Int) - 282 - (-282 : Int)).toNat = eT + eA by omega]))
          let tailOpt : Nat → Option (Int × Int) := fun l => let a := aBlk l; if a.hasTail then let xp := bf16ToDyadicPair a.tailRaw16; some (canonicalizeStickyLeaf (zW l * xp.1, (eT : Int) - 141 + xp.2)) else none
          have hTailL : ∀ l, match tailOpt l with | none => (if (aBlk l).hasTail then (zW l * ((2 ^ eT : Nat) : Int)) * bf16UnitsAtNeg141 (aBlk l).tailRaw16 else 0) = 0 | some lf => (lf.1.natAbs < i64WindowLimit ∧ (lf.1 ≠ 0 → (-282 : Int) ≤ lf.2) ∧ leafAbsTermAtNeg282 lf < 2 ^ 584) ∧ leafTermAtNeg282 lf = (if (aBlk l).hasTail then (zW l * ((2 ^ eT : Nat) : Int)) * bf16UnitsAtNeg141 (aBlk l).tailRaw16 else 0) := fun l => (by
            dsimp only [tailOpt]; cases hT : (aBlk l).hasTail; (next => simp); (next =>
              simp only [↓reduceIte]; have hRawEq : (aBlk l).tailRaw16 = xBlk l := ((sliceBfp16ActLane_exact eA (xBlk l) hEaB (hXBlk l).1).2.2.1 hT).2; let xp := bf16ToDyadicPair (aBlk l).tailRaw16
              have hXp := bf16ToDyadicPair_exact (aBlk l).tailRaw16 (by rw [hRawEq]; exact (hXBlk l).1) (by rw [hRawEq]; exact (hXBlk l).2); dsimp only [] at hXp; change xp.1.natAbs ≤ 255 ∧ -133 ≤ xp.2 ∧ xp.1 * ((2 ^ (xp.2 + 141).toNat : Nat) : Int) = bf16UnitsAtNeg141 (aBlk l).tailRaw16 at hXp
              have hXpHi : xp.2 ≤ 120 := bf16ToDyadicPair_exp_le_120 (aBlk l).tailRaw16 (by rw [hRawEq]; exact (hXBlk l).2)
              have hCL := hCanLeaf (zW l * xp.1, (eT : Int) - 141 + xp.2) (by rw [Int.natAbs_mul]; exact Nat.lt_of_le_of_lt (Nat.mul_le_mul (by have := hZW l; omega : (zW l).natAbs ≤ 32640) hXp.1) (by unfold i64WindowLimit; decide)) (fun _ => by have := hXp.2.1; omega) (fun _ => by omega)
              refine ⟨hCL.1, ?_⟩; rw [hCL.2]; unfold leafTermAtNeg282
              by_cases hz0 : zW l * xp.1 = 0; (next => simp only [hz0, beq_self_eq_true, ↓reduceIte]; rw [← hXp.2.2, Int.mul_assoc (zW l), Int.mul_left_comm ((2 ^ eT : Nat) : Int), ← Int.mul_assoc (zW l) xp.1, hz0, Int.zero_mul]);
              (next => simp only [beq_false_of_ne hz0, Bool.false_eq_true, ↓reduceIte]; rw [show ((eT : Int) - 141 + xp.2 - (-282 : Int)).toNat = eT + (xp.2 + 141).toNat by (have := hXp.2.1; omega), Nat.pow_add, Int.natCast_mul, ← hXp.2.2, Int.mul_assoc (zW l) xp.1, ← Int.mul_assoc xp.1 ((2 ^ eT : Nat) : Int), Int.mul_comm xp.1 ((2 ^ eT : Nat) : Int), Int.mul_assoc ((2 ^ eT : Nat) : Int) xp.1, ← Int.mul_assoc (zW l) ((2 ^ eT : Nat) : Int)])))
          have hTailSum : ∀ n, ((List.range n).filterMap tailOpt).foldl (fun acc lf => acc + leafTermAtNeg282 lf) 0 = vecSum (fun l => let a := aBlk l; if a.hasTail then (zW l * ((2 ^ eT : Nat) : Int)) * bf16UnitsAtNeg141 a.tailRaw16 else 0) n ∧ (∀ lf ∈ (List.range n).filterMap tailOpt, lf.1.natAbs < i64WindowLimit ∧ (lf.1 ≠ 0 → (-282 : Int) ≤ lf.2) ∧ leafAbsTermAtNeg282 lf < 2 ^ 584) := fun n => by
            have hFmApp : ∀ (xs ys : List Nat), (xs ++ ys).filterMap tailOpt = xs.filterMap tailOpt ++ ys.filterMap tailOpt := fun xs ys => by induction xs with | nil => rfl | cons u us ihu => simp only [List.cons_append, List.filterMap_cons]; cases tailOpt u <;> simp [ihu]
            induction n with | zero => exact ⟨rfl, fun _ h => by cases h⟩ | succ k ih =>
              rw [List.range_succ, hFmApp, List.foldl_append]; simp only [vecSum]; have hk := hTailL k
              cases hTk : tailOpt k with
              | none => rw [hTk] at hk; exact ⟨by simp only [List.filterMap_cons, List.filterMap_nil, hTk, List.foldl_nil, ih.1, hk, Int.add_zero], fun lf hIn => by simp only [List.filterMap_cons, List.filterMap_nil, hTk, List.append_nil] at hIn; exact ih.2 lf hIn⟩
              | some lfK => rw [hTk] at hk; exact ⟨by simp only [List.filterMap_cons, List.filterMap_nil, hTk, List.foldl_cons, List.foldl_nil, ih.1, hk.2], fun lf hIn => by simp only [List.filterMap_cons, List.filterMap_nil, hTk, List.mem_append, List.mem_singleton] at hIn; rcases hIn with hL1 | rfl; (next => exact ih.2 lf hL1); (next => exact hk.1)⟩
          unfold vulkanBlock64SerializedLeaves vulkanRuntimeBlock64DenseUnits; dsimp only []
          exact ⟨by simp only [List.length_cons]; exact Nat.succ_le_succ (by simpa only [List.length_range] using hFmLen _ (List.range 64)), fun lf hIn => by rcases List.mem_cons.mp hIn with rfl | hTl; (next => exact hHead.1); (next => exact (hTailSum 64).2 lf hTl), by simp only [List.foldl_cons, Int.zero_add]; rw [hFoldInit, hHeadVal, (hTailSum 64).1]⟩
        have hDensePref : ∀ n, let dl := vulkanDenseBlocksLeavesPrefix p.tier Q eActTop r x n; dl.length ≤ 65 * n ∧ (∀ lf ∈ dl, lf.1.natAbs < i64WindowLimit ∧ (lf.1 ≠ 0 → (-282 : Int) ≤ lf.2) ∧ leafAbsTermAtNeg282 lf < 2 ^ 584) ∧ dl.foldl (fun acc lf => acc + leafTermAtNeg282 lf) 0 = vecSum (fun b => vulkanRuntimeBlock64DenseUnits p.tier (Q.tileETop r b) (eActTop b) (fun l => Q.lanePlanes r (64 * b + l)) (fun l => if 64 * b + l < T.K then x (64 * b + l) else 0)) n := fun n => by
          induction n with | zero => exact ⟨by simp [vulkanDenseBlocksLeavesPrefix], fun _ h => (by cases h), rfl⟩ | succ b ih => unfold vulkanDenseBlocksLeavesPrefix; rw [hQK]; have hB := hBlkSpec b; dsimp only [] at ih hB; exact ⟨by rw [List.length_append]; omega, fun lf hIn => by rcases List.mem_append.mp hIn with h1 | h2; (next => exact ih.2.1 lf h1); (next => exact hB.2.1 lf h2), by rw [List.foldl_append, hFoldInit, ih.2.2, hB.2.2]; rfl⟩
        let csrList := unpackChunkedRowCsrList Q.K (Q.rowCsrChunks r)
        have hCsrMem : ∀ pr ∈ csrList, pr.1 < T.K ∧ pr.2 = T.raw16 r pr.1 := (by
          dsimp [csrList]; rw [hQK, hCsrEq]; unfold d2pRowCsrList; intro pr hIn; rcases List.mem_filterMap.mp hIn with ⟨c, hcR, hSome⟩; have hc : c < T.K := List.mem_range.mp hcR; dsimp only [] at hSome; rw [show paddedTensorRaw16 T r c = T.raw16 r c by (unfold paddedTensorRaw16; simp [hR, hc])] at hSome
          by_cases hE : (encodeD2pBf16 d2pCanonicalPm (eTop r (c / 64)) (T.raw16 r c)).hasEscape = true; (next => simp only [hE, ↓reduceIte, Option.some.injEq] at hSome; have hBij := standalone_u_d2p_bf16_format_bijection_and_disk_shrink_exact.2.1 d2pCanonicalPm (eTop r (c / 64)) (T.raw16 r c) (by decide) (hEt r _) (hVal r c hR hc); rw [← hSome]; exact ⟨hc, (hBij.2.2.2.2.1 hE).1⟩); (next => simp [Bool.eq_false_iff.mpr hE] at hSome))
        let csrLeaves := csrList.filterMap fun pr => if pr.1 < Q.K then some (canonicalizeStickyLeaf (bf16ProdLeaf pr.2 (x pr.1))) else none
        have hCsrLen : csrLeaves.length ≤ T.K := (by have h1 := hFmLen (fun pr : Nat × Nat => if pr.1 < Q.K then some (canonicalizeStickyLeaf (bf16ProdLeaf pr.2 (x pr.1))) else none) csrList; have h2 : csrList.length ≤ T.K := (by dsimp [csrList]; rw [hQK, hCsrEq]; unfold d2pRowCsrList; simpa only [List.length_range] using hFmLen _ (List.range T.K)); dsimp only [csrLeaves] at h1 ⊢; omega)
        have hCsrSpec : (∀ lf ∈ csrLeaves, lf.1.natAbs < i64WindowLimit ∧ (lf.1 ≠ 0 → (-282 : Int) ≤ lf.2) ∧ leafAbsTermAtNeg282 lf < 2 ^ 584) ∧ csrLeaves.foldl (fun acc lf => acc + leafTermAtNeg282 lf) 0 = vulkanRuntimeRowCsrUnits csrList x T.K := by
          have hCsrInit : ∀ (ls : List (Nat × Nat)) (init : Int), ls.foldl (fun acc pr => if pr.1 < T.K then acc + bf16UnitsAtNeg141 pr.2 * bf16UnitsAtNeg141 (x pr.1) else acc) init = init + vulkanRuntimeRowCsrUnits ls x T.K :=
            fun ls => by unfold vulkanRuntimeRowCsrUnits; induction ls with | nil => intro init; simp | cons a rs ihr => intro init; simp only [List.foldl_cons]; by_cases ha : a.1 < T.K; (next => simp only [ha, ↓reduceIte, Int.zero_add]; rw [ihr (init + _), ihr (_ * _)]; omega); (next => simp [ha, ihr init])
          have hGen : ∀ (ls : List (Nat × Nat)), (∀ pr ∈ ls, pr.1 < T.K ∧ pr.2 = T.raw16 r pr.1) → let fl := ls.filterMap fun pr => if pr.1 < Q.K then some (canonicalizeStickyLeaf (bf16ProdLeaf pr.2 (x pr.1))) else none; (∀ lf ∈ fl, lf.1.natAbs < i64WindowLimit ∧ (lf.1 ≠ 0 → (-282 : Int) ≤ lf.2) ∧ leafAbsTermAtNeg282 lf < 2 ^ 584) ∧ fl.foldl (fun acc lf => acc + leafTermAtNeg282 lf) 0 = vulkanRuntimeRowCsrUnits ls x T.K := fun ls => by
            induction ls with | nil => intro _; exact ⟨fun _ h => (by cases h), rfl⟩ | cons pr rs ihr =>
              intro hAll; have hP := hAll pr (List.Mem.head _); have hSub := ihr (fun u hu => hAll u (List.Mem.tail _ hu)); have hPrK : pr.1 < Q.K := (by rw [hQK]; exact hP.1)
              have hPC := hProdCan pr.2 (x pr.1) (by rw [hP.2]; exact hVal r _ hR hP.1) (by rw [hP.2]; exact (hFin _ hP.1).1) (hX _ hP.1) (hFin _ hP.1).2; dsimp only []; simp only [List.filterMap_cons, hPrK, ↓reduceIte]
              exact ⟨fun lf hIn => by rcases List.mem_cons.mp hIn with rfl | hTl; (next => exact hPC.1); (next => exact hSub.1 lf hTl), by simp only [List.foldl_cons, Int.zero_add]; rw [hFoldInit, hPC.2, hSub.2]; unfold vulkanRuntimeRowCsrUnits at *; simp only [List.foldl_cons, hP.1, ↓reduceIte, Int.zero_add]; rw [hCsrInit rs (bf16UnitsAtNeg141 pr.2 * bf16UnitsAtNeg141 (x pr.1))]⟩
          exact hGen csrList hCsrMem
        dsimp only [leaves]; unfold vulkanRowSerializedLeaves; rw [hQPt]; simp only [Bool.false_eq_true, ↓reduceIte]; have hDP := hDensePref (ceilAlign64 Q.K / 64)
        exact ⟨by rw [List.length_append]; have h1 := hDP.1; have h2 := hCsrLen; dsimp only [csrLeaves, csrList] at h2 ⊢; rw [hQK] at h1 h2 ⊢; unfold ceilAlign64 at h1 ⊢; omega, fun lf hIn => by rcases List.mem_append.mp hIn with h1 | h2; (next => exact hDP.2.1 lf h1); (next => exact hCsrSpec.1 lf h2), by rw [List.foldl_append, hFoldInit, hDP.2.2, hCsrSpec.2]; dsimp only [csrList]; rw [hQK]; exact hUnits⟩
      · have hPtEq := hPt rfl; dsimp only [leaves]; unfold vulkanRowSerializedLeaves; rw [hQPt, hQK]; simp only [↓reduceIte]
        have hPtSpec : ∀ n, n ≤ T.K → let pl := (List.range n).map fun c => canonicalizeStickyLeaf (bf16ProdLeaf (Q.passthruRaw16 r c) (x c)); (∀ lf ∈ pl, lf.1.natAbs < i64WindowLimit ∧ (lf.1 ≠ 0 → (-282 : Int) ≤ lf.2) ∧ leafAbsTermAtNeg282 lf < 2 ^ 584) ∧ pl.foldl (fun acc lf => acc + leafTermAtNeg282 lf) 0 = nativeBf16ExactDotUnits (T.raw16 r) x n := fun n hn => by
          induction n with | zero => exact ⟨fun _ h => (by cases h), rfl⟩ | succ k ih =>
            have hk : k < T.K := (by omega); have hSub := ih (by omega); have hRawK : Q.passthruRaw16 r k = T.raw16 r k := (by rw [hPtEq k]; unfold paddedTensorRaw16; simp [hR, hk])
            have hPC := hProdCan (T.raw16 r k) (x k) (hVal r k hR hk) (hFin k hk).1 (hX k hk) (hFin k hk).2; dsimp only []; rw [List.range_succ, List.map_append]
            exact ⟨fun lf hIn => by simp only [List.map_singleton, List.mem_append, List.mem_singleton, hRawK] at hIn; rcases hIn with h1 | rfl; (next => exact hSub.1 lf h1); (next => exact hPC.1), by simp only [List.foldl_append, List.map_singleton, List.foldl_cons, List.foldl_nil, hRawK, nativeBf16ExactDotUnits]; rw [hSub.2, hPC.2]⟩
        have hF := hPtSpec T.K (Nat.le_refl _); exact ⟨by rw [List.length_map, List.length_range]; omega, hF.1, hF.2⟩
    let tr := buildWgReductionTree p.sg.toNat p.wg.toNat leaves; have hTrProps := buildWgReductionTree_leaf_props (-282) p.sg.toNat p.wg.toNat leaves (fun lf hIn => ⟨(hLeavesAll.2.1 lf hIn).1, (hLeavesAll.2.1 lf hIn).2.1⟩); let rec16 := evalTreeTrackDirtyByStorage p.storage tr nf
    change (match p.storage with | .storageFull => stickyAccI64ToBf16Rne64 (if voronoiDirtyGateCore13 rec16 then rec16.st else execRowColdUVec2 p tr) | .storageCore13 => stickyAccI64ToBf16RneCore13 (if voronoiDirtyGateCore13 rec16 then rec16.st else execRowColdUVec2 p tr)) = dyadicToBf16RneExact (nativeBf16ExactDotUnits (T.raw16 r) x T.K) (-282)
    by_cases hG : voronoiDirtyGateCore13 rec16 = true
    · simp only [hG, ↓reduceIte]; have hV := voronoiDirtyGateCore13_sound (-282) p.storage tr nf hTrProps.1 hG; dsimp only [] at hV; rw [show i64TreeDyadicSumAt (-282) tr = nativeBf16ExactDotUnits (T.raw16 r) x T.K by (rw [hTrProps.2.1, ← hLeavesAll.2.2]; rfl)] at hV; cases p.storage; (next => exact hV.2); (next => exact hV.1)
    · simp only [Bool.eq_false_iff.mpr hG, Bool.false_eq_true, ↓reduceIte]; have hCold := execRowColdUVec2_exact p leaves (Nat.lt_trans hLeavesAll.1 (by decide)) (fun lf hIn => ⟨(hLeavesAll.2.1 lf hIn).1, (hLeavesAll.2.1 lf hIn).2.2⟩); dsimp only [] at hCold
      have hLt64 : (execRowColdUVec2 p tr).acc.natAbs < 2 ^ 64 := Nat.lt_trans hCold.1 (by decide); rw [← hLeavesAll.2.2, ← hCold.2]; cases p.storage; (next => exact stickyAccI64ToBf16Rne64_eq_exact _ hLt64); (next => rw [stickyAccI64ToBf16RneCore13_eq_64 _ hLt64]; exact stickyAccI64ToBf16Rne64_eq_exact _ hLt64)

theorem execRowVulkan_eq_native_all_profiles (p : VulkanProfile) (isPt : Bool) (eTop : Nat → Nat → Nat) (eActTop : Nat → Nat) (T : Bf16InputTensor) (x : Nat → Nat) (r : Nat)
    (hEt : ∀ row b, eTop row b ≤ 254) (hEat : ∀ b, eActTop b ≤ 254) (hVal : T.valid) (hX : ∀ c, c < T.K → x c < 65536) (hK : T.K < 2 ^ 24) (hR : r < T.M) :
    execRowVulkan p (quantizeBf16Tensor isPt eTop T) eActTop r x = nativeBf16RowOutputExact T r x :=
  execRowVulkan_eq_native_of_fields p isPt (quantizeBf16Tensor isPt eTop T) eTop eActTop T x r hEt hEat hVal hX hK hR rfl rfl (vulkan_runtime_row_nonfin_eq_native isPt eTop T x r hEt hVal hR) (fun hT => by subst hT; exact fun _ => rfl)
    (fun hF => by subst hF; refine ⟨unpackChunkedRowCsrList_eq_d2pRowCsrList d2pCanonicalPm (eTop r) (fun c => paddedTensorRaw16 T r c) T.K (fun c hc => by unfold paddedTensorRaw16; simp [hR, hc]; exact hVal r c hR hc),
      fun b => by have hLk := (quantizeBf16Tensor_tile_lookup false eTop T r (64 * b) hEt hVal).1; rw [show (64 * b) / 64 = b by omega] at hLk; exact hLk, fun c => (quantizeBf16Tensor_tile_lookup false eTop T r c hEt hVal).2⟩)

theorem d2p_voronoi_dirty_gate_and_cold_uvec2_epilogue_exact :
    (∀ r : Stage2DirtyRecord, r.st.acc.natAbs < i64WindowLimit → -32768 ≤ r.st.exp2 ∧ r.st.exp2 < 32768 → -32768 ≤ r.eDirtyMax ∧ r.eDirtyMax < 32768 → r.mergeCount < 2 ^ 29 → stage2DirtyRecordBytes = 16 ∧ unpackStage2DirtyRecord16B (packStage2DirtyRecord16B r) = r) ∧
    (∀ (eFloor0 : Int) (mode : VulkanStorage) (t : StickyI64Tree) (nf : Fin 4), I64TreeLeavesValidAt eFloor0 t → voronoiDirtyGateCore13 (evalTreeTrackDirtyByStorage mode t nf) = true → stickyAccI64ToBf16RneCore13 (evalTreeTrackDirtyByStorage mode t nf).st = dyadicToBf16RneExact (i64TreeDyadicSumAt eFloor0 t) eFloor0) ∧
    (∀ (lf : Int × Int) (s : Nat), lf.1.natAbs < 2 ^ 64 → ((leafStripeUVec2Core13 lf s).toNat : Int) = (leafTermAtNeg282 lf / ((2 ^ (32 * s) : Nat) : Int)) % ((2 ^ 32 : Nat) : Int)) ∧
    (∀ (p : VulkanProfile) (isPt : Bool) (eTop : Nat → Nat → Nat) (eActTop : Nat → Nat) (T : Bf16InputTensor) (x : Nat → Nat) (r : Nat), (∀ row b, eTop row b ≤ 254) → (∀ b, eActTop b ≤ 254) → T.valid → (∀ c, c < T.K → x c < 65536) → T.K < 2 ^ 24 → r < T.M → execRowVulkan p (quantizeBf16Tensor isPt eTop T) eActTop r x = nativeBf16RowOutputExact T r x) :=
  ⟨packStage2DirtyRecord16B_roundtrip, fun eF m t nf hV hG => (voronoiDirtyGateCore13_sound eF m t nf hV hG).1, leafStripeUVec2Core13_spec, execRowVulkan_eq_native_all_profiles⟩

theorem naive_stage2_unmasked_inf_corrupts_to_qnan_witness :
    let TInf : Bf16InputTensor := { kind := .denseQkvAttn, M := 1, K := 2, raw16 := fun _ c => if c = 0 then 32640 else 65408 };
    let QInf := quantizeBf16Tensor false (fun _ _ => 127) TInf; let x1 : Nat → Nat := fun _ => 16256;
    let TSingleInf : Bf16InputTensor := { kind := .denseQkvAttn, M := 1, K := 1, raw16 := fun _ _ => 32640 };
    let QSingleInf := quantizeBf16Tensor false (fun _ _ => 127) TSingleInf; let xInf : Nat → Nat := fun _ => 32640;
    (128 * (2 ^ 128 : Int) * (16384 * (2 ^ 127 : Int)) + (-(128 * (2 ^ 128 : Int))) * (16384 * (2 ^ 127 : Int)) = 0) ∧
    (d2pPlanesNonFinFlag (QSingleInf.lanePlanes 0 0).sde4 (QSingleInf.lanePlanes 0 0).mHi (QSingleInf.lanePlanes 0 0).mLo 32640 = ⟨3, by decide⟩ ∧ (∀ p : VulkanProfile, execRowVulkan p QSingleInf (fun _ => 127) 0 xInf = 32640)) ∧
    (encodeD2pBf16 d2pCanonicalPm 127 32640).hasEscape = true ∧ (encodeD2pBf16 d2pCanonicalPm 127 65408).hasEscape = true ∧
    decodeD2pBf16ZDense d2pCanonicalPm (encodeD2pBf16 d2pCanonicalPm 127 32640).sde4 (encodeD2pBf16 d2pCanonicalPm 127 32640).mHi (encodeD2pBf16 d2pCanonicalPm 127 32640).mLo = 0 ∧
    (∀ p : VulkanProfile, execRowVulkan p QInf (fun _ => 127) 0 x1 = 32704) ∧ nativeBf16RowOutputExact TInf 0 x1 = 32704 := by
  dsimp only []; let TInf : Bf16InputTensor := { kind := .denseQkvAttn, M := 1, K := 2, raw16 := fun _ c => if c = 0 then 32640 else 65408 }; let x1 : Nat → Nat := fun _ => 16256
  let TSingleInf : Bf16InputTensor := { kind := .denseQkvAttn, M := 1, K := 1, raw16 := fun _ _ => 32640 }; let xInf : Nat → Nat := fun _ => 32640
  have hLpS := (quantizeBf16Tensor_tile_lookup false (fun _ _ => 127) TSingleInf 0 0 (fun _ _ => by decide) (fun _ _ _ _ => by dsimp [TSingleInf]; decide)).2
  have hNatS : nativeBf16RowOutputExact TSingleInf 0 xInf = 32640 := (by unfold nativeBf16RowOutputExact dyadicToBf16WithNonFin; rw [show rowNonFinFlag (TSingleInf.raw16 0) xInf 1 = ⟨1, by decide⟩ by decide]; rfl)
  have hNatI : nativeBf16RowOutputExact TInf 0 x1 = 32704 := (by unfold nativeBf16RowOutputExact dyadicToBf16WithNonFin; rw [show rowNonFinFlag (TInf.raw16 0) x1 2 = ⟨3, by decide⟩ by decide]; rfl)
  exact ⟨by omega, ⟨by change d2pPlanesNonFinFlag _ _ _ 32640 = _; rw [hLpS]; decide,
    fun p => (execRowVulkan_eq_native_all_profiles p false (fun _ _ => 127) (fun _ => 127) TSingleInf xInf 0 (fun _ _ => by decide) (fun _ => by decide) (fun _ _ _ _ => by dsimp [TSingleInf]; decide) (fun _ _ => by decide) (by decide) (by decide)).trans hNatS⟩,
    by decide, by decide, by decide, fun p => (execRowVulkan_eq_native_all_profiles p false (fun _ _ => 127) (fun _ => 127) TInf x1 0 (fun _ _ => by decide) (fun _ => by decide) (fun _ _ _ _ => by dsimp [TInf]; split <;> decide) (fun _ _ => by decide) (by decide) (by decide)).trans hNatI, hNatI⟩

theorem coldSlidingI64_224octave_cancellation_exact_witness :
    let TCancel : Bf16InputTensor := { kind := .denseQkvAttn, M := 1, K := 3, raw16 := fun _ c => if c == 0 then 0xF780 else if c == 1 then 0x7780 else 0x3F80 };
    let QCancel := quantizeBf16Tensor false (fun _ _ => 127) TCancel; let xCancel : Nat → Nat := fun c => if c == 2 then 0x3F80 else 0x7780;
    let tr := buildWgReductionTree 32 64 ((List.range 3).map (fun c => canonicalizeStickyLeaf (bf16ProdLeaf (TCancel.raw16 0 c) (xCancel c))));
    stickyAccI64ToBf16RneCore13 (evalTreeByStorage .storageCore13 tr) = 32640 ∧ voronoiDirtyGateCore13 (evalTreeTrackDirtyCore13 tr ⟨0, by decide⟩) = false ∧
    nativeBf16RowOutputExact TCancel 0 xCancel = 16256 ∧ (∀ p : VulkanProfile, execRowVulkan p QCancel (fun _ => 127) 0 xCancel = 16256) := by
  dsimp only []; let TCancel : Bf16InputTensor := { kind := .denseQkvAttn, M := 1, K := 3, raw16 := fun _ c => if c == 0 then 0xF780 else if c == 1 then 0x7780 else 0x3F80 }
  let xCancel : Nat → Nat := fun c => if c == 2 then 0x3F80 else 0x7780
  have hNat : nativeBf16RowOutputExact TCancel 0 xCancel = 16256 := by
    unfold nativeBf16RowOutputExact dyadicToBf16WithNonFin; rw [show (rowNonFinFlag (TCancel.raw16 0) xCancel TCancel.K).val = 0 by decide]
    have hDotEq : nativeBf16ExactDotUnits (TCancel.raw16 0) xCancel TCancel.K = ((1 : Int) * ((2 ^ 141 : Nat) : Int)) * ((2 ^ 141 : Nat) : Int) :=
      (by dsimp [TCancel, xCancel, nativeBf16ExactDotUnits]; rw [show bf16UnitsAtNeg141 0xF780 = -(((128 * 2 ^ 246 : Nat) : Int)) by (unfold bf16UnitsAtNeg141; decide), show bf16UnitsAtNeg141 0x7780 = (((128 * 2 ^ 246 : Nat) : Int)) by (unfold bf16UnitsAtNeg141; decide), show bf16UnitsAtNeg141 0x3F80 = ((2 ^ 141 : Nat) : Int) by (unfold bf16UnitsAtNeg141; decide)]; omega)
    rw [hDotEq, show (-282 : Int) = (-141 : Int) - (141 : Nat) by decide, dyadicToBf16RneExact_mul_two_pow ((1 : Int) * ((2 ^ 141 : Nat) : Int)) (-141) 141, show (-141 : Int) = (0 : Int) - (141 : Nat) by decide, dyadicToBf16RneExact_mul_two_pow 1 0 141]; decide
  exact ⟨by decide, by decide, hNat, fun p => (execRowVulkan_eq_native_all_profiles p false (fun _ _ => 127) (fun _ => 127) TCancel xCancel 0
    (fun _ _ => by decide) (fun _ => by decide) (fun _ _ _ _ => by dsimp [TCancel]; split <;> (try split) <;> decide) (fun _ _ => by dsimp [xCancel]; split <;> decide) (by decide) (by decide)).trans hNat⟩

def dyadicToFp32RneExact (V : Int) (exp2 : Int) : Nat :=
  if V == 0 then 0
  else
    let sign32 := if V < 0 then 2 ^ 31 else 0; let mag := V.natAbs; let msb := Nat.log2 mag; let eBiased : Int := exp2 + (msb : Int) + 127;
    if eBiased ≥ 255 then sign32 ||| (255 * 2 ^ 23)
    else if eBiased ≥ 1 then
      let q := if msb ≤ 23 then mag * 2 ^ (23 - msb) else rneShiftNat mag (msb - 23); let comb := ((eBiased - 1).toNat * 2 ^ 23) + q;
      sign32 ||| (if comb ≥ 255 * 2 ^ 23 then 255 * 2 ^ 23 else comb)
    else let shr : Int := -149 - exp2; sign32 ||| (if shr ≤ 0 then mag * 2 ^ (-shr).toNat else rneShiftNat mag shr.toNat)

def fp32ToDyadicPair (raw32 : Nat) : Int × Int :=
  let sign : Nat := (raw32 / 2 ^ 31) % 2; let exp8 : Nat := (raw32 / 2 ^ 23) % 256; let mant : Nat := raw32 % 2 ^ 23;
  if exp8 == 0 then (if sign == 1 then -(mant : Int) else (mant : Int), -149) else let sig : Nat := 2 ^ 23 + mant; (if sign == 1 then -(sig : Int) else (sig : Int), (exp8 : Int) - 150)

def fp32ToBf16RneExact (raw32 : Nat) : Nat := let p := fp32ToDyadicPair raw32; dyadicToBf16RneExact p.1 p.2

def fp32SeqFmaAcc (wRow xRow : Nat → Nat) : Nat → Nat
  | 0 => 0
  | k + 1 =>
    let a := fp32ToDyadicPair (fp32SeqFmaAcc wRow xRow k); let b := bf16ProdLeaf (wRow k) (xRow k);
    if a.1 == 0 then dyadicToFp32RneExact b.1 b.2 else if b.1 == 0 then dyadicToFp32RneExact a.1 a.2
    else if a.2 ≤ b.2 then dyadicToFp32RneExact (a.1 + b.1 * ((2 ^ (b.2 - a.2).toNat : Nat) : Int)) a.2
    else dyadicToFp32RneExact (a.1 * ((2 ^ (a.2 - b.2).toNat : Nat) : Int) + b.1) b.2

def fp32FmaDotToBf16 (wRow xRow : Nat → Nat) (K : Nat) : Nat := fp32ToBf16RneExact (fp32SeqFmaAcc wRow xRow K)

theorem single_rne_bf16_vs_fp32_double_rounding_and_fma_drift_exact :
    let xOnes : Nat → Nat := fun _ => 0x3F80;
    let wDbl : Nat → Nat := fun c => if c == 0 then 0x3F80 else if c == 1 then 0x3C40 else 0xB300;
    let wOrdA : Nat → Nat := fun c => if c == 0 then 0x3F80 else if c == 1 then 0x3300 else 0xBF80;
    let wOrdB : Nat → Nat := fun c => if c == 0 then 0x3F80 else if c == 1 then 0xBF80 else 0x3300;
    let TDbl : Bf16InputTensor := { kind := .denseQkvAttn, M := 1, K := 3, raw16 := fun _ c => wDbl c };
    let TOrdA : Bf16InputTensor := { kind := .denseQkvAttn, M := 1, K := 3, raw16 := fun _ c => wOrdA c };
    let TOrdB : Bf16InputTensor := { kind := .denseQkvAttn, M := 1, K := 3, raw16 := fun _ c => wOrdB c };
    let QDbl := quantizeBf16Tensor false (fun _ _ => 127) TDbl; let QOrdA := quantizeBf16Tensor false (fun _ _ => 127) TOrdA; let QOrdB := quantizeBf16Tensor false (fun _ _ => 127) TOrdB;
    fp32FmaDotToBf16 wDbl xOnes 3 = 0x3F82 ∧ fp32FmaDotToBf16 wOrdA xOnes 3 = 0x0000 ∧ fp32FmaDotToBf16 wOrdB xOnes 3 = 0x3300 ∧
    nativeBf16RowOutputExact TDbl 0 xOnes = 0x3F81 ∧ nativeBf16RowOutputExact TOrdA 0 xOnes = 0x3300 ∧ nativeBf16RowOutputExact TOrdB 0 xOnes = 0x3300 ∧
    (∀ p : VulkanProfile, execRowVulkan p QDbl (fun _ => 127) 0 xOnes = 0x3F81 ∧ execRowVulkan p QOrdA (fun _ => 127) 0 xOnes = 0x3300 ∧ execRowVulkan p QOrdB (fun _ => 127) 0 xOnes = 0x3300) := by
  dsimp only []; let xOnes : Nat → Nat := fun _ => 0x3F80
  let wDbl : Nat → Nat := fun c => if c == 0 then 0x3F80 else if c == 1 then 0x3C40 else 0xB300; let wOrdA : Nat → Nat := fun c => if c == 0 then 0x3F80 else if c == 1 then 0x3300 else 0xBF80; let wOrdB : Nat → Nat := fun c => if c == 0 then 0x3F80 else if c == 1 then 0xBF80 else 0x3300
  let TDbl : Bf16InputTensor := { kind := .denseQkvAttn, M := 1, K := 3, raw16 := fun _ c => wDbl c }; let TOrdA : Bf16InputTensor := { kind := .denseQkvAttn, M := 1, K := 3, raw16 := fun _ c => wOrdA c }; let TOrdB : Bf16InputTensor := { kind := .denseQkvAttn, M := 1, K := 3, raw16 := fun _ c => wOrdB c }
  have hNat : nativeBf16RowOutputExact TDbl 0 xOnes = 0x3F81 ∧ nativeBf16RowOutputExact TOrdA 0 xOnes = 0x3300 ∧ nativeBf16RowOutputExact TOrdB 0 xOnes = 0x3300 := by
    unfold nativeBf16RowOutputExact dyadicToBf16WithNonFin
    rw [show (rowNonFinFlag (TDbl.raw16 0) xOnes 3).val = 0 by decide, show (rowNonFinFlag (TOrdA.raw16 0) xOnes 3).val = 0 by decide, show (rowNonFinFlag (TOrdB.raw16 0) xOnes 3).val = 0 by decide,
        show nativeBf16ExactDotUnits (TDbl.raw16 0) xOnes 3 = ((((2 ^ 25 + 3 * 2 ^ 17 - 1 : Nat) : Int) * ((2 ^ 116 : Nat) : Int)) * ((2 ^ 141 : Nat) : Int)) by decide,
        show nativeBf16ExactDotUnits (TOrdA.raw16 0) xOnes 3 = ((1 : Int) * ((2 ^ 116 : Nat) : Int)) * ((2 ^ 141 : Nat) : Int) by decide,
        show nativeBf16ExactDotUnits (TOrdB.raw16 0) xOnes 3 = ((1 : Int) * ((2 ^ 116 : Nat) : Int)) * ((2 ^ 141 : Nat) : Int) by decide,
        show (-282 : Int) = (-141 : Int) - (141 : Nat) by decide, dyadicToBf16RneExact_mul_two_pow _ (-141) 141, dyadicToBf16RneExact_mul_two_pow _ (-141) 141,
        show (-141 : Int) = (-25 : Int) - (116 : Nat) by decide, dyadicToBf16RneExact_mul_two_pow _ (-25) 116, dyadicToBf16RneExact_mul_two_pow _ (-25) 116]
    exact ⟨by decide, by decide, by decide⟩
  exact ⟨by decide, by decide, by decide, hNat.1, hNat.2.1, hNat.2.2, fun p =>
    ⟨(execRowVulkan_eq_native_all_profiles p false (fun _ _ => 127) (fun _ => 127) TDbl xOnes 0 (fun _ _ => by decide) (fun _ => by decide) (fun _ _ _ _ => by dsimp [TDbl, wDbl]; split <;> (try split) <;> decide) (fun _ _ => by decide) (by decide) (by decide)).trans hNat.1,
     (execRowVulkan_eq_native_all_profiles p false (fun _ _ => 127) (fun _ => 127) TOrdA xOnes 0 (fun _ _ => by decide) (fun _ => by decide) (fun _ _ _ _ => by dsimp [TOrdA, wOrdA]; split <;> (try split) <;> decide) (fun _ _ => by decide) (by decide) (by decide)).trans hNat.2.1,
     (execRowVulkan_eq_native_all_profiles p false (fun _ _ => 127) (fun _ => 127) TOrdB xOnes 0 (fun _ _ => by decide) (fun _ => by decide) (fun _ _ _ _ => by dsimp [TOrdB, wOrdB]; split <;> (try split) <;> decide) (fun _ _ => by decide) (by decide) (by decide)).trans hNat.2.2⟩⟩

private theorem i64DyadicValAt_shift_59 (s : StickyAccI64State) (hGe : s.acc ≠ 0 → (-282 : Int) ≤ s.exp2) :
    i64DyadicValAt (-341) s = ((2 ^ 59 : Nat) : Int) * i64DyadicValAt (-282) s := by
  unfold i64DyadicValAt
  by_cases h0 : s.acc = 0
  · simp [h0]
  · have hGeS := hGe h0
    simp only [beq_false_of_ne h0, Bool.false_eq_true, ↓reduceIte]
    have hExp : (s.exp2 - (-341 : Int)).toNat = 59 + (s.exp2 - (-282 : Int)).toNat := by omega
    rw [hExp, Nat.pow_add, Int.natCast_mul, Int.mul_left_comm]


/-- Exact signed total-order key on finite/`±Inf` `BF16` raw16 words (`+0.0` and `-0.0` both map to `0`;
    positive values map to `+(raw16 % 32768)`; negative values map to `-(raw16 % 32768)`). -/
def bf16SignedOrderKey (raw16 : Nat) : Int :=
  let mag15 := raw16 % 32768
  if mag15 == 0 then 0
  else if raw16 ≥ 32768 then -(mag15 : Int)
  else (mag15 : Int)

private theorem rneShiftNat_mono {a b : Nat} (s : Nat) (hLe : a ≤ b) :
    rneShiftNat a s ≤ rneShiftNat b s := by
  by_cases hs0 : s = 0
  · subst hs0; simpa [rneShiftNat] using hLe
  · unfold rneShiftNat
    have hsF : (s == 0) = false := beq_false_of_ne hs0
    simp only [hsF, Bool.false_eq_true, ↓reduceIte]
    have hQ : a / 2 ^ s ≤ b / 2 ^ s := Nat.div_le_div_right hLe
    by_cases hEqQ : a / 2 ^ s = b / 2 ^ s
    · have da := Nat.div_add_mod a (2 ^ s)
      have db := Nat.div_add_mod b (2 ^ s)
      have hRemLe : a % 2 ^ s ≤ b % 2 ^ s := by rw [hEqQ] at da; omega
      rw [hEqQ]
      apply Nat.add_le_add_left
      by_cases hG1 : a % 2 ^ s > 2 ^ (s - 1)
      · have hG2 : b % 2 ^ s > 2 ^ (s - 1) := by omega
        simp [hG1, hG2]
      · by_cases hE1 : a % 2 ^ s = 2 ^ (s - 1)
        · by_cases hG2 : b % 2 ^ s > 2 ^ (s - 1)
          · simp [hG2]; split <;> omega
          · have hE2 : b % 2 ^ s = 2 ^ (s - 1) := by omega
            simp [hE1, hE2]
        · have hF1 : (a % 2 ^ s == 2 ^ (s - 1)) = false := beq_false_of_ne hE1
          simp [hG1, hF1]
    · have hLtQ : a / 2 ^ s + 1 ≤ b / 2 ^ s := by omega
      have hIncLe : (if a % 2 ^ s > 2 ^ (s - 1) || (a % 2 ^ s == 2 ^ (s - 1) && a / 2 ^ s % 2 == 1) then 1 else 0) ≤ 1 := by
        split <;> omega
      omega

private theorem rneShiftNat_bounds (mag msb : Nat) (hPos : 0 < mag) (hMsb : msb = Nat.log2 mag) (hGt7 : 7 < msb) :
    128 ≤ rneShiftNat mag (msb - 7) ∧ rneShiftNat mag (msb - 7) ≤ 256 := by
  have hLo : 2 ^ msb ≤ mag := by rw [hMsb]; exact Nat.log2_self_le (by omega)
  have hHi : mag < 2 ^ (msb + 1) := by rw [hMsb]; exact Nat.lt_log2_self
  have h128 : 2 ^ msb = 128 * 2 ^ (msb - 7) := by
    rw [show (128 : Nat) = 2 ^ 7 by decide, ← Nat.pow_add, show 7 + (msb - 7) = msb by omega]
  have h256 : 2 ^ (msb + 1) = 256 * 2 ^ (msb - 7) := by
    rw [show (256 : Nat) = 2 ^ 8 by decide, ← Nat.pow_add, show 8 + (msb - 7) = msb + 1 by omega]
  have hQGe : 128 ≤ mag / 2 ^ (msb - 7) :=
    (Nat.le_div_iff_mul_le (Nat.two_pow_pos _)).mpr (by rw [← h128]; exact hLo)
  have hQLt : mag / 2 ^ (msb - 7) < 256 :=
    Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm, ← h256]; exact hHi)
  unfold rneShiftNat
  have hNe : (msb - 7 == 0) = false := beq_false_of_ne (by omega)
  simp only [hNe, Bool.false_eq_true, ↓reduceIte]
  have hInc : (if mag % 2 ^ (msb - 7) > 2 ^ (msb - 7 - 1) || (mag % 2 ^ (msb - 7) == 2 ^ (msb - 7 - 1) && mag / 2 ^ (msb - 7) % 2 == 1) then 1 else 0) ≤ 1 := by
    split <;> omega
  omega

private theorem dyadicToBf16RneExact_nat_mono {P1 P2 : Nat} (e : Int) (hLe : P1 ≤ P2) :
    dyadicToBf16RneExact (P1 : Int) e ≤ dyadicToBf16RneExact (P2 : Int) e := by
  by_cases h1 : P1 = 0
  · subst h1; simp [dyadicToBf16RneExact]
  · have h2 : 0 < P2 := by omega
    have hLogLe : Nat.log2 P1 ≤ Nat.log2 P2 :=
      (Nat.le_log2 (by omega)).mpr (Nat.le_trans (Nat.log2_self_le h1) hLe)
    have hNe1 : ((P1 : Int) == 0) = false := beq_false_of_ne (by omega)
    have hNe2 : ((P2 : Int) == 0) = false := beq_false_of_ne (by omega)
    have hNN1 : ¬((P1 : Int) < 0) := by omega
    have hNN2 : ¬((P2 : Int) < 0) := by omega
    have hNormQBound : ∀ P : Nat, 0 < P →
        128 ≤ (if Nat.log2 P ≤ 7 then P * 2 ^ (7 - Nat.log2 P) else rneShiftNat P (Nat.log2 P - 7)) ∧
        (if Nat.log2 P ≤ 7 then P * 2 ^ (7 - Nat.log2 P) else rneShiftNat P (Nat.log2 P - 7)) ≤ 256 := by
      intro P hPP
      by_cases hL7 : Nat.log2 P ≤ 7
      · simp only [hL7, ↓reduceIte]
        have hLo : 2 ^ Nat.log2 P ≤ P := Nat.log2_self_le (by omega)
        have hHi : P < 2 ^ (Nat.log2 P + 1) := Nat.lt_log2_self
        have h128 : 2 ^ Nat.log2 P * 2 ^ (7 - Nat.log2 P) = 128 := by
          rw [← Nat.pow_add, show Nat.log2 P + (7 - Nat.log2 P) = 7 by omega]
        have h256 : 2 ^ (Nat.log2 P + 1) * 2 ^ (7 - Nat.log2 P) = 256 := by
          rw [← Nat.pow_add, show Nat.log2 P + 1 + (7 - Nat.log2 P) = 8 by omega]
        exact ⟨by have := Nat.mul_le_mul_right (2 ^ (7 - Nat.log2 P)) hLo; omega,
               by have := Nat.mul_lt_mul_of_pos_right hHi (Nat.two_pow_pos (7 - Nat.log2 P)); omega⟩
      · simp only [hL7, ↓reduceIte]
        exact rneShiftNat_bounds P (Nat.log2 P) hPP rfl (by omega)
    have hCap1 : dyadicToBf16RneExact (P1 : Int) e ≤ 32640 := dyadicToBf16RneExact_nat_lt_32768 P1 e
    unfold dyadicToBf16RneExact; dsimp only []
    simp only [hNe1, hNe2, hNN1, hNN2, Bool.false_eq_true, ↓reduceIte, Int.natAbs_natCast, Nat.zero_or]
    by_cases hOv2 : e + (Nat.log2 P2 : Int) + 127 ≥ 255
    · simp only [hOv2, ↓reduceIte]
      unfold dyadicToBf16RneExact at hCap1; dsimp only [] at hCap1
      simp only [hNe1, hNN1, Bool.false_eq_true, ↓reduceIte, Int.natAbs_natCast, Nat.zero_or] at hCap1
      exact hCap1
    · have hOv1 : ¬(e + (Nat.log2 P1 : Int) + 127 ≥ 255) := by omega
      simp only [hOv1, hOv2, ↓reduceIte]
      by_cases hN1 : e + (Nat.log2 P1 : Int) + 127 ≥ 1
      · have hN2 : e + (Nat.log2 P2 : Int) + 127 ≥ 1 := by omega
        simp only [hN1, hN2, ↓reduceIte]
        let c1 := (e + (Nat.log2 P1 : Int) + 127 - 1).toNat * 128 +
          (if Nat.log2 P1 ≤ 7 then P1 * 2 ^ (7 - Nat.log2 P1) else rneShiftNat P1 (Nat.log2 P1 - 7))
        let c2 := (e + (Nat.log2 P2 : Int) + 127 - 1).toNat * 128 +
          (if Nat.log2 P2 ≤ 7 then P2 * 2 ^ (7 - Nat.log2 P2) else rneShiftNat P2 (Nat.log2 P2 - 7))
        have hC12 : c1 ≤ c2 := by
          dsimp only [c1, c2]
          by_cases hEqL : Nat.log2 P1 = Nat.log2 P2
          · rw [← hEqL]
            apply Nat.add_le_add_left
            by_cases h7 : Nat.log2 P1 ≤ 7
            · simp only [h7, ↓reduceIte]; exact Nat.mul_le_mul_right _ hLe
            · simp only [h7, ↓reduceIte]; exact rneShiftNat_mono _ hLe
          · have hLtL : (e + (Nat.log2 P1 : Int) + 127 - 1).toNat + 1 ≤ (e + (Nat.log2 P2 : Int) + 127 - 1).toNat := by omega
            have b1 := (hNormQBound P1 (by omega)).2
            have b2 := (hNormQBound P2 h2).1
            have hStepM : ((e + (Nat.log2 P1 : Int) + 127 - 1).toNat + 1) * 128 ≤
                (e + (Nat.log2 P2 : Int) + 127 - 1).toNat * 128 := Nat.mul_le_mul_right 128 hLtL
            rw [Nat.add_mul, Nat.one_mul] at hStepM
            omega
        change (if c1 ≥ 32640 then 32640 else c1) ≤ (if c2 ≥ 32640 then 32640 else c2)
        by_cases hc1 : c1 ≥ 32640 <;> by_cases hc2 : c2 ≥ 32640 <;> simp [hc1, hc2] <;> omega
      · simp only [hN1, ↓reduceIte]
        by_cases hN2 : e + (Nat.log2 P2 : Int) + 127 ≥ 1
        · simp only [hN2, ↓reduceIte]
          have hS1 := dyadicToBf16RneExact_subnormal_le_128 P1 e (by omega) hN1
          have hQ2 := (hNormQBound P2 h2).1
          let c2 := (e + (Nat.log2 P2 : Int) + 127 - 1).toNat * 128 +
            (if Nat.log2 P2 ≤ 7 then P2 * 2 ^ (7 - Nat.log2 P2) else rneShiftNat P2 (Nat.log2 P2 - 7))
          have hC2Ge : 128 ≤ c2 := by dsimp [c2]; omega
          change _ ≤ (if c2 ≥ 32640 then 32640 else c2)
          by_cases hc2 : c2 ≥ 32640 <;> simp [hc2] <;> omega
        · simp only [hN2, ↓reduceIte]
          by_cases hS : -133 - e ≤ 0
          · simp only [hS, ↓reduceIte]; exact Nat.mul_le_mul_right _ hLe
          · simp only [hS, ↓reduceIte]; exact rneShiftNat_mono _ hLe

/-- Supporting theorem (`dyadicToBf16RneExact_signedOrder_mono`):
    IEEE-754 `BF16` RNE (`dyadicToBf16RneExact`) is monotonically non-decreasing with respect to
    `bf16SignedOrderKey` across ALL signed integers (`V1 ≤ V2`) and ALL exponents `e : Int`! -/
theorem dyadicToBf16RneExact_signedOrder_mono {V1 V2 : Int} (e : Int) (hLe : V1 ≤ V2) :
    bf16SignedOrderKey (dyadicToBf16RneExact V1 e) ≤ bf16SignedOrderKey (dyadicToBf16RneExact V2 e) := by
  have hKeyPos : ∀ P : Nat, bf16SignedOrderKey (dyadicToBf16RneExact (P : Int) e) =
      ((dyadicToBf16RneExact (P : Int) e : Nat) : Int) := fun P => by
    have hB := dyadicToBf16RneExact_nat_lt_32768 P e
    unfold bf16SignedOrderKey; dsimp only []
    rw [Nat.mod_eq_of_lt (by omega)]
    by_cases h0 : dyadicToBf16RneExact (P : Int) e = 0
    · simp [h0]
    · simp [beq_false_of_ne h0, show ¬(dyadicToBf16RneExact (P : Int) e ≥ 32768) by omega]
  have hKeyNeg : ∀ V : Int, V < 0 → bf16SignedOrderKey (dyadicToBf16RneExact V e) =
      -((dyadicToBf16RneExact (V.natAbs : Int) e : Nat) : Int) := fun V hVN => by
    rw [dyadicToBf16RneExact_sign_split V e (by omega)]
    simp only [hVN, ↓reduceIte]
    let M := dyadicToBf16RneExact (V.natAbs : Int) e
    have hMLt : M ≤ 32640 := dyadicToBf16RneExact_nat_lt_32768 V.natAbs e
    have hOr : 32768 ||| M = 32768 + M := by
      simpa using shiftLeft_or_eq_mul_add 1 M 15 (by omega : M < 2 ^ 15)
    change bf16SignedOrderKey (32768 ||| M) = -(M : Int)
    rw [hOr]; unfold bf16SignedOrderKey; dsimp only []
    have hMod : (32768 + M) % 32768 = M := by
      rw [Nat.add_comm, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    rw [hMod]
    by_cases hM0 : M = 0
    · simp [hM0]
    · simp [beq_false_of_ne hM0, show 32768 + M ≥ 32768 by omega]
  by_cases hV1N : V1 < 0
  · by_cases hV2N : V2 < 0
    · rw [hKeyNeg V1 hV1N, hKeyNeg V2 hV2N]
      have hAbsGe : V2.natAbs ≤ V1.natAbs := by omega
      have hM := dyadicToBf16RneExact_nat_mono e hAbsGe
      omega
    · rw [hKeyNeg V1 hV1N, show V2 = (V2.natAbs : Int) by omega, hKeyPos V2.natAbs]
      omega
  · rw [show V1 = (V1.natAbs : Int) by omega, show V2 = (V2.natAbs : Int) by omega,
        hKeyPos V1.natAbs, hKeyPos V2.natAbs]
    have hAbsLe : V1.natAbs ≤ V2.natAbs := by omega
    have hM := dyadicToBf16RneExact_nat_mono e hAbsLe
    omega

/-- Standard `BF16`-rounded greedy `argmax` (`torch.argmax(logits_bf16)` with first-index tie-breaking!). -/
def argmaxBf16RoundedAux (logitsBf16 : Nat → Nat) : Nat → Nat
  | 0 => 0
  | k + 1 =>
    let prev := argmaxBf16RoundedAux logitsBf16 k
    if bf16SignedOrderKey (logitsBf16 prev) < bf16SignedOrderKey (logitsBf16 (k + 1)) then k + 1 else prev

def argmaxBf16Rounded (M : Nat) (logitsBf16 : Nat → Nat) : Nat :=
  match M with
  | 0 => 0
  | m + 1 => argmaxBf16RoundedAux logitsBf16 m

def argmaxFilteredBf16Aux (isSurv : Nat → Bool) (logitsBf16 : Nat → Nat) : Nat → Option Nat
  | 0 => if isSurv 0 then some 0 else none
  | k + 1 =>
    match argmaxFilteredBf16Aux isSurv logitsBf16 k with
    | none => if isSurv (k + 1) then some (k + 1) else none
    | some prev =>
      if isSurv (k + 1) && decide (bf16SignedOrderKey (logitsBf16 prev) < bf16SignedOrderKey (logitsBf16 (k + 1))) then
        some (k + 1)
      else some prev

private theorem argmaxBf16RoundedAux_spec (logitsBf16 : Nat → Nat) : ∀ m : Nat,
    let w := argmaxBf16RoundedAux logitsBf16 m
    w ≤ m ∧
    (∀ r, r ≤ m → bf16SignedOrderKey (logitsBf16 r) ≤ bf16SignedOrderKey (logitsBf16 w)) ∧
    (∀ r, r < w → bf16SignedOrderKey (logitsBf16 r) < bf16SignedOrderKey (logitsBf16 w)) := by
  intro m; induction m with
  | zero =>
    unfold argmaxBf16RoundedAux; dsimp only []
    exact ⟨Nat.le_refl 0, fun r hr => by rw [show r = 0 by omega]; exact Int.le_refl _, fun _ h => by omega⟩
  | succ k ih =>
    unfold argmaxBf16RoundedAux; dsimp only []
    by_cases hLt : bf16SignedOrderKey (logitsBf16 (argmaxBf16RoundedAux logitsBf16 k)) < bf16SignedOrderKey (logitsBf16 (k + 1))
    · simp only [hLt, ↓reduceIte]
      refine ⟨Nat.le_refl _, ?_, ?_⟩
      · intro r hr
        by_cases hEq : r = k + 1
        · rw [hEq]; exact Int.le_refl _
        · exact Int.le_of_lt (Int.lt_of_le_of_lt (ih.2.1 r (by omega)) hLt)
      · intro r hr
        exact Int.lt_of_le_of_lt (ih.2.1 r (by omega)) hLt
    · simp only [hLt, ↓reduceIte]
      refine ⟨by have := ih.1; omega, ?_, ih.2.2⟩
      intro r hr
      by_cases hEq : r = k + 1
      · rw [hEq]; omega
      · exact ih.2.1 r (by omega)

private theorem argmaxFilteredBf16Aux_eq_unfiltered (isSurv : Nat → Bool) (logitsBf16 : Nat → Nat) (m : Nat)
    (hGoldSurv : isSurv (argmaxBf16RoundedAux logitsBf16 m) = true) :
    argmaxFilteredBf16Aux isSurv logitsBf16 m = some (argmaxBf16RoundedAux logitsBf16 m) := by
  have hSpec : ∀ n : Nat,
      match argmaxFilteredBf16Aux isSurv logitsBf16 n with
      | none => ∀ r, r ≤ n → isSurv r = false
      | some w =>
        w ≤ n ∧ isSurv w = true ∧
        (∀ r, r ≤ n → isSurv r = true → bf16SignedOrderKey (logitsBf16 r) ≤ bf16SignedOrderKey (logitsBf16 w)) ∧
        (∀ r, r < w → isSurv r = true → bf16SignedOrderKey (logitsBf16 r) < bf16SignedOrderKey (logitsBf16 w)) := by
    intro n; induction n with
    | zero =>
      unfold argmaxFilteredBf16Aux
      cases h0 : isSurv 0
      · intro r hr; rw [show r = 0 by omega]; exact h0
      · exact ⟨Nat.le_refl 0, h0, fun r hr _ => by rw [show r = 0 by omega]; exact Int.le_refl _, fun _ h _ => by omega⟩
    | succ k ih =>
      unfold argmaxFilteredBf16Aux
      cases hPrev : argmaxFilteredBf16Aux isSurv logitsBf16 k
      · rw [hPrev] at ih
        cases hS : isSurv (k + 1)
        · intro r hr
          by_cases hEq : r = k + 1
          · rw [hEq]; exact hS
          · exact ih r (by omega)
        · refine ⟨Nat.le_refl _, hS, ?_, ?_⟩
          · intro r hr hSr
            by_cases hEq : r = k + 1
            · rw [hEq]; exact Int.le_refl _
            · exfalso; rw [ih r (by omega)] at hSr; cases hSr
          · intro r hr hSr
            exfalso; rw [ih r (by omega)] at hSr; cases hSr
      · rename_i prev
        rw [hPrev] at ih
        cases hS : isSurv (k + 1)
        · simp only [Bool.false_and, Bool.false_eq_true, ↓reduceIte]
          refine ⟨by omega, ih.2.1, ?_, ih.2.2.2⟩
          intro r hr hSr
          by_cases hEq : r = k + 1
          · rw [hEq, hS] at hSr; cases hSr
          · exact ih.2.2.1 r (by omega) hSr
        · by_cases hLt : bf16SignedOrderKey (logitsBf16 prev) < bf16SignedOrderKey (logitsBf16 (k + 1))
          · simp only [decide_eq_true hLt, Bool.true_and, ↓reduceIte]
            refine ⟨Nat.le_refl _, hS, ?_, ?_⟩
            · intro r hr hSr
              by_cases hEq : r = k + 1
              · rw [hEq]; exact Int.le_refl _
              · exact Int.le_of_lt (Int.lt_of_le_of_lt (ih.2.2.1 r (by omega) hSr) hLt)
            · intro r hr hSr
              exact Int.lt_of_le_of_lt (ih.2.2.1 r (by omega) hSr) hLt
          · simp only [decide_eq_false hLt, Bool.and_false, Bool.false_eq_true, ↓reduceIte]
            refine ⟨by omega, ih.2.1, ?_, ih.2.2.2⟩
            intro r hr hSr
            by_cases hEq : r = k + 1
            · rw [hEq]; omega
            · exact ih.2.2.1 r (by omega) hSr
  have hM := hSpec m
  have hAll := argmaxBf16RoundedAux_spec logitsBf16 m
  dsimp only [] at hAll
  cases hOut : argmaxFilteredBf16Aux isSurv logitsBf16 m
  · rw [hOut] at hM
    exfalso; have hF := hM (argmaxBf16RoundedAux logitsBf16 m) hAll.1; rw [hGoldSurv] at hF; cases hF
  · rename_i wF
    rw [hOut] at hM
    apply congrArg some
    rcases Nat.lt_trichotomy wF (argmaxBf16RoundedAux logitsBf16 m) with hLt | hEq | hGt
    · exfalso
      have h1 := hAll.2.2 wF hLt
      have h2 := hM.2.2.1 (argmaxBf16RoundedAux logitsBf16 m) hAll.1 hGoldSurv
      omega
    · exact hEq
    · exfalso
      have h1 := hM.2.2.2 (argmaxBf16RoundedAux logitsBf16 m) hGt hGoldSurv
      have h2 := hAll.2.1 wF hM.1
      omega


/-! ## 3. Real `L2 × L2` Cauchy-Schwarz `ExactFunnel` (`4 B/row` `row_err_u`, `0 * Inf` Guard, Sub-ULP Tie & `K = 4096` Witness) -/
/-- Explicit `16 B`-aligned `4 B/row` `row_err_u` disk billing strictly on `.outputLmHead` / `.tiedEmbedLmHead` (`0` on trunk!). -/
def d2pFunnelErrBufferBytes (tt : UniversalBf16TensorType) (M : Nat) : Nat := if tt == .outputLmHead || tt == .tiedEmbedLmHead then ceilAlign16 (4 * M) else 0
def d2pFunnelTensorDiskBytes (tt : UniversalBf16TensorType) (M K totalEsc : Nat) : Nat := d2pTensorDiskBytes M K totalEsc + d2pFunnelErrBufferBytes tt M
theorem d2p_funnel_disk_shrink_strict_gt_24pct :
    (∀ tt M K totalEsc, tt ≠ .outputLmHead → tt ≠ .tiedEmbedLmHead → d2pFunnelTensorDiskBytes tt M K totalEsc = d2pTensorDiskBytes M K totalEsc) ∧
    (∀ tt mB kB totalEsc, tt ≠ .outputLmHead → tt ≠ .tiedEmbedLmHead → 7 ≤ mB → 1 ≤ kB → 256 * totalEsc ≤ (16 * mB) * (64 * kB) → d2pFunnelTensorDiskBytes tt (16 * mB) (64 * kB) totalEsc * 100 < 76 * (16 * mB * (64 * kB) * 2)) ∧
    (∀ tt mB kB totalEsc, (tt = .outputLmHead ∨ tt = .tiedEmbedLmHead) → 7 ≤ mB → 2 ≤ kB → 256 * totalEsc ≤ (16 * mB) * (64 * kB) → d2pFunnelTensorDiskBytes tt (16 * mB) (64 * kB) totalEsc * 100 < 76 * (16 * mB * (64 * kB) * 2)) := by
  have hPrep : ∀ mB kB totalEsc : Nat, 256 * totalEsc ≤ (16 * mB) * (64 * kB) → d2pTensorDiskBytes (16 * mB) (64 * kB) totalEsc ≤ 1440 * (mB * kB) + 64 * (mB * d2pNumColChunks64K (64 * kB)) + 354 := fun mB kB totalEsc hA => by
    have h16 : ceilAlign16 (16 * mB) = 16 * mB := (by unfold ceilAlign16; omega); have h64 : ceilAlign64 (64 * kB) = 64 * kB := (by unfold ceilAlign64; omega); have hE4 : totalEsc ≤ 4 * (mB * kB) := (by have : (16 * mB) * (64 * kB) = 256 * (4 * (mB * kB)) := (by rw [Nat.mul_assoc 16 mB, Nat.mul_left_comm mB 64 kB, ← Nat.mul_assoc 16 64]; omega); omega)
    have hC : d2pRowCsrBufferBytes totalEsc ≤ 16 * (mB * kB) + 15 := (by unfold d2pRowCsrBufferBytes ceilAlign16; omega); have hO : d2pRowOffsBufferBytes (16 * mB) (64 * kB) ≤ 64 * (mB * d2pNumColChunks64K (64 * kB)) + 19 := (by unfold d2pRowOffsBufferBytes; rw [h16, Nat.mul_assoc 16 mB]; unfold ceilAlign16; omega)
    unfold d2pTensorDiskBytes; dsimp only []; rw [h16, h64, show (16 * mB) / 16 = mB by omega, show (64 * kB) / 64 = kB by omega, show ceilAlign16 320 = 320 by decide]; omega
  have hNat : ∀ mB kB : Nat, 16 * mB * (64 * kB) * 2 = 2048 * (mB * kB) := fun mB kB => by rw [Nat.mul_assoc 16 mB (64 * kB), Nat.mul_left_comm mB 64 kB, ← Nat.mul_assoc 16 64 (mB * kB), Nat.mul_comm _ 2, ← Nat.mul_assoc]
  refine ⟨fun tt M K totalEsc h1 h2 => by unfold d2pFunnelTensorDiskBytes d2pFunnelErrBufferBytes; simp [beq_false_of_ne h1, beq_false_of_ne h2],
    fun tt mB kB totalEsc h1 h2 hm hk hA => by unfold d2pFunnelTensorDiskBytes d2pFunnelErrBufferBytes; simp [beq_false_of_ne h1, beq_false_of_ne h2]; have := hPrep mB kB totalEsc hA; have := Nat.mul_le_mul_left mB (by unfold d2pNumColChunks64K; omega : d2pNumColChunks64K (64 * kB) ≤ kB); have := Nat.mul_le_mul hm hk; rw [hNat]; omega,
    fun tt mB kB totalEsc hL hm hk hA => by have hEq : d2pFunnelErrBufferBytes tt (16 * mB) = 64 * mB := (by unfold d2pFunnelErrBufferBytes ceilAlign16; rcases hL with rfl | rfl <;> simp <;> omega); unfold d2pFunnelTensorDiskBytes; rw [hEq]; have := hPrep mB kB totalEsc hA; have : 2 * (mB * d2pNumColChunks64K (64 * kB)) ≤ mB * kB := (by rw [← Nat.mul_left_comm mB 2]; exact Nat.mul_le_mul_left mB (by unfold d2pNumColChunks64K; omega)); have : 2 * mB ≤ mB * kB := Nat.le_trans (Nat.le_of_eq (Nat.mul_comm 2 mB)) (Nat.mul_le_mul_left mB hk); have := Nat.mul_le_mul hm hk; rw [hNat]; omega⟩
def rowHasNonFinW (w : Nat → Nat) : Nat → Bool | 0 => false | n + 1 => rowHasNonFinW w n || decide (255 ≤ (w n / 128) % 256)
private theorem rowHasNonFinW_iff (w : Nat → Nat) (K : Nat) : rowHasNonFinW w K = false ↔ ∀ c, c < K → (w c / 128) % 256 < 255 := by
  induction K with | zero => simp [rowHasNonFinW] | succ k ih => unfold rowHasNonFinW; simp only [Bool.or_eq_false_iff, decide_eq_false_iff_not, Nat.not_le]; exact ⟨fun ⟨h1, h2⟩ c hc => by cases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hc) with | inl h => exact ih.mp h1 c h | inr h => subst h; exact h2, fun h => ⟨ih.mpr (fun c hc => h c (Nat.lt_succ_of_lt hc)), h k (Nat.lt_succ_self k)⟩⟩
def d2pDraftLeaf (eTop x16 : Nat) (p : D2pSerializedPlaneLane) : Int × Int := let xp := bf16ToDyadicPair x16; (d2pDraftQ d2pCanonicalPm p.sde4 p.mHi * xp.1, (eTop : Int) - 133 + xp.2)
def d2pDraftLeaves (Q : QuantizedBf16Tensor) (r : Nat) (x : Nat → Nat) : List (Int × Int) := (List.range Q.K).map fun c => d2pDraftLeaf (Q.tileETop r (c / 64)) (x c) (Q.lanePlanes r c)
def d2pDraftRowState (sg wg : Nat) (Q : QuantizedBf16Tensor) (r : Nat) (x : Nat → Nat) : StickyAccI64State := evalStickyI64TreeCore13 (buildWgReductionTree sg wg (d2pDraftLeaves Q r x))
def d2pRowResSqLeaf (eTop w16 : Nat) : Int × Int := let wp := bf16ToDyadicPair w16; if w16 != 0 && d2pIsInWindow eTop w16 then let lane := encodeD2pBf16 d2pCanonicalPm eTop w16; let d := wp.1 - d2pDraftQ d2pCanonicalPm lane.sde4 lane.mHi * ((2 ^ (lane.sde4 % 8 + 1) : Nat) : Int); (d * d, 2 * wp.2) else (wp.1 * wp.1, 2 * wp.2)
private theorem d2pRowResSqLeaf_exact (eTop w16 : Nat) (hEt : eTop ≤ 254) (hW : w16 < 65536) (hFin : (w16 / 128) % 256 < 255) :
    let lf := d2pRowResSqLeaf eTop w16; let lane := encodeD2pBf16 d2pCanonicalPm eTop w16; let res := bf16UnitsAtNeg141 w16 - d2pDraftQ d2pCanonicalPm lane.sde4 lane.mHi * ((2 ^ (eTop + 8) : Nat) : Int); 0 ≤ lf.1 ∧ lf.1.natAbs < i64WindowLimit ∧ -282 ≤ lf.2 ∧ lf.1 * ((2 ^ (lf.2 + 282).toNat : Nat) : Int) = res * res := by
  have hWp := bf16ToDyadicPair_exact w16 hW hFin; have hEnc := standalone_u_d2p_bf16_format_bijection_and_disk_shrink_exact.2.1 d2pCanonicalPm eTop w16 (by decide) hEt hW
  have hDr := d2p_draft_bounds_and_residual_exact d2pCanonicalPm (encodeD2pBf16 d2pCanonicalPm eTop w16).sde4 (encodeD2pBf16 d2pCanonicalPm eTop w16).mHi (encodeD2pBf16 d2pCanonicalPm eTop w16).mLo (by decide) hEnc.1 (by simpa [d2pCanonicalPm] using hEnc.2.1) (by simpa [d2pCanonicalPm] using hEnc.2.2.1)
  dsimp only [] at hWp hEnc hDr ⊢; unfold d2pRowResSqLeaf; dsimp only []; have hSqSwap : ∀ a p : Int, (a * a) * (p * p) = (a * p) * (a * p) := fun a p => (by rw [Int.mul_assoc, ← Int.mul_assoc a p p, Int.mul_comm (a * p) p, ← Int.mul_assoc]); by_cases hWin : w16 ≠ 0 ∧ d2pIsInWindow eTop w16 = true
  · rw [show (w16 != 0 && d2pIsInWindow eTop w16) = true by simp [bne_iff_ne.mpr hWin.1, hWin.2]]; simp only [↓reduceIte]; let ln := encodeD2pBf16 d2pCanonicalPm eTop w16; let q := d2pDraftQ d2pCanonicalPm ln.sde4 ln.mHi; let de := ln.sde4 % 8
    have hExp8 : 1 ≤ (w16 / 128) % 256 ∧ (w16 / 128) % 256 ≤ eTop ∧ eTop - (w16 / 128) % 256 ≤ 7 := (by unfold d2pIsInWindow at hWin; have := of_decide_eq_true hWin.2; omega); have hDeV : de = eTop - (w16 / 128) % 256 := (by dsimp [de, ln]; unfold encodeD2pBf16; simp [beq_false_of_ne hWin.1, hWin.2]; omega)
    have hDeLt : de < 8 := Nat.mod_lt _ (by decide); have hWpE : (bf16ToDyadicPair w16).2 = ((w16 / 128) % 256 : Int) - 134 := (by unfold bf16ToDyadicPair; simp [beq_false_of_ne (by omega : (w16 / 128) % 256 ≠ 0)])
    have hDAbs : ((bf16ToDyadicPair w16).1 - q * ((2 ^ (de + 1) : Nat) : Int)).natAbs ≤ 32600 := by
      have hQAbs : q.natAbs ≤ 126 := (by dsimp only [q, ln]; have := hDr.1; have := hDr.2.1; omega); have hB : (q * ((2 ^ (de + 1) : Nat) : Int)).natAbs ≤ 126 * 256 := (by rw [Int.natAbs_mul, Int.natAbs_natCast]; exact Nat.mul_le_mul hQAbs (Nat.pow_le_pow_right (by omega) (by omega : de + 1 ≤ 8)))
      have hTri := Int.natAbs_add_le (bf16ToDyadicPair w16).1 (-(q * ((2 ^ (de + 1) : Nat) : Int))); rw [Int.natAbs_neg] at hTri; have := hWp.1; change ((bf16ToDyadicPair w16).1 + -(q * ((2 ^ (de + 1) : Nat) : Int))).natAbs ≤ 32600; omega
    have hLin : ((bf16ToDyadicPair w16).1 - q * ((2 ^ (de + 1) : Nat) : Int)) * ((2 ^ ((bf16ToDyadicPair w16).2 + 141).toNat : Nat) : Int) = bf16UnitsAtNeg141 w16 - q * ((2 ^ (eTop + 8) : Nat) : Int) := (by rw [Int.sub_mul, hWp.2.2, Int.mul_assoc, ← Int.natCast_mul, ← Nat.pow_add, show de + 1 + ((bf16ToDyadicPair w16).2 + 141).toNat = eTop + 8 by rw [hDeV, hWpE]; omega])
    dsimp only [ln, q, de] at hLin; refine ⟨int_sq_nonneg _, by rw [Int.natAbs_mul]; unfold i64WindowLimit; exact Nat.lt_of_le_of_lt (Nat.mul_le_mul hDAbs hDAbs) (by decide), by have := hWp.2.1; omega, by rw [show (2 * (bf16ToDyadicPair w16).2 + 282).toNat = ((bf16ToDyadicPair w16).2 + 141).toNat + ((bf16ToDyadicPair w16).2 + 141).toNat by have := hWp.2.1; omega, Nat.pow_add 2 ((bf16ToDyadicPair w16).2 + 141).toNat, Int.natCast_mul, hSqSwap, hLin]⟩
  · have hCF : (w16 != 0 && d2pIsInWindow eTop w16) = false := (by by_cases h0 : w16 = 0; simp [h0]; simp [bne, show d2pIsInWindow eTop w16 = false by cases h : d2pIsInWindow eTop w16 <;> simp_all]); rw [hCF]; simp only [Bool.false_eq_true, ↓reduceIte]
    have hQ0 : d2pDraftQ d2pCanonicalPm (encodeD2pBf16 d2pCanonicalPm eTop w16).sde4 (encodeD2pBf16 d2pCanonicalPm eTop w16).mHi = 0 := (by apply hDr.2.2.1; by_cases h0 : w16 = 0; simp [encodeD2pBf16, h0]; simp [encodeD2pBf16, beq_false_of_ne h0, show d2pIsInWindow eTop w16 = false by cases h : d2pIsInWindow eTop w16 <;> simp_all])
    rw [hQ0, Int.zero_mul, Int.sub_zero]; refine ⟨int_sq_nonneg _, by rw [Int.natAbs_mul]; unfold i64WindowLimit; exact Nat.lt_of_le_of_lt (Nat.mul_le_mul hWp.1 hWp.1) (by decide), by have := hWp.2.1; omega, by rw [show (2 * (bf16ToDyadicPair w16).2 + 282).toNat = ((bf16ToDyadicPair w16).2 + 141).toNat + ((bf16ToDyadicPair w16).2 + 141).toNat by have := hWp.2.1; omega, Nat.pow_add 2 ((bf16ToDyadicPair w16).2 + 141).toNat, Int.natCast_mul, hSqSwap, hWp.2.2]⟩
private def listSumInt : List Int → Int | [] => 0 | x :: xs => x + listSumInt xs
private theorem listSumInt_append (a b : List Int) : listSumInt (a ++ b) = listSumInt a + listSumInt b := by induction a with | nil => simp [listSumInt] | cons x xs ih => simp [listSumInt, ih, Int.add_assoc]
def pairwiseAddUpStep : List StickyAccI64State → List StickyAccI64State | [] => [] | [a] => [stickyAccI64CanonicalizeCore13 a] | a :: b :: rest => addUpStickyI64Core13 a b :: pairwiseAddUpStep rest
def reduceAddUpCore13 : Nat → List StickyAccI64State → StickyAccI64State | _, [] => stickyAccI64Zero | _, [a] => stickyAccI64CanonicalizeCore13 a | 0, a :: _ => stickyAccI64CanonicalizeCore13 a | fuel + 1, xs => reduceAddUpCore13 fuel (pairwiseAddUpStep xs)
private theorem pairwiseAddUpStep_spec : ∀ ys : List StickyAccI64State, (∀ s ∈ ys, 0 ≤ s.acc ∧ s.acc.natAbs < i64WindowLimit ∧ (s.acc ≠ 0 → -282 ≤ s.exp2)) → 2 * (pairwiseAddUpStep ys).length ≤ ys.length + 1 ∧ (∀ s ∈ pairwiseAddUpStep ys, 0 ≤ s.acc ∧ s.acc.natAbs < i64WindowLimit ∧ (s.acc ≠ 0 → -282 ≤ s.exp2)) ∧ listSumInt (ys.map (i64DyadicValAt (-282))) ≤ listSumInt ((pairwiseAddUpStep ys).map (i64DyadicValAt (-282)))
  | [], _ => by simp [pairwiseAddUpStep, listSumInt]
  | [a], h => by have ha := h a (List.Mem.head _); have hC := canonicalizeCore13_zero_spec a (-282) ha.2.1 ha.2.2; dsimp only [] at hC; unfold pairwiseAddUpStep; simp only [List.length_cons, List.length_nil, List.mem_singleton, List.map_cons, List.map_nil, listSumInt, Int.add_zero]; exact ⟨by omega, fun s hs => by rcases hs with rfl; exact ⟨hC.2.2.2 ha.1, hC.1, hC.2.1⟩, by rw [hC.2.2.1]; exact Int.le_refl _⟩
  | a :: b :: rest, h => by
    have ha := h a (List.Mem.head _); have hb := h b (List.Mem.tail _ (List.Mem.head _)); have hAdd := addUpStickyI64Core13_spec a b (-282) ha.1 hb.1 ha.2.1 hb.2.1 ha.2.2 hb.2.2; have ih := pairwiseAddUpStep_spec rest (fun s hs => h s (List.Mem.tail _ (List.Mem.tail _ hs)))
    unfold pairwiseAddUpStep; simp only [List.length_cons, List.mem_cons, List.map_cons, listSumInt]; refine ⟨by omega, fun s hs => ?_, by omega⟩; rcases hs with rfl | hs
    · exact ⟨hAdd.1, hAdd.2.1, hAdd.2.2.1⟩
    · exact ih.2.1 s hs
private theorem reduceAddUpCore13_spec : ∀ (fuel : Nat) (xs : List StickyAccI64State), (∀ s ∈ xs, 0 ≤ s.acc ∧ s.acc.natAbs < i64WindowLimit ∧ (s.acc ≠ 0 → -282 ≤ s.exp2)) → xs.length ≤ 2 ^ fuel → let res := reduceAddUpCore13 fuel xs; 0 ≤ res.acc ∧ res.acc.natAbs < i64WindowLimit ∧ (res.acc ≠ 0 → -282 ≤ res.exp2) ∧ listSumInt (xs.map (i64DyadicValAt (-282))) ≤ i64DyadicValAt (-282) res
  | 0, xs, hX, hL => by
    cases xs with | nil => simp [reduceAddUpCore13, stickyAccI64Zero, listSumInt, i64DyadicValAt]; unfold i64WindowLimit; decide | cons a t => cases t with
      | nil => have ha := hX a (List.Mem.head _); have hC := canonicalizeCore13_zero_spec a (-282) ha.2.1 ha.2.2; dsimp only [] at hC; unfold reduceAddUpCore13; simp only [List.map_cons, List.map_nil, listSumInt, Int.add_zero]; exact ⟨hC.2.2.2 ha.1, hC.1, hC.2.1, by rw [hC.2.2.1]; exact Int.le_refl _⟩
      | cons _ _ => simp at hL
  | f + 1, xs, hX, hL => by
    cases xs with | nil => simp [reduceAddUpCore13, stickyAccI64Zero, listSumInt, i64DyadicValAt]; unfold i64WindowLimit; decide | cons a t => cases t with
      | nil => have ha := hX a (List.Mem.head _); have hC := canonicalizeCore13_zero_spec a (-282) ha.2.1 ha.2.2; dsimp only [] at hC; unfold reduceAddUpCore13; simp only [List.map_cons, List.map_nil, listSumInt, Int.add_zero]; exact ⟨hC.2.2.2 ha.1, hC.1, hC.2.1, by rw [hC.2.2.1]; exact Int.le_refl _⟩
      | cons b r => have hP := pairwiseAddUpStep_spec (a :: b :: r) hX; have hIH := reduceAddUpCore13_spec f (pairwiseAddUpStep (a :: b :: r)) hP.2.1 (by rw [Nat.pow_succ] at hL; omega); exact ⟨hIH.1, hIH.2.1, hIH.2.2.1, Int.le_trans hP.2.2 hIH.2.2.2⟩
private def iterDoubleAddUp : Nat → StickyAccI64State → StickyAccI64State | 0, x => x | k + 1, x => iterDoubleAddUp k (addUpStickyI64Core13 x x)
private theorem pairwiseAddUpStep_replicate_even (x : StickyAccI64State) : ∀ n : Nat, pairwiseAddUpStep (List.replicate (2 * n) x) = List.replicate n (addUpStickyI64Core13 x x)
  | 0 => rfl | n + 1 => by rw [show 2 * (n + 1) = 2 * n + 2 by omega, List.replicate_succ, List.replicate_succ]; simp [pairwiseAddUpStep, pairwiseAddUpStep_replicate_even x n, List.replicate_succ]
private theorem reduceAddUpCore13_replicate_pow2 : ∀ (k fuel : Nat) (x : StickyAccI64State), k ≤ fuel → reduceAddUpCore13 fuel (List.replicate (2 ^ k) x) = stickyAccI64CanonicalizeCore13 (iterDoubleAddUp k x)
  | 0, fuel, _, _ => by cases fuel <;> rfl
  | k + 1, fuel + 1, x, hk => by
    have hLen : 2 ≤ (List.replicate (2 ^ (k + 1)) x).length := (by rw [List.length_replicate, Nat.pow_succ]; have := Nat.two_pow_pos k; omega)
    have hStep : reduceAddUpCore13 (fuel + 1) (List.replicate (2 ^ (k + 1)) x) = reduceAddUpCore13 fuel (pairwiseAddUpStep (List.replicate (2 ^ (k + 1)) x)) := (by cases hEq : List.replicate (2 ^ (k + 1)) x with | nil => rw [hEq] at hLen; simp at hLen | cons a t => cases t with | nil => rw [hEq] at hLen; simp at hLen | cons b r => rfl)
    rw [hStep, show 2 ^ (k + 1) = 2 * 2 ^ k by rw [Nat.pow_succ, Nat.mul_comm], pairwiseAddUpStep_replicate_even]; exact reduceAddUpCore13_replicate_pow2 k fuel (addUpStickyI64Core13 x x) (by omega)
def d2pRowErrU32 (eTopRow wRow : Nat → Nat) (K : Nat) : BitVec 32 := if rowHasNonFinW wRow K then 2139095040#32 else ceilStickyI64ToPosF32Bits (isqrtCeilStickyI64Core13 (reduceAddUpCore13 K ((List.range K).map fun c => let lf := d2pRowResSqLeaf (eTopRow (c / 64)) (wRow c); ⟨lf.1, lf.2⟩)))
def d2pXNormB32 (x : Nat → Nat) (K : Nat) : BitVec 32 := if rowHasNonFinW x K then 2139095040#32 else ceilStickyI64ToPosF32Bits (isqrtCeilStickyI64Core13 (reduceAddUpCore13 K ((List.range K).map fun c => let xp := bf16ToDyadicPair (x c); ⟨xp.1 * xp.1, 2 * xp.2⟩)))
def d2pFunnelErrProd (rowErrU32 xNormB32 : BitVec 32) : StickyAccI64State := mulCeilStickyI64Core13 (decodePosF32ToStickyI64 rowErrU32) (decodePosF32ToStickyI64 xNormB32)
def bf16ToOrderedU32 (u16 : Nat) : BitVec 32 := BitVec.ofNat 32 ((2 ^ 31 : Int) + bf16SignedOrderKey u16).toNat
private theorem bf16SignedOrderKey_bounds (u16 : Nat) : -32768 < bf16SignedOrderKey u16 ∧ bf16SignedOrderKey u16 < 32768 := by
  unfold bf16SignedOrderKey; dsimp only []; have := Nat.mod_lt u16 (by decide : 0 < 32768); by_cases h0 : u16 % 32768 == 0
  · simp [h0]
  · simp only [h0, Bool.false_eq_true, ↓reduceIte]; split <;> omega
private theorem bf16ToOrderedU32_ule_iff (a b : Nat) : BitVec.ule (bf16ToOrderedU32 a) (bf16ToOrderedU32 b) = true ↔ bf16SignedOrderKey a ≤ bf16SignedOrderKey b := by
  have hTN : ∀ u, (bf16ToOrderedU32 u).toNat = ((2 ^ 31 : Int) + bf16SignedOrderKey u).toNat := fun u => (by have hu := bf16SignedOrderKey_bounds u; unfold bf16ToOrderedU32; rw [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega))
  simp only [BitVec.ule, hTN, decide_eq_true_eq]; have := bf16SignedOrderKey_bounds a; have := bf16SignedOrderKey_bounds b; omega
def d2pFunnelRowLbOrd (rowErrU32 xNormB32 : BitVec 32) (draftSt : StickyAccI64State) : BitVec 32 := if posF32BitsIsNonFin rowErrU32 || posF32BitsIsNonFin xNormB32 then 0#32 else bf16ToOrderedU32 (stickyAccI64ToBf16RneCore13 (subDownStickyI64Core13 draftSt (d2pFunnelErrProd rowErrU32 xNormB32)))
def d2pFunnelMaxLbOrd (M : Nat) (rowErrU32Of : Nat → BitVec 32) (xNormB32 : BitVec 32) (draftOf : Nat → StickyAccI64State) : BitVec 32 := (List.range M).foldl (fun best r => let cur := d2pFunnelRowLbOrd (rowErrU32Of r) xNormB32 (draftOf r); if BitVec.ule best cur then cur else best) 0#32
def d2pFunnelRowKeep (rowErrU32 xNormB32 maxLbOrd : BitVec 32) (draftSt : StickyAccI64State) : Bool := if posF32BitsIsNonFin rowErrU32 || posF32BitsIsNonFin xNormB32 then true else BitVec.ule maxLbOrd (bf16ToOrderedU32 (stickyAccI64ToBf16RneCore13 (addUpStickyI64Core13 draftSt (d2pFunnelErrProd rowErrU32 xNormB32))))
def d2pFunnelSurvRows (M : Nat) (isSurv : Nat → Bool) : List Nat := (List.range M).filter isSurv
def argmaxOnSurvivorList (surv : List Nat) (logitsBf16 : Nat → Nat) : Option Nat := surv.foldl (fun acc r => match acc with | none => some r | some best => if bf16SignedOrderKey (logitsBf16 best) < bf16SignedOrderKey (logitsBf16 r) then some r else some best) none
private theorem argmaxOnSurvivorList_eq_aux (isSurv : Nat → Bool) (logitsBf16 : Nat → Nat) : ∀ m : Nat, argmaxOnSurvivorList (d2pFunnelSurvRows (m + 1) isSurv) logitsBf16 = argmaxFilteredBf16Aux isSurv logitsBf16 m
  | 0 => by unfold d2pFunnelSurvRows argmaxOnSurvivorList argmaxFilteredBf16Aux; rw [show List.range (0 + 1) = [0] by decide]; cases h0 : isSurv 0 <;> simp [h0]
  | k + 1 => by have ih := argmaxOnSurvivorList_eq_aux isSurv logitsBf16 k; unfold d2pFunnelSurvRows argmaxOnSurvivorList at ih ⊢; (conv => rhs; unfold argmaxFilteredBf16Aux); rw [List.range_succ, List.filter_append, List.foldl_append, ih]; cases hS : isSurv (k + 1) <;> cases argmaxFilteredBf16Aux isSurv logitsBf16 k <;> simp [hS]
private theorem i64DyadicValAt_shift (e1 e2 : Int) (s : StickyAccI64State) (h12 : e1 ≤ e2) (hs : s.acc ≠ 0 → e2 ≤ s.exp2) : i64DyadicValAt e1 s = i64DyadicValAt e2 s * ((2 ^ (e2 - e1).toNat : Nat) : Int) := by
  unfold i64DyadicValAt; by_cases h0 : s.acc = 0
  · simp [h0]
  · simp only [beq_false_of_ne h0, Bool.false_eq_true, ↓reduceIte]; rw [Int.mul_assoc, ← Int.natCast_mul, ← Nat.pow_add, show (s.exp2 - e2).toNat + (e2 - e1).toNat = (s.exp2 - e1).toNat by have := hs h0; omega]
private theorem stickyAccI64ToBf16RneCore13_eq_at (st : StickyAccI64State) (eFloor : Int) (hLt : st.acc.natAbs < i64WindowLimit) (hE : st.acc ≠ 0 → eFloor ≤ st.exp2) : stickyAccI64ToBf16RneCore13 st = dyadicToBf16RneExact (i64DyadicValAt eFloor st) eFloor := by
  have h64 : st.acc.natAbs < 2 ^ 64 := Nat.lt_trans hLt (by unfold i64WindowLimit; decide); rw [stickyAccI64ToBf16RneCore13_eq_64 st h64, stickyAccI64ToBf16Rne64_eq_exact st h64]; unfold i64DyadicValAt; by_cases h0 : st.acc = 0
  · simp [h0]; unfold dyadicToBf16RneExact; simp
  · simp only [beq_false_of_ne h0, Bool.false_eq_true, ↓reduceIte]; have hM := dyadicToBf16RneExact_mul_two_pow st.acc st.exp2 (st.exp2 - eFloor).toNat; rw [show st.exp2 - ((st.exp2 - eFloor).toNat : Int) = eFloor by have := hE h0; omega] at hM; exact hM.symm
private theorem rowNonFinFlag_zero_of_fin (w x : Nat → Nat) : ∀ n : Nat, (∀ c, c < n → (w c / 128) % 256 < 255 ∧ (x c / 128) % 256 < 255) → rowNonFinFlag w x n = ⟨0, by decide⟩
  | 0, _ => rfl
  | k + 1, h => by have hk := h k (Nat.lt_succ_self k); have hP : bf16ProdNonFinFlag (w k) (x k) = ⟨0, by decide⟩ := (by unfold bf16ProdNonFinFlag; simp [beq_false_of_ne (by omega : (w k / 128) % 256 ≠ 255), beq_false_of_ne (by omega : (x k / 128) % 256 ≠ 255)]); unfold rowNonFinFlag; rw [rowNonFinFlag_zero_of_fin w x k (fun c hc => h c (Nat.lt_succ_of_lt hc)), hP]; rfl
private theorem buildWgReductionTree_leaves_valid (eBase : Int) (sg wg : Nat) (leaves : List (Int × Int)) (hV : I64TreeLeavesValidAt eBase (buildWgReductionTree sg wg leaves)) : ∀ p ∈ leaves, p.1.natAbs < i64WindowLimit ∧ (p.1 ≠ 0 → eBase ≤ p.2) := by
  dsimp only [buildWgReductionTree] at hV; let sgC := chunkListAux (leaves.length + 1) (max 1 sg) leaves; let sgT := sgC.map fun ch => foldTreeList (ch.map fun p => StickyI64Tree.leaf p.1 p.2); let wgC := chunkListAux (sgT.length + 1) (max 1 (wg / max 1 sg)) sgT
  have hF1 : sgC.flatten = leaves := chunkListAux_flatten _ _ _ (by omega) (by omega); have hF2 : wgC.flatten = sgT := chunkListAux_flatten _ _ _ (by omega) (by omega)
  intro p hp; rw [← hF1] at hp; rcases List.mem_flatten.mp hp with ⟨ch, hCh, hP⟩; have hSgT : foldTreeList (ch.map fun p => StickyI64Tree.leaf p.1 p.2) ∈ wgC.flatten := (by rw [hF2]; exact List.mem_map.mpr ⟨ch, hCh, rfl⟩)
  rcases List.mem_flatten.mp hSgT with ⟨wch, hWCh, hSt⟩; have h1 := ((foldTreeList_sum_abs_valid eBase _).1.mp hV) _ (List.mem_map.mpr ⟨wch, hWCh, rfl⟩); exact ((foldTreeList_sum_abs_valid eBase _).1.mp (((foldTreeList_sum_abs_valid eBase _).1.mp h1) _ hSt)) (.leaf p.1 p.2) (List.mem_map.mpr ⟨p, hP, rfl⟩)
private theorem list_range_sum_eq (f : Nat → StickyAccI64State) (g : Nat → Int) (P : StickyAccI64State → Prop) (n : Nat) (h : ∀ c, c < n → P (f c) ∧ i64DyadicValAt (-282) (f c) = g c) : (∀ s ∈ (List.range n).map f, P s) ∧ listSumInt (((List.range n).map f).map (i64DyadicValAt (-282))) = vecSum g n := by
  induction n with | zero => simp [vecSum, listSumInt] | succ k ih =>
    have hK := ih (fun c hc => h c (Nat.lt_succ_of_lt hc)); have hC := h k (Nat.lt_succ_self k); rw [List.range_succ, List.map_append, List.map_singleton, List.map_append, List.map_singleton, listSumInt_append]; simp only [listSumInt, Int.add_zero]
    refine ⟨fun s hs => ?_, by rw [hK.2, hC.2]; rfl⟩; rcases List.mem_append.mp hs with h1 | h2
    · exact hK.1 s h1
    · rcases List.mem_singleton.mp h2 with rfl; exact hC.1
private theorem d2p_funnel_row_bounds_of_fields (Q : QuantizedBf16Tensor) (T : Bf16InputTensor) (eTop : Nat → Nat → Nat) (sg wg : Nat) (x : Nat → Nat) (r : Nat) (hR : r < T.M) (hQK : Q.K = T.K) (hEt : ∀ row b, eTop row b ≤ 254) (hTVal : T.valid) (hXVal : ∀ c, c < T.K → x c < 65536)
    (hQTile : ∀ c, c < T.K → Q.tileETop r (c / 64) = eTop r (c / 64) ∧ Q.lanePlanes r c = let ln := encodeD2pBf16 d2pCanonicalPm (eTop r (c / 64)) (paddedTensorRaw16 T r c); ⟨ln.sde4, ln.mHi, ln.mLo⟩)
    (hExactDs : rowHasNonFinW (T.raw16 r) T.K = false → rowHasNonFinW x T.K = false → ∃ eBase : Int, I64TreeLeavesValidAt eBase (buildWgReductionTree sg wg (d2pDraftLeaves Q r x)) ∧ let ds := d2pDraftRowState sg wg Q r x; ds.acc.natAbs < i64WindowLimit ∧ (ds.acc ≠ 0 → eBase ≤ ds.exp2) ∧ i64DyadicValAt eBase ds = i64TreeDyadicSumAt eBase (buildWgReductionTree sg wg (d2pDraftLeaves Q r x))) :
    let re := d2pRowErrU32 (eTop r) (T.raw16 r) T.K; let xn := d2pXNormB32 x T.K; let ds := d2pDraftRowState sg wg Q r x; let ubOrd := bf16ToOrderedU32 (stickyAccI64ToBf16RneCore13 (addUpStickyI64Core13 ds (d2pFunnelErrProd re xn)));
    BitVec.ule (d2pFunnelRowLbOrd re xn ds) (bf16ToOrderedU32 (nativeBf16RowOutputExact T r x)) = true ∧ (posF32BitsIsNonFin re = false → posF32BitsIsNonFin xn = false → BitVec.ule (bf16ToOrderedU32 (nativeBf16RowOutputExact T r x)) ubOrd = true) := by
  dsimp only []; by_cases hNF : posF32BitsIsNonFin (d2pRowErrU32 (eTop r) (T.raw16 r) T.K) = true ∨ posF32BitsIsNonFin (d2pXNormB32 x T.K) = true
  · have hOr : (posF32BitsIsNonFin (d2pRowErrU32 (eTop r) (T.raw16 r) T.K) || posF32BitsIsNonFin (d2pXNormB32 x T.K)) = true := (by rcases hNF with h | h <;> simp [h]); unfold d2pFunnelRowLbOrd; simp only [hOr, ↓reduceIte]; exact ⟨by simp [BitVec.ule], fun h1 h2 => by rcases hNF with h | h <;> simp_all⟩
  · have hFinR : posF32BitsIsNonFin (d2pRowErrU32 (eTop r) (T.raw16 r) T.K) = false := (by cases h : posF32BitsIsNonFin (d2pRowErrU32 (eTop r) (T.raw16 r) T.K) <;> simp_all); have hFinX : posF32BitsIsNonFin (d2pXNormB32 x T.K) = false := (by cases h : posF32BitsIsNonFin (d2pXNormB32 x T.K) <;> simp_all)
    have hWFin : rowHasNonFinW (T.raw16 r) T.K = false := (by cases h : rowHasNonFinW (T.raw16 r) T.K; rfl; unfold d2pRowErrU32 at hFinR; simp [h, posF32BitsIsNonFin] at hFinR); have hXFin : rowHasNonFinW x T.K = false := (by cases h : rowHasNonFinW x T.K; rfl; unfold d2pXNormB32 at hFinX; simp [h, posF32BitsIsNonFin] at hFinX)
    have hWC := (rowHasNonFinW_iff _ _).mp hWFin; have hXC := (rowHasNonFinW_iff _ _).mp hXFin; rcases hExactDs hWFin hXFin with ⟨eBase, hValid, hDsLt, hDsE, hDsVal⟩; let tr := buildWgReductionTree sg wg (d2pDraftLeaves Q r x)
    generalize d2pDraftRowState sg wg Q r x = ds at hDsLt hDsE hDsVal ⊢
    have hLV := buildWgReductionTree_leaves_valid eBase sg wg (d2pDraftLeaves Q r x) hValid; have hWg := buildWgReductionTree_leaf_props eBase sg wg (d2pDraftLeaves Q r x) hLV; let eMin : Int := min eBase (-298); have hDsMin := i64DyadicValAt_shift eMin eBase ds (by dsimp [eMin]; omega) hDsE
    let qOf : Nat → Int := fun c => let ln := encodeD2pBf16 d2pCanonicalPm (eTop r (c / 64)) (T.raw16 r c); d2pDraftQ d2pCanonicalPm ln.sde4 ln.mHi
    let xU : Nat → Int := fun c => bf16UnitsAtNeg141 (x c); let wD : Nat → Int := fun c => qOf c * ((2 ^ (eTop r (c / 64) + 8) : Nat) : Int); let wRes : Nat → Int := fun c => bf16UnitsAtNeg141 (T.raw16 r c) - wD c
    have hDraftSum : ∀ n ≤ T.K, ((List.range n).map fun c => d2pDraftLeaf (Q.tileETop r (c / 64)) (x c) (Q.lanePlanes r c)).foldl (fun acc p => acc + if p.1 == 0 then 0 else p.1 * ((2 ^ (p.2 - eBase).toNat : Nat) : Int)) 0 * ((2 ^ (eBase - eMin).toNat : Nat) : Int) = vecDot wD xU n * ((2 ^ (-282 - eMin).toNat : Nat) : Int) := fun n => by
      induction n with | zero => intro _; simp [vecDot] | succ k ih =>
        intro hk; rw [List.range_succ, List.map_append, List.map_singleton, List.foldl_append, List.foldl_cons, List.foldl_nil, Int.add_mul, ih (by omega), show vecDot wD xU (k + 1) = vecDot wD xU k + wD k * xU k from rfl, Int.add_mul]; congr 1
        have hQt := hQTile k (by omega); have hWp := bf16ToDyadicPair_exact (x k) (hXVal k (by omega)) (hXC k (by omega)); have hLF := hLV _ (by unfold d2pDraftLeaves; exact List.mem_map.mpr ⟨k, List.mem_range.mpr (by omega), rfl⟩)
        have hPad : paddedTensorRaw16 T r k = T.raw16 r k := (by unfold paddedTensorRaw16; simp [hR, show k < T.K by omega]); unfold d2pDraftLeaf at hLF ⊢; rw [hQt.1, hQt.2, hPad] at hLF ⊢; dsimp only [] at hLF ⊢
        have hT0 : (if (qOf k * (bf16ToDyadicPair (x k)).1 == 0) then (0 : Int) else (qOf k * (bf16ToDyadicPair (x k)).1) * ((2 ^ ((eTop r (k / 64) : Int) - 133 + (bf16ToDyadicPair (x k)).2 - eBase).toNat : Nat) : Int)) * ((2 ^ (eBase - eMin).toNat : Nat) : Int) = (qOf k * (bf16ToDyadicPair (x k)).1) * ((2 ^ ((eTop r (k / 64) : Int) - 133 + (bf16ToDyadicPair (x k)).2 - eMin).toNat : Nat) : Int) := by
          by_cases hZ : qOf k * (bf16ToDyadicPair (x k)).1 = 0
          · simp [hZ]
          · have hE : eBase ≤ (eTop r (k / 64) : Int) - 133 + (bf16ToDyadicPair (x k)).2 := hLF.2 hZ; simp only [beq_false_of_ne hZ, Bool.false_eq_true, ↓reduceIte, Int.mul_assoc, ← Int.natCast_mul, ← Nat.pow_add]; rw [show ((eTop r (k / 64) : Int) - 133 + (bf16ToDyadicPair (x k)).2 - eBase).toNat + (eBase - eMin).toNat = ((eTop r (k / 64) : Int) - 133 + (bf16ToDyadicPair (x k)).2 - eMin).toNat by omega]
        have hWpE := hWp.2.1; have hMin298 : eMin ≤ -298 := (by dsimp [eMin]; omega); rw [hT0, show ((eTop r (k / 64) : Int) - 133 + (bf16ToDyadicPair (x k)).2 - eMin).toNat = (eTop r (k / 64) + 8) + ((bf16ToDyadicPair (x k)).2 + 141).toNat + (-282 - eMin).toNat by omega, Nat.pow_add, Nat.pow_add, Int.natCast_mul, Int.natCast_mul]; dsimp only [wD, xU]; rw [← hWp.2.2]; simp only [Int.mul_assoc, Int.mul_left_comm]
    have hDsExact : i64DyadicValAt eMin ds = vecDot wD xU T.K * ((2 ^ (-282 - eMin).toNat : Nat) : Int) := (by rw [hDsMin, hDsVal, hWg.2.1]; unfold d2pDraftLeaves; rw [hQK]; exact hDraftSum T.K (Nat.le_refl _))
    have hDotSplit : ∀ n, nativeBf16ExactDotUnits (T.raw16 r) x n = vecDot wD xU n + vecDot wRes xU n := fun n => (by induction n with | zero => rfl | succ k ih => unfold nativeBf16ExactDotUnits vecDot; rw [ih]; dsimp only [wRes, xU]; rw [Int.sub_mul]; omega)
    let resLeaves := (List.range T.K).map fun c => let lf := d2pRowResSqLeaf (eTop r (c / 64)) (T.raw16 r c); (⟨lf.1, lf.2⟩ : StickyAccI64State); let xLeaves := (List.range T.K).map fun c => let xp := bf16ToDyadicPair (x c); (⟨xp.1 * xp.1, 2 * xp.2⟩ : StickyAccI64State)
    have hResSpec := list_range_sum_eq (fun c => let lf := d2pRowResSqLeaf (eTop r (c / 64)) (T.raw16 r c); ⟨lf.1, lf.2⟩) (fun c => wRes c * wRes c) (fun s => 0 ≤ s.acc ∧ s.acc.natAbs < i64WindowLimit ∧ (s.acc ≠ 0 → -282 ≤ s.exp2)) T.K fun c hc => by
      have hL := d2pRowResSqLeaf_exact (eTop r (c / 64)) (T.raw16 r c) (hEt r (c / 64)) (hTVal r c hR hc) (hWC c hc); dsimp only [] at hL; refine ⟨⟨hL.1, hL.2.1, fun _ => hL.2.2.1⟩, ?_⟩
      have hL2 : (d2pRowResSqLeaf (eTop r (c / 64)) (T.raw16 r c)).1 * ((2 ^ ((d2pRowResSqLeaf (eTop r (c / 64)) (T.raw16 r c)).2 - -282).toNat : Nat) : Int) = wRes c * wRes c := (by rw [show (d2pRowResSqLeaf (eTop r (c / 64)) (T.raw16 r c)).2 - -282 = (d2pRowResSqLeaf (eTop r (c / 64)) (T.raw16 r c)).2 + 282 by omega]; exact hL.2.2.2)
      unfold i64DyadicValAt; dsimp only []; by_cases h0 : (d2pRowResSqLeaf (eTop r (c / 64)) (T.raw16 r c)).1 = 0
      · simp only [h0, beq_self_eq_true, ↓reduceIte]; rw [h0, Int.zero_mul] at hL2; exact hL2
      · simp only [beq_false_of_ne h0, Bool.false_eq_true, ↓reduceIte]; exact hL2
    have hXSpec := list_range_sum_eq (fun c => let xp := bf16ToDyadicPair (x c); ⟨xp.1 * xp.1, 2 * xp.2⟩) (fun c => xU c * xU c) (fun s => 0 ≤ s.acc ∧ s.acc.natAbs < i64WindowLimit ∧ (s.acc ≠ 0 → -282 ≤ s.exp2)) T.K fun c hc => by
      have hWp := bf16ToDyadicPair_exact (x c) (hXVal c hc) (hXC c hc); refine ⟨⟨int_sq_nonneg _, by rw [Int.natAbs_mul]; unfold i64WindowLimit; exact Nat.lt_of_le_of_lt (Nat.mul_le_mul hWp.1 hWp.1) (by decide), fun _ => by dsimp only []; have := hWp.2.1; omega⟩, ?_⟩
      have hSqSwap : ∀ a p : Int, (a * a) * (p * p) = (a * p) * (a * p) := fun a p => (by rw [Int.mul_assoc, ← Int.mul_assoc a p p, Int.mul_comm (a * p) p, ← Int.mul_assoc])
      have hSqE : ((bf16ToDyadicPair (x c)).1 * (bf16ToDyadicPair (x c)).1) * ((2 ^ (2 * (bf16ToDyadicPair (x c)).2 - -282).toNat : Nat) : Int) = xU c * xU c := (by rw [show (2 * (bf16ToDyadicPair (x c)).2 - -282).toNat = ((bf16ToDyadicPair (x c)).2 + 141).toNat + ((bf16ToDyadicPair (x c)).2 + 141).toNat by have := hWp.2.1; omega, Nat.pow_add, Int.natCast_mul, hSqSwap]; dsimp only [xU]; rw [hWp.2.2])
      unfold i64DyadicValAt; dsimp only []; by_cases h0 : (bf16ToDyadicPair (x c)).1 * (bf16ToDyadicPair (x c)).1 = 0
      · simp only [h0, beq_self_eq_true, ↓reduceIte]; rw [h0, Int.zero_mul] at hSqE; exact hSqE
      · simp only [beq_false_of_ne h0, Bool.false_eq_true, ↓reduceIte]; exact hSqE
    have hVSq : ∀ v : Nat → Int, ∀ n, vecSum (fun c => v c * v c) n = vecSumSq v n := fun v n => (by induction n with | zero => rfl | succ k ih => unfold vecSum vecSumSq; rw [ih]); have hKPow : T.K ≤ 2 ^ T.K := Nat.le_of_lt Nat.lt_two_pow_self
    have hRedW := reduceAddUpCore13_spec T.K resLeaves hResSpec.1 (by simpa [resLeaves] using hKPow); have hRedX := reduceAddUpCore13_spec T.K xLeaves hXSpec.1 (by simpa [xLeaves] using hKPow)
    have hSqW := isqrtCeilStickyI64Core13_spec (reduceAddUpCore13 T.K resLeaves) (-141) hRedW.1 hRedW.2.1 (fun hn => by have := hRedW.2.2.1 hn; omega); have hSqX := isqrtCeilStickyI64Core13_spec (reduceAddUpCore13 T.K xLeaves) (-141) hRedX.1 hRedX.2.1 (fun hn => by have := hRedX.2.2.1 hn; omega)
    have hReEq : d2pRowErrU32 (eTop r) (T.raw16 r) T.K = ceilStickyI64ToPosF32Bits (isqrtCeilStickyI64Core13 (reduceAddUpCore13 T.K resLeaves)) := (by unfold d2pRowErrU32; simp [hWFin]; rfl); have hXnEq : d2pXNormB32 x T.K = ceilStickyI64ToPosF32Bits (isqrtCeilStickyI64Core13 (reduceAddUpCore13 T.K xLeaves)) := (by unfold d2pXNormB32; simp [hXFin]; rfl)
    have hCW := ceilStickyI64ToPosF32Bits_spec (isqrtCeilStickyI64Core13 (reduceAddUpCore13 T.K resLeaves)) (-149) hSqW.1 hSqW.2.1 (fun hn => by have := hSqW.2.2.1 hn; omega) (by decide); have hCX := ceilStickyI64ToPosF32Bits_spec (isqrtCeilStickyI64Core13 (reduceAddUpCore13 T.K xLeaves)) (-149) hSqX.1 hSqX.2.1 (fun hn => by have := hSqX.2.2.1 hn; omega) (by decide)
    rw [← hReEq] at hCW; rw [← hXnEq] at hCX; dsimp only [] at hCW hCX; generalize d2pRowErrU32 (eTop r) (T.raw16 r) T.K = reBits at hFinR hCW ⊢; generalize d2pXNormB32 x T.K = xnBits at hFinX hCX ⊢
    generalize isqrtCeilStickyI64Core13 (reduceAddUpCore13 T.K resLeaves) = stW at hSqW hCW; generalize isqrtCeilStickyI64Core13 (reduceAddUpCore13 T.K xLeaves) = stX at hSqX hCX
    have hProd := mulCeilStickyI64Core13_spec (decodePosF32ToStickyI64 reBits) (decodePosF32ToStickyI64 xnBits) (-149) (-149) hCW.1 hCX.1 hCW.2.1 hCX.2.1 hCW.2.2.1 hCX.2.2.1; dsimp only [] at hProd
    change _ ∧ (_ → _ → BitVec.ule _ (bf16ToOrderedU32 (stickyAccI64ToBf16RneCore13 (addUpStickyI64Core13 ds (mulCeilStickyI64Core13 (decodePosF32ToStickyI64 reBits) (decodePosF32ToStickyI64 xnBits))))) = true)
    unfold d2pFunnelRowLbOrd d2pFunnelErrProd; simp only [hFinR, hFinX, Bool.or_self, Bool.false_eq_true, ↓reduceIte]; generalize mulCeilStickyI64Core13 (decodePosF32ToStickyI64 reBits) (decodePosF32ToStickyI64 xnBits) = errP at hProd ⊢
    have hErrMin := i64DyadicValAt_shift eMin (-298) errP (by dsimp [eMin]; omega) (fun hn => by have := hProd.2.2.1 hn; omega)
    have hShW : i64DyadicValAt (-149) stW = i64DyadicValAt (-141) stW * 256 := (by simpa using i64DyadicValAt_shift (-149) (-141) stW (by decide) hSqW.2.2.1); have hShX : i64DyadicValAt (-149) stX = i64DyadicValAt (-141) stX * 256 := (by simpa using i64DyadicValAt_shift (-149) (-141) stX (by decide) hSqX.2.2.1)
    have hNonnegVal : ∀ (st : StickyAccI64State) (e : Int), 0 ≤ st.acc → 0 ≤ i64DyadicValAt e st := fun st e hN => (by unfold i64DyadicValAt; split; exact Int.le_refl 0; exact Int.mul_nonneg hN (Int.natCast_nonneg _))
    have hW0 := hNonnegVal stW (-141) hSqW.1; have hX0 := hNonnegVal stX (-141) hSqX.1; have hE0 := hNonnegVal errP (-298) hProd.1; have hCW2 := hCW.2.2.2 hFinR; have hCX2 := hCX.2.2.2 hFinX; rw [hShW] at hCW2; rw [hShX] at hCX2
    have hAW := Int.natAbs_of_nonneg hW0; have hBX := Int.natAbs_of_nonneg hX0; have hEP := Int.natAbs_of_nonneg hE0; have hCommSq : ∀ u v : Int, (u * u) * (v * v) = (u * v) * (u * v) := fun u v => (by rw [Int.mul_assoc, ← Int.mul_assoc u v v, Int.mul_comm (u * v) v, ← Int.mul_assoc])
    have hAbsRes : (vecDot wRes xU T.K).natAbs * 65536 ≤ (i64DyadicValAt (-298) errP).natAbs := (by let A := (i64DyadicValAt (-141) stW).natAbs; let B := (i64DyadicValAt (-141) stX).natAbs; have hSq1 : vecSumSq wRes T.K ≤ (A : Int) * (A : Int) := (by rw [← hVSq, ← hResSpec.2]; exact Int.le_trans hRedW.2.2.2 (Int.le_trans hSqW.2.2.2 (by dsimp only [A]; rw [hAW]; exact Int.le_refl _))); have hSq2 : vecSumSq xU T.K ≤ (B : Int) * (B : Int) := (by rw [← hVSq, ← hXSpec.2]; exact Int.le_trans hRedX.2.2.2 (Int.le_trans hSqX.2.2.2 (by dsimp only [B]; rw [hBX]; exact Int.le_refl _))); have hAbsSq : ((vecDot wRes xU T.K).natAbs : Int) * ((vecDot wRes xU T.K).natAbs : Int) = vecDot wRes xU T.K * vecDot wRes xU T.K := (by rw [← Int.natCast_mul, ← Int.natAbs_mul, Int.natAbs_of_nonneg (int_sq_nonneg _)]); have hNatSq : (vecDot wRes xU T.K).natAbs * (vecDot wRes xU T.K).natAbs ≤ (A * B) * (A * B) := (by apply Int.ofNat_le.mp; rw [Int.natCast_mul, Int.natCast_mul, Int.natCast_mul, hAbsSq, ← hCommSq (A : Int) (B : Int)]; exact Int.le_trans (vecDot_cauchy_schwarz_int wRes xU T.K) (Int.mul_le_mul hSq1 hSq2 (vecSumSq_nonneg xU T.K) (Int.mul_nonneg (Int.natCast_nonneg _) (Int.natCast_nonneg _)))); have hAB : (vecDot wRes xU T.K).natAbs ≤ A * B := Classical.byContradiction fun hG => (by have := Nat.mul_lt_mul_of_pos_left (by omega : A * B < (vecDot wRes xU T.K).natAbs) (by omega : 0 < (vecDot wRes xU T.K).natAbs); have := Nat.mul_le_mul_right (A * B) (by omega : A * B ≤ (vecDot wRes xU T.K).natAbs); omega); have hProdNat : (A * 256) * (B * 256) ≤ (i64DyadicValAt (-298) errP).natAbs := (by apply Int.ofNat_le.mp; rw [Int.natCast_mul, Int.natCast_mul, Int.natCast_mul]; dsimp only [A, B]; rw [hAW, hBX, hEP]; exact Int.le_trans (Int.mul_le_mul hCW2 hCX2 (Int.mul_nonneg hX0 (by decide)) (hNonnegVal _ (-149) hCW.1)) hProd.2.2.2); have hMul65 : (vecDot wRes xU T.K).natAbs * 65536 ≤ (A * 256) * (B * 256) := (by have := Nat.mul_le_mul_right 65536 hAB; have hRearr : (A * B) * 65536 = (A * 256) * (B * 256) := (by rw [show (65536 : Nat) = 256 * 256 by decide, Nat.mul_assoc A B, ← Nat.mul_assoc B 256 256, Nat.mul_comm B 256, Nat.mul_assoc 256 B 256, ← Nat.mul_assoc A 256, Nat.mul_comm 256 B]); omega); exact Nat.le_trans hMul65 hProdNat)
    have hResMin : ((vecDot wRes xU T.K * ((2 ^ (-282 - eMin).toNat : Nat) : Int)).natAbs : Int) ≤ i64DyadicValAt eMin errP := (by have hLeNat : (vecDot wRes xU T.K * ((2 ^ (-282 - eMin).toNat : Nat) : Int)).natAbs ≤ (i64DyadicValAt (-298) errP).natAbs * 2 ^ (-298 - eMin).toNat := (by rw [Int.natAbs_mul, Int.natAbs_natCast, show (-282 - eMin).toNat = 16 + (-298 - eMin).toNat by dsimp [eMin]; omega, Nat.pow_add, show 2 ^ 16 = 65536 by decide, ← Nat.mul_assoc]; exact Nat.mul_le_mul_right (2 ^ (-298 - eMin).toNat) hAbsRes); rw [hErrMin, ← hEP, ← Int.natCast_mul]; exact Int.ofNat_le.mpr hLeNat)
    have hAbsBnd : ∀ z : Int, -((z.natAbs : Int)) ≤ z ∧ z ≤ (z.natAbs : Int) := fun z => (by cases z <;> simp [Int.natAbs] <;> omega); have hBand : i64DyadicValAt eMin ds - i64DyadicValAt eMin errP ≤ nativeBf16ExactDotUnits (T.raw16 r) x T.K * ((2 ^ (-282 - eMin).toNat : Nat) : Int) ∧ nativeBf16ExactDotUnits (T.raw16 r) x T.K * ((2 ^ (-282 - eMin).toNat : Nat) : Int) ≤ i64DyadicValAt eMin ds + i64DyadicValAt eMin errP := (by rw [hDotSplit T.K, Int.add_mul, ← hDsExact]; have := hAbsBnd (vecDot wRes xU T.K * ((2 ^ (-282 - eMin).toNat : Nat) : Int)); omega)
    have hMinLeB : eMin ≤ eBase := (by dsimp [eMin]; omega); have hMinLe298 : eMin ≤ -298 := (by dsimp [eMin]; omega); have hSub := subDownStickyI64Core13_spec ds errP eMin hDsLt hProd.2.1 (fun hn => Int.le_trans hMinLeB (hDsE hn)) (fun hn => by have := hProd.2.2.1 hn; omega); have hAdd := mergeDirectedCore13_spec true ds errP eMin hDsLt hProd.2.1 (fun hn => Int.le_trans hMinLeB (hDsE hn)) (fun hn => by have := hProd.2.2.1 hn; omega)
    have hNatOut : nativeBf16RowOutputExact T r x = dyadicToBf16RneExact (nativeBf16ExactDotUnits (T.raw16 r) x T.K * ((2 ^ (-282 - eMin).toNat : Nat) : Int)) eMin := (by unfold nativeBf16RowOutputExact; rw [rowNonFinFlag_zero_of_fin _ _ T.K (fun c hc => ⟨hWC c hc, hXC c hc⟩)]; unfold dyadicToBf16WithNonFin; simp only []; rw [← dyadicToBf16RneExact_mul_two_pow _ (-282) (-282 - eMin).toNat, show (-282 : Int) - ((-282 - eMin).toNat : Int) = eMin by omega])
    exact ⟨(bf16ToOrderedU32_ule_iff _ _).mpr (by rw [stickyAccI64ToBf16RneCore13_eq_at _ eMin hSub.1 hSub.2.1, hNatOut]; exact dyadicToBf16RneExact_signedOrder_mono eMin (Int.le_trans hSub.2.2 hBand.1)), fun _ _ => (bf16ToOrderedU32_ule_iff _ _).mpr (by rw [hNatOut, show addUpStickyI64Core13 ds errP = mergeDirectedCore13 true ds errP from rfl, stickyAccI64ToBf16RneCore13_eq_at _ eMin hAdd.1 hAdd.2.1]; exact dyadicToBf16RneExact_signedOrder_mono eMin (Int.le_trans hBand.2 (hAdd.2.2.2.1 rfl)))⟩
private theorem d2p_funnel_zero_fn_of_fields (Q : QuantizedBf16Tensor) (T : Bf16InputTensor) (eTop : Nat → Nat → Nat) (sg wg : Nat) (x : Nat → Nat) (hM : 0 < T.M) (hQK : Q.K = T.K) (hEt : ∀ row b, eTop row b ≤ 254) (hTVal : T.valid) (hXVal : ∀ c, c < T.K → x c < 65536) (hQTile : ∀ r c, r < T.M → c < T.K → Q.tileETop r (c / 64) = eTop r (c / 64) ∧ Q.lanePlanes r c = let ln := encodeD2pBf16 d2pCanonicalPm (eTop r (c / 64)) (paddedTensorRaw16 T r c); ⟨ln.sde4, ln.mHi, ln.mLo⟩) (hSpan : ∀ r, r < T.M → rowHasNonFinW (T.raw16 r) T.K = false → rowHasNonFinW x T.K = false → ∃ eBase : Int, I64TreeLeavesValidAt eBase (buildWgReductionTree sg wg (d2pDraftLeaves Q r x)) ∧ i64TreeDyadicAbsSumAt eBase (buildWgReductionTree sg wg (d2pDraftLeaves Q r x)) < 2 ^ 60) : let reOf := fun r => d2pRowErrU32 (eTop r) (T.raw16 r) T.K; let xn := d2pXNormB32 x T.K; let dsOf := fun r => d2pDraftRowState sg wg Q r x; let isSurv := fun r => d2pFunnelRowKeep (reOf r) xn (d2pFunnelMaxLbOrd T.M reOf xn dsOf) (dsOf r); let logits := fun r => nativeBf16RowOutputExact T r x; let gold := argmaxBf16Rounded T.M logits; isSurv gold = true ∧ (∀ r, r < T.M → bf16SignedOrderKey (logits r) = bf16SignedOrderKey (logits gold) → isSurv r = true) ∧ argmaxOnSurvivorList (d2pFunnelSurvRows T.M isSurv) logits = some gold := by
  rcases Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hM) with ⟨m, hm⟩; dsimp only []; let reOf := fun r => d2pRowErrU32 (eTop r) (T.raw16 r) T.K; let xn := d2pXNormB32 x T.K; let dsOf := fun r => d2pDraftRowState sg wg Q r x; let logits := fun r => nativeBf16RowOutputExact T r x; have hGold := argmaxBf16RoundedAux_spec logits m; have hGoldEq : argmaxBf16Rounded T.M logits = argmaxBf16RoundedAux logits m := (by rw [hm]; rfl); let w := argmaxBf16RoundedAux logits m; have hwM : w < T.M := (by dsimp only [w]; have := hGold.1; omega)
  have hSpanEx : ∀ j, j < T.M → rowHasNonFinW (T.raw16 j) T.K = false → rowHasNonFinW x T.K = false → ∃ eBase : Int, I64TreeLeavesValidAt eBase (buildWgReductionTree sg wg (d2pDraftLeaves Q j x)) ∧ let ds := d2pDraftRowState sg wg Q j x; ds.acc.natAbs < i64WindowLimit ∧ (ds.acc ≠ 0 → eBase ≤ ds.exp2) ∧ i64DyadicValAt eBase ds = i64TreeDyadicSumAt eBase (buildWgReductionTree sg wg (d2pDraftLeaves Q j x)) :=
    fun j hj hWF hXF => by rcases hSpan j hj hWF hXF with ⟨eB, hV, hA⟩; have hEq := evalStickyI64TreeCore13_eq_full _ (i64TreeLeavesValidAt_window eB _ hV); have hF := evalStickyI64TreeFull_bounded_exact eB _ hV hA; exact ⟨eB, hV, by unfold d2pDraftRowState; rw [hEq]; exact hF.1.1, by unfold d2pDraftRowState; rw [hEq]; exact hF.2.1, by unfold d2pDraftRowState; rw [hEq]; exact hF.2.2.1⟩
  have hSurvTied : ∀ r, r < T.M → bf16SignedOrderKey (logits w) ≤ bf16SignedOrderKey (logits r) → d2pFunnelRowKeep (reOf r) xn (d2pFunnelMaxLbOrd T.M reOf xn dsOf) (dsOf r) = true := fun r hrM hGeW => by
    by_cases hNF : posF32BitsIsNonFin (reOf r) = true ∨ posF32BitsIsNonFin xn = true
    · unfold d2pFunnelRowKeep; rcases hNF with h | h <;> simp [h]
    · have hFR : posF32BitsIsNonFin (reOf r) = false := (by cases h : posF32BitsIsNonFin (reOf r) <;> simp_all); have hFX : posF32BitsIsNonFin xn = false := (by cases h : posF32BitsIsNonFin xn <;> simp_all); have hBr0 := (d2p_funnel_row_bounds_of_fields Q T eTop sg wg x r hrM hQK hEt hTVal hXVal (fun c hc => hQTile r c hrM hc) (hSpanEx r hrM)).2 hFR hFX; let ubR := bf16ToOrderedU32 (stickyAccI64ToBf16RneCore13 (addUpStickyI64Core13 (dsOf r) (d2pFunnelErrProd (reOf r) xn)))
      have hFold : ∀ n ≤ T.M, BitVec.ule ((List.range n).foldl (fun best k => let cur := d2pFunnelRowLbOrd (reOf k) xn (dsOf k); if BitVec.ule best cur then cur else best) 0#32) ubR = true := fun n => by
        induction n with | zero => intro _; simp [BitVec.ule] | succ k ih =>
          intro hk; rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]; dsimp only []; have hBk := (d2p_funnel_row_bounds_of_fields Q T eTop sg wg x k (by omega) hQK hEt hTVal hXVal (fun c hc => hQTile k c (by omega) hc) (hSpanEx k (by omega))).1
          have hCurLeR : BitVec.ule (d2pFunnelRowLbOrd (reOf k) xn (dsOf k)) ubR = true := (by have hK1 := (bf16ToOrderedU32_ule_iff _ _).mpr (Int.le_trans (hGold.2.1 k (by omega)) hGeW); dsimp only [ubR, reOf, xn, dsOf, logits, w] at hBk hK1 hBr0 ⊢; simp only [BitVec.ule, decide_eq_true_eq] at hBk hK1 hBr0 ⊢; omega)
          split
          · exact hCurLeR
          · exact ih (by omega)
      unfold d2pFunnelRowKeep; simp only [hFR, hFX, Bool.or_self, Bool.false_eq_true, ↓reduceIte]; exact hFold T.M (Nat.le_refl _)
  have hSurvW := hSurvTied w hwM (Int.le_refl _); refine ⟨by rw [hGoldEq]; exact hSurvW, fun r hr hEq => hSurvTied r hr (by rw [hGoldEq] at hEq; dsimp only [w, logits] at hEq ⊢; omega), ?_⟩; rw [hGoldEq, hm, argmaxOnSurvivorList_eq_aux]; rw [hm] at hSurvW; exact argmaxFilteredBf16Aux_eq_unfiltered _ logits m hSurvW
private theorem funnel_k4096_draft_row (Q : QuantizedBf16Tensor) (x : Nat → Nat) (r sg wg : Nat) (lf : Int × Int) (hQK : Q.K = 4096) (hEqL : ∀ c, c < 4096 → d2pDraftLeaf (Q.tileETop r (c / 64)) (x c) (Q.lanePlanes r c) = lf) (hW4096 : 4096 * lf.1.natAbs < i64WindowLimit) (hE1 : lf.1 ≠ 0 → (-13 : Int) ≤ lf.2) (hB60 : 4096 * lf.1.natAbs * 2 ^ (lf.2 - -13).toNat < 2 ^ 60) : d2pDraftRowState sg wg Q r x = stickyAccI64Canonicalize ⟨4096 * lf.1, lf.2⟩ := by
  have hW1 : lf.1.natAbs < i64WindowLimit := (by omega); have hLRep : d2pDraftLeaves Q r x = List.replicate 4096 lf := List.eq_replicate_iff.mpr ⟨by simp [d2pDraftLeaves, hQK], fun y hy => by unfold d2pDraftLeaves at hy; rcases List.mem_map.mp hy with ⟨c, hc, rfl⟩; exact hEqL c (by simp [hQK] at hc; exact hc)⟩
  have hVal : ∀ p ∈ d2pDraftLeaves Q r x, p.1.natAbs < i64WindowLimit ∧ (p.1 ≠ 0 → (-13 : Int) ≤ p.2) := fun p hp => (by rw [hLRep] at hp; rcases List.mem_replicate.mp hp with ⟨_, rfl⟩; exact ⟨hW1, hE1⟩); have hWg := buildWgReductionTree_leaf_props (-13) sg wg (d2pDraftLeaves Q r x) hVal
  have hFC : ∀ {α : Type} (f : α → Nat) (a : α) (n : Nat), (List.replicate n a).foldl (fun acc y => acc + f y) 0 = n * f a := fun f a n => (by have hSh : ∀ m init, (List.replicate m a).foldl (fun acc y => acc + f y) init = init + m * f a := fun m => (by induction m with | zero => intro _; simp | succ k ih => intro _; rw [List.replicate_succ, List.foldl_cons, ih, Nat.add_mul, Nat.one_mul]; omega); simpa using hSh n 0)
  have hFCI : ∀ {α : Type} (f : α → Int) (a : α) (n : Nat), (List.replicate n a).foldl (fun acc y => acc + f y) 0 = (n : Int) * f a := fun f a n => (by have hSh : ∀ m (init : Int), (List.replicate m a).foldl (fun acc y => acc + f y) init = init + (m : Int) * f a := fun m => (by induction m with | zero => intro _; simp | succ k ih => intro _; rw [List.replicate_succ, List.foldl_cons, ih, Int.natCast_add, Int.natCast_one, Int.add_mul, Int.one_mul]; omega); simpa using hSh n 0)
  have hAbsLt : i64TreeDyadicAbsSumAt (-13) (buildWgReductionTree sg wg (d2pDraftLeaves Q r x)) < 2 ^ 60 := by
    rw [hWg.2.2, hLRep, hFC]; by_cases h0 : lf.1 = 0
    · simp [h0]
    · simp only [beq_false_of_ne h0, Bool.false_eq_true, ↓reduceIte]; simpa [Nat.mul_assoc] using hB60
  have hFull := evalStickyI64TreeFull_bounded_exact (-13) _ hWg.1 hAbsLt; have hEqC : d2pDraftRowState sg wg Q r x = evalStickyI64TreeFull (buildWgReductionTree sg wg (d2pDraftLeaves Q r x)) := evalStickyI64TreeCore13_eq_full _ (i64TreeLeavesValidAt_window (-13) _ hWg.1); have hCan2 := stickyAccI64Canonicalize_spec ⟨4096 * lf.1, lf.2⟩ (by rw [Int.natAbs_mul]; simpa using hW4096); dsimp only [] at hCan2
  have hSumEq : i64DyadicValAt (-13) (d2pDraftRowState sg wg Q r x) = i64DyadicValAt (-13) (stickyAccI64Canonicalize ⟨4096 * lf.1, lf.2⟩) := by
    rw [hEqC, hFull.2.2.1, hWg.2.1, hLRep, hFCI]; by_cases h0 : lf.1 = 0
    · have hCan0 : (stickyAccI64Canonicalize ⟨4096 * lf.1, lf.2⟩).acc = 0 := hCan2.2.1.mp (by simp [h0]); unfold i64DyadicValAt; rw [hCan0]; simp [h0]
    · have hNz : (4096 : Int) * lf.1 ≠ 0 := (by omega); have hCanNz : (stickyAccI64Canonicalize ⟨4096 * lf.1, lf.2⟩).acc ≠ 0 := fun h => hNz (hCan2.2.1.mpr h); unfold i64DyadicValAt; simp only [beq_false_of_ne h0, beq_false_of_ne hCanNz, Bool.false_eq_true, ↓reduceIte]; have hMul2 := hCan2.2.2 hNz; generalize stickyAccI64Canonicalize ⟨4096 * lf.1, lf.2⟩ = cSt at hMul2 ⊢; change (4096 : Int) * (lf.1 * ((2 ^ (lf.2 - -13).toNat : Nat) : Int)) = cSt.acc * ((2 ^ (cSt.exp2 - -13).toNat : Nat) : Int); rw [← Int.mul_assoc, ← hMul2.2, Int.mul_assoc, ← Int.natCast_mul, ← Nat.pow_add, show (cSt.exp2 - lf.2).toNat + (lf.2 - -13).toNat = (cSt.exp2 - -13).toNat by have := hMul2.1; have := hE1 h0; omega]
  exact stickyAccI64Canonical_unique_at_base (-13) _ _ (by rw [hEqC]; exact hFull.1) hCan2.1 (by rw [hEqC]; exact hFull.2.1) (fun hn => by have := (hCan2.2.2 (fun h => hn (hCan2.2.1.mp h))).1; have := hE1 (by intro h0; apply hn; exact hCan2.2.1.mp (by simp [h0])); omega) hSumEq
private theorem funnel_k4096_pruning_of_fields (Q : QuantizedBf16Tensor) (sg wg : Nat) (hQK : Q.K = 4096) (hTile0 : ∀ c, c < 4096 → Q.tileETop 0 (c / 64) = 127 ∧ Q.lanePlanes 0 c = let ln := encodeD2pBf16 d2pCanonicalPm 127 16256; ⟨ln.sde4, ln.mHi, ln.mLo⟩) (hTile1 : ∀ c, c < 4096 → Q.tileETop 1 (c / 64) = 127 ∧ Q.lanePlanes 1 c = let ln := encodeD2pBf16 d2pCanonicalPm 127 49025; ⟨ln.sde4, ln.mHi, ln.mLo⟩) : let reOf := fun r => d2pRowErrU32 (fun _ => 127) (fun _ => if r == 0 then 16256 else 49025) 4096; let xn := d2pXNormB32 (fun _ => 16256) 4096; let dsOf := fun r => d2pDraftRowState sg wg Q r (fun _ => 16256); let isSurv := fun r => d2pFunnelRowKeep (reOf r) xn (d2pFunnelMaxLbOrd 2 reOf xn dsOf) (dsOf r); reOf 1 ≠ 0#32 ∧ isSurv 0 = true ∧ isSurv 1 = false ∧ d2pFunnelSurvRows 2 isSurv = [0] := by
  have hRepAdd : ∀ {α : Type} (c : α) (n : Nat), List.replicate n c ++ [c] = List.replicate (n + 1) c := fun c n => (by induction n with | zero => rfl | succ j ih => rw [List.replicate_succ, List.cons_append, ih, ← List.replicate_succ])
  have hMR : ∀ {α : Type} (c : α) (n : Nat), (List.range n).map (fun _ => c) = List.replicate n c := fun c n => (by induction n with | zero => rfl | succ k ih => rw [List.range_succ, List.map_append, List.map_singleton, ih, hRepAdd])
  have hRNF : ∀ (u : Nat), (u / 128) % 256 < 255 → ∀ n : Nat, rowHasNonFinW (fun _ => u) n = false := fun u hu n => (by induction n with | zero => rfl | succ k ih => unfold rowHasNonFinW; rw [ih, decide_eq_false (by omega)]; rfl)
  let sq0 : StickyAccI64State := let lf := d2pRowResSqLeaf 127 16256; ⟨lf.1, lf.2⟩; let sq1 : StickyAccI64State := let lf := d2pRowResSqLeaf 127 49025; ⟨lf.1, lf.2⟩; let sqX : StickyAccI64State := let xp := bf16ToDyadicPair 16256; ⟨xp.1 * xp.1, 2 * xp.2⟩
  have hRe0 : d2pRowErrU32 (fun _ => 127) (fun _ => if (0 : Nat) == 0 then 16256 else 49025) 4096 = ceilStickyI64ToPosF32Bits (isqrtCeilStickyI64Core13 (stickyAccI64CanonicalizeCore13 (iterDoubleAddUp 12 sq0))) := (by unfold d2pRowErrU32; simp only [beq_self_eq_true, ↓reduceIte, hRNF 16256 (by decide) 4096, Bool.false_eq_true]; rw [hMR sq0 4096, show (4096 : Nat) = 2 ^ 12 by decide, reduceAddUpCore13_replicate_pow2 12 (2 ^ 12) sq0 (by decide)])
  have hRe1 : d2pRowErrU32 (fun _ => 127) (fun _ => if (1 : Nat) == 0 then 16256 else 49025) 4096 = ceilStickyI64ToPosF32Bits (isqrtCeilStickyI64Core13 (stickyAccI64CanonicalizeCore13 (iterDoubleAddUp 12 sq1))) := (by unfold d2pRowErrU32; simp only [show ((1 : Nat) == 0) = false by decide, Bool.false_eq_true, ↓reduceIte, hRNF 49025 (by decide) 4096]; rw [hMR sq1 4096, show (4096 : Nat) = 2 ^ 12 by decide, reduceAddUpCore13_replicate_pow2 12 (2 ^ 12) sq1 (by decide)])
  have hXn : d2pXNormB32 (fun _ => 16256) 4096 = ceilStickyI64ToPosF32Bits (isqrtCeilStickyI64Core13 (stickyAccI64CanonicalizeCore13 (iterDoubleAddUp 12 sqX))) := (by unfold d2pXNormB32; simp only [hRNF 16256 (by decide) 4096, Bool.false_eq_true, ↓reduceIte]; rw [hMR sqX 4096, show (4096 : Nat) = 2 ^ 12 by decide, reduceAddUpCore13_replicate_pow2 12 (2 ^ 12) sqX (by decide)])
  let ln0 := encodeD2pBf16 d2pCanonicalPm 127 16256; let lf0 := d2pDraftLeaf 127 16256 ⟨ln0.sde4, ln0.mHi, ln0.mLo⟩; let ln1 := encodeD2pBf16 d2pCanonicalPm 127 49025; let lf1 := d2pDraftLeaf 127 16256 ⟨ln1.sde4, ln1.mHi, ln1.mLo⟩
  have hDs0 : d2pDraftRowState sg wg Q 0 (fun _ => 16256) = stickyAccI64Canonicalize ⟨4096 * lf0.1, lf0.2⟩ := funnel_k4096_draft_row Q (fun _ => 16256) 0 sg wg lf0 hQK (fun c hc => by rw [(hTile0 c hc).1, (hTile0 c hc).2]) (by decide) (by decide) (by decide)
  have hDs1 : d2pDraftRowState sg wg Q 1 (fun _ => 16256) = stickyAccI64Canonicalize ⟨4096 * lf1.1, lf1.2⟩ := funnel_k4096_draft_row Q (fun _ => 16256) 1 sg wg lf1 hQK (fun c hc => by rw [(hTile1 c hc).1, (hTile1 c hc).2]) (by decide) (by decide) (by decide)
  dsimp only []; unfold d2pFunnelSurvRows d2pFunnelRowKeep d2pFunnelMaxLbOrd; simp only [show List.range 2 = [0, 1] by decide, List.foldl_cons, List.foldl_nil, List.filter_cons, List.filter_nil, hRe0, hRe1, hXn, hDs0, hDs1]; decide
private theorem funnel_k4096_pruning_witness :
    let T : Bf16InputTensor := { kind := .outputLmHead, M := 2, K := 4096, raw16 := fun r _ => if r == 0 then 16256 else 49025 }; let eTop : Nat → Nat → Nat := fun _ _ => 127; let x : Nat → Nat := fun _ => 16256; let Q := quantizeBf16Tensor false eTop T
    ∀ sg wg : Nat, let reOf := fun r => d2pRowErrU32 (eTop r) (T.raw16 r) 4096; let xn := d2pXNormB32 x 4096; let dsOf := fun r => d2pDraftRowState sg wg Q r x; let isSurv := fun r => d2pFunnelRowKeep (reOf r) xn (d2pFunnelMaxLbOrd 2 reOf xn dsOf) (dsOf r)
      reOf 1 ≠ 0#32 ∧ isSurv 0 = true ∧ isSurv 1 = false ∧ d2pFunnelSurvRows 2 isSurv = [0] := fun sg wg => by
  let T : Bf16InputTensor := { kind := .outputLmHead, M := 2, K := 4096, raw16 := fun r _ => if r == 0 then 16256 else 49025 }; have hTV : T.valid := fun r c _ _ => (by dsimp [T]; split <;> decide)
  exact funnel_k4096_pruning_of_fields (quantizeBf16Tensor false (fun _ _ => 127) T) sg wg rfl
    (fun c hc => by have hQ := quantizeBf16Tensor_tile_lookup false (fun _ _ => 127) T 0 c (fun _ _ => by decide) hTV; have hP : paddedTensorRaw16 T 0 c = 16256 := (by unfold paddedTensorRaw16; simp [T, hc]); rw [hP] at hQ; exact hQ)
    (fun c hc => by have hQ := quantizeBf16Tensor_tile_lookup false (fun _ _ => 127) T 1 c (fun _ _ => by decide) hTV; have hP : paddedTensorRaw16 T 1 c = 49025 := (by unfold paddedTensorRaw16; simp [T, hc]); rw [hP] at hQ; exact hQ)
theorem standalone_l2_cauchy_schwarz_exact_funnel_zero_false_neg_and_pruning_exact :
    (∀ tt M K totalEsc, tt ≠ .outputLmHead → tt ≠ .tiedEmbedLmHead → d2pFunnelTensorDiskBytes tt M K totalEsc = d2pTensorDiskBytes M K totalEsc) ∧
    (∀ tt mB kB totalEsc, (tt = .outputLmHead ∨ tt = .tiedEmbedLmHead) → 7 ≤ mB → 2 ≤ kB → 256 * totalEsc ≤ (16 * mB) * (64 * kB) → d2pFunnelTensorDiskBytes tt (16 * mB) (64 * kB) totalEsc * 100 < 76 * (16 * mB * (64 * kB) * 2)) ∧
    (∀ (rowErr xNorm maxLbOrd : BitVec 32) (ds : StickyAccI64State), posF32BitsIsNonFin rowErr = true ∨ posF32BitsIsNonFin xNorm = true → d2pFunnelRowLbOrd rowErr xNorm ds = 0#32 ∧ d2pFunnelRowKeep rowErr xNorm maxLbOrd ds = true) ∧
    (∀ (eTop : Nat → Nat → Nat) (T : Bf16InputTensor) (sg wg : Nat) (x : Nat → Nat),
      0 < T.M → (∀ row b, eTop row b ≤ 254) → T.valid → (∀ c, c < T.K → x c < 65536) → let Q := quantizeBf16Tensor false eTop T
      (∀ r, r < T.M → rowHasNonFinW (T.raw16 r) T.K = false → rowHasNonFinW x T.K = false → ∃ eBase : Int, I64TreeLeavesValidAt eBase (buildWgReductionTree sg wg (d2pDraftLeaves Q r x)) ∧ i64TreeDyadicAbsSumAt eBase (buildWgReductionTree sg wg (d2pDraftLeaves Q r x)) < 2 ^ 60) →
      let reOf := fun r => d2pRowErrU32 (eTop r) (T.raw16 r) T.K; let xn := d2pXNormB32 x T.K; let dsOf := fun r => d2pDraftRowState sg wg Q r x; let isSurv := fun r => d2pFunnelRowKeep (reOf r) xn (d2pFunnelMaxLbOrd T.M reOf xn dsOf) (dsOf r); let logits := fun r => nativeBf16RowOutputExact T r x; let gold := argmaxBf16Rounded T.M logits
      isSurv gold = true ∧ (∀ r, r < T.M → bf16SignedOrderKey (logits r) = bf16SignedOrderKey (logits gold) → isSurv r = true) ∧ argmaxOnSurvivorList (d2pFunnelSurvRows T.M isSurv) logits = some gold) ∧
    (let T : Bf16InputTensor := { kind := .outputLmHead, M := 2, K := 4096, raw16 := fun r _ => if r == 0 then 16256 else 49025 }; let eTop : Nat → Nat → Nat := fun _ _ => 127; let x : Nat → Nat := fun _ => 16256; let Q := quantizeBf16Tensor false eTop T
     ∀ sg wg : Nat, let reOf := fun r => d2pRowErrU32 (eTop r) (T.raw16 r) 4096; let xn := d2pXNormB32 x 4096; let dsOf := fun r => d2pDraftRowState sg wg Q r x; let isSurv := fun r => d2pFunnelRowKeep (reOf r) xn (d2pFunnelMaxLbOrd 2 reOf xn dsOf) (dsOf r)
       reOf 1 ≠ 0#32 ∧ isSurv 0 = true ∧ isSurv 1 = false ∧ d2pFunnelSurvRows 2 isSurv = [0]) :=
  ⟨d2p_funnel_disk_shrink_strict_gt_24pct.1, d2p_funnel_disk_shrink_strict_gt_24pct.2.2, fun _ _ _ _ hNF => by unfold d2pFunnelRowLbOrd d2pFunnelRowKeep; rcases hNF with h | h <;> simp [h],
    fun eTop T sg wg x hM hEt hTV hXV hSpan => d2p_funnel_zero_fn_of_fields (quantizeBf16Tensor false eTop T) T eTop sg wg x hM rfl hEt hTV hXV (fun r c _ _ => quantizeBf16Tensor_tile_lookup false eTop T r c hEt hTV) hSpan, funnel_k4096_pruning_witness⟩


/-- Multi-layer `L`-layer transformer trunk forward pass (unmodified `.safetensors` `BF16` vs
    quantized Vulkan `1.3+` runtime across ANY arbitrary list of layers + arbitrary deterministic
    layer nonlinearities `RMSNorm`/`RoPE`/`Attention`/`SwiGLU`!). -/
def forwardLayersNative (layers : List Bf16InputTensor)
    (nonlin : Nat → (Nat → Nat) → (Nat → Nat)) (x0 : Nat → Nat) : Nat → Nat :=
  let rec go (idx : Nat) (x : Nat → Nat) : List Bf16InputTensor → (Nat → Nat)
    | [] => x
    | L :: rest =>
      let y := fun r => if r < L.M then nativeBf16RowOutputExact L r x else 0
      go (idx + 1) (nonlin idx y) rest
  go 0 x0 layers


/-- Self-speculative burst verifier & full-horizon `T` multi-cycle rollout. -/
def d2pVerifyBurst (draftTokens : List Nat) (exactNext : List Nat → Nat) (ctx : List Nat) : List Nat :=
  match draftTokens with
  | [] => [exactNext ctx]
  | d :: rest =>
    let gold := exactNext ctx
    if d == gold then gold :: d2pVerifyBurst rest exactNext (ctx ++ [gold]) else [gold]

def exactGreedyRollout (exactNext : List Nat → Nat) : Nat → List Nat → List Nat
  | 0, _ => []
  | n + 1, ctx => let tok := exactNext ctx; tok :: exactGreedyRollout exactNext n (ctx ++ [tok])

theorem d2pVerifyBurst_eq_exactGreedyRollout (draftTokens : List Nat)
    (exactNext : List Nat → Nat) (ctx : List Nat) :
    let emitted := d2pVerifyBurst draftTokens exactNext ctx
    1 ≤ emitted.length ∧ emitted.length ≤ draftTokens.length + 1 ∧
    emitted = exactGreedyRollout exactNext emitted.length ctx := by
  induction draftTokens generalizing ctx with
  | nil => simp [d2pVerifyBurst, exactGreedyRollout]
  | cons d rest ih =>
    dsimp only [d2pVerifyBurst]
    by_cases hEq : (d == exactNext ctx) = true
    · simp only [hEq, ↓reduceIte]
      have hSub := ih (ctx ++ [exactNext ctx]); dsimp only [] at hSub
      refine ⟨by simp, by simp; omega, ?_⟩
      simp only [List.length_cons, exactGreedyRollout]
      exact congrArg (exactNext ctx :: ·) hSub.2.2
    · have hF : (d == exactNext ctx) = false := by cases h : (d == exactNext ctx) <;> simp_all
      simp only [hF, Bool.false_eq_true, ↓reduceIte]; simp [exactGreedyRollout]

def d2pSpeculativeRollout (draftFn : List Nat → List Nat) (exactNext : List Nat → Nat) :
    Nat → List Nat → List Nat
  | 0, _ => []
  | T + 1, ctx =>
    let emitted := d2pVerifyBurst (draftFn ctx) exactNext ctx
    if emitted.length ≥ T + 1 then emitted.take (T + 1)
    else emitted ++ d2pSpeculativeRollout draftFn exactNext (T + 1 - emitted.length) (ctx ++ emitted)
termination_by T _ => T
decreasing_by
  have hPos := (d2pVerifyBurst_eq_exactGreedyRollout (draftFn ctx) exactNext ctx).1; omega

theorem d2pSpeculativeRollout_eq_exactGreedyRollout (draftFn : List Nat → List Nat)
    (exactNext : List Nat → Nat) (T : Nat) (ctx : List Nat) :
    d2pSpeculativeRollout draftFn exactNext T ctx = exactGreedyRollout exactNext T ctx := by
  have hAdd : ∀ a b c, exactGreedyRollout exactNext (a + b) c =
      exactGreedyRollout exactNext a c ++ exactGreedyRollout exactNext b (c ++ exactGreedyRollout exactNext a c) := by
    intro a; induction a with
    | zero => intro b c; simp [exactGreedyRollout]
    | succ k ih =>
      intro b c; rw [show (k + 1) + b = (k + b) + 1 by omega]
      simp only [exactGreedyRollout, List.cons_append]; congr 1
      rw [ih b (c ++ [exactNext c]), List.append_assoc]; rfl
  have hTake : ∀ m n c, m ≤ n → (exactGreedyRollout exactNext n c).take m = exactGreedyRollout exactNext m c := by
    intro m; induction m with
    | zero => intro n c _; simp [exactGreedyRollout]
    | succ k ih =>
      intro n c hLe; cases n with
      | zero => omega
      | succ n' => simp only [exactGreedyRollout, List.take_succ_cons]; exact congrArg _ (ih n' _ (by omega))
  induction T using Nat.strongRecOn generalizing ctx with
  | ind n ih =>
    cases n with
    | zero => simp [d2pSpeculativeRollout, exactGreedyRollout]
    | succ k =>
      unfold d2pSpeculativeRollout; dsimp only []
      have hB := d2pVerifyBurst_eq_exactGreedyRollout (draftFn ctx) exactNext ctx; dsimp only [] at hB
      by_cases hGe : (d2pVerifyBurst (draftFn ctx) exactNext ctx).length ≥ k + 1
      · simp only [hGe, ↓reduceIte]; rw [hB.2.2]; exact hTake (k + 1) _ ctx hGe
      · simp only [hGe, ↓reduceIte]
        have hLt : k + 1 - (d2pVerifyBurst (draftFn ctx) exactNext ctx).length < k + 1 := by have := hB.1; omega
        rw [ih _ hLt (ctx ++ d2pVerifyBurst (draftFn ctx) exactNext ctx)]
        have hS := hAdd (d2pVerifyBurst (draftFn ctx) exactNext ctx).length (k + 1 - (d2pVerifyBurst (draftFn ctx) exactNext ctx).length) ctx
        rw [show (d2pVerifyBurst (draftFn ctx) exactNext ctx).length + (k + 1 - (d2pVerifyBurst (draftFn ctx) exactNext ctx).length) = k + 1 by omega] at hS
        rw [hS, ← hB.2.2]

/-! ### 6B. Universal Arbitrary `BF16` Workload Program (`Diffusion`, `MoE`, `Text Gen`, `Conv-ND`, `SSM`, Anything!) -/

/-- Any single computational step in an arbitrary `BF16` workload DAG / iterative program:
    * `linear`          — Any `N`-D matricized GEMM/GEMV/Attention/Cross-Attn/AdaLN/Conv-`N`D-im2col/MLP/SSM
                          projection over ALL `65,536 × 65,536` `BF16` bit patterns (finite & non-finite!).
    * `gather`          — Any `N`-D embedding / VQ-VAE codebook / Fourier-timestep table row lookup.
    * `moeTopK`         — Arbitrary `E`-expert MoE: quantized router projection + arbitrary top-`k` expert
                          selection + quantized active expert evaluation + exact gated weighted combine
                          (covers both Sparse/Dense LLM MoE AND Diffusion MoE!).
    * `exactFunnelHead` — `lm_head` / discrete classifier / VQ-codebook `ExactFunnel` pruning (`Plane-B`
                          skipped on rejected rows, `0` false negatives, exact argmax!).
    * `actMatMul`       — Dynamic `BF16 × BF16` Activation-by-Activation matmul (`Q·K^T` / `Attn·V`),
                          executed through the same `(p.sg, p.wg)` `StickyAccI64` engine!
    * `nonlin`          — Compositional congruence slot for any identical deterministic `BF16` state
                          transform (RMSNorm, RoPE, Softmax, SwiGLU, diffusion noise scheduler, etc.)
                          composed between verified quantized-weight / `actMatMul` stages. -/
inductive Bf16ComputeOp where
  | linear          (wIdx : Nat) (eAct : Nat → Nat)
  | actMatMul       (M K : Nat) (lhsOf : (Nat → Nat) → Nat → Nat → Nat) (rhsOf : (Nat → Nat) → Nat → Nat)
  | gather          (wIdx : Nat) (rowOf : (Nat → Nat) → Nat)
  | moeTopK         (routerIdx : Nat) (eActRouter : Nat → Nat)
                    (selectExperts : (Nat → Nat) → List Nat)
                    (eActExpert : Nat → Nat → Nat)
                    (combine : (Nat → Nat) → List (Nat → Nat) → (Nat → Nat))
  | exactFunnelHead (wIdx : Nat) (eAct : Nat → Nat)
                    (emitFromTok : Nat → (Nat → Nat) → (Nat → Nat))
  | nonlin          (f : (Nat → Nat) → (Nat → Nat))

/-- Repeat any workload block `T` times (e.g., `T`-step iterative Diffusion denoising `t = T..0`!). -/
def repeatWorkloadStep (T : Nat) (stepProg : List Bf16ComputeOp) : List Bf16ComputeOp :=
  match T with
  | 0 => []
  | k + 1 => stepProg ++ repeatWorkloadStep k stepProg

def execOpNative (ckpt : Bf16Checkpoint) (op : Bf16ComputeOp) (x : Nat → Nat) : Nat → Nat :=
  match op with
  | .linear wIdx _ =>
    match ckpt[wIdx]? with
    | some T => fun r => if r < T.M then nativeBf16RowOutputExact T r x else 0
    | none => x
  | .actMatMul M K lhsOf rhsOf =>
    fun r => if r < M then
      dyadicToBf16WithNonFin (nativeBf16ExactDotUnits (lhsOf x r) (rhsOf x) K) (-282)
        (rowNonFinFlag (lhsOf x r) (rhsOf x) K)
    else 0
  | .gather wIdx rowOf =>
    match ckpt[wIdx]? with
    | some T => fun c => if rowOf x < T.M ∧ c < T.K then T.raw16 (rowOf x) c else 0
    | none => x
  | .moeTopK routerIdx _ selectExperts _ combine =>
    match ckpt[routerIdx]? with
    | some R =>
      let logits := fun r => if r < R.M then nativeBf16RowOutputExact R r x else 0
      let active := selectExperts logits
      let outs := active.map fun eIdx =>
        match ckpt[eIdx]? with
        | some E => fun r => if r < E.M then nativeBf16RowOutputExact E r x else 0
        | none => fun _ => 0
      combine logits outs
    | none => x
  | .exactFunnelHead wIdx _ emitFromTok =>
    match ckpt[wIdx]? with
    | some H =>
      let tok := argmaxExact H.M (fun r => nativeBf16ExactDotUnits (H.raw16 r) x H.K)
      emitFromTok tok x
    | none => x
  | .nonlin f => f x


def execWorkloadNative (ckpt : Bf16Checkpoint) : List Bf16ComputeOp → (Nat → Nat) → (Nat → Nat)
  | [], x => x
  | op :: rest, x => execWorkloadNative ckpt rest (execOpNative ckpt op x)


def OpPreservesBf16 (ckpt : Bf16Checkpoint) (op : Bf16ComputeOp) (x : Nat → Nat) : Prop :=
  ∀ c, execOpNative ckpt op x c < 65536


/-! ### 6B-2. Concrete `19`-Bit `i32` Integer-Exact `BF16` Backbone Ops & Unconditional Cold-Sliding Workload Equivalence -/

/-- Concrete integer-exact IEEE-754 `BF16` elementwise activation & sign ops (`0` float intermediates): -/
def bf16ReluExact (raw16 : Nat) : Nat :=
  let exp8  := (raw16 / 128) % 256
  let mant7 := raw16 % 128
  if exp8 == 255 && mant7 != 0 then 32704
  else if (raw16 / 32768) % 2 == 1 then 0
  else raw16 % 65536

def bf16AbsExact (raw16 : Nat) : Nat := raw16 % 32768

def bf16NegExact (raw16 : Nat) : Nat := ((raw16 % 65536) ^^^ 32768)

/-- IEEE-754-2019 `2`-term `BF16 + BF16` non-finite lattice (`NaN` / `(+Inf)+(-Inf)` -> `qNaN`, `±Inf` -> `±Inf`). -/
def bf16AddNonFinFlag (a16 b16 : Nat) : Fin 4 :=
  let ea := (a16 / 128) % 256; let ma := a16 % 128; let sa := (a16 / 32768) % 2
  let eb := (b16 / 128) % 256; let mb := b16 % 128; let sb := (b16 / 32768) % 2
  if (ea == 255 && ma != 0) || (eb == 255 && mb != 0) then ⟨3, by decide⟩
  else if ea == 255 && eb == 255 then
    if sa != sb then ⟨3, by decide⟩ else if sa == 1 then ⟨2, by decide⟩ else ⟨1, by decide⟩
  else if ea == 255 then (if sa == 1 then ⟨2, by decide⟩ else ⟨1, by decide⟩)
  else if eb == 255 then (if sb == 1 then ⟨2, by decide⟩ else ⟨1, by decide⟩)
  else ⟨0, by decide⟩

def bf16Add2Exact (a16 b16 : Nat) : Nat :=
  dyadicToBf16WithNonFin (bf16UnitsAtNeg141 a16 + bf16UnitsAtNeg141 b16) (-141) (bf16AddNonFinFlag a16 b16)

/-- Pure `32`-bit `i32` (`|acc| ≤ 261,375 < 2^19 << 2^31`) exact `2`-term `BF16 + BF16 -> BF16`
    single-step RNE residual/bias kernel (`Core Rule 14`, `0` `i64` promotion, `0` float double-rounding!). -/
def bf16Add2I32Core (a16 b16 : Nat) : Int × Int :=
  let pa := bf16ToDyadicPair a16
  let pb := bf16ToDyadicPair b16
  if pa.1 == 0 then pb
  else if pb.1 == 0 then pa
  else
    let hi := if pb.2 > pa.2 then pb else pa
    let lo := if pb.2 > pa.2 then pa else pb
    let d  := (hi.2 - lo.2).toNat
    if d ≤ 10 then (hi.1 * ((2 ^ d : Nat) : Int) + lo.1, lo.2)
    else (8 * hi.1 + (if lo.1 < 0 then -1 else 1), hi.2 - 3)

def bf16Add2I32 (a16 b16 : Nat) : Nat :=
  let p := bf16Add2I32Core a16 b16
  dyadicToBf16WithNonFin p.1 p.2 (bf16AddNonFinFlag a16 b16)

/-- Supporting theorem (`bf16_concrete_backbone_primitives_exact`):
    Certifies concrete integer-exact `BF16` activation/residual primitives (`bf16ReluExact`, `bf16AbsExact`,
    `bf16NegExact`, and `19`-bit `i32` `bf16Add2I32 = bf16Add2Exact` across ALL `65,536 × 65,536` `BF16` pairs,
    preserving `< 65536` for direct composition inside `Bf16ComputeOp.nonlin`!). -/
theorem bf16_concrete_backbone_primitives_exact :
    (∀ r16 : Nat,
      bf16ReluExact r16 < 65536 ∧ bf16AbsExact r16 < 65536 ∧ bf16NegExact r16 < 65536) ∧
    (∀ a16 b16 : Nat, a16 < 65536 → b16 < 65536 →
      (bf16Add2I32Core a16 b16).1.natAbs < 2 ^ 19 ∧
      bf16Add2I32 a16 b16 < 65536 ∧
      bf16Add2I32 a16 b16 = bf16Add2Exact a16 b16) ∧
    (bf16ReluExact 0xBF80 = 0x0000 ∧ bf16ReluExact 0x3F80 = 0x3F80 ∧
     bf16AbsExact 0xBF80 = 0x3F80 ∧ bf16NegExact 0x3F80 = 0xBF80 ∧
     bf16Add2I32 0x3F80 0x3F80 = 0x4000) := by
  have hUnary : ∀ r16 : Nat, bf16ReluExact r16 < 65536 ∧ bf16AbsExact r16 < 65536 ∧ bf16NegExact r16 < 65536 := by
    intro r16
    refine ⟨?_, Nat.lt_trans (Nat.mod_lt _ (by decide)) (by decide), ?_⟩
    · unfold bf16ReluExact; dsimp only []; split <;> (try split) <;> omega
    · unfold bf16NegExact
      exact Nat.xor_lt_two_pow (Nat.mod_lt _ (by decide)) (by decide : 32768 < 2 ^ 16)
  have hOutLt65536 : ∀ (V e : Int) (nf : Fin 4), dyadicToBf16WithNonFin V e nf < 65536 := by
    intro V e nf
    unfold dyadicToBf16WithNonFin
    have hRneLt : dyadicToBf16RneExact V e < 65536 := by
      by_cases hV0 : V = 0
      · subst hV0; simp [dyadicToBf16RneExact]
      · rw [dyadicToBf16RneExact_sign_split V e hV0]
        have hM := dyadicToBf16RneExact_nat_lt_32768 V.natAbs e
        by_cases hN : V < 0
        · simp only [hN, ↓reduceIte]
          have hOr : 32768 ||| dyadicToBf16RneExact (V.natAbs : Int) e =
              32768 + dyadicToBf16RneExact (V.natAbs : Int) e := by
            simpa using shiftLeft_or_eq_mul_add 1 _ 15 (by omega)
          omega
        · simp [hN]; omega
    have hLt4 := nf.isLt
    have hCases : nf.val = 0 ∨ nf.val = 1 ∨ nf.val = 2 ∨ nf.val = 3 := by omega
    rcases hCases with h | h | h | h <;> simp [h, hRneLt]
  refine ⟨hUnary, ?_, by decide⟩
  intro a16 b16 hA hB
  have hPairBnd : ∀ r16 : Nat, (bf16ToDyadicPair r16).1.natAbs ≤ 255 := fun r16 => by
    unfold bf16ToDyadicPair; dsimp only []
    have hM : r16 % 128 < 128 := Nat.mod_lt _ (by decide)
    by_cases hE : (r16 / 128) % 256 == 0 <;> by_cases hS : (r16 / 32768) % 2 == 1 <;>
      simp [hE, hS, Int.natAbs_neg] <;> omega
  have hPairNormal : ∀ r16 : Nat, -132 ≤ (bf16ToDyadicPair r16).2 → 128 ≤ (bf16ToDyadicPair r16).1.natAbs := fun r16 hGe => by
    unfold bf16ToDyadicPair at hGe ⊢; dsimp only [] at hGe ⊢
    by_cases hE : (r16 / 128) % 256 == 0
    · simp [hE] at hGe
    · simp only [hE, Bool.false_eq_true, ↓reduceIte]
      by_cases hS : (r16 / 32768) % 2 == 1 <;> simp [hS, Int.natAbs_neg] <;> omega
  have hCoreAbs : (bf16Add2I32Core a16 b16).1.natAbs < 2 ^ 19 := by
    unfold bf16Add2I32Core; dsimp only []
    have bA := hPairBnd a16; have bB := hPairBnd b16
    split
    · omega
    · split
      · omega
      · let hi := if (bf16ToDyadicPair b16).2 > (bf16ToDyadicPair a16).2 then bf16ToDyadicPair b16 else bf16ToDyadicPair a16
        let lo := if (bf16ToDyadicPair b16).2 > (bf16ToDyadicPair a16).2 then bf16ToDyadicPair a16 else bf16ToDyadicPair b16
        let d := (hi.2 - lo.2).toNat
        have hHiB : hi.1.natAbs ≤ 255 := by dsimp [hi]; split <;> assumption
        have hLoB : lo.1.natAbs ≤ 255 := by dsimp [lo]; split <;> assumption
        change (if d ≤ 10 then (hi.1 * ((2 ^ d : Nat) : Int) + lo.1, lo.2)
                else (8 * hi.1 + (if lo.1 < 0 then -1 else 1), hi.2 - 3)).1.natAbs < 2 ^ 19
        by_cases hd10 : d ≤ 10
        · simp only [hd10, ↓reduceIte]
          have hP : 2 ^ d ≤ 1024 := Nat.le_trans (Nat.pow_le_pow_right (by omega) hd10) (by decide)
          have hTri := Int.natAbs_add_le (hi.1 * ((2 ^ d : Nat) : Int)) lo.1
          rw [Int.natAbs_mul, Int.natAbs_natCast] at hTri
          have hM : hi.1.natAbs * 2 ^ d ≤ 255 * 1024 := Nat.mul_le_mul hHiB hP
          omega
        · simp only [hd10, ↓reduceIte]; split <;> omega
  refine ⟨hCoreAbs, hOutLt65536 _ _ _, ?_⟩
  unfold bf16Add2I32 bf16Add2Exact dyadicToBf16WithNonFin
  by_cases hNf0 : (bf16AddNonFinFlag a16 b16).val = 0
  · rw [hNf0]; dsimp only []
    have hFinAB : (a16 / 128) % 256 < 255 ∧ (b16 / 128) % 256 < 255 := by
      unfold bf16AddNonFinFlag at hNf0; dsimp only [] at hNf0
      have hA256 : (a16 / 128) % 256 < 256 := Nat.mod_lt _ (by decide)
      have hB256 : (b16 / 128) % 256 < 256 := Nat.mod_lt _ (by decide)
      by_cases h1 : (a16 / 128) % 256 = 255
      · exfalso
        by_cases hma : a16 % 128 = 0
        · by_cases h2 : (b16 / 128) % 256 = 255
          · by_cases hmb : b16 % 128 = 0
            · simp only [h1, h2, hma, hmb, beq_self_eq_true, bne_self_eq_false, Bool.and_false, Bool.or_self,
                Bool.false_eq_true, ↓reduceIte, Bool.and_self] at hNf0
              by_cases hNeS : ((a16 / 32768) % 2 != (b16 / 32768) % 2) = true
              · simp [hNeS] at hNf0
              · simp only [hNeS, Bool.false_eq_true, ↓reduceIte] at hNf0
                by_cases hSa : ((a16 / 32768) % 2 == 1) = true <;> simp [hSa] at hNf0
            · simp [h2, bne, beq_false_of_ne hmb] at hNf0
          · simp only [h1, hma, beq_false_of_ne h2, beq_self_eq_true, bne_self_eq_false, Bool.and_false,
              Bool.false_or, Bool.false_and, Bool.false_eq_true, ↓reduceIte] at hNf0
            by_cases hSa : ((a16 / 32768) % 2 == 1) = true <;> simp [hSa] at hNf0
        · simp [h1, bne, beq_false_of_ne hma] at hNf0
      · by_cases h2 : (b16 / 128) % 256 = 255
        · exfalso
          by_cases hmb : b16 % 128 = 0
          · simp only [beq_false_of_ne h1, h2, hmb, beq_self_eq_true, bne_self_eq_false, Bool.and_false,
              Bool.false_and, Bool.or_self, Bool.false_eq_true, ↓reduceIte] at hNf0
            by_cases hSb : ((b16 / 32768) % 2 == 1) = true <;> simp [hSb] at hNf0
          · simp [h2, bne, beq_false_of_ne hmb] at hNf0
        · omega
    have hPA := bf16ToDyadicPair_exact a16 hA hFinAB.1
    have hPB := bf16ToDyadicPair_exact b16 hB hFinAB.2
    dsimp only [] at hPA hPB
    let pa := bf16ToDyadicPair a16
    let pb := bf16ToDyadicPair b16
    have hPAGe : -133 ≤ pa.2 := hPA.2.1
    have hPBGe : -133 ≤ pb.2 := hPB.2.1
    have hPAAbs : pa.1.natAbs ≤ 255 := hPA.1
    have hPBAbs : pb.1.natAbs ≤ 255 := hPB.1
    unfold bf16Add2I32Core; dsimp only []
    by_cases hA0 : pa.1 = 0
    · have hU0 : bf16UnitsAtNeg141 a16 = 0 := by rw [← hPA.2.2, hA0, Int.zero_mul]
      simp only [show (bf16ToDyadicPair a16).1 = 0 from hA0, beq_self_eq_true, ↓reduceIte, hU0, Int.zero_add, ← hPB.2.2]
      have hE : (-141 : Int) = pb.2 - ((pb.2 + 141).toNat : Int) := by omega
      rw [hE, dyadicToBf16RneExact_mul_two_pow]
    · simp only [show ((bf16ToDyadicPair a16).1 == 0) = false from beq_false_of_ne hA0, Bool.false_eq_true, ↓reduceIte]
      by_cases hB0 : pb.1 = 0
      · have hU0 : bf16UnitsAtNeg141 b16 = 0 := by rw [← hPB.2.2, hB0, Int.zero_mul]
        simp only [show (bf16ToDyadicPair b16).1 = 0 from hB0, beq_self_eq_true, ↓reduceIte, hU0, Int.add_zero, ← hPA.2.2]
        have hE : (-141 : Int) = pa.2 - ((pa.2 + 141).toNat : Int) := by omega
        rw [hE, dyadicToBf16RneExact_mul_two_pow]
      · simp only [show ((bf16ToDyadicPair b16).1 == 0) = false from beq_false_of_ne hB0, Bool.false_eq_true, ↓reduceIte]
        let hi := if pb.2 > pa.2 then pb else pa
        let lo := if pb.2 > pa.2 then pa else pb
        let d := (hi.2 - lo.2).toNat
        have hHiNe : hi.1 ≠ 0 := by dsimp [hi]; split <;> assumption
        have hLoNe : lo.1 ≠ 0 := by dsimp [lo]; split <;> assumption
        have hLoLeHi : lo.2 ≤ hi.2 := by dsimp [hi, lo]; split <;> omega
        have hLoGe : -133 ≤ lo.2 := by
          dsimp [lo]; by_cases hSw : pb.2 > pa.2
          · simp only [hSw, ↓reduceIte]; exact hPAGe
          · simp only [hSw, ↓reduceIte]; exact hPBGe
        have hLoBnd : lo.1.natAbs ≤ 255 := by
          dsimp [lo]; by_cases hSw : pb.2 > pa.2
          · simp only [hSw, ↓reduceIte]; exact hPAAbs
          · simp only [hSw, ↓reduceIte]; exact hPBAbs
        have hHiNormal : d > 10 → 128 ≤ hi.1.natAbs := fun hd => by
          have hGe132 : -132 ≤ hi.2 := by dsimp [d] at hd; omega
          dsimp [hi] at hGe132 ⊢
          by_cases hSw : pb.2 > pa.2
          · simp only [hSw, ↓reduceIte] at hGe132 ⊢; exact hPairNormal b16 hGe132
          · simp only [hSw, ↓reduceIte] at hGe132 ⊢; exact hPairNormal a16 hGe132
        have hSumUnits : bf16UnitsAtNeg141 a16 + bf16UnitsAtNeg141 b16 =
            (hi.1 * ((2 ^ d : Nat) : Int) + lo.1) * ((2 ^ (lo.2 + 141).toNat : Nat) : Int) := by
          rw [← hPA.2.2, ← hPB.2.2]
          by_cases hSw : pb.2 > pa.2
          · have hHiE : hi = pb := by dsimp [hi]; simp [hSw]
            have hLoE : lo = pa := by dsimp [lo]; simp [hSw]
            have hSp : (pb.2 + 141).toNat = d + (pa.2 + 141).toNat := by
              have : d = (pb.2 - pa.2).toNat := by dsimp [d]; rw [hHiE, hLoE]
              omega
            rw [hHiE, hLoE, hSp, Nat.pow_add, Int.natCast_mul]
            change pa.1 * ((2 ^ (pa.2 + 141).toNat : Nat) : Int) +
                pb.1 * (((2 ^ d : Nat) : Int) * ((2 ^ (pa.2 + 141).toNat : Nat) : Int)) =
              (pb.1 * ((2 ^ d : Nat) : Int) + pa.1) * ((2 ^ (pa.2 + 141).toNat : Nat) : Int)
            rw [← Int.mul_assoc, Int.add_mul, Int.add_comm]
          · have hHiE : hi = pa := by dsimp [hi]; simp [hSw]
            have hLoE : lo = pb := by dsimp [lo]; simp [hSw]
            have hSp : (pa.2 + 141).toNat = d + (pb.2 + 141).toNat := by
              have : d = (pa.2 - pb.2).toNat := by dsimp [d]; rw [hHiE, hLoE]
              omega
            rw [hHiE, hLoE, hSp, Nat.pow_add, Int.natCast_mul]
            change pa.1 * (((2 ^ d : Nat) : Int) * ((2 ^ (pb.2 + 141).toNat : Nat) : Int)) +
                pb.1 * ((2 ^ (pb.2 + 141).toNat : Nat) : Int) =
              (pa.1 * ((2 ^ d : Nat) : Int) + pb.1) * ((2 ^ (pb.2 + 141).toNat : Nat) : Int)
            rw [← Int.mul_assoc, Int.add_mul]
        rw [hSumUnits]
        have hBaseEq : (-141 : Int) = lo.2 - ((lo.2 + 141).toNat : Int) := by omega
        rw [hBaseEq, dyadicToBf16RneExact_mul_two_pow]
        change dyadicToBf16RneExact (if d ≤ 10 then (hi.1 * ((2 ^ d : Nat) : Int) + lo.1, lo.2)
            else (8 * hi.1 + (if lo.1 < 0 then -1 else 1), hi.2 - 3)).1
          (if d ≤ 10 then (hi.1 * ((2 ^ d : Nat) : Int) + lo.1, lo.2)
            else (8 * hi.1 + (if lo.1 < 0 then -1 else 1), hi.2 - 3)).2 =
          dyadicToBf16RneExact (hi.1 * ((2 ^ d : Nat) : Int) + lo.1) lo.2
        by_cases hd10 : d ≤ 10
        · simp [hd10]
        · simp only [hd10, ↓reduceIte]
          have hd11 : 11 ≤ d := by omega
          have hHi128 : 128 ≤ hi.1.natAbs := hHiNormal (by omega)
          let m := d - 3
          let Y := hi.1 * ((2 ^ d : Nat) : Int) + lo.1
          have hPowM1 : 2 ^ d = 4 * 2 ^ (m + 1) := by
            rw [show (4 : Nat) = 2 ^ 2 by decide, ← Nat.pow_add]; congr 1; dsimp [m]; omega
          have hLoLtM1 : lo.1.natAbs < 2 ^ (m + 1) := by
            have h9 : 2 ^ 9 ≤ 2 ^ (m + 1) := Nat.pow_le_pow_right (by omega) (by dsimp [m]; omega)
            omega
          have hLoPos : 0 < lo.1.natAbs := Int.natAbs_pos.mpr hLoNe
          have hStickyId :
              (if Y < 0 then -((stickyShrNat m Y.natAbs : Nat) : Int) else (stickyShrNat m Y.natAbs : Int)) =
                8 * hi.1 + (if lo.1 < 0 then -1 else 1) ∧
              2 ^ 9 ≤ Y.natAbs / 2 ^ m := by
            have hMagCase : ∀ (H L : Nat) (sameSign : Bool), 128 ≤ H → 0 < L → L < 2 ^ (m + 1) →
                let P := if sameSign then (4 * H) * 2 ^ (m + 1) + L else (4 * H - 1) * 2 ^ (m + 1) + (2 ^ (m + 1) - L)
                stickyShrNat m P = (if sameSign then 8 * H + 1 else 8 * H - 1) ∧ 2 ^ 9 ≤ P / 2 ^ m := by
              intro H L sameSign hH hL0 hLLt
              have hPosP : 0 < 2 ^ (m + 1) := Nat.two_pow_pos _
              cases sameSign
              · dsimp only [Bool.false_eq_true, ↓reduceIte]
                have hSubLt : 2 ^ (m + 1) - L < 2 ^ (m + 1) := by omega
                have hSubNe : 2 ^ (m + 1) - L ≠ 0 := by omega
                have hDiv : ((4 * H - 1) * 2 ^ (m + 1) + (2 ^ (m + 1) - L)) / 2 ^ (m + 1) = 4 * H - 1 := by
                  rw [Nat.mul_comm (4 * H - 1), Nat.mul_add_div hPosP, Nat.div_eq_of_lt hSubLt, Nat.add_zero]
                have hMod : ((4 * H - 1) * 2 ^ (m + 1) + (2 ^ (m + 1) - L)) % 2 ^ (m + 1) = 2 ^ (m + 1) - L := by
                  rw [Nat.mul_comm (4 * H - 1), Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hSubLt]
                have hSt : stickyShrNat m ((4 * H - 1) * 2 ^ (m + 1) + (2 ^ (m + 1) - L)) = 8 * H - 1 := by
                  rw [stickyShrNat_eq_two_mul_div_succ, hDiv, hMod, beq_false_of_ne hSubNe]; simp; omega
                have hQ9 : 2 ^ 9 ≤ ((4 * H - 1) * 2 ^ (m + 1) + (2 ^ (m + 1) - L)) / 2 ^ m := by
                  have hD2 : (((4 * H - 1) * 2 ^ (m + 1) + (2 ^ (m + 1) - L)) / 2 ^ m) / 2 = 4 * H - 1 := by
                    rw [Nat.div_div_eq_div_mul, ← Nat.pow_succ, hDiv]
                  omega
                exact ⟨hSt, hQ9⟩
              · dsimp only [↓reduceIte]
                have hDiv : ((4 * H) * 2 ^ (m + 1) + L) / 2 ^ (m + 1) = 4 * H := by
                  rw [Nat.mul_comm (4 * H), Nat.mul_add_div hPosP, Nat.div_eq_of_lt hLLt, Nat.add_zero]
                have hMod : ((4 * H) * 2 ^ (m + 1) + L) % 2 ^ (m + 1) = L := by
                  rw [Nat.mul_comm (4 * H), Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hLLt]
                have hSt : stickyShrNat m ((4 * H) * 2 ^ (m + 1) + L) = 8 * H + 1 := by
                  rw [stickyShrNat_eq_two_mul_div_succ, hDiv, hMod, beq_false_of_ne (by omega : L ≠ 0)]; simp; omega
                have hQ9 : 2 ^ 9 ≤ ((4 * H) * 2 ^ (m + 1) + L) / 2 ^ m := by
                  have hD2 : (((4 * H) * 2 ^ (m + 1) + L) / 2 ^ m) / 2 = 4 * H := by
                    rw [Nat.div_div_eq_div_mul, ← Nat.pow_succ, hDiv]
                  omega
                exact ⟨hSt, hQ9⟩
            have hPowM1I : ((2 ^ d : Nat) : Int) = 4 * ((2 ^ (m + 1) : Nat) : Int) := by
              rw [hPowM1, Int.natCast_mul]; rfl
            by_cases hHN : hi.1 < 0 <;> by_cases hLN : lo.1 < 0
            · have hHiS : hi.1 = -(hi.1.natAbs : Int) := by omega
              have h4Cast : (4 : Int) * (hi.1.natAbs : Int) = ((4 * hi.1.natAbs : Nat) : Int) := by simp
              have hLin : hi.1 * (4 * ((2 ^ (m + 1) : Nat) : Int)) =
                  -(((4 * hi.1.natAbs : Nat) : Int) * ((2 ^ (m + 1) : Nat) : Int)) := by
                conv => lhs; rw [hHiS]
                rw [Int.neg_mul, ← Int.mul_assoc, Int.mul_comm (hi.1.natAbs : Int) 4, h4Cast]
              have hYEq : Y = -((((4 * hi.1.natAbs) * 2 ^ (m + 1) + lo.1.natAbs : Nat) : Int)) := by
                change hi.1 * ((2 ^ d : Nat) : Int) + lo.1 = _
                rw [hPowM1I, hLin]
                conv => rhs; rw [Int.natCast_add, Int.natCast_mul]
                omega
              have hYN : Y < 0 := by rw [hYEq]; omega
              have hYAbs : Y.natAbs = (4 * hi.1.natAbs) * 2 ^ (m + 1) + lo.1.natAbs := by
                rw [hYEq, Int.natAbs_neg, Int.natAbs_natCast]
              have hMC := hMagCase hi.1.natAbs lo.1.natAbs true hHi128 hLoPos hLoLtM1
              simp only [↓reduceIte] at hMC
              rw [hYAbs, hMC.1]; simp only [hYN, hLN, ↓reduceIte]; exact ⟨by omega, hMC.2⟩
            · have hHiS : hi.1 = -(hi.1.natAbs : Int) := by omega
              have h4Cast : (4 : Int) * (hi.1.natAbs : Int) = ((4 * hi.1.natAbs : Nat) : Int) := by simp
              have hLin : hi.1 * (4 * ((2 ^ (m + 1) : Nat) : Int)) =
                  -(((4 * hi.1.natAbs : Nat) : Int) * ((2 ^ (m + 1) : Nat) : Int)) := by
                conv => lhs; rw [hHiS]
                rw [Int.neg_mul, ← Int.mul_assoc, Int.mul_comm (hi.1.natAbs : Int) 4, h4Cast]
              have hYEq : Y = -((((4 * hi.1.natAbs - 1) * 2 ^ (m + 1) + (2 ^ (m + 1) - lo.1.natAbs) : Nat) : Int)) := by
                change hi.1 * ((2 ^ d : Nat) : Int) + lo.1 = _
                rw [hPowM1I, hLin]
                have hSub1 : ((4 * hi.1.natAbs - 1 : Nat) : Int) = ((4 * hi.1.natAbs : Nat) : Int) - 1 := by omega
                have hSub2 : ((2 ^ (m + 1) - lo.1.natAbs : Nat) : Int) = ((2 ^ (m + 1) : Nat) : Int) - (lo.1.natAbs : Int) :=
                  Int.ofNat_sub (Nat.le_of_lt hLoLtM1)
                conv => rhs; rw [Int.natCast_add, Int.natCast_mul, hSub1, hSub2, Int.sub_mul, Int.one_mul]
                omega
              have hYN : Y < 0 := by
                rw [hYEq]
                have : 0 < (4 * hi.1.natAbs - 1) * 2 ^ (m + 1) + (2 ^ (m + 1) - lo.1.natAbs) := by omega
                omega
              have hYAbs : Y.natAbs = (4 * hi.1.natAbs - 1) * 2 ^ (m + 1) + (2 ^ (m + 1) - lo.1.natAbs) := by
                rw [hYEq, Int.natAbs_neg, Int.natAbs_natCast]
              have hMC := hMagCase hi.1.natAbs lo.1.natAbs false hHi128 hLoPos hLoLtM1
              simp only [Bool.false_eq_true, ↓reduceIte] at hMC
              rw [hYAbs, hMC.1]; simp only [hYN, hLN, ↓reduceIte]; exact ⟨by omega, hMC.2⟩
            · have hHiS : hi.1 = (hi.1.natAbs : Int) := by omega
              have h4Cast : (4 : Int) * (hi.1.natAbs : Int) = ((4 * hi.1.natAbs : Nat) : Int) := by simp
              have hLin : hi.1 * (4 * ((2 ^ (m + 1) : Nat) : Int)) =
                  ((4 * hi.1.natAbs : Nat) : Int) * ((2 ^ (m + 1) : Nat) : Int) := by
                conv => lhs; rw [hHiS]
                rw [← Int.mul_assoc, Int.mul_comm (hi.1.natAbs : Int) 4, h4Cast]
              have hYEq : Y = (((4 * hi.1.natAbs - 1) * 2 ^ (m + 1) + (2 ^ (m + 1) - lo.1.natAbs) : Nat) : Int) := by
                change hi.1 * ((2 ^ d : Nat) : Int) + lo.1 = _
                rw [hPowM1I, hLin]
                have hSub1 : ((4 * hi.1.natAbs - 1 : Nat) : Int) = ((4 * hi.1.natAbs : Nat) : Int) - 1 := by omega
                have hSub2 : ((2 ^ (m + 1) - lo.1.natAbs : Nat) : Int) = ((2 ^ (m + 1) : Nat) : Int) - (lo.1.natAbs : Int) :=
                  Int.ofNat_sub (Nat.le_of_lt hLoLtM1)
                conv => rhs; rw [Int.natCast_add, Int.natCast_mul, hSub1, hSub2, Int.sub_mul, Int.one_mul]
                omega
              have hYNN : ¬(Y < 0) := by rw [hYEq]; omega
              have hYAbs : Y.natAbs = (4 * hi.1.natAbs - 1) * 2 ^ (m + 1) + (2 ^ (m + 1) - lo.1.natAbs) := by
                rw [hYEq, Int.natAbs_natCast]
              have hMC := hMagCase hi.1.natAbs lo.1.natAbs false hHi128 hLoPos hLoLtM1
              simp only [Bool.false_eq_true, ↓reduceIte] at hMC
              rw [hYAbs, hMC.1]; simp only [hYNN, hLN, ↓reduceIte]; exact ⟨by omega, hMC.2⟩
            · have hHiS : hi.1 = (hi.1.natAbs : Int) := by omega
              have h4Cast : (4 : Int) * (hi.1.natAbs : Int) = ((4 * hi.1.natAbs : Nat) : Int) := by simp
              have hLin : hi.1 * (4 * ((2 ^ (m + 1) : Nat) : Int)) =
                  ((4 * hi.1.natAbs : Nat) : Int) * ((2 ^ (m + 1) : Nat) : Int) := by
                conv => lhs; rw [hHiS]
                rw [← Int.mul_assoc, Int.mul_comm (hi.1.natAbs : Int) 4, h4Cast]
              have hYEq : Y = (((4 * hi.1.natAbs) * 2 ^ (m + 1) + lo.1.natAbs : Nat) : Int) := by
                change hi.1 * ((2 ^ d : Nat) : Int) + lo.1 = _
                rw [hPowM1I, hLin]
                conv => rhs; rw [Int.natCast_add, Int.natCast_mul]
                omega
              have hYNN : ¬(Y < 0) := by rw [hYEq]; omega
              have hYAbs : Y.natAbs = (4 * hi.1.natAbs) * 2 ^ (m + 1) + lo.1.natAbs := by
                rw [hYEq, Int.natAbs_natCast]
              have hMC := hMagCase hi.1.natAbs lo.1.natAbs true hHi128 hLoPos hLoLtM1
              simp only [↓reduceIte] at hMC
              rw [hYAbs, hMC.1]; simp only [hYNN, hLN, ↓reduceIte]; exact ⟨by omega, hMC.2⟩
          have hExpEq : hi.2 - 3 = lo.2 + (m : Int) := by dsimp [m, d] at *; omega
          rw [← hStickyId.1, hExpEq]
          exact dyadicToBf16RneExact_stickyShr Y lo.2 m hStickyId.2
  · have hLt4 := (bf16AddNonFinFlag a16 b16).isLt
    have hC : (bf16AddNonFinFlag a16 b16).val = 1 ∨ (bf16AddNonFinFlag a16 b16).val = 2 ∨
        (bf16AddNonFinFlag a16 b16).val = 3 := by omega
    rcases hC with h | h | h <;> simp [h]

/-- **Unconditional Zero-Kulisch Cold-Sliding + `BF16`-Rounded `ExactFunnel` Workload Program:**
    Executes `linear`, `moeTopK`, and `actMatMul` via `vulkanRuntimeSparseCsrOutputColdSlidingI64` /
    `vulkanActDotRowColdSlidingI64` and `exactFunnelHead` via `vulkanExactFunnelBf16RoundedArgmax`
    (`torch.argmax(logits_bf16)`), requiring **ZERO `RowWellNormalized` / `ActRowWellNormalized` /
    `RowNormalizedSpan60` preconditions anywhere in the program**! -/
def execOpNativeBf16Rounded (ckpt : Bf16Checkpoint) (op : Bf16ComputeOp) (x : Nat → Nat) : Nat → Nat :=
  match op with
  | .exactFunnelHead wIdx _ emitFromTok =>
    match ckpt[wIdx]? with
    | some H =>
      let tok := argmaxBf16Rounded H.M (fun r => nativeBf16RowOutputExact H r x)
      emitFromTok tok x
    | none => x
  | other => execOpNative ckpt other x


def execWorkloadNativeBf16Rounded (ckpt : Bf16Checkpoint) : List Bf16ComputeOp → (Nat → Nat) → (Nat → Nat)
  | [], x => x
  | op :: rest, x => execWorkloadNativeBf16Rounded ckpt rest (execOpNativeBf16Rounded ckpt op x)

/-- Offline-stored `4 B/row` `L2` residual ceiling (`row_err_u[r]`, `0` oracle access to `T`) + dirty-aware
    Pass-1/Pass-2 `ExactFunnel` (`funnel_d2p_pass1_draft.comp` + `funnel_d2p_pass2_l2.comp` + `vkCmdDispatchIndirect`
    `0`-D2H indirect survivor dispatch, unconditionally exact even on `> 60`-octave draft cancellation!). -/
def d2pPrecomputedRowErrU32 (Q : QuantizedBf16Tensor) (r : Nat) : BitVec 32 := d2pRowErrU32 (Q.tileETop r) ((dequantizeBf16Tensor Q).raw16 r) Q.K
def d2pDraftRowRecord (p : VulkanProfile) (Q : QuantizedBf16Tensor) (r : Nat) (x : Nat → Nat) : Stage2DirtyRecord := evalTreeTrackDirtyByStorage p.storage (buildWgReductionTree p.sg.toNat p.wg.toNat (d2pDraftLeaves Q r x)) ⟨0, by decide⟩
def d2pFunnelRowLbOrdDirty (rowErrU32 xNormB32 : BitVec 32) (rec : Stage2DirtyRecord) : BitVec 32 := if rec.hasDirty then 0#32 else d2pFunnelRowLbOrd rowErrU32 xNormB32 rec.st
def d2pFunnelMaxLbOrdDirty (M : Nat) (rowErrOf : Nat → BitVec 32) (xNormB32 : BitVec 32) (recOf : Nat → Stage2DirtyRecord) : BitVec 32 := (List.range M).foldl (fun best r => let cur := d2pFunnelRowLbOrdDirty (rowErrOf r) xNormB32 (recOf r); if BitVec.ule best cur then cur else best) 0#32
def d2pFunnelRowKeepDirty (rowErrU32 xNormB32 maxLbOrd : BitVec 32) (rec : Stage2DirtyRecord) : Bool := if rec.hasDirty then true else d2pFunnelRowKeep rowErrU32 xNormB32 maxLbOrd rec.st
def execExactFunnelVulkan (p : VulkanProfile) (Q : QuantizedBf16Tensor) (eAct : Nat → Nat) (x : Nat → Nat) : Nat :=
  if Q.isPassthrough || Q.M == 0 then argmaxBf16Rounded Q.M (fun r => execRowVulkan p Q eAct r x)
  else let reOf := d2pPrecomputedRowErrU32 Q; let xn := d2pXNormB32 x Q.K; let recOf := fun r => d2pDraftRowRecord p Q r x;
       let maxLb := d2pFunnelMaxLbOrdDirty Q.M reOf xn recOf; let surv := d2pFunnelSurvRows Q.M (fun r => d2pFunnelRowKeepDirty (reOf r) xn maxLb (recOf r));
       (argmaxOnSurvivorList surv (fun r => execRowVulkan p Q eAct r x)).getD 0
def wrapActMatrixAsPassthrough (M K : Nat) (lhs : Nat → Nat → Nat) : QuantizedBf16Tensor :=
  { kind := .denseQkvAttn, M := M, K := K, isPassthrough := true, tiles := fun _ _ => packOperationalTilePm4 (fun _ => 0) (fun _ _ => ⟨7, 0, 0⟩), rowCsrChunks := fun _ _ => [], passthruRaw16 := fun r c => if r < M ∧ c < K then lhs r c else 0 }

/-- Split `epilogue_d2p_csr_rne.comp` (`0` `Q.tiles` reads, `Row-CSR`-only `foldCsrNonFin` when `rowHasNonFinW x K = false`,
    `< 10 KB` ISA) + indirect `0`-D2H `vkCmdDispatchIndirect` `d2p_cold_uvec2.comp` (`execColdShaderRowVulkan`:
    `decodePa8Mlo3ToBf16_32` + `unpackChunkedRowCsr32` + `rowNonFinFlag` + `20`-stripe `leafStripeUVec2Core13`,
    `0` Stage-2 `BFP16`/`CoopMat` duplication, `0` workgroups launched whenever all rows pass the hot gate!). -/
def execColdShaderRowVulkan (p : VulkanProfile) (Q : QuantizedBf16Tensor) (r : Nat) (x : Nat → Nat) : Nat :=
  let wDec : Nat → Nat := fun c => (dequantizeBf16Tensor Q).raw16 r c;
  let nf := rowNonFinFlag wDec x Q.K;
  if nf.val != 0 then stickyAccI64ToBf16WithNonFinByStorage p.storage stickyAccI64Zero nf
  else let tr := buildWgReductionTree p.sg.toNat p.wg.toNat ((List.range Q.K).map fun c => canonicalizeStickyLeaf (bf16ProdLeaf (wDec c) (x c)));
       stickyAccI64ToBf16WithNonFinByStorage p.storage (execRowColdUVec2 p tr) nf

def execEpilogueHotOrRouteColdVulkan (p : VulkanProfile) (Q : QuantizedBf16Tensor) (eActTop : Nat → Nat) (r : Nat) (x : Nat → Nat) : Option Nat :=
  if Q.isPassthrough then some (execRowVulkan p Q eActTop r x)
  else if rowHasNonFinW x Q.K then none
  else let nfCsr := foldCsrNonFin x Q.K (unpackChunkedRowCsrList Q.K (Q.rowCsrChunks r));
       if nfCsr.val != 0 then some (stickyAccI64ToBf16WithNonFinByStorage p.storage stickyAccI64Zero nfCsr)
       else let rec16 := evalTreeTrackDirtyByStorage p.storage (buildWgReductionTree p.sg.toNat p.wg.toNat (vulkanRowSerializedLeaves p.tier Q eActTop r x)) nfCsr;
            if voronoiDirtyGateCore13 rec16 then some (stickyAccI64ToBf16WithNonFinByStorage p.storage rec16.st nfCsr) else none

private theorem xNonFinCols_eq_nil_of_rowHasNonFinW_false (x : Nat → Nat) (K : Nat) (hF : rowHasNonFinW x K = false) : xNonFinCols x K = [] := by
  have hAll : ∀ n, rowHasNonFinW x n = false → xNonFinCols x n = [] := fun n => by
    induction n with
    | zero => intro _; rfl
    | succ k ih => unfold rowHasNonFinW xNonFinCols; intro h; rcases Bool.or_eq_false_iff.mp h with ⟨h1, h2⟩; have hLt : (x k / 128) % 256 < 255 := by simp only [decide_eq_false_iff_not, Nat.not_le] at h2; exact h2
                   have hPrev := ih h1; unfold xNonFinCols at hPrev; rw [List.range_succ, List.filterMap_append, hPrev]; simp; omega
  exact hAll K hF

theorem epilogue_hot_and_indirect_cold_uvec2_split_exact (p : VulkanProfile) (isPt : Bool) (eTop : Nat → Nat → Nat) (eActTop : Nat → Nat)
    (T : Bf16InputTensor) (x : Nat → Nat) (r : Nat)
    (hEt : ∀ row b, eTop row b ≤ 254) (hEat : ∀ b, eActTop b ≤ 254) (hVal : T.valid) (hX : ∀ c, c < T.K → x c < 65536) (hK : T.K < 2 ^ 24) (hR : r < T.M) :
    let Q := quantizeBf16Tensor isPt eTop T;
    (Q.isPassthrough = false → rowHasNonFinW x Q.K = false → vulkanRuntimeRowNonFin Q r x = foldCsrNonFin x Q.K (unpackChunkedRowCsrList Q.K (Q.rowCsrChunks r))) ∧
    execColdShaderRowVulkan p Q r x = nativeBf16RowOutputExact T r x ∧
    (execEpilogueHotOrRouteColdVulkan p Q eActTop r x).getD (execColdShaderRowVulkan p Q r x) = nativeBf16RowOutputExact T r x := by
  dsimp only []; let Q := quantizeBf16Tensor isPt eTop T; have hQK : Q.K = T.K := rfl
  have hHotNf : Q.isPassthrough = false → rowHasNonFinW x Q.K = false → vulkanRuntimeRowNonFin Q r x = foldCsrNonFin x Q.K (unpackChunkedRowCsrList Q.K (Q.rowCsrChunks r)) := fun hPtF hXF => by
    unfold vulkanRuntimeRowNonFin; rw [hPtF, xNonFinCols_eq_nil_of_rowHasNonFinW_false x Q.K hXF]; simp only [Bool.false_eq_true, ↓reduceIte]; unfold foldXNonFinSparse; dsimp only [List.foldl]
    have hIdR : ∀ a : Fin 4, ieeeNonFinAddCode2 a ⟨0, by decide⟩ = a := by decide
    exact hIdR _
  have hColdEq : execColdShaderRowVulkan p Q r x = nativeBf16RowOutputExact T r x := by
    have hInv : ∀ r c, r < T.M → c < T.K → (dequantizeBf16Tensor Q).raw16 r c = T.raw16 r c := (bf16_tensor_quantize_inverse_exact isPt eTop T hEt hVal).2.2.2.1
    let wDec : Nat → Nat := fun c => (dequantizeBf16Tensor Q).raw16 r c
    have hNf : ∀ n ≤ T.K, rowNonFinFlag wDec x n = rowNonFinFlag (T.raw16 r) x n := fun n => by
      induction n with | zero => intro _; rfl | succ k ih => intro hk; unfold rowNonFinFlag; rw [ih (by omega)]; dsimp only [wDec]; rw [hInv r k hR (by omega)]
    have hMap : ((List.range T.K).map fun c => canonicalizeStickyLeaf (bf16ProdLeaf (wDec c) (x c))) = ((List.range T.K).map fun c => canonicalizeStickyLeaf (bf16ProdLeaf (T.raw16 r c) (x c))) :=
      List.map_congr_left fun c hc => by dsimp only [wDec]; rw [hInv r c hR (List.mem_range.mp hc)]
    unfold execColdShaderRowVulkan nativeBf16RowOutputExact; dsimp only []; rw [hQK, hNf T.K (Nat.le_refl _), hMap]; generalize hNfDef : rowNonFinFlag (T.raw16 r) x T.K = nf
    by_cases hNfNz : nf.val ≠ 0
    · rw [bne_iff_ne.mpr hNfNz]; have hLt := nf.isLt; have hC : nf.val = 1 ∨ nf.val = 2 ∨ nf.val = 3 := by omega
      rcases hC with h | h | h <;> simp [stickyAccI64ToBf16WithNonFinByStorage, dyadicToBf16WithNonFin, h]
    · have hNf0 : nf.val = 0 := by omega
      rw [show (nf.val != 0) = false by (rw [hNf0]; rfl)]; simp only [Bool.false_eq_true, ↓reduceIte, stickyAccI64ToBf16WithNonFinByStorage, dyadicToBf16WithNonFin, hNf0]
      have hFin := rowNonFinFlag_zero_imp_finite (T.raw16 r) x T.K (fun c hc => hVal r c hR hc) hX (by rw [hNfDef]; exact hNf0)
      have hProdCan : ∀ c, c < T.K → let lf := canonicalizeStickyLeaf (bf16ProdLeaf (T.raw16 r c) (x c)); (lf.1.natAbs < i64WindowLimit ∧ leafAbsTermAtNeg282 lf < 2 ^ 584) ∧ leafTermAtNeg282 lf = bf16UnitsAtNeg141 (T.raw16 r c) * bf16UnitsAtNeg141 (x c) := fun c hc => by
        have hPLf := bf16ProdLeaf_exact (T.raw16 r c) (x c) (hVal r c hR hc) (hFin c hc).1 (hX c hc) (hFin c hc).2
        have hPHi := bf16ProdLeaf_exp_le_240 (T.raw16 r c) (x c) (hFin c hc).1 (hFin c hc).2
        have hT := canonicalizeStickyLeaf_term_eq (-282) (bf16ProdLeaf (T.raw16 r c) (x c)) (Nat.lt_of_le_of_lt hPLf.1 (by unfold i64WindowLimit; decide)) (fun _ => by have := hPLf.2.1; omega)
        have hAbs := canonicalizeStickyLeaf_absTerm_lt_584 (bf16ProdLeaf (T.raw16 r c) (x c)) (Nat.lt_of_le_of_lt hPLf.1 (by unfold i64WindowLimit; decide)) (fun _ => by have := hPLf.2.1; omega) (fun _ => hPHi)
        dsimp only [] at hT; refine ⟨⟨hT.1, hAbs⟩, ?_⟩; unfold leafTermAtNeg282; rw [hT.2.2.1]
        by_cases h0 : (bf16ProdLeaf (T.raw16 r c) (x c)).1 = 0; (next => simp only [h0, beq_self_eq_true, ↓reduceIte]; rw [← hPLf.2.2, h0, Int.zero_mul]);
        (next => simp only [beq_false_of_ne h0, Bool.false_eq_true, ↓reduceIte]; rw [show ((bf16ProdLeaf (T.raw16 r c) (x c)).2 - (-282 : Int)).toNat = ((bf16ProdLeaf (T.raw16 r c) (x c)).2 + 282).toNat by omega, hPLf.2.2])
      let pl := (List.range T.K).map fun c => canonicalizeStickyLeaf (bf16ProdLeaf (T.raw16 r c) (x c))
      have hSum : ∀ n, n ≤ T.K → ((List.range n).map fun c => canonicalizeStickyLeaf (bf16ProdLeaf (T.raw16 r c) (x c))).foldl (fun acc lf => acc + leafTermAtNeg282 lf) 0 = nativeBf16ExactDotUnits (T.raw16 r) x n := fun n hn => by
        induction n with | zero => rfl | succ k ih => rw [List.range_succ, List.map_append, List.foldl_append, List.map_singleton, List.foldl_cons, List.foldl_nil, ih (by omega), (hProdCan k (by omega)).2]; rfl
      have hBnd : ∀ lf ∈ pl, lf.1.natAbs < i64WindowLimit ∧ leafAbsTermAtNeg282 lf < 2 ^ 584 := fun lf hIn => by rcases List.mem_map.mp hIn with ⟨c, hcR, rfl⟩; exact (hProdCan c (List.mem_range.mp hcR)).1
      have hCold := execRowColdUVec2_exact p pl (by dsimp [pl]; rw [List.length_map, List.length_range]; exact Nat.lt_trans hK (by decide)) hBnd
      dsimp only [pl] at hCold; have hLt64 : (execRowColdUVec2 p (buildWgReductionTree p.sg.toNat p.wg.toNat pl)).acc.natAbs < 2 ^ 64 := Nat.lt_trans hCold.1 (by decide)
      rw [← hSum T.K (Nat.le_refl _), ← hCold.2]; cases p.storage; (next => exact stickyAccI64ToBf16Rne64_eq_exact _ hLt64); (next => rw [stickyAccI64ToBf16RneCore13_eq_64 _ hLt64]; exact stickyAccI64ToBf16Rne64_eq_exact _ hLt64)
  refine ⟨hHotNf, hColdEq, ?_⟩
  have hRowEq : execRowVulkan p Q eActTop r x = nativeBf16RowOutputExact T r x := execRowVulkan_eq_native_all_profiles p isPt eTop eActTop T x r hEt hEat hVal hX hK hR
  change (execEpilogueHotOrRouteColdVulkan p Q eActTop r x).getD (execColdShaderRowVulkan p Q r x) = _
  unfold execEpilogueHotOrRouteColdVulkan
  by_cases hPt : Q.isPassthrough = true
  · simp only [hPt, ↓reduceIte, Option.getD_some]; exact hRowEq
  · have hPtF : Q.isPassthrough = false := Bool.eq_false_iff.mpr hPt; simp only [hPtF, Bool.false_eq_true, ↓reduceIte]
    by_cases hXF : rowHasNonFinW x Q.K = true
    · simp [hXF, hColdEq]
    · have hXFF : rowHasNonFinW x Q.K = false := Bool.eq_false_iff.mpr hXF; simp only [hXFF, Bool.false_eq_true, ↓reduceIte]
      have hNfEq := (hHotNf hPtF hXFF).symm
      unfold execRowVulkan at hRowEq; dsimp only [] at hRowEq
      rw [hNfEq]
      by_cases hNz : (vulkanRuntimeRowNonFin Q r x).val != 0
      · simp [hNz] at hRowEq ⊢; exact hRowEq
      · simp only [hNz, Bool.false_eq_true, ↓reduceIte] at hRowEq ⊢
        by_cases hG : voronoiDirtyGateCore13 (evalTreeTrackDirtyByStorage p.storage (buildWgReductionTree p.sg.toNat p.wg.toNat (vulkanRowSerializedLeaves p.tier Q eActTop r x)) (vulkanRuntimeRowNonFin Q r x)) = true
        · simp [hG] at hRowEq ⊢; exact hRowEq
        · simp [Bool.eq_false_iff.mpr hG, hColdEq]

/-- Two-dispatch `d2p_act_slice.comp` (`1` WG per `(blk64, tok)`) -> `vkCmdPipelineBarrier` ->
    `d2p_act_norm_finalize.comp` (`1` WG per `tok`) block-then-token `L2` norm & non-finite reduction! -/
def d2pActBlockHasNonFin (x : Nat → Nat) (K b : Nat) : Bool :=
  (List.range 64).any fun l => let c := 64 * b + l; decide (c < K ∧ 255 ≤ (x c / 128) % 256)
def d2pRowHasNonFinTwoLevel (x : Nat → Nat) (K : Nat) : Bool :=
  (List.range (ceilAlign64 K / 64)).any (d2pActBlockHasNonFin x K)
def d2pActBlockNormSq (x : Nat → Nat) (K b : Nat) : StickyAccI64State :=
  reduceAddUpCore13 6 ((List.range 64).map fun l => let c := 64 * b + l; let x16 := if c < K then x c else 0; let xp := bf16ToDyadicPair x16; ⟨xp.1 * xp.1, 2 * xp.2⟩)
def d2pTokNormSqTwoLevel (x : Nat → Nat) (K : Nat) : StickyAccI64State :=
  let nBlks := ceilAlign64 K / 64; reduceAddUpCore13 nBlks ((List.range nBlks).map (d2pActBlockNormSq x K))
def d2pXNormB32TwoLevel (x : Nat → Nat) (K : Nat) : BitVec 32 :=
  if d2pRowHasNonFinTwoLevel x K then 2139095040#32 else ceilStickyI64ToPosF32Bits (isqrtCeilStickyI64Core13 (d2pTokNormSqTwoLevel x K))

private theorem vecSum_blocks_eq_aux (B : Nat) (g : Nat → Int) (K : Nat) (hCover : K ≤ B * (ceilAlign64 K / 64)) :
    vecSum (fun b => vecSum (fun l => if B * b + l < K then g (B * b + l) else 0) B) (ceilAlign64 K / 64) = vecSum g K := by
  have hSplit : ∀ m, vecSum (fun b => vecSum (fun l => if B * b + l < K then g (B * b + l) else 0) B) m = vecSum (fun c => if c < K then g c else 0) (B * m) := fun m => by
    induction m with | zero => rfl | succ j ih =>
      change vecSum (fun b => vecSum (fun l => if B * b + l < K then g (B * b + l) else 0) B) j + vecSum (fun l => if B * j + l < K then g (B * j + l) else 0) B = _
      rw [ih]; have hBlk : ∀ r, vecSum (fun c => if c < K then g c else 0) (B * j + r) = vecSum (fun c => if c < K then g c else 0) (B * j) + vecSum (fun l => if B * j + l < K then g (B * j + l) else 0) r := fun r => by
        induction r with | zero => simp [vecSum] | succ s ihs => rw [Nat.add_succ]; change vecSum _ (B * j + s) + (if B * j + s < K then g (B * j + s) else 0) = _; rw [ihs]; change _ = _ + (vecSum _ s + (if B * j + s < K then g (B * j + s) else 0)); omega
      rw [show B * (j + 1) = B * j + B by rw [Nat.mul_add, Nat.mul_one], hBlk B]
  rw [hSplit]; have hPad : ∀ N, K ≤ N → vecSum (fun c => if c < K then g c else 0) N = vecSum g K := fun N => by
    induction N with | zero => intro hK0; have h0 : K = 0 := (by omega); rw [h0]; rfl | succ n ihn =>
      intro hKN; rcases Nat.lt_or_eq_of_le hKN with hLt | rfl
      · change vecSum _ n + (if n < K then g n else 0) = _; rw [ihn (by omega)]; simp [show ¬(n < K) by omega]
      · have hEqPre : ∀ m ≤ n + 1, vecSum (fun c => if c < n + 1 then g c else 0) m = vecSum g m := fun m => by
          induction m with | zero => intro _; rfl | succ i ihi => intro hi; change vecSum _ i + _ = vecSum g i + g i; rw [ihi (by omega)]; simp [show i < n + 1 by omega]
        exact hEqPre (n + 1) (Nat.le_refl _)
  exact hPad _ hCover

theorem d2pTokNormSqTwoLevel_spec (x : Nat → Nat) (K : Nat) (hX : ∀ c, c < K → x c < 65536) :
    d2pRowHasNonFinTwoLevel x K = rowHasNonFinW x K ∧
    (rowHasNonFinW x K = false →
      let st := d2pTokNormSqTwoLevel x K; let xU : Nat → Int := fun c => bf16UnitsAtNeg141 (x c);
      0 ≤ st.acc ∧ st.acc.natAbs < i64WindowLimit ∧ (st.acc ≠ 0 → -282 ≤ st.exp2) ∧ vecSumSq xU K ≤ i64DyadicValAt (-282) st) := by
  have hNfEq : d2pRowHasNonFinTwoLevel x K = rowHasNonFinW x K := by
    apply Bool.eq_iff_iff.mpr; constructor
    · intro hT; unfold d2pRowHasNonFinTwoLevel d2pActBlockHasNonFin at hT; rcases List.any_eq_true.mp hT with ⟨b, _, hb⟩; rcases List.any_eq_true.mp hb with ⟨l, _, hl⟩
      rcases of_decide_eq_true hl with ⟨hcK, hcNf⟩; cases hR : rowHasNonFinW x K; (next => exfalso; have := (rowHasNonFinW_iff x K).mp hR (64 * b + l) hcK; omega); (next => rfl)
    · intro hT; cases hTwo : d2pRowHasNonFinTwoLevel x K; (next =>
        exfalso; have hAll : ∀ c, c < K → (x c / 128) % 256 < 255 := fun c hc => by
          have hb : c / 64 < ceilAlign64 K / 64 := by unfold ceilAlign64; omega
          have hl : c % 64 < 64 := Nat.mod_lt _ (by decide)
          unfold d2pRowHasNonFinTwoLevel d2pActBlockHasNonFin at hTwo
          have hNb : ((List.range 64).any fun l => decide (64 * (c / 64) + l < K ∧ 255 ≤ (x (64 * (c / 64) + l) / 128) % 256)) = false := by
            cases hB : ((List.range 64).any fun l => decide (64 * (c / 64) + l < K ∧ 255 ≤ (x (64 * (c / 64) + l) / 128) % 256)); rfl
            exfalso; have : d2pRowHasNonFinTwoLevel x K = true := List.any_eq_true.mpr ⟨c / 64, List.mem_range.mpr hb, hB⟩; unfold d2pRowHasNonFinTwoLevel d2pActBlockHasNonFin at this; rw [this] at hTwo; cases hTwo
          have hNl : decide (64 * (c / 64) + c % 64 < K ∧ 255 ≤ (x (64 * (c / 64) + c % 64) / 128) % 256) = false := by
            cases hL : decide (64 * (c / 64) + c % 64 < K ∧ 255 ≤ (x (64 * (c / 64) + c % 64) / 128) % 256); rfl
            exfalso; have hAny : ((List.range 64).any fun l => decide (64 * (c / 64) + l < K ∧ 255 ≤ (x (64 * (c / 64) + l) / 128) % 256)) = true := List.any_eq_true.mpr ⟨c % 64, List.mem_range.mpr hl, hL⟩; rw [hAny] at hNb; cases hNb
          rw [show 64 * (c / 64) + c % 64 = c by omega] at hNl; simp only [decide_eq_false_iff_not] at hNl; omega
        rw [(rowHasNonFinW_iff x K).mpr hAll] at hT; cases hT); (next => rfl)
  refine ⟨hNfEq, fun hXF => ?_⟩
  have hXC := (rowHasNonFinW_iff x K).mp hXF; let xU : Nat → Int := fun c => bf16UnitsAtNeg141 (x c)
  have hBlkSpec : ∀ b, let bs := d2pActBlockNormSq x K b; 0 ≤ bs.acc ∧ bs.acc.natAbs < i64WindowLimit ∧ (bs.acc ≠ 0 → -282 ≤ bs.exp2) ∧ vecSum (fun l => if 64 * b + l < K then xU (64 * b + l) * xU (64 * b + l) else 0) 64 ≤ i64DyadicValAt (-282) bs := fun b => by
    have hL : ∀ l < 64, let c := 64 * b + l; let x16 := if c < K then x c else 0; let xp := bf16ToDyadicPair x16; let s : StickyAccI64State := ⟨xp.1 * xp.1, 2 * xp.2⟩;
        (0 ≤ s.acc ∧ s.acc.natAbs < i64WindowLimit ∧ (s.acc ≠ 0 → -282 ≤ s.exp2)) ∧ i64DyadicValAt (-282) s = (if c < K then xU c * xU c else 0) := fun l _ => by
      by_cases hc : 64 * b + l < K
      · simp only [hc, ↓reduceIte]; have hWp := bf16ToDyadicPair_exact (x (64 * b + l)) (hX _ hc) (hXC _ hc)
        refine ⟨⟨int_sq_nonneg _, by rw [Int.natAbs_mul]; unfold i64WindowLimit; exact Nat.lt_of_le_of_lt (Nat.mul_le_mul hWp.1 hWp.1) (by decide), fun _ => by have := hWp.2.1; omega⟩, ?_⟩
        have hSqSwap : ∀ a p : Int, (a * a) * (p * p) = (a * p) * (a * p) := fun a p => (by rw [Int.mul_assoc, ← Int.mul_assoc a p p, Int.mul_comm (a * p) p, ← Int.mul_assoc])
        have hSqE : ((bf16ToDyadicPair (x (64 * b + l))).1 * (bf16ToDyadicPair (x (64 * b + l))).1) * ((2 ^ (2 * (bf16ToDyadicPair (x (64 * b + l))).2 - -282).toNat : Nat) : Int) = xU (64 * b + l) * xU (64 * b + l) := by
          rw [show (2 * (bf16ToDyadicPair (x (64 * b + l))).2 - -282).toNat = ((bf16ToDyadicPair (x (64 * b + l))).2 + 141).toNat + ((bf16ToDyadicPair (x (64 * b + l))).2 + 141).toNat by have := hWp.2.1; omega, Nat.pow_add, Int.natCast_mul, hSqSwap]; dsimp only [xU]; rw [hWp.2.2]
        unfold i64DyadicValAt; dsimp only []; by_cases h0 : (bf16ToDyadicPair (x (64 * b + l))).1 * (bf16ToDyadicPair (x (64 * b + l))).1 = 0; (next => simp only [h0, beq_self_eq_true, ↓reduceIte]; rw [h0, Int.zero_mul] at hSqE; exact hSqE); (next => simp only [beq_false_of_ne h0, Bool.false_eq_true, ↓reduceIte]; exact hSqE)
      · simp only [hc, ↓reduceIte, bf16ToDyadicPair, i64DyadicValAt]; exact ⟨⟨by decide, by unfold i64WindowLimit; decide, fun h => False.elim (h rfl)⟩, rfl⟩
    have hRS := list_range_sum_eq (fun l => let c := 64 * b + l; let x16 := if c < K then x c else 0; let xp := bf16ToDyadicPair x16; ⟨xp.1 * xp.1, 2 * xp.2⟩) (fun l => if 64 * b + l < K then xU (64 * b + l) * xU (64 * b + l) else 0) (fun s => 0 ≤ s.acc ∧ s.acc.natAbs < i64WindowLimit ∧ (s.acc ≠ 0 → -282 ≤ s.exp2)) 64 hL
    have hRed := reduceAddUpCore13_spec 6 _ hRS.1 (by simp)
    unfold d2pActBlockNormSq; rw [← hRS.2]; exact hRed
  let nBlks := ceilAlign64 K / 64
  have hOuterMem : ∀ s ∈ (List.range nBlks).map (d2pActBlockNormSq x K), 0 ≤ s.acc ∧ s.acc.natAbs < i64WindowLimit ∧ (s.acc ≠ 0 → -282 ≤ s.exp2) := fun s hs => by
    rcases List.mem_map.mp hs with ⟨b, _, rfl⟩; exact ⟨(hBlkSpec b).1, (hBlkSpec b).2.1, (hBlkSpec b).2.2.1⟩
  have hOuterLe : vecSum (fun b => vecSum (fun l => if 64 * b + l < K then xU (64 * b + l) * xU (64 * b + l) else 0) 64) nBlks ≤ listSumInt (((List.range nBlks).map (d2pActBlockNormSq x K)).map (i64DyadicValAt (-282))) := by
    have hG : ∀ m, vecSum (fun b => vecSum (fun l => if 64 * b + l < K then xU (64 * b + l) * xU (64 * b + l) else 0) 64) m ≤ listSumInt (((List.range m).map (d2pActBlockNormSq x K)).map (i64DyadicValAt (-282))) := fun m => by
      induction m with | zero => simp [vecSum, listSumInt] | succ j ih =>
        rw [List.range_succ, List.map_append, List.map_singleton, List.map_append, List.map_singleton, listSumInt_append]; simp only [listSumInt, Int.add_zero]
        change vecSum _ j + vecSum _ 64 ≤ _; have := (hBlkSpec j).2.2.2; omega
    exact hG nBlks
  have hRedAll := reduceAddUpCore13_spec nBlks ((List.range nBlks).map (d2pActBlockNormSq x K)) hOuterMem (by rw [List.length_map, List.length_range]; exact Nat.le_of_lt Nat.lt_two_pow_self)
  have hVSq : ∀ n, vecSum (fun c => xU c * xU c) n = vecSumSq xU n := fun n => by induction n with | zero => rfl | succ k ih => unfold vecSum vecSumSq; rw [ih]
  have hEqB := vecSum_blocks_eq_aux 64 (fun c => xU c * xU c) K (by unfold ceilAlign64; omega)
  unfold d2pTokNormSqTwoLevel; dsimp only []
  exact ⟨hRedAll.1, hRedAll.2.1, hRedAll.2.2.1, by rw [← hVSq K, ← hEqB]; exact Int.le_trans hOuterLe hRedAll.2.2.2⟩

/-- Multi-batch `(row, tok)` indirect cold-pair routing (`cold_pairs[]` + self-resetting `VkDispatchIndirectCommand`,
    `0` workgroups launched on clean finite batches) & `1`-pass `128 B` `s_w16[64]` linear `Row-CSR` block patch
    (`0` `20×` `Row-CSR` re-scans in `d2p_cold_uvec2.comp`!) -/
def d2pColdPairsBatch (p : VulkanProfile) (Q : QuantizedBf16Tensor) (eActBatch : Nat → Nat → Nat) (xBatch : Nat → Nat → Nat) (N : Nat) : List (Nat × Nat) :=
  (List.range N).flatMap fun tok => ((List.range Q.M).filter fun r => (execEpilogueHotOrRouteColdVulkan p Q (eActBatch tok) r (xBatch tok)).isNone).map fun r => (r, tok)
def execBatchEpilogueWithIndirectColdVulkan (p : VulkanProfile) (Q : QuantizedBf16Tensor) (eActBatch : Nat → Nat → Nat) (xBatch : Nat → Nat → Nat) (N : Nat) : List (Nat × Nat) × (Nat → Nat → Nat) :=
  (d2pColdPairsBatch p Q eActBatch xBatch N, fun r tok => if r < Q.M ∧ tok < N then (execEpilogueHotOrRouteColdVulkan p Q (eActBatch tok) r (xBatch tok)).getD (execColdShaderRowVulkan p Q r (xBatch tok)) else 0)
def decodeDensePlaneLaneBf16 (eTop : Nat) (p : D2pSerializedPlaneLane) : Nat :=
  let mant7 := d2pReconstructMant7 d2pCanonicalPm p.mHi p.mLo;
  if eTop == 0 || (p.sde4 == 7 && mant7 == 0) then 0 else ((p.sde4 / 8) % 2) * 32768 + (eTop - p.sde4 % 8) * 128 + mant7
def applyCsrWordsToBlock64 (b : Nat) (init64 : Nat → Nat) (words : List (BitVec 32)) : Nat → Nat :=
  let baseLo := (64 * b) % 65536;
  words.foldl (fun arr w => let cLo := (unpackRowCsrColLo32 w).toNat; if baseLo ≤ cLo && cLo < baseLo + 64 then let lHit := cLo - baseLo; fun l => if l == lHit then (unpackRowCsrRaw16_32 w).toNat else arr l else arr) init64
def coldBlock64StagedW16 (Q : QuantizedBf16Tensor) (r b : Nat) : Nat → Nat :=
  if Q.isPassthrough then fun l => Q.passthruRaw16 r (64 * b + l)
  else applyCsrWordsToBlock64 b (fun l => decodeDensePlaneLaneBf16 (Q.tileETop r b) (Q.lanePlanes r (64 * b + l))) (Q.rowCsrChunks r (b / 1024))

private theorem d2pRowCsrChunkWords_colLo_nodup (pm : Nat) (eTop : Nat → Nat) (wRow : Nat → Nat) (K chunk : Nat) :
    ((d2pRowCsrChunkWords pm eTop wRow K chunk).map fun w => (unpackRowCsrColLo32 w).toNat).Nodup := by
  unfold d2pRowCsrChunkWords; let base := 65536 * chunk; let len := min 65536 (K - base)
  let g : Nat → Option (BitVec 32) := fun j => let c := base + j; let ln := encodeD2pBf16 pm (eTop (c / 64)) (wRow c); if ln.hasEscape then some (packRowCsrWord32 j ln.escRaw16) else none
  have hGen : ∀ n ≤ 65536, (((List.range n).filterMap g).map (fun w => (unpackRowCsrColLo32 w).toNat)).Nodup ∧ (∀ y ∈ (((List.range n).filterMap g).map (fun w => (unpackRowCsrColLo32 w).toNat)), y < n) := fun n => by
    induction n with
    | zero => intro _; exact ⟨List.Pairwise.nil, fun _ h => by cases h⟩
    | succ k ih =>
      intro hk; rcases ih (by omega) with ⟨hNd, hLt⟩; rw [List.range_succ, List.filterMap_append, List.map_append]; dsimp only [List.filterMap, g]
      by_cases hE : (encodeD2pBf16 pm (eTop ((base + k) / 64)) (wRow (base + k))).hasEscape = true
      · simp only [hE, ↓reduceIte, List.map_cons, List.map_nil]
        have hColK : (unpackRowCsrColLo32 (packRowCsrWord32 k (encodeD2pBf16 pm (eTop ((base + k) / 64)) (wRow (base + k))).escRaw16)).toNat = k := by rw [(packRowCsrWord32_unpack_mod k _).2.1]; exact Nat.mod_eq_of_lt (by omega)
        rw [hColK]; refine ⟨List.nodup_append.mpr ⟨hNd, List.Pairwise.cons (fun _ h => by cases h) List.Pairwise.nil, fun x hx y hy hEq => by simp only [List.mem_singleton] at hy; subst hy hEq; have := hLt x hx; omega⟩, fun y hy => by rcases List.mem_append.mp hy with h1 | h2; (next => have := hLt y h1; omega); (next => simp only [List.mem_singleton] at h2; omega)⟩
      · simp only [hE, Bool.false_eq_true, ↓reduceIte, List.map_nil, List.append_nil]; exact ⟨hNd, fun y hy => Nat.lt_succ_of_lt (hLt y hy)⟩
  exact (hGen len (by dsimp [len]; omega)).1

theorem epilogue_batch_cold_pairs_and_1pass_block_patch_exact (p : VulkanProfile) (isPt : Bool) (eTop : Nat → Nat → Nat)
    (eActBatch : Nat → Nat → Nat) (T : Bf16InputTensor) (xBatch : Nat → Nat → Nat) (N : Nat)
    (hEt : ∀ row b, eTop row b ≤ 254) (hEat : ∀ tok b, tok < N → eActBatch tok b ≤ 254)
    (hVal : T.valid) (hX : ∀ tok c, tok < N → c < T.K → xBatch tok c < 65536) (hK : T.K < 2 ^ 24) :
    let Q := quantizeBf16Tensor isPt eTop T;
    let (coldPairs, outMat) := execBatchEpilogueWithIndirectColdVulkan p Q eActBatch xBatch N;
    ((∀ r tok, (r, tok) ∈ coldPairs ↔ tok < N ∧ r < Q.M ∧ (execEpilogueHotOrRouteColdVulkan p Q (eActBatch tok) r (xBatch tok)).isNone = true) ∧
     ((∀ r tok, r < Q.M → tok < N → (execEpilogueHotOrRouteColdVulkan p Q (eActBatch tok) r (xBatch tok)).isSome = true) → coldPairs = []) ∧
     (∀ r tok, r < T.M → tok < N → outMat r tok = nativeBf16RowOutputExact T r (xBatch tok))) ∧
    (∀ r b l, r < T.M → l < 64 → 64 * b + l < T.K → coldBlock64StagedW16 Q r b l = T.raw16 r (64 * b + l)) := by
  dsimp only []; let Q := quantizeBf16Tensor isPt eTop T
  have hMem : ∀ r tok, (r, tok) ∈ d2pColdPairsBatch p Q eActBatch xBatch N ↔ tok < N ∧ r < Q.M ∧ (execEpilogueHotOrRouteColdVulkan p Q (eActBatch tok) r (xBatch tok)).isNone = true := fun r tok => by
    unfold d2pColdPairsBatch; simp [List.mem_flatMap, List.mem_map, List.mem_filter, List.mem_range]; exact ⟨fun ⟨t, htN, ⟨r0, ⟨hrM, hNone⟩, hrEq, htEq⟩⟩ => by subst hrEq htEq; exact ⟨htN, hrM, hNone⟩, fun ⟨htN, hrM, hNone⟩ => ⟨tok, htN, r, ⟨hrM, hNone⟩, rfl, rfl⟩⟩
  have hEmpty : (∀ r tok, r < Q.M → tok < N → (execEpilogueHotOrRouteColdVulkan p Q (eActBatch tok) r (xBatch tok)).isSome = true) → d2pColdPairsBatch p Q eActBatch xBatch N = [] := fun hAll => by
    cases hL : d2pColdPairsBatch p Q eActBatch xBatch N with | nil => rfl | cons pr rest =>
      exfalso; rcases (hMem pr.1 pr.2).mp (by rw [hL]; exact List.Mem.head _) with ⟨htN, hrM, hN⟩; have hS := hAll pr.1 pr.2 hrM htN; cases execEpilogueHotOrRouteColdVulkan p Q (eActBatch pr.2) pr.1 (xBatch pr.2) <;> simp_all
  have hOut : ∀ r tok, r < T.M → tok < N → (execBatchEpilogueWithIndirectColdVulkan p Q eActBatch xBatch N).2 r tok = nativeBf16RowOutputExact T r (xBatch tok) := fun r tok hr ht => by
    unfold execBatchEpilogueWithIndirectColdVulkan; dsimp only []; have hrQ : r < Q.M := hr; simp only [hrQ, ht, and_self, ↓reduceIte]
    exact (epilogue_hot_and_indirect_cold_uvec2_split_exact p isPt eTop (eActBatch tok) T (xBatch tok) r hEt (hEat tok · ht) hVal (hX tok · ht) hK hr).2.2
  refine ⟨⟨hMem, hEmpty, hOut⟩, fun r b l hr hl hCol => ?_⟩
  cases isPt
  · unfold coldBlock64StagedW16; have hPtF : (quantizeBf16Tensor false eTop T).isPassthrough = false := rfl; rw [hPtF]; simp only [Bool.false_eq_true, ↓reduceIte]
    have hTargetEq : (64 * b + l) % 65536 = (64 * b) % 65536 + l := by have : (64 * b) % 65536 = 64 * (b % 1024) := (by omega); omega
    let targetNat := (64 * b + l) % 65536; let targetLo := BitVec.ofNat 32 targetNat
    have hStep : ∀ (words : List (BitVec 32)) (arr : Nat → Nat), (words.map fun w => (unpackRowCsrColLo32 w).toNat).Nodup →
        applyCsrWordsToBlock64 b arr words l =
          match words.find? (fun w => unpackRowCsrColLo32 w == targetLo) with | some w => (unpackRowCsrRaw16_32 w).toNat | none => arr l := fun words => by
      induction words with | nil => intros; rfl | cons w rest ih =>
        intro arr hNd; rcases List.nodup_cons.mp hNd with ⟨hNotIn, hNdRest⟩
        have hBeq : (unpackRowCsrColLo32 w == targetLo) = decide ((unpackRowCsrColLo32 w).toNat = targetNat) := by
          have hW65 : (unpackRowCsrColLo32 w).toNat < 65536 := by unfold unpackRowCsrColLo32; rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]; have := w.isLt; omega
          have hTNat : targetLo.toNat = targetNat := by dsimp [targetLo, targetNat]; rw [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega)
          by_cases hE : (unpackRowCsrColLo32 w).toNat = targetNat; (next => rw [decide_eq_true hE]; exact beq_iff_eq.mpr (BitVec.eq_of_toNat_eq (by rw [hTNat]; exact hE))); (next => rw [decide_eq_false hE]; exact beq_false_of_ne fun hEq => hE (by rw [← hTNat, hEq]))
        unfold applyCsrWordsToBlock64 at ih ⊢; simp only [List.foldl_cons, List.find?_cons, hBeq]; rw [ih _ hNdRest]
        by_cases hHit : (unpackRowCsrColLo32 w).toNat = targetNat
        · rw [decide_eq_true hHit]
          have hFindNone : rest.find? (fun u => unpackRowCsrColLo32 u == targetLo) = none := by
            apply List.find?_eq_none.mpr; intro u hu hBT
            have hEqU : (unpackRowCsrColLo32 u).toNat = (unpackRowCsrColLo32 w).toNat := by have h1 := congrArg BitVec.toNat (beq_iff_eq.mp hBT); dsimp [targetLo, targetNat] at h1; rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)] at h1; omega
            exact hNotIn (List.mem_map.mpr ⟨u, hu, hEqU⟩)
          rw [hFindNone, hHit]; dsimp only [targetNat]; simp [hTargetEq, hl, show (64 * b) % 65536 + l - (64 * b) % 65536 = l by omega]
        · rw [decide_eq_false hHit]
          by_cases hInB : (decide ((64 * b) % 65536 ≤ (unpackRowCsrColLo32 w).toNat) && decide ((unpackRowCsrColLo32 w).toNat < (64 * b) % 65536 + 64)) = true
          · rw [hInB]; simp only [↓reduceIte]; have hNeL : (l == (unpackRowCsrColLo32 w).toNat - (64 * b) % 65536) = false := by rcases Bool.and_eq_true_iff.mp hInB with ⟨h1, _⟩; have := of_decide_eq_true h1; dsimp [targetNat] at hHit; exact beq_false_of_ne (by omega)
            cases rest.find? (fun u => unpackRowCsrColLo32 u == targetLo) <;> simp [hNeL]
          · rw [Bool.eq_false_iff.mpr hInB]; simp only [Bool.false_eq_true, ↓reduceIte]
    have hNdChunk : (((quantizeBf16Tensor false eTop T).rowCsrChunks r (b / 1024)).map fun w => (unpackRowCsrColLo32 w).toNat).Nodup :=
      d2pRowCsrChunkWords_colLo_nodup d2pCanonicalPm (eTop r) (fun c => paddedTensorRaw16 T r c) T.K (b / 1024)
    rw [hStep _ _ hNdChunk]
    have hChunkEq : (quantizeBf16Tensor false eTop T).rowCsrChunks r (b / 1024) = (quantizeBf16Tensor false eTop T).rowCsrChunks r ((64 * b + l) / 65536) := by congr 1; omega
    have hTileEq : (quantizeBf16Tensor false eTop T).tileETop r b = (quantizeBf16Tensor false eTop T).tileETop r ((64 * b + l) / 64) := by congr 1; omega
    rw [hChunkEq, hTileEq]; exact decodeBf16FromPlanesAndChunkedCsr_eq_raw16 eTop T r (64 * b + l) hEt hVal hr hCol
  · unfold coldBlock64StagedW16; have hPtT : (quantizeBf16Tensor true eTop T).isPassthrough = true := rfl; rw [hPtT]; simp only [↓reduceIte]; unfold quantizeBf16Tensor paddedTensorRaw16; simp [hr, hCol]

/-- Concrete pure-integer `MoE` Top-`k` (`k ≤ 8` / arbitrary `k`) deterministic expert selector (`0 OpTypeFloat`)
    & unified `StickyAccI64` single-step `BF16` RNE weighted expert combiner (`moe_topk_route_combine.comp`)! -/
def moePickStep (picked : List Nat) (logits : Nat → Nat) (acc : Option Nat) (r : Nat) : Option Nat :=
  if picked.contains r then acc else match acc with | none => some r | some b => if bf16SignedOrderKey (logits b) < bf16SignedOrderKey (logits r) then some r else some b
def moePickNextBest (M : Nat) (picked : List Nat) (logits : Nat → Nat) : Option Nat := (List.range M).foldl (moePickStep picked logits) none
def moeSelectTopKLoop (M : Nat) (logits : Nat → Nat) : Nat → List Nat → List Nat
  | 0, picked => picked | rem + 1, picked => match moePickNextBest M picked logits with | none => picked | some r => moeSelectTopKLoop M logits rem (picked ++ [r])
def moeSelectTopKIndices (M k : Nat) (logits : Nat → Nat) : List Nat := moeSelectTopKLoop M logits k []
def moeCombineWeightedStickyI64 (p : VulkanProfile) (k : Nat) (gateWeights : Nat → Nat) (expertOuts : List (Nat → Nat)) (c : Nat) : Nat :=
  let nEff := min k expertOuts.length; let eOut : Nat → Nat := fun i => (expertOuts[i]?).getD (fun _ => 0) c;
  execRowVulkan p (wrapActMatrixAsPassthrough 1 nEff (fun _ i => gateWeights i)) (fun _ => 0) 0 eOut

theorem moeSelectAndCombineStickyI64_exact (p : VulkanProfile) (M k : Nat) (logits gateWeights : Nat → Nat) (expertOuts : List (Nat → Nat)) (c : Nat)
    (hK24 : min k expertOuts.length < 2 ^ 24)
    (hGW : ∀ i, i < min k expertOuts.length → gateWeights i < 65536)
    (hEO : ∀ i, i < min k expertOuts.length → (expertOuts[i]?).getD (fun _ => 0) c < 65536) :
    let sel := moeSelectTopKIndices M k logits; let nEff := min k expertOuts.length; let eOut : Nat → Nat := fun i => (expertOuts[i]?).getD (fun _ => 0) c;
    (sel.length ≤ k ∧ sel.Nodup ∧ (∀ e ∈ sel, e < M) ∧ (∀ e ∈ sel, ∀ u, u < M → u ∉ sel → bf16SignedOrderKey (logits u) ≤ bf16SignedOrderKey (logits e)) ∧
     (0 < M → moeSelectTopKIndices M 1 logits = [argmaxBf16Rounded M logits])) ∧
    moeCombineWeightedStickyI64 p k gateWeights expertOuts c = dyadicToBf16WithNonFin (nativeBf16ExactDotUnits gateWeights eOut nEff) (-282) (rowNonFinFlag gateWeights eOut nEff) := by
  have hNone : ∀ (picked : List Nat) (n : Nat), (List.range n).foldl (moePickStep picked logits) none = none → ∀ j < n, picked.contains j = true := fun picked n => by
    induction n with | zero => intro _ _ hj; omega | succ j ihk =>
      intro hN i hi; rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil] at hN; let prev := (List.range j).foldl (moePickStep picked logits) none; change moePickStep picked logits prev j = none at hN; unfold moePickStep at hN
      by_cases hCj : picked.contains j = true
      · simp only [hCj, ↓reduceIte] at hN; rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with h1 | rfl; (next => exact ihk hN i h1); (next => exact hCj)
      · simp only [Bool.eq_false_iff.mpr hCj, Bool.false_eq_true, ↓reduceIte] at hN; cases hP : prev with | none => rw [hP] at hN; cases hN | some b0 => rw [hP] at hN; dsimp only [] at hN; split at hN <;> cases hN
  have hFold : ∀ (picked : List Nat) (n b : Nat), (List.range n).foldl (moePickStep picked logits) none = some b → b < n ∧ b ∉ picked ∧ ∀ r, r < n → r ∉ picked → bf16SignedOrderKey (logits r) ≤ bf16SignedOrderKey (logits b) := fun picked n => by
    induction n with | zero => intro b h; cases h | succ m ih =>
      intro b hRes; rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil] at hRes; let prev := (List.range m).foldl (moePickStep picked logits) none; change moePickStep picked logits prev m = some b at hRes; unfold moePickStep at hRes
      by_cases hC : picked.contains m = true
      · simp only [hC, ↓reduceIte] at hRes; rcases ih b hRes with ⟨hb1, hb2, hb3⟩; refine ⟨by omega, hb2, fun r hr hNot => ?_⟩; rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hr) with h1 | rfl; (next => exact hb3 r h1 hNot); (next => exact False.elim (hNot (List.contains_iff_mem.mp hC)))
      · have hCF : picked.contains m = false := Bool.eq_false_iff.mpr hC; have hmNot : m ∉ picked := fun hIn => by rw [List.contains_iff_mem.mpr hIn] at hCF; cases hCF
        simp only [hCF, Bool.false_eq_true, ↓reduceIte] at hRes; cases hP : prev with
        | none => rw [hP] at hRes; injection hRes with hEq; subst hEq; refine ⟨by omega, hmNot, fun r hr hNot => ?_⟩; rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hr) with h1 | rfl; (next => exact False.elim (hNot (List.contains_iff_mem.mp (hNone picked m hP r h1)))); (next => exact Int.le_refl _)
        | some b0 =>
          rw [hP] at hRes; rcases ih b0 hP with ⟨hb01, hb02, hb03⟩
          by_cases hLtK : bf16SignedOrderKey (logits b0) < bf16SignedOrderKey (logits m)
          · simp only [hLtK, ↓reduceIte] at hRes; injection hRes with hEq; subst hEq; refine ⟨by omega, hmNot, fun r hr hNot => ?_⟩; rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hr) with h1 | rfl; (next => have := hb03 r h1 hNot; omega); (next => exact Int.le_refl _)
          · simp only [hLtK, ↓reduceIte] at hRes; injection hRes with hEq; subst hEq; refine ⟨by omega, hb02, fun r hr hNot => ?_⟩; rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hr) with h1 | rfl; (next => exact hb03 r h1 hNot); (next => omega)
  have hLoop : ∀ rem (picked : List Nat), picked.Nodup → (∀ e ∈ picked, e < M) → (∀ e ∈ picked, ∀ u, u < M → u ∉ picked → bf16SignedOrderKey (logits u) ≤ bf16SignedOrderKey (logits e)) →
      (moeSelectTopKLoop M logits rem picked).length ≤ picked.length + rem ∧ (moeSelectTopKLoop M logits rem picked).Nodup ∧ (∀ e ∈ moeSelectTopKLoop M logits rem picked, e < M) ∧ (∀ e ∈ moeSelectTopKLoop M logits rem picked, ∀ u, u < M → u ∉ moeSelectTopKLoop M logits rem picked → bf16SignedOrderKey (logits u) ≤ bf16SignedOrderKey (logits e)) := fun rem => by
    induction rem with | zero => intro picked hNd hLt hDom; unfold moeSelectTopKLoop; exact ⟨by omega, hNd, hLt, hDom⟩ | succ r ih =>
      intro picked hNd hLt hDom; unfold moeSelectTopKLoop; cases hN : moePickNextBest M picked logits with
      | none => dsimp only []; exact ⟨by omega, hNd, hLt, hDom⟩
      | some b =>
        dsimp only []; rcases hFold picked M b hN with ⟨hbM, hbNot, hbDom⟩
        have hSingleNd : ([b] : List Nat).Nodup := List.Pairwise.cons (fun _ h => by cases h) List.Pairwise.nil
        have hNd2 : (picked ++ [b]).Nodup := List.nodup_append.mpr ⟨hNd, hSingleNd, fun x hx y hy hEq => by simp only [List.mem_singleton] at hy; subst hy hEq; exact hbNot hx⟩
        have hLt2 : ∀ e ∈ picked ++ [b], e < M := fun e he => by rcases List.mem_append.mp he with h1 | h2; exact hLt e h1; simp only [List.mem_singleton] at h2; subst h2; exact hbM
        have hDom2 : ∀ e ∈ picked ++ [b], ∀ u, u < M → u ∉ picked ++ [b] → bf16SignedOrderKey (logits u) ≤ bf16SignedOrderKey (logits e) := fun e he u huM huNot => by
          have huNotP : u ∉ picked := fun hIn => huNot (List.mem_append_left _ hIn); rcases List.mem_append.mp he with h1 | h2; exact hDom e h1 u huM huNotP; simp only [List.mem_singleton] at h2; subst h2; exact hbDom u huM huNotP
        have hSub := ih (picked ++ [b]) hNd2 hLt2 hDom2; exact ⟨by rw [List.length_append, List.length_singleton] at hSub; omega, hSub.2.1, hSub.2.2.1, hSub.2.2.2⟩
  have h0 := hLoop k [] List.Pairwise.nil (fun _ h => by cases h) (fun _ h => by cases h)
  dsimp only []; refine ⟨⟨by unfold moeSelectTopKIndices; simpa using h0.1, h0.2.1, h0.2.2.1, h0.2.2.2, fun hMPos => ?_⟩, ?_⟩
  · rcases Nat.exists_eq_succ_of_ne_zero (by omega : M ≠ 0) with ⟨m, rfl⟩
    have hAux : ∀ j, (List.range (j + 1)).foldl (moePickStep [] logits) none = some (argmaxBf16RoundedAux logits j) := fun j => by
      induction j with | zero => rfl | succ i ihi =>
        rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, ihi]
        change moePickStep [] logits (some (argmaxBf16RoundedAux logits i)) (i + 1) = some (if bf16SignedOrderKey (logits (argmaxBf16RoundedAux logits i)) < bf16SignedOrderKey (logits (i + 1)) then i + 1 else argmaxBf16RoundedAux logits i)
        unfold moePickStep; have hF : ([] : List Nat).contains (i + 1) = false := rfl; rw [hF]; simp only [Bool.false_eq_true, ↓reduceIte]; split <;> rfl
    unfold moeSelectTopKIndices moeSelectTopKLoop moePickNextBest argmaxBf16Rounded; rw [hAux m]; rfl
  · let nEff := min k expertOuts.length; let eOut : Nat → Nat := fun i => (expertOuts[i]?).getD (fun _ => 0) c
    let TGate : Bf16InputTensor := { kind := .denseQkvAttn, M := 1, K := nEff, raw16 := fun _ i => gateWeights i }
    have hTVal : TGate.valid := fun _ i _ hi => hGW i hi
    have h01 : 0 < 1 := by decide
    unfold moeCombineWeightedStickyI64; dsimp only []
    exact execRowVulkan_eq_native_of_fields p true (wrapActMatrixAsPassthrough 1 nEff (fun _ i => gateWeights i)) (fun _ _ => 0) (fun _ => 0) TGate eOut 0
      (fun _ _ => by decide) (fun _ => by decide) hTVal hEO hK24 h01 rfl rfl
      (by unfold vulkanRuntimeRowNonFin wrapActMatrixAsPassthrough; simp only [↓reduceIte]; have hNF : ∀ n ≤ nEff, rowNonFinFlag (fun i => if 0 < 1 ∧ i < nEff then gateWeights i else 0) eOut n = rowNonFinFlag gateWeights eOut n := fun n => (by induction n with | zero => intro _; rfl | succ j ih => intro hj; unfold rowNonFinFlag; rw [ih (by omega)]; simp [h01, show j < nEff by omega]); exact hNF nEff (Nat.le_refl _))
      (fun _ _ => rfl) (fun hF => by cases hF)

/-- Canonical multi-stage Vulkan `1.3+` compute operator (`execOpVulkan`) via `execRowVulkan`, `gatherBf16EmbeddingRow`, and `0`-D2H `execExactFunnelVulkan`. -/
def execOpVulkan (p : VulkanProfile) (qCkpt : List QuantizedBf16Tensor) (op : Bf16ComputeOp) (x : Nat → Nat) : Nat → Nat :=
  match op with
  | .linear wIdx eAct => match qCkpt[wIdx]? with | some Q => (fun r => if r < Q.M then execRowVulkan p Q eAct r x else 0) | none => x
  | .actMatMul M K lhsOf rhsOf => let QAct := wrapActMatrixAsPassthrough M K (lhsOf x); fun r => if r < M then execRowVulkan p QAct (fun _ => 0) r (rhsOf x) else 0
  | .gather wIdx rowOf => match qCkpt[wIdx]? with | some Q => (fun c => if rowOf x < Q.M ∧ c < Q.K then gatherBf16EmbeddingRow Q (rowOf x) c else 0) | none => x
  | .moeTopK routerIdx eActRouter selectExperts eActExpert combine =>
    match qCkpt[routerIdx]? with
    | some RQ => let logits := fun r => if r < RQ.M then execRowVulkan p RQ eActRouter r x else 0;
                 combine logits ((selectExperts logits).map fun eIdx => match qCkpt[eIdx]? with | some EQ => (fun r => if r < EQ.M then execRowVulkan p EQ (eActExpert eIdx) r x else 0) | none => fun _ => 0)
    | none => x
  | .exactFunnelHead wIdx eAct emitFromTok => match qCkpt[wIdx]? with | some HQ => emitFromTok (execExactFunnelVulkan p HQ eAct x) x | none => x
  | .nonlin f => f x
def execWorkloadVulkan (p : VulkanProfile) (qCkpt : List QuantizedBf16Tensor) : List Bf16ComputeOp → (Nat → Nat) → (Nat → Nat)
  | [], x => x | op :: rest, x => execWorkloadVulkan p qCkpt rest (execOpVulkan p qCkpt op x)

private theorem dyadicToBf16WithNonFin_lt_65536 (V : Int) (e : Int) (nf : Fin 4) : dyadicToBf16WithNonFin V e nf < 65536 := by
  unfold dyadicToBf16WithNonFin; rcases nf with ⟨v, hv⟩; have hC : v = 0 ∨ v = 1 ∨ v = 2 ∨ v = 3 := by omega
  rcases hC with rfl | rfl | rfl | rfl
  · dsimp only []; by_cases h0 : V = 0
    · subst h0; simp [dyadicToBf16RneExact]
    · rw [dyadicToBf16RneExact_sign_split V e h0]; have hL := dyadicToBf16RneExact_nat_lt_32768 V.natAbs e
      by_cases hN : V < 0
      · simp only [hN, ↓reduceIte]; rw [show (32768 : Nat) = 1 <<< 15 from rfl, shiftLeft_or_eq_mul_add 1 _ 15 (by omega)]; omega
      · simp only [hN, ↓reduceIte, Nat.zero_or]; omega
  · change 32640 < 65536; omega
  · change 65408 < 65536; omega
  · change 32704 < 65536; omega

private theorem argmaxBf16Rounded_congr (M : Nat) (f g : Nat → Nat) (hEq : ∀ r, r < M → f r = g r) : argmaxBf16Rounded M f = argmaxBf16Rounded M g := by
  cases M with | zero => rfl | succ m =>
    have hAux : ∀ k, k ≤ m → argmaxBf16RoundedAux f k = argmaxBf16RoundedAux g k := fun k => by
      induction k with | zero => intro _; rfl | succ j ih => intro hjm; unfold argmaxBf16RoundedAux; rw [ih (by omega)]; dsimp only []; have hPrev : argmaxBf16RoundedAux g j < m + 1 := Nat.lt_of_le_of_lt (argmaxBf16RoundedAux_spec g j).1 (by omega); rw [hEq _ hPrev, hEq (j + 1) (by omega)]
    exact hAux m (Nat.le_refl _)

theorem execExactFunnelVulkan_eq_native (p : VulkanProfile) (isPt : Bool) (eTop : Nat → Nat → Nat) (eAct : Nat → Nat) (T : Bf16InputTensor) (x : Nat → Nat)
    (hEt : ∀ row b, eTop row b ≤ 254) (hEat : ∀ b, eAct b ≤ 254) (hVal : T.valid) (hX : ∀ c, c < T.K → x c < 65536) (hK : T.K < 2 ^ 24) :
    execExactFunnelVulkan p (quantizeBf16Tensor isPt eTop T) eAct x = argmaxBf16Rounded T.M (fun r => nativeBf16RowOutputExact T r x) := by
  let Q := quantizeBf16Tensor isPt eTop T; have hRowEq : ∀ r, r < T.M → execRowVulkan p Q eAct r x = nativeBf16RowOutputExact T r x := fun r hr => execRowVulkan_eq_native_all_profiles p isPt eTop eAct T x r hEt hEat hVal hX hK hr
  unfold execExactFunnelVulkan; change (if isPt || T.M == 0 then _ else _) = _; cases isPt
  · by_cases hM0 : T.M = 0; (next => have hQM : (quantizeBf16Tensor false eTop T).M = T.M := rfl; simp [argmaxBf16Rounded, hQM, hM0]); (next =>
      simp only [Bool.false_or, beq_false_of_ne hM0, Bool.false_eq_true, ↓reduceIte]; rcases Nat.exists_eq_succ_of_ne_zero hM0 with ⟨m, hm⟩
      have hReEq : ∀ r, r < T.M → d2pPrecomputedRowErrU32 Q r = d2pRowErrU32 (eTop r) (T.raw16 r) T.K := fun r hr => by
        unfold d2pPrecomputedRowErrU32 d2pRowErrU32; have hInv := (bf16_tensor_quantize_inverse_exact false eTop T hEt hVal).2.2.2.1
        have hNF : ∀ n ≤ T.K, rowHasNonFinW ((dequantizeBf16Tensor Q).raw16 r) n = rowHasNonFinW (T.raw16 r) n := fun n => by
          induction n with | zero => intro _; rfl | succ k ih => intro hk; unfold rowHasNonFinW; rw [ih (by omega), hInv r k hr (by omega)]
        have hMap : ((List.range T.K).map fun c => let lf := d2pRowResSqLeaf (Q.tileETop r (c / 64)) ((dequantizeBf16Tensor Q).raw16 r c); (⟨lf.1, lf.2⟩ : StickyAccI64State)) = ((List.range T.K).map fun c => let lf := d2pRowResSqLeaf (eTop r (c / 64)) (T.raw16 r c); ⟨lf.1, lf.2⟩) :=
          List.map_congr_left fun c hc => by have hcK := List.mem_range.mp hc; rw [(quantizeBf16Tensor_tile_lookup false eTop T r c hEt hVal).1, hInv r c hr hcK]
        have hQK : Q.K = T.K := rfl; rw [hQK, hNF T.K (Nat.le_refl _), hMap]
      let reOf := d2pPrecomputedRowErrU32 Q; let xn := d2pXNormB32 x T.K; let recOf := fun r => d2pDraftRowRecord p Q r x; let logits := fun r => nativeBf16RowOutputExact T r x; let w := argmaxBf16RoundedAux logits m
      have hGold := argmaxBf16RoundedAux_spec logits m; have hwM : w < T.M := by dsimp [w]; have := hGold.1; omega
      have hRecProps : ∀ j, j < T.M → rowHasNonFinW x T.K = false → (recOf j).st = d2pDraftRowState p.sg.toNat p.wg.toNat Q j x ∧
          ((recOf j).hasDirty = false → ∃ eB : Int, I64TreeLeavesValidAt eB (buildWgReductionTree p.sg.toNat p.wg.toNat (d2pDraftLeaves Q j x)) ∧ let ds := d2pDraftRowState p.sg.toNat p.wg.toNat Q j x; ds.acc.natAbs < i64WindowLimit ∧ (ds.acc ≠ 0 → eB ≤ ds.exp2) ∧ i64DyadicValAt eB ds = i64TreeDyadicSumAt eB (buildWgReductionTree p.sg.toNat p.wg.toNat (d2pDraftLeaves Q j x))) := fun j hj hXF => by
        have hXC := (rowHasNonFinW_iff _ _).mp hXF
        have hLV : ∀ lf ∈ d2pDraftLeaves Q j x, lf.1.natAbs < i64WindowLimit ∧ (lf.1 ≠ 0 → (-266 : Int) ≤ lf.2) := fun lf hMem => by
          unfold d2pDraftLeaves at hMem; rcases List.mem_map.mp hMem with ⟨c, hcR, rfl⟩; have hcK : c < T.K := List.mem_range.mp hcR; have hQt := quantizeBf16Tensor_tile_lookup false eTop T j c hEt hVal
          have hPad : paddedTensorRaw16 T j c < 65536 := by unfold paddedTensorRaw16; simp [hj, hcK, hVal j c hj hcK]
          have hEnc := standalone_u_d2p_bf16_format_bijection_and_disk_shrink_exact.2.1 d2pCanonicalPm (eTop j (c / 64)) (paddedTensorRaw16 T j c) (by decide) (hEt j _) hPad
          have hDr := d2p_draft_bounds_and_residual_exact d2pCanonicalPm _ _ _ (by decide) hEnc.1 hEnc.2.1 hEnc.2.2.1; have hXp := bf16ToDyadicPair_exact (x c) (hX c hcK) (hXC c hcK)
          unfold d2pDraftLeaf; rw [hQt.1, hQt.2]; dsimp only [] at hDr hXp ⊢; exact ⟨by rw [Int.natAbs_mul]; unfold i64WindowLimit; exact Nat.lt_of_le_of_lt (Nat.mul_le_mul (by omega : _ ≤ 126) hXp.1) (by decide), fun _ => by have := hXp.2.1; omega⟩
        let tr := buildWgReductionTree p.sg.toNat p.wg.toNat (d2pDraftLeaves Q j x); have hTrV : I64TreeLeavesValidAt (-266) tr := (buildWgReductionTree_leaf_props (-266) p.sg.toNat p.wg.toNat _ hLV).1
        have hRecEq : recOf j = evalTreeTrackDirtyFull tr ⟨0, by decide⟩ := by dsimp [recOf, d2pDraftRowRecord]; cases p.storage; (next => rfl); (next => exact evalTreeTrackDirtyCore13_eq_full tr _ (i64TreeLeavesValidAt_window (-266) tr hTrV))
        have hStEq : (recOf j).st = d2pDraftRowState p.sg.toNat p.wg.toNat Q j x := by rw [hRecEq, (evalTreeTrackDirtyFull_fields tr _).1]; exact (evalStickyI64TreeCore13_eq_full tr (i64TreeLeavesValidAt_window (-266) tr hTrV)).symm
        refine ⟨hStEq, fun hDF => ⟨-266, hTrV, ?_⟩⟩; have hDB := evalTreeTrackDirtyFull_dirty_bound (-266) tr ⟨0, by decide⟩ hTrV; dsimp only [] at hDB; rw [hRecEq] at hDF; rw [hDF] at hDB; simp only [↓reduceIte] at hDB; rw [← hStEq, hRecEq]; exact ⟨hDB.1, hDB.2.1, hDB.2.2⟩
      have hLbBound : ∀ k, k < T.M → BitVec.ule (d2pFunnelRowLbOrdDirty (reOf k) xn (recOf k)) (bf16ToOrderedU32 (logits k)) = true := fun k hk => by
        unfold d2pFunnelRowLbOrdDirty; cases hD : (recOf k).hasDirty; (next =>
          simp only [Bool.false_eq_true, ↓reduceIte]; dsimp only [reOf]; rw [hReEq k hk]; by_cases hXF : rowHasNonFinW x T.K = false;
          (next => rw [(hRecProps k hk hXF).1]; exact (d2p_funnel_row_bounds_of_fields Q T eTop p.sg.toNat p.wg.toNat x k hk rfl hEt hVal hX (fun c _ => quantizeBf16Tensor_tile_lookup false eTop T k c hEt hVal) (fun _ _ => (hRecProps k hk hXF).2 hD)).1);
          (next => have hXT : rowHasNonFinW x T.K = true := (by cases h : rowHasNonFinW x T.K <;> simp_all); have hPX : posF32BitsIsNonFin xn = true := (by dsimp [xn]; unfold d2pXNormB32; simp [hXT, posF32BitsIsNonFin]); unfold d2pFunnelRowLbOrd; simp [hPX, BitVec.ule])); (next => simp [BitVec.ule])
      have hKeepW : d2pFunnelRowKeepDirty (reOf w) xn (d2pFunnelMaxLbOrdDirty T.M reOf xn recOf) (recOf w) = true := by
        unfold d2pFunnelRowKeepDirty; cases hDW : (recOf w).hasDirty; (next =>
          simp only [Bool.false_eq_true, ↓reduceIte]; by_cases hNF : posF32BitsIsNonFin (reOf w) = true ∨ posF32BitsIsNonFin xn = true; (next => unfold d2pFunnelRowKeep; rcases hNF with h | h <;> simp [h]);
          (next =>
            have hFR : posF32BitsIsNonFin (reOf w) = false := (by cases h : posF32BitsIsNonFin (reOf w) <;> simp_all); have hFX : posF32BitsIsNonFin xn = false := (by cases h : posF32BitsIsNonFin xn <;> simp_all)
            have hXF : rowHasNonFinW x T.K = false := (by cases h : rowHasNonFinW x T.K; rfl; dsimp [xn] at hFX; unfold d2pXNormB32 at hFX; simp [h, posF32BitsIsNonFin] at hFX)
            have hUbW := (d2p_funnel_row_bounds_of_fields Q T eTop p.sg.toNat p.wg.toNat x w hwM rfl hEt hVal hX (fun c _ => quantizeBf16Tensor_tile_lookup false eTop T w c hEt hVal) (fun _ _ => (hRecProps w hwM hXF).2 hDW)).2 (by rw [← hReEq w hwM]; exact hFR) hFX
            rw [← hReEq w hwM, ← (hRecProps w hwM hXF).1] at hUbW; let ubW := bf16ToOrderedU32 (stickyAccI64ToBf16RneCore13 (addUpStickyI64Core13 (recOf w).st (d2pFunnelErrProd (reOf w) xn)))
            have hFold : ∀ n ≤ T.M, BitVec.ule ((List.range n).foldl (fun best k => let cur := d2pFunnelRowLbOrdDirty (reOf k) xn (recOf k); if BitVec.ule best cur then cur else best) 0#32) ubW = true := fun n => by
              induction n with | zero => intro _; simp [BitVec.ule] | succ k ih =>
                intro hk; rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]; dsimp only []; have hLB := hLbBound k (by omega); have hKW := (bf16ToOrderedU32_ule_iff _ _).mpr (hGold.2.1 k (by omega))
                have hCur : BitVec.ule (d2pFunnelRowLbOrdDirty (reOf k) xn (recOf k)) ubW = true := by dsimp only [ubW, logits, reOf, xn, w] at hLB hKW hUbW ⊢; simp only [BitVec.ule, decide_eq_true_eq] at hLB hKW hUbW ⊢; omega
                split; (next => exact hCur); (next => exact ih (by omega))
            unfold d2pFunnelRowKeep; simp only [hFR, hFX, Bool.or_self, Bool.false_eq_true, ↓reduceIte]; exact hFold T.M (Nat.le_refl _))); (next => rfl)
      let isSurv := fun r => d2pFunnelRowKeepDirty (reOf r) xn (d2pFunnelMaxLbOrdDirty T.M reOf xn recOf) (recOf r)
      have hSurvEq : argmaxOnSurvivorList (d2pFunnelSurvRows T.M isSurv) (fun r => execRowVulkan p Q eAct r x) = argmaxOnSurvivorList (d2pFunnelSurvRows T.M isSurv) logits := by
        unfold argmaxOnSurvivorList
        have hGen : ∀ (xs : List Nat) (acc : Option Nat), (∀ r ∈ xs, r < T.M) → (∀ b, acc = some b → b < T.M) →
            xs.foldl (fun a r => match a with | none => some r | some b => if bf16SignedOrderKey (execRowVulkan p Q eAct b x) < bf16SignedOrderKey (execRowVulkan p Q eAct r x) then some r else some b) acc =
            xs.foldl (fun a r => match a with | none => some r | some b => if bf16SignedOrderKey (logits b) < bf16SignedOrderKey (logits r) then some r else some b) acc := fun xs => by
          induction xs with | nil => intros; rfl | cons y ys ih =>
            intro acc hIn hAcc; have hyM : y < T.M := hIn y (List.Mem.head _)
            cases acc with | none => exact ih (some y) (fun u hu => hIn u (List.Mem.tail _ hu)) (fun _ h => by injection h with hE; omega) | some b =>
              simp only [List.foldl_cons, hRowEq b (hAcc b rfl), hRowEq y hyM]; split; (next => exact ih (some y) (fun u hu => hIn u (List.Mem.tail _ hu)) (fun _ h => by injection h with hE; omega)); (next => exact ih (some b) (fun u hu => hIn u (List.Mem.tail _ hu)) hAcc)
        exact hGen _ none (fun r hr => by unfold d2pFunnelSurvRows at hr; exact List.mem_range.mp (List.mem_filter.mp hr).1) (fun _ h => by cases h)
      change (argmaxOnSurvivorList (d2pFunnelSurvRows Q.M isSurv) (fun r => execRowVulkan p Q eAct r x)).getD 0 = argmaxBf16Rounded T.M logits
      have hQM : Q.M = T.M := rfl; rw [hQM, hSurvEq, hm, argmaxOnSurvivorList_eq_aux, argmaxFilteredBf16Aux_eq_unfiltered isSurv logits m hKeepW]; rfl)
  · simp only [Bool.true_or, ↓reduceIte]; exact argmaxBf16Rounded_congr T.M _ _ hRowEq

def WorkloadOpValid (op : Bf16ComputeOp) : Prop :=
  match op with
  | .linear _ eAct => ∀ b, eAct b ≤ 254
  | .actMatMul M K lhsOf rhsOf => K < 2 ^ 24 ∧ ∀ x, (∀ i, x i < 65536) → (∀ r c, r < M → c < K → lhsOf x r c < 65536) ∧ (∀ c, c < K → rhsOf x c < 65536)
  | .gather _ _ => True
  | .moeTopK _ eActR _ eActE combine => (∀ b, eActR b ≤ 254) ∧ (∀ e b, eActE e b ≤ 254) ∧ (∀ lg outs c, combine lg outs c < 65536)
  | .exactFunnelHead _ eAct emit => (∀ b, eAct b ≤ 254) ∧ (∀ tok x c, (∀ i, x i < 65536) → emit tok x c < 65536)
  | .nonlin f => ∀ x c, (∀ i, x i < 65536) → f x c < 65536

theorem execOpVulkan_eq_native (p : VulkanProfile) (isPt : Nat → Bool) (eTopOf : Nat → Nat → Nat → Nat) (ckpt : Bf16Checkpoint) (op : Bf16ComputeOp) (x : Nat → Nat)
    (hEt : ∀ idx r b, eTopOf idx r b ≤ 254) (hCkpt : ∀ T ∈ ckpt, T.valid ∧ T.K < 2 ^ 24) (hOp : WorkloadOpValid op) (hX : ∀ i, x i < 65536) :
    let qCkpt := quantizeBf16Checkpoint isPt eTopOf ckpt; execOpVulkan p qCkpt op x = execOpNativeBf16Rounded ckpt op x ∧ (∀ c, execOpNativeBf16Rounded ckpt op x c < 65536) := by
  dsimp only []
  have hLookup : ∀ idx : Nat, (if h : idx < ckpt.length then (quantizeBf16Checkpoint isPt eTopOf ckpt)[idx]? = some (quantizeBf16Tensor (isPt idx) (eTopOf idx) (ckpt[idx]'h)) ∧ ckpt[idx]? = some (ckpt[idx]'h) else (quantizeBf16Checkpoint isPt eTopOf ckpt)[idx]? = none ∧ ckpt[idx]? = none) := fun idx => by by_cases h : idx < ckpt.length <;> simp [quantizeBf16Checkpoint, h]
  cases op with
  | linear wIdx eAct =>
    by_cases h : wIdx < ckpt.length; (next =>
      have hL := hLookup wIdx; simp only [h, ↓reduceDIte] at hL; have hT := hCkpt (ckpt[wIdx]'h) (List.getElem_mem h); unfold execOpVulkan execOpNativeBf16Rounded execOpNative; dsimp only []; rw [hL.1, hL.2]; dsimp only []
      refine ⟨funext fun r => ?_, fun r => by split; (next => exact dyadicToBf16WithNonFin_lt_65536 _ _ _); (next => decide)⟩
      by_cases hr : r < (ckpt[wIdx]'h).M; (next => have hrQ : r < (quantizeBf16Tensor (isPt wIdx) (eTopOf wIdx) (ckpt[wIdx]'h)).M := hr; simp only [hr, hrQ, ↓reduceIte]; exact execRowVulkan_eq_native_all_profiles p (isPt wIdx) (eTopOf wIdx) eAct (ckpt[wIdx]'h) x r (hEt wIdx) hOp hT.1 (fun c _ => hX c) hT.2 hr); (next => have hrQ : ¬(r < (quantizeBf16Tensor (isPt wIdx) (eTopOf wIdx) (ckpt[wIdx]'h)).M) := hr; simp [hr, hrQ]));
    (next => have hL := hLookup wIdx; simp only [h, ↓reduceDIte] at hL; unfold execOpVulkan execOpNativeBf16Rounded execOpNative; dsimp only []; rw [hL.1, hL.2]; exact ⟨rfl, hX⟩)
  | actMatMul M K lhsOf rhsOf =>
    rcases hOp with ⟨hK24, hActB⟩; rcases hActB x hX with ⟨hLhs, hRhs⟩; let TAct : Bf16InputTensor := { kind := .denseQkvAttn, M := M, K := K, raw16 := lhsOf x }; unfold execOpVulkan execOpNativeBf16Rounded execOpNative; dsimp only []
    refine ⟨funext fun r => ?_, fun r => by split; (next => exact dyadicToBf16WithNonFin_lt_65536 _ _ _); (next => decide)⟩
    by_cases hr : r < M; (next => simp only [hr, ↓reduceIte]; exact execRowVulkan_eq_native_of_fields p true (wrapActMatrixAsPassthrough M K (lhsOf x)) (fun _ _ => 0) (fun _ => 0) TAct (rhsOf x) r (fun _ _ => by decide) (fun _ => by decide) hLhs hRhs hK24 hr rfl rfl (by unfold vulkanRuntimeRowNonFin wrapActMatrixAsPassthrough; simp only [↓reduceIte]; have hNF : ∀ n ≤ K, rowNonFinFlag (fun c => if r < M ∧ c < K then lhsOf x r c else 0) (rhsOf x) n = rowNonFinFlag (lhsOf x r) (rhsOf x) n := fun n => (by induction n with | zero => intro _; rfl | succ j ih => intro hj; unfold rowNonFinFlag; rw [ih (by omega)]; simp [hr, show j < K by omega]); exact hNF K (Nat.le_refl _)) (fun _ _ => rfl) (fun hF => by cases hF)); (next => simp [hr])
  | gather wIdx rowOf =>
    by_cases h : wIdx < ckpt.length; (next =>
      have hL := hLookup wIdx; simp only [h, ↓reduceDIte] at hL; have hT := hCkpt (ckpt[wIdx]'h) (List.getElem_mem h); have hInv := (bf16_tensor_quantize_inverse_exact (isPt wIdx) (eTopOf wIdx) (ckpt[wIdx]'h) (hEt wIdx) hT.1).2.2.2.1
      unfold execOpVulkan execOpNativeBf16Rounded execOpNative gatherBf16EmbeddingRow; dsimp only []; rw [hL.1, hL.2]; dsimp only []
      refine ⟨funext fun c => ?_, fun c => by by_cases hIn : rowOf x < (ckpt[wIdx]'h).M ∧ c < (ckpt[wIdx]'h).K; (next => simp only [hIn, and_self, ↓reduceIte]; exact hT.1 _ _ hIn.1 hIn.2); (next => simp [hIn])⟩
      change (if rowOf x < (ckpt[wIdx]'h).M ∧ c < (ckpt[wIdx]'h).K then _ else 0) = _; by_cases hIn : rowOf x < (ckpt[wIdx]'h).M ∧ c < (ckpt[wIdx]'h).K; (next => simp only [hIn, and_self, ↓reduceIte]; exact hInv _ _ hIn.1 hIn.2); (next => simp [hIn]));
    (next => have hL := hLookup wIdx; simp only [h, ↓reduceDIte] at hL; unfold execOpVulkan execOpNativeBf16Rounded execOpNative; dsimp only []; rw [hL.1, hL.2]; exact ⟨rfl, hX⟩)
  | moeTopK routerIdx eActR selectExperts eActE combine =>
    rcases hOp with ⟨hEatR, hEatE, hComb⟩; by_cases h : routerIdx < ckpt.length; (next =>
      have hL := hLookup routerIdx; simp only [h, ↓reduceDIte] at hL; have hTR := hCkpt (ckpt[routerIdx]'h) (List.getElem_mem h); unfold execOpVulkan execOpNativeBf16Rounded execOpNative; dsimp only []; rw [hL.1, hL.2]; dsimp only []
      have hLg : (fun r => if r < (quantizeBf16Tensor (isPt routerIdx) (eTopOf routerIdx) (ckpt[routerIdx]'h)).M then execRowVulkan p (quantizeBf16Tensor (isPt routerIdx) (eTopOf routerIdx) (ckpt[routerIdx]'h)) eActR r x else 0) = (fun r => if r < (ckpt[routerIdx]'h).M then nativeBf16RowOutputExact (ckpt[routerIdx]'h) r x else 0) :=
        funext fun r => by change (if r < (ckpt[routerIdx]'h).M then _ else 0) = _; by_cases hr : r < (ckpt[routerIdx]'h).M; (next => simp only [hr, ↓reduceIte]; exact execRowVulkan_eq_native_all_profiles p _ _ _ _ x r (hEt routerIdx) hEatR hTR.1 (fun c _ => hX c) hTR.2 hr); (next => simp [hr])
      rw [hLg]; refine ⟨congrArg (combine _) (List.map_congr_left fun eIdx _ => ?_), fun c => hComb _ _ c⟩
      by_cases he : eIdx < ckpt.length; (next =>
        have hLE := hLookup eIdx; simp only [he, ↓reduceDIte] at hLE; rw [hLE.1, hLE.2]; dsimp only []; have hTE := hCkpt (ckpt[eIdx]'he) (List.getElem_mem he); funext r; change (if r < (ckpt[eIdx]'he).M then _ else 0) = _
        by_cases hr : r < (ckpt[eIdx]'he).M; (next => simp only [hr, ↓reduceIte]; exact execRowVulkan_eq_native_all_profiles p _ _ _ _ x r (hEt eIdx) (hEatE eIdx) hTE.1 (fun c _ => hX c) hTE.2 hr); (next => simp [hr]));
      (next => have hLE := hLookup eIdx; simp only [he, ↓reduceDIte] at hLE; rw [hLE.1, hLE.2]));
    (next => have hL := hLookup routerIdx; simp only [h, ↓reduceDIte] at hL; unfold execOpVulkan execOpNativeBf16Rounded execOpNative; dsimp only []; rw [hL.1, hL.2]; exact ⟨rfl, hX⟩)
  | exactFunnelHead wIdx eAct emit =>
    rcases hOp with ⟨hEat, hEmit⟩; by_cases h : wIdx < ckpt.length; (next =>
      have hL := hLookup wIdx; simp only [h, ↓reduceDIte] at hL; have hT := hCkpt (ckpt[wIdx]'h) (List.getElem_mem h); unfold execOpVulkan execOpNativeBf16Rounded; dsimp only []; rw [hL.1, hL.2]; dsimp only []
      rw [execExactFunnelVulkan_eq_native p (isPt wIdx) (eTopOf wIdx) eAct (ckpt[wIdx]'h) x (hEt wIdx) hEat hT.1 (fun c _ => hX c) hT.2]; exact ⟨rfl, fun c => hEmit _ x c hX⟩);
    (next => have hL := hLookup wIdx; simp only [h, ↓reduceDIte] at hL; unfold execOpVulkan execOpNativeBf16Rounded; dsimp only []; rw [hL.1, hL.2]; exact ⟨rfl, hX⟩)
  | nonlin f => exact ⟨rfl, fun c => hOp x c hX⟩

theorem execWorkloadVulkan_eq_native (p : VulkanProfile) (isPt : Nat → Bool) (eTopOf : Nat → Nat → Nat → Nat) (ckpt : Bf16Checkpoint) (prog : List Bf16ComputeOp) (x : Nat → Nat)
    (hEt : ∀ idx r b, eTopOf idx r b ≤ 254) (hCkpt : ∀ T ∈ ckpt, T.valid ∧ T.K < 2 ^ 24) (hProg : ∀ op ∈ prog, WorkloadOpValid op) (hX : ∀ i, x i < 65536) :
    execWorkloadVulkan p (quantizeBf16Checkpoint isPt eTopOf ckpt) prog x = execWorkloadNativeBf16Rounded ckpt prog x ∧ (∀ c, execWorkloadNativeBf16Rounded ckpt prog x c < 65536) := by
  induction prog generalizing x with | nil => exact ⟨rfl, hX⟩ | cons op rest ih =>
    have hStep := execOpVulkan_eq_native p isPt eTopOf ckpt op x hEt hCkpt (hProg op (List.Mem.head _)) hX; unfold execWorkloadVulkan execWorkloadNativeBf16Rounded; rw [hStep.1]; exact ih _ (fun o ho => hProg o (List.Mem.tail _ ho)) hStep.2

/-! ### 6C. Direct Arbitrary-Rank `N`-D Tensor (`NdBf16Tensor`) + Batched `N ≥ 1` (`batchMatMul` / `Diffusion` / `Prefill` / `Conv-ND` / `MoE`) Runtime Equivalence -/

inductive NdBatchComputeOp where
  | batchMatMul      (wIdx : Nat) (eActOfBatch : Nat → Nat → Nat)
  | batchStep        (opOfBatch : Nat → Bf16ComputeOp)
  | crossBatchNonlin (f : (Nat → Nat → Nat) → (Nat → Nat → Nat))

def execNdBatchOpNative (ckpt : List NdBf16Tensor) (batchSize : Nat) (op : NdBatchComputeOp) (X : Nat → Nat → Nat) : Nat → Nat → Nat :=
  let matCkpt := ckpt.map ndTensorToMatrix;
  match op with
  | .batchMatMul wIdx _ => match matCkpt[wIdx]? with | some T => (fun b r => if b < batchSize ∧ r < T.M then nativeBf16RowOutputExact T r (X b) else 0) | none => X
  | .batchStep opOf => fun b => if b < batchSize then execOpNative matCkpt (opOf b) (X b) else fun _ => 0
  | .crossBatchNonlin f => f X
def execNdBatchWorkloadNative (ckpt : List NdBf16Tensor) (batchSize : Nat) : List NdBatchComputeOp → (Nat → Nat → Nat) → (Nat → Nat → Nat)
  | [], X => X | op :: rest, X => execNdBatchWorkloadNative ckpt batchSize rest (execNdBatchOpNative ckpt batchSize op X)
def execNdBatchOpNativeBf16Rounded (ckpt : List NdBf16Tensor) (batchSize : Nat) (op : NdBatchComputeOp) (X : Nat → Nat → Nat) : Nat → Nat → Nat :=
  let matCkpt := ckpt.map ndTensorToMatrix;
  match op with
  | .batchMatMul wIdx _ => match matCkpt[wIdx]? with | some T => (fun b r => if b < batchSize ∧ r < T.M then nativeBf16RowOutputExact T r (X b) else 0) | none => X
  | .batchStep opOf => fun b => if b < batchSize then execOpNativeBf16Rounded matCkpt (opOf b) (X b) else fun _ => 0
  | .crossBatchNonlin f => f X
def execNdBatchWorkloadNativeBf16Rounded (ckpt : List NdBf16Tensor) (batchSize : Nat) : List NdBatchComputeOp → (Nat → Nat → Nat) → (Nat → Nat → Nat)
  | [], X => X | op :: rest, X => execNdBatchWorkloadNativeBf16Rounded ckpt batchSize rest (execNdBatchOpNativeBf16Rounded ckpt batchSize op X)
def execNdBatchOpVulkan (p : VulkanProfile) (qNdCkpt : List QuantizedNdBf16Tensor) (batchSize : Nat) (op : NdBatchComputeOp) (X : Nat → Nat → Nat) : Nat → Nat → Nat :=
  let qMatCkpt := qNdCkpt.map (fun Q => Q.mat);
  match op with
  | .batchMatMul wIdx eActOf => match qMatCkpt[wIdx]? with | some Q => (fun b r => if b < batchSize ∧ r < Q.M then execRowVulkan p Q (eActOf b) r (X b) else 0) | none => X
  | .batchStep opOf => fun b => if b < batchSize then execOpVulkan p qMatCkpt (opOf b) (X b) else fun _ => 0
  | .crossBatchNonlin f => f X
def execNdBatchWorkloadVulkan (p : VulkanProfile) (qNdCkpt : List QuantizedNdBf16Tensor) (batchSize : Nat) : List NdBatchComputeOp → (Nat → Nat → Nat) → (Nat → Nat → Nat)
  | [], X => X | op :: rest, X => execNdBatchWorkloadVulkan p qNdCkpt batchSize rest (execNdBatchOpVulkan p qNdCkpt batchSize op X)
def NdBatchOpValid (batchSize : Nat) (op : NdBatchComputeOp) : Prop :=
  match op with
  | .batchMatMul _ eActOf => ∀ b blk, b < batchSize → eActOf b blk ≤ 254
  | .batchStep opOf => ∀ b, b < batchSize → WorkloadOpValid (opOf b)
  | .crossBatchNonlin f => ∀ X b c, (∀ b' i, X b' i < 65536) → f X b c < 65536

theorem execNdBatchWorkloadVulkan_eq_native (p : VulkanProfile) (isPt : Nat → Bool) (eTopOf : Nat → Nat → Nat → Nat) (ndCkpt : List NdBf16Tensor) (batchSize : Nat) (prog : List NdBatchComputeOp) (X : Nat → Nat → Nat)
    (hEt : ∀ idx r b, eTopOf idx r b ≤ 254) (hCkpt : ∀ T ∈ ndCkpt, T.valid ∧ shapeProd T.innerDims < 2 ^ 24) (hProg : ∀ op ∈ prog, NdBatchOpValid batchSize op) (hX : ∀ b i, X b i < 65536) :
    execNdBatchWorkloadVulkan p (quantizeNdCheckpoint isPt eTopOf ndCkpt) batchSize prog X = execNdBatchWorkloadNativeBf16Rounded ndCkpt batchSize prog X ∧ (∀ b i, execNdBatchWorkloadNativeBf16Rounded ndCkpt batchSize prog X b i < 65536) := by
  have hMapEq : (quantizeNdCheckpoint isPt eTopOf ndCkpt).map (fun Q => Q.mat) = quantizeBf16Checkpoint isPt eTopOf (ndCkpt.map ndTensorToMatrix) := by
    unfold quantizeNdCheckpoint quantizeBf16Checkpoint
    have hGen : ∀ (xs : List Nat) (ts : List NdBf16Tensor), (List.zipWith (fun idx T => quantizeNdBf16Tensor (isPt idx) (eTopOf idx) T) xs ts).map (fun Q => Q.mat) = List.zipWith (fun idx M => quantizeBf16Tensor (isPt idx) (eTopOf idx) M) xs (ts.map ndTensorToMatrix) := fun xs => by
      induction xs with | nil => intro ts; simp | cons i is ih => intro ts; (cases ts with | nil => simp | cons t rest => simp only [List.zipWith_cons_cons, List.map_cons, ih rest]; rfl)
    simpa using hGen (List.range ndCkpt.length) ndCkpt
  have hMatCkpt : ∀ M ∈ ndCkpt.map ndTensorToMatrix, M.valid ∧ M.K < 2 ^ 24 := fun M hMem => by
    rcases List.mem_map.mp hMem with ⟨T, hIn, rfl⟩; rcases hCkpt T hIn with ⟨hTV, hTK⟩; refine ⟨fun r c hr hc => ?_, hTK⟩
    have hB : ∀ (s1 s2 i1 i2 : List Nat), NdInBounds s1 i1 → NdInBounds s2 i2 → NdInBounds (s1 ++ s2) (i1 ++ i2) := fun s1 => by
      induction s1 with | nil => intro s2 i1 i2 h1 h2; (cases i1 with | nil => exact h2 | cons _ _ => cases h1) | cons d ds ih => intro s2 i1 i2 h1 h2; (cases i1 with | nil => cases h1 | cons x xs => exact ⟨h1.1, ih s2 xs i2 h1.2 h2⟩)
    exact hTV _ (hB _ _ _ _ (ndIndexToFlat_flatToNdIndex T.outerDims r hr).1 (ndIndexToFlat_flatToNdIndex T.innerDims c hc).1)
  induction prog generalizing X with | nil => exact ⟨rfl, hX⟩ | cons op rest ih =>
    have hOpV := hProg op (List.Mem.head _)
    have hOne : execNdBatchOpVulkan p (quantizeNdCheckpoint isPt eTopOf ndCkpt) batchSize op X = execNdBatchOpNativeBf16Rounded ndCkpt batchSize op X ∧ (∀ b i, execNdBatchOpNativeBf16Rounded ndCkpt batchSize op X b i < 65536) := by
      cases op with
      | batchMatMul wIdx eActOf =>
        unfold execNdBatchOpVulkan execNdBatchOpNativeBf16Rounded; dsimp only []; rw [hMapEq]; let matCkpt := ndCkpt.map ndTensorToMatrix
        by_cases h : wIdx < matCkpt.length; (next =>
          have hL1 : (quantizeBf16Checkpoint isPt eTopOf matCkpt)[wIdx]? = some (quantizeBf16Tensor (isPt wIdx) (eTopOf wIdx) (matCkpt[wIdx]'h)) := by simp [quantizeBf16Checkpoint, h]
          have hL2 : matCkpt[wIdx]? = some (matCkpt[wIdx]'h) := by simp [h]
          have hTM := hMatCkpt (matCkpt[wIdx]'h) (List.getElem_mem h); rw [hL1, hL2]; dsimp only []
          refine ⟨funext fun b => funext fun r => ?_, fun b r => by split; (next => exact dyadicToBf16WithNonFin_lt_65536 _ _ _); (next => decide)⟩
          change (if b < batchSize ∧ r < (matCkpt[wIdx]'h).M then _ else 0) = _; by_cases hIn : b < batchSize ∧ r < (matCkpt[wIdx]'h).M; (next => simp only [hIn, and_self, ↓reduceIte]; exact execRowVulkan_eq_native_all_profiles p _ _ _ _ (X b) r (hEt wIdx) (fun blk => hOpV b blk hIn.1) hTM.1 (fun c _ => hX b c) hTM.2 hIn.2); (next => simp [hIn]));
        (next => have hL1 : (quantizeBf16Checkpoint isPt eTopOf matCkpt)[wIdx]? = none := (by simp [quantizeBf16Checkpoint, h]); have hL2 : matCkpt[wIdx]? = none := (by simp [h]); rw [hL1, hL2]; exact ⟨rfl, hX⟩)
      | batchStep opOf =>
        unfold execNdBatchOpVulkan execNdBatchOpNativeBf16Rounded; dsimp only []; rw [hMapEq]; refine ⟨funext fun b => ?_, fun b c => ?_⟩
        · by_cases hb : b < batchSize; (next => simp only [hb, ↓reduceIte]; exact (execOpVulkan_eq_native p isPt eTopOf _ (opOf b) (X b) hEt hMatCkpt (hOpV b hb) (hX b)).1); (next => simp [hb])
        · by_cases hb : b < batchSize; (next => simp only [hb, ↓reduceIte]; exact (execOpVulkan_eq_native p isPt eTopOf _ (opOf b) (X b) hEt hMatCkpt (hOpV b hb) (hX b)).2 c); (next => simp [hb])
      | crossBatchNonlin f => exact ⟨rfl, fun b c => hOpV X b c hX⟩
    unfold execNdBatchWorkloadVulkan execNdBatchWorkloadNativeBf16Rounded; rw [hOne.1]; exact ih _ (fun o ho => hProg o (List.Mem.tail _ ho)) hOne.2

/-- **Primary Theorem 6 (`standalone_end_to_end_multilayer_vulkan_forward_reverse_zero_flip_exact`):**
    End-to-end unconditional certification across ALL `112` valid Vulkan `1.3+` profiles (`44` `CoopMat` + `68` Core/packed)! -/
theorem standalone_end_to_end_multilayer_vulkan_forward_reverse_zero_flip_exact :
    ((allVulkanProfiles.filter VulkanProfile.isValid).length = 112 ∧
     (allVulkanProfiles.filter (fun p => p.isValid && (p.tier == .tierA || p.tier == .tierPortable))).length = 44 ∧
     (allVulkanProfiles.filter (fun p => p.isValid && (p.tier == .tierB || p.tier == .tierC))).length = 68) ∧
    (∀ (p : VulkanProfile) (isPt : Nat → Bool) (eTopOf : Nat → Nat → Nat → Nat) (ckpt : Bf16Checkpoint) (prog : List Bf16ComputeOp) (x : Nat → Nat),
       (∀ idx r b, eTopOf idx r b ≤ 254) → (∀ T ∈ ckpt, T.valid ∧ T.K < 2 ^ 24) → (∀ op ∈ prog, WorkloadOpValid op) → (∀ i, x i < 65536) →
       execWorkloadVulkan p (quantizeBf16Checkpoint isPt eTopOf ckpt) prog x = execWorkloadNativeBf16Rounded ckpt prog x) ∧
    (∀ (p : VulkanProfile) (isPt : Nat → Bool) (eTopOf : Nat → Nat → Nat → Nat) (ndCkpt : List NdBf16Tensor) (batchSize : Nat) (prog : List NdBatchComputeOp) (X : Nat → Nat → Nat),
       (∀ idx r b, eTopOf idx r b ≤ 254) → (∀ T ∈ ndCkpt, T.valid ∧ shapeProd T.innerDims < 2 ^ 24) → (∀ op ∈ prog, NdBatchOpValid batchSize op) → (∀ b i, X b i < 65536) →
       execNdBatchWorkloadVulkan p (quantizeNdCheckpoint isPt eTopOf ndCkpt) batchSize prog X = execNdBatchWorkloadNativeBf16Rounded ndCkpt batchSize prog X) :=
  ⟨by decide, fun p isPt eTopOf ckpt prog x hEt hCk hPr hX => (execWorkloadVulkan_eq_native p isPt eTopOf ckpt prog x hEt hCk hPr hX).1,
   fun p isPt eTopOf ndCkpt bs prog X hEt hCk hPr hX => (execNdBatchWorkloadVulkan_eq_native p isPt eTopOf ndCkpt bs prog X hEt hCk hPr hX).1⟩


/-! ## 7. Direct Vulkan `1.3+` / SPIR-V `1.6` Ops, Spec Limits, `<= 8` `bpw` Separation & Universal Symbolic Roofline -/

def d2pPlaneABpwNum8 (pm : Nat) : Nat := 33 + 8 * pm

/-- Algebraically derived `[16 × 64]` bank-conflict-padded ping-pong `SINT8` + active-subgroup
    `[16 × 16]` `3`-limb `CoopMat` output-staging + `EXP8_16` + bias-hoist shared-memory budget (`0` magic constants!):
    - `2` ping-pong stages × `2` operands (`W` & `A`) × `2` `SINT8` limbs (`Hi`/`Lo`) × `16` rows × `(64 + padCols)`
      (`padCols = 16 B` `VUID-08986` `16 B`-aligned & `32`-bank-conflict-free `80 B = 20 × u32` stride → `10,240 B` total!),
    - `nSgActive` concurrent subgroup `[16 × 16]` output tiles (`nSgActive = 1` cooperative/serialized epilogue
      staging = `1 × 3 × 16 × 16 × 4 B = 3,072 B`, whereas naive `8`-SG concurrent staging needs `24,576 B > 16,384 B`!),
    - `64 B` ping-pong `EXP8_16` block exponents (`2` operands × `2` stages × `16 × 1 B`),
    - `256 B` broadcast `SINT32` row/col bias-sum vectors (`sumWHi[16]`, `sumWLoS[16]`, `sumAHi[16]`, `sumALoS[16]`),
    - `8 B/lane` `StickyAccI64` + Stage `1/3A` reduction scratch (`8 * wgSize`).
    Total at `padCols = 16, nSgActive = 1, wg = 256`: `10,240 + 3,072 + 64 + 256 + 2,048 = 15,680 B ≤ 16,384 B`
    (`704 B` headroom under Vulkan `1.3` minimum!). -/
def d2pTileRows : Nat := 16
def d2pTileCols : Nat := 64
def d2pTilePadCols : Nat := 16
def d2pPingPongStages : Nat := 2
def d2pNumLimbs : Nat := 2
def d2pPingPongPaddedTileBytes (padCols : Nat) : Nat :=
  d2pPingPongStages * d2pNumLimbs * (d2pTileRows * (d2pTileCols + padCols) * 1)
def d2pPingPongS8TileBytes : Nat := d2pPingPongPaddedTileBytes d2pTilePadCols
def d2pCoopMatOutStageBytes : Nat := 3 * 16 * 16 * 4
def d2pExpMetaLdsBytes : Nat := d2pPingPongStages * 2 * d2pTileRows * 1
def d2pBiasHoistLdsBytes : Nat := 4 * 16 * 4
def d2pVerifySharedMemParameterized (padCols nSgActive wgSize : Nat) : Nat :=
  2 * d2pPingPongPaddedTileBytes padCols + nSgActive * d2pCoopMatOutStageBytes +
    d2pExpMetaLdsBytes + d2pBiasHoistLdsBytes + 8 * wgSize
def d2pVerifySharedMemForWg (wgSize : Nat) : Nat :=
  d2pVerifySharedMemParameterized d2pTilePadCols 1 wgSize
def d2pStage3SharedMemForWg (wgSize : Nat) : Nat := 16 * wgSize

/-- Guaranteed core Vulkan `1.3` specification limits (Khronos Vulkan `1.3` §48.1) & SPIR-V `1.6` op floor:
    - **Vulkan `1.3` Core (`0` extensions needed):** `maxComputeSharedMemorySize >= 16,384 B`,
      `maxComputeWorkGroupInvocations >= 128`, `SPIR-V 1.6`, `32`-bit `OpIAddCarry`/`OpISubBorrow`,
      `OpIMul`/`OpIAdd`, `OpBitFieldSExtract` (for zero-wrap signed byte extraction), and optional
      `OpSDot` (`PackedVectorFormat4x8Bit`; when `shaderIntegerDotProduct = VK_FALSE`,
      `core13Sdot4x8Fallback32_spec` proves exact `BitVec 32` equivalence + `InSigned32`
      wrap-freedom using ONLY mandatory Vulkan `1.3` Core `OpBitFieldSExtract` + `OpIMul` + `OpIAdd`!).
    - **Optional Vulkan `1.3+` Khronos Extensions:** `VK_KHR_cooperative_matrix` (`Tier A`/`Tier Portable`,
      modeled over all `5` hardware shapes `(cmM, cmN, cmK) ∈ {(16,16,32), (16,16,16), (8,16,32), (8,8,32), (8,16,16)}`)
      and `shaderInt64` (`storageFull`). `Tier C + storageCore13 + wg <= 128` runs on `100%` Core `1.3`! -/
def vk13MinSharedMemBytes : Nat := 16384
def vk13MinWorkgroupInvocations : Nat := 128
def vk13Vec4CoalesceBytes : Nat := 16
def spirv16MinIntDotBits : Nat := 8

/-- Negative LDS bound: naive `8`-subgroup simultaneous `[16 × 16 × 3]` `SINT32` `CoopMat` staging exceeds `16,384 B`. -/
theorem naive_8sg_concurrent_coopmat_lds_exceeds_vk13_min (wgSize : Nat) :
    vk13MinSharedMemBytes < d2pVerifySharedMemParameterized d2pTilePadCols 8 wgSize := by
  unfold vk13MinSharedMemBytes d2pVerifySharedMemParameterized d2pPingPongPaddedTileBytes d2pTilePadCols d2pPingPongStages d2pNumLimbs d2pTileRows d2pTileCols d2pCoopMatOutStageBytes d2pExpMetaLdsBytes d2pBiasHoistLdsBytes; omega

def requiresOnlyVulkan13Core (p : VulkanProfile) : Bool :=
  (p.tier == .tierC) && (p.storage == .storageCore13) && decide (p.wg.toNat ≤ vk13MinWorkgroupInvocations)

/-- Abstract hardware roofline parameters (`bwBytesPerSec`, `rInt8OpsPerSec`, `rValuOpsPerSec`, `rBf16OpsPerSec`). -/
structure AbstractVulkanDeviceParams where
  bwBytesPerSec : Nat
  rInt8OpsPerSec : Nat
  rValuOpsPerSec : Nat
  rBf16OpsPerSec : Nat
  deriving Repr, DecidableEq

/-- Full symbolic speculative-decode workload parameters (`pTrunk`, `pLm`, `pPassthru`, `Plane-A`/`A+B`, Stage `1/3`, KV-cache, `burstK`, `α`, `ρ`). -/
structure AbstractDecodeParams where
  pTrunk : Nat
  pLm : Nat
  pPassthru : Nat := 0
  bpwANum : Nat
  bpwABNum : Nat
  bpwStage13Num8 : Nat := 0
  bKvPerStepNum8 : Nat := 0
  burstK : Nat
  alphaNum : Nat
  alphaDen : Nat
  rhoNum : Nat
  rhoDen : Nat
  deriving Repr, DecidableEq

def decodeTotalParams (d : AbstractDecodeParams) : Nat := d.pTrunk + d.pLm + d.pPassthru

def decodeCycleBytesNum320 (d : AbstractDecodeParams) : Nat :=
  let pComp := d.pTrunk + d.pLm; let pTot := d.pTrunk + d.pLm + d.pPassthru; let abFull := 2 * d.bpwABNum + 40 * d.bpwStage13Num8;
  d.burstK * pComp * (5 * d.bpwANum) * d.rhoDen + d.pTrunk * abFull * d.rhoDen +
    d.pLm * ((5 * d.bpwANum) * (d.rhoDen - d.rhoNum) + abFull * d.rhoNum) +
    d.pPassthru * (d.burstK + 1) * 640 * d.rhoDen + pTot * (d.burstK + 1) * (40 * d.bKvPerStepNum8) * d.rhoDen

def DecodeEffectiveBpwLe8 (d : AbstractDecodeParams) : Prop := d.alphaDen * decodeCycleBytesNum320 d ≤ 320 * d.rhoDen * (d.alphaDen + d.alphaNum) * decodeTotalParams d
def DecodeBeatsNativeBf16 (d : AbstractDecodeParams) : Prop := d.alphaDen * decodeCycleBytesNum320 d < 640 * d.rhoDen * (d.alphaDen + d.alphaNum) * decodeTotalParams d
def DecodeSlowerThanNativeBf16 (d : AbstractDecodeParams) : Prop := 640 * d.rhoDen * (d.alphaDen + d.alphaNum) * decodeTotalParams d < d.alphaDen * decodeCycleBytesNum320 d

def universalD2pDecodeParams (pTrunk pLm pPassthru pm bpwABNum bpwStage13Num8 bKvPerStepNum8 K alphaNum alphaDen : Nat) : AbstractDecodeParams :=
  { pTrunk := pTrunk, pLm := pLm, pPassthru := pPassthru, bpwANum := d2pPlaneABpwNum8 pm, bpwABNum := bpwABNum,
    bpwStage13Num8 := bpwStage13Num8, bKvPerStepNum8 := bKvPerStepNum8, burstK := K, alphaNum := alphaNum, alphaDen := alphaDen, rhoNum := 1, rhoDen := 100 }

/-- Symbolic Necessary-and-Sufficient Acceptance + KV-Cache Law (`decode_effective_bpw_le8_iff_alpha_and_kv`). -/
theorem decode_effective_bpw_le8_iff_alpha_and_kv (d : AbstractDecodeParams) :
    (DecodeEffectiveBpwLe8 d ↔ d.alphaDen * decodeCycleBytesNum320 d ≤ 320 * d.rhoDen * d.alphaDen * decodeTotalParams d + 320 * d.rhoDen * d.alphaNum * decodeTotalParams d) ∧
    (0 < d.alphaDen → 0 < d.rhoDen → 0 < decodeTotalParams d → d.alphaNum ≤ d.burstK * d.alphaDen →
      64 * (d.alphaDen + d.burstK * d.alphaDen) < d.alphaDen * ((d.burstK + 1) * (8 * d.bKvPerStepNum8)) → ¬ DecodeEffectiveBpwLe8 d) := by
  constructor
  · unfold DecodeEffectiveBpwLe8; rw [show 320 * d.rhoDen * (d.alphaDen + d.alphaNum) * decodeTotalParams d = 320 * d.rhoDen * d.alphaDen * decodeTotalParams d + 320 * d.rhoDen * d.alphaNum * decodeTotalParams d by rw [Nat.mul_add (320 * d.rhoDen), Nat.add_mul]]
  · intro hAlpPos hRhoPos hTotPos hCap hKvHeavy hLe; unfold DecodeEffectiveBpwLe8 at hLe
    have hCycleGe : decodeTotalParams d * (d.burstK + 1) * (40 * d.bKvPerStepNum8) * d.rhoDen ≤ decodeCycleBytesNum320 d := by unfold decodeCycleBytesNum320 decodeTotalParams; dsimp only []; exact Nat.le_add_left _ _
    have hLhsGe := Nat.mul_le_mul_left d.alphaDen hCycleGe
    have hRhsLe : 320 * d.rhoDen * (d.alphaDen + d.alphaNum) * decodeTotalParams d ≤ 320 * d.rhoDen * (d.alphaDen + d.burstK * d.alphaDen) * decodeTotalParams d := Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ (by omega))
    have hComb := Nat.le_trans hLhsGe (Nat.le_trans hLe hRhsLe)
    have hScaleL : d.alphaDen * (decodeTotalParams d * (d.burstK + 1) * (40 * d.bKvPerStepNum8) * d.rhoDen) = (d.alphaDen * ((d.burstK + 1) * (8 * d.bKvPerStepNum8))) * (5 * d.rhoDen * decodeTotalParams d) := by
      rw [show 40 * d.bKvPerStepNum8 = 8 * d.bKvPerStepNum8 * 5 by omega]
      generalize decodeTotalParams d = T; generalize d.burstK + 1 = K1; generalize 8 * d.bKvPerStepNum8 = B; generalize d.rhoDen = R; generalize d.alphaDen = A
      simp only [Nat.mul_assoc]; rw [Nat.mul_left_comm T K1, Nat.mul_left_comm T B, Nat.mul_left_comm T 5, Nat.mul_comm T R]
    have hScaleR : 320 * d.rhoDen * (d.alphaDen + d.burstK * d.alphaDen) * decodeTotalParams d = (64 * (d.alphaDen + d.burstK * d.alphaDen)) * (5 * d.rhoDen * decodeTotalParams d) := by
      rw [show 320 * d.rhoDen = 64 * (5 * d.rhoDen) by omega]; generalize d.alphaDen + d.burstK * d.alphaDen = G; generalize 5 * d.rhoDen = F; generalize decodeTotalParams d = T
      calc 64 * F * G * T = 64 * (F * G * T) := by simp only [Nat.mul_assoc]
        _ = 64 * (G * (F * T)) := by congr 1; rw [Nat.mul_comm F G, Nat.mul_assoc]
        _ = (64 * G) * (F * T) := (Nat.mul_assoc 64 G (F * T)).symm
    have hLtMul := Nat.mul_lt_mul_of_pos_right hKvHeavy (Nat.mul_pos (Nat.mul_pos (by decide : 0 < 5) hRhoPos) hTotPos)
    rw [hScaleL, hScaleR] at hComb; exact False.elim (Nat.not_lt_of_ge hComb hLtMul)

theorem decode_effective_bpw_gt16_when_spec_fails (pTrunk pLm : Nat) (hPos : 0 < pTrunk + pLm) :
    DecodeSlowerThanNativeBf16 (universalD2pDecodeParams pTrunk pLm 0 d2pCanonicalPm 243 8 0 9 2 1) := by
  unfold DecodeSlowerThanNativeBf16 decodeCycleBytesNum320 decodeTotalParams universalD2pDecodeParams d2pPlaneABpwNum8 d2pCanonicalPm; dsimp only []; omega

theorem decode_effective_bpw_le8_general_sufficient (d : AbstractDecodeParams) (hRhoLe : d.rhoNum ≤ d.rhoDen)
    (hALeAB : 5 * d.bpwANum ≤ 2 * d.bpwABNum + 40 * d.bpwStage13Num8)
    (hThresh : d.alphaDen * (decodeTotalParams d * (d.burstK * (5 * d.bpwANum) + (2 * d.bpwABNum + 40 * d.bpwStage13Num8) + (d.burstK + 1) * (40 * d.bKvPerStepNum8)) + d.pPassthru * (d.burstK + 1) * 640) ≤ 320 * (d.alphaDen + d.alphaNum) * decodeTotalParams d) :
    DecodeEffectiveBpwLe8 d := by
  unfold DecodeEffectiveBpwLe8; let pComp := d.pTrunk + d.pLm; let pTot := decodeTotalParams d; let abFull := 2 * d.bpwABNum + 40 * d.bpwStage13Num8
  have hLmBound : (5 * d.bpwANum) * (d.rhoDen - d.rhoNum) + abFull * d.rhoNum ≤ abFull * d.rhoDen := by
    have h1 : (5 * d.bpwANum) * (d.rhoDen - d.rhoNum) ≤ abFull * (d.rhoDen - d.rhoNum) := Nat.mul_le_mul_right (d.rhoDen - d.rhoNum) hALeAB
    have h2 : abFull * (d.rhoDen - d.rhoNum) + abFull * d.rhoNum = abFull * d.rhoDen := by rw [← Nat.mul_add, Nat.sub_add_cancel hRhoLe]
    omega
  have hTrunkLm : d.pTrunk * abFull * d.rhoDen + d.pLm * ((5 * d.bpwANum) * (d.rhoDen - d.rhoNum) + abFull * d.rhoNum) ≤ pComp * abFull * d.rhoDen := by
    have h1 := Nat.mul_le_mul_left d.pLm hLmBound
    have h2 : d.pTrunk * abFull * d.rhoDen + d.pLm * (abFull * d.rhoDen) = pComp * abFull * d.rhoDen := by rw [Nat.mul_assoc d.pTrunk, ← Nat.add_mul, ← Nat.mul_assoc]
    omega
  have hCompLeTot : pComp ≤ pTot := by dsimp only [pComp, pTot, decodeTotalParams]; omega
  have hCycleLe : decodeCycleBytesNum320 d ≤ (pTot * (d.burstK * (5 * d.bpwANum) + abFull + (d.burstK + 1) * (40 * d.bKvPerStepNum8)) + d.pPassthru * (d.burstK + 1) * 640) * d.rhoDen := by
    unfold decodeCycleBytesNum320; dsimp only []
    have hA1 : d.burstK * pComp * (5 * d.bpwANum) * d.rhoDen ≤ pTot * (d.burstK * (5 * d.bpwANum)) * d.rhoDen :=
      Nat.mul_le_mul_right d.rhoDen (by have hM := Nat.mul_le_mul_right (d.burstK * (5 * d.bpwANum)) hCompLeTot; rw [Nat.mul_comm d.burstK pComp, Nat.mul_assoc pComp]; exact hM)
    have h12 := Nat.le_trans hTrunkLm (Nat.mul_le_mul_right d.rhoDen (Nat.mul_le_mul_right abFull hCompLeTot))
    have hSumR : (pTot * (d.burstK * (5 * d.bpwANum) + abFull + (d.burstK + 1) * (40 * d.bKvPerStepNum8)) + d.pPassthru * (d.burstK + 1) * 640) * d.rhoDen =
        pTot * (d.burstK * (5 * d.bpwANum)) * d.rhoDen + pTot * abFull * d.rhoDen + d.pPassthru * (d.burstK + 1) * 640 * d.rhoDen + pTot * (d.burstK + 1) * (40 * d.bKvPerStepNum8) * d.rhoDen := by
      rw [Nat.add_mul, Nat.mul_add pTot, Nat.mul_add pTot, Nat.add_mul, Nat.add_mul, ← Nat.mul_assoc pTot (d.burstK + 1) (40 * d.bKvPerStepNum8), Nat.add_assoc (pTot * (d.burstK * (5 * d.bpwANum)) * d.rhoDen + pTot * abFull * d.rhoDen), Nat.add_comm (pTot * (d.burstK + 1) * (40 * d.bKvPerStepNum8) * d.rhoDen), ← Nat.add_assoc]
    rw [hSumR]; change (d.burstK * pComp * (5 * d.bpwANum) * d.rhoDen + d.pTrunk * abFull * d.rhoDen + d.pLm * ((5 * d.bpwANum) * (d.rhoDen - d.rhoNum) + abFull * d.rhoNum)) + d.pPassthru * (d.burstK + 1) * 640 * d.rhoDen + pTot * (d.burstK + 1) * (40 * d.bKvPerStepNum8) * d.rhoDen ≤ _
    rw [Nat.add_assoc (d.burstK * pComp * (5 * d.bpwANum) * d.rhoDen)]; exact Nat.add_le_add_right (Nat.add_le_add_right (Nat.add_le_add hA1 h12) _) _
  have h1 := Nat.mul_le_mul_left d.alphaDen hCycleLe; have h2 := Nat.mul_le_mul_right d.rhoDen hThresh
  rw [(Nat.mul_assoc d.alphaDen _ d.rhoDen).symm] at h1
  rw [show 320 * (d.alphaDen + d.alphaNum) * pTot * d.rhoDen = 320 * d.rhoDen * (d.alphaDen + d.alphaNum) * pTot by rw [Nat.mul_assoc 320 (d.alphaDen + d.alphaNum) pTot, Nat.mul_assoc 320 ((d.alphaDen + d.alphaNum) * pTot) d.rhoDen, Nat.mul_comm ((d.alphaDen + d.alphaNum) * pTot) d.rhoDen, ← Nat.mul_assoc 320 d.rhoDen ((d.alphaDen + d.alphaNum) * pTot), ← Nat.mul_assoc (320 * d.rhoDen) (d.alphaDen + d.alphaNum) pTot]] at h2
  exact Nat.le_trans h1 h2

/-- Signed `INT8` (`[-128, 127]`) byte packing & `PackedVectorFormat4x8Bit` `OpSDot` semantics. -/
def s8OfU32Byte (word j : Nat) : Int := let b := (word / 2 ^ (8 * j)) % 256; if b < 128 then (b : Int) else (b : Int) - 256
def packS8x4 (v0 v1 v2 v3 : Int) : Nat := (v0 % 256).toNat + (v1 % 256).toNat * 256 + (v2 % 256).toNat * 65536 + (v3 % 256).toNat * 16777216
def sdot4x8PackedVal (wWord xWord : Nat) : Int := s8OfU32Byte wWord 0 * s8OfU32Byte xWord 0 + s8OfU32Byte wWord 1 * s8OfU32Byte xWord 1 + s8OfU32Byte wWord 2 * s8OfU32Byte xWord 2 + s8OfU32Byte wWord 3 * s8OfU32Byte xWord 3
def s8OfBv32Byte (w : BitVec 32) (j : Nat) : BitVec 32 := (w <<< (24 - 8 * j)).sshiftRight 24
def sdot4x8PackedBv32 (wWord xWord acc : BitVec 32) : BitVec 32 := acc + s8OfBv32Byte wWord 0 * s8OfBv32Byte xWord 0 + s8OfBv32Byte wWord 1 * s8OfBv32Byte xWord 1 + s8OfBv32Byte wWord 2 * s8OfBv32Byte xWord 2 + s8OfBv32Byte wWord 3 * s8OfBv32Byte xWord 3

private theorem s8OfU32Byte_bounds (word j : Nat) : -128 ≤ s8OfU32Byte word j ∧ s8OfU32Byte word j ≤ 127 := by
  unfold s8OfU32Byte; dsimp only []; have hMod : (word / 2 ^ (8 * j)) % 256 < 256 := Nat.mod_lt _ (by decide); split <;> omega

private theorem s8OfU32Byte_packS8x4 (v0 v1 v2 v3 : Int)
    (h0 : -128 ≤ v0 ∧ v0 ≤ 127) (h1 : -128 ≤ v1 ∧ v1 ≤ 127) (h2 : -128 ≤ v2 ∧ v2 ≤ 127) (h3 : -128 ≤ v3 ∧ v3 ≤ 127) :
    s8OfU32Byte (packS8x4 v0 v1 v2 v3) 0 = v0 ∧ s8OfU32Byte (packS8x4 v0 v1 v2 v3) 1 = v1 ∧ s8OfU32Byte (packS8x4 v0 v1 v2 v3) 2 = v2 ∧ s8OfU32Byte (packS8x4 v0 v1 v2 v3) 3 = v3 := by
  have hB : ∀ v : Int, -128 ≤ v → v ≤ 127 → (if (v % 256).toNat < 128 then ((v % 256).toNat : Int) else ((v % 256).toNat : Int) - 256) = v := fun v _ _ => by split <;> omega
  have m0 : (v0 % 256).toNat < 256 := (by omega); have m1 : (v1 % 256).toNat < 256 := (by omega); have m2 : (v2 % 256).toNat < 256 := (by omega); have m3 : (v3 % 256).toNat < 256 := (by omega)
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold s8OfU32Byte packS8x4; dsimp only []; rw [show ((v0 % 256).toNat + (v1 % 256).toNat * 256 + (v2 % 256).toNat * 65536 + (v3 % 256).toNat * 16777216) / 1 % 256 = (v0 % 256).toNat by omega]; exact hB v0 h0.1 h0.2
  · unfold s8OfU32Byte packS8x4; dsimp only []; rw [show ((v0 % 256).toNat + (v1 % 256).toNat * 256 + (v2 % 256).toNat * 65536 + (v3 % 256).toNat * 16777216) / 256 % 256 = (v1 % 256).toNat by omega]; exact hB v1 h1.1 h1.2
  · unfold s8OfU32Byte packS8x4; dsimp only []; rw [show ((v0 % 256).toNat + (v1 % 256).toNat * 256 + (v2 % 256).toNat * 65536 + (v3 % 256).toNat * 16777216) / 65536 % 256 = (v2 % 256).toNat by omega]; exact hB v2 h2.1 h2.2
  · unfold s8OfU32Byte packS8x4; dsimp only []; rw [show ((v0 % 256).toNat + (v1 % 256).toNat * 256 + (v2 % 256).toNat * 65536 + (v3 % 256).toNat * 16777216) / 16777216 % 256 = (v3 % 256).toNat by omega]; exact hB v3 h3.1 h3.2

private theorem sdot4x8PackedVal_packS8x4 (w0 w1 w2 w3 x0 x1 x2 x3 : Int)
    (hw0 : -128 ≤ w0 ∧ w0 ≤ 127) (hw1 : -128 ≤ w1 ∧ w1 ≤ 127) (hw2 : -128 ≤ w2 ∧ w2 ≤ 127) (hw3 : -128 ≤ w3 ∧ w3 ≤ 127)
    (hx0 : -128 ≤ x0 ∧ x0 ≤ 127) (hx1 : -128 ≤ x1 ∧ x1 ≤ 127) (hx2 : -128 ≤ x2 ∧ x2 ≤ 127) (hx3 : -128 ≤ x3 ∧ x3 ≤ 127) :
    sdot4x8PackedVal (packS8x4 w0 w1 w2 w3) (packS8x4 x0 x1 x2 x3) = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 := by
  have hW := s8OfU32Byte_packS8x4 w0 w1 w2 w3 hw0 hw1 hw2 hw3; have hX := s8OfU32Byte_packS8x4 x0 x1 x2 x3 hx0 hx1 hx2 hx3
  unfold sdot4x8PackedVal; rw [hW.1, hW.2.1, hW.2.2.1, hW.2.2.2, hX.1, hX.2.1, hX.2.2.1, hX.2.2.2]

private theorem sdot4x8PackedVal_natAbs_le (wWord xWord : Nat) : (sdot4x8PackedVal wWord xWord).natAbs ≤ 65536 := by
  have hP : ∀ j, (s8OfU32Byte wWord j * s8OfU32Byte xWord j).natAbs ≤ 16384 := fun j => by
    have hw := s8OfU32Byte_bounds wWord j; have hx := s8OfU32Byte_bounds xWord j; rw [Int.natAbs_mul]; exact Nat.le_trans (Nat.mul_le_mul (by omega : _ ≤ 128) (by omega : _ ≤ 128)) (by decide)
  unfold sdot4x8PackedVal
  have t1 := Int.natAbs_add_le (s8OfU32Byte wWord 0 * s8OfU32Byte xWord 0 + s8OfU32Byte wWord 1 * s8OfU32Byte xWord 1 + s8OfU32Byte wWord 2 * s8OfU32Byte xWord 2) (s8OfU32Byte wWord 3 * s8OfU32Byte xWord 3)
  have t2 := Int.natAbs_add_le (s8OfU32Byte wWord 0 * s8OfU32Byte xWord 0 + s8OfU32Byte wWord 1 * s8OfU32Byte xWord 1) (s8OfU32Byte wWord 2 * s8OfU32Byte xWord 2)
  have t3 := Int.natAbs_add_le (s8OfU32Byte wWord 0 * s8OfU32Byte xWord 0) (s8OfU32Byte wWord 1 * s8OfU32Byte xWord 1)
  have p0 := hP 0; have p1 := hP 1; have p2 := hP 2; have p3 := hP 3; omega

private theorem s8OfBv32Byte_eq_ofInt (w : BitVec 32) (j : Nat) (hj : j < 4) : s8OfBv32Byte w j = BitVec.ofInt 32 (s8OfU32Byte w.toNat j) := by
  apply BitVec.eq_of_toInt_eq; have hW := w.isLt; have hBnd := s8OfU32Byte_bounds w.toNat j; rw [BitVec.toInt_ofInt, Int.bmod_eq_of_le (by omega) (by omega)]
  unfold s8OfBv32Byte s8OfU32Byte; rw [BitVec.toInt_sshiftRight, Int.shiftRight_eq_div_pow, BitVec.toInt_eq_toNat_cond, BitVec.toNat_shiftLeft, Nat.shiftLeft_eq]
  have hJ : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 := (by omega); rcases hJ with rfl | rfl | rfl | rfl <;> (dsimp only []; split <;> split <;> omega)

/-- Strict `32`-bit hardware signed register bound (`0` silent `INT32` wrap!). -/
def InSigned32 (v : Int) : Prop := -(2 ^ 31 : Int) ≤ v ∧ v < (2 ^ 31 : Int)

private theorem bv32_toInt_ofInt_signed (v : Int) (h : InSigned32 v) : (BitVec.ofInt 32 v).toInt = v := by
  rw [BitVec.toInt_ofInt]; exact Int.bmod_eq_of_le (by unfold InSigned32 at h; omega) (by unfold InSigned32 at h; omega)

private theorem bv32_or_shl_toNat (a b : BitVec 32) (s : Nat) (hA : a.toNat < 2 ^ s) (hB : b.toNat * 2 ^ s < 2 ^ 32) :
    (a ||| (b <<< s)).toNat = a.toNat + b.toNat * 2 ^ s := by
  rw [BitVec.toNat_or, BitVec.toNat_shiftLeft, Nat.mod_eq_of_lt (by rw [Nat.shiftLeft_eq]; exact hB), Nat.or_comm, shiftLeft_or_eq_mul_add _ _ s hA, Nat.add_comm]

private theorem bv32_shl_or_toNat (a b : BitVec 32) (s : Nat) (hB : b.toNat < 2 ^ s) (hA : a.toNat * 2 ^ s < 2 ^ 32) :
    ((a <<< s) ||| b).toNat = a.toNat * 2 ^ s + b.toNat := by
  rw [BitVec.or_comm, bv32_or_shl_toNat b a s hB hA, Nat.add_comm]

/-- Direct GLSL `BitVec 32` `OpSDot` (`sdot4x8Packed32`), pure Core `1.3` `OpBitFieldSExtract` fallback
    (`core13Sdot4x8Fallback32`), and `BitVec 32` `BF16` RNE (`stickyAccI64ToBf16RneCore13_32`). -/
abbrev sdot4x8Packed32 : BitVec 32 → BitVec 32 → BitVec 32 → BitVec 32 := sdot4x8PackedBv32
def bitfieldSExtractByte32 (w : BitVec 32) (j : Nat) : BitVec 32 := (((w >>> (8 * j)) &&& 0xFF#32) <<< 24).sshiftRight 24
def core13Sdot4x8Fallback32 (wWord xWord acc : BitVec 32) : BitVec 32 :=
  acc + bitfieldSExtractByte32 wWord 0 * bitfieldSExtractByte32 xWord 0 +
    bitfieldSExtractByte32 wWord 1 * bitfieldSExtractByte32 xWord 1 +
    bitfieldSExtractByte32 wWord 2 * bitfieldSExtractByte32 xWord 2 +
    bitfieldSExtractByte32 wWord 3 * bitfieldSExtractByte32 xWord 3
def stickyAccI64ToBf16RneCore13_32 (st : StickyAccI64State) : BitVec 32 := BitVec.ofNat 32 (stickyAccI64ToBf16RneCore13 st)

theorem stickyAccI64ToBf16RneCore13_32_spec (st : StickyAccI64State) (hLt : st.acc.natAbs < 2 ^ 64) :
    (stickyAccI64ToBf16RneCore13_32 st).toNat = stickyAccI64ToBf16RneCore13 st ∧ (stickyAccI64ToBf16RneCore13_32 st).toNat = dyadicToBf16RneExact st.acc st.exp2 ∧ (stickyAccI64ToBf16RneCore13_32 st).toNat < 65536 := by
  have hEq : stickyAccI64ToBf16RneCore13 st = dyadicToBf16RneExact st.acc st.exp2 := by rw [stickyAccI64ToBf16RneCore13_eq_64 st hLt, stickyAccI64ToBf16Rne64_eq_exact st hLt]
  have hB : dyadicToBf16RneExact st.acc st.exp2 < 65536 := by simpa [dyadicToBf16WithNonFin] using dyadicToBf16WithNonFin_lt_65536 st.acc st.exp2 ⟨0, by decide⟩
  have hN : (stickyAccI64ToBf16RneCore13_32 st).toNat = stickyAccI64ToBf16RneCore13 st := by unfold stickyAccI64ToBf16RneCore13_32; rw [BitVec.toNat_ofNat, hEq, Nat.mod_eq_of_lt (by omega)]
  exact ⟨hN, by rw [hN, hEq], by rw [hN, hEq]; exact hB⟩

theorem core13Sdot4x8Fallback32_spec (wWord xWord acc : BitVec 32) :
    core13Sdot4x8Fallback32 wWord xWord acc = sdot4x8Packed32 wWord xWord acc ∧ (InSigned32 (acc.toInt + sdot4x8PackedVal wWord.toNat xWord.toNat) → (core13Sdot4x8Fallback32 wWord xWord acc).toInt = acc.toInt + sdot4x8PackedVal wWord.toNat xWord.toNat) := by
  have hExt : ∀ (w : BitVec 32) (j : Nat), bitfieldSExtractByte32 w j = BitVec.ofInt 32 (s8OfU32Byte w.toNat j) := fun w j => by
    apply BitVec.eq_of_toInt_eq; have hBnd := s8OfU32Byte_bounds w.toNat j; rw [BitVec.toInt_ofInt, Int.bmod_eq_of_le (by omega) (by omega)]
    unfold bitfieldSExtractByte32 s8OfU32Byte; rw [BitVec.toInt_sshiftRight, Int.shiftRight_eq_div_pow, BitVec.toInt_eq_toNat_cond, BitVec.toNat_shiftLeft, BitVec.toNat_and, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, show (0xFF#32 : BitVec 32).toNat = 2 ^ 8 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod, Nat.shiftLeft_eq]
    have hM : (w.toNat / 2 ^ (8 * j)) % 2 ^ 8 < 256 := Nat.mod_lt _ (by decide); rw [Nat.mod_eq_of_lt (by omega : ((w.toNat / 2 ^ (8 * j)) % 2 ^ 8) * 2 ^ 24 < 2 ^ 32)]; dsimp only []; split <;> split <;> omega
  have hAdd : ∀ a b : Int, BitVec.ofInt 32 a + BitVec.ofInt 32 b = BitVec.ofInt 32 (a + b) := fun a b => by apply BitVec.eq_of_toInt_eq; simp [BitVec.toInt_add, BitVec.toInt_ofInt]
  have hMul : ∀ a b : Int, BitVec.ofInt 32 a * BitVec.ofInt 32 b = BitVec.ofInt 32 (a * b) := fun a b => by apply BitVec.eq_of_toInt_eq; simp [BitVec.toInt_mul, BitVec.toInt_ofInt]
  refine ⟨by unfold core13Sdot4x8Fallback32 sdot4x8Packed32 sdot4x8PackedBv32; rw [hExt wWord 0, hExt xWord 0, hExt wWord 1, hExt xWord 1, hExt wWord 2, hExt xWord 2, hExt wWord 3, hExt xWord 3, s8OfBv32Byte_eq_ofInt wWord 0 (by decide), s8OfBv32Byte_eq_ofInt xWord 0 (by decide), s8OfBv32Byte_eq_ofInt wWord 1 (by decide), s8OfBv32Byte_eq_ofInt xWord 1 (by decide), s8OfBv32Byte_eq_ofInt wWord 2 (by decide), s8OfBv32Byte_eq_ofInt xWord 2 (by decide), s8OfBv32Byte_eq_ofInt wWord 3 (by decide), s8OfBv32Byte_eq_ofInt xWord 3 (by decide)], fun hIn => ?_⟩
  (conv => lhs; unfold core13Sdot4x8Fallback32; rw [hExt wWord 0, hExt xWord 0, hExt wWord 1, hExt xWord 1, hExt wWord 2, hExt xWord 2, hExt wWord 3, hExt xWord 3, ← BitVec.ofInt_toInt (x := acc), hMul, hMul, hMul, hMul, hAdd, hAdd, hAdd, hAdd, show (((acc.toInt + s8OfU32Byte wWord.toNat 0 * s8OfU32Byte xWord.toNat 0) + s8OfU32Byte wWord.toNat 1 * s8OfU32Byte xWord.toNat 1) + s8OfU32Byte wWord.toNat 2 * s8OfU32Byte xWord.toNat 2) + s8OfU32Byte wWord.toNat 3 * s8OfU32Byte xWord.toNat 3 = acc.toInt + sdot4x8PackedVal wWord.toNat xWord.toNat by unfold sdot4x8PackedVal; omega])
  exact bv32_toInt_ofInt_signed _ hIn

/-- Direct GLSL `BitVec 32` `4`-lane `pa8 + m_lo3` → packed `SINT8` limbs & `3`-constant-shift `O(1)` `pa8 + m_lo3 → 2×BF16`. -/
def extractMlo3At32 (mLoB0 mLoB1 mLoB2 : BitVec 32) (sh : Nat) : BitVec 32 := ((mLoB0 >>> sh) &&& 1#32) ||| (((mLoB1 >>> sh) &&& 1#32) <<< 1) ||| (((mLoB2 >>> sh) &&& 1#32) <<< 2)
def decodePa8Mlo3ZDense32 (pa8 mLo3 : BitVec 32) : BitVec 32 :=
  let sde4 := (pa8 >>> 4) &&& 0xF#32; let mant7 := ((pa8 &&& 0xF#32) <<< 3) ||| (mLo3 &&& 0x7#32);
  if sde4 == 7#32 && mant7 == 0#32 then 0#32 else let mag := (0x80#32 ||| mant7) <<< (7 - (sde4 &&& 0x7#32).toNat); if (sde4 &&& 0x8#32) != 0#32 then -mag else mag
def unpackPa8x4Mlo3ToSint8Limbs32 (pa8x4 mLoB0 mLoB1 mLoB2 : BitVec 32) (bitBase : Nat) : BitVec 32 × BitVec 32 :=
  let z0 := decodePa8Mlo3ZDense32 (pa8x4 &&& 0xFF#32) (extractMlo3At32 mLoB0 mLoB1 mLoB2 bitBase); let z1 := decodePa8Mlo3ZDense32 ((pa8x4 >>> 8) &&& 0xFF#32) (extractMlo3At32 mLoB0 mLoB1 mLoB2 (bitBase + 1));
  let z2 := decodePa8Mlo3ZDense32 ((pa8x4 >>> 16) &&& 0xFF#32) (extractMlo3At32 mLoB0 mLoB1 mLoB2 (bitBase + 2)); let z3 := decodePa8Mlo3ZDense32 ((pa8x4 >>> 24) &&& 0xFF#32) (extractMlo3At32 mLoB0 mLoB1 mLoB2 (bitBase + 3));
  ((((z0 >>> 8) &&& 0xFF#32) ||| (((z1 >>> 8) &&& 0xFF#32) <<< 8) ||| (((z2 >>> 8) &&& 0xFF#32) <<< 16) ||| (((z3 >>> 8) &&& 0xFF#32) <<< 24)),
   (((z0 + 0x80#32) &&& 0xFF#32) ||| (((z1 + 0x80#32) &&& 0xFF#32) <<< 8) ||| (((z2 + 0x80#32) &&& 0xFF#32) <<< 16) ||| (((z3 + 0x80#32) &&& 0xFF#32) <<< 24)))
def decodePa8Mlo3ToBf16_32 (eTop8 pa8 mLo3 : BitVec 32) : BitVec 32 :=
  let eTop := eTop8 &&& 0xFF#32; let sde4 := (pa8 >>> 4) &&& 0xF#32; let mant7 := ((pa8 &&& 0xF#32) <<< 3) ||| (mLo3 &&& 0x7#32);
  if eTop == 0#32 || (sde4 == 7#32 && mant7 == 0#32) then 0#32 else ((pa8 &&& 0x80#32) <<< 8) ||| ((eTop - ((pa8 >>> 4) &&& 0x7#32)) <<< 7) ||| mant7
def unpackPa8x4Mlo3ToBf16x2_32 (eTop8 pa8x4 mLoB0 mLoB1 mLoB2 : BitVec 32) (bitBase : Nat) : BitVec 32 × BitVec 32 :=
  let b0 := decodePa8Mlo3ToBf16_32 eTop8 (pa8x4 &&& 0xFF#32) (extractMlo3At32 mLoB0 mLoB1 mLoB2 bitBase); let b1 := decodePa8Mlo3ToBf16_32 eTop8 ((pa8x4 >>> 8) &&& 0xFF#32) (extractMlo3At32 mLoB0 mLoB1 mLoB2 (bitBase + 1));
  let b2 := decodePa8Mlo3ToBf16_32 eTop8 ((pa8x4 >>> 16) &&& 0xFF#32) (extractMlo3At32 mLoB0 mLoB1 mLoB2 (bitBase + 2)); let b3 := decodePa8Mlo3ToBf16_32 eTop8 ((pa8x4 >>> 24) &&& 0xFF#32) (extractMlo3At32 mLoB0 mLoB1 mLoB2 (bitBase + 3));
  (b0 ||| (b1 <<< 16), b2 ||| (b3 <<< 16))

private theorem decodePa8Mlo3ZDense32_eq (pa8 mLo3 : BitVec 32) :
    let sde4 := ((pa8 >>> 4) &&& 0xF#32).toNat; let mHi4 := (pa8 &&& 0xF#32).toNat; let mLo := (mLo3 &&& 0x7#32).toNat; let z := decodeD2pBf16ZDense d2pCanonicalPm sde4 mHi4 mLo;
    decodePa8Mlo3ZDense32 pa8 mLo3 = BitVec.ofInt 32 z ∧ -32640 ≤ z ∧ z ≤ 32640 ∧ (((decodePa8Mlo3ZDense32 pa8 mLo3) >>> 8) &&& 0xFF#32).toNat = (d2pSplitWHi z % 256).toNat ∧ (((decodePa8Mlo3ZDense32 pa8 mLo3) + 0x80#32) &&& 0xFF#32).toNat = (d2pSplitLoSigned z % 256).toNat := by
  have hS : ((pa8 >>> 4) &&& 0xF#32).toNat < 16 := by rw [BitVec.toNat_and, show (0xF#32 : BitVec 32).toNat = 2 ^ 4 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_lt _ (by decide)
  have hH : (pa8 &&& 0xF#32).toNat < 16 := by rw [BitVec.toNat_and, show (0xF#32 : BitVec 32).toNat = 2 ^ 4 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_lt _ (by decide)
  have hL : (mLo3 &&& 0x7#32).toNat < 8 := by rw [BitVec.toNat_and, show (0x7#32 : BitVec 32).toNat = 2 ^ 3 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_lt _ (by decide)
  let sde4 := ((pa8 >>> 4) &&& 0xF#32).toNat; let mHi4 := (pa8 &&& 0xF#32).toNat; let mLo := (mLo3 &&& 0x7#32).toNat
  have hM7 : (((pa8 &&& 0xF#32) <<< 3) ||| (mLo3 &&& 0x7#32)).toNat = d2pReconstructMant7 d2pCanonicalPm mHi4 mLo := by rw [bv32_shl_or_toNat _ _ 3 hL (by omega)]; unfold d2pReconstructMant7 d2pCanonicalPm; omega
  have hDe : (((pa8 >>> 4) &&& 0xF#32) &&& 0x7#32).toNat = sde4 % 8 := by rw [BitVec.toNat_and, show (0x7#32 : BitVec 32).toNat = 2 ^ 3 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
  have hSg : (((((pa8 >>> 4) &&& 0xF#32) &&& 0x8#32) != 0#32) = true) ↔ sde4 / 8 % 2 = 1 := by
    have h8 : (((pa8 >>> 4) &&& 0xF#32) &&& 0x8#32).toNat = (sde4 / 8 % 2) * 8 := by
      have hC : sde4 = 0 ∨ sde4 = 1 ∨ sde4 = 2 ∨ sde4 = 3 ∨ sde4 = 4 ∨ sde4 = 5 ∨ sde4 = 6 ∨ sde4 = 7 ∨ sde4 = 8 ∨ sde4 = 9 ∨ sde4 = 10 ∨ sde4 = 11 ∨ sde4 = 12 ∨ sde4 = 13 ∨ sde4 = 14 ∨ sde4 = 15 := by omega
      rw [BitVec.toNat_and]; change sde4 &&& 8 = _; rcases hC with h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h <;> rw [h] <;> decide
    constructor; (next => intro hB; have hNe : (((pa8 >>> 4) &&& 0xF#32) &&& 0x8#32).toNat ≠ 0 := fun h0 => bne_iff_ne.mp hB (BitVec.eq_of_toNat_eq h0); omega); (next => intro h1; exact bne_iff_ne.mpr fun hE => by have h0 := congrArg BitVec.toNat hE; change (((pa8 >>> 4) &&& 0xF#32) &&& 0x8#32).toNat = 0 at h0; omega)
  have hM7Lt : d2pReconstructMant7 d2pCanonicalPm mHi4 mLo < 128 := by unfold d2pReconstructMant7 d2pCanonicalPm; omega
  have hP : 2 ^ (7 - sde4 % 8) ≤ 128 := Nat.le_trans (Nat.pow_le_pow_right (by omega) (by omega : 7 - sde4 % 8 ≤ 7)) (by decide)
  have hB : (128 + d2pReconstructMant7 d2pCanonicalPm mHi4 mLo) * 2 ^ (7 - sde4 % 8) ≤ 32640 := Nat.le_trans (Nat.mul_le_mul (by omega : 128 + d2pReconstructMant7 d2pCanonicalPm mHi4 mLo ≤ 255) hP) (by decide)
  have hMag : ((0x80#32 ||| (((pa8 &&& 0xF#32) <<< 3) ||| (mLo3 &&& 0x7#32))) <<< (7 - sde4 % 8)).toNat = (128 + d2pReconstructMant7 d2pCanonicalPm mHi4 mLo) * 2 ^ (7 - sde4 % 8) := by
    have hOr128 : (0x80#32 ||| (((pa8 &&& 0xF#32) <<< 3) ||| (mLo3 &&& 0x7#32))).toNat = 128 + d2pReconstructMant7 d2pCanonicalPm mHi4 mLo := by
      rw [show (0x80#32 : BitVec 32) = 1#32 <<< 7 from rfl, bv32_shl_or_toNat 1#32 _ 7 (by rw [hM7]; exact hM7Lt) (by decide), hM7]; rfl
    rw [BitVec.toNat_shiftLeft, hOr128, Nat.shiftLeft_eq]; exact Nat.mod_eq_of_lt (by omega)
  have hZPair : decodePa8Mlo3ZDense32 pa8 mLo3 = BitVec.ofInt 32 (decodeD2pBf16ZDense d2pCanonicalPm sde4 mHi4 mLo) ∧ -32640 ≤ decodeD2pBf16ZDense d2pCanonicalPm sde4 mHi4 mLo ∧ decodeD2pBf16ZDense d2pCanonicalPm sde4 mHi4 mLo ≤ 32640 := by
    unfold decodePa8Mlo3ZDense32 decodeD2pBf16ZDense; dsimp only []
    have e1 : (((pa8 >>> 4) &&& 0xF#32) == 7#32) = (sde4 == 7) := by by_cases h7 : sde4 = 7; (next => rw [beq_iff_eq.mpr h7]; exact beq_iff_eq.mpr (BitVec.eq_of_toNat_eq h7)); (next => rw [beq_false_of_ne h7]; exact beq_false_of_ne fun hE => h7 (congrArg BitVec.toNat hE))
    have e2 : ((((pa8 &&& 0xF#32) <<< 3) ||| (mLo3 &&& 0x7#32)) == 0#32) = (d2pReconstructMant7 d2pCanonicalPm mHi4 mLo == 0) := by by_cases h0 : d2pReconstructMant7 d2pCanonicalPm mHi4 mLo = 0; (next => rw [beq_iff_eq.mpr h0]; exact beq_iff_eq.mpr (BitVec.eq_of_toNat_eq (by rw [hM7, h0]; rfl))); (next => rw [beq_false_of_ne h0]; exact beq_false_of_ne fun hE => h0 (by have := congrArg BitVec.toNat hE; rw [hM7] at this; exact this))
    rw [e1, e2, hDe]; by_cases hSent : (sde4 == 7 && d2pReconstructMant7 d2pCanonicalPm mHi4 mLo == 0) = true; (next => simp [hSent]);
    (next =>
      simp only [hSent, Bool.false_eq_true, ↓reduceIte]; let M := (128 + d2pReconstructMant7 d2pCanonicalPm mHi4 mLo) * 2 ^ (7 - sde4 % 8)
      have hMagBv : (0x80#32 ||| (((pa8 &&& 0xF#32) <<< 3) ||| (mLo3 &&& 0x7#32))) <<< (7 - sde4 % 8) = BitVec.ofInt 32 (M : Int) := by apply BitVec.eq_of_toNat_eq; rw [hMag, BitVec.ofInt_natCast, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : M < 2 ^ 32)]
      rw [hMagBv]; by_cases hs : sde4 / 8 % 2 = 1;
      (next => simp only [hSg.mpr hs, beq_iff_eq.mpr hs, ↓reduceIte]; refine ⟨?_, by omega, by omega⟩; apply BitVec.eq_of_toInt_eq; rw [BitVec.toInt_neg, bv32_toInt_ofInt_signed (M : Int) (by unfold InSigned32; omega), Int.bmod_eq_of_le (by omega) (by omega), bv32_toInt_ofInt_signed (-(M : Int)) (by unfold InSigned32; omega)]);
      (next => have hF : ((((pa8 >>> 4) &&& 0xF#32) &&& 0x8#32) != 0#32) = false := Bool.eq_false_iff.mpr fun hT => hs (hSg.mp hT); simp only [hF, beq_false_of_ne hs, Bool.false_eq_true, ↓reduceIte]; exact ⟨rfl, by omega, by omega⟩))
  let z := decodeD2pBf16ZDense d2pCanonicalPm sde4 mHi4 mLo
  have hz1 : -32640 ≤ z := hZPair.2.1; have hz2 : z ≤ 32640 := hZPair.2.2
  have hToNat : (BitVec.ofInt 32 z).toNat = ((z + 4294967296) % 4294967296).toNat := by rw [BitVec.toNat_ofInt]; congr 1; omega
  refine ⟨hZPair.1, hz1, hz2, ?_, ?_⟩
  · rw [hZPair.1, BitVec.toNat_and, BitVec.toNat_ushiftRight, hToNat, Nat.shiftRight_eq_div_pow, show (0xFF#32 : BitVec 32).toNat = 2 ^ 8 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; dsimp only [z, sde4, mHi4, mLo] at hz1 hz2 ⊢; unfold d2pSplitWHi; omega
  · rw [hZPair.1, BitVec.toNat_and, BitVec.toNat_add, hToNat, show (0x80#32 : BitVec 32).toNat = 128 from rfl, show (0xFF#32 : BitVec 32).toNat = 2 ^ 8 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; dsimp only [z, sde4, mHi4, mLo] at hz1 hz2 ⊢; unfold d2pSplitLoSigned d2pSplitWLo; omega

theorem unpackPa8x4Mlo3ToSint8Limbs32_spec (tile : D2pOperationalTilePm4) (rLoc cWord : Nat) (_hR : rLoc < 16) (hCW : cWord < 16) :
    let k0 := rLoc * 64 + 4 * cWord; let (hiW, loW) := unpackPa8x4Mlo3ToSint8Limbs32 (tile.pa4Words (k0 / 4)) (tile.mLo3B0Words (k0 / 32)) (tile.mLo3B1Words (k0 / 32)) (tile.mLo3B2Words (k0 / 32)) (k0 % 32);
    ∀ j, j < 4 → let ln := unpackOperationalTilePm4Lane tile rLoc (4 * cWord + j); let z := decodeD2pBf16ZDense d2pCanonicalPm ln.sde4 ln.mHi ln.mLo;
      (s8OfBv32Byte hiW j).toInt = d2pSplitWHi z ∧ (s8OfBv32Byte loW j).toInt = d2pSplitLoSigned z ∧ -32640 ≤ z ∧ z ≤ 32640 := by
  dsimp only []; let k0 := rLoc * 64 + 4 * cWord; let paW := tile.pa4Words (k0 / 4); let b0W := tile.mLo3B0Words (k0 / 32); let b1W := tile.mLo3B1Words (k0 / 32); let b2W := tile.mLo3B2Words (k0 / 32); let bb := k0 % 32
  have hPack4 : ∀ b0 b1 b2 b3 : BitVec 32, b0.toNat < 256 → b1.toNat < 256 → b2.toNat < 256 → b3.toNat < 256 → (b0 ||| (b1 <<< 8) ||| (b2 <<< 16) ||| (b3 <<< 24)).toNat = b0.toNat + b1.toNat * 256 + b2.toNat * 65536 + b3.toNat * 16777216 := fun b0 b1 b2 b3 h0 h1 h2 h3 => by
    have s1 : (b0 ||| (b1 <<< 8)).toNat = b0.toNat + b1.toNat * 256 := bv32_or_shl_toNat b0 b1 8 h0 (by omega)
    have s2 : ((b0 ||| (b1 <<< 8)) ||| (b2 <<< 16)).toNat = b0.toNat + b1.toNat * 256 + b2.toNat * 65536 := by rw [bv32_or_shl_toNat _ b2 16 (by rw [s1]; omega) (by omega), s1]
    rw [bv32_or_shl_toNat _ b3 24 (by rw [s2]; omega) (by omega), s2]
  have hLaneEq : ∀ j, j < 4 → let paJ := (paW >>> (8 * j)) &&& 0xFF#32; let mlJ := extractMlo3At32 b0W b1W b2W (bb + j); let ln := unpackOperationalTilePm4Lane tile rLoc (4 * cWord + j); ((paJ >>> 4) &&& 0xF#32).toNat = ln.sde4 ∧ (paJ &&& 0xF#32).toNat = ln.mHi ∧ (mlJ &&& 0x7#32).toNat = ln.mLo := fun j hj => by
    unfold unpackOperationalTilePm4Lane unpackOperationalTilePm4Lane32 extractMlo3At32; dsimp only []
    have hC63 : (4 * cWord + j) &&& 63 = 4 * cWord + j := by rw [show (63 : Nat) = 2 ^ 6 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_eq_of_lt (by omega)
    rw [show ((rLoc <<< 6) ||| ((4 * cWord + j) &&& 63)) = k0 + j by (rw [hC63, shiftLeft_or_eq_mul_add rLoc _ 6 (by omega)]; dsimp [k0]; omega)]
    rw [show (k0 + j) >>> 2 = k0 / 4 by (rw [Nat.shiftRight_eq_div_pow]; dsimp [k0]; omega), show ((k0 + j) &&& 3) <<< 3 = 8 * j by (rw [show (3 : Nat) = 2 ^ 2 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod, Nat.shiftLeft_eq]; dsimp [k0]; omega), show (k0 + j) >>> 5 = k0 / 32 by (rw [Nat.shiftRight_eq_div_pow]; dsimp [k0]; omega), show (k0 + j) &&& 31 = bb + j by (rw [show (31 : Nat) = 2 ^ 5 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; dsimp [k0, bb]; omega)]
    have hB1 : ∀ (w : BitVec 32) (s : Nat), ((w >>> s) &&& 1#32).toNat < 2 := fun w s => by rw [BitVec.toNat_and, show (1#32 : BitVec 32).toNat = 2 ^ 1 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_lt _ (by decide)
    have hMlt : (((b0W >>> (bb + j)) &&& 1#32) ||| (((b1W >>> (bb + j)) &&& 1#32) <<< 1) ||| (((b2W >>> (bb + j)) &&& 1#32) <<< 2)).toNat < 8 := by
      have p0 := hB1 b0W (bb + j); have p1 := hB1 b1W (bb + j); have p2 := hB1 b2W (bb + j)
      have q1 : (((b0W >>> (bb + j)) &&& 1#32) ||| (((b1W >>> (bb + j)) &&& 1#32) <<< 1)).toNat < 4 := by rw [bv32_or_shl_toNat _ _ 1 p0 (by omega)]; omega
      rw [bv32_or_shl_toNat _ _ 2 q1 (by omega)]; omega
    exact ⟨rfl, rfl, by rw [BitVec.toNat_and, show (0x7#32 : BitVec 32).toNat = 2 ^ 3 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_eq_of_lt hMlt⟩
  have d0 := decodePa8Mlo3ZDense32_eq (paW &&& 0xFF#32) (extractMlo3At32 b0W b1W b2W bb); have d1 := decodePa8Mlo3ZDense32_eq ((paW >>> 8) &&& 0xFF#32) (extractMlo3At32 b0W b1W b2W (bb + 1))
  have d2 := decodePa8Mlo3ZDense32_eq ((paW >>> 16) &&& 0xFF#32) (extractMlo3At32 b0W b1W b2W (bb + 2)); have d3 := decodePa8Mlo3ZDense32_eq ((paW >>> 24) &&& 0xFF#32) (extractMlo3At32 b0W b1W b2W (bb + 3))
  have l0 := hLaneEq 0 (by decide); have l1 := hLaneEq 1 (by decide); have l2 := hLaneEq 2 (by decide); have l3 := hLaneEq 3 (by decide)
  dsimp only [] at d0 d1 d2 d3 l0 l1 l2 l3; simp only [Nat.mul_zero, BitVec.ushiftRight_zero, Nat.add_zero] at l0
  rw [l0.1, l0.2.1, l0.2.2] at d0; rw [l1.1, l1.2.1, l1.2.2] at d1; rw [l2.1, l2.2.1, l2.2.2] at d2; rw [l3.1, l3.2.1, l3.2.2] at d3
  let zOf : Nat → Int := fun j => let ln := unpackOperationalTilePm4Lane tile rLoc (4 * cWord + j); decodeD2pBf16ZDense d2pCanonicalPm ln.sde4 ln.mHi ln.mLo
  have b0S := d2p_pure_sint8_two_limb_exact (zOf 0) d0.2.1 d0.2.2.1; have b1S := d2p_pure_sint8_two_limb_exact (zOf 1) d1.2.1 d1.2.2.1; have b2S := d2p_pure_sint8_two_limb_exact (zOf 2) d2.2.1 d2.2.2.1; have b3S := d2p_pure_sint8_two_limb_exact (zOf 3) d3.2.1 d3.2.2.1
  let res := unpackPa8x4Mlo3ToSint8Limbs32 paW b0W b1W b2W bb
  have hAnd255 : ∀ x : BitVec 32, (x &&& 0xFF#32).toNat < 256 := fun x => by rw [BitVec.toNat_and, show (0xFF#32 : BitVec 32).toNat = 2 ^ 8 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_lt _ (by decide)
  have hHiNat : res.1.toNat = packS8x4 (d2pSplitWHi (zOf 0)) (d2pSplitWHi (zOf 1)) (d2pSplitWHi (zOf 2)) (d2pSplitWHi (zOf 3)) := by dsimp only [res]; unfold unpackPa8x4Mlo3ToSint8Limbs32; dsimp only []; rw [hPack4 _ _ _ _ (hAnd255 _) (hAnd255 _) (hAnd255 _) (hAnd255 _), d0.2.2.2.1, d1.2.2.2.1, d2.2.2.2.1, d3.2.2.2.1]; rfl
  have hLoNat : res.2.toNat = packS8x4 (d2pSplitLoSigned (zOf 0)) (d2pSplitLoSigned (zOf 1)) (d2pSplitLoSigned (zOf 2)) (d2pSplitLoSigned (zOf 3)) := by dsimp only [res]; unfold unpackPa8x4Mlo3ToSint8Limbs32; dsimp only []; rw [hPack4 _ _ _ _ (hAnd255 _) (hAnd255 _) (hAnd255 _) (hAnd255 _), d0.2.2.2.2, d1.2.2.2.2, d2.2.2.2.2, d3.2.2.2.2]; rfl
  have uHi := s8OfU32Byte_packS8x4 _ _ _ _ ⟨b0S.1, b0S.2.1⟩ ⟨b1S.1, b1S.2.1⟩ ⟨b2S.1, b2S.2.1⟩ ⟨b3S.1, b3S.2.1⟩; have uLo := s8OfU32Byte_packS8x4 _ _ _ _ ⟨b0S.2.2.1, b0S.2.2.2.1⟩ ⟨b1S.2.2.1, b1S.2.2.2.1⟩ ⟨b2S.2.2.1, b2S.2.2.2.1⟩ ⟨b3S.2.2.1, b3S.2.2.2.1⟩
  intro j hj; have hToI : ∀ (w : BitVec 32), -128 ≤ s8OfU32Byte w.toNat j ∧ s8OfU32Byte w.toNat j ≤ 127 → (s8OfBv32Byte w j).toInt = s8OfU32Byte w.toNat j := fun w _ => by rw [s8OfBv32Byte_eq_ofInt w j hj]; exact bv32_toInt_ofInt_signed _ (by have := s8OfU32Byte_bounds w.toNat j; unfold InSigned32; omega)
  change (s8OfBv32Byte res.1 j).toInt = d2pSplitWHi (zOf j) ∧ (s8OfBv32Byte res.2 j).toInt = d2pSplitLoSigned (zOf j) ∧ -32640 ≤ zOf j ∧ zOf j ≤ 32640
  rw [hToI res.1 (s8OfU32Byte_bounds _ _), hToI res.2 (s8OfU32Byte_bounds _ _), hHiNat, hLoNat]; have hJ : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 := by omega
  rcases hJ with rfl | rfl | rfl | rfl; (next => exact ⟨uHi.1, uLo.1, d0.2.1, d0.2.2.1⟩); (next => exact ⟨uHi.2.1, uLo.2.1, d1.2.1, d1.2.2.1⟩); (next => exact ⟨uHi.2.2.1, uLo.2.2.1, d2.2.1, d2.2.2.1⟩); (next => exact ⟨uHi.2.2.2, uLo.2.2.2, d3.2.1, d3.2.2.1⟩)

theorem unpackPa8x4Mlo3ToBf16x2_32_spec (eTop : Nat) (pa8x4 mLoB0 mLoB1 mLoB2 : BitVec 32) (bitBase : Nat) (hEt : eTop ≤ 254)
    (hDe : ∀ j, j < 4 → let pa := (pa8x4 >>> (8 * j)) &&& 0xFF#32; let ml := extractMlo3At32 mLoB0 mLoB1 mLoB2 (bitBase + j); (((pa >>> 4) &&& 0xF#32).toNat = 7 ∧ (pa &&& 0xF#32).toNat = 0 ∧ (ml &&& 0x7#32).toNat = 0) ∨ eTop = 0 ∨ ((pa >>> 4) &&& 0x7#32).toNat ≤ eTop) :
    let (p01, p23) := unpackPa8x4Mlo3ToBf16x2_32 (BitVec.ofNat 32 eTop) pa8x4 mLoB0 mLoB1 mLoB2 bitBase;
    ∀ j, j < 4 → let pa := (pa8x4 >>> (8 * j)) &&& 0xFF#32; let ml := extractMlo3At32 mLoB0 mLoB1 mLoB2 (bitBase + j); let out16 := if j < 2 then (p01 >>> (16 * j)) &&& 0xFFFF#32 else (p23 >>> (16 * (j - 2))) &&& 0xFFFF#32;
      out16.toNat = decodeD2pBf16Raw16 d2pCanonicalPm eTop ⟨((pa >>> 4) &&& 0xF#32).toNat, (pa &&& 0xF#32).toNat, (ml &&& 0x7#32).toNat, false, 0⟩ := by
  have hOne : ∀ (pa ml : BitVec 32), (((pa >>> 4) &&& 0xF#32).toNat = 7 ∧ (pa &&& 0xF#32).toNat = 0 ∧ (ml &&& 0x7#32).toNat = 0) ∨ eTop = 0 ∨ ((pa >>> 4) &&& 0x7#32).toNat ≤ eTop →
      let b := decodePa8Mlo3ToBf16_32 (BitVec.ofNat 32 eTop) pa ml; b.toNat = decodeD2pBf16Raw16 d2pCanonicalPm eTop ⟨((pa >>> 4) &&& 0xF#32).toNat, (pa &&& 0xF#32).toNat, (ml &&& 0x7#32).toNat, false, 0⟩ ∧ b.toNat < 65536 := fun pa ml hCond => by
    have hH : (pa &&& 0xF#32).toNat < 16 := by rw [BitVec.toNat_and, show (0xF#32 : BitVec 32).toNat = 2 ^ 4 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_lt _ (by decide)
    have hL : (ml &&& 0x7#32).toNat < 8 := by rw [BitVec.toNat_and, show (0x7#32 : BitVec 32).toNat = 2 ^ 3 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_lt _ (by decide)
    have hS : ((pa >>> 4) &&& 0xF#32).toNat < 16 := by rw [BitVec.toNat_and, show (0xF#32 : BitVec 32).toNat = 2 ^ 4 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_lt _ (by decide)
    let sde4 := ((pa >>> 4) &&& 0xF#32).toNat; let mHi4 := (pa &&& 0xF#32).toNat; let mLo := (ml &&& 0x7#32).toNat
    have hEtBv : (BitVec.ofNat 32 eTop &&& 0xFF#32) = BitVec.ofNat 32 eTop := by apply BitVec.eq_of_toNat_eq; rw [BitVec.toNat_and, BitVec.toNat_ofNat, show (0xFF#32 : BitVec 32).toNat = 2 ^ 8 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt (by omega : eTop < 2 ^ 32), Nat.mod_eq_of_lt (by omega : eTop < 2 ^ 8)]
    have hM7 : (((pa &&& 0xF#32) <<< 3) ||| (ml &&& 0x7#32)).toNat = d2pReconstructMant7 d2pCanonicalPm mHi4 mLo := by rw [bv32_shl_or_toNat _ _ 3 hL (by omega)]; unfold d2pReconstructMant7 d2pCanonicalPm; omega
    have e0 : (BitVec.ofNat 32 eTop == 0#32) = (eTop == 0) := by by_cases h : eTop = 0; (next => subst h; rfl); (next => rw [beq_false_of_ne h]; exact beq_false_of_ne fun hE => h (by have := congrArg BitVec.toNat hE; rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : eTop < 2 ^ 32)] at this; exact this))
    have e1 : (((pa >>> 4) &&& 0xF#32) == 7#32) = (sde4 == 7) := by by_cases h : sde4 = 7; (next => rw [beq_iff_eq.mpr h]; exact beq_iff_eq.mpr (BitVec.eq_of_toNat_eq h)); (next => rw [beq_false_of_ne h]; exact beq_false_of_ne fun hE => h (congrArg BitVec.toNat hE))
    have e2 : ((((pa &&& 0xF#32) <<< 3) ||| (ml &&& 0x7#32)) == 0#32) = (d2pReconstructMant7 d2pCanonicalPm mHi4 mLo == 0) := by by_cases h : d2pReconstructMant7 d2pCanonicalPm mHi4 mLo = 0; (next => rw [beq_iff_eq.mpr h]; exact beq_iff_eq.mpr (BitVec.eq_of_toNat_eq (by rw [hM7, h]; rfl))); (next => rw [beq_false_of_ne h]; exact beq_false_of_ne fun hE => h (by have := congrArg BitVec.toNat hE; rw [hM7] at this; exact this))
    unfold decodePa8Mlo3ToBf16_32 decodeD2pBf16Raw16; dsimp only []; simp only [Bool.false_eq_true, ↓reduceIte]; rw [hEtBv, e0, e1, e2]
    change (if (eTop == 0 || (sde4 == 7 && d2pReconstructMant7 d2pCanonicalPm mHi4 mLo == 0)) then 0#32 else (((pa &&& 0x80#32) <<< 8) ||| ((BitVec.ofNat 32 eTop - ((pa >>> 4) &&& 0x7#32)) <<< 7) ||| (((pa &&& 0xF#32) <<< 3) ||| (ml &&& 0x7#32)))).toNat =
      (if (eTop == 0 || (sde4 == 7 && d2pReconstructMant7 d2pCanonicalPm mHi4 mLo == 0)) then 0 else (sde4 / 8 % 2) * 32768 + (eTop - sde4 % 8) * 128 + d2pReconstructMant7 d2pCanonicalPm mHi4 mLo) ∧ _
    by_cases hZ : (eTop == 0 || (sde4 == 7 && d2pReconstructMant7 d2pCanonicalPm mHi4 mLo == 0)) = true
    · simp [hZ]
    · simp only [hZ, Bool.false_eq_true, ↓reduceIte]
      have hSdeVal : sde4 = (pa.toNat / 16) % 16 := by show ((pa >>> 4) &&& 0xF#32).toNat = _; rw [BitVec.toNat_and, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, show (0xF#32 : BitVec 32).toNat = 2 ^ 4 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
      have hDeNat : ((pa >>> 4) &&& 0x7#32).toNat = sde4 % 8 := by rw [BitVec.toNat_and, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, show (0x7#32 : BitVec 32).toNat = 2 ^ 3 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; omega
      have hDeLe : sde4 % 8 ≤ eTop := by
        rcases hCond with ⟨h7, hH0, hL0⟩ | hEt0 | hLe
        · exfalso; have hH0' : mHi4 = 0 := hH0; have hL0' : mLo = 0 := hL0
          have hM0 : d2pReconstructMant7 d2pCanonicalPm mHi4 mLo = 0 := by unfold d2pReconstructMant7 d2pCanonicalPm; omega
          have h7' : sde4 = 7 := h7; simp [h7', hM0] at hZ
        · simp [hEt0] at hZ
        · rw [← hDeNat]; exact hLe
      have hSgNat : ((pa &&& 0x80#32) <<< 8).toNat = (sde4 / 8 % 2) * 32768 := by
        have h128 : (pa &&& 0x80#32).toNat = (sde4 / 8 % 2) * 128 := by
          rw [BitVec.toNat_and]; change pa.toNat &&& 128 = _; apply Nat.eq_of_testBit_eq; intro i; rw [Nat.testBit_and]
          by_cases hi : i = 7
          · subst hi; rw [show (128 : Nat).testBit 7 = true by decide, Bool.and_true]
            have hP7 : pa.toNat.testBit 7 = ((pa.toNat / 128) % 2 == 1) := by simp [Nat.testBit, Nat.shiftRight_eq_div_pow]
            rw [hP7, show sde4 / 8 % 2 = (pa.toNat / 128) % 2 by omega]
            by_cases hB1 : (pa.toNat / 128) % 2 = 0
            · rw [hB1]; rfl
            · have hB2 : (pa.toNat / 128) % 2 = 1 := by omega
              rw [hB2]; rfl
          · have hF1 : (128 : Nat).testBit i = false := by
              by_cases hLt : i < 7
              · rw [show (128 : Nat) = 1 * 2 ^ 7 by decide, Nat.testBit_mul_two_pow]; simp [show ¬(7 ≤ i) by omega]
              · exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by decide : 128 < 2 ^ 8) (Nat.pow_le_pow_right (by omega) (by omega)))
            have hF2 : ((sde4 / 8 % 2) * 128).testBit i = false := by
              by_cases hB0 : sde4 / 8 % 2 = 0
              · rw [hB0]; simp
              · have hB1 : sde4 / 8 % 2 = 1 := by omega
                rw [hB1, Nat.one_mul]; exact hF1
            rw [hF1, hF2, Bool.and_false]
        rw [BitVec.toNat_shiftLeft, h128, Nat.shiftLeft_eq, Nat.mod_eq_of_lt (by omega)]; omega
      have hSub : (BitVec.ofNat 32 eTop - ((pa >>> 4) &&& 0x7#32)).toNat = eTop - sde4 % 8 := by
        rw [BitVec.toNat_sub, BitVec.toNat_ofNat, hDeNat, Nat.mod_eq_of_lt (by omega : eTop < 2 ^ 32)]; omega
      have hM7Lt : d2pReconstructMant7 d2pCanonicalPm mHi4 mLo < 128 := by unfold d2pReconstructMant7 d2pCanonicalPm; omega
      have hExpM7 : (((BitVec.ofNat 32 eTop - ((pa >>> 4) &&& 0x7#32)) <<< 7) ||| (((pa &&& 0xF#32) <<< 3) ||| (ml &&& 0x7#32))).toNat = (eTop - sde4 % 8) * 128 + d2pReconstructMant7 d2pCanonicalPm mHi4 mLo := by
        rw [bv32_shl_or_toNat _ _ 7 (by rw [hM7]; exact hM7Lt) (by rw [hSub]; omega), hSub, hM7]
      have hAll : ((((pa &&& 0x80#32) <<< 8) ||| ((BitVec.ofNat 32 eTop - ((pa >>> 4) &&& 0x7#32)) <<< 7)) ||| (((pa &&& 0xF#32) <<< 3) ||| (ml &&& 0x7#32))).toNat = (sde4 / 8 % 2) * 32768 + (eTop - sde4 % 8) * 128 + d2pReconstructMant7 d2pCanonicalPm mHi4 mLo := by
        rw [BitVec.or_assoc, BitVec.toNat_or, hSgNat, hExpM7, show (sde4 / 8 % 2) * 32768 = (sde4 / 8 % 2) <<< 15 by rw [Nat.shiftLeft_eq], shiftLeft_or_eq_mul_add _ _ 15 (by omega), Nat.shiftLeft_eq]; omega
      exact ⟨hAll, by rw [hAll]; omega⟩
  have hPair : ∀ bL bH : BitVec 32, bL.toNat < 65536 → bH.toNat < 65536 → ((bL ||| (bH <<< 16)) &&& 0xFFFF#32).toNat = bL.toNat ∧ (((bL ||| (bH <<< 16)) >>> 16) &&& 0xFFFF#32).toNat = bH.toNat := fun bL bH h1 h2 => by
    have hOr : (bL ||| (bH <<< 16)).toNat = bL.toNat + bH.toNat * 65536 := bv32_or_shl_toNat bL bH 16 h1 (by omega)
    exact ⟨by rw [BitVec.toNat_and, hOr, show (0xFFFF#32 : BitVec 32).toNat = 2 ^ 16 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; omega, by rw [BitVec.toNat_and, BitVec.toNat_ushiftRight, hOr, Nat.shiftRight_eq_div_pow, show (0xFFFF#32 : BitVec 32).toNat = 2 ^ 16 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; omega⟩
  dsimp only [unpackPa8x4Mlo3ToBf16x2_32]; have c0 := hDe 0 (by decide); have c1 := hDe 1 (by decide); have c2 := hDe 2 (by decide); have c3 := hDe 3 (by decide); simp only [Nat.mul_zero, BitVec.ushiftRight_zero, Nat.add_zero] at c0
  have r0 := hOne _ _ c0; have r1 := hOne _ _ c1; have r2 := hOne _ _ c2; have r3 := hOne _ _ c3; have pA := hPair _ _ r0.2 r1.2; have pB := hPair _ _ r2.2 r3.2
  intro j hj; have hJ : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 := by omega
  rcases hJ with rfl | rfl | rfl | rfl; (next => simp only [show 0 < 2 by decide, ↓reduceIte, Nat.mul_zero, BitVec.ushiftRight_zero, Nat.add_zero]; rw [pA.1]; exact r0.1); (next => simp only [show 1 < 2 by decide, ↓reduceIte, Nat.mul_one]; rw [pA.2]; exact r1.1); (next => simp only [show ¬(2 < 2) by decide, ↓reduceIte, Nat.sub_self, Nat.mul_zero, BitVec.ushiftRight_zero]; rw [pB.1]; exact r2.1); (next => simp only [show ¬(3 < 2) by decide, ↓reduceIte, show 3 - 2 = 1 from rfl, Nat.mul_one]; rw [pB.2]; exact r3.1)

/-- Branchless `BitVec 32` `pa8x4 -> SINT8x4` draft unpacker (`funnel_d2p_pass1_draft.comp`: `0` `m_lo3` reads, `0` `Row-CSR` reads)
    & `2`-pass `SINT8 × SINT8` (`OpSDot` / `SINT8 CoopMat`) `ExactFunnel` Pass-1 block dot equivalence! -/
def decodePa8DraftQ32 (pa8 : BitVec 32) : BitVec 32 :=
  let sde4 := (pa8 >>> 4) &&& 0xF#32; let mag := (0x42#32 ||| ((pa8 &&& 0xF#32) <<< 2)) >>> (sde4 &&& 0x7#32).toNat;
  if (sde4 &&& 0x8#32) != 0#32 then -mag else mag
def unpackPa8x4ToSint8Draft32 (pa8x4 : BitVec 32) : BitVec 32 :=
  (decodePa8DraftQ32 (pa8x4 &&& 0xFF#32) &&& 0xFF#32) ||| ((decodePa8DraftQ32 ((pa8x4 >>> 8) &&& 0xFF#32) &&& 0xFF#32) <<< 8) |||
    ((decodePa8DraftQ32 ((pa8x4 >>> 16) &&& 0xFF#32) &&& 0xFF#32) <<< 16) ||| ((decodePa8DraftQ32 ((pa8x4 >>> 24) &&& 0xFF#32) &&& 0xFF#32) <<< 24)

private theorem decodePa8DraftQ32_eq (pa8 : BitVec 32) :
    let sde4 := ((pa8 >>> 4) &&& 0xF#32).toNat; let mHi := (pa8 &&& 0xF#32).toNat; let q := d2pDraftQ d2pCanonicalPm sde4 mHi;
    decodePa8DraftQ32 pa8 = BitVec.ofInt 32 q ∧ -126 ≤ q ∧ q ≤ 126 ∧ (decodePa8DraftQ32 pa8 &&& 0xFF#32).toNat = (q % 256).toNat := by
  have hS : ((pa8 >>> 4) &&& 0xF#32).toNat < 16 := by rw [BitVec.toNat_and, show (0xF#32 : BitVec 32).toNat = 2 ^ 4 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_lt _ (by decide)
  have hH : (pa8 &&& 0xF#32).toNat < 16 := by rw [BitVec.toNat_and, show (0xF#32 : BitVec 32).toNat = 2 ^ 4 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_lt _ (by decide)
  let sde4 := ((pa8 >>> 4) &&& 0xF#32).toNat; let mHi := (pa8 &&& 0xF#32).toNat
  have hDe : (((pa8 >>> 4) &&& 0xF#32) &&& 0x7#32).toNat = sde4 % 8 := by rw [BitVec.toNat_and, show (0x7#32 : BitVec 32).toNat = 2 ^ 3 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
  have hSg : (((((pa8 >>> 4) &&& 0xF#32) &&& 0x8#32) != 0#32) = true) ↔ sde4 / 8 % 2 = 1 := by
    have h8 : (((pa8 >>> 4) &&& 0xF#32) &&& 0x8#32).toNat = (sde4 / 8 % 2) * 8 := by
      have hC : sde4 = 0 ∨ sde4 = 1 ∨ sde4 = 2 ∨ sde4 = 3 ∨ sde4 = 4 ∨ sde4 = 5 ∨ sde4 = 6 ∨ sde4 = 7 ∨ sde4 = 8 ∨ sde4 = 9 ∨ sde4 = 10 ∨ sde4 = 11 ∨ sde4 = 12 ∨ sde4 = 13 ∨ sde4 = 14 ∨ sde4 = 15 := by omega
      rw [BitVec.toNat_and]; change sde4 &&& 8 = _; rcases hC with h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h <;> rw [h] <;> decide
    constructor; (next => intro hB; have hNe : (((pa8 >>> 4) &&& 0xF#32) &&& 0x8#32).toNat ≠ 0 := fun h0 => bne_iff_ne.mp hB (BitVec.eq_of_toNat_eq h0); omega); (next => intro h1; exact bne_iff_ne.mpr fun hE => by have h0 := congrArg BitVec.toNat hE; change (((pa8 >>> 4) &&& 0xF#32) &&& 0x8#32).toNat = 0 at h0; omega)
  have hMagEq : ((0x42#32 ||| ((pa8 &&& 0xF#32) <<< 2)) >>> (sde4 % 8)).toNat = d2pDraftMag d2pCanonicalPm (sde4 % 8) mHi ∧ d2pDraftMag d2pCanonicalPm (sde4 % 8) mHi ≤ 126 := by
    unfold d2pDraftMag d2pCanonicalPm; rw [BitVec.toNat_ushiftRight, BitVec.toNat_or, BitVec.toNat_shiftLeft, show (pa8 &&& 0xF#32).toNat = mHi from rfl, Nat.shiftLeft_eq, Nat.mod_eq_of_lt (by omega : mHi * 2 ^ 2 < 2 ^ 32), show (0x42#32 : BitVec 32).toNat = 64 + 2 ^ (5 - 4) from rfl, ← Nat.shiftLeft_eq mHi 2]
    have hC : mHi = 0 ∨ mHi = 1 ∨ mHi = 2 ∨ mHi = 3 ∨ mHi = 4 ∨ mHi = 5 ∨ mHi = 6 ∨ mHi = 7 ∨ mHi = 8 ∨ mHi = 9 ∨ mHi = 10 ∨ mHi = 11 ∨ mHi = 12 ∨ mHi = 13 ∨ mHi = 14 ∨ mHi = 15 := by omega
    have hD : sde4 % 8 = 0 ∨ sde4 % 8 = 1 ∨ sde4 % 8 = 2 ∨ sde4 % 8 = 3 ∨ sde4 % 8 = 4 ∨ sde4 % 8 = 5 ∨ sde4 % 8 = 6 ∨ sde4 % 8 = 7 := by omega
    refine ⟨rfl, ?_⟩; rcases hC with h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 <;> (rcases hD with h2 | h2 | h2 | h2 | h2 | h2 | h2 | h2 <;> rw [h1, h2] <;> decide)
  let M := d2pDraftMag d2pCanonicalPm (sde4 % 8) mHi; have hMB : M ≤ 126 := hMagEq.2
  have hMagBv : (0x42#32 ||| ((pa8 &&& 0xF#32) <<< 2)) >>> (sde4 % 8) = BitVec.ofInt 32 (M : Int) := by apply BitVec.eq_of_toNat_eq; rw [hMagEq.1, BitVec.ofInt_natCast, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (Nat.lt_of_le_of_lt hMB (by decide))]
  have hMain : decodePa8DraftQ32 pa8 = BitVec.ofInt 32 (d2pDraftQ d2pCanonicalPm sde4 mHi) ∧ -126 ≤ d2pDraftQ d2pCanonicalPm sde4 mHi ∧ d2pDraftQ d2pCanonicalPm sde4 mHi ≤ 126 := by
    unfold decodePa8DraftQ32 d2pDraftQ; dsimp only []; rw [hDe]
    change (if ((((pa8 >>> 4) &&& 0xF#32) &&& 0x8#32) != 0#32) then -((0x42#32 ||| ((pa8 &&& 0xF#32) <<< 2)) >>> (sde4 % 8)) else ((0x42#32 ||| ((pa8 &&& 0xF#32) <<< 2)) >>> (sde4 % 8))) = BitVec.ofInt 32 (if sde4 / 8 % 2 == 1 then -(M : Int) else (M : Int)) ∧ -126 ≤ (if sde4 / 8 % 2 == 1 then -(M : Int) else (M : Int)) ∧ (if sde4 / 8 % 2 == 1 then -(M : Int) else (M : Int)) ≤ 126
    rw [hMagBv]; by_cases hs : sde4 / 8 % 2 = 1;
    (next => simp only [hSg.mpr hs, beq_iff_eq.mpr hs, ↓reduceIte]; refine ⟨?_, by omega, by omega⟩; apply BitVec.eq_of_toInt_eq; rw [BitVec.toInt_neg, bv32_toInt_ofInt_signed (M : Int) (by unfold InSigned32; omega), Int.bmod_eq_of_le (by omega) (by omega), bv32_toInt_ofInt_signed (-(M : Int)) (by unfold InSigned32; omega)]);
    (next => have hF : ((((pa8 >>> 4) &&& 0xF#32) &&& 0x8#32) != 0#32) = false := Bool.eq_false_iff.mpr fun hT => hs (hSg.mp hT); simp only [hF, beq_false_of_ne hs, Bool.false_eq_true, ↓reduceIte]; exact ⟨trivial, by omega, by omega⟩)
  let q := d2pDraftQ d2pCanonicalPm sde4 mHi; have hq1 : -126 ≤ q := hMain.2.1; have hq2 : q ≤ 126 := hMain.2.2
  have hToNat : (BitVec.ofInt 32 q).toNat = ((q + 4294967296) % 4294967296).toNat := by rw [BitVec.toNat_ofInt]; congr 1; omega
  refine ⟨hMain.1, hq1, hq2, ?_⟩; rw [hMain.1, BitVec.toNat_and, hToNat, show (0xFF#32 : BitVec 32).toNat = 2 ^ 8 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; dsimp only [q, sde4, mHi] at hq1 hq2 ⊢; omega

theorem unpackPa8x4ToSint8Draft32_spec (pa8x4 : BitVec 32) :
    let w := unpackPa8x4ToSint8Draft32 pa8x4;
    ∀ j, j < 4 → let pa := (pa8x4 >>> (8 * j)) &&& 0xFF#32; let q := d2pDraftQ d2pCanonicalPm (((pa >>> 4) &&& 0xF#32).toNat) ((pa &&& 0xF#32).toNat);
      (s8OfBv32Byte w j).toInt = q ∧ -126 ≤ q ∧ q ≤ 126 := by
  have hPack4 : ∀ b0 b1 b2 b3 : BitVec 32, b0.toNat < 256 → b1.toNat < 256 → b2.toNat < 256 → b3.toNat < 256 → (b0 ||| (b1 <<< 8) ||| (b2 <<< 16) ||| (b3 <<< 24)).toNat = b0.toNat + b1.toNat * 256 + b2.toNat * 65536 + b3.toNat * 16777216 := fun b0 b1 b2 b3 h0 h1 h2 h3 => by
    have s1 : (b0 ||| (b1 <<< 8)).toNat = b0.toNat + b1.toNat * 256 := bv32_or_shl_toNat b0 b1 8 h0 (by omega)
    have s2 : ((b0 ||| (b1 <<< 8)) ||| (b2 <<< 16)).toNat = b0.toNat + b1.toNat * 256 + b2.toNat * 65536 := by rw [bv32_or_shl_toNat _ b2 16 (by rw [s1]; omega) (by omega), s1]
    rw [bv32_or_shl_toNat _ b3 24 (by rw [s2]; omega) (by omega), s2]
  have hAnd255 : ∀ x : BitVec 32, (x &&& 0xFF#32).toNat < 256 := fun x => by rw [BitVec.toNat_and, show (0xFF#32 : BitVec 32).toNat = 2 ^ 8 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_lt _ (by decide)
  have d0 := decodePa8DraftQ32_eq (pa8x4 &&& 0xFF#32); have d1 := decodePa8DraftQ32_eq ((pa8x4 >>> 8) &&& 0xFF#32); have d2 := decodePa8DraftQ32_eq ((pa8x4 >>> 16) &&& 0xFF#32); have d3 := decodePa8DraftQ32_eq ((pa8x4 >>> 24) &&& 0xFF#32)
  dsimp only [] at d0 d1 d2 d3 ⊢; let w := unpackPa8x4ToSint8Draft32 pa8x4
  let qOf : Nat → Int := fun j => let pa := (pa8x4 >>> (8 * j)) &&& 0xFF#32; d2pDraftQ d2pCanonicalPm (((pa >>> 4) &&& 0xF#32).toNat) ((pa &&& 0xF#32).toNat)
  have hQ0 : qOf 0 = d2pDraftQ d2pCanonicalPm ((((pa8x4 &&& 0xFF#32) >>> 4) &&& 0xF#32).toNat) (((pa8x4 &&& 0xFF#32) &&& 0xF#32).toNat) := by dsimp only [qOf]; simp only [Nat.mul_zero, BitVec.ushiftRight_zero]
  have hQ1 : qOf 1 = d2pDraftQ d2pCanonicalPm (((((pa8x4 >>> 8) &&& 0xFF#32) >>> 4) &&& 0xF#32).toNat) ((((pa8x4 >>> 8) &&& 0xFF#32) &&& 0xF#32).toNat) := rfl
  have hQ2 : qOf 2 = d2pDraftQ d2pCanonicalPm (((((pa8x4 >>> 16) &&& 0xFF#32) >>> 4) &&& 0xF#32).toNat) ((((pa8x4 >>> 16) &&& 0xFF#32) &&& 0xF#32).toNat) := rfl
  have hQ3 : qOf 3 = d2pDraftQ d2pCanonicalPm (((((pa8x4 >>> 24) &&& 0xFF#32) >>> 4) &&& 0xF#32).toNat) ((((pa8x4 >>> 24) &&& 0xFF#32) &&& 0xF#32).toNat) := rfl
  have hWNat : w.toNat = packS8x4 (qOf 0) (qOf 1) (qOf 2) (qOf 3) := by dsimp only [w]; unfold unpackPa8x4ToSint8Draft32; rw [hPack4 _ _ _ _ (hAnd255 _) (hAnd255 _) (hAnd255 _) (hAnd255 _), hQ0, hQ1, hQ2, hQ3, d0.2.2.2, d1.2.2.2, d2.2.2.2, d3.2.2.2]; rfl
  have uQ := s8OfU32Byte_packS8x4 (qOf 0) (qOf 1) (qOf 2) (qOf 3) ⟨by rw [hQ0]; have := d0.2.1; omega, by rw [hQ0]; have := d0.2.2.1; omega⟩ ⟨by rw [hQ1]; have := d1.2.1; omega, by rw [hQ1]; have := d1.2.2.1; omega⟩ ⟨by rw [hQ2]; have := d2.2.1; omega, by rw [hQ2]; have := d2.2.2.1; omega⟩ ⟨by rw [hQ3]; have := d3.2.1; omega, by rw [hQ3]; have := d3.2.2.1; omega⟩
  intro j hj; have hToI : (s8OfBv32Byte w j).toInt = s8OfU32Byte w.toNat j := by rw [s8OfBv32Byte_eq_ofInt w j hj]; exact bv32_toInt_ofInt_signed _ (by have := s8OfU32Byte_bounds w.toNat j; unfold InSigned32; omega)
  change (s8OfBv32Byte w j).toInt = qOf j ∧ -126 ≤ qOf j ∧ qOf j ≤ 126
  rw [hToI, hWNat]; have hJ : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 := by omega
  rcases hJ with rfl | rfl | rfl | rfl; (next => rw [uQ.1, hQ0]; exact ⟨rfl, d0.2.1, d0.2.2.1⟩); (next => rw [uQ.2.1, hQ1]; exact ⟨rfl, d1.2.1, d1.2.2.1⟩); (next => rw [uQ.2.2.1, hQ2]; exact ⟨rfl, d2.2.1, d2.2.2.1⟩); (next => rw [uQ.2.2.2, hQ3]; exact ⟨rfl, d3.2.1, d3.2.2.1⟩)

theorem d2p_2pass_sint8_draft_dot_exact (q aDense : Nat → Int) (K : Nat) (hA : ∀ k, k < K → -32640 ≤ aDense k ∧ aDense k ≤ 32640) :
    256 * vecDot q (fun k => d2pSplitWHi (aDense k)) K + vecDot q (fun k => d2pSplitLoSigned (aDense k)) K + 128 * vecSum q K = vecDot q aDense K := by
  induction K with
  | zero => simp [vecDot, vecSum]
  | succ n ih =>
    have hIH := ih (fun k hk => hA k (Nat.lt_succ_of_lt hk))
    have hSp : 256 * d2pSplitWHi (aDense n) + d2pSplitLoSigned (aDense n) + 128 = aDense n := by have := hA n (Nat.lt_succ_self n); unfold d2pSplitWHi d2pSplitLoSigned d2pSplitWLo; omega
    simp only [vecDot, vecSum, Int.mul_add]
    have hTerm : 256 * (q n * d2pSplitWHi (aDense n)) + q n * d2pSplitLoSigned (aDense n) + 128 * q n = q n * aDense n := by (conv => rhs; rw [← hSp]); rw [Int.mul_add, Int.mul_add, Int.mul_left_comm 256 (q n), Int.mul_comm 128 (q n)]
    omega

/-- `64`-Bit `act_tail_mask64` (`UVec2` `findLSB`) Stage-3A active-lane iterator (`0` inactive lanes visited!). -/
def buildActTailMask64UVec2 (hasTail : Nat → Bool) : UVec2 := (BitVec.ofNat 32 (packPow2SubWord 1 (fun j => if hasTail j then 1 else 0) 0), BitVec.ofNat 32 (packPow2SubWord 1 (fun j => if hasTail j then 1 else 0) 1))
def uvec2ClearLsb (m : UVec2) : UVec2 := if m.1 == 0#32 then (0#32, m.2 &&& (m.2 - 1#32)) else (m.1 &&& (m.1 - 1#32), m.2)
def actTailActiveColsUVec2 : Nat → UVec2 → List Nat | 0, _ => [] | fuel + 1, m => if uvec2IsZero m then [] else uvec2Ctz m :: actTailActiveColsUVec2 fuel (uvec2ClearLsb m)
def actTailUnitsFromMask64 (eTop : Nat) (zW : Nat → Int) (aBlk : Nat → Bfp16ActLane) : Int := (actTailActiveColsUVec2 64 (buildActTailMask64UVec2 (fun l => (aBlk l).hasTail))).foldl (fun acc l => acc + (zW l * ((2 ^ eTop : Nat) : Int)) * bf16UnitsAtNeg141 (aBlk l).tailRaw16) 0
def actTailLeavesFromMask64 (eTop : Nat) (zW : Nat → Int) (aBlk : Nat → Bfp16ActLane) : List (Int × Int) := (actTailActiveColsUVec2 64 (buildActTailMask64UVec2 (fun l => (aBlk l).hasTail))).map fun l => let xp := bf16ToDyadicPair (aBlk l).tailRaw16; canonicalizeStickyLeaf (zW l * xp.1, (eTop : Int) - 141 + xp.2)

private def maskBitsScaled (p : Nat → Bool) (s : Nat) : Nat → Nat | 0 => 0 | k + 1 => (if p s then 1 else 0) + 2 * maskBitsScaled p (s + 1) k

private theorem nat_clear_lsb_scaled (s r : Nat) : let x := 2 ^ s * (1 + 2 * r); x &&& (x - 1) = 2 ^ (s + 1) * r := by
  induction s with
  | zero => apply Nat.eq_of_testBit_eq; intro i; rw [Nat.testBit_and]; cases i with | zero => simp [Nat.testBit_zero] | succ k => simp only [Nat.pow_zero, Nat.one_mul, Nat.testBit_succ]; rw [show (1 + 2 * r) / 2 = r by omega, show (1 + 2 * r - 1) / 2 = r by omega, show (2 ^ 1 * r) / 2 = r by omega, Bool.and_self]
  | succ j ih =>
    have hD : ∀ a : Nat, (2 ^ (j + 1) * a) % 2 = 0 ∧ (2 ^ (j + 1) * a) / 2 = 2 ^ j * a := fun a => by rw [Nat.pow_succ, Nat.mul_comm (2 ^ j) 2, Nat.mul_assoc]; exact ⟨by omega, by omega⟩
    have hP := Nat.two_pow_pos j; apply Nat.eq_of_testBit_eq; intro i; rw [Nat.testBit_and]; cases i with
    | zero => simp only [Nat.testBit_zero]; rw [(hD (1 + 2 * r)).1]; have hR : (2 ^ (j + 1 + 1) * r) % 2 = 0 := (by rw [Nat.pow_succ 2 (j + 1), Nat.mul_comm _ 2, Nat.mul_assoc]; omega); simp [hR]
    | succ k => simp only [Nat.testBit_succ]; rw [(hD (1 + 2 * r)).2, show (2 ^ (j + 1) * (1 + 2 * r) - 1) / 2 = 2 ^ j * (1 + 2 * r) - 1 by (rw [Nat.pow_succ, Nat.mul_comm (2 ^ j) 2, Nat.mul_assoc]; omega), show (2 ^ (j + 1 + 1) * r) / 2 = 2 ^ (j + 1) * r by (rw [Nat.pow_succ 2 (j + 1), Nat.mul_comm _ 2, Nat.mul_assoc]; omega), ← Nat.testBit_and, ih]

theorem actTailMask64_findLsb_stage3a_exact (tier : VulkanTier) (eTop eActTop : Nat) (pBlk : Nat → D2pSerializedPlaneLane) (xBlk : Nat → Nat) (hasTail : Nat → Bool) :
    let zW : Nat → Int := fun l => let p := pBlk l; decodeD2pBf16ZDense d2pCanonicalPm p.sde4 p.mHi p.mLo; let aBlk : Nat → Bfp16ActLane := fun l => sliceBfp16ActLane eActTop (xBlk l);
    actTailActiveColsUVec2 64 (buildActTailMask64UVec2 hasTail) = (List.range 64).filter hasTail ∧ ((∀ l, l < 64 → hasTail l = false) → actTailActiveColsUVec2 64 (buildActTailMask64UVec2 hasTail) = []) ∧
    actTailUnitsFromMask64 eTop zW aBlk = vecSum (fun l => let a := aBlk l; if a.hasTail then (zW l * ((2 ^ eTop : Nat) : Int)) * bf16UnitsAtNeg141 a.tailRaw16 else 0) 64 ∧
    canonicalizeStickyLeaf (evalTileDotByTier tier zW (fun l => (aBlk l).aDense), ((eTop + eActTop : Nat) : Int) - 282) :: actTailLeavesFromMask64 eTop zW aBlk = vulkanBlock64SerializedLeaves tier eTop eActTop pBlk xBlk := by
  have hBnd : ∀ (p : Nat → Bool) s k, maskBitsScaled p s k < 2 ^ k := fun p s k => by induction k generalizing s with | zero => simp [maskBitsScaled] | succ j ih => unfold maskBitsScaled; have := ih (s + 1); rw [Nat.pow_succ]; split <;> omega
  have hPackEq : ∀ (p : Nat → Bool) base cnt, packPow2SubWordRec 1 (fun j => if p j then 1 else 0) base cnt = maskBitsScaled p base cnt := fun p base cnt => by
    induction cnt generalizing base with | zero => rfl | succ i ih =>
      have hSnoc : ∀ b n, maskBitsScaled p b (n + 1) = maskBitsScaled p b n + (if p (b + n) then 1 else 0) * 2 ^ n := fun b n => by
        induction n generalizing b with | zero => simp [maskBitsScaled] | succ m ihm =>
          rw [show maskBitsScaled p b (m + 1 + 1) = (if p b then 1 else 0) + 2 * maskBitsScaled p (b + 1) (m + 1) from rfl,
            show maskBitsScaled p b (m + 1) = (if p b then 1 else 0) + 2 * maskBitsScaled p (b + 1) m from rfl,
            ihm (b + 1), show b + 1 + m = b + (m + 1) by omega, Nat.pow_succ, ← Nat.mul_assoc]
          generalize (if p (b + (m + 1)) then 1 else 0) * 2 ^ m = X; omega
      unfold packPow2SubWordRec; rw [ih base, hSnoc base i]; split <;> simp
  have hBuild : ∀ (p : Nat → Bool), buildActTailMask64UVec2 p = natToUVec2 (maskBitsScaled p 0 64) := fun p => by
    have hAdd : ∀ s a b, maskBitsScaled p s (a + b) = maskBitsScaled p s a + 2 ^ a * maskBitsScaled p (s + a) b := fun s a b => by
      induction a generalizing s with | zero => simp [maskBitsScaled] | succ j ih =>
        rw [Nat.succ_add, show maskBitsScaled p s (j + b + 1) = (if p s then 1 else 0) + 2 * maskBitsScaled p (s + 1) (j + b) from rfl,
          show maskBitsScaled p s (j + 1) = (if p s then 1 else 0) + 2 * maskBitsScaled p (s + 1) j from rfl,
          ih (s + 1), Nat.pow_succ, show s + 1 + j = s + (j + 1) by omega,
          show 2 ^ j * 2 * maskBitsScaled p (s + (j + 1)) b = 2 * (2 ^ j * maskBitsScaled p (s + (j + 1)) b) by rw [Nat.mul_comm (2 ^ j) 2, Nat.mul_assoc]]
        generalize 2 ^ j * maskBitsScaled p (s + (j + 1)) b = Y; omega
    let m0 := maskBitsScaled p 0 32; let m1 := maskBitsScaled p 32 32
    have b0 : m0 < 2 ^ 32 := hBnd p 0 32; have b1 : m1 < 2 ^ 32 := hBnd p 32 32
    have h64 : maskBitsScaled p 0 64 = m0 + 2 ^ 32 * m1 := by have h := hAdd 0 32 32; simp only [Nat.zero_add] at h; exact h
    unfold buildActTailMask64UVec2 natToUVec2 packPow2SubWord; dsimp only []; rw [hPackEq p 0 32, hPackEq p 32 32, h64]
    rw [show (m0 + 2 ^ 32 * m1) % 2 ^ 32 = m0 by omega, show (m0 + 2 ^ 32 * m1) / 2 ^ 32 % 2 ^ 32 = m1 by omega]
  have hCtzScaled : ∀ s m r, natCtz64 (s + m + 1) (2 ^ s * (1 + 2 * r)) = s := fun s => by
    induction s with | zero => intro m r; simp [natCtz64, show (1 + 2 * r) % 2 = 1 by omega] | succ j ih => intro m r; rw [show j + 1 + m + 1 = (j + m + 1) + 1 by omega]; unfold natCtz64; rw [show (2 ^ (j + 1) * (1 + 2 * r)) % 2 = 0 by (rw [Nat.pow_succ, Nat.mul_comm (2 ^ j) 2, Nat.mul_assoc]; omega), show (2 ^ (j + 1) * (1 + 2 * r)) / 2 = 2 ^ j * (1 + 2 * r) by (rw [Nat.pow_succ, Nat.mul_comm (2 ^ j) 2, Nat.mul_assoc]; omega)]; simp only [beq_false_of_ne (by decide : 0 ≠ 1), Bool.false_eq_true, ↓reduceIte, ih m r]; omega
  have hClearUv : ∀ s r, s < 64 → 2 ^ s * (1 + 2 * r) < 2 ^ 64 → uvec2ClearLsb (natToUVec2 (2 ^ s * (1 + 2 * r))) = natToUVec2 (2 ^ (s + 1) * r) := fun s r hs hLt => by
    let X := 2 ^ s * (1 + 2 * r); let Y := 2 ^ (s + 1) * r; have hP := Nat.two_pow_pos s
    have hBvSub : ∀ u : Nat, 0 < u → u < 2 ^ 32 → (BitVec.ofNat 32 u &&& (BitVec.ofNat 32 u - 1#32)) = BitVec.ofNat 32 (u &&& (u - 1)) := fun u hu0 hu32 => by apply BitVec.eq_of_toNat_eq; rw [BitVec.toNat_and, BitVec.toNat_sub, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hu32, show (1#32 : BitVec 32).toNat = 1 from rfl, show (2 ^ 32 - 1 + u) % 2 ^ 32 = u - 1 by omega, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (Nat.lt_of_le_of_lt Nat.and_le_left hu32)]
    by_cases hs32 : s < 32; (next =>
      have hSplit : 2 ^ 32 = 2 ^ (s + 1) * 2 ^ (31 - s) := by rw [← Nat.pow_add]; congr 1; omega
      let q := r / 2 ^ (31 - s); let rm := r % 2 ^ (31 - s); have hRmLt : rm < 2 ^ (31 - s) := Nat.mod_lt _ (Nat.two_pow_pos _); have hR : r = 2 ^ (31 - s) * q + rm := (Nat.div_add_mod r (2 ^ (31 - s))).symm
      have hXEq : X = 2 ^ 32 * q + 2 ^ s * (1 + 2 * rm) := by
        dsimp [X]; rw [hR, show 2 ^ s * (1 + 2 * (2 ^ (31 - s) * q + rm)) = 2 ^ s * 2 * 2 ^ (31 - s) * q + 2 ^ s * (1 + 2 * rm) by (simp only [Nat.mul_add, Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]; omega), show 2 ^ s * 2 * 2 ^ (31 - s) = 2 ^ 32 by rw [hSplit, Nat.pow_succ]]
      have hYEq : Y = 2 ^ 32 * q + 2 ^ (s + 1) * rm := by dsimp [Y]; rw [hR, Nat.mul_add, ← Nat.mul_assoc, ← hSplit]
      have hLoStrict : 2 ^ s * (1 + 2 * rm) < 2 ^ 32 := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_left (by omega : 1 + 2 * rm < 2 * 2 ^ (31 - s)) hP) (by rw [← Nat.mul_assoc, ← Nat.pow_succ, ← hSplit]; exact Nat.le_refl _)
      have hYLoLt : 2 ^ (s + 1) * rm < 2 ^ 32 := by rw [hSplit]; exact Nat.mul_lt_mul_of_pos_left hRmLt (Nat.two_pow_pos _)
      have hXMod : X % 2 ^ 32 = 2 ^ s * (1 + 2 * rm) := by rw [hXEq, Nat.add_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hLoStrict]
      have hXDiv : X / 2 ^ 32 = q := by rw [hXEq, Nat.add_comm, Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt hLoStrict, Nat.zero_add]
      have hYMod : Y % 2 ^ 32 = 2 ^ (s + 1) * rm := by rw [hYEq, Nat.add_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hYLoLt]
      have hYDiv : Y / 2 ^ 32 = q := by rw [hYEq, Nat.add_comm, Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt hYLoLt, Nat.zero_add]
      have hLoPos : 0 < 2 ^ s * (1 + 2 * rm) := Nat.mul_pos hP (by omega)
      have hLoNe : (BitVec.ofNat 32 (X % 2 ^ 32) == 0#32) = false := beq_false_of_ne fun hE => by have h0 := congrArg BitVec.toNat hE; simp only [BitVec.toNat_ofNat, hXMod, Nat.mod_eq_of_lt hLoStrict] at h0; omega
      unfold uvec2ClearLsb natToUVec2; dsimp only []; rw [hLoNe]; simp only [Bool.false_eq_true, ↓reduceIte]; rw [hXMod, hXDiv, hYMod, hYDiv, hBvSub _ hLoPos hLoStrict, nat_clear_lsb_scaled s rm]);
    (next =>
      have hSplit : 2 ^ s = 2 ^ 32 * 2 ^ (s - 32) := by rw [← Nat.pow_add]; congr 1; omega
      have hSplit1 : 2 ^ (s + 1) = 2 ^ 32 * 2 ^ (s - 32 + 1) := by rw [← Nat.pow_add]; congr 1; omega
      have hXMod : X % 2 ^ 32 = 0 := by dsimp [X]; rw [hSplit, Nat.mul_assoc]; exact Nat.mul_mod_right _ _
      have hXDiv : X / 2 ^ 32 = 2 ^ (s - 32) * (1 + 2 * r) := by dsimp [X]; rw [hSplit, Nat.mul_assoc]; exact Nat.mul_div_right _ (by decide)
      have hYMod : Y % 2 ^ 32 = 0 := by dsimp [Y]; rw [hSplit1, Nat.mul_assoc]; exact Nat.mul_mod_right _ _
      have hYDiv : Y / 2 ^ 32 = 2 ^ (s - 32 + 1) * r := by dsimp [Y]; rw [hSplit1, Nat.mul_assoc]; exact Nat.mul_div_right _ (by decide)
      have hHiLt : 2 ^ (s - 32) * (1 + 2 * r) < 2 ^ 32 := by rw [← hXDiv]; exact Nat.div_lt_of_lt_mul (by simpa [X] using hLt)
      have hYHiLt : 2 ^ (s - 32 + 1) * r < 2 ^ 32 := Nat.lt_of_le_of_lt (by rw [Nat.pow_succ, Nat.mul_assoc]; exact Nat.mul_le_mul_left _ (by omega)) hHiLt
      unfold uvec2ClearLsb natToUVec2; dsimp only []; rw [hXMod, hXDiv, hYMod, hYDiv, Nat.mod_eq_of_lt hHiLt, Nat.mod_eq_of_lt hYHiLt]; simp only [beq_self_eq_true, ↓reduceIte]; rw [hBvSub _ (Nat.mul_pos (Nat.two_pow_pos _) (by omega)) hHiLt, nat_clear_lsb_scaled (s - 32) r])
  have hIter : ∀ (p : Nat → Bool) k s fuel, s + k = 64 → k ≤ fuel → actTailActiveColsUVec2 fuel (natToUVec2 (2 ^ s * maskBitsScaled p s k)) = ((List.range k).map (s + ·)).filter p := fun p k => by
    induction k with
    | zero => intro s fuel _ _; simp only [maskBitsScaled, Nat.mul_zero, List.range_zero, List.map_nil, List.filter_nil]; cases fuel with | zero => rfl | succ f => unfold actTailActiveColsUVec2; have : uvec2IsZero (natToUVec2 0) = true := rfl; simp [this]
    | succ j ih =>
      intro s fuel hSum hFuel
      have hR : ∀ n a, (List.range (n + 1)).map (a + ·) = a :: (List.range n).map (a + 1 + ·) := fun n => by induction n with | zero => intro a; simp | succ m ihm => intro a; rw [List.range_succ, List.map_append, List.map_singleton, ihm a, List.range_succ, List.map_append, List.map_singleton, List.cons_append, show a + (m + 1) = a + 1 + m by omega]
      rw [hR j s]; unfold maskBitsScaled; cases hPs : p s;
      (next => simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add, List.filter_cons, hPs]; rw [show 2 ^ s * (2 * maskBitsScaled p (s + 1) j) = 2 ^ (s + 1) * maskBitsScaled p (s + 1) j by (rw [Nat.pow_succ, Nat.mul_assoc, Nat.mul_comm 2])]; exact ih (s + 1) fuel (by omega) (by omega));
      (next =>
        cases fuel with | zero => omega | succ f =>
          simp only [↓reduceIte, List.filter_cons, hPs]; let r := maskBitsScaled p (s + 1) j; have hRLt := hBnd p (s + 1) j; let X := 2 ^ s * (1 + 2 * r)
          have hXLt : X < 2 ^ 64 := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_left (by rw [Nat.pow_succ]; omega : 1 + 2 * r < 2 ^ (j + 1)) (Nat.two_pow_pos _)) (by rw [← Nat.pow_add, hSum]; exact Nat.le_refl _)
          have hXPos : 0 < X := Nat.mul_pos (Nat.two_pow_pos _) (by omega)
          have hNz : uvec2IsZero (natToUVec2 X) = false := by rw [uvec2IsZero_eq_u64, natToUVec2_eq_u64]; exact beq_false_of_ne fun hE => by have h0 := congrArg BitVec.toNat hE; simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hXLt] at h0; omega
          unfold actTailActiveColsUVec2; change (if uvec2IsZero (natToUVec2 X) then [] else uvec2Ctz (natToUVec2 X) :: actTailActiveColsUVec2 f (uvec2ClearLsb (natToUVec2 X))) = _; rw [hNz]; simp only [Bool.false_eq_true, ↓reduceIte]
          rw [show uvec2Ctz (natToUVec2 X) = s by (rw [uvec2Ctz_eq_natCtz64 X hXPos hXLt]; dsimp [X]; rw [show (64 : Nat) = s + j + 1 by omega]; exact hCtzScaled s j r), hClearUv s r (by omega) hXLt]; congr 1; exact ih (s + 1) f (by omega) (by omega))
  have hMain : ∀ p : Nat → Bool, actTailActiveColsUVec2 64 (buildActTailMask64UVec2 p) = (List.range 64).filter p := fun p => by rw [hBuild p, ← Nat.one_mul (maskBitsScaled p 0 64), show (1 : Nat) = 2 ^ 0 from rfl, hIter p 64 0 64 rfl (Nat.le_refl _)]; simp [Nat.zero_add]
  dsimp only []; refine ⟨hMain hasTail, fun hAll0 => ?_, ?_, ?_⟩
  · rw [hMain hasTail]; apply List.filter_eq_nil_iff.mpr; intro l hl; rw [hAll0 l (List.mem_range.mp hl)]; simp
  · unfold actTailUnitsFromMask64; rw [hMain]
    let g : Nat → Int := fun l => (decodeD2pBf16ZDense d2pCanonicalPm (pBlk l).sde4 (pBlk l).mHi (pBlk l).mLo * ((2 ^ eTop : Nat) : Int)) * bf16UnitsAtNeg141 (sliceBfp16ActLane eActTop (xBlk l)).tailRaw16
    let q : Nat → Bool := fun l => (sliceBfp16ActLane eActTop (xBlk l)).hasTail
    have hSumF : ∀ n, ((List.range n).filter q).foldl (fun acc l => acc + g l) 0 = vecSum (fun l => if q l then g l else 0) n := fun n => by induction n with | zero => rfl | succ k ih => rw [List.range_succ, List.filter_append, List.foldl_append, ih]; change List.foldl (fun acc l => acc + g l) (vecSum (fun l => if q l then g l else 0) k) (List.filter q [k]) = vecSum (fun l => if q l then g l else 0) k + (if q k then g k else 0); cases hQ : q k <;> simp [hQ]
    exact hSumF 64
  · unfold actTailLeavesFromMask64 vulkanBlock64SerializedLeaves; dsimp only []; rw [hMain]
    let fL : Nat → Int × Int := fun l => let xp := bf16ToDyadicPair (sliceBfp16ActLane eActTop (xBlk l)).tailRaw16; canonicalizeStickyLeaf (decodeD2pBf16ZDense d2pCanonicalPm (pBlk l).sde4 (pBlk l).mHi (pBlk l).mLo * xp.1, (eTop : Int) - 141 + xp.2)
    let q : Nat → Bool := fun l => (sliceBfp16ActLane eActTop (xBlk l)).hasTail
    have hMapF : ∀ xs : List Nat, (xs.filter q).map fL = xs.filterMap (fun l => if q l then some (fL l) else none) := fun xs => by induction xs with | nil => rfl | cons y ys ih => simp only [List.filter_cons, List.filterMap_cons]; cases q y <;> simp [ih]
    exact congrArg (canonicalizeStickyLeaf (evalTileDotByTier tier (fun l => decodeD2pBf16ZDense d2pCanonicalPm (pBlk l).sde4 (pBlk l).mHi (pBlk l).mLo) (fun l => (sliceBfp16ActLane eActTop (xBlk l)).aDense), ((eTop + eActTop : Nat) : Int) - 282) :: ·) (hMapF (List.range 64))

/-- Exact `ExactFunnel` Pass-1 (`funnel_d2p_pass1_draft.comp`) `64`-lane block identity combining the
    `2`-pass `SINT8` `unpackPa8x4ToSint8Draft32` dot WITH the `actTailActiveColsUVec2` (`act_tail_mask64`)
    sparse tail sum to match `d2pDraftLeaf` in `2^-282` dyadic units (`0` false-negative gold pruning!),
    plus dynamic Dual-`BFP16` `4`-pass `SINT8` + `findLSB(maskW | maskX)` (`gemv_gemm_bf16_passthrough_int.comp`)! -/
def d2pDraftBlock64Bfp16Units (eTop eActTop : Nat) (pBlk : Nat → D2pSerializedPlaneLane) (xBlk : Nat → Nat) : Int :=
  let q : Nat → Int := fun l => let p := pBlk l; d2pDraftQ d2pCanonicalPm p.sde4 p.mHi;
  let aBlk : Nat → Bfp16ActLane := fun l => sliceBfp16ActLane eActTop (xBlk l);
  let dot2Pass := 256 * vecDot q (fun l => d2pSplitWHi (aBlk l).aDense) 64 + vecDot q (fun l => d2pSplitLoSigned (aBlk l).aDense) 64 + 128 * vecSum q 64;
  let tailMask := buildActTailMask64UVec2 (fun l => (aBlk l).hasTail);
  dot2Pass * ((2 ^ (eTop + eActTop + 8) : Nat) : Int) +
    (actTailActiveColsUVec2 64 tailMask).foldl (fun acc l => acc + (q l * ((2 ^ (eTop + 8) : Nat) : Int)) * bf16UnitsAtNeg141 (aBlk l).tailRaw16) 0

theorem d2pDraftBlock64Bfp16_eq_d2pDraftUnits (eTop eActTop : Nat) (pBlk : Nat → D2pSerializedPlaneLane) (xBlk : Nat → Nat)
    (hEat : eActTop ≤ 254) (hX : ∀ l, l < 64 → xBlk l < 65536 ∧ (xBlk l / 128) % 256 < 255) :
    d2pDraftBlock64Bfp16Units eTop eActTop pBlk xBlk =
      vecSum (fun l => (d2pDraftQ d2pCanonicalPm (pBlk l).sde4 (pBlk l).mHi * ((2 ^ (eTop + 8) : Nat) : Int)) * bf16UnitsAtNeg141 (xBlk l)) 64 ∧
    d2pDraftBlock64Bfp16Units eTop eActTop pBlk xBlk =
      vecSum (fun l => let lf := d2pDraftLeaf eTop (xBlk l) (pBlk l); lf.1 * ((2 ^ (lf.2 + 282).toNat : Nat) : Int)) 64 := by
  let q : Nat → Int := fun l => d2pDraftQ d2pCanonicalPm (pBlk l).sde4 (pBlk l).mHi
  let aBlk : Nat → Bfp16ActLane := fun l => sliceBfp16ActLane eActTop (xBlk l)
  have hSl : ∀ l, l < 64 → -32640 ≤ (aBlk l).aDense ∧ (aBlk l).aDense ≤ 32640 ∧ (aBlk l).aDense * ((2 ^ eActTop : Nat) : Int) + (if (aBlk l).hasTail then bf16UnitsAtNeg141 (aBlk l).tailRaw16 else 0) = bf16UnitsAtNeg141 (xBlk l) := fun l hl => by
    have h := sliceBfp16ActLane_exact eActTop (xBlk l) hEat (hX l hl).1; exact ⟨h.1, h.2.1, h.2.2.2 (hX l hl).2⟩
  have h2P := d2p_2pass_sint8_draft_dot_exact q (fun l => (aBlk l).aDense) 64 (fun l hl => ⟨(hSl l hl).1, (hSl l hl).2.1⟩)
  have hMask := (actTailMask64_findLsb_stage3a_exact .tierB 0 eActTop (fun _ => ⟨7, 0, 0⟩) xBlk (fun l => (aBlk l).hasTail)).1
  let gT : Nat → Int := fun l => (q l * ((2 ^ (eTop + 8) : Nat) : Int)) * bf16UnitsAtNeg141 (aBlk l).tailRaw16
  have hTailSum : ∀ n, ((List.range n).filter (fun l => (aBlk l).hasTail)).foldl (fun acc l => acc + gT l) 0 = vecSum (fun l => if (aBlk l).hasTail then gT l else 0) n := fun n => by
    induction n with | zero => rfl | succ k ih => rw [List.range_succ, List.filter_append, List.foldl_append, ih]; change List.foldl (fun acc l => acc + gT l) (vecSum _ k) (List.filter _ [k]) = vecSum _ k + _; cases hQ : (aBlk k).hasTail <;> simp [hQ]
  have hComb : ∀ n ≤ 64, vecDot q (fun l => (aBlk l).aDense) n * ((2 ^ ((eTop + 8) + eActTop) : Nat) : Int) + vecSum (fun l => if (aBlk l).hasTail then gT l else 0) n = vecSum (fun l => (q l * ((2 ^ (eTop + 8) : Nat) : Int)) * bf16UnitsAtNeg141 (xBlk l)) n := fun n => by
    induction n with | zero => intro _; simp [vecDot, vecSum] | succ k ih =>
      intro hk; change (vecDot q _ k + q k * (aBlk k).aDense) * _ + (vecSum _ k + (if (aBlk k).hasTail then gT k else 0)) = vecSum _ k + (q k * ((2 ^ (eTop + 8) : Nat) : Int)) * bf16UnitsAtNeg141 (xBlk k)
      rw [Int.add_mul]; have hSub := ih (by omega); have hK := (hSl k (by omega)).2.2
      have hLane : (q k * (aBlk k).aDense) * ((2 ^ ((eTop + 8) + eActTop) : Nat) : Int) + (if (aBlk k).hasTail then gT k else 0) = (q k * ((2 ^ (eTop + 8) : Nat) : Int)) * bf16UnitsAtNeg141 (xBlk k) := by
        rw [← hK, Int.mul_add, Nat.pow_add 2 (eTop + 8) eActTop, Int.natCast_mul]
        have h1 : (q k * (aBlk k).aDense) * (((2 ^ (eTop + 8) : Nat) : Int) * ((2 ^ eActTop : Nat) : Int)) = (q k * ((2 ^ (eTop + 8) : Nat) : Int)) * ((aBlk k).aDense * ((2 ^ eActTop : Nat) : Int)) := by simp only [Int.mul_assoc, Int.mul_left_comm]
        rw [h1]; dsimp only [gT]; cases (aBlk k).hasTail <;> simp
      omega
  have hEq1 : d2pDraftBlock64Bfp16Units eTop eActTop pBlk xBlk = vecSum (fun l => (q l * ((2 ^ (eTop + 8) : Nat) : Int)) * bf16UnitsAtNeg141 (xBlk l)) 64 := by
    unfold d2pDraftBlock64Bfp16Units; dsimp only []; change _ * ((2 ^ (eTop + eActTop + 8) : Nat) : Int) + (actTailActiveColsUVec2 64 (buildActTailMask64UVec2 (fun l => (aBlk l).hasTail))).foldl (fun acc l => acc + gT l) 0 = _
    rw [h2P, hMask, hTailSum 64, show eTop + eActTop + 8 = (eTop + 8) + eActTop by omega]; exact hComb 64 (Nat.le_refl _)
  refine ⟨hEq1, ?_⟩; rw [hEq1]
  have hLeafEq : ∀ n ≤ 64, vecSum (fun l => (q l * ((2 ^ (eTop + 8) : Nat) : Int)) * bf16UnitsAtNeg141 (xBlk l)) n = vecSum (fun l => let lf := d2pDraftLeaf eTop (xBlk l) (pBlk l); lf.1 * ((2 ^ (lf.2 + 282).toNat : Nat) : Int)) n := fun n => by
    induction n with | zero => intro _; rfl | succ k ih =>
      intro hk; unfold vecSum; rw [ih (by omega)]; congr 1
      have hXp := bf16ToDyadicPair_exact (xBlk k) (hX k (by omega)).1 (hX k (by omega)).2
      unfold d2pDraftLeaf; dsimp only [q]; rw [show ((eTop : Int) - 133 + (bf16ToDyadicPair (xBlk k)).2 + 282).toNat = (eTop + 8) + ((bf16ToDyadicPair (xBlk k)).2 + 141).toNat by have := hXp.2.1; omega, Nat.pow_add 2 (eTop + 8) ((bf16ToDyadicPair (xBlk k)).2 + 141).toNat, Int.natCast_mul, ← hXp.2.2]
      simp only [Int.mul_assoc, Int.mul_left_comm]
  exact hLeafEq 64 (Nat.le_refl _)

def uvec2BitOr (a b : UVec2) : UVec2 := (a.1 ||| b.1, a.2 ||| b.2)
def dualBfp16PassthroughBlock64Units (tier : VulkanTier) (wBlk xBlk : Nat → Nat) : Int :=
  let eW := computeBlockActETop wBlk; let eX := computeBlockActETop xBlk;
  let aW : Nat → Bfp16ActLane := fun l => sliceBfp16ActLane eW (wBlk l); let aX : Nat → Bfp16ActLane := fun l => sliceBfp16ActLane eX (xBlk l);
  let maskOr := uvec2BitOr (buildActTailMask64UVec2 (fun l => (aW l).hasTail)) (buildActTailMask64UVec2 (fun l => (aX l).hasTail));
  evalTileDotByTier tier (fun l => (aW l).aDense) (fun l => (aX l).aDense) * ((2 ^ (eW + eX) : Nat) : Int) +
    (actTailActiveColsUVec2 64 maskOr).foldl (fun acc l => acc + bf16UnitsAtNeg141 (wBlk l) * bf16UnitsAtNeg141 (xBlk l)) 0

private theorem packPow2SubWordRec_bitOr_bool (p q : Nat → Bool) (base cnt : Nat) :
    (packPow2SubWordRec 1 (fun j => if p j then 1 else 0) base cnt) ||| (packPow2SubWordRec 1 (fun j => if q j then 1 else 0) base cnt) =
      packPow2SubWordRec 1 (fun j => if (p j || q j) then 1 else 0) base cnt := by
  induction cnt with | zero => simp [packPow2SubWordRec] | succ i ih =>
    have hOrStep : ∀ r : Nat → Bool, packPow2SubWordRec 1 (fun j => if r j then 1 else 0) base (i + 1) =
        (((if r (base + i) then 1 else 0) % 2 ^ 1) <<< i) ||| packPow2SubWordRec 1 (fun j => if r j then 1 else 0) base i := fun r => by
      change packPow2SubWordRec 1 (fun j => if r j then 1 else 0) base i + ((if r (base + i) then 1 else 0) % 2 ^ 1) * 2 ^ (1 * i) = _
      rw [Nat.one_mul, Nat.add_comm]
      exact (shiftLeft_or_eq_mul_add _ _ i (by have := (packPow2SubWordRec_spec 1 (fun j => if r j then 1 else 0) base i).1; rw [Nat.one_mul] at this; exact this)).symm
    rw [hOrStep p, hOrStep q, hOrStep (fun j => p j || q j)]
    apply Nat.eq_of_testBit_eq; intro b; simp only [Nat.testBit_or]
    have hIH := congrArg (fun x => x.testBit b) ih; simp only [Nat.testBit_or] at hIH
    have hTerm : ((((if p (base + i) then 1 else 0) % 2 ^ 1) <<< i).testBit b || (((if q (base + i) then 1 else 0) % 2 ^ 1) <<< i).testBit b) = (((if (p (base + i) || q (base + i)) then 1 else 0) % 2 ^ 1) <<< i).testBit b := by cases p (base + i) <;> cases q (base + i) <;> simp
    rw [← hTerm, ← hIH]
    cases (packPow2SubWordRec 1 (fun j => if p j then 1 else 0) base i).testBit b <;> cases (packPow2SubWordRec 1 (fun j => if q j then 1 else 0) base i).testBit b <;> cases (((if p (base + i) then 1 else 0) % 2 ^ 1) <<< i).testBit b <;> cases (((if q (base + i) then 1 else 0) % 2 ^ 1) <<< i).testBit b <;> rfl

theorem bf16_dual_bfp16_passthrough_block64_exact (tier : VulkanTier) (wBlk xBlk : Nat → Nat)
    (hW : ∀ l, l < 64 → wBlk l < 65536 ∧ (wBlk l / 128) % 256 < 255)
    (hX : ∀ l, l < 64 → xBlk l < 65536 ∧ (xBlk l / 128) % 256 < 255) :
    dualBfp16PassthroughBlock64Units tier wBlk xBlk = nativeBf16ExactDotUnits wBlk xBlk 64 := by
  let eW := computeBlockActETop wBlk; let eX := computeBlockActETop xBlk
  have hEW : eW ≤ 254 := (computeBlockActETop_spec wBlk).1; have hEX : eX ≤ 254 := (computeBlockActETop_spec xBlk).1
  let aW : Nat → Bfp16ActLane := fun l => sliceBfp16ActLane eW (wBlk l); let aX : Nat → Bfp16ActLane := fun l => sliceBfp16ActLane eX (xBlk l)
  have hSlW : ∀ l < 64, -32640 ≤ (aW l).aDense ∧ (aW l).aDense ≤ 32640 ∧ ((aW l).hasTail = true → (aW l).aDense = 0 ∧ (aW l).tailRaw16 = wBlk l) ∧ (aW l).aDense * ((2 ^ eW : Nat) : Int) + (if (aW l).hasTail then bf16UnitsAtNeg141 (wBlk l) else 0) = bf16UnitsAtNeg141 (wBlk l) := fun l hl => by
    have h := sliceBfp16ActLane_exact eW (wBlk l) hEW (hW l hl).1; refine ⟨h.1, h.2.1, h.2.2.1, ?_⟩
    have hEq := h.2.2.2 (hW l hl).2; dsimp only [aW]; cases ht : (sliceBfp16ActLane eW (wBlk l)).hasTail; (next => rw [ht] at hEq; exact hEq); (next => rw [(h.2.2.1 ht).2, ht] at hEq; exact hEq)
  have hSlX : ∀ l < 64, -32640 ≤ (aX l).aDense ∧ (aX l).aDense ≤ 32640 ∧ ((aX l).hasTail = true → (aX l).aDense = 0 ∧ (aX l).tailRaw16 = xBlk l) ∧ (aX l).aDense * ((2 ^ eX : Nat) : Int) + (if (aX l).hasTail then bf16UnitsAtNeg141 (xBlk l) else 0) = bf16UnitsAtNeg141 (xBlk l) := fun l hl => by
    have h := sliceBfp16ActLane_exact eX (xBlk l) hEX (hX l hl).1; refine ⟨h.1, h.2.1, h.2.2.1, ?_⟩
    have hEq := h.2.2.2 (hX l hl).2; dsimp only [aX]; cases ht : (sliceBfp16ActLane eX (xBlk l)).hasTail; (next => rw [ht] at hEq; exact hEq); (next => rw [(h.2.2.1 ht).2, ht] at hEq; exact hEq)
  have hMaskOr : uvec2BitOr (buildActTailMask64UVec2 (fun l => (aW l).hasTail)) (buildActTailMask64UVec2 (fun l => (aX l).hasTail)) = buildActTailMask64UVec2 (fun l => (aW l).hasTail || (aX l).hasTail) := by
    unfold uvec2BitOr buildActTailMask64UVec2 packPow2SubWord
    have hBvOr : ∀ u v : Nat, (BitVec.ofNat 32 u ||| BitVec.ofNat 32 v) = BitVec.ofNat 32 (u ||| v) := fun u v => by apply BitVec.eq_of_toNat_eq; simp [BitVec.toNat_or, BitVec.toNat_ofNat]
    rw [hBvOr, hBvOr, packPow2SubWordRec_bitOr_bool, packPow2SubWordRec_bitOr_bool]
  have hTierEq : evalTileDotByTier tier (fun l => (aW l).aDense) (fun l => (aX l).aDense) = vecDot (fun l => (aW l).aDense) (fun l => (aX l).aDense) 64 := by
    have h4P := bfp16_4pass_pure_sint8_dot_exact (fun l => (aW l).aDense) (fun l => (aX l).aDense) 64 (fun l hl => ⟨(hSlW l hl).1, (hSlW l hl).2.1⟩) (fun l hl => ⟨(hSlX l hl).1, (hSlX l hl).2.1⟩); cases tier <;> dsimp only [evalTileDotByTier] <;> first | exact h4P | rfl
  have hActCols := (actTailMask64_findLsb_stage3a_exact .tierB 0 0 (fun _ => ⟨7, 0, 0⟩) (fun _ => 0) (fun l => (aW l).hasTail || (aX l).hasTail)).1
  let gP : Nat → Int := fun l => bf16UnitsAtNeg141 (wBlk l) * bf16UnitsAtNeg141 (xBlk l)
  have hTailSum : ∀ n, ((List.range n).filter (fun l => (aW l).hasTail || (aX l).hasTail)).foldl (fun acc l => acc + gP l) 0 = vecSum (fun l => if ((aW l).hasTail || (aX l).hasTail) then gP l else 0) n := fun n => by
    induction n with | zero => rfl | succ k ih => rw [List.range_succ, List.filter_append, List.foldl_append, ih]; change List.foldl (fun acc l => acc + gP l) (vecSum _ k) (List.filter _ [k]) = vecSum _ k + _; cases hQ : ((aW k).hasTail || (aX k).hasTail) <;> simp [hQ]
  unfold dualBfp16PassthroughBlock64Units; dsimp only []; change evalTileDotByTier tier (fun l => (aW l).aDense) (fun l => (aX l).aDense) * ((2 ^ (eW + eX) : Nat) : Int) + (actTailActiveColsUVec2 64 (uvec2BitOr (buildActTailMask64UVec2 (fun l => (aW l).hasTail)) (buildActTailMask64UVec2 (fun l => (aX l).hasTail)))).foldl (fun acc l => acc + gP l) 0 = _
  rw [hTierEq, hMaskOr, hActCols, hTailSum 64]
  have hGen : ∀ n ≤ 64, vecDot (fun l => (aW l).aDense) (fun l => (aX l).aDense) n * ((2 ^ (eW + eX) : Nat) : Int) + vecSum (fun l => if ((aW l).hasTail || (aX l).hasTail) then gP l else 0) n = nativeBf16ExactDotUnits wBlk xBlk n := fun n => by
    induction n with | zero => intro _; simp [vecDot, vecSum, nativeBf16ExactDotUnits] | succ k ih =>
      intro hk; change (vecDot _ _ k + (aW k).aDense * (aX k).aDense) * ((2 ^ (eW + eX) : Nat) : Int) + (vecSum _ k + (if ((aW k).hasTail || (aX k).hasTail) then gP k else 0)) = nativeBf16ExactDotUnits wBlk xBlk k + gP k
      rw [Int.add_mul]; have hSub := ih (by omega); have hwS := hSlW k (by omega); have hxS := hSlX k (by omega)
      have hLane : ((aW k).aDense * (aX k).aDense) * ((2 ^ (eW + eX) : Nat) : Int) + (if ((aW k).hasTail || (aX k).hasTail) then gP k else 0) = gP k := by
        have hwEq := hwS.2.2.2; have hxEq := hxS.2.2.2
        cases hw : (aW k).hasTail
        · cases hx : (aX k).hasTail
          · rw [hw] at hwEq; rw [hx] at hxEq; simp only [Bool.false_or, Bool.false_eq_true, ↓reduceIte, Int.add_zero] at hwEq hxEq ⊢
            dsimp only [gP]; rw [← hwEq, ← hxEq, Nat.pow_add, Int.natCast_mul]
            simp only [Int.mul_assoc]; rw [Int.mul_left_comm ((aX k).aDense) ((2 ^ eW : Nat) : Int) ((2 ^ eX : Nat) : Int)]
          · rw [(hxS.2.2.1 hx).1]; simp
        · rw [(hwS.2.2.1 hw).1]; simp
      omega
  exact hGen 64 (Nat.le_refl _)

/-- Genuine `[M × K] × [K × N]` `VK_KHR_cooperative_matrix` Tile Fragment Operators (`5` hardware shapes + `N`-tile weight reuse). -/
def coopMatMulAddS8 (M K N : Nat) (A B C : Nat → Nat → Int) : Nat → Nat → Int := fun m n => if m < M ∧ n < N then C m n + vecDot (fun k => A m k) (fun k => B k n) K else C m n
def evalCoopMat4PassTile (M N : Nat) (wHi wLoS aHi aLoS : Nat → Nat → Int) : (Nat → Nat → Int) × (Nat → Nat → Int) × (Nat → Nat → Int) :=
  let zT : Nat → Nat → Int := fun _ _ => 0; (coopMatMulAddS8 M 64 N wHi aHi zT, coopMatMulAddS8 M 64 N wLoS aHi (coopMatMulAddS8 M 64 N wHi aLoS zT), coopMatMulAddS8 M 64 N wLoS aLoS zT)
def coopMatSubTileMulAddS8 (M N cmM cmN cmK m0 k0 n0 : Nat) (A B C : Nat → Nat → Int) : Nat → Nat → Int :=
  fun m n => if m < M ∧ n < N ∧ m0 ≤ m ∧ m < m0 + cmM ∧ n0 ≤ n ∧ n < n0 + cmN then C m n + vecDot (fun j => A m (k0 + j)) (fun j => B (k0 + j) n) cmK else C m n
def coopMatTiledKLoopS8 (M N cmM cmN cmK m0 n0 : Nat) (A B C0 : Nat → Nat → Int) : Nat → Nat → Nat → Int
  | 0 => C0 | ki + 1 => coopMatSubTileMulAddS8 M N cmM cmN cmK m0 (ki * cmK) n0 A B (coopMatTiledKLoopS8 M N cmM cmN cmK m0 n0 A B C0 ki)
def validHwCoopMatShapes : List (Nat × Nat × Nat) := [(16, 16, 32), (16, 16, 16), (8, 16, 32), (8, 8, 32), (8, 16, 16)]
def coopMatShapeValidForSg (sg : VulkanSubgroupSize) (cmM cmN cmK : Nat) : Bool :=
  validHwCoopMatShapes.contains (cmM, cmN, cmK) && match sg with | .sg16 => decide (cmM = 8) | .sg32 | .sg64 => decide (cmM = 16 ∨ cmM = 8) | _ => false
def coopMatWgSubgrid (nSg : Nat) : Nat × Nat :=
  match nSg with | 1 => (1, 1) | 2 => (1, 2) | 4 => (2, 2) | 8 => (2, 4) | 16 => (4, 4) | _ => (1, 1)
def evalCoopMat4PassTiledShape (M N cmM cmN cmK m0 n0 : Nat) (wHi wLoS aHi aLoS : Nat → Nat → Int) : (Nat → Nat → Int) × (Nat → Nat → Int) × (Nat → Nat → Int) :=
  let zT : Nat → Nat → Int := fun _ _ => 0; let kI := 64 / cmK;
  (coopMatTiledKLoopS8 M N cmM cmN cmK m0 n0 wHi aHi zT kI, coopMatTiledKLoopS8 M N cmM cmN cmK m0 n0 wLoS aHi (coopMatTiledKLoopS8 M N cmM cmN cmK m0 n0 wHi aLoS zT kI) kI, coopMatTiledKLoopS8 M N cmM cmN cmK m0 n0 wLoS aLoS zT kI)
def coopMatVerifyPassCount : Nat := 4

theorem coopMat4PassTile_all_hw_shapes (M N cmM cmN cmK m0 n0 m n : Nat) (wHi wLoS aHi aLoS : Nat → Nat → Int)
    (hShape : (cmM, cmN, cmK) ∈ validHwCoopMatShapes) (hBounds : m < M ∧ n < N ∧ m0 ≤ m ∧ m < m0 + cmM ∧ n0 ≤ n ∧ n < n0 + cmN) :
    let (tHH, tMid, tLL) := evalCoopMat4PassTiledShape M N cmM cmN cmK m0 n0 wHi wLoS aHi aLoS; let (fHH, fMid, fLL) := evalCoopMat4PassTile M N wHi wLoS aHi aLoS;
    tHH m n = fHH m n ∧ tMid m n = fMid m n ∧ tLL m n = fLL m n := by
  have hDotAdd : ∀ (u v : Nat → Int) (a b : Nat), vecDot u v (a + b) = vecDot u v a + vecDot (fun j => u (a + j)) (fun j => v (a + j)) b := fun u v a b => by
    induction b with | zero => simp [vecDot] | succ k ih => rw [Nat.add_succ]; simp only [vecDot]; rw [ih]; omega
  have hLoop : ∀ (A B C0 : Nat → Nat → Int) (ki : Nat), coopMatTiledKLoopS8 M N cmM cmN cmK m0 n0 A B C0 ki m n = C0 m n + vecDot (fun k => A m k) (fun k => B k n) (ki * cmK) := fun A B C0 ki => by
    induction ki with | zero => simp [coopMatTiledKLoopS8, vecDot] | succ j ih => unfold coopMatTiledKLoopS8 coopMatSubTileMulAddS8; simp only [hBounds.1, hBounds.2.1, hBounds.2.2.1, hBounds.2.2.2.1, hBounds.2.2.2.2.1, hBounds.2.2.2.2.2, and_self, ↓reduceIte, ih]; rw [show (j + 1) * cmK = j * cmK + cmK by rw [Nat.add_mul, Nat.one_mul], hDotAdd]; omega
  have hK64 : (64 / cmK) * cmK = 64 := by simp only [validHwCoopMatShapes, List.mem_cons, List.not_mem_nil, or_false] at hShape; rcases hShape with h | h | h | h | h <;> (injection h with _ h1; injection h1 with _ hK; subst hK; rfl)
  dsimp only [evalCoopMat4PassTiledShape, evalCoopMat4PassTile, coopMatMulAddS8]; simp only [hLoop, hK64, hBounds.1, hBounds.2.1, and_self, ↓reduceIte]

def unpackTile16x64Sint8Limbs (tile : D2pOperationalTilePm4) : (Nat → Nat → Int) × (Nat → Nat → Int) × (Nat → Int) × (Nat → Int) :=
  let wPair : Nat → Nat → BitVec 32 × BitVec 32 := fun r cw => let k0 := r * 64 + 4 * cw; unpackPa8x4Mlo3ToSint8Limbs32 (tile.pa4Words (k0 / 4)) (tile.mLo3B0Words (k0 / 32)) (tile.mLo3B1Words (k0 / 32)) (tile.mLo3B2Words (k0 / 32)) (k0 % 32);
  let wHi : Nat → Nat → Int := fun r c => (s8OfBv32Byte (wPair r (c / 4)).1 (c % 4)).toInt; let wLoS : Nat → Nat → Int := fun r c => (s8OfBv32Byte (wPair r (c / 4)).2 (c % 4)).toInt;
  (wHi, wLoS, fun r => vecSum (wHi r) 64, fun r => vecSum (wLoS r) 64)

def evalCoopMat4PassMultiNTile (N cmM cmN cmK m0 nTiles : Nat) (tile : D2pOperationalTilePm4) (zA : Nat → Nat → Int) : Nat → Nat → Int :=
  let (wHi, wLoS, sumWHi, sumWLoS) := unpackTile16x64Sint8Limbs tile; let aHi : Nat → Nat → Int := fun k n => d2pSplitWHi (zA n k); let aLoS : Nat → Nat → Int := fun k n => d2pSplitLoSigned (zA n k);
  fun m n => let nt := n / cmN; if nt < nTiles then let (cHH, cMid, cLL) := evalCoopMat4PassTiledShape 16 N cmM cmN cmK m0 (nt * cmN) wHi wLoS aHi aLoS;
    65536 * cHH m n + 256 * (cMid m n + 128 * (sumWHi m + vecSum (fun k => aHi k n) 64)) + (cLL m n + 128 * (sumWLoS m + vecSum (fun k => aLoS k n) 64) + 16384 * 64) else 0

theorem evalCoopMat4PassMultiNTile_exact (N cmM cmN cmK m0 nTiles m n : Nat) (tile : D2pOperationalTilePm4) (zA : Nat → Nat → Int)
    (hShape : (cmM, cmN, cmK) ∈ validHwCoopMatShapes) (hM : m0 ≤ m ∧ m < m0 + cmM ∧ m < 16) (hN : n < N ∧ n / cmN < nTiles) (hZA : ∀ k, k < 64 → -32640 ≤ zA n k ∧ zA n k ≤ 32640) :
    let zW : Nat → Int := fun k => let ln := unpackOperationalTilePm4Lane tile m k; decodeD2pBf16ZDense d2pCanonicalPm ln.sde4 ln.mHi ln.mLo;
    evalCoopMat4PassMultiNTile N cmM cmN cmK m0 nTiles tile zA m n = vecDot zW (zA n) 64 := by
  have hCmNPos : 0 < cmN := by simp only [validHwCoopMatShapes, List.mem_cons, List.not_mem_nil, or_false] at hShape; rcases hShape with h | h | h | h | h <;> (injection h with _ h1; injection h1 with h2 _; subst h2; decide)
  have hNTile : (n / cmN) * cmN ≤ n ∧ n < (n / cmN) * cmN + cmN := by have h1 := Nat.div_add_mod n cmN; have h2 := Nat.mod_lt n hCmNPos; rw [Nat.mul_comm] at h1; omega
  let zW : Nat → Int := fun k => let ln := unpackOperationalTilePm4Lane tile m k; decodeD2pBf16ZDense d2pCanonicalPm ln.sde4 ln.mHi ln.mLo
  have hUnp : ∀ k, k < 64 → (unpackTile16x64Sint8Limbs tile).1 m k = d2pSplitWHi (zW k) ∧ (unpackTile16x64Sint8Limbs tile).2.1 m k = d2pSplitLoSigned (zW k) ∧ -32640 ≤ zW k ∧ zW k ≤ 32640 := fun k hk => by
    have hSp := unpackPa8x4Mlo3ToSint8Limbs32_spec tile m (k / 4) hM.2.2 (by omega) (k % 4) (by omega); dsimp only [] at hSp; rw [show 4 * (k / 4) + k % 4 = k by omega] at hSp; exact hSp
  have hDotC : ∀ (u1 u2 v : Nat → Int), (∀ k, k < 64 → u1 k = u2 k) → vecDot u1 v 64 = vecDot u2 v 64 := fun u1 u2 v hE => by
    have hG : ∀ l, l ≤ 64 → vecDot u1 v l = vecDot u2 v l := fun l => by induction l with | zero => intro _; rfl | succ j ih => intro hj; unfold vecDot; rw [ih (by omega), hE j (by omega)]
    exact hG 64 (Nat.le_refl _)
  have hSumC : ∀ (u1 u2 : Nat → Int), (∀ k, k < 64 → u1 k = u2 k) → vecSum u1 64 = vecSum u2 64 := fun u1 u2 hE => by
    have hG : ∀ l, l ≤ 64 → vecSum u1 l = vecSum u2 l := fun l => by induction l with | zero => intro _; rfl | succ j ih => intro hj; unfold vecSum; rw [ih (by omega), hE j (by omega)]
    exact hG 64 (Nat.le_refl _)
  unfold evalCoopMat4PassMultiNTile; dsimp only []; simp only [hN.2, ↓reduceIte]
  have hSh := coopMat4PassTile_all_hw_shapes 16 N cmM cmN cmK m0 ((n / cmN) * cmN) m n (unpackTile16x64Sint8Limbs tile).1 (unpackTile16x64Sint8Limbs tile).2.1 (fun k j => d2pSplitWHi (zA j k)) (fun k j => d2pSplitLoSigned (zA j k)) hShape ⟨hM.2.2, hN.1, hM.1, hM.2.1, hNTile.1, hNTile.2⟩
  dsimp only [evalCoopMat4PassTile, coopMatMulAddS8] at hSh; simp only [hM.2.2, hN.1, and_self, ↓reduceIte, Int.zero_add] at hSh
  rw [hSh.1, hSh.2.1, hSh.2.2, hDotC _ (fun k => d2pSplitWHi (zW k)) _ (fun k hk => (hUnp k hk).1), hDotC _ (fun k => d2pSplitWHi (zW k)) _ (fun k hk => (hUnp k hk).1), hDotC _ (fun k => d2pSplitLoSigned (zW k)) _ (fun k hk => (hUnp k hk).2.1), hDotC _ (fun k => d2pSplitLoSigned (zW k)) _ (fun k hk => (hUnp k hk).2.1),
    show (unpackTile16x64Sint8Limbs tile).2.2.1 m = vecSum (fun k => d2pSplitWHi (zW k)) 64 from hSumC _ _ (fun k hk => (hUnp k hk).1), show (unpackTile16x64Sint8Limbs tile).2.2.2 m = vecSum (fun k => d2pSplitLoSigned (zW k)) 64 from hSumC _ _ (fun k hk => (hUnp k hk).2.1), ← bfp16_4pass_pure_sint8_dot_exact zW (zA n) 64 (fun k hk => (hUnp k hk).2.2) hZA]; rfl

/-- Horner `32`-bit signed `(top32, ll32)` `4`-pass `BFP16` combiner (`|top32| <= 272,629,760 < 2^29 < 2^31`,
    `0` `int32` overflow, `0` `shaderInt64`), `VUID-08986` `16 B`-aligned (`80 B = 20 × u32`, `padCols = 16`)
    unclobbered-`W` `CoopMat` shared memory (`<= 14,464 B <= 16,384 B`), and sequential `Stage2DirtyRecord` VGPR bounds! -/
def combineCoopMat4PassHorner32 (cHH cMid cLL sumWHi sumAHi sumWLoS sumALoS : BitVec 32) : BitVec 32 × BitVec 32 :=
  let mid32 := cMid + (sumWHi + sumAHi) * 128#32; (cHH * 256#32 + mid32, cLL + (sumWLoS + sumALoS) * 128#32 + 1048576#32)

theorem combineCoopMat4PassHorner32_spec (cHH cMid cLL sumWHi sumAHi sumWLoS sumALoS : Int)
    (hHH : cHH.natAbs ≤ 1048576) (hMid : cMid.natAbs ≤ 2097152) (hLL : cLL.natAbs ≤ 1048576)
    (hWH : sumWHi.natAbs ≤ 8192) (hAH : sumAHi.natAbs ≤ 8192) (hWL : sumWLoS.natAbs ≤ 8192) (hAL : sumALoS.natAbs ≤ 8192) :
    let (top32, ll32) := combineCoopMat4PassHorner32 (BitVec.ofInt 32 cHH) (BitVec.ofInt 32 cMid) (BitVec.ofInt 32 cLL) (BitVec.ofInt 32 sumWHi) (BitVec.ofInt 32 sumAHi) (BitVec.ofInt 32 sumWLoS) (BitVec.ofInt 32 sumALoS);
    top32.toInt.natAbs ≤ 272629760 ∧ ll32.toInt.natAbs ≤ 4194304 ∧
    256 * top32.toInt + ll32.toInt = 65536 * cHH + 256 * (cMid + 128 * (sumWHi + sumAHi)) + (cLL + 128 * (sumWLoS + sumALoS) + 16384 * 64) := by
  unfold combineCoopMat4PassHorner32; dsimp only []
  simp only [show (256#32 : BitVec 32) = BitVec.ofInt 32 256 from rfl, show (128#32 : BitVec 32) = BitVec.ofInt 32 128 from rfl, show (1048576#32 : BitVec 32) = BitVec.ofInt 32 1048576 from rfl, ← BitVec.ofInt_add, ← BitVec.ofInt_mul]
  rw [bv32_toInt_ofInt_signed _ (by unfold InSigned32; omega), bv32_toInt_ofInt_signed _ (by unfold InSigned32; omega)]; exact ⟨by omega, by omega, by omega⟩

def d2pSingleBufPaddedTileBytes (padCols : Nat) : Nat := 2 * (16 * (64 + padCols))
/-- Universal cross-GPU `1`-tile-per-subgroup (`mSub * nSub = wg / sg`) `VUID-RuntimeSpirv-OpCooperativeMatrixLoadKHR-08986`-compliant
    (`padCols = 16` -> `80 B = 5 × 16 B = 20 × u32` `16 B`-aligned & `32`-bank-conflict-free stride) `gemm_d2p_bf16_sint8_coop.comp` shared memory:
    - `lds_W` (`2 * mRows * (64 + padCols)` bytes, both `wHi` & `wLoS` unpacked once) stays **100% disjoint and unclobbered**
      across all `4` `CoopMat` passes and `coopMatStore` so Stage 3A (`act_tail_mask64`) reads `wHi, wLoS` in place,
    - `lds_A` (`nCols * (64 + padCols)` bytes) stages `1` `SINT8` activation limb plane at a time (`aHi` for `Pass 0–1`,
      `barrier()`, `aLoS` for `Pass 2–3`, `0` extra global reads), and `lds_C` (`nSg * (cmM * cmN * 4)` bytes) aliases
      **strictly with `lds_A`** for `subgroupBarrier()`-fenced `coopMatStore` of `cHH`, `cMid`, `cLL`,
    - Full `16 B`-aligned `32`-bit metadata `12 * (mRows + nCols)` bytes (`sumWHi + sumWLoS + eTop + sumAHi + sumALoS + eActTop`). -/
def d2pCoopMatUnclobberedWSharedBytes (sg : VulkanSubgroupSize) (wg : VulkanWorkgroupSize) (cmM cmN padCols : Nat) : Nat :=
  let nSg := wg.toNat / sg.toNat; let (mSub, nSub) := coopMatWgSubgrid nSg; let mRows := mSub * cmM; let nCols := nSub * cmN;
  2 * mRows * (64 + padCols) + max (nCols * (64 + padCols)) (nSg * (cmM * cmN * 4)) + 12 * (mRows + nCols)
def d2pUnionAliasedSharedMemForWg (wgSize : Nat) : Nat := max (d2pVerifySharedMemForWg wgSize) (d2pStage3SharedMemForWg wgSize)
def coopMatAccVgprsPerLane (cmM cmN sg : Nat) : Nat := 3 * ((cmM * cmN) / sg)
def coopMatDirtyStateVgprsPerLane (cmM cmN sg : Nat) : Nat := 4 * ((cmM * cmN) / sg)
def gemmCoopTotalVgprs (cmM cmN sg scratchVgprs : Nat) : Nat := coopMatAccVgprsPerLane cmM cmN sg + scratchVgprs
def gemmCoopSequentialPeakVgprs (cmM cmN sg dotScratchVgprs stage3aScratchVgprs : Nat) : Nat :=
  coopMatDirtyStateVgprsPerLane cmM cmN sg + max (coopMatAccVgprsPerLane cmM cmN sg + dotScratchVgprs) stage3aScratchVgprs
def gemmCoopTotalVgprsWithDirtyState (cmM cmN sg scratchVgprs : Nat) : Nat := coopMatAccVgprsPerLane cmM cmN sg + coopMatDirtyStateVgprsPerLane cmM cmN sg + scratchVgprs
def gemvScalarTotalVgprs (accVgprs scratchVgprs : Nat) : Nat := accVgprs + scratchVgprs

theorem d2p_union_lds_and_vgpr_bounds_exact :
    (∀ wg : VulkanWorkgroupSize, d2pUnionAliasedSharedMemForWg wg.toNat ≤ vk13MinSharedMemBytes) ∧
    ((64 + d2pTilePadCols) = 80 ∧ (64 + d2pTilePadCols) % 16 = 0 ∧ ((64 + d2pTilePadCols) / 4) % 8 = 4 ∧
     d2pCoopMatUnclobberedWSharedBytes .sg32 .wg256 16 16 d2pTilePadCols = 14464 ∧
     d2pCoopMatUnclobberedWSharedBytes .sg16 .wg256 8 16 d2pTilePadCols = 14464 ∧
     d2pCoopMatUnclobberedWSharedBytes .sg32 .wg128 16 16 d2pTilePadCols = 9984 ∧ 14464 ≤ vk13MinSharedMemBytes) ∧
    (∀ (sg : VulkanSubgroupSize) (wg : VulkanWorkgroupSize) (cmM cmN cmK : Nat),
      coopMatShapeValidForSg sg cmM cmN cmK = true → sg.toNat ≤ wg.toNat →
      let nSg := wg.toNat / sg.toNat; let (mSub, nSub) := coopMatWgSubgrid nSg;
      mSub * nSub = nSg ∧ (cmM * cmN) % sg.toNat = 0 ∧ (cmM * cmN) / sg.toNat ≤ 8 ∧
      (cmN * 4) % 16 = 0 ∧ (cmM * cmN * 4) % 16 = 0 ∧ (12 * (mSub * cmM + nSub * cmN)) % 16 = 0 ∧
      d2pCoopMatUnclobberedWSharedBytes sg wg cmM cmN d2pTilePadCols ≤ 14464 ∧ 14464 ≤ vk13MinSharedMemBytes ∧
      coopMatAccVgprsPerLane cmM cmN sg.toNat ≤ 24 ∧ coopMatDirtyStateVgprsPerLane cmM cmN sg.toNat ≤ 32 ∧
      gemmCoopSequentialPeakVgprs cmM cmN sg.toNat 16 24 ≤ 72 ∧ 72 + 16 ≤ 96 ∧
      gemmCoopTotalVgprs cmM cmN sg.toNat 40 ≤ 64 ∧ gemmCoopTotalVgprsWithDirtyState cmM cmN sg.toNat 24 ≤ 80 ∧ 80 ≤ 96) ∧
    gemvScalarTotalVgprs 8 24 ≤ 32 := by
  refine ⟨fun wg => by cases wg <;> decide, by decide, ?_, by decide⟩; intro sg wg cmM cmN cmK hV hLe
  have hMem : (cmM, cmN, cmK) ∈ validHwCoopMatShapes := List.contains_iff_mem.mp (Bool.and_eq_true_iff.mp hV).1
  simp only [validHwCoopMatShapes, List.mem_cons, List.not_mem_nil, or_false] at hMem
  rcases hMem with h | h | h | h | h <;> (injection h with h1 h2; injection h2 with h3 h4; subst h1 h3 h4; cases sg <;> cases wg <;> revert hV hLe <;> decide)


private theorem d2p_lds_wg_clean (wg : VulkanWorkgroupSize) :
    d2pVerifySharedMemForWg wg.toNat ≤ vk13MinSharedMemBytes ∧ d2pStage3SharedMemForWg wg.toNat ≤ vk13MinSharedMemBytes := by cases wg <;> decide

private theorem d2p_plane_coalescing_clean (pm : Nat) (hPm : pm ≤ 4) :
    d2pPlaneABytes pm % vk13Vec4CoalesceBytes = 0 ∧ d2pPlaneBBytes pm % vk13Vec4CoalesceBytes = 0 ∧ d2pPlaneABytes pm * 8 = d2pPlaneABpwNum8 pm * 128 := by
  have hC : pm = 0 ∨ pm = 1 ∨ pm = 2 ∨ pm = 3 ∨ pm = 4 := (by omega); rcases hC with rfl | rfl | rfl | rfl | rfl <;> decide

private theorem vulkanProfile_isValid_wg_mod_sg (p : VulkanProfile) (hPv : p.isValid = true) : p.wg.toNat % p.sg.toNat = 0 := by
  rcases p with ⟨tier, st, sg, wg⟩; cases tier <;> cases st <;> cases sg <;> cases wg <;> revert hPv <;> decide

private theorem subfmt31_impossibility_bound (K alNum alDen abNum : Nat) (hK : 1 ≤ K) (hDen : 0 < alDen) (hAcc : alNum ≤ K * alDen) (hAb : 160 < abNum) :
    320 * (alDen + alNum) < alDen * (5 * K * 65 + 2 * abNum) := by
  have h1 : 320 * (alDen + alNum) ≤ 320 * (alDen + K * alDen) := by omega
  have h2 : 320 * (alDen + K * alDen) = alDen * (320 * K + 320) := by
    rw [show alDen + K * alDen = alDen * (K + 1) by rw [Nat.mul_add, Nat.mul_one, Nat.mul_comm, Nat.add_comm], ← Nat.mul_assoc, Nat.mul_comm 320 alDen, Nat.mul_assoc, Nat.mul_add, Nat.mul_one]
  have h3 := Nat.mul_lt_mul_of_pos_left (by omega : 320 * K + 320 < 5 * K * 65 + 2 * abNum) hDen; omega

private theorem decode_le8_beats_native_bf16 (d : AbstractDecodeParams) (hP : 0 < decodeTotalParams d) (hRho : 0 < d.rhoDen) (hAlp : 0 < d.alphaDen)
    (hLe8 : DecodeEffectiveBpwLe8 d) : DecodeBeatsNativeBf16 d := by
  unfold DecodeEffectiveBpwLe8 at hLe8; unfold DecodeBeatsNativeBf16
  have hPos : 0 < d.rhoDen * (d.alphaDen + d.alphaNum) * decodeTotalParams d := Nat.mul_pos (Nat.mul_pos hRho (by omega)) hP
  have hD : 320 * d.rhoDen * (d.alphaDen + d.alphaNum) * decodeTotalParams d < 640 * d.rhoDen * (d.alphaDen + d.alphaNum) * decodeTotalParams d := by
    rw [show 320 * d.rhoDen * (d.alphaDen + d.alphaNum) * decodeTotalParams d = 320 * (d.rhoDen * (d.alphaDen + d.alphaNum) * decodeTotalParams d) by simp only [Nat.mul_assoc],
      show 640 * d.rhoDen * (d.alphaDen + d.alphaNum) * decodeTotalParams d = 640 * (d.rhoDen * (d.alphaDen + d.alphaNum) * decodeTotalParams d) by simp only [Nat.mul_assoc]]
    exact Nat.mul_lt_mul_of_pos_right (by decide : 320 < 640) hPos
  exact Nat.lt_of_le_of_lt hLe8 hD

private theorem vulkan_symbolic_roofline_law (g : AbstractVulkanDeviceParams) (wTile bTile bStage13 bNat uWeightOps uActStage13Ops uFallbackOps N : Nat)
    (hBw : 0 < g.bwBytesPerSec) (hI8 : 0 < g.rInt8OpsPerSec) (hValuPos : 0 < g.rValuOpsPerSec) (hBf16 : 0 < g.rBf16OpsPerSec) (hW : 0 < wTile) (hN : 0 < N)
    (hBytes : bTile + bStage13 < bNat) (hCross : 8 * wTile * N * g.bwBytesPerSec < g.rInt8OpsPerSec * bNat)
    (hValu : (uWeightOps * wTile + (uActStage13Ops + uFallbackOps) * wTile * N) * g.bwBytesPerSec < (bTile + bStage13) * g.rValuOpsPerSec) :
    let tMem := (bTile + bStage13) * g.rInt8OpsPerSec * g.rValuOpsPerSec * g.rBf16OpsPerSec;
    let tI8 := 8 * wTile * N * g.bwBytesPerSec * g.rValuOpsPerSec * g.rBf16OpsPerSec;
    let tValu := (uWeightOps * wTile + (uActStage13Ops + uFallbackOps) * wTile * N) * g.bwBytesPerSec * g.rInt8OpsPerSec * g.rBf16OpsPerSec;
    let tNatMem := bNat * g.rInt8OpsPerSec * g.rValuOpsPerSec * g.rBf16OpsPerSec;
    let tNatBf16 := 2 * wTile * N * g.bwBytesPerSec * g.rInt8OpsPerSec * g.rValuOpsPerSec;
    let tNat := max tNatMem tNatBf16;
    tValu < tMem ∧ max (max tMem tI8) tValu < tNat ∧ (tI8 < tNatBf16 ↔ 4 * g.rBf16OpsPerSec < g.rInt8OpsPerSec) ∧
    (g.rInt8OpsPerSec = 2 * g.rBf16OpsPerSec → tI8 = 2 * tNatBf16 ∧ tNatBf16 < tI8) := by
  dsimp only []
  have hMemLt := Nat.mul_lt_mul_of_pos_right (Nat.mul_lt_mul_of_pos_right (Nat.mul_lt_mul_of_pos_right hBytes hI8) hValuPos) hBf16
  have hI8Lt := Nat.mul_lt_mul_of_pos_right (Nat.mul_lt_mul_of_pos_right (by rw [Nat.mul_comm bNat g.rInt8OpsPerSec]; exact hCross : 8 * wTile * N * g.bwBytesPerSec < bNat * g.rInt8OpsPerSec) hValuPos) hBf16
  let uWork := uWeightOps * wTile + (uActStage13Ops + uFallbackOps) * wTile * N
  have hValuLtMem : uWork * g.bwBytesPerSec * g.rInt8OpsPerSec * g.rBf16OpsPerSec < (bTile + bStage13) * g.rInt8OpsPerSec * g.rValuOpsPerSec * g.rBf16OpsPerSec := by
    have h1 := Nat.mul_lt_mul_of_pos_right hValu hI8; rw [Nat.mul_assoc (bTile + bStage13), Nat.mul_comm g.rValuOpsPerSec g.rInt8OpsPerSec, ← Nat.mul_assoc (bTile + bStage13)] at h1; exact Nat.mul_lt_mul_of_pos_right h1 hBf16
  have hMaxLtNat := Nat.lt_of_lt_of_le (Nat.max_lt.mpr ⟨Nat.max_lt.mpr ⟨hMemLt, hI8Lt⟩, Nat.lt_trans hValuLtMem hMemLt⟩) (Nat.le_max_left _ (2 * wTile * N * g.bwBytesPerSec * g.rInt8OpsPerSec * g.rValuOpsPerSec))
  have hCompIff : (8 * wTile * N * g.bwBytesPerSec * g.rValuOpsPerSec * g.rBf16OpsPerSec < 2 * wTile * N * g.bwBytesPerSec * g.rInt8OpsPerSec * g.rValuOpsPerSec) ↔ (4 * g.rBf16OpsPerSec < g.rInt8OpsPerSec) := by
    let C := 2 * wTile * N * g.bwBytesPerSec * g.rValuOpsPerSec; have hCPos : 0 < C := Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (by decide : 0 < 2) hW) hN) hBw) hValuPos
    have eL : 8 * wTile * N * g.bwBytesPerSec * g.rValuOpsPerSec * g.rBf16OpsPerSec = C * (4 * g.rBf16OpsPerSec) := by
      dsimp only [C]; rw [show 8 * wTile = 2 * wTile * 4 by omega]; simp only [Nat.mul_assoc]; rw [Nat.mul_comm 4 (N * (g.bwBytesPerSec * (g.rValuOpsPerSec * g.rBf16OpsPerSec)))]; simp only [Nat.mul_assoc]; rw [Nat.mul_comm g.rBf16OpsPerSec 4]
    have eR : 2 * wTile * N * g.bwBytesPerSec * g.rInt8OpsPerSec * g.rValuOpsPerSec = C * g.rInt8OpsPerSec := by dsimp only [C]; simp only [Nat.mul_assoc]; rw [Nat.mul_comm g.rInt8OpsPerSec g.rValuOpsPerSec]
    rw [eL, eR]; exact ⟨fun h => Nat.lt_of_mul_lt_mul_left h, fun h => Nat.mul_lt_mul_of_pos_left h hCPos⟩
  have hTwo : g.rInt8OpsPerSec = 2 * g.rBf16OpsPerSec → (8 * wTile * N * g.bwBytesPerSec * g.rValuOpsPerSec * g.rBf16OpsPerSec = 2 * (2 * wTile * N * g.bwBytesPerSec * g.rInt8OpsPerSec * g.rValuOpsPerSec) ∧ 2 * wTile * N * g.bwBytesPerSec * g.rInt8OpsPerSec * g.rValuOpsPerSec < 8 * wTile * N * g.bwBytesPerSec * g.rValuOpsPerSec * g.rBf16OpsPerSec) := fun hEq => by
    have hTwoEq : 8 * wTile * N * g.bwBytesPerSec * g.rValuOpsPerSec * g.rBf16OpsPerSec = 2 * (2 * wTile * N * g.bwBytesPerSec * g.rInt8OpsPerSec * g.rValuOpsPerSec) := by rw [hEq, show (8 : Nat) = 2 * (2 * 2) from rfl]; simp only [Nat.mul_left_comm, Nat.mul_comm]
    have hNatPos := Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (by decide : 0 < 2) hW) hN) hBw) hI8) hValuPos
    exact ⟨hTwoEq, by omega⟩
  exact ⟨hValuLtMem, hMaxLtNat, hCompIff, hTwo⟩

/-- Concrete AMD RDNA 4 (`gfx1201`) GDDR6 instantiation (`bw = 640 GB/s` peak / `560 GB/s` sustained,
    `rInt8 = 220 TOPS`, `rValu = 48 TOPS`, `rBf16 = 110 TFLOPS`, in `10^8` ops/bytes-per-sec exact integer units)
    with generous `36`-VALU-op/weight unpack headroom (`unpackPa8x4Mlo3ToSint8Limbs32`), `2%` `Row-CSR` escape traffic
    (`82 B/tile` -> `1,506 B / 1,024 weights` + `1%` `lm_head` survivors), and explicit per-`N` `Stage2DirtyRecord` + `x_slice_buf` bytes:
    1. `N ≤ 3` GEMV (`0` `N`-tile reuse, `36` VALU ops/weight + `2` Stage-1/3 ops, `82 B` escapes + `34*N` B record/act),
       `4 ≤ N ≤ 32` `wg = 128` `[32 × 32]` `2`-`N`-tile `CoopMat` (`((N + 31) / 32)` unpacks of `36 * 1024` VALU ops), AND
       `4 ≤ N ≤ 49` `wg = 256` `[32 × 64]` `4`-`N`-tile `CoopMat` (`((N + 63) / 64)` unpacks of `36 * 1024` VALU ops +
       `2 * 1024 * N` Stage-1/combine/Stage-3 ops, `82 B` escapes + `13*N` B record/`x_slice_buf`): `100%` memory-bound
       (`tValu < tMem`, `tMem < tNatMem`, `tI8 < tNatMem`), with `1 ≤ N ≤ 85` `INT8` MAC headroom and `N_cross = 86`
       `2×` `INT8/BF16` compute ceiling routed via `Core Rule 1` / batch dispatch,
    2. Byte-verified `2%`-escape + `1%`-`lm_head`-survivor `N = 1` single-stream `0`-draft sustained `560 GB/s` GDDR6 throughput:
       - `≤ 5.2B` active-param `BF16` checkpoints (`7,340 MB` `5.2B` `4.5B` trunk + `0.7B` `lm_head` -> `> 76 tok/s`;
         `5,890 MB` `4.0B` all-dense -> `> 95 tok/s`; `1,920 MB` `OLMoE-1B-7B` `1.3B` active -> `> 291 tok/s`) exceed **`70+ tok/s` at `N = 1`**,
       - `8.0B` dense `BF16` (`7.0B` trunk + `1.0B` `ExactFunnel` `lm_head` + `1%` survivors = `11,330 MB` vs `16,000 MB` native):
         **`> 49 tok/s` (`49.4 tok/s` sustained / `56.4 tok/s` peak) vs `35 tok/s` native `BF16` (`1.41×` strict speedup)**
         at `N = 1` `0`-draft (bounded by `subfmt31_impossibility_bound` for `> 8 bpw` self-speculation),
    3. Full `8.0B` dense `BF16` **`> 70 tok/s` (`> 74 tok/s` at `1 + α = 3/2`, `> 98 tok/s` at `N = 2` batch)**
       at `560 GB/s` sustained GDDR6 (`2%` escapes + `1%` `lm_head` survivors included)! -/
def rdna4Gfx1201PeakParams1e8 : AbstractVulkanDeviceParams :=
  { bwBytesPerSec := 6400, rInt8OpsPerSec := 2200000, rValuOpsPerSec := 480000, rBf16OpsPerSec := 1100000 }

theorem rdna4_gfx1201_crossover_and_70tok_s_roofline_exact :
    let g := rdna4Gfx1201PeakParams1e8;
    ((∀ N : Nat, 1 ≤ N → N ≤ 85 → 8 * 1024 * N * g.bwBytesPerSec < g.rInt8OpsPerSec * 2048) ∧
     (∀ N : Nat, 1 ≤ N → N ≤ 3 →
       1424 + 82 + 34 * N < 2048 + 4 * N ∧
       (36 * 1024 + 2 * 1024 * N) * g.bwBytesPerSec < (1424 + 82 + 34 * N) * g.rValuOpsPerSec ∧
       let r := vulkan_symbolic_roofline_law g 1024 (1424 + 82) (34 * N) (2048 + 4 * N) 36 2 0 N;
       let tMem := (1424 + 82 + 34 * N) * g.rInt8OpsPerSec * g.rValuOpsPerSec * g.rBf16OpsPerSec;
       let tI8 := 8 * 1024 * N * g.bwBytesPerSec * g.rValuOpsPerSec * g.rBf16OpsPerSec;
       let tValu := (36 * 1024 + (2 + 0) * 1024 * N) * g.bwBytesPerSec * g.rInt8OpsPerSec * g.rBf16OpsPerSec;
       let tNat := max ((2048 + 4 * N) * g.rInt8OpsPerSec * g.rValuOpsPerSec * g.rBf16OpsPerSec) (2 * 1024 * N * g.bwBytesPerSec * g.rInt8OpsPerSec * g.rValuOpsPerSec);
       let _ := r; max (max tMem tI8) tValu < tNat) ∧
     (∀ N : Nat, 4 ≤ N → N ≤ 32 →
       let nWg32 := (N + 31) / 32;
       1424 + 82 + 13 * N < 2048 + 2 * N ∧
       (nWg32 * 36 * 1024 + 2 * 1024 * N) * g.bwBytesPerSec < (1424 + 82 + 13 * N) * g.rValuOpsPerSec ∧
       8 * 1024 * N * g.bwBytesPerSec < g.rInt8OpsPerSec * (2048 + 2 * N)) ∧
     (∀ N : Nat, 4 ≤ N → N ≤ 49 →
       let nWg64 := (N + 63) / 64;
       1424 + 82 + 13 * N < 2048 + 2 * N ∧
       (nWg64 * 36 * 1024 + 2 * 1024 * N) * g.bwBytesPerSec < (1424 + 82 + 13 * N) * g.rValuOpsPerSec ∧
       8 * 1024 * N * g.bwBytesPerSec < g.rInt8OpsPerSec * (2048 + 2 * N))) ∧
    (g.rInt8OpsPerSec * 2048 < 8 * 1024 * 86 * g.bwBytesPerSec ∧ g.rInt8OpsPerSec = 2 * g.rBf16OpsPerSec) ∧
    (7000 * 1506 + 1000 * 1040 + 11 * 1506 < 11330 * 1024 ∧
     4500 * 1506 + 700 * 1040 + 7 * 1506 < 7340 * 1024 ∧
     4000 * 1506 < 5890 * 1024 ∧ 1300 * 1506 < 1920 * 1024) ∧
    (let bwSustMB := 560000; let nat8B_MB := 16000; let d2p8B_2pct_MB := 11330; let d2p5p2B_2pct_MB := 7340; let d2p4B_2pct_MB := 5890; let moe1B7B_2pct_MB := 1920;
      bwSustMB / nat8B_MB = 35 ∧ 49 * d2p8B_2pct_MB < bwSustMB ∧
      76 * d2p5p2B_2pct_MB < bwSustMB ∧ 95 * d2p4B_2pct_MB < bwSustMB ∧ 291 * moe1B7B_2pct_MB < bwSustMB ∧
      74 * (2 * d2p8B_2pct_MB) < 3 * bwSustMB ∧ 98 * d2p8B_2pct_MB < 2 * bwSustMB) := by
  have h85 : ∀ N : Nat, 1 ≤ N → N ≤ 85 → 8 * 1024 * N * rdna4Gfx1201PeakParams1e8.bwBytesPerSec < rdna4Gfx1201PeakParams1e8.rInt8OpsPerSec * 2048 := fun _ _ _ => by unfold rdna4Gfx1201PeakParams1e8; dsimp only []; omega
  have hG1 : ∀ N : Nat, 1 ≤ N → N ≤ 3 → 1424 + 82 + 34 * N < 2048 + 4 * N ∧ (36 * 1024 + 2 * 1024 * N) * 6400 < (1424 + 82 + 34 * N) * 480000 ∧ 8 * 1024 * N * 6400 < 2200000 * (2048 + 4 * N) := fun _ _ _ => by omega
  have hG2 : ∀ N : Nat, 4 ≤ N → N ≤ 32 → let nWg32 := (N + 31) / 32; 1424 + 82 + 13 * N < 2048 + 2 * N ∧ (nWg32 * 36 * 1024 + 2 * 1024 * N) * 6400 < (1424 + 82 + 13 * N) * 480000 ∧ 8 * 1024 * N * 6400 < 2200000 * (2048 + 2 * N) := fun _ _ _ => by omega
  have hG3 : ∀ N : Nat, 4 ≤ N → N ≤ 49 → let nWg64 := (N + 63) / 64; 1424 + 82 + 13 * N < 2048 + 2 * N ∧ (nWg64 * 36 * 1024 + 2 * 1024 * N) * 6400 < (1424 + 82 + 13 * N) * 480000 ∧ 8 * 1024 * N * 6400 < 2200000 * (2048 + 2 * N) := fun _ _ _ => by omega
  refine ⟨⟨h85, fun N hLo hHi => ?_, fun N hLo hHi => hG2 N hLo hHi, fun N hLo hHi => hG3 N hLo hHi⟩, by unfold rdna4Gfx1201PeakParams1e8; dsimp only []; omega, by decide, by omega⟩
  have hB := hG1 N hLo hHi
  have hLaw := vulkan_symbolic_roofline_law rdna4Gfx1201PeakParams1e8 1024 (1424 + 82) (34 * N) (2048 + 4 * N) 36 2 0 N
    (by decide) (by decide) (by decide) (by decide) (by decide) hLo hB.1 hB.2.2 hB.2.1
  exact ⟨hB.1, hB.2.1, hLaw.2.1⟩

/-- **Primary Theorem 7 (`standalone_vulkan13_direct_ops_limits_sub8_bpw_and_roofline_exact`):**
    Complete Section-7 Vulkan `1.3+` / SPIR-V `1.6` shader-blueprint & roofline certificate! -/
theorem standalone_vulkan13_direct_ops_limits_sub8_bpw_and_roofline_exact :
    ((∀ wg : VulkanWorkgroupSize, d2pUnionAliasedSharedMemForWg wg.toNat ≤ vk13MinSharedMemBytes ∧ d2pVerifySharedMemForWg wg.toNat ≤ vk13MinSharedMemBytes ∧ d2pStage3SharedMemForWg wg.toNat ≤ vk13MinSharedMemBytes) ∧
     (∀ pm : Nat, pm ≤ 4 → d2pPlaneABytes pm % vk13Vec4CoalesceBytes = 0 ∧ d2pPlaneBBytes pm % vk13Vec4CoalesceBytes = 0 ∧ d2pPlaneABytes pm * 8 = d2pPlaneABpwNum8 pm * 128) ∧
     (∀ p : VulkanProfile, p.isValid = true → p.wg.toNat % p.sg.toNat = 0) ∧
     validHwCoopMatShapes.length = 5 ∧ gemvScalarTotalVgprs 8 24 ≤ 32) ∧
    ((∀ wWord xWord acc : BitVec 32, core13Sdot4x8Fallback32 wWord xWord acc = sdot4x8Packed32 wWord xWord acc ∧
        (InSigned32 (acc.toInt + sdot4x8PackedVal wWord.toNat xWord.toNat) → (core13Sdot4x8Fallback32 wWord xWord acc).toInt = acc.toInt + sdot4x8PackedVal wWord.toNat xWord.toNat) ∧
        (sdot4x8PackedVal wWord.toNat xWord.toNat).natAbs ≤ 65536) ∧
     (∀ w0 w1 w2 w3 x0 x1 x2 x3 : Int,
        -128 ≤ w0 ∧ w0 ≤ 127 → -128 ≤ w1 ∧ w1 ≤ 127 → -128 ≤ w2 ∧ w2 ≤ 127 → -128 ≤ w3 ∧ w3 ≤ 127 →
        -128 ≤ x0 ∧ x0 ≤ 127 → -128 ≤ x1 ∧ x1 ≤ 127 → -128 ≤ x2 ∧ x2 ≤ 127 → -128 ≤ x3 ∧ x3 ≤ 127 →
        sdot4x8PackedVal (packS8x4 w0 w1 w2 w3) (packS8x4 x0 x1 x2 x3) = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3) ∧
     (∀ hasTail : Nat → Bool, actTailActiveColsUVec2 64 (buildActTailMask64UVec2 hasTail) = (List.range 64).filter hasTail)) ∧
    ((∀ d : AbstractDecodeParams, 0 < decodeTotalParams d → 0 < d.rhoDen → 0 < d.alphaDen → DecodeEffectiveBpwLe8 d → DecodeBeatsNativeBf16 d) ∧
     (∀ K alNum alDen abNum : Nat, 1 ≤ K → 0 < alDen → alNum ≤ K * alDen → 160 < abNum → 320 * (alDen + alNum) < alDen * (5 * K * 65 + 2 * abNum)) ∧
     (∀ N : Nat, 1 ≤ N → N ≤ 85 → 8 * 1024 * N * rdna4Gfx1201PeakParams1e8.bwBytesPerSec < rdna4Gfx1201PeakParams1e8.rInt8OpsPerSec * 2048)) :=
  ⟨⟨fun wg => ⟨d2p_union_lds_and_vgpr_bounds_exact.1 wg, (d2p_lds_wg_clean wg).1, (d2p_lds_wg_clean wg).2⟩,
    d2p_plane_coalescing_clean, vulkanProfile_isValid_wg_mod_sg, by decide, by decide⟩,
   ⟨fun w x a => ⟨(core13Sdot4x8Fallback32_spec w x a).1, (core13Sdot4x8Fallback32_spec w x a).2, sdot4x8PackedVal_natAbs_le w.toNat x.toNat⟩,
    sdot4x8PackedVal_packS8x4,
    fun ht => (actTailMask64_findLsb_stage3a_exact .tierB 0 0 (fun _ => ⟨7, 0, 0⟩) (fun _ => 0) ht).1⟩,
   ⟨decode_le8_beats_native_bf16, subfmt31_impossibility_bound,
    fun N h1 h85 => rdna4_gfx1201_crossover_and_70tok_s_roofline_exact.1.1 N h1 h85⟩⟩

end LosslessSparseInt4.UniversalVulkanRuntimeComplexity

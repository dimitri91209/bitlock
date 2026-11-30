/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  LosslessSparseInt4.Rdna4RuntimeAndSubformats
  ============================================
  Pure `Init`-only Lean `4.35.0` integration module unifying the four RDNA 4
  (`gfx1201`) runtime and subformat verification submodules (`195` exported theorems:
  `20` Primary + `175` Supporting):

    1. `LosslessSparseInt4.Rdna4PackedFloatUnpack` (`4` Primary + `17` Supporting):
       Packed `2x16`-bit SWAR `BF16` / `FP16` vector unpacking (`subfmt 22`/`23`),
       `clz32` subnormal row prescaling (`2^8` `BF16` / `2^10` `FP16`), `FP32` row
       scale exponent recovery (`(sc_b >>> 23) - 91`), and full-`2^32` NaN-safe
       `FP32 -> BF16` Round-to-Nearest-Even (`RNE`).
    2. `LosslessSparseInt4.Rdna4SubformatsAndFunnel` (`4` Primary + `14` Supporting):
       `8`-octave `3`-bit exponent-delta direct Matrix-Core tiles (`subfmt 22..25`:
       `BF16`, `FP16`, `FP32`, `FP8 E4M3`), `12`-octave `FP16` `code14` tile bijection
       (`subfmt 19`), `ExactFunnel` (`subfmt 7`) `clz32` variable-width residual
       bijection + `u8` `blk_len_m1` block-tail metadata compression + physical-tail
       `Plane-B` preservation + overflow-free `BitVec 64` `Pass-3` `BFP24` products,
       and generalized multi-dtype `Plane-A` (`maxM in {2, 6}`, unified `EXP8_16`
       `exp_bias = 141`) + `FP64` `u8` `-257` block-length bijection + `StickySuperAccI128`
       `64 x 64 -> 128` `Pass-3` product exactness (`funnel_multidtype_plane_a_and_fp64_lpb7_exact`).
    3. `LosslessSparseInt4.Rdna4VdotAndFloatTrees` (`8` Primary + `122` Supporting):
       Exact `FP32` pre-quantized products (`BF16 x {INT8, UINT8, GPTQ, NVFP4 E2M1}`),
       non-contracted IEEE-754 pairwise and `p8_seq32_w4seq` reduction trees (`0` FMA /
       reassociation divergence), Wave32 `V_DOT + permlanex16 == 16x16 WMMA` and
       half-wave `8`-column `V_DOT` / masked-`WMMA` column-`0` equivalence,
       `OlmoeExperts` per-stage `BF16` RNE equivalence with self-resetting HIP-Graph
       atomic counters, cyclic `StaggerU` `blk64` bijection + `MT128` 4-wave
       uniformity + pre-`WMMA` `NAT_CSR` `wt_s8` patch + slot-ordered `FP32 -> BF16`
       combine (`TORCH_STAGE_RNE`), and `30`-bit signed dynamic sticky `i32`
       (`StickyAccI32`) overflow-free accumulation + single-final-RNE equivalence.
    4. `LosslessSparseInt4.Rdna4ConvIm2colEquivalence` (`4` Primary + `22` Supporting):
       Exact branchless one-step `u32` reciprocal division/modulo (`divmod_u32_mul_hi_one_step_exact`
       and hardware `BitVec 32` / `BitVec 64` `bv32_divmod_mul_hi_one_step_exact`),
       grouped `3D` convolution (`Conv3d`, subsuming `Conv1d` and `Conv2d`) equivalence
       with zero-padded `im2col` + row-major `2D` `GEMM` + bijective `NHWC <-> NCHW`
       transpose (`conv3d_im2col_gemm_transpose_exact_equivalence`, including identical
       `List.ofFn` reduction order for non-associative floats), and non-overlapping
       `patch_embed` strict in-bounds `1:1` spatial partition (`conv3d_patch_embed_non_overlapping_in_bounds`).

  Imports all four submodule namespaces (`20` primary theorems + `175` supporting
  theorems) and re-exports core primary and supporting theorems under `LosslessSparseInt4`.

  Used by:
    - `LosslessSparseInt4` root library and `LosslessSparseInt4.AxiomAudit`

  Calls:
    - `LosslessSparseInt4.Rdna4PackedFloatUnpack`
    - `LosslessSparseInt4.Rdna4SubformatsAndFunnel`
    - `LosslessSparseInt4.Rdna4VdotAndFloatTrees`
    - `LosslessSparseInt4.Rdna4ConvIm2colEquivalence`
-/

import LosslessSparseInt4.Rdna4PackedFloatUnpack
import LosslessSparseInt4.Rdna4SubformatsAndFunnel
import LosslessSparseInt4.Rdna4VdotAndFloatTrees
import LosslessSparseInt4.Rdna4ConvIm2colEquivalence

namespace LosslessSparseInt4

-- Re-export Module 8A (`Rdna4PackedFloatUnpack`) primary & key supporting theorems
export Rdna4PackedFloatUnpack (
  rdna4_swar_packed_bf16_pair_unpack_exact
  rdna4_swar_packed_fp16_pair_unpack_exact
  rdna4_subnormal_row_prescale_and_fp16_bias91_exact
  rdna4_f32_bits_to_bf16_rne_exact
  swar_guard_exp_sub_exact
  vPermB32_unpack_byte_pair
  clz32_subnormal_prescale_exact
  subfmt21PackSm_and_128_shl8
)

-- Re-export Module 8B (`Rdna4SubformatsAndFunnel`) primary & key supporting theorems
export Rdna4SubformatsAndFunnel (
  eight_octave_de3_tile_bijection_and_byte_bounds
  fp16_twelve_octave_code14_bijection_exact
  funnel_int8_clz_variable_residual_and_u8_block_tail_exact
  funnel_multidtype_plane_a_and_fp64_lpb7_exact
  eight_octave_canonical_formats_valid
  eight_octave_tile_byte_bounds_exact
  packEightOctaveSmDeSplit_bijection
  packEightOctaveFp16Slices_bijection
  packEightOctaveFp32Slices_bijection
  eight_octave_swar_guard_exp_exact
  fp16Code14_slice_bijection
  funnel_canonical_formats_valid
  funnel_gen_canonical_formats_valid
  bv64OfSigned_mul_eq
  mulU64U64ToU128_exact
)

-- Re-export Module 8C (`Rdna4VdotAndFloatTrees`) primary & key supporting theorems
export Rdna4VdotAndFloatTrees (
  bf16_act_prequant_weight_product_fits_fp32_exact
  noncontracted_pairwise_tree_schedule_deterministic_exact
  rdna4_wave32_vdot_permlanex16_eq_wmma_col0_exact
  moe_stage_bf16_rne_and_self_resetting_counter_exact
  rdna4_halfwave_8col_vdot_eq_masked_wmma_col0
  p8_seq32_w4seq_schedule_deterministic_exact
  rdna4_cyclic_staggeru_prewmma_csr_and_moe_fp32_combine_exact
  rdna4_sticky_acc_i32_no_overflow_and_single_final_rne_exact
  encodeExactFp32FromInt_exact
  fp32_24bit_endpoint_exact
  dotN_natAbs_bound
  ldsAlltreeGpuLoop_eq_reduceAllTree
  b64Seq4AlltreeGpuExec_eq_ref
  b64256W8TreeGpuExec_eq_ref
  permlanex16_0x76543210_0xFEDCBA98_exact
  unpackByteSigned_pack4
  unpackNibbleSigned_pack8
  roundF32BitsToBf16U16_finite_eq_fp32ToBf16RneBits
  roundF32BitsToBf16U16_idempotent_all_bf16
  roundF32BitsToBf16_compose_exact
  gpuSwigluRolledLoopBf16_eq_gpuSwigluStageRne
  gpuSwigluStageRne_eq_pytorchRefSwigluBf16
  runReplayPrefix_invariant
  wrapBlk64_eq_mod
  wrapBlk64Fin_bijection
  wrapBlk64_pow2_eq_and
  mt128_wave_uniformity
  subfmt21_low_etop_zero_outliers
  subfmt21_nat_csr_outlier_implies_eTop_ge_15
  wtTile_coord_bijection
  patchWtS8Pair_spec
  patchWtS8Tile_exact
  patchWtS8TileList_exact
  gpuCombineFp32TorchStageRne_eq_pytorch_active
  gpuCombineFp32TorchStageRne_eq_pytorch_ieee
  combineFp32_valid_nonNegZero_and_guards
  stickyShr_neg
  stickyShrU32_eq_stickyShr
  stickyShr32_eq_stickyShr
  sticky_acc_i32_sum_no_overflow
  sticky_acc_i32_from_sig64_compact_bound
  natCtz_spec
  stickyAccI32Canonicalize_spec
  stickyAccI32Canonical_unique
  rneGridIndex_mul_scale
  rneU32_qRne_eq_rneGridIndex
  rneU32Exp2ToIeeeBits_shiftLeft_eq
  sticky_acc_i32_guard_bits_and_double_rounding_immunity
  stickyAccI32Merge_no_overflow_and_canonical
  stickyAccI32Merge_dyadic_order_independent
  unpackBf16AndF16ToStickyI32_exact
  gpuCombineStickyI32TorchStageRne_exact
)

-- Re-export Module 8D (`Rdna4ConvIm2colEquivalence`) primary & supporting theorems
export Rdna4ConvIm2colEquivalence (
  divmod_u32_mul_hi_one_step_exact
  bv32_divmod_mul_hi_one_step_exact
  conv3d_im2col_gemm_transpose_exact_equivalence
  conv3d_patch_embed_non_overlapping_in_bounds
  divmodRecipCoeff_eq_cases
  divmodRecipCoeff_lt
  divmodRecipCoeff_mul_bounds
  nat_divmod_unique
  bv32DivmodRecipCoeff_toNat
  bv32MulHi_toNat
  encode2D_decode2D_bijection
  encode3D_decode3D_bijection
  decode4D_bijection_and_divmod_chain
  coordInBounds_iff_unsigned_bv32
  conv3d_weight_row_major_5d_eq_2d
  im2colCol_access_in_bounds
  nhwcToNchw_bijection
  flatten_ofFn_ofFn
  finSum_mul_split
  finSum_eq_list_foldl
  conv3d_ordered_term_list_eq_im2col_gemm_list
  conv3d_ordered_reduction_eq_nhwc_to_nchw
  conv3d_nhwc_1group_eq
  conv3d_subsumes_conv1d_exact
  conv3d_subsumes_conv2d_exact
  patchEmbedAxis_in_bounds_and_bijection
)

end LosslessSparseInt4

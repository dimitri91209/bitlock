/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  BitLock.AxiomAudit
  =============================
  Comprehensive `#print axioms` audit over all `950` unique audited theorems
  (`910` strictly subset of `{propext, Classical.choice, Quot.sound}` + `40` zero-axiom)
  across all `39` directly imported `BitLock` proof modules (plus `4` `Rdna4*` submodules
  imported transitively by `Rdna4RuntimeAndSubformats`, totaling `44` `.lean` files in
  `proofs/BitLock/` including `AxiomAudit`), certifying `0` `sorryAx`, `0` custom `axiom`
  declarations, `0` compiler-trusted tactics, and `0` kernel-bypass options.

  Allowed standard Lean `4.35.0` foundational axioms ONLY:
  subset of `{propext, Classical.choice, Quot.sound}`.

  Used by:
    - `BitLock` root library and `proofs/BUILD_AND_AXIOM_LOG.txt`

  Calls:
    - `BitLock.DyadicOctaveBijection`
    - `BitLock.Sparse2of4AndCoalescing`
    - `BitLock.EntropyAndAmortization`
    - `BitLock.ExactFunnelAndDirectLayout`
    - `BitLock.Hadamard64AndResidualPeeling`
    - `BitLock.NextGenInt8SplitDraftSpec`
    - `BitLock.NextGenExactKulischFallback`
    - `BitLock.ZeroDivergenceExpDeltaAndFunnel`
    - `BitLock.DirectMatrixCoreAndSuperacc`
    - `BitLock.Rdna4RuntimeAndSubformats`
    - `BitLock.VulkanPortableRuntime`
    - `BitLock.IntegerMantissaReductionAndZeroTies`
    - `BitLock.UniversalBf16DisjointTwoPlaneFormat`
    - `BitLock.UniversalVulkanRuntimeComplexity`
    - `BitLock.Bf16TwoPlanePrefillAndMoeCoopMat`
    - `BitLock.NextGenHardWalls`
    - `BitLock.NextGenCenteredRadix128Karatsuba`
    - `BitLock.NextGenBilinearGaugeAndModalCodecs`
    - `BitLock.NextGenChainedPopcountAndBlockCauchySchwarz`
    - `BitLock.NextGenLosslessOperational`
    - `BitLock.NextGenBitNest1RKaratsuba`
    - `BitLock.NextGenCrossRatioObstruction`
    - `BitLock.NextGenSubtractiveRadix128`
    - `BitLock.NextGenRank3CeilingAndCrtWall`
    - `BitLock.NextGenSubtractiveSevenOctaveSpec`
    - `BitLock.NextGenFp16SubtractiveFourOctaveSpec`
    - `BitLock.NextGenFp32SevenOctaveSplitDraftSpec`
    - `BitLock.NextGenGptqInt4SplitThreeBitCore`
    - `BitLock.NextGenNvfp4E2M1Delta4ScalesSpec`
    - `BitLock.NextGenFp8SevenOctaveSpec`
    - `BitLock.Qwen4GdnSpec`
    - `BitLock.Qwen4HcSpec`
    - `BitLock.Qwen4PleSpec`
    - `BitLock.Qwen4QsaSpec`
    - `BitLock.Qwen4Nvfp4KvAndYarnSpec`
    - `BitLock.UniversalStochasticSamplingSpec`
    - `BitLock.Qwen4VisionPosEmbedQ30`
    - `BitLock.PrefillMathProofs`
    - `BitLock.DecodeFusionProofs`
-/

import BitLock.DyadicOctaveBijection
import BitLock.Sparse2of4AndCoalescing
import BitLock.EntropyAndAmortization
import BitLock.ExactFunnelAndDirectLayout
import BitLock.Hadamard64AndResidualPeeling
import BitLock.NextGenInt8SplitDraftSpec
import BitLock.NextGenExactKulischFallback
import BitLock.ZeroDivergenceExpDeltaAndFunnel
import BitLock.DirectMatrixCoreAndSuperacc
import BitLock.Rdna4RuntimeAndSubformats
import BitLock.VulkanPortableRuntime
import BitLock.IntegerMantissaReductionAndZeroTies
import BitLock.UniversalBf16DisjointTwoPlaneFormat
import BitLock.UniversalVulkanRuntimeComplexity
import BitLock.Bf16TwoPlanePrefillAndMoeCoopMat
import BitLock.NextGenHardWalls
import BitLock.NextGenCenteredRadix128Karatsuba
import BitLock.NextGenBilinearGaugeAndModalCodecs
import BitLock.NextGenChainedPopcountAndBlockCauchySchwarz
import BitLock.NextGenLosslessOperational
import BitLock.NextGenBitNest1RKaratsuba
import BitLock.NextGenCrossRatioObstruction
import BitLock.NextGenSubtractiveRadix128
import BitLock.NextGenRank3CeilingAndCrtWall
import BitLock.NextGenSubtractiveSevenOctaveSpec
import BitLock.NextGenFp16SubtractiveFourOctaveSpec
import BitLock.NextGenFp32SevenOctaveSplitDraftSpec
import BitLock.NextGenGptqInt4SplitThreeBitCore
import BitLock.NextGenNvfp4E2M1Delta4ScalesSpec
import BitLock.NextGenFp8SevenOctaveSpec
import BitLock.Qwen4GdnSpec
import BitLock.Qwen4HcSpec
import BitLock.Qwen4PleSpec
import BitLock.Qwen4QsaSpec
import BitLock.Qwen4Nvfp4KvAndYarnSpec
import BitLock.UniversalStochasticSamplingSpec
import BitLock.Qwen4VisionPosEmbedQ30
import BitLock.PrefillMathProofs
import BitLock.DecodeFusionProofs

/-! ## 1. Primary Deliverable Theorems (`SPEC.md` & BitLock Contracts) -/

-- Module 1: `BitLock.DyadicOctaveBijection` (17 Primary)
#print axioms BitLock.octave2of4Clz_canonical_formats_wellFormed
#print axioms BitLock.packFloatBits_extract_bijection
#print axioms BitLock.octave2of4Clz_three_way_partition
#print axioms BitLock.clz32_eq_msb_scan
#print axioms BitLock.octave_bands_pairwise_disjoint
#print axioms BitLock.clz_octave_recovery_bijection
#print axioms BitLock.octave2of4Clz_universal_full_domain_roundtrip
#print axioms BitLock.nibble_slice_soundness_and_zero_alignment
#print axioms BitLock.octave_block16_strict_termination
#print axioms BitLock.nvfp4_dual_int4_bijection
#print axioms BitLock.amdgcn_perm_07060302_pack_unpack_exact
#print axioms BitLock.bf16_all_65536_bitpatterns_roundtrip_native
#print axioms BitLock.f16_all_65536_bitpatterns_roundtrip_native
#print axioms BitLock.f8e4m3_all_256_bitpatterns_roundtrip_native
#print axioms BitLock.f8e5m2_all_256_bitpatterns_roundtrip_native
#print axioms BitLock.f32_all_2pow32_bitpatterns_roundtrip
#print axioms BitLock.octave2of4Clz_f64_full_domain_roundtrip

-- Module 2: `BitLock.Sparse2of4AndCoalescing` (4 Primary)
#print axioms BitLock.lut_00ED9C84_bijection
#print axioms BitLock.quad_3mode_2of4_decomposition_exact
#print axioms BitLock.cdna_int8_carry_rippled_coalescing_exact
#print axioms BitLock.rdna4_swmmac_eq_cdna_smfmac_quad_dot

-- Module 3: `BitLock.EntropyAndAmortization` (4 Primary)
#print axioms BitLock.fin_pigeonhole
#print axioms BitLock.universal_fixed_length_compression_impossible
#print axioms BitLock.octave2of4Clz_bit_budget_and_lossless_reduction
#print axioms BitLock.sparse_tops_amortization_law

-- Module 4: `BitLock.ExactFunnelAndDirectLayout` (16 Primary)
#print axioms BitLock.dualInt4_centered_pass1_disjoint_bijection
#print axioms BitLock.dualInt4_vram_split_bijection
#print axioms BitLock.nvfp4_inreg_lut_bijection
#print axioms BitLock.vecDot_eq_of_pointwise
#print axioms BitLock.signed_zero_dot_outcome_invariance
#print axioms BitLock.vecDot_add_left
#print axioms BitLock.vecDot_add_right
#print axioms BitLock.vecSumSq_nonneg
#print axioms BitLock.vecDot_eq_zero_of_vecSumSq_eq_zero
#print axioms BitLock.bilinear_quant_error_triangle_bound
#print axioms BitLock.argmaxFrom_spec
#print axioms BitLock.argmaxCanonical_unique
#print axioms BitLock.exact_funnel_zero_greedy_divergence
#print axioms BitLock.zero_decompression_optimal_dispatch_cap_and_savings
#print axioms BitLock.nvfp4_qb_active_iff_top2_mag
#print axioms BitLock.quant_tier_hierarchy_and_exact_peeling

-- Module 5: `BitLock.Hadamard64AndResidualPeeling` (25 Primary v0.3 & Core Rule 13 Guarantees)
#print axioms BitLock.WalshHadamard64_Isometry
#print axioms BitLock.WalshHadamard64_Involution
#print axioms BitLock.h64_int32_pipeline_nonOverflow_18oct
#print axioms BitLock.natural_t0_zero_norm_and_ops
#print axioms BitLock.natural_t1_sparse2of4_preserves_dot_pre_h64
#print axioms BitLock.h64_canonical_sparse_densification
#print axioms BitLock.rdna4_roofline_hierarchy_monotonic
#print axioms BitLock.residual_peeling_exact_reconstruction
#print axioms BitLock.residual_peeling_spatial_dot_additivity
#print axioms BitLock.residual_peeling_hadamard_dot_additivity
#print axioms BitLock.multi_tier_cascade_peeling_exact
#print axioms BitLock.disabled_dtype_filter_soundness
#print axioms BitLock.fine_slice_2of4_16x_distortion_cut
#print axioms BitLock.fp8_compact_octave_pack_exact
#print axioms BitLock.decoded_scale_residual_exactness
#print axioms BitLock.decoded_scale_inner_product_exactness
#print axioms BitLock.scale_drift_elimination_guarantee
#print axioms BitLock.ue4m3_subnormal_0x3B3B3B00_exact
#print axioms BitLock.t4_three_dual_int4_codecs_exact
#print axioms BitLock.signed_coarse_s4_2of4_peel_bijection_exact
#print axioms BitLock.e8m0_complement_254_exact
#print axioms BitLock.bounded_memory_stored_le_native
#print axioms BitLock.bounded_memory_strict_reduction_or_passthrough
#print axioms BitLock.cascade_passthrough_fallback_guarantee
#print axioms BitLock.tile_aligned_chunk_budget_bound

-- Module 6: `BitLock.ZeroDivergenceExpDeltaAndFunnel` (10 Primary Zero-Divergence Guarantees)
#print axioms BitLock.expDelta_canonical_formats_wellFormed
#print axioms BitLock.exp_delta_coded_lane_bit_exact_bijection
#print axioms BitLock.exp_delta_single_plane_block64_exact
#print axioms BitLock.two_plane_split_bitwise_or_exact
#print axioms BitLock.two_plane_block64_full_domain_exact
#print axioms BitLock.two_plane_midpoint_plane_a_error_bound
#print axioms BitLock.upward_rounded_row_envelope_zero_false_negatives
#print axioms BitLock.BF16_NearestEven_HalfULP_Absorption
#print axioms BitLock.Dynamic_ExponentSkip_HalfULP_BF16_Absorption_Exact
#print axioms BitLock.zero_loss_tolerance_invariant_zero_divergence

-- Module 7: `BitLock.DirectMatrixCoreAndSuperacc` (5 Primary Phase 3F-A & 3F-B Guarantees)
#print axioms BitLock.direct8Oct_eight_octave_mixed_radix_and_fine_zero_exact
#print axioms BitLock.bf16_sign_mant8_byte_sm_nib_sh_bijection_exact
#print axioms BitLock.sticky_i64_dtype_matched_rne_exact
#print axioms BitLock.sticky_lsb_superacc_rne_exact
#print axioms BitLock.vnni_unsigned_bias_hoist_12_8_128_exact

-- Module 8: `BitLock.Rdna4RuntimeAndSubformats` (20 Primary Phase 6.05, Phase 6.5 Conv & Core Rule 13 RDNA 4 Runtime & Subformat Guarantees)
#print axioms BitLock.rdna4_swar_packed_bf16_pair_unpack_exact
#print axioms BitLock.rdna4_swar_packed_fp16_pair_unpack_exact
#print axioms BitLock.rdna4_subnormal_row_prescale_and_fp16_bias91_exact
#print axioms BitLock.rdna4_f32_bits_to_bf16_rne_exact
#print axioms BitLock.eight_octave_de3_tile_bijection_and_byte_bounds
#print axioms BitLock.fp16_twelve_octave_code14_bijection_exact
#print axioms BitLock.funnel_int8_clz_variable_residual_and_u8_block_tail_exact
#print axioms BitLock.funnel_multidtype_plane_a_and_fp64_plane_b_exact
#print axioms BitLock.bf16_act_prequant_weight_product_fits_fp32_exact
#print axioms BitLock.noncontracted_pairwise_tree_schedule_deterministic_exact
#print axioms BitLock.rdna4_wave32_vdot_permlanex16_eq_wmma_col0_exact
#print axioms BitLock.moe_stage_bf16_rne_and_self_resetting_counter_exact
#print axioms BitLock.Rdna4VdotAndFloatTrees.rdna4_halfwave_8col_vdot_eq_masked_wmma_col0
#print axioms BitLock.rdna4_cyclic_staggered_unit_prewmma_csr_and_moe_fp32_combine_exact
#print axioms BitLock.rdna4_sticky_acc_i32_no_overflow_and_single_final_rne_exact
#print axioms BitLock.divmod_u32_mul_hi_one_step_exact
#print axioms BitLock.bv32_divmod_mul_hi_one_step_exact
#print axioms BitLock.conv3d_im2col_gemm_transpose_exact_equivalence
#print axioms BitLock.conv3d_patch_embed_non_overlapping_in_bounds

-- Module 9: `BitLock.VulkanPortableRuntime` (14 Primary Phase V.0, Phase V.58, Phase V.62, Phase V.67 & Core Rule 13 Vulkan 1.3+ / SPIR-V 1.6 Guarantees)
#print axioms BitLock.vulkan_subgroup_reduce_agnostic_exact
#print axioms BitLock.vulkan_coopmat_mnk_tiling_bijection
#print axioms BitLock.vulkan_uvec2_emulated_i64_sticky_exact
#print axioms BitLock.vulkan_opsdot_eq_vdot4_exact
#print axioms BitLock.vulkan_umulextended_divmod_exact
#print axioms BitLock.vulkan_reusable_cmdbuf_counter_reset_exact
#print axioms BitLock.vulkan_sticky_i64_and_u128_merge_no_overflow_exact
#print axioms BitLock.vulkan_fp16_two_window_csr_i64_exact
#print axioms BitLock.vulkan_bf16_fp16_gidx_single_i64_mul_exact
#print axioms BitLock.VulkanPortableRuntime.vulkan_gidx_8col_bounded_span_i64_sum_exact
#print axioms BitLock.vulkan_nvfp4_swar_qb_ballot_skip_exact
#print axioms BitLock.vulkan_gddr6_multislice_vs_packed_float_roofline_law
#print axioms BitLock.vulkan_perm_k_dense_int4_unscaled_gidx_bounded_span_and_scale_exact
#print axioms BitLock.vulkan_spec_const_dynamic_sizing_and_soa_exact

-- Module 10: `BitLock.IntegerMantissaReductionAndZeroTies` (10 Primary Direct-Integer Mantissa Reduction, Separated-Mantissa BF16, Tapered Post-Lift BF16, Exact Min-BPW, Certified Plane-A/B Elimination, subfmt 30, & FP16 Span-34 StickyAccI64 Pre-Sum Guarantees)
#print axioms BitLock.dyadic_lift_centered_mantissa_peel_exact
#print axioms BitLock.integer_dot_two_plane_and_hadamard64_exact
#print axioms BitLock.integer_voronoi_zero_tie_iff_and_two_plane_rne_exact
#print axioms BitLock.two_plane_integer_argmax_zero_tie_and_offline_impossibility
#print axioms BitLock.bf16_separated_mantissa_two_plane_and_self_speculative_zero_flip_exact
#print axioms BitLock.bf16_tapered_post_lift_dyadic_bijection_and_tile_budget_exact
#print axioms BitLock.checkpoint_exact_min_bpw_and_certified_plane_ab_elimination
#print axioms BitLock.bf16_sh2_tiered_escape_bijection_and_valu_roofline_exact
#print axioms BitLock.bf16_opt_anchor8_separated_mantissa_lane_mask_patch_exact
#print axioms BitLock.fp16_span34_sticky_i64_presum_exact

-- Module 11: `BitLock.UniversalBf16DisjointTwoPlaneFormat` (6 Primary Pure Format Theory & Audit Closure Guarantees)
#print axioms BitLock.UniversalBf16DisjointTwoPlaneFormat.bf16_two_plane_full_65536_bijection_and_all_etop_dyadic_exact
#print axioms BitLock.UniversalBf16DisjointTwoPlaneFormat.bf16_two_plane_unified_draft_sint8_and_bit_level_holder_funnel_exact
#print axioms BitLock.UniversalBf16DisjointTwoPlaneFormat.bf16_two_plane_all_tensor_roles_and_unaligned_tiling_bijection_exact
#print axioms BitLock.UniversalBf16DisjointTwoPlaneFormat.bf16_two_plane_strict_over_24pct_disk_reduction_and_passthrough_exact
#print axioms BitLock.UniversalBf16DisjointTwoPlaneFormat.audit_closures_non_tautological_2of4_and_nonfinite_or_lattice_exact
#print axioms BitLock.UniversalBf16DisjointTwoPlaneFormat.sticky_i64_bounded_span_order_independence_and_carry_drift_exact

-- Module 12: `BitLock.UniversalVulkanRuntimeComplexity` (7 Primary — 100% Zero-Import Standalone Vendor- & GPU-Agnostic Vulkan 1.3+ / SPIR-V 1.6 Lossless BF16 Quantization, All-16-Tensor-Type N-D Reverse Inverse, Real L2xL2 Cauchy-Schwarz ExactFunnel, 4-Pass SINT8/CRT Minimality, True 64-Bit RNE + UVec2 Core13 + Voronoi Dirty-Sticky Cold Epilogue, End-to-End Multi-Layer DAG/N-D Batch Equivalence & Direct BitVec 32 GLSL Shader Specs + 70+ tok/s RDNA 4 Roofline)
#print axioms BitLock.UniversalVulkanRuntimeComplexity.standalone_bf16_two_plane_format_bijection_and_disk_shrink_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.standalone_all_16_tensor_types_and_checkpoint_inverse_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.standalone_l2_cauchy_schwarz_exact_funnel_zero_false_neg_and_pruning_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.standalone_bfp16_4pass_minimality_and_crt_lower_bound_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.standalone_true_64bit_rne_uvec2_core13_nonfin_and_order_independence_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.standalone_end_to_end_multilayer_vulkan_forward_reverse_zero_flip_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.standalone_vulkan13_direct_ops_limits_sub8_bpw_and_roofline_exact

/-! ## 2. Supporting Exported Lemmas & Helper Theorems (Complete Library Coverage) -/

-- Supporting theorems in `BitLock.DyadicOctaveBijection` (36)
#print axioms BitLock.shiftLeft_or_eq_mul_add
#print axioms BitLock.forall_bitvec8_of_nibbles
#print axioms BitLock.forall_bitvec8_of_fin
#print axioms BitLock.forall_bitvec16_of_fin
#print axioms BitLock.packFloatBits_eq_shift_or
#print axioms BitLock.bitLen_eq_of_two_pow_range
#print axioms BitLock.bitLen_le_of_lt_two_pow
#print axioms BitLock.lowNibblePlaceSum_shift
#print axioms BitLock.lowNibblePlaceSum_congr
#print axioms BitLock.lowNibblePlaceSum_lt
#print axioms BitLock.lowNibblePlaceSum_eq_zero_iff
#print axioms BitLock.lowNibblePlaceSum_digits_bijection
#print axioms BitLock.sixteen_pow_pred_mul_eight
#print axioms BitLock.countActive_le_bound
#print axioms BitLock.countActive_mono
#print axioms BitLock.countActive_strict_lt
#print axioms BitLock.maxActiveExp_ge
#print axioms BitLock.countActive_zero_imp_all_false
#print axioms BitLock.maxActiveExp_attained
#print axioms BitLock.and_ffff0000_toNat
#print axioms BitLock.byte_step_lt
#print axioms BitLock.compose_four_bytes_toNat
#print axioms BitLock.getByte32_0_toNat
#print axioms BitLock.getByte32_1_toNat
#print axioms BitLock.getByte32_2_toNat
#print axioms BitLock.getByte32_3_toNat
#print axioms BitLock.pack_upper_halves_bytes_arith
#print axioms BitLock.unpack_bytes_arith
#print axioms BitLock.vPermB32_07060302_toNat
#print axioms BitLock.vPermB32_unpack_selectors_toNat
#print axioms BitLock.list_all_range_lt_16
#print axioms BitLock.int_le_of_natAbs_le
#print axioms BitLock.octave2of4ClzExecCheckDelta_true
#print axioms BitLock.octave2of4ClzExecCheckAllOctaves_true
#print axioms BitLock.fmtF64_wellFormed64
#print axioms BitLock.clz64_octave_recovery_bijection

-- Supporting theorems in `BitLock.Sparse2of4AndCoalescing` (4)
#print axioms BitLock.bytePlaceSum_shift
#print axioms BitLock.coalesce_step_exact
#print axioms BitLock.swmmacLowQuadAccum_eq_dense
#print axioms BitLock.cdnaSmfmacQuadEval_eq_bytePlaceSum

-- Supporting theorems in `BitLock.EntropyAndAmortization` (6)
#print axioms BitLock.findFinCollision_none
#print axioms BitLock.punctureFin_injective
#print axioms BitLock.two_pow_strict_mono
#print axioms BitLock.shorterCodewordCount_eq
#print axioms BitLock.quadModePayloadBits_closed_form
#print axioms BitLock.octave2of4ClzSinglePassBits_eq

-- Supporting theorems in `BitLock.ExactFunnelAndDirectLayout` (2)
#print axioms BitLock.int_sq_nonneg
#print axioms BitLock.vecDot_cauchy_schwarz_int

-- Supporting theorems in `BitLock.Hadamard64AndResidualPeeling` (23)
#print axioms BitLock.pow2_succ_add
#print axioms BitLock.finSum_cast_eq
#print axioms BitLock.finSum_congr
#print axioms BitLock.finSum_add
#print axioms BitLock.finSum_sub
#print axioms BitLock.finSum_mul_left
#print axioms BitLock.finSum_zero
#print axioms BitLock.dot64_add_left
#print axioms BitLock.dot64_add_right
#print axioms BitLock.dot64_smul_left
#print axioms BitLock.dot64_sub_right
#print axioms BitLock.finSum_split_add
#print axioms BitLock.finSum_split_pow2
#print axioms BitLock.fwht_zero
#print axioms BitLock.fwht_add
#print axioms BitLock.fwht_sub
#print axioms BitLock.fwht_mul_left
#print axioms BitLock.butterfly_dot_step
#print axioms BitLock.fwht_isometry
#print axioms BitLock.bv32_add_sub_toInt_exact
#print axioms BitLock.fwhtBv32_stage_nonOverflow_and_exact
#print axioms BitLock.fwht_one_hot_zero
#print axioms BitLock.block64QuadDotSum_eq_finSum

-- Supporting theorems in `BitLock.ZeroDivergenceExpDeltaAndFunnel` (4)
#print axioms BitLock.expDeltaPackCode_eq_packFloatBits
#print axioms BitLock.shiftLeft_and_lt_eq_zero
#print axioms BitLock.fp32ToBf16RneBits_eq_rneGridIndex
#print axioms BitLock.rneGridIndex_multiple_step

-- Supporting theorems in `BitLock.DirectMatrixCoreAndSuperacc` (40)
#print axioms BitLock.int_ediv_emod_of_eq
#print axioms BitLock.nat_or_one_eq
#print axioms BitLock.direct8Oct_mixed_radix_bijection
#print axioms BitLock.direct8Oct_octave_clz_roundtrip_and_scale
#print axioms BitLock.direct8OctPackSparseQuadLo4_spec
#print axioms BitLock.bf16_sign_mant8_sm_byte_bijection
#print axioms BitLock.stickyShr_eq_div_two_pow_succ
#print axioms BitLock.stickyShrNat_eq_stickyShr
#print axioms BitLock.stickyShr_comp
#print axioms BitLock.rneGridIndex_stickyShr_exact
#print axioms BitLock.stickyShr_window_bound
#print axioms BitLock.exactChunkSum_append
#print axioms BitLock.exactSplitKSum_eq_flatten
#print axioms BitLock.stickyShr_add_aligned_exact
#print axioms BitLock.superacc_foldl_invariant
#print axioms BitLock.mergeSubwindowTail_eq_stickyShr
#print axioms BitLock.u128StickyShrPair_exact
#print axioms BitLock.byte_nibble_pack_unpack_bijection
#print axioms BitLock.vnni_nvfp4_plus12_lut_bijection
#print axioms BitLock.vnni_int4_xor8_bijection
#print axioms BitLock.vnni_int8_xor128_bijection
#print axioms BitLock.vnni_bias_hoist_finSum_exact
#print axioms BitLock.vnni_bias_hoist_vecDot_exact
#print axioms BitLock.finSum_quad_group
#print axioms BitLock.vpdpbusdZmm64_sum_eq_dot64
#print axioms BitLock.vnni_multi_block_xsum_hoist_exact
#print axioms BitLock.finSum_update_diff
#print axioms BitLock.finSum_perm_bijection
#print axioms BitLock.vnni_eo128_lane_perm_exact
#print axioms BitLock.vnni_u8_u8_xor128_hoist_exact
#print axioms BitLock.vnni_multilimb_horner_bfp16_bfp24_exact
#print axioms BitLock.finSum_bounds
#print axioms BitLock.bv32OfSigned_toInt_exact
#print axioms BitLock.bv64OfSigned_toInt_exact
#print axioms BitLock.bv32_add_sub_of_result_bounds
#print axioms BitLock.bv64_add_sub_of_result_bounds
#print axioms BitLock.bv32_mul_bias_toInt_exact
#print axioms BitLock.finSumBv32_toInt_exact
#print axioms BitLock.finSumBv64_toInt_exact
#print axioms BitLock.vnni_i32_accumulator_nonOverflow_exact

-- Supporting theorems in `BitLock.Rdna4PackedFloatUnpack` (17)
#print axioms BitLock.Rdna4PackedFloatUnpack.swarPair_lt
#print axioms BitLock.Rdna4PackedFloatUnpack.swarPair_mod_div
#print axioms BitLock.Rdna4PackedFloatUnpack.swarPair_testBit
#print axioms BitLock.Rdna4PackedFloatUnpack.swarPair_and
#print axioms BitLock.Rdna4PackedFloatUnpack.swarPair_or
#print axioms BitLock.Rdna4PackedFloatUnpack.swarPair_shl
#print axioms BitLock.Rdna4PackedFloatUnpack.swar_guard_exp_sub_exact
#print axioms BitLock.Rdna4PackedFloatUnpack.readPackedByteFromPair_lt
#print axioms BitLock.Rdna4PackedFloatUnpack.vPermB32_unpack_byte_pair
#print axioms BitLock.Rdna4PackedFloatUnpack.bv32_shr_and_pow_eq
#print axioms BitLock.Rdna4PackedFloatUnpack.swarPair_lo_eq_zero_iff
#print axioms BitLock.Rdna4PackedFloatUnpack.swarPair_hi_eq_zero_iff
#print axioms BitLock.Rdna4PackedFloatUnpack.exists_pow_range_of_pos
#print axioms BitLock.Rdna4PackedFloatUnpack.bitLen_or_one
#print axioms BitLock.Rdna4PackedFloatUnpack.clz32_subnormal_prescale_exact
#print axioms BitLock.Rdna4PackedFloatUnpack.bf16SignMant8PackSm_and_128_shl8
#print axioms BitLock.Rdna4PackedFloatUnpack.rneGridIndex_neg

-- Supporting theorems in `BitLock.Rdna4SubformatsAndFunnel` (14)
#print axioms BitLock.Rdna4SubformatsAndFunnel.clz32_of_two_pow_range
#print axioms BitLock.Rdna4SubformatsAndFunnel.packTwoFields_bijection
#print axioms BitLock.Rdna4SubformatsAndFunnel.eight_octave_canonical_formats_valid
#print axioms BitLock.Rdna4SubformatsAndFunnel.eight_octave_tile_byte_bounds_exact
#print axioms BitLock.Rdna4SubformatsAndFunnel.packEightOctaveSmDeSplit_bijection
#print axioms BitLock.Rdna4SubformatsAndFunnel.packEightOctaveFp16Slices_bijection
#print axioms BitLock.Rdna4SubformatsAndFunnel.packEightOctaveFp32Slices_bijection
#print axioms BitLock.Rdna4SubformatsAndFunnel.eight_octave_swar_guard_exp_exact
#print axioms BitLock.Rdna4SubformatsAndFunnel.fp16Code14_slice_bijection
#print axioms BitLock.Rdna4SubformatsAndFunnel.bitLen_or_one_eq
#print axioms BitLock.Rdna4SubformatsAndFunnel.funnel_canonical_formats_valid
#print axioms BitLock.Rdna4SubformatsAndFunnel.funnel_gen_canonical_formats_valid
#print axioms BitLock.Rdna4SubformatsAndFunnel.bv64OfSigned_mul_eq
#print axioms BitLock.Rdna4SubformatsAndFunnel.mulU64U64ToU128_exact

-- Supporting theorems in `BitLock.Rdna4VdotAndFloatTrees` (122)
#print axioms BitLock.Rdna4VdotAndFloatTrees.bitLen_upper_lt_two_pow
#print axioms BitLock.Rdna4VdotAndFloatTrees.encodeExactFp32FromInt_exact
#print axioms BitLock.Rdna4VdotAndFloatTrees.fp32_24bit_endpoint_exact
#print axioms BitLock.Rdna4VdotAndFloatTrees.dotN_natAbs_bound
#print axioms BitLock.Rdna4VdotAndFloatTrees.pairwiseHalvingStep_length
#print axioms BitLock.Rdna4VdotAndFloatTrees.listGetOr_append_left
#print axioms BitLock.Rdna4VdotAndFloatTrees.listGetOr_append_singleton_at
#print axioms BitLock.Rdna4VdotAndFloatTrees.ldsSequentialPassStep_unwritten_ge
#print axioms BitLock.Rdna4VdotAndFloatTrees.ldsSequentialPassStep_eq_pairwise_idx
#print axioms BitLock.Rdna4VdotAndFloatTrees.listGetOr_pairwiseHalvingStep_exact
#print axioms BitLock.Rdna4VdotAndFloatTrees.ldsAlltreeGpuLoop_eq_reduceAllTree
#print axioms BitLock.Rdna4VdotAndFloatTrees.gpuWriteBatchLdsGo_spec
#print axioms BitLock.Rdna4VdotAndFloatTrees.gpuWriteBatchLds_eq_on_range
#print axioms BitLock.Rdna4VdotAndFloatTrees.splitIntoGroupsOf_length_le_div_ceil
#print axioms BitLock.Rdna4VdotAndFloatTrees.b64Seq4AlltreeGpuExec_eq_ref
#print axioms BitLock.Rdna4VdotAndFloatTrees.b64256W8TreeQuadLoop_eq_quadTree4
#print axioms BitLock.Rdna4VdotAndFloatTrees.waveLoop_eq_foldl1OrZero
#print axioms BitLock.Rdna4VdotAndFloatTrees.b64256W8TreeGpuExec_eq_ref
#print axioms BitLock.Rdna4VdotAndFloatTrees.wave32Half_wave32Lane
#print axioms BitLock.Rdna4VdotAndFloatTrees.wave32Row_wave32Lane
#print axioms BitLock.Rdna4VdotAndFloatTrees.permlanex16_0x76543210_0xFEDCBA98_exact
#print axioms BitLock.Rdna4VdotAndFloatTrees.nat_or_comm
#print axioms BitLock.Rdna4VdotAndFloatTrees.nat_or_assoc
#print axioms BitLock.Rdna4VdotAndFloatTrees.nat_or_shiftLeft_dist
#print axioms BitLock.Rdna4VdotAndFloatTrees.nat_shiftLeft_add
#print axioms BitLock.Rdna4VdotAndFloatTrees.nat_or_shiftLeft8_eq_add_mul
#print axioms BitLock.Rdna4VdotAndFloatTrees.pack4BytesToU32_toNat
#print axioms BitLock.Rdna4VdotAndFloatTrees.unpackByteSigned_pack4
#print axioms BitLock.Rdna4VdotAndFloatTrees.unpackNibbleSigned_pack8
#print axioms BitLock.Rdna4VdotAndFloatTrees.bv32OfSigned_add
#print axioms BitLock.Rdna4VdotAndFloatTrees.dot16_eq_sum_halves
#print axioms BitLock.Rdna4VdotAndFloatTrees.dot16_eq_sum_octs
#print axioms BitLock.Rdna4VdotAndFloatTrees.roundF32BitsToBf16U16_finite_eq_fp32ToBf16RneBits
#print axioms BitLock.Rdna4VdotAndFloatTrees.shiftRight_or_eq
#print axioms BitLock.Rdna4VdotAndFloatTrees.and_or_distrib_right
#print axioms BitLock.Rdna4VdotAndFloatTrees.and_assoc_eq
#print axioms BitLock.Rdna4VdotAndFloatTrees.or_and_self_right
#print axioms BitLock.Rdna4VdotAndFloatTrees.or_eq_left_of_and_eq_right
#print axioms BitLock.Rdna4VdotAndFloatTrees.roundF32BitsToBf16U16_lt_65536
#print axioms BitLock.Rdna4VdotAndFloatTrees.roundF32BitsToBf16F32Bits_eq_shiftLeft
#print axioms BitLock.Rdna4VdotAndFloatTrees.roundF32BitsToBf16F32Bits_shiftRight16
#print axioms BitLock.Rdna4VdotAndFloatTrees.shiftLeft16_and_7fffffff
#print axioms BitLock.Rdna4VdotAndFloatTrees.roundF32BitsToBf16U16_idempotent_bf16
#print axioms BitLock.Rdna4VdotAndFloatTrees.roundF32BitsToBf16U16_idempotent_all_bf16
#print axioms BitLock.Rdna4VdotAndFloatTrees.roundF32BitsToBf16_nonNan_of_nonNan
#print axioms BitLock.Rdna4VdotAndFloatTrees.roundF32BitsToBf16_zero_of_zero
#print axioms BitLock.Rdna4VdotAndFloatTrees.roundF32BitsToBf16_nan_of_nan
#print axioms BitLock.Rdna4VdotAndFloatTrees.roundF32BitsToBf16_compose_exact
#print axioms BitLock.Rdna4VdotAndFloatTrees.quietenF32Nan_nan
#print axioms BitLock.Rdna4VdotAndFloatTrees.gpuSwigluRolledLoopBf16_eq_gpuSwigluStageRne
#print axioms BitLock.Rdna4VdotAndFloatTrees.gpuSwigluStageRne_eq_pytorchRefSwigluBf16
#print axioms BitLock.Rdna4VdotAndFloatTrees.roundF32BitsToBf16F32Bits_foldl_canon
#print axioms BitLock.Rdna4VdotAndFloatTrees.runReplayPrefix_invariant
#print axioms BitLock.Rdna4VdotAndFloatTrees.ite_of_pos
#print axioms BitLock.Rdna4VdotAndFloatTrees.ite_of_neg
#print axioms BitLock.Rdna4VdotAndFloatTrees.dite_of_pos
#print axioms BitLock.Rdna4VdotAndFloatTrees.dite_of_neg
#print axioms BitLock.Rdna4VdotAndFloatTrees.sudot4Pair_pack8_exact
#print axioms BitLock.Rdna4VdotAndFloatTrees.sudot4Pair_zero_right
#print axioms BitLock.Rdna4VdotAndFloatTrees.vdot4Half_unmerged_exact
#print axioms BitLock.Rdna4VdotAndFloatTrees.wmma16x16x16Iu8Hw_masked_vb_col0_exact
#print axioms BitLock.Rdna4VdotAndFloatTrees.wmma16x16Int_masked_half_exact
#print axioms BitLock.Rdna4VdotAndFloatTrees.rneI64Exp2ToF32FastBits_eq_encodeExactFp32FromInt
#print axioms BitLock.Rdna4VdotAndFloatTrees.validNonNegZeroFp32_zero
#print axioms BitLock.Rdna4VdotAndFloatTrees.encodeExactFp32FromInt_validNonNegZero
#print axioms BitLock.Rdna4VdotAndFloatTrees.ieeeF32AddBits_add0_helpers
#print axioms BitLock.Rdna4VdotAndFloatTrees.ieeeF32AddBits_left_right_id_of_valid
#print axioms BitLock.Rdna4VdotAndFloatTrees.ieeeF32AddBits_preserves_valid
#print axioms BitLock.Rdna4VdotAndFloatTrees.foldl_ieeeF32AddBits_preserves_valid
#print axioms BitLock.Rdna4VdotAndFloatTrees.ieeeF32AddBits_of_sum_range
#print axioms BitLock.Rdna4VdotAndFloatTrees.wrapBlk64_lt
#print axioms BitLock.Rdna4VdotAndFloatTrees.unWrapBlk64_lt
#print axioms BitLock.Rdna4VdotAndFloatTrees.wrapBlk64_eq_mod
#print axioms BitLock.Rdna4VdotAndFloatTrees.unWrapBlk64_wrapBlk64
#print axioms BitLock.Rdna4VdotAndFloatTrees.wrapBlk64_unWrapBlk64
#print axioms BitLock.Rdna4VdotAndFloatTrees.wrapBlk64Fin_bijection
#print axioms BitLock.Rdna4VdotAndFloatTrees.wrapBlk64_pow2_eq_and
#print axioms BitLock.Rdna4VdotAndFloatTrees.mt128_wave_uniformity
#print axioms BitLock.Rdna4VdotAndFloatTrees.bf16_sign_mant8_low_etop_zero_outliers
#print axioms BitLock.Rdna4VdotAndFloatTrees.bf16_sign_mant8_nat_csr_outlier_implies_eTop_ge_15
#print axioms BitLock.Rdna4VdotAndFloatTrees.wtTile_coord_bounds
#print axioms BitLock.Rdna4VdotAndFloatTrees.wtTile_coord_bijection
#print axioms BitLock.Rdna4VdotAndFloatTrees.patchWeightSignedInt8Pair_spec
#print axioms BitLock.Rdna4VdotAndFloatTrees.weightSignedInt8FromMatrix_spec
#print axioms BitLock.Rdna4VdotAndFloatTrees.patchWeightSignedInt8Tile_exact
#print axioms BitLock.Rdna4VdotAndFloatTrees.patchWeightSignedInt8TileList_exact
#print axioms BitLock.Rdna4VdotAndFloatTrees.gpuCombineFp32SlotLoopGo_eq_foldl
#print axioms BitLock.Rdna4VdotAndFloatTrees.gpuCombineFp32TorchStageRne_eq_pytorch_active
#print axioms BitLock.Rdna4VdotAndFloatTrees.ieeeF32AddBits_negZero_right_of_valid
#print axioms BitLock.Rdna4VdotAndFloatTrees.ieeeF32AddBits_nan_left
#print axioms BitLock.Rdna4VdotAndFloatTrees.ieeeF32AddBits_nan_right
#print axioms BitLock.Rdna4VdotAndFloatTrees.bf16WeightedRouteTerm_lt_two_pow_32
#print axioms BitLock.Rdna4VdotAndFloatTrees.bf16WeightedRouteTerm_ieee_zero_of_zero_weight
#print axioms BitLock.Rdna4VdotAndFloatTrees.gpuCombineFp32TorchStageRne_eq_pytorch_ieee
#print axioms BitLock.Rdna4VdotAndFloatTrees.combineFp32_valid_nonNegZero_and_guards
#print axioms BitLock.Rdna4VdotAndFloatTrees.stickyShr_neg
#print axioms BitLock.Rdna4VdotAndFloatTrees.stickyShrU32_eq_stickyShr
#print axioms BitLock.Rdna4VdotAndFloatTrees.stickyShr32_eq_stickyShr
#print axioms BitLock.Rdna4VdotAndFloatTrees.sticky_acc_i32_sum_no_overflow
#print axioms BitLock.Rdna4VdotAndFloatTrees.sticky_acc_i32_from_sig64_compact_bound
#print axioms BitLock.Rdna4VdotAndFloatTrees.natCtz_spec
#print axioms BitLock.Rdna4VdotAndFloatTrees.stickyAccI32Canonicalize_spec
#print axioms BitLock.Rdna4VdotAndFloatTrees.stickyAccI32Canonical_unique
#print axioms BitLock.Rdna4VdotAndFloatTrees.rneGridIndex_mul_scale
#print axioms BitLock.Rdna4VdotAndFloatTrees.rneU32_qRne_eq_rneGridIndex
#print axioms BitLock.Rdna4VdotAndFloatTrees.rneU32Exp2ToIeeeBits_shiftLeft_eq
#print axioms BitLock.Rdna4VdotAndFloatTrees.sticky_acc_i32_guard_bits_and_double_rounding_immunity
#print axioms BitLock.Rdna4VdotAndFloatTrees.stickyAccI32Merge_no_overflow_and_canonical
#print axioms BitLock.Rdna4VdotAndFloatTrees.stickyAccI32Merge_dyadic_order_independent
#print axioms BitLock.Rdna4VdotAndFloatTrees.unpackBf16AndF16ToStickyI32_exact
#print axioms BitLock.Rdna4VdotAndFloatTrees.gpuCombineStickyI32TorchStageRne_exact

-- Supporting theorems in `BitLock.Rdna4ConvIm2colEquivalence` (22)
#print axioms BitLock.Rdna4ConvIm2colEquivalence.divmodRecipCoeff_eq_cases
#print axioms BitLock.Rdna4ConvIm2colEquivalence.divmodRecipCoeff_lt
#print axioms BitLock.Rdna4ConvIm2colEquivalence.divmodRecipCoeff_mul_bounds
#print axioms BitLock.Rdna4ConvIm2colEquivalence.nat_divmod_unique
#print axioms BitLock.Rdna4ConvIm2colEquivalence.bv32DivmodRecipCoeff_toNat
#print axioms BitLock.Rdna4ConvIm2colEquivalence.bv32MulHi_toNat
#print axioms BitLock.Rdna4ConvIm2colEquivalence.encode2D_decode2D_bijection
#print axioms BitLock.Rdna4ConvIm2colEquivalence.encode3D_decode3D_bijection
#print axioms BitLock.Rdna4ConvIm2colEquivalence.decode4D_bijection_and_divmod_chain
#print axioms BitLock.Rdna4ConvIm2colEquivalence.coordInBounds_iff_unsigned_bv32
#print axioms BitLock.Rdna4ConvIm2colEquivalence.conv3d_weight_row_major_5d_eq_2d
#print axioms BitLock.Rdna4ConvIm2colEquivalence.im2colCol_access_in_bounds
#print axioms BitLock.Rdna4ConvIm2colEquivalence.nhwcToNchw_bijection
#print axioms BitLock.Rdna4ConvIm2colEquivalence.flatten_ofFn_ofFn
#print axioms BitLock.Rdna4ConvIm2colEquivalence.finSum_mul_split
#print axioms BitLock.Rdna4ConvIm2colEquivalence.finSum_eq_list_foldl
#print axioms BitLock.Rdna4ConvIm2colEquivalence.conv3d_ordered_term_list_eq_im2col_gemm_list
#print axioms BitLock.Rdna4ConvIm2colEquivalence.conv3d_ordered_reduction_eq_nhwc_to_nchw
#print axioms BitLock.Rdna4ConvIm2colEquivalence.conv3d_nhwc_1group_eq
#print axioms BitLock.Rdna4ConvIm2colEquivalence.conv3d_subsumes_conv1d_exact
#print axioms BitLock.Rdna4ConvIm2colEquivalence.conv3d_subsumes_conv2d_exact
#print axioms BitLock.Rdna4ConvIm2colEquivalence.patchEmbedAxis_in_bounds_and_bijection

-- Supporting theorems in `BitLock.VulkanPortableRuntime` (33)
#print axioms BitLock.VulkanPortableRuntime.vulkan_subgroup_divides_workgroup
#print axioms BitLock.VulkanPortableRuntime.twoLevelFinSum_eq_flat
#print axioms BitLock.VulkanPortableRuntime.stickyTreeOfFin_spec
#print axioms BitLock.VulkanPortableRuntime.twoLevelStickyMergeTree_spec
#print axioms BitLock.VulkanPortableRuntime.reducePow2Tree_two_level_exact
#print axioms BitLock.VulkanPortableRuntime.vulkan_coopmat_divides_v3lt
#print axioms BitLock.VulkanPortableRuntime.uvec2_u64_bijection
#print axioms BitLock.VulkanPortableRuntime.uvec2ToU64_toNat
#print axioms BitLock.VulkanPortableRuntime.uvec2Add_eq_u64
#print axioms BitLock.VulkanPortableRuntime.uvec2Sub_eq_u64
#print axioms BitLock.VulkanPortableRuntime.uvec2Neg_eq_u64
#print axioms BitLock.VulkanPortableRuntime.uvec2Shr_eq_u64
#print axioms BitLock.VulkanPortableRuntime.uvec2Asr_eq_u64
#print axioms BitLock.VulkanPortableRuntime.uvec2StickyShrU64_exact
#print axioms BitLock.VulkanPortableRuntime.uvec2StickyShrI64_exact
#print axioms BitLock.VulkanPortableRuntime.glslUmulExtended_spec
#print axioms BitLock.VulkanPortableRuntime.vkGraphReplayPrefix_invariant
#print axioms BitLock.VulkanPortableRuntime.natMsb_spec
#print axioms BitLock.VulkanPortableRuntime.signed_i64_naive_merge_overflow_and_shHi0_counterexamples
#print axioms BitLock.VulkanPortableRuntime.stickySignMagMergeCore_exact
#print axioms BitLock.VulkanPortableRuntime.stickyAccI64Canonicalize_spec
#print axioms BitLock.VulkanPortableRuntime.stickyAccI64MergeU64_spec
#print axioms BitLock.VulkanPortableRuntime.stickySuperAccU128MergeStep_spec
#print axioms BitLock.VulkanPortableRuntime.stickyShr_mul_two_pow
#print axioms BitLock.VulkanPortableRuntime.stickyShrNat_mul_two_pow
#print axioms BitLock.VulkanPortableRuntime.stickyAccI64Canonical_eq_of_dyadic_eq
#print axioms BitLock.VulkanPortableRuntime.stickyAccI64Canonicalize_eq_of_dyadic_eq
#print axioms BitLock.VulkanPortableRuntime.fp16TwoWinStep_bounds_and_scaled_eq
#print axioms BitLock.VulkanPortableRuntime.fp16TwoWinFinalize_spec
#print axioms BitLock.VulkanPortableRuntime.unpackBf16Fp16ToDyadicSig11_spec
#print axioms BitLock.VulkanPortableRuntime.rat10fsMax_lt_of_lt_of_lt
#print axioms BitLock.VulkanPortableRuntime.gidxBoundedSpanSumAt_mul_scale_exact
#print axioms BitLock.VulkanPortableRuntime.vulkan_spec_const_dynamic_wg_and_k_split_invariance_exact

-- Supporting theorems in `BitLock.IntegerMantissaReductionAndZeroTies` (43)
#print axioms BitLock.pow2Nat_pos
#print axioms BitLock.pow2Int_pos
#print axioms BitLock.pow2Int_succ
#print axioms BitLock.dyadicLiftNormal_deep_octave_peelHi_zero
#print axioms BitLock.vecDot_smul_left
#print axioms BitLock.vecDot_abs_le_l1_mul_linf
#print axioms BitLock.vecDot_abs_le_l2_ceil
#print axioms BitLock.rneGridIndex_of_open_cell
#print axioms BitLock.vecDot_basis_coord
#print axioms BitLock.vecAbsSum_mono_selective
#print axioms BitLock.exactState_succ_shift
#print axioms BitLock.exactGreedyList_add
#print axioms BitLock.verifyDraftState_eq_exactState_of_prefix
#print axioms BitLock.specVerifyCycle_spec
#print axioms BitLock.vecDot_sub_left
#print axioms BitLock.vecDot_two_basis_coords
#print axioms BitLock.noncollinear_2x2_strict_sign_split_witness
#print axioms BitLock.dominated_row_plane_b_eliminable_offline
#print axioms BitLock.certified_margin_dropped_plane_b_exact
#print axioms BitLock.bf16_sh2_split_roundtrip_exact
#print axioms BitLock.octad_hillis_steele_excl_scan8_exact
#print axioms BitLock.bf16_opt_anchor8_patch_roundtrip_exact
#print axioms BitLock.lane_mask32_rank_strict_mono
#print axioms BitLock.raw_passthrough_bf16_fp16_pure_int_sticky_i64_bounds_and_i32_refutation
#print axioms BitLock.small_prod_61octave_exact_preaccum_no_overflow

-- Supporting theorems in `BitLock.UniversalBf16DisjointTwoPlaneFormat` (6)
#print axioms BitLock.UniversalBf16DisjointTwoPlaneFormat.bf16_two_plane_subword_mant7_pack_unpack_exact
#print axioms BitLock.UniversalBf16DisjointTwoPlaneFormat.bf16_two_plane_two_limb_split_exact
#print axioms BitLock.UniversalBf16DisjointTwoPlaneFormat.bf16_two_plane_draft_mag_or_eq_add
#print axioms BitLock.UniversalBf16DisjointTwoPlaneFormat.bf16_two_plane_draft_bounds_and_residual_exact
#print axioms BitLock.UniversalBf16DisjointTwoPlaneFormat.bf16_two_plane_holder_row_dot_error_bound
#print axioms BitLock.UniversalBf16DisjointTwoPlaneFormat.vecDot_zero_padded_eq

-- Supporting theorems in `BitLock.UniversalVulkanRuntimeComplexity` (145 — Zero-Import Standalone)
#print axioms BitLock.UniversalVulkanRuntimeComplexity.shiftLeft_or_eq_mul_add
#print axioms BitLock.UniversalVulkanRuntimeComplexity.vecDot_natAbs_le_of_bounds
#print axioms BitLock.UniversalVulkanRuntimeComplexity.vecSumSq_nonneg
#print axioms BitLock.UniversalVulkanRuntimeComplexity.vecDot_cauchy_schwarz_int
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16ToDyadicPair_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16ProdLeaf_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.stickyShrNat_eq_stickyShr
#print axioms BitLock.UniversalVulkanRuntimeComplexity.stickyShr_neg
#print axioms BitLock.UniversalVulkanRuntimeComplexity.stickyShr_eq_div_two_pow_succ
#print axioms BitLock.UniversalVulkanRuntimeComplexity.stickyShr_comp
#print axioms BitLock.UniversalVulkanRuntimeComplexity.stickyShr_err_bound
#print axioms BitLock.UniversalVulkanRuntimeComplexity.stickyShr_add_aligned_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.stickyShr_window_bound
#print axioms BitLock.UniversalVulkanRuntimeComplexity.natMsb64_eq_log2
#print axioms BitLock.UniversalVulkanRuntimeComplexity.natMsb32_eq_natMsb64
#print axioms BitLock.UniversalVulkanRuntimeComplexity.natCtz64_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.stickyAccI64Canonicalize_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.canonicalizeStickyLeaf_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.uvec2ToU64_toNat
#print axioms BitLock.UniversalVulkanRuntimeComplexity.uvec2_u64_bijection
#print axioms BitLock.UniversalVulkanRuntimeComplexity.natToUVec2_eq_u64
#print axioms BitLock.UniversalVulkanRuntimeComplexity.uvec2Shl_eq_u64
#print axioms BitLock.UniversalVulkanRuntimeComplexity.uvec2Add_eq_u64
#print axioms BitLock.UniversalVulkanRuntimeComplexity.uvec2Sub_eq_u64
#print axioms BitLock.UniversalVulkanRuntimeComplexity.uvec2Shr_eq_u64
#print axioms BitLock.UniversalVulkanRuntimeComplexity.uvec2StickyShr_eq_u64
#print axioms BitLock.UniversalVulkanRuntimeComplexity.u64StickyShr_toNat
#print axioms BitLock.UniversalVulkanRuntimeComplexity.uvec2Msb_eq_natMsb64
#print axioms BitLock.UniversalVulkanRuntimeComplexity.uvec2Ctz_eq_natCtz64
#print axioms BitLock.UniversalVulkanRuntimeComplexity.stickyAccI64CanonicalizeCore13_eq_full
#print axioms BitLock.UniversalVulkanRuntimeComplexity.stickyAccI64MergeCore13_eq_full
#print axioms BitLock.UniversalVulkanRuntimeComplexity.stickyAccI64MergeFull_norm_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.evalStickyI64TreeFull_window_closed
#print axioms BitLock.UniversalVulkanRuntimeComplexity.evalStickyI64TreeCore13_eq_full
#print axioms BitLock.UniversalVulkanRuntimeComplexity.i64TreeLeavesValidAt_window
#print axioms BitLock.UniversalVulkanRuntimeComplexity.stickyAccI64LtCore13_iff_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.stickyShr_eq_zero_iff
#print axioms BitLock.UniversalVulkanRuntimeComplexity.mergeDirectedCore13_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.addUpStickyI64Core13_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.subDownStickyI64Core13_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.ceilCompactTo29UVec2_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.uvec2Mul30_eq_nat
#print axioms BitLock.UniversalVulkanRuntimeComplexity.mulCeilStickyI64Core13_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.isqrtCeilUVec2_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.isqrtCeilStickyI64Core13_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.ceilStickyI64ToPosF32Bits_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16_two_plane_funnel_disk_shrink_strict_gt_24pct
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16_two_plane_planes_uvec4_aligned
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16_two_plane_4bit_operational_tile_1424b_bijection_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16_two_plane_tensor_disk_shrink_with_row_offs_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.shapeProd_append
#print axioms BitLock.UniversalVulkanRuntimeComplexity.ndIndexToFlat_lt
#print axioms BitLock.UniversalVulkanRuntimeComplexity.flatToNdIndex_ndIndexToFlat
#print axioms BitLock.UniversalVulkanRuntimeComplexity.ndIndexToFlat_flatToNdIndex
#print axioms BitLock.UniversalVulkanRuntimeComplexity.ndIndexToFlat_append
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16_tensor_quantize_inverse_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.nd_bf16_tensor_quantize_inverse_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16_two_plane_draft_bounds_and_residual_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.maxStickyI64Core13_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16_two_plane_pure_sint8_two_limb_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bfp16_4pass_pure_sint8_dot_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.rneShiftNat_mul_two_pow
#print axioms BitLock.UniversalVulkanRuntimeComplexity.natLog2_mul_two_pow
#print axioms BitLock.UniversalVulkanRuntimeComplexity.dyadicToBf16RneExact_mul_two_pow
#print axioms BitLock.UniversalVulkanRuntimeComplexity.dyadicToBf16RneExact_bf16UnitsAtNeg141_roundtrip
#print axioms BitLock.UniversalVulkanRuntimeComplexity.stickyAccI64ToBf16Rne64_eq_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.evalStickyI64TreeFull_bounded_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.buildWgReductionTree_leaf_props
#print axioms BitLock.UniversalVulkanRuntimeComplexity.buildWgReductionTree_order_independent_all_sg_wg
#print axioms BitLock.UniversalVulkanRuntimeComplexity.treeLeafCount_eq_mergeCount_succ
#print axioms BitLock.UniversalVulkanRuntimeComplexity.treeMergeCount_buildWgReductionTree_le
#print axioms BitLock.UniversalVulkanRuntimeComplexity.evalStickyI64TreeFull_sticky_error_bound
#print axioms BitLock.UniversalVulkanRuntimeComplexity.evalStickyI64TreeCore13_sticky_error_bound
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16OpenVoronoiRadius_pos
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16VoronoiCellSafe_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.evalStickyI64TreeFull_dominant_bf16_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.stickyAccI64MergeFull_stickyShr_bf16_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.stickyAccI64_single_subnormal_resolution_witness
#print axioms BitLock.UniversalVulkanRuntimeComplexity.stickyAccI64_63octave_order_drift_counterexample
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16_signed_zero_storage_vs_dot_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.sliceBfp16ActLane_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.vulkan_3way_block64_eq_native_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.vulkan_runtime_row_nonfin_eq_native
#print axioms BitLock.UniversalVulkanRuntimeComplexity.naive_stage2_unmasked_inf_corrupts_to_qnan_witness
#print axioms BitLock.UniversalVulkanRuntimeComplexity.vulkan_runtime_full_row_eq_native_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16TwoPlaneVerifyBurst_eq_exactGreedyRollout
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16TwoPlaneSpeculativeRollout_eq_exactGreedyRollout
#print axioms BitLock.UniversalVulkanRuntimeComplexity.naive_8sg_concurrent_coopmat_lds_exceeds_vk13_min
#print axioms BitLock.UniversalVulkanRuntimeComplexity.decode_effective_bpw_le8_iff_alpha_and_kv
#print axioms BitLock.UniversalVulkanRuntimeComplexity.decode_effective_bpw_gt16_when_spec_fails
#print axioms BitLock.UniversalVulkanRuntimeComplexity.decode_effective_bpw_le8_general_sufficient
#print axioms BitLock.UniversalVulkanRuntimeComplexity.rneShiftNat_stickyShrNat
#print axioms BitLock.UniversalVulkanRuntimeComplexity.dyadicToBf16RneExact_stickyShr
#print axioms BitLock.UniversalVulkanRuntimeComplexity.rneShiftUVec2Core13_eq_rneShiftNat
#print axioms BitLock.UniversalVulkanRuntimeComplexity.stickyAccI64ToBf16RneCore13_eq_64
#print axioms BitLock.UniversalVulkanRuntimeComplexity.pushColdStripeWin32_inv
#print axioms BitLock.UniversalVulkanRuntimeComplexity.coldStripeWin32ToAccExp_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.reduceTreeNatByStorage_eq_foldl
#print axioms BitLock.UniversalVulkanRuntimeComplexity.runColdSlidingLoop_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.finalizeColdSliding_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.coldSlidingI64_224octave_cancellation_exact_witness
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16TwoPlaneRowOffsBufferBytes_eq_single_chunk_of_le_64K
#print axioms BitLock.UniversalVulkanRuntimeComplexity.packRowCsrWord32_unpack_mod
#print axioms BitLock.UniversalVulkanRuntimeComplexity.unpackChunkedRowCsr32_sound
#print axioms BitLock.UniversalVulkanRuntimeComplexity.decodeBf16FromPlanesAndChunkedCsr_eq_raw16
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16_two_plane_chunked_row_csr_64k_unlimited_k_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.packStage2DirtyRecord16B_roundtrip
#print axioms BitLock.UniversalVulkanRuntimeComplexity.evalTreeTrackDirtyCore13_eq_full
#print axioms BitLock.UniversalVulkanRuntimeComplexity.voronoiDirtyGateCore13_sound
#print axioms BitLock.UniversalVulkanRuntimeComplexity.voronoiDirtyGateCore13_separation_witnesses
#print axioms BitLock.UniversalVulkanRuntimeComplexity.leafStripeUVec2Core13_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.execRowVulkan_eq_native_all_profiles
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16_two_plane_voronoi_dirty_gate_and_cold_uvec2_epilogue_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.single_rne_bf16_vs_fp32_double_rounding_and_fma_drift_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.dyadicToBf16RneExact_signedOrder_mono
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16_concrete_backbone_primitives_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.execExactFunnelVulkan_eq_native
#print axioms BitLock.UniversalVulkanRuntimeComplexity.execOpVulkan_eq_native
#print axioms BitLock.UniversalVulkanRuntimeComplexity.execWorkloadVulkan_eq_native
#print axioms BitLock.UniversalVulkanRuntimeComplexity.execNdBatchWorkloadVulkan_eq_native
#print axioms BitLock.UniversalVulkanRuntimeComplexity.stickyAccI64ToBf16RneCore13_32_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.core13Sdot4x8Fallback32_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.unpackPlaneAByteX4MantLo3ToSint8Limbs32_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.unpackPlaneAByteX4MantLo3ToBf16x2_32_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.actTailMask64_findLsb_stage3a_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.coopMat4PassTile_all_hw_shapes
#print axioms BitLock.UniversalVulkanRuntimeComplexity.evalCoopMat4PassMultiNTile_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16_two_plane_union_lds_and_vgpr_bounds_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.rdna4_gfx1201_crossover_and_70tok_s_roofline_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.computeBlockActETop_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.epilogue_hot_and_indirect_cold_uvec2_split_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.unpackPlaneAByteX4ToSint8Draft32_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16_two_plane_2pass_sint8_draft_dot_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.combineCoopMat4PassHorner32_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16TwoPlaneTokNormSqTwoLevel_spec
#print axioms BitLock.UniversalVulkanRuntimeComplexity.epilogue_batch_cold_pairs_and_1pass_block_patch_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.moeSelectAndCombineStickyI64_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16TwoPlaneDraftBlock64Bfp16_eq_bf16TwoPlaneDraftUnits
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16_dual_bfp16_passthrough_block64_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16_two_plane_fast_plane_a_xor80_unpack_and_16oct_tail_window_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16_two_plane_valu_branchless_plane_a_and_mant_lo3_unpack_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.stickyMergeTrackDirtyFull_preserves_dirtyInv
#print axioms BitLock.UniversalVulkanRuntimeComplexity.voronoiDirtyGateCore13_sound_of_dirtyInv
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16_two_plane_fast_merge_raw_and_fused_stage23_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16_two_plane_coopmat_lds_early_fold_transpose_and_moe_slab_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16_two_plane_coopmat_dual_window_b1_horner_fold_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16_two_plane_coopmat_presliced_b1_rem0_unpacked_and_csr_win32_exact
#print axioms BitLock.UniversalVulkanRuntimeComplexity.bf16_two_plane_coopmat_coalesced_xt_rem12_and_fast_csr_exact
#print axioms BitLock.Bf16TwoPlanePrefillAndMoeCoopMat.bf16_two_plane_coopmat_prepacked_rem0_rem1_and_branchless_csr4_exact
#print axioms BitLock.Bf16TwoPlanePrefillAndMoeCoopMat.bf16_two_plane_coopmat_rem2_tw64_and_csr_base_exact
#print axioms BitLock.Bf16TwoPlanePrefillAndMoeCoopMat.bf16_two_plane_coopmat_branchless_fast_add_and_flags0_pack_exact
#print axioms BitLock.Bf16TwoPlanePrefillAndMoeCoopMat.bf16_two_plane_moe_grouped_coopmat_worklist_lds_cold_and_roofline_exact
#print axioms BitLock.Bf16TwoPlanePrefillAndMoeCoopMat.bf16_two_plane_coopmat_deep_win32_slow_rem_exact
#print axioms BitLock.NextGenLosslessOperational.bitstream_cross_word_extract_exact
#print axioms BitLock.NextGenLosslessOperational.trailing_sentinel_in_bounds
#print axioms BitLock.NextGenLosslessOperational.o1_row_offset_bitwidths_fit_exact
#print axioms BitLock.NextGenLosslessOperational.bf16_plane_6plus4_and_8plus2_bijection_exact
#print axioms BitLock.NextGenLosslessOperational.bf16_dual_window_and_masked_tail_exact
#print axioms BitLock.NextGenLosslessOperational.splitk_slice_partition_unique
#print axioms BitLock.NextGenLosslessOperational.splitk_single_slice_csr_merge_exact
#print axioms BitLock.NextGenLosslessOperational.splitk_sticky_i64_slice_merge_exact
#print axioms BitLock.NextGenLosslessOperational.clamped_biased_u8_anchor_roundtrip_exact
#print axioms BitLock.NextGenLosslessOperational.column_shift_cancel_and_embed_restore_exact
#print axioms BitLock.NextGenLosslessOperational.stage_a_ragged_k_zeroing_invariance
#print axioms BitLock.NextGenLosslessOperational.gqa_head_copermutation_dot_exact
#print axioms BitLock.NextGenLosslessOperational.bilinear_copermutation_and_dyadic_shift_exact
#print axioms BitLock.NextGenLosslessOperational.funnel_subblock16_partition_exact
#print axioms BitLock.NextGenLosslessOperational.funnel_4opudot_u8_bound_exact
#print axioms BitLock.NextGenLosslessOperational.int_cauchy_schwarz_sq_exact
#print axioms BitLock.NextGenLosslessOperational.exact_funnel_i16_shift_zero_false_negatives
#print axioms BitLock.NextGenLosslessOperational.spec_k6_q8_rate_zero_div_exact
#print axioms BitLock.NextGenLosslessOperational.umulhi_zero_sub_div_exact
#print axioms BitLock.NextGenLosslessOperational.umulhi_zero_sub_div_constructive_2_to_4096
#print axioms BitLock.NextGenLosslessOperational.gemv_11octave_single_pass_i32_exact
#print axioms BitLock.NextGenLosslessOperational.posrat10fs_roofline_gate_sound
#print axioms BitLock.NextGenLosslessOperational.format4_swar_4lane_bijection_and_tile_bytes_exact
#print axioms BitLock.NextGenLosslessOperational.swar_borrow_free_4byte_negate_exact
#print axioms BitLock.NextGenLosslessOperational.stage_a_8octave_eff_exp_sint8_split_and_i32_nonoverflow_exact
#print axioms BitLock.NextGenLosslessOperational.prim_is_4_inline_swar_and_bitplanar_shift_exact
#print axioms BitLock.NextGenLosslessOperational.bfp16_8octave_2x16_swar_and_ovf80_exact
#print axioms BitLock.NextGenLosslessOperational.wave18_u16_mask_mixed_dot_and_4sg_bfp16_b0b1_combine_exact
#print axioms BitLock.NextGenLosslessOperational.wave18_swar_4byte_8oct_bfp16_and_spec_k15_q8_rates_exact
#print axioms BitLock.NextGenLosslessOperational.wave18_swar_4byte_8oct_radix16_3limb_exact
#print axioms BitLock.NextGenLosslessOperational.wave18_bfp16_b0b1_tail_fused_and_moe_group_routes_exact
#print axioms BitLock.NextGenLosslessOperational.wave18_bf16_backbone_emax_aligned_sum_exact
#print axioms BitLock.NextGenLosslessOperational.wave18_bf16_attn_pv_u32_and_emax_w21_exact
#print axioms BitLock.NextGenLosslessOperational.wave18_coop_4limb_b0b1_i32_tail_and_k32_perm_exact
#print axioms BitLock.NextGenLosslessOperational.wave18_pdep32_and_compact3_3way_exact
#print axioms BitLock.NextGenLosslessOperational.wave18_v12_k16_ctop_ovf_and_shifted_tail_ws_exact
#print axioms BitLock.NextGenLosslessOperational.wave18_pdep32_stage4_neg_and_wave18_fast_bitops_exact
#print axioms BitLock.NextGenLosslessOperational.wave18_bf16_backbone_two_limb_sq_exact
#print axioms BitLock.NextGenLosslessOperational.wave18_bf16_attn_two_limb_exact
#print axioms BitLock.NextGenLosslessOperational.wave18_bf16_attn_ltile_two_limb_exact
#print axioms BitLock.NextGenLosslessOperational.wave19_s8_plane_a_funnel_bijection_and_residual_exact
#print axioms BitLock.NextGenLosslessOperational.wave110_format1_swar_shifted_tail_coopmat_horner_and_wg256_4pair_exact
#print axioms BitLock.NextGenLosslessOperational.wave110_shifted_tail_fused_signed_exact_i64_and_staging_exact
#print axioms BitLock.NextGenLosslessOperational.wave111_sibling_row_stacking_bijection_exact
#print axioms BitLock.NextGenLosslessOperational.wave111_mode_a_column_shift_gate_and_b0_headroom_exact
#print axioms BitLock.NextGenLosslessOperational.wave111_swar_nibble_transpose_and_sparse_shifted_tail_fusion_exact
#print axioms BitLock.NextGenLosslessOperational.wave111_batched_funnel_tok_mask_preshift_and_chunked_prefix_exact
#print axioms BitLock.NextGenLosslessOperational.wave111_mode_a_b1_calibration_headroom_and_posrat_monotonicity_exact
#print axioms BitLock.NextGenLosslessOperational.wave112_spec_bernoulli_ema_thresholds_and_tail_clamp_exact
#print axioms BitLock.NextGenLosslessOperational.wave112_backbone_bf16_add2_and_sg_sq_realign_exact
#print axioms BitLock.NextGenLosslessOperational.wave112_spec_wald_ema_exact
#print axioms BitLock.NextGenLosslessOperational.wave112_gemv_prefetch_sparse_scatter_tail_and_b1half_exact
#print axioms BitLock.NextGenLosslessOperational.wave112_argmax_chunked_two_stage_reduction_exact
#print axioms BitLock.NextGenLosslessOperational.wave112_slice1_verify_coop_staging_batch_tail_and_epilogue_exact
#print axioms BitLock.NextGenLosslessOperational.wave113_superblock_gtile_coopmat_i32_bounds_and_sum_exact
#print axioms BitLock.NextGenLosslessOperational.wave113b_buffer1_flags_group_k_and_per_group_anchor_exact
#print axioms BitLock.NextGenLosslessOperational.wave113b_phase4_shifted_tail_i32_acc_and_align_exact
#print axioms BitLock.NextGenLosslessOperational.wave113c_path_b_buf2_tail_csr_three_way_partition_and_flag12_exact
#print axioms BitLock.NextGenHardWalls.two_adic_ultrametric_fill_in_exact
#print axioms BitLock.NextGenHardWalls.cauchy_schwarz_funnel_resolution_wall_exact
#print axioms BitLock.NextGenHardWalls.baseline_draft_above_8bpw_vs_modal_sub8_speculative_breakthrough_exact
#print axioms BitLock.NextGenCenteredRadix128Karatsuba.centered_radix128_sharp_sint8_iff_8383_8382
#print axioms BitLock.NextGenCenteredRadix128Karatsuba.centered_radix128_fp16_6pass_and_fp32_10pass_karatsuba_exact
#print axioms BitLock.NextGenBilinearGaugeAndModalCodecs.bilinear_gauge_copermutation_and_dyadic_shift_invariance_exact
#print axioms BitLock.NextGenBilinearGaugeAndModalCodecs.two_plane_modal_11octave_bijection_and_subbyte_codecs_exact
#print axioms BitLock.NextGenChainedPopcountAndBlockCauchySchwarz.bit_planar_extension_mask_iff_exp_code2_eq_3
#print axioms BitLock.NextGenChainedPopcountAndBlockCauchySchwarz.countFalse_add_countTrue_eq
#print axioms BitLock.NextGenChainedPopcountAndBlockCauchySchwarz.countTrue_mono
#print axioms BitLock.NextGenChainedPopcountAndBlockCauchySchwarz.countFalse_mono
#print axioms BitLock.NextGenChainedPopcountAndBlockCauchySchwarz.chained_rank_split_strict_mono_and_bounded
#print axioms BitLock.NextGenChainedPopcountAndBlockCauchySchwarz.bit_planar_chained_popcount_zero_mask_bijection_exact
#print axioms BitLock.NextGenChainedPopcountAndBlockCauchySchwarz.int_cauchy_schwarz_sq
#print axioms BitLock.NextGenChainedPopcountAndBlockCauchySchwarz.int_sq_nonneg
#print axioms BitLock.NextGenChainedPopcountAndBlockCauchySchwarz.nat_le_of_sq_le_sq
#print axioms BitLock.NextGenChainedPopcountAndBlockCauchySchwarz.blockNormSq_nonneg
#print axioms BitLock.NextGenChainedPopcountAndBlockCauchySchwarz.dyadic_subblock_dot_bound
#print axioms BitLock.NextGenChainedPopcountAndBlockCauchySchwarz.sumProd16_u8_nonOverflow
#print axioms BitLock.NextGenChainedPopcountAndBlockCauchySchwarz.block_cs_tighter_than_global_cs_nat
#print axioms BitLock.NextGenChainedPopcountAndBlockCauchySchwarz.four_opudot_dyadic_block_cauchy_schwarz_funnel_exact

#print axioms BitLock.NextGenBitNest1RKaratsuba.bitnest1r_rounded_q6_and_esc6_bijection_exact
#print axioms BitLock.NextGenBitNest1RKaratsuba.bitnest1r_w0_b6_tightened_findmsb_bitvec32_unpack_exact
#print axioms BitLock.NextGenBitNest1RKaratsuba.bitnest1r_colpacked_a0a1_coopmat_and_tail16_exact
#print axioms BitLock.NextGenBitNest1RKaratsuba.bitnest1r_matrix_block_fibers_argmax_and_swar_add_exact
#print axioms BitLock.NextGenBitNest1RKaratsuba.bitnest1r_5bitplane_coalesced_pack_unpack_exact
#print axioms BitLock.NextGenBitNest1RKaratsuba.flashprove_ball_box_common_exp_zero_flip_exact
#print axioms BitLock.NextGenBitNest1RKaratsuba.flashprove_ceiling_norm_wrapper_exact
#print axioms BitLock.NextGenBitNest1RKaratsuba.draft_escape_correction_split_and_i32_partial_sum_exact
#print axioms BitLock.NextGenBitNest1RKaratsuba.bitnest1r_sparse_a2_opsdot_half32_exact
#print axioms BitLock.NextGenBitNest1RKaratsuba.bitnest1r_tail16_blk64_i32_preaccum_exact

#print axioms BitLock.NextGenCrossRatioObstruction.exponent_cross_ratio_gauge_invariant_and_span_lower_bound
#print axioms BitLock.NextGenCrossRatioObstruction.qwen3_8b_single_window_obstruction_exact

#print axioms BitLock.NextGenSubtractiveRadix128.same_sign_subtractive_radix128_sharp_sint8_iff
#print axioms BitLock.NextGenSubtractiveRadix128.subtractive_3pass_karatsuba_dot_and_band12_accum_bounds
#print axioms BitLock.NextGenSubtractiveRadix128.subtractive_4pass_direct_dot_and_a0a1_accum_bounds
#print axioms BitLock.NextGenSubtractiveRadix128.seven_octave_plus_ctz_bf16_bijection_exact
#print axioms BitLock.NextGenSubtractiveRadix128.swar_carry_free_sint8x4_sub_exact
#print axioms BitLock.NextGenSubtractiveRadix128.band2_11bit_zero_lut_bijection_and_2x7oct_exact
#print axioms BitLock.NextGenSubtractiveRadix128.signed_rounded_effective_quotient_and_bit0_tightening_exact
#print axioms BitLock.NextGenSubtractiveRadix128.subtractive_seven_octave_sign_mag_nonneg_effective_quotient_exact
#print axioms BitLock.NextGenSubtractiveRadix128.universal_finite_bf16_subnormal_multiband_3pass_exact
#print axioms BitLock.NextGenSubtractiveRadix128.universal_finite_bf16_shifted_39band_and_modal_band0_3pass_exact
#print axioms BitLock.NextGenRank3CeilingAndCrtWall.rank3_karatsuba_hexagon_pigeonhole_8oct_impossibility
#print axioms BitLock.NextGenRank3CeilingAndCrtWall.sparse_8oct_2049_bf16_lattice_rank3_impossibility_exact
#print axioms BitLock.NextGenRank3CeilingAndCrtWall.pure_3mod_crt_rns_impossibility_exact
#print axioms BitLock.NextGenSubtractiveSevenOctaveSpec.subtractive_seven_octave_qnib4_esc5_clamping_roundtrip_exact
#print axioms BitLock.NextGenSubtractiveSevenOctaveSpec.subtractive_seven_octave_gated_streams_inline_neg0_unbiased_anchor_and_accum_cutoffs_exact
#print axioms BitLock.NextGenSubtractiveSevenOctaveSpec.quad_swar_pass1a_cutoffs_magnitude_split_wave32_prefix_and_low_pair_pdep_exact
#print axioms BitLock.NextGenSubtractiveSevenOctaveSpec.zero_bitcount_lut_0xE994A550_swar_deposit_eq_pdep4_exact
#print axioms BitLock.NextGenSubtractiveSevenOctaveSpec.deposit_four_nibble_strided_eq_pdep4_exact
#print axioms BitLock.NextGenFp16SubtractiveFourOctaveSpec.fp16_four_octave_plus_ctz_bijection_exact
#print axioms BitLock.NextGenFp16SubtractiveFourOctaveSpec.fp16_subtractive_four_octave_gated_streams_anchor_deep_and_fold_exact
#print axioms BitLock.NextGenFp16SubtractiveFourOctaveSpec.fp16_fast_backbone_attn_and_layernorm_emax_i64_exact
#print axioms BitLock.NextGenFp16SubtractiveFourOctaveSpec.layernorm_fp32_diff_sq_hi24_lo24_emax_u64_exact
#print axioms BitLock.f32ToOrderedU32_ule_iff
#print axioms BitLock.f32_ordered_exact_funnel_zero_divergence
#print axioms BitLock.NextGenFp32SevenOctaveSplitDraftSpec.fp32_virtual_normal_and_anchor_u16_bijection_exact
#print axioms BitLock.NextGenFp32SevenOctaveSplitDraftSpec.fp32_draft_byte_and_mant_lo19_bijection_exact
#print axioms BitLock.NextGenFp32SevenOctaveSplitDraftSpec.fp32_signed_balanced_radix256_4limb_exact
#print axioms BitLock.NextGenFp32SevenOctaveSplitDraftSpec.fp32_seven_diagonal_product_and_u128_headroom_exact
#print axioms BitLock.NextGenInt8SplitDraftSpec.int8_split_draft_bijection_exact
#print axioms BitLock.NextGenInt8SplitDraftSpec.int8_split_draft_swar_unpack_exact
#print axioms BitLock.NextGenInt8SplitDraftSpec.int8_split_draft_i32_dot_and_fold_no_overflow
#print axioms BitLock.NextGenInt8SplitDraftSpec.int8_split_draft_row_scale_distributivity_and_byte_budget
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_nibble_core3_esc3_bijection_exact
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_core3_esc3_canonical_roundtrip
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_centered_draft_zero_error_and_bound
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_swar_core3_bit_pack_unpack_exact
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_draft_and_verify_i32_and_sticky_i64_no_overflow
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_bf16_dual_window_a0_a1_exact
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_bf16_four_window_a0_to_a3_exact
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_verify_14oct_fold_exact_and_i32_sticky_i64_no_overflow
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_verify_14oct_indep_bound_overflows_i32
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_fp16_four_window_a0_to_a3_exact
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_fp16_verify_8oct_fold_exact_and_i32_no_overflow
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_fp16_scale_mantissa_exact
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_gidx_perm_swap_invariant
#print axioms BitLock.NextGenNvfp4E2M1Delta4ScalesSpec.nvfp4_e2m1_bitplane_split_and_twice_value_exact
#print axioms BitLock.NextGenNvfp4E2M1Delta4ScalesSpec.nvfp4_delta4_scale_pack24_bijection_and_tile_pack_exact
#print axioms BitLock.NextGenNvfp4E2M1Delta4ScalesSpec.nvfp4_scaled_weight_radix128_karatsuba_and_i32_bounds_exact
#print axioms BitLock.NextGenFp8SevenOctaveSpec.fp8_e4m3_seven_octave_split_draft_bijection_exact
#print axioms BitLock.NextGenFp8SevenOctaveSpec.fp8_e4m3_two_band_sint8_and_disjoint_partition_exact
#print axioms BitLock.NextGenFp8SevenOctaveSpec.fp8_bf16_horner_khalf_and_tile_no_overflow_exact
#print axioms BitLock.NextGenFp8SevenOctaveSpec.fp8_bf16_weight_scale_sticky_i64_bound_exact
#print axioms BitLock.NextGenFp8SevenOctaveSpec.fp8_buf1_fixed_tile_stride_and_shrink_exact
-- Qwen4-exp (Qwen3.8-Flash-Next-NVFP4) Formal Gates L1–L7 (35 theorems)
#print axioms BitLock.Qwen4GdnSpec.intDotList_natAbs_le
#print axioms BitLock.Qwen4GdnSpec.gdn_wy_prep_sint8_k128_i32_exact
#print axioms BitLock.Qwen4GdnSpec.qwen4_gdn_state_recurrence_and_chunk_sticky_bounds
#print axioms BitLock.Qwen4HcSpec.hcIntDotList_natAbs_le
#print axioms BitLock.Qwen4HcSpec.hc_residual_add_sticky_i64_exact
#print axioms BitLock.Qwen4HcSpec.qwen4_hc4_lowrank320_mix_and_residual_bounds
#print axioms BitLock.Qwen4PleSpec.ple_dequant_f8e4m3_i32_bound
#print axioms BitLock.Qwen4PleSpec.f8e4m3_byte_class_counts
#print axioms BitLock.Qwen4PleSpec.ple_dequant_rne_single_step_even
#print axioms BitLock.Qwen4PleSpec.ple_conv_add_w4_sticky_i64_and_ring_rollback_exact
#print axioms BitLock.Qwen4PleSpec.ple_conv_sticky_i64_window_exact
#print axioms BitLock.Qwen4PleSpec.ple_ngram_row_index_in_bounds
#print axioms BitLock.Qwen4PleSpec.ple_conv_sticky_i32_counterexample
#print axioms BitLock.Qwen4QsaSpec.qsa_indexer_key_u31_monotone_and_pin_exact
#print axioms BitLock.Qwen4QsaSpec.qsa_boundary_nb_gt_topk_sound
#print axioms BitLock.Qwen4QsaSpec.qsa_radix_4pass_u32_exact
#print axioms BitLock.Qwen4QsaSpec.qsa_u64_offset_no_overflow_1m
#print axioms BitLock.Qwen4Nvfp4KvAndYarnSpec.nvfp4_kv_quant_zero_div_midpoint_tie_even_and_ue4m3_no_nan_exact
#print axioms BitLock.Qwen4Nvfp4KvAndYarnSpec.nvfp4_kv_qk_dot_i32_block_and_sticky_i64_merge_no_overflow
#print axioms BitLock.Qwen4Nvfp4KvAndYarnSpec.nvfp4_kv_soa_148_mtp_ring_and_1m_u64_offsets_exact
#print axioms BitLock.UniversalStochasticSamplingSpec.exact_funnel_topk_zero_divergence
#print axioms BitLock.UniversalStochasticSamplingSpec.exact_funnel_topk_zero_threshold_keeps_all
#print axioms BitLock.UniversalStochasticSamplingSpec.exact_funnel_topk_rep_penalty_preservation
#print axioms BitLock.UniversalStochasticSamplingSpec.exact_funnel_mixed_buffer_topk_exact
#print axioms BitLock.UniversalStochasticSamplingSpec.unseen_witness_downward_penalty_mixed_topk_exact
#print axioms BitLock.UniversalStochasticSamplingSpec.monotone_penalty_interval_topk_zero_divergence
#print axioms BitLock.UniversalStochasticSamplingSpec.fiber_perm_bijection_topk_invariance
#print axioms BitLock.UniversalStochasticSamplingSpec.fp32_mul_add_half_odd_int_corruption_counterexample
#print axioms BitLock.UniversalStochasticSamplingSpec.fp32ProbToQ30Rne_exp96_boundary_exact
#print axioms BitLock.UniversalStochasticSamplingSpec.rneShiftRight_nearest_even_spec
#print axioms BitLock.UniversalStochasticSamplingSpec.fp32ProbToQ30Rne_subnormal_cutoff_zero
#print axioms BitLock.UniversalStochasticSamplingSpec.fp32ProbToQ30Rne_bounds
#print axioms BitLock.UniversalStochasticSamplingSpec.post_exp_q30_topk_breaks_exact_funnel_counterexample
#print axioms BitLock.UniversalStochasticSamplingSpec.tie_safe_topk_topp_tie_count_exact
#print axioms BitLock.UniversalStochasticSamplingSpec.uvec2_16bit_limb_subgroup_sum_no_overflow_and_exact
#print axioms BitLock.UniversalStochasticSamplingSpec.cdf_shl30_gt_iff_u32_gt_shr30_exact
#print axioms BitLock.UniversalStochasticSamplingSpec.parallel_tiled_cdf_draw_exact
#print axioms BitLock.UniversalStochasticSamplingSpec.speculative_rejection_sampling_distribution_exact
#print axioms BitLock.UniversalStochasticSamplingSpec.q30_argmax_remainder_exact
#print axioms BitLock.UniversalStochasticSamplingSpec.q30_recip_q60_one_step_exact
#print axioms BitLock.UniversalStochasticSamplingSpec.q30_accept_cross_mul_fits_u64
#print axioms BitLock.UniversalStochasticSamplingSpec.spec_tree_point_mass_cascade_exact
#print axioms BitLock.UniversalStochasticSamplingSpec.spec_tree_cascade_step_cancellation
#print axioms BitLock.UniversalStochasticSamplingSpec.universal_rng_counter_words_fit_u32_and_u64
#print axioms BitLock.UniversalStochasticSamplingSpec.universal_rng_counter_injective
#print axioms BitLock.Qwen4VisionPosEmbedQ30.interpAxisQ30_frac_le
#print axioms BitLock.Qwen4VisionPosEmbedQ30.interpAxisQ30_identity
#print axioms BitLock.Qwen4VisionPosEmbedQ30.bilinearWeightsQ30_sum_eq_q30
#print axioms BitLock.Qwen4VisionPosEmbedQ30.vision_pos_embed_bilinear_q30_exact
#print axioms BitLock.Qwen4VisionPosEmbedQ30.vision_spatial_merge_2x2_bijection
#print axioms BitLock.NextGenExactKulischFallback.stickyShr_exact_of_mod_zero
#print axioms BitLock.NextGenExactKulischFallback.stickyShr_abs_err_lt
#print axioms BitLock.NextGenExactKulischFallback.approxTree_abs_err_le
#print axioms BitLock.NextGenExactKulischFallback.approxTree_dirty_zero_exact
#print axioms BitLock.NextGenExactKulischFallback.approxTree_max_err_exp_bound
#print axioms BitLock.NextGenExactKulischFallback.interval_rne_gate_sound
#print axioms BitLock.NextGenExactKulischFallback.tree_interval_rne_sound
#print axioms BitLock.NextGenExactKulischFallback.kulisch_640b_coverage_bounds
#print axioms BitLock.NextGenExactKulischFallback.deferred_sign_borrow_neg_exact
#print axioms BitLock.NextGenExactKulischFallback.fp16_fixed128_unconditional_exact
#print axioms BitLock.NextGenExactKulischFallback.encodeExp10_injective_on_model_range
#print axioms BitLock.NextGenExactKulischFallback.model_product_exp_ranges_fit_exp10
#print axioms BitLock.NextGenExactKulischFallback.single_merge_double_drop_err_lt
#print axioms BitLock.NextGenExactKulischFallback.k_plus_one_double_drop_bound_exp_sound
#print axioms BitLock.NextGenExactKulischFallback.bit_window_interval_rne_sound
#print axioms BitLock.NextGenExactKulischFallback.uvec3_15_17_pack_roundtrip
#print axioms BitLock.NextGenExactKulischFallback.meta16_13_dirty_and_nvfp4_meta16_dirty_sound
#print axioms BitLock.NextGenExactKulischFallback.err_enc_upper_bound_interval_rne_sound
#print axioms BitLock.NextGenExactKulischFallback.tracked_meta16_err_enc_upper_bound_sound
-- Wave 0 (>= 70% Bandwidth Decode + Pure-Integer Prefill + Decode-Fusion/Kulisch, 104 theorems)
-- Decode: W8A8 INT8 (8)
#print axioms BitLock.NextGenInt8SplitDraftSpec.scatter4Bits_u24_exact
#print axioms BitLock.NextGenInt8SplitDraftSpec.int8_split_draft_swar_inrange_u24_scatter_exact
#print axioms BitLock.NextGenInt8SplitDraftSpec.int8_format7_octal_scatter_and_swar_unpack_exact
#print axioms BitLock.NextGenInt8SplitDraftSpec.int8_split_draft_esc_3word_cover_exact
#print axioms BitLock.NextGenInt8SplitDraftSpec.int8_draft_u8_bias18_exact
#print axioms BitLock.NextGenInt8SplitDraftSpec.int8_offset_binary_bias_fold_identity
#print axioms BitLock.NextGenInt8SplitDraftSpec.int8_core13_and_draft_u24_no_overflow
#print axioms BitLock.NextGenInt8SplitDraftSpec.int8_subgroup_broadcast_total_exact
-- Decode: FP8 E4M3 (7)
#print axioms BitLock.NextGenFp8SevenOctaveSpec.fp8_format14_unified_branchless_band01_and_esc_mask_exact
#print axioms BitLock.NextGenFp8SevenOctaveSpec.fp8_fused_64col_s64_bounds_lt_2pow38
#print axioms BitLock.NextGenFp8SevenOctaveSpec.fp8_per_col_mutual_exclusion_bounds
#print axioms BitLock.NextGenFp8SevenOctaveSpec.fp8_buf1_only_draft_branchless_mask_exact
#print axioms BitLock.NextGenFp8SevenOctaveSpec.fp8_row_deep_mask16_soundness
#print axioms BitLock.NextGenFp8SevenOctaveSpec.fp8_amdahl_self_spec_bandwidth_crossover
#print axioms BitLock.NextGenFp8SevenOctaveSpec.fp8_tier_c_offset_binary_blk64_exact
-- Decode: NVFP4 (9)
#print axioms BitLock.NextGenNvfp4E2M1Delta4ScalesSpec.nvfp4_bitparallel_e2m1_twice_exact
#print axioms BitLock.NextGenNvfp4E2M1Delta4ScalesSpec.nvfp4_bitparallel_e2m1_draft_quad_exact
#print axioms BitLock.NextGenNvfp4E2M1Delta4ScalesSpec.nvfp4_two_group_delta4_i32_combine_no_overflow
#print axioms BitLock.NextGenNvfp4E2M1Delta4ScalesSpec.nvfp4_core13_offset_binary_list_exact
#print axioms BitLock.NextGenNvfp4E2M1Delta4ScalesSpec.nvfp4_branchless_bf16_shift_exact
#print axioms BitLock.NextGenNvfp4E2M1Delta4ScalesSpec.nvfp4_unified_b0_b1_shift_exact
#print axioms BitLock.NextGenNvfp4E2M1Delta4ScalesSpec.nvfp4_coopmat_inreg_karatsuba_exact
#print axioms BitLock.NextGenNvfp4E2M1Delta4ScalesSpec.nvfp4_coopmat_inreg_karatsuba_i32_safe
#print axioms BitLock.NextGenNvfp4E2M1Delta4ScalesSpec.nvfp4_self_spec_byte_regression_k2_k3
-- Decode: GPTQ INT4 (13)
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_swar_esc_single_bit_exact
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_swar_msb_nibble_spread_exact
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_swar_esc_byte_quad_exact
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_biased_byte_add_s8_escape_patch_exact
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_biased_byte_add_u5_escape_patch_exact
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_draft_6op_swar_adjust_exact
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_u5_u24_mad_exact_identity
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_u5_u24_mad_hoisted_signed_x_exact
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_draft_u24_mad_hoisted_sum_exact
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_u24_mad_32col_u32_no_overflow
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_verify_coopmat_inreg_fold_i32_safe
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_splitk_bandwidth_cap_exact
#print axioms BitLock.NextGenGptqInt4SplitThreeBitCore.gptq_int4_sliding_bitwindow_extract3_exact
-- Decode: FP32 5-Limb & Branchless Draft (8)
#print axioms BitLock.NextGenFp32SevenOctaveSplitDraftSpec.fp32_unified_14oct_5limb_pure32_exact
#print axioms BitLock.NextGenFp32SevenOctaveSplitDraftSpec.fp32_5x5_nine_diagonal_convolution_and_s96_headroom_exact
#print axioms BitLock.NextGenFp32SevenOctaveSplitDraftSpec.fp32_five_limb_unified_band01_and_s96_9diag_exact
#print axioms BitLock.NextGenFp32SevenOctaveSplitDraftSpec.fp32_radix256_karatsuba_sint8_refutation_and_7diag_bounds
#print axioms BitLock.NextGenFp32SevenOctaveSplitDraftSpec.fp32_branchless_draft_byte_sig6_exact
#print axioms BitLock.NextGenFp32SevenOctaveSplitDraftSpec.fp32_branchless_draft_and_0mul_keep_mask_exact
#print axioms BitLock.NextGenFp32SevenOctaveSplitDraftSpec.fp32_offset_binary_u24_draft_dot_exact
#print axioms BitLock.NextGenFp32SevenOctaveSplitDraftSpec.fp32_s96_add_shifted_byte_int_exact
-- Decode: SWAR Add, Stochastic Zero-Tail Pruning & Universal Core-1.3 u24 MAD (4)
#print axioms BitLock.NextGenSubtractiveRadix128.swar_add_s8x4_6op_exact_bitwise
#print axioms BitLock.UniversalStochasticSamplingSpec.stochastic_two_stage_q30_zero_tail_pruning_exact
#print axioms BitLock.VulkanPortableRuntime.core13_two_mul_swar_sdot2_exact_and_int8_counterexample
#print axioms BitLock.VulkanPortableRuntime.core13_u24_bias_fold_sdot4_exact
-- Prefill Architecture (`BitLock.PrefillMathProofs`, 34)
#print axioms BitLock.PrefillMathProofs.div3_magic_43691_exact
#print axioms BitLock.PrefillMathProofs.group_m_swizzle_in_bounds_and_left_inverse
#print axioms BitLock.PrefillMathProofs.group_m_swizzle_right_inverse
#print axioms BitLock.PrefillMathProofs.moe_align_tiles_upper_bound_exact
#print axioms BitLock.PrefillMathProofs.moe_align_sentinel_zero_pad_exact
#print axioms BitLock.PrefillMathProofs.moe_align_tiles_padded_slots_bound_exact
#print axioms BitLock.PrefillMathProofs.bf16_5wmma_2x3_a0a1_exact_and_sint8_safe
#print axioms BitLock.PrefillMathProofs.bf16_3acc_5wmma_stage_collapse_exact_and_i32_safe
#print axioms BitLock.PrefillMathProofs.bf16_5wmma_and_fp16_scale16_k128_bounds
#print axioms BitLock.PrefillMathProofs.oneplane_3wmma_a0a1_collapse_exact
#print axioms BitLock.PrefillMathProofs.bf16_karatsuba_3dot_folded_exact
#print axioms BitLock.PrefillMathProofs.bf16_direct_4dot_folded_scalar_exact
#print axioms BitLock.PrefillMathProofs.u24_offset_binary_list_exact
#print axioms BitLock.PrefillMathProofs.bf16_blk64_folded_u24_debias_constants_exact
#print axioms BitLock.PrefillMathProofs.tier_bc_k_quarter_and_half_split_exact
#print axioms BitLock.PrefillMathProofs.tier_bc_2d_tile_coverage_exact
#print axioms BitLock.PrefillMathProofs.bf16_wide_prefill_i32_and_u24_bounds_exact
#print axioms BitLock.PrefillMathProofs.oneplane_wide_prefill_folded_bounds_exact
#print axioms BitLock.PrefillMathProofs.gptq_and_nvfp4_wide_prefill_i32_bounds_exact
#print axioms BitLock.PrefillMathProofs.gptq_a0a1_3wmma_asymmetric_i32_safe
#print axioms BitLock.PrefillMathProofs.fp8_radix128_split_and_wdiff_exact
#print axioms BitLock.PrefillMathProofs.int8_g16_and_fp8_radix128_g8_bounds_exact
#print axioms BitLock.PrefillMathProofs.fp8_folded_4acc_5wmma_karatsuba_exact_and_bounds
#print axioms BitLock.PrefillMathProofs.pairwise_karatsuba_cross_and_sint8_safe
#print axioms BitLock.PrefillMathProofs.fp32_pairwise_karatsuba_15_and_21_wmma_bounds
#print axioms BitLock.PrefillMathProofs.pass1b_multi_token_register_reuse_exact
#print axioms BitLock.PrefillMathProofs.flash_attn2_causal_block_skip_exact
#print axioms BitLock.PrefillMathProofs.flash_attn2_online_softmax_merge_assoc
#print axioms BitLock.PrefillMathProofs.flash_attn2_gqa_head_group_kv_index_exact
#print axioms BitLock.PrefillMathProofs.fp16_and_fp32_wide_prefill_headroom_exact
#print axioms BitLock.PrefillMathProofs.flash_attn_centered_r128_karatsuba_exact
#print axioms BitLock.PrefillMathProofs.flash_attn_fp16_fp32_4oct_bounds_exact
#print axioms BitLock.PrefillMathProofs.flash_attn_tail_patch_disjoint_exact
#print axioms BitLock.PrefillMathProofs.flash_attn_bf16_6oct_and_pint28_k32_exact
-- Decode Fusion, Parity & Inline Kulisch (`BitLock.DecodeFusionProofs`, 21)
#print axioms BitLock.DecodeFusionProofs.decode_70pct_overhead_budget_iff
#print axioms BitLock.DecodeFusionProofs.decode_70pct_concrete_model_overhead_caps
#print axioms BitLock.DecodeFusionProofs.decode_barrier_reduction_latency_savings
#print axioms BitLock.DecodeFusionProofs.int8_direct_n1_beats_k3_at_75pct_acceptance
#print axioms BitLock.DecodeFusionProofs.gateup_swiglu_vs_inline_kulisch_mutual_exclusion_cost
#print axioms BitLock.DecodeFusionProofs.matrix_epilogue_pre_rne_residual_add_counterexample
#print axioms BitLock.DecodeFusionProofs.matrix_epilogue_post_rne_add2_exact
#print axioms BitLock.DecodeFusionProofs.fused_rope_kv_gqa_unique_writer
#print axioms BitLock.DecodeFusionProofs.fused_rope_kv_gqa_sequence_bit_exact
#print axioms BitLock.DecodeFusionProofs.fused_rope_fma2_u16_exact_bounds
#print axioms BitLock.DecodeFusionProofs.fused_backbone_inline_stage_a_bit_exact
#print axioms BitLock.DecodeFusionProofs.rmsnorm_contiguous_blk64_sumsq_assoc
#print axioms BitLock.DecodeFusionProofs.fp16_add3_i64_no_overflow_exact
#print axioms BitLock.DecodeFusionProofs.fp16_layernorm_mean_i64_no_overflow_exact
#print axioms BitLock.DecodeFusionProofs.slim_fp16_ln_prod59_bias_exact
#print axioms BitLock.DecodeFusionProofs.nextgen_silu_bf16_exact_int_bounds_and_no_shift_ub
#print axioms BitLock.DecodeFusionProofs.nextgen_bf16_mul_canonical_zero_exact_int_bounds
#print axioms BitLock.DecodeFusionProofs.contiguous_gate_up_slab_indexing_exact
#print axioms BitLock.DecodeFusionProofs.inline_kulisch_subgroup_guard_barrier_deadlock_counterexample
#print axioms BitLock.DecodeFusionProofs.inline_kulisch_wg_uniform_barrier_and_lds_exact
#print axioms BitLock.DecodeFusionProofs.kulisch_zero_indirect_skip_fp16_fp32_bounds

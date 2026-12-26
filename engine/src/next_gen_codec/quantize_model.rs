// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Full offline BF16 `.safetensors` quantizer (`lossless_dyadic_integer_v1`) supporting:
//! - Mode A (`Format 1`: Split-Draft for dense hidden layers) & Mode B (`Format 2`: Direct)
//! - `3D [E, M, K]` MoE slab fusion (split-2D experts, native-3D fused `gate_up_proj` /
//!   separate `gate_proj`/`up_proj`/`down_proj`, and `shared_expert`)
//! - Multimodal `Conv1d` / `Conv2d` / `Conv3d` lossless lowering
//! - Architecture-safe paired channel sorting (`MLP`, per-expert `MoE`, `GQA`-joint `v_proj`/`o_proj`)
//!   with verify-only `verify_inv_perm_u16`
//! - Sibling-group `column_shift_u32` (`{Gate, Up}` 2-way, `{Q, K, V}` 3-way, standalone A/B)
//! - Canonical tied-embedding deduplication (`embed_tokens`, `language_model.lm_head`, `proj_out`)
//! - `16`-sub-block `lm_head` `funnel_norms_u32` (`20 B/row`) & `8+2` `PLANE_A_IS_8BIT`
//! - Mandatory `PosRat10fs` + `256 B`-aligned byte-shrink Passthrough gate (`Rule #1`)
//!
//! 100% pure integer (`0` hardware float math).
//!
//! Used by: `bitlock` CLI `quantize`, L1/L3 tests.
//! Calls: `quantize_model::{config, checkpoint_dir, moe_fusion, dense_groups, tensor_groups}`,
//!        `anchor_and_pack`, `binary_format`, `column_shift`, `conv_lowering`, `safetensors_io`.

mod checkpoint_dir;
mod config;
mod dense_groups;
mod moe_fusion;
mod tensor_groups;

pub use checkpoint_dir::{
    quantize_bf16_checkpoint_dir, quantize_bf16_safetensors_file, quantize_fp16_checkpoint_dir,
    quantize_fp16_safetensors_file, quantize_fp32_checkpoint_dir, quantize_fp32_safetensors_file,
};
pub use config::{ModelArchHints, QuantizeConfig, QuantizeSummary, SpeculativeMode};
pub(crate) use tensor_groups::is_native_3d_moe_tensor;

use crate::next_gen_codec::anchor_and_pack::Bf16EncodeOptions;
use crate::next_gen_codec::binary_format::{
    bitnest_1r_env_enabled, le_bytes_to_u16_vec, subtractive_seven_octave_env_enabled,
    u16_slice_to_le_bytes, u32_slice_to_le_bytes, FormatId, SourceLayout, TensorDescriptor,
    TensorDescriptorMap,
};
use crate::next_gen_codec::column_shift::select_two_way_shared_shift_bf16;
use crate::next_gen_codec::conv_lowering::classify_conv_lowering;
use crate::next_gen_codec::safetensors_io::{
    encode_aligned_safetensors_bytes, LoadedSafetensors, OutputTensor,
};
use std::collections::{BTreeMap, BTreeSet};
use tensor_groups::{
    detect_tied_embed_pairs, is_embed_tokens_key, is_lm_head_key, try_emit_encoded_bf16,
};

/// Core in-memory BF16 `.safetensors` quantizer (also used directly by L1 tests).
pub fn quantize_loaded_safetensors(
    loaded: &LoadedSafetensors,
    cfg: &QuantizeConfig,
) -> Result<(Vec<u8>, QuantizeSummary), String> {
    let (out_meta, output_tensors, mut summary) = quantize_loaded_safetensors_to_parts(loaded, cfg)?;
    let out_bytes = encode_aligned_safetensors_bytes(&out_meta, &output_tensors)?;
    summary.quantized_bytes = out_bytes.len();
    Ok((out_bytes, summary))
}

/// Core BF16 `.safetensors` quantizer returning metadata + `OutputTensor` parts for streaming I/O (`D-14`).
pub fn quantize_loaded_safetensors_to_parts(
    loaded: &LoadedSafetensors,
    cfg: &QuantizeConfig,
) -> Result<(BTreeMap<String, String>, Vec<OutputTensor>, QuantizeSummary), String> {
    let mut descriptors: TensorDescriptorMap = BTreeMap::new();
    let mut output_tensors: Vec<OutputTensor> = Vec::new();
    let mut consumed: BTreeSet<String> = BTreeSet::new();

    let mut encoded_count = 0usize;
    let mut passthrough_count = 0usize;
    let mut fused_moe_slabs = 0usize;
    let mut conv_lowered_count = 0usize;

    let use_subtractive_seven_octave =
        cfg.speculative_mode == SpeculativeMode::SubtractiveSevenOctave
            || subtractive_seven_octave_env_enabled();
    let use_p50_p92_copermute = use_subtractive_seven_octave || bitnest_1r_env_enabled();

    // -----------------------------------------------------------------------
    // 1. Identify canonical tied-head pairs (embed_tokens <-> lm_head / proj_out).
    // -----------------------------------------------------------------------
    let tied_pairs = detect_tied_embed_pairs(loaded, cfg.arch_hints.tie_word_embeddings);
    let mut tied_embed_keys: BTreeSet<String> = BTreeSet::new();
    for (embed_key, head_key, head_present) in &tied_pairs {
        tied_embed_keys.insert(embed_key.clone());
        if *head_present {
            consumed.insert(head_key.clone());
        }
        // Encode canonical embed_tokens ONCE with HAS_O1_ROW_OFFSETS=1, PLANE_A_IS_8BIT=1 (8+2),
        // and embedded 20 B/row funnel_norms_u32 (or SubtractiveSevenOctave when enabled)!
        let meta = &loaded.tensors[embed_key];
        if meta.dtype == "BF16" && meta.shape.len() == 2 {
            let (m, k) = (meta.shape[0], meta.shape[1]);
            let w_u16 = le_bytes_to_u16_vec(loaded.tensor_bytes(embed_key)?)?;
            let use_funnel = m >= 8192 && !use_subtractive_seven_octave;
            let tied_format = if use_subtractive_seven_octave {
                FormatId::Bf16SubtractiveSevenOctave
            } else {
                FormatId::Bf16ChainedPopcount12OctDirect
            };
            let mut opts = Bf16EncodeOptions {
                format_id: tied_format,
                has_o1_row_offsets: !use_subtractive_seven_octave,
                plane_a_is_8bit: use_funnel,
                emit_funnel_norms: use_funnel,
                has_column_shift: false,
            };
            let shift = if cfg.enable_column_shift {
                select_two_way_shared_shift_bf16(&[(&w_u16, m)], k, opts, &cfg.roofline)?
            } else {
                None
            };
            opts.has_column_shift = shift.is_some();
            let emitted = try_emit_encoded_bf16(
                embed_key,
                &w_u16,
                1,
                m,
                k,
                shift.as_deref(),
                None,
                None,
                None,
                SourceLayout::Dense2d,
                None,
                meta.shape.clone(),
                opts,
                &cfg.roofline,
                cfg.roofline.stage_a_launch_10fs,
                &mut output_tensors,
                &mut descriptors,
            )?;
            if emitted {
                consumed.insert(embed_key.clone());
                encoded_count += 1;
                descriptors.insert(
                    head_key.clone(),
                    TensorDescriptor {
                        format_id: tied_format.as_u32(),
                        orig_dtype: "BF16".to_string(),
                        orig_shape: meta.shape.clone(),
                        flags: descriptors[embed_key].flags,
                        source_layout: if *head_present {
                            SourceLayout::TiedBothPresent
                        } else {
                            SourceLayout::TiedEmbedOnly
                        },
                        source_name_template: None,
                        shared_column_shift_ref: None,
                        paired_perm_group: None,
                        tied_target_ref: Some(embed_key.clone()),
                    },
                );
                if *head_present {
                    encoded_count += 1;
                }
            } else {
                // Passthrough fallback for tiny tied embed_tokens.
                if *head_present {
                    consumed.remove(head_key);
                }
            }
        }
    }


    // -----------------------------------------------------------------------
    // 2. Offline 3D [E, M, K] MoE slab fusion (split-2D experts + per-expert co-perm).
    // -----------------------------------------------------------------------
    moe_fusion::fuse_moe_tensors(
        loaded,
        cfg,
        use_subtractive_seven_octave,
        use_p50_p92_copermute,
        &mut consumed,
        &mut output_tensors,
        &mut descriptors,
        &mut encoded_count,
        &mut passthrough_count,
        &mut fused_moe_slabs,
    )?;

    // -----------------------------------------------------------------------
    // 3. Dense MLP paired channel sorting + sibling {Gate, Up} 2-way column shift,
    //    and GQA attention paired sorting + sibling {Q, K, V} 3-way column shift.
    // -----------------------------------------------------------------------
    let dense_format = if use_subtractive_seven_octave {
        FormatId::Bf16SubtractiveSevenOctave
    } else {
        match cfg.speculative_mode {
            SpeculativeMode::ModeASplitDraft => FormatId::Bf16ChainedPopcount12OctSplitDraft,
            SpeculativeMode::ModeBDirect => FormatId::Bf16Swar4Lane12OctDirect,
            SpeculativeMode::SubtractiveSevenOctave => FormatId::Bf16SubtractiveSevenOctave,
            SpeculativeMode::SubtractiveFourOctave => FormatId::Fp16SubtractiveFourOctave,
            SpeculativeMode::SevenOctaveSplitDraftFp32 => FormatId::Fp32SevenOctaveSplitDraft,
        }
    };
    let dense_opts = Bf16EncodeOptions {
        format_id: dense_format,
        has_o1_row_offsets: false,
        plane_a_is_8bit: false,
        emit_funnel_norms: false,
        has_column_shift: false,
    };

    dense_groups::quantize_dense_mlp_and_attn_groups(
        loaded,
        cfg,
        dense_opts,
        use_subtractive_seven_octave,
        use_p50_p92_copermute,
        &mut consumed,
        &mut output_tensors,
        &mut descriptors,
        &mut encoded_count,
        &mut passthrough_count,
    )?;

    // -----------------------------------------------------------------------
    // 4. All remaining tensors: untied embed_tokens, untied lm_head / proj_out,
    //    native 3D MoE experts, Conv1d/2d/3d lowered weights, remaining 2D BF16,
    //    and verbatim Format 0 Passthrough.
    // -----------------------------------------------------------------------
    let all_names: Vec<String> = loaded.tensors.keys().cloned().collect();
    for name in all_names {
        if consumed.contains(&name) {
            continue;
        }
        let meta = &loaded.tensors[&name];
        let raw_bytes = loaded.tensor_bytes(&name)?;

        if meta.dtype == "BF16" && !name.ends_with(".weight_scale") {
            // 4a. Multimodal Conv1d / Conv2d / Conv3d lossless lowering (strictly before 3D MoE
            //     so 3D `Conv1d` tensors `[C_out, C_in, K_t]` are never hijacked as 3D MoE slabs).
            if let Some((m, k, conv_layout)) = classify_conv_lowering(&name, &meta.shape) {
                let w_u16 = le_bytes_to_u16_vec(raw_bytes)?;
                let opts = Bf16EncodeOptions {
                    format_id: if use_subtractive_seven_octave {
                        FormatId::Bf16SubtractiveSevenOctave
                    } else {
                        FormatId::Bf16Swar4Lane12OctDirect
                    },
                    has_o1_row_offsets: false,
                    plane_a_is_8bit: false,
                    emit_funnel_norms: false,
                    has_column_shift: false,
                };
                if try_emit_encoded_bf16(
                    &name,
                    &w_u16,
                    1,
                    m,
                    k,
                    None,
                    None,
                    None,
                    None,
                    conv_layout,
                    None,
                    meta.shape.clone(),
                    opts,
                    &cfg.roofline,
                    cfg.roofline.stage_a_launch_10fs,
                    &mut output_tensors,
                    &mut descriptors,
                )? {
                    encoded_count += 1;
                    conv_lowered_count += 1;
                    continue;
                }
            }

            // 4b. Native 3D MoE slab (e.g. `experts.gate_up_proj`, `experts.down_proj`).
            if meta.shape.len() == 3 && is_native_3d_moe_tensor(&name) {
                let (e_cnt, m, k) = (meta.shape[0], meta.shape[1], meta.shape[2]);
                let w_u16 = le_bytes_to_u16_vec(raw_bytes)?;
                let opts = Bf16EncodeOptions {
                    format_id: if use_subtractive_seven_octave {
                        FormatId::Bf16SubtractiveSevenOctave
                    } else {
                        FormatId::Bf16Swar4Lane12OctDirect
                    },
                    has_o1_row_offsets: false,
                    plane_a_is_8bit: false,
                    emit_funnel_norms: false,
                    has_column_shift: false,
                };
                if try_emit_encoded_bf16(
                    &name,
                    &w_u16,
                    e_cnt,
                    m,
                    k,
                    None,
                    None,
                    None,
                    None,
                    SourceLayout::Native3dExperts,
                    None,
                    meta.shape.clone(),
                    opts,
                    &cfg.roofline,
                    cfg.roofline.stage_a_launch_10fs,
                    &mut output_tensors,
                    &mut descriptors,
                )? {
                    encoded_count += 1;
                    fused_moe_slabs += 1;
                    continue;
                }
            }

            // 4c. Remaining 2D BF16 tensors (untied embed_tokens, untied lm_head/proj_out,
            //     shared_expert, vision/audio linear projections, etc.).
            if meta.shape.len() == 2 {
                let (m, k) = (meta.shape[0], meta.shape[1]);
                let w_u16 = le_bytes_to_u16_vec(raw_bytes)?;
                let is_embed = is_embed_tokens_key(&name);
                let is_head = is_lm_head_key(&name);

                // Default untied lm_head to fast 8p2 ExactFunnel (1.7-5.7 ms at N=1..16)
                // even when trunk layers use BitNest-1R. Opt back into Spec 04 FlashProve
                // lm_head with BITLOCK_NEXT_GEN_BITNEST_1R_LM_HEAD=1.
                let use_bitnest_1r_head = is_head
                    && m >= 8192
                    && crate::next_gen_codec::binary_format::bitnest_1r_env_enabled()
                    && std::env::var_os("BITLOCK_NEXT_GEN_BITNEST_1R_LM_HEAD")
                        .is_some_and(|env_value| env_value == "1");
                let mut opts = if use_bitnest_1r_head {
                    Bf16EncodeOptions {
                        format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
                        has_o1_row_offsets: false,
                        plane_a_is_8bit: false,
                        emit_funnel_norms: false,
                        has_column_shift: false,
                    }
                } else if is_head && m >= 8192 {
                    // Untied lm_head remains on fast 8p2 ExactFunnel even under SubtractiveSevenOctave.
                    Bf16EncodeOptions {
                        format_id: FormatId::Bf16ChainedPopcount12OctDirect,
                        has_o1_row_offsets: true,
                        plane_a_is_8bit: true,
                        emit_funnel_norms: true,
                        has_column_shift: false,
                    }
                } else if use_subtractive_seven_octave {
                    dense_opts
                } else if is_head {
                    // Tiny L3-resident vocabularies (m < 8192): Format 2 6+4 with HAS_O1_ROW_OFFSETS=1
                    // (§1.4 L39) runs in 1 fast direct pass on `moe_gemm_3d_bf16` / `gemm_bf16_bfp16_coop`.
                    Bf16EncodeOptions {
                        format_id: FormatId::Bf16ChainedPopcount12OctDirect,
                        has_o1_row_offsets: true,
                        plane_a_is_8bit: false,
                        emit_funnel_norms: false,
                        has_column_shift: false,
                    }
                } else if is_embed {
                    Bf16EncodeOptions {
                        format_id: FormatId::Bf16ChainedPopcount12OctDirect,
                        has_o1_row_offsets: true,
                        plane_a_is_8bit: false,
                        emit_funnel_norms: false,
                        has_column_shift: false,
                    }
                } else {
                    dense_opts
                };

                let shift = if cfg.enable_column_shift && !use_bitnest_1r_head {
                    select_two_way_shared_shift_bf16(&[(&w_u16, m)], k, opts, &cfg.roofline)?
                } else {
                    None
                };
                opts.has_column_shift = shift.is_some();

                let (lm_head_fiber_perm_opt, encode_weights_bf16): (Option<Vec<u32>>, Vec<u16>) =
                    if use_bitnest_1r_head {
                        let (fiber_perm_u32, sorted_weights_bf16) =
                            crate::next_gen_codec::bitnest_1r::compute_lm_head_fiber_permutation(
                                &w_u16,
                                m,
                                k,
                                shift.as_deref().unwrap_or(&[]),
                            )?;
                        (Some(fiber_perm_u32), sorted_weights_bf16)
                    } else {
                        (None, w_u16)
                    };

                if try_emit_encoded_bf16(
                    &name,
                    &encode_weights_bf16,
                    1,
                    m,
                    k,
                    shift.as_deref(),
                    None,
                    None,
                    None,
                    SourceLayout::Dense2d,
                    None,
                    meta.shape.clone(),
                    opts,
                    &cfg.roofline,
                    cfg.roofline.stage_a_launch_10fs,
                    &mut output_tensors,
                    &mut descriptors,
                )? {
                    if let Some(fiber_perm_u32) = lm_head_fiber_perm_opt {
                        let (norm_ceil_u16, max_anchor_u8) =
                            crate::next_gen_codec::bitnest_1r::compute_bitnest1r_flashprove_row_norms(
                                &encode_weights_bf16,
                                m,
                                k,
                                shift.as_deref().unwrap_or(&[]),
                            )?;
                        output_tensors.push(OutputTensor {
                            name: format!("{name}.lm_head_fiber_perm_u32"),
                            dtype: "U32".to_string(),
                            shape: vec![m],
                            data: u32_slice_to_le_bytes(&fiber_perm_u32),
                        });
                        output_tensors.push(OutputTensor {
                            name: format!("{name}.row_residual_norm_ceil_u16"),
                            dtype: "U16".to_string(),
                            shape: vec![m],
                            data: u16_slice_to_le_bytes(&norm_ceil_u16),
                        });
                        output_tensors.push(OutputTensor {
                            name: format!("{name}.row_max_anchor_exp_u8"),
                            dtype: "U8".to_string(),
                            shape: vec![m],
                            data: max_anchor_u8,
                        });
                    }
                    encoded_count += 1;
                    continue;
                }
            }
        } else if meta.dtype == "I8" && !name.ends_with(".weight_scale") {
            let conv_info = classify_conv_lowering(&name, &meta.shape);
            let is_conv = conv_info.is_some();
            if let Some((e_cnt, m, k)) = (!is_conv
                && meta.shape.len() == 3
                && meta.shape[0] >= 2
                && meta.shape[1] > 0
                && meta.shape[2] > 0
                && is_native_3d_moe_tensor(&name))
            .then(|| (meta.shape[0], meta.shape[1], meta.shape[2]))
            {
                let weights_i8: Vec<i8> = raw_bytes.iter().map(|&b| b as i8).collect();
                let group_k_blocks = crate::next_gen_codec::binary_format::resolve_codec_group_k_blocks(
                    ((k + 63) / 64) as u32,
                );
                let encoded = crate::next_gen_codec::int8_split_draft::encode_int8_split_draft_3d_tensor(
                    &weights_i8,
                    e_cnt,
                    m,
                    k,
                    group_k_blocks,
                )?;
                if encoded.total_bytes < raw_bytes.len() {
                    output_tensors.push(OutputTensor {
                        name: format!("{name}.weight_buf1_u32"),
                        dtype: "U32".to_string(),
                        shape: vec![encoded.buf1_words.len()],
                        data: u32_slice_to_le_bytes(&encoded.buf1_words),
                    });
                    output_tensors.push(OutputTensor {
                        name: format!("{name}.weight_buf2_u32"),
                        dtype: "U32".to_string(),
                        shape: vec![encoded.buf2_words.len()],
                        data: u32_slice_to_le_bytes(&encoded.buf2_words),
                    });
                    descriptors.insert(
                        name.clone(),
                        TensorDescriptor {
                            format_id: FormatId::Int8Centered7BitSwarTile.as_u32(),
                            orig_dtype: "I8".to_string(),
                            orig_shape: meta.shape.clone(),
                            flags: encoded.buf1_words[2],
                            source_layout: SourceLayout::Native3dExperts,
                            source_name_template: None,
                            shared_column_shift_ref: None,
                            paired_perm_group: None,
                            tied_target_ref: None,
                        },
                    );
                    encoded_count += 1;
                    fused_moe_slabs += 1;
                    continue;
                }
            }
            let target_mk = conv_info
                .map(|(m, k, lay)| (m, k, lay))
                .or_else(|| (meta.shape.len() == 2).then(|| (meta.shape[0], meta.shape[1], SourceLayout::Dense2d)));
            if let Some((m, k, source_layout)) = target_mk {
                let weights_i8: Vec<i8> = raw_bytes.iter().map(|&b| b as i8).collect();
                let group_k_blocks = crate::next_gen_codec::binary_format::resolve_codec_group_k_blocks(
                    ((k + 63) / 64) as u32,
                );
                let encoded = crate::next_gen_codec::int8_split_draft::encode_int8_split_draft_tensor(
                    &weights_i8,
                    m,
                    k,
                    group_k_blocks,
                )?;
                if encoded.total_bytes < raw_bytes.len() {
                    output_tensors.push(OutputTensor {
                        name: format!("{name}.weight_buf1_u32"),
                        dtype: "U32".to_string(),
                        shape: vec![encoded.buf1_words.len()],
                        data: u32_slice_to_le_bytes(&encoded.buf1_words),
                    });
                    output_tensors.push(OutputTensor {
                        name: format!("{name}.weight_buf2_u32"),
                        dtype: "U32".to_string(),
                        shape: vec![encoded.buf2_words.len()],
                        data: u32_slice_to_le_bytes(&encoded.buf2_words),
                    });
                    descriptors.insert(
                        name.clone(),
                        TensorDescriptor {
                            format_id: FormatId::Int8Centered7BitSwarTile.as_u32(),
                            orig_dtype: "I8".to_string(),
                            orig_shape: meta.shape.clone(),
                            flags: encoded.buf1_words[2],
                            source_layout,
                            source_name_template: None,
                            shared_column_shift_ref: None,
                            paired_perm_group: None,
                            tied_target_ref: None,
                        },
                    );
                    encoded_count += 1;
                    if is_conv {
                        conv_lowered_count += 1;
                    }
                    continue;
                }
            }
        } else if meta.dtype == "F16" {
            // Evaluate Conv1d/2d/3d lowering strictly before native 3D MoE classification.
            if let Some((m, k, conv_layout)) = classify_conv_lowering(&name, &meta.shape) {
                let w_u16 = le_bytes_to_u16_vec(raw_bytes)?;
                let fp16_opts = Bf16EncodeOptions {
                    format_id: FormatId::Fp16SubtractiveFourOctave,
                    has_o1_row_offsets: false,
                    plane_a_is_8bit: false,
                    emit_funnel_norms: false,
                    has_column_shift: false,
                };
                if try_emit_encoded_bf16(
                    &name,
                    &w_u16,
                    1,
                    m,
                    k,
                    None,
                    None,
                    None,
                    None,
                    conv_layout,
                    None,
                    meta.shape.clone(),
                    fp16_opts,
                    &cfg.roofline,
                    cfg.roofline.stage_a_launch_10fs,
                    &mut output_tensors,
                    &mut descriptors,
                )? {
                    encoded_count += 1;
                    conv_lowered_count += 1;
                    continue;
                }
            } else if meta.shape.len() == 3 && is_native_3d_moe_tensor(&name) {
                let (e_cnt, m, k) = (meta.shape[0], meta.shape[1], meta.shape[2]);
                let w_u16 = le_bytes_to_u16_vec(raw_bytes)?;
                let fp16_opts = Bf16EncodeOptions {
                    format_id: FormatId::Fp16SubtractiveFourOctave,
                    has_o1_row_offsets: false,
                    plane_a_is_8bit: false,
                    emit_funnel_norms: false,
                    has_column_shift: false,
                };
                if try_emit_encoded_bf16(
                    &name,
                    &w_u16,
                    e_cnt,
                    m,
                    k,
                    None,
                    None,
                    None,
                    None,
                    SourceLayout::Native3dExperts,
                    None,
                    meta.shape.clone(),
                    fp16_opts,
                    &cfg.roofline,
                    cfg.roofline.stage_a_launch_10fs,
                    &mut output_tensors,
                    &mut descriptors,
                )? {
                    encoded_count += 1;
                    fused_moe_slabs += 1;
                    continue;
                }
            } else if meta.shape.len() == 2 {
                let (m, k) = (meta.shape[0], meta.shape[1]);
                let w_u16 = le_bytes_to_u16_vec(raw_bytes)?;
                let fp16_opts = Bf16EncodeOptions {
                    format_id: FormatId::Fp16SubtractiveFourOctave,
                    has_o1_row_offsets: false,
                    plane_a_is_8bit: false,
                    emit_funnel_norms: false,
                    has_column_shift: false,
                };
                if try_emit_encoded_bf16(
                    &name,
                    &w_u16,
                    1,
                    m,
                    k,
                    None,
                    None,
                    None,
                    None,
                    SourceLayout::Dense2d,
                    None,
                    meta.shape.clone(),
                    fp16_opts,
                    &cfg.roofline,
                    cfg.roofline.stage_a_launch_10fs,
                    &mut output_tensors,
                    &mut descriptors,
                )? {
                    encoded_count += 1;
                    continue;
                }
            }
        } else if meta.dtype == "F32" && meta.shape.len() == 2 {
            let (m, k) = (meta.shape[0], meta.shape[1]);
            let w_u32 = crate::next_gen_codec::binary_format::le_bytes_to_u32_vec(raw_bytes)?;
            let encoded = crate::next_gen_codec::seven_octave_split_draft_fp32::encode_fp32_seven_octave_split_draft_tensor(
                &w_u32, m, k,
            )?;
            let native_bytes = raw_bytes.len();
            let encoded_bytes = encoded.buf1_u32.len() * 4
                + encoded.buf2_u32.as_ref().map_or(0, |v| v.len() * 4);
            if encoded_bytes < native_bytes {
                let b1_bytes = u32_slice_to_le_bytes(&encoded.buf1_u32);
                output_tensors.push(OutputTensor {
                    name: format!("{name}.weight_buf1_u32"),
                    dtype: "U32".to_string(),
                    shape: vec![encoded.buf1_u32.len()],
                    data: b1_bytes,
                });
                if let Some(ref b2) = encoded.buf2_u32 {
                    output_tensors.push(OutputTensor {
                        name: format!("{name}.weight_buf2_u32"),
                        dtype: "U32".to_string(),
                        shape: vec![b2.len()],
                        data: u32_slice_to_le_bytes(b2),
                    });
                }
                descriptors.insert(
                    name.clone(),
                    TensorDescriptor {
                        format_id: FormatId::Fp32SevenOctaveSplitDraft.as_u32(),
                        orig_dtype: "F32".to_string(),
                        orig_shape: meta.shape.clone(),
                        flags: encoded.header1.flags,
                        source_layout: SourceLayout::Dense2d,
                        source_name_template: None,
                        shared_column_shift_ref: None,
                        paired_perm_group: None,
                        tied_target_ref: None,
                    },
                );
                encoded_count += 1;
                continue;
            }
        }

        // Format 0: Verbatim Passthrough (1D norms/biases, tiny matrices, non-BF16/F16).
        output_tensors.push(OutputTensor {
            name: name.clone(),
            dtype: meta.dtype.clone(),
            shape: meta.shape.clone(),
            data: raw_bytes.to_vec(),
        });
        passthrough_count += 1;
    }

    // -----------------------------------------------------------------------
    // 5. Build __metadata__ and serialize 256 B-aligned .safetensors bytes.
    // -----------------------------------------------------------------------
    let mut out_meta = loaded.metadata.clone();
    out_meta.insert("codec_schema_version".to_string(), "1.0.0".to_string());
    out_meta.insert(
        "codec_family".to_string(),
        "lossless_dyadic_integer_v1".to_string(),
    );
    out_meta.insert(
        "speculative_mode".to_string(),
        cfg.speculative_mode.as_str().to_string(),
    );
    let desc_json = serde_json::to_string(&descriptors)
        .map_err(|e| format!("Failed to serialize tensor_descriptors_json: {}", e))?;
    out_meta.insert("tensor_descriptors_json".to_string(), desc_json);

    let summary = QuantizeSummary {
        original_bytes: loaded.file_len(),
        quantized_bytes: 0,
        encoded_count,
        passthrough_count,
        fused_moe_slabs,
        conv_lowered_count,
    };
    Ok((out_meta, output_tensors, summary))
}

// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Unmodified base `.safetensors` GPTQ INT4 and NVFP4 pure-integer Passthrough loaders
//! (`engine/src/next_gen_runtime/buffer_arena/base_quantized_passthrough.rs`).
//!
//! Stacks split-2D MoE expert tensors into contiguous `[E, M, K]` pure-integer
//! `native_3d_passthrough` VRAM slabs and binds 2D GPTQ/NVFP4 companion metadata
//! (`0 OpTypeFloat`, `0` D2H downloads).
//!
//! Used by: `crate::next_gen_runtime::buffer_arena::checkpoint_loader`.
//! Calls: `crate::next_gen_runtime::{abi, vulkan_context, gptq_int4_split_three_bit_core, nvfp4_e2m1_delta4_scales}`,
//! `crate::next_gen_codec::gptq_int4_split_three_bit_core::checkpoint`.

use super::{LoadedNextGenWeight, ParsedSafetensorsCheckpoint};
use crate::next_gen_runtime::abi::{FormatId, NEXTGEN_TENSOR_ALIGN_BYTES};
use crate::next_gen_runtime::vulkan_context::NextGenVulkanContext;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

/// Pass 4a-gptq / 4a-nvfp4: stack split-2D base `.safetensors` GPTQ INT4 and NVFP4 MoE experts
/// into contiguous `[E, M, K]` pure-integer `native_3d_passthrough` VRAM slabs (`0 OpTypeFloat`).
pub(super) fn stack_base_quantized_moe_experts_passthrough<F>(
    ctx: &NextGenVulkanContext,
    parsed: &ParsedSafetensorsCheckpoint,
    include_key: &F,
    consumed_raw_keys: &mut HashSet<String>,
    weights: &mut HashMap<String, Arc<LoadedNextGenWeight>>,
    vram_weight_bytes: &mut u64,
) -> Result<(), String>
where
    F: Fn(&str) -> bool,
{
    if !parsed.is_nextgen_quantized {
        let checkpoint_dir_opt = parsed
            .raw_entries
            .values()
            .next()
            .and_then(|e| e.shard_path.parent());
        let qzeros_plus_one = checkpoint_dir_opt
            .map(crate::next_gen_codec::gptq_int4_split_three_bit_core::checkpoint::detect_qzeros_plus_one_from_dir)
            .unwrap_or(true);

        // Split-2D GPTQ INT4 MoE experts: `{prefix}.experts.{e}.{role}.qweight` (+ scales, qzeros, g_idx)
        let mut gptq_moe_groups: BTreeMap<(String, String), BTreeMap<usize, String>> =
            BTreeMap::new();
        for (raw_key, entry) in &parsed.raw_entries {
            if !include_key(raw_key)
                || consumed_raw_keys.contains(raw_key)
                || entry.shape.len() != 2
                || !matches!(entry.dtype.as_str(), "I32" | "U32")
            {
                continue;
            }
            if let Some(pos) = raw_key.find(".experts.") {
                let prefix = &raw_key[..pos];
                let rest = &raw_key[pos + ".experts.".len()..];
                let parts: Vec<&str> = rest.split('.').collect();
                if parts.len() == 3 && parts[2] == "qweight" {
                    if let Ok(e_idx) = parts[0].parse::<usize>() {
                        let expert_prefix = format!("{prefix}.experts.{e_idx}.{}", parts[1]);
                        if parsed.raw_entries.contains_key(&format!("{expert_prefix}.scales")) {
                            gptq_moe_groups
                                .entry((prefix.to_string(), parts[1].to_string()))
                                .or_default()
                                .insert(e_idx, expert_prefix);
                        }
                    }
                }
            }
        }
        for ((prefix, role), exp_map) in gptq_moe_groups {
            let e_cnt = exp_map.len();
            if e_cnt < 2 {
                continue;
            }
            let mut ordered_prefixes = Vec::with_capacity(e_cnt);
            let mut exp_qw_shape: Option<[usize; 2]> = None;
            let mut exp_sc_shape: Option<[usize; 2]> = None;
            let mut exp_qz_shape: Option<[usize; 2]> = None;
            let mut valid = true;
            for e in 0..e_cnt {
                let Some(ep) = exp_map.get(&e) else {
                    valid = false;
                    break;
                };
                let qw = &parsed.raw_entries[&format!("{ep}.qweight")];
                let sc = &parsed.raw_entries[&format!("{ep}.scales")];
                if qw.shape.len() != 2 || sc.shape.len() != 2 {
                    valid = false;
                    break;
                }
                let qws = [qw.shape[0], qw.shape[1]];
                let scs = [sc.shape[0], sc.shape[1]];
                match (exp_qw_shape, exp_sc_shape) {
                    (None, None) => {
                        exp_qw_shape = Some(qws);
                        exp_sc_shape = Some(scs);
                    }
                    (Some(eq), Some(es)) if eq != qws || es != scs => {
                        valid = false;
                        break;
                    }
                    _ => {}
                }
                if let Some(qz) = parsed.raw_entries.get(&format!("{ep}.qzeros")) {
                    if qz.shape.len() != 2 {
                        valid = false;
                        break;
                    }
                    let qzs = [qz.shape[0], qz.shape[1]];
                    match exp_qz_shape {
                        None => exp_qz_shape = Some(qzs),
                        Some(eq) if eq != qzs => {
                            valid = false;
                            break;
                        }
                        _ => {}
                    }
                }
                ordered_prefixes.push(ep.clone());
            }
            if !valid {
                continue;
            }
            let [k_packed, m_rows] = exp_qw_shape.unwrap();
            let [num_groups_sz, _] = exp_sc_shape.unwrap();
            let k_cols = k_packed * 8;
            let num_groups = num_groups_sz.max(1) as u32;
            let group_size = (k_cols as u32 / num_groups).max(1);

            let qw_expert_bytes = k_packed * m_rows * 4;
            let sc_expert_bytes = num_groups_sz * m_rows * 2;
            let qw_slab = ctx.allocator.alloc_device_buffer(
                (e_cnt * qw_expert_bytes).max(NEXTGEN_TENSOR_ALIGN_BYTES),
            )?;
            let sc_slab = ctx.allocator.alloc_device_buffer(
                (e_cnt * sc_expert_bytes).max(NEXTGEN_TENSOR_ALIGN_BYTES),
            )?;

            // Inspect g_idx across all experts to see if any expert has non-identity group permutation.
            let mut has_non_identity_gidx = false;
            let mut all_gidx_words: Vec<u32> = Vec::new();
            for ep in &ordered_prefixes {
                let gkey = format!("{ep}.g_idx");
                if parsed.raw_entries.contains_key(&gkey) {
                    let gb = parsed.read_raw_bytes(&gkey)?;
                    if gb.len() == k_cols * 4 {
                        let words: &[u32] = bytemuck::cast_slice(&gb);
                        for (col, &g) in words.iter().enumerate() {
                            if g != (col as u32) / group_size {
                                has_non_identity_gidx = true;
                                break;
                            }
                        }
                    }
                }
                if has_non_identity_gidx {
                    break;
                }
            }
            if has_non_identity_gidx {
                all_gidx_words.reserve(e_cnt * k_cols);
            }

            let qz_expert_bytes = exp_qz_shape.map(|[g, m8]| g * m8 * 4).unwrap_or(0);
            let qz_total_bytes = e_cnt * qz_expert_bytes;
            let gidx_total_bytes = if has_non_identity_gidx {
                e_cnt * k_cols * 4
            } else {
                0
            };
            let qz_slab_opt = if qz_total_bytes > 0 || gidx_total_bytes > 0 {
                Some(ctx.allocator.alloc_device_buffer(
                    (qz_total_bytes + gidx_total_bytes).max(NEXTGEN_TENSOR_ALIGN_BYTES),
                )?)
            } else {
                None
            };

            for (e, ep) in ordered_prefixes.iter().enumerate() {
                let qw_key = format!("{ep}.qweight");
                let sc_key = format!("{ep}.scales");
                let qz_key = format!("{ep}.qzeros");
                let gi_key = format!("{ep}.g_idx");
                let qw_b = parsed.read_raw_bytes(&qw_key)?;
                let sc_b = parsed.read_raw_bytes(&sc_key)?;
                ctx.upload_into_device(&qw_slab, (e * qw_expert_bytes) as u64, &qw_b)?;
                ctx.upload_into_device(&sc_slab, (e * sc_expert_bytes) as u64, &sc_b)?;
                consumed_raw_keys.insert(qw_key);
                consumed_raw_keys.insert(sc_key);
                if let Some(ref qz_slab) = qz_slab_opt {
                    if qz_expert_bytes > 0 && parsed.raw_entries.contains_key(&qz_key) {
                        let qz_b = parsed.read_raw_bytes(&qz_key)?;
                        ctx.upload_into_device(qz_slab, (e * qz_expert_bytes) as u64, &qz_b)?;
                        consumed_raw_keys.insert(qz_key);
                    }
                }
                if parsed.raw_entries.contains_key(&gi_key) {
                    if has_non_identity_gidx {
                        let gi_b = parsed.read_raw_bytes(&gi_key)?;
                        if gi_b.len() == k_cols * 4 {
                            all_gidx_words.extend_from_slice(bytemuck::cast_slice(&gi_b));
                        } else {
                            for col in 0..k_cols {
                                all_gidx_words.push((col as u32) / group_size);
                            }
                        }
                    }
                    consumed_raw_keys.insert(gi_key);
                } else if has_non_identity_gidx {
                    for col in 0..k_cols {
                        all_gidx_words.push((col as u32) / group_size);
                    }
                }
            }
            let moe_gidx_word_off = if has_non_identity_gidx {
                if let Some(ref qz_slab) = qz_slab_opt {
                    ctx.upload_into_device(
                        qz_slab,
                        qz_total_bytes as u64,
                        bytemuck::cast_slice(&all_gidx_words),
                    )?;
                }
                (qz_total_bytes / 4) as u32
            } else {
                u32::MAX
            };
            *vram_weight_bytes +=
                (e_cnt * qw_expert_bytes + e_cnt * sc_expert_bytes + qz_total_bytes + gidx_total_bytes) as u64;
            let qw_arc = Arc::new(qw_slab);
            crate::next_gen_runtime::gptq_int4_split_three_bit_core::register_gptq_passthrough(
                qw_arc.raw_buffer(),
                crate::next_gen_runtime::gptq_int4_split_three_bit_core::GptqPassthroughMeta {
                    scales: Arc::new(sc_slab),
                    qzeros: qz_slab_opt.map(Arc::new),
                    g_idx: None,
                    group_size,
                    num_groups,
                    uniform_zero_point: 8,
                    qzeros_plus_one,
                    moe_gidx_word_off,
                },
            );
            let slab_name = format!("{prefix}.{role}.native_3d_passthrough");
            weights.insert(
                slab_name.clone(),
                Arc::new(LoadedNextGenWeight {
                    logical_name: slab_name,
                    format_id: FormatId::Passthrough,
                    orig_dtype: "GPTQ_I4".to_string(),
                    orig_shape: vec![e_cnt, m_rows, k_cols],
                    buf1_header: None,
                    buf2_header: None,
                    weight_buf1: qw_arc,
                    weight_buf2: None,
                    column_shift_buf: None,
                    paired_perm_group: None,
                }),
            );
        }

        // Split-2D NVFP4 MoE experts: `{prefix}.experts.{e}.{role}.{weight|weight_packed}` (U8) + `.weight_scale` (F8_E4M3)
        let mut nvfp4_moe_groups: BTreeMap<(String, String), BTreeMap<usize, (String, String)>> =
            BTreeMap::new();
        for (raw_key, entry) in &parsed.raw_entries {
            if !include_key(raw_key)
                || consumed_raw_keys.contains(raw_key)
                || entry.shape.len() != 2
                || entry.dtype != "U8"
            {
                continue;
            }
            if let Some(pos) = raw_key.find(".experts.") {
                let prefix = &raw_key[..pos];
                let rest = &raw_key[pos + ".experts.".len()..];
                let parts: Vec<&str> = rest.split('.').collect();
                if parts.len() == 3 && matches!(parts[2], "weight" | "weight_packed") {
                    if let Ok(e_idx) = parts[0].parse::<usize>() {
                        let ep = format!("{prefix}.experts.{e_idx}.{}", parts[1]);
                        if let Some(sc) = parsed.raw_entries.get(&format!("{ep}.weight_scale")) {
                            if sc.shape.len() == 2
                                && sc.shape[0] == entry.shape[0]
                                && sc.shape[1] * 8 == entry.shape[1]
                            {
                                nvfp4_moe_groups
                                    .entry((prefix.to_string(), parts[1].to_string()))
                                    .or_default()
                                    .insert(e_idx, (ep, parts[2].to_string()));
                            }
                        }
                    }
                }
            }
        }
        for ((prefix, role), exp_map) in nvfp4_moe_groups {
            let e_cnt = exp_map.len();
            if e_cnt < 2 {
                continue;
            }
            let mut ordered_prefixes = Vec::with_capacity(e_cnt);
            let mut exp_w_shape: Option<[usize; 2]> = None;
            let mut exp_sc_shape: Option<[usize; 2]> = None;
            let mut valid = true;
            for e in 0..e_cnt {
                let Some((ep, w_suf)) = exp_map.get(&e) else {
                    valid = false;
                    break;
                };
                let w = &parsed.raw_entries[&format!("{ep}.{w_suf}")];
                let sc = &parsed.raw_entries[&format!("{ep}.weight_scale")];
                let ws = [w.shape[0], w.shape[1]];
                let scs = [sc.shape[0], sc.shape[1]];
                match (exp_w_shape, exp_sc_shape) {
                    (None, None) => {
                        exp_w_shape = Some(ws);
                        exp_sc_shape = Some(scs);
                    }
                    (Some(ew), Some(es)) if ew != ws || es != scs => {
                        valid = false;
                        break;
                    }
                    _ => {}
                }
                ordered_prefixes.push((ep.clone(), w_suf.clone()));
            }
            if !valid {
                continue;
            }
            let [m_rows, k_half] = exp_w_shape.unwrap();
            let [_, num_g16] = exp_sc_shape.unwrap();
            let k_cols = k_half * 2;
            let w_expert_bytes = m_rows * k_half;
            let sc_expert_bytes = m_rows * num_g16;
            let w_slab = ctx.allocator.alloc_device_buffer(
                (e_cnt * w_expert_bytes).max(NEXTGEN_TENSOR_ALIGN_BYTES),
            )?;
            let sc_slab = ctx.allocator.alloc_device_buffer(
                (e_cnt * sc_expert_bytes).max(NEXTGEN_TENSOR_ALIGN_BYTES),
            )?;
            let mut gscale_bits_vec = Vec::with_capacity(e_cnt);
            let mut any_non_unit_gscale = false;
            for (e, (ep, w_suf)) in ordered_prefixes.iter().enumerate() {
                let w_key = format!("{ep}.{w_suf}");
                let sc_key = format!("{ep}.weight_scale");
                let s2_key = format!("{ep}.weight_scale_2");
                let gs_key = format!("{ep}.weight_global_scale");
                let is_key = format!("{ep}.input_scale");
                let igs_key = format!("{ep}.input_global_scale");
                let wb = parsed.read_raw_bytes(&w_key)?;
                let scb = parsed.read_raw_bytes(&sc_key)?;
                ctx.upload_into_device(&w_slab, (e * w_expert_bytes) as u64, &wb)?;
                ctx.upload_into_device(&sc_slab, (e * sc_expert_bytes) as u64, &scb)?;
                consumed_raw_keys.insert(w_key);
                consumed_raw_keys.insert(sc_key);
                let mut eff_s2 = 0x3F80_0000u32;
                if parsed.raw_entries.contains_key(&s2_key) {
                    let b = parsed.read_raw_bytes(&s2_key)?;
                    if b.len() >= 4 {
                        eff_s2 = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    }
                    consumed_raw_keys.insert(s2_key);
                } else if parsed.raw_entries.contains_key(&gs_key) {
                    let b = parsed.read_raw_bytes(&gs_key)?;
                    if b.len() >= 4 {
                        let raw_bits = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        if (raw_bits & 0x7FFF_FFFF) != 0 {
                            eff_s2 = crate::next_gen_codec::nvfp4_e2m1_delta4_scales::compute_weight_global_scale_inv_bits(raw_bits);
                        }
                    }
                    consumed_raw_keys.insert(gs_key);
                }
                if parsed.raw_entries.contains_key(&is_key) {
                    consumed_raw_keys.insert(is_key);
                }
                if parsed.raw_entries.contains_key(&igs_key) {
                    consumed_raw_keys.insert(igs_key);
                }
                if eff_s2 != 0x3F80_0000u32 {
                    any_non_unit_gscale = true;
                }
                gscale_bits_vec.push(eff_s2);
            }
            let expert_gscales_buf = if any_non_unit_gscale {
                let b = ctx.alloc_and_upload_device(bytemuck::cast_slice(&gscale_bits_vec))?;
                Some(Arc::new(b))
            } else {
                None
            };
            *vram_weight_bytes +=
                (e_cnt * w_expert_bytes + e_cnt * sc_expert_bytes + if any_non_unit_gscale { e_cnt * 4 } else { 0 }) as u64;
            let w_arc = Arc::new(w_slab);
            crate::next_gen_runtime::nvfp4_e2m1_delta4_scales::register_nvfp4_passthrough(
                w_arc.raw_buffer(),
                crate::next_gen_runtime::nvfp4_e2m1_delta4_scales::Nvfp4PassthroughMeta {
                    weight_scale: Arc::new(sc_slab),
                    effective_global_scale_f32_bits: 0x3F80_0000u32,
                    has_global_scale: any_non_unit_gscale,
                    expert_global_scales: expert_gscales_buf,
                },
            );
            let slab_name = format!("{prefix}.{role}.native_3d_passthrough");
            weights.insert(
                slab_name.clone(),
                Arc::new(LoadedNextGenWeight {
                    logical_name: slab_name,
                    format_id: FormatId::Passthrough,
                    orig_dtype: "NVFP4".to_string(),
                    orig_shape: vec![e_cnt, m_rows, k_cols],
                    buf1_header: None,
                    buf2_header: None,
                    weight_buf1: w_arc,
                    weight_buf2: None,
                    column_shift_buf: None,
                    paired_perm_group: None,
                }),
            );
        }
    }
    Ok(())
}

/// Pass 4c: bind unmodified base `.safetensors` 2D GPTQ INT4 (`qweight`/`scales`/`qzeros`/`g_idx`)
/// and NVFP4 (`weight` U8 + `weight_scale` F8_E4M3 + `weight_scale_2`/`weight_global_scale`)
/// for pure-integer `FormatId::Passthrough` Vulkan execution (`0 OpTypeFloat`).
pub(super) fn bind_base_quantized_2d_passthrough(
    parsed: &ParsedSafetensorsCheckpoint,
    weights: &mut HashMap<String, Arc<LoadedNextGenWeight>>,
) {
    if !parsed.is_nextgen_quantized {
        let checkpoint_dir_opt = parsed
            .raw_entries
            .values()
            .next()
            .and_then(|e| e.shard_path.parent());
        let qzeros_plus_one = checkpoint_dir_opt
            .map(crate::next_gen_codec::gptq_int4_split_three_bit_core::checkpoint::detect_qzeros_plus_one_from_dir)
            .unwrap_or(true);
        let gptq_prefixes: Vec<String> = weights
            .keys()
            .filter_map(|k| k.strip_suffix(".qweight").map(String::from))
            .filter(|p| weights.contains_key(&format!("{p}.scales")))
            .collect();
        for prefix in gptq_prefixes {
            let qw = Arc::clone(&weights[&format!("{prefix}.qweight")]);
            let sc = Arc::clone(&weights[&format!("{prefix}.scales")]);
            if qw.orig_shape.len() != 2 || sc.orig_shape.len() != 2 {
                continue;
            }
            let k_packed = qw.orig_shape[0];
            let m_rows = qw.orig_shape[1];
            let k_cols = k_packed * 8;
            let num_groups = sc.orig_shape[0].max(1) as u32;
            let group_size = (k_cols as u32 / num_groups).max(1);
            let qz = weights
                .get(&format!("{prefix}.qzeros"))
                .map(|w| Arc::clone(&w.weight_buf1));
            let g_idx = weights
                .get(&format!("{prefix}.g_idx"))
                .map(|w| Arc::clone(&w.weight_buf1));
            crate::next_gen_runtime::gptq_int4_split_three_bit_core::register_gptq_passthrough(
                qw.weight_buf1.raw_buffer(),
                crate::next_gen_runtime::gptq_int4_split_three_bit_core::GptqPassthroughMeta {
                    scales: Arc::clone(&sc.weight_buf1),
                    qzeros: qz,
                    g_idx,
                    group_size,
                    num_groups,
                    uniform_zero_point: 8,
                    qzeros_plus_one,
                    moe_gidx_word_off: u32::MAX,
                },
            );
            let logical = format!("{prefix}.weight");
            weights.insert(
                logical.clone(),
                Arc::new(LoadedNextGenWeight {
                    logical_name: logical,
                    format_id: FormatId::Passthrough,
                    orig_dtype: "GPTQ_I4".to_string(),
                    orig_shape: vec![m_rows, k_cols],
                    buf1_header: None,
                    buf2_header: None,
                    weight_buf1: Arc::clone(&qw.weight_buf1),
                    weight_buf2: None,
                    column_shift_buf: None,
                    paired_perm_group: None,
                }),
            );
        }

        let nvfp4_names: Vec<(String, String)> = weights
            .iter()
            .filter_map(|(w_name, w_arc)| {
                if w_arc.format_id != FormatId::Passthrough
                    || w_arc.orig_dtype != "U8"
                    || w_arc.orig_shape.len() != 2
                {
                    return None;
                }
                let prefix = w_name
                    .strip_suffix(".weight_packed")
                    .or_else(|| w_name.strip_suffix(".weight"))?;
                let sc_key = format!("{prefix}.weight_scale");
                let sc = weights.get(&sc_key)?;
                if sc.orig_shape.len() == 2
                    && sc.orig_shape[0] == w_arc.orig_shape[0]
                    && sc.orig_shape[1] * 8 == w_arc.orig_shape[1]
                {
                    Some((w_name.clone(), prefix.to_string()))
                } else {
                    None
                }
            })
            .collect();
        for (w_name, prefix) in nvfp4_names {
            let sc_buf = Arc::clone(&weights[&format!("{prefix}.weight_scale")].weight_buf1);
            let mut effective_s2_bits = 1.0f32.to_bits();
            let mut has_global_scale = false;
            if let Some(bytes) = parsed
                .raw_entries
                .contains_key(&format!("{prefix}.weight_scale_2"))
                .then(|| parsed.read_raw_bytes(&format!("{prefix}.weight_scale_2")).ok())
                .flatten()
            {
                if bytes.len() >= 4 {
                    effective_s2_bits =
                        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                    has_global_scale = effective_s2_bits != 1.0f32.to_bits();
                }
            } else if let Some(bytes) = parsed
                .raw_entries
                .contains_key(&format!("{prefix}.weight_global_scale"))
                .then(|| {
                    parsed
                        .read_raw_bytes(&format!("{prefix}.weight_global_scale"))
                        .ok()
                })
                .flatten()
            {
                if bytes.len() >= 4 {
                    let raw_bits =
                        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                    if (raw_bits & 0x7FFF_FFFF) != 0 {
                        effective_s2_bits =
                            crate::next_gen_codec::nvfp4_e2m1_delta4_scales::compute_weight_global_scale_inv_bits(raw_bits);
                        has_global_scale = effective_s2_bits != 0x3F80_0000u32;
                    }
                }
            }
            let src_w = Arc::clone(&weights[&w_name]);
            let m_rows = src_w.orig_shape[0];
            let k_cols = src_w.orig_shape[1] * 2;
            crate::next_gen_runtime::nvfp4_e2m1_delta4_scales::register_nvfp4_passthrough(
                src_w.weight_buf1.raw_buffer(),
                crate::next_gen_runtime::nvfp4_e2m1_delta4_scales::Nvfp4PassthroughMeta {
                    weight_scale: sc_buf,
                    effective_global_scale_f32_bits: effective_s2_bits,
                    has_global_scale,
                    expert_global_scales: None,
                },
            );
            let canonical_key = format!("{prefix}.weight");
            weights.insert(
                canonical_key.clone(),
                Arc::new(LoadedNextGenWeight {
                    logical_name: canonical_key,
                    format_id: FormatId::Passthrough,
                    orig_dtype: "NVFP4".to_string(),
                    orig_shape: vec![m_rows, k_cols],
                    buf1_header: None,
                    buf2_header: None,
                    weight_buf1: Arc::clone(&src_w.weight_buf1),
                    weight_buf2: None,
                    column_shift_buf: None,
                    paired_perm_group: None,
                }),
            );
        }
    }
}

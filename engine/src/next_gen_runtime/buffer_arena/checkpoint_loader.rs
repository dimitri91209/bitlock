// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Main `NextGenModelArena` checkpoint loader (`engine/src/next_gen_runtime/buffer_arena/checkpoint_loader.rs`).
//!
//! Orchestrates zero-D2H VRAM upload passes for shared column shifts, sibling row-stacked
//! projections, quantized `Buffer1`/`Buffer2` tensors, verbatim Passthrough tensors, tied
//! weights, companion scales, and optional `lm_head` sidecar tables.
//!
//! Used by: `crate::next_gen_runtime::buffer_arena` (`NextGenModelArena` impl).
//! Calls: `super::{base_quantized_passthrough, sibling_row_stacking}`, `crate::next_gen_runtime::{abi, vulkan_context}`.

use super::base_quantized_passthrough::{
    bind_base_quantized_2d_passthrough, stack_base_quantized_moe_experts_passthrough,
};
use super::sibling_row_stacking::{can_row_stack_headers, stack_sibling_weight_buffers};
use super::{
    ContiguousGateUpSlab, LoadedNextGenWeight, NextGenModelArena, NextGenTensorDescriptor,
    ParsedSafetensorsCheckpoint,
};
use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::next_gen_runtime::abi::{
    Buffer1Header, Buffer2Header, FormatId, NEXTGEN_TENSOR_ALIGN_BYTES,
};
use crate::next_gen_runtime::vulkan_context::NextGenVulkanContext;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

impl NextGenModelArena {
    /// Load an entire checkpoint (quantized or native baseline) into `DEVICE_LOCAL` VRAM with
    /// zero D2H downloads, zero verify-only VRAM overhead, and zero duplicate tied/shift buffers.
    pub fn load_checkpoint(
        ctx: &NextGenVulkanContext,
        model_path: &Path,
    ) -> Result<Self, String> {
        Self::load_checkpoint_filtered(ctx, model_path, |_| true)
    }

    /// Load a selected subset of tensors into `DEVICE_LOCAL` VRAM (used by `qwen4_exp` so
    /// disk-backed `PLE` tables and hybrid cold-expert slabs are never uploaded eagerly).
    pub fn load_checkpoint_filtered<F>(
        ctx: &NextGenVulkanContext,
        model_path: &Path,
        include_key: F,
    ) -> Result<Self, String>
    where
        F: Fn(&str) -> bool,
    {
        let parsed = ParsedSafetensorsCheckpoint::open(model_path)?;
        let mut weights: HashMap<String, Arc<LoadedNextGenWeight>> = HashMap::new();
        let mut shared_column_shifts: HashMap<String, Arc<VulkanDeviceBuffer>> = HashMap::new();
        let mut vram_weight_bytes: u64 = 0;

        // 1. Upload all unique *.column_shift_u32 and *.col_perm_u16 buffers once.
        for key in parsed.raw_entries.keys() {
            if !include_key(key) {
                continue;
            }
            if let Some(base) = key.strip_suffix(".column_shift_u32") {
                let bytes = parsed.read_raw_bytes(key)?;
                vram_weight_bytes += bytes.len() as u64;
                let dev_buf = Arc::new(ctx.alloc_and_upload_device(&bytes)?);
                shared_column_shifts.insert(base.to_string(), dev_buf);
            } else if key.ends_with(".col_perm_u16") {
                let bytes = parsed.read_raw_bytes(key)?;
                vram_weight_bytes += bytes.len() as u64;
                let dev_buf = Arc::new(ctx.alloc_and_upload_device(&bytes)?);
                shared_column_shifts.insert(key.clone(), dev_buf);
            }
        }

        // 1b. Load-time row-stacking of compatible sibling projections (`{Q, K, V}` or `{Q, K}`
        //     and `{Gate, Up}`, `ZERO_TO_ONE_SPEC.md` §3.2 #3, backed formally by Lean theorem
        //     `wave111_sibling_row_stacking_bijection_exact`): merges `tile_off_u32`, `tiles_data`,
        //     and `Row-CSR` on host before upload with `0` extra VRAM and `0` on-disk `.safetensors`
        //     modifications (`nextgen-verify` 100% untouched).
        let mut consumed_raw_keys: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        let mut stacked_consumed_logical: std::collections::HashSet<String> =
            std::collections::HashSet::new();

        // Discover all candidate `{Q, K, V}` / `{Q, K}` and `{Gate, Up}` sibling groups deterministically.
        let mut qkv_prefixes: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        let mut gate_up_prefixes: std::collections::BTreeSet<String> =
            std::collections::BTreeSet::new();
        for logical_name in parsed.descriptors.keys() {
            if !include_key(logical_name) {
                continue;
            }
            if let Some(prefix) = logical_name.strip_suffix(".self_attn.q_proj.weight") {
                if !prefix.starts_with("vision_tower.")
                    && !prefix.starts_with("visual.")
                    && prefix != "model.encoder"
                    && !prefix.starts_with("model.encoder.")
                {
                    qkv_prefixes.insert(prefix.to_string());
                }
            } else if let Some(prefix) = logical_name.strip_suffix(".gate_proj.weight") {
                gate_up_prefixes.insert(prefix.to_string());
            }
        }

        let try_stack_group = |stacked_name: String,
                                   member_names: &[String],
                                   weights: &mut HashMap<String, Arc<LoadedNextGenWeight>>,
                                   vram_weight_bytes: &mut u64,
                                   consumed_raw_keys: &mut std::collections::HashSet<String>,
                                   stacked_consumed_logical: &mut std::collections::HashSet<String>|
         -> Result<bool, String> {
            if member_names.len() < 2 {
                return Ok(false);
            }
            let mut descs: Vec<&NextGenTensorDescriptor> = Vec::with_capacity(member_names.len());
            let mut shift_owners: Vec<&str> = Vec::with_capacity(member_names.len());
            for name in member_names {
                let Some(desc) = parsed.descriptors.get(name) else {
                    return Ok(false);
                };
                if desc.tied_target_ref.is_some()
                    || (desc.orig_dtype != "BF16" && desc.orig_dtype != "F16")
                {
                    return Ok(false);
                }
                let Some(fmt) = FormatId::from_u32(desc.format_id) else {
                    return Ok(false);
                };
                if fmt == FormatId::Passthrough || (!fmt.is_bf16() && !fmt.is_fp16()) {
                    return Ok(false);
                }
                if desc.orig_shape.len() != 2 || desc.orig_shape[0] % 16 != 0 {
                    return Ok(false);
                }
                let owner = desc
                    .shared_column_shift_ref
                    .as_deref()
                    .unwrap_or(name.as_str());
                descs.push(desc);
                shift_owners.push(owner);
            }
            let fmt0 = FormatId::from_u32(descs[0].format_id).unwrap();
            let k0 = descs[0].orig_shape[1];
            let shift0 = shared_column_shifts
                .get(shift_owners[0])
                .map(|b| Arc::as_ptr(b) as usize);
            for i in 1..descs.len() {
                if descs[i].format_id != descs[0].format_id || descs[i].orig_shape[1] != k0 {
                    return Ok(false);
                }
                let shift_i = shared_column_shifts
                    .get(shift_owners[i])
                    .map(|b| Arc::as_ptr(b) as usize);
                if shift_i != shift0 {
                    return Ok(false);
                }
            }

            let mut raw_b1: Vec<Vec<u8>> = Vec::with_capacity(member_names.len());
            let mut raw_b2: Vec<Option<Vec<u8>>> = Vec::with_capacity(member_names.len());
            let mut hdrs: Vec<Buffer1Header> = Vec::with_capacity(member_names.len());
            for name in member_names {
                let b1_key = format!("{name}.weight_buf1_u32");
                let b1_bytes = parsed.read_raw_bytes(&b1_key)?;
                let b1_hdr = Buffer1Header::parse_bytes(&b1_bytes)?;
                hdrs.push(b1_hdr);
                raw_b1.push(b1_bytes);
                if fmt0.uses_buffer2() {
                    let b2_key = format!("{name}.weight_buf2_u32");
                    if parsed.raw_entries.contains_key(&b2_key) {
                        raw_b2.push(Some(parsed.read_raw_bytes(&b2_key)?));
                    } else {
                        raw_b2.push(None);
                    }
                } else {
                    raw_b2.push(None);
                }
            }
            if !can_row_stack_headers(&hdrs) {
                return Ok(false);
            }
            let has_b2_0 = raw_b2[0].is_some();
            if !raw_b2.iter().all(|b| b.is_some() == has_b2_0) {
                return Ok(false);
            }
            let pairs: Vec<(&[u8], Option<&[u8]>)> = raw_b1
                .iter()
                .zip(raw_b2.iter())
                .map(|(b1, b2)| (b1.as_slice(), b2.as_deref()))
                .collect();
            let (stacked_hdr1, stacked_b1_bytes, stacked_b2) =
                stack_sibling_weight_buffers(&pairs)?;

            *vram_weight_bytes += stacked_b1_bytes.len() as u64;
            let weight_buf1 = Arc::new(ctx.alloc_and_upload_device(&stacked_b1_bytes)?);
            let (buf2_header, weight_buf2) = if let Some((hdr2, b2_bytes)) = stacked_b2 {
                *vram_weight_bytes += b2_bytes.len() as u64;
                let dev = Arc::new(ctx.alloc_and_upload_device(&b2_bytes)?);
                (Some(hdr2), Some(dev))
            } else {
                (None, None)
            };
            let column_shift_buf = shared_column_shifts.get(shift_owners[0]).cloned();
            let total_m: usize = descs.iter().map(|d| d.orig_shape[0]).sum();

            for name in member_names {
                consumed_raw_keys.insert(format!("{name}.weight_buf1_u32"));
                if has_b2_0 {
                    consumed_raw_keys.insert(format!("{name}.weight_buf2_u32"));
                }
                stacked_consumed_logical.insert(name.clone());
            }
            weights.insert(
                stacked_name.clone(),
                Arc::new(LoadedNextGenWeight {
                    logical_name: stacked_name,
                    format_id: fmt0,
                    orig_dtype: descs[0].orig_dtype.clone(),
                    orig_shape: vec![total_m, k0],
                    buf1_header: Some(stacked_hdr1),
                    buf2_header,
                    weight_buf1,
                    weight_buf2,
                    column_shift_buf,
                    paired_perm_group: descs[0].paired_perm_group.clone(),
                }),
            );
            Ok(true)
        };

        for prefix in qkv_prefixes {
            let q_name = format!("{prefix}.self_attn.q_proj.weight");
            let k_name = format!("{prefix}.self_attn.k_proj.weight");
            let v_name = format!("{prefix}.self_attn.v_proj.weight");
            // Guard against non-fused per-head q_norm/k_norm with head_dim != 128 where
            // strided RMSNorm cannot skip across K/V between tokens on N >= 2.
            let q_m = parsed
                .descriptors
                .get(&q_name)
                .and_then(|d| d.orig_shape.first().copied())
                .unwrap_or(0);
            let qnorm_key = format!("{prefix}.self_attn.q_norm.weight");
            let knorm_key = format!("{prefix}.self_attn.k_norm.weight");
            let qknorm_stack_ok = match (
                parsed.raw_entries.get(&qnorm_key),
                parsed.raw_entries.get(&knorm_key),
            ) {
                (None, None) => true,
                (Some(qn), Some(kn)) => {
                    let qd = qn.shape.first().copied().unwrap_or(0);
                    let kd = kn.shape.first().copied().unwrap_or(0);
                    (qd == 128 && kd == 128) || (qd == q_m && q_m % 128 == 0)
                }
                _ => false,
            };
            if !qknorm_stack_ok {
                continue;
            }
            let stacked_qkv = try_stack_group(
                format!("{prefix}.self_attn.qkv_stacked.weight"),
                &[q_name.clone(), k_name.clone(), v_name],
                &mut weights,
                &mut vram_weight_bytes,
                &mut consumed_raw_keys,
                &mut stacked_consumed_logical,
            )?;
            if !stacked_qkv {
                let _ = try_stack_group(
                    format!("{prefix}.self_attn.qk_stacked.weight"),
                    &[q_name, k_name],
                    &mut weights,
                    &mut vram_weight_bytes,
                    &mut consumed_raw_keys,
                    &mut stacked_consumed_logical,
                )?;
            }
        }

        for prefix in gate_up_prefixes {
            let g_name = format!("{prefix}.gate_proj.weight");
            let u_name = format!("{prefix}.up_proj.weight");
            let _ = try_stack_group(
                format!("{prefix}.gate_up_stacked.weight"),
                &[g_name, u_name],
                &mut weights,
                &mut vram_weight_bytes,
                &mut consumed_raw_keys,
                &mut stacked_consumed_logical,
            )?;
        }

        // 2. Load all remaining non-tied described next-gen tensors first.
        let mut tied_pending: Vec<(String, NextGenTensorDescriptor)> = Vec::new();

        for (logical_name, desc) in &parsed.descriptors {
            if !include_key(logical_name) || stacked_consumed_logical.contains(logical_name) {
                continue;
            }
            if desc.tied_target_ref.is_some() {
                tied_pending.push((logical_name.clone(), desc.clone()));
                continue;
            }
            let fmt = FormatId::from_u32(desc.format_id)
                .ok_or_else(|| format!("unknown format_id {} for {logical_name}", desc.format_id))?;
            if fmt == FormatId::Passthrough {
                continue;
            }
            let b1_key = format!("{logical_name}.weight_buf1_u32");
            let b1_bytes = parsed.read_raw_bytes(&b1_key)?;
            let (b1_header, gptq_buf1_header, gptq_moe_subhdr, nvfp4_moe_subhdr) =
                if fmt == FormatId::GptqInt4SplitThreeBitCore {
                    let words = crate::next_gen_codec::binary_format::le_bytes_to_u32_vec(&b1_bytes)?;
                    let gh1 = crate::next_gen_codec::gptq_int4_split_three_bit_core::GptqInt4SplitCoreBuffer1Header::from_words(&words)?;
                    let gm = if (gh1.flags & crate::next_gen_codec::gptq_int4_split_three_bit_core::GPTQ_BUF1_FLAG_IS_MOE_3D) != 0 {
                        Some(crate::next_gen_codec::gptq_int4_split_three_bit_core::GptqMoe3dSubheader::from_buf1_words(&words)?)
                    } else {
                        None
                    };
                    (None, Some(gh1), gm, None)
                } else if fmt == FormatId::Nvfp4E2M1Delta4Scales {
                    let hdr = Buffer1Header::parse_bytes(&b1_bytes)?;
                    let w1: [u32; 16] = bytemuck::cast(hdr);
                    let nm = if (w1[5] & crate::next_gen_codec::nvfp4_e2m1_delta4_scales::NVFP4_FLAG_IS_MOE_3D) != 0 {
                        let words = crate::next_gen_codec::binary_format::le_bytes_to_u32_vec(&b1_bytes)?;
                        Some(crate::next_gen_codec::nvfp4_e2m1_delta4_scales::Nvfp4Moe3dSubheader::from_buf1_words(&words)?)
                    } else {
                        None
                    };
                    (Some(hdr), None, None, nm)
                } else {
                    (Some(Buffer1Header::parse_bytes(&b1_bytes)?), None, None, None)
                };
            consumed_raw_keys.insert(b1_key);
            vram_weight_bytes += b1_bytes.len() as u64;
            let weight_buf1 = Arc::new(ctx.alloc_and_upload_device(&b1_bytes)?);

            let (buf2_header, gptq_buf2_header, weight_buf2) = if fmt.uses_buffer2() {
                let b2_key = format!("{logical_name}.weight_buf2_u32");
                if parsed.raw_entries.contains_key(&b2_key) {
                    let b2_bytes = parsed.read_raw_bytes(&b2_key)?;
                    let (b2_hdr, gh2) = if fmt == FormatId::GptqInt4SplitThreeBitCore {
                        let words = crate::next_gen_codec::binary_format::le_bytes_to_u32_vec(&b2_bytes)?;
                        let gh = crate::next_gen_codec::gptq_int4_split_three_bit_core::GptqInt4SplitCoreBuffer2Header::from_words(&words)?;
                        (None, Some(gh))
                    } else {
                        (Some(Buffer2Header::parse_bytes(&b2_bytes)?), None)
                    };
                    consumed_raw_keys.insert(b2_key);
                    vram_weight_bytes += b2_bytes.len() as u64;
                    let b2_dev = Arc::new(ctx.alloc_and_upload_device(&b2_bytes)?);
                    (b2_hdr, gh2, Some(b2_dev))
                } else {
                    (None, None, None)
                }
            } else {
                (None, None, None)
            };

            let shift_owner = desc
                .shared_column_shift_ref
                .as_deref()
                .unwrap_or(logical_name.as_str());
            let column_shift_buf = shared_column_shifts.get(shift_owner).cloned();

            if let (Some(gh1), Some(gh2)) = (gptq_buf1_header, gptq_buf2_header) {
                crate::next_gen_runtime::gptq_int4_split_three_bit_core::register_gptq_headers(
                    weight_buf1.raw_buffer(),
                    gh1,
                    gh2,
                );
            }
            if let Some(gm) = gptq_moe_subhdr {
                crate::next_gen_runtime::gptq_int4_split_three_bit_core::register_gptq_moe_subheader(
                    weight_buf1.raw_buffer(),
                    gm,
                );
            }
            if let Some(nm) = nvfp4_moe_subhdr {
                crate::next_gen_runtime::nvfp4_e2m1_delta4_scales::register_nvfp4_moe_subheader(
                    weight_buf1.raw_buffer(),
                    nm,
                );
            }

            weights.insert(
                logical_name.clone(),
                Arc::new(LoadedNextGenWeight {
                    logical_name: logical_name.clone(),
                    format_id: fmt,
                    orig_dtype: desc.orig_dtype.clone(),
                    orig_shape: desc.orig_shape.clone(),
                    buf1_header: b1_header,
                    buf2_header,
                    weight_buf1,
                    weight_buf2,
                    column_shift_buf,
                    paired_perm_group: desc.paired_perm_group.clone(),
                }),
            );
        }

        // 3. Load all remaining verbatim Passthrough tensors (norms, biases, native baseline weights),
        //    strictly skipping verify-only *.verify_inv_perm_u16 and already-loaded companion tensors.
        //    For unmodified native split-2D MoE checkpoints (`<prefix>.experts.<e>.<role>.weight`),
        //    upload each expert's unmodified raw BF16 bytes contiguously into ONE 3D [E, M, K]
        //    FormatId::Passthrough VRAM buffer (`0` extra VRAM, `0` repacking, `D-04`).
        let mut native_moe_groups: std::collections::BTreeMap<
            (String, String),
            std::collections::BTreeMap<usize, String>,
        > = std::collections::BTreeMap::new();
        for (raw_key, entry) in &parsed.raw_entries {
            if !include_key(raw_key)
                || consumed_raw_keys.contains(raw_key)
                || !matches!(entry.dtype.as_str(), "BF16" | "F16" | "F8_E4M3" | "I8")
                || entry.shape.len() != 2
            {
                continue;
            }
            if let Some(pos) = raw_key.find(".experts.") {
                let prefix = &raw_key[..pos];
                let rest = &raw_key[pos + ".experts.".len()..];
                let parts: Vec<&str> = rest.split('.').collect();
                if parts.len() == 3 && parts[2] == "weight" {
                    if let Ok(e_idx) = parts[0].parse::<usize>() {
                        native_moe_groups
                            .entry((prefix.to_string(), parts[1].to_string()))
                            .or_default()
                            .insert(e_idx, raw_key.clone());
                    }
                }
            }
        }
        for ((prefix, role), exp_map) in native_moe_groups {
            let e_cnt = exp_map.len();
            if e_cnt < 2 {
                continue;
            }
            let mut ordered_keys = Vec::with_capacity(e_cnt);
            let mut expected_shape: Option<[usize; 2]> = None;
            let mut expected_dtype: Option<&str> = None;
            let mut valid = true;
            for e in 0..e_cnt {
                let Some(k) = exp_map.get(&e) else {
                    valid = false;
                    break;
                };
                let entry = &parsed.raw_entries[k];
                let sh = &entry.shape;
                match (expected_shape, expected_dtype) {
                    (None, None) => {
                        expected_shape = Some([sh[0], sh[1]]);
                        expected_dtype = Some(entry.dtype.as_str());
                    }
                    (Some(exp), Some(exp_dt)) if exp != [sh[0], sh[1]] || exp_dt != entry.dtype.as_str() => {
                        valid = false;
                        break;
                    }
                    _ => {}
                }
                ordered_keys.push(k.clone());
            }
            if !valid {
                continue;
            }
            let [m, k] = expected_shape.unwrap();
            let dt_str = expected_dtype.unwrap();
            let elem_bytes: usize = match dt_str {
                "BF16" | "F16" => 2,
                "F8_E4M3" | "I8" => 1,
                _ => continue,
            };
            let expert_bytes = m * k * elem_bytes;
            let total_bytes = e_cnt * expert_bytes;
            let slab_buf = ctx.allocator.alloc_device_buffer(total_bytes.max(NEXTGEN_TENSOR_ALIGN_BYTES))?;
            for (e, raw_key) in ordered_keys.iter().enumerate() {
                let bytes = parsed.read_raw_bytes(raw_key)?;
                ctx.upload_into_device(&slab_buf, (e * expert_bytes) as u64, &bytes)?;
                consumed_raw_keys.insert(raw_key.clone());
            }
            vram_weight_bytes += total_bytes as u64;

            // Stack companion per-expert `.weight_scale` tensors (`BF16[E]` for `F8_E4M3`,
            // `BF16[E, M]` for `I8`) into one contiguous VRAM buffer matching
            // `moe_gemm_3d_{fp8,int8}_passthrough.comp` (`PC_FLAG_HAS_ROW_SCALE`, binding 1).
            let stacked_scale_buf: Option<Arc<VulkanDeviceBuffer>> =
                if matches!(dt_str, "F8_E4M3" | "I8") {
                    let expected_per_expert_elems = if dt_str == "F8_E4M3" { 1usize } else { m };
                    let mut scale_keys = Vec::with_capacity(e_cnt);
                    let mut all_scales_ok = true;
                    for raw_key in &ordered_keys {
                        let Some(stem) = raw_key.strip_suffix(".weight") else {
                            all_scales_ok = false;
                            break;
                        };
                        let sk = format!("{stem}.weight_scale");
                        let Some(s_entry) = parsed.raw_entries.get(&sk) else {
                            all_scales_ok = false;
                            break;
                        };
                        let elems: usize = s_entry.shape.iter().copied().product::<usize>().max(1);
                        let shape_ok = s_entry.dtype == "BF16"
                            && (elems == expected_per_expert_elems
                                || (dt_str == "I8" && elems == 1));
                        if !shape_ok {
                            all_scales_ok = false;
                            break;
                        }
                        scale_keys.push(sk);
                    }
                    if all_scales_ok {
                        let mut stacked_bytes =
                            Vec::with_capacity(e_cnt * expected_per_expert_elems * 2 + 4);
                        for sk in &scale_keys {
                            let s_bytes = parsed.read_raw_bytes(sk)?;
                            if dt_str == "I8" && s_bytes.len() == 2 && m > 1 {
                                for _ in 0..m {
                                    stacked_bytes.extend_from_slice(&s_bytes);
                                }
                            } else {
                                stacked_bytes.extend_from_slice(&s_bytes);
                            }
                            consumed_raw_keys.insert(sk.clone());
                        }
                        if (stacked_bytes.len() & 3) != 0 {
                            stacked_bytes.resize((stacked_bytes.len() + 3) & !3, 0u8);
                        }
                        vram_weight_bytes += stacked_bytes.len() as u64;
                        Some(Arc::new(ctx.alloc_and_upload_device(&stacked_bytes)?))
                    } else {
                        None
                    }
                } else {
                    None
                };

            let slab_name = format!("{prefix}.{role}.native_3d_passthrough");
            weights.insert(
                slab_name.clone(),
                Arc::new(LoadedNextGenWeight {
                    logical_name: slab_name,
                    format_id: FormatId::Passthrough,
                    orig_dtype: dt_str.to_string(),
                    orig_shape: vec![e_cnt, m, k],
                    buf1_header: None,
                    buf2_header: None,
                    weight_buf1: Arc::new(slab_buf),
                    weight_buf2: None,
                    column_shift_buf: stacked_scale_buf,
                    paired_perm_group: None,
                }),
            );
        }

        // 4a-gptq / 4a-nvfp4: Stack split-2D base `.safetensors` GPTQ INT4 and NVFP4 MoE experts
        // into contiguous `[E, M, K]` pure-integer `native_3d_passthrough` slabs (`0 OpTypeFloat`).
        stack_base_quantized_moe_experts_passthrough(
            ctx,
            &parsed,
            &include_key,
            &mut consumed_raw_keys,
            &mut weights,
            &mut vram_weight_bytes,
        )?;

        for (raw_key, entry) in &parsed.raw_entries {
            if !include_key(raw_key)
                || consumed_raw_keys.contains(raw_key)
                || raw_key.ends_with(".verify_inv_perm_u16")
                || raw_key.ends_with(".column_shift_u32")
                || raw_key.ends_with(".col_perm_u16")
                || raw_key.ends_with(".weight_buf1_u32")
                || raw_key.ends_with(".weight_buf2_u32")
                || raw_key.ends_with(".lm_head_fiber_perm_u32")
                || raw_key.ends_with(".row_residual_norm_ceil_u16")
                || raw_key.ends_with(".row_max_anchor_exp_u8")
                || raw_key.ends_with(".attention.bias")
                || raw_key.ends_with(".attention.masked_bias")
                || raw_key.ends_with(".rotary_emb.inv_freq")
            {
                continue;
            }
            let bytes = parsed.read_raw_bytes(raw_key)?;
            vram_weight_bytes += bytes.len() as u64;
            let weight_buf1 = Arc::new(ctx.alloc_and_upload_device(&bytes)?);
            weights.insert(
                raw_key.clone(),
                Arc::new(LoadedNextGenWeight {
                    logical_name: raw_key.clone(),
                    format_id: FormatId::Passthrough,
                    orig_dtype: entry.dtype.clone(),
                    orig_shape: entry.shape.clone(),
                    buf1_header: None,
                    buf2_header: None,
                    weight_buf1,
                    weight_buf2: None,
                    column_shift_buf: None,
                    paired_perm_group: None,
                }),
            );
        }

        // 4. Bind tied tensors (e.g. lm_head.weight -> model.embed_tokens.weight) with 0 duplicate VRAM.
        for (logical_name, desc) in tied_pending {
            let target_ref = desc.tied_target_ref.as_deref().unwrap_or_default();
            let target = weights.get(target_ref).cloned().ok_or_else(|| {
                format!("tied tensor '{logical_name}' references missing target '{target_ref}'")
            })?;
            weights.insert(logical_name, target);
        }

        // 4b. Attach companion `<prefix>.weight_scale` (or `<slab>.weight_scale`) VRAM buffers to Format-7 INT8
        //     and verbatim `Passthrough` `F8_E4M3` / `I8` weights (0 duplicate VRAM).
        let int8_scale_pairs: Vec<(String, Arc<VulkanDeviceBuffer>)> = weights
            .iter()
            .filter_map(|(w_name, w_arc)| {
                let needs_scale = w_arc.column_shift_buf.is_none()
                    && (w_arc.format_id == FormatId::Int8Centered7BitSwarTile
                        || (w_arc.format_id == FormatId::Passthrough
                            && matches!(w_arc.orig_dtype.as_str(), "F8_E4M3" | "I8")));
                if !needs_scale {
                    return None;
                }
                let scale_key = if let Some(prefix) = w_name.strip_suffix(".weight") {
                    format!("{prefix}.weight_scale")
                } else {
                    format!("{w_name}.weight_scale")
                };
                weights
                    .get(&scale_key)
                    .map(|sc| (w_name.clone(), Arc::clone(&sc.weight_buf1)))
            })
            .collect();
        for (w_name, scale_buf) in int8_scale_pairs {
            if let Some(w_arc) = weights.get_mut(&w_name) {
                if let Some(w_mut) = Arc::get_mut(w_arc) {
                    w_mut.column_shift_buf = Some(scale_buf);
                }
            }
        }


        // 4c. Bind unmodified base `.safetensors` GPTQ INT4 and NVFP4 2D Passthrough tensors.
        bind_base_quantized_2d_passthrough(&parsed, &mut weights);

        // 4d. Build load-time `ContiguousGateUpSlab` entries keyed by dense `layer_idx`
        //     (`Appendix B.2`, `0` on-disk `.safetensors` changes, `0` extra SSBO bindings):
        //     - Reuses already row-stacked `gate_up_stacked.weight` (`BF16`/`FP16`) with `0` extra VRAM.
        //     - For unstacked dense `M2`-eligible pairs (`GPTQ`, `NVFP4`, `INT8`, `FP8`, unstacked `BF16`),
        //       packs `[gate_buf1 | up_buf1]` and optional `[gate_buf2 | up_buf2]` via one batched GPU copy
        //       when VRAM headroom permits.
        let mut contiguous_gate_up_slabs: HashMap<usize, Arc<ContiguousGateUpSlab>> =
            HashMap::new();
        let parse_dense_mlp_layer_index = |mlp_prefix: &str| -> Option<usize> {
            if mlp_prefix.contains("experts.") || mlp_prefix.contains("shared_expert") {
                return None;
            }
            let parts: Vec<&str> = mlp_prefix.split('.').collect();
            for window in parts.windows(2) {
                if matches!(window[0], "layers" | "h" | "blocks") {
                    if let Ok(idx) = window[1].parse::<usize>() {
                        return Some(idx);
                    }
                }
            }
            None
        };

        // Pass 4d-1: Zero-copy reuse of load-time row-stacked `gate_up_stacked.weight`.
        for (name, w) in &weights {
            let Some(prefix) = name.strip_suffix(".gate_up_stacked.weight") else {
                continue;
            };
            let Some(layer_idx) = parse_dense_mlp_layer_index(prefix) else {
                continue;
            };
            if w.orig_shape.len() != 2 || w.orig_shape[0] % 32 != 0 {
                continue;
            }
            let intermediate_rows = (w.orig_shape[0] / 2) as u32;
            let input_cols = w.orig_shape[1] as u32;
            contiguous_gate_up_slabs.insert(
                layer_idx,
                Arc::new(ContiguousGateUpSlab {
                    format_id: w.format_id,
                    intermediate_rows,
                    input_cols,
                    buf1_combined: Arc::clone(&w.weight_buf1),
                    up_buf1_u32_offset: 0,
                    buf2_combined: w.weight_buf2.clone(),
                    up_buf2_u32_offset: 0,
                    column_shift_buf: w.column_shift_buf.clone(),
                }),
            );
        }

        // Pass 4d-2: Pair unstacked dense `gate_proj.weight` + `up_proj.weight` into contiguous slabs.
        let mut separate_gate_up_candidates: Vec<(usize, Arc<LoadedNextGenWeight>, Arc<LoadedNextGenWeight>)> =
            Vec::new();
        for (name, gate_w) in &weights {
            let Some(prefix) = name.strip_suffix(".gate_proj.weight") else {
                continue;
            };
            let Some(layer_idx) = parse_dense_mlp_layer_index(prefix) else {
                continue;
            };
            if contiguous_gate_up_slabs.contains_key(&layer_idx) {
                continue;
            }
            let eligible_fmt = matches!(
                gate_w.format_id,
                FormatId::GptqInt4SplitThreeBitCore
                    | FormatId::Nvfp4E2M1Delta4Scales
                    | FormatId::Int8Centered7BitSwarTile
                    | FormatId::Fp8E4M3SevenOctaveSplitDraft
                    | FormatId::Bf16SubtractiveSevenOctave
            );
            if !eligible_fmt {
                continue;
            }
            let up_name = format!("{prefix}.up_proj.weight");
            let Some(up_w) = weights.get(&up_name) else {
                continue;
            };
            if up_w.format_id != gate_w.format_id
                || gate_w.orig_shape.len() != 2
                || up_w.orig_shape != gate_w.orig_shape
                || gate_w.orig_shape[0] % 16 != 0
                || gate_w.weight_buf2.is_some() != up_w.weight_buf2.is_some()
            {
                continue;
            }
            let same_shift = match (&gate_w.column_shift_buf, &up_w.column_shift_buf) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            };
            if !same_shift {
                continue;
            }
            separate_gate_up_candidates.push((layer_idx, Arc::clone(gate_w), Arc::clone(up_w)));
        }
        separate_gate_up_candidates.sort_by_key(|(idx, _, _)| *idx);

        if !separate_gate_up_candidates.is_empty() {
            let align_bytes = |n: usize| -> usize {
                let a = NEXTGEN_TENSOR_ALIGN_BYTES;
                n.div_ceil(a).saturating_mul(a)
            };
            let projected_slab_bytes: u64 = separate_gate_up_candidates
                .iter()
                .map(|(_, g, u)| {
                    let b1 = align_bytes(g.weight_buf1.byte_len) + align_bytes(u.weight_buf1.byte_len);
                    let b2 = match (&g.weight_buf2, &u.weight_buf2) {
                        (Some(gb2), Some(ub2)) => {
                            align_bytes(gb2.byte_len) + align_bytes(ub2.byte_len)
                        }
                        _ => 0,
                    };
                    (b1 + b2) as u64
                })
                .sum();
            let heap_cap = ctx.caps.memory_types.device_local_heap_bytes;
            let headroom_ok = heap_cap == 0
                || vram_weight_bytes.saturating_add(projected_slab_bytes)
                    <= heap_cap.saturating_mul(7) / 8;
            if headroom_ok {
                let mut copy_rec = ctx.begin_recording(true)?;
                let mut any_copied = false;
                for (layer_idx, gate_w, up_w) in separate_gate_up_candidates {
                    let g_b1_len = gate_w.weight_buf1.byte_len;
                    let u_b1_len = up_w.weight_buf1.byte_len;
                    let up_b1_byte_off = align_bytes(g_b1_len);
                    let total_b1_bytes = up_b1_byte_off + align_bytes(u_b1_len);
                    let Ok(up_buf1_u32_offset) = u32::try_from(up_b1_byte_off / 4) else {
                        continue;
                    };
                    let buf1_combined =
                        Arc::new(ctx.allocator.alloc_device_buffer(total_b1_bytes.max(NEXTGEN_TENSOR_ALIGN_BYTES))?);
                    copy_rec.copy_buffer(
                        gate_w.weight_buf1.raw_buffer(),
                        buf1_combined.raw_buffer(),
                        0,
                        0,
                        g_b1_len as u64,
                    );
                    copy_rec.copy_buffer(
                        up_w.weight_buf1.raw_buffer(),
                        buf1_combined.raw_buffer(),
                        0,
                        up_b1_byte_off as u64,
                        u_b1_len as u64,
                    );
                    vram_weight_bytes += total_b1_bytes as u64;
                    any_copied = true;

                    let (buf2_combined, up_buf2_u32_offset) =
                        if let (Some(gb2), Some(ub2)) = (&gate_w.weight_buf2, &up_w.weight_buf2) {
                            let up_b2_byte_off = align_bytes(gb2.byte_len);
                            let total_b2_bytes = up_b2_byte_off + align_bytes(ub2.byte_len);
                            if let Ok(u32_off) = u32::try_from(up_b2_byte_off / 4) {
                                let b2_dev = Arc::new(ctx.allocator.alloc_device_buffer(
                                    total_b2_bytes.max(NEXTGEN_TENSOR_ALIGN_BYTES),
                                )?);
                                copy_rec.copy_buffer(
                                    gb2.raw_buffer(),
                                    b2_dev.raw_buffer(),
                                    0,
                                    0,
                                    gb2.byte_len as u64,
                                );
                                copy_rec.copy_buffer(
                                    ub2.raw_buffer(),
                                    b2_dev.raw_buffer(),
                                    0,
                                    up_b2_byte_off as u64,
                                    ub2.byte_len as u64,
                                );
                                vram_weight_bytes += total_b2_bytes as u64;
                                (Some(b2_dev), u32_off)
                            } else {
                                (None, 0)
                            }
                        } else {
                            (None, 0)
                        };

                    contiguous_gate_up_slabs.insert(
                        layer_idx,
                        Arc::new(ContiguousGateUpSlab {
                            format_id: gate_w.format_id,
                            intermediate_rows: gate_w.orig_shape[0] as u32,
                            input_cols: gate_w.orig_shape[1] as u32,
                            buf1_combined,
                            up_buf1_u32_offset,
                            buf2_combined,
                            up_buf2_u32_offset,
                            column_shift_buf: gate_w.column_shift_buf.clone(),
                        }),
                    );
                }
                if any_copied {
                    let copy_cmd = copy_rec.finish()?;
                    ctx.submit_and_wait(&copy_cmd)?;
                }
            }
        }

        // 5. Upload optional `lm_head` `MatrixBlockFibers` sidecar table once at load time (`0` D2H).
        let mut upload_optional_lm_head_sidecar =
            |suffix: &str| -> Result<Option<(Arc<VulkanDeviceBuffer>, Vec<u8>)>, String> {
                let candidate_key = parsed
                    .raw_entries
                    .keys()
                    .find(|name| name.ends_with(suffix))
                    .cloned();
                let Some(key) = candidate_key else {
                    return Ok(None);
                };
                let bytes = parsed.read_raw_bytes(&key)?;
                vram_weight_bytes += bytes.len() as u64;
                let device_buf = ctx.alloc_and_upload_device(&bytes)?;
                Ok(Some((Arc::new(device_buf), bytes)))
            };
        let (lm_head_fiber_perm_buf, lm_head_fiber_perm_host) =
            match upload_optional_lm_head_sidecar(".lm_head_fiber_perm_u32")? {
                Some((device_buf, bytes)) => {
                    if bytes.len() % 4 != 0 {
                        return Err(format!(
                            "lm_head_fiber_perm_u32 byte length {} is not a multiple of 4",
                            bytes.len()
                        ));
                    }
                    let host_perm: Arc<[u32]> = bytes
                        .chunks_exact(4)
                        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                        .collect::<Vec<u32>>()
                        .into();
                    (Some(device_buf), Some(host_perm))
                }
                None => (None, None),
            };

        Ok(Self {
            is_nextgen_quantized: parsed.is_nextgen_quantized,
            speculative_mode: parsed.speculative_mode,
            total_file_bytes: parsed.total_file_bytes,
            vram_weight_bytes,
            weights,
            shared_column_shifts,
            contiguous_gate_up_slabs,
            lm_head_fiber_perm_buf,
            lm_head_fiber_perm_host,
        })
    }
}

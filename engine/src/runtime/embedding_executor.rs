// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Direct `O(1)` per-token vocabulary embedding gather (`Y[tok] = W[token_ids[tok]]`) across
//! AMD Heterogeneous-Compute Interface for Portability (`HIP`) device `VRAM` and CPU.
//!
//! Executes in chronological order from integer token-identifier decoding (`I32`, `U32`, `I64`)
//! and single-row `V3` plane reconstruction (`decode_row_from_v3_payload`) through multi-chunk row
//! routing (`Lsi4Runtime::decode_single_row_v3`) up to `Lsi4Runtime::exec_embed_desc`.
//!
//! Used by: `crate::runtime::c_abi_exports` (`lsi4_exec_embed_desc`, `lsi4_embed_gather`) and re-exported on `Lsi4Runtime`.
//! Calls: `crate::common::{dtypes, float_formats, gpu_abi_layout}`, `crate::codec`,
//! `crate::backends::{cpu, hip}`, and `crate::runtime::{pointer_and_aux, plan_binder}`.

use crate::backends::cpu::{
    cpu_embed_gather_exact, decode_float_elem_f64, decode_int_fp4_elem_f32,
};
use crate::backends::hip::stream_workspace::NUM_COLD_STAGING_SLOTS;
use crate::backends::hip::HipBuffer;
use crate::backends::vulkan::{VulkanBackend, VulkanDeviceBuffer, VulkanImportedDmabuf};
use crate::codec::cascade_selector::{decode_v3_single_block_to_f64, stream_v2_compat_blocks_f64};
use crate::codec::exact_funnel_planes::{
    decode_exp_delta_split_block64_f64, is_supported_funnel_plane_a_subfmt,
};
use crate::codec::{
    block64_rademacher_signs, csr_patch_record_count, decode_csr_patch_record_f64,
    decode_funnel_plane_b_row_f64, decode_swizzled_tile_rows_f64, fwht64_ortho_f64,
    is_split3_plane_b, parse_gpu_exec_meta_from_payload, visit_dyadic_outliers_in_meta,
};
use crate::common::dtypes::{
    dtype_byte_len, DtypeCode, LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32, LSI4_DTYPE_F64,
    LSI4_DTYPE_F8_E5M2, LSI4_DTYPE_I32, LSI4_DTYPE_I64, LSI4_DTYPE_U32,
};
use crate::common::float_formats::{
    f16_bits_to_f32, f32_to_bf16_bits_rne_nan_safe, f32_to_f16_bits_rne_safe,
};
use crate::common::gpu_abi_layout::{
    lookup_swizzled_tile_in_plane, lookup_v3_block_body_in_plane, parse_swizzled_tile_plane_header,
    parse_v3_payload_directory_slice, v3_plane_slice, Lsi4AuxTensors, TensorRuntimeDesc,
    DESC_FLAG_IS_MULTI_CHUNK_PLANES, ENC_BLOCK_CSR_PATCH, ENC_PASSTHROUGH, ENC_SPLIT3_BF16,
    ENC_LEGACY_CASCADE_V2_COMPAT, LSI4_BACKEND_HIP, LSI4_BACKEND_VULKAN,
    LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS, LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS,
    PLANE_FLAG_CSR_PATCH, PLANE_FLAG_H64, PLANE_FLAG_INDEXED_BLOCKS, PLANE_FLAG_PLANE_B,
    PLANE_FLAG_SIDEBAND, PLANE_FLAG_SWIZZLED_EVEN_ODD,
};
use crate::runtime::plan_binder::{
    Lsi4EmbedPlan, Lsi4Runtime, PrecompiledEmbedFast, V3HipPlan, VulkanEmbedPlan,
    VulkanMultiChunkEmbedPlan,
};
use crate::runtime::pointer_and_aux::{
    classify_ptr_safe_with_vk, effective_v3_sign_seed, offset_ptr_loc, parse_multi_chunk_dir,
    read_ptr_to_host_with_vk, slice_aux_for_row_chunk, write_elem_from_f64,
    write_host_to_ptr_with_vk,
    AuxCompanionHost, PtrLocation, ResolvedAux, COMP_SCALE_BLOCK2D_INV, COMP_SCALE_GROUP_KMAJ,
    COMP_SCALE_GROUP_ROWMAJ,
};
use std::ffi::c_void;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;

/// Read token index `tok` from little-endian `bytes` as a signed 64-bit integer (`I32`, `U32`, or `I64`).
///
/// Mathematical exactness: Sign-extends `I32`, zero-extends `U32`, and reads `I64` bit-for-bit so
/// negative out-of-range indices are caught before vocabulary table indexing.
///
/// Used by: `Lsi4Runtime::exec_embed_desc`.
/// Calls: `i32::from_le_bytes`, `u32::from_le_bytes`, `i64::from_le_bytes`.
fn read_token_id_i64(bytes: &[u8], tok: usize, id_dtype: u8) -> Result<i64, String> {
    match id_dtype {
        LSI4_DTYPE_I32 => {
            let o = tok * 4;
            if o + 4 > bytes.len() {
                return Err("token_ids i32 buffer truncated".to_string());
            }
            Ok(i32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as i64)
        }
        LSI4_DTYPE_U32 => {
            let o = tok * 4;
            if o + 4 > bytes.len() {
                return Err("token_ids u32 buffer truncated".to_string());
            }
            Ok(u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as i64)
        }
        _ => {
            let o = tok * 8;
            if o + 8 > bytes.len() {
                return Err("token_ids i64 buffer truncated".to_string());
            }
            Ok(i64::from_le_bytes(bytes[o..o + 8].try_into().unwrap()))
        }
    }
}

/// Reconstruct a single vocabulary row `row` (`[0..k)`) in `f64` from a V3 compressed payload
/// without decoding any unrequested rows (`O(K)` work per token).
///
/// Mathematical exactness: Sums natural and `H_64`-rotated planes, `CSR` outlier records, and paired
/// `ENC_SPLIT3_BF16` (`Plane-A | Plane-B`) blocks for `row`, applies the exact inverse orthogonal `H_64`
/// Walsh-Hadamard transform, and rounds `H_64`-only `BF16`/`F16` rows back to native precision via
/// round-to-nearest-even (`f32_to_bf16_bits_rne_nan_safe` / `f32_to_f16_bits_rne_safe`).
///
/// Used by: `Lsi4Runtime::decode_single_row_v3`.
/// Calls: `parse_v3_payload_directory`, `v3_plane_slice`, `stream_cascade_v2_compat_blocks`,
/// `lookup_swizzled_tile_in_plane`, `decode_swizzled_tile_rows_f64`, `lookup_v3_block_body_in_plane`,
/// `decode_split3_two_plane_block64`, `decode_v3_single_block_to_f64`, `fwht64_ortho_f64`.
fn decode_row_from_v3_payload(
    desc: &TensorRuntimeDesc,
    payload: &[u8],
    row: usize,
    total_rows: usize,
    k: usize,
) -> Result<Vec<f64>, String> {
    let (hdr, entries) = parse_v3_payload_directory_slice(payload)?;
    let blk_size = hdr.block_size.max(16) as usize;
    let total_elems = total_rows * k;
    let row_start = row * k;
    let row_end = row_start + k;
    let mut nat_vals = vec![0.0f64; k];
    let num_b64 = k.div_ceil(64);
    let mut h64_buf = if entries.iter().any(|e| (e.plane_flags & PLANE_FLAG_H64) != 0) {
        vec![[0.0f64; 64]; num_b64]
    } else {
        Vec::new()
    };
    let mut h64_used = vec![false; num_b64];

    let split3_b_opt = entries
        .iter()
        .find(|e| e.encoding == ENC_SPLIT3_BF16 && (e.plane_flags & PLANE_FLAG_PLANE_B) != 0);
    let split3_b_slice = match split3_b_opt {
        Some(eb) => Some((eb, v3_plane_slice(payload, eb)?)),
        None => None,
    };
    if let Some((eb, sb)) = split3_b_slice {
        if (eb.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0 && is_split3_plane_b(sb) {
            if let Some(pa) = entries.iter().find(|e| {
                (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                    && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                    && (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0
                    && v3_plane_slice(payload, e)
                        .ok()
                        .and_then(|s| parse_swizzled_tile_plane_header(s).ok())
                        .is_some_and(|sh| {
                            sh.idx_offset == 0 && is_supported_funnel_plane_a_subfmt(sh.subfmt)
                        })
            }) {
                let pa_slice = v3_plane_slice(payload, pa)?;
                let nat_dt = DtypeCode::from_u8(desc.native_dtype).unwrap_or(DtypeCode::BF16);
                decode_funnel_plane_b_row_f64(
                    nat_dt,
                    pa_slice,
                    sb,
                    total_rows,
                    k,
                    row,
                    &mut nat_vals,
                )?;
                return Ok(nat_vals);
            }
        }
    }
    let has_csr = entries
        .iter()
        .any(|e| (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0);
    let saw_nat_csr_plane = entries.iter().any(|e| {
        (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0
            && (e.plane_flags & PLANE_FLAG_H64) == 0
            && e.encoding == ENC_BLOCK_CSR_PATCH
    });

    for e in entries {
        if (e.plane_flags & PLANE_FLAG_SIDEBAND) != 0 || e.tier_id == 0 || e.tier_id >= 0x80 {
            continue;
        }
        if e.encoding == ENC_SPLIT3_BF16 && (e.plane_flags & PLANE_FLAG_PLANE_B) != 0 {
            continue;
        }
        let pslice = v3_plane_slice(payload, e)?;
        let is_h64 = (e.plane_flags & PLANE_FLAG_H64) != 0;
        if (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0 && e.encoding == ENC_BLOCK_CSR_PATCH {
            let cnt = csr_patch_record_count(pslice, e.elem_dtype)?;
            for i in 0..cnt {
                let (e_idx, val, is_neg_zero) = decode_csr_patch_record_f64(pslice, i, e.elem_dtype);
                if e_idx >= row_start && e_idx < row_end {
                    let kk = e_idx - row_start;
                    if is_h64 && !h64_buf.is_empty() {
                        h64_buf[kk / 64][kk % 64] += val;
                        h64_used[kk / 64] = true;
                    } else if is_neg_zero {
                        if nat_vals[kk] == 0.0 {
                            nat_vals[kk] = -0.0;
                        }
                    } else {
                        nat_vals[kk] += val;
                    }
                }
            }
            continue;
        }
        if e.encoding == ENC_LEGACY_CASCADE_V2_COMPAT {
            stream_v2_compat_blocks_f64(desc, e, pslice, total_elems, |base, vals, valid| {
                if base >= row_end {
                    return Ok(false);
                }
                if base + valid > row_start {
                    for j in 0..valid {
                        let ge = base + j;
                        if ge >= row_start && ge < row_end {
                            nat_vals[ge - row_start] += vals[j];
                        }
                    }
                }
                Ok(base + valid < row_end)
            })?;
            continue;
        }

        if (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0 {
            let shdr = parse_swizzled_tile_plane_header(pslice)?;
            let nat_dt = DtypeCode::from_u8(desc.native_dtype).unwrap_or(DtypeCode::BF16);
            let elem_dt = DtypeCode::from_u8(if e.elem_dtype != 0 {
                e.elem_dtype
            } else {
                desc.native_dtype
            })
            .unwrap_or(nat_dt);
            let blocks_per_row = (shdr.blocks_per_row as usize).max(k.div_ceil(64)).max(1);
            let tile_m = row / 16;
            let r_in_tile = row % 16;
            for col_blk in 0..blocks_per_row {
                let tile_id = tile_m * blocks_per_row + col_blk;
                if let Some(t_idx) = lookup_swizzled_tile_in_plane(&shdr, pslice, tile_id)? {
                    let rows16 =
                        decode_swizzled_tile_rows_f64(pslice, &shdr, t_idx, nat_dt, elem_dt)?;
                    for j in 0..64 {
                        let kk = col_blk * 64 + j;
                        if kk < k {
                            if is_h64 && !h64_buf.is_empty() {
                                h64_buf[col_blk][j] += rows16[r_in_tile][j];
                                h64_used[col_blk] = true;
                            } else if nat_vals[kk] == 0.0
                                && !nat_vals[kk].is_sign_negative()
                                && rows16[r_in_tile][j] == 0.0
                                && rows16[r_in_tile][j].is_sign_negative()
                            {
                                nat_vals[kk] = -0.0;
                            } else {
                                nat_vals[kk] += rows16[r_in_tile][j];
                            }
                        }
                    }
                }
            }
            continue;
        }

        if (e.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0 && e.encoding == ENC_PASSTHROUGH {
            for kk in 0..k {
                let v = if matches!(desc.native_dtype, LSI4_DTYPE_F8_E5M2..=LSI4_DTYPE_F64) {
                    decode_float_elem_f64(pslice, row_start + kk, desc.native_dtype)
                } else {
                    decode_int_fp4_elem_f32(pslice, row_start + kk, desc.native_dtype) as f64
                };
                nat_vals[kk] += v;
            }
            continue;
        }
        let min_blk = row_start / blk_size;
        let max_blk = (row_end - 1) / blk_size;
        let total_blks = total_elems.div_ceil(blk_size);
        for blk_id in min_blk..=max_blk {
            if let Some(body) = lookup_v3_block_body_in_plane(e, pslice, blk_id, total_blks)? {
                let base = blk_id * blk_size;
                let valid = (total_elems - base).min(blk_size);
                let mut vals = [0.0f64; 64];
                if e.encoding == ENC_SPLIT3_BF16 && blk_size == 64 {
                    let body_b = match split3_b_slice {
                        Some((eb, sb)) => {
                            lookup_v3_block_body_in_plane(eb, sb, blk_id, total_blks)?
                        }
                        None => None,
                    };
                    let split_dt = DtypeCode::from_u8(desc.native_dtype).ok_or_else(|| {
                        format!("unsupported ENC_SPLIT3_BF16 dtype {}", desc.native_dtype)
                    })?;
                    decode_exp_delta_split_block64_f64(split_dt, body, body_b, &mut vals)?;
                } else {
                    decode_v3_single_block_to_f64(
                        desc.native_dtype,
                        e,
                        blk_size,
                        valid,
                        body,
                        &mut vals[..valid],
                    )?;
                }
                for j in 0..valid {
                    let g = base + j;
                    if g >= row_start && g < row_end {
                        let kk = g - row_start;
                        if is_h64 && !h64_buf.is_empty() {
                            h64_buf[kk / 64][kk % 64] += vals[j];
                            h64_used[kk / 64] = true;
                        } else {
                            nat_vals[kk] += vals[j];
                        }
                    }
                }
            }
        }
    }

    let mut has_dyadic_strips = false;
    if !saw_nat_csr_plane {
        if let Some((_moff, meta_hdr, mslice)) = parse_gpu_exec_meta_from_payload(payload)? {
            if (meta_hdr.meta_flags_u32
                & (LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS | LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS))
                != 0
            {
                visit_dyadic_outliers_in_meta(&meta_hdr, mslice, |rg, kg, vf, is_nz| {
                    if rg == row && kg < k {
                        has_dyadic_strips = true;
                        if is_nz {
                            if nat_vals[kg] == 0.0 {
                                nat_vals[kg] = -0.0;
                            }
                        } else {
                            nat_vals[kg] += vf;
                        }
                    }
                })?;
            }
        }
    }

    if !h64_buf.is_empty() {
        let eff_seed = effective_v3_sign_seed(desc.sign_seed_u64, payload);
        let snap_native = matches!(desc.native_dtype, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16)
            && !has_csr
            && !has_dyadic_strips;
        for b in 0..num_b64 {
            if h64_used[b] {
                let col_blk = b as u64;
                let sbits = block64_rademacher_signs(eff_seed, col_blk);
                let mut tmp = h64_buf[b];
                fwht64_ortho_f64(&mut tmp);
                for j in 0..64 {
                    let kk = b * 64 + j;
                    if kk < k {
                        let inv = if ((sbits >> j) & 1) != 0 {
                            -tmp[j]
                        } else {
                            tmp[j]
                        };
                        let mut v = nat_vals[kk] + inv;
                        if snap_native {
                            let vf = v as f32;
                            v = if desc.native_dtype == LSI4_DTYPE_F16 {
                                f16_bits_to_f32(f32_to_f16_bits_rne_safe(vf)) as f64
                            } else {
                                f32::from_bits((f32_to_bf16_bits_rne_nan_safe(vf) as u32) << 16)
                                    as f64
                            };
                        }
                        nat_vals[kk] = v;
                    }
                }
            }
        }
    }
    Ok(nat_vals)
}

impl Lsi4Runtime {
    /// Locate the single-chunk or multi-chunk (`L3MC`) payload slice containing vocabulary row `row`
    /// and decode its `k` columns via `decode_row_from_v3_payload`.
    ///
    /// Used by: `Lsi4Runtime::exec_embed_desc`.
    /// Calls: `parse_multi_chunk_dir`, `decode_row_from_v3_payload`.
    fn decode_single_row_v3(
        &self,
        desc: &TensorRuntimeDesc,
        planes: &[u8],
        row: usize,
        _v_rows: usize,
        k: usize,
    ) -> Result<Vec<f64>, String> {
        if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0 {
            let chunks = parse_multi_chunk_dir(planes)?;
            let mut row_cursor = 0usize;
            for (rel_off, byte_len, orig_rows) in chunks {
                if row >= row_cursor && row < row_cursor + orig_rows {
                    let sub = &planes[rel_off..rel_off + byte_len];
                    let local_r = row - row_cursor;
                    return decode_row_from_v3_payload(desc, sub, local_r, orig_rows, k);
                }
                row_cursor += orig_rows;
            }
            return Err("embedding row out of multi-chunk range".to_string());
        }
        decode_row_from_v3_payload(desc, planes, row, desc.m_rows as usize, k)
    }

    /// Gather `n_tokens` embedding rows (`[n_tokens, k_cols]`) from compressed or passthrough vocabulary
    /// table `planes_ptr` (`[m_rows, k_cols]`) indexed by `token_ids_ptr` (`I32`, `U32`, or `I64`).
    ///
    /// Executes directly inside HIP device `VRAM` via `launch_v3_embed_gather_gpu` when available (`0`
    /// device-to-host table copies), falling back to `O(1)` per-token CPU row decoding (`decode_single_row_v3`
    /// or `cpu_embed_gather_exact`).
    ///
    /// Used by: `c_abi_exports::lsi4_exec_embed_desc`, `c_abi_exports::lsi4_embed_gather`, and parity tests.
    /// Calls: `Lsi4Runtime::try_get_or_build_v3_hip_plan`, `HipBackend::launch_v3_embed_gather_gpu`,
    /// `cpu_embed_gather_exact`, `Lsi4Runtime::decode_single_row_v3`, `write_elem_from_f64`.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_embed_desc(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        aux_opt: Option<&Lsi4AuxTensors>,
        token_ids_ptr: *const c_void,
        id_dtype: u8,
        y_ptr: *mut c_void,
        out_dtype: u8,
        n_tokens: u32,
        mem_flags: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        self.exec_embed_desc_with_aux(
            desc,
            planes_ptr,
            planes_len,
            aux_opt,
            None,
            token_ids_ptr,
            id_dtype,
            y_ptr,
            out_dtype,
            n_tokens,
            mem_flags,
            hip_stream,
        )
    }

    /// Execute vocabulary embedding gather either resolving `aux_opt` dynamically or reusing a
    /// pre-resolved `(ResolvedAux, planes_mem_flags)` pair bound inside `Lsi4EmbedPlan`.
    ///
    /// Used by: `exec_embed_desc` and `exec_embed_plan`.
    /// Calls: `resolve_aux_bundle`, `classify_ptr_safe`, `HipBackend::launch_v3_embed_gather_gpu`,
    /// `cpu_embed_gather_exact`, `decode_single_row_v3`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_embed_desc_with_aux(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        aux_opt: Option<&Lsi4AuxTensors>,
        pre_resolved_aux: Option<(&ResolvedAux, u32)>,
        token_ids_ptr: *const c_void,
        id_dtype: u8,
        y_ptr: *mut c_void,
        out_dtype: u8,
        n_tokens: u32,
        mem_flags: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let v_rows = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        let n = n_tokens as usize;
        if v_rows == 0 || k == 0 {
            return Err("invalid embedding shape".to_string());
        }
        if n == 0 {
            return Ok(());
        }
        if planes_ptr.is_null() || token_ids_ptr.is_null() || y_ptr.is_null() {
            return Err("null pointer in lsi4_exec_embed_desc".to_string());
        }
        let id_d = if id_dtype == 0 {
            LSI4_DTYPE_I64
        } else {
            id_dtype
        };
        let out_d = if out_dtype == 0 {
            desc.native_dtype
        } else {
            out_dtype
        };
        let hip_ref = self.hip.as_ref();
        let vk_ref = self.vulkan.as_ref();
        let (aux, planes_mem_flags) = if let Some((pre_aux, p_mem)) = pre_resolved_aux {
            (pre_aux.clone(), p_mem)
        } else {
            (
                self.resolve_aux_bundle(desc, aux_opt, mem_flags, hip_stream)?,
                mem_flags,
            )
        };
        let planes_loc = classify_ptr_safe_with_vk(planes_ptr, planes_mem_flags, hip_ref, vk_ref);
        let ids_loc = classify_ptr_safe_with_vk(token_ids_ptr, mem_flags, hip_ref, vk_ref);
        let y_loc = classify_ptr_safe_with_vk(y_ptr, mem_flags, hip_ref, vk_ref);
        let ids_byte_len = dtype_byte_len(id_d, n);
        let y_byte_len = dtype_byte_len(out_d, n * k);

        // Zero-D2H Direct Vulkan GPU Embedding Gather (`embed_gather_{raw,v3}`)
        if self.active_backend == LSI4_BACKEND_VULKAN
            && (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) == 0
            && matches!(out_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
            && matches!(id_d, LSI4_DTYPE_I32 | LSI4_DTYPE_U32 | LSI4_DTYPE_I64)
            && !aux.gptq_k_major
        {
            if let Some(vk) = self.vulkan.as_ref().filter(|v| v.has_v03_linear_shaders()) {
                if matches!(ids_loc, PtrLocation::Host) {
                    let s = unsafe {
                        std::slice::from_raw_parts(token_ids_ptr as *const u8, ids_byte_len)
                    };
                    for tok in 0..n {
                        let tid = read_token_id_i64(s, tok, id_d)?;
                        if tid < 0 || (tid as usize) >= v_rows {
                            return Err(format!(
                                "lsi4_exec_embed_desc token_id {} out of range [0, {})",
                                tid, v_rows
                            ));
                        }
                    }
                } else if matches!(ids_loc, PtrLocation::Null) {
                    return Err("null token_ids_ptr in lsi4_exec_embed_desc".to_string());
                }
                if let Some(vk_embed) = self.try_build_vulkan_embed_plan(
                    desc,
                    planes_ptr,
                    planes_len,
                    planes_loc,
                    &aux,
                    vk,
                )? {
                    return self.exec_vulkan_embed_plan_with_loc(
                        vk,
                        &vk_embed,
                        token_ids_ptr,
                        id_d,
                        y_ptr,
                        out_d,
                        ids_loc,
                        y_loc,
                        n_tokens,
                        hip_stream,
                    );
                }
            }
        }

        // Zero-D2H Direct VRAM Embedding Gather (`lsi4_v3_embed_gather_gpu`)
        if self.active_backend == LSI4_BACKEND_HIP
            && k >= 64
            && (k % 64) == 0
            && matches!(out_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
            && matches!(id_d, LSI4_DTYPE_I32 | LSI4_DTYPE_U32 | LSI4_DTYPE_I64)
            && !aux.gptq_k_major
        {
            if let Some(hip) = self.hip.as_ref() {
                if hip.has_matrix_core_kernels() {
                    let mut host_ids_valid = true;
                    if matches!(ids_loc, PtrLocation::Host) {
                        let s = unsafe {
                            std::slice::from_raw_parts(token_ids_ptr as *const u8, ids_byte_len)
                        };
                        for tok in 0..n {
                            let tid = read_token_id_i64(s, tok, id_d)?;
                            if tid < 0 || (tid as usize) >= v_rows {
                                return Err(format!(
                                    "lsi4_exec_embed_desc token_id {} out of range [0, {})",
                                    tid, v_rows
                                ));
                            }
                        }
                    } else if matches!(ids_loc, PtrLocation::Null) {
                        host_ids_valid = false;
                    }

                    if host_ids_valid && (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0 {
                        if let Ok(chunks) = self.parse_multi_chunk_dir_any_loc(
                            planes_ptr, planes_len, planes_loc, hip, hip_stream,
                        ) {
                            let mut raw_chunks: Vec<(
                                usize,
                                usize,
                                TensorRuntimeDesc,
                                *const c_void,
                                usize,
                                PtrLocation,
                                Arc<V3HipPlan>,
                            )> = Vec::with_capacity(chunks.len());
                            let mut row_cursor = 0usize;
                            let mut all_ok = !chunks.is_empty();
                            for (rel_off, blen, chunk_rows) in chunks {
                                if chunk_rows == 0
                                    || row_cursor + chunk_rows > v_rows
                                    || rel_off + blen > planes_len
                                {
                                    all_ok = false;
                                    break;
                                }
                                let Some(sub_aux) =
                                    slice_aux_for_row_chunk(&aux, row_cursor, chunk_rows, k)
                                else {
                                    all_ok = false;
                                    break;
                                };
                                let mut sub_desc = *desc;
                                sub_desc.m_rows = chunk_rows as u32;
                                sub_desc.flags &= !DESC_FLAG_IS_MULTI_CHUNK_PLANES;
                                sub_desc.planes_byte_len = blen as u64;
                                let (sub_ptr, sub_loc) =
                                    offset_ptr_loc(planes_ptr, planes_loc, rel_off);
                                if matches!(sub_loc, PtrLocation::Null) {
                                    return Err("null planes".to_string());
                                }
                                let Some(plan) = self.try_get_or_build_v3_hip_plan(
                                    &sub_desc,
                                    sub_ptr,
                                    blen,
                                    sub_loc,
                                    &sub_aux,
                                    hip,
                                    hip_stream,
                                )?
                                else {
                                    all_ok = false;
                                    break;
                                };
                                if !plan.can_run_embed_gpu {
                                    all_ok = false;
                                    break;
                                }
                                raw_chunks.push((
                                    row_cursor, chunk_rows, sub_desc, sub_ptr, blen, sub_loc, plan,
                                ));
                                row_cursor += chunk_rows;
                            }
                            if all_ok && row_cursor == v_rows {
                                let step_seq =
                                    self.begin_non_sibling_step_seq_on_hip(hip, hip_stream, None);
                                let use_cold_slots = raw_chunks.len() <= NUM_COLD_STAGING_SLOTS;
                                let mut chunk_items: Vec<(
                                    usize,
                                    usize,
                                    *const c_void,
                                    Option<HipBuffer<u8>>,
                                    Arc<V3HipPlan>,
                                )> = Vec::with_capacity(raw_chunks.len());
                                for (
                                    ci,
                                    (row_off, cm, sub_desc, sub_ptr, blen, sub_loc, plan),
                                ) in raw_chunks.into_iter().enumerate()
                                {
                                    let (dev_p, tmp_b) = match sub_loc {
                                        PtrLocation::HipDevice(dp) => {
                                            if let Some(ref b) = plan.resident_planes_buf {
                                                (b.as_raw_ptr() as *const c_void, None)
                                            } else {
                                                (dp as *const c_void, None)
                                            }
                                        }
                                        PtrLocation::Host => {
                                            if let Some(ref b) = plan.resident_planes_buf {
                                                (b.as_raw_ptr() as *const c_void, None)
                                            } else if use_cold_slots {
                                                let s = unsafe {
                                                    std::slice::from_raw_parts(
                                                        sub_ptr as *const u8,
                                                        blen,
                                                    )
                                                };
                                                let p = self.stage_cold_host_slice_on_hip(
                                                    hip,
                                                    hip_stream,
                                                    &sub_desc,
                                                    s,
                                                    ci as u64,
                                                    0,
                                                    step_seq,
                                                )?;
                                                (p, None)
                                            } else {
                                                let s = unsafe {
                                                    std::slice::from_raw_parts(
                                                        sub_ptr as *const u8,
                                                        blen,
                                                    )
                                                };
                                                let b = hip.alloc_bytes(blen.max(4))?;
                                                hip.upload_bytes_async(
                                                    b.as_raw_ptr(),
                                                    s,
                                                    hip_stream,
                                                )?;
                                                let p = b.as_raw_ptr() as *const c_void;
                                                (p, Some(b))
                                            }
                                        }
                                        PtrLocation::Null => unreachable!(),
                                    };
                                    chunk_items.push((row_off, cm, dev_p, tmp_b, plan));
                                }
                                let mut owned_ids: Option<HipBuffer<u8>> = None;
                                let ids_dev: *const c_void = match ids_loc {
                                    PtrLocation::HipDevice(dp) => dp as *const c_void,
                                    PtrLocation::Host => {
                                        let s = unsafe {
                                            std::slice::from_raw_parts(
                                                token_ids_ptr as *const u8,
                                                ids_byte_len,
                                            )
                                        };
                                        let b = hip.alloc_bytes(ids_byte_len.max(4))?;
                                        hip.upload_bytes_async(b.as_raw_ptr(), s, hip_stream)?;
                                        let p = b.as_raw_ptr() as *const c_void;
                                        owned_ids = Some(b);
                                        p
                                    }
                                    PtrLocation::Null => unreachable!(),
                                };
                                let mut owned_y: Option<HipBuffer<u8>> = None;
                                let y_dev: *mut c_void = match y_loc {
                                    PtrLocation::HipDevice(dp) => dp,
                                    PtrLocation::Host => {
                                        let b = hip.alloc_bytes(y_byte_len.max(4))?;
                                        let p = b.as_raw_ptr();
                                        owned_y = Some(b);
                                        p
                                    }
                                    PtrLocation::Null => return Err("null y".to_string()),
                                };
                                hip.memset_zero_async(y_dev, y_byte_len, hip_stream)?;
                                let dtypes_flags = (desc.native_dtype as u32)
                                    | ((out_d as u32) << 8)
                                    | ((id_d as u32) << 16)
                                    | (1u32 << 30);
                                for &(row_off, cm, p_dev, _, ref plan) in &chunk_items {
                                    let sm_dev = plan
                                        .sign_mask_buf
                                        .as_ref()
                                        .map(|b| b.as_raw_ptr() as *const c_void)
                                        .unwrap_or(std::ptr::null());
                                    hip.launch_v3_embed_gather_gpu(
                                        p_dev,
                                        plan.plan_desc_buf.as_raw_ptr() as *const c_void,
                                        ids_dev,
                                        sm_dev,
                                        desc.sign_seed_u64,
                                        y_dev,
                                        aux.tensor_scale_secondary,
                                        aux.post_scale_f32,
                                        cm as u32,
                                        k as u32,
                                        n as u32,
                                        dtypes_flags,
                                        row_off as u32,
                                        hip_stream,
                                    )?;
                                }
                                let any_tmp_p = chunk_items.iter().any(|c| c.3.is_some());
                                if let Some(yb) = owned_y.as_ref() {
                                    let out_s = unsafe {
                                        std::slice::from_raw_parts_mut(y_ptr as *mut u8, y_byte_len)
                                    };
                                    hip.download_bytes_async(out_s, yb.as_raw_ptr(), hip_stream)?;
                                    if !hip_stream.is_null() {
                                        hip.stream_synchronize(hip_stream)?;
                                    } else {
                                        hip.device_synchronize()?;
                                    }
                                } else if any_tmp_p || owned_ids.is_some() {
                                    if !hip_stream.is_null() {
                                        hip.stream_synchronize(hip_stream)?;
                                    } else {
                                        hip.device_synchronize()?;
                                    }
                                } else {
                                    for (_, _, _, _, plan) in chunk_items {
                                        hip.retain_uncached_arc_on_stream(hip_stream, plan);
                                    }
                                }
                                return Ok(());
                            }
                        }
                    }

                    if host_ids_valid && (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) == 0 {
                        let passthrough_unwrapped = self.try_unwrap_direct_passthrough(
                            desc,
                            planes_ptr,
                            planes_len,
                            planes_loc,
                            false,
                            Some(hip),
                            hip_stream,
                        )?;
                        if let Some((_raw_ptr, _raw_len, raw_loc)) = passthrough_unwrapped {
                            if desc.transform_kind == 0
                                && aux.scale_ptr.is_null()
                                && aux.qzeros_ptr.is_null()
                                && aux.g_idx_ptr.is_null()
                                && matches!(raw_loc, PtrLocation::HipDevice(_))
                            {
                                let PtrLocation::HipDevice(raw_dp) = raw_loc else {
                                    unreachable!()
                                };
                                let mut owned_ids: Option<HipBuffer<u8>> = None;
                                let ids_dev: *const c_void = match ids_loc {
                                    PtrLocation::HipDevice(dp) => dp as *const c_void,
                                    PtrLocation::Host => {
                                        let s = unsafe {
                                            std::slice::from_raw_parts(
                                                token_ids_ptr as *const u8,
                                                ids_byte_len,
                                            )
                                        };
                                        let b = hip.alloc_bytes(ids_byte_len.max(4))?;
                                        hip.upload_bytes_async(b.as_raw_ptr(), s, hip_stream)?;
                                        let p = b.as_raw_ptr() as *const c_void;
                                        owned_ids = Some(b);
                                        p
                                    }
                                    PtrLocation::Null => unreachable!(),
                                };
                                let mut owned_y: Option<HipBuffer<u8>> = None;
                                let y_dev: *mut c_void = match y_loc {
                                    PtrLocation::HipDevice(dp) => dp,
                                    PtrLocation::Host => {
                                        let b = hip.alloc_bytes(y_byte_len.max(4))?;
                                        let p = b.as_raw_ptr();
                                        owned_y = Some(b);
                                        p
                                    }
                                    PtrLocation::Null => return Err("null y".to_string()),
                                };
                                let dtypes_flags = (desc.native_dtype as u32)
                                    | ((out_d as u32) << 8)
                                    | ((id_d as u32) << 16)
                                    | (1u32 << 31);
                                hip.launch_v3_embed_gather_gpu(
                                    raw_dp as *const c_void,
                                    std::ptr::null(),
                                    ids_dev,
                                    std::ptr::null(),
                                    desc.sign_seed_u64,
                                    y_dev,
                                    aux.tensor_scale_secondary,
                                    aux.post_scale_f32,
                                    v_rows as u32,
                                    k as u32,
                                    n as u32,
                                    dtypes_flags,
                                    0,
                                    hip_stream,
                                )?;
                                if let Some(yb) = owned_y.as_ref() {
                                    let out_s = unsafe {
                                        std::slice::from_raw_parts_mut(y_ptr as *mut u8, y_byte_len)
                                    };
                                    hip.download_bytes_async(out_s, yb.as_raw_ptr(), hip_stream)?;
                                    if !hip_stream.is_null() {
                                        hip.stream_synchronize(hip_stream)?;
                                    } else {
                                        hip.device_synchronize()?;
                                    }
                                } else if owned_ids.is_some() {
                                    if !hip_stream.is_null() {
                                        hip.stream_synchronize(hip_stream)?;
                                    } else {
                                        hip.device_synchronize()?;
                                    }
                                }
                                return Ok(());
                            }
                        } else if let Some(plan) = self.try_get_or_build_v3_hip_plan(
                            desc, planes_ptr, planes_len, planes_loc, &aux, hip, hip_stream,
                        )? {
                            if plan.can_run_embed_gpu {
                                let step_seq =
                                    self.begin_non_sibling_step_seq_on_hip(hip, hip_stream, None);
                                let p_dev: *const c_void = match planes_loc {
                                    PtrLocation::HipDevice(dp) => {
                                        if let Some(ref b) = plan.resident_planes_buf {
                                            b.as_raw_ptr() as *const c_void
                                        } else {
                                            dp as *const c_void
                                        }
                                    }
                                    PtrLocation::Host => {
                                        if let Some(ref b) = plan.resident_planes_buf {
                                            b.as_raw_ptr() as *const c_void
                                        } else {
                                            let s = unsafe {
                                                std::slice::from_raw_parts(
                                                    planes_ptr as *const u8,
                                                    planes_len,
                                                )
                                            };
                                            self.stage_cold_host_slice_on_hip(
                                                hip,
                                                hip_stream,
                                                desc,
                                                s,
                                                0,
                                                0,
                                                step_seq,
                                            )?
                                        }
                                    }
                                    PtrLocation::Null => return Err("null planes".to_string()),
                                };
                                let mut owned_ids: Option<HipBuffer<u8>> = None;
                                let ids_dev: *const c_void = match ids_loc {
                                    PtrLocation::HipDevice(dp) => dp as *const c_void,
                                    PtrLocation::Host => {
                                        let s = unsafe {
                                            std::slice::from_raw_parts(
                                                token_ids_ptr as *const u8,
                                                ids_byte_len,
                                            )
                                        };
                                        let b = hip.alloc_bytes(ids_byte_len.max(4))?;
                                        hip.upload_bytes_async(b.as_raw_ptr(), s, hip_stream)?;
                                        let p = b.as_raw_ptr() as *const c_void;
                                        owned_ids = Some(b);
                                        p
                                    }
                                    PtrLocation::Null => unreachable!(),
                                };
                                let mut owned_y: Option<HipBuffer<u8>> = None;
                                let y_dev: *mut c_void = match y_loc {
                                    PtrLocation::HipDevice(dp) => dp,
                                    PtrLocation::Host => {
                                        let b = hip.alloc_bytes(y_byte_len.max(4))?;
                                        let p = b.as_raw_ptr();
                                        owned_y = Some(b);
                                        p
                                    }
                                    PtrLocation::Null => return Err("null y".to_string()),
                                };
                                let sm_dev = plan
                                    .sign_mask_buf
                                    .as_ref()
                                    .map(|b| b.as_raw_ptr() as *const c_void)
                                    .unwrap_or(std::ptr::null());
                                let dtypes_flags = (desc.native_dtype as u32)
                                    | ((out_d as u32) << 8)
                                    | ((id_d as u32) << 16);
                                hip.launch_v3_embed_gather_gpu(
                                    p_dev,
                                    plan.plan_desc_buf.as_raw_ptr() as *const c_void,
                                    ids_dev,
                                    sm_dev,
                                    desc.sign_seed_u64,
                                    y_dev,
                                    aux.tensor_scale_secondary,
                                    aux.post_scale_f32,
                                    v_rows as u32,
                                    k as u32,
                                    n as u32,
                                    dtypes_flags,
                                    0,
                                    hip_stream,
                                )?;
                                if let Some(yb) = owned_y.as_ref() {
                                    let out_s = unsafe {
                                        std::slice::from_raw_parts_mut(y_ptr as *mut u8, y_byte_len)
                                    };
                                    hip.download_bytes_async(out_s, yb.as_raw_ptr(), hip_stream)?;
                                    if !hip_stream.is_null() {
                                        hip.stream_synchronize(hip_stream)?;
                                    } else {
                                        hip.device_synchronize()?;
                                    }
                                } else if owned_ids.is_some() {
                                    if !hip_stream.is_null() {
                                        hip.stream_synchronize(hip_stream)?;
                                    } else {
                                        hip.device_synchronize()?;
                                    }
                                } else {
                                    hip.retain_uncached_arc_on_stream(hip_stream, plan);
                                }
                                return Ok(());
                            }
                        }
                    }
                }
            }
        }

        let planes_h =
            self.read_planes_cached(planes_ptr, planes_len, planes_loc, desc, hip_stream)?;
        let ids_h =
            read_ptr_to_host_with_vk(token_ids_ptr, ids_byte_len, ids_loc, hip_ref, vk_ref, hip_stream)?;

        let expected_raw = dtype_byte_len(desc.native_dtype, v_rows * k);
        let is_raw = Self::is_raw_passthrough_bytes(desc, &planes_h, expected_raw);
        let sign_mask_owned = if is_raw {
            None
        } else {
            self.extract_v3_sign_mask(&planes_h)
        };
        if is_raw {
            let has_special_aux = !aux.qzeros_ptr.is_null()
                || matches!(
                    aux.scale_mode,
                    COMP_SCALE_BLOCK2D_INV | COMP_SCALE_GROUP_ROWMAJ | COMP_SCALE_GROUP_KMAJ
                )
                || (aux.tensor_scale_secondary_f64 - 1.0).abs() > 0.0;
            if has_special_aux && desc.transform_kind == 0 {
                let aux_comp = AuxCompanionHost::load_with_vk(&aux, k, hip_ref, vk_ref, hip_stream)?;
                let mut out_bytes = vec![0u8; y_byte_len];
                let is_flt = matches!(desc.native_dtype, LSI4_DTYPE_F8_E5M2..=LSI4_DTYPE_F64);
                for tok in 0..n {
                    let tid = read_token_id_i64(&ids_h, tok, id_d)?;
                    if tid < 0 || (tid as usize) >= v_rows {
                        return Err(format!(
                            "lsi4_exec_embed_desc token_id {} out of range [0, {})",
                            tid, v_rows
                        ));
                    }
                    let row = tid as usize;
                    for kk in 0..k {
                        let raw_val = if is_flt {
                            decode_float_elem_f64(&planes_h, row * k + kk, desc.native_dtype)
                        } else {
                            decode_int_fp4_elem_f32(&planes_h, row * k + kk, desc.native_dtype)
                                as f64
                        };
                        let v = (raw_val - aux_comp.zp_at(row, kk, v_rows))
                            * aux_comp.scale_at(row, kk, v_rows, k)
                            * aux.post_scale_f64;
                        write_elem_from_f64(out_d, &mut out_bytes, tok * k + kk, v);
                    }
                }
                write_host_to_ptr_with_vk(y_ptr, &out_bytes, y_loc, hip_ref, vk_ref, hip_stream)?;
                return Ok(());
            }
            let scale_h = if !aux.scale_ptr.is_null() {
                Some(read_ptr_to_host_with_vk(
                    aux.scale_ptr,
                    aux.scale_len_bytes,
                    aux.scale_loc,
                    hip_ref,
                    vk_ref,
                    hip_stream,
                )?)
            } else {
                None
            };
            let mut out_bytes = vec![0u8; y_byte_len];
            cpu_embed_gather_exact(
                &planes_h,
                scale_h.as_deref(),
                &ids_h,
                sign_mask_owned.as_deref(),
                desc.sign_seed_u64,
                &mut out_bytes,
                aux.post_scale_f64 * aux.tensor_scale_secondary_f64,
                v_rows,
                k,
                n,
                desc.native_dtype,
                id_d,
                aux.scale_dtype,
                aux.scale_mode,
                desc.transform_kind,
                out_d,
            )?;
            write_host_to_ptr_with_vk(y_ptr, &out_bytes, y_loc, hip_ref, vk_ref, hip_stream)?;
            return Ok(());
        }

        let aux_comp = AuxCompanionHost::load_with_vk(&aux, k, hip_ref, vk_ref, hip_stream)?;
        let mut out_bytes = vec![0u8; y_byte_len];
        for tok in 0..n {
            let tid = read_token_id_i64(&ids_h, tok, id_d)?;
            if tid < 0 || (tid as usize) >= v_rows {
                return Err(format!(
                    "lsi4_exec_embed_desc token_id {} out of range [0, {})",
                    tid, v_rows
                ));
            }
            let row = tid as usize;
            let row_vals = self.decode_single_row_v3(desc, &planes_h, row, v_rows, k)?;
            for kk in 0..k {
                let v = (row_vals[kk] - aux_comp.zp_at(row, kk, v_rows))
                    * aux_comp.scale_at(row, kk, v_rows, k)
                    * aux.post_scale_f64;
                write_elem_from_f64(out_d, &mut out_bytes, tok * k + kk, v);
            }
        }
        write_host_to_ptr_with_vk(y_ptr, &out_bytes, y_loc, hip_ref, vk_ref, hip_stream)?;
        Ok(())
    }

    /// Execute a precompiled `Lsi4EmbedPlan` (`lsi4_exec_embed_plan`) for `n_tokens` token identifiers
    /// using `exec_mem_flags` for `token_ids_ptr` and `y_ptr` residency with zero header parsing,
    /// zero companion resolution, zero device allocations, and zero host synchronizations on device inputs.
    ///
    /// Used by: `c_abi_exports::lsi4_exec_embed_plan`, `Lsi4ModelHandle` (`lsi4_embed_gather`), and
    /// Python `Lsi4Embedding`.
    /// Calls: `classify_ptr_safe`, `read_token_id_i64`, `HipBackend::launch_v3_embed_gather_gpu`,
    /// `exec_embed_desc_with_aux`.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_embed_plan(
        &self,
        plan: &Lsi4EmbedPlan,
        token_ids_ptr: *const c_void,
        id_dtype: u8,
        y_ptr: *mut c_void,
        out_dtype: u8,
        n_tokens: u32,
        exec_mem_flags: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let v_rows = plan.desc.m_rows as usize;
        let k = plan.desc.k_cols as usize;
        let n = n_tokens as usize;
        if v_rows == 0 || k == 0 {
            return Err("invalid embedding shape in lsi4_exec_embed_plan".to_string());
        }
        if n == 0 {
            return Ok(());
        }
        if token_ids_ptr.is_null() || y_ptr.is_null() {
            return Err("null token_ids_ptr or y_ptr in lsi4_exec_embed_plan".to_string());
        }
        let id_d = if id_dtype == 0 {
            LSI4_DTYPE_I64
        } else {
            id_dtype
        };
        let out_d = if out_dtype == 0 {
            plan.desc.native_dtype
        } else {
            out_dtype
        };
        let hip_ref = self.hip.as_ref();
        let vk_ref = self.vulkan.as_ref();
        let ids_loc = classify_ptr_safe_with_vk(token_ids_ptr, exec_mem_flags, hip_ref, vk_ref);
        let y_loc = classify_ptr_safe_with_vk(y_ptr, exec_mem_flags, hip_ref, vk_ref);
        let ids_byte_len = dtype_byte_len(id_d, n);
        let y_byte_len = dtype_byte_len(out_d, n * k);

        if self.active_backend == LSI4_BACKEND_VULKAN
            && matches!(out_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
            && matches!(id_d, LSI4_DTYPE_I32 | LSI4_DTYPE_U32 | LSI4_DTYPE_I64)
        {
            if let Some(vk) = self.vulkan.as_ref() {
                match &plan.fast {
                    PrecompiledEmbedFast::VulkanEmbed(ref vk_embed) => {
                        if matches!(ids_loc, PtrLocation::Host) {
                            let s = unsafe {
                                std::slice::from_raw_parts(token_ids_ptr as *const u8, ids_byte_len)
                            };
                            for tok in 0..n {
                                let tid = read_token_id_i64(s, tok, id_d)?;
                                if tid < 0 || (tid as usize) >= v_rows {
                                    return Err(format!(
                                        "lsi4_exec_embed_plan token_id {} out of range [0, {})",
                                        tid, v_rows
                                    ));
                                }
                            }
                        } else if matches!(ids_loc, PtrLocation::Null) {
                            return Err("null token_ids_ptr".to_string());
                        }
                        self.exec_vulkan_embed_plan_with_loc(
                            vk,
                            vk_embed,
                            token_ids_ptr,
                            id_d,
                            y_ptr,
                            out_d,
                            ids_loc,
                            y_loc,
                            n_tokens,
                            hip_stream,
                        )?;
                        plan.gpu_launched.store(true, Relaxed);
                        return Ok(());
                    }
                    PrecompiledEmbedFast::VulkanMultiChunkEmbed(ref vk_mc_embed) => {
                        if matches!(ids_loc, PtrLocation::Host) {
                            let s = unsafe {
                                std::slice::from_raw_parts(token_ids_ptr as *const u8, ids_byte_len)
                            };
                            for tok in 0..n {
                                let tid = read_token_id_i64(s, tok, id_d)?;
                                if tid < 0 || (tid as usize) >= v_rows {
                                    return Err(format!(
                                        "lsi4_exec_embed_plan token_id {} out of range [0, {})",
                                        tid, v_rows
                                    ));
                                }
                            }
                        } else if matches!(ids_loc, PtrLocation::Null) {
                            return Err("null token_ids_ptr".to_string());
                        }
                        self.exec_vulkan_multi_chunk_embed_plan_with_loc(
                            vk,
                            vk_mc_embed,
                            token_ids_ptr,
                            id_d,
                            y_ptr,
                            out_d,
                            ids_loc,
                            y_loc,
                            n_tokens,
                            hip_stream,
                        )?;
                        plan.gpu_launched.store(true, Relaxed);
                        return Ok(());
                    }
                    _ => {}
                }
            }
        }

        if self.active_backend == LSI4_BACKEND_HIP
            && matches!(out_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
            && matches!(id_d, LSI4_DTYPE_I32 | LSI4_DTYPE_U32 | LSI4_DTYPE_I64)
            && !matches!(
                plan.fast,
                PrecompiledEmbedFast::Fallback
                    | PrecompiledEmbedFast::VulkanEmbed(_)
                    | PrecompiledEmbedFast::VulkanMultiChunkEmbed(_)
            )
        {
            if let Some(hip) = hip_ref {
                if matches!(ids_loc, PtrLocation::Host) {
                    let s = unsafe {
                        std::slice::from_raw_parts(token_ids_ptr as *const u8, ids_byte_len)
                    };
                    for tok in 0..n {
                        let tid = read_token_id_i64(s, tok, id_d)?;
                        if tid < 0 || (tid as usize) >= v_rows {
                            return Err(format!(
                                "lsi4_exec_embed_plan token_id {} out of range [0, {})",
                                tid, v_rows
                            ));
                        }
                    }
                } else if matches!(ids_loc, PtrLocation::Null) {
                    return Err("null token_ids_ptr".to_string());
                }

                plan.gpu_launched.store(true, Relaxed);
                let mut owned_ids: Option<HipBuffer<u8>> = None;
                let ids_dev: *const c_void = match ids_loc {
                    PtrLocation::HipDevice(dp) => dp as *const c_void,
                    PtrLocation::Host => {
                        let s = unsafe {
                            std::slice::from_raw_parts(token_ids_ptr as *const u8, ids_byte_len)
                        };
                        let b = hip.alloc_bytes(ids_byte_len.max(4))?;
                        hip.upload_bytes_async(b.as_raw_ptr(), s, hip_stream)?;
                        let p = b.as_raw_ptr() as *const c_void;
                        owned_ids = Some(b);
                        p
                    }
                    PtrLocation::Null => unreachable!(),
                };
                let mut owned_y: Option<HipBuffer<u8>> = None;
                let y_dev: *mut c_void = match y_loc {
                    PtrLocation::HipDevice(dp) => dp,
                    PtrLocation::Host => {
                        let b = hip.alloc_bytes(y_byte_len.max(4))?;
                        let p = b.as_raw_ptr();
                        owned_y = Some(b);
                        p
                    }
                    PtrLocation::Null => return Err("null y".to_string()),
                };

                match plan.fast {
                    PrecompiledEmbedFast::RawPassthroughHip {
                        raw_dev,
                        v_rows: vr,
                        k: kp,
                        native_dtype,
                        sign_seed_u64,
                        tensor_scale_secondary,
                        post_scale_f32,
                        ..
                    } => {
                        let dtypes_flags = (native_dtype as u32)
                            | ((out_d as u32) << 8)
                            | ((id_d as u32) << 16)
                            | (1u32 << 31);
                        hip.launch_v3_embed_gather_gpu(
                            raw_dev,
                            std::ptr::null(),
                            ids_dev,
                            std::ptr::null(),
                            sign_seed_u64,
                            y_dev,
                            tensor_scale_secondary,
                            post_scale_f32,
                            vr,
                            kp,
                            n as u32,
                            dtypes_flags,
                            0,
                            hip_stream,
                        )?;
                    }
                    PrecompiledEmbedFast::V3CompressedSingleHip {
                        planes_dev,
                        plan_desc_dev,
                        sign_mask_dev,
                        v_rows: vr,
                        k: kp,
                        native_dtype,
                        sign_seed_u64,
                        tensor_scale_secondary,
                        post_scale_f32,
                        ..
                    } => {
                        let dtypes_flags = (native_dtype as u32)
                            | ((out_d as u32) << 8)
                            | ((id_d as u32) << 16);
                        hip.launch_v3_embed_gather_gpu(
                            planes_dev,
                            plan_desc_dev,
                            ids_dev,
                            sign_mask_dev,
                            sign_seed_u64,
                            y_dev,
                            tensor_scale_secondary,
                            post_scale_f32,
                            vr,
                            kp,
                            n as u32,
                            dtypes_flags,
                            0,
                            hip_stream,
                        )?;
                    }
                    PrecompiledEmbedFast::V3CompressedMultiChunkHip {
                        ref chunks,
                        k: kp,
                        native_dtype,
                        sign_seed_u64,
                        tensor_scale_secondary,
                        post_scale_f32,
                        ..
                    } => {
                        hip.memset_zero_async(y_dev, y_byte_len, hip_stream)?;
                        let dtypes_flags = (native_dtype as u32)
                            | ((out_d as u32) << 8)
                            | ((id_d as u32) << 16)
                            | (1u32 << 30);
                        for &(row_off, cm, p_dev, _, ref cplan) in chunks {
                            let sm_dev = cplan
                                .sign_mask_buf
                                .as_ref()
                                .map(|b| b.as_raw_ptr() as *const c_void)
                                .unwrap_or(std::ptr::null());
                            hip.launch_v3_embed_gather_gpu(
                                p_dev,
                                cplan.plan_desc_buf.as_raw_ptr() as *const c_void,
                                ids_dev,
                                sm_dev,
                                sign_seed_u64,
                                y_dev,
                                tensor_scale_secondary,
                                post_scale_f32,
                                cm as u32,
                                kp as u32,
                                n as u32,
                                dtypes_flags,
                                row_off as u32,
                                hip_stream,
                            )?;
                        }
                    }
                    PrecompiledEmbedFast::Fallback
                    | PrecompiledEmbedFast::VulkanEmbed(_)
                    | PrecompiledEmbedFast::VulkanMultiChunkEmbed(_) => {
                        unreachable!()
                    }
                }

                if let Some(yb) = owned_y.as_ref() {
                    let out_s =
                        unsafe { std::slice::from_raw_parts_mut(y_ptr as *mut u8, y_byte_len) };
                    hip.download_bytes_async(out_s, yb.as_raw_ptr(), hip_stream)?;
                    if !hip_stream.is_null() {
                        hip.stream_synchronize(hip_stream)?;
                    } else {
                        hip.device_synchronize()?;
                    }
                } else if owned_ids.is_some() {
                    if !hip_stream.is_null() {
                        hip.stream_synchronize(hip_stream)?;
                    } else {
                        hip.device_synchronize()?;
                    }
                }
                return Ok(());
            }
        }

        self.exec_embed_desc_with_aux(
            &plan.desc,
            plan.planes_ptr,
            plan.planes_len,
            plan.aux_copy.as_ref(),
            Some((&plan.resolved_aux, plan.mem_flags)),
            token_ids_ptr,
            id_dtype,
            y_ptr,
            out_dtype,
            n_tokens,
            exec_mem_flags,
            hip_stream,
        )
    }

    /// Execute a precompiled `VulkanEmbedPlan` (`O(1)` compressed or `RawPassthrough` token lookup)
    /// over either zero-copy DMA-BUF `PtrLocation::HipDevice` tensors (`0` caller-thread host waits)
    /// or host tensors.
    #[allow(clippy::too_many_arguments)]
    fn exec_vulkan_embed_plan_with_loc(
        &self,
        vk: &VulkanBackend,
        vk_embed: &VulkanEmbedPlan,
        token_ids_ptr: *const c_void,
        id_d: u8,
        y_ptr: *mut c_void,
        out_d: u8,
        ids_loc: PtrLocation,
        y_loc: PtrLocation,
        n_tokens: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let n = n_tokens;
        let k = vk_embed.k;
        let ids_bytes = dtype_byte_len(id_d, n as usize).max(4);
        let y_bytes = dtype_byte_len(out_d, (n as usize) * (k as usize)).max(4);

        let mut retained_dmabufs: Vec<Arc<VulkanImportedDmabuf>> = Vec::new();
        if let Some(ref pdma) = vk_embed.planes_dmabuf {
            retained_dmabufs.push(Arc::clone(pdma));
        }

        let mut owned_ids: Option<VulkanDeviceBuffer> = None;
        let mut eff_id_d = id_d;
        let b_ids = match ids_loc {
            PtrLocation::HipDevice(dp) => {
                let imp = vk.import_hip_device_ptr(dp, ids_bytes)?;
                let bind = VulkanBackend::dmabuf_binding(&imp);
                retained_dmabufs.push(imp);
                bind
            }
            PtrLocation::Host => {
                let s = unsafe { std::slice::from_raw_parts(token_ids_ptr as *const u8, ids_bytes) };
                let buf = if vk_embed.is_bf16_two_plane && id_d == LSI4_DTYPE_I64 {
                    let mut narrowed = Vec::<u32>::with_capacity(n as usize);
                    for tok in 0..(n as usize) {
                        let tid = read_token_id_i64(s, tok, id_d)?;
                        if tid < 0 || (tid as usize) >= (vk_embed.v_rows as usize) {
                            narrowed.push(u32::MAX);
                        } else {
                            narrowed.push(tid as u32);
                        }
                    }
                    eff_id_d = LSI4_DTYPE_U32;
                    vk.create_ro_bytes_padded("vk_embed_ids_u32", bytemuck::cast_slice(&narrowed))?
                } else {
                    vk.create_ro_bytes_padded("vk_embed_ids", s)?
                };
                let bind = VulkanBackend::buf_binding(&buf);
                owned_ids = Some(buf);
                bind
            }
            PtrLocation::Null => return Err("null token_ids_ptr in VulkanEmbedPlan".to_string()),
        };

        let mut owned_y: Option<VulkanDeviceBuffer> = None;
        let b_y = match y_loc {
            PtrLocation::HipDevice(dp) => {
                let imp = vk.import_hip_device_ptr(dp as *const c_void, y_bytes)?;
                let bind = VulkanBackend::dmabuf_binding(&imp);
                retained_dmabufs.push(imp);
                bind
            }
            PtrLocation::Host => {
                let buf = vk.create_rw_zero_buf("vk_embed_y", y_bytes)?;
                let bind = VulkanBackend::buf_binding(&buf);
                owned_y = Some(buf);
                bind
            }
            PtrLocation::Null => return Err("null y_ptr in VulkanEmbedPlan".to_string()),
        };

        let both_hip_dev =
            matches!(ids_loc, PtrLocation::HipDevice(_)) && matches!(y_loc, PtrLocation::HipDevice(_));

        if both_hip_dev && vk.hip_stream_is_capturing(hip_stream) {
            let mut graph = vk.create_reusable_graph()?;
            graph.begin(true)?;
            vk_embed.record_into_graph(vk, &mut graph, b_ids, eff_id_d, b_y, out_d, n)?;
            graph.cmd_barrier_compute_rw();
            graph.end()?;
            let node = vk.enqueue_captured_graph_on_hip_stream(
                graph,
                retained_dmabufs,
                hip_stream,
            )?;
            vk_embed.captured_nodes.lock().unwrap().push(node);
            return Ok(());
        }

        let mut ring = vk_embed.exec_ring.lock().unwrap();
        let pending = ring.pending_handle();
        let slot = ring.acquire_slot()?;
        slot.graph.begin(false)?;
        vk_embed.record_into_graph(vk, &mut slot.graph, b_ids, eff_id_d, b_y, out_d, n)?;
        slot.graph.cmd_barrier_compute_rw();
        slot.graph.end()?;

        if both_hip_dev {
            vk.submit_slot_with_hip_stream(slot, &pending, retained_dmabufs, hip_stream)?;
            return Ok(());
        }

        let val = vk.submit_graph_and_wait(&slot.graph)?;
        slot.mark_submitted(val, Vec::new());
        drop(ring);
        drop(owned_ids);

        if let Some(yb) = owned_y.as_ref() {
            let out_s = unsafe { std::slice::from_raw_parts_mut(y_ptr as *mut u8, y_bytes) };
            vk.readback_into(yb, out_s)?;
        }
        Ok(())
    }

    /// Execute a precompiled `VulkanMultiChunkEmbedPlan` (`L3MC` row-chunked vocabulary) over
    /// either zero-copy DMA-BUF `PtrLocation::HipDevice` tensors or host tensors.
    #[allow(clippy::too_many_arguments)]
    fn exec_vulkan_multi_chunk_embed_plan_with_loc(
        &self,
        vk: &VulkanBackend,
        vk_mc_embed: &VulkanMultiChunkEmbedPlan,
        token_ids_ptr: *const c_void,
        id_d: u8,
        y_ptr: *mut c_void,
        out_d: u8,
        ids_loc: PtrLocation,
        y_loc: PtrLocation,
        n_tokens: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        if let Some(ref merged) = vk_mc_embed.merged_bf16_two_plane_embed {
            return self.exec_vulkan_embed_plan_with_loc(
                vk,
                merged,
                token_ids_ptr,
                id_d,
                y_ptr,
                out_d,
                ids_loc,
                y_loc,
                n_tokens,
                hip_stream,
            );
        }

        let n = n_tokens;
        let k = vk_mc_embed.k;
        let ids_bytes = dtype_byte_len(id_d, n as usize).max(4);
        let y_bytes = dtype_byte_len(out_d, (n as usize) * (k as usize)).max(4);

        let mut retained_dmabufs: Vec<Arc<VulkanImportedDmabuf>> = Vec::new();
        for &(_, ref cplan) in &vk_mc_embed.chunks {
            if let Some(ref pdma) = cplan.planes_dmabuf {
                retained_dmabufs.push(Arc::clone(pdma));
            }
        }

        let any_bf16_two_plane = vk_mc_embed.chunks.iter().any(|(_, c)| c.is_bf16_two_plane);
        if any_bf16_two_plane && matches!(ids_loc, PtrLocation::Host) {
            let s = unsafe { std::slice::from_raw_parts(token_ids_ptr as *const u8, ids_bytes) };
            let mut tids_i64 = Vec::<i64>::with_capacity(n as usize);
            for tok in 0..(n as usize) {
                tids_i64.push(read_token_id_i64(s, tok, id_d)?);
            }
            let mut chunk_id_bufs = Vec::<VulkanDeviceBuffer>::with_capacity(vk_mc_embed.chunks.len());
            for &(row_off, _) in &vk_mc_embed.chunks {
                let mut cids = Vec::<u32>::with_capacity(n as usize);
                for &tid in &tids_i64 {
                    if tid < 0 || (tid as u64) >= (vk_mc_embed.total_v_rows as u64) {
                        cids.push(u32::MAX);
                    } else {
                        cids.push((tid as u32).wrapping_sub(row_off));
                    }
                }
                chunk_id_bufs.push(vk.create_ro_bytes_padded(
                    "vk_mc_embed_chunk_ids_u32",
                    bytemuck::cast_slice(&cids),
                )?);
            }
            let mut owned_y: Option<VulkanDeviceBuffer> = None;
            let b_y = match y_loc {
                PtrLocation::HipDevice(dp) => {
                    let imp = vk.import_hip_device_ptr(dp as *const c_void, y_bytes)?;
                    let bind = VulkanBackend::dmabuf_binding(&imp);
                    retained_dmabufs.push(imp);
                    bind
                }
                PtrLocation::Host => {
                    let buf = vk.create_rw_zero_buf("vk_mc_embed_y", y_bytes)?;
                    let bind = VulkanBackend::buf_binding(&buf);
                    owned_y = Some(buf);
                    bind
                }
                PtrLocation::Null => return Err("null y_ptr in VulkanMultiChunkEmbedPlan".to_string()),
            };
            let bf16_bytes = ((n as usize) * (k as usize) * 2).max(16);
            let mut accum_bf16_buf: Option<VulkanDeviceBuffer> = None;
            let accum_bf16_bind = if out_d == LSI4_DTYPE_BF16 {
                b_y
            } else {
                let buf = vk.create_rw_uninit_buf("vk_mc_embed_accum_bf16", bf16_bytes)?;
                let bind = VulkanBackend::buf_binding(&buf);
                accum_bf16_buf = Some(buf);
                bind
            };
            let mut chunk_bf16_buf: Option<VulkanDeviceBuffer> = None;
            let chunk_bf16_bind = if vk_mc_embed.chunks.len() > 1 {
                let buf = vk.create_rw_uninit_buf("vk_mc_embed_chunk_bf16", bf16_bytes)?;
                let bind = VulkanBackend::buf_binding(&buf);
                chunk_bf16_buf = Some(buf);
                Some(bind)
            } else {
                None
            };
            {
                let mut ring = vk_mc_embed.exec_ring.lock().unwrap();
                let slot = ring.acquire_slot()?;
                slot.graph.begin(false)?;
                for (idx, ((_, ref cplan), ref cid_buf)) in
                    vk_mc_embed.chunks.iter().zip(chunk_id_bufs.iter()).enumerate()
                {
                    let cid_bind = VulkanBackend::buf_binding(cid_buf);
                    if idx == 0 {
                        cplan.record_into_graph(
                            vk,
                            &mut slot.graph,
                            cid_bind,
                            LSI4_DTYPE_U32,
                            accum_bf16_bind,
                            LSI4_DTYPE_BF16,
                            n,
                        )?;
                        slot.graph.cmd_barrier_compute_rw();
                    } else {
                        let cb = chunk_bf16_bind.unwrap();
                        cplan.record_into_graph(
                            vk,
                            &mut slot.graph,
                            cid_bind,
                            LSI4_DTYPE_U32,
                            cb,
                            LSI4_DTYPE_BF16,
                            n,
                        )?;
                        slot.graph.cmd_barrier_compute_rw();
                        let dtypes_pk = (LSI4_DTYPE_BF16 as u32)
                            | ((LSI4_DTYPE_BF16 as u32) << 8)
                            | ((LSI4_DTYPE_BF16 as u32) << 24);
                        vk.record_backbone_elem_residual_and_fusion(
                            &mut slot.graph,
                            accum_bf16_bind,
                            Some(cb),
                            None,
                            accum_bf16_bind,
                            0,
                            n * k,
                            0,
                            0,
                            0,
                            dtypes_pk,
                            0,
                            0,
                            0,
                            1.0,
                            1.0,
                        )?;
                        slot.graph.cmd_barrier_compute_rw();
                    }
                }
                if out_d != LSI4_DTYPE_BF16 {
                    let dtypes_pk = (LSI4_DTYPE_BF16 as u32)
                        | ((LSI4_DTYPE_F32 as u32) << 8)
                        | ((out_d as u32) << 24);
                    vk.record_backbone_elem_residual_and_fusion(
                        &mut slot.graph,
                        accum_bf16_bind,
                        None,
                        None,
                        b_y,
                        2,
                        n * k,
                        0,
                        1,
                        0,
                        dtypes_pk,
                        1,
                        0,
                        0,
                        1.0,
                        0.0,
                    )?;
                    slot.graph.cmd_barrier_compute_rw();
                }
                slot.graph.end()?;
                let val = vk.submit_graph_and_wait(&slot.graph)?;
                slot.mark_submitted(val, Vec::new());
            }
            drop(chunk_bf16_buf);
            drop(accum_bf16_buf);
            drop(chunk_id_bufs);
            drop(retained_dmabufs);
            if let Some(yb) = owned_y.as_ref() {
                let out_s = unsafe { std::slice::from_raw_parts_mut(y_ptr as *mut u8, y_bytes) };
                vk.readback_into(yb, out_s)?;
            }
            return Ok(());
        }

        let mut owned_ids: Option<VulkanDeviceBuffer> = None;
        let b_ids = match ids_loc {
            PtrLocation::HipDevice(dp) => {
                let imp = vk.import_hip_device_ptr(dp, ids_bytes)?;
                let bind = VulkanBackend::dmabuf_binding(&imp);
                retained_dmabufs.push(imp);
                bind
            }
            PtrLocation::Host => {
                let s =
                    unsafe { std::slice::from_raw_parts(token_ids_ptr as *const u8, ids_bytes) };
                let buf = vk.create_ro_bytes_padded("vk_mc_embed_ids", s)?;
                let bind = VulkanBackend::buf_binding(&buf);
                owned_ids = Some(buf);
                bind
            }
            PtrLocation::Null => {
                return Err("null token_ids_ptr in VulkanMultiChunkEmbedPlan".to_string())
            }
        };

        let mut owned_y: Option<VulkanDeviceBuffer> = None;
        let b_y = match y_loc {
            PtrLocation::HipDevice(dp) => {
                let imp = vk.import_hip_device_ptr(dp as *const c_void, y_bytes)?;
                let bind = VulkanBackend::dmabuf_binding(&imp);
                retained_dmabufs.push(imp);
                bind
            }
            PtrLocation::Host => {
                let buf = vk.create_rw_zero_buf("vk_mc_embed_y", y_bytes)?;
                let bind = VulkanBackend::buf_binding(&buf);
                owned_y = Some(buf);
                bind
            }
            PtrLocation::Null => return Err("null y_ptr in VulkanMultiChunkEmbedPlan".to_string()),
        };

        let both_hip_dev =
            matches!(ids_loc, PtrLocation::HipDevice(_)) && matches!(y_loc, PtrLocation::HipDevice(_));

        if both_hip_dev && vk.hip_stream_is_capturing(hip_stream) {
            let mut graph = vk.create_reusable_graph()?;
            graph.begin(true)?;
            vk_mc_embed.record_into_graph(vk, &mut graph, b_ids, id_d, b_y, out_d, n)?;
            graph.cmd_barrier_compute_rw();
            graph.end()?;
            let node = vk.enqueue_captured_graph_on_hip_stream(graph, retained_dmabufs, hip_stream)?;
            vk_mc_embed.captured_nodes.lock().unwrap().push(node);
            return Ok(());
        }

        let mut ring = vk_mc_embed.exec_ring.lock().unwrap();
        let pending = ring.pending_handle();
        let slot = ring.acquire_slot()?;
        slot.graph.begin(false)?;
        vk_mc_embed.record_into_graph(vk, &mut slot.graph, b_ids, id_d, b_y, out_d, n)?;
        slot.graph.cmd_barrier_compute_rw();
        slot.graph.end()?;

        if both_hip_dev {
            vk.submit_slot_with_hip_stream(slot, &pending, retained_dmabufs, hip_stream)?;
            return Ok(());
        }

        let val = vk.submit_graph_and_wait(&slot.graph)?;
        slot.mark_submitted(val, Vec::new());
        drop(ring);
        drop(owned_ids);

        if let Some(yb) = owned_y.as_ref() {
            let out_s = unsafe { std::slice::from_raw_parts_mut(y_ptr as *mut u8, y_bytes) };
            vk.readback_into(yb, out_s)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verify signed and unsigned token-identifier readers across `I32`, `U32`, and `I64`.
    #[test]
    fn test_read_token_id_i64_widths_and_bounds() {
        let mut b32 = Vec::new();
        b32.extend_from_slice(&(-5i32).to_le_bytes());
        b32.extend_from_slice(&42i32.to_le_bytes());
        assert_eq!(read_token_id_i64(&b32, 0, LSI4_DTYPE_I32).unwrap(), -5);
        assert_eq!(read_token_id_i64(&b32, 1, LSI4_DTYPE_I32).unwrap(), 42);
        assert!(read_token_id_i64(&b32, 2, LSI4_DTYPE_I32).is_err());

        let u32_bytes = 0xFFFF_FFFEu32.to_le_bytes();
        assert_eq!(
            read_token_id_i64(&u32_bytes, 0, LSI4_DTYPE_U32).unwrap(),
            0xFFFF_FFFEi64
        );

        let i64_bytes = 123_456_789i64.to_le_bytes();
        assert_eq!(
            read_token_id_i64(&i64_bytes, 0, LSI4_DTYPE_I64).unwrap(),
            123_456_789
        );
    }
}

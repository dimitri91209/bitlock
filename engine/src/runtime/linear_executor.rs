// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Dense and compressed linear projection executors (`Y = X * W^T + bias`) and tensor dequantizer
//! across AMD Heterogeneous-Compute Interface for Portability (`HIP`), Vulkan, and CPU (`AVX-512` / `f64`).
//!
//! Executes in chronological order from 64-element and 16-element compressed block/plane decoders
//! through GPU 32-bit integer Matrix-Core (`v_wmma` / `v_swmmac` / `v_mfma` / `v_smfmac`), `HipBlasLt`,
//! direct device/Vulkan, compressed-`VRAM`, and Rayon-parallel CPU evaluators up to top-level
//! `exec_linear_desc`, `exec_linear_plan`, and `dequant_desc` entrypoints.
//!
//! Used by: `crate::runtime::{funnel_executor, embedding_executor, moe_executor, c_abi_exports}`
//! and re-exported on `Lsi4Runtime`.
//! Calls: `crate::common::{binary_io, disable_flags, dtypes, float_formats, gpu_abi_layout}`,
//! `crate::codec`, `crate::backends::{cpu, hip, vulkan}`, and
//! `crate::runtime::{pointer_and_aux, plan_binder}`.

use crate::backends::cpu::{
    cpu_any_float_gemm_f32, cpu_any_float_gemm_f64, cpu_any_int_fp4_gemm_f32,
    cpu_csr_patch_gemm_f32, cpu_epilogue_apply_f32, cpu_epilogue_apply_f64,
    cpu_fp64_reference_any_dtype_gemm, cpu_h64_act_transform_f32, cpu_h64_act_transform_f64,
    cpu_vnni_swizzled_v3_linear_exec_with_companions, decode_float_elem_f32, decode_float_elem_f64,
    decode_int_fp4_elem_f32, decode_scale_f64, CpuV3CompanionSpec,
};
use crate::backends::hip::stream_workspace::NUM_COLD_STAGING_SLOTS;
use crate::backends::hip::{
    ActCacheState, HipBackend, HipBlasLtState, HipBuffer, HipStreamExecWorkspace,
    HIPBLAS_COMPUTE_32F, HIPBLAS_COMPUTE_32I, HIP_R_16BF, HIP_R_16F, HIP_R_32F, HIP_R_32I,
    HIP_R_8F_E4M3, HIP_R_8I, MC_CALL_FAM_DIRECT_FP32, MC_CALL_FAM_DYADIC, MC_CALL_FAM_DYADIC_FP32,
    MC_CALL_FAM_MASK, MC_CALL_FAM_SUB64_COMP, MC_CALL_FAM_SUB64_CSP, MC_CALL_FLAG_RAW_MODE,
    MC_CALL_SPLITK_U128, MC_CALL_WRITE_SPLITK_PART,
};
use crate::backends::vulkan::loader::VkBuffer;
use crate::backends::vulkan::{VulkanBackend, VulkanDeviceBuffer, VulkanImportedDmabuf};
use crate::codec::cascade_selector::{decode_v3_single_block_to_f64, stream_v2_compat_blocks_f64};
use crate::codec::exact_funnel_planes::{
    decode_exp_delta_split_block64_f64, is_supported_funnel_plane_a_subfmt,
};
use crate::codec::{
    block64_rademacher_signs, csr_patch_record_count, decode_csr_patch_record_f64,
    decode_funnel_plane_b_row_f64, decode_swizzled_tile_rows_f64, decode_bitlock_v3, fwht64_ortho_f64,
    is_split3_plane_b, parse_gpu_exec_meta_from_payload, payload_has_split3_plane_b,
    visit_dyadic_outliers_in_meta,
};
use crate::common::binary_io::read_u32_le;
use crate::common::disable_flags::DisabledDtypesMask;
use crate::common::dtypes::{
    dtype_byte_len, DtypeCode, LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32, LSI4_DTYPE_F64,
    LSI4_DTYPE_F8_E4M3, LSI4_DTYPE_F8_E5M2, LSI4_DTYPE_I32, LSI4_DTYPE_I4_PACKED, LSI4_DTYPE_I8,
    LSI4_DTYPE_NF4, LSI4_DTYPE_NVFP4, LSI4_DTYPE_U32, LSI4_DTYPE_U4_PACKED, LSI4_DTYPE_U8,
};
use crate::common::float_formats::sign_extend_i4;
use crate::common::gpu_abi_layout::{
    lookup_v3_block_body_in_plane, parse_swizzled_tile_plane_header,
    parse_v3_payload_directory_slice, v3_plane_slice, Lsi4AuxTensors, TensorRole,
    TensorRuntimeDesc, V3PlaneEntry, DESC_FLAG_IS_MULTI_CHUNK_PLANES, ENC_BALANCED_DUAL_S4,
    ENC_BLOCK_CSR_PATCH, ENC_FINE_SLICE_2OF4, ENC_H64_SLICE1_INT4, ENC_MIXED_S4_U4,
    ENC_PASSTHROUGH, ENC_SIGN_MASK, ENC_SPARSE_2OF4, ENC_SPLIT3_BF16, ENC_LEGACY_CASCADE_V2_COMPAT,
    LSI4_BACKEND_HIP, LSI4_BACKEND_VULKAN, LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS,
    LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS, LSI4_MC_CALL_TORCH_STAGE_RNE,
    LSI4_SIBLING_TAG_TORCH_STAGE_RNE, LSI4_SIBLING_TAG_VALUE_MASK, PLANE_FLAG_CSR_PATCH,
    PLANE_FLAG_H64, PLANE_FLAG_INDEXED_BLOCKS, PLANE_FLAG_PLANE_B, PLANE_FLAG_SIDEBAND,
    PLANE_FLAG_SWIZZLED_EVEN_ODD, PLANE_TIER_SIGN_MASK,
};
use crate::runtime::plan_binder::{
    cold_staging_tensor_uid, encode_act_quant_transform_kind, CachedGpuWeight, Lsi4LinearPlan,
    Lsi4Runtime, PrecompiledLinearFast, V3HipPlan, VulkanLinearPlan, VulkanMultiChunkLinearPlan,
    ACT_QUANT_BFP24_PROMOTE_BITS,
    ACT_QUANT_K16_ANCHOR_BIT, ACT_VIEW_BOTH, ACT_VIEW_IU8, ACT_VIEW_NONE,
    CDNA_ACT_TILE_STRIDE_WORDS, MC_CALL_ACCUMULATE, MC_CALL_COMPACT_MODE, MC_CALL_INLINE_CSR,
    MC_CALL_SPLITK_SHIFT, MC_CALL_WRITE_ROWMAJOR_TYPED, RDNA4_ACT_TILE_STRIDE_WORDS,
};
use crate::runtime::pointer_and_aux::{
    classify_ptr_safe, classify_ptr_safe_with_vk, effective_v3_sign_seed_entries,
    madvise_dontneed_slice, offset_ptr_loc, parse_multi_chunk_dir, read_ptr_to_host_with_vk,
    slice_aux_for_row_chunk, tier_entry_allowed_under_mask, unpack_indexed_plane_local,
    write_elem_from_f64, write_host_to_ptr_with_vk, AuxCompanionHost, PtrLocation, ResolvedAux,
    COMP_SCALE_BLOCK2D_INV, COMP_SCALE_GROUP_KMAJ, COMP_SCALE_GROUP_ROWMAJ, COMP_SCALE_NONE,
    COMP_SCALE_PER_BLK16, COMP_SCALE_PER_BLK16_ALT4, COMP_SCALE_PER_BLK16_ALT5, COMP_SCALE_PER_ROW,
};
use rayon::prelude::*;
use std::ffi::c_void;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;

// ============================================================================
// Compressed Block, Swizzled-Tile & Plane CPU Evaluators (0 Dense Allocation)
// ============================================================================

/// Pre-decode all `PLANE_FLAG_SWIZZLED_EVEN_ODD` tiles in `entries` into a row-major `[m_chunk x swiz_bpr]`
/// lookup grid `(swiz_bpr, Vec<Option<(is_h64, [f64; 64])>>)` for CPU row-parallel evaluation
/// (including unaligned `k % 64 != 0` `[16 x 64]` zero-padded boundary tiles).
///
/// Returns `(0, Vec::new())` (`0` allocations) when no swizzled tile planes are present.
///
/// Used by: `eval_v3_payload_cpu_parallel_f64`.
/// Calls: `DtypeCode::from_u8`, `parse_swizzled_tile_plane_header`, `read_u32_le`, and
/// `decode_swizzled_tile_rows_f64`.
fn decode_swizzled_planes_to_block_map(
    entries: &[V3PlaneEntry],
    plane_slices: &[&[u8]],
    native_dtype: u8,
    m_chunk: usize,
    k: usize,
) -> Result<(usize, Vec<Option<(bool, [f64; 64])>>), String> {
    if !entries
        .iter()
        .any(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
    {
        return Ok((0, Vec::new()));
    }
    let swiz_bpr = k.div_ceil(64).max(1);
    let swiz_total_blks = m_chunk * swiz_bpr;
    let mut out: Vec<Option<(bool, [f64; 64])>> = vec![None; swiz_total_blks];
    let nat_dt = DtypeCode::from_u8(native_dtype).unwrap_or(DtypeCode::BF16);
    for (ei, e) in entries.iter().enumerate() {
        if (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) == 0
            || (e.plane_flags & PLANE_FLAG_SIDEBAND) != 0
            || e.tier_id == 0
            || e.tier_id >= 0x80
        {
            continue;
        }
        let pslice = plane_slices[ei];
        let shdr = parse_swizzled_tile_plane_header(pslice)?;
        let elem_dt = DtypeCode::from_u8(if e.elem_dtype != 0 {
            e.elem_dtype
        } else {
            native_dtype
        })
        .unwrap_or(nat_dt);
        let blocks_per_row = (shdr.blocks_per_row as usize).max(swiz_bpr).max(1);
        if blocks_per_row > swiz_bpr {
            return Err("V3 swizzled tile blocks_per_row exceeds logical row blocks".to_string());
        }
        let is_h64 = (e.plane_flags & PLANE_FLAG_H64) != 0;
        let cnt = shdr.tile_count as usize;
        if shdr.idx_offset != 0 && (shdr.idx_offset as usize) + cnt * 4 > pslice.len() {
            return Err("truncated V3 swizzled tile index table".to_string());
        }
        for t_idx in 0..cnt {
            let tile_id = if shdr.idx_offset == 0 {
                t_idx
            } else {
                read_u32_le(&pslice[shdr.idx_offset as usize..], t_idx) as usize
            };
            let tile_m = tile_id / blocks_per_row;
            let col_blk = tile_id % blocks_per_row;
            let rows16 = decode_swizzled_tile_rows_f64(pslice, &shdr, t_idx, nat_dt, elem_dt)?;
            for r in 0..16 {
                let row = tile_m * 16 + r;
                if row < m_chunk && col_blk < swiz_bpr {
                    let blk_id = row * swiz_bpr + col_blk;
                    if let Some((_, ref mut acc_arr)) = out[blk_id] {
                        for j in 0..64 {
                            acc_arr[j] += rows16[r][j];
                        }
                    } else {
                        out[blk_id] = Some((is_h64, rows16[r]));
                    }
                }
            }
        }
    }
    Ok((swiz_bpr, out))
}

/// Evaluate an exact `f64` linear projection for rectangular 2D block-scaled floating-point weights
/// (`block_n != block_k`, `COMP_SCALE_BLOCK2D_INV`).
///
/// Mathematical exactness: Evaluates
/// `sum_{kg=0..k-1} W[rg, kg] * scale[(rg / bn) * scale_cols + (kg / bk)] * tensor_scale_secondary * X[col_n, kg]`
/// in sequential `0..k` `f64` order.
///
/// Used by: `Lsi4Runtime::exec_raw_passthrough_chunk_f32` and `Lsi4Runtime::exec_linear_f64_host`.
/// Calls: `decode_float_elem_f64`, `decode_scale_f64`.
#[allow(clippy::too_many_arguments)]
fn exec_float_block2d_exact_f64(
    w_bytes: &[u8],
    scale_bytes: Option<&[u8]>,
    x_bytes: &[u8],
    c_out: &mut [f64],
    tensor_scale_secondary: f64,
    m: usize,
    n: usize,
    k: usize,
    w_dtype: u8,
    x_dtype: u8,
    scale_dtype: u8,
    block_n: usize,
    block_k: usize,
    scale_cols: usize,
) {
    let bn = block_n.max(1);
    let bk = block_k.max(1);
    for col_n in 0..n {
        for rg in 0..m {
            let mut acc = 0.0f64;
            for kg in 0..k {
                let wv = decode_float_elem_f64(w_bytes, rg * k + kg, w_dtype);
                let xv = decode_float_elem_f64(x_bytes, col_n * k + kg, x_dtype);
                let sc = scale_bytes
                    .map(|sb| {
                        let si = (rg / bn) * scale_cols + (kg / bk);
                        decode_scale_f64(sb, si, scale_dtype)
                    })
                    .unwrap_or(1.0)
                    * tensor_scale_secondary;
                acc += wv * sc * xv;
            }
            c_out[col_n * m + rg] += acc;
        }
    }
}

/// Accumulate the contribution of a single V3 plane `e` (`CSR`, legacy v0.2 `ENC_LEGACY_CASCADE_V2_COMPAT`, swizzled tile,
/// unindexed passthrough, or indexed/dense block plane) into column-major `c_acc` (`[n, m_c_stride]`) in `f64`.
///
/// Used by: `eval_v3_plane_cpu_f32` and `exec_v3_payload_direct_f64`.
/// Calls: `stream_cascade_v2_compat_blocks`, `parse_swizzled_tile_plane_header`,
/// `decode_swizzled_tile_rows_f64`, `decode_v3_single_block_to_f64`, `unpack_indexed_plane_local`,
/// `AuxCompanionHost::scale_at`.
#[allow(clippy::too_many_arguments)]
fn eval_v3_plane_f64_inner(
    desc: &TensorRuntimeDesc,
    e: &V3PlaneEntry,
    pslice: &[u8],
    blk_size: usize,
    m_c_stride: usize,
    c_row_base: usize,
    aux_row_offset: usize,
    m_global: usize,
    m_chunk: usize,
    n: usize,
    k: usize,
    x_col: &[f64],
    x_stride_k: usize,
    aux_comp: &AuxCompanionHost<'_>,
    row_filter: Option<&[bool]>,
    c_acc: &mut [f64],
) -> Result<(), String> {
    let total_chunk_elems = m_chunk * k;
    if (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0 && e.encoding == ENC_BLOCK_CSR_PATCH {
        let count = csr_patch_record_count(pslice, e.elem_dtype)?;
        for i in 0..count {
            let (e_idx, raw_val, _) = decode_csr_patch_record_f64(pslice, i, e.elem_dtype);
            let lr = e_idx / k;
            let kg = e_idx % k;
            let aux_rg = aux_row_offset + lr;
            let c_rg = c_row_base + lr;
            if c_rg >= m_c_stride
                || aux_rg >= m_global
                || row_filter.map(|f| !f[aux_rg]).unwrap_or(false)
            {
                continue;
            }
            let val = raw_val * aux_comp.scale_at(aux_rg, kg, m_global, k);
            for col_n in 0..n {
                c_acc[col_n * m_c_stride + c_rg] += val * x_col[col_n * x_stride_k + kg];
            }
        }
        return Ok(());
    }

    if e.encoding == ENC_LEGACY_CASCADE_V2_COMPAT {
        stream_v2_compat_blocks_f64(desc, e, pslice, total_chunk_elems, |base, vals, valid| {
            for j in 0..valid {
                let wv = vals[j];
                if wv == 0.0 {
                    continue;
                }
                let ge = base + j;
                let lr = ge / k;
                let kg = ge % k;
                let aux_rg = aux_row_offset + lr;
                let c_rg = c_row_base + lr;
                if c_rg >= m_c_stride
                    || aux_rg >= m_global
                    || row_filter.map(|f| !f[aux_rg]).unwrap_or(false)
                {
                    continue;
                }
                let wvs = wv * aux_comp.scale_at(aux_rg, kg, m_global, k);
                for col_n in 0..n {
                    c_acc[col_n * m_c_stride + c_rg] += wvs * x_col[col_n * x_stride_k + kg];
                }
            }
            Ok(true)
        })?;
        return Ok(());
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
        let cnt = shdr.tile_count as usize;
        if shdr.idx_offset != 0 && (shdr.idx_offset as usize) + cnt * 4 > pslice.len() {
            return Err("truncated V3 swizzled tile index table".to_string());
        }
        for t_idx in 0..cnt {
            let tile_id = if shdr.idx_offset == 0 {
                t_idx
            } else {
                read_u32_le(&pslice[shdr.idx_offset as usize..], t_idx) as usize
            };
            let tile_m = tile_id / blocks_per_row;
            let col_blk = tile_id % blocks_per_row;
            let rows16 = decode_swizzled_tile_rows_f64(pslice, &shdr, t_idx, nat_dt, elem_dt)?;
            for r in 0..16 {
                let lr = tile_m * 16 + r;
                if lr >= m_chunk {
                    continue;
                }
                let aux_rg = aux_row_offset + lr;
                let c_rg = c_row_base + lr;
                if c_rg >= m_c_stride
                    || aux_rg >= m_global
                    || row_filter.map(|f| !f[aux_rg]).unwrap_or(false)
                {
                    continue;
                }
                for j in 0..64 {
                    let kg = col_blk * 64 + j;
                    if kg >= k {
                        break;
                    }
                    let wv = rows16[r][j] * aux_comp.scale_at(aux_rg, kg, m_global, k);
                    if wv != 0.0 {
                        for col_n in 0..n {
                            c_acc[col_n * m_c_stride + c_rg] += wv * x_col[col_n * x_stride_k + kg];
                        }
                    }
                }
            }
        }
        return Ok(());
    }

    if (e.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0 && e.encoding == ENC_PASSTHROUGH {
        for lr in 0..m_chunk {
            let aux_rg = aux_row_offset + lr;
            let c_rg = c_row_base + lr;
            if c_rg >= m_c_stride
                || aux_rg >= m_global
                || row_filter.map(|f| !f[aux_rg]).unwrap_or(false)
            {
                continue;
            }
            for col_n in 0..n {
                let mut acc = 0.0f64;
                for kg in 0..k {
                    let elem_idx = lr * k + kg;
                    let wv = if matches!(desc.native_dtype, LSI4_DTYPE_F8_E5M2..=LSI4_DTYPE_F64) {
                        decode_float_elem_f64(pslice, elem_idx, desc.native_dtype)
                    } else {
                        decode_int_fp4_elem_f32(pslice, elem_idx, desc.native_dtype) as f64
                    } * aux_comp.scale_at(aux_rg, kg, m_global, k);
                    acc += wv * x_col[col_n * x_stride_k + kg];
                }
                c_acc[col_n * m_c_stride + c_rg] += acc;
            }
        }
        return Ok(());
    }

    let total_blks = total_chunk_elems.div_ceil(blk_size);
    let mut process_block = |blk_id: usize, body: &[u8]| -> Result<(), String> {
        let base_elem = blk_id * blk_size;
        let valid = (total_chunk_elems - base_elem).min(blk_size);
        let lr0 = base_elem / k;
        let aux_rg0 = aux_row_offset + lr0;
        let first_kg = base_elem % k;
        if first_kg + valid <= k
            && aux_rg0 < m_global
            && row_filter.map(|f| !f[aux_rg0]).unwrap_or(false)
        {
            return Ok(());
        }
        let mut vals = [0.0f64; 64];
        decode_v3_single_block_to_f64(
            desc.native_dtype,
            e,
            blk_size,
            valid,
            body,
            &mut vals[..valid],
        )?;
        for j in 0..valid {
            let ge = base_elem + j;
            let lr = ge / k;
            let kg = ge % k;
            let aux_rg = aux_row_offset + lr;
            let c_rg = c_row_base + lr;
            if c_rg >= m_c_stride
                || aux_rg >= m_global
                || row_filter.map(|f| !f[aux_rg]).unwrap_or(false)
            {
                continue;
            }
            let wv = vals[j] * aux_comp.scale_at(aux_rg, kg, m_global, k);
            if wv != 0.0 {
                for col_n in 0..n {
                    c_acc[col_n * m_c_stride + c_rg] += wv * x_col[col_n * x_stride_k + kg];
                }
            }
        }
        Ok(())
    };

    if (e.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) != 0 {
        let (count, fixed_stride, idx_slice, bodies, offsets_opt) =
            unpack_indexed_plane_local(pslice)?;
        for i in 0..count {
            let blk_id = read_u32_le(idx_slice, i) as usize;
            if blk_id >= total_blks {
                continue;
            }
            let body = if fixed_stride > 0 {
                &bodies[i * fixed_stride..(i + 1) * fixed_stride]
            } else {
                let offs = offsets_opt.unwrap();
                let s = read_u32_le(offs, i) as usize;
                let en = read_u32_le(offs, i + 1) as usize;
                &bodies[s..en]
            };
            process_block(blk_id, body)?;
        }
    } else {
        let stride = pslice.len() / total_blks.max(1);
        for blk_id in 0..total_blks {
            let body = &pslice[blk_id * stride..(blk_id + 1) * stride];
            process_block(blk_id, body)?;
        }
    }
    Ok(())
}

/// Evaluate a `block64` V3 payload across active rows in parallel via Rayon in deterministic `0..K` `f64` order.
///
/// Mathematical exactness: Each worker reconstructs one row `row_w[0..k]` in `f64` (including inverse `H_64`
/// Walsh-Hadamard transform, `CSR` patches, and companion scales/zero-points) and sums `0..k` sequentially,
/// guaranteeing `0.0` unit-in-the-last-place (`ULP`) thread-count determinism.
///
/// Used by: `exec_v3_payload_direct_f64` and `funnel_executor::exec_lm_head_funnel_desc`.
/// Calls: `parse_v3_payload_directory`, `v3_plane_slice`, `decode_swizzled_planes_to_block_map`,
/// `lookup_v3_block_body_in_plane`, `decode_split3_two_plane_block64`, `decode_v3_single_block_to_f64`,
/// `fwht64_ortho_f64`, `block64_rademacher_signs`.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_v3_payload_cpu_parallel_f64(
    desc: &TensorRuntimeDesc,
    payload: &[u8],
    include_plane_b: bool,
    overwrite_mode: bool,
    m_total: usize,
    row_offset: usize,
    m_chunk: usize,
    m_global: usize,
    n: usize,
    k: usize,
    x_nat_f64: &[f64],
    aux_comp: &AuxCompanionHost<'_>,
    apply_zp_inline: bool,
    row_filter: Option<&[bool]>,
    c_acc: &mut [f64],
) -> Result<(), String> {
    if m_chunk == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let (hdr, entries) = parse_v3_payload_directory_slice(payload)?;
    let blk_size = hdr.block_size.max(16) as usize;
    if blk_size != 64 {
        return Err("eval_v3_payload_cpu_parallel_f64 requires block_size=64".to_string());
    }
    let total_elems = m_chunk * k;
    let total_blks = total_elems.div_ceil(64);
    let plane_slices: Vec<&[u8]> = entries
        .iter()
        .map(|e| v3_plane_slice(payload, e))
        .collect::<Result<_, _>>()?;

    let active_rows: Vec<usize> = (0..m_chunk)
        .filter(|&lr| {
            let rg = row_offset + lr;
            rg < m_total && rg < m_global && row_filter.map(|f| f[rg]).unwrap_or(true)
        })
        .collect();
    if active_rows.is_empty() {
        return Ok(());
    }

    if include_plane_b {
        let plane_a_int8_idx = entries.iter().enumerate().position(|(idx, e)| {
            (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                && (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0
                && parse_swizzled_tile_plane_header(plane_slices[idx])
                    .is_ok_and(|sh| {
                        sh.idx_offset == 0 && is_supported_funnel_plane_a_subfmt(sh.subfmt)
                    })
        });
        let plane_b_idx = entries.iter().position(|e| {
            (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                && (e.plane_flags & PLANE_FLAG_PLANE_B) != 0
                && (e.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0
                && e.encoding == ENC_SPLIT3_BF16
        });
        if let (Some(pai), Some(pbi)) = (plane_a_int8_idx, plane_b_idx) {
            let pa_slice = plane_slices[pai];
            let pb_slice = plane_slices[pbi];
            if is_split3_plane_b(pb_slice) {
                let nat_dt = DtypeCode::from_u8(desc.native_dtype).unwrap_or(DtypeCode::BF16);
                let has_zp = apply_zp_inline && aux_comp.qzeros.is_some();
                let has_sc =
                    aux_comp.scale.is_some() || (aux_comp.aux.tensor_scale_secondary_f64 - 1.0).abs() > 0.0;
                let row_results: Result<Vec<(usize, Vec<f64>)>, String> = active_rows
                    .into_par_iter()
                    .map(|lr| {
                        let aux_rg = row_offset + lr;
                        let mut row_w = vec![0.0f64; k];
                        decode_funnel_plane_b_row_f64(
                            nat_dt,
                            pa_slice,
                            pb_slice,
                            m_chunk,
                            k,
                            lr,
                            &mut row_w,
                        )?;
                        if has_zp || has_sc {
                            for kk in 0..k {
                                let mut w = row_w[kk];
                                if has_zp {
                                    w -= aux_comp.zp_at(aux_rg, kk, m_global);
                                }
                                if has_sc {
                                    w *= aux_comp.scale_at(aux_rg, kk, m_global, k);
                                }
                                row_w[kk] = w;
                            }
                        }
                        let mut dots = vec![0.0f64; n];
                        for col_n in 0..n {
                            let xr = &x_nat_f64[col_n * k..(col_n + 1) * k];
                            let mut acc = 0.0f64;
                            for kk in 0..k {
                                acc += row_w[kk] * xr[kk];
                            }
                            dots[col_n] = acc;
                        }
                        Ok((lr, dots))
                    })
                    .collect();
                for (lr, dots) in row_results? {
                    let c_rg = row_offset + lr;
                    for col_n in 0..n {
                        let dst = &mut c_acc[col_n * m_total + c_rg];
                        if overwrite_mode {
                            *dst = dots[col_n];
                        } else {
                            *dst += dots[col_n];
                        }
                    }
                }
                return Ok(());
            }
        }
    }

    let (swiz_bpr, swiz_blocks) = decode_swizzled_planes_to_block_map(
        entries,
        &plane_slices,
        desc.native_dtype,
        m_chunk,
        k,
    )?;
    let sparse_filter = row_filter.is_some() && active_rows.len() * 8 < m_chunk;
    let mut dir_a: Vec<Option<(usize, &[u8])>> = Vec::new();
    let mut dir_b: Vec<Option<(usize, &[u8])>> = Vec::new();
    if !sparse_filter {
        dir_a.resize(total_blks, None);
        if include_plane_b {
            dir_b.resize(total_blks, None);
        }
        for (ei, e) in entries.iter().enumerate() {
            if (e.plane_flags & PLANE_FLAG_SIDEBAND) != 0
                || (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0
                || (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0
                || e.tier_id == 0
                || e.tier_id >= 0x80
            {
                continue;
            }
            let is_b = (e.plane_flags & PLANE_FLAG_PLANE_B) != 0;
            if is_b && !include_plane_b {
                continue;
            }
            let pslice = plane_slices[ei];
            let dst = if is_b { &mut dir_b } else { &mut dir_a };
            if (e.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) != 0 {
                let (count, fixed_stride, idx_slice, bodies, offsets_opt) =
                    unpack_indexed_plane_local(pslice)?;
                for i in 0..count {
                    let blk_id = read_u32_le(idx_slice, i) as usize;
                    if blk_id < total_blks {
                        let body = if fixed_stride > 0 {
                            &bodies[i * fixed_stride..(i + 1) * fixed_stride]
                        } else {
                            let offs = offsets_opt.unwrap();
                            let s = read_u32_le(offs, i) as usize;
                            let en = read_u32_le(offs, i + 1) as usize;
                            &bodies[s..en]
                        };
                        dst[blk_id] = Some((ei, body));
                    }
                }
            } else {
                let stride = pslice.len() / total_blks.max(1);
                for blk_id in 0..total_blks {
                    dst[blk_id] = Some((ei, &pslice[blk_id * stride..(blk_id + 1) * stride]));
                }
            }
        }
    }

    let mut csr_by_row: Vec<Vec<(usize, f64, bool)>> = Vec::new();
    let meta_outliers_opt = parse_gpu_exec_meta_from_payload(payload)?.filter(|(_, mh, _)| {
        (mh.meta_flags_u32
            & (LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS | LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS))
            != 0
    });
    let has_csr = entries.iter().any(|e| {
        (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0
            && (include_plane_b || (e.plane_flags & PLANE_FLAG_PLANE_B) == 0)
    }) || meta_outliers_opt.is_some();
    if has_csr {
        csr_by_row.resize_with(m_chunk, Vec::new);
        for (ei, e) in entries.iter().enumerate() {
            if (e.plane_flags & PLANE_FLAG_CSR_PATCH) == 0 || e.encoding != ENC_BLOCK_CSR_PATCH {
                continue;
            }
            if !include_plane_b && (e.plane_flags & PLANE_FLAG_PLANE_B) != 0 {
                continue;
            }
            let pslice = plane_slices[ei];
            let is_h64 = (e.plane_flags & PLANE_FLAG_H64) != 0;
            let count = csr_patch_record_count(pslice, e.elem_dtype)?;
            for i in 0..count {
                let (e_idx, val, _) = decode_csr_patch_record_f64(pslice, i, e.elem_dtype);
                let lr = e_idx / k;
                let kg = e_idx % k;
                if lr < m_chunk {
                    csr_by_row[lr].push((kg, val, is_h64));
                }
            }
        }
        if let Some((_, ref mh, msl)) = meta_outliers_opt {
            visit_dyadic_outliers_in_meta(mh, msl, |lr, kg, vf, is_nz| {
                if !is_nz && lr < m_chunk && kg < k {
                    csr_by_row[lr].push((kg, vf, false));
                }
            })?;
        }
    }

    let eff_sign_seed = effective_v3_sign_seed_entries(desc.sign_seed_u64, entries, &plane_slices);
    let sign_mask_owned = if entries.iter().any(|e| (e.plane_flags & PLANE_FLAG_H64) != 0) {
        entries
            .iter()
            .enumerate()
            .find(|(_, e)| {
                e.tier_id == PLANE_TIER_SIGN_MASK
                    && e.encoding != ENC_SIGN_MASK
                    && e.byte_len_u32 > 0
            })
            .map(|(ei, _)| plane_slices[ei])
    } else {
        None
    };
    let has_zp = apply_zp_inline && aux_comp.qzeros.is_some();
    let has_sc = aux_comp.scale.is_some() || (aux_comp.aux.tensor_scale_secondary_f64 - 1.0).abs() > 0.0;

    let row_results: Result<Vec<(usize, Vec<f64>)>, String> = active_rows
        .into_par_iter()
        .map(|lr| {
            let aux_rg = row_offset + lr;
            let row_start_elem = lr * k;
            let row_end_elem = row_start_elem + k;
            let b_first = row_start_elem / 64;
            let b_last = (row_end_elem - 1) / 64;
            let mut row_w = vec![0.0f64; k];
            let mut h64_bufs: Option<Vec<[f64; 64]>> = None;
            let mut h64_used: Vec<bool> = Vec::new();

            if !swiz_blocks.is_empty() {
                for col_blk in 0..swiz_bpr {
                    if let Some((is_h64_s, ref svals)) = swiz_blocks[lr * swiz_bpr + col_blk] {
                        if is_h64_s && k % 64 == 0 {
                            let num_b64 = k / 64;
                            if h64_bufs.is_none() {
                                h64_bufs = Some(vec![[0.0f64; 64]; num_b64]);
                                h64_used = vec![false; num_b64];
                            }
                            let hb = h64_bufs.as_mut().unwrap();
                            for j in 0..64 {
                                hb[col_blk][j] += svals[j];
                            }
                            h64_used[col_blk] = true;
                        } else {
                            for j in 0..64 {
                                let kk = col_blk * 64 + j;
                                if kk >= k {
                                    break;
                                }
                                row_w[kk] += svals[j];
                            }
                        }
                    }
                }
            }

            for blk_id in b_first..=b_last {
                if !swiz_blocks.is_empty()
                    && (k % 64 != 0 || swiz_blocks.get(blk_id).and_then(|s| *s).is_some())
                {
                    continue;
                }
                let found_a = if sparse_filter {
                    let mut fa = None;
                    for (ei, e) in entries.iter().enumerate() {
                        if (e.plane_flags & PLANE_FLAG_SIDEBAND) != 0
                            || (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0
                            || (e.plane_flags & PLANE_FLAG_PLANE_B) != 0
                            || (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0
                            || e.tier_id == 0
                            || e.tier_id >= 0x80
                        {
                            continue;
                        }
                        if let Some(body) =
                            lookup_v3_block_body_in_plane(e, plane_slices[ei], blk_id, total_blks)?
                        {
                            fa = Some((ei, body));
                            break;
                        }
                    }
                    fa
                } else {
                    dir_a[blk_id]
                };

                let found_b = if !include_plane_b {
                    None
                } else if sparse_filter {
                    let mut fb = None;
                    for (ei, e) in entries.iter().enumerate() {
                        if (e.plane_flags & PLANE_FLAG_SIDEBAND) != 0
                            || (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0
                            || (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                            || e.tier_id >= 0x80
                        {
                            continue;
                        }
                        if let Some(body) =
                            lookup_v3_block_body_in_plane(e, plane_slices[ei], blk_id, total_blks)?
                        {
                            fb = Some((ei, body));
                            break;
                        }
                    }
                    fb
                } else {
                    dir_b[blk_id]
                };

                let base_elem = blk_id * 64;
                let valid = (total_elems - base_elem).min(64);
                let mut vals = [0.0f64; 64];
                let is_h64_a: bool;

                if let Some((ei_a, body_a)) = found_a {
                    let ea = &entries[ei_a];
                    is_h64_a = (ea.plane_flags & PLANE_FLAG_H64) != 0;
                    if ea.encoding == ENC_SPLIT3_BF16 {
                        let body_b_opt = found_b.map(|(_, bb)| bb);
                        let split_dt = DtypeCode::from_u8(desc.native_dtype).ok_or_else(|| {
                            format!("unsupported ENC_SPLIT3_BF16 dtype {}", desc.native_dtype)
                        })?;
                        decode_exp_delta_split_block64_f64(
                            split_dt,
                            body_a,
                            body_b_opt,
                            &mut vals,
                        )?;
                    } else {
                        decode_v3_single_block_to_f64(
                            desc.native_dtype,
                            ea,
                            64,
                            valid,
                            body_a,
                            &mut vals,
                        )?;
                        if let Some((ei_b, body_b)) = found_b {
                            let eb = &entries[ei_b];
                            let mut vals_b = [0.0f64; 64];
                            decode_v3_single_block_to_f64(
                                desc.native_dtype,
                                eb,
                                64,
                                valid,
                                body_b,
                                &mut vals_b,
                            )?;
                            if ((eb.plane_flags & PLANE_FLAG_H64) != 0) == is_h64_a {
                                for j in 0..valid {
                                    vals[j] += vals_b[j];
                                }
                            } else {
                                for j in 0..valid {
                                    let ge = base_elem + j;
                                    if ge >= row_start_elem && ge < row_end_elem {
                                        row_w[ge - row_start_elem] += vals_b[j];
                                    }
                                }
                            }
                        }
                    }
                } else if let Some((ei_b, body_b)) = found_b {
                    let eb = &entries[ei_b];
                    is_h64_a = (eb.plane_flags & PLANE_FLAG_H64) != 0;
                    decode_v3_single_block_to_f64(
                        desc.native_dtype,
                        eb,
                        64,
                        valid,
                        body_b,
                        &mut vals,
                    )?;
                } else {
                    continue;
                }

                if is_h64_a && k % 64 == 0 {
                    let num_b64 = k / 64;
                    if h64_bufs.is_none() {
                        h64_bufs = Some(vec![[0.0f64; 64]; num_b64]);
                        h64_used = vec![false; num_b64];
                    }
                    let hb = h64_bufs.as_mut().unwrap();
                    for j in 0..valid {
                        let ge = base_elem + j;
                        if ge >= row_start_elem && ge < row_end_elem {
                            let kk = ge - row_start_elem;
                            hb[kk / 64][kk % 64] += vals[j];
                            h64_used[kk / 64] = true;
                        }
                    }
                } else {
                    for j in 0..valid {
                        let ge = base_elem + j;
                        if ge >= row_start_elem && ge < row_end_elem {
                            row_w[ge - row_start_elem] += vals[j];
                        }
                    }
                }
            }

            if has_csr {
                for &(kg, val, is_h64) in &csr_by_row[lr] {
                    if is_h64 && k % 64 == 0 {
                        let num_b64 = k / 64;
                        if h64_bufs.is_none() {
                            h64_bufs = Some(vec![[0.0f64; 64]; num_b64]);
                            h64_used = vec![false; num_b64];
                        }
                        h64_bufs.as_mut().unwrap()[kg / 64][kg % 64] += val;
                        h64_used[kg / 64] = true;
                    } else {
                        row_w[kg] += val;
                    }
                }
            }

            if let Some(ref mut hb) = h64_bufs {
                let num_b64 = k / 64;
                for b in 0..num_b64 {
                    if h64_used[b] {
                        let sbits = if let Some(sm) = sign_mask_owned {
                            if (b + 1) * 8 <= sm.len() {
                                u64::from_le_bytes(sm[b * 8..(b + 1) * 8].try_into().unwrap())
                            } else {
                                0
                            }
                        } else if eff_sign_seed != 0 {
                            block64_rademacher_signs(eff_sign_seed, b as u64)
                        } else {
                            0
                        };
                        let mut tmp = hb[b];
                        fwht64_ortho_f64(&mut tmp);
                        for j in 0..64 {
                            let kk = b * 64 + j;
                            if kk < k {
                                let inv = if ((sbits >> j) & 1) != 0 {
                                    -tmp[j]
                                } else {
                                    tmp[j]
                                };
                                row_w[kk] += inv;
                            }
                        }
                    }
                }
            }

            if has_zp || has_sc {
                for kk in 0..k {
                    let mut w = row_w[kk];
                    if has_zp {
                        w -= aux_comp.zp_at(aux_rg, kk, m_global);
                    }
                    if has_sc {
                        w *= aux_comp.scale_at(aux_rg, kk, m_global, k);
                    }
                    row_w[kk] = w;
                }
            }

            let mut dots = vec![0.0f64; n];
            for col_n in 0..n {
                let xr = &x_nat_f64[col_n * k..(col_n + 1) * k];
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc += row_w[kk] * xr[kk];
                }
                dots[col_n] = acc;
            }
            Ok((lr, dots))
        })
        .collect();

    for (lr, dots) in row_results? {
        let c_rg = row_offset + lr;
        for col_n in 0..n {
            let dst = &mut c_acc[col_n * m_total + c_rg];
            if overwrite_mode {
                *dst = dots[col_n];
            } else {
                *dst += dots[col_n];
            }
        }
    }
    Ok(())
}

/// Evaluate a V3 payload directly into `c_acc` (`f64`) across any block size (`16` or `64`), pairing
/// two-plane `ENC_SPLIT3_BF16` (`Plane-A | Plane-B`) and online `H_64`-rotated activations seamlessly.
///
/// Used by: `Lsi4Runtime::exec_linear_f64_host` and `moe_executor::exec_moe_grouped_desc`.
/// Calls: `eval_v3_payload_cpu_parallel_f64`, `decode_split3_two_plane_block64`,
/// `lookup_v3_block_body_in_plane`, `eval_v3_plane_f64_inner`.
#[allow(clippy::too_many_arguments)]
pub(super) fn exec_v3_payload_direct_f64(
    desc: &TensorRuntimeDesc,
    payload: &[u8],
    mask: DisabledDtypesMask,
    x_nat: &[f64],
    x_h64: Option<&[f64]>,
    c_acc: &mut [f64],
    m_total: usize,
    m_chunk: usize,
    row_offset: usize,
    n: usize,
    k: usize,
    aux_comp: &AuxCompanionHost<'_>,
    row_filter: Option<&[bool]>,
) -> Result<(), String> {
    let (hdr, entries) = parse_v3_payload_directory_slice(payload)?;
    let blk_size = hdr.block_size.max(16) as usize;
    let m_global = (desc.m_rows.max(1) as usize) * (desc.num_experts.max(1) as usize);
    if blk_size == 64
        && k % 64 == 0
        && desc.transform_kind == 0
        && !entries.iter().any(|e| (e.plane_flags & PLANE_FLAG_H64) != 0)
        && !entries.iter().any(|e| e.encoding == ENC_LEGACY_CASCADE_V2_COMPAT)
    {
        return eval_v3_payload_cpu_parallel_f64(
            desc,
            payload,
            true,
            false,
            m_total,
            row_offset,
            m_chunk,
            m_global.max(m_total),
            n,
            k,
            x_nat,
            aux_comp,
            false,
            row_filter,
            c_acc,
        );
    }
    let x_h64_stride = k.div_ceil(64) * 64;

    let split3_b_opt = entries
        .iter()
        .find(|e| e.encoding == ENC_SPLIT3_BF16 && (e.plane_flags & PLANE_FLAG_PLANE_B) != 0);
    let split3_b_slice = match split3_b_opt {
        Some(eb) => Some((eb, v3_plane_slice(payload, eb)?)),
        None => None,
    };

    for e in entries {
        if (e.plane_flags & PLANE_FLAG_SIDEBAND) != 0 || e.tier_id == 0 || e.tier_id >= 0x80 {
            continue;
        }
        if e.encoding == ENC_SPLIT3_BF16 && (e.plane_flags & PLANE_FLAG_PLANE_B) != 0 {
            continue;
        }
        let _ = tier_entry_allowed_under_mask(e, desc.native_dtype, mask);
        let pslice = v3_plane_slice(payload, e)?;
        if e.encoding == ENC_SPLIT3_BF16 && blk_size == 64 {
            let total_chunk_elems = m_chunk * k;
            let total_blks = total_chunk_elems.div_ceil(64);
            let mut eval_pair = |blk_id: usize, body_a: &[u8]| -> Result<(), String> {
                let base_elem = blk_id * 64;
                let valid = (total_chunk_elems - base_elem).min(64);
                let body_b = match split3_b_slice {
                    Some((eb, sb)) => lookup_v3_block_body_in_plane(eb, sb, blk_id, total_blks)?,
                    None => None,
                };
                let mut vals = [0.0f64; 64];
                let split_dt = DtypeCode::from_u8(desc.native_dtype).ok_or_else(|| {
                    format!("unsupported ENC_SPLIT3_BF16 dtype {}", desc.native_dtype)
                })?;
                decode_exp_delta_split_block64_f64(split_dt, body_a, body_b, &mut vals)?;
                for j in 0..valid {
                    let ge = base_elem + j;
                    let lr = ge / k;
                    let kg = ge % k;
                    let aux_rg = row_offset + lr;
                    let c_rg = row_offset + lr;
                    if c_rg >= m_total
                        || aux_rg >= m_global.max(m_total)
                        || row_filter.map(|f| !f[aux_rg]).unwrap_or(false)
                    {
                        continue;
                    }
                    let wv = vals[j] * aux_comp.scale_at(aux_rg, kg, m_global.max(m_total), k);
                    if wv != 0.0 {
                        for col_n in 0..n {
                            c_acc[col_n * m_total + c_rg] += wv * x_nat[col_n * k + kg];
                        }
                    }
                }
                Ok(())
            };
            if (e.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) != 0 {
                let (count, fixed_stride, idx_slice, bodies, offsets_opt) =
                    unpack_indexed_plane_local(pslice)?;
                for i in 0..count {
                    let blk_id = read_u32_le(idx_slice, i) as usize;
                    if blk_id < total_blks {
                        let body_a = if fixed_stride > 0 {
                            &bodies[i * fixed_stride..(i + 1) * fixed_stride]
                        } else {
                            let offs = offsets_opt.unwrap();
                            let s = read_u32_le(offs, i) as usize;
                            let en = read_u32_le(offs, i + 1) as usize;
                            &bodies[s..en]
                        };
                        eval_pair(blk_id, body_a)?;
                    }
                }
            } else {
                let stride = pslice.len() / total_blks.max(1);
                for blk_id in 0..total_blks {
                    eval_pair(blk_id, &pslice[blk_id * stride..(blk_id + 1) * stride])?;
                }
            }
            continue;
        }
        let is_h64 = (e.plane_flags & PLANE_FLAG_H64) != 0;
        let xs = if is_h64 { x_h64.unwrap_or(x_nat) } else { x_nat };
        let xk = if is_h64 && x_h64.is_some() {
            x_h64_stride
        } else {
            k
        };
        eval_v3_plane_f64_inner(
            desc,
            e,
            pslice,
            blk_size,
            m_total,
            row_offset,
            row_offset,
            m_global.max(m_total),
            m_chunk,
            n,
            k,
            xs,
            xk,
            aux_comp,
            row_filter,
            c_acc,
        )?;
    }
    if let Some((_, meta_hdr, mslice)) = parse_gpu_exec_meta_from_payload(payload)? {
        if (meta_hdr.meta_flags_u32
            & (LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS | LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS))
            != 0
        {
            visit_dyadic_outliers_in_meta(&meta_hdr, mslice, |lr, kg, vf, is_nz| {
                if !is_nz && lr < m_chunk && kg < k {
                    let aux_rg = row_offset + lr;
                    let c_rg = row_offset + lr;
                    if c_rg < m_total
                        && aux_rg < m_global.max(m_total)
                        && row_filter.map(|f| f[aux_rg]).unwrap_or(true)
                    {
                        let val = vf * aux_comp.scale_at(aux_rg, kg, m_global.max(m_total), k);
                        for col_n in 0..n {
                            c_acc[col_n * m_total + c_rg] += val * x_nat[col_n * k + kg];
                        }
                    }
                }
            })?;
        }
    }
    Ok(())
}

/// Evaluate a single V3 plane `e` on CPU and accumulate the rounded `f32` contribution into `c_acc`.
///
/// Used by: `Lsi4Runtime::exec_v3_single_payload_f32` and `funnel_executor::exec_lm_head_funnel_desc`.
/// Calls: `eval_v3_plane_f64_inner`.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_v3_plane_cpu_f32(
    desc: &TensorRuntimeDesc,
    e: &V3PlaneEntry,
    pslice: &[u8],
    blk_size: usize,
    m_chunk: usize,
    aux_row_offset: usize,
    m_global: usize,
    n: usize,
    k: usize,
    x_f32_col: &[f32],
    x_stride_k: usize,
    aux_comp: &AuxCompanionHost<'_>,
    row_filter: Option<&[bool]>,
    c_acc: &mut [f32],
) -> Result<(), String> {
    let mut c64 = vec![0.0f64; m_chunk * n];
    let x64: Vec<f64> = x_f32_col.iter().map(|&v| v as f64).collect();
    eval_v3_plane_f64_inner(
        desc,
        e,
        pslice,
        blk_size,
        m_chunk,
        0,
        aux_row_offset,
        m_global,
        m_chunk,
        n,
        k,
        &x64,
        x_stride_k,
        aux_comp,
        row_filter,
        &mut c64,
    )?;
    for i in 0..c64.len() {
        c_acc[i] += c64[i] as f32;
    }
    Ok(())
}

/// Build a `CpuV3CompanionSpec` binding host-accessible external scales, zero-points, `g_idx`,
/// `sign_mask`, and scale overrides for pure-integer CPU `AVX-512 VNNI` execution.
///
/// Used by: `Lsi4Runtime::exec_v3_single_payload_f32`, `Lsi4Runtime::exec_linear_general_bytes`,
/// `funnel_executor::{exec_lm_head_funnel_desc, exec_lm_head_funnel_plan_with_mem}`, and
/// `moe_executor::exec_moe_grouped_cpu_or_f64`.
/// Calls: None (struct literal binding borrowed companion slices).
#[inline]
pub(super) fn build_cpu_vnni_companion_spec<'a>(
    aux: &ResolvedAux,
    aux_comp: &'a AuxCompanionHost<'_>,
    sign_mask: Option<&'a [u8]>,
) -> CpuV3CompanionSpec<'a> {
    CpuV3CompanionSpec {
        scale_bytes: aux_comp.scale.as_deref(),
        scale_dtype: aux.scale_dtype,
        scale_mode: aux.scale_mode,
        group_size: aux.group_size,
        scale_cols: aux.scale_cols,
        block_n: aux.block_n,
        block_k: aux.block_k,
        qzeros_bytes: aux_comp.qzeros.as_deref(),
        zero_dtype: aux.zero_dtype,
        gptq_v1_plus_one: aux.gptq_v1_plus_one,
        g_idx: aux_comp.g_idx.as_deref(),
        sign_mask,
        tensor_scale_secondary_override: Some(aux.tensor_scale_secondary),
        post_scale_f32_override: Some(aux.post_scale_f32),
        prec_out_dtype_override: None,
    }
}

// ============================================================================
// Multi-Backend Lsi4Runtime Linear Projection & Dequantization Executors
// ============================================================================

thread_local! {
    static TEST_MC_SPLIT_K_OVERRIDE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// Internal `exec_mem_flags` bit clearing `LSI4_MC_CALL_TORCH_STAGE_RNE` at `n_tokens == 1` on
/// non-`Olmoe` `K <= 2048` RDNA 4 `BF16` projections so `gemv_bf16_fast_n1` runs full `8`-wave
/// parallel workgroups (`M/16` WGs) while keeping `TORCH_STAGE_RNE` active on `N >= 2` prefill
/// and on `K > 2048` (`down_proj`, routed via `lsi4_rdna4_dyadic_bf16_mc_gemm_f32` across `M/16` WGs).
pub(crate) const MEM_FLAG_HIP_N1_FAST_K2048: u32 = 1 << 20;

impl Lsi4Runtime {
    /// Override Matrix-Core `Split-K` factor (`Some(1..=256)` or `None` for automatic heuristic)
    /// on the calling thread for deterministic `Split-K` bit-identity verification tests.
    ///
    /// Used by: `Split-K` reduction-order bit-identity tests in `engine/tests/runtime_parity/multi_dtype_and_h64.rs`.
    /// Calls: `LocalKey::with` and `Cell::set`.
    #[inline]
    pub fn set_test_mc_split_k_override(split_k: Option<u32>) {
        TEST_MC_SPLIT_K_OVERRIDE.with(|c| c.set(split_k));
    }

    #[inline]
    pub(super) fn is_test_mc_split_k_override_active() -> bool {
        TEST_MC_SPLIT_K_OVERRIDE.with(|c| c.get().is_some())
    }

    /// Select Matrix-Core `Split-K` factor (`1` when `Split-K` is inactive).
    ///
    /// Used by: `Lsi4Runtime::choose_mc_split_k_for_arch` and unit tests.
    /// Calls: `Self::choose_mc_split_k_for_arch`.
    #[cfg(test)]
    #[inline]
    fn choose_mc_split_k(
        m: u32,
        n: u32,
        k: u32,
        native_dtype: u8,
        is_strict: bool,
        write_rowmajor_typed: bool,
    ) -> u32 {
        Self::choose_mc_split_k_for_arch(
            m,
            n,
            k,
            native_dtype,
            is_strict,
            write_rowmajor_typed,
            false,
        )
    }

    /// Select the architecture-aware Matrix-Core `Split-K` partition count (`1` when unpartitioned,
    /// or `2..=256` when small-`M` / large-`K` occupancy benefits from associative sticky integer `Split-K`).
    ///
    /// Used by: `Self::exec_mc_single_strided_on_hip`, `Self::exec_rdna4_mc_chunks_strided_in_ws`, and unit tests.
    /// Calls: `LocalKey::with` and `Cell::get` (`TEST_MC_SPLIT_K_OVERRIDE`).
    #[inline]
    fn choose_mc_split_k_for_arch(
        m: u32,
        n: u32,
        k: u32,
        native_dtype: u8,
        is_strict: bool,
        write_rowmajor_typed: bool,
        allow_strict_f32: bool,
    ) -> u32 {
        if write_rowmajor_typed {
            if let Some(ov) = TEST_MC_SPLIT_K_OVERRIDE.with(|c| c.get()) {
                return ov.clamp(1, 256);
            }
        }
        let tiles_m = (m as usize).div_ceil(16);
        let num_b64 = (k as usize).div_ceil(64);
        let max_n = if matches!(
            native_dtype,
            LSI4_DTYPE_I4_PACKED | LSI4_DTYPE_U4_PACKED | LSI4_DTYPE_I32 | LSI4_DTYPE_U32
        ) {
            256u32
        } else {
            8u32
        };
        if !write_rowmajor_typed
            || n > max_n
            || tiles_m >= 512
            || num_b64 < 16
            || (is_strict && native_dtype == LSI4_DTYPE_F32 && !allow_strict_f32)
        {
            return 1;
        }
        let is_pure_float = matches!(
            native_dtype,
            LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32
        );
        if !is_pure_float && (num_b64 % 4) == 0 {
            let exact_256 = num_b64 / 4;
            if exact_256 >= 2 && tiles_m * exact_256 <= 4096 {
                return exact_256 as u32;
            }
        }
        let max_ctas = if is_pure_float { 2048usize } else { 4096usize };
        let mut sk = 1usize;
        for cand in [2usize, 4, 8, 16] {
            if num_b64.div_ceil(cand) >= 4 && tiles_m * cand <= max_ctas {
                sk = cand;
            }
        }
        sk as u32
    }

    /// Obtain a fresh monotonic `step_seq` for non-sibling HIP execution paths (or adopt `explicit_step_seq`
    /// when supplied by a grouped caller), invalidating stale sibling activation-cache state on `hip_stream`.
    ///
    /// Exactness: Guarantees every non-sibling projection advances `HipStreamExecWorkspace::next_step_seq`
    /// monotonically while preserving caller-grouped step sequences across multi-expert Mixture-of-Experts steps.
    ///
    /// Used by: `try_exec_matrix_core_hip`, `try_exec_hipblaslt_linear`, `try_exec_direct_hip`,
    /// `try_exec_v3_hip`, `dequant_desc`, `funnel_executor`, `embedding_executor`, and `moe_executor`.
    /// Calls: `HipBackend::with_stream_workspace` and `HipStreamExecWorkspace::invalidate_act_cache`.
    pub(super) fn begin_non_sibling_step_seq_on_hip(
        &self,
        hip: &HipBackend,
        hip_stream: *mut c_void,
        explicit_step_seq: Option<u64>,
    ) -> u64 {
        hip.with_stream_workspace(hip_stream, |ws| match explicit_step_seq {
            Some(seq) => {
                let s = seq.max(1);
                if s > ws.next_step_seq {
                    ws.next_step_seq = s;
                }
                ws.act_cache = ActCacheState {
                    step_seq: s,
                    ..Default::default()
                };
                s
            }
            None => ws.invalidate_act_cache(),
        })
    }

    /// Stage a host-resident weight slice (`host_slice`) into `hip_stream`'s persistent tagged
    /// `ColdStagingSlot` (`(cold_staging_tensor_uid(desc, host_slice, sub_salt), expert_index, step_seq)`),
    /// returning the device pointer (`*const c_void`).
    ///
    /// Lifetime & math exactness: Reuses an already-staged device pointer with `0` Host-to-Device
    /// uploads when `(tensor_unique_id, expert_index, step_seq)` hits in the same forward step, reuses
    /// persistent `ColdStagingSlot` `VRAM` capacity across steps with `0` `hipMalloc`/`hipFree` churn,
    /// and retires undersized prior buffers through `keepalive_ring`.
    ///
    /// Used by: `try_exec_matrix_core_hip`, `try_exec_hipblaslt_linear`, `try_exec_direct_hip`,
    /// `try_exec_v3_hip`, `dequant_desc`, `funnel_executor::try_exec_v3_funnel_hip`, and
    /// `embedding_executor::exec_embed_desc`.
    /// Calls: `cold_staging_tensor_uid`, `HipBackend::with_stream_workspace`, and
    /// `HipStreamExecWorkspace::stage_cold_host_slice`.
    pub(super) fn stage_cold_host_slice_on_hip(
        &self,
        hip: &HipBackend,
        hip_stream: *mut c_void,
        desc: &TensorRuntimeDesc,
        host_slice: &[u8],
        sub_salt: u64,
        expert_index: u32,
        step_seq: u64,
    ) -> Result<*const c_void, String> {
        let uid = cold_staging_tensor_uid(desc, host_slice, sub_salt);
        let (ptr, _was_hit) = hip.with_stream_workspace(hip_stream, |ws| {
            ws.stage_cold_host_slice(hip, hip_stream, (uid, expert_index, step_seq), host_slice)
        })?;
        Ok(ptr)
    }

    /// Verify at dispatch time whether an RDNA 4 projection can execute in a single `8`-wave
    /// (`256`-thread) fused decode kernel launch directly from raw activations (`0` `act_quant`,
    /// `0` `Split-K` epilogue), returning its validated mode `0..=6`.
    ///
    /// Used by: `Self::{exec_mc_single_strided_on_hip, exec_rdna4_mc_chunks_strided_in_ws, try_exec_matrix_core_hip, exec_linear_plan_with_mem}`.
    /// Calls: `HipBackend::has_rdna4_fused_gemv`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn can_dispatch_rdna4_fused_gemv(
        hip: &HipBackend,
        fused_gemv_mode: Option<u8>,
        is_strict: bool,
        allow_bf16_strict_fast: bool,
        stagger_rne: bool,
        perm_k_dev: *const c_void,
        needs_h64: bool,
        act_d: u8,
        out_d: u8,
        bias_dtype: u8,
        n: u32,
        k: u32,
    ) -> Option<u8> {
        let mode = fused_gemv_mode?;
        let _ = k;
        if !hip.has_rdna4_fused_gemv()
            || !perm_k_dev.is_null()
            || needs_h64
            || n == 0
            || TEST_MC_SPLIT_K_OVERRIDE.with(|c| c.get()).is_some()
        {
            return None;
        }
        if !matches!(out_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
            || !matches!(bias_dtype, 0 | LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
        {
            return None;
        }
        match mode {
            0 | 1 => {
                if (1..=4).contains(&n)
                    && matches!(act_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
                {
                    Some(mode)
                } else {
                    None
                }
            }
            7 => {
                let n_ok = if stagger_rne {
                    n == 1
                } else {
                    (1..=16).contains(&n)
                };
                if (!is_strict || allow_bf16_strict_fast)
                    && n_ok
                    && matches!(act_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
                {
                    Some(7)
                } else {
                    None
                }
            }
            8 => {
                if !is_strict
                    && (1..=8).contains(&n)
                    && matches!(act_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
                {
                    Some(8)
                } else {
                    None
                }
            }
            2 => {
                if (1..=4).contains(&n)
                    && out_d == LSI4_DTYPE_F32
                    && matches!(act_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
                {
                    Some(2)
                } else {
                    None
                }
            }
            3..=6 => {
                if !is_strict
                    && n >= 1
                    && matches!(
                        act_d,
                        LSI4_DTYPE_BF16
                            | LSI4_DTYPE_F16
                            | LSI4_DTYPE_F32
                            | LSI4_DTYPE_I8
                            | LSI4_DTYPE_F8_E4M3
                    )
                {
                    Some(mode)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Return `Some(fast_dtype_idx)` (`0` = `BF16` fast `lsi4_rdna4_dyadic_bf16_mc_{gemm,prefill}_f32`,
    /// `1` = `FP16` fast `lsi4_rdna4_dyadic_fp16_mc_{gemm,prefill}_f32`) when an `N >= 5` (or `N >= 2`
    /// under `stagger_rne`) RDNA 4 projection can execute directly from raw `x_dev` without `launch_h64_quant_act_tiles`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn can_dispatch_rdna4_dyadic_fast_mc(
        hip: &HipBackend,
        fused_gemv_mode: Option<u8>,
        fam_flags: u32,
        raw_mc_flag: u32,
        is_strict: bool,
        allow_bf16_strict_fast: bool,
        stagger_rne: bool,
        perm_k_dev: *const c_void,
        needs_h64: bool,
        needs_x_h64_f32: bool,
        act_d: u8,
        out_d: u8,
        bias_dtype: u8,
        n: u32,
        k: u32,
    ) -> Option<u8> {
        let mode = fused_gemv_mode?;
        let _ = k;
        let min_n = if stagger_rne && mode == 7 { 2 } else { 5 };
        if !hip.is_rdna4()
            || raw_mc_flag != 0
            || !perm_k_dev.is_null()
            || needs_h64
            || needs_x_h64_f32
            || n < min_n
            || fam_flags != MC_CALL_FAM_DYADIC
            || !matches!(act_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
            || !matches!(out_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
            || !matches!(bias_dtype, 0 | LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
        {
            return None;
        }
        match mode {
            7 if !is_strict || allow_bf16_strict_fast => Some(0),
            8 if !is_strict => Some(1),
            _ => None,
        }
    }

    /// Launch a single-chunk 32-bit integer Matrix-Core projection on AMD HIP (`launch_h64_quant_act_tiles`
    /// -> `launch_v3_matrix_core_gemm_f32` -> optional `launch_splitk_reduce_epilogue`), sharing sliced
    /// input activation views across sibling `Q/K/V` or `gate/up` projections via `ws.act_cache` (`0` host syncs).
    ///
    /// Used by: `Lsi4Runtime::try_exec_matrix_core_hip` and `Lsi4Runtime::exec_linear_plan`.
    /// Calls: `Self::choose_mc_split_k`, `encode_act_quant_transform_kind`,
    /// `HipStreamExecWorkspace::{invalidate_act_cache, match_or_begin_act_cache}`,
    /// `HipBackend::launch_h64_quant_act_tiles`, `HipBackend::launch_v3_matrix_core_gemm_f32`,
    /// and `HipBackend::launch_splitk_reduce_epilogue`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_mc_single_on_hip(
        &self,
        planes_dev: *const c_void,
        mc_plan_dev: *const c_void,
        perm_k_dev: *const c_void,
        sign_mask_dev: *const c_void,
        sign_seed_u64: u64,
        transform_kind: u32,
        needs_nat: bool,
        needs_h64: bool,
        nat_views: u8,
        h64_views: u8,
        needs_x_h64_f32: bool,
        x_dev: *const c_void,
        x_is_caller_device: bool,
        bias_dev: *const c_void,
        bias_dtype: u8,
        out_dev: *mut c_void,
        tensor_scale_secondary: f32,
        post_scale_f32: f32,
        m: u32,
        n: u32,
        k: u32,
        native_dtype: u8,
        act_d: u8,
        out_d: u8,
        call_flags: u32,
        fused_gemv_mode: Option<u8>,
        sibling_tag: u32,
        explicit_step_seq: Option<u64>,
        hip: &HipBackend,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        self.exec_mc_single_strided_on_hip(
            planes_dev,
            mc_plan_dev,
            perm_k_dev,
            sign_mask_dev,
            sign_seed_u64,
            transform_kind,
            needs_nat,
            needs_h64,
            nat_views,
            h64_views,
            needs_x_h64_f32,
            x_dev,
            x_is_caller_device,
            bias_dev,
            bias_dtype,
            out_dev,
            tensor_scale_secondary,
            post_scale_f32,
            m,
            n,
            k,
            native_dtype,
            act_d,
            out_d,
            call_flags,
            fused_gemv_mode,
            0,
            0,
            sibling_tag,
            explicit_step_seq,
            hip,
            hip_stream,
        )
    }

    /// Slice input activations once per sibling group on `hip_stream`, launch the disjoint `< 16`-KB
    /// 32-bit integer Matrix-Core projection kernel(s) into `(row_offset, out_row_stride)`, and reduce
    /// multi-family or `Split-K` sticky integer partials (`i64` or `FP32`-only `u128`) in a single RNE epilogue.
    ///
    /// Used by: `Self::exec_mc_single_on_hip` and `Self::try_exec_matrix_core_hip`.
    /// Calls: `Self::choose_mc_split_k_for_arch`, `HipBackend::with_stream_workspace`,
    /// `encode_act_quant_transform_kind`, `HipBackend::launch_h64_quant_act_tiles`,
    /// `HipBackend::launch_v3_matrix_core_gemm_strided`, and `HipBackend::launch_splitk_reduce_sticky_epilogue`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_mc_single_strided_on_hip(
        &self,
        planes_dev: *const c_void,
        mc_plan_dev: *const c_void,
        perm_k_dev: *const c_void,
        sign_mask_dev: *const c_void,
        sign_seed_u64: u64,
        transform_kind: u32,
        needs_nat: bool,
        needs_h64: bool,
        nat_views: u8,
        h64_views: u8,
        needs_x_h64_f32: bool,
        x_dev: *const c_void,
        x_is_caller_device: bool,
        bias_dev: *const c_void,
        bias_dtype: u8,
        out_dev: *mut c_void,
        tensor_scale_secondary: f32,
        post_scale_f32: f32,
        m: u32,
        n: u32,
        k: u32,
        native_dtype: u8,
        act_d: u8,
        out_d: u8,
        call_flags: u32,
        fused_gemv_mode: Option<u8>,
        row_offset: u32,
        out_row_stride: u32,
        sibling_tag: u32,
        explicit_step_seq: Option<u64>,
        hip: &HipBackend,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let num_b64 = ((k as usize) + 63) / 64;
        let tile_u32_stride = if hip.is_rdna4() {
            RDNA4_ACT_TILE_STRIDE_WORDS
        } else {
            CDNA_ACT_TILE_STRIDE_WORDS
        };
        let act_tile_bytes = num_b64 * (n as usize) * tile_u32_stride * 4;
        let dtypes_packed = (act_d as u32) | ((out_d as u32) << 8) | ((bias_dtype as u32) << 16);
        let clean_sibling_tag = sibling_tag & LSI4_SIBLING_TAG_VALUE_MASK;
        let group_id = clean_sibling_tag >> 4;
        let slot_bit = 1u16 << ((clean_sibling_tag & 0xF) as u16);
        let allow_act_cache = group_id != 0 && x_is_caller_device;
        let raw_mc_flag = call_flags & MC_CALL_FLAG_RAW_MODE;
        let fam_flags = call_flags & MC_CALL_FAM_MASK;
        let base_flags = call_flags & 0xFFFFu32 & !MC_CALL_FAM_MASK;
        let is_strict = (base_flags & MC_CALL_COMPACT_MODE) == 0;
        let stagger_rne = (base_flags & LSI4_MC_CALL_TORCH_STAGE_RNE) != 0;
        let write_rowmajor_typed = (base_flags & MC_CALL_WRITE_ROWMAJOR_TYPED) != 0;
        let acc_mode = (base_flags & MC_CALL_ACCUMULATE) != 0;
        let has_inline_csr = (base_flags & MC_CALL_INLINE_CSR) != 0;
        let split_k = Self::choose_mc_split_k_for_arch(
            m,
            n,
            k,
            native_dtype,
            is_strict,
            write_rowmajor_typed,
            hip.is_rdna4(),
        );
        let multi_fam_part = raw_mc_flag == 0
            && (fam_flags == 0 || fam_flags.count_ones() > 1)
            && write_rowmajor_typed
            && !acc_mode;

        let nat_views = if needs_nat {
            if nat_views == 0 {
                ACT_VIEW_BOTH
            } else {
                nat_views
            }
        } else {
            ACT_VIEW_NONE
        };
        let h64_views = if needs_h64 {
            if h64_views == 0 {
                ACT_VIEW_BOTH
            } else {
                h64_views
            }
        } else {
            ACT_VIEW_NONE
        };

        let promote_bfp24 = if is_strict || out_d == LSI4_DTYPE_F32 {
            ACT_QUANT_BFP24_PROMOTE_BITS
        } else {
            0u32
        };
        let nat_tkind = (transform_kind & ACT_QUANT_K16_ANCHOR_BIT) | promote_bfp24;
        let h64_tkind = transform_kind & 0xFFu32;
        let allow_bf16_strict_fast =
            !has_inline_csr || ((m as usize).div_ceil(16) * num_b64 > 128);
        if write_rowmajor_typed && !acc_mode {
            if let Some(fg_mode) = Self::can_dispatch_rdna4_fused_gemv(
                hip,
                fused_gemv_mode,
                is_strict,
                allow_bf16_strict_fast,
                stagger_rne,
                perm_k_dev,
                needs_h64,
                act_d,
                out_d,
                bias_dtype,
                n,
                k,
            ) {
                hip.with_stream_workspace(hip_stream, |ws| -> Result<(), String> {
                    if !allow_act_cache {
                        match explicit_step_seq {
                            Some(seq) => {
                                let s = seq.max(1);
                                if s > ws.next_step_seq {
                                    ws.next_step_seq = s;
                                }
                                ws.act_cache = ActCacheState {
                                    step_seq: s,
                                    ..Default::default()
                                };
                            }
                            None => {
                                ws.invalidate_act_cache();
                            }
                        }
                    } else {
                        if let Some(seq) = explicit_step_seq {
                            let s = seq.max(1);
                            if ws.act_cache.step_seq != s {
                                ws.act_cache = ActCacheState::default();
                                ws.next_step_seq = s.wrapping_sub(1);
                            }
                        }
                        let (base_match, _) = ws.match_or_begin_act_cache(
                            group_id,
                            slot_bit,
                            x_dev as usize,
                            n,
                            k,
                            act_d as u32,
                            perm_k_dev as usize,
                            needs_nat,
                            ACT_QUANT_K16_ANCHOR_BIT,
                            nat_tkind,
                            sign_seed_u64,
                            sign_mask_dev as usize,
                            nat_tkind | h64_tkind,
                        );
                        if base_match && needs_nat {
                            hip.telemetry_act_cache_hits.fetch_add(1, Relaxed);
                        }
                    }
                    if matches!(fg_mode, 3..=8) && n > 4 {
                        let act_elem_w = dtype_byte_len(act_d, 1);
                        let out_elem_w = dtype_byte_len(out_d, 1);
                        let logical_out_stride = if (out_row_stride as usize)
                            >= (row_offset as usize) + (m as usize)
                        {
                            out_row_stride as usize
                        } else {
                            (row_offset as usize) + (m as usize)
                        };
                        let mut t_off = 0u32;
                        while t_off < n {
                            let chunk_n = (n - t_off).min(4);
                            let x_sub = unsafe {
                                x_dev.byte_add((t_off as usize) * (k as usize) * act_elem_w)
                            };
                            let out_sub = unsafe {
                                out_dev.byte_add((t_off as usize) * logical_out_stride * out_elem_w)
                            };
                            hip.launch_rdna4_fused_gemv_strided(
                                fg_mode,
                                planes_dev,
                                mc_plan_dev,
                                x_sub,
                                bias_dev,
                                out_sub,
                                tensor_scale_secondary,
                                post_scale_f32,
                                m,
                                chunk_n,
                                k,
                                dtypes_packed,
                                base_flags,
                                row_offset,
                                out_row_stride,
                                std::ptr::null_mut(),
                                hip_stream,
                            )?;
                            t_off += chunk_n;
                        }
                        Ok(())
                    } else if stagger_rne && fg_mode == 7 && n == 1 {
                        let num_wg128 = m.div_ceil(128);
                        let m_pad128 = num_wg128 * 128 - m;
                        let m_launch = num_wg128 * 16;
                        let launch_flags = base_flags | (m_pad128 << MC_CALL_SPLITK_SHIFT);
                        hip.launch_rdna4_fused_gemv_strided(
                            fg_mode,
                            planes_dev,
                            mc_plan_dev,
                            x_dev,
                            bias_dev,
                            out_dev,
                            tensor_scale_secondary,
                            post_scale_f32,
                            m_launch,
                            n,
                            k,
                            dtypes_packed,
                            launch_flags,
                            row_offset,
                            out_row_stride,
                            std::ptr::null_mut(),
                            hip_stream,
                        )
                    } else {
                        // Keep grid_z == 1 (null dyadic_sk_ws_ptr) so BF16/FP16 small-M layers
                        // never run f32 Split-K double-rounding (splitk_gridz_reduce_f32 -> BF16/FP16 RNE, Core Rule 14).
                        let dyadic_sk_ws_ptr = std::ptr::null_mut();
                        hip.launch_rdna4_fused_gemv_strided(
                            fg_mode,
                            planes_dev,
                            mc_plan_dev,
                            x_dev,
                            bias_dev,
                            out_dev,
                            tensor_scale_secondary,
                            post_scale_f32,
                            m,
                            n,
                            k,
                            dtypes_packed,
                            base_flags,
                            row_offset,
                            out_row_stride,
                            dyadic_sk_ws_ptr,
                            hip_stream,
                        )
                    }
                })?;
                return Ok(());
            }

            if let Some(fast_dtype_idx) = Self::can_dispatch_rdna4_dyadic_fast_mc(
                hip,
                fused_gemv_mode,
                fam_flags,
                raw_mc_flag,
                is_strict,
                allow_bf16_strict_fast,
                stagger_rne,
                perm_k_dev,
                needs_h64,
                needs_x_h64_f32,
                act_d,
                out_d,
                bias_dtype,
                n,
                k,
            ) {
                hip.with_stream_workspace(hip_stream, |ws| -> Result<(), String> {
                    if !allow_act_cache {
                        match explicit_step_seq {
                            Some(seq) => {
                                let s = seq.max(1);
                                if s > ws.next_step_seq {
                                    ws.next_step_seq = s;
                                }
                                ws.act_cache = ActCacheState {
                                    step_seq: s,
                                    ..Default::default()
                                };
                            }
                            None => {
                                ws.invalidate_act_cache();
                            }
                        }
                    } else {
                        if let Some(seq) = explicit_step_seq {
                            let s = seq.max(1);
                            if ws.act_cache.step_seq != s {
                                ws.act_cache = ActCacheState::default();
                                ws.next_step_seq = s.wrapping_sub(1);
                            }
                        }
                        let (base_match, _) = ws.match_or_begin_act_cache(
                            group_id,
                            slot_bit,
                            x_dev as usize,
                            n,
                            k,
                            act_d as u32,
                            perm_k_dev as usize,
                            needs_nat,
                            ACT_QUANT_K16_ANCHOR_BIT,
                            nat_tkind,
                            sign_seed_u64,
                            sign_mask_dev as usize,
                            nat_tkind | h64_tkind,
                        );
                        if base_match && needs_nat {
                            hip.telemetry_act_cache_hits.fetch_add(1, Relaxed);
                        }
                    }
                    let dyadic_fast_sk = if stagger_rne
                        || (TEST_MC_SPLIT_K_OVERRIDE.with(|c| c.get()).is_none() && m >= 512)
                    {
                        1
                    } else {
                        split_k
                    };
                    if dyadic_fast_sk > 1 {
                        let c_part_bytes =
                            ((dyadic_fast_sk as usize) * (n as usize) * (m as usize) * 16).max(64);
                        let c_part_ptr = ws.ensure_c_acc(hip, hip_stream, c_part_bytes)?;
                        let sk_packed = hip.launch_rdna4_dyadic_fast_mc_strided(
                            fast_dtype_idx,
                            planes_dev,
                            mc_plan_dev,
                            x_dev,
                            std::ptr::null(),
                            c_part_ptr,
                            tensor_scale_secondary,
                            post_scale_f32,
                            m,
                            n,
                            k,
                            dtypes_packed,
                            base_flags | (dyadic_fast_sk << MC_CALL_SPLITK_SHIFT),
                            0,
                            0,
                            hip_stream,
                        )?;
                        hip.launch_splitk_reduce_sticky_epilogue(
                            c_part_ptr as *const c_void,
                            mc_plan_dev,
                            x_dev,
                            std::ptr::null(),
                            bias_dev,
                            out_dev,
                            tensor_scale_secondary,
                            post_scale_f32,
                            m,
                            n,
                            k,
                            sk_packed,
                            dtypes_packed,
                            base_flags,
                            row_offset,
                            out_row_stride,
                            hip_stream,
                        )
                    } else {
                        hip.launch_rdna4_dyadic_fast_mc_strided(
                            fast_dtype_idx,
                            planes_dev,
                            mc_plan_dev,
                            x_dev,
                            bias_dev,
                            out_dev,
                            tensor_scale_secondary,
                            post_scale_f32,
                            m,
                            n,
                            k,
                            dtypes_packed,
                            base_flags,
                            row_offset,
                            out_row_stride,
                            hip_stream,
                        )
                        .map(|_| ())
                    }
                })?;
                return Ok(());
            }
        }
        let mut eff_nat_views = nat_views;
        let mut eff_nat_tkind = nat_tkind;
        let mut eff_h64_views = h64_views;
        let mut eff_needs_xh64 = needs_x_h64_f32;
        let mut eff_h64_tkind = h64_tkind;
        let mut eff_sign_seed = sign_seed_u64;
        let mut _eff_sm_keep: Option<Arc<HipBuffer<u32>>> = None;
        let mut eff_sm_dev = sign_mask_dev;

        if allow_act_cache {
            let slots_opt = self
                .sibling_group_reqs
                .lock()
                .unwrap()
                .get(&(group_id, k))
                .cloned();
            if let Some(slots) = slots_opt {
                let mut u_nat_views: u8 = 0;
                let mut nat_k16: Option<u32> = None;
                let mut nat_ok = true;

                let mut u_h64_views: u8 = 0;
                let mut u_xh64 = false;
                let mut h64_tk: Option<u32> = None;
                let mut h64_seed = 0u64;
                let mut h64_sm: Option<Arc<HipBuffer<u32>>> = None;
                let mut h64_ok = true;

                for slot in slots.iter().flatten() {
                    if slot.nat_views != 0 && nat_ok {
                        match nat_k16 {
                            None => {
                                nat_k16 = Some(slot.k16_bit);
                                u_nat_views |= slot.nat_views;
                            }
                            Some(prev) if prev == slot.k16_bit => {
                                u_nat_views |= slot.nat_views;
                            }
                            Some(_) => {
                                nat_ok = false;
                            }
                        }
                    }
                    if slot.h64_views != 0 && h64_ok {
                        let sm_p = slot
                            .sign_mask_buf
                            .as_ref()
                            .map(|b| b.as_raw_ptr() as usize)
                            .unwrap_or(0);
                        match h64_tk {
                            None => {
                                h64_tk = Some(slot.h64_tkind);
                                h64_seed = slot.sign_seed_u64;
                                h64_sm = slot.sign_mask_buf.clone();
                                u_h64_views |= slot.h64_views;
                                u_xh64 |= slot.needs_x_h64_f32;
                            }
                            Some(prev_tk) => {
                                let prev_sm = h64_sm
                                    .as_ref()
                                    .map(|b| b.as_raw_ptr() as usize)
                                    .unwrap_or(0);
                                if prev_tk == slot.h64_tkind
                                    && h64_seed == slot.sign_seed_u64
                                    && prev_sm == sm_p
                                {
                                    u_h64_views |= slot.h64_views;
                                    u_xh64 |= slot.needs_x_h64_f32;
                                } else {
                                    h64_ok = false;
                                }
                            }
                        }
                    }
                }

                if nat_ok && u_nat_views != 0 && (!needs_nat || nat_k16 == Some(nat_tkind)) {
                    eff_nat_views |= u_nat_views;
                    if let Some(rk16) = nat_k16 {
                        eff_nat_tkind = rk16;
                    }
                }
                if h64_ok && u_h64_views != 0 {
                    let sm_self = sign_mask_dev as usize;
                    let sm_req = h64_sm
                        .as_ref()
                        .map(|b| b.as_raw_ptr() as usize)
                        .unwrap_or(0);
                    let h64_agrees = !needs_h64
                        || (h64_tk == Some(h64_tkind)
                            && h64_seed == sign_seed_u64
                            && sm_req == sm_self);
                    if h64_agrees {
                        eff_h64_views |= u_h64_views;
                        eff_needs_xh64 |= u_xh64;
                        if let Some(rtk) = h64_tk {
                            eff_h64_tkind = rtk;
                        }
                        eff_sign_seed = h64_seed;
                        _eff_sm_keep = h64_sm;
                        eff_sm_dev = _eff_sm_keep
                            .as_ref()
                            .map(|b| b.as_raw_ptr() as *const c_void)
                            .unwrap_or(std::ptr::null());
                    }
                }
            }
        }

        hip.with_stream_workspace(hip_stream, |ws| -> Result<(), String> {
            let (act_nat_ptr, act_h64_ptr, x_h64_f32_ptr) = if !allow_act_cache {
                match explicit_step_seq {
                    Some(seq) => {
                        let s = seq.max(1);
                        if s > ws.next_step_seq {
                            ws.next_step_seq = s;
                        }
                        ws.act_cache = ActCacheState {
                            step_seq: s,
                            ..Default::default()
                        };
                    }
                    None => {
                        ws.invalidate_act_cache();
                    }
                }
                let act_nat_ptr = if needs_nat || (!needs_h64 && n > 16) {
                    ws.ensure_act_nat(hip, hip_stream, act_tile_bytes)?
                } else {
                    std::ptr::null_mut()
                };
                let act_h64_ptr = if needs_h64 {
                    ws.ensure_act_h64(hip, hip_stream, act_tile_bytes)?
                } else {
                    std::ptr::null_mut()
                };
                let x_h64_f32_ptr = if needs_x_h64_f32 {
                    ws.ensure_x_h64_f32(hip, hip_stream, num_b64 * 64 * (n as usize) * 4)?
                } else {
                    std::ptr::null_mut()
                };
                if needs_nat || needs_h64 {
                    let tk_enc = encode_act_quant_transform_kind(
                        eff_nat_tkind,
                        if needs_h64 { h64_tkind } else { 0 },
                        nat_views,
                        h64_views,
                    );
                    hip.launch_h64_quant_act_tiles(
                        x_dev,
                        perm_k_dev,
                        if needs_h64 {
                            sign_mask_dev
                        } else {
                            std::ptr::null()
                        },
                        if needs_h64 { sign_seed_u64 } else { 0 },
                        if needs_nat {
                            act_nat_ptr
                        } else {
                            std::ptr::null_mut()
                        },
                        if needs_h64 {
                            act_h64_ptr
                        } else {
                            std::ptr::null_mut()
                        },
                        if needs_x_h64_f32 {
                            x_h64_f32_ptr
                        } else {
                            std::ptr::null_mut()
                        },
                        1.0,
                        n,
                        k,
                        act_d as u32,
                        tk_enc,
                        hip_stream,
                    )?;
                }
                (act_nat_ptr, act_h64_ptr, x_h64_f32_ptr)
            } else {
                if let Some(seq) = explicit_step_seq {
                    let s = seq.max(1);
                    if ws.act_cache.step_seq != s {
                        ws.act_cache = ActCacheState::default();
                        ws.next_step_seq = s.wrapping_sub(1);
                    }
                }
                ws.match_or_begin_act_cache(
                    group_id,
                    slot_bit,
                    x_dev as usize,
                    n,
                    k,
                    act_d as u32,
                    perm_k_dev as usize,
                    needs_nat,
                    ACT_QUANT_K16_ANCHOR_BIT,
                    nat_tkind,
                    eff_sign_seed,
                    eff_sm_dev as usize,
                    eff_nat_tkind | eff_h64_tkind,
                );

                let nat_hit = ws.act_cache.has_nat
                    && (ws.act_cache.nat_views & nat_views) == nat_views
                    && (ws.act_cache.transform_kind & ACT_QUANT_K16_ANCHOR_BIT) == nat_tkind;
                if needs_nat && nat_hit {
                    hip.telemetry_act_cache_hits.fetch_add(1, Relaxed);
                }
                let miss_nat = if needs_nat {
                    !nat_hit
                } else {
                    !ws.act_cache.has_nat && eff_nat_views != 0
                };

                let h64_hit = ws.act_cache.has_h64
                    && (ws.act_cache.h64_views & h64_views) == h64_views
                    && ws.act_cache.sign_seed_u64 == eff_sign_seed
                    && ws.act_cache.sign_mask_ptr == (eff_sm_dev as usize)
                    && (ws.act_cache.transform_kind & 0xFFu32) == eff_h64_tkind
                    && (!needs_x_h64_f32 || ws.act_cache.has_x_h64_f32);
                if needs_h64 && h64_hit {
                    hip.telemetry_act_cache_hits.fetch_add(1, Relaxed);
                }
                let miss_h64 = if needs_h64 {
                    !h64_hit
                } else {
                    !ws.act_cache.has_h64 && eff_h64_views != 0
                };

                let act_nat_ptr = if needs_nat || miss_nat || (!needs_h64 && n > 16) {
                    ws.ensure_act_nat(hip, hip_stream, act_tile_bytes)?
                } else {
                    std::ptr::null_mut()
                };
                let act_h64_ptr = if needs_h64 || miss_h64 {
                    ws.ensure_act_h64(hip, hip_stream, act_tile_bytes)?
                } else {
                    std::ptr::null_mut()
                };
                let launch_xh64 = miss_h64 && eff_needs_xh64;
                let x_h64_f32_ptr = if needs_x_h64_f32 || launch_xh64 {
                    ws.ensure_x_h64_f32(hip, hip_stream, num_b64 * 64 * (n as usize) * 4)?
                } else {
                    std::ptr::null_mut()
                };

                if miss_nat || miss_h64 {
                    let launch_nat_views = if miss_nat {
                        eff_nat_views | nat_views
                    } else {
                        ACT_VIEW_NONE
                    };
                    let launch_h64_views = if miss_h64 {
                        eff_h64_views | h64_views
                    } else {
                        ACT_VIEW_NONE
                    };
                    let tk_enc = encode_act_quant_transform_kind(
                        if miss_nat {
                            eff_nat_tkind
                        } else {
                            ws.act_cache.transform_kind & ACT_QUANT_K16_ANCHOR_BIT
                        },
                        if miss_h64 { eff_h64_tkind } else { 0 },
                        launch_nat_views,
                        launch_h64_views,
                    );
                    hip.launch_h64_quant_act_tiles(
                        x_dev,
                        perm_k_dev,
                        if miss_h64 {
                            eff_sm_dev
                        } else {
                            std::ptr::null()
                        },
                        if miss_h64 { eff_sign_seed } else { 0 },
                        if miss_nat {
                            act_nat_ptr
                        } else {
                            std::ptr::null_mut()
                        },
                        if miss_h64 {
                            act_h64_ptr
                        } else {
                            std::ptr::null_mut()
                        },
                        if launch_xh64 {
                            x_h64_f32_ptr
                        } else {
                            std::ptr::null_mut()
                        },
                        1.0,
                        n,
                        k,
                        act_d as u32,
                        tk_enc,
                        hip_stream,
                    )?;
                    if miss_nat {
                        ws.act_cache.has_nat = true;
                        ws.act_cache.nat_views = launch_nat_views;
                        ws.act_cache.transform_kind = (ws.act_cache.transform_kind
                            & !ACT_QUANT_K16_ANCHOR_BIT)
                            | eff_nat_tkind;
                    }
                    if miss_h64 {
                        ws.act_cache.sign_seed_u64 = eff_sign_seed;
                        ws.act_cache.sign_mask_ptr = eff_sm_dev as usize;
                        ws.act_cache.transform_kind = (ws.act_cache.transform_kind
                            & ACT_QUANT_K16_ANCHOR_BIT)
                            | eff_h64_tkind;
                        ws.act_cache.has_h64 = true;
                        ws.act_cache.h64_views = launch_h64_views;
                        ws.act_cache.has_x_h64_f32 |= launch_xh64;
                    }
                }
                (act_nat_ptr, act_h64_ptr, x_h64_f32_ptr)
            };

            let gemm_act_nat = if needs_nat || (!needs_h64 && n > 16) {
                act_nat_ptr as *const c_void
            } else {
                std::ptr::null()
            };
            let gemm_act_h64 = if needs_h64 {
                act_h64_ptr as *const c_void
            } else {
                std::ptr::null()
            };
            let gemm_x_h64_f32 = if needs_x_h64_f32 {
                x_h64_f32_ptr as *const c_void
            } else {
                std::ptr::null()
            };

            let use_u128 = native_dtype == LSI4_DTYPE_F32
                || (fam_flags & (MC_CALL_FAM_DIRECT_FP32 | MC_CALL_FAM_DYADIC_FP32)) != 0
                || (raw_mc_flag == 0 && fam_flags == 0)
                || (hip.is_rdna4()
                    && (raw_mc_flag != 0
                        || (fam_flags & (MC_CALL_FAM_SUB64_COMP | MC_CALL_FAM_SUB64_CSP)) != 0));
            if split_k > 1 || multi_fam_part || (!hip.is_rdna4() && has_inline_csr) {
                let num_fams_est = if raw_mc_flag != 0 {
                    1usize
                } else if fam_flags != 0 {
                    fam_flags.count_ones() as usize
                } else {
                    6usize
                };
                let slot_bytes = if use_u128 { 32usize } else { 16usize };
                let c_part_bytes = (num_fams_est
                    * (split_k as usize)
                    * (n as usize)
                    * (m as usize)
                    * slot_bytes)
                    .max(64);
                let c_part_ptr = ws.ensure_c_acc(hip, hip_stream, c_part_bytes)?;
                let part_bit = if split_k == 1 {
                    MC_CALL_WRITE_SPLITK_PART
                } else {
                    0u32
                };
                let u128_bit = if use_u128 { MC_CALL_SPLITK_U128 } else { 0u32 };
                let sk_packed = hip.launch_v3_matrix_core_gemm_strided(
                    planes_dev,
                    mc_plan_dev,
                    gemm_act_nat,
                    gemm_act_h64,
                    x_dev,
                    gemm_x_h64_f32,
                    std::ptr::null(),
                    c_part_ptr,
                    tensor_scale_secondary,
                    post_scale_f32,
                    m,
                    n,
                    k,
                    dtypes_packed,
                    base_flags
                        | part_bit
                        | u128_bit
                        | (split_k << MC_CALL_SPLITK_SHIFT)
                        | fam_flags
                        | raw_mc_flag,
                    0,
                    0,
                    hip_stream,
                )?;
                hip.launch_splitk_reduce_sticky_epilogue(
                    c_part_ptr as *const c_void,
                    mc_plan_dev,
                    x_dev,
                    gemm_x_h64_f32,
                    bias_dev,
                    out_dev,
                    tensor_scale_secondary,
                    post_scale_f32,
                    m,
                    n,
                    k,
                    sk_packed,
                    dtypes_packed,
                    base_flags | u128_bit,
                    row_offset,
                    out_row_stride,
                    hip_stream,
                )
            } else {
                hip.launch_v3_matrix_core_gemm_strided(
                    planes_dev,
                    mc_plan_dev,
                    gemm_act_nat,
                    gemm_act_h64,
                    x_dev,
                    gemm_x_h64_f32,
                    bias_dev,
                    out_dev,
                    tensor_scale_secondary,
                    post_scale_f32,
                    m,
                    n,
                    k,
                    dtypes_packed,
                    base_flags | fam_flags | raw_mc_flag,
                    row_offset,
                    out_row_stride,
                    hip_stream,
                )
                .map(|_| ())
            }
        })
    }

    /// Execute pre-sliced multi-chunk Matrix-Core row sub-plans inside an already-locked `HipStreamExecWorkspace`,
    /// writing each chunk directly into its strided output slice `(base_row_off + row_off, out_row_stride)`.
    ///
    /// Used by: `Self::try_exec_matrix_core_hip` and `Self::exec_linear_plan_with_mem`.
    /// Calls: `Self::choose_mc_split_k_for_arch`, `HipStreamExecWorkspace::ensure_c_acc`,
    /// `HipBackend::launch_v3_matrix_core_gemm_strided`, and `HipBackend::launch_splitk_reduce_sticky_epilogue`.
    #[allow(clippy::too_many_arguments)]
    fn exec_rdna4_mc_chunks_strided_in_ws(
        &self,
        ws: &mut HipStreamExecWorkspace,
        chunk_items: &[(usize, usize, *const c_void, Option<HipBuffer<u8>>, Arc<V3HipPlan>)],
        x_dev: *const c_void,
        act_nat_ptr: *mut c_void,
        act_h64_ptr: *mut c_void,
        x_h64_f32_ptr: *mut c_void,
        b_dev: *const c_void,
        b_dtype: u8,
        y_dev: *mut c_void,
        tensor_scale_secondary: f32,
        post_scale_f32: f32,
        m_total: usize,
        n: usize,
        k: usize,
        native_dtype: u8,
        act_d: u8,
        out_d: u8,
        output_referred_bit: u32,
        base_row_off: u32,
        out_row_stride: u32,
        hip: &HipBackend,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let is_strict = (output_referred_bit & MC_CALL_COMPACT_MODE) == 0;
        let eff_stride = if out_row_stride >= base_row_off + (m_total as u32) {
            out_row_stride
        } else {
            base_row_off + (m_total as u32)
        };
        for &(row_off, cm, p_dev, _, ref cplan) in chunk_items {
            let chunk_roff = base_row_off + (row_off as u32);
            let (chunk_bias, chunk_b_dt) = if !b_dev.is_null() && b_dtype != 0 {
                (
                    unsafe { b_dev.byte_add(row_off * dtype_byte_len(b_dtype, 1)) },
                    b_dtype,
                )
            } else if let Some(ref eb) = cplan.emb_bias_buf {
                (eb.as_raw_ptr() as *const c_void, cplan.emb_bias_dtype)
            } else {
                (std::ptr::null(), 0u8)
            };
            let dtypes_packed =
                (act_d as u32) | ((out_d as u32) << 8) | ((chunk_b_dt as u32) << 16);
            let fam_flags = cplan.mc_fam_flags & MC_CALL_FAM_MASK;
            let has_csr = cplan.csr_ro_buf.is_some() || cplan._h64_csr_ro_buf.is_some();
            let csr_bit = if has_csr { MC_CALL_INLINE_CSR } else { 0u32 };
            let base_flags = MC_CALL_WRITE_ROWMAJOR_TYPED
                | csr_bit
                | (output_referred_bit & (MC_CALL_COMPACT_MODE | LSI4_MC_CALL_TORCH_STAGE_RNE));
            let stagger_rne = (base_flags & LSI4_MC_CALL_TORCH_STAGE_RNE) != 0;
            let allow_bf16_strict_fast = !has_csr || (cm.div_ceil(16) * k.div_ceil(64) > 128);
            if let Some(fg_mode) = Self::can_dispatch_rdna4_fused_gemv(
                hip,
                cplan.fused_gemv_mode,
                is_strict,
                allow_bf16_strict_fast,
                stagger_rne,
                std::ptr::null(),
                cplan.needs_h64,
                act_d,
                out_d,
                chunk_b_dt,
                n as u32,
                k as u32,
            ) {
                let mc_plan_dev = cplan.mc_plan_buf.as_ref().unwrap().as_raw_ptr() as *const c_void;
                if matches!(fg_mode, 3..=8) && n > 4 {
                    let act_elem_w = dtype_byte_len(act_d, 1);
                    let out_elem_w = dtype_byte_len(out_d, 1);
                    let mut t_off = 0usize;
                    while t_off < n {
                        let chunk_n = (n - t_off).min(4);
                        let x_sub = unsafe { x_dev.byte_add(t_off * k * act_elem_w) };
                        let y_sub =
                            unsafe { y_dev.byte_add(t_off * (eff_stride as usize) * out_elem_w) };
                        hip.launch_rdna4_fused_gemv_strided(
                            fg_mode,
                            p_dev,
                            mc_plan_dev,
                            x_sub,
                            chunk_bias,
                            y_sub,
                            tensor_scale_secondary,
                            post_scale_f32,
                            cm as u32,
                            chunk_n as u32,
                            k as u32,
                            dtypes_packed,
                            base_flags,
                            chunk_roff,
                            eff_stride,
                            std::ptr::null_mut(),
                            hip_stream,
                        )?;
                        t_off += chunk_n;
                    }
                } else if stagger_rne && fg_mode == 7 && n == 1 {
                    let cm_u32 = cm as u32;
                    let num_wg128 = cm_u32.div_ceil(128);
                    let m_pad128 = num_wg128 * 128 - cm_u32;
                    let m_launch = num_wg128 * 16;
                    let launch_flags = base_flags | (m_pad128 << MC_CALL_SPLITK_SHIFT);
                    hip.launch_rdna4_fused_gemv_strided(
                        fg_mode,
                        p_dev,
                        mc_plan_dev,
                        x_dev,
                        chunk_bias,
                        y_dev,
                        tensor_scale_secondary,
                        post_scale_f32,
                        m_launch,
                        n as u32,
                        k as u32,
                        dtypes_packed,
                        launch_flags,
                        chunk_roff,
                        eff_stride,
                        std::ptr::null_mut(),
                        hip_stream,
                    )?;
                } else {
                    // Keep grid_z == 1 (null dyadic_sk_ws_ptr) so BF16/FP16 small-M chunks
                    // never run f32 Split-K double-rounding (splitk_gridz_reduce_f32 -> BF16/FP16 RNE, Core Rule 14).
                    let dyadic_sk_ws_ptr = std::ptr::null_mut();
                    hip.launch_rdna4_fused_gemv_strided(
                        fg_mode,
                        p_dev,
                        mc_plan_dev,
                        x_dev,
                        chunk_bias,
                        y_dev,
                        tensor_scale_secondary,
                        post_scale_f32,
                        cm as u32,
                        n as u32,
                        k as u32,
                        dtypes_packed,
                        base_flags,
                        chunk_roff,
                        eff_stride,
                        dyadic_sk_ws_ptr,
                        hip_stream,
                    )?;
                }
                continue;
            }
            let split_k = Self::choose_mc_split_k_for_arch(
                cm as u32,
                n as u32,
                k as u32,
                native_dtype,
                is_strict,
                true,
                hip.is_rdna4(),
            );
            if let Some(fast_dtype_idx) = Self::can_dispatch_rdna4_dyadic_fast_mc(
                hip,
                cplan.fused_gemv_mode,
                fam_flags,
                0,
                is_strict,
                allow_bf16_strict_fast,
                stagger_rne,
                std::ptr::null(),
                cplan.needs_h64,
                cplan.needs_x_h64_f32,
                act_d,
                out_d,
                chunk_b_dt,
                n as u32,
                k as u32,
            ) {
                let mc_plan_dev = cplan.mc_plan_buf.as_ref().unwrap().as_raw_ptr() as *const c_void;
                let dyadic_fast_sk = if stagger_rne
                    || (TEST_MC_SPLIT_K_OVERRIDE.with(|c| c.get()).is_none() && cm >= 512)
                {
                    1
                } else {
                    split_k
                };
                if dyadic_fast_sk > 1 {
                    let c_part_bytes = ((dyadic_fast_sk as usize) * n * cm * 16).max(64);
                    let c_part_ptr = ws.ensure_c_acc(hip, hip_stream, c_part_bytes)?;
                    let sk_packed = hip.launch_rdna4_dyadic_fast_mc_strided(
                        fast_dtype_idx,
                        p_dev,
                        mc_plan_dev,
                        x_dev,
                        std::ptr::null(),
                        c_part_ptr,
                        tensor_scale_secondary,
                        post_scale_f32,
                        cm as u32,
                        n as u32,
                        k as u32,
                        dtypes_packed,
                        base_flags | (dyadic_fast_sk << MC_CALL_SPLITK_SHIFT),
                        0,
                        0,
                        hip_stream,
                    )?;
                    hip.launch_splitk_reduce_sticky_epilogue(
                        c_part_ptr as *const c_void,
                        mc_plan_dev,
                        x_dev,
                        std::ptr::null(),
                        chunk_bias,
                        y_dev,
                        tensor_scale_secondary,
                        post_scale_f32,
                        cm as u32,
                        n as u32,
                        k as u32,
                        sk_packed,
                        dtypes_packed,
                        base_flags,
                        chunk_roff,
                        eff_stride,
                        hip_stream,
                    )?;
                } else {
                    hip.launch_rdna4_dyadic_fast_mc_strided(
                        fast_dtype_idx,
                        p_dev,
                        mc_plan_dev,
                        x_dev,
                        chunk_bias,
                        y_dev,
                        tensor_scale_secondary,
                        post_scale_f32,
                        cm as u32,
                        n as u32,
                        k as u32,
                        dtypes_packed,
                        base_flags,
                        chunk_roff,
                        eff_stride,
                        hip_stream,
                    )?;
                }
                continue;
            }
            let multi_fam = fam_flags == 0 || fam_flags.count_ones() > 1;
            let use_u128 = native_dtype == LSI4_DTYPE_F32
                || (fam_flags & (MC_CALL_FAM_DIRECT_FP32 | MC_CALL_FAM_DYADIC_FP32)) != 0
                || fam_flags == 0
                || (hip.is_rdna4()
                    && (fam_flags & (MC_CALL_FAM_SUB64_COMP | MC_CALL_FAM_SUB64_CSP)) != 0);
            let gemm_act_nat = if cplan.needs_nat || (!cplan.needs_h64 && n > 16) {
                act_nat_ptr as *const c_void
            } else {
                std::ptr::null()
            };
            let gemm_act_h64 = if cplan.needs_h64 {
                act_h64_ptr as *const c_void
            } else {
                std::ptr::null()
            };
            let gemm_xh64 = if cplan.needs_x_h64_f32 {
                x_h64_f32_ptr as *const c_void
            } else {
                std::ptr::null()
            };
            let mc_plan_dev = cplan.mc_plan_buf.as_ref().unwrap().as_raw_ptr() as *const c_void;
            if split_k > 1 || multi_fam || (!hip.is_rdna4() && has_csr) {
                let num_fams_est = if fam_flags != 0 {
                    fam_flags.count_ones() as usize
                } else {
                    6usize
                };
                let slot_bytes = if use_u128 { 32usize } else { 16usize };
                let c_part_bytes =
                    (num_fams_est * (split_k as usize) * n * cm * slot_bytes).max(64);
                let c_part_ptr = ws.ensure_c_acc(hip, hip_stream, c_part_bytes)?;
                let part_bit = if split_k == 1 {
                    MC_CALL_WRITE_SPLITK_PART
                } else {
                    0u32
                };
                let u128_bit = if use_u128 { MC_CALL_SPLITK_U128 } else { 0u32 };
                let sk_packed = hip.launch_v3_matrix_core_gemm_strided(
                    p_dev,
                    mc_plan_dev,
                    gemm_act_nat,
                    gemm_act_h64,
                    x_dev,
                    gemm_xh64,
                    std::ptr::null(),
                    c_part_ptr,
                    tensor_scale_secondary,
                    post_scale_f32,
                    cm as u32,
                    n as u32,
                    k as u32,
                    dtypes_packed,
                    base_flags
                        | part_bit
                        | u128_bit
                        | (split_k << MC_CALL_SPLITK_SHIFT)
                        | fam_flags,
                    0,
                    0,
                    hip_stream,
                )?;
                hip.launch_splitk_reduce_sticky_epilogue(
                    c_part_ptr as *const c_void,
                    mc_plan_dev,
                    x_dev,
                    gemm_xh64,
                    chunk_bias,
                    y_dev,
                    tensor_scale_secondary,
                    post_scale_f32,
                    cm as u32,
                    n as u32,
                    k as u32,
                    sk_packed,
                    dtypes_packed,
                    base_flags | u128_bit,
                    chunk_roff,
                    eff_stride,
                    hip_stream,
                )?;
            } else {
                hip.launch_v3_matrix_core_gemm_strided(
                    p_dev,
                    mc_plan_dev,
                    gemm_act_nat,
                    gemm_act_h64,
                    x_dev,
                    gemm_xh64,
                    chunk_bias,
                    y_dev,
                    tensor_scale_secondary,
                    post_scale_f32,
                    cm as u32,
                    n as u32,
                    k as u32,
                    dtypes_packed,
                    base_flags | fam_flags,
                    chunk_roff,
                    eff_stride,
                    hip_stream,
                )?;
            }
        }
        Ok(())
    }

    /// Attempt zero-unpack 32-bit integer Matrix-Core execution on AMD HIP for raw quantized weights
    /// (`NVFP4`, `GPTQ`, `AWQ`, `INT8`, `FP8` with `K % 16 == 0`) or single/multi-chunk swizzled V3 payloads.
    ///
    /// Lifetime exactness: Stages non-resident host weights into persistent tagged `ColdStagingSlot`
    /// buffers (`0` `hipMalloc`/`hipFree` churn) and retains uniquely owned uncached `Arc<RawMcHipPlan>` /
    /// `Arc<V3HipPlan>` plans inside `hip_stream`'s `keepalive_ring` until stream completion.
    ///
    /// Used by: `Lsi4Runtime::exec_linear_desc_tagged_ex`.
    /// Calls: `Lsi4Runtime::try_get_or_build_raw_mc_hip_plan`, `Lsi4Runtime::try_get_or_build_v3_hip_plan`,
    /// `Lsi4Runtime::stage_cold_host_slice_on_hip`, `Lsi4Runtime::begin_non_sibling_step_seq_on_hip`,
    /// `Lsi4Runtime::exec_mc_single_on_hip`, `HipBackend::retain_uncached_arc_on_stream`,
    /// `slice_aux_for_row_chunk`, and `offset_ptr_loc`.
    #[allow(clippy::too_many_arguments)]
    fn try_exec_matrix_core_hip(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        planes_loc: PtrLocation,
        passthrough_unwrapped: Option<(*const c_void, usize, PtrLocation)>,
        aux: &ResolvedAux,
        x_ptr: *const c_void,
        x_byte_len: usize,
        x_loc: PtrLocation,
        y_ptr: *mut c_void,
        y_byte_len: usize,
        y_loc: PtrLocation,
        act_d: u8,
        out_d: u8,
        n: usize,
        sibling_tag: u32,
        expert_index: u32,
        explicit_step_seq: Option<u64>,
        strided_slice: Option<(u32, u32)>,
        hip: &HipBackend,
        hip_stream: *mut c_void,
    ) -> Result<bool, String> {
        let act_ok = matches!(
            act_d,
            LSI4_DTYPE_BF16
                | LSI4_DTYPE_F16
                | LSI4_DTYPE_F32
                | LSI4_DTYPE_I8
                | LSI4_DTYPE_F8_E4M3
                | LSI4_DTYPE_F8_E5M2
        );
        if !act_ok || !matches!(out_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32) {
            return Ok(false);
        }
        if strided_slice.is_some() && !matches!(y_loc, PtrLocation::HipDevice(_)) {
            return Ok(false);
        }
        let m_total = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        if m_total == 0 || k == 0 {
            return Ok(false);
        }
        let (strided_row_off, strided_total_rows) = strided_slice.unwrap_or((0, 0));
        let eff_compact_mode = !self.effective_is_strict(desc);
        let stage_rne_mc_bit: u32 = if hip.is_rdna4()
            && (sibling_tag & LSI4_SIBLING_TAG_TORCH_STAGE_RNE) != 0
        {
            LSI4_MC_CALL_TORCH_STAGE_RNE
        } else {
            0u32
        };
        let output_referred_bit: u32 =
            (if eff_compact_mode { MC_CALL_COMPACT_MODE } else { 0u32 }) | stage_rne_mc_bit;

        let canon_orig_u4 = if passthrough_unwrapped.is_none() {
            self.try_unpack_canon_sorted_u4_for_hip(
                desc, planes_ptr, planes_len, planes_loc, aux, hip, hip_stream,
            )?
        } else {
            None
        };
        let eff_raw = passthrough_unwrapped.or_else(|| {
            canon_orig_u4
                .as_ref()
                .map(|b| (b.as_ptr() as *const c_void, b.len(), PtrLocation::Host))
        });
        let eff_aux_storage;
        let eff_aux = if canon_orig_u4.is_some() {
            eff_aux_storage = {
                let mut a = aux.clone();
                a.gptq_k_major = false;
                a
            };
            &eff_aux_storage
        } else {
            aux
        };

        // Case 1: Raw passthrough quantized weights (`NVFP4`, `GPTQ`, `INT8`, `FP8`)
        if let Some((raw_ptr, raw_len, raw_loc)) = eff_raw {
            if k < 16 || (k % 16) != 0 {
                return Ok(false);
            }
            let rplan_opt = self.try_get_or_build_raw_mc_hip_plan(
                desc, raw_ptr, raw_len, raw_loc, eff_aux, hip, hip_stream,
            )?;
            if let Some(rplan) = rplan_opt {
            if rplan.resident_w_buf.is_none() && matches!(raw_loc, PtrLocation::Null) {
                return Ok(false);
            }
            let x_is_caller_dev = matches!(x_loc, PtrLocation::HipDevice(_));
            let mut owned_x: Option<HipBuffer<u8>> = None;
            let x_dev: *const c_void = match x_loc {
                PtrLocation::HipDevice(dp) => dp as *const c_void,
                PtrLocation::Host => {
                    let s = unsafe { std::slice::from_raw_parts(x_ptr as *const u8, x_byte_len) };
                    let b = hip.alloc_bytes(x_byte_len.max(4))?;
                    hip.upload_bytes_async(b.as_raw_ptr(), s, hip_stream)?;
                    let p = b.as_raw_ptr() as *const c_void;
                    owned_x = Some(b);
                    p
                }
                PtrLocation::Null => return Err("null x".to_string()),
            };
            let mut owned_b: Option<HipBuffer<u8>> = None;
            let (b_dev, b_dtype): (*const c_void, u8) = match aux.bias_loc {
                PtrLocation::HipDevice(dp) => (dp as *const c_void, aux.bias_dtype),
                PtrLocation::Host => {
                    let s = unsafe {
                        std::slice::from_raw_parts(aux.bias_ptr as *const u8, aux.bias_len_bytes)
                    };
                    let b = hip.alloc_bytes(aux.bias_len_bytes.max(4))?;
                    hip.upload_bytes_async(b.as_raw_ptr(), s, hip_stream)?;
                    let p = b.as_raw_ptr() as *const c_void;
                    owned_b = Some(b);
                    (p, aux.bias_dtype)
                }
                PtrLocation::Null => (std::ptr::null(), 0),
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

            let perm_k_dev = rplan
                .perm_k_buf
                .as_ref()
                .map(|b| b.as_raw_ptr() as *const c_void)
                .unwrap_or(std::ptr::null());
            let k16_bit = Self::choose_k16_anchor_bit(desc, eff_aux);
            let w_dev: *const c_void = if let Some(ref wb) = rplan.resident_w_buf {
                wb.as_raw_ptr() as *const c_void
            } else {
                match raw_loc {
                    PtrLocation::HipDevice(dp) => dp as *const c_void,
                    PtrLocation::Host => {
                        let s =
                            unsafe { std::slice::from_raw_parts(raw_ptr as *const u8, raw_len) };
                        let clean_tag = sibling_tag & LSI4_SIBLING_TAG_VALUE_MASK;
                        let group_id = clean_tag >> 4;
                        let slot_bit = 1u16 << ((clean_tag & 0xF) as u16);
                        let target_seq = explicit_step_seq.map(|v| v.max(1)).unwrap_or_else(|| {
                            hip.with_stream_workspace(hip_stream, |ws| {
                                ws.peek_step_seq_for_act_cache(
                                    group_id != 0 && x_is_caller_dev,
                                    group_id,
                                    slot_bit,
                                    x_dev as usize,
                                    n as u32,
                                    k as u32,
                                    act_d as u32,
                                    perm_k_dev as usize,
                                    true,
                                    ACT_QUANT_K16_ANCHOR_BIT,
                                    k16_bit & ACT_QUANT_K16_ANCHOR_BIT,
                                )
                                .1
                            })
                        });
                        self.stage_cold_host_slice_on_hip(
                            hip,
                            hip_stream,
                            desc,
                            s,
                            0,
                            expert_index,
                            target_seq,
                        )?
                    }
                    PtrLocation::Null => unreachable!(),
                }
            };
            let raw_flag = if rplan.is_raw_mode {
                MC_CALL_FLAG_RAW_MODE
            } else {
                0
            };
            self.exec_mc_single_strided_on_hip(
                w_dev,
                rplan.mc_plan_buf.as_raw_ptr() as *const c_void,
                perm_k_dev,
                std::ptr::null(),
                0,
                k16_bit,
                true,
                false,
                rplan.nat_views,
                ACT_VIEW_NONE,
                false,
                x_dev,
                x_is_caller_dev,
                b_dev,
                b_dtype,
                y_dev,
                eff_aux.tensor_scale_secondary,
                eff_aux.post_scale_f32,
                m_total as u32,
                n as u32,
                k as u32,
                desc.native_dtype,
                act_d,
                out_d,
                MC_CALL_WRITE_ROWMAJOR_TYPED | output_referred_bit | raw_flag | rplan.mc_fam_flags,
                rplan.fused_gemv_mode,
                strided_row_off,
                strided_total_rows,
                sibling_tag,
                explicit_step_seq,
                hip,
                hip_stream,
            )?;

            let any_temp = owned_x.is_some() || owned_b.is_some();
            if let Some(yb) = owned_y.as_ref() {
                let out_slice =
                    unsafe { std::slice::from_raw_parts_mut(y_ptr as *mut u8, y_byte_len) };
                hip.download_bytes_async(out_slice, yb.as_raw_ptr(), hip_stream)?;
                if !hip_stream.is_null() {
                    hip.stream_synchronize(hip_stream)?;
                } else {
                    hip.device_synchronize()?;
                }
            } else if any_temp {
                if !hip_stream.is_null() {
                    hip.stream_synchronize(hip_stream)?;
                } else {
                    hip.device_synchronize()?;
                }
            } else {
                hip.retain_uncached_arc_on_stream(hip_stream, rplan);
            }
            return Ok(true);
            } else if passthrough_unwrapped.is_some() {
                return Ok(false);
            }
        }

        // Case 2: Single-chunk or multi-chunk `SwizzledTilePlaneHeader` V3 payloads
        let is_multi_chunk = (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0;
        let mut raw_chunks: Vec<(
            usize,
            usize,
            TensorRuntimeDesc,
            *const c_void,
            usize,
            PtrLocation,
            Arc<V3HipPlan>,
        )> = Vec::new();
        if is_multi_chunk {
            let Ok(chunks) =
                self.parse_multi_chunk_dir_any_loc(planes_ptr, planes_len, planes_loc, hip, hip_stream)
            else {
                return Ok(false);
            };
            let mut row_cursor = 0usize;
            for (rel_off, blen, chunk_rows) in chunks {
                let is_last_chunk = row_cursor + chunk_rows == m_total;
                if chunk_rows == 0
                    || (!is_last_chunk && (chunk_rows < 16 || (chunk_rows % 16) != 0))
                    || row_cursor + chunk_rows > m_total
                    || rel_off + blen > planes_len
                {
                    return Ok(false);
                }
                let Some(sub_aux) = slice_aux_for_row_chunk(aux, row_cursor, chunk_rows, k) else {
                    return Ok(false);
                };
                let mut sub_desc = *desc;
                sub_desc.m_rows = chunk_rows as u32;
                sub_desc.flags &= !DESC_FLAG_IS_MULTI_CHUNK_PLANES;
                sub_desc.planes_byte_len = blen as u64;
                let (sub_ptr, sub_loc) = offset_ptr_loc(planes_ptr, planes_loc, rel_off);
                if matches!(sub_loc, PtrLocation::Null) {
                    return Ok(false);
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
                    return Ok(false);
                };
                if !plan.can_run_mc_gemm || plan.mc_plan_buf.is_none() {
                    return Ok(false);
                }
                raw_chunks.push((row_cursor, chunk_rows, sub_desc, sub_ptr, blen, sub_loc, plan));
                row_cursor += chunk_rows;
            }
            if row_cursor != m_total {
                return Ok(false);
            }
        } else {
            if matches!(planes_loc, PtrLocation::Null) {
                return Ok(false);
            }
            let Some(plan) = self.try_get_or_build_v3_hip_plan(
                desc, planes_ptr, planes_len, planes_loc, aux, hip, hip_stream,
            )?
            else {
                return Ok(false);
            };
            if !plan.can_run_mc_gemm || plan.mc_plan_buf.is_none() {
                return Ok(false);
            }
            raw_chunks.push((0, m_total, *desc, planes_ptr, planes_len, planes_loc, plan));
        }

        let x_is_caller_dev = matches!(x_loc, PtrLocation::HipDevice(_));
        let mut owned_x: Option<HipBuffer<u8>> = None;
        let x_dev: *const c_void = match x_loc {
            PtrLocation::HipDevice(dp) => dp as *const c_void,
            PtrLocation::Host => {
                let s = unsafe { std::slice::from_raw_parts(x_ptr as *const u8, x_byte_len) };
                let b = hip.alloc_bytes(x_byte_len.max(4))?;
                hip.upload_bytes_async(b.as_raw_ptr(), s, hip_stream)?;
                let p = b.as_raw_ptr() as *const c_void;
                owned_x = Some(b);
                p
            }
            PtrLocation::Null => return Err("null x".to_string()),
        };

        let mut owned_b: Option<HipBuffer<u8>> = None;
        let (b_dev, b_dtype): (*const c_void, u8) = match aux.bias_loc {
            PtrLocation::HipDevice(dp) => (dp as *const c_void, aux.bias_dtype),
            PtrLocation::Host => {
                let s = unsafe {
                    std::slice::from_raw_parts(aux.bias_ptr as *const u8, aux.bias_len_bytes)
                };
                let b = hip.alloc_bytes(aux.bias_len_bytes.max(4))?;
                hip.upload_bytes_async(b.as_raw_ptr(), s, hip_stream)?;
                let p = b.as_raw_ptr() as *const c_void;
                owned_b = Some(b);
                (p, aux.bias_dtype)
            }
            PtrLocation::Null => {
                if raw_chunks.len() == 1 {
                    if let Some(ref eb) = raw_chunks[0].6.emb_bias_buf {
                        (
                            eb.as_raw_ptr() as *const c_void,
                            raw_chunks[0].6.emb_bias_dtype,
                        )
                    } else {
                        (std::ptr::null(), 0)
                    }
                } else {
                    (std::ptr::null(), 0)
                }
            }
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

        let k16_bit = Self::choose_k16_anchor_bit(desc, aux);
        let tkind = (if desc.transform_kind != 0 {
            desc.transform_kind as u32
        } else {
            1u32
        }) | k16_bit;

        let use_cold_slots = raw_chunks.len() <= NUM_COLD_STAGING_SLOTS;
        let multi_step_seq = if raw_chunks.len() > 1 {
            Some(self.begin_non_sibling_step_seq_on_hip(hip, hip_stream, explicit_step_seq))
        } else {
            None
        };

        let mut chunk_items: Vec<(
            usize,
            usize,
            *const c_void,
            Option<HipBuffer<u8>>,
            Arc<V3HipPlan>,
        )> = Vec::with_capacity(raw_chunks.len());
        for (ci, (row_cursor, chunk_rows, sub_desc, sub_ptr, blen, sub_loc, plan)) in
            raw_chunks.into_iter().enumerate()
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
                        let s = unsafe { std::slice::from_raw_parts(sub_ptr as *const u8, blen) };
                        let target_seq = match multi_step_seq {
                            Some(seq) => seq,
                            None => explicit_step_seq.map(|v| v.max(1)).unwrap_or_else(|| {
                                let clean_tag = sibling_tag & LSI4_SIBLING_TAG_VALUE_MASK;
                                let group_id = clean_tag >> 4;
                                let slot_bit = 1u16 << ((clean_tag & 0xF) as u16);
                                hip.with_stream_workspace(hip_stream, |ws| {
                                    ws.peek_step_seq_for_act_cache(
                                        group_id != 0 && x_is_caller_dev,
                                        group_id,
                                        slot_bit,
                                        x_dev as usize,
                                        n as u32,
                                        k as u32,
                                        act_d as u32,
                                        0,
                                        plan.needs_nat,
                                        ACT_QUANT_K16_ANCHOR_BIT,
                                        tkind & ACT_QUANT_K16_ANCHOR_BIT,
                                    )
                                    .1
                                })
                            }),
                        };
                        let p = self.stage_cold_host_slice_on_hip(
                            hip,
                            hip_stream,
                            &sub_desc,
                            s,
                            ci as u64,
                            expert_index,
                            target_seq,
                        )?;
                        (p, None)
                    } else {
                        let s = unsafe { std::slice::from_raw_parts(sub_ptr as *const u8, blen) };
                        let b = hip.alloc_bytes(blen.max(4))?;
                        hip.upload_bytes_async(b.as_raw_ptr(), s, hip_stream)?;
                        let p = b.as_raw_ptr() as *const c_void;
                        (p, Some(b))
                    }
                }
                PtrLocation::Null => unreachable!(),
            };
            chunk_items.push((row_cursor, chunk_rows, dev_p, tmp_b, plan));
        }

        if chunk_items.len() == 1 {
            let (_, _, p_dev, _, ref plan) = chunk_items[0];
            let sm_dev = plan
                .sign_mask_buf
                .as_ref()
                .map(|b| b.as_raw_ptr() as *const c_void)
                .unwrap_or(std::ptr::null());
            let csr_bit = if plan.csr_ro_buf.is_some() || plan._h64_csr_ro_buf.is_some() {
                MC_CALL_INLINE_CSR
            } else {
                0u32
            };
            self.exec_mc_single_strided_on_hip(
                p_dev,
                plan.mc_plan_buf.as_ref().unwrap().as_raw_ptr() as *const c_void,
                std::ptr::null(),
                sm_dev,
                desc.sign_seed_u64,
                tkind,
                plan.needs_nat,
                plan.needs_h64,
                plan.nat_views,
                plan.h64_views,
                plan.needs_x_h64_f32,
                x_dev,
                x_is_caller_dev,
                b_dev,
                b_dtype,
                y_dev,
                aux.tensor_scale_secondary,
                aux.post_scale_f32,
                m_total as u32,
                n as u32,
                k as u32,
                desc.native_dtype,
                act_d,
                out_d,
                MC_CALL_WRITE_ROWMAJOR_TYPED | csr_bit | output_referred_bit | plan.mc_fam_flags,
                plan.fused_gemv_mode,
                strided_row_off,
                strided_total_rows,
                sibling_tag,
                explicit_step_seq,
                hip,
                hip_stream,
            )?;
        } else {
            let any_nat = chunk_items.iter().any(|c| c.4.needs_nat);
            let any_h64 = chunk_items.iter().any(|c| c.4.needs_h64);
            let any_xh64 = chunk_items.iter().any(|c| c.4.needs_x_h64_f32);
            let chunks_is_strict = (output_referred_bit & MC_CALL_COMPACT_MODE) == 0;
            let chunks_stagger_rne = (output_referred_bit & LSI4_MC_CALL_TORCH_STAGE_RNE) != 0;
            let all_chunks_fused = !any_h64
                && !any_xh64
                && chunk_items.iter().all(|c| {
                    let eff_b_dt = if !b_dev.is_null() && b_dtype != 0 {
                        b_dtype
                    } else {
                        c.4.emb_bias_dtype
                    };
                    let chunk_has_csr =
                        c.4.csr_ro_buf.is_some() || c.4._h64_csr_ro_buf.is_some();
                    let allow_bf16_strict_fast =
                        !chunk_has_csr || (c.1.div_ceil(16) * k.div_ceil(64) > 128);
                    Self::can_dispatch_rdna4_fused_gemv(
                        hip,
                        c.4.fused_gemv_mode,
                        chunks_is_strict,
                        allow_bf16_strict_fast,
                        chunks_stagger_rne,
                        std::ptr::null(),
                        c.4.needs_h64,
                        act_d,
                        out_d,
                        eff_b_dt,
                        n as u32,
                        k as u32,
                    )
                    .is_some()
                        || Self::can_dispatch_rdna4_dyadic_fast_mc(
                            hip,
                            c.4.fused_gemv_mode,
                            c.4.mc_fam_flags & MC_CALL_FAM_MASK,
                            0,
                            chunks_is_strict,
                            allow_bf16_strict_fast,
                            chunks_stagger_rne,
                            std::ptr::null(),
                            c.4.needs_h64,
                            c.4.needs_x_h64_f32,
                            act_d,
                            out_d,
                            eff_b_dt,
                            n as u32,
                            k as u32,
                        )
                        .is_some()
                });
            let union_nat_views = chunk_items.iter().fold(0u8, |acc, c| acc | c.4.nat_views);
            let union_h64_views = chunk_items.iter().fold(0u8, |acc, c| acc | c.4.h64_views);
            let sm_dev = chunk_items
                .iter()
                .find_map(|c| {
                    c.4.sign_mask_buf
                        .as_ref()
                        .map(|b| b.as_raw_ptr() as *const c_void)
                })
                .unwrap_or(std::ptr::null());

            hip.with_stream_workspace(hip_stream, |ws| -> Result<(), String> {
                ws.invalidate_act_cache();
                let num_b64 = (k + 63) / 64;
                let tile_u32_stride = if hip.is_rdna4() {
                    RDNA4_ACT_TILE_STRIDE_WORDS
                } else {
                    CDNA_ACT_TILE_STRIDE_WORDS
                };
                let act_tile_bytes = num_b64 * n * tile_u32_stride * 4;
                let act_nat_ptr = if !all_chunks_fused && (any_nat || (!any_h64 && n > 16)) {
                    ws.ensure_act_nat(hip, hip_stream, act_tile_bytes)?
                } else {
                    std::ptr::null_mut()
                };
                let act_h64_ptr = if !all_chunks_fused && any_h64 {
                    ws.ensure_act_h64(hip, hip_stream, act_tile_bytes)?
                } else {
                    std::ptr::null_mut()
                };
                let x_h64_f32_ptr = if !all_chunks_fused && any_xh64 {
                    ws.ensure_x_h64_f32(hip, hip_stream, num_b64 * 64 * n * 4)?
                } else {
                    std::ptr::null_mut()
                };
                if !all_chunks_fused && (any_nat || any_h64) {
                    let promote_bfp24 = if !eff_compact_mode || out_d == LSI4_DTYPE_F32 {
                        ACT_QUANT_BFP24_PROMOTE_BITS
                    } else {
                        0u32
                    };
                    let tk_enc = encode_act_quant_transform_kind(
                        (tkind & ACT_QUANT_K16_ANCHOR_BIT) | promote_bfp24,
                        if any_h64 { tkind & 0xFFu32 } else { 0 },
                        if any_nat {
                            union_nat_views
                        } else {
                            ACT_VIEW_NONE
                        },
                        if any_h64 {
                            union_h64_views
                        } else {
                            ACT_VIEW_NONE
                        },
                    );
                    hip.launch_h64_quant_act_tiles(
                        x_dev,
                        std::ptr::null(),
                        if any_h64 { sm_dev } else { std::ptr::null() },
                        if any_h64 { desc.sign_seed_u64 } else { 0 },
                        if any_nat {
                            act_nat_ptr
                        } else {
                            std::ptr::null_mut()
                        },
                        if any_h64 {
                            act_h64_ptr
                        } else {
                            std::ptr::null_mut()
                        },
                        if any_xh64 {
                            x_h64_f32_ptr
                        } else {
                            std::ptr::null_mut()
                        },
                        1.0,
                        n as u32,
                        k as u32,
                        act_d as u32,
                        tk_enc,
                        hip_stream,
                    )?;
                }

                self.exec_rdna4_mc_chunks_strided_in_ws(
                    ws,
                    &chunk_items,
                    x_dev,
                    act_nat_ptr,
                    act_h64_ptr,
                    x_h64_f32_ptr,
                    b_dev,
                    b_dtype,
                    y_dev,
                    aux.tensor_scale_secondary,
                    aux.post_scale_f32,
                    m_total,
                    n,
                    k,
                    desc.native_dtype,
                    act_d,
                    out_d,
                    output_referred_bit,
                    strided_row_off,
                    strided_total_rows,
                    hip,
                    hip_stream,
                )
            })?;
        }

        let any_temp =
            chunk_items.iter().any(|c| c.3.is_some()) || owned_x.is_some() || owned_b.is_some();
        if let Some(yb) = owned_y.as_ref() {
            let out_slice =
                unsafe { std::slice::from_raw_parts_mut(y_ptr as *mut u8, y_byte_len) };
            hip.download_bytes_async(out_slice, yb.as_raw_ptr(), hip_stream)?;
            if !hip_stream.is_null() {
                hip.stream_synchronize(hip_stream)?;
            } else {
                hip.device_synchronize()?;
            }
        } else if any_temp {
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
        Ok(true)
    }

    /// Execute genuine native floating-point (`BF16`, `F16`, `F32`) or unscaled `W8A8` (`INT8`, `FP8`)
    /// projections via ROCm `HipBlasLt`, including bounded scratch-tile unpacking when integer Matrix Cores
    /// are explicitly disabled (`--disable-int4 --disable-int8`).
    ///
    /// Lifetime exactness: Stages non-resident host planes into persistent tagged `ColdStagingSlot`
    /// buffers and retains uniquely owned uncached `Arc<V3HipPlan>` / `Arc<CachedGpuWeight>` handles
    /// on `hip_stream`'s `keepalive_ring` until stream completion.
    ///
    /// Used by: `Lsi4Runtime::exec_linear_desc_tagged_ex`.
    /// Calls: `Lsi4Runtime::begin_non_sibling_step_seq_on_hip`, `Lsi4Runtime::stage_cold_host_slice_on_hip`,
    /// `HipBackend::hipblaslt_matmul_with_state`, `HipBackend::hipblaslt_matmul_with_state_ex`,
    /// `HipBackend::launch_v3_unpack_to_scratch`, `HipBackend::launch_epilogue_f32_to_out`, and
    /// `HipBackend::retain_uncached_arc_on_stream`.
    #[allow(clippy::too_many_arguments)]
    fn try_exec_hipblaslt_linear(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        planes_loc: PtrLocation,
        passthrough_unwrapped: Option<(*const c_void, usize, PtrLocation)>,
        aux: &ResolvedAux,
        x_ptr: *const c_void,
        x_byte_len: usize,
        x_loc: PtrLocation,
        y_ptr: *mut c_void,
        y_byte_len: usize,
        y_loc: PtrLocation,
        act_d: u8,
        out_d: u8,
        n: usize,
        expert_index: u32,
        explicit_step_seq: Option<u64>,
        hip: &HipBackend,
        hip_stream: *mut c_void,
    ) -> Result<bool, String> {
        let m_total = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        let d = desc.native_dtype;
        if m_total == 0 || k == 0 || n == 0 || !hip.has_v03_general_kernels() {
            return Ok(false);
        }

        let has_companion_or_quant = !aux.scale_ptr.is_null()
            || !aux.qzeros_ptr.is_null()
            || !aux.g_idx_ptr.is_null()
            || aux.gptq_k_major
            || aux.gptq_v1_plus_one
            || !matches!(d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32);
        let unit_float_scales =
            (aux.tensor_scale_secondary_f64 - 1.0).abs() == 0.0 && (aux.post_scale_f64 - 1.0).abs() == 0.0;
        let use_float_direct = d == act_d
            && matches!(d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
            && matches!(out_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
            && !has_companion_or_quant
            && aux.tensor_scale_secondary_f64.is_finite()
            && aux.post_scale_f64.is_finite();
        let use_unscaled_w8a8 = !use_float_direct
            && passthrough_unwrapped.is_some()
            && aux.scale_ptr.is_null()
            && aux.qzeros_ptr.is_null()
            && aux.g_idx_ptr.is_null()
            && ((d == LSI4_DTYPE_I8 && act_d == LSI4_DTYPE_I8)
                || (d == LSI4_DTYPE_F8_E4M3 && act_d == LSI4_DTYPE_F8_E4M3))
            && matches!(out_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32);

        if !use_float_direct && !use_unscaled_w8a8 {
            return Ok(false);
        }

        let is_multi_chunk = (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0;
        let mut raw_v3_chunks: Vec<(
            usize,
            usize,
            TensorRuntimeDesc,
            *const c_void,
            usize,
            PtrLocation,
            Arc<V3HipPlan>,
        )> = Vec::new();
        if passthrough_unwrapped.is_none() {
            if is_multi_chunk {
                let Ok(chunks) = self.parse_multi_chunk_dir_any_loc(
                    planes_ptr, planes_len, planes_loc, hip, hip_stream,
                ) else {
                    return Ok(false);
                };
                let mut row_cursor = 0usize;
                for (rel_off, blen, chunk_rows) in chunks {
                    if chunk_rows == 0
                        || row_cursor + chunk_rows > m_total
                        || rel_off + blen > planes_len
                    {
                        return Ok(false);
                    }
                    let Some(sub_aux) = slice_aux_for_row_chunk(aux, row_cursor, chunk_rows, k)
                    else {
                        return Ok(false);
                    };
                    let mut sub_desc = *desc;
                    sub_desc.m_rows = chunk_rows as u32;
                    sub_desc.flags &= !DESC_FLAG_IS_MULTI_CHUNK_PLANES;
                    sub_desc.planes_byte_len = blen as u64;
                    let (sub_ptr, sub_loc) = offset_ptr_loc(planes_ptr, planes_loc, rel_off);
                    if matches!(sub_loc, PtrLocation::Null) {
                        return Ok(false);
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
                        return Ok(false);
                    };
                    if plan.any_h64 || (plan.funnel_uses_int8_plane_a && plan.has_plane_b) {
                        return Ok(false);
                    }
                    raw_v3_chunks.push((
                        row_cursor, chunk_rows, sub_desc, sub_ptr, blen, sub_loc, plan,
                    ));
                    row_cursor += chunk_rows;
                }
                if row_cursor != m_total {
                    return Ok(false);
                }
            } else {
                if matches!(planes_loc, PtrLocation::Null) {
                    return Ok(false);
                }
                let Some(plan) = self.try_get_or_build_v3_hip_plan(
                    desc, planes_ptr, planes_len, planes_loc, aux, hip, hip_stream,
                )?
                else {
                    return Ok(false);
                };
                if plan.any_h64 || (plan.funnel_uses_int8_plane_a && plan.has_plane_b) {
                    return Ok(false);
                }
                raw_v3_chunks.push((0, m_total, *desc, planes_ptr, planes_len, planes_loc, plan));
            }
        }

        let step_seq = self.begin_non_sibling_step_seq_on_hip(hip, hip_stream, explicit_step_seq);
        let use_cold_slots = raw_v3_chunks.len() <= NUM_COLD_STAGING_SLOTS;
        let mut v3_chunks: Vec<(
            usize,
            usize,
            *const c_void,
            Option<HipBuffer<u8>>,
            Arc<V3HipPlan>,
        )> = Vec::with_capacity(raw_v3_chunks.len());
        for (ci, (row_cursor, chunk_rows, sub_desc, sub_ptr, blen, sub_loc, plan)) in
            raw_v3_chunks.into_iter().enumerate()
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
                        let s = unsafe { std::slice::from_raw_parts(sub_ptr as *const u8, blen) };
                        let p = self.stage_cold_host_slice_on_hip(
                            hip,
                            hip_stream,
                            &sub_desc,
                            s,
                            ci as u64,
                            expert_index,
                            step_seq,
                        )?;
                        (p, None)
                    } else {
                        let s = unsafe { std::slice::from_raw_parts(sub_ptr as *const u8, blen) };
                        let b = hip.alloc_bytes(blen.max(4))?;
                        hip.upload_bytes_async(b.as_raw_ptr(), s, hip_stream)?;
                        let p = b.as_raw_ptr() as *const c_void;
                        (p, Some(b))
                    }
                }
                PtrLocation::Null => unreachable!(),
            };
            v3_chunks.push((row_cursor, chunk_rows, dev_p, tmp_b, plan));
        }

        let mut owned_x: Option<HipBuffer<u8>> = None;
        let x_dev: *const c_void = match x_loc {
            PtrLocation::HipDevice(dp) => dp as *const c_void,
            PtrLocation::Host => {
                let s = unsafe { std::slice::from_raw_parts(x_ptr as *const u8, x_byte_len) };
                let b = hip.alloc_bytes(x_byte_len.max(4))?;
                hip.upload_bytes_async(b.as_raw_ptr(), s, hip_stream)?;
                let p = b.as_raw_ptr() as *const c_void;
                owned_x = Some(b);
                p
            }
            PtrLocation::Null => return Err("null x".to_string()),
        };

        let mut owned_b: Option<HipBuffer<u8>> = None;
        let (b_dev, b_dtype): (*const c_void, u8) = match aux.bias_loc {
            PtrLocation::HipDevice(dp) => (dp as *const c_void, aux.bias_dtype),
            PtrLocation::Host => {
                let s = unsafe {
                    std::slice::from_raw_parts(aux.bias_ptr as *const u8, aux.bias_len_bytes)
                };
                let b = hip.alloc_bytes(aux.bias_len_bytes.max(4))?;
                hip.upload_bytes_async(b.as_raw_ptr(), s, hip_stream)?;
                let p = b.as_raw_ptr() as *const c_void;
                owned_b = Some(b);
                (p, aux.bias_dtype)
            }
            PtrLocation::Null => {
                if v3_chunks.len() == 1 {
                    if let Some(ref eb) = v3_chunks[0].4.emb_bias_buf {
                        (
                            eb.as_raw_ptr() as *const c_void,
                            v3_chunks[0].4.emb_bias_dtype,
                        )
                    } else {
                        (std::ptr::null(), 0)
                    }
                } else {
                    (std::ptr::null(), 0)
                }
            }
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

        let scratch_cap = (self.vram_budget_bytes / 4)
            .min(256 * 1024 * 1024)
            .max(4 * 1024 * 1024) as usize;

        let mut cached_raw_arc: Option<Arc<CachedGpuWeight>> = None;
        let pre_staged_8bit_dev: Option<*const c_void> = if !use_float_direct {
            if let Some((raw_ptr, raw_len, raw_loc)) = passthrough_unwrapped {
                let is_unscaled_8bit = aux.scale_ptr.is_null()
                    && aux.qzeros_ptr.is_null()
                    && aux.g_idx_ptr.is_null()
                    && ((d == LSI4_DTYPE_I8
                        && act_d == LSI4_DTYPE_I8
                        && (b_dev.is_null() || (aux.tensor_scale_secondary_f64 - 1.0).abs() == 0.0))
                        || (d == LSI4_DTYPE_F8_E4M3 && act_d == LSI4_DTYPE_F8_E4M3));
                if is_unscaled_8bit {
                    match raw_loc {
                        PtrLocation::HipDevice(dp) => Some(dp as *const c_void),
                        PtrLocation::Host if (raw_len as u64) <= (self.vram_budget_bytes / 2) => {
                            let s = unsafe {
                                std::slice::from_raw_parts(raw_ptr as *const u8, raw_len)
                            };
                            if let Some(cached) = self.try_get_or_upload_hip_resident(desc, s)? {
                                let ptr =
                                    cached.hip_buf.as_ref().unwrap().as_raw_ptr() as *const c_void;
                                cached_raw_arc = Some(cached);
                                Some(ptr)
                            } else {
                                Some(self.stage_cold_host_slice_on_hip(
                                    hip,
                                    hip_stream,
                                    desc,
                                    s,
                                    0,
                                    expert_index,
                                    step_seq,
                                )?)
                            }
                        }
                        _ => None,
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let mut st = hip.blaslt_lock();
        st.ensure_stream_order(hip, hip_stream)?;

        let mut owned_c_big: Option<HipBuffer<u8>> = None;

        let sync_stream_or_dev = |hip_b: &HipBackend| {
            if !hip_stream.is_null() {
                let _ = hip_b.stream_synchronize(hip_stream);
            } else {
                let _ = hip_b.device_synchronize();
            }
        };

        if use_float_direct {
            let (direct_hip_dt, direct_elem_b) = match d {
                LSI4_DTYPE_BF16 => (HIP_R_16BF, 2usize),
                LSI4_DTYPE_F16 => (HIP_R_16F, 2usize),
                LSI4_DTYPE_F32 => (HIP_R_32F, 4usize),
                _ => unreachable!(),
            };
            let can_fuse_direct_out = unit_float_scales
                && out_d == d
                && (b_dev.is_null() || b_dtype == d)
                && (d == LSI4_DTYPE_F32 || (m_total & 7) == 0);
            let mut need_epilogue = !can_fuse_direct_out;
            let mut c_f32_dev: *mut c_void = std::ptr::null_mut();
            let ensure_c_f32 = |st_inner: &mut HipBlasLtState,
                                owned_c: &mut Option<HipBuffer<u8>>|
             -> Result<*mut c_void, String> {
                let bytes = (m_total * n * 4).max(64);
                if bytes <= 64 * 1024 * 1024 {
                    st_inner.ensure_output_scratch(hip, hip_stream, bytes)
                } else {
                    let b = hip.alloc_bytes(bytes)?;
                    let p = b.as_raw_ptr();
                    *owned_c = Some(b);
                    Ok(p)
                }
            };
            if need_epilogue {
                c_f32_dev = ensure_c_f32(&mut st, &mut owned_c_big)?;
            }

            if let Some((raw_ptr, raw_len, raw_loc)) = passthrough_unwrapped {
                match raw_loc {
                    PtrLocation::HipDevice(dp) => {
                        let mut ran_fused = false;
                        if can_fuse_direct_out {
                            ran_fused = hip.hipblaslt_matmul_with_state(
                                &mut st,
                                dp as *const c_void,
                                x_dev,
                                y_dev,
                                b_dev,
                                m_total,
                                n,
                                k,
                                m_total,
                                direct_hip_dt,
                                direct_hip_dt,
                                direct_hip_dt,
                                self.vram_budget_bytes,
                                hip_stream,
                            )?;
                        }
                        if !ran_fused {
                            need_epilogue = true;
                            if c_f32_dev.is_null() {
                                c_f32_dev = ensure_c_f32(&mut st, &mut owned_c_big)?;
                            }
                            if !hip.hipblaslt_matmul_with_state(
                                &mut st,
                                dp as *const c_void,
                                x_dev,
                                c_f32_dev,
                                std::ptr::null(),
                                m_total,
                                n,
                                k,
                                m_total,
                                direct_hip_dt,
                                HIP_R_32F,
                                HIP_R_32F,
                                self.vram_budget_bytes,
                                hip_stream,
                            )? {
                                sync_stream_or_dev(hip);
                                return Ok(false);
                            }
                        }
                    }
                    PtrLocation::Host => {
                        let host_s =
                            unsafe { std::slice::from_raw_parts(raw_ptr as *const u8, raw_len) };
                        let row_b = (k * direct_elem_b).max(direct_elem_b);
                        let tile_m = ((scratch_cap / row_b) & !63usize)
                            .max(64)
                            .min(32768)
                            .min(m_total);
                        let w_scr =
                            st.ensure_weight_scratch(hip, hip_stream, (tile_m * row_b).max(4))?;
                        let mut r0 = 0usize;
                        while r0 < m_total {
                            let cur_m = (m_total - r0).min(tile_m);
                            hip.upload_bytes_async(
                                w_scr,
                                &host_s[r0 * row_b..(r0 + cur_m) * row_b],
                                hip_stream,
                            )?;
                            let mut ran_fused = false;
                            if !need_epilogue
                                && (d == LSI4_DTYPE_F32
                                    || (((r0 & 7) == 0)
                                        && ((cur_m & 7) == 0 || r0 + cur_m == m_total)))
                            {
                                let y_sub = unsafe { y_dev.byte_add(r0 * direct_elem_b) };
                                let b_sub = if b_dev.is_null() {
                                    std::ptr::null()
                                } else {
                                    unsafe { b_dev.byte_add(r0 * direct_elem_b) }
                                };
                                ran_fused = hip.hipblaslt_matmul_with_state(
                                    &mut st,
                                    w_scr as *const c_void,
                                    x_dev,
                                    y_sub,
                                    b_sub,
                                    cur_m,
                                    n,
                                    k,
                                    m_total,
                                    direct_hip_dt,
                                    direct_hip_dt,
                                    direct_hip_dt,
                                    self.vram_budget_bytes,
                                    hip_stream,
                                )?;
                            }
                            if !ran_fused {
                                if !need_epilogue && r0 > 0 {
                                    sync_stream_or_dev(hip);
                                    return Ok(false);
                                }
                                need_epilogue = true;
                                if c_f32_dev.is_null() {
                                    c_f32_dev = ensure_c_f32(&mut st, &mut owned_c_big)?;
                                }
                                let c_sub = unsafe { c_f32_dev.byte_add(r0 * 4) };
                                if !hip.hipblaslt_matmul_with_state(
                                    &mut st,
                                    w_scr as *const c_void,
                                    x_dev,
                                    c_sub,
                                    std::ptr::null(),
                                    cur_m,
                                    n,
                                    k,
                                    m_total,
                                    direct_hip_dt,
                                    HIP_R_32F,
                                    HIP_R_32F,
                                    self.vram_budget_bytes,
                                    hip_stream,
                                )? {
                                    sync_stream_or_dev(hip);
                                    return Ok(false);
                                }
                            }
                            r0 += cur_m;
                        }
                    }
                    PtrLocation::Null => {
                        sync_stream_or_dev(hip);
                        return Ok(false);
                    }
                }
            } else {
                let row_b = (k * direct_elem_b).max(direct_elem_b);
                let max_chunk_m = v3_chunks.iter().map(|c| c.1).max().unwrap_or(m_total);
                let tile_m = ((scratch_cap / row_b) & !63usize)
                    .max(64)
                    .min(32768)
                    .min(max_chunk_m);
                let w_scr = st.ensure_weight_scratch(hip, hip_stream, (tile_m * row_b).max(4))?;
                let mode_dtypes = (d as u32) | ((d as u32) << 8);

                for &(chunk_row_off, m_chunk, chunk_dev, _, ref plan) in &v3_chunks {
                    let mut r_sub = 0usize;
                    while r_sub < m_chunk {
                        let cur_m = (m_chunk - r_sub).min(tile_m);
                        let global_r = chunk_row_off + r_sub;
                        hip.launch_v3_unpack_to_scratch(
                            chunk_dev,
                            plan.plan_desc_buf.as_raw_ptr(),
                            w_scr,
                            1.0,
                            m_chunk as u32,
                            r_sub as u32,
                            cur_m as u32,
                            k as u32,
                            mode_dtypes,
                            hip_stream,
                        )?;
                        let mut ran_fused = false;
                        if !need_epilogue
                            && (d == LSI4_DTYPE_F32
                                || (((global_r & 7) == 0)
                                    && ((cur_m & 7) == 0 || global_r + cur_m == m_total)))
                        {
                            let y_sub = unsafe { y_dev.byte_add(global_r * direct_elem_b) };
                            let b_sub = if b_dev.is_null() {
                                std::ptr::null()
                            } else {
                                unsafe { b_dev.byte_add(global_r * direct_elem_b) }
                            };
                            ran_fused = hip.hipblaslt_matmul_with_state(
                                &mut st,
                                w_scr as *const c_void,
                                x_dev,
                                y_sub,
                                b_sub,
                                cur_m,
                                n,
                                k,
                                m_total,
                                direct_hip_dt,
                                direct_hip_dt,
                                direct_hip_dt,
                                self.vram_budget_bytes,
                                hip_stream,
                            )?;
                        }
                        if !ran_fused {
                            if !need_epilogue && global_r > 0 {
                                sync_stream_or_dev(hip);
                                return Ok(false);
                            }
                            need_epilogue = true;
                            if c_f32_dev.is_null() {
                                c_f32_dev = ensure_c_f32(&mut st, &mut owned_c_big)?;
                            }
                            let c_sub = unsafe { c_f32_dev.byte_add(global_r * 4) };
                            if !hip.hipblaslt_matmul_with_state(
                                &mut st,
                                w_scr as *const c_void,
                                x_dev,
                                c_sub,
                                std::ptr::null(),
                                cur_m,
                                n,
                                k,
                                m_total,
                                direct_hip_dt,
                                HIP_R_32F,
                                HIP_R_32F,
                                self.vram_budget_bytes,
                                hip_stream,
                            )? {
                                sync_stream_or_dev(hip);
                                return Ok(false);
                            }
                        }
                        r_sub += cur_m;
                    }
                }
            }

            if need_epilogue {
                hip.launch_epilogue_f32_to_out(
                    c_f32_dev as *const c_void,
                    b_dev,
                    y_dev,
                    aux.tensor_scale_secondary * aux.post_scale_f32,
                    m_total as u32,
                    n as u32,
                    b_dtype as u32,
                    out_d as u32,
                    1,
                    hip_stream,
                )?;
            }
        } else {
            let mut handled_native_8bit = false;

            let c_bytes = (m_total * n * 4).max(64);
            let c_f32_dev = if c_bytes <= 64 * 1024 * 1024 {
                st.ensure_output_scratch(hip, hip_stream, c_bytes)?
            } else {
                let b = hip.alloc_bytes(c_bytes)?;
                let p = b.as_raw_ptr();
                owned_c_big = Some(b);
                p
            };

            if let Some(raw_dev) = pre_staged_8bit_dev {
                if d == LSI4_DTYPE_I8 {
                    if hip.hipblaslt_matmul_with_state_ex(
                        &mut st,
                        raw_dev,
                        x_dev,
                        c_f32_dev,
                        std::ptr::null(),
                        m_total,
                        n,
                        k,
                        m_total,
                        HIPBLAS_COMPUTE_32I,
                        HIP_R_32I,
                        HIP_R_8I,
                        HIP_R_32I,
                        HIP_R_32I,
                        1.0,
                        self.vram_budget_bytes,
                        hip_stream,
                    )? {
                        hip.launch_epilogue_f32_to_out(
                            c_f32_dev as *const c_void,
                            b_dev,
                            y_dev,
                            aux.post_scale_f32 * aux.tensor_scale_secondary,
                            m_total as u32,
                            n as u32,
                            b_dtype as u32,
                            out_d as u32,
                            3,
                            hip_stream,
                        )?;
                        handled_native_8bit = true;
                    }
                } else if hip.hipblaslt_matmul_with_state_ex(
                    &mut st,
                    raw_dev,
                    x_dev,
                    c_f32_dev,
                    std::ptr::null(),
                    m_total,
                    n,
                    k,
                    m_total,
                    HIPBLAS_COMPUTE_32F,
                    HIP_R_32F,
                    HIP_R_8F_E4M3,
                    HIP_R_32F,
                    HIP_R_32F,
                    aux.tensor_scale_secondary,
                    self.vram_budget_bytes,
                    hip_stream,
                )? {
                    hip.launch_epilogue_f32_to_out(
                        c_f32_dev as *const c_void,
                        b_dev,
                        y_dev,
                        aux.post_scale_f32,
                        m_total as u32,
                        n as u32,
                        b_dtype as u32,
                        out_d as u32,
                        1,
                        hip_stream,
                    )?;
                    handled_native_8bit = true;
                }
            }

            if !handled_native_8bit {
                st.record_stream_order(hip_stream)?;
                drop(st);
                if owned_x.is_some() || owned_b.is_some() || owned_c_big.is_some() {
                    sync_stream_or_dev(hip);
                } else if let Some(c) = cached_raw_arc {
                    hip.retain_uncached_arc_on_stream(hip_stream, c);
                }
                return Ok(false);
            }
        }

        st.record_stream_order(hip_stream)?;
        drop(st);
        let any_temp_chunk = v3_chunks.iter().any(|c| c.3.is_some());
        let any_temp =
            any_temp_chunk || owned_x.is_some() || owned_b.is_some() || owned_c_big.is_some();

        if let Some(yb) = owned_y.as_ref() {
            let out_slice =
                unsafe { std::slice::from_raw_parts_mut(y_ptr as *mut u8, y_byte_len) };
            hip.download_bytes_async(out_slice, yb.as_raw_ptr(), hip_stream)?;
            if !hip_stream.is_null() {
                hip.stream_synchronize(hip_stream)?;
            } else {
                hip.device_synchronize()?;
            }
        } else if any_temp {
            if !hip_stream.is_null() {
                hip.stream_synchronize(hip_stream)?;
            } else {
                hip.device_synchronize()?;
            }
        } else {
            for (_, _, _, _, plan) in v3_chunks {
                hip.retain_uncached_arc_on_stream(hip_stream, plan);
            }
            if let Some(c) = cached_raw_arc {
                hip.retain_uncached_arc_on_stream(hip_stream, c);
            }
        }
        Ok(true)
    }

    /// Execute unswizzled passthrough/companion/native tensors (`K % 64 != 0` or general fallback)
    /// directly on AMD HIP (`launch_any_float_gemm_f32` / `launch_any_int_fp4_gemm_f32`, which unpack
    /// via `lsi4_{rdna4,cdna}_dequant_raw_to_f32` into `hipBLASLt` with `0` slow VALU GEMM kernels),
    /// streaming in double-buffered row chunks when host weights exceed `vram_budget_bytes / 2`.
    ///
    /// Lifetime exactness: Stages uncached full-matrix host slices via `ColdStagingSlot` (`0` `hipMalloc`
    /// churn) and retains uniquely owned `Arc<CachedGpuWeight>` handles on `hip_stream`'s `keepalive_ring`.
    ///
    /// Used by: `Lsi4Runtime::exec_linear_desc_tagged_ex`.
    /// Calls: `Lsi4Runtime::begin_non_sibling_step_seq_on_hip`, `Lsi4Runtime::try_get_or_upload_hip_resident`,
    /// `Lsi4Runtime::stage_cold_host_slice_on_hip`, `HipBackend::launch_any_float_gemm_f32`,
    /// `HipBackend::launch_any_int_fp4_gemm_f32`, `HipBackend::launch_epilogue_f32_to_out`, and
    /// `HipBackend::retain_uncached_arc_on_stream`.
    #[allow(clippy::too_many_arguments)]
    fn try_exec_direct_hip(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        planes_loc: PtrLocation,
        aux: &ResolvedAux,
        x_ptr: *const c_void,
        x_byte_len: usize,
        x_loc: PtrLocation,
        y_ptr: *mut c_void,
        y_byte_len: usize,
        y_loc: PtrLocation,
        act_d: u8,
        out_d: u8,
        n: usize,
        expert_index: u32,
        explicit_step_seq: Option<u64>,
        hip: &HipBackend,
        hip_stream: *mut c_void,
    ) -> Result<bool, String> {
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        let d = desc.native_dtype;
        let mask = self.effective_mask_for_desc(desc);
        let is_float_w = matches!(
            d,
            LSI4_DTYPE_F8_E5M2
                | LSI4_DTYPE_F8_E4M3
                | LSI4_DTYPE_BF16
                | LSI4_DTYPE_F16
                | LSI4_DTYPE_F32
        );
        let is_int_fp4_w = matches!(
            d,
            LSI4_DTYPE_I8
                | LSI4_DTYPE_U8
                | LSI4_DTYPE_I4_PACKED
                | LSI4_DTYPE_NVFP4
                | LSI4_DTYPE_U4_PACKED
                | LSI4_DTYPE_NF4
        );
        if (!is_float_w && !is_int_fp4_w)
            || !matches!(act_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
        {
            return Ok(false);
        }
        if out_d != LSI4_DTYPE_F32 {
            return Ok(false);
        }
        let _ = mask;

        let can_chunk_stream = matches!(planes_loc, PtrLocation::Host)
            && (planes_len as u64) > (self.vram_budget_bytes / 2)
            && matches!(
                aux.scale_mode,
                COMP_SCALE_NONE | COMP_SCALE_PER_ROW | COMP_SCALE_PER_BLK16
            )
            && matches!(aux.qzeros_loc, PtrLocation::Null)
            && matches!(aux.g_idx_loc, PtrLocation::Null);
        let row_bytes = dtype_byte_len(d, k);
        let chunk_rows = if can_chunk_stream && row_bytes > 0 {
            self.choose_chunk_rows(row_bytes, m)
        } else {
            m
        };

        let step_seq = self.begin_non_sibling_step_seq_on_hip(hip, hip_stream, explicit_step_seq);
        let mut cached_w_arc: Option<Arc<CachedGpuWeight>> = None;
        let w_dev: *const c_void = if chunk_rows < m {
            std::ptr::null()
        } else {
            match planes_loc {
                PtrLocation::HipDevice(dp) => dp as *const c_void,
                PtrLocation::Host => {
                    let s =
                        unsafe { std::slice::from_raw_parts(planes_ptr as *const u8, planes_len) };
                    if let Some(cached) = self.try_get_or_upload_hip_resident(desc, s)? {
                        let ptr = cached.hip_buf.as_ref().unwrap().as_raw_ptr();
                        cached_w_arc = Some(cached);
                        ptr
                    } else {
                        self.stage_cold_host_slice_on_hip(
                            hip,
                            hip_stream,
                            desc,
                            s,
                            0,
                            expert_index,
                            step_seq,
                        )?
                    }
                }
                PtrLocation::Null => return Err("null planes".to_string()),
            }
        };

        let mut owned_x: Option<HipBuffer<u8>> = None;
        let x_dev: *const c_void = match x_loc {
            PtrLocation::HipDevice(dp) => dp as *const c_void,
            PtrLocation::Host => {
                let s = unsafe { std::slice::from_raw_parts(x_ptr as *const u8, x_byte_len) };
                let b = hip.alloc_bytes(x_byte_len.max(4))?;
                hip.upload_bytes_async(b.as_raw_ptr(), s, hip_stream)?;
                let p = b.as_raw_ptr();
                owned_x = Some(b);
                p
            }
            PtrLocation::Null => return Err("null x".to_string()),
        };

        let mut owned_s: Option<HipBuffer<u8>> = None;
        let s_dev: *const c_void = match aux.scale_loc {
            PtrLocation::Null => std::ptr::null(),
            PtrLocation::HipDevice(dp) => dp as *const c_void,
            PtrLocation::Host => {
                let s = unsafe {
                    std::slice::from_raw_parts(aux.scale_ptr as *const u8, aux.scale_len_bytes)
                };
                let b = hip.alloc_bytes(aux.scale_len_bytes.max(4))?;
                hip.upload_bytes_async(b.as_raw_ptr(), s, hip_stream)?;
                let p = b.as_raw_ptr();
                owned_s = Some(b);
                p
            }
        };

        let mut owned_z: Option<HipBuffer<u8>> = None;
        let z_dev: *const c_void = match aux.qzeros_loc {
            PtrLocation::Null => std::ptr::null(),
            PtrLocation::HipDevice(dp) => dp as *const c_void,
            PtrLocation::Host => {
                let s = unsafe {
                    std::slice::from_raw_parts(aux.qzeros_ptr as *const u8, aux.qzeros_len_bytes)
                };
                let b = hip.alloc_bytes(aux.qzeros_len_bytes.max(4))?;
                hip.upload_bytes_async(b.as_raw_ptr(), s, hip_stream)?;
                let p = b.as_raw_ptr();
                owned_z = Some(b);
                p
            }
        };

        let mut owned_g: Option<HipBuffer<u8>> = None;
        let g_dev: *const c_void = match aux.g_idx_loc {
            PtrLocation::Null => std::ptr::null(),
            PtrLocation::HipDevice(dp) => dp as *const c_void,
            PtrLocation::Host => {
                let s = unsafe {
                    std::slice::from_raw_parts(aux.g_idx_ptr as *const u8, aux.g_idx_len_bytes)
                };
                let b = hip.alloc_bytes(aux.g_idx_len_bytes.max(4))?;
                hip.upload_bytes_async(b.as_raw_ptr(), s, hip_stream)?;
                let p = b.as_raw_ptr();
                owned_g = Some(b);
                p
            }
        };

        let mut owned_b: Option<HipBuffer<u8>> = None;
        let b_dev: *const c_void = match aux.bias_loc {
            PtrLocation::Null => std::ptr::null(),
            PtrLocation::HipDevice(dp) => dp as *const c_void,
            PtrLocation::Host => {
                let s = unsafe {
                    std::slice::from_raw_parts(aux.bias_ptr as *const u8, aux.bias_len_bytes)
                };
                let b = hip.alloc_bytes(aux.bias_len_bytes.max(4))?;
                hip.upload_bytes_async(b.as_raw_ptr(), s, hip_stream)?;
                let p = b.as_raw_ptr();
                owned_b = Some(b);
                p
            }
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

        hip.with_stream_workspace(hip_stream, |ws| -> Result<(), String> {
            let c_acc_ptr = ws.ensure_c_acc(hip, hip_stream, (m * n * 4).max(4))?;
            if chunk_rows < m {
                let planes_host =
                    unsafe { std::slice::from_raw_parts(planes_ptr as *const u8, planes_len) };
                let scale_host =
                    if matches!(aux.scale_loc, PtrLocation::Host) && !aux.scale_ptr.is_null() {
                        Some(unsafe {
                            std::slice::from_raw_parts(
                                aux.scale_ptr as *const u8,
                                aux.scale_len_bytes,
                            )
                        })
                    } else {
                        None
                    };
                let s_row_bytes = match aux.scale_mode {
                    COMP_SCALE_PER_ROW => dtype_byte_len(aux.scale_dtype, 1),
                    COMP_SCALE_PER_BLK16 => dtype_byte_len(aux.scale_dtype, k.div_ceil(16)),
                    _ => 0,
                };
                let w_dbl = [
                    hip.alloc_bytes((chunk_rows * row_bytes).max(4))?,
                    hip.alloc_bytes((chunk_rows * row_bytes).max(4))?,
                ];
                let s_dbl = if s_row_bytes > 0 {
                    Some([
                        hip.alloc_bytes((chunk_rows * s_row_bytes).max(4))?,
                        hip.alloc_bytes((chunk_rows * s_row_bytes).max(4))?,
                    ])
                } else {
                    None
                };
                let chunk_c = hip.alloc_bytes((chunk_rows * n * 4).max(4))?;
                let mut r0 = 0usize;
                let mut toggle = 0usize;
                while r0 < m {
                    let r1 = (r0 + chunk_rows).min(m);
                    let cm = r1 - r0;
                    let w_slice = &planes_host[r0 * row_bytes..r1 * row_bytes];
                    hip.upload_bytes_async(w_dbl[toggle].as_raw_ptr(), w_slice, hip_stream)?;
                    let cs_ptr = if let (Some(sh), Some(ref sd)) = (scale_host, &s_dbl) {
                        let s_slice = &sh[r0 * s_row_bytes..r1 * s_row_bytes];
                        hip.upload_bytes_async(sd[toggle].as_raw_ptr(), s_slice, hip_stream)?;
                        sd[toggle].as_raw_ptr() as *const c_void
                    } else {
                        std::ptr::null()
                    };
                    let packed_gs = if aux.scale_mode == COMP_SCALE_BLOCK2D_INV {
                        ((aux.block_k & 0xFFFF) | ((aux.block_n & 0xFFFF) << 16)) as u32
                    } else {
                        aux.group_size as u32
                    };
                    if is_float_w {
                        hip.launch_any_float_gemm_f32(
                            w_dbl[toggle].as_raw_ptr(),
                            cs_ptr,
                            std::ptr::null(),
                            x_dev,
                            chunk_c.as_raw_ptr(),
                            aux.tensor_scale_secondary,
                            cm as u32,
                            n as u32,
                            k as u32,
                            d as u32,
                            act_d as u32,
                            aux.scale_dtype as u32,
                            aux.scale_mode,
                            packed_gs,
                            aux.scale_cols as u32,
                            0,
                            0,
                            hip_stream,
                        )?;
                    } else {
                        hip.launch_any_int_fp4_gemm_f32(
                            w_dbl[toggle].as_raw_ptr(),
                            cs_ptr,
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            x_dev,
                            chunk_c.as_raw_ptr(),
                            aux.tensor_scale_secondary,
                            cm as u32,
                            n as u32,
                            k as u32,
                            d as u32,
                            act_d as u32,
                            aux.scale_dtype as u32,
                            0,
                            aux.scale_mode,
                            aux.group_size as u32,
                            aux.scale_cols as u32,
                            0,
                            0,
                            hip_stream,
                        )?;
                    }
                    hip.copy_d2d_2d_async(
                        unsafe { c_acc_ptr.byte_add(r0 * 4) },
                        m * 4,
                        chunk_c.as_raw_ptr() as *const c_void,
                        cm * 4,
                        cm * 4,
                        n,
                        hip_stream,
                    )?;
                    toggle ^= 1;
                    r0 = r1;
                }
                hip.stream_synchronize(hip_stream)?;
            } else if is_float_w {
                let packed_gs = if aux.scale_mode == COMP_SCALE_BLOCK2D_INV {
                    ((aux.block_k & 0xFFFF) | ((aux.block_n & 0xFFFF) << 16)) as u32
                } else {
                    aux.group_size as u32
                };
                hip.launch_any_float_gemm_f32(
                    w_dev,
                    s_dev,
                    std::ptr::null(),
                    x_dev,
                    c_acc_ptr,
                    aux.tensor_scale_secondary,
                    m as u32,
                    n as u32,
                    k as u32,
                    d as u32,
                    act_d as u32,
                    aux.scale_dtype as u32,
                    aux.scale_mode,
                    packed_gs,
                    aux.scale_cols as u32,
                    0,
                    0,
                    hip_stream,
                )?;
            } else {
                hip.launch_any_int_fp4_gemm_f32(
                    w_dev,
                    s_dev,
                    z_dev,
                    g_dev,
                    std::ptr::null(),
                    x_dev,
                    c_acc_ptr,
                    aux.tensor_scale_secondary,
                    m as u32,
                    n as u32,
                    k as u32,
                    d as u32,
                    act_d as u32,
                    aux.scale_dtype as u32,
                    aux.zero_dtype as u32,
                    aux.scale_mode,
                    aux.group_size as u32,
                    aux.scale_cols as u32,
                    0,
                    0,
                    hip_stream,
                )?;
            }

            hip.launch_epilogue_f32_to_out(
                c_acc_ptr,
                b_dev,
                y_dev,
                aux.post_scale_f32,
                m as u32,
                n as u32,
                aux.bias_dtype as u32,
                LSI4_DTYPE_F32 as u32,
                1,
                hip_stream,
            )
        })?;

        let any_temp = owned_x.is_some()
            || owned_s.is_some()
            || owned_z.is_some()
            || owned_g.is_some()
            || owned_b.is_some();
        if let Some(yb) = owned_y.as_ref() {
            let out_slice =
                unsafe { std::slice::from_raw_parts_mut(y_ptr as *mut u8, y_byte_len) };
            hip.download_bytes_async(out_slice, yb.as_raw_ptr(), hip_stream)?;
            if !hip_stream.is_null() {
                hip.stream_synchronize(hip_stream)?;
            } else {
                hip.device_synchronize()?;
            }
        } else if any_temp {
            if !hip_stream.is_null() {
                hip.stream_synchronize(hip_stream)?;
            } else {
                hip.device_synchronize()?;
            }
        } else if let Some(c) = cached_w_arc {
            hip.retain_uncached_arc_on_stream(hip_stream, c);
        }
        Ok(true)
    }

    /// Execute passthrough, companion, or compressed Version 0.3 linear tensors directly on Vulkan
    /// via single-RNE `StickyAccI64` / `StickySuperAccI128` / native typed-output dispatch
    /// (`0` temporary `FP32` output buffers, `0` two-pass `FP32 -> BF16/FP16` epilogues, and
    /// `0` per-call D2H syncs on DMA-BUF `HipDevice` activations/outputs).
    ///
    /// Used by: `Lsi4Runtime::exec_linear_desc_tagged_with_aux`.
    /// Calls: `Lsi4Runtime::try_build_vulkan_linear_plan` and
    /// `Lsi4Runtime::exec_vulkan_linear_plan_with_loc`.
    #[allow(clippy::too_many_arguments)]
    fn try_exec_direct_vulkan(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        planes_loc: PtrLocation,
        aux: &ResolvedAux,
        x_ptr: *const c_void,
        x_loc: PtrLocation,
        y_ptr: *mut c_void,
        y_loc: PtrLocation,
        act_d: u8,
        out_d: u8,
        n: usize,
        sibling_tag: u32,
        vk: &VulkanBackend,
        hip_stream: *mut c_void,
    ) -> Result<bool, String> {
        if n == 0
            || desc.num_experts > 1
            || (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0
            || !matches!(
                act_d,
                LSI4_DTYPE_BF16
                    | LSI4_DTYPE_F16
                    | LSI4_DTYPE_F32
                    | LSI4_DTYPE_I8
                    | LSI4_DTYPE_F8_E4M3
                    | LSI4_DTYPE_F8_E5M2
            )
            || !matches!(out_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
            || !vk.has_v03_linear_shaders()
        {
            return Ok(false);
        }

        if let Some(vk_plan) = self.try_build_vulkan_linear_plan(
            desc,
            planes_ptr,
            planes_len,
            planes_loc,
            aux,
            sibling_tag,
            vk,
        )? {
            self.exec_vulkan_linear_plan_with_loc(
                vk,
                &vk_plan,
                x_ptr,
                y_ptr,
                x_loc,
                y_loc,
                act_d,
                out_d,
                n as u32,
                hip_stream,
            )?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Execute compressed-`VRAM` V3 block64 payloads (single- or multi-chunk, including `ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ`
    /// and unswizzled `H_64` planes) directly on AMD HIP without dense weight materialization.
    ///
    /// Lifetime exactness: Stages non-resident host planes into persistent tagged `ColdStagingSlot`
    /// buffers (`0` `hipMalloc` churn) and retains uniquely owned uncached `Arc<V3HipPlan>` plans on
    /// `hip_stream`'s `keepalive_ring` until stream completion.
    ///
    /// Used by: `Lsi4Runtime::exec_linear_desc_tagged_ex`.
    /// Calls: `Lsi4Runtime::begin_non_sibling_step_seq_on_hip`, `Lsi4Runtime::stage_cold_host_slice_on_hip`,
    /// `Lsi4Runtime::try_get_or_build_v3_hip_plan`, `HipBackend::launch_h64_act_transform_f32`,
    /// `HipBackend::launch_v3_compressed_gemm_f32`, `HipBackend::launch_csr_patch_gemm_f32`,
    /// `HipBackend::launch_epilogue_f32_to_out`, and `HipBackend::retain_uncached_arc_on_stream`.
    #[allow(clippy::too_many_arguments)]
    fn try_exec_v3_hip(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        planes_loc: PtrLocation,
        aux: &ResolvedAux,
        x_ptr: *const c_void,
        x_byte_len: usize,
        x_loc: PtrLocation,
        y_ptr: *mut c_void,
        y_byte_len: usize,
        y_loc: PtrLocation,
        act_d: u8,
        out_d: u8,
        n: usize,
        expert_index: u32,
        explicit_step_seq: Option<u64>,
        strided_slice: Option<(u32, u32)>,
        hip: &HipBackend,
        hip_stream: *mut c_void,
    ) -> Result<bool, String> {
        let act_ok = matches!(
            act_d,
            LSI4_DTYPE_BF16
                | LSI4_DTYPE_F16
                | LSI4_DTYPE_F32
                | LSI4_DTYPE_I8
                | LSI4_DTYPE_F8_E4M3
                | LSI4_DTYPE_F8_E5M2
        );
        if !act_ok || !matches!(out_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32) {
            return Ok(false);
        }
        if strided_slice.is_some() && !matches!(y_loc, PtrLocation::HipDevice(_)) {
            return Ok(false);
        }
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        let is_multi_chunk = (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0;

        let mut raw_chunks: Vec<(
            usize,
            usize,
            TensorRuntimeDesc,
            *const c_void,
            usize,
            PtrLocation,
            Arc<V3HipPlan>,
        )> = Vec::new();
        if is_multi_chunk {
            let Ok(chunks) =
                self.parse_multi_chunk_dir_any_loc(planes_ptr, planes_len, planes_loc, hip, hip_stream)
            else {
                return Ok(false);
            };
            let mut row_cursor = 0usize;
            for (rel_off, blen, chunk_rows) in chunks {
                if chunk_rows == 0 || row_cursor + chunk_rows > m || rel_off + blen > planes_len {
                    return Ok(false);
                }
                let Some(sub_aux) = slice_aux_for_row_chunk(aux, row_cursor, chunk_rows, k) else {
                    return Ok(false);
                };
                let mut sub_desc = *desc;
                sub_desc.m_rows = chunk_rows as u32;
                sub_desc.flags &= !DESC_FLAG_IS_MULTI_CHUNK_PLANES;
                sub_desc.planes_byte_len = blen as u64;
                let (sub_ptr, sub_loc) = offset_ptr_loc(planes_ptr, planes_loc, rel_off);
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
                    return Ok(false);
                };
                raw_chunks.push((row_cursor, chunk_rows, sub_desc, sub_ptr, blen, sub_loc, plan));
                row_cursor += chunk_rows;
            }
            if row_cursor != m {
                return Ok(false);
            }
            if (strided_slice.is_some()
                || out_d != LSI4_DTYPE_F32
                || !matches!(act_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32))
                && !raw_chunks.iter().all(|c| c.6.can_run_funnel_mc)
            {
                return Ok(false);
            }
        } else {
            if matches!(planes_loc, PtrLocation::Null) {
                return Err("null planes".to_string());
            }
            let Some(plan) = self.try_get_or_build_v3_hip_plan(
                desc, planes_ptr, planes_len, planes_loc, aux, hip, hip_stream,
            )?
            else {
                return Ok(false);
            };
            if (strided_slice.is_some()
                || out_d != LSI4_DTYPE_F32
                || !matches!(act_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32))
                && !plan.can_run_funnel_mc
            {
                return Ok(false);
            }
            raw_chunks.push((0, m, *desc, planes_ptr, planes_len, planes_loc, plan));
        }

        let step_seq = self.begin_non_sibling_step_seq_on_hip(hip, hip_stream, explicit_step_seq);
        let use_cold_slots = raw_chunks.len() <= NUM_COLD_STAGING_SLOTS;
        let mut chunk_items: Vec<(
            usize,
            usize,
            *const c_void,
            Option<HipBuffer<u8>>,
            Arc<V3HipPlan>,
        )> = Vec::with_capacity(raw_chunks.len());
        for (ci, (row_cursor, chunk_rows, sub_desc, sub_ptr, blen, sub_loc, plan)) in
            raw_chunks.into_iter().enumerate()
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
                        let s = unsafe { std::slice::from_raw_parts(sub_ptr as *const u8, blen) };
                        let p = self.stage_cold_host_slice_on_hip(
                            hip,
                            hip_stream,
                            &sub_desc,
                            s,
                            ci as u64,
                            expert_index,
                            step_seq,
                        )?;
                        (p, None)
                    } else {
                        let s = unsafe { std::slice::from_raw_parts(sub_ptr as *const u8, blen) };
                        let b = hip.alloc_bytes(blen.max(4))?;
                        hip.upload_bytes_async(b.as_raw_ptr(), s, hip_stream)?;
                        let p = b.as_raw_ptr() as *const c_void;
                        (p, Some(b))
                    }
                }
                PtrLocation::Null => unreachable!(),
            };
            chunk_items.push((row_cursor, chunk_rows, dev_p, tmp_b, plan));
        }

        let mut owned_x: Option<HipBuffer<u8>> = None;
        let x_dev: *const c_void = match x_loc {
            PtrLocation::HipDevice(dp) => dp as *const c_void,
            PtrLocation::Host => {
                let s = unsafe { std::slice::from_raw_parts(x_ptr as *const u8, x_byte_len) };
                let b = hip.alloc_bytes(x_byte_len.max(4))?;
                hip.upload_bytes_async(b.as_raw_ptr(), s, hip_stream)?;
                let p = b.as_raw_ptr() as *const c_void;
                owned_x = Some(b);
                p
            }
            PtrLocation::Null => return Err("null x".to_string()),
        };

        let mut owned_b: Option<HipBuffer<u8>> = None;
        let (b_dev, b_dtype): (*const c_void, u8) = match aux.bias_loc {
            PtrLocation::HipDevice(dp) => (dp as *const c_void, aux.bias_dtype),
            PtrLocation::Host => {
                let s = unsafe {
                    std::slice::from_raw_parts(aux.bias_ptr as *const u8, aux.bias_len_bytes)
                };
                let b = hip.alloc_bytes(aux.bias_len_bytes.max(4))?;
                hip.upload_bytes_async(b.as_raw_ptr(), s, hip_stream)?;
                let p = b.as_raw_ptr() as *const c_void;
                owned_b = Some(b);
                (p, aux.bias_dtype)
            }
            PtrLocation::Null => {
                if chunk_items.len() == 1 {
                    if let Some(ref eb) = chunk_items[0].4.emb_bias_buf {
                        (
                            eb.as_raw_ptr() as *const c_void,
                            chunk_items[0].4.emb_bias_dtype,
                        )
                    } else {
                        (std::ptr::null(), 0)
                    }
                } else {
                    (std::ptr::null(), 0)
                }
            }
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

        let dtypes_packed = (desc.native_dtype as u32) | ((act_d as u32) << 8);
        hip.with_stream_workspace(hip_stream, |ws| -> Result<(), String> {
            if chunk_items.iter().all(|c| c.4.can_run_funnel_mc) {
                ws.invalidate_act_cache();
                let num_b64 = k.div_ceil(64).max(1);
                let tile_u32_stride = if hip.is_rdna4() {
                    RDNA4_ACT_TILE_STRIDE_WORDS
                } else {
                    CDNA_ACT_TILE_STRIDE_WORDS
                };
                let act_tile_bytes = num_b64 * n * tile_u32_stride * 4;
                let any_h64 = chunk_items.iter().any(|c| c.4.any_h64);
                let sm_dev = chunk_items
                    .iter()
                    .find_map(|c| {
                        c.4.sign_mask_buf
                            .as_ref()
                            .map(|b| b.as_raw_ptr() as *const c_void)
                    })
                    .unwrap_or(std::ptr::null());
                let act_nat_ptr = ws.ensure_act_nat(hip, hip_stream, act_tile_bytes)?;
                let act_h64_ptr = if any_h64 {
                    ws.ensure_act_h64(hip, hip_stream, act_tile_bytes)?
                } else {
                    std::ptr::null_mut()
                };
                let promote_bfp24 = ACT_QUANT_BFP24_PROMOTE_BITS;
                let h64_tk = if any_h64 {
                    if desc.transform_kind != 0 {
                        desc.transform_kind as u32
                    } else {
                        1u32
                    }
                } else {
                    0u32
                };
                let k16_bit = if hip.is_rdna4() {
                    ACT_QUANT_K16_ANCHOR_BIT
                } else {
                    0u32
                };
                let tk_enc = encode_act_quant_transform_kind(
                    promote_bfp24 | k16_bit,
                    h64_tk,
                    ACT_VIEW_IU8,
                    if any_h64 { ACT_VIEW_IU8 } else { ACT_VIEW_NONE },
                );
                hip.launch_h64_quant_act_tiles(
                    x_dev,
                    std::ptr::null(),
                    if any_h64 { sm_dev } else { std::ptr::null() },
                    if any_h64 { desc.sign_seed_u64 } else { 0 },
                    act_nat_ptr,
                    act_h64_ptr,
                    std::ptr::null_mut(),
                    1.0,
                    n as u32,
                    k as u32,
                    act_d as u32,
                    tk_enc,
                    hip_stream,
                )?;
                let use_fp32_u128 = desc.native_dtype == LSI4_DTYPE_F32;
                let (base_roff, base_stride) = strided_slice.unwrap_or((
                    0u32,
                    if chunk_items.len() > 1 { m as u32 } else { 0u32 },
                ));
                for &(row_off, cm, planes_dev, _, ref plan) in &chunk_items {
                    let (chunk_bias, chunk_b_dt) = if !b_dev.is_null() && b_dtype != 0 {
                        (
                            unsafe { b_dev.byte_add(row_off * dtype_byte_len(b_dtype, 1)) },
                            b_dtype,
                        )
                    } else if let Some(ref eb) = plan.emb_bias_buf {
                        (eb.as_raw_ptr() as *const c_void, plan.emb_bias_dtype)
                    } else {
                        (std::ptr::null(), 0u8)
                    };
                    let dtypes_funnel = (desc.native_dtype as u32)
                        | ((act_d as u32) << 8)
                        | ((out_d as u32) << 16)
                        | ((chunk_b_dt as u32) << 24);
                    hip.launch_rdna4_funnel_pass3_mc(
                        plan.funnel_uses_int8_plane_a,
                        use_fp32_u128,
                        planes_dev,
                        plan.plan_desc_buf.as_raw_ptr() as *const c_void,
                        std::ptr::null(),
                        std::ptr::null(),
                        act_nat_ptr as *const c_void,
                        if any_h64 {
                            act_h64_ptr as *const c_void
                        } else {
                            std::ptr::null()
                        },
                        chunk_bias,
                        y_dev,
                        aux.tensor_scale_secondary,
                        aux.post_scale_f32,
                        cm as u32,
                        n as u32,
                        k as u32,
                        cm as u32,
                        dtypes_funnel,
                        2u32,
                        base_roff + (row_off as u32),
                        base_stride,
                        hip_stream,
                    )?;
                }
                return Ok(());
            }

            let x_h64_ptr: *const c_void = if chunk_items.iter().any(|c| c.4.any_h64) {
                let sm_ptr = chunk_items
                    .iter()
                    .find_map(|c| {
                        c.4.sign_mask_buf
                            .as_ref()
                            .map(|b| b.as_raw_ptr() as *const c_void)
                    })
                    .unwrap_or(std::ptr::null());
                let tkind = if desc.transform_kind != 0 {
                    desc.transform_kind as u32
                } else {
                    1u32
                };
                let xp = ws.ensure_x_h64_f32(hip, hip_stream, (n * k * 4).max(4))?;
                hip.launch_h64_act_transform_f32(
                    x_dev,
                    sm_ptr,
                    desc.sign_seed_u64,
                    xp,
                    n as u32,
                    k as u32,
                    k as u32,
                    act_d as u32,
                    tkind,
                    hip_stream,
                )?;
                xp as *const c_void
            } else {
                std::ptr::null()
            };

            if chunk_items.len() == 1 {
                let c_acc_ptr = ws.ensure_c_acc(hip, hip_stream, (m * n * 4).max(4))?;
                let (_, _, planes_dev, _, ref plan) = chunk_items[0];
                hip.launch_v3_compressed_gemm_f32(
                    planes_dev,
                    plan.plan_desc_buf.as_raw_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    x_dev,
                    c_acc_ptr,
                    aux.tensor_scale_secondary,
                    m as u32,
                    n as u32,
                    k as u32,
                    dtypes_packed,
                    1u32,
                    m as u32,
                    x_h64_ptr,
                    0,
                    m as u32,
                    hip_stream,
                )?;
                if plan.mc_plan_buf.is_none() {
                    if let (Some(ref bro), Some(ref bck), Some(ref bv)) =
                        (&plan.csr_ro_buf, &plan.csr_ck_buf, &plan.csr_v_buf)
                    {
                        hip.launch_csr_patch_gemm_f32(
                            bro.as_raw_ptr(),
                            bck.as_raw_ptr(),
                            bv.as_raw_ptr(),
                            x_dev,
                            c_acc_ptr,
                            m as u32,
                            n as u32,
                            k as u32,
                            act_d as u32,
                            hip_stream,
                        )?;
                    }
                }
                hip.launch_epilogue_f32_to_out(
                    c_acc_ptr as *const c_void,
                    b_dev,
                    y_dev,
                    aux.post_scale_f32,
                    m as u32,
                    n as u32,
                    b_dtype as u32,
                    LSI4_DTYPE_F32 as u32,
                    1,
                    hip_stream,
                )
            } else {
                let max_cm = chunk_items.iter().map(|c| c.1).max().unwrap_or(1);
                let c_tot_bytes = m * n * 4;
                let c_extra = if n == 1 { 0 } else { max_cm * n * 4 };
                let c_acc_ptr = ws.ensure_c_acc(hip, hip_stream, (c_tot_bytes + c_extra).max(8))?;
                let c_chunk_ptr = unsafe { c_acc_ptr.byte_add(c_tot_bytes) };
                for &(row_off, cm, planes_dev, _, ref plan) in &chunk_items {
                    let c_dst = if n == 1 {
                        unsafe { c_acc_ptr.byte_add(row_off * 4) }
                    } else {
                        c_chunk_ptr
                    };
                    hip.launch_v3_compressed_gemm_f32(
                        planes_dev,
                        plan.plan_desc_buf.as_raw_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        x_dev,
                        c_dst,
                        aux.tensor_scale_secondary,
                        cm as u32,
                        n as u32,
                        k as u32,
                        dtypes_packed,
                        1u32,
                        cm as u32,
                        x_h64_ptr,
                        0,
                        cm as u32,
                        hip_stream,
                    )?;
                    if plan.mc_plan_buf.is_none() {
                        if let (Some(ref bro), Some(ref bck), Some(ref bv)) =
                            (&plan.csr_ro_buf, &plan.csr_ck_buf, &plan.csr_v_buf)
                        {
                            hip.launch_csr_patch_gemm_f32(
                                bro.as_raw_ptr(),
                                bck.as_raw_ptr(),
                                bv.as_raw_ptr(),
                                x_dev,
                                c_dst,
                                cm as u32,
                                n as u32,
                                k as u32,
                                act_d as u32,
                                hip_stream,
                            )?;
                        }
                    }
                    if n > 1 {
                        hip.copy_d2d_2d_async(
                            unsafe { c_acc_ptr.byte_add(row_off * 4) },
                            m * 4,
                            c_chunk_ptr as *const c_void,
                            cm * 4,
                            cm * 4,
                            n,
                            hip_stream,
                        )?;
                    }
                }
                hip.launch_epilogue_f32_to_out(
                    c_acc_ptr as *const c_void,
                    b_dev,
                    y_dev,
                    aux.post_scale_f32,
                    m as u32,
                    n as u32,
                    b_dtype as u32,
                    LSI4_DTYPE_F32 as u32,
                    1,
                    hip_stream,
                )
            }
        })?;

        let any_temp =
            chunk_items.iter().any(|c| c.3.is_some()) || owned_x.is_some() || owned_b.is_some();
        if let Some(yb) = owned_y.as_ref() {
            let out_slice =
                unsafe { std::slice::from_raw_parts_mut(y_ptr as *mut u8, y_byte_len) };
            hip.download_bytes_async(out_slice, yb.as_raw_ptr(), hip_stream)?;
            if !hip_stream.is_null() {
                hip.stream_synchronize(hip_stream)?;
            } else {
                hip.device_synchronize()?;
            }
        } else if any_temp {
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
        Ok(true)
    }

    /// Dispatch a `T1` 2-of-4 sparse-INT4 plane onto HIP (`launch_any_sparse2of4_int4_gemm_f32`, unpacking
    /// via `lsi4_{rdna4,cdna}_dequant_tier_to_f32` into `hipBLASLt`) or Vulkan (`v03_any_sparse2of4_int4_gemm_f32`)
    /// and accumulate into `c_acc`.
    ///
    /// Used by: `Lsi4Runtime::try_exec_v3_tier_on_gpu`.
    /// Calls: `HipBackend::launch_any_sparse2of4_int4_gemm_f32`,
    /// `VulkanBackend::v03_any_sparse2of4_int4_gemm_f32`.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_sparse2of4_int4_gpu(
        &self,
        ms_arr: &[u32],
        nib_arr: &[u32],
        sc_arr: &[f32],
        block_tiers: &[u8],
        x_f32: &[f32],
        c_acc: &mut [f32],
        tensor_scale_secondary: f32,
        m: usize,
        n: usize,
        k: usize,
        active_tier: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let bt_pad = ((block_tiers.len() + 3) / 4) * 4;
        let mut bt = vec![0u8; bt_pad];
        bt[..block_tiers.len()].copy_from_slice(block_tiers);
        if self.active_backend == LSI4_BACKEND_HIP {
            if let Some(hip) = self.hip.as_ref() {
                let b_ms = hip.alloc_bytes(ms_arr.len() * 4)?;
                hip.upload_bytes_async(b_ms.as_raw_ptr(), bytemuck::cast_slice(ms_arr), hip_stream)?;
                let b_nb = hip.alloc_bytes(nib_arr.len() * 4)?;
                hip.upload_bytes_async(
                    b_nb.as_raw_ptr(),
                    bytemuck::cast_slice(nib_arr),
                    hip_stream,
                )?;
                let b_sc = hip.alloc_bytes(sc_arr.len() * 4)?;
                hip.upload_bytes_async(b_sc.as_raw_ptr(), bytemuck::cast_slice(sc_arr), hip_stream)?;
                let b_bt = hip.alloc_bytes(bt.len().max(4))?;
                hip.upload_bytes_async(b_bt.as_raw_ptr(), &bt, hip_stream)?;
                let b_x = hip.alloc_bytes(n * k * 4)?;
                hip.upload_bytes_async(
                    b_x.as_raw_ptr(),
                    bytemuck::cast_slice(&x_f32[..n * k]),
                    hip_stream,
                )?;
                let b_c = hip.alloc_bytes(m * n * 4)?;
                hip.upload_bytes_async(b_c.as_raw_ptr(), bytemuck::cast_slice(c_acc), hip_stream)?;
                hip.launch_any_sparse2of4_int4_gemm_f32(
                    b_ms.as_raw_ptr(),
                    b_nb.as_raw_ptr(),
                    b_sc.as_raw_ptr(),
                    b_bt.as_raw_ptr(),
                    b_x.as_raw_ptr(),
                    b_c.as_raw_ptr(),
                    tensor_scale_secondary,
                    m as u32,
                    n as u32,
                    k as u32,
                    LSI4_DTYPE_F32 as u32,
                    LSI4_DTYPE_F32 as u32,
                    active_tier,
                    1,
                    hip_stream,
                )?;
                hip.download_bytes_async(
                    bytemuck::cast_slice_mut(c_acc),
                    b_c.as_raw_ptr(),
                    hip_stream,
                )?;
                if !hip_stream.is_null() {
                    hip.stream_synchronize(hip_stream)?;
                } else {
                    hip.device_synchronize()?;
                }
                return Ok(());
            }
        }
        if let Some(vk) = self.vulkan.as_ref() {
            if !vk.has_v03_linear_shaders() {
                return Err("Vulkan SPIR-V compute shaders not loaded yet".to_string());
            }
            let b_ms = vk.create_ro_bytes_padded("t1_ms", bytemuck::cast_slice(ms_arr))?;
            let b_nb = vk.create_ro_bytes_padded("t1_nb", bytemuck::cast_slice(nib_arr))?;
            let b_sc = vk.create_ro_bytes_padded("t1_sc", bytemuck::cast_slice(sc_arr))?;
            let b_bt = vk.create_ro_bytes_padded("t1_bt", &bt)?;
            let b_x = vk.create_ro_bytes_padded("t1_x", bytemuck::cast_slice(&x_f32[..n * k]))?;
            let b_c_rw = vk.create_rw_zero_buf("t1_c_rw", m * n * 4)?;
            let mut tmp = vec![0.0f32; m * n];
            vk.v03_any_sparse2of4_int4_gemm_f32(
                &b_ms,
                &b_nb,
                Some(&b_sc),
                Some(&b_bt),
                &b_x,
                &b_c_rw,
                tensor_scale_secondary,
                m as u32,
                n as u32,
                k as u32,
                LSI4_DTYPE_F32 as u32,
                LSI4_DTYPE_F32 as u32,
                active_tier,
                0,
            )?;
            vk.readback_into(&b_c_rw, &mut tmp)?;
            for i in 0..c_acc.len() {
                c_acc[i] += tmp[i];
            }
        }
        Ok(())
    }

    /// Dispatch a single-slice or dual-slice `INT4` plane onto HIP (`launch_any_dual_int4_gemm_f32`,
    /// unpacking via `lsi4_{rdna4,cdna}_dequant_tier_to_f32` into `hipBLASLt`) or Vulkan
    /// (`v03_any_dual_int4_gemm_f32`) and accumulate into `c_acc`.
    ///
    /// Used by: `Lsi4Runtime::try_exec_v3_tier_on_gpu`.
    /// Calls: `HipBackend::launch_any_dual_int4_gemm_f32`,
    /// `VulkanBackend::v03_any_dual_int4_gemm_f32`.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_dual_int4_gpu(
        &self,
        w_hi: &[u8],
        w_lo: Option<&[u8]>,
        sc_arr: &[f32],
        block_tiers: &[u8],
        x_f32: &[f32],
        c_acc: &mut [f32],
        tensor_scale_secondary: f32,
        m: usize,
        n: usize,
        k: usize,
        variant: u32,
        active_tier: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let bt_pad = ((block_tiers.len() + 3) / 4) * 4;
        let mut bt = vec![0u8; bt_pad];
        bt[..block_tiers.len()].copy_from_slice(block_tiers);
        if self.active_backend == LSI4_BACKEND_HIP {
            if let Some(hip) = self.hip.as_ref() {
                let b_hi = hip.alloc_bytes(w_hi.len().max(4))?;
                hip.upload_bytes_async(b_hi.as_raw_ptr(), w_hi, hip_stream)?;
                let b_lo = w_lo
                    .map(|l| -> Result<HipBuffer<u8>, String> {
                        let b = hip.alloc_bytes(l.len().max(4))?;
                        hip.upload_bytes_async(b.as_raw_ptr(), l, hip_stream)?;
                        Ok(b)
                    })
                    .transpose()?;
                let b_sc = hip.alloc_bytes(sc_arr.len() * 4)?;
                hip.upload_bytes_async(b_sc.as_raw_ptr(), bytemuck::cast_slice(sc_arr), hip_stream)?;
                let b_bt = hip.alloc_bytes(bt.len().max(4))?;
                hip.upload_bytes_async(b_bt.as_raw_ptr(), &bt, hip_stream)?;
                let b_x = hip.alloc_bytes(n * k * 4)?;
                hip.upload_bytes_async(
                    b_x.as_raw_ptr(),
                    bytemuck::cast_slice(&x_f32[..n * k]),
                    hip_stream,
                )?;
                let b_c = hip.alloc_bytes(m * n * 4)?;
                hip.upload_bytes_async(b_c.as_raw_ptr(), bytemuck::cast_slice(c_acc), hip_stream)?;
                hip.launch_any_dual_int4_gemm_f32(
                    b_hi.as_raw_ptr(),
                    b_lo.as_ref()
                        .map(|b| b.as_raw_ptr() as *const c_void)
                        .unwrap_or(std::ptr::null()),
                    b_sc.as_raw_ptr(),
                    b_bt.as_raw_ptr(),
                    b_x.as_raw_ptr(),
                    b_c.as_raw_ptr(),
                    tensor_scale_secondary,
                    m as u32,
                    n as u32,
                    k as u32,
                    LSI4_DTYPE_F32 as u32,
                    LSI4_DTYPE_F32 as u32,
                    variant,
                    active_tier,
                    1,
                    hip_stream,
                )?;
                hip.download_bytes_async(
                    bytemuck::cast_slice_mut(c_acc),
                    b_c.as_raw_ptr(),
                    hip_stream,
                )?;
                if !hip_stream.is_null() {
                    hip.stream_synchronize(hip_stream)?;
                } else {
                    hip.device_synchronize()?;
                }
                return Ok(());
            }
        }
        if let Some(vk) = self.vulkan.as_ref() {
            if !vk.has_v03_linear_shaders() {
                return Err("Vulkan SPIR-V compute shaders not loaded yet".to_string());
            }
            let b_hi = vk.create_ro_bytes_padded("d4_hi", w_hi)?;
            let b_lo = w_lo
                .map(|l| vk.create_ro_bytes_padded("d4_lo", l))
                .transpose()?;
            let b_sc = vk.create_ro_bytes_padded("d4_sc", bytemuck::cast_slice(sc_arr))?;
            let b_bt = vk.create_ro_bytes_padded("d4_bt", &bt)?;
            let b_x = vk.create_ro_bytes_padded("d4_x", bytemuck::cast_slice(&x_f32[..n * k]))?;
            let b_c = vk.create_rw_zero_buf("d4_c", m * n * 4)?;
            vk.v03_any_dual_int4_gemm_f32(
                &b_hi,
                b_lo.as_ref(),
                Some(&b_sc),
                Some(&b_bt),
                &b_x,
                &b_c,
                tensor_scale_secondary,
                m as u32,
                n as u32,
                k as u32,
                LSI4_DTYPE_F32 as u32,
                LSI4_DTYPE_F32 as u32,
                variant,
                active_tier,
                0,
            )?;
            let mut tmp = vec![0.0f32; m * n];
            vk.readback_into(&b_c, &mut tmp)?;
            for i in 0..c_acc.len() {
                c_acc[i] += tmp[i];
            }
        }
        Ok(())
    }

    /// Unpack a `block64` unswizzled `T1..T4` `INT4` plane into `block16` GPU buffers and dispatch
    /// onto HIP or Vulkan (`dispatch_sparse2of4_int4_gpu` / `dispatch_dual_int4_gpu`).
    ///
    /// Used by: `Lsi4Runtime::exec_v3_single_payload_f32`.
    /// Calls: `unpack_indexed_plane_local`, `Lsi4Runtime::dispatch_sparse2of4_int4_gpu`,
    /// `Lsi4Runtime::dispatch_dual_int4_gpu`.
    #[allow(clippy::too_many_arguments)]
    fn try_exec_v3_tier_on_gpu(
        &self,
        e: &V3PlaneEntry,
        pslice: &[u8],
        m_rows: usize,
        n: usize,
        k: usize,
        tensor_scale_secondary: f32,
        x_f32_slice: &[f32],
        c_acc: &mut [f32],
        hip_stream: *mut c_void,
    ) -> Result<bool, String> {
        if k % 64 != 0 || m_rows == 0 {
            return Ok(false);
        }
        if self.active_backend == LSI4_BACKEND_VULKAN
            && !self
                .vulkan
                .as_ref()
                .is_some_and(VulkanBackend::has_v03_linear_shaders)
        {
            return Ok(false);
        }
        let num_b64_per_row = k / 64;
        let num_b16_per_row = k / 16;
        let total_b64 = m_rows * num_b64_per_row;
        let total_b16 = m_rows * num_b16_per_row;

        let is_indexed = (e.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) != 0;
        let mut block_tiers = vec![0u8; total_b16];
        let mut active_tier_id = e.tier_id as u32;

        let mut items: Vec<(usize, &[u8])> = Vec::new();
        if is_indexed {
            let (count, fixed_stride, idx_slice, bodies, offsets_opt) =
                unpack_indexed_plane_local(pslice)?;
            if count == 0 {
                return Ok(true);
            }
            items.reserve(count);
            for i in 0..count {
                let blk_id = read_u32_le(idx_slice, i) as usize;
                if blk_id >= total_b64 {
                    continue;
                }
                let body = if fixed_stride > 0 {
                    &bodies[i * fixed_stride..(i + 1) * fixed_stride]
                } else {
                    let offs = offsets_opt.unwrap();
                    let s = read_u32_le(offs, i) as usize;
                    let en = read_u32_le(offs, i + 1) as usize;
                    &bodies[s..en]
                };
                items.push((blk_id, body));
            }
        } else {
            let stride = pslice.len() / total_b64.max(1);
            items.reserve(total_b64);
            for blk_id in 0..total_b64 {
                items.push((blk_id, &pslice[blk_id * stride..(blk_id + 1) * stride]));
            }
        }

        if e.encoding == ENC_SPARSE_2OF4 && e.elem_dtype != LSI4_DTYPE_NVFP4 {
            let mut ms_arr = vec![0u32; total_b16];
            let mut nib_arr = vec![0u32; total_b16 * 2];
            let mut sc_arr = vec![0.0f32; total_b16];
            for (blk64, body) in &items {
                if body.len() != 28 {
                    return Ok(false);
                }
                let sc = f32::from_bits(read_u32_le(body, 0));
                let sels = &body[4..12];
                let vals = &body[12..28];
                for sb in 0..4 {
                    let b16 = blk64 * 4 + sb;
                    block_tiers[b16] = e.tier_id;
                    sc_arr[b16] = sc;
                    let mut mq_bits = 0u32;
                    let mut sel16 = 0u32;
                    for q in 0..4 {
                        let qi = sb * 4 + q;
                        let sb_byte = sels[qi >> 1];
                        let s4 = if (qi & 1) == 0 {
                            sb_byte & 0xF
                        } else {
                            sb_byte >> 4
                        };
                        if (s4 & 3) != ((s4 >> 2) & 3) {
                            mq_bits |= 1u32 << (2 * q);
                        }
                        sel16 |= (s4 as u32) << (4 * q);
                    }
                    ms_arr[b16] = mq_bits | (sel16 << 8);
                    nib_arr[b16 * 2] =
                        u32::from_le_bytes(vals[sb * 4..sb * 4 + 4].try_into().unwrap());
                }
            }
            self.dispatch_sparse2of4_int4_gpu(
                &ms_arr,
                &nib_arr,
                &sc_arr,
                &block_tiers,
                x_f32_slice,
                c_acc,
                tensor_scale_secondary,
                m_rows,
                n,
                k,
                active_tier_id,
                hip_stream,
            )?;
            return Ok(true);
        }

        if matches!(
            e.encoding,
            ENC_H64_SLICE1_INT4 | ENC_MIXED_S4_U4 | ENC_BALANCED_DUAL_S4
        ) && e.elem_dtype != LSI4_DTYPE_NVFP4
        {
            let variant = match e.encoding {
                ENC_H64_SLICE1_INT4 => 4u32,
                ENC_MIXED_S4_U4 => 1u32,
                ENC_BALANCED_DUAL_S4 => 2u32,
                _ => return Ok(false),
            };
            let mut w_hi = vec![0u8; (m_rows * k).div_ceil(2)];
            let mut w_lo = if variant != 4 {
                vec![0u8; (m_rows * k).div_ceil(2)]
            } else {
                Vec::new()
            };
            let mut sc_arr = vec![0.0f32; total_b16];
            for (blk64, body) in &items {
                let sc = f32::from_bits(read_u32_le(body, 0));
                for sb in 0..4 {
                    block_tiers[blk64 * 4 + sb] = e.tier_id;
                    sc_arr[blk64 * 4 + sb] = sc;
                }
                let boff = blk64 * 32;
                w_hi[boff..boff + 32].copy_from_slice(&body[4..36]);
                if variant != 4 {
                    w_lo[boff..boff + 32].copy_from_slice(&body[36..68]);
                }
            }
            self.dispatch_dual_int4_gpu(
                &w_hi,
                if variant != 4 { Some(&w_lo) } else { None },
                &sc_arr,
                &block_tiers,
                x_f32_slice,
                c_acc,
                tensor_scale_secondary,
                m_rows,
                n,
                k,
                variant,
                active_tier_id,
                hip_stream,
            )?;
            return Ok(true);
        }

        if e.encoding == ENC_FINE_SLICE_2OF4 {
            let mut w_hi = vec![0u8; (m_rows * k).div_ceil(2)];
            let mut sc_hi = vec![0.0f32; total_b16];
            let mut ms_arr = vec![0u32; total_b16];
            let mut nib_arr = vec![0u32; total_b16 * 2];
            let mut sc_lo = vec![0.0f32; total_b16];
            active_tier_id = e.tier_id as u32;
            for (blk64, body) in &items {
                if body.len() != 60 {
                    return Ok(false);
                }
                let s_hi_u16 = u16::from_le_bytes([body[0], body[1]]);
                let s_lo_u16 = u16::from_le_bytes([body[2], body[3]]);
                let s_hi = f32::from_bits((s_hi_u16 as u32) << 16);
                let s_lo = f32::from_bits((s_lo_u16 as u32) << 16);
                w_hi[blk64 * 32..blk64 * 32 + 32].copy_from_slice(&body[4..36]);
                let sels = &body[36..44];
                let lo24 = &body[44..60];
                for sb in 0..4 {
                    let b16 = blk64 * 4 + sb;
                    block_tiers[b16] = e.tier_id;
                    sc_hi[b16] = s_hi;
                    sc_lo[b16] = s_lo;
                    let mut mq_bits = 0u32;
                    let mut sel16 = 0u32;
                    for q in 0..4 {
                        let qi = sb * 4 + q;
                        let sb_byte = sels[qi >> 1];
                        let s4 = if (qi & 1) == 0 {
                            sb_byte & 0xF
                        } else {
                            sb_byte >> 4
                        };
                        if (s4 & 3) != ((s4 >> 2) & 3) {
                            mq_bits |= 1u32 << (2 * q);
                        }
                        sel16 |= (s4 as u32) << (4 * q);
                    }
                    ms_arr[b16] = mq_bits | (sel16 << 8);
                    nib_arr[b16 * 2] =
                        u32::from_le_bytes(lo24[sb * 4..sb * 4 + 4].try_into().unwrap());
                }
            }
            self.dispatch_dual_int4_gpu(
                &w_hi,
                None,
                &sc_hi,
                &block_tiers,
                x_f32_slice,
                c_acc,
                tensor_scale_secondary,
                m_rows,
                n,
                k,
                4,
                active_tier_id,
                hip_stream,
            )?;
            self.dispatch_sparse2of4_int4_gpu(
                &ms_arr,
                &nib_arr,
                &sc_lo,
                &block_tiers,
                x_f32_slice,
                c_acc,
                tensor_scale_secondary,
                m_rows,
                n,
                k,
                active_tier_id,
                hip_stream,
            )?;
            return Ok(true);
        }

        Ok(false)
    }

    /// Build Compressed Sparse Row (`CSR`) `(row_off, col_k, vals)` arrays from an 8-byte-record
    /// `ENC_BLOCK_CSR_PATCH` plane and accumulate onto `c_acc` via HIP (`launch_csr_patch_gemm_f32`) or CPU.
    ///
    /// Used by: `Lsi4Runtime::exec_v3_single_payload_f32`.
    /// Calls: `HipBackend::launch_csr_patch_gemm_f32`, `cpu_csr_patch_gemm_f32`.
    #[allow(clippy::too_many_arguments)]
    fn exec_csr_plane_f32(
        &self,
        pslice: &[u8],
        elem_dtype: u8,
        x_f32_col: &[f32],
        c_acc: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        is_block64: bool,
        row_filter: Option<&[bool]>,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let entry_count = csr_patch_record_count(pslice, elem_dtype)?;
        if entry_count == 0 {
            return Ok(());
        }
        let mut counts = vec![0u32; m];
        let _ = is_block64;
        for i in 0..entry_count {
            let (e_idx, _, _) = decode_csr_patch_record_f64(pslice, i, elem_dtype);
            let rg = e_idx / k;
            if rg < m && row_filter.map(|f| f[rg]).unwrap_or(true) {
                counts[rg] += 1;
            }
        }
        let mut row_off = vec![0u32; m + 1];
        for r in 0..m {
            row_off[r + 1] = row_off[r] + counts[r];
        }
        let nnz = row_off[m] as usize;
        if nnz == 0 {
            return Ok(());
        }
        let mut write_pos = row_off[..m].to_vec();
        let mut col_k = vec![0u32; nnz];
        let mut vals = vec![0.0f32; nnz];
        for i in 0..entry_count {
            let (e_idx, val_f64, _) = decode_csr_patch_record_f64(pslice, i, elem_dtype);
            let rg = e_idx / k;
            let kg = e_idx % k;
            if rg < m && row_filter.map(|f| f[rg]).unwrap_or(true) {
                let pos = write_pos[rg] as usize;
                write_pos[rg] += 1;
                col_k[pos] = kg as u32;
                vals[pos] = val_f64 as f32;
            }
        }

        if self.active_backend == LSI4_BACKEND_HIP && row_filter.is_none() {
            if let Some(hip) = self.hip.as_ref() {
                let b_ro = hip.alloc_bytes((m + 1) * 4)?;
                hip.upload_bytes_async(b_ro.as_raw_ptr(), bytemuck::cast_slice(&row_off), hip_stream)?;
                let b_ck = hip.alloc_bytes(nnz * 4)?;
                hip.upload_bytes_async(b_ck.as_raw_ptr(), bytemuck::cast_slice(&col_k), hip_stream)?;
                let b_v = hip.alloc_bytes(nnz * 4)?;
                hip.upload_bytes_async(b_v.as_raw_ptr(), bytemuck::cast_slice(&vals), hip_stream)?;
                let b_x = hip.alloc_bytes(n * k * 4)?;
                hip.upload_bytes_async(
                    b_x.as_raw_ptr(),
                    bytemuck::cast_slice(&x_f32_col[..n * k]),
                    hip_stream,
                )?;
                let b_c = hip.alloc_bytes(m * n * 4)?;
                hip.upload_bytes_async(b_c.as_raw_ptr(), bytemuck::cast_slice(c_acc), hip_stream)?;
                hip.launch_csr_patch_gemm_f32(
                    b_ro.as_raw_ptr(),
                    b_ck.as_raw_ptr(),
                    b_v.as_raw_ptr(),
                    b_x.as_raw_ptr(),
                    b_c.as_raw_ptr(),
                    m as u32,
                    n as u32,
                    k as u32,
                    LSI4_DTYPE_F32 as u32,
                    hip_stream,
                )?;
                hip.download_bytes_async(
                    bytemuck::cast_slice_mut(c_acc),
                    b_c.as_raw_ptr(),
                    hip_stream,
                )?;
                if !hip_stream.is_null() {
                    hip.stream_synchronize(hip_stream)?;
                } else {
                    hip.device_synchronize()?;
                }
                return Ok(());
            }
        }
        let x_bytes: &[u8] = bytemuck::cast_slice(&x_f32_col[..n * k]);
        cpu_csr_patch_gemm_f32(
            &row_off,
            &col_k,
            &vals,
            x_bytes,
            c_acc,
            m,
            n,
            k,
            LSI4_DTYPE_F32,
        );
        Ok(())
    }

    /// Compute the shared online 64-point Walsh-Hadamard (`H_64`) activation transform once across
    /// `n` tokens (`[n, ceil(k/64)*64]`) on HIP, Vulkan, or CPU (`AVX-512` / scalar).
    ///
    /// Used by: `Lsi4Runtime::exec_linear_general_bytes` and `funnel_executor::exec_lm_head_funnel_desc`.
    /// Calls: `HipBackend::launch_h64_act_transform_f32`, `VulkanBackend::v03_h64_act_transform_f32`,
    /// `cpu_h64_act_transform_f32`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compute_shared_h64_act_f32(
        &self,
        x_h: &[u8],
        sign_mask: Option<&[u8]>,
        sign_seed_u64: u64,
        n: usize,
        k: usize,
        act_d: u8,
        transform_kind: u8,
        hip_stream: *mut c_void,
    ) -> Result<Vec<f32>, String> {
        let k_stride = k.div_ceil(64) * 64;
        if self.active_backend == LSI4_BACKEND_HIP
            && matches!(act_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
        {
            if let Some(hip) = self.hip.as_ref() {
                let bx = hip.alloc_bytes(x_h.len().max(4))?;
                hip.upload_bytes_async(bx.as_raw_ptr(), x_h, hip_stream)?;
                let mut owned_sm: Option<HipBuffer<u8>> = None;
                let sm_ptr = if let Some(sm) = sign_mask {
                    let b = hip.alloc_bytes(sm.len().max(4))?;
                    hip.upload_bytes_async(b.as_raw_ptr(), sm, hip_stream)?;
                    let p = b.as_raw_ptr() as *const c_void;
                    owned_sm = Some(b);
                    p
                } else {
                    std::ptr::null()
                };
                let bo = hip.alloc_bytes(n * k_stride * 4)?;
                hip.launch_h64_act_transform_f32(
                    bx.as_raw_ptr(),
                    sm_ptr,
                    sign_seed_u64,
                    bo.as_raw_ptr(),
                    n as u32,
                    k as u32,
                    k_stride as u32,
                    act_d as u32,
                    transform_kind as u32,
                    hip_stream,
                )?;
                let mut out = vec![0.0f32; n * k_stride];
                let out_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut out);
                hip.download_bytes_async(out_bytes, bo.as_raw_ptr(), hip_stream)?;
                if !hip_stream.is_null() {
                    hip.stream_synchronize(hip_stream)?;
                } else {
                    hip.device_synchronize()?;
                }
                drop(owned_sm);
                return Ok(out);
            }
        }
        if self.active_backend == LSI4_BACKEND_VULKAN
            && matches!(act_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
        {
            if let Some(vk) = self.vulkan.as_ref() {
                if vk.has_v03_linear_shaders() {
                    let bx = vk.create_ro_bytes_padded("v03_h64_x", x_h)?;
                    let bsm = sign_mask
                        .map(|s| vk.create_ro_bytes_padded("v03_h64_sm", s))
                        .transpose()?;
                    let bo = vk.create_rw_zero_buf("v03_h64_out", n * k_stride * 4)?;
                    vk.v03_h64_act_transform_f32(
                        &bx,
                        bsm.as_ref(),
                        sign_seed_u64,
                        &bo,
                        n as u32,
                        k as u32,
                        k_stride as u32,
                        act_d as u32,
                        transform_kind as u32,
                    )?;
                    let mut out = vec![0.0f32; n * k_stride];
                    vk.readback_into(&bo, &mut out)?;
                    return Ok(out);
                }
            }
        }
        Ok(cpu_h64_act_transform_f32(
            x_h,
            sign_mask,
            sign_seed_u64,
            n,
            k,
            k_stride,
            act_d,
            transform_kind,
        ))
    }

    /// Evaluate a raw passthrough weight chunk on CPU (`cpu_any_float_gemm_f32`,
    /// `exec_float_block2d_exact_f64`, or `cpu_any_int_fp4_gemm_f32`), accumulating into `c_acc`.
    ///
    /// Used by: `Lsi4Runtime::exec_linear_general_bytes` and `Lsi4Runtime::exec_v3_single_payload_f32`.
    /// Calls: `read_ptr_to_host`, `exec_float_block2d_exact_f64`, `cpu_any_float_gemm_f32`,
    /// `cpu_any_int_fp4_gemm_f32`.
    #[allow(clippy::too_many_arguments)]
    fn exec_raw_passthrough_chunk_f32(
        &self,
        desc: &TensorRuntimeDesc,
        planes: &[u8],
        aux: &ResolvedAux,
        x_h: &[u8],
        c_acc: &mut [f32],
        act_d: u8,
        m_total: usize,
        _row_offset: usize,
        n: usize,
        k: usize,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let mut x_promoted_f32: Vec<u8> = Vec::new();
        let (x_eff, act_eff): (&[u8], u8) = if matches!(act_d, LSI4_DTYPE_I8 | LSI4_DTYPE_U8) {
            x_promoted_f32.reserve(n * k * 4);
            for i in 0..(n * k) {
                let b = x_h.get(i).copied().unwrap_or(0);
                let v = if act_d == LSI4_DTYPE_I8 {
                    (b as i8) as f32
                } else {
                    b as f32
                };
                x_promoted_f32.extend_from_slice(&v.to_le_bytes());
            }
            (&x_promoted_f32, LSI4_DTYPE_F32)
        } else {
            (x_h, act_d)
        };
        let hip_ref = self.hip.as_ref();
        let vk_ref = self.vulkan.as_ref();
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
        let d = desc.native_dtype;
        if matches!(d, LSI4_DTYPE_F8_E5M2..=LSI4_DTYPE_F64) {
            if aux.block_n != aux.block_k && aux.scale_mode == COMP_SCALE_BLOCK2D_INV {
                let mut c64 = vec![0.0f64; m_total * n];
                exec_float_block2d_exact_f64(
                    planes,
                    scale_h.as_deref(),
                    x_eff,
                    &mut c64,
                    aux.tensor_scale_secondary_f64,
                    m_total,
                    n,
                    k,
                    d,
                    act_eff,
                    aux.scale_dtype,
                    aux.block_n,
                    aux.block_k,
                    aux.scale_cols,
                );
                for i in 0..(m_total * n) {
                    c_acc[i] += c64[i] as f32;
                }
            } else {
                cpu_any_float_gemm_f32(
                    planes,
                    scale_h.as_deref(),
                    None,
                    x_eff,
                    c_acc,
                    aux.tensor_scale_secondary,
                    m_total,
                    n,
                    k,
                    d,
                    act_eff,
                    aux.scale_dtype,
                    aux.scale_mode,
                    aux.group_size,
                    aux.scale_cols,
                    None,
                    true,
                );
            }
            return Ok(());
        }

        let qz_h = if !aux.qzeros_ptr.is_null() {
            Some(read_ptr_to_host_with_vk(
                aux.qzeros_ptr,
                aux.qzeros_len_bytes,
                aux.qzeros_loc,
                hip_ref,
                vk_ref,
                hip_stream,
            )?)
        } else {
            None
        };
        let gi_h = if !aux.g_idx_ptr.is_null() {
            Some(read_ptr_to_host_with_vk(
                aux.g_idx_ptr,
                aux.g_idx_len_bytes,
                aux.g_idx_loc,
                hip_ref,
                vk_ref,
                hip_stream,
            )?)
        } else {
            None
        };
        let gi_u32: Option<Vec<u32>> = gi_h.map(|b| (0..k).map(|i| read_u32_le(&b, i)).collect());
        cpu_any_int_fp4_gemm_f32(
            planes,
            scale_h.as_deref(),
            qz_h.as_deref(),
            gi_u32.as_deref(),
            None,
            x_eff,
            c_acc,
            aux.tensor_scale_secondary,
            m_total,
            n,
            k,
            d,
            act_eff,
            aux.scale_dtype,
            aux.zero_dtype,
            aux.scale_mode,
            aux.group_size,
            aux.scale_cols,
            None,
            true,
            aux.gptq_v1_plus_one,
            aux.gptq_k_major,
        );
        Ok(())
    }

    /// Execute a single V3 payload in `f32`, returning `Ok(true)` if companion `qzeros` were applied inline
    /// (for example via `cpu_vnni_swizzled_v3_linear_exec_with_companions`) or `Ok(false)` if a bilinear `qzeros` post-pass is needed.
    ///
    /// Used by: `Lsi4Runtime::exec_linear_general_bytes`.
    /// Calls: `Lsi4Runtime::exec_raw_passthrough_chunk_f32`, `build_cpu_vnni_companion_spec`,
    /// `cpu_vnni_swizzled_v3_linear_exec_with_companions`, `Lsi4Runtime::exec_csr_plane_f32`,
    /// `Lsi4Runtime::try_exec_v3_tier_on_gpu`, `eval_v3_plane_cpu_f32`.
    #[allow(clippy::too_many_arguments)]
    fn exec_v3_single_payload_f32(
        &self,
        desc: &TensorRuntimeDesc,
        payload: &[u8],
        aux: &ResolvedAux,
        aux_comp: &AuxCompanionHost<'_>,
        x_nat_bytes: &[u8],
        x_h64_f32: Option<&[f32]>,
        c_acc: &mut [f32],
        act_d: u8,
        m_rows: usize,
        row_offset: usize,
        n: usize,
        k: usize,
        row_filter: Option<&[bool]>,
        hip_stream: *mut c_void,
    ) -> Result<bool, String> {
        let (hdr, entries) = parse_v3_payload_directory_slice(payload)?;
        let mask = self.effective_mask_for_desc(desc);
        let blk_size = hdr.block_size.max(16) as usize;
        let m_global = (desc.m_rows.max(1) as usize) * (desc.num_experts.max(1) as usize);
        let has_comp = aux_comp.has_companions();
        let x_nat_f32: Vec<f32> = (0..(n * k))
            .map(|i| decode_float_elem_f32(x_nat_bytes, i, act_d))
            .collect();

        if entries.len() == 1
            && entries[0].encoding == ENC_PASSTHROUGH
            && (entries[0].plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0
            && !has_comp
            && row_offset == 0
            && row_filter.is_none()
        {
            let pslice = v3_plane_slice(payload, &entries[0])?;
            self.exec_raw_passthrough_chunk_f32(
                desc,
                pslice,
                aux,
                x_nat_bytes,
                c_acc,
                act_d,
                m_rows,
                0,
                n,
                k,
                hip_stream,
            )?;
            return Ok(true);
        }

        let has_v2_compat = entries.iter().any(|e| e.encoding == ENC_LEGACY_CASCADE_V2_COMPAT);
        let has_split3_pair = entries.iter().any(|e| e.encoding == ENC_SPLIT3_BF16);
        let can_use_vulkan_plane = self.active_backend == LSI4_BACKEND_VULKAN
            && blk_size == 64
            && !has_comp
            && !has_split3_pair
            && row_offset == 0
            && row_filter.is_none()
            && entries
                .iter()
                .all(|e| tier_entry_allowed_under_mask(e, desc.native_dtype, mask));

        let has_plane_b = payload_has_split3_plane_b(payload);
        if has_plane_b && blk_size == 64 {
            let x_nat_f64: Vec<f64> = (0..(n * k))
                .map(|i| decode_float_elem_f64(x_nat_bytes, i, act_d))
                .collect();
            let mut tmp_f64 = vec![0.0f64; m_rows * n];
            eval_v3_payload_cpu_parallel_f64(
                desc,
                payload,
                true,
                true,
                m_rows,
                0,
                m_rows,
                m_global.max(m_rows),
                n,
                k,
                &x_nat_f64,
                aux_comp,
                true,
                row_filter,
                &mut tmp_f64,
            )?;
            for i in 0..(m_rows * n) {
                c_acc[i] += tmp_f64[i] as f32;
            }
            return Ok(true);
        }

        if !can_use_vulkan_plane
            && !has_v2_compat
            && !has_plane_b
            && row_offset == 0
            && m_rows == m_global
        {
            let mut comp = build_cpu_vnni_companion_spec(aux, aux_comp, None);
            comp.post_scale_f32_override = Some(1.0);
            comp.prec_out_dtype_override = Some(act_d);
            let mut tmp_f32 = vec![0.0f32; m_rows * n];
            cpu_vnni_swizzled_v3_linear_exec_with_companions(
                desc,
                payload,
                &comp,
                x_nat_bytes,
                None,
                bytemuck::cast_slice_mut(&mut tmp_f32),
                act_d,
                0,
                LSI4_DTYPE_F32,
                n,
                row_filter,
                false,
            )?;
            for i in 0..(m_rows * n) {
                c_acc[i] += tmp_f32[i];
            }
            return Ok(true);
        }

        for e in entries {
            if (e.plane_flags & PLANE_FLAG_SIDEBAND) != 0 || e.tier_id >= 0x80 {
                continue;
            }
            if e.tier_id == 0 {
                continue;
            }
            let pslice = v3_plane_slice(payload, e)?;
            let is_h64 = (e.plane_flags & PLANE_FLAG_H64) != 0;
            let tier_allowed = tier_entry_allowed_under_mask(e, desc.native_dtype, mask);

            if (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0
                && e.encoding == ENC_BLOCK_CSR_PATCH
                && !has_comp
                && row_offset == 0
            {
                let x_src = if is_h64 {
                    x_h64_f32.unwrap_or(&x_nat_f32)
                } else {
                    &x_nat_f32
                };
                self.exec_csr_plane_f32(
                    pslice,
                    e.elem_dtype,
                    x_src,
                    c_acc,
                    m_rows,
                    n,
                    k,
                    blk_size == 64,
                    row_filter,
                    hip_stream,
                )?;
                continue;
            }

            let is_indexed = (e.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) != 0;
            if blk_size == 64
                && tier_allowed
                && !has_comp
                && row_offset == 0
                && row_filter.is_none()
                && !is_h64
                && matches!(self.active_backend, LSI4_BACKEND_HIP | LSI4_BACKEND_VULKAN)
                && !is_indexed
                && e.encoding == ENC_PASSTHROUGH
            {
                self.exec_raw_passthrough_chunk_f32(
                    desc,
                    pslice,
                    aux,
                    x_nat_bytes,
                    c_acc,
                    act_d,
                    m_rows,
                    0,
                    n,
                    k,
                    hip_stream,
                )?;
                continue;
            }

            if blk_size == 64
                && tier_allowed
                && !has_comp
                && row_offset == 0
                && row_filter.is_none()
                && (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) == 0
                && matches!(self.active_backend, LSI4_BACKEND_HIP | LSI4_BACKEND_VULKAN)
                && matches!(
                    e.encoding,
                    ENC_SPARSE_2OF4
                        | ENC_H64_SLICE1_INT4
                        | ENC_FINE_SLICE_2OF4
                        | ENC_MIXED_S4_U4
                        | ENC_BALANCED_DUAL_S4
                )
            {
                let x_f32_slice = if is_h64 {
                    x_h64_f32.unwrap_or(&x_nat_f32)
                } else {
                    &x_nat_f32
                };
                let ok = self.try_exec_v3_tier_on_gpu(
                    e,
                    pslice,
                    m_rows,
                    n,
                    k,
                    aux.tensor_scale_secondary,
                    x_f32_slice,
                    c_acc,
                    hip_stream,
                )?;
                if ok {
                    continue;
                }
            }

            let x_f32_slice = if is_h64 {
                x_h64_f32.unwrap_or(&x_nat_f32)
            } else {
                &x_nat_f32
            };
            let x_stride_k = if is_h64 && x_h64_f32.is_some() {
                k.div_ceil(64) * 64
            } else {
                k
            };
            eval_v3_plane_cpu_f32(
                desc,
                e,
                pslice,
                blk_size,
                m_rows,
                row_offset,
                m_global,
                n,
                k,
                x_f32_slice,
                x_stride_k,
                aux_comp,
                row_filter,
                c_acc,
            )?;
        }
        if let Some((_, meta_hdr, mslice)) = parse_gpu_exec_meta_from_payload(payload)? {
            if (meta_hdr.meta_flags_u32
                & (LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS | LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS))
                != 0
            {
                visit_dyadic_outliers_in_meta(&meta_hdr, mslice, |lr, kg, vf, is_nz| {
                    if !is_nz && lr < m_rows && kg < k {
                        let aux_rg = row_offset + lr;
                        if aux_rg < m_global && row_filter.map(|f| f[aux_rg]).unwrap_or(true) {
                            let val = (vf * aux_comp.scale_at(aux_rg, kg, m_global, k)) as f32;
                            for col_n in 0..n {
                                c_acc[col_n * m_rows + lr] += val * x_nat_f32[col_n * k + kg];
                            }
                        }
                    }
                })?;
            }
        }
        Ok(false)
    }

    /// Execute a general single- or multi-chunk linear projection on host byte slices (`0` dense
    /// `[M, K]` weight materialization), releasing chunk pages via `madvise_dontneed_slice`.
    ///
    /// Used by: `Lsi4Runtime::exec_linear_desc_tagged`.
    /// Calls: `Lsi4Runtime::exec_raw_passthrough_chunk_f32`, `build_cpu_vnni_companion_spec`,
    /// `cpu_vnni_swizzled_v3_linear_exec_with_companions`, `Lsi4Runtime::compute_shared_h64_act_f32`,
    /// `parse_multi_chunk_dir`, `Lsi4Runtime::exec_v3_single_payload_f32`, `cpu_epilogue_apply_f32`.
    #[allow(clippy::too_many_arguments)]
    fn exec_linear_general_bytes(
        &self,
        desc: &TensorRuntimeDesc,
        planes: &[u8],
        aux: &ResolvedAux,
        x_h: &[u8],
        out_bytes: &mut [u8],
        act_d: u8,
        out_d: u8,
        n: usize,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        let hip_ref = self.hip.as_ref();
        let vk_ref = self.vulkan.as_ref();

        let bias_h = if !aux.bias_ptr.is_null() {
            Some(read_ptr_to_host_with_vk(
                aux.bias_ptr,
                aux.bias_len_bytes,
                aux.bias_loc,
                hip_ref,
                vk_ref,
                hip_stream,
            )?)
        } else {
            None
        };

        let mut c_acc = vec![0.0f32; m * n];

        let expected_raw = if aux.gptq_k_major {
            (m * k).div_ceil(2)
        } else {
            dtype_byte_len(desc.native_dtype, m * k)
        };
        if Self::is_raw_passthrough_bytes(desc, planes, expected_raw) {
            self.exec_raw_passthrough_chunk_f32(
                desc, planes, aux, x_h, &mut c_acc, act_d, m, 0, n, k, hip_stream,
            )?;
            let bias_slice: Option<&[u8]> = bias_h.as_deref();
            cpu_epilogue_apply_f32(
                &c_acc,
                bias_slice,
                out_bytes,
                aux.post_scale_f32,
                m,
                n,
                aux.bias_dtype,
                out_d,
                true,
            );
            return Ok(());
        }

        let has_plane_b_any = if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0 {
            parse_multi_chunk_dir(planes).ok().is_some_and(|chunks| {
                chunks.into_iter().any(|(rel_off, byte_len, _)| {
                    rel_off + byte_len <= planes.len()
                        && payload_has_split3_plane_b(&planes[rel_off..rel_off + byte_len])
                })
            })
        } else {
            payload_has_split3_plane_b(planes)
        };
        if has_plane_b_any {
            return self.exec_linear_f64_host(
                desc, planes, aux, x_h, out_bytes, act_d, out_d, n, hip_stream,
            );
        }

        let aux_comp = AuxCompanionHost::load_with_vk(aux, k, hip_ref, vk_ref, hip_stream)?;
        let sign_mask_owned = self.extract_v3_sign_mask(planes);

        if self.active_backend != LSI4_BACKEND_VULKAN {
            let emb_bias = if bias_h.is_none() {
                self.extract_v3_bias_bytes(planes)
            } else {
                None
            };
            let (bs, bdt) = if let Some(ref b) = bias_h {
                (Some(b.as_ref()), aux.bias_dtype)
            } else if let Some((ref bvec, ebdt)) = emb_bias {
                if bvec.len() >= dtype_byte_len(ebdt, m) {
                    (Some(bvec.as_slice()), ebdt)
                } else {
                    (None, 0)
                }
            } else {
                (None, 0)
            };
            let comp =
                build_cpu_vnni_companion_spec(aux, &aux_comp, sign_mask_owned.as_deref());
            return cpu_vnni_swizzled_v3_linear_exec_with_companions(
                desc, planes, &comp, x_h, bs, out_bytes, act_d, bdt, out_d, n, None, false,
            );
        }
        let x_h64_f32 = if desc.transform_kind != 0
            || self.payload_has_h64(planes, (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0)
        {
            let tkind = if desc.transform_kind != 0 {
                desc.transform_kind
            } else {
                1
            };
            Some(self.compute_shared_h64_act_f32(
                x_h,
                sign_mask_owned.as_deref(),
                desc.sign_seed_u64,
                n,
                k,
                act_d,
                tkind,
                hip_stream,
            )?)
        } else {
            None
        };

        let mut all_handled_qzeros = true;
        if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0 {
            let chunks = parse_multi_chunk_dir(planes)?;
            let mut row_cursor = 0usize;
            for (rel_off, byte_len, orig_rows) in chunks {
                let end = rel_off + byte_len;
                if end > planes.len() {
                    return Err("multi-chunk offset out of bounds".to_string());
                }
                let chunk_pl = &planes[rel_off..end];
                let mut chunk_c = vec![0.0f32; orig_rows * n];
                let hq = self.exec_v3_single_payload_f32(
                    desc,
                    chunk_pl,
                    aux,
                    &aux_comp,
                    x_h,
                    x_h64_f32.as_deref(),
                    &mut chunk_c,
                    act_d,
                    orig_rows,
                    row_cursor,
                    n,
                    k,
                    None,
                    hip_stream,
                )?;
                all_handled_qzeros &= hq;
                for col_n in 0..n {
                    for lr in 0..orig_rows {
                        c_acc[col_n * m + row_cursor + lr] += chunk_c[col_n * orig_rows + lr];
                    }
                }
                madvise_dontneed_slice(chunk_pl);
                row_cursor += orig_rows;
            }
        } else {
            all_handled_qzeros = self.exec_v3_single_payload_f32(
                desc,
                planes,
                aux,
                &aux_comp,
                x_h,
                x_h64_f32.as_deref(),
                &mut c_acc,
                act_d,
                m,
                0,
                n,
                k,
                None,
                hip_stream,
            )?;
        }

        if !all_handled_qzeros && aux_comp.qzeros.is_some() && aux.zero_dtype != 0 {
            let x_nat_f32: Vec<f32> = (0..(n * k))
                .map(|i| decode_float_elem_f32(x_h, i, act_d))
                .collect();
            aux_comp.apply_v3_qzeros_bilinear_f32(&mut c_acc, m, n, k, &x_nat_f32);
        }

        let emb_bias = self.extract_v3_bias_bytes(planes);
        let bias_final: Option<(&[u8], u8)> = if let Some(ref b) = bias_h {
            Some((b.as_ref(), aux.bias_dtype))
        } else if let Some((bvec, bdt)) = emb_bias.as_ref() {
            let needed = dtype_byte_len(*bdt, m);
            if bvec.len() >= needed {
                Some((bvec.as_slice(), *bdt))
            } else {
                None
            }
        } else {
            None
        };
        let (bs, bdt) = bias_final.map(|(s, d)| (Some(s), d)).unwrap_or((None, 0));
        cpu_epilogue_apply_f32(
            &c_acc,
            bs,
            out_bytes,
            aux.post_scale_f32,
            m,
            n,
            bdt,
            out_d,
            true,
        );
        Ok(())
    }

    /// Execute a linear projection in full IEEE-754 double precision (`f64`) on host slices,
    /// preserving exact `F64` activations and outputs (`0` `f32` intermediate narrowing).
    ///
    /// Used by: `Lsi4Runtime::exec_linear_desc_tagged` and `moe_executor::exec_moe_grouped_desc`.
    /// Calls: `exec_float_block2d_exact_f64`, `cpu_any_float_gemm_f64`,
    /// `cpu_fp64_reference_any_dtype_gemm`, `parse_multi_chunk_dir`, `exec_v3_payload_direct_f64`,
    /// `cpu_epilogue_apply_f64`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_linear_f64_host(
        &self,
        desc: &TensorRuntimeDesc,
        planes: &[u8],
        aux: &ResolvedAux,
        x_h: &[u8],
        out_bytes: &mut [u8],
        act_d: u8,
        out_d: u8,
        n: usize,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        let hip_ref = self.hip.as_ref();
        let vk_ref = self.vulkan.as_ref();
        let bias_h = if !aux.bias_ptr.is_null() {
            Some(read_ptr_to_host_with_vk(
                aux.bias_ptr,
                aux.bias_len_bytes,
                aux.bias_loc,
                hip_ref,
                vk_ref,
                hip_stream,
            )?)
        } else {
            None
        };
        let sign_mask_owned = self.extract_v3_sign_mask(planes);
        let expected_raw = if aux.gptq_k_major {
            (m * k).div_ceil(2)
        } else {
            dtype_byte_len(desc.native_dtype, m * k)
        };
        let mut c_acc = vec![0.0f64; m * n];

        if Self::is_raw_passthrough_bytes(desc, planes, expected_raw) {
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
            if matches!(desc.native_dtype, LSI4_DTYPE_F8_E5M2..=LSI4_DTYPE_F64) {
                if aux.block_n != aux.block_k && aux.scale_mode == COMP_SCALE_BLOCK2D_INV {
                    exec_float_block2d_exact_f64(
                        planes,
                        scale_h.as_deref(),
                        x_h,
                        &mut c_acc,
                        aux.tensor_scale_secondary_f64,
                        m,
                        n,
                        k,
                        desc.native_dtype,
                        act_d,
                        aux.scale_dtype,
                        aux.block_n,
                        aux.block_k,
                        aux.scale_cols,
                    );
                } else {
                    cpu_any_float_gemm_f64(
                        planes,
                        scale_h.as_deref(),
                        None,
                        x_h,
                        &mut c_acc,
                        aux.tensor_scale_secondary_f64,
                        m,
                        n,
                        k,
                        desc.native_dtype,
                        act_d,
                        aux.scale_dtype,
                        aux.scale_mode,
                        aux.group_size,
                        aux.scale_cols,
                        None,
                        false,
                    );
                }
            } else {
                let qz_h = if !aux.qzeros_ptr.is_null() {
                    Some(read_ptr_to_host_with_vk(
                        aux.qzeros_ptr,
                        aux.qzeros_len_bytes,
                        aux.qzeros_loc,
                        hip_ref,
                        vk_ref,
                        hip_stream,
                    )?)
                } else {
                    None
                };
                let gi_h = if !aux.g_idx_ptr.is_null() {
                    Some(read_ptr_to_host_with_vk(
                        aux.g_idx_ptr,
                        aux.g_idx_len_bytes,
                        aux.g_idx_loc,
                        hip_ref,
                        vk_ref,
                        hip_stream,
                    )?)
                } else {
                    None
                };
                let gi_u32: Option<Vec<u32>> =
                    gi_h.map(|b| (0..k).map(|i| read_u32_le(&b, i)).collect());
                let c_ref = cpu_fp64_reference_any_dtype_gemm(
                    planes,
                    scale_h.as_deref(),
                    qz_h.as_deref(),
                    gi_u32.as_deref(),
                    None,
                    x_h,
                    aux.tensor_scale_secondary_f64,
                    1.0,
                    m,
                    n,
                    k,
                    desc.native_dtype,
                    act_d,
                    aux.scale_dtype,
                    aux.zero_dtype,
                    0,
                    aux.scale_mode,
                    aux.group_size,
                    aux.scale_cols,
                    aux.gptq_v1_plus_one,
                    aux.gptq_k_major,
                );
                c_acc.copy_from_slice(&c_ref);
            }
            cpu_epilogue_apply_f64(
                &c_acc,
                bias_h.as_deref(),
                out_bytes,
                aux.post_scale_f64,
                m,
                n,
                aux.bias_dtype,
                out_d,
                true,
            );
            return Ok(());
        }

        let tkind = if desc.transform_kind != 0 {
            desc.transform_kind
        } else {
            1
        };
        let x_h64 = if desc.transform_kind != 0
            || self.payload_has_h64(planes, (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0)
        {
            Some(cpu_h64_act_transform_f64(
                x_h,
                sign_mask_owned.as_deref(),
                desc.sign_seed_u64,
                n,
                k,
                k.div_ceil(64) * 64,
                act_d,
                tkind,
            ))
        } else {
            None
        };

        let x_nat: Vec<f64> = (0..(n * k))
            .map(|i| decode_float_elem_f64(x_h, i, act_d))
            .collect();
        let aux_comp = AuxCompanionHost::load_with_vk(aux, k, hip_ref, vk_ref, hip_stream)?;
        let mask = self.effective_mask_for_desc(desc);
        if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0 {
            let chunks = parse_multi_chunk_dir(planes)?;
            let mut row_cursor = 0usize;
            for (rel_off, blen, orig_rows) in chunks {
                let sub = &planes[rel_off..rel_off + blen];
                exec_v3_payload_direct_f64(
                    desc,
                    sub,
                    mask,
                    &x_nat,
                    x_h64.as_deref(),
                    &mut c_acc,
                    m,
                    orig_rows,
                    row_cursor,
                    n,
                    k,
                    &aux_comp,
                    None,
                )?;
                row_cursor += orig_rows;
            }
        } else {
            exec_v3_payload_direct_f64(
                desc,
                planes,
                mask,
                &x_nat,
                x_h64.as_deref(),
                &mut c_acc,
                m,
                m,
                0,
                n,
                k,
                &aux_comp,
                None,
            )?;
        }
        aux_comp.apply_v3_qzeros_bilinear_f64(&mut c_acc, m, 0, m, n, k, &x_nat, None);

        let emb_bias = if bias_h.is_none() {
            self.extract_v3_bias_bytes(planes)
        } else {
            None
        };
        let (bs, bdt): (Option<&[u8]>, u8) = if let Some(ref b) = bias_h {
            (Some(b.as_ref()), aux.bias_dtype)
        } else if let Some((ref bvec, ebdt)) = emb_bias {
            if bvec.len() >= dtype_byte_len(ebdt, m) {
                (Some(bvec.as_slice()), ebdt)
            } else {
                (None, 0)
            }
        } else {
            (None, 0)
        };
        cpu_epilogue_apply_f64(
            &c_acc,
            bs,
            out_bytes,
            aux.post_scale_f64,
            m,
            n,
            bdt,
            out_d,
            true,
        );
        Ok(())
    }

    /// Internal canonical descriptor-driven linear projection executor accepting `sibling_tag`,
    /// cold-staging `expert_index`, and optional grouped `explicit_step_seq` (`0` code duplication
    /// across `exec_linear_desc_tagged`, `exec_linear_cold_expert_desc`, and `exec_linear_desc`).
    ///
    /// Dispatch priority: exact `F64` host path -> 32-bit integer Matrix-Core HIP path -> genuine
    /// native float / unscaled `W8A8` `HipBlasLt` -> direct HIP / Vulkan -> compressed-`VRAM` V3 HIP ->
    /// general bounded-memory CPU / hybrid plane path.
    ///
    /// Used by: `Lsi4Runtime::exec_linear_desc_tagged` and `Lsi4Runtime::exec_linear_cold_expert_desc`.
    /// Calls: `Lsi4Runtime::resolve_aux_bundle`, `Lsi4Runtime::exec_linear_f64_host`,
    /// `Lsi4Runtime::try_exec_matrix_core_hip`, `Lsi4Runtime::try_exec_hipblaslt_linear`,
    /// `Lsi4Runtime::try_exec_direct_hip`, `Lsi4Runtime::try_exec_direct_vulkan`,
    /// `Lsi4Runtime::try_exec_v3_hip`, and `Lsi4Runtime::exec_linear_general_bytes`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_linear_desc_tagged_ex(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        aux_opt: Option<&Lsi4AuxTensors>,
        x_ptr: *const c_void,
        y_ptr: *mut c_void,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        mem_flags: u32,
        sibling_tag: u32,
        expert_index: u32,
        explicit_step_seq: Option<u64>,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        self.exec_linear_desc_tagged_with_aux(
            desc,
            planes_ptr,
            planes_len,
            aux_opt,
            None,
            x_ptr,
            y_ptr,
            act_dtype,
            out_dtype,
            n_tokens,
            mem_flags,
            sibling_tag,
            expert_index,
            explicit_step_seq,
            hip_stream,
        )
    }

    /// Execute linear projection either resolving `aux_opt` dynamically or reusing a pre-resolved
    /// `(ResolvedAux, planes_mem_flags)` pair bound inside a compiled `Lsi4LinearPlan`.
    ///
    /// Used by: `exec_linear_desc_tagged_ex` and `exec_linear_plan_with_mem`.
    /// Calls: `resolve_aux_bundle`, `classify_ptr_safe`, and backend linear executors.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_linear_desc_tagged_with_aux(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        aux_opt: Option<&Lsi4AuxTensors>,
        pre_resolved_aux: Option<(&ResolvedAux, u32)>,
        x_ptr: *const c_void,
        y_ptr: *mut c_void,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        mem_flags: u32,
        sibling_tag: u32,
        expert_index: u32,
        explicit_step_seq: Option<u64>,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        let n = n_tokens as usize;
        if m == 0 || k == 0 {
            return Err(format!("invalid descriptor shape m={} k={}", m, k));
        }
        if n == 0 {
            return Ok(());
        }
        if planes_ptr.is_null() || x_ptr.is_null() || y_ptr.is_null() {
            return Err("null tensor pointer in lsi4_exec_linear_desc".to_string());
        }
        let act_d = if act_dtype == 0 {
            desc.native_dtype
        } else {
            act_dtype
        };
        let out_d = if out_dtype == 0 { act_d } else { out_dtype };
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
        let x_loc = classify_ptr_safe_with_vk(x_ptr, mem_flags, hip_ref, vk_ref);
        let y_loc = classify_ptr_safe_with_vk(y_ptr, mem_flags, hip_ref, vk_ref);
        let x_byte_len = dtype_byte_len(act_d, n * k);
        let y_byte_len = dtype_byte_len(out_d, n * m);

        let use_f64 = desc.native_dtype == LSI4_DTYPE_F64
            || act_d == LSI4_DTYPE_F64
            || out_d == LSI4_DTYPE_F64;
        if use_f64 {
            let planes_h =
                self.read_planes_cached(planes_ptr, planes_len, planes_loc, desc, hip_stream)?;
            let x_h =
                read_ptr_to_host_with_vk(x_ptr, x_byte_len, x_loc, hip_ref, vk_ref, hip_stream)?;
            let mut out_bytes = vec![0u8; y_byte_len];
            self.exec_linear_f64_host(
                desc,
                &planes_h,
                &aux,
                &x_h,
                &mut out_bytes,
                act_d,
                out_d,
                n,
                hip_stream,
            )?;
            write_host_to_ptr_with_vk(y_ptr, &out_bytes, y_loc, hip_ref, vk_ref, hip_stream)?;
            return Ok(());
        }

        let passthrough_unwrapped = self.try_unwrap_direct_passthrough(
            desc,
            planes_ptr,
            planes_len,
            planes_loc,
            aux.gptq_k_major,
            hip_ref,
            hip_stream,
        )?;

        if self.active_backend == LSI4_BACKEND_HIP
            && desc.num_experts <= 1
            && (m as u64).saturating_mul(k as u64) <= 1_000_000_000u64
        {
            if let Some(hip) = self.hip.as_ref() {
                if hip.has_matrix_core_kernels()
                    && self.try_exec_matrix_core_hip(
                        desc,
                        planes_ptr,
                        planes_len,
                        planes_loc,
                        passthrough_unwrapped,
                        &aux,
                        x_ptr,
                        x_byte_len,
                        x_loc,
                        y_ptr,
                        y_byte_len,
                        y_loc,
                        act_d,
                        out_d,
                        n,
                        sibling_tag,
                        expert_index,
                        explicit_step_seq,
                        None,
                        hip,
                        hip_stream,
                    )?
                {
                    return Ok(());
                }
            }
        }

        let eff_mask_top = self.effective_mask_for_desc(desc);
        let allow_hipblaslt_v3_unpack = !eff_mask_top.allows_int8()
            && !eff_mask_top.allows_dense_int4()
            && !eff_mask_top.allows_sparse_int4();
        if self.active_backend == LSI4_BACKEND_HIP
            && desc.transform_kind == 0
            && desc.num_experts <= 1
            && (m as u64).saturating_mul(k as u64) <= 1_000_000_000u64
            && (passthrough_unwrapped.is_some() || allow_hipblaslt_v3_unpack)
        {
            if let Some(hip) = self.hip.as_ref() {
                if hip.has_hipblaslt()
                    && self.try_exec_hipblaslt_linear(
                        desc,
                        planes_ptr,
                        planes_len,
                        planes_loc,
                        passthrough_unwrapped,
                        &aux,
                        x_ptr,
                        x_byte_len,
                        x_loc,
                        y_ptr,
                        y_byte_len,
                        y_loc,
                        act_d,
                        out_d,
                        n,
                        expert_index,
                        explicit_step_seq,
                        hip,
                        hip_stream,
                    )?
                {
                    return Ok(());
                }
            }
        }

        if self.active_backend == LSI4_BACKEND_VULKAN
            && (m as u64).saturating_mul(k as u64) <= 1_000_000_000u64
        {
            if let Some(vk) = self.vulkan.as_ref() {
                if self.try_exec_direct_vulkan(
                    desc,
                    planes_ptr,
                    planes_len,
                    planes_loc,
                    &aux,
                    x_ptr,
                    x_loc,
                    y_ptr,
                    y_loc,
                    act_d,
                    out_d,
                    n,
                    sibling_tag,
                    vk,
                    hip_stream,
                )? {
                    return Ok(());
                }
            }
        }

        if let Some((raw_ptr, raw_len, raw_loc)) = passthrough_unwrapped {
            if self.active_backend == LSI4_BACKEND_HIP
                && !aux.gptq_k_major
                && !aux.gptq_v1_plus_one
                && desc.transform_kind == 0
                && (m * k) <= 1_000_000_000
            {
                if let Some(hip) = self.hip.as_ref() {
                    if self.try_exec_direct_hip(
                        desc,
                        raw_ptr,
                        raw_len,
                        raw_loc,
                        &aux,
                        x_ptr,
                        x_byte_len,
                        x_loc,
                        y_ptr,
                        y_byte_len,
                        y_loc,
                        act_d,
                        out_d,
                        n,
                        expert_index,
                        explicit_step_seq,
                        hip,
                        hip_stream,
                    )? {
                        return Ok(());
                    }
                }
            }
        }

        if self.active_backend == LSI4_BACKEND_HIP
            && matches!(desc.transform_kind, 0 | 1)
            && (m * k) <= 1_000_000_000
        {
            if let Some(hip) = self.hip.as_ref() {
                if self.try_exec_v3_hip(
                    desc,
                    planes_ptr,
                    planes_len,
                    planes_loc,
                    &aux,
                    x_ptr,
                    x_byte_len,
                    x_loc,
                    y_ptr,
                    y_byte_len,
                    y_loc,
                    act_d,
                    out_d,
                    n,
                    expert_index,
                    explicit_step_seq,
                    None,
                    hip,
                    hip_stream,
                )? {
                    return Ok(());
                }
            }
        }

        if self.active_backend == LSI4_BACKEND_HIP
            && matches!(x_loc, PtrLocation::HipDevice(_))
            && matches!(y_loc, PtrLocation::HipDevice(_))
            && matches!(planes_loc, PtrLocation::HipDevice(_))
            && TensorRole::is_projection_u8(desc.role)
            && desc.role != TensorRole::MoeExpert3D as u8
        {
            return Err(format!(
                "HIP device-resident linear projection (role={}, native_dtype={}, shape=[{}x{}]) refused silent GPU-to-CPU fallback",
                desc.role, desc.native_dtype, m, k
            ));
        }

        let planes_h =
            self.read_planes_cached(planes_ptr, planes_len, planes_loc, desc, hip_stream)?;
        let x_h =
            read_ptr_to_host_with_vk(x_ptr, x_byte_len, x_loc, hip_ref, vk_ref, hip_stream)?;
        let mut out_bytes = vec![0u8; y_byte_len];
        if out_d != LSI4_DTYPE_F32 {
            self.exec_linear_f64_host(
                desc,
                &planes_h,
                &aux,
                &x_h,
                &mut out_bytes,
                act_d,
                out_d,
                n,
                hip_stream,
            )?;
        } else {
            self.exec_linear_general_bytes(
                desc,
                &planes_h,
                &aux,
                &x_h,
                &mut out_bytes,
                act_d,
                out_d,
                n,
                hip_stream,
            )?;
        }
        write_host_to_ptr_with_vk(y_ptr, &out_bytes, y_loc, hip_ref, vk_ref, hip_stream)?;
        Ok(())
    }

    /// Execute a descriptor-driven linear projection `Y = X * W^T + bias` (`[N_tokens, K] -> [N_tokens, M]`)
    /// with optional sibling-projection activation-cache tag `sibling_tag`.
    ///
    /// Used by: `Lsi4Runtime::exec_linear_desc`, `Lsi4Runtime::exec_linear_plan`, and sibling-cache tests.
    /// Calls: `Lsi4Runtime::exec_linear_desc_tagged_ex`.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_linear_desc_tagged(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        aux_opt: Option<&Lsi4AuxTensors>,
        x_ptr: *const c_void,
        y_ptr: *mut c_void,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        mem_flags: u32,
        sibling_tag: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        self.exec_linear_desc_tagged_ex(
            desc,
            planes_ptr,
            planes_len,
            aux_opt,
            x_ptr,
            y_ptr,
            act_dtype,
            out_dtype,
            n_tokens,
            mem_flags,
            sibling_tag,
            0,
            None,
            hip_stream,
        )
    }

    /// Execute a host-resident or cold Mixture-of-Experts slice projection `Y = X * W_e^T + bias`
    /// tagged by `(tensor_unique_id, expert_index, step_seq)` so `ColdStagingSlot` reuses staged
    /// device pointers within the same `explicit_step_seq` (`0` duplicate Host-to-Device uploads)
    /// and reuses persistent `VRAM` buffers across steps (`0` `hipMalloc`/`hipFree` churn).
    ///
    /// Used by: `moe_executor::exec_moe_grouped_desc` and cold-expert staging GPU parity tests.
    /// Calls: `Lsi4Runtime::exec_linear_desc_tagged_ex`.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_linear_cold_expert_desc(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        aux_opt: Option<&Lsi4AuxTensors>,
        x_ptr: *const c_void,
        y_ptr: *mut c_void,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        mem_flags: u32,
        expert_index: u32,
        explicit_step_seq: Option<u64>,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        self.exec_linear_desc_tagged_ex(
            desc,
            planes_ptr,
            planes_len,
            aux_opt,
            x_ptr,
            y_ptr,
            act_dtype,
            out_dtype,
            n_tokens,
            mem_flags,
            0,
            expert_index,
            explicit_step_seq,
            hip_stream,
        )
    }

    /// Execute a descriptor-driven linear projection `Y = X * W^T + bias` (`sibling_tag == 0`).
    ///
    /// Used by: `funnel_executor::exec_lm_head_funnel_desc`, `c_abi_exports::lsi4_exec_linear_desc`,
    /// `c_abi_exports::lsi4_linear_exec_{bf16,f16,f32}`, and Rust integration tests.
    /// Calls: `Lsi4Runtime::exec_linear_desc_tagged`.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_linear_desc(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        aux_opt: Option<&Lsi4AuxTensors>,
        x_ptr: *const c_void,
        y_ptr: *mut c_void,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        mem_flags: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        self.exec_linear_desc_tagged(
            desc,
            planes_ptr,
            planes_len,
            aux_opt,
            x_ptr,
            y_ptr,
            act_dtype,
            out_dtype,
            n_tokens,
            mem_flags,
            0,
            hip_stream,
        )
    }

    /// Execute a row-chunk linear slice `Y[:, row_offset .. row_offset + desc.m_rows] = X * W_chunk^T + bias`
    /// directly into a `[n_tokens, total_rows]` output buffer (`0` extra copy when `n_tokens == 1` or
    /// `desc.m_rows == total_rows`, and stream-workspace 2D `DMA` scatter when `n_tokens > 1` on GPU).
    ///
    /// Used by: `c_abi_exports::lsi4_exec_linear_strided_desc` and strided multi-chunk parity tests (`engine/tests/`).
    /// Calls: `Self::exec_linear_desc`, `classify_ptr_safe`, `Self::resolve_aux_bundle`,
    /// `Self::try_exec_matrix_core_hip`, `Self::try_exec_v3_hip`, `HipStreamExecWorkspace::ensure_strided_y`,
    /// and `HipBackend::copy_d2d_2d_async`.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_linear_strided_desc(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        aux_opt: Option<&Lsi4AuxTensors>,
        x_ptr: *const c_void,
        y_ptr: *mut c_void,
        row_offset: u32,
        total_rows: u32,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        mem_flags: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let m_rows = desc.m_rows as usize;
        let roff = row_offset as usize;
        let trows = total_rows as usize;
        if m_rows == 0 || roff.checked_add(m_rows).is_none_or(|end| end > trows) {
            return Err(format!(
                "invalid strided output slice row_offset={} m_rows={} total_rows={}",
                roff, m_rows, trows
            ));
        }
        if n_tokens == 0 {
            return Ok(());
        }
        if planes_ptr.is_null() || x_ptr.is_null() || y_ptr.is_null() {
            return Err("null tensor pointer in exec_linear_strided_desc".to_string());
        }
        let act_d = if act_dtype == 0 {
            desc.native_dtype
        } else {
            act_dtype
        };
        let out_d = if out_dtype == 0 { act_d } else { out_dtype };
        let elem_w = dtype_byte_len(out_d, 1);
        if elem_w == 0 {
            return Err(format!("unsupported strided out_dtype {}", out_d));
        }

        if n_tokens == 1 || (roff == 0 && m_rows == trows) {
            let y_sub = unsafe { y_ptr.byte_add(roff * elem_w) };
            return self.exec_linear_desc(
                desc, planes_ptr, planes_len, aux_opt, x_ptr, y_sub, act_d, out_d, n_tokens,
                mem_flags, hip_stream,
            );
        }

        let n = n_tokens as usize;
        let chunk_row_bytes = m_rows * elem_w;
        let dst_pitch = trows * elem_w;
        let chunk_total_bytes = n * chunk_row_bytes;
        let y_loc = classify_ptr_safe_with_vk(
            y_ptr,
            mem_flags,
            self.hip.as_ref(),
            self.vulkan.as_ref(),
        );

        match y_loc {
            PtrLocation::HipDevice(y_dev) => {
                let hip = self.hip.as_ref().ok_or_else(|| {
                    "HIP device output passed to exec_linear_strided_desc without HIP backend"
                        .to_string()
                })?;
                let k = desc.k_cols as usize;
                if self.active_backend == LSI4_BACKEND_HIP
                    && act_d != LSI4_DTYPE_F64
                    && out_d != LSI4_DTYPE_F64
                    && desc.num_experts <= 1
                    && k > 0
                    && (m_rows * k) <= 1_000_000_000
                {
                    let aux = self.resolve_aux_bundle(desc, aux_opt, mem_flags, hip_stream)?;
                    let planes_loc = classify_ptr_safe(planes_ptr, mem_flags, Some(hip));
                    let x_loc = classify_ptr_safe(x_ptr, mem_flags, Some(hip));
                    let x_byte_len = dtype_byte_len(act_d, n * k);
                    let passthrough_unwrapped = self.try_unwrap_direct_passthrough(
                        desc,
                        planes_ptr,
                        planes_len,
                        planes_loc,
                        aux.gptq_k_major,
                        Some(hip),
                        hip_stream,
                    )?;
                    if hip.has_matrix_core_kernels()
                        && self.try_exec_matrix_core_hip(
                            desc,
                            planes_ptr,
                            planes_len,
                            planes_loc,
                            passthrough_unwrapped,
                            &aux,
                            x_ptr,
                            x_byte_len,
                            x_loc,
                            y_dev,
                            chunk_total_bytes,
                            PtrLocation::HipDevice(y_dev),
                            act_d,
                            out_d,
                            n,
                            0,
                            0,
                            None,
                            Some((row_offset, total_rows)),
                            hip,
                            hip_stream,
                        )?
                    {
                        return Ok(());
                    }
                    let eff_mask_top = self.effective_mask_for_desc(desc);
                    let allow_hipblaslt_v3_unpack = !eff_mask_top.allows_int8()
                        && !eff_mask_top.allows_dense_int4()
                        && !eff_mask_top.allows_sparse_int4();
                    if passthrough_unwrapped.is_none()
                        && !allow_hipblaslt_v3_unpack
                        && matches!(desc.transform_kind, 0 | 1)
                        && self.try_exec_v3_hip(
                            desc,
                            planes_ptr,
                            planes_len,
                            planes_loc,
                            &aux,
                            x_ptr,
                            x_byte_len,
                            x_loc,
                            y_dev,
                            chunk_total_bytes,
                            PtrLocation::HipDevice(y_dev),
                            act_d,
                            out_d,
                            n,
                            0,
                            None,
                            Some((row_offset, total_rows)),
                            hip,
                            hip_stream,
                        )?
                    {
                        return Ok(());
                    }
                }
                let y_tmp_ptr = hip.with_stream_workspace(hip_stream, |ws| {
                    ws.ensure_strided_y(hip, hip_stream, chunk_total_bytes)
                })?;
                self.exec_linear_desc(
                    desc, planes_ptr, planes_len, aux_opt, x_ptr, y_tmp_ptr, act_d, out_d,
                    n_tokens, mem_flags, hip_stream,
                )?;
                hip.copy_d2d_2d_async(
                    unsafe { y_dev.byte_add(roff * elem_w) },
                    dst_pitch,
                    y_tmp_ptr as *const c_void,
                    chunk_row_bytes,
                    chunk_row_bytes,
                    n,
                    hip_stream,
                )
            }
            PtrLocation::Host => {
                let mut chunk_y = vec![0u8; chunk_total_bytes];
                self.exec_linear_desc(
                    desc,
                    planes_ptr,
                    planes_len,
                    aux_opt,
                    x_ptr,
                    chunk_y.as_mut_ptr() as *mut c_void,
                    act_d,
                    out_d,
                    n_tokens,
                    mem_flags,
                    hip_stream,
                )?;
                let dst_slice =
                    unsafe { std::slice::from_raw_parts_mut(y_ptr as *mut u8, n * dst_pitch) };
                for t in 0..n {
                    let s0 = t * chunk_row_bytes;
                    let d0 = t * dst_pitch + roff * elem_w;
                    dst_slice[d0..d0 + chunk_row_bytes]
                        .copy_from_slice(&chunk_y[s0..s0 + chunk_row_bytes]);
                }
                Ok(())
            }
            PtrLocation::Null => Err("null y_ptr in exec_linear_strided_desc".to_string()),
        }
    }

    /// Execute a precompiled `Lsi4LinearPlan` (`0` runtime directory parsing, `0` pointer queries,
    /// `0` host synchronizations on device-resident HIP fast paths).
    ///
    /// Used by: `c_abi_exports::lsi4_exec_linear_plan` and Rust/Python `Lsi4Linear` callers.
    /// Calls: `Lsi4Runtime::exec_linear_plan_with_mem`.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_linear_plan(
        &self,
        plan: &Lsi4LinearPlan,
        x_ptr: *const c_void,
        y_ptr: *mut c_void,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        self.exec_linear_plan_with_mem(
            plan,
            x_ptr,
            y_ptr,
            act_dtype,
            out_dtype,
            n_tokens,
            plan.mem_flags,
            hip_stream,
        )
    }

    /// Execute a precompiled `Lsi4LinearPlan` using `exec_mem_flags` to classify `x_ptr` and `y_ptr`
    /// while preserving the plan's prebound weight/companion residency (`plan.mem_flags`), dispatching
    /// funnel-flagged plans cleanly through `exec_lm_head_funnel_plan_with_mem`.
    ///
    /// Used by: `exec_linear_plan`, `exec_lm_head_funnel_plan_with_mem`, and `Lsi4ModelHandle` linear C-ABI calls.
    /// Calls: `exec_lm_head_funnel_plan_with_mem`, `exec_mc_single_on_hip`,
    /// `HipBackend::hipblaslt_matmul_with_state`, `exec_linear_desc_tagged_with_aux`.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_linear_plan_with_mem(
        &self,
        plan: &Lsi4LinearPlan,
        x_ptr: *const c_void,
        y_ptr: *mut c_void,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        exec_mem_flags: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        if n_tokens == 0 {
            return Ok(());
        }
        if x_ptr.is_null() || y_ptr.is_null() {
            return Err("null x_ptr or y_ptr in lsi4_exec_linear_plan".to_string());
        }
        if matches!(
            plan.fast,
            PrecompiledLinearFast::ExactFunnelHip { .. }
                | PrecompiledLinearFast::ExactFunnelVulkan(_)
        ) || (matches!(plan.fast, PrecompiledLinearFast::Fallback) && plan.host_funnel.is_some())
        {
            return self.exec_lm_head_funnel_plan_with_mem(
                plan,
                x_ptr,
                y_ptr,
                act_dtype,
                out_dtype,
                n_tokens,
                exec_mem_flags,
                hip_stream,
                None,
            );
        }

        let act_d = if act_dtype == 0 {
            plan.desc.native_dtype
        } else {
            act_dtype
        };
        let out_d = if out_dtype == 0 { act_d } else { out_dtype };
        let hip_ref = self.hip.as_ref();
        let vk_ref = self.vulkan.as_ref();
        let x_loc = classify_ptr_safe_with_vk(x_ptr, exec_mem_flags, hip_ref, vk_ref);
        let y_loc = classify_ptr_safe_with_vk(y_ptr, exec_mem_flags, hip_ref, vk_ref);
        let xy_on_dev =
            matches!(x_loc, PtrLocation::HipDevice(_)) && matches!(y_loc, PtrLocation::HipDevice(_));

        if self.active_backend == LSI4_BACKEND_VULKAN
            && matches!(
                act_d,
                LSI4_DTYPE_BF16
                    | LSI4_DTYPE_F16
                    | LSI4_DTYPE_F32
                    | LSI4_DTYPE_I8
                    | LSI4_DTYPE_F8_E4M3
                    | LSI4_DTYPE_F8_E5M2
            )
            && matches!(out_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
        {
            if let Some(vk) = self.vulkan.as_ref() {
                match &plan.fast {
                    PrecompiledLinearFast::VulkanLinear(ref vk_plan) => {
                        self.exec_vulkan_linear_plan_with_loc(
                            vk,
                            vk_plan,
                            x_ptr,
                            y_ptr,
                            x_loc,
                            y_loc,
                            act_d,
                            out_d,
                            n_tokens,
                            hip_stream,
                        )?;
                        plan.gpu_launched.store(true, Relaxed);
                        return Ok(());
                    }
                    PrecompiledLinearFast::VulkanMultiChunk(ref vk_mc) => {
                        self.exec_vulkan_multi_chunk_plan_with_loc(
                            vk,
                            vk_mc,
                            x_ptr,
                            y_ptr,
                            x_loc,
                            y_loc,
                            act_d,
                            out_d,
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

         if xy_on_dev
            && self.active_backend == LSI4_BACKEND_HIP
            && matches!(
                act_d,
                LSI4_DTYPE_BF16
                    | LSI4_DTYPE_F16
                    | LSI4_DTYPE_F32
                    | LSI4_DTYPE_I8
                    | LSI4_DTYPE_F8_E4M3
                    | LSI4_DTYPE_F8_E5M2
            )
            && matches!(out_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
        {
            if let Some(hip) = hip_ref {
                match plan.fast {
                    PrecompiledLinearFast::MatrixCoreSingle {
                        planes_dev,
                        mc_plan_dev,
                        perm_k_dev,
                        sign_mask_dev,
                        sign_seed_u64,
                        transform_kind,
                        needs_nat,
                        needs_h64,
                        nat_views,
                        h64_views,
                        needs_x_h64_f32,
                        bias_dev,
                        bias_dtype,
                        tensor_scale_secondary,
                        post_scale_f32,
                        m,
                        k,
                        output_referred_bit,
                        fused_gemv_mode,
                        ..
                    } => {
                        plan.gpu_launched.store(true, Relaxed);
                        let eff_output_referred_bit = if n_tokens == 1
                            && (exec_mem_flags & MEM_FLAG_HIP_N1_FAST_K2048) != 0
                        {
                            output_referred_bit & !LSI4_MC_CALL_TORCH_STAGE_RNE
                        } else {
                            output_referred_bit
                        };
                        return self.exec_mc_single_on_hip(
                            planes_dev,
                            mc_plan_dev,
                            perm_k_dev,
                            sign_mask_dev,
                            sign_seed_u64,
                            transform_kind,
                            needs_nat,
                            needs_h64,
                            nat_views,
                            h64_views,
                            needs_x_h64_f32,
                            x_ptr,
                            true,
                            bias_dev,
                            bias_dtype,
                            y_ptr,
                            tensor_scale_secondary,
                            post_scale_f32,
                            m,
                            n_tokens,
                            k,
                            plan.desc.native_dtype,
                            act_d,
                            out_d,
                            MC_CALL_WRITE_ROWMAJOR_TYPED | eff_output_referred_bit,
                            fused_gemv_mode,
                            plan.sibling_tag,
                            None,
                            hip,
                            hip_stream,
                        );
                    }
                    PrecompiledLinearFast::MatrixCoreMultiChunk {
                        ref chunks,
                        sign_mask_dev,
                        sign_seed_u64,
                        transform_kind,
                        any_nat,
                        any_h64,
                        union_nat_views,
                        union_h64_views,
                        any_xh64,
                        bias_dev,
                        bias_dtype,
                        tensor_scale_secondary,
                        post_scale_f32,
                        m_total,
                        k,
                        output_referred_bit,
                        ..
                    } => {
                        plan.gpu_launched.store(true, Relaxed);
                        let n = n_tokens as usize;
                        let eff_output_referred_bit = if n_tokens == 1
                            && (exec_mem_flags & MEM_FLAG_HIP_N1_FAST_K2048) != 0
                        {
                            output_referred_bit & !LSI4_MC_CALL_TORCH_STAGE_RNE
                        } else {
                            output_referred_bit
                        };
                        let chunks_is_strict = (eff_output_referred_bit & MC_CALL_COMPACT_MODE) == 0;
                        let chunks_stagger_rne = (eff_output_referred_bit & LSI4_MC_CALL_TORCH_STAGE_RNE) != 0;
                        let all_chunks_fused = !any_h64
                            && !any_xh64
                            && chunks.iter().all(|c| {
                                let eff_b_dt = if !bias_dev.is_null() && bias_dtype != 0 {
                                    bias_dtype
                                } else {
                                    c.4.emb_bias_dtype
                                };
                                let chunk_has_csr =
                                    c.4.csr_ro_buf.is_some() || c.4._h64_csr_ro_buf.is_some();
                                let allow_bf16_strict_fast =
                                    !chunk_has_csr || (c.1.div_ceil(16) * k.div_ceil(64) > 128);
                                Self::can_dispatch_rdna4_fused_gemv(
                                    hip,
                                    c.4.fused_gemv_mode,
                                    chunks_is_strict,
                                    allow_bf16_strict_fast,
                                    chunks_stagger_rne,
                                    std::ptr::null(),
                                    c.4.needs_h64,
                                    act_d,
                                    out_d,
                                    eff_b_dt,
                                    n as u32,
                                    k as u32,
                                )
                                .is_some()
                                    || Self::can_dispatch_rdna4_dyadic_fast_mc(
                                        hip,
                                        c.4.fused_gemv_mode,
                                        c.4.mc_fam_flags & MC_CALL_FAM_MASK,
                                        0,
                                        chunks_is_strict,
                                        allow_bf16_strict_fast,
                                        chunks_stagger_rne,
                                        std::ptr::null(),
                                        c.4.needs_h64,
                                        c.4.needs_x_h64_f32,
                                        act_d,
                                        out_d,
                                        eff_b_dt,
                                        n as u32,
                                        k as u32,
                                    )
                                    .is_some()
                            });
                        return hip.with_stream_workspace(
                            hip_stream,
                            |ws| -> Result<(), String> {
                                ws.invalidate_act_cache();
                                let num_b64 = (k + 63) / 64;
                                let tile_u32_stride = if hip.is_rdna4() {
                                    RDNA4_ACT_TILE_STRIDE_WORDS
                                } else {
                                    CDNA_ACT_TILE_STRIDE_WORDS
                                };
                                let act_tile_bytes = num_b64 * n * tile_u32_stride * 4;
                                let act_nat_ptr = if !all_chunks_fused
                                    && (any_nat || (!any_h64 && n > 16))
                                {
                                    ws.ensure_act_nat(hip, hip_stream, act_tile_bytes)?
                                } else {
                                    std::ptr::null_mut()
                                };
                                let act_h64_ptr = if !all_chunks_fused && any_h64 {
                                    ws.ensure_act_h64(hip, hip_stream, act_tile_bytes)?
                                } else {
                                    std::ptr::null_mut()
                                };
                                let x_h64_f32_ptr = if !all_chunks_fused && any_xh64 {
                                    ws.ensure_x_h64_f32(hip, hip_stream, num_b64 * 64 * n * 4)?
                                } else {
                                    std::ptr::null_mut()
                                };
                                if !all_chunks_fused && (any_nat || any_h64) {
                                    let promote_bfp24 = if (output_referred_bit & MC_CALL_COMPACT_MODE) == 0
                                        || out_d == LSI4_DTYPE_F32
                                    {
                                        ACT_QUANT_BFP24_PROMOTE_BITS
                                    } else {
                                        0u32
                                    };
                                    let tk_enc = encode_act_quant_transform_kind(
                                        (transform_kind & ACT_QUANT_K16_ANCHOR_BIT) | promote_bfp24,
                                        if any_h64 { transform_kind & 0xFFu32 } else { 0 },
                                        if any_nat {
                                            union_nat_views
                                        } else {
                                            ACT_VIEW_NONE
                                        },
                                        if any_h64 {
                                            union_h64_views
                                        } else {
                                            ACT_VIEW_NONE
                                        },
                                    );
                                    hip.launch_h64_quant_act_tiles(
                                        x_ptr,
                                        std::ptr::null(),
                                        if any_h64 {
                                            sign_mask_dev
                                        } else {
                                            std::ptr::null()
                                        },
                                        if any_h64 { sign_seed_u64 } else { 0 },
                                        if any_nat {
                                            act_nat_ptr
                                        } else {
                                            std::ptr::null_mut()
                                        },
                                        if any_h64 {
                                            act_h64_ptr
                                        } else {
                                            std::ptr::null_mut()
                                        },
                                        if any_xh64 {
                                            x_h64_f32_ptr
                                        } else {
                                            std::ptr::null_mut()
                                        },
                                        1.0,
                                        n as u32,
                                        k as u32,
                                        act_d as u32,
                                        tk_enc,
                                        hip_stream,
                                    )?;
                                }
                                self.exec_rdna4_mc_chunks_strided_in_ws(
                                    ws,
                                    chunks,
                                    x_ptr,
                                    act_nat_ptr,
                                    act_h64_ptr,
                                    x_h64_f32_ptr,
                                    bias_dev,
                                    bias_dtype,
                                    y_ptr,
                                    tensor_scale_secondary,
                                    post_scale_f32,
                                    m_total,
                                    n,
                                    k,
                                    plan.desc.native_dtype,
                                    act_d,
                                    out_d,
                                    eff_output_referred_bit,
                                    0,
                                    m_total as u32,
                                    hip,
                                    hip_stream,
                                )
                            },
                        );
                    }
                    PrecompiledLinearFast::NativeFloatHipBlasLt {
                        w_dev,
                        bias_dev,
                        bias_dtype,
                        post_scale_f32,
                        native_dtype,
                        m,
                        k,
                        ..
                    } if act_d == native_dtype => {
                        plan.gpu_launched.store(true, Relaxed);
                        if ((plan.sibling_tag & LSI4_SIBLING_TAG_VALUE_MASK) >> 4) == 0 {
                            hip.with_stream_workspace(hip_stream, |ws| {
                                ws.invalidate_act_cache();
                            });
                        }
                        let direct_hip_dt = match native_dtype {
                            LSI4_DTYPE_BF16 => HIP_R_16BF,
                            LSI4_DTYPE_F16 => HIP_R_16F,
                            _ => HIP_R_32F,
                        };
                        let hip_bias_dt = match bias_dtype {
                            LSI4_DTYPE_BF16 => HIP_R_16BF,
                            LSI4_DTYPE_F16 => HIP_R_16F,
                            _ => HIP_R_32F,
                        };
                        let n = n_tokens as usize;
                        let cd_type = if out_d == LSI4_DTYPE_F32 {
                            HIP_R_32F
                        } else {
                            direct_hip_dt
                        };
                        let bias_type = if bias_dev.is_null() {
                            cd_type
                        } else {
                            hip_bias_dt
                        };
                        // Match NativeRawHipDense: cap workspace to 0 bytes for N <= 4 decode so
                        // BitLock Passthrough layers select the exact same deterministic non-Split-K
                        // kernel as native raw baselines (0 double-rounding, 0 workspace drift).
                        let ws_override = if n <= 4 { Some(0) } else { None };
                        let can_fuse = (out_d == native_dtype
                            && (bias_dev.is_null() || bias_dtype == native_dtype))
                            || out_d == LSI4_DTYPE_F32;
                        let mut st = hip.blaslt_lock();
                        if can_fuse
                            && hip.hipblaslt_matmul_with_state_ex_opts(
                                &mut st,
                                w_dev,
                                x_ptr,
                                y_ptr,
                                bias_dev,
                                m,
                                n,
                                k,
                                m,
                                HIPBLAS_COMPUTE_32F,
                                HIP_R_32F,
                                direct_hip_dt,
                                cd_type,
                                bias_type,
                                post_scale_f32,
                                self.vram_budget_bytes,
                                ws_override,
                                hip_stream,
                            )?
                        {
                            return Ok(());
                        }
                        // Strictly F32-output biased fallback (directly in y_ptr, 0 c_f32 scratch alloc,
                        // 0 c_f32 -> BF16/FP16 double-rounding under Core Rule 14).
                        if out_d == LSI4_DTYPE_F32 && !bias_dev.is_null() {
                            if hip.hipblaslt_matmul_with_state_ex_opts(
                                &mut st,
                                w_dev,
                                x_ptr,
                                y_ptr,
                                std::ptr::null(),
                                m,
                                n,
                                k,
                                m,
                                HIPBLAS_COMPUTE_32F,
                                HIP_R_32F,
                                direct_hip_dt,
                                HIP_R_32F,
                                HIP_R_32F,
                                1.0,
                                self.vram_budget_bytes,
                                ws_override,
                                hip_stream,
                            )? {
                                hip.launch_epilogue_f32_to_out(
                                    y_ptr as *const c_void,
                                    bias_dev,
                                    y_ptr,
                                    post_scale_f32,
                                    m as u32,
                                    n as u32,
                                    bias_dtype as u32,
                                    LSI4_DTYPE_F32 as u32,
                                    1,
                                    hip_stream,
                                )?;
                                return Ok(());
                            }
                        }
                    }
                    PrecompiledLinearFast::ExactFunnelHip {
                        ref chunks,
                        bias_dev,
                        bias_dtype,
                        m_total,
                        k,
                        ..
                    } if matches!(act_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
                        && (chunks.iter().all(|c| c.4.can_run_funnel_mc)
                            || out_d == LSI4_DTYPE_F32) =>
                    {
                        plan.gpu_launched.store(true, Relaxed);
                        let _ = self.begin_non_sibling_step_seq_on_hip(hip, hip_stream, None);
                        return self.exec_prebound_funnel_chunks_on_hip(
                            chunks,
                            plan.desc.native_dtype,
                            plan.resolved_aux.tensor_scale_secondary,
                            plan.resolved_aux.post_scale_f32,
                            x_ptr,
                            bias_dev,
                            bias_dtype,
                            y_ptr,
                            act_d,
                            out_d,
                            m_total,
                            n_tokens as usize,
                            k,
                            hip,
                            hip_stream,
                            plan.desc.role == TensorRole::EmbedOrTiedLmHead as u8,
                            None,
                        );
                    }
                    _ => {}
                }
            }
        }

        self.exec_linear_desc_tagged_with_aux(
            &plan.desc,
            plan.planes_ptr,
            plan.planes_len,
            plan.aux_copy.as_ref(),
            Some((&plan.resolved_aux, plan.mem_flags)),
            x_ptr,
            y_ptr,
            act_dtype,
            out_dtype,
            n_tokens,
            exec_mem_flags,
            plan.sibling_tag,
            0,
            None,
            hip_stream,
        )
    }

    /// Return cumulative Vulkan host timeline semaphore blocking waits issued by this runtime.
    pub fn vulkan_host_wait_count(&self) -> u64 {
        self.vulkan
            .as_ref()
            .map(|vk| vk.host_wait_count())
            .unwrap_or(0)
    }

    /// Execute a precompiled `VulkanLinearPlan` over either zero-copy DMA-BUF `PtrLocation::HipDevice`
    /// activations/outputs (`0` host blocking waits via GPU-to-GPU HIP/Vulkan external semaphores,
    /// `0` scratch unpacks) or host buffers.
    #[allow(clippy::too_many_arguments)]
    fn exec_vulkan_linear_plan_with_loc(
        &self,
        vk: &VulkanBackend,
        vk_plan: &VulkanLinearPlan,
        x_ptr: *const c_void,
        y_ptr: *mut c_void,
        x_loc: PtrLocation,
        y_loc: PtrLocation,
        act_d: u8,
        out_d: u8,
        n_tokens: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let m = vk_plan.m as usize;
        let k = vk_plan.k as usize;
        let n = n_tokens as usize;
        let x_bytes = dtype_byte_len(act_d, n * k);
        let y_bytes = dtype_byte_len(out_d, n * m);

        // Zero-copy foreign GPU DMA-BUF path (`0` host copies, `0` caller-thread blocking waits via
        // Two-Tier Cross-API Stream Bridge + reusable `VulkanCommandGraph` capture nodes).
        if let (PtrLocation::HipDevice(xp), PtrLocation::HipDevice(yp)) = (x_loc, y_loc) {
            if let (Ok(x_dma), Ok(y_dma)) = (
                vk.import_hip_device_ptr(xp as *const c_void, x_bytes),
                vk.import_hip_device_ptr(yp as *const c_void, y_bytes),
            ) {
                if vk.hip_stream_is_capturing(hip_stream) {
                    let mut graph = vk.create_reusable_graph()?;
                    graph.begin(true)?;
                    Self::record_vulkan_linear_plan_dispatch(
                        vk,
                        &mut graph,
                        vk_plan,
                        VulkanBackend::dmabuf_binding(&x_dma),
                        VulkanBackend::dmabuf_binding(&y_dma),
                        act_d,
                        out_d,
                        n_tokens,
                    )?;
                    graph.cmd_barrier_compute_rw();
                    graph.end()?;
                    let node = vk.enqueue_captured_graph_on_hip_stream(
                        graph,
                        vec![x_dma, y_dma],
                        hip_stream,
                    )?;
                    vk_plan.captured_nodes.lock().unwrap().push(node);
                    return Ok(());
                }
                let mut ring = vk_plan.exec_ring.lock().unwrap();
                let pending = ring.pending_handle();
                let slot = ring.acquire_slot()?;
                slot.graph.begin(false)?;
                Self::record_vulkan_linear_plan_dispatch(
                    vk,
                    &mut slot.graph,
                    vk_plan,
                    VulkanBackend::dmabuf_binding(&x_dma),
                    VulkanBackend::dmabuf_binding(&y_dma),
                    act_d,
                    out_d,
                    n_tokens,
                )?;
                slot.graph.cmd_barrier_compute_rw();
                slot.graph.end()?;
                vk.submit_slot_with_hip_stream(slot, &pending, vec![x_dma, y_dma], hip_stream)?;
                return Ok(());
            }
        }

        // Host-resident or staging fallback path through the exact same precompiled Vulkan shaders.
        let x_buf = match x_loc {
            PtrLocation::Host => {
                let x_slice = unsafe { std::slice::from_raw_parts(x_ptr as *const u8, x_bytes) };
                vk.create_ro_bytes_padded("vk_plan_x", x_slice)?
            }
            PtrLocation::HipDevice(_) => {
                let x_h = read_ptr_to_host_with_vk(
                    x_ptr,
                    x_bytes,
                    x_loc,
                    self.hip.as_ref(),
                    Some(vk),
                    hip_stream,
                )?;
                vk.create_ro_bytes_padded("vk_plan_x", &x_h)?
            }
            PtrLocation::Null => return Err("null x_ptr in VulkanLinearPlan".to_string()),
        };
        let y_buf = vk.create_rw_zero_buf("vk_plan_y", y_bytes.max(16))?;
        {
            let mut ring = vk_plan.exec_ring.lock().unwrap();
            let slot = ring.acquire_slot()?;
            slot.graph.begin(false)?;
            Self::record_vulkan_linear_plan_dispatch(
                vk,
                &mut slot.graph,
                vk_plan,
                VulkanBackend::buf_binding(&x_buf),
                VulkanBackend::buf_binding(&y_buf),
                act_d,
                out_d,
                n_tokens,
            )?;
            slot.graph.cmd_barrier_compute_rw();
            slot.graph.end()?;
            let val = vk.submit_graph_and_wait(&slot.graph)?;
            slot.mark_submitted(val, Vec::new());
        }
        match y_loc {
            PtrLocation::Host => {
                let y_slice = unsafe { std::slice::from_raw_parts_mut(y_ptr as *mut u8, y_bytes) };
                vk.readback_into(&y_buf, y_slice)?;
            }
            PtrLocation::HipDevice(_) => {
                let mut y_h = vec![0u8; y_bytes];
                vk.readback_into(&y_buf, &mut y_h)?;
                write_host_to_ptr_with_vk(
                    y_ptr,
                    &y_h,
                    y_loc,
                    self.hip.as_ref(),
                    Some(vk),
                    hip_stream,
                )?;
            }
            PtrLocation::Null => return Err("null y_ptr in VulkanLinearPlan".to_string()),
        }
        Ok(())
    }

    /// Execute a precompiled `VulkanMultiChunkLinearPlan` (`L3MC` row-chunked `Linear` or `ExactFunnel`)
    /// over either zero-copy DMA-BUF `PtrLocation::HipDevice` buffers or host buffers.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_vulkan_multi_chunk_plan_with_loc(
        &self,
        vk: &VulkanBackend,
        vk_mc: &VulkanMultiChunkLinearPlan,
        x_ptr: *const c_void,
        y_ptr: *mut c_void,
        x_loc: PtrLocation,
        y_loc: PtrLocation,
        act_d: u8,
        out_d: u8,
        n_tokens: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let m = vk_mc.m_total as usize;
        let k = vk_mc.k as usize;
        let n = n_tokens as usize;
        let x_bytes = dtype_byte_len(act_d, n * k);
        let y_bytes = dtype_byte_len(out_d, n * m);

        if let (PtrLocation::HipDevice(xp), PtrLocation::HipDevice(yp)) = (x_loc, y_loc) {
            if let (Ok(x_dma), Ok(y_dma)) = (
                vk.import_hip_device_ptr(xp as *const c_void, x_bytes),
                vk.import_hip_device_ptr(yp as *const c_void, y_bytes),
            ) {
                if vk.hip_stream_is_capturing(hip_stream) {
                    let mut graph = vk.create_reusable_graph()?;
                    graph.begin(true)?;
                    vk_mc.record_into_graph(
                        vk,
                        &mut graph,
                        VulkanBackend::dmabuf_binding(&x_dma),
                        VulkanBackend::dmabuf_binding(&y_dma),
                        act_d,
                        out_d,
                        n_tokens,
                    )?;
                    graph.cmd_barrier_compute_rw();
                    graph.end()?;
                    let node = vk.enqueue_captured_graph_on_hip_stream(
                        graph,
                        vec![x_dma, y_dma],
                        hip_stream,
                    )?;
                    vk_mc.captured_nodes.lock().unwrap().push(node);
                    return Ok(());
                }
                let mut ring = vk_mc.exec_ring.lock().unwrap();
                let pending = ring.pending_handle();
                let slot = ring.acquire_slot()?;
                slot.graph.begin(false)?;
                vk_mc.record_into_graph(
                    vk,
                    &mut slot.graph,
                    VulkanBackend::dmabuf_binding(&x_dma),
                    VulkanBackend::dmabuf_binding(&y_dma),
                    act_d,
                    out_d,
                    n_tokens,
                )?;
                slot.graph.cmd_barrier_compute_rw();
                slot.graph.end()?;
                vk.submit_slot_with_hip_stream(slot, &pending, vec![x_dma, y_dma], hip_stream)?;
                return Ok(());
            }
        }

        let x_buf = match x_loc {
            PtrLocation::Host => {
                let x_slice = unsafe { std::slice::from_raw_parts(x_ptr as *const u8, x_bytes) };
                vk.create_ro_bytes_padded("vk_mc_plan_x", x_slice)?
            }
            PtrLocation::HipDevice(_) => {
                let x_h = read_ptr_to_host_with_vk(
                    x_ptr,
                    x_bytes,
                    x_loc,
                    self.hip.as_ref(),
                    Some(vk),
                    hip_stream,
                )?;
                vk.create_ro_bytes_padded("vk_mc_plan_x", &x_h)?
            }
            PtrLocation::Null => return Err("null x_ptr in VulkanMultiChunkLinearPlan".to_string()),
        };
        let y_buf = vk.create_rw_zero_buf("vk_mc_plan_y", y_bytes.max(16))?;
        {
            let mut ring = vk_mc.exec_ring.lock().unwrap();
            let slot = ring.acquire_slot()?;
            slot.graph.begin(false)?;
            vk_mc.record_into_graph(
                vk,
                &mut slot.graph,
                VulkanBackend::buf_binding(&x_buf),
                VulkanBackend::buf_binding(&y_buf),
                act_d,
                out_d,
                n_tokens,
            )?;
            slot.graph.cmd_barrier_compute_rw();
            slot.graph.end()?;
            let val = vk.submit_graph_and_wait(&slot.graph)?;
            slot.mark_submitted(val, Vec::new());
        }
        match y_loc {
            PtrLocation::Host => {
                let y_slice = unsafe { std::slice::from_raw_parts_mut(y_ptr as *mut u8, y_bytes) };
                vk.readback_into(&y_buf, y_slice)?;
            }
            PtrLocation::HipDevice(_) => {
                let mut y_h = vec![0u8; y_bytes];
                vk.readback_into(&y_buf, &mut y_h)?;
                write_host_to_ptr_with_vk(
                    y_ptr,
                    &y_h,
                    y_loc,
                    self.hip.as_ref(),
                    Some(vk),
                    hip_stream,
                )?;
            }
            PtrLocation::Null => return Err("null y_ptr in VulkanMultiChunkLinearPlan".to_string()),
        }
        Ok(())
    }

    /// Record the single precompiled Vulkan compute dispatch for `vk_plan` into `graph`
    /// via `VulkanLinearPlan::record_dispatch` (`Core Rule 2` — single canonical dispatcher).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn record_vulkan_linear_plan_dispatch(
        vk: &VulkanBackend,
        graph: &mut crate::backends::vulkan::VulkanCommandGraph,
        vk_plan: &VulkanLinearPlan,
        x_bind: (VkBuffer, u64, u64),
        y_bind: (VkBuffer, u64, u64),
        act_d: u8,
        out_d: u8,
        n_tokens: u32,
    ) -> Result<(), String> {
        vk_plan.record_dispatch(vk, graph, x_bind, y_bind, act_d, out_d, n_tokens)
    }

    /// Reconstruct dense `[num_experts * m_rows, k_cols]` weights in `out_dtype` (`0` = `desc.native_dtype`)
    /// from V3 compressed planes or raw/companion tensors into host or HIP device memory (`out_ptr`).
    ///
    /// Used by: `c_abi_exports::lsi4_dequant_desc`, `c_abi_exports::lsi4_dequant_tensor`, and parity tests.
    /// Calls: `HipBackend::launch_v3_embed_gather_gpu`, `parse_multi_chunk_dir`, `decode_bitlock_v3`,
    /// `write_elem_from_f64`, `write_host_to_ptr`.
    #[allow(clippy::too_many_arguments)]
    pub fn dequant_desc(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        aux_opt: Option<&Lsi4AuxTensors>,
        out_ptr: *mut c_void,
        out_dtype: u8,
        mem_flags: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let total_elems = (desc.m_rows.max(1) as usize)
            * (desc.k_cols.max(1) as usize)
            * (desc.num_experts.max(1) as usize);
        if planes_ptr.is_null() || out_ptr.is_null() {
            return Err("null pointer in lsi4_dequant_desc".to_string());
        }
        let target_d = if out_dtype == 0 {
            desc.native_dtype
        } else {
            out_dtype
        };
        let hip_ref = self.hip.as_ref();
        let vk_ref = self.vulkan.as_ref();
        let aux = self.resolve_aux_bundle(desc, aux_opt, mem_flags, hip_stream)?;
        let planes_loc = classify_ptr_safe_with_vk(planes_ptr, mem_flags, hip_ref, vk_ref);
        let out_loc = classify_ptr_safe_with_vk(out_ptr, mem_flags, hip_ref, vk_ref);

        if self.active_backend == LSI4_BACKEND_VULKAN
            && (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) == 0
            && desc.num_experts <= 1
            && desc.native_dtype == LSI4_DTYPE_BF16
            && matches!(target_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
            && aux.scale_ptr.is_null()
            && aux.qzeros_ptr.is_null()
            && aux.g_idx_ptr.is_null()
            && aux.tensor_scale_secondary == 1.0f32
            && aux.post_scale_f32 == 1.0f32
        {
            if let Some(vk) = vk_ref {
                if let Some((planes_buf, planes_dmabuf, two_plane_bf16)) = self
                    .try_bind_vulkan_bf16_two_plane_from_planes(
                        desc,
                        planes_ptr,
                        planes_len,
                        planes_loc,
                        vk,
                    )?
                {
                    let m = desc.m_rows.max(1) as usize;
                    let k = desc.k_cols.max(1) as usize;
                    let bf16_bytes = (m * k * 2).max(16);
                    let out_bytes = dtype_byte_len(target_d, total_elems);
                    let p_bind = if let Some(ref pb) = planes_buf {
                        VulkanBackend::buf_binding(pb)
                    } else {
                        VulkanBackend::dmabuf_binding(planes_dmabuf.as_ref().unwrap())
                    };
                    let (b_tiles, b_row_offs, b_row_csr) = two_plane_bf16.resolve_bindings(p_bind);
                    let mut retained_dmabufs: Vec<Arc<VulkanImportedDmabuf>> = Vec::new();
                    if let Some(pdma) = planes_dmabuf {
                        retained_dmabufs.push(pdma);
                    }
                    let mut owned_out: Option<VulkanDeviceBuffer> = None;
                    let b_out = match out_loc {
                        PtrLocation::HipDevice(dp) => {
                            if let Ok(imp) = vk.import_hip_device_ptr(dp as *const c_void, out_bytes) {
                                let bind = VulkanBackend::dmabuf_binding(&imp);
                                retained_dmabufs.push(imp);
                                bind
                            } else {
                                let buf = vk.create_rw_zero_buf("vk_dq_out", out_bytes.max(16))?;
                                let bind = VulkanBackend::buf_binding(&buf);
                                owned_out = Some(buf);
                                bind
                            }
                        }
                        PtrLocation::Host => {
                            let buf = vk.create_rw_zero_buf("vk_dq_out", out_bytes.max(16))?;
                            let bind = VulkanBackend::buf_binding(&buf);
                            owned_out = Some(buf);
                            bind
                        }
                        PtrLocation::Null => {
                            return Err("null out_ptr in lsi4_dequant_desc".to_string())
                        }
                    };
                    let mut scratch_bf16: Option<VulkanDeviceBuffer> = None;
                    let target_bf16 = if target_d == LSI4_DTYPE_BF16 {
                        b_out
                    } else {
                        let buf = vk.create_rw_uninit_buf("vk_dq_bf16_two_plane_bf16", bf16_bytes)?;
                        let bind = VulkanBackend::buf_binding(&buf);
                        scratch_bf16 = Some(buf);
                        bind
                    };
                    let mut g = vk.create_reusable_graph()?;
                    g.begin(false)?;
                    vk.record_dequant_verify_bf16_two_plane_bf16(
                        &mut g,
                        b_tiles,
                        b_row_offs,
                        b_row_csr,
                        target_bf16,
                        m as u32,
                        k as u32,
                    )?;
                    if target_d != LSI4_DTYPE_BF16 {
                        g.cmd_barrier_compute_rw();
                        let dtypes_pk = (LSI4_DTYPE_BF16 as u32)
                            | ((LSI4_DTYPE_F32 as u32) << 8)
                            | ((target_d as u32) << 24);
                        vk.record_backbone_elem_residual_and_fusion(
                            &mut g,
                            target_bf16,
                            None,
                            None,
                            b_out,
                            2,
                            (m * k) as u32,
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
                    }
                    g.cmd_barrier_compute_rw();
                    g.end()?;
                    let _ = vk.submit_graph_and_wait(&g)?;
                    drop(scratch_bf16);
                    drop(retained_dmabufs);
                    if let Some(ob) = owned_out.as_ref() {
                        match out_loc {
                            PtrLocation::Host => {
                                let out_s = unsafe {
                                    std::slice::from_raw_parts_mut(out_ptr as *mut u8, out_bytes)
                                };
                                vk.readback_into(ob, out_s)?;
                            }
                            PtrLocation::HipDevice(_) => {
                                let mut out_h = vec![0u8; out_bytes];
                                vk.readback_into(ob, &mut out_h)?;
                                write_host_to_ptr_with_vk(
                                    out_ptr,
                                    &out_h,
                                    out_loc,
                                    hip_ref,
                                    Some(vk),
                                    hip_stream,
                                )?;
                            }
                            PtrLocation::Null => unreachable!(),
                        }
                    }
                    return Ok(());
                }
            }
        }

        if self.active_backend == LSI4_BACKEND_HIP
            && matches!(out_loc, PtrLocation::HipDevice(_))
            && (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) == 0
            && desc.num_experts <= 1
            && (desc.k_cols as usize) >= 64
            && ((desc.k_cols as usize) % 64) == 0
            && matches!(target_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
            && !aux.gptq_k_major
        {
            if let Some(hip) = self.hip.as_ref() {
                if hip.has_matrix_core_kernels() {
                    let PtrLocation::HipDevice(out_dev) = out_loc else {
                        unreachable!()
                    };
                    let m = desc.m_rows.max(1) as usize;
                    let k = desc.k_cols.max(1) as usize;
                    if let Some(plan) = self.try_get_or_build_v3_hip_plan(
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
                            let sm_dev = plan
                                .sign_mask_buf
                                .as_ref()
                                .map(|b| b.as_raw_ptr() as *const c_void)
                                .unwrap_or(std::ptr::null());
                            let dtypes_flags =
                                (desc.native_dtype as u32) | ((target_d as u32) << 8);
                            hip.launch_v3_embed_gather_gpu(
                                p_dev,
                                plan.plan_desc_buf.as_raw_ptr() as *const c_void,
                                std::ptr::null(),
                                sm_dev,
                                desc.sign_seed_u64,
                                out_dev,
                                aux.tensor_scale_secondary,
                                aux.post_scale_f32,
                                m as u32,
                                k as u32,
                                m as u32,
                                dtypes_flags,
                                0,
                                hip_stream,
                            )?;
                            hip.retain_uncached_arc_on_stream(hip_stream, plan);
                            return Ok(());
                        }
                    }
                }
            }
        }

        let planes_h =
            self.read_planes_cached(planes_ptr, planes_len, planes_loc, desc, hip_stream)?;

        let expected_raw = if aux.gptq_k_major {
            total_elems.div_ceil(2)
        } else {
            dtype_byte_len(desc.native_dtype, total_elems)
        };
        let mut out_bytes = vec![0u8; dtype_byte_len(target_d, total_elems)];

        if Self::is_raw_passthrough_bytes(desc, &planes_h, expected_raw) {
            let m = desc.m_rows.max(1) as usize;
            let k = desc.k_cols.max(1) as usize;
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
            let qz_h = if !aux.qzeros_ptr.is_null() {
                Some(read_ptr_to_host_with_vk(
                    aux.qzeros_ptr,
                    aux.qzeros_len_bytes,
                    aux.qzeros_loc,
                    hip_ref,
                    vk_ref,
                    hip_stream,
                )?)
            } else {
                None
            };
            let gi_h = if !aux.g_idx_ptr.is_null() {
                Some(read_ptr_to_host_with_vk(
                    aux.g_idx_ptr,
                    aux.g_idx_len_bytes,
                    aux.g_idx_loc,
                    hip_ref,
                    vk_ref,
                    hip_stream,
                )?)
            } else {
                None
            };
            let gs = aux.group_size.max(1);
            let num_blks16 = k.div_ceil(16);
            for idx in 0..total_elems {
                let rg = idx / k;
                let kg = idx % k;
                let mut val = if matches!(desc.native_dtype, LSI4_DTYPE_F8_E5M2..=LSI4_DTYPE_F64) {
                    decode_float_elem_f64(&planes_h, idx, desc.native_dtype)
                } else if aux.gptq_k_major {
                    let w = read_u32_le(&planes_h, (kg >> 3) * m + rg);
                    let nib = ((w >> ((kg & 7) * 4)) & 0xF) as u8;
                    if desc.native_dtype == LSI4_DTYPE_I4_PACKED {
                        sign_extend_i4(nib) as f64
                    } else {
                        nib as f64
                    }
                } else {
                    decode_int_fp4_elem_f32(&planes_h, idx, desc.native_dtype) as f64
                };
                let g_col = match gi_h.as_ref() {
                    Some(g) => read_u32_le(g, kg) as usize,
                    None => kg / gs,
                };
                if let Some(zb) = qz_h.as_ref() {
                    if aux.zero_dtype != 0 {
                        let mut zp =
                            if aux.scale_mode == COMP_SCALE_GROUP_KMAJ || aux.gptq_v1_plus_one {
                                let m8 = m.div_ceil(8);
                                let word = read_u32_le(zb, g_col * m8 + (rg >> 3));
                                ((word >> ((rg & 7) * 4)) & 0xF) as f64
                            } else {
                                let z_idx = if aux.scale_mode == COMP_SCALE_PER_ROW
                                    || (aux.scale_mode == COMP_SCALE_NONE && aux.scale_cols <= 1)
                                {
                                    rg
                                } else {
                                    rg * aux.scale_cols.max(1) + g_col
                                };
                                decode_int_fp4_elem_f32(zb, z_idx, aux.zero_dtype) as f64
                            };
                        if aux.gptq_v1_plus_one {
                            zp += 1.0;
                        }
                        val -= zp;
                    }
                }
                let mut sc = aux.tensor_scale_secondary_f64;
                if let Some(sb) = scale_h.as_ref() {
                    if aux.scale_mode != COMP_SCALE_NONE {
                        let si = match aux.scale_mode {
                            COMP_SCALE_PER_ROW => rg,
                            COMP_SCALE_PER_BLK16
                            | COMP_SCALE_PER_BLK16_ALT4
                            | COMP_SCALE_PER_BLK16_ALT5 => rg * num_blks16 + (kg >> 4),
                            COMP_SCALE_BLOCK2D_INV => {
                                (rg / aux.block_n.max(1)) * aux.scale_cols
                                    + (kg / aux.block_k.max(1))
                            }
                            COMP_SCALE_GROUP_ROWMAJ => rg * aux.scale_cols + g_col,
                            COMP_SCALE_GROUP_KMAJ => g_col * m + rg,
                            _ => 0,
                        };
                        sc *= decode_scale_f64(sb, si, aux.scale_dtype);
                    }
                }
                write_elem_from_f64(
                    target_d,
                    &mut out_bytes,
                    idx,
                    val * sc * aux.post_scale_f64,
                );
            }
            write_host_to_ptr_with_vk(out_ptr, &out_bytes, out_loc, hip_ref, vk_ref, hip_stream)?;
            return Ok(());
        }

        let m_global = (desc.m_rows.max(1) as usize) * (desc.num_experts.max(1) as usize);
        let k = desc.k_cols.max(1) as usize;
        let aux_comp = AuxCompanionHost::load_with_vk(&aux, k, hip_ref, vk_ref, hip_stream)?;
        let mut nat_raw = vec![0u8; dtype_byte_len(desc.native_dtype, total_elems)];
        if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0 {
            let chunks = parse_multi_chunk_dir(&planes_h)?;
            let row_w = dtype_byte_len(desc.native_dtype, desc.k_cols as usize);
            let mut row_cursor = 0usize;
            for (rel_off, blen, orig_rows) in chunks {
                let sub = &planes_h[rel_off..rel_off + blen];
                let mut chunk_desc = *desc;
                chunk_desc.m_rows = orig_rows as u32;
                chunk_desc.flags &= !DESC_FLAG_IS_MULTI_CHUNK_PLANES;
                let mut chunk_raw = Vec::new();
                decode_bitlock_v3(&chunk_desc, sub, &mut chunk_raw)?;
                let copy_len = chunk_raw.len().min(orig_rows * row_w);
                nat_raw[row_cursor * row_w..row_cursor * row_w + copy_len]
                    .copy_from_slice(&chunk_raw[..copy_len]);
                row_cursor += orig_rows;
            }
        } else {
            nat_raw.clear();
            decode_bitlock_v3(desc, &planes_h, &mut nat_raw)?;
        }

        if target_d == desc.native_dtype
            && !aux_comp.has_companions()
            && (aux.tensor_scale_secondary_f64 - 1.0).abs() == 0.0
            && (aux.post_scale_f64 - 1.0).abs() == 0.0
        {
            write_host_to_ptr_with_vk(out_ptr, &nat_raw, out_loc, hip_ref, vk_ref, hip_stream)?;
        } else {
            let post_sc = aux.post_scale_f64;
            let is_flt = matches!(desc.native_dtype, LSI4_DTYPE_F8_E5M2..=LSI4_DTYPE_F64);
            for i in 0..total_elems {
                let rg = i / k;
                let kg = i % k;
                let mut v = if is_flt {
                    decode_float_elem_f64(&nat_raw, i, desc.native_dtype)
                } else {
                    decode_int_fp4_elem_f32(&nat_raw, i, desc.native_dtype) as f64
                };
                v -= aux_comp.zp_at(rg, kg, m_global);
                v *= aux_comp.scale_at(rg, kg, m_global, k) * post_sc;
                write_elem_from_f64(target_d, &mut out_bytes, i, v);
            }
            write_host_to_ptr_with_vk(out_ptr, &out_bytes, out_loc, hip_ref, vk_ref, hip_stream)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::dyadic_bijections::clz_recover_raw_bits_f64;
    use crate::common::binary_io::extract_le_bits_u64;

    /// Verify unaligned little-endian bit extraction and `F64` leading-zero bit recovery.
    #[test]
    fn test_bit_extract_and_split_k_selection() {
        let buf = [0xAAu8, 0x55, 0xF0, 0x0F, 0x12, 0x34, 0x56, 0x78, 0x9A];
        assert_eq!(extract_le_bits_u64(&buf, 0, 8), 0xAA);
        assert_eq!(extract_le_bits_u64(&buf, 4, 12), 0x55A);

        let one = 1.5f64;
        let bits = one.to_bits();
        let e = ((bits >> 52) & 0x7FF) as u16;
        let q = ((1u64 << 52) | (bits & ((1u64 << 52) - 1))) as i64;
        assert_eq!(clz_recover_raw_bits_f64(e + 3, q), bits);

        assert_eq!(
            Lsi4Runtime::choose_mc_split_k(64, 1, 4096, LSI4_DTYPE_BF16, true, true),
            16
        );
        assert_eq!(
            Lsi4Runtime::choose_mc_split_k(64, 1, 4096, LSI4_DTYPE_F32, true, true),
            1
        );
        assert_eq!(
            Lsi4Runtime::choose_mc_split_k_for_arch(64, 1, 4096, LSI4_DTYPE_F32, true, true, true),
            16
        );
    }
}

// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Two-plane `ExactFunnel` Cauchy-Schwarz vocabulary pruning executor for language-model output heads (`lm_head`).
//!
//! Executes in chronological order from zero-copy AMD Heterogeneous-Compute Interface for Portability (`HIP`)
//! device `VRAM` 3-pass `ExactFunnel` execution (`try_exec_v3_funnel_hip`) and survivor-set interval filtering
//! (`run_exact_funnel_filter`) up to `Lsi4Runtime::exec_lm_head_funnel_desc`.
//!
//! Mathematical exactness: Evaluates `Plane-A` midpoint scores `s_A[v]` (`Pass 1`), computes conservative
//! Cauchy-Schwarz bounds `[s_A[v] - ||r_v||_2 ||x||_2, s_A[v] + ||r_v||_2 ||x||_2]` (`Pass 2`), and evaluates
//! `Plane-B` residual bits (`Pass 3`) strictly on vocabulary rows whose upper bound reaches the global maximum
//! lower bound, certifying exact `argmax` (`0.0%` greedy token divergence) without reading `Plane-B` on pruned rows.
//!
//! Used by: `crate::runtime::c_abi_exports` (`lsi4_exec_lm_head_funnel_desc`, `lsi4_lm_head_funnel`)
//! and re-exported on `Lsi4Runtime`.
//! Calls: `crate::common::{binary_io, dtypes, gpu_abi_layout}`, `crate::codec`,
//! `crate::backends::{cpu, hip}`, and `crate::runtime::{pointer_and_aux, plan_binder, linear_executor}`.

use crate::backends::cpu::{
    cpu_epilogue_apply_f64, cpu_exact_funnel_filter_f32,
    cpu_vnni_exact_funnel_exec_with_companions, decode_float_elem_f64,
};
use crate::backends::hip::stream_workspace::NUM_COLD_STAGING_SLOTS;
use crate::backends::hip::{HipBackend, HipBuffer};
use crate::backends::vulkan::{VulkanBackend, VulkanDeviceBuffer, VulkanImportedDmabuf};
use crate::codec::{parse_gpu_exec_meta_from_payload, payload_has_split3_plane_b};
use crate::common::binary_io::read_f32_le;
use crate::common::dtypes::{
    dtype_byte_len, LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32, LSI4_DTYPE_F64,
};
use crate::common::gpu_abi_layout::{
    parse_v3_payload_directory_slice, v3_plane_slice, Lsi4AuxTensors, TensorRuntimeDesc,
    DESC_FLAG_IS_MULTI_CHUNK_PLANES, LSI4_BACKEND_HIP, LSI4_BACKEND_VULKAN,
    LSI4_FUNNEL_CALL_FILTER_ROW_RANGE, LSI4_FUNNEL_CALL_INCLUDE_PLANE_B, PLANE_FLAG_CSR_PATCH,
    PLANE_FLAG_PLANE_B, PLANE_TIER_ROW_ENVELOPE,
};
use crate::runtime::linear_executor::{
    build_cpu_vnni_companion_spec, eval_v3_payload_cpu_parallel_f64,
};
use crate::runtime::plan_binder::{
    encode_act_quant_transform_kind, Lsi4LinearPlan, Lsi4Runtime, PrecompiledLinearFast, V3HipPlan,
    VulkanFunnelPlan, ACT_QUANT_BFP24_PROMOTE_BITS, ACT_QUANT_K16_ANCHOR_BIT,
    ACT_VIEW_IU8, ACT_VIEW_NONE, CDNA_ACT_TILE_STRIDE_WORDS, MC_CALL_ACCUMULATE,
    MC_CALL_INLINE_CSR, MC_CALL_SPLITK_SHIFT, RDNA4_ACT_TILE_STRIDE_WORDS,
};
use crate::runtime::pointer_and_aux::{
    classify_ptr_safe_with_vk, offset_ptr_loc, parse_multi_chunk_dir, read_ptr_to_host_with_vk,
    slice_aux_for_row_chunk, write_host_to_ptr_with_vk, AuxCompanionHost, PtrLocation, ResolvedAux,
    COMP_SCALE_BLOCK2D_INV, COMP_SCALE_NONE, COMP_SCALE_PER_BLK16, COMP_SCALE_PER_BLK16_ALT4,
    COMP_SCALE_PER_BLK16_ALT5, COMP_SCALE_PER_ROW,
};
use std::ffi::c_void;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;

impl Lsi4Runtime {
    /// Enqueue the 3-pass `ExactFunnel` GPU kernel sequence (`Plane-A` screening GEMM -> `X` L2 norm +
    /// Cauchy-Schwarz row filter -> surviving-row `Plane-B` accumulation -> output epilogue) across
    /// prebound single-chunk or multi-chunk `(row_off, chunk_rows, planes_dev, _, plan)` items.
    ///
    /// Mathematical exactness: At `N = 1` on RDNA 4 with `INT8` `subfmt 7` `Plane-A` and compact `Plane-B`
    /// (`BF16`/`FP16`/`FP32`) `Plane-B`, launches multi-workgroup Pass-2A (`launch_exact_funnel_norm_max_mark_n1_multiwg_f32`
    /// with `act_nat_tiles_out = null` and self-resetting atomic arrival counter `wg_done_counter`, `0` per-token
    /// `hipMemsetAsync`) followed by Pass-2B (`launch_exact_funnel_mark_surv_n1_f32`) and dedicated `K`-parallel
    /// survivor Pass-3 (`launch_rdna4_funnel_int8_p3_n1_mc`), preserving `launch_rdna4_funnel_pass3_mc` for
    /// `N > 1`, non-`Plane-B` `Plane-B`, or dense non-survivor dispatches.
    ///
    /// Used by: `try_exec_v3_funnel_hip` and `exec_lm_head_funnel_plan_with_mem`.
    /// Calls: `HipStreamExecWorkspace::ensure_funnel_n1_wg_ws`,
    /// `HipBackend::launch_rdna4_funnel_int8_pa_n1_mc`,
    /// `HipBackend::launch_exact_funnel_norm_max_mark_n1_multiwg_f32`,
    /// `HipBackend::launch_exact_funnel_mark_surv_n1_f32`,
    /// `HipBackend::launch_rdna4_funnel_int8_p3_n1_mc`,
    /// `HipBackend::launch_rdna4_funnel_pass3_mc`,
    /// `HipBackend::launch_v3_compressed_gemm_f32`, `HipBackend::launch_x_l2_norm_f32`,
    /// `HipBackend::launch_exact_funnel_filter_f32`, `HipBackend::launch_epilogue_f32_to_out`,
    /// `HipBackend::copy_d2d_async`, `HipBackend::download_bytes_async`,
    /// `HipBackend::stream_synchronize`, and `HipBackend::device_synchronize`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_prebound_funnel_chunks_on_hip(
        &self,
        chunk_items: &[(usize, usize, *const c_void, Option<HipBuffer<u8>>, Arc<V3HipPlan>)],
        native_dtype: u8,
        tensor_scale_secondary: f32,
        post_scale_f32: f32,
        x_dev: *const c_void,
        b_dev: *const c_void,
        b_dtype: u8,
        y_dev: *mut c_void,
        act_d: u8,
        out_d: u8,
        m: usize,
        n: usize,
        k: usize,
        hip: &HipBackend,
        hip_stream: *mut c_void,
        is_vocab_head: bool,
        mut out_n_surv_opt: Option<&mut u64>,
    ) -> Result<(), String> {
        let dtypes_packed = (native_dtype as u32) | ((act_d as u32) << 8);
        let mut total_surv = 0usize;
        let want_surv_count = out_n_surv_opt.is_some();

        if chunk_items
            .iter()
            .all(|c| c.4.can_run_funnel_mc && c.4.downstream_alpha_f32 > 0.0)
        {
            hip.with_stream_workspace(hip_stream, |ws| -> Result<(), String> {
                ws.invalidate_act_cache();
                let (wg_partials_ptr, wg_done_counter_ptr) = if hip.has_rdna4_n1_funnel() {
                    ws.ensure_funnel_n1_wg_ws(hip, hip_stream)?
                } else {
                    (std::ptr::null_mut(), std::ptr::null_mut())
                };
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
                let out_stride = if chunk_items.len() > 1 { m as u32 } else { 0u32 };
                let use_fp32_u128 = native_dtype == LSI4_DTYPE_F32;
                let nonfinite_scales = !tensor_scale_secondary.is_finite() || !post_scale_f32.is_finite();
                let all_zero_err = chunk_items.iter().all(|c| c.4.all_zero_err);
                let need_filter = is_vocab_head
                    && !nonfinite_scales
                    && !all_zero_err
                    && tensor_scale_secondary != 0.0
                    && post_scale_f32 != 0.0;
                let use_rdna4_n1_fused = n == 1
                    && hip.has_rdna4_n1_funnel()
                    && !any_h64
                    && !nonfinite_scales
                    && (need_filter || !use_fp32_u128)
                    && chunk_items.iter().all(|c| c.4.funnel_plane_a_int8_only);
                let use_rdna4_n1_plane_b =
                    use_rdna4_n1_fused && chunk_items.iter().all(|c| c.4.funnel_b_is_plane_b);

                let need_eager_act_quant =
                    !use_rdna4_n1_fused || (!is_vocab_head && !use_rdna4_n1_plane_b);
                let skip_act_nat = !need_eager_act_quant
                    && !(use_rdna4_n1_fused && !use_rdna4_n1_plane_b && need_filter);
                let mut act_nat_ptr = if skip_act_nat {
                    std::ptr::null_mut()
                } else {
                    ws.ensure_act_nat(hip, hip_stream, act_tile_bytes)?
                };
                let act_h64_ptr = if any_h64 {
                    ws.ensure_act_h64(hip, hip_stream, act_tile_bytes)?
                } else {
                    std::ptr::null_mut()
                };
                let quant_act_tiles_on_stream =
                    |act_nat_out: *mut c_void| -> Result<(), String> {
                        let promote_bfp24 = ACT_QUANT_BFP24_PROMOTE_BITS;
                        let k16_bit = if hip.is_rdna4() {
                            ACT_QUANT_K16_ANCHOR_BIT
                        } else {
                            0u32
                        };
                        let tk_enc = encode_act_quant_transform_kind(
                            promote_bfp24 | k16_bit,
                            if any_h64 { 1u32 } else { 0u32 },
                            ACT_VIEW_IU8,
                            if any_h64 { ACT_VIEW_IU8 } else { ACT_VIEW_NONE },
                        );
                        hip.launch_h64_quant_act_tiles(
                            x_dev,
                            std::ptr::null(),
                            if any_h64 { sm_dev } else { std::ptr::null() },
                            0,
                            act_nat_out,
                            act_h64_ptr,
                            std::ptr::null_mut(),
                            1.0,
                            n as u32,
                            k as u32,
                            act_d as u32,
                            tk_enc,
                            hip_stream,
                        )
                    };
                if need_eager_act_quant {
                    quant_act_tiles_on_stream(act_nat_ptr)?;
                }

                // Body `LinearWeight2D` layers keep `Pass-3` single-launch dense execution across all `M` rows
                // (zero norm/filter workspace, zero survival synchronization, zero Pass-1 `f32` accumulation).
                if !is_vocab_head {
                    let multi_chunk_bit = if chunk_items.len() > 1 {
                        LSI4_FUNNEL_CALL_FILTER_ROW_RANGE
                    } else {
                        0u32
                    };
                    let include_plane_b = if nonfinite_scales || !all_zero_err {
                        LSI4_FUNNEL_CALL_INCLUDE_PLANE_B
                    } else {
                        0u32
                    };
                    let p3_flags = include_plane_b | multi_chunk_bit;
                    for &(row_off, cm, planes_dev, _, ref plan) in chunk_items {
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
                        let dtypes_funnel = (native_dtype as u32)
                            | ((act_d as u32) << 8)
                            | ((out_d as u32) << 16)
                            | ((chunk_b_dt as u32) << 24);
                        if use_rdna4_n1_plane_b && !nonfinite_scales {
                            hip.launch_rdna4_funnel_int8_p3_n1_mc(
                                use_fp32_u128,
                                planes_dev,
                                plan.plan_desc_buf.as_raw_ptr() as *const c_void,
                                std::ptr::null(),
                                std::ptr::null(),
                                x_dev,
                                chunk_bias,
                                y_dev,
                                tensor_scale_secondary,
                                post_scale_f32,
                                cm as u32,
                                k as u32,
                                cm as u32,
                                dtypes_funnel,
                                p3_flags,
                                row_off as u32,
                                out_stride,
                                hip_stream,
                            )?;
                        } else {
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
                                tensor_scale_secondary,
                                post_scale_f32,
                                cm as u32,
                                n as u32,
                                k as u32,
                                cm as u32,
                                dtypes_funnel,
                                p3_flags,
                                row_off as u32,
                                out_stride,
                                hip_stream,
                            )?;
                        }
                    }
                    if want_surv_count {
                        total_surv = m * n;
                    }
                    return Ok(());
                }

                if nonfinite_scales || (!need_filter && use_fp32_u128) {
                    for &(row_off, cm, planes_dev, _, ref plan) in chunk_items {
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
                        let dtypes_funnel = (native_dtype as u32)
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
                            tensor_scale_secondary,
                            post_scale_f32,
                            cm as u32,
                            n as u32,
                            k as u32,
                            cm as u32,
                            dtypes_funnel,
                            if nonfinite_scales { 2u32 } else { 0u32 },
                            row_off as u32,
                            out_stride,
                            hip_stream,
                        )?;
                    }
                    if nonfinite_scales && want_surv_count {
                        total_surv = m * n;
                    }
                    return Ok(());
                }

                let c_acc_ptr = if need_filter {
                    ws.ensure_c_acc(hip, hip_stream, (m * n * 4).max(4))?
                } else {
                    std::ptr::null_mut()
                };
                let global_row_err_ptr: *const c_void = if !need_filter {
                    std::ptr::null()
                } else if chunk_items.len() == 1 {
                    chunk_items[0].4.row_err_buf.as_ref().unwrap().as_raw_ptr() as *const c_void
                } else {
                    let gp = ws.ensure_funnel_row_err(hip, hip_stream, (m * 4).max(4))?;
                    for &(row_off, cm, _, _, ref plan) in chunk_items {
                        let reb = plan.row_err_buf.as_ref().unwrap();
                        hip.copy_d2d_async(
                            unsafe { gp.byte_add(row_off * 4) },
                            reb.as_raw_ptr() as *const c_void,
                            cm * 4,
                            hip_stream,
                        )?;
                    }
                    gp as *const c_void
                };

                for &(row_off, cm, planes_dev, _, ref plan) in chunk_items {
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
                    let dtypes_funnel = (native_dtype as u32)
                        | ((act_d as u32) << 8)
                        | ((out_d as u32) << 16)
                        | ((chunk_b_dt as u32) << 24);
                    if use_rdna4_n1_fused {
                        hip.launch_rdna4_funnel_int8_pa_n1_mc(
                            planes_dev,
                            plan.plan_desc_buf.as_raw_ptr() as *const c_void,
                            x_dev,
                            chunk_bias,
                            c_acc_ptr as *mut f32,
                            y_dev,
                            tensor_scale_secondary,
                            post_scale_f32,
                            cm as u32,
                            k as u32,
                            dtypes_funnel,
                            row_off as u32,
                            out_stride,
                            hip_stream,
                        )?;
                    } else {
                        hip.launch_rdna4_funnel_plane_a_mc(
                            plan.funnel_plane_a_int8_only,
                            planes_dev,
                            plan.plan_desc_buf.as_raw_ptr() as *const c_void,
                            act_nat_ptr as *const c_void,
                            if any_h64 {
                                act_h64_ptr as *const c_void
                            } else {
                                std::ptr::null()
                            },
                            chunk_bias,
                            c_acc_ptr as *mut f32,
                            y_dev,
                            tensor_scale_secondary,
                            post_scale_f32,
                            cm as u32,
                            n as u32,
                            k as u32,
                            dtypes_funnel,
                            row_off as u32,
                            out_stride,
                            hip_stream,
                        )?;
                    }
                }

                if !need_filter {
                    return Ok(());
                }

                let cap = m.min(4096) as u32;
                let (b_xn, b_mlb, b_si, b_ns) =
                    ws.ensure_funnel_buffers(hip, hip_stream, n, cap as usize)?;
                if use_rdna4_n1_fused {
                    let act_cfg = (act_d as u32) | (1u32 << 8);
                    let pass2_act_nat_out = if use_rdna4_n1_plane_b {
                        std::ptr::null_mut()
                    } else {
                        act_nat_ptr
                    };
                    hip.launch_exact_funnel_norm_max_mark_n1_multiwg_f32(
                        x_dev,
                        c_acc_ptr as *const f32,
                        global_row_err_ptr as *const f32,
                        pass2_act_nat_out,
                        b_xn as *mut f32,
                        b_mlb as *mut f32,
                        b_ns as *mut u32,
                        wg_partials_ptr,
                        wg_done_counter_ptr,
                        m as u32,
                        k as u32,
                        act_cfg,
                        hip_stream,
                    )?;
                    hip.launch_exact_funnel_mark_surv_n1_f32(
                        c_acc_ptr as *const f32,
                        global_row_err_ptr as *const f32,
                        b_xn as *const f32,
                        b_mlb as *const f32,
                        b_si as *mut u32,
                        b_ns as *mut u32,
                        m as u32,
                        cap,
                        hip_stream,
                    )?;
                } else {
                    hip.launch_x_l2_norm_f32(
                        x_dev,
                        b_xn,
                        n as u32,
                        k as u32,
                        act_d as u32,
                        hip_stream,
                    )?;
                    hip.launch_exact_funnel_filter_f32(
                        c_acc_ptr as *const c_void,
                        global_row_err_ptr,
                        b_xn as *const c_void,
                        b_mlb,
                        b_si,
                        b_ns,
                        m as u32,
                        n as u32,
                        cap,
                        hip_stream,
                    )?;
                }

                let multi_chunk_bit = if chunk_items.len() > 1 {
                    LSI4_FUNNEL_CALL_FILTER_ROW_RANGE
                } else {
                    0u32
                };
                let surv_flags = LSI4_FUNNEL_CALL_INCLUDE_PLANE_B
                    | multi_chunk_bit
                    | (cap << MC_CALL_SPLITK_SHIFT);

                if want_surv_count {
                    let mut ns_vec = vec![0u32; n];
                    hip.download_bytes_async(
                        bytemuck::cast_slice_mut(&mut ns_vec),
                        b_ns as *const c_void,
                        hip_stream,
                    )?;
                    if !hip_stream.is_null() {
                        hip.stream_synchronize(hip_stream)?;
                    } else {
                        hip.device_synchronize()?;
                    }
                    total_surv = ns_vec.iter().map(|&c| (c as usize).min(m)).sum();
                    let max_got = ns_vec.iter().copied().max().unwrap_or(0);
                    if total_surv > 0 {
                        let dense_overflow = max_got > cap;
                        if dense_overflow && act_nat_ptr.is_null() {
                            act_nat_ptr = ws.ensure_act_nat(hip, hip_stream, act_tile_bytes)?;
                            quant_act_tiles_on_stream(act_nat_ptr)?;
                        }
                        for &(row_off, cm, planes_dev, _, ref plan) in chunk_items {
                            let (chunk_bias, chunk_b_dt) = if !b_dev.is_null() && b_dtype != 0 {
                                (
                                    unsafe {
                                        b_dev.byte_add(row_off * dtype_byte_len(b_dtype, 1))
                                    },
                                    b_dtype,
                                )
                            } else if let Some(ref eb) = plan.emb_bias_buf {
                                (eb.as_raw_ptr() as *const c_void, plan.emb_bias_dtype)
                            } else {
                                (std::ptr::null(), 0u8)
                            };
                            let dtypes_funnel = (native_dtype as u32)
                                | ((act_d as u32) << 8)
                                | ((out_d as u32) << 16)
                                | ((chunk_b_dt as u32) << 24);
                            if use_rdna4_n1_plane_b && !dense_overflow {
                                hip.launch_rdna4_funnel_int8_p3_n1_mc(
                                    use_fp32_u128,
                                    planes_dev,
                                    plan.plan_desc_buf.as_raw_ptr() as *const c_void,
                                    b_si as *const c_void,
                                    b_ns as *const c_void,
                                    x_dev,
                                    chunk_bias,
                                    y_dev,
                                    tensor_scale_secondary,
                                    post_scale_f32,
                                    cm as u32,
                                    k as u32,
                                    max_got,
                                    dtypes_funnel,
                                    surv_flags,
                                    row_off as u32,
                                    out_stride,
                                    hip_stream,
                                )?;
                            } else {
                                hip.launch_rdna4_funnel_pass3_mc(
                                    plan.funnel_uses_int8_plane_a,
                                    use_fp32_u128,
                                    planes_dev,
                                    plan.plan_desc_buf.as_raw_ptr() as *const c_void,
                                    if dense_overflow {
                                        std::ptr::null()
                                    } else {
                                        b_si as *const c_void
                                    },
                                    if dense_overflow {
                                        std::ptr::null()
                                    } else {
                                        b_ns as *const c_void
                                    },
                                    act_nat_ptr as *const c_void,
                                    if any_h64 {
                                        act_h64_ptr as *const c_void
                                    } else {
                                        std::ptr::null()
                                    },
                                    chunk_bias,
                                    y_dev,
                                    tensor_scale_secondary,
                                    post_scale_f32,
                                    cm as u32,
                                    n as u32,
                                    k as u32,
                                    if dense_overflow { cm as u32 } else { max_got },
                                    dtypes_funnel,
                                    if dense_overflow {
                                        LSI4_FUNNEL_CALL_INCLUDE_PLANE_B
                                    } else {
                                        surv_flags
                                    },
                                    row_off as u32,
                                    out_stride,
                                    hip_stream,
                                )?;
                            }
                        }
                    }
                } else {
                    for &(row_off, cm, planes_dev, _, ref plan) in chunk_items {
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
                        let dtypes_funnel = (native_dtype as u32)
                            | ((act_d as u32) << 8)
                            | ((out_d as u32) << 16)
                            | ((chunk_b_dt as u32) << 24);
                        if use_rdna4_n1_plane_b {
                            hip.launch_rdna4_funnel_int8_p3_n1_mc(
                                use_fp32_u128,
                                planes_dev,
                                plan.plan_desc_buf.as_raw_ptr() as *const c_void,
                                b_si as *const c_void,
                                b_ns as *const c_void,
                                x_dev,
                                chunk_bias,
                                y_dev,
                                tensor_scale_secondary,
                                post_scale_f32,
                                cm as u32,
                                k as u32,
                                cap.min(cm as u32),
                                dtypes_funnel,
                                surv_flags,
                                row_off as u32,
                                out_stride,
                                hip_stream,
                            )?;
                        } else {
                            hip.launch_rdna4_funnel_pass3_mc(
                                plan.funnel_uses_int8_plane_a,
                                use_fp32_u128,
                                planes_dev,
                                plan.plan_desc_buf.as_raw_ptr() as *const c_void,
                                b_si as *const c_void,
                                b_ns as *const c_void,
                                act_nat_ptr as *const c_void,
                                if any_h64 {
                                    act_h64_ptr as *const c_void
                                } else {
                                    std::ptr::null()
                                },
                                chunk_bias,
                                y_dev,
                                tensor_scale_secondary,
                                post_scale_f32,
                                cm as u32,
                                n as u32,
                                k as u32,
                                cm as u32,
                                dtypes_funnel,
                                surv_flags,
                                row_off as u32,
                                out_stride,
                                hip_stream,
                            )?;
                        }
                    }
                }
                Ok(())
            })?;
            if let Some(ref mut ns_out) = out_n_surv_opt {
                **ns_out = total_surv as u64;
            }
            return Ok(());
        }

        if out_d != LSI4_DTYPE_F32 {
            return Err(format!(
                "non-Matrix-Core HIP ExactFunnel fallback refuses two-pass FP32 -> out_dtype={} double-rounding",
                out_d
            ));
        }

        if chunk_items.len() == 1 {
            let (_, _, planes_dev, _, ref plan) = chunk_items[0];
            let row_err_buf = plan.row_err_buf.as_ref().unwrap();
            hip.with_stream_workspace(hip_stream, |ws| -> Result<(), String> {
                let c_acc_ptr = ws.ensure_c_acc(hip, hip_stream, (m * n * 4).max(4))?;
                hip.launch_v3_compressed_gemm_f32(
                    planes_dev,
                    plan.plan_desc_buf.as_raw_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    x_dev,
                    c_acc_ptr,
                    tensor_scale_secondary,
                    m as u32,
                    n as u32,
                    k as u32,
                    dtypes_packed,
                    0u32,
                    m as u32,
                    std::ptr::null(),
                    0,
                    m as u32,
                    hip_stream,
                )?;

                if !plan.all_zero_err {
                    let cap = m.min(4096) as u32;
                    let (b_xn, b_mlb, b_si, b_ns) =
                        ws.ensure_funnel_buffers(hip, hip_stream, n, cap as usize)?;
                    hip.launch_x_l2_norm_f32(
                        x_dev,
                        b_xn,
                        n as u32,
                        k as u32,
                        act_d as u32,
                        hip_stream,
                    )?;
                    hip.launch_exact_funnel_filter_f32(
                        c_acc_ptr as *const c_void,
                        row_err_buf.as_raw_ptr(),
                        b_xn as *const c_void,
                        b_mlb,
                        b_si,
                        b_ns,
                        m as u32,
                        n as u32,
                        cap,
                        hip_stream,
                    )?;
                    if want_surv_count {
                        let mut ns_vec = vec![0u32; n];
                        hip.download_bytes_async(
                            bytemuck::cast_slice_mut(&mut ns_vec),
                            b_ns as *const c_void,
                            hip_stream,
                        )?;
                        if !hip_stream.is_null() {
                            hip.stream_synchronize(hip_stream)?;
                        } else {
                            hip.device_synchronize()?;
                        }
                        total_surv = ns_vec.iter().map(|&c| (c as usize).min(m)).sum();
                        let max_got = ns_vec.iter().copied().max().unwrap_or(0);
                        if total_surv > 0 {
                            if max_got <= cap {
                                let call_flags = MC_CALL_ACCUMULATE | (cap << MC_CALL_SPLITK_SHIFT);
                                hip.launch_v3_compressed_gemm_f32(
                                    planes_dev,
                                    plan.plan_desc_buf.as_raw_ptr(),
                                    b_si as *const c_void,
                                    b_ns as *const c_void,
                                    x_dev,
                                    c_acc_ptr,
                                    tensor_scale_secondary,
                                    m as u32,
                                    n as u32,
                                    k as u32,
                                    dtypes_packed,
                                    call_flags,
                                    max_got,
                                    std::ptr::null(),
                                    0,
                                    m as u32,
                                    hip_stream,
                                )?;
                            } else {
                                hip.launch_v3_compressed_gemm_f32(
                                    planes_dev,
                                    plan.plan_desc_buf.as_raw_ptr(),
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    x_dev,
                                    c_acc_ptr,
                                    tensor_scale_secondary,
                                    m as u32,
                                    n as u32,
                                    k as u32,
                                    dtypes_packed,
                                    MC_CALL_ACCUMULATE,
                                    m as u32,
                                    std::ptr::null(),
                                    0,
                                    m as u32,
                                    hip_stream,
                                )?;
                            }
                        }
                    } else {
                        let call_flags = MC_CALL_ACCUMULATE | (cap << MC_CALL_SPLITK_SHIFT);
                        hip.launch_v3_compressed_gemm_f32(
                            planes_dev,
                            plan.plan_desc_buf.as_raw_ptr(),
                            b_si as *const c_void,
                            b_ns as *const c_void,
                            x_dev,
                            c_acc_ptr,
                            tensor_scale_secondary,
                            m as u32,
                            n as u32,
                            k as u32,
                            dtypes_packed,
                            call_flags,
                            cap,
                            std::ptr::null(),
                            0,
                            m as u32,
                            hip_stream,
                        )?;
                    }
                }

                hip.launch_epilogue_f32_to_out(
                    c_acc_ptr as *const c_void,
                    b_dev,
                    y_dev,
                    post_scale_f32,
                    m as u32,
                    n as u32,
                    b_dtype as u32,
                    LSI4_DTYPE_F32 as u32,
                    1,
                    hip_stream,
                )
            })?;
        } else {
            hip.with_stream_workspace(hip_stream, |ws| -> Result<(), String> {
                let c_acc_ptr = ws.ensure_c_acc(hip, hip_stream, (m * n * 4).max(4))?;
                let global_row_err_ptr =
                    ws.ensure_funnel_row_err(hip, hip_stream, (m * 4).max(4))?;
                let mut all_zero_err = true;
                for &(row_off, cm, planes_dev, _, ref plan) in chunk_items {
                    if !plan.all_zero_err {
                        all_zero_err = false;
                    }
                    let reb = plan.row_err_buf.as_ref().unwrap();
                    hip.copy_d2d_async(
                        unsafe { global_row_err_ptr.byte_add(row_off * 4) },
                        reb.as_raw_ptr() as *const c_void,
                        cm * 4,
                        hip_stream,
                    )?;
                    hip.launch_v3_compressed_gemm_f32(
                        planes_dev,
                        plan.plan_desc_buf.as_raw_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        x_dev,
                        c_acc_ptr,
                        tensor_scale_secondary,
                        cm as u32,
                        n as u32,
                        k as u32,
                        dtypes_packed,
                        0u32,
                        cm as u32,
                        std::ptr::null(),
                        row_off as u32,
                        m as u32,
                        hip_stream,
                    )?;
                }

                if !all_zero_err {
                    let cap = m.min(4096) as u32;
                    let (b_xn, b_mlb, b_si, b_ns) =
                        ws.ensure_funnel_buffers(hip, hip_stream, n, cap as usize)?;
                    hip.launch_x_l2_norm_f32(
                        x_dev,
                        b_xn,
                        n as u32,
                        k as u32,
                        act_d as u32,
                        hip_stream,
                    )?;
                    hip.launch_exact_funnel_filter_f32(
                        c_acc_ptr as *const c_void,
                        global_row_err_ptr as *const c_void,
                        b_xn as *const c_void,
                        b_mlb,
                        b_si,
                        b_ns,
                        m as u32,
                        n as u32,
                        cap,
                        hip_stream,
                    )?;
                    if want_surv_count {
                        let mut ns_vec = vec![0u32; n];
                        hip.download_bytes_async(
                            bytemuck::cast_slice_mut(&mut ns_vec),
                            b_ns as *const c_void,
                            hip_stream,
                        )?;
                        if !hip_stream.is_null() {
                            hip.stream_synchronize(hip_stream)?;
                        } else {
                            hip.device_synchronize()?;
                        }
                        total_surv = ns_vec.iter().map(|&c| (c as usize).min(m)).sum();
                        let max_got = ns_vec.iter().copied().max().unwrap_or(0);
                        if total_surv > 0 {
                            if max_got <= cap {
                                let call_flags = MC_CALL_ACCUMULATE
                                    | MC_CALL_INLINE_CSR
                                    | (cap << MC_CALL_SPLITK_SHIFT);
                                for &(row_off, cm, planes_dev, _, ref plan) in chunk_items {
                                    hip.launch_v3_compressed_gemm_f32(
                                        planes_dev,
                                        plan.plan_desc_buf.as_raw_ptr(),
                                        b_si as *const c_void,
                                        b_ns as *const c_void,
                                        x_dev,
                                        c_acc_ptr,
                                        tensor_scale_secondary,
                                        cm as u32,
                                        n as u32,
                                        k as u32,
                                        dtypes_packed,
                                        call_flags,
                                        max_got,
                                        std::ptr::null(),
                                        row_off as u32,
                                        m as u32,
                                        hip_stream,
                                    )?;
                                }
                            } else {
                                for &(row_off, cm, planes_dev, _, ref plan) in chunk_items {
                                    hip.launch_v3_compressed_gemm_f32(
                                        planes_dev,
                                        plan.plan_desc_buf.as_raw_ptr(),
                                        std::ptr::null(),
                                        std::ptr::null(),
                                        x_dev,
                                        c_acc_ptr,
                                        tensor_scale_secondary,
                                        cm as u32,
                                        n as u32,
                                        k as u32,
                                        dtypes_packed,
                                        MC_CALL_ACCUMULATE,
                                        cm as u32,
                                        std::ptr::null(),
                                        row_off as u32,
                                        m as u32,
                                        hip_stream,
                                    )?;
                                }
                            }
                        }
                    } else {
                        let call_flags = MC_CALL_ACCUMULATE
                            | MC_CALL_INLINE_CSR
                            | (cap << MC_CALL_SPLITK_SHIFT);
                        for &(row_off, cm, planes_dev, _, ref plan) in chunk_items {
                            hip.launch_v3_compressed_gemm_f32(
                                planes_dev,
                                plan.plan_desc_buf.as_raw_ptr(),
                                b_si as *const c_void,
                                b_ns as *const c_void,
                                x_dev,
                                c_acc_ptr,
                                tensor_scale_secondary,
                                cm as u32,
                                n as u32,
                                k as u32,
                                dtypes_packed,
                                call_flags,
                                cap,
                                std::ptr::null(),
                                row_off as u32,
                                m as u32,
                                hip_stream,
                            )?;
                        }
                    }
                }

                hip.launch_epilogue_f32_to_out(
                    c_acc_ptr as *const c_void,
                    b_dev,
                    y_dev,
                    post_scale_f32,
                    m as u32,
                    n as u32,
                    b_dtype as u32,
                    LSI4_DTYPE_F32 as u32,
                    1,
                    hip_stream,
                )
            })?;
        }

        if let Some(ref mut ns_out) = out_n_surv_opt {
            **ns_out = total_surv as u64;
        }
        Ok(())
    }
    /// Execute a 3-pass `ExactFunnel` language-model head projection directly inside AMD HIP `VRAM`
    /// across single- or multi-chunk V3 payloads (`0` host synchronization when `out_n_surv_opt` is `None`).
    ///
    /// Lifetime exactness: Stages non-resident host planes into persistent tagged `ColdStagingSlot`
    /// buffers (`0` `hipMalloc` churn) and retains uniquely owned uncached `Arc<V3HipPlan>` plans on
    /// `hip_stream`'s `keepalive_ring` until stream completion.
    ///
    /// Used by: `Lsi4Runtime::exec_lm_head_funnel_desc`.
    /// Calls: `Lsi4Runtime::begin_non_sibling_step_seq_on_hip`, `Lsi4Runtime::stage_cold_host_slice_on_hip`,
    /// `Lsi4Runtime::try_get_or_build_v3_hip_plan`, `HipBackend::launch_v3_compressed_gemm_f32`,
    /// `HipBackend::launch_x_l2_norm_f32`, `HipBackend::launch_exact_funnel_filter_f32`,
    /// `HipBackend::launch_epilogue_f32_to_out`, and `HipBackend::retain_uncached_arc_on_stream`.
    #[allow(clippy::too_many_arguments)]
    fn try_exec_v3_funnel_hip(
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
        hip: &HipBackend,
        hip_stream: *mut c_void,
        out_n_surv_opt: Option<&mut u64>,
    ) -> Result<bool, String> {
        if !matches!(act_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
            || !matches!(out_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
        {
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
                if plan.row_err_buf.is_none()
                    || !plan.has_plane_b
                    || plan.csr_ro_buf.is_some()
                    || ((plan.funnel_b_is_plane_b || out_d != LSI4_DTYPE_F32)
                        && !plan.can_run_funnel_mc)
                {
                    return Ok(false);
                }
                raw_chunks.push((row_cursor, chunk_rows, sub_desc, sub_ptr, blen, sub_loc, plan));
                row_cursor += chunk_rows;
            }
            if row_cursor != m {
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
            if plan.row_err_buf.is_none()
                || !plan.has_plane_b
                || plan.csr_ro_buf.is_some()
                || ((plan.funnel_b_is_plane_b || out_d != LSI4_DTYPE_F32)
                    && !plan.can_run_funnel_mc)
            {
                return Ok(false);
            }
            raw_chunks.push((0, m, *desc, planes_ptr, planes_len, planes_loc, plan));
        }

        let step_seq = self.begin_non_sibling_step_seq_on_hip(hip, hip_stream, None);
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
                            0,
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

        self.exec_prebound_funnel_chunks_on_hip(
            &chunk_items,
            desc.native_dtype,
            aux.tensor_scale_secondary,
            aux.post_scale_f32,
            x_dev,
            b_dev,
            b_dtype,
            y_dev,
            act_d,
            out_d,
            m,
            n,
            k,
            hip,
            hip_stream,
            desc.role == crate::codec::descriptor_types::TensorRole::EmbedOrTiedLmHead as u8,
            out_n_surv_opt,
        )?;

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

    /// Filter surviving vocabulary row indices per token column using conservative Cauchy-Schwarz
    /// `f32` upper/lower bounds on HIP (`m >= 1024`) or CPU (`cpu_exact_funnel_filter_f32`).
    ///
    /// Used by: `Lsi4Runtime::exec_lm_head_funnel_desc`.
    /// Calls: `HipBackend::launch_exact_funnel_filter_f32`, `cpu_exact_funnel_filter_f32`.
    fn run_exact_funnel_filter(
        &self,
        scores_colmajor: &[f32],
        row_err_f32: &[f32],
        x_l2_norms: &[f32],
        m: usize,
        n: usize,
        hip_stream: *mut c_void,
    ) -> Result<(Vec<Vec<u32>>, usize), String> {
        if self.active_backend == LSI4_BACKEND_HIP && m >= 1024 {
            if let Some(hip) = self.hip.as_ref() {
                let cap = m.min(1024) as u32;
                let b_sc = hip.alloc_bytes(m * n * 4)?;
                hip.upload_bytes_async(
                    b_sc.as_raw_ptr(),
                    bytemuck::cast_slice(scores_colmajor),
                    hip_stream,
                )?;
                let b_er = hip.alloc_bytes(m * 4)?;
                hip.upload_bytes_async(
                    b_er.as_raw_ptr(),
                    bytemuck::cast_slice(row_err_f32),
                    hip_stream,
                )?;
                let b_xn = hip.alloc_bytes(n * 4)?;
                hip.upload_bytes_async(
                    b_xn.as_raw_ptr(),
                    bytemuck::cast_slice(x_l2_norms),
                    hip_stream,
                )?;
                let b_mlb = hip.alloc_bytes(n * 4)?;
                let neg_inf = vec![0xFF80_0000u32; n];
                hip.upload_bytes_async(
                    b_mlb.as_raw_ptr(),
                    bytemuck::cast_slice(&neg_inf),
                    hip_stream,
                )?;
                let b_si = hip.alloc_bytes(n * (cap as usize) * 4)?;
                let b_ns = hip.alloc_bytes(n * 4)?;
                hip.memset_zero_async(b_ns.as_raw_ptr(), n * 4, hip_stream)?;
                hip.launch_exact_funnel_filter_f32(
                    b_sc.as_raw_ptr(),
                    b_er.as_raw_ptr(),
                    b_xn.as_raw_ptr(),
                    b_mlb.as_raw_ptr(),
                    b_si.as_raw_ptr(),
                    b_ns.as_raw_ptr(),
                    m as u32,
                    n as u32,
                    cap,
                    hip_stream,
                )?;
                let mut ns_vec = vec![0u32; n];
                hip.download_bytes_async(
                    bytemuck::cast_slice_mut(&mut ns_vec),
                    b_ns.as_raw_ptr(),
                    hip_stream,
                )?;
                if !hip_stream.is_null() {
                    hip.stream_synchronize(hip_stream)?;
                } else {
                    hip.device_synchronize()?;
                }
                let max_got = ns_vec.iter().copied().max().unwrap_or(0);
                if max_got == 0 {
                    return Ok((vec![Vec::new(); n], 0));
                }
                if max_got <= cap {
                    let mut si_vec = vec![0u32; n * (cap as usize)];
                    hip.download_bytes_async(
                        bytemuck::cast_slice_mut(&mut si_vec),
                        b_si.as_raw_ptr(),
                        hip_stream,
                    )?;
                    if !hip_stream.is_null() {
                        hip.stream_synchronize(hip_stream)?;
                    } else {
                        hip.device_synchronize()?;
                    }
                    let mut out = Vec::with_capacity(n);
                    let mut tot = 0usize;
                    for col in 0..n {
                        let c = ns_vec[col] as usize;
                        tot += c;
                        out.push(si_vec[col * (cap as usize)..col * (cap as usize) + c].to_vec());
                    }
                    return Ok((out, tot));
                }
            }
        }
        Ok(cpu_exact_funnel_filter_f32(
            scores_colmajor,
            row_err_f32,
            x_l2_norms,
            m,
            n,
        ))
    }

    /// Execute a language-model output head (`lm_head`) projection `[n_tokens, k_cols] -> [n_tokens, m_rows]`
    /// with mathematically certified two-plane `ExactFunnel` pruning when `PLANE_TIER_ROW_ENVELOPE` and
    /// `PLANE_FLAG_PLANE_B` are present, writing total surviving candidate rows into `out_n_surv_opt`.
    ///
    /// Delegates seamlessly to `Lsi4Runtime::exec_linear_desc` when single-plane or non-funnel weights are supplied.
    ///
    /// Used by: `c_abi_exports::lsi4_exec_lm_head_funnel_desc`, `c_abi_exports::lsi4_lm_head_funnel`,
    /// and `ExactFunnel` parity tests.
    /// Calls: `Lsi4Runtime::try_exec_v3_funnel_hip`, `Lsi4Runtime::run_exact_funnel_filter`,
    /// `build_cpu_vnni_companion_spec`, `cpu_vnni_exact_funnel_exec_with_companions`,
    /// `eval_v3_payload_cpu_parallel_f64`, `eval_v3_plane_cpu_f32`, `Lsi4Runtime::exec_linear_desc`.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_lm_head_funnel_desc(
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
        out_n_surv_opt: Option<&mut u64>,
    ) -> Result<(), String> {
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        let n = n_tokens as usize;
        if m == 0 || k == 0 {
            return Err("invalid shape in lsi4_exec_lm_head_funnel_desc".to_string());
        }
        if n == 0 {
            if let Some(ns) = out_n_surv_opt {
                *ns = 0;
            }
            return Ok(());
        }
        if planes_ptr.is_null() || x_ptr.is_null() || y_ptr.is_null() {
            return Err("null tensor pointer in lsi4_exec_lm_head_funnel_desc".to_string());
        }

        let act_d = if act_dtype == 0 {
            desc.native_dtype
        } else {
            act_dtype
        };
        let out_d = if out_dtype == 0 { act_d } else { out_dtype };
        let hip_ref = self.hip.as_ref();
        let vk_ref = self.vulkan.as_ref();
        let aux = self.resolve_aux_bundle(desc, aux_opt, mem_flags, hip_stream)?;
        let planes_loc = classify_ptr_safe_with_vk(planes_ptr, mem_flags, hip_ref, vk_ref);
        let x_loc = classify_ptr_safe_with_vk(x_ptr, mem_flags, hip_ref, vk_ref);
        let y_loc = classify_ptr_safe_with_vk(y_ptr, mem_flags, hip_ref, vk_ref);
        let x_byte_len = dtype_byte_len(act_d, n * k);
        let y_byte_len = dtype_byte_len(out_d, n * m);

        if self.active_backend == LSI4_BACKEND_VULKAN
            && (m as u64).saturating_mul(k as u64) <= 1_000_000_000u64
            && desc.transform_kind == 0
            && (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) == 0
            && matches!(act_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
            && matches!(out_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
        {
            if let Some(vk) = self.vulkan.as_ref().filter(|v| v.has_v03_linear_shaders()) {
                if let Some(vk_funnel) = self.try_build_vulkan_funnel_plan_full(
                    desc,
                    planes_ptr,
                    planes_len,
                    planes_loc,
                    &aux,
                    vk,
                )? {
                    return self.exec_vulkan_funnel_plan_with_loc(
                        vk,
                        &vk_funnel,
                        x_ptr,
                        y_ptr,
                        x_loc,
                        y_loc,
                        act_d,
                        out_d,
                        n_tokens,
                        hip_stream,
                        out_n_surv_opt,
                    );
                }
            }
        }

        if self.active_backend == LSI4_BACKEND_HIP
            && (m as u64).saturating_mul(k as u64) <= 4_000_000_000u64
        {
            if desc.transform_kind == 0 {
                if let Some(hip) = self.hip.as_ref() {
                    let mut surv_val = 0u64;
                    let want_surv = out_n_surv_opt.is_some();
                    if self.try_exec_v3_funnel_hip(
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
                        hip,
                        hip_stream,
                        if want_surv { Some(&mut surv_val) } else { None },
                    )? {
                        if let Some(ns) = out_n_surv_opt {
                            *ns = surv_val;
                        }
                        return Ok(());
                    }
                }
            }
            if !(matches!(planes_loc, PtrLocation::Host) && planes_len <= 1_048_576) {
                if let Some(ns) = out_n_surv_opt {
                    *ns = (m * n) as u64;
                }
                return self.exec_linear_desc(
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
                    hip_stream,
                );
            }
        }

        let planes_h =
            self.read_planes_cached(planes_ptr, planes_len, planes_loc, desc, hip_stream)?;
        let x_h = read_ptr_to_host_with_vk(x_ptr, x_byte_len, x_loc, hip_ref, vk_ref, hip_stream)?;

        let expected_raw_funnel = dtype_byte_len(desc.native_dtype, m * k);
        let has_plane_b_funnel = if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0 {
            parse_multi_chunk_dir(&planes_h)
                .ok()
                .is_some_and(|chunks| {
                    chunks.into_iter().any(|(rel_off, byte_len, _)| {
                        rel_off + byte_len <= planes_h.len()
                            && payload_has_split3_plane_b(
                                &planes_h[rel_off..rel_off + byte_len],
                            )
                    })
                })
        } else {
            payload_has_split3_plane_b(&planes_h)
        };
        let use_f64_funnel = desc.native_dtype == LSI4_DTYPE_F64
            || act_d == LSI4_DTYPE_F64
            || out_d == LSI4_DTYPE_F64
            || has_plane_b_funnel;

        if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0 && !use_f64_funnel {
            let aux_comp = AuxCompanionHost::load_with_vk(&aux, k, hip_ref, vk_ref, hip_stream)?;
            let sign_mask_owned = self.extract_v3_sign_mask(&planes_h);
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
            let comp =
                build_cpu_vnni_companion_spec(&aux, &aux_comp, sign_mask_owned.as_deref());
            let mut out_bytes = vec![0u8; y_byte_len];
            let total_surv = cpu_vnni_exact_funnel_exec_with_companions(
                desc,
                &planes_h,
                &comp,
                &x_h,
                bias_h.as_deref(),
                &mut out_bytes,
                act_d,
                aux.bias_dtype,
                out_d,
                n,
                None,
                false,
            )?;
            if let Some(ns) = out_n_surv_opt {
                *ns = total_surv as u64;
            }
            write_host_to_ptr_with_vk(y_ptr, &out_bytes, y_loc, hip_ref, vk_ref, hip_stream)?;
            return Ok(());
        }

        if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) == 0
            && !Self::is_raw_passthrough_bytes(desc, &planes_h, expected_raw_funnel)
        {
            if let Ok((_, entries)) = parse_v3_payload_directory_slice(&planes_h) {
                let row_env_entry = entries.iter().find(|e| e.tier_id == PLANE_TIER_ROW_ENVELOPE);
                let has_plane_b = entries
                    .iter()
                    .any(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) != 0);
                if let (Some(renv), true) = (row_env_entry, has_plane_b) {
                    let renv_bytes = v3_plane_slice(&planes_h, renv)?;
                    if renv_bytes.len() >= m * 16 {
                        let aux_comp =
                            AuxCompanionHost::load_with_vk(&aux, k, hip_ref, vk_ref, hip_stream)?;
                        let mut row_err_f32 = vec![0.0f32; m];
                        let used_precomputed_err = aux.scale_ptr.is_null()
                            && parse_gpu_exec_meta_from_payload(&planes_h)
                                .ok()
                                .flatten()
                                .is_some_and(|(_, meta_h, msl)| {
                                    let roff = meta_h.row_err_off_u32 as usize;
                                    let rend = roff.saturating_add(m * 4);
                                    if roff != 0
                                        && (meta_h.row_err_count_u32 as usize) >= m
                                        && rend <= msl.len()
                                        && (aux.tensor_scale_secondary - meta_h.tensor_scale_secondary_f32)
                                            .abs()
                                            == 0.0
                                    {
                                        for r in 0..m {
                                            row_err_f32[r] = read_f32_le(&msl[roff..rend], r);
                                        }
                                        true
                                    } else {
                                        false
                                    }
                                });
                        if !used_precomputed_err {
                            for r in 0..m {
                                let res_sq = read_f32_le(renv_bytes, r * 4 + 3);
                                row_err_f32[r] = res_sq.max(0.0).sqrt();
                            }
                            if !aux.scale_ptr.is_null()
                                || (aux.tensor_scale_secondary_f64 - 1.0).abs() > 0.0
                            {
                                for r in 0..m {
                                    let max_sc = match aux.scale_mode {
                                        COMP_SCALE_NONE => aux.tensor_scale_secondary_f64.abs(),
                                        COMP_SCALE_PER_ROW => aux_comp.scale_at(r, 0, m, k).abs(),
                                        _ => {
                                            let step = if matches!(
                                                aux.scale_mode,
                                                COMP_SCALE_PER_BLK16
                                                    | COMP_SCALE_PER_BLK16_ALT4
                                                    | COMP_SCALE_PER_BLK16_ALT5
                                            ) {
                                                16
                                            } else if aux.scale_mode == COMP_SCALE_BLOCK2D_INV {
                                                aux.block_k.max(1)
                                            } else {
                                                aux.group_size.max(1)
                                            };
                                            let mut ms = 0.0f64;
                                            let mut kg = 0usize;
                                            while kg < k {
                                                ms = ms.max(aux_comp.scale_at(r, kg, m, k).abs());
                                                kg += step;
                                            }
                                            ms
                                        }
                                    };
                                    let prod = (row_err_f32[r] as f64) * max_sc;
                                    row_err_f32[r] = if prod == 0.0 {
                                        0.0
                                    } else {
                                        ((prod as f32).max(0.0)).next_up()
                                    };
                                }
                            }
                        }

                        let has_csr_plane_b = entries.iter().any(|e| {
                            (e.plane_flags & PLANE_FLAG_PLANE_B) != 0
                                && (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0
                        });

                        if use_f64_funnel && desc.transform_kind == 0 && !has_csr_plane_b {
                            let mut x_l2_norms = vec![0.0f32; n];
                            for c in 0..n {
                                let mut s = 0.0f64;
                                for kk in 0..k {
                                    let v = decode_float_elem_f64(&x_h, c * k + kk, act_d);
                                    s += v * v;
                                }
                                x_l2_norms[c] = s.sqrt() as f32;
                            }
                            let x_nat_f64: Vec<f64> = (0..(n * k))
                                .map(|i| decode_float_elem_f64(&x_h, i, act_d))
                                .collect();
                            let mut scores_a64 = vec![0.0f64; m * n];
                            eval_v3_payload_cpu_parallel_f64(
                                desc,
                                &planes_h,
                                false,
                                true,
                                m,
                                0,
                                m,
                                m,
                                n,
                                k,
                                &x_nat_f64,
                                &aux_comp,
                                true,
                                None,
                                &mut scores_a64,
                            )?;
                            let scores_a32: Vec<f32> =
                                scores_a64.iter().map(|&v| v as f32).collect();
                            let all_zero_err = row_err_f32.iter().all(|&e| e == 0.0);
                            let (surv_cols, total_surv) = if all_zero_err {
                                (Vec::new(), 0usize)
                            } else {
                                self.run_exact_funnel_filter(
                                    &scores_a32,
                                    &row_err_f32,
                                    &x_l2_norms,
                                    m,
                                    n,
                                    hip_stream,
                                )?
                            };
                            if let Some(ns) = out_n_surv_opt {
                                *ns = total_surv as u64;
                            }
                            if total_surv > 0 {
                                let mut row_mask = vec![false; m];
                                for col_list in &surv_cols {
                                    for &r in col_list {
                                        let ri = r as usize;
                                        if ri < m {
                                            row_mask[ri] = true;
                                        }
                                    }
                                }
                                eval_v3_payload_cpu_parallel_f64(
                                    desc,
                                    &planes_h,
                                    true,
                                    true,
                                    m,
                                    0,
                                    m,
                                    m,
                                    n,
                                    k,
                                    &x_nat_f64,
                                    &aux_comp,
                                    true,
                                    Some(&row_mask),
                                    &mut scores_a64,
                                )?;
                            }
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
                            let emb_bias = if bias_h.is_none() {
                                self.extract_v3_bias_bytes(&planes_h)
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
                            let mut out_bytes = vec![0u8; y_byte_len];
                            cpu_epilogue_apply_f64(
                                &scores_a64,
                                bs,
                                &mut out_bytes,
                                aux.post_scale_f64,
                                m,
                                n,
                                bdt,
                                out_d,
                                true,
                            );
                            write_host_to_ptr_with_vk(
                                y_ptr,
                                &out_bytes,
                                y_loc,
                                hip_ref,
                                vk_ref,
                                hip_stream,
                            )?;
                            return Ok(());
                        }

                        if !use_f64_funnel {
                            let sign_mask_owned = self.extract_v3_sign_mask(&planes_h);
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
                            let emb_bias = if bias_h.is_none() {
                                self.extract_v3_bias_bytes(&planes_h)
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
                            let comp = build_cpu_vnni_companion_spec(
                                &aux,
                                &aux_comp,
                                sign_mask_owned.as_deref(),
                            );
                            let mut out_bytes = vec![0u8; y_byte_len];
                            let total_surv = cpu_vnni_exact_funnel_exec_with_companions(
                                desc,
                                &planes_h,
                                &comp,
                                &x_h,
                                bs,
                                &mut out_bytes,
                                act_d,
                                bdt,
                                out_d,
                                n,
                                Some(&row_err_f32),
                                false,
                            )?;
                            if let Some(ns) = out_n_surv_opt {
                                *ns = total_surv as u64;
                            }
                            write_host_to_ptr_with_vk(
                                y_ptr,
                                &out_bytes,
                                y_loc,
                                hip_ref,
                                vk_ref,
                                hip_stream,
                            )?;
                            return Ok(());
                        }
                    }
                }
            }
        }

        if let Some(ns) = out_n_surv_opt {
            *ns = (m * n) as u64;
        }
        self.exec_linear_desc(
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
            hip_stream,
        )
    }

    /// Execute a precompiled `Lsi4LinearPlan` through the two-plane `ExactFunnel` language-model head
    /// pipeline (`lsi4_exec_lm_head_funnel_plan`) with zero per-call header parsing, companion resolution,
    /// or device allocations.
    ///
    /// Used by: `c_abi_exports::lsi4_exec_lm_head_funnel_plan` and Rust/Python `Lsi4Linear` `lm_head` layers.
    /// Calls: `Self::exec_lm_head_funnel_plan_with_mem`.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_lm_head_funnel_plan(
        &self,
        plan: &Lsi4LinearPlan,
        x_ptr: *const c_void,
        y_ptr: *mut c_void,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        hip_stream: *mut c_void,
        out_n_surv_opt: Option<&mut u64>,
    ) -> Result<(), String> {
        self.exec_lm_head_funnel_plan_with_mem(
            plan,
            x_ptr,
            y_ptr,
            act_dtype,
            out_dtype,
            n_tokens,
            plan.mem_flags,
            hip_stream,
            out_n_surv_opt,
        )
    }

    /// Execute a precompiled `Lsi4LinearPlan` through the two-plane `ExactFunnel` pipeline using
    /// `exec_mem_flags` for `x_ptr` / `y_ptr` residency while reusing prebound GPU/host funnel state.
    ///
    /// Used by: `exec_lm_head_funnel_plan`, `exec_linear_plan_with_mem`, and `Lsi4ModelHandle` funnel calls.
    /// Calls: `exec_prebound_funnel_chunks_on_hip`, `begin_non_sibling_step_seq_on_hip`,
    /// `run_exact_funnel_filter`, `build_cpu_vnni_companion_spec`,
    /// `cpu_vnni_exact_funnel_exec_with_companions`, `eval_v3_payload_cpu_parallel_f64`,
    /// `exec_linear_plan_with_mem`.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_lm_head_funnel_plan_with_mem(
        &self,
        plan: &Lsi4LinearPlan,
        x_ptr: *const c_void,
        y_ptr: *mut c_void,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        exec_mem_flags: u32,
        hip_stream: *mut c_void,
        mut out_n_surv_opt: Option<&mut u64>,
    ) -> Result<(), String> {
        let m = plan.desc.m_rows as usize;
        let k = plan.desc.k_cols as usize;
        let n = n_tokens as usize;
        if m == 0 || k == 0 {
            return Err("invalid shape in lsi4_exec_lm_head_funnel_plan".to_string());
        }
        if n == 0 {
            if let Some(ns) = out_n_surv_opt {
                *ns = 0;
            }
            return Ok(());
        }
        if x_ptr.is_null() || y_ptr.is_null() {
            return Err("null x_ptr or y_ptr in lsi4_exec_lm_head_funnel_plan".to_string());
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
        let x_byte_len = dtype_byte_len(act_d, n * k);
        let y_byte_len = dtype_byte_len(out_d, n * m);

        if self.active_backend == LSI4_BACKEND_VULKAN
            && matches!(act_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
            && matches!(out_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
        {
            if let Some(vk) = self.vulkan.as_ref() {
                if let PrecompiledLinearFast::ExactFunnelVulkan(ref vk_funnel) = plan.fast {
                    plan.gpu_launched.store(true, Relaxed);
                    return self.exec_vulkan_funnel_plan_with_loc(
                        vk,
                        vk_funnel,
                        x_ptr,
                        y_ptr,
                        x_loc,
                        y_loc,
                        act_d,
                        out_d,
                        n_tokens,
                        hip_stream,
                        out_n_surv_opt,
                    );
                }
                if let PrecompiledLinearFast::VulkanMultiChunk(ref vk_mc) = plan.fast {
                    plan.gpu_launched.store(true, Relaxed);
                    if let Some(ns) = out_n_surv_opt {
                        *ns = (m * n) as u64;
                    }
                    return self.exec_vulkan_multi_chunk_plan_with_loc(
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
                    );
                }
                if matches!(plan.fast, PrecompiledLinearFast::VulkanLinear(_)) {
                    plan.gpu_launched.store(true, Relaxed);
                    if let Some(ns) = out_n_surv_opt {
                        *ns = (m * n) as u64;
                    }
                    return self.exec_linear_plan_with_mem(
                        plan,
                        x_ptr,
                        y_ptr,
                        act_dtype,
                        out_dtype,
                        n_tokens,
                        exec_mem_flags,
                        hip_stream,
                    );
                }
            }
        }

        if self.active_backend == LSI4_BACKEND_HIP
            && matches!(act_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
            && matches!(out_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
        {
            if let Some(hip) = hip_ref {
                if let PrecompiledLinearFast::ExactFunnelHip {
                    ref chunks,
                    bias_dev,
                    bias_dtype,
                    m_total,
                    k: k_plan,
                    ..
                } = plan.fast
                {
                    if chunks.iter().all(|c| c.4.can_run_funnel_mc) || out_d == LSI4_DTYPE_F32 {
                        plan.gpu_launched.store(true, Relaxed);
                        let _ = self.begin_non_sibling_step_seq_on_hip(hip, hip_stream, None);
                        let mut owned_x: Option<HipBuffer<u8>> = None;
                        let x_dev: *const c_void = match x_loc {
                            PtrLocation::HipDevice(dp) => dp as *const c_void,
                            PtrLocation::Host => {
                                let s = unsafe {
                                    std::slice::from_raw_parts(x_ptr as *const u8, x_byte_len)
                                };
                                let b = hip.alloc_bytes(x_byte_len.max(4))?;
                                hip.upload_bytes_async(b.as_raw_ptr(), s, hip_stream)?;
                                let p = b.as_raw_ptr() as *const c_void;
                                owned_x = Some(b);
                                p
                            }
                            PtrLocation::Null => return Err("null x".to_string()),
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

                        self.exec_prebound_funnel_chunks_on_hip(
                            chunks,
                            plan.desc.native_dtype,
                            plan.resolved_aux.tensor_scale_secondary,
                            plan.resolved_aux.post_scale_f32,
                            x_dev,
                            bias_dev,
                            bias_dtype,
                            y_dev,
                            act_d,
                            out_d,
                            m_total,
                            n,
                            k_plan,
                            hip,
                            hip_stream,
                            plan.desc.role
                                == crate::codec::descriptor_types::TensorRole::EmbedOrTiedLmHead
                                    as u8,
                            out_n_surv_opt,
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
                        } else if owned_x.is_some() {
                            if !hip_stream.is_null() {
                                hip.stream_synchronize(hip_stream)?;
                            } else {
                                hip.device_synchronize()?;
                            }
                        }
                        return Ok(());
                    }
                }

                if matches!(
                    plan.fast,
                    PrecompiledLinearFast::MatrixCoreSingle { .. }
                        | PrecompiledLinearFast::MatrixCoreMultiChunk { .. }
                        | PrecompiledLinearFast::NativeFloatHipBlasLt { .. }
                ) {
                    if let Some(ns) = out_n_surv_opt {
                        *ns = (m * n) as u64;
                    }
                    return self.exec_linear_plan_with_mem(
                        plan,
                        x_ptr,
                        y_ptr,
                        act_dtype,
                        out_dtype,
                        n_tokens,
                        exec_mem_flags,
                        hip_stream,
                    );
                }
            }
        }

        if let Some(ref hf) = plan.host_funnel {
            let planes_s =
                unsafe { std::slice::from_raw_parts(plan.planes_ptr as *const u8, plan.planes_len) };
            let x_h =
                read_ptr_to_host_with_vk(x_ptr, x_byte_len, x_loc, hip_ref, vk_ref, hip_stream)?;
            let use_f64_funnel = plan.desc.native_dtype == LSI4_DTYPE_F64
                || act_d == LSI4_DTYPE_F64
                || out_d == LSI4_DTYPE_F64
                || payload_has_split3_plane_b(planes_s);
            let has_csr_plane_b = hf.entries.iter().any(|e| {
                (e.plane_flags & PLANE_FLAG_PLANE_B) != 0
                    && (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0
            });
            if use_f64_funnel && plan.desc.transform_kind == 0 && !has_csr_plane_b {
                let mut x_l2_norms = vec![0.0f32; n];
                for col in 0..n {
                    let mut sum_sq = 0.0f64;
                    for kk in 0..k {
                        let xv = decode_float_elem_f64(&x_h, col * k + kk, act_d);
                        sum_sq += xv * xv;
                    }
                    x_l2_norms[col] = sum_sq.sqrt() as f32;
                }
                let aux_comp = hf.as_aux_comp(&plan.resolved_aux);
                let x_nat_f64: Vec<f64> = (0..(n * k))
                    .map(|i| decode_float_elem_f64(&x_h, i, act_d))
                    .collect();
                let mut scores_a64 = vec![0.0f64; m * n];
                eval_v3_payload_cpu_parallel_f64(
                    &plan.desc,
                    planes_s,
                    false,
                    true,
                    m,
                    0,
                    m,
                    m,
                    n,
                    k,
                    &x_nat_f64,
                    &aux_comp,
                    true,
                    None,
                    &mut scores_a64,
                )?;
                let scores_a32: Vec<f32> = scores_a64.iter().map(|&v| v as f32).collect();
                let (surv_cols, total_surv) = self.run_exact_funnel_filter(
                    &scores_a32,
                    &hf.row_err_f32,
                    &x_l2_norms,
                    m,
                    n,
                    hip_stream,
                )?;
                if let Some(ref mut ns) = out_n_surv_opt {
                    **ns = total_surv as u64;
                }
                for col in 0..n {
                    if surv_cols[col].is_empty() {
                        continue;
                    }
                    let mut mask_col = vec![false; m];
                    for &r in &surv_cols[col] {
                        mask_col[r as usize] = true;
                    }
                    let x_col = &x_nat_f64[col * k..(col + 1) * k];
                    let c_col = &mut scores_a64[col * m..(col + 1) * m];
                    eval_v3_payload_cpu_parallel_f64(
                        &plan.desc,
                        planes_s,
                        true,
                        true,
                        m,
                        0,
                        m,
                        m,
                        1,
                        k,
                        x_col,
                        &aux_comp,
                        false,
                        Some(&mask_col),
                        c_col,
                    )?;
                }
                let bias_h = if !plan.resolved_aux.bias_ptr.is_null() {
                    Some(read_ptr_to_host_with_vk(
                        plan.resolved_aux.bias_ptr,
                        plan.resolved_aux.bias_len_bytes,
                        plan.resolved_aux.bias_loc,
                        hip_ref,
                        vk_ref,
                        hip_stream,
                    )?)
                } else {
                    None
                };
                let emb_bias = if bias_h.is_none() {
                    self.extract_v3_bias_bytes(planes_s)
                } else {
                    None
                };
                let (bs, bdt) = if let Some(ref b) = bias_h {
                    (Some(b.as_ref()), plan.resolved_aux.bias_dtype)
                } else if let Some((ref bvec, ebdt)) = emb_bias {
                    if bvec.len() >= dtype_byte_len(ebdt, m) {
                        (Some(bvec.as_slice()), ebdt)
                    } else {
                        (None, 0)
                    }
                } else {
                    (None, 0)
                };
                let mut out_bytes = vec![0u8; y_byte_len];
                cpu_epilogue_apply_f64(
                    &scores_a64,
                    bs,
                    &mut out_bytes,
                    plan.resolved_aux.post_scale_f64,
                    m,
                    n,
                    bdt,
                    out_d,
                    true,
                );
                write_host_to_ptr_with_vk(y_ptr, &out_bytes, y_loc, hip_ref, vk_ref, hip_stream)?;
                return Ok(());
            }

            if !use_f64_funnel {
                let aux_comp = hf.as_aux_comp(&plan.resolved_aux);
                let sign_mask_owned = self.extract_v3_sign_mask(planes_s);
                let bias_h = if !plan.resolved_aux.bias_ptr.is_null() {
                    Some(read_ptr_to_host_with_vk(
                        plan.resolved_aux.bias_ptr,
                        plan.resolved_aux.bias_len_bytes,
                        plan.resolved_aux.bias_loc,
                        hip_ref,
                        vk_ref,
                        hip_stream,
                    )?)
                } else {
                    None
                };
                let emb_bias = if bias_h.is_none() {
                    self.extract_v3_bias_bytes(planes_s)
                } else {
                    None
                };
                let (bs, bdt) = if let Some(ref b) = bias_h {
                    (Some(b.as_ref()), plan.resolved_aux.bias_dtype)
                } else if let Some((ref bvec, ebdt)) = emb_bias {
                    if bvec.len() >= dtype_byte_len(ebdt, m) {
                        (Some(bvec.as_slice()), ebdt)
                    } else {
                        (None, 0)
                    }
                } else {
                    (None, 0)
                };
                let comp = build_cpu_vnni_companion_spec(
                    &plan.resolved_aux,
                    &aux_comp,
                    sign_mask_owned.as_deref(),
                );
                let mut out_bytes = vec![0u8; y_byte_len];
                let total_surv = cpu_vnni_exact_funnel_exec_with_companions(
                    &plan.desc,
                    planes_s,
                    &comp,
                    &x_h,
                    bs,
                    &mut out_bytes,
                    act_d,
                    bdt,
                    out_d,
                    n,
                    Some(&hf.row_err_f32),
                    false,
                )?;
                if let Some(ns) = out_n_surv_opt {
                    *ns = total_surv as u64;
                }
                write_host_to_ptr_with_vk(y_ptr, &out_bytes, y_loc, hip_ref, vk_ref, hip_stream)?;
                return Ok(());
            }
        }

        if let Some(ns) = out_n_surv_opt {
            *ns = (m * n) as u64;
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

    /// Execute a precompiled `VulkanFunnelPlan` over either zero-copy DMA-BUF
    /// `PtrLocation::HipDevice` tensors (using the two-tier HIP/Vulkan `hipLaunchHostFunc` /
    /// captured-graph bridge with **`0` caller-thread host waits**) or host tensors.
    ///
    /// Mathematical exactness: Chains `Pass-1` (`subfmt 7` `Plane-A` `OpSDot`/`CoopMat` -> `StickyAccI64`),
    /// `Pass-2A` (pure-integer certified L2 norm + self-resetting acquire-release atomic arrival counter,
    /// `0` `vkCmdFillBuffer`), `Pass-2B` (pure-integer survivor filter + subgroup-agnostic ballot compaction),
    /// and `Pass-3` (`0` `OpTypeFloat` `Plane-B` survivor replay over `VulkanMappedHostBuffer` `Plane-B`).
    #[allow(clippy::too_many_arguments)]
    fn exec_vulkan_funnel_plan_with_loc(
        &self,
        vk: &VulkanBackend,
        vk_funnel: &VulkanFunnelPlan,
        x_ptr: *const c_void,
        y_ptr: *mut c_void,
        x_loc: PtrLocation,
        y_loc: PtrLocation,
        act_d: u8,
        out_d: u8,
        n_tokens: u32,
        hip_stream: *mut c_void,
        out_n_surv_opt: Option<&mut u64>,
    ) -> Result<(), String> {
        let m = vk_funnel.m;
        let k = vk_funnel.k;
        let n = n_tokens;
        let x_bytes = dtype_byte_len(act_d, (n as usize) * (k as usize)).max(4);
        let y_bytes = dtype_byte_len(out_d, (n as usize) * (m as usize)).max(4);

        let mut retained_dmabufs: Vec<Arc<VulkanImportedDmabuf>> = Vec::new();
        if let Some(ref pdma) = vk_funnel.planes_dmabuf {
            retained_dmabufs.push(Arc::clone(pdma));
        }

        let mut owned_x: Option<VulkanDeviceBuffer> = None;
        let b_x = match x_loc {
            PtrLocation::HipDevice(dp) => {
                let imp = vk.import_hip_device_ptr(dp, x_bytes)?;
                let bind = VulkanBackend::dmabuf_binding(&imp);
                retained_dmabufs.push(imp);
                bind
            }
            PtrLocation::Host => {
                let s = unsafe { std::slice::from_raw_parts(x_ptr as *const u8, x_bytes) };
                let buf = vk.create_ro_bytes_padded("vk_funnel_x", s)?;
                let bind = VulkanBackend::buf_binding(&buf);
                owned_x = Some(buf);
                bind
            }
            PtrLocation::Null => return Err("null x_ptr in VulkanFunnelPlan".to_string()),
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
                let buf = vk.create_rw_zero_buf("vk_funnel_y", y_bytes)?;
                let bind = VulkanBackend::buf_binding(&buf);
                owned_y = Some(buf);
                bind
            }
            PtrLocation::Null => return Err("null y_ptr in VulkanFunnelPlan".to_string()),
        };

        let both_hip_dev =
            matches!(x_loc, PtrLocation::HipDevice(_)) && matches!(y_loc, PtrLocation::HipDevice(_));

        if both_hip_dev && out_n_surv_opt.is_none() && vk.hip_stream_is_capturing(hip_stream) {
            let mut graph = vk.create_reusable_graph()?;
            graph.begin(true)?;
            vk_funnel.record_into_graph(vk, &mut graph, b_x, b_y, act_d, out_d, n)?;
            graph.cmd_barrier_compute_rw();
            graph.end()?;
            let node = vk.enqueue_captured_graph_on_hip_stream(
                graph,
                retained_dmabufs,
                hip_stream,
            )?;
            vk_funnel.captured_nodes.lock().unwrap().push(node);
            return Ok(());
        }

        let mut ring = vk_funnel.exec_ring.lock().unwrap();
        let pending = ring.pending_handle();
        let slot = ring.acquire_slot()?;
        slot.graph.begin(false)?;
        vk_funnel.record_into_graph(vk, &mut slot.graph, b_x, b_y, act_d, out_d, n)?;
        slot.graph.cmd_barrier_compute_rw();
        slot.graph.end()?;

        if both_hip_dev && out_n_surv_opt.is_none() {
            vk.submit_slot_with_hip_stream(slot, &pending, retained_dmabufs, hip_stream)?;
            return Ok(());
        }

        let val = vk.submit_graph_and_wait(&slot.graph)?;
        slot.mark_submitted(val, Vec::new());
        drop(ring);
        drop(owned_x);

        if let Some(yb) = owned_y.as_ref() {
            let out_s = unsafe { std::slice::from_raw_parts_mut(y_ptr as *mut u8, y_bytes) };
            vk.readback_into(yb, out_s)?;
        }
        if let Some(ns_out) = out_n_surv_opt {
            if vk_funnel.bf16_two_plane.is_some() {
                *ns_out = vk.read_bf16_two_plane_surv_indirect_words()?[3] as u64;
            } else {
                let mut cnts = vec![0u32; n as usize];
                let init_sc = vk_funnel
                    .init_scratch
                    .as_ref()
                    .ok_or_else(|| "missing init_scratch in legacy VulkanFunnelPlan".to_string())?;
                if !vk_funnel.is_vocab_head || n <= init_sc.max_n {
                    vk.readback_into(&init_sc.n_surv_buf, &mut cnts)?;
                } else {
                    let ov = vk_funnel.overflow_scratch.lock().unwrap();
                    let sc = ov.as_ref().expect("overflow_scratch missing after record");
                    vk.readback_into(&sc.n_surv_buf, &mut cnts)?;
                }
                let total: u64 = cnts.iter().map(|&c| (c as u64).min(m as u64)).sum();
                *ns_out = total;
            }
        }
        Ok(())
    }
}

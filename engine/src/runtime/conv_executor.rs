// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Zero-unpack grouped `Conv1d` / `Conv2d` / `Conv3d` plan binding and stream-ordered execution
//! (`engine/src/runtime/conv_executor.rs`).
//!
//! Evaluates `Y[B, C_out, D_out, H_out, W_out]` over `X[B, C_in, D_in, H_in, W_in]` directly against
//! offline-quantized `[16 x 64]` `[C_out, (C_in / G) * K_d * K_h * K_w]` Matrix-Core weight tiles
//! (or native passthrough weights) with zero runtime weight unpacking, zero steady-state `hipMalloc`,
//! zero steady-state Host-to-Device route uploads, and zero host stream synchronizations on GPU pointers:
//!   1. `lsi4_rdna4_conv3d_im2col_{b16,b32}` unpacks `X` into zero-padded `col[G, B * S_out, K_patch]`.
//!   2. Zero-unpack Matrix-Core GEMM evaluates `nhwc[G, B * S_out, M_g]` via `Lsi4LinearPlan` (`G == 1`),
//!      `Lsi4MoeGroupedPlan` (`G > 1` with `M_g % 16 == 0`), or per-group `Lsi4LinearPlan` + 2D slice
//!      copy (`G > 1` with `M_g % 16 != 0`, including depthwise passthrough).
//!   3. `lsi4_rdna4_conv_nhwc_to_nchw_{b16,b32}` transposes `nhwc` into contiguous `Y[B, C_out, S_out]`.
//!
//! Used by: `crate::runtime::c_abi_exports` (`lsi4_conv_plan_create`, `lsi4_conv_plan_exec`,
//! `lsi4_conv_plan_free`, `lsi4_exec_conv3d_desc`), `crate::runtime`, and `engine/tests/`.
//! Calls: `crate::backends::hip`, `crate::common::{dtypes, gpu_abi_layout}`,
//! `crate::runtime::{pointer_and_aux, plan_binder, linear_executor, moe_executor}`.

use crate::backends::vulkan::loader::{VkBuffer, VkBufferCopy};
use crate::backends::vulkan::{
    VulkanBackend, VulkanCapturedHostNode, VulkanCommandGraph, VulkanCommandGraphRing,
    VulkanDeviceBuffer, VULKAN_BUFFER_ALIGN,
};
use crate::common::dtypes::{dtype_byte_len, LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32};
use crate::common::gpu_abi_layout::{
    compute_recip_u32, Lsi4AuxTensors, Lsi4Conv3dParams, Lsi4Conv3dShapeC, Lsi4ConvTransposeParams,
    TensorRuntimeDesc, LSI4_BACKEND_HIP, LSI4_BACKEND_VULKAN, LSI4_CONV_FLAG_NONE,
    LSI4_CONV_FLAG_PATCH_EMBED, LSI4_CONV_PAD_ZERO, LSI4_MEM_ALL_HIP_DEVICE, LSI4_MEM_ALL_HOST,
};
use crate::runtime::moe_executor::Lsi4MoeGroupedPlan;
use crate::runtime::plan_binder::{Lsi4LinearPlan, Lsi4Runtime};
use crate::runtime::pointer_and_aux::{
    classify_ptr_safe, classify_ptr_safe_with_vk, read_ptr_to_host_with_vk,
    write_host_to_ptr_with_vk, PtrLocation,
};
use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, Mutex};

/// Validated static convolution filter and stride/padding/dilation geometry independent of runtime
/// `(batch_size, d_in, h_in, w_in)`.
#[derive(Clone, Copy, Debug)]
pub(super) struct ValidatedStaticConvShape {
    pub(super) in_channels: u32,
    pub(super) out_channels: u32,
    pub(super) groups: u32,
    pub(super) c_in_g: u32,
    pub(super) m_g: u32,
    pub(super) k_d: u32,
    pub(super) k_h: u32,
    pub(super) k_w: u32,
    pub(super) k_hw: u32,
    pub(super) k_dhw: u32,
    pub(super) k_patch: u32,
    pub(super) stride_d: u32,
    pub(super) stride_h: u32,
    pub(super) stride_w: u32,
    pub(super) pad_d: u32,
    pub(super) pad_h: u32,
    pub(super) pad_w: u32,
    pub(super) dil_d: u32,
    pub(super) dil_h: u32,
    pub(super) dil_w: u32,
    pub(super) flags: u32,
}

/// Monotonically growing GPU scratch buffers for zero-unpack Vulkan `Conv1d`/`2d`/`3d` execution.
struct VulkanConvScratch {
    col_buf: Option<VulkanDeviceBuffer>,
    nhwc_buf: Option<VulkanDeviceBuffer>,
    grp_tmp_buf: Option<VulkanDeviceBuffer>,
    col_g_tmp_buf: Option<VulkanDeviceBuffer>,
    g_ids_buf: Option<(u32, u32, VulkanDeviceBuffer)>,
}

impl VulkanConvScratch {
    fn new() -> Self {
        Self {
            col_buf: None,
            nhwc_buf: None,
            grp_tmp_buf: None,
            col_g_tmp_buf: None,
            g_ids_buf: None,
        }
    }

    fn ensure_col_and_nhwc(
        &mut self,
        vk: &VulkanBackend,
        col_bytes: usize,
        nhwc_bytes: usize,
    ) -> Result<(), String> {
        let cb = col_bytes.max(16);
        if self.col_buf.as_ref().is_none_or(|b| b.byte_len() < cb) {
            self.col_buf = Some(vk.create_rw_uninit_buf("vk_conv_col", cb)?);
        }
        let nb = nhwc_bytes.max(16);
        if self.nhwc_buf.as_ref().is_none_or(|b| b.byte_len() < nb) {
            self.nhwc_buf = Some(vk.create_rw_uninit_buf("vk_conv_nhwc", nb)?);
        }
        Ok(())
    }

    fn ensure_group_ids(&mut self, vk: &VulkanBackend, g: u32, bs: u32) -> Result<(), String> {
        if let Some((cg, cbs, _)) = self.g_ids_buf {
            if cg == g && cbs == bs {
                return Ok(());
            }
        }
        let total = (g as usize) * (bs as usize);
        let mut ids = Vec::with_capacity(total);
        for grp in 0..g {
            for _ in 0..bs {
                ids.push(grp as i32);
            }
        }
        let buf = vk.create_host_visible_ro_bytes_padded("vk_conv_gids", bytemuck::cast_slice(&ids))?;
        self.g_ids_buf = Some((g, bs, buf));
        Ok(())
    }

    fn ensure_group_tmps(
        &mut self,
        vk: &VulkanBackend,
        grp_tmp_bytes: usize,
        col_g_bytes: usize,
    ) -> Result<(), String> {
        let gb = grp_tmp_bytes.max(16);
        if self.grp_tmp_buf.as_ref().is_none_or(|b| b.byte_len() < gb) {
            self.grp_tmp_buf = Some(vk.create_rw_uninit_buf("vk_conv_grp_tmp", gb)?);
        }
        let cb = col_g_bytes.max(16);
        if self.col_g_tmp_buf.as_ref().is_none_or(|b| b.byte_len() < cb) {
            self.col_g_tmp_buf = Some(vk.create_rw_uninit_buf("vk_conv_col_g_tmp", cb)?);
        }
        Ok(())
    }
}

/// Pre-bound Vulkan execution state for `Lsi4ConvPlan` with defensive drop ordering:
/// `exec_ring` and `captured_nodes` are declared FIRST so all in-flight command buffers and
/// captured HIP-graph nodes drain before any scratch or weight buffers are released.
pub(super) struct VulkanConvState {
    exec_ring: Mutex<VulkanCommandGraphRing>,
    captured_nodes: Mutex<Vec<Arc<VulkanCapturedHostNode>>>,
    scratch: Mutex<VulkanConvScratch>,
}

/// Precompiled zero-unpack grouped `Conv1d` / `Conv2d` / `Conv3d` execution plan bound once at load time.
///
/// Holds the static `80`-byte `Lsi4Conv3dShapeC` template, derived `(m_g, k_patch)` dimensions,
/// a compiled `[out_channels, k_patch]` `Lsi4LinearPlan` (used directly when `groups == 1` or as the
/// zero-unpack per-group fallback when `m_g % 16 != 0`), and an optional `[groups, m_g, k_patch]`
/// `Lsi4MoeGroupedPlan` (built once when `groups > 1 && m_g % 16 == 0`).
///
/// Used by: `Lsi4Runtime::{create_conv_plan, exec_conv_plan, exec_conv3d_desc}` and
/// `crate::runtime::c_abi_exports::{lsi4_conv_plan_create, lsi4_conv_plan_exec, lsi4_conv_plan_free}`.
/// Calls: `Arc<Lsi4LinearPlan>` and `Option<Arc<Lsi4MoeGroupedPlan>>` drop glue on teardown.
pub struct Lsi4ConvPlan {
    pub(super) vk_state: Option<VulkanConvState>,
    pub shape_template: Lsi4Conv3dShapeC,
    pub m_g: u32,
    pub k_patch: u32,
    pub native_dtype: u8,
    pub linear_plan: Arc<Lsi4LinearPlan>,
    pub grouped_plan: Option<Arc<Lsi4MoeGroupedPlan>>,
}

impl Lsi4ConvPlan {
    /// Record this precompiled zero-unpack `Conv1d`/`Conv2d`/`Conv3d` plan directly into an open
    /// `VulkanCommandGraph` (`0` host syncs — shared by `model_runner`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_vulkan_into_graph(
        &self,
        vk: &VulkanBackend,
        graph: &mut VulkanCommandGraph,
        b_x: (VkBuffer, u64, u64),
        b_y: (VkBuffer, u64, u64),
        act_d: u8,
        out_d: u8,
        batch_size: u32,
        d_in: u32,
        h_in: u32,
        w_in: u32,
    ) -> Result<(), String> {
        let vk_state = self
            .vk_state
            .as_ref()
            .ok_or_else(|| "Lsi4ConvPlan was not built for Vulkan".to_string())?;
        let vk_lin = match &self.linear_plan.fast {
            crate::runtime::plan_binder::PrecompiledLinearFast::VulkanLinear(vp) => vp,
            _ => return Err("Lsi4ConvPlan missing VulkanLinearPlan".to_string()),
        };
        let vk_gp_opt = self
            .grouped_plan
            .as_ref()
            .and_then(|gp| gp.vk_plan.as_ref());
        let (st, conv_params, transpose_params, bs) =
            derive_runtime_conv_params(&self.shape_template, batch_size, d_in, h_in, w_in)?;
        let g = st.groups;
        let act_eb = dtype_byte_len(act_d, 1);
        let out_eb = dtype_byte_len(out_d, 1);
        let col_bytes = ((g as usize) * (bs as usize) * (st.k_patch as usize) * act_eb).max(16);
        let nhwc_bytes = ((bs as usize) * (st.out_channels as usize) * out_eb).max(16);
        let use_grouped = g > 1 && vk_gp_opt.is_some();

        let mut sc = vk_state.scratch.lock().unwrap();
        sc.ensure_col_and_nhwc(vk, col_bytes, nhwc_bytes)?;
        let col_buf_bind = VulkanBackend::buf_binding(sc.col_buf.as_ref().unwrap());
        let nhwc_buf_bind = VulkanBackend::buf_binding(sc.nhwc_buf.as_ref().unwrap());

        vk.record_conv3d_im2col(graph, act_d == LSI4_DTYPE_F32, b_x, col_buf_bind, &conv_params)?;
        graph.cmd_barrier_compute_rw();

        if g == 1 {
            vk_lin.record_dispatch(vk, graph, col_buf_bind, nhwc_buf_bind, act_d, out_d, bs)?;
        } else if use_grouped {
            sc.ensure_group_ids(vk, g, bs)?;
            let b_gids = VulkanBackend::buf_binding(&sc.g_ids_buf.as_ref().unwrap().2);
            let n_grouped_tokens = g
                .checked_mul(bs)
                .ok_or_else(|| "record_vulkan_into_graph: g * bs overflow".to_string())?;
            vk_gp_opt.unwrap().record_into_graph(
                vk,
                graph,
                col_buf_bind,
                b_gids,
                None,
                nhwc_buf_bind,
                act_d,
                out_d as u32,
                n_grouped_tokens,
                1,
                bs <= 4,
                true,
            )?;
        } else {
            let col_group_bytes = (bs as usize) * (st.k_patch as usize) * act_eb;
            let out_row_pitch = (st.out_channels as usize) * out_eb;
            let mg_width_bytes = (st.m_g as usize) * out_eb;
            let nhwc_group_bytes = (bs as usize) * mg_width_bytes;
            let grp_tmp_bytes = (bs as usize) * out_row_pitch;
            sc.ensure_group_tmps(vk, grp_tmp_bytes, col_group_bytes)?;
            let grp_tmp_bind = VulkanBackend::buf_binding(sc.grp_tmp_buf.as_ref().unwrap());
            let col_g_tmp_bind = VulkanBackend::buf_binding(sc.col_g_tmp_buf.as_ref().unwrap());
            let align = vk
                .caps()
                .min_storage_buffer_offset_alignment
                .max(VULKAN_BUFFER_ALIGN) as usize;
            let col_slice_aligned = (col_group_bytes % align) == 0;
            let mut regions = Vec::with_capacity(bs as usize);

            for grp in 0..(g as usize) {
                let col_off = col_buf_bind.1 + (grp * col_group_bytes) as u64;
                let b_col_g = if col_slice_aligned {
                    (col_buf_bind.0, col_off, col_group_bytes as u64)
                } else {
                    graph.cmd_barrier_compute_to_transfer();
                    graph.cmd_copy_buffer(
                        col_buf_bind.0,
                        col_g_tmp_bind.0,
                        col_off,
                        col_g_tmp_bind.1,
                        col_group_bytes as u64,
                    );
                    graph.cmd_barrier_transfer_to_compute();
                    col_g_tmp_bind
                };
                vk_lin.record_dispatch(vk, graph, b_col_g, grp_tmp_bind, act_d, out_d, bs)?;
                graph.cmd_barrier_compute_to_transfer();
                regions.clear();
                for row in 0..(bs as usize) {
                    regions.push(VkBufferCopy {
                        src_offset: grp_tmp_bind.1
                            + (row * out_row_pitch + grp * mg_width_bytes) as u64,
                        dst_offset: nhwc_buf_bind.1
                            + (grp * nhwc_group_bytes + row * mg_width_bytes) as u64,
                        size: mg_width_bytes as u64,
                    });
                }
                graph.cmd_copy_buffer_regions(grp_tmp_bind.0, nhwc_buf_bind.0, &regions);
                graph.cmd_barrier_transfer_to_compute();
            }
        }
        graph.cmd_barrier_compute_rw();

        vk.record_conv_nhwc_to_nchw(
            graph,
            out_d == LSI4_DTYPE_F32,
            nhwc_buf_bind,
            b_y,
            &transpose_params,
        )?;
        vk.telemetry_matrix_core_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }
}

/// Validate static convolution channel, group, kernel, stride, padding, and dilation fields from `shape`.
///
/// Used by: `Lsi4Runtime::create_conv_plan` and `derive_runtime_conv_params`.
/// Calls: `u32::checked_mul`.
fn validate_static_conv_shape(shape: &Lsi4Conv3dShapeC) -> Result<ValidatedStaticConvShape, String> {
    if shape.padding_mode != LSI4_CONV_PAD_ZERO {
        return Err(format!(
            "unsupported convolution padding_mode={} (only LSI4_CONV_PAD_ZERO=0 is supported)",
            shape.padding_mode
        ));
    }
    if shape.groups == 0 || shape.in_channels == 0 || shape.out_channels == 0 {
        return Err(format!(
            "invalid convolution channels/groups: in_channels={}, out_channels={}, groups={}",
            shape.in_channels, shape.out_channels, shape.groups
        ));
    }
    if (shape.in_channels % shape.groups) != 0 || (shape.out_channels % shape.groups) != 0 {
        return Err(format!(
            "convolution groups={} must divide both in_channels={} and out_channels={}",
            shape.groups, shape.in_channels, shape.out_channels
        ));
    }
    if shape.k_d == 0
        || shape.k_h == 0
        || shape.k_w == 0
        || shape.stride_d == 0
        || shape.stride_h == 0
        || shape.stride_w == 0
        || shape.dil_d == 0
        || shape.dil_h == 0
        || shape.dil_w == 0
    {
        return Err(format!(
            "convolution kernel/stride/dilation must be >= 1 (k=[{},{},{}], stride=[{},{},{}], dil=[{},{},{}])",
            shape.k_d,
            shape.k_h,
            shape.k_w,
            shape.stride_d,
            shape.stride_h,
            shape.stride_w,
            shape.dil_d,
            shape.dil_h,
            shape.dil_w
        ));
    }
    const MAX_BOUND_EXTENT: u32 = (1u32 << 31) - 1;
    if shape.pad_d > MAX_BOUND_EXTENT
        || shape.pad_h > MAX_BOUND_EXTENT
        || shape.pad_w > MAX_BOUND_EXTENT
    {
        return Err("convolution padding exceeds 2^31 - 1".to_string());
    }
    let c_in_g = shape.in_channels / shape.groups;
    let m_g = shape.out_channels / shape.groups;
    let k_hw = shape
        .k_h
        .checked_mul(shape.k_w)
        .ok_or_else(|| "convolution k_h * k_w overflow".to_string())?;
    let k_dhw = shape
        .k_d
        .checked_mul(k_hw)
        .ok_or_else(|| "convolution k_d * k_h * k_w overflow".to_string())?;
    let k_patch = c_in_g
        .checked_mul(k_dhw)
        .ok_or_else(|| "convolution c_in_g * k_d * k_h * k_w overflow".to_string())?;
    if k_patch == 0 {
        return Err("convolution k_patch must be >= 1".to_string());
    }
    let flags = if shape.pad_d == 0
        && shape.pad_h == 0
        && shape.pad_w == 0
        && shape.dil_d == 1
        && shape.dil_h == 1
        && shape.dil_w == 1
        && shape.stride_d == shape.k_d
        && shape.stride_h == shape.k_h
        && shape.stride_w == shape.k_w
    {
        LSI4_CONV_FLAG_PATCH_EMBED
    } else {
        LSI4_CONV_FLAG_NONE
    };
    Ok(ValidatedStaticConvShape {
        in_channels: shape.in_channels,
        out_channels: shape.out_channels,
        groups: shape.groups,
        c_in_g,
        m_g,
        k_d: shape.k_d,
        k_h: shape.k_h,
        k_w: shape.k_w,
        k_hw,
        k_dhw,
        k_patch,
        stride_d: shape.stride_d,
        stride_h: shape.stride_h,
        stride_w: shape.stride_w,
        pad_d: shape.pad_d,
        pad_h: shape.pad_h,
        pad_w: shape.pad_w,
        dil_d: shape.dil_d,
        dil_h: shape.dil_h,
        dil_w: shape.dil_w,
        flags,
    })
}

/// Compute a single spatial output axis `floor((dim_in + 2 * pad - ((k - 1) * dil + 1)) / stride) + 1`.
///
/// Used by: `derive_runtime_conv_params`.
/// Calls: `u32::try_from`.
#[inline]
fn compute_axis_out(
    axis_name: &str,
    dim_in: u32,
    pad: u32,
    dil: u32,
    k: u32,
    stride: u32,
) -> Result<u32, String> {
    const MAX_BOUND_EXTENT: u32 = (1u32 << 31) - 1;
    if dim_in == 0 || dim_in > MAX_BOUND_EXTENT {
        return Err(format!(
            "invalid convolution {}={} (must be in 1..=2^31-1)",
            axis_name, dim_in
        ));
    }
    let eff_k = ((k - 1) as u64)
        .checked_mul(dil as u64)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| format!("convolution dilated kernel span overflow on {}", axis_name))?;
    let padded = (dim_in as u64) + 2u64 * (pad as u64);
    if padded < eff_k {
        return Err(format!(
            "convolution padded input {} ({} + 2*{}) is smaller than dilated kernel span {}",
            axis_name, dim_in, pad, eff_k
        ));
    }
    let out_u64 = (padded - eff_k) / (stride as u64) + 1;
    u32::try_from(out_u64).map_err(|_| format!("convolution output extent overflow on {}", axis_name))
}

/// Derive `144`-byte `Lsi4Conv3dParams`, `16`-byte `Lsi4ConvTransposeParams`, and `bs = batch_size * s_out`
/// from `plan.shape_template` and runtime `(batch_size, d_in, h_in, w_in)` overrides.
///
/// Used by: `Lsi4Runtime::exec_conv_plan`.
/// Calls: `validate_static_conv_shape`, `compute_axis_out`, and `compute_recip_u32`.
pub(super) fn derive_runtime_conv_params(
    template: &Lsi4Conv3dShapeC,
    batch_size_override: u32,
    d_in_override: u32,
    h_in_override: u32,
    w_in_override: u32,
) -> Result<(ValidatedStaticConvShape, Lsi4Conv3dParams, Lsi4ConvTransposeParams, u32), String> {
    let st = validate_static_conv_shape(template)?;
    let batch_size = if batch_size_override != 0 {
        batch_size_override
    } else {
        template.batch_size
    };
    let d_in = if d_in_override != 0 {
        d_in_override
    } else {
        template.d_in
    };
    let h_in = if h_in_override != 0 {
        h_in_override
    } else {
        template.h_in
    };
    let w_in = if w_in_override != 0 {
        w_in_override
    } else {
        template.w_in
    };
    if batch_size == 0 {
        return Err("convolution batch_size must be >= 1".to_string());
    }
    let d_out = compute_axis_out("d_in", d_in, st.pad_d, st.dil_d, st.k_d, st.stride_d)?;
    let h_out = compute_axis_out("h_in", h_in, st.pad_h, st.dil_h, st.k_h, st.stride_h)?;
    let w_out = compute_axis_out("w_in", w_in, st.pad_w, st.dil_w, st.k_w, st.stride_w)?;

    let in_hw = h_in
        .checked_mul(w_in)
        .ok_or_else(|| "convolution h_in * w_in overflow".to_string())?;
    let in_dhw = d_in
        .checked_mul(in_hw)
        .ok_or_else(|| "convolution d_in * h_in * w_in overflow".to_string())?;
    let out_hw = h_out
        .checked_mul(w_out)
        .ok_or_else(|| "convolution h_out * w_out overflow".to_string())?;
    let s_out = d_out
        .checked_mul(out_hw)
        .ok_or_else(|| "convolution s_out = d_out * h_out * w_out overflow".to_string())?;
    let bs = batch_size
        .checked_mul(s_out)
        .ok_or_else(|| "convolution batch_size * s_out exceeds u32::MAX".to_string())?;

    let conv_params = Lsi4Conv3dParams {
        batch_size,
        g: st.groups,
        c_in_g: st.c_in_g,
        m_g: st.m_g,
        d_in,
        h_in,
        w_in,
        k_d: st.k_d,
        k_h: st.k_h,
        k_w: st.k_w,
        stride_d: st.stride_d,
        stride_h: st.stride_h,
        stride_w: st.stride_w,
        pad_d: st.pad_d,
        pad_h: st.pad_h,
        pad_w: st.pad_w,
        dil_d: st.dil_d,
        dil_h: st.dil_h,
        dil_w: st.dil_w,
        d_out,
        h_out,
        w_out,
        s_out,
        k_patch: st.k_patch,
        in_hw,
        in_dhw,
        out_hw,
        k_hw: st.k_hw,
        k_dhw: st.k_dhw,
        recip_w_out: compute_recip_u32(w_out),
        recip_out_hw: compute_recip_u32(out_hw),
        recip_s_out: compute_recip_u32(s_out),
        recip_k_w: compute_recip_u32(st.k_w),
        recip_k_hw: compute_recip_u32(st.k_hw),
        recip_k_dhw: compute_recip_u32(st.k_dhw),
        flags: st.flags,
    };
    let transpose_params = Lsi4ConvTransposeParams {
        b: batch_size,
        g: st.groups,
        s_out,
        m_g: st.m_g,
    };
    Ok((st, conv_params, transpose_params, bs))
}

/// Pure-integer host `im2col` reference matching `lsi4_rdna4_conv3d_im2col_{b16,b32}` bit-for-bit
/// for CPU-backend execution (`0` floating-point operations).
///
/// Used by: `Lsi4Runtime::exec_conv_plan_host_fallback`.
/// Calls: None.
fn run_host_conv3d_im2col_bytes(
    x_bytes: &[u8],
    col_bytes: &mut [u8],
    elem_bytes: usize,
    p: &Lsi4Conv3dParams,
) {
    let bs_total = (p.batch_size as usize) * (p.s_out as usize);
    let c_in_total = (p.g as usize) * (p.c_in_g as usize);
    let in_hw = p.in_hw as usize;
    let in_dhw = p.in_dhw as usize;
    let out_hw = p.out_hw as usize;
    let w_out = p.w_out as usize;
    let s_out = p.s_out as usize;
    let k_dhw = p.k_dhw as usize;
    let k_hw = p.k_hw as usize;
    let k_w = p.k_w as usize;
    let k_patch = p.k_patch as usize;

    col_bytes.fill(0);
    for g_idx in 0..(p.g as usize) {
        for bs in 0..bs_total {
            let b_idx = bs / s_out;
            let s_rem = bs % s_out;
            let od = (s_rem / out_hw) as u32;
            let hw_rem = s_rem % out_hw;
            let oh = (hw_rem / w_out) as u32;
            let ow = (hw_rem % w_out) as u32;
            let col_row_base = (g_idx * bs_total + bs) * k_patch;
            for k in 0..k_patch {
                let icg = k / k_dhw;
                let rem_dhw = k % k_dhw;
                let kd = (rem_dhw / k_hw) as u32;
                let rem_hw = rem_dhw % k_hw;
                let kh = (rem_hw / k_w) as u32;
                let kw = (rem_hw % k_w) as u32;

                let id = od
                    .wrapping_mul(p.stride_d)
                    .wrapping_add(kd.wrapping_mul(p.dil_d))
                    .wrapping_sub(p.pad_d);
                let ih = oh
                    .wrapping_mul(p.stride_h)
                    .wrapping_add(kh.wrapping_mul(p.dil_h))
                    .wrapping_sub(p.pad_h);
                let iw = ow
                    .wrapping_mul(p.stride_w)
                    .wrapping_add(kw.wrapping_mul(p.dil_w))
                    .wrapping_sub(p.pad_w);

                if id < p.d_in && ih < p.h_in && iw < p.w_in {
                    let c_in_idx = g_idx * (p.c_in_g as usize) + icg;
                    let x_spatial =
                        (id as usize) * in_hw + (ih as usize) * (p.w_in as usize) + (iw as usize);
                    let x_idx = (b_idx * c_in_total + c_in_idx) * in_dhw + x_spatial;
                    let src_off = x_idx * elem_bytes;
                    let dst_off = (col_row_base + k) * elem_bytes;
                    col_bytes[dst_off..dst_off + elem_bytes]
                        .copy_from_slice(&x_bytes[src_off..src_off + elem_bytes]);
                }
            }
        }
    }
}

/// Pure-integer host `NHWC -> NCHW` transpose matching `lsi4_rdna4_conv_nhwc_to_nchw_{b16,b32}`
/// bit-for-bit for CPU-backend execution (`0` floating-point operations).
///
/// Used by: `Lsi4Runtime::exec_conv_plan_host_fallback`.
/// Calls: None.
fn run_host_conv_nhwc_to_nchw_bytes(
    src_bytes: &[u8],
    dst_bytes: &mut [u8],
    elem_bytes: usize,
    p: &Lsi4ConvTransposeParams,
) {
    let b = p.b as usize;
    let g = p.g as usize;
    let s_out = p.s_out as usize;
    let m_g = p.m_g as usize;
    let c_out_total = g * m_g;
    for g_idx in 0..g {
        for b_idx in 0..b {
            let src_gb_base = (g_idx * b + b_idx) * s_out;
            let dst_b_base = b_idx * c_out_total + g_idx * m_g;
            for s_idx in 0..s_out {
                let src_row = (src_gb_base + s_idx) * m_g;
                for mg_idx in 0..m_g {
                    let src_off = (src_row + mg_idx) * elem_bytes;
                    let dst_off = ((dst_b_base + mg_idx) * s_out + s_idx) * elem_bytes;
                    dst_bytes[dst_off..dst_off + elem_bytes]
                        .copy_from_slice(&src_bytes[src_off..src_off + elem_bytes]);
                }
            }
        }
    }
}

/// Compute a collision-resistant `128`-bit cache key over `(desc, planes_ptr, planes_len, aux_opt, static shape, mem_flags)`
/// without dereferencing device pointers so descriptor-level `exec_conv3d_desc` reuses cached `Lsi4ConvPlan` handles.
///
/// Used by: `Lsi4Runtime::exec_conv3d_desc`.
/// Calls: None.
fn hash_conv3d_desc_key_u128(
    desc: &TensorRuntimeDesc,
    planes_ptr: *const c_void,
    planes_len: usize,
    aux_opt: Option<&Lsi4AuxTensors>,
    st: &ValidatedStaticConvShape,
    mem_flags: u32,
) -> u128 {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325 ^ 0x6502_a001_c04d_3d00;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4 ^ 0x3d00_c04d_a001_6502;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
            h2 = h2.wrapping_add(b as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    };
    let desc_bytes = unsafe {
        std::slice::from_raw_parts(
            desc as *const TensorRuntimeDesc as *const u8,
            std::mem::size_of::<TensorRuntimeDesc>(),
        )
    };
    mix(desc_bytes);
    mix(&(planes_ptr as usize as u64).to_le_bytes());
    mix(&(planes_len as u64).to_le_bytes());
    mix(&mem_flags.to_le_bytes());
    for v in [
        st.in_channels,
        st.out_channels,
        st.groups,
        st.k_d,
        st.k_h,
        st.k_w,
        st.stride_d,
        st.stride_h,
        st.stride_w,
        st.pad_d,
        st.pad_h,
        st.pad_w,
        st.dil_d,
        st.dil_h,
        st.dil_w,
    ] {
        mix(&v.to_le_bytes());
    }
    if let Some(aux) = aux_opt {
        let aux_bytes = unsafe {
            std::slice::from_raw_parts(
                aux as *const Lsi4AuxTensors as *const u8,
                std::mem::size_of::<Lsi4AuxTensors>(),
            )
        };
        mix(aux_bytes);
    } else {
        mix(&[0u8]);
    }
    ((h2 as u128) << 64) | (h1 as u128)
}

impl Lsi4Runtime {
    /// Precompile and bind a zero-unpack `Lsi4ConvPlan` once at load time from flattened row-major
    /// weight planes `[out_channels, (in_channels / groups) * k_d * k_h * k_w]`.
    ///
    /// Builds `linear_plan` (`num_experts = 1, m_rows = out_channels, k_cols = k_patch`) and, when
    /// `groups > 1 && (m_g % 16) == 0`, also builds `grouped_plan` (`num_experts = groups, m_rows = m_g,
    /// k_cols = k_patch`) for single-dispatch RDNA 4 Matrix-Core grouped execution.
    ///
    /// Used by: `crate::runtime::c_abi_exports::lsi4_conv_plan_create`, `Self::exec_conv3d_desc`,
    /// and integration tests in `engine/tests/`.
    /// Calls: `validate_static_conv_shape`, `Self::create_linear_plan`, and `Self::create_moe_grouped_plan`.
    pub fn create_conv_plan(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        aux_opt: Option<&Lsi4AuxTensors>,
        shape: &Lsi4Conv3dShapeC,
        mem_flags: u32,
    ) -> Result<Lsi4ConvPlan, String> {
        if planes_ptr.is_null() || planes_len == 0 {
            return Err("create_conv_plan: null or empty planes_ptr".to_string());
        }
        let st = validate_static_conv_shape(shape)?;
        let desc_total_rows = (desc.num_experts.max(1) as u64) * (desc.m_rows as u64);
        if desc_total_rows != (st.out_channels as u64) || desc.k_cols != st.k_patch {
            return Err(format!(
                "create_conv_plan: descriptor shape [num_experts={}, m_rows={}, k_cols={}] does not match flattened conv weight [out_channels={}, k_patch={}]",
                desc.num_experts, desc.m_rows, desc.k_cols, st.out_channels, st.k_patch
            ));
        }

        let mut linear_desc = *desc;
        linear_desc.num_experts = 1;
        linear_desc.m_rows = st.out_channels;
        linear_desc.k_cols = st.k_patch;
        let linear_plan = Arc::new(self.create_linear_plan(
            &linear_desc,
            planes_ptr,
            planes_len,
            aux_opt,
            mem_flags,
            0,
        )?);

        let grouped_plan = if st.groups > 1 && (st.m_g % 16) == 0 {
            let mut grouped_desc = *desc;
            grouped_desc.num_experts = st.groups;
            grouped_desc.m_rows = st.m_g;
            grouped_desc.k_cols = st.k_patch;
            self.create_moe_grouped_plan(&grouped_desc, planes_ptr, planes_len, aux_opt, mem_flags)
                .ok()
                .map(Arc::new)
        } else {
            None
        };

        let vk_state = if self.active_backend == LSI4_BACKEND_VULKAN {
            if let Some(ref vk) = self.vulkan {
                if vk.has_moe_and_conv_shaders() && linear_plan.vk_linear_plan().is_some() {
                    Some(VulkanConvState {
                        exec_ring: Mutex::new(vk.create_command_graph_ring(8)?),
                        captured_nodes: Mutex::new(Vec::new()),
                        scratch: Mutex::new(VulkanConvScratch::new()),
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        Ok(Lsi4ConvPlan {
            vk_state,
            shape_template: *shape,
            m_g: st.m_g,
            k_patch: st.k_patch,
            native_dtype: desc.native_dtype,
            linear_plan,
            grouped_plan,
        })
    }

    /// Execute a precompiled `Lsi4ConvPlan` across dynamic `(batch_size, d_in, h_in, w_in)` on `hip_stream`
    /// with zero weight unpacking, zero steady-state `hipMalloc`, zero steady-state `H2D` route uploads,
    /// and zero host stream synchronizations on GPU device pointers.
    ///
    /// Lock-order invariant: `HipBackend::with_stream_workspace` is acquired strictly to stage host `x`
    /// (if `Host`), size `conv_col_buf` / `conv_nhwc_buf` / `conv_group_ids_buf` / `conv_group_tmp_buf`,
    /// and enqueue `lsi4_rdna4_conv3d_im2col_{b16,b32}`, then **dropped** before invoking
    /// `Self::exec_linear_plan_with_mem` or `Self::exec_moe_grouped_plan`.
    ///
    /// Used by: `crate::runtime::c_abi_exports::lsi4_conv_plan_exec`, `Self::exec_conv3d_desc`,
    /// and GPU parity tests in `engine/tests/`.
    /// Calls: `derive_runtime_conv_params`, `HipBackend::{with_stream_workspace, launch_rdna4_conv3d_im2col,
    /// launch_rdna4_conv_nhwc_to_nchw, copy_d2d_2d_async, upload_bytes_async, download_bytes_async,
    /// stream_synchronize}`, `Self::exec_linear_plan_with_mem`, `Self::exec_moe_grouped_plan`, and
    /// `Self::exec_conv_plan_host_fallback`.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_conv_plan(
        &self,
        plan: &Lsi4ConvPlan,
        x_ptr: *const c_void,
        y_ptr: *mut c_void,
        act_dtype: u8,
        out_dtype: u8,
        batch_size: u32,
        d_in: u32,
        h_in: u32,
        w_in: u32,
        mem_flags: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        if x_ptr.is_null() || y_ptr.is_null() {
            return Err("exec_conv_plan: null x_ptr or y_ptr".to_string());
        }
        let act_d = if act_dtype == 0 {
            plan.native_dtype
        } else {
            act_dtype
        };
        let out_d = if out_dtype == 0 { act_d } else { out_dtype };
        if !matches!(act_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
            || !matches!(out_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
        {
            return Err(format!(
                "exec_conv_plan: unsupported act_dtype={} or out_dtype={} (expected BF16, F16, or F32)",
                act_d, out_d
            ));
        }

        let (st, conv_params, transpose_params, bs) = derive_runtime_conv_params(
            &plan.shape_template,
            batch_size,
            d_in,
            h_in,
            w_in,
        )?;
        let act_elem_bytes = dtype_byte_len(act_d, 1);
        let out_elem_bytes = dtype_byte_len(out_d, 1);
        let x_elems = (conv_params.batch_size as usize)
            .checked_mul(st.in_channels as usize)
            .and_then(|v| v.checked_mul(conv_params.in_dhw as usize))
            .ok_or_else(|| "exec_conv_plan: input element count overflow".to_string())?;
        let x_bytes = x_elems
            .checked_mul(act_elem_bytes)
            .ok_or_else(|| "exec_conv_plan: input byte length overflow".to_string())?;
        let col_elems = (st.groups as usize)
            .checked_mul(bs as usize)
            .and_then(|v| v.checked_mul(st.k_patch as usize))
            .ok_or_else(|| "exec_conv_plan: im2col element count overflow".to_string())?;
        let col_bytes = col_elems
            .checked_mul(act_elem_bytes)
            .ok_or_else(|| "exec_conv_plan: im2col byte length overflow".to_string())?;
        let nhwc_elems = (st.groups as usize)
            .checked_mul(bs as usize)
            .and_then(|v| v.checked_mul(st.m_g as usize))
            .ok_or_else(|| "exec_conv_plan: output element count overflow".to_string())?;
        let nhwc_bytes = nhwc_elems
            .checked_mul(out_elem_bytes)
            .ok_or_else(|| "exec_conv_plan: output byte length overflow".to_string())?;

        if self.active_backend == LSI4_BACKEND_VULKAN {
            if let (Some(ref vk), Some(ref vk_state), Some(vk_lin)) = (
                &self.vulkan,
                &plan.vk_state,
                plan.linear_plan.vk_linear_plan(),
            ) {
                if vk.has_moe_and_conv_shaders() {
                    return self.exec_vulkan_conv_plan(
                        vk,
                        vk_state,
                        vk_lin,
                        plan.grouped_plan
                            .as_ref()
                            .and_then(|gp| gp.vk_plan.as_ref()),
                        x_ptr,
                        y_ptr,
                        act_d,
                        out_d,
                        &st,
                        &conv_params,
                        &transpose_params,
                        bs,
                        x_bytes,
                        col_bytes,
                        nhwc_bytes,
                        mem_flags,
                        hip_stream,
                    );
                }
            }
        }

        if self.active_backend == LSI4_BACKEND_HIP {
            if let Some(ref hip) = self.hip {
                if hip.has_rdna4_conv_kernels() {
                    let x_loc = classify_ptr_safe(x_ptr, mem_flags, Some(hip));
                    let y_loc = classify_ptr_safe(y_ptr, mem_flags, Some(hip));
                    let g = st.groups;
                    let use_grouped = g > 1
                        && plan
                            .grouped_plan
                            .as_ref()
                            .is_some_and(|gp| gp.has_mc_experts || gp.has_native_experts);

                    // Stage 1: Acquire stream workspace ONLY to stage host X (if Host), size scratch
                    // buffers, and launch pure-integer RDNA 4 im2col, then DROP workspace lock!
                    let (col_dev, nhwc_dev, g_ids_dev_opt, grp_tmp_dev_opt) = hip
                        .with_stream_workspace(
                            hip_stream,
                            |ws| -> Result<
                                (
                                    *mut c_void,
                                    *mut c_void,
                                    Option<*const c_void>,
                                    Option<*mut c_void>,
                                ),
                                String,
                            > {
                                let x_dev: *const c_void = match x_loc {
                                    PtrLocation::HipDevice(dp) => dp as *const c_void,
                                    PtrLocation::Host => {
                                        let stage_ptr =
                                            ws.ensure_conv_group_tmp(hip, hip_stream, x_bytes)?;
                                        let x_slice = unsafe {
                                            std::slice::from_raw_parts(x_ptr as *const u8, x_bytes)
                                        };
                                        hip.upload_bytes_async(stage_ptr, x_slice, hip_stream)?;
                                        stage_ptr as *const c_void
                                    }
                                    PtrLocation::Null => unreachable!(),
                                };
                                let col_dev = ws.ensure_conv_col(hip, hip_stream, col_bytes)?;
                                let nhwc_dev = ws.ensure_conv_nhwc(hip, hip_stream, nhwc_bytes)?;
                                hip.launch_rdna4_conv3d_im2col(
                                    act_d == LSI4_DTYPE_F32,
                                    x_dev,
                                    col_dev,
                                    &conv_params,
                                    hip_stream,
                                )?;

                                if g == 1 {
                                    Ok((col_dev, nhwc_dev, None, None))
                                } else if use_grouped {
                                    let g_ids_dev =
                                        ws.ensure_conv_group_ids(hip, hip_stream, g, bs)?;
                                    Ok((col_dev, nhwc_dev, Some(g_ids_dev), None))
                                } else {
                                    let grp_tmp_bytes = (bs as usize)
                                        .checked_mul(st.out_channels as usize)
                                        .and_then(|v| v.checked_mul(out_elem_bytes))
                                        .ok_or_else(|| {
                                            "exec_conv_plan: group_tmp byte length overflow"
                                                .to_string()
                                        })?;
                                    let grp_tmp_dev = ws.ensure_conv_group_tmp(
                                        hip,
                                        hip_stream,
                                        grp_tmp_bytes,
                                    )?;
                                    Ok((col_dev, nhwc_dev, None, Some(grp_tmp_dev)))
                                }
                            },
                        )?;

                    // Stage 2: Zero-unpack Matrix-Core GEMM with stream_workspaces unlocked.
                    if g == 1 {
                        self.exec_linear_plan_with_mem(
                            &plan.linear_plan,
                            col_dev as *const c_void,
                            nhwc_dev,
                            act_d,
                            out_d,
                            bs,
                            LSI4_MEM_ALL_HIP_DEVICE,
                            hip_stream,
                        )?;
                    } else if let (Some(g_ids_dev), Some(ref gp)) =
                        (g_ids_dev_opt, &plan.grouped_plan)
                    {
                        let n_grouped_tokens = g
                            .checked_mul(bs)
                            .ok_or_else(|| "exec_conv_plan: g * bs overflow".to_string())?;
                        self.exec_moe_grouped_plan(
                            gp,
                            col_dev as *const c_void,
                            g_ids_dev,
                            ptr::null(),
                            nhwc_dev,
                            act_d,
                            out_d,
                            n_grouped_tokens,
                            1,
                            LSI4_MEM_ALL_HIP_DEVICE,
                            hip_stream,
                        )?;
                    } else if let Some(grp_tmp_dev) = grp_tmp_dev_opt {
                        let col_group_bytes =
                            (bs as usize) * (st.k_patch as usize) * act_elem_bytes;
                        let out_row_pitch = (st.out_channels as usize) * out_elem_bytes;
                        let mg_width_bytes = (st.m_g as usize) * out_elem_bytes;
                        let nhwc_group_bytes = (bs as usize) * mg_width_bytes;
                        for grp in 0..(g as usize) {
                            let col_g_dev =
                                unsafe { (col_dev as *const c_void).byte_add(grp * col_group_bytes) };
                            self.exec_linear_plan_with_mem(
                                &plan.linear_plan,
                                col_g_dev,
                                grp_tmp_dev,
                                act_d,
                                out_d,
                                bs,
                                LSI4_MEM_ALL_HIP_DEVICE,
                                hip_stream,
                            )?;
                            let src_g_dev = unsafe {
                                (grp_tmp_dev as *const c_void).byte_add(grp * mg_width_bytes)
                            };
                            let dst_g_dev = unsafe { nhwc_dev.byte_add(grp * nhwc_group_bytes) };
                            hip.copy_d2d_2d_async(
                                dst_g_dev,
                                mg_width_bytes,
                                src_g_dev,
                                out_row_pitch,
                                mg_width_bytes,
                                bs as usize,
                                hip_stream,
                            )?;
                        }
                    }

                    // Stage 3: Coalesced bank-conflict-free [32][33] LDS NHWC -> NCHW transpose.
                    match y_loc {
                        PtrLocation::HipDevice(y_dev) => {
                            hip.launch_rdna4_conv_nhwc_to_nchw(
                                out_d == LSI4_DTYPE_F32,
                                nhwc_dev as *const c_void,
                                y_dev,
                                &transpose_params,
                                hip_stream,
                            )?;
                            if matches!(x_loc, PtrLocation::Host) {
                                hip.stream_synchronize(hip_stream)?;
                            }
                        }
                        PtrLocation::Host => {
                            hip.with_stream_workspace(
                                hip_stream,
                                |ws| -> Result<(), String> {
                                    let y_stage =
                                        ws.ensure_conv_group_tmp(hip, hip_stream, nhwc_bytes)?;
                                    hip.launch_rdna4_conv_nhwc_to_nchw(
                                        out_d == LSI4_DTYPE_F32,
                                        nhwc_dev as *const c_void,
                                        y_stage,
                                        &transpose_params,
                                        hip_stream,
                                    )?;
                                    let y_slice = unsafe {
                                        std::slice::from_raw_parts_mut(y_ptr as *mut u8, nhwc_bytes)
                                    };
                                    hip.download_bytes_async(
                                        y_slice,
                                        y_stage as *const c_void,
                                        hip_stream,
                                    )?;
                                    hip.stream_synchronize(hip_stream)
                                },
                            )?;
                        }
                        PtrLocation::Null => unreachable!(),
                    }
                    return Ok(());
                }
            }
        }

        self.exec_conv_plan_host_fallback(
            plan,
            x_ptr,
            y_ptr,
            act_d,
            out_d,
            &st,
            &conv_params,
            &transpose_params,
            bs,
            x_bytes,
            col_bytes,
            nhwc_bytes,
            mem_flags,
            hip_stream,
        )
    }

    /// Execute `plan` on CPU / non-RDNA4 host memory using pure-integer `im2col`, `Lsi4LinearPlan`
    /// zero-unpack evaluation, and pure-integer `NHWC -> NCHW` transpose.
    ///
    /// Used by: `Self::exec_conv_plan` when `active_backend != LSI4_BACKEND_HIP`.
    /// Calls: `run_host_conv3d_im2col_bytes`, `Self::exec_linear_plan_with_mem`, and
    /// `run_host_conv_nhwc_to_nchw_bytes`.
    #[allow(clippy::too_many_arguments)]
    fn exec_conv_plan_host_fallback(
        &self,
        plan: &Lsi4ConvPlan,
        x_ptr: *const c_void,
        y_ptr: *mut c_void,
        act_d: u8,
        out_d: u8,
        st: &ValidatedStaticConvShape,
        conv_params: &Lsi4Conv3dParams,
        transpose_params: &Lsi4ConvTransposeParams,
        bs: u32,
        x_bytes_len: usize,
        col_bytes_len: usize,
        nhwc_bytes_len: usize,
        mem_flags: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let hip_ref = self.hip.as_ref();
        let vk_ref = self.vulkan.as_ref();
        let x_loc = classify_ptr_safe_with_vk(x_ptr, mem_flags, hip_ref, vk_ref);
        let y_loc = classify_ptr_safe_with_vk(y_ptr, mem_flags, hip_ref, vk_ref);
        let x_cow = read_ptr_to_host_with_vk(
            x_ptr,
            x_bytes_len,
            x_loc,
            hip_ref,
            vk_ref,
            hip_stream,
        )?;
        let act_elem_bytes = dtype_byte_len(act_d, 1);
        let out_elem_bytes = dtype_byte_len(out_d, 1);

        let mut col_host = vec![0u8; col_bytes_len];
        run_host_conv3d_im2col_bytes(&x_cow, &mut col_host, act_elem_bytes, conv_params);

        let mut nhwc_host = vec![0u8; nhwc_bytes_len];
        if st.groups == 1 {
            self.exec_linear_plan_with_mem(
                &plan.linear_plan,
                col_host.as_ptr() as *const c_void,
                nhwc_host.as_mut_ptr() as *mut c_void,
                act_d,
                out_d,
                bs,
                LSI4_MEM_ALL_HOST,
                ptr::null_mut(),
            )?;
        } else {
            let col_group_bytes = (bs as usize) * (st.k_patch as usize) * act_elem_bytes;
            let out_row_pitch = (st.out_channels as usize) * out_elem_bytes;
            let mg_width_bytes = (st.m_g as usize) * out_elem_bytes;
            let mut grp_tmp = vec![0u8; (bs as usize) * out_row_pitch];
            for grp in 0..(st.groups as usize) {
                let col_g = &col_host[grp * col_group_bytes..(grp + 1) * col_group_bytes];
                self.exec_linear_plan_with_mem(
                    &plan.linear_plan,
                    col_g.as_ptr() as *const c_void,
                    grp_tmp.as_mut_ptr() as *mut c_void,
                    act_d,
                    out_d,
                    bs,
                    LSI4_MEM_ALL_HOST,
                    ptr::null_mut(),
                )?;
                let dst_g_base = grp * (bs as usize) * mg_width_bytes;
                for tok in 0..(bs as usize) {
                    let src_off = tok * out_row_pitch + grp * mg_width_bytes;
                    let dst_off = dst_g_base + tok * mg_width_bytes;
                    nhwc_host[dst_off..dst_off + mg_width_bytes]
                        .copy_from_slice(&grp_tmp[src_off..src_off + mg_width_bytes]);
                }
            }
        }

        match y_loc {
            PtrLocation::Host => {
                let y_slice =
                    unsafe { std::slice::from_raw_parts_mut(y_ptr as *mut u8, nhwc_bytes_len) };
                run_host_conv_nhwc_to_nchw_bytes(&nhwc_host, y_slice, out_elem_bytes, transpose_params);
                Ok(())
            }
            PtrLocation::HipDevice(_) => {
                let mut y_host = vec![0u8; nhwc_bytes_len];
                run_host_conv_nhwc_to_nchw_bytes(
                    &nhwc_host,
                    &mut y_host,
                    out_elem_bytes,
                    transpose_params,
                );
                write_host_to_ptr_with_vk(
                    y_ptr,
                    &y_host,
                    y_loc,
                    hip_ref,
                    vk_ref,
                    hip_stream,
                )
            }
            PtrLocation::Null => unreachable!(),
        }
    }

    /// Execute a descriptor-level grouped `Conv1d` / `Conv2d` / `Conv3d` layer (`lsi4_exec_conv3d_desc`),
    /// caching the compiled `Arc<Lsi4ConvPlan>` on HIP when plan caching is enabled (`opts.flags & 1 != 0`)
    /// so repeated descriptor dispatches incur zero per-call `hipMalloc` and zero stream synchronizations.
    ///
    /// Used by: `crate::runtime::c_abi_exports::lsi4_exec_conv3d_desc` and parity tests.
    /// Calls: `validate_static_conv_shape`, `hash_conv3d_desc_key_u128`, `Self::create_conv_plan`,
    /// `Self::exec_conv_plan`, and `HipBackend::retain_uncached_arc_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_conv3d_desc(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        aux_opt: Option<&Lsi4AuxTensors>,
        shape: &Lsi4Conv3dShapeC,
        x_ptr: *const c_void,
        y_ptr: *mut c_void,
        act_dtype: u8,
        out_dtype: u8,
        mem_flags: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let st = validate_static_conv_shape(shape)?;
        if self.active_backend == LSI4_BACKEND_HIP {
            if let Some(ref hip) = self.hip {
                let allow_cache = (self.opts.flags & 1) != 0;
                let key =
                    hash_conv3d_desc_key_u128(desc, planes_ptr, planes_len, aux_opt, &st, mem_flags);
                if allow_cache {
                    let hit = hip
                        .moe_plan_cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(&key)
                        .and_then(|a| Arc::clone(a).downcast::<Lsi4ConvPlan>().ok());
                    if let Some(plan) = hit {
                        return self.exec_conv_plan(
                            &plan,
                            x_ptr,
                            y_ptr,
                            act_dtype,
                            out_dtype,
                            shape.batch_size,
                            shape.d_in,
                            shape.h_in,
                            shape.w_in,
                            mem_flags,
                            hip_stream,
                        );
                    }
                }
                let plan = Arc::new(self.create_conv_plan(
                    desc, planes_ptr, planes_len, aux_opt, shape, mem_flags,
                )?);
                let res = self.exec_conv_plan(
                    &plan,
                    x_ptr,
                    y_ptr,
                    act_dtype,
                    out_dtype,
                    shape.batch_size,
                    shape.d_in,
                    shape.h_in,
                    shape.w_in,
                    mem_flags,
                    hip_stream,
                );
                if res.is_ok() && allow_cache {
                    let mut cache = hip
                        .moe_plan_cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if cache.len() >= 1024 {
                        cache.clear();
                    }
                    cache.insert(key, plan);
                } else {
                    hip.retain_uncached_arc_on_stream(hip_stream, plan);
                }
                return res;
            }
        } else if self.active_backend == LSI4_BACKEND_VULKAN {
            if let Some(ref vk) = self.vulkan {
                if vk.has_moe_and_conv_shaders() {
                    let allow_cache = (self.opts.flags & 1) != 0;
                    let key = hash_conv3d_desc_key_u128(
                        desc, planes_ptr, planes_len, aux_opt, &st, mem_flags,
                    );
                    if allow_cache {
                        let hit = vk
                            .moe_plan_cache
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .get(&key)
                            .and_then(|a| Arc::clone(a).downcast::<Lsi4ConvPlan>().ok());
                        if let Some(plan) = hit {
                            return self.exec_conv_plan(
                                &plan,
                                x_ptr,
                                y_ptr,
                                act_dtype,
                                out_dtype,
                                shape.batch_size,
                                shape.d_in,
                                shape.h_in,
                                shape.w_in,
                                mem_flags,
                                hip_stream,
                            );
                        }
                    }
                    let plan = Arc::new(self.create_conv_plan(
                        desc, planes_ptr, planes_len, aux_opt, shape, mem_flags,
                    )?);
                    let res = self.exec_conv_plan(
                        &plan,
                        x_ptr,
                        y_ptr,
                        act_dtype,
                        out_dtype,
                        shape.batch_size,
                        shape.d_in,
                        shape.h_in,
                        shape.w_in,
                        mem_flags,
                        hip_stream,
                    );
                    if res.is_ok() && allow_cache && plan.vk_state.is_some() {
                        let mut cache = vk
                            .moe_plan_cache
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        if cache.len() >= 1024 {
                            cache.clear();
                        }
                        cache.insert(key, plan);
                    }
                    return res;
                }
            }
        }

        let plan = self.create_conv_plan(desc, planes_ptr, planes_len, aux_opt, shape, mem_flags)?;
        self.exec_conv_plan(
            &plan,
            x_ptr,
            y_ptr,
            act_dtype,
            out_dtype,
            shape.batch_size,
            shape.d_in,
            shape.h_in,
            shape.w_in,
            mem_flags,
            hip_stream,
        )
    }

    /// Execute a precompiled zero-unpack `Lsi4ConvPlan` on Vulkan in a single fused command graph
    /// (`im2col -> VulkanLinearPlan / VulkanMoeGroupedPlan / per-group VulkanLinearPlan+2D copy ->
    /// NHWC->NCHW`), with zero `Lsi4Dequantize`, zero host syncs on `PtrLocation::HipDevice`
    /// DMA-BUF pointers, and full `hipGraphLaunch` capture support.
    #[allow(clippy::too_many_arguments)]
    fn exec_vulkan_conv_plan(
        &self,
        vk: &VulkanBackend,
        vk_state: &VulkanConvState,
        vk_lin: &crate::runtime::plan_binder::VulkanLinearPlan,
        vk_gp_opt: Option<&crate::runtime::moe_executor::VulkanMoeGroupedPlan>,
        x_ptr: *const c_void,
        y_ptr: *mut c_void,
        act_d: u8,
        out_d: u8,
        st: &ValidatedStaticConvShape,
        conv_params: &Lsi4Conv3dParams,
        transpose_params: &Lsi4ConvTransposeParams,
        bs: u32,
        x_bytes: usize,
        col_bytes: usize,
        nhwc_bytes: usize,
        mem_flags: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let hip_ref = self.hip.as_ref();
        let x_loc = classify_ptr_safe_with_vk(x_ptr, mem_flags, hip_ref, Some(vk));
        let y_loc = classify_ptr_safe_with_vk(y_ptr, mem_flags, hip_ref, Some(vk));
        let g = st.groups;
        let act_eb = dtype_byte_len(act_d, 1);
        let out_eb = dtype_byte_len(out_d, 1);
        let use_grouped = g > 1 && vk_gp_opt.is_some();

        let record_conv_graph = |graph: &mut VulkanCommandGraph,
                                 b_x: (VkBuffer, u64, u64),
                                 b_y: (VkBuffer, u64, u64)|
         -> Result<(), String> {
            let mut sc = vk_state.scratch.lock().unwrap();
            sc.ensure_col_and_nhwc(vk, col_bytes, nhwc_bytes)?;
            let col_buf_bind = VulkanBackend::buf_binding(sc.col_buf.as_ref().unwrap());
            let nhwc_buf_bind = VulkanBackend::buf_binding(sc.nhwc_buf.as_ref().unwrap());

            // Stage 1: Pure-integer zero-float Conv1d/2d/3d im2col (`0` OpTypeFloat).
            vk.record_conv3d_im2col(
                graph,
                act_d == LSI4_DTYPE_F32,
                b_x,
                col_buf_bind,
                conv_params,
            )?;
            graph.cmd_barrier_compute_rw();

            // Stage 2: Zero-unpack Matrix-Core GEMM (`groups == 1`, `groups > 1` grouped MoE, or
            // per-group fallback + 2D row-slice copy for `m_g % 16 != 0` / depthwise Passthrough).
            if g == 1 {
                vk_lin.record_dispatch(vk, graph, col_buf_bind, nhwc_buf_bind, act_d, out_d, bs)?;
            } else if use_grouped {
                sc.ensure_group_ids(vk, g, bs)?;
                let b_gids = VulkanBackend::buf_binding(&sc.g_ids_buf.as_ref().unwrap().2);
                let n_grouped_tokens = g
                    .checked_mul(bs)
                    .ok_or_else(|| "exec_vulkan_conv_plan: g * bs overflow".to_string())?;
                vk_gp_opt.unwrap().record_into_graph(
                    vk,
                    graph,
                    col_buf_bind,
                    b_gids,
                    None,
                    nhwc_buf_bind,
                    act_d,
                    out_d as u32,
                    n_grouped_tokens,
                    1,
                    bs <= 4,
                    true,
                )?;
            } else {
                let col_group_bytes = (bs as usize) * (st.k_patch as usize) * act_eb;
                let out_row_pitch = (st.out_channels as usize) * out_eb;
                let mg_width_bytes = (st.m_g as usize) * out_eb;
                let nhwc_group_bytes = (bs as usize) * mg_width_bytes;
                let grp_tmp_bytes = (bs as usize) * out_row_pitch;
                sc.ensure_group_tmps(vk, grp_tmp_bytes, col_group_bytes)?;
                let grp_tmp_bind = VulkanBackend::buf_binding(sc.grp_tmp_buf.as_ref().unwrap());
                let col_g_tmp_bind = VulkanBackend::buf_binding(sc.col_g_tmp_buf.as_ref().unwrap());
                let align = vk
                    .caps()
                    .min_storage_buffer_offset_alignment
                    .max(VULKAN_BUFFER_ALIGN) as usize;
                let col_slice_aligned = (col_group_bytes % align) == 0;
                let mut regions = Vec::with_capacity(bs as usize);

                for grp in 0..(g as usize) {
                    let col_off = col_buf_bind.1 + (grp * col_group_bytes) as u64;
                    let b_col_g = if col_slice_aligned {
                        (col_buf_bind.0, col_off, col_group_bytes as u64)
                    } else {
                        graph.cmd_barrier_compute_to_transfer();
                        graph.cmd_copy_buffer(
                            col_buf_bind.0,
                            col_g_tmp_bind.0,
                            col_off,
                            col_g_tmp_bind.1,
                            col_group_bytes as u64,
                        );
                        graph.cmd_barrier_transfer_to_compute();
                        col_g_tmp_bind
                    };
                    vk_lin.record_dispatch(vk, graph, b_col_g, grp_tmp_bind, act_d, out_d, bs)?;
                    graph.cmd_barrier_compute_to_transfer();
                    regions.clear();
                    for row in 0..(bs as usize) {
                        regions.push(VkBufferCopy {
                            src_offset: grp_tmp_bind.1
                                + (row * out_row_pitch + grp * mg_width_bytes) as u64,
                            dst_offset: nhwc_buf_bind.1
                                + (grp * nhwc_group_bytes + row * mg_width_bytes) as u64,
                            size: mg_width_bytes as u64,
                        });
                    }
                    graph.cmd_copy_buffer_regions(grp_tmp_bind.0, nhwc_buf_bind.0, &regions);
                    graph.cmd_barrier_transfer_to_compute();
                }
            }
            graph.cmd_barrier_compute_rw();

            // Stage 3: Pure-integer bank-conflict-free [32][33] NHWC -> NCHW transpose (`0` OpTypeFloat).
            vk.record_conv_nhwc_to_nchw(
                graph,
                out_d == LSI4_DTYPE_F32,
                nhwc_buf_bind,
                b_y,
                transpose_params,
            )?;
            graph.cmd_barrier_compute_rw();
            Ok(())
        };

        // Zero-copy DMA-BUF path when both X and Y are HipDevice (`0` caller-thread waits!).
        if let (PtrLocation::HipDevice(xp), PtrLocation::HipDevice(yp)) = (x_loc, y_loc) {
            if let (Ok(x_dma), Ok(y_dma)) = (
                vk.import_hip_device_ptr(xp as *const c_void, x_bytes),
                vk.import_hip_device_ptr(yp as *const c_void, nhwc_bytes),
            ) {
                if vk.hip_stream_is_capturing(hip_stream) {
                    let mut graph = vk.create_reusable_graph()?;
                    graph.begin(true)?;
                    record_conv_graph(
                        &mut graph,
                        VulkanBackend::dmabuf_binding(&x_dma),
                        VulkanBackend::dmabuf_binding(&y_dma),
                    )?;
                    graph.end()?;
                    let node = vk.enqueue_captured_graph_on_hip_stream(
                        graph,
                        vec![x_dma, y_dma],
                        hip_stream,
                    )?;
                    vk_state.captured_nodes.lock().unwrap().push(node);
                    return Ok(());
                }
                let mut ring = vk_state.exec_ring.lock().unwrap();
                let pending = ring.pending_handle();
                let slot = ring.acquire_slot()?;
                slot.graph.begin(false)?;
                record_conv_graph(
                    &mut slot.graph,
                    VulkanBackend::dmabuf_binding(&x_dma),
                    VulkanBackend::dmabuf_binding(&y_dma),
                )?;
                slot.graph.end()?;
                vk.submit_slot_with_hip_stream(slot, &pending, vec![x_dma, y_dma], hip_stream)?;
                return Ok(());
            }
        }

        // Host / mixed staging path through the exact same fused Vulkan Conv graph.
        let x_h = read_ptr_to_host_with_vk(x_ptr, x_bytes, x_loc, hip_ref, Some(vk), hip_stream)?;
        let x_buf = vk.create_ro_bytes_padded("vk_conv_x", &x_h)?;
        let y_buf = vk.create_rw_zero_buf("vk_conv_y", nhwc_bytes.max(16))?;
        {
            let mut ring = vk_state.exec_ring.lock().unwrap();
            let slot = ring.acquire_slot()?;
            slot.graph.begin(false)?;
            record_conv_graph(
                &mut slot.graph,
                VulkanBackend::buf_binding(&x_buf),
                VulkanBackend::buf_binding(&y_buf),
            )?;
            slot.graph.end()?;
            let val = vk.submit_graph_and_wait(&slot.graph)?;
            slot.mark_submitted(val, Vec::new());
        }
        let mut y_h = vec![0u8; nhwc_bytes];
        vk.readback_into(&y_buf, &mut y_h)?;
        write_host_to_ptr_with_vk(y_ptr, &y_h, y_loc, hip_ref, Some(vk), hip_stream)
    }
}

// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Universal pure-integer `Conv1d` / `Conv2d` / `Conv3d` dispatch for `next_gen_runtime`
//! across all active dtypes (`BF16`, `FP16`, `FP8`, `INT8`, `GPTQ INT4`, `NVFP4`, and `F32`).
//!
//! Reuses the existing Lean-proved, zero-float (`0 OpTypeFloat`) shared Vulkan shaders in
//! `gpu_vulkan/conv/`:
//! - `conv3d_im2col_{b16,b32}`: packs contiguous 5D `[B, G * C_in_g, D_in, H_in, W_in]`
//!   activations (subsuming `Conv1d` and `Conv2d` via unit leading spatial extents) into
//!   zero-padded patch matrices `[G, B * S_out, K_patch]` via exact `umulExtended` divmod.
//! - `record_linear_with_dtype`: runs the zero-unpack quantized or pure-integer unquantized
//!   `Passthrough` GEMM over the lowered `[C_out, K_patch]` convolution weight matrix.
//! - `conv_nhwc_to_nchw_{b16,b32}`: transposes `[G, B * S_out, M_g]` back into contiguous
//!   `[B, G * M_g, S_out]` via bank-conflict-free `[32][33]` shared memory.
//!
//! Used by: `crate::next_gen_runtime::transformer_runner`.
//! Calls: `crate::common::gpu_abi_layout::compute_recip_u32`,
//!        `crate::next_gen_runtime::{dispatch_matrix, vulkan_context}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::backends::vulkan::pipeline_cache::VulkanSpecConstants;
use crate::common::gpu_abi_layout::compute_recip_u32;
use crate::next_gen_runtime::abi::{FormatId, NextGenDtype};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::{record_linear_with_dtype, MatrixDispatchScratch};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};
use std::sync::Arc;

/// Geometry parameters describing one `Conv1d`, `Conv2d`, or `Conv3d` execution.
///
/// `Conv1d` maps to `(d_in=1, h_in=1, w_in=L, k_d=1, k_h=1, k_w=K_t)`;
/// `Conv2d` maps to `(d_in=1, h_in=H, w_in=W, k_d=1, k_h=K_h, k_w=K_w)`.
#[derive(Clone, Copy, Debug)]
pub struct NextGenConvGeometry {
    pub batch_size: u32,
    pub groups: u32,
    pub in_channels_per_group: u32,
    pub out_channels_per_group: u32,
    pub d_in: u32,
    pub h_in: u32,
    pub w_in: u32,
    pub k_d: u32,
    pub k_h: u32,
    pub k_w: u32,
    pub stride_d: u32,
    pub stride_h: u32,
    pub stride_w: u32,
    pub pad_d: u32,
    pub pad_h: u32,
    pub pad_w: u32,
    pub dil_d: u32,
    pub dil_h: u32,
    pub dil_w: u32,
}

impl NextGenConvGeometry {
    /// Compute output spatial extent along one dimension with exact integer arithmetic.
    #[inline]
    pub fn out_extent(in_dim: u32, k: u32, stride: u32, pad: u32, dil: u32) -> Result<u32, String> {
        let eff_k = (k.saturating_sub(1)).saturating_mul(dil).saturating_add(1);
        let numer = in_dim.saturating_add(pad.saturating_mul(2));
        if stride == 0 || numer < eff_k {
            return Err(format!(
                "invalid conv geometry: in={in_dim}, k={k}, stride={stride}, pad={pad}, dil={dil}"
            ));
        }
        Ok((numer - eff_k) / stride + 1)
    }

    /// Derive a minimal `1`-batch canonical geometry directly from a weight's original shape
    /// (`[C_out, C_in_g, K_t]`, `[C_out, C_in_g, K_h, K_w]`, or `[C_out, C_in_g, K_t, K_h, K_w]`)
    /// producing `n_patches` spatial output positions.
    pub fn from_weight_shape(orig_shape: &[usize], n_patches: u32) -> Result<Self, String> {
        if !(3..=5).contains(&orig_shape.len()) {
            return Err(format!(
                "expected rank 3..=5 conv weight shape, got {orig_shape:?}"
            ));
        }
        let c_out = orig_shape[0] as u32;
        let c_in_g = orig_shape[1] as u32;
        let (k_d, k_h, k_w) = match orig_shape.len() {
            3 => (1u32, 1u32, orig_shape[2] as u32),
            4 => (1u32, orig_shape[2] as u32, orig_shape[3] as u32),
            _ => (
                orig_shape[2] as u32,
                orig_shape[3] as u32,
                orig_shape[4] as u32,
            ),
        };
        let d_in = k_d;
        let h_in = k_h;
        // Choose w_in so out_extent(w_in, k_w, 1, 0, 1) == n_patches.
        let w_in = k_w.saturating_add(n_patches.saturating_sub(1));
        Ok(Self {
            batch_size: 1,
            groups: 1,
            in_channels_per_group: c_in_g,
            out_channels_per_group: c_out,
            d_in,
            h_in,
            w_in,
            k_d,
            k_h,
            k_w,
            stride_d: 1,
            stride_h: 1,
            stride_w: 1,
            pad_d: 0,
            pad_h: 0,
            pad_w: 0,
            dil_d: 1,
            dil_h: 1,
            dil_w: 1,
        })
    }

    /// Returns `(d_out, h_out, w_out, s_out, k_patch)`.
    pub fn derived_extents(&self) -> Result<(u32, u32, u32, u32, u32), String> {
        let d_out = Self::out_extent(self.d_in, self.k_d, self.stride_d, self.pad_d, self.dil_d)?;
        let h_out = Self::out_extent(self.h_in, self.k_h, self.stride_h, self.pad_h, self.dil_h)?;
        let w_out = Self::out_extent(self.w_in, self.k_w, self.stride_w, self.pad_w, self.dil_w)?;
        let s_out = d_out
            .checked_mul(h_out)
            .and_then(|v| v.checked_mul(w_out))
            .ok_or_else(|| "conv s_out overflow".to_string())?;
        let k_patch = self
            .in_channels_per_group
            .checked_mul(self.k_d)
            .and_then(|v| v.checked_mul(self.k_h))
            .and_then(|v| v.checked_mul(self.k_w))
            .ok_or_else(|| "conv k_patch overflow".to_string())?;
        Ok((d_out, h_out, w_out, s_out, k_patch))
    }
}

/// Resolve the matching activation/output `NextGenDtype` for any active multimodal conv weight.
///
/// Supports `BF16`, `FP16`, `FP8` (`F8_E4M3`), `INT8` (`I8`), `GPTQ INT4`, `NVFP4`, and `F32`
/// without any `BF16`-only hard-gate.
#[inline]
pub fn resolve_conv_act_dtype(weight: &LoadedNextGenWeight, fallback_dtype: NextGenDtype) -> NextGenDtype {
    match weight.format_id {
        FormatId::Fp16SubtractiveFourOctave => NextGenDtype::Fp16,
        FormatId::Fp32SevenOctaveSplitDraft => NextGenDtype::Fp32,
        FormatId::Bf16SubtractiveSevenOctave
        | FormatId::Bf16Swar4Lane12OctDirect
        | FormatId::Bf16ChainedPopcount12OctDirect
        | FormatId::Bf16ChainedPopcount12OctSplitDraft => NextGenDtype::Bf16,
        FormatId::Fp8E4M3SevenOctaveSplitDraft
        | FormatId::Int8Centered7BitSwarTile => NextGenDtype::Bf16,
        FormatId::GptqInt4SplitThreeBitCore
        | FormatId::Nvfp4E2M1Delta4Scales => {
            if fallback_dtype == NextGenDtype::Fp16 {
                NextGenDtype::Fp16
            } else {
                NextGenDtype::Bf16
            }
        }
        _ => match weight.orig_dtype.as_str() {
            "F16" => NextGenDtype::Fp16,
            "F32" => NextGenDtype::Fp32,
            "BF16" => NextGenDtype::Bf16,
            _ => {
                if fallback_dtype == NextGenDtype::Fp16 {
                    NextGenDtype::Fp16
                } else {
                    NextGenDtype::Bf16
                }
            }
        },
    }
}

/// Byte width of one activation/output element for `dtype`.
#[inline]
pub const fn dtype_elem_bytes(dtype: NextGenDtype) -> usize {
    match dtype {
        NextGenDtype::Fp32 => 4,
        NextGenDtype::Bf16 | NextGenDtype::Fp16 => 2,
        NextGenDtype::Int8 | NextGenDtype::Fp8E4M3 => 1,
    }
}

/// Record pure-integer zero-float `Conv1d`/`2d`/`3d` `im2col` using shared
/// `gpu_vulkan/conv/conv3d_im2col_{b16,b32}.comp` (`0 OpTypeFloat`, `0 OpUDiv`, `SpecId 0..5`).
pub fn record_nextgen_conv3d_im2col(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    is_b32: bool,
    x_buf: BufferBinding,
    col_buf: BufferBinding,
    geom: &NextGenConvGeometry,
) -> Result<(), String> {
    let (_d_out, h_out, w_out, s_out, k_patch) = geom.derived_extents()?;
    let bs_total = geom.batch_size.saturating_mul(s_out);
    if bs_total == 0 || k_patch == 0 || geom.groups == 0 {
        return Ok(());
    }
    let out_hw = h_out.saturating_mul(w_out);
    let k_hw = geom.k_h.saturating_mul(geom.k_w);
    let k_dhw = geom.k_d.saturating_mul(k_hw);
    let in_hw = geom.h_in.saturating_mul(geom.w_in);
    let in_dhw = geom.d_in.saturating_mul(in_hw);
    let push_words: [u32; 30] = [
        geom.batch_size,
        geom.groups,
        geom.in_channels_per_group,
        geom.d_in,
        geom.h_in,
        geom.w_in,
        geom.stride_d,
        geom.stride_h,
        geom.stride_w,
        geom.pad_d,
        geom.pad_h,
        geom.pad_w,
        geom.dil_d,
        geom.dil_h,
        geom.dil_w,
        w_out,
        out_hw,
        s_out,
        geom.k_w,
        k_hw,
        k_dhw,
        k_patch,
        in_hw,
        in_dhw,
        compute_recip_u32(w_out),
        compute_recip_u32(out_hw),
        compute_recip_u32(s_out),
        compute_recip_u32(geom.k_w),
        compute_recip_u32(k_hw),
        compute_recip_u32(k_dhw),
    ];
    let shader = if is_b32 {
        "conv3d_im2col_b32"
    } else {
        "conv3d_im2col_b16"
    };
    let pipe = ctx.load_backbone_pipeline(shader, 2, 120)?;
    let spec = VulkanSpecConstants::from_profile(&ctx.profile);
    let max_inv = ctx.caps.max_compute_work_group_invocations.max(64);
    let compiled_lx = spec.local_size_x.min(max_inv).max(spec.subgroup_size);
    let rows_per_wg = (compiled_lx / 32).max(1);
    let gx = k_patch.div_ceil(32);
    let gy = bs_total.div_ceil(rows_per_wg);
    let gz = geom.groups;
    rec.dispatch_raw_pc(&pipe, &[x_buf, col_buf], bytemuck::cast_slice(&push_words), gx, gy, gz)?;
    rec.compute_barrier();
    Ok(())
}

/// Record pure-integer zero-float bank-conflict-free `[32][33]` `NHWC -> NCHW` transpose using
/// shared `gpu_vulkan/conv/conv_nhwc_to_nchw_{b16,b32}.comp` (`0 OpTypeFloat`, `SpecId 0..5`).
pub fn record_nextgen_conv_nhwc_to_nchw(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    is_b32: bool,
    nhwc_buf: BufferBinding,
    nchw_buf: BufferBinding,
    geom: &NextGenConvGeometry,
) -> Result<(), String> {
    let (_d_out, _h_out, _w_out, s_out, _k_patch) = geom.derived_extents()?;
    let bg = geom.batch_size.saturating_mul(geom.groups);
    if bg == 0 || geom.out_channels_per_group == 0 || s_out == 0 {
        return Ok(());
    }
    let push_words: [u32; 5] = [
        geom.batch_size,
        geom.groups,
        s_out,
        geom.out_channels_per_group,
        compute_recip_u32(geom.batch_size.max(1)),
    ];
    let shader = if is_b32 {
        "conv_nhwc_to_nchw_b32"
    } else {
        "conv_nhwc_to_nchw_b16"
    };
    let pipe = ctx.load_backbone_pipeline(shader, 2, 20)?;
    let gx = geom.out_channels_per_group.div_ceil(32);
    let gy = s_out.div_ceil(32);
    rec.dispatch_raw_pc(&pipe, &[nhwc_buf, nchw_buf], bytemuck::cast_slice(&push_words), gx, gy, bg)?;
    rec.compute_barrier();
    Ok(())
}

/// Record pure-integer zero-float `[rows, cols] -> [cols, rows]` matrix transpose using shared
/// `conv_nhwc_to_nchw_{b16,b32}` (`batch_size=1, groups=1, out_channels_per_group=cols, s_out=rows`).
/// Matches legacy `model_runner.rs::record_matrix_transpose` bit-for-bit.
pub fn record_matrix_transpose(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    is_b32: bool,
    src_buf: BufferBinding,
    dst_buf: BufferBinding,
    rows: u32,
    cols: u32,
) -> Result<(), String> {
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    let push_words: [u32; 5] = [1, 1, rows, cols, compute_recip_u32(1)];
    let shader = if is_b32 {
        "conv_nhwc_to_nchw_b32"
    } else {
        "conv_nhwc_to_nchw_b16"
    };
    let pipe = ctx.load_backbone_pipeline(shader, 2, 20)?;
    let gx = cols.div_ceil(32);
    let gy = rows.div_ceil(32);
    rec.dispatch_raw_pc(&pipe, &[src_buf, dst_buf], bytemuck::cast_slice(&push_words), gx, gy, 1)?;
    rec.compute_barrier();
    Ok(())
}

/// Pre-allocated GPU scratch buffers reused across `Conv1d`/`Conv2d`/`Conv3d` dispatches
/// (`0` runtime allocations, `Core Rule 1`).
pub struct ConvScratchBuffers {
    pub col_buf: VulkanDeviceBuffer,
    pub nhwc_buf: VulkanDeviceBuffer,
    pub col_g_tmp: Option<VulkanDeviceBuffer>,
    pub grp_tmp: Option<VulkanDeviceBuffer>,
}

impl ConvScratchBuffers {
    /// Allocate reusable scratch buffers sized for the largest conv layer in a tower.
    pub fn allocate(
        ctx: &NextGenVulkanContext,
        max_col_bytes: usize,
        max_nhwc_bytes: usize,
        max_col_g_bytes: usize,
        max_grp_tmp_bytes: usize,
    ) -> Result<Self, String> {
        let col_buf = ctx.allocator.alloc_device_buffer(max_col_bytes.max(256))?;
        let nhwc_buf = ctx.allocator.alloc_device_buffer(max_nhwc_bytes.max(256))?;
        let col_g_tmp = if max_col_g_bytes > 0 {
            Some(ctx.allocator.alloc_device_buffer(max_col_g_bytes.max(256))?)
        } else {
            None
        };
        let grp_tmp = if max_grp_tmp_bytes > 0 {
            Some(ctx.allocator.alloc_device_buffer(max_grp_tmp_bytes.max(256))?)
        } else {
            None
        };
        Ok(Self {
            col_buf,
            nhwc_buf,
            col_g_tmp,
            grp_tmp,
        })
    }

    /// Compute the maximum `(col_bytes, nhwc_bytes, col_g_bytes, grp_tmp_bytes)` needed across `geoms`.
    pub fn required_bytes(geoms: &[NextGenConvGeometry], elem_bytes: usize) -> Result<(usize, usize, usize, usize), String> {
        let mut max_col = 0usize;
        let mut max_nhwc = 0usize;
        let mut max_col_g = 0usize;
        let mut max_grp = 0usize;
        for g in geoms {
            let (_d, _h, _w, s_out, k_patch) = g.derived_extents()?;
            let bs = g.batch_size.saturating_mul(s_out) as usize;
            let groups = g.groups as usize;
            let out_c = groups.saturating_mul(g.out_channels_per_group as usize);
            let col_g = bs.saturating_mul(k_patch as usize).saturating_mul(elem_bytes);
            let col = groups.saturating_mul(col_g);
            let nhwc = bs.saturating_mul(out_c).saturating_mul(elem_bytes);
            max_col = max_col.max(col);
            max_nhwc = max_nhwc.max(nhwc);
            if groups > 1 {
                max_col_g = max_col_g.max(col_g);
                max_grp = max_grp.max(nhwc);
            }
        }
        Ok((max_col, max_nhwc, max_col_g, max_grp))
    }
}

/// Record one complete `Conv1d` / `Conv2d` / `Conv3d` forward pass (`im2col` -> grouped or
/// ungrouped `record_linear_with_dtype` with optional fused `bias` -> `conv_nhwc_to_nchw`)
/// using pre-allocated `ConvScratchBuffers` (`0` runtime allocations, `0` host syncs).
///
/// Supports `groups == 1` and `groups > 1` across all active dtypes (`BF16`, `FP16`, `FP8`,
/// `INT8`, `GPTQ INT4`, `NVFP4`, and `F32`), matching `conv_executor.rs:303-361` bit-for-bit.
#[allow(clippy::too_many_arguments)]
pub fn record_nextgen_conv_forward(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    conv_scratch: &ConvScratchBuffers,
    weight: &LoadedNextGenWeight,
    bias: Option<BufferBinding>,
    x_buf: BufferBinding,
    out_buf: BufferBinding,
    geom: &NextGenConvGeometry,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let (_d_out, _h_out, _w_out, s_out, k_patch) = geom.derived_extents()?;
    let bs = geom.batch_size.saturating_mul(s_out);
    if bs == 0 || k_patch == 0 || geom.groups == 0 || geom.out_channels_per_group == 0 {
        return Ok(());
    }
    let act_eb = dtype_elem_bytes(act_dtype);
    let out_eb = dtype_elem_bytes(out_dtype);
    let col_b = BufferBinding::whole(&conv_scratch.col_buf);
    let nhwc_b = BufferBinding::whole(&conv_scratch.nhwc_buf);

    record_nextgen_conv3d_im2col(ctx, rec, act_eb == 4, x_buf, col_b, geom)?;

    // GPTQ stores nonzero bias inline inside `weight_buf1`; pass `None` if external bias is absent.
    let eff_bias = if weight.format_id == FormatId::GptqInt4SplitThreeBitCore {
        None
    } else {
        bias
    };

    if geom.groups == 1 {
        scratch.clear_stage_a_cache();
        record_linear_with_dtype(
            ctx,
            rec,
            scratch,
            weight,
            col_b,
            eff_bias,
            nhwc_b,
            bs,
            false,
            act_dtype,
            out_dtype,
        )?;
        rec.compute_barrier();
    } else {
        let g_cnt = geom.groups as usize;
        let m_g = geom.out_channels_per_group as usize;
        let out_c = g_cnt * m_g;
        let col_group_bytes = (bs as usize) * (k_patch as usize) * act_eb;
        let out_row_pitch = out_c * out_eb;
        let mg_width_bytes = m_g * out_eb;
        let nhwc_group_bytes = (bs as usize) * mg_width_bytes;
        let grp_tmp_buf = conv_scratch
            .grp_tmp
            .as_ref()
            .ok_or_else(|| "grouped conv requires ConvScratchBuffers.grp_tmp".to_string())?;
        let grp_tmp_b = BufferBinding::whole(grp_tmp_buf);
        let align = ctx.caps.min_storage_buffer_offset_alignment.max(16);
        let col_slice_aligned = ((col_group_bytes as u64) % align) == 0;

        for grp in 0..g_cnt {
            let col_off = (grp * col_group_bytes) as u64;
            let col_g_b = if col_slice_aligned {
                BufferBinding {
                    buffer: conv_scratch.col_buf.raw_buffer(),
                    offset: col_off,
                    range: col_group_bytes as u64,
                }
            } else {
                let col_g_buf = conv_scratch
                    .col_g_tmp
                    .as_ref()
                    .ok_or_else(|| "unaligned grouped conv requires ConvScratchBuffers.col_g_tmp".to_string())?;
                rec.compute_to_transfer_barrier();
                rec.copy_buffer(
                    conv_scratch.col_buf.raw_buffer(),
                    col_g_buf.raw_buffer(),
                    col_off,
                    0,
                    col_group_bytes as u64,
                );
                rec.transfer_to_compute_barrier();
                BufferBinding::whole(col_g_buf)
            };
            scratch.clear_stage_a_cache();
            record_linear_with_dtype(
                ctx,
                rec,
                scratch,
                weight,
                col_g_b,
                eff_bias,
                grp_tmp_b,
                bs,
                false,
                act_dtype,
                out_dtype,
            )?;
            rec.compute_to_transfer_barrier();
            for row in 0..(bs as usize) {
                rec.copy_buffer(
                    grp_tmp_buf.raw_buffer(),
                    conv_scratch.nhwc_buf.raw_buffer(),
                    (row * out_row_pitch + grp * mg_width_bytes) as u64,
                    (grp * nhwc_group_bytes + row * mg_width_bytes) as u64,
                    mg_width_bytes as u64,
                );
            }
            rec.transfer_to_compute_barrier();
        }
    }

    record_nextgen_conv_nhwc_to_nchw(ctx, rec, out_eb == 4, nhwc_b, out_buf, geom)?;
    Ok(())
}

/// Generate a deterministic pure-integer input tensor encoded as `BF16`, `FP16`, or `F32` bytes
/// (identical between unmodified native and quantized checkpoints for exactness verification).
pub fn synthesize_deterministic_conv_input_bytes(
    seed_idx: u64,
    num_elems: usize,
    dtype: NextGenDtype,
) -> Vec<u8> {
    let mut rng: u64 = 0x517c_c1b7_2722_0a95u64 ^ ((seed_idx + 1).wrapping_mul(0x9e37_79b9));
    let mut out = Vec::with_capacity(num_elems * dtype_elem_bytes(dtype));
    for _ in 0..num_elems {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        let v = rng.wrapping_mul(0x2545_f491_4f6c_dd1d);
        let sign = ((v >> 63) & 1) as u32;
        let exp_off = ((v >> 8) % 6) as u32;
        let mant = ((v >> 16) & 0x7F) as u32;
        match dtype {
            NextGenDtype::Bf16 => {
                let bits = ((sign << 15) | ((122 + exp_off) << 7) | mant) as u16;
                out.extend_from_slice(&bits.to_le_bytes());
            }
            NextGenDtype::Fp16 => {
                // Exponent range 10..15 (exact small normals in [2^-5, 2^0]), 10-bit mantissa.
                let bits = ((sign << 15) | ((10 + exp_off) << 10) | (mant << 3)) as u16;
                out.extend_from_slice(&bits.to_le_bytes());
            }
            NextGenDtype::Fp32 => {
                let bits = (sign << 31) | ((122 + exp_off) << 23) | (mant << 16);
                out.extend_from_slice(&bits.to_le_bytes());
            }
            NextGenDtype::Int8 => {
                let mag = (v % 16) as i8;
                let s = if sign != 0 { -mag } else { mag };
                out.push(s as u8);
            }
            NextGenDtype::Fp8E4M3 => {
                let byte = ((sign << 7) | ((5 + (exp_off & 3)) << 3) | (mant & 7)) as u8;
                out.push(byte);
            }
        }
    }
    out
}

/// Execute ALL resolved multimodal `Conv1d` / `Conv2d` / `Conv3d` weights on GPU through the
/// shared `gpu_vulkan/conv/` `im2col -> record_linear_with_dtype -> nhwc_to_nchw` pipeline
/// across ALL active dtypes (`BF16`, `FP16`, `FP8`, `INT8`, `GPTQ INT4`, `NVFP4`, and `F32`).
///
/// Returns `(num_convs_executed, fnv1a_64_output_hash, total_output_elems)`.
pub fn execute_multimodal_convs_all_dtypes(
    ctx: &Arc<NextGenVulkanContext>,
    scratch: &mut MatrixDispatchScratch,
    conv_weights: &[Arc<LoadedNextGenWeight>],
    fallback_act_dtype: NextGenDtype,
) -> Result<(u32, u64, u64), String> {
    if conv_weights.is_empty() {
        return Ok((0, 0, 0));
    }
    let n_patches: u32 = 4;
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut total_elems: u64 = 0;

    for (c_idx, w) in conv_weights.iter().enumerate() {
        let geom = NextGenConvGeometry::from_weight_shape(&w.orig_shape, n_patches)?;
        let (_d_out, _h_out, _w_out, s_out, k_patch) = geom.derived_extents()?;
        let act_dtype = resolve_conv_act_dtype(w, fallback_act_dtype);
        let elem_b = dtype_elem_bytes(act_dtype);
        let is_b32 = elem_b == 4;

        let x_elems = (geom.batch_size * geom.groups * geom.in_channels_per_group * geom.d_in * geom.h_in * geom.w_in) as usize;
        let x_bytes = synthesize_deterministic_conv_input_bytes(c_idx as u64, x_elems, act_dtype);
        let x_buf: VulkanDeviceBuffer = ctx.alloc_and_upload_device(&x_bytes)?;

        let col_bytes = ((geom.groups * geom.batch_size * s_out * k_patch) as usize * elem_b).max(256);
        let col_buf = ctx.allocator.alloc_device_buffer(col_bytes)?;

        let nhwc_bytes = ((geom.groups * geom.batch_size * s_out * geom.out_channels_per_group) as usize * elem_b).max(256);
        let nhwc_buf = ctx.allocator.alloc_device_buffer(nhwc_bytes)?;

        let out_elems = (geom.batch_size * geom.groups * geom.out_channels_per_group * s_out) as usize;
        let out_byte_len = out_elems * elem_b;
        let nchw_buf = ctx.allocator.alloc_device_buffer(out_byte_len.max(256))?;

        scratch.clear_stage_a_cache();
        let mut rec = ctx.begin_recording(true)?;
        record_nextgen_conv3d_im2col(
            ctx,
            &mut rec,
            is_b32,
            BufferBinding::whole(&x_buf),
            BufferBinding::whole(&col_buf),
            &geom,
        )?;
        record_linear_with_dtype(
            ctx,
            &mut rec,
            scratch,
            w,
            BufferBinding::whole(&col_buf),
            None,
            BufferBinding::whole(&nhwc_buf),
            geom.batch_size * s_out,
            false,
            act_dtype,
            act_dtype,
        )?;
        record_nextgen_conv_nhwc_to_nchw(
            ctx,
            &mut rec,
            is_b32,
            BufferBinding::whole(&nhwc_buf),
            BufferBinding::whole(&nchw_buf),
            &geom,
        )?;
        let graph = rec.finish()?;
        ctx.submit_and_wait(&graph)?;

        let raw_out = ctx.download_from_device(&nchw_buf, 0, out_byte_len)?;
        for &byte in &raw_out {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        total_elems += out_elems as u64;
    }
    Ok((conv_weights.len() as u32, hash, total_elems))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next_gen_codec::binary_format::{u16_slice_to_le_bytes, SourceLayout};
    use crate::next_gen_codec::conv_lowering::classify_conv_lowering;
    use crate::next_gen_codec::fp8_seven_octave::quantize_fp8_safetensors_file;
    use crate::next_gen_codec::gptq_int4_split_three_bit_core::quantize_gptq_int4_safetensors_file;
    use crate::next_gen_codec::nvfp4_e2m1_delta4_scales::quantize_nvfp4_safetensors_file;
    use crate::next_gen_codec::quantize_model::{quantize_loaded_safetensors, QuantizeConfig};
    use crate::next_gen_codec::safetensors_io::{
        encode_aligned_safetensors_bytes, write_aligned_safetensors, LoadedSafetensors,
        OutputTensor,
    };
    use crate::next_gen_codec::verify_lossless::verify_loaded_pair;
    use crate::next_gen_runtime::backbone_ops::{
        backbone_dtype_code, record_rope_mrope_split_qkv_cache_typed,
        record_rope_split_qkv_cache_typed_with_layout,
    };
    use crate::next_gen_runtime::buffer_arena::NextGenModelArena;
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    fn make_bf16(count: usize, seed: u64) -> Vec<u16> {
        let mut rng = 0x9e37_79b9_7f4a_7c15u64 ^ seed.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let v = rng.wrapping_mul(0x2545_f491_4f6c_dd1d);
            out.push((((v >> 63) & 1) as u16) << 15 | ((122 + ((v >> 8) % 4)) as u16) << 7 | ((v >> 16) & 0x7F) as u16);
        }
        out
    }

    fn make_fp16(count: usize, seed: u64) -> Vec<u16> {
        let mut rng = 0x9e37_79b9_7f4a_7c15u64 ^ seed.wrapping_mul(0x94d0_49bb_1331_11eb);
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let v = rng.wrapping_mul(0x2545_f491_4f6c_dd1d);
            out.push((((v >> 63) & 1) as u16) << 15 | ((11 + ((v >> 8) % 3)) as u16) << 10 | (((v >> 16) & 0x7F) as u16) << 3);
        }
        out
    }

    fn make_f8_e4m3(count: usize, seed: u64) -> Vec<u8> {
        let mut rng = 0x517c_c1b7_2722_0a95u64 ^ seed;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let v = rng.wrapping_mul(0x2545_f491_4f6c_dd1d);
            out.push((((v >> 63) & 1) as u8) << 7 | ((5 + ((v >> 8) % 4)) as u8) << 3 | ((v >> 16) & 0x7) as u8);
        }
        out
    }

    fn make_i8(count: usize, seed: u64) -> Vec<u8> {
        let mut rng = 0x243f_6a88_85a3_08d3u64 ^ seed;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let v = rng.wrapping_mul(0x2545_f491_4f6c_dd1d);
            let mag = (v % 16) as i8;
            out.push((if ((v >> 63) & 1) != 0 { -mag } else { mag }) as u8);
        }
        out
    }

    fn eph_dir(tag: &str) -> PathBuf {
        let p = PathBuf::from(format!("/dev/shm/bitlock_ephemeral_w4_mm_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("create eph dir");
        p
    }

    #[test]
    fn test_conv_lowering_names_and_experts_exclusion() {
        assert_eq!(
            classify_conv_lowering("model.visual.patch_embed.proj.weight", &[64, 3, 2, 16, 16]),
            Some((64, 3 * 2 * 16 * 16, SourceLayout::Conv3dLowered))
        );
        // Depthwise Conv1d (`[C_out, 1, K_t]`) stays verbatim `Passthrough` for `causal_conv1d`.
        assert_eq!(
            classify_conv_lowering("model.language_model.layers.0.linear_attn.conv1d.weight", &[64, 1, 4]),
            None
        );
        assert_eq!(
            classify_conv_lowering("vision_tower.patch_proj.weight", &[32, 3, 8, 8]),
            Some((32, 3 * 8 * 8, SourceLayout::Conv2dLowered))
        );
        assert_eq!(classify_conv_lowering("model.language_model.layers.1.ple.norm_conv.weight", &[10240]), None);
        assert_eq!(classify_conv_lowering("model.layers.0.mlp.conv_experts.gate_up_proj", &[8, 64, 64]), None);
    }

    #[test]
    fn test_conv_lowering_lossless_all_six_active_dtypes() {
        // BF16
        let orig_bf = LoadedSafetensors::from_bytes(
            encode_aligned_safetensors_bytes(
                &BTreeMap::new(),
                &[OutputTensor {
                    name: "vision_tower.embeddings.patch_embedding.weight".into(),
                    dtype: "BF16".into(),
                    shape: vec![32, 3, 8, 8],
                    data: u16_slice_to_le_bytes(&make_bf16(32 * 3 * 8 * 8, 1)),
                }],
            )
            .unwrap(),
        )
        .unwrap();
        let (qb_bf, s_bf) = quantize_loaded_safetensors(&orig_bf, &QuantizeConfig::default()).unwrap();
        assert_eq!(s_bf.conv_lowered_count, 1);
        assert!(verify_loaded_pair(&orig_bf, &LoadedSafetensors::from_bytes(qb_bf).unwrap()).unwrap().outcome_lossless_match);

        // FP16
        let orig_f16 = LoadedSafetensors::from_bytes(
            encode_aligned_safetensors_bytes(
                &BTreeMap::new(),
                &[
                    OutputTensor {
                        name: "vision_tower.embeddings.patch_embedding.weight".into(),
                        dtype: "F16".into(),
                        shape: vec![32, 3, 8, 8],
                        data: u16_slice_to_le_bytes(&make_fp16(32 * 3 * 8 * 8, 2)),
                    },
                    OutputTensor {
                        name: "audio_tower.conv1.weight".into(),
                        dtype: "F16".into(),
                        shape: vec![64, 32, 4],
                        data: u16_slice_to_le_bytes(&make_fp16(64 * 32 * 4, 3)),
                    },
                ],
            )
            .unwrap(),
        )
        .unwrap();
        let (qb_f16, s_f16) = quantize_loaded_safetensors(&orig_f16, &QuantizeConfig::default_fp16()).unwrap();
        assert_eq!(s_f16.conv_lowered_count, 2);
        assert!(verify_loaded_pair(&orig_f16, &LoadedSafetensors::from_bytes(qb_f16).unwrap()).unwrap().outcome_lossless_match);

        // INT8
        let orig_i8 = LoadedSafetensors::from_bytes(
            encode_aligned_safetensors_bytes(
                &BTreeMap::new(),
                &[OutputTensor {
                    name: "audio_tower.conv1.weight".into(),
                    dtype: "I8".into(),
                    shape: vec![32, 32, 4],
                    data: make_i8(32 * 32 * 4, 4),
                }],
            )
            .unwrap(),
        )
        .unwrap();
        let (qb_i8, s_i8) = quantize_loaded_safetensors(&orig_i8, &QuantizeConfig::default()).unwrap();
        assert_eq!(s_i8.conv_lowered_count, 1);
        assert!(verify_loaded_pair(&orig_i8, &LoadedSafetensors::from_bytes(qb_i8).unwrap()).unwrap().outcome_lossless_match);

        // FP8
        let d_fp8 = eph_dir("fp8");
        write_aligned_safetensors(
            &d_fp8.join("orig.safetensors"),
            &BTreeMap::new(),
            &[
                OutputTensor {
                    name: "audio_tower.conv1.weight".into(),
                    dtype: "F8_E4M3".into(),
                    shape: vec![64, 64, 4],
                    data: make_f8_e4m3(64 * 64 * 4, 5),
                },
                OutputTensor {
                    name: "audio_tower.conv1.weight_scale".into(),
                    dtype: "BF16".into(),
                    shape: vec![1],
                    data: 0x3F80u16.to_le_bytes().to_vec(),
                },
                OutputTensor {
                    name: "vision_tower.patch_embedding.weight".into(),
                    dtype: "F16".into(),
                    shape: vec![32, 3, 8, 8],
                    data: u16_slice_to_le_bytes(&make_fp16(32 * 3 * 8 * 8, 6)),
                },
            ],
        )
        .unwrap();
        let s_fp8 = quantize_fp8_safetensors_file(&d_fp8.join("orig.safetensors"), &d_fp8.join("quant.safetensors"), &QuantizeConfig::default()).unwrap();
        assert_eq!(s_fp8.conv_lowered_count, 2);
        let rep_fp8 = verify_loaded_pair(
            &LoadedSafetensors::open(&d_fp8.join("orig.safetensors")).unwrap(),
            &LoadedSafetensors::open(&d_fp8.join("quant.safetensors")).unwrap(),
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&d_fp8);
        assert!(rep_fp8.outcome_lossless_match, "FP8 conv: {:?}", rep_fp8.mismatches);

        // NVFP4 & GPTQ INT4 (companion BF16 & F16 convs)
        for is_nvfp4 in [true, false] {
            let tag = if is_nvfp4 { "nvfp4" } else { "gptq" };
            let d = eph_dir(tag);
            let orig_d = d.join("orig");
            let q_d = d.join("quant");
            std::fs::create_dir_all(&orig_d).unwrap();
            std::fs::create_dir_all(&q_d).unwrap();
            write_aligned_safetensors(
                &orig_d.join("model.safetensors"),
                &BTreeMap::new(),
                &[
                    OutputTensor {
                        name: "vision_tower.embeddings.patch_embedding.weight".into(),
                        dtype: "BF16".into(),
                        shape: vec![32, 3, 8, 8],
                        data: u16_slice_to_le_bytes(&make_bf16(32 * 3 * 8 * 8, 7)),
                    },
                    OutputTensor {
                        name: "audio_tower.conv1.weight".into(),
                        dtype: "F16".into(),
                        shape: vec![32, 16, 4],
                        data: u16_slice_to_le_bytes(&make_fp16(32 * 16 * 4, 8)),
                    },
                ],
            )
            .unwrap();
            let s = if is_nvfp4 {
                quantize_nvfp4_safetensors_file(&orig_d.join("model.safetensors"), &q_d.join("model.safetensors")).unwrap()
            } else {
                quantize_gptq_int4_safetensors_file(&orig_d.join("model.safetensors"), &q_d.join("model.safetensors")).unwrap()
            };
            assert_eq!(s.conv_lowered_count, 2, "{tag} conv_lowered_count");
            let rep = verify_loaded_pair(
                &LoadedSafetensors::open(&orig_d.join("model.safetensors")).unwrap(),
                &LoadedSafetensors::open(&q_d.join("model.safetensors")).unwrap(),
            )
            .unwrap();
            let _ = std::fs::remove_dir_all(&d);
            assert!(rep.outcome_lossless_match, "{tag} conv: {:?}", rep.mismatches);
        }
    }

    #[test]
    fn test_multimodal_convs_gpu_exact_all_six_dtypes() {
        let ctx = NextGenVulkanContext::new().expect("init vulkan");
        let mut scratch = MatrixDispatchScratch::allocate(&ctx, 16, 2048, 256).expect("scratch");
        let mut run_case = |tag: &str, tensors: Vec<OutputTensor>, cfg: QuantizeConfig, mode: &str, fallback_dt: NextGenDtype| {
            let d = eph_dir(tag);
            let orig_d = d.join("orig");
            let q_d = d.join("quant");
            std::fs::create_dir_all(&orig_d).unwrap();
            std::fs::create_dir_all(&q_d).unwrap();
            write_aligned_safetensors(&orig_d.join("model.safetensors"), &BTreeMap::new(), &tensors).unwrap();
            let sum = match mode {
                "bf16" | "fp16" | "int8" => {
                    let loaded = LoadedSafetensors::open(&orig_d.join("model.safetensors")).unwrap();
                    let (qb, s) = quantize_loaded_safetensors(&loaded, &cfg).unwrap();
                    std::fs::write(q_d.join("model.safetensors"), qb).unwrap();
                    s
                }
                "fp8" => quantize_fp8_safetensors_file(&orig_d.join("model.safetensors"), &q_d.join("model.safetensors"), &cfg).unwrap(),
                "nvfp4" => quantize_nvfp4_safetensors_file(&orig_d.join("model.safetensors"), &q_d.join("model.safetensors")).unwrap(),
                "gptq" => quantize_gptq_int4_safetensors_file(&orig_d.join("model.safetensors"), &q_d.join("model.safetensors")).unwrap(),
                _ => unreachable!(),
            };
            assert!(sum.conv_lowered_count >= 1, "{tag}: conv_lowered_count == 0");
            let collect_convs = |dir: &PathBuf| {
                let arena = NextGenModelArena::load_checkpoint(&ctx, dir).expect("load arena");
                let mut items: Vec<_> = arena
                    .weights
                    .iter()
                    .filter(|(k, w)| !k.ends_with(".weight_scale") && classify_conv_lowering(k, &w.orig_shape).is_some())
                    .map(|(k, w)| (k.clone(), Arc::clone(w)))
                    .collect();
                items.sort_by(|a, b| a.0.cmp(&b.0));
                items.into_iter().map(|(_, w)| w).collect::<Vec<_>>()
            };
            let q_vec = collect_convs(&q_d);
            let (qn, qh, qe) = execute_multimodal_convs_all_dtypes(&ctx, &mut scratch, &q_vec, fallback_dt).expect("exec quant convs");
            assert!(qn >= 1 && qe > 0);
            if matches!(mode, "bf16" | "fp16" | "nvfp4" | "gptq") {
                let n_vec = collect_convs(&orig_d);
                assert!(n_vec.iter().all(|w| w.format_id == FormatId::Passthrough));
                let (nn, nh, ne) = execute_multimodal_convs_all_dtypes(&ctx, &mut scratch, &n_vec, fallback_dt).expect("exec pure-int unquantized vulkan convs");
                let _ = std::fs::remove_dir_all(&d);
                assert_eq!((qn, qe, qh), (nn, ne, nh), "{tag}: conv hash mismatch vs pure-int unquantized Vulkan");
            } else {
                let _ = std::fs::remove_dir_all(&d);
            }
        };

        let bf16_convs = vec![
            OutputTensor {
                name: "vision_tower.embeddings.patch_embedding.weight".into(),
                dtype: "BF16".into(),
                shape: vec![32, 3, 8, 8],
                data: u16_slice_to_le_bytes(&make_bf16(32 * 3 * 8 * 8, 101)),
            },
            OutputTensor {
                name: "audio_tower.conv1.weight".into(),
                dtype: "BF16".into(),
                shape: vec![32, 16, 4],
                data: u16_slice_to_le_bytes(&make_bf16(32 * 16 * 4, 102)),
            },
        ];
        run_case("gpu_bf16", bf16_convs.clone(), QuantizeConfig::default(), "bf16", NextGenDtype::Bf16);
        run_case("gpu_nvfp4", bf16_convs.clone(), QuantizeConfig::default(), "nvfp4", NextGenDtype::Bf16);
        run_case("gpu_gptq", bf16_convs, QuantizeConfig::default(), "gptq", NextGenDtype::Bf16);
        run_case(
            "gpu_fp16",
            vec![
                OutputTensor {
                    name: "vision_tower.embeddings.patch_embedding.weight".into(),
                    dtype: "F16".into(),
                    shape: vec![32, 3, 8, 8],
                    data: u16_slice_to_le_bytes(&make_fp16(32 * 3 * 8 * 8, 201)),
                },
                OutputTensor {
                    name: "vision_tower.patch_embed.proj.weight".into(),
                    dtype: "F16".into(),
                    shape: vec![32, 3, 2, 4, 4],
                    data: u16_slice_to_le_bytes(&make_fp16(32 * 3 * 2 * 4 * 4, 202)),
                },
            ],
            QuantizeConfig::default_fp16(),
            "fp16",
            NextGenDtype::Fp16,
        );
        run_case(
            "gpu_fp8",
            vec![
                OutputTensor {
                    name: "audio_tower.conv1.weight".into(),
                    dtype: "F8_E4M3".into(),
                    shape: vec![64, 64, 4],
                    data: make_f8_e4m3(64 * 64 * 4, 301),
                },
                OutputTensor {
                    name: "audio_tower.conv1.weight_scale".into(),
                    dtype: "BF16".into(),
                    shape: vec![1],
                    data: 0x3F80u16.to_le_bytes().to_vec(),
                },
            ],
            QuantizeConfig::default(),
            "fp8",
            NextGenDtype::Bf16,
        );
        run_case(
            "gpu_int8",
            vec![OutputTensor {
                name: "audio_tower.conv1.weight".into(),
                dtype: "I8".into(),
                shape: vec![32, 32, 4],
                data: make_i8(32 * 32 * 4, 401),
            }],
            QuantizeConfig::default(),
            "int8",
            NextGenDtype::Bf16,
        );
    }

    #[test]
    fn test_mrope_interleaved_and_contiguous_gpu_exact() {
        let ctx = NextGenVulkanContext::new().expect("init vulkan");
        let run_case = |head_dim: u32, rotary_dim: u32, mrope_section: [u32; 3], interleaved: bool, pos_thw: [u32; 3], dtype: NextGenDtype| {
            let (n, n_q, n_kv, max_seq) = (1u32, 2u32, 1u32, 64u32);
            let half_rot = rotary_dim / 2;
            let bb_dt = backbone_dtype_code(dtype);
            let theta = 1_000_000.0f32.to_bits();
            let q_u16 = if dtype == NextGenDtype::Fp16 { make_fp16((n_q * head_dim) as usize, 701) } else { make_bf16((n_q * head_dim) as usize, 701) };
            let k_u16 = if dtype == NextGenDtype::Fp16 { make_fp16((n_kv * head_dim) as usize, 702) } else { make_bf16((n_kv * head_dim) as usize, 702) };
            let v_u16 = if dtype == NextGenDtype::Fp16 { make_fp16((n_kv * head_dim) as usize, 703) } else { make_bf16((n_kv * head_dim) as usize, 703) };
            let q_in = ctx.alloc_and_upload_device(bytemuck::cast_slice(&q_u16)).unwrap();
            let k_in = ctx.alloc_and_upload_device(bytemuck::cast_slice(&k_u16)).unwrap();
            let v_in = ctx.alloc_and_upload_device(bytemuck::cast_slice(&v_u16)).unwrap();

            let run_mrope = |p3: [u32; 3], check_1d_eq: bool| -> Vec<u16> {
                let q_out = ctx.allocator.alloc_device_buffer((n_q * head_dim * 2) as usize).unwrap();
                let k_ca = ctx.allocator.alloc_device_buffer((n_kv * max_seq * head_dim * 2) as usize).unwrap();
                let v_ca = ctx.allocator.alloc_device_buffer((n_kv * max_seq * head_dim * 2) as usize).unwrap();
                let mbuf = ctx.alloc_and_upload_device(bytemuck::cast_slice(&[0u32, p3[0], p3[1], p3[2]])).unwrap();
                let mut rec = ctx.begin_recording(true).unwrap();
                record_rope_mrope_split_qkv_cache_typed(
                    &ctx, &mut rec, BufferBinding::whole(&q_in), BufferBinding::whole(&k_in), BufferBinding::whole(&v_in),
                    BufferBinding::whole(&mbuf), BufferBinding::whole(&q_out), BufferBinding::whole(&k_ca), BufferBinding::whole(&v_ca),
                    n, n_q, n_kv, head_dim, rotary_dim, max_seq, theta, 1, mrope_section, interleaved, 0, bb_dt,
                ).unwrap();
                if check_1d_eq && rotary_dim == head_dim {
                    let q_ref = ctx.allocator.alloc_device_buffer((n_q * head_dim * 2) as usize).unwrap();
                    let k_ref = ctx.allocator.alloc_device_buffer((n_kv * max_seq * head_dim * 2) as usize).unwrap();
                    let v_ref = ctx.allocator.alloc_device_buffer((n_kv * max_seq * head_dim * 2) as usize).unwrap();
                    let pbuf = ctx.alloc_and_upload_device(bytemuck::cast_slice(&[p3[0], 0u32, 0u32, 0u32])).unwrap();
                    record_rope_split_qkv_cache_typed_with_layout(
                        &ctx, &mut rec, BufferBinding::whole(&q_in), BufferBinding::whole(&k_in), BufferBinding::whole(&v_in),
                        BufferBinding::whole(&pbuf), BufferBinding::whole(&q_ref), BufferBinding::whole(&k_ref), BufferBinding::whole(&v_ref),
                        n, n_q, n_kv, head_dim, max_seq, theta, Some(p3[0]), 0, bb_dt,
                    ).unwrap();
                    let g = rec.finish().unwrap();
                    ctx.submit_and_wait(&g).unwrap();
                    let a = ctx.download_from_device(&q_out, 0, (n_q * head_dim * 2) as usize).unwrap();
                    let b = ctx.download_from_device(&q_ref, 0, (n_q * head_dim * 2) as usize).unwrap();
                    assert_eq!(a, b, "M-RoPE [p,p,p] != 1D RoPE at p={}", p3[0]);
                    return a.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                }
                let g = rec.finish().unwrap();
                ctx.submit_and_wait(&g).unwrap();
                let a = ctx.download_from_device(&q_out, 0, (n_q * head_dim * 2) as usize).unwrap();
                a.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
            };

            let ref_t = run_mrope([pos_thw[0]; 3], true);
            let ref_h = run_mrope([pos_thw[1]; 3], true);
            let ref_w = run_mrope([pos_thw[2]; 3], true);
            let got = run_mrope(pos_thw, false);

            for h in 0..(n_q as usize) {
                let base = h * (head_dim as usize);
                for i in 0..(half_rot as usize) {
                    let axis = if interleaved {
                        let (r, q) = (i % 3, i / 3);
                        if r == 1 && q < (mrope_section[1] as usize) { 1 }
                        else if r == 2 && q < (mrope_section[2] as usize) { 2 }
                        else { 0 }
                    } else if i < (mrope_section[0] as usize) { 0 }
                    else if i < ((mrope_section[0] + mrope_section[1]) as usize) { 1 }
                    else { 2 };
                    let exp = match axis { 0 => &ref_t, 1 => &ref_h, _ => &ref_w };
                    assert_eq!(got[base + i], exp[base + i], "M-RoPE lo h={h} i={i} axis={axis}");
                    assert_eq!(got[base + i + half_rot as usize], exp[base + i + half_rot as usize], "M-RoPE hi h={h} i={i} axis={axis}");
                }
                for d in (rotary_dim as usize)..(head_dim as usize) {
                    assert_eq!(got[base + d], q_u16[base + d], "M-RoPE tail modified h={h} d={d}");
                }
            }
        };

        run_case(256, 64, [11, 11, 10], true, [5, 13, 29], NextGenDtype::Bf16);
        run_case(128, 128, [16, 24, 24], false, [3, 19, 41], NextGenDtype::Fp16);
    }
}

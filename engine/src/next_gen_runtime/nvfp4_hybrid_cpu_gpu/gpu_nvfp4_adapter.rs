// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Thin hybrid hot-expert GPU dispatch adapter reusing existing
//! `crate::next_gen_runtime::nvfp4_e2m1_delta4_scales` and its pure-integer Vulkan `1.3+`
//! `SpecId 0..5` shaders (`engine/src/next_gen_runtime/nvfp4_hybrid_cpu_gpu/gpu_nvfp4_adapter.rs`).
//!
//! Zero duplicated NVFP4 encoders, decoders, headers, push-constant structs, or SPIR-V shaders
//! (`Core Rule 2`). All subgroup / CoopMat / workgroup sizing derives dynamically from
//! `NextGenVulkanContext::base_spec` (`Core Rule 16`).
//!
//! Used by: hybrid scheduler / dispatcher and `hybrid_parity_tests.rs`.
//! Calls: `crate::next_gen_runtime::{dispatch_matrix, nvfp4_e2m1_delta4_scales, vulkan_context}`.

use crate::next_gen_runtime::abi::NextGenDtype;
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::{
    ctx_has_coop_mat, ctx_has_int_dot, MatrixDispatchScratch, VerifyStageFilter,
};
use crate::next_gen_runtime::nvfp4_e2m1_delta4_scales::{
    can_use_nvfp4_moe_3d, is_nvfp4_delta4_weight, record_nvfp4_draft_n1_ex, record_nvfp4_moe_3d,
    record_nvfp4_moe_3d_pair, record_nvfp4_siblings, record_nvfp4_verify,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

/// Selected pure-integer Vulkan `1.3+` dispatch tier for a hot `NVFP4` GPU workload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nvfp4GpuDispatchMode {
    /// Mode-A `N = 1` Draft (`Buffer 1` only, `3`-bit Draft).
    DraftN1,
    /// Exact `N = 1` Direct GEMV (`OpSDot` inline raw `BF16` or `Core-1.3` SWAR).
    ExactDirectN1,
    /// `Tier B/C` (`OpSDot` / `SWAR`) direct Verify (`2 <= N <= 16`, or any `N >= 2` without priority `CoopMat`).
    VerifyTierBCDirect,
    /// Compute-bound (`N > 16`) `Tier A` `VK_KHR_cooperative_matrix` Verify.
    VerifyCoopMatPrefill,
    /// `3D [E, M, K]` MoE `Tier B/C` direct `OpSDot` / `SWAR` (`n_assignments <= 4` or no CoopMat).
    Moe3dDirect,
    /// `3D [E, M, K]` MoE `Tier A` `CoopMat` (`n_assignments > 4` and priority `INT8` shape).
    Moe3dCoopMat,
}

/// Dynamic hardware capability snapshot mirroring `VulkanExecProfile` / `SpecId 0..5`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nvfp4GpuCapabilities {
    pub has_coop_mat: bool,
    pub has_int_dot: bool,
    pub subgroup_size: u32,
    pub cm_m: u32,
    pub cm_n: u32,
    pub cm_k: u32,
    pub default_local_size_x: u32,
}

impl Nvfp4GpuCapabilities {
    /// Read live dynamic hardware capabilities from `NextGenVulkanContext` (`Core Rule 16`).
    pub fn from_context(ctx: &NextGenVulkanContext) -> Self {
        Self {
            has_coop_mat: ctx_has_coop_mat(ctx),
            has_int_dot: ctx_has_int_dot(ctx),
            subgroup_size: ctx.base_spec.subgroup_size,
            cm_m: ctx.base_spec.cm_m,
            cm_n: ctx.base_spec.cm_n,
            cm_k: ctx.base_spec.cm_k,
            default_local_size_x: ctx.base_spec.local_size_x,
        }
    }

    /// Return `true` iff `(cm_m, cm_n, cm_k)` matches one of the `5` universal `INT8_PRIORITY`
    /// `Tier A` shapes and `subgroup_size in {16, 32, 64}` (`Core Rule 16`).
    #[inline]
    pub const fn supports_priority_coop_mat(&self) -> bool {
        self.has_coop_mat
            && matches!(self.subgroup_size, 16 | 32 | 64)
            && matches!(
                (self.cm_m, self.cm_n, self.cm_k),
                (16, 16, 32) | (16, 16, 16) | (8, 16, 32) | (8, 8, 32) | (8, 16, 16)
            )
    }

    /// Return `true` iff `subgroup_size` is covered by `Tier B/C` (`SG in {8, 16, 32, 64}`).
    #[inline]
    pub const fn supports_tier_bc_subgroup(&self) -> bool {
        matches!(self.subgroup_size, 8 | 16 | 32 | 64)
    }
}

/// Choose the exact Vulkan `1.3+` dispatch mode dynamically from live hardware capabilities
/// and batch geometry (`Core Rule 16`, mirroring `nvfp4_e2m1_delta4_scales`).
pub const fn select_gpu_dispatch_mode(
    caps: &Nvfp4GpuCapabilities,
    n_tokens: u32,
    is_draft: bool,
    is_moe_3d: bool,
    n_assignments: u32,
) -> Nvfp4GpuDispatchMode {
    if is_moe_3d {
        if n_assignments > 4 && caps.supports_priority_coop_mat() {
            Nvfp4GpuDispatchMode::Moe3dCoopMat
        } else {
            Nvfp4GpuDispatchMode::Moe3dDirect
        }
    } else if is_draft && n_tokens == 1 {
        Nvfp4GpuDispatchMode::DraftN1
    } else if n_tokens <= 1 {
        Nvfp4GpuDispatchMode::ExactDirectN1
    } else if n_tokens > 16 && caps.supports_priority_coop_mat() {
        Nvfp4GpuDispatchMode::VerifyCoopMatPrefill
    } else {
        Nvfp4GpuDispatchMode::VerifyTierBCDirect
    }
}

/// Dispatch a hot dense `NVFP4` matrix/vector projection via the existing pure-integer runtime.
///
/// Note: when `is_draft == false`, the underlying `record_nvfp4_verify` always emits a trailing
/// compute barrier, so passing `emit_barrier == false` with `is_draft == false` returns `Err`
/// rather than silently ignoring the caller's barrier preference.
#[allow(clippy::too_many_arguments)]
pub fn record_hot_dense_nvfp4(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight: &LoadedNextGenWeight,
    input_act: BufferBinding,
    bias: Option<(BufferBinding, u32)>,
    output: BufferBinding,
    n_tokens: u32,
    token_offset: u32,
    out_row_stride_u32: u32,
    out_dtype: NextGenDtype,
    is_draft: bool,
    emit_barrier: bool,
) -> Result<Nvfp4GpuDispatchMode, String> {
    if !is_nvfp4_delta4_weight(weight) {
        return Err(format!(
            "nvfp4_hybrid_cpu_gpu: '{}' is not FormatId::Nvfp4E2M1Delta4Scales",
            weight.logical_name
        ));
    }
    if n_tokens == 0 {
        return Err(format!(
            "nvfp4_hybrid_cpu_gpu: '{}' requires n_tokens >= 1 (got 0)",
            weight.logical_name
        ));
    }
    if !is_draft && !emit_barrier {
        return Err(
            "nvfp4_hybrid_cpu_gpu: verify dispatch via record_nvfp4_verify always emits a trailing barrier"
                .to_string(),
        );
    }
    let caps = Nvfp4GpuCapabilities::from_context(ctx);
    let mode = select_gpu_dispatch_mode(&caps, n_tokens, is_draft, false, 0);
    if is_draft {
        record_nvfp4_draft_n1_ex(
            ctx,
            rec,
            scratch,
            weight,
            input_act,
            bias,
            output,
            n_tokens,
            token_offset,
            out_row_stride_u32,
            out_dtype,
            emit_barrier,
        )?;
    } else {
        record_nvfp4_verify(
            ctx,
            rec,
            scratch,
            weight,
            input_act,
            bias,
            output,
            n_tokens,
            token_offset,
            out_row_stride_u32,
            out_dtype,
            VerifyStageFilter::All,
        )?;
    }
    Ok(mode)
}

/// Dispatch concurrent hot dense `NVFP4` sibling projections (`q/k/v` or `gate/up`)
/// sharing `input_act` with a single trailing barrier.
#[allow(clippy::too_many_arguments)]
pub fn record_hot_dense_siblings_nvfp4(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    siblings: &[(&LoadedNextGenWeight, Option<BufferBinding>, BufferBinding)],
    input_act: BufferBinding,
    n_tokens: u32,
    is_mode_a_draft: bool,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    for &(w, _, _) in siblings {
        if !is_nvfp4_delta4_weight(w) {
            return Err(format!(
                "nvfp4_hybrid_cpu_gpu: sibling '{}' is not FormatId::Nvfp4E2M1Delta4Scales",
                w.logical_name
            ));
        }
    }
    record_nvfp4_siblings(ctx, rec, scratch, siblings, input_act, n_tokens, is_mode_a_draft, out_dtype)
}

/// Dispatch one hot `3D [E, M, K]` `NVFP4` MoE projection onto GPU via existing `moe_dispatch`.
#[allow(clippy::too_many_arguments)]
pub fn record_hot_moe_3d_nvfp4(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    input_bf16: BufferBinding,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    out_bf16: BufferBinding,
    n_input_tokens: u32,
    n_assignments: u32,
    out_dtype: NextGenDtype,
    emit_trailing_barrier: bool,
) -> Result<Nvfp4GpuDispatchMode, String> {
    if !can_use_nvfp4_moe_3d(weight_slab, n_input_tokens, n_assignments) {
        return Err(format!(
            "nvfp4_hybrid_cpu_gpu: '{}' cannot use NVFP4 3D MoE dispatch (tokens={}, assignments={})",
            weight_slab.logical_name, n_input_tokens, n_assignments
        ));
    }
    let caps = Nvfp4GpuCapabilities::from_context(ctx);
    let mode = select_gpu_dispatch_mode(&caps, n_input_tokens, false, true, n_assignments);
    record_nvfp4_moe_3d(
        ctx,
        rec,
        scratch,
        weight_slab,
        input_bf16,
        aux_routing_buf,
        aux_word_offset,
        out_bf16,
        n_input_tokens,
        n_assignments,
        out_dtype,
        emit_trailing_barrier,
    )?;
    Ok(mode)
}

/// Dispatch a paired `(gate, up)` hot `3D [E, M, K]` `NVFP4` MoE slab sharing Stage-A & routing.
#[allow(clippy::too_many_arguments)]
pub fn record_hot_moe_3d_pair_nvfp4(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    gate_slab: &LoadedNextGenWeight,
    up_slab: &LoadedNextGenWeight,
    input_bf16: BufferBinding,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    gate_out_bf16: BufferBinding,
    up_out_bf16: BufferBinding,
    n_input_tokens: u32,
    n_assignments: u32,
    out_dtype: NextGenDtype,
) -> Result<Nvfp4GpuDispatchMode, String> {
    if !can_use_nvfp4_moe_3d(gate_slab, n_input_tokens, n_assignments)
        || !can_use_nvfp4_moe_3d(up_slab, n_input_tokens, n_assignments)
    {
        return Err(format!(
            "nvfp4_hybrid_cpu_gpu: paired MoE slabs ('{}', '{}') ineligible for NVFP4 3D dispatch",
            gate_slab.logical_name, up_slab.logical_name
        ));
    }
    let caps = Nvfp4GpuCapabilities::from_context(ctx);
    let mode = select_gpu_dispatch_mode(&caps, n_input_tokens, false, true, n_assignments);
    record_nvfp4_moe_3d_pair(
        ctx,
        rec,
        scratch,
        gate_slab,
        up_slab,
        input_bf16,
        aux_routing_buf,
        aux_word_offset,
        gate_out_bf16,
        up_out_bf16,
        n_input_tokens,
        n_assignments,
        out_dtype,
    )?;
    Ok(mode)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_dispatch_covers_all_five_priority_coop_shapes_and_tier_bc() {
        let shapes = [(16, 16, 32), (16, 16, 16), (8, 16, 32), (8, 8, 32), (8, 16, 16)];
        for sg in [16u32, 32, 64] {
            for (cm_m, cm_n, cm_k) in shapes {
                let caps = Nvfp4GpuCapabilities {
                    has_coop_mat: true,
                    has_int_dot: true,
                    subgroup_size: sg,
                    cm_m,
                    cm_n,
                    cm_k,
                    default_local_size_x: 128,
                };
                assert!(caps.supports_priority_coop_mat());
                assert!(caps.supports_tier_bc_subgroup());
                assert_eq!(select_gpu_dispatch_mode(&caps, 1, true, false, 0), Nvfp4GpuDispatchMode::DraftN1);
                assert_eq!(select_gpu_dispatch_mode(&caps, 1, false, false, 0), Nvfp4GpuDispatchMode::ExactDirectN1);
                assert_eq!(select_gpu_dispatch_mode(&caps, 8, false, false, 0), Nvfp4GpuDispatchMode::VerifyTierBCDirect);
                assert_eq!(select_gpu_dispatch_mode(&caps, 32, false, false, 0), Nvfp4GpuDispatchMode::VerifyCoopMatPrefill);
                assert_eq!(select_gpu_dispatch_mode(&caps, 4, false, true, 4), Nvfp4GpuDispatchMode::Moe3dDirect);
                assert_eq!(select_gpu_dispatch_mode(&caps, 4, false, true, 5), Nvfp4GpuDispatchMode::Moe3dCoopMat);
            }
        }
        // Tier B/C Core13 / SG=8 fallback: never picks CoopMat.
        let core13 = Nvfp4GpuCapabilities {
            has_coop_mat: false,
            has_int_dot: false,
            subgroup_size: 8,
            cm_m: 0,
            cm_n: 0,
            cm_k: 0,
            default_local_size_x: 128,
        };
        assert!(!core13.supports_priority_coop_mat());
        assert!(core13.supports_tier_bc_subgroup());
        assert_eq!(select_gpu_dispatch_mode(&core13, 64, false, false, 0), Nvfp4GpuDispatchMode::VerifyTierBCDirect);
        assert_eq!(select_gpu_dispatch_mode(&core13, 64, false, true, 32), Nvfp4GpuDispatchMode::Moe3dDirect);
    }
}

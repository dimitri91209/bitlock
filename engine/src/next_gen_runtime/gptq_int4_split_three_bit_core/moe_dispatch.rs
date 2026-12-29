// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Universal `3D [E, M, K]` MoE dispatcher for `FormatId::GptqInt4SplitThreeBitCore = 13`
//! (`engine/src/next_gen_runtime/gptq_int4_split_three_bit_core/moe_dispatch.rs`).
//!
//! - Supports BOTH `BF16` (`14`-oct) and `FP16` (`8`-oct, `olmoe_gptq_int4`) activations.
//! - **`Tier A` (`CoopMat`, `n_assignments > 4`):** `moe_bf16_group_routes_core13` (`cap4`) +
//!   `moe_gptq_int4_gemm_3d_coop` (`SpecId 0..5`, all `5` `INT8_PRIORITY` shapes, `SG in {16,32,64}`).
//! - **`Tier B` (`OpSDot`) & `Tier C` (`Core-1.3` SWAR):** `moe_gemm_3d_gptq_int4_{sdot,swar}`
//!   direct-route over `aux_routing_buf` (`SG in {8,16,32,64}`).
//!
//! Used by: `crate::next_gen_runtime::{dispatch_matrix, buffer_arena}`.
//! Calls: `super::{lookup_gptq_headers, GptqInt4PushConstants}`, `crate::next_gen_runtime::{dispatch_matrix, vulkan_context}`.

use crate::backends::vulkan::loader::VkBuffer;
use crate::next_gen_codec::gptq_int4_split_three_bit_core::{
    GptqMoe3dSubheader, GPTQ_BUF1_FLAG_IS_MOE_3D, GPTQ_BUF1_FLAG_QZEROS_PLUS_ONE,
    GPTQ_BUF1_FLAG_UNIFORM_QZEROS,
};
use crate::next_gen_runtime::abi::{
    FormatId, NextGenDtype, NextGenLayoutKind, NEXTGEN_STORAGE_FLAG_COOP_MAT,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::{
    ctx_has_int_dot, record_moe_group_routes_bf16_cap4, required_moe_route_words,
    MatrixDispatchScratch,
};
use crate::next_gen_runtime::gptq_int4_split_three_bit_core::{
    lookup_gptq_headers, plan_gptq_splitk_slices, select_gptq_draft_lx_for_cus,
    select_gptq_verify_lx_for_cus, GptqInt4PushConstants, GPTQ_DRAFT_ACT_BLK_STRIDE_U32,
    GPTQ_PC_FLAG_HAS_NONZERO_BIAS, GPTQ_PC_FLAG_IS_DRAFT_MODE, GPTQ_PC_FLAG_IS_MOE_3D,
    GPTQ_PC_FLAG_IS_SPLIT_K_PASS1, GPTQ_PC_FLAG_QZEROS_PLUS_ONE, GPTQ_PC_FLAG_UNIFORM_QZEROS,
    GPTQ_VERIFY_ACT_BLK_STRIDE_U32,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

static GPTQ_MOE_SUBHEADER_REGISTRY: OnceLock<RwLock<HashMap<u64, GptqMoe3dSubheader>>> =
    OnceLock::new();

/// Register a parsed `GptqMoe3dSubheader` keyed by `weight_buf1`'s `VkBuffer` handle.
pub fn register_gptq_moe_subheader(buf1_handle: VkBuffer, subhdr: GptqMoe3dSubheader) {
    let map = GPTQ_MOE_SUBHEADER_REGISTRY.get_or_init(|| RwLock::new(HashMap::new()));
    if let Ok(mut guard) = map.write() {
        guard.insert(buf1_handle as u64, subhdr);
    }
}

/// Look up the registered `GptqMoe3dSubheader` for a `3D` GPTQ INT4 MoE slab.
pub fn lookup_gptq_moe_subheader(weight: &LoadedNextGenWeight) -> Result<GptqMoe3dSubheader, String> {
    let map = GPTQ_MOE_SUBHEADER_REGISTRY.get_or_init(|| RwLock::new(HashMap::new()));
    let guard = map
        .read()
        .map_err(|_| "GPTQ MoE subheader registry poisoned".to_string())?;
    guard
        .get(&(weight.weight_buf1.raw_buffer() as u64))
        .copied()
        .ok_or_else(|| format!("missing GptqMoe3dSubheader for {}", weight.logical_name))
}

/// True when `weight_slab` is a `FormatId::GptqInt4SplitThreeBitCore` `3D [E, M, K]` MoE slab.
#[inline]
pub fn can_use_gptq_int4_moe_3d(
    weight_slab: &LoadedNextGenWeight,
    n_input_tokens: u32,
    n_assignments: u32,
) -> bool {
    if weight_slab.format_id != FormatId::GptqInt4SplitThreeBitCore
        || n_input_tokens == 0
        || n_assignments == 0
    {
        return false;
    }
    lookup_gptq_headers(weight_slab)
        .map(|(h1, _)| (h1.flags & GPTQ_BUF1_FLAG_IS_MOE_3D) != 0)
        .unwrap_or(false)
}

pub(super) fn build_gptq_moe_pc(
    weight: &LoadedNextGenWeight,
    num_tokens_or_assign: u32,
    num_experts_or_groups: u32,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
    in_row_stride_u32: u32,
    out_row_stride_u32: u32,
    aux_word_offset: u32,
) -> Result<GptqInt4PushConstants, String> {
    let (h1, h2) = lookup_gptq_headers(weight)?;
    let subhdr = lookup_gptq_moe_subheader(weight)?;
    let mut flags =
        (out_dtype.as_u32() & 0xF) | ((act_dtype.as_u32() & 0xF) << 4) | GPTQ_PC_FLAG_IS_MOE_3D;
    if (h1.flags & GPTQ_BUF1_FLAG_UNIFORM_QZEROS) != 0 {
        flags |= GPTQ_PC_FLAG_UNIFORM_QZEROS;
    }
    if (h1.flags & GPTQ_BUF1_FLAG_QZEROS_PLUS_ONE) != 0 {
        flags |= GPTQ_PC_FLAG_QZEROS_PLUS_ONE;
    }
    Ok(GptqInt4PushConstants {
        num_rows: h1.num_rows,
        num_tokens: num_tokens_or_assign,
        num_cols: h1.num_cols,
        num_blk64: h1.num_blk64,
        flags,
        group_size: h1.group_size,
        num_groups: h1.num_groups,
        num_m_tiles: h1.num_m_tiles,
        uniform_zero_point: h1.effective_uniform_zero_point(),
        core3_tiles_word_off: h1.core3_tiles_word_off,
        scales_fp16_word_off: h1.scales_fp16_word_off,
        qzeros_word_off: h1.qzeros_word_off,
        col_perm_word_off: 0,
        bias_fp16_word_off: 0,
        tile_esc_dir_word_off: h2.tile_esc_dir_word_off,
        esc_stream_word_off: h2.esc_stream_word_off,
        split_k_slices: 1,
        split_k_tiles_per_slice: h1.num_blk64,
        in_row_stride_u32,
        out_row_stride_u32,
        token_offset: 0,
        act_block_stride_u32: GPTQ_VERIFY_ACT_BLK_STRIDE_U32,
        num_experts_or_groups,
        tiles_per_expert: subhdr.tiles_per_expert,
        scales_per_expert_u32: subhdr.scales_per_expert_u32,
        qzeros_per_expert_u32: subhdr.qzeros_per_expert_u32,
        esc_dir_per_expert_u32: subhdr.tiles_per_expert,
        aux_word_offset,
    })
}

fn dispatch_gptq_moe_stage_a(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    input_act: BufferBinding,
    n_input_tokens: u32,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let (h1, _) = lookup_gptq_headers(weight_slab)?;
    let in_stride = match act_dtype {
        NextGenDtype::Fp32 => h1.num_cols,
        _ => h1.num_cols.div_ceil(2),
    };
    let pc = build_gptq_moe_pc(
        weight_slab,
        n_input_tokens,
        1,
        act_dtype,
        out_dtype,
        in_stride,
        h1.num_rows.div_ceil(2),
        0,
    )?;
    let pipe = ctx.load_pipeline(
        "stage_a_gptq_int4_activation_preslice_bf16_verify_core13",
        NextGenLayoutKind::LayoutA,
        Some(64),
    )?;
    rec.dispatch_raw_pc(
        &pipe,
        &[
            input_act,
            BufferBinding::whole(&weight_slab.weight_buf1),
            BufferBinding::whole(&scratch.sliced_act_buf),
            ctx.dummy_binding(),
        ],
        bytemuck::bytes_of(&pc),
        h1.num_blk64,
        n_input_tokens,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Deferred cold-Kulisch indirect dispatch descriptor for a `3D` MoE `GPTQ INT4` slab.
struct PendingGptqMoeCold {
    weight_buf1: BufferBinding,
    weight_buf2: BufferBinding,
    out_buf: BufferBinding,
    aux_routing_buf: BufferBinding,
    cold_pc: GptqInt4PushConstants,
    lease: crate::next_gen_runtime::dispatch_matrix::KulischLaneLease,
}

/// Deferred Split-K Pass-2 epilogue + cold-Kulisch descriptor for a `3D` MoE `GPTQ INT4` slab.
struct PendingGptqMoeSplitk {
    partials_binding: BufferBinding,
    out_buf: BufferBinding,
    ep_pc: GptqInt4PushConstants,
    cold: PendingGptqMoeCold,
}

enum GptqMoeProducerResult {
    Direct(PendingGptqMoeCold),
    SplitK(PendingGptqMoeSplitk),
}

fn record_gptq_moe_splitk_epilogue(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    ep: &PendingGptqMoeSplitk,
) -> Result<(), String> {
    assert_eq!(
        ep.ep_pc.flags & GPTQ_PC_FLAG_HAS_NONZERO_BIAS,
        0,
        "3D MoE Split-K epilogue does not support per-expert bias"
    );
    let ep_lx = 128u32
        .min(ctx.caps.max_compute_work_group_invocations)
        .max(ctx.base_spec.subgroup_size);
    let ep_pipe = ctx.load_pipeline(
        "epilogue_gptq_int4_splitk_rne_core13",
        NextGenLayoutKind::LayoutA,
        Some(ep_lx),
    )?;
    rec.dispatch_raw_pc(
        &ep_pipe,
        &[
            ep.partials_binding,
            ctx.dummy_binding(),
            ep.out_buf,
            ep.cold.lease.producer_binding,
        ],
        bytemuck::bytes_of(&ep.ep_pc),
        ep.ep_pc.num_rows.div_ceil(ep_lx),
        ep.ep_pc.num_tokens,
        1,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_gptq_moe_gemm_producer(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    out_buf: BufferBinding,
    n_input_tokens: u32,
    n_assignments: u32,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
    pre_grouped_max_groups: Option<u32>,
    lane_index: usize,
    split_k_slices: u32,
    partials_binding: Option<BufferBinding>,
) -> Result<GptqMoeProducerResult, String> {
    let (h1, _) = lookup_gptq_headers(weight_slab)?;
    let subhdr = lookup_gptq_moe_subheader(weight_slab)?;
    if subhdr.num_experts == 0 {
        return Err(format!(
            "GPTQ 3D MoE '{}' requires num_experts >= 1 (got 0)",
            weight_slab.logical_name
        ));
    }
    let w2_binding = weight_slab
        .weight_buf2
        .as_deref()
        .map(BufferBinding::whole)
        .unwrap_or_else(|| ctx.dummy_binding());
    let in_stride = match act_dtype {
        NextGenDtype::Fp32 => h1.num_cols,
        _ => h1.num_cols.div_ceil(2),
    };
    let out_stride = match out_dtype {
        NextGenDtype::Fp32 => h1.num_rows,
        _ => h1.num_rows.div_ceil(2),
    };
    let has_coop = (ctx.base_spec.storage_flags & NEXTGEN_STORAGE_FLAG_COOP_MAT) != 0
        && matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64);

    let routes_fit_coop = pre_grouped_max_groups.is_some()
        || required_moe_route_words(subhdr.num_experts, n_assignments, 2).saturating_mul(4)
            <= scratch.moe_grouped_routes_buf.byte_len;
    let lease = scratch.lease_kulisch_lane(lane_index);
    let slot_flag = lease.slot_flag(
        crate::next_gen_runtime::gptq_int4_split_three_bit_core::GPTQ_PC_FLAG_KULISCH_SLOT_1,
    );
    let weight_buf1 = BufferBinding::whole(&weight_slab.weight_buf1);
    let mut cold_pc = build_gptq_moe_pc(
        weight_slab,
        n_assignments,
        subhdr.num_experts,
        act_dtype,
        out_dtype,
        in_stride,
        out_stride,
        aux_word_offset,
    )?;
    cold_pc.flags |= slot_flag;
    let cold = PendingGptqMoeCold {
        weight_buf1,
        weight_buf2: w2_binding,
        out_buf,
        aux_routing_buf,
        cold_pc,
        lease,
    };

    if n_input_tokens >= 2 && n_assignments > 4 && has_coop && routes_fit_coop {
        let max_groups = match pre_grouped_max_groups {
            Some(mg) => mg,
            None => record_moe_group_routes_bf16_cap4(
                ctx,
                rec,
                scratch,
                aux_routing_buf,
                aux_word_offset,
                subhdr.num_experts,
                n_assignments,
            )?,
        };
        let lx = 128u32
            .min(ctx.caps.max_compute_work_group_invocations)
            .max(ctx.base_spec.subgroup_size);
        let active_sg = (lx / ctx.base_spec.subgroup_size).min(2).max(1);
        let gx = h1.num_m_tiles.div_ceil(active_sg);
        if split_k_slices > 1 {
            if let Some(partials_bind) = partials_binding {
                let tiles_per_slice = h1.num_blk64.div_ceil(split_k_slices);
                let mut pass1_pc = build_gptq_moe_pc(
                    weight_slab,
                    n_assignments,
                    max_groups,
                    act_dtype,
                    out_dtype,
                    in_stride,
                    out_stride,
                    0,
                )?;
                pass1_pc.flags |= GPTQ_PC_FLAG_IS_SPLIT_K_PASS1;
                pass1_pc.split_k_slices = split_k_slices;
                pass1_pc.split_k_tiles_per_slice = tiles_per_slice;
                let pipe = ctx.load_pipeline(
                    "moe_gptq_int4_gemm_3d_splitk_coop",
                    NextGenLayoutKind::LayoutB,
                    Some(lx),
                )?;
                rec.dispatch_raw_pc(
                    &pipe,
                    &[
                        weight_buf1,
                        w2_binding,
                        BufferBinding::whole(&scratch.sliced_act_buf),
                        ctx.dummy_binding(),
                        partials_bind,
                        BufferBinding::whole(&scratch.moe_grouped_routes_buf),
                    ],
                    bytemuck::bytes_of(&pass1_pc),
                    gx,
                    split_k_slices,
                    max_groups,
                )?;
                let mut ep_pc = build_gptq_moe_pc(
                    weight_slab,
                    n_assignments,
                    max_groups,
                    act_dtype,
                    out_dtype,
                    in_stride,
                    out_stride,
                    0,
                )?;
                ep_pc.flags |= slot_flag;
                ep_pc.split_k_slices = split_k_slices;
                ep_pc.split_k_tiles_per_slice = tiles_per_slice;
                assert_eq!(
                    ep_pc.flags & GPTQ_PC_FLAG_HAS_NONZERO_BIAS,
                    0,
                    "3D MoE Split-K epilogue does not support per-expert bias"
                );
                return Ok(GptqMoeProducerResult::SplitK(PendingGptqMoeSplitk {
                    partials_binding: partials_bind,
                    out_buf,
                    ep_pc,
                    cold,
                }));
            }
        }
        // Explicit non-Split-K fallback: always dispatch full `moe_gptq_int4_gemm_3d_coop` when slices == 1.
        let mut pc = build_gptq_moe_pc(
            weight_slab,
            n_assignments,
            max_groups,
            act_dtype,
            out_dtype,
            in_stride,
            out_stride,
            0,
        )?;
        pc.flags |= slot_flag;
        let pipe = ctx.load_pipeline(
            "moe_gptq_int4_gemm_3d_coop",
            NextGenLayoutKind::LayoutB,
            Some(lx),
        )?;
        rec.dispatch_raw_pc(
            &pipe,
            &[
                weight_buf1,
                w2_binding,
                BufferBinding::whole(&scratch.sliced_act_buf),
                lease.producer_binding,
                out_buf,
                BufferBinding::whole(&scratch.moe_grouped_routes_buf),
            ],
            bytemuck::bytes_of(&pc),
            gx,
            1,
            max_groups,
        )?;
    } else {
        let shader = if (n_input_tokens == 1 || n_assignments == 1) && ctx_has_int_dot(ctx) {
            "moe_gptq_int4_gemv_3d_exact_n1_sdot"
        } else if ctx_has_int_dot(ctx) {
            "moe_gptq_int4_gemm_3d_sdot"
        } else {
            "moe_gptq_int4_gemm_3d_core13"
        };
        let target_lx = select_gptq_verify_lx_for_cus(
            ctx.estimated_compute_units().max(1),
            h1.num_m_tiles.saturating_mul(n_assignments),
        );
        let lx = target_lx
            .min(ctx.caps.max_compute_work_group_invocations)
            .max(ctx.base_spec.subgroup_size);
        let mut pc = build_gptq_moe_pc(
            weight_slab,
            n_assignments,
            subhdr.num_experts,
            act_dtype,
            out_dtype,
            in_stride,
            out_stride,
            aux_word_offset,
        )?;
        pc.flags |= slot_flag;
        let pipe = ctx.load_pipeline(shader, NextGenLayoutKind::LayoutB, Some(lx))?;
        rec.dispatch_raw_pc(
            &pipe,
            &[
                weight_buf1,
                w2_binding,
                BufferBinding::whole(&scratch.sliced_act_buf),
                lease.producer_binding,
                out_buf,
                aux_routing_buf,
            ],
            bytemuck::bytes_of(&pc),
            h1.num_m_tiles,
            1,
            n_assignments,
        )?;
    }
    Ok(GptqMoeProducerResult::Direct(cold))
}

fn dispatch_gptq_moe_cold_indirect(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &MatrixDispatchScratch,
    pending: &PendingGptqMoeCold,
) -> Result<(), String> {
    let cold_wg = 64u32
        .min(ctx.caps.max_compute_work_group_invocations)
        .max(ctx.base_spec.subgroup_size);
    let cold_pipe = ctx.load_pipeline(
        "epilogue_gptq_int4_kulisch_cold_moe_split_three_bit_core_core13",
        NextGenLayoutKind::LayoutB,
        Some(cold_wg),
    )?;
    rec.dispatch_indirect_raw_pc(
        &cold_pipe,
        &[
            pending.weight_buf1,
            pending.weight_buf2,
            BufferBinding::whole(&scratch.sliced_act_buf),
            pending.out_buf,
            pending.aux_routing_buf,
            pending.lease.worklist_binding,
        ],
        bytemuck::bytes_of(&pending.cold_pc),
        pending.lease.indirect_buffer,
        pending.lease.indirect_offset,
    )
}

/// Record one standalone `3D [E, M, K]` `GPTQ INT4` MoE projection.
#[allow(clippy::too_many_arguments)]
pub fn record_gptq_int4_moe_3d(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    input_act: BufferBinding,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    out_buf: BufferBinding,
    n_input_tokens: u32,
    n_assignments: u32,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
    emit_trailing_barrier: bool,
) -> Result<(), String> {
    dispatch_gptq_moe_stage_a(
        ctx,
        rec,
        scratch,
        weight_slab,
        input_act,
        n_input_tokens,
        act_dtype,
        out_dtype,
    )?;
    let has_coop = (ctx.base_spec.storage_flags & NEXTGEN_STORAGE_FLAG_COOP_MAT) != 0
        && matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64);
    let (pre_grouped, split_k_slices, partials_bind) =
        if n_input_tokens >= 2 && n_assignments > 4 && has_coop {
            let (h1, _) = lookup_gptq_headers(weight_slab)?;
            let subhdr = lookup_gptq_moe_subheader(weight_slab)?;
            let req_bytes =
                required_moe_route_words(subhdr.num_experts, n_assignments, 2).saturating_mul(4);
            if req_bytes <= scratch.moe_grouped_routes_buf.byte_len {
                let max_groups = record_moe_group_routes_bf16_cap4(
                    ctx,
                    rec,
                    scratch,
                    aux_routing_buf,
                    aux_word_offset,
                    subhdr.num_experts,
                    n_assignments,
                )?;
                let lx = 128u32
                    .min(ctx.caps.max_compute_work_group_invocations)
                    .max(ctx.base_spec.subgroup_size);
                let active_sg = (lx / ctx.base_spec.subgroup_size).min(2).max(1);
                let gx = h1.num_m_tiles.div_ceil(active_sg);
                let per_slice_bytes = (n_assignments as usize)
                    .saturating_mul(h1.num_rows as usize)
                    .saturating_mul(16);
                let partials_cap = scratch.splitk_partials_buf.byte_len;
                let slices = plan_gptq_splitk_slices(
                    ctx.estimated_compute_units().max(1),
                    gx,
                    max_groups,
                    h1.num_blk64,
                    per_slice_bytes,
                    partials_cap,
                );
                let total_bytes = per_slice_bytes.saturating_mul(slices as usize);
                if slices > 1 && total_bytes > 0 && total_bytes <= partials_cap {
                    (
                        Some(max_groups),
                        slices,
                        Some(BufferBinding::slice(
                            &scratch.splitk_partials_buf,
                            0,
                            total_bytes as u64,
                        )),
                    )
                } else {
                    (Some(max_groups), 1, None)
                }
            } else {
                (None, 1, None)
            }
        } else {
            (None, 1, None)
        };
    match dispatch_gptq_moe_gemm_producer(
        ctx,
        rec,
        scratch,
        weight_slab,
        aux_routing_buf,
        aux_word_offset,
        out_buf,
        n_input_tokens,
        n_assignments,
        act_dtype,
        out_dtype,
        pre_grouped,
        0,
        split_k_slices,
        partials_bind,
    )? {
        GptqMoeProducerResult::Direct(pending) => {
            crate::next_gen_runtime::dispatch_matrix::record_batched_kulisch_indirects(
                rec,
                &[pending],
                emit_trailing_barrier,
                |rec, item| dispatch_gptq_moe_cold_indirect(ctx, rec, scratch, item),
            )
        }
        GptqMoeProducerResult::SplitK(ep) => {
            rec.compute_barrier();
            record_gptq_moe_splitk_epilogue(ctx, rec, &ep)?;
            crate::next_gen_runtime::dispatch_matrix::record_batched_kulisch_indirects(
                rec,
                &[ep.cold],
                emit_trailing_barrier,
                |rec, item| dispatch_gptq_moe_cold_indirect(ctx, rec, scratch, item),
            )
        }
    }
}

/// Record `{gate_slab, up_slab}` `3D [E, M, K]` `GPTQ INT4` MoE siblings sharing a single Stage A
/// and a single `moe_bf16_group_routes_core13` (`cap4`) dispatch when using `Tier A` `CoopMat`.
#[allow(clippy::too_many_arguments)]
pub fn record_gptq_int4_moe_3d_pair(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    gate_slab: &LoadedNextGenWeight,
    up_slab: &LoadedNextGenWeight,
    input_act: BufferBinding,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    gate_out: BufferBinding,
    up_out: BufferBinding,
    n_input_tokens: u32,
    n_assignments: u32,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    dispatch_gptq_moe_stage_a(
        ctx,
        rec,
        scratch,
        gate_slab,
        input_act,
        n_input_tokens,
        act_dtype,
        out_dtype,
    )?;
    let has_coop = (ctx.base_spec.storage_flags & NEXTGEN_STORAGE_FLAG_COOP_MAT) != 0
        && matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64);
    let pre_grouped = if n_input_tokens >= 2 && n_assignments > 4 && has_coop {
        let subhdr = lookup_gptq_moe_subheader(gate_slab)?;
        let req_bytes =
            required_moe_route_words(subhdr.num_experts, n_assignments, 2).saturating_mul(4);
        if req_bytes <= scratch.moe_grouped_routes_buf.byte_len {
            Some(record_moe_group_routes_bf16_cap4(
                ctx,
                rec,
                scratch,
                aux_routing_buf,
                aux_word_offset,
                subhdr.num_experts,
                n_assignments,
            )?)
        } else {
            None
        }
    } else {
        None
    };

    let (gate_slices, gate_partials, up_slices, up_partials) = if let Some(max_groups) = pre_grouped {
        let (h1_g, _) = lookup_gptq_headers(gate_slab)?;
        let (h1_u, _) = lookup_gptq_headers(up_slab)?;
        let lx = 128u32
            .min(ctx.caps.max_compute_work_group_invocations)
            .max(ctx.base_spec.subgroup_size);
        let active_sg = (lx / ctx.base_spec.subgroup_size).min(2).max(1);
        let sum_gx = h1_g
            .num_m_tiles
            .div_ceil(active_sg)
            .saturating_add(h1_u.num_m_tiles.div_ceil(active_sg));
        let group_per_slice = (n_assignments as usize)
            .saturating_mul((h1_g.num_rows as usize).saturating_add(h1_u.num_rows as usize))
            .saturating_mul(16);
        let partials_cap = scratch.splitk_partials_buf.byte_len;
        let slice_align = (ctx.caps.min_storage_buffer_offset_alignment as usize).max(256);
        let group_slices = plan_gptq_splitk_slices(
            ctx.estimated_compute_units().max(1),
            sum_gx,
            max_groups,
            h1_g.num_blk64.min(h1_u.num_blk64),
            group_per_slice,
            partials_cap,
        );
        if group_slices > 1 {
            let g_raw = (n_assignments as usize)
                .saturating_mul(h1_g.num_rows as usize)
                .saturating_mul(16)
                .saturating_mul(group_slices as usize);
            let g_aligned = g_raw.div_ceil(slice_align).saturating_mul(slice_align);
            let u_raw = (n_assignments as usize)
                .saturating_mul(h1_u.num_rows as usize)
                .saturating_mul(16)
                .saturating_mul(group_slices as usize);
            if g_raw > 0 && u_raw > 0 && g_aligned.saturating_add(u_raw) <= partials_cap {
                (
                    group_slices,
                    Some(BufferBinding::slice(
                        &scratch.splitk_partials_buf,
                        0,
                        g_raw as u64,
                    )),
                    group_slices,
                    Some(BufferBinding::slice(
                        &scratch.splitk_partials_buf,
                        g_aligned as u64,
                        u_raw as u64,
                    )),
                )
            } else {
                (1, None, 1, None)
            }
        } else {
            (1, None, 1, None)
        }
    } else {
        (1, None, 1, None)
    };

    let gate_res = dispatch_gptq_moe_gemm_producer(
        ctx,
        rec,
        scratch,
        gate_slab,
        aux_routing_buf,
        aux_word_offset,
        gate_out,
        n_input_tokens,
        n_assignments,
        act_dtype,
        out_dtype,
        pre_grouped,
        0,
        gate_slices,
        gate_partials,
    )?;
    let up_res = dispatch_gptq_moe_gemm_producer(
        ctx,
        rec,
        scratch,
        up_slab,
        aux_routing_buf,
        aux_word_offset,
        up_out,
        n_input_tokens,
        n_assignments,
        act_dtype,
        out_dtype,
        pre_grouped,
        1,
        up_slices,
        up_partials,
    )?;

    let mut pending_splitk = Vec::with_capacity(2);
    let mut all_cold = Vec::with_capacity(2);
    for res in [gate_res, up_res] {
        match res {
            GptqMoeProducerResult::Direct(cold) => all_cold.push(cold),
            GptqMoeProducerResult::SplitK(ep) => pending_splitk.push(ep),
        }
    }
    if !pending_splitk.is_empty() {
        rec.compute_barrier();
        for ep in pending_splitk {
            record_gptq_moe_splitk_epilogue(ctx, rec, &ep)?;
            all_cold.push(ep.cold);
        }
    }
    crate::next_gen_runtime::dispatch_matrix::record_batched_kulisch_indirects(
        rec,
        &all_cold,
        true,
        |rec, item| dispatch_gptq_moe_cold_indirect(ctx, rec, scratch, item),
    )
}

/// Record one `3D [E, M, K]` `GPTQ INT4` MoE Draft projection (`Buffer 1` ONLY, `3.125 bpw`).
/// Falls back cleanly to exact `Tier C` SWAR (`moe_gptq_int4_gemm_3d_core13`) when the device
/// lacks integer dot-product support (`Core Rule 16`).
#[allow(clippy::too_many_arguments)]
pub fn record_gptq_int4_moe_3d_draft(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    input_act: BufferBinding,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    out_buf: BufferBinding,
    n_input_tokens: u32,
    n_assignments: u32,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
    emit_trailing_barrier: bool,
) -> Result<(), String> {
    if !ctx_has_int_dot(ctx) {
        return record_gptq_int4_moe_3d(
            ctx,
            rec,
            scratch,
            weight_slab,
            input_act,
            aux_routing_buf,
            aux_word_offset,
            out_buf,
            n_input_tokens,
            n_assignments,
            act_dtype,
            out_dtype,
            emit_trailing_barrier,
        );
    }
    let (h1, _) = lookup_gptq_headers(weight_slab)?;
    let subhdr = lookup_gptq_moe_subheader(weight_slab)?;
    if subhdr.num_experts == 0 {
        return Err(format!(
            "GPTQ 3D MoE draft '{}' requires num_experts >= 1 (got 0)",
            weight_slab.logical_name
        ));
    }
    let in_stride = match act_dtype {
        NextGenDtype::Fp32 => h1.num_cols,
        _ => h1.num_cols.div_ceil(2),
    };
    let out_stride = match out_dtype {
        NextGenDtype::Fp32 => h1.num_rows,
        _ => h1.num_rows.div_ceil(2),
    };
    let mut stage_a_pc = build_gptq_moe_pc(
        weight_slab,
        n_input_tokens,
        1,
        act_dtype,
        out_dtype,
        in_stride,
        out_stride,
        0,
    )?;
    stage_a_pc.flags |= GPTQ_PC_FLAG_IS_DRAFT_MODE;
    stage_a_pc.act_block_stride_u32 = GPTQ_DRAFT_ACT_BLK_STRIDE_U32;
    let stage_a_pipe = ctx.load_pipeline(
        "stage_a_gptq_int4_activation_preslice_bf16_draft_core13",
        NextGenLayoutKind::LayoutA,
        Some(64),
    )?;
    rec.dispatch_raw_pc(
        &stage_a_pipe,
        &[
            input_act,
            BufferBinding::whole(&weight_slab.weight_buf1),
            BufferBinding::whole(&scratch.sliced_act_buf),
            ctx.dummy_binding(),
        ],
        bytemuck::bytes_of(&stage_a_pc),
        h1.num_blk64,
        n_input_tokens,
        1,
    )?;
    rec.compute_barrier();

    let mut gemv_pc = build_gptq_moe_pc(
        weight_slab,
        n_assignments,
        subhdr.num_experts,
        act_dtype,
        out_dtype,
        in_stride,
        out_stride,
        aux_word_offset,
    )?;
    gemv_pc.flags |= GPTQ_PC_FLAG_IS_DRAFT_MODE;
    gemv_pc.act_block_stride_u32 = GPTQ_DRAFT_ACT_BLK_STRIDE_U32;
    let target_lx = select_gptq_draft_lx_for_cus(
        ctx.estimated_compute_units().max(1),
        h1.num_m_tiles.saturating_mul(n_assignments),
    );
    let lx = target_lx
        .min(ctx.caps.max_compute_work_group_invocations)
        .max(ctx.base_spec.subgroup_size);
    let pipe = ctx.load_pipeline(
        "moe_gptq_int4_gemv_3d_draft_n1_sdot",
        NextGenLayoutKind::LayoutB,
        Some(lx),
    )?;
    rec.dispatch_raw_pc(
        &pipe,
        &[
            BufferBinding::whole(&weight_slab.weight_buf1),
            ctx.dummy_binding(),
            BufferBinding::whole(&scratch.sliced_act_buf),
            ctx.dummy_binding(),
            out_buf,
            aux_routing_buf,
        ],
        bytemuck::bytes_of(&gemv_pc),
        h1.num_m_tiles,
        1,
        n_assignments,
    )?;
    if emit_trailing_barrier {
        rec.compute_barrier();
    }
    Ok(())
}

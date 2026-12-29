// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Universal `3D [E, M, K]` MoE dispatcher for `FormatId::Nvfp4E2M1Delta4Scales = 9`
//! (`engine/src/next_gen_runtime/nvfp4_e2m1_delta4_scales/moe_dispatch.rs`).
//!
//! - **`Tier A` (`CoopMat`, `n_input_tokens >= 2 && n_assignments > 4`):** `stage_a_bf16_activation_preslice_subtractive_seven_octave_core13`
//!   (`ACT_LAYOUT_MODE_MOE_PER_TOKEN`) + `moe_bf16_group_routes_core13` (`cap4`) +
//!   `moe_nvfp4_gemm_3d_e2m1_delta4_coop` + `epilogue_nvfp4_splitk_scale_rne_core13`.
//! - **`Tier B` (`OpSDot`) & `Tier C` (`Core-1.3` SWAR):** `record_stage_a_bf16` +
//!   `moe_gemm_3d_nvfp4_e2m1_delta4_direct_{sdot,swar}` (1-pass direct BF16 output with
//!   per-expert `weight_scale_2` applied in `StickyAccI64`, `0` partials, `0` epilogue).
//!
//! Used by: `crate::next_gen_runtime::{dispatch_matrix, buffer_arena}`.
//! Calls: `super::Nvfp4Delta4PushConstants`, `crate::next_gen_runtime::{dispatch_matrix, subtractive_seven_octave, vulkan_context}`.

use crate::backends::vulkan::loader::VkBuffer;
use crate::next_gen_codec::nvfp4_e2m1_delta4_scales::{
    Nvfp4Moe3dSubheader, NVFP4_FLAG_IS_MOE_3D,
};
use crate::next_gen_runtime::abi::{
    Buffer1Header, FormatId, MatrixPushConstants, NextGenDtype, NextGenLayoutKind,
    ACT_LAYOUT_MODE_MOE_PER_TOKEN, PC_FLAG_IS_SPLIT_K_PASS1, PC_FLAG_KULISCH_SLOT_1,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::{
    ctx_has_coop_mat, ctx_has_int_dot, record_batched_kulisch_indirects,
    record_moe_group_routes_bf16_cap4, record_stage_a_bf16, required_moe_route_words,
    KulischLaneLease, MatrixDispatchScratch,
};
use crate::next_gen_runtime::nvfp4_e2m1_delta4_scales::{
    nvfp4_coop_wg_and_subgroups, Nvfp4Delta4PushConstants,
};
use crate::next_gen_runtime::subtractive_seven_octave::{
    clamp_subtractive_wg_size, record_subtractive_seven_octave_stage_a_slice_pass,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

const MOE_ACT_BLK_STRIDE_WORDS: u32 = 196;

static NVFP4_MOE_SUBHEADER_REGISTRY: OnceLock<RwLock<HashMap<u64, Nvfp4Moe3dSubheader>>> =
    OnceLock::new();

/// Register a parsed `Nvfp4Moe3dSubheader` keyed by `weight_buf1`'s `VkBuffer` handle.
pub fn register_nvfp4_moe_subheader(buf1_handle: VkBuffer, subhdr: Nvfp4Moe3dSubheader) {
    let map = NVFP4_MOE_SUBHEADER_REGISTRY.get_or_init(|| RwLock::new(HashMap::new()));
    if let Ok(mut guard) = map.write() {
        guard.insert(buf1_handle as u64, subhdr);
    }
}

/// Look up the registered `Nvfp4Moe3dSubheader` for a `3D` NVFP4 MoE slab.
pub fn lookup_nvfp4_moe_subheader(weight: &LoadedNextGenWeight) -> Result<Nvfp4Moe3dSubheader, String> {
    let map = NVFP4_MOE_SUBHEADER_REGISTRY.get_or_init(|| RwLock::new(HashMap::new()));
    let guard = map
        .read()
        .map_err(|_| "NVFP4 MoE subheader registry poisoned".to_string())?;
    guard
        .get(&(weight.weight_buf1.raw_buffer() as u64))
        .copied()
        .ok_or_else(|| format!("missing Nvfp4Moe3dSubheader for {}", weight.logical_name))
}

#[inline]
const fn pack_nvfp4_flags(out_dtype: NextGenDtype) -> u32 {
    (out_dtype.as_u32() & 0xF)
        | ((NextGenDtype::Bf16.as_u32() & 0xF) << 4)
        | ((FormatId::Nvfp4E2M1Delta4Scales.as_u32() & 0xF) << 8)
}

#[inline]
fn extract_nvfp4_moe_fields(
    weight: &LoadedNextGenWeight,
) -> Result<(u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, Nvfp4Moe3dSubheader), String> {
    let h1 = weight
        .buf1_header
        .ok_or_else(|| format!("{}: missing NVFP4 Buffer1Header", weight.logical_name))?;
    let h2 = weight
        .buf2_header
        .ok_or_else(|| format!("{}: missing NVFP4 Buffer2Header", weight.logical_name))?;
    let w1: [u32; 16] = bytemuck::cast::<Buffer1Header, [u32; 16]>(h1);
    let w2: [u32; 6] = bytemuck::cast(h2);
    let subhdr = lookup_nvfp4_moe_subheader(weight)?;
    Ok((
        w1[2],  // m_rows
        w1[3],  // k_cols
        w1[4],  // num_blk64
        w1[5],  // flags
        w1[6],  // tiles_data_word_off
        w1[7],  // wide_scale_bitmap_word_off
        w1[8],  // wide_scale_table_word_off
        w1[9],  // wide_scale_exception_count
        w1[11], // default effective global scale bits
        w2[4],  // buf2 tiles_data_word_off
        subhdr,
    ))
}

/// True when `weight_slab` is a `FormatId::Nvfp4E2M1Delta4Scales` `3D [E, M, K]` MoE slab.
#[inline]
pub fn can_use_nvfp4_moe_3d(
    weight_slab: &LoadedNextGenWeight,
    n_input_tokens: u32,
    n_assignments: u32,
) -> bool {
    if weight_slab.format_id != FormatId::Nvfp4E2M1Delta4Scales
        || n_input_tokens == 0
        || n_assignments == 0
    {
        return false;
    }
    let Some(h1) = weight_slab.buf1_header else {
        return false;
    };
    let w1: [u32; 16] = bytemuck::cast(h1);
    (w1[5] & NVFP4_FLAG_IS_MOE_3D) != 0 && weight_slab.weight_buf2.is_some()
}

struct PendingNvfp4MoeCold {
    weight_buf1: BufferBinding,
    weight_buf2: BufferBinding,
    input_bf16: BufferBinding,
    aux_routing_buf: BufferBinding,
    out_bf16: BufferBinding,
    push_constants: MatrixPushConstants,
    kulisch_lane: KulischLaneLease,
}

/// Dispatch one or more `epilogue_nvfp4_kulisch_cold_moe_e2m1_delta4_core13` (`LayoutE`, `WG=64`)
/// indirect failovers sharing a single `compute_to_indirect` and optional
/// `compute_and_indirect_read_to_compute` barrier pair.
fn record_nvfp4_moe_cold_indirects(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    pending_items: &[PendingNvfp4MoeCold],
    emit_trailing_barrier: bool,
) -> Result<(), String> {
    let cold_pipe = ctx.load_pipeline(
        "epilogue_nvfp4_kulisch_cold_moe_e2m1_delta4_core13",
        NextGenLayoutKind::LayoutE,
        Some(clamp_subtractive_wg_size(ctx, 64)),
    )?;
    record_batched_kulisch_indirects(rec, pending_items, emit_trailing_barrier, |rec, item| {
        rec.dispatch_indirect(
            &cold_pipe,
            &[
                item.weight_buf1,
                item.weight_buf2,
                item.input_bf16,
                ctx.dummy_binding(),
                item.out_bf16,
                item.aux_routing_buf,
                item.kulisch_lane.worklist_binding,
            ],
            &item.push_constants,
            item.kulisch_lane.indirect_buffer,
            item.kulisch_lane.indirect_offset,
        )
    })
}

/// Dispatch one `LayoutE` NVFP4 3D MoE direct producer (`moe_nvfp4_gemv_3d_exact_n1_sdot` or
/// `moe_nvfp4_gemm_3d_e2m1_delta4_direct_{sdot,core13}`) bound to `kulisch_lane`.
#[allow(clippy::too_many_arguments)]
fn dispatch_nvfp4_moe_direct_producer(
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
    kulisch_lane: KulischLaneLease,
) -> Result<PendingNvfp4MoeCold, String> {
    let (
        orig_m,
        orig_k,
        num_blk64,
        nvfp4_flags,
        b1_tiles_off,
        bmp_off,
        tbl_off,
        exc_cnt,
        default_scale_bits,
        b2_tiles_off,
        subhdr,
    ) = extract_nvfp4_moe_fields(weight_slab)?;
    let buf2 = weight_slab
        .weight_buf2
        .as_ref()
        .ok_or_else(|| format!("{}: missing NVFP4 weight_buf2", weight_slab.logical_name))?;
    if subhdr.num_experts == 0 {
        return Err(format!(
            "NVFP4 3D MoE '{}' requires num_experts >= 1 (got 0)",
            weight_slab.logical_name
        ));
    }
    let num_m_tiles = orig_m.div_ceil(16);
    let out_row_stride_u32 = orig_m.div_ceil(2);

    let use_inline_exact_n1 = n_input_tokens == 1 && ctx_has_int_dot(ctx);
    let (act_binding, b1_act_off, xt_act_off, shader_name) = if use_inline_exact_n1 {
        (input_bf16, 0u32, 0u32, "moe_nvfp4_gemv_3d_exact_n1_sdot")
    } else {
        let (b1_off, xt_off) = record_stage_a_bf16(
            ctx,
            rec,
            scratch,
            input_bf16,
            None,
            n_input_tokens,
            orig_k,
            false,
            false,
        )?;
        let name = if ctx_has_int_dot(ctx) {
            "moe_nvfp4_gemm_3d_e2m1_delta4_direct_sdot"
        } else {
            "moe_nvfp4_gemm_3d_e2m1_delta4_direct_core13"
        };
        (BufferBinding::whole(&scratch.sliced_act_buf), b1_off, xt_off, name)
    };
    let wg_x = clamp_subtractive_wg_size(ctx, 128);
    let direct_flags = (pack_nvfp4_flags(out_dtype) & !PC_FLAG_IS_SPLIT_K_PASS1)
        | kulisch_lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
    let pipe = ctx.load_pipeline(shader_name, NextGenLayoutKind::LayoutE, Some(wg_x))?;
    let push_constants: MatrixPushConstants = bytemuck::cast(Nvfp4Delta4PushConstants {
        m: orig_m,
        n: n_assignments,
        k: orig_k,
        num_blk64,
        flags: direct_flags,
        split_k_slices: 1,
        split_k_tiles_per_slice: num_blk64,
        num_experts_or_survivors: subhdr.num_experts,
        buf1_tiles_data_u32: b1_tiles_off,
        wide_scale_bitmap_u32: bmp_off,
        wide_scale_table_u32: tbl_off,
        wide_scale_exception_count: exc_cnt,
        buf2_tiles_data_u32: b2_tiles_off,
        weight_global_scale_inv_f32_bits: default_scale_bits,
        act_b1_or_rem_u32: b1_act_off,
        act_x_t_u32: xt_act_off,
        out_row_stride_u32,
        bias_word_offset: 0,
        activation_pair_index: 0,
        moe_expert_desc_u32: subhdr.expert_effective_global_scale_word_off,
        num_m_tiles,
        recip_num_blk64_mul: 0,
        recip_num_blk64_shift: 0,
        nvfp4_header_flags: nvfp4_flags,
        funnel_norms_word_off: 0,
        aux_word_offset,
        token_offset: 0,
        group_k_blocks: 1,
    });
    let weight_buf1 = BufferBinding::whole(&weight_slab.weight_buf1);
    let weight_buf2 = BufferBinding::whole(buf2);
    rec.dispatch(
        &pipe,
        &[
            weight_buf1,
            weight_buf2,
            act_binding,
            ctx.dummy_binding(),
            out_bf16,
            aux_routing_buf,
            kulisch_lane.producer_binding,
        ],
        &push_constants,
        num_m_tiles,
        1,
        n_assignments,
    )?;
    Ok(PendingNvfp4MoeCold {
        weight_buf1,
        weight_buf2,
        input_bf16,
        aux_routing_buf,
        out_bf16,
        push_constants,
        kulisch_lane,
    })
}

/// Record one `3D [E, M, K]` `NVFP4` MoE projection (`Tier A` CoopMat or `Tier B/C` direct).
#[allow(clippy::too_many_arguments)]
pub fn record_nvfp4_moe_3d(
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
) -> Result<(), String> {
    let (
        orig_m,
        orig_k,
        num_blk64,
        nvfp4_flags,
        b1_tiles_off,
        bmp_off,
        tbl_off,
        exc_cnt,
        default_scale_bits,
        b2_tiles_off,
        subhdr,
    ) = extract_nvfp4_moe_fields(weight_slab)?;
    let buf2 = weight_slab
        .weight_buf2
        .as_ref()
        .ok_or_else(|| format!("{}: missing NVFP4 weight_buf2", weight_slab.logical_name))?;
    if subhdr.num_experts == 0 {
        return Err(format!(
            "NVFP4 3D MoE '{}' requires num_experts >= 1 (got 0)",
            weight_slab.logical_name
        ));
    }
    let num_m_tiles = orig_m.div_ceil(16);
    let out_row_stride_u32 = orig_m.div_ceil(2);
    let use_coop = n_input_tokens >= 2
        && n_assignments > 4
        && ctx_has_coop_mat(ctx)
        && matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64)
        && matches!(
            (ctx.base_spec.cm_m, ctx.base_spec.cm_n, ctx.base_spec.cm_k),
            (16, 16, 32) | (16, 16, 16) | (8, 16, 32) | (8, 8, 32) | (8, 16, 16)
        );

    if use_coop {
        let stage_a_bytes = (n_input_tokens as usize)
            .saturating_mul(num_blk64 as usize)
            .saturating_mul(MOE_ACT_BLK_STRIDE_WORDS as usize)
            .saturating_mul(4);
        let one_slice_bytes = (n_assignments as usize)
            .saturating_mul(orig_m as usize)
            .saturating_mul(16);
        let req_route_bytes =
            required_moe_route_words(subhdr.num_experts, n_assignments, 2).saturating_mul(4);
        if stage_a_bytes <= scratch.sliced_act_buf.byte_len
            && one_slice_bytes <= scratch.splitk_partials_buf.byte_len
            && req_route_bytes <= scratch.moe_grouped_routes_buf.byte_len
        {
            scratch.stage_a_done.clear();
            record_subtractive_seven_octave_stage_a_slice_pass(
                ctx,
                rec,
                input_bf16,
                None,
                BufferBinding::whole(&scratch.sliced_act_buf),
                ctx.dummy_binding(),
                n_input_tokens,
                orig_k,
                0,
                0,
                1,
                ACT_LAYOUT_MODE_MOE_PER_TOKEN,
                true,
                NextGenDtype::Bf16,
            )?;
            let max_groups = record_moe_group_routes_bf16_cap4(
                ctx,
                rec,
                scratch,
                aux_routing_buf,
                aux_word_offset,
                subhdr.num_experts,
                n_assignments,
            )?;
            let (coop_wg, _active_subgroups, rows_per_wg) = nvfp4_coop_wg_and_subgroups(ctx);
            let grid_x = orig_m.div_ceil(rows_per_wg).max(1);
            let pipe = ctx.load_pipeline(
                "moe_nvfp4_gemm_3d_e2m1_delta4_coop",
                NextGenLayoutKind::LayoutB,
                Some(coop_wg),
            )?;
            let base_flags = pack_nvfp4_flags(out_dtype);
            let coop_pc: MatrixPushConstants = bytemuck::cast(Nvfp4Delta4PushConstants {
                m: orig_m,
                n: n_assignments,
                k: orig_k,
                num_blk64,
                flags: base_flags,
                split_k_slices: 1,
                split_k_tiles_per_slice: num_blk64,
                num_experts_or_survivors: max_groups,
                buf1_tiles_data_u32: b1_tiles_off,
                wide_scale_bitmap_u32: bmp_off,
                wide_scale_table_u32: tbl_off,
                wide_scale_exception_count: exc_cnt,
                buf2_tiles_data_u32: b2_tiles_off,
                weight_global_scale_inv_f32_bits: default_scale_bits,
                act_b1_or_rem_u32: 0,
                act_x_t_u32: 0,
                out_row_stride_u32,
                bias_word_offset: 0,
                activation_pair_index: 0,
                moe_expert_desc_u32: subhdr.expert_effective_global_scale_word_off,
                num_m_tiles,
                recip_num_blk64_mul: 0,
                recip_num_blk64_shift: 0,
                nvfp4_header_flags: nvfp4_flags,
                funnel_norms_word_off: 0,
                aux_word_offset: 0,
                token_offset: 0,
                group_k_blocks: 1,
            });
            rec.dispatch(
                &pipe,
                &[
                    BufferBinding::whole(&weight_slab.weight_buf1),
                    BufferBinding::whole(buf2),
                    BufferBinding::whole(&scratch.sliced_act_buf),
                    input_bf16,
                    BufferBinding::whole(&scratch.splitk_partials_buf),
                    BufferBinding::whole(&scratch.moe_grouped_routes_buf),
                ],
                &coop_pc,
                grid_x,
                1,
                max_groups,
            )?;
            rec.compute_barrier();

            let ep_wg = clamp_subtractive_wg_size(ctx, 64);
            let ep_pipe = ctx.load_pipeline(
                "epilogue_nvfp4_splitk_scale_rne_core13",
                NextGenLayoutKind::LayoutB,
                Some(ep_wg),
            )?;
            let kulisch_lane = scratch.lease_kulisch_lane(0);
            let ep_flags = base_flags | kulisch_lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
            let ep_pc: MatrixPushConstants = bytemuck::cast(Nvfp4Delta4PushConstants {
                m: orig_m,
                n: n_assignments,
                k: orig_k,
                num_blk64,
                flags: ep_flags,
                split_k_slices: 1,
                split_k_tiles_per_slice: num_blk64,
                num_experts_or_survivors: subhdr.num_experts,
                buf1_tiles_data_u32: b1_tiles_off,
                wide_scale_bitmap_u32: bmp_off,
                wide_scale_table_u32: tbl_off,
                wide_scale_exception_count: exc_cnt,
                buf2_tiles_data_u32: b2_tiles_off,
                weight_global_scale_inv_f32_bits: default_scale_bits,
                act_b1_or_rem_u32: 0,
                act_x_t_u32: 0,
                out_row_stride_u32,
                bias_word_offset: 0,
                activation_pair_index: 0,
                moe_expert_desc_u32: subhdr.expert_effective_global_scale_word_off,
                num_m_tiles,
                recip_num_blk64_mul: 0,
                recip_num_blk64_shift: 0,
                nvfp4_header_flags: nvfp4_flags,
                funnel_norms_word_off: 0,
                aux_word_offset,
                token_offset: 0,
                group_k_blocks: 1,
            });
            rec.dispatch(
                &ep_pipe,
                &[
                    BufferBinding::whole(&scratch.splitk_partials_buf),
                    BufferBinding::whole(&weight_slab.weight_buf1),
                    kulisch_lane.producer_binding,
                    ctx.dummy_binding(),
                    out_bf16,
                    aux_routing_buf,
                ],
                &ep_pc,
                orig_m.div_ceil(2).div_ceil(ep_wg),
                n_assignments,
                1,
            )?;
            let pending = PendingNvfp4MoeCold {
                weight_buf1: BufferBinding::whole(&weight_slab.weight_buf1),
                weight_buf2: BufferBinding::whole(buf2),
                input_bf16,
                aux_routing_buf,
                out_bf16,
                push_constants: ep_pc,
                kulisch_lane,
            };
            record_nvfp4_moe_cold_indirects(ctx, rec, &[pending], emit_trailing_barrier)?;
            return Ok(());
        }
    }

    let kulisch_lane = scratch.lease_kulisch_lane(0);
    let pending = dispatch_nvfp4_moe_direct_producer(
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
        kulisch_lane,
    )?;
    record_nvfp4_moe_cold_indirects(ctx, rec, &[pending], emit_trailing_barrier)?;
    Ok(())
}

/// Record `{gate_slab, up_slab}` `3D [E, M, K]` `NVFP4` MoE siblings sharing a single Stage A
/// (and single `group_routes` on the `CoopMat` path) with batched 2-lane cold-Kulisch indirect failovers.
#[allow(clippy::too_many_arguments)]
pub fn record_nvfp4_moe_3d_pair(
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
) -> Result<(), String> {
    let use_coop = n_input_tokens >= 2
        && n_assignments > 4
        && ctx_has_coop_mat(ctx)
        && matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64)
        && matches!(
            (ctx.base_spec.cm_m, ctx.base_spec.cm_n, ctx.base_spec.cm_k),
            (16, 16, 32) | (16, 16, 16) | (8, 16, 32) | (8, 8, 32) | (8, 16, 16)
        );
    if use_coop {
        let gate_fields = extract_nvfp4_moe_fields(gate_slab)?;
        let up_fields = extract_nvfp4_moe_fields(up_slab)?;
        let gate_buf2 = gate_slab
            .weight_buf2
            .as_ref()
            .ok_or_else(|| format!("{}: missing NVFP4 weight_buf2", gate_slab.logical_name))?;
        let up_buf2 = up_slab
            .weight_buf2
            .as_ref()
            .ok_or_else(|| format!("{}: missing NVFP4 weight_buf2", up_slab.logical_name))?;
        let (
            gate_m,
            gate_k,
            gate_num_blk64,
            gate_nvfp4_flags,
            gate_b1_off,
            gate_bmp_off,
            gate_tbl_off,
            gate_exc_cnt,
            gate_default_scale,
            gate_b2_off,
            gate_subhdr,
        ) = gate_fields;
        let (
            up_m,
            up_k,
            up_num_blk64,
            up_nvfp4_flags,
            up_b1_off,
            up_bmp_off,
            up_tbl_off,
            up_exc_cnt,
            up_default_scale,
            up_b2_off,
            up_subhdr,
        ) = up_fields;
        if gate_subhdr.num_experts == 0 || up_subhdr.num_experts == 0 {
            return Err(format!(
                "NVFP4 3D MoE pair ('{}', '{}') requires num_experts >= 1",
                gate_slab.logical_name, up_slab.logical_name
            ));
        }

        let stage_a_bytes = (n_input_tokens as usize)
            .saturating_mul(gate_num_blk64 as usize)
            .saturating_mul(MOE_ACT_BLK_STRIDE_WORDS as usize)
            .saturating_mul(4);
        let gate_one_slice_bytes = (n_assignments as usize)
            .saturating_mul(gate_m as usize)
            .saturating_mul(16);
        let up_one_slice_bytes = (n_assignments as usize)
            .saturating_mul(up_m as usize)
            .saturating_mul(16);
        let req_route_bytes =
            required_moe_route_words(gate_subhdr.num_experts, n_assignments, 2).saturating_mul(4);

        if gate_k == up_k
            && gate_subhdr.num_experts == up_subhdr.num_experts
            && stage_a_bytes <= scratch.sliced_act_buf.byte_len
            && gate_one_slice_bytes <= scratch.splitk_partials_buf.byte_len
            && up_one_slice_bytes <= scratch.splitk_partials_buf.byte_len
            && req_route_bytes <= scratch.moe_grouped_routes_buf.byte_len
        {
            // Share ONE Stage A + ONE group_routes pass across gate_slab and up_slab.
            scratch.stage_a_done.clear();
            record_subtractive_seven_octave_stage_a_slice_pass(
                ctx,
                rec,
                input_bf16,
                None,
                BufferBinding::whole(&scratch.sliced_act_buf),
                ctx.dummy_binding(),
                n_input_tokens,
                gate_k,
                0,
                0,
                1,
                ACT_LAYOUT_MODE_MOE_PER_TOKEN,
                true,
                NextGenDtype::Bf16,
            )?;
            let max_groups = record_moe_group_routes_bf16_cap4(
                ctx,
                rec,
                scratch,
                aux_routing_buf,
                aux_word_offset,
                gate_subhdr.num_experts,
                n_assignments,
            )?;

            let (coop_wg, _active_subgroups, rows_per_wg) = nvfp4_coop_wg_and_subgroups(ctx);
            let coop_pipe = ctx.load_pipeline(
                "moe_nvfp4_gemm_3d_e2m1_delta4_coop",
                NextGenLayoutKind::LayoutB,
                Some(coop_wg),
            )?;
            let ep_wg = clamp_subtractive_wg_size(ctx, 64);
            let ep_pipe = ctx.load_pipeline(
                "epilogue_nvfp4_splitk_scale_rne_core13",
                NextGenLayoutKind::LayoutB,
                Some(ep_wg),
            )?;
            let base_flags = pack_nvfp4_flags(out_dtype);

            let partials_align = (ctx.caps.min_storage_buffer_offset_alignment as usize).max(256);
            let gate_aligned = gate_one_slice_bytes
                .max(partials_align)
                .div_ceil(partials_align)
                .saturating_mul(partials_align);
            let up_aligned = up_one_slice_bytes
                .max(partials_align)
                .div_ceil(partials_align)
                .saturating_mul(partials_align);
            let can_overlap_partials =
                gate_aligned.saturating_add(up_aligned) <= scratch.splitk_partials_buf.byte_len;

            let gate_coop_pc: MatrixPushConstants = bytemuck::cast(Nvfp4Delta4PushConstants {
                m: gate_m,
                n: n_assignments,
                k: gate_k,
                num_blk64: gate_num_blk64,
                flags: base_flags,
                split_k_slices: 1,
                split_k_tiles_per_slice: gate_num_blk64,
                num_experts_or_survivors: max_groups,
                buf1_tiles_data_u32: gate_b1_off,
                wide_scale_bitmap_u32: gate_bmp_off,
                wide_scale_table_u32: gate_tbl_off,
                wide_scale_exception_count: gate_exc_cnt,
                buf2_tiles_data_u32: gate_b2_off,
                weight_global_scale_inv_f32_bits: gate_default_scale,
                act_b1_or_rem_u32: 0,
                act_x_t_u32: 0,
                out_row_stride_u32: gate_m.div_ceil(2),
                bias_word_offset: 0,
                activation_pair_index: 0,
                moe_expert_desc_u32: gate_subhdr.expert_effective_global_scale_word_off,
                num_m_tiles: gate_m.div_ceil(16),
                recip_num_blk64_mul: 0,
                recip_num_blk64_shift: 0,
                nvfp4_header_flags: gate_nvfp4_flags,
                funnel_norms_word_off: 0,
                aux_word_offset: 0,
                token_offset: 0,
                group_k_blocks: 1,
            });
            let up_coop_pc: MatrixPushConstants = bytemuck::cast(Nvfp4Delta4PushConstants {
                m: up_m,
                n: n_assignments,
                k: up_k,
                num_blk64: up_num_blk64,
                flags: base_flags,
                split_k_slices: 1,
                split_k_tiles_per_slice: up_num_blk64,
                num_experts_or_survivors: max_groups,
                buf1_tiles_data_u32: up_b1_off,
                wide_scale_bitmap_u32: up_bmp_off,
                wide_scale_table_u32: up_tbl_off,
                wide_scale_exception_count: up_exc_cnt,
                buf2_tiles_data_u32: up_b2_off,
                weight_global_scale_inv_f32_bits: up_default_scale,
                act_b1_or_rem_u32: 0,
                act_x_t_u32: 0,
                out_row_stride_u32: up_m.div_ceil(2),
                bias_word_offset: 0,
                activation_pair_index: 0,
                moe_expert_desc_u32: up_subhdr.expert_effective_global_scale_word_off,
                num_m_tiles: up_m.div_ceil(16),
                recip_num_blk64_mul: 0,
                recip_num_blk64_shift: 0,
                nvfp4_header_flags: up_nvfp4_flags,
                funnel_norms_word_off: 0,
                aux_word_offset: 0,
                token_offset: 0,
                group_k_blocks: 1,
            });

            let sliced_act_binding = BufferBinding::whole(&scratch.sliced_act_buf);
            let grouped_routes_binding = BufferBinding::whole(&scratch.moe_grouped_routes_buf);
            let gate_w1 = BufferBinding::whole(&gate_slab.weight_buf1);
            let gate_w2 = BufferBinding::whole(gate_buf2);
            let up_w1 = BufferBinding::whole(&up_slab.weight_buf1);
            let up_w2 = BufferBinding::whole(up_buf2);
            let dummy_binding = ctx.dummy_binding();

            if can_overlap_partials {
                let gate_partials = BufferBinding::slice(
                    &scratch.splitk_partials_buf,
                    0,
                    gate_aligned as u64,
                );
                let up_partials = BufferBinding::slice(
                    &scratch.splitk_partials_buf,
                    gate_aligned as u64,
                    up_aligned as u64,
                );
                rec.dispatch(
                    &coop_pipe,
                    &[
                        gate_w1,
                        gate_w2,
                        sliced_act_binding,
                        input_bf16,
                        gate_partials,
                        grouped_routes_binding,
                    ],
                    &gate_coop_pc,
                    gate_m.div_ceil(rows_per_wg).max(1),
                    1,
                    max_groups,
                )?;
                rec.dispatch(
                    &coop_pipe,
                    &[
                        up_w1,
                        up_w2,
                        sliced_act_binding,
                        input_bf16,
                        up_partials,
                        grouped_routes_binding,
                    ],
                    &up_coop_pc,
                    up_m.div_ceil(rows_per_wg).max(1),
                    1,
                    max_groups,
                )?;
                rec.compute_barrier();

                let gate_lane = scratch.lease_kulisch_lane(0);
                let up_lane = scratch.lease_kulisch_lane(1);
                let mut gate_ep_pc_raw: Nvfp4Delta4PushConstants = bytemuck::cast(gate_coop_pc);
                gate_ep_pc_raw.flags = base_flags | gate_lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
                gate_ep_pc_raw.num_experts_or_survivors = gate_subhdr.num_experts;
                gate_ep_pc_raw.aux_word_offset = aux_word_offset;
                let gate_ep_pc: MatrixPushConstants = bytemuck::cast(gate_ep_pc_raw);

                let mut up_ep_pc_raw: Nvfp4Delta4PushConstants = bytemuck::cast(up_coop_pc);
                up_ep_pc_raw.flags = base_flags | up_lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
                up_ep_pc_raw.num_experts_or_survivors = up_subhdr.num_experts;
                up_ep_pc_raw.aux_word_offset = aux_word_offset;
                let up_ep_pc: MatrixPushConstants = bytemuck::cast(up_ep_pc_raw);

                rec.dispatch(
                    &ep_pipe,
                    &[
                        gate_partials,
                        gate_w1,
                        gate_lane.producer_binding,
                        dummy_binding,
                        gate_out_bf16,
                        aux_routing_buf,
                    ],
                    &gate_ep_pc,
                    gate_m.div_ceil(2).div_ceil(ep_wg),
                    n_assignments,
                    1,
                )?;
                rec.dispatch(
                    &ep_pipe,
                    &[
                        up_partials,
                        up_w1,
                        up_lane.producer_binding,
                        dummy_binding,
                        up_out_bf16,
                        aux_routing_buf,
                    ],
                    &up_ep_pc,
                    up_m.div_ceil(2).div_ceil(ep_wg),
                    n_assignments,
                    1,
                )?;
                let pending_gate = PendingNvfp4MoeCold {
                    weight_buf1: gate_w1,
                    weight_buf2: gate_w2,
                    input_bf16,
                    aux_routing_buf,
                    out_bf16: gate_out_bf16,
                    push_constants: gate_ep_pc,
                    kulisch_lane: gate_lane,
                };
                let pending_up = PendingNvfp4MoeCold {
                    weight_buf1: up_w1,
                    weight_buf2: up_w2,
                    input_bf16,
                    aux_routing_buf,
                    out_bf16: up_out_bf16,
                    push_constants: up_ep_pc,
                    kulisch_lane: up_lane,
                };
                record_nvfp4_moe_cold_indirects(ctx, rec, &[pending_gate, pending_up], true)?;
                return Ok(());
            }

            // Serial partials reuse while still sharing the single Stage A + group_routes above.
            let whole_partials = BufferBinding::whole(&scratch.splitk_partials_buf);
            for &(w1, w2, m_rows, num_experts, out_buf, coop_pc) in &[
                (
                    gate_w1,
                    gate_w2,
                    gate_m,
                    gate_subhdr.num_experts,
                    gate_out_bf16,
                    gate_coop_pc,
                ),
                (
                    up_w1,
                    up_w2,
                    up_m,
                    up_subhdr.num_experts,
                    up_out_bf16,
                    up_coop_pc,
                ),
            ] {
                rec.dispatch(
                    &coop_pipe,
                    &[
                        w1,
                        w2,
                        sliced_act_binding,
                        input_bf16,
                        whole_partials,
                        grouped_routes_binding,
                    ],
                    &coop_pc,
                    m_rows.div_ceil(rows_per_wg).max(1),
                    1,
                    max_groups,
                )?;
                rec.compute_barrier();

                let lane = scratch.lease_kulisch_lane(0);
                let mut ep_pc_raw: Nvfp4Delta4PushConstants = bytemuck::cast(coop_pc);
                ep_pc_raw.flags = base_flags | lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
                ep_pc_raw.num_experts_or_survivors = num_experts;
                ep_pc_raw.aux_word_offset = aux_word_offset;
                let ep_pc: MatrixPushConstants = bytemuck::cast(ep_pc_raw);
                rec.dispatch(
                    &ep_pipe,
                    &[
                        whole_partials,
                        w1,
                        lane.producer_binding,
                        dummy_binding,
                        out_buf,
                        aux_routing_buf,
                    ],
                    &ep_pc,
                    m_rows.div_ceil(2).div_ceil(ep_wg),
                    n_assignments,
                    1,
                )?;
                let pending = PendingNvfp4MoeCold {
                    weight_buf1: w1,
                    weight_buf2: w2,
                    input_bf16,
                    aux_routing_buf,
                    out_bf16: out_buf,
                    push_constants: ep_pc,
                    kulisch_lane: lane,
                };
                record_nvfp4_moe_cold_indirects(ctx, rec, &[pending], true)?;
            }
            return Ok(());
        }
    }

    let gate_lane = scratch.lease_kulisch_lane(0);
    let up_lane = scratch.lease_kulisch_lane(1);
    let pending_gate = dispatch_nvfp4_moe_direct_producer(
        ctx,
        rec,
        scratch,
        gate_slab,
        input_bf16,
        aux_routing_buf,
        aux_word_offset,
        gate_out_bf16,
        n_input_tokens,
        n_assignments,
        out_dtype,
        gate_lane,
    )?;
    let pending_up = dispatch_nvfp4_moe_direct_producer(
        ctx,
        rec,
        scratch,
        up_slab,
        input_bf16,
        aux_routing_buf,
        aux_word_offset,
        up_out_bf16,
        n_input_tokens,
        n_assignments,
        out_dtype,
        up_lane,
    )?;
    record_nvfp4_moe_cold_indirects(ctx, rec, &[pending_gate, pending_up], true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next_gen_codec::nvfp4_e2m1_delta4_scales::{
        encode_nvfp4_e2m1_delta4_moe_3d_slab, encode_nvfp4_e2m1_delta4_tensor_with_scale_mode,
        Nvfp4ExpertRawInput,
    };
    use crate::next_gen_runtime::abi::Buffer2Header;
    use crate::next_gen_runtime::nvfp4_e2m1_delta4_scales::{
        record_nvfp4_verify, VerifyStageFilter,
    };
    use std::sync::Arc;

    fn decode_e2m1_twice_int(nib: u8) -> i128 {
        let mag2 = ((0xC864_3210u32 >> (((nib & 7) as u32) << 2)) & 0xF) as i128;
        if (nib & 8) != 0 { -mag2 } else { mag2 }
    }

    fn decode_f8_e4m3_scale_int(sbyte: u8) -> (i128, i32) {
        let sign = if (sbyte & 0x80) != 0 { -1i128 } else { 1i128 };
        let raw_exp = ((sbyte >> 3) & 0xF) as i32;
        let mant3 = (sbyte & 7) as i128;
        if raw_exp == 0 {
            (sign * mant3, 1 - 10)
        } else {
            (sign * (8 | mant3), raw_exp - 10)
        }
    }

    fn decode_bf16_int(bits: u16) -> (i128, i32) {
        let sign = if (bits & 0x8000) != 0 { -1i128 } else { 1i128 };
        let exp_f = ((bits >> 7) & 0xFF) as i32;
        let mant = (bits & 0x7F) as i128;
        if exp_f == 0 && mant == 0 {
            (0, 0)
        } else if exp_f == 0 {
            (sign * mant, -133)
        } else {
            (sign * (128 | mant), exp_f - 134)
        }
    }

    fn decode_f32_int(bits: u32) -> (i128, i32) {
        let sign = if (bits >> 31) != 0 { -1i128 } else { 1i128 };
        let exp_f = ((bits >> 23) & 0xFF) as i32;
        let mant = (bits & 0x007F_FFFF) as i128;
        if exp_f == 0 && mant == 0 {
            (0, 0)
        } else if exp_f == 0 {
            (sign * mant, -149)
        } else {
            (sign * (0x0080_0000 | mant), exp_f - 150)
        }
    }

    /// Exact dyadic `i128` dot product for one NVFP4 row (zero floats!) with single final BF16 RNE.
    fn exact_nvfp4_dot_bf16_rne(
        w_packed: &[u8],
        w_scales: &[u8],
        global_s2_bits: u32,
        x_bf16: &[u16],
        k_cols: usize,
    ) -> u16 {
        let (s2_sig, s2_exp) = decode_f32_int(global_s2_bits);
        if s2_sig == 0 {
            return 0;
        }
        // Accumulate exact integer sum at common shift base = min_exp across all non-zero terms.
        let mut terms: Vec<(i128, i32)> = Vec::new();
        for col in 0..k_cols {
            let (xm, xe) = decode_bf16_int(x_bf16[col]);
            if xm == 0 {
                continue;
            }
            let (sm, se) = decode_f8_e4m3_scale_int(w_scales[col / 16]);
            if sm == 0 {
                continue;
            }
            let nib = (w_packed[col / 2] >> (((col & 1) * 4) as u32)) & 0xF;
            let wm = decode_e2m1_twice_int(nib);
            if wm == 0 {
                continue;
            }
            terms.push((wm * sm * xm, -1 + se + xe));
        }
        if terms.is_empty() {
            return 0;
        }
        let max_term_exp = terms.iter().map(|&(m, e)| e + (127 - m.unsigned_abs().leading_zeros() as i32)).max().unwrap();
        let ref_exp = max_term_exp - 80;
        let mut sum: i128 = 0;
        let mut sticky_low = false;
        for (m, e) in terms {
            let sh = e - ref_exp;
            if sh >= 0 {
                sum += m << (sh as u32);
            } else {
                let rsh = (-sh) as u32;
                let mask = if rsh >= 127 { u128::MAX } else { (1u128 << rsh) - 1 };
                if (m.unsigned_abs() & mask) != 0 {
                    sticky_low = true;
                }
                sum += if rsh >= 127 { 0 } else { m >> rsh };
            }
        }
        if sum == 0 && !sticky_low {
            return 0;
        }
        let is_neg = sum < 0;
        let mag = sum.unsigned_abs();
        let sign_bit = ((is_neg as u16) ^ ((s2_sig < 0) as u16)) << 15;
        let s2_abs = s2_sig.unsigned_abs();
        let total_mag = mag.saturating_mul(s2_abs);
        let mut out_exp = ref_exp + s2_exp;
        let mut m_val = total_mag;
        if m_val == 0 {
            return 0;
        }
        let top_bit = 127 - m_val.leading_zeros() as i32;
        if top_bit > 7 {
            let rsh = (top_bit - 7) as u32;
            let half = 1u128 << (rsh - 1);
            let rem = m_val & ((1u128 << rsh) - 1);
            m_val >>= rsh;
            let odd = (m_val & 1) != 0;
            if rem > half || (rem == half && (odd || sticky_low)) {
                m_val += 1;
            }
            out_exp += rsh as i32;
        } else if top_bit < 7 {
            let lsh = (7 - top_bit) as u32;
            m_val <<= lsh;
            out_exp -= lsh as i32;
        }
        if m_val >= 256 {
            m_val >>= 1;
            out_exp += 1;
        }
        let unbiased = out_exp + 7;
        let biased = unbiased + 127;
        if biased <= 0 {
            return 0;
        }
        if biased >= 255 {
            return sign_bit | 0x7F80;
        }
        sign_bit | ((biased as u16) << 7) | ((m_val & 0x7F) as u16)
    }

    #[test]
    fn test_l2_gpu_nvfp4_moe_3d_and_2d_wide_subnormal_zero_exact() {
        let ctx = NextGenVulkanContext::new().expect("vk ctx");
        let num_experts: usize = 4;
        let m_rows: usize = 33; // ragged M!
        let k_cols: usize = 128; // 2 blk64, 8 scale groups
        let out_stride_u16 = (m_rows + 1) & !1;
        let x_stride_u16 = (k_cols + 1) & !1;

        let mut exp_packed = vec![vec![0u8; m_rows * (k_cols / 2)]; num_experts];
        let mut exp_scales = vec![vec![0u8; m_rows * (k_cols / 16)]; num_experts];
        let exp_s2_bits: [u32; 4] = [0x38E4_9249, 0x38E3_0C31, 0x3893_0C31, 0x38C0_0000];

        for e in 0..num_experts {
            for r in 0..m_rows {
                for c in 0..(k_cols / 2) {
                    exp_packed[e][r * (k_cols / 2) + c] =
                        (((e * 37 + r * 13 + c * 7) & 0xF) as u8)
                        | ((((e * 19 + r * 29 + c * 11) & 0xF) as u8) << 4);
                }
                for g in 0..(k_cols / 16) {
                    // Mix normal, zero (0x00), subnormal (0x01..0x07), and wide delta_eff (>= 4)!
                    let sb = match (e + r + g) % 9 {
                        0 => 0x00u8, // exact zero scale with nonzero weight nibble!
                        1 => 0x03u8, // subnormal F8_E4M3 scale
                        2 => 0x58u8, // large scale -> forces wide_scale exception (>= 4 octaves!)
                        3 => 0x20u8, // small scale
                        _ => 0x38u8 + (((e * 3 + r + g * 5) % 12) as u8),
                    };
                    exp_scales[e][r * (k_cols / 16) + g] = sb;
                }
            }
        }
        let exp_inputs: Vec<Nvfp4ExpertRawInput<'_>> = (0..num_experts)
            .map(|e| Nvfp4ExpertRawInput {
                weight_packed_u8: &exp_packed[e],
                weight_scale_u8: &exp_scales[e],
                global_scale_raw_f32_bits: Some(exp_s2_bits[e]),
            })
            .collect();
        let enc_moe =
            encode_nvfp4_e2m1_delta4_moe_3d_slab(&exp_inputs, m_rows, k_cols, true).expect("enc moe");
        let b1_bytes: &[u8] = bytemuck::cast_slice(&enc_moe.weight_buf1_u32);
        let b2_bytes: &[u8] = bytemuck::cast_slice(&enc_moe.weight_buf2_u32);
        let b1_hdr = Buffer1Header::parse_bytes(b1_bytes).expect("b1 hdr");
        let b2_hdr = Buffer2Header::parse_bytes(b2_bytes).expect("b2 hdr");
        let subhdr =
            Nvfp4Moe3dSubheader::from_buf1_words(&enc_moe.weight_buf1_u32).expect("subhdr");
        let w1_dev = Arc::new(ctx.alloc_and_upload_device(b1_bytes).expect("w1"));
        let w2_dev = Arc::new(ctx.alloc_and_upload_device(b2_bytes).expect("w2"));
        register_nvfp4_moe_subheader(w1_dev.raw_buffer(), subhdr);
        let slab = LoadedNextGenWeight {
            logical_name: "test.nvfp4.moe3d".to_string(),
            format_id: FormatId::Nvfp4E2M1Delta4Scales,
            orig_dtype: "NVFP4".to_string(),
            orig_shape: vec![num_experts, m_rows, k_cols],
            buf1_header: Some(b1_hdr),
            buf2_header: Some(b2_hdr),
            weight_buf1: w1_dev,
            weight_buf2: Some(w2_dev),
            column_shift_buf: None,
            paired_perm_group: None,
        };

        let n_toks = 4usize;
        let assignments: &[(u32, u32)] = &[
            (0, 2), (0, 0), (1, 2), (1, 3), (2, 0), (2, 2), (3, 1), (3, 2),
        ];
        let mut x_bf16 = vec![0u16; n_toks * x_stride_u16];
        for t in 0..n_toks {
            for c in 0..k_cols {
                // Include normal, B1 (delta 8..15), deep (delta >= 14), and zero BF16 values!
                let bits = match (t * 7 + c * 3) % 11 {
                    0 => 0x0000u16,
                    1 => 0x3985u16, // delta ~8 (B1 / A1 window)
                    2 => 0x3307u16, // delta ~18 (deep entry!)
                    _ => {
                        let s = if ((t + c) & 1) != 0 { 0x8000u16 } else { 0u16 };
                        let e = 124u16 + (((t * 3 + c * 5) % 4) as u16);
                        let m = ((t * 17 + c * 23) & 0x7F) as u16;
                        s | (e << 7) | m
                    }
                };
                x_bf16[t * x_stride_u16 + c] = bits;
            }
        }
        let aux_words: Vec<u32> = assignments.iter().flat_map(|&(t, e)| [t, e]).collect();
        let x_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_bf16)).expect("x");
        let aux_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&aux_words)).expect("aux");
        let out_dev = ctx.allocator.alloc_device_buffer(assignments.len() * out_stride_u16 * 2).expect("out");
        let mut scratch = MatrixDispatchScratch::allocate(&ctx, assignments.len() as u32, k_cols as u32, m_rows as u32).expect("scratch");

        // 1. Test 3D MoE Tier A (coop, n_assignments=8 > 4)
        let mut rec = ctx.begin_recording(true).expect("rec");
        record_nvfp4_moe_3d(
            &ctx, &mut rec, &mut scratch, &slab,
            BufferBinding::whole(&x_dev), BufferBinding::whole(&aux_dev), 0,
            BufferBinding::whole(&out_dev), n_toks as u32, assignments.len() as u32,
            NextGenDtype::Bf16, true,
        ).expect("record moe 3d");
        let g = rec.finish().expect("finish");
        ctx.submit_and_wait(&g).expect("submit");
        let raw_out = ctx.download_from_device(&out_dev, 0, assignments.len() * out_stride_u16 * 2).expect("dl");
        let gpu_u16: &[u16] = bytemuck::cast_slice(&raw_out);
        for (ai, &(tok, eid)) in assignments.iter().enumerate() {
            let xr = &x_bf16[(tok as usize) * x_stride_u16..(tok as usize) * x_stride_u16 + k_cols];
            for r in 0..m_rows {
                let wp = &exp_packed[eid as usize][r * (k_cols / 2)..(r + 1) * (k_cols / 2)];
                let ws = &exp_scales[eid as usize][r * (k_cols / 16)..(r + 1) * (k_cols / 16)];
                let oracle = exact_nvfp4_dot_bf16_rne(wp, ws, exp_s2_bits[eid as usize], xr, k_cols);
                let got = gpu_u16[ai * out_stride_u16 + r];
                assert_eq!(got, oracle, "NVFP4 3D MoE Tier A mismatch ai={ai} tok={tok} e={eid} r={r}: got=0x{got:04X} exp=0x{oracle:04X}");
            }
        }

        // 2. Test 2D NVFP4 direct N=1 & verify sdot N=4 with zero/subnormal/wide scales!
        let enc_2d = encode_nvfp4_e2m1_delta4_tensor_with_scale_mode(
            &exp_packed[0], &exp_scales[0], m_rows, k_cols, Some(exp_s2_bits[0]), true,
        ).expect("enc 2d");
        let b1_2d: &[u8] = bytemuck::cast_slice(&enc_2d.weight_buf1_u32);
        let b2_2d: &[u8] = bytemuck::cast_slice(&enc_2d.weight_buf2_u32);
        let w2d = LoadedNextGenWeight {
            logical_name: "test.nvfp4.2d".to_string(),
            format_id: FormatId::Nvfp4E2M1Delta4Scales,
            orig_dtype: "NVFP4".to_string(),
            orig_shape: vec![m_rows, k_cols],
            buf1_header: Some(Buffer1Header::parse_bytes(b1_2d).expect("2d h1")),
            buf2_header: Some(Buffer2Header::parse_bytes(b2_2d).expect("2d h2")),
            weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1_2d).expect("2d w1")),
            weight_buf2: Some(Arc::new(ctx.alloc_and_upload_device(b2_2d).expect("2d w2"))),
            column_shift_buf: None,
            paired_perm_group: None,
        };
        for nt in [1u32, 4u32] {
            let mut rec2 = ctx.begin_recording(true).expect("rec2");
            record_nvfp4_verify(
                &ctx, &mut rec2, &mut scratch, &w2d,
                BufferBinding::whole(&x_dev), None,
                BufferBinding::whole(&out_dev), nt, 0,
                (out_stride_u16 / 2) as u32, NextGenDtype::Bf16, VerifyStageFilter::All,
            ).expect("rec 2d");
            let g2 = rec2.finish().expect("fin2");
            ctx.submit_and_wait(&g2).expect("sub2");
            let raw2 = ctx.download_from_device(&out_dev, 0, (nt as usize) * out_stride_u16 * 2).expect("dl2");
            let got2: &[u16] = bytemuck::cast_slice(&raw2);
            for t in 0..(nt as usize) {
                let xr = &x_bf16[t * x_stride_u16..t * x_stride_u16 + k_cols];
                for r in 0..m_rows {
                    let wp = &exp_packed[0][r * (k_cols / 2)..(r + 1) * (k_cols / 2)];
                    let ws = &exp_scales[0][r * (k_cols / 16)..(r + 1) * (k_cols / 16)];
                    let oracle = exact_nvfp4_dot_bf16_rne(wp, ws, exp_s2_bits[0], xr, k_cols);
                    let got = got2[t * out_stride_u16 + r];
                    assert_eq!(got, oracle, "NVFP4 2D N={nt} mismatch t={t} r={r}: got=0x{got:04X} exp=0x{oracle:04X}");
                }
            }
        }
    }

    #[test]
    fn test_l2_gpu_real_olmoe_nvfp4_layer0_exact() {
        let Some(src_dir) = std::env::var_os("BITLOCK_OLMOE_NVFP4_DIR").map(std::path::PathBuf::from) else {
            return;
        };
        if !src_dir.join("model.safetensors").is_file() {
            return;
        }
        let parsed = crate::next_gen_codec::safetensors_io::LoadedSafetensors::open(
            &src_dir.join("model.safetensors"),
        )
        .expect("open olmoe_nvfp4");
        let ctx = NextGenVulkanContext::new().expect("vk ctx");

        let read_s2 = |name: &str| -> u32 {
            let b = parsed.tensor_bytes(name).expect("s2 bytes");
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        };

        // 1. Real 2D `o_proj` (2048x2048, max_d=6 wide scales, 4096 tiles)
        let o_w = parsed.tensor_bytes("model.layers.0.self_attn.o_proj.weight").expect("o_w");
        let o_s = parsed.tensor_bytes("model.layers.0.self_attn.o_proj.weight_scale").expect("o_s");
        let o_s2 = read_s2("model.layers.0.self_attn.o_proj.weight_scale_2");
        let enc_o = encode_nvfp4_e2m1_delta4_tensor_with_scale_mode(o_w, o_s, 2048, 2048, Some(o_s2), true).expect("enc o");
        let o_b1: &[u8] = bytemuck::cast_slice(&enc_o.weight_buf1_u32);
        let o_b2: &[u8] = bytemuck::cast_slice(&enc_o.weight_buf2_u32);
        let w_o = LoadedNextGenWeight {
            logical_name: "layer0.o_proj".to_string(),
            format_id: FormatId::Nvfp4E2M1Delta4Scales,
            orig_dtype: "NVFP4".to_string(),
            orig_shape: vec![2048, 2048],
            buf1_header: Some(Buffer1Header::parse_bytes(o_b1).expect("o h1")),
            buf2_header: Some(Buffer2Header::parse_bytes(o_b2).expect("o h2")),
            weight_buf1: Arc::new(ctx.alloc_and_upload_device(o_b1).expect("o w1")),
            weight_buf2: Some(Arc::new(ctx.alloc_and_upload_device(o_b2).expect("o w2"))),
            column_shift_buf: None,
            paired_perm_group: None,
        };
        let mut x2048 = vec![0u16; 2048];
        for c in 0..2048 {
            x2048[c] = (if (c & 1) != 0 { 0x8000u16 } else { 0u16 }) | ((123 + ((c * 7) % 6) as u16) << 7) | ((c * 31) & 0x7F) as u16;
        }
        let x_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x2048)).expect("x2048");
        let out_dev = ctx.allocator.alloc_device_buffer(8 * 2048 * 2).expect("out");
        let mut scratch = MatrixDispatchScratch::allocate(&ctx, 8, 2048, 2048).expect("scratch");
        let mut rec = ctx.begin_recording(true).expect("rec");
        record_nvfp4_verify(
            &ctx, &mut rec, &mut scratch, &w_o,
            BufferBinding::whole(&x_dev), None, BufferBinding::whole(&out_dev),
            1, 0, 1024, NextGenDtype::Bf16, VerifyStageFilter::All,
        ).expect("rec o");
        let g = rec.finish().expect("fin");
        ctx.submit_and_wait(&g).expect("sub");
        let raw_o = ctx.download_from_device(&out_dev, 0, 2048 * 2).expect("dl o");
        let got_o: &[u16] = bytemuck::cast_slice(&raw_o);
        let mut o_bad = 0usize;
        for r in 0..2048 {
            let exp = exact_nvfp4_dot_bf16_rne(&o_w[r * 1024..(r + 1) * 1024], &o_s[r * 128..(r + 1) * 128], o_s2, &x2048, 2048);
            if got_o[r] != exp {
                if o_bad < 5 { eprintln!("O_PROJ MISMATCH r={r}: got=0x{:04X} exp=0x{exp:04X}", got_o[r]); }
                o_bad += 1;
            }
        }
        assert_eq!(o_bad, 0, "layer0 o_proj (2D N=1) mismatches: {o_bad}/2048");

        // 2. Real 3D `gate_proj` (64x1024x2048, aux_word_offset=0, 131072 tiles)
        let gp_raw: Vec<(&[u8], &[u8], Option<u32>)> = (0..64)
            .map(|e| {
                (
                    parsed.tensor_bytes(&format!("model.layers.0.mlp.experts.{e}.gate_proj.weight")).unwrap(),
                    parsed.tensor_bytes(&format!("model.layers.0.mlp.experts.{e}.gate_proj.weight_scale")).unwrap(),
                    Some(read_s2(&format!("model.layers.0.mlp.experts.{e}.gate_proj.weight_scale_2"))),
                )
            })
            .collect();
        let gp_in: Vec<Nvfp4ExpertRawInput<'_>> = gp_raw.iter().map(|&(w, s, gs)| Nvfp4ExpertRawInput { weight_packed_u8: w, weight_scale_u8: s, global_scale_raw_f32_bits: gs }).collect();
        let enc_gp = encode_nvfp4_e2m1_delta4_moe_3d_slab(&gp_in, 1024, 2048, true).expect("enc gp");
        let gp_b1: &[u8] = bytemuck::cast_slice(&enc_gp.weight_buf1_u32);
        let gp_b2: &[u8] = bytemuck::cast_slice(&enc_gp.weight_buf2_u32);
        let gp_sub = Nvfp4Moe3dSubheader::from_buf1_words(&enc_gp.weight_buf1_u32).expect("gp sub");
        let gp_w1 = Arc::new(ctx.alloc_and_upload_device(gp_b1).expect("gp w1"));
        register_nvfp4_moe_subheader(gp_w1.raw_buffer(), gp_sub);
        let w_gp = LoadedNextGenWeight {
            logical_name: "layer0.gate_proj".to_string(),
            format_id: FormatId::Nvfp4E2M1Delta4Scales,
            orig_dtype: "NVFP4".to_string(),
            orig_shape: vec![64, 1024, 2048],
            buf1_header: Some(Buffer1Header::parse_bytes(gp_b1).expect("gp h1")),
            buf2_header: Some(Buffer2Header::parse_bytes(gp_b2).expect("gp h2")),
            weight_buf1: gp_w1,
            weight_buf2: Some(Arc::new(ctx.alloc_and_upload_device(gp_b2).expect("gp w2"))),
            column_shift_buf: None,
            paired_perm_group: None,
        };
        let gp_assign: &[(u32, u32)] = &[(0, 0), (0, 3), (0, 7), (0, 19), (0, 31), (0, 42), (0, 55), (0, 63)];
        let gp_aux_words: Vec<u32> = gp_assign.iter().flat_map(|&(t, e)| [t, e]).collect();
        let gp_aux = ctx.alloc_and_upload_device(bytemuck::cast_slice(&gp_aux_words)).expect("gp aux");
        let mut rec_gp = ctx.begin_recording(true).expect("rec gp");
        record_nvfp4_moe_3d(
            &ctx, &mut rec_gp, &mut scratch, &w_gp,
            BufferBinding::whole(&x_dev), BufferBinding::whole(&gp_aux), 0,
            BufferBinding::whole(&out_dev), 1, 8, NextGenDtype::Bf16, true,
        ).expect("rec gp moe");
        let gg = rec_gp.finish().expect("fin gp");
        ctx.submit_and_wait(&gg).expect("sub gp");
        let raw_gp = ctx.download_from_device(&out_dev, 0, 8 * 1024 * 2).expect("dl gp");
        let got_gp: &[u16] = bytemuck::cast_slice(&raw_gp);
        let mut gp_bad = 0usize;
        for (ai, &(_tok, eid)) in gp_assign.iter().enumerate() {
            let (ew, es, es2) = gp_raw[eid as usize];
            let s2 = es2.unwrap();
            for r in 0..1024 {
                let exp = exact_nvfp4_dot_bf16_rne(&ew[r * 1024..(r + 1) * 1024], &es[r * 128..(r + 1) * 128], s2, &x2048, 2048);
                if got_gp[ai * 1024 + r] != exp {
                    if gp_bad < 5 { eprintln!("GATE_PROJ MISMATCH ai={ai} e={eid} r={r}: got=0x{:04X} exp=0x{exp:04X}", got_gp[ai * 1024 + r]); }
                    gp_bad += 1;
                }
            }
        }
        assert_eq!(gp_bad, 0, "layer0 gate_proj (3D MoE) mismatches: {gp_bad}");

        // 3. Real 3D `down_proj` (64x2048x1024, aux_word_offset=16, n_input_tokens=8)
        let dp_raw: Vec<(&[u8], &[u8], Option<u32>)> = (0..64)
            .map(|e| {
                (
                    parsed.tensor_bytes(&format!("model.layers.0.mlp.experts.{e}.down_proj.weight")).unwrap(),
                    parsed.tensor_bytes(&format!("model.layers.0.mlp.experts.{e}.down_proj.weight_scale")).unwrap(),
                    Some(read_s2(&format!("model.layers.0.mlp.experts.{e}.down_proj.weight_scale_2"))),
                )
            })
            .collect();
        let dp_in: Vec<Nvfp4ExpertRawInput<'_>> = dp_raw.iter().map(|&(w, s, gs)| Nvfp4ExpertRawInput { weight_packed_u8: w, weight_scale_u8: s, global_scale_raw_f32_bits: gs }).collect();
        let enc_dp = encode_nvfp4_e2m1_delta4_moe_3d_slab(&dp_in, 2048, 1024, true).expect("enc dp");
        let dp_b1: &[u8] = bytemuck::cast_slice(&enc_dp.weight_buf1_u32);
        let dp_b2: &[u8] = bytemuck::cast_slice(&enc_dp.weight_buf2_u32);
        let dp_sub = Nvfp4Moe3dSubheader::from_buf1_words(&enc_dp.weight_buf1_u32).expect("dp sub");
        let dp_w1 = Arc::new(ctx.alloc_and_upload_device(dp_b1).expect("dp w1"));
        register_nvfp4_moe_subheader(dp_w1.raw_buffer(), dp_sub);
        let w_dp = LoadedNextGenWeight {
            logical_name: "layer0.down_proj".to_string(),
            format_id: FormatId::Nvfp4E2M1Delta4Scales,
            orig_dtype: "NVFP4".to_string(),
            orig_shape: vec![64, 2048, 1024],
            buf1_header: Some(Buffer1Header::parse_bytes(dp_b1).expect("dp h1")),
            buf2_header: Some(Buffer2Header::parse_bytes(dp_b2).expect("dp h2")),
            weight_buf1: dp_w1,
            weight_buf2: Some(Arc::new(ctx.alloc_and_upload_device(dp_b2).expect("dp w2"))),
            column_shift_buf: None,
            paired_perm_group: None,
        };
        let mut x8x1024 = vec![0u16; 8 * 1024];
        for t in 0..8 {
            for c in 0..1024 {
                x8x1024[t * 1024 + c] = (if ((t + c) & 1) != 0 { 0x8000u16 } else { 0u16 }) | ((122 + ((t * 5 + c * 3) % 7) as u16) << 7) | ((t * 19 + c * 29) & 0x7F) as u16;
            }
        }
        let x8_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x8x1024)).expect("x8x1024");
        let mut dp_aux_words = vec![0u32; 16];
        for (ai, &(_t, eid)) in gp_assign.iter().enumerate() {
            dp_aux_words.push(ai as u32);
            dp_aux_words.push(eid);
        }
        let dp_aux = ctx.alloc_and_upload_device(bytemuck::cast_slice(&dp_aux_words)).expect("dp aux");
        let mut rec_dp = ctx.begin_recording(true).expect("rec dp");
        record_nvfp4_moe_3d(
            &ctx, &mut rec_dp, &mut scratch, &w_dp,
            BufferBinding::whole(&x8_dev), BufferBinding::whole(&dp_aux), 16,
            BufferBinding::whole(&out_dev), 8, 8, NextGenDtype::Bf16, true,
        ).expect("rec dp moe");
        let gd = rec_dp.finish().expect("fin dp");
        ctx.submit_and_wait(&gd).expect("sub dp");
        let raw_dp = ctx.download_from_device(&out_dev, 0, 8 * 2048 * 2).expect("dl dp");
        let got_dp: &[u16] = bytemuck::cast_slice(&raw_dp);
        let mut dp_bad = 0usize;
        for (ai, &(_tok, eid)) in gp_assign.iter().enumerate() {
            let (ew, es, es2) = dp_raw[eid as usize];
            let s2 = es2.unwrap();
            let xr = &x8x1024[ai * 1024..(ai + 1) * 1024];
            for r in 0..2048 {
                let exp = exact_nvfp4_dot_bf16_rne(&ew[r * 512..(r + 1) * 512], &es[r * 64..(r + 1) * 64], s2, xr, 1024);
                if got_dp[ai * 2048 + r] != exp {
                    if dp_bad < 5 { eprintln!("DOWN_PROJ MISMATCH ai={ai} e={eid} r={r}: got=0x{:04X} exp=0x{exp:04X}", got_dp[ai * 2048 + r]); }
                    dp_bad += 1;
                }
            }
        }
        assert_eq!(dp_bad, 0, "layer0 down_proj (3D MoE aux_off=16) mismatches: {dp_bad}");
    }

    #[test]
    fn test_l2_gpu_nvfp4_sdot_draft_and_moe_n1_exact() {
        let ctx = NextGenVulkanContext::new().expect("vk ctx");
        if !ctx_has_int_dot(&ctx) {
            return;
        }
        let num_experts: usize = 4;
        let m_rows: usize = 33; // ragged odd M covering tail tile & divergent lane guards
        let k_cols: usize = 128; // 2 blk64, 8 scale groups
        let num_blk64 = (k_cols / 64) as u32;
        let num_m_tiles = (m_rows as u32).div_ceil(16);
        let out_stride_u16 = (m_rows + 1) & !1;
        let out_row_stride_u32 = (out_stride_u16 / 2) as u32;
        let x_stride_u16 = (k_cols + 1) & !1;

        let mut exp_packed = vec![vec![0u8; m_rows * (k_cols / 2)]; num_experts];
        let mut exp_scales = vec![vec![0u8; m_rows * (k_cols / 16)]; num_experts];
        let exp_s2_bits: [u32; 4] = [0x38E4_9249, 0x38E3_0C31, 0x3893_0C31, 0x38C0_0000];

        for e in 0..num_experts {
            for r in 0..m_rows {
                for c in 0..(k_cols / 2) {
                    exp_packed[e][r * (k_cols / 2) + c] =
                        (((e * 37 + r * 13 + c * 7) & 0xF) as u8)
                        | ((((e * 19 + r * 29 + c * 11) & 0xF) as u8) << 4);
                }
                for g in 0..(k_cols / 16) {
                    let sb = match (e + r + g) % 9 {
                        0 => 0x00u8,
                        1 => 0x03u8,
                        2 => 0x58u8,
                        3 => 0x20u8,
                        _ => 0x38u8 + (((e * 3 + r + g * 5) % 12) as u8),
                    };
                    exp_scales[e][r * (k_cols / 16) + g] = sb;
                }
            }
        }
        let exp_inputs: Vec<Nvfp4ExpertRawInput<'_>> = (0..num_experts)
            .map(|e| Nvfp4ExpertRawInput {
                weight_packed_u8: &exp_packed[e],
                weight_scale_u8: &exp_scales[e],
                global_scale_raw_f32_bits: Some(exp_s2_bits[e]),
            })
            .collect();
        let enc_moe =
            encode_nvfp4_e2m1_delta4_moe_3d_slab(&exp_inputs, m_rows, k_cols, true).expect("enc moe");
        let b1_bytes: &[u8] = bytemuck::cast_slice(&enc_moe.weight_buf1_u32);
        let b2_bytes: &[u8] = bytemuck::cast_slice(&enc_moe.weight_buf2_u32);
        let b1_hdr = Buffer1Header::parse_bytes(b1_bytes).expect("b1 hdr");
        let b2_hdr = Buffer2Header::parse_bytes(b2_bytes).expect("b2 hdr");
        let subhdr =
            Nvfp4Moe3dSubheader::from_buf1_words(&enc_moe.weight_buf1_u32).expect("subhdr");
        let w1_dev = Arc::new(ctx.alloc_and_upload_device(b1_bytes).expect("w1"));
        let w2_dev = Arc::new(ctx.alloc_and_upload_device(b2_bytes).expect("w2"));
        register_nvfp4_moe_subheader(w1_dev.raw_buffer(), subhdr);
        let slab = LoadedNextGenWeight {
            logical_name: "test.nvfp4.moe3d.n1".to_string(),
            format_id: FormatId::Nvfp4E2M1Delta4Scales,
            orig_dtype: "NVFP4".to_string(),
            orig_shape: vec![num_experts, m_rows, k_cols],
            buf1_header: Some(b1_hdr),
            buf2_header: Some(b2_hdr),
            weight_buf1: w1_dev.clone(),
            weight_buf2: Some(w2_dev.clone()),
            column_shift_buf: None,
            paired_perm_group: None,
        };
        let w1_words: [u32; 16] = bytemuck::cast(b1_hdr);
        let w2_words: [u32; 6] = bytemuck::cast(b2_hdr);

        // Single-token MoE routing across 4 distinct experts (`n_input_tokens == 1`, `n_assignments == 4`).
        let mut x_bf16 = vec![0u16; x_stride_u16];
        for c in 0..k_cols {
            x_bf16[c] = match (c * 3) % 11 {
                0 => 0x0000u16,
                1 => 0x3985u16, // delta ~8 (B1)
                2 => 0x3307u16, // delta ~18 (deep)
                3 => 0x0003u16, // subnormal BF16 (cold)
                _ => {
                    let s = if (c & 1) != 0 { 0x8000u16 } else { 0u16 };
                    let e = 124u16 + (((c * 5) % 4) as u16);
                    let m = ((c * 23) & 0x7F) as u16;
                    s | (e << 7) | m
                }
            };
        }
        let assignments: &[(u32, u32)] = &[(0, 2), (0, 0), (0, 3), (0, 1)];
        let aux_words: Vec<u32> = assignments.iter().flat_map(|&(t, e)| [t, e]).collect();
        let x_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_bf16)).expect("x");
        let aux_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&aux_words)).expect("aux");
        let out_dev = ctx.allocator.alloc_device_buffer(assignments.len() * out_stride_u16 * 2).expect("out");
        let mut scratch = MatrixDispatchScratch::allocate(&ctx, assignments.len() as u32, k_cols as u32, m_rows as u32).expect("scratch");

        // 1. `moe_nvfp4_gemv_3d_exact_n1_sdot` (via `record_nvfp4_moe_3d` inline-BF16 N=1 route) vs pure-integer oracle.
        let mut rec = ctx.begin_recording(true).expect("rec exact n1");
        record_nvfp4_moe_3d(
            &ctx, &mut rec, &mut scratch, &slab,
            BufferBinding::whole(&x_dev), BufferBinding::whole(&aux_dev), 0,
            BufferBinding::whole(&out_dev), 1, assignments.len() as u32,
            NextGenDtype::Bf16, true,
        ).expect("record moe exact n1");
        let g = rec.finish().expect("fin exact n1");
        ctx.submit_and_wait(&g).expect("sub exact n1");
        let raw_exact = ctx.download_from_device(&out_dev, 0, assignments.len() * out_stride_u16 * 2).expect("dl exact");
        let got_exact: &[u16] = bytemuck::cast_slice(&raw_exact);
        for (ai, &(_tok, eid)) in assignments.iter().enumerate() {
            for r in 0..m_rows {
                let wp = &exp_packed[eid as usize][r * (k_cols / 2)..(r + 1) * (k_cols / 2)];
                let ws = &exp_scales[eid as usize][r * (k_cols / 16)..(r + 1) * (k_cols / 16)];
                let oracle = exact_nvfp4_dot_bf16_rne(wp, ws, exp_s2_bits[eid as usize], &x_bf16[..k_cols], k_cols);
                let got = got_exact[ai * out_stride_u16 + r];
                assert_eq!(got, oracle, "moe_nvfp4_gemv_3d_exact_n1_sdot mismatch ai={ai} e={eid} r={r}: got=0x{got:04X} exp=0x{oracle:04X}");
            }
        }

        // 2. Verify zero-scale * +Inf -> NaN on `moe_nvfp4_gemv_3d_exact_n1_sdot`.
        let mut x_inf = x_bf16.clone();
        x_inf[0] = 0x7F80u16; // +Inf at col 0 (group 0 has scale_byte == 0x00 on row 0, expert 0!)
        let x_inf_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_inf)).expect("x_inf");
        let aux_e0 = ctx.alloc_and_upload_device(bytemuck::cast_slice(&[0u32, 0u32])).expect("aux_e0");
        let mut rec_nf = ctx.begin_recording(true).expect("rec nf");
        record_nvfp4_moe_3d(
            &ctx, &mut rec_nf, &mut scratch, &slab,
            BufferBinding::whole(&x_inf_dev), BufferBinding::whole(&aux_e0), 0,
            BufferBinding::whole(&out_dev), 1, 1,
            NextGenDtype::Bf16, true,
        ).expect("record nf");
        let g_nf = rec_nf.finish().expect("fin nf");
        ctx.submit_and_wait(&g_nf).expect("sub nf");
        let raw_nf = ctx.download_from_device(&out_dev, 0, 2).expect("dl nf");
        let nf_u16 = u16::from_le_bytes([raw_nf[0], raw_nf[1]]);
        assert_eq!(nf_u16 & 0x7F80, 0x7F80, "expected NaN for 0*Inf, got 0x{nf_u16:04X}");
        assert_ne!(nf_u16 & 0x007F, 0, "expected NaN mantissa for 0*Inf, got 0x{nf_u16:04X}");

        // 3. Cross-check `moe_nvfp4_gemv_3d_draft_n1_sdot` against per-expert 2D `gemv_nvfp4_draft_inline_bf16_e2m1_delta4_sdot`
        //    AND cross-check Stage-A `gemv_nvfp4_draft_stage_a_e2m1_delta4_sdot` against `_swar` across all experts.
        let wg_x = clamp_subtractive_wg_size(&ctx, 128);
        let moe_draft_pipe = ctx.load_pipeline("moe_nvfp4_gemv_3d_draft_n1_sdot", NextGenLayoutKind::LayoutB, Some(wg_x)).expect("moe draft pipe");
        let moe_draft_pc: MatrixPushConstants = bytemuck::cast(Nvfp4Delta4PushConstants {
            m: m_rows as u32,
            n: assignments.len() as u32,
            k: k_cols as u32,
            num_blk64,
            flags: pack_nvfp4_flags(NextGenDtype::Bf16),
            split_k_slices: 1,
            split_k_tiles_per_slice: num_blk64,
            num_experts_or_survivors: subhdr.num_experts,
            buf1_tiles_data_u32: w1_words[6],
            wide_scale_bitmap_u32: w1_words[7],
            wide_scale_table_u32: w1_words[8],
            wide_scale_exception_count: w1_words[9],
            buf2_tiles_data_u32: w2_words[4],
            weight_global_scale_inv_f32_bits: w1_words[11],
            act_b1_or_rem_u32: 0,
            act_x_t_u32: 0,
            out_row_stride_u32,
            bias_word_offset: 0,
            activation_pair_index: 0,
            moe_expert_desc_u32: subhdr.expert_effective_global_scale_word_off,
            num_m_tiles,
            recip_num_blk64_mul: 0,
            recip_num_blk64_shift: 0,
            nvfp4_header_flags: w1_words[5],
            funnel_norms_word_off: 0,
            aux_word_offset: 0,
            token_offset: 0,
            group_k_blocks: 1,
        });
        let mut rec_md = ctx.begin_recording(true).expect("rec md");
        rec_md.dispatch(
            &moe_draft_pipe,
            &[
                BufferBinding::whole(&w1_dev),
                ctx.dummy_binding(),
                BufferBinding::whole(&x_dev),
                ctx.dummy_binding(),
                BufferBinding::whole(&out_dev),
                BufferBinding::whole(&aux_dev),
            ],
            &moe_draft_pc,
            num_m_tiles,
            1,
            assignments.len() as u32,
        ).expect("dispatch md");
        let g_md = rec_md.finish().expect("fin md");
        ctx.submit_and_wait(&g_md).expect("sub md");
        let raw_md = ctx.download_from_device(&out_dev, 0, assignments.len() * out_stride_u16 * 2).expect("dl md");
        let got_md: &[u16] = bytemuck::cast_slice(&raw_md);

        // Compare against 2D `gemv_nvfp4_draft_inline_bf16_e2m1_delta4_sdot`, `gemv_nvfp4_draft_stage_a_e2m1_delta4_sdot`, and `_swar`.
        let draft_sdot_pipe = ctx.load_pipeline("gemv_nvfp4_draft_stage_a_e2m1_delta4_sdot", NextGenLayoutKind::LayoutB, Some(wg_x)).expect("draft sdot pipe");
        let draft_swar_pipe = ctx.load_pipeline("gemv_nvfp4_draft_e2m1_delta4_core13", NextGenLayoutKind::LayoutB, Some(wg_x)).expect("draft swar pipe");
        let out_2d_sdot = ctx.allocator.alloc_device_buffer(out_stride_u16 * 2).expect("out 2d sdot");
        let out_2d_swar = ctx.allocator.alloc_device_buffer(out_stride_u16 * 2).expect("out 2d swar");
        let out_2d_inline = ctx.allocator.alloc_device_buffer(out_stride_u16 * 2).expect("out 2d inline");
        let draft_inline_pipe = ctx.load_pipeline("gemv_nvfp4_draft_inline_bf16_e2m1_delta4_sdot", NextGenLayoutKind::LayoutB, Some(wg_x)).expect("draft inline pipe");

        for (ai, &(_tok, eid)) in assignments.iter().enumerate() {
            let enc_e = encode_nvfp4_e2m1_delta4_tensor_with_scale_mode(
                &exp_packed[eid as usize], &exp_scales[eid as usize], m_rows, k_cols, Some(exp_s2_bits[eid as usize]), true,
            ).expect("enc e");
            let eb1_bytes: &[u8] = bytemuck::cast_slice(&enc_e.weight_buf1_u32);
            let eb1_hdr = Buffer1Header::parse_bytes(eb1_bytes).expect("e h1");
            let ew1: [u32; 16] = bytemuck::cast(eb1_hdr);
            let eb1_dev = ctx.alloc_and_upload_device(eb1_bytes).expect("e w1");

            let mut rec_d = ctx.begin_recording(true).expect("rec d");
            let (b1_off, xt_off) = record_stage_a_bf16(&ctx, &mut rec_d, &mut scratch, BufferBinding::whole(&x_dev), None, 1, k_cols as u32, false, false).expect("stage a");
            let pc_2d: MatrixPushConstants = bytemuck::cast(Nvfp4Delta4PushConstants {
                m: m_rows as u32,
                n: 1,
                k: k_cols as u32,
                num_blk64,
                flags: pack_nvfp4_flags(NextGenDtype::Bf16),
                split_k_slices: 1,
                split_k_tiles_per_slice: num_blk64,
                num_experts_or_survivors: 1,
                buf1_tiles_data_u32: ew1[6],
                wide_scale_bitmap_u32: ew1[7],
                wide_scale_table_u32: ew1[8],
                wide_scale_exception_count: ew1[9],
                buf2_tiles_data_u32: 6,
                weight_global_scale_inv_f32_bits: ew1[11],
                act_b1_or_rem_u32: b1_off,
                act_x_t_u32: xt_off,
                out_row_stride_u32,
                bias_word_offset: 0,
                activation_pair_index: 0,
                moe_expert_desc_u32: 0,
                num_m_tiles,
                recip_num_blk64_mul: 0,
                recip_num_blk64_shift: 0,
                nvfp4_header_flags: ew1[5],
                funnel_norms_word_off: 0,
                aux_word_offset: 0,
                token_offset: 0,
                group_k_blocks: 1,
            });
            rec_d.dispatch(
                &draft_sdot_pipe,
                &[BufferBinding::whole(&eb1_dev), ctx.dummy_binding(), BufferBinding::whole(&scratch.sliced_act_buf), ctx.dummy_binding(), BufferBinding::whole(&out_2d_sdot), ctx.dummy_binding()],
                &pc_2d, num_m_tiles, 1, 1,
            ).expect("disp sdot");
            rec_d.dispatch(
                &draft_swar_pipe,
                &[BufferBinding::whole(&eb1_dev), ctx.dummy_binding(), BufferBinding::whole(&scratch.sliced_act_buf), ctx.dummy_binding(), BufferBinding::whole(&out_2d_swar), ctx.dummy_binding()],
                &pc_2d, num_m_tiles, 1, 1,
            ).expect("disp swar");
            rec_d.dispatch(
                &draft_inline_pipe,
                &[BufferBinding::whole(&eb1_dev), ctx.dummy_binding(), BufferBinding::whole(&x_dev), ctx.dummy_binding(), BufferBinding::whole(&out_2d_inline), ctx.dummy_binding()],
                &pc_2d, num_m_tiles, 1, 1,
            ).expect("disp inline");
            let gd = rec_d.finish().expect("fin d");
            ctx.submit_and_wait(&gd).expect("sub d");
            let d_sdot_raw = ctx.download_from_device(&out_2d_sdot, 0, out_stride_u16 * 2).expect("dl sdot");
            let d_swar_raw = ctx.download_from_device(&out_2d_swar, 0, out_stride_u16 * 2).expect("dl swar");
            let d_in_raw = ctx.download_from_device(&out_2d_inline, 0, out_stride_u16 * 2).expect("dl inline");
            let sdot_u16: &[u16] = bytemuck::cast_slice(&d_sdot_raw);
            let swar_u16: &[u16] = bytemuck::cast_slice(&d_swar_raw);
            let in_u16: &[u16] = bytemuck::cast_slice(&d_in_raw);
            for r in 0..m_rows {
                assert_eq!(sdot_u16[r], swar_u16[r], "draft_sdot != draft_swar e={eid} r={r}: 0x{:04X} vs 0x{:04X}", sdot_u16[r], swar_u16[r]);
                assert_eq!(got_md[ai * out_stride_u16 + r], in_u16[r], "moe_draft_n1 != draft_inline e={eid} r={r}: 0x{:04X} vs 0x{:04X}", got_md[ai * out_stride_u16 + r], in_u16[r]);
            }
        }
    }

    /// Pure-integer Draft `BFP30` merge mirroring `draft_bfp30_merge.glsl` (`0` float ops).
    fn draft_bfp30_merge_int(acc_m: &mut i32, acc_e: &mut i32, add_m: i32, add_e: i32) {
        let term_e = if add_m != 0 { add_e } else { *acc_e };
        let cur_e = if *acc_m != 0 { *acc_e } else { term_e };
        let merged_e = cur_e.max(term_e);
        let sh_a = merged_e - cur_e;
        let sh_t = merged_e - term_e;
        let aligned_a = if sh_a >= 31 { 0 } else { *acc_m >> sh_a };
        let aligned_t = if sh_t >= 31 { 0 } else { add_m >> sh_t };
        let sum = aligned_a.wrapping_add(aligned_t);
        let ovf = ((sum.unsigned_abs()) >> 30) as i32;
        *acc_m = sum >> ovf;
        *acc_e = merged_e + ovf;
    }

    /// Pure-integer `draft_bfp30 * f32_scale -> BF16` RNE mirroring `nvfp4_draft_bfp30_scaled_to_bf16`.
    fn draft_bfp30_scaled_to_bf16_int(mant: i32, mut exp2_val: i32, scale_f32_bits: u32) -> u16 {
        if mant == 0 {
            return 0;
        }
        let mut neg = u32::from(mant < 0);
        let mut mag = mant.unsigned_abs();
        if scale_f32_bits != 0x3F80_0000 {
            let s_sign = scale_f32_bits >> 31;
            let s_exp = (scale_f32_bits >> 23) & 0xFF;
            let s_mant = scale_f32_bits & 0x007F_FFFF;
            if s_exp == 0 && s_mant == 0 {
                return 0;
            }
            let s_sig24 = if s_exp == 0 { s_mant } else { 0x0080_0000 | s_mant };
            let s_e2 = if s_exp == 0 { -149 } else { (s_exp as i32) - 150 };
            let prod = u64::from(mag) * u64::from(s_sig24);
            let p_hi = (prod >> 32) as u32;
            let p_lo = prod as u32;
            neg ^= s_sign;
            if p_hi != 0 {
                let msb_h = 31 - p_hi.leading_zeros();
                let shr = msb_h + 2;
                mag = (p_lo >> shr) | (p_hi << (32 - shr));
                exp2_val += s_e2 + (shr as i32);
            } else {
                mag = p_lo;
                exp2_val += s_e2;
            }
        }
        if mag == 0 {
            return 0;
        }
        let msb = (31 - mag.leading_zeros()) as i32;
        let mut biased_exp = exp2_val + msb + 127;
        if biased_exp >= 255 {
            return ((neg << 15) | 0x7F80) as u16;
        }
        if biased_exp <= 0 {
            return (neg << 15) as u16;
        }
        let mut sig8 = if msb > 7 {
            let sh = (msb - 7) as u32;
            let trunc = mag >> sh;
            let rem = mag & ((1u32 << sh) - 1);
            let half = 1u32 << (sh - 1);
            let inc = u32::from(rem > half || (rem == half && (trunc & 1) != 0));
            trunc + inc
        } else {
            mag << ((7 - msb) as u32)
        };
        if sig8 >= 256 {
            sig8 >>= 1;
            biased_exp += 1;
            if biased_exp >= 255 {
                return ((neg << 15) | 0x7F80) as u16;
            }
        }
        ((neg << 15) | ((biased_exp as u32) << 7) | (sig8 & 0x7F)) as u16
    }

    /// Pure-integer Draft NVFP4 dot product matching `gemv_nvfp4_draft_inline_bf16_e2m1_delta4_sdot.comp`
    /// for a given `num_k_slots` (`wg_x / 32`).
    fn draft_nvfp4_dot_bf16_rne_int(
        w_packed: &[u8],
        w_scales: &[u8],
        inv_s2_bits: u32,
        x_bf16: &[u16],
        k_cols: usize,
        num_k_slots: usize,
    ) -> u16 {
        let num_blk64 = k_cols / 64;
        let mut slot_m = vec![0i32; num_k_slots];
        let mut slot_e = vec![0i32; num_k_slots];
        for slot in 0..num_k_slots {
            let mut hm = [0i32; 2];
            let mut he = [0i32; 2];
            let mut blk = slot;
            while blk < num_blk64 {
                let mut act_exp = -1_000_000i32;
                for c in 0..64 {
                    let raw = x_bf16[blk * 64 + c];
                    let ef = (raw >> 7) & 0xFF;
                    if ef != 0 && ef != 0xFF {
                        let bump = i32::from((raw >> 15) == 0 && (raw & 0x7F) == 0x7F);
                        act_exp = act_exp.max((ef as i32) + bump);
                    }
                }
                if act_exp != -1_000_000 {
                    for k_half in 0..2 {
                        for g_loc in 0..2 {
                            let grp = k_half * 2 + g_loc;
                            let sbyte = w_scales[blk * 4 + grp];
                            let s_sign = (sbyte >> 7) & 1;
                            let raw_exp = (sbyte >> 3) & 0xF;
                            let mant3 = sbyte & 7;
                            let (s_sig4, s_eff_exp) = if raw_exp == 0 {
                                (mant3 as i32, 1i32)
                            } else {
                                ((8 | mant3) as i32, raw_exp as i32)
                            };
                            if s_sig4 == 0 {
                                continue;
                            }
                            let mut dot_g = 0i32;
                            for c in 0..16 {
                                let col = blk * 64 + grp * 16 + c;
                                let byte = w_packed[col / 2];
                                let nib = if (c & 1) == 0 { byte & 0xF } else { byte >> 4 };
                                let e2 = (nib >> 1) & 3;
                                let mag4 = [1i32, 5, 10, 20][e2 as usize];
                                let wq = if (nib & 8) != 0 { -mag4 } else { mag4 };
                                let raw = x_bf16[col];
                                let ef = (raw >> 7) & 0xFF;
                                let aq = if ef == 0 || ef == 0xFF {
                                    0i32
                                } else {
                                    let d = act_exp - (ef as i32);
                                    if !(0..=7).contains(&d) {
                                        0i32
                                    } else {
                                        let m = (0x80u16 | (raw & 0x7F)) as i32;
                                        let mag = m << (7 - d);
                                        let sv = if (raw & 0x8000) != 0 { -mag } else { mag };
                                        (sv + 128) >> 8
                                    }
                                };
                                dot_g += wq * aq;
                            }
                            let mut scaled_g = dot_g * s_sig4;
                            if s_sign != 0 {
                                scaled_g = -scaled_g;
                            }
                            draft_bfp30_merge_int(
                                &mut hm[k_half],
                                &mut he[k_half],
                                scaled_g,
                                s_eff_exp + act_exp - 145,
                            );
                        }
                    }
                }
                blk += num_k_slots;
            }
            let (m1, e1) = (hm[1], he[1]);
            draft_bfp30_merge_int(&mut hm[0], &mut he[0], m1, e1);
            slot_m[slot] = hm[0];
            slot_e[slot] = he[0];
        }
        let mut tot_m = slot_m[0];
        let mut tot_e = slot_e[0];
        for s in 1..num_k_slots {
            draft_bfp30_merge_int(&mut tot_m, &mut tot_e, slot_m[s], slot_e[s]);
        }
        draft_bfp30_scaled_to_bf16_int(tot_m, tot_e, inv_s2_bits)
    }

    #[test]
    fn test_l2_gpu_nvfp4_draft_inline_odd_m_multi_iter_exact() {
        let ctx = NextGenVulkanContext::new().expect("vk ctx");
        if !ctx_has_int_dot(&ctx) {
            return;
        }
        // Ragged odd-M tail tiles + multi-iteration blk64 loops (covers runtime wg_x=64 & wg_x=128)
        // where `row_valid == false` lanes previously skipped `subgroupBarrier()` via `continue;`.
        let cases: &[(usize, usize)] = &[(33, 256), (19, 320)];
        let inv_s2_bits: u32 = 0x38E4_9249;

        for &(m_rows, k_cols) in cases {
            let num_blk64 = (k_cols / 64) as u32;
            let num_m_tiles = (m_rows as u32).div_ceil(16);
            let out_stride_u16 = (m_rows + 1) & !1;
            let out_row_stride_u32 = (out_stride_u16 / 2) as u32;
            let x_stride_u16 = (k_cols + 1) & !1;

            let mut w_packed = vec![0u8; m_rows * (k_cols / 2)];
            let mut w_scales = vec![0u8; m_rows * (k_cols / 16)];
            for r in 0..m_rows {
                for c in 0..(k_cols / 2) {
                    w_packed[r * (k_cols / 2) + c] =
                        (((r * 17 + c * 9 + 3) & 0xF) as u8)
                        | ((((r * 23 + c * 5 + 1) & 0xF) as u8) << 4);
                }
                for g in 0..(k_cols / 16) {
                    // Mix zero scale, subnormal scale, wide-scale exceptions, and normal scales.
                    w_scales[r * (k_cols / 16) + g] = match (r * 3 + g) % 10 {
                        0 => 0x00u8,
                        1 => 0x03u8,
                        2 => 0x58u8,
                        3 => 0x20u8,
                        _ => 0x38u8 + (((r + g * 7) % 12) as u8),
                    };
                }
            }

            let mut x_bf16 = vec![0u16; x_stride_u16];
            for c in 0..k_cols {
                // Make blk64 #1 all-zero so `blk_nonzero` diverges across k_slots in iteration 0.
                if (64..128).contains(&c) {
                    x_bf16[c] = if (c & 1) == 0 { 0x0000 } else { 0x8000 };
                    continue;
                }
                x_bf16[c] = match (c * 5) % 13 {
                    0 => 0x0000u16,
                    1 => 0x0003u16, // subnormal BF16
                    2 => 0x3F7Fu16, // positive max mantissa (+1 bump)
                    3 => 0x8000u16, // -0.0
                    _ => {
                        let s = if (c & 1) != 0 { 0x8000u16 } else { 0u16 };
                        let e = 123u16 + (((c * 3) % 5) as u16);
                        let m = ((c * 29) & 0x7F) as u16;
                        s | (e << 7) | m
                    }
                };
            }

            let enc = encode_nvfp4_e2m1_delta4_tensor_with_scale_mode(
                &w_packed, &w_scales, m_rows, k_cols, Some(inv_s2_bits), true,
            ).expect("enc nvfp4");
            let b1_bytes: &[u8] = bytemuck::cast_slice(&enc.weight_buf1_u32);
            let b1_hdr = Buffer1Header::parse_bytes(b1_bytes).expect("b1 hdr");
            let w1_words: [u32; 16] = bytemuck::cast(b1_hdr);
            let w1_dev = ctx.alloc_and_upload_device(b1_bytes).expect("w1");
            let x_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_bf16)).expect("x");
            let out_in = ctx.allocator.alloc_device_buffer(out_stride_u16 * 2).expect("out in");
            let out_sdot = ctx.allocator.alloc_device_buffer(out_stride_u16 * 2).expect("out sdot");
            let out_swar = ctx.allocator.alloc_device_buffer(out_stride_u16 * 2).expect("out swar");
            let mut scratch = MatrixDispatchScratch::allocate(&ctx, 1, k_cols as u32, m_rows as u32).expect("scratch");

            for req_wg in [64u32, 128u32] {
                let wg_x = clamp_subtractive_wg_size(&ctx, req_wg);
                let num_k_slots = (wg_x >> 5).max(1) as usize;
                let pipe_in = ctx.load_pipeline("gemv_nvfp4_draft_inline_bf16_e2m1_delta4_sdot", NextGenLayoutKind::LayoutB, Some(wg_x)).expect("pipe in");
                let pipe_sdot = ctx.load_pipeline("gemv_nvfp4_draft_stage_a_e2m1_delta4_sdot", NextGenLayoutKind::LayoutB, Some(wg_x)).expect("pipe sdot");
                let pipe_swar = ctx.load_pipeline("gemv_nvfp4_draft_e2m1_delta4_core13", NextGenLayoutKind::LayoutB, Some(wg_x)).expect("pipe swar");

                let mut rec = ctx.begin_recording(true).expect("rec");
                let (b1_off, xt_off) = record_stage_a_bf16(
                    &ctx, &mut rec, &mut scratch, BufferBinding::whole(&x_dev), None, 1, k_cols as u32, false, false,
                ).expect("stage a");
                let pc_2d: MatrixPushConstants = bytemuck::cast(Nvfp4Delta4PushConstants {
                    m: m_rows as u32,
                    n: 1,
                    k: k_cols as u32,
                    num_blk64,
                    flags: pack_nvfp4_flags(NextGenDtype::Bf16),
                    split_k_slices: 1,
                    split_k_tiles_per_slice: num_blk64,
                    num_experts_or_survivors: 1,
                    buf1_tiles_data_u32: w1_words[6],
                    wide_scale_bitmap_u32: w1_words[7],
                    wide_scale_table_u32: w1_words[8],
                    wide_scale_exception_count: w1_words[9],
                    buf2_tiles_data_u32: 6,
                    weight_global_scale_inv_f32_bits: w1_words[11],
                    act_b1_or_rem_u32: b1_off,
                    act_x_t_u32: xt_off,
                    out_row_stride_u32,
                    bias_word_offset: 0,
                    activation_pair_index: 0,
                    moe_expert_desc_u32: 0,
                    num_m_tiles,
                    recip_num_blk64_mul: 0,
                    recip_num_blk64_shift: 0,
                    nvfp4_header_flags: w1_words[5],
                    funnel_norms_word_off: 0,
                    aux_word_offset: 0,
                    token_offset: 0,
                    group_k_blocks: 1,
                });
                rec.dispatch(
                    &pipe_in,
                    &[BufferBinding::whole(&w1_dev), ctx.dummy_binding(), BufferBinding::whole(&x_dev), ctx.dummy_binding(), BufferBinding::whole(&out_in), ctx.dummy_binding()],
                    &pc_2d, num_m_tiles, 1, 1,
                ).expect("disp in");
                rec.dispatch(
                    &pipe_sdot,
                    &[BufferBinding::whole(&w1_dev), ctx.dummy_binding(), BufferBinding::whole(&scratch.sliced_act_buf), ctx.dummy_binding(), BufferBinding::whole(&out_sdot), ctx.dummy_binding()],
                    &pc_2d, num_m_tiles, 1, 1,
                ).expect("disp sdot");
                rec.dispatch(
                    &pipe_swar,
                    &[BufferBinding::whole(&w1_dev), ctx.dummy_binding(), BufferBinding::whole(&scratch.sliced_act_buf), ctx.dummy_binding(), BufferBinding::whole(&out_swar), ctx.dummy_binding()],
                    &pc_2d, num_m_tiles, 1, 1,
                ).expect("disp swar");
                let g = rec.finish().expect("fin");
                ctx.submit_and_wait(&g).expect("sub");

                let raw_in = ctx.download_from_device(&out_in, 0, out_stride_u16 * 2).expect("dl in");
                let raw_sdot = ctx.download_from_device(&out_sdot, 0, out_stride_u16 * 2).expect("dl sdot");
                let raw_swar = ctx.download_from_device(&out_swar, 0, out_stride_u16 * 2).expect("dl swar");
                let got_in: &[u16] = bytemuck::cast_slice(&raw_in);
                let got_sdot: &[u16] = bytemuck::cast_slice(&raw_sdot);
                let got_swar: &[u16] = bytemuck::cast_slice(&raw_swar);

                for r in 0..m_rows {
                    let wp = &w_packed[r * (k_cols / 2)..(r + 1) * (k_cols / 2)];
                    let ws = &w_scales[r * (k_cols / 16)..(r + 1) * (k_cols / 16)];
                    let oracle = draft_nvfp4_dot_bf16_rne_int(
                        wp, ws, inv_s2_bits, &x_bf16[..k_cols], k_cols, num_k_slots,
                    );
                    assert_eq!(got_in[r], oracle, "draft_inline != oracle M={m_rows} K={k_cols} wg={wg_x} r={r}: 0x{:04X} vs 0x{oracle:04X}", got_in[r]);
                    assert_eq!(got_in[r], got_sdot[r], "draft_inline != sdot M={m_rows} K={k_cols} wg={wg_x} r={r}");
                    assert_eq!(got_in[r], got_swar[r], "draft_inline != swar M={m_rows} K={k_cols} wg={wg_x} r={r}");
                }
            }
        }
    }
}

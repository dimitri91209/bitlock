// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Runtime dispatcher for `FormatId::GptqInt4SplitThreeBitCore = 13`
//! (`engine/src/next_gen_runtime/gptq_int4_split_three_bit_core/mod.rs`).
//!
//! Dispatches:
//! - Mode-A Draft (`N = 1`, `is_mode_a_draft = true`):
//!   * Stage A: `stage_a_gptq_int4_activation_preslice_bf16_draft_core13` (gathers `col_perm_u16`, emits `int8` + `sum_lo32`/`sum_hi32`)
//!   * GEMV: `gemv_gptq_int4_draft_sdot` (`Tier B` `OpSDot`) or `gemv_gptq_int4_draft_core13` (`Tier C` SWAR)
//!     reading ONLY Buffer 1 (`3.125 bpw`, `25%` less VRAM traffic than raw GPTQ!).
//! - Exact Verify / Direct (`N >= 1`, `is_mode_a_draft = false`):
//!   * Stage A: `stage_a_gptq_int4_activation_preslice_bf16_verify_core13` (gathers `col_perm_u16`, emits exact `A0|A1` + `deep_bf16`)
//!   * GEMM:
//!     - `N >= 2` with `CoopMat` (`Tier A`): `gemm_gptq_int4_verify_coop` (universal `SpecId 0..5`)
//!     - `N == 1` or `Tier B` (`OpSDot`): `gemm_gptq_int4_verify_sdot`
//!     - `Tier C` (`Core-1.3` SWAR): `gemm_gptq_int4_verify_core13`
//! - Sibling sharing (`{Q, K, V}` and `{Gate, Up}`): runs Stage A ONCE when siblings share the same
//!   `col_perm` (100% of `tinyllama_1_1b_gptq_int4` layers!) and overlaps all sibling projections before
//!   a single compute barrier.
//!
//! Used by: `crate::next_gen_runtime::{dispatch_matrix, transformer_runner}`.
//! Calls: `crate::next_gen_runtime::{abi, buffer_arena, dispatch_matrix, vulkan_context}`.

pub mod moe_dispatch;
pub use moe_dispatch::{
    can_use_gptq_int4_moe_3d, lookup_gptq_moe_subheader, record_gptq_int4_moe_3d,
    record_gptq_int4_moe_3d_draft, record_gptq_int4_moe_3d_pair, register_gptq_moe_subheader,
};

#[cfg(test)]
mod tests;

use crate::backends::vulkan::loader::VkBuffer;
use crate::next_gen_codec::binary_format::ABSENT_WORD_OFF;
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

static GPTQ_HEADER_REGISTRY: OnceLock<
    RwLock<HashMap<u64, (GptqInt4SplitCoreBuffer1Header, GptqInt4SplitCoreBuffer2Header)>>,
> = OnceLock::new();

/// Register parsed load-time GPTQ Buffer 1 & Buffer 2 headers keyed by `weight_buf1`'s `VkBuffer` handle.
pub fn register_gptq_headers(
    buf1_handle: VkBuffer,
    h1: GptqInt4SplitCoreBuffer1Header,
    h2: GptqInt4SplitCoreBuffer2Header,
) {
    let map = GPTQ_HEADER_REGISTRY.get_or_init(|| RwLock::new(HashMap::new()));
    if let Ok(mut guard) = map.write() {
        guard.insert(buf1_handle as u64, (h1, h2));
    }
}

fn lookup_gptq_headers(
    weight: &LoadedNextGenWeight,
) -> Result<(GptqInt4SplitCoreBuffer1Header, GptqInt4SplitCoreBuffer2Header), String> {
    let map = GPTQ_HEADER_REGISTRY.get_or_init(|| RwLock::new(HashMap::new()));
    let guard = map
        .read()
        .map_err(|_| "GPTQ header registry poisoned".to_string())?;
    guard
        .get(&(weight.weight_buf1.raw_buffer() as u64))
        .copied()
        .ok_or_else(|| format!("missing registered GPTQ headers for {}", weight.logical_name))
}
use crate::next_gen_codec::gptq_int4_split_three_bit_core::{
    GptqInt4SplitCoreBuffer1Header, GptqInt4SplitCoreBuffer2Header,
    GPTQ_BUF1_FLAG_HAS_GIDX_PERM, GPTQ_BUF1_FLAG_HAS_NONZERO_BIAS, GPTQ_BUF1_FLAG_QZEROS_PLUS_ONE,
    GPTQ_BUF1_FLAG_UNIFORM_QZEROS,
};
use crate::next_gen_runtime::abi::{
    NextGenDtype, NextGenLayoutKind, NEXTGEN_STORAGE_FLAG_COOP_MAT,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::{ctx_has_int_dot, MatrixDispatchScratch};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};
use bytemuck::{Pod, Zeroable};

/// Stage A Draft stride in `u32` words per `(tok, blk64)` (`80 B`).
pub const GPTQ_DRAFT_ACT_BLK_STRIDE_U32: u32 = 20;
/// Stage A Verify stride in `u32` words per `(tok, blk64)` (`400 B`).
pub const GPTQ_VERIFY_ACT_BLK_STRIDE_U32: u32 = 100;

/// Push-constant flags matching `gptq_int4_split_core_abi.glsl`.
pub const GPTQ_PC_FLAG_UNIFORM_QZEROS: u32 = 1 << 8;
pub const GPTQ_PC_FLAG_HAS_NONZERO_BIAS: u32 = 1 << 9;
pub const GPTQ_PC_FLAG_HAS_COL_PERM: u32 = 1 << 10;
pub const GPTQ_PC_FLAG_QZEROS_PLUS_ONE: u32 = 1 << 11;
pub const GPTQ_PC_FLAG_IS_SPLIT_K_PASS1: u32 = 1 << 12;
pub const GPTQ_PC_FLAG_IS_DRAFT_MODE: u32 = 1 << 13;
pub const GPTQ_PC_FLAG_IS_MOE_3D: u32 = 1 << 14;
pub const GPTQ_PC_FLAG_KULISCH_SLOT_1: u32 = 1 << 29;

/// Pure CU-scaled workgroup-size selector for `GPTQ INT4` Draft (`N = 1`, `2 * CUs` threshold).
/// Exact parity at `cus = 64`: `num_m_tiles >= 128 -> 64`, `< 128 -> 128`.
#[inline]
pub(crate) fn select_gptq_draft_lx_for_cus(cus: u32, num_m_tiles: u32) -> u32 {
    if num_m_tiles >= cus.max(1).saturating_mul(2) {
        64u32
    } else {
        128u32
    }
}

/// Pure CU-scaled workgroup-size selector for `GPTQ INT4` Exact `N = 1` & Verify `N <= 16`
/// (`4 * CUs` threshold). Exact parity at `cus = 64`: `num_m_tiles >= 256 -> 64`, `< 256 -> 128`.
#[inline]
pub(crate) fn select_gptq_verify_lx_for_cus(cus: u32, num_m_tiles: u32) -> u32 {
    if num_m_tiles >= cus.max(1).saturating_mul(4) {
        64u32
    } else {
        128u32
    }
}

/// Pure CU-scaled Split-K slice planner for `GPTQ INT4` CoopMat (`asg = 2`, `16 MiB` partials cap).
pub(crate) fn plan_gptq_splitk_slices(
    cus: u32,
    sum_gx: u32,
    num_tok_tiles: u32,
    num_blk64: u32,
    per_slice_bytes: usize,
    max_cap: usize,
) -> u32 {
    if num_blk64 < 8 || per_slice_bytes == 0 {
        return 1;
    }
    let max_by_mem = (max_cap / per_slice_bytes).min(16) as u32;
    if max_by_mem <= 1 {
        return 1;
    }
    let total_wgs = sum_gx.saturating_mul(num_tok_tiles);
    let cus = cus.max(1);
    let desired = if total_wgs <= cus && num_blk64 >= 16 {
        16u32
    } else if total_wgs <= cus.saturating_mul(2) && num_blk64 >= 16 {
        8u32
    } else if total_wgs <= cus.saturating_mul(4) && num_blk64 >= 8 {
        4u32
    } else if total_wgs <= cus.saturating_mul(6) && num_blk64 >= 8 {
        2u32
    } else {
        1u32
    };
    let capped = desired.min((num_blk64 / 4).max(1)).min(max_by_mem);
    let mut s = 1u32;
    while s.saturating_mul(2) <= capped {
        s *= 2;
    }
    s
}

/// Exact `112 B` (`28 x u32 <= 128 B`) push-constant struct matching `GptqInt4PushConstants` in GLSL.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GptqInt4PushConstants {
    pub num_rows: u32,
    pub num_tokens: u32,
    pub num_cols: u32,
    pub num_blk64: u32,

    pub flags: u32,
    pub group_size: u32,
    pub num_groups: u32,
    pub num_m_tiles: u32,

    pub uniform_zero_point: u32,
    pub core3_tiles_word_off: u32,
    pub scales_fp16_word_off: u32,
    pub qzeros_word_off: u32,

    pub col_perm_word_off: u32,
    pub bias_fp16_word_off: u32,
    pub tile_esc_dir_word_off: u32,
    pub esc_stream_word_off: u32,

    pub split_k_slices: u32,
    pub split_k_tiles_per_slice: u32,
    pub in_row_stride_u32: u32,
    pub out_row_stride_u32: u32,

    pub token_offset: u32,
    pub act_block_stride_u32: u32,

    pub num_experts_or_groups: u32,
    pub tiles_per_expert: u32,
    pub scales_per_expert_u32: u32,
    pub qzeros_per_expert_u32: u32,
    pub esc_dir_per_expert_u32: u32,
    pub aux_word_offset: u32,
}

fn build_gptq_pc(
    h1: &GptqInt4SplitCoreBuffer1Header,
    h2: &GptqInt4SplitCoreBuffer2Header,
    num_tokens: u32,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
    in_row_stride_u32: u32,
    out_row_stride_u32: u32,
    token_offset: u32,
    is_mode_a_draft: bool,
    uses_external_col_perm: bool,
) -> GptqInt4PushConstants {
    let mut flags = (out_dtype.as_u32() & 0xF) | ((act_dtype.as_u32() & 0xF) << 4);
    if (h1.flags & GPTQ_BUF1_FLAG_UNIFORM_QZEROS) != 0 {
        flags |= GPTQ_PC_FLAG_UNIFORM_QZEROS;
    }
    if (h1.flags & GPTQ_BUF1_FLAG_HAS_NONZERO_BIAS) != 0 {
        flags |= GPTQ_PC_FLAG_HAS_NONZERO_BIAS;
    }
    if (h1.flags & GPTQ_BUF1_FLAG_HAS_GIDX_PERM) != 0 {
        flags |= GPTQ_PC_FLAG_HAS_COL_PERM;
    }
    if (h1.flags & GPTQ_BUF1_FLAG_QZEROS_PLUS_ONE) != 0 {
        flags |= GPTQ_PC_FLAG_QZEROS_PLUS_ONE;
    }
    if is_mode_a_draft {
        flags |= GPTQ_PC_FLAG_IS_DRAFT_MODE;
    }
    let col_perm_word_off = if uses_external_col_perm {
        0
    } else if h1.col_perm_u16_word_off != ABSENT_WORD_OFF {
        h1.col_perm_u16_word_off
    } else {
        0
    };
    GptqInt4PushConstants {
        num_rows: h1.num_rows,
        num_tokens,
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
        col_perm_word_off,
        bias_fp16_word_off: h1.bias_fp16_word_off,
        tile_esc_dir_word_off: h2.tile_esc_dir_word_off,
        esc_stream_word_off: h2.esc_stream_word_off,
        split_k_slices: 1,
        split_k_tiles_per_slice: h1.num_blk64,
        in_row_stride_u32,
        out_row_stride_u32,
        token_offset,
        act_block_stride_u32: if is_mode_a_draft {
            GPTQ_DRAFT_ACT_BLK_STRIDE_U32
        } else {
            GPTQ_VERIFY_ACT_BLK_STRIDE_U32
        },
        num_experts_or_groups: 1,
        tiles_per_expert: h1.num_m_tiles * h1.num_blk64,
        scales_per_expert_u32: 0,
        qzeros_per_expert_u32: 0,
        esc_dir_per_expert_u32: 0,
        aux_word_offset: 0,
    }
}

/// Record Stage A (`act_preslice_gptq_int4_bf16_{draft,verify}`) + compute barrier.
fn record_gptq_stage_a(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    weight: &LoadedNextGenWeight,
    input_act: BufferBinding,
    scratch: &MatrixDispatchScratch,
    pc: &GptqInt4PushConstants,
    is_mode_a_draft: bool,
) -> Result<(), String> {
    let stage_a_shader = if is_mode_a_draft {
        "stage_a_gptq_int4_activation_preslice_bf16_draft_core13"
    } else {
        "stage_a_gptq_int4_activation_preslice_bf16_verify_core13"
    };
    let pipe = ctx.load_pipeline(stage_a_shader, NextGenLayoutKind::LayoutA, Some(64))?;
    let col_perm_binding = if let Some(ref ext) = weight.column_shift_buf {
        BufferBinding::whole(ext)
    } else {
        BufferBinding::whole(&weight.weight_buf1)
    };
    let bindings = [
        input_act,
        col_perm_binding,
        BufferBinding::whole(&scratch.sliced_act_buf),
        ctx.dummy_binding(),
    ];
    rec.dispatch_raw_pc(
        &pipe,
        &bindings,
        bytemuck::bytes_of(pc),
        pc.num_blk64,
        pc.num_tokens,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Deferred cold-Kulisch indirect dispatch descriptor for a `GPTQ INT4` linear op.
struct PendingGptqLinearCold {
    weight_buf1: BufferBinding,
    weight_buf2: BufferBinding,
    output_buf: BufferBinding,
    dispatch_pc: GptqInt4PushConstants,
    lease: crate::next_gen_runtime::dispatch_matrix::KulischLaneLease,
}

/// Deferred Split-K Pass-2 epilogue + cold-Kulisch descriptor for a `GPTQ INT4` linear op.
struct PendingGptqLinearSplitk {
    partials_binding: BufferBinding,
    bias_binding: BufferBinding,
    output_buf: BufferBinding,
    ep_pc: GptqInt4PushConstants,
    cold: PendingGptqLinearCold,
}

enum GptqMatrixProducerResult {
    None,
    Direct(PendingGptqLinearCold),
    SplitK(PendingGptqLinearSplitk),
}

fn record_gptq_linear_splitk_epilogue(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    ep: &PendingGptqLinearSplitk,
) -> Result<(), String> {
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
            ep.bias_binding,
            ep.output_buf,
            ep.cold.lease.producer_binding,
        ],
        bytemuck::bytes_of(&ep.ep_pc),
        ep.ep_pc.num_rows.div_ceil(ep_lx),
        ep.ep_pc.num_tokens,
        1,
    )
}

fn flush_gptq_linear_chunk(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &MatrixDispatchScratch,
    pending_splitk: &mut Vec<PendingGptqLinearSplitk>,
    pending_direct: &mut Vec<PendingGptqLinearCold>,
) -> Result<(), String> {
    if pending_splitk.is_empty() && pending_direct.is_empty() {
        return Ok(());
    }
    let mut all_cold = Vec::with_capacity(pending_splitk.len() + pending_direct.len());
    if !pending_splitk.is_empty() {
        rec.compute_barrier();
        for ep in pending_splitk.drain(..) {
            record_gptq_linear_splitk_epilogue(ctx, rec, &ep)?;
            all_cold.push(ep.cold);
        }
    }
    all_cold.append(pending_direct);
    crate::next_gen_runtime::dispatch_matrix::record_batched_kulisch_indirects(
        rec,
        &all_cold,
        true,
        |rec, item| record_gptq_matrix_cold_indirect(ctx, rec, scratch, item),
    )
}

/// Record one GPTQ INT4 matrix producer (assuming Stage A has already populated `scratch.sliced_act_buf`)
/// on `lane_index`, returning a deferred Split-K epilogue or direct cold-Kulisch descriptor when `!is_mode_a_draft`.
#[allow(clippy::too_many_arguments)]
fn record_gptq_matrix_producer(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    weight: &LoadedNextGenWeight,
    scratch: &mut MatrixDispatchScratch,
    output_buf: BufferBinding,
    pc: &GptqInt4PushConstants,
    is_mode_a_draft: bool,
    lane_index: usize,
    split_k_slices: u32,
    partials_binding: Option<BufferBinding>,
) -> Result<GptqMatrixProducerResult, String> {
    let has_int_dot = ctx_has_int_dot(ctx);
    let has_coop = (ctx.base_spec.storage_flags & NEXTGEN_STORAGE_FLAG_COOP_MAT) != 0
        && matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64);

    let lease_opt = (!is_mode_a_draft).then(|| scratch.lease_kulisch_lane(lane_index));
    let mut dispatch_pc = *pc;
    if let Some(lease) = lease_opt {
        dispatch_pc.flags |= lease.slot_flag(GPTQ_PC_FLAG_KULISCH_SLOT_1);
    }

    let weight_buf1 = BufferBinding::whole(&weight.weight_buf1);
    let w2_binding = match weight.weight_buf2 {
        Some(ref b2) => BufferBinding::whole(b2),
        None => ctx.dummy_binding(),
    };
    let kulisch_binding =
        lease_opt.map_or_else(|| ctx.dummy_binding(), |lease| lease.producer_binding);
    let bindings = [
        weight_buf1,
        w2_binding,
        BufferBinding::whole(&scratch.sliced_act_buf),
        kulisch_binding,
        output_buf,
        ctx.dummy_binding(),
    ];

    let num_cus = ctx.estimated_compute_units().max(1);
    if is_mode_a_draft {
        let shader = if has_int_dot {
            "gemv_gptq_int4_draft_sdot"
        } else {
            "gemv_gptq_int4_draft_core13"
        };
        let target_lx = select_gptq_draft_lx_for_cus(num_cus, dispatch_pc.num_m_tiles);
        let lx = target_lx
            .min(ctx.caps.max_compute_work_group_invocations)
            .max(ctx.base_spec.subgroup_size);
        let pipe = ctx.load_pipeline(shader, NextGenLayoutKind::LayoutB, Some(lx))?;
        rec.dispatch_raw_pc(
            &pipe,
            &bindings,
            bytemuck::bytes_of(&dispatch_pc),
            dispatch_pc.num_m_tiles,
            1,
            dispatch_pc.num_tokens,
        )?;
        return Ok(GptqMatrixProducerResult::None);
    } else if dispatch_pc.num_tokens >= 2 && has_coop {
        // Universal Tier-A CoopMat (`lx = 128`, `asg = 2`, exact `6,144 B` LDS)
        let lx = 128u32
            .min(ctx.caps.max_compute_work_group_invocations)
            .max(ctx.base_spec.subgroup_size);
        let active_sg = (lx / ctx.base_spec.subgroup_size).min(2).max(1);
        let gx = dispatch_pc.num_m_tiles.div_ceil(active_sg);
        let gz = dispatch_pc.num_tokens.div_ceil(8);
        if split_k_slices > 1 {
            if let Some(partials_bind) = partials_binding {
                let tiles_per_slice = dispatch_pc.num_blk64.div_ceil(split_k_slices);
                let mut pass1_pc = *pc;
                pass1_pc.flags |= GPTQ_PC_FLAG_IS_SPLIT_K_PASS1;
                pass1_pc.split_k_slices = split_k_slices;
                pass1_pc.split_k_tiles_per_slice = tiles_per_slice;
                let pipe = ctx.load_pipeline(
                    "gemm_gptq_int4_verify_splitk_coop",
                    NextGenLayoutKind::LayoutB,
                    Some(lx),
                )?;
                let pass1_bindings = [
                    weight_buf1,
                    w2_binding,
                    BufferBinding::whole(&scratch.sliced_act_buf),
                    ctx.dummy_binding(),
                    partials_bind,
                    ctx.dummy_binding(),
                ];
                rec.dispatch_raw_pc(
                    &pipe,
                    &pass1_bindings,
                    bytemuck::bytes_of(&pass1_pc),
                    gx,
                    split_k_slices,
                    gz,
                )?;
                let mut ep_pc = dispatch_pc;
                ep_pc.split_k_slices = split_k_slices;
                ep_pc.split_k_tiles_per_slice = tiles_per_slice;
                let lease = lease_opt.expect("non-draft path always leases a kulisch lane");
                return Ok(GptqMatrixProducerResult::SplitK(PendingGptqLinearSplitk {
                    partials_binding: partials_bind,
                    bias_binding: weight_buf1,
                    output_buf,
                    ep_pc,
                    cold: PendingGptqLinearCold {
                        weight_buf1,
                        weight_buf2: w2_binding,
                        output_buf,
                        dispatch_pc,
                        lease,
                    },
                }));
            }
        }
        // Explicit non-Split-K fallback: always dispatch full `gemm_gptq_int4_verify_coop` when slices == 1.
        let pipe = ctx.load_pipeline(
            "gemm_gptq_int4_verify_coop",
            NextGenLayoutKind::LayoutB,
            Some(lx),
        )?;
        rec.dispatch_raw_pc(
            &pipe,
            &bindings,
            bytemuck::bytes_of(&dispatch_pc),
            gx,
            1,
            gz,
        )?;
    } else if dispatch_pc.num_tokens == 1 && has_int_dot {
        // Exact N = 1 Decode (Tier B OpSDot): single-token path with zero N_TILE=4 / w_exact[8] overhead.
        let target_lx = select_gptq_verify_lx_for_cus(num_cus, dispatch_pc.num_m_tiles);
        let lx = target_lx
            .min(ctx.caps.max_compute_work_group_invocations)
            .max(ctx.base_spec.subgroup_size);
        let pipe = ctx.load_pipeline(
            "gemv_gptq_int4_exact_n1_sdot",
            NextGenLayoutKind::LayoutB,
            Some(lx),
        )?;
        rec.dispatch_raw_pc(
            &pipe,
            &bindings,
            bytemuck::bytes_of(&dispatch_pc),
            dispatch_pc.num_m_tiles,
            1,
            1,
        )?;
    } else {
        // Fallback Tier B/C (N_TILE = 4 OpSDot/SWAR)
        let shader = if has_int_dot {
            "gemm_gptq_int4_verify_sdot"
        } else {
            "gemm_gptq_int4_verify_core13"
        };
        let target_lx = select_gptq_verify_lx_for_cus(num_cus, dispatch_pc.num_m_tiles);
        let lx = target_lx
            .min(ctx.caps.max_compute_work_group_invocations)
            .max(ctx.base_spec.subgroup_size);
        let pipe = ctx.load_pipeline(shader, NextGenLayoutKind::LayoutB, Some(lx))?;
        let gz = dispatch_pc.num_tokens.div_ceil(4);
        rec.dispatch_raw_pc(
            &pipe,
            &bindings,
            bytemuck::bytes_of(&dispatch_pc),
            dispatch_pc.num_m_tiles,
            1,
            gz,
        )?;
    }

    Ok(match lease_opt {
        Some(lease) => GptqMatrixProducerResult::Direct(PendingGptqLinearCold {
            weight_buf1,
            weight_buf2: w2_binding,
            output_buf,
            dispatch_pc,
            lease,
        }),
        None => GptqMatrixProducerResult::None,
    })
}

fn record_gptq_matrix_cold_indirect(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &MatrixDispatchScratch,
    pending: &PendingGptqLinearCold,
) -> Result<(), String> {
    let cold_wg = 64u32
        .min(ctx.caps.max_compute_work_group_invocations)
        .max(ctx.base_spec.subgroup_size);
    let cold_pipe = ctx.load_pipeline(
        "epilogue_gptq_int4_kulisch_cold_split_three_bit_core_core13",
        NextGenLayoutKind::LayoutD,
        Some(cold_wg),
    )?;
    let cold_bindings = [
        pending.weight_buf1,
        pending.weight_buf2,
        BufferBinding::whole(&scratch.sliced_act_buf),
        pending.output_buf,
        pending.lease.worklist_binding,
    ];
    rec.dispatch_indirect_raw_pc(
        &cold_pipe,
        &cold_bindings,
        bytemuck::bytes_of(&pending.dispatch_pc),
        pending.lease.indirect_buffer,
        pending.lease.indirect_offset,
    )
}

/// Record a single standalone GPTQ INT4 linear projection (Stage A + GEMV/GEMM + barrier).
#[allow(clippy::too_many_arguments)]
pub fn record_gptq_int4_linear(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    weight: &LoadedNextGenWeight,
    input_act: BufferBinding,
    output_buf: BufferBinding,
    scratch: &mut MatrixDispatchScratch,
    num_tokens: u32,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
    token_offset: u32,
    is_mode_a_draft: bool,
) -> Result<(), String> {
    let (h1, h2) = lookup_gptq_headers(weight)?;
    let in_row_stride_u32 = match act_dtype {
        NextGenDtype::Fp32 => h1.num_cols,
        _ => h1.num_cols.div_ceil(2),
    };
    let out_row_stride_u32 = match out_dtype {
        NextGenDtype::Fp32 => h1.num_rows,
        _ => h1.num_rows.div_ceil(2),
    };
    let pc = build_gptq_pc(
        &h1,
        &h2,
        num_tokens,
        act_dtype,
        out_dtype,
        in_row_stride_u32,
        out_row_stride_u32,
        token_offset,
        is_mode_a_draft,
        weight.column_shift_buf.is_some(),
    );
    record_gptq_stage_a(ctx, rec, weight, input_act, scratch, &pc, is_mode_a_draft)?;
    let has_coop = (ctx.base_spec.storage_flags & NEXTGEN_STORAGE_FLAG_COOP_MAT) != 0
        && matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64);
    let (split_k_slices, partials_bind) = if !is_mode_a_draft && num_tokens >= 2 && has_coop {
        let lx = 128u32
            .min(ctx.caps.max_compute_work_group_invocations)
            .max(ctx.base_spec.subgroup_size);
        let active_sg = (lx / ctx.base_spec.subgroup_size).min(2).max(1);
        let gx = h1.num_m_tiles.div_ceil(active_sg);
        let tok_tiles = num_tokens.div_ceil(8);
        let per_slice_bytes = (num_tokens as usize)
            .saturating_mul(h1.num_rows as usize)
            .saturating_mul(16);
        let partials_cap = scratch.splitk_partials_buf.byte_len;
        let slices = plan_gptq_splitk_slices(
            ctx.estimated_compute_units().max(1),
            gx,
            tok_tiles,
            h1.num_blk64,
            per_slice_bytes,
            partials_cap,
        );
        let total_bytes = per_slice_bytes.saturating_mul(slices as usize);
        if slices > 1 && total_bytes > 0 && total_bytes <= partials_cap {
            (
                slices,
                Some(BufferBinding::slice(
                    &scratch.splitk_partials_buf,
                    0,
                    total_bytes as u64,
                )),
            )
        } else {
            (1, None)
        }
    } else {
        (1, None)
    };
    match record_gptq_matrix_producer(
        ctx,
        rec,
        weight,
        scratch,
        output_buf,
        &pc,
        is_mode_a_draft,
        0,
        split_k_slices,
        partials_bind,
    )? {
        GptqMatrixProducerResult::None => {
            rec.compute_barrier();
        }
        GptqMatrixProducerResult::Direct(pending) => {
            crate::next_gen_runtime::dispatch_matrix::record_batched_kulisch_indirects(
                rec,
                &[pending],
                true,
                |rec, item| record_gptq_matrix_cold_indirect(ctx, rec, scratch, item),
            )?;
        }
        GptqMatrixProducerResult::SplitK(ep) => {
            rec.compute_barrier();
            record_gptq_linear_splitk_epilogue(ctx, rec, &ep)?;
            crate::next_gen_runtime::dispatch_matrix::record_batched_kulisch_indirects(
                rec,
                &[ep.cold],
                true,
                |rec, item| record_gptq_matrix_cold_indirect(ctx, rec, scratch, item),
            )?;
        }
    }
    Ok(())
}

/// Record a sibling group of GPTQ INT4 projections sharing the same input activation (`{Q,K,V}` or `{Gate,Up}`).
/// Runs Stage A ONCE when all siblings share the same `column_shift_buf` (`col_perm_u16`) pointer, then
/// overlaps projections in `chunks(KULISCH_COLD_LANES)` with batched Split-K epilogues and cold-Kulisch indirects.
#[allow(clippy::too_many_arguments)]
pub fn record_gptq_int4_siblings(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    siblings: &[(&LoadedNextGenWeight, BufferBinding)],
    input_act: BufferBinding,
    scratch: &mut MatrixDispatchScratch,
    num_tokens: u32,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
    token_offset: u32,
    is_mode_a_draft: bool,
) -> Result<(), String> {
    if siblings.is_empty() {
        return Ok(());
    }
    let first_perm_ptr = siblings[0]
        .0
        .column_shift_buf
        .as_ref()
        .map(|b| b.raw_buffer());
    let shared_perm = first_perm_ptr.is_some()
        && siblings
            .iter()
            .all(|(w, _)| w.column_shift_buf.as_ref().map(|b| b.raw_buffer()) == first_perm_ptr);

    if shared_perm {
        let first_w = siblings[0].0;
        let (h1_0, h2_0) = lookup_gptq_headers(first_w)?;
        let in_stride = match act_dtype {
            NextGenDtype::Fp32 => h1_0.num_cols,
            _ => h1_0.num_cols.div_ceil(2),
        };
        let stage_a_pc = build_gptq_pc(
            &h1_0,
            &h2_0,
            num_tokens,
            act_dtype,
            out_dtype,
            in_stride,
            h1_0.num_rows.div_ceil(2),
            token_offset,
            is_mode_a_draft,
            true,
        );
        record_gptq_stage_a(ctx, rec, first_w, input_act, scratch, &stage_a_pc, is_mode_a_draft)?;
        let has_coop = (ctx.base_spec.storage_flags & NEXTGEN_STORAGE_FLAG_COOP_MAT) != 0
            && matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64);
        let slice_align = (ctx.caps.min_storage_buffer_offset_alignment as usize).max(256);
        let partials_cap = scratch.splitk_partials_buf.byte_len;
        let group_slices = if !is_mode_a_draft && num_tokens >= 2 && has_coop {
            let lx = 128u32
                .min(ctx.caps.max_compute_work_group_invocations)
                .max(ctx.base_spec.subgroup_size);
            let active_sg = (lx / ctx.base_spec.subgroup_size).min(2).max(1);
            let mut sum_gx = 0u32;
            let mut sum_rows = 0usize;
            for &(w, _) in siblings {
                let (h1, _) = lookup_gptq_headers(w)?;
                sum_gx = sum_gx.saturating_add(h1.num_m_tiles.div_ceil(active_sg));
                sum_rows = sum_rows.saturating_add(h1.num_rows as usize);
            }
            let group_per_slice_bytes = (num_tokens as usize)
                .saturating_mul(sum_rows)
                .saturating_mul(16);
            plan_gptq_splitk_slices(
                ctx.estimated_compute_units().max(1),
                sum_gx,
                num_tokens.div_ceil(8),
                h1_0.num_blk64,
                group_per_slice_bytes,
                partials_cap,
            )
        } else {
            1
        };

        for chunk in siblings.chunks(crate::next_gen_runtime::dispatch_matrix::KULISCH_COLD_LANES) {
            let mut partials_cursor = 0usize;
            let mut pending_splitk: Vec<PendingGptqLinearSplitk> = Vec::with_capacity(chunk.len());
            let mut pending_direct: Vec<PendingGptqLinearCold> = Vec::with_capacity(chunk.len());
            for (lane_index, &(w, out_buf)) in chunk.iter().enumerate() {
                let (h1, h2) = lookup_gptq_headers(w)?;
                let out_stride = match out_dtype {
                    NextGenDtype::Fp32 => h1.num_rows,
                    _ => h1.num_rows.div_ceil(2),
                };
                let pc = build_gptq_pc(
                    &h1,
                    &h2,
                    num_tokens,
                    act_dtype,
                    out_dtype,
                    in_stride,
                    out_stride,
                    token_offset,
                    is_mode_a_draft,
                    true,
                );
                let mut sib_slices = if !is_mode_a_draft && num_tokens >= 2 && has_coop && group_slices > 1 {
                    group_slices.min((h1.num_blk64 / 4).max(1))
                } else {
                    1
                };
                let mut sib_partials_bind = None;
                if sib_slices > 1 {
                    let raw_bytes = (num_tokens as usize)
                        .saturating_mul(h1.num_rows as usize)
                        .saturating_mul(16)
                        .saturating_mul(sib_slices as usize);
                    let aligned_bytes = raw_bytes
                        .div_ceil(slice_align)
                        .saturating_mul(slice_align);
                    if raw_bytes > 0 && aligned_bytes <= partials_cap {
                        if partials_cursor + aligned_bytes > partials_cap {
                            flush_gptq_linear_chunk(
                                ctx,
                                rec,
                                scratch,
                                &mut pending_splitk,
                                &mut pending_direct,
                            )?;
                            partials_cursor = 0;
                        }
                        sib_partials_bind = Some(BufferBinding::slice(
                            &scratch.splitk_partials_buf,
                            partials_cursor as u64,
                            raw_bytes as u64,
                        ));
                        partials_cursor += aligned_bytes;
                    } else {
                        sib_slices = 1;
                    }
                }
                match record_gptq_matrix_producer(
                    ctx,
                    rec,
                    w,
                    scratch,
                    out_buf,
                    &pc,
                    is_mode_a_draft,
                    lane_index,
                    sib_slices,
                    sib_partials_bind,
                )? {
                    GptqMatrixProducerResult::None => {}
                    GptqMatrixProducerResult::Direct(cold) => pending_direct.push(cold),
                    GptqMatrixProducerResult::SplitK(ep) => pending_splitk.push(ep),
                }
            }
            if pending_splitk.is_empty() && pending_direct.is_empty() {
                rec.compute_barrier();
            } else {
                flush_gptq_linear_chunk(
                    ctx,
                    rec,
                    scratch,
                    &mut pending_splitk,
                    &mut pending_direct,
                )?;
            }
        }
        Ok(())
    } else {
        for &(w, out_buf) in siblings {
            record_gptq_int4_linear(
                ctx,
                rec,
                w,
                input_act,
                out_buf,
                scratch,
                num_tokens,
                act_dtype,
                out_dtype,
                token_offset,
                is_mode_a_draft,
            )?;
        }
        Ok(())
    }
}

/// Companion VRAM buffers for an unmodified base `.safetensors` GPTQ INT4 linear layer.
#[derive(Clone)]
pub struct GptqPassthroughMeta {
    pub scales: std::sync::Arc<crate::backends::vulkan::allocator::VulkanDeviceBuffer>,
    pub qzeros: Option<std::sync::Arc<crate::backends::vulkan::allocator::VulkanDeviceBuffer>>,
    pub g_idx: Option<std::sync::Arc<crate::backends::vulkan::allocator::VulkanDeviceBuffer>>,
    pub group_size: u32,
    pub num_groups: u32,
    pub uniform_zero_point: u32,
    pub qzeros_plus_one: bool,
    /// For 3D MoE passthrough: word offset inside `qzeros` where `[E, K]` `g_idx` starts (`u32::MAX` if identity).
    pub moe_gidx_word_off: u32,
}

static GPTQ_PASSTHROUGH_REGISTRY: OnceLock<RwLock<HashMap<u64, GptqPassthroughMeta>>> =
    OnceLock::new();

/// Register raw GPTQ `.safetensors` companion buffers (`scales`, `qzeros`, `g_idx`) for
/// pure-integer `FormatId::Passthrough` execution (`gemv_gptq_int4_passthrough_core13.comp`).
pub fn register_gptq_passthrough(qweight_handle: VkBuffer, meta: GptqPassthroughMeta) {
    let map = GPTQ_PASSTHROUGH_REGISTRY.get_or_init(|| RwLock::new(HashMap::new()));
    if let Ok(mut guard) = map.write() {
        guard.insert(qweight_handle as u64, meta);
    }
}

/// Return `true` when `weight` is a base `.safetensors` GPTQ INT4 `Passthrough` weight.
#[inline]
pub fn is_gptq_passthrough_weight(weight: &LoadedNextGenWeight) -> bool {
    weight.format_id == crate::next_gen_runtime::abi::FormatId::Passthrough
        && weight.orig_dtype == "GPTQ_I4"
}

/// Record pure-integer base `.safetensors` GPTQ INT4 `Passthrough` GEMV/GEMM (`0 OpTypeFloat`).
#[allow(clippy::too_many_arguments)]
pub fn record_gptq_int4_passthrough(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight: &LoadedNextGenWeight,
    input_act: BufferBinding,
    out_buf: BufferBinding,
    num_tokens: u32,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let map = GPTQ_PASSTHROUGH_REGISTRY.get_or_init(|| RwLock::new(HashMap::new()));
    let meta = map
        .read()
        .map_err(|_| "GPTQ passthrough registry poisoned".to_string())?
        .get(&(weight.weight_buf1.raw_buffer() as u64))
        .cloned()
        .ok_or_else(|| {
            format!(
                "missing GPTQ passthrough metadata for {}",
                weight.logical_name
            )
        })?;

    let num_rows = weight.orig_shape.first().copied().unwrap_or(0) as u32;
    let num_cols = weight.orig_shape.get(1).copied().unwrap_or(0) as u32;
    let num_m_tiles = num_rows.div_ceil(16);
    let in_row_stride_u32 = match act_dtype {
        NextGenDtype::Fp32 => num_cols,
        _ => num_cols.div_ceil(2),
    };
    let out_row_stride_u32 = match out_dtype {
        NextGenDtype::Fp32 => num_rows,
        _ => num_rows.div_ceil(2),
    };
    let lease = scratch.lease_kulisch_lane(0);
    let mut flags = (out_dtype.as_u32() & 0xF) | ((act_dtype.as_u32() & 0xF) << 4)
        | lease.slot_flag(GPTQ_PC_FLAG_KULISCH_SLOT_1);
    if meta.qzeros.is_none() {
        flags |= GPTQ_PC_FLAG_UNIFORM_QZEROS;
    }
    if meta.qzeros_plus_one {
        flags |= GPTQ_PC_FLAG_QZEROS_PLUS_ONE;
    }
    if meta.g_idx.is_some() {
        flags |= GPTQ_PC_FLAG_HAS_COL_PERM;
    }

    let pc = GptqInt4PushConstants {
        num_rows,
        num_tokens,
        num_cols,
        num_blk64: num_cols.div_ceil(64),
        flags,
        group_size: meta.group_size,
        num_groups: meta.num_groups,
        num_m_tiles,
        uniform_zero_point: meta.uniform_zero_point,
        in_row_stride_u32,
        out_row_stride_u32,
        ..Default::default()
    };
    let wg_x = ctx
        .caps
        .max_compute_work_group_invocations
        .min(128)
        .max(ctx.base_spec.subgroup_size);
    let pipe = ctx.load_pipeline(
        "gemv_gptq_int4_passthrough_core13",
        NextGenLayoutKind::LayoutE,
        Some(wg_x),
    )?;
    let qz_bind = meta
        .qzeros
        .as_deref()
        .map(BufferBinding::whole)
        .unwrap_or_else(|| ctx.dummy_binding());
    let gidx_bind = meta
        .g_idx
        .as_deref()
        .map(BufferBinding::whole)
        .unwrap_or_else(|| ctx.dummy_binding());
    let bindings = [
        BufferBinding::whole(&weight.weight_buf1),
        BufferBinding::whole(&meta.scales),
        input_act,
        qz_bind,
        out_buf,
        gidx_bind,
        lease.producer_binding,
    ];
    let pc_mat: crate::next_gen_runtime::abi::MatrixPushConstants = bytemuck::cast(pc);
    rec.dispatch(&pipe, &bindings, &pc_mat, num_m_tiles, 1, num_tokens)?;
    rec.compute_to_indirect_barrier();
    let cold_wg = 64u32
        .min(ctx.caps.max_compute_work_group_invocations)
        .max(ctx.base_spec.subgroup_size);
    let cold_pipe = ctx.load_pipeline(
        "epilogue_gptq_int4_kulisch_cold_passthrough_core13",
        NextGenLayoutKind::LayoutE,
        Some(cold_wg),
    )?;
    let cold_bindings = [
        BufferBinding::whole(&weight.weight_buf1),
        BufferBinding::whole(&meta.scales),
        input_act,
        qz_bind,
        out_buf,
        gidx_bind,
        lease.worklist_binding,
    ];
    rec.dispatch_indirect(
        &cold_pipe,
        &cold_bindings,
        &pc_mat,
        lease.indirect_buffer,
        lease.indirect_offset,
    )?;
    rec.compute_and_indirect_read_to_compute_barrier();
    Ok(())
}

/// Record pure-integer base `.safetensors` 3D MoE GPTQ INT4 `Passthrough` GEMM (`0 OpTypeFloat`).
#[allow(clippy::too_many_arguments)]
pub fn record_gptq_int4_moe_3d_passthrough(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    input_act: BufferBinding,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    out_buf: BufferBinding,
    n_assignments: u32,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
    emit_trailing_barrier: bool,
) -> Result<(), String> {
    let map = GPTQ_PASSTHROUGH_REGISTRY.get_or_init(|| RwLock::new(HashMap::new()));
    let meta = map
        .read()
        .map_err(|_| "GPTQ passthrough registry poisoned".to_string())?
        .get(&(weight_slab.weight_buf1.raw_buffer() as u64))
        .cloned()
        .ok_or_else(|| {
            format!(
                "missing GPTQ 3D MoE passthrough metadata for {}",
                weight_slab.logical_name
            )
        })?;

    let num_rows = weight_slab.orig_shape.get(1).copied().unwrap_or(0) as u32;
    let num_cols = weight_slab.orig_shape.get(2).copied().unwrap_or(0) as u32;
    let num_m_tiles = num_rows.div_ceil(16);
    let in_row_stride_u32 = match act_dtype {
        NextGenDtype::Fp32 => num_cols,
        _ => num_cols.div_ceil(2),
    };
    let out_row_stride_u32 = match out_dtype {
        NextGenDtype::Fp32 => num_rows,
        _ => num_rows.div_ceil(2),
    };
    let lease = scratch.lease_kulisch_lane(0);
    let mut flags = (out_dtype.as_u32() & 0xF) | ((act_dtype.as_u32() & 0xF) << 4)
        | lease.slot_flag(GPTQ_PC_FLAG_KULISCH_SLOT_1);
    if meta.qzeros.is_none() {
        flags |= GPTQ_PC_FLAG_UNIFORM_QZEROS;
    }
    if meta.qzeros_plus_one {
        flags |= GPTQ_PC_FLAG_QZEROS_PLUS_ONE;
    }
    if meta.moe_gidx_word_off != u32::MAX {
        flags |= GPTQ_PC_FLAG_HAS_COL_PERM;
    }

    let pc = GptqInt4PushConstants {
        num_rows,
        num_tokens: n_assignments,
        num_cols,
        num_blk64: num_cols.div_ceil(64),
        flags,
        group_size: meta.group_size,
        num_groups: meta.num_groups,
        num_m_tiles,
        uniform_zero_point: meta.uniform_zero_point,
        col_perm_word_off: if meta.moe_gidx_word_off != u32::MAX {
            meta.moe_gidx_word_off
        } else {
            0
        },
        in_row_stride_u32,
        out_row_stride_u32,
        aux_word_offset,
        ..Default::default()
    };
    let wg_x = ctx
        .caps
        .max_compute_work_group_invocations
        .min(128)
        .max(ctx.base_spec.subgroup_size);
    let pipe = ctx.load_pipeline(
        "moe_gptq_int4_gemm_3d_passthrough_core13",
        NextGenLayoutKind::LayoutE,
        Some(wg_x),
    )?;
    let qz_bind = meta
        .qzeros
        .as_deref()
        .map(BufferBinding::whole)
        .unwrap_or_else(|| ctx.dummy_binding());
    let bindings = [
        BufferBinding::whole(&weight_slab.weight_buf1),
        BufferBinding::whole(&meta.scales),
        input_act,
        qz_bind,
        out_buf,
        aux_routing_buf,
        lease.producer_binding,
    ];
    let pc_mat: crate::next_gen_runtime::abi::MatrixPushConstants = bytemuck::cast(pc);
    rec.dispatch(&pipe, &bindings, &pc_mat, num_m_tiles, 1, n_assignments)?;
    rec.compute_to_indirect_barrier();
    let cold_wg = 64u32
        .min(ctx.caps.max_compute_work_group_invocations)
        .max(ctx.base_spec.subgroup_size);
    let cold_pipe = ctx.load_pipeline(
        "epilogue_gptq_int4_kulisch_cold_moe_passthrough_core13",
        NextGenLayoutKind::LayoutE,
        Some(cold_wg),
    )?;
    let cold_bindings = [
        BufferBinding::whole(&weight_slab.weight_buf1),
        BufferBinding::whole(&meta.scales),
        input_act,
        qz_bind,
        out_buf,
        aux_routing_buf,
        lease.worklist_binding,
    ];
    rec.dispatch_indirect(
        &cold_pipe,
        &cold_bindings,
        &pc_mat,
        lease.indirect_buffer,
        lease.indirect_offset,
    )?;
    if emit_trailing_barrier {
        rec.compute_and_indirect_read_to_compute_barrier();
    }
    Ok(())
}

#[cfg(test)]
mod cu_selector_tests {
    use super::{select_gptq_draft_lx_for_cus, select_gptq_verify_lx_for_cus};

    #[test]
    fn test_gptq_lx_selectors_scale_with_compute_units() {
        // Draft selector: threshold = 2 * CUs (exact 64-CU parity: 128).
        assert_eq!(select_gptq_draft_lx_for_cus(0, 1), 128);
        assert_eq!(select_gptq_draft_lx_for_cus(0, 2), 64);
        assert_eq!(select_gptq_draft_lx_for_cus(16, 31), 128);
        assert_eq!(select_gptq_draft_lx_for_cus(16, 32), 64);
        assert_eq!(select_gptq_draft_lx_for_cus(64, 127), 128);
        assert_eq!(select_gptq_draft_lx_for_cus(64, 128), 64);
        assert_eq!(select_gptq_draft_lx_for_cus(128, 255), 128);
        assert_eq!(select_gptq_draft_lx_for_cus(128, 256), 64);
        assert_eq!(select_gptq_draft_lx_for_cus(u32::MAX, u32::MAX), 64);

        // Verify / Exact N=1 selector: threshold = 4 * CUs (exact 64-CU parity: 256).
        assert_eq!(select_gptq_verify_lx_for_cus(0, 3), 128);
        assert_eq!(select_gptq_verify_lx_for_cus(0, 4), 64);
        assert_eq!(select_gptq_verify_lx_for_cus(16, 63), 128);
        assert_eq!(select_gptq_verify_lx_for_cus(16, 64), 64);
        assert_eq!(select_gptq_verify_lx_for_cus(64, 255), 128);
        assert_eq!(select_gptq_verify_lx_for_cus(64, 256), 64);
        assert_eq!(select_gptq_verify_lx_for_cus(128, 511), 128);
        assert_eq!(select_gptq_verify_lx_for_cus(128, 512), 64);
        assert_eq!(select_gptq_verify_lx_for_cus(u32::MAX, u32::MAX), 64);
    }
}

// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! FormatId `10` (`Bf16SubtractiveSevenOctave`) Vulkan runtime dispatch module
//! (`engine/src/next_gen_runtime/subtractive_seven_octave/`).
//!
//! Isolates capability validation, dedicated Stage-A activation pre-slicing
//! (`act_preslice_subtractive_seven_octave`), `Tier A` Cooperative-Matrix Verify and `Tier B/C`
//! (`OpSDot` / `Core-1.3` SWAR) universal Vulkan `1.3+` Verify dispatch (`verify_dispatch`),
//! `3D` MoE dispatch (`moe_dispatch`), and Mode-A Draft GEMV dispatch (`draft_dispatch`) across
//! `SG in {8, 16, 32, 64}` and `lx in {64, 128, 256}` for `FormatId::Bf16SubtractiveSevenOctave`
//! (`Core Rules 2, 4 & 16`).
//!
//! Used by: `crate::next_gen_runtime::dispatch_matrix`.
//! Calls: `crate::next_gen_runtime::{abi, buffer_arena, dispatch_matrix, vulkan_context}`.

pub mod draft_dispatch;
pub mod moe_dispatch;
pub mod verify_dispatch;

pub(crate) use draft_dispatch::{
    is_subtractive_seven_octave_draft_eligible, record_subtractive_seven_octave_draft_gemv,
    record_subtractive_seven_octave_moe_3d_draft,
    record_subtractive_seven_octave_moe_3d_draft_pair,
};
pub(crate) use moe_dispatch::{
    can_use_subtractive_seven_octave_moe_coop, record_subtractive_seven_octave_moe_3d,
    record_subtractive_seven_octave_moe_3d_pair,
};
pub(crate) use verify_dispatch::{
    plan_subtractive_seven_octave_split_k, plan_subtractive_seven_octave_tier_bc_split_k,
    record_subtractive_seven_octave_epilogue, record_subtractive_seven_octave_nonfinite_fixup,
    record_subtractive_seven_octave_verify_jobs, SubtractiveVerifyJob,
};

use crate::next_gen_runtime::abi::{
    FormatId, NextGenDtype, NextGenLayoutKind, SubtractiveSevenOctavePushConstants,
    ACT_LAYOUT_MODE_DUAL_COLPACKED_A0_A1, ACT_LAYOUT_MODE_MOE_PER_TOKEN,
    ACT_LAYOUT_MODE_STANDARD_A0_A1, PC_FLAG_ACT_LAYOUT_MODE_SHIFT, PC_FLAG_FORMAT_ID_SHIFT,
    PC_FLAG_HAS_COL_SHIFT, PC_FLAG_IS_MOE_3D, SUBTRACTIVE_MAX_ACT_PAIRS,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::{
    clamp_wg_override, ctx_has_coop_mat, MatrixDispatchScratch, StageACacheKey,
    VerifyStageFilter, STAGE_A_BLK_STRIDE_WORDS,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

/// Clamp a requested workgroup size against device limits and the active profile's
/// `base_spec.local_size_x`, returning a power-of-two workgroup size in `{64, 128, 256}`
/// that is `>= base_spec.subgroup_size` (`Core Rule 16`).
#[inline]
pub(crate) fn clamp_subtractive_wg_size(ctx: &NextGenVulkanContext, requested_wg: u32) -> u32 {
    let cap = clamp_wg_override(ctx, requested_wg)
        .min(ctx.base_spec.local_size_x.max(64))
        .max(ctx.base_spec.subgroup_size.max(64));
    if cap >= 256 {
        256
    } else if cap >= 128 {
        128
    } else {
        64
    }
}

/// Resolve the active `Tier A` Cooperative-Matrix workgroup size for
/// `FormatId::Bf16SubtractiveSevenOctave`, honoring both device limits and
/// `ctx.base_spec.local_size_x` (`256` on `Full`, `128` on `Core13`; `Core Rule 16`).
#[inline]
pub(crate) fn subtractive_coop_wg_size(ctx: &NextGenVulkanContext) -> u32 {
    clamp_subtractive_wg_size(ctx, 256)
}

/// Compute active subgroups per workgroup (`1..=8`) matching GLSL `min(gl_NumSubgroups, 8u)`
/// across `SG in {16, 32, 64}` and `lx in {128, 256}` (e.g. `SG = 16, lx = 256` has `16`
/// subgroups capped to `8` active row tiles; `Core Rule 16`).
#[inline]
pub(crate) fn subtractive_coop_active_subgroups(
    ctx: &NextGenVulkanContext,
    coop_wg_size: u32,
) -> u32 {
    (coop_wg_size / ctx.base_spec.subgroup_size.max(1)).clamp(1, 8)
}

/// Compute output rows covered per `Tier A` Cooperative-Matrix workgroup
/// (`16 * active_subgroups`, matching `row_tile_idx = gl_WorkGroupID.x * active_subgroups + subgroup_idx`).
#[inline]
pub(crate) fn subtractive_coop_rows_per_wg(
    ctx: &NextGenVulkanContext,
    coop_wg_size: u32,
) -> u32 {
    16u32.saturating_mul(subtractive_coop_active_subgroups(ctx, coop_wg_size))
}

/// Return true when `weight` and `ctx` qualify for the strict `3`-pass
/// `SubtractiveSevenOctave` Cooperative-Matrix Verify path (`Tier A`) across all `5`
/// `INT8_PRIORITY` shapes `[(16,16,32), (16,16,16), (8,16,32), (8,8,32), (8,16,16)]`,
/// `SG in {16, 32, 64}`, and `lx in {128, 256}` (`Core Rule 16`).
#[inline]
pub(crate) fn is_subtractive_seven_octave_coop_eligible(
    ctx: &NextGenVulkanContext,
    weight: &LoadedNextGenWeight,
) -> bool {
    let Some(buf1) = weight.buf1_header.as_ref() else {
        return false;
    };
    let coop_wg = subtractive_coop_wg_size(ctx);
    weight.format_id == FormatId::Bf16SubtractiveSevenOctave
        && buf1.is_subtractive_seven_octave()
        && ctx_has_coop_mat(ctx)
        && matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64)
        && matches!(
            (ctx.base_spec.cm_m, ctx.base_spec.cm_n, ctx.base_spec.cm_k),
            (16, 16, 32) | (16, 16, 16) | (8, 16, 32) | (8, 8, 32) | (8, 16, 16)
        )
        && ctx.base_spec.cm_m.saturating_mul(ctx.base_spec.cm_n)
            <= 8u32.saturating_mul(ctx.base_spec.subgroup_size)
        && coop_wg >= 128
        && coop_wg >= ctx.base_spec.subgroup_size
        && coop_wg.is_multiple_of(ctx.base_spec.subgroup_size)
}

/// Return true when `weight` and `ctx` qualify for the universal Vulkan `1.3+` subgroup-agnostic
/// `Tier B` (`OpSDot`) / `Tier C` (`Core-1.3` SWAR) `SubtractiveSevenOctave` paths
/// (`SG in {8, 16, 32, 64}`, `max_wg >= 64`, `local_size_x >= max(64, subgroup_size)`).
#[inline]
pub(crate) fn is_subtractive_seven_octave_tier_bc_eligible(
    ctx: &NextGenVulkanContext,
    weight: &LoadedNextGenWeight,
) -> bool {
    let Some(buf1) = weight.buf1_header.as_ref() else {
        return false;
    };
    weight.format_id == FormatId::Bf16SubtractiveSevenOctave
        && buf1.is_subtractive_seven_octave()
        && matches!(ctx.base_spec.subgroup_size, 8 | 16 | 32 | 64)
        && clamp_wg_override(ctx, 256) >= 64
        && ctx.base_spec.local_size_x >= 64
        && ctx.base_spec.local_size_x >= ctx.base_spec.subgroup_size
}

/// Return true when `weight` and `ctx` qualify for `SubtractiveSevenOctave` Verify dispatch via
/// either `Tier A` (`CoopMat`) or universal `Tier B/C` (`OpSDot` / `Core-1.3` SWAR).
#[inline]
pub(crate) fn is_subtractive_seven_octave_verify_eligible(
    ctx: &NextGenVulkanContext,
    weight: &LoadedNextGenWeight,
) -> bool {
    is_subtractive_seven_octave_coop_eligible(ctx, weight)
        || is_subtractive_seven_octave_tier_bc_eligible(ctx, weight)
}

/// Validate that `ctx` and `weight` satisfy all required hardware capabilities and header
/// invariants for `FormatId::Bf16SubtractiveSevenOctave` (`is_mode_a_draft = false` Verify vs.
/// `is_mode_a_draft = true` Draft), returning a descriptive `Err(...)` instead of allowing any
/// silent fallthrough to incompatible legacy shaders (`gemv_bf16_full`, `gemv_bf16_draft`,
/// `gemm_bf16_bfp16_coop`, or `gemm_bf16_karatsuba_coop`).
pub(crate) fn validate_subtractive_seven_octave_capabilities(
    ctx: &NextGenVulkanContext,
    weight: &LoadedNextGenWeight,
    is_mode_a_draft: bool,
) -> Result<(), String> {
    let is_subtractive = weight.format_id == FormatId::Bf16SubtractiveSevenOctave
        || weight
            .buf1_header
            .as_ref()
            .is_some_and(|h| h.is_subtractive_seven_octave());
    if !is_subtractive {
        return Ok(());
    }

    let mut missing: Vec<String> = Vec::new();
    if weight.format_id != FormatId::Bf16SubtractiveSevenOctave {
        missing.push(format!(
            "FormatId::Bf16SubtractiveSevenOctave (got {:?})",
            weight.format_id
        ));
    }
    match weight.buf1_header.as_ref() {
        None => missing.push("Buffer1Header".to_string()),
        Some(h) if !h.is_subtractive_seven_octave() => {
            missing.push("Buffer1Header SubtractiveSevenOctave flag".to_string());
        }
        _ => {}
    }
    if !matches!(ctx.base_spec.subgroup_size, 8 | 16 | 32 | 64) {
        missing.push(format!(
            "supported subgroup_size in {{8, 16, 32, 64}} (got {})",
            ctx.base_spec.subgroup_size
        ));
    }
    let max_wg = clamp_wg_override(ctx, 256);
    if max_wg < 64 {
        missing.push(format!("workgroup size >= 64 (got {max_wg})"));
    }
    if ctx.base_spec.local_size_x < 64 || ctx.base_spec.local_size_x < ctx.base_spec.subgroup_size {
        missing.push(format!(
            "local_size_x >= max(64, subgroup_size) (got local_size_x={}, subgroup_size={})",
            ctx.base_spec.local_size_x, ctx.base_spec.subgroup_size
        ));
    }
    if !missing.is_empty() {
        let mode_label = if is_mode_a_draft { "Draft" } else { "Verify" };
        return Err(format!(
            "FormatId::Bf16SubtractiveSevenOctave {mode_label} dispatch for '{}' missing required capability/header: {}",
            weight.logical_name,
            missing.join(", ")
        ));
    }

    Ok(())
}

/// Select `Stage A` / `Pass 1` activation layout mode for `Tier A` `CoopMat`
/// `SubtractiveSevenOctave` (`FormatId = 10`):
/// - `N <= 8`: Dual-Window `A0|A1` (`cols 0..7 | 8..15`, `gemm_subtractive_seven_octave_dual_window_verify_coop`).
/// - `N >= 9`: Single-Window `A0` + `A1` (`cols 0..15`, `gemm_subtractive_seven_octave_n16_verify_coop`,
///   `1x` weight read & decode via `128 * A0 + A1` inside `SINT32`!).
#[inline]
pub(crate) const fn select_subtractive_act_layout_mode(token_count: u32) -> u32 {
    if token_count <= 8 {
        ACT_LAYOUT_MODE_DUAL_COLPACKED_A0_A1
    } else {
        ACT_LAYOUT_MODE_STANDARD_A0_A1
    }
}

/// Select `Stage A` / `Pass 1` activation layout mode for `2D` Verify: `Tier A` `CoopMat` uses
/// pre-packed B-tile layout (`0`/`1`), while `Tier B/C` (`OpSDot` / `Core-1.3` SWAR) uses
/// per-token `ACT_LAYOUT_MODE_MOE_PER_TOKEN` (`2`, zero B-tile overhead, `is_moe_3d = false`).
#[inline]
pub(crate) fn select_subtractive_verify_act_layout_mode(
    ctx: &NextGenVulkanContext,
    weight: &LoadedNextGenWeight,
    token_count: u32,
) -> u32 {
    if is_subtractive_seven_octave_coop_eligible(ctx, weight) {
        select_subtractive_act_layout_mode(token_count)
    } else {
        ACT_LAYOUT_MODE_MOE_PER_TOKEN
    }
}

/// Compute the canonical `Tier A` `CoopMat` B-tile slot count for
/// `FormatId::Bf16SubtractiveSevenOctave` across all activation layout modes (`Core Rule 2`).
#[inline]
#[allow(dead_code)]
pub(crate) const fn subtractive_btile_slots_for_mode(
    act_layout_mode: u32,
    max_dual_token_tiles: usize,
    max_single_token_tiles: usize,
) -> usize {
    if act_layout_mode == ACT_LAYOUT_MODE_MOE_PER_TOKEN {
        0
    } else if act_layout_mode == ACT_LAYOUT_MODE_DUAL_COLPACKED_A0_A1 {
        SUBTRACTIVE_MAX_ACT_PAIRS * max_dual_token_tiles
    } else {
        SUBTRACTIVE_MAX_ACT_PAIRS * 2 * max_single_token_tiles
    }
}

/// Record single-pass dedicated Stage-A `BF16` activation pre-slicing for
/// `FormatId::Bf16SubtractiveSevenOctave` (`act_preslice_subtractive_seven_octave`, `Layout A`,
/// `lx = 256` for `2D` tile-coalesced pre-slicing / `lx = 64` for `MOE_PER_TOKEN` and `3D` MoE),
/// writing tile-coalesced pre-sliced `A0|A1` `B`-tiles (`pair = 0..=32`) into `sliced_act_buf`,
/// per-group activation metadata (`act_meta_buf`), and self-resetting `vkCmdDispatchIndirect`
/// overflow command slots for `pair >= 1` (plus non-finite fallback when `!is_moe_3d`), followed
/// by a single `compute_barrier()`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_subtractive_seven_octave_stage_a(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    key: StageACacheKey,
    input_bf16: BufferBinding,
    column_shift: Option<BufferBinding>,
    n: u32,
    k: u32,
    num_blk64: u32,
    effective_group_k: u32,
    act_layout_mode: u32,
    is_moe_3d: bool,
) -> Result<(u32, u32), String> {
    let base_words = n
        .saturating_mul(num_blk64)
        .saturating_mul(STAGE_A_BLK_STRIDE_WORDS);
    let offsets = (base_words, base_words);
    if matches!(
        scratch.verify_stage_filter,
        VerifyStageFilter::Pass1GemmOnly
            | VerifyStageFilter::Pass1APrimaryOnly
            | VerifyStageFilter::Pass1BDeepOnly
            | VerifyStageFilter::Pass2EpilogueOnly
    ) {
        scratch.stage_a_done.clear();
        scratch.stage_a_done.insert(key, offsets);
        return Ok(offsets);
    }
    let nonfinite_binding = if is_moe_3d {
        ctx.dummy_binding()
    } else {
        scratch.nonfinite_indirect_slot_binding(0)
    };
    record_subtractive_seven_octave_stage_a_slice_pass(
        ctx,
        rec,
        input_bf16,
        column_shift,
        BufferBinding::whole(&scratch.sliced_act_buf),
        nonfinite_binding,
        n,
        k,
        base_words,
        base_words,
        effective_group_k,
        act_layout_mode,
        is_moe_3d,
    )?;
    rec.compute_barrier();
    scratch.stage_a_done.clear();
    scratch.stage_a_done.insert(key, offsets);
    Ok(offsets)
}

/// Dispatch single-pass dedicated Stage-A (`act_preslice_subtractive_seven_octave`, `Layout A`,
/// `lx = 256` for `2D` tile-coalesced pre-slicing / `lx = 64` for `MOE_PER_TOKEN` and `3D` MoE)
/// into an explicit `sliced_act_buf` sub-slice + self-resetting non-finite indirect command slot
/// (`binding 3`, untouched on finite inputs and when `is_moe_3d == true`) for standalone or
/// multi-group concurrent sibling projections.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_subtractive_seven_octave_stage_a_slice_pass(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    input_bf16: BufferBinding,
    shift_binding: Option<BufferBinding>,
    sliced_act_slice: BufferBinding,
    nonfinite_indirect_binding: BufferBinding,
    n: u32,
    k: u32,
    act_b1_or_rem_u32: u32,
    act_xt_u32: u32,
    group_k_blocks: u32,
    act_layout_mode: u32,
    is_moe_3d: bool,
) -> Result<(), String> {
    let target_stage_a_wg = if act_layout_mode == ACT_LAYOUT_MODE_MOE_PER_TOKEN || is_moe_3d {
        64
    } else {
        256
    };
    let stage_a_wg = clamp_subtractive_wg_size(ctx, target_stage_a_wg);
    let pipe = ctx.load_pipeline(
        "act_preslice_subtractive_seven_octave",
        NextGenLayoutKind::LayoutA,
        Some(stage_a_wg),
    )?;
    let num_blk64 = k.div_ceil(64).max(1);
    let mut sub_pc = SubtractiveSevenOctavePushConstants::default();
    sub_pc.n = n;
    sub_pc.k = k;
    sub_pc.num_blk64 = num_blk64;
    sub_pc.out_row_stride_u32 = k.div_ceil(2);
    sub_pc.group_k_blocks = group_k_blocks;
    sub_pc.flags = (NextGenDtype::Bf16.as_u32() << 4)
        | (FormatId::Bf16SubtractiveSevenOctave.as_u32() << PC_FLAG_FORMAT_ID_SHIFT)
        | ((act_layout_mode & 0x3) << PC_FLAG_ACT_LAYOUT_MODE_SHIFT)
        | if shift_binding.is_some() {
            PC_FLAG_HAS_COL_SHIFT
        } else {
            0
        }
        | if is_moe_3d { PC_FLAG_IS_MOE_3D } else { 0 };
    sub_pc.act_b1_or_rem_u32 = act_b1_or_rem_u32;
    sub_pc.act_xt_u32 = act_xt_u32;
    let bindings = [
        input_bf16,
        shift_binding.unwrap_or_else(|| ctx.dummy_binding()),
        sliced_act_slice,
        nonfinite_indirect_binding,
    ];
    let grid_y = if act_layout_mode == ACT_LAYOUT_MODE_MOE_PER_TOKEN {
        n
    } else if act_layout_mode == ACT_LAYOUT_MODE_DUAL_COLPACKED_A0_A1 {
        n.div_ceil(8).max(1)
    } else {
        n.div_ceil(16).max(1)
    };
    rec.dispatch_raw_pc(
        &pipe,
        &bindings,
        sub_pc.as_bytes(),
        num_blk64.div_ceil(group_k_blocks),
        grid_y,
        1,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backends::vulkan::device_caps::{
        VulkanExecProfile, VulkanProfileOverrides, VulkanStorageProfile, VulkanTier,
    };
    use crate::next_gen_codec::anchor_and_pack::Bf16EncodeOptions;
    use crate::next_gen_codec::binary_format::{bf16_pack, FormatId as CodecFormatId};
    use crate::next_gen_codec::subtractive_seven_octave::encode_bf16_subtractive_seven_octave_tensor;
    use crate::next_gen_runtime::abi::{
        nextgen_spec_constants_from_profile, Buffer1Header, Buffer2Header,
        NEXTGEN_STORAGE_FLAG_COOP_MAT, NEXTGEN_STORAGE_FLAG_INT_DOT,
    };
    use crate::next_gen_runtime::dispatch_matrix::{
        record_linear_bf16, record_linear_bf16_siblings, record_moe_3d_bf16, record_moe_3d_bf16_pair,
    };
    use crate::next_gen_runtime::oracle_tests::exact_bf16_dot_rne;
    use std::sync::Arc;

    #[test]
    fn test_subtractive_tier_bc_universal_sg_and_lx_exact() {
        let mut ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");
        let (rows, cols, experts) = (19usize, 130usize, 3usize);
        let (x_stride, out_stride) = (cols.div_ceil(2) * 2, rows.div_ceil(2) * 2);
        let enc_opts = Bf16EncodeOptions {
            format_id: CodecFormatId::Bf16SubtractiveSevenOctave,
            has_o1_row_offsets: false, plane_a_is_8bit: false, emit_funnel_norms: false, has_column_shift: false,
        };
        let (mut w_2d, mut w_draft_exact, mut w_moe) = (vec![0u16; rows * cols], vec![0u16; rows * cols], vec![0u16; experts * rows * cols]);
        for r in 0..rows {
            for c in 0..cols {
                w_2d[r * cols + c] = if r == 0 && c == 3 { 0x0000 }
                    else if r == 1 && c == 3 { bf16_pack(1, 110, 0x15) }
                    else if (r + c) % 19 == 0 { bf16_pack(((r + c) & 1) as u16, 108, ((r * 7 + c) & 0x7F) as u16) }
                    else { bf16_pack(((r ^ c) & 1) as u16, 123 + ((c & 3) as u16), ((r * 13 + c * 5) & 0x7F) as u16) };
                w_draft_exact[r * cols + c] = bf16_pack(((r + c) & 1) as u16, 123 + (((r + c) % 5) as u16), 0);
                for e in 0..experts {
                    w_moe[(e * rows + r) * cols + c] = if (e + r + c) % 23 == 0 {
                        bf16_pack((e & 1) as u16, 109, ((r + c) & 0x7F) as u16)
                    } else {
                        bf16_pack(((e + r + c) & 1) as u16, 124 + (((e + c) & 3) as u16), ((e * 17 + r * 3 + c) & 0x7F) as u16)
                    };
                }
            }
        }
        let upload = |name: &str, w: &[u16], e_cnt: usize| {
            let enc = encode_bf16_subtractive_seven_octave_tensor(w, e_cnt, rows, cols, &[], enc_opts).unwrap();
            let (b1, b2): (&[u8], &[u8]) = (bytemuck::cast_slice(&enc.buf1_u32), bytemuck::cast_slice(enc.buf2_u32.as_ref().unwrap()));
            LoadedNextGenWeight {
                logical_name: name.to_string(), format_id: FormatId::Bf16SubtractiveSevenOctave,
                orig_dtype: "BF16".to_string(), orig_shape: if e_cnt > 1 { vec![e_cnt, rows, cols] } else { vec![rows, cols] },
                buf1_header: Some(Buffer1Header::parse_bytes(b1).unwrap()), buf2_header: Some(Buffer2Header::parse_bytes(b2).unwrap()),
                weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1).unwrap()), weight_buf2: Some(Arc::new(ctx.alloc_and_upload_device(b2).unwrap())),
                column_shift_buf: None, paired_perm_group: None,
            }
        };
        let (w2d_gpu, wd_gpu, wmoe_gpu) = (upload("tier_bc.2d", &w_2d, 1), upload("tier_bc.draft", &w_draft_exact, 1), upload("tier_bc.moe", &w_moe, experts));
        let mut w2d_pt_pad = vec![0u16; rows * x_stride];
        for r in 0..rows { w2d_pt_pad[r * x_stride..r * x_stride + cols].copy_from_slice(&w_2d[r * cols..(r + 1) * cols]); }
        let w2d_pt = LoadedNextGenWeight {
            logical_name: "tier_bc.2d_pt".to_string(), format_id: FormatId::Passthrough, orig_dtype: "BF16".to_string(),
            orig_shape: vec![rows, cols], buf1_header: None, buf2_header: None,
            weight_buf1: Arc::new(ctx.alloc_and_upload_device(bytemuck::cast_slice(&w2d_pt_pad)).unwrap()),
            weight_buf2: None, column_shift_buf: None, paired_perm_group: None,
        };
        assert!(w2d_gpu.buf1_header.as_ref().unwrap().has_deep_bands());
        let (mut x_fin, mut x_exact) = (vec![0u16; 5 * x_stride], vec![0u16; x_stride]);
        for tok in 0..5 {
            for c in 0..cols {
                x_fin[tok * x_stride + c] = if (tok + c) % 29 == 0 {
                    bf16_pack(((tok + c) & 1) as u16, 0, (((tok * 11 + c) & 0x7E) | 1) as u16)
                } else {
                    bf16_pack(((tok ^ c) & 1) as u16, 122 + (((tok + c) & 7) as u16), ((tok * 19 + c * 7) & 0x7F) as u16)
                };
            }
        }
        for c in 0..cols { x_exact[c] = bf16_pack(((c * 3) & 1) as u16, 127, 0); }
        let mut x_nf = x_fin[..2 * x_stride].to_vec();
        x_nf[3] = 0x7F80;
        let x_fin_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_fin)).unwrap();
        let x_exact_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_exact)).unwrap();
        let x_nf_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_nf)).unwrap();
        let routes_n1: Vec<u32> = vec![0, 2, 0, 0, 0, 1];
        let routes_n5: Vec<u32> = (0..5u32).flat_map(|t| [t, t % 3, t, (t + 1) % 3]).collect();
        let r1_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&routes_n1)).unwrap();
        let r5_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&routes_n5)).unwrap();
        let out_a = ctx.allocator.alloc_device_buffer(10 * out_stride * 4).unwrap();
        let out_b = ctx.allocator.alloc_device_buffer(10 * out_stride * 4).unwrap();
        let mut scratch = MatrixDispatchScratch::allocate(&ctx, 10, cols as u32, rows as u32).unwrap();

        let mut rec = ctx.begin_recording(true).unwrap();
        record_linear_bf16(&ctx, &mut rec, &mut scratch, &w2d_gpu, BufferBinding::whole(&x_fin_dev), None, BufferBinding::whole(&out_a), 1, true, NextGenDtype::Bf16).unwrap();
        record_linear_bf16(&ctx, &mut rec, &mut scratch, &w2d_pt, BufferBinding::whole(&x_fin_dev), None, BufferBinding::whole(&out_b), 5, false, NextGenDtype::Fp32).unwrap();
        ctx.submit_and_wait(&rec.finish().unwrap()).unwrap();
        let wave32_draft: Vec<u16> = bytemuck::cast_slice::<u8, u16>(&ctx.download_from_device(&out_a, 0, out_stride * 2).unwrap())[..rows].to_vec();
        let ref_fp32: Vec<u32> = bytemuck::cast_slice::<u8, u32>(&ctx.download_from_device(&out_b, 0, 5 * rows * 4).unwrap()).to_vec();

        let caps = ctx.caps.clone();
        let sgs: Vec<u32> = [32u32, 64].into_iter().filter(|&sg| sg >= caps.min_subgroup_size && sg <= caps.max_subgroup_size).collect();
        for &tier in &[VulkanTier::TierB, VulkanTier::TierC] {
            for &sg in &sgs {
                for &(storage, lx) in &[(VulkanStorageProfile::Full, 256u32), (VulkanStorageProfile::Core13, 128u32), (VulkanStorageProfile::Core13, 64u32)] {
                    let Ok(prof) = VulkanExecProfile::from_caps_with_overrides(&caps, VulkanProfileOverrides { force_tier: Some(tier), force_storage: Some(storage), force_subgroup_size: Some(sg), force_local_size_x: Some(lx) }) else { continue };
                    let ctx_mut = Arc::get_mut(&mut ctx).expect("unique ctx");
                    ctx_mut.profile = prof.clone();
                    ctx_mut.base_spec = nextgen_spec_constants_from_profile(&prof);
                    ctx_mut.base_spec.storage_flags &= !NEXTGEN_STORAGE_FLAG_COOP_MAT;
                    if tier == VulkanTier::TierB { ctx_mut.base_spec.storage_flags |= NEXTGEN_STORAGE_FLAG_INT_DOT; } else { ctx_mut.base_spec.storage_flags &= !NEXTGEN_STORAGE_FLAG_INT_DOT; }
                    let tag = format!("{tier:?}_sg{sg}_{storage:?}_lx{lx}");

                    // 1. 2D Draft: 0-ULP exact on B0-exact inputs + cross-profile bit-identity vs Wave32
                    scratch.clear_stage_a_cache();
                    let mut rec = ctx.begin_recording(true).unwrap();
                    record_linear_bf16(&ctx, &mut rec, &mut scratch, &wd_gpu, BufferBinding::whole(&x_exact_dev), None, BufferBinding::whole(&out_a), 1, true, NextGenDtype::Bf16).unwrap();
                    record_linear_bf16(&ctx, &mut rec, &mut scratch, &w2d_gpu, BufferBinding::whole(&x_fin_dev), None, BufferBinding::whole(&out_b), 1, true, NextGenDtype::Bf16).unwrap();
                    ctx.submit_and_wait(&rec.finish().unwrap()).unwrap();
                    let (d_ex, d_gn) = (ctx.download_from_device(&out_a, 0, out_stride * 2).unwrap(), ctx.download_from_device(&out_b, 0, out_stride * 2).unwrap());
                    for r in 0..rows { assert_eq!(bytemuck::cast_slice::<u8, u16>(&d_ex)[r], exact_bf16_dot_rne(&x_exact[..cols], &w_draft_exact[r * cols..(r + 1) * cols], None), "[{tag}] Draft r={r}"); }
                    assert_eq!(&bytemuck::cast_slice::<u8, u16>(&d_gn)[..rows], wave32_draft.as_slice(), "[{tag}] Draft vs Wave32");

                    // 2. 2D Verify: BF16 siblings + FP32 + 260-oct subnormals + deep_bands + nonfinite self-reset
                    scratch.clear_stage_a_cache();
                    let mut rec = ctx.begin_recording(true).unwrap();
                    record_linear_bf16_siblings(&ctx, &mut rec, &mut scratch, &[(&w2d_gpu, None, BufferBinding::whole(&out_a)), (&w2d_gpu, None, BufferBinding::whole(&out_b))], BufferBinding::whole(&x_fin_dev), 5, false, NextGenDtype::Bf16).unwrap();
                    ctx.submit_and_wait(&rec.finish().unwrap()).unwrap();
                    let bf16_raw = ctx.download_from_device(&out_a, 0, 5 * out_stride * 2).unwrap();
                    for tok in 0..5 { for r in 0..rows { assert_eq!(bytemuck::cast_slice::<u8, u16>(&bf16_raw)[tok * out_stride + r], exact_bf16_dot_rne(&x_fin[tok * x_stride..tok * x_stride + cols], &w_2d[r * cols..(r + 1) * cols], None), "[{tag}] BF16 t={tok} r={r}"); } }
                    let mut rec = ctx.begin_recording(true).unwrap();
                    record_linear_bf16(&ctx, &mut rec, &mut scratch, &w2d_gpu, BufferBinding::whole(&x_fin_dev), None, BufferBinding::whole(&out_a), 5, false, NextGenDtype::Fp32).unwrap();
                    record_linear_bf16(&ctx, &mut rec, &mut scratch, &w2d_gpu, BufferBinding::whole(&x_nf_dev), None, BufferBinding::whole(&out_b), 2, false, NextGenDtype::Fp32).unwrap();
                    ctx.submit_and_wait(&rec.finish().unwrap()).unwrap();
                    assert_eq!(bytemuck::cast_slice::<u8, u32>(&ctx.download_from_device(&out_a, 0, 5 * rows * 4).unwrap()), ref_fp32.as_slice(), "[{tag}] FP32");
                    assert_eq!(&bytemuck::cast_slice::<u8, u32>(&ctx.download_from_device(&out_b, 0, 2 * rows * 4).unwrap())[..2], &[0x7FC0_0000, 0xFF80_0000], "[{tag}] nonfin");
                    assert_eq!(bytemuck::cast_slice::<u8, u32>(&ctx.download_from_device(&scratch.subtractive_nonfinite_indirect_buf, 0, 16).unwrap()), &[0u32, 1, 1, 0], "[{tag}] slot");

                    // 3. 3D MoE: N=1 standalone & N=5 pair
                    scratch.clear_stage_a_cache();
                    let mut rec = ctx.begin_recording(true).unwrap();
                    record_moe_3d_bf16(&ctx, &mut rec, &mut scratch, &wmoe_gpu, BufferBinding::whole(&x_fin_dev), BufferBinding::whole(&r1_dev), 0, BufferBinding::whole(&out_a), 1, 3, NextGenDtype::Bf16).unwrap();
                    ctx.submit_and_wait(&rec.finish().unwrap()).unwrap();
                    let m1_raw = ctx.download_from_device(&out_a, 0, 3 * out_stride * 2).unwrap();
                    let mut rec = ctx.begin_recording(true).unwrap();
                    record_moe_3d_bf16_pair(&ctx, &mut rec, &mut scratch, &wmoe_gpu, &wmoe_gpu, BufferBinding::whole(&x_fin_dev), BufferBinding::whole(&r5_dev), 0, BufferBinding::whole(&out_a), BufferBinding::whole(&out_b), 5, 10, NextGenDtype::Bf16).unwrap();
                    ctx.submit_and_wait(&rec.finish().unwrap()).unwrap();
                    let m5_raw = ctx.download_from_device(&out_b, 0, 10 * out_stride * 2).unwrap();
                    for (raw, rts, lbl) in [(m1_raw.as_slice(), routes_n1.as_slice(), "MoE1"), (m5_raw.as_slice(), routes_n5.as_slice(), "MoE5")] {
                        for a in 0..(rts.len() / 2) {
                            let (tok, eid) = (rts[a * 2] as usize, rts[a * 2 + 1] as usize);
                            for r in 0..rows { assert_eq!(bytemuck::cast_slice::<u8, u16>(raw)[a * out_stride + r], exact_bf16_dot_rne(&x_fin[tok * x_stride..tok * x_stride + cols], &w_moe[(eid * rows + r) * cols..(eid * rows + r + 1) * cols], None), "[{tag}] {lbl} a={a} r={r}"); }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_subtractive_coop_dynamic_sizing_and_eligibility() {
        let mut ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");
        let w = vec![0x3F80u16; 16 * 64];
        let enc = encode_bf16_subtractive_seven_octave_tensor(
            &w,
            1,
            16,
            64,
            &[],
            Bf16EncodeOptions {
                format_id: CodecFormatId::Bf16SubtractiveSevenOctave,
                has_o1_row_offsets: false,
                plane_a_is_8bit: false,
                emit_funnel_norms: false,
                has_column_shift: false,
            },
        )
        .unwrap();
        let b1: &[u8] = bytemuck::cast_slice(&enc.buf1_u32);
        let b2: &[u8] = bytemuck::cast_slice(enc.buf2_u32.as_ref().unwrap());
        let weight = LoadedNextGenWeight {
            logical_name: "coop.sizing_check".to_string(),
            format_id: FormatId::Bf16SubtractiveSevenOctave,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![16, 64],
            buf1_header: Some(Buffer1Header::parse_bytes(b1).unwrap()),
            buf2_header: Some(Buffer2Header::parse_bytes(b2).unwrap()),
            weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1).unwrap()),
            weight_buf2: Some(Arc::new(ctx.alloc_and_upload_device(b2).unwrap())),
            column_shift_buf: None,
            paired_perm_group: None,
        };

        let ctx_mut = Arc::get_mut(&mut ctx).expect("unique ctx");
        let hw_caps = ctx_mut.caps.clone();
        let hw_sgs: Vec<u32> = [8u32, 16, 32, 64]
            .into_iter()
            .filter(|&sg| sg >= hw_caps.min_subgroup_size && sg <= hw_caps.max_subgroup_size)
            .collect();
        let mut hw_tier_a_profiles = 0usize;
        let mut hw_shapes: Vec<(u32, u32, u32)> = Vec::new();
        for &(cm_m, cm_n, cm_k) in &[
            (16u32, 16u32, 32u32),
            (16, 16, 16),
            (8, 16, 32),
            (8, 8, 32),
            (8, 16, 16),
        ] {
            if let Some(&hw_shape) = hw_caps.coop_mat_shapes.iter().find(|s| {
                s.m == cm_m
                    && s.n == cm_n
                    && s.k == cm_k
                    && s.a_type == crate::backends::vulkan::loader::VK_COMPONENT_TYPE_SINT8_KHR
                    && s.b_type == crate::backends::vulkan::loader::VK_COMPONENT_TYPE_SINT8_KHR
                    && s.c_type == crate::backends::vulkan::loader::VK_COMPONENT_TYPE_SINT32_KHR
                    && s.result_type == crate::backends::vulkan::loader::VK_COMPONENT_TYPE_SINT32_KHR
            }) {
                hw_shapes.push((cm_m, cm_n, cm_k));
                for &sg in &hw_sgs {
                    if !(16..=64).contains(&sg) || cm_m * cm_n > 8 * sg {
                        continue;
                    }
                    for &(storage, lx) in &[
                        (VulkanStorageProfile::Full, 256u32),
                        (VulkanStorageProfile::Core13, 128u32),
                    ] {
                        if let Ok(mut prof) = VulkanExecProfile::from_caps_with_overrides(
                            &hw_caps,
                            VulkanProfileOverrides {
                                force_tier: Some(VulkanTier::TierA),
                                force_storage: Some(storage),
                                force_subgroup_size: Some(sg),
                                force_local_size_x: Some(lx),
                            },
                        ) {
                            prof.coop_int8_shape = Some(hw_shape);
                            ctx_mut.profile = prof.clone();
                            ctx_mut.base_spec = nextgen_spec_constants_from_profile(&prof);
                            assert!(is_subtractive_seven_octave_coop_eligible(ctx_mut, &weight));
                            hw_tier_a_profiles += 1;
                        }
                    }
                }
            }
        }
        let hw_tier_bc_profiles = hw_sgs.len() * 3 * 2;
        eprintln!(
            "[Slice 5C-2c] GPU='{}' sgs={hw_sgs:?} hw_INT8_PRIORITY_shapes={hw_shapes:?} profiles(TierA={hw_tier_a_profiles}, TierB/C={hw_tier_bc_profiles}, total={})",
            hw_caps.device_name,
            hw_tier_a_profiles + hw_tier_bc_profiles
        );
        ctx_mut.base_spec.storage_flags = NEXTGEN_STORAGE_FLAG_COOP_MAT;

        // Verify all 5 INT8_PRIORITY shapes x SG in {16, 32, 64} x lx in {64, 128, 256}.
        for &(cm_m, cm_n, cm_k) in &[
            (16u32, 16u32, 32u32),
            (16, 16, 16),
            (8, 16, 32),
            (8, 8, 32),
            (8, 16, 16),
        ] {
            ctx_mut.base_spec.cm_m = cm_m;
            ctx_mut.base_spec.cm_n = cm_n;
            ctx_mut.base_spec.cm_k = cm_k;
            for &(sg, lx, exp_wg, exp_sg_cnt, exp_rows) in &[
                (16u32, 256u32, 256u32, 8u32, 128u32),
                (16, 128, 128, 8, 128),
                (32, 256, 256, 8, 128),
                (32, 128, 128, 4, 64),
                (64, 256, 256, 4, 64),
                (64, 128, 128, 2, 32),
            ] {
                ctx_mut.base_spec.subgroup_size = sg;
                ctx_mut.base_spec.local_size_x = lx;
                let wg = subtractive_coop_wg_size(ctx_mut);
                assert_eq!(wg, exp_wg);
                assert_eq!(subtractive_coop_active_subgroups(ctx_mut, wg), exp_sg_cnt);
                assert_eq!(subtractive_coop_rows_per_wg(ctx_mut, wg), exp_rows);
                let expect_ok = cm_m * cm_n <= 8 * sg;
                assert_eq!(
                    is_subtractive_seven_octave_coop_eligible(ctx_mut, &weight),
                    expect_ok,
                    "cm=({cm_m},{cm_n},{cm_k}) sg={sg} lx={lx}"
                );
            }
            // lx=64 must cleanly fall through to Tier B/C (`is_subtractive_seven_octave_coop_eligible == false`).
            ctx_mut.base_spec.subgroup_size = 32;
            ctx_mut.base_spec.local_size_x = 64;
            assert!(!is_subtractive_seven_octave_coop_eligible(ctx_mut, &weight));
        }

        // Unsupported shape or SG=8 or missing COOP_MAT flag must return false.
        ctx_mut.base_spec.local_size_x = 256;
        ctx_mut.base_spec.subgroup_size = 8;
        ctx_mut.base_spec.cm_m = 8;
        ctx_mut.base_spec.cm_n = 8;
        ctx_mut.base_spec.cm_k = 32;
        assert!(!is_subtractive_seven_octave_coop_eligible(ctx_mut, &weight));
        ctx_mut.base_spec.subgroup_size = 32;
        ctx_mut.base_spec.cm_m = 16;
        ctx_mut.base_spec.cm_n = 16;
        ctx_mut.base_spec.cm_k = 8;
        assert!(!is_subtractive_seven_octave_coop_eligible(ctx_mut, &weight));
        ctx_mut.base_spec.cm_k = 16;
        ctx_mut.base_spec.storage_flags = 0;
        assert!(!is_subtractive_seven_octave_coop_eligible(ctx_mut, &weight));
    }
}

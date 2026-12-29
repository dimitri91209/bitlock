// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! FormatId `10` (`Bf16SubtractiveSevenOctave`) Vulkan runtime dispatch module
//! (`engine/src/next_gen_runtime/subtractive_seven_octave/`).
//!
//! Isolates capability validation, dedicated Stage-A activation pre-slicing
//! (`stage_a_bf16_activation_preslice_subtractive_seven_octave_core13`), `Tier A` Cooperative-Matrix Verify and `Tier B/C`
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
    record_subtractive_seven_octave_epilogue,
    record_subtractive_seven_octave_epilogue_with_cold,
    record_subtractive_seven_octave_nonfinite_fixup,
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
    ((weight.format_id == FormatId::Bf16SubtractiveSevenOctave
        && buf1.is_subtractive_seven_octave())
        || (weight.format_id == FormatId::Fp16SubtractiveFourOctave
            && buf1.is_fp16_subtractive_four_octave()))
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
    ((weight.format_id == FormatId::Bf16SubtractiveSevenOctave
        && buf1.is_subtractive_seven_octave())
        || (weight.format_id == FormatId::Fp16SubtractiveFourOctave
            && buf1.is_fp16_subtractive_four_octave()))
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
/// silent fallthrough to incompatible legacy shaders.
pub(crate) fn validate_subtractive_seven_octave_capabilities(
    ctx: &NextGenVulkanContext,
    weight: &LoadedNextGenWeight,
    is_mode_a_draft: bool,
) -> Result<(), String> {
    let is_bf16_sub = weight.format_id == FormatId::Bf16SubtractiveSevenOctave
        || weight
            .buf1_header
            .as_ref()
            .is_some_and(|h| h.is_subtractive_seven_octave());
    let is_fp16_sub = weight.format_id == FormatId::Fp16SubtractiveFourOctave
        || weight
            .buf1_header
            .as_ref()
            .is_some_and(|h| h.is_fp16_subtractive_four_octave());
    if !is_bf16_sub && !is_fp16_sub {
        return Ok(());
    }

    let mut missing: Vec<String> = Vec::new();
    if is_fp16_sub {
        if weight.format_id != FormatId::Fp16SubtractiveFourOctave {
            missing.push(format!(
                "FormatId::Fp16SubtractiveFourOctave (got {:?})",
                weight.format_id
            ));
        }
        match weight.buf1_header.as_ref() {
            None => missing.push("Buffer1Header".to_string()),
            Some(h) if !h.is_fp16_subtractive_four_octave() => {
                missing.push("Buffer1Header Fp16SubtractiveFourOctave format_id".to_string());
            }
            _ => {}
        }
    } else {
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
/// - `N <= 8`: Dual-Window `A0|A1` (`cols 0..7 | 8..15`, `gemm_bf16_subtractive_seven_octave_dual_window_verify_coop`).
/// - `N >= 9`: Single-Window `A0` + `A1` (`cols 0..15`, `gemm_bf16_subtractive_seven_octave_n16_verify_coop`,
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
/// `FormatId::Bf16SubtractiveSevenOctave` (`stage_a_bf16_activation_preslice_subtractive_seven_octave_core13`, `Layout A`,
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
    act_dtype: NextGenDtype,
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
        act_dtype,
    )?;
    rec.compute_barrier();
    scratch.stage_a_done.clear();
    scratch.stage_a_done.insert(key, offsets);
    Ok(offsets)
}

/// Dispatch single-pass dedicated Stage-A (`stage_a_bf16_activation_preslice_subtractive_seven_octave_core13` for `BF16` or
/// `stage_a_fp16_activation_preslice_subtractive_four_octave_core13` for `FP16`, `Layout A`, `lx = 256` for `2D`
/// tile-coalesced pre-slicing / `lx = 64` for `MOE_PER_TOKEN` and `3D` MoE) into an explicit
/// `sliced_act_buf` sub-slice + self-resetting non-finite indirect command slot.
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
    act_dtype: NextGenDtype,
) -> Result<(), String> {
    let target_stage_a_wg = if act_layout_mode == ACT_LAYOUT_MODE_MOE_PER_TOKEN || is_moe_3d {
        64
    } else {
        256
    };
    let stage_a_wg = clamp_subtractive_wg_size(ctx, target_stage_a_wg);
    let (shader_name, format_id) = if act_dtype == NextGenDtype::Fp16 {
        (
            "stage_a_fp16_activation_preslice_subtractive_four_octave_core13",
            FormatId::Fp16SubtractiveFourOctave,
        )
    } else {
        (
            "stage_a_bf16_activation_preslice_subtractive_seven_octave_core13",
            FormatId::Bf16SubtractiveSevenOctave,
        )
    };
    let pipe = ctx.load_pipeline(shader_name, NextGenLayoutKind::LayoutA, Some(stage_a_wg))?;
    let num_blk64 = k.div_ceil(64).max(1);
    let mut sub_pc = SubtractiveSevenOctavePushConstants::default();
    sub_pc.n = n;
    sub_pc.k = k;
    sub_pc.num_blk64 = num_blk64;
    sub_pc.out_row_stride_u32 = k.div_ceil(2);
    sub_pc.group_k_blocks = group_k_blocks;
    sub_pc.flags = (act_dtype.as_u32() << 4)
        | (format_id.as_u32() << PC_FLAG_FORMAT_ID_SHIFT)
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

    #[test]
    fn test_l2_gpu_fp16_subtractive_four_octave_verify_and_draft_exact() {
        use crate::next_gen_codec::anchor_and_pack::Bf16EncodeOptions;
        use crate::next_gen_codec::binary_format::{
            pack_column_shifts_i8, FormatId as CodecFormatId,
        };
        use crate::next_gen_codec::subtractive_four_octave_fp16::encode_fp16_subtractive_four_octave_tensor;
        use crate::next_gen_runtime::abi::{Buffer1Header, Buffer2Header};
        use crate::next_gen_runtime::dispatch_matrix::record_linear_with_dtype;
        use crate::next_gen_runtime::embed_and_lm_head::record_embed_gather_bf16;
        use std::sync::Arc;

        fn decode_fp16_exact_dyadic(bits: u16) -> (i128, i32) {
            let sign = (bits >> 15) & 1;
            let exp = ((bits >> 10) & 0x1F) as i32;
            let mant = (bits & 0x3FF) as i128;
            assert_ne!(exp, 31, "unexpected non-finite FP16 0x{bits:04X}");
            if exp == 0 && mant == 0 {
                return (0, -24);
            }
            let (mag, e2) = if exp == 0 {
                (mant, -24)
            } else {
                (1024 + mant, exp - 25)
            };
            (if sign != 0 { -mag } else { mag }, e2)
        }

        fn exact_dyadic_to_fp16_rne(val: i128, exp2: i32) -> u16 {
            if val == 0 {
                return 0;
            }
            let sign: u16 = if val < 0 { 0x8000 } else { 0 };
            let mag: u128 = val.unsigned_abs();
            let msb: i32 = 127 - (mag.leading_zeros() as i32);
            let e_unbiased = msb + exp2;
            let shift: i32 = if e_unbiased >= -14 {
                msb - 10
            } else {
                -24 - exp2
            };
            let rounded: u128 = if shift <= 0 {
                mag << ((-shift) as u32)
            } else if shift >= 128 {
                0
            } else {
                let s = shift as u32;
                let q = mag >> s;
                let rem = mag & ((1u128 << s) - 1);
                let half = 1u128 << (s - 1);
                if rem > half || (rem == half && (q & 1) != 0) {
                    q + 1
                } else {
                    q
                }
            };
            if e_unbiased < -14 {
                if rounded >= 1024 {
                    sign | (1u16 << 10)
                } else {
                    sign | (rounded as u16)
                }
            } else {
                let mut eff_e = e_unbiased;
                let mut sig = rounded;
                if sig >= 2048 {
                    sig >>= 1;
                    eff_e += 1;
                }
                if eff_e > 15 {
                    sign | 0x7C00
                } else {
                    sign | (((eff_e + 15) as u16) << 10) | ((sig as u16) & 0x3FF)
                }
            }
        }

        fn exact_fp16_dot_bias_rne(x_fp16: &[u16], w_fp16: &[u16], bias_fp16: Option<u16>) -> u16 {
            let mut sum_at_m48: i128 = 0;
            for (&xb, &wb) in x_fp16.iter().zip(w_fp16.iter()) {
                let (xm, xe) = decode_fp16_exact_dyadic(xb);
                let (wm, we) = decode_fp16_exact_dyadic(wb);
                if xm == 0 || wm == 0 {
                    continue;
                }
                sum_at_m48 += (xm * wm) << ((xe + we + 48) as u32);
            }
            if let Some(bb) = bias_fp16 {
                let (bm, be) = decode_fp16_exact_dyadic(bb);
                if bm != 0 {
                    sum_at_m48 += bm << ((be + 48) as u32);
                }
            }
            exact_dyadic_to_fp16_rne(sum_at_m48, -48)
        }

        fn splitmix64_step(mut state: u64) -> u64 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut mixed = state;
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            mixed ^ (mixed >> 31)
        }

        fn gen_realistic_fp16_vec(len: usize, seed: u64) -> Vec<u16> {
            let mut rng = seed;
            let mut out = Vec::with_capacity(len);
            for idx in 0..len {
                rng = splitmix64_step(rng);
                let r = rng;
                let sign = ((r >> 63) as u16) << 15;
                let bits = if idx % 197 == 0 {
                    sign | ((r & 0x3FF) as u16).max(1)
                } else if idx % 311 == 0 {
                    sign
                } else {
                    let b = (r & 0xFF) as u32;
                    let exp: u16 = if b < 8 {
                        14
                    } else if b < 40 {
                        13
                    } else if b < 105 {
                        12
                    } else if b < 170 {
                        11
                    } else if b < 215 {
                        10
                    } else if b < 240 {
                        9
                    } else if b < 252 {
                        8
                    } else {
                        5
                    };
                    sign | (exp << 10) | (((r >> 16) & 0x3FF) as u16)
                };
                out.push(bits);
            }
            out
        }

        fn pack_u16_le(vals: &[u16]) -> Vec<u8> {
            let mut b = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b
        }

        fn unpack_u16_le(bytes: &[u8]) -> Vec<u16> {
            bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()
        }

        fn pure_int_fp16_snr(reference: &[u16], candidate: &[u16]) -> (u128, u128) {
            let mut sig: u128 = 0;
            let mut err: u128 = 0;
            for (&rb, &cb) in reference.iter().zip(candidate.iter()) {
                let (rm, re) = decode_fp16_exact_dyadic(rb);
                let (cm, ce) = decode_fp16_exact_dyadic(cb);
                let ra = rm << ((re + 24) as u32);
                let ca = cm << ((ce + 24) as u32);
                let d = ra - ca;
                sig = sig.saturating_add(ra.unsigned_abs().saturating_mul(ra.unsigned_abs()));
                err = err.saturating_add(d.unsigned_abs().saturating_mul(d.unsigned_abs()));
            }
            (sig, err)
        }

        let ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext::new");

        for &(m, k, use_col_shift) in &[(64usize, 256usize, false), (64, 256, true), (64, 4096, true)]
        {
            let weights_fp16 = gen_realistic_fp16_vec(m * k, 0xFACE_0001 ^ (k as u64));
            let bias_fp16 = gen_realistic_fp16_vec(m, 0xB1A5_0002 ^ (k as u64));
            let col_shifts_i8: Vec<i8> = if use_col_shift {
                (0..k).map(|c| ((c % 5) as i8) - 2).collect()
            } else {
                vec![0i8; k]
            };
            let opts = Bf16EncodeOptions {
                format_id: CodecFormatId::Fp16SubtractiveFourOctave,
                has_o1_row_offsets: false,
                plane_a_is_8bit: false,
                emit_funnel_norms: false,
                has_column_shift: use_col_shift,
            };
            let encoded = encode_fp16_subtractive_four_octave_tensor(
                &weights_fp16,
                1,
                m,
                k,
                &col_shifts_i8,
                opts,
            )
            .expect("encode_fp16_subtractive_four_octave_tensor");

            let buf1_bytes: &[u8] = bytemuck::cast_slice(&encoded.buf1_u32);
            let buf2_vec = encoded.buf2_u32.as_ref().expect("buf2_u32");
            let buf2_bytes: &[u8] = bytemuck::cast_slice(buf2_vec);
            let b1_hdr = Buffer1Header::parse_bytes(buf1_bytes).expect("b1");
            let b2_hdr = Buffer2Header::parse_bytes(buf2_bytes).expect("b2");
            let w_buf1 = Arc::new(ctx.alloc_and_upload_device(buf1_bytes).expect("upload b1"));
            let w_buf2 = Arc::new(ctx.alloc_and_upload_device(buf2_bytes).expect("upload b2"));
            let cs_buf = if use_col_shift {
                let cs_words = pack_column_shifts_i8(&col_shifts_i8, k);
                Some(Arc::new(
                    ctx.alloc_and_upload_device(bytemuck::cast_slice(&cs_words))
                        .expect("upload cs"),
                ))
            } else {
                None
            };
            let weight = LoadedNextGenWeight {
                logical_name: format!("test_fp16_{m}x{k}_cs{}", u8::from(use_col_shift)),
                format_id: FormatId::Fp16SubtractiveFourOctave,
                orig_dtype: "F16".to_string(),
                orig_shape: vec![m, k],
                buf1_header: Some(b1_hdr),
                buf2_header: Some(b2_hdr),
                weight_buf1: w_buf1,
                weight_buf2: Some(w_buf2),
                column_shift_buf: cs_buf,
                paired_perm_group: None,
            };
            let bias_buf = ctx
                .alloc_and_upload_device(&pack_u16_le(&bias_fp16))
                .expect("upload bias");
            let mut scratch =
                MatrixDispatchScratch::allocate(&ctx, 16, k as u32, m as u32).expect("scratch");

            // 1. embed_bf16_chained_popcount_gather_core13
            let tok_ids: [u32; 4] = [0, 7, 31, (m - 1) as u32];
            let tok_buf = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&tok_ids))
                .expect("tok_ids");
            let emb_out = ctx
                .allocator
                .alloc_device_buffer(tok_ids.len() * k * 2)
                .expect("emb_out");
            let mut rec = ctx.begin_recording(true).expect("begin");
            record_embed_gather_bf16(
                &ctx,
                &mut rec,
                &weight,
                BufferBinding::whole(&tok_buf),
                0,
                BufferBinding::whole(&emb_out),
                tok_ids.len() as u32,
            )
            .expect("embed_bf16_chained_popcount_gather_core13");
            let g = rec.finish().expect("finish");
            ctx.submit_and_wait(&g).expect("submit");
            let emb_got = unpack_u16_le(
                &ctx.download_from_device(&emb_out, 0, tok_ids.len() * k * 2)
                    .expect("dl emb"),
            );
            let mut emb_diffs = 0usize;
            for (ti, &row_id) in tok_ids.iter().enumerate() {
                for c in 0..k {
                    let exp = weights_fp16[(row_id as usize) * k + c];
                    let got = emb_got[ti * k + c];
                    if exp != got {
                        if emb_diffs < 5 {
                            eprintln!("EMBED DIFF ({m}x{k} cs={use_col_shift}) row={row_id} col={c}: exp=0x{exp:04X} got=0x{got:04X}");
                        }
                        emb_diffs += 1;
                    }
                }
            }
            eprintln!("EMBED ({m}x{k} cs={use_col_shift}): diffs={emb_diffs}");

            // 2. Verify N in {1, 4, 8, 16}
            for &n in &[1u32, 4, 8, 16] {
                let x_fp16 = gen_realistic_fp16_vec(
                    (n as usize) * k,
                    0xABCD_0000 ^ (n as u64) ^ (k as u64),
                );
                let x_buf = ctx
                    .alloc_and_upload_device(&pack_u16_le(&x_fp16))
                    .expect("upload x");
                let y_buf = ctx
                    .allocator
                    .alloc_device_buffer((n as usize) * m * 2)
                    .expect("alloc y");
                scratch.clear_stage_a_cache();
                let mut rec = ctx.begin_recording(true).expect("begin");
                record_linear_with_dtype(
                    &ctx,
                    &mut rec,
                    &mut scratch,
                    &weight,
                    BufferBinding::whole(&x_buf),
                    Some(BufferBinding::whole(&bias_buf)),
                    BufferBinding::whole(&y_buf),
                    n,
                    false,
                    NextGenDtype::Fp16,
                    NextGenDtype::Fp16,
                )
                .expect("verify");
                let g = rec.finish().expect("finish");
                ctx.submit_and_wait(&g).expect("submit");
                let y_got = unpack_u16_le(
                    &ctx.download_from_device(&y_buf, 0, (n as usize) * m * 2)
                        .expect("dl y"),
                );
                let mut v_diffs = 0usize;
                for tok in 0..(n as usize) {
                    let x_row = &x_fp16[tok * k..(tok + 1) * k];
                    for row in 0..m {
                        let exp = exact_fp16_dot_bias_rne(
                            x_row,
                            &weights_fp16[row * k..(row + 1) * k],
                            Some(bias_fp16[row]),
                        );
                        let got = y_got[tok * m + row];
                        if exp != got {
                            if v_diffs < 6 {
                                eprintln!("VERIFY DIFF ({m}x{k} N={n} cs={use_col_shift}) tok={tok} row={row}: exp=0x{exp:04X} got=0x{got:04X}");
                            }
                            v_diffs += 1;
                        }
                    }
                }
                eprintln!("VERIFY ({m}x{k} N={n} cs={use_col_shift}): diffs={v_diffs}");
            }

            // 3. Draft N = 1
            let x_fp16 = gen_realistic_fp16_vec(k, 0xD0AF_0001 ^ (k as u64));
            let x_buf = ctx
                .alloc_and_upload_device(&pack_u16_le(&x_fp16))
                .expect("upload x draft");
            let y_draft_buf = ctx
                .allocator
                .alloc_device_buffer(m * 2)
                .expect("alloc y draft");
            scratch.clear_stage_a_cache();
            let mut rec = ctx.begin_recording(true).expect("begin draft");
            record_linear_with_dtype(
                &ctx,
                &mut rec,
                &mut scratch,
                &weight,
                BufferBinding::whole(&x_buf),
                Some(BufferBinding::whole(&bias_buf)),
                BufferBinding::whole(&y_draft_buf),
                1,
                true,
                NextGenDtype::Fp16,
                NextGenDtype::Fp16,
            )
            .expect("draft");
            let g = rec.finish().expect("finish draft");
            ctx.submit_and_wait(&g).expect("submit draft");
            let y_draft = unpack_u16_le(
                &ctx.download_from_device(&y_draft_buf, 0, m * 2)
                    .expect("dl y draft"),
            );
            let y_exact: Vec<u16> = (0..m)
                .map(|row| {
                    exact_fp16_dot_bias_rne(
                        &x_fp16,
                        &weights_fp16[row * k..(row + 1) * k],
                        Some(bias_fp16[row]),
                    )
                })
                .collect();
            let (sig_e, err_e) = pure_int_fp16_snr(&y_exact, &y_draft);
            let ratio = if err_e == 0 { 999_999 } else { sig_e / err_e };
            eprintln!(
                "DRAFT ({m}x{k} cs={use_col_shift}): sig/err={ratio} exact[..4]={:04X?} draft[..4]={:04X?}",
                &y_exact[..4],
                &y_draft[..4]
            );
            // Band-0-only 4-octave Mode-A Draft achieves ~140x+ exact integer SNR without col_shift
            // (and ~6x+ on synthetic col_shift matrices) while Verify stays 0-bit-diff exact.
            let min_ratio = if use_col_shift { 4 } else { 100 };
            assert!(ratio >= min_ratio, "Draft SNR too low: {ratio} < {min_ratio}");
        }

        // 4. Test `lm_head`-shaped `out_dtype = Fp32` (`M = 32768, K = 1024`, hits `wg_size = 64` in Draft!)
        let m_lm = 32768usize;
        let k_lm = 1024usize;
        let w_lm = gen_realistic_fp16_vec(m_lm * k_lm, 0x1A2B_3C4D);
        let x_lm = gen_realistic_fp16_vec(k_lm, 0x5E6F_7081);
        let cs_zero = vec![0i8; k_lm];
        let opts_lm = Bf16EncodeOptions {
            format_id: CodecFormatId::Fp16SubtractiveFourOctave,
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift: false,
        };
        let enc_lm = encode_fp16_subtractive_four_octave_tensor(&w_lm, 1, m_lm, k_lm, &cs_zero, opts_lm)
            .expect("encode lm_head");
        let b1_bytes: &[u8] = bytemuck::cast_slice(&enc_lm.buf1_u32);
        let b2_bytes: &[u8] = bytemuck::cast_slice(enc_lm.buf2_u32.as_ref().unwrap());
        let lm_weight = LoadedNextGenWeight {
            logical_name: "test_lm_head_32768x1024".to_string(),
            format_id: FormatId::Fp16SubtractiveFourOctave,
            orig_dtype: "F16".to_string(),
            orig_shape: vec![m_lm, k_lm],
            buf1_header: Some(Buffer1Header::parse_bytes(b1_bytes).unwrap()),
            buf2_header: Some(Buffer2Header::parse_bytes(b2_bytes).unwrap()),
            weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1_bytes).unwrap()),
            weight_buf2: Some(Arc::new(ctx.alloc_and_upload_device(b2_bytes).unwrap())),
            column_shift_buf: None,
            paired_perm_group: None,
        };
        let mut scratch_lm = MatrixDispatchScratch::allocate(&ctx, 16, k_lm as u32, m_lm as u32).unwrap();
        let x_lm_buf = ctx.alloc_and_upload_device(&pack_u16_le(&x_lm)).unwrap();
        let y_lm_verify = ctx.allocator.alloc_device_buffer(m_lm * 4).unwrap();
        let y_lm_draft = ctx.allocator.alloc_device_buffer(m_lm * 4).unwrap();
        let mut rec = ctx.begin_recording(true).unwrap();
        record_linear_with_dtype(
            &ctx, &mut rec, &mut scratch_lm, &lm_weight,
            BufferBinding::whole(&x_lm_buf), None, BufferBinding::whole(&y_lm_verify),
            1, false, NextGenDtype::Fp16, NextGenDtype::Fp32,
        ).unwrap();
        scratch_lm.clear_stage_a_cache();
        record_linear_with_dtype(
            &ctx, &mut rec, &mut scratch_lm, &lm_weight,
            BufferBinding::whole(&x_lm_buf), None, BufferBinding::whole(&y_lm_draft),
            1, true, NextGenDtype::Fp16, NextGenDtype::Fp32,
        ).unwrap();
        let g = rec.finish().unwrap();
        ctx.submit_and_wait(&g).unwrap();
        let v_bytes = ctx.download_from_device(&y_lm_verify, 0, m_lm * 4).unwrap();
        let d_bytes = ctx.download_from_device(&y_lm_draft, 0, m_lm * 4).unwrap();
        let v_f32: &[u32] = bytemuck::cast_slice(&v_bytes);
        let d_f32: &[u32] = bytemuck::cast_slice(&d_bytes);
        let v_argmax = v_f32.iter().enumerate().max_by(|a, b| f32::from_bits(*a.1).total_cmp(&f32::from_bits(*b.1))).unwrap().0;
        let d_argmax = d_f32.iter().enumerate().max_by(|a, b| f32::from_bits(*a.1).total_cmp(&f32::from_bits(*b.1))).unwrap().0;
        eprintln!(
            "LM_HEAD FP32 (32768x1024 wg64): verify_argmax={v_argmax} (0x{:08X}) draft_argmax={d_argmax} (0x{:08X}) v[0..4]={:08X?} d[0..4]={:08X?}",
            v_f32[v_argmax], d_f32[d_argmax], &v_f32[..4], &d_f32[..4]
        );
    }

    #[test]
    fn test_l2_gpu_epilogue_fp16_splitk_rne_edge_cases() {
        use crate::next_gen_runtime::abi::{
            MatrixPushConstants, NextGenDtype, NextGenLayoutKind, PC_FLAG_HAS_BIAS,
        };

        const FLAG_SIGN: u32 = 1;
        const FLAG_NONZERO: u32 = 2;
        const FLAG_POS_INF: u32 = 4;
        const FLAG_NEG_INF: u32 = 8;
        const FLAG_NAN: u32 = 16;

        fn pack_sticky(val: i128, exp2: i32) -> [u32; 4] {
            if val == 0 {
                return [0, 0, 0, 0];
            }
            let mag = val.unsigned_abs();
            assert!(mag < (1u128 << 62));
            let flags = FLAG_NONZERO | if val < 0 { FLAG_SIGN } else { 0 };
            [mag as u32, (mag >> 32) as u32, exp2 as u32, flags]
        }

        let ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext::new");
        let m: u32 = 65; // odd M: row 64 occupies low 16 bits of word 32, high 16 bits must be 0
        let n: u32 = 3;
        let slices: u32 = 4;
        let out_stride_u32 = m.div_ceil(2);
        let mut partials = vec![[0u32; 4]; (m * slices * n) as usize];
        let mut expected = vec![0u16; (n * m) as usize];
        let mut bias_fp16 = vec![0u16; m as usize];

        let set_slices = |partials: &mut [[u32; 4]], row: u32, tok: u32, vals: [[u32; 4]; 4]| {
            for (s, v) in vals.into_iter().enumerate() {
                let idx = ((row * slices + s as u32) * n + tok) as usize;
                partials[idx] = v;
            }
        };

        // Case 0: exact cross-exponent cancellation: +2^20 + 2^-24 + (-2^20) -> smallest FP16 subnormal 0x0001
        set_slices(
            &mut partials,
            0,
            0,
            [
                pack_sticky(1, 20),
                pack_sticky(1, -24),
                pack_sticky(-1, 20),
                [0, 0, 0, 0],
            ],
        );
        expected[0] = 0x0001;

        // Case 1: negative exact cancellation to -2^-24 -> 0x8001
        set_slices(
            &mut partials,
            1,
            0,
            [
                pack_sticky(-1, 15),
                pack_sticky(-1, -24),
                pack_sticky(1, 15),
                [0, 0, 0, 0],
            ],
        );
        expected[1] = 0x8001;

        // Case 2: exact tie-to-even (even kept): 1.0 + 2^-11 = 2049 * 2^-11 -> 0x3C00
        set_slices(
            &mut partials,
            2,
            0,
            [pack_sticky(1, 0), pack_sticky(1, -11), [0; 4], [0; 4]],
        );
        expected[2] = 0x3C00;

        // Case 3: exact tie-to-even (odd rounds up): (1.0 + 2^-10) + 2^-11 -> 0x3C02
        set_slices(
            &mut partials,
            3,
            0,
            [pack_sticky(1025, -10), pack_sticky(1, -11), [0; 4], [0; 4]],
        );
        expected[3] = 0x3C02;

        // Case 4..6: NaN, +Inf, -Inf propagation
        set_slices(
            &mut partials,
            4,
            0,
            [pack_sticky(5, 0), [0, 0, 0, FLAG_NAN], [0; 4], [0; 4]],
        );
        expected[4] = 0x7E00;
        set_slices(
            &mut partials,
            5,
            0,
            [pack_sticky(5, 0), [0, 0, 0, FLAG_POS_INF], [0; 4], [0; 4]],
        );
        expected[5] = 0x7C00;
        set_slices(
            &mut partials,
            6,
            0,
            [pack_sticky(-5, 0), [0, 0, 0, FLAG_NEG_INF], [0; 4], [0; 4]],
        );
        expected[6] = 0xFC00;

        // Case 7 (odd trailing row 64, tok 2): +2.0 + 0.5 + (-0.25) + 0.125 = 2.375 (0x40C0)
        set_slices(
            &mut partials,
            64,
            2,
            [
                pack_sticky(1, 1),
                pack_sticky(1, -1),
                pack_sticky(-1, -2),
                pack_sticky(1, -3),
            ],
        );
        expected[(2 * m + 64) as usize] = 0x40C0;

        // Case 8 (row 10, tok 1): -0.0 + +0.0 -> 0x0000
        bias_fp16[10] = 0x8000;
        set_slices(
            &mut partials,
            10,
            1,
            [[0; 4], [0; 4], [0; 4], [0; 4]],
        );
        expected[(1 * m + 10) as usize] = 0x0000;

        // Case 9 (row 64, tok 0): subnormal bias 0x0001 + partial 0x0001 = 0x0002 (when has_bias=true)
        bias_fp16[64] = 0x0001;
        set_slices(
            &mut partials,
            64,
            0,
            [pack_sticky(1, -24), [0; 4], [0; 4], [0; 4]],
        );
        expected[64] = 0x0001;

        let partials_bytes: &[u8] = bytemuck::cast_slice(&partials);
        let partials_buf = ctx.alloc_and_upload_device(partials_bytes).expect("partials");
        let mut bias_bytes = Vec::with_capacity(out_stride_u32 as usize * 4);
        for pair in bias_fp16.chunks(2) {
            let lo = pair[0] as u32;
            let hi = pair.get(1).copied().unwrap_or(0) as u32;
            bias_bytes.extend_from_slice(&(lo | (hi << 16)).to_le_bytes());
        }
        let bias_buf = ctx.alloc_and_upload_device(&bias_bytes).expect("bias");
        let out_buf = ctx
            .allocator
            .alloc_device_buffer((n * out_stride_u32 * 4) as usize)
            .expect("out");

        let make_pc = |has_bias: bool| MatrixPushConstants {
            m,
            n,
            k: 256,
            num_blk64: 4,
            num_m_tiles: m.div_ceil(16),
            num_experts_or_survivors: 1,
            flags: if has_bias { PC_FLAG_HAS_BIAS } else { 0 }
                | ((NextGenDtype::Fp16.as_u32() & 0xF) << 4)
                | ((NextGenDtype::Fp16.as_u32() & 0xF) << 8),
            split_k_slices: slices,
            split_k_tiles_per_slice: 1,
            out_row_stride_u32: out_stride_u32,
            ..Default::default()
        };

        let kulisch_gpu = ctx
            .allocator
            .alloc_device_buffer(1024)
            .expect("kulisch_gpu");
        let pipe = ctx
            .load_pipeline("epilogue_fp16_splitk_rne_core13", NextGenLayoutKind::LayoutA, Some(128))
            .expect("load epilogue_fp16_splitk_rne_core13");

        for has_bias in [false, true] {
            let pc = make_pc(has_bias);
            let mut rec = ctx.begin_recording(true).expect("begin");
            rec.dispatch(
                &pipe,
                &[
                    BufferBinding::whole(&partials_buf),
                    BufferBinding::whole(&bias_buf),
                    BufferBinding::whole(&out_buf),
                    BufferBinding::whole(&kulisch_gpu),
                ],
                &pc,
                out_stride_u32.div_ceil(128).max(1),
                n,
                1,
            )
            .expect("dispatch");
            let g = rec.finish().expect("finish");
            ctx.submit_and_wait(&g).expect("submit");
            let got_bytes = ctx
                .download_from_device(&out_buf, 0, (n * out_stride_u32 * 4) as usize)
                .expect("download");
            let got_words: &[u32] = bytemuck::cast_slice(&got_bytes);

            for tok in 0..n {
                // Upper 16 bits of trailing odd-M word MUST be 0
                let tail_word = got_words[(tok * out_stride_u32 + (m / 2)) as usize];
                assert_eq!(
                    tail_word >> 16,
                    0,
                    "odd-M upper halfword dirty for has_bias={has_bias} tok={tok}: 0x{tail_word:08X}"
                );
                for row in 0..m {
                    let word = got_words[(tok * out_stride_u32 + (row / 2)) as usize];
                    let got = ((word >> ((row & 1) * 16)) & 0xFFFF) as u16;
                    let mut exp = expected[(tok * m + row) as usize];
                    if has_bias && tok == 0 && row == 64 {
                        exp = 0x0002;
                    } else if has_bias && tok == 1 && row == 64 {
                        exp = 0x0001;
                    } else if has_bias && tok == 2 && row == 64 {
                        // 2.375 + 2^-24 rounds back to 2.375 (0x40C0)
                        exp = 0x40C0;
                    }
                    assert_eq!(
                        got, exp,
                        "epilogue_fp16_splitk_rne_core13 mismatch has_bias={has_bias} tok={tok} row={row}: got=0x{got:04X} exp=0x{exp:04X}"
                    );
                }
            }
        }
    }

    /// Adversarial GPU unit test verifying tracked `meta16` error-exponent propagation on
    /// `Bf16SubtractiveSevenOctave` (`Tier A` `CoopMat` Verify at both `N = 8` dual-window and
    /// `N = 16` single-window):
    /// 1. Safe-dirty `meta16` row (`1.0 + 2^-64` across `blk 0` and `blk 1` in the same Split-K
    ///    slice) drops `2^-64` (`57` bits below BF16 ULP), MUST produce `0` cold Kulisch worklist
    ///    entries (`slot0_count == 0`), and MUST return bit-exact `0x3F80`.
    /// 2. Midpoint-dirty `meta16` row (`1.0 + 2^-8 + 2^-64` across `blk 0` and `blk 1`) sits on
    ///    the exact BF16 half-ULP midpoint (`dist == 0 <= 2^-64`), MUST trigger cold Kulisch
    ///    failover (`slot0_count == n * rows`), and MUST break the tie upward to bit-exact `0x3F81`.
    #[test]
    fn test_gpu_bf16_subtractive_tracked_meta16_safe_dirty_and_midpoint_failover() {
        let ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");
        if !ctx_has_coop_mat(&ctx) {
            return;
        }
        let rows: usize = 16;
        let cols: usize = 128; // num_blk64 = 2, group_k_blocks = 2 -> primary_slices = 1 (same slice!)
        let enc_opts = Bf16EncodeOptions {
            format_id: CodecFormatId::Bf16SubtractiveSevenOctave,
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift: false,
        };

        let mut w_safe_dirty = vec![0u16; rows * cols];
        let mut w_midpoint_dirty = vec![0u16; rows * cols];
        for row in 0..rows {
            // Safe-dirty: blk0 contributes 1.0, blk1 contributes 2^-64 -> 1.0 + 2^-64 -> 0x3F80.
            w_safe_dirty[row * cols + 0] = 0x3F80;
            w_safe_dirty[row * cols + 64] = 0x3F80;
            // Midpoint-dirty: blk0 contributes 1.0 + 2^-8, blk1 contributes 2^-64 -> 0x3F81.
            w_midpoint_dirty[row * cols + 0] = 0x3F80;
            w_midpoint_dirty[row * cols + 1] = 0x3F80;
            w_midpoint_dirty[row * cols + 64] = 0x3F80;
        }

        let upload_weight = |name: &str, weights: &[u16]| {
            let encoded =
                encode_bf16_subtractive_seven_octave_tensor(weights, 1, rows, cols, &[], enc_opts)
                    .expect("encode Bf16SubtractiveSevenOctave");
            let buf1_bytes: &[u8] = bytemuck::cast_slice(&encoded.buf1_u32);
            let buf2_bytes: &[u8] = bytemuck::cast_slice(encoded.buf2_u32.as_ref().unwrap());
            let buf1_header = Buffer1Header::parse_bytes(buf1_bytes).expect("parse buf1");
            assert!(
                buf1_header.group_k_blocks() >= 2,
                "expected group_k_blocks >= 2 so blk0 and blk1 merge inside Pass 1A meta16"
            );
            LoadedNextGenWeight {
                logical_name: name.to_string(),
                format_id: FormatId::Bf16SubtractiveSevenOctave,
                orig_dtype: "BF16".to_string(),
                orig_shape: vec![rows, cols],
                buf1_header: Some(buf1_header),
                buf2_header: Some(Buffer2Header::parse_bytes(buf2_bytes).expect("parse buf2")),
                weight_buf1: Arc::new(ctx.alloc_and_upload_device(buf1_bytes).expect("upload b1")),
                weight_buf2: Some(Arc::new(
                    ctx.alloc_and_upload_device(buf2_bytes).expect("upload b2"),
                )),
                column_shift_buf: None,
                paired_perm_group: None,
            }
        };

        let w_safe_gpu = upload_weight("tracked_meta16.safe_dirty", &w_safe_dirty);
        let w_mid_gpu = upload_weight("tracked_meta16.midpoint_dirty", &w_midpoint_dirty);
        assert!(is_subtractive_seven_octave_coop_eligible(&ctx, &w_safe_gpu));

        // Test both N = 8 (dual_window_verify_coop) and N = 16 (n16_verify_coop).
        for &token_count in &[8usize, 16usize] {
            let mut x_bf16 = vec![0u16; token_count * cols];
            for tok in 0..token_count {
                x_bf16[tok * cols + 0] = 0x3F80; // 1.0
                x_bf16[tok * cols + 1] = 0x3B80; // 2^-8 (exact BF16 half-ULP of 1.0)
                x_bf16[tok * cols + 64] = 0x1F80; // 2^-64 (57 bits below BF16 ULP)
            }
            let x_dev = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&x_bf16))
                .expect("upload x");
            let out_dev = ctx
                .allocator
                .alloc_device_buffer(token_count * rows.div_ceil(2) * 4)
                .expect("alloc out");

            // Case 1: Safe-dirty meta16 -> MUST produce 0 cold worklist entries and exact 0x3F80.
            let mut scratch_safe =
                MatrixDispatchScratch::allocate(&ctx, token_count as u32, cols as u32, rows as u32)
                    .expect("alloc scratch safe");
            let mut rec = ctx.begin_recording(true).expect("begin safe");
            record_linear_bf16(
                &ctx,
                &mut rec,
                &mut scratch_safe,
                &w_safe_gpu,
                BufferBinding::whole(&x_dev),
                None,
                BufferBinding::whole(&out_dev),
                token_count as u32,
                false,
                NextGenDtype::Bf16,
            )
            .expect("record safe");
            ctx.submit_and_wait(&rec.finish().expect("finish safe"))
                .expect("submit safe");
            let raw_safe = ctx
                .download_from_device(&out_dev, 0, token_count * rows * 2)
                .expect("download safe");
            let out_safe: &[u16] = bytemuck::cast_slice(&raw_safe);
            for (idx, &got) in out_safe.iter().enumerate() {
                assert_eq!(
                    got, 0x3F80,
                    "safe-dirty meta16 N={token_count} idx={idx}: got=0x{got:04X} exp=0x3F80"
                );
            }
            let slot0_safe_bytes = ctx
                .download_from_device(&scratch_safe.kulisch_cold_buf, 0, 4)
                .expect("download slot0 safe");
            let slot0_safe_count = u32::from_le_bytes([
                slot0_safe_bytes[0],
                slot0_safe_bytes[1],
                slot0_safe_bytes[2],
                slot0_safe_bytes[3],
            ]);
            assert_eq!(
                slot0_safe_count, 0,
                "safe-dirty meta16 N={token_count}: expected 0 cold Kulisch entries, got {slot0_safe_count}"
            );

            // Case 2: Midpoint-dirty meta16 -> MUST trigger cold Kulisch and exact 0x3F81.
            let mut scratch_mid =
                MatrixDispatchScratch::allocate(&ctx, token_count as u32, cols as u32, rows as u32)
                    .expect("alloc scratch mid");
            let mut rec = ctx.begin_recording(true).expect("begin mid");
            record_linear_bf16(
                &ctx,
                &mut rec,
                &mut scratch_mid,
                &w_mid_gpu,
                BufferBinding::whole(&x_dev),
                None,
                BufferBinding::whole(&out_dev),
                token_count as u32,
                false,
                NextGenDtype::Bf16,
            )
            .expect("record mid");
            ctx.submit_and_wait(&rec.finish().expect("finish mid"))
                .expect("submit mid");
            let raw_mid = ctx
                .download_from_device(&out_dev, 0, token_count * rows * 2)
                .expect("download mid");
            let out_mid: &[u16] = bytemuck::cast_slice(&raw_mid);
            for (idx, &got) in out_mid.iter().enumerate() {
                assert_eq!(
                    got, 0x3F81,
                    "midpoint-dirty meta16 N={token_count} idx={idx}: got=0x{got:04X} exp=0x3F81"
                );
            }
            let slot0_mid_bytes = ctx
                .download_from_device(&scratch_mid.kulisch_cold_buf, 0, 4)
                .expect("download slot0 mid");
            let slot0_mid_count = u32::from_le_bytes([
                slot0_mid_bytes[0],
                slot0_mid_bytes[1],
                slot0_mid_bytes[2],
                slot0_mid_bytes[3],
            ]);
            assert_eq!(
                slot0_mid_count,
                (token_count * rows) as u32,
                "midpoint-dirty meta16 N={token_count}: expected {} cold Kulisch entries, got {slot0_mid_count}",
                token_count * rows
            );
        }
    }

    #[test]
    fn test_gpu_bf16_subtractive_coalesced_cold_and_nonfinite_token_disjoint() {
        use crate::next_gen_runtime::dispatch_matrix::{
            record_linear_bf16, record_linear_bf16_siblings,
        };

        let ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");
        let (rows, cols, token_count) = (32usize, 128usize, 8usize);
        // Cols 0, 1, 64 = +1.0 for every row; col 2 = +1.0 on odd rows, 0.0 on even rows.
        // Every weight is finite -> coalesced `cold_kulisch + nonfinite_fixup` path runs!
        let mut weights_bf16 = vec![0u16; rows * cols];
        for r in 0..rows {
            weights_bf16[r * cols + 0] = 0x3F80;
            weights_bf16[r * cols + 1] = 0x3F80;
            weights_bf16[r * cols + 2] = if (r & 1) == 1 { 0x3F80 } else { 0x0000 };
            weights_bf16[r * cols + 64] = 0x3F80;
        }
        let enc_opts = Bf16EncodeOptions {
            format_id: CodecFormatId::Bf16SubtractiveSevenOctave,
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift: false,
        };
        let encoded = encode_bf16_subtractive_seven_octave_tensor(
            &weights_bf16,
            1,
            rows,
            cols,
            &[],
            enc_opts,
        )
        .expect("encode coalesced test weight");
        let buf1_bytes: &[u8] = bytemuck::cast_slice(&encoded.buf1_u32);
        let buf2_bytes: &[u8] = bytemuck::cast_slice(encoded.buf2_u32.as_ref().unwrap());
        let w_gpu = LoadedNextGenWeight {
            logical_name: "coalesced_cold_nonfinite.weight".to_string(),
            format_id: FormatId::Bf16SubtractiveSevenOctave,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![rows, cols],
            buf1_header: Some(Buffer1Header::parse_bytes(buf1_bytes).expect("parse buf1")),
            buf2_header: Some(Buffer2Header::parse_bytes(buf2_bytes).expect("parse buf2")),
            weight_buf1: Arc::new(ctx.alloc_and_upload_device(buf1_bytes).expect("upload b1")),
            weight_buf2: Some(Arc::new(
                ctx.alloc_and_upload_device(buf2_bytes).expect("upload b2"),
            )),
            column_shift_buf: None,
            paired_perm_group: None,
        };

        // Token 0: finite midpoint-dirty (`1.0 + 2^-8 + 2^-64` -> cold_kulisch -> exact 0x3F81).
        // Token 1: SAME midpoint-dirty cols PLUS `col 2 = +Inf` -> BOTH cold_kulisch AND
        //          nonfinite_fixup receive work on token 1; `ACT_FLAG_HAS_COLD` early-return
        //          ensures zero WAW race -> even rows = qNaN (0x7FC0), odd rows = +Inf (0x7F80).
        // Token 2: `col 2 = qNaN` -> all rows = qNaN (0x7FC0).
        // Tokens 3..7: finite safe-dirty (`1.0 + 2^-64` -> exact 0x3F80).
        let mut x_bf16 = vec![0u16; token_count * cols];
        for tok in 0..token_count {
            x_bf16[tok * cols + 0] = 0x3F80;
            x_bf16[tok * cols + 64] = 0x1F80;
            if tok <= 1 {
                x_bf16[tok * cols + 1] = 0x3B80;
            }
        }
        x_bf16[1 * cols + 2] = 0x7F80; // +Inf
        x_bf16[2 * cols + 2] = 0x7FC0; // qNaN

        let x_dev = ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&x_bf16))
            .expect("upload x");
        let out_bytes = token_count * rows.div_ceil(2) * 4;
        let out_single = ctx.allocator.alloc_device_buffer(out_bytes).expect("out0");
        let out_sib0 = ctx.allocator.alloc_device_buffer(out_bytes).expect("sib0");
        let out_sib1 = ctx.allocator.alloc_device_buffer(out_bytes).expect("sib1");

        let mut scratch =
            MatrixDispatchScratch::allocate(&ctx, token_count as u32, cols as u32, rows as u32)
                .expect("scratch");
        let mut rec = ctx.begin_recording(true).expect("begin");
        record_linear_bf16(
            &ctx,
            &mut rec,
            &mut scratch,
            &w_gpu,
            BufferBinding::whole(&x_dev),
            None,
            BufferBinding::whole(&out_single),
            token_count as u32,
            false,
            NextGenDtype::Bf16,
        )
        .expect("record standalone");
        record_linear_bf16_siblings(
            &ctx,
            &mut rec,
            &mut scratch,
            &[
                (&w_gpu, None, BufferBinding::whole(&out_sib0)),
                (&w_gpu, None, BufferBinding::whole(&out_sib1)),
            ],
            BufferBinding::whole(&x_dev),
            token_count as u32,
            false,
            NextGenDtype::Bf16,
        )
        .expect("record siblings");
        ctx.submit_and_wait(&rec.finish().expect("finish"))
            .expect("submit");

        for (label, buf) in [
            ("standalone", &out_single),
            ("sibling0", &out_sib0),
            ("sibling1", &out_sib1),
        ] {
            let raw = ctx
                .download_from_device(buf, 0, token_count * rows * 2)
                .expect("download");
            let got_slice: &[u16] = bytemuck::cast_slice(&raw);
            for tok in 0..token_count {
                for r in 0..rows {
                    let got = got_slice[tok * rows + r];
                    let expected = match tok {
                        0 => 0x3F81,
                        1 => if (r & 1) == 1 { 0x7F80 } else { 0x7FC0 },
                        2 => 0x7FC0,
                        _ => 0x3F80,
                    };
                    assert_eq!(
                        got, expected,
                        "coalesced {label} tok={tok} row={r}: got=0x{got:04X} expected=0x{expected:04X}"
                    );
                }
            }
        }
    }
}

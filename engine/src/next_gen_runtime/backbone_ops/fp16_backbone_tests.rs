// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Focused GPU bit-exact parity unit tests for the 6 pure-FP16 `backbone/` shaders
//! (`elem_residual_add_fp16`, `backbone_layernorm_fp16`, `backbone_add3_layernorm_fp16`,
//! `rope_gptneox_interleaved_qkv_cache_fp16`, `attn_decode_n1_gqa_fp16`, and
//! `attn_batched_gqa_fp16`) against the generic multi-dtype `F16` backbone reference paths.
//!
//! Used by: `crate::next_gen_runtime::backbone_ops` (`#[cfg(test)]`).
//! Calls: `super::{record_add3_layernorm_pair_fp16, record_add3_layernorm_single_fp16,
//!        record_elem_residual_add, record_gqa_causal_attention, record_layernorm,
//!        record_rope_gptneox_qkv_cache_no_barrier, BACKBONE_DTYPE_F16}`,
//!        `crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext}`.

use super::{
    elem_residual_and_fusion_dtypes_packed, record_add3_layernorm_pair_fp16,
    record_add3_layernorm_single_fp16, record_elem_residual_add, record_gqa_causal_attention,
    record_layernorm, record_rope_gptneox_qkv_cache_no_barrier, BACKBONE_DTYPE_F16,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GenericElemFusionPush {
    op_kind: u32,
    count: u32,
    dim0: u32,
    dim1: u32,
    dim2: u32,
    dtypes_packed: u32,
    flags: u32,
    param0: u32,
    param1: u32,
    alpha_bits: u32,
    beta_bits: u32,
}

/// Dispatch the generic multi-dtype `elem_residual_and_fusion` reference shader for `add2`/`add3`.
#[allow(clippy::too_many_arguments)]
fn record_generic_elem_residual_ref(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    op_kind: u32,
    buf_a: BufferBinding,
    buf_b: BufferBinding,
    buf_c: Option<BufferBinding>,
    buf_out: BufferBinding,
    elem_count: u32,
    dtypes_packed: u32,
) -> Result<(), String> {
    let pipe = ctx.load_backbone_pipeline(
        "elem_residual_and_fusion",
        4,
        core::mem::size_of::<GenericElemFusionPush>() as u32,
    )?;
    let push_consts = GenericElemFusionPush {
        op_kind,
        count: elem_count,
        dim0: 0,
        dim1: 0,
        dim2: 0,
        dtypes_packed,
        flags: 0,
        param0: 0,
        param1: 0,
        alpha_bits: 1.0f32.to_bits(),
        beta_bits: 1.0f32.to_bits(),
    };
    let local_size_x = ctx.profile.default_local_size_x.max(64);
    let grid_x = elem_count.div_ceil(local_size_x);
    let dummy = ctx.dummy_binding();
    rec.dispatch_raw_pc(
        &pipe,
        &[buf_a, buf_b, buf_c.unwrap_or(dummy), buf_out],
        bytemuck::bytes_of(&push_consts),
        grid_x,
        1,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Generate deterministic finite FP16 bit patterns spanning subnormals, normal values,
/// negative numbers, and multi-octave exponents using pure integer mixing (zero floats).
fn deterministic_fp16_pattern(count: usize, seed: u32) -> Vec<u16> {
    let mut state = seed ^ 0x9E37_79B9;
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let sign = ((state >> 31) & 1) as u16;
        let exp = match idx % 17 {
            0 => 0u16,                         // subnormal / zero
            1 => 15u16,                        // 1.x
            2 => 20u16,                        // ~32.x
            3 => 10u16,                        // ~0.03x
            _ => (8 + ((state >> 20) % 14)) as u16, // exponents 8..21 (safe finite span)
        };
        let mant = ((state >> 8) & 0x03FF) as u16;
        out.push((sign << 15) | (exp << 10) | mant);
    }
    out
}

/// Download a `u16` slice from a device buffer of `elem_count` FP16 elements.
fn download_fp16(ctx: &NextGenVulkanContext, buf: &crate::backends::vulkan::VulkanBuffer, elem_count: usize) -> Vec<u16> {
    let byte_len = elem_count * 2;
    let raw = ctx.download_from_device(buf, 0, byte_len).expect("download_from_device");
    bytemuck::cast_slice::<u8, u16>(&raw).to_vec()
}

/// Verify `elem_residual_add_fp16` (`add2` and `add3`, both even and odd element counts)
/// is 100% bit-identical to generic `elem_residual_and_fusion` in `F16` mode.
#[test]
fn test_gpu_fp16_elem_residual_add_bit_exact() {
    let ctx = NextGenVulkanContext::new().expect("Vulkan context init");
    let dtypes_packed = elem_residual_and_fusion_dtypes_packed(
        BACKBONE_DTYPE_F16,
        BACKBONE_DTYPE_F16,
        BACKBONE_DTYPE_F16,
        BACKBONE_DTYPE_F16,
    );

    for &elem_count in &[128usize, 127usize] {
        let vec_a = deterministic_fp16_pattern(elem_count, 0x101);
        let vec_b = deterministic_fp16_pattern(elem_count, 0x202);
        let vec_c = deterministic_fp16_pattern(elem_count, 0x303);
        let alloc_bytes = elem_count.div_ceil(2) * 4;

        let buf_a = ctx.alloc_and_upload_device(bytemuck::cast_slice(&vec_a)).unwrap();
        let buf_b = ctx.alloc_and_upload_device(bytemuck::cast_slice(&vec_b)).unwrap();
        let buf_c = ctx.alloc_and_upload_device(bytemuck::cast_slice(&vec_c)).unwrap();
        let out_fast = ctx.allocator.alloc_device_buffer(alloc_bytes).unwrap();
        let out_ref = ctx.allocator.alloc_device_buffer(alloc_bytes).unwrap();

        for &use_add3 in &[false, true] {
            let mut rec = ctx.begin_recording(true).unwrap();
            record_elem_residual_add(
                &ctx,
                &mut rec,
                BufferBinding::whole(&buf_a),
                BufferBinding::whole(&buf_b),
                if use_add3 { Some(BufferBinding::whole(&buf_c)) } else { None },
                BufferBinding::whole(&out_fast),
                elem_count as u32,
                BACKBONE_DTYPE_F16,
            )
            .unwrap();
            record_generic_elem_residual_ref(
                &ctx,
                &mut rec,
                u32::from(use_add3),
                BufferBinding::whole(&buf_a),
                BufferBinding::whole(&buf_b),
                if use_add3 { Some(BufferBinding::whole(&buf_c)) } else { None },
                BufferBinding::whole(&out_ref),
                elem_count as u32,
                dtypes_packed,
            )
            .unwrap();
            let graph = rec.finish().unwrap();
            ctx.submit_and_wait(&graph).unwrap();

            let fast_vals = download_fp16(&ctx, &out_fast, elem_count);
            let ref_vals = download_fp16(&ctx, &out_ref, elem_count);
            assert_eq!(
                fast_vals, ref_vals,
                "elem_residual_add_fp16 mismatch (elem_count={elem_count}, use_add3={use_add3})"
            );
        }
    }
}

/// Verify `backbone_layernorm_fp16` and `backbone_add3_layernorm_fp16` (both pair mode
/// and `single_ln_only` `ln_f` mode) are 100% bit-identical to generic `elem_residual_and_fusion`
/// + `backbone_layernorm`.
#[test]
fn test_gpu_fp16_layernorm_and_add3_layernorm_bit_exact() {
    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct GenericLayerNormPush {
        n: u32,
        d: u32,
        dtypes_packed: u32,
        flags: u32,
        eps_bits: u32,
        row_stride: u32,
    }

    let ctx = NextGenVulkanContext::new().expect("Vulkan context init");
    let num_rows: usize = 2;
    let hidden_dim: usize = 128;
    let total_elems = num_rows * hidden_dim;
    let eps_bits = 1e-5f32.to_bits();

    let hidden_init = deterministic_fp16_pattern(total_elems, 0x404);
    let attn_vals = deterministic_fp16_pattern(total_elems, 0x505);
    let mlp_vals = deterministic_fp16_pattern(total_elems, 0x606);
    let weight1 = deterministic_fp16_pattern(hidden_dim, 0x707);
    let bias1 = deterministic_fp16_pattern(hidden_dim, 0x808);
    let weight2 = deterministic_fp16_pattern(hidden_dim, 0x909);
    let bias2 = deterministic_fp16_pattern(hidden_dim, 0xA0A);

    let buf_hidden_fast = ctx.alloc_and_upload_device(bytemuck::cast_slice(&hidden_init)).unwrap();
    let buf_hidden_ref = ctx.alloc_and_upload_device(bytemuck::cast_slice(&hidden_init)).unwrap();
    let buf_attn = ctx.alloc_and_upload_device(bytemuck::cast_slice(&attn_vals)).unwrap();
    let buf_mlp = ctx.alloc_and_upload_device(bytemuck::cast_slice(&mlp_vals)).unwrap();
    let buf_w1 = ctx.alloc_and_upload_device(bytemuck::cast_slice(&weight1)).unwrap();
    let buf_b1 = ctx.alloc_and_upload_device(bytemuck::cast_slice(&bias1)).unwrap();
    let buf_w2 = ctx.alloc_and_upload_device(bytemuck::cast_slice(&weight2)).unwrap();
    let buf_b2 = ctx.alloc_and_upload_device(bytemuck::cast_slice(&bias2)).unwrap();

    let out1_fast = ctx.allocator.alloc_device_buffer(total_elems * 2).unwrap();
    let out2_fast = ctx.allocator.alloc_device_buffer(total_elems * 2).unwrap();
    let out1_ref = ctx.allocator.alloc_device_buffer(total_elems * 2).unwrap();
    let out2_ref = ctx.allocator.alloc_device_buffer(total_elems * 2).unwrap();
    let out_ln_fast = ctx.allocator.alloc_device_buffer(total_elems * 2).unwrap();
    let out_ln_ref = ctx.allocator.alloc_device_buffer(total_elems * 2).unwrap();

    // 1. Standalone `backbone_layernorm_fp16` vs generic `backbone_layernorm`.
    let generic_ln_pipe = ctx
        .load_backbone_pipeline("backbone_layernorm", 4, core::mem::size_of::<GenericLayerNormPush>() as u32)
        .unwrap();
    let ln_dtypes_packed = BACKBONE_DTYPE_F16
        | (BACKBONE_DTYPE_F16 << 8)
        | (BACKBONE_DTYPE_F16 << 16)
        | (BACKBONE_DTYPE_F16 << 24);
    let ln_push = GenericLayerNormPush {
        n: num_rows as u32,
        d: hidden_dim as u32,
        dtypes_packed: ln_dtypes_packed,
        flags: 1,
        eps_bits,
        row_stride: hidden_dim as u32,
    };

    let mut rec = ctx.begin_recording(true).unwrap();
    record_layernorm(
        &ctx,
        &mut rec,
        BufferBinding::whole(&buf_hidden_fast),
        BufferBinding::whole(&buf_w1),
        Some(BufferBinding::whole(&buf_b1)),
        BufferBinding::whole(&out_ln_fast),
        num_rows as u32,
        hidden_dim as u32,
        eps_bits,
        BACKBONE_DTYPE_F16,
    )
    .unwrap();
    rec.dispatch_raw_pc(
        &generic_ln_pipe,
        &[
            BufferBinding::whole(&buf_hidden_ref),
            BufferBinding::whole(&buf_w1),
            BufferBinding::whole(&buf_b1),
            BufferBinding::whole(&out_ln_ref),
        ],
        bytemuck::bytes_of(&ln_push),
        num_rows as u32,
        1,
        1,
    )
    .unwrap();
    rec.compute_barrier();

    // 2. Fused `backbone_add3_layernorm_fp16` (pair mode) vs `elem_residual_and_fusion(add3)` + 2x generic `backbone_layernorm`.
    record_add3_layernorm_pair_fp16(
        &ctx,
        &mut rec,
        BufferBinding::whole(&buf_hidden_fast),
        BufferBinding::whole(&buf_attn),
        BufferBinding::whole(&buf_mlp),
        BufferBinding::whole(&buf_w1),
        Some(BufferBinding::whole(&buf_b1)),
        BufferBinding::whole(&out1_fast),
        BufferBinding::whole(&buf_w2),
        Some(BufferBinding::whole(&buf_b2)),
        BufferBinding::whole(&out2_fast),
        num_rows as u32,
        hidden_dim as u32,
        eps_bits,
    )
    .unwrap();
    let add3_dtypes = elem_residual_and_fusion_dtypes_packed(
        BACKBONE_DTYPE_F16,
        BACKBONE_DTYPE_F16,
        BACKBONE_DTYPE_F16,
        BACKBONE_DTYPE_F16,
    );
    record_generic_elem_residual_ref(
        &ctx,
        &mut rec,
        1,
        BufferBinding::whole(&buf_hidden_ref),
        BufferBinding::whole(&buf_attn),
        Some(BufferBinding::whole(&buf_mlp)),
        BufferBinding::whole(&buf_hidden_ref),
        total_elems as u32,
        add3_dtypes,
    )
    .unwrap();
    rec.dispatch_raw_pc(
        &generic_ln_pipe,
        &[
            BufferBinding::whole(&buf_hidden_ref),
            BufferBinding::whole(&buf_w1),
            BufferBinding::whole(&buf_b1),
            BufferBinding::whole(&out1_ref),
        ],
        bytemuck::bytes_of(&ln_push),
        num_rows as u32,
        1,
        1,
    )
    .unwrap();
    rec.dispatch_raw_pc(
        &generic_ln_pipe,
        &[
            BufferBinding::whole(&buf_hidden_ref),
            BufferBinding::whole(&buf_w2),
            BufferBinding::whole(&buf_b2),
            BufferBinding::whole(&out2_ref),
        ],
        bytemuck::bytes_of(&ln_push),
        num_rows as u32,
        1,
        1,
    )
    .unwrap();
    rec.compute_barrier();
    let graph = rec.finish().unwrap();
    ctx.submit_and_wait(&graph).unwrap();

    assert_eq!(
        download_fp16(&ctx, &out_ln_fast, total_elems),
        download_fp16(&ctx, &out_ln_ref, total_elems),
        "backbone_layernorm_fp16 mismatch vs generic backbone_layernorm"
    );
    assert_eq!(
        download_fp16(&ctx, &buf_hidden_fast, total_elems),
        download_fp16(&ctx, &buf_hidden_ref, total_elems),
        "backbone_add3_layernorm_fp16 hidden_inout mismatch"
    );
    assert_eq!(
        download_fp16(&ctx, &out1_fast, total_elems),
        download_fp16(&ctx, &out1_ref, total_elems),
        "backbone_add3_layernorm_fp16 pair out1 mismatch"
    );
    assert_eq!(
        download_fp16(&ctx, &out2_fast, total_elems),
        download_fp16(&ctx, &out2_ref, total_elems),
        "backbone_add3_layernorm_fp16 pair out2 mismatch"
    );

    // 3. Fused `backbone_add3_layernorm_fp16` (`single_ln_only` `ln_f` mode, flags bit 2 = 1).
    let mut rec_single = ctx.begin_recording(true).unwrap();
    record_add3_layernorm_single_fp16(
        &ctx,
        &mut rec_single,
        BufferBinding::whole(&buf_hidden_fast),
        BufferBinding::whole(&buf_attn),
        BufferBinding::whole(&buf_mlp),
        BufferBinding::whole(&buf_w1),
        Some(BufferBinding::whole(&buf_b1)),
        BufferBinding::whole(&out1_fast),
        num_rows as u32,
        hidden_dim as u32,
        eps_bits,
    )
    .unwrap();
    record_generic_elem_residual_ref(
        &ctx,
        &mut rec_single,
        1,
        BufferBinding::whole(&buf_hidden_ref),
        BufferBinding::whole(&buf_attn),
        Some(BufferBinding::whole(&buf_mlp)),
        BufferBinding::whole(&buf_hidden_ref),
        total_elems as u32,
        add3_dtypes,
    )
    .unwrap();
    rec_single
        .dispatch_raw_pc(
            &generic_ln_pipe,
            &[
                BufferBinding::whole(&buf_hidden_ref),
                BufferBinding::whole(&buf_w1),
                BufferBinding::whole(&buf_b1),
                BufferBinding::whole(&out1_ref),
            ],
            bytemuck::bytes_of(&ln_push),
            num_rows as u32,
            1,
            1,
        )
        .unwrap();
    rec_single.compute_barrier();
    let graph_single = rec_single.finish().unwrap();
    ctx.submit_and_wait(&graph_single).unwrap();

    assert_eq!(
        download_fp16(&ctx, &buf_hidden_fast, total_elems),
        download_fp16(&ctx, &buf_hidden_ref, total_elems),
        "backbone_add3_layernorm_fp16 single hidden_inout mismatch"
    );
    assert_eq!(
        download_fp16(&ctx, &out1_fast, total_elems),
        download_fp16(&ctx, &out1_ref, total_elems),
        "backbone_add3_layernorm_fp16 single ln_f out1 mismatch"
    );
}

/// Verify `rope_gptneox_interleaved_qkv_cache_fp16`, `attn_decode_n1_gqa_fp16`, and
/// `attn_batched_gqa_fp16` are 100% bit-identical to the generic `F16` backbone shaders.
#[test]
fn test_gpu_fp16_rope_gptneox_and_gqa_attention_bit_exact() {
    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct GenericRopeGptNeoXPush {
        n_tokens: u32,
        n_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        max_seq_len: u32,
        dtypes_packed: u32,
        flags: u32,
        rope_theta_bits: u32,
        freq_scale_bits: u32,
        pos_override: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct GenericAttnDecodeN1Push {
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq_len: u32,
        dtypes_packed: u32,
        flags: u32,
        scale_bits: u32,
        kv_len_override: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct GenericAttnBatchedPush {
        n_q: u32,
        n_kv: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq_len: u32,
        dtypes_packed: u32,
        flags: u32,
        scale_bits: u32,
        pos_override: u32,
    }

    let ctx = NextGenVulkanContext::new().expect("Vulkan context init");
    let n_tokens: u32 = 4;
    let n_q_heads: u32 = 4;
    let n_kv_heads: u32 = 4;
    let head_dim: u32 = 64;
    let rotary_dim: u32 = 16;
    let max_seq_len: u32 = 16;
    let rope_theta_bits = 10_000.0f32.to_bits();
    let seq_pos_init: [u32; 4] = [2, 0, 0, 0];

    let qkv_elems = (n_tokens * n_q_heads * 3 * head_dim) as usize;
    let q_elems = (n_tokens * n_q_heads * head_dim) as usize;
    let kv_elems = (n_kv_heads * max_seq_len * head_dim) as usize;

    let qkv_in = deterministic_fp16_pattern(qkv_elems, 0xB0B);
    let kv_k_init = deterministic_fp16_pattern(kv_elems, 0xC0C);
    let kv_v_init = deterministic_fp16_pattern(kv_elems, 0xD0D);

    let buf_qkv = ctx.alloc_and_upload_device(bytemuck::cast_slice(&qkv_in)).unwrap();
    let buf_seq_pos = ctx.alloc_and_upload_device(bytemuck::cast_slice(&seq_pos_init)).unwrap();
    let buf_q_fast = ctx.allocator.alloc_device_buffer(q_elems * 2).unwrap();
    let buf_q_ref = ctx.allocator.alloc_device_buffer(q_elems * 2).unwrap();
    let buf_k_fast = ctx.alloc_and_upload_device(bytemuck::cast_slice(&kv_k_init)).unwrap();
    let buf_k_ref = ctx.alloc_and_upload_device(bytemuck::cast_slice(&kv_k_init)).unwrap();
    let buf_v_fast = ctx.alloc_and_upload_device(bytemuck::cast_slice(&kv_v_init)).unwrap();
    let buf_v_ref = ctx.alloc_and_upload_device(bytemuck::cast_slice(&kv_v_init)).unwrap();
    let buf_attn_n1_fast = ctx.allocator.alloc_device_buffer((n_q_heads * head_dim) as usize * 2).unwrap();
    let buf_attn_n1_ref = ctx.allocator.alloc_device_buffer((n_q_heads * head_dim) as usize * 2).unwrap();
    let buf_attn_batch_fast = ctx.allocator.alloc_device_buffer(q_elems * 2).unwrap();
    let buf_attn_batch_ref = ctx.allocator.alloc_device_buffer(q_elems * 2).unwrap();

    // 1. GPTNeoX partial RoPE + StaticCache write (`_fp16` vs generic).
    let generic_rope_pipe = ctx
        .load_backbone_pipeline(
            "rope_gptneox_interleaved_qkv_cache",
            5,
            core::mem::size_of::<GenericRopeGptNeoXPush>() as u32,
        )
        .unwrap();
    let rope_push = GenericRopeGptNeoXPush {
        n_tokens,
        n_heads: n_q_heads,
        head_dim,
        rotary_dim,
        max_seq_len,
        dtypes_packed: BACKBONE_DTYPE_F16 | (BACKBONE_DTYPE_F16 << 8),
        flags: 1,
        rope_theta_bits,
        freq_scale_bits: 1.0f32.to_bits(),
        pos_override: 2,
    };

    let mut rec = ctx.begin_recording(true).unwrap();
    record_rope_gptneox_qkv_cache_no_barrier(
        &ctx,
        &mut rec,
        BufferBinding::whole(&buf_qkv),
        BufferBinding::whole(&buf_seq_pos),
        BufferBinding::whole(&buf_q_fast),
        BufferBinding::whole(&buf_k_fast),
        BufferBinding::whole(&buf_v_fast),
        n_tokens,
        n_q_heads,
        head_dim,
        rotary_dim,
        max_seq_len,
        rope_theta_bits,
        Some(2),
        BACKBONE_DTYPE_F16,
    )
    .unwrap();
    rec.dispatch_raw_pc(
        &generic_rope_pipe,
        &[
            BufferBinding::whole(&buf_qkv),
            BufferBinding::whole(&buf_seq_pos),
            BufferBinding::whole(&buf_q_ref),
            BufferBinding::whole(&buf_k_ref),
            BufferBinding::whole(&buf_v_ref),
        ],
        bytemuck::bytes_of(&rope_push),
        n_tokens,
        n_q_heads,
        1,
    )
    .unwrap();
    rec.compute_barrier();

    // 2. Decode N=1 GQA (`attn_decode_n1_gqa_fp16` vs generic `attn_decode_n1_gqa`).
    let scale_bits = (1.0f32 / (head_dim as f32).sqrt()).to_bits();
    let gqa_dtypes = BACKBONE_DTYPE_F16 | (BACKBONE_DTYPE_F16 << 8) | (BACKBONE_DTYPE_F16 << 16);
    record_gqa_causal_attention(
        &ctx,
        &mut rec,
        BufferBinding::whole(&buf_q_fast),
        BufferBinding::whole(&buf_k_fast),
        BufferBinding::whole(&buf_v_fast),
        BufferBinding::whole(&buf_seq_pos),
        BufferBinding::whole(&buf_attn_n1_fast),
        1,
        n_q_heads,
        n_kv_heads,
        head_dim,
        max_seq_len,
        Some(5),
        BACKBONE_DTYPE_F16,
    )
    .unwrap();
    let generic_n1_pipe = ctx
        .load_backbone_pipeline(
            "attn_decode_n1_gqa",
            5,
            core::mem::size_of::<GenericAttnDecodeN1Push>() as u32,
        )
        .unwrap();
    let n1_push = GenericAttnDecodeN1Push {
        n_q_heads,
        n_kv_heads,
        head_dim,
        max_seq_len,
        dtypes_packed: gqa_dtypes,
        flags: 1,
        scale_bits,
        kv_len_override: 6,
    };
    rec.dispatch_raw_pc(
        &generic_n1_pipe,
        &[
            BufferBinding::whole(&buf_q_ref),
            BufferBinding::whole(&buf_k_ref),
            BufferBinding::whole(&buf_v_ref),
            BufferBinding::whole(&buf_seq_pos),
            BufferBinding::whole(&buf_attn_n1_ref),
        ],
        bytemuck::bytes_of(&n1_push),
        n_q_heads,
        1,
        1,
    )
    .unwrap();
    rec.compute_barrier();

    // 3. Batched N=4 GQA (`attn_batched_gqa_fp16` vs generic `attn_batched_gqa_or_bi`).
    record_gqa_causal_attention(
        &ctx,
        &mut rec,
        BufferBinding::whole(&buf_q_fast),
        BufferBinding::whole(&buf_k_fast),
        BufferBinding::whole(&buf_v_fast),
        BufferBinding::whole(&buf_seq_pos),
        BufferBinding::whole(&buf_attn_batch_fast),
        n_tokens,
        n_q_heads,
        n_kv_heads,
        head_dim,
        max_seq_len,
        Some(2),
        BACKBONE_DTYPE_F16,
    )
    .unwrap();
    let generic_batch_pipe = ctx
        .load_backbone_pipeline(
            "attn_batched_gqa_or_bi",
            5,
            core::mem::size_of::<GenericAttnBatchedPush>() as u32,
        )
        .unwrap();
    let batch_push = GenericAttnBatchedPush {
        n_q: n_tokens,
        n_kv: 2 + n_tokens,
        n_q_heads,
        n_kv_heads,
        head_dim,
        max_seq_len,
        dtypes_packed: gqa_dtypes,
        flags: 1 | 4,
        scale_bits,
        pos_override: 2,
    };
    rec.dispatch_raw_pc(
        &generic_batch_pipe,
        &[
            BufferBinding::whole(&buf_q_ref),
            BufferBinding::whole(&buf_k_ref),
            BufferBinding::whole(&buf_v_ref),
            BufferBinding::whole(&buf_seq_pos),
            BufferBinding::whole(&buf_attn_batch_ref),
        ],
        bytemuck::bytes_of(&batch_push),
        n_tokens,
        n_q_heads,
        1,
    )
    .unwrap();
    rec.compute_barrier();

    let graph = rec.finish().unwrap();
    ctx.submit_and_wait(&graph).unwrap();

    assert_eq!(
        download_fp16(&ctx, &buf_q_fast, q_elems),
        download_fp16(&ctx, &buf_q_ref, q_elems),
        "rope_gptneox_interleaved_qkv_cache_fp16 q_out mismatch"
    );
    assert_eq!(
        download_fp16(&ctx, &buf_k_fast, kv_elems),
        download_fp16(&ctx, &buf_k_ref, kv_elems),
        "rope_gptneox_interleaved_qkv_cache_fp16 kv_k mismatch"
    );
    assert_eq!(
        download_fp16(&ctx, &buf_v_fast, kv_elems),
        download_fp16(&ctx, &buf_v_ref, kv_elems),
        "rope_gptneox_interleaved_qkv_cache_fp16 kv_v mismatch"
    );
    assert_eq!(
        download_fp16(&ctx, &buf_attn_n1_fast, (n_q_heads * head_dim) as usize),
        download_fp16(&ctx, &buf_attn_n1_ref, (n_q_heads * head_dim) as usize),
        "attn_decode_n1_gqa_fp16 mismatch vs generic attn_decode_n1_gqa"
    );
    assert_eq!(
        download_fp16(&ctx, &buf_attn_batch_fast, q_elems),
        download_fp16(&ctx, &buf_attn_batch_ref, q_elems),
        "attn_batched_gqa_fp16 mismatch vs generic attn_batched_gqa_or_bi"
    );
}

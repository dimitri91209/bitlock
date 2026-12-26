// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Single-purpose NVFP4 expert tile projection kernels (`gu_tile_bf16*`, `down_tile_bf16*`,
//! `down_tile_decode_sticky_i64`) applying per-projection global scales before `SiLU(g) * u`
//! and deferring final `RNE` rounding to projection exit.
//!
//! Used by: `nvfp4_cpu_kernels/mod.rs`, hybrid CPU/GPU MoE worker pool.
//! Calls: `super::{active_cpu_isa, scalar_and_lut, simd_kernels}`,
//! `super::super::{cpu_caps, nvfp4_cpu_math, nvfp4_cpu_quant}`.

use super::scalar_and_lut::{
    apply_f32_scale_sticky_i64, nvfp4_row_dot_dispatch, nvfp4_row_dot_for_isa,
};
#[cfg(target_arch = "x86_64")]
use super::simd_kernels::nvfp4_8row_dot_prepared_avx512_vnni;
use super::simd_kernels::PreparedActAvx512;
use super::{active_cpu_isa, Nvfp4ExpertSlices};
#[cfg(target_arch = "x86_64")]
use super::super::cpu_caps::Nvfp4CpuIsa;
use super::super::nvfp4_cpu_math::{
    f32_bits_to_exact_dyadic, mul_bf16_exact_rne, silu_bf16_transcendental, StickyAccI64,
};
use super::super::nvfp4_cpu_quant::{quantize_act_bf16_block16, QuantizedActivation};

/// Gate + Up tile kernel accepting an optional pre-built [`PreparedActAvx512`] (`8`-row blocked
/// pure-integer `AVX-512 VNNI` with zero floats and zero 64B store-to-load stalls).
#[allow(clippy::too_many_arguments)]
pub fn gu_tile_bf16_into_raw_prepared(
    expert: &Nvfp4ExpertSlices<'_>,
    act: &QuantizedActivation,
    prep: Option<&PreparedActAvx512>,
    row0: usize,
    row_count: usize,
    q_out: &mut [i8],
    exp2_out: &mut [i32],
    neg_bias_out: &mut [i32],
) -> Result<(), String> {
    if row_count % 16 != 0 || row0 % 16 != 0 || row0 + row_count > expert.inter_dim {
        return Err(format!(
            "gu_tile_bf16_into_raw: invalid tile [{}, {}) for inter_dim={}",
            row0,
            row0 + row_count,
            expert.inter_dim
        ));
    }
    let w_stride = expert.hidden_dim / 2;
    let s_stride = expert.hidden_dim / 16;
    let isa = active_cpu_isa();
    let gate_s2 = f32_bits_to_exact_dyadic(expert.scales.gate_s2_f32_bits);
    let up_s2 = f32_bits_to_exact_dyadic(expert.scales.up_s2_f32_bits);

    #[cfg(target_arch = "x86_64")]
    let use_avx512_8row = prep.is_some_and(|p| p.n_blocks >= 8 && p.fast_base_exp.is_some())
        && isa == Nvfp4CpuIsa::Avx512Vnni
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vbmi")
        && std::is_x86_feature_detected!("avx512vnni");

    for blk_off in 0..(row_count / 16) {
        let mut h_bf16 = [0u16; 16];
        let base_r = row0 + blk_off * 16;
        #[cfg(target_arch = "x86_64")]
        if use_avx512_8row {
            let p = prep.expect("checked Some");
            for half in 0..2 {
                let r = base_r + half * 8;
                let mut g8 = [StickyAccI64::ZERO; 8];
                let mut u8_acc = [StickyAccI64::ZERO; 8];
                // SAFETY: runtime-verified AVX-512F+BW+VBMI+VNNI and `r + 8 <= inter_dim`.
                unsafe {
                    nvfp4_8row_dot_prepared_avx512_vnni(
                        expert.gate_packed_w.as_ptr().add(r * w_stride),
                        w_stride,
                        expert.gate_scales_e4m3.as_ptr().add(r * s_stride),
                        s_stride,
                        &act.q_i8,
                        &act.exp2_scale,
                        &act.neg_bias,
                        p,
                        &mut g8,
                    );
                    nvfp4_8row_dot_prepared_avx512_vnni(
                        expert.up_packed_w.as_ptr().add(r * w_stride),
                        w_stride,
                        expert.up_scales_e4m3.as_ptr().add(r * s_stride),
                        s_stride,
                        &act.q_i8,
                        &act.exp2_scale,
                        &act.neg_bias,
                        p,
                        &mut u8_acc,
                    );
                }
                for lane in 0..8 {
                    let g_acc = match gate_s2 {
                        Some((neg, exp2, sig)) => g8[lane].apply_dyadic_scale(neg, sig, exp2),
                        None => StickyAccI64::ZERO,
                    };
                    let u_acc = match up_s2 {
                        Some((neg, exp2, sig)) => u8_acc[lane].apply_dyadic_scale(neg, sig, exp2),
                        None => StickyAccI64::ZERO,
                    };
                    let silu_g = silu_bf16_transcendental(g_acc.to_bf16_rne());
                    h_bf16[half * 8 + lane] = mul_bf16_exact_rne(silu_g, u_acc.to_bf16_rne());
                }
            }
        } else {
            for j in 0..16 {
                let r = base_r + j;
                let gw = &expert.gate_packed_w[r * w_stride..(r + 1) * w_stride];
                let gs = &expert.gate_scales_e4m3[r * s_stride..(r + 1) * s_stride];
                let uw = &expert.up_packed_w[r * w_stride..(r + 1) * w_stride];
                let us = &expert.up_scales_e4m3[r * s_stride..(r + 1) * s_stride];

                let g_raw = nvfp4_row_dot_for_isa(gw, gs, act, isa);
                let u_raw = nvfp4_row_dot_for_isa(uw, us, act, isa);
                let g_acc = match gate_s2 {
                    Some((neg, exp2, sig)) => g_raw.apply_dyadic_scale(neg, sig, exp2),
                    None => StickyAccI64::ZERO,
                };
                let u_acc = match up_s2 {
                    Some((neg, exp2, sig)) => u_raw.apply_dyadic_scale(neg, sig, exp2),
                    None => StickyAccI64::ZERO,
                };

                let silu_g = silu_bf16_transcendental(g_acc.to_bf16_rne());
                h_bf16[j] = mul_bf16_exact_rne(silu_g, u_acc.to_bf16_rne());
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = prep;
            for j in 0..16 {
                let r = base_r + j;
                let gw = &expert.gate_packed_w[r * w_stride..(r + 1) * w_stride];
                let gs = &expert.gate_scales_e4m3[r * s_stride..(r + 1) * s_stride];
                let uw = &expert.up_packed_w[r * w_stride..(r + 1) * w_stride];
                let us = &expert.up_scales_e4m3[r * s_stride..(r + 1) * s_stride];

                let g_raw = nvfp4_row_dot_for_isa(gw, gs, act, isa);
                let u_raw = nvfp4_row_dot_for_isa(uw, us, act, isa);
                let g_acc = match gate_s2 {
                    Some((neg, exp2, sig)) => g_raw.apply_dyadic_scale(neg, sig, exp2),
                    None => StickyAccI64::ZERO,
                };
                let u_acc = match up_s2 {
                    Some((neg, exp2, sig)) => u_raw.apply_dyadic_scale(neg, sig, exp2),
                    None => StickyAccI64::ZERO,
                };

                let silu_g = silu_bf16_transcendental(g_acc.to_bf16_rne());
                h_bf16[j] = mul_bf16_exact_rne(silu_g, u_acc.to_bf16_rne());
            }
        }

        let q_dst: &mut [i8; 16] = (&mut q_out[blk_off * 16..(blk_off + 1) * 16])
            .try_into()
            .expect("16 quantized hidden activations");
        let nb_dst: &mut [i32; 4] = (&mut neg_bias_out[blk_off * 4..(blk_off + 1) * 4])
            .try_into()
            .expect("4 bias terms per hidden block");
        exp2_out[blk_off] = quantize_act_bf16_block16(&h_bf16, q_dst, nb_dst);
    }
    Ok(())
}

/// Gate + Up tile kernel writing directly into caller-owned tile-relative slices
/// (`q_out.len() == row_count`, `exp2_out.len() == row_count / 16`, `neg_bias_out.len() == row_count / 4`).
/// Enables lock-free multi-tile parallel execution of Phase 1 (`gate + up`) across all CPU threads.
#[allow(clippy::too_many_arguments)]
pub fn gu_tile_bf16_into_raw(
    expert: &Nvfp4ExpertSlices<'_>,
    act: &QuantizedActivation,
    row0: usize,
    row_count: usize,
    q_out: &mut [i8],
    exp2_out: &mut [i32],
    neg_bias_out: &mut [i32],
) -> Result<(), String> {
    gu_tile_bf16_into_raw_prepared(expert, act, None, row0, row_count, q_out, exp2_out, neg_bias_out)
}

/// Gate + Up tile kernel: computes rows `[row0, row0 + row_count)` of SwiGLU hidden activations
/// and quantizes each 16-element output block into `hidden_q`.
///
/// Applies `gate_s2` and `up_s2` **per projection** before `SiLU(g) * u` (honoring `NVFP4.md` so
/// `down_s2` is never folded into `up` before low-range activation quantization).
pub fn gu_tile_bf16(
    expert: &Nvfp4ExpertSlices<'_>,
    act: &QuantizedActivation,
    row0: usize,
    row_count: usize,
    hidden_q: &mut QuantizedActivation,
) -> Result<(), String> {
    let b0 = row0 / 16;
    let b_cnt = row_count / 16;
    gu_tile_bf16_into_raw(
        expert,
        act,
        row0,
        row_count,
        &mut hidden_q.q_i8[row0..row0 + row_count],
        &mut hidden_q.exp2_scale[b0..b0 + b_cnt],
        &mut hidden_q.neg_bias[row0 / 4..(row0 + row_count) / 4],
    )
}

/// Zero-allocation slice-based batched down projection tile kernel (`8`-row blocked `AVX-512 VNNI`).
#[allow(clippy::too_many_arguments)]
pub fn down_tile_bf16_into_slice_raw_prepared(
    expert: &Nvfp4ExpertSlices<'_>,
    hq_q_i8: &[i8],
    hq_exp2: &[i32],
    hq_neg_bias: &[i32],
    prep: Option<&PreparedActAvx512>,
    row0: usize,
    row_count: usize,
    out_slice: &mut [u16],
) -> Result<(), String> {
    if row0 + row_count > expert.hidden_dim || out_slice.len() < row_count {
        return Err(format!(
            "down_tile_bf16_into_slice: invalid tile [{}, {}) for hidden_dim={} out_len={}",
            row0,
            row0 + row_count,
            expert.hidden_dim,
            out_slice.len()
        ));
    }
    let w_stride = expert.inter_dim / 2;
    let s_stride = expert.inter_dim / 16;
    let isa = active_cpu_isa();
    let down_s2 = f32_bits_to_exact_dyadic(expert.scales.down_s2_f32_bits);

    let mut i = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        let use_avx512_8row = prep.is_some_and(|p| p.n_blocks >= 8 && p.fast_base_exp.is_some())
            && isa == Nvfp4CpuIsa::Avx512Vnni
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vbmi")
            && std::is_x86_feature_detected!("avx512vnni");
        if use_avx512_8row {
            let p = prep.expect("checked Some");
            let mut d8 = [StickyAccI64::ZERO; 8];
            while i + 8 <= row_count {
                let r = row0 + i;
                // SAFETY: runtime-verified AVX-512F+BW+VBMI+VNNI and `r + 8 <= hidden_dim`.
                unsafe {
                    nvfp4_8row_dot_prepared_avx512_vnni(
                        expert.down_packed_w.as_ptr().add(r * w_stride),
                        w_stride,
                        expert.down_scales_e4m3.as_ptr().add(r * s_stride),
                        s_stride,
                        hq_q_i8,
                        hq_exp2,
                        hq_neg_bias,
                        p,
                        &mut d8,
                    );
                }
                for lane in 0..8 {
                    let d_acc = match down_s2 {
                        Some((neg, exp2, sig)) => d8[lane].apply_dyadic_scale(neg, sig, exp2),
                        None => StickyAccI64::ZERO,
                    };
                    out_slice[i + lane] = d_acc.to_bf16_rne();
                }
                i += 8;
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = prep;

    if i < row_count {
        let tmp_hq = QuantizedActivation {
            q_i8: hq_q_i8.to_vec(),
            exp2_scale: hq_exp2.to_vec(),
            neg_bias: hq_neg_bias.to_vec(),
        };
        for (off, dst) in out_slice[i..row_count].iter_mut().enumerate() {
            let r = row0 + i + off;
            let dw = &expert.down_packed_w[r * w_stride..(r + 1) * w_stride];
            let ds = &expert.down_scales_e4m3[r * s_stride..(r + 1) * s_stride];
            let d_raw = nvfp4_row_dot_for_isa(dw, ds, &tmp_hq, isa);
            let d_acc = match down_s2 {
                Some((neg, exp2, sig)) => d_raw.apply_dyadic_scale(neg, sig, exp2),
                None => StickyAccI64::ZERO,
            };
            *dst = d_acc.to_bf16_rne();
        }
    }
    Ok(())
}

/// Batched down projection tile kernel accepting an optional pre-built [`PreparedActAvx512`]
/// (`8`-row blocked pure-integer `AVX-512 VNNI`, zero floats, zero 64B store-to-load stalls).
pub fn down_tile_bf16_into_slice_prepared(
    expert: &Nvfp4ExpertSlices<'_>,
    hidden_q: &QuantizedActivation,
    prep: Option<&PreparedActAvx512>,
    row0: usize,
    row_count: usize,
    out_slice: &mut [u16],
) -> Result<(), String> {
    down_tile_bf16_into_slice_raw_prepared(
        expert,
        &hidden_q.q_i8,
        &hidden_q.exp2_scale,
        &hidden_q.neg_bias,
        prep,
        row0,
        row_count,
        out_slice,
    )
}

/// Batched down projection tile kernel writing `[row0, row0 + row_count)` into `out_slice[0..row_count]`.
pub fn down_tile_bf16_into_slice(
    expert: &Nvfp4ExpertSlices<'_>,
    hidden_q: &QuantizedActivation,
    row0: usize,
    row_count: usize,
    out_slice: &mut [u16],
) -> Result<(), String> {
    down_tile_bf16_into_slice_prepared(expert, hidden_q, None, row0, row_count, out_slice)
}

/// Batched down projection tile kernel: writes single-step `RNE` `BF16` bits for rows
/// `[row0, row0 + row_count)` with per-projection `down_s2`.
pub fn down_tile_bf16(
    expert: &Nvfp4ExpertSlices<'_>,
    hidden_q: &QuantizedActivation,
    row0: usize,
    row_count: usize,
    out_bf16: &mut [u16],
) -> Result<(), String> {
    if row0 + row_count > expert.hidden_dim || out_bf16.len() < row0 + row_count {
        return Err(format!(
            "down_tile_bf16: invalid tile [{}, {}) for hidden_dim={} out_len={}",
            row0,
            row0 + row_count,
            expert.hidden_dim,
            out_bf16.len()
        ));
    }
    down_tile_bf16_into_slice(
        expert,
        hidden_q,
        row0,
        row_count,
        &mut out_bf16[row0..row0 + row_count],
    )
}

/// Single-token decode down projection tile kernel: writes exact weighted `StickyAccI64` outputs
/// for rows `[row0, row0 + row_count)` so multi-expert combining performs zero intermediate float
/// rounding (`Core Rule 14`).
pub fn down_tile_decode_sticky_i64(
    expert: &Nvfp4ExpertSlices<'_>,
    hidden_q: &QuantizedActivation,
    route_weight_f32_bits: u32,
    row0: usize,
    row_count: usize,
    out_acc: &mut [StickyAccI64],
) -> Result<(), String> {
    if row0 + row_count > expert.hidden_dim || out_acc.len() < row0 + row_count {
        return Err(format!(
            "down_tile_decode_sticky_i64: invalid tile [{}, {}) for hidden_dim={} out_len={}",
            row0,
            row0 + row_count,
            expert.hidden_dim,
            out_acc.len()
        ));
    }
    let w_stride = expert.inter_dim / 2;
    let s_stride = expert.inter_dim / 16;

    for r in row0..(row0 + row_count) {
        let dw = &expert.down_packed_w[r * w_stride..(r + 1) * w_stride];
        let ds = &expert.down_scales_e4m3[r * s_stride..(r + 1) * s_stride];
        let d_acc = apply_f32_scale_sticky_i64(
            nvfp4_row_dot_dispatch(dw, ds, hidden_q),
            expert.scales.down_s2_f32_bits,
        );
        out_acc[r] = apply_f32_scale_sticky_i64(d_acc, route_weight_f32_bits);
    }
    Ok(())
}

// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Real-GPU bit-exactness verification tests for the 4 new `GPTQ INT4 Split 3-Bit Core`
//! (`FormatId::GptqInt4SplitThreeBitCore = 13`) shaders:
//! - `gemv_gptq_int4_exact_n1_sdot` (vs pure-integer `i128` oracle AND `gemm_gptq_int4_verify_sdot`)
//! - `moe_gptq_int4_gemv_3d_exact_n1_sdot` (vs pure-integer `i128` oracle AND `moe_gptq_int4_gemm_3d_sdot`)
//! - `moe_gptq_int4_gemv_3d_draft_n1_sdot` (with dummy Buffer 2, vs pure-integer `draft_bfp30_merge` oracle)
//! - `epilogue_gptq_int4_splitk_rne_core13` (synthetic `uvec4` `StickyAccI64` partials + `FP16` bias)
//!
//! 100% pure integer oracles (`0` `f32`/`f64` accumulators, `Core Rule 14`).

use super::*;
use crate::next_gen_codec::gptq_int4_split_three_bit_core::{
    encode_gptq_int4_moe_3d_slab, encode_gptq_int4_split_core, GptqInt4RawInput,
    GptqMoe3dSubheader,
};
use crate::next_gen_runtime::abi::{FormatId, NextGenDtype, NextGenLayoutKind};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::MatrixDispatchScratch;
use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
use std::sync::Arc;

const STICKY64_FLAG_SIGN: u32 = 1;
const STICKY64_FLAG_NONZERO: u32 = 2;

/// Exact pure-integer decode of IEEE-754 `FP16` bits into `(signed_mantissa, exp2)`.
fn decode_fp16_exact_i64(raw16: u16) -> (i64, i32) {
    let sign = (raw16 >> 15) & 1;
    let exp_bits = (raw16 >> 10) & 0x1F;
    let frac = raw16 & 0x3FF;
    if (exp_bits | frac) == 0 || exp_bits == 31 {
        return (0, 0);
    }
    let (mag, exp2) = if exp_bits == 0 {
        (frac as i64, -24)
    } else {
        ((1024 + frac) as i64, exp_bits as i32 - 25)
    };
    (if sign != 0 { -mag } else { mag }, exp2)
}

/// Exact pure-integer decode of IEEE-754 `BF16` bits into `(signed_mantissa, exp2)`.
fn decode_bf16_exact_i64(raw16: u16) -> (i64, i32) {
    let sign = (raw16 >> 15) & 1;
    let exp_bits = (raw16 >> 7) & 0xFF;
    let frac = raw16 & 0x7F;
    if (exp_bits | frac) == 0 || exp_bits == 255 {
        return (0, 0);
    }
    let (mag, exp2) = if exp_bits == 0 {
        (frac as i64, -133)
    } else {
        ((128 + frac) as i64, exp_bits as i32 - 134)
    };
    (if sign != 0 { -mag } else { mag }, exp2)
}

fn decode_act16_exact(raw16: u16, is_fp16: bool) -> (i64, i32) {
    if is_fp16 {
        decode_fp16_exact_i64(raw16)
    } else {
        decode_bf16_exact_i64(raw16)
    }
}

/// Exact pure-integer single-step IEEE-754 RNE cast from `(signed_value: i128, exp2: i32)`.
fn i128_dyadic_to_ieee_rne(
    signed_val: i128,
    exp2: i32,
    exp_bits: u32,
    mant_bits: u32,
    exp_bias: i32,
) -> u32 {
    if signed_val == 0 {
        return 0;
    }
    let sign = if signed_val < 0 { 1u32 } else { 0u32 };
    let mag = signed_val.unsigned_abs();
    let msb = (127 - mag.leading_zeros()) as i32;
    let max_biased = ((1i32 << exp_bits) - 1) as i32;
    let unbiased_exp = exp2 + msb;
    let biased_exp = unbiased_exp + exp_bias;

    let (eff_biased, mant_rounded) = if biased_exp <= 0 {
        let shift = (mant_bits as i32) + (1 - biased_exp);
        let r = if shift <= 0 {
            mag << ((-shift) as u32)
        } else {
            let s = (msb - (mant_bits as i32)) + (1 - biased_exp);
            let shifted = shr_rne_u128(mag, s);
            shifted
        };
        if r >= (1u128 << mant_bits) {
            (1i32, r - (1u128 << mant_bits))
        } else {
            (0i32, r)
        }
    } else {
        let shift = msb - (mant_bits as i32);
        let rounded = if shift <= 0 {
            mag << ((-shift) as u32)
        } else {
            shr_rne_u128(mag, shift)
        };
        if rounded >= (2u128 << mant_bits) {
            (biased_exp + 1, (rounded >> 1) - (1u128 << mant_bits))
        } else {
            (biased_exp, rounded - (1u128 << mant_bits))
        }
    };

    if eff_biased >= max_biased {
        return (sign << (exp_bits + mant_bits)) | (((1u32 << exp_bits) - 1) << mant_bits);
    }
    (sign << (exp_bits + mant_bits))
        | ((eff_biased as u32) << mant_bits)
        | (mant_rounded as u32)
}

fn shr_rne_u128(mag: u128, shift: i32) -> u128 {
    if shift <= 0 {
        return mag << ((-shift) as u32);
    }
    if shift >= 128 {
        return 0;
    }
    let sh = shift as u32;
    let trunc = mag >> sh;
    let rem_mask = (1u128 << sh) - 1;
    let rem = mag & rem_mask;
    let half = 1u128 << (sh - 1);
    if rem > half || (rem == half && (trunc & 1) != 0) {
        trunc + 1
    } else {
        trunc
    }
}

fn cast_dyadic_to_dtype(signed_val: i128, exp2: i32, out_dtype: NextGenDtype) -> u32 {
    match out_dtype {
        NextGenDtype::Fp32 => i128_dyadic_to_ieee_rne(signed_val, exp2, 8, 23, 127),
        NextGenDtype::Fp16 => i128_dyadic_to_ieee_rne(signed_val, exp2, 5, 10, 15),
        NextGenDtype::Bf16 => i128_dyadic_to_ieee_rne(signed_val, exp2, 8, 7, 127),
        other => panic!("unsupported dtype {:?}", other),
    }
}

/// Pure-integer exact sum of `(i128, i32)` terms via common minimum exponent (exact, 0 rounding).
fn sum_exact_terms(terms: &[(i128, i32)]) -> (i128, i32) {
    let min_exp = match terms.iter().filter(|(m, _)| *m != 0).map(|(_, e)| *e).min() {
        Some(e) => e,
        None => return (0, 0),
    };
    let mut acc = 0i128;
    for &(m, e) in terms {
        if m == 0 {
            continue;
        }
        let sh = (e - min_exp) as u32;
        assert!(sh < 100, "test exponent span too large for i128: {}", sh);
        acc = acc
            .checked_add(m.checked_shl(sh).expect("shift overflow"))
            .expect("sum overflow");
    }
    (acc, min_exp)
}

fn pack_u16_pairs(vals: &[u16]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vals.len().div_ceil(2) * 4);
    for chunk in vals.chunks(2) {
        let lo = chunk[0] as u32;
        let hi = chunk.get(1).copied().unwrap_or(0) as u32;
        bytes.extend_from_slice(&(lo | (hi << 16)).to_le_bytes());
    }
    bytes
}

fn unpack_u16_words(bytes: &[u8], count: usize) -> Vec<u16> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let word_idx = i / 2;
        let w = u32::from_le_bytes(bytes[word_idx * 4..word_idx * 4 + 4].try_into().unwrap());
        let v = if (i & 1) == 0 { w & 0xFFFF } else { w >> 16 };
        out.push(v as u16);
    }
    out
}

fn unpack_u32_words(bytes: &[u8], count: usize) -> Vec<u32> {
    (0..count)
        .map(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
        .collect()
}

fn u32_slice_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn u16_slice_to_bytes(words: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len().div_ceil(2) * 4);
    for chunk in words.chunks(2) {
        let lo = chunk[0] as u32;
        let hi = chunk.get(1).copied().unwrap_or(0) as u32;
        out.extend_from_slice(&(lo | (hi << 16)).to_le_bytes());
    }
    out
}

fn build_synthetic_gptq_raw(
    seed: u32,
    num_rows: usize,
    num_cols: usize,
    group_size: usize,
    uniform_qz: bool,
    qzeros_plus_one: bool,
    with_bias: bool,
    permute_gidx: bool,
) -> (Vec<u32>, Vec<u16>, Vec<u32>, Vec<i32>, Option<Vec<u16>>) {
    let num_groups = num_cols / group_size;
    let mut state = seed.wrapping_mul(0x9E3779B9).wrapping_add(1);
    let mut next_u32 = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };

    let mut qweight = vec![0u32; (num_cols / 8) * num_rows];
    for kw in 0..(num_cols / 8) {
        for r in 0..num_rows {
            let mut packed = 0u32;
            for b in 0..8 {
                let q = next_u32() & 0xF;
                packed |= q << (b * 4);
            }
            qweight[kw * num_rows + r] = packed;
        }
    }

    // Small exact FP16 scales with exponent in [-10..-5] -> exact well within i128 span.
    let mut scales = vec![0u16; num_groups * num_rows];
    for sc in &mut scales {
        let sign = (next_u32() & 1) as u16;
        let exp = (5 + (next_u32() % 6)) as u16; // biased 5..10 => 2^-10..2^-5
        let frac = (next_u32() & 0x3FF) as u16;
        *sc = (sign << 15) | (exp << 10) | frac;
    }

    let mut qzeros = vec![0u32; num_groups * (num_rows / 8)];
    for qz in &mut qzeros {
        if uniform_qz {
            *qz = 0x7777_7777;
        } else {
            let mut packed = 0u32;
            for b in 0..8 {
                let nib = 4 + (next_u32() % 8);
                packed |= nib << (b * 4);
            }
            *qz = packed;
        }
    }

    let mut g_idx = vec![0i32; num_cols];
    for k in 0..num_cols {
        g_idx[k] = if permute_gidx {
            (k % num_groups) as i32
        } else {
            (k / group_size) as i32
        };
    }

    let bias = if with_bias {
        let mut b = vec![0u16; num_rows];
        for v in &mut b {
            let sign = (next_u32() & 1) as u16;
            let exp = (8 + (next_u32() % 5)) as u16; // 2^-7..2^-3
            let frac = (next_u32() & 0x3FF) as u16;
            *v = (sign << 15) | (exp << 10) | frac;
        }
        Some(b)
    } else {
        None
    };

    let _ = qzeros_plus_one;
    (qweight, scales, qzeros, g_idx, bias)
}

fn oracle_gptq_exact_row(
    row: usize,
    num_rows: usize,
    num_cols: usize,
    _group_size: usize,
    qweight: &[u32],
    scales: &[u16],
    qzeros: &[u32],
    g_idx: &[i32],
    bias_fp16: Option<&[u16]>,
    qzeros_plus_one: bool,
    act_raw16: &[u16],
    is_fp16_act: bool,
) -> (i128, i32) {
    let mut terms = Vec::with_capacity(num_cols + 1);
    for col in 0..num_cols {
        let q = ((qweight[(col / 8) * num_rows + row] >> ((col % 8) * 4)) & 0xF) as i64;
        let grp = g_idx[col] as usize;
        let qz_nib = ((qzeros[grp * (num_rows / 8) + (row / 8)] >> ((row % 8) * 4)) & 0xF) as i64;
        let zp = qz_nib + if qzeros_plus_one { 1 } else { 0 };
        let w = q - zp;
        let (sc_m, sc_e) = decode_fp16_exact_i64(scales[grp * num_rows + row]);
        let (x_m, x_e) = decode_act16_exact(act_raw16[col], is_fp16_act);
        let prod = (w as i128) * (x_m as i128) * (sc_m as i128);
        terms.push((prod, x_e + sc_e));
    }
    if let Some(bias) = bias_fp16 {
        let (bm, be) = decode_fp16_exact_i64(bias[row]);
        if bm != 0 {
            terms.push((bm as i128, be));
        }
    }
    sum_exact_terms(&terms)
}

fn draft_bfp30_merge_exact(acc_m: &mut i32, acc_e: &mut i32, add_m: i32, add_e: i32) {
    let term_e = if add_m != 0 { add_e } else { *acc_e };
    let curr_e = if *acc_m != 0 { *acc_e } else { term_e };
    let merged_e = curr_e.max(term_e);
    let shift_acc = merged_e - curr_e;
    let shift_term = merged_e - term_e;
    let aligned_acc = if shift_acc >= 31 { 0 } else { *acc_m >> shift_acc };
    let aligned_term = if shift_term >= 31 { 0 } else { add_m >> shift_term };
    let merged_sum = aligned_acc + aligned_term;
    let overflow_bit = (merged_sum.unsigned_abs() >> 30) as i32;
    *acc_m = merged_sum >> overflow_bit;
    *acc_e = merged_e + overflow_bit;
}

fn oracle_gptq_draft_row(
    row: usize,
    num_rows: usize,
    num_cols: usize,
    group_size: usize,
    qweight: &[u32],
    scales: &[u16],
    qzeros: &[u32],
    qzeros_plus_one: bool,
    act_raw16: &[u16],
    is_fp16_act: bool,
) -> (i32, i32) {
    let num_blk64 = num_cols / 64;
    let mut acc_m = 0i32;
    let mut acc_e = 0i32;
    for blk in 0..num_blk64 {
        let col_start = blk * 64;
        let mut blk_max_exp = -1_000_000i32;
        let mut decoded = [(0u32, -1_000_000i32, 0u32); 64];
        for i in 0..64 {
            let raw = act_raw16[col_start + i];
            let (s, e, m) = if is_fp16_act {
                let s = ((raw >> 15) & 1) as u32;
                let eb = (raw >> 10) & 0x1F;
                let f = raw & 0x3FF;
                if eb == 31 || (eb | f) == 0 {
                    (s, -1_000_000, 0)
                } else if eb == 0 {
                    let msb = 15 - f.leading_zeros() as i32;
                    let sh = 10 - msb;
                    (s, 1 - sh, (f as u32) << sh)
                } else {
                    (s, eb as i32, (1024 + f) as u32)
                }
            } else {
                let s = ((raw >> 15) & 1) as u32;
                let eb = (raw >> 7) & 0xFF;
                let f = raw & 0x7F;
                if eb == 255 || (eb | f) == 0 {
                    (s, -1_000_000, 0)
                } else if eb == 0 {
                    let msb = 15 - f.leading_zeros() as i32;
                    let sh = 7 - msb;
                    (s, 1 - sh, (f as u32) << sh)
                } else {
                    (s, eb as i32, (128 + f) as u32)
                }
            };
            decoded[i] = (s, e, m);
            blk_max_exp = blk_max_exp.max(e);
        }
        if blk_max_exp <= -1_000_000 {
            continue;
        }
        let grp = col_start / group_size;
        let qz_nib = ((qzeros[grp * (num_rows / 8) + (row / 8)] >> ((row % 8) * 4)) & 0xF) as i32;
        let zp = qz_nib + if qzeros_plus_one { 1 } else { 0 };
        let (sc_m, sc_e) = decode_fp16_exact_i64(scales[grp * num_rows + row]);
        let act_exp_bias = if is_fp16_act { -21 } else { -133 };
        let base_shift = if is_fp16_act { 4u32 } else { 1u32 };

        for half in 0..2 {
            let mut dot_q3 = 0i32;
            let mut half_sum = 0i32;
            for j in 0..32 {
                let i = half * 32 + j;
                let col = col_start + i;
                let (s, e, m) = decoded[i];
                let x_s8 = if m != 0 && (blk_max_exp - e) <= 6 {
                    let mag = (m >> ((blk_max_exp - e) as u32 + base_shift)) as i32;
                    if s != 0 { -mag } else { mag }
                } else {
                    0
                };
                half_sum += x_s8;
                let q4 = (qweight[(col / 8) * num_rows + row] >> ((col % 8) * 4)) & 0xF;
                let q3 = q4.saturating_sub(4).min(7) as i32;
                let q3_adj = q3 + 1 + if q3 == 7 { 1 } else { 0 } - if q3 == 0 { 1 } else { 0 };
                dot_q3 += q3_adj * x_s8;
            }
            let dot_w = dot_q3 - (zp - 3) * half_sum;
            if dot_w != 0 && sc_m != 0 {
                let prod_i32 = dot_w * (sc_m as i32);
                let prod_exp = (blk_max_exp + act_exp_bias) + sc_e;
                draft_bfp30_merge_exact(&mut acc_m, &mut acc_e, prod_i32, prod_exp);
            }
        }
    }
    (acc_m, acc_e)
}

fn build_test_activations(num_cols: usize, is_fp16: bool) -> Vec<u16> {
    let mut act = vec![0u16; num_cols];
    for c in 0..num_cols {
        let sign = ((c * 7 + 3) & 1) as u16;
        if is_fp16 {
            // Mix normal, delta 4..7 (has_a23), and delta >= 14 (has_deep)!
            let exp: u16 = match c % 16 {
                0 => 18, // peak: 2^3
                5 => 12, // delta 6 (has_a23)
                11 => 3, // delta 15 (has_deep!)
                _ => (14 + (c % 5)) as u16,
            };
            let frac = ((c * 193 + 37) & 0x3FF) as u16;
            act[c] = (sign << 15) | (exp << 10) | frac;
        } else {
            // BF16: peak 130 (2^3), delta 7..13 (has_a23), delta >= 14 (has_deep!)
            let exp: u16 = match c % 16 {
                0 => 130,
                5 => 121, // delta 9 (has_a23)
                11 => 114, // delta 16 (has_deep!)
                _ => (124 + (c % 6)) as u16,
            };
            let frac = ((c * 41 + 17) & 0x7F) as u16;
            act[c] = (sign << 15) | (exp << 7) | frac;
        }
    }
    act
}

#[test]
fn test_gpu_gemv_gptq_int4_exact_n1_all_dtypes() {
    let ctx = NextGenVulkanContext::new().expect("Vulkan context");
    let num_rows = 32usize;
    let num_cols = 128usize;
    let group_size = 128usize;

    let (qweight, scales, qzeros, g_idx, bias) =
        build_synthetic_gptq_raw(0x1357, num_rows, num_cols, group_size, false, true, true, true);
    let encoded = encode_gptq_int4_split_core(&GptqInt4RawInput {
        num_rows,
        num_cols,
        group_size,
        qweight_u32: &qweight,
        scales_fp16: &scales,
        qzeros_u32: &qzeros,
        g_idx_i32: &g_idx,
        bias_fp16: bias.as_deref(),
        qzeros_plus_one: true,
        omit_inline_col_perm: true,
    })
    .expect("encode gptq 2d");

    let buf1 = Arc::new(
        ctx.alloc_and_upload_device(&u32_slice_to_bytes(&encoded.buf1_u32))
            .expect("upload buf1"),
    );
    let buf2 = Arc::new(
        ctx.alloc_and_upload_device(&u32_slice_to_bytes(&encoded.buf2_u32))
            .expect("upload buf2"),
    );
    let perm_buf = Arc::new(
        ctx.alloc_and_upload_device(&u16_slice_to_bytes(&encoded.col_perm_u16))
            .expect("upload col_perm"),
    );
    register_gptq_headers(buf1.raw_buffer(), encoded.buf1_header, encoded.buf2_header);

    let weight = LoadedNextGenWeight {
        logical_name: "test_gptq_exact_n1".to_string(),
        format_id: FormatId::GptqInt4SplitThreeBitCore,
        orig_dtype: "GPTQ_INT4".to_string(),
        orig_shape: vec![num_rows, num_cols],
        buf1_header: None,
        buf2_header: None,
        weight_buf1: buf1,
        weight_buf2: Some(buf2),
        column_shift_buf: Some(perm_buf),
        paired_perm_group: None,
    };
    let mut scratch = MatrixDispatchScratch::allocate(&ctx, 16, num_cols as u32, num_rows as u32)
        .expect("scratch");
    let out_gpu = ctx.alloc_and_upload_device(&vec![0u8; num_rows * 4]).expect("out_gpu");
    let ref_sdot_gpu = ctx
        .alloc_and_upload_device(&vec![0u8; num_rows * 4])
        .expect("ref_sdot_gpu");

    for act_dtype in [NextGenDtype::Bf16, NextGenDtype::Fp16] {
        let is_fp16_act = act_dtype == NextGenDtype::Fp16;
        let act_vals = build_test_activations(num_cols, is_fp16_act);
        let in_gpu = ctx
            .alloc_and_upload_device(&pack_u16_pairs(&act_vals))
            .expect("in_gpu");

        for out_dtype in [NextGenDtype::Bf16, NextGenDtype::Fp16, NextGenDtype::Fp32] {
            let mut rec = ctx.begin_recording(true).expect("rec");
            record_gptq_int4_linear(
                &ctx,
                &mut rec,
                &weight,
                BufferBinding::whole(&in_gpu),
                BufferBinding::whole(&out_gpu),
                &mut scratch,
                1,
                act_dtype,
                out_dtype,
                0,
                false,
            )
            .expect("record exact_n1");
            // Cross-check directly against gemm_gptq_int4_verify_sdot!
            let pc = build_gptq_pc(
                &encoded.buf1_header,
                &encoded.buf2_header,
                1,
                act_dtype,
                out_dtype,
                (num_cols as u32).div_ceil(2),
                if out_dtype == NextGenDtype::Fp32 {
                    num_rows as u32
                } else {
                    (num_rows as u32).div_ceil(2)
                },
                0,
                false,
                true,
            );
            let sdot_pipe = ctx
                .load_pipeline("gemm_gptq_int4_verify_sdot", NextGenLayoutKind::LayoutB, Some(128))
                .expect("sdot pipe");
            rec.dispatch_raw_pc(
                &sdot_pipe,
                &[
                    BufferBinding::whole(&weight.weight_buf1),
                    BufferBinding::whole(weight.weight_buf2.as_ref().unwrap()),
                    BufferBinding::whole(&scratch.sliced_act_buf),
                    ctx.dummy_binding(),
                    BufferBinding::whole(&ref_sdot_gpu),
                    ctx.dummy_binding(),
                ],
                bytemuck::bytes_of(&pc),
                encoded.buf1_header.num_m_tiles,
                1,
                1,
            )
            .expect("dispatch sdot");
            rec.compute_barrier();
            let graph = rec.finish().expect("finish");
            ctx.submit_and_wait(&graph).expect("submit");

            let out_bytes = ctx.download_from_device(&out_gpu, 0, num_rows * 4).expect("dl out");
            let ref_bytes = ctx
                .download_from_device(&ref_sdot_gpu, 0, num_rows * 4)
                .expect("dl ref");

            for row in 0..num_rows {
                let (sum_v, sum_e) = oracle_gptq_exact_row(
                    row,
                    num_rows,
                    num_cols,
                    group_size,
                    &qweight,
                    &scales,
                    &qzeros,
                    &g_idx,
                    bias.as_deref(),
                    true,
                    &act_vals,
                    is_fp16_act,
                );
                let exp_bits = cast_dyadic_to_dtype(sum_v, sum_e, out_dtype);
                let (got_bits, sdot_bits) = if out_dtype == NextGenDtype::Fp32 {
                    (
                        unpack_u32_words(&out_bytes, num_rows)[row],
                        unpack_u32_words(&ref_bytes, num_rows)[row],
                    )
                } else {
                    (
                        unpack_u16_words(&out_bytes, num_rows)[row] as u32,
                        unpack_u16_words(&ref_bytes, num_rows)[row] as u32,
                    )
                };
                assert_eq!(
                    got_bits, sdot_bits,
                    "exact_n1 vs verify_sdot mismatch act={:?} out={:?} row={}: got=0x{:X} sdot=0x{:X}",
                    act_dtype, out_dtype, row, got_bits, sdot_bits
                );
                assert_eq!(
                    got_bits, exp_bits,
                    "exact_n1 vs pure-int oracle mismatch act={:?} out={:?} row={}: got=0x{:X} exp=0x{:X}",
                    act_dtype, out_dtype, row, got_bits, exp_bits
                );
            }
        }
    }
}

#[test]
fn test_gpu_moe_3d_gptq_int4_exact_n1_and_draft_n1() {
    let ctx = NextGenVulkanContext::new().expect("Vulkan context");
    let num_experts = 4usize;
    let num_rows = 32usize;
    let num_cols = 128usize;
    let group_size = 128usize;

    let mut raw_experts = Vec::with_capacity(num_experts);
    for ex in 0..num_experts {
        raw_experts.push(build_synthetic_gptq_raw(
            0x2468 + ex as u32 * 131,
            num_rows,
            num_cols,
            group_size,
            false,
            false,
            false,
            false,
        ));
    }
    let inputs: Vec<GptqInt4RawInput<'_>> = raw_experts
        .iter()
        .map(|(qw, sc, qz, gi, b)| GptqInt4RawInput {
            num_rows,
            num_cols,
            group_size,
            qweight_u32: qw,
            scales_fp16: sc,
            qzeros_u32: qz,
            g_idx_i32: gi,
            bias_fp16: b.as_deref(),
            qzeros_plus_one: false,
            omit_inline_col_perm: true,
        })
        .collect();
    let encoded = encode_gptq_int4_moe_3d_slab(&inputs).expect("encode moe 3d");
    let subhdr = GptqMoe3dSubheader::from_buf1_words(&encoded.buf1_u32).expect("subhdr");

    let buf1 = Arc::new(
        ctx.alloc_and_upload_device(&u32_slice_to_bytes(&encoded.buf1_u32))
            .expect("upload buf1"),
    );
    let buf2 = Arc::new(
        ctx.alloc_and_upload_device(&u32_slice_to_bytes(&encoded.buf2_u32))
            .expect("upload buf2"),
    );
    register_gptq_headers(buf1.raw_buffer(), encoded.buf1_header, encoded.buf2_header);
    register_gptq_moe_subheader(buf1.raw_buffer(), subhdr);

    let slab = LoadedNextGenWeight {
        logical_name: "test_gptq_moe_3d".to_string(),
        format_id: FormatId::GptqInt4SplitThreeBitCore,
        orig_dtype: "GPTQ_INT4".to_string(),
        orig_shape: vec![num_experts, num_rows, num_cols],
        buf1_header: None,
        buf2_header: None,
        weight_buf1: buf1,
        weight_buf2: Some(buf2),
        column_shift_buf: None,
        paired_perm_group: None,
    };
    let mut scratch = MatrixDispatchScratch::allocate(&ctx, 16, num_cols as u32, num_rows as u32)
        .expect("scratch");
    let chosen_expert = 2usize;
    let routes_gpu = ctx
        .alloc_and_upload_device(&u32_slice_to_bytes(&[0u32, chosen_expert as u32]))
        .expect("routes_gpu");
    let out_gpu = ctx.alloc_and_upload_device(&vec![0u8; num_rows * 4]).expect("out_gpu");
    let ref_sdot_gpu = ctx
        .alloc_and_upload_device(&vec![0u8; num_rows * 4])
        .expect("ref_sdot_gpu");
    let (qw, sc, qz, gi, _) = &raw_experts[chosen_expert];

    for act_dtype in [NextGenDtype::Bf16, NextGenDtype::Fp16] {
        let is_fp16_act = act_dtype == NextGenDtype::Fp16;
        let act_vals = build_test_activations(num_cols, is_fp16_act);
        let in_gpu = ctx
            .alloc_and_upload_device(&pack_u16_pairs(&act_vals))
            .expect("in_gpu");

        for out_dtype in [NextGenDtype::Bf16, NextGenDtype::Fp16, NextGenDtype::Fp32] {
            // 1. Exact N=1 3D MoE GEMV (verified vs pure-int oracle AND moe_gptq_int4_gemm_3d_sdot)
            let mut rec = ctx.begin_recording(true).expect("rec exact");
            record_gptq_int4_moe_3d(
                &ctx,
                &mut rec,
                &mut scratch,
                &slab,
                BufferBinding::whole(&in_gpu),
                BufferBinding::whole(&routes_gpu),
                0,
                BufferBinding::whole(&out_gpu),
                1,
                1,
                act_dtype,
                out_dtype,
                true,
            )
            .expect("record moe exact_n1");
            let pc = moe_dispatch::build_gptq_moe_pc(
                &slab,
                1,
                num_experts as u32,
                act_dtype,
                out_dtype,
                (num_cols as u32).div_ceil(2),
                if out_dtype == NextGenDtype::Fp32 {
                    num_rows as u32
                } else {
                    (num_rows as u32).div_ceil(2)
                },
                0,
            )
            .expect("moe pc");
            let sdot_pipe = ctx
                .load_pipeline("moe_gptq_int4_gemm_3d_sdot", NextGenLayoutKind::LayoutB, Some(128))
                .expect("moe sdot pipe");
            rec.dispatch_raw_pc(
                &sdot_pipe,
                &[
                    BufferBinding::whole(&slab.weight_buf1),
                    BufferBinding::whole(slab.weight_buf2.as_ref().unwrap()),
                    BufferBinding::whole(&scratch.sliced_act_buf),
                    ctx.dummy_binding(),
                    BufferBinding::whole(&ref_sdot_gpu),
                    BufferBinding::whole(&routes_gpu),
                ],
                bytemuck::bytes_of(&pc),
                encoded.buf1_header.num_m_tiles,
                1,
                1,
            )
            .expect("dispatch moe sdot");
            rec.compute_barrier();
            ctx.submit_and_wait(&rec.finish().expect("finish")).expect("submit");

            let out_bytes = ctx.download_from_device(&out_gpu, 0, num_rows * 4).expect("dl exact");
            let ref_bytes = ctx.download_from_device(&ref_sdot_gpu, 0, num_rows * 4).expect("dl sdot");
            for row in 0..num_rows {
                let (sum_v, sum_e) = oracle_gptq_exact_row(
                    row, num_rows, num_cols, group_size, qw, sc, qz, gi, None, false, &act_vals,
                    is_fp16_act,
                );
                let exp_bits = cast_dyadic_to_dtype(sum_v, sum_e, out_dtype);
                let (got_bits, sdot_bits) = if out_dtype == NextGenDtype::Fp32 {
                    (
                        unpack_u32_words(&out_bytes, num_rows)[row],
                        unpack_u32_words(&ref_bytes, num_rows)[row],
                    )
                } else {
                    (
                        unpack_u16_words(&out_bytes, num_rows)[row] as u32,
                        unpack_u16_words(&ref_bytes, num_rows)[row] as u32,
                    )
                };
                assert_eq!(got_bits, sdot_bits, "moe exact_n1 vs sdot mismatch row={}", row);
                assert_eq!(got_bits, exp_bits, "moe exact_n1 vs oracle mismatch row={}", row);
            }

            // 2. Draft N=1 3D MoE GEMV (reads ONLY Buffer 1; verified vs pure-int draft_bfp30_merge oracle)
            let mut rec_d = ctx.begin_recording(true).expect("rec draft");
            record_gptq_int4_moe_3d_draft(
                &ctx,
                &mut rec_d,
                &mut scratch,
                &slab,
                BufferBinding::whole(&in_gpu),
                BufferBinding::whole(&routes_gpu),
                0,
                BufferBinding::whole(&out_gpu),
                1,
                1,
                act_dtype,
                out_dtype,
                true,
            )
            .expect("record moe draft_n1");
            ctx.submit_and_wait(&rec_d.finish().expect("finish draft")).expect("submit draft");

            let draft_bytes = ctx.download_from_device(&out_gpu, 0, num_rows * 4).expect("dl draft");
            for row in 0..num_rows {
                let (dm, de) = oracle_gptq_draft_row(
                    row, num_rows, num_cols, group_size, qw, sc, qz, false, &act_vals, is_fp16_act,
                );
                let exp_bits = cast_dyadic_to_dtype(dm as i128, de, out_dtype);
                let got_bits = if out_dtype == NextGenDtype::Fp32 {
                    unpack_u32_words(&draft_bytes, num_rows)[row]
                } else {
                    unpack_u16_words(&draft_bytes, num_rows)[row] as u32
                };
                assert_eq!(
                    got_bits, exp_bits,
                    "moe draft_n1 mismatch act={:?} out={:?} row={}: got=0x{:X} exp=0x{:X}",
                    act_dtype, out_dtype, row, got_bits, exp_bits
                );
            }
        }
    }
}

#[test]
fn test_gpu_epilogue_gptq_int4_splitk_rne() {
    let ctx = NextGenVulkanContext::new().expect("Vulkan context");
    let num_rows = 35usize; // odd tail row!
    let num_tokens = 2usize;
    let split_k_slices = 4usize;

    let mut partials_u32 = Vec::with_capacity(split_k_slices * num_tokens * num_rows * 4);
    let mut bias_fp16 = vec![0u16; num_rows];
    let mut expected_sums = vec![(0i128, 0i32); num_tokens * num_rows];

    for r in 0..num_rows {
        let sign = ((r * 3 + 1) & 1) as u16;
        let exp = (10 + (r % 5)) as u16;
        let frac = ((r * 173 + 9) & 0x3FF) as u16;
        bias_fp16[r] = if r % 7 == 0 { 0 } else { (sign << 15) | (exp << 10) | frac };
    }
    // Explicitly test non-finite FP16 bias preservation (`+Inf`, `-Inf`, `qNaN`) across all output dtypes.
    bias_fp16[32] = 0x7C00; // +Inf
    bias_fp16[33] = 0xFC00; // -Inf
    bias_fp16[34] = 0x7E00; // qNaN

    let mut slice_records = vec![(0i128, 0i32); split_k_slices * num_tokens * num_rows];
    for s in 0..split_k_slices {
        for t in 0..num_tokens {
            for r in 0..num_rows {
                let idx = (s * num_tokens + t) * num_rows + r;
                // Deliberate cancellation + tie-to-even + zero rows
                let val: i64 = match (s, r % 5) {
                    (_, 0) => 0,
                    (0, 1) => 1 << 20,
                    (1, 1) => -(1 << 20),
                    (2, 1) => 3,
                    (3, 1) => 2,
                    _ => ((s as i64 - 1) * 1025) + (t as i64 * 17) - (r as i64 * 13),
                };
                let exp2 = -12 + ((s + r) % 4) as i32;
                slice_records[idx] = (val as i128, exp2);
                let (mag_lo, mag_hi, flags) = if val == 0 {
                    (0u32, 0u32, 0u32)
                } else {
                    let abs = val.unsigned_abs();
                    let sign_flag = if val < 0 { STICKY64_FLAG_SIGN } else { 0 };
                    (abs as u32, (abs >> 32) as u32, sign_flag | STICKY64_FLAG_NONZERO)
                };
                partials_u32.extend_from_slice(&[mag_lo, mag_hi, exp2 as u32, flags]);
            }
        }
    }

    for t in 0..num_tokens {
        for r in 0..num_rows {
            let mut terms = Vec::with_capacity(split_k_slices + 1);
            for s in 0..split_k_slices {
                terms.push(slice_records[(s * num_tokens + t) * num_rows + r]);
            }
            let (bm, be) = decode_fp16_exact_i64(bias_fp16[r]);
            if bm != 0 {
                terms.push((bm as i128, be));
            }
            expected_sums[t * num_rows + r] = sum_exact_terms(&terms);
        }
    }

    let partials_gpu = ctx
        .alloc_and_upload_device(&u32_slice_to_bytes(&partials_u32))
        .expect("upload partials");
    let bias_gpu = ctx
        .alloc_and_upload_device(&u16_slice_to_bytes(&bias_fp16))
        .expect("upload bias");
    let out_gpu = ctx
        .alloc_and_upload_device(&vec![0u8; num_tokens * num_rows * 4])
        .expect("out_gpu");

    for out_dtype in [NextGenDtype::Bf16, NextGenDtype::Fp16, NextGenDtype::Fp32] {
        let out_row_stride_u32 = if out_dtype == NextGenDtype::Fp32 {
            num_rows as u32
        } else {
            (num_rows as u32).div_ceil(2)
        };
        let pc = GptqInt4PushConstants {
            num_rows: num_rows as u32,
            num_tokens: num_tokens as u32,
            flags: (out_dtype.as_u32() & 0xF) | GPTQ_PC_FLAG_HAS_NONZERO_BIAS,
            split_k_slices: split_k_slices as u32,
            out_row_stride_u32,
            ..GptqInt4PushConstants::default()
        };
        let lx = 128u32
            .min(ctx.caps.max_compute_work_group_invocations)
            .max(ctx.base_spec.subgroup_size);
        let kulisch_gpu = ctx
            .allocator
            .alloc_device_buffer(1024)
            .expect("kulisch gpu");
        let pipe = ctx
            .load_pipeline("epilogue_gptq_int4_splitk_rne_core13", NextGenLayoutKind::LayoutA, Some(lx))
            .expect("epilogue pipe");
        let mut rec = ctx.begin_recording(true).expect("rec");
        rec.dispatch_raw_pc(
            &pipe,
            &[
                BufferBinding::whole(&partials_gpu),
                BufferBinding::whole(&bias_gpu),
                BufferBinding::whole(&out_gpu),
                BufferBinding::whole(&kulisch_gpu),
            ],
            bytemuck::bytes_of(&pc),
            (num_rows as u32).div_ceil(lx),
            num_tokens as u32,
            1,
        )
        .expect("dispatch epilogue");
        rec.compute_barrier();
        ctx.submit_and_wait(&rec.finish().expect("finish")).expect("submit");

        let out_bytes = ctx
            .download_from_device(&out_gpu, 0, num_tokens * out_row_stride_u32 as usize * 4)
            .expect("dl epilogue");
        for t in 0..num_tokens {
            let tok_bytes = &out_bytes[t * out_row_stride_u32 as usize * 4..];
            for r in 0..num_rows {
                let got_bits = if out_dtype == NextGenDtype::Fp32 {
                    unpack_u32_words(tok_bytes, num_rows)[r]
                } else {
                    unpack_u16_words(tok_bytes, num_rows)[r] as u32
                };
                if r == 32 {
                    let exp_pos_inf = match out_dtype {
                        NextGenDtype::Fp32 => 0x7F80_0000u32,
                        NextGenDtype::Fp16 => 0x7C00u32,
                        NextGenDtype::Bf16 => 0x7F80u32,
                        _ => unreachable!(),
                    };
                    assert_eq!(got_bits, exp_pos_inf, "epilogue +Inf bias out={:?} t={}", out_dtype, t);
                    continue;
                }
                if r == 33 {
                    let exp_neg_inf = match out_dtype {
                        NextGenDtype::Fp32 => 0xFF80_0000u32,
                        NextGenDtype::Fp16 => 0xFC00u32,
                        NextGenDtype::Bf16 => 0xFF80u32,
                        _ => unreachable!(),
                    };
                    assert_eq!(got_bits, exp_neg_inf, "epilogue -Inf bias out={:?} t={}", out_dtype, t);
                    continue;
                }
                if r == 34 {
                    let is_nan = match out_dtype {
                        NextGenDtype::Fp32 => (got_bits & 0x7F80_0000) == 0x7F80_0000 && (got_bits & 0x007F_FFFF) != 0,
                        NextGenDtype::Fp16 => (got_bits & 0x7C00) == 0x7C00 && (got_bits & 0x03FF) != 0,
                        NextGenDtype::Bf16 => (got_bits & 0x7F80) == 0x7F80 && (got_bits & 0x007F) != 0,
                        _ => unreachable!(),
                    };
                    assert!(is_nan, "epilogue NaN bias out={:?} t={}: got=0x{:X}", out_dtype, t, got_bits);
                    continue;
                }
                let (sv, se) = expected_sums[t * num_rows + r];
                let exp_bits = cast_dyadic_to_dtype(sv, se, out_dtype);
                assert_eq!(
                    got_bits, exp_bits,
                    "epilogue splitk mismatch out={:?} t={} r={}: got=0x{:X} exp=0x{:X}",
                    out_dtype, t, r, got_bits, exp_bits
                );
            }
        }
    }
}

#[test]
fn test_gpu_gemv_gptq_int4_passthrough_matches_oracle_and_quantized() {
    let ctx = NextGenVulkanContext::new().expect("vulkan ctx");
    let num_rows = 32usize;
    let num_cols = 256usize;
    let group_size = 128usize;
    let num_groups = num_cols / group_size;

    let (qweight, scales, qzeros, g_idx, _bias) =
        build_synthetic_gptq_raw(0x2468, num_rows, num_cols, group_size, false, true, false, true);

    let qw_gpu = ctx
        .alloc_and_upload_device(bytemuck::cast_slice(&qweight))
        .expect("qweight gpu");
    let sc_gpu = ctx
        .alloc_and_upload_device(bytemuck::cast_slice(&scales))
        .expect("scales gpu");
    let qz_gpu = ctx
        .alloc_and_upload_device(bytemuck::cast_slice(&qzeros))
        .expect("qzeros gpu");
    let gi_gpu = ctx
        .alloc_and_upload_device(bytemuck::cast_slice(&g_idx))
        .expect("g_idx gpu");

    register_gptq_passthrough(
        qw_gpu.raw_buffer(),
        GptqPassthroughMeta {
            scales: Arc::new(sc_gpu),
            qzeros: Some(Arc::new(qz_gpu)),
            g_idx: Some(Arc::new(gi_gpu)),
            group_size: group_size as u32,
            num_groups: num_groups as u32,
            uniform_zero_point: 8,
            qzeros_plus_one: true,
            moe_gidx_word_off: u32::MAX,
        },
    );
    let passthrough_w = LoadedNextGenWeight {
        logical_name: "test_gptq_passthrough".to_string(),
        format_id: crate::next_gen_runtime::abi::FormatId::Passthrough,
        orig_dtype: "GPTQ_I4".to_string(),
        orig_shape: vec![num_rows, num_cols],
        buf1_header: None,
        buf2_header: None,
        weight_buf1: Arc::new(qw_gpu),
        weight_buf2: None,
        column_shift_buf: None,
        paired_perm_group: None,
    };

    for (act_dtype, is_fp16_act) in [(NextGenDtype::Bf16, false), (NextGenDtype::Fp16, true)] {
        let mut x_raw16 = Vec::with_capacity(num_cols);
        let mut rng = 0xCAFE_1234u64;
        for _ in 0..num_cols {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let sign = ((rng >> 63) & 1) as i128;
            let mag = (((rng >> 48) & 0x7F) as i128) + 1;
            let val = if sign != 0 { -mag } else { mag };
            x_raw16.push(cast_dyadic_to_dtype(val, -6, act_dtype) as u16);
        }
        let x_gpu = ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&x_raw16))
            .expect("x gpu");

        let mut scratch = MatrixDispatchScratch::allocate(&ctx, 1, num_cols as u32, num_rows as u32)
            .expect("scratch");
        for out_dtype in [NextGenDtype::Bf16, NextGenDtype::Fp16, NextGenDtype::Fp32] {
            let out_bytes_len = if out_dtype == NextGenDtype::Fp32 {
                num_rows * 4
            } else {
                num_rows * 2
            };
            let out_gpu = ctx
                .allocator
                .alloc_device_buffer(out_bytes_len.max(256))
                .expect("out gpu");
            let mut rec = ctx.begin_recording(true).expect("rec");
            record_gptq_int4_passthrough(
                &ctx,
                &mut rec,
                &mut scratch,
                &passthrough_w,
                BufferBinding::whole(&x_gpu),
                BufferBinding::whole(&out_gpu),
                1,
                act_dtype,
                out_dtype,
            )
            .expect("record gptq passthrough");
            ctx.submit_and_wait(&rec.finish().expect("finish"))
                .expect("submit");
            let got_bytes = ctx
                .download_from_device(&out_gpu, 0, out_bytes_len)
                .expect("download");

            for row in 0..num_rows {
                let (sv, se) = oracle_gptq_exact_row(
                    row,
                    num_rows,
                    num_cols,
                    group_size,
                    &qweight,
                    &scales,
                    &qzeros,
                    &g_idx,
                    None,
                    true,
                    &x_raw16,
                    is_fp16_act,
                );
                let exp_bits = cast_dyadic_to_dtype(sv, se, out_dtype);
                let got_bits = if out_dtype == NextGenDtype::Fp32 {
                    unpack_u32_words(&got_bytes, num_rows)[row]
                } else {
                    unpack_u16_words(&got_bytes, num_rows)[row] as u32
                };
                assert_eq!(
                    got_bits, exp_bits,
                    "GPTQ passthrough mismatch act={:?} out={:?} row={}: got=0x{:X} exp=0x{:X}",
                    act_dtype, out_dtype, row, got_bits, exp_bits
                );
            }
        }
    }
}

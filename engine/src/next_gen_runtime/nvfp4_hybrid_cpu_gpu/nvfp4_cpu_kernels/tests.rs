// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Unit and cross-ISA parity tests for pure-integer NVFP4 CPU expert kernels.
//!
//! Used by: `nvfp4_cpu_kernels/mod.rs` (`#[cfg(test)]`).
//! Calls: `nvfp4_cpu_kernels::*`, `super::super::{nvfp4_cpu_math, nvfp4_cpu_quant}`.

use super::super::nvfp4_cpu_math::{
    decode_e4m3fn_dyadic, decode_ue4m3_dyadic, exact_dyadic_to_f32_bits_rne,
    f32_bits_to_exact_dyadic, StickyAccI64, StickySuperAccI128, E2M1_BIASED_U8, E2M1_BIAS,
    E2M1_DOUBLED_SIGNED,
};
use super::super::nvfp4_cpu_quant::{
    quantize_act_bf16_row, quantize_act_f32_row, QuantizedActivation,
};
use super::*;

fn bf16_from_dyadic_int(sig: i128, exp2: i32) -> u16 {
    super::super::nvfp4_cpu_math::exact_dyadic_to_bf16_rne(sig, exp2)
}

#[test]
fn test_e2m1_bias12_algebraic_identity() {
    for nib in 0..16usize {
        assert_eq!(
            (E2M1_BIASED_U8[nib] as i32) - E2M1_BIAS,
            E2M1_DOUBLED_SIGNED[nib] as i32
        );
    }
    let packed = [0x10u8, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE];
    let q: [i8; 16] = [
        -127, 1, -3, 17, 127, -64, 5, -9, 12, -12, 42, -43, 0, 1, -1, 100,
    ];
    let mut neg_bias = [0i32; 4];
    for g in 0..4 {
        neg_bias[g] = -E2M1_BIAS
            * ((q[g * 4] as i32)
                + (q[g * 4 + 1] as i32)
                + (q[g * 4 + 2] as i32)
                + (q[g * 4 + 3] as i32));
    }
    let mut oracle = 0i32;
    for i in 0..16 {
        let nib = if i % 2 == 0 {
            packed[i / 2] & 0x0F
        } else {
            (packed[i / 2] >> 4) & 0x0F
        };
        oracle += (E2M1_DOUBLED_SIGNED[nib as usize] as i32) * (q[i] as i32);
    }
    assert_eq!(block16_biased_dot_scalar(&packed, &q, &neg_bias), oracle);
}

#[test]
fn test_e4m3fn_and_ue4m3_exact_decode() {
    assert_eq!(decode_e4m3fn_dyadic(0x00), (false, 0, 0));
    assert_eq!(decode_e4m3fn_dyadic(0x7F), (false, 0, 0));
    assert_eq!(decode_e4m3fn_dyadic(0xFF), (false, 0, 0));
    // Subnormal 1 * 2^-9
    assert_eq!(decode_e4m3fn_dyadic(0x01), (false, 1, -9));
    // Max finite normal: exp=15, man=6 => (8+6) * 2^(15-10) = 14 * 2^5 = 448.
    assert_eq!(decode_e4m3fn_dyadic(0x7E), (false, 14, 5));
    assert_eq!(decode_e4m3fn_dyadic(0xFE), (true, 14, 5));
    assert_eq!(decode_ue4m3_dyadic(0xFE), (14, 5));
}

#[test]
fn test_f32_dyadic_roundtrip_and_rne() {
    let samples: [u32; 8] = [
        0x0000_0000,
        0x0000_0001, // smallest subnormal
        0x007F_FFFF, // largest subnormal
        0x0080_0000, // smallest normal
        0x3F80_0000, // 1.0
        0xBF80_0000, // -1.0
        0x4049_0FDB, // pi approx
        0x7F7F_FFFF, // max finite
    ];
    for bits in samples {
        let (neg, exp2, sig) = f32_bits_to_exact_dyadic(bits).unwrap();
        let signed = if neg { -(sig as i128) } else { sig as i128 };
        assert_eq!(exact_dyadic_to_f32_bits_rne(signed, exp2), bits);
    }
    // Tie-to-even test around 1.0 + 0.5 ULP => 1.0 (even LSB), 1.0 + 1.5 ULP => 1.0 + 2 ULP.
    assert_eq!(
        exact_dyadic_to_f32_bits_rne((1i128 << 24) + 1, -24),
        0x3F80_0000
    );
    assert_eq!(
        exact_dyadic_to_f32_bits_rne((1i128 << 24) + 3, -24),
        0x3F80_0002
    );
}

#[test]
fn test_sticky_acc_i64_and_i128_beat_i32_counterexamples() {
    // Counterexample 1 from ACCUMULATOR_WIDTH_REFERENCE.md §3.2: (2^20 + 2^-10) - 2^20 == 2^-10.
    let t0 = StickyAccI64::from_i64(1, 20);
    let t1 = StickyAccI64::from_i64(1, -10);
    let t2 = StickyAccI64::from_i64(-1, 20);
    let left = t0.merge(t1).merge(t2);
    let right = t0.merge(t2).merge(t1);
    assert_eq!(left.to_bf16_rne(), 0x3A80);
    assert_eq!(right.to_bf16_rne(), 0x3A80);

    // Counterexample 3: 28560*2^16 + 28557 - 28560*2^16 == 28557.0 (FP32 0x46DF1A00).
    let d0 = StickyAccI64::from_i64(28560, 16);
    let d1 = StickyAccI64::from_i64(28557, 0);
    let d2 = StickyAccI64::from_i64(-28560, 16);
    assert_eq!(d0.merge(d1).merge(d2).to_f32_bits_rne(), 0x46DF_1A00);

    // (2^25+1)*2^8 + (2^25+13) - 2^25*2^8 == 2^25 + 269 == 33,554,701 -> FP32 0x4C00_0043.
    let g0 = StickySuperAccI128::from_sign_mag(false, (1u128 << 25) + 1, 8);
    let g1 = StickySuperAccI128::from_sign_mag(false, (1u128 << 25) + 13, 0);
    let g2 = StickySuperAccI128::from_sign_mag(true, 1u128 << 25, 8);
    let expected_g = exact_dyadic_to_f32_bits_rne((1i128 << 25) + 269, 0);
    assert_eq!(expected_g, 0x4C00_0043);
    assert_eq!(g0.merge(g1).merge(g2).to_f32_bits_rne(), expected_g);
    assert_eq!(g0.merge(g2).merge(g1).to_f32_bits_rne(), expected_g);

    // Extreme exponent gap must not wrap i32 subtraction.
    let far_hi = StickyAccI64::from_i64(1, 2_000_000_000);
    let far_lo = StickyAccI64::from_i64(1, -2_000_000_000);
    assert_eq!(far_hi.merge(far_lo).exp2, far_hi.exp2 - 61);
    let far_hi128 = StickySuperAccI128::from_sign_mag(false, 1, 2_000_000_000);
    let far_lo128 = StickySuperAccI128::from_sign_mag(false, 1, -2_000_000_000);
    assert_eq!(far_hi128.merge(far_lo128).exp2, far_hi128.exp2 - 125);

    // Full 126-bit x 24-bit scale multiply preserves precision past bit 64.
    let big = StickySuperAccI128::from_sign_mag(false, (1u128 << 120) + 1, 0);
    let scaled = big.apply_dyadic_scale(false, 1u32 << 20, -20);
    assert_eq!(scaled.mag, (1u128 << 120) + 1);
    assert_eq!(scaled.exp2, 0);

    // FP16 round-trip & subnormal/overflow checks.
    for bits in [0x0000u16, 0x0001, 0x03FF, 0x0400, 0x3C00, 0xBC00, 0x7BFF] {
        let (neg, e, sig) =
            super::super::nvfp4_cpu_math::fp16_bits_to_exact_dyadic(bits).unwrap();
        let s = if neg { -(sig as i128) } else { sig as i128 };
        assert_eq!(
            super::super::nvfp4_cpu_math::exact_dyadic_to_fp16_rne(s, e),
            bits
        );
    }
}

#[test]
fn test_quantize_act_power_of_two_and_zero_block() {
    let mut row = vec![0u16; 32];
    row[0] = bf16_from_dyadic_int(1, 0);   // 1.0
    row[1] = bf16_from_dyadic_int(-1, -1); // -0.5
    row[2] = bf16_from_dyadic_int(1, -2);  // 0.25
    // Block 1 remains all zero.
    let q = quantize_act_bf16_row(&row).unwrap();
    assert_eq!(q.exp2_scale[0], -6);
    assert_eq!(q.q_i8[0], 64);
    assert_eq!(q.q_i8[1], -32);
    assert_eq!(q.q_i8[2], 16);
    assert_eq!(q.exp2_scale[1], 0);
    assert!(q.q_i8[16..32].iter().all(|&v| v == 0));
    assert!(q.neg_bias[4..8].iter().all(|&v| v == 0));

    let f32_row: Vec<u32> = vec![0x3F80_0000; 16];
    let qf = quantize_act_f32_row(&f32_row).unwrap();
    assert_eq!(qf.exp2_scale[0], -6);
    assert!(qf.q_i8.iter().all(|&v| v == 64));
    assert!(qf.neg_bias.iter().all(|&v| v == -12 * 256));
}

#[test]
fn test_row_dot_avx2_matches_scalar_bit_exact() {
    // Test even and odd block counts (1, 2, 3, 5, 8 blocks) with wide E4M3FN exponents.
    for n_blocks in [1usize, 2, 3, 5, 8] {
        let mut packed_w = vec![0u8; n_blocks * 8];
        let mut scales = vec![0u8; n_blocks];
        let mut act_bf16 = vec![0u16; n_blocks * 16];
        for b in 0..n_blocks {
            for i in 0..8 {
                packed_w[b * 8 + i] = (((b * 7 + i * 3) & 0x0F)
                    | (((b * 5 + i * 11 + 1) & 0x0F) << 4))
                    as u8;
            }
            // Mix positive/negative normals, subnormal, zero, and NaN (0x7F).
            scales[b] = match b % 5 {
                0 => 0x38, // 1.0
                1 => 0x7E, // 448.0
                2 => 0x81, // -subnormal
                3 => 0x7F, // NaN -> 0
                _ => 0x45, // positive normal
            };
            for j in 0..16 {
                let sig = (b as i128) * 13 + (j as i128) * 7 - 25;
                act_bf16[b * 16 + j] = bf16_from_dyadic_int(sig, -3); // * 2^-3 = 0.125
            }
        }
        let act = quantize_act_bf16_row(&act_bf16).unwrap();
        let scalar = nvfp4_row_dot_scalar(&packed_w, &scales, &act);
        let dispatched = nvfp4_row_dot_dispatch(&packed_w, &scales, &act);
        assert_eq!(dispatched, scalar);

        // Independent exact integer dyadic oracle (align all terms to min exponent in i128).
        let mut terms: Vec<(i128, i32)> = Vec::new();
        let mut min_exp = i32::MAX;
        for b in 0..n_blocks {
            let (s_neg, s_mant, s_exp) = decode_e4m3fn_dyadic(scales[b]);
            if s_mant == 0 {
                continue;
            }
            let mut blk_sum = 0i128;
            for i in 0..16 {
                let byte = packed_w[b * 8 + i / 2];
                let nib = if i % 2 == 0 { byte & 0x0F } else { (byte >> 4) & 0x0F };
                blk_sum += (E2M1_DOUBLED_SIGNED[nib as usize] as i128)
                    * (act.q_i8[b * 16 + i] as i128);
            }
            if blk_sum != 0 {
                let signed = blk_sum * if s_neg { -(s_mant as i128) } else { s_mant as i128 };
                let e = (s_exp as i32) - 1 + act.exp2_scale[b];
                if e < min_exp {
                    min_exp = e;
                }
                terms.push((signed, e));
            }
        }
        let oracle_bf16 = if terms.is_empty() {
            0u16
        } else {
            let mut total = 0i128;
            for (sig, e) in terms {
                total += sig << ((e - min_exp) as u32);
            }
            super::super::nvfp4_cpu_math::exact_dyadic_to_bf16_rne(total, min_exp)
        };
        assert_eq!(scalar.to_bf16_rne(), oracle_bf16);

        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            let avx2 = unsafe { nvfp4_row_dot_avx2(&packed_w, &scales, &act) };
            assert_eq!(avx2, scalar);
        }
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vbmi")
            && std::is_x86_feature_detected!("avx512vnni")
        {
            let avx512 = unsafe { nvfp4_row_dot_avx512_vnni(&packed_w, &scales, &act) };
            assert_eq!(avx512, scalar);
        }
    }
}

#[test]
fn test_gu_and_down_tiles_match_exact_i128_oracle() {
    let hidden_dim = 32usize;
    let inter_dim = 16usize;
    let mk_weights = |rows: usize, cols: usize, seed: u8| -> (Vec<u8>, Vec<u8>) {
        let mut w = vec![0u8; rows * (cols / 2)];
        let mut s = vec![0u8; rows * (cols / 16)];
        for (i, byte) in w.iter_mut().enumerate() {
            *byte = ((i as u8).wrapping_mul(17).wrapping_add(seed)) & 0xFF;
        }
        for (i, byte) in s.iter_mut().enumerate() {
            *byte = if i % 3 == 0 { 0x38 } else { 0x30 }; // 1.0 or 0.5
        }
        (w, s)
    };
    let (gw, gs) = mk_weights(inter_dim, hidden_dim, 3);
    let (uw, us) = mk_weights(inter_dim, hidden_dim, 9);
    let (dw, ds) = mk_weights(hidden_dim, inter_dim, 15);
    let scales = ExpertGlobalScales {
        gate_s2_f32_bits: 0x3E80_0000, // 0.25
        up_s2_f32_bits: 0x3F00_0000,   // 0.5
        down_s2_f32_bits: 0x3F40_0000, // 0.75
    };
    let expert = Nvfp4ExpertSlices {
        hidden_dim,
        inter_dim,
        gate_packed_w: &gw,
        gate_scales_e4m3: &gs,
        up_packed_w: &uw,
        up_scales_e4m3: &us,
        down_packed_w: &dw,
        down_scales_e4m3: &ds,
        scales,
    };
    let mut x_bf16 = vec![0u16; hidden_dim];
    for (i, slot) in x_bf16.iter_mut().enumerate() {
        *slot = bf16_from_dyadic_int((i as i128) - 15, -2); // * 2^-2 = 0.25
    }
    let act = quantize_act_bf16_row(&x_bf16).unwrap();
    let mut hidden_q = QuantizedActivation {
        q_i8: vec![0i8; inter_dim],
        exp2_scale: vec![0i32; inter_dim / 16],
        neg_bias: vec![0i32; inter_dim / 4],
    };
    gu_tile_bf16(&expert, &act, 0, inter_dim, &mut hidden_q).unwrap();

    // Independently recompute Gate/Up rows using pure-integer i128 oracle + exact scale apply.
    let mut oracle_h_bf16 = [0u16; 16];
    let row_dot_i128 = |w_row: &[u8], s_row: &[u8], q_act: &QuantizedActivation, s2_bits: u32| -> u16 {
        let nb = q_act.exp2_scale.len();
        let mut min_e = i32::MAX;
        let mut terms: Vec<(i128, i32)> = Vec::new();
        for b in 0..nb {
            let (sn, sm, se) = decode_e4m3fn_dyadic(s_row[b]);
            if sm == 0 {
                continue;
            }
            let mut sum = 0i128;
            for i in 0..16 {
                let byte = w_row[b * 8 + i / 2];
                let nib = if i % 2 == 0 { byte & 0x0F } else { (byte >> 4) & 0x0F };
                sum += (E2M1_DOUBLED_SIGNED[nib as usize] as i128) * (q_act.q_i8[b * 16 + i] as i128);
            }
            if sum != 0 {
                let e = (se as i32) - 1 + q_act.exp2_scale[b];
                if e < min_e {
                    min_e = e;
                }
                terms.push((sum * if sn { -(sm as i128) } else { sm as i128 }, e));
            }
        }
        if terms.is_empty() {
            return 0;
        }
        let mut total = 0i128;
        for (sig, e) in terms {
            total += sig << ((e - min_e) as u32);
        }
        let (s2n, s2e, s2m) = f32_bits_to_exact_dyadic(s2_bits).unwrap();
        let scaled = total * if s2n { -(s2m as i128) } else { s2m as i128 };
        super::super::nvfp4_cpu_math::exact_dyadic_to_bf16_rne(scaled, min_e + s2e)
    };
    for r in 0..inter_dim {
        let g_b = row_dot_i128(
            &gw[r * (hidden_dim / 2)..(r + 1) * (hidden_dim / 2)],
            &gs[r * (hidden_dim / 16)..(r + 1) * (hidden_dim / 16)],
            &act,
            scales.gate_s2_f32_bits,
        );
        let u_b = row_dot_i128(
            &uw[r * (hidden_dim / 2)..(r + 1) * (hidden_dim / 2)],
            &us[r * (hidden_dim / 16)..(r + 1) * (hidden_dim / 16)],
            &act,
            scales.up_s2_f32_bits,
        );
        oracle_h_bf16[r] = super::super::nvfp4_cpu_math::mul_bf16_exact_rne(
            super::super::nvfp4_cpu_math::silu_bf16_transcendental(g_b),
            u_b,
        );
    }
    let mut oracle_hq = QuantizedActivation {
        q_i8: vec![0i8; inter_dim],
        exp2_scale: vec![0i32; 1],
        neg_bias: vec![0i32; inter_dim / 4],
    };
    oracle_hq.exp2_scale[0] = super::super::nvfp4_cpu_quant::quantize_act_bf16_block16(
        &oracle_h_bf16,
        (&mut oracle_hq.q_i8[..]).try_into().unwrap(),
        (&mut oracle_hq.neg_bias[..]).try_into().unwrap(),
    );
    assert_eq!(hidden_q, oracle_hq);

    let mut out_bf16 = vec![0u16; hidden_dim];
    down_tile_bf16(&expert, &hidden_q, 0, hidden_dim, &mut out_bf16).unwrap();

    let mut out_dec = vec![StickyAccI64::ZERO; hidden_dim];
    let route_w_bits = 0x3F80_0000u32; // 1.0
    down_tile_decode_sticky_i64(&expert, &hidden_q, route_w_bits, 0, hidden_dim, &mut out_dec)
        .unwrap();
    for r in 0..hidden_dim {
        let oracle_d = row_dot_i128(
            &dw[r * (inter_dim / 2)..(r + 1) * (inter_dim / 2)],
            &ds[r * (inter_dim / 16)..(r + 1) * (inter_dim / 16)],
            &oracle_hq,
            scales.down_s2_f32_bits,
        );
        assert_eq!(out_bf16[r], oracle_d);
        assert_eq!(out_dec[r].to_bf16_rne(), oracle_d);
    }
}

#[test]
fn test_avx512_8row_matches_scalar_all_e4m3_bytes() {
    #[cfg(target_arch = "x86_64")]
    if !(std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vbmi")
        && std::is_x86_feature_detected!("avx512vnni"))
    {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let rows = 8usize;
        let n_blocks = 40usize; // 640 elements, covers all 256 E4M3FN bytes across 8 rows (320 scales)
        let w_stride = n_blocks * 8;
        let s_stride = n_blocks;
        let mut w = vec![0u8; rows * w_stride];
        let mut s = vec![0u8; rows * s_stride];
        for (i, b) in w.iter_mut().enumerate() {
            *b = ((i as u32).wrapping_mul(37).wrapping_add(11) & 0xFF) as u8;
        }
        for (i, b) in s.iter_mut().enumerate() {
            *b = (i & 0xFF) as u8; // hits every single E4M3FN byte 0x00..=0xFF incl. subnormal, -0, NaN
        }
        let mut x_bf16 = vec![0u16; n_blocks * 16];
        for (i, v) in x_bf16.iter_mut().enumerate() {
            let blk = i / 16;
            let sig = ((i as i128) * 19 - 500) % 127;
            // Spread block exponents across 18 bits (within the 24-bit NB==40 window).
            let e = -12 + ((blk as i32) % 19);
            *v = bf16_from_dyadic_int(sig, e);
        }
        let act = quantize_act_bf16_row(&x_bf16).unwrap();
        let prep = PreparedActAvx512::from_activation(&act);
        assert!(prep.fast_base_exp.is_some());
        let mut out8 = [StickyAccI64::ZERO; 8];
        unsafe {
            nvfp4_8row_dot_prepared_avx512_vnni(
                w.as_ptr(),
                w_stride,
                s.as_ptr(),
                s_stride,
                &act.q_i8,
                &act.exp2_scale,
                &act.neg_bias,
                &prep,
                &mut out8,
            );
        }
        for r in 0..rows {
            let expected = nvfp4_row_dot_scalar(
                &w[r * w_stride..(r + 1) * w_stride],
                &s[r * s_stride..(r + 1) * s_stride],
                &act,
            );
            assert_eq!(out8[r], expected, "row {r} mismatch");
        }
    }
}

#[test]
fn test_bf16_exact_matches_scalar_and_handles_b1_cold_specials() {
    let k_cols = 128usize; // 2 blocks of 64 = 8 NVFP4 scale groups
    let w_stride = k_cols / 2;
    let s_stride = k_cols / 16;
    let rows = 8usize;
    let mut w = vec![0u8; rows * w_stride];
    let mut s = vec![0u8; rows * s_stride];
    let mut rng = 0x51C3_BA7Eu64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for b in &mut w {
        *b = next_u64() as u8;
    }
    for sb in &mut s {
        *sb = (next_u64() % 256) as u8;
    }

    // Case 1: fast-window finite normal BF16 values (no B1, no cold)
    let mut x_fast = vec![0u16; k_cols];
    for v in &mut x_fast {
        let sign = (next_u64() & 1) as u16;
        let exp = (125u16 + (next_u64() % 5) as u16) << 7;
        let mant = (next_u64() & 0x7F) as u16;
        *v = (sign << 15) | exp | mant;
    }
    x_fast[0] = 0x3F7F; // positive mant7==0x7F bump boundary
    x_fast[1] = 0xBF7F; // negative mant7==0x7F boundary
    let act_fast = super::super::nvfp4_cpu_quant::slice_act_bf16_row(&x_fast).unwrap();
    assert!(!act_fast.has_any_b1 && !act_fast.has_any_cold);
    assert!(act_fast.fast_base_act_exp.is_some());

    // Case 2: mixed B1 + cold + positive 0x7F at exp_delta==8 + subnormal + zero
    let mut x_mixed = x_fast.clone();
    let max_e = x_mixed
        .iter()
        .take(64)
        .map(|&v| super::super::nvfp4_cpu_quant::nvfp4_bf16_slice_exp(v))
        .max()
        .unwrap();
    x_mixed[3] = ((max_e - 10) as u16) << 7; // exp_delta==10 -> squarely in B1
    x_mixed[5] = (((max_e - 8) as u16) << 7) | 0x007F; // exp_delta==8, pos, mant7==0x7F -> cold
    x_mixed[7] = 0x0001; // subnormal -> cold
    x_mixed[9] = 0x2000; // exp_delta >= 16 -> cold
    x_mixed[11] = 0x0000; // zero
    let act_mixed = super::super::nvfp4_cpu_quant::slice_act_bf16_row(&x_mixed).unwrap();
    assert!(act_mixed.has_any_b1 && act_mixed.has_any_cold);

    for (label, act) in [("fast", &act_fast), ("mixed", &act_mixed)] {
        let mut out8 = [ExactMoEAcc::ZERO; 8];
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vbmi")
            && std::is_x86_feature_detected!("avx512vnni")
        {
            unsafe {
                nvfp4_8row_dot_bf16_exact_avx512_vnni(
                    w.as_ptr(),
                    w_stride,
                    s.as_ptr(),
                    s_stride,
                    act,
                    &mut out8,
                );
            }
            for r in 0..rows {
                let expected = nvfp4_row_dot_bf16_exact_scalar(
                    &w[r * w_stride..(r + 1) * w_stride],
                    &s[r * s_stride..(r + 1) * s_stride],
                    act,
                );
                if label == "fast" {
                    assert_eq!(out8[r], expected, "{label} row {r} mismatch");
                } else {
                    // Exact finite sum can differ by at most 1 sticky LSB when a subnormal
                    // (`2^-133`) merges after vs before the second 64-element block (`>62b` span).
                    assert_eq!(out8[r].nan, expected.nan, "{label} row {r} nan mismatch");
                    assert_eq!(out8[r].inf_sign, expected.inf_sign, "{label} row {r} inf mismatch");
                    assert_eq!(
                        out8[r].apply_f32_scale_and_to_bf16_rne(0x3F80_0000),
                        expected.apply_f32_scale_and_to_bf16_rne(0x3F80_0000),
                        "{label} row {r} bf16 mismatch"
                    );
                    if out8[r].acc != expected.acc {
                        let min_e = out8[r].acc.exp2.min(expected.acc.exp2);
                        let a_i128 = (out8[r].acc.acc as i128) << (out8[r].acc.exp2 - min_e);
                        let b_i128 = (expected.acc.acc as i128) << (expected.acc.exp2 - min_e);
                        assert!(
                            (a_i128 - b_i128).abs() <= 2,
                            "{label} row {r} exceeded 1 sticky LSB: left={:?} right={:?}",
                            out8[r].acc,
                            expected.acc
                        );
                    }
                }
            }
        }
    }

    // Case 3: exact IEEE-754 0 * Inf/NaN -> NaN when scale==0 and weight==0
    let mut x_inf = vec![0x3F80u16; k_cols];
    x_inf[0] = 0x7F80; // +Inf
    let act_inf = super::super::nvfp4_cpu_quant::slice_act_bf16_row(&x_inf).unwrap();
    let w_zero = vec![0u8; w_stride];
    let s_zero = vec![0u8; s_stride];
    let acc_nan = nvfp4_row_dot_bf16_exact_scalar(&w_zero, &s_zero, &act_inf);
    assert!(acc_nan.nan);
    assert_eq!(acc_nan.apply_f32_scale_and_to_bf16_rne(0x3F80_0000), 0x7FC0);
}

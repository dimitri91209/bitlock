// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Unit tests for `dispatch_matrix` planning, Split-K saturation, and pure-integer passthrough
//! (`engine/src/next_gen_runtime/dispatch_matrix/tests.rs`).
//!
//! Used by: `crate::next_gen_runtime::dispatch_matrix` (`#[cfg(test)]`).
//! Calls: `super::*`.

use super::moe_dispatch::record_moe_group_routes_bf16_with_cap_shift;
use super::planning::*;
use super::stage_a::*;
use super::*;
use crate::next_gen_runtime::abi::{
    ACT_LAYOUT_MODE_DUAL_COLPACKED_A0_A1, ACT_LAYOUT_MODE_STANDARD_A0_A1,
    ACT_LAYOUT_MODE_TRIPLE_COLPACKED_A0_A1_A2,
};

#[test]
fn test_mode_a_swar_coop_split_k_saturates_r9700_compute_units() {
    let max_partials_bytes = 16 * 1024 * 1024;
    let subgroups_per_workgroup = 8u32;
    let r9700_compute_units = 64u32;

    // Qwen3-8B concurrent {Q, K, V} (48 combined WGs, K=4096 -> 64 blk64):
    // single-wave floor 256/48=5 -> exact divisor S=4 (192 WGs, exact 16 tiles/slice, 0 tail).
    let (qkv_slices, qkv_tiles, qkv_query_bytes) = plan_mode_a_swar_coop_split_k(
        4096,
        4096,
        16,
        subgroups_per_workgroup,
        r9700_compute_units,
        48,
        1,
        max_partials_bytes,
    )
    .expect("Qwen3-8B concurrent QKV should use single-wave Split-K=4");
    assert_eq!((qkv_slices, qkv_tiles, qkv_query_bytes), (4, 16, 4 * 1024 * 1024));

    // Qwen3-8B standalone output/down projection (4096 rows, 4096 cols, 16 tokens):
    // 32 workgroups/slice -> 8 slices (256 workgroups = exact 2,048 Wave32s).
    let (output_slices, output_tiles, output_bytes) = plan_mode_a_swar_coop_split_k(
        4096,
        4096,
        16,
        subgroups_per_workgroup,
        r9700_compute_units,
        32,
        1,
        max_partials_bytes,
    )
    .expect("Qwen3-8B output projection should use Split-K=8");
    assert_eq!((output_slices, output_tiles, output_bytes), (8, 8, 8 * 1024 * 1024));

    // Qwen3-8B concurrent gate+up projections (12288 rows each, 4096 cols, 16 tokens):
    // 192 combined workgroups -> S=1 single-wave (192 WGs, 0 2nd-wave tail, 3 MiB each = 6 MiB total).
    let (gate_slices, gate_tiles, gate_bytes) = plan_mode_a_swar_coop_split_k(
        12288,
        4096,
        16,
        subgroups_per_workgroup,
        r9700_compute_units,
        192,
        1,
        max_partials_bytes,
    )
    .expect("Qwen3-8B concurrent gate/up should use single-wave S=1");
    assert_eq!((gate_slices, gate_tiles, gate_bytes), (1, 64, 3 * 1024 * 1024));
    assert!(gate_bytes * 2 <= max_partials_bytes);

    // TinyLlama-1.1B concurrent gate+up projections (5632 rows each, 2048 cols, 16 tokens):
    // 88 combined workgroups -> S=2 single-wave (176 WGs, exact 16 tiles/slice, 0 tail).
    let (tiny_gate_slices, tiny_gate_tiles, tiny_gate_bytes) = plan_mode_a_swar_coop_split_k(
        5632,
        2048,
        16,
        subgroups_per_workgroup,
        r9700_compute_units,
        88,
        1,
        max_partials_bytes,
    )
    .expect("TinyLlama concurrent gate/up should use single-wave Split-K=2");
    assert_eq!((tiny_gate_slices, tiny_gate_tiles), (2, 16));
    assert!(tiny_gate_bytes * 2 <= max_partials_bytes);

    // TinyLlama-1.1B down projection (2048 rows, 5632 cols -> 88 blk64, 16 tokens):
    // 6 tiles/slice -> ceil(88/6) = 15 active slices (240 WGs, 0 empty trailing slice).
    let (tiny_down_slices, tiny_down_tiles, _) = plan_mode_a_swar_coop_split_k(
        2048,
        5632,
        16,
        subgroups_per_workgroup,
        r9700_compute_units,
        16,
        1,
        max_partials_bytes,
    )
    .expect("TinyLlama down projection should use 15 active Split-K slices");
    assert_eq!((tiny_down_slices, tiny_down_tiles), (15, 6));

    // Super-block G alignment: Qwen3-8B down_proj (num_blk64=192) at G=16 -> S=6, tiles=32;
    // at G=64 -> S=3, tiles=64; ragged 145x1090 (num_blk64=18) at G=8 -> S=3, tiles=8.
    let (down_g16_slices, down_g16_tiles, _) = plan_mode_a_swar_coop_split_k(
        4096,
        12288,
        16,
        subgroups_per_workgroup,
        r9700_compute_units,
        32,
        16,
        max_partials_bytes,
    )
    .expect("Qwen3-8B down_proj at G=16 should align tiles_per_slice");
    assert_eq!((down_g16_slices, down_g16_tiles), (6, 32));
    assert_eq!(down_g16_tiles % 16, 0);

    let (down_g64_slices, down_g64_tiles, _) = plan_mode_a_swar_coop_split_k(
        4096,
        12288,
        16,
        subgroups_per_workgroup,
        r9700_compute_units,
        32,
        64,
        max_partials_bytes,
    )
    .expect("Qwen3-8B down_proj at G=64 should align tiles_per_slice");
    assert_eq!((down_g64_slices, down_g64_tiles), (3, 64));
    assert_eq!(down_g64_tiles % 64, 0);

    let (ragged_g8_slices, ragged_g8_tiles, _) = plan_mode_a_swar_coop_split_k(
        145,
        1090,
        16,
        subgroups_per_workgroup,
        r9700_compute_units,
        2,
        8,
        max_partials_bytes,
    )
    .expect("Ragged 145x1090 at G=8 should align tiles_per_slice");
    assert_eq!((ragged_g8_slices, ragged_g8_tiles), (3, 8));
    assert_eq!(ragged_g8_tiles % 8, 0);

    // Large prefill already saturating >= 256 workgroups (12288 rows, 64 tokens -> 384 WGs):
    // returns None so caller routes directly to single-pass gemm_bf16_bfp16_coop.
    assert_eq!(
        plan_mode_a_swar_coop_split_k(
            12288,
            4096,
            64,
            subgroups_per_workgroup,
            r9700_compute_units,
            96,
            1,
            max_partials_bytes,
        ),
        None
    );
}

#[test]
fn test_resolve_effective_group_k_blocks_respects_header_and_override() {
    // Automatic per-tensor header G (no env var): uses header_group_k_blocks directly.
    assert_eq!(resolve_effective_group_k_blocks_with_override(16, 64, None), 16);
    assert_eq!(resolve_effective_group_k_blocks_with_override(8, 32, None), 8);
    assert_eq!(resolve_effective_group_k_blocks_with_override(1, 64, None), 1);

    // Explicit override clamps strictly <= header_group_k_blocks and stays a power-of-2 divisor.
    assert_eq!(resolve_effective_group_k_blocks_with_override(16, 64, Some(4)), 4);
    assert_eq!(resolve_effective_group_k_blocks_with_override(16, 64, Some(64)), 16);
    assert_eq!(resolve_effective_group_k_blocks_with_override(1, 64, Some(16)), 1);
    assert_eq!(resolve_effective_group_k_blocks_with_override(8, 64, Some(3)), 8);
}

#[test]
fn test_bitnest1r_regime_layout_mode_and_shader_selection() {
    for token_count in [1u32, 2, 4] {
        let mode = select_bitnest1r_act_layout_mode(token_count);
        assert_eq!(mode, ACT_LAYOUT_MODE_TRIPLE_COLPACKED_A0_A1_A2);
        assert_eq!(
            select_bitnest1r_verify_shader(mode),
            "gemm_bitnest1r_colpacked_a0a1a2_verify_coop"
        );
    }
    for token_count in [5u32, 6, 8] {
        let mode = select_bitnest1r_act_layout_mode(token_count);
        assert_eq!(mode, ACT_LAYOUT_MODE_DUAL_COLPACKED_A0_A1);
        assert_eq!(
            select_bitnest1r_verify_shader(mode),
            "gemm_bitnest1r_colpacked_a0a1_verify_coop"
        );
    }
    for token_count in [9u32, 12, 16] {
        let mode = select_bitnest1r_act_layout_mode(token_count);
        assert_eq!(mode, ACT_LAYOUT_MODE_STANDARD_A0_A1);
        assert_eq!(
            select_bitnest1r_verify_shader(mode),
            "gemm_bitnest1r_n16_verify_coop"
        );
    }
    // Qwen3-8B lm_head (M=151,936, K=4,096 -> 1,187 WGs >= 256) MUST return S=1 under BitNest-1R
    // instead of falling through to legacy gemm_bf16_bfp16_coop.
    let lm_head_max_partials = 40 * 1024 * 1024;
    let (lm_slices, lm_tiles, lm_bytes) = plan_bitnest1r_coop_split_k(
        151_936,
        4096,
        16,
        8,
        64,
        151_936u32.div_ceil(128),
        2,
        lm_head_max_partials,
    )
    .expect("Qwen3-8B BitNest-1R lm_head N=16 must plan S=1 within 40 MiB");
    assert_eq!((lm_slices, lm_tiles, lm_bytes), (1, 64, 38_895_616));
}

#[test]
fn test_moe_group_routes_above_512_experts_gpu_and_host_guards() {
    // 1. Pure sizing law: E <= 512 uses LDS (0 extra words); E > 512 adds exact +E tail words.
    for shift in [2u32, 3, 4] {
        let w_512 = required_moe_route_words(512, 64, shift);
        let w_513 = required_moe_route_words(513, 64, shift);
        assert_eq!(w_512, 3 * 64 + 2 * 64);
        assert_eq!(w_513, 3 * 64 + 2 * 64 + 513);
        assert!(max_moe_assignments_for_routes_buf(512, 256 * 1024, shift) > 0);
        assert!(max_moe_assignments_for_routes_buf(1024, 256 * 1024, shift) > 0);
        assert!(max_moe_assignments_for_routes_buf(4096, 256 * 1024, shift) > 0);
        // E = 70,000 exceeds a 256 KiB (65,536-word) routes buffer -> returns 0 (clean direct fallback).
        assert_eq!(max_moe_assignments_for_routes_buf(70_000, 256 * 1024, shift), 0);
    }

    // 2. Host guards + real-GPU execution across E = 512 (LDS boundary), 513, 1024, and 2048.
    let ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");
    let scratch = MatrixDispatchScratch::allocate(&ctx, 16, 64, 64).expect("scratch");
    let dummy_aux = ctx.alloc_and_upload_device(&[0u8; 64]).expect("dummy_aux");
    let mut guard_rec = ctx.begin_recording(true).expect("begin");
    assert!(record_moe_group_routes_bf16_with_cap_shift(
        &ctx,
        &mut guard_rec,
        &scratch,
        BufferBinding::whole(&dummy_aux),
        0,
        0,
        8,
        2,
    )
    .is_err());
    assert!(record_moe_group_routes_bf16_with_cap_shift(
        &ctx,
        &mut guard_rec,
        &scratch,
        BufferBinding::whole(&dummy_aux),
        0,
        64,
        0,
        2,
    )
    .is_err());
    assert!(record_moe_group_routes_bf16_with_cap_shift(
        &ctx,
        &mut guard_rec,
        &scratch,
        BufferBinding::whole(&dummy_aux),
        0,
        70_000,
        8,
        2,
    )
    .is_err());
    drop(guard_rec);

    let cases: &[(u32, u32, u32, u32)] = &[
        (512, 160, 2, 0),
        (512, 160, 3, 0),
        (512, 160, 4, 0),
        (513, 160, 2, 0),
        (513, 160, 3, 0),
        (513, 160, 4, 0),
        (1024, 320, 2, 14),
        (1024, 320, 3, 14),
        (1024, 320, 4, 14),
        (2048, 96, 2, 6),
    ];

    for &(num_experts, n_assign, shift, aux_word_off) in cases {
        let group_cap = 1u32 << shift;
        let mut routes: Vec<(u32, u32)> = Vec::with_capacity(n_assign as usize);
        let mut rng = 0xD00D_F00D_1234_5678u64 ^ ((num_experts as u64) << 16) ^ (shift as u64);
        for a in 0..n_assign {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let r = rng.wrapping_mul(0x2545_F491_4F6C_DD1D);
            let act_tok = a % 37;
            let eid = if a < 20 && num_experts >= 1024 {
                // Force > 16 hits on a high expert (> 512) to verify multi-group splitting.
                777
            } else if a % 31 == 0 {
                // Last valid expert boundary (tests 511, 512, 1023, 2047).
                num_experts - 1
            } else if a % 29 == 0 {
                // Exact 512 boundary for E >= 513 (previously silently dropped!).
                512.min(num_experts - 1)
            } else if a % 47 == 0 {
                // Out-of-range sentinel MUST be cleanly skipped.
                num_experts
            } else {
                (r as u32) % num_experts
            };
            routes.push((act_tok, eid));
        }
        let mut aux_words = vec![0xDEAD_BEEFu32; aux_word_off as usize];
        for &(t, e) in &routes {
            aux_words.push(t);
            aux_words.push(e);
        }
        let aux_buf = ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&aux_words))
            .expect("aux_buf");
        // Poison out_grouped to prove shader zeroes every unused descriptor slot.
        let poison = vec![0xA5u8; scratch.moe_grouped_routes_buf.byte_len];
        ctx.upload_into_device(&scratch.moe_grouped_routes_buf, 0, &poison)
            .expect("poison");

        let mut rec = ctx.begin_recording(true).expect("begin");
        let max_groups = record_moe_group_routes_bf16_with_cap_shift(
            &ctx,
            &mut rec,
            &scratch,
            BufferBinding::whole(&aux_buf),
            aux_word_off,
            num_experts,
            n_assign,
            shift,
        )
        .expect("record_moe_group_routes_bf16_with_cap_shift");
        ctx.submit_and_wait(&rec.finish().expect("finish"))
            .expect("submit");

        let read_words = (3 * max_groups + 2 * n_assign) as usize;
        let raw = ctx
            .download_from_device(&scratch.moe_grouped_routes_buf, 0, read_words * 4)
            .expect("download");
        let words: &[u32] = bytemuck::cast_slice(&raw);

        let mut expected_valid = 0usize;
        for &(_, eid) in &routes {
            if eid < num_experts {
                expected_valid += 1;
            }
        }
        let act_base = (3 * max_groups) as usize;
        let out_base = act_base + n_assign as usize;
        let mut seen = vec![false; n_assign as usize];
        let mut total_grouped = 0usize;
        let mut expected_start = 0u32;
        let mut prev_eid: Option<u32> = None;
        let mut hit_zero = false;

        for g in 0..max_groups as usize {
            let eid = words[3 * g];
            let cnt = words[3 * g + 1];
            let start = words[3 * g + 2];
            if cnt == 0 {
                hit_zero = true;
                assert_eq!((eid, start), (0, 0), "E={num_experts} shift={shift} g={g}");
                continue;
            }
            assert!(!hit_zero, "non-empty group after empty slot E={num_experts} g={g}");
            assert!(eid < num_experts && cnt <= group_cap);
            assert_eq!(start, expected_start);
            if let Some(pe) = prev_eid {
                assert!(eid >= pe, "groups not sorted by eid: {eid} < {pe}");
            }
            prev_eid = Some(eid);
            for pos in start..(start + cnt) {
                let act_tok = words[act_base + pos as usize];
                let orig_a = words[out_base + pos as usize] as usize;
                assert!(orig_a < n_assign as usize);
                assert!(!seen[orig_a], "duplicate assignment {orig_a} for E={num_experts}");
                seen[orig_a] = true;
                assert_eq!(routes[orig_a], (act_tok, eid));
            }
            expected_start += cnt;
            total_grouped += cnt as usize;
        }
        assert_eq!(
            total_grouped, expected_valid,
            "dropped routes for E={num_experts} shift={shift}: {total_grouped} != {expected_valid}"
        );
        for (a, &(_, eid)) in routes.iter().enumerate() {
            assert_eq!(
                seen[a],
                eid < num_experts,
                "assignment {a} eid={eid} E={num_experts} mismatch"
            );
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum ExactDyadic {
    Nan,
    PosInf,
    NegInf,
    Finite { sign: bool, mag: u128, exp2: i32 },
}

impl ExactDyadic {
    fn zero() -> Self {
        Self::Finite { sign: false, mag: 0, exp2: 0 }
    }

    fn from_bf16(bits: u16) -> Self {
        let sign = (bits >> 15) != 0;
        let exp = ((bits >> 7) & 0xFF) as i32;
        let frac = (bits & 0x7F) as u128;
        if exp == 0xFF {
            if frac != 0 { Self::Nan } else if sign { Self::NegInf } else { Self::PosInf }
        } else if exp == 0 {
            Self::Finite { sign, mag: frac, exp2: -133 }
        } else {
            Self::Finite { sign, mag: 128 | frac, exp2: exp - 134 }
        }
    }

    fn from_fp32(bits: u32) -> Self {
        let sign = (bits >> 31) != 0;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let frac = (bits & 0x7FFFFF) as u128;
        if exp == 0xFF {
            if frac != 0 { Self::Nan } else if sign { Self::NegInf } else { Self::PosInf }
        } else if exp == 0 {
            Self::Finite { sign, mag: frac, exp2: -149 }
        } else {
            Self::Finite { sign, mag: (1u128 << 23) | frac, exp2: exp - 150 }
        }
    }

    fn from_f8_e5m2(byte: u8) -> Self {
        let sign = (byte >> 7) != 0;
        let exp = ((byte >> 2) & 0x1F) as i32;
        let frac = (byte & 0x03) as u128;
        if exp == 31 {
            if frac != 0 { Self::Nan } else if sign { Self::NegInf } else { Self::PosInf }
        } else if exp == 0 {
            Self::Finite { sign, mag: frac, exp2: -16 }
        } else {
            Self::Finite { sign, mag: 4 | frac, exp2: exp - 17 }
        }
    }

    fn mul(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::Nan, _) | (_, Self::Nan) => Self::Nan,
            (Self::PosInf, Self::Finite { mag: 0, .. })
            | (Self::NegInf, Self::Finite { mag: 0, .. })
            | (Self::Finite { mag: 0, .. }, Self::PosInf)
            | (Self::Finite { mag: 0, .. }, Self::NegInf) => Self::Nan,
            (Self::PosInf, Self::PosInf) | (Self::NegInf, Self::NegInf) => Self::PosInf,
            (Self::PosInf, Self::NegInf) | (Self::NegInf, Self::PosInf) => Self::NegInf,
            (Self::PosInf, Self::Finite { sign, .. })
            | (Self::Finite { sign, .. }, Self::PosInf) => {
                if sign { Self::NegInf } else { Self::PosInf }
            }
            (Self::NegInf, Self::Finite { sign, .. })
            | (Self::Finite { sign, .. }, Self::NegInf) => {
                if sign { Self::PosInf } else { Self::NegInf }
            }
            (
                Self::Finite { sign: s0, mag: m0, exp2: e0 },
                Self::Finite { sign: s1, mag: m1, exp2: e1 },
            ) => {
                if m0 == 0 || m1 == 0 {
                    Self::zero()
                } else {
                    Self::Finite { sign: s0 ^ s1, mag: m0 * m1, exp2: e0 + e1 }
                }
            }
        }
    }

    fn add(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::Nan, _) | (_, Self::Nan) => Self::Nan,
            (Self::PosInf, Self::NegInf) | (Self::NegInf, Self::PosInf) => Self::Nan,
            (Self::PosInf, _) | (_, Self::PosInf) => Self::PosInf,
            (Self::NegInf, _) | (_, Self::NegInf) => Self::NegInf,
            (
                Self::Finite { sign: s0, mag: m0, exp2: e0 },
                Self::Finite { sign: s1, mag: m1, exp2: e1 },
            ) => {
                if m0 == 0 { return rhs; }
                if m1 == 0 { return self; }
                let target_e = e0.min(e1);
                let sh0 = (e0 - target_e) as u32;
                let sh1 = (e1 - target_e) as u32;
                let a0 = m0 << sh0;
                let a1 = m1 << sh1;
                if s0 == s1 {
                    Self::Finite { sign: s0, mag: a0 + a1, exp2: target_e }
                } else if a0 >= a1 {
                    Self::Finite { sign: s0, mag: a0 - a1, exp2: target_e }
                } else {
                    Self::Finite { sign: s1, mag: a1 - a0, exp2: target_e }
                }
            }
        }
    }

    fn round_shift_even(mag: u128, shift: i32) -> u128 {
        if shift <= 0 {
            return mag << ((-shift) as u32);
        }
        if shift >= 128 {
            return 0;
        }
        let s = shift as u32;
        let q = mag >> s;
        let rem = mag & ((1u128 << s) - 1);
        let half = 1u128 << (s - 1);
        let round_up = rem > half || (rem == half && (q & 1) == 1);
        q + u128::from(round_up)
    }

    fn to_ieee_rne(self, frac_bits: u32) -> u32 {
        let exp_bits = if frac_bits == 7 { 8u32 } else { 8u32 };
        let total_bits = 1 + exp_bits + frac_bits;
        let sign_shift = total_bits - 1;
        let exp_bias = 127i32;
        let inf_exp = (1u32 << exp_bits) - 1;
        match self {
            Self::Nan => (inf_exp << frac_bits) | (1u32 << (frac_bits - 1)),
            Self::PosInf => inf_exp << frac_bits,
            Self::NegInf => (1u32 << sign_shift) | (inf_exp << frac_bits),
            Self::Finite { sign, mag, exp2 } => {
                if mag == 0 {
                    return 0;
                }
                let sign_bit = u32::from(sign) << sign_shift;
                let msb = 127 - mag.leading_zeros() as i32;
                let unbiased_exp = exp2 + msb;
                let mut biased_exp = unbiased_exp + exp_bias;
                if biased_exp >= 1 {
                    if biased_exp >= inf_exp as i32 {
                        return sign_bit | (inf_exp << frac_bits);
                    }
                    let mut sig = Self::round_shift_even(mag, msb - frac_bits as i32);
                    if sig == (1u128 << (frac_bits + 1)) {
                        sig >>= 1;
                        biased_exp += 1;
                        if biased_exp >= inf_exp as i32 {
                            return sign_bit | (inf_exp << frac_bits);
                        }
                    }
                    sign_bit | ((biased_exp as u32) << frac_bits) | ((sig as u32) & ((1u32 << frac_bits) - 1))
                } else {
                    let lsb_exp = 1 - exp_bias - frac_bits as i32;
                    let sig = Self::round_shift_even(mag, lsb_exp - exp2);
                    if sig == (1u128 << frac_bits) {
                        sign_bit | (1u32 << frac_bits)
                    } else {
                        sign_bit | (sig as u32)
                    }
                }
            }
        }
    }
}

#[test]
fn test_fp8_e5m2_and_u8_passthrough_gpu_exact_bf16_and_fp32() {
    use std::sync::Arc;
    let ctx = NextGenVulkanContext::new().expect("vulkan init");
    let (m, k, n) = (19usize, 70usize, 3usize);
    let mut scratch = MatrixDispatchScratch::allocate(&ctx, n as u32, m as u32, k as u32)
        .expect("scratch alloc");

    // Activations: finite normals + explicit 0.0 at col 0 for Inf*0 and +1.0 at cols 2/3 for Inf+(-Inf).
    let act_bf16: Vec<u16> = (0..(n * k))
        .map(|i| {
            let col = i % k;
            if col == 0 {
                0x0000
            } else if col == 2 || col == 3 {
                0x3F80
            } else {
                [0x3F80u16, 0xBF00, 0x3E80, 0x3FC0, 0xC020, 0x3D40, 0x3E00][(i * 7 + col) % 7]
            }
        })
        .collect();
    let act_bytes: Vec<u8> = act_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let act_buf = ctx.alloc_and_upload_device(&act_bytes).expect("upload act");

    let bias_bf16: Vec<u16> = (0..m)
        .map(|r| [0x0000u16, 0x3D80, 0xBE00, 0x3E40, 0x3F00][r % 5])
        .collect();
    let bias_fp32: Vec<u32> = (0..m)
        .map(|r| [0x00000000u32, 0x3DCCCCCD, 0xBE4CCCCD, 0x3E99999A, 0x3F19999A][r % 5])
        .collect();
    let bias_bf16_buf = ctx
        .alloc_and_upload_device(&bias_bf16.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        .expect("upload bias bf16");
    let bias_fp32_buf = ctx
        .alloc_and_upload_device(&bias_fp32.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        .expect("upload bias fp32");

    // --- Case 1: F8_E5M2 (normals, subnormals, +/-0, +Inf, -Inf, Inf*0, Inf+(-Inf), NaN) ---
    let mut e5m2_w: Vec<u8> = (0..(m * k))
        .map(|i| {
            const VALS: [u8; 14] = [
                0x00, 0x80, 0x01, 0x03, 0x81, 0x83, 0x3C, 0xBC, 0x38, 0xB8, 0x40, 0xC0, 0x3E, 0xBE,
            ];
            VALS[(i * 11 + i / k) % VALS.len()]
        })
        .collect();
    e5m2_w[1 * k + 2] = 0x7C; // row 1: +Inf * act[2] (0x3E80 or >0) -> check actual sign below
    e5m2_w[2 * k + 2] = 0xFC; // row 2: -Inf * act[2]
    e5m2_w[3 * k + 0] = 0x7C; // row 3: +Inf * 0.0 -> NaN
    e5m2_w[4 * k + 2] = 0x7C; // row 4: +Inf + (-Inf) -> NaN (with col 3 opposite sign)
    e5m2_w[4 * k + 3] = 0xFC;
    e5m2_w[5 * k + 4] = 0x7D; // row 5: NaN
    let e5m2_scale_bf16: u16 = 0x3EC0; // 0.375 (non-power-of-two)
    let e5m2_w_buf = Arc::new(ctx.alloc_and_upload_device(&e5m2_w).expect("upload e5m2"));
    let e5m2_sc_buf = Arc::new(
        ctx.alloc_and_upload_device(&e5m2_scale_bf16.to_le_bytes().repeat(2))
            .expect("upload e5m2 scale"),
    );
    let e5m2_weight = LoadedNextGenWeight {
        logical_name: "test.e5m2.weight".into(),
        format_id: FormatId::Passthrough,
        orig_dtype: "F8_E5M2".into(),
        orig_shape: vec![m, k],
        buf1_header: None,
        buf2_header: None,
        weight_buf1: e5m2_w_buf,
        weight_buf2: None,
        column_shift_buf: Some(e5m2_sc_buf),
        paired_perm_group: None,
    };

    // --- Case 2: U8 (full unsigned 0..=255 including 128..=255 + per-row BF16 weight_scale) ---
    let u8_w: Vec<u8> = (0..(m * k)).map(|i| ((i * 37 + (i / k) * 53 + 129) & 0xFF) as u8).collect();
    let u8_scales: Vec<u16> = (0..m)
        .map(|r| [0x3F40u16, 0x3EC0, 0x3FA0, 0x3E80][r % 4])
        .collect();
    let u8_w_buf = Arc::new(ctx.alloc_and_upload_device(&u8_w).expect("upload u8"));
    let u8_sc_buf = Arc::new(
        ctx.alloc_and_upload_device(&u8_scales.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
            .expect("upload u8 scales"),
    );
    let u8_weight = LoadedNextGenWeight {
        logical_name: "test.u8.weight".into(),
        format_id: FormatId::Passthrough,
        orig_dtype: "U8".into(),
        orig_shape: vec![m, k],
        buf1_header: None,
        buf2_header: None,
        weight_buf1: u8_w_buf,
        weight_buf2: None,
        column_shift_buf: Some(u8_sc_buf),
        paired_perm_group: None,
    };

    for (label, weight, is_u8) in [
        ("F8_E5M2", &e5m2_weight, false),
        ("U8", &u8_weight, true),
    ] {
        for out_dt in [NextGenDtype::Bf16, NextGenDtype::Fp32] {
            let out_stride_bytes = if out_dt == NextGenDtype::Fp32 { m * 4 } else { m.div_ceil(2) * 4 };
            let out_buf = ctx.allocator.alloc_device_buffer(n * out_stride_bytes).expect("out alloc");
            let bias_bind = if out_dt == NextGenDtype::Fp32 {
                BufferBinding::whole(&bias_fp32_buf)
            } else {
                BufferBinding::whole(&bias_bf16_buf)
            };
            let mut rec = ctx.begin_recording(true).expect("begin rec");
            record_linear_bf16(
                &ctx,
                &mut rec,
                &mut scratch,
                weight,
                BufferBinding::whole(&act_buf),
                Some(bias_bind),
                BufferBinding::whole(&out_buf),
                n as u32,
                false,
                out_dt,
            )
            .unwrap_or_else(|e| panic!("{label} {out_dt:?} dispatch failed: {e}"));
            let graph = rec.finish().expect("finish");
            ctx.submit_and_wait(&graph).expect("submit");
            let raw = ctx.download_from_device(&out_buf, 0, n * out_stride_bytes).expect("download");

            let mut row_infs = 0usize;
            let mut row_nans = 0usize;
            for tok in 0..n {
                for row in 0..m {
                    let mut acc = ExactDyadic::zero();
                    for col in 0..k {
                        let w_val = if is_u8 {
                            ExactDyadic::Finite { sign: false, mag: u8_w[row * k + col] as u128, exp2: 0 }
                        } else {
                            ExactDyadic::from_f8_e5m2(e5m2_w[row * k + col])
                        };
                        let x_val = ExactDyadic::from_bf16(act_bf16[tok * k + col]);
                        acc = acc.add(w_val.mul(x_val));
                    }
                    let sc_bits = if is_u8 { u8_scales[row] } else { e5m2_scale_bf16 };
                    acc = acc.mul(ExactDyadic::from_bf16(sc_bits));
                    let b_val = if out_dt == NextGenDtype::Fp32 {
                        ExactDyadic::from_fp32(bias_fp32[row])
                    } else {
                        ExactDyadic::from_bf16(bias_bf16[row])
                    };
                    acc = acc.add(b_val);

                    if out_dt == NextGenDtype::Fp32 {
                        let exp_bits = acc.to_ieee_rne(23);
                        let off = tok * out_stride_bytes + row * 4;
                        let got_bits = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                        let exp_nan = (exp_bits & 0x7F800000) == 0x7F800000 && (exp_bits & 0x007FFFFF) != 0;
                        let got_nan = (got_bits & 0x7F800000) == 0x7F800000 && (got_bits & 0x007FFFFF) != 0;
                        if exp_nan {
                            assert!(got_nan, "{label} FP32 tok={tok} row={row}: exp NaN got 0x{got_bits:08X}");
                            row_nans += 1;
                        } else {
                            if (exp_bits & 0x7FFFFFFF) == 0x7F800000 { row_infs += 1; }
                            assert_eq!(got_bits, exp_bits, "{label} FP32 tok={tok} row={row}: got 0x{got_bits:08X} exp 0x{exp_bits:08X}");
                        }
                    } else {
                        let exp_bits = acc.to_ieee_rne(7) as u16;
                        let off = tok * out_stride_bytes + row * 2;
                        let got_bits = u16::from_le_bytes([raw[off], raw[off + 1]]);
                        let exp_nan = (exp_bits & 0x7F80) == 0x7F80 && (exp_bits & 0x007F) != 0;
                        let got_nan = (got_bits & 0x7F80) == 0x7F80 && (got_bits & 0x007F) != 0;
                        if exp_nan {
                            assert!(got_nan, "{label} BF16 tok={tok} row={row}: exp NaN got 0x{got_bits:04X}");
                            row_nans += 1;
                        } else {
                            if (exp_bits & 0x7FFF) == 0x7F80 { row_infs += 1; }
                            assert_eq!(got_bits, exp_bits, "{label} BF16 tok={tok} row={row}: got 0x{got_bits:04X} exp 0x{exp_bits:04X}");
                        }
                    }
                }
            }
            if !is_u8 {
                assert!(row_infs > 0 && row_nans > 0, "F8_E5M2 test must exercise both Inf and NaN rows");
            }
        }
    }
}

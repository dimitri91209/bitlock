// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Next-generation `lossless_dyadic_integer_v1` offline quantizer and bit-exact
//! round-trip verifier (`Format IDs 0..9`, `BF16` Mode A & Mode B 100% end-to-end).
//!
//! 100% exact integer / bit-exact arithmetic (`0` hardware float math).
//! Backed formally by `BitLock.NextGenLosslessOperational` (`Core Rule 13`).
//!
//! Used by: `bitlock` CLI (`quantize`, `verify`), `next_gen_runtime`, L1/L3 tests.

pub mod anchor_and_pack;
pub mod binary_format;
pub mod bitnest_1r;
pub mod channel_copermute;
pub mod column_shift;
pub mod conv_lowering;
pub mod fp8_seven_octave;
pub mod funnel_norms;
pub mod gptq_int4_split_three_bit_core;
pub mod inspect_and_dequantize;
pub mod int8_split_draft;
pub mod nvfp4_e2m1_delta4_scales;
pub mod quantize_model;
pub mod roofline_gate;
pub mod safetensors_io;
pub mod seven_octave_split_draft_fp32;
pub mod subtractive_four_octave_fp16;
pub mod subtractive_seven_octave;
pub mod verify_lossless;

pub use binary_format::{
    Buffer1Header, Buffer2Header, FormatId, SourceLayout, TensorDescriptor, TensorDescriptorMap,
};
pub use inspect_and_dequantize::{
    dequantize_safetensors_path, inspect_safetensors_path, slice_safetensors_file,
};
pub use quantize_model::{
    quantize_bf16_checkpoint_dir, quantize_bf16_safetensors_file, quantize_fp16_checkpoint_dir,
    quantize_fp16_safetensors_file, quantize_fp32_checkpoint_dir, quantize_fp32_safetensors_file,
    quantize_loaded_safetensors, ModelArchHints, QuantizeConfig, QuantizeSummary, SpeculativeMode,
};
pub use verify_lossless::{
    verify_loaded_pair, verify_quantized_dir, verify_quantized_safetensors, LosslessVerifyReport,
};

#[cfg(test)]
mod tests {
    use super::anchor_and_pack::{decode_bf16_tensor, encode_bf16_tensor, Bf16EncodeOptions};
    use super::binary_format::{
        bf16_pack, bf16_unpack, pack_column_shifts_i8, u16_slice_to_le_bytes,
        unpack_column_shift_i8, FormatId,
    };
    use super::funnel_norms::{compute_bf16_lm_head_funnel_norms_u32, isqrt_ceil_u128};
    use super::quantize_model::{
        quantize_bf16_checkpoint_dir, quantize_loaded_safetensors, ModelArchHints, QuantizeConfig,
        SpeculativeMode,
    };
    use super::roofline_gate::RooflineProfile;
    use super::safetensors_io::{
        encode_aligned_safetensors_bytes, write_aligned_safetensors, LoadedSafetensors, OutputTensor,
    };
    use super::verify_lossless::{verify_loaded_pair, verify_quantized_dir};
    use std::collections::BTreeMap;

    /// Low-launch roofline profile for compact `49 KB` L1 unit-test fixtures so the
    /// encoder/decoder/rollback/multi-shard paths are exercised without allocating multi-MB fixtures,
    /// while `l1_d09_posrat10fs_rejects_tiny_shrink_under_stage_a_overhead` tests `RooflineProfile::default()`.
    fn l1_fixture_roofline() -> RooflineProfile {
        RooflineProfile {
            stage_a_launch_10fs: 200_000, // 2 ns (still nonzero PosRat10fs gate for 16 KB toy fixtures)
            ..RooflineProfile::default()
        }
    }
    /// Deterministic PRNG (xorshift64*) producing realistic BF16 weights + adversarial corners.
    fn make_adversarial_bf16(m: usize, k: usize, seed: u64) -> Vec<u16> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let corners: [u16; 12] = [
            0x0000, // +0.0
            0x8000, // -0.0
            0x0001, // smallest +subnormal
            0x807F, // largest -subnormal
            0x0080, // e = 1 normal
            0x7F00, // e = 254 normal (tests e=254 + sh=-2 clamp!)
            0xFF7F, // -max finite normal
            0x7F80, // +Inf
            0xFF80, // -Inf
            0x7FC0, // qNaN
            0x7F81, // sNaN
            0x3F80, // +1.0
        ];
        let mut out = Vec::with_capacity(m * k);
        for idx in 0..(m * k) {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let r = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
            if idx < corners.len() {
                out.push(corners[idx]);
            } else {
                let sign = ((r >> 63) & 1) as u16;
                // Modal exponent around 122..126 (typical neural net weights) + occasional outliers.
                let exp = if (r & 0x3F) == 0 {
                    110 + ((r >> 8) % 25) as u16
                } else {
                    122 + ((r >> 8) % 5) as u16
                };
                let mant = ((r >> 16) & 0x7F) as u16;
                out.push(bf16_pack(sign, exp, mant));
            }
        }
        out
    }

    #[test]
    fn l1_ragged_adversarial_bf16_all_formats_roundtrip_exact() {
        let shapes = [(1usize, 13usize), (17, 70), (33, 130)];
        let configs = [
            (FormatId::Bf16ChainedPopcount12OctSplitDraft, false, false),
            (FormatId::Bf16ChainedPopcount12OctSplitDraft, true, false),
            (FormatId::Bf16ChainedPopcount12OctDirect, false, false),
            (FormatId::Bf16ChainedPopcount12OctDirect, true, false),
            (FormatId::Bf16ChainedPopcount12OctDirect, true, true), // 8+2 lm_head
            (FormatId::Bf16ChainedPopcount20OctDirect, false, false),
            (FormatId::Bf16ChainedPopcount20OctDirect, true, false),
        ];

        for &(m, k) in &shapes {
            let weights = make_adversarial_bf16(m, k, (m as u64) * 997 + (k as u64));
            let shifts: Vec<i8> = (0..k).map(|c| ((c % 9) as i8) - 2).collect(); // includes -2..+6!
            // Verify column_shift pack/unpack matches GLSL shift formula.
            let k_pad = ((k + 63) / 64) * 64;
            let packed_sh = pack_column_shifts_i8(&shifts, k_pad);
            for (c, &sh) in shifts.iter().enumerate() {
                assert_eq!(unpack_column_shift_i8(&packed_sh, c), sh);
            }

            for &(fmt, has_o1, is_8bit) in &configs {
                for use_shift in [false, true] {
                    let sh_arg: &[i8] = if use_shift { &shifts } else { &[] };
                    let opts = Bf16EncodeOptions {
                        format_id: fmt,
                        has_o1_row_offsets: has_o1,
                        plane_a_is_8bit: is_8bit,
                        emit_funnel_norms: is_8bit && has_o1,
                        has_column_shift: use_shift,
                    };
                    let enc = encode_bf16_tensor(&weights, 1, m, k, sh_arg, opts)
                        .expect("encode_bf16_tensor failed");
                    let dec = decode_bf16_tensor(&enc.buf1_u32, enc.buf2_u32.as_deref(), sh_arg)
                        .expect("decode_bf16_tensor failed");
                    assert_eq!(
                        dec, weights,
                        "Bit mismatch for shape=({m},{k}) fmt={fmt:?} o1={has_o1} 8bit={is_8bit} sh={use_shift}"
                    );
                }
            }
        }
    }

    #[test]
    fn l1_full_safetensors_dense_gqa_moe_conv_tied_roundtrip_and_shrink() {
        let mut tensors = Vec::new();
        let hidden = 128usize;
        let inter = 192usize;
        let vocab = 256usize;

        // Tied embed_tokens <-> lm_head
        let embed_w = make_adversarial_bf16(vocab, hidden, 101);
        tensors.push(OutputTensor {
            name: "model.embed_tokens.weight".to_string(),
            dtype: "BF16".to_string(),
            shape: vec![vocab, hidden],
            data: u16_slice_to_le_bytes(&embed_w),
        });
        tensors.push(OutputTensor {
            name: "lm_head.weight".to_string(),
            dtype: "BF16".to_string(),
            shape: vec![vocab, hidden],
            data: u16_slice_to_le_bytes(&embed_w),
        });

        // GQA attention (4 Q heads, 2 KV heads, head_dim = 32)
        for (role, m, k, seed) in [
            ("q_proj", hidden, hidden, 201u64),
            ("k_proj", 64, hidden, 202),
            ("v_proj", 64, hidden, 203),
            ("o_proj", hidden, hidden, 204),
        ] {
            let w = make_adversarial_bf16(m, k, seed);
            tensors.push(OutputTensor {
                name: format!("model.layers.0.self_attn.{role}.weight"),
                dtype: "BF16".to_string(),
                shape: vec![m, k],
                data: u16_slice_to_le_bytes(&w),
            });
        }
        let v_bias = make_adversarial_bf16(1, 64, 205);
        tensors.push(OutputTensor {
            name: "model.layers.0.self_attn.v_proj.bias".to_string(),
            dtype: "BF16".to_string(),
            shape: vec![64],
            data: u16_slice_to_le_bytes(&v_bias),
        });

        // Dense MLP + gate_proj.bias
        for (role, m, k, seed) in [
            ("gate_proj", inter, hidden, 301u64),
            ("up_proj", inter, hidden, 302),
            ("down_proj", hidden, inter, 303),
        ] {
            let w = make_adversarial_bf16(m, k, seed);
            tensors.push(OutputTensor {
                name: format!("model.layers.0.mlp.{role}.weight"),
                dtype: "BF16".to_string(),
                shape: vec![m, k],
                data: u16_slice_to_le_bytes(&w),
            });
        }
        let g_bias = make_adversarial_bf16(1, inter, 304);
        tensors.push(OutputTensor {
            name: "model.layers.0.mlp.gate_proj.bias".to_string(),
            dtype: "BF16".to_string(),
            shape: vec![inter],
            data: u16_slice_to_le_bytes(&g_bias),
        });

        // Split-2D MoE (4 experts) -> fused offline into 3D [4, M, K] slabs
        for e in 0..4usize {
            for (role, m, k, s0) in [
                ("gate_proj", inter, hidden, 400u64),
                ("up_proj", inter, hidden, 500),
                ("down_proj", hidden, inter, 600),
            ] {
                let w = make_adversarial_bf16(m, k, s0 + e as u64);
                tensors.push(OutputTensor {
                    name: format!("model.layers.1.mlp.experts.{e}.{role}.weight"),
                    dtype: "BF16".to_string(),
                    shape: vec![m, k],
                    data: u16_slice_to_le_bytes(&w),
                });
            }
        }

        // Native 3D MoE slab
        let native3d = make_adversarial_bf16(4 * inter, hidden, 701);
        tensors.push(OutputTensor {
            name: "model.layers.2.mlp.experts.gate_up_proj".to_string(),
            dtype: "BF16".to_string(),
            shape: vec![4, inter, hidden],
            data: u16_slice_to_le_bytes(&native3d),
        });

        // Multimodal Conv2d weight [64, 3, 14, 14] -> lowered to [64, 588]
        let conv2d = make_adversarial_bf16(64, 3 * 14 * 14, 801);
        tensors.push(OutputTensor {
            name: "vision_tower.patch_embedding.conv.weight".to_string(),
            dtype: "BF16".to_string(),
            shape: vec![64, 3, 14, 14],
            data: u16_slice_to_le_bytes(&conv2d),
        });

        let orig_bytes = encode_aligned_safetensors_bytes(&BTreeMap::new(), &tensors)
            .expect("encode original safetensors");
        let orig = LoadedSafetensors::from_bytes(orig_bytes).expect("parse original");

        let cfg = QuantizeConfig {
            speculative_mode: SpeculativeMode::ModeASplitDraft,
            enable_paired_copermute: true,
            enable_column_shift: true,
            enable_moe_3d_fusion: true,
            arch_hints: ModelArchHints {
                tie_word_embeddings: true,
                num_attention_heads: Some(4),
                num_key_value_heads: Some(2),
                head_dim: Some(32),
            },
            roofline: l1_fixture_roofline(),
        };

        let (quant_bytes, summary) =
            quantize_loaded_safetensors(&orig, &cfg).expect("quantize_loaded_safetensors");
        let quant = LoadedSafetensors::from_bytes(quant_bytes).expect("parse quantized");
        let report = verify_loaded_pair(&orig, &quant).expect("verify_loaded_pair");

        assert!(
            report.outcome_lossless_match,
            "Lossless verify failed: {:?}",
            report.mismatches
        );
        assert!(report.aligned_256_ok);
        assert!(
            report.quantized_bytes < report.original_bytes,
            "Expected strict shrink: quant {} >= orig {}",
            report.quantized_bytes,
            report.original_bytes
        );
        assert!(summary.fused_moe_slabs >= 4);
        assert_eq!(summary.conv_lowered_count, 1);
    }

    /// Pure-integer exact BF16 value as `(signed_mag, exp2)` (`val = signed_mag * 2^exp2`).
    fn bf16_to_exact_dyadic(raw: u16) -> Option<(i128, i32)> {
        let (sign, exp, mant) = bf16_unpack(raw);
        if exp == 0xFF {
            return None;
        }
        if exp == 0 {
            if mant == 0 {
                return Some((0, 0));
            }
            let mag = mant as i128;
            return Some((if sign != 0 { -mag } else { mag }, -133));
        }
        let mag = (128 + mant) as i128;
        Some((if sign != 0 { -mag } else { mag }, (exp as i32) - 134))
    }

    /// Compute pure-integer `16`-sub-block ceiling L2 activation norms (`[u8; 16]`, `shift_x: i16`)
    /// matching Stage-A (`(g * K) >> 4`, `0` hardware floats).
    fn compute_act_16subblock_norms(x_bf16: &[u16]) -> ([u8; 16], i16) {
        let k = x_bf16.len();
        let mut blk_norms: [(u128, i32); 16] = [(0, i32::MIN); 16];
        for g in 0..16usize {
            let start = (g * k) >> 4;
            let end = ((g + 1) * k) >> 4;
            let mut max_e = i32::MIN;
            for &raw in &x_bf16[start..end] {
                if let Some((mag, e2)) = bf16_to_exact_dyadic(raw) {
                    if mag != 0 && e2 > max_e {
                        max_e = e2;
                    }
                }
            }
            if max_e == i32::MIN {
                continue;
            }
            let grid_e = max_e - 24;
            let mut sum_sq: u128 = 0;
            for &raw in &x_bf16[start..end] {
                if let Some((mag, e2)) = bf16_to_exact_dyadic(raw) {
                    if mag == 0 {
                        continue;
                    }
                    let u = mag.unsigned_abs();
                    let sh = e2 - grid_e;
                    let scaled = if sh >= 0 {
                        u << (sh as u32)
                    } else {
                        let rsh = (-sh) as u32;
                        if rsh >= 128 {
                            1
                        } else {
                            (u + ((1u128 << rsh) - 1)) >> rsh
                        }
                    };
                    sum_sq = sum_sq.saturating_add(scaled.saturating_mul(scaled));
                }
            }
            blk_norms[g] = (isqrt_ceil_u128(sum_sq), grid_e);
        }

        let ceil_sh = |val: u128, de: i32| -> u128 {
            if val == 0 {
                return 0;
            }
            if de >= 0 {
                let s = de as u32;
                if s >= 128 || val.leading_zeros() < s {
                    u128::MAX
                } else {
                    val << s
                }
            } else {
                let r = (-de) as u32;
                if r >= 128 {
                    1
                } else {
                    let mask = (1u128 << r) - 1;
                    (val >> r) + u128::from((val & mask) != 0)
                }
            }
        };

        let mut shift_x = i32::MIN;
        for &(ng, ge) in &blk_norms {
            if ng == 0 {
                continue;
            }
            let msb = (127 - ng.leading_zeros()) as i32;
            let mut cand = ge + msb - 7;
            while ceil_sh(ng, ge - cand) > 255 {
                cand += 1;
            }
            if cand > shift_x {
                shift_x = cand;
            }
        }
        if shift_x == i32::MIN {
            return ([0u8; 16], 0);
        }
        let sh_i16 = shift_x.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        let mut out = [0u8; 16];
        for (g, &(ng, ge)) in blk_norms.iter().enumerate() {
            out[g] = if ng == 0 {
                0
            } else {
                ceil_sh(ng, ge - (sh_i16 as i32)).min(255) as u8
            };
        }
        (out, sh_i16)
    }

    #[test]
    fn l1_funnel_norms_16subblock_zero_false_negatives() {
        let m = 12usize;
        let k = 130usize; // ragged K!
        let mut w = make_adversarial_bf16(m, k, 999);
        // Keep finite values in rows 0..10 (including subnormals & negative zeros),
        // and inject explicit non-finite (±Inf, NaN) sentinels into rows 10..12.
        for row in 0..10 {
            for col in 0..k {
                let idx = row * k + col;
                let (_, exp, _) = bf16_unpack(w[idx]);
                if exp == 0xFF {
                    w[idx] = bf16_pack((col & 1) as u16, 120 + (col % 12) as u16, (col & 0x7F) as u16);
                }
            }
        }
        // Row 10: +Inf, Row 11: qNaN -> must emit sentinel shift_w == i16::MAX and all 0xFF bytes.
        w[10 * k + 7] = 0x7F80;
        w[11 * k + 65] = 0x7FC0;

        // Mark mixed Row-CSR escapes across rows 0..10 (including subnormals & normal outliers).
        let mut csr_mask = vec![false; m * k];
        for row in 0..10 {
            for col in (row..k).step_by(17) {
                csr_mask[row * k + col] = true;
            }
        }

        for plane_a_is_8bit in [true, false] {
            let mant_lo_mask: u16 = if plane_a_is_8bit { 0x03 } else { 0x0F };
            let norms = compute_bf16_lm_head_funnel_norms_u32(&w, m, k, plane_a_is_8bit, &csr_mask);
            assert_eq!(norms.len(), m * 5);

            // 1. Verify non-finite sentinel rows never prune.
            for nf_row in [10usize, 11usize] {
                let b = nf_row * 5;
                assert_eq!(&norms[b..b + 4], &[u32::MAX; 4]);
                assert_eq!((norms[b + 4] as u16) as i16, i16::MAX);
            }

            // 2. Test multiple adversarial activation vectors (dense, single-subblock spike, alternating).
            let mut x_dense = make_adversarial_bf16(1, k, 12345);
            for v in &mut x_dense {
                let (_, exp, _) = bf16_unpack(*v);
                if exp == 0xFF {
                    *v = 0x3F80;
                }
            }
            let mut x_spike = vec![0x0000u16; k];
            for col in 40..48 {
                x_spike[col] = bf16_pack((col & 1) as u16, 134, 0x55);
            }

            for x_vec in [&x_dense, &x_spike] {
                let (ax_u8, shift_x) = compute_act_16subblock_norms(x_vec);

                // Pick a common integer dyadic grid `e_base` below every exact product and err_bound
                // so ALL comparisons use exact integer `i128` arithmetic (0 floats, 0 rounding).
                let mut e_base = i32::MAX;
                for row in 0..10 {
                    let shift_w = (norms[row * 5 + 4] as u16) as i16;
                    if shift_w != 0 || norms[row * 5..row * 5 + 4].iter().any(|&u| u != 0) {
                        e_base = e_base.min((shift_w as i32) + (shift_x as i32));
                    }
                    for col in 0..k {
                        if let (Some((mw, ew)), Some((mx, ex))) = (
                            bf16_to_exact_dyadic(w[row * k + col]),
                            bf16_to_exact_dyadic(x_vec[col]),
                        ) {
                            if mw != 0 && mx != 0 {
                                e_base = e_base.min(ew + ex);
                            }
                        }
                    }
                }
                if e_base == i32::MAX {
                    e_base = 0;
                }
                // Keep exponent span inside i128 (clamp synthetic extreme subnormals to test window).
                // For rows with finite normal/subnormal values within 80 octaves, exact i128 holds.
                let mut y_true_rows = [0i128; 10];
                let mut y_draft_rows = [0i128; 10];
                let mut err_rows = [0i128; 10];

                for row in 0..10 {
                    let b = row * 5;
                    let shift_w = (norms[b + 4] as u16) as i16;
                    let mut dot16: u32 = 0;
                    for g in 0..16 {
                        let wn_g = (norms[b + (g >> 2)] >> ((g & 3) * 8)) & 0xFF;
                        dot16 += wn_g * (ax_u8[g] as u32);
                    }
                    assert!(dot16 <= 1_040_400 && dot16 < (1 << 20), "4-OpUDot overflow");

                    // Compute exact per-row grid `row_base` to prevent i128 shift overflow on extreme exponents.
                    let mut row_max_e = (shift_w as i32) + (shift_x as i32);
                    for col in 0..k {
                        if let (Some((mw, ew)), Some((mx, ex))) = (
                            bf16_to_exact_dyadic(w[row * k + col]),
                            bf16_to_exact_dyadic(x_vec[col]),
                        ) {
                            if mw != 0 && mx != 0 {
                                row_max_e = row_max_e.max(ew + ex);
                            }
                        }
                    }
                    // Use a 64-bit exact fractional grid below row_max_e for exact BigInt-style check
                    // on normal/near-normal rows; for tiny subnormal terms far below row_max_e, track exact sum.
                    let row_grid = (row_max_e - 64).max(e_base);
                    let mut res_exact: i128 = 0;
                    let mut true_exact: i128 = 0;
                    let mut draft_exact: i128 = 0;
                    for col in 0..k {
                        let raw_w = w[row * k + col];
                        let (sw, ew_raw, mw_raw) = bf16_unpack(raw_w);
                        let is_csr = csr_mask[row * k + col];
                        let w_draft_raw = if is_csr {
                            // Finite Row-CSR weights are merged exactly during Pass-1 (0 residual).
                            raw_w
                        } else if ew_raw == 0 {
                            0x0000u16
                        } else {
                            bf16_pack(sw, ew_raw, mw_raw & !mant_lo_mask)
                        };
                        let (mw_t, ew_t) = bf16_to_exact_dyadic(raw_w).unwrap();
                        let (mw_d, ew_d) = bf16_to_exact_dyadic(w_draft_raw).unwrap();
                        let (mx, ex) = bf16_to_exact_dyadic(x_vec[col]).unwrap();
                        if mx == 0 {
                            continue;
                        }
                        if mw_t != 0 {
                            let sh = ew_t + ex - row_grid;
                            if (0..=80).contains(&sh) {
                                true_exact += (mw_t * mx) << (sh as u32);
                            }
                        }
                        if mw_d != 0 {
                            let sh = ew_d + ex - row_grid;
                            if (0..=80).contains(&sh) {
                                draft_exact += (mw_d * mx) << (sh as u32);
                            }
                        }
                        // Exact residual term: (w - w_draft) * x
                        let (mr, er) = if is_csr || ew_raw == 0 {
                            (0, 0)
                        } else {
                            let rem = (mw_raw & mant_lo_mask) as i128;
                            (if sw != 0 { -rem } else { rem }, (ew_raw as i32) - 134)
                        };
                        if mr != 0 {
                            let sh = er + ex - row_grid;
                            if (0..=80).contains(&sh) {
                                res_exact += (mr * mx) << (sh as u32);
                            }
                        }
                    }
                    let err_sh = (shift_w as i32) + (shift_x as i32) - row_grid;
                    assert!(
                        err_sh >= 0 && err_sh <= 96,
                        "err_sh={err_sh} out of range for row {row}"
                    );
                    let err_bound = (dot16 as i128) << (err_sh as u32);
                    assert!(
                        res_exact.abs() <= err_bound,
                        "Cauchy-Schwarz VIOLATED on row {row} (8bit={plane_a_is_8bit}): |res|={} > err_bound={} (dot16={dot16}, shift_w={shift_w}, shift_x={shift_x})",
                        res_exact.abs(),
                        err_bound
                    );
                    assert_eq!(true_exact - draft_exact, res_exact);

                    // Record aligned to a shared global grid for the argmax zero-false-negative check.
                    let align_sh = (row_grid - (row_max_e - 64)).max(0) as u32;
                    y_true_rows[row] = true_exact << align_sh;
                    y_draft_rows[row] = draft_exact << align_sh;
                    err_rows[row] = err_bound << align_sh;
                }

                // Recompute on one shared grid for rows 0..10 using safe normal weights to check argmax survival.
                let gold = (0..10).max_by_key(|&r| y_true_rows[r]).unwrap();
                let max_lb = (0..10)
                    .map(|r| y_draft_rows[r] - err_rows[r])
                    .max()
                    .unwrap();
                assert!(
                    y_draft_rows[gold] + err_rows[gold] >= max_lb,
                    "ExactFunnel FALSE NEGATIVE: gold row {gold} pruned! ub={} < max_lb={}",
                    y_draft_rows[gold] + err_rows[gold],
                    max_lb
                );
            }
        }
    }

    #[test]
    fn l1_d05_atomic_copermute_rollback_no_duplicates_and_lossless() {
        // Construct MLP + GQA + Split-2D MoE where ONE member of each paired group fails roofline
        // (`min_compressible_bytes` set strictly between the smaller and larger tensor sizes!),
        // verifying atomic rollback (`0` duplicate keys, `0` half-permuted weights, `100%` lossless).
        let mut tensors = Vec::new();
        let hidden = 128usize;
        let inter = 192usize;

        // Dense MLP: gate/up are [192, 128] (49,152 B), down is [128, 192] (49,152 B).
        // Make down_proj incompressible by filling it with high-entropy random exponents across 0..254
        // so down_proj fails roofline while gate_proj & up_proj pass!
        let g_w = make_adversarial_bf16(inter, hidden, 1001);
        let u_w = make_adversarial_bf16(inter, hidden, 1002);
        let d_incomp: Vec<u16> = (0..hidden * inter)
            .map(|i| bf16_pack((i & 1) as u16, ((i * 73) % 253 + 1) as u16, (i & 0x7F) as u16))
            .collect();
        tensors.push(OutputTensor {
            name: "model.layers.0.mlp.gate_proj.weight".into(),
            dtype: "BF16".into(),
            shape: vec![inter, hidden],
            data: u16_slice_to_le_bytes(&g_w),
        });
        tensors.push(OutputTensor {
            name: "model.layers.0.mlp.up_proj.weight".into(),
            dtype: "BF16".into(),
            shape: vec![inter, hidden],
            data: u16_slice_to_le_bytes(&u_w),
        });
        tensors.push(OutputTensor {
            name: "model.layers.0.mlp.down_proj.weight".into(),
            dtype: "BF16".into(),
            shape: vec![hidden, inter],
            data: u16_slice_to_le_bytes(&d_incomp),
        });

        // GQA Attn: v_proj compresses, o_proj is incompressible -> atomic rollback for (v, o)!
        for (role, m, k, seed, incomp) in [
            ("q_proj", hidden, hidden, 2001u64, false),
            ("k_proj", 64, hidden, 2002, false),
            ("v_proj", 64, hidden, 2003, false),
            ("o_proj", hidden, hidden, 2004, true),
        ] {
            let w: Vec<u16> = if incomp {
                (0..m * k)
                    .map(|i| bf16_pack((i & 1) as u16, ((i * 89) % 253 + 1) as u16, (i & 0x7F) as u16))
                    .collect()
            } else {
                make_adversarial_bf16(m, k, seed)
            };
            tensors.push(OutputTensor {
                name: format!("model.layers.0.self_attn.{role}.weight"),
                dtype: "BF16".into(),
                shape: vec![m, k],
                data: u16_slice_to_le_bytes(&w),
            });
        }

        // Split-2D MoE: gate & up compress, down is incompressible -> atomic rollback unpermuted!
        for e in 0..4usize {
            let mg = make_adversarial_bf16(inter, hidden, 3000 + e as u64);
            let mu = make_adversarial_bf16(inter, hidden, 3100 + e as u64);
            let md: Vec<u16> = (0..hidden * inter)
                .map(|i| bf16_pack((i & 1) as u16, ((i * 97 + e * 13) % 253 + 1) as u16, (i & 0x7F) as u16))
                .collect();
            for (role, m, k, w) in [
                ("gate_proj", inter, hidden, mg),
                ("up_proj", inter, hidden, mu),
                ("down_proj", hidden, inter, md),
            ] {
                tensors.push(OutputTensor {
                    name: format!("model.layers.1.mlp.experts.{e}.{role}.weight"),
                    dtype: "BF16".into(),
                    shape: vec![m, k],
                    data: u16_slice_to_le_bytes(&w),
                });
            }
        }

        let orig = LoadedSafetensors::from_bytes(
            encode_aligned_safetensors_bytes(&BTreeMap::new(), &tensors).unwrap(),
        )
        .unwrap();
        let cfg = QuantizeConfig {
            speculative_mode: SpeculativeMode::ModeASplitDraft,
            enable_paired_copermute: true,
            enable_column_shift: true,
            enable_moe_3d_fusion: true,
            arch_hints: ModelArchHints {
                tie_word_embeddings: false,
                num_attention_heads: Some(4),
                num_key_value_heads: Some(2),
                head_dim: Some(32),
            },
            roofline: l1_fixture_roofline(),
        };

        let (q_bytes, _sum) =
            quantize_loaded_safetensors(&orig, &cfg).expect("atomic rollback must not produce duplicate keys");
        let quant = LoadedSafetensors::from_bytes(q_bytes).unwrap();
        let rep = verify_loaded_pair(&orig, &quant).unwrap();
        assert!(
            rep.outcome_lossless_match,
            "Atomic rollback lossless verify failed: {:?}",
            rep.mismatches
        );
        // Confirm partial failure really happened: gate/up encoded unpermuted in Step 4 while down stayed Passthrough!
        assert!(
            quant.tensors.contains_key("model.layers.0.mlp.gate_proj.weight.weight_buf1_u32"),
            "Expected gate_proj to encode unpermuted after atomic rollback"
        );
        assert!(
            quant.tensors.contains_key("model.layers.0.mlp.down_proj.weight"),
            "Expected incompressible down_proj to stay Passthrough"
        );
        assert!(
            quant.tensors.contains_key("model.layers.0.self_attn.v_proj.weight.weight_buf1_u32"),
            "Expected v_proj to encode unpermuted after atomic rollback"
        );
        assert!(
            quant.tensors.contains_key("model.layers.0.self_attn.o_proj.weight"),
            "Expected incompressible o_proj to stay Passthrough"
        );
        assert!(
            quant.tensors.contains_key("model.layers.1.mlp.gate_proj.moe_3d_slab.weight_buf1_u32"),
            "Expected MoE gate_proj slab to fuse unpermuted after atomic rollback"
        );
        // Verify ZERO half-permuted verify_inv_perm_u16 keys were emitted for the rolled-back groups!
        for k in quant.tensors.keys() {
            assert!(
                !k.ends_with(".verify_inv_perm_u16"),
                "Unexpected lingering verify_inv_perm_u16 key '{}' after partial roofline failure!",
                k
            );
        }
    }

    #[test]
    fn l1_d08_multi_shard_cross_shard_tied_and_moe_mlp_roundtrip() {
        let base_dir = std::path::PathBuf::from("/dev/shm/bitlock_ephemeral_infra2_d08_test");
        let orig_dir = base_dir.join("orig");
        let quant_dir = base_dir.join("quant");
        let _ = std::fs::remove_dir_all(&base_dir);
        std::fs::create_dir_all(&orig_dir).unwrap();

        let hidden = 128usize;
        let inter = 192usize;
        let vocab = 256usize;
        let embed_w = make_adversarial_bf16(vocab, hidden, 5001);

        // Shard 1: embed_tokens, MLP gate_proj + up_proj, MoE experts 0..2
        let mut s1 = vec![
            OutputTensor {
                name: "model.embed_tokens.weight".into(),
                dtype: "BF16".into(),
                shape: vec![vocab, hidden],
                data: u16_slice_to_le_bytes(&embed_w),
            },
            OutputTensor {
                name: "model.layers.0.mlp.gate_proj.weight".into(),
                dtype: "BF16".into(),
                shape: vec![inter, hidden],
                data: u16_slice_to_le_bytes(&make_adversarial_bf16(inter, hidden, 5002)),
            },
            OutputTensor {
                name: "model.layers.0.mlp.up_proj.weight".into(),
                dtype: "BF16".into(),
                shape: vec![inter, hidden],
                data: u16_slice_to_le_bytes(&make_adversarial_bf16(inter, hidden, 5003)),
            },
        ];
        for e in 0..2usize {
            for (role, m, k, s0) in [
                ("gate_proj", inter, hidden, 5100u64),
                ("up_proj", inter, hidden, 5200),
                ("down_proj", hidden, inter, 5300),
            ] {
                s1.push(OutputTensor {
                    name: format!("model.layers.1.mlp.experts.{e}.{role}.weight"),
                    dtype: "BF16".into(),
                    shape: vec![m, k],
                    data: u16_slice_to_le_bytes(&make_adversarial_bf16(m, k, s0 + e as u64)),
                });
            }
        }

        // Shard 2: identical lm_head (tied!), MLP down_proj, MoE experts 2..4
        let mut s2 = vec![
            OutputTensor {
                name: "lm_head.weight".into(),
                dtype: "BF16".into(),
                shape: vec![vocab, hidden],
                data: u16_slice_to_le_bytes(&embed_w),
            },
            OutputTensor {
                name: "model.layers.0.mlp.down_proj.weight".into(),
                dtype: "BF16".into(),
                shape: vec![hidden, inter],
                data: u16_slice_to_le_bytes(&make_adversarial_bf16(hidden, inter, 5004)),
            },
        ];
        for e in 2..4usize {
            for (role, m, k, s0) in [
                ("gate_proj", inter, hidden, 5100u64),
                ("up_proj", inter, hidden, 5200),
                ("down_proj", hidden, inter, 5300),
            ] {
                s2.push(OutputTensor {
                    name: format!("model.layers.1.mlp.experts.{e}.{role}.weight"),
                    dtype: "BF16".into(),
                    shape: vec![m, k],
                    data: u16_slice_to_le_bytes(&make_adversarial_bf16(m, k, s0 + e as u64)),
                });
            }
        }

        write_aligned_safetensors(
            &orig_dir.join("model-00001-of-00002.safetensors"),
            &BTreeMap::new(),
            &s1,
        )
        .unwrap();
        write_aligned_safetensors(
            &orig_dir.join("model-00002-of-00002.safetensors"),
            &BTreeMap::new(),
            &s2,
        )
        .unwrap();
        std::fs::write(
            orig_dir.join("config.json"),
            r#"{"tie_word_embeddings": true, "hidden_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2}"#,
        )
        .unwrap();

        let mut d08_cfg = QuantizeConfig::default();
        d08_cfg.roofline = l1_fixture_roofline();
        let summary =
            quantize_bf16_checkpoint_dir(&orig_dir, &quant_dir, d08_cfg).unwrap();
        let rep = verify_quantized_dir(&orig_dir, &quant_dir).unwrap();
        let q_s2 =
            LoadedSafetensors::open(&quant_dir.join("model-00002-of-00002.safetensors")).unwrap();

        let _ = std::fs::remove_dir_all(&base_dir);

        assert!(
            rep.outcome_lossless_match,
            "Multi-shard verify_quantized_dir failed: {:?}",
            rep.mismatches
        );
        assert!(rep.quantized_bytes < rep.original_bytes);
        assert_eq!(summary.fused_moe_slabs, 3, "Cross-shard MoE experts must fuse into 3 slabs");
        assert!(
            !q_s2.tensors.contains_key("lm_head.weight.weight_buf1_u32"),
            "Cross-shard tied lm_head must NOT be duplicated in shard 2!"
        );
    }

    #[test]
    fn l1_d09_posrat10fs_rejects_tiny_shrink_under_stage_a_overhead() {
        let profile = RooflineProfile::default();
        // Matches Lean witness in `posrat10fs_roofline_gate_sound`:
        // 3840 B < 4096 B shrinks bytes, yet 1.5 us Stage-A overhead fails PosRat10fs at 540 GB/s!
        assert!(!profile.accept_compressed(4096, 3840, profile.stage_a_launch_10fs));
        // Even a 64 KiB tensor saving 20 KiB only saves 38 ns < 1.5 us -> rejected honestly!
        assert!(!profile.accept_compressed(65536, 45056, profile.stage_a_launch_10fs));
        // A real 4 MiB matrix shrinking 30% saves 1.26 MB (2.33 us > 1.5 us) -> accepted!
        assert!(profile.accept_compressed(4_194_304, 2_936_064, profile.stage_a_launch_10fs));
    }

    #[test]
    fn l1_five_synthetic_multimodal_and_moe_families_roundtrip_and_shrink() {
        let hidden = 128usize;
        let inter = 192usize;
        let vocab = 256usize;
        let cfg = QuantizeConfig {
            speculative_mode: SpeculativeMode::ModeASplitDraft,
            enable_paired_copermute: true,
            enable_column_shift: true,
            enable_moe_3d_fusion: true,
            arch_hints: ModelArchHints {
                tie_word_embeddings: true,
                num_attention_heads: Some(4),
                num_key_value_heads: Some(2),
                head_dim: Some(32),
            },
            roofline: l1_fixture_roofline(),
        };

        // 1. VLM (Conv2d + Conv3d + cls_token/pos_embed passthrough + tied language_model.lm_head)
        {
            let mut tensors = Vec::new();
            tensors.push(OutputTensor {
                name: "vision_tower.embeddings.cls_token".into(),
                dtype: "BF16".into(),
                shape: vec![1, 1, hidden],
                data: u16_slice_to_le_bytes(&make_adversarial_bf16(1, hidden, 11)),
            });
            tensors.push(OutputTensor {
                name: "vision_tower.embeddings.pos_embed".into(),
                dtype: "BF16".into(),
                shape: vec![1, 17, hidden],
                data: u16_slice_to_le_bytes(&make_adversarial_bf16(17, hidden, 12)),
            });
            tensors.push(OutputTensor {
                name: "vision_tower.embeddings.patch_embedding.weight".into(),
                dtype: "BF16".into(),
                shape: vec![64, 3, 14, 14],
                data: u16_slice_to_le_bytes(&make_adversarial_bf16(64, 3 * 14 * 14, 13)),
            });
            tensors.push(OutputTensor {
                name: "vision_tower.embeddings.temporal_patch_embedding.weight".into(),
                dtype: "BF16".into(),
                shape: vec![64, 3, 2, 14, 14],
                data: u16_slice_to_le_bytes(&make_adversarial_bf16(64, 3 * 2 * 14 * 14, 14)),
            });
            let embed = make_adversarial_bf16(vocab, hidden, 15);
            tensors.push(OutputTensor {
                name: "language_model.model.embed_tokens.weight".into(),
                dtype: "BF16".into(),
                shape: vec![vocab, hidden],
                data: u16_slice_to_le_bytes(&embed),
            });
            tensors.push(OutputTensor {
                name: "language_model.lm_head.weight".into(),
                dtype: "BF16".into(),
                shape: vec![vocab, hidden],
                data: u16_slice_to_le_bytes(&embed),
            });
            let orig = LoadedSafetensors::from_bytes(
                encode_aligned_safetensors_bytes(&BTreeMap::new(), &tensors).unwrap(),
            )
            .unwrap();
            let (qb, sum) = quantize_loaded_safetensors(&orig, &cfg).unwrap();
            let rep = verify_loaded_pair(&orig, &LoadedSafetensors::from_bytes(qb).unwrap()).unwrap();
            assert!(rep.outcome_lossless_match && rep.quantized_bytes < rep.original_bytes);
            assert_eq!(sum.conv_lowered_count, 2);
        }

        // 2. Audio (Conv1d conv1/conv2/grouped_conv/depthwise_conv + 3D embed_positions passthrough + tied proj_out)
        {
            let mut tensors = Vec::new();
            tensors.push(OutputTensor {
                name: "audio_tower.conv1.weight".into(),
                dtype: "BF16".into(),
                shape: vec![hidden, 80, 3],
                data: u16_slice_to_le_bytes(&make_adversarial_bf16(hidden, 80 * 3, 21)),
            });
            tensors.push(OutputTensor {
                name: "audio_tower.conv2.weight".into(),
                dtype: "BF16".into(),
                shape: vec![hidden, hidden, 3],
                data: u16_slice_to_le_bytes(&make_adversarial_bf16(hidden, hidden * 3, 22)),
            });
            tensors.push(OutputTensor {
                name: "audio_tower.grouped_conv.weight".into(),
                dtype: "BF16".into(),
                shape: vec![hidden, 8, 3],
                data: u16_slice_to_le_bytes(&make_adversarial_bf16(hidden, 24, 23)),
            });
            tensors.push(OutputTensor {
                name: "audio_tower.depthwise_conv.weight".into(),
                dtype: "BF16".into(),
                shape: vec![hidden, 1, 3],
                data: u16_slice_to_le_bytes(&make_adversarial_bf16(hidden, 3, 24)),
            });
            tensors.push(OutputTensor {
                name: "audio_tower.embed_positions".into(),
                dtype: "BF16".into(),
                shape: vec![1, 32, hidden],
                data: u16_slice_to_le_bytes(&make_adversarial_bf16(32, hidden, 25)),
            });
            let embed = make_adversarial_bf16(vocab, hidden, 26);
            tensors.push(OutputTensor {
                name: "model.decoder.embed_tokens.weight".into(),
                dtype: "BF16".into(),
                shape: vec![vocab, hidden],
                data: u16_slice_to_le_bytes(&embed),
            });
            tensors.push(OutputTensor {
                name: "proj_out.weight".into(),
                dtype: "BF16".into(),
                shape: vec![vocab, hidden],
                data: u16_slice_to_le_bytes(&embed),
            });
            let orig = LoadedSafetensors::from_bytes(
                encode_aligned_safetensors_bytes(&BTreeMap::new(), &tensors).unwrap(),
            )
            .unwrap();
            let (qb, sum) = quantize_loaded_safetensors(&orig, &cfg).unwrap();
            let rep = verify_loaded_pair(&orig, &LoadedSafetensors::from_bytes(qb).unwrap()).unwrap();
            assert!(rep.outcome_lossless_match && rep.quantized_bytes < rep.original_bytes);
            assert!(sum.conv_lowered_count >= 2);
        }

        // 3. diverse_moe (2D Mixtral w1/w2/w3 + shared_expert + shared_expert_gate + router)
        {
            let mut tensors = Vec::new();
            for e in 0..8usize {
                for (role, m, k, s0) in [
                    ("w1", inter, hidden, 300u64),
                    ("w3", inter, hidden, 400),
                    ("w2", hidden, inter, 500),
                ] {
                    tensors.push(OutputTensor {
                        name: format!("model.layers.0.block_sparse_moe.experts.{e}.{role}.weight"),
                        dtype: "BF16".into(),
                        shape: vec![m, k],
                        data: u16_slice_to_le_bytes(&make_adversarial_bf16(m, k, s0 + e as u64)),
                    });
                }
            }
            for (role, m, k, s0) in [
                ("gate_proj", inter, hidden, 601u64),
                ("up_proj", inter, hidden, 602),
                ("down_proj", hidden, inter, 603),
            ] {
                tensors.push(OutputTensor {
                    name: format!("model.layers.0.block_sparse_moe.shared_expert.{role}.weight"),
                    dtype: "BF16".into(),
                    shape: vec![m, k],
                    data: u16_slice_to_le_bytes(&make_adversarial_bf16(m, k, s0)),
                });
            }
            tensors.push(OutputTensor {
                name: "model.layers.0.block_sparse_moe.shared_expert_gate.weight".into(),
                dtype: "BF16".into(),
                shape: vec![1, hidden],
                data: u16_slice_to_le_bytes(&make_adversarial_bf16(1, hidden, 604)),
            });
            tensors.push(OutputTensor {
                name: "model.layers.0.block_sparse_moe.gate.weight".into(),
                dtype: "BF16".into(),
                shape: vec![8, hidden],
                data: u16_slice_to_le_bytes(&make_adversarial_bf16(8, hidden, 605)),
            });
            let orig = LoadedSafetensors::from_bytes(
                encode_aligned_safetensors_bytes(&BTreeMap::new(), &tensors).unwrap(),
            )
            .unwrap();
            let (qb, sum) = quantize_loaded_safetensors(&orig, &cfg).unwrap();
            let rep = verify_loaded_pair(&orig, &LoadedSafetensors::from_bytes(qb).unwrap()).unwrap();
            assert!(rep.outcome_lossless_match && rep.quantized_bytes < rep.original_bytes);
            assert_eq!(sum.fused_moe_slabs, 3);
        }

        // 4. diverse_moe_3d_fused (3D gate_up_proj + down_proj)
        {
            let tensors = vec![
                OutputTensor {
                    name: "model.layers.0.mlp.experts.gate_up_proj".into(),
                    dtype: "BF16".into(),
                    shape: vec![8, 2 * inter, hidden],
                    data: u16_slice_to_le_bytes(&make_adversarial_bf16(8 * 2 * inter, hidden, 701)),
                },
                OutputTensor {
                    name: "model.layers.0.mlp.experts.down_proj".into(),
                    dtype: "BF16".into(),
                    shape: vec![8, hidden, inter],
                    data: u16_slice_to_le_bytes(&make_adversarial_bf16(8 * hidden, inter, 702)),
                },
            ];
            let orig = LoadedSafetensors::from_bytes(
                encode_aligned_safetensors_bytes(&BTreeMap::new(), &tensors).unwrap(),
            )
            .unwrap();
            let (qb, sum) = quantize_loaded_safetensors(&orig, &cfg).unwrap();
            let rep = verify_loaded_pair(&orig, &LoadedSafetensors::from_bytes(qb).unwrap()).unwrap();
            assert!(rep.outcome_lossless_match && rep.quantized_bytes < rep.original_bytes);
            assert_eq!(sum.fused_moe_slabs, 2);
        }

        // 5. diverse_moe_3d_separate (3D gate_proj + up_proj + down_proj)
        {
            let tensors = vec![
                OutputTensor {
                    name: "model.layers.0.mlp.experts.gate_proj".into(),
                    dtype: "BF16".into(),
                    shape: vec![8, inter, hidden],
                    data: u16_slice_to_le_bytes(&make_adversarial_bf16(8 * inter, hidden, 801)),
                },
                OutputTensor {
                    name: "model.layers.0.mlp.experts.up_proj".into(),
                    dtype: "BF16".into(),
                    shape: vec![8, inter, hidden],
                    data: u16_slice_to_le_bytes(&make_adversarial_bf16(8 * inter, hidden, 802)),
                },
                OutputTensor {
                    name: "model.layers.0.mlp.experts.down_proj".into(),
                    dtype: "BF16".into(),
                    shape: vec![8, hidden, inter],
                    data: u16_slice_to_le_bytes(&make_adversarial_bf16(8 * hidden, inter, 803)),
                },
            ];
            let orig = LoadedSafetensors::from_bytes(
                encode_aligned_safetensors_bytes(&BTreeMap::new(), &tensors).unwrap(),
            )
            .unwrap();
            let (qb, sum) = quantize_loaded_safetensors(&orig, &cfg).unwrap();
            let rep = verify_loaded_pair(&orig, &LoadedSafetensors::from_bytes(qb).unwrap()).unwrap();
            assert!(rep.outcome_lossless_match && rep.quantized_bytes < rep.original_bytes);
            assert_eq!(sum.fused_moe_slabs, 3);
        }
    }

    #[test]
    fn l1_wave16_d12_d13_d14_d15_d17_d23_and_real_checkpoint_fixtures() {
        use crate::next_gen_codec::binary_format::BUF1_FLAG_FITS_STICKY_I32;
        use crate::next_gen_codec::quantize_bf16_safetensors_file;
        use crate::next_gen_codec::safetensors_io::SafetensorsHeaderIndex;
        use crate::next_gen_codec::TensorDescriptorMap;
        use std::path::PathBuf;

        // 1. D-15: Exact < 2^29 StickyAccI32 gate (positive narrow-span vs negative wide-span).
        {
            let opts = Bf16EncodeOptions {
                format_id: FormatId::Bf16ChainedPopcount12OctDirect,
                has_o1_row_offsets: false,
                plane_a_is_8bit: false,
                emit_funnel_norms: false,
                has_column_shift: false,
            };
            // Narrow span (all identical exponent 127): 64 * 255 * 255 = 4,161,600 < 2^29 -> fits!
            let narrow = vec![bf16_pack(0, 127, 0x7F); 16 * 64];
            let enc_narrow = encode_bf16_tensor(&narrow, 1, 16, 64, &[], opts).unwrap();
            assert_ne!(
                enc_narrow.header1.flags & BUF1_FLAG_FITS_STICKY_I32,
                0,
                "D-15: narrow single-tile tensor must set BUF1_FLAG_FITS_STICKY_I32"
            );
            // Wide span inside k=64 (exponents 127 and 117 -> 10 octaves, 63 elements at 127 ->
            // 63 * (255 << 10) * 255 = 4,194,918,400 >= 2^29): MUST NOT set BUF1_FLAG_FITS_STICKY_I32!
            let mut wide = vec![bf16_pack(0, 127, 0x7F); 16 * 64];
            wide[0] = bf16_pack(0, 117, 0x00);
            let enc_wide = encode_bf16_tensor(&wide, 1, 16, 64, &[], opts).unwrap();
            assert_eq!(
                enc_wide.header1.flags & BUF1_FLAG_FITS_STICKY_I32,
                0,
                "D-15: wide-span k=64 tensor exceeding 2^29 dyadic sum must NOT set BUF1_FLAG_FITS_STICKY_I32"
            );
        }

        // 2. D-13 & D-23.1: Split-2D MoE expert biases + 2D [E, inter] verify_inv_perm_u16 +
        //    Native 3D MoE fused gate_up_proj co-permutation + D-12 MoE {gate,up} shared shift.
        {
            let e_cnt = 4usize;
            let hidden = 128usize;
            let inter = 128usize;
            let mut tensors = Vec::new();
            for e in 0..e_cnt {
                let mut gw = make_adversarial_bf16(inter, hidden, 1000 + e as u64);
                let mut uw = make_adversarial_bf16(inter, hidden, 2000 + e as u64);
                // Inject a strong shared column excess on columns 0..8 so D-12 MoE {gate,up} shift triggers.
                for r in 0..inter {
                    for c in 0..8 {
                        gw[r * hidden + c] = bf16_pack(0, 132, (r as u16) & 0x7F);
                        uw[r * hidden + c] = bf16_pack(0, 132, ((r + 3) as u16) & 0x7F);
                    }
                }
                let dw = make_adversarial_bf16(hidden, inter, 3000 + e as u64);
                let gb = make_adversarial_bf16(1, inter, 4000 + e as u64);
                let ub = make_adversarial_bf16(1, inter, 5000 + e as u64);
                tensors.push(OutputTensor {
                    name: format!("model.layers.0.mlp.experts.{e}.gate_proj.weight"),
                    dtype: "BF16".into(),
                    shape: vec![inter, hidden],
                    data: u16_slice_to_le_bytes(&gw),
                });
                tensors.push(OutputTensor {
                    name: format!("model.layers.0.mlp.experts.{e}.up_proj.weight"),
                    dtype: "BF16".into(),
                    shape: vec![inter, hidden],
                    data: u16_slice_to_le_bytes(&uw),
                });
                tensors.push(OutputTensor {
                    name: format!("model.layers.0.mlp.experts.{e}.down_proj.weight"),
                    dtype: "BF16".into(),
                    shape: vec![hidden, inter],
                    data: u16_slice_to_le_bytes(&dw),
                });
                tensors.push(OutputTensor {
                    name: format!("model.layers.0.mlp.experts.{e}.gate_proj.bias"),
                    dtype: "BF16".into(),
                    shape: vec![inter],
                    data: u16_slice_to_le_bytes(&gb),
                });
                tensors.push(OutputTensor {
                    name: format!("model.layers.0.mlp.experts.{e}.up_proj.bias"),
                    dtype: "BF16".into(),
                    shape: vec![inter],
                    data: u16_slice_to_le_bytes(&ub),
                });
            }
            // Also add a native 3D fused MoE pair in layer 1.
            tensors.push(OutputTensor {
                name: "model.layers.1.mlp.experts.gate_up_proj".into(),
                dtype: "BF16".into(),
                shape: vec![e_cnt, 2 * inter, hidden],
                data: u16_slice_to_le_bytes(&make_adversarial_bf16(e_cnt * 2 * inter, hidden, 6001)),
            });
            tensors.push(OutputTensor {
                name: "model.layers.1.mlp.experts.down_proj".into(),
                dtype: "BF16".into(),
                shape: vec![e_cnt, hidden, inter],
                data: u16_slice_to_le_bytes(&make_adversarial_bf16(e_cnt * hidden, inter, 6002)),
            });

            // D-14: Write to /dev/shm and round-trip through zero-copy mmap LoadedSafetensors::open
            // and streaming write_aligned_safetensors.
            let dir = PathBuf::from("/dev/shm/bitlock_ephemeral_l1_wave16_test");
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let orig_path = dir.join("orig.safetensors");
            let quant_path = dir.join("quant.safetensors");
            write_aligned_safetensors(&orig_path, &BTreeMap::new(), &tensors).unwrap();

            let mut cfg = QuantizeConfig::default();
            cfg.roofline.stage_a_launch_10fs = 0; // Tiny synthetic slabs (< 810 KB)
            quantize_bf16_safetensors_file(&orig_path, &quant_path, &cfg).unwrap();
            let orig_mmap = LoadedSafetensors::open(&orig_path).unwrap();
            let quant_mmap = LoadedSafetensors::open(&quant_path).unwrap();
            let rep = verify_loaded_pair(&orig_mmap, &quant_mmap).unwrap();
            assert!(
                rep.outcome_lossless_match && rep.quantized_bytes < rep.original_bytes,
                "D-12/D-13/D-14/D-23 round-trip failed: match={} align={} q={} orig={} mismatches={:?}",
                rep.outcome_lossless_match,
                rep.aligned_256_ok,
                rep.quantized_bytes,
                rep.original_bytes,
                rep.mismatches
            );
            // Verify D-23.1: 2D [E, inter] verify_inv_perm_u16 shape on 3D MoE slabs.
            let inv_meta = &quant_mmap.tensors["model.layers.0.mlp.gate_proj.moe_3d_slab.verify_inv_perm_u16"];
            assert_eq!(inv_meta.shape, vec![e_cnt, inter]);
            let fused_inv = &quant_mmap.tensors["model.layers.1.mlp.experts.gate_up_proj.verify_inv_perm_u16"];
            assert_eq!(fused_inv.shape, vec![e_cnt, 2 * inter]);
            // Verify D-13: Split-2D expert bias was co-permuted with verify_inv_perm_u16.
            assert!(quant_mmap.tensors.contains_key("model.layers.0.mlp.experts.0.gate_proj.bias.verify_inv_perm_u16"));
            let _ = std::fs::remove_dir_all(&dir);
        }

        // 3. D-17: Wide-exponent-span Mode-B tensor automatically selects Format 3 (20-octave)
        //    and round-trips 100% bit-exactly.
        {
            let (m, k) = (64usize, 256usize);
            let mut w = Vec::with_capacity(m * k);
            // 15 distinct exponents (115..=129) so 12-oct Format 2 has ~25% CSR escapes while
            // 20-oct Format 3 encodes all 15 octaves inline with 0 CSR escapes!
            for r in 0..m {
                for c in 0..k {
                    let e = 129u16 - ((r * 7 + c * 3) % 15) as u16;
                    let mant = ((r * 13 + c * 5) & 0x7F) as u16;
                    let sign = ((r + c) & 1) as u16;
                    w.push(bf16_pack(sign, e, mant));
                }
            }
            let tensors = vec![OutputTensor {
                name: "model.wide_span.weight".into(),
                dtype: "BF16".into(),
                shape: vec![m, k],
                data: u16_slice_to_le_bytes(&w),
            }];
            let orig = LoadedSafetensors::from_bytes(
                encode_aligned_safetensors_bytes(&BTreeMap::new(), &tensors).unwrap(),
            )
            .unwrap();
            let mut cfg = QuantizeConfig::default();
            cfg.speculative_mode = SpeculativeMode::ModeBDirect;
            cfg.roofline.stage_a_launch_10fs = 0; // Tiny synthetic tensor (32 KB)
            let (qb, _sum) = quantize_loaded_safetensors(&orig, &cfg).unwrap();
            let quant = LoadedSafetensors::from_bytes(qb).unwrap();
            let rep = verify_loaded_pair(&orig, &quant).unwrap();
            assert!(rep.outcome_lossless_match && rep.quantized_bytes < rep.original_bytes);
            let desc_map: TensorDescriptorMap =
                serde_json::from_str(&quant.metadata["tensor_descriptors_json"]).unwrap();
            assert_eq!(
                desc_map["model.wide_span.weight"].format_id,
                FormatId::Bf16ChainedPopcount20OctDirect.as_u32(),
                "D-17: wide-exponent-span tensor should auto-select Format 3 (20-octave)"
            );
        }

        // 4. D-25: Real-checkpoint tensor fixture from test_models/tinyllama_1_1b_bf16/model.safetensors.
        {
            let real_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../test_models/tinyllama_1_1b_bf16/model.safetensors");
            if real_path.exists() {
                let idx = SafetensorsHeaderIndex::open_header_only(&real_path).unwrap();
                let key = "model.layers.0.self_attn.q_proj.weight";
                let meta = &idx.tensors[key];
                let raw = idx.read_tensor_bytes(key).unwrap();
                let tensors = vec![OutputTensor {
                    name: key.to_string(),
                    dtype: meta.dtype.clone(),
                    shape: meta.shape.clone(),
                    data: raw,
                }];
                let orig = LoadedSafetensors::from_bytes(
                    encode_aligned_safetensors_bytes(&BTreeMap::new(), &tensors).unwrap(),
                )
                .unwrap();
                for mode in [SpeculativeMode::ModeASplitDraft, SpeculativeMode::ModeBDirect] {
                    let mut cfg = QuantizeConfig::default();
                    cfg.speculative_mode = mode;
                    let (qb, _sum) = quantize_loaded_safetensors(&orig, &cfg).unwrap();
                    let quant = LoadedSafetensors::from_bytes(qb).unwrap();
                    let rep = verify_loaded_pair(&orig, &quant).unwrap();
                    assert!(
                        rep.outcome_lossless_match && rep.quantized_bytes < rep.original_bytes,
                        "D-25 real TinyLlama q_proj failed for {:?}: {:?}",
                        mode,
                        rep.mismatches
                    );
                    if mode == SpeculativeMode::ModeBDirect {
                        let desc_map: TensorDescriptorMap =
                            serde_json::from_str(&quant.metadata["tensor_descriptors_json"])
                                .unwrap();
                        assert_eq!(
                            desc_map[key].format_id,
                            FormatId::Bf16Swar4Lane12OctDirect.as_u32(),
                            "D-17: Mode-B dense projection must select Format 4 (4-lane SWAR)"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn l1_format4_swar_4lane_roundtrip_ragged_shifts_and_3d_moe() {
        use crate::next_gen_codec::binary_format::BUF1_FLAG_USE_SWAR_4LANE;

        // 1. Ragged shapes + adversarial IEEE corners (+0.0, -0.0, subnormals, e=254+sh=-2, Inf, NaN)
        for &(m, k) in &[(1usize, 13usize), (17, 70), (33, 130), (32, 128)] {
            let w = make_adversarial_bf16(m, k, (m * 97 + k * 31) as u64);
            let mut sh = vec![0i8; k];
            for (c, v) in sh.iter_mut().enumerate() {
                *v = match c % 5 {
                    0 => -2,
                    1 => -1,
                    2 => 0,
                    3 => 2,
                    _ => 5,
                };
            }
            for use_sh in [false, true] {
                let opts = Bf16EncodeOptions {
                    format_id: FormatId::Bf16Swar4Lane12OctDirect,
                    has_o1_row_offsets: false,
                    plane_a_is_8bit: false,
                    emit_funnel_norms: false,
                    has_column_shift: use_sh,
                };
                let shifts: &[i8] = if use_sh { &sh } else { &[] };
                let enc = encode_bf16_tensor(&w, 1, m, k, shifts, opts).unwrap();
                assert_eq!(enc.header1.format_id, FormatId::Bf16Swar4Lane12OctDirect.as_u32());
                assert_ne!(enc.header1.flags & BUF1_FLAG_USE_SWAR_4LANE, 0);
                assert!(enc.buf2_u32.is_none());
                let dec = decode_bf16_tensor(&enc.buf1_u32, None, shifts).unwrap();
                assert_eq!(
                    dec, w,
                    "Format 4 round-trip mismatch on {}x{} (shift={})",
                    m, k, use_sh
                );
            }
        }

        // 2. 3D [E=4, M=19, K=130] MoE slab with shared 1D column_shift_i8[K]
        let (e_cnt, m, k) = (4usize, 19usize, 130usize);
        let w3d = make_adversarial_bf16(e_cnt * m, k, 4242);
        let sh1d: Vec<i8> = (0..k).map(|c| ((c % 7) as i8) - 2).collect();
        let opts = Bf16EncodeOptions {
            format_id: FormatId::Bf16Swar4Lane12OctDirect,
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift: true,
        };
        let enc = encode_bf16_tensor(&w3d, e_cnt, m, k, &sh1d, opts).unwrap();
        let mut sh_expanded = Vec::with_capacity(e_cnt * k);
        for _ in 0..e_cnt {
            sh_expanded.extend_from_slice(&sh1d);
        }
        let dec = decode_bf16_tensor(&enc.buf1_u32, None, &sh_expanded).unwrap();
        assert_eq!(dec, w3d, "Format 4 3D MoE round-trip mismatch");
    }

    #[test]
    fn l1_format1_swar_4lane_roundtrip_ragged_shifts_and_zero_extra_bytes() {
        use crate::next_gen_codec::binary_format::{
            BUF1_FLAG_FITS_STICKY_I32, BUF1_FLAG_USE_SWAR_4LANE,
        };

        for &(m, k) in &[(1usize, 13usize), (17, 70), (33, 130), (32, 128), (16, 64)] {
            let w = make_adversarial_bf16(m, k, (m * 131 + k * 53) as u64);
            let mut sh = vec![0i8; k];
            for (c, v) in sh.iter_mut().enumerate() {
                *v = match c % 5 {
                    0 => -2,
                    1 => -1,
                    2 => 0,
                    3 => 2,
                    _ => 5,
                };
            }
            for use_sh in [false, true] {
                let opts = Bf16EncodeOptions {
                    format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
                    has_o1_row_offsets: false,
                    plane_a_is_8bit: false,
                    emit_funnel_norms: false,
                    has_column_shift: use_sh,
                };
                let shifts: &[i8] = if use_sh { &sh } else { &[] };
                let enc = encode_bf16_tensor(&w, 1, m, k, shifts, opts).unwrap();
                assert_eq!(
                    enc.header1.format_id,
                    FormatId::Bf16ChainedPopcount12OctSplitDraft.as_u32()
                );
                assert_ne!(
                    enc.header1.flags & BUF1_FLAG_USE_SWAR_4LANE,
                    0,
                    "Format 1 compact (!O1, 6+4) must set BUF1_FLAG_USE_SWAR_4LANE"
                );
                let b2 = enc.buf2_u32.as_deref().expect("Format 1 requires buf2");
                let dec = decode_bf16_tensor(&enc.buf1_u32, Some(b2), shifts).unwrap();
                assert_eq!(
                    dec, w,
                    "Format 1 SWAR round-trip mismatch on {}x{} (shift={})",
                    m, k, use_sh
                );
            }
        }

        // Narrow k <= 64, 0 CSR Format 1 SWAR tensor must also set BUF1_FLAG_FITS_STICKY_I32.
        let narrow = vec![0x3F80u16; 16 * 64]; // all +1.0
        let enc_narrow = encode_bf16_tensor(
            &narrow,
            1,
            16,
            64,
            &[],
            Bf16EncodeOptions {
                format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
                has_o1_row_offsets: false,
                plane_a_is_8bit: false,
                emit_funnel_norms: false,
                has_column_shift: false,
            },
        )
        .unwrap();
        assert_ne!(enc_narrow.header1.flags & BUF1_FLAG_USE_SWAR_4LANE, 0);
        assert_ne!(enc_narrow.header1.flags & BUF1_FLAG_FITS_STICKY_I32, 0);
        assert_ne!(
            enc_narrow.header1.flags & crate::next_gen_codec::binary_format::BUF1_FLAG_BUF2_HAS_TAIL_CSR,
            0
        );
        // 0 extra bytes on 16x64 all-1.0 tile: Buf1 tile = 7 hdr + 64 sh + 128 pa + 0 submask = 199 words;
        // Buf2 tile = 128 pb + 0 ext3 = 128 words (exact match to bit-planar Format 1!).
        let t1_words = enc_narrow.buf1_u32[enc_narrow.header1.tile_off_word_off as usize + 1]
            - enc_narrow.buf1_u32[enc_narrow.header1.tile_off_word_off as usize];
        assert_eq!(t1_words, 199, "Format 1 SWAR Buf1 tile must use 0 extra words (199 u32)");
        let buf2_narrow = enc_narrow.buf2_u32.as_ref().unwrap();
        let header2_narrow =
            crate::next_gen_codec::binary_format::Buffer2Header::from_words(buf2_narrow).unwrap();
        let tile_off2_base = header2_narrow.tile_off_word_off as usize;
        assert_eq!(tile_off2_base, crate::next_gen_codec::binary_format::Buffer2Header::WORD_COUNT);
        assert_eq!(
            header2_narrow.tail_csr_rowptr_word_off,
            crate::next_gen_codec::binary_format::ABSENT_WORD_OFF
        );
        assert_eq!(
            header2_narrow.tail_csr_entries_word_off,
            crate::next_gen_codec::binary_format::ABSENT_WORD_OFF
        );
        let tile2_words = buf2_narrow[tile_off2_base + 1] - buf2_narrow[tile_off2_base];
        assert_eq!(tile2_words, 128, "Format 1 SWAR Buf2 tile must use 0 extra words (128 u32)");
        let dec_narrow = decode_bf16_tensor(&enc_narrow.buf1_u32, Some(buf2_narrow), &[]).unwrap();
        assert_eq!(dec_narrow, narrow);
    }

    #[test]
    fn l1_mode_a_swar_buf2_tail_csr_partition_and_roundtrip_exact() {
        use crate::next_gen_codec::binary_format::{
            bf16_pack, Buffer2Header, ABSENT_WORD_OFF, BUF1_FLAG_BUF2_HAS_TAIL_CSR,
        };
        let rows = 16usize;
        let cols = 64usize;
        let anchor_exp = 130u16;
        let mut weights = vec![bf16_pack(0, anchor_exp - 1, 0x35); rows * cols];
        // Row 0: pin optimal anchor to `anchor_exp` (`delta = 1` for background `anchor_exp - 1`),
        // then inject `delta = 8` (col 3), `delta = 9` (col 19), `delta = 10` (col 47) -> Buffer 2 Tail-CSR,
        // and `delta = 12` (col 55) -> Buffer 1 Row-CSR (strictly disjoint).
        let tail_weight_delta8 = bf16_pack(0, anchor_exp - 8, 0x11);
        let tail_weight_delta9 = bf16_pack(1, anchor_exp - 9, 0x22);
        let tail_weight_delta10 = bf16_pack(0, anchor_exp - 10, 0x7F);
        let row_csr_weight_delta12 = bf16_pack(1, anchor_exp - 12, 0x44);
        weights[3] = tail_weight_delta8;
        weights[19] = tail_weight_delta9;
        weights[47] = tail_weight_delta10;
        weights[55] = row_csr_weight_delta12;

        let encoded = encode_bf16_tensor(
            &weights,
            1,
            rows,
            cols,
            &[],
            Bf16EncodeOptions {
                format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
                has_o1_row_offsets: false,
                plane_a_is_8bit: false,
                emit_funnel_norms: false,
                has_column_shift: false,
            },
        )
        .unwrap();
        assert_ne!(encoded.header1.flags & BUF1_FLAG_BUF2_HAS_TAIL_CSR, 0);
        assert_eq!(encoded.n_csr_entries, 1);

        let buf2_words = encoded.buf2_u32.as_ref().unwrap();
        let header2 = Buffer2Header::from_words(buf2_words).unwrap();
        assert_ne!(header2.tail_csr_rowptr_word_off, ABSENT_WORD_OFF);
        assert_ne!(header2.tail_csr_entries_word_off, ABSENT_WORD_OFF);

        let rowptr_base = header2.tail_csr_rowptr_word_off as usize;
        let entries_base = header2.tail_csr_entries_word_off as usize;
        let row0_start = buf2_words[rowptr_base] as usize;
        let row0_end = buf2_words[rowptr_base + 1] as usize;
        let total_tail_entries = buf2_words[rowptr_base + rows] as usize;
        assert_eq!(row0_end - row0_start, 3);
        assert_eq!(total_tail_entries, 3);

        let mut decoded_tail_pairs: Vec<(u32, u16)> = (row0_start..row0_end)
            .map(|entry_idx| {
                let packed_entry = buf2_words[entries_base + entry_idx];
                (packed_entry & 0xFFFF, (packed_entry >> 16) as u16)
            })
            .collect();
        decoded_tail_pairs.sort_by_key(|&(col_idx, _)| col_idx);
        assert_eq!(
            decoded_tail_pairs,
            vec![
                (3, tail_weight_delta8),
                (19, tail_weight_delta9),
                (47, tail_weight_delta10),
            ]
        );

        let decoded_weights =
            decode_bf16_tensor(&encoded.buf1_u32, Some(buf2_words), &[]).unwrap();
        assert_eq!(decoded_weights, weights);
    }
}

// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Pure-integer (`i128` exact dyadic) `BF16` reference oracle and `L2` isolated-kernel test
//! harnesses (`engine/src/next_gen_runtime/oracle_tests.rs`).
//!
//! Zero `f32`/`f64` accumulators (`Integer-Based Repository Mandate`, `Core Rule 14`). Every
//! inner product is computed in exact dyadic integer arithmetic and rounded via ONE single
//! IEEE-754 `RNE` cast (`round_up = guard & (round_or_sticky | lsb)`).
//!
//! Used by: `cargo test --offline --lib -- --skip backends::cpu next_gen_runtime`.

/// Unpack a raw `BF16` bit pattern (`u16`) into `(sign: bool, exp2: i32, sig: u32)` such that
/// the exact real value is `(-1)^sign * sig * 2^exp2` (for finite values).
/// Returns `None` for `±Inf` and `NaN` (`exp_bits == 0xFF`).
#[inline]
pub fn bf16_to_exact_dyadic(bits: u16) -> Option<(bool, i32, u32)> {
    let sign = (bits >> 15) != 0;
    let exp_bits = ((bits >> 7) & 0xFF) as i32;
    let mant_bits = (bits & 0x7F) as u32;
    if exp_bits == 0xFF {
        return None;
    }
    if exp_bits == 0 {
        if mant_bits == 0 {
            return Some((sign, 0, 0));
        }
        // Subnormal BF16: value = (-1)^sign * mant_bits * 2^(-133).
        return Some((sign, -133, mant_bits));
    }
    // Normal BF16: value = (-1)^sign * (128 + mant_bits) * 2^(exp_bits - 134).
    Some((sign, exp_bits - 134, 128 + mant_bits))
}

/// Round an exact signed dyadic integer `sig * 2^exp2` to the nearest `IEEE-754 BF16` bit pattern
/// using a single `RNE` (round-to-nearest-even) cast (`0` double-rounding, `0` FTZ).
pub fn exact_dyadic_to_bf16_rne(sig: i128, exp2: i32) -> u16 {
    if sig == 0 {
        return 0x0000;
    }
    let sign_bit: u16 = if sig < 0 { 0x8000 } else { 0x0000 };
    let mag: u128 = sig.unsigned_abs();
    let msb: i32 = 127 - (mag.leading_zeros() as i32);
    // Normalized exponent: value = (mag / 2^msb) * 2^(exp2 + msb).
    let unbiased_exp = exp2 + msb;

    // Overflow -> ±Inf (biased_exp >= 255 => unbiased_exp >= 128).
    if unbiased_exp > 127 {
        return sign_bit | 0x7F80;
    }

    // Target shift so that the kept LSB sits at bit 0 of an 8-bit significand (or subnormal).
    let target_lsb_exp = if unbiased_exp >= -126 {
        unbiased_exp - 7
    } else {
        // Subnormal BF16 LSB has weight 2^(-133).
        -133
    };
    let shift = target_lsb_exp - exp2;

    let mut rounded_sig: u128 = if shift <= 0 {
        mag << ((-shift) as u32)
    } else if shift >= 128 {
        0
    } else {
        let s = shift as u32;
        let q = mag >> s;
        let rem = mag & ((1u128 << s) - 1);
        let half = 1u128 << (s - 1);
        let round_up = rem > half || (rem == half && (q & 1) == 1);
        q + u128::from(round_up)
    };

    if rounded_sig == 0 {
        return sign_bit;
    }

    if unbiased_exp < -126 {
        // Subnormal (or rounded up into smallest normal 0x0080).
        if rounded_sig >= 128 {
            return sign_bit | 0x0080;
        }
        return sign_bit | (rounded_sig as u16);
    }

    let mut biased_exp = (unbiased_exp + 127) as u32;
    if rounded_sig >= 256 {
        rounded_sig >>= 1;
        biased_exp += 1;
        if biased_exp >= 255 {
            return sign_bit | 0x7F80;
        }
    }
    let mant = (rounded_sig as u16) & 0x7F;
    sign_bit | ((biased_exp as u16) << 7) | mant
}

/// Exact pure-integer `BF16` dot product `sum_k x[k] * w[k]` (+ optional `bias`) rounded once
/// to `BF16` via `RNE`. Uses an exact arbitrary-alignment `i128` accumulator over the finite
/// exponent range (sufficient for all normal/subnormal BF16 products in `L2` isolated tests).
pub fn exact_bf16_dot_rne(x_bf16: &[u16], w_bf16: &[u16], bias_bf16: Option<u16>) -> u16 {
    assert_eq!(x_bf16.len(), w_bf16.len());
    // Collect exact dyadic products (signed_sig, exp2).
    let mut terms: Vec<(i128, i32)> = Vec::with_capacity(x_bf16.len() + 1);
    for (&xb, &wb) in x_bf16.iter().zip(w_bf16.iter()) {
        let Some((sx, ex, mx)) = bf16_to_exact_dyadic(xb) else {
            return 0x7FC0; // NaN/Inf sentinel
        };
        let Some((sw, ew, mw)) = bf16_to_exact_dyadic(wb) else {
            return 0x7FC0;
        };
        if mx == 0 || mw == 0 {
            continue;
        }
        let prod = (mx as i128) * (mw as i128);
        let signed = if sx ^ sw { -prod } else { prod };
        terms.push((signed, ex + ew));
    }
    if let Some(bb) = bias_bf16 {
        if let Some((sb, eb, mb)) = bf16_to_exact_dyadic(bb) {
            if mb != 0 {
                let signed = if sb { -(mb as i128) } else { mb as i128 };
                terms.push((signed, eb));
            }
        }
    }
    if terms.is_empty() {
        return 0x0000;
    }

    // Sort descending by exponent so sticky-bit accumulation mirrors exact real sum with 0 loss.
    let min_exp = terms.iter().map(|&(_, e)| e).min().unwrap();
    let max_exp = terms.iter().map(|&(_, e)| e).max().unwrap();

    if max_exp - min_exp <= 96 {
        // Fits directly inside i128 with zero shifting loss!
        let mut acc: i128 = 0;
        for (s, e) in terms {
            acc += s << ((e - min_exp) as u32);
        }
        return exact_dyadic_to_bf16_rne(acc, min_exp);
    }

    // Wide exponent span: track exact sum in fixed-window high-precision integer anchored at
    // (max_exp - 96) with exact sticky bit for any lower tail.
    let anchor_exp = max_exp - 96;
    let mut acc: i128 = 0;
    let mut tail_pos = false;
    let mut tail_neg = false;
    for (s, e) in terms {
        if e >= anchor_exp {
            acc += s << ((e - anchor_exp) as u32);
        } else {
            // Exact tail contribution is strictly smaller than 2^(anchor_exp).
            if s > 0 {
                tail_pos = true;
            } else if s < 0 {
                tail_neg = true;
            }
        }
    }
    // Fold sticky sign into LSB of (acc << 2) at (anchor_exp - 2).
    let mut wide = acc << 2;
    if tail_pos && !tail_neg {
        wide += 1;
    } else if tail_neg && !tail_pos {
        wide -= 1;
    }
    exact_dyadic_to_bf16_rne(wide, anchor_exp - 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bf16_exact_dyadic_round_trip_all_65536() {
        for raw in 0u32..65536u32 {
            let bits = raw as u16;
            if let Some((sign, exp2, sig)) = bf16_to_exact_dyadic(bits) {
                if sig == 0 {
                    // +0.0 / -0.0
                    assert_eq!(exact_dyadic_to_bf16_rne(0, 0), 0x0000);
                } else {
                    let signed = if sign { -(sig as i128) } else { sig as i128 };
                    let rt = exact_dyadic_to_bf16_rne(signed, exp2);
                    assert_eq!(rt, bits, "BF16 round-trip failed for 0x{bits:04X}");
                }
            }
        }
    }

    #[test]
    fn test_exact_bf16_dot_rne_halfway_tie_to_even() {
        // 1.0 * 1.0 + 1.0 * 2^-8 = 1.00390625 -> exact halfway between 1.0 (0x3F80, even) and 1.0078125 (0x3F81, odd).
        // RNE must tie to even (0x3F80)!
        let one: u16 = 0x3F80;
        let eps_half: u16 = 0x3B80; // 2^-8
        assert_eq!(exact_bf16_dot_rne(&[one, one], &[one, eps_half], None), 0x3F80);

        // 1.0078125 (0x3F81, odd) + 2^-8 -> exact halfway between 0x3F81 (odd) and 0x3F82 (even) -> rounds UP to 0x3F82!
        let one_plus_ulp: u16 = 0x3F81;
        assert_eq!(
            exact_bf16_dot_rne(&[one, one], &[one_plus_ulp, eps_half], None),
            0x3F82
        );
    }

    /// L2 Isolated GPU Kernel Test: `spec_verify_and_kv_rollback.comp` vs pure-integer CPU oracle
    /// across `K = 6` (`(a*341+4)>>3`), low-acceptance cooldown, and probe recovery.
    /// Runs automatically whenever `gpu_vulkan/next_gen/bf16/bin/spec_verify_and_kv_rollback.spv` exists.
    #[test]
    fn test_l2_gpu_spec_verify_and_kv_rollback_exact() {
        use crate::next_gen_runtime::abi::SpecControlState;
        use crate::next_gen_runtime::speculative_burst::{
            record_spec_verify_and_kv_rollback, SpecControlBuffers,
        };
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};

        let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
        if !spv_dir.join("spec_verify_and_kv_rollback.spv").is_file() {
            return;
        }
        let ctx = NextGenVulkanContext::new().expect("Vulkan context init");
        let mut spec_bufs = SpecControlBuffers::allocate(&ctx, 64).expect("alloc spec bufs");

        let mut cpu_state = SpecControlState::new_after_prefill(16, 42, 15);
        for i in 1..=15 {
            cpu_state.draft_tokens[i] = 100 + i as u32;
        }
        spec_bufs.initialize(&ctx, &cpu_state).expect("init spec");

        // Verify a=13 accepted out of K=15 (tests exact `(13*273+8)>>4 == 222` and 96 B SpecControlState).
        let mut verify_tokens = [0u32; 16];
        for i in 0..13 {
            verify_tokens[i] = 101 + i as u32;
        }
        verify_tokens[13] = 999;
        verify_tokens[14] = 888;
        verify_tokens[15] = 777;
        let verify_dev = ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&verify_tokens))
            .expect("upload verify_argmax");

        let mut rec = ctx.begin_recording(true).expect("begin");
        record_spec_verify_and_kv_rollback(
            &ctx,
            &mut rec,
            BufferBinding::whole(&verify_dev),
            &spec_bufs,
            15,
            2,
        )
        .expect("record spec_verify");
        let graph = rec.finish().expect("finish");
        ctx.submit_and_wait(&graph).expect("submit");

        let gpu_state = spec_bufs.read_shadow().expect("read shadow");
        let gpu_ring = spec_bufs
            .download_output_tokens(&ctx, gpu_state.generated_count)
            .expect("download ring");

        let mut cpu_ring = Vec::new();
        cpu_state.step_verify_and_kv_rollback(&verify_tokens, 2, &mut cpu_ring);

        assert_eq!(gpu_state, cpu_state, "GPU SpecControlState diverged from CPU oracle");
        assert_eq!(gpu_ring, cpu_ring, "GPU output_token_ring diverged from CPU oracle");
    }

    /// L2 Isolated GPU Kernel Test: `gemv_bf16_passthrough.comp` (`S=1` AND `S=4` Split-K +
    /// `splitk_reduce_sticky_i64.comp`) vs exact `i128` dyadic `RNE` oracle on ragged `M=17, K=1030`.
    #[test]
    fn test_l2_gpu_gemv_bf16_passthrough_and_splitk_exact() {
        use crate::next_gen_runtime::abi::{FormatId, NextGenDtype};
        use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
        use crate::next_gen_runtime::dispatch_matrix::{record_linear_bf16, MatrixDispatchScratch};
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
        use std::sync::Arc;

        let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
        if !spv_dir.join("gemv_bf16_passthrough.spv").is_file()
            || !spv_dir.join("splitk_reduce_sticky_i64.spv").is_file()
        {
            return;
        }
        let ctx = NextGenVulkanContext::new().expect("Vulkan context init");
        let m: usize = 17;
        let k: usize = 1030; // Ragged K >= 1024 triggers Split-K S=4..16!
        let row_stride_u16 = (k + 1) & !1;

        // Deterministic BF16 weights & activations including subnormals, -0.0, and opposite signs.
        let mut w_bf16 = vec![0u16; m * row_stride_u16];
        let mut x_bf16 = vec![0u16; row_stride_u16];
        for col in 0..k {
            let exp = 124u16 + ((col * 7) % 7) as u16;
            let mant = ((col * 31 + 13) & 0x7F) as u16;
            let sign = if (col % 3) == 0 { 0x8000u16 } else { 0u16 };
            x_bf16[col] = if col == 5 {
                0x8000 // -0.0
            } else if col == 11 {
                0x0007 // subnormal
            } else {
                sign | (exp << 7) | mant
            };
        }
        for row in 0..m {
            for col in 0..k {
                let exp = 122u16 + (((row * 13 + col * 5) % 9) as u16);
                let mant = ((row * 19 + col * 17) & 0x7F) as u16;
                let sign = if ((row + col) & 1) != 0 { 0x8000u16 } else { 0u16 };
                w_bf16[row * row_stride_u16 + col] = sign | (exp << 7) | mant;
            }
        }

        let w_dev = Arc::new(
            ctx.alloc_and_upload_device(bytemuck::cast_slice(&w_bf16))
                .expect("upload W"),
        );
        let x_dev = ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&x_bf16))
            .expect("upload X");
        let out_dev = ctx
            .allocator
            .alloc_device_buffer(m.div_ceil(2) * 4)
            .expect("alloc out");

        let weight = LoadedNextGenWeight {
            logical_name: "test.passthrough".to_string(),
            format_id: FormatId::Passthrough,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![m, k],
            buf1_header: None,
            buf2_header: None,
            weight_buf1: w_dev,
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        };

        let mut scratch = MatrixDispatchScratch::allocate(&ctx, 1, k as u32, m as u32)
            .expect("alloc scratch");
        let mut rec = ctx.begin_recording(true).expect("begin");
        record_linear_bf16(
            &ctx,
            &mut rec,
            &mut scratch,
            &weight,
            BufferBinding::whole(&x_dev),
            None,
            BufferBinding::whole(&out_dev),
            1,
            false,
            NextGenDtype::Bf16,
        )
        .expect("record linear");
        let graph = rec.finish().expect("finish");
        ctx.submit_and_wait(&graph).expect("submit");

        let raw_out = ctx
            .download_from_device(&out_dev, 0, m.div_ceil(2) * 4)
            .expect("download out");
        let gpu_bf16: &[u16] = bytemuck::cast_slice(&raw_out);

        for row in 0..m {
            let expected = exact_bf16_dot_rne(
                &x_bf16[..k],
                &w_bf16[row * row_stride_u16..row * row_stride_u16 + k],
                None,
            );
            assert_eq!(
                gpu_bf16[row], expected,
                "BF16 passthrough Split-K mismatch at row={row}: gpu=0x{:04X}, oracle=0x{:04X}",
                gpu_bf16[row], expected
            );
        }
    }

    /// Cross-track L2 GPU Exactness Test: `@builder-1` `encode_bf16_tensor` -> `@builder-3`
    /// `record_embed_gather_bf16` -> `@builder-2` `embed_gather.comp` on RDNA 4 `gfx1201`.
    /// Verifies `100%` bit-exact gather on ragged `M=17, K=70` with `-0.0`, subnormals, `e=254+sh=-2`,
    /// `±Inf`, `NaN`, `column_shift_i8`, and `aux_word_offset = 7` (`SpecControlState.draft_tokens`).
    #[test]
    fn test_l2_gpu_embed_gather_codec_exact() {
        use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
        use crate::next_gen_codec::binary_format::{
            pack_column_shifts_i8, FormatId as CodecFormatId,
        };
        use crate::next_gen_runtime::abi::{
            Buffer1Header, Buffer2Header, FormatId, SpecControlState,
        };
        use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
        use crate::next_gen_runtime::embed_and_lm_head::record_embed_gather_bf16;
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
        use std::sync::Arc;

        let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
        if !spv_dir.join("embed_gather.spv").is_file() {
            return;
        }
        let ctx = NextGenVulkanContext::new().expect("Vulkan context init");
        let m: usize = 17;
        let k: usize = 70;
        let k_pad = k.div_ceil(64) * 64;

        let corners: [u16; 10] = [
            0x0000, 0x8000, 0x0001, 0x807F, 0x0080, 0x7F00, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0,
        ];
        let mut weights = vec![0u16; m * k];
        for r in 0..m {
            for c in 0..k {
                if r == 0 && c < corners.len() {
                    weights[r * k + c] = corners[c];
                } else {
                    let exp = 122u16 + (((r * 11 + c * 7) % 6) as u16);
                    let mant = ((r * 23 + c * 17) & 0x7F) as u16;
                    let sign = if ((r + c) & 1) != 0 { 0x8000u16 } else { 0u16 };
                    weights[r * k + c] = sign | (exp << 7) | mant;
                }
            }
        }
        let shifts: Vec<i8> = (0..k).map(|c| ((c % 9) as i8) - 2).collect();
        let packed_sh = pack_column_shifts_i8(&shifts, k_pad);
        let sh_dev = Arc::new(
            ctx.alloc_and_upload_device(bytemuck::cast_slice(&packed_sh))
                .expect("upload shifts"),
        );

        let mut spec_state = SpecControlState::new_after_prefill(8, 0, 2);
        spec_state.draft_tokens[0] = 0; // adversarial corners row
        spec_state.draft_tokens[1] = 16; // last ragged row
        spec_state.draft_tokens[2] = 7;
        let spec_dev = ctx
            .alloc_and_upload_device(bytemuck::bytes_of(&spec_state))
            .expect("upload spec_state");

        for (codec_fmt, rt_fmt, is_8bit) in [
            (
                CodecFormatId::Bf16ChainedPopcount12OctSplitDraft,
                FormatId::Bf16ChainedPopcount12OctSplitDraft,
                false,
            ),
            (
                CodecFormatId::Bf16ChainedPopcount12OctDirect,
                FormatId::Bf16ChainedPopcount12OctDirect,
                true,
            ),
        ] {
            let opts = Bf16EncodeOptions {
                format_id: codec_fmt,
                has_o1_row_offsets: true,
                plane_a_is_8bit: is_8bit,
                emit_funnel_norms: is_8bit,
                has_column_shift: true,
            };
            let enc = encode_bf16_tensor(&weights, 1, m, k, &shifts, opts).expect("encode");
            let b1_bytes: &[u8] = bytemuck::cast_slice(&enc.buf1_u32);
            let b1_hdr = Buffer1Header::parse_bytes(b1_bytes).expect("parse b1");
            let w1_dev = Arc::new(ctx.alloc_and_upload_device(b1_bytes).expect("upload b1"));
            let (b2_hdr, w2_dev) = if let Some(ref b2_u32) = enc.buf2_u32 {
                let b2_bytes: &[u8] = bytemuck::cast_slice(b2_u32);
                (
                    Some(Buffer2Header::parse_bytes(b2_bytes).expect("parse b2")),
                    Some(Arc::new(ctx.alloc_and_upload_device(b2_bytes).expect("upload b2"))),
                )
            } else {
                (None, None)
            };

            let weight = LoadedNextGenWeight {
                logical_name: "test.embed".to_string(),
                format_id: rt_fmt,
                orig_dtype: "BF16".to_string(),
                orig_shape: vec![m, k],
                buf1_header: Some(b1_hdr),
                buf2_header: b2_hdr,
                weight_buf1: w1_dev,
                weight_buf2: w2_dev,
                column_shift_buf: Some(Arc::clone(&sh_dev)),
                paired_perm_group: None,
            };

            let n: usize = 3;
            let row_stride_u16 = (k + 1) & !1;
            let out_dev = ctx
                .allocator
                .alloc_device_buffer(n * row_stride_u16 * 2)
                .expect("alloc out");

            let mut rec = ctx.begin_recording(true).expect("begin");
            record_embed_gather_bf16(
                &ctx,
                &mut rec,
                &weight,
                BufferBinding::whole(&spec_dev),
                7, // SpecControlState.draft_tokens[0..2]
                BufferBinding::whole(&out_dev),
                n as u32,
            )
            .expect("record embed_gather");
            let graph = rec.finish().expect("finish");
            ctx.submit_and_wait(&graph).expect("submit");

            let raw_out = ctx
                .download_from_device(&out_dev, 0, n * row_stride_u16 * 2)
                .expect("download out");
            let gpu_bf16: &[u16] = bytemuck::cast_slice(&raw_out);

            for t in 0..n {
                let row = spec_state.draft_tokens[t] as usize;
                for c in 0..k {
                    let got = gpu_bf16[t * row_stride_u16 + c];
                    let exp = weights[row * k + c];
                    assert_eq!(
                        got, exp,
                        "embed_gather mismatch fmt={rt_fmt:?} tok={t} row={row} col={c}: gpu=0x{got:04X}, expected=0x{exp:04X}"
                    );
                }
            }
        }
    }

    /// Cross-track L2 GPU Exactness Test: `@builder-1` `encode_bf16_tensor` (`Format 1` & `Format 2`,
    /// with `column_shift_i8` & `Row-CSR`) -> `@builder-2` `act_preslice_bf16` + `gemv_bf16_full` +
    /// `splitk_reduce_sticky_i64` -> `@builder-3` exact `i128` dyadic `RNE` oracle on ragged `M=17, K=1030`.
    #[test]
    fn test_l2_gpu_gemv_bf16_full_codec_splitk_exact() {
        use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
        use crate::next_gen_codec::binary_format::{
            pack_column_shifts_i8, FormatId as CodecFormatId,
        };
        use crate::next_gen_runtime::abi::{Buffer1Header, Buffer2Header, FormatId, NextGenDtype};
        use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
        use crate::next_gen_runtime::dispatch_matrix::{record_linear_bf16, MatrixDispatchScratch};
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
        use std::sync::Arc;

        let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
        if !spv_dir.join("act_preslice_bf16.spv").is_file()
            || !spv_dir.join("gemv_bf16_full.spv").is_file()
            || !spv_dir.join("splitk_reduce_sticky_i64.spv").is_file()
        {
            return;
        }
        let ctx = NextGenVulkanContext::new().expect("Vulkan context init");
        let m: usize = 17;
        let k: usize = 1030; // Ragged K >= 1024 triggers Split-K!
        let k_pad = k.div_ceil(64) * 64;
        let row_stride_u16 = (k + 1) & !1;

        let mut x_bf16 = vec![0u16; row_stride_u16];
        for col in 0..k {
            let exp = 124u16 + ((col * 7) % 7) as u16;
            let mant = ((col * 31 + 13) & 0x7F) as u16;
            let sign = if (col % 3) == 0 { 0x8000u16 } else { 0u16 };
            x_bf16[col] = if col == 5 {
                0x8000 // -0.0
            } else if col == 11 {
                0x0007 // subnormal (exercises cold_mask64!)
            } else {
                sign | (exp << 7) | mant
            };
        }
        let mut weights = vec![0u16; m * k];
        for r in 0..m {
            for c in 0..k {
                let exp = if (r + c) % 97 == 0 {
                    108u16 // deep octave -> Row-CSR outlier!
                } else {
                    122u16 + (((r * 13 + c * 5) % 6) as u16)
                };
                let mant = ((r * 19 + c * 17) & 0x7F) as u16;
                let sign = if ((r + c) & 1) != 0 { 0x8000u16 } else { 0u16 };
                weights[r * k + c] = if r == 3 && c == 19 {
                    0x0005 // weight subnormal -> Row-CSR!
                } else {
                    sign | (exp << 7) | mant
                };
            }
        }
        let shifts: Vec<i8> = (0..k).map(|c| ((c % 7) as i8) - 2).collect();
        let packed_sh = pack_column_shifts_i8(&shifts, k_pad);
        let sh_dev = Arc::new(
            ctx.alloc_and_upload_device(bytemuck::cast_slice(&packed_sh))
                .expect("upload shifts"),
        );
        let x_dev = ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&x_bf16))
            .expect("upload X");

        for (codec_fmt, rt_fmt) in [
            (
                CodecFormatId::Bf16ChainedPopcount12OctSplitDraft,
                FormatId::Bf16ChainedPopcount12OctSplitDraft,
            ),
            (
                CodecFormatId::Bf16ChainedPopcount12OctDirect,
                FormatId::Bf16ChainedPopcount12OctDirect,
            ),
        ] {
            let opts = Bf16EncodeOptions {
                format_id: codec_fmt,
                has_o1_row_offsets: false,
                plane_a_is_8bit: false,
                emit_funnel_norms: false,
                has_column_shift: true,
            };
            let enc = encode_bf16_tensor(&weights, 1, m, k, &shifts, opts).expect("encode");
            let b1_bytes: &[u8] = bytemuck::cast_slice(&enc.buf1_u32);
            let b1_hdr = Buffer1Header::parse_bytes(b1_bytes).expect("parse b1");
            let w1_dev = Arc::new(ctx.alloc_and_upload_device(b1_bytes).expect("upload b1"));
            let (b2_hdr, w2_dev) = if let Some(ref b2_u32) = enc.buf2_u32 {
                let b2_bytes: &[u8] = bytemuck::cast_slice(b2_u32);
                (
                    Some(Buffer2Header::parse_bytes(b2_bytes).expect("parse b2")),
                    Some(Arc::new(ctx.alloc_and_upload_device(b2_bytes).expect("upload b2"))),
                )
            } else {
                (None, None)
            };

            let weight = LoadedNextGenWeight {
                logical_name: "test.gemv_full".to_string(),
                format_id: rt_fmt,
                orig_dtype: "BF16".to_string(),
                orig_shape: vec![m, k],
                buf1_header: Some(b1_hdr),
                buf2_header: b2_hdr,
                weight_buf1: w1_dev,
                weight_buf2: w2_dev,
                column_shift_buf: Some(Arc::clone(&sh_dev)),
                paired_perm_group: None,
            };

            let out_dev = ctx
                .allocator
                .alloc_device_buffer(m.div_ceil(2) * 4)
                .expect("alloc out");
            let mut scratch = MatrixDispatchScratch::allocate(&ctx, 1, k as u32, m as u32)
                .expect("alloc scratch");
            let mut rec = ctx.begin_recording(true).expect("begin");
            record_linear_bf16(
                &ctx,
                &mut rec,
                &mut scratch,
                &weight,
                BufferBinding::whole(&x_dev),
                None,
                BufferBinding::whole(&out_dev),
                1,
                false,
                NextGenDtype::Bf16,
            )
            .expect("record linear");
            let graph = rec.finish().expect("finish");
            ctx.submit_and_wait(&graph).expect("submit");

            let raw_out = ctx
                .download_from_device(&out_dev, 0, m.div_ceil(2) * 4)
                .expect("download out");
            let gpu_bf16: &[u16] = bytemuck::cast_slice(&raw_out);

            for row in 0..m {
                let expected =
                    exact_bf16_dot_rne(&x_bf16[..k], &weights[row * k..(row + 1) * k], None);
                assert_eq!(
                    gpu_bf16[row], expected,
                    "gemv_bf16_full Split-K mismatch fmt={rt_fmt:?} row={row}: gpu=0x{:04X}, oracle=0x{:04X}",
                    gpu_bf16[row], expected
                );
            }
        }
    }

    /// Cross-track L2 GPU Exactness Test: `gemm_bf16_karatsuba_coop.comp` at `N=5` (Mode-A Verify
    /// `K=4`) and `N=35` (multi-tile Prefill) on ragged `M=17, K=130` with `column_shift_i8` and
    /// `Row-CSR` outliers vs exact `i128` dyadic `RNE` oracle.
    #[test]
    fn test_l2_gpu_gemm_bf16_karatsuba_coop_exact() {
        use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
        use crate::next_gen_codec::binary_format::{
            pack_column_shifts_i8, FormatId as CodecFormatId,
        };
        use crate::next_gen_runtime::abi::{Buffer1Header, Buffer2Header, FormatId, NextGenDtype};
        use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
        use crate::next_gen_runtime::dispatch_matrix::{record_linear_bf16, MatrixDispatchScratch};
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
        use std::sync::Arc;

        let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
        if !spv_dir.join("gemm_bf16_karatsuba_coop.spv").is_file() {
            return;
        }
        let ctx = NextGenVulkanContext::new().expect("Vulkan context init");
        let m: usize = 17;
        let k: usize = 130;
        let k_pad = k.div_ceil(64) * 64;
        let x_stride_u16 = (k + 1) & !1;
        let out_stride_u16 = (m + 1) & !1;

        let mut weights = vec![0u16; m * k];
        for r in 0..m {
            for c in 0..k {
                let exp = if (r * 7 + c) % 41 == 0 {
                    109u16
                } else {
                    122u16 + (((r * 13 + c * 5) % 6) as u16)
                };
                let mant = ((r * 19 + c * 17) & 0x7F) as u16;
                let sign = if ((r + c) & 1) != 0 { 0x8000u16 } else { 0u16 };
                weights[r * k + c] = sign | (exp << 7) | mant;
            }
        }
        let shifts: Vec<i8> = (0..k).map(|c| ((c % 5) as i8) - 1).collect();
        let packed_sh = pack_column_shifts_i8(&shifts, k_pad);
        let sh_dev = Arc::new(
            ctx.alloc_and_upload_device(bytemuck::cast_slice(&packed_sh))
                .expect("upload shifts"),
        );

        let opts = Bf16EncodeOptions {
            format_id: CodecFormatId::Bf16ChainedPopcount12OctSplitDraft,
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift: true,
        };
        let enc = encode_bf16_tensor(&weights, 1, m, k, &shifts, opts).expect("encode");
        let b1_bytes: &[u8] = bytemuck::cast_slice(&enc.buf1_u32);
        let b1_hdr = Buffer1Header::parse_bytes(b1_bytes).expect("parse b1");
        let w1_dev = Arc::new(ctx.alloc_and_upload_device(b1_bytes).expect("upload b1"));
        let b2_u32 = enc.buf2_u32.as_ref().expect("mode_a buf2");
        let b2_bytes: &[u8] = bytemuck::cast_slice(b2_u32);
        let b2_hdr = Buffer2Header::parse_bytes(b2_bytes).expect("parse b2");
        let w2_dev = Arc::new(ctx.alloc_and_upload_device(b2_bytes).expect("upload b2"));

        let weight = LoadedNextGenWeight {
            logical_name: "test.gemm_coop".to_string(),
            format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![m, k],
            buf1_header: Some(b1_hdr),
            buf2_header: Some(b2_hdr),
            weight_buf1: w1_dev,
            weight_buf2: Some(w2_dev),
            column_shift_buf: Some(sh_dev),
            paired_perm_group: None,
        };

        for &n in &[3usize, 5usize, 16usize, 35usize, 178usize] {
            let mut x_bf16 = vec![0u16; n * x_stride_u16];
            for t in 0..n {
                for c in 0..k {
                    let exp = 123u16 + (((t * 3 + c * 7) % 6) as u16);
                    let mant = ((t * 11 + c * 29) & 0x7F) as u16;
                    let sign = if ((t + c) % 3) == 0 { 0x8000u16 } else { 0u16 };
                    x_bf16[t * x_stride_u16 + c] = sign | (exp << 7) | mant;
                }
            }
            let x_dev = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&x_bf16))
                .expect("upload X");
            let out_dev = ctx
                .allocator
                .alloc_device_buffer(n * out_stride_u16 * 2)
                .expect("alloc out");
            let mut scratch = MatrixDispatchScratch::allocate(&ctx, n as u32, k as u32, m as u32)
                .expect("alloc scratch");

            let mut rec = ctx.begin_recording(true).expect("begin");
            record_linear_bf16(
                &ctx,
                &mut rec,
                &mut scratch,
                &weight,
                BufferBinding::whole(&x_dev),
                None,
                BufferBinding::whole(&out_dev),
                n as u32,
                false,
                NextGenDtype::Bf16,
            )
            .expect("record coop gemm");
            let graph = rec.finish().expect("finish");
            ctx.submit_and_wait(&graph).expect("submit");

            let raw_out = ctx
                .download_from_device(&out_dev, 0, n * out_stride_u16 * 2)
                .expect("download out");
            let gpu_bf16: &[u16] = bytemuck::cast_slice(&raw_out);

            for t in 0..n {
                let x_row = &x_bf16[t * x_stride_u16..t * x_stride_u16 + k];
                for r in 0..m {
                    let expected = exact_bf16_dot_rne(x_row, &weights[r * k..(r + 1) * k], None);
                    let got = gpu_bf16[t * out_stride_u16 + r];
                    assert_eq!(
                        got, expected,
                        "gemm_bf16_karatsuba_coop mismatch N={n} tok={t} row={r}: gpu=0x{got:04X}, oracle=0x{expected:04X}"
                    );
                }
            }
        }
    }

    /// Cross-track L2 GPU Exactness Test: `moe_gemm_3d_bf16.comp` on a `3D [E=4, M=17, K=130]`
    /// MoE slab encoded via `@builder-1` `encode_bf16_tensor` vs exact `i128` dyadic `RNE` oracle.
    #[test]
    fn test_l2_gpu_moe_gemm_3d_bf16_exact() {
        use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
        use crate::next_gen_codec::binary_format::FormatId as CodecFormatId;
        use crate::next_gen_runtime::abi::{Buffer1Header, FormatId, NextGenDtype};
        use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
        use crate::next_gen_runtime::dispatch_matrix::{record_moe_3d_bf16, MatrixDispatchScratch};
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
        use std::sync::Arc;

        let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
        if !spv_dir.join("moe_gemm_3d_bf16.spv").is_file() {
            return;
        }
        let ctx = NextGenVulkanContext::new().expect("Vulkan context init");
        let e_cnt: usize = 4;
        let m: usize = 17;
        let k: usize = 130;
        let x_stride_u16 = (k + 1) & !1;
        let out_stride_u16 = (m + 1) & !1;

        let mut weights = vec![0u16; e_cnt * m * k];
        for e in 0..e_cnt {
            for r in 0..m {
                for c in 0..k {
                    let exp = 122u16 + (((e * 3 + r * 11 + c * 5) % 6) as u16);
                    let mant = ((e * 17 + r * 19 + c * 13) & 0x7F) as u16;
                    let sign = if ((e + r + c) & 1) != 0 { 0x8000u16 } else { 0u16 };
                    weights[(e * m + r) * k + c] = sign | (exp << 7) | mant;
                }
            }
        }
        // Test BOTH Format 2 (`6+4`) AND Format 4 (`SWAR 4-Lane`) across BOTH `N = 1` GEMV
        // (`moe_gemm_3d_bf16` / `gemv_bf16_format4_swar`) AND batched `N = 4` `CoopMat`
        // (`moe_group_routes_bf16` + `moe_gemm_3d_bf16_coop`)!
        for (codec_fmt, rt_fmt, tag) in [
            (
                CodecFormatId::Bf16ChainedPopcount12OctDirect,
                FormatId::Bf16ChainedPopcount12OctDirect,
                "fmt2_6p4",
            ),
            (
                CodecFormatId::Bf16Swar4Lane12OctDirect,
                FormatId::Bf16Swar4Lane12OctDirect,
                "fmt4_swar",
            ),
        ] {
            let opts = Bf16EncodeOptions {
                format_id: codec_fmt,
                has_o1_row_offsets: false,
                plane_a_is_8bit: false,
                emit_funnel_norms: false,
                has_column_shift: false,
            };
            let enc = encode_bf16_tensor(&weights, e_cnt, m, k, &[], opts).expect("encode 3d moe");
            let b1_bytes: &[u8] = bytemuck::cast_slice(&enc.buf1_u32);
            let b1_hdr = Buffer1Header::parse_bytes(b1_bytes).expect("parse b1");
            let w1_dev = Arc::new(ctx.alloc_and_upload_device(b1_bytes).expect("upload b1"));

            let weight_slab = LoadedNextGenWeight {
                logical_name: format!("test.moe_3d.{tag}"),
                format_id: rt_fmt,
                orig_dtype: "BF16".to_string(),
                orig_shape: vec![e_cnt, m, k],
                buf1_header: Some(b1_hdr),
                buf2_header: None,
                weight_buf1: w1_dev,
                weight_buf2: None,
                column_shift_buf: None,
                paired_perm_group: None,
            };

            let cases: &[(usize, &[(u32, u32)], &str)] = &[
                (1, &[(0, 2), (0, 0)], "n1_gemv"),
                (
                    4,
                    &[(0, 2), (0, 0), (1, 2), (1, 3), (2, 0), (2, 2), (3, 1), (3, 2)],
                    "n4_coop",
                ),
            ];
            for &(n_toks, assignments, mode_tag) in cases {
                let aux_words: Vec<u32> = assignments.iter().flat_map(|&(t, e)| [t, e]).collect();
                let mut x_bf16 = vec![0u16; n_toks * x_stride_u16];
                for t in 0..n_toks {
                    for c in 0..k {
                        let exp = 123u16 + (((t * 5 + c * 7) % 5) as u16);
                        let mant = ((t * 23 + c * 31) & 0x7F) as u16;
                        x_bf16[t * x_stride_u16 + c] = (exp << 7) | mant;
                    }
                }
                let x_dev = ctx
                    .alloc_and_upload_device(bytemuck::cast_slice(&x_bf16))
                    .expect("upload X");
                let aux_dev = ctx
                    .alloc_and_upload_device(bytemuck::cast_slice(&aux_words))
                    .expect("upload aux");
                let out_dev = ctx
                    .allocator
                    .alloc_device_buffer(assignments.len() * out_stride_u16 * 2)
                    .expect("alloc out");
                let mut scratch = MatrixDispatchScratch::allocate(
                    &ctx,
                    assignments.len() as u32,
                    k as u32,
                    m as u32,
                )
                .expect("alloc scratch");

                let mut rec = ctx.begin_recording(true).expect("begin");
                record_moe_3d_bf16(
                    &ctx,
                    &mut rec,
                    &mut scratch,
                    &weight_slab,
                    BufferBinding::whole(&x_dev),
                    BufferBinding::whole(&aux_dev),
                    0,
                    BufferBinding::whole(&out_dev),
                    n_toks as u32,
                    assignments.len() as u32,
                    NextGenDtype::Bf16,
                )
                .expect("record moe 3d");
                let graph = rec.finish().expect("finish");
                ctx.submit_and_wait(&graph).expect("submit");

                let raw_out = ctx
                    .download_from_device(&out_dev, 0, assignments.len() * out_stride_u16 * 2)
                    .expect("download out");
                let gpu_bf16: &[u16] = bytemuck::cast_slice(&raw_out);

                for (a_idx, &(tok, exp_id)) in assignments.iter().enumerate() {
                    let x_row =
                        &x_bf16[(tok as usize) * x_stride_u16..(tok as usize) * x_stride_u16 + k];
                    for r in 0..m {
                        let w_off = ((exp_id as usize) * m + r) * k;
                        let expected = exact_bf16_dot_rne(x_row, &weights[w_off..w_off + k], None);
                        let got = gpu_bf16[a_idx * out_stride_u16 + r];
                        assert_eq!(
                            got, expected,
                            "moe_3d {tag}/{mode_tag} mismatch assign={a_idx} tok={tok} exp={exp_id} row={r}: gpu=0x{got:04X}, oracle=0x{expected:04X}"
                        );
                    }
                }
            }
        }
    }

    /// Cross-track L2 GPU Exactness Test: `moe_combine_sticky_i64.comp` (`top_k=8` + optional
    /// `shared_expert`) vs exact `i128` dyadic `RNE` oracle on ragged `hidden_size=131`.
    #[test]
    fn test_l2_gpu_moe_combine_sticky_i64_exact() {
        use crate::next_gen_runtime::dispatch_matrix::record_moe_combine_sticky_i64;
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};

        let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
        if !spv_dir.join("moe_combine_sticky_i64.spv").is_file() {
            return;
        }
        let ctx = NextGenVulkanContext::new().expect("Vulkan context init");
        let n_toks: usize = 2;
        let hidden: usize = 131; // ragged odd!
        let stride_u16 = (hidden + 1) & !1;
        let top_k: usize = 8;

        let mut exp_out = vec![0u16; n_toks * top_k * stride_u16];
        let mut shared = vec![0u16; n_toks * stride_u16];
        let mut router_w = vec![0u16; n_toks * top_k];
        for t in 0..n_toks {
            for k in 0..top_k {
                router_w[t * top_k + k] = (124u16 + ((t + k) % 3) as u16) << 7 | ((k * 13) as u16 & 0x7F);
                for c in 0..hidden {
                    let exp = 123u16 + (((t + k + c) % 5) as u16);
                    let mant = ((k * 17 + c * 7) & 0x7F) as u16;
                    let sign = if ((k + c) & 1) != 0 { 0x8000u16 } else { 0u16 };
                    exp_out[(t * top_k + k) * stride_u16 + c] = sign | (exp << 7) | mant;
                }
            }
            for c in 0..hidden {
                shared[t * stride_u16 + c] = (125u16 << 7) | ((c * 11) as u16 & 0x7F);
            }
        }

        let exp_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&exp_out)).expect("exp");
        let sh_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&shared)).expect("shared");
        let rw_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&router_w)).expect("rw");
        let out_dev = ctx
            .allocator
            .alloc_device_buffer(n_toks * stride_u16 * 2)
            .expect("out");

        let mut rec = ctx.begin_recording(true).expect("begin");
        record_moe_combine_sticky_i64(
            &ctx,
            &mut rec,
            BufferBinding::whole(&exp_dev),
            Some(BufferBinding::whole(&sh_dev)),
            BufferBinding::whole(&rw_dev),
            BufferBinding::whole(&out_dev),
            n_toks as u32,
            hidden as u32,
            top_k as u32,
        )
        .expect("record moe_combine");
        let graph = rec.finish().expect("finish");
        ctx.submit_and_wait(&graph).expect("submit");

        let raw_out = ctx
            .download_from_device(&out_dev, 0, n_toks * stride_u16 * 2)
            .expect("download");
        let gpu_bf16: &[u16] = bytemuck::cast_slice(&raw_out);

        for t in 0..n_toks {
            for c in 0..hidden {
                let mut xs = Vec::with_capacity(top_k);
                let mut ws = Vec::with_capacity(top_k);
                for k in 0..top_k {
                    xs.push(exp_out[(t * top_k + k) * stride_u16 + c]);
                    ws.push(router_w[t * top_k + k]);
                }
                let expected = exact_bf16_dot_rne(&xs, &ws, Some(shared[t * stride_u16 + c]));
                let got = gpu_bf16[t * stride_u16 + c];
                assert_eq!(
                    got, expected,
                    "moe_combine_sticky_i64 mismatch tok={t} col={c}: gpu=0x{got:04X}, oracle=0x{expected:04X}"
                );
            }
        }
    }

    /// Cross-track L2 GPU Exactness Test: `ExactFunnel` 4-step `lm_head` (`act_preslice_bf16`
    /// -> `gemv_bf16_draft` -> `funnel_pass2_filter` -> `funnel_pass3_survivors`) verifying that the
    /// exact argmax row survives Phase 2 (`0` false negatives) and its Pass-3 logit matches exact
    /// `i128` dyadic `RNE`!
    #[test]
    fn test_l2_gpu_exact_funnel_4step_exact() {
        use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
        use crate::next_gen_codec::binary_format::FormatId as CodecFormatId;
        use crate::next_gen_runtime::abi::{Buffer1Header, FormatId};
        use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
        use crate::next_gen_runtime::dispatch_matrix::MatrixDispatchScratch;
        use crate::next_gen_runtime::embed_and_lm_head::{
            record_lm_head_exact_funnel_bf16, ExactFunnelScratch,
        };
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
        use std::sync::Arc;

        let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
        if !spv_dir.join("act_preslice_bf16.spv").is_file()
            || !spv_dir.join("gemv_bf16_draft.spv").is_file()
            || !spv_dir.join("funnel_pass2_filter.spv").is_file()
            || !spv_dir.join("funnel_pass3_survivors.spv").is_file()
        {
            return;
        }
        let ctx = NextGenVulkanContext::new().expect("Vulkan context init");
        let vocab: usize = 64;
        let k: usize = 130; // ragged K
        let x_stride_u16 = (k + 1) & !1;

        let mut x_bf16 = vec![0u16; x_stride_u16];
        for c in 0..k {
            x_bf16[c] = (126u16 << 7) | ((c * 13 + 7) as u16 & 0x7F);
        }
        let mut weights = vec![0u16; vocab * k];
        for r in 0..vocab {
            for c in 0..k {
                // Make row 29 strongly positive so it is the unambiguous exact argmax winner!
                let (sign, exp) = if r == 29 {
                    (0u16, 127u16)
                } else {
                    (if ((r + c) & 1) != 0 { 0x8000u16 } else { 0u16 }, 122u16 + (((r + c) % 4) as u16))
                };
                weights[r * k + c] = sign | (exp << 7) | ((r * 11 + c * 5) as u16 & 0x7F);
            }
        }

        // Test BOTH Format 2 (`Direct`, production `lm_head` path -> exercises `funnel_pass1_draft_8p2_o1`
        // for `N = 1` AND 1x-weight-read `funnel_pass1_draft_8p2_coop` for `N = 3`!) AND Format 1 (`SplitDraft`).
        for (codec_fmt, rt_fmt) in [
            (
                CodecFormatId::Bf16ChainedPopcount12OctDirect,
                FormatId::Bf16ChainedPopcount12OctDirect,
            ),
            (
                CodecFormatId::Bf16ChainedPopcount12OctSplitDraft,
                FormatId::Bf16ChainedPopcount12OctSplitDraft,
            ),
        ] {
        let opts = Bf16EncodeOptions {
            format_id: codec_fmt,
            has_o1_row_offsets: true,
            plane_a_is_8bit: true,
            emit_funnel_norms: true,
            has_column_shift: false,
        };
        let enc = encode_bf16_tensor(&weights, 1, vocab, k, &[], opts).expect("encode lm_head");
        let b1_bytes: &[u8] = bytemuck::cast_slice(&enc.buf1_u32);
        let b1_hdr = Buffer1Header::parse_bytes(b1_bytes).expect("parse b1");
        let w1_dev = Arc::new(ctx.alloc_and_upload_device(b1_bytes).expect("upload b1"));
        let (b2_hdr, w2_dev) = if let Some(b2_u32) = enc.buf2_u32.as_ref() {
            let b2_bytes: &[u8] = bytemuck::cast_slice(b2_u32);
            let hdr = crate::next_gen_runtime::abi::Buffer2Header::parse_bytes(b2_bytes)
                .expect("parse b2");
            let dev = Arc::new(ctx.alloc_and_upload_device(b2_bytes).expect("upload b2"));
            (Some(hdr), Some(dev))
        } else {
            (None, None)
        };

        let lm_head = LoadedNextGenWeight {
            logical_name: "lm_head.weight".to_string(),
            format_id: rt_fmt,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![vocab, k],
            buf1_header: Some(b1_hdr),
            buf2_header: b2_hdr,
            weight_buf1: w1_dev,
            weight_buf2: w2_dev,
            column_shift_buf: None,
            paired_perm_group: None,
        };

        let x_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_bf16)).expect("X");
        let mut mat_scratch =
            MatrixDispatchScratch::allocate(&ctx, 3, k as u32, vocab as u32).expect("scratch");
        let funnel_scratch =
            ExactFunnelScratch::allocate(&ctx, vocab as u32, 3).expect("funnel scratch");

        // Test N = 1 and replay TWICE with 0 copy_buffer clears (proving self-resetting counters!).
        let mut rec = ctx.begin_recording(false).expect("begin");
        record_lm_head_exact_funnel_bf16(
            &ctx,
            &mut rec,
            &mut mat_scratch,
            &funnel_scratch,
            &lm_head,
            BufferBinding::whole(&x_dev),
            ctx.dummy_binding(),
            1,
        )
        .expect("record exact funnel");
        let graph = rec.finish().expect("finish");
        ctx.submit_and_wait(&graph).expect("submit 1");
        ctx.submit_and_wait(&graph).expect("submit 2 (self-reset replay)");

        let slot_stride = funnel_scratch.max_survivors_per_token as usize;
        let surv_raw = ctx
            .download_from_device(
                &funnel_scratch.survivors_and_counters_buf,
                0,
                (16 + slot_stride) * 4,
            )
            .expect("download survivors");
        let surv_u32: &[u32] = bytemuck::cast_slice(&surv_raw);
        let tok0_base = 16usize;
        let surv_count = surv_u32[tok0_base + 4] as usize;
        assert!(
            surv_count >= 1 && surv_count <= vocab,
            "unexpected survivor_count={surv_count} (indirect_x={})",
            surv_u32[0]
        );
        let survivors = &surv_u32[tok0_base + 16..tok0_base + 16 + surv_count];
        assert!(
            survivors.contains(&29u32),
            "ExactFunnel FALSE NEGATIVE: true winner row 29 missing from survivors={survivors:?}"
        );
        // Verify argmax_tokens_buf[0] == 29 and working counters self-reset to 0!
        assert_eq!(surv_u32[tok0_base + 0], 0, "Phase 0 max_lb_key failed to self-reset");
        assert_eq!(surv_u32[tok0_base + 1], 0, "Phase 1 surv_count failed to self-reset");
        let argmax_raw = ctx
            .download_from_device(&funnel_scratch.argmax_tokens_buf, 0, 4)
            .expect("download argmax");
        let argmax_u32: &[u32] = bytemuck::cast_slice(&argmax_raw);
        assert_eq!(argmax_u32[0], 29u32, "ExactFunnel N=1 argmax mismatch");

        // Test batched N = 3 (Verify mode -> exercises 1x-weight-read `funnel_pass1_draft_8p2_coop` on Format 2!).
        let mut x3_bf16 = vec![0u16; 3 * x_stride_u16];
        for t in 0..3 {
            x3_bf16[t * x_stride_u16..t * x_stride_u16 + k].copy_from_slice(&x_bf16[..k]);
        }
        let x3_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x3_bf16)).expect("X3");
        mat_scratch.clear_stage_a_cache();
        let mut rec3 = ctx.begin_recording(true).expect("begin N=3");
        record_lm_head_exact_funnel_bf16(
            &ctx,
            &mut rec3,
            &mut mat_scratch,
            &funnel_scratch,
            &lm_head,
            BufferBinding::whole(&x3_dev),
            ctx.dummy_binding(),
            3,
        )
        .expect("record exact funnel N=3");
        let graph3 = rec3.finish().expect("finish N=3");
        ctx.submit_and_wait(&graph3).expect("submit N=3");
        let argmax3_raw = ctx
            .download_from_device(&funnel_scratch.argmax_tokens_buf, 0, 12)
            .expect("download argmax N=3");
        let argmax3_u32: &[u32] = bytemuck::cast_slice(&argmax3_raw);
        assert_eq!(argmax3_u32, &[29u32, 29u32, 29u32], "ExactFunnel N=3 argmax mismatch");
        }
    }

    /// Math-First Microsecond Profiler on one TinyLlama `gate_proj` `[5632, 2048]` layer
    /// (`23.07 MB` native BF16 vs `15.7 MB` Mode-A / `9.4 MB` Draft).
    #[test]
    fn test_l2_bench_layer_microseconds() {
        use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
        use crate::next_gen_codec::binary_format::FormatId as CodecFormatId;
        use crate::next_gen_runtime::abi::{Buffer1Header, Buffer2Header, FormatId, NextGenDtype};
        use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
        use crate::next_gen_runtime::dispatch_matrix::{record_linear_bf16, MatrixDispatchScratch};
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
        use std::sync::Arc;

        let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
        if !spv_dir.join("gemv_bf16_full.spv").is_file() {
            return;
        }
        let ctx = NextGenVulkanContext::new().expect("vk");
        let m: usize = 5632;
        let k: usize = 2048;
        let mut w_raw = vec![0u16; m * k];
        for (i, slot) in w_raw.iter_mut().enumerate() {
            let exp = 123u16 + ((i * 7) % 4) as u16;
            let mant = ((i * 13) & 0x7F) as u16;
            *slot = (exp << 7) | mant;
        }
        let enc = encode_bf16_tensor(
            &w_raw,
            1,
            m,
            k,
            &[],
            Bf16EncodeOptions {
                format_id: CodecFormatId::Bf16ChainedPopcount12OctSplitDraft,
                has_o1_row_offsets: false,
                plane_a_is_8bit: false,
                emit_funnel_norms: false,
                has_column_shift: false,
            },
        )
        .expect("encode");

        let b1_bytes: &[u8] = bytemuck::cast_slice(&enc.buf1_u32);
        let b2_bytes: &[u8] = bytemuck::cast_slice(enc.buf2_u32.as_ref().unwrap());
        let w_mode_a = LoadedNextGenWeight {
            logical_name: "bench.mode_a".to_string(),
            format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![m, k],
            buf1_header: Some(Buffer1Header::parse_bytes(b1_bytes).unwrap()),
            buf2_header: Some(Buffer2Header::parse_bytes(b2_bytes).unwrap()),
            weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1_bytes).unwrap()),
            weight_buf2: Some(Arc::new(ctx.alloc_and_upload_device(b2_bytes).unwrap())),
            column_shift_buf: None,
            paired_perm_group: None,
        };
        let enc_fmt4 = encode_bf16_tensor(
            &w_raw,
            1,
            m,
            k,
            &[],
            Bf16EncodeOptions {
                format_id: CodecFormatId::Bf16Swar4Lane12OctDirect,
                has_o1_row_offsets: false,
                plane_a_is_8bit: false,
                emit_funnel_norms: false,
                has_column_shift: false,
            },
        )
        .expect("encode fmt4");
        let b1_fmt4_bytes: &[u8] = bytemuck::cast_slice(&enc_fmt4.buf1_u32);
        let w_fmt4 = LoadedNextGenWeight {
            logical_name: "bench.format4".to_string(),
            format_id: FormatId::Bf16Swar4Lane12OctDirect,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![m, k],
            buf1_header: Some(Buffer1Header::parse_bytes(b1_fmt4_bytes).unwrap()),
            buf2_header: None,
            weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1_fmt4_bytes).unwrap()),
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        };
        let w_pass = LoadedNextGenWeight {
            logical_name: "bench.pass".to_string(),
            format_id: FormatId::Passthrough,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![m, k],
            buf1_header: None,
            buf2_header: None,
            weight_buf1: Arc::new(ctx.alloc_and_upload_device(bytemuck::cast_slice(&w_raw)).unwrap()),
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        };

        let x_raw = vec![0x3F80u16; 5 * k];
        let x_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_raw)).unwrap();
        let out_dev = ctx.allocator.alloc_device_buffer(5 * m * 2).unwrap();
        let mut scratch = MatrixDispatchScratch::allocate(&ctx, 5, k as u32, m as u32).unwrap();

        let iters = 20u32;
        for (label, w, n, is_draft) in [
            ("gemv_bf16_passthrough (N=1)", &w_pass, 1u32, false),
            ("gemv_bf16_format4_swar(N=1)", &w_fmt4, 1u32, false),
            ("gemv_bf16_full        (N=1)", &w_mode_a, 1u32, false),
            ("gemv_bf16_draft       (N=1)", &w_mode_a, 1u32, true),
            ("gemm_bfp16_coop_modeA (N=5)", &w_mode_a, 5u32, false),
            ("gemm_bfp16_coop_fmt4  (N=5)", &w_fmt4, 5u32, false),
        ] {
            let mut rec = ctx.begin_recording(false).unwrap();
            for _ in 0..iters {
                scratch.clear_stage_a_cache();
                record_linear_bf16(
                    &ctx,
                    &mut rec,
                    &mut scratch,
                    w,
                    BufferBinding::whole(&x_dev),
                    None,
                    BufferBinding::whole(&out_dev),
                    n,
                    is_draft,
                    NextGenDtype::Bf16,
                )
                .unwrap();
            }
            let graph = rec.finish().unwrap();
            ctx.submit_and_wait(&graph).unwrap(); // warmup
            let t0 = std::time::Instant::now();
            ctx.submit_and_wait(&graph).unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            eprintln!("[BENCH 5632x2048] {label}: {us:.1} us/call");
        }

        // Real-distribution benchmark on ACTUAL TinyLlama L0.gate_proj (5632x2048) with realistic
        // 10-octave activations (triggers real has_b1 %, prim_is_4 %, Tier-2 %, and Row-CSR %!).
        let tl_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../test_models/tinyllama_1_1b_bf16/model.safetensors");
        if tl_path.is_file() {
            use crate::next_gen_codec::binary_format::le_bytes_to_u16_vec;
            use crate::next_gen_codec::safetensors_io::SafetensorsHeaderIndex;
            let idx = SafetensorsHeaderIndex::open_header_only(&tl_path).unwrap();
            let raw_bytes = idx
                .read_tensor_bytes("model.layers.0.mlp.gate_proj.weight")
                .unwrap();
            let real_w = le_bytes_to_u16_vec(&raw_bytes).unwrap();
            let enc_r4 = encode_bf16_tensor(
                &real_w,
                1,
                m,
                k,
                &[],
                Bf16EncodeOptions {
                    format_id: CodecFormatId::Bf16Swar4Lane12OctDirect,
                    has_o1_row_offsets: false,
                    plane_a_is_8bit: false,
                    emit_funnel_norms: false,
                    has_column_shift: false,
                },
            )
            .unwrap();
            let enc_ra = encode_bf16_tensor(
                &real_w,
                1,
                m,
                k,
                &[],
                Bf16EncodeOptions {
                    format_id: CodecFormatId::Bf16ChainedPopcount12OctSplitDraft,
                    has_o1_row_offsets: false,
                    plane_a_is_8bit: false,
                    emit_funnel_norms: false,
                    has_column_shift: false,
                },
            )
            .unwrap();
            let r4_b1: &[u8] = bytemuck::cast_slice(&enc_r4.buf1_u32);
            let ra_b1: &[u8] = bytemuck::cast_slice(&enc_ra.buf1_u32);
            let ra_b2: &[u8] = bytemuck::cast_slice(enc_ra.buf2_u32.as_ref().unwrap());
            let w_r4 = LoadedNextGenWeight {
                logical_name: "real.fmt4".to_string(),
                format_id: FormatId::Bf16Swar4Lane12OctDirect,
                orig_dtype: "BF16".to_string(),
                orig_shape: vec![m, k],
                buf1_header: Some(Buffer1Header::parse_bytes(r4_b1).unwrap()),
                buf2_header: None,
                weight_buf1: Arc::new(ctx.alloc_and_upload_device(r4_b1).unwrap()),
                weight_buf2: None,
                column_shift_buf: None,
                paired_perm_group: None,
            };
            let w_ra = LoadedNextGenWeight {
                logical_name: "real.mode_a".to_string(),
                format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
                orig_dtype: "BF16".to_string(),
                orig_shape: vec![m, k],
                buf1_header: Some(Buffer1Header::parse_bytes(ra_b1).unwrap()),
                buf2_header: Some(Buffer2Header::parse_bytes(ra_b2).unwrap()),
                weight_buf1: Arc::new(ctx.alloc_and_upload_device(ra_b1).unwrap()),
                weight_buf2: Some(Arc::new(ctx.alloc_and_upload_device(ra_b2).unwrap())),
                column_shift_buf: None,
                paired_perm_group: None,
            };
            let w_rp = LoadedNextGenWeight {
                logical_name: "real.pass".to_string(),
                format_id: FormatId::Passthrough,
                orig_dtype: "BF16".to_string(),
                orig_shape: vec![m, k],
                buf1_header: None,
                buf2_header: None,
                weight_buf1: Arc::new(ctx.alloc_and_upload_device(&raw_bytes).unwrap()),
                weight_buf2: None,
                column_shift_buf: None,
                paired_perm_group: None,
            };
            // Realistic Gaussian-like 10-octave activations (85% of blocks have has_b1=true!)
            let mut x_real = vec![0u16; 5 * k];
            for (i, slot) in x_real.iter_mut().enumerate() {
                let h = (i as u32 + 17).wrapping_mul(2654435761);
                let sign = if ((h >> 31) & 1) != 0 { 0x8000u16 } else { 0u16 };
                // ~2% small values at exp_delta=9..11 -> realistic ~75% block has_b1 rate
                let exp = if (h & 63) == 0 {
                    118u16
                } else {
                    127u16 - ((h >> 8) % 6) as u16
                };
                *slot = sign | (exp << 7) | ((h & 0x7F) as u16);
            }
            let xr_dev = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&x_real))
                .unwrap();
            for (label, w, n, is_draft, clear_sa) in [
                ("REAL pass_exact_int   (N=1)", &w_rp, 1u32, false, false),
                ("REAL fmt4 + StageA    (N=1)", &w_r4, 1u32, false, true),
                ("REAL fmt4 no-StageA   (N=1)", &w_r4, 1u32, false, false),
                ("REAL modeA_full + SA  (N=1)", &w_ra, 1u32, false, true),
                ("REAL modeA_draft + SA (N=1)", &w_ra, 1u32, true, true),
                ("REAL fmt4  bfp16_coop (N=5)", &w_r4, 5u32, false, false),
                ("REAL modeA bfp16_coop (N=5)", &w_ra, 5u32, false, false),
            ] {
                let mut rec = ctx.begin_recording(false).unwrap();
                scratch.clear_stage_a_cache();
                for _ in 0..iters {
                    if clear_sa {
                        scratch.clear_stage_a_cache();
                    }
                    record_linear_bf16(
                        &ctx,
                        &mut rec,
                        &mut scratch,
                        w,
                        BufferBinding::whole(&xr_dev),
                        None,
                        BufferBinding::whole(&out_dev),
                        n,
                        is_draft,
                        NextGenDtype::Bf16,
                    )
                    .unwrap();
                }
                let graph = rec.finish().unwrap();
                ctx.submit_and_wait(&graph).unwrap();
                let t0 = std::time::Instant::now();
                ctx.submit_and_wait(&graph).unwrap();
                let us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
                eprintln!("[BENCH REAL TinyLlama L0.gate 5632x2048] {label}: {us:.1} us/call");
            }
        }
    }

    #[test]
    fn test_l2_gpu_real_distribution_edge_cases_exact() {
        use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
        use crate::next_gen_codec::binary_format::FormatId as CodecFormatId;
        use crate::next_gen_runtime::abi::{Buffer1Header, Buffer2Header, FormatId, NextGenDtype};
        use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
        use crate::next_gen_runtime::dispatch_matrix::{record_linear_bf16, MatrixDispatchScratch};
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
        use std::sync::Arc;

        let Ok(ctx) = NextGenVulkanContext::new() else {
            return;
        };
        // M=64, K=512 (8 blocks of 64): exercises wide-exponent weights, zero_esc halfrows,
        // Tier-2 escapes, Row-CSR, AND activations with A0/A1/A2/cold_mask64 + an all-zero block!
        let m: usize = 64;
        let k: usize = 512;
        let n: usize = 15;
        let mut w_raw = vec![0u16; m * k];
        for r in 0..m {
            for c in 0..k {
                let h = (r as u32).wrapping_mul(2654435761) ^ (c as u32).wrapping_mul(2246822519);
                let sign = ((h >> 31) as u16) << 15;
                let val = if r % 4 == 0 {
                    let exp = 126u16 - ((h >> 8) % 3) as u16;
                    sign | (exp << 7) | ((h & 0x7F) as u16)
                } else if (h & 63) == 0 {
                    0u16
                } else if (h & 31) == 1 {
                    let exp = 112u16 + ((h >> 12) % 3) as u16;
                    sign | (exp << 7) | ((h & 0x7F) as u16)
                } else {
                    let exp = 127u16 - ((h >> 8) % 10) as u16;
                    sign | (exp << 7) | ((h & 0x7F) as u16)
                };
                w_raw[r * k + c] = val;
            }
        }
        let mut x_raw = vec![0u16; n * k];
        for t in 0..n {
            for c in 0..k {
                if (64..128).contains(&c) {
                    x_raw[t * k + c] = 0;
                    continue;
                }
                let h = (t as u32 + 1).wrapping_mul(1597334677) ^ (c as u32).wrapping_mul(3812015801);
                let sign = ((h >> 31) as u16) << 15;
                let exp_drop = if (h & 31) == 0 {
                    20u16 + ((h >> 16) % 4) as u16
                } else {
                    ((h >> 8) % 16) as u16
                };
                let exp = 128u16 - exp_drop;
                x_raw[t * k + c] = sign | (exp << 7) | ((h & 0x7F) as u16);
            }
        }

        for (tag, plane_a_is_8bit, has_o1) in [
            ("mode_a_6p4", false, false),
            ("mode_a_8p2", true, false),
            ("mode_a_8p2_o1", true, true),
        ] {
            let enc = encode_bf16_tensor(
                &w_raw,
                1,
                m,
                k,
                &[],
                Bf16EncodeOptions {
                    format_id: CodecFormatId::Bf16ChainedPopcount12OctSplitDraft,
                    has_o1_row_offsets: has_o1,
                    plane_a_is_8bit,
                    emit_funnel_norms: has_o1,
                    has_column_shift: false,
                },
            )
            .expect("encode");
            let b1_bytes: &[u8] = bytemuck::cast_slice(&enc.buf1_u32);
            let b2_bytes: &[u8] = bytemuck::cast_slice(enc.buf2_u32.as_ref().unwrap());
            let w_loaded = LoadedNextGenWeight {
                logical_name: format!("edge.{tag}"),
                format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
                orig_dtype: "BF16".to_string(),
                orig_shape: vec![m, k],
                buf1_header: Some(Buffer1Header::parse_bytes(b1_bytes).unwrap()),
                buf2_header: Some(Buffer2Header::parse_bytes(b2_bytes).unwrap()),
                weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1_bytes).unwrap()),
                weight_buf2: Some(Arc::new(ctx.alloc_and_upload_device(b2_bytes).unwrap())),
                column_shift_buf: None,
                paired_perm_group: None,
            };

            let x_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_raw)).unwrap();
            let out_gemv = ctx.allocator.alloc_device_buffer(m * 2).unwrap();
            let out_gemm = ctx.allocator.alloc_device_buffer(n * m * 2).unwrap();
            let mut scratch = MatrixDispatchScratch::allocate(&ctx, n as u32, k as u32, m as u32).unwrap();

            let mut rec = ctx.begin_recording(true).unwrap();
            record_linear_bf16(
                &ctx,
                &mut rec,
                &mut scratch,
                &w_loaded,
                BufferBinding::whole(&x_dev),
                None,
                BufferBinding::whole(&out_gemv),
                1,
                false,
                NextGenDtype::Bf16,
            )
            .unwrap();
            let cmd = rec.finish().unwrap();
            ctx.submit_and_wait(&cmd).unwrap();
            let got_gemv_bytes = ctx.download_from_device(&out_gemv, 0, m * 2).unwrap();
            let got_gemv: &[u16] = bytemuck::cast_slice(&got_gemv_bytes);
            let mut gemv_mismatches = 0usize;
            for r in 0..m {
                let exp = exact_bf16_dot_rne(&w_raw[r * k..(r + 1) * k], &x_raw[0..k], None);
                if got_gemv[r] != exp {
                    if gemv_mismatches < 5 {
                        eprintln!("[{tag}] gemv_bf16_full MISMATCH row={r}: got=0x{:04x} exp=0x{:04x}", got_gemv[r], exp);
                    }
                    gemv_mismatches += 1;
                }
            }

            scratch.clear_stage_a_cache();
            let mut rec2 = ctx.begin_recording(true).unwrap();
            record_linear_bf16(
                &ctx,
                &mut rec2,
                &mut scratch,
                &w_loaded,
                BufferBinding::whole(&x_dev),
                None,
                BufferBinding::whole(&out_gemm),
                n as u32,
                false,
                NextGenDtype::Bf16,
            )
            .unwrap();
            let cmd2 = rec2.finish().unwrap();
            ctx.submit_and_wait(&cmd2).unwrap();
            let got_gemm_bytes = ctx.download_from_device(&out_gemm, 0, n * m * 2).unwrap();
            let got_gemm: &[u16] = bytemuck::cast_slice(&got_gemm_bytes);
            let mut gemm_mismatches = 0usize;
            for t in 0..n {
                for r in 0..m {
                    let exp = exact_bf16_dot_rne(&w_raw[r * k..(r + 1) * k], &x_raw[t * k..(t + 1) * k], None);
                    let got = got_gemm[t * m + r];
                    if got != exp {
                        if gemm_mismatches < 5 {
                            eprintln!("[{tag}] gemm_karatsuba_coop MISMATCH tok={t} row={r}: got=0x{:04x} exp=0x{:04x}", got, exp);
                        }
                        gemm_mismatches += 1;
                    }
                }
            }
            eprintln!("[{tag}] gemv_mismatches={gemv_mismatches}, gemm_mismatches={gemm_mismatches}");
            assert_eq!(gemv_mismatches, 0, "[{tag}] gemv_bf16_full had {gemv_mismatches} mismatches");
            assert_eq!(gemm_mismatches, 0, "[{tag}] gemm_karatsuba_coop had {gemm_mismatches} mismatches");
        }
    }

    /// Cross-track L2 GPU Exactness Test (`D-25` / `D-17`): `Format 3` (`Bf16ChainedPopcount20OctDirect`)
    /// on wide 20-octave exponent-span weights (`delta ∈ [0..19]` + CSR escapes) at `N=1` (GEMV) and
    /// `N ∈ {3, 16}` (GEMM) vs exact `i128` dyadic `RNE` oracle.
    #[test]
    fn test_l2_gpu_format3_20oct_gemv_and_gemm_exact() {
        use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
        use crate::next_gen_codec::binary_format::FormatId as CodecFormatId;
        use crate::next_gen_runtime::abi::{Buffer1Header, FormatId, NextGenDtype};
        use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
        use crate::next_gen_runtime::dispatch_matrix::{record_linear_bf16, MatrixDispatchScratch};
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
        use std::sync::Arc;

        let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
        if !spv_dir.join("gemv_bf16_full.spv").is_file()
            || !spv_dir.join("gemm_bf16_karatsuba_coop.spv").is_file()
        {
            return;
        }
        let ctx = NextGenVulkanContext::new().expect("Vulkan context init");
        let m: usize = 19;
        let k: usize = 130; // ragged K % 64 != 0
        let x_stride_u16 = (k + 1) & !1;
        let out_stride_u16 = (m + 1) & !1;

        let mut weights = vec![0u16; m * k];
        for r in 0..m {
            for c in 0..k {
                // Deliberately span 20 octaves (exp 110..129) + occasional zero / deep CSR outlier
                let h = (r as u32).wrapping_mul(1664525) ^ (c as u32).wrapping_mul(1013904223);
                let sign = if ((h >> 31) & 1) != 0 { 0x8000u16 } else { 0u16 };
                let val = if (h & 63) == 0 {
                    0u16
                } else if (h & 63) == 1 {
                    sign | (95u16 << 7) | ((h & 0x7F) as u16) // CSR escape (delta > 19)
                } else {
                    let exp = 129u16 - ((h >> 8) % 20) as u16;
                    sign | (exp << 7) | ((h & 0x7F) as u16)
                };
                weights[r * k + c] = val;
            }
        }

        let opts = Bf16EncodeOptions {
            format_id: CodecFormatId::Bf16ChainedPopcount20OctDirect,
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift: false,
        };
        let enc = encode_bf16_tensor(&weights, 1, m, k, &[], opts).expect("encode format 3");
        let b1_bytes: &[u8] = bytemuck::cast_slice(&enc.buf1_u32);
        let b1_hdr = Buffer1Header::parse_bytes(b1_bytes).expect("parse b1");
        let w1_dev = Arc::new(ctx.alloc_and_upload_device(b1_bytes).expect("upload b1"));

        let weight = LoadedNextGenWeight {
            logical_name: "test.format3_20oct".to_string(),
            format_id: FormatId::Bf16ChainedPopcount20OctDirect,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![m, k],
            buf1_header: Some(b1_hdr),
            buf2_header: None,
            weight_buf1: w1_dev,
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        };

        for &n in &[1usize, 3usize, 16usize] {
            let mut x_bf16 = vec![0u16; n * x_stride_u16];
            for t in 0..n {
                for c in 0..k {
                    let exp = 123u16 + (((t * 3 + c * 5) % 6) as u16);
                    let mant = ((t * 17 + c * 23) & 0x7F) as u16;
                    let sign = if ((t + c) % 2) == 0 { 0x8000u16 } else { 0u16 };
                    x_bf16[t * x_stride_u16 + c] = sign | (exp << 7) | mant;
                }
            }
            let x_dev = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&x_bf16))
                .expect("upload X");
            let out_dev = ctx
                .allocator
                .alloc_device_buffer(n * out_stride_u16 * 2)
                .expect("alloc out");
            let mut scratch =
                MatrixDispatchScratch::allocate(&ctx, n as u32, k as u32, m as u32)
                    .expect("alloc scratch");

            let mut rec = ctx.begin_recording(true).expect("begin");
            record_linear_bf16(
                &ctx,
                &mut rec,
                &mut scratch,
                &weight,
                BufferBinding::whole(&x_dev),
                None,
                BufferBinding::whole(&out_dev),
                n as u32,
                false,
                NextGenDtype::Bf16,
            )
            .expect("record format 3");
            let graph = rec.finish().expect("finish");
            ctx.submit_and_wait(&graph).expect("submit");

            let raw_out = ctx
                .download_from_device(&out_dev, 0, n * out_stride_u16 * 2)
                .expect("download out");
            let gpu_bf16: &[u16] = bytemuck::cast_slice(&raw_out);
            for t in 0..n {
                let x_row = &x_bf16[t * x_stride_u16..t * x_stride_u16 + k];
                for r in 0..m {
                    let expected = exact_bf16_dot_rne(x_row, &weights[r * k..(r + 1) * k], None);
                    let got = gpu_bf16[t * out_stride_u16 + r];
                    assert_eq!(
                        got, expected,
                        "Format 3 (20-oct) mismatch N={n} tok={t} row={r}: gpu=0x{got:04X}, oracle=0x{expected:04X}"
                    );
                }
            }
        }
    }

    /// Wave 1.7 L2 GPU Exactness Test (`D-17` & `D-18`): `Format 4` (`Bf16Swar4Lane12OctDirect`)
    /// with compact `144 B` `8`-octave `B0 + B1` Stage-A, column shift, `Row-CSR`, `+255` peak guard,
    /// `cold_mask64`, `N=1` (`gemv_bf16_format4_swar`), `Split-K` (`64x1024`), `N=5` (`gemm_bf16_bfp16_coop`),
    /// `N=178` (`gemm_bf16_karatsuba_coop`), and `3D [4, 19, 130]` MoE vs exact `i128` dyadic `RNE` oracle.
    #[test]
    fn test_l2_gpu_format4_swar_gemv_splitk_moe_bfp16_and_karatsuba_exact() {
        use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
        use crate::next_gen_codec::binary_format::{
            ceil_div, pack_column_shifts_i8, FormatId as CodecFormatId, TILE_COLS,
        };
        use crate::next_gen_runtime::abi::{Buffer1Header, FormatId, NextGenDtype};
        use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
        use crate::next_gen_runtime::dispatch_matrix::{
            record_linear_bf16, record_moe_3d_bf16, MatrixDispatchScratch,
        };
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
        use std::sync::Arc;

        let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
        if !spv_dir.join("gemv_bf16_format4_swar.spv").is_file()
            || !spv_dir.join("gemm_bf16_bfp16_coop.spv").is_file()
            || !spv_dir.join("gemm_bf16_karatsuba_coop.spv").is_file()
        {
            return;
        }
        let ctx = NextGenVulkanContext::new().expect("Vulkan context init");

        // 1. Ragged 19 x 130 with column shift, CSR escapes, zero/subnormal/wide-exp, B0+B1+cold, +255 peak.
        let m: usize = 19;
        let k: usize = 130;
        let x_stride_u16 = (k + 1) & !1;
        let out_stride_u16 = (m + 1) & !1;
        let mut weights = vec![0u16; m * k];
        for r in 0..m {
            for c in 0..k {
                let h = (r as u32).wrapping_mul(2654435761) ^ (c as u32).wrapping_mul(2246822519);
                let sign = if ((h >> 31) & 1) != 0 { 0x8000u16 } else { 0u16 };
                weights[r * k + c] = if (h & 63) == 0 {
                    0u16
                } else if (h & 63) == 1 {
                    0x8000u16 // -0.0 -> Row-CSR
                } else if (h & 63) == 2 {
                    sign | (98u16 << 7) | ((h & 0x7F) as u16) // out-of-window -> Row-CSR
                } else {
                    let exp = 128u16 - ((h >> 8) % 11) as u16;
                    sign | (exp << 7) | ((h & 0x7F) as u16)
                };
            }
        }
        let shifts: Vec<i8> = (0..k).map(|c| ((c % 7) as i8) - 2).collect();
        let enc = encode_bf16_tensor(
            &weights,
            1,
            m,
            k,
            &shifts,
            Bf16EncodeOptions {
                format_id: CodecFormatId::Bf16Swar4Lane12OctDirect,
                has_o1_row_offsets: false,
                plane_a_is_8bit: false,
                emit_funnel_norms: false,
                has_column_shift: true,
            },
        )
        .expect("encode format 4");
        let b1_bytes: &[u8] = bytemuck::cast_slice(&enc.buf1_u32);
        let packed_sh = pack_column_shifts_i8(&shifts, ceil_div(k, TILE_COLS) * TILE_COLS);
        let weight = LoadedNextGenWeight {
            logical_name: "test.format4_swar".to_string(),
            format_id: FormatId::Bf16Swar4Lane12OctDirect,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![m, k],
            buf1_header: Some(Buffer1Header::parse_bytes(b1_bytes).unwrap()),
            buf2_header: None,
            weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1_bytes).unwrap()),
            weight_buf2: None,
            column_shift_buf: Some(Arc::new(
                ctx.alloc_and_upload_device(bytemuck::cast_slice(&packed_sh))
                    .unwrap(),
            )),
            paired_perm_group: None,
        };

        for &n in &[1usize, 5usize, 178usize] {
            let mut x_bf16 = vec![0u16; n * x_stride_u16];
            for t in 0..n {
                for c in 0..k {
                    let h = (t as u32 + 7).wrapping_mul(1597334677) ^ (c as u32).wrapping_mul(3812015801);
                    x_bf16[t * x_stride_u16 + c] = if c == 0 {
                        // Exact +255 peak mantissa guard test (`eff_exp = exp_sh + 1`)!
                        (130u16 << 7) | 0x7Fu16
                    } else if (h & 31) == 0 {
                        // Cold lane (exp_delta >= 16)
                        let sign = if ((h >> 31) & 1) != 0 { 0x8000u16 } else { 0u16 };
                        sign | (110u16 << 7) | ((h & 0x7F) as u16)
                    } else {
                        let sign = if ((h >> 31) & 1) != 0 { 0x8000u16 } else { 0u16 };
                        let exp = 129u16 - ((h >> 8) % 14) as u16; // spans both B0 and B1!
                        sign | (exp << 7) | ((h & 0x7F) as u16)
                    };
                }
            }
            let x_dev = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&x_bf16))
                .unwrap();
            let out_dev = ctx
                .allocator
                .alloc_device_buffer(n * out_stride_u16 * 2)
                .unwrap();
            let mut scratch =
                MatrixDispatchScratch::allocate(&ctx, n as u32, k as u32, m as u32).unwrap();
            let mut rec = ctx.begin_recording(true).unwrap();
            record_linear_bf16(
                &ctx,
                &mut rec,
                &mut scratch,
                &weight,
                BufferBinding::whole(&x_dev),
                None,
                BufferBinding::whole(&out_dev),
                n as u32,
                false,
                NextGenDtype::Bf16,
            )
            .unwrap();
            let graph = rec.finish().unwrap();
            ctx.submit_and_wait(&graph).unwrap();
            let raw_out = ctx
                .download_from_device(&out_dev, 0, n * out_stride_u16 * 2)
                .unwrap();
            let gpu_bf16: &[u16] = bytemuck::cast_slice(&raw_out);
            for t in 0..n {
                let x_row = &x_bf16[t * x_stride_u16..t * x_stride_u16 + k];
                for r in 0..m {
                    let expected = exact_bf16_dot_rne(x_row, &weights[r * k..(r + 1) * k], None);
                    let got = gpu_bf16[t * out_stride_u16 + r];
                    assert_eq!(
                        got, expected,
                        "Format 4 mismatch N={n} tok={t} row={r}: gpu=0x{got:04X}, oracle=0x{expected:04X}"
                    );
                }
            }
        }

        // 2. Format 4 Split-K (M=64, K=1024 -> S=4) + 3D MoE ([E=4, M=19, K=130]) exactness.
        let (ms, ks) = (64usize, 1024usize);
        let mut ws = vec![0u16; ms * ks];
        for r in 0..ms {
            for c in 0..ks {
                let h = (r as u32 + 3).wrapping_mul(1664525) ^ (c as u32).wrapping_mul(1013904223);
                let sign = if ((h >> 31) & 1) != 0 { 0x8000u16 } else { 0u16 };
                let exp = 127u16 - ((h >> 8) % 9) as u16;
                ws[r * ks + c] = sign | (exp << 7) | ((h & 0x7F) as u16);
            }
        }
        let enc_s = encode_bf16_tensor(
            &ws,
            1,
            ms,
            ks,
            &[],
            Bf16EncodeOptions {
                format_id: CodecFormatId::Bf16Swar4Lane12OctDirect,
                has_o1_row_offsets: false,
                plane_a_is_8bit: false,
                emit_funnel_norms: false,
                has_column_shift: false,
            },
        )
        .unwrap();
        let b1_s: &[u8] = bytemuck::cast_slice(&enc_s.buf1_u32);
        let w_s = LoadedNextGenWeight {
            logical_name: "test.format4_splitk".to_string(),
            format_id: FormatId::Bf16Swar4Lane12OctDirect,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![ms, ks],
            buf1_header: Some(Buffer1Header::parse_bytes(b1_s).unwrap()),
            buf2_header: None,
            weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1_s).unwrap()),
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        };
        let xs: Vec<u16> = (0..ks)
            .map(|c| {
                let sign = if (c & 1) != 0 { 0x8000u16 } else { 0u16 };
                sign | ((128u16 - ((c % 10) as u16)) << 7) | (((c * 13) & 0x7F) as u16)
            })
            .collect();
        let xs_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&xs)).unwrap();
        let out_s = ctx.allocator.alloc_device_buffer(ms * 2).unwrap();
        let mut scratch_s = MatrixDispatchScratch::allocate(&ctx, 1, ks as u32, ms as u32).unwrap();
        let mut rec_s = ctx.begin_recording(true).unwrap();
        record_linear_bf16(
            &ctx,
            &mut rec_s,
            &mut scratch_s,
            &w_s,
            BufferBinding::whole(&xs_dev),
            None,
            BufferBinding::whole(&out_s),
            1,
            false,
            NextGenDtype::Bf16,
        )
        .unwrap();
        let g_s = rec_s.finish().unwrap();
        ctx.submit_and_wait(&g_s).unwrap();
        let raw_s = ctx.download_from_device(&out_s, 0, ms * 2).unwrap();
        let got_s: &[u16] = bytemuck::cast_slice(&raw_s);
        for r in 0..ms {
            let exp = exact_bf16_dot_rne(&xs, &ws[r * ks..(r + 1) * ks], None);
            assert_eq!(got_s[r], exp, "Format 4 Split-K mismatch row={r}");
        }

        // 3D MoE [E=4, M=19, K=130] with 2 tokens x top_k=2 = 4 assignments
        let e_cnt = 4usize;
        let mut w3d = vec![0u16; e_cnt * m * k];
        for idx in 0..w3d.len() {
            let h = (idx as u32 + 11).wrapping_mul(2654435761);
            let sign = if ((h >> 31) & 1) != 0 { 0x8000u16 } else { 0u16 };
            w3d[idx] = sign | ((127u16 - ((h >> 8) % 10) as u16) << 7) | ((h & 0x7F) as u16);
        }
        let enc_m = encode_bf16_tensor(
            &w3d,
            e_cnt,
            m,
            k,
            &shifts,
            Bf16EncodeOptions {
                format_id: CodecFormatId::Bf16Swar4Lane12OctDirect,
                has_o1_row_offsets: false,
                plane_a_is_8bit: false,
                emit_funnel_norms: false,
                has_column_shift: true,
            },
        )
        .unwrap();
        let b1_m: &[u8] = bytemuck::cast_slice(&enc_m.buf1_u32);
        let w_m = LoadedNextGenWeight {
            logical_name: "test.format4_moe3d".to_string(),
            format_id: FormatId::Bf16Swar4Lane12OctDirect,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![e_cnt, m, k],
            buf1_header: Some(Buffer1Header::parse_bytes(b1_m).unwrap()),
            buf2_header: None,
            weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1_m).unwrap()),
            weight_buf2: None,
            column_shift_buf: Some(Arc::new(
                ctx.alloc_and_upload_device(bytemuck::cast_slice(&packed_sh))
                    .unwrap(),
            )),
            paired_perm_group: None,
        };
        let n_in = 2usize;
        let mut xm = vec![0u16; n_in * x_stride_u16];
        for t in 0..n_in {
            for c in 0..k {
                xm[t * x_stride_u16 + c] = ((127u16 - (((t + c) % 10) as u16)) << 7) | ((c & 0x7F) as u16);
            }
        }
        let routes: [u32; 8] = [0, 2, 0, 1, 1, 3, 1, 0];
        let xm_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&xm)).unwrap();
        let rt_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&routes)).unwrap();
        let out_m = ctx.allocator.alloc_device_buffer(4 * out_stride_u16 * 2).unwrap();
        let mut scratch_m = MatrixDispatchScratch::allocate(&ctx, 4, k as u32, m as u32).unwrap();
        let mut rec_m = ctx.begin_recording(true).unwrap();
        record_moe_3d_bf16(
            &ctx,
            &mut rec_m,
            &mut scratch_m,
            &w_m,
            BufferBinding::whole(&xm_dev),
            BufferBinding::whole(&rt_dev),
            0,
            BufferBinding::whole(&out_m),
            n_in as u32,
            4,
            NextGenDtype::Bf16,
        )
        .unwrap();
        let g_m = rec_m.finish().unwrap();
        ctx.submit_and_wait(&g_m).unwrap();
        let raw_m = ctx.download_from_device(&out_m, 0, 4 * out_stride_u16 * 2).unwrap();
        let got_m: &[u16] = bytemuck::cast_slice(&raw_m);
        for a in 0..4usize {
            let tok = routes[a * 2] as usize;
            let exp_id = routes[a * 2 + 1] as usize;
            let x_row = &xm[tok * x_stride_u16..tok * x_stride_u16 + k];
            for r in 0..m {
                let w_row = &w3d[(exp_id * m + r) * k..(exp_id * m + r + 1) * k];
                let expected = exact_bf16_dot_rne(x_row, w_row, None);
                let got = got_m[a * out_stride_u16 + r];
                assert_eq!(got, expected, "Format 4 3D MoE mismatch a={a} row={r}");
            }
        }
    }

    /// Wave 1.10 L2 GPU Exactness Test: `Format 1` 4-lane SWAR (`BUF1_FLAG_USE_SWAR_4LANE != 0`)
    /// + `PC_FLAG_ROW_FITS_STICKY_I32 == 1` (`k <= 64`, `0` CSR) + heavy `delta in [8..10]` (shifted-tail
    /// CoopMat Horner) + `B0+B1` + `cold` + `Row-CSR` + `col_shift` across `N in {1, 4, 8, 16, 178}`
    /// vs exact `i128` dyadic RNE oracle.
    #[test]
    fn test_l2_gpu_format1_swar_and_sticky_i32_exact() {
        use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
        use crate::next_gen_codec::binary_format::{
            pack_column_shifts_i8, FormatId as CodecFormatId, BUF1_FLAG_FITS_STICKY_I32,
            BUF1_FLAG_USE_SWAR_4LANE,
        };
        use crate::next_gen_runtime::abi::{Buffer1Header, Buffer2Header, FormatId, NextGenDtype};
        use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
        use crate::next_gen_runtime::dispatch_matrix::{record_linear_bf16, MatrixDispatchScratch};
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
        use std::sync::Arc;

        fn splitmix64(mut x: u64) -> u64 {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
        if !spv_dir.join("gemv_bf16_full_mode_a_6p4.spv").is_file()
            || !spv_dir.join("gemm_bf16_bfp16_coop.spv").is_file()
        {
            return;
        }
        let ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");

        // Case 1: Narrow k=48 <= 64, 0 CSR -> BUF1_FLAG_FITS_STICKY_I32 == 1 AND BUF1_FLAG_USE_SWAR_4LANE == 1
        {
            let (m, k) = (25usize, 48usize);
            let mut w_raw = vec![0u16; m * k];
            for idx in 0..(m * k) {
                let h = splitmix64(idx as u64 + 0x110_0001);
                let sign = if ((h >> 31) & 1) != 0 { 0x8000u16 } else { 0u16 };
                let exp = 126u16 - ((h >> 8) % 3) as u16;
                w_raw[idx] = sign | (exp << 7) | ((h & 0x7F) as u16);
            }
            let enc = encode_bf16_tensor(
                &w_raw,
                1,
                m,
                k,
                &[],
                Bf16EncodeOptions {
                    format_id: CodecFormatId::Bf16ChainedPopcount12OctSplitDraft,
                    has_o1_row_offsets: false,
                    plane_a_is_8bit: false,
                    emit_funnel_norms: false,
                    has_column_shift: false,
                },
            )
            .unwrap();
            assert_ne!(enc.header1.flags & BUF1_FLAG_USE_SWAR_4LANE, 0);
            assert_ne!(enc.header1.flags & BUF1_FLAG_FITS_STICKY_I32, 0);
            let b1_bytes: &[u8] = bytemuck::cast_slice(&enc.buf1_u32);
            let b2_bytes: &[u8] = bytemuck::cast_slice(enc.buf2_u32.as_ref().unwrap());
            let w_loaded = LoadedNextGenWeight {
                logical_name: "wave110.fmt1_sticky_i32".to_string(),
                format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
                orig_dtype: "BF16".to_string(),
                orig_shape: vec![m, k],
                buf1_header: Some(Buffer1Header::parse_bytes(b1_bytes).unwrap()),
                buf2_header: Some(Buffer2Header::parse_bytes(b2_bytes).unwrap()),
                weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1_bytes).unwrap()),
                weight_buf2: Some(Arc::new(ctx.alloc_and_upload_device(b2_bytes).unwrap())),
                column_shift_buf: None,
                paired_perm_group: None,
            };

            let x_stride_u16 = (k + 1) & !1;
            let out_stride_u16 = (m + 1) & !1;
            for &n in &[1usize, 4, 8, 16] {
                let mut x_raw = vec![0u16; n * x_stride_u16];
                for t in 0..n {
                    for c in 0..k {
                        let h = splitmix64((t * k + c) as u64 + 0x110_0002);
                        let sign = if ((h >> 30) & 1) != 0 { 0x8000u16 } else { 0u16 };
                        let exp = 127u16 - ((h >> 8) % 6) as u16;
                        x_raw[t * x_stride_u16 + c] = sign | (exp << 7) | ((h & 0x7F) as u16);
                    }
                }
                let x_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_raw)).unwrap();
                let out_dev = ctx.allocator.alloc_device_buffer(n * out_stride_u16 * 2).unwrap();
                let mut scratch = MatrixDispatchScratch::allocate(&ctx, n as u32, k as u32, m as u32).unwrap();
                let mut rec = ctx.begin_recording(true).unwrap();
                record_linear_bf16(
                    &ctx,
                    &mut rec,
                    &mut scratch,
                    &w_loaded,
                    BufferBinding::whole(&x_dev),
                    None,
                    BufferBinding::whole(&out_dev),
                    n as u32,
                    false,
                    NextGenDtype::Bf16,
                )
                .unwrap();
                let cmd = rec.finish().unwrap();
                ctx.submit_and_wait(&cmd).unwrap();
                let raw = ctx.download_from_device(&out_dev, 0, n * out_stride_u16 * 2).unwrap();
                let got: &[u16] = bytemuck::cast_slice(&raw);
                for t in 0..n {
                    for r in 0..m {
                        let exp = exact_bf16_dot_rne(
                            &w_raw[r * k..(r + 1) * k],
                            &x_raw[t * x_stride_u16..t * x_stride_u16 + k],
                            None,
                        );
                        assert_eq!(
                            got[t * out_stride_u16 + r],
                            exp,
                            "Format 1 SWAR StickyAccI32 mismatch n={n} tok={t} row={r}"
                        );
                    }
                }
            }

            // Case 1b: Core Rule 14 bias catastrophic-cancellation witness (`#1159`):
            // w[0]=1.0 (0x3F80), w[1]=2^-7 (0x3C00), x[0]=1.0, x[1]=2^-15*(1+1/128) (0x3801), bias=-1.0 (0xBF80)
            // Exact dot + bias = 2^-22 * (1 + 1/128) = 0x3481 (must NOT round to 0x3482 via StickyAccI32!).
            let (mb, kb) = (16usize, 64usize);
            let mut wb = vec![0u16; mb * kb];
            for r in 0..mb {
                wb[r * kb + 0] = 0x3F80;
                wb[r * kb + 1] = 0x3C00;
            }
            let enc_b = encode_bf16_tensor(
                &wb,
                1,
                mb,
                kb,
                &[],
                Bf16EncodeOptions {
                    format_id: CodecFormatId::Bf16ChainedPopcount12OctSplitDraft,
                    has_o1_row_offsets: false,
                    plane_a_is_8bit: false,
                    emit_funnel_norms: false,
                    has_column_shift: false,
                },
            )
            .unwrap();
            assert_ne!(enc_b.header1.flags & BUF1_FLAG_FITS_STICKY_I32, 0);
            let b1b: &[u8] = bytemuck::cast_slice(&enc_b.buf1_u32);
            let b2b: &[u8] = bytemuck::cast_slice(enc_b.buf2_u32.as_ref().unwrap());
            let wb_loaded = LoadedNextGenWeight {
                logical_name: "wave110.fmt1_bias_cancel".to_string(),
                format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
                orig_dtype: "BF16".to_string(),
                orig_shape: vec![mb, kb],
                buf1_header: Some(Buffer1Header::parse_bytes(b1b).unwrap()),
                buf2_header: Some(Buffer2Header::parse_bytes(b2b).unwrap()),
                weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1b).unwrap()),
                weight_buf2: Some(Arc::new(ctx.alloc_and_upload_device(b2b).unwrap())),
                column_shift_buf: None,
                paired_perm_group: None,
            };
            let bias_raw = vec![0xBF80u16; mb]; // -1.0
            let bias_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&bias_raw)).unwrap();
            for &n in &[1usize, 4, 16] {
                let mut xb = vec![0u16; n * kb];
                for t in 0..n {
                    xb[t * kb + 0] = 0x3F80;
                    xb[t * kb + 1] = 0x3801;
                }
                let xb_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&xb)).unwrap();
                let out_dev = ctx.allocator.alloc_device_buffer(n * mb * 2).unwrap();
                let mut scratch = MatrixDispatchScratch::allocate(&ctx, n as u32, kb as u32, mb as u32).unwrap();
                let mut rec = ctx.begin_recording(true).unwrap();
                record_linear_bf16(
                    &ctx,
                    &mut rec,
                    &mut scratch,
                    &wb_loaded,
                    BufferBinding::whole(&xb_dev),
                    Some(BufferBinding::whole(&bias_dev)),
                    BufferBinding::whole(&out_dev),
                    n as u32,
                    false,
                    NextGenDtype::Bf16,
                )
                .unwrap();
                let cmd = rec.finish().unwrap();
                ctx.submit_and_wait(&cmd).unwrap();
                let raw = ctx.download_from_device(&out_dev, 0, n * mb * 2).unwrap();
                let got: &[u16] = bytemuck::cast_slice(&raw);
                for t in 0..n {
                    for r in 0..mb {
                        let exp = exact_bf16_dot_rne(&wb[r * kb..(r + 1) * kb], &xb[t * kb..(t + 1) * kb], Some(bias_raw[r]));
                        assert_eq!(exp, 0x3481, "sanity check exact oracle for bias cancellation witness");
                        assert_eq!(
                            got[t * mb + r],
                            exp,
                            "Format 1 SWAR bias cancellation mismatch n={n} tok={t} row={r}"
                        );
                    }
                }
            }
        }

        // Case 2: Heavy delta in [8..10] (shifted-tail CoopMat Horner) + B0+B1 + cold + Row-CSR + col_shift
        // across ragged m=35, k=260 and N in {1, 4, 8, 16, 178}!
        {
            let (m, k) = (35usize, 260usize);
            let mut w_raw = vec![0u16; m * k];
            let shifts: Vec<i8> = (0..k).map(|c| match c % 5 { 0 => -2, 1 => -1, 2 => 0, 3 => 2, _ => 4 }).collect();
            for r in 0..m {
                for c in 0..k {
                    let h = splitmix64((r * k + c) as u64 + 0x110_0003);
                    let sign = if ((h >> 31) & 1) != 0 { 0x8000u16 } else { 0u16 };
                    let sh = shifts[c] as i32;
                    let w_exp: i32 = match h % 20 {
                        0 => 116 + sh,     // CSR outlier (delta > 10)
                        1..=4 => 127 - (8 + ((h >> 4) % 3) as i32) + sh, // heavy delta in {8,9,10}!
                        5 => 0,            // +0.0
                        _ => 127 - ((h >> 8) % 8) as i32 + sh,
                    };
                    w_raw[r * k + c] = if w_exp <= 0 {
                        0u16
                    } else {
                        sign | ((w_exp as u16) << 7) | ((h & 0x7F) as u16)
                    };
                }
            }
            let enc = encode_bf16_tensor(
                &w_raw,
                1,
                m,
                k,
                &shifts,
                Bf16EncodeOptions {
                    format_id: CodecFormatId::Bf16ChainedPopcount12OctSplitDraft,
                    has_o1_row_offsets: false,
                    plane_a_is_8bit: false,
                    emit_funnel_norms: false,
                    has_column_shift: true,
                },
            )
            .unwrap();
            assert_ne!(enc.header1.flags & BUF1_FLAG_USE_SWAR_4LANE, 0);
            let b1_bytes: &[u8] = bytemuck::cast_slice(&enc.buf1_u32);
            let b2_bytes: &[u8] = bytemuck::cast_slice(enc.buf2_u32.as_ref().unwrap());
            let packed_sh = pack_column_shifts_i8(&shifts, (k + 63) & !63);
            let w_loaded = LoadedNextGenWeight {
                logical_name: "wave110.format1_heavy_shifted_tail".to_string(),
                format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
                orig_dtype: "BF16".to_string(),
                orig_shape: vec![m, k],
                buf1_header: Some(Buffer1Header::parse_bytes(b1_bytes).unwrap()),
                buf2_header: Some(Buffer2Header::parse_bytes(b2_bytes).unwrap()),
                weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1_bytes).unwrap()),
                weight_buf2: Some(Arc::new(ctx.alloc_and_upload_device(b2_bytes).unwrap())),
                column_shift_buf: Some(Arc::new(
                    ctx.alloc_and_upload_device(bytemuck::cast_slice(&packed_sh))
                        .unwrap(),
                )),
                paired_perm_group: None,
            };

            let x_stride_u16 = (k + 1) & !1;
            let out_stride_u16 = (m + 1) & !1;
            for &n in &[1usize, 4, 8, 16, 178] {
                let mut x_raw = vec![0u16; n * x_stride_u16];
                for t in 0..n {
                    for c in 0..k {
                        let h = splitmix64((t * k + c) as u64 + 0x110_0004);
                        let sign = if ((h >> 30) & 1) != 0 { 0x8000u16 } else { 0u16 };
                        let drop = if (h % 37) == 0 {
                            19 + ((h >> 12) % 5) as u16 // trigger cold!
                        } else {
                            ((h >> 8) % 15) as u16      // trigger B0+B1!
                        };
                        let exp = 128u16 - drop;
                        x_raw[t * x_stride_u16 + c] = sign | (exp << 7) | ((h & 0x7F) as u16);
                    }
                }
                let x_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_raw)).unwrap();
                let out_dev = ctx.allocator.alloc_device_buffer(n * out_stride_u16 * 2).unwrap();
                let mut scratch = MatrixDispatchScratch::allocate(&ctx, n as u32, k as u32, m as u32).unwrap();
                let mut rec = ctx.begin_recording(true).unwrap();
                record_linear_bf16(
                    &ctx,
                    &mut rec,
                    &mut scratch,
                    &w_loaded,
                    BufferBinding::whole(&x_dev),
                    None,
                    BufferBinding::whole(&out_dev),
                    n as u32,
                    false,
                    NextGenDtype::Bf16,
                )
                .unwrap();
                let cmd = rec.finish().unwrap();
                ctx.submit_and_wait(&cmd).unwrap();
                let raw = ctx.download_from_device(&out_dev, 0, n * out_stride_u16 * 2).unwrap();
                let got: &[u16] = bytemuck::cast_slice(&raw);
                for t in 0..n {
                    for r in 0..m {
                        let exp = exact_bf16_dot_rne(
                            &w_raw[r * k..(r + 1) * k],
                            &x_raw[t * x_stride_u16..t * x_stride_u16 + k],
                            None,
                        );
                        assert_eq!(
                            got[t * out_stride_u16 + r],
                            exp,
                            "Format 1 SWAR heavy shifted-tail/B1/cold/CSR/shift mismatch n={n} tok={t} row={r}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_drift3_sibling_row_stacking_bit_exact_n1_and_n16() {
        use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
        use crate::next_gen_codec::FormatId as CodecFormatId;
        use crate::next_gen_runtime::abi::{FormatId, NextGenDtype};
        use crate::next_gen_runtime::backbone_ops::{
            record_swiglu_mul_bf16, record_swiglu_mul_bf16_packed,
        };
        use crate::next_gen_runtime::buffer_arena::{
            stack_sibling_weight_buffers, LoadedNextGenWeight,
        };
        use crate::next_gen_runtime::dispatch_matrix::{record_linear_bf16, MatrixDispatchScratch};
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
        use std::sync::Arc;

        let splitmix64 = |mut x: u64| -> u64 {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };

        let ctx = NextGenVulkanContext::new().expect("Vulkan context");
        let k = 256usize;
        let sibling_ms = [64usize, 32usize, 32usize]; // {Q, K, V} style, all % 16 == 0
        let total_m: usize = sibling_ms.iter().sum();

        for &fmt in &[
            FormatId::Bf16ChainedPopcount12OctSplitDraft,
            FormatId::Bf16ChainedPopcount12OctDirect,
            FormatId::Bf16Swar4Lane12OctDirect,
        ] {
            let mut w_all: Vec<u16> = Vec::with_capacity(total_m * k);
            let mut encoded_b1: Vec<Vec<u8>> = Vec::new();
            let mut encoded_b2: Vec<Option<Vec<u8>>> = Vec::new();

            for (si, &m_s) in sibling_ms.iter().enumerate() {
                let mut w_raw = vec![0u16; m_s * k];
                for r in 0..m_s {
                    for c in 0..k {
                        let h = splitmix64(((si * 10_000 + r) * k + c) as u64 + 0x333_0001);
                        let sign = if ((h >> 30) & 1) != 0 { 0x8000u16 } else { 0u16 };
                        // Mix CSR entries on siblings 0 and 2, zero CSR entries on sibling 1!
                        let exp = if si != 1 && (h % 97) == 0 {
                            146u16 // extreme outlier -> Row-CSR
                        } else {
                            127u16 - ((h >> 8) % 9) as u16
                        };
                        w_raw[r * k + c] = sign | (exp << 7) | ((h & 0x7F) as u16);
                    }
                }
                w_all.extend_from_slice(&w_raw);
                let opts = Bf16EncodeOptions {
                    format_id: match fmt {
                        FormatId::Bf16ChainedPopcount12OctSplitDraft => {
                            CodecFormatId::Bf16ChainedPopcount12OctSplitDraft
                        }
                        FormatId::Bf16ChainedPopcount12OctDirect => {
                            CodecFormatId::Bf16ChainedPopcount12OctDirect
                        }
                        _ => CodecFormatId::Bf16Swar4Lane12OctDirect,
                    },
                    has_o1_row_offsets: false,
                    emit_funnel_norms: false,
                    has_column_shift: false,
                    plane_a_is_8bit: false,
                };
                let enc = encode_bf16_tensor(&w_raw, 1, m_s, k, &[], opts).unwrap();
                encoded_b1.push(bytemuck::cast_slice(&enc.buf1_u32).to_vec());
                encoded_b2.push(enc.buf2_u32.as_ref().map(|v| bytemuck::cast_slice(v).to_vec()));
            }

            let pairs: Vec<(&[u8], Option<&[u8]>)> = encoded_b1
                .iter()
                .zip(encoded_b2.iter())
                .map(|(b1, b2)| (b1.as_slice(), b2.as_deref()))
                .collect();
            let (stacked_h1, stacked_b1, stacked_b2) =
                stack_sibling_weight_buffers(&pairs).expect("stack_sibling_weight_buffers");
            assert_eq!(stacked_h1.orig_m as usize, total_m);
            assert_eq!(stacked_h1.orig_k as usize, k);

            let w_buf1 = Arc::new(ctx.alloc_and_upload_device(&stacked_b1).unwrap());
            let (h2_opt, w_buf2) = if let Some((h2, b2)) = stacked_b2 {
                (Some(h2), Some(Arc::new(ctx.alloc_and_upload_device(&b2).unwrap())))
            } else {
                (None, None)
            };
            let stacked_weight = LoadedNextGenWeight {
                logical_name: format!("test_stacked_{:?}", fmt),
                format_id: fmt,
                orig_dtype: "BF16".to_string(),
                orig_shape: vec![total_m, k],
                buf1_header: Some(stacked_h1),
                buf2_header: h2_opt,
                weight_buf1: w_buf1,
                weight_buf2: w_buf2,
                column_shift_buf: None,
                paired_perm_group: None,
            };

            for &n in &[1usize, 16usize] {
                let mut x_raw = vec![0u16; n * k];
                for t in 0..n {
                    for c in 0..k {
                        let h = splitmix64((t * k + c) as u64 + 0x333_0009);
                        let sign = if ((h >> 30) & 1) != 0 { 0x8000u16 } else { 0u16 };
                        let exp = 127u16 - ((h >> 8) % 8) as u16;
                        x_raw[t * k + c] = sign | (exp << 7) | ((h & 0x7F) as u16);
                    }
                }
                let x_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_raw)).unwrap();
                let out_dev = ctx.allocator.alloc_device_buffer(n * total_m * 2).unwrap();
                let mut scratch =
                    MatrixDispatchScratch::allocate(&ctx, n as u32, k as u32, total_m as u32)
                        .unwrap();
                let mut rec = ctx.begin_recording(true).unwrap();
                record_linear_bf16(
                    &ctx,
                    &mut rec,
                    &mut scratch,
                    &stacked_weight,
                    BufferBinding::whole(&x_dev),
                    None,
                    BufferBinding::whole(&out_dev),
                    n as u32,
                    false,
                    NextGenDtype::Bf16,
                )
                .unwrap();
                let cmd = rec.finish().unwrap();
                ctx.submit_and_wait(&cmd).unwrap();
                let raw = ctx.download_from_device(&out_dev, 0, n * total_m * 2).unwrap();
                let got: &[u16] = bytemuck::cast_slice(&raw);
                for t in 0..n {
                    for r in 0..total_m {
                        let exp = exact_bf16_dot_rne(
                            &w_all[r * k..(r + 1) * k],
                            &x_raw[t * k..(t + 1) * k],
                            None,
                        );
                        assert_eq!(
                            got[t * total_m + r],
                            exp,
                            "Drift 3 stacked mismatch fmt={:?} n={n} tok={t} row={r}",
                            fmt
                        );
                    }
                }
            }
        }

        // Verify `elem_swiglu_mul` packed `[N, 2*D]` (`flags = 8`) matches separate `[N, D]` + `[N, D]` bit-for-bit!
        let n_sw = 16usize;
        let d_sw = 128usize;
        let mut gate_sep = vec![0u16; n_sw * d_sw];
        let mut up_sep = vec![0u16; n_sw * d_sw];
        let mut packed_gu = vec![0u16; n_sw * 2 * d_sw];
        for t in 0..n_sw {
            for c in 0..d_sw {
                let hg = splitmix64((t * d_sw + c) as u64 + 0x555_0001);
                let hu = splitmix64((t * d_sw + c) as u64 + 0x555_0002);
                let g = (((hg >> 30) & 1) as u16) << 15 | ((126u16 + ((hg >> 8) % 3) as u16) << 7) | ((hg & 0x7F) as u16);
                let u = (((hu >> 30) & 1) as u16) << 15 | ((126u16 + ((hu >> 8) % 3) as u16) << 7) | ((hu & 0x7F) as u16);
                gate_sep[t * d_sw + c] = g;
                up_sep[t * d_sw + c] = u;
                packed_gu[t * 2 * d_sw + c] = g;
                packed_gu[t * 2 * d_sw + d_sw + c] = u;
            }
        }
        let g_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&gate_sep)).unwrap();
        let u_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&up_sep)).unwrap();
        let p_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&packed_gu)).unwrap();
        let out_sep = ctx.allocator.alloc_device_buffer(n_sw * d_sw * 2).unwrap();
        let out_pk = ctx.allocator.alloc_device_buffer(n_sw * d_sw * 2).unwrap();
        let mut rec = ctx.begin_recording(true).unwrap();
        record_swiglu_mul_bf16(
            &ctx,
            &mut rec,
            BufferBinding::whole(&g_dev),
            BufferBinding::whole(&u_dev),
            BufferBinding::whole(&out_sep),
            n_sw as u32,
            d_sw as u32,
        )
        .unwrap();
        record_swiglu_mul_bf16_packed(
            &ctx,
            &mut rec,
            BufferBinding::whole(&p_dev),
            BufferBinding::whole(&out_pk),
            n_sw as u32,
            d_sw as u32,
        )
        .unwrap();
        let cmd = rec.finish().unwrap();
        ctx.submit_and_wait(&cmd).unwrap();
        let got_sep = ctx.download_from_device(&out_sep, 0, n_sw * d_sw * 2).unwrap();
        let got_pk = ctx.download_from_device(&out_pk, 0, n_sw * d_sw * 2).unwrap();
        assert_eq!(got_sep, got_pk, "packed SwiGLU must match separate SwiGLU bit-for-bit");
    }

    /// Drift 5 L2 GPU test: simulate a Core Vulkan 1.3 device (`COOP_MAT = 0`, `INT_DOT = 0`,
    /// `max_compute_work_group_invocations = 128`) and verify bit-exact fallback routing across:
    ///   - `Passthrough` (`N = 1, 8`) via `gemv_bf16_passthrough` at `WG = 128` (`0` DotProduct, `0` CoopMat)
    ///   - `Format 1` / `Format 2` / `Format 4` (`N = 1, 8`) via multi-token `gemv_bf16_full` (`0` CoopMat, `0` DotProduct)
    ///   - `3D MoE Passthrough` (`N = 1, 4`) via `moe_gemm_3d_bf16_passthrough` at `WG = 128` (`0` DotProduct)
    ///   - `lm_head ExactFunnel` (`N = 1, 4`) via `gemv_bf16_draft` + `funnel_pass2_filter` + `funnel_pass3_survivors` (`0` CoopMat, `0` DotProduct)
    #[test]
    fn test_drift5_core13_fallback_routing_bit_exact() {
        use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
        use crate::next_gen_codec::binary_format::FormatId as CodecFormatId;
        use crate::next_gen_runtime::abi::{
            Buffer1Header, Buffer2Header, FormatId, NextGenDtype, NEXTGEN_STORAGE_FLAG_COOP_MAT,
            NEXTGEN_STORAGE_FLAG_INT_DOT,
        };
        use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
        use crate::next_gen_runtime::dispatch_matrix::{
            record_linear_bf16, record_moe_3d_bf16, MatrixDispatchScratch,
        };
        use crate::next_gen_runtime::embed_and_lm_head::{
            record_lm_head_exact_funnel_bf16, ExactFunnelScratch,
        };
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
        use std::sync::Arc;

        fn splitmix64(mut x: u64) -> u64 {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        }

        let mut ctx = NextGenVulkanContext::new().expect("Vulkan 1.3 context");
        {
            let ctx_mut = Arc::get_mut(&mut ctx).expect("unique NextGenVulkanContext");
            ctx_mut.base_spec.storage_flags &=
                !(NEXTGEN_STORAGE_FLAG_COOP_MAT | NEXTGEN_STORAGE_FLAG_INT_DOT);
            ctx_mut.caps.max_compute_work_group_invocations = 128;
            ctx_mut.base_spec.local_size_x = ctx_mut.base_spec.local_size_x.min(128);
        }

        let m = 32usize;
        let k = 128usize;
        let x_stride_u16 = (k + 1) & !1;
        let out_stride_u16 = (m + 1) & !1;

        let mut w_raw = vec![0u16; m * k];
        for r in 0..m {
            for c in 0..k {
                let h = splitmix64((r * k + c) as u64 + 0xD5_0001);
                let sign = if ((h >> 30) & 1) != 0 { 0x8000u16 } else { 0u16 };
                let drop = ((h >> 8) % 10) as u16;
                w_raw[r * k + c] = sign | ((127u16 - drop) << 7) | ((h & 0x7F) as u16);
            }
        }

        // 1. Passthrough (N = 1, 8) at WG = 128 (`0` CoopMat, `0` DotProduct)
        let w_pass = LoadedNextGenWeight {
            logical_name: "drift5.passthrough".to_string(),
            format_id: FormatId::Passthrough,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![m, k],
            buf1_header: None,
            buf2_header: None,
            weight_buf1: Arc::new(
                ctx.alloc_and_upload_device(bytemuck::cast_slice(&w_raw))
                    .unwrap(),
            ),
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        };
        for &n in &[1usize, 8usize] {
            let mut x_raw = vec![0u16; n * x_stride_u16];
            for t in 0..n {
                for c in 0..k {
                    let h = splitmix64((t * k + c) as u64 + 0xD5_0002);
                    let sign = if ((h >> 29) & 1) != 0 { 0x8000u16 } else { 0u16 };
                    let drop = ((h >> 8) % 9) as u16;
                    x_raw[t * x_stride_u16 + c] =
                        sign | ((128u16 - drop) << 7) | ((h & 0x7F) as u16);
                }
            }
            let x_dev = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&x_raw))
                .unwrap();
            let out_dev = ctx
                .allocator
                .alloc_device_buffer(n * out_stride_u16 * 2)
                .unwrap();
            let mut scratch =
                MatrixDispatchScratch::allocate(&ctx, n as u32, k as u32, m as u32).unwrap();
            let mut rec = ctx.begin_recording(true).unwrap();
            record_linear_bf16(
                &ctx,
                &mut rec,
                &mut scratch,
                &w_pass,
                BufferBinding::whole(&x_dev),
                None,
                BufferBinding::whole(&out_dev),
                n as u32,
                false,
                NextGenDtype::Bf16,
            )
            .unwrap();
            let cmd = rec.finish().unwrap();
            ctx.submit_and_wait(&cmd).unwrap();
            let raw = ctx
                .download_from_device(&out_dev, 0, n * out_stride_u16 * 2)
                .unwrap();
            let got: &[u16] = bytemuck::cast_slice(&raw);
            for t in 0..n {
                for r in 0..m {
                    let exp = exact_bf16_dot_rne(
                        &w_raw[r * k..(r + 1) * k],
                        &x_raw[t * x_stride_u16..t * x_stride_u16 + k],
                        None,
                    );
                    assert_eq!(
                        got[t * out_stride_u16 + r],
                        exp,
                        "Drift 5 Core-1.3 Passthrough mismatch n={n} tok={t} row={r}"
                    );
                }
            }
        }

        // 2. Format 1, Format 2, Format 4 at N = 1 and N = 8 (`0` CoopMat, `0` DotProduct)
        for &(codec_fmt, fmt) in &[
            (
                CodecFormatId::Bf16ChainedPopcount12OctSplitDraft,
                FormatId::Bf16ChainedPopcount12OctSplitDraft,
            ),
            (
                CodecFormatId::Bf16ChainedPopcount12OctDirect,
                FormatId::Bf16ChainedPopcount12OctDirect,
            ),
            (
                CodecFormatId::Bf16Swar4Lane12OctDirect,
                FormatId::Bf16Swar4Lane12OctDirect,
            ),
        ] {
            let enc = encode_bf16_tensor(
                &w_raw,
                1,
                m,
                k,
                &[],
                Bf16EncodeOptions {
                    format_id: codec_fmt,
                    has_o1_row_offsets: false,
                    plane_a_is_8bit: false,
                    emit_funnel_norms: false,
                    has_column_shift: false,
                },
            )
            .unwrap();
            let b1_bytes: &[u8] = bytemuck::cast_slice(&enc.buf1_u32);
            let w_loaded = LoadedNextGenWeight {
                logical_name: format!("drift5.fmt_{fmt:?}"),
                format_id: fmt,
                orig_dtype: "BF16".to_string(),
                orig_shape: vec![m, k],
                buf1_header: Some(Buffer1Header::parse_bytes(b1_bytes).unwrap()),
                buf2_header: enc
                    .buf2_u32
                    .as_ref()
                    .map(|b2| Buffer2Header::parse_bytes(bytemuck::cast_slice(b2)).unwrap()),
                weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1_bytes).unwrap()),
                weight_buf2: enc
                    .buf2_u32
                    .as_ref()
                    .map(|b2| Arc::new(ctx.alloc_and_upload_device(bytemuck::cast_slice(b2)).unwrap())),
                column_shift_buf: None,
                paired_perm_group: None,
            };
            for &n in &[1usize, 8usize] {
                let mut x_raw = vec![0u16; n * x_stride_u16];
                for t in 0..n {
                    for c in 0..k {
                        let h = splitmix64((t * k + c) as u64 + 0xD5_0003);
                        let sign = if ((h >> 28) & 1) != 0 { 0x8000u16 } else { 0u16 };
                        let drop = ((h >> 8) % 9) as u16;
                        x_raw[t * x_stride_u16 + c] =
                            sign | ((128u16 - drop) << 7) | ((h & 0x7F) as u16);
                    }
                }
                let x_dev = ctx
                    .alloc_and_upload_device(bytemuck::cast_slice(&x_raw))
                    .unwrap();
                let out_dev = ctx
                    .allocator
                    .alloc_device_buffer(n * out_stride_u16 * 2)
                    .unwrap();
                let mut scratch =
                    MatrixDispatchScratch::allocate(&ctx, n as u32, k as u32, m as u32).unwrap();
                let mut rec = ctx.begin_recording(true).unwrap();
                record_linear_bf16(
                    &ctx,
                    &mut rec,
                    &mut scratch,
                    &w_loaded,
                    BufferBinding::whole(&x_dev),
                    None,
                    BufferBinding::whole(&out_dev),
                    n as u32,
                    false,
                    NextGenDtype::Bf16,
                )
                .unwrap();
                let cmd = rec.finish().unwrap();
                ctx.submit_and_wait(&cmd).unwrap();
                let raw = ctx
                    .download_from_device(&out_dev, 0, n * out_stride_u16 * 2)
                    .unwrap();
                let got: &[u16] = bytemuck::cast_slice(&raw);
                for t in 0..n {
                    for r in 0..m {
                        let exp = exact_bf16_dot_rne(
                            &w_raw[r * k..(r + 1) * k],
                            &x_raw[t * x_stride_u16..t * x_stride_u16 + k],
                            None,
                        );
                        assert_eq!(
                            got[t * out_stride_u16 + r],
                            exp,
                            "Drift 5 Core-1.3 {fmt:?} mismatch n={n} tok={t} row={r}"
                        );
                    }
                }
            }
        }

        // 3. 3D MoE Passthrough at WG = 128 (`0` DotProduct)
        let num_experts = 2usize;
        let mut moe_w = vec![0u16; num_experts * m * k];
        for i in 0..moe_w.len() {
            let h = splitmix64(i as u64 + 0xD5_0004);
            let sign = if ((h >> 30) & 1) != 0 { 0x8000u16 } else { 0u16 };
            let drop = ((h >> 8) % 9) as u16;
            moe_w[i] = sign | ((127u16 - drop) << 7) | ((h & 0x7F) as u16);
        }
        let moe_pass = LoadedNextGenWeight {
            logical_name: "drift5.moe_passthrough".to_string(),
            format_id: FormatId::Passthrough,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![num_experts, m, k],
            buf1_header: None,
            buf2_header: None,
            weight_buf1: Arc::new(
                ctx.alloc_and_upload_device(bytemuck::cast_slice(&moe_w))
                    .unwrap(),
            ),
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        };
        let n_tok = 2usize;
        let mut x_moe = vec![0u16; n_tok * x_stride_u16];
        for i in 0..x_moe.len() {
            let h = splitmix64(i as u64 + 0xD5_0005);
            let sign = if ((h >> 30) & 1) != 0 { 0x8000u16 } else { 0u16 };
            let drop = ((h >> 8) % 8) as u16;
            x_moe[i] = sign | ((128u16 - drop) << 7) | ((h & 0x7F) as u16);
        }
        let routes: Vec<u32> = vec![0, 0, 0, 1, 1, 1, 1, 0]; // 4 assignments: (tok, expert)
        let x_moe_dev = ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&x_moe))
            .unwrap();
        let routes_dev = ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&routes))
            .unwrap();
        let out_moe_dev = ctx
            .allocator
            .alloc_device_buffer(4 * out_stride_u16 * 2)
            .unwrap();
        let mut moe_scratch =
            MatrixDispatchScratch::allocate(&ctx, 4, k as u32, m as u32).unwrap();
        let mut rec = ctx.begin_recording(true).unwrap();
        record_moe_3d_bf16(
            &ctx,
            &mut rec,
            &mut moe_scratch,
            &moe_pass,
            BufferBinding::whole(&x_moe_dev),
            BufferBinding::whole(&routes_dev),
            0,
            BufferBinding::whole(&out_moe_dev),
            n_tok as u32,
            4,
            NextGenDtype::Bf16,
        )
        .unwrap();
        let cmd = rec.finish().unwrap();
        ctx.submit_and_wait(&cmd).unwrap();
        let got_moe_bytes = ctx
            .download_from_device(&out_moe_dev, 0, 4 * out_stride_u16 * 2)
            .unwrap();
        let got_moe: &[u16] = bytemuck::cast_slice(&got_moe_bytes);
        for a in 0..4usize {
            let tok = routes[a * 2] as usize;
            let exp_id = routes[a * 2 + 1] as usize;
            for r in 0..m {
                let w_off = (exp_id * m + r) * k;
                let exp = exact_bf16_dot_rne(
                    &moe_w[w_off..w_off + k],
                    &x_moe[tok * x_stride_u16..tok * x_stride_u16 + k],
                    None,
                );
                assert_eq!(
                    got_moe[a * out_stride_u16 + r],
                    exp,
                    "Drift 5 Core-1.3 MoE Passthrough mismatch assign={a} row={r}"
                );
            }
        }

        // 4. lm_head ExactFunnel (N = 1, 4) with `COOP_MAT = 0` and `INT_DOT = 0`
        let enc_lm = encode_bf16_tensor(
            &w_raw,
            1,
            m,
            k,
            &[],
            Bf16EncodeOptions {
                format_id: CodecFormatId::Bf16ChainedPopcount12OctDirect,
                has_o1_row_offsets: true,
                plane_a_is_8bit: true,
                emit_funnel_norms: true,
                has_column_shift: false,
            },
        )
        .unwrap();
        let lm_b1_bytes: &[u8] = bytemuck::cast_slice(&enc_lm.buf1_u32);
        let lm_loaded = LoadedNextGenWeight {
            logical_name: "drift5.lm_head".to_string(),
            format_id: FormatId::Bf16ChainedPopcount12OctDirect,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![m, k],
            buf1_header: Some(Buffer1Header::parse_bytes(lm_b1_bytes).unwrap()),
            buf2_header: None,
            weight_buf1: Arc::new(ctx.alloc_and_upload_device(lm_b1_bytes).unwrap()),
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        };
        for &n in &[1usize, 4usize] {
            let mut x_raw = vec![0u16; n * x_stride_u16];
            for t in 0..n {
                for c in 0..k {
                    let h = splitmix64((t * k + c) as u64 + 0xD5_0006);
                    let sign = if ((h >> 27) & 1) != 0 { 0x8000u16 } else { 0u16 };
                    let drop = ((h >> 8) % 8) as u16;
                    x_raw[t * x_stride_u16 + c] =
                        sign | ((128u16 - drop) << 7) | ((h & 0x7F) as u16);
                }
            }
            let x_dev = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&x_raw))
                .unwrap();
            let mut mat_scratch =
                MatrixDispatchScratch::allocate(&ctx, n as u32, k as u32, m as u32).unwrap();
            let funnel_scratch =
                ExactFunnelScratch::allocate(&ctx, n as u32, m as u32).unwrap();
            let mut rec = ctx.begin_recording(true).unwrap();
            record_lm_head_exact_funnel_bf16(
                &ctx,
                &mut rec,
                &mut mat_scratch,
                &funnel_scratch,
                &lm_loaded,
                BufferBinding::whole(&x_dev),
                ctx.dummy_binding(),
                n as u32,
            )
            .unwrap();
            let cmd = rec.finish().unwrap();
            ctx.submit_and_wait(&cmd).unwrap();
            let argmax_bytes = ctx
                .download_from_device(&funnel_scratch.argmax_tokens_buf, 0, n * 4)
                .unwrap();
            let got_argmax: &[u32] = bytemuck::cast_slice(&argmax_bytes);
            for t in 0..n {
                // Pure-integer exact argmax over all `m` rows (0 floats, exact i128 rational sum
                // matching ExactFunnel's FP32 exact logits with zero BF16 truncation drift).
                let x_row = &x_raw[t * x_stride_u16..t * x_stride_u16 + k];
                let mut best_row = 0u32;
                let mut best_sum = i128::MIN;
                for r in 0..m {
                    let w_row = &w_raw[r * k..(r + 1) * k];
                    let mut sum: i128 = 0;
                    // All test exponents are in [118..128], so ex+ew >= -30; shift by (ex+ew+40) >= 10 fits in i128 exactly.
                    for (&wb, &xb) in w_row.iter().zip(x_row.iter()) {
                        let (sw, ew, mw) = bf16_to_exact_dyadic(wb).unwrap();
                        let (sx, ex, mx) = bf16_to_exact_dyadic(xb).unwrap();
                        if mw == 0 || mx == 0 {
                            continue;
                        }
                        let prod = (mw as i128) * (mx as i128);
                        let signed = if sw ^ sx { -prod } else { prod };
                        let sh = (ew + ex + 40) as u32;
                        sum += signed << sh;
                    }
                    if r == 0 || sum > best_sum {
                        best_sum = sum;
                        best_row = r as u32;
                    }
                }
                assert_eq!(
                    got_argmax[t], best_row,
                    "Drift 5 Core-1.3 lm_head ExactFunnel argmax mismatch n={n} tok={t}"
                );
            }
        }
    }

    /// L2 GPU Exactness Test for Zero-Bloat Super-Block `i32` `CoopMat` Verify (`#336` Item 5):
    /// Verifies automatic `Buffer1Header.flags` per-`G`-group encoding (`0` env vars, ragged
    /// `145 x 4098` -> `num_blk64 = 65` -> automatic `G = 16`) plus `G in {1, 4, 8, 16}` overrides
    /// across `batch_size in {4, 8, 16}` (`Split-K`, heavy `delta in {8, 9, 10}`, `B0+B1`, `cold`,
    /// `Row-CSR`, `column_shift`, `bias`) against exact pure-integer `i128` `exact_bf16_dot_rne`
    /// oracle (`0` bit mismatches).
    #[test]
    fn test_l2_gpu_superblock_group_k_verify_exact() {
        use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
        use crate::next_gen_codec::binary_format::{
            pack_column_shifts_i8, FormatId as CodecFormatId, BUF1_FLAG_USE_SWAR_4LANE,
        };
        use crate::next_gen_runtime::abi::{Buffer1Header, Buffer2Header, FormatId, NextGenDtype};
        use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
        use crate::next_gen_runtime::dispatch_matrix::{record_linear_bf16, MatrixDispatchScratch};
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
        use std::sync::Arc;

        fn next_pseudo_random_u64(mut state: u64) -> u64 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut mixed = state;
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            mixed ^ (mixed >> 31)
        }

        let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
        if !spv_dir.join("gemm_bf16_mode_a_swar_coop.spv").is_file()
            || !spv_dir.join("epilogue_mode_a_swar_cold_csr_rne.spv").is_file()
            || !spv_dir.join("act_preslice_bf16.spv").is_file()
        {
            return;
        }
        let vulkan_ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");

        let row_count: usize = 145;
        let col_count: usize = 4098;
        let mut weights_bf16 = vec![0u16; row_count * col_count];
        let column_shifts: Vec<i8> = (0..col_count)
            .map(|col_idx| match col_idx % 5 {
                0 => -2,
                1 => -1,
                2 => 0,
                3 => 2,
                _ => 4,
            })
            .collect();
        for row_idx in 0..row_count {
            for col_idx in 0..col_count {
                let hash_val =
                    next_pseudo_random_u64((row_idx * col_count + col_idx) as u64 + 0x113_3001);
                let sign_bit = if ((hash_val >> 31) & 1) != 0 {
                    0x8000u16
                } else {
                    0u16
                };
                let shift_i32 = column_shifts[col_idx] as i32;
                let weight_exp: i32 = match hash_val % 24 {
                    0 => 115 + shift_i32, // Row-CSR outlier (delta > 10)
                    1..=5 => 127 - (8 + ((hash_val >> 4) % 3) as i32) + shift_i32, // delta in {8, 9, 10}
                    6 => 0,                                                        // +0.0
                    _ => 127 - ((hash_val >> 8) % 8) as i32 + shift_i32,
                };
                weights_bf16[row_idx * col_count + col_idx] = if weight_exp <= 0 {
                    0u16
                } else {
                    sign_bit | ((weight_exp as u16) << 7) | ((hash_val & 0x7F) as u16)
                };
            }
        }
        let bias_bf16: Vec<u16> = (0..row_count)
            .map(|row_idx| {
                let hash_val = next_pseudo_random_u64(row_idx as u64 + 0x113_3009);
                let sign_bit = if (hash_val & 1) != 0 {
                    0x8000u16
                } else {
                    0u16
                };
                let exp_bits = (123u16 + ((hash_val >> 4) % 5) as u16) << 7;
                sign_bit | exp_bits | ((hash_val >> 8) & 0x7F) as u16
            })
            .collect();

        // Automatic per-G-group Mode-A anchor encoding (0 env vars; Wave 1.16 default cap -> G = 2).
        let prev_max_group_k = std::env::var("BITLOCK_NEXTGEN_CODEC_MAX_GROUP_K").ok();
        std::env::remove_var("BITLOCK_NEXTGEN_CODEC_MAX_GROUP_K");
        let encoded = encode_bf16_tensor(
            &weights_bf16,
            1,
            row_count,
            col_count,
            &column_shifts,
            Bf16EncodeOptions {
                format_id: CodecFormatId::Bf16ChainedPopcount12OctSplitDraft,
                has_o1_row_offsets: false,
                plane_a_is_8bit: false,
                emit_funnel_norms: false,
                has_column_shift: true,
            },
        )
        .expect("encode Format 1 SWAR with automatic per-G-group anchor");
        match prev_max_group_k {
            Some(prev_val) => std::env::set_var("BITLOCK_NEXTGEN_CODEC_MAX_GROUP_K", prev_val),
            None => std::env::remove_var("BITLOCK_NEXTGEN_CODEC_MAX_GROUP_K"),
        }
        assert_ne!(encoded.header1.flags & BUF1_FLAG_USE_SWAR_4LANE, 0);

        let buf1_bytes: &[u8] = bytemuck::cast_slice(&encoded.buf1_u32);
        let buf2_bytes: &[u8] = bytemuck::cast_slice(encoded.buf2_u32.as_ref().unwrap());
        let parsed_buf1_header = Buffer1Header::parse_bytes(buf1_bytes).unwrap();
        assert_eq!(
            parsed_buf1_header.group_k_blocks(),
            2,
            "num_blk64=65 must automatically encode Wave 1.16 default group_k_blocks=2 in Buffer1Header.flags"
        );
        let packed_shifts = pack_column_shifts_i8(&column_shifts, (col_count + 63) & !63);
        let loaded_weight = LoadedNextGenWeight {
            logical_name: "wave113b.superblock_auto_group_k".to_string(),
            format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![row_count, col_count],
            buf1_header: Some(parsed_buf1_header),
            buf2_header: Some(Buffer2Header::parse_bytes(buf2_bytes).unwrap()),
            weight_buf1: Arc::new(vulkan_ctx.alloc_and_upload_device(buf1_bytes).unwrap()),
            weight_buf2: Some(Arc::new(vulkan_ctx.alloc_and_upload_device(buf2_bytes).unwrap())),
            column_shift_buf: Some(Arc::new(
                vulkan_ctx
                    .alloc_and_upload_device(bytemuck::cast_slice(&packed_shifts))
                    .unwrap(),
            )),
            paired_perm_group: None,
        };
        let bias_padded_len = (row_count + 1) & !1;
        let mut bias_padded = bias_bf16.clone();
        bias_padded.resize(bias_padded_len, 0u16);
        let bias_dev = vulkan_ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&bias_padded))
            .unwrap();

        let input_stride_u16 = (col_count + 1) & !1;
        let output_stride_u16 = (row_count + 1) & !1;
        let prev_group_k = std::env::var("BITLOCK_NEXTGEN_GROUP_K_BLOCKS").ok();

        for &batch_size in &[4usize, 8, 16] {
            let mut input_bf16 = vec![0u16; batch_size * input_stride_u16];
            for token_idx in 0..batch_size {
                for col_idx in 0..col_count {
                    let hash_val = next_pseudo_random_u64(
                        (token_idx * col_count + col_idx) as u64 + 0x113_3005,
                    );
                    let sign_bit = if ((hash_val >> 30) & 1) != 0 {
                        0x8000u16
                    } else {
                        0u16
                    };
                    let exp_drop = if (hash_val % 53) == 0 {
                        19 + ((hash_val >> 12) % 5) as u16 // trigger cold lane
                    } else {
                        ((hash_val >> 8) % 15) as u16 // trigger B0 + B1 bands
                    };
                    let exp_bits = (128u16 - exp_drop) << 7;
                    input_bf16[token_idx * input_stride_u16 + col_idx] =
                        sign_bit | exp_bits | ((hash_val & 0x7F) as u16);
                }
            }
            let input_dev = vulkan_ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&input_bf16))
                .unwrap();

            // Precompute exact pure-integer i128 RNE reference once per batch_size.
            let mut expected_outputs = vec![0u16; batch_size * row_count];
            for token_idx in 0..batch_size {
                let input_slice = &input_bf16
                    [token_idx * input_stride_u16..token_idx * input_stride_u16 + col_count];
                for row_idx in 0..row_count {
                    let weight_slice =
                        &weights_bf16[row_idx * col_count..(row_idx + 1) * col_count];
                    expected_outputs[token_idx * row_count + row_idx] =
                        exact_bf16_dot_rne(weight_slice, input_slice, Some(bias_bf16[row_idx]));
                }
            }

            // None = automatic Buffer1Header.flags (G = 16, 0 env vars); Some(g) = explicit divisor override.
            for &group_k_override in &[None, Some(1u32), Some(4), Some(8), Some(16)] {
                match group_k_override {
                    Some(group_k_val) => {
                        std::env::set_var("BITLOCK_NEXTGEN_GROUP_K_BLOCKS", group_k_val.to_string())
                    }
                    None => std::env::remove_var("BITLOCK_NEXTGEN_GROUP_K_BLOCKS"),
                }
                let output_dev = vulkan_ctx
                    .allocator
                    .alloc_device_buffer(batch_size * output_stride_u16 * 2)
                    .unwrap();
                let mut dispatch_scratch = MatrixDispatchScratch::allocate(
                    &vulkan_ctx,
                    batch_size as u32,
                    col_count as u32,
                    row_count as u32,
                )
                .unwrap();
                let mut recorder = vulkan_ctx.begin_recording(true).unwrap();
                record_linear_bf16(
                    &vulkan_ctx,
                    &mut recorder,
                    &mut dispatch_scratch,
                    &loaded_weight,
                    BufferBinding::whole(&input_dev),
                    Some(BufferBinding::whole(&bias_dev)),
                    BufferBinding::whole(&output_dev),
                    batch_size as u32,
                    false,
                    NextGenDtype::Bf16,
                )
                .unwrap();
                let command_graph = recorder.finish().unwrap();
                vulkan_ctx.submit_and_wait(&command_graph).unwrap();

                let raw_output = vulkan_ctx
                    .download_from_device(&output_dev, 0, batch_size * output_stride_u16 * 2)
                    .unwrap();
                let gpu_bf16: &[u16] = bytemuck::cast_slice(&raw_output);
                for token_idx in 0..batch_size {
                    for row_idx in 0..row_count {
                        let expected_bf16 = expected_outputs[token_idx * row_count + row_idx];
                        assert_eq!(
                            gpu_bf16[token_idx * output_stride_u16 + row_idx],
                            expected_bf16,
                            "Super-block Verify mismatch group_k_override={group_k_override:?} batch_size={batch_size} token={token_idx} row={row_idx}"
                        );
                    }
                }
            }
        }

        match prev_group_k {
            Some(prev_val) => std::env::set_var("BITLOCK_NEXTGEN_GROUP_K_BLOCKS", prev_val),
            None => std::env::remove_var("BITLOCK_NEXTGEN_GROUP_K_BLOCKS"),
        }
    }

    /// 7-Point L2 GPU Exactness Test for Stage A `BitNest-1R` + `w0_b6`-Tight `1`-Stream `findMSB` `W0`
    /// + Dual-Window Column-Packed `A0|A1` `CoopMat` (`N in {4, 8}`) & Standard `A0+A1` (`N = 16`)
    /// + `16b Tail-CSR` (`> 15`/block overflow to `32b Row-CSR`) + `cold` (`act_delta >= 18`)
    /// + `A2` (`act_delta in [12..17]`) + `col_shift` + `bias` + `Draft` `N = 1` sanity.
    #[test]
    fn test_l2_gpu_bitnest1r_verify_and_draft_exact() {
        use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
        use crate::next_gen_codec::binary_format::{
            pack_column_shifts_i8, FormatId as CodecFormatId, BUF1_FLAG_BITNEST_1R,
            BUF1_FLAG_BUF2_HAS_TAIL_CSR, BUF1_FLAG_W0_B6_TIGHT,
        };
        use crate::next_gen_runtime::abi::{Buffer1Header, Buffer2Header, FormatId, NextGenDtype};
        use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
        use crate::next_gen_runtime::dispatch_matrix::{record_linear_bf16, MatrixDispatchScratch};
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
        use std::sync::Arc;

        fn next_pseudo_random_u64(mut state: u64) -> u64 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut mixed = state;
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            mixed ^ (mixed >> 31)
        }

        let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
        if !spv_dir.join("gemm_bitnest1r_colpacked_a0a1a2_verify_coop.spv").is_file()
            || !spv_dir.join("gemm_bitnest1r_colpacked_a0a1_verify_coop.spv").is_file()
            || !spv_dir.join("gemm_bitnest1r_n16_verify_coop.spv").is_file()
            || !spv_dir.join("epilogue_bitnest1r_cold_csr_rne.spv").is_file()
            || !spv_dir.join("gemv_bf16_draft_bitnest1r.spv").is_file()
            || !spv_dir.join("gemv_bitnest1r_twin_n2_draft.spv").is_file()
            || !spv_dir.join("act_preslice_bf16.spv").is_file()
        {
            return;
        }
        let vulkan_ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");

        let row_count: usize = 145;
        let col_count: usize = 1090;
        let mut weights_bf16 = vec![0u16; row_count * col_count];
        let column_shifts: Vec<i8> = (0..col_count)
            .map(|col_idx| match col_idx % 5 {
                0 => -2,
                1 => -1,
                2 => 0,
                3 => 2,
                _ => 4,
            })
            .collect();
        for row_idx in 0..row_count {
            for col_idx in 0..col_count {
                let hash_val =
                    next_pseudo_random_u64((row_idx * col_count + col_idx) as u64 + 0x120_7001);
                let sign_bit = if ((hash_val >> 31) & 1) != 0 {
                    0x8000u16
                } else {
                    0u16
                };
                let shift_i32 = column_shifts[col_idx] as i32;
                // Force row 3 block 0 to have > 15 Tail-CSR entries (testing tail16 overflow -> 32b Row-CSR)
                // and force peak mantissa 127 (w1 = +-64 inline esc6) on col_idx % 31 == 0.
                let (weight_exp, mant_bits): (i32, u16) = if row_idx == 3 && col_idx < 24 {
                    (127 - 7 + shift_i32, (hash_val & 0x7F) as u16)
                } else if col_idx % 31 == 0 {
                    (127 + shift_i32, 0x7Fu16)
                } else {
                    let exp_val = match hash_val % 24 {
                        0 => 115 + shift_i32,                                          // 32b Row-CSR (delta >= 10)
                        1..=5 => 127 - (6 + ((hash_val >> 4) % 4) as i32) + shift_i32, // 16b Tail-CSR (delta in 6..9)
                        6 => 0,                                                        // +0.0
                        _ => 127 - ((hash_val >> 8) % 6) as i32 + shift_i32,           // 6-octave BitNest-1R core
                    };
                    (exp_val, (hash_val & 0x7F) as u16)
                };
                weights_bf16[row_idx * col_count + col_idx] = if weight_exp <= 0 {
                    0u16
                } else {
                    sign_bit | ((weight_exp as u16) << 7) | mant_bits
                };
            }
        }
        let bias_bf16: Vec<u16> = (0..row_count)
            .map(|row_idx| {
                let hash_val = next_pseudo_random_u64(row_idx as u64 + 0x120_7009);
                let sign_bit = if (hash_val & 1) != 0 {
                    0x8000u16
                } else {
                    0u16
                };
                let exp_bits = (123u16 + ((hash_val >> 4) % 5) as u16) << 7;
                sign_bit | exp_bits | ((hash_val >> 8) & 0x7F) as u16
            })
            .collect();

        let prev_bitnest_env = std::env::var("BITLOCK_NEXT_GEN_BITNEST_1R").ok();
        let prev_max_group_k = std::env::var("BITLOCK_NEXTGEN_CODEC_MAX_GROUP_K").ok();
        std::env::set_var("BITLOCK_NEXT_GEN_BITNEST_1R", "1");
        std::env::remove_var("BITLOCK_NEXTGEN_CODEC_MAX_GROUP_K");
        let encoded = encode_bf16_tensor(
            &weights_bf16,
            1,
            row_count,
            col_count,
            &column_shifts,
            Bf16EncodeOptions {
                format_id: CodecFormatId::Bf16ChainedPopcount12OctSplitDraft,
                has_o1_row_offsets: false,
                plane_a_is_8bit: false,
                emit_funnel_norms: false,
                has_column_shift: true,
            },
        )
        .expect("encode BitNest-1R noUp_G2 tensor");
        match prev_bitnest_env {
            Some(prev_val) => std::env::set_var("BITLOCK_NEXT_GEN_BITNEST_1R", prev_val),
            None => std::env::remove_var("BITLOCK_NEXT_GEN_BITNEST_1R"),
        }
        match prev_max_group_k {
            Some(prev_val) => std::env::set_var("BITLOCK_NEXTGEN_CODEC_MAX_GROUP_K", prev_val),
            None => std::env::remove_var("BITLOCK_NEXTGEN_CODEC_MAX_GROUP_K"),
        }

        assert_ne!(encoded.header1.flags & BUF1_FLAG_BITNEST_1R, 0);
        assert_ne!(encoded.header1.flags & BUF1_FLAG_W0_B6_TIGHT, 0);
        assert_ne!(encoded.header1.flags & BUF1_FLAG_BUF2_HAS_TAIL_CSR, 0);

        let buf1_bytes: &[u8] = bytemuck::cast_slice(&encoded.buf1_u32);
        let buf2_bytes: &[u8] = bytemuck::cast_slice(encoded.buf2_u32.as_ref().unwrap());
        let parsed_buf1_header = Buffer1Header::parse_bytes(buf1_bytes).unwrap();
        assert_eq!(parsed_buf1_header.group_k_blocks(), 2);
        let packed_shifts = pack_column_shifts_i8(&column_shifts, (col_count + 63) & !63);
        let loaded_weight = LoadedNextGenWeight {
            logical_name: "wave121.bitnest1r_l2_exact".to_string(),
            format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![row_count, col_count],
            buf1_header: Some(parsed_buf1_header),
            buf2_header: Some(Buffer2Header::parse_bytes(buf2_bytes).unwrap()),
            weight_buf1: Arc::new(vulkan_ctx.alloc_and_upload_device(buf1_bytes).unwrap()),
            weight_buf2: Some(Arc::new(vulkan_ctx.alloc_and_upload_device(buf2_bytes).unwrap())),
            column_shift_buf: Some(Arc::new(
                vulkan_ctx
                    .alloc_and_upload_device(bytemuck::cast_slice(&packed_shifts))
                    .unwrap(),
            )),
            paired_perm_group: None,
        };
        let bias_padded_len = (row_count + 1) & !1;
        let mut bias_padded = bias_bf16.clone();
        bias_padded.resize(bias_padded_len, 0u16);
        let bias_dev = vulkan_ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&bias_padded))
            .unwrap();

        let input_stride_u16 = (col_count + 1) & !1;
        let output_stride_u16 = (row_count + 1) & !1;

        // Verify N in {1, 4, 8, 16}: N=1 direct_n1 + N=4 Triple-Window A0|A1|A2 + N=8 Dual-Window A0|A1 + N=16 Standard + A2 + cold
        for &batch_size in &[1usize, 4, 8, 16] {
            let mut input_bf16 = vec![0u16; batch_size * input_stride_u16];
            for token_idx in 0..batch_size {
                for col_idx in 0..col_count {
                    let hash_val = next_pseudo_random_u64(
                        (token_idx * col_count + col_idx) as u64 + 0x120_7005,
                    );
                    let sign_bit = if ((hash_val >> 30) & 1) != 0 {
                        0x8000u16
                    } else {
                        0u16
                    };
                    let exp_drop = if (hash_val % 53) == 0 {
                        19 + ((hash_val >> 12) % 5) as u16 // trigger cold (act_delta >= 18)
                    } else if (hash_val % 29) == 0 {
                        12 + ((hash_val >> 12) % 6) as u16 // trigger A2 (act_delta in 12..17)
                    } else {
                        ((hash_val >> 8) % 12) as u16 // trigger A0 + A1 (act_delta in 0..11)
                    };
                    let exp_bits = (128u16 - exp_drop) << 7;
                    input_bf16[token_idx * input_stride_u16 + col_idx] =
                        sign_bit | exp_bits | ((hash_val & 0x7F) as u16);
                }
            }
            let input_dev = vulkan_ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&input_bf16))
                .unwrap();

            let mut expected_outputs = vec![0u16; batch_size * row_count];
            for token_idx in 0..batch_size {
                let input_slice = &input_bf16
                    [token_idx * input_stride_u16..token_idx * input_stride_u16 + col_count];
                for row_idx in 0..row_count {
                    let weight_slice =
                        &weights_bf16[row_idx * col_count..(row_idx + 1) * col_count];
                    expected_outputs[token_idx * row_count + row_idx] =
                        exact_bf16_dot_rne(weight_slice, input_slice, Some(bias_bf16[row_idx]));
                }
            }

            let output_dev = vulkan_ctx
                .allocator
                .alloc_device_buffer(batch_size * output_stride_u16 * 2)
                .unwrap();
            let mut dispatch_scratch = MatrixDispatchScratch::allocate(
                &vulkan_ctx,
                batch_size as u32,
                col_count as u32,
                row_count as u32,
            )
            .unwrap();
            let mut recorder = vulkan_ctx.begin_recording(true).unwrap();
            record_linear_bf16(
                &vulkan_ctx,
                &mut recorder,
                &mut dispatch_scratch,
                &loaded_weight,
                BufferBinding::whole(&input_dev),
                Some(BufferBinding::whole(&bias_dev)),
                BufferBinding::whole(&output_dev),
                batch_size as u32,
                false,
                NextGenDtype::Bf16,
            )
            .unwrap();
            let command_graph = recorder.finish().unwrap();
            vulkan_ctx.submit_and_wait(&command_graph).unwrap();

            let raw_output = vulkan_ctx
                .download_from_device(&output_dev, 0, batch_size * output_stride_u16 * 2)
                .unwrap();
            let gpu_bf16: &[u16] = bytemuck::cast_slice(&raw_output);
            for token_idx in 0..batch_size {
                for row_idx in 0..row_count {
                    let expected_bf16 = expected_outputs[token_idx * row_count + row_idx];
                    assert_eq!(
                        gpu_bf16[token_idx * output_stride_u16 + row_idx],
                        expected_bf16,
                        "BitNest-1R Verify mismatch batch_size={batch_size} token={token_idx} row={row_idx}"
                    );
                }
            }
        }

        // Draft N in {1, 2} sanity: verify gemv_bf16_draft_bitnest1r (N=1) and gemv_bitnest1r_twin_n2_draft (N=2)
        for &draft_batch_size in &[1usize, 2] {
            let mut draft_input_bf16 = vec![0u16; draft_batch_size * input_stride_u16];
            for token_idx in 0..draft_batch_size {
                for col_idx in 0..col_count {
                    let hash_val = next_pseudo_random_u64(
                        (token_idx * col_count + col_idx) as u64 + 0x120_7099,
                    );
                    let sign_bit = if ((hash_val >> 30) & 1) != 0 {
                        0x8000u16
                    } else {
                        0u16
                    };
                    let exp_bits = (128u16 - ((hash_val >> 8) % 6) as u16) << 7;
                    draft_input_bf16[token_idx * input_stride_u16 + col_idx] =
                        sign_bit | exp_bits | ((hash_val & 0x7F) as u16);
                }
            }
            let draft_input_dev = vulkan_ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&draft_input_bf16))
                .unwrap();
            let draft_output_dev = vulkan_ctx
                .allocator
                .alloc_device_buffer(draft_batch_size * output_stride_u16 * 2)
                .unwrap();
            let mut draft_scratch = MatrixDispatchScratch::allocate(
                &vulkan_ctx,
                draft_batch_size as u32,
                col_count as u32,
                row_count as u32,
            )
            .unwrap();
            let mut draft_recorder = vulkan_ctx.begin_recording(true).unwrap();
            record_linear_bf16(
                &vulkan_ctx,
                &mut draft_recorder,
                &mut draft_scratch,
                &loaded_weight,
                BufferBinding::whole(&draft_input_dev),
                Some(BufferBinding::whole(&bias_dev)),
                BufferBinding::whole(&draft_output_dev),
                draft_batch_size as u32,
                true,
                NextGenDtype::Bf16,
            )
            .unwrap();
            let draft_graph = draft_recorder.finish().unwrap();
            vulkan_ctx.submit_and_wait(&draft_graph).unwrap();
            let raw_draft = vulkan_ctx
                .download_from_device(&draft_output_dev, 0, draft_batch_size * output_stride_u16 * 2)
                .unwrap();
            let gpu_draft_bf16: &[u16] = bytemuck::cast_slice(&raw_draft);
            for token_idx in 0..draft_batch_size {
                let mut nonzero_rows: usize = 0;
                let mut sign_matches: usize = 0;
                let draft_in_slice = &draft_input_bf16
                    [token_idx * input_stride_u16..token_idx * input_stride_u16 + col_count];
                for row_idx in 0..row_count {
                    let draft_val = gpu_draft_bf16[token_idx * output_stride_u16 + row_idx];
                    assert_ne!(
                        (draft_val >> 7) & 0xFF,
                        0xFF,
                        "BitNest-1R Draft emitted NaN/Inf at draft_batch={draft_batch_size} token={token_idx} row={row_idx}"
                    );
                    if (draft_val & 0x7FFF) != 0 {
                        nonzero_rows += 1;
                    }
                    let exact_ref = exact_bf16_dot_rne(
                        &weights_bf16[row_idx * col_count..(row_idx + 1) * col_count],
                        draft_in_slice,
                        Some(bias_bf16[row_idx]),
                    );
                    if ((draft_val ^ exact_ref) & 0x8000) == 0 {
                        sign_matches += 1;
                    }
                }
                assert!(
                    nonzero_rows >= (row_count * 9) / 10,
                    "BitNest-1R Draft nonzero_rows={nonzero_rows} too low (draft_batch={draft_batch_size} token={token_idx})"
                );
                assert!(
                    sign_matches >= (row_count * 8) / 10,
                    "BitNest-1R Draft sign_matches={sign_matches}/{row_count} too low (draft_batch={draft_batch_size} token={token_idx})"
                );
            }
        }
    }

    /// Wave 1.24 `#904` Item 1 Triage Test: isolates `first_diff = 0` across all 4 untested paths:
    /// (a) `N = 13` non-power-of-two prefill (`Bf16` output),
    /// (b) `PC_FLAG_OUT_IS_FP32` output at `N = 13` (used by `lm_head`),
    /// (c) 2-way sibling-stacked `stack_sibling_weight_buffers` (`gate_up` `Tail16` rebasing) at `N = 8` & `N = 13`,
    /// (d) `Draft` `N = 1` exponent-scale accuracy (`|draft_exp - exact_exp| <= 1`, catching any `-264` vs `-272` drift).
    #[test]
    fn test_l2_gpu_bitnest1r_first_diff_triage() {
        use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
        use crate::next_gen_codec::binary_format::{
            pack_column_shifts_i8, FormatId as CodecFormatId,
        };
        use crate::next_gen_runtime::abi::{Buffer1Header, Buffer2Header, FormatId, NextGenDtype};
        use crate::next_gen_runtime::buffer_arena::{
            stack_sibling_weight_buffers, LoadedNextGenWeight,
        };
        use crate::next_gen_runtime::dispatch_matrix::{record_linear_bf16, MatrixDispatchScratch};
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
        use std::sync::Arc;

        fn next_pseudo_random_u64(mut state: u64) -> u64 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut mixed = state;
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            mixed ^ (mixed >> 31)
        }

        let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
        if !spv_dir.join("gemm_bitnest1r_n16_verify_coop.spv").is_file()
            || !spv_dir.join("epilogue_bitnest1r_cold_csr_rne.spv").is_file()
            || !spv_dir.join("gemv_bf16_draft_bitnest1r.spv").is_file()
        {
            return;
        }
        let vulkan_ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");

        let single_rows: usize = 64;
        let col_count: usize = 512;
        let column_shifts: Vec<i8> = (0..col_count)
            .map(|col_idx| match col_idx % 4 {
                0 => -2,
                1 => 0,
                2 => 2,
                _ => 4,
            })
            .collect();

        let make_weights = |seed_offset: u64| -> Vec<u16> {
            let mut weights = vec![0u16; single_rows * col_count];
            for row_idx in 0..single_rows {
                for col_idx in 0..col_count {
                    let hash_val = next_pseudo_random_u64(
                        (row_idx * col_count + col_idx) as u64 + seed_offset,
                    );
                    let sign_bit = if ((hash_val >> 31) & 1) != 0 {
                        0x8000u16
                    } else {
                        0u16
                    };
                    let shift_i32 = column_shifts[col_idx] as i32;
                    let weight_exp: i32 = match hash_val % 20 {
                        0 => 114 + shift_i32,                                          // Row-CSR
                        1..=4 => 127 - (6 + ((hash_val >> 4) % 4) as i32) + shift_i32, // Tail16
                        5 => 0,                                                        // zero
                        _ => 127 - ((hash_val >> 8) % 6) as i32 + shift_i32,           // BitNest-1R core
                    };
                    weights[row_idx * col_count + col_idx] = if weight_exp <= 0 {
                        0u16
                    } else {
                        sign_bit | ((weight_exp as u16) << 7) | ((hash_val & 0x7F) as u16)
                    };
                }
            }
            weights
        };

        let weights_a = make_weights(0x124_1001);
        let weights_b = make_weights(0x124_2002);
        let mut weights_stacked = Vec::with_capacity(2 * single_rows * col_count);
        weights_stacked.extend_from_slice(&weights_a);
        weights_stacked.extend_from_slice(&weights_b);

        let prev_bitnest = std::env::var("BITLOCK_NEXT_GEN_BITNEST_1R").ok();
        let prev_max_g = std::env::var("BITLOCK_NEXTGEN_CODEC_MAX_GROUP_K").ok();
        std::env::set_var("BITLOCK_NEXT_GEN_BITNEST_1R", "1");
        std::env::remove_var("BITLOCK_NEXTGEN_CODEC_MAX_GROUP_K");
        let opts = Bf16EncodeOptions {
            format_id: CodecFormatId::Bf16ChainedPopcount12OctSplitDraft,
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift: true,
        };
        let enc_a = encode_bf16_tensor(&weights_a, 1, single_rows, col_count, &column_shifts, opts)
            .expect("encode A");
        let enc_b = encode_bf16_tensor(&weights_b, 1, single_rows, col_count, &column_shifts, opts)
            .expect("encode B");
        match prev_bitnest {
            Some(prev_val) => std::env::set_var("BITLOCK_NEXT_GEN_BITNEST_1R", prev_val),
            None => std::env::remove_var("BITLOCK_NEXT_GEN_BITNEST_1R"),
        }
        match prev_max_g {
            Some(prev_val) => std::env::set_var("BITLOCK_NEXTGEN_CODEC_MAX_GROUP_K", prev_val),
            None => std::env::remove_var("BITLOCK_NEXTGEN_CODEC_MAX_GROUP_K"),
        }

        let buf1_a: &[u8] = bytemuck::cast_slice(&enc_a.buf1_u32);
        let buf2_a: &[u8] = bytemuck::cast_slice(enc_a.buf2_u32.as_ref().unwrap());
        let buf1_b: &[u8] = bytemuck::cast_slice(&enc_b.buf1_u32);
        let buf2_b: &[u8] = bytemuck::cast_slice(enc_b.buf2_u32.as_ref().unwrap());
        let (stacked_hdr1, stacked_buf1, stacked_buf2_opt) =
            stack_sibling_weight_buffers(&[(buf1_a, Some(buf2_a)), (buf1_b, Some(buf2_b))])
                .expect("stack BitNest-1R siblings");
        let (stacked_hdr2, stacked_buf2) = stacked_buf2_opt.expect("stacked buf2");

        let packed_shifts = pack_column_shifts_i8(&column_shifts, (col_count + 63) & !63);
        let shift_buf = Arc::new(
            vulkan_ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&packed_shifts))
                .unwrap(),
        );
        let single_weight = LoadedNextGenWeight {
            logical_name: "triage.single".to_string(),
            format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![single_rows, col_count],
            buf1_header: Some(Buffer1Header::parse_bytes(buf1_a).unwrap()),
            buf2_header: Some(Buffer2Header::parse_bytes(buf2_a).unwrap()),
            weight_buf1: Arc::new(vulkan_ctx.alloc_and_upload_device(buf1_a).unwrap()),
            weight_buf2: Some(Arc::new(vulkan_ctx.alloc_and_upload_device(buf2_a).unwrap())),
            column_shift_buf: Some(shift_buf.clone()),
            paired_perm_group: None,
        };
        let stacked_weight = LoadedNextGenWeight {
            logical_name: "triage.stacked_2way".to_string(),
            format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![2 * single_rows, col_count],
            buf1_header: Some(stacked_hdr1),
            buf2_header: Some(stacked_hdr2),
            weight_buf1: Arc::new(vulkan_ctx.alloc_and_upload_device(&stacked_buf1).unwrap()),
            weight_buf2: Some(Arc::new(vulkan_ctx.alloc_and_upload_device(&stacked_buf2).unwrap())),
            column_shift_buf: Some(shift_buf),
            paired_perm_group: None,
        };

        let make_inputs = |batch_size: usize| -> Vec<u16> {
            let mut inputs = vec![0u16; batch_size * col_count];
            for token_idx in 0..batch_size {
                for col_idx in 0..col_count {
                    let hash_val = next_pseudo_random_u64(
                        (token_idx * col_count + col_idx) as u64 + 0x124_3003,
                    );
                    let sign_bit = if ((hash_val >> 30) & 1) != 0 {
                        0x8000u16
                    } else {
                        0u16
                    };
                    let exp_drop = if (hash_val % 53) == 0 {
                        19 + ((hash_val >> 12) % 4) as u16
                    } else if (hash_val % 29) == 0 {
                        12 + ((hash_val >> 12) % 6) as u16
                    } else {
                        ((hash_val >> 8) % 12) as u16
                    };
                    inputs[token_idx * col_count + col_idx] =
                        sign_bit | ((128u16 - exp_drop) << 7) | ((hash_val & 0x7F) as u16);
                }
            }
            inputs
        };

        // (a) Single N = 13 Bf16 + (b) Single N = 13 Fp32
        let inputs_13 = make_inputs(13);
        let inputs_13_dev = vulkan_ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&inputs_13))
            .unwrap();
        let out_bf16_dev = vulkan_ctx
            .allocator
            .alloc_device_buffer(13 * single_rows * 2)
            .unwrap();
        let mut scratch_13 = MatrixDispatchScratch::allocate(
            &vulkan_ctx,
            13,
            col_count as u32,
            single_rows as u32,
        )
        .unwrap();
        let mut rec = vulkan_ctx.begin_recording(true).unwrap();
        record_linear_bf16(
            &vulkan_ctx,
            &mut rec,
            &mut scratch_13,
            &single_weight,
            BufferBinding::whole(&inputs_13_dev),
            None,
            BufferBinding::whole(&out_bf16_dev),
            13,
            false,
            NextGenDtype::Bf16,
        )
        .unwrap();
        vulkan_ctx.submit_and_wait(&rec.finish().unwrap()).unwrap();
        let raw_bf16 = vulkan_ctx
            .download_from_device(&out_bf16_dev, 0, 13 * single_rows * 2)
            .unwrap();
        let gpu_bf16: &[u16] = bytemuck::cast_slice(&raw_bf16);
        for token_idx in 0..13 {
            let in_slice = &inputs_13[token_idx * col_count..(token_idx + 1) * col_count];
            for row_idx in 0..single_rows {
                let expected = exact_bf16_dot_rne(
                    &weights_a[row_idx * col_count..(row_idx + 1) * col_count],
                    in_slice,
                    None,
                );
                assert_eq!(
                    gpu_bf16[token_idx * single_rows + row_idx],
                    expected,
                    "Triage (a) single N=13 Bf16 mismatch token={token_idx} row={row_idx}"
                );
            }
        }

        let out_fp32_dev = vulkan_ctx
            .allocator
            .alloc_device_buffer(13 * single_rows * 4)
            .unwrap();
        let mut rec_f32 = vulkan_ctx.begin_recording(true).unwrap();
        record_linear_bf16(
            &vulkan_ctx,
            &mut rec_f32,
            &mut scratch_13,
            &single_weight,
            BufferBinding::whole(&inputs_13_dev),
            None,
            BufferBinding::whole(&out_fp32_dev),
            13,
            false,
            NextGenDtype::Fp32,
        )
        .unwrap();
        vulkan_ctx.submit_and_wait(&rec_f32.finish().unwrap()).unwrap();
        let raw_fp32 = vulkan_ctx
            .download_from_device(&out_fp32_dev, 0, 13 * single_rows * 4)
            .unwrap();
        let gpu_fp32: &[u32] = bytemuck::cast_slice(&raw_fp32);
        for token_idx in 0..13 {
            let in_slice = &inputs_13[token_idx * col_count..(token_idx + 1) * col_count];
            for row_idx in 0..single_rows {
                let expected_bf16 = exact_bf16_dot_rne(
                    &weights_a[row_idx * col_count..(row_idx + 1) * col_count],
                    in_slice,
                    None,
                );
                let actual_bits = gpu_fp32[token_idx * single_rows + row_idx];
                let round_bias = 0x7FFFu32 + ((actual_bits >> 16) & 1u32);
                let actual_bf16 = (actual_bits.wrapping_add(round_bias) >> 16) as u16;
                let diff_ulp = (actual_bf16 as i32 - expected_bf16 as i32).abs();
                assert!(
                    diff_ulp <= 1,
                    "Triage (b) single N=13 Fp32 mismatch token={token_idx} row={row_idx}: fp32=0x{actual_bits:08x} -> bf16={actual_bf16} vs exact={expected_bf16}"
                );
            }
        }

        // (c) 2-way sibling-stacked gate_up at N = 8 and N = 13
        for &batch_size in &[8usize, 13] {
            let inputs_sib = make_inputs(batch_size);
            let inputs_sib_dev = vulkan_ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&inputs_sib))
                .unwrap();
            let stacked_rows = 2 * single_rows;
            let out_sib_dev = vulkan_ctx
                .allocator
                .alloc_device_buffer(batch_size * stacked_rows * 2)
                .unwrap();
            let mut scratch_sib = MatrixDispatchScratch::allocate(
                &vulkan_ctx,
                batch_size as u32,
                col_count as u32,
                stacked_rows as u32,
            )
            .unwrap();
            let mut rec_sib = vulkan_ctx.begin_recording(true).unwrap();
            record_linear_bf16(
                &vulkan_ctx,
                &mut rec_sib,
                &mut scratch_sib,
                &stacked_weight,
                BufferBinding::whole(&inputs_sib_dev),
                None,
                BufferBinding::whole(&out_sib_dev),
                batch_size as u32,
                false,
                NextGenDtype::Bf16,
            )
            .unwrap();
            vulkan_ctx.submit_and_wait(&rec_sib.finish().unwrap()).unwrap();
            let raw_sib = vulkan_ctx
                .download_from_device(&out_sib_dev, 0, batch_size * stacked_rows * 2)
                .unwrap();
            let gpu_sib: &[u16] = bytemuck::cast_slice(&raw_sib);
            for token_idx in 0..batch_size {
                let in_slice = &inputs_sib[token_idx * col_count..(token_idx + 1) * col_count];
                for row_idx in 0..stacked_rows {
                    let expected = exact_bf16_dot_rne(
                        &weights_stacked[row_idx * col_count..(row_idx + 1) * col_count],
                        in_slice,
                        None,
                    );
                    assert_eq!(
                        gpu_sib[token_idx * stacked_rows + row_idx],
                        expected,
                        "Triage (c) 2-way sibling-stacked mismatch batch={batch_size} token={token_idx} row={row_idx}"
                    );
                }
            }
        }

        // (d) Draft N = 1 exponent-scale check (catches -264 vs -272 2^8 scale bug!)
        let draft_in = make_inputs(1);
        let draft_in_dev = vulkan_ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&draft_in))
            .unwrap();
        let draft_out_dev = vulkan_ctx
            .allocator
            .alloc_device_buffer(single_rows * 2)
            .unwrap();
        let mut draft_scratch = MatrixDispatchScratch::allocate(
            &vulkan_ctx,
            1,
            col_count as u32,
            single_rows as u32,
        )
        .unwrap();
        let mut rec_draft = vulkan_ctx.begin_recording(true).unwrap();
        record_linear_bf16(
            &vulkan_ctx,
            &mut rec_draft,
            &mut draft_scratch,
            &single_weight,
            BufferBinding::whole(&draft_in_dev),
            None,
            BufferBinding::whole(&draft_out_dev),
            1,
            true,
            NextGenDtype::Bf16,
        )
        .unwrap();
        vulkan_ctx.submit_and_wait(&rec_draft.finish().unwrap()).unwrap();
        let raw_draft = vulkan_ctx
            .download_from_device(&draft_out_dev, 0, single_rows * 2)
            .unwrap();
        let gpu_draft: &[u16] = bytemuck::cast_slice(&raw_draft);
        let mut exp_close_count: usize = 0;
        let mut exp_diff_sum: i64 = 0;
        for row_idx in 0..single_rows {
            let expected = exact_bf16_dot_rne(
                &weights_a[row_idx * col_count..(row_idx + 1) * col_count],
                &draft_in,
                None,
            );
            let actual = gpu_draft[row_idx];
            let exp_expected = ((expected >> 7) & 0xFF) as i32;
            let exp_actual = ((actual >> 7) & 0xFF) as i32;
            let diff = exp_actual - exp_expected;
            exp_diff_sum += diff as i64;
            if diff.abs() <= 1 {
                exp_close_count += 1;
            }
        }
        let mean_exp_diff = exp_diff_sum / (single_rows as i64);
        assert!(
            exp_close_count >= (single_rows * 8) / 10,
            "Triage (d) Draft N=1 exponent scale mismatch: exp_close={exp_close_count}/{single_rows}, mean_exp_diff={mean_exp_diff} (expected ~0)"
        );
    }

    /// Wave 1.24 `#904` Item 3 L2 GPU Exactness Test for `FlashProve` Ball-and-Box `BitNest-1R` `lm_head`
    /// (`funnel_bitnest1r_pass1_draft_coop` + `funnel_bitnest1r_pass2_filter` + `funnel_bitnest1r_pass3_survivors`
    /// + `argmax_f32_rows`) across `N in {1, 8, 16}` against exact pure-integer `i128` argmax (`0` flips!).
    #[test]
    fn test_l2_gpu_bitnest1r_flashprove_lm_head_exact() {
        use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
        use crate::next_gen_codec::binary_format::FormatId as CodecFormatId;
        use crate::next_gen_codec::bitnest_1r::{
            compute_bitnest1r_flashprove_row_norms, compute_lm_head_fiber_permutation,
        };
        use crate::next_gen_runtime::abi::{Buffer1Header, Buffer2Header, FormatId};
        use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
        use crate::next_gen_runtime::dispatch_matrix::MatrixDispatchScratch;
        use crate::next_gen_runtime::embed_and_lm_head::{
            record_lm_head_bitnest1r_flashprove_with_perm_bf16, ExactFunnelScratch,
        };
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
        use std::sync::Arc;

        fn next_pseudo_random_u64(mut state: u64) -> u64 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut mixed = state;
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            mixed ^ (mixed >> 31)
        }

        let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
        if !spv_dir.join("funnel_bitnest1r_pass1_draft_coop.spv").is_file()
            || !spv_dir.join("funnel_bitnest1r_pass2_filter.spv").is_file()
            || !spv_dir.join("funnel_bitnest1r_pass3_survivors.spv").is_file()
        {
            return;
        }
        let vulkan_ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");

        let vocab_rows: usize = 256;
        let hidden_cols: usize = 512;
        let mut weights_bf16 = vec![0u16; vocab_rows * hidden_cols];
        for row_idx in 0..vocab_rows {
            for col_idx in 0..hidden_cols {
                let hash_val = next_pseudo_random_u64(
                    (row_idx * hidden_cols + col_idx) as u64 + 0x124_F001,
                );
                let sign_bit = if ((hash_val >> 31) & 1) != 0 {
                    0x8000u16
                } else {
                    0u16
                };
                let weight_exp: i32 = match hash_val % 24 {
                    0 => 114,
                    1..=4 => 127 - (6 + ((hash_val >> 4) % 4) as i32),
                    5 => 0,
                    _ => 127 - ((hash_val >> 8) % 6) as i32,
                };
                weights_bf16[row_idx * hidden_cols + col_idx] = if weight_exp <= 0 {
                    0u16
                } else {
                    sign_bit | ((weight_exp as u16) << 7) | ((hash_val & 0x7F) as u16)
                };
            }
        }

        let column_shifts_i8: Vec<i8> = (0..hidden_cols)
            .map(|col_idx| {
                let hash_val = next_pseudo_random_u64(col_idx as u64 + 0x126_C005);
                ((hash_val % 11) as i8) - 2
            })
            .collect();
        let (fiber_perm_u32, sorted_weights_bf16) = compute_lm_head_fiber_permutation(
            &weights_bf16,
            vocab_rows,
            hidden_cols,
            &column_shifts_i8,
        )
        .expect("compute MatrixBlockFibers lm_head permutation");

        let prev_bitnest = std::env::var("BITLOCK_NEXT_GEN_BITNEST_1R").ok();
        let prev_max_g = std::env::var("BITLOCK_NEXTGEN_CODEC_MAX_GROUP_K").ok();
        std::env::set_var("BITLOCK_NEXT_GEN_BITNEST_1R", "1");
        std::env::remove_var("BITLOCK_NEXTGEN_CODEC_MAX_GROUP_K");
        let encoded = encode_bf16_tensor(
            &sorted_weights_bf16,
            1,
            vocab_rows,
            hidden_cols,
            &column_shifts_i8,
            Bf16EncodeOptions {
                format_id: CodecFormatId::Bf16ChainedPopcount12OctSplitDraft,
                has_o1_row_offsets: false,
                plane_a_is_8bit: false,
                emit_funnel_norms: false,
                has_column_shift: true,
            },
        )
        .expect("encode BitNest-1R lm_head");
        let (norm_ceil_u16, max_anc_u8) = compute_bitnest1r_flashprove_row_norms(
            &sorted_weights_bf16,
            vocab_rows,
            hidden_cols,
            &column_shifts_i8,
        )
        .expect("compute FlashProve norms");
        match prev_bitnest {
            Some(prev_val) => std::env::set_var("BITLOCK_NEXT_GEN_BITNEST_1R", prev_val),
            None => std::env::remove_var("BITLOCK_NEXT_GEN_BITNEST_1R"),
        }
        match prev_max_g {
            Some(prev_val) => std::env::set_var("BITLOCK_NEXTGEN_CODEC_MAX_GROUP_K", prev_val),
            None => std::env::remove_var("BITLOCK_NEXTGEN_CODEC_MAX_GROUP_K"),
        }

        let buf1_bytes: &[u8] = bytemuck::cast_slice(&encoded.buf1_u32);
        let buf2_bytes: &[u8] = bytemuck::cast_slice(encoded.buf2_u32.as_ref().unwrap());
        let shift_bytes: Vec<u8> = column_shifts_i8.iter().map(|&shift| shift as u8).collect();
        let lm_head_weight = LoadedNextGenWeight {
            logical_name: "triage.flashprove_lm_head".to_string(),
            format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![vocab_rows, hidden_cols],
            buf1_header: Some(Buffer1Header::parse_bytes(buf1_bytes).unwrap()),
            buf2_header: Some(Buffer2Header::parse_bytes(buf2_bytes).unwrap()),
            weight_buf1: Arc::new(vulkan_ctx.alloc_and_upload_device(buf1_bytes).unwrap()),
            weight_buf2: Some(Arc::new(vulkan_ctx.alloc_and_upload_device(buf2_bytes).unwrap())),
            column_shift_buf: Some(Arc::new(
                vulkan_ctx.alloc_and_upload_device(&shift_bytes).unwrap(),
            )),
            paired_perm_group: None,
        };
        let norm_ceil_dev = vulkan_ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&norm_ceil_u16))
            .unwrap();
        let max_anc_dev = vulkan_ctx.alloc_and_upload_device(&max_anc_u8).unwrap();
        let fiber_perm_dev = vulkan_ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&fiber_perm_u32))
            .unwrap();

        for &batch_size in &[1usize, 8, 13, 16] {
            let mut hidden_bf16 = vec![0u16; batch_size * hidden_cols];
            for token_idx in 0..batch_size {
                for col_idx in 0..hidden_cols {
                    let hash_val = next_pseudo_random_u64(
                        (token_idx * hidden_cols + col_idx) as u64 + 0x124_F099,
                    );
                    let sign_bit = if ((hash_val >> 30) & 1) != 0 {
                        0x8000u16
                    } else {
                        0u16
                    };
                    let exp_drop = if (hash_val % 41) == 0 {
                        17 + ((hash_val >> 12) % 4) as u16
                    } else {
                        ((hash_val >> 8) % 10) as u16
                    };
                    hidden_bf16[token_idx * hidden_cols + col_idx] =
                        sign_bit | ((128u16 - exp_drop) << 7) | ((hash_val & 0x7F) as u16);
                }
            }
            let hidden_dev = vulkan_ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&hidden_bf16))
                .unwrap();
            let mut mat_scratch = MatrixDispatchScratch::allocate(
                &vulkan_ctx,
                batch_size as u32,
                hidden_cols as u32,
                vocab_rows as u32,
            )
            .unwrap();
            let funnel_scratch = ExactFunnelScratch::allocate(
                &vulkan_ctx,
                vocab_rows as u32,
                batch_size as u32,
            )
            .unwrap();

            let mut recorder = vulkan_ctx.begin_recording(true).unwrap();
            record_lm_head_bitnest1r_flashprove_with_perm_bf16(
                &vulkan_ctx,
                &mut recorder,
                &mut mat_scratch,
                &funnel_scratch,
                &lm_head_weight,
                BufferBinding::whole(&norm_ceil_dev),
                BufferBinding::whole(&max_anc_dev),
                Some(BufferBinding::whole(&fiber_perm_dev)),
                BufferBinding::whole(&hidden_dev),
                batch_size as u32,
            )
            .unwrap();
            vulkan_ctx.submit_and_wait(&recorder.finish().unwrap()).unwrap();

            let argmax_bytes = vulkan_ctx
                .download_from_device(&funnel_scratch.argmax_tokens_buf, 0, batch_size * 4)
                .unwrap();
            let gpu_argmax: &[u32] = bytemuck::cast_slice(&argmax_bytes);

            for token_idx in 0..batch_size {
                let in_slice =
                    &hidden_bf16[token_idx * hidden_cols..(token_idx + 1) * hidden_cols];
                let mut best_row: u32 = 0;
                let mut best_key: i32 = i32::MIN;
                for row_idx in 0..vocab_rows {
                    let bf16_bits = exact_bf16_dot_rne(
                        &weights_bf16[row_idx * hidden_cols..(row_idx + 1) * hidden_cols],
                        in_slice,
                        None,
                    );
                    let ord_key = if (bf16_bits & 0x8000) != 0 {
                        !((bf16_bits & 0x7FFF) as i32)
                    } else {
                        bf16_bits as i32
                    };
                    if row_idx == 0 || ord_key > best_key {
                        best_key = ord_key;
                        best_row = row_idx as u32;
                    }
                }
                assert_eq!(
                    gpu_argmax[token_idx], best_row,
                    "FlashProve lm_head argmax mismatch batch_size={batch_size} token={token_idx}"
                );
            }
        }
    }

    /// Env-gated (`BITLOCK_QWEN3_L0_TRIAGE=1`) real-weights `Qwen3-8B` Layer-0 + `lm_head` (`N = 13`)
    /// GPU exactness triage comparing `BitNest-1R` (with `column_shift [-2..+8]`, `Split-K`,
    /// `MatrixBlockFibers`, and `FlashProve`) against pure-integer `VerbatimPassthrough` (`native_vk`).
    #[test]
    fn test_l2_gpu_bitnest1r_qwen3_l0_real_weights_triage() {
        if std::env::var("BITLOCK_QWEN3_L0_TRIAGE").ok().as_deref() != Some("1") {
            return;
        }
        use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
        use crate::next_gen_codec::binary_format::FormatId as CodecFormatId;
        use crate::next_gen_codec::channel_copermute::{
            compute_column_exponent_permutation_bf16, permute_cols_bf16, permute_rows_bf16,
        };
        use crate::next_gen_codec::column_shift::compute_candidate_column_shift_bf16;
        use crate::next_gen_codec::safetensors_io::LoadedSafetensors;
        use crate::next_gen_runtime::abi::{Buffer1Header, Buffer2Header, FormatId, NextGenDtype};
        use crate::next_gen_runtime::backbone_ops::record_rmsnorm_bf16;
        use crate::next_gen_runtime::buffer_arena::{
            stack_sibling_weight_buffers, LoadedNextGenWeight,
        };
        use crate::next_gen_runtime::dispatch_matrix::{
            record_linear_bf16, record_linear_bf16_siblings, MatrixDispatchScratch,
        };
        use crate::next_gen_runtime::embed_and_lm_head::record_embed_gather_bf16;
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
        use std::path::Path;
        use std::sync::Arc;

        let model_dir = Path::new("/mnt/models/Qwen--Qwen3-8B");
        let shard1 = LoadedSafetensors::open(&model_dir.join("model-00001-of-00005.safetensors"))
            .expect("open shard 1");
        let vulkan_ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");
        let prompt_tokens: [u32; 13] = [
            840, 20772, 1246, 3637, 95549, 20118, 279, 3015, 10775, 304, 825, 11652, 25,
        ];
        let batch_size: usize = prompt_tokens.len();

        let prev_bitnest = std::env::var("BITLOCK_NEXT_GEN_BITNEST_1R").ok();
        std::env::set_var("BITLOCK_NEXT_GEN_BITNEST_1R", "1");

        let read_bf16_tensor = |name: &str| -> (usize, usize, Vec<u16>, &[u8]) {
            let meta = shard1
                .tensors
                .get(name)
                .unwrap_or_else(|| panic!("missing {name}"));
            let rows = meta.shape[0];
            let cols = meta.shape.get(1).copied().unwrap_or(1);
            let raw_bytes = shard1.tensor_bytes(name).unwrap();
            let weights_bf16: Vec<u16> = raw_bytes
                .chunks_exact(2)
                .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
                .collect();
            (rows, cols, weights_bf16, raw_bytes)
        };

        // 1. Test real Qwen3-8B embed_tokens.weight (Format 2 + column_shift [-2..+8]) via embed_gather!
        let (emb_rows, emb_cols, emb_u16, emb_raw) = read_bf16_tensor("model.embed_tokens.weight");
        let emb_shifts = compute_candidate_column_shift_bf16(&[(&emb_u16, emb_rows)], emb_cols);
        let emb_encoded = encode_bf16_tensor(
            &emb_u16,
            1,
            emb_rows,
            emb_cols,
            &emb_shifts,
            Bf16EncodeOptions {
                format_id: CodecFormatId::Bf16ChainedPopcount12OctDirect,
                has_o1_row_offsets: true,
                plane_a_is_8bit: false,
                emit_funnel_norms: false,
                has_column_shift: true,
            },
        )
        .expect("encode embed_tokens");
        let emb_b1: &[u8] = bytemuck::cast_slice(&emb_encoded.buf1_u32);
        let emb_shift_bytes: Vec<u8> = emb_shifts.iter().map(|&shift| shift as u8).collect();
        let quant_embed = LoadedNextGenWeight {
            logical_name: "model.embed_tokens.weight".to_string(),
            format_id: FormatId::Bf16ChainedPopcount12OctDirect,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![emb_rows, emb_cols],
            buf1_header: Some(Buffer1Header::parse_bytes(emb_b1).unwrap()),
            buf2_header: None,
            weight_buf1: Arc::new(vulkan_ctx.alloc_and_upload_device(emb_b1).unwrap()),
            weight_buf2: None,
            column_shift_buf: Some(Arc::new(
                vulkan_ctx.alloc_and_upload_device(&emb_shift_bytes).unwrap(),
            )),
            paired_perm_group: None,
        };
        let tok_dev = vulkan_ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&prompt_tokens))
            .unwrap();
        let hidden_a_quant = vulkan_ctx
            .allocator
            .alloc_device_buffer(batch_size * emb_cols * 2)
            .unwrap();
        let mut rec = vulkan_ctx.begin_recording(true).unwrap();
        record_embed_gather_bf16(
            &vulkan_ctx,
            &mut rec,
            &quant_embed,
            BufferBinding::whole(&tok_dev),
            0,
            BufferBinding::whole(&hidden_a_quant),
            batch_size as u32,
        )
        .unwrap();
        vulkan_ctx.submit_and_wait(&rec.finish().unwrap()).unwrap();
        let gathered_raw = vulkan_ctx
            .download_from_device(&hidden_a_quant, 0, batch_size * emb_cols * 2)
            .unwrap();
        let gathered_u16: &[u16] = bytemuck::cast_slice(&gathered_raw);
        let mut embed_diffs = 0usize;
        let mut embed_first = None;
        for (tok_idx, &tok_id) in prompt_tokens.iter().enumerate() {
            let ref_row = &emb_u16[(tok_id as usize) * emb_cols..((tok_id as usize) + 1) * emb_cols];
            let got_row = &gathered_u16[tok_idx * emb_cols..(tok_idx + 1) * emb_cols];
            for col_idx in 0..emb_cols {
                if got_row[col_idx] != ref_row[col_idx] {
                    embed_diffs += 1;
                    if embed_first.is_none() {
                        embed_first = Some((tok_idx, col_idx, got_row[col_idx], ref_row[col_idx], emb_shifts[col_idx]));
                    }
                }
            }
        }
        eprintln!(
            "L0 TRIAGE embed_tokens (shift=[{}..{}]): diffs={embed_diffs}/{} first={embed_first:?}",
            emb_shifts.iter().copied().min().unwrap_or(0),
            emb_shifts.iter().copied().max().unwrap_or(0),
            batch_size * emb_cols
        );
        let _ = emb_raw;
        assert_eq!(embed_diffs, 0, "embed_gather mismatch on Qwen3-8B Prompt 0: {embed_first:?}");

        // 2. Real Layer-0 RMSNorm -> hidden_b_buf (real Qwen3-8B Prompt 0 activations!)
        let (_, _, _, ln0_raw) = read_bf16_tensor("model.layers.0.input_layernorm.weight");
        let ln0_dev = vulkan_ctx.alloc_and_upload_device(ln0_raw).unwrap();
        let hidden_b_dev = vulkan_ctx
            .allocator
            .alloc_device_buffer(batch_size * emb_cols * 2)
            .unwrap();
        let mut rec_ln = vulkan_ctx.begin_recording(true).unwrap();
        record_rmsnorm_bf16(
            &vulkan_ctx,
            &mut rec_ln,
            BufferBinding::whole(&hidden_a_quant),
            BufferBinding::whole(&ln0_dev),
            BufferBinding::whole(&hidden_b_dev),
            batch_size as u32,
            emb_cols as u32,
            1e-6f32.to_bits(),
            2,
        )
        .unwrap();
        vulkan_ctx.submit_and_wait(&rec_ln.finish().unwrap()).unwrap();

        // 3. Test SplitQkOnly: stacked qk_proj (q+k) + separate v_proj via record_linear_bf16_siblings on REAL hidden_b!
        let (q_rows, q_cols, q_u16, q_raw) = read_bf16_tensor("model.layers.0.self_attn.q_proj.weight");
        let (k_rows, k_cols, k_u16, k_raw) = read_bf16_tensor("model.layers.0.self_attn.k_proj.weight");
        let (v_rows, v_cols, v_u16, v_raw) = read_bf16_tensor("model.layers.0.self_attn.v_proj.weight");
        let qk_shifts = compute_candidate_column_shift_bf16(&[(&q_u16, q_rows), (&k_u16, k_rows)], q_cols);
        let v_shifts = compute_candidate_column_shift_bf16(&[(&v_u16, v_rows)], v_cols);
        let bitnest_opts = Bf16EncodeOptions {
            format_id: CodecFormatId::Bf16ChainedPopcount12OctSplitDraft,
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift: true,
        };
        let q_enc = encode_bf16_tensor(&q_u16, 1, q_rows, q_cols, &qk_shifts, bitnest_opts).unwrap();
        let k_enc = encode_bf16_tensor(&k_u16, 1, k_rows, k_cols, &qk_shifts, bitnest_opts).unwrap();
        let v_enc = encode_bf16_tensor(&v_u16, 1, v_rows, v_cols, &v_shifts, bitnest_opts).unwrap();
        let (qk_h1, qk_b1, qk_b2_opt) = stack_sibling_weight_buffers(&[
            (
                bytemuck::cast_slice(&q_enc.buf1_u32),
                Some(bytemuck::cast_slice(q_enc.buf2_u32.as_ref().unwrap())),
            ),
            (
                bytemuck::cast_slice(&k_enc.buf1_u32),
                Some(bytemuck::cast_slice(k_enc.buf2_u32.as_ref().unwrap())),
            ),
        ])
        .expect("stack qk_proj");
        let (qk_h2, qk_b2) = qk_b2_opt.unwrap();
        let qk_shift_bytes: Vec<u8> = qk_shifts.iter().map(|&shift| shift as u8).collect();
        let v_shift_bytes: Vec<u8> = v_shifts.iter().map(|&shift| shift as u8).collect();
        let qk_weight = LoadedNextGenWeight {
            logical_name: "model.layers.0.self_attn.qk_proj".to_string(),
            format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![q_rows + k_rows, q_cols],
            buf1_header: Some(qk_h1),
            buf2_header: Some(qk_h2),
            weight_buf1: Arc::new(vulkan_ctx.alloc_and_upload_device(&qk_b1).unwrap()),
            weight_buf2: Some(Arc::new(vulkan_ctx.alloc_and_upload_device(&qk_b2).unwrap())),
            column_shift_buf: Some(Arc::new(
                vulkan_ctx.alloc_and_upload_device(&qk_shift_bytes).unwrap(),
            )),
            paired_perm_group: None,
        };
        let v_b1: &[u8] = bytemuck::cast_slice(&v_enc.buf1_u32);
        let v_b2: &[u8] = bytemuck::cast_slice(v_enc.buf2_u32.as_ref().unwrap());
        let v_weight = LoadedNextGenWeight {
            logical_name: "model.layers.0.self_attn.v_proj".to_string(),
            format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![v_rows, v_cols],
            buf1_header: Some(Buffer1Header::parse_bytes(v_b1).unwrap()),
            buf2_header: Some(Buffer2Header::parse_bytes(v_b2).unwrap()),
            weight_buf1: Arc::new(vulkan_ctx.alloc_and_upload_device(v_b1).unwrap()),
            weight_buf2: Some(Arc::new(vulkan_ctx.alloc_and_upload_device(v_b2).unwrap())),
            column_shift_buf: Some(Arc::new(
                vulkan_ctx.alloc_and_upload_device(&v_shift_bytes).unwrap(),
            )),
            paired_perm_group: None,
        };
        let mut qk_raw_concat = Vec::with_capacity(q_raw.len() + k_raw.len());
        qk_raw_concat.extend_from_slice(q_raw);
        qk_raw_concat.extend_from_slice(k_raw);
        let qk_native = LoadedNextGenWeight {
            logical_name: "qk_native".to_string(),
            format_id: FormatId::Passthrough,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![q_rows + k_rows, q_cols],
            buf1_header: None,
            buf2_header: None,
            weight_buf1: Arc::new(vulkan_ctx.alloc_and_upload_device(&qk_raw_concat).unwrap()),
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        };
        let v_native = LoadedNextGenWeight {
            logical_name: "v_native".to_string(),
            format_id: FormatId::Passthrough,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![v_rows, v_cols],
            buf1_header: None,
            buf2_header: None,
            weight_buf1: Arc::new(vulkan_ctx.alloc_and_upload_device(v_raw).unwrap()),
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        };

        let qk_out_q = vulkan_ctx
            .allocator
            .alloc_device_buffer(batch_size * (q_rows + k_rows) * 2)
            .unwrap();
        let v_out_q = vulkan_ctx
            .allocator
            .alloc_device_buffer(batch_size * v_rows * 2)
            .unwrap();
        let qk_out_n = vulkan_ctx
            .allocator
            .alloc_device_buffer(batch_size * (q_rows + k_rows) * 2)
            .unwrap();
        let v_out_n = vulkan_ctx
            .allocator
            .alloc_device_buffer(batch_size * v_rows * 2)
            .unwrap();
        let mut scratch = MatrixDispatchScratch::allocate(
            &vulkan_ctx,
            batch_size as u32,
            12288,
            24576,
        )
        .unwrap();
        let mut rec_qk = vulkan_ctx.begin_recording(true).unwrap();
        record_linear_bf16_siblings(
            &vulkan_ctx,
            &mut rec_qk,
            &mut scratch,
            &[
                (&qk_weight, None, BufferBinding::whole(&qk_out_q)),
                (&v_weight, None, BufferBinding::whole(&v_out_q)),
            ],
            BufferBinding::whole(&hidden_b_dev),
            batch_size as u32,
            false,
            NextGenDtype::Bf16,
        )
        .unwrap();
        scratch.clear_stage_a_cache();
        record_linear_bf16(
            &vulkan_ctx,
            &mut rec_qk,
            &mut scratch,
            &qk_native,
            BufferBinding::whole(&hidden_b_dev),
            None,
            BufferBinding::whole(&qk_out_n),
            batch_size as u32,
            false,
            NextGenDtype::Bf16,
        )
        .unwrap();
        scratch.clear_stage_a_cache();
        record_linear_bf16(
            &vulkan_ctx,
            &mut rec_qk,
            &mut scratch,
            &v_native,
            BufferBinding::whole(&hidden_b_dev),
            None,
            BufferBinding::whole(&v_out_n),
            batch_size as u32,
            false,
            NextGenDtype::Bf16,
        )
        .unwrap();
        vulkan_ctx.submit_and_wait(&rec_qk.finish().unwrap()).unwrap();

        let qk_q_bytes = vulkan_ctx
            .download_from_device(&qk_out_q, 0, batch_size * (q_rows + k_rows) * 2)
            .unwrap();
        let qk_n_bytes = vulkan_ctx
            .download_from_device(&qk_out_n, 0, batch_size * (q_rows + k_rows) * 2)
            .unwrap();
        let v_q_bytes = vulkan_ctx
            .download_from_device(&v_out_q, 0, batch_size * v_rows * 2)
            .unwrap();
        let v_n_bytes = vulkan_ctx
            .download_from_device(&v_out_n, 0, batch_size * v_rows * 2)
            .unwrap();
        let qk_diffs = bytemuck::cast_slice::<u8, u16>(&qk_q_bytes)
            .iter()
            .zip(bytemuck::cast_slice::<u8, u16>(&qk_n_bytes).iter())
            .filter(|(a, b)| a != b)
            .count();
        let v_diffs = bytemuck::cast_slice::<u8, u16>(&v_q_bytes)
            .iter()
            .zip(bytemuck::cast_slice::<u8, u16>(&v_n_bytes).iter())
            .filter(|(a, b)| a != b)
            .count();
        eprintln!("L0 TRIAGE SplitQkOnly on REAL hidden_b: qk_diffs={qk_diffs} v_diffs={v_diffs}");
        assert_eq!(qk_diffs, 0, "SplitQkOnly qk_proj mismatch on real hidden_b");
        assert_eq!(v_diffs, 0, "SplitQkOnly v_proj mismatch on real hidden_b");

        // 4. Test P_ffn copermuted gate_up_stacked + down_proj on REAL hidden_b!
        let (g_rows, g_cols, g_u16, _) = read_bf16_tensor("model.layers.0.mlp.gate_proj.weight");
        let (u_rows, u_cols, u_u16, _) = read_bf16_tensor("model.layers.0.mlp.up_proj.weight");
        let (d_rows, d_cols, d_u16, _) = read_bf16_tensor("model.layers.0.mlp.down_proj.weight");
        let ffn_perm = compute_column_exponent_permutation_bf16(&d_u16, d_rows, d_cols);
        let g_perm = permute_rows_bf16(&g_u16, g_rows, g_cols, &ffn_perm);
        let u_perm = permute_rows_bf16(&u_u16, u_rows, u_cols, &ffn_perm);
        let d_perm = permute_cols_bf16(&d_u16, d_rows, d_cols, &ffn_perm);
        let gu_shifts = compute_candidate_column_shift_bf16(&[(&g_perm, g_rows), (&u_perm, u_rows)], g_cols);
        let g_enc = encode_bf16_tensor(&g_perm, 1, g_rows, g_cols, &gu_shifts, bitnest_opts).unwrap();
        let u_enc = encode_bf16_tensor(&u_perm, 1, u_rows, u_cols, &gu_shifts, bitnest_opts).unwrap();
        let (gu_h1, gu_b1, gu_b2_opt) = stack_sibling_weight_buffers(&[
            (
                bytemuck::cast_slice(&g_enc.buf1_u32),
                Some(bytemuck::cast_slice(g_enc.buf2_u32.as_ref().unwrap())),
            ),
            (
                bytemuck::cast_slice(&u_enc.buf1_u32),
                Some(bytemuck::cast_slice(u_enc.buf2_u32.as_ref().unwrap())),
            ),
        ])
        .expect("stack gate_up");
        let (gu_h2, gu_b2) = gu_b2_opt.unwrap();
        let gu_shift_bytes: Vec<u8> = gu_shifts.iter().map(|&shift| shift as u8).collect();
        let gu_weight = LoadedNextGenWeight {
            logical_name: "model.layers.0.mlp.gate_up_stacked".to_string(),
            format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![g_rows + u_rows, g_cols],
            buf1_header: Some(gu_h1),
            buf2_header: Some(gu_h2),
            weight_buf1: Arc::new(vulkan_ctx.alloc_and_upload_device(&gu_b1).unwrap()),
            weight_buf2: Some(Arc::new(vulkan_ctx.alloc_and_upload_device(&gu_b2).unwrap())),
            column_shift_buf: Some(Arc::new(
                vulkan_ctx.alloc_and_upload_device(&gu_shift_bytes).unwrap(),
            )),
            paired_perm_group: None,
        };
        let mut gu_perm_concat = Vec::with_capacity((g_rows + u_rows) * g_cols);
        gu_perm_concat.extend_from_slice(&g_perm);
        gu_perm_concat.extend_from_slice(&u_perm);
        let gu_native = LoadedNextGenWeight {
            logical_name: "gu_native".to_string(),
            format_id: FormatId::Passthrough,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![g_rows + u_rows, g_cols],
            buf1_header: None,
            buf2_header: None,
            weight_buf1: Arc::new(
                vulkan_ctx
                    .alloc_and_upload_device(bytemuck::cast_slice(&gu_perm_concat))
                    .unwrap(),
            ),
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        };
        let gu_out_q = vulkan_ctx
            .allocator
            .alloc_device_buffer(batch_size * (g_rows + u_rows) * 2)
            .unwrap();
        let gu_out_n = vulkan_ctx
            .allocator
            .alloc_device_buffer(batch_size * (g_rows + u_rows) * 2)
            .unwrap();
        let mut rec_gu = vulkan_ctx.begin_recording(true).unwrap();
        scratch.clear_stage_a_cache();
        record_linear_bf16(
            &vulkan_ctx,
            &mut rec_gu,
            &mut scratch,
            &gu_weight,
            BufferBinding::whole(&hidden_b_dev),
            None,
            BufferBinding::whole(&gu_out_q),
            batch_size as u32,
            false,
            NextGenDtype::Bf16,
        )
        .unwrap();
        scratch.clear_stage_a_cache();
        record_linear_bf16(
            &vulkan_ctx,
            &mut rec_gu,
            &mut scratch,
            &gu_native,
            BufferBinding::whole(&hidden_b_dev),
            None,
            BufferBinding::whole(&gu_out_n),
            batch_size as u32,
            false,
            NextGenDtype::Bf16,
        )
        .unwrap();
        vulkan_ctx.submit_and_wait(&rec_gu.finish().unwrap()).unwrap();
        let gu_q_bytes = vulkan_ctx
            .download_from_device(&gu_out_q, 0, batch_size * (g_rows + u_rows) * 2)
            .unwrap();
        let gu_n_bytes = vulkan_ctx
            .download_from_device(&gu_out_n, 0, batch_size * (g_rows + u_rows) * 2)
            .unwrap();
        let gu_q_u16: &[u16] = bytemuck::cast_slice(&gu_q_bytes);
        let gu_n_u16: &[u16] = bytemuck::cast_slice(&gu_n_bytes);
        let total_gu_rows = g_rows + u_rows;
        let mut gu_diffs = 0usize;
        let mut gate_half_diffs = 0usize;
        let mut up_half_diffs = 0usize;
        let mut sample_diffs = Vec::new();
        for tok in 0..batch_size {
            for row in 0..total_gu_rows {
                let idx = tok * total_gu_rows + row;
                if gu_q_u16[idx] != gu_n_u16[idx] {
                    gu_diffs += 1;
                    if row < g_rows {
                        gate_half_diffs += 1;
                    } else {
                        up_half_diffs += 1;
                    }
                    if sample_diffs.len() < 10 {
                        sample_diffs.push((tok, row, gu_q_u16[idx], gu_n_u16[idx]));
                    }
                }
            }
        }
        let _ = d_perm;
        eprintln!(
            "L0 TRIAGE P_ffn gate_up_stacked on REAL hidden_b: gu_diffs={gu_diffs} (gate_half={gate_half_diffs}, up_half={up_half_diffs}) gu_shifts=[{}..{}] samples={sample_diffs:?}",
            gu_shifts.iter().copied().min().unwrap_or(0),
            gu_shifts.iter().copied().max().unwrap_or(0)
        );

        // 5. Draft N=1 accuracy triage on REAL Qwen3-8B hidden_b[tok=0] (SplitQkOnly Draft + gate_up Draft)!
        let qk_draft_out = vulkan_ctx
            .allocator
            .alloc_device_buffer((q_rows + k_rows) * 2)
            .unwrap();
        let v_draft_out = vulkan_ctx.allocator.alloc_device_buffer(v_rows * 2).unwrap();
        let gu_draft_out = vulkan_ctx
            .allocator
            .alloc_device_buffer((g_rows + u_rows) * 2)
            .unwrap();
        let mut rec_draft = vulkan_ctx.begin_recording(true).unwrap();
        scratch.clear_stage_a_cache();
        record_linear_bf16_siblings(
            &vulkan_ctx,
            &mut rec_draft,
            &mut scratch,
            &[
                (&qk_weight, None, BufferBinding::whole(&qk_draft_out)),
                (&v_weight, None, BufferBinding::whole(&v_draft_out)),
            ],
            BufferBinding::whole(&hidden_b_dev),
            1,
            true,
            NextGenDtype::Bf16,
        )
        .unwrap();
        scratch.clear_stage_a_cache();
        record_linear_bf16(
            &vulkan_ctx,
            &mut rec_draft,
            &mut scratch,
            &gu_weight,
            BufferBinding::whole(&hidden_b_dev),
            None,
            BufferBinding::whole(&gu_draft_out),
            1,
            true,
            NextGenDtype::Bf16,
        )
        .unwrap();
        vulkan_ctx.submit_and_wait(&rec_draft.finish().unwrap()).unwrap();

        let summarize_draft_vs_exact = |label: &str, draft_bytes: &[u8], exact_bytes: &[u8], rows: usize| {
            let draft_u16: &[u16] = bytemuck::cast_slice(draft_bytes);
            let exact_u16: &[u16] = bytemuck::cast_slice(exact_bytes);
            let mut sign_match = 0usize;
            let mut exp_close = 0usize;
            let mut zero_draft = 0usize;
            let mut nonfin_draft = 0usize;
            for r in 0..rows {
                let d = draft_u16[r];
                let e = exact_u16[r];
                let de = ((d >> 7) & 0xFF) as i32;
                let ee = ((e >> 7) & 0xFF) as i32;
                if de == 0xFF {
                    nonfin_draft += 1;
                }
                if (d & 0x7FFF) == 0 {
                    zero_draft += 1;
                }
                if ((d ^ e) & 0x8000) == 0 {
                    sign_match += 1;
                }
                if (de - ee).abs() <= 1 {
                    exp_close += 1;
                }
            }
            eprintln!(
                "DRAFT TRIAGE {label} (rows={rows}): sign_match={sign_match}/{rows} exp_close={exp_close}/{rows} zero={zero_draft} nonfin={nonfin_draft} first4_d={:?} first4_e={:?}",
                &draft_u16[..4.min(rows)],
                &exact_u16[..4.min(rows)]
            );
        };
        let qk_d_bytes = vulkan_ctx
            .download_from_device(&qk_draft_out, 0, (q_rows + k_rows) * 2)
            .unwrap();
        let v_d_bytes = vulkan_ctx
            .download_from_device(&v_draft_out, 0, v_rows * 2)
            .unwrap();
        let gu_d_bytes = vulkan_ctx
            .download_from_device(&gu_draft_out, 0, (g_rows + u_rows) * 2)
            .unwrap();
        summarize_draft_vs_exact("SplitQkOnly.qk_proj", &qk_d_bytes, &qk_n_bytes[..(q_rows + k_rows) * 2], q_rows + k_rows);
        summarize_draft_vs_exact("SplitQkOnly.v_proj", &v_d_bytes, &v_n_bytes[..v_rows * 2], v_rows);
        summarize_draft_vs_exact("gate_up_stacked", &gu_d_bytes, &gu_n_bytes[..(g_rows + u_rows) * 2], g_rows + u_rows);

        match prev_bitnest {
            Some(prev_val) => std::env::set_var("BITLOCK_NEXT_GEN_BITNEST_1R", prev_val),
            None => std::env::remove_var("BITLOCK_NEXT_GEN_BITNEST_1R"),
        }
        assert_eq!(gu_diffs, 0, "gate_up_stacked mismatch on real hidden_b");
    }
}

#[cfg(test)]
mod subtractive_seven_octave;

#[cfg(test)]
mod subtractive_seven_octave_adversarial;

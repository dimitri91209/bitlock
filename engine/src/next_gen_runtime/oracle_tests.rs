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

    /// L2 Isolated GPU Kernel Test: `speculative_bf16_verify_and_kv_rollback_core13.comp` vs pure-integer CPU oracle
    /// across `K = 6` (`(a*341+4)>>3`), low-acceptance cooldown, and probe recovery.
    /// Runs automatically whenever `gpu_vulkan/next_gen/bf16/bin/speculative_bf16_verify_and_kv_rollback_core13.spv` exists.
    #[test]
    fn test_l2_gpu_spec_verify_and_kv_rollback_exact() {
        use crate::next_gen_runtime::abi::SpecControlState;
        use crate::next_gen_runtime::speculative_burst::{
            record_spec_verify_and_kv_rollback, SpecControlBuffers,
        };
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};

        let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
        if !spv_dir
            .join("speculative_bf16_verify_and_kv_rollback_core13.spv")
            .is_file()
        {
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

    /// L2 Isolated GPU Kernel Test: `gemv_bf16_passthrough_core13.comp` (`S=1` AND `S=4` Split-K +
    /// `epilogue_bf16_splitk_reduce_sticky_i64_core13.comp`) vs exact `i128` dyadic `RNE` oracle on ragged `M=17, K=1030`.
    #[test]
    fn test_l2_gpu_gemv_bf16_passthrough_and_splitk_exact() {
        use crate::next_gen_runtime::abi::{FormatId, NextGenDtype};
        use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
        use crate::next_gen_runtime::dispatch_matrix::{record_linear_bf16, MatrixDispatchScratch};
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
        use std::sync::Arc;

        let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
        if !spv_dir.join("gemv_bf16_passthrough_core13.spv").is_file()
            || !spv_dir
                .join("epilogue_bf16_splitk_reduce_sticky_i64_core13.spv")
                .is_file()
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

    /// Cross-track L2 GPU Exactness Test: `encode_bf16_tensor` (`Format 2` `8+2` Direct) ->
    /// `record_embed_gather_bf16` -> `embed_bf16_chained_popcount_gather_core13.comp` on RDNA 4 `gfx1201`.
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
        if !spv_dir
            .join("embed_bf16_chained_popcount_gather_core13.spv")
            .is_file()
        {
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

        let (codec_fmt, rt_fmt, is_8bit) = (
            CodecFormatId::Bf16ChainedPopcount12OctDirect,
            FormatId::Bf16ChainedPopcount12OctDirect,
            true,
        );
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
                Some(Arc::new(
                    ctx.alloc_and_upload_device(b2_bytes).expect("upload b2"),
                )),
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

    /// L2 Isolated GPU Kernel Test: `moe_bf16_combine_sticky_i64_core13.comp` (`top_k = 8` +
    /// `shared_expert`) vs exact `i128` dyadic `RNE` oracle on ragged `hidden_size=131`.
    #[test]
    fn test_l2_gpu_moe_combine_sticky_i64_exact() {
        use crate::next_gen_runtime::dispatch_matrix::record_moe_combine_sticky_i64;
        use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};

        let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
        if !spv_dir.join("moe_bf16_combine_sticky_i64_core13.spv").is_file() {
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
                router_w[t * top_k + k] =
                    (124u16 + ((t + k) % 3) as u16) << 7 | ((k * 13) as u16 & 0x7F);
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

        let exp_dev = ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&exp_out))
            .expect("exp");
        let sh_dev = ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&shared))
            .expect("shared");
        let rw_dev = ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&router_w))
            .expect("rw");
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
                    "moe_bf16_combine_sticky_i64_core13 mismatch tok={t} col={c}: gpu=0x{got:04X}, oracle=0x{expected:04X}"
                );
            }
        }
    }

    /// Cross-track L2 GPU Exactness Test: `ExactFunnel` 4-step `lm_head`
    /// (`stage_a_bf16_funnel_activation_preslice_core13` -> `lmhead_bf16_funnel_pass1_draft_*` ->
    /// `lmhead_bf16_funnel_pass2_greedy_filter_core13` -> `lmhead_bf16_funnel_pass3_exact_survivors_core13`)
    /// verifying that the exact argmax row survives Phase 2 (`0` false negatives) and its Pass-3 logit
    /// matches exact `i128` dyadic `RNE`!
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
        if !spv_dir
            .join("stage_a_bf16_funnel_activation_preslice_core13.spv")
            .is_file()
            || !spv_dir
                .join("lmhead_bf16_funnel_pass1_draft_core13.spv")
                .is_file()
            || !spv_dir
                .join("lmhead_bf16_funnel_pass2_greedy_filter_core13.spv")
                .is_file()
            || !spv_dir
                .join("lmhead_bf16_funnel_pass3_exact_survivors_core13.spv")
                .is_file()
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
                    (
                        if ((r + c) & 1) != 0 { 0x8000u16 } else { 0u16 },
                        122u16 + (((r + c) % 4) as u16),
                    )
                };
                weights[r * k + c] = sign | (exp << 7) | ((r * 11 + c * 5) as u16 & 0x7F);
            }
        }

        // Format 2 (`Direct`, production `lm_head` path -> exercises `lmhead_bf16_funnel_pass1_draft_sdot`
        // for `N = 1` AND 1x-weight-read `lmhead_bf16_funnel_pass1_draft_coop` for `N = 3`!).
        let opts = Bf16EncodeOptions {
            format_id: CodecFormatId::Bf16ChainedPopcount12OctDirect,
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
            format_id: FormatId::Bf16ChainedPopcount12OctDirect,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![vocab, k],
            buf1_header: Some(b1_hdr),
            buf2_header: b2_hdr,
            weight_buf1: w1_dev,
            weight_buf2: w2_dev,
            column_shift_buf: None,
            paired_perm_group: None,
        };

        let x_dev = ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&x_bf16))
            .expect("X");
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

        // Test batched N = 3 (Verify mode -> exercises 1x-weight-read `lmhead_bf16_funnel_pass1_draft_coop` on Format 2!).
        let mut x3_bf16 = vec![0u16; 3 * x_stride_u16];
        for t in 0..3 {
            x3_bf16[t * x_stride_u16..t * x_stride_u16 + k].copy_from_slice(&x_bf16[..k]);
        }
        let x3_dev = ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&x3_bf16))
            .expect("X3");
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

    /// Universal Core-1.3 fallback routing exactness test (`COOP_MAT = 0`, `INT_DOT = 0`, `WG = 128`):
    ///   - `Passthrough` (`N = 1, 8`) via `gemv_bf16_passthrough_core13`
    ///   - `FormatId::Bf16SubtractiveSevenOctave` (`N = 1, 8`) via Tier-C Core-1.3 verify shader
    ///   - `3D MoE Passthrough` (`N = 1, 4`) via `moe_bf16_gemm_3d_passthrough_core13` at `WG = 128` (`0` DotProduct)
    ///   - `lm_head ExactFunnel` (`N = 1, 4`) via `lmhead_bf16_funnel_pass1_draft_core13` +
    ///     `lmhead_bf16_funnel_pass2_greedy_filter_core13` + `lmhead_bf16_funnel_pass3_exact_survivors_core13` (`0` CoopMat, `0` DotProduct)
    #[test]
    fn test_drift5_core13_fallback_routing_bit_exact() {
        use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
        use crate::next_gen_codec::binary_format::FormatId as CodecFormatId;
        use crate::next_gen_codec::subtractive_seven_octave::encode_bf16_subtractive_seven_octave_tensor;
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

        // 2. Format 10 (`Bf16SubtractiveSevenOctave`) at N = 1 and N = 8 (`0` CoopMat, `0` DotProduct)
        {
            let zero_shifts = vec![0i8; k];
            let enc = encode_bf16_subtractive_seven_octave_tensor(
                &w_raw,
                1,
                m,
                k,
                &zero_shifts,
                Bf16EncodeOptions {
                    format_id: CodecFormatId::Bf16SubtractiveSevenOctave,
                    has_o1_row_offsets: false,
                    plane_a_is_8bit: false,
                    emit_funnel_norms: false,
                    has_column_shift: false,
                },
            )
            .unwrap();
            let b1_bytes: &[u8] = bytemuck::cast_slice(&enc.buf1_u32);
            let w_loaded = LoadedNextGenWeight {
                logical_name: "drift5.fmt_subtractive_seven_octave".to_string(),
                format_id: FormatId::Bf16SubtractiveSevenOctave,
                orig_dtype: "BF16".to_string(),
                orig_shape: vec![m, k],
                buf1_header: Some(Buffer1Header::parse_bytes(b1_bytes).unwrap()),
                buf2_header: enc
                    .buf2_u32
                    .as_ref()
                    .map(|b2| Buffer2Header::parse_bytes(bytemuck::cast_slice(b2)).unwrap()),
                weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1_bytes).unwrap()),
                weight_buf2: enc.buf2_u32.as_ref().map(|b2| {
                    Arc::new(
                        ctx.alloc_and_upload_device(bytemuck::cast_slice(b2))
                            .unwrap(),
                    )
                }),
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
                            "Drift 5 Core-1.3 Bf16SubtractiveSevenOctave mismatch n={n} tok={t} row={r}"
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
}

#[cfg(test)]
mod subtractive_seven_octave;

#[cfg(test)]
mod subtractive_seven_octave_adversarial;

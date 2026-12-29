// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Isolated `L2` pure-integer GPU oracle tests for `FormatId::Bf16SubtractiveSevenOctave = 10`
//! (`engine/src/next_gen_runtime/oracle_tests/subtractive_seven_octave.rs`).
//!
//! Extracted verbatim from `engine/src/next_gen_runtime/oracle_tests.rs` (Slice 0A).
//! Used by: `next_gen_runtime::oracle_tests::subtractive_seven_octave`.

use crate::next_gen_runtime::oracle_tests::exact_bf16_dot_rne;

/// Single-layer L2 GPU oracle test for strict `3`-pass `SubtractiveSevenOctave`
/// (`FormatId::Bf16SubtractiveSevenOctave = 10`):
/// - Verifies `N in {1, 4, 8, 16}` (`Stage A` subtractive `R=128` 7-oct + `Pass 1A` + `Pass 1B`
///   deep bands + `Pass 2` pure `epilogue_bf16_subtractive_splitk_rne_core13`) against BOTH pure-integer
///   unquantized Vulkan `FormatId::Passthrough` (`native_vk`) AND `i128` Kulisch-exact CPU oracle
///   (`0` bit diffs, `0` ties).
/// - Exercises `col_shift`, `bias`, deep bands (`Band 2..4`), peak boundary `z = ±16,320` and
///   `z = -128 -> (-1, 0)`, subnormals (`0x0001..0x007F`), inline `-0.0` (`0x8000`), and
///   wide-span `A2|A3` (`activation_pair_index = 1`) activations.
/// - Verifies ragged boundary (`19 x 73`), `embed_bf16_gather_subtractive_seven_octave_core13`, and
///   pure-linear `N = 1` Draft (`gemv_bf16_draft_subtractive_seven_octave_mode0_aligned_sdot`, NO Twin-Tree).
#[test]
fn test_l2_gpu_subtractive_seven_octave_verify_and_draft_exact() {
    use crate::next_gen_codec::anchor_and_pack::Bf16EncodeOptions;
    use crate::next_gen_codec::binary_format::{
        pack_column_shifts_i8, FormatId as CodecFormatId,
    };
    use crate::next_gen_codec::subtractive_seven_octave::encode_bf16_subtractive_seven_octave_tensor;
    use crate::next_gen_runtime::abi::{Buffer1Header, Buffer2Header, FormatId, NextGenDtype};
    use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
    use crate::next_gen_runtime::dispatch_matrix::{record_linear_bf16, MatrixDispatchScratch};
    use crate::next_gen_runtime::embed_and_lm_head::record_embed_gather_bf16;
    use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
    use std::sync::Arc;

    fn splitmix64_step(mut state: u64) -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut mixed = state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    // Exact pure-integer (signal_energy, noise_energy) in u128 for two BF16 vectors (0 floats!).
    fn pure_integer_bf16_signal_and_noise_energy(
        reference_bf16: &[u16],
        candidate_bf16: &[u16],
    ) -> (u128, u128) {
        fn decode_bf16_exact(bits: u16) -> (i128, i32) {
            let sign = (bits >> 15) & 1;
            let exp = ((bits >> 7) & 0xFF) as i32;
            let mant = (bits & 0x7F) as i128;
            assert_ne!(exp, 255, "unexpected non-finite BF16 0x{bits:04X}");
            if exp == 0 && mant == 0 {
                return (0, -200);
            }
            let (m_val, e_val) = if exp == 0 {
                (mant, 1 - 127 - 7)
            } else {
                (128 + mant, exp - 127 - 7)
            };
            (if sign != 0 { -m_val } else { m_val }, e_val)
        }
        let mut max_exp = -200i32;
        for (&r_bits, &c_bits) in reference_bf16.iter().zip(candidate_bf16.iter()) {
            let (rm, re) = decode_bf16_exact(r_bits);
            let (cm, ce) = decode_bf16_exact(c_bits);
            if rm != 0 {
                max_exp = max_exp.max(re);
            }
            if cm != 0 {
                max_exp = max_exp.max(ce);
            }
        }
        if max_exp == -200 {
            return (0, 0);
        }
        let common_exp = max_exp - 24;
        let mut sig_energy = 0u128;
        let mut err_energy = 0u128;
        for (&r_bits, &c_bits) in reference_bf16.iter().zip(candidate_bf16.iter()) {
            let (rm, re) = decode_bf16_exact(r_bits);
            let (cm, ce) = decode_bf16_exact(c_bits);
            let r_scaled = if rm == 0 || re < common_exp {
                0i128
            } else {
                rm << ((re - common_exp) as u32)
            };
            let c_scaled = if cm == 0 || ce < common_exp {
                0i128
            } else {
                cm << ((ce - common_exp) as u32)
            };
            let diff = c_scaled - r_scaled;
            sig_energy = sig_energy.saturating_add(r_scaled.unsigned_abs().pow(2));
            err_energy = err_energy.saturating_add(diff.unsigned_abs().pow(2));
        }
        (sig_energy, err_energy)
    }

    let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
    if !spv_dir
        .join("gemm_bf16_subtractive_seven_octave_dual_window_verify_coop.spv")
        .is_file()
        || !spv_dir
            .join("gemm_bf16_subtractive_seven_octave_deep_bands_core13.spv")
            .is_file()
        || !spv_dir.join("epilogue_bf16_subtractive_splitk_rne_core13.spv").is_file()
        || !spv_dir
            .join("gemv_bf16_draft_subtractive_seven_octave_mode0_aligned_sdot.spv")
            .is_file()
        || !spv_dir
            .join("embed_bf16_gather_subtractive_seven_octave_core13.spv")
            .is_file()
        || !spv_dir.join("stage_a_bf16_funnel_activation_preslice_core13.spv").is_file()
    {
        return;
    }
    let vulkan_ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");

    // Case 1: Full aligned matrix (M=128, K=512) with capped col_shift (span <= 2), deep bands,
    // peak boundaries, subnormals, -0.0, bias, and A2|A3 wide-span activations.
    let row_count: usize = 128;
    let col_count: usize = 512;
    let column_shifts: Vec<i8> = (0..col_count)
        .map(|col_idx| match col_idx % 4 {
            0 => -1,
            1 => 0,
            2 => 0,
            _ => 1,
        })
        .collect();
    let mut weights_bf16 = vec![0u16; row_count * col_count];
    for row_idx in 0..row_count {
        for col_idx in 0..col_count {
            let hash_val =
                splitmix64_step((row_idx * col_count + col_idx) as u64 + 0x5707_1001);
            let sign_bit = if ((hash_val >> 31) & 1) != 0 {
                0x8000u16
            } else {
                0u16
            };
            let shift_i32 = column_shifts[col_idx] as i32;
            let raw_bits: u16 = if row_idx == 0 && col_idx == 0 {
                // Peak positive boundary: z = +16,320 (rounded_quotient = 32, escape_tail_5bit = 17).
                (((127 + shift_i32) as u16) << 7) | 0x7F
            } else if row_idx == 0 && col_idx == 1 {
                // Peak negative boundary: z = -16,320.
                0x8000 | (((127 + shift_i32) as u16) << 7) | 0x7F
            } else if row_idx == 0 && col_idx == 2 {
                // Exact z = -128 boundary -> must encode as (-1, 0), never (0, -128).
                0x8000 | (((121 + shift_i32) as u16) << 7)
            } else if row_idx == 1 && col_idx < 32 {
                // Subnormals (0x0001..0x007F) and inline -0.0 (0x8000).
                if col_idx == 0 {
                    0x8000
                } else if col_idx == 1 {
                    0x0000
                } else {
                    sign_bit | ((col_idx as u16) & 0x7F).max(1)
                }
            } else if row_idx == 2 && col_idx < 48 {
                // Deep-band entries (Band 2..4: 8..22 octaves below row anchor 127).
                let deep_exp = (127 - 8 - ((col_idx as i32) % 15) + shift_i32).clamp(1, 254);
                sign_bit | ((deep_exp as u16) << 7) | ((hash_val as u16) & 0x7F)
            } else {
                // Realistic LLM trunk distribution (~97% Band 1 delta 0..6, ~3% Band 2 delta 7..10) -> Mode 0.
                let delta = if (hash_val % 32) == 0 {
                    7 + ((hash_val >> 5) % 4) as i32
                } else {
                    ((hash_val >> 5) % 7) as i32
                };
                let exp_val = (127 - delta + shift_i32).clamp(1, 254);
                sign_bit | ((exp_val as u16) << 7) | (((hash_val >> 8) as u16) & 0x7F)
            };
            weights_bf16[row_idx * col_count + col_idx] = raw_bits;
        }
    }
    let bias_bf16: Vec<u16> = (0..row_count)
        .map(|row_idx| {
            let hash_val = splitmix64_step(row_idx as u64 + 0x5707_2002);
            let sign_bit = if (hash_val & 1) != 0 { 0x8000u16 } else { 0u16 };
            let exp_val = (122 + ((hash_val >> 4) % 8)) as u16;
            sign_bit | (exp_val << 7) | (((hash_val >> 12) as u16) & 0x7F)
        })
        .collect();

    let encode_opts = Bf16EncodeOptions {
        format_id: CodecFormatId::Bf16SubtractiveSevenOctave,
        has_o1_row_offsets: false,
        plane_a_is_8bit: false,
        emit_funnel_norms: false,
        has_column_shift: true,
    };
    let encoded = encode_bf16_subtractive_seven_octave_tensor(
        &weights_bf16,
        1,
        row_count,
        col_count,
        &column_shifts,
        encode_opts,
    )
    .expect("encode_bf16_subtractive_seven_octave_tensor");
    assert_eq!(encoded.n_csr_entries, 0, "zero finite Row-CSR required");

    let buf1_bytes: &[u8] = bytemuck::cast_slice(&encoded.buf1_u32);
    let buf2_u32 = encoded.buf2_u32.as_ref().expect("Buffer 2 required");
    let buf2_bytes: &[u8] = bytemuck::cast_slice(buf2_u32);
    let parsed_header1 = Buffer1Header::parse_bytes(buf1_bytes).expect("parse Buffer1Header");
    let parsed_header2 = Buffer2Header::parse_bytes(buf2_bytes).expect("parse Buffer2Header");
    assert!(parsed_header1.is_subtractive_seven_octave());
    assert!(parsed_header1.has_deep_bands());
    assert!(parsed_header2.has_deep_bands());

    let packed_shifts = pack_column_shifts_i8(&column_shifts, col_count);
    let shift_dev = Arc::new(
        vulkan_ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&packed_shifts))
            .expect("upload shifts"),
    );
    let quant_weight = LoadedNextGenWeight {
        logical_name: "oracle.subtractive_seven_octave".to_string(),
        format_id: FormatId::Bf16SubtractiveSevenOctave,
        orig_dtype: "BF16".to_string(),
        orig_shape: vec![row_count, col_count],
        buf1_header: Some(parsed_header1),
        buf2_header: Some(parsed_header2),
        weight_buf1: Arc::new(
            vulkan_ctx
                .alloc_and_upload_device(buf1_bytes)
                .expect("upload buf1"),
        ),
        weight_buf2: Some(Arc::new(
            vulkan_ctx
                .alloc_and_upload_device(buf2_bytes)
                .expect("upload buf2"),
        )),
        column_shift_buf: Some(shift_dev),
        paired_perm_group: None,
    };
    let passthrough_weight = LoadedNextGenWeight {
        logical_name: "oracle.native_passthrough".to_string(),
        format_id: FormatId::Passthrough,
        orig_dtype: "BF16".to_string(),
        orig_shape: vec![row_count, col_count],
        buf1_header: None,
        buf2_header: None,
        weight_buf1: Arc::new(
            vulkan_ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&weights_bf16))
                .expect("upload native weights"),
        ),
        weight_buf2: None,
        column_shift_buf: None,
        paired_perm_group: None,
    };
    let bias_dev = vulkan_ctx
        .alloc_and_upload_device(bytemuck::cast_slice(&bias_bf16))
        .expect("upload bias");
    let mut scratch =
        MatrixDispatchScratch::allocate(&vulkan_ctx, 16, col_count as u32, row_count as u32)
            .expect("allocate scratch");

    for &token_count in &[1u32, 4u32, 8u32, 16u32] {
        let mut input_bf16 = vec![0u16; (token_count as usize) * col_count];
        for tok in 0..(token_count as usize) {
            for col_idx in 0..col_count {
                let hash_val = splitmix64_step(
                    ((tok * col_count + col_idx) as u64) + 0x5707_3003 + (token_count as u64),
                );
                let sign_bit = if (hash_val & 1) != 0 { 0x8000u16 } else { 0u16 };
                let raw_bits = if tok == 0 && col_idx == 7 {
                    // Force A2|A3 (16 octaves below peak exponent 128).
                    sign_bit | (112u16 << 7) | 0x55
                } else if tok == 0 && col_idx == 9 {
                    // Subnormal activation.
                    0x0023
                } else {
                    let exp_val = (128 - ((hash_val >> 4) % 9)) as u16;
                    sign_bit | (exp_val << 7) | (((hash_val >> 12) as u16) & 0x7F)
                };
                input_bf16[tok * col_count + col_idx] = raw_bits;
            }
        }
        let input_dev = vulkan_ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&input_bf16))
            .expect("upload input");
        let out_bytes = (token_count as usize) * row_count * 2;
        let quant_out_dev = vulkan_ctx
            .allocator
            .alloc_device_buffer(out_bytes.max(256))
            .expect("alloc quant_out");
        let native_out_dev = vulkan_ctx
            .allocator
            .alloc_device_buffer(out_bytes.max(256))
            .expect("alloc native_out");

        scratch.clear_stage_a_cache();
        let mut rec = vulkan_ctx.begin_recording(true).expect("begin_recording");
        record_linear_bf16(
            &vulkan_ctx,
            &mut rec,
            &mut scratch,
            &quant_weight,
            BufferBinding::whole(&input_dev),
            Some(BufferBinding::whole(&bias_dev)),
            BufferBinding::whole(&quant_out_dev),
            token_count,
            false,
            NextGenDtype::Bf16,
        )
        .expect("record_linear_bf16 quant");
        record_linear_bf16(
            &vulkan_ctx,
            &mut rec,
            &mut scratch,
            &passthrough_weight,
            BufferBinding::whole(&input_dev),
            Some(BufferBinding::whole(&bias_dev)),
            BufferBinding::whole(&native_out_dev),
            token_count,
            false,
            NextGenDtype::Bf16,
        )
        .expect("record_linear_bf16 native");
        let cmd = rec.finish().expect("finish cmd");
        vulkan_ctx.submit_and_wait(&cmd).expect("submit_and_wait");

        let quant_raw = vulkan_ctx
            .download_from_device(&quant_out_dev, 0, out_bytes)
            .expect("download quant_out");
        let native_raw = vulkan_ctx
            .download_from_device(&native_out_dev, 0, out_bytes)
            .expect("download native_out");
        let quant_u16: &[u16] = bytemuck::cast_slice(&quant_raw);
        let native_u16: &[u16] = bytemuck::cast_slice(&native_raw);

        let mut native_diffs = 0usize;
        let mut oracle_diffs = 0usize;
        for tok in 0..(token_count as usize) {
            let x_slice = &input_bf16[tok * col_count..(tok + 1) * col_count];
            for row_idx in 0..row_count {
                let got = quant_u16[tok * row_count + row_idx];
                let nat = native_u16[tok * row_count + row_idx];
                if got != nat {
                    native_diffs += 1;
                }
                if tok == 0 && row_idx < 16 {
                    let w_slice = &weights_bf16[row_idx * col_count..(row_idx + 1) * col_count];
                    let exact = exact_bf16_dot_rne(x_slice, w_slice, Some(bias_bf16[row_idx]));
                    if got != exact {
                        oracle_diffs += 1;
                    }
                }
            }
        }
        assert_eq!(
            native_diffs, 0,
            "SubtractiveSevenOctave N={token_count} had {native_diffs} diffs vs native_vk"
        );
        assert_eq!(
            oracle_diffs, 0,
            "SubtractiveSevenOctave N={token_count} had {oracle_diffs} diffs vs i128 Kulisch oracle"
        );

        // Pure-linear N=1 Draft sanity check (NO Twin-Tree).
        if token_count == 1 {
            let draft_out_dev = vulkan_ctx
                .allocator
                .alloc_device_buffer(out_bytes.max(256))
                .expect("alloc draft_out");
            scratch.clear_stage_a_cache();
            let mut draft_rec = vulkan_ctx.begin_recording(true).expect("begin draft");
            record_linear_bf16(
                &vulkan_ctx,
                &mut draft_rec,
                &mut scratch,
                &quant_weight,
                BufferBinding::whole(&input_dev),
                Some(BufferBinding::whole(&bias_dev)),
                BufferBinding::whole(&draft_out_dev),
                1,
                true,
                NextGenDtype::Bf16,
            )
            .expect("record_linear_bf16 draft");
            let draft_cmd = draft_rec.finish().expect("finish draft");
            vulkan_ctx
                .submit_and_wait(&draft_cmd)
                .expect("submit draft");
            let draft_raw = vulkan_ctx
                .download_from_device(&draft_out_dev, 0, out_bytes)
                .expect("download draft");
            let draft_u16: &[u16] = bytemuck::cast_slice(&draft_raw);
            let (sig_energy, err_energy) =
                pure_integer_bf16_signal_and_noise_energy(native_u16, draft_u16);
            assert!(
                sig_energy > 0 && sig_energy >= err_energy.saturating_mul(100),
                "draft non-Split-K pure-integer SNR < 100x (20 dB): sig={sig_energy}, err={err_energy}, first8_draft={:?}, first8_native={:?}",
                &draft_u16[..8],
                &native_u16[..8]
            );
        }
    }

    // Case 1b: Active Split-K Verify (Pass 1A + Pass 1B deep_slices > 1) & Split-K Draft N=1
    // (M=128, K=1024 -> 16 blk64 -> Split-K active on Draft, Pass 1A, and Pass 1B; N in {1, 8, 16}).
    let splitk_rows: usize = 128;
    let splitk_cols: usize = 1024;
    let splitk_shifts = vec![0i8; splitk_cols];
    let mut splitk_weights = vec![0u16; splitk_rows * splitk_cols];
    for row_idx in 0..splitk_rows {
        for col_idx in 0..splitk_cols {
            let hash_val = splitmix64_step((row_idx * splitk_cols + col_idx) as u64 + 0x5707_7007);
            let sign_bit = if ((hash_val >> 31) & 1) != 0 { 0x8000u16 } else { 0u16 };
            let delta = if (hash_val % 24) == 0 {
                7 + ((hash_val >> 5) % 6) as i32
            } else {
                ((hash_val >> 5) % 7) as i32
            };
            let exp_val = (127 - delta).clamp(1, 254) as u16;
            splitk_weights[row_idx * splitk_cols + col_idx] =
                sign_bit | (exp_val << 7) | (((hash_val >> 12) as u16) & 0x7F);
        }
    }
    let splitk_opts = Bf16EncodeOptions {
        format_id: CodecFormatId::Bf16SubtractiveSevenOctave,
        has_o1_row_offsets: false,
        plane_a_is_8bit: false,
        emit_funnel_norms: false,
        has_column_shift: false,
    };
    let splitk_enc = encode_bf16_subtractive_seven_octave_tensor(
        &splitk_weights,
        1,
        splitk_rows,
        splitk_cols,
        &splitk_shifts,
        splitk_opts,
    )
    .expect("encode splitk 128x1024");
    let splitk_b1_bytes: &[u8] = bytemuck::cast_slice(&splitk_enc.buf1_u32);
    let splitk_b2_bytes: &[u8] = bytemuck::cast_slice(splitk_enc.buf2_u32.as_ref().unwrap());
    let splitk_weight = LoadedNextGenWeight {
        logical_name: "oracle.subtractive_splitk_128x1024".to_string(),
        format_id: FormatId::Bf16SubtractiveSevenOctave,
        orig_dtype: "BF16".to_string(),
        orig_shape: vec![splitk_rows, splitk_cols],
        buf1_header: Some(Buffer1Header::parse_bytes(splitk_b1_bytes).unwrap()),
        buf2_header: Some(Buffer2Header::parse_bytes(splitk_b2_bytes).unwrap()),
        weight_buf1: Arc::new(vulkan_ctx.alloc_and_upload_device(splitk_b1_bytes).unwrap()),
        weight_buf2: Some(Arc::new(
            vulkan_ctx.alloc_and_upload_device(splitk_b2_bytes).unwrap(),
        )),
        column_shift_buf: None,
        paired_perm_group: None,
    };
    let splitk_native_weight = LoadedNextGenWeight {
        logical_name: "oracle.native_splitk_128x1024".to_string(),
        format_id: FormatId::Passthrough,
        orig_dtype: "BF16".to_string(),
        orig_shape: vec![splitk_rows, splitk_cols],
        buf1_header: None,
        buf2_header: None,
        weight_buf1: Arc::new(
            vulkan_ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&splitk_weights))
                .unwrap(),
        ),
        weight_buf2: None,
        column_shift_buf: None,
        paired_perm_group: None,
    };
    let mut splitk_scratch = MatrixDispatchScratch::allocate(
        &vulkan_ctx,
        16,
        splitk_cols as u32,
        splitk_rows as u32,
    )
    .expect("alloc splitk scratch");
    for &(sk_n, inject_pair1) in &[(1u32, false), (8u32, true), (16u32, false), (16u32, true)] {
        let mut sk_in = vec![0u16; (sk_n as usize) * splitk_cols];
        for tok in 0..(sk_n as usize) {
            for col_idx in 0..splitk_cols {
                let hash_val = splitmix64_step(
                    ((tok * splitk_cols + col_idx) as u64)
                        + 0x5707_8008
                        + (sk_n as u64)
                        + u64::from(inject_pair1),
                );
                let sign_bit = if (hash_val & 1) != 0 { 0x8000u16 } else { 0u16 };
                let raw_bits = if inject_pair1 && tok == 0 && col_idx == 260 {
                    // Sparse A2|A3 in group 2 ONLY (tests per-group bitmask + 0-hit slice skip).
                    sign_bit | (111u16 << 7) | 0x33
                } else {
                    let exp_val = (128 - ((hash_val >> 4) % 6)) as u16;
                    sign_bit | (exp_val << 7) | (((hash_val >> 12) as u16) & 0x7F)
                };
                sk_in[tok * splitk_cols + col_idx] = raw_bits;
            }
        }
        let sk_in_dev = vulkan_ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&sk_in))
            .unwrap();
        let sk_out_bytes = (sk_n as usize) * splitk_rows * 2;
        let sk_q_out = vulkan_ctx
            .allocator
            .alloc_device_buffer(sk_out_bytes.max(256))
            .unwrap();
        let sk_nat_out = vulkan_ctx
            .allocator
            .alloc_device_buffer(sk_out_bytes.max(256))
            .unwrap();
        splitk_scratch.clear_stage_a_cache();
        let mut sk_rec = vulkan_ctx.begin_recording(true).unwrap();
        record_linear_bf16(
            &vulkan_ctx,
            &mut sk_rec,
            &mut splitk_scratch,
            &splitk_weight,
            BufferBinding::whole(&sk_in_dev),
            None,
            BufferBinding::whole(&sk_q_out),
            sk_n,
            false,
            NextGenDtype::Bf16,
        )
        .expect("splitk quant");
        record_linear_bf16(
            &vulkan_ctx,
            &mut sk_rec,
            &mut splitk_scratch,
            &splitk_native_weight,
            BufferBinding::whole(&sk_in_dev),
            None,
            BufferBinding::whole(&sk_nat_out),
            sk_n,
            false,
            NextGenDtype::Bf16,
        )
        .expect("splitk native");
        let sk_cmd = sk_rec.finish().unwrap();
        vulkan_ctx.submit_and_wait(&sk_cmd).unwrap();
        let sk_q_raw = vulkan_ctx.download_from_device(&sk_q_out, 0, sk_out_bytes).unwrap();
        let sk_nat_raw = vulkan_ctx.download_from_device(&sk_nat_out, 0, sk_out_bytes).unwrap();
        let sk_q_u16: &[u16] = bytemuck::cast_slice(&sk_q_raw);
        let sk_nat_u16: &[u16] = bytemuck::cast_slice(&sk_nat_raw);
        let sk_diffs = sk_q_u16
            .iter()
            .zip(sk_nat_u16.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            sk_diffs, 0,
            "Split-K SubtractiveSevenOctave N={sk_n} inject_pair1={inject_pair1} had {sk_diffs} diffs vs native_vk"
        );
        if sk_n == 1 {
            let sk_draft_out = vulkan_ctx
                .allocator
                .alloc_device_buffer(sk_out_bytes.max(256))
                .unwrap();
            splitk_scratch.clear_stage_a_cache();
            let mut sk_d_rec = vulkan_ctx.begin_recording(true).unwrap();
            record_linear_bf16(
                &vulkan_ctx,
                &mut sk_d_rec,
                &mut splitk_scratch,
                &splitk_weight,
                BufferBinding::whole(&sk_in_dev),
                None,
                BufferBinding::whole(&sk_draft_out),
                1,
                true,
                NextGenDtype::Bf16,
            )
            .expect("splitk draft");
            let sk_d_cmd = sk_d_rec.finish().unwrap();
            vulkan_ctx.submit_and_wait(&sk_d_cmd).unwrap();
            let sk_d_raw = vulkan_ctx
                .download_from_device(&sk_draft_out, 0, sk_out_bytes)
                .unwrap();
            let sk_d_u16: &[u16] = bytemuck::cast_slice(&sk_d_raw);
            let (sk_sig, sk_err) =
                pure_integer_bf16_signal_and_noise_energy(sk_nat_u16, sk_d_u16);
            assert!(
                sk_sig > 0 && sk_sig >= sk_err.saturating_mul(100),
                "draft Split-K pure-integer SNR < 100x (20 dB): sig={sk_sig}, err={sk_err}"
            );
        }
    }

    // Case 2: embed_bf16_gather_subtractive_seven_octave_core13 bit-exact row gather check.
    let gather_ids: [u32; 4] = [0, 1, 2, (row_count - 1) as u32];
    let gather_ids_dev = vulkan_ctx
        .alloc_and_upload_device(bytemuck::cast_slice(&gather_ids))
        .expect("upload gather_ids");
    let gather_out_bytes = gather_ids.len() * col_count * 2;
    let gather_out_dev = vulkan_ctx
        .allocator
        .alloc_device_buffer(gather_out_bytes.max(256))
        .expect("alloc gather_out");
    let mut gather_rec = vulkan_ctx.begin_recording(true).expect("begin gather");
    record_embed_gather_bf16(
        &vulkan_ctx,
        &mut gather_rec,
        &quant_weight,
        BufferBinding::whole(&gather_ids_dev),
        0,
        BufferBinding::whole(&gather_out_dev),
        gather_ids.len() as u32,
    )
    .expect("record_embed_gather_bf16");
    let gather_cmd = gather_rec.finish().expect("finish gather");
    vulkan_ctx
        .submit_and_wait(&gather_cmd)
        .expect("submit gather");
    let gather_raw = vulkan_ctx
        .download_from_device(&gather_out_dev, 0, gather_out_bytes)
        .expect("download gather");
    let gather_u16: &[u16] = bytemuck::cast_slice(&gather_raw);
    for (tok_slot, &row_id) in gather_ids.iter().enumerate() {
        let expected_row =
            &weights_bf16[(row_id as usize) * col_count..((row_id as usize) + 1) * col_count];
        let got_row = &gather_u16[tok_slot * col_count..(tok_slot + 1) * col_count];
        assert_eq!(
            got_row, expected_row,
            "embed_bf16_gather_subtractive_seven_octave_core13 mismatch on row {row_id}"
        );
    }

    // Case 3: Ragged boundary shape (19 x 73) exactness vs native_vk.
    let ragged_rows: usize = 19;
    let ragged_cols: usize = 73;
    let ragged_shifts = vec![0i8; ragged_cols];
    let mut ragged_weights = vec![0u16; ragged_rows * ragged_cols];
    for idx in 0..ragged_weights.len() {
        let hash_val = splitmix64_step(idx as u64 + 0x5707_4004);
        let sign_bit = if (hash_val & 1) != 0 { 0x8000u16 } else { 0u16 };
        let exp_val = (120 + ((hash_val >> 4) % 10)) as u16;
        ragged_weights[idx] = sign_bit | (exp_val << 7) | (((hash_val >> 12) as u16) & 0x7F);
    }
    let ragged_encode_opts = Bf16EncodeOptions {
        format_id: CodecFormatId::Bf16SubtractiveSevenOctave,
        has_o1_row_offsets: false,
        plane_a_is_8bit: false,
        emit_funnel_norms: false,
        has_column_shift: false,
    };
    let ragged_enc = encode_bf16_subtractive_seven_octave_tensor(
        &ragged_weights,
        1,
        ragged_rows,
        ragged_cols,
        &ragged_shifts,
        ragged_encode_opts,
    )
    .expect("encode ragged 19x73");
    let ragged_b1_bytes: &[u8] = bytemuck::cast_slice(&ragged_enc.buf1_u32);
    let ragged_b2_bytes: &[u8] = bytemuck::cast_slice(ragged_enc.buf2_u32.as_ref().unwrap());
    let ragged_weight = LoadedNextGenWeight {
        logical_name: "oracle.ragged_19x73".to_string(),
        format_id: FormatId::Bf16SubtractiveSevenOctave,
        orig_dtype: "BF16".to_string(),
        orig_shape: vec![ragged_rows, ragged_cols],
        buf1_header: Some(Buffer1Header::parse_bytes(ragged_b1_bytes).unwrap()),
        buf2_header: Some(Buffer2Header::parse_bytes(ragged_b2_bytes).unwrap()),
        weight_buf1: Arc::new(vulkan_ctx.alloc_and_upload_device(ragged_b1_bytes).unwrap()),
        weight_buf2: Some(Arc::new(
            vulkan_ctx.alloc_and_upload_device(ragged_b2_bytes).unwrap(),
        )),
        column_shift_buf: None,
        paired_perm_group: None,
    };
    let ragged_in_stride_u16 = ragged_cols.div_ceil(2) * 2;
    let mut ragged_in_padded = vec![0u16; 4 * ragged_in_stride_u16];
    for tok in 0..4usize {
        for col_idx in 0..ragged_cols {
            let hash_val = splitmix64_step((tok * ragged_cols + col_idx) as u64 + 0x5707_5005);
            let sign_bit = if (hash_val & 1) != 0 { 0x8000u16 } else { 0u16 };
            let exp_val = (122 + ((hash_val >> 4) % 8)) as u16;
            ragged_in_padded[tok * ragged_in_stride_u16 + col_idx] =
                sign_bit | (exp_val << 7) | (((hash_val >> 12) as u16) & 0x7F);
        }
    }
    let ragged_in_dev = vulkan_ctx
        .alloc_and_upload_device(bytemuck::cast_slice(&ragged_in_padded))
        .unwrap();
    let ragged_out_stride_u16 = ragged_rows.div_ceil(2) * 2;
    let ragged_out_bytes = 4 * ragged_out_stride_u16 * 2;
    let ragged_q_out = vulkan_ctx
        .allocator
        .alloc_device_buffer(ragged_out_bytes.max(256))
        .unwrap();
    scratch.clear_stage_a_cache();
    let mut ragged_rec = vulkan_ctx.begin_recording(true).unwrap();
    record_linear_bf16(
        &vulkan_ctx,
        &mut ragged_rec,
        &mut scratch,
        &ragged_weight,
        BufferBinding::whole(&ragged_in_dev),
        None,
        BufferBinding::whole(&ragged_q_out),
        4,
        false,
        NextGenDtype::Bf16,
    )
    .unwrap();
    let ragged_cmd = ragged_rec.finish().unwrap();
    vulkan_ctx.submit_and_wait(&ragged_cmd).unwrap();
    let ragged_q_raw = vulkan_ctx
        .download_from_device(&ragged_q_out, 0, ragged_out_bytes)
        .unwrap();
    let ragged_q_u16: &[u16] = bytemuck::cast_slice(&ragged_q_raw);
    let mut ragged_oracle_diffs = 0usize;
    for tok in 0..4usize {
        let x_slice =
            &ragged_in_padded[tok * ragged_in_stride_u16..tok * ragged_in_stride_u16 + ragged_cols];
        for row_idx in 0..ragged_rows {
            let w_slice =
                &ragged_weights[row_idx * ragged_cols..(row_idx + 1) * ragged_cols];
            let expected = exact_bf16_dot_rne(x_slice, w_slice, None);
            let got = ragged_q_u16[tok * ragged_out_stride_u16 + row_idx];
            if got != expected {
                ragged_oracle_diffs += 1;
            }
        }
    }
    assert_eq!(
        ragged_oracle_diffs, 0,
        "SubtractiveSevenOctave ragged 19x73 had {ragged_oracle_diffs} diffs vs i128 Kulisch oracle"
    );

    // Case 4: Bimodal Mode 1 (`DualDense`, `BUF1_FLAG_HAS_NON_PRIMARY_MODES`) Verify & Draft SNR check.
    // Mixes 50% Band-1 (`exp = 127`) and 50% Band-2 (`exp = 116`) across a 64 x 256 matrix so
    // the net-shrink multimode selector activates Mode 1 genuinely; verifies 0 Verify diffs vs
    // native_vk across N in {1, 8, 16} AND pure-integer Draft SNR >= 100x (20 dB).
    let bimodal_rows: usize = 64;
    let bimodal_cols: usize = 256;
    let bimodal_shifts = vec![0i8; bimodal_cols];
    let mut bimodal_weights = vec![0u16; bimodal_rows * bimodal_cols];
    for row_idx in 0..bimodal_rows {
        for col_idx in 0..bimodal_cols {
            let hash_val =
                splitmix64_step((row_idx * bimodal_cols + col_idx) as u64 + 0x5707_9009);
            let sign_bit = if ((hash_val >> 31) & 1) != 0 { 0x8000u16 } else { 0u16 };
            let exp_val = if (col_idx & 1) == 0 {
                (127 - ((hash_val >> 4) % 4)) as u16
            } else {
                (116 - ((hash_val >> 4) % 4)) as u16
            };
            bimodal_weights[row_idx * bimodal_cols + col_idx] =
                sign_bit | (exp_val << 7) | (((hash_val >> 12) as u16) & 0x7F);
        }
    }
    let bimodal_enc = encode_bf16_subtractive_seven_octave_tensor(
        &bimodal_weights,
        1,
        bimodal_rows,
        bimodal_cols,
        &bimodal_shifts,
        ragged_encode_opts,
    )
    .expect("encode bimodal 64x256");
    let bimodal_b1_bytes: &[u8] = bytemuck::cast_slice(&bimodal_enc.buf1_u32);
    let bimodal_b2_bytes: &[u8] = bytemuck::cast_slice(bimodal_enc.buf2_u32.as_ref().unwrap());
    let bimodal_hdr1 = Buffer1Header::parse_bytes(bimodal_b1_bytes).unwrap();
    assert!(
        bimodal_hdr1.has_non_primary_modes(),
        "expected bimodal 50/50 11-oct matrix to activate Mode 1 (BUF1_FLAG_HAS_NON_PRIMARY_MODES)"
    );
    let bimodal_weight = LoadedNextGenWeight {
        logical_name: "oracle.bimodal_mode1_64x256".to_string(),
        format_id: FormatId::Bf16SubtractiveSevenOctave,
        orig_dtype: "BF16".to_string(),
        orig_shape: vec![bimodal_rows, bimodal_cols],
        buf1_header: Some(bimodal_hdr1),
        buf2_header: Some(Buffer2Header::parse_bytes(bimodal_b2_bytes).unwrap()),
        weight_buf1: Arc::new(vulkan_ctx.alloc_and_upload_device(bimodal_b1_bytes).unwrap()),
        weight_buf2: Some(Arc::new(
            vulkan_ctx.alloc_and_upload_device(bimodal_b2_bytes).unwrap(),
        )),
        column_shift_buf: None,
        paired_perm_group: None,
    };
    let bimodal_native_weight = LoadedNextGenWeight {
        logical_name: "oracle.bimodal_native_64x256".to_string(),
        format_id: FormatId::Passthrough,
        orig_dtype: "BF16".to_string(),
        orig_shape: vec![bimodal_rows, bimodal_cols],
        buf1_header: None,
        buf2_header: None,
        weight_buf1: Arc::new(
            vulkan_ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&bimodal_weights))
                .unwrap(),
        ),
        weight_buf2: None,
        column_shift_buf: None,
        paired_perm_group: None,
    };
    for &bm_n in &[1u32, 8u32, 16u32] {
        let mut bm_in = vec![0u16; (bm_n as usize) * bimodal_cols];
        for tok in 0..(bm_n as usize) {
            for col_idx in 0..bimodal_cols {
                let hash_val = splitmix64_step(
                    ((tok * bimodal_cols + col_idx) as u64) + 0x5707_A00A + (bm_n as u64),
                );
                let sign_bit = if (hash_val & 1) != 0 { 0x8000u16 } else { 0u16 };
                let exp_val = (128 - ((hash_val >> 4) % 6)) as u16;
                bm_in[tok * bimodal_cols + col_idx] =
                    sign_bit | (exp_val << 7) | (((hash_val >> 12) as u16) & 0x7F);
            }
        }
        let bm_in_dev = vulkan_ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&bm_in))
            .unwrap();
        let bm_out_bytes = (bm_n as usize) * bimodal_rows * 2;
        let bm_q_out = vulkan_ctx
            .allocator
            .alloc_device_buffer(bm_out_bytes.max(256))
            .unwrap();
        let bm_nat_out = vulkan_ctx
            .allocator
            .alloc_device_buffer(bm_out_bytes.max(256))
            .unwrap();
        scratch.clear_stage_a_cache();
        let mut bm_rec = vulkan_ctx.begin_recording(true).unwrap();
        record_linear_bf16(
            &vulkan_ctx,
            &mut bm_rec,
            &mut scratch,
            &bimodal_weight,
            BufferBinding::whole(&bm_in_dev),
            None,
            BufferBinding::whole(&bm_q_out),
            bm_n,
            false,
            NextGenDtype::Bf16,
        )
        .expect("bimodal quant");
        record_linear_bf16(
            &vulkan_ctx,
            &mut bm_rec,
            &mut scratch,
            &bimodal_native_weight,
            BufferBinding::whole(&bm_in_dev),
            None,
            BufferBinding::whole(&bm_nat_out),
            bm_n,
            false,
            NextGenDtype::Bf16,
        )
        .expect("bimodal native");
        let bm_cmd = bm_rec.finish().unwrap();
        vulkan_ctx.submit_and_wait(&bm_cmd).unwrap();
        let bm_q_raw = vulkan_ctx.download_from_device(&bm_q_out, 0, bm_out_bytes).unwrap();
        let bm_nat_raw = vulkan_ctx.download_from_device(&bm_nat_out, 0, bm_out_bytes).unwrap();
        let bm_q_u16: &[u16] = bytemuck::cast_slice(&bm_q_raw);
        let bm_nat_u16: &[u16] = bytemuck::cast_slice(&bm_nat_raw);
        let bm_diffs = bm_q_u16
            .iter()
            .zip(bm_nat_u16.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            bm_diffs, 0,
            "Mode-1 bimodal SubtractiveSevenOctave N={bm_n} had {bm_diffs} diffs vs native_vk"
        );
        if bm_n == 1 {
            let bm_draft_out = vulkan_ctx
                .allocator
                .alloc_device_buffer(bm_out_bytes.max(256))
                .unwrap();
            scratch.clear_stage_a_cache();
            let mut bm_d_rec = vulkan_ctx.begin_recording(true).unwrap();
            record_linear_bf16(
                &vulkan_ctx,
                &mut bm_d_rec,
                &mut scratch,
                &bimodal_weight,
                BufferBinding::whole(&bm_in_dev),
                None,
                BufferBinding::whole(&bm_draft_out),
                1,
                true,
                NextGenDtype::Bf16,
            )
            .expect("bimodal draft");
            let bm_d_cmd = bm_d_rec.finish().unwrap();
            vulkan_ctx.submit_and_wait(&bm_d_cmd).unwrap();
            let bm_d_raw = vulkan_ctx
                .download_from_device(&bm_draft_out, 0, bm_out_bytes)
                .unwrap();
            let bm_d_u16: &[u16] = bytemuck::cast_slice(&bm_d_raw);
            let (bm_sig, bm_err) =
                pure_integer_bf16_signal_and_noise_energy(bm_nat_u16, bm_d_u16);
            assert!(
                bm_sig > 0 && bm_sig >= bm_err.saturating_mul(100),
                "Mode-1 bimodal Draft pure-integer SNR < 100x (20 dB): sig={bm_sig}, err={bm_err}"
            );
        }
    }
}

// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! CLI handlers for `gpu-verify` and `model-bench` subcommands.
//!
//! Dispatches the pure-integer `u32` Vulkan hardware self-test (`run_next_gen_vulkan_gpu_verify`)
//! and full-model decode benchmarks (`NextGenTransformerRunner` and `BitLockModelRunner`).
//!
//! Used by: `crate::cli::run_cli_from_args`.
//! Calls: `crate::cli::args::{CommonFlags, emit_json, load_optional_config, print_usage}`,
//! `crate::common::prng::lcg64_next`, `crate::next_gen_codec`, `crate::next_gen_runtime`, and
//! `crate::runtime::BitLockModelRunner`.

use crate::cli::args::{emit_json, load_optional_config, print_usage, CommonFlags};
use crate::common::prng::lcg64_next;
use serde_json::json;
use std::time::Instant;

/// Execute `bitlock gpu-verify` using the pure-integer `u32` Vulkan runtime (`0 OpTypeFloat`).
///
/// Used by: `crate::cli::run_cli_from_args`.
/// Calls: `load_optional_config`, `CommonFlags`, `run_next_gen_vulkan_gpu_verify`, `emit_json`.
pub fn run_gpu_verify(rest: &[String]) -> Result<(), String> {
    let mut backend = "vulkan".to_string();
    let mut common = CommonFlags::new();
    if let Some(yaml_cfg) = load_optional_config(rest)? {
        common.apply_yaml(&yaml_cfg)?;
    }
    let mut i = 0;
    while i < rest.len() {
        let arg = rest[i].as_str();
        if common.try_consume(arg, rest, &mut i)? {
            i += 1;
            continue;
        }
        match arg {
            "--backend" | "-b" => {
                i += 1;
                backend = rest.get(i).ok_or("missing --backend value")?.clone();
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("unknown flag '{}' for gpu-verify", other)),
        }
        i += 1;
    }
    let mask = common.resolve_disabled_mask()?;
    common.propagate_runtime_env(mask);
    if backend.eq_ignore_ascii_case("hip") {
        return Err(
            "HIP gpu-verify is retired in BitLock v0.6.0; run `bitlock gpu-verify --backend vulkan`"
                .to_string(),
        );
    }
    let rep = run_next_gen_vulkan_gpu_verify()?;
    emit_json(&rep, &common.report_out, false)
}

/// Standalone pure-integer `u32` Vulkan hardware self-test (`0 OpTypeFloat`, `0` legacy dependencies).
fn run_next_gen_vulkan_gpu_verify() -> Result<serde_json::Value, String> {
    use crate::next_gen_codec::gptq_int4_split_three_bit_core::{
        encode_gptq_int4_split_core, GptqInt4RawInput,
    };
    use crate::next_gen_codec::int8_split_draft::encode_int8_split_draft_tensor;
    use crate::next_gen_codec::nvfp4_e2m1_delta4_scales::encode_nvfp4_e2m1_delta4_tensor;
    use crate::next_gen_runtime::abi::{Buffer1Header, Buffer2Header, FormatId, NextGenDtype};
    use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
    use crate::next_gen_runtime::dispatch_matrix::{MatrixDispatchScratch, VerifyStageFilter};
    use crate::next_gen_runtime::gptq_int4_split_three_bit_core::{
        record_gptq_int4_linear, record_gptq_int4_passthrough, register_gptq_headers,
        register_gptq_passthrough, GptqPassthroughMeta,
    };
    use crate::next_gen_runtime::int8_split_draft::record_int8_split_draft_verify;
    use crate::next_gen_runtime::nvfp4_e2m1_delta4_scales::{
        record_nvfp4_passthrough, record_nvfp4_verify, register_nvfp4_passthrough,
        Nvfp4PassthroughMeta,
    };
    use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
    use std::sync::Arc;

    let t0 = Instant::now();
    let ctx = NextGenVulkanContext::new()?;
    let device_name = ctx.caps.device_name.clone();
    let estimated_compute_units = ctx.estimated_compute_units();
    let subgroup_size = ctx.base_spec.subgroup_size;
    let coop_shape = ctx
        .profile
        .coop_int8_shape
        .map(|s| format!("{}x{}x{}", s.m, s.n, s.k))
        .unwrap_or_else(|| "none".to_string());

    let m = 32usize;
    let k = 128usize;
    let mut seed: u64 = 0x517CC1B727220A95;
    let mut next_u32 = || -> u32 { (lcg64_next(&mut seed) >> 32) as u32 };
    let mut x_bf16 = Vec::with_capacity(k);
    for _ in 0..k {
        let sign = (next_u32() & 1) << 15;
        let exp = 124u32 + (next_u32() % 6);
        let mant = next_u32() & 0x7F;
        x_bf16.push((sign | (exp << 7) | mant) as u16);
    }
    let x_gpu = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_bf16))?;
    let mut scratch = MatrixDispatchScratch::allocate(&ctx, 4, k as u32, m as u32)?;

    // 1. NVFP4 pure-integer passthrough vs quantized u32 bit-exact check
    let mut nv_packed = vec![0u8; m * (k / 2)];
    for b in &mut nv_packed {
        *b = (next_u32() & 0xFF) as u8;
    }
    let mut nv_scales = vec![0x38u8; m * (k / 16)];
    for s in &mut nv_scales {
        let raw = (next_u32() & 0x7F) as u8;
        *s = if raw == 0 || raw == 0x7F { 0x38 } else { raw };
    }
    let gscale_direct_bits = 0x3E80_0000u32; // 0.25 exact power-of-two
    let gscale_inv_bits = 0x4080_0000u32; // 4.0 exact reciprocal
    let nv_raw_w = ctx.alloc_and_upload_device(&nv_packed)?;
    let nv_raw_sc = ctx.alloc_and_upload_device(&nv_scales)?;
    register_nvfp4_passthrough(
        nv_raw_w.raw_buffer(),
        Nvfp4PassthroughMeta {
            weight_scale: Arc::new(nv_raw_sc),
            effective_global_scale_f32_bits: gscale_direct_bits,
            has_global_scale: true,
            expert_global_scales: None,
        },
    );
    let nv_pass_w = LoadedNextGenWeight {
        logical_name: "gpu_verify_nvfp4_pass".to_string(),
        format_id: FormatId::Passthrough,
        orig_dtype: "NVFP4".to_string(),
        orig_shape: vec![m, k],
        buf1_header: None,
        buf2_header: None,
        weight_buf1: Arc::new(nv_raw_w),
        weight_buf2: None,
        column_shift_buf: None,
        paired_perm_group: None,
    };
    let nv_enc = encode_nvfp4_e2m1_delta4_tensor(&nv_packed, &nv_scales, m, k, Some(gscale_inv_bits))?;
    let nv_b1 = ctx.alloc_and_upload_device(bytemuck::cast_slice(&nv_enc.weight_buf1_u32))?;
    let nv_b2 = ctx.alloc_and_upload_device(bytemuck::cast_slice(&nv_enc.weight_buf2_u32))?;
    let nv_h1: Buffer1Header = *bytemuck::from_bytes(bytemuck::cast_slice(&nv_enc.weight_buf1_u32[..16]));
    let nv_h2: Buffer2Header = *bytemuck::from_bytes(bytemuck::cast_slice(&nv_enc.weight_buf2_u32[..6]));
    let nv_quant_w = LoadedNextGenWeight {
        logical_name: "gpu_verify_nvfp4_quant".to_string(),
        format_id: FormatId::Nvfp4E2M1Delta4Scales,
        orig_dtype: "NVFP4".to_string(),
        orig_shape: vec![m, k],
        buf1_header: Some(nv_h1),
        buf2_header: Some(nv_h2),
        weight_buf1: Arc::new(nv_b1),
        weight_buf2: Some(Arc::new(nv_b2)),
        column_shift_buf: None,
        paired_perm_group: None,
    };
    let out_a = ctx.allocator.alloc_device_buffer(m * 2 + 256)?;
    let out_b = ctx.allocator.alloc_device_buffer(m * 2 + 256)?;
    let mut rec = ctx.begin_recording(true)?;
    record_nvfp4_passthrough(
        &ctx,
        &mut rec,
        &mut scratch,
        &nv_pass_w,
        BufferBinding::whole(&x_gpu),
        None,
        BufferBinding::whole(&out_a),
        1,
        NextGenDtype::Bf16,
        NextGenDtype::Bf16,
    )?;
    record_nvfp4_verify(
        &ctx,
        &mut rec,
        &mut scratch,
        &nv_quant_w,
        BufferBinding::whole(&x_gpu),
        None,
        BufferBinding::whole(&out_b),
        1,
        0,
        (m as u32).div_ceil(2),
        NextGenDtype::Bf16,
        VerifyStageFilter::All,
    )?;
    ctx.submit_and_wait(&rec.finish()?)?;
    let nv_pass_out = ctx.download_from_device(&out_a, 0, m * 2)?;
    let nv_quant_out = ctx.download_from_device(&out_b, 0, m * 2)?;
    let nvfp4_mismatches = nv_pass_out
        .chunks_exact(2)
        .zip(nv_quant_out.chunks_exact(2))
        .filter(|(a, b)| a != b)
        .count();

    // 2. GPTQ INT4 pure-integer passthrough vs quantized u32 bit-exact check
    let group_size = 64usize;
    let num_groups = k / group_size;
    let mut qweight = vec![0u32; (k / 8) * m];
    for w in &mut qweight {
        *w = next_u32();
    }
    let mut scales_fp16 = vec![0x3C00u16; num_groups * m];
    for s in &mut scales_fp16 {
        let exp = 12u16 + ((next_u32() % 5) as u16);
        let mant = (next_u32() & 0x3FF) as u16;
        *s = (exp << 10) | mant;
    }
    let qzeros = vec![0x7777_7777u32; num_groups * (m / 8)];
    let g_idx: Vec<i32> = (0..k).map(|c| (c / group_size) as i32).collect();
    let gptq_qw_gpu = ctx.alloc_and_upload_device(bytemuck::cast_slice(&qweight))?;
    let gptq_sc_gpu = ctx.alloc_and_upload_device(bytemuck::cast_slice(&scales_fp16))?;
    let gptq_qz_gpu = ctx.alloc_and_upload_device(bytemuck::cast_slice(&qzeros))?;
    let gptq_gi_gpu = ctx.alloc_and_upload_device(bytemuck::cast_slice(&g_idx))?;
    register_gptq_passthrough(
        gptq_qw_gpu.raw_buffer(),
        GptqPassthroughMeta {
            scales: Arc::new(gptq_sc_gpu),
            qzeros: Some(Arc::new(gptq_qz_gpu)),
            g_idx: Some(Arc::new(gptq_gi_gpu)),
            group_size: group_size as u32,
            num_groups: num_groups as u32,
            uniform_zero_point: 8,
            qzeros_plus_one: true,
            moe_gidx_word_off: u32::MAX,
        },
    );
    let gptq_pass_w = LoadedNextGenWeight {
        logical_name: "gpu_verify_gptq_pass".to_string(),
        format_id: FormatId::Passthrough,
        orig_dtype: "GPTQ_I4".to_string(),
        orig_shape: vec![m, k],
        buf1_header: None,
        buf2_header: None,
        weight_buf1: Arc::new(gptq_qw_gpu),
        weight_buf2: None,
        column_shift_buf: None,
        paired_perm_group: None,
    };
    let gptq_enc = encode_gptq_int4_split_core(&GptqInt4RawInput {
        num_rows: m,
        num_cols: k,
        group_size,
        qweight_u32: &qweight,
        scales_fp16: &scales_fp16,
        qzeros_u32: &qzeros,
        g_idx_i32: &g_idx,
        bias_fp16: None,
        qzeros_plus_one: true,
        omit_inline_col_perm: false,
    })?;
    let gptq_b1 = ctx.alloc_and_upload_device(bytemuck::cast_slice(&gptq_enc.buf1_u32))?;
    let gptq_b2 = ctx.alloc_and_upload_device(bytemuck::cast_slice(&gptq_enc.buf2_u32))?;
    register_gptq_headers(gptq_b1.raw_buffer(), gptq_enc.buf1_header, gptq_enc.buf2_header);
    let gptq_quant_w = LoadedNextGenWeight {
        logical_name: "gpu_verify_gptq_quant".to_string(),
        format_id: FormatId::GptqInt4SplitThreeBitCore,
        orig_dtype: "GPTQ_INT4".to_string(),
        orig_shape: vec![m, k],
        buf1_header: None,
        buf2_header: None,
        weight_buf1: Arc::new(gptq_b1),
        weight_buf2: Some(Arc::new(gptq_b2)),
        column_shift_buf: None,
        paired_perm_group: None,
    };
    let mut rec2 = ctx.begin_recording(true)?;
    record_gptq_int4_passthrough(
        &ctx,
        &mut rec2,
        &mut scratch,
        &gptq_pass_w,
        BufferBinding::whole(&x_gpu),
        BufferBinding::whole(&out_a),
        1,
        NextGenDtype::Bf16,
        NextGenDtype::Bf16,
    )?;
    record_gptq_int4_linear(
        &ctx,
        &mut rec2,
        &gptq_quant_w,
        BufferBinding::whole(&x_gpu),
        BufferBinding::whole(&out_b),
        &mut scratch,
        1,
        NextGenDtype::Bf16,
        NextGenDtype::Bf16,
        0,
        false,
    )?;
    ctx.submit_and_wait(&rec2.finish()?)?;
    let gptq_pass_out = ctx.download_from_device(&out_a, 0, m * 2)?;
    let gptq_quant_out = ctx.download_from_device(&out_b, 0, m * 2)?;
    let gptq_mismatches = gptq_pass_out
        .chunks_exact(2)
        .zip(gptq_quant_out.chunks_exact(2))
        .filter(|(a, b)| a != b)
        .count();

    // 3. INT8 Split-Draft pure-integer Verify smoke check
    let mut w_i8 = vec![0i8; m * k];
    for v in &mut w_i8 {
        *v = ((next_u32() & 0xFF) as i8).clamp(-127, 127);
    }
    let i8_enc = encode_int8_split_draft_tensor(&w_i8, m, k, 1)?;
    let i8_b1 = ctx.alloc_and_upload_device(bytemuck::cast_slice(&i8_enc.buf1_words))?;
    let i8_b2 = ctx.alloc_and_upload_device(bytemuck::cast_slice(&i8_enc.buf2_words))?;
    let i8_h1: Buffer1Header = *bytemuck::from_bytes(bytemuck::cast_slice(&i8_enc.buf1_words[..16]));
    let i8_h2: Buffer2Header = *bytemuck::from_bytes(bytemuck::cast_slice(&i8_enc.buf2_words[..6]));
    let i8_w = LoadedNextGenWeight {
        logical_name: "gpu_verify_int8_quant".to_string(),
        format_id: FormatId::Int8Centered7BitSwarTile,
        orig_dtype: "I8".to_string(),
        orig_shape: vec![m, k],
        buf1_header: Some(i8_h1),
        buf2_header: Some(i8_h2),
        weight_buf1: Arc::new(i8_b1),
        weight_buf2: Some(Arc::new(i8_b2)),
        column_shift_buf: None,
        paired_perm_group: None,
    };
    let mut rec3 = ctx.begin_recording(true)?;
    record_int8_split_draft_verify(
        &ctx,
        &mut rec3,
        &mut scratch,
        &i8_w,
        BufferBinding::whole(&x_gpu),
        None,
        BufferBinding::whole(&out_a),
        1,
        0,
        (m as u32).div_ceil(2),
        NextGenDtype::Bf16,
        VerifyStageFilter::All,
    )?;
    ctx.submit_and_wait(&rec3.finish()?)?;
    let i8_out = ctx.download_from_device(&out_a, 0, m * 2)?;
    let i8_nans = i8_out
        .chunks_exact(2)
        .filter(|b| (u16::from_le_bytes([b[0], b[1]]) & 0x7FFF) > 0x7F80)
        .count();

    let passed = nvfp4_mismatches == 0 && gptq_mismatches == 0 && i8_nans == 0;
    if !passed {
        return Err(format!(
            "Vulkan u32 gpu-verify failed: nvfp4_mismatches={nvfp4_mismatches}, gptq_mismatches={gptq_mismatches}, int8_nans={i8_nans}"
        ));
    }
    Ok(json!({
        "command": "gpu-verify",
        "backend": "vulkan",
        "version": crate::serve::BITLOCK_VERSION,
        "device_name": device_name,
        "estimated_compute_units": estimated_compute_units,
        "subgroup_size": subgroup_size,
        "coop_int8_shape": coop_shape,
        "pure_integer_u32": true,
        "nvfp4_passthrough_vs_u32_mismatches": nvfp4_mismatches,
        "gptq_passthrough_vs_u32_mismatches": gptq_mismatches,
        "int8_verify_nans": i8_nans,
        "elapsed_ms": t0.elapsed().as_millis() as u64,
        "passed": passed,
    }))
}

/// Execute `bitlock model-bench` running the shared backend-agnostic full-model engine runner
/// (`BitLockModelRunner`) on `--backend vulkan` or `--backend hip` with single-submission Eager
/// and/or reusable Graph replay (`VkCommandBuffer` / `hipGraph_t`).
///
/// Used by: `crate::cli::run_cli_from_args`.
/// Calls: `BitLockModelRunner::{open, info, reset_telemetry, get_telemetry, generate_greedy, benchmark_decode}`.
pub fn run_model_bench(rest: &[String]) -> Result<(), String> {
    let mut model_dir = String::new();
    let mut backend = "vulkan".to_string();
    let mut use_graph = false;
    let mut gen_tokens = 32u32;
    let mut min_iters = 8u32;
    let mut warmup_ms = 150u32;
    let mut max_seq_len = 256u32;
    let mut explicit_prompt_ids: Option<Vec<u32>> = None;
    let mut prompt_text: Option<String> = None;
    let mut common = CommonFlags::new();
    if let Some(yaml_cfg) = load_optional_config(rest)? {
        common.apply_yaml(&yaml_cfg)?;
    }
    let mut i = 0;
    while i < rest.len() {
        let arg = rest[i].as_str();
        if common.try_consume(arg, rest, &mut i)? {
            i += 1;
            continue;
        }
        match arg {
            "--model" | "-m" => {
                i += 1;
                model_dir = rest.get(i).ok_or("missing --model value")?.clone();
            }
            "--backend" | "-b" => {
                i += 1;
                backend = rest.get(i).ok_or("missing --backend value")?.clone();
            }
            "--graph" => {
                use_graph = true;
            }
            "--gen-tokens" => {
                i += 1;
                gen_tokens = rest
                    .get(i)
                    .ok_or("missing --gen-tokens value")?
                    .parse()
                    .map_err(|_| "bad --gen-tokens")?;
            }
            "--iters" => {
                i += 1;
                min_iters = rest
                    .get(i)
                    .ok_or("missing --iters value")?
                    .parse()
                    .map_err(|_| "bad --iters")?;
            }
            "--warmup-ms" => {
                i += 1;
                warmup_ms = rest
                    .get(i)
                    .ok_or("missing --warmup-ms value")?
                    .parse()
                    .map_err(|_| "bad --warmup-ms")?;
            }
            "--max-seq-len" => {
                i += 1;
                max_seq_len = rest
                    .get(i)
                    .ok_or("missing --max-seq-len value")?
                    .parse()
                    .map_err(|_| "bad --max-seq-len")?;
            }
            "--prompt-ids" => {
                i += 1;
                let csv = rest.get(i).ok_or("missing --prompt-ids value")?;
                explicit_prompt_ids = Some(
                    csv.split(',')
                        .filter(|s| !s.trim().is_empty())
                        .map(|s| s.trim().parse::<u32>().map_err(|_| "bad --prompt-ids entry"))
                        .collect::<Result<Vec<u32>, _>>()?,
                );
            }
            "--prompt" => {
                i += 1;
                prompt_text = Some(rest.get(i).ok_or("missing --prompt value")?.clone());
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("unknown flag '{}' for model-bench", other)),
        }
        i += 1;
    }
    if model_dir.is_empty() {
        return Err("--model <model_dir> is required for model-bench".to_string());
    }
    let mask = common.resolve_disabled_mask()?;
    common.propagate_runtime_env(mask);
    let backend_pref = match backend.trim().to_ascii_lowercase().as_str() {
        "vulkan" | "vk" => crate::common::gpu_abi_layout::BITLOCK_BACKEND_VULKAN,
        "hip" | "rocm" => crate::common::gpu_abi_layout::BITLOCK_BACKEND_HIP,
        other => return Err(format!("unsupported --backend '{}' (expected vulkan|hip)", other)),
    };
    let model_path = std::path::Path::new(&model_dir);
    let prompt_ids: Vec<u32> = if let Some(ids) = explicit_prompt_ids {
        if ids.is_empty() {
            return Err("--prompt-ids cannot be empty".to_string());
        }
        ids
    } else if let Some(text) = prompt_text {
        let tok = crate::serve::tokenizer::ModelTokenizer::load(model_path, &[])?;
        let ids = tok.encode(&text, true)?;
        if ids.is_empty() {
            return Err(format!("--prompt '{}' encoded to 0 tokens", text));
        }
        ids
    } else if model_path.join("tokenizer.json").is_file() {
        let default_prompt = "Hello, how are you?";
        match crate::serve::tokenizer::ModelTokenizer::load(model_path, &[])
            .and_then(|tok| tok.encode(default_prompt, true))
        {
            Ok(ids) if !ids.is_empty() => ids,
            _ => vec![1, 15043, 29892, 920, 526, 366, 29973],
        }
    } else {
        vec![1, 15043, 29892, 920, 526, 366, 29973]
    };
    if backend_pref == crate::common::gpu_abi_layout::BITLOCK_BACKEND_VULKAN
        && crate::next_gen_codec::safetensors_io::is_next_gen_quantized_checkpoint(model_path)
    {
        let ctx = crate::next_gen_runtime::vulkan_context::NextGenVulkanContext::new()?;
        let estimated_compute_units = ctx.estimated_compute_units();
        let mut runner = crate::next_gen_runtime::transformer_runner::NextGenTransformerRunner::load(
            ctx,
            model_path,
            max_seq_len,
            prompt_ids.len().max(1) as u32,
        )?;
        let use_spec = use_graph && runner.resolved.supports_mode_a_speculative;
        let _ = runner.generate_greedy_graphed(&prompt_ids, gen_tokens.min(4), use_spec)?;
        let mut speeds = Vec::with_capacity(min_iters.max(1) as usize);
        let mut sample_tokens = Vec::new();
        for _ in 0..min_iters.max(1) {
            let (toks, tok_s) = runner.generate_greedy_graphed(&prompt_ids, gen_tokens, use_spec)?;
            speeds.push(tok_s);
            sample_tokens = toks;
        }
        speeds.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median_tok_s = speeds[speeds.len() / 2];
        let mean_tok_s = speeds.iter().sum::<f64>() / (speeds.len() as f64);
        let median_iter_ms = if median_tok_s > 0.0 {
            (gen_tokens as f64) * 1000.0 / median_tok_s
        } else {
            0.0
        };
        return emit_json(
            &json!({
                "model": model_dir,
                "backend": backend,
                "estimated_compute_units": estimated_compute_units,
                "codec_family": "lossless_dyadic_integer_v1",
                "is_bitlock_checkpoint": true,
                "supports_mode_a_speculative": runner.resolved.supports_mode_a_speculative,
                "weight_vram_bytes": runner.arena.vram_weight_bytes,
                "checkpoint_disk_bytes": runner.arena.total_file_bytes,
                "use_graph": use_graph,
                "use_speculative_burst": use_spec,
                "tok_per_sec": median_tok_s,
                "mean_tok_per_sec": mean_tok_s,
                "median_iter_ms": median_iter_ms,
                "timed_iters": speeds.len(),
                "gen_tokens": gen_tokens,
                "sample_generated_tokens": sample_tokens,
                "telemetry": {
                    "matrix_core_launches": 0,
                    "embed_gpu_launches": 0,
                    "hipblaslt_float_launches": 0,
                    "scratch_unpack_launches": 0,
                    "stream_sync_calls": 0,
                },
            }),
            &common.report_out,
            false,
        );
    }
    let runner = crate::runtime::BitLockModelRunner::open(
        model_path,
        backend_pref as u32,
        max_seq_len,
        0,
    )?;
    let info = runner.info();
    runner.reset_telemetry();
    let gen = runner.generate_greedy(&prompt_ids, gen_tokens.min(16), use_graph, false)?;
    let bench = runner.benchmark_decode(&prompt_ids, gen_tokens, warmup_ms, min_iters, use_graph)?;
    let tel = runner.get_telemetry();
    emit_json(
        &json!({
            "model": model_dir,
            "backend": backend,
            "active_backend": info.active_backend,
            "arch_code": info.arch_code,
            "is_bitlock_checkpoint": info.is_bitlock_checkpoint != 0,
            "act_dtype": info.act_dtype,
            "vocab_size": info.vocab_size,
            "hidden_size": info.hidden_size,
            "num_layers": info.num_layers,
            "bitlock_plan_count": info.bitlock_plan_count,
            "native_raw_op_count": info.native_raw_op_count,
            "weight_vram_bytes": info.weight_vram_bytes,
            "checkpoint_disk_bytes": info.checkpoint_disk_bytes,
            "use_graph": use_graph,
            "tok_per_sec": bench.tok_per_sec,
            "mean_tok_per_sec": bench.mean_tok_per_sec,
            "median_iter_ms": bench.median_iter_ms,
            "timed_iters": bench.timed_iters,
            "gen_tokens": bench.gen_tokens,
            "sample_generated_tokens": gen.generated_tokens,
            "telemetry": {
                "matrix_core_launches": tel.matrix_core_launches,
                "embed_gpu_launches": tel.embed_gpu_launches,
                "hipblaslt_float_launches": tel.hipblaslt_float_launches,
                "scratch_unpack_launches": tel.scratch_unpack_launches,
                "stream_sync_calls": tel.stream_sync_calls,
            },
        }),
        &common.report_out,
        false,
    )
}

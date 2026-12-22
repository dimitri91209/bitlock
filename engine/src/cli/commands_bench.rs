// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! CLI handlers for `gpu-verify` and `cpu-bench` subcommands.
//!
//! Dispatches multi-backend HIP/Vulkan verification (`run_gpu_verify_suite`) and multi-threaded
//! Rayon CPU sparse-INT4 / `BF16` / `ExactFunnel` parity and throughput benchmarks.
//!
//! Used by: `crate::cli::run_cli_from_args`.
//! Calls: `crate::cli::args::{CommonFlags, emit_json, load_optional_config, print_usage}`,
//! `crate::common::binary_io::read_proc_self_rss_kib`, `crate::common::disable_flags::disabled_dtypes_names`,
//! `crate::common::prng::lcg64_next`, `crate::verification::run_gpu_verify_suite`, `crate::codec`, and `crate::backends::cpu`.

use crate::backends::cpu::{
    compare_f32_slices_ulp, cpu_octave_2of4_clz_sparse_int4_gemm,
    cpu_octave_2of4_clz_sparse_int4_gemv_f32,
    cpu_fp64_reference_gemm, cpu_native_bf16_gemm_f32, cpu_native_bf16_gemv_f32,
    cpu_full_bf16_gemm_f32, cpu_funnel_gemv_f32, exact_funnel_patch_gemv,
};
use crate::cli::args::{emit_json, load_optional_config, print_usage, CommonFlags};
use crate::codec::{
    pack_activations_i8_colmajor, pack_exact_funnel_matrix_u32, pack_full_bf16_for_gpu_gemm,
    pack_matrix_for_gpu_gemm, pack_native_bf16_pairs,
};
use crate::common::binary_io::read_proc_self_rss_kib;
use crate::common::disable_flags::disabled_dtypes_names;
use crate::common::dtypes::FloatFormat;
use crate::common::prng::lcg64_next;
use crate::verification::run_gpu_verify_suite;
use serde_json::json;
use std::time::Instant;

/// Execute `bitlock gpu-verify` across `"hip"`, `"vulkan"`, or `"both"`.
///
/// Used by: `crate::cli::run_cli_from_args`.
/// Calls: `load_optional_config`, `CommonFlags`, `run_gpu_verify_suite`, `emit_json`.
pub fn run_gpu_verify(rest: &[String]) -> Result<(), String> {
    let mut backend = "both".to_string();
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
    let rep = run_gpu_verify_suite(&backend)?;
    emit_json(&rep, &common.report_out, false)
}

/// Execute `bitlock model-bench` running the shared backend-agnostic full-model engine runner
/// (`Lsi4ModelRunner`) on `--backend vulkan` or `--backend hip` with single-submission Eager
/// and/or reusable Graph replay (`VkCommandBuffer` / `hipGraph_t`).
///
/// Used by: `crate::cli::run_cli_from_args`.
/// Calls: `Lsi4ModelRunner::{open, info, reset_telemetry, get_telemetry, generate_greedy, benchmark_decode}`.
pub fn run_model_bench(rest: &[String]) -> Result<(), String> {
    let mut model_dir = String::new();
    let mut backend = "vulkan".to_string();
    let mut use_graph = false;
    let mut gen_tokens = 32u32;
    let mut min_iters = 8u32;
    let mut warmup_ms = 150u32;
    let mut max_seq_len = 256u32;
    let mut prompt_ids: Vec<u32> = vec![1, 15043, 29892, 920, 526, 366, 29973];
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
                prompt_ids = csv
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.trim().parse::<u32>().map_err(|_| "bad --prompt-ids entry"))
                    .collect::<Result<Vec<u32>, _>>()?;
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
        "vulkan" | "vk" => crate::common::gpu_abi_layout::LSI4_BACKEND_VULKAN,
        "hip" | "rocm" => crate::common::gpu_abi_layout::LSI4_BACKEND_HIP,
        other => return Err(format!("unsupported --backend '{}' (expected vulkan|hip)", other)),
    };
    let model_path = std::path::Path::new(&model_dir);
    if backend_pref == crate::common::gpu_abi_layout::LSI4_BACKEND_VULKAN
        && crate::next_gen_codec::safetensors_io::is_next_gen_quantized_checkpoint(model_path)
    {
        let ctx = crate::next_gen_runtime::vulkan_context::NextGenVulkanContext::new()?;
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
    let runner = crate::runtime::Lsi4ModelRunner::open(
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

/// Execute `bitlock cpu-bench` measuring Rayon CPU sparse-INT4, native `BF16`, full-cascade `BF16`,
/// and `ExactFunnel` GEMM/GEMV parity and throughput against exact `f64` dot-product references.
///
/// Used by: `crate::cli::run_cli_from_args`.
/// Calls: `load_optional_config`, `CommonFlags`, `lcg64_next`, `crate::codec` packers,
/// `crate::backends::cpu` kernels, `read_proc_self_rss_kib`, `disabled_dtypes_names`, `emit_json`.
pub fn run_cpu_bench(rest: &[String]) -> Result<(), String> {
    let mut m = 512usize;
    let mut n = 64usize;
    let mut k = 2048usize;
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
            "--m" => {
                i += 1;
                m = rest
                    .get(i)
                    .ok_or("missing --m")?
                    .parse()
                    .map_err(|_| "bad --m")?;
            }
            "--n" => {
                i += 1;
                n = rest
                    .get(i)
                    .ok_or("missing --n")?
                    .parse()
                    .map_err(|_| "bad --n")?;
            }
            "--k" => {
                i += 1;
                k = rest
                    .get(i)
                    .ok_or("missing --k")?
                    .parse()
                    .map_err(|_| "bad --k")?;
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("unknown flag '{}' for cpu-bench", other)),
        }
        i += 1;
    }
    let mask = common.resolve_disabled_mask()?;
    common.propagate_runtime_env(mask);

    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let w_raw: Vec<u32> = (0..(m * k))
        .map(|_| {
            let r = lcg64_next(&mut rng);
            if (r & 7) == 0 {
                0
            } else {
                let s = ((r >> 4) & 1) as u32;
                let e = 123u32 + (((r >> 8) as u32) & 3);
                let mt = ((r >> 16) as u32) & 0x7F;
                (s << 15) | (e << 7) | mt
            }
        })
        .collect();
    let x_i8: Vec<i8> = (0..(k * n))
        .map(|_| ((lcg64_next(&mut rng) % 255) as i32 - 127) as i8)
        .collect();
    let act_exp = -6;
    let w_gemm = pack_matrix_for_gpu_gemm(FloatFormat::BF16, &w_raw, m, k, act_exp);
    let x_col = pack_activations_i8_colmajor(&x_i8, k, n);

    let t_gemm = Instant::now();
    let c_cpu = cpu_octave_2of4_clz_sparse_int4_gemm(&w_gemm, &x_col, n, act_exp);
    let gemm_ms = t_gemm.elapsed().as_secs_f64() * 1000.0;
    let c_ref = cpu_fp64_reference_gemm(FloatFormat::BF16, &w_raw, &x_i8, m, n, k, act_exp);
    let gemm_parity = compare_f32_slices_ulp(&c_cpu, &c_ref);

    let x_vec: Vec<f32> = (0..k)
        .map(|idx| ((idx as i32 % 31) - 15) as f32 * 0.125)
        .collect();
    let t_gemv = Instant::now();
    let y_cpu = cpu_octave_2of4_clz_sparse_int4_gemv_f32(&w_gemm, &x_vec);
    let gemv_ms = t_gemv.elapsed().as_secs_f64() * 1000.0;
    let mut y_ref = vec![0.0f32; m];
    for row in 0..m {
        let mut s = 0.0f64;
        for kk in 0..k {
            let wf = f32::from_bits(w_raw[row * k + kk] << 16) as f64;
            s += wf * (x_vec[kk] as f64);
        }
        y_ref[row] = s as f32;
    }
    let gemv_parity = compare_f32_slices_ulp(&y_cpu, &y_ref);

    let w_u16: Vec<u16> = w_raw.iter().map(|&v| v as u16).collect();
    let nat_pairs = pack_native_bf16_pairs(&w_u16);
    let full_bf16_bufs = pack_full_bf16_for_gpu_gemm(&w_u16, m, k);
    let exact_funnel_mat = pack_exact_funnel_matrix_u32(FloatFormat::BF16, &w_raw, m, k);

    let t_nat_gemm = Instant::now();
    let _c_nat = cpu_native_bf16_gemm_f32(&nat_pairs, &x_col, m, n, k, act_exp);
    let native_bf16_gemm_ms = t_nat_gemm.elapsed().as_secs_f64() * 1000.0;

    let t_nat_gemv = Instant::now();
    let _y_nat = cpu_native_bf16_gemv_f32(&nat_pairs, &x_vec, m, k);
    let native_bf16_gemv_ms = t_nat_gemv.elapsed().as_secs_f64() * 1000.0;

    let t_full = Instant::now();
    let c_full = cpu_full_bf16_gemm_f32(&full_bf16_bufs, &x_col, n, act_exp);
    let full_bf16_gemm_ms = t_full.elapsed().as_secs_f64() * 1000.0;
    let full_bf16_vs_fp64 = compare_f32_slices_ulp(&c_full, &c_ref);

    let t_fun = Instant::now();
    let y_fun_a = cpu_funnel_gemv_f32(&exact_funnel_mat, &x_vec);
    let (y_fun_patched, plane_b_survivors) =
        exact_funnel_patch_gemv(&exact_funnel_mat, &y_fun_a, &x_vec);
    let funnel_gemv_ms = t_fun.elapsed().as_secs_f64() * 1000.0;

    let argmax_exact = y_ref
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(idx, _)| idx)
        .unwrap_or(0);
    let argmax_funnel = y_fun_patched
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(idx, _)| idx)
        .unwrap_or(0);
    let greedy_div = usize::from(argmax_funnel != argmax_exact);
    let (hwm_kib, rss_kib) = read_proc_self_rss_kib();

    emit_json(
        &json!({
            "m": m,
            "n": n,
            "k": k,
            "disabled_dtypes_mask": mask,
            "disabled_dtypes": disabled_dtypes_names(mask),
            "mem_max": common.mem_max,
            "rayon_threads": rayon::current_num_threads(),
            "peak_rss_kib": hwm_kib,
            "rss_kib": rss_kib,
            "gemm_ms": gemm_ms,
            "gemm_gops_equiv": (2.0 * (m as f64) * (n as f64) * (k as f64)) / (gemm_ms * 1e6),
            "gemm_vs_fp64": gemm_parity,
            "gemv_ms": gemv_ms,
            "gemv_vs_fp64": gemv_parity,
            "native_bf16_gemm_ms": native_bf16_gemm_ms,
            "native_bf16_gemv_ms": native_bf16_gemv_ms,
            "full_bf16_gemm_ms": full_bf16_gemm_ms,
            "full_bf16_vs_fp64": full_bf16_vs_fp64,
            "funnel_gemv_ms": funnel_gemv_ms,
            "funnel_plane_b_survivors": plane_b_survivors,
            "greedy_token_divergence": {
                "divergences": greedy_div,
                "total_tokens": 1,
                "formatted": format!("{}/1", greedy_div),
            },
        }),
        &common.report_out,
        false,
    )
}

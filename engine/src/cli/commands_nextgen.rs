// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! CLI subcommands `bitlock nextgen-{quantize,verify,roundtrip,generate,bench}` for
//! the `lossless_dyadic_integer_v1` offline quantizer, bit-exact verifier, and Vulkan 1.3+ runtime.
//!
//! Used by: `crate::cli::run_cli_from_args`.
//! Calls: `crate::next_gen_codec::{quantize_bf16_checkpoint_dir, quantize_bf16_safetensors_file,
//!        verify_quantized_safetensors, QuantizeConfig, SpeculativeMode}`,
//!        `crate::next_gen_runtime::{vulkan_context::NextGenVulkanContext,
//!        transformer_runner::NextGenTransformerRunner}`.

use crate::next_gen_codec::{
    quantize_bf16_checkpoint_dir, quantize_bf16_safetensors_file, quantize_loaded_safetensors,
    verify_loaded_pair, verify_quantized_dir, verify_quantized_safetensors, ModelArchHints,
    QuantizeConfig, SpeculativeMode,
};
use crate::next_gen_codec::safetensors_io::LoadedSafetensors;
use crate::next_gen_runtime::transformer_runner::NextGenTransformerRunner;
use crate::next_gen_runtime::vulkan_context::NextGenVulkanContext;
use serde_json::json;
use std::path::Path;

/// Execute `bitlock nextgen-quantize --input <dir|file> --output <dir|file> [--mode format10|mode-a|mode-b] [--report-out <json>]`.
pub fn run_nextgen_quantize(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut report_out: Option<String> = None;
    let mut cfg = QuantizeConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => {
                i += 1;
                input = args.get(i).cloned();
            }
            "--output" | "-o" => {
                i += 1;
                output = args.get(i).cloned();
            }
            "--mode" => {
                i += 1;
                match args.get(i).map(String::as_str) {
                    Some("format10")
                    | Some("subtractive")
                    | Some("subtractive-seven-octave")
                    | Some("subtractive_seven_octave") => {
                        cfg.speculative_mode = SpeculativeMode::SubtractiveSevenOctave;
                    }
                    Some("mode-a") | Some("mode_a") | Some("split-draft") => {
                        cfg.speculative_mode = SpeculativeMode::ModeASplitDraft;
                    }
                    Some("mode-b") | Some("mode_b") | Some("direct") => {
                        cfg.speculative_mode = SpeculativeMode::ModeBDirect;
                    }
                    other => {
                        return Err(format!(
                            "Invalid --mode {:?} (expected format10|mode-a|mode-b)",
                            other
                        ));
                    }
                }
            }
            "--no-copermute" => cfg.enable_paired_copermute = false,
            "--no-col-shift" => cfg.enable_column_shift = false,
            "--no-moe-fusion" => cfg.enable_moe_3d_fusion = false,
            "--report-out" => {
                i += 1;
                report_out = args.get(i).cloned();
            }
            other => return Err(format!("Unknown nextgen-quantize flag '{}'", other)),
        }
        i += 1;
    }

    let in_str = input.ok_or_else(|| "nextgen-quantize requires --input <path>".to_string())?;
    let out_str = output.ok_or_else(|| "nextgen-quantize requires --output <path>".to_string())?;
    let in_path = Path::new(&in_str);
    let out_path = Path::new(&out_str);

    let summary = if in_path.is_dir() {
        quantize_bf16_checkpoint_dir(in_path, out_path, cfg)?
    } else {
        quantize_bf16_safetensors_file(in_path, out_path, &cfg)?
    };

    let shrink_ok = summary.quantized_bytes < summary.original_bytes;
    let payload = json!({
        "command": "nextgen-quantize",
        "original_bytes": summary.original_bytes,
        "quantized_bytes": summary.quantized_bytes,
        "strict_shrink_ok": shrink_ok,
        "encoded_count": summary.encoded_count,
        "passthrough_count": summary.passthrough_count,
        "fused_moe_slabs": summary.fused_moe_slabs,
        "conv_lowered_count": summary.conv_lowered_count,
    });
    if let Some(ref rp) = report_out {
        std::fs::write(rp, serde_json::to_string_pretty(&payload).unwrap())
            .map_err(|e| format!("Failed to write report {}: {}", rp, e))?;
    }
    println!("{}", serde_json::to_string_pretty(&payload).unwrap());
    Ok(())
}

/// Execute `bitlock nextgen-verify --input <quant_dir|file> --original <orig_dir|file> [--report-out <json>]`.
pub fn run_nextgen_verify(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut original: Option<String> = None;
    let mut report_out: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => {
                i += 1;
                input = args.get(i).cloned();
            }
            "--original" => {
                i += 1;
                original = args.get(i).cloned();
            }
            "--report-out" => {
                i += 1;
                report_out = args.get(i).cloned();
            }
            other => return Err(format!("Unknown nextgen-verify flag '{}'", other)),
        }
        i += 1;
    }

    let in_str = input.ok_or_else(|| "nextgen-verify requires --input <path>".to_string())?;
    let orig_str =
        original.ok_or_else(|| "nextgen-verify requires --original <path>".to_string())?;
    let in_path = Path::new(&in_str);
    let orig_path = Path::new(&orig_str);

    let rep = if orig_path.is_dir() && in_path.is_dir() {
        verify_quantized_dir(orig_path, in_path)?
    } else {
        verify_quantized_safetensors(orig_path, in_path)?
    };
    let total_orig_bytes = rep.original_bytes;
    let total_quant_bytes = rep.quantized_bytes;
    let total_tensors = rep.total_original_tensors;
    let total_encoded = rep.encoded_tensors;
    let total_passthrough = rep.passthrough_tensors;
    let all_ok = rep.outcome_lossless_match;
    let all_aligned = rep.aligned_256_ok;
    let mismatches = rep.mismatches;
    let strict_shrink_ok = total_quant_bytes < total_orig_bytes;

    let payload = json!({
        "command": "nextgen-verify",
        "outcome_lossless_match": all_ok,
        "bit_exact_match": all_ok,
        "aligned_256_ok": all_aligned,
        "original_bytes": total_orig_bytes,
        "quantized_bytes": total_quant_bytes,
        "strict_shrink_ok": strict_shrink_ok,
        "total_original_tensors": total_tensors,
        "encoded_tensors": total_encoded,
        "passthrough_tensors": total_passthrough,
        "mismatches": mismatches,
    });
    if let Some(ref rp) = report_out {
        std::fs::write(rp, serde_json::to_string_pretty(&payload).unwrap())
            .map_err(|e| format!("Failed to write report {}: {}", rp, e))?;
    }
    println!("{}", serde_json::to_string_pretty(&payload).unwrap());
    if !all_ok || !strict_shrink_ok {
        return Err(format!(
            "nextgen-verify FAILED (match={}, shrink={}, mismatches={})",
            all_ok,
            strict_shrink_ok,
            mismatches.len()
        ));
    }
    Ok(())
}

/// Execute `bitlock nextgen-roundtrip --input <dir|file> [--mode format10|mode-a|mode-b]`
/// (shard-by-shard in-RAM quantize + bit-exact lossless verify with 0 disk/tmp bloat).
pub fn run_nextgen_roundtrip(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut cfg = QuantizeConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => {
                i += 1;
                input = args.get(i).cloned();
            }
            "--mode" => {
                i += 1;
                match args.get(i).map(String::as_str) {
                    Some("format10")
                    | Some("subtractive")
                    | Some("subtractive-seven-octave")
                    | Some("subtractive_seven_octave") => {
                        cfg.speculative_mode = SpeculativeMode::SubtractiveSevenOctave;
                    }
                    Some("mode-a") | Some("mode_a") | Some("split-draft") => {
                        cfg.speculative_mode = SpeculativeMode::ModeASplitDraft;
                    }
                    Some("mode-b") | Some("mode_b") | Some("direct") => {
                        cfg.speculative_mode = SpeculativeMode::ModeBDirect;
                    }
                    other => {
                        return Err(format!(
                            "Invalid --mode {:?} (expected format10|mode-a|mode-b)",
                            other
                        ));
                    }
                }
            }
            other => return Err(format!("Unknown nextgen-roundtrip flag '{}'", other)),
        }
        i += 1;
    }

    let in_str = input.ok_or_else(|| "nextgen-roundtrip requires --input <path>".to_string())?;
    let in_path = Path::new(&in_str);
    let mut shards = Vec::new();
    if in_path.is_dir() {
        let cfg_json = in_path.join("config.json");
        if cfg_json.exists() {
            cfg.arch_hints = ModelArchHints::from_config_json(&cfg_json);
        }
        for entry in std::fs::read_dir(in_path)
            .map_err(|e| format!("Failed to read {}: {}", in_path.display(), e))?
        {
            let entry = entry.map_err(|e| format!("Dir entry error: {}", e))?;
            let fname = entry.file_name().to_string_lossy().to_string();
            if fname.ends_with(".safetensors") {
                shards.push(in_path.join(fname));
            }
        }
        shards.sort();
    } else {
        shards.push(in_path.to_path_buf());
    }

    let mut orig_bytes = 0usize;
    let mut quant_bytes = 0usize;
    let mut encoded = 0usize;
    let mut passthrough = 0usize;
    let mut fused_moe = 0usize;
    let mut conv_lowered = 0usize;
    let mut total_tensors = 0usize;
    let mut all_ok = true;
    let mut all_aligned = true;
    let mut mismatches = Vec::new();

    for shard in &shards {
        let orig = LoadedSafetensors::open(shard)?;
        let (q_bytes, summary) = quantize_loaded_safetensors(&orig, &cfg)?;
        let quant = LoadedSafetensors::from_bytes(q_bytes)?;
        let rep = verify_loaded_pair(&orig, &quant)?;
        orig_bytes += rep.original_bytes;
        quant_bytes += rep.quantized_bytes;
        encoded += rep.encoded_tensors;
        passthrough += rep.passthrough_tensors;
        fused_moe += summary.fused_moe_slabs;
        conv_lowered += summary.conv_lowered_count;
        total_tensors += rep.total_original_tensors;
        all_ok &= rep.outcome_lossless_match;
        all_aligned &= rep.aligned_256_ok;
        mismatches.extend(rep.mismatches);
    }

    let payload = json!({
        "command": "nextgen-roundtrip",
        "shards": shards.len(),
        "outcome_lossless_match": all_ok,
        "aligned_256_ok": all_aligned,
        "original_bytes": orig_bytes,
        "quantized_bytes": quant_bytes,
        "strict_shrink_ok": quant_bytes < orig_bytes,
        "total_original_tensors": total_tensors,
        "encoded_tensors": encoded,
        "passthrough_tensors": passthrough,
        "fused_moe_slabs": fused_moe,
        "conv_lowered_count": conv_lowered,
        "mismatches": mismatches,
    });
    println!("{}", serde_json::to_string_pretty(&payload).unwrap());
    if !all_ok || quant_bytes >= orig_bytes {
        return Err(format!(
            "nextgen-roundtrip FAILED (match={}, shrink={})",
            all_ok,
            quant_bytes < orig_bytes
        ));
    }
    Ok(())
}

/// Parse a comma-separated list of integer token IDs (e.g. `"1,450,338"`).
fn parse_prompt_ids_csv(csv: &str) -> Result<Vec<u32>, String> {
    let mut out = Vec::new();
    for tok in csv.split(',') {
        let trimmed = tok.trim();
        if trimmed.is_empty() {
            continue;
        }
        let id = trimmed
            .parse::<u32>()
            .map_err(|e| format!("Invalid token ID {:?}: {}", trimmed, e))?;
        out.push(id);
    }
    if out.is_empty() {
        return Err("Prompt token ID list cannot be empty".to_string());
    }
    Ok(out)
}

/// Count exact token mismatches between two generated token sequences (pure integer).
fn count_token_flips(reference: &[u32], candidate: &[u32]) -> (usize, i64) {
    let common = reference.len().min(candidate.len());
    let mut flips = 0usize;
    let mut first_diff: i64 = -1;
    for i in 0..common {
        if reference[i] != candidate[i] {
            if first_diff < 0 {
                first_diff = i as i64;
            }
            flips += 1;
        }
    }
    if reference.len() != candidate.len() {
        flips += reference.len().abs_diff(candidate.len());
        if first_diff < 0 {
            first_diff = common as i64;
        }
    }
    (flips, first_diff)
}

/// Execute `bitlock nextgen-generate --model <dir> [--prompt-ids 1,2,3] [--tokens 64]
/// [--max-seq-len 512] [--max-batch-n 64] [--mode eager|direct|spec]
/// [--compare-native <orig_dir>] [--report-out <json>]`.
pub fn run_nextgen_generate(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<String> = None;
    let mut compare_native: Option<String> = None;
    let mut report_out: Option<String> = None;
    let mut prompt_ids: Vec<u32> = vec![1, 450, 338, 263, 1243];
    let mut max_new_tokens: u32 = 64;
    let mut max_seq_len: u32 = 512;
    let mut max_batch_n: u32 = 64;
    let mut mode = String::from("auto");

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" | "--input" | "-i" => {
                i += 1;
                model_dir = args.get(i).cloned();
            }
            "--prompt-ids" => {
                i += 1;
                let csv = args
                    .get(i)
                    .ok_or_else(|| "--prompt-ids requires a comma-separated list".to_string())?;
                prompt_ids = parse_prompt_ids_csv(csv)?;
            }
            "--tokens" | "--max-new-tokens" => {
                i += 1;
                max_new_tokens = args
                    .get(i)
                    .ok_or_else(|| "--tokens requires a u32".to_string())?
                    .parse::<u32>()
                    .map_err(|e| format!("Invalid --tokens: {e}"))?;
            }
            "--max-seq-len" => {
                i += 1;
                max_seq_len = args
                    .get(i)
                    .ok_or_else(|| "--max-seq-len requires a u32".to_string())?
                    .parse::<u32>()
                    .map_err(|e| format!("Invalid --max-seq-len: {e}"))?;
            }
            "--max-batch-n" => {
                i += 1;
                max_batch_n = args
                    .get(i)
                    .ok_or_else(|| "--max-batch-n requires a u32".to_string())?
                    .parse::<u32>()
                    .map_err(|e| format!("Invalid --max-batch-n: {e}"))?;
            }
            "--mode" => {
                i += 1;
                mode = args
                    .get(i)
                    .ok_or_else(|| "--mode requires auto|eager|direct|spec".to_string())?
                    .clone();
            }
            "--compare-native" => {
                i += 1;
                compare_native = args.get(i).cloned();
            }
            "--report-out" => {
                i += 1;
                report_out = args.get(i).cloned();
            }
            other => return Err(format!("Unknown nextgen-generate flag '{other}'")),
        }
        i += 1;
    }

    let model_str =
        model_dir.ok_or_else(|| "nextgen-generate requires --model <dir>".to_string())?;
    let ctx = NextGenVulkanContext::new()?;
    let mut runner = NextGenTransformerRunner::load(
        ctx,
        Path::new(&model_str),
        max_seq_len,
        max_batch_n.max(prompt_ids.len() as u32),
    )?;
    let supports_spec = runner.resolved.supports_mode_a_speculative;
    let total_file_bytes = runner.arena.total_file_bytes;
    let vram_weight_bytes = runner.arena.vram_weight_bytes;
    let is_quant = runner.arena.is_nextgen_quantized;

    let (tokens, tok_s, used_mode) = match mode.as_str() {
        "eager" => {
            let (t, s) = runner.generate_greedy_eager(&prompt_ids, max_new_tokens)?;
            (t, s, "eager")
        }
        "direct" => {
            let (t, s) = runner.generate_greedy_graphed(&prompt_ids, max_new_tokens, false)?;
            (t, s, "direct")
        }
        "spec" => {
            let (t, s) = runner.generate_greedy_graphed(&prompt_ids, max_new_tokens, true)?;
            (t, s, "spec")
        }
        "auto" => {
            let (t, s) =
                runner.generate_greedy_graphed(&prompt_ids, max_new_tokens, supports_spec)?;
            (t, s, if supports_spec { "spec" } else { "direct" })
        }
        other => {
            return Err(format!(
                "Invalid --mode {other:?} (expected auto|eager|direct|spec)"
            ));
        }
    };
    drop(runner);

    let mut compare_json = serde_json::Value::Null;
    let mut compare_failed: Option<String> = None;
    if let Some(ref nat_dir) = compare_native {
        let nat_ctx = NextGenVulkanContext::new()?;
        let mut nat_runner = NextGenTransformerRunner::load(
            nat_ctx,
            Path::new(nat_dir),
            max_seq_len,
            max_batch_n.max(prompt_ids.len() as u32),
        )?;
        let nat_file_bytes = nat_runner.arena.total_file_bytes;
        let nat_vram_bytes = nat_runner.arena.vram_weight_bytes;
        let (nat_tokens, nat_tok_s) =
            nat_runner.generate_greedy_graphed(&prompt_ids, max_new_tokens, false)?;
        let (flips, first_diff) = count_token_flips(&nat_tokens, &tokens);
        let strict_shrink_ok = total_file_bytes < nat_file_bytes;
        let speedup = if nat_tok_s > 0.0 {
            tok_s / nat_tok_s
        } else {
            0.0
        };
        compare_json = json!({
            "native_file_bytes": nat_file_bytes,
            "native_vram_bytes": nat_vram_bytes,
            "strict_shrink_ok": strict_shrink_ok,
            "native_decode_tok_s": nat_tok_s,
            "speedup_vs_native": speedup,
            "flips_vs_native_vk": flips,
            "first_diff": first_diff,
        });
        if flips != 0 {
            compare_failed = Some(format!(
                "nextgen-generate FAILED: flips_vs_native_vk={} (first_diff={})",
                flips, first_diff
            ));
        } else if is_quant && !strict_shrink_ok {
            compare_failed = Some(format!(
                "nextgen-generate FAILED: strict byte shrink violated (quant={} >= native={})",
                total_file_bytes, nat_file_bytes
            ));
        } else if is_quant && nat_tok_s > 0.0 && tok_s <= nat_tok_s {
            compare_failed = Some(format!(
                "nextgen-generate FAILED: speed regression (quant={:.2} <= native={:.2} tok/s)",
                tok_s, nat_tok_s
            ));
        }
    }

    let payload = json!({
        "command": "nextgen-generate",
        "model": model_str,
        "mode": used_mode,
        "is_nextgen_quantized": is_quant,
        "supports_mode_a_speculative": supports_spec,
        "total_file_bytes": total_file_bytes,
        "vram_weight_bytes": vram_weight_bytes,
        "prompt_len": prompt_ids.len(),
        "generated_count": tokens.len(),
        "decode_tok_s": tok_s,
        "generated_tokens": tokens,
        "compare_native": compare_json,
    });
    if let Some(ref rp) = report_out {
        std::fs::write(rp, serde_json::to_string_pretty(&payload).unwrap())
            .map_err(|e| format!("Failed to write report {}: {}", rp, e))?;
    }
    println!("{}", serde_json::to_string_pretty(&payload).unwrap());
    if let Some(err) = compare_failed {
        return Err(err);
    }
    Ok(())
}

/// Execute `bitlock nextgen-bench --model <dir> [--native <orig_dir>] [--prompt-ids 1,2,3]
/// [--tokens 64] [--warmup 4] [--iters 3] [--max-seq-len 512] [--max-batch-n 64]
/// [--report-out <json>]`.
pub fn run_nextgen_bench(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<String> = None;
    let mut native_dir: Option<String> = None;
    let mut report_out: Option<String> = None;
    let mut prompt_ids: Vec<u32> = vec![1, 450, 338, 263, 1243];
    let mut max_new_tokens: u32 = 64;
    let mut warmup_tokens: u32 = 4;
    let mut iters: u32 = 3;
    let mut max_seq_len: u32 = 512;
    let mut max_batch_n: u32 = 64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" | "--input" | "-i" => {
                i += 1;
                model_dir = args.get(i).cloned();
            }
            "--native" | "--original" => {
                i += 1;
                native_dir = args.get(i).cloned();
            }
            "--prompt-ids" => {
                i += 1;
                let csv = args
                    .get(i)
                    .ok_or_else(|| "--prompt-ids requires a comma-separated list".to_string())?;
                prompt_ids = parse_prompt_ids_csv(csv)?;
            }
            "--tokens" | "--max-new-tokens" => {
                i += 1;
                max_new_tokens = args
                    .get(i)
                    .ok_or_else(|| "--tokens requires a u32".to_string())?
                    .parse::<u32>()
                    .map_err(|e| format!("Invalid --tokens: {e}"))?;
            }
            "--warmup" => {
                i += 1;
                warmup_tokens = args
                    .get(i)
                    .ok_or_else(|| "--warmup requires a u32".to_string())?
                    .parse::<u32>()
                    .map_err(|e| format!("Invalid --warmup: {e}"))?;
            }
            "--iters" => {
                i += 1;
                iters = args
                    .get(i)
                    .ok_or_else(|| "--iters requires a u32".to_string())?
                    .parse::<u32>()
                    .map_err(|e| format!("Invalid --iters: {e}"))?
                    .max(1);
            }
            "--max-seq-len" => {
                i += 1;
                max_seq_len = args
                    .get(i)
                    .ok_or_else(|| "--max-seq-len requires a u32".to_string())?
                    .parse::<u32>()
                    .map_err(|e| format!("Invalid --max-seq-len: {e}"))?;
            }
            "--max-batch-n" => {
                i += 1;
                max_batch_n = args
                    .get(i)
                    .ok_or_else(|| "--max-batch-n requires a u32".to_string())?
                    .parse::<u32>()
                    .map_err(|e| format!("Invalid --max-batch-n: {e}"))?;
            }
            "--report-out" => {
                i += 1;
                report_out = args.get(i).cloned();
            }
            other => return Err(format!("Unknown nextgen-bench flag '{other}'")),
        }
        i += 1;
    }

    let model_str = model_dir.ok_or_else(|| "nextgen-bench requires --model <dir>".to_string())?;
    let ctx = NextGenVulkanContext::new()?;
    let mut runner = NextGenTransformerRunner::load(
        ctx,
        Path::new(&model_str),
        max_seq_len,
        max_batch_n.max(prompt_ids.len() as u32),
    )?;
    let supports_spec = runner.resolved.supports_mode_a_speculative;
    let total_file_bytes = runner.arena.total_file_bytes;
    let vram_weight_bytes = runner.arena.vram_weight_bytes;
    let is_quant = runner.arena.is_nextgen_quantized;

    if warmup_tokens > 0 {
        let _ = runner.generate_greedy_graphed(&prompt_ids, warmup_tokens, false)?;
    }
    let mut direct_speeds = Vec::with_capacity(iters as usize);
    let mut direct_tokens = Vec::new();
    for _ in 0..iters {
        let (toks, tok_s) = runner.generate_greedy_graphed(&prompt_ids, max_new_tokens, false)?;
        direct_speeds.push(tok_s);
        direct_tokens = toks;
    }
    let avg_direct_tok_s = direct_speeds.iter().sum::<f64>() / (direct_speeds.len() as f64);

    let mut avg_spec_tok_s: Option<f64> = None;
    let mut spec_vs_direct_flips: Option<usize> = None;
    if supports_spec {
        if warmup_tokens > 0 {
            let _ = runner.generate_greedy_graphed(&prompt_ids, warmup_tokens, true)?;
        }
        let mut spec_speeds = Vec::with_capacity(iters as usize);
        let mut spec_tokens = Vec::new();
        for _ in 0..iters {
            let (toks, tok_s) =
                runner.generate_greedy_graphed(&prompt_ids, max_new_tokens, true)?;
            spec_speeds.push(tok_s);
            spec_tokens = toks;
        }
        avg_spec_tok_s = Some(spec_speeds.iter().sum::<f64>() / (spec_speeds.len() as f64));
        let (flips, _) = count_token_flips(&direct_tokens, &spec_tokens);
        spec_vs_direct_flips = Some(flips);
    }
    drop(runner);

    let mut native_json = serde_json::Value::Null;
    if let Some(ref nat_dir) = native_dir {
        let nat_ctx = NextGenVulkanContext::new()?;
        let mut nat_runner = NextGenTransformerRunner::load(
            nat_ctx,
            Path::new(nat_dir),
            max_seq_len,
            max_batch_n.max(prompt_ids.len() as u32),
        )?;
        let nat_file_bytes = nat_runner.arena.total_file_bytes;
        let nat_vram_bytes = nat_runner.arena.vram_weight_bytes;
        if warmup_tokens > 0 {
            let _ = nat_runner.generate_greedy_graphed(&prompt_ids, warmup_tokens, false)?;
        }
        let mut nat_speeds = Vec::with_capacity(iters as usize);
        let mut nat_tokens = Vec::new();
        for _ in 0..iters {
            let (toks, tok_s) =
                nat_runner.generate_greedy_graphed(&prompt_ids, max_new_tokens, false)?;
            nat_speeds.push(tok_s);
            nat_tokens = toks;
        }
        let avg_nat_tok_s = nat_speeds.iter().sum::<f64>() / (nat_speeds.len() as f64);
        let (flips, first_diff) = count_token_flips(&nat_tokens, &direct_tokens);
        native_json = json!({
            "native_file_bytes": nat_file_bytes,
            "native_vram_bytes": nat_vram_bytes,
            "strict_shrink_ok": total_file_bytes < nat_file_bytes,
            "avg_native_tok_s": avg_nat_tok_s,
            "direct_speedup_vs_native": if avg_nat_tok_s > 0.0 { avg_direct_tok_s / avg_nat_tok_s } else { 0.0 },
            "spec_speedup_vs_native": avg_spec_tok_s.map(|s| if avg_nat_tok_s > 0.0 { s / avg_nat_tok_s } else { 0.0 }),
            "flips_vs_native_vk": flips,
            "first_diff": first_diff,
        });
    }

    let payload = json!({
        "command": "nextgen-bench",
        "model": model_str,
        "is_nextgen_quantized": is_quant,
        "supports_mode_a_speculative": supports_spec,
        "total_file_bytes": total_file_bytes,
        "vram_weight_bytes": vram_weight_bytes,
        "tokens": max_new_tokens,
        "iters": iters,
        "avg_direct_tok_s": avg_direct_tok_s,
        "avg_spec_tok_s": avg_spec_tok_s,
        "spec_vs_direct_flips": spec_vs_direct_flips,
        "native": native_json,
    });
    if let Some(ref rp) = report_out {
        std::fs::write(rp, serde_json::to_string_pretty(&payload).unwrap())
            .map_err(|e| format!("Failed to write report {}: {}", rp, e))?;
    }
    println!("{}", serde_json::to_string_pretty(&payload).unwrap());
    Ok(())
}

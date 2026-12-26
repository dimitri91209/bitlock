// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! GPU & config-resolution tests for universal all-common-MoE families and routing variants
//! (`engine/src/next_gen_runtime/moe_families_tests.rs`):
//! - `moe_topk_router_and_argmax` (`elementwise_and_router.comp` mode 3, `op_kind = 0`):
//!   - Softmax + `norm_topk_prob` (`OLMoE`, `Mixtral`, `Qwen2/3/3.8`) at `E = 64` (LDS) & `E = 1280` (streaming).
//!   - `DeepSeek-V2` (`softmax`, `n_group=8`, `topk_group=3`, greedy top-1 group score, `routed_scaling_factor=16.0`).
//!   - `DeepSeek-V3` (`sigmoid`, `e_score_correction_bias`, `n_group=8`, `topk_group=4`, sum-top2, `norm_topk_prob=true`, `routed_scaling_factor=2.5`).
//!   - `Llama-4` (`sigmoid_after_topk`, raw-logit selection followed by sigmoid).
//!   - All `-inf` edge case (`best_i < dim` clamp, zero `0xFFFFFFFF` leak).
//! - `elem_swiglu_mul` `flags = 4` (`mul_sigmoid_only` for `shared_expert_gate`).
//! - `NextGenModelConfig::from_model_dir` schema checks for `Mixtral`, `Qwen3.8`, `DeepSeek-V3`, `Llama-4`.
//! - `NextGenTransformerRunner` synthetic end-to-end load & `generate_greedy_eager_with_logits` across
//!   `Mixtral` (`BF16` & `FP16` split-2D `w1/w2/w3`), `DeepSeek-V3` (`sigmoid` + `e_score_correction_bias`
//!   + `n_group`/`topk_group` + `routed_scaling_factor` + plural `shared_experts`), and `Llama-4`
//!   (`feed_forward.*` fused `gate_up_proj` + `shared_expert` + `shared_expert_gate` + `sigmoid_after_topk`).

use crate::next_gen_runtime::abi::NextGenDtype;
use crate::next_gen_runtime::backbone_ops::{
    backbone_dtype_code, record_moe_topk_router_f32_ext, record_mul_sigmoid_gate_typed,
    MoeRouterExtParams, MoeRouterScoringMode,
};
use crate::next_gen_runtime::transformer_runner::{NextGenModelConfig, NextGenTransformerRunner};
use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

fn gen_f32_vals(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    let mut st = seed;
    (0..count)
        .map(|_| {
            let r = (xorshift64(&mut st) >> 40) as i32;
            let centered = (r - (1 << 23)) as f32 / (1 << 23) as f32;
            centered * scale
        })
        .collect()
}

fn sigmoid_ref(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Deterministic CPU reference for `moe_topk_router_and_argmax` (`op_kind = 0`).
#[allow(clippy::too_many_arguments)]
fn router_reference_row(
    logits: &[f32],
    bias: Option<&[f32]>,
    top_k: usize,
    params: MoeRouterExtParams,
) -> (Vec<u32>, Vec<f32>) {
    let dim = logits.len();
    let eff_k = top_k.min(dim);
    let mut scores = vec![0.0f32; dim];
    match params.scoring_mode {
        MoeRouterScoringMode::Softmax => {
            let max_l = logits
                .iter()
                .copied()
                .fold(-3.402_823_466e38f32, f32::max);
            let exps: Vec<f32> = logits.iter().map(|&v| (v - max_l).exp()).collect();
            let sum: f64 = exps.iter().map(|&v| v as f64).sum();
            let inv = if sum > 0.0 { 1.0 / (sum as f32) } else { 0.0 };
            for i in 0..dim {
                scores[i] = exps[i] * inv;
            }
        }
        MoeRouterScoringMode::Sigmoid => {
            for i in 0..dim {
                scores[i] = sigmoid_ref(logits[i]);
            }
        }
        MoeRouterScoringMode::SigmoidAfterTopK => {
            scores.copy_from_slice(logits);
        }
    }

    let choice: Vec<f32> = (0..dim)
        .map(|i| scores[i] + bias.map_or(0.0, |b| b[i]))
        .collect();

    let mut allowed_groups = vec![true; params.n_group.max(1) as usize];
    let use_groups =
        params.n_group > 1 && params.topk_group > 0 && params.topk_group < params.n_group;
    let epg = if use_groups {
        dim.div_ceil(params.n_group as usize)
    } else {
        dim
    };
    if use_groups {
        let ng = params.n_group as usize;
        allowed_groups.fill(false);
        let mut gscores = vec![(-3.402_823_466e38f32, 0usize); ng];
        for g in 0..ng {
            let s = g * epg;
            let e = (s + epg).min(dim);
            if s >= e {
                continue;
            }
            let mut m1 = -3.402_823_466e38f32;
            let mut i1 = usize::MAX;
            for idx in s..e {
                if choice[idx] > m1 || (choice[idx] == m1 && idx < i1) {
                    m1 = choice[idx];
                    i1 = idx;
                }
            }
            let gs = if params.group_sum_top2 && (e - s) > 1 {
                let mut m2 = -3.402_823_466e38f32;
                for idx in s..e {
                    if idx != i1 && choice[idx] > m2 {
                        m2 = choice[idx];
                    }
                }
                if m2 > -3.402_823_466e38f32 {
                    m1 + m2
                } else {
                    m1
                }
            } else {
                m1
            };
            gscores[g] = (gs, g);
        }
        gscores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, g) in gscores.iter().take(params.topk_group as usize) {
            allowed_groups[g] = true;
        }
    }

    let mut used = vec![false; dim];
    let mut out_ids = Vec::with_capacity(eff_k);
    let mut out_w = Vec::with_capacity(eff_k);
    for _ in 0..eff_k {
        let mut bv = -3.402_823_466e38f32;
        let mut bi = usize::MAX;
        for i in 0..dim {
            if used[i] {
                continue;
            }
            if use_groups && !allowed_groups[i / epg] {
                continue;
            }
            if choice[i] > bv || (choice[i] == bv && i < bi) {
                bv = choice[i];
                bi = i;
            }
        }
        if bi < dim {
            used[bi] = true;
            out_ids.push(bi as u32);
            let w = if params.scoring_mode == MoeRouterScoringMode::SigmoidAfterTopK {
                sigmoid_ref(scores[bi])
            } else {
                scores[bi]
            };
            out_w.push(w);
        } else {
            out_ids.push(0);
            out_w.push(0.0);
        }
    }

    if params.norm_topk_prob {
        let sum: f64 = out_w.iter().map(|&v| v as f64).sum();
        if sum > 0.0 {
            let inv = 1.0 / (sum as f32);
            for w in &mut out_w {
                *w *= inv;
            }
        }
    }
    let scale = f32::from_bits(params.routed_scaling_factor_bits);
    if scale != 0.0 && scale != 1.0 {
        for w in &mut out_w {
            *w *= scale;
        }
    }
    (out_ids, out_w)
}

#[allow(clippy::too_many_arguments)]
fn run_router_case(
    ctx: &Arc<NextGenVulkanContext>,
    label: &str,
    logits: &[f32],
    bias: Option<&[f32]>,
    n_tokens: u32,
    num_experts: u32,
    top_k: u32,
    params: MoeRouterExtParams,
) {
    let logits_buf = ctx
        .alloc_and_upload_device(bytemuck::cast_slice(logits))
        .expect("upload logits");
    let bias_buf = bias.map(|b| {
        ctx.alloc_and_upload_device(bytemuck::cast_slice(b))
            .expect("upload bias")
    });
    let out_bytes = ((n_tokens * top_k) as usize * 4).max(256);
    let ids_buf = ctx.allocator.alloc_device_buffer(out_bytes).expect("ids buf");
    let vals_buf = ctx
        .allocator
        .alloc_device_buffer(out_bytes)
        .expect("vals buf");

    let mut rec = ctx.begin_recording(true).expect("begin rec");
    record_moe_topk_router_f32_ext(
        ctx,
        &mut rec,
        BufferBinding::whole(&logits_buf),
        BufferBinding::whole(&ids_buf),
        BufferBinding::whole(&vals_buf),
        bias_buf.as_ref().map(BufferBinding::whole),
        n_tokens,
        num_experts,
        top_k,
        params,
    )
    .expect("record router");
    let cmd = rec.finish().expect("finish rec");
    ctx.submit_and_wait(&cmd).expect("submit router");

    let ids_raw = ctx
        .download_from_device(&ids_buf, 0, (n_tokens * top_k) as usize * 4)
        .expect("dl ids");
    let vals_raw = ctx
        .download_from_device(&vals_buf, 0, (n_tokens * top_k) as usize * 4)
        .expect("dl vals");
    let got_ids: &[u32] = bytemuck::cast_slice(&ids_raw);
    let got_vals: &[f32] = bytemuck::cast_slice(&vals_raw);

    let e = num_experts as usize;
    let k = top_k as usize;
    for t in 0..(n_tokens as usize) {
        let (exp_ids, exp_vals) =
            router_reference_row(&logits[t * e..(t + 1) * e], bias, k, params);
        assert_eq!(
            &got_ids[t * k..(t + 1) * k],
            exp_ids.as_slice(),
            "{label} tok={t}: expert IDs mismatch"
        );
        for j in 0..k {
            let g = got_vals[t * k + j];
            let ex = exp_vals[j];
            let tol = 1e-5f32 * ex.abs().max(1.0);
            assert!(
                (g - ex).abs() <= tol,
                "{label} tok={t} k={j}: weight got={g} exp={ex} diff={}",
                (g - ex).abs()
            );
        }
    }
}

#[test]
fn test_universal_moe_router_all_families_and_above_1024_gpu() {
    let ctx = NextGenVulkanContext::new().expect("vulkan ctx");

    // 1. Standard softmax + norm_topk_prob (`OLMoE` / `Mixtral` / `Qwen2/3/3.8`) at E=64 (LDS).
    let l64 = gen_f32_vals(0x1111_2222_3333_4444, 3 * 64, 4.0);
    run_router_case(
        &ctx,
        "softmax_e64_lds",
        &l64,
        None,
        3,
        64,
        8,
        MoeRouterExtParams {
            norm_topk_prob: true,
            ..Default::default()
        },
    );

    // 2. Unbounded streaming fallback at E=1280 (> 1024 LDS threshold!).
    let l1280 = gen_f32_vals(0x5555_6666_7777_8888, 2 * 1280, 3.0);
    run_router_case(
        &ctx,
        "softmax_e1280_streaming",
        &l1280,
        None,
        2,
        1280,
        10,
        MoeRouterExtParams {
            norm_topk_prob: true,
            ..Default::default()
        },
    );

    // 3. DeepSeek-V2: softmax + group_limited_greedy (n_group=8, topk_group=3) + routed_scaling_factor=16.0.
    let l_ds2 = gen_f32_vals(0xAAAA_BBBB_CCCC_DDDD, 2 * 160, 2.5);
    run_router_case(
        &ctx,
        "deepseek_v2_grouped_softmax",
        &l_ds2,
        None,
        2,
        160,
        6,
        MoeRouterExtParams {
            scoring_mode: MoeRouterScoringMode::Softmax,
            norm_topk_prob: true,
            routed_scaling_factor_bits: 16.0f32.to_bits(),
            n_group: 8,
            topk_group: 3,
            group_sum_top2: false,
            bias_offset_elems: 0,
        },
    );

    // 4. DeepSeek-V3: sigmoid + e_score_correction_bias + noaux_tc (n_group=8, topk_group=4, sum-top2) + norm + scale=2.5.
    let l_ds3 = gen_f32_vals(0x9999_8888_7777_6666, 2 * 256, 3.0);
    let b_ds3 = gen_f32_vals(0x1234_5678_9ABC_DEF0, 256, 1.5);
    run_router_case(
        &ctx,
        "deepseek_v3_sigmoid_bias_noaux_tc",
        &l_ds3,
        Some(&b_ds3),
        2,
        256,
        8,
        MoeRouterExtParams {
            scoring_mode: MoeRouterScoringMode::Sigmoid,
            norm_topk_prob: true,
            routed_scaling_factor_bits: 2.5f32.to_bits(),
            n_group: 8,
            topk_group: 4,
            group_sum_top2: true,
            bias_offset_elems: 0,
        },
    );

    // 5. Llama-4: top-k on raw logits, then sigmoid applied to selected scores.
    let l_l4 = gen_f32_vals(0xCAFE_BABE_DEAD_BEEF, 3 * 16, 4.0);
    run_router_case(
        &ctx,
        "llama4_sigmoid_after_topk",
        &l_l4,
        None,
        3,
        16,
        2,
        MoeRouterExtParams {
            scoring_mode: MoeRouterScoringMode::SigmoidAfterTopK,
            norm_topk_prob: false,
            ..Default::default()
        },
    );

    // 6. All -inf edge case (#1161 review item 2): zero 0xFFFFFFFF leak, out_ids < dim, weights == 0.0.
    let neg_inf_logits = vec![f32::NEG_INFINITY; 32];
    run_router_case(
        &ctx,
        "all_neg_inf_clamp",
        &neg_inf_logits,
        None,
        1,
        32,
        4,
        MoeRouterExtParams {
            norm_topk_prob: true,
            ..Default::default()
        },
    );
}

#[test]
fn test_shared_expert_gate_mul_sigmoid_gpu() {
    let ctx = NextGenVulkanContext::new().expect("vulkan ctx");
    let n = 3u32;
    let d = 16u32;
    let x_f32 = gen_f32_vals(0x4242_4242_1313_1313, (n * d) as usize, 2.0);
    let g_f32 = gen_f32_vals(0x7171_7171_8181_8181, n as usize, 3.0);

    let x_buf = ctx
        .alloc_and_upload_device(bytemuck::cast_slice(&x_f32))
        .expect("x buf");
    let g_buf = ctx
        .alloc_and_upload_device(bytemuck::cast_slice(&g_f32))
        .expect("g buf");
    let out_buf = ctx
        .allocator
        .alloc_device_buffer((n * d) as usize * 4)
        .expect("out buf");

    let mut rec = ctx.begin_recording(true).expect("rec");
    record_mul_sigmoid_gate_typed(
        &ctx,
        &mut rec,
        BufferBinding::whole(&x_buf),
        BufferBinding::whole(&g_buf),
        BufferBinding::whole(&out_buf),
        n,
        d,
        backbone_dtype_code(NextGenDtype::Fp32),
        backbone_dtype_code(NextGenDtype::Fp32),
    )
    .expect("mul sigmoid");
    let cmd = rec.finish().expect("finish");
    ctx.submit_and_wait(&cmd).expect("submit");

    let out_raw = ctx
        .download_from_device(&out_buf, 0, (n * d) as usize * 4)
        .expect("dl");
    let got: &[f32] = bytemuck::cast_slice(&out_raw);
    for r in 0..(n as usize) {
        let sg = sigmoid_ref(g_f32[r]);
        for c in 0..(d as usize) {
            let idx = r * (d as usize) + c;
            let exp = x_f32[idx] * sg;
            assert!(
                (got[idx] - exp).abs() <= 1e-5 * exp.abs().max(1.0),
                "shared_expert_gate mismatch r={r} c={c}: got={} exp={exp}",
                got[idx]
            );
        }
    }
}

fn write_safetensors_file(path: &Path, tensors: &[(&str, &str, &[usize], Vec<u8>)]) {
    let mut header = BTreeMap::new();
    let mut data = Vec::new();
    for &(name, dtype, shape, ref raw) in tensors {
        let start = data.len();
        data.extend_from_slice(raw);
        let end = data.len();
        header.insert(
            name.to_string(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&header).unwrap();
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + data.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&data);
    std::fs::write(path, file_bytes).unwrap();
}

fn gen_bf16_bytes(seed: u64, count: usize, exp_lo: u16, exp_span: u16) -> Vec<u8> {
    let mut st = seed;
    let mut out = Vec::with_capacity(count * 2);
    for _ in 0..count {
        let v = xorshift64(&mut st);
        let sign = ((v >> 63) & 1) as u16;
        let exp = exp_lo + ((v >> 8) % exp_span as u64) as u16;
        let mant = ((v >> 16) & 0x7F) as u16;
        let bits = (sign << 15) | (exp << 7) | mant;
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

fn gen_f16_bytes(seed: u64, count: usize, exp_lo: u16, exp_span: u16) -> Vec<u8> {
    let mut st = seed;
    let mut out = Vec::with_capacity(count * 2);
    for _ in 0..count {
        let v = xorshift64(&mut st);
        let sign = ((v >> 63) & 1) as u16;
        let exp = exp_lo + ((v >> 8) % exp_span as u64) as u16;
        let mant = ((v >> 16) & 0x3FF) as u16;
        let bits = (sign << 15) | (exp << 10) | mant;
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

#[test]
fn test_moe_config_parsing_all_families() {
    let base = Path::new("/dev/shm/bitlock_ephemeral_wave4_3_cfg_test");
    let _ = std::fs::remove_dir_all(base);
    std::fs::create_dir_all(base).unwrap();

    // Qwen3.8 schema (no intermediate_size; moe_intermediate_size + shared_expert_intermediate_size + mrope_section).
    std::fs::write(
        base.join("config.json"),
        serde_json::json!({
            "model_type": "qwen4_exp",
            "text_config": {
                "model_type": "qwen4_exp_text",
                "hidden_size": 2560,
                "moe_intermediate_size": 640,
                "shared_expert_intermediate_size": 640,
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "norm_topk_prob": true,
                "num_hidden_layers": 48,
                "num_attention_heads": 24,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "vocab_size": 248320,
                "rope_parameters": {
                    "mrope_interleaved": true,
                    "mrope_section": [11, 11, 10],
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000
                }
            }
        })
        .to_string(),
    )
    .unwrap();
    let qwen_cfg = NextGenModelConfig::from_model_dir(base).unwrap();
    assert_eq!(qwen_cfg.num_experts, 512);
    assert_eq!(qwen_cfg.num_experts_per_tok, 10);
    assert_eq!(qwen_cfg.intermediate_size, 640);
    assert_eq!(qwen_cfg.shared_expert_intermediate_size, 640);
    assert!(qwen_cfg.norm_topk_prob);
    assert_eq!(qwen_cfg.moe_scoring_mode, MoeRouterScoringMode::Softmax);

    // DeepSeek-V3 schema.
    std::fs::write(
        base.join("config.json"),
        serde_json::json!({
            "model_type": "deepseek_v3",
            "hidden_size": 7168,
            "moe_intermediate_size": 2048,
            "n_routed_experts": 256,
            "n_shared_experts": 1,
            "num_experts_per_tok": 8,
            "scoring_func": "sigmoid",
            "topk_method": "noaux_tc",
            "n_group": 8,
            "topk_group": 4,
            "norm_topk_prob": true,
            "routed_scaling_factor": 2.5
        })
        .to_string(),
    )
    .unwrap();
    let ds_cfg = NextGenModelConfig::from_model_dir(base).unwrap();
    assert_eq!(ds_cfg.num_experts, 256);
    assert_eq!(ds_cfg.shared_expert_intermediate_size, 2048);
    assert_eq!(ds_cfg.moe_scoring_mode, MoeRouterScoringMode::Sigmoid);
    assert_eq!(ds_cfg.moe_n_group, 8);
    assert_eq!(ds_cfg.moe_topk_group, 4);
    assert!(ds_cfg.moe_group_sum_top2);
    assert_eq!(f32::from_bits(ds_cfg.routed_scaling_factor_bits), 2.5);

    // Llama-4 schema -> auto SigmoidAfterTopK.
    std::fs::write(
        base.join("config.json"),
        serde_json::json!({
            "model_type": "llama4_text",
            "hidden_size": 5120,
            "intermediate_size": 8192,
            "num_local_experts": 16,
            "num_experts_per_tok": 1
        })
        .to_string(),
    )
    .unwrap();
    let l4_cfg = NextGenModelConfig::from_model_dir(base).unwrap();
    assert_eq!(l4_cfg.num_experts, 16);
    assert_eq!(
        l4_cfg.moe_scoring_mode,
        MoeRouterScoringMode::SigmoidAfterTopK
    );

    let _ = std::fs::remove_dir_all(base);
}

#[test]
fn test_moe_families_end_to_end_runner_gpu() {
    let ctx = NextGenVulkanContext::new().expect("vulkan ctx");
    let root = Path::new("/dev/shm/bitlock_ephemeral_wave4_3_moe_families");
    let _ = std::fs::remove_dir_all(root);

    let h = 64usize;
    let inter = 32usize;
    let sh_inter = 48usize; // wider than moe_intermediate_size to verify eff_inter buffer sizing
    let vocab = 64usize;
    let n_heads = 4usize;
    let hd = 16usize;
    let n_exp = 8usize;
    let top_k = 2usize;

    let build_common = |seed: u64,
                        dtype_str: &'static str,
                        gen: fn(u64, usize, u16, u16) -> Vec<u8>,
                        elo: u16,
                        esp: u16| {
        vec![
            (
                "model.embed_tokens.weight".to_string(),
                dtype_str,
                vec![vocab, h],
                gen(seed + 1, vocab * h, elo, esp),
            ),
            (
                "model.norm.weight".to_string(),
                dtype_str,
                vec![h],
                gen(seed + 2, h, elo + 4, 2),
            ),
            (
                "lm_head.weight".to_string(),
                dtype_str,
                vec![vocab, h],
                gen(seed + 3, vocab * h, elo, esp),
            ),
            (
                "model.layers.0.input_layernorm.weight".to_string(),
                dtype_str,
                vec![h],
                gen(seed + 4, h, elo + 4, 2),
            ),
            (
                "model.layers.0.post_attention_layernorm.weight".to_string(),
                dtype_str,
                vec![h],
                gen(seed + 5, h, elo + 4, 2),
            ),
            (
                "model.layers.0.self_attn.q_proj.weight".to_string(),
                dtype_str,
                vec![h, h],
                gen(seed + 6, h * h, elo, esp),
            ),
            (
                "model.layers.0.self_attn.k_proj.weight".to_string(),
                dtype_str,
                vec![h, h],
                gen(seed + 7, h * h, elo, esp),
            ),
            (
                "model.layers.0.self_attn.v_proj.weight".to_string(),
                dtype_str,
                vec![h, h],
                gen(seed + 8, h * h, elo, esp),
            ),
            (
                "model.layers.0.self_attn.o_proj.weight".to_string(),
                dtype_str,
                vec![h, h],
                gen(seed + 9, h * h, elo, esp),
            ),
        ]
    };

    let cases: Vec<(&str, serde_json::Value, Vec<(String, &str, Vec<usize>, Vec<u8>)>)> = vec![
        // 1. Mixtral split-2D w1/w2/w3 in BF16
        (
            "mixtral_bf16",
            serde_json::json!({
                "model_type": "mixtral", "torch_dtype": "bfloat16",
                "hidden_size": h, "intermediate_size": inter, "vocab_size": vocab,
                "num_hidden_layers": 1, "num_attention_heads": n_heads, "num_key_value_heads": n_heads,
                "head_dim": hd, "num_local_experts": n_exp, "num_experts_per_tok": top_k, "norm_topk_prob": true
            }),
            {
                let mut t = build_common(100, "BF16", gen_bf16_bytes, 122, 4);
                t.push((
                    "model.layers.0.block_sparse_moe.gate.weight".into(),
                    "BF16",
                    vec![n_exp, h],
                    gen_bf16_bytes(110, n_exp * h, 122, 4),
                ));
                for e in 0..n_exp {
                    t.push((
                        format!("model.layers.0.block_sparse_moe.experts.{e}.w1.weight"),
                        "BF16",
                        vec![inter, h],
                        gen_bf16_bytes(120 + e as u64, inter * h, 122, 4),
                    ));
                    t.push((
                        format!("model.layers.0.block_sparse_moe.experts.{e}.w3.weight"),
                        "BF16",
                        vec![inter, h],
                        gen_bf16_bytes(140 + e as u64, inter * h, 122, 4),
                    ));
                    t.push((
                        format!("model.layers.0.block_sparse_moe.experts.{e}.w2.weight"),
                        "BF16",
                        vec![h, inter],
                        gen_bf16_bytes(160 + e as u64, h * inter, 122, 4),
                    ));
                }
                t
            },
        ),
        // 2. Mixtral split-2D w1/w2/w3 in F16 (verifies buffer_arena F16 split-2D stacking!)
        (
            "mixtral_f16",
            serde_json::json!({
                "model_type": "mixtral", "torch_dtype": "float16",
                "hidden_size": h, "intermediate_size": inter, "vocab_size": vocab,
                "num_hidden_layers": 1, "num_attention_heads": n_heads, "num_key_value_heads": n_heads,
                "head_dim": hd, "num_local_experts": n_exp, "num_experts_per_tok": top_k, "norm_topk_prob": true
            }),
            {
                let mut t = build_common(200, "F16", gen_f16_bytes, 10, 4);
                t.push((
                    "model.layers.0.block_sparse_moe.gate.weight".into(),
                    "F16",
                    vec![n_exp, h],
                    gen_f16_bytes(210, n_exp * h, 10, 4),
                ));
                for e in 0..n_exp {
                    t.push((
                        format!("model.layers.0.block_sparse_moe.experts.{e}.w1.weight"),
                        "F16",
                        vec![inter, h],
                        gen_f16_bytes(220 + e as u64, inter * h, 10, 4),
                    ));
                    t.push((
                        format!("model.layers.0.block_sparse_moe.experts.{e}.w3.weight"),
                        "F16",
                        vec![inter, h],
                        gen_f16_bytes(240 + e as u64, inter * h, 10, 4),
                    ));
                    t.push((
                        format!("model.layers.0.block_sparse_moe.experts.{e}.w2.weight"),
                        "F16",
                        vec![h, inter],
                        gen_f16_bytes(260 + e as u64, h * inter, 10, 4),
                    ));
                }
                t
            },
        ),
        // 3. DeepSeek-V3: sigmoid + e_score_correction_bias + n_group/topk_group + routed_scaling_factor + plural shared_experts
        (
            "deepseek_v3_bf16",
            serde_json::json!({
                "model_type": "deepseek_v3", "torch_dtype": "bfloat16",
                "hidden_size": h, "moe_intermediate_size": inter, "shared_expert_intermediate_size": sh_inter,
                "vocab_size": vocab, "num_hidden_layers": 1, "num_attention_heads": n_heads, "num_key_value_heads": n_heads,
                "head_dim": hd, "n_routed_experts": n_exp, "num_experts_per_tok": top_k,
                "scoring_func": "sigmoid", "topk_method": "noaux_tc",
                "n_group": 4, "topk_group": 2, "norm_topk_prob": true, "routed_scaling_factor": 2.5
            }),
            {
                let mut t = build_common(300, "BF16", gen_bf16_bytes, 122, 4);
                t.push((
                    "model.layers.0.mlp.gate.weight".into(),
                    "BF16",
                    vec![n_exp, h],
                    gen_bf16_bytes(310, n_exp * h, 122, 4),
                ));
                let bias_vals = gen_f32_vals(311, n_exp, 0.5);
                t.push((
                    "model.layers.0.mlp.gate.e_score_correction_bias".into(),
                    "F32",
                    vec![n_exp],
                    bytemuck::cast_slice(&bias_vals).to_vec(),
                ));
                for e in 0..n_exp {
                    t.push((
                        format!("model.layers.0.mlp.experts.{e}.gate_proj.weight"),
                        "BF16",
                        vec![inter, h],
                        gen_bf16_bytes(320 + e as u64, inter * h, 122, 4),
                    ));
                    t.push((
                        format!("model.layers.0.mlp.experts.{e}.up_proj.weight"),
                        "BF16",
                        vec![inter, h],
                        gen_bf16_bytes(340 + e as u64, inter * h, 122, 4),
                    ));
                    t.push((
                        format!("model.layers.0.mlp.experts.{e}.down_proj.weight"),
                        "BF16",
                        vec![h, inter],
                        gen_bf16_bytes(360 + e as u64, h * inter, 122, 4),
                    ));
                }
                t.push((
                    "model.layers.0.mlp.shared_experts.gate_proj.weight".into(),
                    "BF16",
                    vec![sh_inter, h],
                    gen_bf16_bytes(380, sh_inter * h, 122, 4),
                ));
                t.push((
                    "model.layers.0.mlp.shared_experts.up_proj.weight".into(),
                    "BF16",
                    vec![sh_inter, h],
                    gen_bf16_bytes(381, sh_inter * h, 122, 4),
                ));
                t.push((
                    "model.layers.0.mlp.shared_experts.down_proj.weight".into(),
                    "BF16",
                    vec![h, sh_inter],
                    gen_bf16_bytes(382, h * sh_inter, 122, 4),
                ));
                t
            },
        ),
        // 4. Llama-4: feed_forward.* fused 3D gate_up_proj + shared_expert + shared_expert_gate + sigmoid_after_topk
        (
            "llama4_fused_bf16",
            serde_json::json!({
                "model_type": "llama4_text", "torch_dtype": "bfloat16",
                "hidden_size": h, "intermediate_size": inter, "shared_expert_intermediate_size": sh_inter,
                "vocab_size": vocab, "num_hidden_layers": 1, "num_attention_heads": n_heads, "num_key_value_heads": n_heads,
                "head_dim": hd, "num_local_experts": n_exp, "num_experts_per_tok": top_k
            }),
            {
                let mut t = build_common(400, "BF16", gen_bf16_bytes, 122, 4);
                t.push((
                    "model.layers.0.feed_forward.router.weight".into(),
                    "BF16",
                    vec![n_exp, h],
                    gen_bf16_bytes(410, n_exp * h, 122, 4),
                ));
                t.push((
                    "model.layers.0.feed_forward.experts.gate_up_proj".into(),
                    "BF16",
                    vec![n_exp, 2 * inter, h],
                    gen_bf16_bytes(420, n_exp * 2 * inter * h, 122, 4),
                ));
                t.push((
                    "model.layers.0.feed_forward.experts.down_proj".into(),
                    "BF16",
                    vec![n_exp, h, inter],
                    gen_bf16_bytes(430, n_exp * h * inter, 122, 4),
                ));
                t.push((
                    "model.layers.0.feed_forward.shared_expert.gate_proj.weight".into(),
                    "BF16",
                    vec![sh_inter, h],
                    gen_bf16_bytes(440, sh_inter * h, 122, 4),
                ));
                t.push((
                    "model.layers.0.feed_forward.shared_expert.up_proj.weight".into(),
                    "BF16",
                    vec![sh_inter, h],
                    gen_bf16_bytes(441, sh_inter * h, 122, 4),
                ));
                t.push((
                    "model.layers.0.feed_forward.shared_expert.down_proj.weight".into(),
                    "BF16",
                    vec![h, sh_inter],
                    gen_bf16_bytes(442, h * sh_inter, 122, 4),
                ));
                t.push((
                    "model.layers.0.feed_forward.shared_expert_gate.weight".into(),
                    "BF16",
                    vec![1, h],
                    gen_bf16_bytes(443, h, 122, 4),
                ));
                t
            },
        ),
    ];

    for (name, cfg_json, tensors) in cases {
        let dir = root.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), cfg_json.to_string()).unwrap();
        let refs: Vec<(&str, &str, &[usize], Vec<u8>)> = tensors
            .iter()
            .map(|(k, d, s, b)| (k.as_str(), *d, s.as_slice(), b.clone()))
            .collect();
        write_safetensors_file(&dir.join("model.safetensors"), &refs);

        let mut runner = NextGenTransformerRunner::load(Arc::clone(&ctx), &dir, 32, 8)
            .unwrap_or_else(|e| panic!("{name}: load failed: {e}"));
        let prompt = [1u32, 3, 5, 7];
        let (toks, _, first_logits) = runner
            .generate_greedy_eager_with_logits(&prompt, 4, true)
            .unwrap_or_else(|e| panic!("{name}: generate_greedy_eager_with_logits failed: {e}"));
        assert_eq!(toks.len(), 4, "{name}: expected 4 generated tokens");
        assert!(
            toks.iter().all(|&t| t < vocab as u32),
            "{name}: token out of vocab range: {toks:?}"
        );
        let logits = first_logits.expect("first logits requested");
        assert_eq!(logits.len(), vocab, "{name}: logits length mismatch");
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "{name}: non-finite logits detected"
        );
    }

    let _ = std::fs::remove_dir_all(root);
}

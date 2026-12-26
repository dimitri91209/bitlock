// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! `Qwen4RuntimeState` greedy decode, speculative verify/commit, logits readout, and
//! free-running generation loop (`engine/src/next_gen_runtime/qwen4_layer_dispatch/generation_loop.rs`).
//!
//! Used by: `crate::next_gen_runtime::transformer_runner`.
//! Calls: `super::{forward_pass, spec_and_hc, state_loader}`, `crate::next_gen_runtime::{qwen4_hybrid_moe, qwen4_sampling_ops, qwen4_spec_decode}`.

use super::Qwen4RuntimeState;
use crate::next_gen_runtime::qwen4_hybrid_moe::{Qwen4MoeStepStats, QWEN4_SPEC_MAX_N};
use crate::next_gen_runtime::qwen4_sampling_ops::StochasticSamplingParams;
use crate::next_gen_runtime::qwen4_spec_decode::{
    Qwen4SpecBackbone, Qwen4SpecConfig, MTP_MAX_DRAFT_TOKENS,
};
use bytemuck::cast_slice;
use std::time::Instant;

impl Qwen4RuntimeState {
    /// Execute one greedy single-token decode step across all `48` layers (`PLE` at `l == 1`).
    pub fn decode_next_token_greedy(
        &mut self,
        token_id: u32,
        prev_tokens: [i64; 2],
        kv_pos: u32,
    ) -> Result<u32, String> {
        let preds = self.decode_batch_forward(&[token_id], &[prev_tokens], kv_pos, false)?;
        Ok(preds[0])
    }

    /// Execute speculative batch verify (`tokens = [cur, draft_1, ..., draft_{N-1}]`, `N <= QWEN4_SPEC_MAX_N`),
    /// verify exact greedy matches, and rollback/commit GDN + PLE state strictly to `n_accept` (`0` drift).
    /// Returns `(accepted_tokens_including_bonus, n_positions_advanced)`.
    pub fn decode_verify_and_commit_greedy(
        &mut self,
        tokens: &[u32],
        prev_tokens_per_tok: &[[i64; 2]],
        kv_pos: u32,
    ) -> Result<(Vec<u32>, u32), String> {
        let n_tok = tokens.len();
        if n_tok == 0 || n_tok > QWEN4_SPEC_MAX_N {
            return Err(format!(
                "decode_verify_and_commit_greedy: invalid n_tok={n_tok} (1..={QWEN4_SPEC_MAX_N})"
            ));
        }
        if n_tok == 1 {
            let tok = self.decode_next_token_greedy(tokens[0], prev_tokens_per_tok[0], kv_pos)?;
            return Ok((vec![tok], 1));
        }
        let preds = self.decode_batch_forward(tokens, prev_tokens_per_tok, kv_pos, true)?;
        let mut accepted = Vec::with_capacity(n_tok);
        accepted.push(preds[0]);
        let mut n_accept = 1u32;
        for i in 0..(n_tok - 1) {
            if preds[i] == tokens[i + 1] {
                accepted.push(preds[i + 1]);
                n_accept += 1;
            } else {
                break;
            }
        }
        self.commit_gdn_ple_prefix(kv_pos, n_accept)?;
        Ok((accepted, n_accept))
    }

    /// Execute one single-token decode step across all `48` layers and return `(argmax_id, logits_f32)`.
    /// Used by `transformer_runner.rs` for stochastic sampling (`temperature`, `top_p`, `top_k`,
    /// `min_p`, `repetition_penalty`, `seed`) and `return_first_logits`.
    pub fn decode_next_token_logits(
        &mut self,
        token_id: u32,
        prev_tokens: [i64; 2],
        kv_pos: u32,
    ) -> Result<(u32, Vec<f32>), String> {
        let tok_out = self.decode_next_token_greedy(token_id, prev_tokens, kv_pos)?;
        let lg_bytes = self.ctx.download_from_device(
            &self.logits_buf,
            0,
            self.config.vocab_size as usize * 4,
        )?;
        let logits: Vec<f32> = cast_slice::<u8, f32>(&lg_bytes).to_vec();
        Ok((tok_out, logits))
    }


    /// Free-running greedy generation loop backed by [`Qwen4SpecBackbone`]
    /// (`SuffixDrafter` + `Nvfp4NgramDrafter` + `SpecTree` + `DraftPolicy`,
    /// `BITLOCK_QWEN4_SPEC_N=1..=8`, default `8`; `100%` bit-exact GDN/PLE rollback).
    pub fn prefill_and_generate_greedy(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: u32,
    ) -> Result<(Vec<u32>, f64), String> {
        if prompt_ids.is_empty() {
            return Err("prompt_ids cannot be empty".to_string());
        }
        self.reset_state()?;
        let _ = self.hybrid_moe.take_step_stats();
        self.trace_stats_accum = Qwen4MoeStepStats::default();
        let spec_max_n: usize = std::env::var("BITLOCK_QWEN4_SPEC_N")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(QWEN4_SPEC_MAX_N)
            .clamp(1, QWEN4_SPEC_MAX_N);
        let fmt10_burst_k: usize = std::env::var("BITLOCK_QWEN4_FORMAT10_BURST")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0)
            .min(spec_max_n.saturating_sub(1));
        let mtp_draft_k: usize = std::env::var("BITLOCK_QWEN4_MTP_K")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0)
            .min(MTP_MAX_DRAFT_TOKENS)
            .min(spec_max_n.saturating_sub(1));
        let use_mtp = mtp_draft_k > 0 && self.mtp_state.is_some();
        let eos = self.config.special_tokens.eos_token_id;
        let spec_cfg = Qwen4SpecConfig::new(
            self.config.vocab_size,
            eos,
            None,
            self.mtp_expert_layout,
        );
        let mut spec = Qwen4SpecBackbone::new(spec_cfg, StochasticSamplingParams::default())?;
        spec.ingest_prompt(prompt_ids);
        let mut prev: [i64; 2] = [-1, -1];
        let mut last_pred = 0u32;
        for (idx, &tok) in prompt_ids.iter().enumerate() {
            last_pred = self.decode_next_token_greedy(tok, prev, idx as u32)?;
            prev = [prev[1], tok as i64];
        }
        let mut generated = Vec::with_capacity(max_new_tokens as usize);
        let _ = self.hybrid_moe.take_step_stats();
        self.trace_stats_accum = Qwen4MoeStepStats::default();
        let t_start = Instant::now();
        let mut cur_tok = last_pred;
        let mut pos = prompt_ids.len() as u32;
        let mut last_hidden_slot = 0usize;
        let mut steps = 0u64;
        let mut total_accepted = 0u64;
        let target = max_new_tokens as usize;

        while generated.len() < target {
            generated.push(cur_tok);
            if cur_tok == eos || generated.len() >= target {
                break;
            }
            let remaining = target - generated.len();
            let room = self.max_seq_len.saturating_sub(pos + 1) as usize;
            let max_draft = (spec_max_n - 1).min(remaining).min(room);

            if use_mtp && max_draft > 0 {
                let k_draft = mtp_draft_k.min(max_draft);
                let drafts = self.draft_mtp_chain(cur_tok, pos, last_hidden_slot, k_draft)?;
                let mut verify_tokens = Vec::with_capacity(1 + drafts.len());
                let mut verify_prevs = Vec::with_capacity(1 + drafts.len());
                let mut d_cur = cur_tok;
                let mut d_prev = prev;
                verify_tokens.push(d_cur);
                verify_prevs.push(d_prev);
                for &dt in &drafts {
                    d_prev = [d_prev[1], d_cur as i64];
                    d_cur = dt;
                    verify_tokens.push(d_cur);
                    verify_prevs.push(d_prev);
                }
                let preds = self.decode_batch_forward_mode(
                    &verify_tokens,
                    &verify_prevs,
                    pos,
                    true,
                    false,
                )?;
                let mut n_accept = 1usize;
                let mut hit_eos = false;
                for i in 0..(verify_tokens.len() - 1) {
                    if preds[i] == verify_tokens[i + 1] {
                        n_accept += 1;
                        if verify_tokens[i + 1] == eos {
                            hit_eos = true;
                            break;
                        }
                    } else {
                        break;
                    }
                }
                self.commit_gdn_ple_prefix(pos, n_accept as u32)?;
                spec.append_committed(&verify_tokens[..n_accept]);
                for &t_in in &verify_tokens[..n_accept] {
                    prev = [prev[1], t_in as i64];
                }
                for &tok in &verify_tokens[1..n_accept] {
                    if generated.len() >= target {
                        break;
                    }
                    generated.push(tok);
                    if tok == eos {
                        hit_eos = true;
                        break;
                    }
                }
                cur_tok = preds[n_accept - 1];
                last_hidden_slot = n_accept - 1;
                pos += n_accept as u32;
                steps += 1;
                total_accepted += n_accept as u64;
                if hit_eos || generated.last().copied() == Some(eos) {
                    break;
                }
                continue;
            }

            if fmt10_burst_k > 0 && max_draft > 0 {
                // Format-10 native self-speculative burst: draft `K` tokens with fast Mode-A Draft
                // (`is_mode_a_draft = true`), restore pre-burst GDN/PLE state, and verify all `K+1`
                // tokens in ONE exact Verify batch (`is_mode_a_draft = false`).
                let k_draft = fmt10_burst_k.min(max_draft);
                let (saved_parities, saved_ple_head) = self.snapshot_burst_state()?;
                let mut draft_tokens = Vec::with_capacity(k_draft + 1);
                let mut draft_prevs = Vec::with_capacity(k_draft + 1);
                let mut d_cur = cur_tok;
                let mut d_prev = prev;
                for step_i in 0..k_draft {
                    draft_tokens.push(d_cur);
                    draft_prevs.push(d_prev);
                    let pred = self.decode_batch_forward_mode(
                        &[d_cur],
                        &[d_prev],
                        pos + step_i as u32,
                        false,
                        true,
                    )?[0];
                    d_prev = [d_prev[1], d_cur as i64];
                    d_cur = pred;
                    if pred == eos {
                        break;
                    }
                }
                draft_tokens.push(d_cur);
                draft_prevs.push(d_prev);
                self.restore_burst_state(&saved_parities, saved_ple_head)?;
                let preds = self.decode_batch_forward_mode(
                    &draft_tokens,
                    &draft_prevs,
                    pos,
                    true,
                    false,
                )?;
                let mut n_accept = 1usize;
                let mut hit_eos = false;
                for i in 0..(draft_tokens.len() - 1) {
                    if preds[i] == draft_tokens[i + 1] {
                        n_accept += 1;
                        if draft_tokens[i + 1] == eos {
                            hit_eos = true;
                            break;
                        }
                    } else {
                        break;
                    }
                }
                self.commit_gdn_ple_prefix(pos, n_accept as u32)?;
                spec.append_committed(&draft_tokens[..n_accept]);
                for &t_in in &draft_tokens[..n_accept] {
                    prev = [prev[1], t_in as i64];
                }
                for &tok in &draft_tokens[1..n_accept] {
                    if generated.len() >= target {
                        break;
                    }
                    generated.push(tok);
                    if tok == eos {
                        hit_eos = true;
                        break;
                    }
                }
                cur_tok = preds[n_accept - 1];
                pos += n_accept as u32;
                steps += 1;
                total_accepted += n_accept as u64;
                if hit_eos || generated.last().copied() == Some(eos) {
                    break;
                }
                continue;
            }

            let plan = if max_draft > 0 {
                Some(spec.build_verify_tree_no_text(cur_tok, prev, &[], max_draft))
            } else {
                None
            };
            let use_batch = plan
                .as_ref()
                .is_some_and(|p| p.batch_tokens_u32.len() > 1 && p.batch_tokens_u32.len() <= spec_max_n);
            if !use_batch {
                let next_tok = self.decode_next_token_greedy(cur_tok, prev, pos)?;
                spec.append_committed(&[cur_tok]);
                prev = [prev[1], cur_tok as i64];
                cur_tok = next_tok;
                last_hidden_slot = 0;
                pos += 1;
                steps += 1;
                total_accepted += 1;
            } else {
                let plan = plan.unwrap();
                let round_t0 = Instant::now();
                let snap = spec.snapshot_drafter();
                let preds = self.decode_batch_forward(
                    &plan.batch_tokens_u32,
                    &plan.prev_tokens_per_tok,
                    pos,
                    true,
                )?;
                let round_us = round_t0.elapsed().as_micros() as u64;
                let commit = spec.verify_and_observe_greedy(&plan, &preds, round_us);
                let n_adv = commit.n_positions_advanced;
                let n_adv_us = (n_adv as usize).min(plan.batch_tokens_u32.len());
                if n_adv_us == 0 {
                    spec.restore_drafter(&snap);
                    return Err("spec verify returned n_adv=0".to_string());
                }
                self.commit_gdn_ple_prefix(pos, n_adv_us as u32)?;
                spec.append_committed(&plan.batch_tokens_u32[..n_adv_us]);
                for &t_in in &plan.batch_tokens_u32[..n_adv_us] {
                    prev = [prev[1], t_in as i64];
                }
                let emit_len = commit.emitted_tokens.len().min(n_adv_us);
                for &tok in &commit.emitted_tokens[..emit_len.saturating_sub(1)] {
                    generated.push(tok);
                    if tok == eos || generated.len() >= target {
                        break;
                    }
                }
                cur_tok = if emit_len > 0 {
                    commit.emitted_tokens[emit_len - 1]
                } else {
                    commit.next_root_token
                };
                pos += n_adv_us as u32;
                steps += 1;
                total_accepted += n_adv_us as u64;
                if commit.hit_stop_token || generated.last().copied() == Some(eos) {
                    if commit.hit_stop_token && generated.last().copied() != Some(cur_tok) && generated.len() < target {
                        generated.push(cur_tok);
                    }
                    break;
                }
            }
        }
        let elapsed = t_start.elapsed().as_secs_f64();
        let tok_s = if elapsed > 0.0 {
            generated.len() as f64 / elapsed
        } else {
            0.0
        };
        if let Some(prof_path) = std::env::var_os("BITLOCK_QWEN4_PROFILE_PATH") {
            let _ = self.hybrid_moe.save_profile(prof_path);
        }
        let tail_ms = self.hybrid_moe.take_step_stats();
        let mut ms = self.trace_stats_accum;
        ms.vram_hits += tail_ms.vram_hits;
        ms.cpu_cold_evals += tail_ms.cpu_cold_evals;
        ms.swaps_promoted += tail_ms.swaps_promoted;
        ms.disk_fallback_layers += tail_ms.disk_fallback_layers;
        ms.cold_cpu_us += tail_ms.cold_cpu_us;
        ms.hot_wait_us += tail_ms.hot_wait_us;
        ms.swap_us += tail_ms.swap_us;
        let tot = ms.vram_hits + ms.cpu_cold_evals;
        let hit_pct = if tot > 0 { (ms.vram_hits * 100) / tot } else { 0 };
        let mean_acc = if steps > 0 {
            total_accepted as f64 / steps as f64
        } else {
            0.0
        };
        let gen_f = generated.len().max(1) as f64;
        eprintln!(
            "[qwen4_spec_summary] gen={} steps={} spec_max_n={} mean_accept={:.2} decode_tok_s={:.3} swaps={} swaps_skipped_busy={} hit_pct={hit_pct}% cold_cpu_ms_per_tok={:.1} hot_wait_ms_per_tok={:.1} swap_ms_per_tok={:.1}",
            generated.len(),
            steps,
            spec_max_n,
            mean_acc,
            tok_s,
            ms.swaps_promoted,
            self.hybrid_moe.swaps_skipped_busy,
            (ms.cold_cpu_us as f64 / 1000.0) / gen_f,
            (ms.hot_wait_us as f64 / 1000.0) / gen_f,
            (ms.swap_us as f64 / 1000.0) / gen_f,
        );
        Ok((generated, tok_s))
    }

}

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::next_gen_runtime::buffer_arena::ParsedSafetensorsCheckpoint;
    use crate::next_gen_runtime::model_families::qwen4_loader::{
        index_qwen4_expert_slabs, read_single_nvfp4_expert_from_slab,
    };

    #[test]
    fn filter_skips_ple_shards_and_routed_experts_only() {
        assert!(!should_load_qwen4_key_to_vram(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
        ));
        assert!(should_load_qwen4_key_to_vram(
            "model.language_model.layers.1.ple.key_proj.weight"
        ));
        assert!(should_load_qwen4_key_to_vram(
            "model.language_model.layers.1.ple.ple_embedding.layer_multipliers"
        ));
        assert!(!should_load_qwen4_key_to_vram(
            "model.language_model.layers.0.mlp.gate_proj.moe_3d_slab.weight_buf1_u32"
        ));
        assert!(!should_load_qwen4_key_to_vram(
            "model.language_model.layers.0.mlp.gate_proj.moe_3d_slab"
        ));
        assert!(!should_load_qwen4_key_to_vram(
            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight"
        ));
        assert!(should_load_qwen4_key_to_vram(
            "mtp.layers.0.mlp.experts.gate_up_proj.weight_buf1_u32"
        ));
        assert!(should_load_qwen4_key_to_vram(
            "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"
        ));
    }

    #[test]
    fn pack_gdn_decay_params_enforces_exact_bf16_layout() {
        let a = vec![1u8; 96];
        let dt = vec![2u8; 96];
        let nw = vec![3u8; 256];
        let packed = pack_gdn_decay_params(&a, &dt, &nw).expect("pack");
        assert_eq!(packed.len(), 448);
        assert_eq!(&packed[..96], a.as_slice());
        assert_eq!(&packed[96..192], dt.as_slice());
        assert_eq!(&packed[192..], nw.as_slice());
        assert!(pack_gdn_decay_params(&[0u8; 4], &dt, &nw).is_err());
    }

    #[test]
    fn indexes_real_dealignai_bitlock_if_present() {
        let Some(models_root) = std::env::var_os("BITLOCK_MODELS_DIR").map(std::path::PathBuf::from) else {
            return;
        };
        let dir = models_root.join("dealignai--Qwen3.8-Flash-Next-ABLITERATED-NVFP4-bitlock");
        if !dir.exists() {
            return;
        }
        let parsed = ParsedSafetensorsCheckpoint::open(&dir).expect("open 60 shards");
        let manifest = load_ple_manifest_from_dir(&dir, &parsed, 248_044).expect("ple manifest");
        assert_eq!(manifest.shards.len(), 128);
        assert_eq!(manifest.weight_scale_bf16_bits, 0x3951);
        let locs = index_qwen4_expert_slabs(&dir, 48).expect("index 48 expert slabs");
        assert_eq!(locs.len(), 48);
        assert!(locs.iter().all(|l| l.gate.is_some() && l.up.is_some() && l.down.is_some()));

        // Verify single-expert disk decode reads real FormatId 9 weights without loading 511 peers.
        let gate0 = locs[0].gate.as_ref().expect("layer 0 gate slab");
        let exp0 = read_single_nvfp4_expert_from_slab(gate0, 0).expect("decode expert 0");
        assert_eq!(exp0.weight_packed_u8.len(), 640 * (2560 / 2));
        assert_eq!(exp0.weight_scale_u8.len(), 640 * (2560 / 16));
        assert!(exp0.weight_packed_u8.iter().any(|&b| b != 0));
    }

    #[test]
    fn indexes_real_nvidia_bitlock_if_present() {
        let Some(models_root) = std::env::var_os("BITLOCK_MODELS_DIR").map(std::path::PathBuf::from) else {
            return;
        };
        let dir = models_root.join("nvidia--Qwen3.8-Flash-Next-NVFP4-bitlock");
        if !dir.exists() {
            return;
        }
        let parsed = ParsedSafetensorsCheckpoint::open(&dir).expect("open 60 shards");
        let manifest = load_ple_manifest_from_dir(&dir, &parsed, 248_044).expect("ple manifest");
        assert_eq!(manifest.shards.len(), 128);
        assert_eq!(manifest.weight_scale_bf16_bits, 0x3951);
        let locs = index_qwen4_expert_slabs(&dir, 48).expect("index 48 expert slabs");
        assert_eq!(locs.len(), 48);
        assert!(locs.iter().all(|l| l.gate.is_some() && l.up.is_some() && l.down.is_some()));
    }
}

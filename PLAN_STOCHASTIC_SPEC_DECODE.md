# Plan — Separate-File Top-`K` `ExactFunnel`, Sampling & `100%` `BF16` Speculative Rejection Sampling

**Status:** `[NOT STARTED]` — Standalone plan awaiting approval before any edits (`0` repo files modified).  
**Base HEAD:** `13d163d` (`v0.4.5-bf16-nextgen`).  
**Companion Plan:** [`PLAN_NATIVE_SERVER.md`](PLAN_NATIVE_SERVER.md) (`bitlock serve` calls into this sampling/streaming API for non-greedy requests).

---

## Core Design Goals & Hard Constraints
1. **Greedy `K = 1` fast path stays `100%` untouched** — zero edits, zero extra VGPRs/LDS/branches, zero ISA bloat on `funnel_pass2_filter.comp`, `funnel_bitnest1r_pass2_filter.comp`, `funnel_bf16_two_plane_pass2a_max_lb.comp`, `funnel_pass2_norm_mark.comp`, and `spec_verify_and_kv_rollback.comp`.
2. **`100%` speculative decode on `BF16` (`FormatId 10`)** — both greedy and non-greedy (`temperature > 0` / `top_p` / `top_k` / `min_p` / `repetition_penalty`) stay on Mode-A speculative burst via exact Leviathan/Chen rejection sampling (`0` non-spec fallback, `0` intra-burst syncs, `0` logit D2H).
3. **`Core Rule 2` modular reuse** — only Phase-0 gets dedicated single-purpose `top_k` `.comp` shaders sharing `.glsl` headers; Phase-1 / Pass-2B / Pass-3 survivor shaders stay completely unchanged.
4. **`Core Rule 13` Lean 4 proof gate before any GPU shader edits** — `Init`-only, `0` `sorryAx`, never edit or import to/from `UniversalVulkanRuntimeComplexity.lean`, never pass `-D...` Lean flags.
5. **Universal Vulkan `1.3+` across all OSes & hardware** — desktop AMD/NVIDIA/Intel, mobile Adreno/Mali/IMG, Apple MoltenVK, Linux/Windows/macOS/Android, `SG ∈ {8, 16, 32, 64, 128}`, `Full` & `Core13` (`0` `OpCapability Int64`, `0` `u128`, `next_gen/bf16/` stays `100% 0 OpTypeFloat`).

---

## 1. Phase S1 — `RADV_DEBUG=shaderstats` Pre-Check & `Core Rule 13` Lean 4 Proofs
- Run `< 1s` `RADV_DEBUG=shaders,shaderstats` prototype on the `top_k` Phase-0 shader across `SG ∈ {8, 16, 32, 64}` (`VGPR <= 48`, `ISA <= 24,576 B`, `0` spills) before committing Lean proof effort.
- Add `3` `Init`-only theorems to `proofs/LosslessSparseInt4/ExactFunnelAndDirectLayout.lean` (wire `AxiomAudit.lean`, `proofs/README.md`, `proofs/BUILD_AND_AXIOM_LOG.txt`):
  1. `exact_funnel_topk_zero_divergence` + `f32_ordered_exact_funnel_topk_zero_divergence` — proves any threshold `T` with `>= K` distinct rows having `lb[j] >= T` preserves every true top-`K` row and boundary tie (covers both `zHat` and `-Inf` unpatched fills).
  2. `exact_funnel_topk_rep_penalty_preservation` — proves that with `<= S` penalized seen tokens, the penalized top-`K` set is a subset of `(unpenalized top-(K + S)) ∪ seen_tokens`.
  3. `speculative_rejection_sampling_distribution_exact` — pure-`Nat` cross-multiplied Leviathan/Chen exact marginal identity: `min(q v, p v) * Z_res + Z_rej * (p v - min(q v, p v)) = p v * Z_res`.
- **Gate:** `lake build LosslessSparseInt4.ExactFunnelAndDirectLayout LosslessSparseInt4.AxiomAudit` + `lake env leanchecker --fresh LosslessSparseInt4` (`MemoryMax=12G`).

---

## 2. Phase S2 — Shared `.glsl` Headers & Single-Purpose Shaders

### Shared Headers (`Core Rule 2` — Zero Duplicated Math)
- `gpu_vulkan/next_gen/bf16/include/exact_funnel_pass2_common.glsl` — extracts `fp32_to_ordered_u32`, `sticky_i64_to_fp32_directed`, `build_err_bound`, `isqrt_ceil_u32_20bit`, `compute_act_norm_ceil_u16`, `build_flashprove_error_bound`.
- `gpu_vulkan/next_gen/bf16/include/funnel_topk_select_u32.glsl` & `gpu_vulkan/include/funnel_topk_select_u32.glsl` — `TOP_K_CAP = 64`, unified `shared uint s_sort[256]` (`1 KB` LDS), 128-lane chunked ballot compaction, 256-element descending bitonic sort when `c > 4`, cross-WG early-reject against `max(global_kth_hint, s_kth_lb)`, last-WG 8-pass 4-bit radix select (`s_hist[16]`, `64 B` LDS, ~8 VGPRs).

### Separate Single-Purpose Top-`K` Phase-0 Shaders (`0 OpTypeFloat`, `SpecId 0..5`)
| Family | Untouched Greedy (`top_k == 1`) | New Top-`K` Phase-0 Shader (`top_k != 1`) | PC Slot for `top_k` | Downstream Changes |
| :--- | :--- | :--- | :--- | :--- |
| **Next-Gen Standard** | `funnel_pass2_filter.comp` | `gpu_vulkan/next_gen/bf16/embed_funnel/funnel_pass2_topk_lb.comp` | `aux_word_offset` (`+100 B`) | None (`max_cap = vocab_size`) |
| **Next-Gen BitNest-1R** | `funnel_bitnest1r_pass2_filter.comp` | `gpu_vulkan/next_gen/bf16/embed_funnel/funnel_bitnest1r_pass2_topk_lb.comp` | `aux_word_offset` (`+100 B`; `+108 B` stays `group_k_blocks`) | None |
| **BF16 Two-Plane** | `funnel_bf16_two_plane_pass2a_max_lb.comp` | `gpu_vulkan/funnel/funnel_bf16_two_plane_pass2a_topk_lb.comp` | replaces `_pad1` (`+12 B`) | None (`b_surv_rows` already `m * 4 B`) |
| **Legacy Non-BF16** *(optional)* | `funnel_pass2_norm_mark.comp` | `gpu_vulkan/funnel/funnel_pass2_norm_topk.comp` | `24 B` PC (`+20 B`) | Resize `surv_cap` `min(m, 4096) -> m` in `plan_binder.rs:15534` |

- `top_k == 0` (disabled), `top_k > 64`, `top_k >= M`, or (`rp != 1.0 && top_k + S > 64`): 1-WG fast exit writes threshold `0u` (exact all-survive fallback; zero false negatives).
- `rp != 1.0 && top_k > 0 && top_k + S <= 64`: pass `K = top_k + S` into `funnel_pass2_topk_lb`.

### Sampling & Speculative Rejection-Sampling Shaders (Under `gpu_vulkan/backbone/`)
- Placed under **`gpu_vulkan/backbone/`** (where `allow_backbone_transcendentals` applies in `gpu_vulkan/build_and_audit.py:694,713`), keeping **`gpu_vulkan/next_gen/bf16/` `100% 0 OpTypeFloat`** and loaded via existing `NextGenVulkanContext::load_backbone_pipeline_wg` (`vulkan_context.rs:293-329`).
- `gpu_vulkan/backbone/sample_logits_f32.comp` — Draft `q_d` sampling, in-place normalize, writes `draft_probs_buf[d]`; checks `seen` as `bitmap_bit(v) || (∃ j <= d, v == draft_tokens[j])` (never mutates `seen_token_bitmap_buf`).
- `gpu_vulkan/backbone/spec_verify_reject_and_kv_rollback.comp` — Pass A (`grid = K+1`): Verify `p_i` normalize; Pass B (`grid = 1`): `Lsi4U64` `SplitMix64` accept `u_i * q_i <= p_i`, exact `max(0, p - q)` resample or `p_K` bonus, `atomicOr` only committed tokens into `seen_token_bitmap_buf`, Wald-Identity EMA, KV rollback, `96 B` shadow copy.

---

## 3. Universal Vulkan `1.3+` Portability Matrix (All 9 Audit Fixes Mandatory)
1. **No `subgroupBallotFindLSB` across multi-subgroup `K = 64`:** Use two WG-wide `vk_wg_reduce_min_u32` calls (`min_val`, then `min_idx = vk_wg_reduce_min_u32((lid < K && s_sort[lid] == min_val) ? lid : 0xFFFFFFFFu, lid)`).
2. **Strict subgroup/barrier uniformity (MoltenVK / Adreno / Intel):** Never `break` on `if (row >= pc.M)` before subgroup ops or `barrier()`; use WG-uniform loop bound (`wg_base < pc.M`) and predicate only memory loads.
3. **Last-WG lock-free release-acquire coherency (Mali / Adreno / MoltenVK):** Mark `wg_partials` `coherent`, `memoryBarrierBuffer()` before `atomicAdd(wg_counter[tok], 1u)` AND after `s_is_last_wg != 0u` + `barrier()`, read `wg_partials` via `atomicOr(..., 0u)`, zero spin-waiting.
4. **Full-vocab `top_p` within `16 KB` Core Vulkan `1.3` LDS:** When `2 <= top_k <= 64`, sort in `s_sort[256]` (`1 KB`). When `top_k == 0 && top_p < 1.0`, use an **8-pass 4-bit Radix-Sum** over `w_q30 ∈ [0, 2^30]` (`s_hist_sum_lo[16]` + `s_hist_sum_hi[16]`, **`128 B` LDS**, `0` extra VRAM). When `top_k == 0 && top_p == 1.0`, skip Radix-Sum.
5. **Cross-vendor `exp` / FTZ safety:** Clamp `shifted = max((logit - max_logit) * inv_T, -22.0)` before `exp(shifted)` (`0` subnormals / `-Inf`; argmax gives `w_q30 = 2^30` so `total_q30 >= 2^30 > 0`). Precompute `inv_temperature` and `inv_rep_penalty` on host (`0` `OpFDiv`). Same-GPU Draft/Verify keeps rejection sampling exact regardless of `exp` ULP tolerance.
6. **`minStorageBufferOffsetAlignment <= 256 B`:** Pad per-step ring stride to `vocab_stride_u32 = align_up(vocab_size, 64)` (`256 B`-aligned for all `vocab_size`).
7. **Dynamic `gl_SubgroupSize` (when `subgroupSizeControl` is unavailable):** Statically size subgroup-reduction LDS to `max(LSI4_VK_SPEC_SG_RED_SLOTS, 32u)` (`128 B`, covers `WG = 256, SG = 8`) and loop over runtime `gl_NumSubgroups`.
8. **Reusable cmdbuf self-reset:** Last arriving WG in `funnel_bf16_two_plane_pass2a_topk_lb.comp` self-resets `wg_counter[tok] = 0u` and `global_kth_hint[tok] = 0u` (`0` extra `cmd_fill_buffer_u32` on replay).
9. **Dual-profile Core `1.3` limits & `Core13` `uvec2` arithmetic:** Compile both `backbone/` sampling shaders to `_full.spv` and `_core13.spv` (`LSI4_VK_DECLARE_LOCAL_SIZE_1D()`, `Lsi4U64`/`uvec2` + two `umulExtended` calls for Q30 CDF, `top_p` cutoff, categorical threshold, and `SplitMix64`; `<= 6` SSBOs, `<= 112 B` PC, `< 2 KB` LDS, `0` `OpCapability Int64`, `0` `u128`). Host clamps `local_size_x <= min(256, maxComputeWorkGroupInvocations)` via `SpecId 5`.

---

## 4. Phase S3 — Rust Host & VRAM Wiring
- **`engine/src/common/sampler.rs` (new):** `SamplingParams`, `is_pure_greedy()`, `SplitMix64` PRNG, bitwise `-Inf`/`NaN` sanitize, HF/Keskar `repetition_penalty`, `top_k`/`min_p`/`top_p` Q30 fixed-point CDF CPU oracle.
- **`engine/src/next_gen_runtime/embed_and_lm_head.rs`:** route `top_k != 1` Phase-0 to `funnel_*_pass2_topk_lb`; optional skip of `argmax_f32_rows`.
- **`engine/src/next_gen_runtime/speculative_burst.rs`:**
  - `draft_logits_ring_buf` (`K * vocab_stride_u32 * 4 B`; `~9.12 MB` on `Qwen3-8B`),
  - `verify_logits_buf` (reuses `ExactFunnelScratch::draft_logits_buf`, `0` extra),
  - `draft_probs_buf` (`64 B`),
  - `seen_token_bitmap_buf` (`ceil(V / 32) * 4 B`; `19 KB` on `Qwen3-8B`, zeroed at sequence start, seeded with prompt IDs, mutated only on committed tokens),
  - `64 B` `SamplingControlBlock` tail appended via `allocate_with_tail_bytes` (`SpecControlState` `96 B` untouched),
  - `record_spec_verify_reject_and_kv_rollback`.
- **`engine/src/next_gen_runtime/transformer_runner.rs`:** add `generate_sampled_graphed` + `record_sampled_burst_graph_with_ring` (`generate_greedy_graphed` untouched).
- **`engine/src/backends/vulkan/launchers.rs`:** route `top_k != 1` in `record_funnel_bf16_two_plane_ex` + grow `b_max_lb_ord` scratch tail when `top_k != 1`.

---

## 5. Phase S4 — Verification Gates
- `python3 gpu_vulkan/build_and_audit.py --require-shaders` & `python3 gpu_vulkan/next_gen/build_and_audit.py` both PASS (`0` spills, `0 OpTypeFloat` in `next_gen/bf16/`, `0` greedy VGPR/ISA diff).
- `lake build` + `lake env leanchecker --fresh LosslessSparseInt4` PASS (`{propext, Classical.choice, Quot.sound}` only).
- `RUSTFLAGS="-D warnings" CARGO_BUILD_JOBS=8 cargo build --manifest-path engine/Cargo.toml --release --offline --lib --bins` PASS.
- Unit & statistical parity tests:
  - `temperature == 0` == argmax (`0/192` flips vs. VK Native on greedy unchanged).
  - `top_k == 1` == argmax; identical `seed` produces bit-identical output.
  - `repetition_penalty`, `top_p`, `min_p`, `-inf`/`NaN` safety, `vocab = 32,001` non-256B alignment check.
  - Speculative rejection sampling distribution matches non-speculative target `p(x)` with `spec_decode_active == true` on `BF16` for both greedy and non-greedy requests.

---

## 6. Optional Follow-On — Uncertainty-Gated Fork Trees (`MatroidProphet` Reference)

Keep Phases `S1–S4` strictly on a **linear Draft chain + exact rejection sampling** (no tree KV compaction) for the initial stochastic baseline. Once that lands, a branch/fork tree (SpecInfer / Sequoia-style single-pass tree verification) can raise expected accepted tokens per Verify burst — *more* effectively in non-greedy mode than greedy, because sampling deliberately picks `top-2` on flat steps.

- **Existing Reference:** `MATROID_PROPHET_TAU_TABLE_PERMILLE` & `pack_matroid_prophet_tau_table_words` in [`engine/src/next_gen_runtime/speculative_burst.rs`](engine/src/next_gen_runtime/speculative_burst.rs#L45-L64) (`3 × 12` `u16` permille table indexed by `[fork_budget_remaining - 1][remaining_steps - 1]` for `fork_budget ∈ 1..=3`, `remaining_steps ∈ 1..=12`, originally used in the `BitNest-1R` Twin-Tree path; `k7/k15` later reverted to `0`-fork linear chains in `8a9df932`).
- **What the Existing Table Is Missing for Non-Greedy Mode:**
  1. **Ignores sampling parameters:** Its raw `margin / max(|top1|, 1)` permille ratio is blind to `temperature`, `top_p`, `top_k`, and `min_p` (e.g., `Δlogit = 0.5` is sharply peaked at `T = 0.2` and nearly flat at `T = 1.5`).
  2. **Calibrated on greedy mismatch traces:** Values were tuned against greedy `Qwen3-8B` `SPEC_TRACE=2` Draft-vs-Verify flip positions rather than stochastic draw probabilities.
  3. **No post-sampling probability gate:** For non-greedy runtime, keep the `(forks_left, steps_left)` budget rule but gate on the post-temperature / `top_k` / `top_p` **Q30 integer probability mass** (e.g., `p_draft_q30(top-2) >= tau_q30` or `p_draft_q30(top-1) <= (2^30 - tau_q30)`) instead of raw logit margins.
  4. **No tree-rejection math yet:** Requires multi-branch exact residual rejection sampling (SpecInfer/Sequoia) and a matching Lean 4 marginal proof (`Core Rule 13`) before enabling tree KV slots.

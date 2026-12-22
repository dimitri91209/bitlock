# BitLock `v0.5.0` Release Notes

**Compare:** [`v0.4.0-bf16-e2e-verified...v0.5.1-server-and-mantissa-reduction`](https://github.com/dimitri91209/bitlock/compare/v0.4.0-bf16-e2e-verified...v0.5.1-server-and-mantissa-reduction) (`3941f7ee`, 2026-12-13 → `v0.5.1-server-and-mantissa-reduction`, 2026-12-22) · squashed from `80` commits

> **Headline:** `v0.5.0` ships two major milestones together:
> 1. **Next-Gen Pure-Integer `BF16` Engine (`FormatId 10` `SubtractiveSevenOctave`)** — auto-routed flag-free inside unified `Lsi4ModelRunner`, with **`58`** universal Vulkan `1.3+` / SPIR-V `1.6` (`0 OpTypeFloat`) compute shaders across `Tier A` (`CoopMat`), `Tier B` (`OpSDot`), and `Tier C` (Core-`1.3` SWAR), grouped-route `3D` MoE Mode-A speculative decoding, **`0 / 192` token flips and `0` ties across `9 / 9` checkpoints** vs. unquantized pure-integer Vulkan Native, and **`742`** Lean `4.35.0` audited theorems (`0 sorryAx`).
> 2. **Native Offline OpenAI-Compatible Server (`bitlock --serve`) & Embedded Browser UI** — a zero-Python, zero-Node/npm, single-binary HTTP/1.1 + SSE server with pre-vendored pure-Rust `tokenizers` / `minijinja` crates (`engine/vendor/`, `132M`), OS-universal persistent KV disk caching (`kv_disk_cache.rs`), a modern dark + OLED Full Black chat UI with native reasoning toggles and branching, a centered text-only Landing page, a dynamic Quantize page, and `bitlock --update` for source-universal crate refreshes.

---

## 1. Next-Gen Pure-Integer `BF16` Engine (`FormatId 10` `SubtractiveSevenOctave`)

### Architecture & Routing
- **Flag-free auto-routing (`cfd392de`):** Pure `BF16` checkpoints quantized via `bitlock quantize-model` now auto-route directly to `gpu_vulkan/next_gen/bf16/` (**`FormatId 10` `SubtractiveSevenOctave`**), keeping untied `lm_head` (`m >= 8192`) on `Format 2` `8p2 ExactFunnel` inside the unified `Lsi4ModelRunner::NextGenVulkan`.
- **Shader reorganization & dead-code retirement (`cfd392de`, `27e0ba35`):** Moved active next-gen BF16 shaders under `gpu_vulkan/next_gen/bf16/` (`58` `.comp` shaders audited) and retired obsolete/superseded shaders (`3` MoE `subfmt 32` shaders plus legacy drafts) into `gpu_vulkan/dead_shaders/` (`16` files). `11` non-MoE `subfmt 32` shaders are temporarily retained for mixed-dtype `BF16` `embed_tokens` / `lm_head`.
- **Universal Vulkan `1.3+` `SpecId 0..5` coverage (`ea333186`, `ec204297`, `7ad34d3d`, `e24bac3e`, `c1f9e564`, `cff59e11`):** Generalized `FormatId 10` `2D` Draft, `2D` Verify, and `3D` MoE shaders across all `5` `INT8_PRIORITY` `CoopMat` shapes `[(16,16,32), (16,16,16), (8,16,32), (8,8,32), (8,16,16)]` (`SG ∈ {16, 32, 64}`) plus subgroup-agnostic `Tier B` (`OpSDot`) and `Tier C` (Core-`1.3` SWAR) paths (`0` `#if` branching on local/subgroup size).
- **Zero-cost integer IEEE-754 `±Inf`/`NaN` handling (`aece4e44`):** Added standalone integer exception fixup pass and `embed_gather` exception table.

### Key Kernel & Speculative Decoding Optimizations
- **Phase 7 — `3D` MoE Mode-A Speculative Decoding (`41e4f2ca`, `bd921958`):** Ported Mode-A speculative decoding to `FormatId 10` grouped-route `3D` MoE with race-free OLMoE runtime dispatch and optimized `cap4` MoE Draft/Verify.
- **Stage A / Pass 1A / Pass 1B & Draft Pipeline (`532fcc70` → `b171c2ac`):**
  - Unified Pass 1A and Pass 1B into single-dispatch `33`-pair `CoopMat` wave with zero `SG >= 32` Fold global RMW and `1.00x` single-chunk Pass 1B scatter.
  - Added `128 B` Stage A per-half-block deep outlier masks and Pass 1A half-block/sub-window/token gating.
  - Restored balanced `(0+2)+(1+3)` Wave-0 Draft `BFP30` merge, `0`-barrier 1-wave/tile Draft streaming, `s_buffer_load_b512` loads, Draft Even/Odd ping-pong, and `14 KB` no-diff Verify ping-pong.
  - Implemented `4`-token Stage A workers, zero-GL2-flush indirect setup, Pass 1B sorted B-tile dedup + SMEM anchor prefetch, superblock-coalesced `s_act` LDS cache, and `0`-`bitCount` `0xE994A550` Pass 1A SWAR deposit.
  - Scaled `Split-K` partials to `128 MiB` with `256`-row chunk fallback and CU-aware `deep_slices = 4..16` across `2D` and `3D` MoE.
  - Zero `stream_sync_calls`, zero `scratch_unpack_launches`, and zero PyTorch/ROCm libraries loaded at BitLock runtime.

---

## 2. Full Evolution From `origin/main` (`3941f7ee` → `b53d50a9`, 79 Commits)

### Waves `1.8`–`1.16` — Next-Gen Lossless `BF16` Pure-Integer Foundation (`71bf5aaf` → `e84e7684`)
- Introduced the pure-integer next-gen lossless `BF16` Vulkan codec, runtime, initial `27` shaders, and `682 → 709` Lean `4.35.0` proofs (`71bf5aaf`, `6aa5d6ba`, `d3de3681`, `4383422a`).
- Added sibling row-stacking, batched `lm_head` `ExactFunnel`, Mode-A column-shift gate, and Core-`1.3` fallbacks (`bae6b100`).
- Added `3`-burst GEMVs, modular Verify split (`max_vgprs = 72`), Wald-EMA speculative ladder, and `2`-stage `<= 256` argmax (`eaac5710`).
- Added `Path B` `Buf2` Tail-CSR, `4x`-Horner-RMW `CoopMat`, `4x`-burst epilogue, `32`-octave fixed-anchor `i64` CSR epilogue, coalesced `partials_buf` + transposed `output_buf`, and default `G=2` / `K<=7` with `next_blk` prefetch and `subgroupShuffle` CSR (`a2c1c2f8` → `e84e7684`).

### Wave `1.28` / Spec 04 — `BitNest-1R` ColPacked Twin-Tree & `MatroidProphet` (`fc1b0948` → `6ed52585`)
- Wired `BitNest-1R` ColPacked Twin-Tree end-to-end (`0 / 192` flips on `Qwen3-8B`, `11.99 GB <= 12 GB`: `fc1b0948`, `4b54359d`, `b63af8dc`).
- Added Lean `4.35.0` `FlashProve` ceiling norm wrapper (`6d2d0d68`, `719` theorems), `isqrt_ceil_u128` dedup (`d9e30cc9`), and Theorems `8–10` (`a40c5c68`, `1cf33f34`, `74e5d759`).
- Added `k15` Wald-EMA ladder, offline `MatroidProphet` `tau_table` & pure-integer margin gate, `2`-stage top-`2` argmax, pure linear `k7/k15` chains (`0` fork slots, `0` KV compaction), and decoupled cold-tile + `16`-row/WG `VGPR=48` hot Pass-2 epilogue (`9cc0610c` → `8f8df2c9`).
- Coalesced Draft GEMV `5/6/7`-load clauses, switched escape MAC to `1`-cycle `OpSDot`, and implemented `2`-lane/half-row transposed Verify decode (`16x` fewer DPP scans: `0caad4eb` → `6ed52585`).

### `FormatId 10` `SubtractiveSevenOctave` Promotion, Slices `0–6` & `Phase 7` (`f277a5e5` → `41e4f2ca`)
- Promoted **`FormatId 10` `SubtractiveSevenOctave`** strict `3`-pass Karatsuba codec, shaders, runtime, and Lean proofs (`f277a5e5`, `f41176a6`).
- **Slices `0–4` (`ba42955f` → `21b12cf6`):** Split `oracle_tests`, added mechanical `FormatId 10` audit gates, dedicated codec headers (eliminating hijacked fields), fixed `Conv1d` lowering order, fixed zero-sum `StickyAccI64` poison bug, split `N=1` Draft Mode-0 fast shader from multimode/ragged boundary shader, added dedicated Stage-A shader, fused inline `462`-octave multi-pair in Pass 1A/1B, removed indirect/mid-Verify barriers, and enabled `N=1` concurrent siblings.
- **Slices `5A–5C` (`ea333186` → `cff59e11`):** Added grouped-route `3D` MoE `CoopMat` shaders and race-free OLMoE dispatch, standalone integer IEEE-754 `±Inf`/`NaN` fixup pass, subgroup-agnostic `Tier B` (`OpSDot`) & `Tier C` (Core-`1.3` SWAR) shaders, and dynamic `SpecId 0..5` `Tier A` `CoopMat` across `2D` and `3D` MoE (`SG ∈ {16, 32, 64}`).
- **Speed Tranches `S1–S6` & `Slice 6A-1..7` / `6B` (`532fcc70` → `b171c2ac`):** Eliminated Draft LDS escape overhead, coalesced Quad-SWAR preloads, added CU-aware `deep_slices = 4..16`, `0`-barrier 1-wave/tile Draft streaming, `0`-`bitCount` `0xE994A550` Pass 1A SWAR deposit (+ Lean Thm `12b`, `740` theorems), `s_buffer_load_b512` Draft, `128 B` Stage A outlier masks, unified `33`-pair `CoopMat` Pass 1A/1B, `14 KB` no-diff Verify ping-pong, and Pass 1B clause gather.
- **Phase 7 (`41e4f2ca`):** Ported Mode-A speculative decoding to `FormatId 10` `3D` MoE and optimized `cap4` MoE Draft/Verify (checkpointed `OLMoE 113.94`, `TinyLlama 156.82`, `Qwen3-8B 43.33 / 39.58 tok/s` prior to unified harness consolidation).

### Cleanup, Directory Consolidation & `v0.4.5-bf16-nextgen` (`dfd403c9` → `13d163d5`)
- Organized `unwired/` modules and dead-code cleanup (`dfd403c9`, `27e0ba35`, `48fcfc3f`).
- Moved active next-gen BF16 shaders under `gpu_vulkan/next_gen/bf16/`, retired `3` MoE `subfmt 32` shaders, enabled flag-free `BF16 → FormatId 10` auto-routing (`cfd392de`), and locked `v0.4.5-bf16-nextgen` (`13d163d5`).

### `v0.5.0` — Native Offline Server, Browser UI, Quantize Page & KV Disk Cache (`b53d50a9`)
- Detailed below in **Section 3**.

---

## 3. Native Offline OpenAI-Compatible Server (`bitlock --serve`)

Added **`16,793` insertions** across `24` non-vendor files (`b53d50a9`), implementing [`PLAN_NATIVE_SERVER.md`](PLAN_NATIVE_SERVER.md) end-to-end with zero Python or Node/npm dependencies.

### Core Server Modules (`engine/src/serve/` & `engine/src/cli/`)
| File | Lines | Purpose |
| :--- | :---: | :--- |
| `engine/src/serve/http.rs` | 626 | Minimal HTTP/1.1 parser & SSE streaming writer (Content-Length, chunked body, query params, Bearer auth, CORS `OPTIONS`). |
| `engine/src/serve/openai_api.rs` | 2,049 | OpenAI-compatible router & `ServeEngine` trait, SSE streaming, tool/think splitting, stop-sequence lookahead, context-overflow `400 context_length_exceeded`. |
| `engine/src/serve/model_metadata.rs` | 1,283 | Drop-in `.safetensors` inspection: `native_dtype`, generation defaults (`temperature`/`top_p`/`top_k`/`min_p`/`eos` + `sources`), multimodal flags, KV bytes/token (pure integer), and `extract_native_effort_levels` (`.safetensors` `__metadata__` → `tokenizer_config.json` → `config.json` → Jinja literals). |
| `engine/src/serve/tokenizer.rs` | 835 | Pre-vendored pure-Rust `tokenizers 1.0.0` + `minijinja 3.1.0` + `minijinja-contrib 3.1.0` with `ChatTemplateOptions::reasoning_effort` pass-through. |
| `engine/src/serve/tool_parser.rs` | 481 | Streaming `<think>` block splitter (suppressible when reasoning is disabled), Qwen/JSON tool-call parser, UTF-8-safe stop-sequence lookahead. |
| `engine/src/serve/kv_disk_cache.rs` | 2,840 | Persistent LRU KV disk checkpoint manager (`CRC32C` verified, parallel chunked restore defaulting to `5` threads, `max_slots = 8`, `min_tokens = 4096`, `same_chat_tokens()` overwrite-in-place, OS-universal paths). |
| `engine/src/serve/ui.html` | 2,936 | Single-file offline web UI embedded directly via `include_str!("ui.html")` (`engine/src/serve/mod.rs:29`). |
| `engine/src/cli/commands_serve.rs` | 2,113 | Live `BitLockServeEngine` wrapping `Lsi4ModelRunner`, VRAM-aware auto KV cache sizing, `PersistedDiskCachePrefs` (`serve_defaults.json`), `QuantizeJobManager` background subprocess runner, dynamic `quant_options_snapshot()`. |
| `engine/src/cli/commands_update.rs` | 513 | Source-universal `bitlock --update` command (`--check`, `--yes`) to refresh vendored pure-Rust crates from crates.io and rebuild `--offline`. |

### Pre-Vendored Offline Dependencies
- Vendored pure-Rust crates under `engine/vendor/` (`132M`, zero C/C++ crates) wired through `engine/.cargo/config.toml` and `engine/build.rs`. Normal builds stay `100% --offline`; only `bitlock --update` accesses crates.io.
- Updated `NOTICE` and `engine/src/cli/commands_emit_configs.rs` (`--native-serve` emits OpenCode configs pointing at `bitlock --serve`).

### HTTP & OpenAI-Compatible API Surface
- **OpenAI API:** `GET /v1/models`, `GET /v1/models/{id}`, `POST /v1/chat/completions` (non-stream + SSE stream), `POST /v1/completions`, `OPTIONS *` (CORS).
- **Server / UI Control:** `GET /`, `GET /index.html`, `GET /health`, `GET /api/status` (lock-free), `GET /api/models`, `POST /api/load`, `POST /api/unload`, `POST /api/stop` (lock-free `AtomicBool` in-place turn cancel without exiting).
- **Disk Cache Config:** `GET /api/ckpt-config`, `POST /api/ckpt-config` — atomically persists server-wide defaults (`default_enabled`, `max_slots`, `ckpt_dir`) to OS config dir `bitlock/serve_defaults.json` so external harnesses (e.g., OpenCode) inherit UI defaults across restarts.
- **Model Directories & Quantize Jobs:** `GET /api/model-dirs`, `POST /api/model-dirs`, `GET /api/quant-options`, `POST /api/quantize`, `GET /api/quantize/status`, `POST /api/quantize/cancel`.

### New CLI Flags (`bitlock --serve` & `bitlock --update`)
- **Serving:** `--serve`, `--host <addr>` (`127.0.0.1`), `--port <N>` (`8096`), `--lan` (`0.0.0.0`, prints LAN URL, no API key required), `--model <dir>`, `--models-dir <dir>` (repeatable), `--max-seq-len <N>` (defaults to `min(model_max, align_down_128(leftover_vram / kv_bytes_per_token))`), `--kv-dtype auto|bf16|fp16|fp32`, `--backend auto|vulkan|hip`, `--ckpt-dir <dir>`, `--max-slots <N>` (`8`), `--min-tokens <N>` (`4096`), `--restore-threads <N>` (`5`), `--verify-restore[=bool]` / `--no-verify-restore` (`true`), `--api-key <key>` (optional Bearer auth), `--open`, `--report-out <path>`.
- **Updating:** `--update`, `--check` (dry-run table), `--yes` (skip `[y/N]` confirmation).
- **Version bump:** Updated `engine/Cargo.toml`, `engine/Cargo.lock`, `engine/src/cli/args.rs`, and `README.md` to **`0.5.0`** (fixing stale `0.3.0` CLI banner).

### Embedded Browser UI (`ui.html` v3)
- **Minimal Text-Only Landing Page:** Centered brand + `drive:.../dir` model picker + `+` multi-directory bar + pure-text options (`New Chat`, `Previous Chats`, `Quantize`) with zero borders/bubbles at rest and cursor-lit `1px` top/bottom tile lines (`78px` radial glow tracking `--mx`/`--my` on hover; `:focus-visible` keyboard support). Fixed relative path display (`test_models` instead of `test_models:/`).
- **Dynamic Quantize Page:**
  - Scans source directory and excludes already BitLock-quantized checkpoints (`is_next_gen_quantized_checkpoint`).
  - Enumerates Output Data Types dynamically from `CANONICAL_DTYPE_FLAG_BITS` (`--enable-dtypes` / `--disable-dtypes`).
  - Enumerates Codec Formats dynamically from `FormatId::from_u32(0..=64)`, ordered by **target dtype then alphabetical `label`** (`bf16` → `fp16` → `fp32` → `fp8` → `int8` → `nvfp4`), preselecting the repo-default codec per input dtype with a `REC` badge.
  - Inline **yellow `!` warning triangle** directly to the right of `OUTPUT DATA TYPES` with full hover/focus warning tooltip (zero subtitle clutter below the header).
  - Quantization modes (`Compact mode`, `Bitwise strict`, `Roofline passthrough gate`), explainer bullets, and highlighted input-dtype recommendation rows.
  - Spawns real `current_exe() quantize-model` subprocess with live log tailing and cancel.
- **Chat Shell (Modern Flat v3):**
  - Single `48px` header, flat collapsible model-grouped sidebar (vertical collapse/expand per model, empty untouched models hidden, auto-hides on resize `<= 860px`, mobile status dot).
  - Centered `720px` overlapping message lane with dynamic borderless bubbles, unified rounded composer pill, morphing Send/Stop button, SVG `✦ Think` native reasoning/effort selector (pulled directly from checkpoint metadata), and `Cache` toggle with `1.5s` hover tooltip above the pill.
  - Live **`KV Cache: <used>/<cap>K`** header indicator (exact tokens & KV dtype on hover, amber `>= 80%`, red `>= 95%`).
  - **Branching** strictly off the latest completed assistant reply (`1` button across multi-turn chats). Branched chats start with `diskCache: false`; enabling warns with a **Cancel / Proceed** overwrite modal **only** when an ancestor had disk cache enabled.
  - **OLED Full Black Mode** (`#000000` canvas, panels, sidebar, drawer, composer) with pure-integer RGB lerp **`White ↔ Gray` slider**.
  - Settings drawer with custom pill switches, spinner-free inputs, single-line `KV VRAM` estimate (pure integer math), and persistent disk cache defaults.
- **OS-Agnostic Fixes:** Fixed Windows `std::fs::rename` overwrite handling in `PersistedDiskCachePrefs::save_to()` (`commands_serve.rs`) and replaced Linux-only `/dev/shm` unit-test path in `kv_disk_cache.rs` with `std::env::temp_dir()`.

---

## 4. Verified Benchmarks & Parity (`gfx1201` R9700, Mesa `RADV` Vulkan `1.4.363`)

### Fresh `256`-Token Shared-Question Run (Zero Env Vars, Freshly Quantized)
Measured with plain `bitlock quantize-model --accuracy-mode compact --max-memory 32G` (`--fp4=true` on `NVFP4`) and plain `bitlock model-bench --backend vulkan --graph --gen-tokens 256 --iters 3 --max-seq-len 1024` asking every model the exact same question. **`FormatId 10` does better on longer prompts/responses** because Mode-A speculative burst ramps dynamically up to **`N = 16` (`K = 15`)** (`N = 8` on `>= 32`-expert MoE): **`Qwen3-8B` jumped from `27.46 tok/s` (`13t / 32t`) to `35.78 tok/s` (`1.18x` faster than `HF + PyTorch ROCm`!)**, and **every `BF16` model beats both `HF + PyTorch ROCm` and unquantized VK Native**. Full decoded model responses live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md#captured-model-responses-bitlock-vulkan-graph-256t-run).

| Model (`Dtype`) | Disk (`Saved %`) | **BitLock `256t` Graph** | VK Native `256t` | `HF + ROCm` Eager (`256t`) | vs. `HF` / vs. `VK Nat` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-8B`** (`BF16`, `FormatId 10`) | `-27.1%` | **`35.78 tok/s`** | `12.82 tok/s` | `30.38 tok/s` | **`1.18x` / `2.79x`** |
| **`OLMoE-1B-7B`** (`BF16`, `FormatId 10`) | `-28.1%` | **`115.25 tok/s`** | `31.09 tok/s` | `63.33 tok/s` | **`1.82x` / `3.71x`** |
| **`TinyLlama-1.1B`** (`BF16`, `FormatId 10`*) | `-27.5%` | **`142.68 tok/s`** | `70.23 tok/s` | `122.46 tok/s` | **`1.17x` / `2.03x`** |
| **`Pythia-410M`** (`FP16`) | `-7.1%` | **`134.44 tok/s`** | `84.16 tok/s` | `163.44 tok/s` | `0.82x` / **`1.60x`** |
| **`TinyLlama-1.1B`** (`FP32`) | `-12.6%` | **`62.91 tok/s`** | `31.99 tok/s` | *Anomaly (`0.35`)* | `—` / **`1.97x`** |
| **`TinyLlama-1.1B`** (`FP8 E4M3`) | `-10.3%` | **`126.11 tok/s`** | `105.88 tok/s` | *Unpacked raw* | `—` / **`1.19x`** |
| **`TinyLlama-1.1B`** (`W8A8 INT8`) | `-5.9%` | **`116.49 tok/s`** | `89.94 tok/s` | *Missing dep* | `—` / **`1.30x`** |
| **`TinyLlama-1.1B`** (`GPTQ INT4`) | `-9.4%` | **`139.93 tok/s`** | `87.04 tok/s` | *Unsupported* | `—` / **`1.61x`** |
| **`TinyLlama-1.1B`** (`NVFP4`, `--fp4=true`) | `-9.0%` | **`161.24 tok/s`** | `103.18 tok/s` | *Unsupported* | `—` / **`1.56x`** |

*(<sup>*</sup> Chat-formatted prompt so `TinyLlama-1.1B BF16` generates a full `256`-token reply instead of `</s>` at token `1`. All `9/9` matched VK Native `0/16` in `model-bench` and `0/192` in the standard suite below.)*

### Standard Suite (`32t` Short-Window Decode, `v0.4.0 → v0.5.1` Comparison)
Measured via unified `Lsi4ModelRunner` (`reps = 3`, `128`-token prefill `TTFT`, `3` prompts × `64` tokens = `192` tokens, `0` teacher-forced eval; verbatim from [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)). Every quantized model improved sharply over `v0.4.0-bf16-e2e-verified` (`Qwen3-8B` `23.70 → 27.46`, `OLMoE` `113.38 → 125.12`, `TinyLlama BF16` `131.37 → 151.12`, `FP8` `117.39 → 139.85`, `INT8` `109.95 → 127.34`, `GPTQ` `130.12 → 158.95`, `NVFP4` `149.28 → 186.55`).

### Decode Throughput & Disk Savings
| Model (`Dtype`) | Disk (`Saved %`) | BitLock Vulkan `Eager / Graph` (`No-Spec`) | VK Native `Eager / Graph` | `HF + ROCm` `Eager / Graph` | `E / G` vs. `HF` | Flips vs. VK Nat |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-8B`** (`BF16`, `FormatId 10`) | `16.38 → 11.94 GB` (`-27.1%`) | **`13.80 / 27.46`** (`14.92`) | `13.01 / 13.05` | `31.11 / 31.08` | `0.88x / 0.88x` | **`0 / 192`** |
| **`OLMoE-1B-7B`** (`BF16`, `64` exp, `FormatId 10`) | `13.84 → 9.95 GB` (`-28.1%`) | **`66.98 / 125.12`** (`94.09`) | `30.92 / 32.25` | `66.72 / N/A` | **`1.88x / —`** | **`0 / 192`** |
| **`TinyLlama-1.1B`** (`BF16`, `FormatId 10`) | `2.20 → 1.60 GB` (`-27.5%`) | `66.19` / **`151.12`** (`90.00`) | `74.44 / 75.07` | `130.37 / 135.63` | **`1.16x / 1.11x`** | **`0 / 192`** |
| **`Pythia-410M`** (`FP16`) | `911 → 846 MB` (`-7.1%`) | **`232.36 / 238.61`** | `114.74 / 116.34` | `171.95 / 259.23` | **`1.39x`** / `0.92x` | **`0 / 192`** |
| **`TinyLlama-1.1B`** (`FP32`) | `4.40 → 3.85 GB` (`-12.6%`) | **`71.85 / 72.70`** | `34.19 / 34.40` | `39.41 / 40.53` | **`1.84x / 1.79x`** | **`0 / 192`** |
| **`TinyLlama-1.1B`** (`FP8 E4M3`) | `1.23 → 1.10 GB` (`-10.3%`) | **`137.60 / 139.85`** | `114.44 / 115.94` | `89.39 / 118.11` | **`1.56x / 1.18x`** | **`0 / 192`** |
| **`TinyLlama-1.1B`** (`W8A8 INT8`) | `1.23 → 1.16 GB` (`-5.9%`) | **`125.99 / 127.34`** | `95.93 / 97.23` | `50.22 / 75.86` | **`2.54x / 1.68x`** | **`0 / 192`** |
| **`TinyLlama-1.1B`** (`GPTQ INT4`) | `768 → 696 MB` (`-9.4%`) | **`156.03 / 158.95`** | `93.76 / 94.45` | *Unsupported* | — | **`0 / 192`** |
| **`TinyLlama-1.1B`** (`NVFP4`, `--fp4=true`) | `807 → 735 MB` (`-9.0%`) | **`183.45 / 186.55`** | `112.54 / 113.32` | *Unsupported* | — | **`0 / 192`** |

### Prefill (`TTFT @ 128 Tokens`) & Parity
| Model (`Dtype`) | `TTFT` BitLock vs. VK Native | `TTFT` `HF + ROCm` | Flips vs. VK Native | Flips vs. `HF + ROCm` |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen3-8B`** (`BF16`, `FormatId 10`) | **`1,005.58 ms`** vs. `3,397.83 ms` (`3.38x`) | `46.53 ms` | **`0 / 192`** | **`0 / 192`** |
| **`OLMoE-1B-7B`** (`BF16`, `FormatId 10`) | **`300.58 ms`** vs. `2,431.58 ms` (`8.09x`) | `50.25 ms` | **`0 / 192`** | `29 / 151` *(FP32 drift)* |
| **`TinyLlama-1.1B`** (`BF16`, `FormatId 10`) | **`149.75 ms`** vs. `539.78 ms` (`3.60x`) | `13.46 ms` | **`0 / 192`** | `54 / 157` *(FP32 drift)* |
| **`Pythia-410M`** (`FP16`) | **`33.52 ms`** vs. `35.80 ms` (`1.07x`) | `6.52 ms` | **`0 / 192`** | **`0 / 192`** |
| **`TinyLlama-1.1B`** (`FP32`) | `4,043.29 ms` vs. `3,805.02 ms` | `37.50 ms` | **`0 / 192`** | **`0 / 192`** |
| **`TinyLlama-1.1B`** (`FP8 E4M3`) | **`715.96 ms`** vs. `837.78 ms` (`1.17x`) | `11.79 ms` | **`0 / 192`** | `31 / 177` *(FP32 drift)* |
| **`TinyLlama-1.1B`** (`W8A8 INT8`) | `474.48 ms` vs. `466.47 ms` | `26.92 ms` | **`0 / 192`** | `33 / 160` *(FP32 drift)* |
| **`TinyLlama-1.1B`** (`GPTQ INT4`) | **`675.76 ms`** vs. `1,371.75 ms` (`2.03x`) | — | **`0 / 192`** | `74 / 155` *(FP32 drift)* |
| **`TinyLlama-1.1B`** (`NVFP4`, `--fp4=true`) | **`569.27 ms`** vs. `578.83 ms` (`1.02x`) | — | **`0 / 192`** | `50 / 147` *(FP32 drift)* |

---

## 5. Lean `4.35.0` Formal Verification Suite

**`742` audited theorems** (`184` Primary + `558` Supporting across `23` modules; `Init`-only, `0 sorryAx`, `leanchecker --fresh: 0`). New proof modules added since `v0.4.0`:
- `NextGenSubtractiveSevenOctaveSpec.lean`
- `NextGenSubtractiveRadix128.lean`
- `NextGenCenteredRadix128Karatsuba.lean`
- `NextGenBitNest1RKaratsuba.lean`
- `NextGenChainedPopcountAndBlockCauchySchwarz.lean`
- `NextGenBilinearGaugeAndModalCodecs.lean`
- `NextGenCrossRatioObstruction.lean`
- `NextGenRank3CeilingAndCrtWall.lean`
- `NextGenHardWalls.lean`
- `NextGenLosslessOperational.lean`

Includes Theorem 12b (`0`-`bitCount` `0xE994A550` SWAR deposit proof) and extended Theorems 7, 10, 11 (`7968211b`).

---

## 6. Verification Gates Passed

- **Math-hazard static sweep (`scripts/audit_math_hazards.py`):** `0` `[UNLOCKED_VULKAN]`, `0` `[UNLOCKED_RUST]`.
- **Vulkan SPIR-V `1.6` audits:** `268` legacy `.spv` (`0` orphans/missing) + `58 / 58` `next_gen/bf16/` `0 OpTypeFloat` shaders (`0` spills, `0` divs, `0` int64).
- **`bitlock gpu-verify --backend vulkan`:** `all_checks_passed = true`.
- **Unified `Lsi4ModelRunner` (`9 / 9` models):** `0 / 192` flips & `0` ties vs. VK Native (`Eager` & `Graph`).
- **Native Server & UI unit tests (`cargo test --release --offline --lib -- serve:: cli::commands_serve --skip backends::cpu`):** **`30 / 30`** passed (`0.48s`).
- **Release check (`cargo check --release --offline --bin bitlock`, `RUSTFLAGS="-D warnings"`):** passed (`10.17s`).
- **Inline JS syntax (`node --check`):** passed.
- **Full live API & headless Firefox Marionette E2E suite:**
  - All HTTP/OpenAI routes (`OPTIONS`, `/health`, `/`, `/index.html`, `/api/status`, `/api/models`, `/v1/models`, `/v1/models/<id>`, `404`, `/api/ckpt-config` roundtrip + restore, `/api/model-dirs` + invalid `400`, `/api/quant-options` across dtypes + `/mnt/models` exclusion, `/api/quantize` invalid `400`, `/api/quantize/status`, `/api/quantize/cancel`, `/api/load`, non-stream & SSE `/v1/chat/completions`, `/v1/completions`, `/api/stop`, `/api/unload`).
  - All UI flows: Landing idle/cursor-lit glow/add-dir, Quantize inline yellow warning icon + hover tooltip + sorted disabled codecs + `REC` badge + explainers, live 2-turn streaming + `KV Cache: 0/2K → 31/2K → 65/2K`, branching (`1` button across `2` turns, Case A/B overwrite modal Cancel/Proceed), `1.5s` disk cache hover tooltip, vertical sidebar collapse/expand, Settings OLED slider (`#f4f4f4 → #7a7a7a`) + `KV VRAM` readout, mobile `390×844` resize auto-hide, home brand navigation, **`0` uncaught JS errors**.

---

## 7. Known Gaps & Behavioral Notes

- **Individual `FormatId` overrides in Quantize UI:** `quantize-model` does not yet expose CLI flags to select arbitrary individual `FormatId`s (it auto-selects the canonical format per input dtype). All `CODEC FORMATS` checkboxes are intentionally **disabled** (`selectable: false`) with honest tooltips, while the auto-selected recommended format stays checked with its `REC` badge. Output Data Types (`--enable-dtypes` / `--disable-dtypes`) and Quantization Modes are fully live.
- **Quantized KV cache (`fp8`, `int8`, `int4`):** Roadmap `#3`; currently rejected by `--kv-dtype` (only native `bf16`, `fp16`, `fp32`).
- **`Qwen3-8B` `FormatId 10` short-window vs. long-window:** On short `13t / 32t` prompts decode is `27.46 tok/s` (`0.88x` vs. `HF 31.08`), whereas on longer `43t / 256t` generations speculative burst ramps to `N = 16` and reaches **`35.78 tok/s` (`1.18x` faster than `HF 30.38`!)**. `TTFT @ 128` on `FormatId 10` is `1,005.58 ms` vs. `46.53 ms` `HF + ROCm` (still `3.38x` faster than VK Native).
- **`TinyLlama-1.1B` `NextGen` eager mode:** Allocates/records a command buffer per token (`66.19 < 74.44 tok/s` VK Native); Graph mode hits `151.12 tok/s` (`1.11x` vs. `HF + ROCm`).
- **Frozen `gpu_amd/rdna4/` HIP backend:** `26` frozen findings tracked in [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) (`119/119` Wave32 `.hsaco` static audit passes).
- **Pre-existing non-server Rust test status (per `docs/BENCHMARKS.md`):** `next_gen`: `78/78`, `exhaustive_parity`: `13/13`, `cli_and_abi_integration`: `7/7`, `tcas_v3_codec_parity`: `21/22`, `v03_streaming_packager`: `16/21`, full `--lib --skip backends::cpu`: `175/184`.
- **Untracked / Not in `v0.5.0`:** Stochastic speculative decode (`PLAN_STOCHASTIC_SPEC_DECODE.md`) remains design-only (`[NOT STARTED]`).

---

## 8. Quick Start (`v0.5.0`, Build From Source)

```bash
# Build offline (uses pre-vendored pure-Rust crates in engine/vendor/)
cargo build --manifest-path engine/Cargo.toml --release --offline --bin bitlock

# Start native server + browser UI (desktop)
LSI4_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" \
  ./engine/target/release/bitlock --serve \
  --models-dir ./models --port 8096 --open

# Or expose on home LAN / phone (no API key required)
LSI4_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" \
  ./engine/target/release/bitlock --serve \
  --models-dir ./models --lan --port 8096

# Check/update pre-vendored tokenizer & template crates (only command requiring internet)
./engine/target/release/bitlock --update --check
```

See [`docs/CLI_AND_SERVING.md`](docs/CLI_AND_SERVING.md) for the complete flag and API reference, and [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for reproduction methodology.

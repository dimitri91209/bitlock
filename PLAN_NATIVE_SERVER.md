# Plan — Native Rust OpenAI Server (`bitlock --serve`), Pre-Vendored `tokenizers`/`minijinja`, `bitlock --update` & Browser UI

**Status:** `[NOT STARTED]` — Confirmed spec ready for implementation (`0` repo files modified).  
**Base HEAD:** `13d163d` (`v0.4.5-bf16-nextgen`).  
**Companion Plan:** [`PLAN_STOCHASTIC_SPEC_DECODE.md`](PLAN_STOCHASTIC_SPEC_DECODE.md) (provides non-greedy `top_k` funnel + exact speculative rejection sampling on `BF16`).  
**Existing Repo Entrypoints:** `engine/Cargo.toml`, `engine/src/lib.rs`, `engine/src/cli/{mod.rs,args.rs,commands_emit_configs.rs}`, `engine/src/runtime/model_runner.rs` (`Lsi4ModelRunner`), `engine/src/next_gen_runtime/transformer_runner.rs` (`NextGenTransformerRunner`), `NOTICE`, `.agents/hooks/pre_tool_guard.py` (line `911` Cargo subcommand gate), `docs/CLI_AND_SERVING.md`, `README.md`.  
**External KV Checkpoint C++ Reference (read-only source only; do NOT read sibling `*.md`):**
- `/home/no/Desktop/ARGON-STRATA-NVFP4/Strata-gfx1201-nvfp4-native/include/strata/core/nvfp4_disk_ckpt.hpp`
- `/home/no/Desktop/ARGON-STRATA-NVFP4/Strata-gfx1201-nvfp4-native/src/core/nvfp4_disk_ckpt.cpp`
- `/home/no/Desktop/ARGON-STRATA-NVFP4/Strata-gfx1201-nvfp4-native/src/core/nvfp4_disk_ckpt_bridge.cpp`
**Approved Local Test Checkpoints (read-only):** `test_models/tinyllama_1_1b_bf16`, `test_models/pythia_410m_fp16`, `/mnt/models/Qwen--Qwen3-8B`, `/mnt/models/allenai--OLMoE-1B-7B-0924-Instruct`.

> [!IMPORTANT]
> **Confirmed Decisions (All Locked — Ready to Build):**
> 1. **Cargo vendor allowlist (`CONFIRMED`):** Pull & pre-vendor `tokenizers` (`default-features = false`, `features = ["fancy-regex"]`), `minijinja`, and `minijinja-contrib` (`pycompat`) once into `engine/vendor/` + `engine/.cargo/config.toml` + `NOTICE`. Normal builds stay **`100% --offline`**; **only `bitlock --update` ever needs internet**. No HTTP/async crates (`std::net::TcpListener` + existing `serde` / `serde_json`).
> 2. **Concurrent request policy (`CONFIRMED`):** **Queue** incoming generation requests behind a single runner lock. `POST /api/stop` uses a lock-free `AtomicBool` to **immediately stop the current turn in place** (keeps server & loaded model alive, never kills the process).
> 3. **CLI entrypoint (`CONFIRMED`):** **`bitlock --serve`** with configurable `--port <N>`, `--lan` (binds `0.0.0.0` for phone/LAN access and prints `http://<lan-ip>:<port>` on startup), and `--host <addr>`.
> 4. **KV disk cache (`Phase P4b`, `CONFIRMED`):** Ported from `Strata-gfx1201-nvfp4-native`'s `nvfp4_disk_ckpt.{hpp,cpp}` with `restore_threads = 5`, `max_slots = 8`, `min_tokens = 4096`, `verify_restore = true`, skipping mid-tool-loop disk writes (`is_completed_assistant_turn = true`), and **always overwriting the active conversation's slot in place** (no duplicate copies of the same chat).
> 5. **Remaining defaults (`CONFIRMED`):**
>    - **`--lan`:** Open on home LAN with **no API key required** (optional `--api-key` flag stays available if a user ever wants one).
>    - **Default `--ckpt-dir` (OS-universal, zero extra crates):** Linux/Termux `$XDG_CACHE_HOME/bitlock/kv_checkpoints` (fallback `$HOME/.cache/bitlock/kv_checkpoints`), macOS `$HOME/Library/Caches/bitlock/kv_checkpoints`, Windows `%LOCALAPPDATA%\bitlock\kv_checkpoints` (fallback `%USERPROFILE%\.cache\bitlock\kv_checkpoints`).

---

## Scope Separation
- **In Scope:** Default-bundled offline `tokenizers` + `minijinja`, `bitlock --update`, `bitlock --serve` (OpenAI API + SSE + tool calls + `--lan` phone access), embedded browser chat UI, model picker, `max_seq_len` reload, auto-filled defaults (`generation_config.json` + `.safetensors` `__metadata__` + `config.json`), multimodal capability badges, **multi-turn KV prefix reuse + Rust port of `nvfp4_disk_ckpt`**, and runtime parameter controls (wired to [`PLAN_STOCHASTIC_SPEC_DECODE.md`](PLAN_STOCHASTIC_SPEC_DECODE.md) for non-greedy sampling).
- **Out of Scope (Separate Future Phases):**
  - **KV-cache quantization (`FP8`/`INT8`/`INT4`):** Roadmap `#2` — UI dropdown displays active native dtype (`BF16`/`FP16`/`FP32`), quantized options disabled until dedicated shaders + Lean proofs land.
  - **Live multimodal execution** (vision/audio encoders, preprocessing, projectors) — Phase F detects and displays capability badges only.
  - **Multi-user continuous batching** — single runner lock with clean request queue + disconnect abort.
  - **Pre-existing follow-ups:** `NextGen` eager decode cmdbuf reuse, `BF16` `TTFT @ 128`, `gemv_prequant_vdot.comp` `FP8` chunk add.

---

## 1. Phase P1 — Pre-Vendored Dependencies, `NOTICE` & `bitlock --update`
- **`engine/Cargo.toml` + `engine/vendor/` + `engine/.cargo/config.toml` + `NOTICE`:**
  - Add `tokenizers` (`fancy-regex`), `minijinja`, `minijinja-contrib` (`pycompat`).
  - Run `cargo vendor` once into `engine/vendor/` and wire `[source.crates-io] replace-with = "vendored-sources"` in `engine/.cargo/config.toml`.
  - Add Apache-2.0 notices to `NOTICE`.
  - Expose compile-time versions of `bitlock`, `tokenizers`, and `minijinja` for `/api/status` and `bitlock --update`.
- **`engine/src/cli/commands_update.rs` (`bitlock --update`, source-universal across Linux/Windows/macOS/Android Termux):**
  1. Locate workspace root (`env!("CARGO_MANIFEST_DIR")` baked at compile time, fallback walking up from `current_exe` / cwd).
  2. Bypass vendored override for `cargo update --dry-run -p tokenizers -p minijinja -p minijinja-contrib` and print `package | current | latest` table (exit `0` if up to date).
  3. Prompt `Update these packages and rebuild? [y/N]:` (plus `--check` and `--yes` flags).
  4. On `y`, run SemVer-safe `cargo update -p ...`, refresh `engine/vendor/` via `cargo vendor`, and rebuild `cargo build --release --offline --manifest-path <engine>/Cargo.toml --bins`.
- **Gate:** `cargo build --manifest-path engine/Cargo.toml --release --offline --lib --bins` passes (`0` warnings, `0` C `onig`), and `bitlock --update --check` prints accurate versions.

---

## 2. Phase P2 — Universal Checkpoint Metadata, Tokenizer & Chat Templates
- **`engine/src/serve/model_metadata.rs`:**
  - Scan `--models-dir` (one or more dirs, plus optional `--model <dir>`).
  - Read `config.json`, `generation_config.json`, `tokenizer_config.json`, and `.safetensors` header `__metadata__` (zero full tensor reads):
    - Identity, disk size, quant format (`FormatId 10`, legacy BitLock, native dtypes).
    - `model_type`, `max_position_embeddings`, native KV dtype (`BF16`/`FP16`/`FP32`), pure-integer KV VRAM bytes/token calculator (`2 * layers * kv_heads * head_dim * dtype_bytes`).
    - Auto-filled defaults (`generation_config.json` → `.safetensors` `__metadata__` → `config.json` → safe defaults): `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `max_new_tokens`, `bos_token_id`, `eos_token_ids` (single int or array), `do_sample`.
    - Multimodal capability flags (`vision_tower` / `visual` / `image_token_id` / `mm_projector` / `audio_tower` / `audio_config` — display only).
    - Template flags (`chat_template` presence, `<think>` / tool-call markers).
- **`engine/src/serve/tokenizer.rs`:**
  - Load `tokenizer.json` via `tokenizers::Tokenizer::from_file` (handles BPE, Unigram/SentencePiece, WordPiece, full Unicode normalization, arbitrary regex pre-tokenizers, added tokens).
  - Incremental streaming UTF-8 decoder (buffers incomplete multi-byte UTF-8 across SSE tokens so no `` replacement chars emit).
  - Load `chat_template.jinja` or `tokenizer_config.json["chat_template"]` (string or named-template array) into `minijinja::Environment` with `minijinja-contrib` `pycompat` (`tojson`, `bos_token`, `eos_token`, `add_generation_prompt`, `tools`, `enable_thinking`), plus fallback OpenAI formatting for base models without templates (e.g., `Pythia-410M`).
- **Gate:** Unit tests matching HF Python `AutoTokenizer` encode/decode IDs & rendered chat prompts 1:1 on `TinyLlama`, `Pythia`, `Qwen3-8B`, and `OLMoE`.

---

## 3. Phase P3 — Runner Streaming Callback
- **`engine/src/runtime/model_runner.rs` & `engine/src/next_gen_runtime/transformer_runner.rs`:**
  - Add token-by-token streaming API on `Lsi4ModelRunner` (`FnMut(u32) -> bool`, returning `false` stops cleanly on disconnect or stop sequence).
  - Support multiple `eos_token_ids: &[u32]`.
  - Report `prefill_ms`, `decode_tok_s`, `prompt_tokens`, `completion_tokens`, `finish_reason` (`stop` | `length` | `abort`).
  - Route `temperature == 0` to existing fast greedy speculative path; route non-greedy requests to [`PLAN_STOCHASTIC_SPEC_DECODE.md`](PLAN_STOCHASTIC_SPEC_DECODE.md) once implemented.
- **Gate:** `0/192` flips comparing streamed vs. non-streamed greedy decode on `tinyllama_1_1b_bf16` and `qwen3_8b`.

---

## 4. Phase P4 — Native Rust HTTP/1.1 + SSE Server (`bitlock --serve`)
- **`engine/src/serve/{mod,http,openai_api,tool_parser}.rs` + `engine/src/cli/commands_serve.rs` + `engine/src/cli/{mod,args}.rs`:**
  - Pure `std::net::TcpListener` + bounded threads, `Content-Length`, SSE `text/event-stream`, CORS headers, OpenAI-format JSON errors, graceful `Ctrl+C` shutdown.
  - CLI flags: `--serve`, `--host`, `--port`, `--lan` (binds `0.0.0.0` + prints LAN URL for phone access), `--model`, `--models-dir`, `--max-seq-len`, `--kv-dtype`, `--ckpt-dir`, `--api-key` (optional bearer auth), `--open` (cross-OS: `xdg-open` / `open` / `cmd /C start`).
  - **Concurrency & responsive control:** **queue** generation requests behind a single GPU runner mutex + **lock-free `AtomicBool` cancel flag** so `GET /api/status`, `GET /health`, and `POST /api/stop` never block — `/api/stop` stops the current turn in place without killing the server.
  - **Request normalization & safety:**
    - Accept `content` as *either* plain string *or* array of parts (`[{"type":"text","text":"..."}]`).
    - Handle `"role": "developer"` (OpenAI SDKs), `"role": "tool"` (`tool_call_id`), and `assistant.tool_calls` cleanly before passing to `minijinja`.
    - Return OpenAI `400 context_length_exceeded` when `prompt_tokens >= max_seq_len` (no silent truncation/crash).
    - Default omitted `max_tokens` to `min(remaining_ctx, model_default_max_new_tokens)`.
  - **Streaming output framing:**
    - Partial stop-sequence lookahead buffer (hold back suffixes that could complete any stop string before emitting SSE chunks).
    - `<think>...</think>` splitter emitting `reasoning_content` separately from `content` (and stripping/skipping when `enable_thinking == false`).
    - Modular **incoming tool-call parsers** per template family (e.g., Qwen3 `<tool_call>{...}</tool_call>`, JSON-block fallback) emitting OpenAI `delta.tool_calls` and `finish_reason: "tool_calls"`.
  - Endpoints:
    - `GET /health`
    - `GET /v1/models` and `GET /v1/models/{id}`
    - `POST /v1/chat/completions` (streaming SSE + non-streaming, `messages`, `tools`, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `max_tokens`, `stop`, `seed`, `stream`, `stream_options.include_usage`)
    - `POST /v1/completions` (streaming SSE + non-streaming)
    - `GET /api/models` (rich metadata, multimodal badges, defaults)
    - `GET /api/status` (active model, `max_seq_len`, active/supported KV dtypes, VRAM estimate, `bitlock`/`tokenizers`/`minijinja` versions, telemetry)
    - `POST /api/load` (hot-swap model, `max_seq_len`, `kv_dtype`, graph/spec toggle — drops old runner first to free VRAM)
    - `POST /api/stop` (sets `AtomicBool` cancel flag immediately without locking runner)
    - `GET /` (embedded browser UI)
- **`engine/src/serve/kv_disk_cache.rs` (Phase P4b — Rust Port of `nvfp4_disk_ckpt` `[Ask User to Confirm Knobs Before Coding]`):**
  - Ported cleanly to pure Rust from the user's custom **`Strata-gfx1201-nvfp4-native`** implementation (`include/strata/core/nvfp4_disk_ckpt.hpp`, `src/core/nvfp4_disk_ckpt.cpp`, `src/core/nvfp4_disk_ckpt_bridge.cpp`), **parameterized for arbitrary BitLock models** (no stock `Strata` monolithic `BLKSESS` format).
  - **3-file append-only slot layout (`<ckpt-dir>/<slot_id>/`):**
    - `tokens.bin` — committed `u32` token IDs (Tier-3 prefix index loaded into RAM on `scan()`).
    - `kv_stream.bin` — **append-only canonical linear per-token stream** `[0..L)` independent of VRAM/host split or `max_seq_len`.
    - `images.bin` *(optional)* — `CkptImgSpan { cell, n_tok, hash }` for future multimodal prefix matching.
    - `state.bin.tmp` → atomic rename **`state.bin`** — committed *only after* delta bytes are durable, so a crash mid-turn leaves the previous turn's `state.bin` valid. Contains little-endian field-by-field header (`BITLOCKK` magic, `version`, `model_hash`, `rope_hash` + RoPE params, `kv_dtype`, `num_layers`, `num_kv_heads`, `head_dim`, `tok_record_bytes`, `committed_len`, `next_tok`, `tok_crc32c`, `kv_crc32c`, `state_crc32c`, `header_crc32c`).
  - **Edits vs. C++ original:**
    - Replace hardcoded `Qwen3.8-Flash-Next` geometry (`13` caches, `320 B` KV, `64 B` block-K = `9,152 B/tok`) with **model-derived geometry** `(num_layers, num_kv_heads, head_dim, kv_dtype_bytes)` stored in header (reserve optional `k_scale`/`v_scale` slot for Phase G quantized KV).
    - Drop `GDN` recurrent state, `QSA` `block_k`, `MTP` ring/vocab, and `conv_swapped_bits` (not present in BitLock's dense/MoE attention models).
    - Implement `CkptKvAccess` (`gather_range` / `scatter_range` bulk contiguous transfers + `ok()` sticky error latch) directly over `Lsi4ModelRunner` / `NextGenTransformerRunner` Vulkan KV buffers.
  - **Key features preserved:**
    - **Incremental delta append (`save_delta`):** appends only `[prev_len .. new_len)` instead of rewriting the full conversation.
    - **Background async worker (`schedule_persist`):** snapshots delta on caller thread, commits durably off-thread, drains cleanly on `Ctrl+C`/shutdown.
    - **End-of-turn persistence guard (`is_completed_assistant_turn`):** skips intermediate disk writes during open `<think>` or multi-step OpenCode tool loops; persists once at clean turn end.
    - **CoW slot fork (`fork_from`):** `copy_file_range` on Linux (portable buffered copy fallback on Windows/macOS/Android) for branching conversations.
    - **Multi-threaded bulk restore** + optional `verify_restore` re-gather CRC32C check (`CRC32C` Castagnoli: runtime-dispatched SSE4.2 HW on `x86_64` + table fallback everywhere else).
    - **Bounded LRU slot pool (`evict_to_max_slots`)** + `find_best_prefix` + `decide_prefix_resume` (`kNone` / `kPrefillTail` / `kReuseSavedNext` / `kResampleFromHidden` — never double-step token `M - 1`).
    - **Cross-OS portability:** `std::fs` + `#[cfg(unix)]` `read_at`/`copy_file_range` with Windows/macOS/Android fallbacks (`0` Linux-only assumptions).
  - **All knobs confirmed** (see top box: OS-universal `--ckpt-dir`, `restore_threads = 5`, `max_slots = 8`, `min_tokens = 4096`, `verify_restore = true`, `is_completed_assistant_turn = true`, **always overwrite active conversation's slot in place**).
- **`engine/src/cli/commands_emit_configs.rs`:** optional `--native-serve` flag pointing OpenCode at `bitlock --serve` (`http://<host>:<port>/v1`) instead of Python `transformers serve`.
- **Gate:** Integration test over `127.0.0.1:0` verifying all endpoints, content-array/`developer`/`tool` normalization, context-overflow `400`, stop-sequence lookahead, `<think>` splitting, tool-call parsing, SSE streaming, model reload, lock-free `/api/stop`, and clean disconnect abort.

---

## 5. Phase P5 — Embedded Browser Chat UI
- **`engine/src/serve/ui.html` (`include_str!`, zero npm/node build step, works offline):**
  - Model dropdown, `Load`/`Unload` button, live VRAM estimate for selected `max_seq_len`, live `tok/s` + `TTFT` + backend badge.
  - Capability badges (`Text`, `Vision` / `Audio` if detected — clearly marked display-only until encoder phase, `Thinking` / `Tools` template support, quant format & disk saved).
  - Settings drawer: `max_seq_len` control, KV cache quant dropdown (native `BF16`/`FP16`/`FP32` live; `FP8`/`INT8`/`INT4` disabled / Roadmap `#2`), graph/spec toggle, system prompt, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `max_tokens`, `stop`, `seed`, `enable_thinking` — **auto-filled from checkpoint defaults** with `Reset to model defaults`.
  - Streaming Markdown/code pane, collapsible `<think>` block, Copy, Stop (`AbortController` + `POST /api/stop`), Clear/Edit/Resend/Regenerate, token usage footer, **`localStorage` persistence** for per-model settings and chat history.
- **Gate:** Live browser verification against `tinyllama_1_1b_bf16` and `qwen3_8b`.

---

## 6. Phase P6 — End-to-End Verification & Docs
- Verify `curl`/OpenAI-shaped requests, live browser chat (desktop + LAN phone check via `--lan`), OpenCode smoke test (including tool calls), `bitlock --update --check`, KV disk cache delta save/restore/overwrite-in-place, and `0/192` greedy parity unchanged.
- **Document every new CLI flag in the exact canonical locations:**
  - `engine/src/cli/args.rs` (`print_usage()` — `--serve`, `--host`, `--port`, `--lan`, `--model`, `--models-dir`, `--max-seq-len`, `--kv-dtype`, `--ckpt-dir`, `--max-slots`, `--min-tokens`, `--restore-threads`, `--verify-restore`, `--api-key`, `--open`, `--update`, `--check`, `--yes`, `--native-serve`).
  - `docs/CLI_AND_SERVING.md` (add every new flag to the CLI reference tables in the matching serving/update/checkpoint sections, with defaults and examples including `--lan` phone access).
  - `README.md` §7 (mark Roadmap `#1` complete and link to the serving flags in `docs/CLI_AND_SERVING.md`).
- Clean `/dev/shm/lsi4*` and commit locally.

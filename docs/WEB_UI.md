# BitLock Web UI Tour

Zero-Python, offline web UI served directly by `bitlock --serve` (using pre-vendored `tokenizers` 1.0.0, `minijinja` 3.1.0, and `minijinja-contrib` 3.1.0; browser tab favicon and the optional desktop launcher [launch_bitlock.py](../launch_bitlock.py) use [assets/bitlock-icon.svg](../assets/bitlock-icon.svg)). Works on desktop browsers and phones over LAN (`--lan`). For first-time setup from zero, see [INSTALL.md](../INSTALL.md).

```bash
./engine/target/release/bitlock --serve --models-dir /path/to/models --compute-units 64 --port 8096 --open
```

---

## 1. Landing View

![BitLock Landing View](../assets/ui_landing.png)

Minimal entry screen focused on getting straight into a checkpoint:

- **Status dot** beside BitLock (green when connected to the local server, error state if unreachable).
- **Top-right Settings icon** matching the Chat view, opening the shared Settings drawer straight from the Landing screen (hidden on the login screen).
- **Model directory and checkpoint selector** with an inline `+` button and a cross-OS `Browse` directory picker (backed by `/api/browse-dirs`) to register more model directories at runtime (persisted via `/api/model-dirs`).
- **Three actions:** New Chat, Previous Chats, and Quantize.
- **Bottom-left footer:** Displays the BitLock version (and a `Log out` button whenever a server password is set), matching the Chat and Quantize views.

---

## 2. Quantize View

![BitLock Quantize View](../assets/ui_quantize.png)

Offline, data-free quantization in the browser, powered by the same integer codec pipeline as `bitlock quantize-model`:

- **Architecture badge** (for example, `arch: gfx1201`) in the top-right shows live hardware detection.
- **Source and output directories:** Browse or enter any local folder on Linux, macOS, Windows, or Android (via `/api/browse-dirs`); already-quantized checkpoints are filtered out of the source picker automatically, and `<model>-bitlock` is suggested as the output path (using the saved default output directory when set).
- **Container and memory:** Uses canonical lossless `u32` `safetensors` output and configurable `Max memory` (`auto` probes live RAM and caps worker threads safely).
- **Output data types:** Toggle individual encodings (`FP4`, `INT4`, `SPARSE-INT4`, `DENSE-INT4`, `FP8`, `INT8`, `BF16`, `FP16`, `FP32`, `F64`) with a warning icon whenever a selection disables a recommended path. `FP4` defaults off on GPUs without native FP4 tensor cores, and non-applicable dtypes (such as `FP16`, `FP32`, and `F64` on pure BF16 checkpoints) are disabled automatically.
- **Codec formats and Rec badges:** Lists registered next-gen `FormatId` codecs (`2, 7, 9–14`, excluding `Passthrough`). Per-format checkboxes are currently read-only in the UI until per-format CLI overrides are exposed in `quantize-model`. The blue `Rec` badge comes dynamically from verified 0-flip entries in [benchmarks/canonical_benchmark_results.json](../benchmarks/canonical_benchmark_results.json), with `stale` or `unbenchmarked` status tags shown when outdated or missing.
- **Quantization modes:**
  - **Lossless u32 (canonical)** (default): bit-exact lossless `u32` encoding with native IEEE-754 `NaN`/`Inf` handling across all dtypes.
  - **Roofline passthrough gate** (optional, `--roofline-passthrough`): keeps tensors verbatim as `Passthrough` when compression cannot shrink bytes and beat native latency.
- **Reference guides below the fold:** Explains how each output data type affects size and speed, plus the recommended format per input dtype.

---

## 3. Chat Workspace

![BitLock Chat Workspace](../assets/ui_chat.png)

Quiet dark workspace built for local interactive inference:

- **Collapsible sidebar:** Lists active conversations with the checkpoint name underneath, search box, Export/Import, one-click New chat, and version footer (`bitlock <version>`).
- **Top bar:** Sidebar toggle, active model switcher with light-blue dtype badge (`BF16`, `FP16`, `FP8`, `INT8`, `INT4`, `NVFP4`, or `MULTI`), `Load` pill (shown when unloaded), live KV cache occupancy counter (`KV Cache: 594/4K`), clear-chat button, and Settings drawer toggle.
- **Composer chips:**
  - **Attach** attaches text, code, or multimodal files (drag-and-drop supported).
  - **Think / Effort** toggles native reasoning/thinking or effort levels where supported by the model template (hidden otherwise).
  - **Cache** toggles persistent KV disk cache reuse for the conversation.

---

## 4. Settings Drawer

Opened from the sliders icon in the top-right of the Chat workspace:

![BitLock Settings Drawer: Display and Runtime](../assets/ui_chat_settings.png)

*Display & Model/Runtime: OLED Full Black mode, Load/Reload and Unload, KV Cache Size & dtype (BF16/FP16/FP32 native with live MiB estimate), Graph / spec decode toggle, live GPU Compute Units setting with disclaimer, and live Server Access (LAN toggle and server password).*

![BitLock Settings Drawer: Sampling, Server Defaults, and Status](../assets/ui_chat_settings_sampling.png)

*Generation, Server Defaults & Status: Sampling controls (temperature, top_p, top_k, min_p, rep_penalty, max_tokens, seed + Roll, stop), server-default disk cache and quantize output directory settings with Save confirmation, and clean Status summary.*

- **Display:** Toggle OLED Full Black mode and adjust text contrast along the `White` / `Default` / `Gray` slider (reads `Off` when OLED mode is disabled).
- **Model & Runtime:** Load/Reload or Unload weights, set KV Cache Size (shows max context for the checkpoint) and KV cache dtype (`BF16`, `FP16`, or `FP32` native; `FP8`, `INT8`, and `INT4` are disabled and labeled `Roadmap #2`), inspect estimated KV VRAM, toggle Graph / spec decode, and configure **GPU Compute Units** (`1..=4096` or `Auto`, backed by `GET`/`POST /api/runtime-config` and persisted in `serve_defaults.json`). Accessible from both the Landing page and Chat screen; because Vulkan cannot query AMD CU / NVIDIA SM / Intel Xe-Core counts directly, setting your GPU's exact count scales Split-K and workgroup dispatch live on the very next generation without unloading the model or clearing chats.
- **Server Access:** Toggle LAN access (`0.0.0.0` vs. `127.0.0.1`, showing the live LAN URL when enabled) and set, update, or clear the optional Server Password live without unloading the active model or clearing chats. When a password is set, unauthenticated browsers see a full-screen BitLock login page and signed-in views show a `Log out` button beside the BitLock version in the bottom-left corner across every page.
- **Generation:** Inherits checkpoint sampling defaults automatically when omitted across 4-tier resolution (`generation_config.json` → `.safetensors` `__metadata__` → `config.json` → `tokenizer_config.json` / safe defaults), displays stochastic vs. greedy live in the header, and supports explicit deterministic greedy (`temperature: 0`) or reproducible seeded sampling (seed with a one-click Roll button).
- **Server Defaults:** Enable persistent Disk KV Cache by default for new chats, set max Disk KV Caches, and browse or configure the Default Quantize Output Directory and Disk KV Cache Directory, then click `Save`. Also applies to OpenAI-compatible clients like OpenCode connected to `/v1`.
- **Status footer:** Shows detected capability tags (`Text`, `Vision (display)` / `Audio (display)` when present, `Thinking`, `Tools`, quantization summary and size savings or disk size) plus an aligned summary of active backend, loaded model, max context, saved Disk KV Caches, queue depth, tokenizer version, and template engine version (BitLock version is shown in the left sidebar and KV cache usage is shown in the top-right bar).

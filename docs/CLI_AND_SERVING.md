# BitLock CLI, Serving, KV Cache & Build Reference

For the overview and trade-offs, see [README.md](../README.md). For beginner step-by-step installation across Linux, Windows, macOS, and Android, see [INSTALL.md](../INSTALL.md). For screenshots of the browser UI, see [WEB_UI.md](WEB_UI.md).

---

## 1. Quick Start Commands

### Offline Quantize & Verify (CPU)

```bash
# 1. Quantize any HuggingFace .safetensors directory (data-free, bounded RAM)
./engine/target/release/bitlock quantize-model \
  --input ./models/OLMoE-1B-7B-0924-Instruct \
  --output ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
  --max-memory 32G

# 2. Verify bit-exact weight round-trip against the unmodified original
./engine/target/release/bitlock verify \
  --input ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
  --original ./models/OLMoE-1B-7B-0924-Instruct \
  --with-inspect \
  --max-memory 16G
```

You can also run `./engine/target/release/bitlock --config bitlock.yaml`.

### GPU Self-Test, Benchmark & Prompt Generation

```bash
# Built-in GPU dequant, ExactFunnel & parity self-test (no PyTorch/ROCm/CUDA)
BITLOCK_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" \
  ./engine/target/release/bitlock gpu-verify --backend vulkan

# Pure-Rust Eager + Command-Buffer Graph decode benchmark (pass your GPU's CU/SM/Xe-Core count via --compute-units)
BITLOCK_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" \
  ./engine/target/release/bitlock model-bench \
  --model ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
  --backend vulkan --compute-units 64 --graph --gen-tokens 64 --max-seq-len 2048

# Pure-Rust text or token-ID generation (dynamically defaults to checkpoint generation_config.json / .safetensors sampling metadata;
# supports --prompt, --prompt-ids, --tokens, --compute-units <N|auto>, --temperature, --top-p, --top-k, --min-p, --repetition-penalty,
# --frequency-penalty, --presence-penalty, --seed, --greedy, --ignore-eos, --max-seq-len, --max-batch-n, --mode auto|eager|direct|spec, --compare-native)
BITLOCK_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" \
  ./engine/target/release/bitlock generate \
  --model ./models/Qwen3-8B-bitlock \
  --compute-units 64 \
  --prompt "Explain how CPU caches accelerate matrix multiplication." \
  --tokens 128 --seed 42
```

---

## 2. Serving (Native Server, OpenCode, Lemonade)

### Native Zero-Python Rust Server (`bitlock --serve`)

Single-binary OpenAI-compatible HTTP/1.1 + SSE server with an embedded browser chat UI (no Python, no npm/node build step, pre-vendored `tokenizers` + `minijinja`):

```bash
# Local desktop browser (opens http://127.0.0.1:8096 automatically with --open; pass --compute-units <N> for your GPU)
BITLOCK_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" \
  ./engine/target/release/bitlock --serve \
  --model ./models/Qwen3-8B-bitlock \
  --models-dir ./models \
  --compute-units 64 \
  --max-seq-len 4096 \
  --open

# Home LAN / phone access (binds 0.0.0.0, prints http://<lan-ip>:<port>, no password required)
BITLOCK_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" \
  ./engine/target/release/bitlock --serve \
  --models-dir ./models \
  --lan --port 8096

# OS-agnostic desktop/CLI launcher (Linux, macOS, Windows; auto-builds release if missing, supports --compute-units <N|auto> and --no-gui)
python3 launch_bitlock.py --models-dir ./models --compute-units 64
```

**Endpoints:** `GET /` and `GET /index.html` (embedded web UI), `OPTIONS *` (CORS), `GET /health`, `GET /v1/models`, `GET /v1/models/{id}`, `POST /v1/chat/completions`, `POST /v1/completions`, `GET /api/models`, `GET /api/status` (lock-free, includes `runtime_config` GPU Compute Units snapshot), `GET /api/runtime-config` and `POST /api/runtime-config` (live GPU Compute Units override, persisted to `serve_defaults.json`, invalidating cached decode graphs without unloading the active model), `GET /api/access` and `POST /api/access` (live LAN toggle and server password without unloading models), `GET /api/browse-dirs` (cross-OS server folder picker), `GET /api/ckpt-config`, `POST /api/ckpt-config` (persists server-wide Disk KV Cache defaults in `$XDG_CONFIG_HOME/bitlock/serve_defaults.json` on Linux/Android, `~/Library/Application Support/bitlock/serve_defaults.json` on macOS, or `%APPDATA%\bitlock\serve_defaults.json` on Windows), `GET /api/model-dirs`, `POST /api/model-dirs`, `GET /api/quant-options` (excludes already-quantized checkpoints and surfaces dynamic Rec badges), `POST /api/quantize`, `GET /api/quantize/status`, `POST /api/quantize/cancel`, `POST /api/load`, `POST /api/unload`, and `POST /api/stop` (cancels the active turn in place).

**Flags:**

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--serve` / `serve` | n/a | Start the native Rust HTTP/SSE server and embedded chat UI (also accepts `--config <bitlock.yaml>`). |
| `--host <addr>` | `127.0.0.1` | Bind address for the HTTP server. |
| `--port <N>` | `8096` | TCP port to listen on. |
| `--lan` | false | Bind `0.0.0.0` for home LAN / phone access (no password required) and print the LAN URL on startup. Can also be toggled live in the Web UI without unloading models. |
| `--model <dir>` / `-m` | optional | Pre-load a specific checkpoint directory on startup. |
| `--models-dir <dir>` | repeatable | Scan one or more directories for `.safetensors` checkpoints shown in `/api/models` and the UI picker. |
| `--max-seq-len <N>` | VRAM-aware auto | Static KV cache size in tokens (`>= 16`; `auto` reserves `max(512 MiB, free_vram / 16)` headroom, divides leftover VRAM by `kv_bytes_per_token`, aligns down to `128`, clamps to `model_max_position_embeddings` or `4096` if unset, and floors at `16`). Returns HTTP 400 `context_length_exceeded` if `prompt_tokens >= max_seq_len`. |
| `--kv-dtype <dtype>` | `auto` | Native KV-cache precision (`auto`, `bf16`, `fp16`, `fp32`). Quantized options (`fp8`, `int8`, `int4`) are Roadmap Item 2 and currently rejected. |
| `--backend <name>` | `auto` | Execution backend (`auto`, `vulkan`; `hip` is accepted by the parser only for legacy ABI compatibility while Vulkan `1.3+` is active). |
| `--compute-units <N\|auto>` / `--compute-units=<N\|auto>` | `auto` (`64` discrete / `16` integrated) | Override GPU Compute Unit count (**AMD CU / NVIDIA SM / Intel Xe-Core**, `1..=4096` or `auto`/`0`). Vulkan cannot query CU count directly; setting your GPU's exact count scales Split-K and workgroup planners for peak throughput and can also be updated live in the Web UI Settings drawer (`/api/runtime-config`). |
| `--ckpt-dir <dir>` | OS cache dir | Persistent KV disk checkpoint directory (`$XDG_CACHE_HOME/bitlock/kv_checkpoints` on Linux/Android, `~/Library/Caches/bitlock/kv_checkpoints` on macOS, `%LOCALAPPDATA%\bitlock\kv_checkpoints` on Windows). |
| `--max-slots <N>` | 8 | Maximum LRU conversation slots retained on disk (0 disables KV disk caching). |
| `--min-tokens <N>` | 4096 | Minimum conversation token count before writing a disk KV checkpoint. |
| `--restore-threads <N>` | 5 | Parallel worker threads (`>= 1`) for chunked bulk KV checkpoint restore. |
| `--verify-restore[=bool]` / `--no-verify-restore` | true | Re-gather and CRC32C-verify restored KV bytes against the committed header checksum. |
| `--password <secret>` | none | Optional server password (checked via `Authorization: Bearer <secret>` for OpenAI clients and Web UI). Not required with `--lan`; can also be set, changed, or cleared live in the Web UI. (Legacy `--api-key` is still accepted as an alias.) |
| `--open` | false | Open the served UI URL in the default browser. |
| `--config <path>` | none | Load default `serve.host`, `serve.port`, `backend`, `compute_units`, and `output` from a `bitlock.yaml` file (CLI flags override YAML). |
| `--report-out <path>` | none | Optional JSON output path for server startup/diagnostic reports. |
| `-h` / `--help` | false | Print server usage and exit. |

### OS-Agnostic Launcher (`launch_bitlock.py`)

Optional Python 3 GUI/CLI launcher in the repository root that auto-builds `bitlock` in release mode if missing and launches `bitlock --serve` (using the weathered stone `BL` emblem matching [assets/bitlock-icon.svg](../assets/bitlock-icon.svg)):

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--host <addr>` | `127.0.0.1` | Bind address passed to `bitlock --serve`. |
| `--port <N>` | `8096` | TCP port passed to `bitlock --serve`. |
| `--lan` | false | Expose BitLock on LAN (`0.0.0.0`). |
| `--compute-units <N\|auto>` | `auto` | Override GPU Compute Unit count (`1..=4096` or `auto`/`0`); also editable in the launcher window before starting. |
| `--model <dir>` | none | Pre-load a specific checkpoint directory on startup. |
| `--models-dir <dir>` | repeatable | Model directory to scan (repeatable). |
| `--no-open` | false | Do not automatically open the browser when the server starts. |
| `--no-gui` | false | Run directly in CLI mode without opening the Tkinter window. |
| `--check` | false | Print resolved binary/icon/URL info and exit without starting. |

### Updating Pre-Vendored Crates (`bitlock --update`)

Normal builds stay 100% offline using `engine/vendor/` and `engine/.cargo/config.toml`. Only `bitlock --update` queries crates.io:

```bash
# Dry-run: check current vs. latest SemVer-compatible tokenizers / minijinja / minijinja-contrib
./engine/target/release/bitlock --update --check

# Update, refresh engine/vendor/, and rebuild release binaries without prompting
./engine/target/release/bitlock --update --yes
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--update` / `update` | n/a | Check and update pre-vendored `tokenizers`, `minijinja`, and `minijinja-contrib`, refresh `engine/vendor/`, and rebuild offline. |
| `--check` | false | Dry-run only: print the version table and exit 0. |
| `--yes` / `-y` | false | Skip the interactive confirmation prompt. |
| `-h` / `--help` | false | Print `--update` usage and exit. |

### Generating Configs (Native Server, OpenCode, Lemonade)

Generate launcher scripts and JSON configs for `bitlock --serve`, OpenCode, and Lemonade in one command:

```bash
./engine/target/release/bitlock emit-configs \
  --config bitlock.yaml \
  --model ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
  --model-id olmoe-1b-7b-bitlock \
  --backend vulkan --host 127.0.0.1 --port 8096 \
  --out-dir runtime_configs
```

- **Native Server / OpenCode / Lemonade:** Run `bash runtime_configs/run_bitlock_serve.sh` (or the generated `runtime_configs/run_bitlock_serve.ps1` on Windows), then launch OpenCode via `bash runtime_configs/run_opencode_bitlock.sh` or register with Lemonade via `bash runtime_configs/register_lemonade_bitlock.sh`.

---

## 3. Sizing the KV Cache (`--max-seq-len`)

`BitLockModelRunner` pre-allocates a static-address KV cache in native activation precision (BF16/FP16 = 2 B, FP32 = 4 B) for zero-allocation command-buffer graph replay:

$$
\text{KV Cache Bytes} = 2 \times L \times H_{\text{kv}} \times D_{\text{head}} \times S_{\max} \times B_{\text{act}}
$$

| Model | Per 1K tokens | 4K context | 32K context |
| :--- | :---: | :---: | :---: |
| TinyLlama-1.1B (BF16, 22×4×64) | 22 MiB | 88 MiB | 704 MiB |
| OLMoE-1B-7B (BF16, 16×16×64) | 64 MiB | 256 MiB | 2.00 GiB |
| Pythia-410M (FP16, 24×16×64) | 96 MiB | 384 MiB | 3.00 GiB |
| Llama-3-8B (BF16, 32×8×128) | 128 MiB | 512 MiB | 4.00 GiB |
| Qwen3-8B (BF16, 36×8×128) | 144 MiB | 576 MiB | 4.50 GiB |

ExactFunnel Plane-B vocabulary tails stay in GPU VRAM when they fit within `BITLOCK_VRAM_MAX`, and spill automatically to persistent host-mapped RAM under tight VRAM budgets or zero-copy DMA-BUF imports.

---

## 4. CLI Subcommands & Policies

Precedence order: `BITLOCK_*` env vars < `--config bitlock.yaml` < CLI flags. Global flags (both space-separated and `=` forms such as `--config=`, `--threads=`, `--compute-units=`, `--target-arch=` are accepted): `-h` / `--help` / `help`, `-V` / `--version`, `-c` / `--config <bitlock.yaml>`, `--compute-units <N|auto>`, `--target-arch <arch>`, `--max-memory` (alias `--mem-max`), `--vram-max`, `--threads <N|auto>`, `--report-out`. *(Legacy `--disable-dtypes <csv>`, `--enable-dtypes <csv>`, `--disable-<dtype>`, `--enable-<dtype>`, and `--<dtype>=true|false` are accepted only as deprecated compatibility no-ops for locked integration tests; see [§5](#5-disabling-dtypes--passthrough-behavior).)*

- `quantize-model`: quantize a `.safetensors` directory or file (`--input` / `-i`, `--output` / `-o`, `--format safetensors`, `--max-tensors <K>`, `--max-memory`, `--vram-max`, `--threads`, `--report-out`; deprecated `--disable-*`/`--enable-*` compatibility no-ops ignored by the codec).
- `verify`: bit-for-bit lossless check against the unmodified original `.safetensors` (`--input` / `-i` / `--bitlock`, `--original` / `-r` / `--ref` / `--safetensors`, `--with-inspect`, `--max-memory`, `--threads`, `--report-out`).
- `inspect`: emit JSON breakdown of per-tensor formats, plane sizes, and compression ratios (`--input` / `-i`, `--max-memory`, `--threads`, `--report-out`).
- `dequantize`: reconstruct bit-exact native `.safetensors` shards from a quantized checkpoint (`--input` / `-i`, `--output` / `-o`, `--max-memory`, `--threads`, `--report-out`).
- `gpu-verify`: run the built-in pure-integer `u32` Vulkan GPU self-test (`--backend vulkan`, `--compute-units <N|auto>`, `--max-memory`, `--vram-max`, `--report-out`; deprecated `--disable-*` compatibility no-ops ignored by the runtime).
- `model-bench`: pure-Rust `BitLockModelRunner` greedy generation and throughput benchmark (`--model` / `-m`, `--backend` / `-b` `vulkan`, `--compute-units <N|auto>`, `--graph`, `--prompt`, `--prompt-ids`, `--gen-tokens`, `--iters`, `--warmup-ms`, `--max-seq-len`, `--report-out`).
- `roundtrip`: shard-by-shard in-RAM quantize and bit-exact lossless verify (`--input` / `-i`, `--mode`).
- `generate`: direct text or token-ID generation on `NextGenTransformerRunner`, inheriting checkpoint sampling defaults when omitted (`--model` / `-m` / `--input` / `-i`, `--compute-units <N|auto>`, `--prompt <text>`, `--prompt-ids 1,2,3`, `--tokens` / `--max-new-tokens`, `--temperature`, `--top-p`, `--top-k`, `--min-p`, `--repetition-penalty`, `--frequency-penalty`, `--presence-penalty`, `--seed`, `--greedy`, `--ignore-eos`, `--max-seq-len`, `--max-batch-n`, `--mode auto|eager|direct|spec`, `--compare-native <orig_dir>`, `--report-out`).
- `bench`: direct throughput benchmark on `NextGenTransformerRunner` (`--model` / `-m` / `--input` / `-i`, `--compute-units <N|auto>`, `--native` / `--original` `<orig_dir>`, `--prompt-ids`, `--tokens` / `--max-new-tokens`, `--warmup`, `--iters`, `--max-seq-len`, `--max-batch-n`, `--report-out`).
- `--serve` / `serve`: start the native offline Rust OpenAI-compatible HTTP/SSE server and embedded browser chat UI (see [§2](#2-serving-native-server-opencode-lemonade)).
- `--update` / `update`: dry-run or update pre-vendored `tokenizers`, `minijinja`, and `minijinja-contrib` crates and rebuild offline (`--check`, `--yes` / `-y`, `--help` / `-h`).
- `emit-configs`: generate native `bitlock --serve`, OpenCode, and Lemonade configs (`--config` / `-c`, `--model` / `-m`, `--model-id`, `--backend`, `--compute-units`, `--host`, `--port`, `--lemonade-port`, `--out-dir` / `-o`, `--device`, `--dtype`, `--native-serve`; propagates `BITLOCK_COMPUTE_UNITS` when set).
- `quantize` / `slice-safetensors`: single-file `.safetensors` quantizer (`--format`, `--chunk-elems <N>`, `--max-tensors <K>`) and tensor slicing helper (`--max-tensors <K>`).

### `bitlock.yaml` Configuration Schema (`--config` / `-c`)

| Key (Aliases) | Type / Values | Description |
| :--- | :--- | :--- |
| `input` (`model_dir`) | path | Source `.safetensors` directory or file. |
| `output` (`out_dir`) | path | Output quantized directory or file. |
| `max_memory` (`mem_max`) | string (`auto`, `32G`, etc.) | Host RAM cap for offline `quantize-model`, `quantize`, `verify`, `dequantize`, `inspect` validation, and server quantize jobs. |
| `vram_max` | string (`auto`, `16G`, etc.) | GPU VRAM residency cap. |
| `threads` | `<N>` or `auto` | Offline CPU worker thread override. |
| `compute_units` (`vulkan_compute_units`, `gpu_compute_units`) | `1..=4096` or `auto`/`0` | Override GPU Compute Unit count (**AMD CU / NVIDIA SM / Intel Xe-Core**). |
| `target_arch` (`arch`) | string | Override target GPU architecture for FP4 dtype policy. |
| `backend` | `auto` / `vulkan` | Execution backend selection. |
| `format` | `safetensors` | Output container format. |
| `mode` (`accuracy_mode`), `bitwise_strict`, `rocm_path` | legacy compat | Retained for config backward compatibility (single canonical lossless `u32` mode is always used). |
| `report_out` | path | Default JSON report output path. |
| `max_tensors` | integer | Optional cap on number of tensors processed. |
| `disable_dtypes` / `enable_dtypes` | list (`[fp4, fp16]`) | Deprecated compatibility no-op retained only for locked integration tests (not consumed by the codec or runtime). |
| `disable:` / `enable:` / top-level dtype booleans | `fp4`, `int4`, `sparse_int4`, `dense_int4`, `fp8`, `int8`, `bf16`, `fp16`, `fp32`, `f64` (`fp64`) | Deprecated compatibility no-ops retained only for locked integration tests (not consumed by the codec or runtime). |
| `serve:` section | `out_dir`, `model_id`, `host`, `port`, `lemonade_port`, `device`, `dtype` | Defaults consumed by `emit-configs` and `bitlock --serve` (`serve.host`, `serve.port`). |

### GPU Compute Units (`--compute-units <N|auto>`)
Vulkan cannot query a GPU's Compute Unit (AMD CU / NVIDIA SM / Intel Xe-Core) count directly, so BitLock estimates `64` for discrete GPUs and `16` for integrated GPUs unless configured. Pass `--compute-units <N|auto>` (`1..=4096` or `auto`/`0`), set `compute_units: <N|auto>` in `bitlock.yaml`, export `BITLOCK_COMPUTE_UNITS=<N>`, or change it live in the Web UI Settings drawer (`POST /api/runtime-config`, which invalidates cached decode graphs immediately without unloading the model).

### Lossless Mode & Output-Dtype Policies
- **Single canonical lossless `u32` mode:** BitLock v0.6.0+ uses one bit-exact lossless `u32` format with native IEEE-754 NaN/Inf handling across all 7 input dtypes (legacy `--accuracy-mode` and `--bitwise-strict` flags are silently accepted as compatibility no-ops).
- `--fp4` and `--disable-*` / `--enable-*`: **Deprecated compatibility no-ops** retained only for locked integration tests. BitLock v0.6.0+ automatically selects the best lossless codec or verbatim `Passthrough` without manual dtype filtering.

### Automatic RAM-Capped Multithreading
- **Cross-platform RAM probing:** queries live available RAM on Linux/Android (`/proc/meminfo` + cgroup v2), macOS (Mach `host_statistics64` / `sysctlbyname`), and Windows (`GlobalMemoryStatusEx`), enforced across `quantize-model`, `quantize`, `verify`, `dequantize`, `inspect` validation, and server quantize jobs.
- **Exact integer worker cap:** by default (`--threads auto`), BitLock sizes a scoped `rayon` pool up to 80% of logical CPUs while keeping peak RSS within `min(live_avail_ram, --max-memory)` without mutating Rayon's global pool.
- **Explicit override and determinism:** pass `--threads <N>`, `BITLOCK_THREADS=<N>` (with `BITLOCK_MAX_CPU_THREADS` / `RAYON_NUM_THREADS` fallback), or `threads: <N>` in `bitlock.yaml` (still clamped to the RAM-safe ceiling). Outputs are written in deterministic tensor/tile order so N-thread and 1-thread results are byte-identical.

---

## 5. Disabling Dtypes & Passthrough Behavior

**Deprecated compatibility notice:** All `--disable-*` / `--enable-*` CLI flags, `disable:` / `enable:` YAML keys, and `BITLOCK_DISABLE_DTYPES` / `BITLOCK_ENABLE_DTYPES` environment variables are deprecated compatibility no-ops retained only for locked integration tests. The active BitLock v0.6.0+ codec and Vulkan runtime never filter on them; `Passthrough` is determined strictly by lossless byte-shrink and latency.

BitLock retains the legacy 9-bit `DisabledDtypesMask` parser (`engine/src/common/disable_flags.rs`) solely for locked CLI/ABI test compatibility:

| Bit | Flag / Name | Legacy Bit Assignment (Compatibility No-Op) |
| :---: | :--- | :--- |
| 0 | `fp4` (`--disable-fp4`) | NVFP4 / E2M1 / NF4 output planes |
| 1 | `sparse_int4` (`--disable-sparse-int4`) | 2:4 structured sparse INT4 output planes |
| 2 | `dense_int4` (`--disable-dense-int4`) | Dense / dual INT4 output planes (`--disable-int4` sets both bits 1 and 2) |
| 3 | `fp8` (`--disable-fp8`) | FP8 E4M3 (verbatim E5M2 passthrough) output planes |
| 4 | `int8` (`--disable-int8`) | INT8 / UINT8 output planes |
| 5 | `bf16` (`--disable-bf16`) | BF16 compressed output planes |
| 6 | `fp16` (`--disable-fp16`) | FP16 compressed output planes |
| 7 | `fp32` (`--disable-fp32`) | FP32 compressed output planes |
| 8 | `f64` (`--disable-f64`) | FP64 compressed output planes |

### How Passthrough Works
A tensor stays verbatim Passthrough (`stored_bytes <= native_bytes`) when:
1. No compressed tile format simultaneously shrinks bytes and beats native GPU latency.
2. Preserving exact bits (such as high-entropy patterns) would grow past native bytes.
3. Policy keeps small 1D norms, MoE router gates, and tiny metadata unquantized because compressing them adds dispatch overhead with negligible byte savings.

At runtime, Passthrough tensors execute directly on native pure-integer Vulkan 1.3+ shaders with zero scratch unpack buffers.

---

## 6. Key Environment Variables

- `BITLOCK_VULKAN_BIN_DIR` (optional; default: `<exe_dir>/gpu_vulkan/bin`, `<exe_dir>/../gpu_vulkan/bin`, `<exe_dir>/../share/bitlock/gpu_vulkan/bin`, `<exe_dir>/../../gpu_vulkan/bin`, `<repo>/gpu_vulkan/bin`, or `./gpu_vulkan/bin`): custom `.spv` and `manifest.json` directory (related shader path overrides: `BITLOCK_NEXTGEN_SPV_DIR`, `BITLOCK_SHADER_MANIFEST`).
- `BITLOCK_VULKAN_DEVICE` (default: `auto`, prioritizing Discrete > Integrated > Virtual > CPU): GPU index or name substring.
- `BITLOCK_COMPUTE_UNITS` (legacy alias `BITLOCK_VULKAN_CU_COUNT`; default: `auto`, `64` discrete / `16` integrated): override GPU Compute Unit count (**AMD CU / NVIDIA SM / Intel Xe-Core**, `1..=4096` or `auto`/`0`). Precedence: runtime override (CLI `--compute-units` / Web UI `POST /api/runtime-config` / `bitlock.yaml` `compute_units:`) > `BITLOCK_COMPUTE_UNITS` > `BITLOCK_VULKAN_CU_COUNT` > device-type estimate.
- `BITLOCK_VULKAN_LIB` (default: system `libvulkan` + Homebrew / `$VULKAN_SDK`): custom `libvulkan.so.1` / `vulkan-1.dll` / `libMoltenVK.dylib` path.
- `BITLOCK_BACKEND` (default: `auto`): select the Vulkan 1.3+ backend (`auto` or `vulkan` / `vk`).
- `BITLOCK_SELF_SPEC` (default: `1` where Mode-A speculative decode is supported): set `BITLOCK_SELF_SPEC=0` to force direct `N=1` decode when `use_self_spec` is not explicitly overridden per request.
- `BITLOCK_DISABLE_DTYPES` / `BITLOCK_ENABLE_DTYPES`: deprecated compatibility no-ops retained only for locked integration tests (see [§5](#5-disabling-dtypes--passthrough-behavior)).
- `BITLOCK_MAX_MEMORY` (aliases `BITLOCK_MEM_MAX`, `BITLOCK_MAX_RAM_BYTES`) / `BITLOCK_VRAM_MAX` (default: `auto`): cap host RAM or GPU VRAM residency (~85% free VRAM when `auto`).
- `BITLOCK_THREADS` (default: `auto`; fallback: `BITLOCK_MAX_CPU_THREADS`, `RAYON_NUM_THREADS`): override offline CPU worker count.
- `BITLOCK_LIB_PATH` (legacy alias `LIBBITLOCK_PATH`; default: `<repo>/engine/target/release`): locate `libbitlock.so` / `.dylib` / `.dll` for Python integrations.
- `BITLOCK_MODELS_DIR`: default model root directory scanned by test harnesses and benchmark scripts (`scripts/run_canonical_benchmark.py`).
- `BITLOCK_TARGET_ARCH`: override target GPU architecture for offline dtype policy (for example FP4 default gating).
- `BITLOCK_BENCHMARK_JSON` (default: `benchmarks/canonical_benchmark_results.json`): override the benchmark JSON parsed by `bitlock --serve` for dynamic Rec badges.
- `BITLOCK_CKPT_ALLOW_SIBLING_MODELS` / `BITLOCK_CKPT_STRICT_MODEL_HASH` (default: per-model isolation): set `BITLOCK_CKPT_ALLOW_SIBLING_MODELS=1` to opt into sibling checkpoint KV disk cache sharing (always overridden by `BITLOCK_CKPT_STRICT_MODEL_HASH=1`).
- `BITLOCK_VULKAN_FORCE_{TIER,STORAGE}` and `BITLOCK_VULKAN_{SUBGROUP_SIZE,LOCAL_SIZE_X}` (default: `auto`): diagnostic overrides for cross-vendor testing.

### Diagnostic, Benchmark & Experimental Environment Variables
- **Profiling & speculative diagnostics:** `BITLOCK_NEXTGEN_PROFILE`, `BITLOCK_NEXTGEN_PROFILE_STAGES`, `BITLOCK_NEXTGEN_PROFILE_WIDE_EXP`, `BITLOCK_NEXTGEN_PIN_VERIFY_N`, `BITLOCK_NEXTGEN_SPEC_TRACE`, `BITLOCK_NEXTGEN_CODEC_MAX_GROUP_K`, `BITLOCK_NEXTGEN_GROUP_K_BLOCKS`, `BITLOCK_NEXT_GEN_SUBTRACTIVE_SEVEN_OCTAVE`.
- **Benchmark harness & test overrides:** `BITLOCK_ROCM_PYTHON` (Python venv used only for native HuggingFace/PyTorch reference baselines), `BITLOCK_OLMOE_QUANTS_DIR`, `BITLOCK_OLMOE_NVFP4_DIR`, `BITLOCK_TEST_TMPDIR`, `BITLOCK_FORCE_ISA`.
- **Experimental hybrid offload & Qwen4 paths:** `BITLOCK_NVFP4_HYBRID_CPU_GPU`, `BITLOCK_NVFP4_COLD_SDMA`, `BITLOCK_NVFP4_HOT_EXPERTS`, `BITLOCK_QWEN4_{SPEC_N,FORMAT10_BURST,MTP_K,HOT_SLOTS_PER_LAYER,DISABLE_RAM_COMPLEMENT,PROFILE_PATH,CPU_THREADS,MAX_SWAPS_PER_LAYER,HOT_COOP,FORCE_DRAFT,PROFILE_L0,TRACE,TRACE_DIR}`.

---

## 7. Building From Source & Proof Replay

All components build completely offline:

```bash
# 1. Compile & audit all 110 shaders in gpu_vulkan/bin/ (102 backbone/ + 8 conv/) + 184 next_gen Vulkan 1.3 / SPIR-V 1.6 shaders (294 .spv)
#    Requires: glslc, spirv-val, spirv-dis
PYTHONDONTWRITEBYTECODE=1 python3 -B gpu_vulkan/build_and_audit.py --require-shaders
PYTHONDONTWRITEBYTECODE=1 python3 -B gpu_vulkan/build_and_audit.py --self-test
PYTHONDONTWRITEBYTECODE=1 python3 -B gpu_vulkan/next_gen/build_and_audit.py --strict-no-allowlist
# Remaining 126 non-BF16 next_gen shaders use per-dtype scripts under gpu_vulkan/next_gen/<dtype>/build_and_audit.py
# (fp16, fp32, fp8, int8, gptq_int4, nvfp4).

# 2. Build Rust CLI (`bitlock`) & C-ABI library (`libbitlock.so`) + unit tests
CARGO_BUILD_JOBS=8 cargo build --manifest-path engine/Cargo.toml --release --offline
BITLOCK_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" CARGO_BUILD_JOBS=8 \
  cargo test --manifest-path engine/Cargo.toml --release --lib --offline -- --test-threads=1 --skip backends::cpu

# 3. (Optional, Lean 4.35.0) Cold-build & kernel-check all 846 theorems across 37 modules
(cd proofs && LEAN_NUM_THREADS=4 LAKE_JOBS=4 lake build --no-ansi && \
  LEAN_NUM_THREADS=4 lake env leanchecker --fresh BitLock)
```

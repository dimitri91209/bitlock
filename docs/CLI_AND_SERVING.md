# BitLock CLI, Serving, KV Cache & Build Reference

For the high-level overview, see [`README.md`](../README.md).

---

## 1. Quick Start Commands

### Offline Quantize & Bit-Exact Verify (CPU)

```bash
# 1. Quantize any HuggingFace .safetensors directory (data-free, bounded RAM)
./engine/target/release/bitlock quantize-model \
  --input ./models/OLMoE-1B-7B-0924-Instruct \
  --output ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
  --max-memory 32G \
  --accuracy-mode compact

# 2. Verify 100% bit-exact weight round-trip against the unmodified original
./engine/target/release/bitlock verify \
  --input ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
  --original ./models/OLMoE-1B-7B-0924-Instruct \
  --with-inspect \
  --max-memory 16G
```

*(You can also run `./engine/target/release/bitlock --config bitlock.yaml`.)*

### GPU Self-Test, Benchmark & Prompt Generation

```bash
# Built-in GPU dequant, ExactFunnel & parity self-test (no PyTorch/ROCm/CUDA)
LSI4_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" \
  ./engine/target/release/bitlock gpu-verify --backend vulkan

# Pure-Rust Eager + Command-Buffer Graph decode benchmark
LSI4_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" \
  ./engine/target/release/bitlock model-bench \
  --model ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
  --backend vulkan --graph --gen-tokens 64 --max-seq-len 2048

# Python CLI prompt generation
python3 scripts/run_checkpoint.py \
  --model ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
  --backend vulkan \
  --prompt "Explain why dyadic integer accumulation prevents double rounding." \
  --max-new-tokens 128
```

### Load in HuggingFace `transformers` (`dequantize=False`)

```python
import sys
sys.path.insert(0, "integrations")
from transformers import AutoModelForCausalLM, AutoTokenizer
from lsi4_hf import Lsi4Config, register_lsi4

register_lsi4()
ckpt = "./models/OLMoE-1B-7B-0924-Instruct-bitlock"
tokenizer = AutoTokenizer.from_pretrained(ckpt)
model = AutoModelForCausalLM.from_pretrained(
    ckpt,
    quantization_config=Lsi4Config(
        dequantize=False,
        backend="vulkan",  # or "hip" on AMD RDNA 4
    ),
    device_map="auto",
)
```

---

## 2. Serving (Native `bitlock --serve`, `vLLM`, `Transformers Serve`, `OpenCode`, `Lemonade`)

### Native Zero-Python Rust Server (`bitlock --serve`)

Start the offline, single-binary OpenAI-compatible HTTP/1.1 + SSE server with an embedded browser chat UI (zero Python, zero npm/node build step, pre-vendored pure-Rust `tokenizers` + `minijinja`):

```bash
# Local desktop browser (opens http://127.0.0.1:8096 automatically with --open)
LSI4_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" \
  ./engine/target/release/bitlock --serve \
  --model ./models/Qwen3-8B-bitlock \
  --models-dir ./models \
  --max-seq-len 4096 \
  --open

# Home LAN / phone access (binds 0.0.0.0, prints http://<lan-ip>:<port>, no API key required)
LSI4_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" \
  ./engine/target/release/bitlock --serve \
  --models-dir ./models \
  --lan --port 8096
```

**Endpoints:** `GET /` / `GET /index.html` (embedded browser UI: minimal text-only Landing page with cursor-lit hover lines & multi-dir picker, dynamic Quantize page with dtype-then-alphabetical codec list + inline warning icon, and v3 dark/OLED chat shell with `KV Cache: <used>/<cap>K`, native reasoning toggles & branching with overwrite confirmation modal), `OPTIONS *` (CORS), `GET /health`, `GET /v1/models`, `GET /v1/models/{id}`, `POST /v1/chat/completions`, `POST /v1/completions`, `GET /api/models`, `GET /api/status` (lock-free), `GET /api/ckpt-config`, `POST /api/ckpt-config` (persists server-wide disk cache defaults in OS config dir `bitlock/serve_defaults.json` for both new UI chats and OpenCode/external harnesses), `GET /api/model-dirs`, `POST /api/model-dirs`, `GET /api/quant-options` (excludes already BitLock-quantized checkpoints; individual `FormatId` overrides are currently disabled as `selectable: false` until exposed in `quantize-model`), `POST /api/quantize`, `GET /api/quantize/status`, `POST /api/quantize/cancel`, `POST /api/load`, `POST /api/unload`, `POST /api/stop` (lock-free `AtomicBool` cancel that stops the active turn in place without exiting).

**`bitlock --serve` CLI Flags:**

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--serve` | — | Start the native Rust HTTP/SSE server and embedded chat UI. |
| `--host <addr>` | `127.0.0.1` | Bind address for the HTTP server. |
| `--port <N>` | `8096` | TCP port to listen on. |
| `--lan` | `false` | Bind `0.0.0.0` for home LAN / phone access (open, no API key required) and print the LAN URL on startup. |
| `--model <dir>` | *(optional)* | Pre-load a specific checkpoint directory on startup. |
| `--models-dir <dir>` | *(repeatable)* | Scan one or more directories for `.safetensors` checkpoints shown in `/api/models` and the UI picker. |
| `--max-seq-len <N>` | VRAM-aware auto | Static KV Cache Size in tokens (defaults to `min(model_max_position_embeddings, align_down_128(leftover_vram / kv_bytes_per_token))`; returns OpenAI `400 context_length_exceeded` if `prompt_tokens >= max_seq_len`). |
| `--kv-dtype <dtype>` | `auto` | Native KV-cache precision (`auto`, `bf16`, `fp16`, `fp32`). Quantized options (`fp8`, `int8`, `int4`) are Roadmap `#3` and currently rejected. |
| `--backend <name>` | `auto` | Execution backend (`auto`, `vulkan`, `hip`). |
| `--ckpt-dir <dir>` | OS cache dir | Persistent KV disk checkpoint directory (`$XDG_CACHE_HOME/bitlock/kv_checkpoints` or `$HOME/.cache/...` on Linux/Android, `~/Library/Caches/bitlock/kv_checkpoints` on macOS, `%LOCALAPPDATA%\bitlock\kv_checkpoints` on Windows). |
| `--max-slots <N>` | `8` | Maximum LRU conversation slots retained on disk (`0` disables KV disk caching). |
| `--min-tokens <N>` | `4096` | Minimum conversation token count before writing a disk KV checkpoint. |
| `--restore-threads <N>` | `5` | Parallel worker threads for chunked bulk KV checkpoint restore. |
| `--verify-restore[=bool]` / `--no-verify-restore` | `true` | Re-gather and CRC32C-verify restored KV bytes against the committed header checksum. |
| `--api-key <key>` | *(none)* | Optional Bearer authentication token (`Authorization: Bearer <key>`). Not required with `--lan`. |
| `--open` | `false` | Open the served UI URL in the default browser (`xdg-open` / `open` / `cmd /C start`). |
| `--report-out <path>` | *(none)* | Optional JSON output path for server startup/diagnostic reports. |

### Updating Pre-Vendored Pure-Rust Tokenizer/Template Crates (`bitlock --update`)

Normal builds stay **`100% --offline`** using `engine/vendor/` + `engine/.cargo/config.toml`. Only `bitlock --update` queries crates.io:

```bash
# Dry-run: check current vs. latest SemVer-compatible tokenizers / minijinja / minijinja-contrib
./engine/target/release/bitlock --update --check

# Update, refresh engine/vendor/, and rebuild release binaries without interactive prompt
./engine/target/release/bitlock --update --yes
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--update` | — | Check and update pre-vendored `tokenizers`, `minijinja`, and `minijinja-contrib`, refresh `engine/vendor/`, and rebuild offline. |
| `--check` | `false` | Dry-run only: print the `package \| current \| latest` table and exit `0`. |
| `--yes` | `false` | Skip the interactive `[y/N]` confirmation prompt. |

### Generating Configs (`vLLM`, `Transformers Serve`, `OpenCode`, `Lemonade`)

Generate ready-to-run launcher scripts and JSON configs in one command (pass `--native-serve` to point OpenCode at `bitlock --serve` instead of Python `transformers serve`):

```bash
./engine/target/release/bitlock emit-configs \
  --config bitlock.yaml \
  --model ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
  --model-id olmoe-1b-7b-bitlock \
  --backend vulkan --host 127.0.0.1 --port 8096 \
  --native-serve --out-dir runtime_configs
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--native-serve` | `false` | Emit `run_bitlock_serve.{sh,ps1}` and point generated OpenCode configs at native `bitlock --serve` (`http://<host>:<port>/v1`). |

- **`vLLM` (`integrations/lsi4_vllm`):** Serves `--quantization lsi4` using zero-copy Linux `DMA-BUF` PyTorch `<->` Vulkan memory sharing (`0` PCIe bounce copies):
  ```bash
  PYTHONPATH="$PWD/integrations:${PYTHONPATH:-}" \
  LSI4_BACKEND=vulkan LSI4_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" \
    vllm serve ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
    --quantization lsi4 --dtype bfloat16 --max-model-len 4096
  ```
- **`Transformers Serve` / `OpenCode` / `Lemonade`:** Run `bash runtime_configs/run_bitlock_serve.sh` (with `--native-serve`) or `bash runtime_configs/run_transformers_lsi4_serve.sh` (or `.ps1` on Windows), then launch `OpenCode` via `bash runtime_configs/run_opencode_lsi4.sh` (`runtime_configs/xdg/opencode/opencode.json`) or `Lemonade` (`runtime_configs/register_lemonade_lsi4.sh`).

---

## 3. Sizing the KV Cache (`--max-seq-len`)

`Lsi4ModelRunner` pre-allocates a static-address KV cache in native activation precision (`BF16`/`FP16` = `2 B`, `FP32` = `4 B`) for zero-allocation command-buffer graph replay:

$$
\text{KV Cache Bytes} = 2 \times L \times H_{\text{kv}} \times D_{\text{head}} \times S_{\max} \times B_{\text{act}}
$$

| Model | Per `1K` Tok | `4K` Ctx | `32K` Ctx |
| :--- | :---: | :---: | :---: |
| **TinyLlama-1.1B** (`BF16`, `22x4x64`) | `22 MiB` | `88 MiB` | `704 MiB` |
| **OLMoE-1B-7B** (`BF16`, `16x16x64`) | `64 MiB` | `256 MiB` | `2.00 GiB` |
| **Pythia-410M** (`FP16`, `24x16x64`) | `96 MiB` | `384 MiB` | `3.00 GiB` |
| **Llama-3-8B** (`BF16`, `32x8x128`) | `128 MiB` | `512 MiB` | `4.00 GiB` |
| **Qwen3-8B** (`BF16`, `36x8x128`) | `144 MiB` | `576 MiB` | `4.50 GiB` |

*(Note: `ExactFunnel` `Plane-B` vocabulary tails stay resident in GPU VRAM when they fit within `BITLOCK_VRAM_MAX` for full-bandwidth `Pass-3` execution, and automatically spill to persistent host-mapped RAM under tight VRAM budgets or zero-copy DMA-BUF imports.)*

---

## 4. CLI Subcommands & Policies

Precedence order: `BITLOCK_*` env vars `<` `--config bitlock.yaml` `<` CLI flags.

- **`quantize-model`** — Quantize a `.safetensors` directory or file (`--input`, `--output`, `--accuracy-mode compact|strict`, `--max-memory`, `--threads`, `--roofline-passthrough`).
- **`verify`** — Bit-for-bit lossless verification against the unmodified original `.safetensors` (`--input`, `--original`, `--with-inspect`, `--max-memory`, `--threads`).
- **`inspect`** — Emit JSON breakdown of per-tensor formats, `Plane-A`/`Plane-B` sizes, and compression ratios.
- **`dequantize`** — Reconstruct bit-exact native `.safetensors` shards from a quantized checkpoint (`--max-memory`, `--threads`).
- **`gpu-verify`** — Run built-in hardware dequant, `ExactFunnel`, `NVFP4`, and parity self-tests (`--backend vulkan|hip|both`).
- **`model-bench`** — Pure-Rust `Lsi4ModelRunner` greedy generation and throughput benchmark (`--model`, `--backend vulkan`, `--graph`).
- **`--serve`** — Start the native offline Rust OpenAI-compatible HTTP/SSE server and embedded browser chat UI (see [§2](#2-serving-native-bitlock---serve-vllm-transformers-serve-opencode-lemonade) for all serving and KV disk cache flags).
- **`--update`** — Dry-run or update pre-vendored pure-Rust `tokenizers`, `minijinja`, and `minijinja-contrib` crates and rebuild offline (`--check`, `--yes`).
- **`emit-configs`** — Generate `bitlock --serve` (`--native-serve`), `vLLM`, `Transformers Serve`, `OpenCode`, and `Lemonade` configs.
- **`quantize` / `slice-safetensors` / `cpu-bench`** — Single-shard `.lsi4` stream quantizer, tensor slicing helper, and host codec microbenchmark.

### Accuracy & Output-Dtype Policies
- **`--accuracy-mode compact` (recommended; default in `bitlock.yaml`, alias `bh7`):** Multi-slice integer tiles (`BF16 two-plane` `subfmt 32` for `BF16`), `-0.0 -> +0.0` dot-invariant canonicalization, and Two-Plane `ExactFunnel` on `lm_head`.
- **`--accuracy-mode strict` (`--bitwise-strict`; default on raw CLI without `--accuracy-mode` or `--config`):** Preserves `-0.0`, subnormals, `±Inf`, and distinct `NaN` bit payloads everywhere.
- **`--fp4` & `--disable-*`:** `FP4` (`E2M1`) output planes default off on GPUs without native `FP4` cores (`--fp4=true` enables them; existing `NVFP4` checkpoints always run losslessly). Lock out individual output tiers with `--disable-{fp4,int4,sparse-int4,dense-int4,fp8,int8,bf16,fp16,fp32,f64}` (see [§5](#5-disabling-dtypes--passthrough-behavior) for offline vs. runtime enforcement and `Passthrough` behavior).

### Automatic CPU & RAM-Capped Multithreading (`--threads` / `--max-memory`)
- **Cross-platform live RAM detection (`0` extra crates):** Queries native OS available RAM on Linux/Android (`/proc/meminfo` `MemAvailable` + `cgroup v2` `memory.max`), macOS (Mach `host_statistics64` / `sysctlbyname`), and Windows (`kernel32::GlobalMemoryStatusEx`), falling back safely when unavailable.
- **Exact integer worker cap:** By default (`--threads auto`), BitLock builds a scoped `rayon` thread pool sized to `min(max(floor(4 * cpus / 5), 1), max(floor(effective_ram_budget / 256 MiB), 1))` — utilizing up to `80%` of logical CPU threads while keeping peak RSS strictly within `min(live_avail_ram, --max-memory)` and leaving Rayon's global pool untouched.
- **Explicit override & determinism:** Pass `--threads <N>`, `BITLOCK_THREADS=<N>`, or `threads: <N>` in `bitlock.yaml` to request a specific worker count (still clamped to `>= 1` and the RAM-safe ceiling `ram_cap`). All output `.safetensors` / `.lsi4` files are written in deterministic tensor/tile order so `N`-thread output matches `1`-thread output byte-for-byte (`resolved_threads` is reported in JSON summaries).

---

## 5. Disabling Dtypes & Passthrough Behavior

BitLock uses a single canonical **9-bit `DisabledDtypesMask`** (`engine/src/common/disable_flags.rs`) shared across the CLI, `bitlock.yaml`, C-ABI, Python integrations, offline quantizer, and GPU runtime:

| Bit | Flag / Name | Affected Output Encodings |
| :---: | :--- | :--- |
| `0` | `fp4` (`--disable-fp4`) | `NVFP4` / `E2M1` / `NF4` output planes (default off unless GPU has native FP4 cores or `--fp4=true`) |
| `1` | `sparse_int4` (`--disable-sparse-int4`) | `2:4` structured sparse `INT4` output planes |
| `2` | `dense_int4` (`--disable-dense-int4`) | Dense / dual `INT4` output planes (`--disable-int4` sets both bits `1` and `2`) |
| `3` | `fp8` (`--disable-fp8`) | `FP8` (`E4M3` / `E5M2`) output planes |
| `4` | `int8` (`--disable-int8`) | `INT8` / `UINT8` output planes |
| `5` | `bf16` (`--disable-bf16`) | `BF16` compressed output planes (`BF16 two-plane` `subfmt 32`, etc.) |
| `6` | `fp16` (`--disable-fp16`) | `FP16` compressed output planes |
| `7` | `fp32` (`--disable-fp32`) | `FP32` compressed output planes |
| `8` | `f64` (`--disable-f64`) | `FP64` compressed output planes |

### Offline Quantization vs. Runtime Enforcement
- **Offline (`quantize-model --disable-<dtype>` — recommended):** The offline cascade selector skips every candidate encoding whose bit is set in `DisabledDtypesMask`. If no allowed compressed format beats native size and latency, the tensor is stored **verbatim as `Passthrough`** (`stored_bytes == native_bytes`), and the active mask is stamped into each tensor's `64`-byte `TensorRuntimeDesc`.
- **Runtime (`BITLOCK_DISABLE_DTYPES` / `LSI4_DISABLE_DTYPES` on an already-quantized checkpoint):**
  1. At runtime init, BitLock resolves `effective_disabled_mask` from CLI/C-ABI options + environment variables and bitwise-ORs it with each tensor's stamped descriptor mask (`effective_mask = runtime_mask | desc.disabled_dtypes_mask`).
  2. `effective_mask` is part of the compiled plan cache key (`V3PlanKey`), so toggling a flag never reuses an older cached GPU plan.
  3. During GPU plan binding (Vulkan & HIP), every compressed plane and tile subformat is checked against `effective_mask`. If an already-compressed plane uses a now-disabled dtype, the fast GPU compressed kernel is **blocked** (`Disallowed`), and BitLock falls back gracefully to its lossless decode/reference path — preserving `100%` bit-exact outputs at reduced speed instead of crashing.
  4. **Takeaway:** Use runtime `BITLOCK_DISABLE_DTYPES` as a safety kill-switch or A/B debug toggle; use offline `quantize-model --disable-<dtype>` when you want full native GPU speed on disabled dtypes via `Passthrough`.

### How `Passthrough` Works
A tensor stays verbatim **`Passthrough`** (`ENC_PASSTHROUGH`, zero compression overhead, `stored_bytes <= native_bytes`) whenever any of four conditions holds:
1. **Explicitly disabled:** Its dtype was excluded via `--disable-*` at offline quantization time (or `FP4` was left at its default-off setting on non-FP4 GPUs).
2. **Roofline size/speed gate:** The offline selector proved that no allowed compressed tile format simultaneously shrinks total bytes (`compressed + GPU exec metadata < native_bytes`) **and** beats native GPU latency (`T_candidate <= T_native`).
3. **Strict-mode preservation:** `--accuracy-mode strict` (`--bitwise-strict`) encounters weight patterns (such as distinct `NaN` payloads or non-canonical `-0.0` where strict bitwise preservation would exceed native bytes).
4. **Role policy:** Small 1D normalization scales/biases (`RMSNorm`/`LayerNorm`), MoE router gates, and tiny metadata tensors stay unquantized verbatim because compressing them saves negligible bytes and adds dispatch overhead.

At runtime, **`Passthrough` tensors run directly on native GPU paths** — never unpacked through scratch buffers and unaffected by disabling compressed output dtypes:
- **On Vulkan `1.3+` (`BF16`):** Unquantized `BF16` `Passthrough` dense layers (decode & prefill) and `MoE` experts execute through BitLock's **pure-integer `0 OpTypeFloat` `Passthrough` shaders** (`gemv_gemm_bf16_passthrough_int` / `NativeBf16TwoPlane` `VulkanBf16TwoPlaneMoeExpertsPlan`), producing bit-for-bit identical (`0 / 192` flips) outputs to quantized `BF16 two-plane`.
- **On Vulkan `1.3+` (other dtypes):** Unquantized `FP16`, `FP32`, `FP8`, `INT8`, `GPTQ`, and `NVFP4` `Passthrough` tensors execute directly on native Vulkan `1.3+` compute shaders (`0` PyTorch/ROCm/CUDA required).

---

## 6. Key Environment Variables

Set relocation paths explicitly whenever moving binaries outside the repository tree:

- **`LSI4_VULKAN_BIN_DIR`** *(default: `<repo>/gpu_vulkan/bin`, `<exe_dir>/gpu_vulkan/bin`, or `<exe_dir>/../share/bitlock/gpu_vulkan/bin`)* — Override if `.spv` shaders and `manifest.json` live in a custom directory.
- **`LSI4_VULKAN_DEVICE`** *(default: `auto`, prioritizing `Discrete > Integrated > Virtual > CPU`)* — Select GPU index (`0`, `1`) or name substring (`R9700`, `llvmpipe`).
- **`LSI4_VULKAN_LIB`** *(default: system `libvulkan` + macOS Homebrew / `$VULKAN_SDK`)* — Custom `libvulkan.so.1` / `vulkan-1.dll` / `libMoltenVK.dylib` path.
- **`BITLOCK_BACKEND` (`LSI4_BACKEND`)** *(default: `auto`, probing `Vulkan -> HIP -> CPU`)* — Force `vulkan` (`vk`), `hip`, or `cpu`.
- **`BITLOCK_DISABLE_DTYPES` (`LSI4_DISABLE_DTYPES`)** *(default: host arch default)* — Comma-separated runtime/quantize dtype disable list (e.g., `bf16,fp4`); see [§5](#5-disabling-dtypes--passthrough-behavior).
- **`BITLOCK_MAX_MEMORY` / `BITLOCK_VRAM_MAX`** *(default: `auto`)* — Cap host RAM (`512M`–`60G`) or GPU VRAM residency (`~85%` free VRAM when `auto`).
- **`BITLOCK_THREADS` (`LSI4_THREADS`)** *(default: `auto`)* — Override offline CPU worker count for `quantize-model`, `quantize`, `verify`, and `dequantize` (`auto` caps at `<= 80%` of CPU threads and strictly within the RAM budget).
- **`BITLOCK_LIB_PATH` (`LSI4_LIB_PATH`)** *(default: `<repo>/engine/target/release`)* — Locate `liblsi4.so` / `.dylib` / `.dll` for Python integrations.
- **`BITLOCK_HIP_LIB` / `BITLOCK_HIPBLASLT_LIB`** *(default: auto-probed)* — Explicit `libamdhip64.so.7` / `amdhip64.dll` and `libhipblaslt.so.1` / `hipblaslt.dll` paths when `/opt/rocm` is absent.
- **`LSI4_VULKAN_FORCE_{TIER,STORAGE}` & `LSI4_VULKAN_{SUBGROUP_SIZE,LOCAL_SIZE_X}`** *(default: `auto`)* — Diagnostic overrides (`{a,b,c}`, `{full,core13}`, subgroup `{8..128}`, workgroup `{64,128,256}`) for cross-vendor testing.

---

## 7. Building From Source (`--offline`) & Proof Replay

All components build completely offline:

```bash
# 1. Compile & audit all 268 legacy + 58 next_gen/bf16 Vulkan 1.3 / SPIR-V 1.6 shaders (326 active) + self-tests
#    Requires: glslc, spirv-val, spirv-dis
PYTHONDONTWRITEBYTECODE=1 python3 -B gpu_vulkan/build_and_audit.py --require-shaders
PYTHONDONTWRITEBYTECODE=1 python3 -B gpu_vulkan/build_and_audit.py --self-test
PYTHONDONTWRITEBYTECODE=1 python3 -B gpu_vulkan/next_gen/build_and_audit.py

# 2. Build Rust CLI (`bitlock` / `lsi4`) & C-ABI library (`liblsi4.so`) + unit tests
CARGO_BUILD_JOBS=8 cargo build --manifest-path engine/Cargo.toml --release --offline
LSI4_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" CARGO_BUILD_JOBS=8 \
  cargo test --manifest-path engine/Cargo.toml --release --lib --offline -- --test-threads=1 --skip backends::cpu

# 3. (Optional — AMD RDNA 4 HIP) Audit all 119 RDNA 4 Wave32 .hsaco kernels
PYTHONDONTWRITEBYTECODE=1 python3 -B gpu_amd/build_and_audit.py --rdna4-only

# 4. (Optional — Lean 4.35.0) Cold-build & kernel-check all 742 theorems (Init-only, 0 sorryAx)
(cd proofs && LEAN_NUM_THREADS=4 LAKE_JOBS=4 lake build --no-ansi && \
  LEAN_NUM_THREADS=4 lake env leanchecker --fresh LosslessSparseInt4)
```

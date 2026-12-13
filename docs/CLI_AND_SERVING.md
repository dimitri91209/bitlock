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
from lsi4_hf import load_lsi4_CausalLM

model, tokenizer = load_lsi4_CausalLM(
    "./models/OLMoE-1B-7B-0924-Instruct-bitlock",
    backend="vulkan",  # or "hip" on AMD RDNA 4
    device="cuda",
)
```

---

## 2. Serving (`vLLM`, `Transformers Serve`, `OpenCode`, `Lemonade`)

Generate ready-to-run launcher scripts and JSON configs in one command:

```bash
./engine/target/release/bitlock emit-configs \
  --config bitlock.yaml \
  --model ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
  --model-id olmoe-1b-7b-bitlock \
  --backend vulkan --host 127.0.0.1 --port 8096 --out-dir runtime_configs
```

- **`vLLM` (`integrations/lsi4_vllm`):** Serves `--quantization lsi4` using zero-copy Linux `DMA-BUF` PyTorch `<->` Vulkan memory sharing (`0` PCIe bounce copies):
  ```bash
  PYTHONPATH="$PWD/integrations:${PYTHONPATH:-}" \
  LSI4_BACKEND=vulkan LSI4_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" \
    vllm serve ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
    --quantization lsi4 --dtype bfloat16 --max-model-len 4096
  ```
- **`Transformers Serve` / `OpenCode` / `Lemonade`:** Run `bash runtime_configs/run_transformers_lsi4_serve.sh` and point `OpenCode` (`runtime_configs/opencode.json`) or `Lemonade` (`runtime_configs/register_lemonade_lsi4.sh`) at the local OpenAI-compatible endpoint. A standalone zero-Python Rust `bitlock serve` server is on the roadmap.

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

*(Note: `ExactFunnel` `Plane-B` vocabulary tails stay in host-mapped RAM and do not consume discrete GPU VRAM.)*

---

## 4. CLI Subcommands & Policies

Precedence order: `BITLOCK_*` env vars `<` `--config bitlock.yaml` `<` CLI flags.

- **`quantize-model`** — Quantize a `.safetensors` directory or file (`--input`, `--output`, `--accuracy-mode compact|strict`, `--max-memory`, `--threads`, `--roofline-passthrough`).
- **`verify`** — Bit-for-bit lossless verification against the unmodified original `.safetensors` (`--input`, `--original`, `--with-inspect`, `--max-memory`, `--threads`).
- **`inspect`** — Emit JSON breakdown of per-tensor formats, `Plane-A`/`Plane-B` sizes, and compression ratios.
- **`dequantize`** — Reconstruct bit-exact native `.safetensors` shards from a quantized checkpoint (`--max-memory`, `--threads`).
- **`gpu-verify`** — Run built-in hardware dequant, `ExactFunnel`, `NVFP4`, and parity self-tests (`--backend vulkan|hip|both`).
- **`model-bench`** — Pure-Rust `Lsi4ModelRunner` greedy generation and throughput benchmark (`--model`, `--backend vulkan`, `--graph`).
- **`emit-configs`** — Generate `vLLM`, `Transformers Serve`, `OpenCode`, and `Lemonade` configs.
- **`quantize` / `slice-safetensors` / `cpu-bench`** — Single-shard `.lsi4` stream quantizer, tensor slicing helper, and host codec microbenchmark.

### Accuracy & Output-Dtype Policies
- **`--accuracy-mode compact` (default):** Multi-slice integer tiles (`U-D2P-BF16(4)` `subfmt 32` for `BF16`), `-0.0 -> +0.0` dot-invariant canonicalization, and Two-Plane `ExactFunnel` on `lm_head`.
- **`--accuracy-mode strict` (`--bitwise-strict`):** Preserves `-0.0`, subnormals, `±Inf`, and distinct `NaN` bit payloads everywhere.
- **`--fp4` & `--disable-*`:** `FP4` (`E2M1`) output planes default off on GPUs without native `FP4` cores (`--fp4=true` enables them; existing `NVFP4` checkpoints always run losslessly). Lock out individual tiers with `--disable-{fp4,int4,sparse-int4,dense-int4,fp8,int8,bf16,fp16,fp32,f64}`.

### Automatic CPU & RAM-Capped Multithreading (`--threads` / `--max-memory`)
- **Cross-platform live RAM detection (`0` extra crates):** Queries native OS available RAM on Linux/Android (`/proc/meminfo` `MemAvailable` + `cgroup v2` `memory.max`), macOS (Mach `host_statistics64` / `sysctlbyname`), and Windows (`kernel32::GlobalMemoryStatusEx`), falling back safely when unavailable.
- **Exact integer worker cap:** By default (`--threads auto`), BitLock builds a scoped `rayon` thread pool sized to `min(max(floor(4 * cpus / 5), 1), max(floor(effective_ram_budget / 256 MiB), 1))` — utilizing up to `80%` of logical CPU threads while keeping peak RSS strictly within `min(live_avail_ram, --max-memory)` and leaving Rayon's global pool untouched.
- **Explicit override & determinism:** Pass `--threads <N>`, `BITLOCK_THREADS=<N>`, or `threads: <N>` in `bitlock.yaml` to request a specific worker count (still clamped to `>= 1` and the RAM-safe ceiling `ram_cap`). All output `.safetensors` / `.lsi4` files are written in deterministic tensor/tile order so `N`-thread output matches `1`-thread output byte-for-byte (`resolved_threads` is reported in JSON summaries).

---

## 5. Key Environment Variables

Set relocation paths explicitly whenever moving binaries outside the repository tree:

- **`LSI4_VULKAN_BIN_DIR`** *(default: `<repo>/gpu_vulkan/bin`)* — Required outside the repo tree so compiled `.spv` shaders and `manifest.json` are found.
- **`LSI4_VULKAN_DEVICE`** *(default: first discrete GPU)* — Select GPU index (`0`, `1`) or name substring (`R9700`, `llvmpipe`).
- **`LSI4_VULKAN_LIB`** *(default: system `libvulkan`)* — Custom `libvulkan.so.1` / `vulkan-1.dll` / `libMoltenVK.dylib` path.
- **`BITLOCK_BACKEND` (`LSI4_BACKEND`)** *(default: `auto`)* — Force `vulkan` or `hip`.
- **`BITLOCK_MAX_MEMORY` / `BITLOCK_VRAM_MAX`** *(default: `auto`)* — Cap host RAM (`512M`–`60G`) or GPU VRAM residency (`~85%` free VRAM when `auto`).
- **`BITLOCK_THREADS` (`LSI4_THREADS`)** *(default: `auto`)* — Override offline CPU worker count for `quantize-model`, `quantize`, `verify`, and `dequantize` (`auto` caps at `<= 80%` of CPU threads and strictly within the RAM budget).
- **`BITLOCK_LIB_PATH` (`LSI4_LIB_PATH`)** *(default: `<repo>/engine/target/release`)* — Locate `liblsi4.so` / `.dylib` / `.dll` for Python integrations.
- **`BITLOCK_HIP_LIB` / `BITLOCK_HIPBLASLT_LIB`** *(default: auto-probed)* — Explicit `libamdhip64.so.7` / `libhipblaslt.so.1` paths when `/opt/rocm` is absent.
- **`LSI4_VULKAN_FORCE_{TIER,STORAGE}` / `SUBGROUP_SIZE` / `LOCAL_SIZE_X`** *(default: `auto`)* — Diagnostic overrides (`{a,b,c}`, `{full,core13}`, subgroup `{8..128}`, workgroup `{64,128,256}`) for cross-vendor testing.

---

## 6. Building From Source (`--offline`) & Proof Replay

All components build completely offline:

```bash
# 1. Compile & audit all 275 Vulkan 1.3 / SPIR-V 1.6 shaders (114 0-OpTypeFloat) + 27 self-tests
#    Requires: glslc, spirv-val, spirv-dis
PYTHONDONTWRITEBYTECODE=1 python3 -B gpu_vulkan/build_and_audit.py --require-shaders
PYTHONDONTWRITEBYTECODE=1 python3 -B gpu_vulkan/build_and_audit.py --self-test

# 2. Build Rust CLI (`bitlock` / `lsi4`) & C-ABI library (`liblsi4.so`) + unit tests
CARGO_BUILD_JOBS=8 cargo build --manifest-path engine/Cargo.toml --release --offline
LSI4_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" CARGO_BUILD_JOBS=8 \
  cargo test --manifest-path engine/Cargo.toml --release --lib --offline -- --test-threads=1 --skip backends::cpu

# 3. (Optional — AMD RDNA 4 HIP) Audit all 119 RDNA 4 Wave32 .hsaco kernels
PYTHONDONTWRITEBYTECODE=1 python3 -B gpu_amd/build_and_audit.py --rdna4-only

# 4. (Optional — Lean 4.35.0) Cold-build & kernel-check all 620 theorems (Init-only, 0 sorryAx)
(cd proofs && LEAN_NUM_THREADS=4 LAKE_JOBS=4 lake build --no-ansi && \
  LEAN_NUM_THREADS=4 lake env leanchecker --fresh LosslessSparseInt4)
```

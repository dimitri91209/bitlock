<p align="center">
  <img src="assets/bitlock-banner.svg" alt="BitLock — Bit-Exact Weight Compression & Zero-Decompression GPU Runtime" width="100%">
</p>

# BitLock

> [!WARNING]
> **Pre-Alpha Software:** Runtime APIs, shader sets, tile layouts, and supported model architectures may change at any time. GitHub Releases are cut at periodic checkpoints and generally lag behind `main`. Hardware performance reports from non-RDNA-4 GPUs (NVIDIA, Intel Arc, Apple Silicon, AMD RDNA 2/3, mobile) are very welcome via GitHub Issues.

> [!NOTE]
> **`BF16` Status (`v0.4.0` / `main`):** Pure-integer `BF16 two-plane` (`subfmt 32`) is active and end-to-end verified on Vulkan `1.3+` across all `BF16` models (`Qwen3-8B`, `OLMoE-1B-7B`, `TinyLlama-1.1B`, and `27/27` multimodal/MoE cases) with `0 / 192` flips vs. unquantized pure-integer Vulkan Native. (If you are still on `v0.3.2`, upgrade to `v0.4.0` / `main` and re-quantize `BF16` checkpoints with `--accuracy-mode compact`.)

**BitLock** `v0.4.0` (`bitlock` / `lsi4` v0.3 container) is a **data-free, bit-exact weight compressor and zero-decompression Vulkan `1.3+` GPU runtime** for `.safetensors` models across **`FP32`**, **`FP16`**, **`BF16`**, **`FP8`** (`E4M3` / `E5M2`), **`INT8`**, **`GPTQ` / `AWQ` `INT4`**, and **`NVFP4`**.

**Docs & Proofs:** [Architecture & Math](docs/ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARKS.md) · [CLI & Serving](docs/CLI_AND_SERVING.md) · [Disabling Dtypes & Passthrough](docs/CLI_AND_SERVING.md#5-disabling-dtypes--passthrough-behavior) · [`633` Lean `4.35.0` Theorems (`0` `sorryAx`)](proofs/README.md) · [Accumulator Law](proofs/ACCUMULATOR_WIDTH_REFERENCE.md) · [`275` Vulkan SPIR-V Shaders (`126` enforced / `153` actual `0 OpTypeFloat`)](gpu_vulkan/VULKAN_SPIRV_AUDIT.json) · [Known Issues](KNOWN_ISSUES.md) · [DOI](https://doi.org/10.5281/zenodo.24671233) · [Apache-2.0](LICENSE)

---

## 1. What BitLock Does (Quantization vs. Runtime)

BitLock has **two distinct jobs** that are designed around each other:

### Purpose of BitLock Quantization (Offline, CPU, Data-Free)
- **Shrink weights without losing a single bit:** Instead of rounding weights to lower precision (lossy quantization) or wrapping shards in variable-length bitstreams (`zstd`, `LZ4`, Huffman, `ANS`), BitLock lifts finite floating-point weights into exact dyadic integers (`clz` octave windows + optional lossless `H_64` Walsh–Hadamard rotation over $\mathbb{Z}$) and packs redundant exponent, sign, and zero bits into fixed `256`-byte-aligned `[16 x 64]` GPU tiles.
- **Zero calibration data & strict safety gate:** Compression depends only on the weights themselves. Every tensor is checked offline: if a compressed format cannot simultaneously **reduce bytes** and **beat native GPU latency**, the tensor stays verbatim [`Passthrough`](docs/CLI_AND_SERVING.md#5-disabling-dtypes--passthrough-behavior).
- **Reversible & stackable:** `bitlock verify` / `dequantize` reconstructs the unmodified `.safetensors` weights bit-for-bit (`0` weight error), and BitLock can compress already-quantized `FP8`, `INT8`, `GPTQ INT4`, and `NVFP4` checkpoints further without re-quantizing them.
- **Automatic RAM-safe CPU multithreading:** Offline `quantize-model`, `quantize`, `verify`, and `dequantize` probe live available RAM natively across Linux/Android (`/proc/meminfo` + `cgroup v2`), macOS (Mach `host_statistics64`), and Windows (`GlobalMemoryStatusEx`) and run a scoped `rayon` pool capped at `<= 80%` of CPU threads and strictly within `--max-memory` (with `100%` byte-identical `1`-thread == `N`-thread output; override with `--threads` / `BITLOCK_THREADS`).

### Purpose of the BitLock Runtime (GPU Execution, Vulkan `1.3+`)
- **Execute compressed tiles directly from VRAM:** GPUs stream the smaller `[16 x 64]` integer tiles directly into hardware integer dot-product (`OpSDot`) and Cooperative Matrix (`SINT8` `CoopMat`) units with **zero dense weight unpacking**, zero per-token host syncs, and zero steady-state allocations.
- **Cross-vendor, zero-framework standalone binary:** Runs end-to-end in pure Rust + Vulkan `1.3+` (zero Python, zero PyTorch, zero CUDA/ROCm required), or drops into `vLLM` (via zero-copy Linux `DMA-BUF`) and HuggingFace `transformers`.
- **Eliminate intermediate float rounding in matmuls:** Quantized integer dot products accumulate into Lean-proved narrow **Sticky-LSB integer windows** (`32` / `64` / `128`-bit instead of `4,288`-bit Kulisch superaccumulators) up to a single final IEEE-754 `RNE` cast.

---

## 2. Honest Pros & Cons vs. Standard Methods

| Approach | Typical Size | Accuracy & Data | Runtime Path |
| :--- | :---: | :--- | :--- |
| **Lossy Quantization** (`GGUF` Q4/Q8, `GPTQ`, `AWQ`, `FP8`) | **Much smaller** (`2x–4x`, `4–8 bpw`) | Alters weights; often needs calibration data | Mature, fastest raw token throughput on `4`-bit |
| **Lossless Entropy Coders** (`DFloat11`, Huffman, `ANS`, `zstd`) | **Small** (`~1.2x–1.4x` on `BF16`) | `100%` exact weights; data-free | Requires variable-length bitstream decode / unpack |
| **BitLock** (`BF16 two-plane` / `H_64` Tiles) | **Modest** (`~1.05x–1.35x`, `5%–30%` saved) | `100%` exact weights; data-free; stackable | Direct GPU tile execution (`0` entropy decode, `0` dense unpack) |

### When BitLock Makes Sense
- You want **zero weight degradation** (no perplexity drop, no calibration drift, exact reversibility to original `.safetensors`) while still freeing `~15%–30%` VRAM on `BF16`/`FP32` (or `~5%–12%` on `FP16`/`FP8`/`INT4`) for extra KV-cache context and faster bandwidth-bound decode.
- You want a **single portable checkpoint** that runs across GPU vendors via Vulkan `1.3+` without Python/CUDA/ROCm.

### Real Cons & Current Limitations
- **Modest compression vs. lossy `4`-bit:** BitLock cannot turn a `16 GB` `BF16` model into `4 GB` — physics/entropy caps lossless `BF16` compression near `~23%–30%` (and `~5%–12%` on already-compact `FP16`/`FP8`/`INT4`). Use lossy quantization if you need `2x–4x` shrinkage, or stack BitLock on top of an existing `FP8`/`INT8`/`GPTQ`/`NVFP4` checkpoint.
- **Non-matmul ops are still `FP32` float today:** See the exactness boundary in [§3](#3-exactness-boundary-what-is-bit-exact-today) below.
- **Pre-alpha maturity & hardware coverage:** Live silicon verification is currently concentrated on **AMD RDNA 4 (`gfx1201`)**; NVIDIA, Intel Arc, Apple Silicon (`MoltenVK`), and mobile GPUs are supported via portable Vulkan `1.3+` profiles (`Profile_Core13` / `Profile_Full`) and need broader community benchmarking.
- **Prefill & HIP caveats:** Prefill on some non-`BF16` dtypes still trails vendor BLAS, and the optional RDNA 4 HIP backend (`gpu_amd/rdna4/`) is currently frozen behind Vulkan per [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md).

---

## 3. Exactness Boundary (What Is Bit-Exact Today)

BitLock avoids blanket `"zero flips everywhere"` claims. Here is the exact arithmetic boundary on `main`:

- **Weight storage & round-trip (`bitlock verify` / `dequantize`):** **Mathematically `100%` bit-exact** across all `7` supported input dtypes (`0` byte mismatches vs. unmodified `.safetensors`).
- **Quantized `BF16` matmuls (`BF16 two-plane` `subfmt 32`), `ExactFunnel`, `ConvND` `im2col`, `MoE` Top-`k` combine, & residual adds:** **`100%` pure integer (`0 OpTypeFloat`, `126` statically enforced / `153` actual out of `275` SPIR-V shaders)** up to one final integer `RNE` cast — bit-identical to unquantized pure-integer `Passthrough`.
- **Non-matmul activation backbone (`gpu_vulkan/backbone/`):** **`RMSNorm`, `LayerNorm`, `RoPE`, `Softmax` / tiled online-softmax Attention, `SiLU` / `SwiGLU`, and `GELU` still execute on `FP32` float reductions and SPIR-V hardware transcendentals today.** Because `FP32` accumulation rounds at intermediate steps (causing `FP32 -> BF16/FP16` double-rounding) and SPIR-V transcendentals (`rsqrt`, `exp`, `sin`/`cos`, `erf`, `tanh`) allow `1–4` ULP vendor tolerances, **full cross-vendor end-to-end bitwise determinism is not yet complete** until Roadmap Item `#6` moves the backbone to strict integer math.
- **Token parity vs. PyTorch / `hipBLASLt`:** Standard PyTorch/BLAS matmuls use order-dependent `FP32` accumulation trees, whereas BitLock matmuls use single-RNE integer accumulation. Matching `0` greedy token flips against PyTorch on our test suites is an **empirical verification result**, not a mathematical impossibility of divergence on arbitrary prompts or hardware.

---

## 4. Benchmarks (`AMD Radeon AI PRO R9700`, `Vulkan 1.3+`)

Fresh `main` measurements (`3` reps, `0` PyTorch/ROCm libs, `0` stream syncs, `100%` bit-exact `bitlock verify` on every checkpoint). Full prefill (`TTFT@128`), `HF + PyTorch ROCm` comparison, and exact parity breakdown live in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**:

| Model (`Dtype`) | Disk (`Saved`) | Vulkan Decode (`Eager / Graph`) | vs. VK Native |
| :--- | :---: | :---: | :---: |
| **`Qwen3-8B`** (`BF16`) | `16.4 -> 11.9 GB` (`-27.3%`) | **`23.5 / 23.7 tok/s`** | **`1.91x`** |
| **`OLMoE-1B-7B`** (`BF16`, `64` exp) | `13.8 -> 10.0 GB` (`-27.9%`) | **`110.5 / 113.4 tok/s`** | **`3.73x`** |
| **`TinyLlama-1.1B`** (`BF16`) | `2.20 -> 1.59 GB` (`-27.9%`) | **`128.0 / 131.4 tok/s`** | **`1.91x`** |
| **`Pythia-410M`** (`FP16`) | `911 -> 846 MB` (`-7.1%`) | **`237.4 / 247.2 tok/s`** | **`2.05x`** |
| **`TinyLlama-1.1B`** (`FP32`) | `4.40 -> 3.85 GB` (`-12.6%`) | **`72.3 / 73.1 tok/s`** | **`2.11x`** |
| **`TinyLlama-1.1B`** (`FP8 E4M3`) | `1.23 -> 1.10 GB` (`-10.3%`) | **`115.6 / 117.4 tok/s`** | **`1.17x`** |
| **`TinyLlama-1.1B`** (`W8A8 INT8`) | `1.23 -> 1.16 GB` (`-5.9%`) | **`107.8 / 110.0 tok/s`** | **`1.27x`** |
| **`TinyLlama-1.1B`** (`GPTQ INT4`) | `768 -> 696 MB` (`-9.4%`) | **`126.9 / 130.1 tok/s`** | **`1.54x`** |
| **`TinyLlama-1.1B`** (`NVFP4`) | `807 -> 735 MB` (`-9.0%`) | **`146.1 / 149.3 tok/s`** | **`1.50x`** |

- **Parity:** All **`9 / 9`** checkpoints (`23/23` standard cases incl. `512M` multi-chunk + `OLMoE-1B-7B` + `Qwen3-8B`) matched unquantized Vulkan Native **`0 / 192` flips** (Eager & Graph, `0` ties; `Qwen3-8B`, `Pythia-410M`, `FP32`, `W8A8`, and `GPTQ` also matched stock PyTorch Ref `0` flips), and **`27 / 27`** universal multimodal, diverse MoE, and pure-GPU `lsi4_vllm` cases passed with `0` divergences.
- **Static Gates:** `633` Lean `4.35.0` theorems (`0` `sorryAx`), `275` Vulkan SPIR-V shaders (`126` enforced / `153` actual `0 OpTypeFloat`), `27/27` self-tests, `0` unlocked math-hazard findings.

---

## 5. Quick Start

Build offline (`--offline`, no network required), quantize a `.safetensors` directory on CPU, verify bit-exact weight round-trip, and run on Vulkan `1.3+`:

```bash
# 1. Build Rust CLI (`bitlock`) & C-ABI library (`liblsi4.so`)
CARGO_BUILD_JOBS=8 cargo build --manifest-path engine/Cargo.toml --release --offline

# 2. Quantize any HuggingFace .safetensors checkpoint offline (data-free)
./engine/target/release/bitlock quantize-model \
  --input ./models/OLMoE-1B-7B-0924-Instruct \
  --output ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
  --max-memory 32G --accuracy-mode compact

# 3. Verify 100% bit-exact weight reconstruction vs. unmodified original
./engine/target/release/bitlock verify \
  --input ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
  --original ./models/OLMoE-1B-7B-0924-Instruct --with-inspect

# 4. Run built-in GPU self-test & benchmark on Vulkan 1.3+
LSI4_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" \
  ./engine/target/release/bitlock gpu-verify --backend vulkan

LSI4_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" \
  ./engine/target/release/bitlock model-bench \
  --model ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
  --backend vulkan --graph --gen-tokens 64 --max-seq-len 2048
```

For **`vLLM`**, **HuggingFace `transformers`**, **`OpenCode` / `Lemonade`**, **KV-cache sizing**, **all CLI flags**, **environment variables**, and **shader/Lean rebuild steps**, see **[`docs/CLI_AND_SERVING.md`](docs/CLI_AND_SERVING.md)**.

---

## 6. Supported Platforms & Backends

One quantized `.safetensors` directory runs unmodified across all targets (`0` format forks):

| Platform / GPU | Backend | Status |
| :--- | :---: | :---: |
| **Linux — AMD RDNA 4 (`gfx1201`/`1200`)** | `vulkan`, `hip` | Hardware Certified |
| **Linux / Windows — NVIDIA, AMD RDNA 2/3, Intel Arc** | `vulkan` | Supported (`Vulkan 1.3+`) |
| **macOS — Apple Silicon (`M1`–`M4` via `MoltenVK`)** | `vulkan` | Supported (`Profile_Core13`) |
| **Mobile — Adreno & Arm Mali / Immortalis** | `vulkan` | Supported (`Vulkan 1.3+`) |
| **CPU-Only / Headless CI — Mesa `lavapipe`** | `vulkan` | Software ICD |

*(Offline `quantize-model`, `verify`, `inspect`, and `dequantize` run natively on `x86_64` / `aarch64` CPUs across Linux, Android, macOS, and Windows with automatic `<= 80%` CPU / RAM-capped multithreading. Dedicated `Zen 4 AVX-512 VNNI` and `CDNA 3/4` Wave64 inference ports are on the roadmap.)*

---

## 7. Roadmap & License

1. **Native Rust HTTP Server (`bitlock serve`):** Zero-Python OpenAI-compatible `/v1/chat/completions` & `/v1/completions` with streaming SSE and continuous batching.
2. **Quantized KV-Cache Dtypes:** Optional `FP8`, `INT8`, and `INT4` static/paged KV caches alongside native `BF16`/`FP16`/`FP32`.
3. **Dedicated Architecture Ports:** Native `AMD Instinct CDNA 3/4` (`gfx942`/`gfx950` Wave64 `MFMA`) and host `CPU` (`Zen 4 AVX-512 VNNI`) + hybrid GPU/Host-RAM MoE expert offload.
4. **AMD RDNA 4 HIP Alignment (`gpu_amd/rdna4/`):** Resolve the `4` frozen HIP rounding/CSR items in [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) to match Vulkan `1.3+`.
5. **Prefill & `BF16 two-plane` Throughput Optimization:** Close remaining prefill gaps across `BF16`, `FP16`, `FP8`, and `INT4` checkpoints and expand multi-vendor GPU tuning.
6. **Pure-Integer (`0 OpTypeFloat`) Activation & Transcendental Backbone:** Replace the remaining `FP32` accumulators and hardware transcendentals in `gpu_vulkan/backbone/` (`RMSNorm`, `LayerNorm`, `RoPE`, `Softmax`/Attention, `SiLU`/`SwiGLU`, `GELU`) with Lean-certified pure-integer arithmetic for true end-to-end cross-vendor bitwise determinism.

### License
Licensed under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Copyright (c) 2026 BitLock Maintainers & Contributors.

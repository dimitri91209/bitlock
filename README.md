<p align="center">
  <img src="assets/bitlock-banner.svg" alt="BitLock — Bit-Exact Weight Compression & Zero-Decompression GPU Runtime" width="100%">
</p>

# BitLock

> [!WARNING]
> **Pre-Alpha Software:** Runtime APIs, shader sets, tile layouts, and supported model architectures may change at any time. GitHub Releases are cut at periodic checkpoints and generally lag behind `main`. Hardware performance reports from non-RDNA-4 GPUs (NVIDIA, Intel Arc, Apple Silicon, AMD RDNA 2/3, mobile) are very welcome via GitHub Issues.

> [!NOTE]
> **`BF16` Status (`v0.5.0` / `main`):** Pure `BF16` checkpoints auto-route to `gpu_vulkan/next_gen/bf16/` (**`FormatId 10` `SubtractiveSevenOctave`**, keeping untied `lm_head >= 8192` on `Format 2` `8p2 ExactFunnel`) inside the unified `Lsi4ModelRunner` (`3` MoE `subfmt 32` shaders retired to `gpu_vulkan/dead_shaders/`; `11` non-MoE `subfmt 32` shaders retained temporarily for mixed-dtype `BF16` `embed_tokens`/`lm_head`). All **`9/9`** checkpoints match **`0/192`** flips and `0` ties vs. unquantized pure-integer Vulkan Native using direct single-step `FP32` `lm_head` + router logits (see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)).

**BitLock** `v0.5.0` (`bitlock` / `lsi4` v0.3 container) is a **data-free, bit-exact weight compressor and zero-decompression Vulkan `1.3+` GPU runtime** for `.safetensors` models across **`FP32`**, **`FP16`**, **`BF16`**, **`FP8`** (`E4M3` / `E5M2`), **`INT8`**, **`GPTQ` / `AWQ` `INT4`**, and **`NVFP4`**.

**Docs & Proofs:** [Architecture & Math](docs/ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARKS.md) · [CLI & Serving](docs/CLI_AND_SERVING.md) · [Disabling Dtypes & Passthrough](docs/CLI_AND_SERVING.md#5-disabling-dtypes--passthrough-behavior) · [`742` Lean `4.35.0` Theorems (`0` `sorryAx`)](proofs/README.md) · [Accumulator Law](proofs/ACCUMULATOR_WIDTH_REFERENCE.md) · [`326` Vulkan SPIR-V Shaders (`268` legacy + `58` `next_gen/bf16/`)](gpu_vulkan/VULKAN_SPIRV_AUDIT.json) · [Known Issues](KNOWN_ISSUES.md) · [DOI](https://doi.org/10.5281/zenodo.24671233) · [Apache-2.0](LICENSE)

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
- **Quantized `BF16` matmuls (`FormatId 10` `SubtractiveSevenOctave` & `subfmt 32`), `ExactFunnel`, `ConvND` `im2col`, `MoE` Top-`k` combine, & residual adds:** **`100%` pure integer (`0 OpTypeFloat`, `186` legacy `spv_PURE_INTEGER`/`spv_QUANTIZED_INT_DOT`/`spv_PASSTHROUGH` + `58` `next_gen/bf16/` = `244` of `326` active SPIR-V `1.6` shaders)** up to one final integer `RNE` cast — bit-identical to unquantized pure-integer `Passthrough`.
- **Non-matmul activation backbone (`gpu_vulkan/backbone/`):** **`RMSNorm`, `LayerNorm`, `RoPE`, `Softmax` / tiled online-softmax Attention, `SiLU` / `SwiGLU`, and `GELU` still execute on `FP32` float reductions and SPIR-V hardware transcendentals today.** Because `FP32` accumulation rounds at intermediate steps (causing `FP32 -> BF16/FP16` double-rounding) and SPIR-V transcendentals (`rsqrt`, `exp`, `sin`/`cos`, `erf`, `tanh`) allow `1–4` ULP vendor tolerances, **full cross-vendor end-to-end bitwise determinism is not yet complete** until Roadmap Item `#2` eliminates remaining float ops / moves the backbone to strict integer math.
- **Token parity vs. PyTorch / `hipBLASLt`:** Standard PyTorch/BLAS matmuls use order-dependent `FP32` accumulation trees, whereas BitLock matmuls use single-RNE integer accumulation. Matching `0` greedy token flips against PyTorch on our test suites is an **empirical verification result**, not a mathematical impossibility of divergence on arbitrary prompts or hardware.

---

## 4. Benchmarks (`AMD Radeon AI PRO R9700`, `Vulkan 1.3+`)

Fresh **zero-env-var** `256`-token shared-question measurements via plain `bitlock quantize-model` + `bitlock model-bench --backend vulkan --graph --gen-tokens 256 --iters 3 --max-seq-len 1024` (same question for every model; **`FormatId 10`** scales its speculative burst dynamically up to **`N = 16`**, lifting throughput substantially on longer prompts/responses vs. short `32`-token windows). Full responses, standard `32t` suite, `TTFT @ 128`, and `0 / 192` parity breakdown live in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**:

| Model (`Dtype`) | Disk (`Saved`) | **BitLock `256t` Graph** | vs. `HF` (`E / G`) | vs. `VK Nat` | Flips (`16t` / `192t`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-8B`** (`BF16`, `FormatId 10`) | `16.38 -> 11.94 GB` (`-27.1%`) | **`35.48 tok/s`**<sup>*</sup> | **`1.15x / 1.20x`** | **`2.77x`** | **`0 / 16`** · **`0 / 192`** |
| **`OLMoE-1B-7B`** (`BF16`, `64` exp, `FormatId 10`) | `13.84 -> 9.95 GB` (`-28.1%`) | **`115.44 tok/s`**<sup>*</sup> | **`1.79x / —`** | **`3.71x`** | **`0 / 16`** · **`0 / 192`** |
| **`TinyLlama-1.1B`** (`BF16`, `FormatId 10`<sup>†</sup>) | `2.20 -> 1.60 GB` (`-27.5%`) | **`142.63 tok/s`**<sup>*</sup> | **`1.13x / 1.11x`** | **`2.03x`** | **`0 / 16`** · **`0 / 192`** |
| **`Pythia-410M`** (`FP16`) | `911 -> 846 MB` (`-7.1%`) | **`134.48 tok/s`** | `0.82x / 0.54x` | **`1.60x`** | **`0 / 16`** · **`0 / 192`** |
| **`TinyLlama-1.1B`** (`FP32`, `rocBLAS`) | `4.40 -> 3.85 GB` (`-12.6%`) | **`62.95 tok/s`** | **`1.65x / 1.61x`** | **`1.96x`** | **`0 / 16`** · **`0 / 192`** |
| **`TinyLlama-1.1B`** (`FP8 E4M3`, `_scaled_mm`) | `1.23 -> 1.10 GB` (`-10.3%`) | **`125.09 tok/s`** | **`1.45x / 1.08x`** | **`1.19x`** | **`0 / 16`** · **`0 / 192`** |
| **`TinyLlama-1.1B`** (`W8A8 INT8`, `_int_mm`) | `1.23 -> 1.16 GB` (`-5.9%`) | **`116.61 tok/s`** | **`2.39x / 1.56x`** | **`1.30x`** | **`0 / 16`** · **`0 / 192`** |
| **`TinyLlama-1.1B`** (`GPTQ INT4`) | `768 -> 696 MB` (`-9.4%`) | **`139.90 tok/s`** | *Unsupported* | **`1.60x`** | **`0 / 16`** · **`0 / 192`** |
| **`TinyLlama-1.1B`** (`NVFP4`, `--fp4=true`) | `807 -> 735 MB` (`-9.0%`) | **`162.33 tok/s`** | *Unsupported* | **`1.57x`** | **`0 / 16`** · **`0 / 192`** |

*(<sup>*</sup> Mode-A speculative burst scales dynamically up to `N = 16` (`K = 15`) on dense `BF16` models (`N = 8` on `>= 32`-expert MoE); longer prompts/responses achieve higher `tok/s` than the short `13t / 32t` suite window (`Qwen3-8B`: `27.46 -> 35.48 tok/s`). <sup>†</sup> Chat-formatted prompt across all three engines so `TinyLlama-1.1B BF16` generates a full `256`-token reply instead of stopping at `</s>` on token `1`. `HF + PyTorch ROCm` baselines ran with proper `ROCM_PATH` / `LD_LIBRARY_PATH`, `rocBLAS` on `FP32`, `torch._scaled_mm` on `FP8`, and `torch._int_mm` on `INT8` (`OLMoE` `CUDAGraph` blocked by stock `OlmoeExperts`; `GPTQ`/`NVFP4` have no stock PyTorch ROCm kernel on `gfx1201`).)*

- **Parity:** All **`9 / 9`** checkpoints achieved **`0 / 192`** greedy flips and `0` ties vs. unquantized pure-integer Vulkan Native (`Eager` & `Graph`, direct single-step `FP32` `lm_head` + router logits).
- **Static Gates:** **`742`** Lean `4.35.0` theorems (`184` Primary + `558` Supporting, `0` `sorryAx`, `leanchecker --fresh: 0`), **`326`** active Vulkan SPIR-V shaders (**`268`** legacy `manifest.json` 1:1 + **`58`** `gpu_vulkan/next_gen/bf16/` `0 OpTypeFloat` RADV `gfx1201` gates), `--self-test: PASS`, `0` unlocked math-hazard findings.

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

# 5. Start the offline OpenAI-compatible server + browser UI (add --lan for phone/LAN access)
LSI4_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" \
  ./engine/target/release/bitlock --serve \
  --models-dir ./models --port 8096 --open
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

1. **Non-Greedy Runtime Support:** Add stochastic sampling (`temperature > 0`, `top_p`, `top_k`, `min_p`, `repetition_penalty`) with separate-file top-`K` `ExactFunnel` shaders and `100%` `BF16` speculative rejection sampling (keeping the greedy `K = 1` fast path untouched; see [`PLAN_STOCHASTIC_SPEC_DECODE.md`](PLAN_STOCHASTIC_SPEC_DECODE.md)).
2. **Eliminate Remaining Float Ops / Cryptographically Exact Cross-Vendor Runtime:** Remove remaining `FP32` reductions and hardware transcendentals in `gpu_vulkan/backbone/` (`RMSNorm`, `LayerNorm`, `RoPE`, `Softmax`/Attention, `SiLU`/`SwiGLU`, `GELU`) to deliver either mathematically guaranteed bit-exact output across all supported Vulkan `1.3+` vendors or pure-integer exactness wherever non-float backbone execution is performance-viable.
3. **Quantized KV-Cache Dtypes:** Optional `FP8`, `INT8`, and `INT4` static/paged KV caches alongside native `BF16`/`FP16`/`FP32`.
4. **Dedicated Architecture Ports:** Native `AMD Instinct CDNA 3/4` (`gfx942`/`gfx950` Wave64 `MFMA`) and host `CPU` (`Zen 4 AVX-512 VNNI`) + hybrid GPU/Host-RAM MoE expert offload.
5. **AMD RDNA 4 HIP Alignment (`gpu_amd/rdna4/`):** Resolve the `4` frozen HIP rounding/CSR items in [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) to match Vulkan `1.3+`.
6. **Prefill, `FormatId 10` & Multi-Vendor Throughput Optimization:** Close remaining `Qwen3-8B` / `FP16` / `FP8` / `INT4` prefill & decode gaps (and `TinyLlama` eager per-token command-buffer overhead), add CLI overrides for individual `FormatId`s in `quantize-model`, and expand multi-vendor GPU tuning.

**Completed in `v0.5.0`:** Native zero-Python offline OpenAI-compatible server (`bitlock --serve`), pre-vendored pure-Rust `tokenizers`/`minijinja` (`engine/vendor/`), `bitlock --update`, persistent KV disk cache, minimal Landing page, dynamic Quantize page, OLED Full Black chat UI with native reasoning toggles & branching, LAN/phone access (`--lan`), and flag-free `BF16 → FormatId 10` auto-routing — see [`docs/CLI_AND_SERVING.md` §2](docs/CLI_AND_SERVING.md#2-serving-native-bitlock---serve-vllm-transformers-serve-opencode-lemonade). *(Multi-user continuous batching remains a separate future phase.)*

### License
Licensed under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Copyright (c) 2026 BitLock Maintainers & Contributors.

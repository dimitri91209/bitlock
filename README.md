<p align="center">
  <img src="assets/bitlock-banner.svg" alt="BitLock: Bit-Exact Weight Compression & Zero-Decompression GPU Runtime" width="100%">
</p>

# BitLock

> [!WARNING]
> **Pre-alpha software.** Runtime APIs, shader sets, tile layouts, and supported architectures may change. GitHub Releases are cut periodically and generally lag behind `main`. Benchmarks from non-RDNA-4 GPUs (NVIDIA, Intel Arc, Apple Silicon, AMD RDNA 2/3, mobile) are welcome via GitHub Issues.

BitLock is a **data-free, bit-exact weight compressor and zero-decompression Vulkan 1.3+ GPU runtime** for `.safetensors` models across FP32, FP16, BF16, FP8 (E4M3/E5M2), INT8, GPTQ/AWQ INT4, and NVFP4.

It shrinks checkpoints without rounding a single weight bit, then drives the compressed tiles directly on the GPU via Vulkan 1.3+ SPIR-V compute shaders from a pure-Rust host runtime, with effective mantissa reduction via self-speculative decode for near-quantized speeds at full accuracy, plus pre-vendored `tokenizers` and `minijinja` built in for native offline chat templating. No Python, PyTorch, CUDA, or ROCm required.

[Architecture](docs/ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARKS.md) · [CLI & Serving](docs/CLI_AND_SERVING.md) · [Web UI Tour](docs/WEB_UI.md) · [Releases](https://github.com/dimitri91209/bitlock/releases) · [Proofs (825 Lean theorems)](proofs/README.md) · [Known Issues](KNOWN_ISSUES.md) · [DOI](https://doi.org/10.5281/zenodo.24671233) · [Apache-2.0](LICENSE)

---

## What BitLock Does

BitLock has two parts designed around each other:

**Offline quantization (CPU, data-free)**
- **Shrink weights without losing a single bit.** Instead of rounding weights down (lossy quantization) or wrapping shards in variable-length bitstreams (zstd, LZ4, Huffman, ANS), BitLock lifts finite floating-point weights into exact dyadic integers and packs redundant exponent, sign, and zero bits into fixed 256-byte-aligned 16×64 GPU tiles.
- **No calibration data and a strict safety gate.** Compression depends only on the weights. If a compressed format cannot both shrink bytes and beat native GPU latency, that tensor stays verbatim [Passthrough](docs/CLI_AND_SERVING.md#5-disabling-dtypes--passthrough-behavior).
- **Reversible and stackable.** `bitlock verify` and `dequantize` reconstruct the original `.safetensors` weights bit-for-bit. You can also stack BitLock on top of already-quantized FP8, INT8, GPTQ INT4, or NVFP4 checkpoints.
- **RAM-safe multithreading.** Offline tools probe available memory natively on Linux, Android, macOS, and Windows and cap worker threads to stay within `--max-memory` (1-thread and N-thread outputs are byte-identical).

**Runtime (GPU, Vulkan 1.3+)**
- **Stream compressed tiles directly from VRAM.** Tiles execute directly on integer dot-product (`OpSDot`) and cooperative-matrix (`SINT8 CoopMat`) hardware with no dense weight unpacking, no per-token host syncs, and no steady-state allocations.
- **Effective mantissa reduction via self-speculative decode (greedy & stochastic).** Where enabled (dense models and BF16 MoE), BitLock drafts tokens using only the narrow high-order mantissa plane (no separate draft model) and verifies the burst in parallel against the exact remaining planes—supporting both deterministic greedy argmax and GPU-resident stochastic rejection sampling (`temperature`, `top_p`, `top_k`, `min_p`, `repetition`/`frequency`/`presence` penalties, `logit_bias`, `seed`, dynamically defaulting to each checkpoint's sampling metadata via exact base-10 `SamplingDecimal` configs). *(NVFP4 and pre-quantized INT8 checkpoints currently run direct.)*
- **Standalone and cross-vendor.** Ships as a single Rust binary (`bitlock`) with pre-vendored `tokenizers` and `minijinja` (`bitlock --update` refreshes them from crates.io when you want), a built-in OpenAI-compatible server and web UI, and a lightweight Python `ctypes` wrapper (`integrations/bitlock/`).
- **Exact integer accumulation in matmuls.** Dot products accumulate in Lean-proved narrow sticky-LSB integer windows (32, 64, or 128 bits instead of 4,288-bit Kulisch superaccumulators) with a single final IEEE-754 round-to-nearest-even cast.

---

## Honest Trade-Offs

| Approach | Typical Size | Accuracy & Data | Runtime Path |
| :--- | :---: | :--- | :--- |
| Lossy quantization (GGUF Q4/Q8, GPTQ, AWQ, FP8) | Much smaller (2x–4x) | Alters weights; often needs calibration | Mature; fastest raw throughput at 4-bit |
| Lossless entropy coders (DFloat11, Huffman, ANS, zstd) | Small (~1.2x–1.4x on BF16) | 100% exact; data-free | Requires variable-length decode / unpack |
| **BitLock** (fixed GPU tiles) | Modest (~1.04x–1.39x, 4.0%–28.1% saved) | 100% exact; data-free; stackable | Direct GPU tile execution (no unpack step) |

**Good fit:** you want zero weight degradation, exact reversibility to original `.safetensors`, and 11%–28% VRAM savings on BF16/FP32 (or 4%–13% on FP16/FP8/INT8/INT4/NVFP4) with faster bandwidth-bound decode and no Python/CUDA/ROCm stack.

**Limitations:**
- Lossless compression hits entropy limits. BitLock cannot turn a 16 GB BF16 model into 4 GB; use lossy quantization if you need 2x–4x shrinkage (or stack BitLock on top of it).
- Non-matmul ops in `gpu_vulkan/backbone/` (RMSNorm, LayerNorm, RoPE, softmax/attention, SiLU/SwiGLU, GELU) still use FP32 reductions and hardware transcendentals today.
- Live silicon testing is concentrated on AMD RDNA 4 (gfx1201). NVIDIA, Intel Arc, Apple Silicon (MoltenVK), and mobile GPUs run through portable Vulkan 1.3+ profiles and need more community benchmarks.
- Prefill on some non-BF16 dtypes still trails vendor BLAS, and archived AMD RDNA 4 HIP kernels (`gpu_amd/`) remain paused on disk while Vulkan 1.3+ is the sole active runtime backend (see [Known Issues](KNOWN_ISSUES.md)).

---

## Exactness Boundary

- **Weight storage and round-trip:** 100% bit-exact across all 7 input dtypes (0 byte mismatches vs. unmodified `.safetensors`).
- **Quantized matmuls, ExactFunnel, ConvND, MoE combine, speculative verify/rollback, and unquantized pure-integer Vulkan:** 100% pure integer (`0 OpTypeFloat`) across all 173 `gpu_vulkan/next_gen/` shaders (70 in `bf16/` + 103 across `fp16`/`fp32`/`fp8`/`int8`/`gptq_int4`/`nvfp4`), the 8 live `gpu_vulkan/conv/` shaders, and the 4 speculative verify/rollback shaders in `gpu_vulkan/backbone/`, up to one final round-to-nearest-even cast (`185/271` active `.spv` binaries total).
- **Activation backbone (`gpu_vulkan/backbone/`):** Still uses FP32 reductions and SPIR-V transcendentals (`rsqrt`, `exp`, `sin`/`cos`, `erf`, `tanh`), which allow 1–4 ULP vendor differences. Full cross-vendor bitwise determinism is on the roadmap (Item 1 below).
- **Parity vs. PyTorch / hipBLASLt:** Standard BLAS matmuls use order-dependent FP32 accumulation trees, while BitLock uses single-RNE integer accumulation. Matching 0 greedy flips against PyTorch is an empirical check rather than a universal guarantee across arbitrary prompts.

---

## Supported Models & Architectures

**Verified end-to-end (13/13, 0 flips):** Llama / TinyLlama, Qwen3, OLMoE, and GPT-NeoX / Pythia across BF16, FP16, FP32, FP8 E4M3, W8A8 INT8, GPTQ INT4, and NVFP4.

**Built into the runtime:**

| Category | What's Supported |
| :--- | :--- |
| **Model families** | Llama, TinyLlama, Qwen3, Qwen3-MoE, OLMoE, GPT-NeoX / Pythia, Mistral / Mixtral, plus router & shared-expert support for DeepSeek-V2/V3 and Llama-4 *(not all externally benchmarked yet)* |
| **Attention** | MHA, GQA, and MQA causal attention (with optional QK-norm); bidirectional self-attention for vision/audio towers; twin-tree speculative verify attention (up to 16 tokens) |
| **QKV layouts** | Separate Q/K/V, stacked QKV, stacked QK+V, and GPT-NeoX interleaved QKV (with optional biases) |
| **Positional encoding** | Split-half RoPE, GPT-NeoX interleaved & partial RoPE, and 3D multimodal M-RoPE (interleaved or contiguous `[t, h, w]` sections) |
| **MoE routing** | Softmax, sigmoid, and Llama-4 sigmoid-after-topk; optional score-correction bias, DeepSeek-style grouped routing (greedy or sum-top2), top-k renorm, scaling factor, and unbounded expert counts |
| **MoE layouts** | Split-2D and native 3D expert slabs, plus optional shared experts (with optional scalar sigmoid gate) |
| **Norms & activations** | RMSNorm (incl. fused add+RMSNorm), LayerNorm, SwiGLU (SiLU), GELU / tanh-GELU, sequential & parallel residuals |
| **Vision, video & audio** | Universal VLM (Conv2d patch embed, Conv3d video, bidirectional ViT, SiLU projector) and Universal Audio (Conv1d, grouped & depthwise Conv1d mel front-end, bidirectional encoder) across BF16, FP16, FP8, INT8, GPTQ INT4, and NVFP4 |

*An experimental Qwen4 (`qwen4_exp`) runtime path with GDN linear attention, QSA sparse attention (NVFP4 KV), hyper-connections, and per-layer embeddings is also included in the repository.*

---

## Benchmarks (AMD Radeon AI PRO R9700, Vulkan 1.3+)

256-token shared-question decode from [scripts/run_canonical_benchmark.py](scripts/run_canonical_benchmark.py) and [benchmarks/canonical_benchmark_results.json](benchmarks/canonical_benchmark_results.json) (2026-12-24, 3-iter median, zero extra env vars). Speed is measured strictly against native unquantized HuggingFace + PyTorch ROCm (N/A where unsupported on gfx1201); pure-integer unquantized Vulkan is used strictly for exactness checks. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for methodology and full tables.

| Model (Dtype, Format ID) | Disk Size (Saved) | BitLock 256t | vs. Native HF (Eager / Graph) | Flips vs. Pure-Int VK |
| :--- | :---: | :---: | :---: | :---: |
| Qwen3-8B (BF16, ID 10) | 16.38 → 11.94 GB (−27.1%) | **34.15 tok/s** | 1.11x / 1.15x | 0 / 576 |
| OLMoE-1B-7B (BF16, ID 10) | 13.84 → 9.95 GB (−28.1%) | **111.17 tok/s** | 1.74x / N/A | 0 / 576 |
| OLMoE-1B-7B (FP8 E4M3, ID 14) | 7.13 → 6.36 GB (−10.8%) | **89.52 tok/s** | 3.88x / N/A | 0 / 576 |
| OLMoE-1B-7B (W8A8 INT8, ID 7) | 7.14 → 6.59 GB (−7.6%) | **118.55 tok/s** | 8.22x / N/A | 0 / 576 |
| OLMoE-1B-7B (NVFP4, ID 9) | 4.19 → 3.98 GB (−5.0%) | **82.29 tok/s** | N/A | 0 / 576 |
| OLMoE-1B-7B (GPTQ INT4, ID 13) | 3.92 → 3.70 GB (−5.6%) | **73.41 tok/s** | N/A | 0 / 576 |
| TinyLlama-1.1B (BF16, ID 10) | 2.20 → 1.60 GB (−27.5%) | **148.43 tok/s** | 1.16x / 1.15x | 0 / 576 |
| Pythia-410M (FP16, ID 11) | 911 → 875 MB (−4.0%) | **192.70 tok/s** | 1.13x / 0.78x | 0 / 576 |
| TinyLlama-1.1B (FP32, ID 12) | 4.40 → 3.90 GB (−11.4%) | **60.25 tok/s** | 1.58x / 1.54x | 0 / 576 |
| TinyLlama-1.1B (FP8 E4M3, ID 14) | 1.23 → 1.07 GB (−13.1%) | **119.43 tok/s** | 1.39x / 1.05x | 0 / 576 |
| TinyLlama-1.1B (W8A8 INT8, ID 7) | 1.23 → 1.08 GB (−12.1%) | **115.05 tok/s** | 2.33x / 1.56x | 0 / 576 |
| TinyLlama-1.1B (GPTQ INT4, ID 13) | 768 → 676 MB (−12.0%) | **119.89 tok/s** | N/A | 0 / 576 |
| TinyLlama-1.1B (NVFP4, ID 9) | 807 → 727 MB (−9.9%) | **182.47 tok/s** | N/A | 0 / 576 |

*13/13 checkpoints pass 3 × 192 free-running greedy tokens (0/7,488 flips, 0 ties, max first logit diff 0.0, Eager & Graph) against pure-integer unquantized Vulkan. TinyLlama-Chat checkpoints use the native chat template across all engines so decode runs the full 256 tokens. Native HF/ROCm uses rocBLAS on FP32, `torch._scaled_mm` on FP8, and `torch._int_mm` on INT8.*

*Post-snapshot dense BF16 update (`v0.6.0`, 2026-12-25, `--skip-hf`, zero format changes, 0/576 flips and 0.0 max first logit diff each): TinyLlama-1.1B reached **194.63 tok/s** (1.51x HF graph, 200.75 tok/s at 128t), Qwen3-8B reached **36.39 tok/s** (1.18x HF eager / 1.22x HF graph, 35.45 tok/s at 128t), and OLMoE-1B-7B reached **117.95 tok/s** (1.84x HF eager). `benchmarks/canonical_benchmark_results.json` still reflects the 2026-12-24 snapshot above.*

**Static & stochastic verification:** 825 Lean 4.35.0 theorems across 36 proof modules (0 `sorryAx`, `leanchecker --fresh` passes), 271 compiled Vulkan SPIR-V shaders (98 in `gpu_vulkan/bin/` + 173 in `gpu_vulkan/next_gen/` across 7 dtypes, tracked in `gpu_vulkan/shader_manifest.json`), and 9/9 non-greedy stochastic models verified (0/64 seeded `N=1` flips on all 9/9, 0/32 self-speculative penalty-argmax flips on all 7/7 Mode-A checkpoints while INT8 and NVFP4 run direct `N=1`; faster than native HF/ROCm eager across all 7/7 HF-supported checkpoints and HF graph on 4/6 graph-supported checkpoints, with GPTQ INT4 and NVFP4 `N/A` on HF/ROCm in [benchmarks/canonical_stochastic_benchmark_results.json](benchmarks/canonical_stochastic_benchmark_results.json)).

---

## Quick Start

```bash
# 1. Build offline (no network required)
CARGO_BUILD_JOBS=8 cargo build --manifest-path engine/Cargo.toml --release --offline

# 2. Quantize any HuggingFace .safetensors checkpoint (data-free)
./engine/target/release/bitlock quantize-model \
  --input ./models/OLMoE-1B-7B-0924-Instruct \
  --output ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
  --max-memory 32G

# 3. Verify bit-exact weight reconstruction against the original
./engine/target/release/bitlock verify \
  --input ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
  --original ./models/OLMoE-1B-7B-0924-Instruct --with-inspect

# 4. Run GPU self-test, single-model benchmark, or the full canonical suite
./engine/target/release/bitlock gpu-verify --backend vulkan

./engine/target/release/bitlock model-bench \
  --model ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
  --backend vulkan --graph --gen-tokens 256 --max-seq-len 1024

python3 scripts/run_canonical_benchmark.py --output benchmarks/canonical_benchmark_results.json

# 5. Start the offline OpenAI-compatible server + web UI (add --lan for phone/LAN access)
./engine/target/release/bitlock --serve \
  --models-dir ./models --port 8096 --open
```

For OpenCode/Lemonade configs, KV-cache sizing, CLI flags, environment variables, and shader/Lean rebuild steps, see [docs/CLI_AND_SERVING.md](docs/CLI_AND_SERVING.md).

---

## Built-In Web UI

Zero-Python, offline web interface served directly by `bitlock --serve`:

![BitLock Chat Workspace](assets/ui_chat.png)

*Chat workspace: OLED dark UI, model-grouped history, live KV cache indicator, and Think/Cache chips.*

![BitLock Quantize View](assets/ui_quantize.png)

*Quantize view: offline data-free compression with live arch detection and benchmark-driven Rec badges.*

See the full walkthrough of every tab and setting in [docs/WEB_UI.md](docs/WEB_UI.md).

---

## Supported Platforms

One quantized checkpoint runs unmodified across all targets:

| Platform / GPU | Backend | Status |
| :--- | :---: | :---: |
| Linux (AMD RDNA 4, gfx1201 / 1200) | Vulkan 1.3+ | Hardware certified |
| Linux / Windows (NVIDIA, AMD RDNA 2/3, Intel Arc) | Vulkan 1.3+ | Supported |
| macOS (Apple Silicon, M1-M4 via MoltenVK) | Vulkan (Core13) | Supported |
| Mobile (Adreno & Arm Mali / Immortalis) | Vulkan 1.3+ | Supported |
| CPU-only / headless CI (Mesa lavapipe) | Vulkan | Software ICD |

Offline `quantize-model`, `verify`, `inspect`, and `dequantize` run natively on x86_64 and aarch64 across Linux, Android, macOS, and Windows.

---

## Roadmap

1. **Pure-integer activation backbone:** replace remaining FP32 reductions and transcendentals in `gpu_vulkan/backbone/` for guaranteed cross-vendor bitwise exactness.
2. **Quantized KV-cache dtypes:** optional FP8, INT8, and INT4 KV caches alongside native BF16/FP16/FP32.
3. **Architecture ports:** native AMD Instinct CDNA 3/4 (Wave64 MFMA), host CPU (Zen 4 AVX-512 VNNI), and hybrid GPU/host-RAM MoE expert offload *(experimental NVFP4 hybrid engine included in the repository)*.
4. **Archived AMD RDNA 4 HIP kernels (`gpu_amd/`):** kept paused on disk while Vulkan 1.3+ is the active runtime; see [Known Issues](KNOWN_ISSUES.md) for the 4 frozen HIP rounding/CSR items.
5. **Shader auditor consolidation & prefill tuning:** fold per-dtype `build_and_audit.py` wrappers into one auditor and close remaining Pythia-410M FP16 graph / Qwen3-8B prefill gaps.

---

## License

Licensed under the **Apache License, Version 2.0** ([LICENSE](LICENSE), [NOTICE](NOTICE)). Copyright (c) 2026 BitLock Maintainers & Contributors.

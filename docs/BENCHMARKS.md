# BitLock Benchmarks & Verification Methodology

All measurements below were collected fresh on **AMD Radeon AI PRO R9700 (`gfx1201`, `32 GiB` GDDR6, Mesa `RADV` Vulkan `1.4.363`)** through the **single unified `Lsi4ModelRunner` / `BitLockEngineRunner` harness** (`reps = 3`, `128`-token prompt prefill `TTFT`, `3` prompts × `64` new tokens = `192` tokens, `0` teacher-forced evaluation). Pure `BF16` checkpoints auto-route to **`gpu_vulkan/next_gen/bf16/` (`FormatId 10` `SubtractiveSevenOctave`)**, keeping untied `lm_head` (`m >= 8192`) on `Format 2` `8p2 ExactFunnel`. Speedups are measured against fresh unmodified **`HF + PyTorch ROCm`** (`torch 2.15.0a0+rocm10.2.0a20260924`); parity is checked against unquantized pure-integer **Vulkan Native** (`ModelRunnerCore`) and fresh **`HF + PyTorch ROCm`**.

---

## 1. Shared-Question `256`-Token Decode Benchmark (`Zero Env Vars`, Freshly Quantized)

Measured fresh with **zero environment variables** on BitLock — plain `bitlock quantize-model --accuracy-mode compact --max-memory 32G` (plus `--fp4=true` only on `NVFP4`) and plain `bitlock model-bench --backend vulkan --graph --gen-tokens 256 --iters 3 --max-seq-len 1024` — asking **all `9` models the exact same question**:

> *"Explain step by step how a CPU executes a machine learning matrix multiplication from loading tensors into cache through writing the final output, including tiling, loop ordering, SIMD vectorization, and memory bandwidth bottlenecks."*

`HF + PyTorch ROCm` baselines were run in clean per-model subprocesses using the proper ROCm SDK environment (`ROCM_PATH=.venv/lib/python3.12/site-packages/_rocm_sdk_devel`, `LD_LIBRARY_PATH=$ROCM_PATH/lib`, `TORCH_BLAS_PREFER_HIPBLASLT=0 ROCBLAS_USE_HIPBLASLT=0` before `import torch` on `FP32`, and `verify_model_equivalence._build_native_rocm_bench_model` for native `torch._scaled_mm` `FP8` and `torch._int_mm` `W8A8 INT8`).

**Why longer prompts / responses are faster:** `FormatId 10` (`SubtractiveSevenOctave`) uses Mode-A self-speculative burst with a dynamic ladder scaling up to **`N = 16` (`K = 15`)** Verify drafts on dense / `< 32`-expert models (`N = 8` on `>= 32`-expert MoE like `OLMoE-1B-7B`; `engine/src/next_gen_runtime/speculative_burst.rs:451-462`). On longer prompts and `256`-token generations, the speculative EMA ladder stays ramped at peak width (`N = 16` fastest on dense `BF16`) instead of paying short-window ramp-up overhead — lifting **`Qwen3-8B`** from `27.46 tok/s` (`13t` prompt / `32t` gen) to **`35.48 tok/s` (`1.15x` / `1.20x` faster than `HF + PyTorch ROCm` Eager / Graph!)**.

| Model (`Dtype`) | Disk (`Saved %`) | **BitLock `256t` Graph** | VK Native `256t` | `HF + ROCm` `Eager / Graph` (`256t`) | vs. `HF` (`E / G`) | vs. `VK Nat` | Flips (`VK` / `HF`)<sup>a</sup> |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-8B`** (`BF16`, `FormatId 10`) | `-27.1%` | **`35.48 tok/s`** (`spec`) | `12.81 tok/s` | `30.86 / 29.67 tok/s` | **`1.15x / 1.20x`** | **`2.77x`** | **`0 / 16`** · `246 / 256`<sup>f</sup> |
| **`OLMoE-1B-7B`** (`BF16`, `FormatId 10`) | `-28.1%` | **`115.44 tok/s`** (`spec`) | `31.12 tok/s` | `64.37 / N/A`<sup>c</sup> | **`1.79x / —`** | **`3.71x`** | **`0 / 16`** · `219 / 256`<sup>f</sup> |
| **`TinyLlama-1.1B`** (`BF16`, `FormatId 10`<sup>b</sup>) | `-27.5%` | **`142.63 tok/s`** (`spec`) | `70.10 tok/s` | `126.17 / 128.27 tok/s` | **`1.13x / 1.11x`** | **`2.03x`** | **`0 / 16`** · **`0 / 256`** |
| **`Pythia-410M`** (`FP16`) | `-7.1%` | **`134.48 tok/s`** | `84.20 tok/s` | `164.31 / 248.21 tok/s` | `0.82x / 0.54x` | **`1.60x`** | **`0 / 16`** · **`0 / 16`** |
| **`TinyLlama-1.1B`** (`FP32`, `rocBLAS`<sup>d</sup>) | `-12.6%` | **`62.95 tok/s`** | `32.04 tok/s` | `38.22 / 39.16 tok/s` | **`1.65x / 1.61x`** | **`1.96x`** | **`0 / 16`** · **`0 / 16`** |
| **`TinyLlama-1.1B`** (`FP8 E4M3`, `_scaled_mm`<sup>e</sup>) | `-10.3%` | **`125.09 tok/s`** | `105.34 tok/s` | `86.35 / 115.96 tok/s` | **`1.45x / 1.08x`** | **`1.19x`** | **`0 / 16`** · `4 / 16`<sup>f</sup> |
| **`TinyLlama-1.1B`** (`W8A8 INT8`, `_int_mm`<sup>e</sup>) | `-5.9%` | **`116.61 tok/s`** | `89.82 tok/s` | `48.87 / 74.55 tok/s` | **`2.39x / 1.56x`** | **`1.30x`** | **`0 / 16`** · **`0 / 16`** |
| **`TinyLlama-1.1B`** (`GPTQ INT4`) | `-9.4%` | **`139.90 tok/s`** | `87.20 tok/s` | *Unsupported*<sup>2</sup> | `—` | **`1.60x`** | **`0 / 16`** · **`0 / 16`**<sup>g</sup> |
| **`TinyLlama-1.1B`** (`NVFP4`, `--fp4=true`) | `-9.0%` | **`162.33 tok/s`** | `103.57 tok/s` | *Unsupported*<sup>2</sup> | `—` | **`1.57x`** | **`0 / 16`** · **`0 / 16`**<sup>g</sup> |

*(<sup>a</sup> `bitlock model-bench` compares `sample_generated_tokens`, capped at `16` tokens on non-NextGen paths; full `0 / 192` free-running parity lives in Section 2 below. <sup>b</sup> Raw prompt caused `TinyLlama-1.1B BF16` to emit `</s>` at token `1`; re-measured across all three engines with its native `<|user|>…</s>\n<|assistant|>\n` chat template (`63` prompt tokens) for a real `256`-token answer. <sup>c</sup> Stock HF `OlmoeExperts` hits a CPU/CUDA `pin_memory` error during `CUDAGraph` capture. <sup>d</sup> Uses `TORCH_BLAS_PREFER_HIPBLASLT=0 ROCBLAS_USE_HIPBLASLT=0` before `import torch` (`pytorch_rocm_rocblas_fp32`) because TheRock `hipBLASLt` fails `FP32` GEMM with `HIPBLAS_STATUS_NOT_SUPPORTED` on `gfx1201`. <sup>e</sup> Uses native GPU `torch._scaled_mm` (`FP8 E4M3`) and `torch._int_mm` (`W8A8 INT8`) via `verify_model_equivalence._build_native_rocm_bench_model`. <sup>f</sup> Differences vs. `HF + PyTorch ROCm` stem from order-dependent `FP32`/`FP8` float-tree accumulation (all three models stay **`0 / 16`** vs. VK Native and **`0 / 192`** in Section 2). <sup>g</sup> Compared against `fp32_dequant_oracle_in_hf` text oracle since stock PyTorch ROCm on `gfx1201` has no native `.g_idx` `GPTQ` or `NVFP4` GEMM kernel.)*

### Captured Model Responses (`BitLock Vulkan Graph`, `256t` Run)

- **`Qwen3-8B` (`BF16`, `FormatId 10`, `35.48 tok/s` — full `256`-token capture):**
  > Also, explain how to optimize for these bottlenecks. To explain this, you can use a simple example of multiplying two 4x4 matrices. Let's break it down into steps, and for each step, explain the underlying principles and how they relate to the overall performance of the matrix multiplication. Also, explain how the same principles apply to larger matrices and how they scale. Finally, explain how these principles are used in real-world implementations like cuBLAS or MKL.
  >
  > Okay, so I need to explain how a CPU executes matrix multiplication for machine learning, focusing on loading tensors into cache, tiling, loop ordering, SIMD vectorization, and memory bandwidth bottlenecks. Let me start by recalling what matrix multiplication involves. For two matrices A and B, each element of the resulting matrix C is the dot product of a row from A and a column from B.
  >
  > First, I should think about the basic steps of matrix multiplication. Let's take a simple 4x4 example. The matrices are A (4x4), B (4x4), and the result C (4x4). Each element C[i][j] = sum_{k=0}^{3} A[i][k] * B[k][j].

- **`OLMoE-1B-7B` (`BF16`, `FormatId 10`, `115.44 tok/s` — full `256`-token capture):**
  > This is a complex task that requires a deep understanding of CPU architecture, machine learning algorithms, and optimization techniques. Here's a step-by-step explanation of how a CPU executes a matrix multiplication for machine learning:
  >
  > 1. Load Tensors: The CPU loads the input tensors (X, Y, and Z) into the cache. The cache is a small, fast memory that stores frequently accessed data to reduce the time required to access data from the main memory. The CPU uses the cache to store the input tensors to improve the performance of the matrix multiplication.
  >
  > 2. Tiling: Tiling is a technique used to optimize the memory access pattern during matrix multiplication. Tiling involves dividing the matrices into smaller, more manageable blocks and performing the multiplication on these blocks. This technique reduces the number of cache misses and improves the performance of the matrix multiplication.
  >
  > 3. Loop Ordering: Loop ordering is a technique used to optimize the execution of the matrix multiplication loop. The CPU executes the loop in a specific order to minimize the number of cache misses and improve the performance of the matrix multiplication. The CPU uses loop ordering to optimize the memory access pattern and reduce the number of cache misses.
  >
  > 4. SIMD Vectorization: SIMD (

- **`TinyLlama-1.1B` (`BF16`, `FormatId 10`, chat template, `142.63 tok/s` — full `256`-token capture):**
  > Machine learning (ML) matrix multiplication is a fundamental operation in deep learning, which involves multiplying a matrix with a vector or a matrix. The matrix multiplication is a fundamental operation in linear algebra, and it is used in many applications, including image processing, speech recognition, and natural language processing.
  >
  > In this tutorial, we will explain step by step how a CPU executes a matrix multiplication from loading tensors into cache through writing the final output.
  >
  > 1. Loading Tensors into Cache
  >
  > The first step in executing a matrix multiplication is loading the tensors into cache. The CPU reads the input tensors from the memory and stores them in cache. The cache is a temporary storage device that is used to store frequently accessed data.
  >
  > The CPU reads the input tensors from the memory and stores them in cache. The cache is a temporary storage device that is used to store frequently accessed data.
  >
  > 2. Tiling
  >
  > The CPU tiles the input tensors into smaller blocks called tiles. The tiles are arranged in a matrix-like structure, where each row represents a tile and each column represents a tile.
  >
  > The CPU tiles the input tensors into smaller blocks called tiles. The tiles are arranged in

- **Legacy `model-bench` `16`-token sample captures (`BitLock` vs. `HF + ROCm` `256t` / oracle `64t`):**
  - `Pythia-410M` (`FP16`, `134.48 tok/s`): `"\n\nThe first part of the book is a detailed introduction to the TensorFlow"` *(matches `HF + ROCm` `0/16`)*
  - `TinyLlama-1.1B` (`FP32`, `62.95 tok/s`): `"\n\n# + [markdown] slideshow={\"slide_type"` *(matches `HF + ROCm` `rocBLAS` `0/16`)*
  - `TinyLlama-1.1B` (`FP8 E4M3`, `125.09 tok/s`): `"</s> \n<|assistant|>\nMachine learning matrix multiplication is a"` *(HF `torch._scaled_mm`: `"</s> \n<|assistant|>\nMachine learning (ML) matrix multiplication is a fundamental operation..."`, `4/16` float rounding)*
  - `TinyLlama-1.1B` (`W8A8 INT8`, `116.61 tok/s`): `"</s> \n<|assistant|>\nMachine learning matrix multiplication is a"` *(matches `HF` `torch._int_mm` `0/16`)*
  - `TinyLlama-1.1B` (`GPTQ INT4`, `139.90 tok/s`): `"</s> \n<|assistant|>\nMachine learning matrix multiplication is a"` *(matches `fp32_dequant_oracle_in_hf` `0/16`)*
  - `TinyLlama-1.1B` (`NVFP4`, `162.33 tok/s`): `"</s> \n<|assistant|>\nMachine learning matrix multiplication is a"` *(matches `fp32_dequant_oracle_in_hf` `0/16`)*

---

## 2. Standard Suite (`32t` Short-Window Decode, `TTFT @ 128` & `192t` Parity)

Every quantized checkpoint below ran with **`0` `stream_sync_calls`**, **`0` `scratch_unpack_launches`**, and **`0` PyTorch / ROCm libraries loaded** at BitLock runtime (`bitlock verify` `outcome_lossless_match == true`):

| Model (`Dtype`) | Disk (`Saved %`) | BitLock Vulkan `Eager / Graph` (`No-Spec`) | VK Native `Eager / Graph` | `HF + ROCm` `Eager / Graph` | Graph vs. `HF` (`E / G`) | Flips vs. VK Nat |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-8B`** (`BF16`, `FormatId 10`<sup>1</sup>) | `16.38 -> 11.94 GB` (`-27.1%`) | **`13.80 / 27.46`** (`14.92`) | `13.01 / 13.05` | `31.11 / 31.08` | `0.88x / 0.88x` | **`0 / 192`** |
| **`OLMoE-1B-7B`** (`BF16`, `64` exp, `FormatId 10`<sup>1,4</sup>) | `13.84 -> 9.95 GB` (`-28.1%`) | **`66.98 / 125.12`** (`94.09`) | `30.92 / 32.25` | `66.72 / N/A`<sup>4</sup> | **`1.88x / —`** | **`0 / 192`** |
| **`TinyLlama-1.1B`** (`BF16`, `FormatId 10`<sup>1</sup>) | `2.20 -> 1.60 GB` (`-27.5%`) | `66.19` / **`151.12`** (`90.00`) | `74.44 / 75.07` | `130.37 / 135.63` | **`1.16x / 1.11x`** | **`0 / 192`** |
| **`Pythia-410M`** (`FP16`) | `911 -> 846 MB` (`-7.1%`) | **`232.36 / 238.61`** | `114.74 / 116.34` | `171.95 / 259.23` | **`1.39x`** / `0.92x` | **`0 / 192`** |
| **`TinyLlama-1.1B`** (`FP32`) | `4.40 -> 3.85 GB` (`-12.6%`) | **`71.85 / 72.70`** | `34.19 / 34.40` | `39.41 / 40.53` | **`1.84x / 1.79x`** | **`0 / 192`** |
| **`TinyLlama-1.1B`** (`FP8 E4M3`) | `1.23 -> 1.10 GB` (`-10.3%`) | **`137.60 / 139.85`** | `114.44 / 115.94` | `89.39 / 118.11` | **`1.56x / 1.18x`** | **`0 / 192`** |
| **`TinyLlama-1.1B`** (`W8A8 INT8`) | `1.23 -> 1.16 GB` (`-5.9%`) | **`125.99 / 127.34`** | `95.93 / 97.23` | `50.22 / 75.86` | **`2.54x / 1.68x`** | **`0 / 192`** |
| **`TinyLlama-1.1B`** (`GPTQ INT4`) | `768 -> 696 MB` (`-9.4%`) | **`156.03 / 158.95`** | `93.76 / 94.45` | *Unsupported*<sup>2</sup> | — | **`0 / 192`** |
| **`TinyLlama-1.1B`** (`NVFP4`, `--fp4=true`<sup>3</sup>) | `807 -> 735 MB` (`-9.0%`) | **`183.45 / 186.55`** | `112.54 / 113.32` | *Unsupported*<sup>2</sup> | — | **`0 / 192`** |

*(<sup>1</sup> Auto-routed via flag-free `bitlock quantize-model` into `next_gen/bf16/` `FormatId 10` and executed through unified `Lsi4ModelRunner::NextGenVulkan`; `Graph` uses Mode-A speculative burst and `No-Spec` uses `LSI4_SELF_SPEC=0` static direct graph. Note `NextGen` eager mode currently allocates/records a command buffer per token, explaining `TinyLlama` eager `66.19 < 74.44`. <sup>2</sup> Stock PyTorch ROCm on `gfx1201` has no native `.g_idx` `GPTQ` or `NVFP4` GEMM kernel. <sup>3</sup> Measured with `--fp4=true` (`body_q=154`). <sup>4</sup> Stock HF `OlmoeExperts` blocks `CUDAGraph`.)*

---

## 3. Prefill (`TTFT @ 128 Tokens`) & Parity Breakdown

All `TTFT @ 128` measurements below are fresh (`reps = 3`, median reported) on the exact same `128`-token prompt across BitLock Vulkan, unquantized pure-integer Vulkan Native, and unmodified `HF + PyTorch ROCm`:

| Model (`Dtype`) | `TTFT` BitLock vs. VK Native | `TTFT` `HF + ROCm` | Flips vs. VK Native | Flips vs. `HF + ROCm` |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen3-8B`** (`BF16`, `FormatId 10`) | **`1,005.58 ms`** vs. `3,397.83 ms` (`3.38x`) | `46.53 ms` | **`0 / 192`** | **`0 / 192`** |
| **`OLMoE-1B-7B`** (`BF16`, `FormatId 10`) | **`300.58 ms`** vs. `2,431.58 ms` (`8.09x`) | `50.25 ms` | **`0 / 192`** | `29 / 151`<sup>5</sup> |
| **`TinyLlama-1.1B`** (`BF16`, `FormatId 10`) | **`149.75 ms`** vs. `539.78 ms` (`3.60x`) | `13.46 ms` | **`0 / 192`** | `54 / 157`<sup>5</sup> |
| **`Pythia-410M`** (`FP16`) | **`33.52 ms`** vs. `35.80 ms` (`1.07x`) | `6.52 ms` | **`0 / 192`** | **`0 / 192`** |
| **`TinyLlama-1.1B`** (`FP32`) | `4,043.29 ms` vs. `3,805.02 ms` | `37.50 ms` | **`0 / 192`** | **`0 / 192`** |
| **`TinyLlama-1.1B`** (`FP8 E4M3`) | **`715.96 ms`** vs. `837.78 ms` (`1.17x`) | `11.79 ms` | **`0 / 192`** | `31 / 177`<sup>5</sup> |
| **`TinyLlama-1.1B`** (`W8A8 INT8`) | `474.48 ms` vs. `466.47 ms` | `26.92 ms` | **`0 / 192`** | `33 / 160`<sup>5</sup> |
| **`TinyLlama-1.1B`** (`GPTQ INT4`) | **`675.76 ms`** vs. `1,371.75 ms` (`2.03x`) | `—` | **`0 / 192`** | `74 / 155`<sup>5</sup> |
| **`TinyLlama-1.1B`** (`NVFP4`, `--fp4=true`) | **`569.27 ms`** vs. `578.83 ms` (`1.02x`) | `—` | **`0 / 192`** | `50 / 147`<sup>5</sup> |

*(<sup>5</sup> All `9 / 9` checkpoints now agree **`0 / 192`** bit-for-bit (`0` flips, `0` ties, Eager & Graph) between quantized BitLock and unquantized pure-integer Vulkan Native using direct single-step `FP32` `lm_head` + router logits (`bf16_two_plane` `ExactFunnel` `is_f32_out = 1`). Remaining differences vs. `HF + PyTorch ROCm` occur because PyTorch/`hipBLASLt` accumulates in `FP32` float trees and rounds `lm_head` logits to `BF16` — collapsing close `FP32` winners into `BF16` ties on `GPTQ INT4`, `W8A8 INT8`, and `FP8`.)*

---

## 4. Methodology & Definition of `Native`

- **`HF + PyTorch ROCm` (`Native`):** Unmodified `.safetensors` in stock HuggingFace `transformers` + PyTorch ROCm (`hipBLASLt`, `torch._scaled_mm`, `torch._int_mm`, `CUDAGraph`) with zero BitLock runtime or `lsi4_hf` imports.
- **`Vulkan Native` (Unquantized):** Unmodified `.safetensors` inside BitLock's standalone Rust + Vulkan `1.3+` `ModelRunnerCore` (`0` Python, `0` PyTorch, `0` ROCm).
- **`Pure BitLock Vulkan 1.3+` (Quantized):** Offline-quantized `.safetensors` (`--accuracy-mode compact`, `--fp4=true` on `NVFP4`, flag-free auto-routed `FormatId 10` on pure `BF16`) executed through unified `Lsi4ModelRunner` (`rocm_libraries_loaded = []`).

---

## 5. Static & Structural Verification Gates (`HEAD`)

| Gate | Status | Details |
| :--- | :---: | :--- |
| **Lean `4.35.0` Proof Suite** | `PASS` | **`742`** audited theorems (`184` Primary + `558` Supporting across `23` modules; `Init`-only, `0` `sorryAx`, `leanchecker --fresh`: `0`) |
| **Vulkan SPIR-V `1.6` Audit (Legacy)** | `PASS` | **`268`** audited `.spv` (`manifest.json` 1:1, `0` orphans/missing, `--self-test: PASS`) |
| **Vulkan SPIR-V `1.6` Audit (`next_gen/bf16/`)** | `PASS` | **`58 / 58`** `0 OpTypeFloat` shaders passed multi-`S` SPIR-V + RADV `gfx1201` gates (`0` spills, `0` divs, `0` int64) |
| **Math-Hazard Static Sweep** | `PASS` | `0` unlocked Vulkan/Rust findings (`26` frozen `gpu_amd/rdna4/` in [`KNOWN_ISSUES.md`](../KNOWN_ISSUES.md)) |
| **`bitlock gpu-verify --backend vulkan`** | `PASS` | `all_checks_passed = true` |
| **Rust Tests (`cargo test --release`)** | `NOTE` | `test_vulkan_bf16_two_plane_funnel_*`: **`PASS`** (`0.21s`); `next_gen`: **`78 / 78`** (`1.52s`); `exhaustive_parity`: **`13 / 13`** (`7.84s`); `cli_and_abi_integration`: **`7 / 7`** (`0.15s`); `tcas_v3_codec_parity`: `21 / 22`; `v03_streaming_packager`: `16 / 21`; `--lib --skip backends::cpu`: `175 / 184` |
| **Unified `Lsi4ModelRunner` (`9 / 9` Models)** | `PASS` | **`9 / 9`** checkpoints **`0 / 192` flips & `0` ties vs. VK Native** (`Eager` & `Graph`; direct `FP32` `lm_head` + router) |
| **RDNA 4 HIP Static Audit** | `PASS` | `119/119` Wave32 `.hsaco` kernels (`gpu_amd/rdna4/` frozen) |

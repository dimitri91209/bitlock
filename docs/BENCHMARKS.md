# BitLock Benchmarks & Verification Methodology

All measurements below were collected fresh on **`main`** (`U-D2P-BF16(4)` `subfmt 32` for `BF16` + current Vulkan `1.3+` shaders across all `7` input dtypes) on **AMD Radeon AI PRO R9700 (`gfx1201`, `32 GiB` GDDR6, Mesa `RADV` Vulkan `1.4.363`)**, using **`3` independent repetitions** (`median` reported), **`128`-token prompt prefill (`TTFT`)**, and **free-running autoregressive greedy decoding** (`3` prompts × `64` new tokens = `192` tokens, `0` teacher-forced evaluation).

---

## 1. Headline Decode & Compression (`Pure BitLock Vulkan 1.3+`)

Every quantized checkpoint below passed **`bitlock verify` (`outcome_lossless_match == true`, `0` byte mismatches)** against unmodified `.safetensors`, with **`0` `stream_sync_calls`**, **`0` `scratch_unpack_launches`**, and **`0` PyTorch / ROCm libraries loaded**:

| Model (`Dtype`) | Disk (`Saved %`) | Vulkan Decode `Eager / Graph` (`vs. VK Nat`) | `HF + ROCm` Eager / Graph |
| :--- | :---: | :---: | :---: |
| **`Qwen3-8B`** (`BF16`) | `16.38 -> 11.91 GB` (`-27.3%`) | **`23.51 / 23.70`** (`1.91x`) | `31.11 / 31.08` |
| **`OLMoE-1B-7B`** (`BF16`, `64` exp) | `13.84 -> 9.98 GB` (`-27.9%`) | **`110.54 / 113.38`** (`3.73x`) | `66.72 / N/A`<sup>1</sup> |
| **`TinyLlama-1.1B`** (`BF16`) | `2.20 -> 1.59 GB` (`-27.9%`) | **`128.03 / 131.37`** (`1.91x`) | `130.37 / 135.63` |
| **`Pythia-410M`** (`FP16`) | `911 -> 846 MB` (`-7.1%`) | **`237.37 / 247.22`** (`2.05x`) | `171.95 / 259.23` |
| **`TinyLlama-1.1B`** (`FP32`) | `4.40 -> 3.85 GB` (`-12.6%`) | **`72.33 / 73.07`** (`2.11x`) | `39.41 / 40.53` |
| **`TinyLlama-1.1B`** (`FP8 E4M3`) | `1.23 -> 1.10 GB` (`-10.3%`) | **`115.62 / 117.39`** (`1.17x`) | `89.39 / 118.11` |
| **`TinyLlama-1.1B`** (`W8A8 INT8`) | `1.23 -> 1.16 GB` (`-5.9%`) | **`107.83 / 109.95`** (`1.27x`) | `50.22 / 75.86` |
| **`TinyLlama-1.1B`** (`GPTQ INT4`) | `768 -> 696 MB` (`-9.4%`) | **`126.90 / 130.12`** (`1.54x`) | *Unsupported*<sup>2</sup> |
| **`TinyLlama-1.1B`** (`NVFP4`, `--fp4`) | `807 -> 735 MB` (`-9.0%`) | **`146.13 / 149.28`** (`1.50x`) | *Unsupported*<sup>2</sup> |

*(Vulkan Decode shows `Eager / Graph` `tok/s` with Eager speedup vs. unquantized Vulkan Native. <sup>1</sup> Stock HF `OlmoeExperts` performs an unpinned host copy that blocks `CUDAGraph`. <sup>2</sup> Stock PyTorch ROCm on `gfx1201` has no native `.g_idx` `GPTQ` or `NVFP4` GEMM kernel.)*

---

## 2. Prefill (`TTFT @ 128 Tokens`) & Parity Breakdown

BitLock's `U-D2P-BF16(4)` `PROTO_V8` CoopMat and grouped-route MoE CoopMat prefill shaders beat unquantized pure-integer Vulkan Native by **`5.65x–16.15x`**, while still trailing float `hipBLASLt` prefill (tracked in Roadmap `#5`):

| Model (`Dtype`) | `TTFT` BitLock vs. VK Native | `TTFT` `HF + ROCm` | Flips vs. VK Native | Flips vs. PyTorch Ref |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen3-8B`** (`BF16`) | **`584.2 ms`** vs. `3,507.8 ms` (`6.00x`) | `46.5 ms` | **`0 / 192`** | **`0 / 192`** |
| **`OLMoE-1B-7B`** (`BF16`) | **`155.2 ms`** vs. `2,506.3 ms` (`16.15x`) | `50.2 ms` | **`0 / 192`** | `72 / 151`<sup>3</sup> |
| **`TinyLlama-1.1B`** (`BF16`) | **`97.3 ms`** vs. `549.8 ms` (`5.65x`) | `13.5 ms` | **`0 / 192`** | `7 / 157`<sup>3</sup> |
| **`Pythia-410M`** (`FP16`) | **`32.3 ms`** vs. `34.2 ms` (`1.06x`) | `6.5 ms` | **`0 / 192`** | **`0 / 192`** |
| **`TinyLlama-1.1B`** (`FP32`) | `4,138.7 ms` vs. `3,932.0 ms` | `37.5 ms` | **`0 / 192`** | **`0 / 192`** |
| **`TinyLlama-1.1B`** (`FP8 E4M3`) | **`738.6 ms`** vs. `868.5 ms` (`1.18x`) | `11.8 ms` | **`0 / 192`** | `13 / 177`<sup>3</sup> |
| **`TinyLlama-1.1B`** (`W8A8 INT8`) | `494.0 ms` vs. `493.9 ms` | `26.9 ms` | **`0 / 192`** | **`0 / 160`** |
| **`TinyLlama-1.1B`** (`GPTQ INT4`) | **`693.5 ms`** vs. `1,384.2 ms` (`2.00x`) | `—` | **`0 / 192`** | **`0 / 155`** |
| **`TinyLlama-1.1B`** (`NVFP4`) | **`589.5 ms`** vs. `594.9 ms` | `—` | **`0 / 192`** | `50 / 147`<sup>3</sup> |

*(<sup>3</sup> Across all `9/9` checkpoints, quantized BitLock and unquantized pure-integer Vulkan Native agreed **`0 / 192`** bit-for-bit (`0` flips, `0` ties, Eager & Graph). On `OLMoE-1B-7B` and `TinyLlama` `BF16`/`FP8`/`NVFP4`, both pure-integer Vulkan paths agreed identically with each other while differing from the `FP32`-accumulating PyTorch references (`hipBLASLt` / `FP32`-activation dequant oracles) due to single-RNE integer vs. `FP32` float reduction order and MoE `top_k = 8` expert-routing sensitivity.)*

---

## 3. Methodology & Definition of `Native`

- **`HF + PyTorch ROCm` (`Native`):** Unmodified `.safetensors` in stock HuggingFace `transformers` + PyTorch ROCm (`hipBLASLt`, `torch._scaled_mm`, `torch._int_mm`, `CUDAGraph`) with zero BitLock runtime or custom kernels.
- **`Vulkan Native` (Unquantized):** Unmodified `.safetensors` inside BitLock's standalone Rust + Vulkan `1.3+` runner (`0` Python, `0` PyTorch, `0` ROCm), isolating compression speedup within the exact same Vulkan engine.
- **`Pure BitLock Vulkan 1.3+` (Quantized):** Offline-quantized `.safetensors` (`--accuracy-mode compact`, `--fp4=true` on `NVFP4`) inside BitLock's standalone Rust + Vulkan `1.3+` runner (`rocm_libraries_loaded = []`).

---

## 4. Static & Structural Verification Gates (`main`)

| Gate | Status | Details |
| :--- | :---: | :--- |
| **Lean `4.35.0` Proof Suite** | `PASS` | `633` audited theorems (`137` Primary + `496` Supporting; `Init`-only, `0` `sorryAx`, `leanchecker --fresh`) |
| **Vulkan SPIR-V `1.6` Audit** | `PASS` | `275` audited shaders (`126` statically enforced / `153` actual `0 OpTypeFloat`), `27/27` self-tests |
| **Math-Hazard Static Sweep** | `PASS` | `0` unlocked Vulkan/Rust findings (`26` frozen `gpu_amd/rdna4/` in [`KNOWN_ISSUES.md`](../KNOWN_ISSUES.md)) |
| **`bitlock gpu-verify --backend vulkan`** | `PASS` | `all_checks_passed = true`, `0` bit mismatches, `0/32` `ExactFunnel` divergences (`BF16`/`FP32`/`FP64`) |
| **Standard + External Vulkan Suites** | `PASS` | `23/23` standard cases (incl. `512M` `L3MC` multi-chunk) + `OLMoE-1B-7B` + `Qwen3-8B`: `0 / 192` flips vs. VK Native |
| **Multimodal, Diverse MoE & `lsi4_vllm`** | `PASS` | `27/27` cases + `dequantize=True` + pure-GPU `lsi4_vllm` (`0` divergences, `-11.4%` to `-30.3%` size, `1.19x–2.35x` speedups) |
| **RDNA 4 HIP Static Audit** | `PASS` | `119/119` Wave32 `.hsaco` kernels (`gpu_amd/rdna4/` frozen) |

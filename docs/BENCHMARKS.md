# BitLock Benchmarks & Verification Methodology

All measurements below were collected fresh on **`main`** (`U-D2P-BF16(4)` `subfmt 32` for `BF16` + current Vulkan `1.3+` shaders across all `7` input dtypes) on **AMD Radeon AI PRO R9700 (`gfx1201`, `32 GiB` GDDR6, Mesa `RADV` Vulkan `1.4.363`)**, using **`3` independent repetitions** (`median` reported), **`128`-token prompt prefill (`TTFT`)**, and **free-running autoregressive greedy decoding** (`3` prompts × `64` new tokens = `192` tokens, `0` teacher-forced evaluation).

---

## 1. Headline Decode & Compression (`Pure BitLock Vulkan 1.3+`)

Every quantized checkpoint below passed **`bitlock verify` (`outcome_lossless_match == true`, `0` byte mismatches)** against unmodified `.safetensors`, with **`0` `stream_sync_calls`**, **`0` `scratch_unpack_launches`**, and **`0` PyTorch / ROCm libraries loaded**:

| Model (`Dtype`) | Disk (`Saved %`) | Vulkan Decode (`BL` / `Nat`) | `HF + ROCm` Eager / Graph |
| :--- | :---: | :---: | :---: |
| **`Qwen3-8B`** (`BF16`) | `16.38 -> 11.91 GB` (`-27.3%`) | **`23.60 / 23.80`** (`1.91x`) | `30.48 / 31.04` |
| **`OLMoE-1B-7B`** (`BF16`, `64` exp) | `13.84 -> 9.98 GB` (`-27.9%`) | **`111.35 / 114.07`** (`1.24x`) | `70.17 / N/A`<sup>1</sup> |
| **`TinyLlama-1.1B`** (`BF16`) | `2.20 -> 1.59 GB` (`-27.9%`) | **`129.32 / 132.67`** (`1.91x`) | `122.58 / 135.34` |
| **`Pythia-410M`** (`FP16`) | `911 -> 846 MB` (`-7.1%`) | **`237.86 / 247.65`** (`2.05x`) | `160.52 / 261.92` |
| **`TinyLlama-1.1B`** (`FP32`) | `4.40 -> 3.85 GB` (`-12.6%`) | **`72.46 / 73.24`** (`2.10x`) | `38.59 / 40.37` |
| **`TinyLlama-1.1B`** (`FP8 E4M3`) | `1.23 -> 1.10 GB` (`-10.3%`) | **`116.45 / 118.37`** (`1.17x`) | `83.15 / 116.39` |
| **`TinyLlama-1.1B`** (`W8A8 INT8`) | `1.23 -> 1.16 GB` (`-5.9%`) | **`108.94 / 110.68`** (`1.27x`) | `48.39 / 74.43` |
| **`TinyLlama-1.1B`** (`GPTQ INT4`) | `768 -> 696 MB` (`-9.4%`) | **`126.96 / 130.16`** (`1.53x`) | *Unsupported*<sup>2</sup> |
| **`TinyLlama-1.1B`** (`NVFP4`, `--fp4`) | `807 -> 735 MB` (`-9.0%`) | **`146.49 / 149.96`** (`1.50x`) | *Unsupported*<sup>2</sup> |

*(Vulkan Decode shows `Eager / Graph` `tok/s` with Eager speedup vs. unquantized Vulkan Native. <sup>1</sup> Stock HF `OlmoeExperts` performs an unpinned host copy that blocks `CUDAGraph`. <sup>2</sup> Stock PyTorch ROCm on `gfx1201` has no native `.g_idx` `GPTQ` or `NVFP4` GEMM kernel.)*

---

## 2. Prefill (`TTFT @ 128 Tokens`) & Parity Breakdown

BitLock's `U-D2P-BF16(4)` `PROTO_V8` CoopMat and grouped-route MoE CoopMat prefill shaders beat unquantized pure-integer Vulkan Native by **`1.48x–5.93x`**, while still trailing float `hipBLASLt` prefill (tracked in Roadmap `#5`):

| Model (`Dtype`) | `TTFT` BitLock vs. VK Native | `TTFT` `HF + ROCm` | Flips vs. VK Native | Flips vs. PyTorch Ref |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen3-8B`** (`BF16`) | **`580.3 ms`** vs. `3,440.0 ms` (`5.93x`) | `46.6 ms` | **`0 / 192`** | **`0 / 192`** |
| **`OLMoE-1B-7B`** (`BF16`) | **`154.0 ms`** vs. `228.7 ms` (`1.48x`) | `50.4 ms` | `0 / 96`<sup>3</sup> | `72 / 151`<sup>3</sup> |
| **`TinyLlama-1.1B`** (`BF16`) | **`95.3 ms`** vs. `552.6 ms` (`5.80x`) | `13.4 ms` | **`0 / 192`** | `7 / 157`<sup>4</sup> |
| **`Pythia-410M`** (`FP16`) | **`31.7 ms`** vs. `34.5 ms` (`1.09x`) | `6.5 ms` | **`0 / 192`** | **`0 / 192`** |
| **`TinyLlama-1.1B`** (`FP32`) | `4,022.9 ms` vs. `3,782.1 ms` | `38.1 ms` | **`0 / 192`** | **`0 / 192`** |
| **`TinyLlama-1.1B`** (`FP8 E4M3`) | **`718.0 ms`** vs. `843.8 ms` (`1.18x`) | `12.0 ms` | **`0 / 192`** | `13 / 177`<sup>4</sup> |
| **`TinyLlama-1.1B`** (`W8A8 INT8`) | `482.6 ms` vs. `483.0 ms` | `26.9 ms` | **`0 / 192`** | **`0 / 160`** |
| **`TinyLlama-1.1B`** (`GPTQ INT4`) | **`689.1 ms`** vs. `1,376.0 ms` (`2.00x`) | `—` | **`0 / 192`** | **`0 / 155`** |
| **`TinyLlama-1.1B`** (`NVFP4`) | **`586.9 ms`** vs. `591.9 ms` | `—` | **`0 / 192`** | `50 / 147`<sup>4</sup> |

*(<sup>3</sup> On `OLMoE-1B-7B`, `Tier A` grouped-route CoopMat `U-D2P-BF16(4)` matched `Tier B` pure-integer `U-D2P-BF16(4)` `0 / 96` across all `3` prompts; unquantized `NativeRawVkMoe` still runs hardware float `BF16` `CoopMat`/`fdot2` `FP32` accumulation, so comparing pure-integer `U-D2P-BF16(4)` against float `NativeRawVkMoe` / PyTorch `hipBLASLt` shows `FP32`-vs-integer reduction differences on `2` of `3` prompts while Prompt `2` matched `0` flips. <sup>4</sup> On `TinyLlama` `BF16`, `FP8`, and `NVFP4`, quantized BitLock and unquantized Vulkan Native agreed **`0 / 192`** bit-for-bit with each other and differed identically from PyTorch `FP32` references at **`1` single token on `1` of `3` prompts** [Prompt `0` tok `22`, Prompt `0` tok `12`, Prompt `1` tok `12`], which cascades through free-running generation while the other `2` prompts had `0` flips.)*

---

## 3. Methodology & Definition of `Native`

- **`HF + PyTorch ROCm` (`Native`):** Unmodified `.safetensors` in stock HuggingFace `transformers` + PyTorch ROCm (`hipBLASLt`, `torch._scaled_mm`, `torch._int_mm`, `CUDAGraph`) with zero BitLock runtime or custom kernels.
- **`Vulkan Native` (Unquantized):** Unmodified `.safetensors` inside BitLock's standalone Rust + Vulkan `1.3+` runner (`0` Python, `0` PyTorch, `0` ROCm), isolating compression speedup within the exact same Vulkan engine.
- **`Pure BitLock Vulkan 1.3+` (Quantized):** Offline-quantized `.safetensors` (`--accuracy-mode compact`, `--fp4=true` on `NVFP4`) inside BitLock's standalone Rust + Vulkan `1.3+` runner (`rocm_libraries_loaded = []`).

---

## 4. Static & Structural Verification Gates (`main`)

| Gate | Status | Details |
| :--- | :---: | :--- |
| **Lean `4.35.0` Proof Suite** | `PASS` | `620` audited theorems (`Init`-only, `0` `sorryAx`, `leanchecker --fresh`) |
| **Vulkan SPIR-V `1.6` Audit** | `PASS` | `275` audited shaders (`114` `0 OpTypeFloat`), `27/27` self-tests |
| **Math-Hazard Static Sweep** | `PASS` | `0` unlocked Vulkan/Rust findings (`26` frozen `gpu_amd/rdna4/` in [`KNOWN_ISSUES.md`](../KNOWN_ISSUES.md)) |
| **`bitlock gpu-verify --backend vulkan`** | `PASS` | `all_backends_passed = true`, `0` bit mismatches, `0/32` `ExactFunnel` divergences (`BF16`/`FP32`/`FP64`) |
| **RDNA 4 HIP Static Audit** | `PASS` | `119/119` Wave32 `.hsaco` kernels (`gpu_amd/rdna4/` frozen) |

# BitLock Benchmarks & Verification Methodology

> [!NOTE]
> **Fresh `U-D2P-BF16(4)` (`subfmt 32`) Benchmark Refresh Pending:**
> Previous tables in `README.md` mixed measurements from the retired `subfmt 31` format and pre-Segment-20 MoE paths. Those stale numbers have been cleared rather than left out of date. A full fresh benchmark sweep on current `main` (`U-D2P-BF16(4)` fused decode, `PROTO_V8` CoopMat prefill, grouped-route CoopMat MoE, plus `FP16` / `FP32` / `FP8` / `INT8` / `GPTQ` / `NVFP4`) will populate this document next.

---

## 1. Test Methodology & Definition of `Native`

- **What `Native` Means (`0` Custom Runtime, `0` Custom Kernels):** `Native` strictly means unmodified `.safetensors` checkpoints executed in stock **HuggingFace `transformers` on PyTorch ROCm** (standard `hipBLASLt`, `torch._scaled_mm`, `torch._int_mm`, and `torch.cuda.CUDAGraph` replay) with zero BitLock runtime code and zero custom Vulkan/HIP kernels.
- **Primary Hardware Testbed:** **AMD Radeon AI PRO R9700 (`gfx1201`, `32 GiB` GDDR6)** running Linux + Mesa `RADV` Vulkan `1.3+`. Community benchmark submissions on NVIDIA, Intel Arc, Apple Silicon (`MoltenVK`), and ARM/mobile GPUs are welcome via GitHub Issues.
- **Evaluation Protocol:**
  - `128`-token prompt prefill (`TTFT` in `ms` and `Prefill tok/s`) followed by free-running autoregressive greedy decoding (`Decode Eager` and `Decode Graph` `tok/s`).
  - Zero teacher-forced evaluation helpers.
  - Every quantized checkpoint must first pass `bitlock verify` (`outcome_lossless_match == true`, `0` byte mismatches strictly against the unmodified `.safetensors`).

### Four-Row Runtime Progression

Each checkpoint is benchmarked across four configurations to separate Python/framework overhead from quantization speedup:

1. **Row 1 — `HF + PyTorch ROCm (Native)`:** Stock `transformers` + PyTorch ROCm on unmodified `.safetensors`.
2. **Row 2 — `BitLock Engine + ROCm (Unquantized, 0 Python)`:** Unmodified `.safetensors` in BitLock's Rust runner linked to ROCm (`libamdhip64` + `libhipblaslt`), isolating Python removal before quantization.
3. **Row 3 — `BitLock + PyTorch ROCm (Quantized, PyTorch)`:** Quantized BitLock `.safetensors` inside `transformers` via `lsi4_hf` (`dequantize=False`).
4. **Row 4 — `Pure BitLock Engine (Quantized, Vulkan 1.3+)`:** Quantized BitLock `.safetensors` executed end-to-end in Rust + Vulkan `1.3+` (`0` Python, `0` PyTorch, `0` ROCm).

---

## 2. Exactness & Verification Scope

When reading parity columns in benchmark tables, keep the exact arithmetic boundary in mind:

- **Weight Round-Trip (`bitlock verify` / `dequantize`):** Mathematically `100%` bit-exact across all `7` input dtypes (`BF16`, `FP16`, `FP32`, `FP8`, `INT8`, `GPTQ INT4`, `NVFP4`).
- **Quantized `BF16` Matmuls (`U-D2P-BF16(4)` `subfmt 32`):** Mathematically `100%` bit-exact (`0 OpTypeFloat` integer dot + `StickyAccI64` -> single final `RNE`) relative to unquantized pure-integer `Passthrough`.
- **Non-Matmul Activation Backbone (`gpu_vulkan/backbone/`):** `RMSNorm`, `LayerNorm`, `RoPE`, `Softmax` / Attention, `SiLU`/`SwiGLU`, and `GELU` still execute on `FP32` float ops and hardware transcendentals today (Roadmap Item #6).
- **Greedy Token Parity vs. PyTorch/ROCm:** Reported `0` greedy flips are **empirical results on the tested prompts and checkpoints** — not a mathematical guarantee that an integer single-RNE runtime can never differ from an `FP32`-accumulating BLAS baseline on an arbitrary prompt or GPU vendor.

---

## 3. Current Static & Structural Verification Receipts (`main`)

| Verification Gate | Status | Details |
| :--- | :---: | :--- |
| **Lean `4.35.0` Proof Suite** | `PASS` | `620` audited theorems (`Init`-only, `0` `sorryAx`, `leanchecker --fresh`) |
| **Vulkan SPIR-V `1.6` Audit** | `PASS` | `275` audited shaders (`114` `0 OpTypeFloat`), `27/27` self-tests |
| **Math-Hazard Static Sweep** | `PASS` | `0` unlocked Vulkan/Rust findings (`26` frozen `gpu_amd/rdna4/` tracked in [`KNOWN_ISSUES.md`](../KNOWN_ISSUES.md)) |
| **RDNA 4 HIP Static Audit** | `PASS` | `119/119` Wave32 `.hsaco` kernels (`gpu_amd/rdna4/` frozen) |

---

## 4. Checkpoint Benchmarks (`main` — Refresh Queued)

Fresh end-to-end `4`-row measurements for current `main` (`U-D2P-BF16(4)` `subfmt 32` + all non-BF16 dtypes) will be added here after the documentation cleanup commit is pushed:

- `Qwen/Qwen3-8B` (`BF16`, `36` layers, `GQA`)
- `allenai/OLMoE-1B-7B-0924-Instruct` (`BF16`, `64` experts, grouped-route CoopMat MoE)
- `TinyLlama-1.1B` (`BF16`, `FP32`, `FP8 E4M3`, `W8A8 INT8`, `GPTQ INT4`, `NVFP4`)
- `Pythia-410M` (`FP16`)
- Multimodal (`Conv1d`/`2d`/`3d`), `2D`/`3D` `MoE`, and pure-GPU `vLLM` worker parity checks

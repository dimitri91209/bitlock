# BitLock Benchmarks & Verification Methodology

All measurements below were collected fresh on AMD Radeon AI PRO R9700 (gfx1201, 32 GiB GDDR6, Mesa RADV Vulkan 1.4.363) via [scripts/run_canonical_benchmark.py](../scripts/run_canonical_benchmark.py) and saved to [benchmarks/canonical_benchmark_results.json](../benchmarks/canonical_benchmark_results.json) (schema version 1, timestamp 2026-12-24T21:20:29Z). That JSON also dynamically drives `GET /api/quant-options` and the `Rec` badges in `bitlock --serve`.

Speed comparisons measure BitLock Vulkan 1.3+ strictly against native unquantized HuggingFace + PyTorch ROCm (PyTorch 2.15.0a0, HIP 7.17.26374; N/A where PyTorch ROCm has no native kernel on gfx1201). Exactness checks compare all 13/13 checkpoints against unmodified `.safetensors` weights on BitLock's pure-integer unquantized Vulkan passthrough path strictly for integer-op consistency, never as a speed baseline. All 13/13 checkpoints achieved 0 free-running greedy token flips across 7,488 compared tokens (0/576 per model, Eager and Graph, 0 ties) and `max_first_logit_abs_diff = 0.0`.

---

## 1. Canonical 256-Token Shared-Question Benchmark

Reproduce all 13 models (or a subset with `--models <keys>`) with one command:

```bash
python3 scripts/run_canonical_benchmark.py --output benchmarks/canonical_benchmark_results.json
```

Each model runs four isolated subprocess stages (temporary quantized copies live under `/dev/shm/bitlock_ephemeral_canon_<key>/` and are deleted right after each model):
1. **Quantize and lossless verify:** `bitlock quantize-model --format safetensors` (plus `--fp4=true` on NVFP4) followed by `bitlock verify` (`outcome_lossless_match == true`, `LD_LIBRARY_PATH` stripped).
2. **256-token decode (3-iter median):** `bitlock model-bench --backend vulkan --graph --gen-tokens 256 --iters 3 --max-seq-len 1024` (pure-Rust `ModelTokenizer`, zero extra env vars).
3. **576-token free-running exactness check:** 3 prompts × 192 tokens (Eager and Graph) vs. pure-integer unquantized Vulkan (`LD_LIBRARY_PATH` stripped, no ROCm libs loaded, no scratch/float/sync launches).
4. **Native HF + PyTorch ROCm baseline:** isolated subprocess with `_rocm_sdk_devel`, rocBLAS on FP32, `torch._scaled_mm` on FP8, and `torch._int_mm` on INT8.

Shared question across all 13 models (wrapped in the native TinyLlama-Chat template on the 5 TinyLlama-Chat checkpoints):

> *"Explain step by step how a CPU executes a machine learning matrix multiplication from loading tensors into cache through writing the final output, including tiling, loop ordering, SIMD vectorization, and memory bandwidth bottlenecks."*

| Model (Dtype, Format ID) | Disk Size (Saved) | BitLock 256t | Native HF + ROCm (E / G) | vs. Native HF (E / G) | Flips vs. Pure-Int VK | vs. HF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3-8B (BF16, ID 10) | 16.38 → 11.94 GB (−27.12%) | **34.15 tok/s** (spec) | 30.89 / 29.72 tok/s | 1.11x / 1.15x | 0 / 576 (0.0) | 245 / 256 |
| OLMoE-1B-7B (BF16, ID 10) | 13.84 → 9.95 GB (−28.12%) | **111.17 tok/s** (spec) | 64.07 / N/A | 1.74x / N/A | 0 / 576 (0.0) | 168 / 256 |
| OLMoE-1B-7B (FP8 E4M3, ID 14) | 7.13 → 6.36 GB (−10.78%) | **89.52 tok/s** (direct) | 23.09 / N/A | 3.88x / N/A | 0 / 576 (0.0) | 242 / 256 |
| OLMoE-1B-7B (W8A8 INT8, ID 7) | 7.14 → 6.59 GB (−7.64%) | **118.55 tok/s** (direct) | 14.43 / N/A | 8.22x / N/A | 0 / 576 (0.0) | 0 / 256 |
| OLMoE-1B-7B (NVFP4, ID 9) | 4.19 → 3.98 GB (−4.97%) | **82.29 tok/s** (direct) | N/A | N/A | 0 / 576 (0.0) | N/A |
| OLMoE-1B-7B (GPTQ INT4, ID 13) | 3.92 → 3.70 GB (−5.61%) | **73.41 tok/s** (direct) | N/A | N/A | 0 / 576 (0.0) | N/A |
| TinyLlama-1.1B (BF16, ID 10) | 2.20 → 1.60 GB (−27.50%) | **148.43 tok/s** (spec) | 128.26 / 128.54 tok/s | 1.16x / 1.15x | 0 / 576 (0.0) | 0 / 256 |
| Pythia-410M (FP16, ID 11) | 911 → 875 MB (−3.98%) | **192.70 tok/s** (spec) | 170.34 / 247.98 tok/s | 1.13x / 0.78x | 0 / 576 (0.0) | 0 / 256 |
| TinyLlama-1.1B (FP32, ID 12) | 4.40 → 3.90 GB (−11.43%) | **60.25 tok/s** (spec) | 38.10 / 39.02 tok/s | 1.58x / 1.54x | 0 / 576 (0.0) | 0 / 256 |
| TinyLlama-1.1B (FP8 E4M3, ID 14) | 1.23 → 1.07 GB (−13.08%) | **119.43 tok/s** (spec) | 85.99 / 114.09 tok/s | 1.39x / 1.05x | 0 / 576 (0.0) | 252 / 256 |
| TinyLlama-1.1B (W8A8 INT8, ID 7) | 1.23 → 1.08 GB (−12.14%) | **115.05 tok/s** (spec) | 49.44 / 73.72 tok/s | 2.33x / 1.56x | 0 / 576 (0.0) | 217 / 256 |
| TinyLlama-1.1B (GPTQ INT4, ID 13) | 768 → 676 MB (−12.04%) | **119.89 tok/s** (spec) | N/A | N/A | 0 / 576 (0.0) | N/A |
| TinyLlama-1.1B (NVFP4, ID 9) | 807 → 727 MB (−9.91%) | **182.47 tok/s** (direct) | N/A | N/A | 0 / 576 (0.0) | N/A |

**Notes:**
- The 5 TinyLlama-Chat checkpoints wrap the shared question in TinyLlama's native chat template across all engines so decode runs the full 256 tokens instead of stopping at EOS on token 1.
- The `vs. HF` column is an informational 256-token prefix comparison against PyTorch ROCm. Differences come from order-dependent FP32/FP8/INT8 float-tree or quantized-activation math vs. BitLock's single-RNE integer accumulation; all 13/13 models remain 0/576 (max diff 0.0) against pure-integer unquantized Vulkan.
- Stock HF `OlmoeExperts` hits a `pin_memory` error during CUDAGraph capture, so OLMoE graph baselines are N/A.
- FP32 uses `TORCH_BLAS_PREFER_HIPBLASLT=0 ROCBLAS_USE_HIPBLASLT=0` before `import torch` because TheRock hipBLASLt lacks FP32 GEMM on gfx1201.
- Stock PyTorch ROCm on gfx1201 has no native `.g_idx` GPTQ or NVFP4 GEMM kernel.

**Format ID mapping:** 10 = `bf16_subtractive_seven_octave`, 11 = `fp16_subtractive_four_octave`, 12 = `fp32_seven_octave_split_draft`, 14 = `fp8_e4m3_seven_octave_split_draft`, 7 = `int8_centered_7bit_swar_tile`, 13 = `gptq_int4_split_three_bit_core`, 9 = `nvfp4_e2m1_delta4_scales`.

### Post-Snapshot Dense BF16 (`FormatId 10`) Optimization Pass (v0.6.0)

`benchmarks/canonical_benchmark_results.json` above remains pinned to the full 13-model 2026-12-24 snapshot until a full 13-model rerun updates it. Following the v0.6.0 dense BF16 optimization pass (modular `< 24 KB` BF16 backbone shaders, draft/verify/`deep_bands` kernel optimizations, GPU eager argmax, and dense `K=7` speculative calibration with zero on-disk format changes), a targeted 3-model rerun via `scripts/run_canonical_benchmark.py --models tinyllama_1_1b_bf16,qwen3_8b,olmoe_1b_7b --skip-hf` measured (same R9700 GPU, `LD_LIBRARY_PATH` stripped, zero extra env vars, `0/576` flips, `0.0` max first logit diff on all 3):

| Model (BF16, ID 10) | 256t Graph (vs. 2026-12-24 Snapshot) | 128t Graph | Eager / 32t Graph | vs. Native HF + ROCm (256t) | Flips (0/576) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TinyLlama-1.1B (`1.595 GB`, −27.50%) | **194.63 tok/s** (+31.1% vs. 148.43) | **200.75 tok/s** | 103.08 / 195.68 tok/s | 1.51x (graph 128.54) | 0 / 576 (0.0) |
| Qwen3-8B (`11.939 GB`, −27.12%) | **36.39 tok/s** (+6.6% vs. 34.15) | **35.45 tok/s** | 17.54 / 31.30 tok/s | 1.18x (eager 30.89) / 1.22x (graph 29.72) | 0 / 576 (0.0) |
| OLMoE-1B-7B (`9.948 GB`, −28.12%) | **117.95 tok/s** (+6.1% vs. 111.17) | N/A | 99.66 / 136.09 tok/s | 1.84x (eager 64.07) | 0 / 576 (0.0) |

---

## 2. Equivalence Suite Receipts (Eager & Graph, 32t Timing / 576t Consistency)

Measured inside the same canonical run (`LD_LIBRARY_PATH` stripped, zero ROCm libs loaded, zero scratch/float/sync launches).

| Model (Dtype, Format ID) | Quantize Time | Exact Bytes (Orig → Quant) | BitLock Eager / Graph (32t) | Flips (E / G) | Max First Logit Diff |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Qwen3-8B (BF16, ID 10) | 114.85 s | 16,381,516,776 → 11,939,047,936 | 14.82 / 27.50 tok/s | 0 / 0 (576t) | 0.0 |
| OLMoE-1B-7B (BF16, ID 10) | 68.21 s | 13,838,721,960 → 9,947,711,488 | 90.23 / 124.56 tok/s | 0 / 0 (576t) | 0.0 |
| OLMoE-1B-7B (FP8 E4M3, ID 14) | 19.80 s | 7,128,609,168 → 6,359,823,104 | 94.83 / 96.70 tok/s | 0 / 0 (576t) | 0.0 |
| OLMoE-1B-7B (W8A8 INT8, ID 7) | 21.79 s | 7,136,861,928 → 6,591,581,184 | 127.47 / 131.00 tok/s | 0 / 0 (576t) | 0.0 |
| OLMoE-1B-7B (NVFP4, ID 9) | 11.12 s | 4,192,939,288 → 3,984,530,176 | 84.55 / 87.55 tok/s | 0 / 0 (576t) | 0.0 |
| OLMoE-1B-7B (GPTQ INT4, ID 13) | 12.64 s | 3,923,107,704 → 3,703,172,352 | 72.77 / 75.92 tok/s | 0 / 0 (576t) | 0.0 |
| TinyLlama-1.1B (BF16, ID 10) | 17.05 s | 2,200,119,864 → 1,595,178,496 | 87.86 / 151.58 tok/s | 0 / 0 (576t) | 0.0 |
| Pythia-410M (FP16, ID 11) | 5.14 s | 911,373,632 → 875,088,128 | 81.00 / 215.26 tok/s | 0 / 0 (576t) | 0.0 |
| TinyLlama-1.1B (FP32, ID 12) | 12.82 s | 4,400,216,536 → 3,897,162,752 | 55.80 / 44.51 tok/s | 0 / 0 (576t) | 0.0 |
| TinyLlama-1.1B (FP8 E4M3, ID 14) | 3.45 s | 1,231,270,880 → 1,070,242,048 | 100.03 / 130.52 tok/s | 0 / 0 (576t) | 0.0 |
| TinyLlama-1.1B (W8A8 INT8, ID 7) | 4.53 s | 1,232,041,608 → 1,082,523,648 | 126.63 / 150.22 tok/s | 0 / 0 (576t) | 0.0 |
| TinyLlama-1.1B (GPTQ INT4, ID 13) | 1.24 s | 768,148,704 → 675,692,032 | 139.60 / 152.66 tok/s | 0 / 0 (576t) | 0.0 |
| TinyLlama-1.1B (NVFP4, ID 9) | 2.22 s | 807,401,832 → 727,369,728 | 218.89 / 227.16 tok/s | 0 / 0 (576t) | 0.0 |

---

## 3. Canonical 128-Token Non-Greedy (Stochastic) Benchmark

Reproduce all 9 models across all 7 source dtypes plus `Qwen3-8B` and `OLMoE-1B-7B` via [scripts/run_canonical_stochastic_benchmark.py](../scripts/run_canonical_stochastic_benchmark.py) ([benchmarks/canonical_stochastic_benchmark_results.json](../benchmarks/canonical_stochastic_benchmark_results.json), timestamp `2026-12-27T01:59:04Z`, `128` decode tokens, `64` `N=1` parity tokens, `seed = 42`):

```bash
env -u LD_LIBRARY_PATH PYTHONDONTWRITEBYTECODE=1 \
  python3 scripts/run_canonical_stochastic_benchmark.py --output benchmarks/canonical_stochastic_benchmark_results.json
```

Checkpoints whose upstream `generation_config.json` enables non-greedy sampling (`Qwen3-8B`: `temperature = 0.6, top_p = 0.95, top_k = 20, repetition_penalty = 1`) run at their unmodified checkpoint defaults; checkpoints whose upstream configs default to greedy run at the shared non-greedy fallback (`temperature = 0.7, top_p = 0.95, top_k = 40, repetition_penalty = 1.05`). Native HF + PyTorch ROCm executes the exact same GPU-resident penalty, `top_k`, `min_p`, and `top_p` pipeline with zero intra-loop host syncs.

| Model (Dtype, Format ID) | Effective Sampling | BitLock Spec (`128t`) | BitLock `N=1` | Native HF + ROCm (E / G) | Seeded `N=1` Flips (E/G, vs. Pure-Int VK) | Self-Spec Penalty Flips |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3-8B (BF16, ID 10) | `T=0.6, p=0.95, k=20, rep=1` *(ckpt)* | **35.35 tok/s** | 16.69 tok/s | 30.79 / 30.32 tok/s | 0/64, 0/64 | 0/32 |
| OLMoE-1B-7B (BF16, ID 10) | `T=0.7, p=0.95, k=40, rep=1.05` | **112.92 tok/s** | 86.67 tok/s | 64.22 / N/A tok/s | 0/64, 0/64 | 0/32 |
| TinyLlama-1.1B (BF16, ID 10) | `T=0.7, p=0.95, k=40, rep=1.05` | **194.38 tok/s** | 96.37 tok/s | 124.63 / 127.89 tok/s | 0/64, 0/64 | 0/32 |
| Pythia-410M (FP16, ID 11) | `T=0.7, p=0.95, k=40, rep=1.05` | **170.66 tok/s** | 78.70 tok/s | 139.87 / 240.49 tok/s | 0/64, 0/64 | 0/32 |
| TinyLlama-1.1B (FP32, ID 12) | `T=0.7, p=0.95, k=40, rep=1.05` | **56.82 tok/s** | 53.54 tok/s | 38.42 / 39.65 tok/s | 0/64, 0/64 | 0/32 |
| TinyLlama-1.1B (FP8 E4M3, ID 14) | `T=0.7, p=0.95, k=40, rep=1.05` | **110.73 tok/s** | 92.87 tok/s | 83.53 / 113.78 tok/s | 0/64, 0/64 | 0/32 |
| TinyLlama-1.1B (W8A8 INT8, ID 7) | `T=0.7, p=0.95, k=40, rep=1.05` | **115.76 tok/s** *(direct)* | 116.72 tok/s | 46.22 / 73.89 tok/s | 0/64, 0/64 | N/A *(direct)* |
| TinyLlama-1.1B (GPTQ INT4, ID 13) | `T=0.7, p=0.95, k=40, rep=1.05` | **135.93 tok/s** | 125.75 tok/s | N/A | 0/64, 0/64 | 0/32 |
| TinyLlama-1.1B (NVFP4, ID 9) | `T=0.7, p=0.95, k=40, rep=1.05` | **186.59 tok/s** *(direct)* | 186.19 tok/s | N/A | 0/64, 0/64 | N/A *(direct)* |

---

## 4. Methodology & Definition of Native

- **Native (HF + PyTorch ROCm):** unmodified `.safetensors` in stock HuggingFace Transformers + PyTorch ROCm (`hipBLASLt`, `rocBLAS`, `torch._scaled_mm`, `torch._int_mm`, CUDAGraph) with no BitLock runtime imports. Sole speed baseline (N/A where unsupported on target hardware).
- **Pure-integer unquantized Vulkan (Passthrough):** unmodified `.safetensors` executed on BitLock's `0 OpTypeFloat`, zero-split-plane path (≤ 16-token chunks, `StickyAccI64`, zero Python/PyTorch/ROCm). Used strictly for exactness verification, never labeled bare "native" and never used for speedup ratios.
- **BitLock Vulkan 1.3+ (quantized):** offline-quantized `.safetensors` (`--fp4=true` on NVFP4) executed through `gpu_vulkan/next_gen/`.

---

## 5. Static & Structural Verification Gates

| Gate | Status | Details |
| :--- | :---: | :--- |
| Lean 4.35.0 proof suite | PASS | 825 audited theorems across 36 imported proof modules (41 files including `AxiomAudit.lean`; 806 `{propext, Classical.choice, Quot.sound}` + 19 zero-axiom; `Init`-only, 0 `sorryAx`, `leanchecker --fresh` passes) |
| Vulkan SPIR-V 1.6 (`gpu_vulkan/bin/`) | PASS | 98 compiled `.spv` (90 `backbone/` + 8 `conv/`, including 28 `sample_logits_*` and 4 pure-integer `spec_verify_reject_*`, audited in `gpu_vulkan/bin/manifest.json`) |
| Vulkan SPIR-V 1.6 (`gpu_vulkan/next_gen/`) | PASS | 173 compiled `.spv` across 7 dtypes (`bf16`: 70, `fp16`: 23, `fp8`: 18, `int8`: 19, `gptq_int4`: 16, `nvfp4`: 17, `fp32`: 10; 271 total in `gpu_vulkan/shader_manifest.json`) |
| Canonical 13/13 greedy benchmark | PASS | `benchmarks/canonical_benchmark_results.json` (2026-12-24; 0/7,488 flips, max diff 0.0 on all 13/13, 0 ties, 0 ROCm libs) |
| Canonical 9/9 stochastic benchmark | PASS | `benchmarks/canonical_stochastic_benchmark_results.json` (2026-12-27; 9/9 `verified: true`, 0/64 `N=1` flips, 0/32 Mode-A self-spec penalty flips, coherent decoded UTF-8 prose, 0 ROCm libs) |
| Dynamic server recommendations | PASS | `GET /api/quant-options` and UI `Rec` badges dynamically parse `benchmarks/canonical_benchmark_results.json` |
| GPTQ shared `col_perm_u16` verification | PASS | Fixed `verify_lossless` (`engine/src/next_gen_codec/verify_lossless/shared_helpers.rs`) mini-safetensors lookup; `tinyllama_1_1b_gptq_int4` and `olmoe_gptq_int4` both pass `verify` and 576t exactness |

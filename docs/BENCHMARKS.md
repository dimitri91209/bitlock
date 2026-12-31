# BitLock Benchmarks & Verification Methodology

All measurements below were collected fresh on AMD Radeon AI PRO R9700 (gfx1201, 32 GiB GDDR6, Mesa RADV Vulkan 1.4.363) via [scripts/run_canonical_benchmark.py](../scripts/run_canonical_benchmark.py) and saved to [benchmarks/canonical_benchmark_results.json](../benchmarks/canonical_benchmark_results.json) (schema version 1, timestamp 2026-12-29T19:04:33Z). That JSON also dynamically drives `GET /api/quant-options` and the `Rec` badges in `bitlock --serve`.

Speed comparisons measure BitLock Vulkan 1.3+ strictly against native unquantized HuggingFace + PyTorch ROCm (PyTorch 2.15.0a0, HIP 7.17.26374; N/A where PyTorch ROCm has no native kernel on gfx1201). Exactness checks compare all 9/9 canonical checkpoints across all 7 input dtypes against unmodified `.safetensors` weights on BitLock's pure-integer unquantized Vulkan passthrough path strictly for integer-op consistency, never as a speed baseline. All 9/9 checkpoints achieved 0 free-running greedy token flips across 5,184 compared tokens (0/576 per model, Eager and Graph, 0 ties) and `max_first_logit_abs_diff = 0.0`, while beating both native HF Eager and HF Graph across every HF-supported dtype.

---

## 1. Canonical 256-Token Shared-Question Benchmark

Reproduce all 9 default models (or include optional `olmoe_{fp8,int8,nvfp4,gptq_int4}` checkpoints by setting `BITLOCK_OLMOE_QUANTS_DIR`, or a subset with `--models <keys>`) with one command:

```bash
python3 scripts/run_canonical_benchmark.py --output benchmarks/canonical_benchmark_results.json
```

Each model runs four isolated subprocess stages (temporary quantized copies live under `/dev/shm/bitlock_ephemeral_canon_<key>/` and are deleted right after each model):
1. **Quantize and lossless verify:** `bitlock quantize-model --format safetensors` (plus `--fp4=true` on NVFP4) followed by `bitlock verify` (`outcome_lossless_match == true`, `LD_LIBRARY_PATH` stripped).
2. **256-token decode (3-iter median):** `bitlock model-bench --backend vulkan --graph --gen-tokens 256 --iters 3 --max-seq-len 1024` (pure-Rust `ModelTokenizer`, zero extra env vars).
3. **576-token free-running exactness check:** 3 prompts × 192 tokens (Eager and Graph) vs. pure-integer unquantized Vulkan (`LD_LIBRARY_PATH` stripped, no ROCm libs loaded, no scratch/float/sync launches).
4. **Native HF + PyTorch ROCm baseline:** isolated subprocess with `_rocm_sdk_devel`, rocBLAS on FP32, `torch._scaled_mm` on FP8, and `torch._int_mm` on INT8.

Shared question across all 9 models (wrapped in the native TinyLlama-Chat template on the 5 TinyLlama-Chat checkpoints):

> *"Explain step by step how a CPU executes a machine learning matrix multiplication from loading tensors into cache through writing the final output, including tiling, loop ordering, SIMD vectorization, and memory bandwidth bottlenecks."*

| Model (Dtype, Format ID) | Disk Size (Saved) | BitLock 256t | Native HF + ROCm (E / G) | vs. Native HF (E / G) | Flips vs. Pure-Int VK | vs. HF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3-8B (BF16, ID 10) | 16.38 → 11.94 GB (−27.12%) | **37.05 tok/s** (spec) | 31.29 / 29.75 tok/s | 1.18x / 1.25x | 0 / 576 (0.0) | 245 / 256 |
| OLMoE-1B-7B (BF16, ID 10) | 13.84 → 9.95 GB (−28.12%) | **120.88 tok/s** (spec) | 65.65 / N/A | 1.84x / N/A | 0 / 576 (0.0) | 168 / 256 |
| TinyLlama-1.1B (BF16, ID 10) | 2.20 → 1.60 GB (−27.50%) | **198.49 tok/s** (spec) | 126.94 / 128.43 tok/s | 1.56x / 1.55x | 0 / 576 (0.0) | 0 / 256 |
| Pythia-410M (FP16, ID 11) | 911 → 875 MB (−3.98%) | **263.33 tok/s** (spec) | 164.03 / 248.87 tok/s | 1.61x / 1.06x | 0 / 576 (0.0) | 0 / 256 |
| TinyLlama-1.1B (FP32, ID 12) | 4.40 → 3.90 GB (−11.43%) | **60.41 tok/s** (spec) | 38.34 / 38.91 tok/s | 1.58x / 1.55x | 0 / 576 (0.0) | 0 / 256 |
| TinyLlama-1.1B (FP8 E4M3, ID 14) | 1.23 → 1.07 GB (−13.08%) | **148.52 tok/s** (spec) | 86.42 / 114.03 tok/s | 1.72x / 1.30x | 0 / 576 (0.0) | 252 / 256 |
| TinyLlama-1.1B (W8A8 INT8, ID 7) | 1.23 → 1.08 GB (−12.14%) | **175.20 tok/s** (spec) | 49.10 / 73.98 tok/s | 3.57x / 2.37x | 0 / 576 (0.0) | 217 / 256 |
| TinyLlama-1.1B (GPTQ INT4, ID 13) | 768 → 678 MB (−11.75%) | **155.15 tok/s** (spec) | N/A | N/A | 0 / 576 (0.0) | N/A |
| TinyLlama-1.1B (NVFP4, ID 9) | 807 → 727 MB (−9.91%) | **210.05 tok/s** (direct) | N/A | N/A | 0 / 576 (0.0) | N/A |

**Notes:**
- The 5 TinyLlama-Chat checkpoints wrap the shared question in TinyLlama's native chat template across all engines so decode runs the full 256 tokens instead of stopping at EOS on token 1.
- The `vs. HF` column is an informational 256-token prefix comparison against PyTorch ROCm. Differences come from order-dependent FP32/FP8/INT8 float-tree or quantized-activation math vs. BitLock's single-RNE integer accumulation; all 9/9 models remain 0/576 (max diff 0.0) against pure-integer unquantized Vulkan.
- Stock HF `OlmoeExperts` hits a `pin_memory` error during CUDAGraph capture, so OLMoE graph baselines are N/A.
- FP32 uses `TORCH_BLAS_PREFER_HIPBLASLT=0 ROCBLAS_USE_HIPBLASLT=0` before `import torch` because TheRock hipBLASLt lacks FP32 GEMM on gfx1201.
- Stock PyTorch ROCm on gfx1201 has no native `.g_idx` GPTQ or NVFP4 GEMM kernel.
- Optional `olmoe_{fp8,int8,nvfp4,gptq_int4}` checkpoints are skipped by default `--models all` unless `BITLOCK_OLMOE_QUANTS_DIR` is provided.

**Format ID mapping:** 10 = `bf16_subtractive_seven_octave`, 11 = `fp16_subtractive_four_octave`, 12 = `fp32_seven_octave_split_draft`, 14 = `fp8_e4m3_seven_octave_split_draft`, 7 = `int8_centered_7bit_swar_tile`, 13 = `gptq_int4_split_three_bit_core`, 9 = `nvfp4_e2m1_delta4_scales`.

---

## 2. Equivalence Suite Receipts (Eager & Graph, 192t × 3 Timing / 576t Consistency)

Measured inside the same canonical run (`LD_LIBRARY_PATH` stripped, zero ROCm libs loaded, zero scratch/float/sync launches).

| Model (Dtype, Format ID) | Quantize Time | Exact Bytes (Orig → Quant) | BitLock Eager / Graph | Flips (E / G) | Max First Logit Diff |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Qwen3-8B (BF16, ID 10) | 123.52 s | 16,381,516,776 → 11,939,048,192 | 17.26 / 29.96 tok/s | 0 / 0 (576t) | 0.0 |
| OLMoE-1B-7B (BF16, ID 10) | 86.25 s | 13,838,721,960 → 9,947,711,488 | 99.80 / 137.83 tok/s | 0 / 0 (576t) | 0.0 |
| TinyLlama-1.1B (BF16, ID 10) | 13.86 s | 2,200,119,864 → 1,595,178,496 | 100.69 / 186.62 tok/s | 0 / 0 (576t) | 0.0 |
| Pythia-410M (FP16, ID 11) | 3.52 s | 911,373,632 → 875,088,128 | 92.47 / 251.74 tok/s | 0 / 0 (576t) | 0.0 |
| TinyLlama-1.1B (FP32, ID 12) | 7.17 s | 4,400,216,536 → 3,897,163,008 | 34.45 / 49.15 tok/s | 0 / 0 (576t) | 0.0 |
| TinyLlama-1.1B (FP8 E4M3, ID 14) | 1.24 s | 1,231,270,880 → 1,070,242,304 | 98.10 / 165.01 tok/s | 0 / 0 (576t) | 0.0 |
| TinyLlama-1.1B (W8A8 INT8, ID 7) | 2.37 s | 1,232,041,608 → 1,082,523,648 | 160.34 / 209.97 tok/s | 0 / 0 (576t) | 0.0 |
| TinyLlama-1.1B (GPTQ INT4, ID 13) | 1.27 s | 768,148,704 → 677,853,440 | 139.84 / 156.73 tok/s | 0 / 0 (576t) | 0.0 |
| TinyLlama-1.1B (NVFP4, ID 9) | 1.24 s | 807,401,832 → 727,369,984 | 221.82 / 232.42 tok/s | 0 / 0 (576t) | 0.0 |

---

## 3. Canonical 128-Token Non-Greedy (Stochastic) Benchmark

Reproduce all 9 models across all 7 source dtypes plus `Qwen3-8B` and `OLMoE-1B-7B` via [scripts/run_canonical_stochastic_benchmark.py](../scripts/run_canonical_stochastic_benchmark.py) ([benchmarks/canonical_stochastic_benchmark_results.json](../benchmarks/canonical_stochastic_benchmark_results.json), timestamp `2026-12-29T19:19:37Z`, `128` decode tokens, `64` `N=1` parity tokens, `seed = 42`):

```bash
env -u LD_LIBRARY_PATH PYTHONDONTWRITEBYTECODE=1 \
  python3 scripts/run_canonical_stochastic_benchmark.py --output benchmarks/canonical_stochastic_benchmark_results.json
```

Checkpoints whose upstream `generation_config.json` enables non-greedy sampling (`Qwen3-8B`: `temperature = 0.6, top_p = 0.95, top_k = 20, repetition_penalty = 1`) run at their unmodified checkpoint defaults; checkpoints whose upstream configs default to greedy run at the shared non-greedy fallback (`temperature = 0.7, top_p = 0.95, top_k = 40, repetition_penalty = 1.05`). Native HF + PyTorch ROCm executes the exact same GPU-resident penalty, `top_k`, `min_p`, and `top_p` pipeline with zero intra-loop host syncs.

| Model (Dtype, Format ID) | Effective Sampling | BitLock Spec (`128t`) | BitLock `N=1` | Native HF + ROCm (E / G) | Seeded `N=1` Flips (E/G, vs. Pure-Int VK) | Self-Spec Penalty Flips |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3-8B (BF16, ID 10) | `T=0.6, p=0.95, k=20, rep=1` *(ckpt)* | **35.34 tok/s** | 16.70 tok/s | 31.17 / 30.27 tok/s | 0/64, 0/64 | 0/32 |
| OLMoE-1B-7B (BF16, ID 10) | `T=0.7, p=0.95, k=40, rep=1.05` | **120.20 tok/s** | 91.58 tok/s | 64.51 / N/A tok/s | 0/64, 0/64 | 0/32 |
| TinyLlama-1.1B (BF16, ID 10) | `T=0.7, p=0.95, k=40, rep=1.05` | **194.25 tok/s** | 96.21 tok/s | 122.44 / 128.13 tok/s | 0/64, 0/64 | 0/32 |
| Pythia-410M (FP16, ID 11) | `T=0.7, p=0.95, k=40, rep=1.05` | **171.72 tok/s** | 91.42 tok/s | 164.71 / 240.96 tok/s | 0/64, 0/64 | 0/32 |
| TinyLlama-1.1B (FP32, ID 12) | `T=0.7, p=0.95, k=40, rep=1.05` | **50.76 tok/s** | 33.49 tok/s | 38.79 / 39.55 tok/s | 0/64, 0/64 | 0/32 |
| TinyLlama-1.1B (FP8 E4M3, ID 14) | `T=0.7, p=0.95, k=40, rep=1.05` | **99.68 tok/s** | 90.72 tok/s | 83.67 / 113.43 tok/s | 0/64, 0/64 | 0/32 |
| TinyLlama-1.1B (W8A8 INT8, ID 7) | `T=0.7, p=0.95, k=40, rep=1.05` | **179.42 tok/s** | 144.76 tok/s | 48.53 / 74.12 tok/s | 0/64, 0/64 | N/A *(harness-skipped)* |
| TinyLlama-1.1B (GPTQ INT4, ID 13) | `T=0.7, p=0.95, k=40, rep=1.05` | **134.05 tok/s** | 128.38 tok/s | N/A | 0/64, 0/64 | 0/32 |
| TinyLlama-1.1B (NVFP4, ID 9) | `T=0.7, p=0.95, k=40, rep=1.05` | **189.90 tok/s** *(direct)* | 189.70 tok/s | N/A | 0/64, 0/64 | N/A *(direct)* |

---

## 4. Methodology & Definition of Native

- **Native (HF + PyTorch ROCm):** unmodified `.safetensors` in stock HuggingFace Transformers + PyTorch ROCm (`hipBLASLt`, `rocBLAS`, `torch._scaled_mm`, `torch._int_mm`, CUDAGraph) with no BitLock runtime imports. Sole speed baseline (N/A where unsupported on target hardware).
- **Pure-integer unquantized Vulkan (Passthrough):** unmodified `.safetensors` executed on BitLock's `0 OpTypeFloat`, zero-split-plane path (≤ 16-token chunks, `StickyAccI64`, zero Python/PyTorch/ROCm). Used strictly for exactness verification, never labeled bare "native" and never used for speedup ratios.
- **BitLock Vulkan 1.3+ (quantized):** offline-quantized `.safetensors` (`--fp4=true` on NVFP4) executed through `gpu_vulkan/next_gen/`.

---

## 5. Static & Structural Verification Gates

| Gate | Status | Details |
| :--- | :---: | :--- |
| Lean 4.35.0 proof suite | PASS | 846 audited theorems across 37 imported proof modules (42 files including `AxiomAudit.lean`; 826 `{propext, Classical.choice, Quot.sound}` + 20 zero-axiom; `Init`-only, 0 `sorryAx`, `leanchecker --fresh` passes) |
| Vulkan SPIR-V 1.6 (`gpu_vulkan/bin/`) | PASS | 110 compiled `.spv` (102 `backbone/` + 8 `conv/`, including 28 `sample_logits_*`, 4 pure-integer `spec_verify_reject_*`, and 2 pure-integer `elem_residual_add_fp16_*`, audited in `gpu_vulkan/bin/manifest.json`) |
| Vulkan SPIR-V 1.6 (`gpu_vulkan/next_gen/`) | PASS | 184 compiled `.spv` across 7 dtypes (`bf16`: 58, `fp16`: 25, `fp8`: 25, `int8`: 23, `gptq_int4`: 22, `nvfp4`: 21, `fp32`: 10; 294 total in `gpu_vulkan/shader_manifest.json`; 0 GPU LUTs, 0 `OpTypeFloat`, 0 `Int64`) |
| Canonical 9/9 greedy benchmark | PASS | `benchmarks/canonical_benchmark_results.json` (2026-12-29; 0/5,184 flips, max diff 0.0 on all 9/9, 0 ties, 0 ROCm libs, beats HF Eager & HF Graph across every HF-supported dtype) |
| Canonical 9/9 stochastic benchmark | PASS | `benchmarks/canonical_stochastic_benchmark_results.json` (2026-12-29; 9/9 `verified: true`, 0/64 `N=1` flips, 0/32 Mode-A self-spec penalty flips, coherent decoded UTF-8 prose, 0 ROCm libs) |
| Dynamic server recommendations | PASS | `GET /api/quant-options` and UI `Rec` badges dynamically parse `benchmarks/canonical_benchmark_results.json` (Rule #1 compliant, strictly vs. native HF/PyTorch) |
| GPTQ shared `col_perm_u16` verification | PASS | Fixed `verify_lossless` (`engine/src/next_gen_codec/verify_lossless/shared_helpers.rs`) mini-safetensors lookup; `tinyllama_1_1b_gptq_int4` passes `verify` and 576t exactness |

---

## 6. Community Benchmarks (Zero-Dependency, Any Vulkan 1.3+ GPU)

Run a reproducible benchmark on **Linux, Windows, macOS (Apple Silicon / MoltenVK), or Android (Termux)** using **Python 3 standard library only** (`0` `pip install`, no PyTorch or HuggingFace Python packages). The script downloads ungated HuggingFace `.safetensors` checkpoints directly over HTTPS, runs all four stages per model (offline quantization, bit-exact weight verification, 256-token decode benchmark, and 576-token free-running greedy exactness check), deletes each temporary quantized directory right after that model finishes, and prints a ready-to-paste Markdown report.

**Linux, macOS, and Android (Termux):**
```bash
python3 scripts/community_benchmark.py --preset quick --compute-units <N>
```

**Windows (PowerShell):**
```powershell
py -3 scripts\community_benchmark.py --preset quick --compute-units <N>
```

Replace `<N>` with your GPU's compute unit count from [INSTALL.md Step B](../INSTALL.md#step-b-find-your-gpu-compute-units) (or omit `--compute-units` to use `auto`).

**Presets:**
- `quick` *(default)*: `tinyllama_1_1b_bf16`, `pythia_410m_fp16` (`3.11 GB` source download; `>= 4 GB` VRAM, `>= 6 GB` free disk)
- `standard`: all 7 TinyLlama and Pythia checkpoints across all 7 input dtypes (`11.35 GB` source download; `>= 6 GB` VRAM, `>= 16 GB` free disk)
- `full`: all 9 canonical checkpoints including `qwen3_8b` and `olmoe_1b_7b` (`41.57 GB` source download; `>= 20 GB` VRAM, `>= 48 GB` host RAM, `>= 60 GB` free disk)

**CLI Flags:**

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--preset {quick,standard,full}` | `quick` | Select a preset model group (`quick`, `standard`, or `full`) |
| `--models <csv>` | *(preset)* | Comma-separated subset of catalog model keys (overrides `--preset`) |
| `--models-dir <path>` | `./models` | Directory for downloaded or existing `.safetensors` checkpoints |
| `--skip-download` | `false` | Use local checkpoints only and fail if missing (zero network calls) |
| `--compute-units <N\|auto>` | `auto` | GPU compute unit count (AMD CU, NVIDIA SM, Intel Xe-Core) |
| `--max-memory <SIZE\|auto>` | `auto` | Host RAM cap for offline quantization and verification (for example `12G`) |
| `--vulkan-device <index\|name>` | *(default GPU)* | Select a specific Vulkan device via `BITLOCK_VULKAN_DEVICE` |
| `--work-dir <path>` | *(auto temp)* | Override the temporary workspace parent directory for ephemeral quantized files |
| `--bitlock-bin <path>` | *(auto)* | Explicit path to the `bitlock` / `bitlock.exe` binary |
| `--build` | `false` | Build `bitlock` offline first (`cargo build --release --offline --manifest-path engine/Cargo.toml`) |
| `--verify-eager` | `false` | Add a second eager-mode exactness pass (`+576` tokens per model, `1,152` total) |
| `--json-out <path>` | *(none)* | Write structured integer/string JSON report (`schema_version = 1`) |
| `--dry-run` | `false` | Print planned models, download sizes, and commands without network or GPU calls |

**Methodology note:** Because this zero-dependency script does not run PyTorch or HuggingFace, it reports BitLock Vulkan 1.3+ throughput only (no `vs. Native HF` speedup ratio is printed). Free-running greedy exactness (`0`-flip parity) is checked against unmodified `.safetensors` weights on BitLock's **pure-integer unquantized Vulkan** path strictly for integer-op consistency — never labeled bare "native" and never used as a speed baseline.

**Sharing results:** Copy and paste the printed Markdown block directly into a GitHub Issue. Local home paths, usernames, and `HF_TOKEN` values are never emitted in the Markdown or JSON output.

# BitLock

BF16 IS CURRENTLY NOT WORKING IN THE LATEST RELEASE IN --compact (default) MODE, PASS --strict AT RUNTIME OR USE THE PREVIOUS ALPHA VERSION IF YOU NEED BF16 SUPPORT. I BELIEVE ALL OTHER DTYPES STILL WORK PROPERLY, AND GAIN SIGNIFICANT IMPROVEMENTS IN DECODE SPEEDS COMPARED TO THE PREVIOUS ALPHA RELEASE DUE TO SHADER HARDWARE AUTO-DETECT AND DYNAMIC WAVE/WORKGROUP SIZE DETECTION. ALTERNATIVELY PASS --disable-bf16 AT RUNTIME. I STILL NEED ANY PERFORMANCE DATA METRICS FROM OTHER HARDWARE, SO PLEASE DON'T HESITATE TO UPLOAD YOUR DATA AS AN ISSUE ON THE REPO. 

DISCLAIMER: THIS ENTIRE REPO IS IN A PRE-ALPHA STATE. RUNTIME, SHADERS/KERNELS SUPPORTED ARCHITECTURES, SUPPORTED MODEL TYPES, ETC. MAY CHANGE AT ANY TIME. I CANNOT GUARANTEE THAT A GIT CLONE OF THIS REPO WILL WORK. IF YOU CHECK THE RELEASES, THEY ARE GENERALLY PUSHED AT STABLE-ISH POINTS BUT WILL LIKELY PERFORM POORLY COMPARED TO MAIN. IF YOU'D LIKE TO CONTRIBUTE TO THE REPO PLEASE ENSURE YOUR PR BODY / ISSUE IS WELL WRITTEN. I AM CERTAINLY OPEN TO CONTRIBUTIONS. IF YOU'D LIKE TO SUBMIT PERFORMANCE DATA PLEASE OPEN AN ISSUE WITH YOUR RESULTS. 

**BitLock** (`bitlock` / `lsi4` v0.3) is a data-free, `100%` bit-exact quantization compiler and zero-decompression GPU runtime for `.safetensors` models across **`FP32`**, **`FP16`**, **`BF16`**, **`FP8`** (`E4M3` / `E5M2`), **`INT8`**, **`GPTQ` / `AWQ` `INT4`**, and **`NVFP4`** (`E2M1` + `UE4M3`).

Instead of rounding weights or wrapping shards in slow entropy coders (`0` `zstd`, `LZ4`, `ANS`, or Huffman), BitLock strips redundant exponent, sign, and zero bits offline into `256`-byte-aligned `[16 x 64]` hardware tiles and executes them **directly from GPU VRAM** with zero dense weight unpacking.

Every quantized checkpoint satisfies three hard invariants against the unmodified `.safetensors` input:

- **Smaller (`quantized_bytes < original_bytes`, `100%` Bit-Exact):** Every weight round-trips bit-for-bit (`bitlock verify` -> `outcome_lossless_match == true`). Any tensor that cannot both shrink byte size and beat native latency stays verbatim `Passthrough`.
- **Faster (`bitlock_tok_s > native_safetensors_tok_s`, Eager & Graph):** Streams `10.9%–48.4%` fewer weight bytes directly into hardware dot-product and Cooperative-Matrix / Matrix-Core units (`0` scratch unpacks, `0` per-token host syncs, `0` steady-state allocations).
- **Zero Greedy Token Flips (`free_running_divergences == 0`, `0` Ties):** Verified across `Qwen/Qwen3-8B` (`BF16`), `allenai/OLMoE-1B-7B-0924-Instruct` (`64` experts), `23/23` standard equivalence cases (`7` input dtypes), and `27/27` multimodal (`Conv1d`/`2d`/`3d`) & `2D`/`3D` `MoE` checkpoints.

**Quick Links:** [License (`Apache-2.0`)](LICENSE) · [DOI (`10.5281/zenodo.24671233`)](https://doi.org/10.5281/zenodo.24671233) · [`490` Lean `4.35.0` Theorems (`0` `sorryAx`)](proofs/README.md) · [Accumulator Width Law](proofs/ACCUMULATOR_WIDTH_REFERENCE.md) · [`236` Vulkan SPIR-V `1.6` Shaders (`114` `0 OpTypeFloat`)](gpu_vulkan/VULKAN_SPIRV_AUDIT.json) · [`119` RDNA 4 `.hsaco` Kernels](gpu_amd/MULTI_ARCH_ISA_AUDIT.json) · [Known Issues](KNOWN_ISSUES.md)

---

## Why Pure Integer? Float-to-Dyadic-Integer Lift & Sticky-LSB Accumulators vs. 4,288-Bit Superaccumulators

BitLock executes quantized floating-point models as **exact integer linear algebra** from weight tiles all the way to the single final IEEE-754 Round-to-Nearest-Even (`RNE`) output cast:

1. **Exact Float-to-Dyadic-Integer Conversion (`0` Float Drift):** Every finite binary floating-point weight or runtime activation (`BF16`, `FP16`, `FP32`, `FP8`, `NVFP4`) is already an exact signed integer mantissa scaled by a power of two, $(-1)^s m_{\text{int}} \cdot 2^e$. Relative to a shared `[16 x 64]` row/block top exponent $e_{\max}$, BitLock lifts weights offline via leading-zero octave recovery (`clz32` / `clz64`, storing `0` per-weight exponent bits inside an octave window) and slices runtime activations on the fly into `8`-bit `BFP24` integer limbs `[b2, b1, b0]` (`^ 0x80` unsigned-to-`SINT8` centered for matrix cores). Two-Plane `subfmt 31` splits `BF16` tiles into an `INT8` `Plane-A` (`1,040 B` = `8.125 bpw`) plus a `clz`-octave-trimmed `Plane-B` residual and `2`-slot `raw16` escape pool, so inner dot products run directly on **`32`-bit integer hardware** (`OpSDot`, `SINT8 CoopMat`, `V_DOT`, `WMMA`; **`114 / 236`** Vulkan SPIR-V `1.6` shaders contain **`0` `OpTypeFloat` instructions**).
2. **Sticky-LSB Narrow Integer Accumulators (`32` / `64` / `128`-Bit) vs. `4,288`-Bit (`4K+`-Bit) Kulisch Superaccumulators:** Summing exact IEEE-754 products across the full `FP32` exponent range (`[-149, +127]`, plus `48`-bit product mantissas and carry guard bits) classically requires a **`4,288`-bit (`4K+`-bit = `536 B` = `134 x 32`-bit words) Kulisch fixed-point superaccumulator** per lane in registers or shared memory—destroying GPU subgroup occupancy and memory bandwidth. BitLock replaces `4K+`-bit fixed-point arrays with a machine-checked **Sticky-LSB Sliding Window** `(acc_signed, exp2)` ([`ACCUMULATOR_WIDTH_REFERENCE.md`](proofs/ACCUMULATOR_WIDTH_REFERENCE.md), certified by `rdna4_sticky_acc_i32_no_overflow_and_single_final_rne_exact`, `sticky_i64_dtype_matched_rne_exact`, and `sticky_lsb_superacc_rne_exact`): whenever a lower-exponent partial sum shifts right to align with the running top exponent, every shifted-out nonzero bit is collapsed via bitwise `OR` into bit `0` (the sticky bit) before one final integer `RNE` cast. Because IEEE-754 `RNE` depends only on the target mantissa bits, the halfway round bit, and whether *any* lower bit is nonzero, Sticky-LSB windows produce **`100%` bit-identical single-step `RNE` results** (`0` `FP32 -> BF16/FP16` double rounding, `0` dynamic `K`-split or subgroup order drift) in **`33x–134x` fewer bits** at full GPU register occupancy:

| Accumulator Design | State Width per Output | Size vs. `4,288`-Bit Kulisch | Rounding & Order Properties | GPU Register Occupancy & Scope |
| :--- | :---: | :---: | :--- | :--- |
| **Classical Kulisch Fixed-Point Superaccumulator** | `4,288` bits (`536 B`) | `1.0x` (baseline) | Exact single-step `RNE` | Spills `134` VGPRs/lane or saturates shared memory (`1–2` waves/SIMD) |
| **`StickyAccI32` (`sticky_int32_accumulator`)** | **`32` bits** (`< 2^29` window + `exp2`) | **`134x` smaller** | Exact single-step `RNE` within `< 2^29` (`21` guard bits over `BF16`) | **`2` VGPRs** — default for `<= 64`-col dots, `WHT-64`, `W8A8`, `OLMoE` combine & `add2` |
| **`StickyAccI64` (`sticky_int64_accumulator`)** | **`64` bits** (`62`-bit window + sticky LSB) | **`67x` smaller** | Exact single-step `RNE` (`54` guard bits over `BF16`, `38` over `FP32`, `0` `Split-K` drift) | **`3` VGPRs (`16+` Subgroups/SIMD)** — all non-`FP32` cross-tile `K`-merges & `ExactFunnel` |
| **`StickySuperAccI128` (`sticky_int128_accumulator`)** | **`128` bits** (`126`-bit `2 x u64` + sticky LSB) | **`33.5x` smaller** | Exact single-step `FP32` `RNE` (`102` guard bits over `FP32`, `0` `256`-bit math) | Isolated strictly to `FP32`/`FP64` weights, sub-`64` companion `GEMM` & `FP32`-I/O `MoE` |

---

## Spotlight: `Qwen/Qwen3-8B` (`BF16`) — `100%` Bit-Exact, `0 OpTypeFloat` Pure-Integer, `-23.52%` Smaller, Faster Than Both Pure Vulkan Native (`1.80x`) & Stock PyTorch ROCm

Quantizing unmodified **`Qwen/Qwen3-8B`** (`BF16`, `36` layers, `GQA`, `151,936` vocabulary) offline with `--accuracy-mode compact` into pure-integer two-plane **`subfmt 31`** + `8`-octave **`subfmt 21/22`** shrinks disk & GPU weight VRAM from **`16.38 GB -> 12.53 GB`** (`16,381,516,776 -> 12,527,933,232 B`, **`1.3076x`**, **`-23.52%`** = **`3.85 GB` / `3.59 GiB` freed**, enough for `~26K` extra native `BF16` KV-cache tokens) with **`100%` bit-for-bit weight reconstruction** (`5/5` shards `bitlock verify` -> `bit_exact_match == true`, `outcome_lossless_match == true`, `byte_mismatches == 0` strictly against the unmodified `.safetensors`), **`1.80x` faster greedy decode** than unquantized Pure Vulkan Native (`17.18 / 17.26 tok/s`, itself upgraded `+72%` from `10.04 / 10.01 tok/s` via `61`-octave `StickyAccI64` pre-accumulation), and faster Eager & Graph decode than stock HuggingFace `transformers` + PyTorch ROCm (`hipBLASLt`) on **AMD Radeon AI PRO R9700 (`gfx1201`, `32 GiB` GDDR6)**:

| Runtime Configuration (`Qwen/Qwen3-8B`, `BF16`, Greedy Decode) | Disk / Weight VRAM | Decode Eager (`tok/s`) | Decode Graph (`tok/s`) | Greedy Flips / Ties |
| :--- | :-: | :-: | :-: | :-: |
| `HF + PyTorch ROCm (Native, No Quantization)` *(Stock `transformers` + `hipBLASLt`)* | `16.38 GB` (`1.000x`) | `30.47` | `31.05` | `0` / `0` |
| `Pure BitLock Engine (Unquantized Native, Vulkan 1.3+, 0 OpTypeFloat)` | `16.38 GB` (`1.000x`) | `17.18` | `17.26` | `0` / `0` |
| `BitLock Engine + ROCm (Unquantized, 0 Python)` | `16.38 GB` (`1.000x`) | `35.26` (`1.16x`) | `35.68` (`1.15x`) | `0` / `0` |
| **`Pure BitLock Engine (Quantized subfmt 31, Vulkan 1.3+, 0 PyTorch / 0 ROCm)`** | **`12.53 GB` (`-23.52%`)** | **`30.87` (`1.80x` vs VK Native)** | **`31.10` (`1.80x` vs VK Native)** | **`0` / `0`** |

*(Full 4-row progression across all `9` checkpoints is in [§2.3](#23-end-to-end-4-row-runtime-comparison-9-checkpoints-exact-display-order). On Row 4, `rocm_libraries_loaded = []`, `scratch_unpack_launches = 0`, `stream_sync_calls = 0`, `default_spec_k = 7` (`N = 8`), and `0 / 192` Eager & Graph greedy token flips (`0` ties) occur against both unquantized Pure Vulkan Native (`17.18 / 17.26 tok/s`, `1.80x` speedup) and stock `HF + PyTorch ROCm` (`30.47 / 31.05 tok/s`); `--accuracy-mode strict` remains `100%` bit-exact `subfmt 21/22` preserving `-0.0` via `61`-octave `StickyAccI64`.)*

### How `Qwen/Qwen3-8B` Is Stored (`399` Tensors -> `254` Quantized, `0` Entropy Coders)

Every `[16 x 64]` weight tile (`1,024` `BF16` weights = `2,048 B` native) is packed into `256`-byte-aligned pure-integer GPU tile planes, streaming `1,040 B` (`8.125 bpw`) `Plane-A` on `K = 7` self-speculative draft steps and amortizing `clz`-octave-trimmed `Plane-B` across single-pass fused `Tier A` `SINT8` `CoopMat` verification:

| Tensor Group (`399` Total) | Compact GPU Tile Format Written Into `.safetensors` | Tile Bytes vs `2,048 B` Native | Execution Path |
| :--- | :--- | :-: | :--- |
| **`252 / 252` Attention & MLP Linear Matrices** (`q/k/v/o/gate/up/down_proj` x `36` layers) | **Pure-integer Two-Plane post-lift `BF16` (`subfmt 31`, `0 OpTypeFloat`)** (`1,040 B` `Plane-A` `8.125 bpw` centered `qA` + `16 B` optimal row anchor + `clz`-octave-trimmed `u16` `Plane-B` + `2`-slot `raw16` escape pool) alongside `8`-octave `subfmt 21/22` tiles | **`1,040 B` `Plane-A` + `clz`-trimmed `Plane-B` (`-23.52%` checkpoint total)** | `K = 7` / `N = 8` self-speculative decode: `gemv_int8_sub7_n1` `Plane-A` draft + single-pass fused `Tier A` `[b2 \| b1 ^ 0x80]` `SINT8` `CoopMat` (`96` VGPRs, `16` Subgroups/SIMD) + inline `act_tail_mask64` `StickyAccI64` -> single final integer `RNE` (`0 OpTypeFloat`, `0` intermediate `acc_i64_buf`) |
| **`lm_head.weight`** (`151,936 x 4,096`) | **Two-Plane Cauchy–Schwarz `ExactFunnel`:** `INT8` top-slice `Plane-A` (`1,024 B` + `16 B` `e_max`) + upward-rounded block-$L_2$ `RowEnvelope` bounds + variable-width low-bit residual `Plane-B` (`100%` VRAM-resident on `32 GiB` GDDR6) | **`1,040 B` `Plane-A`** + residual tail | `Plane-A` prunes `> 95%–99%` of vocab rows on GPU; `Plane-B` scores survivors in exact `64`-bit integer math (`0` false negatives) |
| **`model.embed_tokens.weight`** (`151,936 x 4,096`) | **`64`-weight shared-exponent `BF16` block plane** (`1` shared top exponent + compact octave-shifted mantissas per `64` channels) | Variable per `64`-elem block | `O(1)` random-access GPU token gather (`0` full-table decompression) |
| **`145` `1D` `RMSNorm` Vectors** (`input`/`post_attn`, per-head `128`-dim `q_norm`/`k_norm`, `model.norm`) | Verbatim `Passthrough` `BF16` (`599 KiB` total = `< 0.01%` of checkpoint) | Native `BF16` | Fused exact `RMSNorm` backbone shader |

---

## Table of Contents

1. [Quantization Backbone: Lean-Proved Float-to-`Int` Theorem & Lossless Hadamard Rotation](#1-quantization-backbone-lean-proved-float-to-int-theorem--lossless-hadamard-rotation)
2. [Verified Benchmarks (`Vulkan 1.3+`, `PyTorch ROCm` & `AMD RDNA 4 HIP`)](#2-verified-benchmarks-vulkan-13-pytorch-rocm--amd-rdna-4-hip)
3. [Supported Platforms & Backends](#3-supported-platforms--backends)
4. [Quick Start & KV Cache Sizing](#4-quick-start--kv-cache-sizing)
5. [Serving Through `vLLM`, `Transformers Serve`, `OpenCode` & `Lemonade`](#5-serving-through-vllm-transformers-serve-opencode--lemonade)
6. [CLI, Flags, Environment Variables & Library Discovery](#6-cli-flags-environment-variables--library-discovery)
7. [Building From Source (`--offline`) & Proof Replay](#7-building-from-source---offline--proof-replay)
8. [Lean `4.35.0` Proof Index, Roadmap & License](#8-lean-4350-proof-index-roadmap--license)

---

## 1. Quantization Backbone: Lean-Proved Float-to-`Int` Theorem & Lossless Hadamard Rotation

BitLock rests on a simple machine-checked mathematical observation: **every finite binary floating-point weight is already an exact integer scaled by a shared block power of two.** Lifting floats into exact intermediate integers ($\mathbb{Z}$) makes Walsh–Hadamard ($H_{64}$) rotation **100% lossless**—solving the IEEE butterfly rounding drift that previously prevented exact float-to-integer rotation in `QuIP#`, `QuaRot`, and `SpinQuant`—before peeling weights into compact hardware target dtypes:

```mermaid
flowchart LR
    A["1. Exact Float-to-Int Dyadic Lift (clz / Octave Windows)"] --> B["2. Lossless Integer Hadamard Rotation (H64 over Z)"]
    B --> C["3. Peeling Into Target Dtypes (2:4 Sparse-INT4, INT8, Compact Float)"]
    C --> D["4. Cauchy-Schwarz ExactFunnel + Sticky Int → Single RNE"]
```

### 1.1 Expressing Floats as Exact Integers & Lossless $H_{64}$ Rotation (`Float <-> Int`)

**1. Exact `Float <-> Int` Dyadic Bijection (`DyadicOctaveBijection.lean`):** Any normal float $w = (-1)^s (2^P + m) \cdot 2^{e - B - P}$ across `FP8`, `BF16`, `FP16`, `FP32`, and `FP64` factors relative to a block top exponent $e_{\max}$ into an **exact signed integer** $Q \in \mathbb{Z}$ (`clz_octave_recovery_bijection`, `clz64_octave_recovery_bijection`, `baost4_universal_full_domain_roundtrip`, `baost4_f64_full_domain_roundtrip`). Within a `4`-octave window, a single leading-zero count (`clz`) recovers $(s, e, m)$ in **zero per-weight exponent bits**:

$$
Q = (-1)^s (2^P + m)\,2^{3 - (e_{\max} - e)} \in \mathbb{Z}, \qquad k = \mathrm{msb}(|Q|) - P, \qquad e = e_{\max} - (3 - k), \qquad m = (|Q| \gg k) - 2^P
$$

**2. Lossless Walsh–Hadamard Rotation Over $\mathbb{Z}$ (`Hadamard64AndResidualPeeling.lean`):** Prior Hadamard quantizers multiply by $\frac{1}{\sqrt{n}}$ in IEEE float, losing low bits at every butterfly stage. Once floats are lifted to exact intermediate integers $z \in \mathbb{Z}$ (`i32` / `i64` octave windows, summed across arbitrarily wide exponent spans via $H_{2^k}(a + b) = H_{2^k} a + H_{2^k} b$, `fwht_add`), choosing block width $2^k = 64 = 2^6$ ($\sqrt{64} = 8 = 2^3$) turns normalization and inversion into an **exact `6`-bit shift** (`fwht_isometry`, `WalshHadamard64_Isometry`, `WalshHadamard64_Involution`):

$$
\langle H_{64} x,\; H_{64} z \rangle \;=\; 64\,\langle x, z \rangle, \qquad \bigl(H_{64}(H_{64} z)\bigr) \gg 6 \;=\; z
$$

Weights rotate offline (`0` float ops, `0` rounding drift, `0` extra weight bytes; `h64_int32_pipeline_nonOverflow_18oct` certifies single-register `i32` execution on `BF16`/`FP8`/`NVFP4`, with `i64` windows on `FP16`/`FP32`), suppressing channel spikes by `3.1x–4.8x` with `100%` bit-exact invertibility. *(Natural `0-Op` zero and `1-Op` `2:4` sparse tiles are screened **before** $H_{64}$, since $H_{64}$ densifies single-lane spikes: `h64_canonical_sparse_densification`.)*

### 1.2 Lowering Intermediate Integers Into Target Dtypes (See [`proofs/`](proofs/README.md) for All `490` Theorems)

From those exact intermediate integers, BitLock peels and packs `[16 x 64]` tiles ($H_{64} z = W_{\mathrm{hi}} + R$, `multi_tier_cascade_peeling_exact`) into whichever target representation is **both smaller and faster** than native `.safetensors` (every per-dtype bijection and byte-budget certificate is machine-checked in [`proofs/`](proofs/README.md) for study and reuse):

- **Unpruned `2:4` Sparse-`INT4` (`sw_ix = 0x44444444`) & `Dual-INT4` Slicing:** Constant selector `sw_ix = 0x44444444` maps contiguous lanes `(0, 1)` so unpruned `NVFP4` (`2w = p + q`) and dense `INT4` sub-tiles run directly on `2:4` Sparse Matrix Cores ($\mathrm{SWMMAC}([a,a], [p,q,0,0], \mathtt{0x44444444}) = 2aw$), paired with `0x00ED9C84` natural `2:4` selectors and radix-`16` `Dual-INT4` / `(v + 8) >> 4` residual peeling (`Sparse2of4AndCoalescing.lean`, `ExactFunnelAndDirectLayout.lean`).
- **Offline `.g_idx` Sort & Strict Roofline Gate:** `GPTQ` `.g_idx` columns sort canonically offline (`0` runtime permutation scratches), and any tensor that cannot beat **both** `native_bytes` and native roofline latency stays verbatim `Passthrough`.
- **Cauchy–Schwarz `ExactFunnel` (`lm_head`):** `Plane-A` (`W_hi` + upward-rounded block $L_2$ residual norms $\hat{\rho}_{i,b}$ in VRAM) prunes `> 95%–99.99%` of vocabulary rows on GPU before `Pass-3` evaluates surviving rows from host-mapped `Plane-B` in pure integer arithmetic (`0` float ops, `0` false negatives: `exact_funnel_zero_greedy_divergence`):

$$
\ell_i(x) \;\le\; U_i(x) := \hat{\ell}_i(x) + \sum_b \|\tilde{x}_b\|_2\,\hat{\rho}_{i,b}, \qquad U_i(x) < \max_j \bigl(\hat{\ell}_j(x) - E_j(x)\bigr) \implies \text{row } i \text{ pruned}
$$

| Source Dtype | Compact `[16 x 64]` Tile Representation (`1,024` Weights) | Tile Size vs Native | Byte Savings | Primary GPU Fast Path |
| :---: | :--- | :-: | :-: | :--- |
| **`BF16`** | Pure-integer Two-Plane post-lift (`subfmt 31`: `1,040 B` `Plane-A` `8.125 bpw` + `clz`-octave `Plane-B` + `2`-slot `raw16` escape pool), `8`-octave (`subfmt 21/22`), or `H64` tiles + `16 B` anchor | `1,040 B` `Plane-A` (`1,424–1,552 B` `subfmt 21/22`) vs `2,048 B` | **`-23.5%` to `-30.5%`** | `0 OpTypeFloat` `K = 7` / `N = 8` self-speculative + single-pass fused `Tier A` `[b2 \| b1 ^ 0x80]` `SINT8` `CoopMat` `StickyAccI64` -> single integer `RNE` (`61`-oct `StickyAccI64` on `--strict`) |
| **`FP16`** | `8`-octave (`3`-bit $\Delta e$) or `12`-octave (`14`-bit `code14` + sign bitmap) + `16 B` `e_max` | `1,808–1,984 B` vs `2,048 B` | **`-3.1%` to `-11.7%`** | Inline outlier patch + `2x16`-bit unpack -> `FP16` `CoopMat` / `WMMA` |
| **`FP32`** | `2`/`3`-limb integer slices or `8`-octave `23`-bit mantissa + `3`-bit $\Delta e$ + `16 B` `e_max` | `2,064–3,472 B` vs `4,096 B` | **`-15.2%` to `-49.6%`** | Multi-limb `INT8` dot / `FP32` unpack -> `StickySuperAccI128` |
| **`FP8 E4M3`** | `4`-bit sign+mantissa nibble + `3`-bit $\Delta e$ + `16 B` `e_max` (`15`-bit dyadic int) | `912 B` vs `1,024 B` | **`-10.9%`** | Dedicated `gemv_fp8_fast` / `2`-limb `INT8` `CoopMat` -> `StickyAccI64` |
| **`INT8` / `GPTQ` / `NVFP4`** | `H64` + `sw_ix = 0x44444444` `Dual-INT4`, `2:4` `0x00ED9C84`, `(v+8)>>4` peel & `.g_idx` sort | `384–960 B` vs `512–1,024 B` | **Up to `-48.4%`** | Dedicated single-dtype `OpSDot` / `V_DOT` / `CoopMat` -> `StickyAccI32`/`I64` |

### 1.3 Narrowest Sticky Integer Accumulators & Zero Double-Rounding ([`ACCUMULATOR_WIDTH_REFERENCE.md`](proofs/ACCUMULATOR_WIDTH_REFERENCE.md))

Rounding an exact sum to `FP32` and then to `BF16`/`FP16` causes midpoint double-rounding flips (e.g., $2^{24} + 2^{15} + 1 \to 2^{24} + 2^{16} \to 2^{24} + 2^{17}$ instead of `RNE` $2^{24}$). BitLock accumulates in exact integer/dyadic arithmetic up to **one final IEEE-754 `RNE` cast**, isolating three standalone accumulator widths (`0` cross-width header bloat):

- **`StickyAccI32` (`30`-bit signed window, `< 2^{29}`):** Default for `<= 64`-col inner dots, `WHT-64`, fixed-scale `INT4 x INT8` (`K <= 2,097,151`) & `INT8 x INT8` (`K <= 131,071`), `OLMoE` `top_k <= 8` combine, and `2`-term `BF16`/`FP16` residual adds.
- **`StickyAccI64` (`62`-bit signed window + sticky LSB, native `int64` or `Profile_Core13` `uvec2`):** Cross-tile `K`-merges, `Split-K`, `ExactFunnel` `Pass-1`/`Pass-3`, `.g_idx` `GPTQ` `8`-col bounded-span sums, and `>= 3`-term / `FP32`-operand backbone ops.
- **`StickySuperAccI128` (`126`-bit `2 x u64` + sticky LSB = `102` guard bits above `FP32`):** Strictly isolated to `FP32`/`FP64` weights, sub-`64` companion `GEMM`, and `FP32`-I/O `MoE` (`0` `u128` instructions anywhere else, enforced by `build_and_audit.py`).

> [!IMPORTANT]
> **Current `0 OpTypeFloat` Boundary — Weight/Dot Shaders vs. Activation Backbone (`FP32` Double-Rounding Caveat):**
> All `U-D2P-BF16(4)` (`subfmt 32`) weight, `Passthrough` (`gemv_gemm_bf16_passthrough_int.comp`), `ExactFunnel`, `Conv1d`/`2d`/`3d` `im2col`, and `MoE` Top-`k` combine shaders—plus `add2`/`add3`/`scale_add`/`mean_pool_seq`/`depthwise_conv1d` residual fusions—execute in **`100%` pure integer arithmetic (`0 OpTypeFloat` in SPIR-V)** up to a single final integer `RNE` cast.
>
> However, the non-weight activation backbone shaders in `gpu_vulkan/backbone/` (**`RMSNorm`**, **`LayerNorm`**, **`RoPE`**, **`Softmax`** / tiled online-softmax **Attention**, **`SiLU` / `SwiGLU`**, and **`GELU`**) **still rely on `FP32` reductions and hardware `FP32` transcendentals today**. `FP32` accumulation rounds at every intermediate addition—introducing subgroup-tree order dependence and **`FP32 -> BF16/FP16` double-rounding**—while SPIR-V hardware transcendentals (`rsqrt`, `exp`, `sin`/`cos`, `erf`, `tanh`) allow `1–4` ULP vendor-specific tolerances, which fundamentally undermines cross-vendor bitwise determinism until those backbone stages are also moved to strict integer math (**Roadmap Item #6** below).

---

## 2. Verified Benchmarks (`Vulkan 1.3+`, `PyTorch ROCm` & `AMD RDNA 4 HIP`)

### 2.1 Test Methodology & Definition of `Native`

- **What `Native` Means (`0` Custom Runtime, `0` Custom Kernels):** Throughout all benchmarks below, **`Native`** strictly means running unmodified `.safetensors` checkpoints in **stock HuggingFace `transformers` on PyTorch ROCm** (standard ROCm-built PyTorch using AMD `hipBLASLt`, `torch._scaled_mm`, `torch._int_mm`, and `torch.cuda.CUDAGraph` replay) with **zero BitLock runtime code and zero custom RDNA 4 HIP or Vulkan kernels**. Benchmarking compressed BitLock kernels against BitLock's own C++/Rust/Vulkan passthrough runtime (`Lsi4ModelRunner`) would test our custom kernels and runtime against themselves rather than against stock `transformers` + PyTorch ROCm.
- **Hardware & Evaluation Protocol:** Measured on **AMD Radeon AI PRO R9700 (`gfx1201`, `31.86 GiB` GDDR6)** with a **`128`-token prompt prefill** (`TTFT` in `ms` and `Prefill tok/s`) followed by **free-running autoregressive greedy decoding** (`Decode Eager` and `Decode Graph` `tok/s`), enforcing `0` teacher-forced evaluations, `0` ties, and `bitlock verify` `outcome_lossless_match == true`.
- **Four-Row Runtime Progression (Evaluated in Order Per Checkpoint):**
  1. **Row 1 — `HF + PyTorch ROCm (Native, No Quantization)`:** Stock HuggingFace `transformers` + PyTorch ROCm on unmodified `.safetensors` (**the `Native` baseline** — `0` BitLock runtime, `0` custom kernels).
  2. **Row 2 — `BitLock Engine + ROCm (Unquantized, 0 Python)`:** Unquantized `.safetensors` inside `Lsi4ModelRunner` linked to ROCm (`libamdhip64.so.7` + `libhipblaslt.so.1`), isolating what removing Python/`transformers` dispatch overhead contributes *before* weight quantization.
  3. **Row 3 — `BitLock + PyTorch ROCm (Quantized, PyTorch)`:** Losslessly quantized BitLock `.safetensors` executed inside HuggingFace `transformers` + PyTorch ROCm via `lsi4_hf` (`dequantize=False`).
  4. **Row 4 — `Pure BitLock Engine (Quantized, Vulkan 1.3+, 0 PyTorch / 0 ROCm)`:** Losslessly quantized BitLock `.safetensors` executed end-to-end by BitLock's standalone Rust + cross-vendor Vulkan `1.3+` engine (`RADV GFX1201`, `rocm_libraries_loaded = []`, `0` Python, `0` PyTorch, `0` ROCm).

### 2.2 Headline Decode Summary (`Native` `HF + PyTorch ROCm` -> `Pure BitLock Engine` `Vulkan 1.3+`)

| Checkpoint (`--accuracy-mode compact`) | Dtype | Compression (`Disk`, `Saved %`) | `Native` (`HF + PyTorch ROCm`) -> `BitLock` Eager (`tok/s`) | `Native` (`HF + PyTorch ROCm`) -> `BitLock` Graph (`tok/s`) | Flips / Ties |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen3-8B`** (`36` Layers, `GQA`) | `BF16` | **`1.3076x`** (`16.38 -> 12.53 GB`, `-23.52%`) | `30.47 -> 30.87` (**`1.01x`**, **`1.80x`** vs VK Native) | `31.05 -> 31.10` (**`1.00x`**, **`1.80x`** vs VK Native) | **`0` / `0`** |
| **`OLMoE-1B-7B-0924-Instruct`** (`64` Experts) | `BF16` | **`1.3141x`** (`13.84 -> 10.53 GB`, `-23.90%`) | `69.62 -> 171.00` (**`2.46x`**) | `N/A`<sup>1</sup> `-> 170.20` | **`0` / `0`** |
| **`TinyLlama-1.1B`** | `BF16` | **`1.3245x`** (`2.20 -> 1.66 GB`, `-24.50%`) | `121.96 -> 158.80` (**`1.30x`**, **`1.69x`** vs VK Native) | `134.49 -> 162.62` (**`1.21x`**, **`1.72x`** vs VK Native) | **`0` / `0`** |
| **`Pythia-410M`** | `FP16` | **`1.0846x`** (`911.37 -> 840.30 MB`, `-7.80%`) | `160.37 -> 368.36` (**`2.30x`**) | `258.94 -> 373.55` (**`1.44x`**) | **`0` / `0`** |
| **`TinyLlama-1.1B`** | `FP32` | **`1.1436x`** (`4.40 -> 3.85 GB`, `-12.56%`) | `0.37 -> 82.39` (**`222.68x`**) | `8.86 -> 83.37` (**`9.41x`**) | **`0` / `0`** |
| **`TinyLlama-1.1B`** | `FP8 E4M3` | **`1.0985x`** (`1.23 -> 1.12 GB`, `-8.97%`) | `84.30 -> 135.88` (**`1.61x`**) | `115.35 -> 136.20` (**`1.18x`**) | **`0` / `0`** |
| **`TinyLlama-1.1B`** | `W8A8 INT8` | **`1.0477x`** (`1.23 -> 1.18 GB`, `-4.56%`) | `48.84 -> 125.54` (**`2.57x`**) | `74.20 -> 125.29` (**`1.69x`**) | **`0` / `0`** |
| **`TinyLlama-1.1B`** | `GPTQ INT4` | **`1.0786x`** (`768.15 -> 712.19 MB`, `-7.29%`) | *Unsupported*<sup>4</sup> `->` **`154.67`** | *Unsupported*<sup>4</sup> `->` **`155.30`** | **`0` / `0`** |
| **`TinyLlama-1.1B`** (`--fp4=true`) | `NVFP4` | **`1.0745x`** (`807.40 -> 751.41 MB`, `-6.93%`) | *Unsupported*<sup>4</sup> `->` **`179.36`** | *Unsupported*<sup>4</sup> `->` **`180.43`** | **`0` / `0`** |

### 2.3 End-to-End 4-Row Runtime Comparison (`9` Checkpoints, Exact Display Order)

| Checkpoint (`Dtype`) | Runtime Configuration | Disk Size | Weight VRAM | Ratio (`Saved %`) | TTFT (`128 tok`, ms) | Prefill (`tok/s`) | Decode Eager (`tok/s`) | Decode Graph (`tok/s`) | Flips / Ties |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`Qwen/Qwen3-8B`** (`BF16`, `36` Layers) | `HF + PyTorch ROCm (Native, No Quantization)` | `16.38 GB` | `16.38 GB` | `1.000x` | `45.91` | `2,787.96` | `30.47` | `31.05` | `0` / `0` |
| | `BitLock Engine + ROCm (Unquantized, 0 Python)` | `16.38 GB` | `16.38 GB` | `1.000x` | `50.28` | `2,545.66` | `35.26` | `35.68` | `0` / `0` |
| | `BitLock + PyTorch ROCm (Quantized, PyTorch)`<sup>3</sup> | `12.50 GB` | `12.50 GB` | `1.310x` (`-23.67%`) | `132.10` | `968.94` | `22.73` | `23.05` | `0` / `0` |
| | **`Pure BitLock Engine (Quantized, Vulkan 1.3+)`** | **`12.53 GB`** | **`12.53 GB`** | **`1.308x` (`-23.52%`)** | `—` | `—` | **`30.87`** | **`31.10`** | **`0` / `0`** |
| **`OLMoE-1B-7B`** (`BF16`, `64` Experts) | `HF + PyTorch ROCm (Native, No Quantization)` | `13.84 GB` | `13.84 GB` | `1.000x` | `49.72` | `2,574.67` | `69.62` | `N/A`<sup>1</sup> | `0` / `0` |
| | `BitLock Engine + ROCm (Unquantized, 0 Python)` | `13.84 GB` | `13.84 GB` | `1.000x` | `87.25` | `1,467.07` | `18.03`<sup>2</sup> | `18.86`<sup>2</sup> | `0` / `0` |
| | `BitLock + PyTorch ROCm (Quantized, PyTorch)` | `10.53 GB` | `10.53 GB` | `1.314x` (`-23.90%`) | `38.13` | `3,356.51` | `80.26` | `86.64` | `0` / `0` |
| | **`Pure BitLock Engine (Quantized, Vulkan 1.3+)`** | **`10.53 GB`** | **`10.53 GB`** | **`1.314x` (`-23.90%`)** | `96.88` | `1,321.20` | **`171.00`** | **`170.20`** | **`0` / `0`** |
| **`TinyLlama-1.1B`** (`BF16`) | `HF + PyTorch ROCm (Native, No Quantization)` | `2.20 GB` | `2.20 GB` | `1.000x` | `13.57` | `9,434.54` | `121.96` | `134.49` | `0` / `0` |
| | `BitLock Engine + ROCm (Unquantized, 0 Python)` | `2.20 GB` | `2.20 GB` | `1.000x` | `16.11` | `7,943.35` | `178.41` | `185.12` | `0` / `0` |
| | `BitLock + PyTorch ROCm (Quantized, PyTorch)` | `1.68 GB` | `1.68 GB` | `1.310x` (`-23.67%`) | `23.20` | `5,516.78` | `133.24` | `141.36` | `0` / `0` |
| | **`Pure BitLock Engine (Quantized, Vulkan 1.3+)`** | **`1.66 GB`** | **`1.66 GB`** | **`1.325x` (`-24.50%`)** | `—` | `—` | **`158.80`** | **`162.62`** | **`0` / `0`** |
| **`Pythia-410M`** (`FP16`) | `HF + PyTorch ROCm (Native, No Quantization)` | `911.37 MB` | `810.67 MB` | `1.000x` | `6.44` | `19,886.03` | `160.37` | `258.94` | `0` / `0` |
| | `BitLock Engine + ROCm (Unquantized, 0 Python)` | `911.37 MB` | `810.23 MB` | `1.000x` | `8.90` | `14,381.80` | `315.43` | `336.30` | `0` / `0` |
| | `BitLock + PyTorch ROCm (Quantized, PyTorch)` | `840.30 MB` | `739.45 MB` | `1.085x` (`-7.80%`) | `16.52` | `7,748.32` | `195.57` | `267.63` | `0` / `0` |
| | **`Pure BitLock Engine (Quantized, Vulkan 1.3+)`** | **`840.30 MB`** | **`739.00 MB`** | **`1.085x` (`-7.80%`)** | `23.16` | `5,526.58` | **`368.36`** | **`373.55`** | **`0` / `0`** |
| **`TinyLlama-1.1B`** (`FP32`) | `HF + PyTorch ROCm (Native, No Quantization)` | `4.40 GB` | `4.40 GB` | `1.000x` | `2,737.02` | `46.77` | `0.37` | `8.86` | `0` / `0` |
| | `BitLock Engine + ROCm (Unquantized, 0 Python)` | `4.40 GB` | `4.40 GB` | `1.000x` | `89.06` | `1,437.25` | **`105.57`** | **`107.17`** | `0` / `0` |
| | `BitLock + PyTorch ROCm (Quantized, PyTorch)` | `3.85 GB` | `3.85 GB` | `1.144x` (`-12.56%`) | `1,027.39` | `124.59` | `1.97` | `31.12` | `0` / `0` |
| | **`Pure BitLock Engine (Quantized, Vulkan 1.3+)`** | **`3.85 GB`** | **`3.85 GB`** | **`1.144x` (`-12.56%`)** | `3,866.87` | `33.10` | `82.39` | `83.37` | **`0` / `0`** |
| **`TinyLlama-1.1B`** (`FP8 E4M3`) | `HF + PyTorch ROCm (Native, No Quantization)` | `1.23 GB` | `1.23 GB` | `1.000x` | `11.95` | `10,712.84` | `84.30` | `115.35` | `0` / `0` |
| | `BitLock Engine + ROCm (Unquantized, 0 Python)` | `1.23 GB` | `1.23 GB` | `1.000x` | `697.08` | `183.62` | `109.15` | `110.77` | `0` / `0` |
| | `BitLock + PyTorch ROCm (Quantized, PyTorch)`<sup>3</sup> | `1.12 GB` | `1.12 GB` | `1.099x` (`-8.97%`) | `887.02` | `144.30` | `60.04` | `61.58` | `0` / `0` |
| | **`Pure BitLock Engine (Quantized, Vulkan 1.3+)`** | **`1.12 GB`** | **`1.12 GB`** | **`1.099x` (`-8.97%`)** | `520.29` | `246.02` | **`135.88`** | **`136.20`** | **`0` / `0`** |
| **`TinyLlama-1.1B`** (`W8A8 INT8`) | `HF + PyTorch ROCm (Native, No Quantization)` | `1.23 GB` | `1.23 GB` | `1.000x` | `27.48` | `4,657.89` | `48.84` | `74.20` | `0` / `0` |
| | `BitLock Engine + ROCm (Unquantized, 0 Python)` | `1.23 GB` | `1.23 GB` | `1.000x` | `359.77` | `355.79` | **`173.07`** | **`181.84`** | `0` / `0` |
| | `BitLock + PyTorch ROCm (Quantized, PyTorch)` | `1.18 GB` | `1.18 GB` | `1.048x` (`-4.56%`) | `359.38` | `356.17` | `109.99` | `115.68` | `0` / `0` |
| | **`Pure BitLock Engine (Quantized, Vulkan 1.3+)`** | **`1.18 GB`** | **`1.17 GB`** | **`1.048x` (`-4.56%`)** | `351.08` | `364.59` | `125.54` | `125.29` | **`0` / `0`** |
| **`TinyLlama-1.1B`** (`GPTQ INT4`) | `HF + PyTorch ROCm (Native, No Quantization)` | `768.15 MB` | `768.15 MB` | `1.000x` | — | — | *Unsupported*<sup>4</sup> | *Unsupported*<sup>4</sup> | `—` |
| | `BitLock Engine + ROCm (Unquantized, 0 Python)` | `768.15 MB` | `746.77 MB` | `1.000x` | `463.37` | `276.24` | `124.38` | `127.60` | `0` / `0` |
| | `BitLock + PyTorch ROCm (Quantized, PyTorch)` | `712.19 MB` | `711.78 MB` | `1.079x` (`-7.29%`) | `459.49` | `278.57` | `86.22` | `88.97` | `0` / `0` |
| | **`Pure BitLock Engine (Quantized, Vulkan 1.3+)`** | **`712.19 MB`** | **`690.48 MB`** | **`1.079x` (`-7.29%`)** | `617.51` | `207.28` | **`154.67`** | **`155.30`** | **`0` / `0`** |
| **`TinyLlama-1.1B`** (`NVFP4`, `--fp4=true`) | `HF + PyTorch ROCm (Native, No Quantization)` | `807.40 MB` | `807.40 MB` | `1.000x` | — | — | *Unsupported*<sup>4</sup> | *Unsupported*<sup>4</sup> | `—` |
| | `BitLock Engine + ROCm (Unquantized, 0 Python)` | `807.40 MB` | `746.77 MB` | `1.000x` | `819.96` | `156.11` | `95.36` | `97.24` | `0` / `0` |
| | `BitLock + PyTorch ROCm (Quantized, PyTorch)` | `751.41 MB` | `751.05 MB` | `1.075x` (`-6.93%`) | `821.46` | `155.82` | `64.50` | `66.54` | `0` / `0` |
| | **`Pure BitLock Engine (Quantized, Vulkan 1.3+)`** | **`751.41 MB`** | **`690.48 MB`** | **`1.075x` (`-6.93%`)** | `523.61` | `244.46` | **`179.36`** | **`180.43`** | **`0` / `0`** |

*(<sup>1</sup> Stock HuggingFace `OlmoeExperts` performs an unpinned host tensor copy that prevents `torch.cuda.CUDAGraph` capture on Row 1. <sup>2</sup> Row 2 unquantized `OLMoE` loops `hipBLASLt` per routed expert, whereas Row 4 executes grouped batched Vulkan `MoE` at `171.00 tok/s`. <sup>3</sup> Row 3 uses the frozen RDNA 4 HIP kernel set ([`KNOWN_ISSUES.md`](KNOWN_ISSUES.md), including `1`-wave `WMMA + StaggerU` `RNE` staging across `K = 4,096 / 12,288` on `Qwen3-8B`); Row 4 Pure Vulkan runs `Qwen3-8B` (`30.87 / 31.10 tok/s` at `K = 7`, `1.80x` vs Pure Vulkan Native `17.18 / 17.26 tok/s` and faster than `30.47 / 31.05 tok/s` stock `HF + PyTorch ROCm`), `TinyLlama-1.1B` `BF16` (`158.80 / 162.62 tok/s` `--compact`, `1.69x / 1.72x` vs Pure Vulkan Native `93.72 / 94.52 tok/s`; `96.33 / 97.50 tok/s` > `93.32 / 94.57 tok/s` on `--strict`), and `FP8 E4M3` (`135.88 / 136.20 tok/s`) with `0` issues. <sup>4</sup> Stock PyTorch ROCm on `gfx1201` has no native `.g_idx` `GPTQ` or `NVFP4` (`E2M1`+`UE4M3`) GEMM kernels.)*

### 2.4 Equivalence, Multimodal/`MoE`, Cross-Vendor Portability & RDNA 4 HIP Status

- **`23/23` Standard Equivalence Cases (`Vulkan`):** `100%` PASS across all `7` primary dtypes, `12` `--disable-*` lockouts, `3` `--accuracy-mode strict` runs, and bounded-RAM (`--max-memory 512M`) streaming (`0` divergences, `0` ties).
- **`27/27` Multimodal (`Conv1d`/`2d`/`3d`) & `2D`/`3D` `MoE` + `vLLM` DMA-BUF:** `27/27` PASS across vision, audio, and fused/separate `MoE` (`0 / 2,592` divergences, **`1.05x–1.44x`** speedups up to **`1,984.42 tok/s`**), plus zero-copy PyTorch `<->` Vulkan `VK_EXT_external_memory_dma_buf` PASS.
- **`12/12` Cross-Vendor Portability Matrix:** `Tier {A, B, C} x Storage {Full, Core13} x Subgroup {32, 64}` produces `100%` bit-identical token sequences across every hardware profile.
- **AMD RDNA 4 HIP (`--backend hip`, Locked Kernel Set):** `119/119` Wave32 `.hsaco` kernels pass static ISA audits (`<= 96` VGPRs, `<= 32 KiB` `.text`, `0` register spills, `0` True16 `.l`/`.h`); `gpu_amd/rdna4/` remains frozen per [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) while Vulkan `1.3+` serves as the primary universal backend.

---

## 3. Supported Platforms & Backends

One quantized `.safetensors` directory runs unmodified across every target (`0` format forks):

| Platform / GPU Target | Backend | Execution Tier & Storage Profile | Status |
| :--- | :---: | :--- | :---: |
| **Linux — AMD RDNA 4 (`gfx1201` / `gfx1200`)** | `vulkan` & `hip` | Vulkan Tier A (`CoopMat`) / Tier B (`OpSDot`) + `Profile_Full`; or HIP Wave32 | **Hardware Certified** |
| **Linux / Windows — NVIDIA (Turing -> Blackwell)** | `vulkan` | Decode Tier B (`OpSDot`), Prefill Tier A (`CoopMat`) + `Profile_Full` | **Supported (`Vulkan 1.3+`)** |
| **Linux / Windows — AMD RDNA 2 / RDNA 3 & Intel Arc (Xe / Xe2)** | `vulkan` | Decode Tier B (`OpSDot`), Prefill Tier A (`CoopMat`) + `Profile_Full` | **Supported (`Vulkan 1.3+`)** |
| **macOS — Apple Silicon (`M1`–`M4` via `MoltenVK` `1.3+`)** | `vulkan` | Tier C / Tier B + `Profile_Core13` (`<= 128 B` PC, `<= 16 KiB` shmem, unified RAM) | **Supported (`Profile_Core13`)** |
| **Mobile / ARM — Qualcomm Adreno & Arm Mali / Immortalis** | `vulkan` | Tier B / Tier A, `Profile_Full` or `Profile_Core13` (`subgroupSize` `16`–`128`) | **Supported (`Vulkan 1.3+`)** |
| **CPU-Only Hosts & Headless CI — Mesa `lavapipe`** | `vulkan` | Tier C + `Profile_Core13` (`LSI4_VULKAN_DEVICE=llvmpipe`) | **Supported (Software ICD)** |

> [!NOTE]
> **Dedicated `CPU` (`Zen 4 AVX-512 VNNI`) & `AMD Instinct CDNA 3/4` (`gfx942` / `gfx950`) Ports:**
> Offline quantization (`quantize-model`), bit-exact `verify`, `inspect`, and `dequantize` run natively on any `x86_64` / `aarch64` CPU today. Until the dedicated `AVX-512 VNNI` and Wave64 `CDNA 3/4` v0.3 runtime ports land, use **`--backend vulkan`** (via `RADV`/`AMDVLK` on Instinct GPUs or Mesa `lavapipe` on CPU-only hosts).

---

## 4. Quick Start & KV Cache Sizing

### 4.1 Quantize & Verify Offline on CPU

```bash
# 1. Quantize any HuggingFace .safetensors model directory (data-free, bounded RAM):
./engine/target/release/bitlock quantize-model \
  --input ./models/OLMoE-1B-7B-0924-Instruct \
  --output ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
  --max-memory 32G \
  --accuracy-mode compact

# 2. Verify 100% bit-exact lossless reconstruction against the original checkpoint:
./engine/target/release/bitlock verify \
  --input ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
  --original ./models/OLMoE-1B-7B-0924-Instruct \
  --with-inspect \
  --max-memory 16G
```

*(Or run `./engine/target/release/bitlock --config bitlock.yaml`.)*

### 4.2 Run GPU Self-Tests, Benchmarks & Python Inference

```bash
# Built-in GPU bit-exactness & ExactFunnel self-test (zero ROCm/CUDA/Python required):
LSI4_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" ./engine/target/release/bitlock gpu-verify --backend vulkan

# End-to-end Eager + Reusable Command-Buffer Graph decode benchmark:
LSI4_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" ./engine/target/release/bitlock model-bench \
  --model ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
  --backend vulkan --graph --gen-tokens 64 --max-seq-len 2048

# Prompt generation via Python CLI:
python3 scripts/run_checkpoint.py \
  --model ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
  --backend vulkan \
  --prompt "Explain why dyadic integer accumulation prevents double rounding." \
  --max-new-tokens 128
```

Load directly in HuggingFace `Transformers` (`dequantize=False`, compressed planes stay on GPU):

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

### 4.3 Sizing the KV Cache (`--max-seq-len`)

`Lsi4ModelRunner` pre-allocates a static-address `KV` cache in native activation precision (`BF16`/`FP16` = `2 B`, `FP32` = `4 B`; quantized `FP8`/`INT8`/`INT4` KV caches are on the roadmap) for `0`-allocation graph replay:

$$
\text{KV Cache Bytes} = 2 \times L \times H_{\text{kv}} \times D_{\text{head}} \times S_{\max} \times B_{\text{act}}
$$

| Model | $L \times H_{\text{kv}} \times D_{\text{head}}$ | Dtype | Per `1K` Tokens | `--max-seq-len 4096` | `--max-seq-len 32768` |
| :--- | :---: | :---: | :-: | :-: | :-: |
| **TinyLlama-1.1B (`GQA`)** | `22 x 4 x 64` | `BF16` | `22 MiB` | `88 MiB` | `704 MiB` |
| **OLMoE-1B-7B (`64` Experts)** | `16 x 16 x 64` | `BF16` | `64 MiB` | `256 MiB` | `2.00 GiB` |
| **Pythia-410M (`MHA`)** | `24 x 16 x 64` | `FP16` | `96 MiB` | `384 MiB` | `3.00 GiB` |
| **Llama-3-8B (`GQA`)** | `32 x 8 x 128` | `BF16` | `128 MiB` | `512 MiB` | `4.00 GiB` |
| **Qwen3-8B (`GQA`)** | `36 x 8 x 128` | `BF16` | `144 MiB` | `576 MiB` | `4.50 GiB` |

*(Note: `ExactFunnel` `Plane-B` vocabulary tails stay in host-mapped RAM and do not consume discrete GPU VRAM.)*

---

## 5. Serving Through `vLLM`, `Transformers Serve`, `OpenCode` & `Lemonade`

Generate ready-to-run launcher scripts and JSON configs in one command:

```bash
./engine/target/release/bitlock emit-configs \
  --config bitlock.yaml \
  --model ./models/OLMoE-1B-7B-0924-Instruct-bitlock \
  --model-id olmoe-1b-7b-bitlock \
  --backend vulkan --host 127.0.0.1 --port 8096 --out-dir runtime_configs
```

- **`vLLM` (`integrations/lsi4_vllm`):** Serves `--quantization lsi4` with zero-copy Linux `DMA-BUF` PyTorch `<->` Vulkan tensor sharing (`0` PCIe bounce copies), turning BitLock's weight savings directly into larger paged KV capacity:
  ```bash
  PYTHONPATH="$PWD/integrations:${PYTHONPATH:-}" LSI4_BACKEND=vulkan LSI4_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" \
    vllm serve ./models/OLMoE-1B-7B-0924-Instruct-bitlock --quantization lsi4 --dtype bfloat16 --max-model-len 4096
  ```
- **`Transformers Serve` / `OpenCode` / `Lemonade`:** Run `bash runtime_configs/run_transformers_lsi4_serve.sh` and point `OpenCode` (`runtime_configs/opencode.json`) or `Lemonade` (`runtime_configs/register_lemonade_lsi4.sh`) at the local OpenAI-compatible endpoint. A zero-Python native Rust `bitlock serve` HTTP server is scheduled in Roadmap Item #1.

---

## 6. CLI, Flags, Environment Variables & Library Discovery

### 6.1 CLI Subcommands (`BITLOCK_*` env < `--config bitlock.yaml` < CLI flags)

| Subcommand | Purpose |
| :--- | :--- |
| `quantize-model` | Quantize a `.safetensors` directory or file (`--input <in> --output <out> [--accuracy-mode compact\|strict] [--max-memory 32G] [--roofline-passthrough]`). |
| `verify` | Bit-for-bit lossless check against unmodified original `.safetensors` (`--input <quant> --original <orig> [--with-inspect]`). |
| `inspect` | Emit JSON breakdown of per-tensor descriptors, tile formats, `Plane-A`/`Plane-B` sizes, and compression ratios. |
| `dequantize` | Reconstruct bit-exact native `.safetensors` shards from a quantized directory or `.lsi4` stream. |
| `gpu-verify` | Run built-in hardware dequant, `ExactFunnel` (`BF16`/`FP32`/`FP64`), `NVFP4`, and Cold-L3 parity self-tests (`--backend vulkan\|hip\|both`). |
| `model-bench` | Pure-Rust `Lsi4ModelRunner` greedy generation & decode throughput benchmark (`--model <dir> --backend vulkan [--graph]`). |
| `emit-configs` | Generate `vLLM`, `Transformers Serve`, `OpenCode`, and `Lemonade` configs (`--model <dir> --out-dir runtime_configs`). |
| `quantize` / `slice-safetensors` / `cpu-bench` | Single-shard `.lsi4` stream quantizer, `.safetensors` tensor-slicing helper, and synthetic host codec benchmark. |

- **Accuracy Modes:** `compact` (default: multi-slice integer tiles, `-0.0 -> +0.0` dot-invariant canonicalization, Two-Plane `ExactFunnel` on `lm_head`) vs `strict` (`--accuracy-mode strict` / `--bitwise-strict`: preserves `-0.0`, subnormals, `±Inf`, and distinct `NaN` bit payloads everywhere).
- **`FP4` Output Policy:** `FP4` (`E2M1`) output planes default to disabled on targets without native `FP4` Matrix/Tensor Cores; existing `NVFP4` checkpoints always run losslessly, and `--fp4=true` explicitly enables `FP4` output planes (`--disable-{fp4,int4,sparse-int4,dense-int4,fp8,int8,bf16,fp16,fp32,f64}` lock out individual tiers).

### 6.2 Key Environment Variables & Relocation Overrides

Because `gpu_vulkan/bin/*.spv` (`236` shaders + `manifest.json`) and GPU driver libraries load dynamically at runtime, set explicit paths whenever moving binaries outside the repository root:

| Variable | Default | When to Set Explicitly |
| :--- | :---: | :--- |
| `LSI4_VULKAN_BIN_DIR` | `<repo>/gpu_vulkan/bin` | **Required** when running `bitlock` / `liblsi4.so` outside the repo tree so `.spv` shaders are found. |
| `LSI4_VULKAN_DEVICE` | *(first discrete GPU)* | Select GPU index (`0`, `1`) or name substring (`R9700`, `llvmpipe`) on multi-GPU or `lavapipe` hosts. |
| `LSI4_VULKAN_LIB` | *(system `libvulkan`)* | Custom `libvulkan.so.1` / `vulkan-1.dll` / `libMoltenVK.dylib` path (NixOS, custom SDKs). |
| `BITLOCK_BACKEND` (`LSI4_BACKEND`) | `auto` | Force `vulkan` or `hip`. |
| `BITLOCK_MAX_MEMORY` / `BITLOCK_VRAM_MAX` | `auto` | Cap host RAM (`512M`–`60G`) or GPU VRAM residency (`~85%` free VRAM when `auto`). |
| `BITLOCK_LIB_PATH` (`LSI4_LIB_PATH`) | `<repo>/engine/target/release` | Point Python `integrations/` at `liblsi4.so` / `.dylib` / `.dll` when using a custom `--target-dir`. |
| `BITLOCK_HIP_LIB` & `BITLOCK_HIPBLASLT_LIB` | *(auto-probed)* | Point `--backend hip` at `libamdhip64.so.7` and `libhipblaslt.so.1` when `/opt/rocm` is absent. |
| `LSI4_VULKAN_FORCE_{TIER,STORAGE}` / `SUBGROUP_SIZE` | `auto` | Diagnostic overrides (`{a,b,c}`, `{full,core13}`, `{8,16,32,64,128}`) for cross-vendor parity testing. |
| `LSI4_VULKAN_LOCAL_SIZE_X` | `auto` (`64`/`128`/`256`) | Override hardware-detected `VkSpecializationInfo` (`SpecId = 5`) 1D workgroup size (`{64, 128, 256}`). |

---

## 7. Building From Source (`--offline`) & Proof Replay

All components build offline with zero network access:

```bash
# 1. Compile & audit all 236 Vulkan 1.3 / SPIR-V 1.6 shaders (114 0-OpTypeFloat pure-integer shaders) + 25 self-tests + math-hazard sweep
#    Requires: glslc, spirv-val, spirv-dis
PYTHONDONTWRITEBYTECODE=1 python3 -B gpu_vulkan/build_and_audit.py --require-shaders
PYTHONDONTWRITEBYTECODE=1 python3 -B gpu_vulkan/build_and_audit.py --self-test

# 2. Build Rust CLI (`bitlock` / `lsi4`) & C-ABI library (`liblsi4.so`) + run unit/Cold-L3 tests
CARGO_BUILD_JOBS=8 cargo build --manifest-path engine/Cargo.toml --release --offline
LSI4_VULKAN_BIN_DIR="$PWD/gpu_vulkan/bin" CARGO_BUILD_JOBS=8 \
  cargo test --manifest-path engine/Cargo.toml --release --lib --offline -- --test-threads=1 --skip backends::cpu

# 3. (Optional — AMD RDNA 4 HIP) Audit all 119 RDNA 4 Wave32 .hsaco kernels
PYTHONDONTWRITEBYTECODE=1 python3 -B gpu_amd/build_and_audit.py --rdna4-only

# 4. (Optional — Lean 4.35.0) Cold-build & kernel-check all 490 theorems (`Init`-only, 0 sorryAx)
(cd proofs && LEAN_NUM_THREADS=4 LAKE_JOBS=4 lake build --no-ansi && \
  LEAN_NUM_THREADS=4 lake env leanchecker --fresh LosslessSparseInt4)
```

---

## 8. Lean `4.35.0` Proof Index, Roadmap & License

### 8.1 Machine-Checked Lean `4.35.0` Proof Suite (`490` Theorems: `130` Primary + `360` Supporting)

Every bijection, sparse selector, Hadamard bound, accumulator width cutoff, and command-buffer counter invariant in [`proofs/LosslessSparseInt4/`](proofs/README.md) compiles against Lean `4.35.0` `Init` alone (`0` Mathlib, `0` `sorryAx`, `{propext, Classical.choice, Quot.sound}` only):

| Proof Module | Core Verified Results |
| :--- | :--- |
| **`DyadicOctaveBijection.lean`** | `clz32`/`clz64` octave recovery across `FP8` (`E4M3`/`E5M2`), `BF16`, `FP16`, `FP32`, `FP64`; full-domain bit-pattern round-trips; `NVFP4` (`E2M1`) `Dual-INT4` bijection. |
| **`Sparse2of4AndCoalescing.lean`** | `0x00ED9C84` `6`-pair `2:4` selector bijection, `3`-mode quad decomposition (`0` `-8` overflow), and `SWMMAC == SMFMAC == denseQuadDot`. |
| **`EntropyAndAmortization.lean`** | Constructive finite pigeonhole theorem, zero-entropy-coder dyadic bit-budget bounds, and sparse `TOPS` amortization laws. |
| **`ExactFunnelAndDirectLayout.lean`** | Disjoint centered `Pass-1` split, Cauchy-Schwarz `RowEnvelope` bound, `exact_funnel_zero_greedy_divergence`, and `stored_bytes <= native_bytes` cap. |
| **`Hadamard64AndResidualPeeling.lean`** | `WHT-64` isometry/involution & `i32` non-overflow, pre-`WHT` sparse priority, `(v+8)>>4` signed-coarse + `2:4` `INT4` peeling bijection, and bounded-RAM chunk laws. |
| **`ZeroDivergenceExpDeltaAndFunnel.lean`** | `3b`/`4b` exponent-delta bijections, Two-Plane bitwise-OR exactness, upward-rounded `0`-false-negative `RowEnvelope`, and Voronoi half-ULP `RNE` tie safety. |
| **`DirectMatrixCoreAndSuperacc.lean`** | Mixed-radix & `15`-octave `BF16` bijections, `StickyAccI64` single-step `RNE` (refuting `FP32 -> BF16` double rounding), `StickySuperAccI128`, and `AVX-512 VNNI` bias hoisting. |
| **`Rdna4RuntimeAndSubformats.lean`** *(+ `8B`–`8D`)* | `2x16`-bit SWAR `BF16`/`FP16` unpack (`0` borrow bleed), `8`/`12`-octave & multi-dtype `ExactFunnel` (`FP64`), `StickyAccI32` `OLMoE` combine, and branchless `u32` `Conv1d`/`2d`/`3d` `im2col`. |
| **`VulkanPortableRuntime.lean`** | Subgroup `{8..128}` invariance, dynamic `VulkanSpecConstants` `(S, W)` workgroup/`K`-split sizing (`Primary Theorem 14`), `CoopMat` tiling, `Profile_Core13` `uvec2` `StickyAccI64`, `OpSDot == V_DOT`, self-resetting graph counters, `FP16` `2`-window CSR, `.g_idx` `GPTQ` `i64` collapse, `0x44444444` `NVFP4` SWAR skip, and GDDR6 vs `L3` `H_64` roofline law. |
| **`IntegerMantissaReductionAndZeroTies.lean`** | Integer mantissa reduction, Voronoi zero-tie certificates, separated-mantissa & tapered `BF16` bijections (`subfmt 26`–`30`), `0 OpTypeFloat` Two-Plane `subfmt 31` (`Primary Theorem 15`: post-lift centered `qA` cascade + `clz`-octave-trimmed `rB` + single-pass fused `N <= 16` `[b2 \| b1 ^ 0x80]` `SINT8 CoopMat` verify + `StickyAccI32` fused `add2 + rmsnorm`), and sub-`12.0 GB` `BitPackRB` / `SubEv8` / `u16`-`pair30` bijection (`Primary Theorem 16`). |

### 8.2 Roadmap

1. **Native Rust OpenAI-Compatible HTTP Server (`bitlock serve`):** Zero-Python `/v1/chat/completions` & `/v1/completions` server with streaming SSE and continuous batching built directly into `bitlock`.
2. **Quantized Key-Value (`KV`) Cache Dtypes:** Optional `FP8`, `INT8`, and `INT4` static/paged `KV` cache modes alongside native `BF16`/`FP16`/`FP32` `KV` caches.
3. **Dedicated Architecture Ports:** Port the v0.3 `8`/`12`-octave subformats and Two-Plane `ExactFunnel` stack to dedicated **AMD Instinct `CDNA 3/4` (`gfx942` / `gfx950`)** Wave64 `MFMA`/`SMFMAC` kernels and **Host `CPU` (`AMD Zen 4 AVX-512 VNNI`)** + hybrid GPU/Host-RAM `MoE` expert offload.
4. **AMD RDNA 4 HIP Kernel Alignment (`gpu_amd/rdna4/`):** Align the `4` frozen RDNA 4 rounding/CSR items in [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) (`FP16` inline pre-dot CSR, explicit `__builtin_fmaf` removal, uniform subnormal row scaling, and `FP8` monotonic CSR cursors) with the verified Vulkan `1.3+` shaders.
5. **Lean-Certified (`Primary Theorem 16`) Sub-`12.0 GB` `subfmt 31` Byte-Trim & `50+ tok/s` Uniform Two-Plane Decode (`Qwen/Qwen3-8B` `12.53 -> ~11.95 GB`):** Implement the `4` machine-checked lossless refinements in `IntegerMantissaReductionAndZeroTies.lean` (`BitPackRB` unpadded per-lane bit-prefix saving `-197 MB`, `SubEv8` odd-`u` `de = 8` even-mantissa `9`-octave packing, `0`-byte `step1` row-shift folding into `Section B1/B3`, and disjoint `u16` primary / paired-`30`-bit `Section B4` escape pool), alongside `100%` uniform `subfmt 31` tensor coverage (`0` non-draftable `subfmt 21/22` body fallback) and fixed-stride `Plane-B` `CoopMat` verify to push `8B` Pure Vulkan decode past `50+ tok/s`.
6. **Strict Pure-Integer (`0 OpTypeFloat`) Activation & Transcendental Backbone (`RMSNorm`, `LayerNorm`, `RoPE`, `Softmax` / Online Attention, `SiLU` / `SwiGLU`, `GELU`):** Eliminate all remaining `FP32` accumulators, `FP32 -> BF16/FP16` double-rounding, and vendor-dependent SPIR-V hardware transcendentals across `gpu_vulkan/backbone/` by replacing every backbone stage with Lean-certified `0 OpTypeFloat` integer arithmetic: exact `StickyAccI64` sum / sum-of-squares reductions + integer `rsqrt` -> single final `RNE` for **`RMSNorm`** and **`LayerNorm`**; deterministic integer fixed-point / minimax polynomial **`sin`/`cos`**, **`exp`**, **`erf`/`tanh`**, and reciprocal scaling feeding single-step integer `RNE` for **`RoPE`**, **`SiLU` / `SwiGLU`**, **`GELU`**, and **`MoE` router `Softmax`**; and `100%` integer tiled online-softmax **Attention** (`StickyAccI64` `Q·K^T` scores, integer `exp` normalizer rescaling, and `StickyAccI64` `Attn·V` accumulation -> single final `RNE`) for end-to-end cross-vendor bitwise determinism.

### 8.3 License

Licensed under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Copyright (c) 2026 BitLock Maintainers & Contributors.

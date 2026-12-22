# BitLock Architecture & Formal Proofs

This document explains how BitLock converts floating-point weights into bit-exact integer tiles, executes them directly on GPU integer and matrix-core hardware, bounds accumulation error without `4K+`-bit superaccumulators, and certifies the math in Lean `4.35.0`.

For the high-level overview and trade-offs, see [`README.md`](../README.md).

---

## 1. End-to-End Quantization & Execution Pipeline

BitLock rests on a simple identity: **every finite binary floating-point number is already an exact integer scaled by a power of two**, $(-1)^s m_{\text{int}} \cdot 2^e$. Lifting weights offline into exact integers ($\mathbb{Z}$) enables lossless transformations and hardware-aligned tile packing with zero entropy coding:

```mermaid
flowchart TD
    A["1. Exact Float-to-Int Dyadic Lift (clz / Octave Windows)"]
    B["2. Lossless Integer Hadamard Rotation (H64 over Z)"]
    C["3. Tile Peeling (BF16 two-plane, 2:4 Sparse-INT4, INT8, Compact Float)"]
    D["4. ExactFunnel + Sticky Integer Accumulator -> Single Final RNE"]
    A --> B --> C --> D
```

### 1.1 Exact Float-to-Dyadic-Integer Lifting

Any normal float $w = (-1)^s (2^P + m) \cdot 2^{e - B - P}$ across `FP8`, `BF16`, `FP16`, `FP32`, and `FP64` factors relative to a shared block top exponent $e_{\max}$ into an exact signed integer $Q \in \mathbb{Z}$ (`DyadicOctaveBijection.lean`). Within a `4`-octave window, a single leading-zero count (`clz32` / `clz64`) recovers $(s, e, m)$ with **zero per-weight exponent bits**:

$$
Q = (-1)^s (2^P + m)\,2^{3 - (e_{\max} - e)}, \quad k = \mathrm{msb}(|Q|) - P, \quad e = e_{\max} - (3 - k), \quad m = (|Q| \gg k) - 2^P
$$

### 1.2 Lossless Walsh–Hadamard Rotation Over $\mathbb{Z}$

Conventional Hadamard quantizers (`QuIP#`, `QuaRot`, `SpinQuant`) multiply by $1/\sqrt{n}$ in floating point, introducing rounding drift at every butterfly stage. Lifting weights into exact integers $z \in \mathbb{Z}$ and choosing block width $64 = 2^6$ ($\sqrt{64} = 8 = 2^3$) turns normalization and inversion into an exact `6`-bit right shift (`Hadamard64AndResidualPeeling.lean`):

$$
\langle H_{64} x,\; H_{64} z \rangle = 64\,\langle x, z \rangle, \qquad \bigl(H_{64}(H_{64} z)\bigr) \gg 6 = z
$$

Weights rotate offline with zero float ops and zero rounding drift, suppressing channel outliers by `3.1x–4.8x`. Natural zero and `2:4` sparse tiles are screened *before* $H_{64}$ because $H_{64}$ densifies single-lane spikes (`h64_canonical_sparse_densification`).

### 1.3 Deterministic RAM-Bounded Offline Multithreading

Offline `quantize-model`, `quantize`, `verify`, and `dequantize` resolve live host memory natively across Linux/Android (`/proc/meminfo` + `cgroup v2`), macOS (Mach `host_statistics64` / `sysctlbyname`), and Windows (`GlobalMemoryStatusEx`) in `engine/src/common/size_parser.rs`. Using exact integer arithmetic in `engine/src/packaging/memory_budget.rs`, the worker count is capped at both `<= 80%` of logical CPUs (`max(floor(4 * cpus / 5), 1)`) and the conservative RAM-safe ceiling (`max(floor(min(live_avail_ram, max_memory) / 256 MiB), 1)`). All parallel tile-row and tensor-batch encoding/decoding runs inside a scoped `rayon::ThreadPool` (`0` global pool mutation, `0` OS `fork`) and commits outputs in strict original tensor/tile order so `N`-thread checkpoints match `1`-thread checkpoints bit-for-bit (`SHA-256` identical).

---

## 2. Per-Dtype `[16 x 64]` Tile Formats (`1,024` Weights / Tile)

Every tensor is evaluated against a strict roofline gate during offline quantization: if no compressed tile format is both **smaller in bytes** and **faster on GPU** than native storage, the tensor remains verbatim `Passthrough`.

### `BF16` — Pure-Integer `BF16 two-plane` (`subfmt 32`)
- **Layout:** `1,424 B` operational dense tile vs `2,048 B` native (`~23%–30%` checkpoint reduction), splitting `BF16` weights into an `INT8` primary plane (`Plane-A`, `^ 0x80` centered for `SINT8` matrix cores), a compact `4`-octave residual plane (`Plane-B`), exact-zero `(0x70, 0)` outlier sentinels, and `64K`-chunked `Row-CSR` outliers.
- **Execution (`0 OpTypeFloat`):**
  - **Decode (`N <= 6`):** Fused pure-integer `gemv_bf16_two_plane_fused.comp` / `gemv_bf16_two_plane_sdot.comp` using `OpSDot` / `V_DOT` directly on integer limbs.
  - **Prefill (`N > 6`):** SINT8 Cooperative Matrix (`gemm_bf16_two_plane_sint8_coop.comp`) with `<= 16 KiB` LDS and `< 24 KB` RADV ISA.
  - **MoE:** Grouped-route slab `CoopMat` (`gemm_bf16_two_plane_sint8_coop_moe.comp`) + fused decode (`gemv_bf16_two_plane_fused_moe.comp`) + `0 OpTypeFloat` Top-`k` combine (`moe_topk_route_combine.comp`).
  - **Outlier Merge:** Exact `StickyAccI64` `Row-CSR` epilogue (`epilogue_bf16_two_plane_csr_rne.comp`) + indirect `0`-D2H multi-batch cold path (`bf16_two_plane_cold_uvec2.comp`).

### Other Supported Input Dtypes
- **`FP16` (`-3%` to `-12%`):** `8`-octave (`3`-bit $\Delta e$) or `12`-octave (`14`-bit `code14` + sign bitmap) tiles (`1,808–1,984 B` vs `2,048 B`) with inline pre-dot CSR outlier patching into `FP16` `CoopMat`/`WMMA`.
- **`FP32` (`-15%` to `-50%`):** `2`/`3`-limb integer slices or `8`-octave tiles (`2,064–3,472 B` vs `4,096 B`) accumulating into `StickySuperAccI128`.
- **`FP8 E4M3` (`~-11%`):** `4`-bit sign+mantissa nibble + `3`-bit $\Delta e$ (`912 B` vs `1,024 B`) feeding `gemv_fp8_fast` / `2`-limb `INT8` `CoopMat` -> `StickyAccI64`.
- **`INT8` / `GPTQ INT4` / `NVFP4` (up to `-48%`):** `H_64` + unpruned `2:4` `sw_ix = 0x44444444` `Dual-INT4`, natural `2:4` `0x00ED9C84`, `(v+8)>>4` residual peeling, and offline `.g_idx` column sorting.
- **`lm_head` (`ExactFunnel`):** Two-plane Cauchy–Schwarz pruning where `Plane-A` (`INT8` top slice + upward-rounded block $L_2$ `RowEnvelope` bounds in VRAM) prunes `> 95%–99.99%` of vocabulary rows on GPU before `Pass-3` scores survivors in exact `StickyAccI64` integer math (`0` false negatives):

$$
\ell_i(x) \le U_i(x) := \hat{\ell}_i(x) + \sum_b \|\tilde{x}_b\|_2\,\hat{\rho}_{i,b}, \qquad U_i(x) < \max_j \bigl(\hat{\ell}_j(x) - E_j(x)\bigr) \implies \text{pruned}
$$

---

## 3. Sticky-LSB Narrow Integer Accumulators vs. `4,288`-Bit Kulisch

Summing exact IEEE-754 products across the full `FP32` exponent span (`[-149, +127]`) classically requires a **`4,288`-bit (`536 B`) Kulisch fixed-point superaccumulator** per output lane, which destroys GPU register occupancy.

BitLock replaces `4K+`-bit arrays with a sliding-exponent **Sticky-LSB** signed integer window `(acc_signed, exp2)` ([`proofs/ACCUMULATOR_WIDTH_REFERENCE.md`](../proofs/ACCUMULATOR_WIDTH_REFERENCE.md)). Whenever a lower-exponent partial sum shifts right to align with the running exponent, every shifted-out nonzero bit is collapsed via bitwise `OR` into bit `0`. Because IEEE-754 Round-to-Nearest-Even (`RNE`) depends only on the target mantissa, round bit, and sticky bit, Sticky-LSB windows produce single-step exact `RNE` in **`33x–134x` fewer bits**:

| Accumulator | Width | vs. Kulisch | Scope |
| :--- | :---: | :---: | :--- |
| **`StickyAccI32`** | `32` bits | `134x` smaller | `<= 64`-col inner dots, `WHT-64`, `W8A8`, `OLMoE` combine, `add2` |
| **`StickyAccI64`** | `64` bits | `67x` smaller | Cross-tile `K`-merges, `Split-K`, `ExactFunnel`, `BF16 two-plane` CSR |
| **`StickySuperAccI128`** | `128` bits | `33.5x` smaller | Strictly isolated to `FP32`/`FP64` weights, companion `GEMM`, `FP32`-I/O `MoE` |

Each width lives in its own standalone header (`sticky_int32`, `sticky_int64`, `sticky_int128`), enforced mechanically by [`gpu_vulkan/build_and_audit.py`](../gpu_vulkan/build_and_audit.py) so `u128` instructions never leak into non-`FP32` shaders.

---

## 4. Current `0 OpTypeFloat` Boundary

- **Pure Integer Today (`326` active SPIR-V `1.6` shaders: `186` legacy `spv_PURE_INTEGER`/`spv_QUANTIZED_INT_DOT`/`spv_PASSTHROUGH` out of `268` + `58` `gpu_vulkan/next_gen/bf16/` `0 OpTypeFloat`):** All `FormatId 10` (`SubtractiveSevenOctave`) and `BF16 two-plane` (`subfmt 32`) weight matmuls, `BF16` `Passthrough`, `ExactFunnel`, `Conv1d`/`2d`/`3d` `im2col`, `MoE` Top-`k` combine, and residual fusions (`add2`, `add3`, `scale_add`, `mean_pool_seq`, `depthwise_conv1d`).
- **Still `FP32` Float Today (`gpu_vulkan/backbone/`):** Non-matmul activation ops (**`RMSNorm`**, **`LayerNorm`**, **`RoPE`**, **`Softmax`** / online-softmax **Attention**, **`SiLU`/`SwiGLU`**, and **`GELU`**) still use `FP32` reductions and hardware SPIR-V transcendentals (`rsqrt`, `exp`, `sin`/`cos`, `erf`, `tanh`). Moving these to Lean-certified pure-integer / cross-vendor exact math is **Roadmap Item #2**.

---

## 5. Lean `4.35.0` Formal Verification Suite (`742` Audited Theorems)

All proofs in [`proofs/LosslessSparseInt4/`](../proofs/README.md) compile against Lean `4.35.0` `Init` alone (`0` Mathlib, `0` `sorryAx`, strictly `{propext, Classical.choice, Quot.sound}` axioms) and pass independent `leanchecker --fresh LosslessSparseInt4` verification:

- **`DyadicOctaveBijection.lean`** — `clz32`/`clz64` octave recovery across `FP8`, `BF16`, `FP16`, `FP32`, `FP64`, plus `NVFP4` `Dual-INT4` bijection.
- **`Sparse2of4AndCoalescing.lean`** — `0x00ED9C84` `2:4` selector bijection, `3`-mode quad decomposition, and `SWMMAC == SMFMAC == denseQuadDot`.
- **`EntropyAndAmortization.lean`** — Constructive finite pigeonhole theorem, zero-entropy-coder bit budgets, and sparse `TOPS` amortization.
- **`ExactFunnelAndDirectLayout.lean`** — Cauchy–Schwarz `RowEnvelope` bound, `exact_funnel_zero_greedy_divergence`, and `stored_bytes <= native_bytes`.
- **`Hadamard64AndResidualPeeling.lean`** — `WHT-64` isometry/involution, `i32` non-overflow, pre-`WHT` sparse priority, and `(v+8)>>4` peeling.
- **`ZeroDivergenceExpDeltaAndFunnel.lean`** — Exponent-delta bijections, Two-Plane exactness, and Voronoi half-ULP `RNE` safety.
- **`DirectMatrixCoreAndSuperacc.lean`** — `StickyAccI64` single-step `RNE` (refuting `FP32 -> BF16` double rounding), `StickySuperAccI128`, and `AVX-512 VNNI` bias hoisting.
- **`Rdna4RuntimeAndSubformats.lean`** *(+ `Rdna4PackedFloatUnpack`, `Rdna4SubformatsAndFunnel`, `Rdna4VdotAndFloatTrees`, `Rdna4ConvIm2colEquivalence`)* — SWAR `2x16`-bit unpack, `8`/`12`-octave & `FP64` `ExactFunnel`, `StickyAccI32` bounds, and branchless `ConvND` `im2col`.
- **`VulkanPortableRuntime.lean`** — Subgroup `{8..128}` invariance, dynamic `VkSpecializationInfo` sizing, `Profile_Core13` `uvec2` `StickyAccI64`, and self-resetting graph counters.
- **`IntegerMantissaReductionAndZeroTies.lean`** — Integer mantissa reduction and Voronoi zero-tie certificates.
- **`UniversalBf16DisjointTwoPlaneFormat.lean`** — Standalone `BF16 two-plane` (`subfmt 32`) format bijection and `1,424 B` tile disk-shrink proof.
- **`UniversalVulkanRuntimeComplexity.lean`** — `13`-shader modular pure-integer `BF16` runtime blueprint, `16 KiB` LDS bounds, `64K`-chunked `Row-CSR`, indirect `uvec2` cold path, and multi-stage CoopMat prefill proofs.
- **`Bf16TwoPlanePrefillAndMoeCoopMat.lean`** — CoopMat prefill (`flags0` packing, pre-decoded CSR), grouped-route MoE CoopMat worklist & `WG_NCOLS=16` LDS, and `32`-octave `deep_win` slow-remainder bounds.
- **`NextGen*.lean` (`10` modules):** `NextGenLosslessOperational`, `NextGenSubtractiveSevenOctaveSpec`, `NextGenSubtractiveRadix128`, `NextGenCenteredRadix128Karatsuba`, `NextGenBitNest1RKaratsuba`, `NextGenChainedPopcountAndBlockCauchySchwarz`, `NextGenBilinearGaugeAndModalCodecs`, `NextGenCrossRatioObstruction`, `NextGenRank3CeilingAndCrtWall`, and `NextGenHardWalls` — operational proofs for `FormatId 10` (`SubtractiveSevenOctave`), `BitNest-1R`, `0xE994A550` SWAR deposit (Theorem 12b), and exact byte/bound ceilings.
- **`AxiomAudit.lean`** — Exhaustive `#print axioms` audit across all `742` exported theorems (`184` Primary + `558` Supporting; `BUILD_AND_AXIOM_LOG.txt` archives the `740`-theorem cold replay [`proofs/BUILD_AND_AXIOM_LOG.txt`](../proofs/BUILD_AND_AXIOM_LOG.txt)).

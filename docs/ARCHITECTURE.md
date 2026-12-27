# BitLock Architecture & Formal Proofs

How BitLock converts floating-point weights into bit-exact integer tiles, executes them directly on GPU integer and matrix-core hardware, bounds accumulation error without 4K+-bit superaccumulators, and certifies the math in Lean 4.35.0.

For the overview and trade-offs, see [README.md](../README.md).

---

## 1. End-to-End Quantization & Execution Pipeline

Every finite binary floating-point number is already an exact integer scaled by a power of two, $(-1)^s m_{\text{int}} \cdot 2^e$. Lifting weights offline into exact integers ($\mathbb{Z}$) enables lossless transforms and hardware-aligned tile packing with no entropy coding:

```mermaid
flowchart TD
    A["1. Exact Float-to-Int Dyadic Lift (clz / Octave Windows)"]
    B["2. Lossless Integer Hadamard Rotation (H64 over Z)"]
    C["3. Tile Peeling (BF16, FP16, FP32, FP8, INT8, GPTQ INT4, NVFP4)"]
    D["4. ExactFunnel + Sticky Integer Accumulator -> Single Final RNE"]
    A --> B --> C --> D
```

### 1.1 Exact Float-to-Dyadic-Integer Lifting

Any normal float $w = (-1)^s (2^P + m) \cdot 2^{e - B - P}$ across FP8, BF16, FP16, FP32, and FP64 factors relative to a shared block top exponent $e_{\max}$ into an exact signed integer $Q \in \mathbb{Z}$ (`DyadicOctaveBijection.lean`). Within a 4-octave window, a single leading-zero count (`clz32` / `clz64`) recovers $(s, e, m)$ with zero per-weight exponent bits:

$$
Q = (-1)^s (2^P + m)\,2^{3 - (e_{\max} - e)}, \quad k = \mathrm{msb}(|Q|) - P, \quad e = e_{\max} - (3 - k), \quad m = (|Q| \gg k) - 2^P
$$

### 1.2 Lossless Walsh-Hadamard Rotation Over $\mathbb{Z}$

Conventional Hadamard quantizers (QuIP#, QuaRot, SpinQuant) multiply by $1/\sqrt{n}$ in floating point, introducing rounding drift at every butterfly stage. Lifting weights into exact integers $z \in \mathbb{Z}$ and choosing block width $64 = 2^6$ ($\sqrt{64} = 8 = 2^3$) turns normalization and inversion into an exact 6-bit right shift (`Hadamard64AndResidualPeeling.lean`):

$$
\langle H_{64} x,\; H_{64} z \rangle = 64\,\langle x, z \rangle, \qquad \bigl(H_{64}(H_{64} z)\bigr) \gg 6 = z
$$

Weights rotate offline with zero float ops and zero rounding drift, suppressing channel outliers by 3.1x to 4.8x. Natural zero and 2:4 sparse tiles are screened before $H_{64}$ because $H_{64}$ densifies single-lane spikes (`h64_canonical_sparse_densification`).

### 1.3 Deterministic RAM-Bounded Offline Multithreading

Offline `quantize-model`, `quantize`, `verify`, and `dequantize` query live host memory natively on Linux/Android (`/proc/meminfo` + cgroup v2), macOS (Mach `host_statistics64` / `sysctlbyname`), and Windows (`GlobalMemoryStatusEx`) in `engine/src/common/host_resources.rs` and `engine/src/common/memory_budget.rs`. Using exact integer math in `engine/src/common/memory_budget.rs`, the auto-cap defaults to `min(12 GiB, 45% live_avail_ram, 75% cgroup_memory_max)` (with explicit `--max-memory` also clamped to `75%` of any cgroup v2 limit), and the worker count is capped at both <= 80% of logical CPUs and `floor(min(live_avail_ram, max_memory) / 256 MiB)`. Work runs in a scoped `rayon::ThreadPool` (no global pool mutation, no fork) and commits in strict original tensor/tile order so N-thread output matches 1-thread output bit-for-bit.

---

## 2. Per-Dtype 16x64 Tile Formats (1,024 Weights / Tile)

### Effective Mantissa Reduction via Self-Speculative Decode

Because BitLock splits each weight into a narrow high-order mantissa plane and exact residual bands, decode does not have to pay full-precision memory bandwidth on every single token. With no separate draft model, the runtime drafts a short burst using only the compact top plane (effective mantissa reduction), then verifies all drafted tokens together in one parallel matrix-core pass against the full exact planes. Accepted tokens match full-precision decoding bit-for-bit, delivering near-quantized decode speeds across the stack while preserving 100% lossless accuracy.

Every tensor passes a strict roofline gate during offline quantization: if no compressed tile format is both smaller in bytes and faster on GPU than native storage, the tensor stays verbatim Passthrough.

### BF16: Subtractive Seven-Octave Split-Draft (`Format ID 10`, `gpu_vulkan/next_gen/bf16/`)
- **Layout:** Fixed 256-byte-aligned 16x64 tiles (-27.1% to -28.1% across canonical BF16 checkpoints: TinyLlama-1.1B -27.50%, Qwen3-8B -27.12%, OLMoE-1B-7B -28.12%), splitting finite weights into a compact top mantissa draft plane (`buf1`), exact bit-packed residual bands plus sparse `deep_bands` (`buf2`), and native IEEE-754 NaN/Inf handling in one canonical lossless `u32` format.
- **Execution (0 `OpTypeFloat`):**
  - Draft & Stage-A (`stage_a/`, `gemv/`): dedicated 0-barrier `act_preslice_bf16_draft.comp` feeds superblock-native ping-pong `gemv_bf16_draft_subtractive_seven_octave.comp` (plus `_multimode_ragged`, `_sdot`, and `_swar` tiers) directly on integer limbs, with dynamic `SpecId 0..5` workgroup sizing (`64/128` threads/WG via `NEXTGEN_DECLARE_LOCAL_SIZE_1D()`).
  - Verify & Batched GEMM (`stage_a/`, `gemm/`): 1-subgroup-per-token `act_preslice_subtractive_seven_octave.comp` feeds SINT8 Cooperative Matrix Pass-1A shaders (`gemm_subtractive_seven_octave_dual_window_verify_coop.comp`, `gemm_subtractive_seven_octave_n16_verify_coop.comp`, plus ragged/sdot/swar tiers) with zero-poisoning `SignedExactI64` cold-spill flags, LDS <= 16 KiB, and 32-entry-parallel sparse-MAD Pass-1B (`gemm_subtractive_seven_octave_deep_bands_coop.comp`).
  - MoE, Funnel & Epilogue (`moe/`, `embed_funnel/`, `epilogue/`): native 2D/3D grouped MoE shaders, ExactFunnel `lm_head` pruning, 64-thread SWAR embedding gather (`embed_gather_subtractive_seven_octave.comp`), 2D coalesced Split-K epilogue (`epilogue_subtractive_splitk_rne.comp`), non-finite fixup (`epilogue_subtractive_nonfinite_ieee754.comp`), and `StickyAccI64` reduction (`splitk_reduce_sticky_i64.comp`).

### Other Supported Input Dtypes (`gpu_vulkan/next_gen/`)
Observed checkpoint byte reductions below come from [benchmarks/canonical_benchmark_results.json](../benchmarks/canonical_benchmark_results.json) (actual savings depend on weight distribution and the per-tensor roofline gate):
- **FP16 (`Format ID 11`, -4.0% on Pythia-410M):** Subtractive four-octave split-draft 16x64 tiles (`gpu_vulkan/next_gen/fp16/`) with pure-integer `OpSDot` / CoopMat execution and `StickyAccI64` reduction.
- **FP32 (`Format ID 12`, -11.4% on TinyLlama-1.1B):** Seven-octave split-draft 16x64 tiles (`gpu_vulkan/next_gen/fp32/`) accumulating into isolated `StickySuperAccI128` (`uvec4`, 0 `OpTypeFloat`).
- **FP8 E4M3 (`Format ID 14`, -10.8% to -13.1%):** Seven-octave split-draft tiles (`gpu_vulkan/next_gen/fp8/`) feeding pure-integer decode/prefill/MoE kernels into `StickyAccI64`.
- **W8A8 INT8 (`Format ID 7`, -7.6% to -12.1%), GPTQ INT4 (`Format ID 13`, -5.6% to -12.0%), NVFP4 (`Format ID 9`, -5.0% to -9.9%):** Centered 7-bit SWAR INT8 tiles (`int8/`), split 3-bit core GPTQ tiles with offline `.g_idx` column sorting (`gptq_int4/`), and E2M1 delta-4 scale tiles (`nvfp4/`), all with zero-cost indirect IEEE-754 NaN/Inf fixup and pure-integer Passthrough support.
- **ExactFunnel (`lm_head`):** Two-plane Cauchy-Schwarz pruning where Plane-A (INT8 top slice + upward-rounded block $L_2$ row envelopes in VRAM) prunes > 95% to 99.99% of vocabulary rows on GPU before Pass-3 scores survivors in exact `StickyAccI64` integer math (zero false negatives):

$$
\ell_i(x) \le U_i(x) := \hat{\ell}_i(x) + \sum_b \|\tilde{x}_b\|_2\,\hat{\rho}_{i,b}, \qquad U_i(x) < \max_j \bigl(\hat{\ell}_j(x) - E_j(x)\bigr) \implies \text{pruned}
$$

---

## 3. Sticky-LSB Narrow Integer Accumulators vs. 4,288-Bit Kulisch

Summing exact IEEE-754 products across the full FP32 exponent span (-149 to +127) classically requires a 4,288-bit (536 B) Kulisch fixed-point superaccumulator per output lane, destroying GPU register occupancy.

BitLock replaces 4K+-bit arrays with a sliding-exponent **Sticky-LSB** signed integer window `(acc_signed, exp2)` ([proofs/ACCUMULATOR_WIDTH_REFERENCE.md](../proofs/ACCUMULATOR_WIDTH_REFERENCE.md)). When a lower-exponent partial sum shifts right to align with the running exponent, every shifted-out nonzero bit collapses via bitwise OR into bit 0. Because IEEE-754 round-to-nearest-even depends only on the target mantissa, round bit, and sticky bit, Sticky-LSB windows produce single-step exact RNE in 33x to 134x fewer bits:

| Accumulator | Width | vs. Kulisch | Scope |
| :--- | :---: | :---: | :--- |
| `StickyAccI32` | 32 bits | 134x smaller | <= 64-col inner dots, WHT-64, W8A8, OLMoE combine, add2 |
| `StickyAccI64` | 64 bits | 67x smaller | Cross-tile K-merges, Split-K, ExactFunnel, BF16 two-plane CSR |
| `StickySuperAccI128` | 128 bits | 33.5x smaller | Strictly isolated to FP32/FP64 weights, companion GEMM, FP32-I/O MoE |

Each width lives in its own standalone header (`gpu_vulkan/include/sticky_int32_accumulator.glsl`, `gpu_vulkan/include/sticky_int64_accumulator.glsl`, and isolated `gpu_vulkan/next_gen/fp32/include/sticky_u128_uvec4.glsl`), enforced mechanically by [gpu_vulkan/build_and_audit.py](../gpu_vulkan/build_and_audit.py) and [gpu_vulkan/next_gen/build_and_audit.py](../gpu_vulkan/next_gen/build_and_audit.py) so 128-bit instructions never leak into non-FP32 shaders.

---

## 4. Current Zero-Float Boundary & Modular Backbone Layout

All 271 active compiled SPIR-V 1.6 shaders are tracked in [gpu_vulkan/shader_manifest.json](../gpu_vulkan/shader_manifest.json) (plus 9 unused `.spv` binaries in `gpu_vulkan/dead_shaders/` excluded from the manifest):

- **Pure integer today (185 of 271 active `.spv` binaries):**
  - All **173** `gpu_vulkan/next_gen/` shaders across all 7 dtypes (`bf16`: 70, `fp16`: 23, `fp32`: 10, `fp8`: 18, `gptq_int4`: 16, `int8`: 19, `nvfp4`: 17) have `0 OpTypeFloat`.
  - All **8** `gpu_vulkan/conv/` shaders (`conv3d_im2col_*`, `conv_nhwc_to_nchw_*`, Full + Core13) and **4** `gpu_vulkan/backbone/` rollback shaders (`spec_verify_reject_and_kv_rollback{,_tree}_{core13,full}.spv`) have `0 OpTypeFloat`.
- **Still FP32 float today (86 of 90 `backbone/` `.spv` binaries in `gpu_vulkan/bin/`):** Non-matmul activation ops (RMSNorm, LayerNorm, RoPE, softmax / online-softmax attention, SiLU/SwiGLU, GELU, and sampling) still use FP32 reductions and hardware SPIR-V transcendentals (`rsqrt`, `exp`, `sin`/`cos`, `erf`, `tanh`). Moving these to Lean-certified pure-integer math is Roadmap Item 1 in [README.md](../README.md).
- **Modular `< 24 KB` BF16 backbone split (`gpu_vulkan/backbone/`):** Attention, normalization, and RoPE shaders are split into focused folders (`gqa/`, `bidirectional_attn/`, `norm/`, `rope/`, `qwen4_qsa/`) with shared `.glsl` helpers (`gqa_attention_common.glsl`, `norm_common.glsl`, `rope_common.glsl`, `bf16_rne_common.glsl`, `qsa_backbone_common.glsl`). The 6 BF16 fast-path shaders (`attn_decode_n1_gqa_bf16`, `attn_batched_gqa_bf16`, `backbone_add2_rmsnorm_bf16`, `backbone_rmsnorm_bf16`, `rope_split_qkv_qknorm_bf16`, `rope_split_qkv_bf16`) stay under 24 KB ISA to fit inside RDNA 4's 32 KB L0 instruction cache.
- **Portable Vulkan 1.3+ specialization:** Startup probing feeds `(cm_m, cm_n, cm_k, subgroup_size, storage_flags, local_size_x)` via `VkSpecializationInfo` (`constant_id = 0..5`) into pipelines across `SG in {8, 16, 32, 64}` and `Full` / `Core13` storage profiles.

---

## 5. Lean 4.35.0 Formal Verification Suite (825 Audited Theorems, 36 Imported Modules / 41 Files)

All proofs in [proofs/BitLock/](../proofs/README.md) compile against Lean 4.35.0 `Init` alone (zero Mathlib, zero `sorryAx`, strictly `{propext, Classical.choice, Quot.sound}` axioms) and pass `leanchecker --fresh BitLock`. `proofs/BitLock.lean` imports 36 proof modules directly plus `AxiomAudit.lean`; `Rdna4RuntimeAndSubformats.lean` transitively imports the 4 `Rdna4*` submodules, totaling 41 `.lean` files in `proofs/BitLock/`:

- `DyadicOctaveBijection.lean`: `clz32`/`clz64` octave recovery across FP8, BF16, FP16, FP32, FP64, plus NVFP4 Dual-INT4 bijection.
- `Sparse2of4AndCoalescing.lean`: `0x00ED9C84` 2:4 selector bijection, 3-mode quad decomposition, and SWMMAC equivalence.
- `EntropyAndAmortization.lean`: constructive finite pigeonhole theorem, zero-entropy-coder bit budgets, and sparse TOPS amortization.
- `ExactFunnelAndDirectLayout.lean`: Cauchy-Schwarz row-envelope bound, `exact_funnel_zero_greedy_divergence`, and `stored_bytes <= native_bytes`.
- `Hadamard64AndResidualPeeling.lean`: WHT-64 isometry/involution, i32 non-overflow, pre-WHT sparse priority, and `(v+8)>>4` peeling.
- `ZeroDivergenceExpDeltaAndFunnel.lean`: exponent-delta bijections, two-plane exactness, and Voronoi half-ULP RNE safety.
- `DirectMatrixCoreAndSuperacc.lean`: `StickyAccI64` single-step RNE (refuting FP32->BF16 double rounding), `StickySuperAccI128`, and AVX-512 VNNI bias hoisting.
- `Rdna4RuntimeAndSubformats.lean` (importing `Rdna4PackedFloatUnpack`, `Rdna4SubformatsAndFunnel`, `Rdna4VdotAndFloatTrees`, `Rdna4ConvIm2colEquivalence`): SWAR unpack, 8/12-octave and FP64 ExactFunnel, `StickyAccI32` bounds, and branchless ConvND `im2col`.
- `VulkanPortableRuntime.lean`: subgroup {8..128} invariance, dynamic `VkSpecializationInfo` sizing, Core13 `uvec2` `StickyAccI64`, and self-resetting graph counters.
- `IntegerMantissaReductionAndZeroTies.lean`: integer mantissa reduction and Voronoi zero-tie certificates.
- `UniversalBf16DisjointTwoPlaneFormat.lean`: standalone BF16 two-plane (subfmt 32) format bijection and 1,424 B tile disk-shrink proof.
- `UniversalVulkanRuntimeComplexity.lean`: 13-shader modular pure-integer BF16 runtime blueprint, 16 KiB LDS bounds, 64K-chunked Row-CSR, indirect `uvec2` cold path, and multi-stage CoopMat prefill proofs.
- `Bf16TwoPlanePrefillAndMoeCoopMat.lean`: CoopMat prefill, grouped-route MoE worklist and LDS bounds, and 32-octave slow-remainder bounds.
- `NextGen*.lean` (16 modules): `NextGenLosslessOperational`, `NextGenSubtractiveSevenOctaveSpec`, `NextGenSubtractiveRadix128`, `NextGenCenteredRadix128Karatsuba`, `NextGenBitNest1RKaratsuba`, `NextGenChainedPopcountAndBlockCauchySchwarz`, `NextGenBilinearGaugeAndModalCodecs`, `NextGenCrossRatioObstruction`, `NextGenRank3CeilingAndCrtWall`, `NextGenHardWalls`, plus the 6 per-dtype next-gen modules (`NextGenFp16SubtractiveFourOctaveSpec`, `NextGenFp32SevenOctaveSplitDraftSpec`, `NextGenFp8SevenOctaveSpec`, `NextGenGptqInt4SplitThreeBitCore`, `NextGenInt8SplitDraftSpec`, `NextGenNvfp4E2M1Delta4ScalesSpec`).
- `UniversalStochasticSamplingSpec.lean` (25 audited theorems): ExactFunnel/FlashProve unseen-witness & mixed-buffer top-`K` pruning, pure-integer `FP32 -> Q30` RNE, tie-safe `top_k`/`top_p`, `16`-bit limb-split `subgroupAdd` (`SG <= 128`), `R60` 1-step normalization, WG-parallel tiled CDF, Leviathan/Chen rejection sampling, tree point-mass cascade (`0.0 TVD`), and full `64`-bit zero-cross-shift `SplitMix64` RNG counter injectivity.
- `Qwen4*.lean` (6 modules, L1-L5 & L7, 25 audited theorems): `Qwen4GdnSpec`, `Qwen4HcSpec`, `Qwen4PleSpec`, `Qwen4QsaSpec`, `Qwen4Nvfp4KvAndYarnSpec`, and `Qwen4VisionPosEmbedQ30`.
- `AxiomAudit.lean`: exhaustive `#print axioms` audit across all 825 unique exported theorems (806 strictly subset of `{propext, Classical.choice, Quot.sound}` + 19 zero-axiom; see [proofs/BUILD_AND_AXIOM_LOG.txt](../proofs/BUILD_AND_AXIOM_LOG.txt)).

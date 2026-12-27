# Integer Accumulator Width & Precision-Tier Reference (`Vulkan 1.3+` & AMD RDNA 4 `gfx1201`)

SPDX-License-Identifier: Apache-2.0 | Copyright (c) 2026 BitLock Maintainers & Contributors

Authoritative reference for the Lean 4.35.0-verified 3-tier integer accumulator width law (`i32` / `StickyAccI32`, `i64` / `StickyAccI64`, and isolated `i128` / `StickySuperAccI128` for `FP32`/`FP64` weights, sub-`64` companion-scaled GEMM, and `FP32`-I/O `MoE`) across all `.safetensors` checkpoints, Rust runtime dispatchers, cross-vendor Vulkan `1.3+` / SPIR-V `1.6` shaders (`gpu_vulkan/include/sticky_int{32,64}_accumulator.glsl` and `gpu_vulkan/next_gen/fp32/include/sticky_u128_uvec4.glsl`), and the archived AMD RDNA 4 (`gfx1201` / `gfx1200`) HIP reference headers under `gpu_amd/` (HIP runtime backend retired in v0.6.0).

Instead of a classical **`4,288`-bit (`4K+`-bit = `536 B`) Kulisch fixed-point superaccumulator** across the full `[-149, +127]` `FP32` exponent span (which requires `134` `32`-bit words per lane and collapses GPU register occupancy), BitLock's Sticky-LSB sliding windows (`32`, `64`, or `128` bits, **`33x–134x` smaller**) collapse shifted-out nonzero bits via bitwise `OR` into bit `0`, delivering `100%` bit-identical single-step IEEE-754 Round-to-Nearest-Even (`RNE`) casts (`0` intra-step `FP32`/`BF16`/`FP16` rounding, `0` `exact -> FP32 -> BF16` double-rounding, `100%` order-independence across dynamic `(subgroup_size, local_size_x)` waves and `Split-K` partitions).

---

## 1. Header & Precision-Tier Architecture

### 1.1 Standalone Per-Width C++ Accumulator Headers (Archived RDNA 4 Reference)

Under `gpu_amd/include/` (retained read-only after retiring the HIP backend in v0.6.0), each accumulator width lives in its own standalone header. Each header includes **`common_types.hpp` only**, with `0` cross-width includes and `0` cross-width struct dependencies:

| Header | Primary Types & Byte Size | Window & Guard Bits | Permitted Scope on RDNA 4 (`gfx1201`) |
|---|---|---|---|
| `gpu_amd/include/sticky_int32_accumulator.hpp` | `5` `32`-bit Horner combiners + `StickyAccI32` (`8 B`: `i32 acc`, `i32 exp2`; `0` dead `_i32` Split-K helpers) | `30`-bit signed window (`\|acc\| < 2^29` canonical)<br>`21` guard bits above `BF16`, `18` above `FP16` | `<= 64`-col `V_DOT`/`WMMA`/`SWMMAC` inner dots, `32`-bit Horner combiners, `WHT-64` (`< 2^21`), fixed-scale `INT4 x INT8` (`K <= 2,097,151`) & `INT8 x INT8` (`K <= 131,071`), `OLMoE` `top_k <= 8` combine (`bitlock_rdna4_moe_combine_rne`), and single-step `BF16`/`FP16` post-scale `RNE`. **Never** used on multi-tile cross-exponent `K`-loops or `FP32`-valued chunk/funnel sums. |
| `gpu_amd/include/sticky_int64_accumulator.hpp` | `StickyAccI64` (`16 B`: `i64 acc`, `i32 exp2`)<br>`StickySplitKPartI64` (`16 B`, `alignas(16)`) | `62`-bit signed window (`\|acc\| < 2^62`)<br>`54` guard bits above `BF16`, `51` above `FP16`, `38` above `FP32` | Unscaled / per-row-scaled non-`FP32` cross-tile `K`-merges (`direct_mc`, `sparse_mc`, `spi8_mc`, `dyadic` `StrictBitwise`, non-`FP32`-I/O `MoE` `gate`/`up`/`down`, multi-window `WHT-64`, `FP8` `subfmt 25`, `.g_idx` `GPTQ`), `Split-K` partial records (`16 B` `StickySplitKPartI64`), and `ExactFunnel` (`Pass-1` `24`-bit `FP32` `scores_a` & non-`FP32` `Pass-3` `*_mc`). All `14` fast/non-`u128` RDNA 4 headers remain `100%` `u128`-free. |
| `gpu_amd/include/sticky_int128_accumulator.hpp`<br>`gpu_amd/rdna4/common/fp32_u128_epilogue.hpp` | `StickySuperAccI128` (`32 B`: `u32 sign`, `u64 hi`, `u64 lo`, `i32 exp2`)<br>`StickySplitKPartU128` (`32 B`, `alignas(16)`) | `126`-bit (`2 x u64`) sign-magnitude window (`hi < 2^62`)<br>`102` guard bits above `FP32` (`0` `__int128` / `256`-bit math) | Isolated strictly to: (a) `FP32`/`FP64` weight kernels (`bitlock_rdna4_fused_gemv_fp32*`, `bitlock_v3_direct_fp32_*`, `bitlock_v3_dyadic_fp32_*`, `bitlock_rdna4_moe_*_fp32*`, `bitlock_rdna4_funnel_pass3_fp32_mc`), (b) sub-`64` companion-scaled GEMM (`raw_mc`, `comp_mc`, `csp_mc` handling `subfmt 13/15/17` `FP32` tiles + `68..84`-bit per-`16`-col companion `sig24` + `R_STEP = 4` `<= 96`-VGPR LDS layout, while `N <= 4` decode runs `1`-cycle `V_DOT` in `gemv_prequant_vdot.hpp`), and (c) `FP32`-I/O `MoE` (`act_d`/`inter_d`/`out_d == F32`). |

### 1.2 On-Disk `.safetensors` Format (v0.6.0+) & Precision-Tier Mapping

In BitLock v0.6.0+, persisted quantized checkpoints use the canonical `lossless_dyadic_integer_v1` container (`engine/src/next_gen_codec/binary_format.rs`, `FormatId` `0..=14`, `256`-byte-aligned `.safetensors`) with `Buffer1Header` (`64 B`, including `BUF1_FLAG_FITS_STICKY_I32`), `Buffer2Header` (`24 B`), and `"tensor_descriptors_json"` shard metadata (`engine/src/next_gen_codec/safetensors_io.rs`). The `.bitlock_desc` / `.bitlock_planes` / `RuntimeIntPrecisionTier` structs below describe the retired pre-v0.6.0 v3 ABI layout (removed from `engine/src/common/gpu_abi_layout.rs`, which now holds only C-ABI backend/dtype constants, the retired `AccuracyMode` compatibility stub, and `compute_recip_u32`):

1. **Legacy v3 `<prefix>.bitlock_desc` (`64` bytes `U8`):** Recorded `native_dtype`, `flags`, `m_rows`, `k_cols`, `num_experts`, `tensor_scale_s2`, `post_scale_f32`, `input_scale_f32`, and `planes_byte_len`.
2. **Legacy v3 `<prefix>.bitlock_planes` (`256`-byte-aligned `U8`):** Stored weight tile planes and `PLANE_ID_GPU_EXEC_META` (`0x8B`, `256`-byte header), with `32`-byte `SwizzledTilePlaneHeader` entries carrying `subfmt`, `scale_fmt`, and `va_slices`.

**Why packed integer payloads are stored as `U8` on disk:** `.safetensors` uses `U8` as a raw, alignment-preserving byte container holding packed `4`-bit (`INT4` / `NVFP4` `E2M1`), `8`-bit (`INT8` / `FP8`), octave exponent-delta, and multi-plane weight tiles alongside per-tile exponents and companion scales (`.weight_scale`, `.weight_scale_2`, `.qzeros`, `.g_idx`, or `.col_perm_u16`). At runtime, these packed integer tiles are multiplied directly against `BF16`, `FP16`, or `FP32` activations without decompressing weights into intermediate float buffers.

**Logical Precision-Tier Mapping (`RuntimeIntPrecisionTier` from retired v3 ABI, preserved conceptually by `next_gen_codec` + `gpu_vulkan/next_gen/`):** Selected from `(weight_dtype, activation_dtype)`:

| Variant | Value | JSON ID | `(weight_dtype, activation_dtype)` Rule | Activation Slicing & Accumulator Tier |
|---|---|---|---|---|
| `W8A8Int32Int64` | `0` | `"w8a8_i32_i64"` | `INT8`/`UINT8`/`FP8` weights × `INT8`/`UINT8`/`FP8` activations | Direct `i8` slicing + `i32` inner dots / `StickyAccI64` (`i64`) cross-tile merge |
| `Bfp16StickyInt64` | `1` | `"bfp16_sticky_i64"` | `BF16`, `FP16`, `W4A16` (`NVFP4` + `BF16`/`FP16`), `GPTQ`/`AWQ` + `BF16`/`FP16` | `16`-bit `BFP16` (`2`-limb) activation slicing + `StickyAccI64` (`62`-bit `(acc_i64, exp_i32)`) |
| `Bfp24StickyInt128` | `2` | `"bfp24_sticky_i128"` | `FP32` (and `FP64`) weights (`DESC_FLAG_USE_24_XLO`) | `24`-bit `BFP24` (`3`-limb) activation slicing + `StickySuperAccI128` (`2 x u64`, `0` `256`-bit math) |

---

## 2. Exhaustive Kernel & Dtype Accumulator Width Matrix (`100%` of Paths)

Every RDNA 4 (`gfx1201`) execution path across `N = 1` decode, `N <= 16` small-batch, `N > 16` prefill, `Split-K`, `MoE`, `ExactFunnel`, `StrictBitwise`, `raw_mc`, and `comp_mc`/`csp_mc` maps deterministically to one of the following six rows:

| Row | Kernel Family & Source Files | Dtypes & Modes Covered | Inner-Loop Hardware Op | Cross-Tile / `Split-K` / Combine Accumulator | Backing Lean 4 Theorem |
|---|---|---|---|---|---|
| **1** | **Fast `VOP3P` `BF16` / `FP16`**<br>`gemv/gemv_{bf16,fp16}_fast.hpp`<br>`gemm/gemm_{bf16,fp16}_fast_mc.hpp`<br>`moe/moe_{bf16,fp16}_fast_mc.hpp` | `BF16` (`subfmt 22`/`21`), `FP16` (`subfmt 23`/`16`)<br>(`N = 1`, `N <= 16`, `N > 16`, `MoE`) | Full-`32`-bit-VGPR `VOP3P` unpack (`0` `.l`/`.h` True16) -> `1`-cycle `v_dot2_f32_{bf16,f16}` (`N = 1`) or `v_wmma_f32_16x16x16_{bf16,f16}` (`N >= 4` & `MoE`) | Hardware `FP32` (`Split-K`: `StickySplitKPartI64`, `16 B`; `FP32`-I/O `MoE`: `StickySplitKPartU128`; `MoE` combine via `bitlock_rdna4_moe_combine_rne`) | `rdna4_swar_packed_bf16_pair_unpack_exact` (`Rdna4PackedFloatUnpack.lean:887`)<br>`rdna4_swar_packed_fp16_pair_unpack_exact` (`Rdna4PackedFloatUnpack.lean:1379`) |
| **2** | **Bounded-Span `i32` Combine, `WHT-64`, Horner & Fixed-Scale `W8A8`**<br>`gpu_amd/include/sticky_int32_accumulator.hpp`<br>`gpu_amd/include/walsh_hadamard_integer.hpp`<br>`moe/moe_dyadic_strict_fallback.hpp` (`bitlock_rdna4_moe_combine_rne`) | `OLMoE` `top_k <= 8` `BF16`/`FP16` route combine, `WHT-64` (`< 2^21`), `32`-bit Horner combiners (`horner_step_iu4_hi_lo`, `combine_iu4_hi_lo_dot`, `combine_quad_iu4_qhi8_dot`, `combine_radix128_i8_dot`, `combine_radix256_i8_dot`), fixed-scale `W8A8` dots, single-step `BF16`/`FP16` post-scale `RNE` | `i32` `V_DOT` / `WMMA` / `SWMMAC` / integer butterfly (`< 2^29` canonical bound) | **`i32` / `StickyAccI32`** (`2` VGPRs, `8 B`; reads `16 B` `StickySplitKPartI64` in `bitlock_rdna4_moe_combine_rne`; multi-window `WHT-64` merges into `StickyAccI64`) | `rdna4_sticky_acc_i32_no_overflow_and_single_final_rne_exact` (`Rdna4VdotAndFloatTrees.lean:8617`) |
| **3** | **Pre-Quantized `N <= 4` `V_DOT` Decode**<br>`gemv/gemv_prequant_vdot.hpp` (`run_fused_gemv_prequant_sig24_rdna4`, `run_fused_gemv_prequant_gptq_gidx_rdna4`, `run_fused_gemv_prequant_raw_or_fp8_rdna4`) | `NVFP4` (`E2M1` + `UE4M3`), `INT8`, `FP8` (`E4M3`/`E5M2` `subfmt 25`), `GPTQ` / `AWQ` (`INT4`/`UINT4`, including `.g_idx`) | `1`-cycle **`i32`** (`v_dot4_i32_iu8`, `v_dot8_i32_iu4` + `permlanex16`) | Non-contracted `FP32` pairwise chunk trees (`#pragma clang fp contract(off)`) + **`StickyAccI64`** on `FP8` `subfmt 25` & `.g_idx` `GPTQ` `64`-col sub-blocks | `noncontracted_pairwise_tree_schedule_deterministic_exact` (`Rdna4VdotAndFloatTrees.lean:1120`) |
| **4** | **Unscaled / Per-Row-Scaled Non-`FP32` Pure-Integer `GEMM`, `MoE` & `StrictBitwise`**<br>`gemm/gemm_direct_int_mc.hpp` (`run_direct_mc_gemm_rdna4`, `run_sparse_mc_gemm_rdna4`)<br>`gemm/gemm_dyadic_strict_fallback.hpp`<br>`gemv/gemv_float_strict_fallback.hpp`<br>`moe/moe_int_mc.hpp`, `moe/moe_dyadic_strict_fallback.hpp`<br>`epilogue/splitk_integer_epilogue.hpp` | `INT8`, `INT4`, `NVFP4`, `FP8`, `GPTQ`, `AWQ`, `BF16`, `FP16` (`direct_mc`, `sparse_mc`, `spi8_mc`, `N > 4` or `is_strict`, non-`F32` I/O, `Split-K`, `MoE` `gate`/`up`/`down`) | `i32` `v_wmma_i32_16x16x16_iu8`, `v_wmma_i32_16x16x32_iu4`, `v_swmmac_i32_16x16x64_iu4`, `v_swmmac_i32_16x16x32_iu8` + `<= 52`-bit Horner | **`StickyAccI64`** / **`StickySplitKPartI64`** (`3` VGPRs, `16 B`, `62`-bit window; `14` fast/non-`u128` RDNA 4 headers `100%` `u128`-free) | `sticky_i64_dtype_matched_rne_exact` (`DirectMatrixCoreAndSuperacc.lean:1443`) |
| **5** | **`ExactFunnel` (`lm_head` / `embed_out`) Non-`FP32`**<br>`funnel/funnel_pass1_vdot_wmma.hpp`<br>`funnel/funnel_pass3_exact.hpp` (`bitlock_rdna4_funnel_pass3_mc`) | `BF16`, `FP16`, `FP8` (`subfmt 7` + `Plane-B`, including `24`-bit `FP32` `scores_a` & `out_dtype == F32`, both `!is_strict` and `is_strict`) | `Pass-1`: `i32` `v_dot4_i32_iu8` / `WMMA`<br>`Pass-3`: `i64` (`< 2^48`) `BFP16`/`BFP24` residual products | **`StickyAccI64`** (`38` guard bits above `FP32`, `0` ULP drift on `Pass-1` `scores_a` pruning bounds) | `funnel_int8_clz_variable_residual_and_u8_block_tail_exact` (`Rdna4SubformatsAndFunnel.lean:1661`) |
| **6** | **`FP32`/`FP64` Weights, Sub-`64` Companion GEMM & `FP32`-I/O `MoE`**<br>`common/fp32_u128_epilogue.hpp`<br>`gemv/gemv_float_strict_fallback.hpp` (`bitlock_rdna4_fused_gemv_fp32*`)<br>`gemm/gemm_direct_int_mc.hpp` (`bitlock_v3_direct_fp32_*`, `run_raw_mc_gemm_rdna4`, `run_comp_mc_gemm_rdna4`)<br>`gemm/gemm_dyadic_strict_fallback.hpp` (`bitlock_v3_dyadic_fp32_*`)<br>`moe/moe_dyadic_strict_fallback.hpp` (`bitlock_rdna4_moe_*_fp32*`)<br>`funnel/funnel_pass3_exact.hpp` (`bitlock_rdna4_funnel_pass3_fp32_mc`) | `FP32`/`FP64` weights (`subfmt 13, 15, 17, 18, 24` + `BFP24`), sub-`64` companion-scaled GEMM (`raw_mc`, `comp_mc`, `csp_mc`, `68..84`-bit `sig24` + `R_STEP = 4`), and `FP32`-I/O `MoE` (`act_d`/`inter_d`/`out_d == F32`) | `i32` `WMMA`/`SWMMAC` -> `67..84`-bit `u128` Horner/companion (`> 2^63 - 1`; `N <= 4` decode uses `1`-cycle `V_DOT` in `gemv_prequant_vdot.hpp`) | **`StickySuperAccI128`** / **`StickySplitKPartU128`** (`32 B`, `126`-bit `2 x u64`, isolated via `fp32_u128_epilogue.hpp`) | `sticky_lsb_superacc_rne_exact` (`DirectMatrixCoreAndSuperacc.lean:1807`) |

---

## 3. Exact Bit-Growth Cutoffs & Machine-Checked Lean `4.35.0` Counterexamples

### 3.1 Exact `i32` & `StickyAccI32` Cutoffs

`i32` inner-loop arithmetic and `StickyAccI32` are mathematically sound **if and only if** the total aligned dyadic magnitude stays strictly below the proved bounds:

- **Fixed-scale `INT4 x INT8` dot product:** Max per-column product is `8 * 128 = 1024 = 2^10`. Over `K` columns, `K * 1024 < 2^31` holds up to **`K = 2,097,151`** (`2,097,151 * 1024 = 2,147,482,624 < 2^31`).
- **Fixed-scale `INT8 x INT8` dot product:** Max per-column product is `128 * 128 = 16,384 = 2^14`. Over `K` columns, `K * 16,384 < 2^31` holds up to **`K = 131,071`** (`131,071 * 16,384 = 2,147,467,264 < 2^31`).
- **`64`-col `quad_iu4` (`combine_quad_iu4_qhi8_dot`):** Four `4`-bit (`[-8, 7]` / `[0, 15]`) cross-products over `64` columns fit strictly in `< 2^23`.
- **`64`-col `radix256_i8` (`combine_radix256_i8_dot`):** Signed high-byte × unsigned low-byte `8`-bit `64`-col Matrix-Core products fit strictly in `< 2^30`.
- **`WHT-64` (`H_64` butterfly):** `64`-point Walsh-Hadamard transform on `18`-octave `BF16` / `FP8` / `NVFP4` inputs stays strictly `< 2^21` (and `< 2^30` per `24`-bit butterfly window prior to `sticky_acc_i64_from_i64` multi-window `StickyAccI64` merge).
- **`StickyAccI32` (`rdna4_sticky_acc_i32_no_overflow_and_single_final_rne_exact`):** Canonical invariant `|acc| < 2^29`, requiring **`dyadicAbsSumAt eBase < 2^29`** across the entire merge tree (satisfied by `OLMoE` `top_k <= 8` `BF16`/`FP16` route combine spanning `<= 18`/`15` octaves, and by single-step `64`-bit post-scale compaction `|acc * sig24| < 2^53` immediately followed by `BF16`/`FP16` `RNE`).

### 3.2 Concrete Machine-Checked Lean `4.35.0` Counterexamples Refuting `StickyAccI32` on Multi-Tile `K`-Loops & `FP32` Chunks

The following five concrete counterexamples were machine-checked in `Init`-only Lean `4.35.0` (`0` `sorryAx`) against `stickyAccI32Merge` (`Rdna4VdotAndFloatTrees.lean`):

1. **Multi-Block Cancellation & Order-Dependence on `1`-Bit Weights (`BF16`, `4.0x` Error):**
   - Terms: `t0 = (1, 20) = +2^20`, `t1 = (1, -10) = +2^-10`, `t2 = (-1, 20) = -2^20`.
   - Exact / `StickyAccI64`: `t0 + t1 + t2 = +2^-10` (`BF16` `0x3A80`).
   - `StickyAccI32` left-fold `(t0 + t1) + t2`: `stickyAccI32Merge((1, 20), (1, -10)) = ((1 << 28) + 1, -8) = +2^20 + 2^-8`; merging `(-1, 20)` yields `(1, -8) = +2^-8` (`BF16` **`0x3B80`**, **`4.0x` wrong**), whereas `(t0 + t2) + t1` yields `0x3A80`, breaking both `0`-flip accuracy and `Split-K`/wave order-independence.
2. **Positive-Only `FP32` `RNE` Bit Flip in `3` Merges (`0` Cancellation):**
   - Merging `3` positive `StickyAccI32` terms into an `FP32` output produces **`0x4B000001 != 0x4B000000`** (`1`-ULP `FP32` error with zero cancellation) because `29` bits of `StickyAccI32` provide only `5` guard bits above `24`-bit `FP32` (`29 - 24 = 5`), which is insufficient when two exponent alignments round-to-sticky before the final `RNE`.
3. **`INT4 x BF16` `16`-Octave `FP32`-Chunk Flip:**
   - Terms: `d0 = (28560, 16)`, `d1 = (28557, 0)`, `d2 = (-28560, 16)`.
   - Exact / `StickyAccI64`: `28,557.0` (`FP32` **`0x46DF1A00`**).
   - `StickyAccI32`: `28,556.0` (`FP32` **`0x46DF1800 != 0x46DF1A00`**).
4. **`8`-Octave `FP16` Sub-Block `FP32` Flip:**
   - Terms: `g0 = (2^25 + 1, 8)`, `g1 = (2^25 + 13, 0)`, `g2 = (-2^25, 8)` (separated by only `8` octaves).
   - Exact / `StickyAccI64`: `33,554,701` -> `FP32` **`0x4C000043`**.
   - `StickyAccI32`: `stickyAccI32Merge(g0, g1)` right-shifts `g1` by `4` (`stickyShr32(4, 2^25 + 13) = 2^21 + 1` at `exp2 = 4`), so `+ g2` yields `(16 + 2^21 + 1) * 2^4 = 33,554,704` -> `FP32` **`0x4C000044 != 0x4C000043`**.
5. **Multi-Step Sticky-Bit Carry Drift (`1 + 1 = 2` Without Cancellation):**
   - Merging `a = ((3 << 26) + 1, 0)` (from `(3, 26) + (1, -10)`) and `b = ((5 << 25) + 1, 0)` (from `(5, 25) + (1, -10)`) produces `sum = (11 << 25) + 2 < 2^29` (`shr_ovf = 0`), carrying the two sticky LSBs (`1 + 1`) into value bit `1` (`+2` vs true `2^-9` = **`1024x` tail inflation**; up to `8` bits of upward drift across `256` `K`-tiles).

### 3.3 Why `62`-Bit `StickyAccI64` Covers All Non-`FP32` Multi-Tile `K`-Merges

- `StickyAccI64` (`|acc| < 2^62`) provides **`54`** guard bits above `BF16` (`62 - 8`), **`51`** guard bits above `FP16` (`62 - 11`), and **`38`** guard bits above `FP32` (`62 - 24`, proved in `sticky_i64_dtype_matched_rne_exact`, `DirectMatrixCoreAndSuperacc.lean:1469`).
- Every non-`FP32` `16`-column sub-block product has magnitude `<= 52` bits (`< 2^53 << 2^62`), and `apply_int_post_scale_sticky_i64` multiplies `|acc| < 2^62` by `sig24 < 2^24` via `mul_u64_u32_to_u128` and shifts right by `24` with sticky-LSB preservation, staying strictly inside `(-2^62, 2^62)` with `0` `i128` accumulator state.

### 3.4 Why `FP32` Weights, Sub-`64` Companion GEMM & `FP32`-I/O `MoE` Require `126`-Bit `StickySuperAccI128`

- **`FP32` / `FP64` weight kernels (`*_fp32*`, `subfmt 13, 15, 17, 18, 24` paired with `3`-limb `24`-bit `BFP24` activations):** A single `16`-column sub-block Horner sum multiplies `4..5`-limb `FP32` weights (`<= 39` bits) by `24`-bit `BFP24` activations across `16` columns:
  $$\text{max sub-block magnitude} = 16 \times 2^{39} \times 2^{24} = 2^{67} > 2^{63} - 1$$
- **Sub-`64` companion-scaled GEMM (`raw_mc`, `comp_mc`, `csp_mc`):** Handles `subfmt 13/15/17` `FP32` tiles and `68..84`-bit per-`16`-column companion `sig24` scales (`> 2^63 - 1`) with an `R_STEP = 4` `<= 96`-VGPR LDS layout (while `N <= 4` decode already runs `1`-cycle `V_DOT` in `gemv_prequant_vdot.hpp`).
- **`FP32`-I/O `MoE` (`act_d`/`inter_d`/`out_d == F32`):** Accumulates `32`-bit `F32` intermediate/output projections without intermediate `FP32` rounding.
- Because `2^67..2^84` overflows signed `i64` in a **single** sub-block before any `K`-tile merge, these three isolated paths **must** use `StickySuperAccI128` (`126`-bit `2 x u64` sign-magnitude window, `102` guard bits above `FP32`, `sticky_lsb_superacc_rne_exact`), isolated in `sticky_int128_accumulator.hpp` + `gpu_amd/rdna4/common/fp32_u128_epilogue.hpp` so all `14` fast/non-`u128` RDNA 4 headers stay `100%` `u128`-free.

---

## 4. RDNA 4 (`gfx1201`) Hardware Performance Summary

### 4.1 Per-Instruction VALU, VGPR, DPP, and `Split-K` Memory Cost

| Metric | `StickyAccI32` (`8 B`) | `StickyAccI64` (`16 B`) | `StickySuperAccI128` (`32 B`) |
|---|---|---|---|
| **Live VGPRs per Accumulator** | `2` VGPRs (`acc`, `exp2`) | `3` VGPRs (`acc_lo`, `acc_hi`, `exp2`) | `5+` VGPRs (`lo_0`, `lo_1`, `hi_0`, `hi_1`, `exp2`, `sign`) |
| **Add / Shift Cost** | `1`-cycle `v_add_nc_u32` / `v_ashrrev_i32` | `2`-cycle `v_add_co_u32` + `v_add_co_ci_u32` / `v_ashrrev_i64` | Multi-word `add_u128_pair` / `sub_u128_pair` + `u128_sticky_shr_pair` |
| **Trailing-Zero Canonicalize** | `1`-word `ctz32` (`v_ffbl_b32`) | `2`-word `ctz64` (`2` × `v_ffbl_b32` + select) | `2`-word `ctz64` + `64`-bit cross-word shift |
| **Wave32 DPP Reduction** | `1` DPP op per butterfly step (`acc`, `exp2`) | `2` DPP ops for `acc` (`lo`, `hi`) + `1` for `exp2` | `4+` DPP ops (`hi_0/1`, `lo_0/1`, `exp2`, `sign`) |
| **`Split-K` Partial Record** | N/A (`0` `_i32` Split-K; uses `StickySplitKPartI64` `16 B`) | `StickySplitKPartI64` (`16 B`, `b128` load/store) | `StickySplitKPartU128` (`32 B`, `2 × b128` load/store) |

### 4.2 Why End-to-End Token Latency Differs by `< 0.5%` Between `StickyAccI32` and `StickyAccI64`

1. **Inner `K`-loops already run in `1`-cycle `i32` or `VOP3P`:** All `<= 64`-column inner dot products execute in `1`-cycle `i32` `v_dot4_i32_iu8` / `v_dot8_i32_iu4` (`N = 1`), `v_wmma_i32` / `v_swmmac_i32` (`N >= 4`), or `VOP3P` `v_dot2_f32_{bf16,f16}` / `v_wmma_f32_16x16x16_{bf16,f16}`.
2. **Merge runs once per `64`-column tile:** `sticky_acc_i64_merge` executes only once per `64`-column tile boundary, completely hidden behind `540.0 GB/s` GDDR6 weight streaming latency on `gfx1201`.
3. **Compact `16 B` `Split-K` footprint:** All non-`FP32` / non-companion `Split-K` paths use the single `16`-byte (`alignas(16)`, `b128`) `StickySplitKPartI64` record (`0` dead `_i32` Split-K helpers), halving `Split-K` global memory traffic compared to `StickySplitKPartU128` (`32 B`, `2 × b128`) and cutting register pressure (`<= 96` VGPRs, `0` spills).

---

## 5. Verification & Cross-Reference Index

- **Lean 4.35.0 Formal Suite (`proofs/README.md`):** `825` audited theorems (`806` `{propext, Classical.choice, Quot.sound}` + `19` zero-axiom) across `36` imported modules in `BitLock.lean` (`40` `.lean` files under `proofs/BitLock/` excluding `AxiomAudit.lean`), `Init`-only, `0` `sorryAx`:
  - `rdna4_sticky_acc_i32_no_overflow_and_single_final_rne_exact`: `proofs/BitLock/Rdna4VdotAndFloatTrees.lean:8617`
  - `noncontracted_pairwise_tree_schedule_deterministic_exact`: `proofs/BitLock/Rdna4VdotAndFloatTrees.lean:1120`
  - `sticky_i64_dtype_matched_rne_exact`: `proofs/BitLock/DirectMatrixCoreAndSuperacc.lean:1443`
  - `sticky_lsb_superacc_rne_exact`: `proofs/BitLock/DirectMatrixCoreAndSuperacc.lean:1807`
  - `vulkan_spec_const_dynamic_sizing_and_soa_exact`: `proofs/BitLock/VulkanPortableRuntime.lean:6132`
  - `vulkan_sticky_i64_and_u128_merge_no_overflow_exact`: `proofs/BitLock/VulkanPortableRuntime.lean:2406`
  - `raw_passthrough_bf16_fp16_pure_int_sticky_i64_bounds_and_i32_refutation`: `proofs/BitLock/IntegerMantissaReductionAndZeroTies.lean:1879`
  - `small_prod_61octave_exact_preaccum_no_overflow`: `proofs/BitLock/IntegerMantissaReductionAndZeroTies.lean:2008`
  - `fp16_span34_sticky_i64_presum_exact`: `proofs/BitLock/IntegerMantissaReductionAndZeroTies.lean:2082`
  - `standalone_true_64bit_rne_uvec2_core13_nonfin_and_order_independence_exact`: `proofs/BitLock/UniversalVulkanRuntimeComplexity.lean:7261`
  - `bf16_two_plane_coopmat_deep_win32_slow_rem_exact`: `proofs/BitLock/Bf16TwoPlanePrefillAndMoeCoopMat.lean:766`
  - `funnel_int8_clz_variable_residual_and_u8_block_tail_exact`: `proofs/BitLock/Rdna4SubformatsAndFunnel.lean:1661`
  - `rdna4_swar_packed_bf16_pair_unpack_exact`: `proofs/BitLock/Rdna4PackedFloatUnpack.lean:887`
  - `rdna4_swar_packed_fp16_pair_unpack_exact`: `proofs/BitLock/Rdna4PackedFloatUnpack.lean:1379`
- **Live Vulkan GLSL & Archived C++ / HIP Headers:** `gpu_vulkan/include/sticky_int{32,64}_accumulator.glsl`, `gpu_vulkan/next_gen/fp32/include/sticky_u128_uvec4.glsl`; archived reference headers (HIP backend retired in v0.6.0): `gpu_amd/include/sticky_int32_accumulator.hpp`, `gpu_amd/include/sticky_int64_accumulator.hpp`, `gpu_amd/include/sticky_int128_accumulator.hpp`, `gpu_amd/rdna4/common/fp32_u128_epilogue.hpp`.
- **Rust Format & C-ABI Constants:** `engine/src/next_gen_codec/binary_format.rs` (`FormatId`, `Buffer1Header`, `Buffer2Header`, `BUF1_FLAG_FITS_STICKY_I32`), `engine/src/next_gen_codec/safetensors_io.rs` (`lossless_dyadic_integer_v1`), and `engine/src/common/gpu_abi_layout.rs` (C-ABI backend/dtype constants, retired `AccuracyMode` compatibility stub, `compute_recip_u32`).

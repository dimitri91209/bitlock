# Clean-Slate AMD `gfx942`, `gfx950` & `gfx1250` Architecture Implementation Plan `[NOT STARTED]`

**Authors:** Dimitri Spencer (First Author), with Gemini Argon, Gemini Hydrogen, and Gemini Carbon (Co-Authors)

**Status:** `[NOT STARTED]` — Architecture & Verification Plan Only (`0` code written yet; grounded strictly in BitLock Phase 6.5 RDNA 4 `commit 90db153`, `109` audited Wave32 kernels, `0` `.lsi4` / `.safetensors` format fork, and `387` `#print axioms`-verified Lean `4.35.0` theorems).

---

## 1. Executive Summary & Mandatory Invariants `[NOT STARTED]`

This plan specifies the clean-slate design, module layout, mathematical equivalence proofs, compiler/ISA verification gates, Rust runtime integration, and legacy CDNA retirement required to port BitLock's complete Phase 6.5 RDNA 4 (`gfx1201` / `gfx1200`) zero-decompression kernel stack to three additional AMD GPU architectures:

1. **`gfx942` (AMD Instinct CDNA 3 — MI300X / MI300A / MI308X / MI325X):** Native Wave64 (`64` lanes), `512` ArchVGPR + `512` AccVGPR unified register file (`<= 256` addressable per wave via `.amdhsa_accum_offset`), `64 KB` Local Data Share (`LDS`), `v_mfma_*_16x16x{16,32}` and `v_smfmac_i32_16x16x64_i8` Matrix Cores, plus `1`-cycle integer `v_dot4c_i32_i8` / `v_dot8c_i32_i4` and `FP16` `v_dot2c_f32_f16` single-token decode.
2. **`gfx950` (AMD Instinct CDNA 4 — MI350X / MI355X):** Native Wave64 (`64` lanes), `160 KB` LDS, doubled-`K` Matrix Cores (`v_mfma_i32_16x16x64_i8`, `v_smfmac_i32_16x16x128_i8`, `v_mfma_f32_16x16x32_{bf16,f16}`), native `BF16` `v_dot2c_f32_bf16`, cross-lane `v_permlane16_swap_b32` / `v_permlane32_swap_b32`, transposed LDS loads (`ds_read_tr*`), and hardware block-scaled `v_mfma_scale_f32_16x16x128_f8f6f4` (gated strictly on Lean-proved lossless equivalence).
3. **`gfx1250` (AMD Next-Generation Unified Wave32 Architecture):** Empirically verified via stock `/usr/bin/clang++` (`23.1.5`, `--target=amdgcn-amd-amdhsa -mcpu=gfx1250`) as **strictly Wave32-only** (`.amdhsa_wavefront_size32 1`, `-mwavefrontsize64` rejected), introducing wide Wave32 Matrix Cores (`v_wmma_f32_16x16x32_{bf16,f16}`, `v_wmma_f32_16x16x4_f32`, `v_wmma_i32_16x16x64_iu8`, `v_swmmac_i32_16x16x128_iu8`, `v_wmma_scale{,16}_f32_16x16x128_f8f6f4`, `v_wmma_f32_32x16x128_f4`), direct global-to-LDS async DMA (`global_load_async_to_lds_b128` + `asyncmark` / `s_wait_asynccnt` and `tensor_load_to_lds` / `s_wait_tensorcnt`), and transposed loads (`ds_load_tr{4,6,8,16}_*`), while **dropping** RDNA 4's `fdot2*` and `*_w32_gfx12` `16x16x16` WMMA builtins.

### 1.1 Hard Architecture Gates (Zero Exceptions)

Every target (`gfx942`, `gfx950`, `gfx1250`) MUST satisfy all four BitLock hard gates measured strictly against unmodified `.safetensors` checkpoints (`0` `FP64` synthetic oracles, `0` BitLock-vs-BitLock self-comparisons, `0` teacher-forced evaluation):

1. **Zero Format Fork (`stored_bytes <= native_bytes`, `quantized_bytes < original_bytes`, `100%` Bit-Exact Weights):** One single quantized `.safetensors` checkpoint (`lsi4_desc` + `256`-byte-aligned `[16 x 64]` `lsi4_planes` + physical-tail `LPB7` `Plane-B`) executes natively across `gfx1200`, `gfx1201`, `gfx942`, `gfx950`, and `gfx1250` with **zero offline requantization** and **zero runtime weight repacking or bulk D2H downloads**.
2. **Strictly Faster on Target Silicon (`bitlock_tok_s > native_safetensors_tok_s` Eager & HIP-Graph):** Fast decode (`N <= 4`), prefill (`N > 4`), `4`-launch grouped `MoE`, `3`-pass `ExactFunnel`, and pure-integer `Conv1d`/`Conv2d`/`Conv3d` execute with `0` scratch unpacks, `0` host stream syncs, `0` `flat_*` global memory hazards, `0` `v_movrel`, `0` register spills, `0` True16 `.l`/`.h` sub-register ops, and `0` compiler-emitted division/reciprocal/rsq hazards (`v_rcp*`, `v_rsq*`, `v_div_*`, `buffer_gl0_inv`).
3. **Zero Token Flips & Zero Ties (`free_running_divergences == 0`):** All `7` standard `.safetensors` dtypes (`FP32`, `FP16`, `BF16`, `FP8 E4M3`, `W8A8 INT8`, `GPTQ INT4`, `NVFP4`), `64`-expert `OLMoE-1B-7B-0924-Instruct`, and the `27`-case multimodal (`Conv1d`/`2d`/`3d`) + diverse `2D`/`3D` `MoE` suite must achieve `0` free-running autoregressive greedy token flips and `0` tie excuses once target hardware is available.
4. **Define Once, Import Everywhere (`Core Rule 2`) & Narrowest Lean-Proved Accumulator (`Core Rules 13 & 14`):** Zero duplicated math or accumulator definitions across `gpu_amd/{include,rdna4,cdna3_4,gfx1250}/`, strict standalone `i32`/`i64`/`i128` accumulator header isolation, `100%` `u128`-free non-`FP32` headers, exact integer accumulation up to the single final IEEE-754 Round-to-Nearest-Even (`RNE`) output cast (`0` intra-step float rounding, `0` double rounding), and every new mathematical identity formally proved in `Init`-only Lean `4.35.0` (`0` `sorryAx`) **before** writing kernel code.

### 1.2 Target Dependency & Execution Architecture

```mermaid
flowchart TD
    S0["Shared ABI & Math: include/lsi4_gpu_abi.h + gpu_amd/include/*.hpp [COMPLETED]"]
    S1["Legacy CDNA Inventory & Retirement Plan (Scrap gpu_amd/cdna/*) [NOT STARTED]"]
    S2["Lean 4.35.0 Proof Extensions: proofs/LosslessSparseInt4/ [NOT STARTED]"]
    S3["CDNA 3/4 Modular Stack: gpu_amd/cdna3_4/ (gfx942 + gfx950) [NOT STARTED]"]
    S4["Next-Gen Wave32 Stack: gpu_amd/gfx1250/ (gfx1250) [NOT STARTED]"]
    S5["Multi-Arch ISA Audit Gate: gpu_amd/build_and_audit.py [NOT STARTED]"]
    S6["Thin Modular HIP Dispatch: engine/src/backends/hip/ + runtime/ [NOT STARTED]"]
    S7["Hardware Silicon Parity & Cold-L3 Benchmarks (When Hardware Available) [NOT STARTED]"]

    S0 --> S2
    S1 --> S3
    S2 --> S3
    S2 --> S4
    S3 --> S5
    S4 --> S5
    S5 --> S6
    S6 --> S7
```

---

## 2. Define Once, Import Everywhere: Unified `gpu_amd/` & `engine/` Layout `[NOT STARTED]`

To eliminate code duplication and retire the monolithic `gpu_amd/cdna/` legacy headers (`464 KB` across `7` monolithic files missing `subfmt 22..25`, `subfmt 19`, `LPB7` `ExactFunnel`, `1`-cycle `V_DOT` `N = 1` GEMV/MoE, `VOP3P` `BF16`/`FP16` fast paths, and `Conv1d`/`2d`/`3d`), all four AMD GPU targets share one canonical math/ABI core and mirror RDNA 4's isolated single-purpose folder hierarchy.

### 2.1 Canonical Architecture-Agnostic Core (`gpu_amd/include/`)

Every shared scalar, accumulator, bijection, orthogonal transform, outlier-strip, `ExactFunnel`, and Split-K primitive lives **once** in `gpu_amd/include/` and is imported unchanged by `gpu_amd/rdna4/`, `gpu_amd/cdna3_4/`, and `gpu_amd/gfx1250/`:

| Canonical Header (`gpu_amd/include/`) | Responsibilities & Permitted Includes | Required Clean-Slate Extensions for `gfx942` / `gfx950` / `gfx1250` |
| :--- | :--- | :--- |
| `common_types.hpp` | Freestanding `u32`/`i32`/`u64`/`i64`/`f32`/`f64`, vector aliases, `GPtr`/`CGPtr` (`address_space(1)`), `clz64_u64`/`ctz64_u64`, safe signed shifts, `0`-True16 `i16` packers, `_strict_barrier`, `opaque_u32_v`. Includes `../../include/lsi4_gpu_abi.h` only. | Extend packed vector typedef guard from `#if defined(__gfx1200__) \|\| defined(__gfx1201__)` to include `__gfx942__`, `__gfx950__`, and `__gfx1250__` (adding `bf16x8`, `bf16x16`, `f16x16`, `f32x2`, `f32x4`, `i32x16` as needed by `MFMA`/`WMMA`). Promote `divmod_u32_mul_hi` (currently in `rdna4/conv/conv_im2col_and_transpose.hpp`) into `common_types.hpp` so all targets share one Lean-proved branchless reciprocal `divmod`. |
| `sticky_int32_accumulator.hpp` | Standalone `i32` Horner combiners (`5` helpers) + `StickyAccI32` (`8 B`: `i32 acc`, `i32 exp2`). **Sole include:** `common_types.hpp`. **`0` `i64`/`i128` symbols.** | No width changes; imported directly by `cdna3_4` and `gfx1250` for `<= 64`-col inner dots, `WHT-64`, fixed-scale `W8A8`, and `OLMoE` `top_k <= 8` combine (`rdna4_sticky_acc_i32_no_overflow_and_single_final_rne_exact`). |
| `sticky_int64_accumulator.hpp` | Standalone `StickyAccI64` (`16 B`: `i64 acc`, `i32 exp2`) + `StickySplitKPartI64` (`16 B`, `alignas(16)`). **Sole include:** `common_types.hpp`. **`0` `i32`/`i128` symbols.** | No width changes; universal non-`FP32` cross-tile `K`-merge, `Split-K`, non-`FP32` `MoE`, and `ExactFunnel` (`Pass-1` & non-`FP32` `Pass-3`) accumulator across all `4` AMD target families. |
| `sticky_int128_accumulator.hpp` | Standalone `StickySuperAccI128` (`32 B`: `2 x u64`, `126`-bit sign-magnitude) + `StickySplitKPartU128` (`32 B`, `alignas(16)`). **Sole include:** `common_types.hpp`. **`0` `i32`/`i64` symbols.** | No width changes; strictly isolated to `FP32`/`FP64` weight kernels, sub-`64` companion-scaled GEMM (`raw_mc`/`comp_mc`/`csp_mc`), and `FP32`-I/O `MoE` on all targets. |
| `integer_float_bijections.hpp` | Pure-integer `f32_bits_to_bf16_rne_int`, `f32_bits_to_f16_rne_int`, `clz` octave recovery, `E2M1` in-register LUT (`0x66643210` / `0x62000000`), `FP8` LUT, and `subfmt 19`/`20`/`21`/`22`/`23`/`24`/`25` bitfield decoders. | Lift pure-`u32` + `__builtin_amdgcn_perm` `2x16`-bit guard-bit SWAR pair unpackers (`subfmt 22`/`21`/`16` `BF16` and `subfmt 23`/`19`/`20` `FP16`, plus `subfmt 19` `-91` bias recovery and `2^8`/`2^10` subnormal prescaling) from `rdna4/common/vop3p_float_unpack.hpp` into `integer_float_bijections.hpp` so `rdna4`, `cdna3_4`, and `gfx1250` share one single bit-exact unpack implementation (`0` duplicate SWAR math!). |
| `walsh_hadamard_integer.hpp` | Pure-`i32` `H_64` orthogonal butterfly (`< 2^21` on `18`-octave inputs). | Shared verbatim; wave-level lane exchange adapter stays in each target's `common/` header. |
| `inline_outlier_strip.hpp` | Flat `NAT_CSR` record unpackers (`Lsi4DyadicOutlierStrip32`, `Lsi4OutlierTileEntry`). | Shared verbatim; each target's `common/` header binds its coalesced half-wave (`Wave32`) or quarter-wave (`Wave64`) `NAT_CSR` gather. |
| `exact_funnel_bounds.hpp` | Upward-rounded Cauchy-Schwarz `RowEnvelope` checks, `LPB7` header/offset parsers, and `clz32` variable-width residual bit-stream extraction. | Shared verbatim across `rdna4`, `cdna3_4`, and `gfx1250` (`v_clz_i32_u32` on `gfx120x`/`gfx1250` and `v_ffbh_u32` on `gfx942`/`gfx950` both lower from standard `__builtin_clz`). |
| `splitk_epilogue_common.hpp` | Associative `StickySplitKPartI64` / `StickySplitKPartU128` merge helpers and single-step RNE output store templates. | Shared verbatim; eliminates duplicate Split-K epilogue logic across all targets. |

### 2.2 Target-Isolated Modular Folder Structure (`gpu_amd/cdna3_4/` & `gpu_amd/gfx1250/`)

Both new target trees mirror `gpu_amd/rdna4/` 1-to-1, with **zero** legacy v0.2 kernels (`legacy/` is intentionally omitted on clean-slate targets), strict separation of `BF16` vs `FP16` vs `FP32` entrypoints (`0` uber-kernels, `0` unused pointer/LUT arguments), and `u128` strictly confined to `common/fp32_u128_epilogue.hpp` and the explicit `FP32`/companion/`FP32`-I/O `MoE` files:

```text
gpu_amd/
├── include/                                  # [COMPLETED -> EXTENDED] Single-definition shared math & per-width accumulators
│   ├── common_types.hpp
│   ├── sticky_int32_accumulator.hpp          # Sole #include: common_types.hpp (0 i64/i128)
│   ├── sticky_int64_accumulator.hpp          # Sole #include: common_types.hpp (0 i32/i128)
│   ├── sticky_int128_accumulator.hpp         # Sole #include: common_types.hpp (0 i32/i64)
│   ├── integer_float_bijections.hpp          # Shared SWAR 2x16b unpackers + dyadic bijections
│   ├── walsh_hadamard_integer.hpp
│   ├── inline_outlier_strip.hpp
│   ├── exact_funnel_bounds.hpp
│   └── splitk_epilogue_common.hpp
├── rdna4/                                    # [COMPLETED] Existing 109-kernel RDNA 4 Wave32 stack (unchanged semantics)
├── cdna3_4/                                  # [NOT STARTED] Clean-slate Wave64 stack (gfx942 + gfx950)
│   ├── common/
│   │   ├── mfma_vdot_and_wave64_ops.hpp      # MFMA/SMFMAC/V_DOT + Wave64 DPP/permlane_swap + async LDS DMA (u128-free)
│   │   ├── float_tile_unpack.hpp             # Thin Wave64 adapter over gpu_amd/include/integer_float_bijections.hpp (u128-free)
│   │   ├── raw_act_loaders.hpp               # Burst b128 + async global-to-LDS activation loaders (u128-free)
│   │   ├── ieee754_chunk_epilogue.hpp        # #pragma clang fp contract(off) chunk trees + coalesced NAT_CSR (u128-free)
│   │   └── fp32_u128_epilogue.hpp            # ISOLATED u128 epilogue & Wave64 LDS reduction (FP32 / comp / FP32-MoE ONLY)
│   ├── gemv/
│   │   ├── gemv_bf16_fast.hpp                # gfx942 16x16x16bf16_1k MFMA / gfx950 v_dot2c_f32_bf16 & 16x16x32_bf16 (u128-free)
│   │   ├── gemv_fp16_fast.hpp                # gfx942 v_dot2c_f32_f16 / gfx950 16x16x32_f16 (u128-free)
│   │   ├── gemv_prequant_vdot.hpp            # 1-cycle v_dot4c_i32_i8 / v_dot8c_i32_i4 N=1 + MFMA N=2..4 (u128-free)
│   │   └── gemv_float_strict_fallback.hpp    # Cold StrictBitwise + FP32 StickySuperAccI128 decode
│   ├── gemm/
│   │   ├── gemm_direct_int_mc.hpp            # Direct/sparse/sub-64 companion MFMA/SMFMAC (i64 + isolated FP32/comp u128)
│   │   ├── gemm_bf16_fast_mc.hpp             # Dedicated BF16 MFMA prefill (16x16x16bf16_1k vs 16x16x32_bf16, u128-free)
│   │   ├── gemm_fp16_fast_mc.hpp             # Dedicated FP16 MFMA prefill (16x16x16f16 vs 16x16x32_f16, u128-free)
│   │   └── gemm_dyadic_strict_fallback.hpp   # Pure-integer StrictBitwise (i64) & FP32 (u128) MFMA GEMM
│   ├── moe/
│   │   ├── moe_bucket_and_swiglu_slice.hpp   # Self-resetting device bucketing + SwiGLU slicer (u128-free)
│   │   ├── moe_int_mc.hpp                    # Grouped integer/prequant MFMA/SMFMAC experts
│   │   ├── moe_bf16_fast_mc.hpp              # Dedicated fast BF16 MFMA experts (u128-free)
│   │   ├── moe_fp16_fast_mc.hpp              # Dedicated fast FP16 MFMA experts (u128-free)
│   │   ├── moe_dyadic_strict_fallback.hpp    # StrictBitwise/FP32 experts + StickyAccI32/u128 RNE combine
│   │   ├── moe_fp32_vdot.hpp                 # Dedicated N=1 4-Wave64 K-parallel FP32 V_DOT experts
│   │   └── moe_int_vdot.hpp                  # Dedicated N=1 4-Wave64 K-parallel integer V_DOT experts (u128-free)
│   ├── funnel/
│   │   ├── embed_gather.hpp                  # O(1) GPU compressed embedding gather (u128-free)
│   │   ├── funnel_pass1_vdot_mfma.hpp        # Pass-1 subfmt 7 N=1 V_DOT & N>1 MFMA Plane-A (u128-free)
│   │   ├── funnel_pass2_norm_mark.hpp        # Multi-WG self-resetting L2 norm + Wave64 ballot compaction (u128-free)
│   │   └── funnel_pass3_exact.hpp            # Coalesced K-parallel LPB7 Pass-3 (i64 non-FP32 + isolated FP32 u128)
│   ├── epilogue/
│   │   ├── activation_integer_slicer.hpp     # H_64 + INT8 / BFP16 / BFP24 Wave64 activation slicer (u128-free)
│   │   ├── dequant_and_scratch_unpack.hpp    # Opt-in dequantize=True unpackers + CSR patcher
│   │   └── splitk_integer_epilogue.hpp       # StickySplitKPartI64 (16 B) & StickySplitKPartU128 (32 B) reduction
│   └── conv/
│       └── conv_im2col_and_transpose.hpp     # 4 pure-integer Conv1d/2d/3d im2col & [32][33] LDS transpose (u128-free)
├── gfx1250/                                  # [NOT STARTED] Clean-slate Wave32 stack (gfx1250)
│   ├── common/
│   │   ├── wmma_vdot_and_async_ops.hpp       # Wide WMMA (16x16x{4,32,64,128}), V_DOT4/8, async LDS DMA, ds_load_tr* (u128-free)
│   │   ├── float_tile_unpack.hpp             # Thin Wave32 adapter over gpu_amd/include/integer_float_bijections.hpp (u128-free)
│   │   ├── raw_act_loaders.hpp               # Async global-to-LDS b128 + ds_load_tr* activation loaders (u128-free)
│   │   ├── ieee754_chunk_epilogue.hpp        # #pragma clang fp contract(off) chunk trees + coalesced NAT_CSR (u128-free)
│   │   └── fp32_u128_epilogue.hpp            # ISOLATED u128 epilogue & Wave32 LDS reduction (FP32 / comp / FP32-MoE ONLY)
│   ├── gemv/                                 # Mirrors rdna4/gemv/ (BF16/FP16 via 16x16x32 WMMA, prequant via V_DOT4/8)
│   ├── gemm/                                 # Mirrors rdna4/gemm/ (16x16x64 iu8, 16x16x128 sparse iu8 / scaled f8f6f4, 16x16x32 bf16/f16)
│   ├── moe/                                  # Mirrors rdna4/moe/ (4-launch grouped MoE + N=1 V_DOT / wide-WMMA)
│   ├── funnel/                               # Mirrors rdna4/funnel/ (Pass-1/2/3 LPB7 ExactFunnel + O(1) embed gather)
│   ├── epilogue/                             # Mirrors rdna4/epilogue/ (activation slicer, dequant, Split-K)
│   └── conv/                                 # Mirrors rdna4/conv/ (4 pure-integer Conv1d/2d/3d im2col & transpose kernels)
├── lsi4_rdna4_gfx120x.cpp                    # [COMPLETED] 109 RDNA 4 Wave32 kernels -> bin/gfx120{0,1}.hsaco
├── lsi4_cdna3_4_gfx942_gfx950.cpp            # [NOT STARTED] 99 CDNA 3/4 Wave64 kernels -> bin/gfx{942,950}.hsaco
└── lsi4_gfx1250.cpp                          # [NOT STARTED] 99 gfx1250 Wave32 kernels -> bin/gfx1250.hsaco
```

*Kernel Count Symmetry:* RDNA 4 exports `109` kernels (`99` active v0.3 kernels + `10` v0.2 reference kernels in `rdna4/legacy/legacy_v2_kernels.hpp`). Both `lsi4_cdna3_4_gfx942_gfx950.cpp` and `lsi4_gfx1250.cpp` export the **exact `99` active v0.3 kernels** using a single unified symbol naming scheme (e.g., `lsi4_v3_*` / `lsi4_gpu_*` or identical arch-neutral entrypoint names inside each target's `.hsaco` so `engine/src/backends/hip/kernel_launchers.rs` eliminates `if is_rdna4 { "lsi4_rdna4_..." } else { "lsi4_cdna_..." }` branching completely!).

---

## 3. Zero-Requantization `[16 x 64]` Tile-to-Hardware Lane Mapping `[NOT STARTED]`

BitLock stores every swizzled weight tile on disk in `.safetensors` (`<prefix>.lsi4_planes`) as a canonical `[16 rows x 64 cols]` Structure-of-Arrays (`SoA`) Wave32 tile (`LSI4_GPU_VA_SLICE_BYTES = 256 B` per `va` slice = `32` Wave32 lanes $\times$ `8` bytes):

- For Wave32 lane $\ell_{32} \in \{0..31\}$:
  - `row = l_32 & 15` ($\in \{0..15\}$)
  - `half = l_32 >> 4` ($\in \{0, 1\}$)
  - In `8`-bit / `de3` / `code14` subformats (`subfmt 7, 8, 19, 20, 21, 22, 23, 24, 25`), each `256`-byte `va` slice holds one `16`-column sub-block (`g in 0..3`): `half = 0` holds columns `16*g + [0..7]` (`8` elements) and `half = 1` holds columns `16*g + [8..15]` (`8` elements).
  - In `4`-bit dense (`subfmt 2, 14`) and `2:4` sparse (`subfmt 1`), one `256`-byte slice spans `32` dense columns (`half = 0` holds `[0..15]`, `half = 1` holds `[16..31]`) or all `64` `2:4`-compressed columns (`256 B` values + `64 B` `0x00ED9C84` quad selectors).

**Zero-Requantization Theorem (Exact Static Mapping Across All Four Targets):** Because all `4` targets share `M = 16` matrix rows and `K = 64` reduction columns per tile (`64` is an exact multiple of `16`, `32`, and `64` and pairs cleanly into `128`), **zero offline tile layout changes or `.lsi4` format forks are required**:

| Target | Wavefront Geometry (`lane` Decomposition) | How Canonical `[16 x 64]` Wave32 Slice Maps Onto Hardware Lanes (`0` Requantization) |
| :--- | :--- | :--- |
| **`gfx1200` / `gfx1201`** *(Baseline)* | Wave32: `row = lane & 15`, `half = lane >> 4` (`0..1`) | Native `1:1` load (`8 B/lane` per `256 B` slice). `4` sub-blocks `g = 0..3` $\to$ `4 x 16x16x16` WMMA or `2` halves merged via `v_permlanex16_b32` at `N = 1`. |
| **`gfx942`** *(CDNA 3 Wave64)* | Wave64: `row = lane & 15`, `grp = lane >> 4` (`0..3`) | **Integer `MFMA_i8` (`16x16x32`):** Each lane needs `8` bytes (`K_local = grp * 8 + [0..7]`) across `K = 32`. Notice `grp in {0,1}` maps directly to sub-block `g = 0` (`half = grp`), and `grp in {2,3}` maps directly to sub-block `g = 1` (`half = grp - 2`) — **identical contiguous `8`-byte address `slice_base[2 * (grp >> 1) + 0][ (grp & 1) * 16 + row ]` with `0` shuffle and `0` bank conflict!** Two chained `v_mfma_i32_16x16x32_i8` cover `g in {0,1}` and `g in {2,3}` (`K = 64`).<br>**`BF16` / `FP16` `MFMA` (`16x16x16`):** Each lane needs `4` `16`-bit elements (`K_local = grp * 4 + [0..3]`). Lane `grp` loads `4` packed `sm` bytes (`32` bits) + `4` `de3` nibbles from `slice[g][(grp >> 1) * 16 + row]` word `grp & 1`, runs `2` guard-bit SWAR `2x16`-bit unpacks (`0` LDS LUT, `0` cross-lane shuffle), and feeds `v_mfma_f32_16x16x16{bf16_1k,f16}` directly!<br>**`N = 1` Decode (`4` Wave64s = `256` threads/WG):** Each Wave64 processes `1` full `[16 x 64]` tile simultaneously (`grp = 0..3` maps to `g = 0..3`, each lane owns `8` or `16` columns via `v_dot4c_i32_i8` / `v_dot8c_i32_i4` / `v_dot2c_f32_f16`), reducing the `4` `grp` quadrants per row via `2`-step LDS/DPP reduction. |
| **`gfx950`** *(CDNA 4 Wave64)* | Wave64: `row = lane & 15`, `grp = lane >> 4` (`0..3`) | **Doubled-`K` `MFMA_i8` (`16x16x64`):** Each lane needs `16` bytes (`i32x4`, `K_local = grp * 16 + [0..15]`) — which is **literally `half = 0` (`8 B`) + `half = 1` (`8 B`) of sub-block `g = grp`!** Thus **one single `v_mfma_i32_16x16x64_i8`** consumes the entire `[16 x 64]` tile across `4` quadrants (`0` cross-lane shuffles!).<br>**Doubled-`K` `BF16` / `FP16` `MFMA` (`16x16x32`):** Each lane needs `8` `16`-bit elements (`K_local = grp * 8 + [0..7]`) — literally one full Wave32 lane's `8`-element SWAR unpack from `slice[g = 2*p + (grp >> 1)][(grp & 1) * 16 + row]`! Two `v_mfma_f32_16x16x32_{bf16,f16}` cover all `64` columns.<br>**Doubled-`K` `SMFMAC_i8` (`16x16x128`) & Scaled `16x16x128_f8f6f4`:** Pairs two consecutive `[16 x 64]` tiles along `K` (`tile_k` and `tile_k + 1`, with zero-padding on odd tail tiles) into one `K = 128` Matrix-Core instruction.<br>**`N = 1` Decode:** Uses `v_dot2c_f32_bf16` (new on `gfx950`), `v_dot2c_f32_f16`, `v_dot4c_i32_i8`, `v_dot8c_i32_i4`, plus **zero-LDS** `v_permlane16_swap_b32` + `v_permlane32_swap_b32` to fold all `4` `grp` quadrants of a Wave64 in `2` register instructions! |
| **`gfx1250`** *(Next-Gen Wave32)* | Wave32: `row = lane & 15`, `half = lane >> 4` (`0..1`) | **Identical Wave32 lane ownership to RDNA 4!**<br>**Quadrupled-`K` `WMMA_iu8` (`16x16x64`):** Each lane takes `i32x8` (`32` bytes = `4` sub-blocks `g = 0..3` $\times$ `8 B/lane` directly from the `4` Wave32 slices) — consuming an **entire `[16 x 64]` tile in ONE `v_wmma_i32_16x16x64_iu8` instruction** (4x wider than RDNA 4's `16x16x16`)!<br>**Doubled-`K` `BF16` / `FP16` `WMMA` (`16x16x32`):** Each lane takes `bf16x16` / `f16x16` (`16` elements = `2` sub-blocks $\times$ `8` SWAR-unpacked elements/lane) — **2** WMMAs cover `[16 x 64]`.<br>**`2:4` Sparse `INT4` (`16x16x64_iu4`) & `INT8` (`16x16x128_iu8`):** `v_swmmac_i32_16x16x64_iu4_w32` maps `1:1` identically to RDNA 4; `v_swmmac_i32_16x16x128_iu8` pairs two `[16 x 64]` sparse `INT8` tiles.<br>**`N = 1` Decode:** Integer/prequant/Funnel `Pass-1` uses `1`-cycle `v_dot4_i32_iu8` / `v_dot8_i32_iu4` + `v_permlanex16_b32` (or `v_permlane16_swap_b32`) identically to RDNA 4; `BF16`/`FP16` fast decode uses **`2`-instruction `v_wmma_f32_16x16x32_{bf16,f16}`** per `[16 x 64]` tile (since `gfx1250` drops `fdot2*`). |

### 3.1 Unsigned Byte Handling on Signed-Only CDNA Matrix Cores (`gfx942` / `gfx950`)

Unlike RDNA 4 and `gfx1250` (`v_wmma_i32_*_iu8` with independent `neg_lo` signed/unsigned flags per operand), CDNA 3/4 `v_mfma_i32_*_i8` and `v_smfmac_i32_*_i8` interpret both `A` and `B` operands as signed `i8 in [-128, +127]`. BitLock preserves exact `0`-ULP unsigned byte contraction via the Lean-verified identity already used in Phase 3C:
- For any unsigned byte $u \in [0, 255]$: $u = 2 \cdot \lfloor u / 2 \rfloor + (u \bmod 2)$ where $u_{\text{hi}} = (u \gg 1) \mathbin{\&} \text{0x7F} \in [0, 127]$ and $u_{\text{lo}} = u \mathbin{\&} \text{0x01} \in \{0, 1\}$ are strictly non-negative signed `i8` values:
  $$\langle a, u \rangle = 2 \cdot \mathrm{MFMA}_{i8}(a, u_{\text{hi}}) + \mathrm{MFMA}_{i8}(a, u_{\text{lo}})$$
- **Optimization for `N = 1` (`v_dot4c_i32_i8` / `v_dot4_u32_u8`) and Unsigned `INT4`/`UINT4`:** For `UINT4` (`[0, 15]`), every nibble already fits inside non-negative `i8` (`[0, 15] \subset [-128, 127]`) so **zero split** is required! For unsigned-by-unsigned `8`-bit dots at `N = 1`, `__builtin_amdgcn_udot4` (`v_dot4_u32_u8`) executes in `1` instruction; only mixed signed-by-unsigned `8`-bit `MFMA` requires the exact `2 * hi + lo` split (or offset-hoisting `u - 128` using precomputed offline `W_SUM` / `x_sum`, which requires a `Core Rule 13` Lean 4 proof before adoption!).

---

## 4. Per-Target Hardware Design & Empirically Verified ISA Specifications `[NOT STARTED]`

All builtins and emitted ISA mnemonics below were **empirically verified** against stock `/usr/bin/clang++` (`clang version 23.1.5`, `--target=amdgcn-amd-amdhsa -O3 -nogpulib -Xclang -target-feature -Xclang -real-true16`) using `__has_builtin` across all `835` AMDGCN builtins and bounded `-S -o -` assembly emission probes (`0` files written).

### 4.1 `gfx942` (AMD Instinct CDNA 3 — MI300X / MI300A / MI308X / MI325X)

| Hardware / Compiler Property | Verified Specification (`clang++ 23.1.5 -mcpu=gfx942`) |
| :--- | :--- |
| **Wavefront & WG Geometry** | Wave64 (`.wavefront_size: 64`). Fast decode / MoE / Funnel workgroup = **`256` threads = `4` Wave64s** (`4` parallel `K`-tiles per WG). |
| **Register File & LDS** | `512` ArchVGPR + `512` AccVGPR per SIMD (`<= 256` addressable per wave, `.amdhsa_accum_offset` split); **`64 KB` LDS** per CU. Target budget: `<= 96` ArchVGPR (+ AGPR staging where beneficial, total `<= 128` for `>= 4` waves/SIMD occupancy), `0` VGPR/SGPR spills. |
| **Verified Matrix-Core Builtins** | `__builtin_amdgcn_mfma_i32_16x16x32_i8`, `__builtin_amdgcn_smfmac_i32_16x16x64_i8`, `__builtin_amdgcn_mfma_f32_16x16x16bf16_1k`, `__builtin_amdgcn_mfma_f32_16x16x16f16`, `__builtin_amdgcn_mfma_f32_16x16x4f32`, `__builtin_amdgcn_mfma_f32_16x16x32_{fp8,bf8}_{fp8,bf8}`, `__builtin_amdgcn_smfmac_f32_16x16x{32_{bf16,f16},64_{fp8,bf8}}`. |
| **Verified `N = 1` Dot & Scalar Ops** | `__builtin_amdgcn_sdot4` (`v_dot4c_i32_i8_e32`), `__builtin_amdgcn_udot4`, `__builtin_amdgcn_sdot8` (`v_dot8c_i32_i4_e32`), `__builtin_amdgcn_udot8`, `__builtin_amdgcn_fdot2` (`v_dot2c_f32_f16_e32`), `__builtin_clz` (`v_ffbh_u32_e32`), `__builtin_amdgcn_perm` (`v_perm_b32`), `__builtin_amdgcn_ldexpf` (`v_ldexp_f32`), `__builtin_amdgcn_ballot_w64`. |
| **Verified Async DMA & Shuffle Constraints** | `__builtin_amdgcn_global_load_async_lds` / `load_async_to_lds` + `__builtin_amdgcn_asyncmark` / `__builtin_amdgcn_wait_asyncmark`. **Critical Absence (Verified):** `gfx942` has **NO `fdot2_f32_bf16`**, **NO `permlane16_swap` / `permlane32_swap` / `permlanex16`**, and **NO `ds_read_tr*`**. |
| **Default `DISABLE_FP4` Policy** | `DISABLE_FP4 = 1` (no native `FP4` Matrix Core; input `NVFP4` `.safetensors` checkpoints still execute at `0`-ULP via `subfmt 8` / in-register `E2M1` LUT `0x66643210`/`0x62000000` into `v_dot4c_i32_i8` / `v_mfma_i32_16x16x32_i8`). |

**Exact Kernel Architecture on `gfx942`:**
1. **`BF16` Fast Paths (`gemv_bf16_fast.hpp`, `gemm_bf16_fast_mc.hpp`, `moe_bf16_fast_mc.hpp`):** Because `gfx942` lacks `v_dot2c_f32_bf16`, BOTH `N = 1` decode and `N >= 2` prefill unpack `subfmt 22`/`21`/`16` via shared `2x16`-bit guard-bit SWAR into `bf16x4` (`2` VGPRs/lane) feeding **`v_mfma_f32_16x16x16bf16_1k`** (with `N = 1` using `4` Wave64s across `K` and `1` MFMA per `16`-col sub-block, accumulating into AccVGPRs to keep ArchVGPR pressure `<= 96`), plus `#pragma clang fp contract(off)` coalesced quarter-wave (`16`-lane) `NAT_CSR` residual accumulation.
2. **`FP16` Fast Paths (`gemv_fp16_fast.hpp`, `gemm_fp16_fast_mc.hpp`, `moe_fp16_fast_mc.hpp`):** `N = 1` benchmarks `1`-cycle `v_dot2c_f32_f16` vs `v_mfma_f32_16x16x16f16` (guarded by the same compile-time switch `LSI4_CDNA_GEMV_FP16_N1_USE_FDOT2` that caught the RDNA 4 spill trap); `N >= 2` and `MoE` run `v_mfma_f32_16x16x16f16`.
3. **Pre-Quantized & Pure-Integer Paths (`NVFP4`, `FP8`, `W8A8 INT8`, `GPTQ INT4`, `FP32`):**
   - `N = 1` decode runs `4` Wave64s (`256` threads/WG) with `1`-cycle `v_dot4c_i32_i8` / `v_dot8c_i32_i4`, reducing the `4` Wave64 `grp` quadrants (`row + 0/16/32/48`) via `2`-step bank-conflict-free LDS staging (avoiding `ds_bpermute` serialization), followed by exact non-contracted `#pragma clang fp contract(off)` chunk trees (`b64_seq4_alltree` / `b64_256_w8_tree`) matching RDNA 4 bit-for-bit!
   - `N >= 2` prefill runs `v_mfma_i32_16x16x32_i8` (`2` chained per `[16 x 64]` tile) and `v_smfmac_i32_16x16x64_i8` (`1` per `2:4` sparse `[16 x 64]` tile), double-buffered through `64 KB` LDS via `global_load_async_lds` + `asyncmark`/`wait_asyncmark`.
4. **`ExactFunnel` (`Pass-1`/`Pass-2`/`Pass-3` `LPB7`), `4`-Launch `MoE`, `Split-K`, and `Conv1d`/`2d`/`3d`:**
   - `Pass-1`: `4`-Wave64 `v_dot4c_i32_i8` at `N = 1`, `v_mfma_i32_16x16x32_i8` at `N > 1`, `StickyAccI64`.
   - `Pass-2`: Multi-WG self-resetting atomic counter (`0` `hipMemsetAsync` in HIP Graphs) + `__builtin_amdgcn_ballot_w64` (`__builtin_popcountll` wave compaction).
   - `Pass-3` (`LPB7`): `256`-thread (`4`-Wave64) workgroup per surviving row, `100%` coalesced `u32` PCIe burst reads from `HipMappedHostBuffer`, `6`-step Wave64 DPP/LDS prefix scan of variable bit widths, `StickyAccI64` (`BF16`/`FP16`/`FP8`) or isolated `StickySuperAccI128` (`FP32`).
   - `MoE`: Full `4`-launch device-pointer grouped pipeline (`bucket+slice` $\to$ fused `gate+up+SwiGLU` $\to$ `grouped_down` $\to$ `StickyAccI32` `moe_combine_rne` / `StickySuperAccI128` `moe_combine_fp32_rne`), including dedicated `N = 1` `4`-Wave64 `V_DOT` `moe_fp32_vdot.hpp` and `moe_int_vdot.hpp`.
   - `Conv1d`/`2d`/`3d`: Identical `4` pure-integer zero-float kernels (`conv3d_im2col_{b16,b32}` using `divmod_u32_mul_hi`, and `conv_nhwc_to_nchw_{b16,b32}` using `[32][33]` LDS transpose; `4` Wave64s/WG with `2` `32`-column spatial rows per Wave64).

### 4.2 `gfx950` (AMD Instinct CDNA 4 — MI350X / MI355X)

`gfx950` compiles from the **same modular `gpu_amd/cdna3_4/` source tree** using clean `#if defined(__gfx950__)` specialization strictly inside `cdna3_4/common/mfma_vdot_and_wave64_ops.hpp` (zero duplicated kernel files!):

| Hardware / Compiler Delta vs. `gfx942` | Verified Specification (`clang++ 23.1.5 -mcpu=gfx950`) & BitLock Exploitation |
| :--- | :--- |
| **`160 KB` LDS (`2.5x` `gfx942`)** | Enables triple-buffered async `global_load_async_lds` activation + weight tile streaming in GEMM/MoE prefill and larger resident `SwiGLU` / `Split-K` scratchpad tiles without reducing wave occupancy. |
| **Doubled-`K` Integer & Float `MFMA`/`SMFMAC`** | Verified emitted mnemonics:<br>- `v_mfma_i32_16x16x64_i8` (`1` instruction per `[16 x 64]` tile — `2x` `gfx942`)<br>- `v_smfmac_i32_16x16x128_i8` (`1` instruction per `2` adjacent `[16 x 64]` `2:4` sparse tiles — `2x` `gfx942`)<br>- `v_mfma_f32_16x16x32_bf16` & `v_mfma_f32_16x16x32_f16` (`2` instructions per `[16 x 64]` tile — `2x` `gfx942`)<br>- `v_smfmac_f32_16x16x64_{bf16,f16}` & `v_smfmac_f32_16x16x128_{fp8,bf8}` |
| **Native `BF16` `V_DOT` + Zero-LDS `permlane_swap`** | Verified emitted mnemonics: `v_dot2c_f32_bf16_e32` (`__builtin_amdgcn_fdot2_f32_bf16`), `v_permlane16_swap_b32_e32` (`__builtin_amdgcn_permlane16_swap`), and `v_permlane32_swap_b32` (`__builtin_amdgcn_permlane32_swap`). Unlocks **`0`-LDS intra-Wave64 quadrant reduction** across `grp = 0..3` for `N = 1` `BF16`/`FP16`/prequant/`ExactFunnel` `Pass-1` decode! |
| **Transposed LDS Reads (`ds_read_tr*`)** | Verified builtins: `__builtin_amdgcn_ds_read_tr16_b64_v4{bf16,f16,i16}`, `__builtin_amdgcn_ds_read_tr8_b64_v2i32`, `__builtin_amdgcn_ds_read_tr4_b64_v2i32`, `__builtin_amdgcn_ds_read_tr6_b96_v3i32` — eliminates LDS bank conflicts when feeding transposed `B`-matrix activations into doubled-`K` MFMAs. |
| **Hardware Block-Scaled `v_mfma_scale_f32_16x16x128_f8f6f4`** | Verified emitted mnemonic: `v_mfma_scale_f32_16x16x128_f8f6f4 v[10:13], v[10:13], v[0:3], v[14:17], v4, v5 op_sel_hi:[0,0,0] cbsz:4 blgp:4` (`cbsz/blgp`: `0` = `FP8 E4M3`, `1` = `BF8 E5M2`, `4` = `FP4 E2M1`).<br>**Strict Lossless Equivalence Gate (`Core Rule 13`):** Hardware `mfma_scale` applies `E8M0` (pure power-of-two) scales per `32`-element block (`MXFP4` / `MXFP8`), whereas `NVFP4` checkpoints store `UE4M3` (`4`-bit exponent + `3`-bit mantissa) scales per `16`-element block (`BLK16`). Therefore:<br>1. **Pure power-of-two `E8M0` / unscaled `FP8` (`E4M3`/`E5M2`) & `MXFP4` blocks** (where `32`-element scale blocks have zero mantissa bits and activation scales are power-of-two): dispatch `v_mfma_scale_f32_16x16x128_f8f6f4` **only after** a `Core Rule 13` Lean 4 proof certifies zero-ULP / zero-flip equivalence with the native reduction tree.<br>2. **`NVFP4` (`E2M1 + UE4M3` `BLK16`) & non-power-of-two companion-scaled `FP8`:** Default strictly to the bit-exact pure-integer `v_dot4c_i32_i8` / `v_mfma_i32_16x16x64_i8` + exact `UE4M3` integer scale path (`0` rounding error, `0` greedy flips) — never silently drop `UE4M3` mantissa bits or coerce `BLK16` scales to `BLK32`! |
| **Default `DISABLE_FP4` Policy** | `DISABLE_FP4 = 0` (`hardware_specs.rs::arch_has_native_fp4_tensor_cores("gfx950") == true`). |

### 4.3 `gfx1250` (AMD Next-Generation Unified Wave32 Architecture)

Every statement below distinguishes strictly between **empirically verified Clang `23.1.5` compiler behavior** and **unverified hardware/runtime parameters** that must not be assumed until silicon and ROCm driver packages are available.

#### A. Empirically Verified Builtins & Emitted ISA (`clang++ 23.1.5 -mcpu=gfx1250 -Xclang -target-feature -Xclang -real-true16`)

| Category | Verified Builtins (`__has_builtin == 1`) & Emitted ISA Mnemonics | Architectural Consequence for `gpu_amd/gfx1250/` |
| :--- | :--- | :--- |
| **Wavefront & ABI** | Strictly Wave32-only (`.amdhsa_wavefront_size32 1`; `-mwavefrontsize64` fails with `error: option '+wavefrontsize64' cannot be specified on this target`). Accepts `-Xclang -target-feature -Xclang -real-true16`. | `100%` identical `32`-lane Wave32 tile ownership (`row = lane & 15`, `half = lane >> 4`) as RDNA 4 (`8` Wave32s = `256` threads/WG). |
| **Wide Dense `WMMA`** | - `v_wmma_f32_16x16x32_bf16` (`__builtin_amdgcn_wmma_f32_16x16x32_bf16`, `bf16x16` = `8` VGPRs/lane)<br>- `v_wmma_f32_16x16x32_f16` (`__builtin_amdgcn_wmma_f32_16x16x32_f16`, `f16x16` = `8` VGPRs/lane)<br>- `v_wmma_f32_16x16x4_f32` (`__builtin_amdgcn_wmma_f32_16x16x4_f32`, `f32x2` = `2` VGPRs/lane)<br>- `v_wmma_i32_16x16x64_iu8` (`__builtin_amdgcn_wmma_i32_16x16x64_iu8`, `i32x8` = `8` VGPRs/lane, independent signed/unsigned flags)<br>- `v_wmma_f32_16x16x{64,128}_{fp8,bf8}_{fp8,bf8}`, `v_wmma_f32_16x16x128_f8f6f4`, `v_wmma_f32_32x16x128_f4` | - **Single-instruction `[16 x 64]` integer tile:** `v_wmma_i32_16x16x64_iu8` contracts all `64` columns in `1` op (`4x` K-depth of RDNA 4)!<br>- **2-instruction `[16 x 64]` `BF16`/`FP16` tile:** `v_wmma_f32_16x16x32_{bf16,f16}` contracts `32` columns in `1` op (`2x` RDNA 4).<br>- **Native `FP32` WMMA (`16x16x4_f32`):** Unlocks direct `subfmt 24` `FP32` SWAR-unpacked Matrix-Core fast path (after Lean 4 verification) alongside `StickySuperAccI128` `StrictBitwise` exact fallback! |
| **Hardware Micro-Scaled `WMMA`** | - `v_wmma_scale_f32_16x16x128_f8f6f4` (`__builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4`, `32`-elem scale blocks)<br>- **`__builtin_amdgcn_wmma_scale16_f32_16x16x128_f8f6f4`** & **`__builtin_amdgcn_wmma_scale16_f32_32x16x128_f4`** (`16`-element scale blocks!) | **`scale16` matches `NVFP4` `BLK16` granularity (`16` elements/scale)!** Must still verify scale format (`E8M0` vs `UE4M3`) and rounding semantics via Clang/ISA spec + Lean 4 theorem before enabling over pure-integer `v_dot8`/`v_wmma_i32_16x16x64_iu8`. |
| **Sparse `SWMMAC`** | - `v_swmmac_i32_16x16x128_iu8` (`__builtin_amdgcn_swmmac_i32_16x16x128_iu8`)<br>- `v_swmmac_i32_16x16x64_iu4_w32`, `v_swmmac_i32_16x16x32_iu{4,8}_w32` (retained from RDNA 4!)<br>- `v_swmmac_f32_16x16x64_{bf16,f16}`, `v_swmmac_f32_16x16x128_{fp8,bf8}` | `T1` `2:4` sparse `INT4` (`subfmt 1`) maps identically to RDNA 4 (`v_swmmac_i32_16x16x64_iu4_w32`), while `T3`/`T4` `2:4` sparse `INT8` (`subfmt 5`) doubles K-depth to `128` (`2` paired `[16 x 64]` tiles). |
| **`N = 1` Dot, Permute & Bitops** | - `v_dot4_i32_iu8` (`__builtin_amdgcn_sudot4`), `v_dot8_i32_iu4` (`__builtin_amdgcn_sudot8`), `udot4`, `udot8`<br>- `v_clz_i32_u32` (`__builtin_clz`), `v_perm_b32` (`__builtin_amdgcn_perm`), `v_ldexp_f32`<br>- `v_permlanex16_b32` (`__builtin_amdgcn_permlanex16`), `v_permlane16_swap_b32` (`__builtin_amdgcn_permlane16_swap`), `permlane_{bcast,up,down,xor}`<br>- `bitop3_b32`, `ashr_pk_{i8,u8}_i32`, `perm_pk16_b{4,6,8}_u4`, `ballot_w32` | `N = 1` integer/prequant/`ExactFunnel` `Pass-1`/`MoE` `V_DOT` kernels port almost verbatim from RDNA 4 (`v_dot4_i32_iu8` + `v_dot8_i32_iu4` + `v_permlanex16_b32`). `bitop3_b32` further compresses `VOP3P` SWAR `subfmt 22`/`23` unpack sequences from `3` to `2` instructions! |
| **Async Global-to-LDS DMA, Tensor Copy & Transpose Loads** | - `global_load_async_to_lds_b{8,32,64,128}` + `cluster_load_async_to_lds_b{8,32,64,128}` + `global_store_async_from_lds_b{8,32,64,128}`<br>- `__builtin_amdgcn_asyncmark`, `__builtin_amdgcn_wait_asyncmark` $\to$ `s_wait_asynccnt 0x0`, `__builtin_amdgcn_s_wait_asynccnt`<br>- `__builtin_amdgcn_tensor_load_to_lds`, `__builtin_amdgcn_tensor_store_from_lds`, `__builtin_amdgcn_s_wait_tensorcnt`, `__builtin_amdgcn_s_cluster_barrier`<br>- `ds_load_tr16_b128` (`v8{bf16,f16,i16}`), `ds_load_tr8_b64`, `ds_load_tr6_b96`, `ds_load_tr4_b64`, plus `global_load_tr{4,6,8,16}_*` | Replaces synchronous `global_load_b128 -> VGPR -> ds_store_b128` activation/weight staging in prefill GEMM and grouped `MoE` with **zero-VGPR-bypass direct Global-to-LDS DMA**, guarded strictly by `asyncmark` / `s_wait_asynccnt` (and `ds_load_tr*` for zero-bank-conflict `B`-operand transpose). |
| **EMPIRICALLY DROPPED vs. RDNA 4 (`__has_builtin == 0`)** | - **ALL `fdot2*` dropped:** `fdot2`, `fdot2_f32_bf16`, `fdot2_f16_f16`, `fdot2_bf16_bf16`, `dot4_f32_{fp8,bf8}` are **absent**.<br>- **ALL `*_w32_gfx12` `16x16x16` WMMA & dense `16x16x32_iu4` dropped:** `wmma_*_16x16x16_*_w32_gfx12` and `wmma_i32_16x16x32_iu4_w32_gfx12` are **absent**. | 1. `BF16`/`FP16` `N = 1` fast decode **must** use `v_wmma_f32_16x16x32_{bf16,f16}` (`2` ops per `[16 x 64]` tile, `0` `fdot2` calls).<br>2. Dense `INT4` (`subfmt 2`/`14`) at `N >= 4` unpacks nibbles in registers via `perm_pk16_b4_u4` / `v_perm_b32` into `i8` feeding single-instruction `v_wmma_i32_16x16x64_iu8` (while `N = 1` keeps `1`-cycle `v_dot8_i32_iu4` and `T1` sparse keeps `v_swmmac_i32_16x16x64_iu4_w32`). |

#### B. Explicitly Marked Unverified `gfx1250` Hardware & Runtime Gaps (DO NOT GUESS)

The following `gfx1250` properties **cannot** be inferred from Clang `23.1.5` static probes alone and are explicitly marked **UNVERIFIED — REQUIRES SILICON / OFFICIAL ISA MANUAL + ROCM RUNTIME** before final tuning:

1. **Physical Hardware Capacities:** Exact CU/WGP count, per-WGP L0 Instruction Cache size (provisional audit cap: `<= 32,768 B` matching RDNA 4 until confirmed), physical LDS capacity per CU/WGP (provisional kernel LDS cap: `<= 64 KB` total / `<= 8 KB` decode until confirmed), total VGPR file size per SIMD, and `COMPUTE_PGM_RSRC1` VGPR allocation granularity (must be verified directly from compiled `gfx1250.hsaco` `.kd` ELF descriptors in `build_and_audit.py`).
2. **Exact Cycle Latencies & Co-Execution Hazards:** Exact issue rates of `v_wmma_i32_16x16x64_iu8`, `v_wmma_f32_16x16x32_{bf16,f16}`, `v_wmma_scale16_f32_16x16x128_f8f6f4`, `v_dot4_i32_iu8`, and `VALU`/`WMMA` co-execution rules (`sched_barrier` placement) cannot be assumed without silicon profiling.
3. **Exact `wmma_scale16` Scale Format & Bit-Level Rounding:** Clang `23.1.5` confirms `__builtin_amdgcn_wmma_scale16_f32_16x16x128_f8f6f4` exists and accepts `14` arguments (`fmt_a`, `a`, `fmt_b`, `b`, ..., `scale_a`, `scale_b`, ...), but the exact bit layout of `scale_a`/`scale_b` (`UE4M3` vs `E8M0` vs `E5M3`), subnormal handling, and `FP32` accumulation tree order inside `v_wmma_scale16` are **UNVERIFIED** — therefore `gfx1250` Phase 1 **must** default `NVFP4`/`FP8` to bit-exact integer `v_dot4`/`v_dot8`/`v_wmma_i32_16x16x64_iu8` until the scale-format spec is confirmed and formally proved in Lean 4!
4. **ROCm Runtime & `hipBLASLt` Library Availability:** The local ROCm SDK (`rocm 10.2.0a` in the host read-only environment) ships `hipblaslt` kernels **only for `gfx1201`** (empirically checked — `0` `gfx942`/`gfx950`/`gfx1250` `hipblaslt` libraries installed locally). End-to-end `Passthrough` and native-vs-BitLock silicon benchmarks on `gfx942`, `gfx950`, and `gfx1250` require target-matched ROCm runtime + `hipBLASLt` packages on live hardware.
5. **True16 Sub-Register Policy on `gfx1250`:** Even though `-Xclang -target-feature -Xclang -real-true16` is accepted by Clang `23.1.5` for `gfx1250`, `build_and_audit.py` **must** enforce the same strict `\bv\d+\.l\b` / `\bv\d+\.h\b == 0` regex gate on `gfx1250.hsaco` (allowing full-`32`-bit-VGPR `VOP3P` packed `2x16`-bit ops and `v_wmma_*` while banning True16 sub-register aliasing and `v_rcp*`/`v_rsq*`/`v_div_*`/`buffer_gl0_inv`).

---

## 5. `Core Rule 14` Accumulator Widths & Mandatory Lean `4.35.0` Proof Extensions (`Core Rule 13`) `[NOT STARTED]`

### 5.1 Cross-Architecture `Core Rule 14` Accumulator Matrix

All `3` new targets enforce the **exact same 3-tier narrowest-width exact integer accumulator law** certified in `proofs/ACCUMULATOR_WIDTH_REFERENCE.md` (`0` intra-step float/`BF16` rounding, `0` `exact -> FP32 -> BF16` double rounding, single final IEEE-754 RNE cast):

| Execution Path | Inner Dot / Matrix-Core Op (`gfx942` / `gfx950` / `gfx1250`) | Cross-Tile / `Split-K` / Combine Accumulator | Isolated Header |
| :--- | :--- | :--- | :--- |
| **Fast `BF16` / `FP16` (`subfmt 22/21/23/19/16`)** | `gfx942`: `v_mfma_f32_16x16x16{bf16_1k,f16}` / `v_dot2c_f32_f16`<br>`gfx950`: `v_mfma_f32_16x16x32_{bf16,f16}` / `v_dot2c_f32_{bf16,f16}`<br>`gfx1250`: `v_wmma_f32_16x16x32_{bf16,f16}` | Hardware `FP32` (`Split-K`: `16 B` `StickySplitKPartI64`; `MoE` combine: `StickyAccI32`) | `sticky_int32_accumulator.hpp` + `sticky_int64_accumulator.hpp` (`0` `u128`) |
| **Bounded-Span `i32` Combine, `WHT-64`, Horner, Fixed-Scale `W8A8`** | `i32` `V_DOT` / `MFMA` / `WMMA` / integer butterfly (`< 2^29`) | **`StickyAccI32`** (`8 B`, `2` VGPRs; `OLMoE` `top_k <= 8` combine, `WHT-64 < 2^21`, fixed-scale `W8A8`) | `sticky_int32_accumulator.hpp` (`0` `i64`/`i128`) |
| **Pre-Quantized `N <= 4` (`NVFP4`, `INT8`, `FP8`, `GPTQ`)** | `gfx942`/`gfx950`: `1`-cycle `v_dot4c_i32_i8` / `v_dot8c_i32_i4`<br>`gfx1250`: `1`-cycle `v_dot4_i32_iu8` / `v_dot8_i32_iu4` + `permlanex16` | Non-contracted `#pragma clang fp contract(off)` `FP32` chunk trees + **`StickyAccI64`** (`FP8` `subfmt 25`, `.g_idx` `GPTQ`) | `sticky_int64_accumulator.hpp` (`0` `u128`) |
| **Unscaled / Per-Row-Scaled Non-`FP32` `GEMM`, `MoE`, `StrictBitwise`, `ExactFunnel` (`Pass-1` & Non-`FP32` `Pass-3`)** | `gfx942`: `v_mfma_i32_16x16x32_i8`, `v_smfmac_i32_16x16x64_i8`<br>`gfx950`: `v_mfma_i32_16x16x64_i8`, `v_smfmac_i32_16x16x128_i8`<br>`gfx1250`: `v_wmma_i32_16x16x64_iu8`, `v_swmmac_i32_16x16x{64_iu4,128_iu8}` | **`StickyAccI64`** / **`StickySplitKPartI64`** (`16 B`, `62`-bit window, `54`/`51`/`38` guard bits above `BF16`/`FP16`/`FP32`) | `sticky_int64_accumulator.hpp` (`0` `u128`) |
| **`FP32`/`FP64` Weights, Sub-`64` Companion GEMM (`raw_mc`/`comp_mc`/`csp_mc`), `FP32`-I/O `MoE`, `FP32` `ExactFunnel` `Pass-3`** | `i32` `MFMA` / `SMFMAC` / `WMMA` / `SWMMAC` -> `67..84`-bit Horner/companion (`> 2^63 - 1`) | **`StickySuperAccI128`** / **`StickySplitKPartU128`** (`32 B`, `126`-bit `2 x u64`, `102` guard bits) | `sticky_int128_accumulator.hpp` + `<target>/common/fp32_u128_epilogue.hpp` |

### 5.2 Required Pre-Edit Lean `4.35.0` Proof Extensions (`proofs/LosslessSparseInt4/`)

Per **`Core Rule 13`**, before writing any new kernel math for `gfx942`, `gfx950`, or `gfx1250`, `@coordinator` must dispatch Lean `4.35.0` proof workers (`Init`-only, `0` `sorryAx`/`admit`/`native_decide`, `{propext, Classical.choice, Quot.sound}` only, passing `lake build` + `lake env leanchecker --fresh LosslessSparseInt4`) to prove the following new modules and wire them into `LosslessSparseInt4.lean`, `AxiomAudit.lean`, `proofs/README.md`, and `BUILD_AND_AXIOM_LOG.txt`:

1. **`proofs/LosslessSparseInt4/CdnaWave64TileAndDotEquivalence.lean` `[NOT STARTED]`** (gates `gfx942` & `gfx950`):
   - `wave32_tile_to_cdna_wave64_mfma_k32_k64_bijection`: Proves the exact index bijection mapping canonical `[16 x 64]` Wave32 SoA slices onto `gfx942` `2 x 16x16x32_i8` (`grp in 0..3`) and `gfx950` `1 x 16x16x64_i8` (`0` dropped or duplicated `(row, col)` elements, `0` tile re-encoding).
   - `cdna_signed_unsigned_i8_split_mfma_exact`: Proves `2 * MFMA_i8(a, (u >>> 1) &&& 0x7F) + MFMA_i8(a, u &&& 1) = a * u` over `BitVec 8 -> Int` and `BitVec 32` without signed overflow across `K = 64`.
   - `cdna_wave64_vdot_quadrant_reduce_eq_mfma_col0_exact`: Proves that `4`-quadrant Wave64 `v_dot4c_i32_i8` / `v_dot8c_i32_i4` + `permlane16_swap`/`permlane32_swap` (`gfx950`) or `2`-step LDS quadrant fold (`gfx942`) equals column `0` of `16x16x64` `MFMA` over `Int`, `BitVec 32`, and non-contracted `FP32` chunk trees (`b64_seq4_alltree` and `b64_256_w8_tree`).
   - `cdna_wave64_lpb7_prefix_scan_and_ballot64_exact`: Proves `6`-step Wave64 inclusive/exclusive bit-offset prefix scan and `ballot_w64` survivor compaction are exact for `LPB7` `ExactFunnel` `Pass-2`/`Pass-3`.
2. **`proofs/LosslessSparseInt4/Gfx1250WideWmmaAndAsyncMapping.lean` `[NOT STARTED]`** (gates `gfx1250`):
   - `wave32_tile_to_gfx1250_wmma_k64_iu8_and_k32_f16_bijection`: Proves that packing `4` canonical `[16 x 64]` Wave32 slices into `i32x8` for `v_wmma_i32_16x16x64_iu8` and `2` slices into `bf16x16`/`f16x16` for `v_wmma_f32_16x16x32_{bf16,f16}` preserves the exact `K`-summation and bit-exact SWAR guard-bit unpacking (`0` borrow bleed).
   - `gfx1250_k128_paired_tile_zero_pad_equivalence`: Proves that pairing two consecutive `[16 x 64]` tiles (with zero-filled odd tail tile) into `v_swmmac_i32_16x16x128_iu8` equals the sum of two independent `[16 x 64]` tiles.
   - `gfx1250_async_lds_double_buffer_wait_invariant`: Proves induction on `asyncmark` / `s_wait_asynccnt` ping-pong slot parity (`slot = iter & 1`, `wait_asyncmark(1)` in steady state, `wait_asyncmark(0)` on drain) guarantees zero read-after-write or write-after-read races.
3. **`proofs/LosslessSparseInt4/ScaledF8F6F4Equivalence.lean` `[NOT STARTED]`** (gates optional `gfx950` `mfma_scale` & `gfx1250` `wmma_scale16` fast paths — **never** enabled in code without this proof!):
   - `e8m0_block_scaled_f4_f8_exact_iff_pow2_scale`: Proves the exact necessary and sufficient condition under which hardware `E8M0`-scaled `v_mfma_scale_f32_16x16x128_f8f6f4` / `v_wmma_scale16_f32_16x16x128_f8f6f4` matches integer-scaled `NVFP4`/`FP8` dot products, and formally refutes dropping `UE4M3` non-zero mantissa bits `[2:0]` on `NVFP4` `BLK16` tiles.

---

## 6. Multi-Arch `gpu_amd/build_and_audit.py` & Thin Rust HIP Dispatch `[NOT STARTED]`

### 6.1 `gpu_amd/build_and_audit.py` Multi-Arch ISA, Register, Spill & Isolation Gate

Upgrade `gpu_amd/build_and_audit.py` to support targeted single-arch and full-matrix builds (`--rdna4-only`, `--gfx942-only`, `--gfx950-only`, `--gfx1250-only`, `--cdna-only`, and default `--all`), applying uniform hard gates across all `5` `.hsaco` targets (`gfx1201`, `gfx1200`, `gfx942`, `gfx950`, `gfx1250`):

| Audit Check | `gfx1200` / `gfx1201` *(Existing)* | `gfx942` *(Clean-Slate)* | `gfx950` *(Clean-Slate)* | `gfx1250` *(Clean-Slate)* |
| :--- | :--- | :--- | :--- | :--- |
| **Source TU & Flags** | `lsi4_rdna4_gfx120x.cpp`, `-mno-wavefrontsize64`, `-target-feature -real-true16` | `lsi4_cdna3_4_gfx942_gfx950.cpp`, Wave64 default, `-target-feature -real-true16` | `lsi4_cdna3_4_gfx942_gfx950.cpp`, Wave64 default, `-target-feature -real-true16` | `lsi4_gfx1250.cpp`, Wave32 default, `-target-feature -real-true16` |
| **Expected Kernels & Order** | `109` (`RDNA4_EXPECTED_KERNELS`) | `99` (`CDNA3_4_EXPECTED_KERNELS`, exact forward-pass order) | `99` (`CDNA3_4_EXPECTED_KERNELS`, exact forward-pass order) | `99` (`GFX1250_EXPECTED_KERNELS`, exact forward-pass order) |
| **Required Hardware Mnemonics** | `v_swmmac_i32_16x16x64_iu4`, `v_wmma_i32_16x16x{16_iu8,32_iu4}`, `v_wmma_f32_16x16x16_{bf16,f16}`, `v_dot4_i32_iu8`, `v_dot8_i32_iu4`, `v_dot2_f32_{bf16,f16}`, `v_clz_i32_u32`, `v_perm_b32`, `v_ldexp_f32` | `v_smfmac_i32_16x16x64_i8`, `v_mfma_i32_16x16x32_i8`, `v_mfma_f32_16x16x16bf16_1k`, `v_mfma_f32_16x16x16f16`, `v_dot4c_i32_i8`, `v_dot8c_i32_i4`, `v_dot2c_f32_f16`, `v_ffbh_u32`, `v_perm_b32`, `v_ldexp_f32` | `v_smfmac_i32_16x16x128_i8`, `v_mfma_i32_16x16x64_i8`, `v_mfma_f32_16x16x32_{bf16,f16}`, `v_dot4c_i32_i8`, `v_dot8c_i32_i4`, `v_dot2c_f32_{bf16,f16}`, `v_permlane16_swap_b32`, `v_permlane32_swap_b32`, `v_ffbh_u32`, `v_perm_b32`, `v_ldexp_f32` | `v_wmma_i32_16x16x64_iu8`, `v_swmmac_i32_16x16x64_iu4`, `v_swmmac_i32_16x16x128_iu8`, `v_wmma_f32_16x16x32_{bf16,f16}`, `v_dot4_i32_iu8`, `v_dot8_i32_iu4`, `v_permlanex16_b32`, `v_clz_i32_u32`, `v_perm_b32`, `v_ldexp_f32`, `global_load_async_to_lds_b128`, `s_wait_asynccnt` |
| **Register & `.text` Ceilings** | `<= 96` VGPR, `<= 32,768 B` `.text`, `0` spills, `0` dynamic stack | `<= 96` ArchVGPR (`<= 128` Arch+Acc total), `<= 32,768 B` `.text`, `0` spills, `0` dynamic stack | `<= 96` ArchVGPR (`<= 128` Arch+Acc total), `<= 32,768 B` `.text`, `0` spills, `0` dynamic stack | `<= 96` VGPR (provisional), `<= 32,768 B` `.text`, `0` spills, `0` dynamic stack |
| **LDS Ceilings** | `<= 8 KB` decode / `<= 2,560 B` `Pass-3 N=1` / `<= 64 KB` max | `<= 8 KB` decode / `<= 2,560 B` `Pass-3 N=1` / `<= 64 KB` max | `<= 8 KB` decode / `<= 2,560 B` `Pass-3 N=1` / `<= 160 KB` max | `<= 8 KB` decode / `<= 2,560 B` `Pass-3 N=1` / `<= 64 KB` provisional max |
| **True16, Float, Hazard, AddrSpace & Isolation** | `0` `.l`/`.h`, `0` `v_rcp`/`v_rsq`/`v_div_*`/`buffer_gl0_inv`, `0` `flat_*`, `0` `v_movrel`, `0` fastpath `ds_bpermute`, `0` FMA/sqrt in int kernels, `0` ANY float in strict int/conv/Pass-3 kernels, `16/16` `u128`-free non-`FP32` headers | Same strict gates (`0` `.l`/`.h` True16, `0` `v_rcp`/`v_rsq`/`v_div_*`/`buffer_gl0_inv`, `0` `flat_*`, `0` `v_movrel`, `0` FMA/sqrt in int kernels, `0` ANY float in strict int/conv/Pass-3 kernels, `100%` `u128`-free non-`FP32` headers under `gpu_amd/cdna3_4/`) | Same strict gates + `0` fastpath `ds_bpermute` (enforced via `v_permlane{16,32}_swap_b32`) | Same strict gates (`0` `.l`/`.h` True16, `0` `v_rcp`/`v_rsq`/`v_div_*`/`buffer_gl0_inv`, `0` `flat_*`, `0` `v_movrel`, `0` fastpath `ds_bpermute`, `100%` `u128`-free non-`FP32` headers under `gpu_amd/gfx1250/`) |
| **ELF `COMPUTE_PGM_RSRC1` & Privacy** | `0 <= hw_vgpr - note_vgpr <= 8`, `0` leaked local path bytes | Parse `rsrc1` + `.amdhsa_accum_offset`, `0` leaked local path bytes | Parse `rsrc1` + `.amdhsa_accum_offset`, `0` leaked local path bytes | Parse `rsrc1` + verify Wave32 VGPR granularity empirically, `0` leaked local path bytes |

### 6.2 Thin Modular Rust HIP Backend Dispatch (`engine/src/backends/hip/` & `engine/src/runtime/`)

Replace the legacy binary `is_rdna4` / `is_cdna()` branching and `lsi4_cdna_*` vs `lsi4_rdna4_*` symbol bifurcation with a clean `4`-variant enum and single capability table:

1. **`engine/src/common/hardware_specs.rs`:**
   - Add `pub enum AmdGpuTarget { Rdna4Gfx1200, Rdna4Gfx1201, Cdna3Gfx942, Cdna4Gfx950, NextGenGfx1250 }` with single-source methods `wavefront_lanes()` (`32` on `gfx120x`/`gfx1250`, `64` on `gfx942`/`gfx950`), `max_lds_bytes()` (`65536` / `163840` / provisional `65536`), `supports_native_fp4()` (`true` on `gfx950`/`gfx1250`), and target roofline tables (`TOPS`/`TFLOPS`/HBM bandwidth for offline `T_candidate <= T_native` gating when `--target-arch` is supplied).
2. **`engine/src/backends/hip/driver_ffi.rs`:**
   - Embed `HSACO_GFX1201`, `HSACO_GFX1200`, `HSACO_GFX942`, `HSACO_GFX950`, and **`HSACO_GFX1250`** (`include_bytes!("../../../../gpu_amd/bin/gfx1250.hsaco")`).
   - Replace legacy `REQUIRED_CDNA_SYMS` (`66` old symbols) with one canonical `REQUIRED_V03_SYMS` (`99` active v0.3 symbols shared across all `5` embedded `.hsaco` binaries, plus optional `REQUIRED_RDNA4_LEGACY_V2_SYMS` if v0.2 baselines remain on RDNA 4 only).
   - Update `test_embedded_hsaco_elf_symbols_cpu_only` to verify all `5` ELF64 `.hsaco` images offline on CPU.
3. **`engine/src/backends/hip/kernel_launchers.rs` & `engine/src/runtime/{plan_binder,linear_executor,funnel_executor,moe_executor,conv_executor}.rs`:**
   - Select `(hsaco_bytes, target)` from `detect_kfd_gfx_arch()` (`90402 -> gfx942`, `90500 -> gfx950`, `120500 -> gfx1250`, `120001 -> gfx1201`, `120000 -> gfx1200`).
   - Resolve the single canonical `99`-kernel table once in `HipBackend::new` (`0` duplicated `lsi4_cdna_*` vs `lsi4_rdna4_*` string branches!).
   - Parameterize launch geometry cleanly by `target.wavefront_lanes()` (`block_x = 256` everywhere: `8` Wave32s on `gfx120x`/`gfx1250`, `4` Wave64s on `gfx942`/`gfx950`; `act_tile_stride_words = 112` on Wave32 targets and `64` on Wave64 targets, defined once in `include/lsi4_gpu_abi.h`).
   - Remove `HSACO_SUPPORTS_SUBFMT_20_21_CDNA` workaround flag in `plan_binder.rs` once all `5` targets implement full `subfmt 1..=25` parity.

---

## 7. Explicit Legacy CDNA Scrap List `[NOT STARTED]`

The following legacy Phase 3C CDNA artifacts are superseded by `gpu_amd/cdna3_4/` and **must be cleanly deleted/replaced** during the clean-slate implementation (do **NOT** touch until Phase A begins):

| Scrap Category | Exact Repository Paths & Symbols to Remove / Replace | Reason for Scrapping |
| :--- | :--- | :--- |
| **Legacy CDNA C++ Kernel Headers (`7` files, `464 KB`)** | `gpu_amd/cdna/activation_integer_slicer.hpp`<br>`gpu_amd/cdna/direct_matrix_core_gemm.hpp`<br>`gpu_amd/cdna/dyadic_swar_matrix_core_gemm.hpp`<br>`gpu_amd/cdna/exact_funnel_and_embed.hpp`<br>`gpu_amd/cdna/grouped_moe_matrix_core.hpp`<br>`gpu_amd/cdna/legacy_v2_kernels.hpp`<br>`gpu_amd/cdna/splitk_integer_epilogue.hpp` | Pre-Phase-6.1 monolithic headers: missing `subfmt 22..25` (`8`-octave `de3`), `subfmt 19` (`12`-octave `FP16`), `LPB7` `ExactFunnel`, `1`-cycle `V_DOT` `N=1` GEMV/MoE, fast `BF16`/`FP16` MFMA paths, `Conv1d`/`2d`/`3d`, and per-width `u128` header isolation (`direct_matrix_core_gemm.hpp` directly includes `sticky_int128_accumulator.hpp`). |
| **Legacy CDNA Top-Level TU (`1` file)** | `gpu_amd/lsi4_cdna_instinct.cpp` | Replaced by `gpu_amd/lsi4_cdna3_4_gfx942_gfx950.cpp`. |
| **Legacy Precompiled CDNA Binaries (`2` files)** | `gpu_amd/bin/gfx942.hsaco`<br>`gpu_amd/bin/gfx950.hsaco` | Rebuilt fresh from `lsi4_cdna3_4_gfx942_gfx950.cpp` and audited to `99/99` kernels. |
| **Legacy `build_and_audit.py` CDNA Lists** | `CDNA_STAGE2A_2B_MC_16KB_KERNELS`, `CDNA_STAGE2C_FUSED_GATE_UP_20KB_KERNELS`, `CDNA_STAGE2C_DOWN_AND_EPILOGUE_16KB_KERNELS`, `CDNA_STAGE3_FUNNEL_MC_16KB_KERNELS`, `CDNA_STAGE4_SPLITK_16KB_KERNELS`, `CDNA_EXPECTED_KERNELS` (`66` legacy kernels), and legacy `FORBIDDEN_TRUE16_PATTERNS` CDNA branch blocking `BF16`/`FP16` MFMAs. | Replaced by unified `99`-kernel `CDNA3_4_EXPECTED_KERNELS` & `GFX1250_EXPECTED_KERNELS`, split `.l`/`.h` True16 ban + `u128`-free header isolation audits, and `--gfx942-only` / `--gfx950-only` / `--gfx1250-only` flags. |
| **Legacy Rust CDNA Bindings & Tests** | - `engine/src/backends/hip/driver_ffi.rs`: `REQUIRED_CDNA_SYMS` (`66` legacy `lsi4_cdna_*` names including `6` legacy v0.2 symbols) and `REMOVED_CDNA_VALU_GEMM_SYMS`.<br>- `engine/src/backends/hip/kernel_launchers.rs`: `fn_cdna_mfma_dense_gemm`, legacy v0.2 `lsi4_cdna_*` dispatch branches, `is_cdna()` / `cdna_hsaco_elf_has_all_symbols()` / `has_cdna_gemm_symbols()` / `has_cdna_grouped_moe_kernels()`.<br>- `engine/src/runtime/plan_binder.rs`: `HSACO_SUPPORTS_SUBFMT_20_21_CDNA`.<br>- `engine/tests/cdna_wave64_semantic_audit.rs`: Legacy v0.2/Phase-3C semantic audit (replaced by a fresh v0.3 Wave64 + `gfx1250` Wave32 CPU semantic & ELF audit test suite). | Eliminates all `lsi4_cdna_*` symbol duplication and aligns Rust HIP dispatch 1-to-1 with the clean-slate `99`-kernel architecture across all `5` AMD targets. |

*Preserved Intact:* Do **NOT** delete `engine/src/codec/dyadic_bijections.rs` carry-rippled signed-byte helpers or `engine/src/common/gpu_abi_layout.rs::CDNA_ACT_TILE_STRIDE_WORDS` (`64`), which remain live shared ABI primitives for `gfx942`/`gfx950`.

---

## 8. Ordered Implementation Phases & Objective Verification Gates `[NOT STARTED]`

Each phase below runs sequentially (or across disjoint write slices where independent) with a mandatory fresh local `git commit` + `@watchdog-verifier` audit after every objective gate passes:

| Phase | Scope & Disjoint Write Slice | Objective Verification Gate (`100%` Pass Required) |
| :--- | :--- | :--- |
| **Phase A** `[NOT STARTED]`<br>*Lean `4.35.0` Pre-Edit Proofs* | Author `CdnaWave64TileAndDotEquivalence.lean`, `Gfx1250WideWmmaAndAsyncMapping.lean`, and `ScaledF8F6F4Equivalence.lean` under `proofs/LosslessSparseInt4/`, wire `LosslessSparseInt4.lean` + `AxiomAudit.lean` + `proofs/README.md` + `BUILD_AND_AXIOM_LOG.txt`. | `lake clean && lake build --no-ansi` + `lake env leanchecker --fresh LosslessSparseInt4` **PASS** (`MemoryMax=12G`, `0` `sorryAx`, strictly `{propext, Classical.choice, Quot.sound}`). |
| **Phase B** `[NOT STARTED]`<br>*Shared `gpu_amd/include/` Promotion* | Promote shared pure-`u32` SWAR `2x16`-bit float unpackers (`subfmt 16/19/20/21/22/23`), `divmod_u32_mul_hi`, and multi-target vector typedefs into `gpu_amd/include/{common_types,integer_float_bijections}.hpp`; simplify `gpu_amd/rdna4/common/vop3p_float_unpack.hpp` and `rdna4/conv/conv_im2col_and_transpose.hpp` to import them without duplicating a single line. | `python3 -B gpu_amd/build_and_audit.py --rdna4-only` **PASS** (`109/109` RDNA 4 kernels bit-identical semantics, `0` warnings, `<= 96` VGPRs, `0` spills, `16/16` `u128`-free headers) + RDNA 4 regression check. |
| **Phase C** `[NOT STARTED]`<br>*Clean-Slate `gpu_amd/cdna3_4/` (`gfx942` + `gfx950`) & Legacy CDNA Scrap* | Delete legacy `gpu_amd/cdna/*` and `gpu_amd/lsi4_cdna_instinct.cpp`; implement modular `gpu_amd/cdna3_4/{common,gemv,gemm,moe,funnel,epilogue,conv}/` + `gpu_amd/lsi4_cdna3_4_gfx942_gfx950.cpp` (`99` kernels); add `--gfx942-only` & `--gfx950-only` gates in `gpu_amd/build_and_audit.py`. | `python3 -B gpu_amd/build_and_audit.py --cdna-only` **PASS**: `99/99` kernels on BOTH `gfx942.hsaco` and `gfx950.hsaco`, `0` warnings, `0` spills, `0` `.l`/`.h` True16, `0` hazards, `0` `flat_*`, `0` `v_movrel`, `<= 96` ArchVGPR, `<= 32,768 B` `.text`, `100%` `u128`-free non-`FP32` headers, required `MFMA`/`SMFMAC`/`V_DOT`/`permlane_swap` mnemonics present. |
| **Phase D** `[NOT STARTED]`<br>*Clean-Slate `gpu_amd/gfx1250/` (`gfx1250`)* | Implement modular `gpu_amd/gfx1250/{common,gemv,gemm,moe,funnel,epilogue,conv}/` + `gpu_amd/lsi4_gfx1250.cpp` (`99` Wave32 kernels using verified `16x16x{32,64,128}` WMMA/SWMMAC, `v_dot4`/`v_dot8`, `global_load_async_to_lds_b128` + `asyncmark`/`s_wait_asynccnt`, `ds_load_tr*`); add `--gfx1250-only` gate in `gpu_amd/build_and_audit.py`. | `python3 -B gpu_amd/build_and_audit.py --gfx1250-only` **PASS**: `99/99` Wave32 kernels in `gfx1250.hsaco`, `0` warnings, `0` spills, `0` `.l`/`.h` True16, `0` hazards, `0` `flat_*`, `0` `v_movrel`, `0` fastpath `ds_bpermute`, `<= 96` VGPR, `<= 32,768 B` `.text`, `100%` `u128`-free non-`FP32` headers, `rsrc1` granularity verified empirically. |
| **Phase E** `[NOT STARTED]`<br>*Thin Modular Rust HIP Dispatch & Offline CPU Audits* | Refactor `engine/src/common/hardware_specs.rs`, `engine/src/backends/hip/{driver_ffi,kernel_launchers}.rs`, and `engine/src/runtime/*.rs` to `AmdGpuTarget` + unified `99`-kernel symbol table + `HSACO_GFX1250`; replace `engine/tests/cdna_wave64_semantic_audit.rs` with clean v0.3 Wave64 + `gfx1250` Wave32 CPU lane-bijection & ELF symbol tests. | `RUSTFLAGS="-D warnings" cargo test --manifest-path engine/Cargo.toml --offline --lib -- --skip vulkan --skip backends::cpu` **PASS** (verifying all `5` embedded `.hsaco` ELF symbol tables offline) + live `gfx1201` regression `PASS` (`0` regressions on RDNA 4). |
| **Phase F** `[NOT STARTED]`<br>*Live Silicon Certification (`gfx942`, `gfx950`, `gfx1250` — Hardware-Gated)* | On each target silicon once hardware + target `hipBLASLt` runtime are provisioned: run Cold-L3 single-layer audit (`34/34`), `23`-case `7`-dtype suite (`verify_model_equivalence.py`), `OLMoE-1B-7B` (`verify_external_checkpoint.py`), and `27`-case multimodal + diverse `MoE` suite (`verify_multimodal_and_moe_universality.py`). | Every target satisfies `quantized_bytes < original_bytes`, `bitlock_tok_s > native_safetensors_tok_s` (Eager & HIP-Graph), `outcome_lossless_match == true`, `0` scratch unpacks / `0` host syncs, and **`0` free-running greedy flips / `0` ties**; tune `gfx1250` VGPR/LDS/async-DMA schedules and optional `wmma_scale16` / `mfma_scale` paths strictly on silicon receipts. |

---

## 9. Mandatory `Re-plan if:` Stop Triggers `[NOT STARTED]`

Execution **must stop immediately** and re-plan with `@coordinator` if any of the following conditions occur:

1. Any `Phase A` Lean `4.35.0` theorem (or any `Core Rule 13` `[LEAN CHECK REQUEST]` claim) is refuted in Lean 4, fails `lake build` / `leanchecker --fresh LosslessSparseInt4`, or depends on `sorryAx`, custom axioms, or compiler-trusted evaluation axioms outside `{propext, Classical.choice, Quot.sound}`.
2. Any compiled `gfx120x`, `gfx942`, `gfx950`, or `gfx1250` kernel exceeds its register ceiling (`96` VGPRs / `96` ArchVGPRs) or `32,768` `.text` bytes, emits any `.l`/`.h` True16 sub-register op (`\bv\d+\.l\b`, `\bv\d+\.h\b`), spills to scratch, uses `noinline`, emits `v_fma_f32`/`v_fmac_f32`/`v_sqrt_f32`/div/rcp/rsq (`v_rcp*`, `v_rsq*`, `v_div_*`, `buffer_gl0_inv`) in integer kernels, emits `flat_*` or `v_movrel`, or breaks `#pragma clang fp contract(off)` in post-dot chunk epilogues.
3. Any target requires a `.lsi4` / `.safetensors` weight layout fork or performs bulk D2H downloads of `Plane-A` (`read_ptr_to_host`) during `create_linear_plan_with_plane_b` instead of binding `planes_u8[:b_off]` in place in VRAM (`Core Rule 1`).
4. Any quantized or `ExactFunnel` layer shape fails `stored_bytes < native_bytes` or `bitlock_us < native_us` on live target silicon (`Cold-L3` eviction ring `>= 1.5x` target LLC capacity) before advancing to full-model suites.
5. Any of the `7` standard `.safetensors` checkpoints, `OLMoE-1B-7B`, or the `27` multimodal/diverse-`MoE` cases produces `free_running_divergences > 0` (`0` teacher-forced evaluation permitted) or non-empty `tie_break_notes` against the unmodified input `.safetensors` file.
6. Any proposed kernel or runtime change introduces intra-step float/`BF16` rounding or double-rounding before the single final RNE output cast, runs unproved `StickyAccI32` on multi-tile cross-exponent `K`-loops or `FP32` chunks, strips `StickySuperAccI128` from `FP32` / sub-`64` companion GEMM / `FP32`-I/O `MoE` paths that exceed `62` bits, mixes `i32`/`i64`/`i128` definitions in one header or leaks `u128` into non-`FP32` headers, enables `mfma_scale` / `wmma_scale16` on `NVFP4` `UE4M3` without a verified Lean 4 proof, degrades multi-wave parallel occupancy to a `1`-wave sequential loop, or runs paused CPU/Vulkan test suites.

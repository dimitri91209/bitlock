# General Cross-Vendor Vulkan `1.3+` Implementation Plan (`GENERAL_VULKAN_IMPLEMENTATION_PLAN.md`)

**Authors:** Dimitri Spencer (First Author), with Gemini Argon, Gemini Hydrogen, and Gemini Carbon (Co-Authors)

**Status:** `[COMPLETED]` (All Phases `V.0`–`V.68` Implemented, Audited Across `236/236` SPIR-V `1.6` Shaders [`114` `0 OpTypeFloat`], `25/25` Audit Self-Tests & `490` Lean `4.35.0` Theorems, and Hardware-Certified on `RADV GFX1201` Across `Tier {A,B,C} x Storage {Full,Core13} x Subgroup {32,64}`)

**Baseline Reference:** Phase 6.5 AMD RDNA 4 Reference Implementation (`commit 90db153`, `109` verified Wave32 kernels, `387` `#print axioms`-audited Lean `4.35.0` theorems across `8` modules + `AxiomAudit`, `0` `.lsi4` / `.safetensors` container format fork)

---

## 1. Executive Summary & Architectural Mandate

This document specifies the clean-slate, vendor-neutral **Vulkan `1.3+` / SPIR-V `1.6`** compute backend for **BitLock (`lsi4` v0.3)**, replacing the legacy `wgpu` / WebGPU Shading Language (`WGSL`) prototype (`engine/src/backends/vulkan/{mod.rs, pipelines.rs, shaders/*.wgsl}`) with a modular, zero-decompression GPU runtime that achieves full mathematical, data-type, and runtime parity with the Phase 6.5 AMD RDNA 4 (`commit 90db153`) reference stack across **every Vulkan `1.3+` GPU vendor**:

- **NVIDIA** (Turing / Ampere / Ada Lovelace / Blackwell — subgroup `32`, `VK_KHR_cooperative_matrix`, `VK_KHR_shader_integer_dot_product`, `VK_KHR_shader_bfloat16` on supported drivers)
- **AMD** (RDNA 2 / RDNA 3 / RDNA 4 / CDNA via Mesa RADV & AMDVLK — subgroup `32`/`64` with `VK_EXT_subgroup_size_control`, `VK_KHR_cooperative_matrix`, `VK_KHR_shader_integer_dot_product`, `VK_KHR_shader_bfloat16`)
- **Intel** (Arc Alchemist / Battlemage / Xe-LPG / Xe2 — subgroup `8`/`16`/`32`, `VK_KHR_cooperative_matrix` XMX shapes such as `8x16x16` / `8x8x32`, `VK_KHR_shader_integer_dot_product`)
- **Qualcomm Adreno** (Adreno 7xx / 8xx — subgroup `64`/`128`, `VK_KHR_shader_integer_dot_product`, UMA host-coherent memory)
- **Apple Silicon via MoltenVK** (M1–M4 — subgroup `32`, `VK_KHR_portability_subset`, `maxComputeSharedMemorySize = 32 KiB`, unified memory)
- **Arm Mali / Immortalis** (Valhall / 5th-Gen Immortalis — subgroup `16`, `VK_KHR_shader_integer_dot_product`, `VK_KHR_cooperative_matrix` on newer GPUs)
- **Software CI (`lavapipe` / SwiftShader)** (Tier C pure Vulkan `1.3` deterministic bit-exact verification on headless CPU runners)

### 1.1 Non-Negotiable Hard Gates (Rule #1 & Core Rules `1–14`)

Every quantized `.safetensors` checkpoint executed on the Vulkan `1.3+` backend **must simultaneously satisfy all invariants** measured strictly against the **unmodified source `.safetensors` checkpoint** (`0` synthetic `FP64` oracles, `0` BitLock-vs-BitLock self-comparisons, and **`0` teacher-forced evaluations**):

1. **Zero On-Disk Container Format Fork (`0` Codec Divergence):** The Vulkan backend consumes the **exact** Phase 6.5 persisted `.safetensors` binary layout (`LSI3` `64 B` `TensorRuntimeDesc`, `L3MC` multi-chunk directory, `V3LT` `32 B` `SwizzledTilePlaneHeader`, `L4GM` `256 B` `PLANE_ID_GPU_EXEC_META`, `subfmt 0..25`, `scale_fmt 0..5`, and physical-tail `LPB7` `Plane-B`). One quantized checkpoint executes bit-identically on HIP and Vulkan without re-quantizing.
2. **Strictly Smaller (`quantized_bytes < original_bytes`, `100%` Bit-Exact Weights):** Every tensor obeys `stored_bytes <= native_bytes` (`bitlock verify` `outcome_lossless_match == true`); speed-losing or non-shrinking tensors remain verbatim `Passthrough` (`DESC_FLAG_IS_PASSTHROUGH`). No compressed dyadic tile is ever decompressed into a persistent dense floating-point VRAM tensor.
3. **Strictly Faster on Fast GPU Paths (`bitlock_tok_s > native_safetensors_tok_s`, Eager & Reusable Command-Buffer Graph Replay):** Zero runtime weight backflips, zero scratch unpack launches on steady-state fast paths, zero steady-state `vkAllocateMemory`, zero per-token host waits (`vkDeviceWaitIdle` / `vkQueueWaitIdle`), zero per-token `vkCmdFillBuffer` counter clears (self-resetting atomic counters), and zero `OpFDiv` / `OpFMod` / `InverseSqrt` hazards in fast integer, decode, and convolution kernels.
4. **Zero Token Flips & Zero Ties Ever (`free_running_divergences == 0`):** All `7` primary `.safetensors` input dtypes (`FP32`, `FP16`, `BF16`, `FP8 E4M3`, `W8A8 INT8`, `GPTQ`/`AWQ` `INT4`, `NVFP4`), `allenai/OLMoE-1B-7B-0924-Instruct` (`64`-expert `MoE`), and all `27` multimodal (`Conv1d`/`Conv2d`/`Conv3d`) & diverse `2D`/`3D` `MoE` checkpoints must achieve `0` free-running autoregressive greedy divergences and `0` tie excuses.
5. **Exact Integer Accumulation & Single Final RNE Cast (`Core Rule 14`):** All integer accumulation, subgroup/workgroup reductions, `Split-K`, `ExactFunnel`, and `MoE` combine paths accumulate in the narrowest Lean-certified overflow-free integer accumulator width (`StickyAccI32`, `StickyAccI64`, or isolated `StickySuperAccI128` strictly on `FP32`/sub-`64`-companion/`FP32`-I/O `MoE`) all the way to the **single final Round-to-Nearest-Even (`RNE`) output cast** (`0` intra-step float rounding, `0` `exact -> FP32 -> BF16` double-rounding).
6. **Define Once, Import Everywhere (`Core Rule 2`):** Every shared mathematical primitive, standalone per-width accumulator (`sticky_int{32,64,128}_accumulator.glsl`), subgroup helper, and storage accessor lives in **one** canonical file under `gpu_vulkan/{include,common}/` and is `#include`d across single-purpose compute shaders split by dtype (`BF16` vs `FP16`) with unused bindings and push constants stripped.
7. **Lean-Backed Mathematics Before Code (`Core Rule 13`):** Every new Vulkan-specific mathematical invariant (subgroup-size-agnostic reduction, dynamic `(M, N, K)` cooperative-matrix tiling, emulated `uvec2` `64`-bit sticky arithmetic, `OpSDot` equivalence, `umulExtended` `divmod`, and reusable command-buffer atomic counter induction) must be formally proved in `Init`-only Lean `4.35.0` (`0` `sorryAx`, `{propext, Classical.choice, Quot.sound}` only) before corresponding shader code lands.

---

## 2. Legacy Vulkan Inventory & Explicit Scrap List

The existing Vulkan backend in `engine/src/backends/vulkan/` (`9,475` total lines across `7` files) is a legacy `v0.2`/`v0.3`-era `wgpu` + `WGSL` prototype that cannot satisfy Phase 6.5 parity, portability, or performance gates. **All legacy Vulkan implementation files below are explicitly scheduled for clean-slate removal and replacement.**

### 2.1 Why Legacy `wgpu` / `WGSL` Must Be Scrapped

| Architectural Bottleneck in Legacy `wgpu`/`WGSL` | Concrete Impact Against Phase 6.5 Parity | Clean-Slate Vulkan `1.3+` / SPIR-V `1.6` Solution |
| :--- | :--- | :--- |
| **No `VK_KHR_cooperative_matrix`** | Cannot access hardware Matrix/Tensor Cores on NVIDIA, AMD, Intel XMX, or Arm Mali; prefill `GEMM` and `MoE` fall back to scalar `[16x16]` thread loops. | **Tier A** runtime-probed `VkCooperativeMatrixPropertiesKHR` with dynamic `(M, N, K)` specialization constants. |
| **No `VK_KHR_shader_integer_dot_product` (`OpSDot`/`OpSUDot`)** | Single-token decode (`N = 1`) on `INT8`/`FP8`/`NVFP4`/`GPTQ`/`ExactFunnel` `Pass-1` executes `4x` slower scalar byte shifts/muls instead of `1`-cycle packed integer dot products. | **Tier B** `GL_EXT_integer_dot_product` (`dotPacked4x8EXT` -> SPIR-V `OpSDot`/`OpSUDot`/`OpUDot`). |
| **No `GL_KHR_shader_subgroup_*` or `VK_EXT_subgroup_size_control`** | Cannot perform warp/wavefront butterfly reductions, subgroup ballot survivor compaction, or `permlane`-style half-wave exchange; forces heavy shared-memory barrier chains. | Subgroup-size-agnostic `gpu_vulkan/common/subgroup_ops.glsl` supporting `gl_SubgroupSize` $\in \{8, 16, 32, 64, 128\}$. |
| **No `shaderInt64` / `VK_KHR_buffer_device_address` / `OpNoContraction` control** | WGSL forbids `i64`/`u64`, forbids device pointer arrays for `4`-launch grouped `MoE`, and does not guarantee `OpNoContraction` across all driver compilers. | Direct SPIR-V `1.6` with `precise` (`OpNoContraction`), native `int64_t` + `uvec2` fallback, and BDA + SSBO-offset fallback. |
| **No `VK_KHR_timeline_semaphore` / Reusable Command Buffers / Zero-Copy `HOST_VISIBLE` `Plane-B`** | Forces `wgpu::Maintain::Wait` host-blocking stalls per submission (`std::time::Instant` wall-clock timing instead of GPU timestamps) and cannot map `LPB7` `Plane-B` zero-copy in pinned host RAM. | Reusable `VkCommandBuffer` graph replay + `VK_KHR_timeline_semaphore` + `HOST_VISIBLE \| HOST_COHERENT` zero-copy `Plane-B` + `VkQueryPool` GPU timestamps. |
| **Monolithic `4,580`-line `pipelines.rs` & Missing Phase 6.1–6.5 Formats** | Missing `subfmt 22..25` (`8`-octave `de3`), `subfmt 19` (`12`-octave `FP16` `code14`), `LPB7` `ExactFunnel` `Pass-3`, `VOP3P`-equivalent `BF16`/`FP16` SWAR unpack, `4`-launch `MoE`, `Conv1d`/`2d`/`3d`, and standalone per-width accumulators. | Modular `gpu_vulkan/` shader tree mirroring `gpu_amd/` + `7` thin Rust host modules under `engine/src/backends/vulkan/`. |

### 2.2 Complete Legacy Scrap & Migration Inventory

| Legacy File / Dependency | Current Size / Count | Action | Replacement Module(s) |
| :--- | :---: | :--- | :--- |
| `engine/src/backends/vulkan/mod.rs` | `21` LOC | **Replace** | Clean `engine/src/backends/vulkan/mod.rs` exporting the `7` modular submodules + `GpuVerifyBackend` |
| `engine/src/backends/vulkan/pipelines.rs` | `4,580` LOC | **Scrap & Delete** | Split across `loader.rs`, `device_caps.rs`, `allocator.rs`, `pipeline_cache.rs`, `command_graph.rs`, `launchers.rs` |
| `engine/src/backends/vulkan/shaders/common_types_and_bijections.wgsl` | `1,508` LOC (`0` kernels) | **Scrap & Delete** | `gpu_vulkan/include/{common_types, sticky_int32_accumulator, sticky_int64_accumulator, sticky_int128_accumulator, integer_float_bijections, walsh_hadamard_integer, inline_outlier_strip, exact_funnel_bounds, splitk_epilogue_common}.glsl` |
| `engine/src/backends/vulkan/shaders/` (legacy v0.2 reference shader) | `908` LOC (`10` kernels) | **Scrap & Delete** | Replaced by `gpu_vulkan/{gemv,gemm,funnel,epilogue}/*.comp` (v0.2 verification compatibility routed through canonical Stage 2/3/4 shaders) |
| `engine/src/backends/vulkan/shaders/v03_float_and_int.wgsl` | `557` LOC (`6` kernels) | **Scrap & Delete** | `gpu_vulkan/epilogue/activation_integer_slicer.comp`, `gpu_vulkan/gemm/gemm_direct_int_coop.comp`, `gpu_vulkan/epilogue/dequant_and_csr_patch.comp` |
| `engine/src/backends/vulkan/shaders/v03_funnel_and_epilogue.wgsl` | `239` LOC (`4` kernels) | **Scrap & Delete** | `gpu_vulkan/funnel/{embed_gather, funnel_pass2_norm_mark}.comp`, `gpu_vulkan/epilogue/splitk_integer_epilogue.comp` |
| `engine/src/backends/vulkan/shaders/v03_swizzled_tiles.wgsl` | `1,662` LOC (`5` kernels) | **Scrap & Delete** | `gpu_vulkan/{gemv,gemm,moe,funnel,epilogue}/*.comp` (full `subfmt 0..25` + `3`-tier dispatch) |
| `engine/Cargo.toml` (`wgpu = "24"`, `pollster = "0.4"`) | `2` heavy crates | **Remove** (in Phase V.1 after call-site cutover) | Direct dynamic `libloading` FFI to `libvulkan.so.1` / `vulkan-1.dll` / `libMoltenVK.dylib` (`0` new crates; `libloading = "0.8"` already in `Cargo.toml`) |
| `engine/src/gpu_vulkan.rs` | Legacy re-export shim | **Update** | Re-export clean `crate::backends::vulkan` public types preserving crate-level shim compatibility |
| `engine/src/runtime/{plan_binder, linear_executor, funnel_executor, moe_executor, conv_executor}.rs` | Legacy `VulkanBackend` call sites | **Update** | Bind precompiled Vulkan linear, funnel, embedding, grouped `MoE`, and `Conv1d`/`2d`/`3d` plans identically to HIP (`0` per-call ad-hoc uploads) |
| `engine/src/verification/gpu_verify_suite.rs` & `engine/tests/` | Legacy Vulkan test/verify hooks | **Update** | Wire `VulkanBackend` into `GpuVerifyBackend`, `runtime_kernel_parity`, and cross-vendor CI suites |

---

## 3. Vendor-Neutral 3-Tier Execution Architecture (Vulkan `1.3+`)

BitLock on Vulkan **never hardcodes AMD Wave32, NVIDIA Warp32, or any single vendor matrix shape**. At device initialization, `engine/src/backends/vulkan/device_caps.rs` probes the physical device and constructs an immutable `VulkanExecProfile` that routes each operator family (`N = 1..3` decode, `N >= 4` prefill, `MoE`, `ExactFunnel`, `Conv`) to the fastest exact tier supported by the hardware.

```mermaid
flowchart TD
    A["Device Init: vkEnumeratePhysicalDevices & Capability Probe"] --> B{"VK_KHR_cooperative_matrix\nwith matching (M, N, K) & dtypes?"}
    B -- "Yes (NVIDIA / AMD / Intel XMX / Mali G925+)" --> T_A["Tier A: Cooperative Matrix\nPrefill N >= 4 & Batched MoE\nDynamic (SPEC_CM_M, SPEC_CM_N, SPEC_CM_K)\nShared-Mem Tile Unpack -> coopMatMulAdd"]
    B -- "No" --> C{"VK_KHR_shader_integer_dot_product\n(Vulkan 1.3 Core)?"}
    A --> D{"N <= 3 Decode / Funnel Pass-1 /\nPre-Quantized GEMV?"}
    D -- "Yes + IntDot Accelerated" --> T_B["Tier B: Integer Dot Product\nOpSDot / OpSUDot / OpUDot (4x8b -> i32)\nZero Wasted Matrix Columns at N = 1\nSubgroup Reduction (gl_SubgroupSize)"]
    C -- "Yes (Adreno / Mali / Older Desktop)" --> T_B
    C -- "No (MoltenVK / Older iGPU / lavapipe)" --> T_C["Tier C: Pure Vulkan 1.3 Core\nSubgroup-Size-Agnostic (8/16/32/64/128)\nPure u32/i32 Bit-Exact SWAR + Packed Dots\n100% Portable Fallback"]
    D -- "Yes, No IntDot" --> T_C
```

### 3.1 Tier A — `VK_KHR_cooperative_matrix` (Dynamic `(M, N, K)` Prefill & Batched `MoE`)

- **Runtime Property Enumeration:** Calls `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` twice (count query + array fill) and filters entries with `scope == VK_SCOPE_SUBGROUP_KHR` and `saturatingAccumulation == VK_FALSE`.
- **Dynamic Shape Selection Priority Table** (selected per `(AType, BType, CType, ResultType)` tuple and injected via SPIR-V **Specialization Constants** `SPEC_CM_M`, `SPEC_CM_N`, `SPEC_CM_K` so a single `.spv` serves all vendors):
  - **Integer Matrix Core (`SINT8 x SINT8 -> SINT32` or `SINT8 x UINT8 -> SINT32`):** Prefers `(16, 16, 32)` $\to$ `(16, 16, 16)` $\to$ `(8, 16, 32)` $\to$ `(8, 8, 32)` $\to$ `(8, 16, 16)`. All divide `[16 x 64]` weight tiles cleanly ($16 / M_c \in \{1, 2\}$, $64 / K_c \in \{2, 4\}$).
  - **Half-Precision Float Matrix Core (`FLOAT16 x FLOAT16 -> FLOAT32`):** Prefers `(16, 16, 16)` $\to$ `(8, 16, 16)` $\to$ `(8, 8, 16)`. Feeds `FP16` `subfmt 23`/`19`/`20` unpacked in registers/shared memory directly into hardware tensor/matrix units.
  - **Brain-Float Matrix Core (`BFLOAT16 x BFLOAT16 -> FLOAT32` when `VK_KHR_shader_bfloat16` is present):** Prefers `(16, 16, 16)` $\to$ `(8, 16, 16)`. When a GPU advertises `VK_KHR_cooperative_matrix` for `FP16` and `INT8` but *not* `BFLOAT16` (e.g., older Turing/RDNA3/Intel Alchemist drivers), `BF16` prefill cleanly routes to **Tier A `INT8` integer matrix core** (`BFP16` `2`-limb activation slicing + `StickyAccI64`, bit-exact!) or **Tier B/C `FP32` dot**, never losing accuracy and never falling back to FP16 truncation.
- **Exact `V3LT` Tile Feeding Without Format Forking (Zero Persistent Decompression):**
  - Each workgroup cooperatively loads one compressed `[16 x 64]` `V3LT` tile (`subfmt 1..25`) from VRAM, unpacks it into a tiny workgroup-local shared-memory staging tile (`shared uint32_t s_tile_w[...]`, `<= 4 KiB` for `INT8`/`FP16`/`BF16`), synchronizes once (`barrier()`), and issues `coopMatLoad(..., s_tile_w, offset, stride, gl_CooperativeMatrixLayoutRowMajor)` into `coopmat` registers.
  - **Optional Load-Time Linear Staging (Strict Bounded Rule):** Allocated at load time **ONLY** when *both* conditions hold: (1) the tensor is already `Passthrough` (`T7`) or a byte-aligned dense `INT8`/`FP16`/`BF16` plane whose driver exposes a measurably faster global-memory `OpCooperativeMatrixLoadKHR` path (`T_staged < T_shared`), **and** (2) `total_vram_bytes <= native_bytes` (`Rule #1` never violated; compressed dyadic tiles `subfmt 16/19/20/21/22/23/24/25` are **never** expanded into dense float VRAM buffers).

### 3.2 Tier B — `VK_KHR_shader_integer_dot_product` (`N = 1..3` Decode & Non-CoopMat GPUs)

- **Why Tier B Beats Tier A at `N = 1` on Every Vendor:** Just as Phase 6.5 RDNA 4 proved `1`-cycle `v_dot4_i32_iu8` / `v_dot8_i32_iu4` beats `16x16` `WMMA` at `N = 1` by eliminating `15/16` (`93.75%`) wasted zero-padded matrix columns and slashing register pressure, Vulkan **Tier B** routes single-token (`N = 1`) and tiny-batch (`N <= 3`) decode on `W8A8 INT8`, `FP8`, `NVFP4`, `GPTQ`/`AWQ` `INT4`, `ExactFunnel` `Pass-1`, and `N = 1` `MoE` to **SPIR-V `OpSDot` / `OpSUDot` / `OpUDot`** (`GL_EXT_integer_dot_product`: `dotPacked4x8EXT`).
- **Capability Probe:** Checks `VkPhysicalDeviceVulkan13Features::shaderIntegerDotProduct == VK_TRUE` and verifies hardware acceleration flags in `VkPhysicalDeviceShaderIntegerDotProductProperties` (`integerDotProduct4x8BitPackedSignedAccelerated`, `integerDotProduct4x8BitPackedMixedSignednessAccelerated`, `integerDotProduct4x8BitPackedUnsignedAccelerated`).
- **Direct In-Place `V3LT` Consumption:** Reads the canonical `[16 x 64]` `256`-byte `va` slices directly as packed `u32` `4x8`-bit words (`0` linear re-staging), runs `dotPacked4x8EXT(w_u32, x_u32, acc_i32)` across each lane's `K`-slice, and reduces across the row's assigned lanes using `subgroup_ops.glsl`.

### 3.3 Tier C — Pure Subgroup-Size-Agnostic Vulkan `1.3` Fallback

- **Zero Optional Extensions Required:** Compiles against core Vulkan `1.3` / SPIR-V `1.6` (`GL_KHR_shader_subgroup_basic`, `GL_KHR_shader_subgroup_arithmetic`, `GL_KHR_shader_subgroup_shuffle`, `GL_KHR_shader_subgroup_ballot`), guaranteed across desktop, mobile, Apple MoltenVK, and `lavapipe`.
- **Subgroup-Size Independence (`gl_SubgroupSize` $\in \{8, 16, 32, 64, 128\}$):**
  - Never hardcodes `32` or `64` in any butterfly shift, lane-pair exchange, or ballot bitmask!
  - Uses `SPEC_SUBGROUP_SIZE` (specialized at pipeline creation when `VK_EXT_subgroup_size_control` pins a fixed subgroup size — e.g., `32` on NVIDIA/RDNA/MoltenVK, `16` on Intel Xe/Mali, `64` on Adreno/CDNA — or `0` for dynamic runtime `gl_SubgroupSize` fallback).
  - For reductions spanning `16` columns (half-tile) or `32` lanes (`[16 x 64]` row pairs):
    - When `gl_SubgroupSize >= 32`: pure register-level `subgroupShuffleXor` / `subgroupClusteredAdd` (`0` shared memory traffic for intra-subgroup halves).
    - When `gl_SubgroupSize == 16`: `1` subgroup natively maps `1:1` to `16` rows (`16` lanes = `1` row-tile) with `0` cross-half shuffle needed; `32`-lane reductions bridge `2` subgroups via `<= 512 B` shared memory.
    - When `gl_SubgroupSize == 8`: `2` subgroups cooperate via `<= 512 B` shared memory with deterministic power-of-two tree order matching the exact reduction schedule.
- **Deterministic `FP32` Non-Contracted `BF16`/`FP16` Fast Decode on Tier B/C:** Unpacks `subfmt 22`/`21`/`16` (`BF16`) and `subfmt 23`/`19`/`20` (`FP16`) via pure-integer `uint32` SWAR guard-bit unpacking (`packed_float_unpack.glsl`) directly into `FP32` pairs (or `float16_t` pairs when `shaderFloat16` is accelerated) with `precise` (`OpNoContraction`) accumulation so `0` FMA fusion variance ever occurs across vendors.

---

## 4. Dynamic Storage, Precision & Pointer Capability Matrix

Vulkan GPUs vary widely in optional storage and integer extensions. `gpu_vulkan/common/storage_accessors.glsl` isolates **all** storage-width differences in one canonical file (`Core Rule 2`) driven by compile-time capability flags audited by `gpu_vulkan/build_and_audit.py`:

| Vulkan Capability / Feature | Native Fast Path (`Profile_Full` — Desktop NVIDIA/AMD/Intel) | Portable Fallback (`Profile_Core13` — MoltenVK / Older Mobile / `lavapipe`) | Mathematical Equivalence Guarantee |
| :--- | :--- | :--- | :--- |
| **`VK_KHR_8bit_storage` + `shaderInt8`** | Direct `uint8_t` / `int8_t` SSBO loads for `EXP8_16` scales, `FP8`, `INT8`, and `LPB7` `blk_len_m1` bytes | Packed `uint32_t` word load + `(w >> ((byte_idx & 3u) * 8u)) & 0xFFu` (`bitfieldExtract`) | Bit-for-bit identical (`0` ULP diff) |
| **`VK_KHR_16bit_storage` + `shaderInt16` / `shaderFloat16`** | Direct `uint16_t` / `float16_t` loads & stores for `BF16`/`FP16` activations, `Conv` `im2col_b16`, and outputs | Packed `uint32_t` word load/store (paired 2-element atomic-free aligned writes; `atomicAnd`/`atomicOr` only on odd tail boundary) | Bit-for-bit identical (`0` ULP diff) |
| **`shaderInt64`** | Native `int64_t` / `uint64_t` inside `StickyAccI64`, `StickySuperAccI128` (`2 x u64`), `Pass-3` `(i64)p_w * (i64)p_x`, and `64`-bit byte offsets | Emulated `uvec2 (lo, hi)` using GLSL `uaddCarry`, `usubBorrow`, `umulExtended`, and exact `64`-bit bit-shifts | Formally proved isomorphic in `VulkanPortableRuntime.lean` (`vulkan_uvec2_emulated_i64_sticky_exact`) |
| **`VK_KHR_buffer_device_address` (BDA)** | `layout(buffer_reference)` `uint64_t` device pointers for `MoE` per-expert pointer arrays (`Lsi4MoeExpertTripletC`) and single-buffer plane slicing (`0` descriptor rebinds) | Single base `VkBuffer` + `u32` descriptor-set byte-offset table (or dynamic storage buffer offsets) passed per `MoE` layer | Identical memory layout & zero extra copies |
| **`VK_KHR_shader_bfloat16`** | Native `bfloat16_t` `coopmat` inputs on Tier A `BF16` prefill & `MoE` | Pure-`u32` SWAR `BF16 -> FP32` (`(bits & 0xFFFFu) << 16u`, `0`-cost shift) or `INT8` `BFP16` Tier A `coopmat` | Bit-for-bit identical (`0` ULP diff) |
| **`VK_KHR_push_descriptor`** | Zero-allocation inline `vkCmdPushDescriptorSetKHR` in command buffers | Pre-allocated per-plan `VkDescriptorSet` pool bound once at plan creation (`0` per-token descriptor updates) | Zero steady-state allocation in both modes |
| **Host-Mapped `Plane-B` (`LPB7`)** | `VK_EXT_external_memory_host` zero-copy import of `mmap`/pinned `Plane-B` pointer, or `HOST_VISIBLE \| HOST_COHERENT \| HOST_CACHED` buffer | `HOST_VISIBLE \| HOST_COHERENT` persistent mapped buffer (`vkMapMemory` once at load time, `0` per-token staging) | Identical coalesced `u32` PCIe/UMA burst reads in `Pass-3` |

---

## 5. Modular `gpu_vulkan/` Directory Layout & Static SPIR-V Audit (`Core Rule 2`)

Mirroring `gpu_amd/` (`gpu_amd/include/` + `gpu_amd/rdna4/{common,gemv,gemm,moe,funnel,conv,epilogue}/` + `gpu_amd/build_and_audit.py`), all Vulkan compute shaders and build/audit automation live under a dedicated top-level **`gpu_vulkan/`** directory (keeping `engine/src/backends/vulkan/` strictly thin Rust FFI/dispatch glue):

```text
gpu_vulkan/
├── AGENTS.md                                 # Directory-scoped Vulkan/SPIR-V rules (added in Phase V.0)
├── build_and_audit.py                        # Offline glslc -> spirv-val -> spirv-dis static audit gate
├── VULKAN_SPIRV_AUDIT.json                   # Audited SPIR-V receipts (SHA-256, op counts, bounds, 0 hazards)
├── bin/                                      # Certified .spv binaries organized by capability tier
│   ├── manifest.json                         # Entrypoint -> {tier_a, tier_b, tier_c} .spv + SHA-256 map
│   └── *.spv                                 # Validated SPIR-V 1.6 binaries (embedded or loaded at startup)
├── include/                                  # Standalone portable math & per-width accumulators (0 cross-width bloat)
│   ├── common_types.glsl                     # Mirror of include/lsi4_gpu_abi.h (subfmt 0..25, flags, spec IDs)
│   ├── sticky_int32_accumulator.glsl         # StickyAccI32 (8 B) + 32-bit Horner combiners (0 i64/i128 includes)
│   ├── sticky_int64_accumulator.glsl         # StickyAccI64 (16 B) + StickySplitKPartI64 (native i64 or uvec2)
│   ├── sticky_int128_accumulator.glsl        # StickySuperAccI128 (32 B) + StickySplitKPartU128 (isolated FP32/comp)
│   ├── integer_float_bijections.glsl         # FP8/UE4M3/E8M0/E2M1 LUT (0x66643210/0x62000000), RNE f32->{bf16,f16}
│   ├── walsh_hadamard_integer.glsl           # Exact 64-pt H_64 & 16-pt Kronecker C_4xC_4 integer butterflies
│   ├── inline_outlier_strip.glsl             # Flat NAT_CSR & 32-lane dyadic outlier decoders
│   ├── exact_funnel_bounds.glsl              # Upward-rounded Cauchy-Schwarz bounds & ordered-u32 IEEE max
│   └── splitk_epilogue_common.glsl           # Shared Split-K partial merge & typed RNE output stores
├── common/                                   # Canonical single-definition Vulkan compute helpers (0 duplication)
│   ├── storage_accessors.glsl                # Unified u8/u16/u32/i64/BDA vs packed-u32 SSBO memory layer
│   ├── subgroup_ops.glsl                     # Subgroup-size-agnostic (8/16/32/64/128) butterfly, ballot & scan
│   ├── dot_and_coopmat_ops.glsl              # Tier A coopmat, Tier B OpSDot/OpSUDot, Tier C portable dot
│   ├── packed_float_unpack.glsl              # Pure-u32 SWAR 2x16-bit BF16 (22/21/16) & FP16 (23/19/20) unpackers
│   ├── ieee754_chunk_epilogue.glsl           # OpNoContraction pairwise trees (b64_seq4_alltree, b64_256_w8_tree)
│   └── fp32_u128_epilogue.glsl               # Isolated StickySuperAccI128 shared-mem & Split-K epilogue
├── epilogue/                                 # Stage 1 (Act Slicer), Stage 2D (Dequant/CSR), Stage 4 (Split-K/RNE)
│   ├── activation_integer_slicer.comp        # WHT-64 / Kronecker + INT8 / BFP16 / BFP24 activation tile slicer
│   ├── splitk_integer_epilogue.comp          # StickySplitKPartI64 & isolated StickySplitKPartU128 RNE reducers
│   └── dequant_and_csr_patch.comp            # Explicit-only dequantize=True unpacker & CSR GEMM patcher
├── gemv/                                     # Stage 2B2 — Single-Launch Fused Decode (N = 1..4)
│   ├── gemv_bf16_fast.comp                   # Stripped-arg BF16 subfmt 22/21 fast decode + coalesced NAT_CSR
│   ├── gemv_fp16_fast.comp                   # Stripped-arg FP16 subfmt 23/19/16 fast decode + coalesced NAT_CSR
│   ├── gemv_prequant_vdot.comp               # NVFP4 / FP8 (25) / W8A8 INT8 / GPTQ (.g_idx) OpSDot + chunk trees
│   └── gemv_float_strict_fallback.comp       # StrictBitwise BF16/FP16 (StickyAccI64) & FP32 (StickySuperAccI128)
├── gemm/                                     # Stage 2A & 2B — Prefill & Batched GEMM (N >= 4)
│   ├── gemm_direct_int_coop.comp             # Direct/Sparse INT4/INT8/NVFP4/FP8/GPTQ + isolated sub-64/FP32
│   ├── gemm_bf16_fast_coop.comp              # Dedicated BF16 Tier A coopmat / Tier B-C prefill GEMM
│   ├── gemm_fp16_fast_coop.comp              # Dedicated FP16 Tier A coopmat / Tier B-C prefill GEMM
│   ├── gemm_dyadic_strict_fallback.comp      # StrictBitwise & FP32 StickySuperAccI128 dyadic GEMM
│   └── stage_tile_to_linear.comp             # Optional load-time linear staging (Tier A global-stride opt-in only)
├── moe/                                      # Stage 2C — 4-Launch Device-Pointer Grouped 2D/3D MoE
│   ├── moe_bucket_and_swiglu_slice.comp      # Device token bucketing (0 host syncs) & SwiGLU intermediate slicer
│   ├── moe_int_coop.comp                     # Batched integer/pre-quantized Gate+Up+SwiGLU & Down (Tier A/B/C)
│   ├── moe_bf16_fast_coop.comp               # Dedicated fast BF16 Gate+Up+SwiGLU & Down
│   ├── moe_fp16_fast_coop.comp               # Dedicated fast FP16 Gate+Up+SwiGLU & Down
│   ├── moe_dyadic_strict_fallback.comp       # StrictBitwise & FP32-I/O StickySuperAccI128 MoE
│   ├── moe_fp32_dot.comp                     # N = 1 single-expert-token FP32 dot MoE
│   ├── moe_int_dot.comp                      # N = 1 single-expert-token INT/pre-quantized OpSDot MoE
│   └── moe_combine_rne.comp                  # StickyAccI32 (BF16/FP16 top_k <= 8) & FP32 slot-ordered RNE combine
├── funnel/                                   # Stage 3 — O(1) Embed Gather & 3-Pass LPB7 ExactFunnel
│   ├── embed_gather.comp                     # Zero-sync GPU compressed token embedding row gather
│   ├── funnel_pass1_dot_coop.comp            # Pass-1 Plane-A (subfmt 7): N=1 OpSDot & N>1 CoopMat -> StickyAccI64
│   ├── funnel_pass2_norm_mark.comp           # Pass-2 L2 norm, self-resetting atomic max_lb & ballot compaction
│   └── funnel_pass3_exact.comp               # Pass-3 coalesced LPB7 Plane-B replay (StickyAccI64 / FP32 u128)
├── conv/                                     # Stage 4b — Pure-Integer Zero-Unpack Grouped Conv1d/2d/3d
│   ├── conv3d_im2col_b16.comp                # Pure-integer umulExtended divmod im2col for 16-bit (BF16/FP16)
│   ├── conv3d_im2col_b32.comp                # Pure-integer umulExtended divmod im2col for 32-bit (FP32)
│   ├── conv_nhwc_to_nchw_b16.comp            # Pure-integer bank-conflict-free [32][33] shared transpose (16-bit)
│   └── conv_nhwc_to_nchw_b32.comp            # Pure-integer bank-conflict-free [32][33] shared transpose (32-bit)
└── backbone/                                 # Phase V.55A — Vendor-Neutral Vulkan 1.3 Transformer Backbone Shaders
    ├── norm_ops.comp                         # RMSNorm (hidden + OLMoE q_norm/k_norm) & LayerNorm (GPTNeoX)
    ├── rope_and_kv_cache.comp                # Split Q/K/V RoPE & fused GPTNeoX partial RoPE -> StaticCache
    ├── attention_ops.comp                    # N=1 online-softmax GQA decode & batched causal/bidirectional attn
    └── elementwise_and_router.comp           # SwiGLU, exact/tanh GELU, residual/fusion ops, MoE top-k & argmax
```

### 5.1 `gpu_vulkan/build_and_audit.py` — Mandatory Static SPIR-V Audit Gate

Mirroring `gpu_amd/build_and_audit.py`, `gpu_vulkan/build_and_audit.py` compiles every `.comp` shader via `/usr/bin/glslc` (`2026.4`, `-O --target-env=vulkan1.3 --target-spv=spv1.6 -I gpu_vulkan/include -I gpu_vulkan/common`), validates every binary with `/usr/bin/spirv-val --target-env vulkan1.3`, disassembles with `/usr/bin/spirv-dis`, and **fails the build on any violation** of the following static gates:

1. **Non-Contracted IEEE-754 Verification (`OpNoContraction`):** Every `OpFAdd`, `OpFSub`, and `OpFMul` inside `ieee754_chunk_epilogue.glsl` callers (`gemv_prequant_vdot.comp`, `funnel_pass2_norm_mark.comp`, `moe_combine_rne.comp`) must be decorated with `OpDecorate %id NoContraction` (`precise` qualifier in GLSL), and `0` `OpExtInst ... Fma` instructions may appear in non-contracted integer/chunk shaders.
2. **Zero Division / Transcendental Hazards:** `0` `OpFDiv`, `0` `OpFMod`, `0` `OpFRem`, `0` `OpExtInst ... InverseSqrt`, and `0` `OpExtInst ... Sqrt` in all fast integer, decode `GEMV`, `ExactFunnel` `Pass-1`/`Pass-3`, `MoE` inner loops, and `Conv` shaders (the sole permitted square-root operation is the upward-certified `||x||_2` scalar bound in `funnel_pass2_norm_mark.comp`, which uses explicit `next_up` IEEE rounding proved in `exact_funnel_bounds.glsl`).
3. **Zero-Float Pure-Integer Enforcement on `Conv` & `Pass-3`:** All `4` `gpu_vulkan/conv/*.comp` shaders and `funnel_pass3_exact.comp` must emit **`0` `OpTypeFloat` / `0` floating-point instructions** (`conv3d_im2col_*` uses GLSL `umulExtended` one-step reciprocal `divmod`, matching `bv32_divmod_mul_hi_one_step_exact`).
4. **Strict Per-Width Accumulator Isolation (`Core Rule 2` & `Core Rule 14`):**
   - `sticky_int32_accumulator.glsl`, `sticky_int64_accumulator.glsl`, and `sticky_int128_accumulator.glsl` each `#include` **only** `common_types.glsl` (`0` cross-width includes).
   - Every fast and non-`FP32` shader (`gemv_{bf16,fp16}_fast`, `gemv_prequant_vdot`, `gemm_{bf16,fp16}_fast_coop`, `moe_{bf16,fp16}_fast_coop`, `moe_int_coop`, `moe_int_dot`, `moe_combine_rne`, `funnel_pass1_dot_coop`, `funnel_pass2_norm_mark`, `conv/*`) is audited for **`0` `sticky_int128_accumulator.glsl` / `fp32_u128_epilogue.glsl` includes and `0` `u128` helper symbols**.
5. **Cross-Vendor Hardware Limit Enforcement:**
   - **Workgroup size (`LocalSize`):** `<= 256` invocations on desktop profiles and `<= 128` on Core-`1.3` minimum-spec mobile profiles (`VkPhysicalDeviceLimits::maxComputeWorkGroupInvocations >= 128` guaranteed by Vulkan `1.3`).
   - **Push constants:** Struct byte size `<= 128 B` across every shader (guaranteed minimum `maxPushConstantsSize = 128 B` on every Vulkan `1.3` GPU, including MoltenVK and mobile).
   - **Workgroup shared memory:** Total `shared` allocations `<= 16,384 B` (`16 KiB` guaranteed minimum `maxComputeSharedMemorySize` in Vulkan `1.3`; optional `32 KiB` Tier A specialization gated strictly on `maxComputeSharedMemorySize >= 32768`).
   - **Descriptor hygiene:** `0` unused bindings in `OpVariable ... Uniform/StorageBuffer` (unused buffers stripped per entrypoint), `0` `OpString`/`OpSource` local filesystem paths, and deterministic `SHA-256` digests written to `gpu_vulkan/VULKAN_SPIRV_AUDIT.json`.

---

## 6. Thin Modular Rust Host Architecture (`engine/src/backends/vulkan/`)

Mirroring `engine/src/backends/hip/{mod, driver_ffi, device_buffer, stream_workspace, hipblaslt_bridge, kernel_launchers}.rs`, the Rust host layer contains **zero** embedded WGSL strings, **zero** `wgpu` runtime abstractions, and **zero** duplicated codec math — strictly `7` single-purpose files ordered top-to-bottom in chronological lifecycle order:

| # | Rust Module (`engine/src/backends/vulkan/`) | Responsibility & Mirrors | Key Invariants |
| :-: | :--- | :--- | :--- |
| **1** | `mod.rs` | Public facade, module declarations, canonical re-exports, and `GpuVerifyBackend` trait export (mirrors `hip/mod.rs`). | Clean API consumed by `engine/src/runtime/` and `engine/src/gpu_vulkan.rs` shim. |
| **2** | `loader.rs` | Dynamic `libloading` loader for `libvulkan.so.1` (Linux), `vulkan-1.dll` (Windows), or `libMoltenVK.dylib` / `libvulkan.1.dylib` (macOS) + typed `VkInstance` / `VkDevice` function tables via `vkGetInstanceProcAddr` / `vkGetDeviceProcAddr` (mirrors `hip/driver_ffi.rs`). | Zero compile-time Vulkan SDK link dependency; graceful `Err` when no Vulkan ICD is present; `VK_KHR_portability_enumeration` auto-enabled on macOS. |
| **3** | `device_caps.rs` | Physical device scoring (discrete > integrated > CPU, unless `LSI4_VULKAN_DEVICE=<idx>` overrides), feature/property probing (`Vulkan 1.3`, `subgroupSizeControl`, `shaderIntegerDotProduct`, `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`, `shader_bfloat16`, `8bit/16bit_storage`, `shaderInt64`, `buffer_device_address`, `timeline_semaphore`, `push_descriptor`, `external_memory_host`), and deterministic `VulkanExecProfile` construction. | Selects Tier A / B / C per `(op, dtype)`, storage profile (`Full` vs `Core13`), optimal compute queue family (`VK_QUEUE_COMPUTE_BIT`, preferring dedicated async compute when present), and memory heap indices (`DEVICE_LOCAL`, `HOST_VISIBLE \| HOST_COHERENT`, ReBAR). |
| **4** | `allocator.rs` | Bounded `VkDeviceMemory` slab/sub-allocator enforcing `--vram-max` (`VulkanDeviceBuffer`), pinned zero-copy `VulkanMappedHostBuffer` (`HOST_VISIBLE \| HOST_COHERENT`, mirroring `HipMappedHostBuffer` for physical-tail `LPB7` `Plane-B`), optional bounded load-time linear staging cache (strictly `<= native_bytes`), and reusable per-stream `VulkanStreamWorkspace` + `ActCacheState` (mirrors `hip/device_buffer.rs` + `hip/stream_workspace.rs`). | Zero steady-state `vkAllocateMemory`; zero bulk D2H downloads of `Plane-A` (`planes_u8[:b_off]` uploaded/bound directly in VRAM while `planes_u8[b_off..]` lives in `VulkanMappedHostBuffer`); explicit `256`-byte alignment matching `LSI4_GPU_EXEC_META_ALIGN`. |
| **5** | `pipeline_cache.rs` | Loads audited `.spv` binaries from `gpu_vulkan/bin/`, binds `VkSpecializationInfo` (`SPEC_CM_M`, `SPEC_CM_N`, `SPEC_CM_K`, `SPEC_SUBGROUP_SIZE`, `SPEC_STORAGE_FLAGS`), builds `VkDescriptorSetLayout` / `VkPipelineLayout` (push constants `<= 128 B`), caches compiled `VkPipeline` objects backed by persistent `VkPipelineCache` serialization, and manages ring-pooled descriptor sets when `VK_KHR_push_descriptor` is absent. | Compiles only pipelines matching the active `VulkanExecProfile` (lazy or prewarmed at model load); `0` runtime shader compilation during token generation. |
| **6** | `command_graph.rs` | Reusable `VkCommandBuffer` graph recorder & replayer (Vulkan analog of HIP Graphs), `VK_KHR_synchronization2` fine-grained compute-to-compute memory barriers (`vkCmdPipelineBarrier2`), `VK_KHR_timeline_semaphore` non-blocking multi-token pipelining (`vkQueueSubmit2`), and `VkQueryPool` (`VK_QUERY_TYPE_TIMESTAMP`) hardware-clock timing for Cold-L3 paired layer benchmarks. | Zero per-token host syncs in decode; supports capture-once/replay-many decode graphs with self-resetting atomic counters (`0` `vkCmdFillBuffer` clears); falls back cleanly to batched single-submission command buffers for dynamic prefill shapes. |
| **7** | `launchers.rs` | Thin typed dispatch methods for all `6` forward-pass stages (Activation Slicer, Linear `GEMV`/`GEMM`, `4`-Launch Grouped `MoE`, `3`-Pass `ExactFunnel` + `O(1)` Embed Gather, `Split-K`/RNE Epilogues, `Conv1d`/`2d`/`3d` `im2col`/Transpose) plus `GpuVerifyBackend` trait implementation (mirrors `hip/kernel_launchers.rs`). | Exact ABI parity with `engine/src/runtime/{plan_binder, linear_executor, funnel_executor, moe_executor, conv_executor}.rs`; `0` duplicated dispatch math. |

```mermaid
flowchart LR
    P["Persisted Phase 6.5 .safetensors\n(LSI3 + V3LT + L4GM + tail LPB7)"] --> RT["engine/src/runtime/\nplan_binder / linear / funnel / moe / conv"]
    RT --> L["vulkan/launchers.rs"]
    L --> DC["vulkan/device_caps.rs\n(VulkanExecProfile)"]
    L --> AL["vulkan/allocator.rs\n(VRAM Slab + HOST_VISIBLE Plane-B)"]
    L --> PC["vulkan/pipeline_cache.rs\n(Spec-Constant .spv Pipelines)"]
    L --> CG["vulkan/command_graph.rs\n(Reusable VkCommandBuffer +\nTimeline Semaphores + VkQueryPool)"]
    PC --> SPV["gpu_vulkan/bin/*.spv\n(Audited by build_and_audit.py)"]
    CG --> LD["vulkan/loader.rs\n(Dynamic libvulkan FFI)"]
```

---

## 7. Full Phase 6.5 Mathematical, Data-Type & Runtime Parity Design

Every Phase 6.5 feature on AMD RDNA 4 (`commit 90db153`) maps 1-to-1 onto portable Vulkan `1.3+` primitives with exact `Core Rule 14` accumulator width matching:

### 7.1 Complete Subformat (`0..25`), Dtype (`7/7`) & Accumulator Width Matrix

| Weight Family / Subformat(s) | `N = 1..3` Decode Kernel (`gpu_vulkan/gemv/`) | `N >= 4` Prefill Kernel (`gpu_vulkan/gemm/`) | Inner Hardware Op | Cross-Tile / `Split-K` Accumulator (`Core Rule 14`) | Native Parity Target |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`T0` Zero / `T1` `2:4` Sparse `INT4` (`subfmt 1`) / `T2` Dense `INT4` (`subfmt 2`, `3`, `14`)** | `gemv_prequant_vdot.comp` (Tier B `OpSDot`/`OpSUDot`, Tier C `i32`) | `gemm_direct_int_coop.comp` (Tier A `INT8` `coopmat` after `0x00ED9C84` quad unpack to `shared`, Tier B/C) | `i32` `OpSDot` / `coopMatMulAdd` | Non-contracted `FP32` chunk tree (`b64_256_w8_tree` for `GPTQ .g_idx`) / **`StickyAccI64`** (`16 B`) | `0` flips, `0` ties vs native `GPTQ`/`AWQ` |
| **`T2` `NVFP4` (`subfmt 8`, `0x38u` `BLK16` scale mask)** | `gemv_prequant_vdot.comp` (in-reg `0x66643210`/`0x62000000` LUT $\to$ `OpSDot`) | `gemm_direct_int_coop.comp` (in-reg LUT $\to$ `shared` `i8` $\to$ Tier A `INT8` `coopmat`) | `i32` `OpSDot` / `coopMatMulAdd` | Non-contracted `FP32` chunk tree / **`StickyAccI64`** (`16 B`) | `0` flips, `0` ties vs native `NVFP4` |
| **`T3`/`T4` `W8A8 INT8` (`subfmt 5`, `7`) & `FP8 E4M3`/`E5M2` (`subfmt 25`, `912 B`)** | `gemv_prequant_vdot.comp` (`OpSDot` + `b64_seq4_alltree` / `StickyAccI64`) | `gemm_direct_int_coop.comp` (Tier A `INT8` `coopmat`, Tier B `OpSDot`, Tier C `i32`) | `i32` `OpSDot` / `coopMatMulAdd` | Fixed-scale `i32` inner $\to$ **`StickyAccI64`** (`16 B`) / `b64_seq4_alltree` | `0` flips, `0` ties vs native `INT8`/`FP8` |
| **`T5` Fast `BF16` (`subfmt 22` `1,424 B`, `subfmt 21` `1,552 B`, `subfmt 16`)** | `gemv_bf16_fast.comp` (pure-`u32` SWAR guard-bit unpack + coalesced `NAT_CSR`) | `gemm_bf16_fast_coop.comp` (Tier A `BF16` `coopmat` if `VK_KHR_shader_bfloat16`, else Tier A `INT8` `BFP16` or `FP32` dot) | Pure-`u32` SWAR (`0` LUT, `0` borrow bleed) + `2^8` subnormal prescale | Hardware `FP32` (`OpNoContraction` on scales/epilogue); `Split-K`: **`StickySplitKPartI64`** (`16 B`) | `0` flips, `0` ties vs native `BF16` |
| **`T5` Fast `FP16` (`subfmt 23` `1,808 B`, `subfmt 19` `1,984 B` `-91` bias, `subfmt 20` `1,936 B`)** | `gemv_fp16_fast.comp` (pure-`u32` SWAR guard-bit unpack + coalesced `NAT_CSR`) | `gemm_fp16_fast_coop.comp` (Tier A `FP16` `coopmat` via `shared` unpack, Tier B/C `FP32`) | Pure-`u32` SWAR (`0` LUT) + `2^10` subnormal prescale + `eff_sub == 16u` `BF16`-only guard | Hardware `FP32`; `Split-K`: **`StickySplitKPartI64`** (`16 B`) | `0` flips, `0` ties vs native `FP16` |
| **`T5` `StrictBitwise` `BF16`/`FP16` Fallback** | `gemv_float_strict_fallback.comp` | `gemm_dyadic_strict_fallback.comp` | Pure-integer `BFP16` `2`-limb `OpSDot` / `coopmat` | **`StickyAccI64`** (`16 B`, `0` `u128` types) | `0.0` ULP verbatim bit-exact (`-0.0`/`NaN`) |
| **`T6` `FP32` (`subfmt 24` `3,472 B`, `13`, `15`, `17`, `18`) & Sub-`64` Companion GEMM (`raw_mc`/`comp_mc`/`csp_mc`)** | `gemv_float_strict_fallback.comp` (`BFP24` `3`-limb `OpSDot` / `i32`) | `gemm_direct_int_coop.comp` / `gemm_dyadic_strict_fallback.comp` | `i32` `OpSDot` / `coopmat` $\to$ `67..84`-bit `u128` Horner | Isolated **`StickySuperAccI128`** / **`StickySplitKPartU128`** (`32 B`, `2 x u64`) via `fp32_u128_epilogue.glsl` | `0` flips, `0` ties vs native `FP32` |
| **`T7` `Passthrough`** | Native direct Vulkan `GEMV` (`Tier B/C`) | Native direct Vulkan `GEMM` (`Tier A` `coopmat` / optional load-time linear staging) | Hardware native `FP16`/`BF16`/`FP32`/`INT8` | Hardware `FP32` / `i32` | Identical native roofline (`<= native_bytes`) |

### 7.2 Two-Plane `LPB7` `ExactFunnel` on Vulkan (Zero Bulk D2H, Zero Graph Memsets)

1. **Zero-D2H In-Place Split Binding:** Identical to Phase 6.5 (`plan_binder.rs`), physical-tail `LPB7` `Plane-B` starts at byte offset `b_off` strictly *after* `Plane-A`, `RowEnvelope`, `W_SUM`, and `PLANE_ID_GPU_EXEC_META`. `allocator.rs` places `planes_u8[:b_off]` in `DEVICE_LOCAL` VRAM and maps `planes_u8[b_off..]` directly into a persistent `VulkanMappedHostBuffer` (`HOST_VISIBLE | HOST_COHERENT`, `0` bulk D2H downloads of `Plane-A`).
2. **Three-Pass Zero-Sync Execution (`gpu_vulkan/funnel/`):**
   - **`Pass-1` (`funnel_pass1_dot_coop.comp`):** Streams `8.125 b/w` `subfmt 7` `Plane-A` via Tier B `OpSDot` (`N = 1`) or Tier A/C (`N > 1`) into `StickyAccI64`, outputting exact coarse logits `scores_a`.
   - **`Pass-2` (`funnel_pass2_norm_mark.comp`):** Computes upward-rounded `||x||_2`, reduces global `max_lb` across `G = min(ceil(M / 1024), 64)` workgroups using a **self-resetting acquire-release atomic arrival counter** (`atomicAdd` + `memoryBarrierBuffer()`; only the unique `G`-th arriving workgroup reduces `wg_partials[0..G)` and resets `wg_done_counter[0] = 0` and `n_surv_out[0] = 0`, requiring **`0` `vkCmdFillBuffer` calls inside reusable command graphs**), and compacts surviving vocabulary rows via `subgroupBallot` + `subgroupBallotExclusiveBitCount` (`subgroup_ops.glsl`).
   - **`Pass-3` (`funnel_pass3_exact.comp`):** Dispatches one workgroup per surviving row (`grid_y = min(cap, 512)`), performs coalesced `u32` PCIe/UMA burst reads of `LPB7` `Plane-B` (`16 B` header, `4 B/row` `row_offs`, `1 B/blk64` `blk_len_m1`), runs a subgroup-size-agnostic inclusive prefix scan (`subgroupInclusiveAdd` + cross-subgroup shared carry) over `lo_b = P - (31 - findMSB(|q_8|))`, reconstructs exact `(p_w, e_w)` integers, and accumulates `(i64)p_w * (i64)p_x` into `StickyAccI64` (`BF16`/`FP16`/`FP8`) or isolated `StickySuperAccI128` (`FP32`).
   - **Untied `embed_tokens` (`embed_gather.comp`):** `O(1)` GPU compressed row gather (`0` host syncs).

### 7.3 `4`-Launch Grouped `2D`/`3D` `MoE` & Zero-Unpack Grouped `Conv1d`/`Conv2d`/`Conv3d`

- **`4`-Launch Device-Pointer Grouped `MoE` (`gpu_vulkan/moe/`):**
  1. **Launch 1 (`moe_bucket_and_swiglu_slice.comp`):** Device-side token-to-expert bucketing & input activation slicing using self-resetting atomic counters (`0` host `.item()`/`.nonzero()` syncs, `100%` reusable command-buffer graph capturable).
  2. **Launch 2 (`moe_{int,bf16_fast,fp16_fast,dyadic_strict_fallback}_coop.comp` or `moe_{fp32,int}_dot.comp` at `N = 1`):** Fused `gate + up + hazard-free SwiGLU + intermediate slice` using `VK_KHR_buffer_device_address` `uint64_t` expert pointer tables (or single-buffer SSBO byte-offset tables on `Profile_Core13` GPUs), supporting `2D` per-expert projections, `shared_expert`, `*TopKRouter`, fused stacked `3D` `(gate_up_proj, down_proj)` (`0` duplicate VRAM uploads), and separate stacked `3D` experts.
  3. **Launch 3 (Grouped `down_proj`):** Evaluates routed experts into `StickySplitKPartI64` (`16 B`, non-`FP32` I/O) or isolated `StickySplitKPartU128` (`32 B`, `FP32`-I/O `MoE`).
  4. **Launch 4 (`moe_combine_rne.comp`):** Exact `30`-bit `StickyAccI32` (`BF16`/`FP16` `top_k <= 8`, matching `rdna4_sticky_acc_i32_no_overflow_and_single_final_rne_exact`) or slot-ordered `FP32 -> BF16` `TORCH_STAGE_RNE` combine.
- **Zero-Unpack Grouped `Conv1d` / `Conv2d` / `Conv3d` (`gpu_vulkan/conv/`):**
  - Reuses `engine/src/runtime/conv_executor.rs` (`Lsi4Conv3dParams`, `Lsi4ConvTransposeParams`, host-precomputed `recip_m = min(2^32 / d, 2^32 - 1)`).
  - `conv3d_im2col_{b16,b32}.comp`: Pure-integer `0`-float kernels using GLSL `umulExtended(x, recip_m, q0, lo)` one-step branchless reciprocal `divmod` (`0` `OpFDiv`/`OpUDiv` hazards) and unsigned wrap-around `(raw - pad) < dim` bounds checks.
  - Zero-unpack GEMM via `Lsi4LinearPlan` (`groups == 1`) or `Lsi4MoeGroupedPlan` (`groups > 1 && M_g % 16 == 0`), keeping depthwise `[D, 1, K]` filters native `Passthrough`.
  - `conv_nhwc_to_nchw_{b16,b32}.comp`: Bank-conflict-free `[32][33]` shared-memory `32x32` pure-integer transpose (`<= 4,224 B` shared memory for `b32`, well inside `16 KiB` minimum limit).

### 7.4 Reusable `VkCommandBuffer` Graph Replay & `VK_KHR_timeline_semaphore`

- **Decode Graph Capture & Replay (`command_graph.rs`):** For static-shape autoregressive decode (`N = 1`, `StaticCache` KV addresses fixed), `command_graph.rs` records the entire layer/model dispatch chain once into a `VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT`-free reusable `VkCommandBuffer` (resettable only on shape change), inserting tight `VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT` `vkCmdPipelineBarrier2` buffer barriers strictly between dependent stages (`ActSlicer -> GEMM/GEMV -> Split-K`, `Pass-1 -> Pass-2 -> Pass-3`, `Bucket -> GateUpSwiGLU -> Down -> Combine`, `im2col -> GEMM -> Transpose`).
- **Non-Blocking Submission (`VK_KHR_timeline_semaphore`):** Advances a monotonic `u64` timeline counter per step via `vkQueueSubmit2`, overlapping host token preparation with GPU execution and waiting strictly once at token argmax readback (`0` intra-layer `vkQueueWaitIdle` stalls).
- **Hardware Cold-L3 Timing (`VkQueryPool`):** Replaces legacy wall-clock `std::time::Instant` with calibrated GPU-side `vkCmdWriteTimestamp2` pairs around a `>= 1.5x L2/L3` eviction ring inside a single continuous command buffer (`>= 500 ms` warmup + `5` alternating paired windows), giving apples-to-apples Cold-L3 latency measurements across NVIDIA, AMD, Intel, and mobile GPUs.

---

## 8. Formal Verification Extensions in Lean `4.35.0` (`Core Rule 13`)

Before any Vulkan shader code is authored, a dedicated Lean `4.35.0` proof worker adds **`proofs/LosslessSparseInt4/VulkanPortableRuntime.lean`** (`Init`-only, `0` `sorry`, `0` `admit`, `0` `native_decide`, strictly `{propext, Classical.choice, Quot.sound}`, wired into `LosslessSparseInt4.lean`, `AxiomAudit.lean`, `proofs/README.md`, and `BUILD_AND_AXIOM_LOG.txt`, passing `lake build` and `lake env leanchecker --fresh LosslessSparseInt4`):

| # | Proposed Lean `4.35.0` Theorem (`VulkanPortableRuntime.lean`) | Mathematical Claim Certified | Reused Phase 6.5 Foundation |
| :-: | :--- | :--- | :--- |
| **1** | `vulkan_subgroup_reduce_agnostic_exact` | For any power-of-two subgroup size $S \in \{8, 16, 32, 64, 128\}$ and workgroup size $W \in \{128, 256\}$, two-level subgroup + shared-memory reductions produce identical `StickyAccI32`/`StickyAccI64`/`StickySuperAccI128` outputs and identical `b64_seq4_alltree` / `b64_256_w8_tree` non-contracted `FP32` trees. | `noncontracted_pairwise_tree_schedule_deterministic_exact`, `sticky_i64_dtype_matched_rne_exact`, `rdna4_sticky_acc_i32_no_overflow_and_single_final_rne_exact` |
| **2** | `vulkan_coopmat_mnk_tiling_bijection` | Dynamic vendor cooperative-matrix shapes $(M_c, K_c)$ with $M_c \in \{8, 16\}$ and $K_c \in \{8, 16, 32, 64\}$ partition `[16 x 64]` `V3LT` weight tiles bijectively with `0` skipped or duplicated elements and match exact integer inner products. | `rdna4_cyclic_staggeru_prewmma_csr_and_moe_fp32_combine_exact` |
| **3** | `vulkan_uvec2_emulated_i64_sticky_exact` | Emulated `uvec2 (lo, hi)` carry-chain signed `64`-bit addition, subtraction, arithmetic shift, and sticky right shift (`Profile_Core13` GPUs without `shaderInt64`) is bit-for-bit isomorphic to native `Int64` `StickyAccI64` across all `62`-bit inputs. | `sticky_i64_dtype_matched_rne_exact` (`DirectMatrixCoreAndSuperacc.lean`) |
| **4** | `vulkan_opsdot_eq_vdot4_exact` | SPIR-V `OpSDot` / `OpSUDot` packed `4x8`-bit $\to$ `i32` dot products over `V3LT` slices equal exact integer inner products and match RDNA 4 `V_DOT` / `WMMA` column `0` with identical `BitVec 32` non-overflow bounds. | `rdna4_wave32_vdot_permlanex16_eq_wmma_col0_exact`, `rdna4_halfwave_8col_vdot_eq_masked_wmma_col0` |
| **5** | `vulkan_umulextended_divmod_exact` | GLSL `umulExtended(x, recip_m, q0, lo)` + branchless `[r0 >= d]` correction computes exact `(x / d, x % d)` for all $x < 2^{32}$, $1 \le d < 2^{32}$, bridging directly to grouped `Conv3d`/`2d`/`1d` `im2col`. | `bv32_divmod_mul_hi_one_step_exact`, `conv3d_im2col_gemm_transpose_exact_equivalence` (`Rdna4ConvIm2colEquivalence.lean`) |
| **6** | `vulkan_reusable_cmdbuf_counter_reset_exact` | Induction over $R \ge 1$ reusable `VkCommandBuffer` graph replays proving self-resetting acquire-release atomic arrival counters (`Pass-2` `wg_done_counter` & `MoE` bucket counters) start and terminate every replay at `0` with `0` `vkCmdFillBuffer`. | `moe_stage_bf16_rne_and_self_resetting_counter_exact` (`Rdna4VdotAndFloatTrees.lean`) |
| **7** | `vulkan_sticky_i64_and_u128_merge_no_overflow_exact` | Unsigned sign-magnitude sticky merges for `StickyAccI64` (`u64`/`uvec2` $\le 3 \cdot 2^{62} - 3 < 2^{64}$, `shrOvf` $\in \{0, 1, 2\}$) and `StickySuperAccI128` (`u128` $\le 3 \cdot 2^{126} - 3 < 2^{128}$), eliminating signed-`i64` wrap and false sticky carries. | `sticky_i64_dtype_matched_rne_exact`, `sticky_lsb_superacc_rne_exact` |
| **8** | `vulkan_fp16_two_window_csr_i64_exact` | Fixed `(-48, -19)` two-window `int64` `FP16 x FP16` inline outlier reduction up to $N \le 1,024$ (`|v_lo| < 2^60`, `|v_hi| < 2^61`) and single-step `StickyAccI64Canonical` `RNE`. | `sticky_i64_dtype_matched_rne_exact` |
| **9** | `vulkan_bf16_fp16_gidx_single_i64_mul_exact` | Single-`i64` `lsi4_i64_mul_i32_i32` exactness (`< 2^44`) for `.g_idx` `GPTQ` `BF16`/`FP16` companion scales (`0` shift in `scale_i64_by_u32_vk`, identical `StickyAccI64Canonical` state). | `sticky_i64_dtype_matched_rne_exact` |
| **10** | `vulkan_gidx_8col_bounded_span_i64_sum_exact` | `8`-column bounded-span (`1 <= B`, `B + S <= 57`) exact `int64` shift-and-add (`|sum8| < 2^60 < 2^62`, `fits = true`, `shrOvf = 0`) across `(30, 27)`, `(39, 18)`, and `(44, 13)` regimes. | `vulkan_bf16_fp16_gidx_single_i64_mul_exact` |
| **11** | `vulkan_nvfp4_swar_qb_ballot_skip_exact` | Packed-`8` `0x44444444` SWAR `NVFP4` `q_b` activity mask (`mag >= 6`) and subgroup-agnostic `subgroupAll` dot-product skip exactness across $S \in \{8..128\}$ (`432` total audited theorems across `9` modules + `AxiomAudit.lean`). | `nvfp4_qb_active_iff_top2_mag`, `signed_coarse_s4_2of4_peel_bijection_exact`, `funnel_multidtype_plane_a_and_fp64_lpb7_exact` |

---

## 9. Ordered Implementation Roadmap & Objective Verification Gates

Every phase below starts `[NOT STARTED]`. Each phase must pass its objective verification gate, clear `@watchdog-verifier`, record a clean path-scoped local `git commit` (`0` `git push`), and append receipts before the next dependent phase begins.

| Phase | Status | Disjoint Deliverable Scope | Objective Pass Gate |
| :--- | :---: | :--- | :--- |
| **Phase V.0 — Lean `4.35.0` Proofs, `gpu_vulkan/AGENTS.md` & SPIR-V Audit Harness** | `[COMPLETED]` | Author `proofs/LosslessSparseInt4/VulkanPortableRuntime.lean` (`6` primary theorems), update `AxiomAudit.lean` / `proofs/README.md` / `BUILD_AND_AXIOM_LOG.txt`; create `gpu_vulkan/AGENTS.md` and `gpu_vulkan/build_and_audit.py` skeleton (`glslc` + `spirv-val` + `spirv-dis` auditor). | `lake build` + `lake env leanchecker --fresh LosslessSparseInt4` PASS (`0` `sorryAx`, `{propext, Classical.choice, Quot.sound}` only); `build_and_audit.py` self-test passes on smoke `.comp` fixtures (rejecting injected `OpFDiv`, missing `OpNoContraction`, `u128` leak, and `> 128 B` push constants). |
| **Phase V.1 — Legacy Vulkan Scrap & Clean-Slate Direct `libvulkan` Host Core** | `[COMPLETED]` | Delete legacy `engine/src/backends/vulkan/{pipelines.rs, shaders/*.wgsl}`; remove `wgpu` and `pollster` from `engine/Cargo.toml`; implement `engine/src/backends/vulkan/{mod, loader, device_caps, allocator, pipeline_cache, command_graph}.rs` and update `gpu_vulkan.rs`. | `cargo build --offline` (`RUSTFLAGS="-D warnings"`) succeeds with `0` warnings; `device_caps.rs` probes local Vulkan device cleanly, prints `VulkanExecProfile` (Tier A/B/C, dynamic `(M, N, K)` shapes, subgroup sizes, memory heaps), and passes allocator + reusable `VkCommandBuffer` + `VK_KHR_timeline_semaphore` + `VkQueryPool` unit tests. |
| **Phase V.2 — Shared GLSL Headers (`include/` & `common/`), Stage 1 Slicer & Stage 4 Epilogues** | `[COMPLETED]` | Implement all `9` headers in `gpu_vulkan/include/*.glsl` (standalone `i32`/`i64`/`i128` isolation), all `6` helpers in `gpu_vulkan/common/*.glsl` (`Full` + `Core13` storage profiles), and `gpu_vulkan/epilogue/{activation_integer_slicer, splitk_integer_epilogue, dequant_and_csr_patch}.comp`. | `python3 -B gpu_vulkan/build_and_audit.py` PASS (`0` `spirv-val` errors, `0` cross-width header leaks, `0` `OpFDiv`, `0` missing `OpNoContraction`); bit-exact parity (`0` ULP) against HIP/CPU reference for `H_64`/`K_16` slicing, `StickyAccI64`/`StickySuperAccI128` `Split-K`, and `dequantize=True` across both `Profile_Full` and `Profile_Core13` (and `lavapipe`). |
| **Phase V.3 — Linear `GEMV` (`N <= 4`) & `GEMM` (`N >= 4`) Across All `7` Dtypes & `3` Tiers** | `[COMPLETED]` | Implement `gpu_vulkan/gemv/*.comp` (`4` shaders), `gpu_vulkan/gemm/*.comp` (`5` shaders including optional load-time linear staging), `launchers.rs` linear dispatch, and `engine/src/runtime/{plan_binder, linear_executor}.rs` Vulkan precompiled `Lsi4LinearPlan` wiring. | `build_and_audit.py` PASS across Tier A, Tier B, and Tier C builds; Cold-L3 single-layer audit (`VkQueryPool`) passes `stored_bytes < native_bytes`, `bitlock_us < native_us`, and `0` ULP / `0` greedy flip parity across all `29` non-`FP32` layer shapes + `FP32` exactness; `0` scratch unpacks, `0` host syncs. |
| **Phase V.4 — Two-Plane `LPB7` `ExactFunnel` & `O(1)` Embed Gather** | `[COMPLETED]` | Implement `gpu_vulkan/funnel/{embed_gather, funnel_pass1_dot_coop, funnel_pass2_norm_mark, funnel_pass3_exact}.comp`, zero-copy `VulkanMappedHostBuffer` `Plane-B` binding in `allocator.rs`, and `engine/src/runtime/{funnel_executor, embedding_executor}.rs` Vulkan wiring. | `build_and_audit.py` PASS (`0` float ops in `Pass-3`, `0` `u128` in non-`FP32` paths); `0` bulk D2H downloads of `Plane-A`; `0` `vkCmdFillBuffer` across `>= 100` consecutive reusable command-buffer graph replays; `0` false-negative survivor prunings and `bitlock_us < native_us` on `lm_head` across all `7` dtypes. |
| **Phase V.5 — `4`-Launch Grouped `2D`/`3D` `MoE` & Zero-Unpack `Conv1d`/`2d`/`3d`** | `[COMPLETED]` | Implement `gpu_vulkan/moe/*.comp` (`8` shaders) and `gpu_vulkan/conv/*.comp` (`4` pure-integer shaders), wire `engine/src/runtime/{moe_executor, conv_executor}.rs` for Vulkan (`Lsi4MoeGroupedPlan` & `Lsi4ConvPlan`, BDA + SSBO-offset fallback). | `build_and_audit.py` PASS (`0` `OpTypeFloat` in all `4` `conv/*.comp` shaders); `0` host syncs in `4`-launch `MoE`; `0` duplicate VRAM uploads on fused `3D` `MoE`; `0` `Lsi4Dequantize` calls when `dequantize=False`; bit-exact `Conv1d`/`2d`/`3d` and `MoE` parity vs native `.safetensors`. |
| **Phase V.55A — `pythia_410m_fp16` Parity Fix & Vendor-Neutral Vulkan `1.3` Backbone Shaders** | `[COMPLETED]` | Fix `plan_binder.rs` Vulkan `FP16` `subfmt 16` (`va_slices == 7`) routing (`0` divergences / `0` ties on `pythia_410m_fp16` + all `6` `tinyllama` checkpoints); author `gpu_vulkan/backbone/{norm_ops, rope_and_kv_cache, attention_ops, elementwise_and_router}.comp` (`10` entrypoints x `2` profiles), `allow_backbone_transcendentals` policy in `build_and_audit.py`, and thin Rust dispatch + parity tests in `launchers.rs`. | `build_and_audit.py --self-test` + `build_and_audit.py` PASS (`0` relaxation on quantized weight shaders, `<= 128 B` PC, `<= 16 KiB` shared, `0` `u128` leaks); `cargo build --release -D warnings --offline` & `cargo test --release --lib -- --skip backends::cpu` PASS across `Profile_Full` / `Profile_Core13` / subgroup `32`/`64`; `0`-div / `0`-tie parity across all `7` standard models. |
| **Phase V.55B — Zero-ROCm Pure-Vulkan End-to-End Transformer / MoE / Multimodal Runner** | `[COMPLETED]` | Build a self-contained pure-Vulkan end-to-end model executor & reusable command-buffer decode graph loop on top of `gpu_vulkan/backbone/*.comp` + quantized `Lsi4LinearPlan`/`Lsi4FunnelPlan`/`Lsi4MoeGroupedPlan`/`Lsi4ConvPlan`, eliminating KFD `<->` RADV `hipLaunchHostFunc` cross-API queue switches. | Pure-Vulkan E2E runner executes `0`-CPU decode graphs (`0` `libamdhip64.so` / `torch.cuda` dependencies) beating native Vulkan `Passthrough` and native `.safetensors` throughput with `0` free-running divergences and `0` ties. |
| **Phase V.6 — Cross-Vendor Certification Matrix, End-to-End Model Suites & Docs Sync** | `[COMPLETED]` | Run full Vulkan backend verification: `bitlock gpu-verify --backend vulkan`, `23`-case `verify_model_equivalence.py --backend vulkan`, `OLMoE-1B-7B` (`64` experts), `27`-case `verify_multimodal_and_moe_universality.py --backend vulkan`, plus Tier A / Tier B / Tier C (`LSI4_VULKAN_FORCE_TIER={a,b,c}`) and `lavapipe` CI parity; update `README.md` §7 `TODO #3`. | `23/23` standard cases + `OLMoE-1B-7B` + `27/27` multimodal/`MoE` cases achieve **`0` free-running greedy divergences, `0` ties**, `quantized_bytes < original_bytes`, `bitlock_tok_s > native_safetensors_tok_s` (Eager & Command-Buffer Graph), and identical bit-exact results across forced Tier A, Tier B, Tier C, and `Profile_Core13`. |
| **Phase V.58–V.60E — Multi-Dtype `TOPS-Cascade`, Offline Pre-Swizzle, Theorem-Conformance Audit & Single-Dtype Decode GEMV Split** | `[COMPLETED]` | Restore full multi-dtype peeled subformats (`432` Lean `4.35.0` theorems), canonical `swizzled_tile_unpack.glsl`, offline `.g_idx` sort & uniform companion pre-swizzle, `scripts/audit_math_hazards.py` (`0` unlocked hazards), and split single-dtype decode GEMV shaders (`gemv_{fp8,int8,gptq,nvfp4}_fast.comp`). | `202/202` `.spv` PASS (`20/20` `--self-test`, `bindings_unused = 0`, `math_hazard_audit = PASS`), `74/74` Cargo `--lib` tests PASS, and `23/23` Vulkan equivalence cases PASS with `1.05x–2.19x` Eager & Graph decode speedups across all `7` dtypes (`0` divergences, `0` ties). |

---

## 10. Cross-Vendor Verification & Tier-Override Matrix

To guarantee genuine portability rather than single-driver coincidence, every Vulkan test runner supports deterministic environment overrides (strictly for verification & diagnostics, never altering the default auto-probed `VulkanExecProfile`):

| Override Variable | Allowed Values | Verification Purpose |
| :--- | :--- | :--- |
| `LSI4_VULKAN_FORCE_TIER` | `auto` (default), `a`, `b`, `c` | Force Tier A (CoopMat), Tier B (IntDot), or Tier C (Core `1.3`) on capable hardware to certify `0`-ULP cross-tier equivalence on the same GPU. |
| `LSI4_VULKAN_FORCE_STORAGE` | `auto` (default), `full`, `core13` | Force `Profile_Core13` (packed `u32` storage, emulated `uvec2` `i64`, SSBO byte-offset tables without BDA) to verify MoltenVK / older mobile code paths on desktop hardware. |
| `LSI4_VULKAN_SUBGROUP_SIZE` | `auto` (default), `8`, `16`, `32`, `64`, `128` | Exercise `VK_EXT_subgroup_size_control` across multiple subgroup widths (e.g., `32` vs `64` on RADV; `8`/`16`/`32` on Intel) to prove subgroup-size-agnostic exactness. |
| `LSI4_VULKAN_LOCAL_SIZE_X` | `auto` (default), `64`, `128`, `256` | Override hardware-detected `VkSpecializationInfo` (`SpecId = 5`, `Core Rule 16`) 1D workgroup size validated against `maxComputeWorkGroupInvocations`. |
| `LSI4_VULKAN_DEVICE` | device index or substring (e.g. `llvmpipe`) | Target specific discrete, integrated, or software (`lavapipe`) Vulkan ICDs deterministically. |

### 10.1 Mandatory Vendor Compatibility Targets

| Vendor / Driver Target | Expected Default Tier (`N = 1` / `N >= 4`) | Expected Storage Profile | Special Portability Safeguards |
| :--- | :---: | :---: | :--- |
| **AMD RDNA 2/3/4 (RADV / AMDVLK)** | Tier B (`OpSDot`) / Tier A (`16x16x16` `CoopMat`) | `Profile_Full` (`BDA`, `i64`, `i8`/`i16`, `bf16` on RDNA 4) | Request `subgroupSize = 32` via `VK_EXT_subgroup_size_control` when available (`64` also supported cleanly). |
| **NVIDIA Turing / Ampere / Ada / Blackwell** | Tier B (`OpSDot`) / Tier A (`16x16x32` `i8`, `16x16x16` `f16`/`bf16`) | `Profile_Full` (`BDA`, `i64`, `i8`/`i16`) | Enforce `OpNoContraction` on chunk trees so `nvcc`/PTX driver backend never fuses `v_add` + `v_mul` into `FFMA`. |
| **Intel Arc / Xe / Xe2 (ANV / Windows)** | Tier B (`OpSDot`) / Tier A (`8x16x16` / `8x8x32` XMX `CoopMat`) | `Profile_Full` (`i8`/`i16`/`i64`/`BDA`) | Dynamic `SPEC_CM_M = 8` handling (`2` vertical tiles per `16`-row `V3LT` tile); `subgroupSize = 16` or `32`. |
| **Qualcomm Adreno 7xx / 8xx** | Tier B (`OpSDot`) / Tier B (`OpSDot`) | `Profile_Full` or `Core13` (per driver caps) | `subgroupSize = 64`/`128` handled natively by `subgroup_ops.glsl`; UMA zero-copy `HOST_VISIBLE \| DEVICE_LOCAL` `Plane-B`. |
| **Apple Silicon (MoltenVK)** | Tier C (or Tier B when Metal IntDot exposed) | `Profile_Core13` (`VK_KHR_portability_subset`, `<= 128 B` push constants, `<= 16 KiB` shared) | `0` BDA dependency, `uvec2` `64`-bit fallback if `shaderInt64` unavailable, unified memory zero-copy `Plane-B`. |
| **Arm Mali / Immortalis** | Tier B (`OpSDot`) / Tier A (Immortalis `CoopMat`) or Tier B | `Profile_Full` / `Core13` (`128`-thread WG option) | `subgroupSize = 16` maps `1:1` to `16`-row tiles; strict `<= 16 KiB` shared memory cap. |
| **Mesa `lavapipe` (CPU CI)** | Tier C (Core `1.3`) | `Profile_Core13` | Runs bit-exact unit & small-model regression suites on headless CI machines with `0` physical GPU. |

### 10.2 Phase V.6–V.68 Hardware Certification Summary (`RADV GFX1201`, Mesa `26.2.6`, Vulkan `1.4.354`)

All Phase V.6–V.68 verification suites passed under zero-ROCm pure-Vulkan isolation (`CUDA_VISIBLE_DEVICES="" env -u VIRTUAL_ENV -u CONDA_PREFIX -u LD_LIBRARY_PATH`, `rocm_libraries_loaded = []`) and ROCm-visible dual-backend cross-checks:

- **Static SPIR-V `1.6`, Dynamic `VulkanSpecConstants` (`Core Rule 16`), Math-Hazard & Unit / Cold-L3 Gates:** `236/236` `.spv` binaries (`114/236` `0 OpTypeFloat`) pass `glslc` + `spirv-val --target-env vulkan1.3` + `build_and_audit.py --enforce-spec-local-size` (`25/25` `--self-test`, `98/98` `pre_tool_guard.py` unit tests, `scripts/audit_math_hazards.py` `0` unlocked findings, `OpExecutionModeId LocalSizeId` `SpecId = 5` on `100%` of compute pipelines, `0` `#if LSI4_VK_LOCAL_SIZE_X` preprocessor branches, `<= 128 B` push constants, `<= 16 KiB` default shared memory, `0` `u128` leaks); `490/490` Lean `4.35.0` theorems (`130` Primary + `360` Supporting, including `Primary Theorems 14, 15, 16`) pass `lake build` + `leanchecker --fresh LosslessSparseInt4` (`0` `sorryAx`).
- **Phase V.67 & V.68 Pure-Integer Two-Plane `BF16` (`subfmt 31`) & `61`-Octave `StickyAccI64` Verification:**
  - `TinyLlama-1.1B` (`BF16`, Pure Vulkan): `--accuracy-mode strict` `1,678,274,528 < 2,200,119,864 B` (`-23.72%`), Eager `96.33 > 93.32 tok/s`, Graph `97.50 > 94.57 tok/s`, `0 / 96` flips, `0` ties; `--accuracy-mode compact` `1,661,057,768 < 2,200,119,864 B` (`-24.50%`), Eager `158.80 > 93.72 tok/s` (`1.69x`), Graph `162.62 > 94.52 tok/s` (`1.72x`), `0 / 96` flips, `0` ties, `rocm_libraries_loaded = []`.
  - `Qwen/Qwen3-8B` (`BF16`, `36` Layers, `GQA`, Pure Vulkan `default_spec_k = 7`): `16,381,516,776 -> 12,527,933,232 B` (`-23.52%`, `5/5` shards `bit_exact_match == true`, `outcome_lossless_match == true`, `byte_mismatches == 0`), Eager `30.87 > 17.18 tok/s` Pure Vulkan Native (`1.80x`; `> 30.47` stock `HF + PyTorch ROCm`), Graph `31.10 > 17.26 tok/s` Pure Vulkan Native (`1.80x`; `> 31.05` stock `HF + PyTorch ROCm`), `0 / 192` Eager & Graph flips, `0` ties, `rocm_libraries_loaded = []`, `scratch_unpack_launches = 0`, `stream_sync_calls = 0` (`README.md` `§8.2` Item 5 tracks the Lean-certified `Primary Theorem 16` `< 12.0 GB` byte-trim and uniform `subfmt 31` + fixed-stride `Plane-B` `50+ tok/s` follow-up).
- **`bitlock gpu-verify --backend {vulkan,both}`:** `0` dequant mismatches (`BF16` & `FP32`), `0` `ExactFunnel` greedy flips across `32,768 x 3,840` (`BF16`), `4,096 x 2,048` (`FP32`), and `2,048 x 1,024` (`FP64`), `rocm_libraries_loaded = []` on `--backend vulkan`, and `100%` pass on `--backend both`.
- **`23/23` Standard Model Equivalence (`verify_model_equivalence.py --backend vulkan`):** `7/7` primary dtypes (`tinyllama_1_1b_fp32` `81.86/83.03 > 37.89/37.95 tok/s` [`2.16x/2.19x`], `pythia_410m_fp16` `367.71/376.72 > 351.81/356.37` [`1.05x/1.06x`], `tinyllama_1_1b_bf16` `224.78/226.53 > 211.14/212.31` [`1.06x/1.07x`, `1.310x` size], `tinyllama_1_1b_fp8` `137.04/136.80 > 115.13/116.04` [`1.19x/1.18x`], `tinyllama_1_1b_w8a8_i8` `118.78/119.04 > 99.05/99.70` [`1.20x/1.19x`], `tinyllama_1_1b_gptq_int4` `133.01/134.66 > 95.75/96.71` [`1.39x–1.43x`], `tinyllama_1_1b_nvfp4 --fp4=true` `173.11/173.15 > 115.26/116.12` [`1.50x–1.53x`]) + `--disable-*` cases + `--accuracy-mode strict` cases + `--mem-max 512M` multi-chunk case pass with `outcome_lossless_match == true`, `0` free-running divergences, `0` ties, `0` scratch unpacks, `0` stream syncs, and `rocm_libraries_loaded = []`.
- **`allenai/OLMoE-1B-7B-0924-Instruct` (`64` Experts, `top_k = 8`, `--backend vulkan`):** `13,838,721,960 B -> 10,636,209,272 B` (`1.3011x`, `-23.14%`), `outcome_lossless_match == true`, `0 / 192` free-running Eager & Graph greedy divergences, `0` ties, Eager `171.31 > 166.56 tok/s` (`1.029x`), Graph `172.32 > 167.38 tok/s` (`1.030x`), `rocm_libraries_loaded = []`.
- **`27/27` Multimodal (`Conv1d`/`Conv2d`/`Conv3d`) & Diverse `2D`/`3D` `MoE` + Zero-Copy DMA-BUF (`--worker-vllm`):** All `27/27` cases (`vlm`, `audio`, `diverse_moe`, `diverse_moe_3d_fused`, `diverse_moe_3d_separate` across `BF16`, `FP16`, `FP32`, `FP8`, `INT8`, `GPTQ INT4`, `NVFP4`) pass with `0 / 2,592` free-running Eager & Graph divergences, `1.047x–1.441x` speedups (up to `1,984.42 tok/s`), `0` scratch unpacks, `0` stream syncs, plus `--worker-vllm` zero-copy PyTorch `<->` Vulkan DMA-BUF interop PASS.
- **`12/12` Cross-Vendor Override Matrix & Host ICD Audit:** All `12` hardware override profiles (`LSI4_VULKAN_FORCE_TIER` $\in \{\text{a}, \text{b}, \text{c}\}$ $\times$ `LSI4_VULKAN_FORCE_STORAGE` $\in \{\text{full}, \text{core13}\}$ $\times$ `LSI4_VULKAN_SUBGROUP_SIZE` $\in \{32, 64\}$) pass `bitlock gpu-verify --backend vulkan` and `5` representative model families (`tinyllama_1_1b_bf16`, `pythia_410m_fp16`, `tinyllama_1_1b_gptq_int4`, `vlm__bf16`, `diverse_moe__bf16`) with `cross_profile_zero_divergence = true` (`100%` bit-identical token sequences across all `12` profiles). Host `/usr/share/vulkan/icd.d/` audit confirmed only `radeon_icd.json` is installed on the certification workstation (`lavapipe` `lvp_icd` package is not installed on this host; its exact `*_tier_c_core13.spv` / `*_core13.spv` shaders without `CoopMat`, `OpSDot`, `BDA`, `shaderInt64`, or `8`/`16`-bit storage were executed directly via `LSI4_VULKAN_FORCE_TIER=c LSI4_VULKAN_FORCE_STORAGE=core13` across subgroup sizes `32` and `64` at `0` divergences).

---

## 11. Mandatory `Re-plan if:` Hard-Stop Conditions

Execution of this Vulkan implementation plan **must immediately stop and trigger a re-plan** (`@coordinator [BLOCKER]`) if any of the following conditions occur (combining Vulkan-specific triggers with the repository's governing `Re-plan if:` `1–6` invariants):

1. **Lean Proof Failure (`Core Rule 13`):** Any Phase 6.05 theorem in `Rdna4RuntimeAndSubformats.lean`, any Phase V.0 theorem in `VulkanPortableRuntime.lean`, or any `[LEAN CHECK REQUEST]` claim is refuted in Lean `4.35.0`, fails `lake build` / `lake env leanchecker --fresh LosslessSparseInt4`, or depends on `sorryAx`, custom axioms, or compiler-trusted evaluation axioms outside `{propext, Classical.choice, Quot.sound}`.
2. **Static SPIR-V / ISA Audit Violation:** Any Vulkan shader fails `spirv-val --target-env vulkan1.3`, omits `OpNoContraction` on non-contracted float reductions, emits `OpFDiv`/`OpFMod`/`OpFRem`/`Fma`/`Sqrt` in forbidden integer/decode/`Conv` shaders, exceeds `128 B` push constants or `16 KiB` minimum shared memory (`32 KiB` for gated Tier A), leaks `u128` into non-`FP32` shaders, or regresses any existing RDNA 4 `.hsaco` audit (`<= 96` VGPRs, `<= 32,768 B` `.text`, `0` True16 `.l`/`.h`, `0` spills, `0` `noinline`, `0` float-div hazards).
3. **Zero-D2H `Plane-B` Binding Violation (`Core Rule 1`):** `create_linear_plan_with_plane_b` (on HIP or Vulkan) performs any bulk D2H download of `Plane-A` instead of binding `planes_u8[:b_off]` directly in VRAM and `planes_u8[b_off..]` in host-mapped `Plane-B`, OR any load-time Tier A linear staging expands compressed tiles beyond `native_bytes`.
4. **Cold-L3 Single-Layer Speed or Size Gate Failure:** Any of the `29` non-`FP32` quantized or `ExactFunnel` layer shapes fails `stored_bytes < native_bytes` or `bitlock_us < native_us` on Cold-L3 paired GPU benchmarks (stop immediately before running `--suite fast` / `--suite all`).
5. **Greedy Token Flip or Tie Regression:** Any of the `7` freshly quantized standard checkpoints, `OLMoE-1B-7B`, or `27` multimodal/`MoE` checkpoints produces `free_running_divergences > 0` (`0` teacher-forced evaluation permitted) or non-empty `tie_break_notes` against the unmodified input `.safetensors` file on any forced Vulkan Tier (`A`, `B`, `C`) or storage profile (`Full`, `Core13`).
6. **Accumulator Precision, Modularity, or Scope Violation (`Core Rules 2 & 14`):** Any proposed Vulkan shader or runtime change introduces intra-step float/`BF16` rounding or double-rounding before the single final RNE output cast, runs unproved `StickyAccI32` on multi-tile cross-exponent `K`-loops or `FP32`-valued chunk/funnel sums, strips `StickySuperAccI128` from `FP32` / sub-`64` companion GEMM / `FP32`-I/O `MoE` paths, mixes `i32`/`i64`/`i128` definitions in one header or leaves unused bindings/helpers, degrades parallel multi-subgroup occupancy to a `1`-subgroup sequential loop, forks the on-disk `.lsi4` / `.safetensors` format, or breaks isolation of untouched backends (`CPU`, `CDNA`).

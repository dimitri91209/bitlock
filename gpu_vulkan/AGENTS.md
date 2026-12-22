# `gpu_vulkan/` Folder Rules

## Folder Rules (`1–3`)
1. **Integer-Based Repository Mandate (Zero Exceptions — see `Core Rule 1` & `Core Rule 14`):** This is an **integer-based repository** — ALWAYS use exact integer/dyadic arithmetic (`i32`/`i64`/`i128` in GLSL/Rust; arbitrary-precision Python `int` in `scripts/` & probes; `0` NumPy float sums/norms or `f32`/`f64` double-rounding; `0 OpTypeFloat` across `100%` of quantized AND unquantized `Passthrough` matrix/vector/MoE/funnel/conv/epilogue/speculative shaders; hardware floats permitted ONLY for true transcendental functions `rsqrt`/`exp`/`erf`/`sin`/`cos` inside `backbone/*.comp`).
2. **Single-Definition Headers, Width Cutoffs & Shader Isolation (see `Core Rule 2` & `Core Rule 14`):**
   - Shared headers live strictly under `gpu_vulkan/include/` (`common_types.glsl`, `sticky_int{32,64,128}_accumulator.glsl`, `integer_float_bijections.glsl`, `walsh_hadamard_integer.glsl`, `inline_outlier_strip.glsl`, `exact_funnel_bounds.glsl`, `splitk_epilogue_common.glsl`) and `gpu_vulkan/common/` (`storage_accessors.glsl`, `subgroup_ops.glsl`, `dot_and_coopmat_ops.glsl`, `packed_float_unpack.glsl`, `swizzled_tile_unpack.glsl`, `moe_common.glsl`, `ieee754_chunk_epilogue.glsl`, `fp32_u128_epilogue.glsl`); each accumulator header includes only `common_types.glsl` (`0` cross-width includes).
   - **Integer-First Intermediate Math, Zero Double-Rounding & Width Cutoffs ([ACCUMULATOR_WIDTH_REFERENCE.md](../proofs/ACCUMULATOR_WIDTH_REFERENCE.md), §2 & §3.1–3.4):** Always use exact integer arithmetic (`i32`/`StickyAccI32`/`i64`/`StickyAccI64`) for ALL matrix, vector, passthrough, reduction, and intermediate mathematics and **never** use hardware float dots (`fdot2` / float `CoopMat`) or software-emulated intermediate `FP32` bit-add trees (`rne_*_to_f32_bits_int` + `ieee_f32_add_bits_int`). Never double-round (`exact -> FP32 -> BF16/FP16` or multi-item float sums before RNE) in any shader, including `backbone/*.comp` (`add2`/`cls_pos_embed` `BF16`/`FP16` -> `StickyAccI32`; `add3`/`mean_pool_seq`/`F32`-input/`scale_add`/`depthwise_conv1d`/`layernorm` `+ bias`/`rope` `x1*c - x2*s` -> `StickyAccI64`). Use `StickyAccI32` within `< 2^29` / `W8A8` bounds (`0` unnecessary `i64`), `StickyAccI64` past §3.2 counterexamples, and `u128` strictly in `FP32`, sub-`64` companion GEMM, and `FP32`-I/O `MoE` (`0` `u128` in fast `BF16`/`FP16`, pre-quant, `Pass-1`/`2`, non-`FP32` `MoE`, `conv/*.comp`, or `backbone/*.comp`).
   - **Dtype-Split Single-Purpose Shaders:** Separate fast `BF16`/`FP16` entrypoints under `gpu_vulkan/{epilogue,gemv,gemm,moe,funnel,conv,backbone}/`, strip unused bindings/push constants (`0` unused descriptors), and emit `0` persistent float decompression buffers.
   - **`gpu_vulkan/next_gen/` Single-Responsibility Shaders, Dedicated Format ABI & `3D` MoE `CoopMat` Coverage (`Core Rules 2 & 4`, `Rule #1`):**
     - Separate `Mode 0` aligned fast-path shaders from `_multimode_ragged` shaders across `gpu_vulkan/next_gen/bf16/{gemm,gemv,moe}/` (`0` dual-decoder uber-shaders mixing `Quad-SWAR` fast decoding with general multi-mode/ragged fallback; `0` ragged-boundary `continue;` tile skips).
     - Use dedicated per-format headers and `<= 128 B` push-constant structs (`0` hijacked `reserved_zero`, `reserved_pad`, `scale_word_offset`, `csr_entries_word_off`, `tail_csr_rowptr_word_off`, `tail_csr_entries_word_off`, or `split_k_tiles_per_slice` hijacked as `deep_slice_base` / `output_slice_index`; `0` cryptic nicknames `sp0..sp3`, `bsel*`, `pack432`, `pack0e`), and provide `3D` MoE `CoopMat` coverage (`Rule #1`).
     - Register every new `.comp` shader in unlocked `gpu_vulkan/next_gen/NEXT_GEN_EXTRA_SHADERS.json` (`0` unaudited orphan `.comp` files on disk; strict hardware VGPR/ISA/zero-float caps enforced by locked `gpu_vulkan/next_gen/build_and_audit.py`), and delete each resolved debt key from `gpu_vulkan/next_gen/SLICE_CLEANUP_ALLOWLIST.json` immediately (monotonic ratchet: `0` new keys, `0` re-tags, `0` stale keys; `--strict-no-allowlist` requires `{}`).
3. **Dynamic Hardware-Detected Vulkan Specialization Sizing & Zero Preprocessor Workgroup/Wave Duplication (see `Core Rule 16`):**
   - Startup hardware detection (`device_caps.rs`) feeds `(cm_m, cm_n, cm_k, subgroup_size, storage_flags, local_size_x)` via `VkSpecializationInfo` (`constant_id = 0..5`) into `100%` of Vulkan compute pipelines (`bind_spec_constants = true`, `local_size_x_id = 5` via `LSI4_VK_DECLARE_LOCAL_SIZE_1D()` / `LSI4_VK_DECLARE_FIXED_LOCAL_SIZE_1D(FIXED_X)` and `LSI4_VK_SPEC_LOCAL_SIZE_X` / `LSI4_VK_SPEC_SUBGROUP_SIZE` in `common_types.glsl`).
   - `#if LSI4_VK_LOCAL_SIZE_X` / `#ifdef LSI4_VK_LOCAL_SIZE_X` / `#elif LSI4_VK_LOCAL_SIZE_X` preprocessor branching inside `.comp` or non-`common_types.glsl` `.glsl` bodies and duplicated wave/workgroup/tile shader bodies are strictly forbidden (enforced by `.agents/hooks/pre_tool_guard.py` and `gpu_vulkan/build_and_audit.py`).

## Static SPIR-V `1.6` / Vulkan `1.3` Audit Gates (`1–5`, `gpu_vulkan/build_and_audit.py` §5.1)
Compile via `glslc -O --target-env=vulkan1.3 --target-spv=spv1.6 -I gpu_vulkan/include -I gpu_vulkan/common`, run `spirv-val --target-env vulkan1.3`, and audit `spirv-dis` under `systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0`:
1. **Non-Contracted IEEE-754 (`OpNoContraction`):** Every `OpFAdd`/`OpFSub`/`OpFMul` in non-contracted callers (`gemv_prequant_vdot.comp`, `funnel_pass2_norm_mark.comp`, `moe_combine_rne.comp`, `ieee754_chunk_epilogue.glsl` callers) requires `OpDecorate %id NoContraction`, `0` `OpExtInst ... Fma`.
2. **Zero Division / Transcendental Hazards:** `0` `OpFDiv`/`OpFMod`/`OpFRem`/`InverseSqrt`/`Sqrt` across fast int, decode `GEMV`, `ExactFunnel` `Pass-1`/`3`, `MoE` inner loops, and `Conv` (allowed `Sqrt`: `funnel_pass2_norm_mark.comp`; `allow_backbone_transcendentals` strictly limited to `backbone/*.comp`).
3. **Zero-Float Shaders (`0 OpTypeFloat` Across `100%` of Non-Backbone Shaders):** Every shader in `gpu_vulkan/next_gen/bf16/**` (all `stage_a`, `gemv`, `gemm`, `passthrough`, `epilogue`, `embed_funnel`, `moe`, `conv`, and `speculative` shaders — `0` `allow_float` passthrough exemptions!), `gpu_vulkan/conv/*.comp`, `funnel_pass3_exact.comp`, and all `13` `U-D2P-BF16(4)` pure-integer `BF16` shaders must emit **`0` `OpTypeFloat` / float instructions** (portable `.spv` modules use pure `32`-bit `uvec2` `storageCore13` arithmetic so `OpCapability Int64` is never required on `shaderInt64 = VK_FALSE` GPUs).
4. **Hardware Limits, RADV L0 I-Cache ISA Cap, Dynamic Spec Sizing & `< 1s` Single-Shader Iteration:**
   - `OpExecutionModeId ... LocalSizeId` (`SpecId = 5`, `<= 256` desktop / `<= 128` Core-`1.3`), push constants `<= 128 B`, worst-case `OpSpecConstant`/`OpSpecConstantOp`-evaluated default shared memory `<= 16,384 B` across both `(SpecId 5 = 256, SpecId 3 = 32, SpecId 0..2 = 16)` and `(SpecId 5 = 256, SpecId 3 = 16, SpecId 0 = 8, SpecId 1..2 = 16)` (`<= 14,464 B` on `gemm_d2p_bf16_sint8_coop.comp` with `VUID-08986` `16 B`-aligned `80 B = 20 × u32` `padCols = 16` stride and `1`-limb-staged `lds_A` aliased with `lds_C`; optional `32 KiB` Tier A only when `maxComputeSharedMemorySize >= 32768`), `0` `#if/#elif LSI4_VK_LOCAL_SIZE_X` preprocessor branches, `0` unused bindings, `0` local/host paths in `OpString`/`OpSource`, `0` banned nicknames (`Core Rule 4`).
   - Critical decode/verify RADV `gfx1201` compiled ISA **`< 24 KB`** per shader (`< 32 KB` WGP L0 instruction cache; `<= 96` physical VGPRs on Stage 2 dense, `< 16 KB` ISA on Stage 3 patch epilogue, `0` giant loop unrolls).
   - **Inspect Post-ACO `gfx1201` Assembly & Both VGPR Metrics via `RADV_DEBUG=shaders,shaderstats` (`< 1s` Single-Shader Iteration):**
     - Iterate shader edits with **`< 1s` single-shader `glslc` + `spirv-val` + `RADV_DEBUG=shaders,shaderstats` (`vkCreateComputePipelines`)** — for `gpu_vulkan/next_gen/` shaders use **`python3 gpu_vulkan/next_gen/build_and_audit.py --single <shader_stem>`** (plus `--strict-no-allowlist` to audit structural/naming debt) — rather than full `240+`-shader `build_and_audit.py` rebuild loops, running full `build_and_audit.py` only after single-shader checks pass.
     - **`Pre-Sched VGPRs` vs. Post-RA Physical `VGPRs`:** `RADV_DEBUG=shaderstats` reports both `Pre-Sched VGPRs` and post-compiler physical `VGPRs` (allocated in `8`-VGPR RDNA 4 blocks across occupancy cliffs: `48 -> 32`, `64 -> 24`, `72 -> 20`, `80..96 -> 16` subgroups/SIMD). Never treat `cap - VGPRs` as free GLSL register headroom: Mesa RADV `ACO`'s post-NIR scheduler inflates `Pre-Sched VGPRs` by `+8..16` registers to hoist loads inside basic blocks, so adding live GLSL variables near a cliff either drops occupancy or throttles `ACO` load hoisting.
     - **Verify Emitted `gfx1201` ISA (`RADV_DEBUG=shaders`), Never Assume GLSL Unroll/Prefetch Codegen:** `NIR`/`ACO` frequently re-sinks manual GLSL prefetch loads back next to their consumers inside a basic block and refuses to hoist `VMEM` loads across `[[dont_unroll]]` back-edges or `subgroupBarrier()` — verify actual `global_load`/`s_clause` and `s_wait_loadcnt` placement in the disassembly. Because AMD VGPRs are not hardware-indexable, `[[dont_unroll]]` loops indexing small per-lane register sets (`a0..a3`, `bv0..bv3`, `raw0..raw3`) compile into giant `v_cndmask_b32` mux ladders, `v_mov_b32` copies, `s_wait_alu`/`s_delay_alu` stalls, and `s_cbranch_execz` `EXEC`-mask churn — check `Inverse Throughput`, `Copies`, `Branches`, and `v_cndmask_b32` / `s_wait_alu` counts in `RADV_DEBUG=shaders,shaderstats` before spending GPU benchmark runs.
   - Before proving any new GPU bit-layout in Lean 4, first run `< 1s` `RADV_DEBUG=shaders,shaderstats` on an ephemeral single-shader prototype (verifying both `Pre-Sched` & post-RA `VGPRs`, `Inverse Throughput`, `< 24 KB` ISA, and emitted `gfx1201` assembly) so Lean proof effort is never spent on a layout that hits `ACO` VGPR cliffs, `v_cndmask` mux bloat, or L0 I-cache thrashing (`Core Rule 13`).
5. **Lean Math & Integer Accumulation (`Core Rule 13`, `14` & `15`):**
   - Subgroup-agnostic (`8/16/32/64/128`) reductions, `CoopMat` tilings, `uvec2` `i64` sticky math, `OpSDot`, `umulExtended`, and atomic counters must match [`proofs/LosslessSparseInt4/VulkanPortableRuntime.lean`](../proofs/LosslessSparseInt4/VulkanPortableRuntime.lean) and, for the universal `U-D2P-BF16(4)` (`pm = 4`, `1,424 B/tile`) pure-integer `BF16` runtime, the `13`-shader `1:1` blueprint in [`proofs/LosslessSparseInt4/UniversalVulkanRuntimeComplexity.lean`](../proofs/LosslessSparseInt4/UniversalVulkanRuntimeComplexity.lean) (including `device_caps.rs` enabling `target_subgroup_size >= 16` on `d2p_*` `Tier A` `SINT8` `CoopMat` when `cmM = 8` shapes `(8,16,32)`/`(8,8,32)`/`(8,16,16)` are advertised, explicit `vkCmdPipelineBarrier` dispatches between `d2p_act_slice.comp -> d2p_act_norm_finalize.comp` and `funnel_d2p_pass1_draft.comp -> funnel_d2p_pass2a_max_lb.comp -> funnel_d2p_pass2b_filter_indirect.comp`, dual-`BFP16` `4`-pass `SINT8` + `findLSB(maskW | maskX)` on `gemv_gemm_bf16_passthrough_int.comp`, and unified `StickyAccI64` single-step `BF16` RNE combine in `moe_topk_route_combine.comp` across arbitrary `BF16` router scales and `k >= 1`); `0` intra-step float rounding or double-rounding before the final RNE output cast, and `0` findings in `scripts/audit_math_hazards.py`.
   - **Pure-Integer Outlier & `Passthrough` Routing (`Core Rule 15`):** All active Vulkan shaders (`gpu_vulkan/next_gen/bf16/**` and `U-D2P-BF16(4)` `d2p_*`, `0 OpTypeFloat`) run `100%` pure-integer inner dots (`OpSDot` / `SINT8` `CoopMat`) and merge `64K`-chunked `Row-CSR` in exact `StickyAccI32`/`StickyAccI64`/`StickySuperAccI128` integer/dyadic arithmetic before the single final IEEE-754 `RNE` cast. Unquantized `Passthrough` shaders exist strictly for `0`-flip exactness verification on identical pure-integer Vulkan paths (and unquantizable `1D`/tiny tensors) and must never emit `OpTypeFloat` / `fdot2` / float `CoopMat` instructions (speed is measured against native unquantized HF/PyTorch per `Rule #1`).

## Re-plan if (`1–3`):
1. Any shader fails `spirv-val`, omits `OpNoContraction` on non-contracted float reductions, emits `OpTypeFloat` in `gpu_vulkan/next_gen/bf16/**` (including `passthrough`) / `conv/*.comp` / `funnel_pass3_exact.comp` / `U-D2P-BF16(4)` shaders, emits `OpFDiv`/`OpFMod`/`OpFRem`/`Fma`/`Sqrt` in forbidden shaders, exceeds `128 B` push constants / `16 KiB` shared memory / `24 KB` critical decode-verify RADV ISA, or leaks `u128` into non-`FP32` shaders.
2. Any `29` quantized/`ExactFunnel` layer fails Cold-L3 `stored_bytes < native_bytes` or `bitlock_us < native_us` on `RADV GFX1201`.
3. Any shader/runtime edit double-rounds before final RNE, misuses `StickyAccI32` on multi-tile cross-exponent loops, strips `StickySuperAccI128` from `FP32`/companion/`FP32`-I/O `MoE`, mixes `i32`/`i64`/`i128` headers, drops to `1`-subgroup occupancy, forks `.lsi4`/`.safetensors`, or breaks `CPU`/`CDNA` isolation.

---

## Troubleshooting & Preventing Vulkan Shader Bloat

> [!NOTE]
> **Advisory Reference Only — Never Drift From the Plan:** The items below are strictly **suggestions, examples, and ideas** to help diagnose and manage SPIR-V / ISA / VGPR bloat. They are **not** mandates and must **never** be used as justification to drift from `implementation_plan.md` or override any repository rule (`Rule #1`, `Core Rules 1–16`, or `gpu_vulkan/AGENTS.md` §1–5).

Use this guide when diagnosing or reducing SPIR-V binary inflation, hardware instruction cache (I-cache) bloat, unexpected loop unrolling, or VGPR spikes (e.g., ~70 VGPR kernels jumping past 96–100+ VGPRs). Because many kernels rely on dynamic dispatch and runtime parameters, treat these items as diagnostic checks and tuning levers rather than strict mandates.

---

### 1. Three-Stage Diagnostic Workflow

Before changing shader logic, isolate which compilation stage introduced the bloat:

1. **Stage 1 — Frontend & Offline SPIR-V (`glslang` / `DXC` / `Slang` / `spirv-opt`):**
   Disassemble the emitted `.spv` binary before driver compilation:
   ```bash
   spirv-dis shader.spv > shader.spvasm
   ```
   * **Check loop headers:** Search for `OpLoopMerge`. Confirm rolled loops still carry `DontUnroll`. If the loop is already gone in `.spvasm`, either the frontend AST unrolled it or `spirv-opt` ran `--loop-unroll`.
   * **Check inlining & block size:** If helper logic appears duplicated many times inside `main()`, multi-site inlining or `spirv-opt -O` / `-Os` (`--inline-entry-points-exhaustive`) expanded the bytecode and merged temporary variable lifetimes into one large scope.
   * **Check `OpSelect` chains:** Long runs of `OpSelect` usually indicate dynamic indexing into a local `const` lookup array or small register array.

2. **Stage 2 — Driver Lowering & Unroll Verification (SPIR-V -> Hardware ISA):**
   Inspect driver-compiled statistics via `VK_KHR_pipeline_executable_properties` (`vkGetPipelineExecutableStatisticsKHR` / `vkGetPipelineExecutableInternalRepresentationsKHR`) or offline via Radeon GPU Analyzer:
   ```bash
   rga -s vk-spv-offline -c <target_asic> --isa out.isa --livereg out.livereg -a stats.csv shader.spv
   ```
   * **Confirm whether the driver ignored `DontUnroll`:** Check `out.isa` for loop backedge branches (e.g., `s_cbranch_*`) vs. back-to-back repeated memory/ALU blocks. If `.spvasm` had `DontUnroll` but `out.isa` has no loop backedge, something inside the loop body forced the backend to unroll anyway (see Section 3).
   * **Check spill & I-cache thresholds:** Verify `SCRATCH_MEMORY == 0` (`spill_bytes == 0`) and check whether total ISA bytes exceed ~32 KB (typical L0 I-cache capacity).

3. **Stage 3 — Live-Register & Scheduling Analysis (`out.livereg`):**
   If the loop remained rolled in `out.isa` yet VGPR usage still spiked:
   * **Global load hoisting:** Look for clusters of `buffer_load_*` / `global_load_*` grouped together at the top of a block before their results are consumed by ALU ops (see Section 4).
   * **Uniformity breakdown (SGPR -> VGPR promotion):** Check `USED_SGPRS` vs. `USED_VGPRS`. Low SGPR usage paired with many `v_mov` / vector 64-bit address calculations means wave-uniform values failed uniformity analysis and spilled into VGPRs (see Section 5).

---

### 2. Symptom-to-Cause Triage Table

| Symptom | Likely Cause | Candidate Levers |
|---|---|---|
| `.spv` size spikes; single massive basic block in `main()` | `spirv-opt -O` / `-Os` running exhaustive inlining and offline loop unrolling | Replace `-O` with targeted passes; consolidate multi-site helper calls (`Section 6`) |
| Driver ignores `[[dont_unroll]]` and unrolls to 100+ VGPRs | Non-constant indexing into local arrays, `const` LUTs, `[2][N]` `shared` arrays, or matrix tile arrays | Bit-window extraction, `shared` memory scratch/LUTs, 1D offsets, or 2-level loops (`Section 3`) |
| VGPRs jump by 20–50+ even though loop stays rolled | Instruction scheduler hoisting independent global loads into flight simultaneously | Fence self-contained phases with `subgroupBarrier()` or serialize `barrier()` staging (`Section 4`) |
| High VGPR burn in pointer, stride, or metadata setup | Runtime `/`, `%`, or `switch` logic breaking uniformity analysis ("vectorization tainting") | Hint scalar uniformity via `subgroupBroadcastFirst()` (`Section 5`) |
| 2x VGPR burn & long ALU chains inside bit-manipulation loops | Extended live ranges of `uint64_t` / `int64_t` intermediates or unpacked arrays across iterations | Narrow to 32-bit `uint` words before loop backedges; unpack slice-by-slice (`Section 5`) |
| ISA exceeds ~32 KB I-cache in dynamic dispatch kernels | Large `switch` blocks inside hot loops or local `const` tables expanding to `v_cndmask` trees | Hoist dispatch outside hot loops, normalize block inputs, or move LUTs to `shared` (`Section 3`, `Section 6`) |

---

### 3. Preventing Unintended Loop Unrolls

In SPIR-V, `OpLoopMerge ... DontUnroll` is an advisory hint. Frontends can drop `#pragma` hints before SPIR-V emission, and driver backends (`LLPC`, `ACO`, `NV`) will override `DontUnroll` whenever keeping a loop rolled would require unsupported dynamic VGPR indexing.

* **Use SPIR-V-Backed Loop Attributes Over `#pragma`:**
  * **GLSL (`glslang`):** `[[dont_unroll]]` or `[[unroll, partial_count(N)]]` (requires `GL_EXT_control_flow_attributes` / `attributes2`).
  * **HLSL (`DXC -spirv`):** `[loop]` or `[fastopt]` (note: `[unroll(N)]` frequently lowers to full `Unroll` in DXC's SPIR-V backend).
  * **Slang:** `[loop]` for SPIR-V `DontUnroll`, `[unroll(N)]` for bounded unrolling (`[ForceUnroll]` expands in the AST prior to SPIR-V).
* **Eliminate Dynamic Indexing into Local Register Arrays:**
  GPUs generally cannot index the VGPR file dynamically without slow indirection (`v_movrel`) or scratch spilling, so compilers aggressively unroll any loop containing `local_arr[runtime_idx]`.
  * *Alternatives:* Keep small sub-word lanes packed in `uint32_t` / `uvec2` / `uvec4` registers and extract dynamically with bitwise shifts (`(packed >> (idx * width)) & mask`), or move per-lane/per-workgroup scratch arrays into `shared` memory (LDS).
* **Move Runtime-Indexed `const` Lookup Tables to `shared` Memory:**
  Indexing a shader-scope `const uint32_t lut[N]` with runtime data inside a loop typically compiles into deep `OpSelect` / `v_cndmask` cascades per iteration, inflating both ISA size and live VGPRs. Initializing `shared uint32_t s_lut[N]` once at workgroup entry (`if (gl_LocalInvocationIndex < N) ...; barrier();`) keeps lookups compact and dynamic.
* **Flatten 2D Ping-Pong `shared` Buffers to 1D:**
  Declaring `shared uint32_t s_buf[2][BLOCK_SIZE]` and indexing `s_buf[step & 1u][i]` often triggers a heuristic 2x loop unroll in NIR/LLVM to resolve `[0]` and `[1]` statically, doubling live staging registers. Flattening to `shared uint32_t s_buf[2 * BLOCK_SIZE]` and computing `uint base = (step & 1u) * BLOCK_SIZE;` avoids that unroll trigger.
* **Split Outer Dynamic Loops from Inner Constant-Indexed Tile Loops:**
  Hardware cooperative matrix arrays (`acc[M][N]`) map directly to fixed VGPR slices and require compile-time constant indices. Keep the outer stream/block loop marked `[[dont_unroll]]` and mark only the small fixed inner `[M][N]` tile loops `[[unroll]]` so matrix indices resolve statically without unrolling the outer loop.
* **Opaque Trip-Count Fallback:**
  If a loop contains no dynamic register-array indexing and the driver still overrides `[[dont_unroll]]` because the upper bound `N` is a small compile-time constant, adding a zero-valued runtime push constant (`i < N + pc.zero`) prevents constant-trip-count unrolling.

---

### 4. Controlling Load Hoisting & Staging Bloat with Barriers

Backend schedulers default to latency-hiding mode: if an unrolled or sequential block contains 8–16 independent `uint32_t` / `uvec4` global loads, the compiler often hoists all of them above the ALU consumers, keeping 32–64 destination VGPRs alive at once.

* **Phase Fencing with `subgroupBarrier()`:**
  Inserting `subgroupBarrier()` (`GL_KHR_shader_subgroup_basic`) between two self-contained load-and-compute phases creates a compiler code-motion fence (`OpControlBarrier Subgroup`) with negligible hardware cost (no LDS flush or cross-wave synchronization). It prevents Phase 2 global loads from hoisting into Phase 1's peak temporary registers.
  * *Caveat:* Consume temporary variables before the barrier—anything referenced both before and after the barrier is pinned alive across it.
* **De-overlapping Global->`shared` Prefetch When Register-Starved:**
  Because standard SPIR-V stages Global-to-`shared` copies through VGPRs, double-buffered prefetch holds next-tile staging registers live across active compute and `barrier()`. If those staging VGPRs push a kernel across an occupancy cliff, test serializing compute and staging with a second `barrier()`:

```glsl
#extension GL_EXT_control_flow_attributes : require

[[dont_unroll]]
for (uint k = 0u; k < num_blocks; ++k) {
    uint curr_off = (k & 1u) * BLOCK_WORDS;

    // Phase 1: Consume current shared block; temporaries die before the barrier
    consume_block_from_lds(curr_off);

    // Scheduling fence: prevents next block's global loads from hoisting into Phase 1
    barrier();

    // Phase 2: Stage next block Global -> VGPR -> shared after Phase 1 temporaries free
    if (k + 1u < num_blocks) {
        uint next_off = ((k + 1u) & 1u) * BLOCK_WORDS;
        stage_global_to_lds(k + 1u, next_off);
        barrier();
    }
}
```
  * *Tradeoff:* Cuts peak VGPR pressure by ~16–32 registers in exchange for disabling memory-load overlap across compute.
  * *Uniformity Safety:* Only execute `barrier()` in workgroup-uniform control flow and `subgroupBarrier()` in subgroup-uniform control flow; divergent barriers can hang hardware waves.

---

### 5. Trimming VGPR Pressure in Dynamic & Bit-Heavy Kernels

* **Keep Uniform Metadata & 64-Bit Pointers in SGPRs (`subgroupBroadcastFirst`):**
  Runtime integer divisions, modulo operations, and complex descriptor decoding often defeat compiler uniformity analysis, causing wave-uniform 64-bit buffer device addresses (`VK_KHR_buffer_device_address`), strides, bit-widths, and loop counters to promote into VGPRs. Wrapping subgroup-uniform values in `subgroupBroadcastFirst(val)` (`GL_KHR_shader_subgroup_ballot`) allows the backend to keep base pointers and metadata in scalar registers (SGPRs) while computing only the per-lane byte/word offset in a 32-bit `uint` VGPR.
* **Contain `uint64_t` / `int64_t` Live Ranges:**
  Each live 64-bit variable occupies 2 VGPRs and expands shifts/adds/multiplies into multi-instruction carry chains on 32-bit GPU ALUs. Scope 64-bit variables tightly inside the immediate block that needs wide precision, narrow or pack state back to 32-bit `uint` / `uvec2` words before crossing loop backedges, and consider `uaddCarry()` / `umulExtended()` when only transient carry or upper-32-bit capture is needed.
* **Unpack Bitstreams Just-In-Time rather than Eagerly:**
  Expanding an entire packed block (e.g., 32–256 narrow elements) into 32-bit registers up front creates a steep VGPR spike. Staging raw packed `uint32_t` words in `shared` memory (or a compact `uvec4`) and extracting slices via shifts / `bitfieldExtract()` immediately adjacent to accumulation keeps unpacked lifetimes down to a few instructions.
* **Pack Loop-Carried Sub-32-Bit State & Recompute Cheap Offsets:**
  Loose `uint8_t` / `uint16_t` variables carried across loop iterations may still occupy full 32-bit VGPR slots depending on backend register allocation; packing multiple small counters or flags into a single `uint32_t` across backedges reliably saves registers. Similarly, recomputing 1-cycle shifts, masks, and lane offsets near each consumer is usually cheaper than caching address variables across a large loop when VGPRs are above ~64.

---

### 6. Preventing SPIR-V & I-Cache Bloat

* **Tune `spirv-opt` Passes Instead of Using `-O` / `-Os` Blindly:**
  `-O` and `-Os` enable `--inline-entry-points-exhaustive` and `--loop-unroll` by default. On register-sensitive or multi-path shaders, test targeted passes (`--ccp`, `--eliminate-dead-branches`, `--eliminate-dead-code-aggressive`, `--simplify-instructions`, `--vector-dce`) to avoid collapsing helper boundaries and inflating live ranges.
* **Consolidate Multi-Site Calls to Heavy Helpers:**
  Because SPIR-V compilers inline nearly all functions, calling a large bit-unpacking or conversion helper from multiple branches duplicates its entire instruction stream and merges worst-case temporaries. Restructuring into a single call site (or a small loop/state step) keeps `.spv` and ISA size bounded.
* **Manage Inner-Loop Dynamic `switch` Dispatch:**
  A large `switch (runtime_tag)` inside a hot inner loop forces the loop body to reserve enough VGPRs for the heaviest branch while inflating the loop body past L0 I-cache limits. Where practical:
  * Hoist the `switch` outside the hot loop so each loop variant stays compact;
  * Normalize diverse input layouts into a canonical intermediate `uint32_t` / `int32_t` chunk at block boundaries before entering the hot loop; or
  * Specialize the most frequent fast paths with `OpSpecConstant` (`layout(constant_id = X)`) + `--ccp` while leaving uncommon variants on a compact dynamic fallback path.
* **Decide When High VGPRs Actually Need Fixing:**
  * *Bandwidth / Latency-Bound Kernels:* Usually sensitive to occupancy cliffs (e.g., crossing **96 VGPRs** on 1536-VGPR Wave32 architectures or **64 VGPRs** on Wave64). Prioritize rolling loops, limiting load hoisting, and scalarizing metadata.
  * *Compute / Accumulator-Bound Kernels:* Using 100–160 VGPRs is often faster if `SCRATCH_MEMORY == 0` and the extra registers hold active tile accumulators rather than hoisted unpacking temporaries. Lock wave width explicitly via `VK_EXT_subgroup_size_control` (`32` vs `64`) so occupancy thresholds don't shift silently across driver heuristics.

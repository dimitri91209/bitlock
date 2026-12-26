# Known Issues

This document tracks verified mathematical-equivalence and runtime hazards in paused legacy modules (`gpu_amd/rdna4/`) while Vulkan `1.3+` is the sole active runtime backend. Each item below reproduces a concrete rounding-order or range divergence against the Lean 4 specification (`proofs/`) and `README.md` Roadmap Item #5 (archived AMD RDNA 4 HIP kernels).

Audit tool: [`scripts/audit_math_hazards.py`](scripts/audit_math_hazards.py)

---

## Locked RDNA 4 (`gpu_amd/rdna4/`) Kernel Issues (`0` Edits Until Unlocked)

1. **Fast `FP16` kernels apply sparse `NAT_CSR` outliers after the hardware dot product instead of inline**
   - **Locations:** `gpu_amd/rdna4/gemm/gemm_fp16_fast_mc.hpp:198` (passes literal `false` for `pre_csr_handled` in `finish_fast_float_wmma_epilogue_rdna4`), `gpu_amd/rdna4/gemv/gemv_fp16_fast.hpp:428-520` (`lds.csr_row` / `lds.csr_row_hi` merged after `fdot2`), `gpu_amd/rdna4/moe/moe_fp16_fast_mc.hpp:268,424` (`accum_moe_fast_inline_nat_csr_row8_rdna4` added after WMMA).
   - **Why it drifts:** Base compressed tiles leave `0.0` holes at sparse outlier columns during `WMMA` or `fdot2`, then add the outlier products afterward in a separate sum. Because `FP32` addition is not associative, adding large outliers after the dense sum can change rounding or cancel low bits compared to summing every term inside the native uncompressed `WMMA`/`fdot2` tree.
   - **Backing Lean Theorem:** `rdna4_cyclic_staggered_unit_prewmma_csr_and_moe_fp32_combine_exact`

2. **Explicit `__builtin_fmaf` inside non-contracted CSR and tile-scale loops**
   - **Locations:** `gpu_amd/rdna4/common/ieee754_chunk_epilogue.hpp:768,833`, `gpu_amd/rdna4/gemv/gemv_fp16_fast.hpp:331,394,416,454,488-492,638,686`, `gpu_amd/rdna4/gemv/gemv_bf16_fast.hpp:376,543`, `gpu_amd/rdna4/gemv/gemv_float_strict_fallback.hpp:306`.
   - **Why it drifts:** Calling `__builtin_fmaf(a, b, acc)` forces a single-rounded fused multiply-add even under `#pragma clang fp contract(off)`. That eliminates the intermediate rounding between `a * b` and `+ acc`, causing 1-ULP flips against separate multiply-then-add reference arithmetic and across toolchains.
   - **Backing Lean Theorem:** `noncontracted_pairwise_tree_schedule_deterministic_exact`

3. **Split `row_ps` temporary `FP32` tile scaling changes addition parenthesization on subnormal-scaled rows**
   - **Locations:** `gpu_amd/rdna4/gemm/gemm_bf16_fast_mc.hpp:219`, `gpu_amd/rdna4/gemm/gemm_fp16_fast_mc.hpp:184`, `gpu_amd/rdna4/gemv/gemv_bf16_fast.hpp`, `gpu_amd/rdna4/gemv/gemv_fp16_fast.hpp`, `gpu_amd/rdna4/moe/moe_bf16_fast_mc.hpp:216`, `gpu_amd/rdna4/moe/moe_fp16_fast_mc.hpp:144`.
   - **Why it drifts:** Splitting a row into a temporary `FP32` `64`-column tile sum and multiplying by `row_mul` later changes addition parenthesization compared to an unsplit native `FP32` dot/WMMA reduction tree. On `FP16`, `subfmt 19` (`fp16_twelve_octave_code14_bijection_exact`) fits both normal and subnormal values directly in `FP16` / `FP32` without `2^10` row prescaling or split tile accumulation.
   - **Backing Lean Theorems:** `fp16_twelve_octave_code14_bijection_exact`, `rdna4_subnormal_row_prescale_and_fp16_bias91_exact`

4. **Swizzled `FP8 E4M3` decode GEMV (`PQ_MODE == 2`) re-scans row-offset `NAT_CSR` arrays from column `0` on every `256`-column batch**
   - **Locations:** `gpu_amd/rdna4/gemv/gemv_prequant_vdot.hpp:56-101` (`decode_fused_gemv_pq_subblock_rdna4<4u>`, invoked at line 798), `gpu_amd/rdna4/gemv/gemv_prequant_vdot.hpp:619-643` (`is_csr_b64` linear scan of `csr_ro[rm_csr]..csr_ro[rm_csr + 1u]` on every `256`-column wave batch), and `gpu_amd/rdna4/gemv/gemv_prequant_vdot.hpp:905-938` (`max16(my_cnt) * 2` serial scalar outlier/scale/activation loop in the paused RDNA 4 FP8 swizzled prequant GEMV kernel).
   - **Why it regresses HIP `FP8` decode speed:** Historically, the paused HIP `mode 5` (`PQ_MODE == 2` FP8 swizzled prequant GEMV) kernel dropped eager decode on `tinyllama_1_1b_fp8` to `88.32 tok/s` vs `109.14 tok/s` for `mode 3` raw prequant GEMV because it linearly walks `csr_ro[rm]..csr_ro[rm + 1]` from column `0` on every `256`-column wave batch (`O(batches * nnz_row)` uncoalesced global loads) and runs `2 * max16(my_cnt)` serial scalar outlier steps per batch alongside an `8`-step LDS LUT unpack. On the active Vulkan `1.3+` path (`gpu_vulkan/next_gen/fp8/`, `FormatId 14`), `tinyllama_1_1b_fp8` reaches `119.43 tok/s` vs `85.99 tok/s` HF/PyTorch eager and `114.09 tok/s` HF/PyTorch graph (`13.08%` shrink, `0` flips, `0` ties in [`benchmarks/canonical_benchmark_results.json`](benchmarks/canonical_benchmark_results.json)). Replacing the quadratic row-offset scan in `gemv_prequant_vdot.hpp` with inline pre-dot outlier strips or monotonic wave CSR cursors is deferred while `gpu_amd/rdna4/` remains paused (Roadmap Item #5).
   - **Backing Lean Theorems:** `eight_octave_de3_tile_bijection_and_byte_bounds`, `sparse_tops_amortization_law`

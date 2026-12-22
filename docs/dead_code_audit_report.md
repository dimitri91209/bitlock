# Dead Code & Core Rule 2 Audit Report

Updated after **Wave 1 + Wave 2 dead-code cleanup, `unwired/` rescue pass, locked pass (`27e0ba3`), and deferring all remaining audit items**.

- **Machine-readable table:** [`docs/dead_code_audit.tsv`](dead_code_audit.tsv)
- **Tracked remaining rows:** **193** (`181` `deferred`, `8` `kept_unwired`, `4` `commented_out`, **`0` active pending items**)
- **Total est. LOC (all deferred / kept / commented):** **10,079 lines** (`9,188` deferred)

## Completed Since `dfd403c` (`PRE DEAD CODE CLEANUP`)
- **Wave 1 (`41` items):** `#if 0` / disabled `PQ_MODE==0` blocks (`A15-003..005`, `A15-026`, `A5-002`), zero-caller GLSL helpers (`A15-006..018`), zero-caller Rust (`A14-*`, `A13-001/002`, `A4-002/003/020/023/029/033/036`), and rescued useful code into [`unwired/`](../unwired/README.md) & `engine/src/backends/vulkan/interop/`.
- **Wave 2 (`32` items):** `A6-007/008/009/015/016`, `A7-001/002/003`, `A4-001` (`config_yaml.rs`), `A4-005..012/014/017..019/024/026/030/037`, and Python backward-compat aliases `A3-003..009`.
- **Locked pass (`3` items, `#unlocktests`):** `A15-001` (`gemm_bf16_mode_a_bitnest1r_coop.{comp,spv}`), `A15-002` (`act_norm_16subblock_bf16.{comp,spv}`, `oracle_tests.rs` updated to `act_preslice_bf16.spv`), and `A3-002` (`_checkpoint_uses_fp32_weights`).
- **Deferred (`181` items, `9,188` est. lines):** All remaining GLSL shader dedup (`A15-019..025`), live Rust/Python dedup, legacy `deprecate` items, paused `backends/hip/` items, locked verification items, and small low-risk items — deferred with original `was ...` actions preserved in the TSV.

## Summary Breakdown (All Remaining Tracked Rows)

### By Action / Status
| Status | Findings | Est. Cut LOC |
| --- | ---: | ---: |
| `deferred` | 181 | 9,188 |
| `kept_unwired` | 8 | 677 |
| `commented_out` | 4 | 214 |

### Deferred Breakdown
| Deferred Reason | Findings | Est. Cut LOC |
| --- | ---: | ---: |
| live code dedup deferred to preserve verified functionality | 93 | 4,587 |
| shader dedup skipped to avoid VGPR/ISA churn without runtime speedup | 7 | 2,672 |
| paused backends/hip/ | 21 | 786 |
| test-referenced legacy API deferred | 17 | 520 |
| deferred to preserve verified functionality | 36 | 450 |
| locked test/verification file | 7 | 173 |

### By Category
| Category | Findings | Est. Cut LOC |
| --- | ---: | ---: |
| `dup_primitive` | 78 | 5,577 |
| `dead_fn` | 36 | 1,735 |
| `dup_def` | 18 | 1,113 |
| `rule2_bloat` | 13 | 868 |
| `dead_branch` | 7 | 218 |
| `dead_file` | 1 | 193 |
| `legacy_shim` | 8 | 139 |
| `unused_arg` | 19 | 108 |
| `unused_env` | 5 | 68 |
| `unused_cfg` | 1 | 39 |
| `dead_type` | 7 | 21 |

### By Severity
| Severity | Findings | Est. Cut LOC |
| --- | ---: | ---: |
| `high` | 30 | 4,489 |
| `med` | 83 | 4,327 |
| `low` | 80 | 1,263 |

## Highest-Impact Deferred Items (Top 20)

| ID | Cut LOC | Category | Symbol / Key | Primary Locations | Status / Original Action |
| --- | ---: | --- | --- | --- | --- |
| `A15-019` | 1,740 | `dup_primitive` | `gemv_prequant_swiz_shared_helpers` | `gpu_vulkan/gemv/gemv_{fp8,gptq,int8,nvfp4}_fast.comp` | `deferred (shader dedup skipped to avoid VGPR/ISA churn without runtime speedup; was merge_into:gpu_vulkan/common/swizzled_tile_unpack.glsl)` |
| `A16-001` | 326 | `dead_fn` | `HipBackend::launch_*_f32 (7 dead direct-launch wrappers)` | `engine/src/backends/hip/kernel_launchers.rs:2020-2075`, `engine/src/backends/hip/kernel_launchers.rs:2152-2188`, `engine/src/backends/hip/kernel_launchers.rs:2256-2319`, (+4 more) | `deferred (paused backends/hip/; was delete)` |
| `A2-001` | 316 | `dup_def` | `KulischExact640+bf16_two_plane_oracle_*` | `engine/src/backends/vulkan/launchers.rs:23515-23830`, `engine/src/runtime/plan_binder.rs:16610-16925` | `deferred (live code dedup deferred to preserve verified functionality; was merge_into:shared_test_oracle_module)` |
| `A15-021` | 234 | `dup_primitive` | `backbone_sticky_helpers` | `gpu_vulkan/backbone/attention_ops.comp:115-228,318-324`, `gpu_vulkan/backbone/elementwise_and_router.comp:149-226,271-310`, `gpu_vulkan/backbone/norm_ops.comp:129-168,283-327,667-700`, (+1 more) | `deferred (shader dedup skipped to avoid VGPR/ISA churn without runtime speedup; was merge_into:gpu_vulkan/backbone/bf16_rne_common.glsl)` |
| `A15-023` | 223 | `dup_primitive` | `next_gen_misc_dup_helpers` | `gpu_vulkan/next_gen/epilogue/epilogue_{bitnest1r_cold_csr_rne,mode_a_swar_cold_csr_rne}.comp`, `gpu_vulkan/next_gen/embed_funnel/funnel_{bitnest1r_,}pass2_filter.comp`, `gpu_vulkan/next_gen/gemv/gemv_bf16_passthrough.comp`, (+3 more) | `deferred (shader dedup skipped to avoid VGPR/ISA churn without runtime speedup; was merge_into:gpu_vulkan/next_gen/include/common_abi.glsl)` |
| `A15-022` | 205 | `dup_primitive` | `gemv_bf16_fp16_fast_shared_helpers` | `gpu_vulkan/gemv/gemv_bf16_fast.comp:59-74,165-224,638-677,968-993,2298-2345`, `gpu_vulkan/gemv/gemv_fp16_fast.comp:133-139,1362-1382,1471-1496`, `gpu_vulkan/gemv/gemv_passthrough_int.comp:125-131,166-214,250-309`, (+1 more) | `deferred (shader dedup skipped to avoid VGPR/ISA churn without runtime speedup; was merge_into:gpu_vulkan/common/ieee754_chunk_epilogue.glsl)` |
| `A10-010` | 180 | `rule2_bloat` | `VulkanBf16TwoPlaneMoeExpertsPlan::record_into_graph` | `engine/src/runtime/moe_executor.rs:1077-3068` | `deferred (live code dedup deferred to preserve verified functionality; was merge_into:split_record_into_graph_subhelpers)` |
| `A2-002` | 165 | `dup_def` | `FormatId+Buffer1Header+Buffer2Header+BUF1_FLAG_*` | `engine/src/next_gen_codec/binary_format.rs:17-69`, `engine/src/next_gen_codec/binary_format.rs:173-387`, `engine/src/next_gen_runtime/abi.rs:23-153`, (+1 more) | `deferred (live code dedup deferred to preserve verified functionality; was merge_into:engine/src/next_gen_runtime/abi.rs)` |
| `A12-002` | 160 | `rule2_bloat` | `multi_chunk_row_slice_loop` | `engine/src/runtime/plan_binder.rs:11220-11294`, `engine/src/runtime/plan_binder.rs:11359-11429`, `engine/src/runtime/plan_binder.rs:11468-11531`, (+2 more) | `deferred (live code dedup deferred to preserve verified functionality; was merge_into:collect_multi_chunk_items)` |
| `A5-006` | 150 | `dup_primitive` | `exact_funnel_lm_head_pass123_argmax_record` | `engine/src/next_gen_runtime/embed_and_lm_head.rs:243-394`, `engine/src/next_gen_runtime/embed_and_lm_head.rs:475-625` | `deferred (live code dedup deferred to preserve verified functionality; was merge_into:embed_and_lm_head_record_funnel_passes)` |
| `A6-001` | 132 | `dead_fn` | `encode_float_chunk_f64` | `engine/src/codec/cascade_selector.rs:164-295` | `deferred (deferred to preserve verified functionality; was delete)` |
| `A15-020` | 130 | `dup_primitive` | `bf16_two_plane_coop_and_load_helpers` | `gpu_vulkan/gemm/gemm_bf16_two_plane_sint8_coop.comp:140-257`, `gpu_vulkan/moe/gemm_bf16_two_plane_sint8_coop_moe.comp:131-248`, `gpu_vulkan/funnel/funnel_bf16_two_plane_pass1_draft.comp:120-147,386-397`, (+3 more) | `deferred (shader dedup skipped to avoid VGPR/ISA churn without runtime speedup; was merge_into:gpu_vulkan/common/bf16_two_plane_common.glsl)` |
| `A2-003` | 113 | `dup_def` | `moe_staging_upload_and_worklist_setup` | `engine/src/runtime/moe_executor.rs:5664-5776`, `engine/src/runtime/moe_executor.rs:6147-6259` | `deferred (live code dedup deferred to preserve verified functionality; was merge_into:moe_executor_helper)` |
| `A6-002` | 112 | `dead_fn` | `encode_float_chunk` | `engine/src/codec/cascade_selector.rs:449-560` | `deferred (test-referenced legacy API deferred; was deprecate)` |
| `A9-008` | 110 | `rule2_bloat` | `exec_vulkan_linear_plan_with_loc+exec_vulkan_multi_chunk_plan_with_loc` | `engine/src/runtime/linear_executor.rs:8080-8209`, `engine/src/runtime/linear_executor.rs:8214-8337` | `deferred (live code dedup deferred to preserve verified functionality; was merge_into:exec_vulkan_plan_common)` |
| `A14-012` | 109 | `dup_primitive` | `wrap_single_swiz_v3_payload_strict_dup` | `engine/src/backends/vulkan/launchers.rs:22726-22834`, `engine/src/backends/vulkan/launchers.rs:22839-22947` | `deferred (live code dedup deferred to preserve verified functionality; was merge_into:launchers_test_strict_dispatch_helper)` |
| `A15-024` | 106 | `dup_primitive` | `accum_pair_strict_and_sparse3mode` | `gpu_vulkan/gemm/gemm_dyadic_strict_fallback.comp:103-148`, `gpu_vulkan/gemv/gemv_float_strict_fallback.comp:114-134,421-444`, `gpu_vulkan/moe/moe_dyadic_strict_fallback.comp:132-152`, (+1 more) | `deferred (shader dedup skipped to avoid VGPR/ISA churn without runtime speedup; was merge_into:gpu_vulkan/common/fp32_u128_epilogue.glsl)` |
| `A7-005` | 105 | `dup_def` | `lsi4_linear_exec_{bf16,f16,f32}` | `engine/src/runtime/c_abi_exports.rs:1844-1898`, `engine/src/runtime/c_abi_exports.rs:1907-1961`, `engine/src/runtime/c_abi_exports.rs:1970-2024` | `deferred (live code dedup deferred to preserve verified functionality; was merge_into:engine/src/runtime/c_abi_exports.rs::exec_linear_typed)` |
| `A6-003` | 103 | `dead_fn` | `encode_nvfp4_chunk` | `engine/src/codec/cascade_selector.rs:720-822` | `deferred (test-referenced legacy API deferred; was deprecate)` |
| `A12-004` | 100 | `rule2_bloat` | `create_linear_plan_with_plane_b_loc_arms` | `engine/src/runtime/plan_binder.rs:14290-14406`, `engine/src/runtime/plan_binder.rs:14408-14506` | `deferred (live code dedup deferred to preserve verified functionality; was merge_into:bind_split_plane_b_for_loc)` |

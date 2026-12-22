# `unwired/` — Saved Unwired Building Blocks

Reusable, non-trivial code kept out of active production paths during dead-code cleanup.
Sorted by **language → purpose → op**.

> Note: Code directly inside `unwired/` is archival/standalone and is **not** compiled by `cargo` or `build_and_audit.py`. The 3 Rust Vulkan interop modules below stay under `engine/src/backends/vulkan/interop/` so `cargo check` keeps them continuously type-checked with zero silent bit-rot (no duplicate copies per `Core Rule 2`).

## Directory Layout

```text
unwired/
├── README.md
├── glsl/
│   └── common/
│       ├── reductions/
│       │   └── vk_wg_reduce_sum_i32.glsl          # A15-011: subgroup-agnostic exact i32 workgroup sum
│       └── sticky_i32/
│           └── sticky_i32_from_s64.glsl           # A15-016: pure-u32 uvec2 s64 -> StickyAccI32
├── python/
│   └── runtime/
│       └── nextgen_runner.py                      # A3-001: zero-PyTorch/ROCm ctypes runner for liblsi4.so
└── rust/
    ├── codec/
    │   └── swizzled_scale_inspect/
    │       └── extract_swizzled_plane_emax_exp8.rs # A6-006: pure-bit exact pow2 e_max[16] extractor
    └── runtime/
        └── subfmt20_transcode/
            └── transcode_subfmt20_to_dual16b.rs   # A11-002: subfmt 20 -> dense DUAL_16B_INT8 transcoder
```

## Inventory

| Language | Purpose / Op | Path | Audit ID | Origin | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `glsl` | `common/reductions` | [`vk_wg_reduce_sum_i32.glsl`](glsl/common/reductions/vk_wg_reduce_sum_i32.glsl) | `A15-011` | `gpu_vulkan/common/subgroup_ops.glsl` | Two-level exact signed `i32` workgroup reduction (`S in {8,16,32,64,128}`, fast single-subgroup path). |
| `glsl` | `common/sticky_i32` | [`sticky_i32_from_s64.glsl`](glsl/common/sticky_i32/sticky_i32_from_s64.glsl) | `A15-016` | `gpu_vulkan/next_gen/include/sticky_i32.glsl` | Pure-`u32` `uvec2` signed 64-bit -> canonical `< 2^29` `StickyAccI32` with sticky folding (Lean-backed `sticky_i32_from_s64_lt48`). |
| `python` | `runtime` | [`nextgen_runner.py`](python/runtime/nextgen_runner.py) | `A3-001` | `integrations/lsi4_hf/nextgen_runner.py` | Zero-PyTorch / zero-ROCm `ctypes` wrapper (`NextGenVulkanRunner`) around live `liblsi4.so` `lsi4_nextgen_*` C-ABI exports. |
| `rust` | `codec/swizzled_scale_inspect` | [`extract_swizzled_plane_emax_exp8.rs`](rust/codec/swizzled_scale_inspect/extract_swizzled_plane_emax_exp8.rs) | `A6-006` | `engine/src/codec/gpu_execution_metadata.rs` | Pure-bit exact `e_max[16]` extractor from `TILE_SCALE_{EXP8,F32,BF16}_16` scale regions (returns `None` on non-pow2/negative). |
| `rust` | `runtime/subfmt20_transcode` | [`transcode_subfmt20_to_dual16b.rs`](rust/runtime/subfmt20_transcode/transcode_subfmt20_to_dual16b.rs) | `A11-002` | `engine/src/runtime/plan_binder.rs` | Bit-exact transcoder from `TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4` (subfmt 20) to dense `TILE_SUBFMT_DUAL_16B_INT8`. |

## Cross-Referenced Live-Compiled / Quarantined Locations

To avoid duplicate definitions (`Core Rule 2`) and bit-rot, these live elsewhere:

- **Rust (compiled, unwired — `engine/src/backends/vulkan/interop/`):**
  - `external_memory_host.rs` (`A14-002`): `VulkanMappedHostBuffer::import_host_pointer_zero_copy` (`VK_EXT_external_memory_host`)
  - `external_semaphore.rs` (`A14-017`): `VulkanBackend::{create_external_semaphore, submit_graph_timeline_with_ext}` (`VK_KHR_external_semaphore_fd`)
  - `sync2_barriers.rs` (`A14-009`): `VulkanCommandGraph::cmd_buffer_barrier2` (`VkBufferMemoryBarrier2`)
- **Rust (still called by locked `engine/tests/exhaustive_parity.rs`):**
  - `engine/src/codec/cascade_selector.rs`: `encode_float_chunk_f64` (`A6-001`) + `pack_pass_counts` (`A6-004`) — kept in place because `encode_float_chunk` (`A6-002`) is exercised by `exhaustive_parity.rs`.
- **GLSL / SPIR-V (quarantined offsite backup — `gpu_vulkan/dead_shaders/`):**
  - `spec_tree_verify_and_kv_compact.{comp,spv}` (`A4-034`, `A4-035`) — retired Twin-Tree verify/KV compaction shader.

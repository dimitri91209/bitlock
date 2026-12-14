// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Vendor-neutral Vulkan `1.3+` / SPIR-V `1.6` compute execution backend
//! (`engine/src/backends/vulkan/`).
//!
//! Submodules are arranged in strict chronological lifecycle order mirroring `engine/src/backends/hip/`:
//! 1. `loader`: Dynamic `libloading` loader (`libvulkan.so.1` / `vulkan-1.dll` / `libMoltenVK.dylib`),
//!    exact Vulkan `1.3+` C-ABI structures, and `VkInstanceTable` / `VkDeviceTable` dispatch tables.
//! 2. `device_caps`: Physical device scoring, core `1.3` + KHR/EXT capability/extension probing,
//!    `VK_KHR_cooperative_matrix` shape enumeration, deterministic 3-tier `VulkanExecProfile`, and
//!    `VK_EXT_memory_budget` `mem_info()`.
//! 3. `allocator`: Bounded `VkDeviceMemory` slab/sub-allocator (`VulkanDeviceBuffer`), persistent
//!    `HOST_VISIBLE | HOST_COHERENT` `VulkanMappedHostBuffer` for `ExactFunnel` `Plane-B`, zero-copy
//!    DMA-BUF foreign GPU interop (`PtrLocation::HipDevice`), `VulkanStreamWorkspace`, and
//!    persistent weight handles.
//! 4. `pipeline_cache`: SPIR-V `1.6` `.spv` loader, specialization constant binder, subgroup-size
//!    control, persistent `VkPipelineCache`, and push-descriptor / descriptor-ring management.
//! 5. `command_graph`: Reusable `VkCommandBuffer` graph recorder (`vkCmdPipelineBarrier2`),
//!    `VK_KHR_timeline_semaphore`, external semaphore fd interop, and `VkQueryPool` hardware timing.
//! 6. `launchers`: Thin `VulkanBackend` host facade and `GpuVerifyBackend` trait adapter.
//!
//! Used by: `crate::backends`, `crate::runtime`, `crate::verification`, and `crate::gpu_vulkan`.
//! Calls: Re-exports canonical items from the 6 submodules and `crate::backends::traits`.

pub mod loader;
pub mod device_caps;
pub mod allocator;
pub mod pipeline_cache;
pub mod command_graph;
pub mod launchers;

pub use crate::backends::traits::{
    BackboneBufSlice, GpuBackboneBackend, GpuLaunchTiming, GpuVerifyBackend, GpuWeightHandle,
};
pub use allocator::{
    VulkanActCacheState, VulkanBuffer, VulkanDeviceBuffer, VulkanForeignBufferCache,
    VulkanImportedDmabuf, VulkanMappedHostBuffer, VulkanNativeBf16Weights, VulkanNvfp4Weights,
    VulkanSlabAllocator, VulkanStreamWorkspace, VulkanFullBf16Weights,
    VulkanFunnelPlaneAWeights, VULKAN_BUFFER_ALIGN,
};
pub use command_graph::{
    HipExtSemSubmitOutcome, VulkanCapturedHostNode, VulkanCommandGraph, VulkanCommandGraphRing,
    VulkanCommandGraphSlot, VulkanExternalSemaphore, VulkanHipSemaphoreRing,
    VulkanTimelineSemaphore, VulkanTimestampQueryPool,
};
pub use device_caps::{
    CoopMatShape, VulkanCoopMatShape, VulkanDeviceCaps, VulkanExecProfile, VulkanMemoryTypes,
    VulkanProfileOverrides, VulkanStorageProfile, VulkanTier, VULKAN_STORAGE_FLAG_16BIT,
    VULKAN_STORAGE_FLAG_8BIT, VULKAN_STORAGE_FLAG_BDA, VULKAN_STORAGE_FLAG_BFLOAT16,
    VULKAN_STORAGE_FLAG_FLOAT16, VULKAN_STORAGE_FLAG_INT64,
};
pub use loader::{
    PfnVkCmdDispatchIndirect, VkDispatchIndirectCommand, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
    VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
};
pub use launchers::{
    select_vulkan_policy_a_tiers, Bf16TwoPlaneBatchLinearItem, Bf16TwoPlaneScratchPool, VulkanBackend,
    VulkanLaunchTiming, VulkanMoeExpertEntry, VulkanMoeFamily, VulkanMoeProjDesc,
    VulkanMoeSlabBuilder, VulkanSwizzledPlaneDispatch, BF16_TWO_PLANE_FUSED_MAX_N, BF16_TWO_PLANE_MAX_N_CHUNK, VK_MOE_AUX_BIAS, VK_MOE_AUX_CSR,
    VK_MOE_AUX_G_IDX, VK_MOE_AUX_PASSTHROUGH, VK_MOE_AUX_QZEROS, VK_MOE_AUX_SCALE,
    VK_MOE_AUX_STRICT, VK_MOE_AUX_TILE_DIR, VK_MOE_DOWN_DIRECT_WRITE_Y,
    VK_MOE_DOWN_HAS_DOWN_SCALE, VK_MOE_DOWN_INDEX_BY_TOK, VK_MOE_DOWN_OUT_F32_DIRECT,
    VK_MOE_DTYPE_TORCH_N1, VK_MOE_DTYPE_TORCH_STAGE_RNE, VK_MOE_EXPERT_WORDS,
    VK_MOE_PROJ_FLAG_ACTIVE, VK_MOE_PROJ_FLAG_GPTQ_K_MAJOR, VK_MOE_PROJ_FLAG_HAS_UP_SWIGLU,
    VK_MOE_PROJ_FLAG_IS_PASSTHROUGH, VK_MOE_PROJ_WORDS, VK_MOE_W_BIAS_LO, VK_MOE_W_CSR_COL_IDX_LO,
    VK_MOE_W_CSR_VALS_LO, VK_MOE_W_CSR_ROW_OFF_LO, VK_MOE_W_DTYPES_PK, VK_MOE_W_GROUP_SIZE_PK,
    VK_MOE_W_G_IDX_LO, VK_MOE_W_K_COLS, VK_MOE_W_MC_PLAN_LO, VK_MOE_W_M_TOTAL_ROWS,
    VK_MOE_W_PLANES_BYTES, VK_MOE_W_PLANES_LO, VK_MOE_W_PROJ_FLAGS, VK_MOE_W_POST_SCALE_EXP_FLAGS,
    VK_MOE_W_POST_SCALE_SIG32, VK_MOE_W_QZEROS_LO, VK_MOE_W_ROW_OFFSET, VK_MOE_W_SCALE2_BITS,
    VK_MOE_W_SCALE_CFG, VK_MOE_W_SCALE_COLS, VK_MOE_W_SCALE_LO, VK_MOE_W_TILE_DIR_LO,
};
pub use pipeline_cache::{
    CachedComputePipeline, VulkanComputePipeline, VulkanDescriptorRing, VulkanPipelineCache,
    VulkanPipelineKey, VulkanSpecConstants, SPEC_ID_CM_K, SPEC_ID_CM_M, SPEC_ID_CM_N,
    SPEC_ID_LOCAL_SIZE_X, SPEC_ID_STORAGE_FLAGS, SPEC_ID_SUBGROUP_SIZE, SPIRV_MAGIC_WORD,
    VULKAN_MAX_PORTABLE_PUSH_CONSTANTS,
};

impl VulkanBackend {
    /// Allocate a `DEVICE_LOCAL` storage + indirect-dispatch buffer (`>= 16 B`) with
    /// `STORAGE_BUFFER | INDIRECT_BUFFER | TRANSFER_DST | TRANSFER_SRC` usage flags and upload
    /// `init_words` once at creation.
    ///
    /// Used by: `BF16` two-plane (`subfmt 32`) indirect `cold_indirect_buf` and `surv_indirect_buf`.
    /// Calls: `VulkanSlabAllocator::alloc_device_buffer_with_usage`, `VulkanBackend::copy_buffer_sync`.
    pub fn create_indirect_rw_words(
        &self,
        _label: &str,
        init_words: &[u32],
    ) -> Result<VulkanDeviceBuffer, String> {
        let raw_bytes: &[u8] = bytemuck::cast_slice(init_words);
        let alloc_bytes = raw_bytes.len().max(16);
        let dev_buf = self.allocator().alloc_device_buffer_with_usage(
            alloc_bytes,
            loader::VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
        )?;
        let mut staging = self.allocator().alloc_host_visible_buffer(alloc_bytes)?;
        staging.write_host_bytes(raw_bytes)?;
        self.copy_buffer_sync(
            staging.raw_buffer(),
            dev_buf.raw_buffer(),
            0,
            0,
            alloc_bytes as u64,
        )?;
        Ok(dev_buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backends::vulkan::loader::{
        VK_COMPONENT_TYPE_SINT32_KHR, VK_COMPONENT_TYPE_SINT8_KHR, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
    };
    use std::sync::Arc;

    #[test]
    fn test_vulkan_bf16_two_plane_pipeline_manifest_and_indirect_dispatch_smoke() {
        assert_eq!(std::mem::size_of::<VkDispatchIndirectCommand>(), 12);
        assert_eq!(VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, 0x0000_0100);
        assert_eq!(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, 0x0000_0002);
        assert_eq!(VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT, 0x0000_0001);

        let vk = VulkanBackend::new().expect("Vulkan 1.3+ ICD must be available on host");
        let prof = vk.profile();
        let cache = vk.pipeline_cache();

        // 1. Verify SG >= 16 5-shape Tier A SINT8 CoopMat selection and subgrid math (1:1 with
        //    gpu_vulkan/gemm/gemm_bf16_two_plane_sint8_coop.comp lines 82-86).
        let mut caps_5 = vk.caps().clone();
        caps_5.device_type = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        caps_5.cooperative_matrix = true;
        caps_5.coop_mat_compute_stage = true;
        caps_5.storage_8bit = true;
        caps_5.storage_16bit = true;
        caps_5.shader_int8 = true;
        caps_5.shader_int16 = true;
        caps_5.shader_int64 = true;
        caps_5.buffer_device_address = true;
        caps_5.subgroup_size_control = true;
        caps_5.subgroup_required_compute_stage = true;
        caps_5.min_subgroup_size = 16;
        caps_5.max_subgroup_size = 64;
        caps_5.default_subgroup_size = 32;
        caps_5.max_compute_shared_memory_size = 65_536;
        caps_5.max_compute_work_group_invocations = 256;
        caps_5.max_compute_work_group_size = [256, 256, 64];
        caps_5.coop_mat_shapes = vec![
            VulkanCoopMatShape {
                m: 16,
                n: 16,
                k: 32,
                a_type: VK_COMPONENT_TYPE_SINT8_KHR,
                b_type: VK_COMPONENT_TYPE_SINT8_KHR,
                c_type: VK_COMPONENT_TYPE_SINT32_KHR,
                result_type: VK_COMPONENT_TYPE_SINT32_KHR,
            },
            VulkanCoopMatShape {
                m: 16,
                n: 16,
                k: 16,
                a_type: VK_COMPONENT_TYPE_SINT8_KHR,
                b_type: VK_COMPONENT_TYPE_SINT8_KHR,
                c_type: VK_COMPONENT_TYPE_SINT32_KHR,
                result_type: VK_COMPONENT_TYPE_SINT32_KHR,
            },
            VulkanCoopMatShape {
                m: 8,
                n: 16,
                k: 32,
                a_type: VK_COMPONENT_TYPE_SINT8_KHR,
                b_type: VK_COMPONENT_TYPE_SINT8_KHR,
                c_type: VK_COMPONENT_TYPE_SINT32_KHR,
                result_type: VK_COMPONENT_TYPE_SINT32_KHR,
            },
            VulkanCoopMatShape {
                m: 8,
                n: 8,
                k: 32,
                a_type: VK_COMPONENT_TYPE_SINT8_KHR,
                b_type: VK_COMPONENT_TYPE_SINT8_KHR,
                c_type: VK_COMPONENT_TYPE_SINT32_KHR,
                result_type: VK_COMPONENT_TYPE_SINT32_KHR,
            },
            VulkanCoopMatShape {
                m: 8,
                n: 16,
                k: 16,
                a_type: VK_COMPONENT_TYPE_SINT8_KHR,
                b_type: VK_COMPONENT_TYPE_SINT8_KHR,
                c_type: VK_COMPONENT_TYPE_SINT32_KHR,
                result_type: VK_COMPONENT_TYPE_SINT32_KHR,
            },
        ];

        // At SG=16, 16x16=256 > 8*16=128 is filtered out -> selects (8,16,32); legacy stays false.
        let p_sg16 = VulkanExecProfile::from_caps_with_overrides(
            &caps_5,
            VulkanProfileOverrides {
                force_subgroup_size: Some(16),
                force_local_size_x: Some(128),
                ..Default::default()
            },
        )
        .expect("SG=16 profile");
        assert!(!p_sg16.can_use_tier_a_int8());
        assert!(p_sg16.can_use_bf16_two_plane_tier_a_sint8());
        let (sh16, wm16, wn16) = p_sg16.bf16_two_plane_coop_wg_subgrid().expect("SG=16 subgrid");
        assert_eq!((sh16.m, sh16.n, sh16.k), (8, 16, 32));
        // NSG = 128/16 = 8 -> WG_MSUB = 2, WG_NSUB = 4 -> 2*8=16, 4*16=64
        assert_eq!((wm16, wn16), (16, 64));

        // At SG=32, lx=256 -> (16,16,32), NSG=8 -> WG_MSUB=2, WG_NSUB=4 -> (32, 64).
        let p_sg32 = VulkanExecProfile::from_caps_with_overrides(
            &caps_5,
            VulkanProfileOverrides {
                force_subgroup_size: Some(32),
                force_local_size_x: Some(256),
                ..Default::default()
            },
        )
        .expect("SG=32 profile");
        assert!(p_sg32.can_use_bf16_two_plane_tier_a_sint8());
        let (sh32, wm32, wn32) = p_sg32.bf16_two_plane_coop_wg_subgrid().expect("SG=32 subgrid");
        assert_eq!((sh32.m, sh32.n, sh32.k), (16, 16, 32));
        assert_eq!((wm32, wn32), (32, 64));

        // 2. Load ALL 24 BF16 two-plane variants (21 non-coop + 3 coop) with exact bindings & PC bytes.
        let non_coop_variants: [(&str, u32, u32); 21] = [
            ("activation_bf16_two_plane_slice", 3, 16),
            ("activation_bf16_two_plane_norm_finalize", 3, 16),
            ("gemv_bf16_two_plane_sdot_tier_b", 5, 24),
            ("gemv_bf16_two_plane_sdot_tier_c", 5, 24),
            ("gemv_bf16_two_plane_fused_tier_b", 9, 24),
            ("gemv_bf16_two_plane_fused_tier_c", 9, 24),
            ("gemv_bf16_two_plane_fused_moe_tier_b", 9, 32),
            ("gemv_bf16_two_plane_fused_moe_tier_c", 9, 32),
            ("bf16_two_plane_epilogue_csr_rne", 9, 24),
            ("bf16_two_plane_cold_uvec2", 7, 16),
            ("bf16_two_plane_cold_moe_uvec2", 7, 32),
            ("embed_gather_bf16_two_plane", 5, 16),
            ("dequant_bf16_two_plane_verify", 4, 16),
            ("funnel_pass3_bf16_two_plane_draft_tier_b", 4, 16),
            ("funnel_pass3_bf16_two_plane_draft_tier_c", 4, 16),
            ("funnel_pass3_bf16_two_plane_pass2a_max_lb", 4, 16),
            ("funnel_pass3_bf16_two_plane_pass2b_filter", 6, 16),
            ("gemv_passthrough_native_bf16_two_plane_tier_b", 3, 24),
            ("gemv_passthrough_native_bf16_two_plane_tier_c", 3, 24),
            ("conv3d_nd_im2col_gather_bf16_two_plane", 3, 32),
            ("moe_strict_down_bf16_two_plane_topk_combine", 5, 24),
        ];
        let mut loaded_count = 0usize;
        for (ep, bindings, pc_bytes) in non_coop_variants {
            let pipe = cache
                .load_entrypoint_pipeline(ep, bindings, pc_bytes, true)
                .unwrap_or_else(|e| panic!("failed to load bf16_two_plane pipeline '{}': {}", ep, e));
            assert_eq!(pipe.storage_binding_count, bindings);
            assert_eq!(pipe.push_constant_bytes, pc_bytes);
            loaded_count += 1;
        }

        if prof.can_use_bf16_two_plane_tier_a_sint8() {
            let (sh, wg_mrows, wg_ncols) = prof
                .bf16_two_plane_coop_wg_subgrid()
                .expect("bf16_two_plane_coop_wg_subgrid must be Some when can_use_bf16_two_plane_tier_a_sint8()");
            assert!(wg_mrows >= sh.m && wg_ncols >= sh.n);
            let mut spec = VulkanSpecConstants::from_profile(prof);
            spec.cm_m = sh.m;
            spec.cm_n = sh.n;
            spec.cm_k = sh.k;
            let coop_variants: [(&str, u32, u32); 3] = [
                ("gemm_bf16_two_plane_dense_coop", 10, 24),
                ("funnel_pass3_bf16_two_plane_draft_coop", 4, 16),
                ("gemv_passthrough_native_bf16_two_plane_coop", 3, 24),
            ];
            for (ep, bindings, pc_bytes) in coop_variants {
                let pipe = cache
                    .load_entrypoint_pipeline_ex(ep, "full", bindings, pc_bytes, Some(spec))
                    .unwrap_or_else(|e| panic!("failed to load bf16_two_plane coop '{}': {}", ep, e));
                assert_eq!(pipe.storage_binding_count, bindings);
                assert_eq!(pipe.push_constant_bytes, pc_bytes);
                loaded_count += 1;
            }
            assert_eq!(loaded_count, 24);
        } else {
            assert_eq!(loaded_count, 21);
        }

        // 3. Execute 0-WG and 1-WG indirect dispatches on live RADV via bf16_two_plane_cold_uvec2.
        let cold_pipe: Arc<CachedComputePipeline> = cache
            .load_entrypoint_pipeline("bf16_two_plane_cold_uvec2", 7, 16, true)
            .expect("load bf16_two_plane_cold_uvec2");
        let dummy = vk.create_rw_zero_buf("bf16_two_plane_smoke_dummy", 16).expect("dummy");
        let pairs = vk
            .create_ro_bytes_padded("bf16_two_plane_smoke_pairs", bytemuck::cast_slice(&[0u32, 0, 0, 0]))
            .expect("pairs");
        let out_buf = vk
            .create_indirect_rw_words("bf16_two_plane_smoke_out", &[0xDEAD_BEEFu32, 0, 0, 0])
            .expect("out_buf");
        let ind_zero = vk
            .create_indirect_rw_words("bf16_two_plane_smoke_ind0", &[0u32, 1, 1, 0])
            .expect("ind_zero");
        let ind_one = vk
            .create_indirect_rw_words("bf16_two_plane_smoke_ind1", &[1u32, 1, 1, 0])
            .expect("ind_one");

        let pc_words = [1u32, 0u32, 0u32, 0u32]; // M=1, K=0, tok_offset=0, pad=0
        let pc_bytes: &[u8] = bytemuck::cast_slice(&pc_words);

        let bindings_zero = [
            (dummy.raw_buffer(), 0, dummy.padded_bytes() as u64),
            (dummy.raw_buffer(), 0, dummy.padded_bytes() as u64),
            (dummy.raw_buffer(), 0, dummy.padded_bytes() as u64),
            (dummy.raw_buffer(), 0, dummy.padded_bytes() as u64),
            (pairs.raw_buffer(), 0, pairs.padded_bytes() as u64),
            (ind_zero.raw_buffer(), 0, ind_zero.padded_bytes() as u64),
            (out_buf.raw_buffer(), 0, out_buf.padded_bytes() as u64),
        ];
        let mut graph = vk.create_reusable_graph().expect("graph");
        graph.begin(false).expect("begin 0-WG");
        graph
            .cmd_dispatch_compute_indirect(
                &cold_pipe,
                &bindings_zero,
                pc_bytes,
                ind_zero.raw_buffer(),
                0,
            )
            .expect("0-WG indirect dispatch");
        graph.end().expect("end 0-WG");
        vk.submit_graph_and_wait(&graph).expect("submit 0-WG");

        let mut out_read = [0u32; 4];
        vk.readback_into(&out_buf, &mut out_read).expect("rb out 0-WG");
        assert_eq!(out_read[0], 0xDEAD_BEEFu32, "0-WG indirect must not mutate out_buf");

        // Now run 1-WG indirect dispatch -> cmd_barrier_compute_to_indirect -> chained 0-WG dispatch
        // (verifying bf16_two_plane_cold_uvec2 writes BF16 +0.0 into low 16 bits and self-resets [0, 1, 1, 0]).
        let bindings_one = [
            (dummy.raw_buffer(), 0, dummy.padded_bytes() as u64),
            (dummy.raw_buffer(), 0, dummy.padded_bytes() as u64),
            (dummy.raw_buffer(), 0, dummy.padded_bytes() as u64),
            (dummy.raw_buffer(), 0, dummy.padded_bytes() as u64),
            (pairs.raw_buffer(), 0, pairs.padded_bytes() as u64),
            (ind_one.raw_buffer(), 0, ind_one.padded_bytes() as u64),
            (out_buf.raw_buffer(), 0, out_buf.padded_bytes() as u64),
        ];
        graph.begin(false).expect("begin 1-WG");
        graph
            .cmd_dispatch_compute_indirect(
                &cold_pipe,
                &bindings_one,
                pc_bytes,
                ind_one.raw_buffer(),
                0,
            )
            .expect("1-WG indirect dispatch");
        graph.cmd_barrier_compute_to_indirect();
        graph
            .cmd_dispatch_compute_indirect(
                &cold_pipe,
                &bindings_one,
                pc_bytes,
                ind_one.raw_buffer(),
                0,
            )
            .expect("chained self-reset 0-WG indirect dispatch");
        graph.end().expect("end 1-WG");
        vk.submit_graph_and_wait(&graph).expect("submit 1-WG");

        vk.readback_into(&out_buf, &mut out_read).expect("rb out 1-WG");
        assert_eq!(out_read[0], 0xDEAD_0000u32);
        let mut ind_read = [0u32; 4];
        vk.readback_into(&ind_one, &mut ind_read).expect("rb ind_one");
        assert_eq!(ind_read, [0u32, 1, 1, 0]);

        // Exercise cmd_fill_buffer_u32 + cmd_barrier_compute_to_indirect path explicitly.
        graph.begin(false).expect("begin fill");
        graph.cmd_fill_buffer_u32(out_buf.raw_buffer(), 0, 16, 0x1234_5678);
        graph.end().expect("end fill");
        vk.submit_graph_and_wait(&graph).expect("submit fill");
        vk.readback_into(&out_buf, &mut out_read).expect("rb fill");
        assert_eq!(out_read, [0x1234_5678u32; 4]);
    }
}

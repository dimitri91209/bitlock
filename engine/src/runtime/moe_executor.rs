// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Device-resident `Lsi4MoeExpertPtrs` plan builders and 4-launch grouped Mixture-of-Experts (`MoE`)
//! executors (`Y[tok] = sum_{slot} ew[tok, slot] * W_{e}[X[tok]]` and routed `gate + up + SwiGLU + down`).
//!
//! Ordered chronologically from input/plan descriptors (`Lsi4MoeProjInput`, `Lsi4MoeExpertTriplet`,
//! `Lsi4MoeGroupedPlan`, `Lsi4MoeExpertsPlan`) and one-time load-time device `Lsi4MoeExpertPtrs`
//! (`128` bytes/expert) upload through the zero-host-sync RDNA 4 Wave32 / CDNA Wave64 4-launch
//! Matrix-Core pipeline (`lsi4_{rdna4,cdna}_moe_bucket_and_slice_act` ->
//! `lsi4_{rdna4,cdna}_moe_gate_up_swiglu_*_mc` -> `lsi4_{rdna4,cdna}_moe_grouped_down_*_mc` ->
//! `lsi4_{rdna4,cdna}_moe_combine_{rne,fp32_rne}`), normal `hipBLASLt` native floating-point
//! passthrough, pure-integer Zen 4 `AVX-512 VNNI` CPU execution, and exact IEEE-754 binary64 (`F64`)
//! host evaluation.
//!
//! Used by: `crate::runtime::model_handle`, `crate::runtime::c_abi_exports`, and re-exported on `Lsi4Runtime`.
//! Calls: `crate::backends::cpu`, `crate::backends::hip`, `crate::codec::gpu_execution_metadata`,
//! `crate::common::{binary_io, dtypes, gpu_abi_layout}`, `crate::runtime::pointer_and_aux`,
//! `crate::runtime::plan_binder`, and `crate::runtime::linear_executor`.

use crate::backends::cpu::{
    cpu_h64_act_transform_f64, cpu_vnni_moe_experts_swiglu_exec, cpu_vnni_moe_grouped_linear_exec,
    cpu_vnni_swizzled_v3_linear_exec_with_companions, decode_float_elem_f32, decode_float_elem_f64,
    CpuV3CompanionSpec, StickyAccI64, StickySuperAccU128,
};
use crate::backends::hip::driver_ffi::{HipApi, MOE_FAM_IDX_INT_N1_ALL};
use crate::backends::hip::{
    HipBackend, HipBuffer, HipMoeStreamWorkspace, HIPBLAS_COMPUTE_32F, HIP_R_16BF, HIP_R_16F,
    HIP_R_32F, MC_CALL_FAM_DIRECT, MC_CALL_FAM_DIRECT_FP32, MC_CALL_FAM_DYADIC,
    MC_CALL_FAM_DYADIC_FP32, MC_CALL_FAM_SPARSE, MC_CALL_FAM_SPI8, MC_CALL_FAM_SUB64_COMP,
    MC_CALL_FAM_SUB64_CSP, MC_CALL_SPLITK_U128, MOE_BUCKET_SKIP_NATIVE_HIPBLASLT,
    MOE_BUCKET_SLICE_INPUT_ACTS, MOE_DOWN_ACCUMULATE_PARTIAL, MOE_DOWN_ACT_INDEXED_BY_TOKEN,
    MOE_DOWN_PROJ_SEL_SHIFT, MOE_FAM_IDX_BF16_FAST, MOE_FAM_IDX_FP16_FAST,
    MOE_FAST_INLINE_NAT_CSR,
};
use crate::backends::vulkan::loader::VkBuffer;
use crate::backends::vulkan::{
    VulkanBackend, VulkanCapturedHostNode, VulkanCommandGraph, VulkanCommandGraphRing,
    VulkanDeviceBuffer, VulkanImportedDmabuf, VulkanMoeExpertEntry, VulkanMoeFamily,
    VulkanMoeProjDesc, VulkanMoeSlabBuilder, VK_MOE_AUX_BIAS, VK_MOE_AUX_CSR, VK_MOE_AUX_G_IDX,
    VK_MOE_AUX_PASSTHROUGH, VK_MOE_AUX_QZEROS, VK_MOE_AUX_SCALE, VK_MOE_AUX_STRICT,
    VK_MOE_AUX_TILE_DIR, VK_MOE_DTYPE_TORCH_N1, VK_MOE_DTYPE_TORCH_STAGE_RNE,
    VK_MOE_PROJ_FLAG_ACTIVE, VK_MOE_PROJ_FLAG_HAS_UP_SWIGLU, VK_MOE_PROJ_FLAG_IS_PASSTHROUGH,
    VK_MOE_W_BIAS_LO, VK_MOE_W_CSR_CK_LO, VK_MOE_W_CSR_CV_LO, VK_MOE_W_CSR_RO_LO,
    VK_MOE_W_DTYPES_PK, VK_MOE_W_GROUP_SIZE_PK, VK_MOE_W_G_IDX_LO, VK_MOE_W_K_COLS,
    VK_MOE_W_MC_PLAN_LO, VK_MOE_W_M_TOTAL_ROWS, VK_MOE_W_PLANES_BYTES, VK_MOE_W_PLANES_LO,
    VK_MOE_W_PROJ_FLAGS, VK_MOE_W_PS_EXP_FLAGS, VK_MOE_W_PS_SIG32, VK_MOE_W_QZEROS_LO,
    VK_MOE_W_ROW_OFFSET, VK_MOE_W_S2_BITS, VK_MOE_W_SCALE_CFG, VK_MOE_W_SCALE_COLS,
    VK_MOE_W_SCALE_LO, VK_MOE_W_TILE_DIR_LO,
};
use crate::codec::gpu_execution_metadata::{
    combine_scales_to_int_post_scale, decompose_f32_to_int_post_scale,
    encode_runtime_int_post_scale_sig32,
};
use crate::common::binary_io::{read_f32_le, read_u32_le};
use crate::common::dtypes::{
    dtype_byte_len, LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32, LSI4_DTYPE_F64,
    LSI4_DTYPE_F8_E4M3, LSI4_DTYPE_F8_E5M2, LSI4_DTYPE_I8, LSI4_DTYPE_NVFP4,
};
use crate::common::gpu_abi_layout::{
    Lsi4AuxTensors, Lsi4MoeExpertPtrs, Lsi4MoeProjDesc, Lsi4MoeTileWorkItem, TensorRole,
    TensorRuntimeDesc, COMP_SCALE_BLOCK2D_INV, DESC_FLAG_IS_MULTI_CHUNK_PLANES,
    DESC_FLAG_IS_PASSTHROUGH, DESC_FLAG_STRICT, LSI4_BACKEND_HIP, LSI4_BACKEND_VULKAN,
    LSI4_MEM_ALL_HOST, LSI4_MEM_AUTO, LSI4_MEM_FLAG_MOE_TORCH_STAGE_RNE, LSI4_MOE_DOWN_TORCH_N1,
    LSI4_MOE_DOWN_TORCH_STAGE_RNE, LSI4_MOE_DTYPE_FLAG_TORCH_N1,
    LSI4_MOE_DTYPE_FLAG_TORCH_STAGE_RNE, LSI4_MOE_EXPERT_FLAG_ACTIVE,
    LSI4_MOE_EXPERT_FLAG_HAS_UP_SWIGLU, LSI4_MOE_EXPERT_FLAG_INTER_NEEDS_H64,
    LSI4_MOE_EXPERT_FLAG_INTER_NEEDS_NAT, LSI4_MOE_EXPERT_FLAG_NATIVE_HIPBLASLT,
    MC_BUCKET_STRIDE_WORDS, MC_BUCKET_WORD_SUBFMT_CFG, MC_PLAN_HEADER_WORDS, MC_WORD_NUM_BUCKETS,
    MOE_EXP_DOWN_BIAS_DTYPE_SHIFT, MOE_EXP_GATE_BIAS_DTYPE_SHIFT, MOE_EXP_UP_BIAS_DTYPE_SHIFT,
    MOE_SWIGLU_SAVE_INTER_F32, TILE_SCALE_EXP8_16, TILE_SUBFMT_PRELIM1_BF16_11B,
    TILE_SUBFMT_PRELIM1_FP16_14B,
};
use crate::runtime::linear_executor::{
    build_cpu_vnni_companion_spec, exec_v3_payload_direct_f64,
};
use crate::runtime::plan_binder::{
    encode_act_quant_transform_kind, fast_sample_hash64, ClearDmabufCacheOnDrop, Lsi4Runtime,
    ACT_QUANT_BFP24_PROMOTE_BITS, ACT_QUANT_K16_ANCHOR_BIT, ACT_VIEW_IU8, ACT_VIEW_NONE,
    CDNA_ACT_TILE_STRIDE_WORDS, RDNA4_ACT_TILE_STRIDE_WORDS,
};
use crate::runtime::pointer_and_aux::{
    classify_ptr_safe, classify_ptr_safe_with_vk, parse_multi_chunk_dir, read_ptr_to_host_with_vk,
    slice_aux_for_row_chunk, write_elem_from_f64, write_host_to_ptr_with_vk, AuxCompanionHost,
    PtrLocation, ResolvedAux,
};
use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Monotonic generation counter offsetting contiguous per-expert Mixture-of-Experts `VRAM` slabs by
/// `(gen & 63) * 256` bytes when `v3_hip_cache` is active so freed and reused `hipMalloc` base
/// addresses never collide across sequential plan teardowns.
static NEXT_MOE_SLAB_GEN: AtomicUsize = AtomicUsize::new(0);

// ============================================================================
// 1. Public Input Descriptors & Pre-Bound Device-Resident MoE Plan Handles
// ============================================================================

/// Descriptor and weight/companion slice for a single Mixture-of-Experts projection
/// (stacked `[num_experts, m_rows, k_cols]` or single-expert `[m_rows, k_cols]`).
#[derive(Clone, Copy)]
pub struct Lsi4MoeProjInput<'a> {
    pub desc: &'a TensorRuntimeDesc,
    pub planes_ptr: *const c_void,
    pub planes_len: usize,
    pub aux: Option<&'a Lsi4AuxTensors>,
    pub mem_flags: u32,
}

/// Per-expert `(gate_proj, up_proj, down_proj)` input triplet for `create_moe_experts_plan_per_expert`.
#[derive(Clone, Copy)]
pub struct Lsi4MoeExpertTriplet<'a> {
    pub gate: Lsi4MoeProjInput<'a>,
    pub up: Lsi4MoeProjInput<'a>,
    pub down: Lsi4MoeProjInput<'a>,
}

#[derive(Clone, Copy)]
pub(super) struct NativeMoeProjBind {
    pub(super) eid: u32,
    pub(super) nat_slot: u32,
    pub(super) w_dev: *const c_void,
    pub(super) bias_dev: *const c_void,
    pub(super) bias_dtype: u8,
    pub(super) native_dtype: u8,
    pub(super) alpha: f32,
}

unsafe impl Send for NativeMoeProjBind {}
unsafe impl Sync for NativeMoeProjBind {}

#[derive(Clone, Copy)]
pub(super) struct NativeMoeTripletBind {
    pub(super) eid: u32,
    pub(super) nat_slot: u32,
    pub(super) gate: NativeMoeProjBind,
    pub(super) up: NativeMoeProjBind,
    pub(super) down: NativeMoeProjBind,
}

unsafe impl Send for NativeMoeTripletBind {}
unsafe impl Sync for NativeMoeTripletBind {}

#[derive(Clone)]
struct BoundMoeProjSet {
    descs: Vec<Lsi4MoeProjDesc>,
    bias_dtypes: Vec<u8>,
    is_native: Vec<bool>,
    any_h64_per_exp: Vec<bool>,
    fam_indices: Vec<usize>,
    has_nat_csr: bool,
    uses_u128: bool,
    is_strict: bool,
    all_aligned16: bool,
    needs_nat: bool,
    needs_h64: bool,
    nat_views: u8,
    h64_views: u8,
    k16_bit: u32,
    h64_tkind: u32,
    sign_seed_u64: u64,
    sign_mask_dev: *const c_void,
    input_scale_inv: f32,
    native_binds: Vec<NativeMoeProjBind>,
}

unsafe impl Send for BoundMoeProjSet {}
unsafe impl Sync for BoundMoeProjSet {}

pub(super) struct VulkanMoeH64Cfg {
    pub(super) sign_mask_buf: Option<VulkanDeviceBuffer>,
    pub(super) sign_seed_u64: u64,
    pub(super) transform_kind: u32,
}

impl VulkanMoeH64Cfg {
    fn from_spec(
        vk: &VulkanBackend,
        spec: Option<(Option<Vec<u8>>, u64, u32)>,
        label: &str,
    ) -> Result<Option<Self>, String> {
        let Some((sm_opt, sign_seed_u64, transform_kind)) = spec else {
            return Ok(None);
        };
        let sign_mask_buf = if let Some(ref sm) = sm_opt {
            Some(vk.create_ro_bytes_padded(label, sm)?)
        } else {
            None
        };
        Ok(Some(Self {
            sign_mask_buf,
            sign_seed_u64,
            transform_kind,
        }))
    }
}

/// Reusable monotonically growing GPU scratch buffers for Vulkan `MoE` execution (`counters`
/// is zeroed ONCE at creation; `moe_bucket_routes` self-resets `counters[2]` to `0` on exit so
/// `0` `vkCmdFillBuffer` calls are needed across unlimited reusable command-buffer replays).
pub(super) struct VulkanMoeScratch {
    pub(super) expert_counts: Option<VulkanDeviceBuffer>,
    pub(super) sorted_routes: Option<VulkanDeviceBuffer>,
    pub(super) worklist: Option<VulkanDeviceBuffer>,
    pub(super) counters: VulkanDeviceBuffer,
    pub(super) inter_buf: Option<VulkanDeviceBuffer>,
    pub(super) route_sticky: Option<VulkanDeviceBuffer>,
    pub(super) gu_h64_act: Option<VulkanDeviceBuffer>,
    pub(super) down_h64_act: Option<VulkanDeviceBuffer>,
}

impl VulkanMoeScratch {
    pub(super) fn new(vk: &VulkanBackend) -> Result<Self, String> {
        let counters = vk.create_rw_zero_buf("vk_moe_counters", 16)?;
        Ok(Self {
            expert_counts: None,
            sorted_routes: None,
            worklist: None,
            counters,
            inter_buf: None,
            route_sticky: None,
            gu_h64_act: None,
            down_h64_act: None,
        })
    }

    pub(super) fn ensure_h64_capacity(
        &mut self,
        vk: &VulkanBackend,
        gu_rows_k: Option<(usize, usize)>,
        down_rows_k: Option<(usize, usize)>,
    ) -> Result<(), String> {
        if let Some((rows, k_cols)) = gu_rows_k {
            let need = (rows.max(1) * k_cols.max(1).div_ceil(64) * 448).max(448);
            if self.gu_h64_act.as_ref().is_none_or(|b| b.byte_len() < need) {
                self.gu_h64_act = Some(vk.create_rw_uninit_buf("vk_moe_gu_h64", need)?);
            }
        }
        if let Some((rows, k_cols)) = down_rows_k {
            let need = (rows.max(1) * k_cols.max(1).div_ceil(64) * 448).max(448);
            if self
                .down_h64_act
                .as_ref()
                .is_none_or(|b| b.byte_len() < need)
            {
                self.down_h64_act = Some(vk.create_rw_uninit_buf("vk_moe_down_h64", need)?);
            }
        }
        Ok(())
    }

    pub(super) fn ensure_capacity(
        &mut self,
        vk: &VulkanBackend,
        num_experts: usize,
        total_routes: usize,
        inter_dim: usize,
        out_dim: usize,
        need_inter: bool,
        need_sticky: bool,
    ) -> Result<(), String> {
        let counts_bytes = (num_experts.max(1) * 2 * 4).max(16);
        if self
            .expert_counts
            .as_ref()
            .is_none_or(|b| b.byte_len() < counts_bytes)
        {
            self.expert_counts = Some(vk.create_rw_uninit_buf("vk_moe_exp_cnt", counts_bytes)?);
        }
        let routes_bytes = (total_routes.max(1) * 8).max(16);
        if self
            .sorted_routes
            .as_ref()
            .is_none_or(|b| b.byte_len() < routes_bytes)
        {
            self.sorted_routes = Some(vk.create_rw_uninit_buf("vk_moe_routes", routes_bytes)?);
        }
        let max_tiles =
            VulkanBackend::moe_max_active_tiles(num_experts as u32, total_routes as u32) as usize;
        let wl_bytes = (max_tiles.max(1) * 16).max(16);
        if self.worklist.as_ref().is_none_or(|b| b.byte_len() < wl_bytes) {
            self.worklist = Some(vk.create_rw_uninit_buf("vk_moe_worklist", wl_bytes)?);
        }
        if need_inter {
            // Allocate 4 bytes/elem ceiling so both BF16/FP16 and FP32 intermediate buffers fit.
            let inter_bytes = (total_routes.max(1) * inter_dim.max(1) * 4).max(16);
            if self
                .inter_buf
                .as_ref()
                .is_none_or(|b| b.byte_len() < inter_bytes)
            {
                self.inter_buf = Some(vk.create_rw_uninit_buf("vk_moe_inter", inter_bytes)?);
            }
        }
        if need_sticky {
            let sticky_bytes = (total_routes.max(1) * out_dim.max(1) * 16).max(16);
            if self
                .route_sticky
                .as_ref()
                .is_none_or(|b| b.byte_len() < sticky_bytes)
            {
                self.route_sticky = Some(vk.create_rw_uninit_buf("vk_moe_sticky", sticky_bytes)?);
            }
        }
        Ok(())
    }
}

/// Pre-bound device-resident Vulkan single-projection grouped `MoE` plan (supports both
/// `VK_KHR_buffer_device_address` on `Profile_Full` and deduplicated packed SSBO slab on `Profile_Core13`).
///
/// Drop order invariant: `exec_ring` and `captured_nodes` are declared FIRST so all in-flight
/// submissions and captured HIP-graph nodes drain before any GPU buffer or DMA-BUF is freed.
pub(super) struct VulkanMoeGroupedPlan {
    pub(super) exec_ring: Mutex<VulkanCommandGraphRing>,
    pub(super) captured_nodes: Mutex<Vec<Arc<VulkanCapturedHostNode>>>,
    pub(super) scratch: Mutex<VulkanMoeScratch>,
    pub(super) expert_table_buf: VulkanDeviceBuffer,
    pub(super) slab_buf: Option<VulkanDeviceBuffer>,
    pub(super) act_h64_cfg: Option<VulkanMoeH64Cfg>,
    pub(super) family: VulkanMoeFamily,
    pub(super) down_uni_fast: bool,
    pub(super) num_experts: u32,
    pub(super) m_rows: u32,
    pub(super) k_cols: u32,
    pub(super) _owned_bufs: Vec<VulkanDeviceBuffer>,
    pub(super) _owned_dmabufs: Vec<Arc<VulkanImportedDmabuf>>,
    pub(super) _dmabuf_cache_guard: ClearDmabufCacheOnDrop,
}

impl VulkanMoeGroupedPlan {
    /// Record this grouped projection (`Launch 1 -> Launch 2 [-> Launch 3]`) directly into an open
    /// `VulkanCommandGraph` (`0` `vkCmdFillBuffer`, `0` host syncs — shared by `conv_executor` for
    /// `groups > 1 && m_g % 16 == 0`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_into_graph(
        &self,
        vk: &VulkanBackend,
        graph: &mut VulkanCommandGraph,
        b_x: (VkBuffer, u64, u64),
        b_expert_ids: (VkBuffer, u64, u64),
        b_expert_weights: Option<(VkBuffer, u64, u64)>,
        b_y_out: (VkBuffer, u64, u64),
        act_d: u8,
        out_dtype_flags: u32,
        n_tokens: u32,
        top_k: u32,
        use_n1: bool,
        direct_y: bool,
    ) -> Result<(), String> {
        let total_routes = (n_tokens as usize) * (top_k as usize);
        let mut sc = self.scratch.lock().unwrap();
        sc.ensure_capacity(
            vk,
            self.num_experts as usize,
            total_routes,
            0,
            self.m_rows as usize,
            false,
            !direct_y,
        )?;
        sc.ensure_h64_capacity(
            vk,
            self.act_h64_cfg
                .as_ref()
                .map(|_| (n_tokens as usize, self.k_cols as usize)),
            None,
        )?;
        let b_counts = VulkanBackend::buf_binding(sc.expert_counts.as_ref().unwrap());
        let b_routes = VulkanBackend::buf_binding(sc.sorted_routes.as_ref().unwrap());
        let b_wl = VulkanBackend::buf_binding(sc.worklist.as_ref().unwrap());
        let b_cnt = VulkanBackend::buf_binding(&sc.counters);
        let b_sticky = sc
            .route_sticky
            .as_ref()
            .map(VulkanBackend::buf_binding)
            .unwrap_or(b_y_out);
        let act_h64 = self.act_h64_cfg.as_ref().map(|cfg| {
            (
                VulkanBackend::buf_binding(sc.gu_h64_act.as_ref().unwrap()),
                cfg.sign_mask_buf.as_ref().map(VulkanBackend::buf_binding),
                cfg.sign_seed_u64,
                cfg.transform_kind,
            )
        });
        let b_tab = VulkanBackend::buf_binding(&self.expert_table_buf);
        let b_slab = self.slab_buf.as_ref().map(VulkanBackend::buf_binding);
        vk.record_moe_grouped_pipeline_ex(
            graph,
            self.family,
            use_n1,
            self.down_uni_fast,
            direct_y,
            b_tab,
            b_slab,
            b_expert_ids,
            b_expert_weights,
            b_counts,
            b_routes,
            b_wl,
            b_cnt,
            b_x,
            act_h64,
            b_sticky,
            b_y_out,
            self.num_experts,
            n_tokens,
            top_k,
            self.m_rows,
            self.k_cols,
            act_d,
            out_dtype_flags,
        )
    }
}

/// Pre-bound device-resident 4-launch Vulkan `MoE` `SwiGLU` plan (`gate + up + SwiGLU + down +
/// combine`), supporting `2D` per-expert, `shared_expert`, fused `3D` `gate_up_proj` (`0` duplicate
/// VRAM uploads), and separate `3D` experts across both `Profile_Full` (BDA) and `Profile_Core13` (slab).
///
/// Drop order invariant: `exec_ring` and `captured_nodes` are declared FIRST before any GPU buffers.
pub(super) struct VulkanMoeExpertsPlan {
    pub(super) exec_ring: Mutex<VulkanCommandGraphRing>,
    pub(super) captured_nodes: Mutex<Vec<Arc<VulkanCapturedHostNode>>>,
    pub(super) scratch: Mutex<VulkanMoeScratch>,
    pub(super) expert_table_buf: VulkanDeviceBuffer,
    pub(super) slab_buf: Option<VulkanDeviceBuffer>,
    pub(super) gu_h64_cfg: Option<VulkanMoeH64Cfg>,
    pub(super) down_h64_cfg: Option<VulkanMoeH64Cfg>,
    pub(super) gu_family: VulkanMoeFamily,
    pub(super) down_family: VulkanMoeFamily,
    pub(super) gu_uni_fast: bool,
    pub(super) down_uni_fast: bool,
    pub(super) num_experts: u32,
    pub(super) inter_dim: u32,
    pub(super) hidden_dim: u32,
    pub(super) down_input_scale_inv: f32,
    pub(super) unique_plane_uploads: usize,
    pub(super) _owned_bufs: Vec<VulkanDeviceBuffer>,
    pub(super) _owned_dmabufs: Vec<Arc<VulkanImportedDmabuf>>,
    pub(super) _dmabuf_cache_guard: ClearDmabufCacheOnDrop,
}

impl VulkanMoeExpertsPlan {
    /// Record this 4-launch SwiGLU `MoE` pipeline directly into an open `VulkanCommandGraph`
    /// (`0` `vkCmdFillBuffer`, `0` host syncs — shared by `model_runner` and `exec_vulkan_moe_experts_plan`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_into_graph(
        &self,
        vk: &VulkanBackend,
        graph: &mut VulkanCommandGraph,
        b_x: (VkBuffer, u64, u64),
        b_eids: (VkBuffer, u64, u64),
        b_ew: Option<(VkBuffer, u64, u64)>,
        b_y: (VkBuffer, u64, u64),
        act_d: u8,
        inter_d: u8,
        out_d: u8,
        n_tokens: u32,
        top_k: u32,
        torch_stage_rne: bool,
    ) -> Result<(), String> {
        let total_routes = (n_tokens as usize) * (top_k as usize);
        let stage_flag = if torch_stage_rne {
            VK_MOE_DTYPE_TORCH_STAGE_RNE
        } else {
            0
        };
        let n1_flag = if n_tokens == 1 {
            VK_MOE_DTYPE_TORCH_N1
        } else {
            0
        };
        let inter_dtype_flags = (inter_d as u32) | stage_flag | n1_flag;
        let out_dtype_flags = (out_d as u32) | stage_flag | n1_flag;
        let use_n1 = n_tokens <= 4;
        let down_scale_bits = self.down_input_scale_inv.to_bits();
        let mut sc = self.scratch.lock().unwrap();
        sc.ensure_capacity(
            vk,
            self.num_experts as usize,
            total_routes,
            self.inter_dim as usize,
            self.hidden_dim as usize,
            true,
            true,
        )?;
        sc.ensure_h64_capacity(
            vk,
            self.gu_h64_cfg
                .as_ref()
                .map(|_| (n_tokens as usize, self.hidden_dim as usize)),
            self.down_h64_cfg
                .as_ref()
                .map(|_| (total_routes, self.inter_dim as usize)),
        )?;
        let gu_h64 = self.gu_h64_cfg.as_ref().map(|cfg| {
            (
                VulkanBackend::buf_binding(sc.gu_h64_act.as_ref().unwrap()),
                cfg.sign_mask_buf.as_ref().map(VulkanBackend::buf_binding),
                cfg.sign_seed_u64,
                cfg.transform_kind,
            )
        });
        let down_h64 = self.down_h64_cfg.as_ref().map(|cfg| {
            (
                VulkanBackend::buf_binding(sc.down_h64_act.as_ref().unwrap()),
                cfg.sign_mask_buf.as_ref().map(VulkanBackend::buf_binding),
                cfg.sign_seed_u64,
                cfg.transform_kind,
            )
        });
        vk.record_moe_4launch_pipeline_ex(
            graph,
            self.gu_family,
            self.down_family,
            use_n1,
            self.gu_uni_fast,
            self.down_uni_fast,
            VulkanBackend::buf_binding(&self.expert_table_buf),
            self.slab_buf.as_ref().map(VulkanBackend::buf_binding),
            b_eids,
            b_ew,
            VulkanBackend::buf_binding(sc.expert_counts.as_ref().unwrap()),
            VulkanBackend::buf_binding(sc.sorted_routes.as_ref().unwrap()),
            VulkanBackend::buf_binding(sc.worklist.as_ref().unwrap()),
            VulkanBackend::buf_binding(&sc.counters),
            b_x,
            gu_h64,
            VulkanBackend::buf_binding(sc.inter_buf.as_ref().unwrap()),
            down_h64,
            VulkanBackend::buf_binding(sc.route_sticky.as_ref().unwrap()),
            b_y,
            self.num_experts,
            n_tokens,
            top_k,
            self.inter_dim,
            self.hidden_dim,
            act_d,
            inter_dtype_flags,
            out_dtype_flags,
            down_scale_bits,
        )
    }
}

/// Pre-built zero-parse grouped single-projection Mixture-of-Experts execution plan owning a
/// device-resident `HipBuffer<Lsi4MoeExpertPtrs>` table (`128 * num_experts` bytes) uploaded once at
/// load time (`0` per-token `hipMalloc`, `0` host synchronization).
pub struct Lsi4MoeGroupedPlan {
    pub(super) vk_plan: Option<VulkanMoeGroupedPlan>,
    pub num_experts: u32,
    pub m_rows: u32,
    pub k_cols: u32,
    pub native_dtype: u8,
    pub(super) desc: TensorRuntimeDesc,
    pub(super) planes_ptr: *const c_void,
    pub(super) planes_len: usize,
    pub(super) aux_copy: Option<Lsi4AuxTensors>,
    pub(super) plan_mem_flags: u32,
    pub(super) d_expert_table: Option<HipBuffer<Lsi4MoeExpertPtrs>>,
    pub(super) has_mc_experts: bool,
    pub(super) has_native_experts: bool,
    pub(super) fam_indices: Vec<usize>,
    pub(super) has_nat_csr: bool,
    pub(super) uses_u128: bool,
    pub(super) is_strict: bool,
    pub(super) all_aligned16: bool,
    pub(super) needs_nat: bool,
    pub(super) needs_h64: bool,
    pub(super) nat_views: u8,
    pub(super) h64_views: u8,
    pub(super) k16_bit: u32,
    pub(super) h64_tkind: u32,
    pub(super) sign_seed_u64: u64,
    pub(super) sign_mask_dev: *const c_void,
    pub(super) input_scale_inv: f32,
    pub(super) native_binds: Vec<NativeMoeProjBind>,
    pub(super) hip_api: Option<Arc<HipApi>>,
    pub(super) gpu_launched: AtomicBool,
    pub(super) _keepalive_gpu: Vec<Arc<dyn Any + Send + Sync>>,
    pub(super) _keepalive_host: Option<Arc<dyn Any + Send + Sync>>,
}

unsafe impl Send for Lsi4MoeGroupedPlan {}
unsafe impl Sync for Lsi4MoeGroupedPlan {}

impl Lsi4MoeGroupedPlan {
    /// Raw device address of the resident `Lsi4MoeExpertPtrs` array (`null` when CPU-only).
    ///
    /// Used by: `Lsi4Runtime::exec_moe_grouped_plan` and MoE device-pointer parity tests.
    /// Calls: `ptr::null`.
    #[inline]
    pub fn device_expert_table_ptr(&self) -> *const Lsi4MoeExpertPtrs {
        self.d_expert_table
            .as_ref()
            .map(|b| b.ptr as *const Lsi4MoeExpertPtrs)
            .unwrap_or(ptr::null())
    }

    /// Whether this grouped plan owns a pre-bound device-resident Vulkan execution table.
    #[inline]
    pub fn has_vulkan_plan(&self) -> bool {
        self.vk_plan.is_some()
    }
}

impl Drop for Lsi4MoeGroupedPlan {
    /// Synchronize the active HIP device if any asynchronous grouped MoE kernel was launched through
    /// `self` before releasing device-resident `Lsi4MoeExpertPtrs` and weight buffers.
    ///
    /// Used by: Rust `Drop` glue (`lsi4_moe_grouped_plan_free` and `Lsi4TensorHandle` teardown).
    /// Calls: `AtomicBool::load` and `HipDriverApi::device_synchronize`.
    fn drop(&mut self) {
        if self.gpu_launched.load(Ordering::Relaxed) {
            if let Some(ref api) = self.hip_api {
                unsafe {
                    let _ = (api.device_synchronize)();
                }
            }
        }
    }
}

type CpuBiasHost = Option<(Arc<[u8]>, u8)>;

#[derive(Clone)]
pub(super) enum CpuMoeExpertsHost {
    Stacked {
        gate_desc: TensorRuntimeDesc,
        gate_planes: Arc<[u8]>,
        gate_bias: CpuBiasHost,
        up_desc: TensorRuntimeDesc,
        up_planes: Arc<[u8]>,
        up_bias: CpuBiasHost,
        down_desc: TensorRuntimeDesc,
        down_planes: Arc<[u8]>,
        down_bias: CpuBiasHost,
    },
    PerExpert {
        experts: Vec<(
            TensorRuntimeDesc,
            Arc<[u8]>,
            CpuBiasHost,
            TensorRuntimeDesc,
            Arc<[u8]>,
            CpuBiasHost,
            TensorRuntimeDesc,
            Arc<[u8]>,
            CpuBiasHost,
        )>,
    },
}

/// Pre-built zero-parse 4-launch Mixture-of-Experts `SwiGLU` layer plan (`gate + up + SwiGLU + down + combine`)
/// owning a device-resident `HipBuffer<Lsi4MoeExpertPtrs>` table (`128 * num_experts` bytes) uploaded
/// once at model load / layer bind time (`0` per-token `hipMalloc`, `0` host synchronization).
pub struct Lsi4MoeExpertsPlan {
    pub(super) vk_plan: Option<VulkanMoeExpertsPlan>,
    pub num_experts: u32,
    pub inter_dim: u32,
    pub hidden_dim: u32,
    pub native_dtype: u8,
    pub(super) d_expert_table: Option<HipBuffer<Lsi4MoeExpertPtrs>>,
    pub(super) has_mc_experts: bool,
    pub(super) has_native_experts: bool,
    pub(super) can_use_fused_gate_up: bool,
    pub(super) fused_gu_fam_idx: usize,
    pub(super) gate_fams: Vec<usize>,
    pub(super) up_fams: Vec<usize>,
    pub(super) down_fams: Vec<usize>,
    pub(super) gate_aligned16: bool,
    pub(super) up_aligned16: bool,
    pub(super) down_aligned16: bool,
    pub(super) gate_has_nat_csr: bool,
    pub(super) up_has_nat_csr: bool,
    pub(super) down_has_nat_csr: bool,
    pub(super) gu_uses_u128: bool,
    pub(super) down_uses_u128: bool,
    pub(super) in_is_strict: bool,
    pub(super) in_needs_nat: bool,
    pub(super) in_needs_h64: bool,
    pub(super) in_nat_views: u8,
    pub(super) in_h64_views: u8,
    pub(super) in_k16_bit: u32,
    pub(super) in_h64_tkind: u32,
    pub(super) in_sign_seed_u64: u64,
    pub(super) in_sign_mask_dev: *const c_void,
    pub(super) in_scale_inv: f32,
    pub(super) down_is_strict: bool,
    pub(super) down_needs_nat: bool,
    pub(super) down_needs_h64: bool,
    pub(super) down_nat_views: u8,
    pub(super) down_h64_views: u8,
    pub(super) down_k16_bit: u32,
    pub(super) down_h64_tkind: u32,
    pub(super) down_sign_seed_u64: u64,
    pub(super) down_sign_mask_dev: *const c_void,
    pub(super) down_input_scale_inv: f32,
    pub(super) native_triplets: Vec<NativeMoeTripletBind>,
    pub(super) cpu_host: Option<CpuMoeExpertsHost>,
    pub(super) hip_api: Option<Arc<HipApi>>,
    pub(super) gpu_launched: AtomicBool,
    pub(super) _keepalive_gpu: Vec<Arc<dyn Any + Send + Sync>>,
    pub(super) _keepalive_host: Option<Arc<dyn Any + Send + Sync>>,
}

unsafe impl Send for Lsi4MoeExpertsPlan {}
unsafe impl Sync for Lsi4MoeExpertsPlan {}

impl Lsi4MoeExpertsPlan {
    /// Raw device address of the resident `Lsi4MoeExpertPtrs` array (`null` when CPU-only).
    ///
    /// Used by: `c_abi_exports::lsi4_exec_moe_experts`, `Lsi4Runtime::exec_moe_experts_plan`,
    /// and MoE device-pointer parity tests.
    /// Calls: `ptr::null`.
    #[inline]
    pub fn device_expert_table_ptr(&self) -> *const Lsi4MoeExpertPtrs {
        self.d_expert_table
            .as_ref()
            .map(|b| b.ptr as *const Lsi4MoeExpertPtrs)
            .unwrap_or(ptr::null())
    }

    /// Override the inverse intermediate activation scale (`1 / s_down_in`) applied in exact
    /// integer dyadic arithmetic prior to `down_proj` input slicing.
    ///
    /// Used by: Zero-ULP `down_input_scale_inv` parity tests in `engine/tests/runtime_parity/moe_and_device_streams.rs`.
    /// Calls: None (scalar field assignment).
    #[inline]
    pub fn set_down_input_scale_inv(&mut self, down_input_scale_inv: f32) {
        self.down_input_scale_inv = down_input_scale_inv;
        if let Some(ref mut vkp) = self.vk_plan {
            vkp.down_input_scale_inv = down_input_scale_inv;
        }
    }

    /// Whether this 4-launch `MoE` plan owns a pre-bound device-resident Vulkan execution table.
    #[inline]
    pub fn has_vulkan_plan(&self) -> bool {
        self.vk_plan.is_some()
    }

    /// Number of unique weight plane buffers uploaded/imported on Vulkan (verifies `0` duplicate
    /// VRAM uploads on fused `3D` `gate_up_proj`).
    #[inline]
    pub fn vulkan_unique_plane_uploads(&self) -> usize {
        self.vk_plan
            .as_ref()
            .map(|p| p.unique_plane_uploads)
            .unwrap_or(0)
    }

    /// Read the Vulkan `counters` buffer (`[active_tiles, total_routes, arrival_counter, 0]`) for
    /// verification of self-resetting atomic counters (`counters[2] == 0`) across graph replays.
    #[cfg(test)]
    pub(crate) fn vulkan_read_counters(&self, vk: &VulkanBackend) -> Result<[u32; 4], String> {
        let vkp = self
            .vk_plan
            .as_ref()
            .ok_or_else(|| "no VulkanMoeExpertsPlan bound".to_string())?;
        let sc = vkp.scratch.lock().unwrap();
        let mut out = [0u32; 4];
        vk.readback_into(&sc.counters, &mut out)?;
        Ok(out)
    }

    #[cfg(test)]
    pub(crate) fn vulkan_moe_families(&self) -> Option<(VulkanMoeFamily, VulkanMoeFamily)> {
        self.vk_plan.as_ref().map(|p| (p.gu_family, p.down_family))
    }
}

impl Drop for Lsi4MoeExpertsPlan {
    /// Synchronize the active HIP device if any asynchronous 4-launch grouped MoE kernel was launched
    /// through `self` before releasing device-resident `Lsi4MoeExpertPtrs` and weight buffers.
    ///
    /// Used by: Rust `Drop` glue (`lsi4_moe_experts_plan_free` and `Lsi4ModelHandle` teardown).
    /// Calls: `AtomicBool::load` and `HipDriverApi::device_synchronize`.
    fn drop(&mut self) {
        if self.gpu_launched.load(Ordering::Relaxed) {
            if let Some(ref api) = self.hip_api {
                unsafe {
                    let _ = (api.device_synchronize)();
                }
            }
        }
    }
}

// ============================================================================
// 2. Pure-Integer Scale & Family Decomposition Helpers
// ============================================================================

/// Expand a Matrix-Core family bitmask (`MC_CALL_FAM_*`) or `is_raw_mode` flag into sorted `0..9`
/// grouped MoE Matrix-Core family dispatch indices.
///
/// Used by: `Lsi4Runtime::bind_stacked_moe_proj_rdna4`.
/// Calls: `HipBackend::rdna4_moe_fam_index`.
#[inline]
fn expand_fam_bits_to_indices(mc_fam_flags: u32, is_raw_mode: bool) -> Vec<usize> {
    if is_raw_mode {
        return vec![0];
    }
    let eff = if mc_fam_flags != 0 {
        mc_fam_flags
    } else {
        MC_CALL_FAM_DIRECT
            | MC_CALL_FAM_SPARSE
            | MC_CALL_FAM_SPI8
            | MC_CALL_FAM_DYADIC
            | MC_CALL_FAM_DIRECT_FP32
            | MC_CALL_FAM_DYADIC_FP32
    };
    let mut out = Vec::new();
    for &b in &[
        MC_CALL_FAM_DIRECT,
        MC_CALL_FAM_DIRECT_FP32,
        MC_CALL_FAM_SPARSE,
        MC_CALL_FAM_SPI8,
        MC_CALL_FAM_SUB64_COMP,
        MC_CALL_FAM_SUB64_CSP,
        MC_CALL_FAM_DYADIC,
        MC_CALL_FAM_DYADIC_FP32,
    ] {
        if (eff & b) != 0 {
            if let Some(idx) = HipBackend::rdna4_moe_fam_index(b, false) {
                if !out.contains(&idx) {
                    out.push(idx);
                }
            }
        }
    }
    out
}

/// Resolve the grouped MoE Matrix-Core family dispatch indices for a bound `V3HipPlan`, routing
/// RDNA 4 fast-inference (`!is_strict`) single-family `BF16` (`mode 7`) and `FP16` (`mode 8`)
/// dyadic plans onto dedicated stripped-argument `1`-WMMA kernels (`MOE_FAM_IDX_{BF16,FP16}_FAST`).
#[inline]
fn expand_v3_moe_fam_indices(
    hip: &HipBackend,
    v3: &crate::runtime::plan_binder::V3HipPlan,
) -> Vec<usize> {
    if hip.is_rdna4()
        && !v3.is_strict
        && v3.mc_fam_flags == MC_CALL_FAM_DYADIC
        && !v3.needs_h64
        && !v3.needs_x_h64_f32
    {
        match v3.fused_gemv_mode {
            Some(7) => return vec![MOE_FAM_IDX_BF16_FAST],
            Some(8) => return vec![MOE_FAM_IDX_FP16_FAST],
            _ => {}
        }
    }
    expand_fam_bits_to_indices(v3.mc_fam_flags, false)
}

/// Return `true` when every Matrix-Core family index in `fams` belongs to the RDNA 4 non-`FP32`
/// integer / pre-quantized family set (`{0: RAW, 1: DIRECT, 3: SPARSE, 4: SPI8, 5: SUB64_COMP, 6: SUB64_CSP}`).
///
/// Used by: `Lsi4Runtime::{exec_moe_grouped_plan, exec_moe_experts_plan}`.
/// Calls: `Iterator::all`.
#[inline]
fn is_int_n1_vdot_fams(fams: &[usize]) -> bool {
    !fams.is_empty() && fams.iter().all(|&fi| matches!(fi, 0 | 1 | 3 | 4 | 5 | 6))
}

/// Compute the 64-bit device address of `base` advanced by `elem_offset` elements of `bias_dtype`
/// (`0` when `base` is null or `bias_dtype == 0`).
///
/// Used by: `Lsi4Runtime::bind_stacked_moe_proj_rdna4`.
/// Calls: `dtype_byte_len`.
#[inline]
fn offset_bias_dev_u64(base: *const c_void, bias_dtype: u8, elem_offset: usize) -> u64 {
    if base.is_null() || bias_dtype == 0 {
        0
    } else {
        let byte_off = dtype_byte_len(bias_dtype, elem_offset);
        (unsafe { base.byte_add(byte_off) }) as usize as u64
    }
}

/// Map `LSI4_DTYPE_{BF16,F16,F32}` to its corresponding `hipDataType` constant (`HIP_R_16BF`, `HIP_R_16F`, `HIP_R_32F`).
///
/// Used by: `Lsi4Runtime::exec_native_expert_hipblaslt_to_f32`.
/// Calls: None (pure `match` lookup).
#[inline]
fn hip_ab_type_for_float_dtype(dt: u8) -> Option<i32> {
    match dt {
        LSI4_DTYPE_BF16 => Some(HIP_R_16BF),
        LSI4_DTYPE_F16 => Some(HIP_R_16F),
        LSI4_DTYPE_F32 => Some(HIP_R_32F),
        _ => None,
    }
}

/// Compute the `(gate_row_offset, up_row_offset)` starting rows of expert `eid` inside either
/// separate `[num_experts, inter_dim, hidden_dim]` projections (`!is_fused_gate_up`) or a single
/// fused `[num_experts, 2 * inter_dim, hidden_dim]` `gate_up_proj` tensor (`is_fused_gate_up`).
///
/// Used by: `Lsi4Runtime::exec_moe_experts_plan` (`CpuMoeExpertsHost::Stacked`).
/// Calls: None (pure integer indexing).
#[inline]
fn expert_gate_up_row_offsets(
    eid: usize,
    inter_dim: usize,
    is_fused_gate_up: bool,
) -> (usize, usize) {
    if is_fused_gate_up {
        (2 * eid * inter_dim, (2 * eid + 1) * inter_dim)
    } else {
        (eid * inter_dim, eid * inter_dim)
    }
}

/// Split a `2 * num_experts` half-slice `BoundMoeProjSet` (bound once over a fused
/// `[num_experts, 2 * inter_dim, hidden_dim]` `gate_up_proj` tensor) into separate `gate`
/// (even half-slices `2 * eid`) and `up` (odd half-slices `2 * eid + 1`) projection sets.
///
/// Exactness: Reuses the single uploaded device weight buffer and Matrix-Core plan pointers across
/// both `gate` and `up` (`0` duplicate VRAM uploads), remaps native `hipBLASLt` expert indices
/// `eid_half / 2` and `nat_slot`s, and checks 16-row tile alignment independently on even and odd slices.
///
/// Used by: `Lsi4Runtime::create_moe_experts_plan_stacked`.
/// Calls: None (pure vector partitioning).
fn split_fused_gate_up_bound_set(
    fused: BoundMoeProjSet,
    num_experts: usize,
) -> (BoundMoeProjSet, BoundMoeProjSet) {
    let mut g_descs = Vec::with_capacity(num_experts);
    let mut u_descs = Vec::with_capacity(num_experts);
    let mut g_bias_dtypes = Vec::with_capacity(num_experts);
    let mut u_bias_dtypes = Vec::with_capacity(num_experts);
    let mut g_is_native = Vec::with_capacity(num_experts);
    let mut u_is_native = Vec::with_capacity(num_experts);
    let mut g_any_h64 = Vec::with_capacity(num_experts);
    let mut u_any_h64 = Vec::with_capacity(num_experts);

    for eid in 0..num_experts {
        let ev = 2 * eid;
        let od = ev + 1;
        let mut gd = fused.descs[ev];
        let mut ud = fused.descs[od];
        if fused.is_native[ev] {
            gd.m_total_rows_u32 = eid as u32;
        }
        if fused.is_native[od] {
            ud.m_total_rows_u32 = eid as u32;
        }
        g_descs.push(gd);
        u_descs.push(ud);
        g_bias_dtypes.push(fused.bias_dtypes[ev]);
        u_bias_dtypes.push(fused.bias_dtypes[od]);
        g_is_native.push(fused.is_native[ev]);
        u_is_native.push(fused.is_native[od]);
        g_any_h64.push(fused.any_h64_per_exp[ev]);
        u_any_h64.push(fused.any_h64_per_exp[od]);
    }

    let mut g_native_binds = Vec::new();
    let mut u_native_binds = Vec::new();
    for nb in fused.native_binds {
        let eid = (nb.eid / 2) as u32;
        if (nb.eid & 1) == 0 {
            let nat_slot = g_native_binds.len() as u32;
            g_native_binds.push(NativeMoeProjBind {
                eid,
                nat_slot,
                ..nb
            });
        } else {
            let nat_slot = u_native_binds.len() as u32;
            u_native_binds.push(NativeMoeProjBind {
                eid,
                nat_slot,
                ..nb
            });
        }
    }

    let g_all_aligned16 = g_is_native
        .iter()
        .zip(&g_descs)
        .all(|(&nat, d)| nat || (d.row_offset_u32 % 16) == 0);
    let u_all_aligned16 = u_is_native
        .iter()
        .zip(&u_descs)
        .all(|(&nat, d)| nat || (d.row_offset_u32 % 16) == 0);

    let gs = BoundMoeProjSet {
        descs: g_descs,
        bias_dtypes: g_bias_dtypes,
        is_native: g_is_native,
        any_h64_per_exp: g_any_h64,
        fam_indices: fused.fam_indices.clone(),
        has_nat_csr: fused.has_nat_csr,
        uses_u128: fused.uses_u128,
        is_strict: fused.is_strict,
        all_aligned16: g_all_aligned16,
        needs_nat: fused.needs_nat,
        needs_h64: fused.needs_h64,
        nat_views: fused.nat_views,
        h64_views: fused.h64_views,
        k16_bit: fused.k16_bit,
        h64_tkind: fused.h64_tkind,
        sign_seed_u64: fused.sign_seed_u64,
        sign_mask_dev: fused.sign_mask_dev,
        input_scale_inv: fused.input_scale_inv,
        native_binds: g_native_binds,
    };
    let us = BoundMoeProjSet {
        descs: u_descs,
        bias_dtypes: u_bias_dtypes,
        is_native: u_is_native,
        any_h64_per_exp: u_any_h64,
        fam_indices: fused.fam_indices,
        has_nat_csr: fused.has_nat_csr,
        uses_u128: fused.uses_u128,
        is_strict: fused.is_strict,
        all_aligned16: u_all_aligned16,
        needs_nat: fused.needs_nat,
        needs_h64: fused.needs_h64,
        nat_views: fused.nat_views,
        h64_views: fused.h64_views,
        k16_bit: fused.k16_bit,
        h64_tkind: fused.h64_tkind,
        sign_seed_u64: fused.sign_seed_u64,
        sign_mask_dev: fused.sign_mask_dev,
        input_scale_inv: fused.input_scale_inv,
        native_binds: u_native_binds,
    };
    (gs, us)
}

// ============================================================================
// 3. Load-Time Plan Binding & RDNA 4 / CPU Execution on Lsi4Runtime
// ============================================================================

impl Lsi4Runtime {
    /// Bind a stacked `[num_experts, m, k]` projection onto RDNA 4 / CDNA `Lsi4MoeProjDesc` records (either
    /// integer Matrix-Core `V3` / `RawMc` or normal `hipBLASLt` native float passthrough).
    ///
    /// Used by: `Self::bind_per_expert_moe_projs_rdna4`, `Self::create_moe_grouped_plan`, and
    /// `Self::create_moe_experts_plan_stacked`.
    /// Calls: `Self::resolve_aux_bundle`, `classify_ptr_safe`, `Self::try_unwrap_direct_passthrough`,
    /// `Self::try_get_or_build_v3_hip_plan`, `Self::try_get_or_build_raw_mc_hip_plan`,
    /// `Self::should_promote_bfp24`, `combine_scales_to_int_post_scale`, `expand_fam_bits_to_indices`,
    /// and `offset_bias_dev_u64`.
    #[allow(clippy::too_many_arguments)]
    fn bind_stacked_moe_proj_rdna4(
        &self,
        hip: &HipBackend,
        input: Lsi4MoeProjInput<'_>,
        num_experts: usize,
        m: usize,
        k: usize,
        preuploaded_planes_dev: Option<*const c_void>,
        keepalive_gpu: &mut Vec<Arc<dyn Any + Send + Sync>>,
    ) -> Result<Option<BoundMoeProjSet>, String> {
        let desc = input.desc;
        let aux = self.resolve_aux_bundle(desc, input.aux, input.mem_flags, ptr::null_mut())?;
        let planes_loc = classify_ptr_safe(input.planes_ptr, input.mem_flags, Some(hip));
        if matches!(planes_loc, PtrLocation::Null) || input.planes_len == 0 {
            return Ok(None);
        }

        let total_rows = num_experts * m;
        let mut stacked_desc = *desc;
        stacked_desc.m_rows = total_rows as u32;
        stacked_desc.num_experts = 1;
        // Every projection bound here runs inside MoE / grouped-conv executors (`moe_int_vdot` / `moe_int_mc`),
        // never `Lsi4Linear` `fused_gemv` pre-swizzles (`subfmt 14`).
        stacked_desc.role = TensorRole::MoeExpert3D as u8;
        let passthrough_unwrapped = self.try_unwrap_direct_passthrough(
            &stacked_desc,
            input.planes_ptr,
            input.planes_len,
            planes_loc,
            aux.gptq_k_major,
            Some(hip),
            ptr::null_mut(),
        )?;
        let is_raw = passthrough_unwrapped.is_some();
        let is_multi_chunk = !is_raw && (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0;

        // Upload external bias once if present.
        let (ext_bias_dev, ext_bias_dt): (*const c_void, u8) =
            if !aux.bias_ptr.is_null() && aux.bias_dtype != 0 {
                match aux.bias_loc {
                    PtrLocation::HipDevice(dp) => (dp as *const c_void, aux.bias_dtype),
                    PtrLocation::Host => {
                        let need_b = dtype_byte_len(aux.bias_dtype, total_rows);
                        if aux.bias_len_bytes < need_b {
                            return Ok(None);
                        }
                        let bh = unsafe {
                            std::slice::from_raw_parts(aux.bias_ptr as *const u8, need_b)
                        };
                        let db = hip.upload_bytes(bh)?;
                        let p = db.as_raw_ptr() as *const c_void;
                        keepalive_gpu.push(Arc::new(db));
                        (p, aux.bias_dtype)
                    }
                    PtrLocation::Null => (ptr::null(), 0),
                }
            } else {
                (ptr::null(), 0)
            };

        let post_scale =
            combine_scales_to_int_post_scale(aux.tensor_scale_s2, aux.post_scale_f32, 1.0);
        let input_scale_inv = 1.0f32;

        // Case A: Single-chunk swizzled V3 payload.
        if !is_raw && !is_multi_chunk {
            let (v3_ptr, v3_loc) = if let Some(p_dev) = preuploaded_planes_dev {
                (p_dev, PtrLocation::HipDevice(p_dev as *mut c_void))
            } else {
                (input.planes_ptr, planes_loc)
            };
            let prev_sync = hip.telemetry_stream_sync_calls.load(Ordering::Relaxed);
            let prev_d2h = hip.telemetry_d2h_bytes.load(Ordering::Relaxed);
            let v3_res = self.try_get_or_build_v3_hip_plan(
                &stacked_desc,
                v3_ptr,
                input.planes_len,
                v3_loc,
                &aux,
                hip,
                ptr::null_mut(),
            );
            if preuploaded_planes_dev.is_some() {
                hip.telemetry_stream_sync_calls
                    .store(prev_sync, Ordering::Relaxed);
                hip.telemetry_d2h_bytes.store(prev_d2h, Ordering::Relaxed);
            }
            if let Some(v3) = v3_res? {
                if v3.can_run_mc_gemm
                    && (v3.csr_ro_buf.is_none()
                        || (v3.mc_fam_flags & (MC_CALL_FAM_SUB64_COMP | MC_CALL_FAM_SUB64_CSP)) == 0)
                    && (v3.csr_ro_buf.is_none() || num_experts <= 0x00FF_FFFF)
                    && !v3.needs_x_h64_f32
                    && v3.mc_plan_buf.is_some()
                {
                    let has_nat_csr = v3.csr_ro_buf.is_some();
                    let planes_dev: *const c_void = if let Some(ref rb) = v3.resident_planes_buf {
                        rb.as_raw_ptr() as *const c_void
                    } else {
                        match planes_loc {
                            PtrLocation::HipDevice(dp) => dp as *const c_void,
                            PtrLocation::Host => {
                                if let Some(p_dev) = preuploaded_planes_dev {
                                    p_dev
                                } else {
                                    let host_slice = unsafe {
                                        std::slice::from_raw_parts(
                                            input.planes_ptr as *const u8,
                                            input.planes_len,
                                        )
                                    };
                                    let db = hip.upload_bytes(host_slice)?;
                                    let p = db.as_raw_ptr() as *const c_void;
                                    keepalive_gpu.push(Arc::new(db));
                                    p
                                }
                            }
                            PtrLocation::Null => unreachable!(),
                        }
                    };
                    if let Some(g) =
                        hip.acquire_resident_weight_region(planes_dev as usize as u64, input.planes_len)
                    {
                        keepalive_gpu.push(Arc::new(g));
                    }
                    let mc_plan_dev =
                        v3.mc_plan_buf.as_ref().unwrap().as_raw_ptr() as *const c_void;
                    let (bias_base, bias_dt) = if !ext_bias_dev.is_null() {
                        (ext_bias_dev, ext_bias_dt)
                    } else if let Some(ref eb) = v3.emb_bias_buf {
                        (eb.as_raw_ptr() as *const c_void, v3.emb_bias_dtype)
                    } else {
                        (ptr::null(), 0)
                    };
                    let sign_mask_dev = v3
                        .sign_mask_buf
                        .as_ref()
                        .map(|b| b.as_raw_ptr() as *const c_void)
                        .unwrap_or(ptr::null());
                    let k16_bit = Self::choose_k16_anchor_bit(&stacked_desc, &aux);
                    let h64_tkind = if v3.needs_h64 {
                        if desc.transform_kind != 0 {
                            desc.transform_kind as u32
                        } else {
                            1u32
                        }
                    } else {
                        0u32
                    };
                    let fams = expand_v3_moe_fam_indices(hip, &v3);
                    let uses_u128 = fams.iter().any(|&f| f == 2 || f == 8)
                        || desc.native_dtype == LSI4_DTYPE_F32;
                    let mut descs = Vec::with_capacity(num_experts);
                    for eid in 0..num_experts {
                        let roff = eid * m;
                        descs.push(Lsi4MoeProjDesc {
                            planes_ptr_u64: planes_dev as usize as u64,
                            mc_plan_ptr_u64: mc_plan_dev as usize as u64,
                            bias_ptr_u64: offset_bias_dev_u64(bias_base, bias_dt, roff),
                            post_scale,
                            row_offset_u32: roff as u32,
                            m_total_rows_u32: total_rows as u32,
                        });
                    }
                    let any_h64 = v3.any_h64;
                    let is_strict = v3.is_strict;
                    let needs_nat = v3.needs_nat;
                    let needs_h64 = v3.needs_h64;
                    let nat_views = v3.nat_views;
                    let h64_views = v3.h64_views;
                    keepalive_gpu.push(v3);
                    return Ok(Some(BoundMoeProjSet {
                        descs,
                        bias_dtypes: vec![bias_dt; num_experts],
                        is_native: vec![false; num_experts],
                        any_h64_per_exp: vec![any_h64; num_experts],
                        fam_indices: fams,
                        has_nat_csr,
                        uses_u128,
                        is_strict,
                        all_aligned16: (m % 16) == 0,
                        needs_nat,
                        needs_h64,
                        nat_views,
                        h64_views,
                        k16_bit,
                        h64_tkind,
                        sign_seed_u64: desc.sign_seed_u64,
                        sign_mask_dev,
                        input_scale_inv,
                        native_binds: Vec::new(),
                    }));
                }
            }
        }

        // Case B: L3MC multi-chunk swizzled V3 payload where each expert falls inside one chunk.
        if is_multi_chunk {
            if let Ok(chunks) = self.parse_multi_chunk_dir_any_loc(
                input.planes_ptr,
                input.planes_len,
                planes_loc,
                hip,
                ptr::null_mut(),
            ) {
                let mut chunk_binds: Vec<(
                    usize,
                    usize,
                    *const c_void,
                    *const c_void,
                    *const c_void,
                    u8,
                    Arc<crate::runtime::plan_binder::V3HipPlan>,
                    u32,
                )> = Vec::with_capacity(chunks.len());
                let mut rc = 0usize;
                let mut ok_mc = true;
                for (rel_off, blen, crows) in chunks {
                    if crows == 0 || rc + crows > total_rows || rel_off + blen > input.planes_len {
                        ok_mc = false;
                        break;
                    }
                    let Some(sub_aux) = slice_aux_for_row_chunk(&aux, rc, crows, k) else {
                        ok_mc = false;
                        break;
                    };
                    let mut c_desc = *desc;
                    c_desc.m_rows = crows as u32;
                    c_desc.num_experts = 1;
                    c_desc.flags &= !DESC_FLAG_IS_MULTI_CHUNK_PLANES;
                    c_desc.planes_byte_len = blen as u64;
                    let sub_ptr = unsafe { input.planes_ptr.byte_add(rel_off) };
                    let sub_loc = match planes_loc {
                        PtrLocation::HipDevice(dp) => {
                            PtrLocation::HipDevice(unsafe { dp.byte_add(rel_off) })
                        }
                        other => other,
                    };
                    let Some(v3) = self.try_get_or_build_v3_hip_plan(
                        &c_desc,
                        sub_ptr,
                        blen,
                        sub_loc,
                        &sub_aux,
                        hip,
                        ptr::null_mut(),
                    )?
                    else {
                        ok_mc = false;
                        break;
                    };
                    if !v3.can_run_mc_gemm
                        || (v3.csr_ro_buf.is_some()
                            && ((v3.mc_fam_flags & (MC_CALL_FAM_SUB64_COMP | MC_CALL_FAM_SUB64_CSP))
                                != 0
                                || num_experts > 0x00FF_FFFF))
                        || v3.needs_x_h64_f32
                        || v3.mc_plan_buf.is_none()
                    {
                        ok_mc = false;
                        break;
                    }
                    let p_dev: *const c_void = if let Some(ref rb) = v3.resident_planes_buf {
                        rb.as_raw_ptr() as *const c_void
                    } else {
                        match sub_loc {
                            PtrLocation::HipDevice(dp) => dp as *const c_void,
                            PtrLocation::Host => {
                                let host_slice = unsafe {
                                    std::slice::from_raw_parts(
                                        input.planes_ptr as *const u8,
                                        input.planes_len,
                                    )
                                };
                                let db = hip.upload_bytes(&host_slice[rel_off..rel_off + blen])?;
                                let p = db.as_raw_ptr() as *const c_void;
                                keepalive_gpu.push(Arc::new(db));
                                p
                            }
                            PtrLocation::Null => unreachable!(),
                        }
                    };
                    if let Some(g) =
                        hip.acquire_resident_weight_region(p_dev as usize as u64, blen)
                    {
                        keepalive_gpu.push(Arc::new(g));
                    }
                    let mp_dev = v3.mc_plan_buf.as_ref().unwrap().as_raw_ptr() as *const c_void;
                    let (cb_dev, cb_dt) = if let Some(ref eb) = v3.emb_bias_buf {
                        (eb.as_raw_ptr() as *const c_void, v3.emb_bias_dtype)
                    } else {
                        (ptr::null(), 0)
                    };
                    let k16 = Self::choose_k16_anchor_bit(&c_desc, &sub_aux);
                    chunk_binds.push((rc, crows, p_dev, mp_dev, cb_dev, cb_dt, v3, k16));
                    rc += crows;
                }
                if ok_mc && rc == total_rows {
                    let mut descs = Vec::with_capacity(num_experts);
                    let mut b_dtypes = Vec::with_capacity(num_experts);
                    let mut h64_per_e = Vec::with_capacity(num_experts);
                    let mut fams: Vec<usize> = Vec::new();
                    let mut any_nat_csr = false;
                    let mut any_strict = false;
                    let mut all_al16 = true;
                    let mut needs_nat = false;
                    let mut needs_h64 = false;
                    let mut nat_views = 0u8;
                    let mut h64_views = 0u8;
                    let mut k16_union = 0u32;
                    let mut sm_dev: *const c_void = ptr::null();
                    let mut matched_all = true;

                    for eid in 0..num_experts {
                        let e_start = eid * m;
                        let e_end = e_start + m;
                        if let Some(cb) = chunk_binds
                            .iter()
                            .find(|&&(cs, cr, ..)| e_start >= cs && e_end <= cs + cr)
                        {
                            let local_roff = e_start - cb.0;
                            if (local_roff % 16) != 0 {
                                all_al16 = false;
                            }
                            let (b_ptr, b_dt) = if !ext_bias_dev.is_null() {
                                (offset_bias_dev_u64(ext_bias_dev, ext_bias_dt, e_start), ext_bias_dt)
                            } else {
                                (offset_bias_dev_u64(cb.4, cb.5, local_roff), cb.5)
                            };
                            descs.push(Lsi4MoeProjDesc {
                                planes_ptr_u64: cb.2 as usize as u64,
                                mc_plan_ptr_u64: cb.3 as usize as u64,
                                bias_ptr_u64: b_ptr,
                                post_scale,
                                row_offset_u32: local_roff as u32,
                                m_total_rows_u32: cb.1 as u32,
                            });
                            b_dtypes.push(b_dt);
                            h64_per_e.push(cb.6.any_h64);
                            for fi in expand_v3_moe_fam_indices(hip, &cb.6) {
                                if !fams.contains(&fi) {
                                    fams.push(fi);
                                }
                            }
                            any_nat_csr |= cb.6.csr_ro_buf.is_some();
                            any_strict |= cb.6.is_strict;
                            needs_nat |= cb.6.needs_nat;
                            needs_h64 |= cb.6.needs_h64;
                            nat_views |= cb.6.nat_views;
                            h64_views |= cb.6.h64_views;
                            k16_union |= cb.7;
                            if sm_dev.is_null() {
                                if let Some(ref sb) = cb.6.sign_mask_buf {
                                    sm_dev = sb.as_raw_ptr() as *const c_void;
                                }
                            }
                        } else {
                            matched_all = false;
                            break;
                        }
                    }
                    if matched_all {
                        for cb in chunk_binds {
                            keepalive_gpu.push(cb.6);
                        }
                        let uses_u128 = fams.iter().any(|&f| f == 2 || f == 8)
                            || desc.native_dtype == LSI4_DTYPE_F32;
                        let h64_tkind = if needs_h64 {
                            if desc.transform_kind != 0 {
                                desc.transform_kind as u32
                            } else {
                                1u32
                            }
                        } else {
                            0u32
                        };
                        return Ok(Some(BoundMoeProjSet {
                            descs,
                            bias_dtypes: b_dtypes,
                            is_native: vec![false; num_experts],
                            any_h64_per_exp: h64_per_e,
                            fam_indices: fams,
                            has_nat_csr: any_nat_csr,
                            uses_u128,
                            is_strict: any_strict,
                            all_aligned16: all_al16,
                            needs_nat,
                            needs_h64,
                            nat_views,
                            h64_views,
                            k16_bit: k16_union,
                            h64_tkind,
                            sign_seed_u64: desc.sign_seed_u64,
                            sign_mask_dev: sm_dev,
                            input_scale_inv,
                            native_binds: Vec::new(),
                        }));
                    }
                }
            }
        }

        // Case C: Raw quantized Matrix-Core passthrough (`INT8`, `UINT8`, `INT4`, `UINT4`, `NVFP4`, `FP8_E4M3`, `GPTQ`, or prepackable `FP32`).
        if let Some((raw_ptr, raw_len, raw_loc)) = passthrough_unwrapped {
            if let Some(raw_plan) = self.try_get_or_build_raw_mc_hip_plan(
                &stacked_desc,
                raw_ptr,
                raw_len,
                raw_loc,
                &aux,
                hip,
                ptr::null_mut(),
            )? {
                if raw_plan.perm_k_buf.is_none() && raw_plan.fused_gemv_mode != Some(6) {
                    let w_dev: *const c_void = if let Some(ref rw) = raw_plan.resident_w_buf {
                        rw.as_raw_ptr() as *const c_void
                    } else {
                        match raw_loc {
                            PtrLocation::HipDevice(dp) => dp as *const c_void,
                            PtrLocation::Host => {
                                let raw_slice =
                                    unsafe { std::slice::from_raw_parts(raw_ptr as *const u8, raw_len) };
                                let db = hip.upload_bytes(raw_slice)?;
                                let p = db.as_raw_ptr() as *const c_void;
                                keepalive_gpu.push(Arc::new(db));
                                p
                            }
                            PtrLocation::Null => unreachable!(),
                        }
                    };
                    if let Some(g) =
                        hip.acquire_resident_weight_region(w_dev as usize as u64, raw_len)
                    {
                        keepalive_gpu.push(Arc::new(g));
                    }
                    let mc_plan_dev = raw_plan.mc_plan_buf.as_raw_ptr() as *const c_void;
                    let k16_bit = Self::choose_k16_anchor_bit(&stacked_desc, &aux);
                    let fams =
                        expand_fam_bits_to_indices(raw_plan.mc_fam_flags, raw_plan.is_raw_mode);
                    let uses_u128 = fams.iter().any(|&f| f == 2 || f == 8)
                        || desc.native_dtype == LSI4_DTYPE_F32;
                    let is_strict =
                        Self::should_promote_bfp24(&stacked_desc, !aux.qzeros_ptr.is_null());
                    let nat_views = raw_plan.nat_views;
                    let mut descs = Vec::with_capacity(num_experts);
                    for eid in 0..num_experts {
                        let roff = eid * m;
                        descs.push(Lsi4MoeProjDesc {
                            planes_ptr_u64: w_dev as usize as u64,
                            mc_plan_ptr_u64: mc_plan_dev as usize as u64,
                            bias_ptr_u64: offset_bias_dev_u64(ext_bias_dev, ext_bias_dt, roff),
                            post_scale,
                            row_offset_u32: roff as u32,
                            m_total_rows_u32: total_rows as u32,
                        });
                    }
                    keepalive_gpu.push(raw_plan);
                    return Ok(Some(BoundMoeProjSet {
                        descs,
                        bias_dtypes: vec![ext_bias_dt; num_experts],
                        is_native: vec![false; num_experts],
                        any_h64_per_exp: vec![false; num_experts],
                        fam_indices: fams,
                        has_nat_csr: false,
                        uses_u128,
                        is_strict,
                        all_aligned16: (m % 16) == 0,
                        needs_nat: true,
                        needs_h64: false,
                        nat_views,
                        h64_views: 0,
                        k16_bit,
                        h64_tkind: 0,
                        sign_seed_u64: 0,
                        sign_mask_dev: ptr::null(),
                        input_scale_inv,
                        native_binds: Vec::new(),
                    }));
                }
            }

            // Case D: Unquantizable native float passthrough (`BF16`, `FP16`, `FP32`) routed to normal `hipBLASLt`.
            if matches!(
                desc.native_dtype,
                LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32
            ) && aux.scale_ptr.is_null()
                && aux.qzeros_ptr.is_null()
                && aux.g_idx_ptr.is_null()
                && (desc.transform_kind == 0 || (desc.flags & DESC_FLAG_IS_PASSTHROUGH) != 0)
            {
                let w_base_dev: *const c_void = match raw_loc {
                    PtrLocation::HipDevice(dp) => dp as *const c_void,
                    PtrLocation::Host => {
                        let raw_slice =
                            unsafe { std::slice::from_raw_parts(raw_ptr as *const u8, raw_len) };
                        let db = hip.upload_bytes(raw_slice)?;
                        let p = db.as_raw_ptr() as *const c_void;
                        keepalive_gpu.push(Arc::new(db));
                        p
                    }
                    PtrLocation::Null => unreachable!(),
                };
                let per_e_bytes = dtype_byte_len(desc.native_dtype, m * k);
                let alpha = aux.tensor_scale_s2 * aux.post_scale_f32;
                let mut descs = Vec::with_capacity(num_experts);
                let mut native_binds = Vec::with_capacity(num_experts);
                for eid in 0..num_experts {
                    let w_e = unsafe { w_base_dev.byte_add(eid * per_e_bytes) };
                    let b_e_u64 = offset_bias_dev_u64(ext_bias_dev, ext_bias_dt, eid * m);
                    descs.push(Lsi4MoeProjDesc {
                        planes_ptr_u64: w_e as usize as u64,
                        mc_plan_ptr_u64: 0,
                        bias_ptr_u64: b_e_u64,
                        post_scale,
                        row_offset_u32: 0,
                        m_total_rows_u32: eid as u32,
                    });
                    native_binds.push(NativeMoeProjBind {
                        eid: eid as u32,
                        nat_slot: eid as u32,
                        w_dev: w_e,
                        bias_dev: b_e_u64 as usize as *const c_void,
                        bias_dtype: ext_bias_dt,
                        native_dtype: desc.native_dtype,
                        alpha,
                    });
                }
                return Ok(Some(BoundMoeProjSet {
                    descs,
                    bias_dtypes: vec![0; num_experts],
                    is_native: vec![true; num_experts],
                    any_h64_per_exp: vec![false; num_experts],
                    fam_indices: Vec::new(),
                    has_nat_csr: false,
                    uses_u128: desc.native_dtype == LSI4_DTYPE_F32,
                    is_strict: false,
                    all_aligned16: true,
                    needs_nat: false,
                    needs_h64: false,
                    nat_views: 0,
                    h64_views: 0,
                    k16_bit: 0,
                    h64_tkind: 0,
                    sign_seed_u64: 0,
                    sign_mask_dev: ptr::null(),
                    input_scale_inv,
                    native_binds,
                }));
            }
        }

        Ok(None)
    }

    /// Bind `num_experts` individual `[m, k]` expert projections (`row_offset == 0`) into a unified
    /// `BoundMoeProjSet`, packing all single-chunk host `V3` payloads into one `256`-byte-aligned
    /// contiguous `VRAM` slab (`1` `hipMalloc` per projection group instead of `num_experts`).
    ///
    /// Used by: `Self::create_moe_experts_plan_per_expert`.
    /// Calls: `classify_ptr_safe`, `Self::resolve_aux_bundle`, `Self::try_unwrap_direct_passthrough`,
    /// `HipBackend::upload_bytes`, and `Self::bind_stacked_moe_proj_rdna4`.
    fn bind_per_expert_moe_projs_rdna4(
        &self,
        hip: &HipBackend,
        inputs: &[Lsi4MoeProjInput<'_>],
        m: usize,
        k: usize,
        keepalive_gpu: &mut Vec<Arc<dyn Any + Send + Sync>>,
    ) -> Result<Option<BoundMoeProjSet>, String> {
        let num_experts = inputs.len();
        let mut slab_offsets: Vec<Option<usize>> = vec![None; num_experts];
        let mut total_slab_bytes = if (self.opts.flags & 1) != 0 {
            (NEXT_MOE_SLAB_GEN.fetch_add(1, Ordering::Relaxed) & 63) * 256
        } else {
            0usize
        };
        let mut any_slab_item = false;

        for (eid, &inp) in inputs.iter().enumerate() {
            if inp.desc.m_rows as usize != m || inp.desc.k_cols as usize != k {
                return Err("per-expert MoE projection shape mismatch".to_string());
            }
            let loc = classify_ptr_safe(inp.planes_ptr, inp.mem_flags, Some(hip));
            if matches!(loc, PtrLocation::Host)
                && !inp.planes_ptr.is_null()
                && inp.planes_len > 0
                && (inp.desc.flags & (DESC_FLAG_IS_PASSTHROUGH | DESC_FLAG_IS_MULTI_CHUNK_PLANES))
                    == 0
            {
                let aux =
                    self.resolve_aux_bundle(inp.desc, inp.aux, inp.mem_flags, ptr::null_mut())?;
                let mut single_desc = *inp.desc;
                single_desc.m_rows = m as u32;
                single_desc.num_experts = 1;
                let is_raw = self
                    .try_unwrap_direct_passthrough(
                        &single_desc,
                        inp.planes_ptr,
                        inp.planes_len,
                        PtrLocation::Host,
                        aux.gptq_k_major,
                        Some(hip),
                        ptr::null_mut(),
                    )?
                    .is_some();
                if !is_raw {
                    let aligned_off = (total_slab_bytes + 255) & !255;
                    slab_offsets[eid] = Some(aligned_off);
                    total_slab_bytes = aligned_off
                        .checked_add(inp.planes_len)
                        .ok_or("per-expert MoE slab byte overflow")?;
                    any_slab_item = true;
                }
            }
        }

        let slab_dev_ptr: Option<*const c_void> = if any_slab_item {
            let mut slab = vec![0u8; total_slab_bytes];
            for (eid, &inp) in inputs.iter().enumerate() {
                if let Some(off) = slab_offsets[eid] {
                    let src = unsafe {
                        std::slice::from_raw_parts(inp.planes_ptr as *const u8, inp.planes_len)
                    };
                    slab[off..off + inp.planes_len].copy_from_slice(src);
                }
            }
            let slab_buf = Arc::new(hip.upload_bytes(&slab)?);
            let base_ptr = slab_buf.as_raw_ptr() as *const c_void;
            keepalive_gpu.push(slab_buf);
            Some(base_ptr)
        } else {
            None
        };

        let mut descs = Vec::with_capacity(num_experts);
        let mut bias_dtypes = Vec::with_capacity(num_experts);
        let mut is_native = Vec::with_capacity(num_experts);
        let mut any_h64_per_exp = Vec::with_capacity(num_experts);
        let mut fam_indices: Vec<usize> = Vec::new();
        let mut has_nat_csr = false;
        let mut uses_u128 = false;
        let mut is_strict = false;
        let mut needs_nat = false;
        let mut needs_h64 = false;
        let mut nat_views = 0u8;
        let mut h64_views = 0u8;
        let mut k16_bit = 0u32;
        let mut h64_tkind = 0u32;
        let mut sign_seed_u64 = 0u64;
        let mut sign_mask_dev: *const c_void = ptr::null();
        let mut input_scale_inv = 1.0f32;
        let mut native_binds: Vec<NativeMoeProjBind> = Vec::new();

        for (eid, &inp) in inputs.iter().enumerate() {
            let pre_dev = match (slab_dev_ptr, slab_offsets[eid]) {
                (Some(base), Some(off)) => Some(unsafe { base.byte_add(off) }),
                _ => None,
            };
            let Some(mut single) =
                self.bind_stacked_moe_proj_rdna4(hip, inp, 1, m, k, pre_dev, keepalive_gpu)?
            else {
                return Ok(None);
            };
            let mut d0 = single.descs[0];
            if single.is_native[0] {
                let nat_slot = native_binds.len() as u32;
                d0.m_total_rows_u32 = nat_slot;
                let mut nb = single.native_binds[0];
                nb.eid = eid as u32;
                nb.nat_slot = nat_slot;
                native_binds.push(nb);
            }
            descs.push(d0);
            bias_dtypes.push(single.bias_dtypes[0]);
            is_native.push(single.is_native[0]);
            any_h64_per_exp.push(single.any_h64_per_exp[0]);
            for fi in single.fam_indices.drain(..) {
                if !fam_indices.contains(&fi) {
                    fam_indices.push(fi);
                }
            }
            has_nat_csr |= single.has_nat_csr;
            uses_u128 |= single.uses_u128;
            is_strict |= single.is_strict;
            needs_nat |= single.needs_nat;
            if single.needs_h64 {
                if needs_h64
                    && (h64_tkind != single.h64_tkind || sign_seed_u64 != single.sign_seed_u64)
                {
                    return Ok(None);
                }
                needs_h64 = true;
                h64_tkind = single.h64_tkind;
                sign_seed_u64 = single.sign_seed_u64;
                if sign_mask_dev.is_null() {
                    sign_mask_dev = single.sign_mask_dev;
                }
            }
            nat_views |= single.nat_views;
            h64_views |= single.h64_views;
            k16_bit |= single.k16_bit;
            if eid == 0 {
                input_scale_inv = single.input_scale_inv;
            }
        }

        Ok(Some(BoundMoeProjSet {
            descs,
            bias_dtypes,
            is_native,
            any_h64_per_exp,
            fam_indices,
            has_nat_csr,
            uses_u128,
            is_strict,
            all_aligned16: true,
            needs_nat,
            needs_h64,
            nat_views,
            h64_views,
            k16_bit,
            h64_tkind,
            sign_seed_u64,
            sign_mask_dev,
            input_scale_inv,
            native_binds,
        }))
    }

    /// Pre-build a device-resident `Lsi4MoeGroupedPlan` (`128 * num_experts` bytes uploaded once to
    /// VRAM) for a single grouped Mixture-of-Experts projection.
    ///
    /// Used by: `c_abi_exports::lsi4_moe_grouped_plan_create`,
    /// `Lsi4ModelHandle::get_or_build_tensor_moe_grouped_plan`, and `Self::exec_moe_grouped_desc`.
    /// Calls: `HipBackend::has_grouped_moe_kernels`, `Self::bind_stacked_moe_proj_rdna4`,
    /// and `HipBuffer::upload_raw`.
    pub fn create_moe_grouped_plan(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        aux_opt: Option<&Lsi4AuxTensors>,
        mem_flags: u32,
    ) -> Result<Lsi4MoeGroupedPlan, String> {
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        let num_experts = desc.num_experts.max(1) as usize;
        if m == 0 || k == 0 || planes_ptr.is_null() || planes_len == 0 {
            return Err("invalid descriptor or null planes in create_moe_grouped_plan".to_string());
        }

        let mut keepalive_gpu: Vec<Arc<dyn Any + Send + Sync>> = Vec::new();
        if self.active_backend == LSI4_BACKEND_HIP {
            if let Some(ref hip) = self.hip {
                if hip.has_grouped_moe_kernels() && desc.native_dtype != LSI4_DTYPE_F64 {
                    let inp = Lsi4MoeProjInput {
                        desc,
                        planes_ptr,
                        planes_len,
                        aux: aux_opt,
                        mem_flags,
                    };
                    if let Some(bound) = self.bind_stacked_moe_proj_rdna4(
                        hip,
                        inp,
                        num_experts,
                        m,
                        k,
                        None,
                        &mut keepalive_gpu,
                    )? {
                        let zero_proj = Lsi4MoeProjDesc::default();
                        let mut host_table = Vec::with_capacity(num_experts);
                        for eid in 0..num_experts {
                            let mut eflags = LSI4_MOE_EXPERT_FLAG_ACTIVE
                                | ((bound.bias_dtypes[eid] as u32)
                                    << MOE_EXP_DOWN_BIAS_DTYPE_SHIFT);
                            if bound.is_native[eid] {
                                eflags |= LSI4_MOE_EXPERT_FLAG_NATIVE_HIPBLASLT;
                            }
                            if bound.any_h64_per_exp[eid] {
                                eflags |= LSI4_MOE_EXPERT_FLAG_INTER_NEEDS_H64;
                            }
                            host_table.push(Lsi4MoeExpertPtrs {
                                gate: zero_proj,
                                up: zero_proj,
                                down: bound.descs[eid],
                                expert_index_u32: eid as u32,
                                expert_flags_u32: eflags,
                            });
                        }
                        let (d_expert_table, _) = HipBuffer::upload_raw(&hip.api, &host_table)?;
                        let has_mc = bound.is_native.iter().any(|&n| !n);
                        let has_nat = bound.is_native.iter().any(|&n| n);
                        return Ok(Lsi4MoeGroupedPlan {
                            vk_plan: None,
                            num_experts: num_experts as u32,
                            m_rows: m as u32,
                            k_cols: k as u32,
                            native_dtype: desc.native_dtype,
                            desc: *desc,
                            planes_ptr,
                            planes_len,
                            aux_copy: aux_opt.copied(),
                            plan_mem_flags: mem_flags,
                            d_expert_table: Some(d_expert_table),
                            has_mc_experts: has_mc,
                            has_native_experts: has_nat,
                            fam_indices: bound.fam_indices,
                            has_nat_csr: bound.has_nat_csr,
                            uses_u128: bound.uses_u128,
                            is_strict: bound.is_strict,
                            all_aligned16: bound.all_aligned16,
                            needs_nat: bound.needs_nat,
                            needs_h64: bound.needs_h64,
                            nat_views: bound.nat_views,
                            h64_views: bound.h64_views,
                            k16_bit: bound.k16_bit,
                            h64_tkind: bound.h64_tkind,
                            sign_seed_u64: bound.sign_seed_u64,
                            sign_mask_dev: bound.sign_mask_dev,
                            input_scale_inv: bound.input_scale_inv,
                            native_binds: bound.native_binds,
                            hip_api: Some(Arc::clone(&hip.api)),
                            gpu_launched: AtomicBool::new(false),
                            _keepalive_gpu: keepalive_gpu,
                            _keepalive_host: None,
                        });
                    }
                }
            }
        }

        if self.active_backend == LSI4_BACKEND_VULKAN {
            if let Some(ref vk) = self.vulkan {
                if vk.has_moe_and_conv_shaders() && desc.native_dtype != LSI4_DTYPE_F64 {
                    let inp = Lsi4MoeProjInput {
                        desc,
                        planes_ptr,
                        planes_len,
                        aux: aux_opt,
                        mem_flags,
                    };
                    if let Some(vkp) =
                        self.try_build_vulkan_moe_grouped_plan(vk, inp, num_experts, m, k)?
                    {
                        return Ok(Lsi4MoeGroupedPlan {
                            vk_plan: Some(vkp),
                            num_experts: num_experts as u32,
                            m_rows: m as u32,
                            k_cols: k as u32,
                            native_dtype: desc.native_dtype,
                            desc: *desc,
                            planes_ptr,
                            planes_len,
                            aux_copy: aux_opt.copied(),
                            plan_mem_flags: mem_flags,
                            d_expert_table: None,
                            has_mc_experts: false,
                            has_native_experts: false,
                            fam_indices: Vec::new(),
                            has_nat_csr: false,
                            uses_u128: false,
                            is_strict: false,
                            all_aligned16: true,
                            needs_nat: false,
                            needs_h64: false,
                            nat_views: 0,
                            h64_views: 0,
                            k16_bit: 0,
                            h64_tkind: 0,
                            sign_seed_u64: 0,
                            sign_mask_dev: ptr::null(),
                            input_scale_inv: 1.0,
                            native_binds: Vec::new(),
                            hip_api: self.hip.as_ref().map(|h| Arc::clone(&h.api)),
                            gpu_launched: AtomicBool::new(false),
                            _keepalive_gpu: keepalive_gpu,
                            _keepalive_host: None,
                        });
                    }
                }
            }
        }

        Ok(Lsi4MoeGroupedPlan {
            vk_plan: None,
            num_experts: num_experts as u32,
            m_rows: m as u32,
            k_cols: k as u32,
            native_dtype: desc.native_dtype,
            desc: *desc,
            planes_ptr,
            planes_len,
            aux_copy: aux_opt.copied(),
            plan_mem_flags: mem_flags,
            d_expert_table: None,
            has_mc_experts: false,
            has_native_experts: false,
            fam_indices: Vec::new(),
            has_nat_csr: false,
            uses_u128: false,
            is_strict: false,
            all_aligned16: true,
            needs_nat: false,
            needs_h64: false,
            nat_views: 0,
            h64_views: 0,
            k16_bit: 0,
            h64_tkind: 0,
            sign_seed_u64: 0,
            sign_mask_dev: ptr::null(),
            input_scale_inv: 1.0,
            native_binds: Vec::new(),
            hip_api: self.hip.as_ref().map(|h| Arc::clone(&h.api)),
            gpu_launched: AtomicBool::new(false),
            _keepalive_gpu: keepalive_gpu,
            _keepalive_host: None,
        })
    }

    /// Assemble an `Lsi4MoeExpertsPlan` from bound `(gate, up, down)` sets + optional CPU VNNI host payload.
    ///
    /// Used by: `Self::create_moe_experts_plan_stacked` and `Self::create_moe_experts_plan_per_expert`.
    /// Calls: `HipBuffer::upload_raw`.
    fn finish_moe_experts_plan_from_sets(
        &self,
        hip_opt: Option<&HipBackend>,
        num_experts: usize,
        inter_dim: usize,
        hidden_dim: usize,
        native_dtype: u8,
        bound_opt: Option<(BoundMoeProjSet, BoundMoeProjSet, BoundMoeProjSet)>,
        cpu_host: Option<CpuMoeExpertsHost>,
        keepalive_gpu: Vec<Arc<dyn Any + Send + Sync>>,
    ) -> Result<Lsi4MoeExpertsPlan, String> {
        if let (Some(hip), Some((g_set, u_set, d_set))) = (hip_opt, bound_opt) {
            let mut host_table = Vec::with_capacity(num_experts);
            let mut native_triplets = Vec::new();
            let mut has_mc = false;
            let mut has_nat = false;

            for eid in 0..num_experts {
                let any_nat = g_set.is_native[eid] || u_set.is_native[eid] || d_set.is_native[eid];
                if any_nat && !(g_set.is_native[eid] && u_set.is_native[eid] && d_set.is_native[eid])
                {
                    return Err(format!(
                        "expert {} mixes native float and quantized projections across gate/up/down",
                        eid
                    ));
                }
                let mut d_desc = d_set.descs[eid];
                let mut eflags = LSI4_MOE_EXPERT_FLAG_ACTIVE
                    | LSI4_MOE_EXPERT_FLAG_HAS_UP_SWIGLU
                    | ((g_set.bias_dtypes[eid] as u32) << MOE_EXP_GATE_BIAS_DTYPE_SHIFT)
                    | ((u_set.bias_dtypes[eid] as u32) << MOE_EXP_UP_BIAS_DTYPE_SHIFT)
                    | ((d_set.bias_dtypes[eid] as u32) << MOE_EXP_DOWN_BIAS_DTYPE_SHIFT);
                if any_nat {
                    has_nat = true;
                    let nat_slot = native_triplets.len() as u32;
                    d_desc.m_total_rows_u32 = nat_slot;
                    eflags |= LSI4_MOE_EXPERT_FLAG_NATIVE_HIPBLASLT;
                    let gb = g_set
                        .native_binds
                        .iter()
                        .copied()
                        .find(|b| b.eid as usize == eid)
                        .unwrap();
                    let ub = u_set
                        .native_binds
                        .iter()
                        .copied()
                        .find(|b| b.eid as usize == eid)
                        .unwrap();
                    let db = d_set
                        .native_binds
                        .iter()
                        .copied()
                        .find(|b| b.eid as usize == eid)
                        .unwrap();
                    native_triplets.push(NativeMoeTripletBind {
                        eid: eid as u32,
                        nat_slot,
                        gate: gb,
                        up: ub,
                        down: db,
                    });
                } else {
                    has_mc = true;
                    if d_set.needs_nat {
                        eflags |= LSI4_MOE_EXPERT_FLAG_INTER_NEEDS_NAT;
                    }
                    if d_set.any_h64_per_exp[eid] {
                        eflags |= LSI4_MOE_EXPERT_FLAG_INTER_NEEDS_H64;
                    }
                }
                host_table.push(Lsi4MoeExpertPtrs {
                    gate: g_set.descs[eid],
                    up: u_set.descs[eid],
                    down: d_desc,
                    expert_index_u32: eid as u32,
                    expert_flags_u32: eflags,
                });
            }

            let (d_expert_table, _) = HipBuffer::upload_raw(&hip.api, &host_table)?;

            let mut union_gu_fams = g_set.fam_indices.clone();
            for &fi in &u_set.fam_indices {
                if !union_gu_fams.contains(&fi) {
                    union_gu_fams.push(fi);
                }
            }
            let single_gu_fam = if union_gu_fams.len() == 1 {
                Some(union_gu_fams[0])
            } else {
                None
            };
            let gu_sub64_or_multi = single_gu_fam.is_none_or(|fi| fi == 5 || fi == 6);
            let is_fast_dyadic_gu = matches!(
                single_gu_fam,
                Some(MOE_FAM_IDX_BF16_FAST | MOE_FAM_IDX_FP16_FAST)
            );
            let is_fast_dyadic_down = d_set.fam_indices.len() == 1
                && matches!(
                    d_set.fam_indices[0],
                    MOE_FAM_IDX_BF16_FAST | MOE_FAM_IDX_FP16_FAST
                );
            let can_use_fused_gate_up = has_mc
                && !gu_sub64_or_multi
                && (is_fast_dyadic_gu || (!g_set.has_nat_csr && !u_set.has_nat_csr))
                && (is_fast_dyadic_down || !d_set.has_nat_csr)
                && g_set.all_aligned16
                && u_set.all_aligned16
                && (inter_dim % 16 == 0)
                && !d_set.needs_h64
                && (d_set.k16_bit & 256) == 0;

            let in_needs_h64 = g_set.needs_h64 || u_set.needs_h64;
            let in_h64_tkind = if g_set.needs_h64 {
                g_set.h64_tkind
            } else {
                u_set.h64_tkind
            };
            let in_sign_seed = if g_set.needs_h64 {
                g_set.sign_seed_u64
            } else {
                u_set.sign_seed_u64
            };
            let in_sm_dev = if !g_set.sign_mask_dev.is_null() {
                g_set.sign_mask_dev
            } else {
                u_set.sign_mask_dev
            };

            return Ok(Lsi4MoeExpertsPlan {
                vk_plan: None,
                num_experts: num_experts as u32,
                inter_dim: inter_dim as u32,
                hidden_dim: hidden_dim as u32,
                native_dtype,
                d_expert_table: Some(d_expert_table),
                has_mc_experts: has_mc,
                has_native_experts: has_nat,
                can_use_fused_gate_up,
                fused_gu_fam_idx: single_gu_fam.unwrap_or(1),
                gate_fams: g_set.fam_indices,
                up_fams: u_set.fam_indices,
                down_fams: d_set.fam_indices,
                gate_aligned16: g_set.all_aligned16,
                up_aligned16: u_set.all_aligned16,
                down_aligned16: d_set.all_aligned16,
                gate_has_nat_csr: g_set.has_nat_csr,
                up_has_nat_csr: u_set.has_nat_csr,
                down_has_nat_csr: d_set.has_nat_csr,
                gu_uses_u128: g_set.uses_u128 || u_set.uses_u128,
                down_uses_u128: d_set.uses_u128,
                in_is_strict: g_set.is_strict || u_set.is_strict,
                in_needs_nat: g_set.needs_nat || u_set.needs_nat,
                in_needs_h64,
                in_nat_views: g_set.nat_views | u_set.nat_views,
                in_h64_views: g_set.h64_views | u_set.h64_views,
                in_k16_bit: g_set.k16_bit | u_set.k16_bit,
                in_h64_tkind,
                in_sign_seed_u64: in_sign_seed,
                in_sign_mask_dev: in_sm_dev,
                in_scale_inv: g_set.input_scale_inv,
                down_is_strict: d_set.is_strict,
                down_needs_nat: d_set.needs_nat,
                down_needs_h64: d_set.needs_h64,
                down_nat_views: d_set.nat_views,
                down_h64_views: d_set.h64_views,
                down_k16_bit: d_set.k16_bit,
                down_h64_tkind: d_set.h64_tkind,
                down_sign_seed_u64: d_set.sign_seed_u64,
                down_sign_mask_dev: d_set.sign_mask_dev,
                down_input_scale_inv: d_set.input_scale_inv,
                native_triplets,
                cpu_host,
                hip_api: Some(Arc::clone(&hip.api)),
                gpu_launched: AtomicBool::new(false),
                _keepalive_gpu: keepalive_gpu,
                _keepalive_host: None,
            });
        }

        Ok(Lsi4MoeExpertsPlan {
            vk_plan: None,
            num_experts: num_experts as u32,
            inter_dim: inter_dim as u32,
            hidden_dim: hidden_dim as u32,
            native_dtype,
            d_expert_table: None,
            has_mc_experts: false,
            has_native_experts: false,
            can_use_fused_gate_up: false,
            fused_gu_fam_idx: 1,
            gate_fams: Vec::new(),
            up_fams: Vec::new(),
            down_fams: Vec::new(),
            gate_aligned16: true,
            up_aligned16: true,
            down_aligned16: true,
            gate_has_nat_csr: false,
            up_has_nat_csr: false,
            down_has_nat_csr: false,
            gu_uses_u128: false,
            down_uses_u128: false,
            in_is_strict: false,
            in_needs_nat: false,
            in_needs_h64: false,
            in_nat_views: 0,
            in_h64_views: 0,
            in_k16_bit: 0,
            in_h64_tkind: 0,
            in_sign_seed_u64: 0,
            in_sign_mask_dev: ptr::null(),
            in_scale_inv: 1.0,
            down_is_strict: false,
            down_needs_nat: false,
            down_needs_h64: false,
            down_nat_views: 0,
            down_h64_views: 0,
            down_k16_bit: 0,
            down_h64_tkind: 0,
            down_sign_seed_u64: 0,
            down_sign_mask_dev: ptr::null(),
            down_input_scale_inv: 1.0,
            native_triplets: Vec::new(),
            cpu_host,
            hip_api: self.hip.as_ref().map(|h| Arc::clone(&h.api)),
            gpu_launched: AtomicBool::new(false),
            _keepalive_gpu: keepalive_gpu,
            _keepalive_host: None,
        })
    }

    /// Pre-build a device-resident `Lsi4MoeExpertsPlan` from either separate stacked
    /// `[num_experts, inter_dim, hidden_dim]` (`gate`, `up`) or a single fused
    /// `[num_experts, 2 * inter_dim, hidden_dim]` `gate_up_proj` passed as both `gate` and `up`
    /// alongside `[num_experts, hidden_dim, inter_dim]` (`down`) (`0` duplicate VRAM uploads).
    ///
    /// Used by: `c_abi_exports::lsi4_moe_experts_plan_create_stacked`,
    /// `Lsi4ModelHandle::get_or_build_moe_experts_plan`, `Self::exec_moe_experts_swiglu_desc`, and MoE parity tests.
    /// Calls: `HipBackend::has_grouped_moe_kernels`, `Self::bind_stacked_moe_proj_rdna4`,
    /// `split_fused_gate_up_bound_set`, `Self::resolve_aux_bundle`, `Self::read_planes_cached`,
    /// and `Self::finish_moe_experts_plan_from_sets`.
    pub fn create_moe_experts_plan_stacked(
        &self,
        gate: Lsi4MoeProjInput<'_>,
        up: Lsi4MoeProjInput<'_>,
        down: Lsi4MoeProjInput<'_>,
    ) -> Result<Lsi4MoeExpertsPlan, String> {
        let is_fused_gate_up = !gate.planes_ptr.is_null()
            && gate.planes_ptr == up.planes_ptr
            && gate.planes_len == up.planes_len
            && down.desc.k_cols > 0
            && gate.desc.m_rows == 2 * down.desc.k_cols
            && up.desc.m_rows == 2 * down.desc.k_cols;
        let inter_dim = if is_fused_gate_up {
            down.desc.k_cols as usize
        } else {
            gate.desc.m_rows as usize
        };
        let expected_gu_rows = if is_fused_gate_up {
            2 * inter_dim
        } else {
            inter_dim
        };
        let hidden_dim = gate.desc.k_cols as usize;
        let num_experts = gate.desc.num_experts.max(1) as usize;
        if inter_dim == 0
            || hidden_dim == 0
            || gate.desc.m_rows as usize != expected_gu_rows
            || up.desc.m_rows as usize != expected_gu_rows
            || up.desc.k_cols as usize != hidden_dim
            || up.desc.num_experts.max(1) as usize != num_experts
            || down.desc.m_rows as usize != hidden_dim
            || down.desc.k_cols as usize != inter_dim
            || down.desc.num_experts.max(1) as usize != num_experts
        {
            return Err("mismatched gate/up/down dimensions in create_moe_experts_plan_stacked".to_string());
        }

        if self.active_backend == LSI4_BACKEND_VULKAN {
            if let Some(ref vk) = self.vulkan {
                if vk.has_moe_and_conv_shaders() && gate.desc.native_dtype != LSI4_DTYPE_F64 {
                    if let Some(vkp) = self.try_build_vulkan_moe_experts_plan_stacked(
                        vk,
                        gate,
                        up,
                        down,
                        is_fused_gate_up,
                        num_experts,
                        inter_dim,
                        hidden_dim,
                    )? {
                        let mut plan = self.finish_moe_experts_plan_from_sets(
                            self.hip.as_ref(),
                            num_experts,
                            inter_dim,
                            hidden_dim,
                            down.desc.native_dtype,
                            None,
                            None,
                            Vec::new(),
                        )?;
                        plan.down_input_scale_inv = vkp.down_input_scale_inv;
                        plan.vk_plan = Some(vkp);
                        return Ok(plan);
                    }
                }
            }
        }

        let mut keepalive_gpu: Vec<Arc<dyn Any + Send + Sync>> = Vec::new();
        let mut bound_opt = None;
        if self.active_backend == LSI4_BACKEND_HIP {
            if let Some(ref hip) = self.hip {
                if hip.has_grouped_moe_kernels() && gate.desc.native_dtype != LSI4_DTYPE_F64 {
                    let mut host_upload_bytes: u64 = 0;
                    let upload_inputs: &[Lsi4MoeProjInput<'_>] = if is_fused_gate_up {
                        &[gate, down]
                    } else {
                        &[gate, up, down]
                    };
                    for &inp in upload_inputs {
                        if matches!(
                            classify_ptr_safe(inp.planes_ptr, inp.mem_flags, Some(hip)),
                            PtrLocation::Host
                        ) {
                            host_upload_bytes =
                                host_upload_bytes.saturating_add(inp.planes_len as u64);
                        }
                    }
                    let can_upload_gpu = host_upload_bytes == 0
                        || (self.vram_budget_bytes > 0
                            && {
                                let g = self.resident_bytes.lock().unwrap();
                                g.saturating_add(host_upload_bytes) <= self.vram_budget_bytes
                            }
                            && hip
                                .mem_info()
                                .map(|(free, _)| {
                                    (free as u64)
                                        > host_upload_bytes.saturating_add(512 * 1024 * 1024)
                                })
                                .unwrap_or(true));
                    if can_upload_gpu {
                        let res_before = *self.resident_bytes.lock().unwrap();
                        let gu_ds_opt = if is_fused_gate_up {
                            match (
                                self.bind_stacked_moe_proj_rdna4(
                                    hip,
                                    gate,
                                    2 * num_experts,
                                    inter_dim,
                                    hidden_dim,
                                    None,
                                    &mut keepalive_gpu,
                                )?,
                                self.bind_stacked_moe_proj_rdna4(
                                    hip,
                                    down,
                                    num_experts,
                                    hidden_dim,
                                    inter_dim,
                                    None,
                                    &mut keepalive_gpu,
                                )?,
                            ) {
                                (Some(fused_gu), Some(ds)) => {
                                    let (gs, us) =
                                        split_fused_gate_up_bound_set(fused_gu, num_experts);
                                    Some((gs, us, ds))
                                }
                                _ => None,
                            }
                        } else {
                            match (
                                self.bind_stacked_moe_proj_rdna4(
                                    hip,
                                    gate,
                                    num_experts,
                                    inter_dim,
                                    hidden_dim,
                                    None,
                                    &mut keepalive_gpu,
                                )?,
                                self.bind_stacked_moe_proj_rdna4(
                                    hip,
                                    up,
                                    num_experts,
                                    inter_dim,
                                    hidden_dim,
                                    None,
                                    &mut keepalive_gpu,
                                )?,
                                self.bind_stacked_moe_proj_rdna4(
                                    hip,
                                    down,
                                    num_experts,
                                    hidden_dim,
                                    inter_dim,
                                    None,
                                    &mut keepalive_gpu,
                                )?,
                            ) {
                                (Some(gs), Some(us), Some(ds)) => Some((gs, us, ds)),
                                _ => None,
                            }
                        };
                        if let Some((gs, us, ds)) = gu_ds_opt {
                            if !(gs.needs_h64
                                && us.needs_h64
                                && (gs.h64_tkind != us.h64_tkind
                                    || gs.sign_seed_u64 != us.sign_seed_u64))
                            {
                                bound_opt = Some((gs, us, ds));
                            }
                        }
                        if bound_opt.is_some() && host_upload_bytes > 0 {
                            let mut g = self.resident_bytes.lock().unwrap();
                            let already = (*g).saturating_sub(res_before);
                            *g = (*g).saturating_add(host_upload_bytes.saturating_sub(already));
                        }
                    }
                }
            }
        }
        if bound_opt.is_none() {
            keepalive_gpu.clear();
        }

        let cpu_host = if bound_opt.is_none() {
            let hip_ref = self.hip.as_ref();
            let vk_ref = self.vulkan.as_ref();
            let g_aux =
                self.resolve_aux_bundle(gate.desc, gate.aux, gate.mem_flags, ptr::null_mut())?;
            let u_aux = self.resolve_aux_bundle(up.desc, up.aux, up.mem_flags, ptr::null_mut())?;
            let d_aux =
                self.resolve_aux_bundle(down.desc, down.aux, down.mem_flags, ptr::null_mut())?;
            let g_loc = classify_ptr_safe_with_vk(gate.planes_ptr, gate.mem_flags, hip_ref, vk_ref);
            let d_loc = classify_ptr_safe_with_vk(down.planes_ptr, down.mem_flags, hip_ref, vk_ref);
            let gp: Arc<[u8]> = Arc::from(
                self.read_planes_cached(gate.planes_ptr, gate.planes_len, g_loc, gate.desc, ptr::null_mut())?
                    .to_vec(),
            );
            let up_b: Arc<[u8]> = if is_fused_gate_up {
                Arc::clone(&gp)
            } else {
                let u_loc =
                    classify_ptr_safe_with_vk(up.planes_ptr, up.mem_flags, hip_ref, vk_ref);
                Arc::from(
                    self.read_planes_cached(
                        up.planes_ptr,
                        up.planes_len,
                        u_loc,
                        up.desc,
                        ptr::null_mut(),
                    )?
                    .to_vec(),
                )
            };
            let dp: Arc<[u8]> = Arc::from(
                self.read_planes_cached(down.planes_ptr, down.planes_len, d_loc, down.desc, ptr::null_mut())?
                    .to_vec(),
            );
            let mut gd = *gate.desc;
            gd.tensor_scale_s2 = g_aux.tensor_scale_s2;
            gd.post_scale_f32 = g_aux.post_scale_f32;
            let mut ud = *up.desc;
            ud.tensor_scale_s2 = u_aux.tensor_scale_s2;
            ud.post_scale_f32 = u_aux.post_scale_f32;
            let mut dd = *down.desc;
            dd.tensor_scale_s2 = d_aux.tensor_scale_s2;
            dd.post_scale_f32 = d_aux.post_scale_f32;
            let read_ext_bias = |aux: &crate::runtime::pointer_and_aux::ResolvedAux,
                                 rows: usize|
             -> Result<CpuBiasHost, String> {
                if !aux.bias_ptr.is_null() && aux.bias_dtype != 0 {
                    let b = read_ptr_to_host_with_vk(
                        aux.bias_ptr,
                        dtype_byte_len(aux.bias_dtype, rows),
                        aux.bias_loc,
                        hip_ref,
                        vk_ref,
                        ptr::null_mut(),
                    )?;
                    Ok(Some((Arc::from(b), aux.bias_dtype)))
                } else {
                    Ok(None)
                }
            };
            let gate_bias = read_ext_bias(&g_aux, num_experts * expected_gu_rows)?;
            let up_bias = if is_fused_gate_up
                && u_aux.bias_ptr == g_aux.bias_ptr
                && u_aux.bias_dtype == g_aux.bias_dtype
            {
                gate_bias.clone()
            } else {
                read_ext_bias(&u_aux, num_experts * expected_gu_rows)?
            };
            Some(CpuMoeExpertsHost::Stacked {
                gate_desc: gd,
                gate_planes: gp,
                gate_bias,
                up_desc: ud,
                up_planes: up_b,
                up_bias,
                down_desc: dd,
                down_planes: dp,
                down_bias: read_ext_bias(&d_aux, num_experts * hidden_dim)?,
            })
        } else {
            None
        };

        self.finish_moe_experts_plan_from_sets(
            self.hip.as_ref(),
            num_experts,
            inter_dim,
            hidden_dim,
            down.desc.native_dtype,
            bound_opt,
            cpu_host,
            keepalive_gpu,
        )
    }

    /// Pre-build a device-resident `Lsi4MoeExpertsPlan` from `experts.len()` individual `(gate, up, down)`
    /// expert tensor triplets (`0` per-token `hipMalloc`, `0` host synchronization).
    ///
    /// Used by: `c_abi_exports::lsi4_moe_experts_plan_create_per_expert`,
    /// `c_abi_exports::lsi4_exec_moe_experts`, `Lsi4ModelHandle::get_or_build_moe_experts_plan`, and MoE parity tests.
    /// Calls: `HipBackend::has_grouped_moe_kernels`, `Self::bind_per_expert_moe_projs_rdna4`,
    /// `Self::resolve_aux_bundle`, `Self::read_planes_cached`, and `Self::finish_moe_experts_plan_from_sets`.
    pub fn create_moe_experts_plan_per_expert(
        &self,
        experts: &[Lsi4MoeExpertTriplet<'_>],
    ) -> Result<Lsi4MoeExpertsPlan, String> {
        let num_experts = experts.len();
        if num_experts == 0 {
            return Err("empty expert list in create_moe_experts_plan_per_expert".to_string());
        }
        let inter_dim = experts[0].gate.desc.m_rows as usize;
        let hidden_dim = experts[0].gate.desc.k_cols as usize;
        if inter_dim == 0 || hidden_dim == 0 {
            return Err("zero inter_dim or hidden_dim in create_moe_experts_plan_per_expert".to_string());
        }

        let gates: Vec<Lsi4MoeProjInput<'_>> = experts.iter().map(|e| e.gate).collect();
        let ups: Vec<Lsi4MoeProjInput<'_>> = experts.iter().map(|e| e.up).collect();
        let downs: Vec<Lsi4MoeProjInput<'_>> = experts.iter().map(|e| e.down).collect();

        if self.active_backend == LSI4_BACKEND_VULKAN {
            if let Some(ref vk) = self.vulkan {
                if vk.has_moe_and_conv_shaders()
                    && experts[0].down.desc.native_dtype != LSI4_DTYPE_F64
                {
                    if let Some(vkp) = self.try_build_vulkan_moe_experts_plan_per_expert(
                        vk,
                        experts,
                        inter_dim,
                        hidden_dim,
                    )? {
                        let mut plan = self.finish_moe_experts_plan_from_sets(
                            self.hip.as_ref(),
                            num_experts,
                            inter_dim,
                            hidden_dim,
                            experts[0].down.desc.native_dtype,
                            None,
                            None,
                            Vec::new(),
                        )?;
                        plan.down_input_scale_inv = vkp.down_input_scale_inv;
                        plan.vk_plan = Some(vkp);
                        return Ok(plan);
                    }
                }
            }
        }

        let mut keepalive_gpu: Vec<Arc<dyn Any + Send + Sync>> = Vec::new();
        let mut bound_opt = None;
        if self.active_backend == LSI4_BACKEND_HIP {
            if let Some(ref hip) = self.hip {
                if hip.has_grouped_moe_kernels()
                    && experts[0].down.desc.native_dtype != LSI4_DTYPE_F64
                {
                    let mut host_upload_bytes: u64 = 0;
                    for inp in gates.iter().chain(ups.iter()).chain(downs.iter()) {
                        if matches!(
                            classify_ptr_safe(inp.planes_ptr, inp.mem_flags, Some(hip)),
                            PtrLocation::Host
                        ) {
                            host_upload_bytes =
                                host_upload_bytes.saturating_add(inp.planes_len as u64);
                        }
                    }
                    let can_upload_gpu = host_upload_bytes == 0
                        || (self.vram_budget_bytes > 0
                            && {
                                let g = self.resident_bytes.lock().unwrap();
                                g.saturating_add(host_upload_bytes) <= self.vram_budget_bytes
                            }
                            && hip
                                .mem_info()
                                .map(|(free, _)| {
                                    (free as u64)
                                        > host_upload_bytes.saturating_add(512 * 1024 * 1024)
                                })
                                .unwrap_or(true));
                    if can_upload_gpu {
                        let res_before = *self.resident_bytes.lock().unwrap();
                        if let (Some(gs), Some(us), Some(ds)) = (
                            self.bind_per_expert_moe_projs_rdna4(
                                hip,
                                &gates,
                                inter_dim,
                                hidden_dim,
                                &mut keepalive_gpu,
                            )?,
                            self.bind_per_expert_moe_projs_rdna4(
                                hip,
                                &ups,
                                inter_dim,
                                hidden_dim,
                                &mut keepalive_gpu,
                            )?,
                            self.bind_per_expert_moe_projs_rdna4(
                                hip,
                                &downs,
                                hidden_dim,
                                inter_dim,
                                &mut keepalive_gpu,
                            )?,
                        ) {
                            if !(gs.needs_h64
                                && us.needs_h64
                                && (gs.h64_tkind != us.h64_tkind
                                    || gs.sign_seed_u64 != us.sign_seed_u64))
                            {
                                bound_opt = Some((gs, us, ds));
                            }
                        }
                        if bound_opt.is_some() && host_upload_bytes > 0 {
                            let mut g = self.resident_bytes.lock().unwrap();
                            let already = (*g).saturating_sub(res_before);
                            *g = (*g).saturating_add(host_upload_bytes.saturating_sub(already));
                        }
                    }
                }
            }
        }
        if bound_opt.is_none() {
            keepalive_gpu.clear();
        }

        let cpu_host = if bound_opt.is_none() {
            let hip_ref = self.hip.as_ref();
            let vk_ref = self.vulkan.as_ref();
            let mut host_exps = Vec::with_capacity(num_experts);
            for e in experts {
                let g_aux = self.resolve_aux_bundle(
                    e.gate.desc,
                    e.gate.aux,
                    e.gate.mem_flags,
                    ptr::null_mut(),
                )?;
                let u_aux =
                    self.resolve_aux_bundle(e.up.desc, e.up.aux, e.up.mem_flags, ptr::null_mut())?;
                let d_aux = self.resolve_aux_bundle(
                    e.down.desc,
                    e.down.aux,
                    e.down.mem_flags,
                    ptr::null_mut(),
                )?;
                let g_loc =
                    classify_ptr_safe_with_vk(e.gate.planes_ptr, e.gate.mem_flags, hip_ref, vk_ref);
                let u_loc =
                    classify_ptr_safe_with_vk(e.up.planes_ptr, e.up.mem_flags, hip_ref, vk_ref);
                let d_loc =
                    classify_ptr_safe_with_vk(e.down.planes_ptr, e.down.mem_flags, hip_ref, vk_ref);
                let gp: Arc<[u8]> = Arc::from(
                    self.read_planes_cached(
                        e.gate.planes_ptr,
                        e.gate.planes_len,
                        g_loc,
                        e.gate.desc,
                        ptr::null_mut(),
                    )?
                    .to_vec(),
                );
                let up_b: Arc<[u8]> = Arc::from(
                    self.read_planes_cached(
                        e.up.planes_ptr,
                        e.up.planes_len,
                        u_loc,
                        e.up.desc,
                        ptr::null_mut(),
                    )?
                    .to_vec(),
                );
                let dp: Arc<[u8]> = Arc::from(
                    self.read_planes_cached(
                        e.down.planes_ptr,
                        e.down.planes_len,
                        d_loc,
                        e.down.desc,
                        ptr::null_mut(),
                    )?
                    .to_vec(),
                );
                let mut gd = *e.gate.desc;
                gd.num_experts = 1;
                gd.tensor_scale_s2 = g_aux.tensor_scale_s2;
                gd.post_scale_f32 = g_aux.post_scale_f32;
                let mut ud = *e.up.desc;
                ud.num_experts = 1;
                ud.tensor_scale_s2 = u_aux.tensor_scale_s2;
                ud.post_scale_f32 = u_aux.post_scale_f32;
                let mut dd = *e.down.desc;
                dd.num_experts = 1;
                dd.tensor_scale_s2 = d_aux.tensor_scale_s2;
                dd.post_scale_f32 = d_aux.post_scale_f32;
                let read_ext_bias = |aux: &crate::runtime::pointer_and_aux::ResolvedAux,
                                     rows: usize|
                 -> Result<CpuBiasHost, String> {
                    if !aux.bias_ptr.is_null() && aux.bias_dtype != 0 {
                        let b = read_ptr_to_host_with_vk(
                            aux.bias_ptr,
                            dtype_byte_len(aux.bias_dtype, rows),
                            aux.bias_loc,
                            hip_ref,
                            vk_ref,
                            ptr::null_mut(),
                        )?;
                        Ok(Some((Arc::from(b), aux.bias_dtype)))
                    } else {
                        Ok(None)
                    }
                };
                host_exps.push((
                    gd,
                    gp,
                    read_ext_bias(&g_aux, inter_dim)?,
                    ud,
                    up_b,
                    read_ext_bias(&u_aux, inter_dim)?,
                    dd,
                    dp,
                    read_ext_bias(&d_aux, hidden_dim)?,
                ));
            }
            Some(CpuMoeExpertsHost::PerExpert { experts: host_exps })
        } else {
            None
        };

        self.finish_moe_experts_plan_from_sets(
            self.hip.as_ref(),
            num_experts,
            inter_dim,
            hidden_dim,
            experts[0].down.desc.native_dtype,
            bound_opt,
            cpu_host,
            keepalive_gpu,
        )
    }

    /// Execute a single native floating-point expert projection (`Y_nat[n, m] = alpha * X[n, k] * W[m, k]^T + bias`)
    /// via normal `hipBLASLt` (`0` custom VALU GEMM loops).
    ///
    /// Used by: `Self::exec_moe_grouped_plan` and `Self::exec_moe_experts_plan`.
    /// Calls: `hip_ab_type_for_float_dtype`, `HipBackend::hipblaslt_matmul_with_state_ex`,
    /// `HipBackend::launch_any_float_gemm_f32`, and `HipBackend::launch_epilogue_f32_to_out`.
    #[allow(clippy::too_many_arguments)]
    fn exec_native_expert_hipblaslt_to_f32(
        &self,
        hip: &HipBackend,
        mws: &mut HipMoeStreamWorkspace,
        nb: &NativeMoeProjBind,
        x_dev: *const c_void,
        act_d: u8,
        m: usize,
        n: usize,
        k: usize,
        out_f32_dev: *mut c_void,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if nb.native_dtype == act_d {
            if let Some(ab_type) = hip_ab_type_for_float_dtype(nb.native_dtype) {
                let bias_type = hip_ab_type_for_float_dtype(nb.bias_dtype).unwrap_or(HIP_R_32F);
                let bias_ptr = if !nb.bias_dev.is_null() && nb.bias_dtype != 0 {
                    nb.bias_dev
                } else {
                    ptr::null()
                };
                let ok = {
                    let mut st = hip.blaslt_lock();
                    hip.hipblaslt_matmul_with_state_ex(
                        &mut st,
                        nb.w_dev,
                        x_dev,
                        out_f32_dev,
                        bias_ptr,
                        m,
                        n,
                        k,
                        m,
                        HIPBLAS_COMPUTE_32F,
                        HIP_R_32F,
                        ab_type,
                        HIP_R_32F,
                        bias_type,
                        nb.alpha,
                        self.vram_budget_bytes,
                        stream,
                    )?
                };
                if ok {
                    return Ok(());
                }
            }
        }
        let _ = mws;
        hip.launch_any_float_gemm_f32(
            nb.w_dev,
            ptr::null(),
            ptr::null(),
            x_dev,
            out_f32_dev,
            nb.alpha,
            m as u32,
            n as u32,
            k as u32,
            nb.native_dtype as u32,
            act_d as u32,
            0,
            0,
            16,
            0,
            0,
            0,
            stream,
        )?;
        if !nb.bias_dev.is_null() && nb.bias_dtype != 0 {
            hip.launch_epilogue_f32_to_out(
                out_f32_dev as *const c_void,
                nb.bias_dev,
                out_f32_dev,
                1.0,
                m as u32,
                n as u32,
                nb.bias_dtype as u32,
                LSI4_DTYPE_F32 as u32,
                0,
                stream,
            )?;
        }
        Ok(())
    }

    /// Merge slab-backed natural Compressed Sparse Row (`NAT_CSR`) dyadic outlier products into
    /// unrounded grouped MoE `StickySplitKPartI64` or `StickySplitKPartU128` route slots via
    /// `lsi4_{rdna4,cdna}_dequant_tier_to_f32` (`op_mode == 7`, `0` float ops, `0` host syncs).
    ///
    /// Mathematical exactness: Unpacks each finite `FP32` outlier weight and input activation (or
    /// saved `FP32` `SwiGLU` intermediate) into exact `24`-bit integer significands (`ws.acc * xs.acc`
    /// `< 2^48 << 2^61`) and merges directly into the route's sticky accumulator prior to per-row
    /// companion scale, tensor post-scale, and bias rounding.
    ///
    /// Used by: `Self::exec_moe_grouped_plan` and `Self::exec_moe_experts_plan`.
    /// Calls: `HipBackend::launch_rdna4_dequant_tier_to_f32`.
    #[allow(clippy::too_many_arguments)]
    fn launch_moe_nat_csr_merge_hip(
        hip: &HipBackend,
        ep_dev: *const c_void,
        eids_dev: *const c_void,
        ew_dev: *const c_void,
        act_raw_dev: *const c_void,
        sticky_out_dev: *mut c_void,
        num_experts: u32,
        top_k: u32,
        total_routes: u32,
        out_rows: u32,
        k_cols: u32,
        act_dt: u8,
        proj_idx: u32,
        part_u128: bool,
        act_elem_stride: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let dtypes_packed = u32::from(act_dt)
            | ((proj_idx & 3) << 8)
            | (u32::from(part_u128) << 10)
            | ((act_elem_stride & 0xF) << 11)
            | (7u32 << 24);
        let active_tier = (num_experts & 0x00FF_FFFF) | ((top_k & 0xFF) << 24);
        hip.launch_rdna4_dequant_tier_to_f32(
            ep_dev,
            eids_dev,
            ew_dev,
            act_raw_dev,
            sticky_out_dev,
            1.0,
            k_cols,
            total_routes,
            out_rows,
            dtypes_packed,
            active_tier,
            hip_stream,
        )
    }

    /// Execute a pre-built `Lsi4MoeGroupedPlan` (`3`-launch RDNA 4 / CDNA `bucket+slice -> grouped_down -> combine`
    /// with `0` host syncs and `0` per-token `hipMalloc` on GPU, or Zen 4 `AVX-512 VNNI` on CPU).
    ///
    /// Used by: `c_abi_exports::{lsi4_moe_grouped_plan_exec, lsi4_moe_grouped_exec}` and `Self::exec_moe_grouped_desc`.
    /// Calls: `HipBackend::rdna4_moe_max_tiles_bound`, `HipBackend::with_moe_workspace`,
    /// `HipBackend::launch_rdna4_moe_bucket_and_slice_act`, `HipBackend::launch_rdna4_moe_grouped_down_mc`,
    /// `Self::launch_moe_nat_csr_merge_hip`, `Self::exec_native_expert_hipblaslt_to_f32`,
    /// `HipBackend::launch_rdna4_moe_combine_rne`, and `Self::exec_moe_grouped_cpu_or_f64`.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_moe_grouped_plan(
        &self,
        plan: &Lsi4MoeGroupedPlan,
        x_ptr: *const c_void,
        expert_ids_ptr: *const c_void,
        expert_weights_ptr: *const c_void,
        y_ptr: *mut c_void,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        top_k: u32,
        mem_flags: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let m = plan.m_rows as usize;
        let k = plan.k_cols as usize;
        let num_experts = plan.num_experts as usize;
        let n = n_tokens as usize;
        let tk = top_k as usize;
        if m == 0 || k == 0 || tk == 0 {
            return Err("invalid MoE shape parameters".to_string());
        }
        if n == 0 {
            return Ok(());
        }
        if x_ptr.is_null() || expert_ids_ptr.is_null() || y_ptr.is_null() {
            return Err("null pointer in exec_moe_grouped_plan".to_string());
        }

        let act_d = if act_dtype == 0 {
            plan.native_dtype
        } else {
            act_dtype
        };
        let out_d = if out_dtype == 0 { act_d } else { out_dtype };
        let act_gpu_ok = matches!(
            act_d,
            LSI4_DTYPE_BF16
                | LSI4_DTYPE_F16
                | LSI4_DTYPE_F32
                | LSI4_DTYPE_F8_E4M3
                | LSI4_DTYPE_F8_E5M2
                | LSI4_DTYPE_I8
                | LSI4_DTYPE_NVFP4
        );
        let out_gpu_ok = matches!(out_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32);

        if let (Some(ref vk), Some(ref vkp)) = (&self.vulkan, &plan.vk_plan) {
            if self.active_backend == LSI4_BACKEND_VULKAN && act_gpu_ok && out_gpu_ok {
                return self.exec_vulkan_moe_grouped_plan(
                    vk,
                    vkp,
                    x_ptr,
                    expert_ids_ptr,
                    expert_weights_ptr,
                    y_ptr,
                    act_d,
                    out_d,
                    n_tokens,
                    top_k,
                    mem_flags,
                    hip_stream,
                );
            }
        }

        if let (Some(ref hip), Some(ref d_exp_tab)) = (&self.hip, &plan.d_expert_table) {
            if self.active_backend == LSI4_BACKEND_HIP && act_gpu_ok && out_gpu_ok {
                plan.gpu_launched.store(true, Ordering::Relaxed);
                let x_loc = classify_ptr_safe(x_ptr, mem_flags, Some(hip));
                let eids_loc = classify_ptr_safe(expert_ids_ptr, mem_flags, Some(hip));
                let ew_loc = if expert_weights_ptr.is_null() {
                    PtrLocation::Null
                } else {
                    classify_ptr_safe(expert_weights_ptr, mem_flags, Some(hip))
                };
                let y_loc = classify_ptr_safe(y_ptr, mem_flags, Some(hip));

                let x_bytes_len = dtype_byte_len(act_d, n * k);
                let eids_bytes_len = n * tk * 4;
                let y_bytes_len = dtype_byte_len(out_d, n * m);
                let total_routes = n * tk;
                let max_tiles_z = HipBackend::rdna4_moe_max_tiles_bound(num_experts, n, tk);
                let num_b64 = k.div_ceil(64);
                let act_tile_stride_words = if hip.is_rdna4() {
                    RDNA4_ACT_TILE_STRIDE_WORDS
                } else {
                    CDNA_ACT_TILE_STRIDE_WORDS
                };
                let act_words = n * num_b64 * act_tile_stride_words;
                let use_u128 = plan.uses_u128 || act_d == LSI4_DTYPE_F32 || out_d == LSI4_DTYPE_F32;
                let sticky_slot_bytes = if use_u128 { 32usize } else { 16usize };

                hip.with_moe_workspace(hip_stream, |mws| -> Result<(), String> {
                    let x_dev: *const c_void = match x_loc {
                        PtrLocation::HipDevice(dp) => dp as *const c_void,
                        PtrLocation::Host => {
                            let dst = HipMoeStreamWorkspace::ensure_buf(
                                &mut mws.d_x_staging,
                                &hip.api,
                                x_bytes_len,
                            )? as *mut c_void;
                            let s = unsafe {
                                std::slice::from_raw_parts(x_ptr as *const u8, x_bytes_len)
                            };
                            hip.upload_bytes_async(dst, s, hip_stream)?;
                            dst as *const c_void
                        }
                        PtrLocation::Null => unreachable!(),
                    };
                    let eids_dev: *const c_void = match eids_loc {
                        PtrLocation::HipDevice(dp) => dp as *const c_void,
                        PtrLocation::Host => {
                            let dst = HipMoeStreamWorkspace::ensure_buf(
                                &mut mws.d_eids_staging,
                                &hip.api,
                                eids_bytes_len,
                            )? as *mut c_void;
                            let s = unsafe {
                                std::slice::from_raw_parts(
                                    expert_ids_ptr as *const u8,
                                    eids_bytes_len,
                                )
                            };
                            hip.upload_bytes_async(dst, s, hip_stream)?;
                            dst as *const c_void
                        }
                        PtrLocation::Null => unreachable!(),
                    };
                    let ew_dev: *const c_void = match ew_loc {
                        PtrLocation::HipDevice(dp) => dp as *const c_void,
                        PtrLocation::Host => {
                            let dst = HipMoeStreamWorkspace::ensure_buf(
                                &mut mws.d_ew_staging,
                                &hip.api,
                                eids_bytes_len,
                            )? as *mut c_void;
                            let s = unsafe {
                                std::slice::from_raw_parts(
                                    expert_weights_ptr as *const u8,
                                    eids_bytes_len,
                                )
                            };
                            hip.upload_bytes_async(dst, s, hip_stream)?;
                            dst as *const c_void
                        }
                        PtrLocation::Null => ptr::null(),
                    };
                    let (y_dev, need_y_d2h): (*mut c_void, bool) = match y_loc {
                        PtrLocation::HipDevice(dp) => (dp, false),
                        PtrLocation::Host => {
                            let dst = HipMoeStreamWorkspace::ensure_buf(
                                &mut mws.d_y_staging,
                                &hip.api,
                                y_bytes_len,
                            )? as *mut c_void;
                            (dst, true)
                        }
                        PtrLocation::Null => unreachable!(),
                    };

                    let ep_dev = d_exp_tab.as_raw_ptr() as *const c_void;
                    let stage_rne_bit = if hip.is_rdna4()
                        && (mem_flags & LSI4_MEM_FLAG_MOE_TORCH_STAGE_RNE) != 0
                    {
                        LSI4_MOE_DTYPE_FLAG_TORCH_STAGE_RNE
                    } else {
                        0u32
                    };
                    let down_stage_bits = if stage_rne_bit != 0 {
                        LSI4_MOE_DOWN_TORCH_STAGE_RNE
                            | if n_tokens == 1 {
                                LSI4_MOE_DOWN_TORCH_N1
                            } else {
                                0u32
                            }
                    } else {
                        0u32
                    };

                    // Matrix-Core Launch 1 + Launch 3 when `has_mc_experts`:
                    let d_route_sticky_ptr: *const c_void = if plan.has_mc_experts {
                        let d_cnt_exp = if num_experts > 512 {
                            HipMoeStreamWorkspace::ensure_buf(
                                &mut mws.d_expert_counts,
                                &hip.api,
                                num_experts * 2,
                            )? as *mut c_void
                        } else {
                            ptr::null_mut()
                        };
                        let d_sr = HipMoeStreamWorkspace::ensure_buf(
                            &mut mws.d_sorted_routes,
                            &hip.api,
                            total_routes * 2,
                        )? as *mut c_void;
                        let d_wl = HipMoeStreamWorkspace::ensure_buf(
                            &mut mws.d_worklist,
                            &hip.api,
                            (max_tiles_z as usize) * std::mem::size_of::<Lsi4MoeTileWorkItem>(),
                        )? as *mut c_void;
                        let d_counters = HipMoeStreamWorkspace::ensure_buf(
                            &mut mws.d_counters,
                            &hip.api,
                            4,
                        )? as *mut c_void;
                        let d_act_nat = if plan.needs_nat {
                            HipMoeStreamWorkspace::ensure_buf(
                                &mut mws.d_act_nat_tiles,
                                &hip.api,
                                act_words,
                            )? as *mut c_void
                        } else {
                            ptr::null_mut()
                        };
                        let d_act_h64 = if plan.needs_h64 {
                            HipMoeStreamWorkspace::ensure_buf(
                                &mut mws.d_act_h64_tiles,
                                &hip.api,
                                act_words,
                            )? as *mut c_void
                        } else {
                            ptr::null_mut()
                        };
                        let d_rsticky = HipMoeStreamWorkspace::ensure_buf(
                            &mut mws.d_route_sticky,
                            &hip.api,
                            total_routes * m * sticky_slot_bytes,
                        )? as *mut c_void;

                        let any_fast_dyadic = plan.fam_indices.iter().any(|&fi| {
                            matches!(fi, MOE_FAM_IDX_BF16_FAST | MOE_FAM_IDX_FP16_FAST)
                        });
                        let promote_bfp24 = if plan.is_strict
                            || out_d == LSI4_DTYPE_F32
                            || (any_fast_dyadic
                                && !matches!(act_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32))
                        {
                            ACT_QUANT_BFP24_PROMOTE_BITS
                        } else {
                            0u32
                        };
                        let tk_enc = encode_act_quant_transform_kind(
                            (plan.k16_bit & ACT_QUANT_K16_ANCHOR_BIT) | promote_bfp24,
                            plan.h64_tkind,
                            if plan.needs_nat {
                                plan.nat_views.max(ACT_VIEW_IU8)
                            } else {
                                ACT_VIEW_NONE
                            },
                            if plan.needs_h64 {
                                plan.h64_views.max(ACT_VIEW_IU8)
                            } else {
                                ACT_VIEW_NONE
                            },
                        );
                        let mut bkt_flags = MOE_BUCKET_SLICE_INPUT_ACTS;
                        if plan.has_native_experts {
                            bkt_flags |= MOE_BUCKET_SKIP_NATIVE_HIPBLASLT;
                        }

                        hip.launch_rdna4_moe_bucket_and_slice_act(
                            ep_dev,
                            eids_dev,
                            ew_dev,
                            x_dev,
                            plan.sign_mask_dev,
                            plan.sign_seed_u64,
                            d_cnt_exp,
                            d_sr,
                            d_wl,
                            d_counters,
                            d_act_nat,
                            d_act_h64,
                            plan.input_scale_inv,
                            plan.num_experts,
                            n_tokens,
                            top_k,
                            k as u32,
                            act_d as u32,
                            tk_enc,
                            bkt_flags,
                            hip_stream,
                        )?;

                        let fast_inline_csr = plan.has_nat_csr
                            && plan.fam_indices.len() == 1
                            && matches!(
                                plan.fam_indices[0],
                                MOE_FAM_IDX_BF16_FAST | MOE_FAM_IDX_FP16_FAST
                            );
                        let u128_flag = if use_u128 { MC_CALL_SPLITK_U128 } else { 0u32 };
                        let grouped_fams: &[usize] = if hip.is_rdna4()
                            && n_tokens == 1
                            && !hip.is_forcing_moe_int_wmma_for_test()
                            && !use_u128
                            && is_int_n1_vdot_fams(&plan.fam_indices)
                        {
                            &[MOE_FAM_IDX_INT_N1_ALL]
                        } else {
                            &plan.fam_indices
                        };
                        for (p_idx, &fam_idx) in grouped_fams.iter().enumerate() {
                            let acc_flag = if p_idx > 0 {
                                MOE_DOWN_ACCUMULATE_PARTIAL
                            } else {
                                0u32
                            };
                            let inline_csr_flag = if fast_inline_csr {
                                MOE_FAST_INLINE_NAT_CSR
                            } else {
                                0u32
                            };
                            let d_flags = MOE_DOWN_ACT_INDEXED_BY_TOKEN
                                | acc_flag
                                | u128_flag
                                | inline_csr_flag
                                | down_stage_bits;
                            hip.launch_rdna4_moe_grouped_down_mc(
                                fam_idx,
                                n_tokens,
                                plan.all_aligned16,
                                max_tiles_z,
                                ep_dev,
                                d_wl as *const c_void,
                                d_counters as *const c_void,
                                d_sr as *const c_void,
                                d_act_nat as *const c_void,
                                d_act_h64 as *const c_void,
                                d_rsticky,
                                m as u32,
                                k as u32,
                                d_flags,
                                hip_stream,
                            )?;
                        }
                        if plan.has_nat_csr && !fast_inline_csr {
                            Self::launch_moe_nat_csr_merge_hip(
                                hip,
                                ep_dev,
                                eids_dev,
                                ew_dev,
                                x_dev,
                                d_rsticky,
                                plan.num_experts,
                                top_k,
                                total_routes as u32,
                                m as u32,
                                k as u32,
                                act_d,
                                2,
                                use_u128,
                                0,
                                hip_stream,
                            )?;
                        }
                        d_rsticky as *const c_void
                    } else {
                        ptr::null()
                    };

                    // Normal `hipBLASLt` evaluation for any native floating-point experts (`0` host syncs):
                    let d_nat_f32_ptr: *const c_void = if plan.has_native_experts {
                        let n_nat = plan.native_binds.len();
                        let base = HipMoeStreamWorkspace::ensure_buf(
                            &mut mws.d_native_f32,
                            &hip.api,
                            n_nat * n * m,
                        )?;
                        let active_mask: Option<Vec<bool>> = if matches!(eids_loc, PtrLocation::Host)
                        {
                            let mut am = vec![false; num_experts];
                            let s = unsafe {
                                std::slice::from_raw_parts(expert_ids_ptr as *const u8, eids_bytes_len)
                            };
                            for r in 0..total_routes {
                                let eid = read_u32_le(s, r) as i32;
                                if eid >= 0 && (eid as usize) < num_experts {
                                    am[eid as usize] = true;
                                }
                            }
                            Some(am)
                        } else {
                            None
                        };
                        for nb in &plan.native_binds {
                            if let Some(ref am) = active_mask {
                                if !am[nb.eid as usize] {
                                    continue;
                                }
                            }
                            let dst = unsafe { base.add((nb.nat_slot as usize) * n * m) }
                                as *mut c_void;
                            self.exec_native_expert_hipblaslt_to_f32(
                                hip, mws, nb, x_dev, act_d, m, n, k, dst, hip_stream,
                            )?;
                        }
                        base as *const c_void
                    } else {
                        ptr::null()
                    };

                    // Launch 4: Deterministic smallest-expert-index `(expert_id, slot)` combine + `0x0000` RNE.
                    hip.launch_rdna4_moe_combine_rne(
                        use_u128,
                        ep_dev,
                        eids_dev,
                        ew_dev,
                        d_route_sticky_ptr,
                        d_nat_f32_ptr,
                        y_dev,
                        plan.num_experts,
                        n_tokens,
                        top_k,
                        m as u32,
                        (out_d as u32) | stage_rne_bit,
                        hip_stream,
                    )?;

                    if need_y_d2h {
                        let y_slice =
                            unsafe { std::slice::from_raw_parts_mut(y_ptr as *mut u8, y_bytes_len) };
                        hip.download_bytes_async(y_slice, y_dev as *const c_void, hip_stream)?;
                        hip.stream_synchronize(hip_stream)?;
                    } else if matches!(
                        (x_loc, eids_loc, ew_loc),
                        (PtrLocation::Host, _, _)
                            | (_, PtrLocation::Host, _)
                            | (_, _, PtrLocation::Host)
                    ) {
                        hip.stream_synchronize(hip_stream)?;
                    }
                    Ok(())
                })?;
                return Ok(());
            }
        }

        // Host / CPU Zen 4 AVX-512 VNNI or F64 fallback.
        self.exec_moe_grouped_cpu_or_f64(
            &plan.desc,
            plan.planes_ptr,
            plan.planes_len,
            plan.aux_copy.as_ref(),
            plan.plan_mem_flags,
            x_ptr,
            expert_ids_ptr,
            expert_weights_ptr,
            y_ptr,
            act_d,
            out_d,
            n,
            tk,
            mem_flags,
            hip_stream,
        )
    }

    /// Execute a pre-built 4-launch `Lsi4MoeExpertsPlan` (`gate + up + SwiGLU + down + combine`):
    /// - Launch 1: `lsi4_{rdna4,cdna}_moe_bucket_and_slice_act` (`0` host syncs, `1` shared integer activation slice)
    /// - Launch 2: `lsi4_{rdna4,cdna}_moe_gate_up_swiglu_*_mc` (`gridDim.z = max_tiles_z`, fused `SwiGLU` + intermediate slice)
    /// - Launch 3: `lsi4_{rdna4,cdna}_moe_grouped_down_*_mc` (`gridDim.z = max_tiles_z`)
    /// - Launch 4: `lsi4_{rdna4,cdna}_moe_combine_{rne,fp32_rne}` (`0x0000` zero-filled deterministic combine)
    ///
    /// Used by: `c_abi_exports::{lsi4_moe_experts_plan_exec, lsi4_exec_moe_experts}`,
    /// `Lsi4ModelHandle::exec_moe_layer`, `Self::exec_moe_experts_swiglu_desc`, and MoE parity tests.
    /// Calls: `HipBackend::rdna4_moe_max_tiles_bound`, `HipBackend::with_moe_workspace`,
    /// `HipBackend::launch_rdna4_moe_bucket_and_slice_act`, `HipBackend::launch_rdna4_moe_gate_up_swiglu_mc`,
    /// `HipBackend::launch_rdna4_moe_swiglu_slice_from_sticky`, `HipBackend::launch_rdna4_moe_grouped_down_mc`,
    /// `Self::launch_moe_nat_csr_merge_hip`, `Self::exec_native_expert_hipblaslt_to_f32`,
    /// `HipBackend::launch_rdna4_moe_combine_rne`, and `cpu_vnni_moe_experts_swiglu_exec`.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_moe_experts_plan(
        &self,
        plan: &Lsi4MoeExpertsPlan,
        x_ptr: *const c_void,
        expert_ids_ptr: *const c_void,
        expert_weights_ptr: *const c_void,
        y_ptr: *mut c_void,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        top_k: u32,
        mem_flags: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let inter_dim = plan.inter_dim as usize;
        let hidden_dim = plan.hidden_dim as usize;
        let num_experts = plan.num_experts as usize;
        let n = n_tokens as usize;
        let tk = top_k as usize;
        if inter_dim == 0 || hidden_dim == 0 || tk == 0 {
            return Err("invalid MoE SwiGLU shape parameters".to_string());
        }
        if n == 0 {
            return Ok(());
        }
        if x_ptr.is_null() || expert_ids_ptr.is_null() || y_ptr.is_null() {
            return Err("null pointer in exec_moe_experts_plan".to_string());
        }

        let act_d = if act_dtype == 0 {
            plan.native_dtype
        } else {
            act_dtype
        };
        let out_d = if out_dtype == 0 { act_d } else { out_dtype };
        let inter_d = match act_d {
            LSI4_DTYPE_F16 => LSI4_DTYPE_F16,
            LSI4_DTYPE_F32 => LSI4_DTYPE_F32,
            _ => LSI4_DTYPE_BF16,
        };
        let act_gpu_ok = matches!(
            act_d,
            LSI4_DTYPE_BF16
                | LSI4_DTYPE_F16
                | LSI4_DTYPE_F32
                | LSI4_DTYPE_F8_E4M3
                | LSI4_DTYPE_F8_E5M2
                | LSI4_DTYPE_I8
                | LSI4_DTYPE_NVFP4
        );
        let out_gpu_ok = matches!(out_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32);

        if let (Some(ref vk), Some(ref vkp)) = (&self.vulkan, &plan.vk_plan) {
            if self.active_backend == LSI4_BACKEND_VULKAN && act_gpu_ok && out_gpu_ok {
                return self.exec_vulkan_moe_experts_plan(
                    vk,
                    vkp,
                    x_ptr,
                    expert_ids_ptr,
                    expert_weights_ptr,
                    y_ptr,
                    act_d,
                    inter_d,
                    out_d,
                    n_tokens,
                    top_k,
                    mem_flags,
                    hip_stream,
                );
            }
        }

        if let (Some(ref hip), Some(ref d_exp_tab)) = (&self.hip, &plan.d_expert_table) {
            if self.active_backend == LSI4_BACKEND_HIP && act_gpu_ok && out_gpu_ok {
                plan.gpu_launched.store(true, Ordering::Relaxed);
                let x_loc = classify_ptr_safe(x_ptr, mem_flags, Some(hip));
                let eids_loc = classify_ptr_safe(expert_ids_ptr, mem_flags, Some(hip));
                let ew_loc = if expert_weights_ptr.is_null() {
                    PtrLocation::Null
                } else {
                    classify_ptr_safe(expert_weights_ptr, mem_flags, Some(hip))
                };
                let y_loc = classify_ptr_safe(y_ptr, mem_flags, Some(hip));

                let x_bytes_len = dtype_byte_len(act_d, n * hidden_dim);
                let eids_bytes_len = n * tk * 4;
                let y_bytes_len = dtype_byte_len(out_d, n * hidden_dim);
                let total_routes = n * tk;
                let max_tiles_z = HipBackend::rdna4_moe_max_tiles_bound(num_experts, n, tk);
                let num_b64_in = hidden_dim.div_ceil(64);
                let num_b64_inter = inter_dim.div_ceil(64);
                let act_tile_stride_words = if hip.is_rdna4() {
                    RDNA4_ACT_TILE_STRIDE_WORDS
                } else {
                    CDNA_ACT_TILE_STRIDE_WORDS
                };
                let act_in_words = n * num_b64_in * act_tile_stride_words;
                let act_inter_words = total_routes * num_b64_inter * act_tile_stride_words;
                let gu_u128 = plan.gu_uses_u128 || act_d == LSI4_DTYPE_F32;
                let down_u128 =
                    plan.down_uses_u128 || inter_d == LSI4_DTYPE_F32 || out_d == LSI4_DTYPE_F32;
                let gu_slot_bytes = if gu_u128 { 32usize } else { 16usize };
                let down_slot_bytes = if down_u128 { 32usize } else { 16usize };

                hip.with_moe_workspace(hip_stream, |mws| -> Result<(), String> {
                    let x_dev: *const c_void = match x_loc {
                        PtrLocation::HipDevice(dp) => dp as *const c_void,
                        PtrLocation::Host => {
                            let dst = HipMoeStreamWorkspace::ensure_buf(
                                &mut mws.d_x_staging,
                                &hip.api,
                                x_bytes_len,
                            )? as *mut c_void;
                            let s = unsafe {
                                std::slice::from_raw_parts(x_ptr as *const u8, x_bytes_len)
                            };
                            hip.upload_bytes_async(dst, s, hip_stream)?;
                            dst as *const c_void
                        }
                        PtrLocation::Null => unreachable!(),
                    };
                    let eids_dev: *const c_void = match eids_loc {
                        PtrLocation::HipDevice(dp) => dp as *const c_void,
                        PtrLocation::Host => {
                            let dst = HipMoeStreamWorkspace::ensure_buf(
                                &mut mws.d_eids_staging,
                                &hip.api,
                                eids_bytes_len,
                            )? as *mut c_void;
                            let s = unsafe {
                                std::slice::from_raw_parts(
                                    expert_ids_ptr as *const u8,
                                    eids_bytes_len,
                                )
                            };
                            hip.upload_bytes_async(dst, s, hip_stream)?;
                            dst as *const c_void
                        }
                        PtrLocation::Null => unreachable!(),
                    };
                    let ew_dev: *const c_void = match ew_loc {
                        PtrLocation::HipDevice(dp) => dp as *const c_void,
                        PtrLocation::Host => {
                            let dst = HipMoeStreamWorkspace::ensure_buf(
                                &mut mws.d_ew_staging,
                                &hip.api,
                                eids_bytes_len,
                            )? as *mut c_void;
                            let s = unsafe {
                                std::slice::from_raw_parts(
                                    expert_weights_ptr as *const u8,
                                    eids_bytes_len,
                                )
                            };
                            hip.upload_bytes_async(dst, s, hip_stream)?;
                            dst as *const c_void
                        }
                        PtrLocation::Null => ptr::null(),
                    };
                    let (y_dev, need_y_d2h): (*mut c_void, bool) = match y_loc {
                        PtrLocation::HipDevice(dp) => (dp, false),
                        PtrLocation::Host => {
                            let dst = HipMoeStreamWorkspace::ensure_buf(
                                &mut mws.d_y_staging,
                                &hip.api,
                                y_bytes_len,
                            )? as *mut c_void;
                            (dst, true)
                        }
                        PtrLocation::Null => unreachable!(),
                    };

                    let ep_dev = d_exp_tab.as_raw_ptr() as *const c_void;
                    let stage_rne_bit = if hip.is_rdna4()
                        && (mem_flags & LSI4_MEM_FLAG_MOE_TORCH_STAGE_RNE) != 0
                    {
                        LSI4_MOE_DTYPE_FLAG_TORCH_STAGE_RNE
                    } else {
                        0u32
                    };
                    let down_stage_bits = if stage_rne_bit != 0 {
                        LSI4_MOE_DOWN_TORCH_STAGE_RNE
                            | if n_tokens == 1 {
                                LSI4_MOE_DOWN_TORCH_N1
                            } else {
                                0u32
                            }
                    } else {
                        0u32
                    };

                    // Launches 1, 2, 3 across Matrix-Core experts:
                    let d_route_sticky_ptr: *const c_void = if plan.has_mc_experts {
                        let d_cnt_exp = if num_experts > 512 {
                            HipMoeStreamWorkspace::ensure_buf(
                                &mut mws.d_expert_counts,
                                &hip.api,
                                num_experts * 2,
                            )? as *mut c_void
                        } else {
                            ptr::null_mut()
                        };
                        let d_sr = HipMoeStreamWorkspace::ensure_buf(
                            &mut mws.d_sorted_routes,
                            &hip.api,
                            total_routes * 2,
                        )? as *mut c_void;
                        let d_wl = HipMoeStreamWorkspace::ensure_buf(
                            &mut mws.d_worklist,
                            &hip.api,
                            (max_tiles_z as usize) * std::mem::size_of::<Lsi4MoeTileWorkItem>(),
                        )? as *mut c_void;
                        let d_counters = HipMoeStreamWorkspace::ensure_buf(
                            &mut mws.d_counters,
                            &hip.api,
                            4,
                        )? as *mut c_void;
                        let d_act_nat = if plan.in_needs_nat {
                            HipMoeStreamWorkspace::ensure_buf(
                                &mut mws.d_act_nat_tiles,
                                &hip.api,
                                act_in_words,
                            )? as *mut c_void
                        } else {
                            ptr::null_mut()
                        };
                        let d_act_h64 = if plan.in_needs_h64 {
                            HipMoeStreamWorkspace::ensure_buf(
                                &mut mws.d_act_h64_tiles,
                                &hip.api,
                                act_in_words,
                            )? as *mut c_void
                        } else {
                            ptr::null_mut()
                        };
                        let d_inter_nat = HipMoeStreamWorkspace::ensure_buf(
                            &mut mws.d_inter_nat_tiles,
                            &hip.api,
                            act_inter_words,
                        )? as *mut c_void;
                        let d_inter_h64 = if plan.down_needs_h64 {
                            HipMoeStreamWorkspace::ensure_buf(
                                &mut mws.d_inter_h64_tiles,
                                &hip.api,
                                act_inter_words,
                            )? as *mut c_void
                        } else {
                            ptr::null_mut()
                        };
                        let d_rsticky = HipMoeStreamWorkspace::ensure_buf(
                            &mut mws.d_route_sticky,
                            &hip.api,
                            total_routes * hidden_dim * down_slot_bytes,
                        )? as *mut c_void;

                        let any_in_fast_dyadic = plan
                            .gate_fams
                            .iter()
                            .chain(plan.up_fams.iter())
                            .any(|&fi| matches!(fi, MOE_FAM_IDX_BF16_FAST | MOE_FAM_IDX_FP16_FAST));
                        let in_bfp24 = if plan.in_is_strict
                            || (any_in_fast_dyadic
                                && !matches!(act_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32))
                        {
                            ACT_QUANT_BFP24_PROMOTE_BITS
                        } else {
                            0u32
                        };
                        let in_tk_enc = encode_act_quant_transform_kind(
                            (plan.in_k16_bit & ACT_QUANT_K16_ANCHOR_BIT) | in_bfp24,
                            plan.in_h64_tkind,
                            if plan.in_needs_nat {
                                plan.in_nat_views.max(ACT_VIEW_IU8)
                            } else {
                                ACT_VIEW_NONE
                            },
                            if plan.in_needs_h64 {
                                plan.in_h64_views.max(ACT_VIEW_IU8)
                            } else {
                                ACT_VIEW_NONE
                            },
                        );
                        let mut bkt_flags = MOE_BUCKET_SLICE_INPUT_ACTS;
                        if plan.has_native_experts {
                            bkt_flags |= MOE_BUCKET_SKIP_NATIVE_HIPBLASLT;
                        }

                        // Launch 1: Deterministic GPU bucketing + shared Policy-(A) input slicing.
                        hip.launch_rdna4_moe_bucket_and_slice_act(
                            ep_dev,
                            eids_dev,
                            ew_dev,
                            x_dev,
                            plan.in_sign_mask_dev,
                            plan.in_sign_seed_u64,
                            d_cnt_exp,
                            d_sr,
                            d_wl,
                            d_counters,
                            d_act_nat,
                            d_act_h64,
                            plan.in_scale_inv,
                            plan.num_experts,
                            n_tokens,
                            top_k,
                            hidden_dim as u32,
                            act_d as u32,
                            in_tk_enc,
                            bkt_flags,
                            hip_stream,
                        )?;

                        let down_strict_bfp24 = plan.down_is_strict
                            || out_d == LSI4_DTYPE_F32
                            || (plan.down_k16_bit & ACT_QUANT_BFP24_PROMOTE_BITS) != 0;
                        let mut d_down_nat_csr_act: *const c_void = ptr::null();

                        let gate_fast_inline_csr = plan.gate_has_nat_csr
                            && plan.gate_fams.len() == 1
                            && matches!(
                                plan.gate_fams[0],
                                MOE_FAM_IDX_BF16_FAST | MOE_FAM_IDX_FP16_FAST
                            );
                        let up_fast_inline_csr = plan.up_has_nat_csr
                            && plan.up_fams.len() == 1
                            && matches!(
                                plan.up_fams[0],
                                MOE_FAM_IDX_BF16_FAST | MOE_FAM_IDX_FP16_FAST
                            );
                        let down_fast_inline_csr = plan.down_has_nat_csr
                            && plan.down_fams.len() == 1
                            && matches!(
                                plan.down_fams[0],
                                MOE_FAM_IDX_BF16_FAST | MOE_FAM_IDX_FP16_FAST
                            );

                        let stage_n1_bit = if stage_rne_bit != 0 && n_tokens == 1 {
                            LSI4_MOE_DTYPE_FLAG_TORCH_N1
                        } else {
                            0u32
                        };

                        let allow_int_n1_vdot = hip.is_rdna4()
                            && n_tokens == 1
                            && !hip.is_forcing_moe_int_wmma_for_test();
                        let can_fuse_int_n1_gu = allow_int_n1_vdot
                            && !gu_u128
                            && is_int_n1_vdot_fams(&plan.gate_fams)
                            && is_int_n1_vdot_fams(&plan.up_fams)
                            && !plan.gate_has_nat_csr
                            && !plan.up_has_nat_csr
                            && !plan.down_has_nat_csr
                            && plan.gate_aligned16
                            && plan.up_aligned16
                            && (inter_dim % 16 == 0)
                            && !plan.down_needs_h64;

                        // Launch 2: Fused `gate + up + SwiGLU` + intermediate `Rdna4ActTile` slice.
                        if can_fuse_int_n1_gu || plan.can_use_fused_gate_up {
                            let fused_fam_idx = if can_fuse_int_n1_gu {
                                MOE_FAM_IDX_INT_N1_ALL
                            } else {
                                plan.fused_gu_fam_idx
                            };
                            hip.launch_rdna4_moe_gate_up_swiglu_mc(
                                fused_fam_idx,
                                n_tokens,
                                max_tiles_z,
                                ep_dev,
                                d_wl as *const c_void,
                                d_counters as *const c_void,
                                d_sr as *const c_void,
                                d_act_nat as *const c_void,
                                d_act_h64 as *const c_void,
                                d_inter_nat,
                                plan.down_input_scale_inv,
                                inter_dim as u32,
                                hidden_dim as u32,
                                (inter_d as u32) | stage_rne_bit | stage_n1_bit,
                                u32::from(down_strict_bfp24),
                                hip_stream,
                            )?;
                        } else {
                            let d_gs = HipMoeStreamWorkspace::ensure_buf(
                                &mut mws.d_gate_sticky,
                                &hip.api,
                                total_routes * inter_dim * gu_slot_bytes,
                            )? as *mut c_void;
                            let d_us = HipMoeStreamWorkspace::ensure_buf(
                                &mut mws.d_up_sticky,
                                &hip.api,
                                total_routes * inter_dim * gu_slot_bytes,
                            )? as *mut c_void;
                            let gu_u128_fl = if gu_u128 { MC_CALL_SPLITK_U128 } else { 0u32 };
                            let gate_fams_eff: &[usize] = if allow_int_n1_vdot
                                && !gu_u128
                                && is_int_n1_vdot_fams(&plan.gate_fams)
                            {
                                &[MOE_FAM_IDX_INT_N1_ALL]
                            } else {
                                &plan.gate_fams
                            };
                            for (p_idx, &fi) in gate_fams_eff.iter().enumerate() {
                                let acc_fl = if p_idx > 0 {
                                    MOE_DOWN_ACCUMULATE_PARTIAL
                                } else {
                                    0u32
                                };
                                let g_fl = MOE_DOWN_ACT_INDEXED_BY_TOKEN
                                    | acc_fl
                                    | gu_u128_fl
                                    | (1u32 << MOE_DOWN_PROJ_SEL_SHIFT)
                                    | down_stage_bits
                                    | if gate_fast_inline_csr {
                                        MOE_FAST_INLINE_NAT_CSR
                                    } else {
                                        0u32
                                    };
                                hip.launch_rdna4_moe_grouped_down_mc(
                                    fi,
                                    n_tokens,
                                    plan.gate_aligned16,
                                    max_tiles_z,
                                    ep_dev,
                                    d_wl as *const c_void,
                                    d_counters as *const c_void,
                                    d_sr as *const c_void,
                                    d_act_nat as *const c_void,
                                    d_act_h64 as *const c_void,
                                    d_gs,
                                    inter_dim as u32,
                                    hidden_dim as u32,
                                    g_fl,
                                    hip_stream,
                                )?;
                            }
                            if plan.gate_has_nat_csr && !gate_fast_inline_csr {
                                Self::launch_moe_nat_csr_merge_hip(
                                    hip,
                                    ep_dev,
                                    eids_dev,
                                    ew_dev,
                                    x_dev,
                                    d_gs,
                                    plan.num_experts,
                                    top_k,
                                    total_routes as u32,
                                    inter_dim as u32,
                                    hidden_dim as u32,
                                    act_d,
                                    0,
                                    gu_u128,
                                    0,
                                    hip_stream,
                                )?;
                            }
                            let up_fams_eff: &[usize] = if allow_int_n1_vdot
                                && !gu_u128
                                && is_int_n1_vdot_fams(&plan.up_fams)
                            {
                                &[MOE_FAM_IDX_INT_N1_ALL]
                            } else {
                                &plan.up_fams
                            };
                            for (p_idx, &fi) in up_fams_eff.iter().enumerate() {
                                let acc_fl = if p_idx > 0 {
                                    MOE_DOWN_ACCUMULATE_PARTIAL
                                } else {
                                    0u32
                                };
                                let u_fl = MOE_DOWN_ACT_INDEXED_BY_TOKEN
                                    | acc_fl
                                    | gu_u128_fl
                                    | (2u32 << MOE_DOWN_PROJ_SEL_SHIFT)
                                    | down_stage_bits
                                    | if up_fast_inline_csr {
                                        MOE_FAST_INLINE_NAT_CSR
                                    } else {
                                        0u32
                                    };
                                hip.launch_rdna4_moe_grouped_down_mc(
                                    fi,
                                    n_tokens,
                                    plan.up_aligned16,
                                    max_tiles_z,
                                    ep_dev,
                                    d_wl as *const c_void,
                                    d_counters as *const c_void,
                                    d_sr as *const c_void,
                                    d_act_nat as *const c_void,
                                    d_act_h64 as *const c_void,
                                    d_us,
                                    inter_dim as u32,
                                    hidden_dim as u32,
                                    u_fl,
                                    hip_stream,
                                )?;
                            }
                            if plan.up_has_nat_csr && !up_fast_inline_csr {
                                Self::launch_moe_nat_csr_merge_hip(
                                    hip,
                                    ep_dev,
                                    eids_dev,
                                    ew_dev,
                                    x_dev,
                                    d_us,
                                    plan.num_experts,
                                    top_k,
                                    total_routes as u32,
                                    inter_dim as u32,
                                    hidden_dim as u32,
                                    act_d,
                                    1,
                                    gu_u128,
                                    0,
                                    hip_stream,
                                )?;
                            }
                            let down_bfp24 = if down_strict_bfp24 {
                                ACT_QUANT_BFP24_PROMOTE_BITS
                            } else {
                                0u32
                            };
                            let down_tk_enc = encode_act_quant_transform_kind(
                                (plan.down_k16_bit & ACT_QUANT_K16_ANCHOR_BIT) | down_bfp24,
                                plan.down_h64_tkind,
                                if plan.down_needs_nat {
                                    plan.down_nat_views.max(ACT_VIEW_IU8)
                                } else {
                                    ACT_VIEW_NONE
                                },
                                if plan.down_needs_h64 {
                                    plan.down_h64_views.max(ACT_VIEW_IU8)
                                } else {
                                    ACT_VIEW_NONE
                                },
                            );
                            let save_inter_fl = if plan.down_has_nat_csr && !down_fast_inline_csr {
                                d_down_nat_csr_act = d_gs as *const c_void;
                                MOE_SWIGLU_SAVE_INTER_F32
                            } else {
                                0u32
                            };
                            let sw_fl = gu_u128_fl | u32::from(down_strict_bfp24) | save_inter_fl;
                            hip.launch_rdna4_moe_swiglu_slice_from_sticky(
                                max_tiles_z,
                                ep_dev,
                                d_wl as *const c_void,
                                d_counters as *const c_void,
                                d_sr as *const c_void,
                                d_gs as *const c_void,
                                d_us as *const c_void,
                                plan.down_sign_mask_dev,
                                plan.down_sign_seed_u64,
                                d_inter_nat,
                                d_inter_h64,
                                plan.down_input_scale_inv,
                                inter_dim as u32,
                                (inter_d as u32) | stage_rne_bit | stage_n1_bit,
                                down_tk_enc,
                                sw_fl,
                                hip_stream,
                            )?;
                        }

                        // Launch 3: Grouped `down_proj` across active `16`-token route tiles.
                        let down_u128_fl = if down_u128 { MC_CALL_SPLITK_U128 } else { 0u32 };
                        let down_inline_csr_fl = if down_fast_inline_csr {
                            MOE_FAST_INLINE_NAT_CSR
                        } else {
                            0u32
                        };
                        let down_fams_eff: &[usize] = if allow_int_n1_vdot
                            && !down_u128
                            && is_int_n1_vdot_fams(&plan.down_fams)
                        {
                            &[MOE_FAM_IDX_INT_N1_ALL]
                        } else {
                            &plan.down_fams
                        };
                        for (p_idx, &fi) in down_fams_eff.iter().enumerate() {
                            let acc_fl = if p_idx > 0 {
                                MOE_DOWN_ACCUMULATE_PARTIAL
                            } else {
                                0u32
                            };
                            hip.launch_rdna4_moe_grouped_down_mc(
                                fi,
                                n_tokens,
                                plan.down_aligned16,
                                max_tiles_z,
                                ep_dev,
                                d_wl as *const c_void,
                                d_counters as *const c_void,
                                d_sr as *const c_void,
                                d_inter_nat as *const c_void,
                                d_inter_h64 as *const c_void,
                                d_rsticky,
                                hidden_dim as u32,
                                inter_dim as u32,
                                acc_fl | down_u128_fl | down_inline_csr_fl | down_stage_bits,
                                hip_stream,
                            )?;
                        }
                        if plan.down_has_nat_csr && !down_fast_inline_csr {
                            Self::launch_moe_nat_csr_merge_hip(
                                hip,
                                ep_dev,
                                eids_dev,
                                ew_dev,
                                d_down_nat_csr_act,
                                d_rsticky,
                                plan.num_experts,
                                top_k,
                                total_routes as u32,
                                hidden_dim as u32,
                                inter_dim as u32,
                                LSI4_DTYPE_F32,
                                2,
                                down_u128,
                                if gu_u128 { 8 } else { 4 },
                                hip_stream,
                            )?;
                        }
                        d_rsticky as *const c_void
                    } else {
                        ptr::null()
                    };

                    // Normal `hipBLASLt` evaluation for any native float SwiGLU experts (`0` host syncs):
                    let d_nat_f32_ptr: *const c_void = if plan.has_native_experts {
                        let n_nat = plan.native_triplets.len();
                        let base = HipMoeStreamWorkspace::ensure_buf(
                            &mut mws.d_native_f32,
                            &hip.api,
                            n_nat * n * hidden_dim,
                        )?;
                        let g_f32 = HipMoeStreamWorkspace::ensure_buf(
                            &mut mws.d_native_gate_f32,
                            &hip.api,
                            n * inter_dim,
                        )? as *mut c_void;
                        let u_f32 = HipMoeStreamWorkspace::ensure_buf(
                            &mut mws.d_native_up_f32,
                            &hip.api,
                            n * inter_dim,
                        )? as *mut c_void;
                        let inter_bytes = dtype_byte_len(inter_d, n * inter_dim);
                        let d_inter_typed = HipMoeStreamWorkspace::ensure_buf(
                            &mut mws.d_native_inter,
                            &hip.api,
                            inter_bytes.max(n * inter_dim * 4),
                        )? as *mut c_void;

                        let active_mask: Option<Vec<bool>> = if matches!(eids_loc, PtrLocation::Host)
                        {
                            let mut am = vec![false; num_experts];
                            let s = unsafe {
                                std::slice::from_raw_parts(expert_ids_ptr as *const u8, eids_bytes_len)
                            };
                            for r in 0..total_routes {
                                let eid = read_u32_le(s, r) as i32;
                                if eid >= 0 && (eid as usize) < num_experts {
                                    am[eid as usize] = true;
                                }
                            }
                            Some(am)
                        } else {
                            None
                        };

                        for nt in &plan.native_triplets {
                            if let Some(ref am) = active_mask {
                                if !am[nt.eid as usize] {
                                    continue;
                                }
                            }
                            self.exec_native_expert_hipblaslt_to_f32(
                                hip, mws, &nt.gate, x_dev, act_d, inter_dim, n, hidden_dim, g_f32,
                                hip_stream,
                            )?;
                            self.exec_native_expert_hipblaslt_to_f32(
                                hip, mws, &nt.up, x_dev, act_d, inter_dim, n, hidden_dim, u_f32,
                                hip_stream,
                            )?;
                            // Fused `SwiGLU` (`op_mode = 6`) -> `g_f32` (`F32`), then convert to `inter_d`:
                            hip.launch_rdna4_dequant_tier_to_f32(
                                g_f32 as *const c_void,
                                ptr::null(),
                                u_f32 as *const c_void,
                                ptr::null(),
                                g_f32,
                                1.0,
                                0,
                                n as u32,
                                inter_dim as u32,
                                (inter_d as u32) | (6u32 << 24),
                                0,
                                hip_stream,
                            )?;
                            let down_in_dev: *const c_void = if inter_d == LSI4_DTYPE_F32 {
                                g_f32 as *const c_void
                            } else {
                                hip.launch_epilogue_f32_to_out(
                                    g_f32 as *const c_void,
                                    ptr::null(),
                                    d_inter_typed,
                                    1.0,
                                    inter_dim as u32,
                                    n as u32,
                                    0,
                                    inter_d as u32,
                                    1,
                                    hip_stream,
                                )?;
                                d_inter_typed as *const c_void
                            };
                            let dst = unsafe { base.add((nt.nat_slot as usize) * n * hidden_dim) }
                                as *mut c_void;
                            self.exec_native_expert_hipblaslt_to_f32(
                                hip,
                                mws,
                                &nt.down,
                                down_in_dev,
                                inter_d,
                                hidden_dim,
                                n,
                                inter_dim,
                                dst,
                                hip_stream,
                            )?;
                        }
                        base as *const c_void
                    } else {
                        ptr::null()
                    };

                    // Launch 4: Deterministic smallest-expert-index `(expert_id, slot)` combine + `0x0000` RNE.
                    hip.launch_rdna4_moe_combine_rne(
                        down_u128,
                        ep_dev,
                        eids_dev,
                        ew_dev,
                        d_route_sticky_ptr,
                        d_nat_f32_ptr,
                        y_dev,
                        plan.num_experts,
                        n_tokens,
                        top_k,
                        hidden_dim as u32,
                        (out_d as u32) | stage_rne_bit,
                        hip_stream,
                    )?;

                    if need_y_d2h {
                        let y_slice =
                            unsafe { std::slice::from_raw_parts_mut(y_ptr as *mut u8, y_bytes_len) };
                        hip.download_bytes_async(y_slice, y_dev as *const c_void, hip_stream)?;
                        hip.stream_synchronize(hip_stream)?;
                    } else if matches!(
                        (x_loc, eids_loc, ew_loc),
                        (PtrLocation::Host, _, _)
                            | (_, PtrLocation::Host, _)
                            | (_, _, PtrLocation::Host)
                    ) {
                        hip.stream_synchronize(hip_stream)?;
                    }
                    Ok(())
                })?;
                return Ok(());
            }
        }

        // CPU Zen 4 AVX-512 VNNI execution path (`cpu_vnni_moe_experts_swiglu_exec`).
        let hip_ref = self.hip.as_ref();
        let vk_ref = self.vulkan.as_ref();
        let x_loc = classify_ptr_safe_with_vk(x_ptr, mem_flags, hip_ref, vk_ref);
        let eids_loc = classify_ptr_safe_with_vk(expert_ids_ptr, mem_flags, hip_ref, vk_ref);
        let y_loc = classify_ptr_safe_with_vk(y_ptr, mem_flags, hip_ref, vk_ref);
        let x_h = read_ptr_to_host_with_vk(
            x_ptr,
            dtype_byte_len(act_d, n * hidden_dim),
            x_loc,
            hip_ref,
            vk_ref,
            hip_stream,
        )?;
        let eids_b = read_ptr_to_host_with_vk(
            expert_ids_ptr,
            n * tk * 4,
            eids_loc,
            hip_ref,
            vk_ref,
            hip_stream,
        )?;
        let eids_i32: Vec<i32> = (0..(n * tk)).map(|i| read_u32_le(&eids_b, i) as i32).collect();
        let ew_vec: Option<Vec<f32>> = if !expert_weights_ptr.is_null() {
            let ew_loc = classify_ptr_safe_with_vk(expert_weights_ptr, mem_flags, hip_ref, vk_ref);
            let b = read_ptr_to_host_with_vk(
                expert_weights_ptr,
                n * tk * 4,
                ew_loc,
                hip_ref,
                vk_ref,
                hip_stream,
            )?;
            Some((0..(n * tk)).map(|i| read_f32_le(&b, i)).collect())
        } else {
            None
        };
        let mut out_bytes = vec![0u8; dtype_byte_len(out_d, n * hidden_dim)];

        let eval_expert_with_bias_or_scale = |gd: &TensorRuntimeDesc,
                                              gp: &[u8],
                                              gb: &CpuBiasHost,
                                              g_roff: usize,
                                              ud: &TensorRuntimeDesc,
                                              up_b: &[u8],
                                              ub: &CpuBiasHost,
                                              u_roff: usize,
                                              dd: &TensorRuntimeDesc,
                                              dp: &[u8],
                                              db: &CpuBiasHost,
                                              d_roff: usize,
                                              x_e: &[u8],
                                              routes: &[(usize, f32)],
                                              acc64: &mut [StickyAccI64],
                                              acc128: &mut [StickySuperAccU128],
                                              use_u128: bool|
         -> Result<(), String> {
            let n_e = routes.len();
            let g_total = gd.m_rows as usize;
            let u_total = ud.m_rows as usize;
            let d_total = dd.m_rows as usize;
            let g_sm = self.extract_v3_sign_mask(gp);
            let u_sm = self.extract_v3_sign_mask(up_b);
            let d_sm = self.extract_v3_sign_mask(dp);
            let g_comp = CpuV3CompanionSpec {
                sign_mask: g_sm.as_deref(),
                ..Default::default()
            };
            let u_comp = CpuV3CompanionSpec {
                sign_mask: u_sm.as_deref(),
                ..Default::default()
            };
            let d_comp = CpuV3CompanionSpec {
                sign_mask: d_sm.as_deref(),
                ..Default::default()
            };
            let g_filt = if g_total > inter_dim {
                let mut f = vec![false; g_total];
                f[g_roff..g_roff + inter_dim].fill(true);
                Some(f)
            } else {
                None
            };
            let u_filt = if u_total > inter_dim {
                let mut f = vec![false; u_total];
                f[u_roff..u_roff + inter_dim].fill(true);
                Some(f)
            } else {
                None
            };
            let d_filt = if d_total > hidden_dim {
                let mut f = vec![false; d_total];
                f[d_roff..d_roff + hidden_dim].fill(true);
                Some(f)
            } else {
                None
            };

            let mut g_out = vec![0u8; n_e * g_total * 4];
            cpu_vnni_swizzled_v3_linear_exec_with_companions(
                gd,
                gp,
                &g_comp,
                x_e,
                gb.as_ref().map(|(b, _)| b.as_ref()),
                &mut g_out,
                act_d,
                gb.as_ref().map(|(_, dt)| *dt).unwrap_or(0),
                LSI4_DTYPE_F32,
                n_e,
                g_filt.as_deref(),
                false,
            )?;
            let mut u_out = vec![0u8; n_e * u_total * 4];
            cpu_vnni_swizzled_v3_linear_exec_with_companions(
                ud,
                up_b,
                &u_comp,
                x_e,
                ub.as_ref().map(|(b, _)| b.as_ref()),
                &mut u_out,
                act_d,
                ub.as_ref().map(|(_, dt)| *dt).unwrap_or(0),
                LSI4_DTYPE_F32,
                n_e,
                u_filt.as_deref(),
                false,
            )?;

            let scale_is_unit = plan.down_input_scale_inv == 1.0;
            let swiglu_act_dt = if scale_is_unit { inter_d } else { LSI4_DTYPE_F32 };
            let mut swiglu_bytes = vec![0u8; dtype_byte_len(swiglu_act_dt, n_e * inter_dim)];
            let dinv_ps = decompose_f32_to_int_post_scale(plan.down_input_scale_inv);
            let mut tmp_elem = [0u8; 4];
            for r_i in 0..n_e {
                for c in 0..inter_dim {
                    let g = read_f32_le(&g_out, r_i * g_total + g_roff + c);
                    let u = read_f32_le(&u_out, r_i * u_total + u_roff + c);
                    let silu = if g >= 18.0 {
                        g
                    } else if g <= -88.722_84 {
                        0.0
                    } else {
                        g / (1.0f32 + (-g).exp())
                    };
                    let prod = silu * u;
                    let s_acc = StickyAccI64::from_f32_bits(prod.to_bits());
                    let idx = r_i * inter_dim + c;
                    if scale_is_unit {
                        s_acc.write_to_dtype_bytes(inter_d, &mut swiglu_bytes, idx);
                    } else {
                        s_acc.write_to_dtype_bytes(inter_d, &mut tmp_elem, 0);
                        let rounded = decode_float_elem_f32(&tmp_elem, 0, inter_d);
                        let scaled = StickyAccI64::from_f32_bits(rounded.to_bits())
                            .apply_post_scale(dinv_ps);
                        scaled.write_to_dtype_bytes(LSI4_DTYPE_F32, &mut swiglu_bytes, idx);
                    }
                }
            }

            let all_unit_ew = routes.iter().all(|&(_, ew)| ew == 1.0);
            let mut dd_eff = *dd;
            if out_d == LSI4_DTYPE_F32 || inter_d == LSI4_DTYPE_F16 {
                dd_eff.flags |= DESC_FLAG_STRICT;
            }
            let mut d_out = vec![0u8; n_e * d_total * 4];
            cpu_vnni_swizzled_v3_linear_exec_with_companions(
                &dd_eff,
                dp,
                &d_comp,
                &swiglu_bytes,
                if all_unit_ew {
                    db.as_ref().map(|(b, _)| b.as_ref())
                } else {
                    None
                },
                &mut d_out,
                swiglu_act_dt,
                if all_unit_ew {
                    db.as_ref().map(|(_, dt)| *dt).unwrap_or(0)
                } else {
                    0
                },
                LSI4_DTYPE_F32,
                n_e,
                d_filt.as_deref(),
                false,
            )?;

            for (r_i, &(tok, ew)) in routes.iter().enumerate() {
                let ew_ps = decompose_f32_to_int_post_scale(ew);
                for hd in 0..hidden_dim {
                    let fb = read_f32_le(&d_out, r_i * d_total + d_roff + hd).to_bits();
                    let sa = StickyAccI64::from_f32_bits(fb);
                    let b_sa = if !all_unit_ew {
                        db.as_ref()
                            .map(|(b, dt)| {
                                StickyAccI64::from_f32_bits(
                                    decode_float_elem_f32(b, d_roff + hd, *dt).to_bits(),
                                )
                            })
                            .unwrap_or_else(StickyAccI64::zero)
                    } else {
                        StickyAccI64::zero()
                    };
                    if use_u128 {
                        let mut v128 = StickySuperAccU128::from_i64(sa.acc, sa.exp2);
                        if b_sa.acc != 0 {
                            v128 = v128.merge(StickySuperAccU128::from_i64(b_sa.acc, b_sa.exp2));
                        }
                        if (v128.hi | v128.lo) != 0 {
                            let term = v128.apply_post_scale_u128(ew_ps);
                            acc128[tok * hidden_dim + hd] =
                                acc128[tok * hidden_dim + hd].merge(term);
                        }
                    } else {
                        let mut v64 = sa;
                        if b_sa.acc != 0 {
                            v64 = v64.merge(b_sa);
                        }
                        if v64.acc != 0 {
                            let term = v64.apply_post_scale(ew_ps);
                            acc64[tok * hidden_dim + hd] =
                                acc64[tok * hidden_dim + hd].merge(term);
                        }
                    }
                }
            }
            Ok(())
        };

        match plan.cpu_host {
            Some(CpuMoeExpertsHost::Stacked {
                ref gate_desc,
                ref gate_planes,
                ref gate_bias,
                ref up_desc,
                ref up_planes,
                ref up_bias,
                ref down_desc,
                ref down_planes,
                ref down_bias,
            }) => {
                let is_fused_gu = gate_desc.m_rows as usize == 2 * inter_dim
                    && up_desc.m_rows as usize == 2 * inter_dim;
                if !is_fused_gu
                    && gate_bias.is_none()
                    && up_bias.is_none()
                    && down_bias.is_none()
                    && plan.down_input_scale_inv == 1.0
                {
                    cpu_vnni_moe_experts_swiglu_exec(
                        gate_desc,
                        gate_planes,
                        up_desc,
                        up_planes,
                        down_desc,
                        down_planes,
                        &x_h,
                        &eids_i32,
                        ew_vec.as_deref(),
                        &mut out_bytes,
                        act_d,
                        out_d,
                        n,
                        tk,
                    )?;
                } else {
                    let mut by_expert: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
                    for tok in 0..n {
                        for slot in 0..tk {
                            let eid = eids_i32[tok * tk + slot];
                            if eid < 0 || (eid as usize) >= num_experts {
                                return Err(format!(
                                    "MoE expert_id {} out of [0, {})",
                                    eid, num_experts
                                ));
                            }
                            let ew = ew_vec
                                .as_ref()
                                .map(|w| w[tok * tk + slot])
                                .unwrap_or(1.0);
                            if ew != 0.0 {
                                by_expert.entry(eid as usize).or_default().push((tok, ew));
                            }
                        }
                    }
                    let use_u128 = out_d == LSI4_DTYPE_F32
                        || act_d == LSI4_DTYPE_F32
                        || plan.native_dtype == LSI4_DTYPE_F32;
                    let mut acc64 =
                        vec![StickyAccI64::zero(); if use_u128 { 0 } else { n * hidden_dim }];
                    let mut acc128 =
                        vec![StickySuperAccU128::zero(); if use_u128 { n * hidden_dim } else { 0 }];
                    let elem_x = dtype_byte_len(act_d, hidden_dim);
                    let mut gd = *gate_desc;
                    gd.m_rows = (num_experts * gate_desc.m_rows as usize) as u32;
                    gd.num_experts = 1;
                    let mut ud = *up_desc;
                    ud.m_rows = (num_experts * up_desc.m_rows as usize) as u32;
                    ud.num_experts = 1;
                    let mut dd = *down_desc;
                    dd.m_rows = (num_experts * hidden_dim) as u32;
                    dd.num_experts = 1;

                    for (eid, routes) in by_expert {
                        let mut x_e = Vec::with_capacity(routes.len() * elem_x);
                        for &(tok, _) in &routes {
                            x_e.extend_from_slice(&x_h[tok * elem_x..(tok + 1) * elem_x]);
                        }
                        let (g_roff, u_roff) =
                            expert_gate_up_row_offsets(eid, inter_dim, is_fused_gu);
                        eval_expert_with_bias_or_scale(
                            &gd,
                            gate_planes,
                            gate_bias,
                            g_roff,
                            &ud,
                            up_planes,
                            up_bias,
                            u_roff,
                            &dd,
                            down_planes,
                            down_bias,
                            eid * hidden_dim,
                            &x_e,
                            &routes,
                            &mut acc64,
                            &mut acc128,
                            use_u128,
                        )?;
                    }
                    for idx in 0..(n * hidden_dim) {
                        if use_u128 {
                            acc128[idx].write_to_dtype_bytes(out_d, &mut out_bytes, idx);
                        } else {
                            acc64[idx].write_to_dtype_bytes(out_d, &mut out_bytes, idx);
                        }
                    }
                }
            }
            Some(CpuMoeExpertsHost::PerExpert { ref experts }) => {
                let mut by_expert: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
                for tok in 0..n {
                    for slot in 0..tk {
                        let eid = eids_i32[tok * tk + slot];
                        if eid < 0 || (eid as usize) >= num_experts {
                            return Err(format!("MoE expert_id {} out of [0, {})", eid, num_experts));
                        }
                        let ew = ew_vec
                            .as_ref()
                            .map(|w| w[tok * tk + slot])
                            .unwrap_or(1.0);
                        if ew != 0.0 {
                            by_expert.entry(eid as usize).or_default().push((tok, ew));
                        }
                    }
                }
                let use_u128 = out_d == LSI4_DTYPE_F32
                    || act_d == LSI4_DTYPE_F32
                    || plan.native_dtype == LSI4_DTYPE_F32;
                let mut acc64 = vec![StickyAccI64::zero(); if use_u128 { 0 } else { n * hidden_dim }];
                let mut acc128 =
                    vec![StickySuperAccU128::zero(); if use_u128 { n * hidden_dim } else { 0 }];
                let elem_x = dtype_byte_len(act_d, hidden_dim);

                for (eid, routes) in by_expert {
                    let (ref gd, ref gp, ref gb, ref ud, ref up_b, ref ub, ref dd, ref dp, ref db) =
                        experts[eid];
                    let n_e = routes.len();
                    let mut x_e = Vec::with_capacity(n_e * elem_x);
                    for &(tok, _) in &routes {
                        x_e.extend_from_slice(&x_h[tok * elem_x..(tok + 1) * elem_x]);
                    }
                    if gb.is_none()
                        && ub.is_none()
                        && db.is_none()
                        && plan.down_input_scale_inv == 1.0
                    {
                        let zero_eids = vec![0i32; n_e];
                        let mut e_out_f32 = vec![0u8; n_e * hidden_dim * 4];
                        cpu_vnni_moe_experts_swiglu_exec(
                            gd,
                            gp,
                            ud,
                            up_b,
                            dd,
                            dp,
                            &x_e,
                            &zero_eids,
                            None,
                            &mut e_out_f32,
                            act_d,
                            LSI4_DTYPE_F32,
                            n_e,
                            1,
                        )?;
                        for (r_i, &(tok, ew)) in routes.iter().enumerate() {
                            let ew_ps = decompose_f32_to_int_post_scale(ew);
                            for hd in 0..hidden_dim {
                                let fb = read_f32_le(&e_out_f32, r_i * hidden_dim + hd).to_bits();
                                let sa = StickyAccI64::from_f32_bits(fb);
                                if sa.acc != 0 {
                                    if use_u128 {
                                        let term = StickySuperAccU128::from_i64(sa.acc, sa.exp2)
                                            .apply_post_scale_u128(ew_ps);
                                        acc128[tok * hidden_dim + hd] =
                                            acc128[tok * hidden_dim + hd].merge(term);
                                    } else {
                                        let term = sa.apply_post_scale(ew_ps);
                                        acc64[tok * hidden_dim + hd] =
                                            acc64[tok * hidden_dim + hd].merge(term);
                                    }
                                }
                            }
                        }
                    } else {
                        eval_expert_with_bias_or_scale(
                            gd, gp, gb, 0, ud, up_b, ub, 0, dd, dp, db, 0, &x_e, &routes,
                            &mut acc64, &mut acc128, use_u128,
                        )?;
                    }
                }
                for idx in 0..(n * hidden_dim) {
                    if use_u128 {
                        acc128[idx].write_to_dtype_bytes(out_d, &mut out_bytes, idx);
                    } else {
                        acc64[idx].write_to_dtype_bytes(out_d, &mut out_bytes, idx);
                    }
                }
            }
            None => {
                return Err("CPU host weights unavailable on device-only Lsi4MoeExpertsPlan".to_string());
            }
        }

        write_host_to_ptr_with_vk(y_ptr, &out_bytes, y_loc, hip_ref, vk_ref, hip_stream)
    }

    /// Execute a full 3-projection Mixture-of-Experts `SwiGLU` descriptor triplet (`gate`, `up`, `down`),
    /// caching the compiled `Lsi4MoeExpertsPlan` in `hip.moe_plan_cache` on RDNA 4 / CDNA (`0` steady-state `hipMalloc`).
    ///
    /// Used by: `c_abi_exports::lsi4_exec_moe_experts`.
    /// Calls: `HipBackend::has_grouped_moe_kernels`, `Self::create_moe_experts_plan_stacked`,
    /// `Self::exec_moe_experts_plan`, and `HipBackend::retain_uncached_arc_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_moe_experts_swiglu_desc(
        &self,
        gate: Lsi4MoeProjInput<'_>,
        up: Lsi4MoeProjInput<'_>,
        down: Lsi4MoeProjInput<'_>,
        x_ptr: *const c_void,
        expert_ids_ptr: *const c_void,
        expert_weights_ptr: *const c_void,
        y_ptr: *mut c_void,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        top_k: u32,
        mem_flags: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        if self.active_backend == LSI4_BACKEND_HIP {
            if let Some(ref hip) = self.hip {
                if hip.has_grouped_moe_kernels() {
                    let allow_cache = (self.opts.flags & 1) != 0;
                    let key: u128 = ((gate.planes_ptr as usize as u128) << 64)
                        ^ ((up.planes_ptr as usize as u128).rotate_left(23))
                        ^ (down.planes_ptr as usize as u128)
                        ^ ((gate.desc.num_experts as u128) << 48)
                        ^ ((gate.desc.m_rows as u128) << 32)
                        ^ ((gate.desc.k_cols as u128) << 16)
                        ^ (gate.desc.native_dtype as u128);
                    if allow_cache {
                        let hit = hip
                            .moe_plan_cache
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .get(&key)
                            .and_then(|a| Arc::clone(a).downcast::<Lsi4MoeExpertsPlan>().ok());
                        if let Some(plan) = hit {
                            return self.exec_moe_experts_plan(
                                &plan,
                                x_ptr,
                                expert_ids_ptr,
                                expert_weights_ptr,
                                y_ptr,
                                act_dtype,
                                out_dtype,
                                n_tokens,
                                top_k,
                                mem_flags,
                                hip_stream,
                            );
                        }
                    }
                    let plan = Arc::new(self.create_moe_experts_plan_stacked(gate, up, down)?);
                    let res = self.exec_moe_experts_plan(
                        &plan,
                        x_ptr,
                        expert_ids_ptr,
                        expert_weights_ptr,
                        y_ptr,
                        act_dtype,
                        out_dtype,
                        n_tokens,
                        top_k,
                        mem_flags,
                        hip_stream,
                    );
                    if allow_cache && plan.d_expert_table.is_some() {
                        hip.moe_plan_cache
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(key, plan);
                    } else {
                        hip.retain_uncached_arc_on_stream(hip_stream, plan);
                    }
                    return res;
                }
            }
        } else if self.active_backend == LSI4_BACKEND_VULKAN {
            if let Some(ref vk) = self.vulkan {
                if vk.has_moe_and_conv_shaders() {
                    let allow_cache = (self.opts.flags & 1) != 0;
                    let key: u128 = ((gate.planes_ptr as usize as u128) << 64)
                        ^ ((up.planes_ptr as usize as u128).rotate_left(23))
                        ^ (down.planes_ptr as usize as u128)
                        ^ ((gate.desc.num_experts as u128) << 48)
                        ^ ((gate.desc.m_rows as u128) << 32)
                        ^ ((gate.desc.k_cols as u128) << 16)
                        ^ (gate.desc.native_dtype as u128);
                    if allow_cache {
                        let hit = vk
                            .moe_plan_cache
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .get(&key)
                            .and_then(|a| Arc::clone(a).downcast::<Lsi4MoeExpertsPlan>().ok());
                        if let Some(plan) = hit {
                            return self.exec_moe_experts_plan(
                                &plan,
                                x_ptr,
                                expert_ids_ptr,
                                expert_weights_ptr,
                                y_ptr,
                                act_dtype,
                                out_dtype,
                                n_tokens,
                                top_k,
                                mem_flags,
                                hip_stream,
                            );
                        }
                    }
                    let plan = Arc::new(self.create_moe_experts_plan_stacked(gate, up, down)?);
                    let res = self.exec_moe_experts_plan(
                        &plan,
                        x_ptr,
                        expert_ids_ptr,
                        expert_weights_ptr,
                        y_ptr,
                        act_dtype,
                        out_dtype,
                        n_tokens,
                        top_k,
                        mem_flags,
                        hip_stream,
                    );
                    if res.is_ok() && allow_cache && plan.has_vulkan_plan() {
                        let mut cache = vk
                            .moe_plan_cache
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        if cache.len() >= 1024 {
                            cache.clear();
                        }
                        cache.insert(key, plan);
                    }
                    return res;
                }
            }
        }
        let plan = self.create_moe_experts_plan_stacked(gate, up, down)?;
        self.exec_moe_experts_plan(
            &plan,
            x_ptr,
            expert_ids_ptr,
            expert_weights_ptr,
            y_ptr,
            act_dtype,
            out_dtype,
            n_tokens,
            top_k,
            mem_flags,
            hip_stream,
        )
    }

    /// Execute a grouped Mixture-of-Experts (`MoE`) projection for `n_tokens` tokens routed to `top_k`
    /// experts per token (`expert_ids_ptr` `i32` `[n_tokens, top_k]`, optional `expert_weights_ptr` `f32`).
    ///
    /// Used by: `c_abi_exports::{lsi4_exec_moe_grouped_desc, lsi4_moe_grouped_exec}` and MoE parity tests.
    /// Calls: `HipBackend::has_grouped_moe_kernels`, `fast_sample_hash64`, `Self::create_moe_grouped_plan`,
    /// `Self::exec_moe_grouped_plan`, `HipBackend::retain_uncached_arc_on_stream`, and
    /// `Self::exec_moe_grouped_cpu_or_f64`.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_moe_grouped_desc(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        aux_opt: Option<&Lsi4AuxTensors>,
        x_ptr: *const c_void,
        expert_ids_ptr: *const c_void,
        expert_weights_ptr: *const c_void,
        y_ptr: *mut c_void,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        top_k: u32,
        mem_flags: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        let n = n_tokens as usize;
        let tk = top_k as usize;
        if m == 0 || k == 0 || tk == 0 {
            return Err("invalid MoE shape parameters".to_string());
        }
        if n == 0 {
            return Ok(());
        }
        if planes_ptr.is_null() || x_ptr.is_null() || expert_ids_ptr.is_null() || y_ptr.is_null() {
            return Err("null pointer in lsi4_exec_moe_grouped_desc".to_string());
        }

        let act_d = if act_dtype == 0 {
            desc.native_dtype
        } else {
            act_dtype
        };
        let out_d = if out_dtype == 0 { act_d } else { out_dtype };
        let is_f64 = desc.native_dtype == LSI4_DTYPE_F64
            || act_d == LSI4_DTYPE_F64
            || out_d == LSI4_DTYPE_F64;

        // RDNA 4 device-resident grouped MoE fast path (`0` host syncs, `0` steady-state `hipMalloc`).
        if !is_f64 && self.active_backend == LSI4_BACKEND_VULKAN {
            if let Some(ref vk) = self.vulkan {
                if vk.has_moe_and_conv_shaders() {
                    let planes_loc =
                        classify_ptr_safe_with_vk(planes_ptr, mem_flags, self.hip.as_ref(), Some(vk));
                    let allow_cache = (self.opts.flags & 1) != 0;
                    let shash = match planes_loc {
                        PtrLocation::Host => {
                            let s = unsafe {
                                std::slice::from_raw_parts(planes_ptr as *const u8, planes_len)
                            };
                            fast_sample_hash64(s)
                        }
                        PtrLocation::HipDevice(dp) => dp as usize as u64,
                        PtrLocation::Null => 0,
                    };
                    let aux_key = aux_opt
                        .map(|a| {
                            (a.weight_scale_ptr as usize as u64)
                                ^ (a.qzeros_ptr as usize as u64).rotate_left(13)
                                ^ (a.bias_ptr as usize as u64).rotate_left(29)
                                ^ (desc.post_scale_f32.to_bits() as u64)
                        })
                        .unwrap_or(desc.post_scale_f32.to_bits() as u64);
                    let key: u128 = ((planes_ptr as usize as u128) << 64)
                        ^ ((shash as u128) << 16)
                        ^ ((aux_key as u128).rotate_left(41))
                        ^ ((desc.num_experts as u128) << 48)
                        ^ ((desc.m_rows as u128) << 32)
                        ^ ((desc.k_cols as u128) << 16)
                        ^ (desc.native_dtype as u128)
                        ^ ((desc.flags as u128) << 8);
                    if allow_cache {
                        let hit = vk
                            .moe_plan_cache
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .get(&key)
                            .and_then(|a| Arc::clone(a).downcast::<Lsi4MoeGroupedPlan>().ok());
                        if let Some(plan) = hit {
                            return self.exec_moe_grouped_plan(
                                &plan,
                                x_ptr,
                                expert_ids_ptr,
                                expert_weights_ptr,
                                y_ptr,
                                act_d,
                                out_d,
                                n_tokens,
                                top_k,
                                mem_flags,
                                hip_stream,
                            );
                        }
                    }
                    if let Ok(plan_val) = self.create_moe_grouped_plan(
                        desc, planes_ptr, planes_len, aux_opt, mem_flags,
                    ) {
                        if plan_val.has_vulkan_plan() {
                            let plan = Arc::new(plan_val);
                            let res = self.exec_moe_grouped_plan(
                                &plan,
                                x_ptr,
                                expert_ids_ptr,
                                expert_weights_ptr,
                                y_ptr,
                                act_d,
                                out_d,
                                n_tokens,
                                top_k,
                                mem_flags,
                                hip_stream,
                            );
                            if res.is_ok() && allow_cache {
                                let mut cache = vk
                                    .moe_plan_cache
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner());
                                if cache.len() >= 1024 {
                                    cache.clear();
                                }
                                cache.insert(key, plan);
                            }
                            return res;
                        }
                    }
                }
            }
        }
        if !is_f64 && self.active_backend == LSI4_BACKEND_HIP {
            if let Some(ref hip) = self.hip {
                if hip.has_grouped_moe_kernels() {
                    let planes_loc = classify_ptr_safe(planes_ptr, mem_flags, Some(hip));
                    let allow_cache = (self.opts.flags & 1) != 0;
                    let can_bind_resident = allow_cache
                        || matches!(planes_loc, PtrLocation::HipDevice(_))
                        || ((planes_len as u64) <= self.vram_budget_bytes / 4);
                    if can_bind_resident {
                        let shash = match planes_loc {
                            PtrLocation::Host => {
                                let s = unsafe {
                                    std::slice::from_raw_parts(planes_ptr as *const u8, planes_len)
                                };
                                fast_sample_hash64(s)
                            }
                            PtrLocation::HipDevice(dp) => dp as usize as u64,
                            PtrLocation::Null => 0,
                        };
                        let aux_key = aux_opt
                            .map(|a| {
                                (a.weight_scale_ptr as usize as u64)
                                    ^ (a.qzeros_ptr as usize as u64).rotate_left(13)
                                    ^ (a.bias_ptr as usize as u64).rotate_left(29)
                                    ^ (desc.post_scale_f32.to_bits() as u64)
                            })
                            .unwrap_or(desc.post_scale_f32.to_bits() as u64);
                        let key: u128 = ((planes_ptr as usize as u128) << 64)
                            ^ ((shash as u128) << 16)
                            ^ ((aux_key as u128).rotate_left(41))
                            ^ ((desc.num_experts as u128) << 48)
                            ^ ((desc.m_rows as u128) << 32)
                            ^ ((desc.k_cols as u128) << 16)
                            ^ (desc.native_dtype as u128)
                            ^ ((desc.flags as u128) << 8);

                        if allow_cache {
                            let hit = hip
                                .moe_plan_cache
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .get(&key)
                                .and_then(|a| Arc::clone(a).downcast::<Lsi4MoeGroupedPlan>().ok());
                            if let Some(plan) = hit {
                                return self.exec_moe_grouped_plan(
                                    &plan,
                                    x_ptr,
                                    expert_ids_ptr,
                                    expert_weights_ptr,
                                    y_ptr,
                                    act_d,
                                    out_d,
                                    n_tokens,
                                    top_k,
                                    mem_flags,
                                    hip_stream,
                                );
                            }
                        }

                        if let Ok(plan_val) =
                            self.create_moe_grouped_plan(desc, planes_ptr, planes_len, aux_opt, mem_flags)
                        {
                            if plan_val.d_expert_table.is_some() {
                                let plan = Arc::new(plan_val);
                                let res = self.exec_moe_grouped_plan(
                                    &plan,
                                    x_ptr,
                                    expert_ids_ptr,
                                    expert_weights_ptr,
                                    y_ptr,
                                    act_d,
                                    out_d,
                                    n_tokens,
                                    top_k,
                                    mem_flags,
                                    hip_stream,
                                );
                                if allow_cache {
                                    hip.moe_plan_cache
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .insert(key, plan);
                                } else {
                                    hip.retain_uncached_arc_on_stream(hip_stream, plan);
                                }
                                return res;
                            }
                        }
                    }
                }
            }
        }

        self.exec_moe_grouped_cpu_or_f64(
            desc,
            planes_ptr,
            planes_len,
            aux_opt,
            mem_flags,
            x_ptr,
            expert_ids_ptr,
            expert_weights_ptr,
            y_ptr,
            act_d,
            out_d,
            n,
            tk,
            mem_flags,
            hip_stream,
        )
    }

    /// Execute cold host-staged HIP (`ColdStagingSlot` + `hipBLASLt`), pure-integer Zen 4 `AVX-512 VNNI`
    /// CPU (`cpu_vnni_moe_grouped_linear_exec`), or IEEE-754 binary64 (`F64`-only) grouped MoE.
    ///
    /// Used by: `Self::exec_moe_grouped_plan` and `Self::exec_moe_grouped_desc`.
    /// Calls: `Self::resolve_aux_bundle`, `Self::read_planes_cached`, `Self::exec_linear_cold_expert_desc`,
    /// `cpu_vnni_moe_grouped_linear_exec`, `build_cpu_vnni_companion_spec`,
    /// `cpu_vnni_swizzled_v3_linear_exec_with_companions`, `Self::exec_linear_f64_host`,
    /// `parse_multi_chunk_dir`, `exec_v3_payload_direct_f64`, and `write_elem_from_f64`.
    #[allow(clippy::too_many_arguments)]
    fn exec_moe_grouped_cpu_or_f64(
        &self,
        desc: &TensorRuntimeDesc,
        planes_ptr: *const c_void,
        planes_len: usize,
        aux_opt: Option<&Lsi4AuxTensors>,
        planes_mem_flags: u32,
        x_ptr: *const c_void,
        expert_ids_ptr: *const c_void,
        expert_weights_ptr: *const c_void,
        y_ptr: *mut c_void,
        act_d: u8,
        out_d: u8,
        n: usize,
        tk: usize,
        io_mem_flags: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        let n_experts = desc.num_experts.max(1) as usize;
        let hip_ref = self.hip.as_ref();
        let vk_ref = self.vulkan.as_ref();
        let aux = self.resolve_aux_bundle(desc, aux_opt, planes_mem_flags, hip_stream)?;
        let planes_loc = classify_ptr_safe_with_vk(planes_ptr, planes_mem_flags, hip_ref, vk_ref);
        let x_loc = classify_ptr_safe_with_vk(x_ptr, io_mem_flags, hip_ref, vk_ref);
        let eids_loc = classify_ptr_safe_with_vk(expert_ids_ptr, io_mem_flags, hip_ref, vk_ref);
        let y_loc = classify_ptr_safe_with_vk(y_ptr, io_mem_flags, hip_ref, vk_ref);

        let planes_h =
            self.read_planes_cached(planes_ptr, planes_len, planes_loc, desc, hip_stream)?;
        let x_h = read_ptr_to_host_with_vk(
            x_ptr,
            dtype_byte_len(act_d, n * k),
            x_loc,
            hip_ref,
            vk_ref,
            hip_stream,
        )?;
        let eids_h = read_ptr_to_host_with_vk(
            expert_ids_ptr,
            n * tk * 4,
            eids_loc,
            hip_ref,
            vk_ref,
            hip_stream,
        )?;
        let eweights_h = if !expert_weights_ptr.is_null() {
            let ew_loc =
                classify_ptr_safe_with_vk(expert_weights_ptr, io_mem_flags, hip_ref, vk_ref);
            Some(read_ptr_to_host_with_vk(
                expert_weights_ptr,
                n * tk * 4,
                ew_loc,
                hip_ref,
                vk_ref,
                hip_stream,
            )?)
        } else {
            None
        };

        let is_f64 = desc.native_dtype == LSI4_DTYPE_F64
            || act_d == LSI4_DTYPE_F64
            || out_d == LSI4_DTYPE_F64;

        let total_rows = n_experts * m;
        let expected_raw_total = dtype_byte_len(desc.native_dtype, total_rows * k);
        let mut raw_check_desc = *desc;
        raw_check_desc.m_rows = total_rows as u32;
        let is_raw = Self::is_raw_passthrough_bytes(&raw_check_desc, &planes_h, expected_raw_total);

        // Cold host-resident HIP staging path (`vram_max_bytes` tight cap with `flags & 1 == 0`)
        // using persistent `ColdStagingSlot` + `hipBLASLt` and sticky integer `ew` combine.
        let has_ext_aux = !aux.scale_ptr.is_null()
            || !aux.qzeros_ptr.is_null()
            || !aux.g_idx_ptr.is_null()
            || !aux.bias_ptr.is_null();
        if !is_f64
            && is_raw
            && self.active_backend == LSI4_BACKEND_HIP
            && matches!(act_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
            && matches!(out_d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
            && !has_ext_aux
        {
            if let Some(ref hip) = self.hip {
                let step_seq = self.begin_non_sibling_step_seq_on_hip(hip, hip_stream, None);
                let mut by_expert: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
                for tok in 0..n {
                    for slot in 0..tk {
                        let idx = tok * tk + slot;
                        let eid = read_u32_le(&eids_h, idx) as i32;
                        if eid < 0 || (eid as usize) >= n_experts {
                            return Err(format!("MoE expert_id {} out of [0, {})", eid, n_experts));
                        }
                        let ew = eweights_h
                            .as_ref()
                            .map(|b| read_f32_le(b, idx))
                            .unwrap_or(1.0);
                        if ew != 0.0 {
                            by_expert.entry(eid as usize).or_default().push((tok, ew));
                        }
                    }
                }
                let elem_x_bytes = dtype_byte_len(act_d, k);
                let per_e_bytes = dtype_byte_len(desc.native_dtype, m * k);
                let use_u128 = out_d == LSI4_DTYPE_F32
                    || act_d == LSI4_DTYPE_F32
                    || desc.native_dtype == LSI4_DTYPE_F32;
                let mut acc64 = vec![StickyAccI64::zero(); if use_u128 { 0 } else { n * m }];
                let mut acc128 = vec![StickySuperAccU128::zero(); if use_u128 { n * m } else { 0 }];

                let mut sub_desc = *desc;
                sub_desc.num_experts = 1;
                sub_desc.m_rows = m as u32;
                sub_desc.tensor_scale_s2 = aux.tensor_scale_s2;
                sub_desc.post_scale_f32 = aux.post_scale_f32;
                sub_desc.planes_byte_len = per_e_bytes as u64;

                for (eid, routes) in by_expert {
                    let n_e = routes.len();
                    let mut x_e = Vec::with_capacity(n_e * elem_x_bytes);
                    for &(tok, _) in &routes {
                        x_e.extend_from_slice(&x_h[tok * elem_x_bytes..(tok + 1) * elem_x_bytes]);
                    }
                    let (e_ptr, e_mem_flags) = match planes_loc {
                        PtrLocation::HipDevice(dp) => (
                            unsafe { (dp as *const c_void).byte_add(eid * per_e_bytes) },
                            LSI4_MEM_AUTO,
                        ),
                        _ => (
                            planes_h[eid * per_e_bytes..(eid + 1) * per_e_bytes].as_ptr()
                                as *const c_void,
                            LSI4_MEM_ALL_HOST,
                        ),
                    };
                    let mut y_e_f32 = vec![0.0f32; n_e * m];
                    self.exec_linear_cold_expert_desc(
                        &sub_desc,
                        e_ptr,
                        per_e_bytes,
                        None,
                        x_e.as_ptr() as *const c_void,
                        y_e_f32.as_mut_ptr() as *mut c_void,
                        act_d,
                        LSI4_DTYPE_F32,
                        n_e as u32,
                        e_mem_flags,
                        eid as u32,
                        Some(step_seq),
                        hip_stream,
                    )?;
                    for (r_i, &(tok, ew)) in routes.iter().enumerate() {
                        let ew_ps = decompose_f32_to_int_post_scale(ew);
                        for rm in 0..m {
                            let sa = StickyAccI64::from_f32_bits(y_e_f32[r_i * m + rm].to_bits());
                            if sa.acc != 0 {
                                if use_u128 {
                                    let term = StickySuperAccU128::from_i64(sa.acc, sa.exp2)
                                        .apply_post_scale_u128(ew_ps);
                                    acc128[tok * m + rm] = acc128[tok * m + rm].merge(term);
                                } else {
                                    let term = sa.apply_post_scale(ew_ps);
                                    acc64[tok * m + rm] = acc64[tok * m + rm].merge(term);
                                }
                            }
                        }
                    }
                }
                let mut out_bytes = vec![0u8; dtype_byte_len(out_d, n * m)];
                for idx in 0..(n * m) {
                    if use_u128 {
                        acc128[idx].write_to_dtype_bytes(out_d, &mut out_bytes, idx);
                    } else {
                        acc64[idx].write_to_dtype_bytes(out_d, &mut out_bytes, idx);
                    }
                }
                return write_host_to_ptr_with_vk(y_ptr, &out_bytes, y_loc, hip_ref, vk_ref, hip_stream);
            }
        }

        // Pure-integer Zen 4 `AVX-512 VNNI` CPU execution for all non-F64 MoE calls (`0` f64/f32 host loops).
        if !is_f64 {
            let eids_i32: Vec<i32> = (0..(n * tk)).map(|i| read_u32_le(&eids_h, i) as i32).collect();
            let ew_vec: Option<Vec<f32>> = eweights_h
                .as_ref()
                .map(|b| (0..(n * tk)).map(|i| read_f32_le(b, i)).collect());
            let mut out_bytes = vec![0u8; dtype_byte_len(out_d, n * m)];

            if !has_ext_aux {
                let mut desc_eff = *desc;
                desc_eff.tensor_scale_s2 = aux.tensor_scale_s2;
                desc_eff.post_scale_f32 = aux.post_scale_f32;
                cpu_vnni_moe_grouped_linear_exec(
                    &desc_eff,
                    &planes_h,
                    &x_h,
                    &eids_i32,
                    ew_vec.as_deref(),
                    &mut out_bytes,
                    act_d,
                    out_d,
                    n,
                    tk,
                )?;
                return write_host_to_ptr_with_vk(
                    y_ptr, &out_bytes, y_loc, hip_ref, vk_ref, hip_stream,
                );
            }

            // External companion scales/qzeros/biases via `cpu_vnni_swizzled_v3_linear_exec_with_companions`:
            let mut by_expert: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
            for tok in 0..n {
                for slot in 0..tk {
                    let eid = eids_i32[tok * tk + slot];
                    if eid < 0 || (eid as usize) >= n_experts {
                        return Err(format!("MoE expert_id {} out of [0, {})", eid, n_experts));
                    }
                    let ew = ew_vec
                        .as_ref()
                        .map(|w| w[tok * tk + slot])
                        .unwrap_or(1.0);
                    if ew != 0.0 {
                        by_expert.entry(eid as usize).or_default().push((tok, ew));
                    }
                }
            }
            let elem_x = dtype_byte_len(act_d, k);
            let bias_h = if !aux.bias_ptr.is_null() && aux.bias_dtype != 0 {
                Some(read_ptr_to_host_with_vk(
                    aux.bias_ptr,
                    dtype_byte_len(aux.bias_dtype, total_rows),
                    aux.bias_loc,
                    hip_ref,
                    vk_ref,
                    hip_stream,
                )?)
            } else {
                None
            };
            let use_u128 = out_d == LSI4_DTYPE_F32
                || act_d == LSI4_DTYPE_F32
                || desc.native_dtype == LSI4_DTYPE_F32;
            let mut acc64 = vec![StickyAccI64::zero(); if use_u128 { 0 } else { n * m }];
            let mut acc128 = vec![StickySuperAccU128::zero(); if use_u128 { n * m } else { 0 }];

            let mut full_desc = *desc;
            full_desc.m_rows = total_rows as u32;
            full_desc.num_experts = 1;
            let aux_comp = AuxCompanionHost::load_with_vk(&aux, k, hip_ref, vk_ref, hip_stream)?;
            let sign_mask_owned = if is_raw {
                None
            } else {
                self.extract_v3_sign_mask(&planes_h)
            };
            let comp =
                build_cpu_vnni_companion_spec(&aux, &aux_comp, sign_mask_owned.as_deref());

            for (eid, routes) in by_expert {
                let n_e = routes.len();
                let mut x_e = Vec::with_capacity(n_e * elem_x);
                for &(tok, _) in &routes {
                    x_e.extend_from_slice(&x_h[tok * elem_x..(tok + 1) * elem_x]);
                }
                let mut row_filter = vec![false; total_rows];
                row_filter[eid * m..(eid + 1) * m].fill(true);
                let mut full_out_f32 = vec![0u8; n_e * total_rows * 4];
                cpu_vnni_swizzled_v3_linear_exec_with_companions(
                    &full_desc,
                    &planes_h,
                    &comp,
                    &x_e,
                    bias_h.as_deref(),
                    &mut full_out_f32,
                    act_d,
                    aux.bias_dtype,
                    LSI4_DTYPE_F32,
                    n_e,
                    Some(&row_filter),
                    false,
                )?;
                for (r_i, &(tok, ew)) in routes.iter().enumerate() {
                    let ew_ps = decompose_f32_to_int_post_scale(ew);
                    for rm in 0..m {
                        let fb =
                            read_f32_le(&full_out_f32, r_i * total_rows + eid * m + rm).to_bits();
                        let sa = StickyAccI64::from_f32_bits(fb);
                        if sa.acc != 0 {
                            if use_u128 {
                                let term = StickySuperAccU128::from_i64(sa.acc, sa.exp2)
                                    .apply_post_scale_u128(ew_ps);
                                acc128[tok * m + rm] = acc128[tok * m + rm].merge(term);
                            } else {
                                let term = sa.apply_post_scale(ew_ps);
                                acc64[tok * m + rm] = acc64[tok * m + rm].merge(term);
                            }
                        }
                    }
                }
            }
            for idx in 0..(n * m) {
                if use_u128 {
                    acc128[idx].write_to_dtype_bytes(out_d, &mut out_bytes, idx);
                } else {
                    acc64[idx].write_to_dtype_bytes(out_d, &mut out_bytes, idx);
                }
            }
            return write_host_to_ptr_with_vk(y_ptr, &out_bytes, y_loc, hip_ref, vk_ref, hip_stream);
        }

        // Exact IEEE-754 binary64 (`F64`-only) host path when `LSI4_DTYPE_F64` is explicitly requested.
        let mut by_expert: BTreeMap<usize, Vec<(usize, usize, f32)>> = BTreeMap::new();
        for tok in 0..n {
            for slot in 0..tk {
                let idx = tok * tk + slot;
                let eid = read_u32_le(&eids_h, idx) as i32;
                if eid < 0 || (eid as usize) >= n_experts {
                    return Err(format!("MoE expert_id {} out of [0, {})", eid, n_experts));
                }
                let ew = eweights_h
                    .as_ref()
                    .map(|b| read_f32_le(b, idx))
                    .unwrap_or(1.0);
                by_expert
                    .entry(eid as usize)
                    .or_default()
                    .push((tok, slot, ew));
            }
        }

        let elem_x_bytes = dtype_byte_len(act_d, k);
        let mut y_acc_f64 = vec![0.0f64; n * m];
        let mut exp_desc = *desc;
        exp_desc.num_experts = 1;
        exp_desc.m_rows = m as u32;

        for (eid, routes) in by_expert {
            let n_e = routes.len();
            let mut x_e = Vec::with_capacity(n_e * elem_x_bytes);
            for &(tok, _slot, _ew) in &routes {
                x_e.extend_from_slice(&x_h[tok * elem_x_bytes..(tok + 1) * elem_x_bytes]);
            }
            let mut y_e_f64_bytes = vec![0u8; n_e * m * 8];
            if is_raw {
                let per_e_bytes = dtype_byte_len(desc.native_dtype, m * k);
                let e_slice = &planes_h[eid * per_e_bytes..(eid + 1) * per_e_bytes];
                let e_aux = slice_aux_for_row_chunk(&aux, eid * m, m, k).unwrap_or_else(|| aux.clone());
                self.exec_linear_f64_host(
                    &exp_desc,
                    e_slice,
                    &e_aux,
                    &x_e,
                    &mut y_e_f64_bytes,
                    act_d,
                    LSI4_DTYPE_F64,
                    n_e,
                    hip_stream,
                )?;
            } else {
                let aux_comp = AuxCompanionHost::load_with_vk(&aux, k, hip_ref, vk_ref, hip_stream)?;
                let mask = self.effective_mask_for_desc(desc);
                let mut c_full = vec![0.0f64; total_rows * n_e];
                let x_nat: Vec<f64> = (0..(n_e * k))
                    .map(|i| decode_float_elem_f64(&x_e, i, act_d))
                    .collect();
                let sign_mask = self.extract_v3_sign_mask(&planes_h);
                let tkind = if desc.transform_kind != 0 {
                    desc.transform_kind
                } else {
                    1
                };
                let x_h64 = if desc.transform_kind != 0
                    || self.payload_has_h64(
                        &planes_h,
                        (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0,
                    ) {
                    Some(cpu_h64_act_transform_f64(
                        &x_e,
                        sign_mask.as_deref(),
                        desc.sign_seed_u64,
                        n_e,
                        k,
                        k.div_ceil(64) * 64,
                        act_d,
                        tkind,
                    ))
                } else {
                    None
                };
                let mut row_mask = vec![false; total_rows];
                row_mask[eid * m..(eid + 1) * m].fill(true);
                if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0 {
                    let chunks = parse_multi_chunk_dir(&planes_h)?;
                    let mut rc = 0usize;
                    for (rel_off, blen, orig_rows) in chunks {
                        if rc < (eid + 1) * m && rc + orig_rows > eid * m {
                            let sub = &planes_h[rel_off..rel_off + blen];
                            exec_v3_payload_direct_f64(
                                desc,
                                sub,
                                mask,
                                &x_nat,
                                x_h64.as_deref(),
                                &mut c_full,
                                total_rows,
                                orig_rows,
                                rc,
                                n_e,
                                k,
                                &aux_comp,
                                Some(&row_mask),
                            )?;
                        }
                        rc += orig_rows;
                    }
                } else {
                    exec_v3_payload_direct_f64(
                        desc,
                        &planes_h,
                        mask,
                        &x_nat,
                        x_h64.as_deref(),
                        &mut c_full,
                        total_rows,
                        total_rows,
                        0,
                        n_e,
                        k,
                        &aux_comp,
                        Some(&row_mask),
                    )?;
                }
                aux_comp.apply_v3_qzeros_bilinear_f64(
                    &mut c_full,
                    total_rows,
                    eid * m,
                    (eid + 1) * m,
                    n_e,
                    k,
                    &x_nat,
                    Some(&row_mask),
                );
                for r_i in 0..n_e {
                    for rm in 0..m {
                        let v = c_full[r_i * total_rows + eid * m + rm] * aux.post_scale_f64;
                        let o = (r_i * m + rm) * 8;
                        y_e_f64_bytes[o..o + 8].copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
            for (r_i, &(tok, _slot, ew)) in routes.iter().enumerate() {
                for rm in 0..m {
                    let val = f64::from_le_bytes(
                        y_e_f64_bytes[(r_i * m + rm) * 8..(r_i * m + rm + 1) * 8]
                            .try_into()
                            .unwrap(),
                    );
                    y_acc_f64[tok * m + rm] += val * (ew as f64);
                }
            }
        }

        let mut out_bytes = vec![0u8; dtype_byte_len(out_d, n * m)];
        for idx in 0..(n * m) {
            write_elem_from_f64(out_d, &mut out_bytes, idx, y_acc_f64[idx]);
        }
        write_host_to_ptr_with_vk(y_ptr, &out_bytes, y_loc, hip_ref, vk_ref, hip_stream)
    }
}

// ============================================================================
// Vulkan 1.3+ Grouped 2D/3D MoE Plan Binder & Zero-Sync 4-Launch Executor
// ============================================================================

/// Shared binding context deduplicating weight/aux buffers across experts and fused `3D`
/// `gate_up_proj` (`0` duplicate VRAM uploads, `0` bulk `Plane-A` D2H on `HipDevice`) for both
/// `Profile_Full` (`VK_KHR_buffer_device_address`) and `Profile_Core13` (packed SSBO slab).
struct VulkanMoeBindCtx {
    use_bda: bool,
    slab: Option<VulkanMoeSlabBuilder>,
    owned_bufs: Vec<VulkanDeviceBuffer>,
    owned_dmabufs: Vec<Arc<VulkanImportedDmabuf>>,
    bda_dedup: HashMap<(usize, usize), u64>,
    unique_plane_uploads: usize,
}

impl VulkanMoeBindCtx {
    fn new(use_bda: bool) -> Self {
        Self {
            use_bda,
            slab: if use_bda {
                None
            } else {
                Some(VulkanMoeSlabBuilder::new())
            },
            owned_bufs: Vec::new(),
            owned_dmabufs: Vec::new(),
            bda_dedup: HashMap::new(),
            unique_plane_uploads: 0,
        }
    }

    fn bind_source_ptr(
        &mut self,
        vk: &VulkanBackend,
        ptr: *const c_void,
        len: usize,
        loc: PtrLocation,
        pre_dma: Option<Arc<VulkanImportedDmabuf>>,
        is_plane_weight: bool,
        label: &str,
    ) -> Result<(u32, u32), String> {
        if ptr.is_null() || len == 0 {
            return Ok((0, 0));
        }
        let key = (ptr as usize, len);
        if self.use_bda {
            if let Some(&addr) = self.bda_dedup.get(&key) {
                return Ok((addr as u32, (addr >> 32) as u32));
            }
            let addr = match loc {
                PtrLocation::HipDevice(dp) => {
                    let dma = match pre_dma {
                        Some(d) => d,
                        None => vk.import_hip_device_ptr_fresh(dp as *const c_void, len)?,
                    };
                    let a = dma.device_address();
                    self.owned_dmabufs.push(dma);
                    a
                }
                PtrLocation::Host => {
                    let s = unsafe { std::slice::from_raw_parts(ptr as *const u8, len) };
                    let buf = vk.create_ro_bytes_padded(label, s)?;
                    let a = buf.device_address();
                    self.owned_bufs.push(buf);
                    a
                }
                PtrLocation::Null => return Ok((0, 0)),
            };
            if is_plane_weight {
                self.unique_plane_uploads += 1;
            }
            self.bda_dedup.insert(key, addr);
            Ok((addr as u32, (addr >> 32) as u32))
        } else {
            let dedup_key = (ptr as usize as u64) ^ ((len as u64).rotate_left(17));
            let already = self.bda_dedup.contains_key(&key);
            let res = match loc {
                PtrLocation::HipDevice(dp) => {
                    let dma = match pre_dma {
                        Some(d) => d,
                        None => vk.import_hip_device_ptr_fresh(dp as *const c_void, len)?,
                    };
                    let r = self.slab.as_mut().unwrap().push_gpu_buffer(
                        dedup_key,
                        dma.raw_buffer(),
                        dma.byte_offset(),
                        len as u64,
                    );
                    if !already {
                        self.owned_dmabufs.push(dma);
                    }
                    r
                }
                PtrLocation::Host => {
                    let s = unsafe { std::slice::from_raw_parts(ptr as *const u8, len) };
                    self.slab.as_mut().unwrap().push_host_bytes(dedup_key, s)
                }
                PtrLocation::Null => return Ok((0, 0)),
            };
            if !already {
                if is_plane_weight {
                    self.unique_plane_uploads += 1;
                }
                self.bda_dedup.insert(key, res.0 as u64);
            }
            Ok(res)
        }
    }

    fn bind_owned_bytes(
        &mut self,
        vk: &VulkanBackend,
        bytes: &[u8],
        label: &str,
    ) -> Result<(u32, u32), String> {
        if bytes.is_empty() {
            return Ok((0, 0));
        }
        if self.use_bda {
            let buf = vk.create_ro_bytes_padded(label, bytes)?;
            let addr = buf.device_address();
            self.owned_bufs.push(buf);
            Ok((addr as u32, (addr >> 32) as u32))
        } else {
            Ok(self.slab.as_mut().unwrap().push_host_bytes(0, bytes))
        }
    }

    #[inline]
    fn offset_ref_bytes(&self, base_ref: (u32, u32), byte_offset: usize) -> (u32, u32) {
        if base_ref == (0, 0) || byte_offset == 0 {
            return base_ref;
        }
        if self.use_bda {
            let addr = (base_ref.0 as u64) | ((base_ref.1 as u64) << 32);
            let shifted = addr.wrapping_add(byte_offset as u64);
            (shifted as u32, (shifted >> 32) as u32)
        } else {
            // Word-addressed slab offset (`byte_offset` is a multiple of 4 for row_offset % 16 == 0).
            (base_ref.0.wrapping_add((byte_offset / 4) as u32), base_ref.1)
        }
    }

    fn finalize_slab(self, vk: &VulkanBackend, label: &str) -> Result<
        (
            Option<VulkanDeviceBuffer>,
            Vec<VulkanDeviceBuffer>,
            Vec<Arc<VulkanImportedDmabuf>>,
            usize,
        ),
        String,
    > {
        let slab_buf = if let Some(builder) = self.slab {
            Some(builder.finalize(vk, label)?)
        } else {
            None
        };
        Ok((
            slab_buf,
            self.owned_bufs,
            self.owned_dmabufs,
            self.unique_plane_uploads,
        ))
    }
}

#[inline]
pub(crate) fn combine_vulkan_moe_families(
    a: VulkanMoeFamily,
    b: VulkanMoeFamily,
) -> VulkanMoeFamily {
    if a == b {
        return a;
    }
    if matches!(a, VulkanMoeFamily::Fp32U128 | VulkanMoeFamily::StrictU128)
        || matches!(b, VulkanMoeFamily::Fp32U128 | VulkanMoeFamily::StrictU128)
    {
        return VulkanMoeFamily::StrictU128;
    }
    VulkanMoeFamily::StrictI64
}

#[inline]
pub(crate) fn vulkan_moe_family_id(fam: VulkanMoeFamily) -> u32 {
    match fam {
        VulkanMoeFamily::Bf16Fast => 0,
        VulkanMoeFamily::Fp16Fast => 1,
        VulkanMoeFamily::IntQuant => 2,
        VulkanMoeFamily::StrictI64 => 3,
        VulkanMoeFamily::Fp32U128 => 4,
        VulkanMoeFamily::StrictU128 => 5,
    }
}

/// Select the canonical `VulkanMoeFamily` for an uncompressed raw-passthrough MoE projection
/// (`Fp32U128`/`StrictU128` strictly for `FP32`/`FP64` weights via `RuntimeIntPrecisionTier::uses_bfp24`,
/// `StrictI64` for strict `BF16`/`FP16`, `Bf16Fast`/`Fp16Fast` for unscaled `BF16`/`FP16`, and
/// `IntQuant` for `NVFP4`/`FP8`/`INT8`/`INT4` and companion-scaled quantized weights).
///
/// Used by: `Lsi4Runtime::bind_vulkan_moe_proj_template` and `crate::runtime::model_runner::load_native_raw_vk_moe`.
/// Calls: `crate::common::gpu_abi_layout::RuntimeIntPrecisionTier::select`.
#[inline]
pub(crate) fn select_raw_vulkan_moe_family(
    d: u8,
    eff_is_strict: bool,
    has_companion: bool,
) -> VulkanMoeFamily {
    if d == LSI4_DTYPE_F64 {
        VulkanMoeFamily::StrictU128
    } else if d == LSI4_DTYPE_F32
        || crate::common::gpu_abi_layout::RuntimeIntPrecisionTier::select(d, d).uses_bfp24()
    {
        VulkanMoeFamily::Fp32U128
    } else if eff_is_strict && matches!(d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16) {
        VulkanMoeFamily::StrictI64
    } else if d == LSI4_DTYPE_BF16 && !has_companion {
        VulkanMoeFamily::Bf16Fast
    } else if d == LSI4_DTYPE_F16 && !has_companion {
        VulkanMoeFamily::Fp16Fast
    } else {
        VulkanMoeFamily::IntQuant
    }
}

type VulkanMoeBoundProjTemplate = (
    VulkanMoeProjDesc,
    VulkanMoeFamily,
    (u32, u32),
    u8,
    f32,
    bool,
    Option<(Option<Vec<u8>>, u64, u32)>,
);

impl Lsi4Runtime {
    /// Bind a single stacked or single-expert projection into `VulkanMoeProjDesc` template +
    /// resolved `VulkanMoeFamily` using `parse_vulkan_v3_proj_meta` (`0` CPU re-encode, `0` bulk `Plane-A` D2H).
    #[allow(clippy::too_many_arguments)]
    fn bind_vulkan_moe_proj_template(
        &self,
        vk: &VulkanBackend,
        ctx: &mut VulkanMoeBindCtx,
        inp: Lsi4MoeProjInput<'_>,
        m_total_rows: usize,
        k_cols: usize,
        has_up_swiglu: bool,
    ) -> Result<Option<VulkanMoeBoundProjTemplate>, String> {
        let d = inp.desc.native_dtype;
        if m_total_rows == 0 || k_cols == 0 || inp.planes_ptr.is_null() || inp.planes_len == 0 {
            return Ok(None);
        }
        let mut flat_desc = *inp.desc;
        flat_desc.num_experts = 1;
        flat_desc.m_rows = m_total_rows as u32;
        flat_desc.k_cols = k_cols as u32;

        let hip_ref = self.hip.as_ref();
        let aux: ResolvedAux =
            self.resolve_aux_bundle(&flat_desc, inp.aux, inp.mem_flags, ptr::null_mut())?;
        if aux.gptq_k_major {
            return Ok(None);
        }
        let planes_loc = classify_ptr_safe_with_vk(inp.planes_ptr, inp.mem_flags, hip_ref, Some(vk));
        let scale_cfg: u32 = (aux.scale_dtype as u32)
            | ((aux.zero_dtype as u32) << 8)
            | ((aux.scale_mode & 0xFF) << 16)
            | (if aux.gptq_v1_plus_one { 1u32 << 24 } else { 0 });
        let group_size_pk: u32 = if aux.scale_mode == COMP_SCALE_BLOCK2D_INV {
            ((aux.block_k & 0xFFFF) | ((aux.block_n & 0xFFFF) << 16)) as u32
        } else {
            (aux.group_size & 0xFFFF) as u32
        };
        let eff_is_strict = self.effective_is_strict(&flat_desc);
        let has_companion = !aux.scale_ptr.is_null() || !aux.qzeros_ptr.is_null();
        // Combine s2 * post_scale once into (ps_sig32, ps_ef) and keep W_S2_BITS = 1.0f so
        // moe_int_* and moe_bf16/fp16/fp32/strict never double-apply s2.
        let (ps_sig32, ps_ef) =
            encode_runtime_int_post_scale_sig32(aux.tensor_scale_s2, aux.post_scale_f32);

        let scale_ref = ctx.bind_source_ptr(
            vk,
            aux.scale_ptr,
            aux.scale_len_bytes,
            aux.scale_loc,
            None,
            false,
            "vk_moe_sc",
        )?;
        let qz_ref = ctx.bind_source_ptr(
            vk,
            aux.qzeros_ptr,
            aux.qzeros_len_bytes,
            aux.qzeros_loc,
            None,
            false,
            "vk_moe_qz",
        )?;
        let ext_bias_ref = if !aux.bias_ptr.is_null() && aux.bias_len_bytes > 0 {
            ctx.bind_source_ptr(
                vk,
                aux.bias_ptr,
                aux.bias_len_bytes,
                aux.bias_loc,
                None,
                false,
                "vk_moe_bias",
            )?
        } else {
            (0, 0)
        };

        // 1. Direct T7 Passthrough (raw unmodified weights, 0 bulk D2H on HipDevice).
        if let Some((raw_ptr, raw_len, raw_loc)) = self.try_unwrap_direct_passthrough(
            &flat_desc,
            inp.planes_ptr,
            inp.planes_len,
            planes_loc,
            aux.gptq_k_major,
            hip_ref,
            ptr::null_mut(),
        )? {
            let planes_ref =
                ctx.bind_source_ptr(vk, raw_ptr, raw_len, raw_loc, None, true, "vk_moe_raw_w")?;
            let gi_ref = ctx.bind_source_ptr(
                vk,
                aux.g_idx_ptr,
                aux.g_idx_len_bytes,
                aux.g_idx_loc,
                None,
                false,
                "vk_moe_gi",
            )?;
            let fam = select_raw_vulkan_moe_family(d, eff_is_strict, has_companion);
            let bias_dt = if ext_bias_ref != (0, 0) {
                aux.bias_dtype
            } else {
                0
            };
            let mut aux_flags = VK_MOE_AUX_PASSTHROUGH;
            if scale_ref != (0, 0) {
                aux_flags |= VK_MOE_AUX_SCALE;
            }
            if qz_ref != (0, 0) {
                aux_flags |= VK_MOE_AUX_QZEROS;
            }
            if gi_ref != (0, 0) {
                aux_flags |= VK_MOE_AUX_G_IDX;
            }
            if ext_bias_ref != (0, 0) && bias_dt != 0 {
                aux_flags |= VK_MOE_AUX_BIAS;
            }
            if eff_is_strict {
                aux_flags |= VK_MOE_AUX_STRICT;
            }
            let mut desc_w = VulkanMoeProjDesc::default();
            desc_w.set_ref(VK_MOE_W_PLANES_LO, planes_ref.0, planes_ref.1);
            desc_w.set_ref(VK_MOE_W_SCALE_LO, scale_ref.0, scale_ref.1);
            desc_w.set_ref(VK_MOE_W_QZEROS_LO, qz_ref.0, qz_ref.1);
            desc_w.set_ref(VK_MOE_W_G_IDX_LO, gi_ref.0, gi_ref.1);
            desc_w.set_ref(VK_MOE_W_BIAS_LO, ext_bias_ref.0, ext_bias_ref.1);
            desc_w.words[VK_MOE_W_M_TOTAL_ROWS] = m_total_rows as u32;
            desc_w.words[VK_MOE_W_K_COLS] = k_cols as u32;
            desc_w.words[VK_MOE_W_PS_SIG32] = ps_sig32;
            desc_w.words[VK_MOE_W_PS_EXP_FLAGS] = ps_ef;
            desc_w.words[VK_MOE_W_S2_BITS] = 0x3F80_0000u32;
            desc_w.words[VK_MOE_W_DTYPES_PK] = (d as u32)
                | ((bias_dt as u32) << 8)
                | (vulkan_moe_family_id(fam) << 16)
                | (aux_flags << 24);
            desc_w.words[VK_MOE_W_SCALE_CFG] = scale_cfg;
            desc_w.words[VK_MOE_W_GROUP_SIZE_PK] = group_size_pk;
            desc_w.words[VK_MOE_W_SCALE_COLS] = aux.scale_cols as u32;
            desc_w.words[VK_MOE_W_PLANES_BYTES] = raw_len as u32;
            desc_w.words[VK_MOE_W_PROJ_FLAGS] = VK_MOE_PROJ_FLAG_ACTIVE
                | VK_MOE_PROJ_FLAG_IS_PASSTHROUGH
                | if has_up_swiglu {
                    VK_MOE_PROJ_FLAG_HAS_UP_SWIGLU
                } else {
                    0
                };
            return Ok(Some((
                desc_w,
                fam,
                ext_bias_ref,
                bias_dt,
                1.0f32,
                false,
                None,
            )));
        }

        // 2. Version 0.3 swizzled Wave32 tile / block64 / two-plane ENC_SPLIT3_BF16 / H_64
        // compressed payload (`T0..T6`, single canonical parser -> 0 CPU re-encode, 0 bulk D2H,
        // `LSI4_VK_MC_FLAG_PLANE_B_SPLIT == 0`).
        let Some(parsed) = self.parse_vulkan_v3_proj_meta(
            &flat_desc,
            m_total_rows,
            k_cols,
            inp.planes_ptr,
            inp.planes_len,
            planes_loc,
            &aux,
            vk,
        )?
        else {
            return Ok(None);
        };

        let planes_ref = ctx.bind_source_ptr(
            vk,
            inp.planes_ptr,
            inp.planes_len,
            planes_loc,
            parsed.planes_dmabuf,
            true,
            "vk_moe_v3_w",
        )?;
        let mc_ref = ctx.bind_owned_bytes(
            vk,
            bytemuck::cast_slice(&parsed.mc_words),
            "vk_moe_mc",
        )?;
        let tdir_ref = if let Some(ref td) = parsed.tile_dir_words {
            ctx.bind_owned_bytes(vk, bytemuck::cast_slice(td), "vk_moe_tdir")?
        } else {
            (0, 0)
        };
        let (csr_ro_ref, csr_ck_ref, csr_cv_ref) = if let (Some(ref ro), Some(ref ck), Some(ref cv)) =
            (&parsed.csr_ro, &parsed.csr_col, &parsed.csr_val)
        {
            (
                ctx.bind_owned_bytes(vk, bytemuck::cast_slice(ro), "vk_moe_csr_ro")?,
                ctx.bind_owned_bytes(vk, bytemuck::cast_slice(ck), "vk_moe_csr_ck")?,
                ctx.bind_owned_bytes(vk, bytemuck::cast_slice(cv), "vk_moe_csr_cv")?,
            )
        } else {
            ((0, 0), (0, 0), (0, 0))
        };
        let gi_ref = if let Some(ref gb) = parsed.gidx_bytes {
            ctx.bind_owned_bytes(vk, gb, "vk_moe_gidx")?
        } else {
            (0, 0)
        };
        let (bias_ref, bias_dt) = if ext_bias_ref != (0, 0) && aux.bias_dtype != 0 {
            (ext_bias_ref, aux.bias_dtype)
        } else if let Some((ref bvec, bdt)) = parsed.embedded_bias {
            (ctx.bind_owned_bytes(vk, bvec, "vk_moe_emb_bias")?, bdt)
        } else {
            ((0, 0), 0)
        };

        let uses_u128_tier = matches!(d, LSI4_DTYPE_F32 | LSI4_DTYPE_F64)
            || crate::common::gpu_abi_layout::RuntimeIntPrecisionTier::select(d, d).uses_bfp24();
        let fam = if uses_u128_tier {
            if d == LSI4_DTYPE_F64
                || parsed.has_block64_a
                || parsed.has_plane_b
                || parsed.any_h64
                || parsed.has_h64_csr
            {
                VulkanMoeFamily::StrictU128
            } else {
                VulkanMoeFamily::Fp32U128
            }
        } else if parsed.has_block64_a || parsed.has_plane_b || parsed.has_h64_csr {
            VulkanMoeFamily::StrictI64
        } else if eff_is_strict
            && (matches!(d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16) || parsed.any_h64)
        {
            VulkanMoeFamily::StrictI64
        } else if parsed.all_bf16_fast {
            VulkanMoeFamily::Bf16Fast
        } else if parsed.all_fp16_fast {
            VulkanMoeFamily::Fp16Fast
        } else if parsed.all_swiz_int_unpack {
            VulkanMoeFamily::IntQuant
        } else {
            VulkanMoeFamily::StrictI64
        };

        let mut aux_flags = 0u32;
        if tdir_ref != (0, 0) {
            aux_flags |= VK_MOE_AUX_TILE_DIR;
        }
        if scale_ref != (0, 0) {
            aux_flags |= VK_MOE_AUX_SCALE;
        }
        if qz_ref != (0, 0) {
            aux_flags |= VK_MOE_AUX_QZEROS;
        }
        if gi_ref != (0, 0) {
            aux_flags |= VK_MOE_AUX_G_IDX;
        }
        if csr_ro_ref != (0, 0) {
            aux_flags |= VK_MOE_AUX_CSR;
        }
        if bias_ref != (0, 0) && bias_dt != 0 {
            aux_flags |= VK_MOE_AUX_BIAS;
        }
        if eff_is_strict {
            aux_flags |= VK_MOE_AUX_STRICT;
        }

        let mut desc_w = VulkanMoeProjDesc::default();
        desc_w.set_ref(VK_MOE_W_PLANES_LO, planes_ref.0, planes_ref.1);
        desc_w.set_ref(VK_MOE_W_MC_PLAN_LO, mc_ref.0, mc_ref.1);
        desc_w.set_ref(VK_MOE_W_TILE_DIR_LO, tdir_ref.0, tdir_ref.1);
        desc_w.set_ref(VK_MOE_W_SCALE_LO, scale_ref.0, scale_ref.1);
        desc_w.set_ref(VK_MOE_W_QZEROS_LO, qz_ref.0, qz_ref.1);
        desc_w.set_ref(VK_MOE_W_G_IDX_LO, gi_ref.0, gi_ref.1);
        desc_w.set_ref(VK_MOE_W_CSR_RO_LO, csr_ro_ref.0, csr_ro_ref.1);
        desc_w.set_ref(VK_MOE_W_CSR_CK_LO, csr_ck_ref.0, csr_ck_ref.1);
        desc_w.set_ref(VK_MOE_W_CSR_CV_LO, csr_cv_ref.0, csr_cv_ref.1);
        desc_w.set_ref(VK_MOE_W_BIAS_LO, bias_ref.0, bias_ref.1);
        desc_w.words[VK_MOE_W_M_TOTAL_ROWS] = m_total_rows as u32;
        desc_w.words[VK_MOE_W_K_COLS] = k_cols as u32;
        desc_w.words[VK_MOE_W_PS_SIG32] = ps_sig32;
        desc_w.words[VK_MOE_W_PS_EXP_FLAGS] = ps_ef;
        desc_w.words[VK_MOE_W_S2_BITS] = 0x3F80_0000u32;
        desc_w.words[VK_MOE_W_DTYPES_PK] = (d as u32)
            | ((bias_dt as u32) << 8)
            | (vulkan_moe_family_id(fam) << 16)
            | (aux_flags << 24);
        desc_w.words[VK_MOE_W_SCALE_CFG] = parsed.scale_cfg;
        desc_w.words[VK_MOE_W_GROUP_SIZE_PK] = parsed.group_size_pk;
        desc_w.words[VK_MOE_W_SCALE_COLS] = aux.scale_cols as u32;
        desc_w.words[VK_MOE_W_PLANES_BYTES] = parsed.planes_byte_len as u32;
        desc_w.words[VK_MOE_W_PROJ_FLAGS] = VK_MOE_PROJ_FLAG_ACTIVE
            | if has_up_swiglu {
                VK_MOE_PROJ_FLAG_HAS_UP_SWIGLU
            } else {
                0
            };

        let uni_fast = !parsed.any_h64
            && parsed.tile_dir_words.is_none()
            && csr_ro_ref == (0, 0)
            && parsed.mc_words.len() >= MC_PLAN_HEADER_WORDS + MC_BUCKET_STRIDE_WORDS
            && parsed.mc_words[MC_WORD_NUM_BUCKETS] == 1
            && {
                let cfg4 = parsed.mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_SUBFMT_CFG];
                let subfmt = (cfg4 & 0xFF) as u8;
                let scf = ((cfg4 >> 8) & 0xFF) as u8;
                scf == TILE_SCALE_EXP8_16
                    && ((fam == VulkanMoeFamily::Bf16Fast
                        && subfmt == TILE_SUBFMT_PRELIM1_BF16_11B)
                        || (fam == VulkanMoeFamily::Fp16Fast
                            && subfmt == TILE_SUBFMT_PRELIM1_FP16_14B))
            };
        let h64_spec = if fam == VulkanMoeFamily::IntQuant && parsed.any_h64 {
            Some((parsed.sign_mask_bytes, parsed.sign_seed_u64, parsed.transform_kind))
        } else {
            None
        };

        Ok(Some((
            desc_w,
            fam,
            bias_ref,
            bias_dt,
            1.0f32,
            uni_fast,
            h64_spec,
        )))
    }

    fn try_build_vulkan_moe_grouped_plan(
        &self,
        vk: &VulkanBackend,
        inp: Lsi4MoeProjInput<'_>,
        num_experts: usize,
        m_rows: usize,
        k_cols: usize,
    ) -> Result<Option<VulkanMoeGroupedPlan>, String> {
        if num_experts > 1 && (m_rows % 16) != 0 {
            return Ok(None);
        }
        let mut ctx = VulkanMoeBindCtx::new(vk.profile().use_bda);
        let m_total = num_experts * m_rows;
        let Some((tmpl, family, base_bias_ref, bias_dt, _, down_uni_fast, h64_spec)) =
            self.bind_vulkan_moe_proj_template(vk, &mut ctx, inp, m_total, k_cols, false)?
        else {
            return Ok(None);
        };
        let bias_eb = if bias_dt != 0 {
            dtype_byte_len(bias_dt, 1)
        } else {
            0
        };
        let mut entries = vec![VulkanMoeExpertEntry::default(); num_experts];
        for (eid, entry) in entries.iter_mut().enumerate() {
            let mut p = tmpl;
            let row_off = eid * m_rows;
            p.words[VK_MOE_W_ROW_OFFSET] = row_off as u32;
            if base_bias_ref != (0, 0) && bias_eb > 0 {
                let bref = ctx.offset_ref_bytes(base_bias_ref, row_off * bias_eb);
                p.set_ref(VK_MOE_W_BIAS_LO, bref.0, bref.1);
            }
            entry.projs[2] = p;
        }
        let act_h64_cfg = if family == VulkanMoeFamily::IntQuant {
            VulkanMoeH64Cfg::from_spec(vk, h64_spec, "vk_moe_grp_sm")?
        } else {
            None
        };
        let (slab_buf, owned_bufs, owned_dmabufs, _) =
            ctx.finalize_slab(vk, "vk_moe_grouped_slab")?;
        let expert_table_buf =
            vk.create_ro_bytes_padded("vk_moe_grouped_tab", bytemuck::cast_slice(&entries))?;
        let exec_ring = vk.create_command_graph_ring(8)?;
        let scratch = VulkanMoeScratch::new(vk)?;
        Ok(Some(VulkanMoeGroupedPlan {
            exec_ring: Mutex::new(exec_ring),
            captured_nodes: Mutex::new(Vec::new()),
            scratch: Mutex::new(scratch),
            expert_table_buf,
            slab_buf,
            act_h64_cfg,
            family,
            down_uni_fast,
            num_experts: num_experts as u32,
            m_rows: m_rows as u32,
            k_cols: k_cols as u32,
            _owned_bufs: owned_bufs,
            _owned_dmabufs: owned_dmabufs,
            _dmabuf_cache_guard: ClearDmabufCacheOnDrop(vk.dmabuf_cache_arc()),
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn try_build_vulkan_moe_experts_plan_stacked(
        &self,
        vk: &VulkanBackend,
        gate: Lsi4MoeProjInput<'_>,
        up: Lsi4MoeProjInput<'_>,
        down: Lsi4MoeProjInput<'_>,
        is_fused_gate_up: bool,
        num_experts: usize,
        inter_dim: usize,
        hidden_dim: usize,
    ) -> Result<Option<VulkanMoeExpertsPlan>, String> {
        if (num_experts > 1 || is_fused_gate_up) && ((inter_dim % 16) != 0 || (hidden_dim % 16) != 0)
        {
            return Ok(None);
        }
        let mut ctx = VulkanMoeBindCtx::new(vk.profile().use_bda);
        let gu_total_rows = if is_fused_gate_up {
            num_experts * 2 * inter_dim
        } else {
            num_experts * inter_dim
        };
        let Some((g_tmpl, g_fam, g_bias_ref, g_bias_dt, _, g_uni_fast, g_h64)) = self
            .bind_vulkan_moe_proj_template(vk, &mut ctx, gate, gu_total_rows, hidden_dim, true)?
        else {
            return Ok(None);
        };
        let (u_tmpl, u_fam, u_bias_ref, u_bias_dt, u_uni_fast, u_h64) = if is_fused_gate_up {
            (
                g_tmpl,
                g_fam,
                g_bias_ref,
                g_bias_dt,
                g_uni_fast,
                g_h64.clone(),
            )
        } else {
            let Some((ut, uf, ub, ubd, _, uuf, uh)) = self.bind_vulkan_moe_proj_template(
                vk,
                &mut ctx,
                up,
                gu_total_rows,
                hidden_dim,
                true,
            )?
            else {
                return Ok(None);
            };
            (ut, uf, ub, ubd, uuf, uh)
        };
        let Some((d_tmpl, d_fam, d_bias_ref, d_bias_dt, down_scale_inv, down_uni_fast, d_h64)) =
            self.bind_vulkan_moe_proj_template(
                vk,
                &mut ctx,
                down,
                num_experts * hidden_dim,
                inter_dim,
                false,
            )?
        else {
            return Ok(None);
        };

        let mut gu_family = combine_vulkan_moe_families(g_fam, u_fam);
        let mut gu_uni_fast = g_uni_fast && u_uni_fast && g_fam == u_fam && gu_family == g_fam;
        let gu_h64_spec = match (g_h64, u_h64) {
            (None, None) => None,
            (Some(s), None) | (None, Some(s)) => Some(s),
            (Some(s0), Some(s1)) if s0 == s1 => Some(s0),
            (Some(_), Some(_)) => {
                if gu_family == VulkanMoeFamily::IntQuant {
                    gu_family = VulkanMoeFamily::StrictI64;
                    gu_uni_fast = false;
                }
                None
            }
        };
        let gu_h64_cfg = if gu_family == VulkanMoeFamily::IntQuant {
            VulkanMoeH64Cfg::from_spec(vk, gu_h64_spec, "vk_moe_gu_sm")?
        } else {
            None
        };
        let down_h64_cfg = if d_fam == VulkanMoeFamily::IntQuant {
            VulkanMoeH64Cfg::from_spec(vk, d_h64, "vk_moe_dn_sm")?
        } else {
            None
        };
        let g_eb = if g_bias_dt != 0 {
            dtype_byte_len(g_bias_dt, 1)
        } else {
            0
        };
        let u_eb = if u_bias_dt != 0 {
            dtype_byte_len(u_bias_dt, 1)
        } else {
            0
        };
        let d_eb = if d_bias_dt != 0 {
            dtype_byte_len(d_bias_dt, 1)
        } else {
            0
        };

        let mut entries = vec![VulkanMoeExpertEntry::default(); num_experts];
        for (eid, entry) in entries.iter_mut().enumerate() {
            let g_ro = if is_fused_gate_up {
                eid * 2 * inter_dim
            } else {
                eid * inter_dim
            };
            let u_ro = if is_fused_gate_up {
                eid * 2 * inter_dim + inter_dim
            } else {
                eid * inter_dim
            };
            let d_ro = eid * hidden_dim;

            let mut gp = g_tmpl;
            gp.words[VK_MOE_W_ROW_OFFSET] = g_ro as u32;
            if g_bias_ref != (0, 0) && g_eb > 0 {
                let bref = ctx.offset_ref_bytes(g_bias_ref, g_ro * g_eb);
                gp.set_ref(VK_MOE_W_BIAS_LO, bref.0, bref.1);
            }
            let mut up_p = u_tmpl;
            up_p.words[VK_MOE_W_ROW_OFFSET] = u_ro as u32;
            if u_bias_ref != (0, 0) && u_eb > 0 {
                let bref = ctx.offset_ref_bytes(u_bias_ref, u_ro * u_eb);
                up_p.set_ref(VK_MOE_W_BIAS_LO, bref.0, bref.1);
            }
            let mut dp = d_tmpl;
            dp.words[VK_MOE_W_ROW_OFFSET] = d_ro as u32;
            if d_bias_ref != (0, 0) && d_eb > 0 {
                let bref = ctx.offset_ref_bytes(d_bias_ref, d_ro * d_eb);
                dp.set_ref(VK_MOE_W_BIAS_LO, bref.0, bref.1);
            }
            entry.projs = [gp, up_p, dp];
        }

        let (slab_buf, owned_bufs, owned_dmabufs, unique_plane_uploads) =
            ctx.finalize_slab(vk, "vk_moe_stacked_slab")?;
        let expert_table_buf =
            vk.create_ro_bytes_padded("vk_moe_stacked_tab", bytemuck::cast_slice(&entries))?;
        let exec_ring = vk.create_command_graph_ring(8)?;
        let scratch = VulkanMoeScratch::new(vk)?;
        Ok(Some(VulkanMoeExpertsPlan {
            exec_ring: Mutex::new(exec_ring),
            captured_nodes: Mutex::new(Vec::new()),
            scratch: Mutex::new(scratch),
            expert_table_buf,
            slab_buf,
            gu_h64_cfg,
            down_h64_cfg,
            gu_family,
            down_family: d_fam,
            gu_uni_fast,
            down_uni_fast,
            num_experts: num_experts as u32,
            inter_dim: inter_dim as u32,
            hidden_dim: hidden_dim as u32,
            down_input_scale_inv: down_scale_inv,
            unique_plane_uploads,
            _owned_bufs: owned_bufs,
            _owned_dmabufs: owned_dmabufs,
            _dmabuf_cache_guard: ClearDmabufCacheOnDrop(vk.dmabuf_cache_arc()),
        }))
    }

    fn try_build_vulkan_moe_experts_plan_per_expert(
        &self,
        vk: &VulkanBackend,
        experts: &[Lsi4MoeExpertTriplet<'_>],
        inter_dim: usize,
        hidden_dim: usize,
    ) -> Result<Option<VulkanMoeExpertsPlan>, String> {
        let num_experts = experts.len();
        let mut ctx = VulkanMoeBindCtx::new(vk.profile().use_bda);
        let mut entries = Vec::with_capacity(num_experts);
        let mut gu_family_opt: Option<VulkanMoeFamily> = None;
        let mut down_family_opt: Option<VulkanMoeFamily> = None;
        let mut gu_uni_fast = !experts.is_empty();
        let mut down_uni_fast = !experts.is_empty();
        let mut gu_h64_spec: Option<(Option<Vec<u8>>, u64, u32)> = None;
        let mut gu_h64_conflict = false;
        let mut down_h64_spec: Option<(Option<Vec<u8>>, u64, u32)> = None;
        let mut down_h64_conflict = false;
        let mut down_scale_inv = 1.0f32;
        let merge_h64_spec = |slot: &mut Option<(Option<Vec<u8>>, u64, u32)>,
                              conflict: &mut bool,
                              next: Option<(Option<Vec<u8>>, u64, u32)>| {
            if let Some(s) = next {
                if let Some(ref prev) = *slot {
                    if prev != &s {
                        *conflict = true;
                    }
                } else {
                    *slot = Some(s);
                }
            }
        };

        for (eid, e) in experts.iter().enumerate() {
            let Some((gp, gf, _, _, _, guf, gh)) = self.bind_vulkan_moe_proj_template(
                vk,
                &mut ctx,
                e.gate,
                inter_dim,
                hidden_dim,
                true,
            )?
            else {
                return Ok(None);
            };
            let Some((up_p, uf, _, _, _, uuf, uh)) = self.bind_vulkan_moe_proj_template(
                vk,
                &mut ctx,
                e.up,
                inter_dim,
                hidden_dim,
                true,
            )?
            else {
                return Ok(None);
            };
            let Some((dp, df, _, _, dsi, duf, dh)) = self.bind_vulkan_moe_proj_template(
                vk,
                &mut ctx,
                e.down,
                hidden_dim,
                inter_dim,
                false,
            )?
            else {
                return Ok(None);
            };
            if eid == 0 {
                down_scale_inv = dsi;
            }
            merge_h64_spec(&mut gu_h64_spec, &mut gu_h64_conflict, gh);
            merge_h64_spec(&mut gu_h64_spec, &mut gu_h64_conflict, uh);
            merge_h64_spec(&mut down_h64_spec, &mut down_h64_conflict, dh);
            let gu_f = combine_vulkan_moe_families(gf, uf);
            gu_family_opt = Some(match gu_family_opt {
                Some(prev) => combine_vulkan_moe_families(prev, gu_f),
                None => gu_f,
            });
            down_family_opt = Some(match down_family_opt {
                Some(prev) => combine_vulkan_moe_families(prev, df),
                None => df,
            });
            gu_uni_fast &= guf && uuf && gf == uf && gu_family_opt == Some(gf);
            down_uni_fast &= duf && down_family_opt == Some(df);
            entries.push(VulkanMoeExpertEntry {
                projs: [gp, up_p, dp],
            });
        }

        let mut gu_family = gu_family_opt.unwrap_or(VulkanMoeFamily::IntQuant);
        if gu_family == VulkanMoeFamily::IntQuant && gu_h64_conflict {
            gu_family = VulkanMoeFamily::StrictI64;
            gu_uni_fast = false;
        }
        let mut down_family = down_family_opt.unwrap_or(VulkanMoeFamily::IntQuant);
        if down_family == VulkanMoeFamily::IntQuant && down_h64_conflict {
            down_family = VulkanMoeFamily::StrictI64;
            down_uni_fast = false;
        }
        let gu_h64_cfg = if gu_family == VulkanMoeFamily::IntQuant {
            VulkanMoeH64Cfg::from_spec(vk, gu_h64_spec, "vk_moe_pe_gu_sm")?
        } else {
            None
        };
        let down_h64_cfg = if down_family == VulkanMoeFamily::IntQuant {
            VulkanMoeH64Cfg::from_spec(vk, down_h64_spec, "vk_moe_pe_dn_sm")?
        } else {
            None
        };

        let (slab_buf, owned_bufs, owned_dmabufs, unique_plane_uploads) =
            ctx.finalize_slab(vk, "vk_moe_perexp_slab")?;
        let expert_table_buf =
            vk.create_ro_bytes_padded("vk_moe_perexp_tab", bytemuck::cast_slice(&entries))?;
        let exec_ring = vk.create_command_graph_ring(8)?;
        let scratch = VulkanMoeScratch::new(vk)?;
        Ok(Some(VulkanMoeExpertsPlan {
            exec_ring: Mutex::new(exec_ring),
            captured_nodes: Mutex::new(Vec::new()),
            scratch: Mutex::new(scratch),
            expert_table_buf,
            slab_buf,
            gu_h64_cfg,
            down_h64_cfg,
            gu_family,
            down_family,
            gu_uni_fast,
            down_uni_fast,
            num_experts: num_experts as u32,
            inter_dim: inter_dim as u32,
            hidden_dim: hidden_dim as u32,
            down_input_scale_inv: down_scale_inv,
            unique_plane_uploads,
            _owned_bufs: owned_bufs,
            _owned_dmabufs: owned_dmabufs,
            _dmabuf_cache_guard: ClearDmabufCacheOnDrop(vk.dmabuf_cache_arc()),
        }))
    }

    /// Execute a pre-bound `VulkanMoeGroupedPlan` over either zero-copy DMA-BUF
    /// `PtrLocation::HipDevice` pointers (`0` caller-thread waits, `hipGraphLaunch` capture safe)
    /// or host pointers.
    #[allow(clippy::too_many_arguments)]
    fn exec_vulkan_moe_grouped_plan(
        &self,
        vk: &VulkanBackend,
        vkp: &VulkanMoeGroupedPlan,
        x_ptr: *const c_void,
        expert_ids_ptr: *const c_void,
        expert_weights_ptr: *const c_void,
        y_ptr: *mut c_void,
        act_d: u8,
        out_d: u8,
        n_tokens: u32,
        top_k: u32,
        mem_flags: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let hip_ref = self.hip.as_ref();
        let x_loc = classify_ptr_safe_with_vk(x_ptr, mem_flags, hip_ref, Some(vk));
        let eids_loc = classify_ptr_safe_with_vk(expert_ids_ptr, mem_flags, hip_ref, Some(vk));
        let ew_loc = if expert_weights_ptr.is_null() {
            PtrLocation::Null
        } else {
            classify_ptr_safe_with_vk(expert_weights_ptr, mem_flags, hip_ref, Some(vk))
        };
        let y_loc = classify_ptr_safe_with_vk(y_ptr, mem_flags, hip_ref, Some(vk));

        let n = n_tokens as usize;
        let tk = top_k as usize;
        let x_bytes = dtype_byte_len(act_d, n * vkp.k_cols as usize);
        let eids_bytes = n * tk * 4;
        let ew_bytes = n * tk * 4;
        let y_bytes = dtype_byte_len(out_d, n * vkp.m_rows as usize);

        let torch_stage_rne = (mem_flags & LSI4_MEM_FLAG_MOE_TORCH_STAGE_RNE) != 0;
        let out_dtype_flags = (out_d as u32)
            | if torch_stage_rne {
                VK_MOE_DTYPE_TORCH_STAGE_RNE
            } else {
                0
            }
            | if n_tokens == 1 {
                VK_MOE_DTYPE_TORCH_N1
            } else {
                0
            };
        let use_n1 = n_tokens <= 4;

        // Zero-copy DMA-BUF path when all active pointers are HipDevice (`0` host blocking waits!).
        let all_hip = matches!(x_loc, PtrLocation::HipDevice(_))
            && matches!(eids_loc, PtrLocation::HipDevice(_))
            && matches!(y_loc, PtrLocation::HipDevice(_))
            && (expert_weights_ptr.is_null() || matches!(ew_loc, PtrLocation::HipDevice(_)));
        if all_hip {
            if let (PtrLocation::HipDevice(xp), PtrLocation::HipDevice(ep), PtrLocation::HipDevice(yp)) =
                (x_loc, eids_loc, y_loc)
            {
                let x_dma = vk.import_hip_device_ptr(xp as *const c_void, x_bytes)?;
                let e_dma = vk.import_hip_device_ptr(ep as *const c_void, eids_bytes)?;
                let y_dma = vk.import_hip_device_ptr(yp as *const c_void, y_bytes)?;
                let ew_dma = match ew_loc {
                    PtrLocation::HipDevice(wp) => {
                        Some(vk.import_hip_device_ptr(wp as *const c_void, ew_bytes)?)
                    }
                    _ => None,
                };
                let mut retained = vec![Arc::clone(&x_dma), Arc::clone(&e_dma), Arc::clone(&y_dma)];
                if let Some(ref w) = ew_dma {
                    retained.push(Arc::clone(w));
                }
                if vk.hip_stream_is_capturing(hip_stream) {
                    let mut graph = vk.create_reusable_graph()?;
                    graph.begin(true)?;
                    vkp.record_into_graph(
                        vk,
                        &mut graph,
                        VulkanBackend::dmabuf_binding(&x_dma),
                        VulkanBackend::dmabuf_binding(&e_dma),
                        ew_dma.as_ref().map(|d| VulkanBackend::dmabuf_binding(d)),
                        VulkanBackend::dmabuf_binding(&y_dma),
                        act_d,
                        out_dtype_flags,
                        n_tokens,
                        top_k,
                        use_n1,
                        false,
                    )?;
                    graph.cmd_barrier_compute_rw();
                    graph.end()?;
                    let node = vk.enqueue_captured_graph_on_hip_stream(graph, retained, hip_stream)?;
                    vkp.captured_nodes.lock().unwrap().push(node);
                    return Ok(());
                }
                let mut ring = vkp.exec_ring.lock().unwrap();
                let pending = ring.pending_handle();
                let slot = ring.acquire_slot()?;
                slot.graph.begin(false)?;
                vkp.record_into_graph(
                    vk,
                    &mut slot.graph,
                    VulkanBackend::dmabuf_binding(&x_dma),
                    VulkanBackend::dmabuf_binding(&e_dma),
                    ew_dma.as_ref().map(|d| VulkanBackend::dmabuf_binding(d)),
                    VulkanBackend::dmabuf_binding(&y_dma),
                    act_d,
                    out_dtype_flags,
                    n_tokens,
                    top_k,
                    use_n1,
                    false,
                )?;
                slot.graph.cmd_barrier_compute_rw();
                slot.graph.end()?;
                vk.submit_slot_with_hip_stream(slot, &pending, retained, hip_stream)?;
                return Ok(());
            }
        }

        // Host / mixed staging path through the exact same compiled Vulkan shaders.
        let x_h = read_ptr_to_host_with_vk(x_ptr, x_bytes, x_loc, hip_ref, Some(vk), hip_stream)?;
        let e_h = read_ptr_to_host_with_vk(
            expert_ids_ptr,
            eids_bytes,
            eids_loc,
            hip_ref,
            Some(vk),
            hip_stream,
        )?;
        let ew_buf = if !expert_weights_ptr.is_null() {
            let w_h = read_ptr_to_host_with_vk(
                expert_weights_ptr,
                ew_bytes,
                ew_loc,
                hip_ref,
                Some(vk),
                hip_stream,
            )?;
            Some(vk.create_ro_bytes_padded("vk_moe_ew", &w_h)?)
        } else {
            None
        };
        let x_buf = vk.create_ro_bytes_padded("vk_moe_x", &x_h)?;
        let e_buf = vk.create_ro_bytes_padded("vk_moe_eids", &e_h)?;
        let y_buf = vk.create_rw_zero_buf("vk_moe_y", y_bytes.max(16))?;
        {
            let mut ring = vkp.exec_ring.lock().unwrap();
            let slot = ring.acquire_slot()?;
            slot.graph.begin(false)?;
            vkp.record_into_graph(
                vk,
                &mut slot.graph,
                VulkanBackend::buf_binding(&x_buf),
                VulkanBackend::buf_binding(&e_buf),
                ew_buf.as_ref().map(VulkanBackend::buf_binding),
                VulkanBackend::buf_binding(&y_buf),
                act_d,
                out_dtype_flags,
                n_tokens,
                top_k,
                use_n1,
                false,
            )?;
            slot.graph.cmd_barrier_compute_rw();
            slot.graph.end()?;
            let val = vk.submit_graph_and_wait(&slot.graph)?;
            slot.mark_submitted(val, Vec::new());
        }
        let mut y_h = vec![0u8; y_bytes];
        vk.readback_into(&y_buf, &mut y_h)?;
        write_host_to_ptr_with_vk(y_ptr, &y_h, y_loc, hip_ref, Some(vk), hip_stream)
    }

    /// Execute a pre-bound 4-launch `VulkanMoeExpertsPlan` (`Launch 1 -> Launch 2 -> Launch 3 ->
    /// Launch 4`) over either zero-copy DMA-BUF `PtrLocation::HipDevice` pointers (`0` caller-thread
    /// waits, `hipGraphLaunch` capture safe) or host pointers.
    #[allow(clippy::too_many_arguments)]
    fn exec_vulkan_moe_experts_plan(
        &self,
        vk: &VulkanBackend,
        vkp: &VulkanMoeExpertsPlan,
        x_ptr: *const c_void,
        expert_ids_ptr: *const c_void,
        expert_weights_ptr: *const c_void,
        y_ptr: *mut c_void,
        act_d: u8,
        inter_d: u8,
        out_d: u8,
        n_tokens: u32,
        top_k: u32,
        mem_flags: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let hip_ref = self.hip.as_ref();
        let x_loc = classify_ptr_safe_with_vk(x_ptr, mem_flags, hip_ref, Some(vk));
        let eids_loc = classify_ptr_safe_with_vk(expert_ids_ptr, mem_flags, hip_ref, Some(vk));
        let ew_loc = if expert_weights_ptr.is_null() {
            PtrLocation::Null
        } else {
            classify_ptr_safe_with_vk(expert_weights_ptr, mem_flags, hip_ref, Some(vk))
        };
        let y_loc = classify_ptr_safe_with_vk(y_ptr, mem_flags, hip_ref, Some(vk));

        let n = n_tokens as usize;
        let tk = top_k as usize;
        let total_routes = n * tk;
        let x_bytes = dtype_byte_len(act_d, n * vkp.hidden_dim as usize);
        let eids_bytes = total_routes * 4;
        let ew_bytes = total_routes * 4;
        let y_bytes = dtype_byte_len(out_d, n * vkp.hidden_dim as usize);

        let torch_stage_rne = (mem_flags & LSI4_MEM_FLAG_MOE_TORCH_STAGE_RNE) != 0;

        // Zero-copy DMA-BUF path when all active pointers are HipDevice (`0` caller-thread waits!).
        let all_hip = matches!(x_loc, PtrLocation::HipDevice(_))
            && matches!(eids_loc, PtrLocation::HipDevice(_))
            && matches!(y_loc, PtrLocation::HipDevice(_))
            && (expert_weights_ptr.is_null() || matches!(ew_loc, PtrLocation::HipDevice(_)));
        if all_hip {
            if let (PtrLocation::HipDevice(xp), PtrLocation::HipDevice(ep), PtrLocation::HipDevice(yp)) =
                (x_loc, eids_loc, y_loc)
            {
                let x_dma = vk.import_hip_device_ptr(xp as *const c_void, x_bytes)?;
                let e_dma = vk.import_hip_device_ptr(ep as *const c_void, eids_bytes)?;
                let y_dma = vk.import_hip_device_ptr(yp as *const c_void, y_bytes)?;
                let ew_dma = match ew_loc {
                    PtrLocation::HipDevice(wp) => {
                        Some(vk.import_hip_device_ptr(wp as *const c_void, ew_bytes)?)
                    }
                    _ => None,
                };
                let mut retained = vec![Arc::clone(&x_dma), Arc::clone(&e_dma), Arc::clone(&y_dma)];
                if let Some(ref w) = ew_dma {
                    retained.push(Arc::clone(w));
                }
                if vk.hip_stream_is_capturing(hip_stream) {
                    let mut graph = vk.create_reusable_graph()?;
                    graph.begin(true)?;
                    vkp.record_into_graph(
                        vk,
                        &mut graph,
                        VulkanBackend::dmabuf_binding(&x_dma),
                        VulkanBackend::dmabuf_binding(&e_dma),
                        ew_dma.as_ref().map(|d| VulkanBackend::dmabuf_binding(d)),
                        VulkanBackend::dmabuf_binding(&y_dma),
                        act_d,
                        inter_d,
                        out_d,
                        n_tokens,
                        top_k,
                        torch_stage_rne,
                    )?;
                    graph.cmd_barrier_compute_rw();
                    graph.end()?;
                    let node = vk.enqueue_captured_graph_on_hip_stream(graph, retained, hip_stream)?;
                    vkp.captured_nodes.lock().unwrap().push(node);
                    return Ok(());
                }
                let mut ring = vkp.exec_ring.lock().unwrap();
                let pending = ring.pending_handle();
                let slot = ring.acquire_slot()?;
                slot.graph.begin(false)?;
                vkp.record_into_graph(
                    vk,
                    &mut slot.graph,
                    VulkanBackend::dmabuf_binding(&x_dma),
                    VulkanBackend::dmabuf_binding(&e_dma),
                    ew_dma.as_ref().map(|d| VulkanBackend::dmabuf_binding(d)),
                    VulkanBackend::dmabuf_binding(&y_dma),
                    act_d,
                    inter_d,
                    out_d,
                    n_tokens,
                    top_k,
                    torch_stage_rne,
                )?;
                slot.graph.cmd_barrier_compute_rw();
                slot.graph.end()?;
                vk.submit_slot_with_hip_stream(slot, &pending, retained, hip_stream)?;
                return Ok(());
            }
        }

        // Host / mixed staging path.
        let x_h = read_ptr_to_host_with_vk(x_ptr, x_bytes, x_loc, hip_ref, Some(vk), hip_stream)?;
        let e_h = read_ptr_to_host_with_vk(
            expert_ids_ptr,
            eids_bytes,
            eids_loc,
            hip_ref,
            Some(vk),
            hip_stream,
        )?;
        let ew_buf = if !expert_weights_ptr.is_null() {
            let w_h = read_ptr_to_host_with_vk(
                expert_weights_ptr,
                ew_bytes,
                ew_loc,
                hip_ref,
                Some(vk),
                hip_stream,
            )?;
            Some(vk.create_ro_bytes_padded("vk_moe_ew", &w_h)?)
        } else {
            None
        };
        let x_buf = vk.create_ro_bytes_padded("vk_moe_x", &x_h)?;
        let e_buf = vk.create_ro_bytes_padded("vk_moe_eids", &e_h)?;
        let y_buf = vk.create_rw_zero_buf("vk_moe_y", y_bytes.max(16))?;
        {
            let mut ring = vkp.exec_ring.lock().unwrap();
            let slot = ring.acquire_slot()?;
            slot.graph.begin(false)?;
            vkp.record_into_graph(
                vk,
                &mut slot.graph,
                VulkanBackend::buf_binding(&x_buf),
                VulkanBackend::buf_binding(&e_buf),
                ew_buf.as_ref().map(VulkanBackend::buf_binding),
                VulkanBackend::buf_binding(&y_buf),
                act_d,
                inter_d,
                out_d,
                n_tokens,
                top_k,
                torch_stage_rne,
            )?;
            slot.graph.cmd_barrier_compute_rw();
            slot.graph.end()?;
            let val = vk.submit_graph_and_wait(&slot.graph)?;
            slot.mark_submitted(val, Vec::new());
        }
        let mut y_h = vec![0u8; y_bytes];
        vk.readback_into(&y_buf, &mut y_h)?;
        write_host_to_ptr_with_vk(y_ptr, &y_h, y_loc, hip_ref, Some(vk), hip_stream)
    }
}

// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! `HipBackend` initialization, asynchronous stream/memory transfers, embedded `.hsaco` Matrix-Core
//! kernel launchers, and `GpuVerifyBackend` implementation (`engine/src/backends/hip/kernel_launchers.rs`).
//!
//! Stage 5 of the AMD ROCm Heterogeneous-Compute Interface for Portability (`HIP`) backend pipeline:
//! loads the matching RDNA 4 (`gfx1201`/`gfx1200`) or CDNA 3/4 (`gfx942`/`gfx950`) `.hsaco` module,
//! resolves device function pointers, manages per-stream scratchpads and atomic telemetry counters,
//! launches stream-ordered Matrix-Core / `ExactFunnel` / embedding / epilogue kernels, and implements
//! `crate::backends::traits::GpuVerifyBackend` so all 18 single-shot and paired benchmark wrappers
//! come directly from `backends::traits`.
//!
//! Used by: `crate::backends::hip`, `crate::runtime`, `crate::verification`, and `crate::gpu_hip`.
//! Calls: `crate::backends::hip::{driver_ffi, device_buffer, stream_workspace, hipblaslt_bridge}`,
//! `crate::backends::traits`, `crate::codec`, and `crate::common::dtypes::LSI4_DTYPE_F32`.

use crate::backends::hip::device_buffer::{
    HipBuffer, HipNativeBf16Weights, HipNvfp4Weights, HipFullBf16Weights, HipFunnelPlaneAWeights,
};
use crate::backends::hip::driver_ffi::{
    detect_kfd_gfx_arch, elf_has_func_syms, HipApi, HipBackboneRecorder, HipCapturedGraph,
    HipEvent, HipPointerAttributes, HipPtrKind, FUNNEL_PASS2_N1_MAX_WGS,
    FUNNEL_PASS2_N1_ROWS_PER_WG, FUNNEL_PASS2_N1_WG_THREADS, FUNNEL_PASS3_N1_MAX_GRID_Y,
    HIP_MEMCPY_DEVICE_TO_DEVICE, HIP_MEMCPY_DEVICE_TO_HOST, HIP_MEMCPY_HOST_TO_DEVICE,
    HSACO_GFX1200, HSACO_GFX1201, HSACO_GFX942, HSACO_GFX950, MC_CALL_FAM_DIRECT,
    MC_CALL_FAM_DIRECT_FP32, MC_CALL_FAM_DYADIC, MC_CALL_FAM_DYADIC_FP32, MC_CALL_FAM_MASK,
    MC_CALL_FAM_SPARSE, MC_CALL_FAM_SPARSE_INT8, MC_CALL_FAM_SUB64_COMP, MC_CALL_FAM_SUB64_CSP,
    MC_CALL_FLAG_RAW_MODE, MC_CALL_NONTEMPORAL_WEIGHTS, MC_CALL_SPLITK_U128,
    MC_CALL_WRITE_SPLITK_PART, MOE_BUCKET_SLICE_INPUT_ACTS, MOE_FAM_IDX_DIRECT_FP32,
    MOE_FAM_IDX_DYADIC_FP32, MOE_FAM_IDX_INT_N1_ALL, REQUIRED_CDNA_SYMS,
};
use crate::backends::hip::hipblaslt_bridge::{
    HipBlasLtApi, HipBlasLtState, HIPBLAS_COMPUTE_32F, HIP_R_16BF, HIP_R_16F, HIP_R_32F,
};
use crate::backends::hip::stream_workspace::{
    HipLaunchTiming, HipStreamExecWorkspace, HipWorkspace,
};
use crate::backends::traits::{
    validate_native_bf16_upload_dims, validate_nvfp4_upload_dims, validate_full_bf16_upload_dims,
    validate_funnel_plane_a_upload_dims, BackboneBufSlice, GpuBackboneBackend, GpuLaunchTiming,
    GpuVerifyBackend,
};
use crate::codec::{GpuDequantBuffersBf16, GpuDequantBuffersF32, GpuGemmBuffers};
use crate::common::dtypes::{LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32};
use crate::common::gpu_abi_layout::{
    build_master_lut_16kb, Lsi4Conv3dParams, Lsi4ConvTransposeParams, LSI4_CONV_IM2COL_ROWS_PER_WG,
    LSI4_CONV_IM2COL_TILE_K, LSI4_CONV_TRANSPOSE_TILE_DIM,
};
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Debug)]
struct ResidentWeightRegistry {
    seen_regions: Mutex<HashMap<u64, (usize, usize)>>,
    vram_bytes: AtomicU64,
}

/// Refcounted residency guard keeping a GPU weight region accounted against
/// `HipBackend`'s `62 MiB` non-temporal threshold while its owning plan is alive.
///
/// Used by: `crate::runtime::plan_binder` and `crate::runtime::moe_executor`.
/// Calls: `Mutex::lock`, `HashMap::get_mut`, `HashMap::remove`, and `AtomicU64::fetch_sub`.
#[derive(Debug)]
pub struct ResidentWeightGuard {
    registry: Arc<ResidentWeightRegistry>,
    base_addr: u64,
}

impl Drop for ResidentWeightGuard {
    #[inline]
    fn drop(&mut self) {
        let mut seen = self
            .registry
            .seen_regions
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = seen.get_mut(&self.base_addr) {
            if entry.1 <= 1 {
                let old_len = entry.0 as u64;
                seen.remove(&self.base_addr);
                self.registry
                    .vram_bytes
                    .fetch_sub(old_len, Ordering::Relaxed);
            } else {
                entry.1 -= 1;
            }
        }
    }
}

/// Per-`hipStream_t` reusable Video Random-Access Memory (`VRAM`) scratchpad for the 4-launch
/// RDNA 4 grouped Mixture-of-Experts (`MoE`) pipeline and `hipBLASLt` unpack buffers (`0` per-token
/// `hipMalloc` churn in steady state).
#[derive(Default)]
pub struct HipMoeStreamWorkspace {
    pub d_expert_counts: Option<HipBuffer<u32>>,
    pub d_sorted_routes: Option<HipBuffer<u32>>,
    pub d_worklist: Option<HipBuffer<u8>>,
    pub d_counters: Option<HipBuffer<u32>>,
    pub d_act_nat_tiles: Option<HipBuffer<u32>>,
    pub d_act_h64_tiles: Option<HipBuffer<u32>>,
    pub d_inter_nat_tiles: Option<HipBuffer<u32>>,
    pub d_inter_h64_tiles: Option<HipBuffer<u32>>,
    pub d_gate_sticky: Option<HipBuffer<u8>>,
    pub d_up_sticky: Option<HipBuffer<u8>>,
    pub d_route_sticky: Option<HipBuffer<u8>>,
    pub d_native_f32: Option<HipBuffer<f32>>,
    pub d_native_gate_f32: Option<HipBuffer<f32>>,
    pub d_native_up_f32: Option<HipBuffer<f32>>,
    pub d_native_inter: Option<HipBuffer<u8>>,
    pub d_x_staging: Option<HipBuffer<u8>>,
    pub d_eids_staging: Option<HipBuffer<u8>>,
    pub d_ew_staging: Option<HipBuffer<u8>>,
    pub d_y_staging: Option<HipBuffer<u8>>,
    pub d_dequant_w_f32: Option<HipBuffer<f32>>,
    pub d_dequant_x_f32: Option<HipBuffer<f32>>,
    pub d_dequant_c_tmp: Option<HipBuffer<f32>>,
}

impl HipMoeStreamWorkspace {
    /// Ensure `slot` holds at least `min_elems` elements of `T`, growing monotonically only when needed.
    ///
    /// Used by: `HipBackend::rdna4_dequant_and_hipblaslt_f32` and `Lsi4Runtime::{exec_moe_grouped_plan, exec_moe_experts_plan}`.
    /// Calls: `HipBuffer::alloc_raw`.
    #[inline]
    pub(crate) fn ensure_buf<T: Copy>(
        slot: &mut Option<HipBuffer<T>>,
        api: &Arc<HipApi>,
        min_elems: usize,
    ) -> Result<*mut T, String> {
        let req = min_elems.max(1);
        let need_alloc = match slot {
            Some(ref b) => b.len() < req,
            None => true,
        };
        if need_alloc {
            *slot = None;
            let alloc_elems = req.next_power_of_two().max(64).min(req.saturating_add(req / 2).max(64));
            *slot = Some(HipBuffer::<T>::alloc_raw(api, alloc_elems)?);
        }
        Ok(slot.as_ref().unwrap().ptr as *mut T)
    }
}

/// Primary AMD ROCm/HIP GPU runtime backend owning the dynamically loaded `libamdhip64.so` handle,
/// loaded `.hsaco` module, resolved RDNA 4 / CDNA kernel function pointers, `hipBLASLt` bridge,
/// per-stream execution workspaces, and atomic kernel-launch telemetry counters.
///
/// Exactness: Dispatches architecture-matched 32-lane Wave32 (`gfx1201`/`gfx1200`) or 64-lane Wave64
/// (`gfx942`/`gfx950`) integer Matrix-Core kernels directly onto caller-supplied `hipStream_t` handles.
///
/// Used by: `crate::runtime`, `crate::verification`, `crate::gpu_hip`, and integration tests.
/// Calls: `HipApi`, `HipBuffer`, `HipEvent`, `HipWorkspace`, `HipStreamExecWorkspace`, and `HipBlasLtState`.
pub struct HipBackend {
    pub(crate) api: Arc<HipApi>,
    module: *mut c_void,
    fn_dequant_bf16: *mut c_void,
    fn_dequant_f32: *mut c_void,
    fn_gemm: Option<*mut c_void>,
    fn_cdna_mfma_dense_gemm: Option<*mut c_void>,
    fn_nvfp4_inreg_gemm: Option<*mut c_void>,
    fn_nvfp4_inreg_gemv: Option<*mut c_void>,
    fn_funnel_plane_a_gemm: Option<*mut c_void>,
    fn_full_bf16_gemm: Option<*mut c_void>,
    fn_funnel_gemv: Option<*mut c_void>,
    fn_native_bf16_gemv: Option<*mut c_void>,
    fn_native_bf16_gemm: Option<*mut c_void>,
    fn_h64_act_transform: Option<*mut c_void>,
    fn_csr_patch_gemm: Option<*mut c_void>,
    fn_epilogue_f32_to_out: Option<*mut c_void>,
    fn_embed_gather: Option<*mut c_void>,
    fn_exact_funnel_max_lb: Option<*mut c_void>,
    fn_exact_funnel_mark_surv: Option<*mut c_void>,
    fn_x_l2_norm: Option<*mut c_void>,
    fn_v3_compressed_gemm: Option<*mut c_void>,
    fn_v3_unpack_to_scratch: Option<*mut c_void>,
    fn_h64_quant_act_tiles: Option<*mut c_void>,
    fn_v3_matrix_core_gemm: Option<*mut c_void>,
    fn_v3_raw_mc_gemm: Option<*mut c_void>,
    fn_v3_raw_mc_prefill: Option<*mut c_void>,
    fn_v3_direct_mc_dec: Option<*mut c_void>,
    fn_v3_direct_mc_pre: Option<*mut c_void>,
    fn_v3_direct_fp32_dec: Option<*mut c_void>,
    fn_v3_direct_fp32_pre: Option<*mut c_void>,
    fn_v3_sparse_mc_dec: Option<*mut c_void>,
    fn_v3_sparse_mc_pre: Option<*mut c_void>,
    fn_v3_spi8_mc_dec: Option<*mut c_void>,
    fn_v3_spi8_mc_pre: Option<*mut c_void>,
    fn_v3_comp_mc_dec: Option<*mut c_void>,
    fn_v3_comp_mc_pre: Option<*mut c_void>,
    fn_v3_csp_mc_dec: Option<*mut c_void>,
    fn_v3_csp_mc_pre: Option<*mut c_void>,
    fn_v3_dyadic_mc_pre: Option<*mut c_void>,
    fn_v3_dyadic_fp32_dec: Option<*mut c_void>,
    fn_v3_dyadic_fp32_pre: Option<*mut c_void>,
    fn_rdna4_dyadic_bf16_mc_gemm: Option<*mut c_void>,
    fn_rdna4_dyadic_bf16_mc_pre: Option<*mut c_void>,
    fn_rdna4_dyadic_fp16_mc_gemm: Option<*mut c_void>,
    fn_rdna4_dyadic_fp16_mc_pre: Option<*mut c_void>,
    fn_v3_embed_gather_gpu: Option<*mut c_void>,
    fn_splitk_reduce_epilogue: Option<*mut c_void>,
    fn_splitk_reduce_sticky_epilogue: Option<*mut c_void>,
    fn_splitk_reduce_sticky_fp32_epilogue: Option<*mut c_void>,
    fn_rdna4_funnel_plane_a_mc: Option<*mut c_void>,
    fn_rdna4_funnel_int8_pa_mc: Option<*mut c_void>,
    fn_rdna4_funnel_int8_pa_n1_mc: Option<*mut c_void>,
    fn_exact_funnel_norm_max_mark_n1: Option<*mut c_void>,
    fn_exact_funnel_mark_surv_n1: Option<*mut c_void>,
    fn_rdna4_funnel_pass3_mc: Option<*mut c_void>,
    fn_rdna4_funnel_pass3_fp32_mc: Option<*mut c_void>,
    fn_rdna4_funnel_int8_p3_mc: Option<*mut c_void>,
    fn_rdna4_funnel_int8_p3_fp32_mc: Option<*mut c_void>,
    fn_rdna4_funnel_int8_p3_n1_mc: Option<*mut c_void>,
    fn_rdna4_funnel_int8_p3_n1_fp32_mc: Option<*mut c_void>,
    fn_rdna4_moe_bucket_and_slice_act: Option<*mut c_void>,
    fn_rdna4_moe_gate_up_swiglu_mc: [Option<*mut c_void>; 11],
    fn_rdna4_moe_gate_up_swiglu_fp32_n1_vdot: Option<*mut c_void>,
    fn_rdna4_moe_gate_up_swiglu_int_n1_vdot: Option<*mut c_void>,
    fn_rdna4_moe_swiglu_slice_from_sticky: Option<*mut c_void>,
    fn_rdna4_moe_grouped_down_mc: [Option<*mut c_void>; 11],
    fn_rdna4_moe_grouped_down_fp32_n1_vdot: Option<*mut c_void>,
    fn_rdna4_moe_grouped_down_int_n1_vdot: Option<*mut c_void>,
    fn_rdna4_moe_combine_rne: Option<*mut c_void>,
    fn_rdna4_moe_combine_fp32_rne: Option<*mut c_void>,
    fn_rdna4_dequant_raw_to_f32: Option<*mut c_void>,
    fn_rdna4_dequant_tier_to_f32: Option<*mut c_void>,
    fn_rdna4_fused_gemv: [Option<*mut c_void>; 9],
    fn_rdna4_fused_gemv_n1: [Option<*mut c_void>; 9],
    fn_rdna4_conv3d_im2col_b16: Option<*mut c_void>,
    fn_rdna4_conv3d_im2col_b32: Option<*mut c_void>,
    fn_rdna4_conv_nhwc_to_nchw_b16: Option<*mut c_void>,
    fn_rdna4_conv_nhwc_to_nchw_b32: Option<*mut c_void>,
    fn_rdna4_backbone_rmsnorm: Option<*mut c_void>,
    fn_rdna4_backbone_layernorm: Option<*mut c_void>,
    fn_rdna4_backbone_rope_split_qkv_cache: Option<*mut c_void>,
    fn_rdna4_backbone_rope_gptneox_qkv_cache: Option<*mut c_void>,
    fn_rdna4_backbone_attn_decode_n1_gqa: Option<*mut c_void>,
    fn_rdna4_backbone_attn_batched: Option<*mut c_void>,
    fn_rdna4_backbone_elem_swiglu_mul: Option<*mut c_void>,
    fn_rdna4_backbone_elem_gelu: Option<*mut c_void>,
    fn_rdna4_backbone_elem_residual_and_fusion: Option<*mut c_void>,
    fn_rdna4_backbone_moe_router_or_argmax: Option<*mut c_void>,
    backbone_stream: *mut c_void,
    backbone_dummy_ro_buf: Option<HipBuffer<u8>>,
    force_moe_fp32_wmma_for_test: AtomicBool,
    force_moe_int_wmma_for_test: AtomicBool,
    master_lut_buf: Option<HipBuffer<u8>>,
    resident_weights: Arc<ResidentWeightRegistry>,
    pub(crate) blaslt_state: Mutex<HipBlasLtState>,
    stream_workspaces: Mutex<HashMap<usize, Box<HipStreamExecWorkspace>>>,
    moe_workspaces: Mutex<HashMap<usize, Box<HipMoeStreamWorkspace>>>,
    pub(crate) moe_plan_cache: Mutex<HashMap<u128, Arc<dyn std::any::Any + Send + Sync>>>,
    pub telemetry_matrix_core_launches: AtomicU64,
    pub telemetry_h64_act_quant_launches: AtomicU64,
    pub telemetry_act_cache_hits: AtomicU64,
    pub telemetry_embed_gpu_launches: AtomicU64,
    pub telemetry_hipblaslt_float_launches: AtomicU64,
    pub telemetry_scratch_unpack_launches: AtomicU64,
    pub telemetry_stream_sync_calls: AtomicU64,
    pub telemetry_pointer_queries: AtomicU64,
    pub telemetry_d2h_bytes: AtomicU64,
    pub device_name: String,
    pub loaded_arch: String,
    pub hip_library_path: String,
    pub wave_size: u32,
}

unsafe impl Send for HipBackend {}
unsafe impl Sync for HipBackend {}

impl HipBackend {
    /// Load `libamdhip64.so`, query active device `0`, load the matching embedded `.hsaco` module
    /// (`gfx1201`, `gfx1200`, `gfx942`, or `gfx950`), and resolve all kernel entry points.
    ///
    /// Used by: `crate::runtime::Lsi4Runtime::new`, `crate::verification::run_gpu_verify_suite`, and tests.
    /// Calls: `HipApi::load`, `detect_kfd_gfx_arch`, `HipBlasLtApi::load`, and `HipBlasLtState::new`.
    pub fn new() -> Result<Self, String> {
        let api = HipApi::load()?;
        let mut count: c_int = 0;
        let rc = unsafe { (api.get_device_count)(&mut count) };
        if rc != 0 || count <= 0 {
            return Err(format!("no AMD HIP device available (rc={}, count={})", rc, count));
        }

        let mut name_buf = [0 as c_char; 256];
        let _ = unsafe { (api.device_get_name)(name_buf.as_mut_ptr(), 256, 0) };
        let device_name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let kfd_arch = detect_kfd_gfx_arch();
        let mut arch_order: Vec<(&str, &[u8], u32)> = Vec::new();
        if let Some(ref ka) = kfd_arch {
            match ka.as_str() {
                "gfx1201" => arch_order.push(("gfx1201", HSACO_GFX1201, 32)),
                "gfx1200" => arch_order.push(("gfx1200", HSACO_GFX1200, 32)),
                "gfx942" => arch_order.push(("gfx942", HSACO_GFX942, 64)),
                "gfx950" => arch_order.push(("gfx950", HSACO_GFX950, 64)),
                _ => {}
            }
        }
        for fallback in [
            ("gfx1201", HSACO_GFX1201, 32),
            ("gfx1200", HSACO_GFX1200, 32),
            ("gfx942", HSACO_GFX942, 64),
            ("gfx950", HSACO_GFX950, 64),
        ] {
            if !arch_order.iter().any(|x| x.0 == fallback.0) {
                arch_order.push(fallback);
            }
        }

        let mut loaded_mod: *mut c_void = ptr::null_mut();
        let mut loaded_arch = String::new();
        let mut wave_size = 32u32;
        for (arch, bytes, ws) in arch_order {
            let mut m: *mut c_void = ptr::null_mut();
            let lrc = unsafe { (api.module_load_data)(&mut m, bytes.as_ptr() as *const c_void) };
            if lrc == 0 && !m.is_null() {
                loaded_mod = m;
                loaded_arch = arch.to_string();
                wave_size = ws;
                break;
            }
        }
        if loaded_mod.is_null() {
            return Err("hipModuleLoadData failed for all embedded HSACO targets".to_string());
        }

        let get_fn = |sym_name: &str| -> Result<*mut c_void, String> {
            let cstr = CString::new(sym_name).unwrap();
            let mut fptr: *mut c_void = ptr::null_mut();
            let frc = unsafe { (api.module_get_function)(&mut fptr, loaded_mod, cstr.as_ptr()) };
            if frc != 0 || fptr.is_null() {
                Err(format!("hipModuleGetFunction('{}') failed: rc={}", sym_name, frc))
            } else {
                Ok(fptr)
            }
        };

        let is_rdna4 = loaded_arch == "gfx1201" || loaded_arch == "gfx1200";
        let (fn_dequant_bf16, fn_dequant_f32, fn_gemm, fn_cdna_mfma_dense_gemm) = if is_rdna4 {
            (
                get_fn("lsi4_clz_dequant_bf16")?,
                get_fn("lsi4_clz_dequant_f32")?,
                Some(get_fn("lsi4_swmmac_octave_2of4_clz_gemm_f32")?),
                None,
            )
        } else {
            (
                get_fn("lsi4_cdna_clz_dequant_bf16")?,
                get_fn("lsi4_cdna_clz_dequant_f32")?,
                Some(get_fn("lsi4_cdna_smfmac_octave_2of4_clz_gemm_f32")?),
                Some(get_fn("lsi4_cdna_mfma_dense_gemm_f32")?),
            )
        };

        let (
            fn_nvfp4_inreg_gemm,
            fn_nvfp4_inreg_gemv,
            fn_funnel_plane_a_gemm,
            fn_full_bf16_gemm,
            fn_funnel_gemv,
            fn_native_bf16_gemv,
            fn_native_bf16_gemm,
        ) = if is_rdna4 {
            (
                get_fn("lsi4_swmmac_nvfp4_inreg_gemm_f32").ok(),
                get_fn("lsi4_nvfp4_inreg_gemv_f32").ok(),
                get_fn("lsi4_swmmac_funnel_plane_a_gemm_f32").ok(),
                get_fn("lsi4_swmmac_full_bf16_gemm_f32").ok(),
                get_fn("lsi4_funnel_gemv_f32").ok(),
                get_fn("lsi4_native_bf16_gemv_f32").ok(),
                get_fn("lsi4_native_bf16_gemm_f32").ok(),
            )
        } else {
            (
                Some(get_fn("lsi4_cdna_smfmac_nvfp4_inreg_gemm_f32")?),
                None,
                Some(get_fn("lsi4_cdna_mfma_funnel_plane_a_gemm_f32")?),
                None,
                None,
                None,
                None,
            )
        };

        let pfx = if is_rdna4 { "lsi4" } else { "lsi4_cdna" };
        let fn_h64_act_transform = get_fn(&format!("{}_h64_act_transform_f32", pfx)).ok();
        let fn_csr_patch_gemm = get_fn(&format!("{}_csr_patch_gemm_f32", pfx)).ok();
        let fn_epilogue_f32_to_out = get_fn(&format!("{}_epilogue_f32_to_out", pfx)).ok();
        let fn_embed_gather = get_fn(&format!("{}_embed_gather_f32", pfx)).ok();
        let fn_exact_funnel_max_lb = get_fn(&format!("{}_exact_funnel_max_lb_f32", pfx)).ok();
        let fn_exact_funnel_mark_surv = get_fn(&format!("{}_exact_funnel_mark_surv_f32", pfx)).ok();
        let fn_x_l2_norm = get_fn(&format!("{}_x_l2_norm_f32", pfx)).ok();
        let fn_v3_compressed_gemm = get_fn(&format!("{}_v3_compressed_gemm_f32", pfx)).ok();
        let fn_v3_unpack_to_scratch = get_fn(&format!("{}_v3_unpack_to_scratch", pfx)).ok();
        let fn_h64_quant_act_tiles = get_fn(&format!("{}_h64_quant_act_tiles", pfx)).ok();
        let fn_v3_matrix_core_gemm = get_fn(&format!("{}_v3_matrix_core_gemm_f32", pfx)).ok();
        let fn_v3_raw_mc_gemm = Some(get_fn(&format!("{}_v3_raw_mc_gemm_f32", pfx))?);
        let fn_v3_raw_mc_prefill = Some(get_fn(&format!("{}_v3_raw_mc_prefill_f32", pfx))?);
        let fn_v3_direct_mc_dec = Some(get_fn(&format!("{}_v3_direct_mc_gemm_f32", pfx))?);
        let fn_v3_direct_mc_pre = Some(get_fn(&format!("{}_v3_direct_mc_prefill_f32", pfx))?);
        let fn_v3_direct_fp32_dec = Some(get_fn(&format!("{}_v3_direct_fp32_dec_f32", pfx))?);
        let fn_v3_direct_fp32_pre = Some(get_fn(&format!("{}_v3_direct_fp32_pre_f32", pfx))?);
        let fn_v3_sparse_mc_dec = Some(get_fn(&format!("{}_v3_sparse_mc_gemm_f32", pfx))?);
        let fn_v3_sparse_mc_pre = Some(get_fn(&format!("{}_v3_sparse_mc_prefill_f32", pfx))?);
        let fn_v3_spi8_mc_dec = Some(get_fn(&format!("{}_v3_spi8_mc_dec_f32", pfx))?);
        let fn_v3_spi8_mc_pre = Some(get_fn(&format!("{}_v3_spi8_mc_pre_f32", pfx))?);
        let fn_v3_comp_mc_dec = Some(get_fn(&format!("{}_v3_comp_mc_dec_f32", pfx))?);
        let fn_v3_comp_mc_pre = Some(get_fn(&format!("{}_v3_comp_mc_pre_f32", pfx))?);
        let fn_v3_csp_mc_dec = Some(get_fn(&format!("{}_v3_csp_mc_dec_f32", pfx))?);
        let fn_v3_csp_mc_pre = Some(get_fn(&format!("{}_v3_csp_mc_pre_f32", pfx))?);
        let fn_v3_dyadic_mc_pre = Some(get_fn(&format!("{}_v3_dyadic_mc_prefill_f32", pfx))?);
        let fn_v3_dyadic_fp32_dec = Some(get_fn(&format!("{}_v3_dyadic_fp32_dec_f32", pfx))?);
        let fn_v3_dyadic_fp32_pre = Some(get_fn(&format!("{}_v3_dyadic_fp32_pre_f32", pfx))?);
        let (
            fn_rdna4_dyadic_bf16_mc_gemm,
            fn_rdna4_dyadic_bf16_mc_pre,
            fn_rdna4_dyadic_fp16_mc_gemm,
            fn_rdna4_dyadic_fp16_mc_pre,
        ) = if is_rdna4 {
            (
                Some(get_fn("lsi4_rdna4_dyadic_bf16_mc_gemm_f32")?),
                Some(get_fn("lsi4_rdna4_dyadic_bf16_mc_prefill_f32")?),
                Some(get_fn("lsi4_rdna4_dyadic_fp16_mc_gemm_f32")?),
                Some(get_fn("lsi4_rdna4_dyadic_fp16_mc_prefill_f32")?),
            )
        } else {
            (None, None, None, None)
        };
        let fn_v3_embed_gather_gpu = get_fn(&format!("{}_v3_embed_gather_gpu", pfx)).ok();
        let fn_splitk_reduce_epilogue = get_fn(&format!("{}_splitk_reduce_epilogue", pfx)).ok();
        let funnel_pfx = if is_rdna4 { "lsi4_rdna4" } else { "lsi4_cdna" };
        let fn_splitk_reduce_sticky_epilogue =
            Some(get_fn(&format!("{}_splitk_reduce_sticky_epilogue", pfx))?);
        let fn_splitk_reduce_sticky_fp32_epilogue =
            Some(get_fn(&format!("{}_splitk_reduce_sticky_fp32_epilogue", pfx))?);
        let fn_rdna4_funnel_plane_a_mc =
            Some(get_fn(&format!("{}_funnel_plane_a_mc_f32", funnel_pfx))?);
        let fn_rdna4_funnel_int8_pa_mc =
            Some(get_fn(&format!("{}_funnel_int8_plane_a_mc_f32", funnel_pfx))?);
        let fn_rdna4_funnel_pass3_mc =
            Some(get_fn(&format!("{}_funnel_pass3_mc", funnel_pfx))?);
        let fn_rdna4_funnel_pass3_fp32_mc =
            Some(get_fn(&format!("{}_funnel_pass3_fp32_mc", funnel_pfx))?);
        let fn_rdna4_funnel_int8_p3_mc =
            Some(get_fn(&format!("{}_funnel_int8_pass3_mc", funnel_pfx))?);
        let fn_rdna4_funnel_int8_p3_fp32_mc =
            Some(get_fn(&format!("{}_funnel_int8_pass3_fp32_mc", funnel_pfx))?);
        let fn_rdna4_moe_bucket_and_slice_act =
            Some(get_fn(&format!("{}_moe_bucket_and_slice_act", funnel_pfx))?);
        let (
            moe_gu_bf16_fast,
            moe_gu_fp16_fast,
            moe_dn_bf16_fast,
            moe_dn_fp16_fast,
            fn_rdna4_moe_gate_up_swiglu_fp32_n1_vdot,
            fn_rdna4_moe_grouped_down_fp32_n1_vdot,
            fn_rdna4_moe_gate_up_swiglu_int_n1_vdot,
            fn_rdna4_moe_grouped_down_int_n1_vdot,
        ) = if is_rdna4 {
            (
                Some(get_fn("lsi4_rdna4_moe_gate_up_swiglu_bf16_mc")?),
                Some(get_fn("lsi4_rdna4_moe_gate_up_swiglu_fp16_mc")?),
                Some(get_fn("lsi4_rdna4_moe_grouped_down_bf16_mc")?),
                Some(get_fn("lsi4_rdna4_moe_grouped_down_fp16_mc")?),
                Some(get_fn("lsi4_rdna4_moe_gate_up_swiglu_fp32_n1_vdot")?),
                Some(get_fn("lsi4_rdna4_moe_grouped_down_fp32_n1_vdot")?),
                Some(get_fn("lsi4_rdna4_moe_gate_up_swiglu_int_n1_vdot")?),
                Some(get_fn("lsi4_rdna4_moe_grouped_down_int_n1_vdot")?),
            )
        } else {
            (None, None, None, None, None, None, None, None)
        };
        let fn_rdna4_moe_gate_up_swiglu_mc = [
            Some(get_fn(&format!("{}_moe_gate_up_swiglu_raw_mc", funnel_pfx))?),
            Some(get_fn(&format!("{}_moe_gate_up_swiglu_direct_mc", funnel_pfx))?),
            Some(get_fn(&format!("{}_moe_gate_up_swiglu_direct_fp32_mc", funnel_pfx))?),
            Some(get_fn(&format!("{}_moe_gate_up_swiglu_sparse_mc", funnel_pfx))?),
            Some(get_fn(&format!("{}_moe_gate_up_swiglu_spi8_mc", funnel_pfx))?),
            None,
            None,
            Some(get_fn(&format!("{}_moe_gate_up_swiglu_dyadic_mc", funnel_pfx))?),
            Some(get_fn(&format!("{}_moe_gate_up_swiglu_dyadic_fp32_mc", funnel_pfx))?),
            moe_gu_bf16_fast,
            moe_gu_fp16_fast,
        ];
        let fn_rdna4_moe_swiglu_slice_from_sticky =
            Some(get_fn(&format!("{}_moe_swiglu_slice_from_sticky", funnel_pfx))?);
        let fn_rdna4_moe_grouped_down_mc = [
            Some(get_fn(&format!("{}_moe_grouped_down_raw_mc", funnel_pfx))?),
            Some(get_fn(&format!("{}_moe_grouped_down_direct_mc", funnel_pfx))?),
            Some(get_fn(&format!("{}_moe_grouped_down_direct_fp32_mc", funnel_pfx))?),
            Some(get_fn(&format!("{}_moe_grouped_down_sparse_mc", funnel_pfx))?),
            Some(get_fn(&format!("{}_moe_grouped_down_spi8_mc", funnel_pfx))?),
            Some(get_fn(&format!("{}_moe_grouped_down_comp_mc", funnel_pfx))?),
            Some(get_fn(&format!("{}_moe_grouped_down_csp_mc", funnel_pfx))?),
            Some(get_fn(&format!("{}_moe_grouped_down_dyadic_mc", funnel_pfx))?),
            Some(get_fn(&format!("{}_moe_grouped_down_dyadic_fp32_mc", funnel_pfx))?),
            moe_dn_bf16_fast,
            moe_dn_fp16_fast,
        ];
        let fn_rdna4_moe_combine_rne =
            Some(get_fn(&format!("{}_moe_combine_rne", funnel_pfx))?);
        let fn_rdna4_moe_combine_fp32_rne =
            Some(get_fn(&format!("{}_moe_combine_fp32_rne", funnel_pfx))?);
        let fn_rdna4_dequant_raw_to_f32 =
            Some(get_fn(&format!("{}_dequant_raw_to_f32", funnel_pfx))?);
        let fn_rdna4_dequant_tier_to_f32 =
            Some(get_fn(&format!("{}_dequant_tier_to_f32", funnel_pfx))?);
        let (
            fn_rdna4_fused_gemv,
            fn_rdna4_fused_gemv_n1,
            fn_rdna4_funnel_int8_pa_n1_mc,
            fn_exact_funnel_norm_max_mark_n1,
            fn_exact_funnel_mark_surv_n1,
            fn_rdna4_funnel_int8_p3_n1_mc,
            fn_rdna4_funnel_int8_p3_n1_fp32_mc,
            fn_rdna4_conv3d_im2col_b16,
            fn_rdna4_conv3d_im2col_b32,
            fn_rdna4_conv_nhwc_to_nchw_b16,
            fn_rdna4_conv_nhwc_to_nchw_b32,
            master_lut_buf,
        ) = if is_rdna4 {
            let fns = [
                Some(get_fn("lsi4_rdna4_fused_gemv_bf16")?),
                Some(get_fn("lsi4_rdna4_fused_gemv_fp16")?),
                Some(get_fn("lsi4_rdna4_fused_gemv_fp32")?),
                Some(get_fn("lsi4_rdna4_fused_gemv_prequant_raw")?),
                Some(get_fn("lsi4_rdna4_fused_gemv_prequant_int_swiz")?),
                Some(get_fn("lsi4_rdna4_fused_gemv_prequant_fp8_swiz")?),
                Some(get_fn("lsi4_rdna4_fused_gemv_prequant_gptq_gidx")?),
                Some(get_fn("lsi4_rdna4_fused_gemv_bf16_dyadic")?),
                Some(get_fn("lsi4_rdna4_fused_gemv_fp16_dyadic")?),
            ];
            let fns_n1 = [
                Some(get_fn("lsi4_rdna4_fused_gemv_bf16_n1")?),
                Some(get_fn("lsi4_rdna4_fused_gemv_fp16_n1")?),
                Some(get_fn("lsi4_rdna4_fused_gemv_fp32_n1")?),
                Some(get_fn("lsi4_rdna4_fused_gemv_prequant_raw_n1")?),
                Some(get_fn("lsi4_rdna4_fused_gemv_prequant_int_swiz_n1")?),
                Some(get_fn("lsi4_rdna4_fused_gemv_prequant_fp8_swiz_n1")?),
                Some(get_fn("lsi4_rdna4_fused_gemv_prequant_gptq_gidx_n1")?),
                Some(get_fn("lsi4_rdna4_fused_gemv_bf16_dyadic_n1")?),
                Some(get_fn("lsi4_rdna4_fused_gemv_fp16_dyadic_n1")?),
            ];
            let pa_n1 = Some(get_fn("lsi4_rdna4_funnel_int8_plane_a_n1_mc_f32")?);
            let nmm_n1 = Some(get_fn("lsi4_exact_funnel_norm_max_mark_n1_f32")?);
            let ms_n1 = Some(get_fn("lsi4_exact_funnel_mark_surv_n1_f32")?);
            let p3_n1_mc = Some(get_fn("lsi4_rdna4_funnel_int8_pass3_n1_mc")?);
            let p3_n1_fp32_mc = Some(get_fn("lsi4_rdna4_funnel_int8_pass3_n1_fp32_mc")?);
            let im2col_b16 = Some(get_fn("lsi4_rdna4_conv3d_im2col_b16")?);
            let im2col_b32 = Some(get_fn("lsi4_rdna4_conv3d_im2col_b32")?);
            let nhwc_b16 = Some(get_fn("lsi4_rdna4_conv_nhwc_to_nchw_b16")?);
            let nhwc_b32 = Some(get_fn("lsi4_rdna4_conv_nhwc_to_nchw_b32")?);
            let lut_bytes = build_master_lut_16kb();
            let (lut_buf, _) = HipBuffer::upload_raw(&api, &lut_bytes)?;
            (
                fns,
                fns_n1,
                pa_n1,
                nmm_n1,
                ms_n1,
                p3_n1_mc,
                p3_n1_fp32_mc,
                im2col_b16,
                im2col_b32,
                nhwc_b16,
                nhwc_b32,
                Some(lut_buf),
            )
        } else {
            (
                [None; 9], [None; 9], None, None, None, None, None, None, None, None, None, None,
            )
        };
        let (
            fn_rdna4_backbone_rmsnorm,
            fn_rdna4_backbone_layernorm,
            fn_rdna4_backbone_rope_split_qkv_cache,
            fn_rdna4_backbone_rope_gptneox_qkv_cache,
            fn_rdna4_backbone_attn_decode_n1_gqa,
            fn_rdna4_backbone_attn_batched,
            fn_rdna4_backbone_elem_swiglu_mul,
            fn_rdna4_backbone_elem_gelu,
            fn_rdna4_backbone_elem_residual_and_fusion,
            fn_rdna4_backbone_moe_router_or_argmax,
        ) = if is_rdna4 {
            (
                Some(get_fn("lsi4_rdna4_backbone_rmsnorm")?),
                Some(get_fn("lsi4_rdna4_backbone_layernorm")?),
                Some(get_fn("lsi4_rdna4_backbone_rope_split_qkv_cache")?),
                Some(get_fn("lsi4_rdna4_backbone_rope_gptneox_qkv_cache")?),
                Some(get_fn("lsi4_rdna4_backbone_attn_decode_n1_gqa")?),
                Some(get_fn("lsi4_rdna4_backbone_attn_batched")?),
                Some(get_fn("lsi4_rdna4_backbone_elem_swiglu_mul")?),
                Some(get_fn("lsi4_rdna4_backbone_elem_gelu")?),
                Some(get_fn("lsi4_rdna4_backbone_elem_residual_and_fusion")?),
                Some(get_fn("lsi4_rdna4_backbone_moe_router_or_argmax")?),
            )
        } else {
            (None, None, None, None, None, None, None, None, None, None)
        };
        let mut backbone_stream: *mut c_void = ptr::null_mut();
        if let Some(create_s) = api.stream_create_with_flags {
            let src = unsafe { create_s(&mut backbone_stream, 1u32) }; // hipStreamNonBlocking = 1
            if src != 0 {
                backbone_stream = ptr::null_mut();
            }
        }
        let backbone_dummy_ro_buf = HipBuffer::upload_raw(&api, &[0u8; 64]).ok().map(|(b, _)| b);
        let blaslt_api = HipBlasLtApi::load();

        let hip_lib_path = api.lib_path.clone();
        Ok(HipBackend {
            api: Arc::clone(&api),
            module: loaded_mod,
            fn_dequant_bf16,
            fn_dequant_f32,
            fn_gemm,
            fn_cdna_mfma_dense_gemm,
            fn_nvfp4_inreg_gemm,
            fn_nvfp4_inreg_gemv,
            fn_funnel_plane_a_gemm,
            fn_full_bf16_gemm,
            fn_funnel_gemv,
            fn_native_bf16_gemv,
            fn_native_bf16_gemm,
            fn_h64_act_transform,
            fn_csr_patch_gemm,
            fn_epilogue_f32_to_out,
            fn_embed_gather,
            fn_exact_funnel_max_lb,
            fn_exact_funnel_mark_surv,
            fn_x_l2_norm,
            fn_v3_compressed_gemm,
            fn_v3_unpack_to_scratch,
            fn_h64_quant_act_tiles,
            fn_v3_matrix_core_gemm,
            fn_v3_raw_mc_gemm,
            fn_v3_raw_mc_prefill,
            fn_v3_direct_mc_dec,
            fn_v3_direct_mc_pre,
            fn_v3_direct_fp32_dec,
            fn_v3_direct_fp32_pre,
            fn_v3_sparse_mc_dec,
            fn_v3_sparse_mc_pre,
            fn_v3_spi8_mc_dec,
            fn_v3_spi8_mc_pre,
            fn_v3_comp_mc_dec,
            fn_v3_comp_mc_pre,
            fn_v3_csp_mc_dec,
            fn_v3_csp_mc_pre,
            fn_v3_dyadic_mc_pre,
            fn_v3_dyadic_fp32_dec,
            fn_v3_dyadic_fp32_pre,
            fn_rdna4_dyadic_bf16_mc_gemm,
            fn_rdna4_dyadic_bf16_mc_pre,
            fn_rdna4_dyadic_fp16_mc_gemm,
            fn_rdna4_dyadic_fp16_mc_pre,
            fn_v3_embed_gather_gpu,
            fn_splitk_reduce_epilogue,
            fn_splitk_reduce_sticky_epilogue,
            fn_splitk_reduce_sticky_fp32_epilogue,
            fn_rdna4_funnel_plane_a_mc,
            fn_rdna4_funnel_int8_pa_mc,
            fn_rdna4_funnel_int8_pa_n1_mc,
            fn_exact_funnel_norm_max_mark_n1,
            fn_exact_funnel_mark_surv_n1,
            fn_rdna4_funnel_pass3_mc,
            fn_rdna4_funnel_pass3_fp32_mc,
            fn_rdna4_funnel_int8_p3_mc,
            fn_rdna4_funnel_int8_p3_fp32_mc,
            fn_rdna4_funnel_int8_p3_n1_mc,
            fn_rdna4_funnel_int8_p3_n1_fp32_mc,
            fn_rdna4_moe_bucket_and_slice_act,
            fn_rdna4_moe_gate_up_swiglu_mc,
            fn_rdna4_moe_gate_up_swiglu_fp32_n1_vdot,
            fn_rdna4_moe_gate_up_swiglu_int_n1_vdot,
            fn_rdna4_moe_swiglu_slice_from_sticky,
            fn_rdna4_moe_grouped_down_mc,
            fn_rdna4_moe_grouped_down_fp32_n1_vdot,
            fn_rdna4_moe_grouped_down_int_n1_vdot,
            fn_rdna4_moe_combine_rne,
            fn_rdna4_moe_combine_fp32_rne,
            fn_rdna4_dequant_raw_to_f32,
            fn_rdna4_dequant_tier_to_f32,
            fn_rdna4_fused_gemv,
            fn_rdna4_fused_gemv_n1,
            fn_rdna4_conv3d_im2col_b16,
            fn_rdna4_conv3d_im2col_b32,
            fn_rdna4_conv_nhwc_to_nchw_b16,
            fn_rdna4_conv_nhwc_to_nchw_b32,
            fn_rdna4_backbone_rmsnorm,
            fn_rdna4_backbone_layernorm,
            fn_rdna4_backbone_rope_split_qkv_cache,
            fn_rdna4_backbone_rope_gptneox_qkv_cache,
            fn_rdna4_backbone_attn_decode_n1_gqa,
            fn_rdna4_backbone_attn_batched,
            fn_rdna4_backbone_elem_swiglu_mul,
            fn_rdna4_backbone_elem_gelu,
            fn_rdna4_backbone_elem_residual_and_fusion,
            fn_rdna4_backbone_moe_router_or_argmax,
            backbone_stream,
            backbone_dummy_ro_buf,
            force_moe_fp32_wmma_for_test: AtomicBool::new(false),
            force_moe_int_wmma_for_test: AtomicBool::new(false),
            master_lut_buf,
            resident_weights: Arc::new(ResidentWeightRegistry {
                seen_regions: Mutex::new(HashMap::new()),
                vram_bytes: AtomicU64::new(0),
            }),
            blaslt_state: Mutex::new(HipBlasLtState::new(Arc::clone(&api), blaslt_api)),
            stream_workspaces: Mutex::new(HashMap::new()),
            moe_workspaces: Mutex::new(HashMap::new()),
            moe_plan_cache: Mutex::new(HashMap::new()),
            telemetry_matrix_core_launches: AtomicU64::new(0),
            telemetry_h64_act_quant_launches: AtomicU64::new(0),
            telemetry_act_cache_hits: AtomicU64::new(0),
            telemetry_embed_gpu_launches: AtomicU64::new(0),
            telemetry_hipblaslt_float_launches: AtomicU64::new(0),
            telemetry_scratch_unpack_launches: AtomicU64::new(0),
            telemetry_stream_sync_calls: AtomicU64::new(0),
            telemetry_pointer_queries: AtomicU64::new(0),
            telemetry_d2h_bytes: AtomicU64::new(0),
            device_name,
            loaded_arch,
            hip_library_path: hip_lib_path,
            wave_size,
        })
    }

    /// Return `true` when the loaded module targets RDNA 4 (`gfx1201` or `gfx1200`).
    ///
    /// Used by: Grid/block sizing across `HipBackend` launchers and `crate::runtime`.
    /// Calls: String equality check.
    pub fn is_rdna4(&self) -> bool {
        self.loaded_arch == "gfx1201" || self.loaded_arch == "gfx1200"
    }

    /// Return `true` when all RDNA 4 `N = 1` `ExactFunnel` entry points
    /// (`lsi4_rdna4_funnel_int8_plane_a_n1_mc_f32`, `lsi4_exact_funnel_norm_max_mark_n1_f32`,
    /// `lsi4_exact_funnel_mark_surv_n1_f32`, `lsi4_rdna4_funnel_int8_pass3_n1_mc`, and
    /// `lsi4_rdna4_funnel_int8_pass3_n1_fp32_mc`) are loaded.
    ///
    /// Used by: `crate::runtime::funnel_executor`.
    /// Calls: `Self::is_rdna4` and `Option::is_some`.
    pub fn has_rdna4_n1_funnel(&self) -> bool {
        self.is_rdna4()
            && self.fn_rdna4_funnel_int8_pa_n1_mc.is_some()
            && self.fn_exact_funnel_norm_max_mark_n1.is_some()
            && self.fn_exact_funnel_mark_surv_n1.is_some()
            && self.fn_rdna4_funnel_int8_p3_n1_mc.is_some()
            && self.fn_rdna4_funnel_int8_p3_n1_fp32_mc.is_some()
    }

    /// Return `true` when the loaded module targets Instinct CDNA (`gfx942` or `gfx950`).
    ///
    /// Used by: `Self::has_cdna_gemm_symbols` and `crate::runtime`.
    /// Calls: `Self::is_rdna4`.
    pub fn is_cdna(&self) -> bool {
        !self.is_rdna4()
    }

    /// Verify in-memory ELF symbol completeness of both embedded CDNA `.hsaco` objects (`gfx942` and `gfx950`).
    ///
    /// Used by: `Self::has_cdna_gemm_symbols` and integration parity tests.
    /// Calls: `elf_has_func_syms`.
    pub fn cdna_hsaco_elf_has_all_symbols() -> bool {
        elf_has_func_syms(HSACO_GFX942, REQUIRED_CDNA_SYMS)
            && elf_has_func_syms(HSACO_GFX950, REQUIRED_CDNA_SYMS)
    }

    /// Verify CDNA kernel availability (live loaded symbols on CDNA hardware, or embedded ELF audit on RDNA 4).
    ///
    /// Used by: Integration tests checking multi-architecture parity readiness.
    /// Calls: `Self::is_cdna`, `Self::has_v03_general_kernels`, and `Self::cdna_hsaco_elf_has_all_symbols`.
    pub fn has_cdna_gemm_symbols(&self) -> bool {
        if self.is_cdna() {
            self.fn_gemm.is_some()
                && self.fn_cdna_mfma_dense_gemm.is_some()
                && self.fn_nvfp4_inreg_gemm.is_some()
                && self.fn_funnel_plane_a_gemm.is_some()
                && self.has_v03_general_kernels()
        } else {
            Self::cdna_hsaco_elf_has_all_symbols()
        }
    }

    /// Return `true` when all device-resident `Lsi4MoeExpertPtrs` 4-launch grouped MoE kernels
    /// (`lsi4_{rdna4,cdna}_moe_*`) were resolved in the loaded `.hsaco` module.
    ///
    /// Used by: `Self::has_rdna4_grouped_moe_kernels`, `Self::has_cdna_grouped_moe_kernels`,
    /// `Self::has_v03_general_kernels`, and `crate::runtime::moe_executor`.
    /// Calls: `Option::is_some`.
    pub fn has_grouped_moe_kernels(&self) -> bool {
        self.fn_rdna4_moe_bucket_and_slice_act.is_some()
            && [0usize, 1, 2, 3, 4, 7, 8]
                .iter()
                .all(|&i| self.fn_rdna4_moe_gate_up_swiglu_mc[i].is_some())
            && self.fn_rdna4_moe_swiglu_slice_from_sticky.is_some()
            && self.fn_rdna4_moe_grouped_down_mc.iter().all(|f| f.is_some())
            && self.fn_rdna4_moe_combine_rne.is_some()
            && self.fn_rdna4_moe_combine_fp32_rne.is_some()
    }

    /// Return `true` when all RDNA 4 Wave32 device-resident `Lsi4MoeExpertPtrs` 4-launch grouped MoE
    /// kernels were resolved in the loaded `.hsaco` module.
    ///
    /// Used by: External RDNA 4 capability inspection callers and MoE parity checks.
    /// Calls: `Self::is_rdna4` and `Self::has_grouped_moe_kernels`.
    pub fn has_rdna4_grouped_moe_kernels(&self) -> bool {
        self.is_rdna4()
            && self.has_grouped_moe_kernels()
            && self.fn_rdna4_moe_gate_up_swiglu_fp32_n1_vdot.is_some()
            && self.fn_rdna4_moe_grouped_down_fp32_n1_vdot.is_some()
            && self.fn_rdna4_moe_gate_up_swiglu_int_n1_vdot.is_some()
            && self.fn_rdna4_moe_grouped_down_int_n1_vdot.is_some()
    }

    /// Toggle whether `N = 1` `FP32` MoE launches bypass the dedicated `8`-Wave32 `v_dot4_i32_iu8`
    /// kernels (`*_fp32_n1_vdot`) onto the `128`-thread `WMMA` baseline (`*_{dyadic,direct}_fp32_mc`)
    /// for head-to-head `0`-ULP parity and GPU latency verification tests.
    ///
    /// Used by: `test_phase65_moe_fp32_n1_vdot_parity_and_speed` (`engine/tests/v03_streaming_packager.rs`).
    /// Calls: `AtomicBool::store`.
    #[inline]
    pub fn set_force_moe_fp32_wmma_for_test(&self, force: bool) {
        self.force_moe_fp32_wmma_for_test
            .store(force, Ordering::Relaxed);
    }

    /// Toggle whether `N = 1` non-`FP32` integer / pre-quantized MoE launches bypass the dedicated
    /// `8`-Wave32 `v_dot4_i32_iu8` kernels (`*_int_n1_vdot`) onto the `128`-thread `WMMA` baseline
    /// (`*_{raw,direct,sparse,spi8,comp,csp}_mc`) for head-to-head `0`-ULP parity and latency tests.
    ///
    /// Used by: `test_phase65_moe_int_n1_vdot_parity_and_speed` (`engine/tests/v03_streaming_packager.rs`).
    /// Calls: `AtomicBool::store`.
    #[inline]
    pub fn set_force_moe_int_wmma_for_test(&self, force: bool) {
        self.force_moe_int_wmma_for_test
            .store(force, Ordering::Relaxed);
    }

    /// Return `true` when `set_force_moe_int_wmma_for_test(true)` is active.
    ///
    /// Used by: `Self::{launch_rdna4_moe_gate_up_swiglu_mc, launch_rdna4_moe_grouped_down_mc}` and
    /// `crate::runtime::moe_executor`.
    /// Calls: `AtomicBool::load`.
    #[inline]
    pub fn is_forcing_moe_int_wmma_for_test(&self) -> bool {
        self.force_moe_int_wmma_for_test.load(Ordering::Relaxed)
    }

    /// Return `true` when all Instinct CDNA 3/4 Wave64 device-resident `Lsi4MoeExpertPtrs` 4-launch
    /// grouped MoE kernels were resolved in the loaded `.hsaco` module.
    ///
    /// Used by: External CDNA capability inspection callers and MoE parity checks.
    /// Calls: `Self::is_cdna` and `Self::has_grouped_moe_kernels`.
    pub fn has_cdna_grouped_moe_kernels(&self) -> bool {
        self.is_cdna() && self.has_grouped_moe_kernels()
    }

    /// Return `true` when all v0.3 arbitrary-shape linear, `ExactFunnel`, embedding, and Matrix-Core
    /// kernels were resolved in the loaded `.hsaco` module.
    ///
    /// Used by: `Self::has_cdna_gemm_symbols` and `crate::runtime`.
    /// Calls: `Self::has_grouped_moe_kernels`.
    pub fn has_v03_general_kernels(&self) -> bool {
        let any_gemms_ok = self.has_grouped_moe_kernels()
            && self.fn_rdna4_dequant_raw_to_f32.is_some()
            && self.fn_rdna4_dequant_tier_to_f32.is_some();
        self.fn_h64_act_transform.is_some()
            && any_gemms_ok
            && self.fn_csr_patch_gemm.is_some()
            && self.fn_epilogue_f32_to_out.is_some()
            && self.fn_embed_gather.is_some()
            && self.fn_exact_funnel_max_lb.is_some()
            && self.fn_exact_funnel_mark_surv.is_some()
            && self.fn_x_l2_norm.is_some()
            && self.fn_v3_compressed_gemm.is_some()
            && self.fn_v3_unpack_to_scratch.is_some()
            && self.fn_h64_quant_act_tiles.is_some()
            && self.fn_v3_matrix_core_gemm.is_some()
            && self.fn_v3_raw_mc_gemm.is_some()
            && self.fn_v3_embed_gather_gpu.is_some()
            && self.fn_splitk_reduce_epilogue.is_some()
            && self.fn_splitk_reduce_sticky_epilogue.is_some()
            && self.fn_rdna4_funnel_pass3_mc.is_some()
    }

    /// Return `true` when hardware integer Matrix-Core (`WMMA`/`SWMMAC`/`MFMA`/`SMFMAC`) kernels are loaded.
    ///
    /// Used by: `crate::runtime`.
    /// Calls: None.
    pub fn has_matrix_core_kernels(&self) -> bool {
        self.fn_h64_quant_act_tiles.is_some()
            && self.fn_v3_matrix_core_gemm.is_some()
            && self.fn_v3_raw_mc_gemm.is_some()
            && self.fn_v3_embed_gather_gpu.is_some()
            && self.fn_splitk_reduce_epilogue.is_some()
            && self.fn_splitk_reduce_sticky_epilogue.is_some()
    }

    /// Return the static GPU device address of the `16-KB` Infinity-Cache master lookup table on RDNA 4 (`0` on CDNA).
    ///
    /// Used by: `crate::runtime::plan_binder` (`MC_WORD_MASTER_LUT_LO/HI`) and `Self::launch_rdna4_fused_gemv_strided`.
    /// Calls: `HipBuffer::as_raw_ptr`.
    #[inline]
    pub fn master_lut_dev_addr(&self) -> u64 {
        self.master_lut_buf
            .as_ref()
            .map(|b| b.as_raw_ptr() as usize as u64)
            .unwrap_or(0)
    }

    /// Return `true` when all 6 single-launch `8`-wave RDNA 4 fused decode GEMV kernels and the `16-KB`
    /// Infinity-Cache master lookup table are resident on this backend.
    ///
    /// Used by: `crate::runtime::linear_executor`.
    /// Calls: `Self::is_rdna4`, `Option::is_some`.
    #[inline]
    pub fn has_rdna4_fused_gemv(&self) -> bool {
        self.is_rdna4()
            && self.master_lut_buf.is_some()
            && self.fn_rdna4_fused_gemv.iter().all(|f| f.is_some())
            && self.fn_rdna4_fused_gemv_n1.iter().all(|f| f.is_some())
    }

    /// Refcount-track active GPU-bound weight region bytes so live models exceeding
    /// RDNA 4 `64 MiB` Infinity Cache engage `__builtin_nontemporal_load` weight streaming
    /// while closing a model restores Infinity-Cache residency cleanly.
    ///
    /// Used by: `crate::runtime::{plan_binder, moe_executor}`.
    /// Calls: `Mutex::lock`, `HashMap::get_mut`, `HashMap::insert`, and `AtomicU64::fetch_add`.
    #[inline]
    pub fn acquire_resident_weight_region(
        &self,
        base_addr: u64,
        byte_len: usize,
    ) -> Option<ResidentWeightGuard> {
        if base_addr == 0 || byte_len == 0 {
            return None;
        }
        let mut seen = self
            .resident_weights
            .seen_regions
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = seen.get_mut(&base_addr) {
            if byte_len > entry.0 {
                let diff = (byte_len - entry.0) as u64;
                entry.0 = byte_len;
                self.resident_weights
                    .vram_bytes
                    .fetch_add(diff, Ordering::Relaxed);
            }
            entry.1 += 1;
        } else {
            seen.insert(base_addr, (byte_len, 1));
            self.resident_weights
                .vram_bytes
                .fetch_add(byte_len as u64, Ordering::Relaxed);
        }
        Some(ResidentWeightGuard {
            registry: Arc::clone(&self.resident_weights),
            base_addr,
        })
    }

    /// Return `true` when live bound GPU weight bytes exceed `62 MiB` (`> 64 MiB` RDNA 4 Infinity-Cache
    /// capacity minus LUT and activations), engaging non-temporal weight streaming.
    ///
    /// Used by: `Self::launch_rdna4_fused_gemv_strided`.
    /// Calls: `AtomicU64::load`.
    #[inline]
    pub fn should_stream_weights_nontemporal(&self) -> bool {
        self.resident_weights.vram_bytes.load(Ordering::Relaxed) > (62 * 1024 * 1024)
    }

    /// Reset all atomic GPU execution and pointer-classification telemetry counters to zero.
    ///
    /// Exactness: Resets both the seven public `Lsi4RuntimeTelemetry` counters (`sizeof == 56` unchanged)
    /// and the internal `telemetry_pointer_queries` counter tracking `hipPointerGetAttributes` calls.
    ///
    /// Used by: `crate::runtime` (`lsi4_runtime_reset_telemetry`) and telemetry integration tests.
    /// Calls: `AtomicU64::store`.
    pub fn reset_telemetry(&self) {
        self.telemetry_matrix_core_launches.store(0, Ordering::Relaxed);
        self.telemetry_h64_act_quant_launches.store(0, Ordering::Relaxed);
        self.telemetry_act_cache_hits.store(0, Ordering::Relaxed);
        self.telemetry_embed_gpu_launches.store(0, Ordering::Relaxed);
        self.telemetry_hipblaslt_float_launches.store(0, Ordering::Relaxed);
        self.telemetry_scratch_unpack_launches.store(0, Ordering::Relaxed);
        self.telemetry_stream_sync_calls.store(0, Ordering::Relaxed);
        self.telemetry_pointer_queries.store(0, Ordering::Relaxed);
        self.telemetry_d2h_bytes.store(0, Ordering::Relaxed);
        self.api.malloc_calls.store(0, Ordering::Relaxed);
    }

    /// Return the cumulative count of `hipMalloc` driver allocations since initialization or `Self::reset_telemetry`.
    ///
    /// Used by: `Lsi4Runtime::hip_malloc_calls` and zero-allocation parity tests (`engine/tests/`).
    /// Calls: `AtomicU64::load`.
    #[inline]
    pub fn hip_malloc_calls(&self) -> u64 {
        self.api.malloc_calls.load(Ordering::Relaxed)
    }

    /// Return the cumulative byte volume downloaded from GPU VRAM to host (`D2H`) via `download_bytes_async`
    /// since initialization or `Self::reset_telemetry`.
    ///
    /// Used by: `Lsi4Runtime::d2h_transfer_bytes` and zero-`D2H` parity tests (`engine/tests/`).
    /// Calls: `AtomicU64::load`.
    #[inline]
    pub fn d2h_transfer_bytes(&self) -> u64 {
        self.telemetry_d2h_bytes.load(Ordering::Relaxed)
    }

    /// Return the cumulative count of non-null `HipBackend::classify_pointer` (`hipPointerGetAttributes`)
    /// driver queries since initialization or the most recent `Self::reset_telemetry` call.
    ///
    /// Exactness: Allows integration tests to verify that explicit memory flags (`LSI4_MEM_HIP_DATA_HOST_DESC`,
    /// `LSI4_MEM_ALL_HIP_DEVICE`, `LSI4_AUX_MEM_HIP_DEVICE`, `LSI4_AUX_MEM_HOST`) and pre-bound plans
    /// incur `0` runtime `hipPointerGetAttributes` driver queries while preserving `sizeof(Lsi4RuntimeTelemetry) == 56`.
    ///
    /// Used by: `crate::runtime::Lsi4Runtime::pointer_query_calls` and telemetry parity tests.
    /// Calls: `AtomicU64::load`.
    #[inline]
    pub fn pointer_query_calls(&self) -> u64 {
        self.telemetry_pointer_queries.load(Ordering::Relaxed)
    }

    /// Borrow or lazily create the `HipStreamExecWorkspace` associated with `stream`, returning it
    /// to `self.stream_workspaces` automatically on scope exit (even across unwinding).
    ///
    /// Used by: `crate::runtime`.
    /// Calls: `HipStreamExecWorkspace::default` and `f`.
    pub fn with_stream_workspace<R, F>(&self, stream: *mut c_void, f: F) -> R
    where
        F: FnOnce(&mut HipStreamExecWorkspace) -> R,
    {
        let key = stream as usize;
        let ws = {
            let mut map = self
                .stream_workspaces
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            map.remove(&key)
                .unwrap_or_else(|| Box::new(HipStreamExecWorkspace::default()))
        };
        struct WorkspaceReturnGuard<'a> {
            map_mtx: &'a Mutex<HashMap<usize, Box<HipStreamExecWorkspace>>>,
            key: usize,
            ws: Option<Box<HipStreamExecWorkspace>>,
        }
        impl<'a> Drop for WorkspaceReturnGuard<'a> {
            /// Reinsert `ws` into `self.map_mtx` on normal return or unwind.
            ///
            /// Used by: Rust `Drop` glue inside `HipBackend::with_stream_workspace`.
            /// Calls: `Option::take`, `Mutex::lock`, and `HashMap::entry`.
            fn drop(&mut self) {
                if let Some(ws_box) = self.ws.take() {
                    let mut map = self.map_mtx.lock().unwrap_or_else(|e| e.into_inner());
                    map.entry(self.key).or_insert(ws_box);
                }
            }
        }
        let mut guard = WorkspaceReturnGuard {
            map_mtx: &self.stream_workspaces,
            key,
            ws: Some(ws),
        };
        f(guard.ws.as_mut().unwrap())
    }

    /// Borrow or lazily create the per-stream `HipMoeStreamWorkspace` associated with `stream`,
    /// returning it to `self.moe_workspaces` automatically on scope exit.
    ///
    /// Used by: `Self::rdna4_dequant_and_hipblaslt_f32` and `Lsi4Runtime::{exec_moe_grouped_plan, exec_moe_experts_plan}`.
    /// Calls: `Mutex::lock`, `HipMoeStreamWorkspace::default`, and `<MoeWorkspaceReturnGuard as Drop>::drop`.
    pub fn with_moe_workspace<R, F>(&self, stream: *mut c_void, f: F) -> R
    where
        F: FnOnce(&mut HipMoeStreamWorkspace) -> R,
    {
        let key = stream as usize;
        let ws = {
            let mut map = self
                .moe_workspaces
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            map.remove(&key)
                .unwrap_or_else(|| Box::new(HipMoeStreamWorkspace::default()))
        };
        struct MoeWorkspaceReturnGuard<'a> {
            map_mtx: &'a Mutex<HashMap<usize, Box<HipMoeStreamWorkspace>>>,
            key: usize,
            ws: Option<Box<HipMoeStreamWorkspace>>,
        }
        impl<'a> Drop for MoeWorkspaceReturnGuard<'a> {
            /// Reinsert `ws` into `self.map_mtx` on normal return or unwind.
            ///
            /// Used by: Rust `Drop` glue inside `HipBackend::with_moe_workspace`.
            /// Calls: `Option::take`, `Mutex::lock`, and `HashMap::entry`.
            fn drop(&mut self) {
                if let Some(ws_box) = self.ws.take() {
                    let mut map = self.map_mtx.lock().unwrap_or_else(|e| e.into_inner());
                    map.entry(self.key).or_insert(ws_box);
                }
            }
        }
        let mut guard = MoeWorkspaceReturnGuard {
            map_mtx: &self.moe_workspaces,
            key,
            ws: Some(ws),
        };
        f(guard.ws.as_mut().unwrap())
    }

    /// Classify `ptr_val` as null, host, GPU device VRAM, or managed/unified via `hipPointerGetAttributes`,
    /// incrementing `telemetry_pointer_queries` for every non-null query.
    ///
    /// Used by: `Self::is_device_pointer` and `crate::runtime` (`LSI4_MEM_AUTO` pointer classification).
    /// Calls: `AtomicU64::fetch_add`, `HipApi::pointer_get_attributes`.
    pub fn classify_pointer(&self, ptr_val: *const c_void) -> HipPtrKind {
        if ptr_val.is_null() {
            return HipPtrKind::Null;
        }
        self.telemetry_pointer_queries
            .fetch_add(1, Ordering::Relaxed);
        let Some(get_attr) = self.api.pointer_get_attributes else {
            return HipPtrKind::Host;
        };
        let mut attrs = HipPointerAttributes {
            mem_type: 0,
            device: 0,
            device_pointer: ptr::null_mut(),
            host_pointer: ptr::null_mut(),
            is_managed: 0,
            allocation_flags: 0,
        };
        let rc = unsafe { get_attr(&mut attrs, ptr_val) };
        if rc != 0 {
            return HipPtrKind::Host;
        }
        match attrs.mem_type {
            2 | 10 => HipPtrKind::Device,
            3 | 11 => HipPtrKind::ManagedOrUnified,
            _ => HipPtrKind::Host,
        }
    }

    /// Return `true` when `ptr_val` resolves to GPU device VRAM or unified memory.
    ///
    /// Used by: `crate::runtime` and live device-pointer tests.
    /// Calls: `Self::classify_pointer`.
    pub fn is_device_pointer(&self, ptr_val: *const c_void) -> bool {
        matches!(
            self.classify_pointer(ptr_val),
            HipPtrKind::Device | HipPtrKind::ManagedOrUnified
        )
    }

    /// Query `(free_vram_bytes, total_vram_bytes)` on the active HIP device via `hipMemGetInfo`.
    ///
    /// Used by: `crate::runtime` VRAM budget calculation.
    /// Calls: `HipApi::mem_get_info`.
    pub fn mem_info(&self) -> Result<(usize, usize), String> {
        let f = self
            .api
            .mem_get_info
            .ok_or_else(|| "hipMemGetInfo not resolved in libamdhip64".to_string())?;
        let mut free: usize = 0;
        let mut total: usize = 0;
        let rc = unsafe { f(&mut free, &mut total) };
        if rc != 0 {
            return Err(format!("hipMemGetInfo failed: rc={}", rc));
        }
        Ok((free, total))
    }

    /// Clone the internal `Arc<HipApi>` handle for `crate`-internal scratch buffer helpers.
    ///
    /// Used by: `crate::runtime`.
    /// Calls: `Arc::clone`.
    pub(crate) fn api_arc(&self) -> Arc<HipApi> {
        Arc::clone(&self.api)
    }

    /// Allocate an uninitialized `HipBuffer<u8>` of `bytes` length.
    ///
    /// Used by: `crate::runtime` and HIP device-stream integration tests.
    /// Calls: `HipBuffer::alloc`.
    pub fn alloc_bytes(&self, bytes: usize) -> Result<HipBuffer<u8>, String> {
        HipBuffer::alloc(self, bytes)
    }

    /// Allocate a `HipBuffer<u8>` and synchronously upload `bytes` from host to GPU VRAM.
    ///
    /// Used by: `crate::runtime` and HIP device-stream integration tests.
    /// Calls: `HipBuffer::upload`.
    pub fn upload_bytes(&self, bytes: &[u8]) -> Result<HipBuffer<u8>, String> {
        let (buf, _) = HipBuffer::upload(self, bytes)?;
        Ok(buf)
    }

    /// Enqueue a stream-ordered Host-to-Device (`H2D`) byte copy onto `stream` (falling back to
    /// synchronous `hipMemcpy` only if `hipMemcpyAsync` was absent).
    ///
    /// Used by: `Self::memset_zero_async`, `Self::memset_d32_async`, and `crate::runtime`.
    /// Calls: `HipApi::memcpy_async` or `HipApi::memcpy`.
    pub fn upload_bytes_async(
        &self,
        dst_dev: *mut c_void,
        src_host: &[u8],
        stream: *mut c_void,
    ) -> Result<(), String> {
        if src_host.is_empty() {
            return Ok(());
        }
        if let Some(f) = self.api.memcpy_async {
            let rc = unsafe {
                f(
                    dst_dev,
                    src_host.as_ptr() as *const c_void,
                    src_host.len(),
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    stream,
                )
            };
            if rc != 0 {
                return Err(format!("hipMemcpyAsync H2D failed: rc={}", rc));
            }
            return Ok(());
        }
        let rc = unsafe {
            (self.api.memcpy)(
                dst_dev,
                src_host.as_ptr() as *const c_void,
                src_host.len(),
                HIP_MEMCPY_HOST_TO_DEVICE,
            )
        };
        if rc != 0 {
            return Err(format!("hipMemcpy H2D failed: rc={}", rc));
        }
        Ok(())
    }

    /// Enqueue a stream-ordered Device-to-Host (`D2H`) byte copy onto `stream`.
    ///
    /// Used by: `crate::runtime` and HIP device-stream integration tests.
    /// Calls: `HipApi::memcpy_async` or `HipApi::memcpy`.
    pub fn download_bytes_async(
        &self,
        dst_host: &mut [u8],
        src_dev: *const c_void,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if dst_host.is_empty() {
            return Ok(());
        }
        self.telemetry_d2h_bytes
            .fetch_add(dst_host.len() as u64, Ordering::Relaxed);
        if let Some(f) = self.api.memcpy_async {
            let rc = unsafe {
                f(
                    dst_host.as_mut_ptr() as *mut c_void,
                    src_dev,
                    dst_host.len(),
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    stream,
                )
            };
            if rc != 0 {
                return Err(format!("hipMemcpyAsync D2H failed: rc={}", rc));
            }
            return Ok(());
        }
        let rc = unsafe {
            (self.api.memcpy)(
                dst_host.as_mut_ptr() as *mut c_void,
                src_dev,
                dst_host.len(),
                HIP_MEMCPY_DEVICE_TO_HOST,
            )
        };
        if rc != 0 {
            return Err(format!("hipMemcpy D2H failed: rc={}", rc));
        }
        Ok(())
    }

    /// Enqueue a stream-ordered Device-to-Device (`D2D`) byte copy onto `stream`.
    ///
    /// Used by: `crate::runtime`.
    /// Calls: `HipApi::memcpy_async` or `HipApi::memcpy`.
    pub fn copy_d2d_async(
        &self,
        dst_dev: *mut c_void,
        src_dev: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        if let Some(f) = self.api.memcpy_async {
            let rc = unsafe { f(dst_dev, src_dev, bytes, HIP_MEMCPY_DEVICE_TO_DEVICE, stream) };
            if rc != 0 {
                return Err(format!("hipMemcpyAsync D2D failed: rc={}", rc));
            }
            return Ok(());
        }
        let rc = unsafe { (self.api.memcpy)(dst_dev, src_dev, bytes, HIP_MEMCPY_DEVICE_TO_DEVICE) };
        if rc != 0 {
            return Err(format!("hipMemcpy D2D failed: rc={}", rc));
        }
        Ok(())
    }

    /// Enqueue a stream-ordered strided 2D Device-to-Device (`D2D`) byte copy onto `stream`
    /// (`height` rows of `width_bytes` bytes each from pitch `spitch` into pitch `dpitch`).
    ///
    /// Used by: `Lsi4Runtime::{try_exec_direct_hip, try_exec_v3_hip, exec_linear_strided_desc}`.
    /// Calls: `Self::copy_d2d_async` and `HipApi::memcpy_2d_async`.
    pub fn copy_d2d_2d_async(
        &self,
        dst_dev: *mut c_void,
        dpitch: usize,
        src_dev: *const c_void,
        spitch: usize,
        width_bytes: usize,
        height: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if width_bytes == 0 || height == 0 {
            return Ok(());
        }
        if height == 1 || (dpitch == width_bytes && spitch == width_bytes) {
            return self.copy_d2d_async(dst_dev, src_dev, width_bytes * height, stream);
        }
        if let Some(f2d) = self.api.memcpy_2d_async {
            let rc = unsafe {
                f2d(
                    dst_dev,
                    dpitch,
                    src_dev,
                    spitch,
                    width_bytes,
                    height,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream,
                )
            };
            if rc != 0 {
                return Err(format!("hipMemcpy2DAsync D2D failed: rc={}", rc));
            }
            return Ok(());
        }
        for row in 0..height {
            let d = unsafe { dst_dev.byte_add(row * dpitch) };
            let s = unsafe { src_dev.byte_add(row * spitch) };
            self.copy_d2d_async(d, s, width_bytes, stream)?;
        }
        Ok(())
    }

    /// Zero-fill `bytes` at `dst_dev` asynchronously on `stream` via `hipMemsetAsync`.
    ///
    /// Used by: `Self::launch_exact_funnel_filter_f32` and `crate::runtime`.
    /// Calls: `HipApi::memset_async` or `Self::upload_bytes_async`.
    pub fn memset_zero_async(
        &self,
        dst_dev: *mut c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        if let Some(f) = self.api.memset_async {
            let rc = unsafe { f(dst_dev, 0, bytes, stream) };
            if rc != 0 {
                return Err(format!("hipMemsetAsync failed: rc={}", rc));
            }
            return Ok(());
        }
        let zeros = vec![0u8; bytes];
        self.upload_bytes_async(dst_dev, &zeros, stream)
    }

    /// Fill `count_dwords` 32-bit words at `dst_dev` with `val_u32` asynchronously on `stream`.
    ///
    /// Used by: `Self::launch_exact_funnel_filter_f32` and `crate::runtime`.
    /// Calls: `HipApi::memset_d32_async` or `Self::upload_bytes_async`.
    pub fn memset_d32_async(
        &self,
        dst_dev: *mut c_void,
        val_u32: u32,
        count_dwords: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if count_dwords == 0 {
            return Ok(());
        }
        if let Some(f) = self.api.memset_d32_async {
            let rc = unsafe { f(dst_dev, val_u32 as c_uint, count_dwords, stream) };
            if rc != 0 {
                return Err(format!("hipMemsetD32Async failed: rc={}", rc));
            }
            return Ok(());
        }
        let fill = vec![val_u32; count_dwords];
        self.upload_bytes_async(dst_dev, bytemuck::cast_slice(&fill), stream)
    }

    /// Create a new non-blocking `hipStream_t` (`hipStreamNonBlocking = 1`).
    ///
    /// Used by: Asynchronous stream integration tests in `engine/tests/runtime_parity/`.
    /// Calls: `HipApi::stream_create_with_flags`.
    pub fn stream_create_nonblocking(&self) -> Result<*mut c_void, String> {
        let f = self
            .api
            .stream_create_with_flags
            .ok_or_else(|| "hipStreamCreateWithFlags unavailable".to_string())?;
        let mut s: *mut c_void = ptr::null_mut();
        let rc = unsafe { f(&mut s, 1) };
        if rc != 0 || s.is_null() {
            return Err(format!("hipStreamCreateWithFlags failed: rc={}", rc));
        }
        Ok(s)
    }

    /// Synchronize `stream`, flush and drop its `HipStreamExecWorkspace` keepalive ring, and destroy
    /// the `hipStream_t` handle.
    ///
    /// Lifetime exactness: Calls `HipStreamExecWorkspace::flush_keepalive_sync` and drops all workspace
    /// `HipBuffer` allocations before invoking `hipStreamDestroy`, guaranteeing no asynchronous GPU
    /// kernel or DMA transfer outlives freed Video Random-Access Memory (`VRAM`).
    ///
    /// Used by: Asynchronous stream integration tests in `engine/tests/runtime_parity/`.
    /// Calls: `HipStreamExecWorkspace::flush_keepalive_sync`, `HipApi::stream_synchronize`, and
    /// `HipApi::stream_destroy`.
    pub fn stream_destroy(&self, stream: *mut c_void) -> Result<(), String> {
        if stream.is_null() {
            return Ok(());
        }
        let ws_opt = {
            let mut map = self
                .stream_workspaces
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            map.remove(&(stream as usize))
        };
        let moe_ws_opt = {
            let mut map = self
                .moe_workspaces
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            map.remove(&(stream as usize))
        };
        if let Some(mut ws) = ws_opt {
            ws.flush_keepalive_sync(&self.api, stream);
            drop(ws);
        } else if let Some(sync_fn) = self.api.stream_synchronize {
            unsafe {
                let _ = sync_fn(stream);
            }
        }
        drop(moe_ws_opt);
        {
            let mut st = self.blaslt_state.lock().unwrap_or_else(|e| e.into_inner());
            if st.last_stream == stream as usize {
                st.has_prev_launch = false;
            }
            if st.last_ws_stream == stream as usize {
                st.has_ws_event = false;
            }
        }
        if let Some(f) = self.api.stream_destroy {
            let rc = unsafe { f(stream) };
            if rc != 0 {
                return Err(format!("hipStreamDestroy failed: rc={}", rc));
            }
        }
        Ok(())
    }

    /// Enqueue a GPU command-processor barrier on `stream` waiting for `event` without blocking the host thread.
    ///
    /// Used by: `HipBlasLtState::ensure_stream_order`.
    /// Calls: `HipEvent::wait_on`.
    #[inline]
    pub(crate) fn stream_wait_event(
        &self,
        stream: *mut c_void,
        event: &HipEvent,
    ) -> Result<(), String> {
        event.wait_on(stream)
    }

    /// Retain an uncached `Arc<T>` GPU execution plan or temporary resource (`Arc::strong_count(&plan) == 1`)
    /// inside `stream`'s `HipStreamExecWorkspace::keepalive_ring` until `stream` completes all prior work.
    ///
    /// Lifetime exactness: Cached plans (`Arc::strong_count(&plan) > 1`) remain alive inside `Lsi4Runtime`
    /// plan caches with zero overhead; uniquely owned uncached plans (`strong_count == 1`) are queued
    /// behind a pooled non-timing `HipEvent` on `stream` so their `HipBuffer` allocations are never
    /// `hipFree`d while asynchronous kernels on `stream` are still reading them.
    ///
    /// Used by: `crate::runtime` (`linear_executor`, `funnel_executor`, `embedding_executor`).
    /// Calls: `Arc::strong_count`, `Self::with_stream_workspace`, and
    /// `HipStreamExecWorkspace::retain_until_stream_complete`.
    pub(crate) fn retain_uncached_arc_on_stream<T: std::any::Any + Send + Sync>(
        &self,
        stream: *mut c_void,
        plan: Arc<T>,
    ) {
        if Arc::strong_count(&plan) == 1 {
            let api = Arc::clone(&self.api);
            self.with_stream_workspace(stream, |ws| {
                ws.retain_until_stream_complete(&api, stream, plan);
            });
        }
    }

    /// Synchronize `stream` (or the whole device if `stream` is null) and increment `telemetry_stream_sync_calls`.
    ///
    /// Used by: `HipBlasLtState::ensure_stream_order`, `crate::runtime`, and stream tests.
    /// Calls: `HipApi::stream_synchronize` or `Self::device_synchronize`.
    pub fn stream_synchronize(&self, stream: *mut c_void) -> Result<(), String> {
        if stream.is_null() {
            return self.device_synchronize();
        }
        self.telemetry_stream_sync_calls
            .fetch_add(1, Ordering::Relaxed);
        if let Some(f) = self.api.stream_synchronize {
            let rc = unsafe { f(stream) };
            if rc != 0 {
                return Err(format!("hipStreamSynchronize failed: rc={}", rc));
            }
            return Ok(());
        }
        let rc = unsafe { (self.api.device_synchronize)() };
        if rc != 0 {
            return Err(format!("hipDeviceSynchronize failed: rc={}", rc));
        }
        Ok(())
    }

    /// Synchronize all queues on the active HIP device and increment `telemetry_stream_sync_calls`.
    ///
    /// Used by: `Self::stream_synchronize`, `HipBlasLtState::ensure_stream_order`, and `crate::runtime`.
    /// Calls: `HipApi::device_synchronize`.
    pub fn device_synchronize(&self) -> Result<(), String> {
        self.telemetry_stream_sync_calls
            .fetch_add(1, Ordering::Relaxed);
        let rc = unsafe { (self.api.device_synchronize)() };
        if rc != 0 {
            return Err(format!("hipDeviceSynchronize failed: rc={}", rc));
        }
        Ok(())
    }

    /// Allocate a reusable `HipWorkspace` for benchmark loops.
    ///
    /// Used by: `<Self as GpuVerifyBackend>::create_bench_workspace` and benchmark callers.
    /// Calls: `HipWorkspace::new`.
    pub fn create_workspace(&self) -> Result<HipWorkspace, String> {
        HipWorkspace::new(&self.api)
    }

    /// Unwrap an optional kernel function pointer or return an informative `.hsaco` error string.
    ///
    /// Used by: All `launch_*` and `bench_*_ws` methods on `HipBackend`.
    /// Calls: `Option::ok_or_else`.
    fn require_fn(&self, fopt: Option<*mut c_void>, name: &str) -> Result<*mut c_void, String> {
        fopt.ok_or_else(|| {
            format!(
                "kernel '{}' not loaded in embedded {} HSACO (rebuild HSACO via gpu_amd/build_and_audit.py)",
                name, self.loaded_arch
            )
        })
    }

    /// Enqueue `func` onto `stream` with 3D `grid` and `block` dimensions via `hipModuleLaunchKernel`,
    /// returning `Ok(())` immediately if any grid dimension is zero.
    ///
    /// Used by: `Self::launch_grid` and all stream-ordered `launch_*` methods.
    /// Calls: `HipApi::module_launch_kernel`.
    fn launch_grid_on_stream(
        &self,
        func: *mut c_void,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        stream: *mut c_void,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        let rc = unsafe {
            (self.api.module_launch_kernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(format!("hipModuleLaunchKernel({}) failed: {}", name, rc));
        }
        Ok(())
    }

    /// Enqueue `func` onto the default stream (`NULL`).
    ///
    /// Used by: Standalone v0.1/v0.2 benchmark and dequantization launchers.
    /// Calls: `Self::launch_grid_on_stream`.
    fn launch_grid(
        &self,
        func: *mut c_void,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        self.launch_grid_on_stream(func, name, grid, block, ptr::null_mut(), params)
    }

    /// Run `warmup` untimed launches, synchronize, then measure the mean GPU hardware time across
    /// `iters.max(1)` launches bracketed by `ws.ev_start` and `ws.ev_stop`.
    ///
    /// Used by: All `bench_*_ws` methods on `HipBackend`.
    /// Calls: `HipApi::device_synchronize` and `HipEvent::{record, synchronize, elapsed_ms_since}`.
    fn time_repeated_launches<F>(
        &self,
        ws: &HipWorkspace,
        warmup: usize,
        iters: usize,
        mut launch_once: F,
    ) -> Result<f64, String>
    where
        F: FnMut() -> Result<(), String>,
    {
        let iters_n = iters.max(1);
        for _ in 0..warmup {
            launch_once()?;
        }
        let sync_w = unsafe { (self.api.device_synchronize)() };
        if sync_w != 0 {
            return Err(format!("hipDeviceSynchronize warmup failed: {}", sync_w));
        }

        ws.ev_start.record()?;
        for _ in 0..iters_n {
            launch_once()?;
        }
        ws.ev_stop.record()?;
        ws.ev_stop.synchronize()?;
        let total_ms = ws.ev_stop.elapsed_ms_since(&ws.ev_start)?;
        Ok(total_ms / (iters_n as f64))
    }

    // ---------- Persistent VRAM Weight Uploaders ----------

    /// Validate dimensions and upload `NVFP4` packed nibbles + `UE4M3` block scales to persistent VRAM.
    ///
    /// Used by: `<Self as GpuVerifyBackend>::upload_nvfp4`.
    /// Calls: `validate_nvfp4_upload_dims` and `HipBuffer::upload_raw`.
    pub fn upload_nvfp4_weights(
        &self,
        w_nvfp4_u32: &[u32],
        w_scale_e4m3_pk: &[u32],
        tensor_scale_secondary: f32,
        m: usize,
        k: usize,
    ) -> Result<HipNvfp4Weights, String> {
        validate_nvfp4_upload_dims(w_nvfp4_u32, w_scale_e4m3_pk, m, k)?;
        let (d_w, t0) = HipBuffer::upload_raw(&self.api, w_nvfp4_u32)?;
        let (d_s, t1) = HipBuffer::upload_raw(&self.api, w_scale_e4m3_pk)?;
        let vram_bytes = d_w.byte_len() + d_s.byte_len();
        Ok(HipNvfp4Weights {
            w_nvfp4_u32: d_w,
            w_scale_e4m3_pk: d_s,
            tensor_scale_secondary,
            m: m as u32,
            k: k as u32,
            vram_bytes,
            h2d_ms: t0 + t1,
        })
    }

    /// Validate dimensions and upload `ExactFunnel` Plane-A weights + shared block exponents to VRAM.
    ///
    /// Used by: `<Self as GpuVerifyBackend>::upload_funnel_plane_a`.
    /// Calls: `validate_funnel_plane_a_upload_dims` and `HipBuffer::upload_raw`.
    pub fn upload_funnel_plane_a_weights(
        &self,
        plane_a_i8_packed: &[u32],
        plane_a_exp_max_packed: &[u32],
        m: usize,
        k: usize,
    ) -> Result<HipFunnelPlaneAWeights, String> {
        validate_funnel_plane_a_upload_dims(plane_a_i8_packed, plane_a_exp_max_packed, m, k)?;
        let (d_q, t0) = HipBuffer::upload_raw(&self.api, plane_a_i8_packed)?;
        let (d_e, t1) = HipBuffer::upload_raw(&self.api, plane_a_exp_max_packed)?;
        let vram_bytes = d_q.byte_len() + d_e.byte_len();
        Ok(HipFunnelPlaneAWeights {
            plane_a_i8_packed: d_q,
            plane_a_exp_max_packed: d_e,
            m: m as u32,
            k: k as u32,
            vram_bytes,
            h2d_ms: t0 + t1,
        })
    }

    /// Validate dimensions and upload full-cascade lossless `BF16` planes + CSR sidebands to VRAM.
    ///
    /// Used by: `<Self as GpuVerifyBackend>::upload_full_bf16`.
    /// Calls: `validate_full_bf16_upload_dims` and `HipBuffer::upload_raw`.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_full_bf16_weights(
        &self,
        plane_a_i8_packed: &[u32],
        w_ulo4_u32: &[u32],
        plane_a_exp_max_packed: &[u32],
        row_tail_offsets: &[u32],
        tail_k_indices: &[u32],
        tail_sm8_meta: &[u32],
        row_esc_offsets: &[u32],
        esc_k_indices: &[u32],
        esc_raw_hi16: &[u32],
        m: usize,
        k: usize,
    ) -> Result<HipFullBf16Weights, String> {
        validate_full_bf16_upload_dims(
            plane_a_i8_packed,
            w_ulo4_u32,
            plane_a_exp_max_packed,
            row_tail_offsets,
            tail_k_indices,
            tail_sm8_meta,
            row_esc_offsets,
            esc_k_indices,
            esc_raw_hi16,
            m,
            k,
        )?;

        let (d_q, t0) = HipBuffer::upload_raw(&self.api, plane_a_i8_packed)?;
        let (d_u, t1) = HipBuffer::upload_raw(&self.api, w_ulo4_u32)?;
        let (d_em, t2) = HipBuffer::upload_raw(&self.api, plane_a_exp_max_packed)?;
        let (d_toff, t3) = HipBuffer::upload_raw(&self.api, row_tail_offsets)?;
        let (d_tk, t4) = HipBuffer::upload_raw(&self.api, tail_k_indices)?;
        let (d_tm, t5) = HipBuffer::upload_raw(&self.api, tail_sm8_meta)?;
        let (d_eoff, t6) = HipBuffer::upload_raw(&self.api, row_esc_offsets)?;
        let (d_ek, t7) = HipBuffer::upload_raw(&self.api, esc_k_indices)?;
        let (d_eraw, t8) = HipBuffer::upload_raw(&self.api, esc_raw_hi16)?;

        let vram_bytes = d_q.byte_len()
            + d_u.byte_len()
            + d_em.byte_len()
            + d_toff.byte_len()
            + d_tk.byte_len()
            + d_tm.byte_len()
            + d_eoff.byte_len()
            + d_ek.byte_len()
            + d_eraw.byte_len();

        Ok(HipFullBf16Weights {
            plane_a_i8_packed: d_q,
            w_ulo4_u32: d_u,
            plane_a_exp_max_packed: d_em,
            row_tail_offsets: d_toff,
            tail_k_indices: d_tk,
            tail_sm8_meta: d_tm,
            row_esc_offsets: d_eoff,
            esc_k_indices: d_ek,
            esc_raw_hi16: d_eraw,
            m: m as u32,
            k: k as u32,
            vram_bytes,
            h2d_ms: t0 + t1 + t2 + t3 + t4 + t5 + t6 + t7 + t8,
        })
    }

    /// Validate dimensions and upload packed native `BF16` pairs (`u32`) to persistent VRAM.
    ///
    /// Used by: `<Self as GpuVerifyBackend>::upload_native_bf16`.
    /// Calls: `validate_native_bf16_upload_dims` and `HipBuffer::upload_raw`.
    pub fn upload_native_bf16_weights(
        &self,
        w_bf16_pairs: &[u32],
        m: usize,
        k: usize,
    ) -> Result<HipNativeBf16Weights, String> {
        validate_native_bf16_upload_dims(w_bf16_pairs, m, k)?;
        let (d_w, h2d_ms) = HipBuffer::upload_raw(&self.api, w_bf16_pairs)?;
        let vram_bytes = d_w.byte_len();
        Ok(HipNativeBf16Weights {
            w_bf16_pairs: d_w,
            m: m as u32,
            k: k as u32,
            vram_bytes,
            h2d_ms,
        })
    }

    // ---------- v0.1 Dequant + BAOST-4 SWMMAC GEMM ----------

    /// Execute lossless count-leading-zeros (`CLZ`) `BF16` octave dequantization on GPU (`0` bit mismatches).
    ///
    /// Used by: `<Self as GpuVerifyBackend>::dequant_bf16_verify`.
    /// Calls: `HipBuffer::{alloc_raw, upload_raw, download_vec}`, `HipEvent`, and `Self::launch_grid`.
    pub fn dequant_bf16(&self, bufs: &GpuDequantBuffersBf16) -> Result<(Vec<u16>, f64), String> {
        let (d_p_off, _) = HipBuffer::upload_raw(&self.api, &bufs.block_pass_offsets)?;
        let (d_p_hdr, _) = HipBuffer::upload_raw(&self.api, &bufs.pass_headers)?;
        let (d_p_slc, _) = HipBuffer::upload_raw(&self.api, &bufs.pass_slices)?;
        let (d_e_off, _) = HipBuffer::upload_raw(&self.api, &bufs.block_esc_offsets)?;
        let (d_e_ent, _) = HipBuffer::upload_raw(&self.api, &bufs.esc_entries)?;
        let d_out: HipBuffer<u32> = HipBuffer::alloc_raw(&self.api, bufs.num_pairs as usize)?;

        let mut p0 = d_p_off.ptr;
        let mut p1 = d_p_hdr.ptr;
        let mut p2 = d_p_slc.ptr;
        let mut p3 = d_e_off.ptr;
        let mut p4 = d_e_ent.ptr;
        let mut p5 = d_out.ptr;
        let mut p6 = bufs.num_pairs;

        let mut params: [*mut c_void; 7] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
        ];

        let grid_x = bufs.num_pairs.div_ceil(self.wave_size);
        let ev0 = HipEvent::new(&self.api)?;
        let ev1 = HipEvent::new(&self.api)?;
        unsafe { (self.api.device_synchronize)() };
        ev0.record()?;
        self.launch_grid(
            self.fn_dequant_bf16,
            "lsi4_clz_dequant_bf16",
            (grid_x, 1, 1),
            (self.wave_size, 1, 1),
            &mut params,
        )?;
        ev1.record()?;
        ev1.synchronize()?;
        let elapsed_ms = ev1.elapsed_ms_since(&ev0)?;

        let (pairs_u32, _) = d_out.download_vec()?;
        let mut out_u16 = Vec::with_capacity((bufs.num_pairs as usize) * 2);
        for w in pairs_u32 {
            out_u16.push((w & 0xFFFF) as u16);
            out_u16.push((w >> 16) as u16);
        }
        Ok((out_u16, elapsed_ms))
    }

    /// Execute lossless count-leading-zeros (`CLZ`) `F32` octave dequantization on GPU (`0` bit mismatches).
    ///
    /// Used by: `<Self as GpuVerifyBackend>::dequant_f32_verify`.
    /// Calls: `HipBuffer::{alloc_raw, upload_raw, download_vec}`, `HipEvent`, and `Self::launch_grid`.
    pub fn dequant_f32(&self, bufs: &GpuDequantBuffersF32) -> Result<(Vec<u32>, f64), String> {
        let (d_p_off, _) = HipBuffer::upload_raw(&self.api, &bufs.block_pass_offsets)?;
        let (d_p_hdr, _) = HipBuffer::upload_raw(&self.api, &bufs.pass_headers)?;
        let (d_p_slc, _) = HipBuffer::upload_raw(&self.api, &bufs.pass_slices)?;
        let (d_e_off, _) = HipBuffer::upload_raw(&self.api, &bufs.block_esc_offsets)?;
        let (d_e_idx, _) = HipBuffer::upload_raw(&self.api, &bufs.esc_indices)?;
        let (d_e_raw, _) = HipBuffer::upload_raw(&self.api, &bufs.esc_raw_bits)?;
        let d_out: HipBuffer<u32> = HipBuffer::alloc_raw(&self.api, bufs.num_elems as usize)?;

        let mut p0 = d_p_off.ptr;
        let mut p1 = d_p_hdr.ptr;
        let mut p2 = d_p_slc.ptr;
        let mut p3 = d_e_off.ptr;
        let mut p4 = d_e_idx.ptr;
        let mut p5 = d_e_raw.ptr;
        let mut p6 = d_out.ptr;
        let mut p7 = bufs.num_elems;

        let mut params: [*mut c_void; 8] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
        ];

        let grid_x = bufs.num_elems.div_ceil(self.wave_size);
        let ev0 = HipEvent::new(&self.api)?;
        let ev1 = HipEvent::new(&self.api)?;
        unsafe { (self.api.device_synchronize)() };
        ev0.record()?;
        self.launch_grid(
            self.fn_dequant_f32,
            "lsi4_clz_dequant_f32",
            (grid_x, 1, 1),
            (self.wave_size, 1, 1),
            &mut params,
        )?;
        ev1.record()?;
        ev1.synchronize()?;
        let elapsed_ms = ev1.elapsed_ms_since(&ev0)?;

        let (out_u32, _) = d_out.download_vec()?;
        Ok((out_u32, elapsed_ms))
    }

    /// Execute tiled block-exponent 2-of-4 sparse `INT4` Matrix-Core `GEMM` (`v_swmmac` / `v_smfmac`) on GPU.
    ///
    /// Used by: `<Self as GpuVerifyBackend>::gemm_octave_2of4_clz_verify`.
    /// Calls: `HipBuffer::{alloc_raw, upload_raw, download_vec}`, `HipEvent`, and `Self::launch_grid`.
    pub fn gemm_octave_2of4_clz_f32(
        &self,
        w_gemm: &GpuGemmBuffers,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
    ) -> Result<(Vec<f32>, f64), String> {
        let fn_gemm = self
            .fn_gemm
            .ok_or_else(|| format!("RDNA4 swmmac GEMM kernel not loaded on {}", self.loaded_arch))?;
        assert_eq!(n % 16, 0, "N must be a multiple of 16");

        let (d_tp_off, _) = HipBuffer::upload_raw(&self.api, &w_gemm.tile_pass_offsets)?;
        let (d_tp_ms, _) = HipBuffer::upload_raw(&self.api, &w_gemm.tp_modes_sels)?;
        let (d_tp_exp, _) = HipBuffer::upload_raw(&self.api, &w_gemm.tp_exp_shifts)?;
        let (d_tp_slc, _) = HipBuffer::upload_raw(&self.api, &w_gemm.tp_slices)?;
        let (d_x, _) = HipBuffer::upload_raw(&self.api, x_packed_colmajor)?;
        let (d_e_off, _) = HipBuffer::upload_raw(&self.api, &w_gemm.row_esc_offsets)?;
        let (d_e_k, _) = HipBuffer::upload_raw(&self.api, &w_gemm.esc_k_indices)?;
        let (d_e_w, _) = HipBuffer::upload_raw(&self.api, &w_gemm.esc_w_f32)?;
        let out_elems = (w_gemm.m as usize) * n;
        let d_c: HipBuffer<f32> = HipBuffer::alloc_raw(&self.api, out_elems)?;

        let mut p0 = d_tp_off.ptr;
        let mut p1 = d_tp_ms.ptr;
        let mut p2 = d_tp_exp.ptr;
        let mut p3 = d_tp_slc.ptr;
        let mut p4 = d_x.ptr;
        let mut p5 = d_e_off.ptr;
        let mut p6 = d_e_k.ptr;
        let mut p7 = d_e_w.ptr;
        let mut p8 = d_c.ptr;
        let mut p9 = w_gemm.m;
        let mut p10 = n as u32;
        let mut p11 = w_gemm.k;
        let mut p12 = w_gemm.n_slices;
        let mut p13 = act_scale_exp;

        let mut params: [*mut c_void; 14] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
            &mut p12 as *mut _ as *mut c_void,
            &mut p13 as *mut _ as *mut c_void,
        ];

        let grid_x = (n / 16) as u32;
        let grid_y = w_gemm.m / 16;

        let ev0 = HipEvent::new(&self.api)?;
        let ev1 = HipEvent::new(&self.api)?;
        unsafe { (self.api.device_synchronize)() };
        ev0.record()?;
        self.launch_grid(
            fn_gemm,
            "lsi4_swmmac_octave_2of4_clz_gemm_f32",
            (grid_x, grid_y, 1),
            (32, 1, 1),
            &mut params,
        )?;
        ev1.record()?;
        ev1.synchronize()?;
        let elapsed_ms = ev1.elapsed_ms_since(&ev0)?;

        let (c_host, _) = d_c.download_vec()?;
        Ok((c_host, elapsed_ms))
    }

    // ---------- v0.2 Kernel 4: NVFP4 In-Register SWMMAC GEMM ----------

    /// Enqueue a single device-to-device in-register `NVFP4` Matrix-Core `GEMM` launch.
    ///
    /// Used by: Callers operating directly on pre-allocated `HipBuffer` inputs/outputs.
    /// Calls: `Self::require_fn`, `Self::is_rdna4`, and `Self::launch_grid`.
    pub fn launch_nvfp4_inreg_gemm_f32(
        &self,
        w: &HipNvfp4Weights,
        x_dev: &HipBuffer<u32>,
        c_dev: &mut HipBuffer<f32>,
        n: usize,
        act_scale_exp: i32,
    ) -> Result<(), String> {
        let fptr = self.require_fn(self.fn_nvfp4_inreg_gemm, "lsi4_swmmac_nvfp4_inreg_gemm_f32")?;
        assert!(n > 0);
        assert!(x_dev.len() >= n * ((w.k as usize) / 4));
        assert!(c_dev.len() >= (w.m as usize) * n);

        let mut p0 = w.w_nvfp4_u32.ptr;
        let mut p1 = w.w_scale_e4m3_pk.ptr;
        let mut p2 = w.tensor_scale_secondary;
        let mut p3 = x_dev.ptr;
        let mut p4 = c_dev.ptr;
        let mut p5 = w.m;
        let mut p6 = n as u32;
        let mut p7 = w.k;
        let mut p8 = act_scale_exp;

        let mut params: [*mut c_void; 9] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
        ];

        let grid_x = n.div_ceil(16) as u32;
        if self.is_rdna4() {
            let grid_y = w.m.div_ceil(64);
            self.launch_grid(
                fptr,
                "lsi4_swmmac_nvfp4_inreg_gemm_f32",
                (grid_x, grid_y, 1),
                (128, 1, 1),
                &mut params,
            )
        } else {
            let grid_y = w.m.div_ceil(16);
            self.launch_grid(
                fptr,
                "lsi4_cdna_smfmac_nvfp4_inreg_gemm_f32",
                (grid_x, grid_y, 1),
                (64, 1, 1),
                &mut params,
            )
        }
    }

    /// Benchmark in-register `NVFP4` Matrix-Core `GEMM` on reusable workspace `ws`.
    ///
    /// Used by: `<Self as GpuVerifyBackend>::bench_nvfp4_inreg_gemm_with_ws`.
    /// Calls: `HipWorkspace::{upload_x_u32, ensure_out_f32}`, `Self::time_repeated_launches`, and `HipBuffer::download`.
    #[allow(clippy::too_many_arguments)]
    pub fn bench_nvfp4_inreg_gemm_f32_ws(
        &self,
        ws: &mut HipWorkspace,
        w: &HipNvfp4Weights,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, HipLaunchTiming), String> {
        let h2d_ms = ws.upload_x_u32(&self.api, x_packed_colmajor)?;
        let out_elems = (w.m as usize) * n;
        ws.ensure_out_f32(&self.api, out_elems)?;

        let fptr = self.require_fn(self.fn_nvfp4_inreg_gemm, "lsi4_swmmac_nvfp4_inreg_gemm_f32")?;
        let x_ptr = ws.x_u32.as_ref().unwrap().ptr;
        let c_ptr = ws.out_f32.as_ref().unwrap().ptr;
        let grid_x = n.div_ceil(16) as u32;
        let is_rdna4 = self.is_rdna4();
        let grid_y = if is_rdna4 { w.m.div_ceil(64) } else { w.m.div_ceil(16) };
        let block_x = if is_rdna4 { 128 } else { 64 };

        let kernel_ms = self.time_repeated_launches(ws, warmup, iters, || {
            let mut p0 = w.w_nvfp4_u32.ptr;
            let mut p1 = w.w_scale_e4m3_pk.ptr;
            let mut p2 = w.tensor_scale_secondary;
            let mut p3 = x_ptr;
            let mut p4 = c_ptr;
            let mut p5 = w.m;
            let mut p6 = n as u32;
            let mut p7 = w.k;
            let mut p8 = act_scale_exp;
            let mut params: [*mut c_void; 9] = [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut p4 as *mut _ as *mut c_void,
                &mut p5 as *mut _ as *mut c_void,
                &mut p6 as *mut _ as *mut c_void,
                &mut p7 as *mut _ as *mut c_void,
                &mut p8 as *mut _ as *mut c_void,
            ];
            self.launch_grid(
                fptr,
                "lsi4_swmmac_nvfp4_inreg_gemm_f32",
                (grid_x, grid_y, 1),
                (block_x, 1, 1),
                &mut params,
            )
        })?;

        let mut out = vec![0.0f32; out_elems];
        let d2h_ms = ws.out_f32.as_ref().unwrap().download(&mut out)?;
        Ok((
            out,
            HipLaunchTiming {
                h2d_ms,
                kernel_ms,
                d2h_ms,
            },
        ))
    }

    // ---------- v0.2 Kernel 5: NVFP4 In-Register GEMV ----------

    /// Enqueue a single device-to-device in-register `NVFP4` single-token `GEMV` launch.
    ///
    /// Used by: Callers operating directly on pre-allocated `HipBuffer` inputs/outputs.
    /// Calls: `Self::require_fn` and `Self::launch_grid`.
    pub fn launch_nvfp4_inreg_gemv_f32(
        &self,
        w: &HipNvfp4Weights,
        x_dev: &HipBuffer<f32>,
        y_dev: &mut HipBuffer<f32>,
    ) -> Result<(), String> {
        let fptr = self.require_fn(self.fn_nvfp4_inreg_gemv, "lsi4_nvfp4_inreg_gemv_f32")?;
        assert!(x_dev.len() >= w.k as usize);
        assert!(y_dev.len() >= w.m as usize);

        let mut p0 = w.w_nvfp4_u32.ptr;
        let mut p1 = w.w_scale_e4m3_pk.ptr;
        let mut p2 = w.tensor_scale_secondary;
        let mut p3 = x_dev.ptr;
        let mut p4 = y_dev.ptr;
        let mut p5 = w.m;
        let mut p6 = w.k;

        let mut params: [*mut c_void; 7] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
        ];

        let grid_x = w.m.div_ceil(8);
        self.launch_grid(
            fptr,
            "lsi4_nvfp4_inreg_gemv_f32",
            (grid_x, 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// Benchmark in-register `NVFP4` single-token `GEMV` on reusable workspace `ws`.
    ///
    /// Used by: `<Self as GpuVerifyBackend>::bench_nvfp4_inreg_gemv_with_ws`.
    /// Calls: `HipWorkspace::{upload_x_f32, ensure_out_f32}`, `Self::time_repeated_launches`, and `HipBuffer::download`.
    pub fn bench_nvfp4_inreg_gemv_f32_ws(
        &self,
        ws: &mut HipWorkspace,
        w: &HipNvfp4Weights,
        x_f32: &[f32],
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, HipLaunchTiming), String> {
        assert_eq!(x_f32.len(), w.k as usize);
        let h2d_ms = ws.upload_x_f32(&self.api, x_f32)?;
        let out_elems = w.m as usize;
        ws.ensure_out_f32(&self.api, out_elems)?;

        let fptr = self.require_fn(self.fn_nvfp4_inreg_gemv, "lsi4_nvfp4_inreg_gemv_f32")?;
        let x_ptr = ws.x_f32.as_ref().unwrap().ptr;
        let y_ptr = ws.out_f32.as_ref().unwrap().ptr;
        let grid_x = w.m.div_ceil(8);

        let kernel_ms = self.time_repeated_launches(ws, warmup, iters, || {
            let mut p0 = w.w_nvfp4_u32.ptr;
            let mut p1 = w.w_scale_e4m3_pk.ptr;
            let mut p2 = w.tensor_scale_secondary;
            let mut p3 = x_ptr;
            let mut p4 = y_ptr;
            let mut p5 = w.m;
            let mut p6 = w.k;
            let mut params: [*mut c_void; 7] = [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut p4 as *mut _ as *mut c_void,
                &mut p5 as *mut _ as *mut c_void,
                &mut p6 as *mut _ as *mut c_void,
            ];
            self.launch_grid(
                fptr,
                "lsi4_nvfp4_inreg_gemv_f32",
                (grid_x, 1, 1),
                (256, 1, 1),
                &mut params,
            )
        })?;

        let mut out = vec![0.0f32; out_elems];
        let d2h_ms = ws.out_f32.as_ref().unwrap().download(&mut out)?;
        Ok((
            out,
            HipLaunchTiming {
                h2d_ms,
                kernel_ms,
                d2h_ms,
            },
        ))
    }

    // ---------- v0.2 Kernel 6: Two-Plane ExactFunnel Plane-A SWMMAC GEMM ----------

    /// Enqueue a single device-to-device `ExactFunnel` Plane-A Matrix-Core `GEMM` launch.
    ///
    /// Used by: Callers operating directly on pre-allocated `HipBuffer` inputs/outputs.
    /// Calls: `Self::require_fn`, `Self::is_rdna4`, and `Self::launch_grid`.
    pub fn launch_funnel_plane_a_gemm_f32(
        &self,
        w: &HipFunnelPlaneAWeights,
        x_dev: &HipBuffer<u32>,
        c_dev: &mut HipBuffer<f32>,
        n: usize,
        act_scale_exp: i32,
    ) -> Result<(), String> {
        let fptr = self.require_fn(self.fn_funnel_plane_a_gemm, "lsi4_swmmac_funnel_plane_a_gemm_f32")?;
        assert!(n > 0);
        assert!(x_dev.len() >= n * ((w.k as usize) / 4));
        assert!(c_dev.len() >= (w.m as usize) * n);

        let mut p0 = w.plane_a_i8_packed.ptr;
        let mut p1 = w.plane_a_exp_max_packed.ptr;
        let mut p2 = x_dev.ptr;
        let mut p3 = c_dev.ptr;
        let mut p4 = w.m;
        let mut p5 = n as u32;
        let mut p6 = w.k;
        let mut p7 = act_scale_exp;

        let mut params: [*mut c_void; 8] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
        ];

        let grid_x = n.div_ceil(16) as u32;
        if self.is_rdna4() {
            let grid_y = w.m.div_ceil(64);
            self.launch_grid(
                fptr,
                "lsi4_swmmac_funnel_plane_a_gemm_f32",
                (grid_x, grid_y, 1),
                (128, 1, 1),
                &mut params,
            )
        } else {
            let mut num_k64_tiles = w.k / 64;
            let mut n_u32 = n as u32;
            let mut cdna_params: [*mut c_void; 6] = [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut num_k64_tiles as *mut _ as *mut c_void,
                &mut n_u32 as *mut _ as *mut c_void,
            ];
            let grid_y = w.m.div_ceil(16);
            self.launch_grid(
                fptr,
                "lsi4_cdna_mfma_funnel_plane_a_gemm_f32",
                (grid_x, grid_y, 1),
                (64, 1, 1),
                &mut cdna_params,
            )
        }
    }

    /// Benchmark `ExactFunnel` Plane-A Matrix-Core `GEMM` on reusable workspace `ws`.
    ///
    /// Used by: `<Self as GpuVerifyBackend>::bench_funnel_plane_a_gemm_with_ws`.
    /// Calls: `HipWorkspace::{upload_x_u32, ensure_out_f32}`, `Self::time_repeated_launches`, and `HipBuffer::download`.
    #[allow(clippy::too_many_arguments)]
    pub fn bench_funnel_plane_a_gemm_f32_ws(
        &self,
        ws: &mut HipWorkspace,
        w: &HipFunnelPlaneAWeights,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, HipLaunchTiming), String> {
        let h2d_ms = ws.upload_x_u32(&self.api, x_packed_colmajor)?;
        let out_elems = (w.m as usize) * n;
        ws.ensure_out_f32(&self.api, out_elems)?;

        let fptr = self.require_fn(self.fn_funnel_plane_a_gemm, "lsi4_swmmac_funnel_plane_a_gemm_f32")?;
        let x_ptr = ws.x_u32.as_ref().unwrap().ptr;
        let c_ptr = ws.out_f32.as_ref().unwrap().ptr;
        let grid_x = n.div_ceil(16) as u32;
        let is_rdna4 = self.is_rdna4();
        let grid_y = if is_rdna4 { w.m.div_ceil(64) } else { w.m.div_ceil(16) };

        let kernel_ms = self.time_repeated_launches(ws, warmup, iters, || {
            let mut p0 = w.plane_a_i8_packed.ptr;
            let mut p1 = w.plane_a_exp_max_packed.ptr;
            let mut p2 = x_ptr;
            let mut p3 = c_ptr;
            if is_rdna4 {
                let mut p4 = w.m;
                let mut p5 = n as u32;
                let mut p6 = w.k;
                let mut p7 = act_scale_exp;
                let mut params: [*mut c_void; 8] = [
                    &mut p0 as *mut _ as *mut c_void,
                    &mut p1 as *mut _ as *mut c_void,
                    &mut p2 as *mut _ as *mut c_void,
                    &mut p3 as *mut _ as *mut c_void,
                    &mut p4 as *mut _ as *mut c_void,
                    &mut p5 as *mut _ as *mut c_void,
                    &mut p6 as *mut _ as *mut c_void,
                    &mut p7 as *mut _ as *mut c_void,
                ];
                self.launch_grid(
                    fptr,
                    "lsi4_swmmac_funnel_plane_a_gemm_f32",
                    (grid_x, grid_y, 1),
                    (128, 1, 1),
                    &mut params,
                )
            } else {
                let mut num_k64_tiles = w.k / 64;
                let mut n_u32 = n as u32;
                let mut params: [*mut c_void; 6] = [
                    &mut p0 as *mut _ as *mut c_void,
                    &mut p1 as *mut _ as *mut c_void,
                    &mut p2 as *mut _ as *mut c_void,
                    &mut p3 as *mut _ as *mut c_void,
                    &mut num_k64_tiles as *mut _ as *mut c_void,
                    &mut n_u32 as *mut _ as *mut c_void,
                ];
                self.launch_grid(
                    fptr,
                    "lsi4_cdna_mfma_funnel_plane_a_gemm_f32",
                    (grid_x, grid_y, 1),
                    (64, 1, 1),
                    &mut params,
                )
            }
        })?;

        let mut out = vec![0.0f32; out_elems];
        let d2h_ms = ws.out_f32.as_ref().unwrap().download(&mut out)?;
        Ok((
            out,
            HipLaunchTiming {
                h2d_ms,
                kernel_ms,
                d2h_ms,
            },
        ))
    }

    // ---------- v0.2 Kernel 7: Multi-Tier Full-Cascade BF16 Interior GEMM ----------

    /// Enqueue a single device-to-device full-cascade lossless `BF16` Matrix-Core `GEMM` launch.
    ///
    /// Used by: Callers operating directly on pre-allocated `HipBuffer` inputs/outputs.
    /// Calls: `Self::require_fn` and `Self::launch_grid`.
    pub fn launch_full_bf16_gemm_f32(
        &self,
        w: &HipFullBf16Weights,
        x_dev: &HipBuffer<u32>,
        c_dev: &mut HipBuffer<f32>,
        n: usize,
        act_scale_exp: i32,
    ) -> Result<(), String> {
        let fptr = self.require_fn(
            self.fn_full_bf16_gemm,
            "lsi4_swmmac_full_bf16_gemm_f32",
        )?;
        assert!(n > 0);
        assert!(x_dev.len() >= n * ((w.k as usize) / 4));
        assert!(c_dev.len() >= (w.m as usize) * n);

        let mut p0 = w.plane_a_i8_packed.ptr;
        let mut p1 = w.w_ulo4_u32.ptr;
        let mut p2 = w.plane_a_exp_max_packed.ptr;
        let mut p3 = x_dev.ptr;
        let mut p4 = w.row_tail_offsets.ptr;
        let mut p5 = w.tail_k_indices.ptr;
        let mut p6 = w.tail_sm8_meta.ptr;
        let mut p7 = w.row_esc_offsets.ptr;
        let mut p8 = w.esc_k_indices.ptr;
        let mut p9 = w.esc_raw_hi16.ptr;
        let mut p10 = c_dev.ptr;
        let mut p11 = w.m;
        let mut p12 = n as u32;
        let mut p13 = w.k;
        let mut p14 = act_scale_exp;

        let mut params: [*mut c_void; 15] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
            &mut p12 as *mut _ as *mut c_void,
            &mut p13 as *mut _ as *mut c_void,
            &mut p14 as *mut _ as *mut c_void,
        ];

        let grid_x = n.div_ceil(16) as u32;
        let grid_y = w.m.div_ceil(64);
        self.launch_grid(
            fptr,
            "lsi4_swmmac_full_bf16_gemm_f32",
            (grid_x, grid_y, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// Benchmark full-cascade lossless `BF16` Matrix-Core `GEMM` on reusable workspace `ws`.
    ///
    /// Used by: `<Self as GpuVerifyBackend>::bench_full_bf16_gemm_with_ws`.
    /// Calls: `HipWorkspace::{upload_x_u32, ensure_out_f32}`, `Self::time_repeated_launches`, and `HipBuffer::download`.
    #[allow(clippy::too_many_arguments)]
    pub fn bench_full_bf16_gemm_f32_ws(
        &self,
        ws: &mut HipWorkspace,
        w: &HipFullBf16Weights,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, HipLaunchTiming), String> {
        let h2d_ms = ws.upload_x_u32(&self.api, x_packed_colmajor)?;
        let out_elems = (w.m as usize) * n;
        ws.ensure_out_f32(&self.api, out_elems)?;

        let fptr = self.require_fn(
            self.fn_full_bf16_gemm,
            "lsi4_swmmac_full_bf16_gemm_f32",
        )?;
        let x_ptr = ws.x_u32.as_ref().unwrap().ptr;
        let c_ptr = ws.out_f32.as_ref().unwrap().ptr;
        let grid_x = n.div_ceil(16) as u32;
        let grid_y = w.m.div_ceil(64);

        let kernel_ms = self.time_repeated_launches(ws, warmup, iters, || {
            let mut p0 = w.plane_a_i8_packed.ptr;
            let mut p1 = w.w_ulo4_u32.ptr;
            let mut p2 = w.plane_a_exp_max_packed.ptr;
            let mut p3 = x_ptr;
            let mut p4 = w.row_tail_offsets.ptr;
            let mut p5 = w.tail_k_indices.ptr;
            let mut p6 = w.tail_sm8_meta.ptr;
            let mut p7 = w.row_esc_offsets.ptr;
            let mut p8 = w.esc_k_indices.ptr;
            let mut p9 = w.esc_raw_hi16.ptr;
            let mut p10 = c_ptr;
            let mut p11 = w.m;
            let mut p12 = n as u32;
            let mut p13 = w.k;
            let mut p14 = act_scale_exp;
            let mut params: [*mut c_void; 15] = [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut p4 as *mut _ as *mut c_void,
                &mut p5 as *mut _ as *mut c_void,
                &mut p6 as *mut _ as *mut c_void,
                &mut p7 as *mut _ as *mut c_void,
                &mut p8 as *mut _ as *mut c_void,
                &mut p9 as *mut _ as *mut c_void,
                &mut p10 as *mut _ as *mut c_void,
                &mut p11 as *mut _ as *mut c_void,
                &mut p12 as *mut _ as *mut c_void,
                &mut p13 as *mut _ as *mut c_void,
                &mut p14 as *mut _ as *mut c_void,
            ];
            self.launch_grid(
                fptr,
                "lsi4_swmmac_full_bf16_gemm_f32",
                (grid_x, grid_y, 1),
                (128, 1, 1),
                &mut params,
            )
        })?;

        let mut out = vec![0.0f32; out_elems];
        let d2h_ms = ws.out_f32.as_ref().unwrap().download(&mut out)?;
        Ok((
            out,
            HipLaunchTiming {
                h2d_ms,
                kernel_ms,
                d2h_ms,
            },
        ))
    }

    // ---------- v0.2 Kernel 8: Two-Plane ExactFunnel Plane-A Decode GEMV ----------

    /// Enqueue a single device-to-device `ExactFunnel` Plane-A single-token decode `GEMV` launch.
    ///
    /// Used by: Callers operating directly on pre-allocated `HipBuffer` inputs/outputs.
    /// Calls: `Self::require_fn` and `Self::launch_grid`.
    pub fn launch_funnel_gemv_f32(
        &self,
        w: &HipFunnelPlaneAWeights,
        x_dev: &HipBuffer<f32>,
        y_dev: &mut HipBuffer<f32>,
    ) -> Result<(), String> {
        let fptr = self.require_fn(self.fn_funnel_gemv, "lsi4_funnel_gemv_f32")?;
        assert!(x_dev.len() >= w.k as usize);
        assert!(y_dev.len() >= w.m as usize);

        let mut p0 = w.plane_a_i8_packed.ptr;
        let mut p1 = w.plane_a_exp_max_packed.ptr;
        let mut p2 = x_dev.ptr;
        let mut p3 = y_dev.ptr;
        let mut p4 = w.m;
        let mut p5 = w.k;

        let mut params: [*mut c_void; 6] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
        ];

        let grid_x = w.m.div_ceil(8);
        self.launch_grid(
            fptr,
            "lsi4_funnel_gemv_f32",
            (grid_x, 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// Benchmark `ExactFunnel` Plane-A single-token decode `GEMV` on reusable workspace `ws`.
    ///
    /// Used by: `<Self as GpuVerifyBackend>::bench_funnel_gemv_with_ws`.
    /// Calls: `HipWorkspace::{upload_x_f32, ensure_out_f32}`, `Self::time_repeated_launches`, and `HipBuffer::download`.
    pub fn bench_funnel_gemv_f32_ws(
        &self,
        ws: &mut HipWorkspace,
        w: &HipFunnelPlaneAWeights,
        x_f32: &[f32],
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, HipLaunchTiming), String> {
        assert_eq!(x_f32.len(), w.k as usize);
        let h2d_ms = ws.upload_x_f32(&self.api, x_f32)?;
        let out_elems = w.m as usize;
        ws.ensure_out_f32(&self.api, out_elems)?;

        let fptr = self.require_fn(self.fn_funnel_gemv, "lsi4_funnel_gemv_f32")?;
        let x_ptr = ws.x_f32.as_ref().unwrap().ptr;
        let y_ptr = ws.out_f32.as_ref().unwrap().ptr;
        let grid_x = w.m.div_ceil(8);

        let kernel_ms = self.time_repeated_launches(ws, warmup, iters, || {
            let mut p0 = w.plane_a_i8_packed.ptr;
            let mut p1 = w.plane_a_exp_max_packed.ptr;
            let mut p2 = x_ptr;
            let mut p3 = y_ptr;
            let mut p4 = w.m;
            let mut p5 = w.k;
            let mut params: [*mut c_void; 6] = [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut p4 as *mut _ as *mut c_void,
                &mut p5 as *mut _ as *mut c_void,
            ];
            self.launch_grid(
                fptr,
                "lsi4_funnel_gemv_f32",
                (grid_x, 1, 1),
                (256, 1, 1),
                &mut params,
            )
        })?;

        let mut out = vec![0.0f32; out_elems];
        let d2h_ms = ws.out_f32.as_ref().unwrap().download(&mut out)?;
        Ok((
            out,
            HipLaunchTiming {
                h2d_ms,
                kernel_ms,
                d2h_ms,
            },
        ))
    }

    // ---------- v0.2 Kernel 9: Native BF16 Decode GEMV Baseline ----------

    /// Enqueue a single device-to-device native `BF16` baseline decode `GEMV` launch.
    ///
    /// Used by: Callers operating directly on pre-allocated `HipBuffer` inputs/outputs.
    /// Calls: `Self::require_fn` and `Self::launch_grid`.
    pub fn launch_native_bf16_gemv_f32(
        &self,
        w: &HipNativeBf16Weights,
        x_dev: &HipBuffer<f32>,
        y_dev: &mut HipBuffer<f32>,
    ) -> Result<(), String> {
        let fptr = self.require_fn(self.fn_native_bf16_gemv, "lsi4_native_bf16_gemv_f32")?;
        assert!(x_dev.len() >= w.k as usize);
        assert!(y_dev.len() >= w.m as usize);

        let mut p0 = w.w_bf16_pairs.ptr;
        let mut p1 = x_dev.ptr;
        let mut p2 = y_dev.ptr;
        let mut p3 = w.m;
        let mut p4 = w.k;

        let mut params: [*mut c_void; 5] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
        ];

        let grid_x = w.m.div_ceil(8);
        self.launch_grid(
            fptr,
            "lsi4_native_bf16_gemv_f32",
            (grid_x, 1, 1),
            (256, 1, 1),
            &mut params,
        )
    }

    /// Benchmark native `BF16` baseline single-token decode `GEMV` on reusable workspace `ws`.
    ///
    /// Used by: `<Self as GpuVerifyBackend>::bench_native_bf16_gemv_with_ws`.
    /// Calls: `HipWorkspace::{upload_x_f32, ensure_out_f32}`, `Self::time_repeated_launches`, and `HipBuffer::download`.
    pub fn bench_native_bf16_gemv_f32_ws(
        &self,
        ws: &mut HipWorkspace,
        w: &HipNativeBf16Weights,
        x_f32: &[f32],
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, HipLaunchTiming), String> {
        assert_eq!(x_f32.len(), w.k as usize);
        let h2d_ms = ws.upload_x_f32(&self.api, x_f32)?;
        let out_elems = w.m as usize;
        ws.ensure_out_f32(&self.api, out_elems)?;

        let fptr = self.require_fn(self.fn_native_bf16_gemv, "lsi4_native_bf16_gemv_f32")?;
        let x_ptr = ws.x_f32.as_ref().unwrap().ptr;
        let y_ptr = ws.out_f32.as_ref().unwrap().ptr;
        let grid_x = w.m.div_ceil(8);

        let kernel_ms = self.time_repeated_launches(ws, warmup, iters, || {
            let mut p0 = w.w_bf16_pairs.ptr;
            let mut p1 = x_ptr;
            let mut p2 = y_ptr;
            let mut p3 = w.m;
            let mut p4 = w.k;
            let mut params: [*mut c_void; 5] = [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut p4 as *mut _ as *mut c_void,
            ];
            self.launch_grid(
                fptr,
                "lsi4_native_bf16_gemv_f32",
                (grid_x, 1, 1),
                (256, 1, 1),
                &mut params,
            )
        })?;

        let mut out = vec![0.0f32; out_elems];
        let d2h_ms = ws.out_f32.as_ref().unwrap().download(&mut out)?;
        Ok((
            out,
            HipLaunchTiming {
                h2d_ms,
                kernel_ms,
                d2h_ms,
            },
        ))
    }

    // ---------- v0.2 Kernel 10: Native BF16 Tiled LDS GEMM Baseline ----------

    /// Enqueue a single device-to-device native `BF16` baseline tiled `GEMM` launch.
    ///
    /// Used by: Callers operating directly on pre-allocated `HipBuffer` inputs/outputs.
    /// Calls: `Self::require_fn` and `Self::launch_grid`.
    pub fn launch_native_bf16_gemm_f32(
        &self,
        w: &HipNativeBf16Weights,
        x_dev: &HipBuffer<u32>,
        c_dev: &mut HipBuffer<f32>,
        n: usize,
        act_scale_exp: i32,
    ) -> Result<(), String> {
        let fptr = self.require_fn(self.fn_native_bf16_gemm, "lsi4_native_bf16_gemm_f32")?;
        assert!(n > 0);
        assert!(x_dev.len() >= n * ((w.k as usize) / 4));
        assert!(c_dev.len() >= (w.m as usize) * n);

        let mut p0 = w.w_bf16_pairs.ptr;
        let mut p1 = x_dev.ptr;
        let mut p2 = c_dev.ptr;
        let mut p3 = w.m;
        let mut p4 = n as u32;
        let mut p5 = w.k;
        let mut p6 = act_scale_exp;

        let mut params: [*mut c_void; 7] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
        ];

        let grid_x = n.div_ceil(16) as u32;
        let grid_y = w.m.div_ceil(64);
        self.launch_grid(
            fptr,
            "lsi4_native_bf16_gemm_f32",
            (grid_x, grid_y, 1),
            (128, 1, 1),
            &mut params,
        )
    }

    /// Benchmark native `BF16` baseline tiled `GEMM` on reusable workspace `ws`.
    ///
    /// Used by: `<Self as GpuVerifyBackend>::bench_native_bf16_gemm_with_ws`.
    /// Calls: `HipWorkspace::{upload_x_u32, ensure_out_f32}`, `Self::time_repeated_launches`, and `HipBuffer::download`.
    #[allow(clippy::too_many_arguments)]
    pub fn bench_native_bf16_gemm_f32_ws(
        &self,
        ws: &mut HipWorkspace,
        w: &HipNativeBf16Weights,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, HipLaunchTiming), String> {
        let h2d_ms = ws.upload_x_u32(&self.api, x_packed_colmajor)?;
        let out_elems = (w.m as usize) * n;
        ws.ensure_out_f32(&self.api, out_elems)?;

        let fptr = self.require_fn(self.fn_native_bf16_gemm, "lsi4_native_bf16_gemm_f32")?;
        let x_ptr = ws.x_u32.as_ref().unwrap().ptr;
        let c_ptr = ws.out_f32.as_ref().unwrap().ptr;
        let grid_x = n.div_ceil(16) as u32;
        let grid_y = w.m.div_ceil(64);

        let kernel_ms = self.time_repeated_launches(ws, warmup, iters, || {
            let mut p0 = w.w_bf16_pairs.ptr;
            let mut p1 = x_ptr;
            let mut p2 = c_ptr;
            let mut p3 = w.m;
            let mut p4 = n as u32;
            let mut p5 = w.k;
            let mut p6 = act_scale_exp;
            let mut params: [*mut c_void; 7] = [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut p4 as *mut _ as *mut c_void,
                &mut p5 as *mut _ as *mut c_void,
                &mut p6 as *mut _ as *mut c_void,
            ];
            self.launch_grid(
                fptr,
                "lsi4_native_bf16_gemm_f32",
                (grid_x, grid_y, 1),
                (128, 1, 1),
                &mut params,
            )
        })?;

        let mut out = vec![0.0f32; out_elems];
        let d2h_ms = ws.out_f32.as_ref().unwrap().download(&mut out)?;
        Ok((
            out,
            HipLaunchTiming {
                h2d_ms,
                kernel_ms,
                d2h_ms,
            },
        ))
    }

    // ---------- v0.3 Arbitrary-(M, N, K) Multi-Tier Zero-Copy Stream Launchers ----------

    /// Launch the online 64-point Walsh-Hadamard (`H_64`) / 16-point Kronecker (`K_16`) floating-point
    /// activation transform kernel on `stream`.
    ///
    /// Used by: `crate::runtime`.
    /// Calls: `Self::require_fn`, `Self::is_rdna4`, and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_h64_act_transform_f32(
        &self,
        x_in_ptr: *const c_void,
        sign_mask_ptr: *const c_void,
        sign_seed_u64: u64,
        out_f32_ptr: *mut c_void,
        n_tokens: u32,
        k: u32,
        k_out_stride: u32,
        act_dtype: u32,
        transform_kind: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let fptr = self.require_fn(self.fn_h64_act_transform, "h64_act_transform_f32")?;
        if n_tokens == 0 || k == 0 {
            return Ok(());
        }
        let mut p0 = x_in_ptr as *mut c_void;
        let mut p1 = sign_mask_ptr as *mut c_void;
        let mut p2 = sign_seed_u64;
        let mut p3 = out_f32_ptr;
        let mut p4 = n_tokens;
        let mut p5 = k;
        let mut p6 = k_out_stride;
        let mut p7 = act_dtype;
        let mut p8 = transform_kind;
        let mut params: [*mut c_void; 9] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
        ];
        let grid_x = k.div_ceil(64);
        let block_x = if self.is_rdna4() { 32 } else { 64 };
        self.launch_grid_on_stream(
            fptr,
            "h64_act_transform_f32",
            (grid_x, n_tokens, 1),
            (block_x, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Launch internal RDNA 4 / CDNA pure-integer raw/companion/activation unpacker (`lsi4_{rdna4,cdna}_dequant_raw_to_f32`).
    ///
    /// Used by: `Self::rdna4_dequant_and_hipblaslt_f32`, `Self::launch_any_float_gemm_f32`, and
    /// `Self::launch_any_int_fp4_gemm_f32`.
    /// Calls: `Self::require_fn` and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    fn launch_rdna4_dequant_raw_to_f32(
        &self,
        w_ptr: *const c_void,
        scale_ptr: *const c_void,
        aux0_ptr: *const c_void,
        g_idx_ptr: *const c_void,
        block_tiers_ptr: *const c_void,
        out_f32_ptr: *mut c_void,
        tensor_scale_secondary: f32,
        row_offset: u32,
        rows: u32,
        m_total: u32,
        cols: u32,
        dtypes_packed: u32,
        scale_cfg: u32,
        group_size: u32,
        scale_cols: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let fptr = self.require_fn(self.fn_rdna4_dequant_raw_to_f32, "lsi4_rdna4_dequant_raw_to_f32")?;
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let mut p0 = w_ptr as *mut c_void;
        let mut p1 = scale_ptr as *mut c_void;
        let mut p2 = aux0_ptr as *mut c_void;
        let mut p3 = g_idx_ptr as *mut c_void;
        let mut p4 = block_tiers_ptr as *mut c_void;
        let mut p5 = out_f32_ptr;
        let mut p6 = tensor_scale_secondary;
        let mut p7 = row_offset;
        let mut p8 = rows;
        let mut p9 = m_total;
        let mut p10 = cols;
        let mut p11 = dtypes_packed;
        let mut p12 = scale_cfg;
        let mut p13 = group_size;
        let mut p14 = scale_cols;
        let mut params: [*mut c_void; 15] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
            &mut p12 as *mut _ as *mut c_void,
            &mut p13 as *mut _ as *mut c_void,
            &mut p14 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(
            fptr,
            "lsi4_rdna4_dequant_raw_to_f32",
            (cols.div_ceil(256), rows, 1),
            (256, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Launch internal RDNA 4 / CDNA pure-integer multi-tier unpacker / native `SwiGLU` / MoE `NAT_CSR`
    /// sticky merge (`lsi4_{rdna4,cdna}_dequant_tier_to_f32`).
    ///
    /// Used by: `Self::launch_any_dual_int4_gemm_f32`, `Self::launch_any_t1_sparse_int4_gemm_f32`,
    /// `Lsi4Runtime::launch_moe_nat_csr_merge_hip`, and `Lsi4Runtime::exec_moe_experts_plan`.
    /// Calls: `Self::require_fn` and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_rdna4_dequant_tier_to_f32(
        &self,
        w_ptr: *const c_void,
        scale_ptr: *const c_void,
        aux0_ptr: *const c_void,
        block_tiers_ptr: *const c_void,
        out_f32_ptr: *mut c_void,
        tensor_scale_secondary: f32,
        row_offset: u32,
        rows: u32,
        cols: u32,
        dtypes_packed: u32,
        active_tier: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let fptr =
            self.require_fn(self.fn_rdna4_dequant_tier_to_f32, "lsi4_rdna4_dequant_tier_to_f32")?;
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let mut p0 = w_ptr as *mut c_void;
        let mut p1 = scale_ptr as *mut c_void;
        let mut p2 = aux0_ptr as *mut c_void;
        let mut p3 = block_tiers_ptr as *mut c_void;
        let mut p4 = out_f32_ptr;
        let mut p5 = tensor_scale_secondary;
        let mut p6 = row_offset;
        let mut p7 = rows;
        let mut p8 = cols;
        let mut p9 = dtypes_packed;
        let mut p10 = active_tier;
        let mut params: [*mut c_void; 11] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(
            fptr,
            "lsi4_rdna4_dequant_tier_to_f32",
            (cols.div_ceil(256), rows, 1),
            (256, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Execute an arbitrary-shape unquantizable/fallback RDNA 4 / CDNA projection via normal `hipBLASLt`
    /// (`HIP_R_32F` SGEMM over bounded `<= 1024`-row chunks, `0` custom VALU GEMM fallback kernels).
    ///
    /// Used by: `Self::{launch_any_float_gemm_f32, launch_any_int_fp4_gemm_f32, launch_any_dual_int4_gemm_f32, launch_any_t1_sparse_int4_gemm_f32}`.
    /// Calls: `Self::with_moe_workspace`, `HipMoeStreamWorkspace::ensure_buf`, `Self::launch_rdna4_dequant_raw_to_f32`,
    /// `Self::blaslt_lock`, and `Self::hipblaslt_matmul_with_state_ex`.
    #[allow(clippy::too_many_arguments)]
    fn rdna4_dequant_and_hipblaslt_f32<F>(
        &self,
        x_ptr: *const c_void,
        c_out_ptr: *mut c_void,
        m: u32,
        n: u32,
        k: u32,
        x_dtype: u32,
        acc_mode: u32,
        stream: *mut c_void,
        mut unpack_chunk: F,
    ) -> Result<(), String>
    where
        F: FnMut(u32, u32, *mut c_void) -> Result<(), String>,
    {
        const CHUNK_ROWS: u32 = 1024;
        let chunk_cap = m.min(CHUNK_ROWS) as usize;
        self.with_moe_workspace(stream, |mws| {
            let x_f32_dev: *const c_void = if x_dtype == u32::from(LSI4_DTYPE_F32) {
                x_ptr
            } else {
                let xp = HipMoeStreamWorkspace::ensure_buf(
                    &mut mws.d_dequant_x_f32,
                    &self.api,
                    (n as usize) * (k as usize),
                )? as *mut c_void;
                let dt_pk = (x_dtype & 0xFF) | (4u32 << 24);
                self.launch_rdna4_dequant_raw_to_f32(
                    x_ptr,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    xp,
                    1.0,
                    0,
                    n,
                    n,
                    k,
                    dt_pk,
                    0,
                    16,
                    0,
                    stream,
                )?;
                xp as *const c_void
            };
            let w_f32_dev = HipMoeStreamWorkspace::ensure_buf(
                &mut mws.d_dequant_w_f32,
                &self.api,
                chunk_cap * (k as usize),
            )? as *mut c_void;
            let c_tmp_dev = if acc_mode != 0 {
                HipMoeStreamWorkspace::ensure_buf(
                    &mut mws.d_dequant_c_tmp,
                    &self.api,
                    chunk_cap * (n as usize),
                )? as *mut c_void
            } else {
                ptr::null_mut()
            };

            let mut r0 = 0u32;
            while r0 < m {
                let cm = (m - r0).min(CHUNK_ROWS);
                unpack_chunk(r0, cm, w_f32_dev)?;
                let (dst_ptr, ld_cd) = if acc_mode != 0 {
                    (c_tmp_dev, cm as usize)
                } else {
                    (unsafe { c_out_ptr.byte_add((r0 as usize) * 4) }, m as usize)
                };
                let ok = {
                    let mut st = self.blaslt_lock();
                    self.hipblaslt_matmul_with_state_ex(
                        &mut st,
                        w_f32_dev as *const c_void,
                        x_f32_dev,
                        dst_ptr,
                        ptr::null(),
                        cm as usize,
                        n as usize,
                        k as usize,
                        ld_cd,
                        HIPBLAS_COMPUTE_32F,
                        HIP_R_32F,
                        HIP_R_32F,
                        HIP_R_32F,
                        HIP_R_32F,
                        1.0,
                        256 * 1024 * 1024,
                        stream,
                    )?
                };
                if !ok {
                    return Err(format!(
                        "hipBLASLt SGEMM unavailable for RDNA 4 native fallback (m={}, n={}, k={})",
                        cm, n, k
                    ));
                }
                if acc_mode != 0 {
                    self.launch_rdna4_dequant_raw_to_f32(
                        ptr::null(),
                        ptr::null(),
                        c_tmp_dev as *const c_void,
                        ptr::null(),
                        ptr::null(),
                        c_out_ptr,
                        1.0,
                        r0,
                        n,
                        m,
                        cm,
                        5u32 << 24,
                        0,
                        16,
                        0,
                        stream,
                    )?;
                }
                r0 += cm;
            }
            Ok(())
        })
    }

    /// Execute arbitrary-shape floating-point (`FP8`, `BF16`, `FP16`, `FP32`) `GEMM` on `stream` via
    /// direct `hipBLASLt` (when unscaled and dtype-matched) or `lsi4_{rdna4,cdna}_dequant_raw_to_f32`
    /// unpacking into `hipBLASLt` (`0` custom VALU GEMM fallback kernels).
    ///
    /// Used by: `crate::runtime::{linear_executor, moe_executor}`.
    /// Calls: `Self::blaslt_lock`, `Self::hipblaslt_matmul_with_state_ex`,
    /// `Self::rdna4_dequant_and_hipblaslt_f32`, and `Self::launch_rdna4_dequant_raw_to_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_any_float_gemm_f32(
        &self,
        w_ptr: *const c_void,
        scale_ptr: *const c_void,
        block_tiers_ptr: *const c_void,
        x_ptr: *const c_void,
        c_out_ptr: *mut c_void,
        tensor_scale_secondary: f32,
        m: u32,
        n: u32,
        k: u32,
        w_dtype: u32,
        x_dtype: u32,
        scale_dtype: u32,
        scale_mode: u32,
        group_size: u32,
        scale_cols: u32,
        active_tier: u32,
        acc_mode: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if (scale_ptr.is_null() || scale_mode == 0)
            && block_tiers_ptr.is_null()
            && acc_mode == 0
            && w_dtype == x_dtype
        {
            let ab_opt = if w_dtype == u32::from(LSI4_DTYPE_BF16) {
                Some(HIP_R_16BF)
            } else if w_dtype == u32::from(LSI4_DTYPE_F16) {
                Some(HIP_R_16F)
            } else if w_dtype == u32::from(LSI4_DTYPE_F32) {
                Some(HIP_R_32F)
            } else {
                None
            };
            if let Some(ab_type) = ab_opt {
                let ok = {
                    let mut st = self.blaslt_lock();
                    self.hipblaslt_matmul_with_state_ex(
                        &mut st,
                        w_ptr,
                        x_ptr,
                        c_out_ptr,
                        ptr::null(),
                        m as usize,
                        n as usize,
                        k as usize,
                        m as usize,
                        HIPBLAS_COMPUTE_32F,
                        HIP_R_32F,
                        ab_type,
                        HIP_R_32F,
                        HIP_R_32F,
                        tensor_scale_secondary,
                        256 * 1024 * 1024,
                        stream,
                    )?
                };
                if ok {
                    return Ok(());
                }
            }
        }
        let dt_pk = (w_dtype & 0xFF) | ((scale_dtype & 0xFF) << 8);
        let sc_cfg = (scale_mode & 0xFF) | ((active_tier & 0xFF) << 8);
        self.rdna4_dequant_and_hipblaslt_f32(
            x_ptr,
            c_out_ptr,
            m,
            n,
            k,
            x_dtype,
            acc_mode,
            stream,
            |r0, cm, w_f32_dev| {
                self.launch_rdna4_dequant_raw_to_f32(
                    w_ptr,
                    scale_ptr,
                    ptr::null(),
                    ptr::null(),
                    block_tiers_ptr,
                    w_f32_dev,
                    tensor_scale_secondary,
                    r0,
                    cm,
                    m,
                    k,
                    dt_pk,
                    sc_cfg,
                    group_size,
                    scale_cols,
                    stream,
                )
            },
        )
    }

    /// Launch arbitrary-shape IEEE-754 64-bit double-precision (`F64`) `GEMM` on `stream`.
    ///
    /// Used by: `crate::runtime`.
    /// Calls: None (`F64` executes on the exact host IEEE-754 binary64 path).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_any_f64_gemm_f32(
        &self,
        w_f64_ptr: *const c_void,
        block_tiers_ptr: *const c_void,
        x_ptr: *const c_void,
        c_out_ptr: *mut c_void,
        tensor_scale_secondary: f32,
        m: u32,
        n: u32,
        k: u32,
        x_dtype: u32,
        active_tier: u32,
        acc_mode: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let _ = (
            w_f64_ptr,
            block_tiers_ptr,
            x_ptr,
            c_out_ptr,
            tensor_scale_secondary,
            x_dtype,
            active_tier,
            acc_mode,
            stream,
        );
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        Err("F64 linear executes on exact host IEEE-754 binary64 path".to_string())
    }

    /// Execute arbitrary-shape integer / 4-bit float (`INT8`, `UINT8`, `INT4`, `UINT4`, `NVFP4`, `NF4`)
    /// group-quantized (`GPTQ`/`AWQ`) `GEMM` on `stream` by unpacking via `lsi4_{rdna4,cdna}_dequant_raw_to_f32`
    /// into `hipBLASLt` (`0` custom VALU GEMM fallback kernels).
    ///
    /// Used by: `crate::runtime::linear_executor`.
    /// Calls: `Self::rdna4_dequant_and_hipblaslt_f32` and `Self::launch_rdna4_dequant_raw_to_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_any_int_fp4_gemm_f32(
        &self,
        w_ptr: *const c_void,
        scale_ptr: *const c_void,
        qzeros_ptr: *const c_void,
        g_idx_ptr: *const c_void,
        block_tiers_ptr: *const c_void,
        x_ptr: *const c_void,
        c_out_ptr: *mut c_void,
        tensor_scale_secondary: f32,
        m: u32,
        n: u32,
        k: u32,
        w_dtype: u32,
        x_dtype: u32,
        scale_dtype: u32,
        zero_dtype: u32,
        scale_mode: u32,
        group_size: u32,
        scale_cols: u32,
        active_tier: u32,
        acc_mode: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let dt_pk = (w_dtype & 0xFF)
            | ((scale_dtype & 0xFF) << 8)
            | ((zero_dtype & 0xFF) << 16)
            | (1u32 << 24);
        let sc_cfg = (scale_mode & 0xFF) | ((active_tier & 0xFF) << 8);
        self.rdna4_dequant_and_hipblaslt_f32(
            x_ptr,
            c_out_ptr,
            m,
            n,
            k,
            x_dtype,
            acc_mode,
            stream,
            |r0, cm, w_f32_dev| {
                self.launch_rdna4_dequant_raw_to_f32(
                    w_ptr,
                    scale_ptr,
                    qzeros_ptr,
                    g_idx_ptr,
                    block_tiers_ptr,
                    w_f32_dev,
                    tensor_scale_secondary,
                    r0,
                    cm,
                    m,
                    k,
                    dt_pk,
                    sc_cfg,
                    group_size,
                    scale_cols,
                    stream,
                )
            },
        )
    }

    /// Execute arbitrary-shape dual-4-bit (`s4+u4`, balanced `s4+s4`, mid-riser) `GEMM` on `stream`
    /// by unpacking via `lsi4_{rdna4,cdna}_dequant_tier_to_f32` into `hipBLASLt` (`0` custom VALU GEMM fallback kernels).
    ///
    /// Used by: `crate::runtime::linear_executor`.
    /// Calls: `Self::rdna4_dequant_and_hipblaslt_f32` and `Self::launch_rdna4_dequant_tier_to_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_any_dual_int4_gemm_f32(
        &self,
        w_hi_ptr: *const c_void,
        w_lo_ptr: *const c_void,
        scale_ptr: *const c_void,
        block_tiers_ptr: *const c_void,
        x_ptr: *const c_void,
        c_out_ptr: *mut c_void,
        tensor_scale_secondary: f32,
        m: u32,
        n: u32,
        k: u32,
        x_dtype: u32,
        scale_dtype: u32,
        variant: u32,
        active_tier: u32,
        acc_mode: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let dt_pk = ((scale_dtype & 0xFF) << 8) | ((variant & 0xFF) << 16) | (2u32 << 24);
        self.rdna4_dequant_and_hipblaslt_f32(
            x_ptr,
            c_out_ptr,
            m,
            n,
            k,
            x_dtype,
            acc_mode,
            stream,
            |r0, cm, w_f32_dev| {
                self.launch_rdna4_dequant_tier_to_f32(
                    w_hi_ptr,
                    scale_ptr,
                    w_lo_ptr,
                    block_tiers_ptr,
                    w_f32_dev,
                    tensor_scale_secondary,
                    r0,
                    cm,
                    k,
                    dt_pk,
                    active_tier,
                    stream,
                )
            },
        )
    }

    /// Execute arbitrary-shape Tier-1 2-of-4 sparse signed 4-bit (`INT4`) `GEMM` on `stream` by
    /// unpacking via `lsi4_{rdna4,cdna}_dequant_tier_to_f32` into `hipBLASLt` (`0` custom VALU GEMM fallback kernels).
    ///
    /// Used by: `crate::runtime::linear_executor`.
    /// Calls: `Self::rdna4_dequant_and_hipblaslt_f32` and `Self::launch_rdna4_dequant_tier_to_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_any_sparse2of4_int4_gemm_f32(
        &self,
        w_modes_sels_ptr: *const c_void,
        w_nibbles_ptr: *const c_void,
        scale_ptr: *const c_void,
        block_tiers_ptr: *const c_void,
        x_ptr: *const c_void,
        c_out_ptr: *mut c_void,
        tensor_scale_secondary: f32,
        m: u32,
        n: u32,
        k: u32,
        x_dtype: u32,
        scale_dtype: u32,
        active_tier: u32,
        acc_mode: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let dt_pk = ((scale_dtype & 0xFF) << 8) | (3u32 << 24);
        self.rdna4_dequant_and_hipblaslt_f32(
            x_ptr,
            c_out_ptr,
            m,
            n,
            k,
            x_dtype,
            acc_mode,
            stream,
            |r0, cm, w_f32_dev| {
                self.launch_rdna4_dequant_tier_to_f32(
                    w_modes_sels_ptr,
                    scale_ptr,
                    w_nibbles_ptr,
                    block_tiers_ptr,
                    w_f32_dev,
                    tensor_scale_secondary,
                    r0,
                    cm,
                    k,
                    dt_pk,
                    active_tier,
                    stream,
                )
            },
        )
    }

    /// Launch Compressed Sparse Row (`CSR`) outlier-patch `GEMM` onto `c_out_ptr` on `stream`.
    ///
    /// Used by: `crate::runtime`.
    /// Calls: `Self::require_fn` and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_csr_patch_gemm_f32(
        &self,
        row_offsets_ptr: *const c_void,
        col_k_indices_ptr: *const c_void,
        vals_f32_ptr: *const c_void,
        x_ptr: *const c_void,
        c_out_ptr: *mut c_void,
        m: u32,
        n: u32,
        k: u32,
        x_dtype: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let fptr = self.require_fn(self.fn_csr_patch_gemm, "csr_patch_gemm_f32")?;
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let mut p0 = row_offsets_ptr as *mut c_void;
        let mut p1 = col_k_indices_ptr as *mut c_void;
        let mut p2 = vals_f32_ptr as *mut c_void;
        let mut p3 = x_ptr as *mut c_void;
        let mut p4 = c_out_ptr;
        let mut p5 = m;
        let mut p6 = n;
        let mut p7 = k;
        let mut p8 = x_dtype;
        let mut params: [*mut c_void; 9] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(
            fptr,
            "csr_patch_gemm_f32",
            (n, m, 1),
            (64, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Launch the output post-scale, optional bias addition, and NaN-safe Round-to-Nearest-Even (`RNE`)
    /// `F32 -> BF16/F16/F32` epilogue kernel on `stream`.
    ///
    /// Exactness: Uses `LSI4_DTYPE_F32` (`5`) to distinguish 32-bit element stores from 16-bit pair stores.
    ///
    /// Used by: `crate::runtime`.
    /// Calls: `Self::require_fn` and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_epilogue_f32_to_out(
        &self,
        c_acc_ptr: *const c_void,
        bias_ptr: *const c_void,
        out_ptr: *mut c_void,
        post_scale_f32: f32,
        m: u32,
        n: u32,
        bias_dtype: u32,
        out_dtype: u32,
        c_is_row_major: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let fptr = self.require_fn(self.fn_epilogue_f32_to_out, "epilogue_f32_to_out")?;
        let total = m.saturating_mul(n);
        if total == 0 {
            return Ok(());
        }
        let mut p0 = c_acc_ptr as *mut c_void;
        let mut p1 = bias_ptr as *mut c_void;
        let mut p2 = out_ptr;
        let mut p3 = post_scale_f32;
        let mut p4 = m;
        let mut p5 = n;
        let mut p6 = bias_dtype;
        let mut p7 = out_dtype;
        let mut p8 = c_is_row_major;
        let mut params: [*mut c_void; 9] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
        ];
        let items = if out_dtype == u32::from(LSI4_DTYPE_F32) {
            total
        } else {
            total.div_ceil(2)
        };
        let grid_x = items.div_ceil(64);
        self.launch_grid_on_stream(
            fptr,
            "epilogue_f32_to_out",
            (grid_x, 1, 1),
            (64, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Launch native/passthrough token embedding row gather with optional inverse `H_64`/`K_16` rotation on `stream`.
    ///
    /// Used by: `crate::runtime`.
    /// Calls: `Self::require_fn`, `Self::is_rdna4`, and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_embed_gather_f32(
        &self,
        w_ptr: *const c_void,
        scale_ptr: *const c_void,
        token_ids_ptr: *const c_void,
        sign_mask_ptr: *const c_void,
        sign_seed_u64: u64,
        out_f32_ptr: *mut c_void,
        post_scale_f32: f32,
        v_rows: u32,
        k: u32,
        n_tokens: u32,
        w_dtype: u32,
        id_dtype: u32,
        scale_dtype: u32,
        scale_mode: u32,
        transform_kind: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let fptr = self.require_fn(self.fn_embed_gather, "embed_gather_f32")?;
        if n_tokens == 0 || k == 0 {
            return Ok(());
        }
        let mut p0 = w_ptr as *mut c_void;
        let mut p1 = scale_ptr as *mut c_void;
        let mut p2 = token_ids_ptr as *mut c_void;
        let mut p3 = sign_mask_ptr as *mut c_void;
        let mut p4 = sign_seed_u64;
        let mut p5 = out_f32_ptr;
        let mut p6 = post_scale_f32;
        let mut p7 = v_rows;
        let mut p8 = k;
        let mut p9 = n_tokens;
        let mut p10 = w_dtype;
        let mut p11 = id_dtype;
        let mut p12 = scale_dtype;
        let mut p13 = scale_mode;
        let mut p14 = transform_kind;
        let mut params: [*mut c_void; 15] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
            &mut p12 as *mut _ as *mut c_void,
            &mut p13 as *mut _ as *mut c_void,
            &mut p14 as *mut _ as *mut c_void,
        ];
        let grid_x = k.div_ceil(64);
        let block_x = if self.is_rdna4() { 32 } else { 64 };
        self.launch_grid_on_stream(
            fptr,
            "embed_gather_f32",
            (grid_x, n_tokens, 1),
            (block_x, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Launch two-pass Cauchy-Schwarz `ExactFunnel` survivor pruning (`exact_funnel_max_lb_f32` followed
    /// by `exact_funnel_mark_surv_f32`) directly on `stream` with zero host staging.
    ///
    /// Exactness: Initializes `max_lb_scratch_ptr` to order-encoded `-INF` (`~0xFF80_0000 = 0x007F_FFFF`)
    /// so unsigned integer atomic maximum reductions preserve total IEEE-754 floating-point order.
    ///
    /// Used by: `crate::runtime`.
    /// Calls: `Self::require_fn`, `Self::memset_d32_async`, `Self::memset_zero_async`, and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_exact_funnel_filter_f32(
        &self,
        scores_colmajor_ptr: *const c_void,
        row_err_f32_ptr: *const c_void,
        x_l2_norms_ptr: *const c_void,
        max_lb_scratch_ptr: *mut c_void,
        surv_indices_ptr: *mut c_void,
        n_surv_out_ptr: *mut c_void,
        m: u32,
        n: u32,
        max_surv_cap: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let f_lb = self.require_fn(self.fn_exact_funnel_max_lb, "exact_funnel_max_lb_f32")?;
        let f_mark =
            self.require_fn(self.fn_exact_funnel_mark_surv, "exact_funnel_mark_surv_f32")?;
        if m == 0 || n == 0 {
            return Ok(());
        }
        self.memset_d32_async(max_lb_scratch_ptr, 0x007F_FFFF, n as usize, stream)?;
        self.memset_zero_async(n_surv_out_ptr, (n as usize) * 4, stream)?;

        let mut p0 = scores_colmajor_ptr as *mut c_void;
        let mut p1 = row_err_f32_ptr as *mut c_void;
        let mut p2 = x_l2_norms_ptr as *mut c_void;
        let mut p3 = max_lb_scratch_ptr;
        let mut p4 = m;
        let mut p5 = n;
        let mut params1: [*mut c_void; 6] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(
            f_lb,
            "exact_funnel_max_lb_f32",
            (m.div_ceil(256), n, 1),
            (256, 1, 1),
            stream,
            &mut params1,
        )?;

        let mut q0 = scores_colmajor_ptr as *mut c_void;
        let mut q1 = row_err_f32_ptr as *mut c_void;
        let mut q2 = x_l2_norms_ptr as *mut c_void;
        let mut q3 = max_lb_scratch_ptr as *const c_void as *mut c_void;
        let mut q4 = surv_indices_ptr;
        let mut q5 = n_surv_out_ptr;
        let mut q6 = m;
        let mut q7 = n;
        let mut q8 = max_surv_cap;
        let mut params2: [*mut c_void; 9] = [
            &mut q0 as *mut _ as *mut c_void,
            &mut q1 as *mut _ as *mut c_void,
            &mut q2 as *mut _ as *mut c_void,
            &mut q3 as *mut _ as *mut c_void,
            &mut q4 as *mut _ as *mut c_void,
            &mut q5 as *mut _ as *mut c_void,
            &mut q6 as *mut _ as *mut c_void,
            &mut q7 as *mut _ as *mut c_void,
            &mut q8 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(
            f_mark,
            "exact_funnel_mark_surv_f32",
            (m.div_ceil(256), n, 1),
            (256, 1, 1),
            stream,
            &mut params2,
        )
    }

    /// Launch per-token Euclidean L2-norm (`||x||_2`) computation for `ExactFunnel` error bounds on `stream`.
    ///
    /// Used by: `crate::runtime`.
    /// Calls: `Self::require_fn` and `Self::launch_grid_on_stream`.
    pub fn launch_x_l2_norm_f32(
        &self,
        x_ptr: *const c_void,
        out_norms_ptr: *mut c_void,
        n_tokens: u32,
        k: u32,
        act_dtype: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let fptr = self.require_fn(self.fn_x_l2_norm, "x_l2_norm_f32")?;
        if n_tokens == 0 {
            return Ok(());
        }
        let mut p0 = x_ptr as *mut c_void;
        let mut p1 = out_norms_ptr;
        let mut p2 = n_tokens;
        let mut p3 = k;
        let mut p4 = act_dtype;
        let mut params: [*mut c_void; 5] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(
            fptr,
            "x_l2_norm_f32",
            (n_tokens, 1, 1),
            (256, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Launch multi-plane compressed `CODEC_BITLOCK_V3` `GEMM` (or Plane-B survivor-subset evaluation) on `stream`.
    ///
    /// Used by: `crate::runtime`.
    /// Calls: `Self::require_fn`, `Self::is_rdna4`, and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_v3_compressed_gemm_f32(
        &self,
        planes_ptr: *const c_void,
        plan_desc_ptr: *const c_void,
        surv_indices_ptr: *const c_void,
        n_surv_per_col_ptr: *const c_void,
        x_ptr: *const c_void,
        c_out_ptr: *mut c_void,
        tensor_scale_secondary: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        row_work_bound: u32,
        x_h64_ptr: *const c_void,
        row_offset: u32,
        m_stride: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let fptr = self.require_fn(self.fn_v3_compressed_gemm, "v3_compressed_gemm_f32")?;
        if m == 0 || n == 0 || row_work_bound == 0 {
            return Ok(());
        }
        let rows_per_wg = if self.is_rdna4() { 8u32 } else { 4u32 };
        let grid_y = row_work_bound.div_ceil(rows_per_wg);
        let mut p0 = planes_ptr as *mut c_void;
        let mut p1 = plan_desc_ptr as *mut c_void;
        let mut p2 = surv_indices_ptr as *mut c_void;
        let mut p3 = n_surv_per_col_ptr as *mut c_void;
        let mut p4 = x_ptr as *mut c_void;
        let mut p5 = c_out_ptr;
        let mut p6 = tensor_scale_secondary;
        let mut p7 = m;
        let mut p8 = n;
        let mut p9 = k;
        let mut p10 = dtypes_packed;
        let mut p11 = call_flags;
        let mut p12 = x_h64_ptr as *mut c_void;
        let mut p13 = row_offset;
        let mut p14 = m_stride;
        let mut params: [*mut c_void; 15] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
            &mut p12 as *mut _ as *mut c_void,
            &mut p13 as *mut _ as *mut c_void,
            &mut p14 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(
            fptr,
            "v3_compressed_gemm_f32",
            (n, grid_y, 1),
            (256, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Launch chunked GPU-to-scratch row unpacking (`v3_unpack_to_scratch`) on `stream` and increment
    /// `telemetry_scratch_unpack_launches`.
    ///
    /// Used by: `crate::runtime`.
    /// Calls: `Self::require_fn`, `Self::is_rdna4`, and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_v3_unpack_to_scratch(
        &self,
        src_ptr: *const c_void,
        plan_desc_ptr: *const c_void,
        out_scratch_ptr: *mut c_void,
        tensor_scale_secondary: f32,
        m_total: u32,
        row_start: u32,
        row_count: u32,
        k: u32,
        mode_dtypes: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let fptr = self.require_fn(self.fn_v3_unpack_to_scratch, "v3_unpack_to_scratch")?;
        if row_count == 0 || k == 0 {
            return Ok(());
        }
        self.telemetry_scratch_unpack_launches
            .fetch_add(1, Ordering::Relaxed);
        let grid_x = k.div_ceil(64);
        let block_x = if self.is_rdna4() { 32u32 } else { 64u32 };
        let mut p0 = src_ptr as *mut c_void;
        let mut p1 = plan_desc_ptr as *mut c_void;
        let mut p2 = out_scratch_ptr;
        let mut p3 = tensor_scale_secondary;
        let mut p4 = m_total;
        let mut p5 = row_start;
        let mut p6 = row_count;
        let mut p7 = k;
        let mut p8 = mode_dtypes;
        let mut params: [*mut c_void; 9] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(
            fptr,
            "v3_unpack_to_scratch",
            (grid_x, row_count, 1),
            (block_x, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Optional precision-tier override bits `[14:13]` in `transform_kind` for `launch_h64_quant_act_tiles`:
    /// `0` = auto-detect strictly from `act_dtype` (`i8` for discrete `W8A8`, `BFP16` for `BF16`/`FP16`/`FP8`,
    /// `BFP24` exclusively for `FP32`); `1 << 13` = force `1`-limb `W8A8` `i8`; `2 << 13` = force `2`-limb `BFP16`;
    /// `3 << 13` = force `3`-limb `BFP24`.
    pub const ACT_QUANT_PREC_OVERRIDE_W8A8_I8: u32 = 1u32 << 13;
    pub const ACT_QUANT_PREC_OVERRIDE_BFP16: u32 = 2u32 << 13;
    pub const ACT_QUANT_PREC_OVERRIDE_BFP24: u32 = 3u32 << 13;
    /// Bit `8` (`256`) of `transform_kind` enabling 16-column sub-block scale anchors (`LSI4_RDNA4_ACT_G_SX*`).
    pub const ACT_QUANT_K16_ANCHOR_BIT: u32 = 1u32 << 8;
    /// View-mask (`3`) emitting both `iu8` byte limbs and `iu4` nibble limbs (`LSI4_GPU_ACT_VIEW_BOTH`).
    pub const ACT_VIEW_BOTH: u8 = 3;

    /// RDNA 4 Wave32 sliced activation tile word offsets (`include/lsi4_gpu_abi.h::Lsi4GpuActTileLayout`).
    pub const RDNA4_ACT_TILE_STRIDE_WORDS: usize = 112;
    pub const RDNA4_ACT_IU8_B2_OFF: usize = 0;
    pub const RDNA4_ACT_IU8_B1_OFF: usize = 16;
    pub const RDNA4_ACT_IU8_B0_OFF: usize = 32;
    pub const RDNA4_ACT_IU4_N5_OFF: usize = 48;
    pub const RDNA4_ACT_IU4_N4_OFF: usize = 56;
    pub const RDNA4_ACT_IU4_N3_OFF: usize = 64;
    pub const RDNA4_ACT_IU4_N2_OFF: usize = 72;
    pub const RDNA4_ACT_IU4_N1_OFF: usize = 80;
    pub const RDNA4_ACT_IU4_N0_OFF: usize = 88;
    pub const RDNA4_ACT_SCALE_X24_WORD: usize = 96;
    pub const RDNA4_ACT_SCALE_X16_WORD: usize = 97;
    pub const RDNA4_ACT_MAX_ABS_BITS_WORD: usize = 98;
    pub const RDNA4_ACT_FLAGS_WORD: usize = 99;
    pub const RDNA4_ACT_SUM16_OFF: usize = 100;
    pub const RDNA4_ACT_GROUP_SCALE_X24_OFF: usize = 104;
    pub const RDNA4_ACT_GROUP_SCALE_X16_OFF: usize = 108;

    /// Launch online integer activation tile slicing + optional `H_64`/`K_16` transform (`h64_quant_act_tiles`)
    /// on `stream` and increment `telemetry_h64_act_quant_launches`.
    ///
    /// Used by: `crate::runtime`.
    /// Calls: `Self::require_fn`, `Self::is_rdna4`, and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_h64_quant_act_tiles(
        &self,
        x_in_ptr: *const c_void,
        perm_k_ptr: *const c_void,
        sign_mask_ptr: *const c_void,
        sign_seed_u64: u64,
        out_act_nat_tiles_ptr: *mut c_void,
        out_act_h64_tiles_ptr: *mut c_void,
        out_x_f32_ptr: *mut c_void,
        input_scale_inv: f32,
        n_tokens: u32,
        k: u32,
        act_dtype: u32,
        transform_kind: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let fptr = self.require_fn(self.fn_h64_quant_act_tiles, "h64_quant_act_tiles")?;
        if n_tokens == 0 || k == 0 {
            return Ok(());
        }
        self.telemetry_h64_act_quant_launches
            .fetch_add(1, Ordering::Relaxed);
        let grid_x = if self.is_rdna4() {
            k.div_ceil(256)
        } else {
            k.div_ceil(64)
        };
        let block_x = if self.is_rdna4() { 128u32 } else { 64u32 };
        let mut p0 = x_in_ptr as *mut c_void;
        let mut p1 = perm_k_ptr as *mut c_void;
        let mut p2 = sign_mask_ptr as *mut c_void;
        let mut p3 = sign_seed_u64;
        let mut p4 = out_act_nat_tiles_ptr;
        let mut p5 = out_act_h64_tiles_ptr;
        let mut p6 = out_x_f32_ptr;
        let mut p7 = input_scale_inv;
        let mut p8 = n_tokens;
        let mut p9 = k;
        let mut p10 = act_dtype;
        let mut p11 = transform_kind;
        let mut params: [*mut c_void; 12] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(
            fptr,
            "h64_quant_act_tiles",
            (grid_x, n_tokens, 1),
            (block_x, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Launch hardware 32-bit integer Matrix-Core (`WMMA`/`SWMMAC` on RDNA 4, `MFMA`/`SMFMAC` on CDNA)
    /// `GEMM` across swizzled `CODEC_BITLOCK_V3` or raw companion tiles (`MC_CALL_FLAG_RAW_MODE`) on `stream`.
    /// Encode `(s2, post_scale)` into a normalized 32-bit integer significand `ps_sig32` (`[2^31, 2^32)`)
    /// and packed `(exp2_i16, flags_u16)` word (`val = (-1)^neg * ps_sig32 * 2^(exp2_i16 - 32)`).
    ///
    /// Delegates to canonical `crate::codec::gpu_execution_metadata::encode_runtime_int_post_scale_sig32`.
    #[inline]
    pub fn encode_runtime_int_post_scale_sig32(s2: f32, post_scale: f32) -> (u32, u32) {
        crate::codec::gpu_execution_metadata::encode_runtime_int_post_scale_sig32(s2, post_scale)
    }

    /// Advance `out_ptr` to the `32`-bit aligned word covering `row_offset` and return `(aligned_ptr, odd_half_flag)`
    /// (`odd_half_flag == 1` when `row_offset` is odd for `16`-bit `BF16`/`FP16` outputs).
    ///
    /// Used by: `Self::launch_v3_matrix_core_gemm_strided` and `Self::launch_splitk_reduce_sticky_epilogue`.
    /// Calls: `c_void::byte_add`.
    #[inline]
    fn offset_strided_out_ptr(
        out_ptr: *mut c_void,
        out_dtype: u32,
        row_offset: u32,
        is_part_buf: bool,
    ) -> (*mut c_void, u32) {
        if is_part_buf || row_offset == 0 {
            return (out_ptr, 0u32);
        }
        if out_dtype == u32::from(LSI4_DTYPE_F32) {
            (unsafe { out_ptr.byte_add((row_offset as usize) * 4) }, 0u32)
        } else {
            let even_rows = (row_offset & !1u32) as usize;
            (unsafe { out_ptr.byte_add(even_rows * 2) }, row_offset & 1u32)
        }
    }

    /// Launch unstrided (`row_offset == 0`, `out_row_stride == 0`) 32-bit integer Matrix-Core `GEMM` on `stream`.
    ///
    /// Used by: Direct unstrided `HipBackend` Matrix-Core callers.
    /// Calls: `Self::launch_v3_matrix_core_gemm_strided`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_v3_matrix_core_gemm_f32(
        &self,
        planes_ptr: *const c_void,
        mc_plan_ptr: *const c_void,
        act_nat_tiles_ptr: *const c_void,
        act_h64_tiles_ptr: *const c_void,
        x_nat_raw_ptr: *const c_void,
        x_h64_f32_ptr: *const c_void,
        bias_ptr: *const c_void,
        out_ptr: *mut c_void,
        tensor_scale_secondary: f32,
        post_scale_f32: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        self.launch_v3_matrix_core_gemm_strided(
            planes_ptr,
            mc_plan_ptr,
            act_nat_tiles_ptr,
            act_h64_tiles_ptr,
            x_nat_raw_ptr,
            x_h64_f32_ptr,
            bias_ptr,
            out_ptr,
            tensor_scale_secondary,
            post_scale_f32,
            m,
            n,
            k,
            dtypes_packed,
            call_flags,
            0,
            0,
            stream,
        )
        .map(|_| ())
    }

    /// Launch integer Matrix-Core GEMM with native strided output `(row_offset, out_row_stride)`
    /// and RDNA 4 / CDNA pure-integer `(ps_sig32, ps_exp_flags)` post-scale / sticky `Split-K` partial
    /// slicing, returning `split_k_packed = (i64_fam_mask << 24) | (num_fams << 16) | split_k`.
    ///
    /// Used by: `Self::launch_v3_matrix_core_gemm_f32` and `Lsi4Runtime::{exec_mc_single_strided_on_hip, exec_rdna4_mc_chunks_strided_in_ws}`.
    /// Calls: `Self::is_rdna4`, `Self::offset_strided_out_ptr`, `Self::encode_runtime_int_post_scale_sig32`,
    /// `Self::require_fn`, and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_v3_matrix_core_gemm_strided(
        &self,
        planes_ptr: *const c_void,
        mc_plan_ptr: *const c_void,
        act_nat_tiles_ptr: *const c_void,
        act_h64_tiles_ptr: *const c_void,
        x_nat_raw_ptr: *const c_void,
        x_h64_f32_ptr: *const c_void,
        bias_ptr: *const c_void,
        out_ptr: *mut c_void,
        tensor_scale_secondary: f32,
        post_scale_f32: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        row_offset: u32,
        out_row_stride: u32,
        stream: *mut c_void,
    ) -> Result<u32, String> {
        let is_raw_mode = (call_flags & MC_CALL_FLAG_RAW_MODE) != 0;
        let fam_bits = call_flags & MC_CALL_FAM_MASK;
        let clean_call_flags = call_flags & !(MC_CALL_FLAG_RAW_MODE | MC_CALL_FAM_MASK);
        if m == 0 || n == 0 || k == 0 {
            return Ok(1);
        }
        let is_decode = n <= 16;
        let grid_x = n.div_ceil(16);
        let (grid_y, block_x) = if is_decode {
            (
                m.div_ceil(16),
                if self.is_rdna4() { 32u32 } else { 64u32 },
            )
        } else {
            (
                m.div_ceil(64),
                if self.is_rdna4() { 128u32 } else { 256u32 },
            )
        };
        let split_k = (clean_call_flags >> 16).max(1);

        let is_part_buf = split_k > 1 || (clean_call_flags & MC_CALL_WRITE_SPLITK_PART) != 0;
        let write_rowmajor_typed = (clean_call_flags & (1u32 << 1)) != 0;
        let eff_out_dt = if write_rowmajor_typed {
            (dtypes_packed >> 8) & 0xFF
        } else {
            u32::from(LSI4_DTYPE_F32)
        };
        let (adj_out_base, out_odd) =
            Self::offset_strided_out_ptr(out_ptr, eff_out_dt, row_offset, is_part_buf);
        let dt_with_odd = (dtypes_packed & 0x00FF_FFFF) | (out_odd << 24);
        let eff_post = if write_rowmajor_typed { post_scale_f32 } else { 1.0 };
        let (ps_sig32, ps_ef) = Self::encode_runtime_int_post_scale_sig32(tensor_scale_secondary, eff_post);
        let slot_bytes = if (clean_call_flags & MC_CALL_SPLITK_U128) != 0 {
            32usize
        } else {
            16usize
        };
        let fam_slice_bytes = (split_k as usize) * (m as usize) * (n as usize) * slot_bytes;

        let launch_rdna4_one = |fptr: *mut c_void,
                                label: &'static str,
                                pass_bias: *const c_void,
                                pass_out: *mut c_void,
                                pass_flags: u32|
         -> Result<(), String> {
            self.telemetry_matrix_core_launches
                .fetch_add(1, Ordering::Relaxed);
            let mut p0 = planes_ptr as *mut c_void;
            let mut p1 = mc_plan_ptr as *mut c_void;
            let mut p2 = act_nat_tiles_ptr as *mut c_void;
            let mut p3 = act_h64_tiles_ptr as *mut c_void;
            let mut p4 = x_nat_raw_ptr as *mut c_void;
            let mut p5 = x_h64_f32_ptr as *mut c_void;
            let mut p6 = pass_bias as *mut c_void;
            let mut p7 = pass_out;
            let mut p8 = ps_sig32;
            let mut p9 = ps_ef;
            let mut p10 = m;
            let mut p11 = n;
            let mut p12 = k;
            let mut p13 = dt_with_odd;
            let mut p14 = pass_flags;
            let mut p15 = out_row_stride;
            let mut params: [*mut c_void; 16] = [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut p4 as *mut _ as *mut c_void,
                &mut p5 as *mut _ as *mut c_void,
                &mut p6 as *mut _ as *mut c_void,
                &mut p7 as *mut _ as *mut c_void,
                &mut p8 as *mut _ as *mut c_void,
                &mut p9 as *mut _ as *mut c_void,
                &mut p10 as *mut _ as *mut c_void,
                &mut p11 as *mut _ as *mut c_void,
                &mut p12 as *mut _ as *mut c_void,
                &mut p13 as *mut _ as *mut c_void,
                &mut p14 as *mut _ as *mut c_void,
                &mut p15 as *mut _ as *mut c_void,
            ];
            self.launch_grid_on_stream(
                fptr,
                label,
                (grid_x, grid_y, split_k),
                (block_x, 1, 1),
                stream,
                &mut params,
            )
        };

        if is_raw_mode {
            let (opt_fn, label) = if is_decode {
                (self.fn_v3_raw_mc_gemm, "lsi4_v3_raw_mc_gemm_f32")
            } else {
                (self.fn_v3_raw_mc_prefill, "lsi4_v3_raw_mc_prefill_f32")
            };
            let fptr = self.require_fn(opt_fn, label)?;
            launch_rdna4_one(fptr, label, bias_ptr, adj_out_base, clean_call_flags)?;
            let i64_mask = if !self.is_rdna4() && (clean_call_flags & MC_CALL_SPLITK_U128) != 0 {
                1u32
            } else {
                0u32
            };
            return Ok(split_k | (1u32 << 16) | (i64_mask << 24));
        }

        let eff_fams = if fam_bits != 0 {
            fam_bits
        } else {
            MC_CALL_FAM_DIRECT
                | MC_CALL_FAM_SPARSE
                | MC_CALL_FAM_SPARSE_INT8
                | MC_CALL_FAM_DYADIC
                | MC_CALL_FAM_DIRECT_FP32
                | MC_CALL_FAM_DYADIC_FP32
        };

        let table: [(u32, Option<*mut c_void>, Option<*mut c_void>, &'static str, &'static str); 8] = [
            (
                MC_CALL_FAM_DIRECT,
                self.fn_v3_direct_mc_dec,
                self.fn_v3_direct_mc_pre,
                "lsi4_v3_direct_mc_gemm_f32",
                "lsi4_v3_direct_mc_prefill_f32",
            ),
            (
                MC_CALL_FAM_SPARSE,
                self.fn_v3_sparse_mc_dec,
                self.fn_v3_sparse_mc_pre,
                "lsi4_v3_sparse_mc_gemm_f32",
                "lsi4_v3_sparse_mc_prefill_f32",
            ),
            (
                MC_CALL_FAM_SPARSE_INT8,
                self.fn_v3_spi8_mc_dec,
                self.fn_v3_spi8_mc_pre,
                "lsi4_v3_spi8_mc_dec_f32",
                "lsi4_v3_spi8_mc_pre_f32",
            ),
            (
                MC_CALL_FAM_DYADIC,
                self.fn_v3_matrix_core_gemm,
                self.fn_v3_dyadic_mc_pre,
                "lsi4_v3_matrix_core_gemm_f32",
                "lsi4_v3_dyadic_mc_prefill_f32",
            ),
            (
                MC_CALL_FAM_DIRECT_FP32,
                self.fn_v3_direct_fp32_dec,
                self.fn_v3_direct_fp32_pre,
                "lsi4_v3_direct_fp32_dec_f32",
                "lsi4_v3_direct_fp32_pre_f32",
            ),
            (
                MC_CALL_FAM_DYADIC_FP32,
                self.fn_v3_dyadic_fp32_dec,
                self.fn_v3_dyadic_fp32_pre,
                "lsi4_v3_dyadic_fp32_dec_f32",
                "lsi4_v3_dyadic_fp32_pre_f32",
            ),
            (
                MC_CALL_FAM_SUB64_COMP,
                self.fn_v3_comp_mc_dec,
                self.fn_v3_comp_mc_pre,
                "lsi4_v3_comp_mc_dec_f32",
                "lsi4_v3_comp_mc_pre_f32",
            ),
            (
                MC_CALL_FAM_SUB64_CSP,
                self.fn_v3_csp_mc_dec,
                self.fn_v3_csp_mc_pre,
                "lsi4_v3_csp_mc_dec_f32",
                "lsi4_v3_csp_mc_pre_f32",
            ),
        ];

        let mut pass_idx = 0usize;
        let mut i64_fam_mask = 0u32;
        for &(fbit, dec_opt, pre_opt, dec_lbl, pre_lbl) in &table {
            if (eff_fams & fbit) == 0 {
                continue;
            }
            let (opt_fn, label) = if is_decode {
                (dec_opt, dec_lbl)
            } else {
                (pre_opt, pre_lbl)
            };
            let fptr = self.require_fn(opt_fn, label)?;
            let is_u128_fam = fbit == MC_CALL_FAM_DIRECT_FP32
                || fbit == MC_CALL_FAM_DYADIC_FP32
                || (self.is_rdna4()
                    && (fbit == MC_CALL_FAM_SUB64_COMP || fbit == MC_CALL_FAM_SUB64_CSP));
            if is_part_buf && (clean_call_flags & MC_CALL_SPLITK_U128) != 0 && !is_u128_fam {
                i64_fam_mask |= 1u32 << pass_idx;
            }
            let (pass_bias, pass_out, pass_flags) = if is_part_buf {
                (
                    ptr::null(),
                    unsafe { adj_out_base.byte_add(pass_idx * fam_slice_bytes) },
                    clean_call_flags & !1u32,
                )
            } else if pass_idx == 0 {
                (bias_ptr, adj_out_base, clean_call_flags)
            } else {
                (ptr::null(), adj_out_base, (clean_call_flags | 1u32) & !(1u32 << 2))
            };
            launch_rdna4_one(fptr, label, pass_bias, pass_out, pass_flags)?;
            pass_idx += 1;
        }
        let num_fams = (pass_idx.max(1) as u32) & 0xFF;
        Ok(split_k | (num_fams << 16) | (i64_fam_mask << 24))
    }

    /// Launch dedicated stripped-argument RDNA 4 `1`-WMMA `VOP3P` `BF16` (`fast_dtype_idx == 0`) or
    /// `FP16` (`fast_dtype_idx == 1`) Matrix-Core GEMM (`5 <= n <= 16`, `32` threads) or Prefill
    /// (`n > 16`, `128` threads) directly from raw `x_nat_raw_ptr` (`0` `h64_quant_act_tiles` launches,
    /// exact `13`-argument `72`-byte ABI).
    ///
    /// Used by: `Lsi4Runtime::{exec_mc_single_strided_on_hip, exec_rdna4_mc_chunks_strided_in_ws}`.
    /// Calls: `Self::offset_strided_out_ptr`, `Self::encode_runtime_int_post_scale_sig32`,
    /// `Self::require_fn`, and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_rdna4_dyadic_fast_mc_strided(
        &self,
        fast_dtype_idx: u8,
        planes_ptr: *const c_void,
        mc_plan_ptr: *const c_void,
        x_nat_raw_ptr: *const c_void,
        bias_ptr: *const c_void,
        out_ptr: *mut c_void,
        tensor_scale_secondary: f32,
        post_scale_f32: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        row_offset: u32,
        out_row_stride: u32,
        stream: *mut c_void,
    ) -> Result<u32, String> {
        let clean_call_flags = call_flags & !(MC_CALL_FLAG_RAW_MODE | MC_CALL_FAM_MASK);
        if m == 0 || n == 0 || k == 0 {
            return Ok(1);
        }
        let is_decode = n <= 16;
        let grid_x = n.div_ceil(16);
        let (grid_y, block_x) = if is_decode {
            (m.div_ceil(16), 32u32)
        } else {
            (m.div_ceil(64), 128u32)
        };
        let split_k = (clean_call_flags >> 16).max(1);
        let is_part_buf = split_k > 1 || (clean_call_flags & MC_CALL_WRITE_SPLITK_PART) != 0;
        let write_rowmajor_typed = (clean_call_flags & (1u32 << 1)) != 0;
        let eff_out_dt = if write_rowmajor_typed {
            (dtypes_packed >> 8) & 0xFF
        } else {
            u32::from(LSI4_DTYPE_F32)
        };
        let (adj_out_base, out_odd) =
            Self::offset_strided_out_ptr(out_ptr, eff_out_dt, row_offset, is_part_buf);
        let dt_with_odd = (dtypes_packed & 0x00FF_FFFF) | (out_odd << 24);
        let eff_post = if write_rowmajor_typed { post_scale_f32 } else { 1.0 };
        let (ps_sig32, ps_ef) =
            Self::encode_runtime_int_post_scale_sig32(tensor_scale_secondary, eff_post);
        let (opt_fn, label) = match (fast_dtype_idx, is_decode) {
            (0, true) => (self.fn_rdna4_dyadic_bf16_mc_gemm, "lsi4_rdna4_dyadic_bf16_mc_gemm_f32"),
            (0, false) => (self.fn_rdna4_dyadic_bf16_mc_pre, "lsi4_rdna4_dyadic_bf16_mc_prefill_f32"),
            (1, true) => (self.fn_rdna4_dyadic_fp16_mc_gemm, "lsi4_rdna4_dyadic_fp16_mc_gemm_f32"),
            (1, false) => (self.fn_rdna4_dyadic_fp16_mc_pre, "lsi4_rdna4_dyadic_fp16_mc_prefill_f32"),
            _ => return Err(format!("invalid RDNA4 fast dyadic MC dtype idx {}", fast_dtype_idx)),
        };
        let fptr = self.require_fn(opt_fn, label)?;
        let (pass_bias, pass_flags) = if is_part_buf {
            (ptr::null(), clean_call_flags & !1u32)
        } else {
            (bias_ptr, clean_call_flags)
        };
        self.telemetry_matrix_core_launches
            .fetch_add(1, Ordering::Relaxed);
        let mut p0 = planes_ptr as *mut c_void;
        let mut p1 = mc_plan_ptr as *mut c_void;
        let mut p2 = x_nat_raw_ptr as *mut c_void;
        let mut p3 = pass_bias as *mut c_void;
        let mut p4 = adj_out_base;
        let mut p5 = ps_sig32;
        let mut p6 = ps_ef;
        let mut p7 = m;
        let mut p8 = n;
        let mut p9 = k;
        let mut p10 = dt_with_odd;
        let mut p11 = pass_flags;
        let mut p12 = out_row_stride;
        let mut params: [*mut c_void; 13] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
            &mut p12 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(
            fptr,
            label,
            (grid_x, grid_y, split_k),
            (block_x, 1, 1),
            stream,
            &mut params,
        )?;
        Ok(split_k | (1u32 << 16))
    }

    /// Launch one of the single-launch `8`-wave (`256`-thread) RDNA 4 fused decode GEMV kernels
    /// (`mode 0..=8`, `N == 1` `V_DOT` / `2 <= N <= 4` `1`-WMMA + cold `StrictBitwise` / `FP32` fallbacks)
    /// directly from raw activations `x` to typed output `out` (`0` `lsi4_h64_quant_act_tiles`).
    ///
    /// Used by: `Lsi4Runtime::{exec_mc_single_strided_on_hip, exec_rdna4_mc_chunks_strided_in_ws}`.
    /// Calls: `Self::require_fn`, `Self::master_lut_dev_addr`,
    /// `Self::offset_strided_out_ptr`, `Self::encode_runtime_int_post_scale_sig32`, and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_rdna4_fused_gemv_strided(
        &self,
        mode: u8,
        planes_ptr: *const c_void,
        mc_plan_ptr: *const c_void,
        x_nat_raw_ptr: *const c_void,
        bias_ptr: *const c_void,
        out_ptr: *mut c_void,
        tensor_scale_secondary: f32,
        post_scale_f32: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        row_offset: u32,
        out_row_stride: u32,
        dyadic_sk_ws_ptr: *mut c_void,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        const LABELS: [&str; 9] = [
            "lsi4_rdna4_fused_gemv_bf16",
            "lsi4_rdna4_fused_gemv_fp16",
            "lsi4_rdna4_fused_gemv_fp32",
            "lsi4_rdna4_fused_gemv_prequant_raw",
            "lsi4_rdna4_fused_gemv_prequant_int_swiz",
            "lsi4_rdna4_fused_gemv_prequant_fp8_swiz",
            "lsi4_rdna4_fused_gemv_prequant_gptq_gidx",
            "lsi4_rdna4_fused_gemv_bf16_dyadic",
            "lsi4_rdna4_fused_gemv_fp16_dyadic",
        ];
        const LABELS_N1: [&str; 9] = [
            "lsi4_rdna4_fused_gemv_bf16_n1",
            "lsi4_rdna4_fused_gemv_fp16_n1",
            "lsi4_rdna4_fused_gemv_fp32_n1",
            "lsi4_rdna4_fused_gemv_prequant_raw_n1",
            "lsi4_rdna4_fused_gemv_prequant_int_swiz_n1",
            "lsi4_rdna4_fused_gemv_prequant_fp8_swiz_n1",
            "lsi4_rdna4_fused_gemv_prequant_gptq_gidx_n1",
            "lsi4_rdna4_fused_gemv_bf16_dyadic_n1",
            "lsi4_rdna4_fused_gemv_fp16_dyadic_n1",
        ];
        let idx = mode as usize;
        if idx >= 9 {
            return Err(format!("invalid RDNA4 fused GEMV mode {}", mode));
        }
        let (opt_fn, label) = if n == 1 {
            (self.fn_rdna4_fused_gemv_n1[idx], LABELS_N1[idx])
        } else {
            (self.fn_rdna4_fused_gemv[idx], LABELS[idx])
        };
        let fptr = self.require_fn(opt_fn, label)?;
        let clean_flags =
            call_flags & !(MC_CALL_FLAG_RAW_MODE | MC_CALL_FAM_MASK | MC_CALL_NONTEMPORAL_WEIGHTS);
        let out_dtype = (dtypes_packed >> 8) & 0xFF;
        let (adj_out_base, out_odd) = Self::offset_strided_out_ptr(out_ptr, out_dtype, row_offset, false);
        let dt_with_odd = (dtypes_packed & 0x00FF_FFFF) | (out_odd << 24);
        let (ps_sig32, ps_ef) =
            Self::encode_runtime_int_post_scale_sig32(tensor_scale_secondary, post_scale_f32);

        self.telemetry_matrix_core_launches
            .fetch_add(1, Ordering::Relaxed);
        let grid_y = if n > 1 && matches!(mode, 0 | 1 | 7 | 8) && m >= 8192 && (m & 63) == 0 {
            m / 64
        } else if n == 1 && mode == 8 && out_odd == 0 && m >= 4096 && (m & 31) == 0 && k <= 2048 {
            m / 32
        } else {
            m.div_ceil(16)
        };
        if matches!(mode, 7 | 8) {
            let mut p0 = planes_ptr as *mut c_void;
            let mut p1 = mc_plan_ptr as *mut c_void;
            let mut p2 = x_nat_raw_ptr as *mut c_void;
            let mut p3 = bias_ptr as *mut c_void;
            let mut p4 = adj_out_base;
            let mut p5 = ps_sig32;
            let mut p6 = ps_ef;
            let mut p7 = m;
            if n == 1 {
                let num_b64 = k.div_ceil(64);
                let grid_z = if !dyadic_sk_ws_ptr.is_null() && m <= 1024 {
                    let want_z = if m <= 512 { 4u32 } else { 2u32 };
                    if num_b64 >= want_z * 2 {
                        want_z
                    } else {
                        1u32
                    }
                } else {
                    1u32
                };
                let mut p8 = k;
                let mut p9 = dt_with_odd;
                let mut p10 = if grid_z > 1 {
                    clean_flags | (grid_z << 16)
                } else {
                    clean_flags
                };
                let mut p11 = if grid_z > 1 {
                    dyadic_sk_ws_ptr
                } else {
                    ptr::null_mut()
                };
                let mut params: [*mut c_void; 12] = [
                    &mut p0 as *mut _ as *mut c_void,
                    &mut p1 as *mut _ as *mut c_void,
                    &mut p2 as *mut _ as *mut c_void,
                    &mut p3 as *mut _ as *mut c_void,
                    &mut p4 as *mut _ as *mut c_void,
                    &mut p5 as *mut _ as *mut c_void,
                    &mut p6 as *mut _ as *mut c_void,
                    &mut p7 as *mut _ as *mut c_void,
                    &mut p8 as *mut _ as *mut c_void,
                    &mut p9 as *mut _ as *mut c_void,
                    &mut p10 as *mut _ as *mut c_void,
                    &mut p11 as *mut _ as *mut c_void,
                ];
                return self.launch_grid_on_stream(
                    fptr,
                    label,
                    (1, grid_y, grid_z),
                    (256, 1, 1),
                    stream,
                    &mut params,
                );
            }
            let mut p8 = n;
            let mut p9 = k;
            let mut p10 = dt_with_odd;
            let mut p11 = clean_flags;
            let mut p12 = out_row_stride;
            let mut params: [*mut c_void; 13] = [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut p4 as *mut _ as *mut c_void,
                &mut p5 as *mut _ as *mut c_void,
                &mut p6 as *mut _ as *mut c_void,
                &mut p7 as *mut _ as *mut c_void,
                &mut p8 as *mut _ as *mut c_void,
                &mut p9 as *mut _ as *mut c_void,
                &mut p10 as *mut _ as *mut c_void,
                &mut p11 as *mut _ as *mut c_void,
                &mut p12 as *mut _ as *mut c_void,
            ];
            return self.launch_grid_on_stream(
                fptr,
                label,
                (n, grid_y, 1),
                (256, 1, 1),
                stream,
                &mut params,
            );
        }
        let lut_ptr = self.master_lut_dev_addr() as usize as *mut c_void;
        let mut p0 = planes_ptr as *mut c_void;
        let mut p1 = mc_plan_ptr as *mut c_void;
        let mut p2 = lut_ptr;
        let mut p3 = x_nat_raw_ptr as *mut c_void;
        let mut p4 = bias_ptr as *mut c_void;
        let mut p5 = adj_out_base;
        let mut p6 = ps_sig32;
        let mut p7 = ps_ef;
        let mut p8 = m;
        let mut p9 = n;
        let mut p10 = k;
        let mut p11 = dt_with_odd;
        let mut p12 = clean_flags;
        let mut p13 = out_row_stride;
        let mut params: [*mut c_void; 14] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
            &mut p12 as *mut _ as *mut c_void,
            &mut p13 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(
            fptr,
            label,
            (n, grid_y, 1),
            (256, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Launch RDNA 4 / CDNA associative dtype-matched pure-integer sticky `Split-K` reduction (`i64` for
    /// non-`FP32`, `u128` exclusively for `FP32`) with optional inline CSR strips, single-step
    /// integer post-scale, and native strided `(row_offset, out_row_stride)` RNE output.
    ///
    /// Used by: `Lsi4Runtime::{exec_mc_single_strided_on_hip, exec_rdna4_mc_chunks_strided_in_ws}`.
    /// Calls: `Self::require_fn`, `Self::offset_strided_out_ptr`, `Self::encode_runtime_int_post_scale_sig32`,
    /// and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_splitk_reduce_sticky_epilogue(
        &self,
        c_part_ptr: *const c_void,
        mc_plan_ptr: *const c_void,
        x_nat_raw_ptr: *const c_void,
        x_h64_f32_ptr: *const c_void,
        bias_ptr: *const c_void,
        out_ptr: *mut c_void,
        tensor_scale_secondary: f32,
        post_scale_f32: f32,
        m: u32,
        n: u32,
        k: u32,
        split_k_packed: u32,
        dtypes_packed: u32,
        call_flags: u32,
        row_offset: u32,
        out_row_stride: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let total_elems = n.saturating_mul(m);
        if total_elems == 0 {
            return Ok(());
        }
        let clean_flags = call_flags & !(MC_CALL_FLAG_RAW_MODE | MC_CALL_FAM_MASK);
        let use_u128 = (clean_flags & MC_CALL_SPLITK_U128) != 0;
        let (opt_fn, label) = if use_u128 {
            (
                self.fn_splitk_reduce_sticky_fp32_epilogue,
                "lsi4_splitk_reduce_sticky_fp32_epilogue",
            )
        } else {
            (
                self.fn_splitk_reduce_sticky_epilogue,
                "lsi4_splitk_reduce_sticky_epilogue",
            )
        };
        let fptr = self.require_fn(opt_fn, label)?;
        let out_dtype = (dtypes_packed >> 8) & 0xFF;
        let (adj_out, out_odd) = Self::offset_strided_out_ptr(out_ptr, out_dtype, row_offset, false);
        let dt_with_odd = (dtypes_packed & 0x00FF_FFFF) | (out_odd << 24);
        let (ps_sig32, ps_ef) =
            Self::encode_runtime_int_post_scale_sig32(tensor_scale_secondary, post_scale_f32);
        let work_items = if out_dtype == u32::from(LSI4_DTYPE_F32) {
            total_elems
        } else {
            total_elems.div_ceil(2)
        };
        let grid_x = work_items.div_ceil(256);
        let mut p0 = c_part_ptr as *mut c_void;
        let mut p1 = mc_plan_ptr as *mut c_void;
        let mut p2 = x_nat_raw_ptr as *mut c_void;
        let mut p3 = x_h64_f32_ptr as *mut c_void;
        let mut p4 = bias_ptr as *mut c_void;
        let mut p5 = adj_out;
        let mut p6 = ps_sig32;
        let mut p7 = ps_ef;
        let mut p8 = m;
        let mut p9 = n;
        let mut p10 = k;
        let mut p11 = split_k_packed;
        let mut p12 = dt_with_odd;
        let mut p13 = clean_flags;
        let mut p14 = out_row_stride;
        let mut params: [*mut c_void; 15] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
            &mut p12 as *mut _ as *mut c_void,
            &mut p13 as *mut _ as *mut c_void,
            &mut p14 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(fptr, label, (grid_x, 1, 1), (256, 1, 1), stream, &mut params)
    }

    /// Launch RDNA 4 / CDNA Matrix-Core `ExactFunnel` Pass-1 (`Plane-A` `subfmt 7` or two-plane `SPLIT3`/raw),
    /// emitting both `scores_colmajor` (scaled for `Pass 2` Cauchy-Schwarz filter) and strided `y_out`.
    ///
    /// Used by: `Lsi4Runtime::exec_prebound_funnel_chunks_on_hip`.
    /// Calls: `Self::require_fn`, `Self::encode_runtime_int_post_scale_sig32`, `Self::is_rdna4`,
    /// and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_rdna4_funnel_plane_a_mc(
        &self,
        plane_a_dense_int8_only: bool,
        planes_ptr: *const c_void,
        plan_desc_ptr: *const c_void,
        act_nat_tiles_ptr: *const c_void,
        act_h64_tiles_ptr: *const c_void,
        bias_ptr: *const c_void,
        scores_colmajor_ptr: *mut f32,
        y_out_ptr: *mut c_void,
        tensor_scale_secondary: f32,
        post_scale_f32: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        row_offset: u32,
        out_row_stride: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let (opt_fn, label) = if plane_a_dense_int8_only {
            (self.fn_rdna4_funnel_int8_pa_mc, "lsi4_rdna4_funnel_int8_plane_a_mc_f32")
        } else {
            (self.fn_rdna4_funnel_plane_a_mc, "lsi4_rdna4_funnel_plane_a_mc_f32")
        };
        let fptr = self.require_fn(opt_fn, label)?;
        self.telemetry_matrix_core_launches
            .fetch_add(1, Ordering::Relaxed);
        let ps_sign_f32 = if post_scale_f32.is_sign_negative() { -1.0f32 } else { 1.0f32 };
        let (s2_sig32, s2_ef) = Self::encode_runtime_int_post_scale_sig32(tensor_scale_secondary, ps_sign_f32);
        let (tot_sig32, tot_ef) = Self::encode_runtime_int_post_scale_sig32(tensor_scale_secondary, post_scale_f32);
        let bias_dtype = (dtypes_packed >> 24) & 0xFF;
        let bias_inv_ps_bits = if bias_ptr.is_null()
            || bias_dtype == 0
            || post_scale_f32 == 0.0
            || !post_scale_f32.is_finite()
        {
            0u32
        } else {
            ((1.0f64 / (post_scale_f32 as f64).abs()) as f32).to_bits()
        };
        let mut p0 = planes_ptr as *mut c_void;
        let mut p1 = plan_desc_ptr as *mut c_void;
        let mut p2 = act_nat_tiles_ptr as *mut c_void;
        let mut p3 = act_h64_tiles_ptr as *mut c_void;
        let mut p4 = bias_ptr as *mut c_void;
        let mut p5 = scores_colmajor_ptr as *mut c_void;
        let mut p6 = y_out_ptr;
        let mut p7 = s2_sig32;
        let mut p8 = s2_ef;
        let mut p9 = tot_sig32;
        let mut p10 = tot_ef;
        let mut p11 = bias_inv_ps_bits;
        let mut p12 = m;
        let mut p13 = n;
        let mut p14 = k;
        let mut p15 = dtypes_packed;
        let mut p16 = row_offset;
        let mut p17 = out_row_stride;
        let mut params: [*mut c_void; 18] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
            &mut p12 as *mut _ as *mut c_void,
            &mut p13 as *mut _ as *mut c_void,
            &mut p14 as *mut _ as *mut c_void,
            &mut p15 as *mut _ as *mut c_void,
            &mut p16 as *mut _ as *mut c_void,
            &mut p17 as *mut _ as *mut c_void,
        ];
        let funnel_block_x = if self.is_rdna4() {
            if plane_a_dense_int8_only { 256u32 } else { 32u32 }
        } else {
            64u32
        };
        self.launch_grid_on_stream(
            fptr,
            label,
            (n.div_ceil(16), m.div_ceil(16), 1),
            (funnel_block_x, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Launch RDNA 4 fused `N=1` `ExactFunnel` Pass-1 (`lsi4_rdna4_funnel_int8_plane_a_n1_mc_f32`),
    /// slicing raw activation `x_raw_ptr` inline in `LDS` (`0` `h64_quant_act_tiles` launch) while evaluating
    /// `subfmt 7` `Plane-A` `8`-wave `v_wmma_i32_16x16x16_iu8`.
    ///
    /// Used by: `Lsi4Runtime::{exec_prebound_funnel_chunks_on_hip, try_exec_v3_funnel_hip}`.
    /// Calls: `Self::require_fn`, `Self::encode_runtime_int_post_scale_sig32`, and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_rdna4_funnel_int8_pa_n1_mc(
        &self,
        planes_ptr: *const c_void,
        plan_desc_ptr: *const c_void,
        x_raw_ptr: *const c_void,
        bias_ptr: *const c_void,
        scores_colmajor_ptr: *mut f32,
        y_out_ptr: *mut c_void,
        tensor_scale_secondary: f32,
        post_scale_f32: f32,
        m: u32,
        k: u32,
        dtypes_packed: u32,
        row_offset: u32,
        out_row_stride: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if m == 0 || k == 0 {
            return Ok(());
        }
        let label = "lsi4_rdna4_funnel_int8_plane_a_n1_mc_f32";
        let fptr = self.require_fn(self.fn_rdna4_funnel_int8_pa_n1_mc, label)?;
        self.telemetry_matrix_core_launches
            .fetch_add(1, Ordering::Relaxed);
        let ps_sign_f32 = if post_scale_f32.is_sign_negative() {
            -1.0f32
        } else {
            1.0f32
        };
        let (s2_sig32, s2_ef) =
            Self::encode_runtime_int_post_scale_sig32(tensor_scale_secondary, ps_sign_f32);
        let (tot_sig32, tot_ef) =
            Self::encode_runtime_int_post_scale_sig32(tensor_scale_secondary, post_scale_f32);
        let bias_dtype = (dtypes_packed >> 24) & 0xFF;
        let bias_inv_ps_bits = if bias_ptr.is_null()
            || bias_dtype == 0
            || post_scale_f32 == 0.0
            || !post_scale_f32.is_finite()
        {
            0u32
        } else {
            ((1.0f64 / (post_scale_f32 as f64).abs()) as f32).to_bits()
        };
        let mut p0 = planes_ptr as *mut c_void;
        let mut p1 = plan_desc_ptr as *mut c_void;
        let mut p2 = x_raw_ptr as *mut c_void;
        let mut p3 = bias_ptr as *mut c_void;
        let mut p4 = scores_colmajor_ptr as *mut c_void;
        let mut p5 = y_out_ptr;
        let mut p6 = s2_sig32;
        let mut p7 = s2_ef;
        let mut p8 = tot_sig32;
        let mut p9 = tot_ef;
        let mut p10 = bias_inv_ps_bits;
        let mut p11 = m;
        let mut p12 = k;
        let mut p13 = dtypes_packed;
        let mut p14 = row_offset;
        let mut p15 = out_row_stride;
        let mut params: [*mut c_void; 16] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
            &mut p12 as *mut _ as *mut c_void,
            &mut p13 as *mut _ as *mut c_void,
            &mut p14 as *mut _ as *mut c_void,
            &mut p15 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(
            fptr,
            label,
            (1, m.div_ceil(16), 1),
            (256, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Deprecated legacy single-workgroup signature shim for `lsi4_exact_funnel_norm_max_mark_n1_f32`,
    /// preserved without breaking existing `crate::runtime::funnel_executor` callers while the
    /// multi-workgroup `N = 1` pipeline is wired (`launch_exact_funnel_norm_max_mark_n1_multiwg_f32` +
    /// `launch_exact_funnel_mark_surv_n1_f32`).
    ///
    /// Exactness: The rebuilt `.hsaco` exports the 12-argument multi-workgroup ABI requiring
    /// `(wg_partials, wg_done_counter)` from `HipStreamExecWorkspace::ensure_funnel_n1_wg_ws`;
    /// calling this legacy shim returns an explicit error instead of launching mismatched arguments.
    ///
    /// Used by: Transitional `crate::runtime::funnel_executor` (`Phase 6.3` Step 2).
    /// Calls: None.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_exact_funnel_norm_max_mark_n1_f32(
        &self,
        _x_raw_ptr: *const c_void,
        _scores_a_ptr: *const f32,
        _row_err_ptr: *const f32,
        _act_nat_tiles_out_ptr: *mut c_void,
        _out_x_norm_ptr: *mut f32,
        _out_max_lb_ptr: *mut f32,
        _surv_indices_ptr: *mut u32,
        _n_surv_out_ptr: *mut u32,
        _m: u32,
        _k: u32,
        _act_cfg: u32,
        _max_surv_cap: u32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err(
            "launch_exact_funnel_norm_max_mark_n1_f32 legacy signature is superseded by \
             launch_exact_funnel_norm_max_mark_n1_multiwg_f32 + launch_exact_funnel_mark_surv_n1_f32 \
             with HipStreamExecWorkspace::ensure_funnel_n1_wg_ws"
                .to_string(),
        )
    }

    /// Launch RDNA 4 multi-workgroup `N = 1` `ExactFunnel` Pass-2A (`lsi4_exact_funnel_norm_max_mark_n1_f32`),
    /// computing `||x||_2`, optionally packing `Rdna4ActTile` records (`act_nat_tiles_out_ptr = null` for `LPB7`),
    /// reducing `max_lb` across `G = clamp(ceil(M / 1024), 1, 64)` workgroups via `wg_partials_ptr`,
    /// resetting `n_surv_out[0] = 0`, and atomically self-resetting `wg_done_counter[0] = 0` at `done == G`.
    ///
    /// Used by: `crate::runtime::funnel_executor`.
    /// Calls: `Self::require_fn` and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_exact_funnel_norm_max_mark_n1_multiwg_f32(
        &self,
        x_raw_ptr: *const c_void,
        scores_a_ptr: *const f32,
        row_err_ptr: *const f32,
        act_nat_tiles_out_ptr: *mut c_void,
        out_x_norm_ptr: *mut f32,
        out_max_lb_ptr: *mut f32,
        n_surv_out_ptr: *mut u32,
        wg_partials_ptr: *mut c_void,
        wg_done_counter_ptr: *mut c_void,
        m: u32,
        k: u32,
        act_cfg: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if m == 0 || k == 0 {
            return Ok(());
        }
        if wg_partials_ptr.is_null() || wg_done_counter_ptr.is_null() {
            return Err(
                "launch_exact_funnel_norm_max_mark_n1_multiwg_f32 requires non-null wg_partials_ptr and wg_done_counter_ptr"
                    .to_string(),
            );
        }
        let label = "lsi4_exact_funnel_norm_max_mark_n1_f32";
        let fptr = self.require_fn(self.fn_exact_funnel_norm_max_mark_n1, label)?;
        let grid_x = m
            .div_ceil(FUNNEL_PASS2_N1_ROWS_PER_WG)
            .clamp(1, FUNNEL_PASS2_N1_MAX_WGS);
        let mut p0 = x_raw_ptr as *mut c_void;
        let mut p1 = scores_a_ptr as *mut c_void;
        let mut p2 = row_err_ptr as *mut c_void;
        let mut p3 = act_nat_tiles_out_ptr;
        let mut p4 = out_x_norm_ptr as *mut c_void;
        let mut p5 = out_max_lb_ptr as *mut c_void;
        let mut p6 = n_surv_out_ptr as *mut c_void;
        let mut p7 = wg_partials_ptr;
        let mut p8 = wg_done_counter_ptr;
        let mut p9 = m;
        let mut p10 = k;
        let mut p11 = act_cfg;
        let mut params: [*mut c_void; 12] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(
            fptr,
            label,
            (grid_x, 1, 1),
            (FUNNEL_PASS2_N1_WG_THREADS, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Launch RDNA 4 multi-workgroup `N = 1` `ExactFunnel` Pass-2B (`lsi4_exact_funnel_mark_surv_n1_f32`),
    /// compacting surviving row indices (`upper_bound >= max_lb`) via pure-integer Wave32 ballots
    /// across `G = clamp(ceil(M / 1024), 1, 64)` workgroups (`0` `hipMemsetAsync`).
    ///
    /// Used by: `crate::runtime::funnel_executor`.
    /// Calls: `Self::require_fn` and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_exact_funnel_mark_surv_n1_f32(
        &self,
        scores_a_ptr: *const f32,
        row_err_ptr: *const f32,
        in_x_norm_ptr: *const f32,
        in_max_lb_ptr: *const f32,
        surv_indices_ptr: *mut u32,
        n_surv_out_ptr: *mut u32,
        m: u32,
        max_surv_cap: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        let label = "lsi4_exact_funnel_mark_surv_n1_f32";
        let fptr = self.require_fn(self.fn_exact_funnel_mark_surv_n1, label)?;
        let grid_x = m
            .div_ceil(FUNNEL_PASS2_N1_ROWS_PER_WG)
            .clamp(1, FUNNEL_PASS2_N1_MAX_WGS);
        let mut p0 = scores_a_ptr as *mut c_void;
        let mut p1 = row_err_ptr as *mut c_void;
        let mut p2 = in_x_norm_ptr as *mut c_void;
        let mut p3 = in_max_lb_ptr as *mut c_void;
        let mut p4 = surv_indices_ptr as *mut c_void;
        let mut p5 = n_surv_out_ptr as *mut c_void;
        let mut p6 = m;
        let mut p7 = max_surv_cap;
        let mut params: [*mut c_void; 8] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(
            fptr,
            label,
            (grid_x, 1, 1),
            (FUNNEL_PASS2_N1_WG_THREADS, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Launch RDNA 4 `N = 1` `K`-parallel `LPB7` `ExactFunnel` Pass-3 (`lsi4_rdna4_funnel_int8_pass3_n1_mc`
    /// or `lsi4_rdna4_funnel_int8_pass3_n1_fp32_mc`), replaying Plane-B residual bits from raw
    /// activation `x_raw_ptr` with `<= 64` VGPRs and `<= 2,560 B` LDS across persistent survivor-row
    /// workgroups `(1, grid_y, 1)` directly into `y_out_ptr`.
    ///
    /// Used by: `crate::runtime::funnel_executor`.
    /// Calls: `Self::require_fn`, `Self::encode_runtime_int_post_scale_sig32`, and
    /// `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_rdna4_funnel_int8_p3_n1_mc(
        &self,
        use_fp32_u128: bool,
        planes_ptr: *const c_void,
        plan_desc_ptr: *const c_void,
        surv_indices_ptr: *const c_void,
        n_surv_ptr: *const c_void,
        x_raw_ptr: *const c_void,
        bias_ptr: *const c_void,
        y_out_ptr: *mut c_void,
        tensor_scale_secondary: f32,
        post_scale_f32: f32,
        m: u32,
        k: u32,
        max_surv_cap: u32,
        dtypes_packed: u32,
        call_flags: u32,
        row_offset: u32,
        out_row_stride: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if m == 0 || k == 0 {
            return Ok(());
        }
        let (opt_fn, label) = if use_fp32_u128 {
            (
                self.fn_rdna4_funnel_int8_p3_n1_fp32_mc,
                "lsi4_rdna4_funnel_int8_pass3_n1_fp32_mc",
            )
        } else {
            (
                self.fn_rdna4_funnel_int8_p3_n1_mc,
                "lsi4_rdna4_funnel_int8_pass3_n1_mc",
            )
        };
        let fptr = self.require_fn(opt_fn, label)?;
        self.telemetry_matrix_core_launches
            .fetch_add(1, Ordering::Relaxed);
        let (tot_sig32, tot_ef) =
            Self::encode_runtime_int_post_scale_sig32(tensor_scale_secondary, post_scale_f32);
        let grid_y = if !surv_indices_ptr.is_null() && max_surv_cap > 0 {
            max_surv_cap.min(FUNNEL_PASS3_N1_MAX_GRID_Y)
        } else {
            m.min(FUNNEL_PASS3_N1_MAX_GRID_Y)
        }
        .max(1);
        let mut p0 = planes_ptr as *mut c_void;
        let mut p1 = plan_desc_ptr as *mut c_void;
        let mut p2 = surv_indices_ptr as *mut c_void;
        let mut p3 = n_surv_ptr as *mut c_void;
        let mut p4 = x_raw_ptr as *mut c_void;
        let mut p5 = bias_ptr as *mut c_void;
        let mut p6 = y_out_ptr;
        let mut p7 = tot_sig32;
        let mut p8 = tot_ef;
        let mut p9 = m;
        let mut p10 = k;
        let mut p11 = dtypes_packed;
        let mut p12 = call_flags;
        let mut p13 = row_offset;
        let mut p14 = out_row_stride;
        let mut params: [*mut c_void; 15] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
            &mut p12 as *mut _ as *mut c_void,
            &mut p13 as *mut _ as *mut c_void,
            &mut p14 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(
            fptr,
            label,
            (1, grid_y, 1),
            (FUNNEL_PASS2_N1_WG_THREADS, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Launch RDNA 4 / CDNA Matrix-Core `ExactFunnel` Pass-3 packed 16-row survivor replay or dense
    /// two-plane / `ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ` / `subfmt 7` evaluation directly into strided `y_out`.
    ///
    /// Used by: `Lsi4Runtime::{exec_prebound_funnel_chunks_on_hip, try_exec_v3_hip}`.
    /// Calls: `Self::require_fn`, `Self::encode_runtime_int_post_scale_sig32`, `Self::is_rdna4`,
    /// and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_rdna4_funnel_pass3_mc(
        &self,
        use_dense_int8_fam: bool,
        use_fp32_u128: bool,
        planes_ptr: *const c_void,
        plan_desc_ptr: *const c_void,
        surv_indices_ptr: *const c_void,
        n_surv_ptr: *const c_void,
        act_nat_tiles_ptr: *const c_void,
        act_h64_tiles_ptr: *const c_void,
        bias_ptr: *const c_void,
        y_out_ptr: *mut c_void,
        tensor_scale_secondary: f32,
        post_scale_f32: f32,
        m: u32,
        n: u32,
        k: u32,
        max_rows_y: u32,
        dtypes_packed: u32,
        call_flags: u32,
        row_offset: u32,
        out_row_stride: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 || max_rows_y == 0 {
            return Ok(());
        }
        let (opt_fn, label) = match (use_dense_int8_fam, use_fp32_u128) {
            (false, false) => (self.fn_rdna4_funnel_pass3_mc, "lsi4_rdna4_funnel_pass3_mc"),
            (false, true) => (
                self.fn_rdna4_funnel_pass3_fp32_mc,
                "lsi4_rdna4_funnel_pass3_fp32_mc",
            ),
            (true, false) => (
                self.fn_rdna4_funnel_int8_p3_mc,
                "lsi4_rdna4_funnel_int8_pass3_mc",
            ),
            (true, true) => (
                self.fn_rdna4_funnel_int8_p3_fp32_mc,
                "lsi4_rdna4_funnel_int8_pass3_fp32_mc",
            ),
        };
        let fptr = self.require_fn(opt_fn, label)?;
        self.telemetry_matrix_core_launches
            .fetch_add(1, Ordering::Relaxed);
        let (tot_sig32, tot_ef) =
            Self::encode_runtime_int_post_scale_sig32(tensor_scale_secondary, post_scale_f32);
        let raw_grid_x = if surv_indices_ptr.is_null() {
            n.div_ceil(16)
        } else {
            n
        };
        let (grid_x, grid_y) = if self.is_rdna4() && use_dense_int8_fam {
            let gx = raw_grid_x.min(128).max(1);
            let gy_cap = (128 / gx).max(1);
            (gx, max_rows_y.div_ceil(16).min(gy_cap).max(1))
        } else {
            (raw_grid_x, max_rows_y.div_ceil(16))
        };
        let mut p0 = planes_ptr as *mut c_void;
        let mut p1 = plan_desc_ptr as *mut c_void;
        let mut p2 = surv_indices_ptr as *mut c_void;
        let mut p3 = n_surv_ptr as *mut c_void;
        let mut p4 = act_nat_tiles_ptr as *mut c_void;
        let mut p5 = act_h64_tiles_ptr as *mut c_void;
        let mut p6 = bias_ptr as *mut c_void;
        let mut p7 = y_out_ptr;
        let mut p8 = tot_sig32;
        let mut p9 = tot_ef;
        let mut p10 = m;
        let mut p11 = n;
        let mut p12 = k;
        let mut p13 = dtypes_packed;
        let mut p14 = call_flags;
        let mut p15 = row_offset;
        let mut p16 = out_row_stride;
        let mut params: [*mut c_void; 17] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
            &mut p12 as *mut _ as *mut c_void,
            &mut p13 as *mut _ as *mut c_void,
            &mut p14 as *mut _ as *mut c_void,
            &mut p15 as *mut _ as *mut c_void,
            &mut p16 as *mut _ as *mut c_void,
        ];
        let funnel_block_x = if self.is_rdna4() {
            if use_dense_int8_fam { 256u32 } else { 32u32 }
        } else {
            64u32
        };
        self.launch_grid_on_stream(
            fptr,
            label,
            (grid_x, grid_y, 1),
            (funnel_block_x, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Launch `Split-K` partial-accumulator reduction, post-scale/row-scale application, bias addition,
    /// and Round-to-Nearest-Even (`RNE`) output conversion on `stream`.
    ///
    /// Used by: `crate::runtime`.
    /// Calls: `Self::require_fn` and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_splitk_reduce_epilogue(
        &self,
        c_part_ptr: *const c_void,
        mc_plan_ptr: *const c_void,
        bias_ptr: *const c_void,
        out_ptr: *mut c_void,
        tot_post: f32,
        m: u32,
        n: u32,
        split_k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let fptr = self.require_fn(self.fn_splitk_reduce_epilogue, "splitk_reduce_epilogue")?;
        let total_elems = n.saturating_mul(m);
        if total_elems == 0 {
            return Ok(());
        }
        let out_dtype = (dtypes_packed >> 8) & 0xFF;
        let work_items = if out_dtype == u32::from(LSI4_DTYPE_F32) {
            total_elems
        } else {
            total_elems.div_ceil(2)
        };
        let grid_x = work_items.div_ceil(256);
        let mut p0 = c_part_ptr as *mut c_void;
        let mut p1 = mc_plan_ptr as *mut c_void;
        let mut p2 = bias_ptr as *mut c_void;
        let mut p3 = out_ptr;
        let mut p4 = tot_post;
        let mut p5 = m;
        let mut p6 = n;
        let mut p7 = split_k;
        let mut p8 = dtypes_packed;
        let mut p9 = call_flags & !(MC_CALL_FLAG_RAW_MODE | MC_CALL_FAM_MASK);
        let mut params: [*mut c_void; 10] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(
            fptr,
            "splitk_reduce_epilogue",
            (grid_x, 1, 1),
            (256, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Launch compressed `CODEC_BITLOCK_V3` GPU embedding row gather (`v3_embed_gather_gpu`) on `stream`
    /// and increment `telemetry_embed_gpu_launches`.
    ///
    /// Used by: `crate::runtime`.
    /// Calls: `Self::require_fn`, `Self::is_rdna4`, and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_v3_embed_gather_gpu(
        &self,
        planes_ptr: *const c_void,
        plan_desc_ptr: *const c_void,
        token_ids_ptr: *const c_void,
        sign_mask_ptr: *const c_void,
        sign_seed_u64: u64,
        out_ptr: *mut c_void,
        tensor_scale_secondary: f32,
        post_scale_f32: f32,
        v_rows: u32,
        k: u32,
        n_tokens: u32,
        dtypes_flags: u32,
        row_start: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let fptr = self.require_fn(self.fn_v3_embed_gather_gpu, "v3_embed_gather_gpu")?;
        if n_tokens == 0 || k == 0 {
            return Ok(());
        }
        self.telemetry_embed_gpu_launches
            .fetch_add(1, Ordering::Relaxed);
        let grid_x = k.div_ceil(64);
        let block_x = if self.is_rdna4() { 32u32 } else { 64u32 };
        let mut p0 = planes_ptr as *mut c_void;
        let mut p1 = plan_desc_ptr as *mut c_void;
        let mut p2 = token_ids_ptr as *mut c_void;
        let mut p3 = sign_mask_ptr as *mut c_void;
        let mut p4 = sign_seed_u64;
        let mut p5 = out_ptr;
        let mut p6 = tensor_scale_secondary;
        let mut p7 = post_scale_f32;
        let mut p8 = v_rows;
        let mut p9 = k;
        let mut p10 = n_tokens;
        let mut p11 = dtypes_flags;
        let mut p12 = row_start;
        let mut params: [*mut c_void; 13] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
            &mut p12 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(
            fptr,
            "v3_embed_gather_gpu",
            (grid_x, n_tokens, 1),
            (block_x, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Compute the tight zero-sync `gridDim.z` upper bound `a_max + (R - a_max) / 16` (`a_max = min(E, R)`,
    /// `R = n_tokens * top_k`) over `16`-token grouped MoE worklist tiles; any `blockIdx.z >= d_counters[0]`
    /// exits in a single scalar branch instruction (`0` host synchronization).
    ///
    /// Used by: `Lsi4Runtime::{exec_moe_grouped_plan, exec_moe_experts_plan}`.
    /// Calls: `usize::saturating_mul`.
    #[inline]
    pub fn rdna4_moe_max_tiles_bound(num_experts: usize, n_tokens: usize, top_k: usize) -> u32 {
        let total_routes = n_tokens.saturating_mul(top_k);
        if total_routes == 0 || num_experts == 0 {
            return 0;
        }
        let a_max = num_experts.min(total_routes);
        (a_max + (total_routes - a_max) / 16) as u32
    }

    /// Map a single `MC_CALL_FAM_*` bit (or `is_raw_mode == true`) to its `0..9` `Rdna4MoeMcFamily` index.
    ///
    /// Used by: `crate::runtime::moe_executor::expand_fam_bits_to_indices`.
    /// Calls: None (pure `match` lookup).
    #[inline]
    pub fn rdna4_moe_fam_index(fam_bit: u32, is_raw_mode: bool) -> Option<usize> {
        if is_raw_mode {
            return Some(0);
        }
        match fam_bit {
            MC_CALL_FAM_DIRECT => Some(1),
            MC_CALL_FAM_DIRECT_FP32 => Some(2),
            MC_CALL_FAM_SPARSE => Some(3),
            MC_CALL_FAM_SPARSE_INT8 => Some(4),
            MC_CALL_FAM_SUB64_COMP => Some(5),
            MC_CALL_FAM_SUB64_CSP => Some(6),
            MC_CALL_FAM_DYADIC => Some(7),
            MC_CALL_FAM_DYADIC_FP32 => Some(8),
            _ => None,
        }
    }

    /// Launch 1 of the RDNA 4 / CDNA grouped MoE pipeline (`lsi4_{rdna4,cdna}_moe_bucket_and_slice_act`):
    /// deterministic GPU `(token, expert)` bucketing (`blockIdx.z == 0`) fused in the same launch
    /// with shared pure-integer Policy-(A) input activation tile slicing (`blockIdx.z == 1`).
    ///
    /// Used by: `Lsi4Runtime::{exec_moe_grouped_plan, exec_moe_experts_plan}`.
    /// Calls: `Self::require_fn`, `Self::is_rdna4`, and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_rdna4_moe_bucket_and_slice_act(
        &self,
        expert_ptrs: *const c_void,
        expert_ids_ptr: *const c_void,
        expert_weights_ptr: *const c_void,
        x_in_ptr: *const c_void,
        sign_mask_ptr: *const c_void,
        sign_seed_u64: u64,
        d_expert_counts_ptr: *mut c_void,
        d_sorted_routes_ptr: *mut c_void,
        d_worklist_ptr: *mut c_void,
        d_counters_ptr: *mut c_void,
        out_act_nat_tiles_ptr: *mut c_void,
        out_act_h64_tiles_ptr: *mut c_void,
        input_scale_inv: f32,
        num_experts: u32,
        n_tokens: u32,
        top_k: u32,
        k: u32,
        act_dtype: u32,
        transform_kind: u32,
        bucket_flags: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let fptr = self.require_fn(
            self.fn_rdna4_moe_bucket_and_slice_act,
            "lsi4_rdna4_moe_bucket_and_slice_act",
        )?;
        if n_tokens == 0 || top_k == 0 || num_experts == 0 {
            return Ok(());
        }
        let slice_acts = (bucket_flags & MOE_BUCKET_SLICE_INPUT_ACTS) != 0 && k > 0;
        if slice_acts {
            self.telemetry_h64_act_quant_launches
                .fetch_add(1, Ordering::Relaxed);
        }
        let grid = if slice_acts {
            (k.div_ceil(256).max(1), n_tokens, 2)
        } else {
            (1, 1, 1)
        };
        let mut p0 = expert_ptrs as *mut c_void;
        let mut p1 = expert_ids_ptr as *mut c_void;
        let mut p2 = expert_weights_ptr as *mut c_void;
        let mut p3 = x_in_ptr as *mut c_void;
        let mut p4 = sign_mask_ptr as *mut c_void;
        let mut p5 = sign_seed_u64;
        let mut p6 = d_expert_counts_ptr;
        let mut p7 = d_sorted_routes_ptr;
        let mut p8 = d_worklist_ptr;
        let mut p9 = d_counters_ptr;
        let mut p10 = out_act_nat_tiles_ptr;
        let mut p11 = out_act_h64_tiles_ptr;
        let mut p12 = input_scale_inv;
        let mut p13 = num_experts;
        let mut p14 = n_tokens;
        let mut p15 = top_k;
        let mut p16 = k;
        let mut p17 = act_dtype;
        let mut p18 = transform_kind;
        let mut p19 = bucket_flags;
        let mut params: [*mut c_void; 20] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
            &mut p12 as *mut _ as *mut c_void,
            &mut p13 as *mut _ as *mut c_void,
            &mut p14 as *mut _ as *mut c_void,
            &mut p15 as *mut _ as *mut c_void,
            &mut p16 as *mut _ as *mut c_void,
            &mut p17 as *mut _ as *mut c_void,
            &mut p18 as *mut _ as *mut c_void,
            &mut p19 as *mut _ as *mut c_void,
        ];
        let block_x = if self.is_rdna4() { 128 } else { 256 };
        self.launch_grid_on_stream(
            fptr,
            "lsi4_rdna4_moe_bucket_and_slice_act",
            grid,
            (block_x, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Launch 2 of the RDNA 4 / CDNA grouped MoE pipeline (`lsi4_{rdna4,cdna}_moe_gate_up_swiglu_*_mc`
    /// and single-token `lsi4_rdna4_moe_gate_up_swiglu_fp32_n1_vdot`):
    /// single `< 32 KB` `32`-bit integer Matrix-Core (or `N = 1` `8`-Wave32 `1`-cycle `v_dot4_i32_iu8`)
    /// launch evaluating `gate` + `up` across all active expert tiles (`gridDim.z`), applying
    /// `v_div_scale`-free `SwiGLU`, and slicing intermediate activation tile records for Launch 3 (`down_proj`).
    ///
    /// Used by: `Lsi4Runtime::exec_moe_experts_plan`.
    /// Calls: `Self::require_fn`, `Self::is_rdna4`, and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_rdna4_moe_gate_up_swiglu_mc(
        &self,
        fam_idx: usize,
        n_tokens: u32,
        max_tiles_z: u32,
        expert_ptrs: *const c_void,
        d_worklist_ptr: *const c_void,
        d_counters_ptr: *const c_void,
        d_sorted_routes_ptr: *const c_void,
        d_act_nat_tiles_ptr: *const c_void,
        d_act_h64_tiles_ptr: *const c_void,
        d_inter_nat_tiles_ptr: *mut c_void,
        down_input_scale_inv: f32,
        inter_dim: u32,
        hidden_dim: u32,
        inter_dtype: u32,
        down_prec_flags: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if inter_dim == 0 || hidden_dim == 0 || max_tiles_z == 0 {
            return Ok(());
        }
        if self.is_rdna4()
            && n_tokens == 1
            && !self.force_moe_fp32_wmma_for_test.load(Ordering::Relaxed)
            && matches!(fam_idx, MOE_FAM_IDX_DIRECT_FP32 | MOE_FAM_IDX_DYADIC_FP32)
        {
            let fptr = self.require_fn(
                self.fn_rdna4_moe_gate_up_swiglu_fp32_n1_vdot,
                "lsi4_rdna4_moe_gate_up_swiglu_fp32_n1_vdot",
            )?;
            self.telemetry_matrix_core_launches
                .fetch_add(1, Ordering::Relaxed);
            let fam_flag = if fam_idx == MOE_FAM_IDX_DIRECT_FP32 {
                MC_CALL_FAM_DIRECT_FP32
            } else {
                MC_CALL_FAM_DYADIC_FP32
            };
            let mut p0 = expert_ptrs as *mut c_void;
            let mut p1 = d_worklist_ptr as *mut c_void;
            let mut p2 = d_counters_ptr as *mut c_void;
            let mut p3 = d_sorted_routes_ptr as *mut c_void;
            let mut p4 = d_act_nat_tiles_ptr as *mut c_void;
            let mut p5 = d_act_h64_tiles_ptr as *mut c_void;
            let mut p6 = d_inter_nat_tiles_ptr;
            let mut p7 = down_input_scale_inv;
            let mut p8 = inter_dim;
            let mut p9 = hidden_dim;
            let mut p10 = inter_dtype;
            let mut p11 = down_prec_flags | fam_flag;
            let mut params: [*mut c_void; 12] = [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut p4 as *mut _ as *mut c_void,
                &mut p5 as *mut _ as *mut c_void,
                &mut p6 as *mut _ as *mut c_void,
                &mut p7 as *mut _ as *mut c_void,
                &mut p8 as *mut _ as *mut c_void,
                &mut p9 as *mut _ as *mut c_void,
                &mut p10 as *mut _ as *mut c_void,
                &mut p11 as *mut _ as *mut c_void,
            ];
            return self.launch_grid_on_stream(
                fptr,
                "lsi4_rdna4_moe_gate_up_swiglu_fp32_n1_vdot",
                (inter_dim.div_ceil(64), 1, max_tiles_z),
                (256, 1, 1),
                stream,
                &mut params,
            );
        }
        if self.is_rdna4()
            && n_tokens == 1
            && !self.is_forcing_moe_int_wmma_for_test()
            && matches!(fam_idx, 0 | 1 | 3 | 4 | 5 | 6 | MOE_FAM_IDX_INT_N1_ALL)
        {
            let fptr = self.require_fn(
                self.fn_rdna4_moe_gate_up_swiglu_int_n1_vdot,
                "lsi4_rdna4_moe_gate_up_swiglu_int_n1_vdot",
            )?;
            self.telemetry_matrix_core_launches
                .fetch_add(1, Ordering::Relaxed);
            let fam_flag = match fam_idx {
                0 => MC_CALL_FLAG_RAW_MODE,
                1 => MC_CALL_FAM_DIRECT,
                3 => MC_CALL_FAM_SPARSE,
                4 => MC_CALL_FAM_SPARSE_INT8,
                5 => MC_CALL_FAM_SUB64_COMP,
                6 => MC_CALL_FAM_SUB64_CSP,
                _ => 0,
            };
            let mut p0 = expert_ptrs as *mut c_void;
            let mut p1 = d_worklist_ptr as *mut c_void;
            let mut p2 = d_counters_ptr as *mut c_void;
            let mut p3 = d_sorted_routes_ptr as *mut c_void;
            let mut p4 = d_act_nat_tiles_ptr as *mut c_void;
            let mut p5 = d_act_h64_tiles_ptr as *mut c_void;
            let mut p6 = d_inter_nat_tiles_ptr;
            let mut p7 = down_input_scale_inv;
            let mut p8 = inter_dim;
            let mut p9 = hidden_dim;
            let mut p10 = inter_dtype;
            let mut p11 = down_prec_flags | fam_flag;
            let mut params: [*mut c_void; 12] = [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut p4 as *mut _ as *mut c_void,
                &mut p5 as *mut _ as *mut c_void,
                &mut p6 as *mut _ as *mut c_void,
                &mut p7 as *mut _ as *mut c_void,
                &mut p8 as *mut _ as *mut c_void,
                &mut p9 as *mut _ as *mut c_void,
                &mut p10 as *mut _ as *mut c_void,
                &mut p11 as *mut _ as *mut c_void,
            ];
            return self.launch_grid_on_stream(
                fptr,
                "lsi4_rdna4_moe_gate_up_swiglu_int_n1_vdot",
                (inter_dim.div_ceil(64), 1, max_tiles_z),
                (256, 1, 1),
                stream,
                &mut params,
            );
        }
        let opt_fn = self
            .fn_rdna4_moe_gate_up_swiglu_mc
            .get(fam_idx)
            .copied()
            .flatten();
        let fptr = self.require_fn(opt_fn, "lsi4_rdna4_moe_gate_up_swiglu_mc")?;
        self.telemetry_matrix_core_launches
            .fetch_add(1, Ordering::Relaxed);
        let block_x = if self.is_rdna4() { 128 } else { 256 };
        if fam_idx >= 9 {
            let mut p0 = expert_ptrs as *mut c_void;
            let mut p1 = d_worklist_ptr as *mut c_void;
            let mut p2 = d_counters_ptr as *mut c_void;
            let mut p3 = d_sorted_routes_ptr as *mut c_void;
            let mut p4 = d_act_nat_tiles_ptr as *mut c_void;
            let mut p5 = d_inter_nat_tiles_ptr;
            let mut p6 = down_input_scale_inv;
            let mut p7 = inter_dim;
            let mut p8 = hidden_dim;
            let mut p9 = inter_dtype | if down_prec_flags != 0 { 1u32 << 9 } else { 0u32 };
            let mut params: [*mut c_void; 10] = [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut p4 as *mut _ as *mut c_void,
                &mut p5 as *mut _ as *mut c_void,
                &mut p6 as *mut _ as *mut c_void,
                &mut p7 as *mut _ as *mut c_void,
                &mut p8 as *mut _ as *mut c_void,
                &mut p9 as *mut _ as *mut c_void,
            ];
            return self.launch_grid_on_stream(
                fptr,
                if fam_idx == 9 {
                    "lsi4_rdna4_moe_gate_up_swiglu_bf16_mc"
                } else {
                    "lsi4_rdna4_moe_gate_up_swiglu_fp16_mc"
                },
                (inter_dim.div_ceil(64), 1, max_tiles_z),
                (block_x, 1, 1),
                stream,
                &mut params,
            );
        }
        let mut p0 = expert_ptrs as *mut c_void;
        let mut p1 = d_worklist_ptr as *mut c_void;
        let mut p2 = d_counters_ptr as *mut c_void;
        let mut p3 = d_sorted_routes_ptr as *mut c_void;
        let mut p4 = d_act_nat_tiles_ptr as *mut c_void;
        let mut p5 = d_act_h64_tiles_ptr as *mut c_void;
        let mut p6 = d_inter_nat_tiles_ptr;
        let mut p7 = down_input_scale_inv;
        let mut p8 = inter_dim;
        let mut p9 = hidden_dim;
        let mut p10 = inter_dtype;
        let mut p11 = down_prec_flags;
        let mut params: [*mut c_void; 12] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(
            fptr,
            "lsi4_rdna4_moe_gate_up_swiglu_mc",
            (inter_dim.div_ceil(64), 1, max_tiles_z),
            (block_x, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Launch intermediate `SwiGLU` + natural/`H_64` activation tile slicer from sticky `gate`/`up`
    /// route buffers (`lsi4_{rdna4,cdna}_moe_swiglu_slice_from_sticky`, used when `gate`/`up` span multiple
    /// subformat families, sub-64 companions, unaligned `inter_dim % 16 != 0`, or rotated `H_64` `down_proj`).
    ///
    /// Used by: `Lsi4Runtime::exec_moe_experts_plan`.
    /// Calls: `Self::require_fn`, `Self::is_rdna4`, and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_rdna4_moe_swiglu_slice_from_sticky(
        &self,
        max_tiles_z: u32,
        expert_ptrs: *const c_void,
        d_worklist_ptr: *const c_void,
        d_counters_ptr: *const c_void,
        d_sorted_routes_ptr: *const c_void,
        d_gate_sticky_ptr: *const c_void,
        d_up_sticky_ptr: *const c_void,
        down_sign_mask_ptr: *const c_void,
        down_sign_seed_u64: u64,
        d_inter_nat_tiles_ptr: *mut c_void,
        d_inter_h64_tiles_ptr: *mut c_void,
        down_input_scale_inv: f32,
        inter_dim: u32,
        inter_dtype: u32,
        down_transform_kind: u32,
        flags: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let fptr = self.require_fn(
            self.fn_rdna4_moe_swiglu_slice_from_sticky,
            "lsi4_rdna4_moe_swiglu_slice_from_sticky",
        )?;
        if inter_dim == 0 || max_tiles_z == 0 {
            return Ok(());
        }
        self.telemetry_h64_act_quant_launches
            .fetch_add(1, Ordering::Relaxed);
        let mut p0 = expert_ptrs as *mut c_void;
        let mut p1 = d_worklist_ptr as *mut c_void;
        let mut p2 = d_counters_ptr as *mut c_void;
        let mut p3 = d_sorted_routes_ptr as *mut c_void;
        let mut p4 = d_gate_sticky_ptr as *mut c_void;
        let mut p5 = d_up_sticky_ptr as *mut c_void;
        let mut p6 = down_sign_mask_ptr as *mut c_void;
        let mut p7 = down_sign_seed_u64;
        let mut p8 = d_inter_nat_tiles_ptr;
        let mut p9 = d_inter_h64_tiles_ptr;
        let mut p10 = down_input_scale_inv;
        let mut p11 = inter_dim;
        let mut p12 = inter_dtype;
        let mut p13 = down_transform_kind;
        let mut p14 = flags;
        let mut params: [*mut c_void; 15] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
            &mut p12 as *mut _ as *mut c_void,
            &mut p13 as *mut _ as *mut c_void,
            &mut p14 as *mut _ as *mut c_void,
        ];
        let block_x = if self.is_rdna4() { 128 } else { 256 };
        self.launch_grid_on_stream(
            fptr,
            "lsi4_rdna4_moe_swiglu_slice_from_sticky",
            (inter_dim.div_ceil(256), 1, max_tiles_z),
            (block_x, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Launch 3 of the RDNA 4 / CDNA grouped MoE pipeline (`lsi4_{rdna4,cdna}_moe_grouped_down_*_mc`
    /// and single-token `lsi4_rdna4_moe_grouped_down_fp32_n1_vdot`):
    /// `< 32 KB` `32`-bit integer Matrix-Core (or `N = 1` `8`-Wave32 `1`-cycle `v_dot4_i32_iu8`)
    /// grouped projection (`down_proj`, single-projection `exec_moe_grouped_desc`, or separate/multi-family
    /// `gate`/`up` via `MOE_DOWN_PROJ_SEL_SHIFT`).
    ///
    /// Used by: `Lsi4Runtime::{exec_moe_grouped_plan, exec_moe_experts_plan}`.
    /// Calls: `Self::require_fn`, `Self::is_rdna4`, and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_rdna4_moe_grouped_down_mc(
        &self,
        fam_idx: usize,
        n_tokens: u32,
        all_row_offsets_aligned16: bool,
        max_tiles_z: u32,
        expert_ptrs: *const c_void,
        d_worklist_ptr: *const c_void,
        d_counters_ptr: *const c_void,
        d_sorted_routes_ptr: *const c_void,
        d_act_nat_tiles_ptr: *const c_void,
        d_act_h64_tiles_ptr: *const c_void,
        d_route_sticky_out_ptr: *mut c_void,
        out_dim: u32,
        k_dim: u32,
        down_flags: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if out_dim == 0 || k_dim == 0 || max_tiles_z == 0 {
            return Ok(());
        }
        let max_tiles_m = if all_row_offsets_aligned16 {
            out_dim.div_ceil(16)
        } else {
            out_dim.div_ceil(16) + 1
        };
        if self.is_rdna4()
            && n_tokens == 1
            && !self.force_moe_fp32_wmma_for_test.load(Ordering::Relaxed)
            && matches!(fam_idx, MOE_FAM_IDX_DIRECT_FP32 | MOE_FAM_IDX_DYADIC_FP32)
        {
            let fptr = self.require_fn(
                self.fn_rdna4_moe_grouped_down_fp32_n1_vdot,
                "lsi4_rdna4_moe_grouped_down_fp32_n1_vdot",
            )?;
            self.telemetry_matrix_core_launches
                .fetch_add(1, Ordering::Relaxed);
            let fam_flag = if fam_idx == MOE_FAM_IDX_DIRECT_FP32 {
                MC_CALL_FAM_DIRECT_FP32
            } else {
                MC_CALL_FAM_DYADIC_FP32
            };
            let mut p0 = expert_ptrs as *mut c_void;
            let mut p1 = d_worklist_ptr as *mut c_void;
            let mut p2 = d_counters_ptr as *mut c_void;
            let mut p3 = d_sorted_routes_ptr as *mut c_void;
            let mut p4 = d_act_nat_tiles_ptr as *mut c_void;
            let mut p5 = d_act_h64_tiles_ptr as *mut c_void;
            let mut p6 = d_route_sticky_out_ptr;
            let mut p7 = out_dim;
            let mut p8 = k_dim;
            let mut p9 = down_flags | fam_flag;
            let mut params: [*mut c_void; 10] = [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut p4 as *mut _ as *mut c_void,
                &mut p5 as *mut _ as *mut c_void,
                &mut p6 as *mut _ as *mut c_void,
                &mut p7 as *mut _ as *mut c_void,
                &mut p8 as *mut _ as *mut c_void,
                &mut p9 as *mut _ as *mut c_void,
            ];
            return self.launch_grid_on_stream(
                fptr,
                "lsi4_rdna4_moe_grouped_down_fp32_n1_vdot",
                (max_tiles_m, 1, max_tiles_z),
                (256, 1, 1),
                stream,
                &mut params,
            );
        }
        if self.is_rdna4()
            && n_tokens == 1
            && !self.is_forcing_moe_int_wmma_for_test()
            && (down_flags & MC_CALL_SPLITK_U128) == 0
            && matches!(fam_idx, 0 | 1 | 3 | 4 | 5 | 6 | MOE_FAM_IDX_INT_N1_ALL)
        {
            let fptr = self.require_fn(
                self.fn_rdna4_moe_grouped_down_int_n1_vdot,
                "lsi4_rdna4_moe_grouped_down_int_n1_vdot",
            )?;
            self.telemetry_matrix_core_launches
                .fetch_add(1, Ordering::Relaxed);
            let fam_flag = match fam_idx {
                0 => MC_CALL_FLAG_RAW_MODE,
                1 => MC_CALL_FAM_DIRECT,
                3 => MC_CALL_FAM_SPARSE,
                4 => MC_CALL_FAM_SPARSE_INT8,
                5 => MC_CALL_FAM_SUB64_COMP,
                6 => MC_CALL_FAM_SUB64_CSP,
                _ => 0,
            };
            let mut p0 = expert_ptrs as *mut c_void;
            let mut p1 = d_worklist_ptr as *mut c_void;
            let mut p2 = d_counters_ptr as *mut c_void;
            let mut p3 = d_sorted_routes_ptr as *mut c_void;
            let mut p4 = d_act_nat_tiles_ptr as *mut c_void;
            let mut p5 = d_act_h64_tiles_ptr as *mut c_void;
            let mut p6 = d_route_sticky_out_ptr;
            let mut p7 = out_dim;
            let mut p8 = k_dim;
            let mut p9 = down_flags | fam_flag;
            let mut params: [*mut c_void; 10] = [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut p4 as *mut _ as *mut c_void,
                &mut p5 as *mut _ as *mut c_void,
                &mut p6 as *mut _ as *mut c_void,
                &mut p7 as *mut _ as *mut c_void,
                &mut p8 as *mut _ as *mut c_void,
                &mut p9 as *mut _ as *mut c_void,
            ];
            return self.launch_grid_on_stream(
                fptr,
                "lsi4_rdna4_moe_grouped_down_int_n1_vdot",
                (max_tiles_m, 1, max_tiles_z),
                (256, 1, 1),
                stream,
                &mut params,
            );
        }
        let opt_fn = self
            .fn_rdna4_moe_grouped_down_mc
            .get(fam_idx)
            .copied()
            .flatten();
        let fptr = self.require_fn(opt_fn, "lsi4_rdna4_moe_grouped_down_mc")?;
        self.telemetry_matrix_core_launches
            .fetch_add(1, Ordering::Relaxed);
        let block_x = if self.is_rdna4() { 128 } else { 256 };
        if fam_idx >= 9 {
            let mut p0 = expert_ptrs as *mut c_void;
            let mut p1 = d_worklist_ptr as *mut c_void;
            let mut p2 = d_counters_ptr as *mut c_void;
            let mut p3 = d_sorted_routes_ptr as *mut c_void;
            let mut p4 = d_act_nat_tiles_ptr as *mut c_void;
            let mut p5 = d_route_sticky_out_ptr;
            let mut p6 = out_dim;
            let mut p7 = k_dim;
            let mut p8 = down_flags;
            let mut params: [*mut c_void; 9] = [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut p4 as *mut _ as *mut c_void,
                &mut p5 as *mut _ as *mut c_void,
                &mut p6 as *mut _ as *mut c_void,
                &mut p7 as *mut _ as *mut c_void,
                &mut p8 as *mut _ as *mut c_void,
            ];
            return self.launch_grid_on_stream(
                fptr,
                if fam_idx == 9 {
                    "lsi4_rdna4_moe_grouped_down_bf16_mc"
                } else {
                    "lsi4_rdna4_moe_grouped_down_fp16_mc"
                },
                (max_tiles_m.div_ceil(4), 1, max_tiles_z),
                (block_x, 1, 1),
                stream,
                &mut params,
            );
        }
        let mut p0 = expert_ptrs as *mut c_void;
        let mut p1 = d_worklist_ptr as *mut c_void;
        let mut p2 = d_counters_ptr as *mut c_void;
        let mut p3 = d_sorted_routes_ptr as *mut c_void;
        let mut p4 = d_act_nat_tiles_ptr as *mut c_void;
        let mut p5 = d_act_h64_tiles_ptr as *mut c_void;
        let mut p6 = d_route_sticky_out_ptr;
        let mut p7 = out_dim;
        let mut p8 = k_dim;
        let mut p9 = down_flags;
        let mut params: [*mut c_void; 10] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(
            fptr,
            "lsi4_rdna4_moe_grouped_down_mc",
            (max_tiles_m.div_ceil(4), 1, max_tiles_z),
            (block_x, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Launch 4 of the RDNA 4 / CDNA grouped MoE pipeline (`lsi4_{rdna4,cdna}_moe_combine_{rne,fp32_rne}`):
    /// `0x0000` zero-filled deterministic smallest-expert-index `(expert_id, slot)` combine in
    /// sticky `i64` (or `u128` for `FP32`) with single-step IEEE-754 RNE + `0x07060302` pair-pack.
    ///
    /// Used by: `Lsi4Runtime::{exec_moe_grouped_plan, exec_moe_experts_plan}`.
    /// Calls: `Self::require_fn` and `Self::launch_grid_on_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_rdna4_moe_combine_rne(
        &self,
        use_u128: bool,
        expert_ptrs: *const c_void,
        expert_ids_ptr: *const c_void,
        expert_weights_ptr: *const c_void,
        d_route_sticky_ptr: *const c_void,
        d_native_route_f32_ptr: *const c_void,
        y_out_ptr: *mut c_void,
        num_experts: u32,
        n_tokens: u32,
        top_k: u32,
        out_dim: u32,
        out_dtype: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if n_tokens == 0 || out_dim == 0 {
            return Ok(());
        }
        let (opt_fn, label) = if use_u128 {
            (
                self.fn_rdna4_moe_combine_fp32_rne,
                "lsi4_rdna4_moe_combine_fp32_rne",
            )
        } else {
            (self.fn_rdna4_moe_combine_rne, "lsi4_rdna4_moe_combine_rne")
        };
        let fptr = self.require_fn(opt_fn, label)?;
        let col_items = if (out_dtype & 0xFF) == u32::from(LSI4_DTYPE_F32) {
            out_dim
        } else {
            out_dim.div_ceil(2)
        };
        let mut p0 = expert_ptrs as *mut c_void;
        let mut p1 = expert_ids_ptr as *mut c_void;
        let mut p2 = expert_weights_ptr as *mut c_void;
        let mut p3 = d_route_sticky_ptr as *mut c_void;
        let mut p4 = d_native_route_f32_ptr as *mut c_void;
        let mut p5 = y_out_ptr;
        let mut p6 = num_experts;
        let mut p7 = n_tokens;
        let mut p8 = top_k;
        let mut p9 = out_dim;
        let mut p10 = out_dtype;
        let mut params: [*mut c_void; 11] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(
            fptr,
            label,
            (col_items.div_ceil(256), n_tokens, 1),
            (256, 1, 1),
            stream,
            &mut params,
        )
    }

    /// Return `true` when all 4 pure-integer RDNA 4 grouped `Conv1d`/`Conv2d`/`Conv3d` `im2col` and
    /// `NHWC -> NCHW` transpose kernels (`b16` and `b32`) are loaded on this backend.
    ///
    /// Used by: `crate::runtime::conv_executor`.
    /// Calls: `Self::is_rdna4` and `Option::is_some`.
    #[inline]
    pub fn has_rdna4_conv_kernels(&self) -> bool {
        self.is_rdna4()
            && self.fn_rdna4_conv3d_im2col_b16.is_some()
            && self.fn_rdna4_conv3d_im2col_b32.is_some()
            && self.fn_rdna4_conv_nhwc_to_nchw_b16.is_some()
            && self.fn_rdna4_conv_nhwc_to_nchw_b32.is_some()
    }

    /// Launch RDNA 4 pure-integer grouped `Conv1d`/`Conv2d`/`Conv3d` `im2col`
    /// (`lsi4_rdna4_conv3d_im2col_b16` for `BF16`/`FP16` or `lsi4_rdna4_conv3d_im2col_b32` for `FP32`),
    /// unpacking `x_ptr` (`[B, G * C_in_g, D_in, H_in, W_in]`) into zero-padded `col_ptr`
    /// (`[G, B * S_out, K_patch]`) on `stream` (`x_ptr +0`, `col_ptr +8`, `Lsi4Conv3dParams +16` `by_value`).
    ///
    /// Used by: `crate::runtime::conv_executor`.
    /// Calls: `Self::require_fn` and `Self::launch_grid_on_stream`.
    pub fn launch_rdna4_conv3d_im2col(
        &self,
        is_b32: bool,
        x_ptr: *const c_void,
        col_ptr: *mut c_void,
        params_val: &Lsi4Conv3dParams,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if params_val.groups == 0
            || params_val.batch_size == 0
            || params_val.spatial_out_elems == 0
            || params_val.k_patch == 0
        {
            return Ok(());
        }
        let bs_total = params_val
            .batch_size
            .checked_mul(params_val.spatial_out_elems)
            .ok_or_else(|| "conv3d im2col batch_size * spatial_out_elems exceeds u32::MAX".to_string())?;
        let (opt_fn, label) = if is_b32 {
            (
                self.fn_rdna4_conv3d_im2col_b32,
                "lsi4_rdna4_conv3d_im2col_b32",
            )
        } else {
            (
                self.fn_rdna4_conv3d_im2col_b16,
                "lsi4_rdna4_conv3d_im2col_b16",
            )
        };
        let fptr = self.require_fn(opt_fn, label)?;
        let grid_x = params_val.k_patch.div_ceil(LSI4_CONV_IM2COL_TILE_K);
        let grid_y = bs_total.div_ceil(LSI4_CONV_IM2COL_ROWS_PER_WG);
        let grid_z = params_val.groups;
        let mut p0 = x_ptr as *mut c_void;
        let mut p1 = col_ptr;
        let mut p2 = *params_val;
        let mut params: [*mut c_void; 3] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(
            fptr,
            label,
            (grid_x, grid_y, grid_z),
            (LSI4_CONV_IM2COL_TILE_K, LSI4_CONV_IM2COL_ROWS_PER_WG, 1),
            stream,
            &mut params,
        )
    }

    /// Launch RDNA 4 bank-conflict-free `[32][33]` LDS `NHWC -> NCHW` transpose
    /// (`lsi4_rdna4_conv_nhwc_to_nchw_b16` for `BF16`/`FP16` or `lsi4_rdna4_conv_nhwc_to_nchw_b32` for `FP32`),
    /// mapping `src_ptr` (`[G, B * S_out, M_g]`) onto `dst_ptr` (`[B, G * M_g, S_out]`) on `stream`
    /// (`src_ptr +0`, `dst_ptr +8`, `Lsi4ConvTransposeParams +16` `by_value`).
    ///
    /// Used by: `crate::runtime::conv_executor`.
    /// Calls: `Self::require_fn` and `Self::launch_grid_on_stream`.
    pub fn launch_rdna4_conv_nhwc_to_nchw(
        &self,
        is_b32: bool,
        src_ptr: *const c_void,
        dst_ptr: *mut c_void,
        params_val: &Lsi4ConvTransposeParams,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if params_val.batch_size == 0
            || params_val.groups == 0
            || params_val.spatial_out_elems == 0
            || params_val.out_channels_per_group == 0
        {
            return Ok(());
        }
        let bg = params_val
            .batch_size
            .checked_mul(params_val.groups)
            .ok_or_else(|| "conv nhwc_to_nchw batch_size * groups exceeds u32::MAX".to_string())?;
        let (opt_fn, label) = if is_b32 {
            (
                self.fn_rdna4_conv_nhwc_to_nchw_b32,
                "lsi4_rdna4_conv_nhwc_to_nchw_b32",
            )
        } else {
            (
                self.fn_rdna4_conv_nhwc_to_nchw_b16,
                "lsi4_rdna4_conv_nhwc_to_nchw_b16",
            )
        };
        let fptr = self.require_fn(opt_fn, label)?;
        let grid_x = params_val.out_channels_per_group.div_ceil(LSI4_CONV_TRANSPOSE_TILE_DIM);
        let grid_y = params_val.spatial_out_elems.div_ceil(LSI4_CONV_TRANSPOSE_TILE_DIM);
        let mut p0 = src_ptr as *mut c_void;
        let mut p1 = dst_ptr;
        let mut p2 = *params_val;
        let mut params: [*mut c_void; 3] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
        ];
        self.launch_grid_on_stream(
            fptr,
            label,
            (grid_x, grid_y, bg),
            (LSI4_CONV_TRANSPOSE_TILE_DIM, LSI4_CONV_IM2COL_ROWS_PER_WG, 1),
            stream,
            &mut params,
        )
    }
}

impl Drop for HipBackend {
    /// Drain per-stream execution/MoE workspaces and cached MoE plans, synchronize the HIP device
    /// before releasing retained buffers, and unload the embedded `.hsaco` module via `hipModuleUnload`.
    ///
    /// Used by: Rust `Drop` glue when `Lsi4Runtime` or verification harnesses drop `HipBackend`.
    /// Calls: `HipApi::device_synchronize`, `VecDeque::clear`, and `HipApi::module_unload`.
    fn drop(&mut self) {
        let mut drained_ws = {
            let mut map = self
                .stream_workspaces
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *map)
        };
        let drained_moe = {
            let mut map = self
                .moe_workspaces
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *map)
        };
        let drained_plans = {
            let mut map = self
                .moe_plan_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *map)
        };
        if !drained_ws.is_empty() || !drained_moe.is_empty() || !drained_plans.is_empty() {
            unsafe {
                let _ = (self.api.device_synchronize)();
            }
            for (_, ws) in &mut drained_ws {
                ws.keepalive_ring.clear();
            }
            drop(drained_ws);
            drop(drained_moe);
            drop(drained_plans);
        }
        if !self.backbone_stream.is_null() {
            if let Some(destroy_s) = self.api.stream_destroy {
                unsafe {
                    let _ = (self.api.device_synchronize)();
                    let _ = destroy_s(self.backbone_stream);
                }
            }
            self.backbone_stream = ptr::null_mut();
        }
        if !self.module.is_null() {
            unsafe {
                let _ = (self.api.module_unload)(self.module);
            }
        }
    }
}

impl GpuVerifyBackend for HipBackend {
    type Workspace = HipWorkspace;
    type Nvfp4Weights = HipNvfp4Weights;
    type FunnelPlaneAWeights = HipFunnelPlaneAWeights;
    type FullBf16Weights = HipFullBf16Weights;
    type NativeBf16Weights = HipNativeBf16Weights;

    /// Return the short lowercase backend identifier `"hip"`.
    ///
    /// Used by: `GpuVerifyBackend` verification and benchmark runners (`crate::verification`).
    /// Calls: None.
    fn backend_id(&self) -> &'static str {
        "hip"
    }

    /// Return the detected AMD GPU device marketing name.
    ///
    /// Used by: `GpuVerifyBackend` verification and benchmark runners (`crate::verification`).
    /// Calls: `String::clone`.
    fn device_label(&self) -> String {
        self.device_name.clone()
    }

    /// Return a summary string pairing the loaded `.hsaco` ISA target with the resolved `libamdhip64.so` path.
    ///
    /// Used by: `GpuVerifyBackend` verification and benchmark runners (`crate::verification`).
    /// Calls: `std::format!`.
    fn driver_or_arch_info(&self) -> String {
        format!("arch={}, lib={}", self.loaded_arch, self.hip_library_path)
    }

    /// Allocate a reusable `HipWorkspace` for verification and micro-benchmarking.
    ///
    /// Used by: `GpuVerifyBackend` default methods and `run_single_backend_verification`.
    /// Calls: `Self::create_workspace`.
    fn create_bench_workspace(&self) -> Result<Self::Workspace, String> {
        self.create_workspace()
    }

    /// Verify 16-bit brain-float (`BF16`) block-exponent dequantization on GPU.
    ///
    /// Used by: `run_single_backend_verification`.
    /// Calls: `Self::dequant_bf16`.
    fn dequant_bf16_verify(&self, bufs: &GpuDequantBuffersBf16) -> Result<(Vec<u16>, f64), String> {
        self.dequant_bf16(bufs)
    }

    /// Verify 32-bit single-precision (`FP32`) block-exponent dequantization on GPU.
    ///
    /// Used by: `run_single_backend_verification`.
    /// Calls: `Self::dequant_f32`.
    fn dequant_f32_verify(&self, bufs: &GpuDequantBuffersF32) -> Result<(Vec<u32>, f64), String> {
        self.dequant_f32(bufs)
    }

    /// Verify tiled block-exponent 2-of-4 sparse signed 4-bit (`INT4`) Matrix-Core `GEMM` on GPU.
    ///
    /// Used by: `run_single_backend_verification`.
    /// Calls: `Self::gemm_octave_2of4_clz_f32`.
    fn gemm_octave_2of4_clz_verify(
        &self,
        bufs: &GpuGemmBuffers,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
    ) -> Result<(Vec<f32>, f64), String> {
        self.gemm_octave_2of4_clz_f32(bufs, x_packed_colmajor, n, act_scale_exp)
    }

    /// Upload packed `NVFP4` (`E2M1` + `UE4M3`) weights to persistent HIP device memory.
    ///
    /// Used by: `GpuVerifyBackend::{nvfp4_inreg_gemm_f32, nvfp4_inreg_gemv_f32, bench_nvfp4_pair}`.
    /// Calls: `Self::upload_nvfp4_weights`.
    fn upload_nvfp4(
        &self,
        w_nvfp4_u32: &[u32],
        w_scale_e4m3_pk: &[u32],
        tensor_scale_secondary: f32,
        m: usize,
        k: usize,
    ) -> Result<Self::Nvfp4Weights, String> {
        self.upload_nvfp4_weights(w_nvfp4_u32, w_scale_e4m3_pk, tensor_scale_secondary, m, k)
    }

    /// Upload Two-Plane `ExactFunnel` Plane-A weights (`q_hi8` + `e_max`) to persistent HIP device memory.
    ///
    /// Used by: `GpuVerifyBackend::{funnel_plane_a_gemm_f32, funnel_gemv_f32, bench_funnel_plane_a_pair}`.
    /// Calls: `Self::upload_funnel_plane_a_weights`.
    fn upload_funnel_plane_a(
        &self,
        plane_a_i8_packed: &[u32],
        plane_a_exp_max_packed: &[u32],
        m: usize,
        k: usize,
    ) -> Result<Self::FunnelPlaneAWeights, String> {
        self.upload_funnel_plane_a_weights(plane_a_i8_packed, plane_a_exp_max_packed, m, k)
    }

    /// Upload full-cascade lossless `BF16` interior weights and `CSR` sidebands to persistent HIP device memory.
    ///
    /// Used by: `GpuVerifyBackend::{full_bf16_gemm_f32, bench_full_bf16}`.
    /// Calls: `Self::upload_full_bf16_weights`.
    fn upload_full_bf16(
        &self,
        plane_a_i8_packed: &[u32],
        w_ulo4_u32: &[u32],
        plane_a_exp_max_packed: &[u32],
        row_tail_offsets: &[u32],
        tail_k_indices: &[u32],
        tail_sm8_meta: &[u32],
        row_esc_offsets: &[u32],
        esc_k_indices: &[u32],
        esc_raw_hi16: &[u32],
        m: usize,
        k: usize,
    ) -> Result<Self::FullBf16Weights, String> {
        self.upload_full_bf16_weights(
            plane_a_i8_packed,
            w_ulo4_u32,
            plane_a_exp_max_packed,
            row_tail_offsets,
            tail_k_indices,
            tail_sm8_meta,
            row_esc_offsets,
            esc_k_indices,
            esc_raw_hi16,
            m,
            k,
        )
    }

    /// Upload packed native `BF16` baseline weight pairs to persistent HIP device memory.
    ///
    /// Used by: `GpuVerifyBackend::{native_bf16_gemv_f32, native_bf16_gemm_f32, bench_native_bf16_pair}`.
    /// Calls: `Self::upload_native_bf16_weights`.
    fn upload_native_bf16(
        &self,
        w_bf16_pairs: &[u32],
        m: usize,
        k: usize,
    ) -> Result<Self::NativeBf16Weights, String> {
        self.upload_native_bf16_weights(w_bf16_pairs, m, k)
    }

    /// Benchmark in-register `NVFP4` Matrix-Core `GEMM` using pre-allocated `HipWorkspace`.
    ///
    /// Used by: `GpuVerifyBackend::{bench_nvfp4_inreg_gemm_f32, bench_nvfp4_pair}`.
    /// Calls: `Self::bench_nvfp4_inreg_gemm_f32_ws`.
    fn bench_nvfp4_inreg_gemm_with_ws(
        &self,
        ws: &mut Self::Workspace,
        w: &Self::Nvfp4Weights,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String> {
        self.bench_nvfp4_inreg_gemm_f32_ws(ws, w, x_packed_colmajor, n, act_scale_exp, warmup, iters)
    }

    /// Benchmark in-register `NVFP4` single-token `GEMV` using pre-allocated `HipWorkspace`.
    ///
    /// Used by: `GpuVerifyBackend::{bench_nvfp4_inreg_gemv_f32, bench_nvfp4_pair}`.
    /// Calls: `Self::bench_nvfp4_inreg_gemv_f32_ws`.
    fn bench_nvfp4_inreg_gemv_with_ws(
        &self,
        ws: &mut Self::Workspace,
        w: &Self::Nvfp4Weights,
        x_f32: &[f32],
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String> {
        self.bench_nvfp4_inreg_gemv_f32_ws(ws, w, x_f32, warmup, iters)
    }

    /// Benchmark Two-Plane `ExactFunnel` Plane-A Matrix-Core `GEMM` using pre-allocated `HipWorkspace`.
    ///
    /// Used by: `GpuVerifyBackend::{bench_funnel_plane_a_gemm_f32, bench_funnel_plane_a_pair}`.
    /// Calls: `Self::bench_funnel_plane_a_gemm_f32_ws`.
    fn bench_funnel_plane_a_gemm_with_ws(
        &self,
        ws: &mut Self::Workspace,
        w: &Self::FunnelPlaneAWeights,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String> {
        self.bench_funnel_plane_a_gemm_f32_ws(ws, w, x_packed_colmajor, n, act_scale_exp, warmup, iters)
    }

    /// Benchmark Two-Plane `ExactFunnel` Plane-A single-token `GEMV` using pre-allocated `HipWorkspace`.
    ///
    /// Used by: `GpuVerifyBackend::{bench_funnel_gemv_f32, bench_funnel_plane_a_pair}`.
    /// Calls: `Self::bench_funnel_gemv_f32_ws`.
    fn bench_funnel_gemv_with_ws(
        &self,
        ws: &mut Self::Workspace,
        w: &Self::FunnelPlaneAWeights,
        x_f32: &[f32],
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String> {
        self.bench_funnel_gemv_f32_ws(ws, w, x_f32, warmup, iters)
    }

    /// Benchmark full-cascade lossless `BF16` interior Matrix-Core `GEMM` using pre-allocated `HipWorkspace`.
    ///
    /// Used by: `GpuVerifyBackend::{bench_full_bf16_gemm_f32, bench_full_bf16}`.
    /// Calls: `Self::bench_full_bf16_gemm_f32_ws`.
    fn bench_full_bf16_gemm_with_ws(
        &self,
        ws: &mut Self::Workspace,
        w: &Self::FullBf16Weights,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String> {
        self.bench_full_bf16_gemm_f32_ws(
            ws,
            w,
            x_packed_colmajor,
            n,
            act_scale_exp,
            warmup,
            iters,
        )
    }

    /// Benchmark native `BF16` baseline single-token `GEMV` using pre-allocated `HipWorkspace`.
    ///
    /// Used by: `GpuVerifyBackend::{bench_native_bf16_gemv_f32, bench_native_bf16_pair}`.
    /// Calls: `Self::bench_native_bf16_gemv_f32_ws`.
    fn bench_native_bf16_gemv_with_ws(
        &self,
        ws: &mut Self::Workspace,
        w: &Self::NativeBf16Weights,
        x_f32: &[f32],
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String> {
        self.bench_native_bf16_gemv_f32_ws(ws, w, x_f32, warmup, iters)
    }

    /// Benchmark native `BF16` baseline Matrix-Core `GEMM` using pre-allocated `HipWorkspace`.
    ///
    /// Used by: `GpuVerifyBackend::{bench_native_bf16_gemm_f32, bench_native_bf16_pair}`.
    /// Calls: `Self::bench_native_bf16_gemm_f32_ws`.
    fn bench_native_bf16_gemm_with_ws(
        &self,
        ws: &mut Self::Workspace,
        w: &Self::NativeBf16Weights,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String> {
        self.bench_native_bf16_gemm_f32_ws(ws, w, x_packed_colmajor, n, act_scale_exp, warmup, iters)
    }
}

impl HipBackend {
    /// Return the dedicated non-blocking HIP stream used by `GpuBackboneBackend` eager and
    /// `hipGraph_t` decode capture/replay execution.
    #[inline]
    pub fn backbone_stream(&self) -> *mut c_void {
        self.backbone_stream
    }

    #[inline]
    fn backbone_dummy_ptr(&self) -> u64 {
        self.backbone_dummy_ro_buf
            .as_ref()
            .map(|b| b.as_raw_ptr() as usize as u64)
            .unwrap_or(0)
    }

    /// Synchronize the dedicated `backbone_stream` directly without bumping intra-layer operator
    /// `telemetry_stream_sync_calls` (used at model-boundary readback).
    pub fn sync_backbone_stream_internal(&self) -> Result<(), String> {
        let rc = if let Some(sync_fn) = self.api.stream_synchronize {
            unsafe { sync_fn(self.backbone_stream) }
        } else {
            unsafe { (self.api.device_synchronize)() }
        };
        if rc != 0 {
            return Err(format!("hipStreamSynchronize(backbone) failed: rc={}", rc));
        }
        Ok(())
    }

    #[inline]
    fn launch_backbone_wg256(
        &self,
        func_opt: Option<*mut c_void>,
        name: &str,
        gx: u32,
        gy: u32,
        gz: u32,
        stream: *mut c_void,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        if gx == 0 || gy == 0 || gz == 0 {
            return Ok(());
        }
        let func = func_opt.ok_or_else(|| {
            format!(
                "RDNA 4 backbone kernel '{}' unavailable on arch '{}'",
                name, self.loaded_arch
            )
        })?;
        let rc = unsafe {
            (self.api.module_launch_kernel)(
                func,
                gx,
                gy,
                gz,
                256,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(format!("hipModuleLaunchKernel({}) failed: rc={}", name, rc));
        }
        Ok(())
    }
}

impl GpuBackboneBackend for HipBackend {
    type Buffer = HipBuffer<u8>;
    type Recorder = HipBackboneRecorder;
    type Graph = HipCapturedGraph;

    #[inline]
    fn backbone_backend_code(&self) -> u32 {
        crate::common::gpu_abi_layout::LSI4_BACKEND_HIP as u32
    }

    fn alloc_zero_buf(&self, _label: &str, bytes: usize) -> Result<Self::Buffer, String> {
        let n = bytes.max(16);
        let buf = HipBuffer::<u8>::alloc_raw(&self.api, n)?;
        if let Some(ms) = self.api.memset_async {
            let rc = unsafe { ms(buf.as_raw_ptr() as *mut c_void, 0, n, self.backbone_stream) };
            if rc != 0 {
                return Err(format!("hipMemsetAsync(backbone) failed: rc={}", rc));
            }
            self.sync_backbone_stream_internal()?;
        } else {
            let zeros = vec![0u8; n];
            let rc = unsafe {
                (self.api.memcpy)(
                    buf.as_raw_ptr() as *mut c_void,
                    zeros.as_ptr() as *const c_void,
                    n,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                )
            };
            if rc != 0 {
                return Err(format!("hipMemcpy(zero) failed: rc={}", rc));
            }
        }
        Ok(buf)
    }

    fn upload_bytes_buf(&self, _label: &str, data: &[u8]) -> Result<Self::Buffer, String> {
        if data.is_empty() {
            return self.alloc_zero_buf("hip_empty", 16);
        }
        let (buf, _) = HipBuffer::upload_raw(&self.api, data)?;
        Ok(buf)
    }

    fn write_buf(&self, dst: &Self::Buffer, byte_offset: u64, data: &[u8]) -> Result<(), String> {
        if data.is_empty() {
            return Ok(());
        }
        let dst_ptr = (dst.as_raw_ptr() as usize as u64).wrapping_add(byte_offset) as *mut c_void;
        let rc = if let Some(mc_async) = self.api.memcpy_async {
            let r = unsafe {
                mc_async(
                    dst_ptr,
                    data.as_ptr() as *const c_void,
                    data.len(),
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    self.backbone_stream,
                )
            };
            if r == 0 {
                self.sync_backbone_stream_internal()?;
            }
            r
        } else {
            unsafe {
                (self.api.memcpy)(
                    dst_ptr,
                    data.as_ptr() as *const c_void,
                    data.len(),
                    HIP_MEMCPY_HOST_TO_DEVICE,
                )
            }
        };
        if rc != 0 {
            return Err(format!("hipMemcpy(H2D backbone) failed: rc={}", rc));
        }
        Ok(())
    }

    fn read_buf(&self, src: &Self::Buffer, byte_offset: u64, dst: &mut [u8]) -> Result<(), String> {
        if dst.is_empty() {
            return Ok(());
        }
        let src_ptr =
            (src.as_raw_ptr() as usize as u64).wrapping_add(byte_offset) as *const c_void;
        let rc = if let Some(mc_async) = self.api.memcpy_async {
            let r = unsafe {
                mc_async(
                    dst.as_mut_ptr() as *mut c_void,
                    src_ptr,
                    dst.len(),
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    self.backbone_stream,
                )
            };
            if r == 0 {
                self.sync_backbone_stream_internal()?;
            }
            r
        } else {
            unsafe {
                (self.api.memcpy)(
                    dst.as_mut_ptr() as *mut c_void,
                    src_ptr,
                    dst.len(),
                    HIP_MEMCPY_DEVICE_TO_HOST,
                )
            }
        };
        if rc != 0 {
            return Err(format!("hipMemcpy(D2H backbone) failed: rc={}", rc));
        }
        Ok(())
    }

    #[inline]
    fn buf_slice(&self, buf: &Self::Buffer) -> BackboneBufSlice {
        BackboneBufSlice {
            raw_handle: buf.as_raw_ptr() as usize as u64,
            byte_offset: 0,
            byte_len: buf.byte_len() as u64,
        }
    }

    fn record_copy_buf(
        &self,
        rec: &mut Self::Recorder,
        src: BackboneBufSlice,
        dst: BackboneBufSlice,
        bytes: u64,
    ) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        let mc_async = self
            .api
            .memcpy_async
            .ok_or_else(|| "hipMemcpyAsync unavailable".to_string())?;
        let rc = unsafe {
            mc_async(
                dst.device_ptr_u64() as *mut c_void,
                src.device_ptr_u64() as *const c_void,
                bytes as usize,
                HIP_MEMCPY_DEVICE_TO_DEVICE,
                rec.stream,
            )
        };
        if rc != 0 {
            return Err(format!("hipMemcpyAsync(D2D backbone) failed: rc={}", rc));
        }
        Ok(())
    }

    #[inline]
    fn record_barrier(&self, _rec: &mut Self::Recorder) {
        // HIP streams execute kernels in strict FIFO order; no explicit barrier needed.
    }

    fn begin_eager(&self) -> Result<Self::Recorder, String> {
        Ok(HipBackboneRecorder {
            stream: self.backbone_stream,
            is_capturing: false,
        })
    }

    fn submit_eager_and_wait(&self, _rec: Self::Recorder) -> Result<(), String> {
        self.sync_backbone_stream_internal()
    }

    fn begin_graph_capture(&self) -> Result<Self::Recorder, String> {
        let begin_fn = self
            .api
            .stream_begin_capture
            .ok_or_else(|| "hipStreamBeginCapture unavailable".to_string())?;
        self.sync_backbone_stream_internal()?;
        // hipStreamCaptureModeThreadLocal = 1
        let rc = unsafe { begin_fn(self.backbone_stream, 1) };
        if rc != 0 {
            return Err(format!("hipStreamBeginCapture failed: rc={}", rc));
        }
        Ok(HipBackboneRecorder {
            stream: self.backbone_stream,
            is_capturing: true,
        })
    }

    fn end_graph_capture(&self, rec: Self::Recorder) -> Result<Self::Graph, String> {
        let end_fn = self
            .api
            .stream_end_capture
            .ok_or_else(|| "hipStreamEndCapture unavailable".to_string())?;
        let inst_fn = self
            .api
            .graph_instantiate
            .ok_or_else(|| "hipGraphInstantiate unavailable".to_string())?;
        let mut raw_graph: *mut c_void = ptr::null_mut();
        let rc = unsafe { end_fn(rec.stream, &mut raw_graph) };
        if rc != 0 || raw_graph.is_null() {
            return Err(format!("hipStreamEndCapture failed: rc={}", rc));
        }
        let mut graph_exec: *mut c_void = ptr::null_mut();
        let irc = unsafe {
            inst_fn(
                &mut graph_exec,
                raw_graph,
                ptr::null_mut(),
                ptr::null_mut(),
                0,
            )
        };
        if let Some(destroy_g) = self.api.graph_destroy {
            unsafe {
                let _ = destroy_g(raw_graph);
            }
        }
        if irc != 0 || graph_exec.is_null() {
            return Err(format!("hipGraphInstantiate failed: rc={}", irc));
        }
        Ok(HipCapturedGraph {
            api: Arc::clone(&self.api),
            graph_exec,
            stream: rec.stream,
        })
    }

    fn replay_graph_steps(&self, graph: &Self::Graph, steps: u32) -> Result<(), String> {
        if steps == 0 {
            return Ok(());
        }
        let launch_fn = self
            .api
            .graph_launch
            .ok_or_else(|| "hipGraphLaunch unavailable".to_string())?;
        for _ in 0..steps {
            let rc = unsafe { launch_fn(graph.graph_exec, graph.stream) };
            if rc != 0 {
                return Err(format!("hipGraphLaunch failed: rc={}", rc));
            }
        }
        self.sync_backbone_stream_internal()
    }

    fn record_rmsnorm(
        &self,
        rec: &mut Self::Recorder,
        x: BackboneBufSlice,
        w: BackboneBufSlice,
        out: BackboneBufSlice,
        n_rows: u32,
        d_cols: u32,
        in_dtype: u8,
        w_dtype: u8,
        out_dtype: u8,
        flags: u32,
        eps: f32,
        row_stride: u32,
    ) -> Result<(), String> {
        let mut p_x = x.device_ptr_u64();
        let mut p_w = w.device_ptr_u64();
        let mut p_out = out.device_ptr_u64();
        let mut n = n_rows;
        let mut d = d_cols;
        let mut dt_pk = (in_dtype as u32) | ((w_dtype as u32) << 8) | ((out_dtype as u32) << 16);
        let mut fl = flags;
        let mut ep = eps;
        let mut rs = row_stride;
        let mut args: [*mut c_void; 9] = [
            (&mut p_x as *mut u64) as *mut c_void,
            (&mut p_w as *mut u64) as *mut c_void,
            (&mut p_out as *mut u64) as *mut c_void,
            (&mut n as *mut u32) as *mut c_void,
            (&mut d as *mut u32) as *mut c_void,
            (&mut dt_pk as *mut u32) as *mut c_void,
            (&mut fl as *mut u32) as *mut c_void,
            (&mut ep as *mut f32) as *mut c_void,
            (&mut rs as *mut u32) as *mut c_void,
        ];
        self.launch_backbone_wg256(
            self.fn_rdna4_backbone_rmsnorm,
            "lsi4_rdna4_backbone_rmsnorm",
            n_rows,
            1,
            1,
            rec.stream,
            &mut args,
        )
    }

    fn record_layernorm(
        &self,
        rec: &mut Self::Recorder,
        x: BackboneBufSlice,
        w: BackboneBufSlice,
        bias: Option<BackboneBufSlice>,
        out: BackboneBufSlice,
        n_rows: u32,
        d_cols: u32,
        in_dtype: u8,
        w_dtype: u8,
        out_dtype: u8,
        bias_dtype: u8,
        eps: f32,
        row_stride: u32,
    ) -> Result<(), String> {
        let mut p_x = x.device_ptr_u64();
        let mut p_w = w.device_ptr_u64();
        let mut p_b = bias
            .map(|b| b.device_ptr_u64())
            .unwrap_or_else(|| self.backbone_dummy_ptr());
        let mut p_out = out.device_ptr_u64();
        let mut n = n_rows;
        let mut d = d_cols;
        let mut dt_pk = (in_dtype as u32)
            | ((w_dtype as u32) << 8)
            | ((out_dtype as u32) << 16)
            | ((bias_dtype as u32) << 24);
        let mut fl = u32::from(bias.is_some());
        let mut ep = eps;
        let mut rs = row_stride;
        let mut args: [*mut c_void; 10] = [
            (&mut p_x as *mut u64) as *mut c_void,
            (&mut p_w as *mut u64) as *mut c_void,
            (&mut p_b as *mut u64) as *mut c_void,
            (&mut p_out as *mut u64) as *mut c_void,
            (&mut n as *mut u32) as *mut c_void,
            (&mut d as *mut u32) as *mut c_void,
            (&mut dt_pk as *mut u32) as *mut c_void,
            (&mut fl as *mut u32) as *mut c_void,
            (&mut ep as *mut f32) as *mut c_void,
            (&mut rs as *mut u32) as *mut c_void,
        ];
        self.launch_backbone_wg256(
            self.fn_rdna4_backbone_layernorm,
            "lsi4_rdna4_backbone_layernorm",
            n_rows,
            1,
            1,
            rec.stream,
            &mut args,
        )
    }

    fn record_rope_split_qkv_cache(
        &self,
        rec: &mut Self::Recorder,
        q_in: BackboneBufSlice,
        k_in: BackboneBufSlice,
        v_in: BackboneBufSlice,
        seq_pos: BackboneBufSlice,
        q_out: BackboneBufSlice,
        k_cache: BackboneBufSlice,
        v_cache: BackboneBufSlice,
        n_tokens: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        max_seq_len: u32,
        in_dtype: u8,
        out_dtype: u8,
        flags: u32,
        rope_theta: f32,
        freq_scale: f32,
        pos_override: u32,
    ) -> Result<(), String> {
        let mut p_qi = q_in.device_ptr_u64();
        let mut p_ki = k_in.device_ptr_u64();
        let mut p_vi = v_in.device_ptr_u64();
        let mut p_sp = seq_pos.device_ptr_u64();
        let mut p_qo = q_out.device_ptr_u64();
        let mut p_kc = k_cache.device_ptr_u64();
        let mut p_vc = v_cache.device_ptr_u64();
        let mut n = n_tokens;
        let mut nq = n_q_heads;
        let mut nkv = n_kv_heads;
        let mut hd = head_dim;
        let mut rd = rotary_dim;
        let mut msl = max_seq_len;
        let mut dt_pk = (in_dtype as u32) | ((out_dtype as u32) << 8);
        let mut fl = flags;
        let mut rt = rope_theta;
        let mut fs = freq_scale;
        let mut po = pos_override;
        let mut args: [*mut c_void; 18] = [
            (&mut p_qi as *mut u64) as *mut c_void,
            (&mut p_ki as *mut u64) as *mut c_void,
            (&mut p_vi as *mut u64) as *mut c_void,
            (&mut p_sp as *mut u64) as *mut c_void,
            (&mut p_qo as *mut u64) as *mut c_void,
            (&mut p_kc as *mut u64) as *mut c_void,
            (&mut p_vc as *mut u64) as *mut c_void,
            (&mut n as *mut u32) as *mut c_void,
            (&mut nq as *mut u32) as *mut c_void,
            (&mut nkv as *mut u32) as *mut c_void,
            (&mut hd as *mut u32) as *mut c_void,
            (&mut rd as *mut u32) as *mut c_void,
            (&mut msl as *mut u32) as *mut c_void,
            (&mut dt_pk as *mut u32) as *mut c_void,
            (&mut fl as *mut u32) as *mut c_void,
            (&mut rt as *mut f32) as *mut c_void,
            (&mut fs as *mut f32) as *mut c_void,
            (&mut po as *mut u32) as *mut c_void,
        ];
        self.launch_backbone_wg256(
            self.fn_rdna4_backbone_rope_split_qkv_cache,
            "lsi4_rdna4_backbone_rope_split_qkv_cache",
            n_tokens,
            n_q_heads + n_kv_heads,
            1,
            rec.stream,
            &mut args,
        )
    }

    fn record_rope_gptneox_qkv_cache(
        &self,
        rec: &mut Self::Recorder,
        qkv_in: BackboneBufSlice,
        seq_pos: BackboneBufSlice,
        q_out: BackboneBufSlice,
        k_cache: BackboneBufSlice,
        v_cache: BackboneBufSlice,
        n_tokens: u32,
        n_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        max_seq_len: u32,
        in_dtype: u8,
        out_dtype: u8,
        flags: u32,
        rope_theta: f32,
        freq_scale: f32,
        pos_override: u32,
    ) -> Result<(), String> {
        let mut p_qkv = qkv_in.device_ptr_u64();
        let mut p_sp = seq_pos.device_ptr_u64();
        let mut p_qo = q_out.device_ptr_u64();
        let mut p_kc = k_cache.device_ptr_u64();
        let mut p_vc = v_cache.device_ptr_u64();
        let mut n = n_tokens;
        let mut nh = n_heads;
        let mut hd = head_dim;
        let mut rd = rotary_dim;
        let mut msl = max_seq_len;
        let mut dt_pk = (in_dtype as u32) | ((out_dtype as u32) << 8);
        let mut fl = flags;
        let mut rt = rope_theta;
        let mut fs = freq_scale;
        let mut po = pos_override;
        let mut args: [*mut c_void; 15] = [
            (&mut p_qkv as *mut u64) as *mut c_void,
            (&mut p_sp as *mut u64) as *mut c_void,
            (&mut p_qo as *mut u64) as *mut c_void,
            (&mut p_kc as *mut u64) as *mut c_void,
            (&mut p_vc as *mut u64) as *mut c_void,
            (&mut n as *mut u32) as *mut c_void,
            (&mut nh as *mut u32) as *mut c_void,
            (&mut hd as *mut u32) as *mut c_void,
            (&mut rd as *mut u32) as *mut c_void,
            (&mut msl as *mut u32) as *mut c_void,
            (&mut dt_pk as *mut u32) as *mut c_void,
            (&mut fl as *mut u32) as *mut c_void,
            (&mut rt as *mut f32) as *mut c_void,
            (&mut fs as *mut f32) as *mut c_void,
            (&mut po as *mut u32) as *mut c_void,
        ];
        self.launch_backbone_wg256(
            self.fn_rdna4_backbone_rope_gptneox_qkv_cache,
            "lsi4_rdna4_backbone_rope_gptneox_qkv_cache",
            n_tokens,
            n_heads,
            1,
            rec.stream,
            &mut args,
        )
    }

    fn record_attn_decode_n1_gqa(
        &self,
        rec: &mut Self::Recorder,
        q: BackboneBufSlice,
        k_cache: BackboneBufSlice,
        v_cache: BackboneBufSlice,
        seq_pos: BackboneBufSlice,
        out: BackboneBufSlice,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq_len: u32,
        q_dtype: u8,
        kv_dtype: u8,
        out_dtype: u8,
        flags: u32,
        scale: f32,
        kv_len_override: u32,
    ) -> Result<(), String> {
        let mut p_q = q.device_ptr_u64();
        let mut p_kc = k_cache.device_ptr_u64();
        let mut p_vc = v_cache.device_ptr_u64();
        let mut p_sp = seq_pos.device_ptr_u64();
        let mut p_out = out.device_ptr_u64();
        let mut nq = n_q_heads;
        let mut nkv = n_kv_heads;
        let mut hd = head_dim;
        let mut msl = max_seq_len;
        let mut dt_pk = (q_dtype as u32) | ((kv_dtype as u32) << 8) | ((out_dtype as u32) << 16);
        let mut fl = flags;
        let mut sc = scale;
        let mut kvo = kv_len_override;
        let mut args: [*mut c_void; 13] = [
            (&mut p_q as *mut u64) as *mut c_void,
            (&mut p_kc as *mut u64) as *mut c_void,
            (&mut p_vc as *mut u64) as *mut c_void,
            (&mut p_sp as *mut u64) as *mut c_void,
            (&mut p_out as *mut u64) as *mut c_void,
            (&mut nq as *mut u32) as *mut c_void,
            (&mut nkv as *mut u32) as *mut c_void,
            (&mut hd as *mut u32) as *mut c_void,
            (&mut msl as *mut u32) as *mut c_void,
            (&mut dt_pk as *mut u32) as *mut c_void,
            (&mut fl as *mut u32) as *mut c_void,
            (&mut sc as *mut f32) as *mut c_void,
            (&mut kvo as *mut u32) as *mut c_void,
        ];
        self.launch_backbone_wg256(
            self.fn_rdna4_backbone_attn_decode_n1_gqa,
            "lsi4_rdna4_backbone_attn_decode_n1_gqa",
            n_q_heads,
            1,
            1,
            rec.stream,
            &mut args,
        )
    }

    fn record_attn_batched(
        &self,
        rec: &mut Self::Recorder,
        q: BackboneBufSlice,
        k: BackboneBufSlice,
        v: BackboneBufSlice,
        seq_pos: BackboneBufSlice,
        out: BackboneBufSlice,
        n_q: u32,
        n_kv: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq_len: u32,
        q_dtype: u8,
        kv_dtype: u8,
        out_dtype: u8,
        flags: u32,
        scale: f32,
        pos_override: u32,
    ) -> Result<(), String> {
        let mut p_q = q.device_ptr_u64();
        let mut p_k = k.device_ptr_u64();
        let mut p_v = v.device_ptr_u64();
        let mut p_sp = seq_pos.device_ptr_u64();
        let mut p_out = out.device_ptr_u64();
        let mut nqt = n_q;
        let mut nkvt = n_kv;
        let mut nqh = n_q_heads;
        let mut nkvh = n_kv_heads;
        let mut hd = head_dim;
        let mut msl = max_seq_len;
        let mut dt_pk = (q_dtype as u32) | ((kv_dtype as u32) << 8) | ((out_dtype as u32) << 16);
        let mut fl = flags;
        let mut sc = scale;
        let mut po = pos_override;
        let mut args: [*mut c_void; 15] = [
            (&mut p_q as *mut u64) as *mut c_void,
            (&mut p_k as *mut u64) as *mut c_void,
            (&mut p_v as *mut u64) as *mut c_void,
            (&mut p_sp as *mut u64) as *mut c_void,
            (&mut p_out as *mut u64) as *mut c_void,
            (&mut nqt as *mut u32) as *mut c_void,
            (&mut nkvt as *mut u32) as *mut c_void,
            (&mut nqh as *mut u32) as *mut c_void,
            (&mut nkvh as *mut u32) as *mut c_void,
            (&mut hd as *mut u32) as *mut c_void,
            (&mut msl as *mut u32) as *mut c_void,
            (&mut dt_pk as *mut u32) as *mut c_void,
            (&mut fl as *mut u32) as *mut c_void,
            (&mut sc as *mut f32) as *mut c_void,
            (&mut po as *mut u32) as *mut c_void,
        ];
        self.launch_backbone_wg256(
            self.fn_rdna4_backbone_attn_batched,
            "lsi4_rdna4_backbone_attn_batched",
            n_q,
            n_q_heads,
            1,
            rec.stream,
            &mut args,
        )
    }

    fn record_elem_swiglu_mul(
        &self,
        rec: &mut Self::Recorder,
        gate: BackboneBufSlice,
        up: BackboneBufSlice,
        shared_gate: Option<BackboneBufSlice>,
        out: BackboneBufSlice,
        total_elems: u32,
        row_width: u32,
        in_dtype: u8,
        out_dtype: u8,
        shared_gate_dtype: u8,
        flags: u32,
    ) -> Result<(), String> {
        let mut p_g = gate.device_ptr_u64();
        let mut p_u = up.device_ptr_u64();
        let mut p_sg = shared_gate
            .map(|b| b.device_ptr_u64())
            .unwrap_or_else(|| self.backbone_dummy_ptr());
        let mut p_out = out.device_ptr_u64();
        let mut tot = total_elems;
        let mut d = row_width;
        let mut dt_pk =
            (in_dtype as u32) | ((out_dtype as u32) << 8) | ((shared_gate_dtype as u32) << 16);
        let mut fl = flags;
        let mut args: [*mut c_void; 8] = [
            (&mut p_g as *mut u64) as *mut c_void,
            (&mut p_u as *mut u64) as *mut c_void,
            (&mut p_sg as *mut u64) as *mut c_void,
            (&mut p_out as *mut u64) as *mut c_void,
            (&mut tot as *mut u32) as *mut c_void,
            (&mut d as *mut u32) as *mut c_void,
            (&mut dt_pk as *mut u32) as *mut c_void,
            (&mut fl as *mut u32) as *mut c_void,
        ];
        self.launch_backbone_wg256(
            self.fn_rdna4_backbone_elem_swiglu_mul,
            "lsi4_rdna4_backbone_elem_swiglu_mul",
            total_elems.div_ceil(256),
            1,
            1,
            rec.stream,
            &mut args,
        )
    }

    fn record_elem_gelu(
        &self,
        rec: &mut Self::Recorder,
        x: BackboneBufSlice,
        out: BackboneBufSlice,
        total_elems: u32,
        in_dtype: u8,
        out_dtype: u8,
        tanh_approx: bool,
    ) -> Result<(), String> {
        let mut p_x = x.device_ptr_u64();
        let mut p_out = out.device_ptr_u64();
        let mut tot = total_elems;
        let mut dt_pk = (in_dtype as u32) | ((out_dtype as u32) << 8);
        let mut mode = u32::from(tanh_approx);
        let mut args: [*mut c_void; 5] = [
            (&mut p_x as *mut u64) as *mut c_void,
            (&mut p_out as *mut u64) as *mut c_void,
            (&mut tot as *mut u32) as *mut c_void,
            (&mut dt_pk as *mut u32) as *mut c_void,
            (&mut mode as *mut u32) as *mut c_void,
        ];
        self.launch_backbone_wg256(
            self.fn_rdna4_backbone_elem_gelu,
            "lsi4_rdna4_backbone_elem_gelu",
            total_elems.div_ceil(256),
            1,
            1,
            rec.stream,
            &mut args,
        )
    }

    fn record_elem_residual_and_fusion(
        &self,
        rec: &mut Self::Recorder,
        a: BackboneBufSlice,
        b: Option<BackboneBufSlice>,
        c: Option<BackboneBufSlice>,
        out: BackboneBufSlice,
        op_kind: u32,
        count: u32,
        dim0: u32,
        dim1: u32,
        dim2: u32,
        dtypes_packed: u32,
        flags: u32,
        param0: u32,
        param1: u32,
        alpha: f32,
        beta: f32,
    ) -> Result<(), String> {
        let mut p_a = a.device_ptr_u64();
        let mut p_b = b
            .map(|s| s.device_ptr_u64())
            .unwrap_or_else(|| self.backbone_dummy_ptr());
        let mut p_c = c
            .map(|s| s.device_ptr_u64())
            .unwrap_or_else(|| self.backbone_dummy_ptr());
        let mut p_out = out.device_ptr_u64();
        let mut op = op_kind;
        let mut cnt = count;
        let mut d0 = dim0;
        let mut d1 = dim1;
        let mut d2 = dim2;
        let mut dt_pk = dtypes_packed;
        let mut fl = flags;
        let mut p0 = param0;
        let mut p1 = param1;
        let mut al = alpha;
        let mut be = beta;
        let mut args: [*mut c_void; 15] = [
            (&mut p_a as *mut u64) as *mut c_void,
            (&mut p_b as *mut u64) as *mut c_void,
            (&mut p_c as *mut u64) as *mut c_void,
            (&mut p_out as *mut u64) as *mut c_void,
            (&mut op as *mut u32) as *mut c_void,
            (&mut cnt as *mut u32) as *mut c_void,
            (&mut d0 as *mut u32) as *mut c_void,
            (&mut d1 as *mut u32) as *mut c_void,
            (&mut d2 as *mut u32) as *mut c_void,
            (&mut dt_pk as *mut u32) as *mut c_void,
            (&mut fl as *mut u32) as *mut c_void,
            (&mut p0 as *mut u32) as *mut c_void,
            (&mut p1 as *mut u32) as *mut c_void,
            (&mut al as *mut f32) as *mut c_void,
            (&mut be as *mut f32) as *mut c_void,
        ];
        self.launch_backbone_wg256(
            self.fn_rdna4_backbone_elem_residual_and_fusion,
            "lsi4_rdna4_backbone_elem_residual_and_fusion",
            count.div_ceil(256),
            1,
            1,
            rec.stream,
            &mut args,
        )
    }

    fn record_moe_router_or_argmax(
        &self,
        rec: &mut Self::Recorder,
        logits: BackboneBufSlice,
        out_ids: BackboneBufSlice,
        out_vals_or_gen: BackboneBufSlice,
        state: BackboneBufSlice,
        op_kind: u32,
        n_or_pos_inc: u32,
        dim: u32,
        top_k: u32,
        logits_dtype: u8,
        flags: u32,
        logits_offset_elems: u32,
        max_gen_tokens: u32,
    ) -> Result<(), String> {
        let mut p_l = logits.device_ptr_u64();
        let mut p_ids = out_ids.device_ptr_u64();
        let mut p_vg = out_vals_or_gen.device_ptr_u64();
        let mut p_st = state.device_ptr_u64();
        let mut op = op_kind;
        let mut n = n_or_pos_inc;
        let mut d = dim;
        let mut tk = top_k;
        let mut dt_pk = logits_dtype as u32;
        let mut fl = flags;
        let mut loff = logits_offset_elems;
        let mut mgt = max_gen_tokens;
        let mut args: [*mut c_void; 12] = [
            (&mut p_l as *mut u64) as *mut c_void,
            (&mut p_ids as *mut u64) as *mut c_void,
            (&mut p_vg as *mut u64) as *mut c_void,
            (&mut p_st as *mut u64) as *mut c_void,
            (&mut op as *mut u32) as *mut c_void,
            (&mut n as *mut u32) as *mut c_void,
            (&mut d as *mut u32) as *mut c_void,
            (&mut tk as *mut u32) as *mut c_void,
            (&mut dt_pk as *mut u32) as *mut c_void,
            (&mut fl as *mut u32) as *mut c_void,
            (&mut loff as *mut u32) as *mut c_void,
            (&mut mgt as *mut u32) as *mut c_void,
        ];
        let gx = if op_kind == 0 { n_or_pos_inc } else { 1 };
        self.launch_backbone_wg256(
            self.fn_rdna4_backbone_moe_router_or_argmax,
            "lsi4_rdna4_backbone_moe_router_or_argmax",
            gx,
            1,
            1,
            rec.stream,
            &mut args,
        )
    }
}

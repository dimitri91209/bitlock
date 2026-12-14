// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Pointer residency classification, bounded host/device memory transfers, runtime data-type
//! disable predicates, and companion scale, zero-point, group-index, and bias resolution.
//!
//! Executes first in the post-quantization runtime pipeline: determines device Video Random-Access
//! Memory (`VRAM`) budgets, filters encoded planes against `DisabledDtypesMask`, classifies raw C
//! pointers between host memory and AMD Heterogeneous-Compute Interface for Portability (`HIP`)
//! device memory, transfers scalar or buffer slices safely across streams, and resolves optional
//! `Lsi4AuxTensors` companion metadata into typed, bounds-checked runtime descriptors.
//!
//! Used by: `crate::runtime::plan_binder`, `crate::runtime::linear_executor`,
//! `crate::runtime::embedding_executor`, `crate::runtime::funnel_executor`,
//! `crate::runtime::moe_executor`, `crate::runtime::conv_executor`, `crate::runtime::model_handle`,
//! `crate::runtime::c_abi_exports`, `crate::cli`, and re-exported by `crate::runtime`.
//! Calls: `crate::common::{binary_io, disable_flags, dtypes, float_formats, gpu_abi_layout}`,
//! `crate::backends::cpu`, `crate::backends::hip`, and `crate::backends::vulkan`.

use crate::backends::cpu::{decode_int_fp4_elem_f32, decode_scale_f64};
use crate::backends::hip::{HipBackend, HipPtrKind};
use crate::backends::vulkan::VulkanBackend;
use crate::common::binary_io::{ensure_rlimit_nofile_4096, madvise_cold_slice, read_u32_le};
use crate::common::disable_flags::DisabledDtypesMask;
use crate::common::dtypes::{
    dtype_byte_len, LSI4_DTYPE_I4_PACKED, LSI4_DTYPE_NF4, LSI4_DTYPE_NVFP4, LSI4_DTYPE_U4_PACKED,
};
pub(super) use crate::common::float_formats::write_elem_from_f64;
pub(super) use crate::common::gpu_abi_layout::{
    parse_multi_chunk_dir, unpack_indexed_tier_plane as unpack_indexed_plane_local,
    COMP_SCALE_BLOCK2D_INV, COMP_SCALE_GROUP_KMAJ, COMP_SCALE_GROUP_ROWMAJ, COMP_SCALE_NONE,
    COMP_SCALE_PER_BLK16, COMP_SCALE_PER_BLK16_ALT4, COMP_SCALE_PER_BLK16_ALT5, COMP_SCALE_PER_ROW,
};
use crate::common::gpu_abi_layout::{
    parse_v3_payload_directory_slice, v3_plane_slice, TensorRuntimeDesc, V3PlaneEntry,
    ENC_SIGN_MASK, LSI4_AUX_MEM_HIP_DEVICE, LSI4_AUX_MEM_HOST, LSI4_MEM_ALL_HIP_DEVICE,
    LSI4_MEM_ALL_HOST, LSI4_MEM_AUTO, LSI4_MEM_HIP_DATA_HOST_DESC, PLANE_TIER_SIGN_MASK,
};
use std::borrow::Cow;
use std::ffi::c_void;
use std::sync::{Arc, Once};

/// Process-wide idempotent guard raising the open file-descriptor soft limit (`RLIMIT_NOFILE`) to at
/// least `4096` (clamped to `rlim_max`) exactly once across library (`liblsi4.so`) and CLI entrypoints.
///
/// Exactness: Executes `ensure_rlimit_nofile_4096()` via `std::sync::Once` with zero logging or side
/// effects beyond raising undersized soft limits, preventing `EMFILE` (`Too many open files`) failures
/// when opening multi-shard `.safetensors` checkpoints in Python, C-ABI, or CLI processes.
///
/// Used by: `Lsi4Runtime::new`, `Lsi4ModelHandle::open`, and `crate::cli::run_cli`.
/// Calls: `Once::call_once` and `crate::common::binary_io::ensure_rlimit_nofile_4096`.
pub(crate) fn ensure_process_rlimit_nofile_once() {
    static RLIMIT_NOFILE_ONCE: Once = Once::new();
    RLIMIT_NOFILE_ONCE.call_once(|| {
        ensure_rlimit_nofile_4096();
    });
}

/// Resolve the effective GPU Video Random-Access Memory (`VRAM`) residency ceiling in bytes.
///
/// Returns `user_vram` directly when nonzero; otherwise queries live free GPU memory via
/// `hip.mem_info()` or `vulkan.mem_info()` and budgets `85%` of free device memory (at least
/// `32 MiB`), falling back to `256 MiB` when no GPU backend is active.
///
/// Mathematical exactness: Integer division `(free / 100) * 85` avoids 64-bit `free * 85` overflow
/// on multi-hundred-gigabyte accelerators while leaving a `15%` headroom margin for driver/stream scratch.
///
/// Used by: `Lsi4Runtime::new` and external benchmark/diagnostic callers.
/// Calls: `HipBackend::mem_info` and `VulkanBackend::mem_info`.
pub fn detect_vram_max_bytes(
    user_vram: u64,
    hip: Option<&HipBackend>,
    vulkan: Option<&VulkanBackend>,
) -> u64 {
    if user_vram > 0 {
        return user_vram;
    }
    if let Some(h) = hip {
        if let Ok((free, _total)) = h.mem_info() {
            return (((free / 100) * 85) as u64).max(32 * 1024 * 1024);
        }
    }
    if let Some(vk) = vulkan {
        if let Ok((free, _total)) = vk.mem_info() {
            return (((free / 100) * 85) as u64).max(32 * 1024 * 1024);
        }
    }
    256 * 1024 * 1024
}

/// Issue a non-destructive Linux `MADV_COLD` page-reclaim hint over interior 4096-byte pages of `buf`.
///
/// Safety and exactness: Delegates to `crate::common::binary_io::madvise_cold_slice`, which uses
/// `MADV_COLD` rather than destructive `MADV_DONTNEED` so caller-owned or cached anonymous heap
/// pages are never zeroed by the kernel.
///
/// Used by: `Lsi4Runtime::exec_linear_general_bytes` and external streaming callers.
/// Calls: `crate::common::binary_io::madvise_cold_slice`.
#[inline]
pub fn madvise_dontneed_slice(buf: &[u8]) {
    madvise_cold_slice(buf);
}

/// Check whether a pre-swizzled `[16 x 64]` Matrix-Core tile `subfmt` (`1..=25`) is permitted under `mask`.
#[inline]
pub(crate) fn swizzled_subfmt_allowed_under_mask(
    subfmt: u8,
    elem_dtype: u8,
    mask: DisabledDtypesMask,
) -> bool {
    mask.allows_swizzled_subfmt(subfmt, elem_dtype)
}

/// Check whether a `V3PlaneEntry` tier encoding is permitted under `mask` for a tensor of `native_dtype`.
#[inline]
pub(super) fn tier_entry_allowed_under_mask(
    entry: &V3PlaneEntry,
    native_dtype: u8,
    mask: DisabledDtypesMask,
) -> bool {
    mask.allows_v3_plane_entry(entry, native_dtype)
}

/// Physical address-space classification of a raw C pointer passed across the runtime boundary.
///
/// Distinguishes null pointers, CPU host pointers, and AMD HIP device/managed memory pointers so
/// host code never dereferences a GPU device virtual address.
///
/// Used by: All pointer-transfer, plan-binding, and executor modules in `crate::runtime`.
/// Calls: None (plain enum).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PtrLocation {
    /// Null pointer (`0x0`).
    Null,
    /// CPU-accessible host virtual address.
    Host,
    /// AMD HIP device or managed virtual address.
    HipDevice(*mut c_void),
}

/// Classify a data/activation/output pointer `ptr` into `PtrLocation` using `mem_hint` or
/// HIP/Vulkan foreign-pointer attributes.
///
/// Honors explicit `LSI4_MEM_ALL_HOST`, `LSI4_MEM_HIP_DATA_HOST_DESC`, and `LSI4_MEM_ALL_HIP_DEVICE`
/// hints in `O(1)` without driver calls. Under `LSI4_MEM_AUTO`, probes `hip.classify_pointer(ptr)`
/// when `hip` is present, or `vk.is_foreign_hip_device_ptr(ptr)` when running `LSI4_BACKEND_VULKAN`
/// with `hip == None`, before defaulting to `PtrLocation::Host`.
///
/// Used by: `classify_ptr_safe`, `classify_aux_ptr_safe_with_vk`, `read_desc_safe_with_vk`, and
/// all `Lsi4Runtime::exec_*` / plan-binder entrypoints.
/// Calls: `HipBackend::classify_pointer`, `VulkanBackend::is_foreign_hip_device_ptr`.
pub(super) fn classify_ptr_safe_with_vk(
    ptr: *const c_void,
    mem_hint: u32,
    hip: Option<&HipBackend>,
    vk: Option<&VulkanBackend>,
) -> PtrLocation {
    if ptr.is_null() {
        return PtrLocation::Null;
    }
    let loc_hint = mem_hint & 0xFF;
    if loc_hint == LSI4_MEM_ALL_HOST {
        return PtrLocation::Host;
    }
    if loc_hint == LSI4_MEM_HIP_DATA_HOST_DESC || loc_hint == LSI4_MEM_ALL_HIP_DEVICE {
        return PtrLocation::HipDevice(ptr as *mut c_void);
    }
    if let Some(h) = hip {
        if matches!(
            h.classify_pointer(ptr),
            HipPtrKind::Device | HipPtrKind::ManagedOrUnified
        ) {
            return PtrLocation::HipDevice(ptr as *mut c_void);
        }
    } else if vk.is_some_and(|v| v.is_foreign_hip_device_ptr(ptr)) {
        return PtrLocation::HipDevice(ptr as *mut c_void);
    }
    PtrLocation::Host
}

/// Classify a data/activation/output pointer `ptr` into `PtrLocation` using `mem_hint` or HIP driver attributes.
///
/// Used by: HIP-only code paths and `classify_aux_ptr_safe`.
/// Calls: `classify_ptr_safe_with_vk`.
#[inline]
pub(super) fn classify_ptr_safe(
    ptr: *const c_void,
    mem_hint: u32,
    hip: Option<&HipBackend>,
) -> PtrLocation {
    classify_ptr_safe_with_vk(ptr, mem_hint, hip, None)
}

/// Classify a companion pointer inside `Lsi4AuxTensors` using `aux_mem_flags`, fallback
/// `outer_mem_flags`, and optional `hip` / `vk` backends.
///
/// Exactness: Honors explicit `LSI4_AUX_MEM_HOST` (`PtrLocation::Host`) and `LSI4_AUX_MEM_HIP_DEVICE`
/// (`PtrLocation::HipDevice`) in `O(1)` without calling `hipPointerGetAttributes`, and under
/// `LSI4_AUX_MEM_INHERIT` inherits `outer_mem_flags` directly via `classify_ptr_safe_with_vk`.
///
/// Used by: `Lsi4Runtime::resolve_scalar_companion_f64` and `Lsi4Runtime::resolve_aux_bundle`.
/// Calls: `classify_ptr_safe_with_vk`.
pub(super) fn classify_aux_ptr_safe_with_vk(
    ptr: *const c_void,
    aux_mem_flags: u32,
    outer_mem_flags: u32,
    hip: Option<&HipBackend>,
    vk: Option<&VulkanBackend>,
) -> PtrLocation {
    if ptr.is_null() {
        return PtrLocation::Null;
    }
    match aux_mem_flags & 0xFF {
        LSI4_AUX_MEM_HOST => PtrLocation::Host,
        LSI4_AUX_MEM_HIP_DEVICE => PtrLocation::HipDevice(ptr as *mut c_void),
        _ => classify_ptr_safe_with_vk(ptr, outer_mem_flags & 0xFF, hip, vk),
    }
}

/// Classify a companion pointer inside `Lsi4AuxTensors` using `aux_mem_flags` and fallback `outer_mem_flags`.
///
/// Used by: HIP-only callers.
/// Calls: `classify_aux_ptr_safe_with_vk`.
#[inline]
#[allow(dead_code)]
pub(super) fn classify_aux_ptr_safe(
    ptr: *const c_void,
    aux_mem_flags: u32,
    outer_mem_flags: u32,
    hip: Option<&HipBackend>,
) -> PtrLocation {
    classify_aux_ptr_safe_with_vk(ptr, aux_mem_flags, outer_mem_flags, hip, None)
}

/// Advance both `ptr` and any inner `PtrLocation::HipDevice` address by `byte_off` bytes.
///
/// Mathematical exactness: Preserves exact byte-offset alignment across both CPU host slices and
/// sub-sliced GPU device buffers (for example, `L3MC` multi-chunk planes and row-chunked companions).
///
/// Used by: `slice_aux_for_row_chunk` and multi-chunk HIP plan/executor loops.
/// Calls: `*const c_void::byte_add`, `*mut c_void::byte_add`.
#[inline]
pub(super) fn offset_ptr_loc(
    ptr: *const c_void,
    loc: PtrLocation,
    byte_off: usize,
) -> (*const c_void, PtrLocation) {
    if ptr.is_null() {
        return (std::ptr::null(), PtrLocation::Null);
    }
    let next_ptr = unsafe { ptr.byte_add(byte_off) };
    let next_loc = match loc {
        PtrLocation::HipDevice(dp) => PtrLocation::HipDevice(unsafe { dp.byte_add(byte_off) }),
        other => other,
    };
    (next_ptr, next_loc)
}

/// Borrow a host byte slice directly or download `byte_len` bytes from a HIP device pointer on
/// `stream` using `hip` when initialized, or `vk.read_hip_device_bytes` under `LSI4_BACKEND_VULKAN`.
///
/// Synchronizes `stream` before returning an owned host buffer so subsequent CPU reads observe
/// completed Direct Memory Access (`DMA`) transfers.
///
/// Used by: `read_ptr_to_host`, `Lsi4Runtime::resolve_scalar_companion_f64`, `read_desc_safe_with_vk`,
/// `AuxCompanionHost::load_with_vk`, Vulkan plan builders, and host fallback paths.
/// Calls: `HipBackend::download_bytes_async`, `HipBackend::stream_synchronize`,
/// `HipBackend::device_synchronize`, `VulkanBackend::read_hip_device_bytes`.
pub(super) fn read_ptr_to_host_with_vk<'a>(
    ptr: *const c_void,
    byte_len: usize,
    loc: PtrLocation,
    hip: Option<&HipBackend>,
    vk: Option<&VulkanBackend>,
    stream: *mut c_void,
) -> Result<Cow<'a, [u8]>, String> {
    if byte_len == 0 {
        return Ok(Cow::Borrowed(&[]));
    }
    match loc {
        PtrLocation::Null => Err("null pointer supplied for non-empty buffer".to_string()),
        PtrLocation::Host => {
            let s = unsafe { std::slice::from_raw_parts(ptr as *const u8, byte_len) };
            Ok(Cow::Borrowed(s))
        }
        PtrLocation::HipDevice(dptr) => {
            if let Some(h) = hip {
                let mut host_buf = vec![0u8; byte_len];
                h.download_bytes_async(&mut host_buf, dptr as *const c_void, stream)?;
                if !stream.is_null() {
                    h.stream_synchronize(stream)?;
                } else {
                    h.device_synchronize()?;
                }
                Ok(Cow::Owned(host_buf))
            } else if let Some(v) = vk {
                Ok(Cow::Owned(v.read_hip_device_bytes(
                    dptr as *const c_void,
                    byte_len,
                    stream,
                )?))
            } else {
                Err("HIP device pointer passed without initialized HIP or Vulkan backend"
                    .to_string())
            }
        }
    }
}

/// Borrow a host byte slice directly or download `byte_len` bytes from a HIP device pointer on `stream`.
///
/// Used by: HIP-only code paths.
/// Calls: `read_ptr_to_host_with_vk`.
#[inline]
pub(super) fn read_ptr_to_host<'a>(
    ptr: *const c_void,
    byte_len: usize,
    loc: PtrLocation,
    hip: Option<&HipBackend>,
    stream: *mut c_void,
) -> Result<Cow<'a, [u8]>, String> {
    read_ptr_to_host_with_vk(ptr, byte_len, loc, hip, None, stream)
}

/// Copy `data` from CPU host memory into `ptr` via direct slice copy, HIP upload, or Vulkan DMA-BUF
/// staging upload (`vk.write_hip_device_bytes`) when `hip` is `None`.
///
/// Used by: `write_host_to_ptr` and Vulkan/mixed host-device staging paths.
/// Calls: `HipBackend::upload_bytes_async`, `HipBackend::stream_synchronize`,
/// `HipBackend::device_synchronize`, `VulkanBackend::write_hip_device_bytes`.
pub(super) fn write_host_to_ptr_with_vk(
    ptr: *mut c_void,
    data: &[u8],
    loc: PtrLocation,
    hip: Option<&HipBackend>,
    vk: Option<&VulkanBackend>,
    stream: *mut c_void,
) -> Result<(), String> {
    if data.is_empty() {
        return Ok(());
    }
    match loc {
        PtrLocation::Null => Err("null output pointer".to_string()),
        PtrLocation::Host => {
            let dst = unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, data.len()) };
            dst.copy_from_slice(data);
            Ok(())
        }
        PtrLocation::HipDevice(dptr) => {
            if let Some(h) = hip {
                h.upload_bytes_async(dptr, data, stream)?;
                if !stream.is_null() {
                    h.stream_synchronize(stream)?;
                } else {
                    h.device_synchronize()?;
                }
                Ok(())
            } else if let Some(v) = vk {
                v.write_hip_device_bytes(dptr, data, stream)
            } else {
                Err("HIP device output pointer passed without initialized HIP or Vulkan backend"
                    .to_string())
            }
        }
    }
}

/// Copy `data` from CPU host memory into `ptr` (either directly via `copy_from_slice` or via HIP upload on `stream`).
///
/// Used by: HIP-only callers.
/// Calls: `write_host_to_ptr_with_vk`.
#[inline]
#[allow(dead_code)]
pub(super) fn write_host_to_ptr(
    ptr: *mut c_void,
    data: &[u8],
    loc: PtrLocation,
    hip: Option<&HipBackend>,
    stream: *mut c_void,
) -> Result<(), String> {
    write_host_to_ptr_with_vk(ptr, data, loc, hip, None, stream)
}

/// Safely read a `64`-byte `TensorRuntimeDesc` from host memory or HIP device memory
/// (`LSI4_MEM_ALL_HIP_DEVICE` / `LSI4_MEM_AUTO`) via `hip` or `vk`.
///
/// Used by: C-ABI descriptor entrypoints in `crate::runtime::c_abi_exports` and `read_desc_safe`.
/// Calls: `classify_ptr_safe_with_vk`, `read_ptr_to_host_with_vk`, `bytemuck::from_bytes`.
pub(super) unsafe fn read_desc_safe_with_vk(
    desc: *const TensorRuntimeDesc,
    mem_flags: u32,
    hip: Option<&HipBackend>,
    vk: Option<&VulkanBackend>,
    hip_stream: *mut c_void,
) -> Result<TensorRuntimeDesc, String> {
    if desc.is_null() {
        return Err("null desc pointer".to_string());
    }
    let loc_flags = mem_flags & 0xFF;
    let loc = if loc_flags == LSI4_MEM_ALL_HIP_DEVICE {
        PtrLocation::HipDevice(desc as *mut c_void)
    } else if loc_flags == LSI4_MEM_AUTO {
        classify_ptr_safe_with_vk(desc as *const c_void, LSI4_MEM_AUTO, hip, vk)
    } else {
        PtrLocation::Host
    };
    let bytes = read_ptr_to_host_with_vk(desc as *const c_void, 64, loc, hip, vk, hip_stream)?;
    Ok(*bytemuck::from_bytes::<TensorRuntimeDesc>(&bytes))
}

/// Safely read a `64`-byte `TensorRuntimeDesc` from either host memory or HIP device memory (`LSI4_MEM_ALL_HIP_DEVICE`).
///
/// Used by: HIP-only callers.
/// Calls: `read_desc_safe_with_vk`.
#[inline]
#[allow(dead_code)]
pub(super) unsafe fn read_desc_safe(
    desc: *const TensorRuntimeDesc,
    mem_flags: u32,
    hip: Option<&HipBackend>,
    hip_stream: *mut c_void,
) -> Result<TensorRuntimeDesc, String> {
    read_desc_safe_with_vk(desc, mem_flags, hip, None, hip_stream)
}

/// Zero-copy or reference-counted host byte view returned by `Lsi4Runtime::read_planes_cached`.
///
/// Avoids copying host-resident planes (`Borrowed`) while sharing downloaded device planes (`Shared`)
/// across calls within the bounded host-memory cache budget.
///
/// Used by: `Lsi4Runtime::read_planes_cached` and host/GPU plan builders and executors.
/// Calls: `std::ops::Deref`.
pub(super) enum CachedBytes<'a> {
    /// Zero-copy borrow of caller-supplied host memory.
    Borrowed(&'a [u8]),
    /// Reference-counted cached host copy of device-resident planes.
    Shared(Arc<Vec<u8>>),
    /// Uncached one-shot owned host buffer when exceeding cache thresholds.
    Owned(Vec<u8>),
}

impl std::ops::Deref for CachedBytes<'_> {
    type Target = [u8];

    /// Borrow the underlying host byte slice uniformly across `Borrowed`, `Shared`, and `Owned` variants.
    ///
    /// Used by: Implicit slice coercions on `read_ptr_to_host` results across `crate::runtime`.
    /// Calls: `Arc::as_slice` and `Vec::as_slice`.
    #[inline]
    fn deref(&self) -> &[u8] {
        match self {
            CachedBytes::Borrowed(s) => s,
            CachedBytes::Shared(a) => a.as_slice(),
            CachedBytes::Owned(v) => v.as_slice(),
        }
    }
}

/// Validated, byte-sized, residency-classified companion tensor bundle derived from `TensorRuntimeDesc`
/// and optional `Lsi4AuxTensors`.
///
/// Folds scalar `.weight_scale` and `.weight_scale_2` multipliers directly into `tensor_scale_secondary` while
/// recording exact byte lengths, `COMP_SCALE_*` layout modes, and `AutoGPTQ` v1 (`qzeros + 1`, `k_major`)
/// flags for non-scalar companions.
///
/// Used by: `Lsi4Runtime::resolve_aux_bundle`, `slice_aux_for_row_chunk`, `AuxCompanionHost`, and all
/// plan builders and executors in `crate::runtime`.
/// Calls: `ResolvedAux::default`.
#[derive(Clone, Debug)]
pub(super) struct ResolvedAux {
    pub(super) tensor_scale_secondary: f32,
    pub(super) tensor_scale_secondary_f64: f64,
    pub(super) post_scale_f32: f32,
    pub(super) post_scale_f64: f64,
    pub(super) scale_dtype: u8,
    pub(super) zero_dtype: u8,
    pub(super) bias_dtype: u8,
    pub(super) scale_mode: u32,
    pub(super) group_size: usize,
    pub(super) scale_rows: usize,
    pub(super) scale_cols: usize,
    pub(super) block_n: usize,
    pub(super) block_k: usize,
    pub(super) gptq_k_major: bool,
    pub(super) gptq_v1_plus_one: bool,
    pub(super) scale_ptr: *const c_void,
    pub(super) scale_len_bytes: usize,
    pub(super) scale_loc: PtrLocation,
    pub(super) qzeros_ptr: *const c_void,
    pub(super) qzeros_len_bytes: usize,
    pub(super) qzeros_loc: PtrLocation,
    pub(super) g_idx_ptr: *const c_void,
    pub(super) g_idx_len_bytes: usize,
    pub(super) g_idx_loc: PtrLocation,
    pub(super) bias_ptr: *const c_void,
    pub(super) bias_len_bytes: usize,
    pub(super) bias_loc: PtrLocation,
}

impl Default for ResolvedAux {
    /// Construct unit-scaled (`1.0`) null-pointer companion defaults (`group_size = 16`, `block_n = block_k = 128`).
    ///
    /// Used by: `Lsi4Runtime::resolve_aux_bundle`.
    /// Calls: `std::ptr::null`.
    fn default() -> Self {
        Self {
            tensor_scale_secondary: 1.0,
            tensor_scale_secondary_f64: 1.0,
            post_scale_f32: 1.0,
            post_scale_f64: 1.0,
            scale_dtype: 0,
            zero_dtype: 0,
            bias_dtype: 0,
            scale_mode: COMP_SCALE_NONE,
            group_size: 16,
            scale_rows: 1,
            scale_cols: 1,
            block_n: 128,
            block_k: 128,
            gptq_k_major: false,
            gptq_v1_plus_one: false,
            scale_ptr: std::ptr::null(),
            scale_len_bytes: 0,
            scale_loc: PtrLocation::Null,
            qzeros_ptr: std::ptr::null(),
            qzeros_len_bytes: 0,
            qzeros_loc: PtrLocation::Null,
            g_idx_ptr: std::ptr::null(),
            g_idx_len_bytes: 0,
            g_idx_loc: PtrLocation::Null,
            bias_ptr: std::ptr::null(),
            bias_len_bytes: 0,
            bias_loc: PtrLocation::Null,
        }
    }
}

/// Sub-slice row-oriented companion pointers (`bias`, `weight_scale`, `qzeros`) for row range
/// `[row_offset .. row_offset + chunk_rows)` of an `L3MC` multi-chunk tensor.
///
/// Returns `None` when a companion layout cannot be cleanly partitioned along output rows (for example,
/// column-major `GPTQ` `qzeros`, unaligned `block_n` boundaries, or odd nibble offsets).
///
/// Used by: Multi-chunk HIP plan/execution loops in `plan_binder`, `linear_executor`, `embedding_executor`,
/// and `funnel_executor`.
/// Calls: `dtype_byte_len`, `offset_ptr_loc`.
pub(super) fn slice_aux_for_row_chunk(
    aux: &ResolvedAux,
    row_offset: usize,
    chunk_rows: usize,
    k: usize,
) -> Option<ResolvedAux> {
    let mut sub = aux.clone();
    if !aux.bias_ptr.is_null() && aux.bias_dtype != 0 {
        let b_elem = dtype_byte_len(aux.bias_dtype, 1);
        let off = row_offset * b_elem;
        let len = chunk_rows * b_elem;
        if off + len > aux.bias_len_bytes {
            return None;
        }
        let (p, loc) = offset_ptr_loc(aux.bias_ptr, aux.bias_loc, off);
        sub.bias_ptr = p;
        sub.bias_loc = loc;
        sub.bias_len_bytes = len;
    }
    if !aux.scale_ptr.is_null() && aux.scale_mode != COMP_SCALE_NONE {
        let s_elem = dtype_byte_len(aux.scale_dtype, 1);
        let (off, len) = match aux.scale_mode {
            COMP_SCALE_PER_ROW => (row_offset * s_elem, chunk_rows * s_elem),
            COMP_SCALE_PER_BLK16 | COMP_SCALE_PER_BLK16_ALT4 | COMP_SCALE_PER_BLK16_ALT5 => {
                let row_b = k.div_ceil(16) * s_elem;
                (row_offset * row_b, chunk_rows * row_b)
            }
            COMP_SCALE_BLOCK2D_INV => {
                let bn = aux.block_n.max(1);
                if row_offset % bn != 0 {
                    return None;
                }
                let row_b = aux.scale_cols * s_elem;
                ((row_offset / bn) * row_b, chunk_rows.div_ceil(bn) * row_b)
            }
            COMP_SCALE_GROUP_ROWMAJ => {
                let row_b = aux.scale_cols * s_elem;
                (row_offset * row_b, chunk_rows * row_b)
            }
            _ => return None,
        };
        if off + len > aux.scale_len_bytes {
            return None;
        }
        let (p, loc) = offset_ptr_loc(aux.scale_ptr, aux.scale_loc, off);
        sub.scale_ptr = p;
        sub.scale_loc = loc;
        sub.scale_len_bytes = len;
    }
    if !aux.qzeros_ptr.is_null() && aux.zero_dtype != 0 {
        if aux.scale_mode == COMP_SCALE_GROUP_KMAJ || aux.gptq_v1_plus_one {
            return None;
        }
        let cols = if aux.scale_mode == COMP_SCALE_PER_ROW
            || (aux.scale_mode == COMP_SCALE_NONE && aux.scale_cols <= 1)
        {
            1usize
        } else {
            aux.scale_cols
        };
        let start_elems = row_offset * cols;
        let chunk_elems = chunk_rows * cols;
        let is_4b = matches!(
            aux.zero_dtype,
            LSI4_DTYPE_I4_PACKED | LSI4_DTYPE_NVFP4 | LSI4_DTYPE_U4_PACKED | LSI4_DTYPE_NF4
        );
        if is_4b && (start_elems & 1) != 0 {
            return None;
        }
        let off = if is_4b {
            start_elems / 2
        } else {
            dtype_byte_len(aux.zero_dtype, start_elems)
        };
        let len = dtype_byte_len(aux.zero_dtype, chunk_elems);
        if off + len > aux.qzeros_len_bytes {
            return None;
        }
        let (p, loc) = offset_ptr_loc(aux.qzeros_ptr, aux.qzeros_loc, off);
        sub.qzeros_ptr = p;
        sub.qzeros_loc = loc;
        sub.qzeros_len_bytes = len;
    }
    Some(sub)
}

/// Host-accessible view of companion `scale`, `qzeros`, and `g_idx` buffers for CPU reference and
/// multi-tier plane evaluation.
///
/// Safety: `Sync` is implemented because `ResolvedAux` raw pointers inside `self.aux` are never
/// dereferenced concurrently during parallel `rayon` loops; all element reads index exclusively into
/// the immutable host slices `self.scale`, `self.qzeros`, and `self.g_idx`.
///
/// Used by: `plan_binder`, `linear_executor`, `embedding_executor`, `funnel_executor`, and `moe_executor`.
/// Calls: `read_ptr_to_host`, `read_u32_le`, `decode_scale_f64`, `decode_int_fp4_elem_f32`.
pub(super) struct AuxCompanionHost<'a> {
    pub(super) aux: &'a ResolvedAux,
    pub(super) scale: Option<Cow<'a, [u8]>>,
    pub(super) qzeros: Option<Cow<'a, [u8]>>,
    pub(super) g_idx: Option<Cow<'a, [u32]>>,
}

unsafe impl Sync for AuxCompanionHost<'_> {}

impl<'a> AuxCompanionHost<'a> {
    /// Materialize host slices for any non-null `scale`, `qzeros`, and `g_idx` companions in `aux`,
    /// using `hip` when initialized or `vk` (`VulkanBackend::read_hip_device_bytes`) under
    /// `LSI4_BACKEND_VULKAN`.
    ///
    /// Used by: `AuxCompanionHost::load`, Vulkan plan builders, and CPU/fallback executors.
    /// Calls: `read_ptr_to_host_with_vk`, `read_u32_le`.
    pub(super) fn load_with_vk(
        aux: &'a ResolvedAux,
        k: usize,
        hip: Option<&HipBackend>,
        vk: Option<&VulkanBackend>,
        hip_stream: *mut c_void,
    ) -> Result<Self, String> {
        let scale = if !aux.scale_ptr.is_null() {
            Some(read_ptr_to_host_with_vk(
                aux.scale_ptr,
                aux.scale_len_bytes,
                aux.scale_loc,
                hip,
                vk,
                hip_stream,
            )?)
        } else {
            None
        };
        let qzeros = if !aux.qzeros_ptr.is_null() {
            Some(read_ptr_to_host_with_vk(
                aux.qzeros_ptr,
                aux.qzeros_len_bytes,
                aux.qzeros_loc,
                hip,
                vk,
                hip_stream,
            )?)
        } else {
            None
        };
        let g_idx = if !aux.g_idx_ptr.is_null() {
            let gb = read_ptr_to_host_with_vk(
                aux.g_idx_ptr,
                aux.g_idx_len_bytes,
                aux.g_idx_loc,
                hip,
                vk,
                hip_stream,
            )?;
            Some(Cow::Owned((0..k).map(|i| read_u32_le(&gb, i)).collect()))
        } else {
            None
        };
        Ok(Self {
            aux,
            scale,
            qzeros,
            g_idx,
        })
    }

    /// Materialize host slices for any non-null `scale`, `qzeros`, and `g_idx` companions in `aux`.
    ///
    /// Used by: HIP-only plan builders.
    /// Calls: `Self::load_with_vk`.
    #[inline]
    pub(super) fn load(
        aux: &'a ResolvedAux,
        k: usize,
        hip: Option<&HipBackend>,
        hip_stream: *mut c_void,
    ) -> Result<Self, String> {
        Self::load_with_vk(aux, k, hip, None, hip_stream)
    }

    /// Return `true` when at least one non-scalar companion (`scale`, `qzeros`, or `g_idx`) is present.
    ///
    /// Used by: `Lsi4Runtime::exec_v3_single_payload_f32` and `Lsi4Runtime::dequant_desc`.
    /// Calls: None.
    #[inline]
    pub(super) fn has_companions(&self) -> bool {
        self.scale.is_some() || self.qzeros.is_some() || self.g_idx.is_some()
    }

    /// Evaluate the exact 64-bit float (`f64`) companion-tensor scale (excluding `tensor_scale_secondary`)
    /// at global coordinate `(rg, kg)`.
    ///
    /// Used by: `Self::scale_at` and `plan_binder` `NAT_CSR` companion scaling.
    /// Calls: `dtype_byte_len`, `decode_scale_f64`.
    #[inline]
    pub(super) fn comp_elem_scale_at(
        &self,
        rg: usize,
        kg: usize,
        m_total: usize,
        k_cols: usize,
    ) -> f64 {
        if let Some(sb) = self.scale.as_deref() {
            if self.aux.scale_mode != COMP_SCALE_NONE {
                let g_col = match self.g_idx.as_deref() {
                    Some(g) if kg < g.len() => g[kg] as usize,
                    _ => kg / self.aux.group_size.max(1),
                };
                let num_blks16 = k_cols.div_ceil(16);
                let s_idx = match self.aux.scale_mode {
                    COMP_SCALE_PER_ROW => rg,
                    COMP_SCALE_PER_BLK16
                    | COMP_SCALE_PER_BLK16_ALT4
                    | COMP_SCALE_PER_BLK16_ALT5 => rg * num_blks16 + (kg >> 4),
                    COMP_SCALE_BLOCK2D_INV => {
                        (rg / self.aux.block_n.max(1)) * self.aux.scale_cols.max(1)
                            + (kg / self.aux.block_k.max(1))
                    }
                    COMP_SCALE_GROUP_ROWMAJ => rg * self.aux.scale_cols.max(1) + g_col,
                    COMP_SCALE_GROUP_KMAJ => g_col * m_total + rg,
                    _ => 0,
                };
                let s_elem_bytes = dtype_byte_len(self.aux.scale_dtype, 1).max(1);
                let byte_off = s_idx.saturating_mul(s_elem_bytes);
                if byte_off.saturating_add(s_elem_bytes) <= sb.len() {
                    return decode_scale_f64(sb, s_idx, self.aux.scale_dtype);
                }
            }
        }
        1.0
    }

    /// Evaluate the exact 64-bit float (`f64`) multiplicative weight scale at global coordinate `(rg, kg)`.
    ///
    /// Mathematical exactness: Multiplies `tensor_scale_secondary` by the companion element at `s_idx`
    /// without intermediate `f32` truncation when `scale_dtype == LSI4_DTYPE_F64`.
    ///
    /// Used by: `apply_v3_qzeros_bilinear_f64`, `apply_v3_qzeros_bilinear_f32`, row-envelope bounds,
    /// and CPU linear/embedding/dequantization evaluators.
    /// Calls: `Self::comp_elem_scale_at`.
    #[inline]
    pub(super) fn scale_at(&self, rg: usize, kg: usize, m_total: usize, k_cols: usize) -> f64 {
        self.aux.tensor_scale_secondary_f64 * self.comp_elem_scale_at(rg, kg, m_total, k_cols)
    }

    /// Evaluate the exact 64-bit float (`f64`) additive zero-point at global coordinate `(rg, kg)`.
    ///
    /// Mathematical exactness: Unpacks 4-bit `AutoGPTQ` packed `[K/group_size, M/8]` `i32` words and
    /// adds `+1.0` when `gptq_v1_plus_one` is active (`AutoGPTQ` v1 stores `zero_point - 1`).
    ///
    /// Used by: `apply_v3_qzeros_bilinear_f64`, `apply_v3_qzeros_bilinear_f32`, and CPU evaluators.
    /// Calls: `read_u32_le`, `dtype_byte_len`, `decode_int_fp4_elem_f32`.
    #[inline]
    pub(super) fn zp_at(&self, rg: usize, kg: usize, m_total: usize) -> f64 {
        let Some(zb) = self.qzeros.as_deref() else {
            return 0.0;
        };
        if self.aux.zero_dtype == 0 {
            return 0.0;
        }
        let g_col = match self.g_idx.as_deref() {
            Some(g) if kg < g.len() => g[kg] as usize,
            _ => kg / self.aux.group_size.max(1),
        };
        let mut zp = if self.aux.scale_mode == COMP_SCALE_GROUP_KMAJ || self.aux.gptq_v1_plus_one {
            let m8 = m_total.div_ceil(8);
            let w_idx = g_col.saturating_mul(m8).saturating_add(rg >> 3);
            if w_idx.saturating_mul(4).saturating_add(4) > zb.len() {
                return 0.0;
            }
            let word = read_u32_le(zb, w_idx);
            ((word >> ((rg & 7) * 4)) & 0xF) as f64
        } else {
            let z_idx = if self.aux.scale_mode == COMP_SCALE_PER_ROW
                || (self.aux.scale_mode == COMP_SCALE_NONE && self.aux.scale_cols <= 1)
            {
                rg
            } else {
                rg.saturating_mul(self.aux.scale_cols.max(1))
                    .saturating_add(g_col)
            };
            let need_bytes = match self.aux.zero_dtype {
                LSI4_DTYPE_I4_PACKED
                | LSI4_DTYPE_NVFP4
                | LSI4_DTYPE_U4_PACKED
                | LSI4_DTYPE_NF4 => (z_idx >> 1) + 1,
                _ => z_idx.saturating_add(dtype_byte_len(self.aux.zero_dtype, 1).max(1)),
            };
            if need_bytes > zb.len() {
                return 0.0;
            }
            decode_int_fp4_elem_f32(zb, z_idx, self.aux.zero_dtype) as f64
        };
        if self.aux.gptq_v1_plus_one {
            zp += 1.0;
        }
        zp
    }

    /// Subtract the bilinear zero-point dot-product term `sum_{k} zp(r, k) * scale(r, k) * x(n, k)`
    /// in `f64` across rows `[row_start .. row_end)`.
    ///
    /// Mathematical exactness: Because `(w - zp) * scale * x = w * scale * x - zp * scale * x`,
    /// evaluating the `-zp * scale * x` sum across all `k in 0..k` ensures skipped `T0` all-zero blocks
    /// and pruned 2-of-4 zero lanes still contribute their exact non-zero `-zp * scale * x` bias once.
    ///
    /// Used by: `Lsi4Runtime::exec_linear_f64_host` and `Lsi4Runtime::exec_moe_grouped_desc`.
    /// Calls: `zp_at`, `scale_at`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_v3_qzeros_bilinear_f64(
        &self,
        c_acc: &mut [f64],
        m_total: usize,
        row_start: usize,
        row_end: usize,
        n: usize,
        k: usize,
        x_nat: &[f64],
        row_filter: Option<&[bool]>,
    ) {
        if self.qzeros.is_none() || self.aux.zero_dtype == 0 {
            return;
        }
        for rg in row_start..row_end.min(m_total) {
            if row_filter.map(|f| !f[rg]).unwrap_or(false) {
                continue;
            }
            for col_n in 0..n {
                let mut z_acc = 0.0f64;
                let xr = &x_nat[col_n * k..(col_n + 1) * k];
                for (kg, &xv) in xr.iter().enumerate() {
                    let zp = self.zp_at(rg, kg, m_total);
                    if zp != 0.0 {
                        z_acc += zp * self.scale_at(rg, kg, m_total, k) * xv;
                    }
                }
                c_acc[col_n * m_total + rg] -= z_acc;
            }
        }
    }

    /// Subtract the bilinear zero-point dot-product term `sum_{k} zp(r, k) * scale(r, k) * x(n, k)`
    /// (accumulated in `f64`, subtracted from `f32` `c_acc`) across all `m_total` rows.
    ///
    /// Used by: `Lsi4Runtime::exec_linear_general_bytes` and `Lsi4Runtime::exec_lm_head_funnel_desc`.
    /// Calls: `zp_at`, `scale_at`.
    pub(super) fn apply_v3_qzeros_bilinear_f32(
        &self,
        c_acc: &mut [f32],
        m_total: usize,
        n: usize,
        k: usize,
        x_nat: &[f32],
    ) {
        if self.qzeros.is_none() || self.aux.zero_dtype == 0 {
            return;
        }
        for rg in 0..m_total {
            for col_n in 0..n {
                let mut z_acc = 0.0f64;
                let xr = &x_nat[col_n * k..(col_n + 1) * k];
                for (kg, &xv) in xr.iter().enumerate() {
                    let zp = self.zp_at(rg, kg, m_total);
                    if zp != 0.0 {
                        z_acc += zp * self.scale_at(rg, kg, m_total, k) * (xv as f64);
                    }
                }
                c_acc[col_n * m_total + rg] -= z_acc as f32;
            }
        }
    }
}

/// Resolve the effective 64-bit `H_64` Rademacher sign seed from `desc_seed` or an embedded 8-byte
/// `PLANE_TIER_SIGN_MASK` (`ENC_SIGN_MASK`) sideband inside `planes`.
///
/// Used by: `Lsi4Runtime::try_get_or_build_v3_hip_plan` and `decode_row_from_v3_payload`.
/// Calls: `parse_v3_payload_directory`, `v3_plane_slice`.
pub(super) fn effective_v3_sign_seed(desc_seed: u64, planes: &[u8]) -> u64 {
    if desc_seed != 0 {
        return desc_seed;
    }
    if let Ok((_, entries)) = parse_v3_payload_directory_slice(planes) {
        for e in entries {
            if e.tier_id == PLANE_TIER_SIGN_MASK
                && e.encoding == ENC_SIGN_MASK
                && e.byte_len_u32 == 8
            {
                if let Ok(s) = v3_plane_slice(planes, e) {
                    if s.len() == 8 {
                        return u64::from_le_bytes(s[0..8].try_into().unwrap());
                    }
                }
            }
        }
    }
    0
}

/// Resolve the effective 64-bit `H_64` Rademacher sign seed from pre-sliced `entries` and `plane_slices`.
///
/// Used by: `eval_v3_payload_cpu_parallel_f64`.
/// Calls: `u64::from_le_bytes`.
pub(super) fn effective_v3_sign_seed_entries(
    desc_seed: u64,
    entries: &[V3PlaneEntry],
    plane_slices: &[&[u8]],
) -> u64 {
    if desc_seed != 0 {
        return desc_seed;
    }
    for (ei, e) in entries.iter().enumerate() {
        if e.tier_id == PLANE_TIER_SIGN_MASK
            && e.encoding == ENC_SIGN_MASK
            && e.byte_len_u32 == 8
            && plane_slices[ei].len() == 8
        {
            return u64::from_le_bytes(plane_slices[ei][0..8].try_into().unwrap());
        }
    }
    0
}

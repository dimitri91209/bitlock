// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Dynamic `libamdhip64.so` Foreign Function Interface (`FFI`), embedded AMD GPU code objects
//! (`.hsaco`), Kernel Fusion Driver (`KFD`) architecture discovery, and hardware `HipEvent` timers
//! (`engine/src/backends/hip/driver_ffi.rs`).
//!
//! Stage 1 of the AMD ROCm Heterogeneous-Compute Interface for Portability (`HIP`) backend pipeline:
//! resolves runtime driver symbols via `dlopen` (`libloading`), embeds precompiled RDNA 4
//! (`gfx1201`, `gfx1200`) and CDNA 3/4 (`gfx942`, `gfx950`) Executable and Linkable Format (`ELF`)
//! binaries, inspects `/sys/class/kfd` topology nodes, and wraps hardware event timers.
//!
//! Used by: `crate::backends::hip::{device_buffer, stream_workspace, hipblaslt_bridge, kernel_launchers}`
//! and `crate::gpu_hip`.
//! Calls: `libloading`, `libc`, and Linux `/proc/self/maps` / `/sys/class/kfd` filesystem metadata.

use libloading::Library;
use std::ffi::{c_char, c_int, c_uint, c_void};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;

/// Embedded AMD RDNA 4 (`gfx1201`, Radeon PRO R9700 / RX 9070 XT) compiled `.hsaco` code object.
///
/// Exactness: Contains verified 32-lane Wave32 integer Matrix-Core (`v_wmma_i32` / `v_swmmac_i32`)
/// device kernels audited for zero 16-bit sub-register (`True16`) instructions and zero register spills.
///
/// Used by: `HipBackend::new` and unit tests in `driver_ffi::tests`.
/// Calls: Compile-time `include_bytes!`.
pub static HSACO_GFX1201: &[u8] = include_bytes!("../../../../gpu_amd/bin/gfx1201.hsaco");

/// Embedded AMD RDNA 4 (`gfx1200`, Radeon RX 9060 XT) compiled `.hsaco` code object.
///
/// Exactness: Shares identical 32-lane Wave32 RDNA 4 integer Matrix-Core semantics with `gfx1201`.
///
/// Used by: `HipBackend::new` and unit tests in `driver_ffi::tests`.
/// Calls: Compile-time `include_bytes!`.
pub static HSACO_GFX1200: &[u8] = include_bytes!("../../../../gpu_amd/bin/gfx1200.hsaco");

/// Embedded AMD Instinct CDNA 3 (`gfx942`, MI300X / MI325X) compiled `.hsaco` code object.
///
/// Exactness: Contains verified 64-lane Wave64 integer Matrix-Core (`v_mfma_i32` / `v_smfmac_i32`)
/// device kernels audited for zero register spills.
///
/// Used by: `HipBackend::new`, `HipBackend::cdna_hsaco_elf_has_all_symbols`, and `driver_ffi::tests`.
/// Calls: Compile-time `include_bytes!`.
pub static HSACO_GFX942: &[u8] = include_bytes!("../../../../gpu_amd/bin/gfx942.hsaco");

/// Embedded AMD Instinct CDNA 4 (`gfx950`, MI350X / MI355X) compiled `.hsaco` code object.
///
/// Exactness: Contains verified 64-lane Wave64 integer Matrix-Core (`v_mfma_i32` / `v_smfmac_i32`)
/// device kernels matching `gfx942` symbol exports.
///
/// Used by: `HipBackend::new`, `HipBackend::cdna_hsaco_elf_has_all_symbols`, and `driver_ffi::tests`.
/// Calls: Compile-time `include_bytes!`.
pub static HSACO_GFX950: &[u8] = include_bytes!("../../../../gpu_amd/bin/gfx950.hsaco");

/// `hipMemcpyKind` constant (`1`) selecting Host-to-Device (`H2D`) Direct Memory Access (`DMA`).
///
/// Used by: `HipBuffer::update_from_slice` and `HipBackend::upload_bytes_async`.
/// Calls: None.
pub(crate) const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;

/// `hipMemcpyKind` constant (`2`) selecting Device-to-Host (`D2H`) Direct Memory Access (`DMA`).
///
/// Used by: `HipBuffer::download` and `HipBackend::download_bytes_async`.
/// Calls: None.
pub(crate) const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;

/// `hipMemcpyKind` constant (`3`) selecting Device-to-Device (`D2D`) Direct Memory Access (`DMA`).
///
/// Used by: `HipBackend::copy_d2d_async`.
/// Calls: None.
pub(crate) const HIP_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;

/// `hipError_t` status code (`0`) indicating that a HIP runtime operation or queried `hipEvent_t`
/// has completed without error (`hipSuccess`).
///
/// Used by: `HipEvent::{new_non_timing, record_on, query_complete}`.
/// Calls: None.
pub(crate) const HIP_SUCCESS: c_int = 0;

/// `hipError_t` status code (`600`) returned by `hipEventQuery` when device work preceding a recorded
/// `hipEvent_t` is still executing asynchronously on the GPU (`hipErrorNotReady`).
///
/// Used by: `HipEvent::query_complete`.
/// Calls: None.
pub(crate) const HIP_ERROR_NOT_READY: c_int = 600;

/// `hipEventCreateWithFlags` bitflag (`0x02`, `hipEventDisableTiming`) disabling hardware timestamp
/// collection so stream-completion fence events avoid GPU timestamp-counter overhead.
///
/// Used by: `HipEvent::new_non_timing`.
/// Calls: None.
pub(crate) const HIP_EVENT_DISABLE_TIMING: c_uint = 0x02;

/// `hipHostRegister` flag (`0x02`, `hipHostRegisterMapped`) pinning a page-aligned host allocation
/// into GPU-accessible mapped host address space (`hipHostGetDevicePointer`).
///
/// Used by: `device_buffer::HipMappedHostBuffer`.
/// Calls: None.
pub(crate) const HIP_HOST_REGISTER_MAPPED: c_uint = 0x02;

pub use crate::common::gpu_abi_layout::{
    FUNNEL_CALL_FILTER_ROW_RANGE, FUNNEL_CALL_INCLUDE_PLANE_B, FUNNEL_PASS2_N1_MAX_WGS,
    FUNNEL_PASS2_N1_ROWS_PER_WG, FUNNEL_PASS2_N1_WG_THREADS, FUNNEL_PASS3_N1_MAX_GRID_Y,
    MC_CALL_FAM_DIRECT, MC_CALL_FAM_DIRECT_FP32, MC_CALL_FAM_DYADIC, MC_CALL_FAM_DYADIC_FP32,
    MC_CALL_FAM_MASK, MC_CALL_FAM_SPARSE, MC_CALL_FAM_SPARSE_INT8, MC_CALL_FAM_SUB64_COMP,
    MC_CALL_FAM_SUB64_CSP, MC_CALL_FLAG_RAW_MODE, MC_CALL_NONTEMPORAL_WEIGHTS,
    MC_CALL_SPLITK_U128, MC_CALL_WRITE_SPLITK_PART, MOE_BUCKET_SKIP_NATIVE_HIPBLASLT,
    MOE_BUCKET_SLICE_INPUT_ACTS, MOE_DOWN_ACCUMULATE_PARTIAL, MOE_DOWN_ACT_INDEXED_BY_TOKEN,
    MOE_DOWN_PROJ_SEL_SHIFT, MOE_FAM_IDX_BF16_FAST, MOE_FAM_IDX_FP16_FAST,
    MOE_FAST_INLINE_NAT_CSR,
};

/// Grouped MoE Matrix-Core family table index (`2`) for 3..4-limb direct `FP32` split tiles (`subformats 13, 15, 17`).
///
/// Used by: `kernel_launchers::HipBackend::{launch_rdna4_moe_gate_up_swiglu_mc, launch_rdna4_moe_grouped_down_mc}`.
/// Calls: None.
pub const MOE_FAM_IDX_DIRECT_FP32: usize = 2;

/// Grouped MoE Matrix-Core family table index (`8`) for dyadic `FP32` tiles (`subformats 18, 24`).
///
/// Used by: `kernel_launchers::HipBackend::{launch_rdna4_moe_gate_up_swiglu_mc, launch_rdna4_moe_grouped_down_mc}`.
/// Calls: None.
pub const MOE_FAM_IDX_DYADIC_FP32: usize = 8;

/// Unified RDNA 4 `N = 1` single-token `8`-Wave32 `v_dot4_i32_iu8` MoE dispatch sentinel (`11`),
/// collapsing multi-family non-`FP32` integer / pre-quantized plans (`{0, 1, 3, 4, 5, 6}`) into
/// one single `lsi4_rdna4_moe_gate_up_swiglu_int_n1_vdot` / `lsi4_rdna4_moe_grouped_down_int_n1_vdot` launch.
///
/// Used by: `kernel_launchers::HipBackend::{launch_rdna4_moe_gate_up_swiglu_mc, launch_rdna4_moe_grouped_down_mc}`
/// and `crate::runtime::moe_executor`.
/// Calls: None.
pub const MOE_FAM_IDX_INT_N1_ALL: usize = 11;

/// C Application Binary Interface (`C-ABI`) layout returned by ROCm `hipPointerGetAttributes`.
///
/// Exactness: Matches ROCm 6/7 `hipPointerAttribute_t` field order (`type`, `device`, `devicePointer`,
/// `hostPointer`, `isManaged`, `allocationFlags`) under `#[repr(C)]`.
///
/// Used by: `HipBackend::classify_pointer`.
/// Calls: None (plain FFI struct).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HipPointerAttributes {
    /// ROCm `hipMemoryType` code (`2` / `10` = device VRAM, `3` / `11` = managed/unified, otherwise host).
    pub mem_type: c_int,
    /// Owning HIP device ordinal.
    pub device: c_int,
    /// Device-accessible virtual address when mapped on GPU.
    pub device_pointer: *mut c_void,
    /// Host-accessible virtual address when mapped on CPU.
    pub host_pointer: *mut c_void,
    /// Non-zero when allocated via unified/managed memory (`hipMallocManaged`).
    pub is_managed: c_int,
    /// Driver allocation bitflags reported by ROCm.
    pub allocation_flags: c_uint,
}

/// Memory-residency classification for a raw pointer inspected via `HipBackend::classify_pointer`.
///
/// Exactness: Distinguishes null pointers, CPU host pointers, pure GPU device pointers, and unified
/// managed pointers so callers never dereference a VRAM address on the host CPU.
///
/// Used by: `HipBackend::classify_pointer`, `HipBackend::is_device_pointer`, and `crate::runtime`.
/// Calls: None.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HipPtrKind {
    /// Pointer address is `0` (`std::ptr::null()`).
    Null,
    /// Unregistered or pinned CPU host memory.
    Host,
    /// Dedicated GPU Video Random-Access Memory (`VRAM`) allocated via `hipMalloc`.
    Device,
    /// Unified or managed memory accessible from both GPU and host.
    ManagedOrUnified,
}

type HipGetDeviceCountFn = unsafe extern "C" fn(*mut c_int) -> c_int;
type HipDeviceGetNameFn = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;
type HipMallocFn = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
type HipFreeFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type HipMemcpyFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int;
type HipMemcpyAsyncFn =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> c_int;
type HipMemcpy2DAsyncFn = unsafe extern "C" fn(
    *mut c_void,
    usize,
    *const c_void,
    usize,
    usize,
    usize,
    c_int,
    *mut c_void,
) -> c_int;
type HipMemsetAsyncFn = unsafe extern "C" fn(*mut c_void, c_int, usize, *mut c_void) -> c_int;
type HipMemsetD32AsyncFn = unsafe extern "C" fn(*mut c_void, c_uint, usize, *mut c_void) -> c_int;
type HipMemGetInfoFn = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;
type HipPointerGetAttributesFn =
    unsafe extern "C" fn(*mut HipPointerAttributes, *const c_void) -> c_int;
type HipStreamSynchronizeFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type HipModuleLoadDataFn = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int;
type HipModuleUnloadFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type HipModuleGetFunctionFn =
    unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int;
type HipModuleLaunchKernelFn = unsafe extern "C" fn(
    *mut c_void,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> c_int;
type HipDeviceSynchronizeFn = unsafe extern "C" fn() -> c_int;
type HipEventCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type HipEventCreateWithFlagsFn = unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int;
type HipEventDestroyFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type HipEventRecordFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type HipEventQueryFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type HipEventSynchronizeFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type HipEventElapsedTimeFn = unsafe extern "C" fn(*mut f32, *mut c_void, *mut c_void) -> c_int;
type HipStreamCreateWithFlagsFn = unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int;
type HipStreamDestroyFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type HipStreamWaitEventFn = unsafe extern "C" fn(*mut c_void, *mut c_void, c_uint) -> c_int;
type HipHostRegisterFn = unsafe extern "C" fn(*mut c_void, usize, c_uint) -> c_int;
type HipHostUnregisterFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type HipHostGetDevicePointerFn = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, c_uint) -> c_int;
type HipStreamBeginCaptureFn = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type HipStreamEndCaptureFn = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> c_int;
type HipGraphInstantiateFn = unsafe extern "C" fn(
    *mut *mut c_void,
    *mut c_void,
    *mut *mut c_void,
    *mut c_char,
    usize,
) -> c_int;
type HipGraphLaunchFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type HipGraphExecDestroyFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type HipGraphDestroyFn = unsafe extern "C" fn(*mut c_void) -> c_int;

/// Dynamically loaded `libamdhip64.so` symbol table shared via `Arc<HipApi>` across `HipBackend`,
/// `HipBuffer`, and `HipEvent` so the shared library stays mapped until every GPU resource drops.
///
/// Exactness: Retains `_lib: Library` alongside resolved C function pointers, guaranteeing symbol
/// lifetimes outlive every `hipFree`, `hipEventDestroy`, and `hipModuleUnload` call.
///
/// Used by: `HipBackend`, `HipBuffer`, `HipEvent`, `HipWorkspace`, `HipStreamExecWorkspace`, and `HipBlasLtState`.
/// Calls: `libloading::Library` (`dlopen` / `dlsym`).
pub(crate) struct HipApi {
    _lib: Library,
    pub lib_path: String,
    pub get_device_count: HipGetDeviceCountFn,
    pub device_get_name: HipDeviceGetNameFn,
    pub malloc: HipMallocFn,
    pub free: HipFreeFn,
    pub memcpy: HipMemcpyFn,
    pub memcpy_async: Option<HipMemcpyAsyncFn>,
    pub memcpy_2d_async: Option<HipMemcpy2DAsyncFn>,
    pub memset_async: Option<HipMemsetAsyncFn>,
    pub malloc_calls: std::sync::atomic::AtomicU64,
    pub memset_d32_async: Option<HipMemsetD32AsyncFn>,
    pub mem_get_info: Option<HipMemGetInfoFn>,
    pub pointer_get_attributes: Option<HipPointerGetAttributesFn>,
    pub stream_synchronize: Option<HipStreamSynchronizeFn>,
    pub stream_create_with_flags: Option<HipStreamCreateWithFlagsFn>,
    pub stream_destroy: Option<HipStreamDestroyFn>,
    pub stream_wait_event: Option<HipStreamWaitEventFn>,
    pub module_load_data: HipModuleLoadDataFn,
    pub module_unload: HipModuleUnloadFn,
    pub module_get_function: HipModuleGetFunctionFn,
    pub module_launch_kernel: HipModuleLaunchKernelFn,
    pub device_synchronize: HipDeviceSynchronizeFn,
    pub event_create: HipEventCreateFn,
    pub event_create_with_flags: Option<HipEventCreateWithFlagsFn>,
    pub event_destroy: HipEventDestroyFn,
    pub event_record: HipEventRecordFn,
    pub event_query: Option<HipEventQueryFn>,
    pub event_synchronize: HipEventSynchronizeFn,
    pub event_elapsed_time: HipEventElapsedTimeFn,
    pub host_register: Option<HipHostRegisterFn>,
    pub host_unregister: Option<HipHostUnregisterFn>,
    pub host_get_device_pointer: Option<HipHostGetDevicePointerFn>,
    pub stream_begin_capture: Option<HipStreamBeginCaptureFn>,
    pub stream_end_capture: Option<HipStreamEndCaptureFn>,
    pub graph_instantiate: Option<HipGraphInstantiateFn>,
    pub graph_launch: Option<HipGraphLaunchFn>,
    pub graph_exec_destroy: Option<HipGraphExecDestroyFn>,
    pub graph_destroy: Option<HipGraphDestroyFn>,
}

/// RAII handle wrapping an instantiated AMD HIP executable graph (`hipGraphExec_t`) for zero-sync
/// multi-token decode replay via `hipGraphLaunch`.
pub struct HipCapturedGraph {
    pub(crate) api: Arc<HipApi>,
    pub(crate) graph_exec: *mut c_void,
    pub(crate) stream: *mut c_void,
}

unsafe impl Send for HipCapturedGraph {}
unsafe impl Sync for HipCapturedGraph {}

impl Drop for HipCapturedGraph {
    fn drop(&mut self) {
        if !self.graph_exec.is_null() {
            if let Some(destroy) = self.api.graph_exec_destroy {
                unsafe {
                    if let Some(sync) = self.api.stream_synchronize {
                        let _ = sync(self.stream);
                    }
                    let _ = destroy(self.graph_exec);
                }
            }
            self.graph_exec = ptr::null_mut();
        }
    }
}

/// Active stream handle passed to `GpuBackboneBackend` methods on AMD HIP (supporting both eager
/// asynchronous stream launches and `hipStreamBeginCapture` graph recording).
pub struct HipBackboneRecorder {
    pub stream: *mut c_void,
    pub is_capturing: bool,
}

unsafe impl Send for HipBackboneRecorder {}
unsafe impl Sync for HipBackboneRecorder {}

unsafe impl Send for HipApi {}
unsafe impl Sync for HipApi {}

/// Append `path` to `candidates` only if an identical `PathBuf` is not already present,
/// preserving deterministic first-seen search priority.
///
/// Used by: `push_hip_dir_or_file`, `HipApi::load`, and `hipblaslt_bridge::HipBlasLtApi::load`.
/// Calls: Slice linear equality scan.
pub(crate) fn push_unique_path(candidates: &mut Vec<PathBuf>, path: PathBuf) {
    if !candidates.iter().any(|existing| existing == &path) {
        candidates.push(path);
    }
}

/// Expand a file or directory hint `raw` into candidate ROCm shared-object paths matching `rel_names`.
///
/// Used by: `HipApi::load`, `scan_rocm_sdk_siblings`, `scan_proc_self_maps_and_venv_rocm`,
/// and `hipblaslt_bridge::HipBlasLtApi::load`.
/// Calls: `push_unique_path` and `Path::is_file`.
pub(crate) fn push_rocm_lib_dir_or_file(
    candidates: &mut Vec<PathBuf>,
    raw: &Path,
    rel_names: &[&str],
) {
    if raw.as_os_str().is_empty() {
        return;
    }
    if raw.is_file() {
        push_unique_path(candidates, raw.to_path_buf());
        return;
    }
    for &rel in rel_names {
        let cand = raw.join(rel);
        if cand.is_file() {
            push_unique_path(candidates, cand);
        }
    }
}

/// Scan `_rocm_sdk*` sibling packages inside `site_dir` for ROCm shared objects matching `rel_names`
/// in deterministic sorted package order (`_rocm_sdk_core` before `_rocm_sdk_devel` / `_rocm_sdk_libraries`).
///
/// Used by: `scan_proc_self_maps_and_venv_rocm` and `hipblaslt_bridge::HipBlasLtApi::load`.
/// Calls: `push_rocm_lib_dir_or_file`.
pub(crate) fn scan_rocm_sdk_siblings(
    candidates: &mut Vec<PathBuf>,
    site_dir: &Path,
    rel_names: &[&str],
) {
    if let Ok(entries) = std::fs::read_dir(site_dir) {
        let mut pkg_dirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|name| name.starts_with("_rocm_sdk"))
                    && p.is_dir()
            })
            .collect();
        pkg_dirs.sort();
        for p in pkg_dirs {
            push_rocm_lib_dir_or_file(candidates, &p, rel_names);
        }
    }
}

/// Push up to `4` non-root ancestor directories of `start` into `env_roots` (deduplicated)
/// without calling `canonicalize`, preserving virtual-environment roots behind symlinked binaries.
///
/// Used by: `scan_proc_self_maps_and_venv_rocm`.
/// Calls: `push_unique_path`.
fn push_env_root_ancestors(env_roots: &mut Vec<PathBuf>, start: &Path) {
    let mut cur = start;
    for _ in 0..4 {
        let Some(parent) = cur.parent() else {
            break;
        };
        if parent.as_os_str().is_empty() || parent == Path::new("/") {
            break;
        }
        push_unique_path(env_roots, parent.to_path_buf());
        cur = parent;
    }
}

/// Resolve an invocation `argv[0]` path containing `/` against `current_dir` (if relative, without
/// dereferencing symlinks) and record up to `4` ancestor directories into `env_roots`.
///
/// Used by: `scan_proc_self_maps_and_venv_rocm`.
/// Calls: `push_env_root_ancestors`.
fn push_argv0_env_roots(env_roots: &mut Vec<PathBuf>, raw: &Path) {
    if raw.to_string_lossy().contains('/') {
        let abs_p = if raw.is_absolute() {
            raw.to_path_buf()
        } else if let Ok(cwd) = std::env::current_dir() {
            cwd.join(raw)
        } else {
            raw.to_path_buf()
        };
        push_env_root_ancestors(env_roots, &abs_p);
    }
}

/// Discover already-mapped ROCm libraries in `/proc/self/maps` (optionally inspecting sibling
/// `_rocm_sdk*` packages next to mapped `libamdhip64.so`) and inside `VIRTUAL_ENV`, `CONDA_PREFIX`,
/// and ancestor prefixes of `argv[0]` / `/proc/self/cmdline` / `std::env::current_exe()`
/// (`<root>/lib/python*/site-packages/_rocm_sdk*`) so `libamdhip64.so` and `libhipblaslt.so.1`
/// resolve cleanly even when `LD_LIBRARY_PATH` and `VIRTUAL_ENV` are unset and `torch` is unimported.
///
/// Used by: `HipApi::load` and `hipblaslt_bridge::HipBlasLtApi::load`.
/// Calls: `push_unique_path`, `push_rocm_lib_dir_or_file`, `push_env_root_ancestors`,
/// `push_argv0_env_roots`, and `scan_rocm_sdk_siblings`.
pub(crate) fn scan_proc_self_maps_and_venv_rocm(
    candidates: &mut Vec<PathBuf>,
    target_soname: &str,
    rel_names: &[&str],
    scan_hip_siblings: bool,
) {
    if let Ok(maps) = std::fs::read_to_string("/proc/self/maps") {
        let mut hip_dirs: Vec<PathBuf> = Vec::new();
        for line in maps.lines() {
            if line.contains(target_soname) {
                if let Some(path_str) = line.split_whitespace().last() {
                    if path_str.starts_with('/') {
                        push_unique_path(candidates, PathBuf::from(path_str));
                    }
                }
            } else if scan_hip_siblings && line.contains("libamdhip64.so") {
                if let Some(path_str) = line.split_whitespace().last() {
                    if path_str.starts_with('/') {
                        if let Some(dir) = Path::new(path_str).parent() {
                            push_unique_path(&mut hip_dirs, dir.to_path_buf());
                        }
                    }
                }
            }
        }
        for dir in hip_dirs {
            push_rocm_lib_dir_or_file(candidates, &dir, rel_names);
            if let Some(pkg_dir) = dir.parent() {
                if let Some(site_dir) = pkg_dir.parent() {
                    scan_rocm_sdk_siblings(candidates, site_dir, rel_names);
                }
            }
        }
    }
    let mut env_roots: Vec<PathBuf> = Vec::new();
    for env_key in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
        if let Ok(root) = std::env::var(env_key) {
            let trimmed = root.trim();
            if !trimmed.is_empty() {
                push_unique_path(&mut env_roots, PathBuf::from(trimmed));
            }
        }
    }
    if let Some(arg0) = std::env::args_os().next() {
        push_argv0_env_roots(&mut env_roots, Path::new(&arg0));
    }
    if let Ok(cmdline) = std::fs::read("/proc/self/cmdline") {
        if let Some(first_arg) = cmdline.split(|&b| b == 0).next() {
            if let Ok(s) = std::str::from_utf8(first_arg) {
                if !s.is_empty() {
                    push_argv0_env_roots(&mut env_roots, Path::new(s));
                }
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        // Do NOT canonicalize `exe` before walking ancestors so symlinked venv executables retain
        // their `.venv` ancestor root when not dereferenced by the OS.
        push_env_root_ancestors(&mut env_roots, &exe);
    }
    for root in env_roots {
        let lib_dir = root.join("lib");
        if let Ok(entries) = std::fs::read_dir(&lib_dir) {
            for entry in entries.flatten() {
                let is_py_dir = entry
                    .file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with("python"));
                if is_py_dir {
                    let site = entry.path().join("site-packages");
                    if site.is_dir() {
                        scan_rocm_sdk_siblings(candidates, &site, rel_names);
                    }
                }
            }
        }
    }
}

#[cfg(not(target_os = "windows"))]
const HIP_REL_LIB_NAMES: &[&str] = &[
    "libamdhip64.so.7",
    "libamdhip64.so",
    "lib/libamdhip64.so.7",
    "lib/libamdhip64.so",
    "lib64/libamdhip64.so.7",
    "lib64/libamdhip64.so",
];

#[cfg(target_os = "windows")]
const HIP_REL_LIB_NAMES: &[&str] = &[
    "amdhip64_7.dll",
    "amdhip64_6.dll",
    "amdhip64.dll",
    "bin/amdhip64_7.dll",
    "bin/amdhip64_6.dll",
    "bin/amdhip64.dll",
];

impl HipApi {
    /// Discover and dynamically load `libamdhip64.so.7` / `libamdhip64.so` without compile-time ROCm linkage.
    ///
    /// Search priority: explicit environment overrides (`BITLOCK_HIP_LIB`, `LSI4_HIP_LIB`, `HIP_LIB_PATH`,
    /// `ROCM_PATH`, `HIP_PATH`) -> already-loaded process mappings in `/proc/self/maps` (ensuring PyTorch
    /// ROCm processes bind the exact same `libamdhip64.so` instance) -> Python virtual-environment
    /// `_rocm_sdk_core/lib` -> standard system `/opt/rocm` and `/usr/lib*` paths.
    ///
    /// Used by: `HipBackend::new`.
    /// Calls: `push_rocm_lib_dir_or_file`, `scan_proc_self_maps_and_venv_rocm`, `push_unique_path`,
    /// and `libloading::os::unix::Library::open`.
    pub(crate) fn load() -> Result<Arc<Self>, String> {
        let mut candidates: Vec<PathBuf> = Vec::new();
        for env_key in ["BITLOCK_HIP_LIB", "LSI4_HIP_LIB", "HIP_LIB_PATH", "ROCM_PATH", "HIP_PATH"] {
            if let Ok(val) = std::env::var(env_key) {
                push_rocm_lib_dir_or_file(&mut candidates, Path::new(val.trim()), HIP_REL_LIB_NAMES);
            }
        }
        scan_proc_self_maps_and_venv_rocm(&mut candidates, "libamdhip64.so", HIP_REL_LIB_NAMES, false);
        #[cfg(not(target_os = "windows"))]
        let sys_cands: &[&str] = &[
            "/opt/rocm/lib/libamdhip64.so.7",
            "/opt/rocm/lib/libamdhip64.so",
            "/usr/lib/x86_64-linux-gnu/libamdhip64.so.7",
            "/usr/lib/libamdhip64.so.7",
            "/usr/lib64/libamdhip64.so.7",
            "libamdhip64.so.7",
            "libamdhip64.so",
        ];
        #[cfg(target_os = "windows")]
        let sys_cands: &[&str] = &["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"];
        for sys_cand in sys_cands {
            push_unique_path(&mut candidates, PathBuf::from(sys_cand));
        }

        let mut last_err = String::new();
        for cand in candidates {
            #[cfg(unix)]
            let open_res = unsafe {
                libloading::os::unix::Library::open(
                    Some(&cand),
                    libc::RTLD_LAZY | libc::RTLD_GLOBAL,
                )
                .map(Library::from)
            };
            #[cfg(not(unix))]
            let open_res = unsafe { Library::new(&cand) };
            match open_res {
                Ok(lib) => unsafe {
                    let get_device_count = *lib
                        .get::<HipGetDeviceCountFn>(b"hipGetDeviceCount\0")
                        .map_err(|e| e.to_string())?;
                    let device_get_name = *lib
                        .get::<HipDeviceGetNameFn>(b"hipDeviceGetName\0")
                        .map_err(|e| e.to_string())?;
                    let malloc = *lib
                        .get::<HipMallocFn>(b"hipMalloc\0")
                        .map_err(|e| e.to_string())?;
                    let free = *lib
                        .get::<HipFreeFn>(b"hipFree\0")
                        .map_err(|e| e.to_string())?;
                    let memcpy = *lib
                        .get::<HipMemcpyFn>(b"hipMemcpy\0")
                        .map_err(|e| e.to_string())?;
                    let module_load_data = *lib
                        .get::<HipModuleLoadDataFn>(b"hipModuleLoadData\0")
                        .map_err(|e| e.to_string())?;
                    let module_unload = *lib
                        .get::<HipModuleUnloadFn>(b"hipModuleUnload\0")
                        .map_err(|e| e.to_string())?;
                    let module_get_function = *lib
                        .get::<HipModuleGetFunctionFn>(b"hipModuleGetFunction\0")
                        .map_err(|e| e.to_string())?;
                    let module_launch_kernel = *lib
                        .get::<HipModuleLaunchKernelFn>(b"hipModuleLaunchKernel\0")
                        .map_err(|e| e.to_string())?;
                    let device_synchronize = *lib
                        .get::<HipDeviceSynchronizeFn>(b"hipDeviceSynchronize\0")
                        .map_err(|e| e.to_string())?;
                    let event_create = *lib
                        .get::<HipEventCreateFn>(b"hipEventCreate\0")
                        .map_err(|e| e.to_string())?;
                    let event_destroy = *lib
                        .get::<HipEventDestroyFn>(b"hipEventDestroy\0")
                        .map_err(|e| e.to_string())?;
                    let event_record = *lib
                        .get::<HipEventRecordFn>(b"hipEventRecord\0")
                        .map_err(|e| e.to_string())?;
                    let event_synchronize = *lib
                        .get::<HipEventSynchronizeFn>(b"hipEventSynchronize\0")
                        .map_err(|e| e.to_string())?;
                    let event_elapsed_time = *lib
                        .get::<HipEventElapsedTimeFn>(b"hipEventElapsedTime\0")
                        .map_err(|e| e.to_string())?;
                    let memcpy_async = lib
                        .get::<HipMemcpyAsyncFn>(b"hipMemcpyAsync\0")
                        .ok()
                        .map(|f| *f);
                    let memcpy_2d_async = lib
                        .get::<HipMemcpy2DAsyncFn>(b"hipMemcpy2DAsync\0")
                        .ok()
                        .map(|f| *f);
                    let memset_async = lib
                        .get::<HipMemsetAsyncFn>(b"hipMemsetAsync\0")
                        .ok()
                        .map(|f| *f);
                    let memset_d32_async = lib
                        .get::<HipMemsetD32AsyncFn>(b"hipMemsetD32Async\0")
                        .ok()
                        .map(|f| *f);
                    let mem_get_info = lib
                        .get::<HipMemGetInfoFn>(b"hipMemGetInfo\0")
                        .ok()
                        .map(|f| *f);
                    let pointer_get_attributes = lib
                        .get::<HipPointerGetAttributesFn>(b"hipPointerGetAttributes\0")
                        .ok()
                        .map(|f| *f);
                    let stream_synchronize = lib
                        .get::<HipStreamSynchronizeFn>(b"hipStreamSynchronize\0")
                        .ok()
                        .map(|f| *f);
                    let stream_create_with_flags = lib
                        .get::<HipStreamCreateWithFlagsFn>(b"hipStreamCreateWithFlags\0")
                        .ok()
                        .map(|f| *f);
                    let stream_destroy = lib
                        .get::<HipStreamDestroyFn>(b"hipStreamDestroy\0")
                        .ok()
                        .map(|f| *f);
                    let stream_wait_event = lib
                        .get::<HipStreamWaitEventFn>(b"hipStreamWaitEvent\0")
                        .ok()
                        .map(|f| *f);
                    let event_create_with_flags = lib
                        .get::<HipEventCreateWithFlagsFn>(b"hipEventCreateWithFlags\0")
                        .ok()
                        .map(|f| *f);
                    let event_query = lib
                        .get::<HipEventQueryFn>(b"hipEventQuery\0")
                        .ok()
                        .map(|f| *f);
                    let host_register = lib
                        .get::<HipHostRegisterFn>(b"hipHostRegister\0")
                        .ok()
                        .map(|f| *f);
                    let host_unregister = lib
                        .get::<HipHostUnregisterFn>(b"hipHostUnregister\0")
                        .ok()
                        .map(|f| *f);
                    let host_get_device_pointer = lib
                        .get::<HipHostGetDevicePointerFn>(b"hipHostGetDevicePointer\0")
                        .ok()
                        .map(|f| *f);
                    let stream_begin_capture = lib
                        .get::<HipStreamBeginCaptureFn>(b"hipStreamBeginCapture\0")
                        .ok()
                        .map(|f| *f);
                    let stream_end_capture = lib
                        .get::<HipStreamEndCaptureFn>(b"hipStreamEndCapture\0")
                        .ok()
                        .map(|f| *f);
                    let graph_instantiate = lib
                        .get::<HipGraphInstantiateFn>(b"hipGraphInstantiate\0")
                        .ok()
                        .map(|f| *f);
                    let graph_launch = lib
                        .get::<HipGraphLaunchFn>(b"hipGraphLaunch\0")
                        .ok()
                        .map(|f| *f);
                    let graph_exec_destroy = lib
                        .get::<HipGraphExecDestroyFn>(b"hipGraphExecDestroy\0")
                        .ok()
                        .map(|f| *f);
                    let graph_destroy = lib
                        .get::<HipGraphDestroyFn>(b"hipGraphDestroy\0")
                        .ok()
                        .map(|f| *f);

                    return Ok(Arc::new(HipApi {
                        _lib: lib,
                        lib_path: cand
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("libamdhip64.so")
                            .to_string(),
                        get_device_count,
                        device_get_name,
                        malloc,
                        free,
                        memcpy,
                        memcpy_async,
                        memcpy_2d_async,
                        memset_async,
                        malloc_calls: std::sync::atomic::AtomicU64::new(0),
                        memset_d32_async,
                        mem_get_info,
                        pointer_get_attributes,
                        stream_synchronize,
                        stream_create_with_flags,
                        stream_destroy,
                        stream_wait_event,
                        module_load_data,
                        module_unload,
                        module_get_function,
                        module_launch_kernel,
                        device_synchronize,
                        event_create,
                        event_create_with_flags,
                        event_destroy,
                        event_record,
                        event_query,
                        event_synchronize,
                        event_elapsed_time,
                        host_register,
                        host_unregister,
                        host_get_device_pointer,
                        stream_begin_capture,
                        stream_end_capture,
                        graph_instantiate,
                        graph_launch,
                        graph_exec_destroy,
                        graph_destroy,
                    }));
                },
                Err(e) => {
                    last_err = format!("{}: {}", cand.display(), e);
                }
            }
        }
        Err(format!("unable to dlopen libamdhip64.so: {}", last_err))
    }
}

/// Resource-Acquisition-Is-Initialization (`RAII`) wrapper around a hardware `hipEvent_t` handle.
///
/// Exactness: Uses GPU command-processor hardware timestamps (`hipEventRecord` + `hipEventElapsedTime`)
/// for benchmark timing, and lightweight non-timing completion fences (`hipEventCreateWithFlags` +
/// `hipEventQuery`) for stream-ordered resource keepalive rings.
///
/// Used by: `HipWorkspace`, `HipStreamExecWorkspace`, and `HipBackend` (`dequant_bf16`, `dequant_f32`,
/// `gemm_octave_2of4_clz_f32`, `time_repeated_launches`).
/// Calls: `HipApi` event FFI pointers (`event_create`, `event_create_with_flags`, `event_record`,
/// `event_query`, `event_synchronize`, `event_elapsed_time`, `event_destroy`).
pub(crate) struct HipEvent {
    api: Arc<HipApi>,
    ev: *mut c_void,
}

unsafe impl Send for HipEvent {}
unsafe impl Sync for HipEvent {}

impl HipEvent {
    /// Create a new timing-capable hardware `hipEvent_t` bound to `api`.
    ///
    /// Used by: `HipWorkspace::new`, `Self::new_non_timing` fallback, and `HipBackend` single-shot timers.
    /// Calls: `HipApi::event_create`.
    pub(crate) fn new(api: &Arc<HipApi>) -> Result<Self, String> {
        let mut ev: *mut c_void = ptr::null_mut();
        let rc = unsafe { (api.event_create)(&mut ev) };
        if rc != HIP_SUCCESS || ev.is_null() {
            return Err(format!("hipEventCreate failed with code {}", rc));
        }
        Ok(Self {
            api: Arc::clone(api),
            ev,
        })
    }

    /// Create a lightweight stream-completion `hipEvent_t` with hardware timestamping disabled
    /// (`HIP_EVENT_DISABLE_TIMING = 0x02`), falling back to `Self::new` when `hipEventCreateWithFlags`
    /// is absent or unsupported.
    ///
    /// Exactness: Stream-ordered fence semantics (`hipEventRecord` + `hipEventQuery` + `hipEventSynchronize`)
    /// remain identical to timing events while avoiding GPU command-processor timestamp writebacks.
    ///
    /// Used by: `HipStreamExecWorkspace::retain_until_stream_complete_inner`.
    /// Calls: `HipApi::event_create_with_flags` and `Self::new`.
    pub(crate) fn new_non_timing(api: &Arc<HipApi>) -> Result<Self, String> {
        if let Some(create_flags) = api.event_create_with_flags {
            let mut ev: *mut c_void = ptr::null_mut();
            let rc = unsafe { create_flags(&mut ev, HIP_EVENT_DISABLE_TIMING) };
            if rc == HIP_SUCCESS && !ev.is_null() {
                return Ok(Self {
                    api: Arc::clone(api),
                    ev,
                });
            }
        }
        Self::new(api)
    }

    /// Borrow the owning `Arc<HipApi>` symbol table keeping `libamdhip64.so` mapped for this event.
    ///
    /// Used by: `HipStreamExecWorkspace::drop`.
    /// Calls: None.
    #[inline]
    pub(crate) fn api_arc(&self) -> &Arc<HipApi> {
        &self.api
    }

    /// Enqueue this event onto an explicit `stream` (`hipStream_t`, or `NULL` for the default stream).
    ///
    /// Exactness: Records a GPU command-processor fence after all work previously enqueued on `stream`.
    ///
    /// Used by: `Self::record` and `HipStreamExecWorkspace::retain_until_stream_complete_inner`.
    /// Calls: `HipApi::event_record`.
    pub(crate) fn record_on(&self, stream: *mut c_void) -> Result<(), String> {
        let rc = unsafe { (self.api.event_record)(self.ev, stream) };
        if rc != HIP_SUCCESS {
            return Err(format!("hipEventRecord failed with code {}", rc));
        }
        Ok(())
    }

    /// Enqueue this event on the default HIP stream (`NULL`).
    ///
    /// Used by: `HipBackend::time_repeated_launches`, `dequant_bf16`, `dequant_f32`, and `gemm_octave_2of4_clz_f32`.
    /// Calls: `Self::record_on`.
    pub(crate) fn record(&self) -> Result<(), String> {
        self.record_on(ptr::null_mut())
    }

    /// Make all future work submitted to `stream` wait on the GPU command processor until this
    /// recorded event completes (`hipStreamWaitEvent(stream, ev, 0)`), without stalling the host thread.
    ///
    /// Exactness: Enforces a hardware GPU barrier between any prior stream that called `record_on`
    /// and subsequent kernels enqueued onto `stream`, falling back to `Self::synchronize` only if
    /// `hipStreamWaitEvent` was absent from the loaded `libamdhip64.so`.
    ///
    /// Used by: `HipBackend::stream_wait_event` and `HipBlasLtState` cross-stream workspace/scratch ordering.
    /// Calls: `HipApi::stream_wait_event` or `Self::synchronize`.
    pub(crate) fn wait_on(&self, stream: *mut c_void) -> Result<(), String> {
        if let Some(wait_fn) = self.api.stream_wait_event {
            let rc = unsafe { wait_fn(stream, self.ev, 0) };
            if rc != HIP_SUCCESS {
                return Err(format!("hipStreamWaitEvent failed with code {}", rc));
            }
            Ok(())
        } else {
            self.synchronize()
        }
    }

    /// Poll without blocking the calling host thread whether all GPU work preceding this recorded
    /// event has completed (`Ok(true)` on `HIP_SUCCESS`, `Ok(false)` on `HIP_ERROR_NOT_READY`).
    ///
    /// Exactness: Never stalls the CPU thread; returns `Ok(true)` strictly after the GPU command
    /// processor retires every kernel and DMA transfer ordered before `record_on(stream)`.
    ///
    /// Used by: `HipStreamExecWorkspace::drain_completed_keepalive_inner`.
    /// Calls: `HipApi::event_query`.
    pub(crate) fn query_complete(&self) -> Result<bool, String> {
        let Some(query_fn) = self.api.event_query else {
            return Err("hipEventQuery unavailable in libamdhip64.so".to_string());
        };
        let rc = unsafe { query_fn(self.ev) };
        if rc == HIP_SUCCESS {
            Ok(true)
        } else if rc == HIP_ERROR_NOT_READY {
            Ok(false)
        } else {
            Err(format!("hipEventQuery failed with code {}", rc))
        }
    }

    /// Block the calling host thread until the GPU reaches this recorded event.
    ///
    /// Used by: `HipStreamExecWorkspace`, `HipBackend::time_repeated_launches`, `dequant_bf16`,
    /// `dequant_f32`, and `gemm_octave_2of4_clz_f32`.
    /// Calls: `HipApi::event_synchronize`.
    pub(crate) fn synchronize(&self) -> Result<(), String> {
        let rc = unsafe { (self.api.event_synchronize)(self.ev) };
        if rc != HIP_SUCCESS {
            return Err(format!("hipEventSynchronize failed with code {}", rc));
        }
        Ok(())
    }

    /// Compute elapsed GPU hardware milliseconds between `start` and `self`.
    ///
    /// Used by: `HipBackend::time_repeated_launches`, `dequant_bf16`, `dequant_f32`, and `gemm_octave_2of4_clz_f32`.
    /// Calls: `HipApi::event_elapsed_time`.
    pub(crate) fn elapsed_ms_since(&self, start: &HipEvent) -> Result<f64, String> {
        let mut ms = 0.0f32;
        let rc = unsafe { (self.api.event_elapsed_time)(&mut ms, start.ev, self.ev) };
        if rc != 0 {
            return Err(format!("hipEventElapsedTime failed with code {}", rc));
        }
        Ok(ms as f64)
    }
}

impl Drop for HipEvent {
    /// Release the underlying `hipEvent_t` driver handle via `hipEventDestroy` when non-null.
    ///
    /// Used by: Rust `Drop` glue on `HipEvent` across `HipWorkspace`, `HipStreamExecWorkspace`, and timing helpers.
    /// Calls: `HipApi::event_destroy`.
    fn drop(&mut self) {
        if !self.ev.is_null() {
            unsafe {
                let _ = (self.api.event_destroy)(self.ev);
            }
        }
    }
}

/// Inspect Linux `/sys/class/kfd/kfd/topology/nodes/*/properties` via the canonical
/// `crate::common::hardware_specs::detect_kfd_sysfs_gfx_arch` helper before calling `hipModuleLoadData`.
///
/// Used by: `HipBackend::new`.
/// Calls: `crate::common::hardware_specs::detect_kfd_sysfs_gfx_arch`.
#[inline]
pub(crate) fn detect_kfd_gfx_arch() -> Option<String> {
    crate::common::hardware_specs::detect_kfd_sysfs_gfx_arch()
}

/// Required global kernel symbol names that must exist in every compiled CDNA (`gfx942`/`gfx950`) `.hsaco`.
///
/// Used by: `HipBackend::cdna_hsaco_elf_has_all_symbols` and `driver_ffi::tests`.
/// Calls: None.
pub(crate) const REQUIRED_CDNA_SYMS: &[&str] = &[
    "lsi4_cdna_clz_dequant_bf16",
    "lsi4_cdna_clz_dequant_f32",
    "lsi4_cdna_smfmac_octave_2of4_clz_gemm_f32",
    "lsi4_cdna_mfma_dense_gemm_f32",
    "lsi4_cdna_smfmac_nvfp4_inreg_gemm_f32",
    "lsi4_cdna_mfma_funnel_plane_a_gemm_f32",
    "lsi4_cdna_h64_act_transform_f32",
    "lsi4_cdna_moe_bucket_and_slice_act",
    "lsi4_cdna_moe_gate_up_swiglu_raw_mc",
    "lsi4_cdna_moe_gate_up_swiglu_direct_mc",
    "lsi4_cdna_moe_gate_up_swiglu_direct_fp32_mc",
    "lsi4_cdna_moe_gate_up_swiglu_sparse_mc",
    "lsi4_cdna_moe_gate_up_swiglu_spi8_mc",
    "lsi4_cdna_moe_gate_up_swiglu_dyadic_mc",
    "lsi4_cdna_moe_gate_up_swiglu_dyadic_fp32_mc",
    "lsi4_cdna_moe_swiglu_slice_from_sticky",
    "lsi4_cdna_moe_grouped_down_raw_mc",
    "lsi4_cdna_moe_grouped_down_direct_mc",
    "lsi4_cdna_moe_grouped_down_direct_fp32_mc",
    "lsi4_cdna_moe_grouped_down_sparse_mc",
    "lsi4_cdna_moe_grouped_down_spi8_mc",
    "lsi4_cdna_moe_grouped_down_comp_mc",
    "lsi4_cdna_moe_grouped_down_csp_mc",
    "lsi4_cdna_moe_grouped_down_dyadic_mc",
    "lsi4_cdna_moe_grouped_down_dyadic_fp32_mc",
    "lsi4_cdna_moe_combine_rne",
    "lsi4_cdna_moe_combine_fp32_rne",
    "lsi4_cdna_dequant_raw_to_f32",
    "lsi4_cdna_dequant_tier_to_f32",
    "lsi4_cdna_csr_patch_gemm_f32",
    "lsi4_cdna_epilogue_f32_to_out",
    "lsi4_cdna_embed_gather_f32",
    "lsi4_cdna_exact_funnel_max_lb_f32",
    "lsi4_cdna_exact_funnel_mark_surv_f32",
    "lsi4_cdna_x_l2_norm_f32",
    "lsi4_cdna_v3_compressed_gemm_f32",
    "lsi4_cdna_v3_unpack_to_scratch",
    "lsi4_cdna_h64_quant_act_tiles",
    "lsi4_cdna_v3_raw_mc_gemm_f32",
    "lsi4_cdna_v3_raw_mc_prefill_f32",
    "lsi4_cdna_v3_direct_mc_gemm_f32",
    "lsi4_cdna_v3_direct_mc_prefill_f32",
    "lsi4_cdna_v3_direct_fp32_dec_f32",
    "lsi4_cdna_v3_direct_fp32_pre_f32",
    "lsi4_cdna_v3_sparse_mc_gemm_f32",
    "lsi4_cdna_v3_sparse_mc_prefill_f32",
    "lsi4_cdna_v3_spi8_mc_dec_f32",
    "lsi4_cdna_v3_spi8_mc_pre_f32",
    "lsi4_cdna_v3_comp_mc_dec_f32",
    "lsi4_cdna_v3_comp_mc_pre_f32",
    "lsi4_cdna_v3_csp_mc_dec_f32",
    "lsi4_cdna_v3_csp_mc_pre_f32",
    "lsi4_cdna_v3_matrix_core_gemm_f32",
    "lsi4_cdna_v3_dyadic_mc_prefill_f32",
    "lsi4_cdna_v3_dyadic_fp32_dec_f32",
    "lsi4_cdna_v3_dyadic_fp32_pre_f32",
    "lsi4_cdna_v3_embed_gather_gpu",
    "lsi4_cdna_funnel_plane_a_mc_f32",
    "lsi4_cdna_funnel_int8_plane_a_mc_f32",
    "lsi4_cdna_funnel_pass3_mc",
    "lsi4_cdna_funnel_pass3_fp32_mc",
    "lsi4_cdna_funnel_int8_pass3_mc",
    "lsi4_cdna_funnel_int8_pass3_fp32_mc",
    "lsi4_cdna_splitk_reduce_epilogue",
    "lsi4_cdna_splitk_reduce_sticky_epilogue",
    "lsi4_cdna_splitk_reduce_sticky_fp32_epilogue",
];

/// Parse a 64-bit little-endian Executable and Linkable Format (`ELF64`) `.hsaco` image in memory
/// and verify that every `STT_FUNC` (`st_info & 0xF == 2`) kernel name in `required` is exported.
///
/// Exactness: Walks `SHT_SYMTAB` (`sh_type == 2`) and `SHT_DYNSYM` (`sh_type == 11`) section headers
/// with full bounds checks so CDNA and RDNA 4 `.hsaco` symbol completeness can be verified offline on
/// CPU even when no Instinct or Radeon GPU is installed in the host machine.
///
/// Used by: `HipBackend::cdna_hsaco_elf_has_all_symbols` and `driver_ffi::tests`.
/// Calls: Little-endian byte slice decoders (`from_le_bytes`) and UTF-8 string validation.
pub(crate) fn elf_has_func_syms(elf: &[u8], required: &[&str]) -> bool {
    if elf.len() < 64 || &elf[0..4] != b"\x7FELF" || elf[4] != 2 || elf[5] != 1 {
        return false;
    }
    let e_shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
    let e_shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
    let e_shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
    if e_shentsize < 64 || e_shoff == 0 || e_shoff + e_shentsize * e_shnum > elf.len() {
        return false;
    }
    let mut found = vec![false; required.len()];
    for s in 0..e_shnum {
        let sh = &elf[e_shoff + s * e_shentsize..e_shoff + (s + 1) * e_shentsize];
        let sh_type = u32::from_le_bytes(sh[4..8].try_into().unwrap());
        if sh_type != 2 && sh_type != 11 {
            continue;
        }
        let sym_off = u64::from_le_bytes(sh[24..32].try_into().unwrap()) as usize;
        let sym_sz = u64::from_le_bytes(sh[32..40].try_into().unwrap()) as usize;
        let sh_link = u32::from_le_bytes(sh[40..44].try_into().unwrap()) as usize;
        let entsz = (u64::from_le_bytes(sh[56..64].try_into().unwrap()) as usize).max(24);
        if sh_link >= e_shnum || sym_off + sym_sz > elf.len() {
            continue;
        }
        let str_sh =
            &elf[e_shoff + sh_link * e_shentsize..e_shoff + (sh_link + 1) * e_shentsize];
        let str_off = u64::from_le_bytes(str_sh[24..32].try_into().unwrap()) as usize;
        let str_sz = u64::from_le_bytes(str_sh[32..40].try_into().unwrap()) as usize;
        if str_off + str_sz > elf.len() {
            continue;
        }
        let strtab = &elf[str_off..str_off + str_sz];
        let n_syms = sym_sz / entsz;
        for i in 0..n_syms {
            let sym = &elf[sym_off + i * entsz..sym_off + (i + 1) * entsz];
            let st_name = u32::from_le_bytes(sym[0..4].try_into().unwrap()) as usize;
            let st_info = sym[4];
            if (st_info & 0xF) != 2 || st_name >= strtab.len() {
                continue;
            }
            let rest = &strtab[st_name..];
            let nul = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
            if let Ok(name) = std::str::from_utf8(&rest[..nul]) {
                for (idx, &req) in required.iter().enumerate() {
                    if name == req {
                        found[idx] = true;
                    }
                }
            }
        }
    }
    found.iter().all(|&ok| ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verify offline on CPU that all four embedded `.hsaco` binaries (`gfx1201`, `gfx1200`,
    /// `gfx942`, `gfx950`) are valid 64-bit little-endian ELF code objects exporting their required
    /// RDNA 4 and CDNA kernel entry points (`0` GPU calls).
    ///
    /// Used by: `cargo test --lib`.
    /// Calls: `elf_has_func_syms`.
    #[test]
    fn test_embedded_hsaco_elf_symbols_cpu_only() {
        const REQUIRED_RDNA4_SYMS: &[&str] = &[
            "lsi4_clz_dequant_bf16",
            "lsi4_clz_dequant_f32",
            "lsi4_swmmac_octave_2of4_clz_gemm_f32",
            "lsi4_v3_raw_mc_gemm_f32",
            "lsi4_v3_raw_mc_prefill_f32",
            "lsi4_v3_direct_mc_gemm_f32",
            "lsi4_v3_direct_mc_prefill_f32",
            "lsi4_v3_direct_fp32_dec_f32",
            "lsi4_v3_direct_fp32_pre_f32",
            "lsi4_v3_sparse_mc_gemm_f32",
            "lsi4_v3_sparse_mc_prefill_f32",
            "lsi4_v3_spi8_mc_dec_f32",
            "lsi4_v3_spi8_mc_pre_f32",
            "lsi4_v3_comp_mc_dec_f32",
            "lsi4_v3_comp_mc_pre_f32",
            "lsi4_v3_csp_mc_dec_f32",
            "lsi4_v3_csp_mc_pre_f32",
            "lsi4_v3_matrix_core_gemm_f32",
            "lsi4_v3_dyadic_mc_prefill_f32",
            "lsi4_v3_dyadic_fp32_dec_f32",
            "lsi4_v3_dyadic_fp32_pre_f32",
            "lsi4_h64_quant_act_tiles",
            "lsi4_splitk_reduce_epilogue",
            "lsi4_splitk_reduce_sticky_epilogue",
            "lsi4_splitk_reduce_sticky_fp32_epilogue",
            "lsi4_rdna4_funnel_plane_a_mc_f32",
            "lsi4_rdna4_funnel_int8_plane_a_mc_f32",
            "lsi4_rdna4_funnel_int8_plane_a_n1_mc_f32",
            "lsi4_exact_funnel_norm_max_mark_n1_f32",
            "lsi4_exact_funnel_mark_surv_n1_f32",
            "lsi4_rdna4_funnel_pass3_mc",
            "lsi4_rdna4_funnel_pass3_fp32_mc",
            "lsi4_rdna4_funnel_int8_pass3_mc",
            "lsi4_rdna4_funnel_int8_pass3_fp32_mc",
            "lsi4_rdna4_funnel_int8_pass3_n1_mc",
            "lsi4_rdna4_funnel_int8_pass3_n1_fp32_mc",
            "lsi4_rdna4_moe_bucket_and_slice_act",
            "lsi4_rdna4_moe_gate_up_swiglu_raw_mc",
            "lsi4_rdna4_moe_gate_up_swiglu_direct_mc",
            "lsi4_rdna4_moe_gate_up_swiglu_direct_fp32_mc",
            "lsi4_rdna4_moe_gate_up_swiglu_sparse_mc",
            "lsi4_rdna4_moe_gate_up_swiglu_spi8_mc",
            "lsi4_rdna4_moe_gate_up_swiglu_dyadic_mc",
            "lsi4_rdna4_moe_gate_up_swiglu_dyadic_fp32_mc",
            "lsi4_rdna4_moe_swiglu_slice_from_sticky",
            "lsi4_rdna4_moe_grouped_down_raw_mc",
            "lsi4_rdna4_moe_grouped_down_direct_mc",
            "lsi4_rdna4_moe_grouped_down_direct_fp32_mc",
            "lsi4_rdna4_moe_grouped_down_sparse_mc",
            "lsi4_rdna4_moe_grouped_down_spi8_mc",
            "lsi4_rdna4_moe_grouped_down_comp_mc",
            "lsi4_rdna4_moe_grouped_down_csp_mc",
            "lsi4_rdna4_moe_grouped_down_dyadic_mc",
            "lsi4_rdna4_moe_grouped_down_dyadic_fp32_mc",
            "lsi4_rdna4_moe_combine_rne",
            "lsi4_rdna4_moe_combine_fp32_rne",
            "lsi4_rdna4_dequant_raw_to_f32",
            "lsi4_rdna4_dequant_tier_to_f32",
            "lsi4_rdna4_fused_gemv_bf16",
            "lsi4_rdna4_fused_gemv_fp16",
            "lsi4_rdna4_fused_gemv_fp32",
            "lsi4_rdna4_fused_gemv_prequant_raw",
            "lsi4_rdna4_fused_gemv_prequant_int_swiz",
            "lsi4_rdna4_fused_gemv_prequant_fp8_swiz",
            "lsi4_rdna4_fused_gemv_prequant_gptq_gidx",
            "lsi4_rdna4_fused_gemv_bf16_n1",
            "lsi4_rdna4_fused_gemv_fp16_n1",
            "lsi4_rdna4_fused_gemv_fp32_n1",
            "lsi4_rdna4_fused_gemv_prequant_raw_n1",
            "lsi4_rdna4_fused_gemv_prequant_int_swiz_n1",
            "lsi4_rdna4_fused_gemv_prequant_fp8_swiz_n1",
            "lsi4_rdna4_fused_gemv_prequant_gptq_gidx_n1",
            "lsi4_rdna4_fused_gemv_bf16_dyadic_n1",
            "lsi4_rdna4_fused_gemv_fp16_dyadic_n1",
            "lsi4_rdna4_fused_gemv_bf16_dyadic",
            "lsi4_rdna4_fused_gemv_fp16_dyadic",
            "lsi4_rdna4_dyadic_bf16_mc_gemm_f32",
            "lsi4_rdna4_dyadic_bf16_mc_prefill_f32",
            "lsi4_rdna4_dyadic_fp16_mc_gemm_f32",
            "lsi4_rdna4_dyadic_fp16_mc_prefill_f32",
            "lsi4_rdna4_moe_gate_up_swiglu_bf16_mc",
            "lsi4_rdna4_moe_gate_up_swiglu_fp16_mc",
            "lsi4_rdna4_moe_grouped_down_bf16_mc",
            "lsi4_rdna4_moe_grouped_down_fp16_mc",
            "lsi4_rdna4_moe_gate_up_swiglu_fp32_n1_vdot",
            "lsi4_rdna4_moe_grouped_down_fp32_n1_vdot",
            "lsi4_rdna4_moe_gate_up_swiglu_int_n1_vdot",
            "lsi4_rdna4_moe_grouped_down_int_n1_vdot",
            "lsi4_rdna4_conv3d_im2col_b16",
            "lsi4_rdna4_conv3d_im2col_b32",
            "lsi4_rdna4_conv_nhwc_to_nchw_b16",
            "lsi4_rdna4_conv_nhwc_to_nchw_b32",
        ];
        const REMOVED_RDNA4_VALU_GEMM_SYMS: &[&str] = &[
            "lsi4_any_float_gemm_f32",
            "lsi4_any_f64_gemm_f32",
            "lsi4_any_int_fp4_gemm_f32",
            "lsi4_any_dual_int4_gemm_f32",
            "lsi4_any_t1_sparse_int4_gemm_f32",
        ];
        const REMOVED_CDNA_VALU_GEMM_SYMS: &[&str] = &[
            "lsi4_cdna_any_float_gemm_f32",
            "lsi4_cdna_any_f64_gemm_f32",
            "lsi4_cdna_any_int_fp4_gemm_f32",
            "lsi4_cdna_any_dual_int4_gemm_f32",
            "lsi4_cdna_any_t1_sparse_int4_gemm_f32",
        ];
        assert!(elf_has_func_syms(HSACO_GFX1201, REQUIRED_RDNA4_SYMS));
        assert!(elf_has_func_syms(HSACO_GFX1200, REQUIRED_RDNA4_SYMS));
        for &valu_sym in REMOVED_RDNA4_VALU_GEMM_SYMS {
            assert!(!elf_has_func_syms(HSACO_GFX1201, &[valu_sym]));
            assert!(!elf_has_func_syms(HSACO_GFX1200, &[valu_sym]));
        }
        assert!(elf_has_func_syms(HSACO_GFX942, REQUIRED_CDNA_SYMS));
        assert!(elf_has_func_syms(HSACO_GFX950, REQUIRED_CDNA_SYMS));
        for &valu_sym in REMOVED_CDNA_VALU_GEMM_SYMS {
            assert!(!elf_has_func_syms(HSACO_GFX942, &[valu_sym]));
            assert!(!elf_has_func_syms(HSACO_GFX950, &[valu_sym]));
        }
    }
}

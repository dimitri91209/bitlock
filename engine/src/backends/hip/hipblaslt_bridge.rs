// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Dynamic `libhipblaslt.so.1` Foreign Function Interface (`FFI`), Tensile algorithm heuristic
//! cache, and bounded shared scratch state (`engine/src/backends/hip/hipblaslt_bridge.rs`).
//!
//! Stage 4 of the AMD ROCm Heterogeneous-Compute Interface for Portability (`HIP`) backend pipeline:
//! dynamically loads ROCm `hipBLASLt` when present, caches `hipblasLtMatmul` descriptors, matrix
//! layouts, and Tensile heuristics keyed by `(compute_type, scale_type, ab_type, cd_type, m, n, k, ld)`,
//! and executes native float/integer general matrix multiplications (`GEMM`) with optional fused bias.
//!
//! Used by: `crate::backends::hip::kernel_launchers::HipBackend`, `crate::runtime`, and `crate::gpu_hip`.
//! Calls: `crate::backends::hip::device_buffer::HipBuffer`, `crate::backends::hip::driver_ffi::{HipApi, push_unique_path}`,
//! and `libloading::Library`.

use crate::backends::hip::device_buffer::HipBuffer;
use crate::backends::hip::driver_ffi::{
    push_rocm_lib_dir_or_file, push_unique_path, scan_proc_self_maps_and_venv_rocm,
    scan_rocm_sdk_siblings, HipApi, HipEvent,
};
use crate::backends::hip::kernel_launchers::HipBackend;
use libloading::Library;
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::Ordering;
use std::sync::{Arc, MutexGuard, OnceLock};

#[cfg(unix)]
type HipStreamIsCapturingFn = unsafe extern "C" fn(*mut c_void, *mut libc::c_int) -> libc::c_int;

/// Query `hipStreamIsCapturing(stream)` via `RTLD_DEFAULT` (cached once on Unix) so `hipBLASLt`
/// never mutates shared cached descriptors (`HIPBLASLT_MATMUL_DESC_BIAS_POINTER`) mid-`hipGraph` capture.
fn hip_stream_is_capturing(stream: *mut c_void) -> bool {
    #[cfg(unix)]
    {
        static FN: OnceLock<Option<HipStreamIsCapturingFn>> = OnceLock::new();
        let Some(f) = *FN.get_or_init(|| unsafe {
            let sym = libc::dlsym(
                libc::RTLD_DEFAULT,
                b"hipStreamIsCapturing\0".as_ptr() as *const libc::c_char,
            );
            if sym.is_null() {
                None
            } else {
                Some(std::mem::transmute::<*mut c_void, HipStreamIsCapturingFn>(
                    sym,
                ))
            }
        }) else {
            return false;
        };
        let mut status: libc::c_int = 0;
        let rc = unsafe { f(stream, &mut status) };
        rc == 0 && status != 0
    }
    #[cfg(not(unix))]
    {
        let _ = stream;
        false
    }
}

/// `hipblasStatus_t` success status code (`0`).
pub const HIPBLAS_STATUS_SUCCESS: i32 = 0;
/// `hipblasOperation_t` non-transposed matrix operation (`111`).
pub const HIPBLAS_OP_N: i32 = 111;
/// `hipblasOperation_t` transposed matrix operation (`112`).
pub const HIPBLAS_OP_T: i32 = 112;
/// `hipblasComputeType_t` IEEE-754 32-bit floating-point accumulation (`2`).
pub const HIPBLAS_COMPUTE_32F: i32 = 2;
/// `hipblasComputeType_t` 32-bit signed integer accumulation (`9`).
pub const HIPBLAS_COMPUTE_32I: i32 = 9;
/// `hipDataType` IEEE-754 32-bit single-precision float (`0`).
pub const HIP_R_32F: i32 = 0;
/// `hipDataType` IEEE-754 16-bit half-precision float (`2`).
pub const HIP_R_16F: i32 = 2;
/// `hipDataType` 8-bit signed integer (`3`).
pub const HIP_R_8I: i32 = 3;
/// `hipDataType` 32-bit signed integer (`10`).
pub const HIP_R_32I: i32 = 10;
/// `hipDataType` 16-bit brain floating-point (`BF16`, `14`).
pub const HIP_R_16BF: i32 = 14;
/// `hipDataType` 8-bit `E4M3` floating-point (`28`).
pub const HIP_R_8F_E4M3: i32 = 28;
/// `hipDataType` 8-bit `E5M2` floating-point (`29`).
pub const HIP_R_8F_E5M2: i32 = 29;
/// `hipblasLtEpilogue_t` identity epilogue (`1`).
pub const HIPBLASLT_EPILOGUE_DEFAULT: u32 = 1;
/// `hipblasLtEpilogue_t` fused bias-addition epilogue (`4`).
pub const HIPBLASLT_EPILOGUE_BIAS: u32 = 4;

const HIPBLASLT_MATMUL_DESC_TRANSA: i32 = 0;
const HIPBLASLT_MATMUL_DESC_TRANSB: i32 = 1;
const HIPBLASLT_MATMUL_DESC_EPILOGUE: i32 = 2;
const HIPBLASLT_MATMUL_DESC_BIAS_POINTER: i32 = 3;
const HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE: i32 = 4;
const HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: i32 = 1;
/// Upper bound (`80 MiB`) on the shared `hipBLASLt` Tensile workspace allocation.
const HIPBLASLT_DEFAULT_WORKSPACE_BYTES: usize = 83_886_080;

/// Opaque 24-byte `hipblasLtMatmulAlgo_t` descriptor returned by Tensile heuristic selection.
///
/// Exactness: Matches ROCm `hipblasLtMatmulAlgo_t` (`uint8_t data[16]; size_t max_workspace_bytes;`)
/// under `#[repr(C)]` on 64-bit Linux.
///
/// Used by: `HipBlasLtMatmulHeuristicResult`, `HipBlasLtCachedDescs`, and `HipBackend::hipblaslt_matmul_with_state_ex`.
/// Calls: None.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct HipBlasLtMatmulAlgo {
    pub data: [u8; 16],
    pub max_workspace_bytes: usize,
}

/// C-ABI `hipblasLtMatmulHeuristicResult_t` entry populated by `hipblasLtMatmulAlgoGetHeuristic`.
///
/// Exactness: Preserves exact `#[repr(C)]` field alignment (`algo`, `workspaceSize`, `state`,
/// `wavesCount`, `reserved[4]`) expected by `libhipblaslt.so.1`.
///
/// Used by: `HipBackend::hipblaslt_matmul_with_state_ex`.
/// Calls: None.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct HipBlasLtMatmulHeuristicResult {
    pub algo: HipBlasLtMatmulAlgo,
    pub workspace_size: usize,
    pub state: i32,
    pub waves_count: f32,
    pub reserved: [i32; 4],
}

type HipBlasLtCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;
type HipBlasLtDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type HipBlasLtMatmulDescCreateFn = unsafe extern "C" fn(*mut *mut c_void, i32, i32) -> i32;
type HipBlasLtMatmulDescDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type HipBlasLtMatmulDescSetAttrFn =
    unsafe extern "C" fn(*mut c_void, i32, *const c_void, usize) -> i32;
type HipBlasLtMatrixLayoutCreateFn =
    unsafe extern "C" fn(*mut *mut c_void, i32, u64, u64, i64) -> i32;
type HipBlasLtMatrixLayoutDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type HipBlasLtMatmulPrefCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;
type HipBlasLtMatmulPrefDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type HipBlasLtMatmulPrefSetAttrFn =
    unsafe extern "C" fn(*mut c_void, i32, *const c_void, usize) -> i32;
type HipBlasLtMatmulAlgoGetHeuristicFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    i32,
    *mut HipBlasLtMatmulHeuristicResult,
    *mut i32,
) -> i32;
type HipBlasLtMatmulFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *const c_void,
    *mut c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *const HipBlasLtMatmulAlgo,
    *mut c_void,
    usize,
    *mut c_void,
) -> i32;

/// Dynamically loaded `libhipblaslt.so.1` symbol table retained via `Arc<HipBlasLtApi>`.
///
/// Exactness: Keeps `_lib: Library` alive for the full lifetime of `HipBlasLtState` so descriptor
/// and handle destructors (`hipblasLtDestroy`) never execute against an unloaded shared library.
///
/// Used by: `HipBlasLtState` and `HipBackend::hipblaslt_matmul_with_state_ex`.
/// Calls: `libloading::Library` (`dlopen` / `dlsym`).
pub struct HipBlasLtApi {
    _lib: Library,
    create: HipBlasLtCreateFn,
    destroy: HipBlasLtDestroyFn,
    matmul_desc_create: HipBlasLtMatmulDescCreateFn,
    matmul_desc_destroy: HipBlasLtMatmulDescDestroyFn,
    matmul_desc_set_attr: HipBlasLtMatmulDescSetAttrFn,
    matrix_layout_create: HipBlasLtMatrixLayoutCreateFn,
    matrix_layout_destroy: HipBlasLtMatrixLayoutDestroyFn,
    pref_create: HipBlasLtMatmulPrefCreateFn,
    pref_destroy: HipBlasLtMatmulPrefDestroyFn,
    pref_set_attr: HipBlasLtMatmulPrefSetAttrFn,
    algo_get_heuristic: HipBlasLtMatmulAlgoGetHeuristicFn,
    matmul: HipBlasLtMatmulFn,
}

unsafe impl Send for HipBlasLtApi {}
unsafe impl Sync for HipBlasLtApi {}

#[cfg(not(target_os = "windows"))]
const HIPBLASLT_REL_LIB_NAMES: &[&str] = &[
    "libhipblaslt.so.1",
    "libhipblaslt.so",
    "lib/libhipblaslt.so.1",
    "lib/libhipblaslt.so",
    "lib64/libhipblaslt.so.1",
    "lib64/libhipblaslt.so",
];

#[cfg(target_os = "windows")]
const HIPBLASLT_REL_LIB_NAMES: &[&str] = &[
    "hipblaslt.dll",
    "bin/hipblaslt.dll",
    "lib/hipblaslt.dll",
];

impl HipBlasLtApi {
    /// Attempt to dynamically load `libhipblaslt.so.1`, returning `None` cleanly when unavailable.
    ///
    /// Used by: `HipBackend::new`.
    /// Calls: `push_rocm_lib_dir_or_file`, `scan_proc_self_maps_and_venv_rocm`,
    /// `scan_rocm_sdk_siblings`, `push_unique_path`, and `libloading`.
    pub fn load() -> Option<Arc<Self>> {
        let mut candidates: Vec<PathBuf> = Vec::new();
        for env_key in ["BITLOCK_HIPBLASLT_LIB", "LSI4_HIPBLASLT_LIB"] {
            if let Ok(val) = std::env::var(env_key) {
                push_rocm_lib_dir_or_file(
                    &mut candidates,
                    Path::new(val.trim()),
                    HIPBLASLT_REL_LIB_NAMES,
                );
            }
        }
        scan_proc_self_maps_and_venv_rocm(
            &mut candidates,
            "libhipblaslt.so",
            HIPBLASLT_REL_LIB_NAMES,
            true,
        );
        for env_key in ["ROCM_PATH", "HIP_PATH"] {
            if let Ok(val) = std::env::var(env_key) {
                let p = PathBuf::from(&val);
                push_rocm_lib_dir_or_file(&mut candidates, &p, HIPBLASLT_REL_LIB_NAMES);
                if let Some(parent) = p.parent() {
                    scan_rocm_sdk_siblings(&mut candidates, parent, HIPBLASLT_REL_LIB_NAMES);
                }
            }
        }
        #[cfg(not(target_os = "windows"))]
        let sys_cands: &[&str] = &[
            "/opt/rocm/lib/libhipblaslt.so.1",
            "/opt/rocm/lib/libhipblaslt.so",
            "/usr/lib/x86_64-linux-gnu/libhipblaslt.so.1",
            "/usr/lib/libhipblaslt.so.1",
            "/usr/lib64/libhipblaslt.so.1",
            "libhipblaslt.so.1",
            "libhipblaslt.so",
        ];
        #[cfg(target_os = "windows")]
        let sys_cands: &[&str] = &["hipblaslt.dll"];
        for sys_cand in sys_cands {
            push_unique_path(&mut candidates, PathBuf::from(sys_cand));
        }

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
            if let Ok(lib) = open_res {
                let loaded = unsafe {
                    (|| -> Option<HipBlasLtApi> {
                        let create = *lib.get::<HipBlasLtCreateFn>(b"hipblasLtCreate\0").ok()?;
                        let destroy = *lib.get::<HipBlasLtDestroyFn>(b"hipblasLtDestroy\0").ok()?;
                        let matmul_desc_create = *lib
                            .get::<HipBlasLtMatmulDescCreateFn>(b"hipblasLtMatmulDescCreate\0")
                            .ok()?;
                        let matmul_desc_destroy = *lib
                            .get::<HipBlasLtMatmulDescDestroyFn>(b"hipblasLtMatmulDescDestroy\0")
                            .ok()?;
                        let matmul_desc_set_attr = *lib
                            .get::<HipBlasLtMatmulDescSetAttrFn>(
                                b"hipblasLtMatmulDescSetAttribute\0",
                            )
                            .ok()?;
                        let matrix_layout_create = *lib
                            .get::<HipBlasLtMatrixLayoutCreateFn>(b"hipblasLtMatrixLayoutCreate\0")
                            .ok()?;
                        let matrix_layout_destroy = *lib
                            .get::<HipBlasLtMatrixLayoutDestroyFn>(
                                b"hipblasLtMatrixLayoutDestroy\0",
                            )
                            .ok()?;
                        let pref_create = *lib
                            .get::<HipBlasLtMatmulPrefCreateFn>(
                                b"hipblasLtMatmulPreferenceCreate\0",
                            )
                            .ok()?;
                        let pref_destroy = *lib
                            .get::<HipBlasLtMatmulPrefDestroyFn>(
                                b"hipblasLtMatmulPreferenceDestroy\0",
                            )
                            .ok()?;
                        let pref_set_attr = *lib
                            .get::<HipBlasLtMatmulPrefSetAttrFn>(
                                b"hipblasLtMatmulPreferenceSetAttribute\0",
                            )
                            .ok()?;
                        let algo_get_heuristic = *lib
                            .get::<HipBlasLtMatmulAlgoGetHeuristicFn>(
                                b"hipblasLtMatmulAlgoGetHeuristic\0",
                            )
                            .ok()?;
                        let matmul = *lib.get::<HipBlasLtMatmulFn>(b"hipblasLtMatmul\0").ok()?;
                        Some(HipBlasLtApi {
                            _lib: lib,
                            create,
                            destroy,
                            matmul_desc_create,
                            matmul_desc_destroy,
                            matmul_desc_set_attr,
                            matrix_layout_create,
                            matrix_layout_destroy,
                            pref_create,
                            pref_destroy,
                            pref_set_attr,
                            algo_get_heuristic,
                            matmul,
                        })
                    })()
                };
                if let Some(api) = loaded {
                    return Some(Arc::new(api));
                }
            }
        }
        None
    }
}

/// Check `BITLOCK_PURE_COMPRESSED_GEMM` / `LSI4_PURE_COMPRESSED_GEMM` environment variables to see
/// whether `hipBLASLt` unpack-assisted paths are explicitly disabled in favor of pure compressed kernels.
///
/// Used by: `HipBackend::has_hipblaslt` and `crate::runtime`.
/// Calls: `std::env::var`.
pub fn pure_compressed_gemm_enabled() -> bool {
    for k in ["BITLOCK_PURE_COMPRESSED_GEMM", "LSI4_PURE_COMPRESSED_GEMM"] {
        if let Ok(v) = std::env::var(k) {
            let t = v.trim();
            if t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("yes") {
                return true;
            }
        }
    }
    false
}

/// Lookup key uniquely identifying a `hipblasLtMatmul` problem shape, leading dimensions, data types,
/// workspace cap mode, and bias-epilogue configuration inside `HipBlasLtState::{algo_cache, desc_cache}`.
///
/// Exactness: Includes `compute_type`, `scale_type`, `ab_type`, `cd_type`, `bias_type`, `has_bias`,
/// `bias_ptr_key`, `no_workspace`, `(m, n, k)`, and `(ld_a, ld_b, ld_cd)` so incompatible layouts,
/// workspace caps, or distinct per-layer bias buffers never share or mutate a cached descriptor.
///
/// Used by: `HipBlasLtState` and `HipBackend::hipblaslt_matmul_with_state_ex_opts`.
/// Calls: Derived `Hash` / `Eq`.
#[derive(Hash, PartialEq, Eq, Clone, Copy)]
pub struct HipBlasLtAlgoKey {
    pub compute_type: i32,
    pub scale_type: i32,
    pub ab_type: i32,
    pub cd_type: i32,
    pub bias_type: i32,
    pub has_bias: bool,
    pub bias_ptr_key: usize,
    pub no_workspace: bool,
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub ld_a: i64,
    pub ld_b: i64,
    pub ld_cd: i64,
}

/// Cached `hipBLASLt` matmul descriptor, four matrix layouts (`A`, `B`, `C`, `D`), selected Tensile
/// algorithm, required workspace byte count, and most recently bound bias device pointer.
///
/// Used by: `HipBlasLtState::desc_cache` and `HipBackend::hipblaslt_matmul_with_state_ex`.
/// Calls: Destroyed cleanly in `HipBlasLtState::drop`.
#[derive(Clone, Copy)]
pub struct HipBlasLtCachedDescs {
    pub mdesc: *mut c_void,
    pub a_lay: *mut c_void,
    pub b_lay: *mut c_void,
    pub c_lay: *mut c_void,
    pub d_lay: *mut c_void,
    pub algo: HipBlasLtMatmulAlgo,
    pub algo_ws: usize,
    pub last_bias_ptr: usize,
}

unsafe impl Send for HipBlasLtCachedDescs {}

/// Mutex-guarded `hipBLASLt` context owning the library handle, bounded `80 MiB` workspace buffer,
/// shared unpack/accumulator scratch buffers, non-blocking per-stream HIP event barriers, and Tensile
/// heuristic/descriptor caches.
///
/// Lifetime & stream exactness: Guards both the shared `80 MiB` Tensile `ws_buf` (`ws_ready_event`,
/// `last_ws_stream`, `has_ws_event`) and shared unpack/epilogue scratch buffers (`scratch_ready_event`,
/// `last_stream`, `has_prev_launch`) via non-timing hardware `HipEvent` fences (`hipStreamWaitEvent` +
/// `hipEventRecord`) rather than host-blocking `hipStreamSynchronize` calls. `Drop` calls
/// `hipDeviceSynchronize` before destroying `hipBLASLt` descriptors and freeing GPU buffers.
///
/// Used by: `HipBackend` (`blaslt_state`) and `crate::runtime`.
/// Calls: `HipBuffer::alloc_raw`, `HipEvent::{new_non_timing, wait_on, record_on}`,
/// `HipBackend::{stream_wait_event, retain_uncached_arc_on_stream}`, and `HipBlasLtApi`.
pub struct HipBlasLtState {
    pub(crate) hip_api: Arc<HipApi>,
    pub api: Option<Arc<HipBlasLtApi>>,
    pub handle: *mut c_void,
    pub ws_buf: Option<HipBuffer<u8>>,
    pub shared_w_scratch: Option<HipBuffer<u8>>,
    pub shared_c_scratch: Option<HipBuffer<u8>>,
    pub last_stream: usize,
    pub has_prev_launch: bool,
    pub last_ws_stream: usize,
    pub has_ws_event: bool,
    pub(crate) ws_ready_event: Option<HipEvent>,
    pub(crate) scratch_ready_event: Option<HipEvent>,
    pub algo_cache: HashMap<HipBlasLtAlgoKey, (HipBlasLtMatmulAlgo, usize)>,
    pub desc_cache: HashMap<HipBlasLtAlgoKey, HipBlasLtCachedDescs>,
}

unsafe impl Send for HipBlasLtState {}

impl HipBlasLtState {
    /// Construct an uninitialized `HipBlasLtState` wrapping `hip_api` and optional `api`, pre-allocating
    /// lightweight non-timing `HipEvent` handles for cross-stream workspace and scratch ordering.
    ///
    /// Used by: `HipBackend::new`.
    /// Calls: `HipEvent::new_non_timing`, `HashMap::new`.
    pub(crate) fn new(hip_api: Arc<HipApi>, api: Option<Arc<HipBlasLtApi>>) -> Self {
        let ws_ready_event = HipEvent::new_non_timing(&hip_api).ok();
        let scratch_ready_event = HipEvent::new_non_timing(&hip_api).ok();
        Self {
            hip_api,
            api,
            handle: ptr::null_mut(),
            ws_buf: None,
            shared_w_scratch: None,
            shared_c_scratch: None,
            last_stream: 0,
            has_prev_launch: false,
            last_ws_stream: 0,
            has_ws_event: false,
            ws_ready_event,
            scratch_ready_event,
            algo_cache: HashMap::new(),
            desc_cache: HashMap::new(),
        }
    }

    /// Enqueue a GPU-side `hipStreamWaitEvent` barrier onto `stream` whenever shared `hipBLASLt`
    /// unpack/accumulator scratch buffers switch from a previous HIP stream to a different HIP stream,
    /// preventing cross-stream data races with zero host-thread blocking.
    ///
    /// Used by: `crate::runtime` (`try_exec_hipblaslt_linear`, `NativeFloatHipBlasLt`).
    /// Calls: `HipBackend::stream_wait_event`, `HipBackend::stream_synchronize`, `HipBackend::device_synchronize`.
    pub fn ensure_stream_order(&mut self, hip: &HipBackend, stream: *mut c_void) -> Result<(), String> {
        let cur = stream as usize;
        if self.has_prev_launch && self.last_stream != cur {
            if let Some(ref ev) = self.scratch_ready_event {
                hip.stream_wait_event(stream, ev)?;
            } else if self.last_stream != 0 {
                hip.stream_synchronize(self.last_stream as *mut c_void)?;
            } else {
                hip.device_synchronize()?;
            }
            self.has_prev_launch = false;
        }
        self.last_stream = cur;
        Ok(())
    }

    /// Record the non-timing `scratch_ready_event` fence onto `stream` after all kernels reading or
    /// writing `shared_w_scratch` / `shared_c_scratch` on `stream` have been enqueued.
    ///
    /// Used by: `crate::runtime` (`try_exec_hipblaslt_linear`, `NativeFloatHipBlasLt`).
    /// Calls: `HipEvent::record_on`.
    pub(crate) fn record_stream_order(&mut self, stream: *mut c_void) -> Result<(), String> {
        if let Some(ref ev) = self.scratch_ready_event {
            ev.record_on(stream)?;
        }
        self.last_stream = stream as usize;
        self.has_prev_launch = true;
        Ok(())
    }

    /// Enqueue `ws_ready_event.wait_on(stream)` before `hipblasLtMatmul` whenever `algo_ws > 0` and
    /// the shared `ws_buf` workspace was previously used by a different HIP stream.
    ///
    /// Used by: `HipBackend::hipblaslt_matmul_with_state_ex`.
    /// Calls: `HipEvent::wait_on`.
    #[inline]
    pub(crate) fn before_ws_matmul(
        &mut self,
        algo_ws: usize,
        ws_ptr: *mut c_void,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if algo_ws > 0 && !ws_ptr.is_null() && self.has_ws_event && self.last_ws_stream != stream as usize {
            if let Some(ref ev) = self.ws_ready_event {
                ev.wait_on(stream)?;
            }
        }
        Ok(())
    }

    /// Record `ws_ready_event.record_on(stream)` immediately after `hipblasLtMatmul` whenever `algo_ws > 0`
    /// so any subsequent HIP stream waits on the GPU command processor before reusing `ws_buf`.
    ///
    /// Used by: `HipBackend::hipblaslt_matmul_with_state_ex`.
    /// Calls: `HipEvent::record_on`.
    #[inline]
    pub(crate) fn after_ws_matmul(
        &mut self,
        algo_ws: usize,
        ws_ptr: *mut c_void,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if algo_ws > 0 && !ws_ptr.is_null() {
            if let Some(ref ev) = self.ws_ready_event {
                ev.record_on(stream)?;
                self.last_ws_stream = stream as usize;
                self.has_ws_event = true;
            }
        }
        Ok(())
    }

    /// Ensure shared unpacked-weight scratch (`shared_w_scratch`) is at least `bytes.max(64)` bytes,
    /// retaining any replaced smaller allocation on `stream`'s keepalive ring until prior GPU work retires.
    ///
    /// Used by: `crate::runtime`.
    /// Calls: `HipBackend::retain_uncached_arc_on_stream`, `HipBuffer::alloc_raw`.
    pub(crate) fn ensure_weight_scratch(
        &mut self,
        hip: &HipBackend,
        stream: *mut c_void,
        bytes: usize,
    ) -> Result<*mut c_void, String> {
        let need = bytes.max(64);
        match self.shared_w_scratch {
            Some(ref mut b) if b.byte_len() >= need => Ok(b.as_raw_ptr()),
            _ => {
                if let Some(old) = self.shared_w_scratch.take() {
                    hip.retain_uncached_arc_on_stream(stream, Arc::new(old));
                }
                let b = HipBuffer::<u8>::alloc_raw(&self.hip_api, need)?;
                let p = b.as_raw_ptr();
                self.shared_w_scratch = Some(b);
                Ok(p)
            }
        }
    }

    /// Ensure shared intermediate output scratch (`shared_c_scratch`) is at least `bytes.max(64)` bytes,
    /// retaining any replaced smaller allocation on `stream`'s keepalive ring until prior GPU work retires.
    ///
    /// Used by: `crate::runtime`.
    /// Calls: `HipBackend::retain_uncached_arc_on_stream`, `HipBuffer::alloc_raw`.
    pub(crate) fn ensure_output_scratch(
        &mut self,
        hip: &HipBackend,
        stream: *mut c_void,
        bytes: usize,
    ) -> Result<*mut c_void, String> {
        let need = bytes.max(64);
        match self.shared_c_scratch {
            Some(ref mut b) if b.byte_len() >= need => Ok(b.as_raw_ptr()),
            _ => {
                if let Some(old) = self.shared_c_scratch.take() {
                    hip.retain_uncached_arc_on_stream(stream, Arc::new(old));
                }
                let b = HipBuffer::<u8>::alloc_raw(&self.hip_api, need)?;
                let p = b.as_raw_ptr();
                self.shared_c_scratch = Some(b);
                Ok(p)
            }
        }
    }
}

impl Drop for HipBlasLtState {
    /// Synchronize the HIP device when live `hipBLASLt` workspace/scratch buffers exist, then destroy
    /// all cached matrix-layout and matmul descriptors and the `hipblasLtHandle_t`.
    ///
    /// Used by: Rust `Drop` glue when `HipBackend` tears down `blaslt_state`.
    /// Calls: `HipApi::device_synchronize`, `HipBlasLtApi::matrix_layout_destroy`,
    /// `HipBlasLtApi::matmul_desc_destroy`, and `HipBlasLtApi::destroy`.
    fn drop(&mut self) {
        let has_live_gpu_state = !self.handle.is_null()
            || self.ws_buf.is_some()
            || self.shared_w_scratch.is_some()
            || self.shared_c_scratch.is_some();
        if has_live_gpu_state {
            unsafe {
                let _ = (self.hip_api.device_synchronize)();
            }
        }
        if let Some(ref api) = self.api {
            for (_, entry) in self.desc_cache.drain() {
                unsafe {
                    if !entry.d_lay.is_null() {
                        let _ = (api.matrix_layout_destroy)(entry.d_lay);
                    }
                    if !entry.c_lay.is_null() {
                        let _ = (api.matrix_layout_destroy)(entry.c_lay);
                    }
                    if !entry.b_lay.is_null() {
                        let _ = (api.matrix_layout_destroy)(entry.b_lay);
                    }
                    if !entry.a_lay.is_null() {
                        let _ = (api.matrix_layout_destroy)(entry.a_lay);
                    }
                    if !entry.mdesc.is_null() {
                        let _ = (api.matmul_desc_destroy)(entry.mdesc);
                    }
                }
            }
            if !self.handle.is_null() {
                unsafe {
                    let _ = (api.destroy)(self.handle);
                }
                self.handle = ptr::null_mut();
            }
        }
    }
}

impl HipBackend {
    /// Return `true` when `libhipblaslt.so.1` was resolved and `pure_compressed_gemm_enabled()` is false.
    ///
    /// Used by: `crate::runtime`.
    /// Calls: `pure_compressed_gemm_enabled`.
    pub fn has_hipblaslt(&self) -> bool {
        if pure_compressed_gemm_enabled() {
            return false;
        }
        self.blaslt_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .api
            .is_some()
    }

    /// Acquire the `MutexGuard` over `HipBlasLtState`.
    ///
    /// Used by: `crate::runtime`.
    /// Calls: `Mutex::lock`.
    pub fn blaslt_lock(&self) -> MutexGuard<'_, HipBlasLtState> {
        self.blaslt_state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Execute row-major `Y[N, M_tile] = X[N, K] * W_tile[M_tile, K]^T (+ bias)` via `hipblasLtMatmul`
    /// with 32-bit float accumulation (`HIPBLAS_COMPUTE_32F`) and unit scale `alpha = 1.0`.
    ///
    /// Exactness: Uses column-major transpose equivalence (`D^T = (W^T * X)^T = X^T * W` ->
    /// `A = W_tile` `[K, M_tile]` `OP_T`, `B = X` `[K, N]` `OP_N`, `C = D = Y_sub` `[M_tile, N]` with
    /// leading dimension `ld_cd`) so zero matrix transposes or copies occur in memory.
    ///
    /// Used by: `crate::runtime`.
    /// Calls: `Self::hipblaslt_matmul_with_state_ex`.
    #[allow(clippy::too_many_arguments)]
    pub fn hipblaslt_matmul_with_state(
        &self,
        st: &mut HipBlasLtState,
        w_tile_dev: *const c_void,
        x_dev: *const c_void,
        y_sub_dev: *mut c_void,
        bias_sub_dev: *const c_void,
        m_tile: usize,
        n: usize,
        k: usize,
        ld_cd: usize,
        ab_type: i32,
        cd_type: i32,
        bias_type: i32,
        vram_budget_bytes: u64,
        stream: *mut c_void,
    ) -> Result<bool, String> {
        self.hipblaslt_matmul_with_state_ex(
            st,
            w_tile_dev,
            x_dev,
            y_sub_dev,
            bias_sub_dev,
            m_tile,
            n,
            k,
            ld_cd,
            HIPBLAS_COMPUTE_32F,
            HIP_R_32F,
            ab_type,
            cd_type,
            bias_type,
            1.0,
            vram_budget_bytes,
            stream,
        )
    }

    /// Same as `hipblaslt_matmul_with_state` with an optional `max_ws_override` (e.g. `Some(0)`
    /// to disable Tensile Split-K workspace heuristics for deterministic `N <= 4` decode while
    /// keeping direct `cd_type` + fused `HIPBLASLT_EPILOGUE_BIAS` and zero double-rounding).
    ///
    /// Used by: `crate::runtime::model_runner` (`HipLinearOp::NativeRawDense`).
    /// Calls: `Self::hipblaslt_matmul_with_state_ex_opts`.
    #[allow(clippy::too_many_arguments)]
    pub fn hipblaslt_matmul_with_state_ws_cap(
        &self,
        st: &mut HipBlasLtState,
        w_tile_dev: *const c_void,
        x_dev: *const c_void,
        y_sub_dev: *mut c_void,
        bias_sub_dev: *const c_void,
        m_tile: usize,
        n: usize,
        k: usize,
        ld_cd: usize,
        ab_type: i32,
        cd_type: i32,
        bias_type: i32,
        vram_budget_bytes: u64,
        max_ws_override: Option<usize>,
        stream: *mut c_void,
    ) -> Result<bool, String> {
        self.hipblaslt_matmul_with_state_ex_opts(
            st,
            w_tile_dev,
            x_dev,
            y_sub_dev,
            bias_sub_dev,
            m_tile,
            n,
            k,
            ld_cd,
            HIPBLAS_COMPUTE_32F,
            HIP_R_32F,
            ab_type,
            cd_type,
            bias_type,
            1.0,
            vram_budget_bytes,
            max_ws_override,
            stream,
        )
    }

    /// Execute row-major `Y[N, M_tile] = alpha * (X[N, K] * W_tile[M_tile, K]^T) (+ bias)` via
    /// `hipblasLtMatmul` with explicit `compute_type`, `scale_type`, and scalar multiplier `alpha`.
    ///
    /// Returns `Ok(true)` if `hipblasLtMatmul` launched cleanly, or `Ok(false)` when no Tensile
    /// heuristic fits within the workspace budget so the caller can fall back to embedded kernels.
    ///
    /// Used by: `Self::hipblaslt_matmul_with_state` and `crate::runtime`.
    /// Calls: `Self::hipblaslt_matmul_with_state_ex_opts`.
    #[allow(clippy::too_many_arguments)]
    pub fn hipblaslt_matmul_with_state_ex(
        &self,
        st: &mut HipBlasLtState,
        w_tile_dev: *const c_void,
        x_dev: *const c_void,
        y_sub_dev: *mut c_void,
        bias_sub_dev: *const c_void,
        m_tile: usize,
        n: usize,
        k: usize,
        ld_cd: usize,
        compute_type: i32,
        scale_type: i32,
        ab_type: i32,
        cd_type: i32,
        bias_type: i32,
        alpha: f32,
        vram_budget_bytes: u64,
        stream: *mut c_void,
    ) -> Result<bool, String> {
        self.hipblaslt_matmul_with_state_ex_opts(
            st,
            w_tile_dev,
            x_dev,
            y_sub_dev,
            bias_sub_dev,
            m_tile,
            n,
            k,
            ld_cd,
            compute_type,
            scale_type,
            ab_type,
            cd_type,
            bias_type,
            alpha,
            vram_budget_bytes,
            None,
            stream,
        )
    }

    /// Internal `hipblasLtMatmul` implementation with optional `max_ws_override` workspace cap.
    ///
    /// Used by: `Self::hipblaslt_matmul_with_state_ex` and `Self::hipblaslt_matmul_with_state_ws_cap`.
    /// Calls: `HipBlasLtApi` FFI functions and `HipBuffer::alloc_raw`.
    #[allow(clippy::too_many_arguments)]
    pub fn hipblaslt_matmul_with_state_ex_opts(
        &self,
        st: &mut HipBlasLtState,
        w_tile_dev: *const c_void,
        x_dev: *const c_void,
        y_sub_dev: *mut c_void,
        bias_sub_dev: *const c_void,
        m_tile: usize,
        n: usize,
        k: usize,
        ld_cd: usize,
        compute_type: i32,
        scale_type: i32,
        ab_type: i32,
        cd_type: i32,
        bias_type: i32,
        alpha: f32,
        vram_budget_bytes: u64,
        max_ws_override: Option<usize>,
        stream: *mut c_void,
    ) -> Result<bool, String> {
        if scale_type == HIP_R_32I && (alpha - 1.0).abs() > 0.0 {
            return Ok(false);
        }
        let Some(api) = st.api.as_ref().cloned() else {
            return Ok(false);
        };
        if m_tile == 0 || n == 0 || k == 0 {
            return Ok(true);
        }
        let capturing = hip_stream_is_capturing(stream);
        if st.handle.is_null() {
            if capturing {
                return Err(
                    "hipBLASLt handle uninitialized during hipGraph stream capture — pre-warm before hipStreamBeginCapture"
                        .to_string(),
                );
            }
            let mut h: *mut c_void = ptr::null_mut();
            let rc = unsafe { (api.create)(&mut h) };
            if rc != HIPBLAS_STATUS_SUCCESS || h.is_null() {
                return Ok(false);
            }
            st.handle = h;
        }
        let no_workspace = max_ws_override == Some(0);
        let (ws_ptr, ws_bytes) = if no_workspace {
            (ptr::null_mut(), 0usize)
        } else {
            let ws_cap = (vram_budget_bytes / 4)
                .min(HIPBLASLT_DEFAULT_WORKSPACE_BYTES as u64)
                .max(4 * 1024 * 1024) as usize;
            if st.ws_buf.is_none() {
                if capturing {
                    return Err(
                        "hipBLASLt workspace unallocated during hipGraph stream capture — pre-warm before hipStreamBeginCapture"
                            .to_string(),
                    );
                }
                if let Ok(b) = HipBuffer::<u8>::alloc_raw(&self.api, ws_cap) {
                    st.ws_buf = Some(b);
                }
            }
            match st.ws_buf {
                Some(ref b) => {
                    let cap = max_ws_override.map(|v| v.min(b.byte_len())).unwrap_or(b.byte_len());
                    (if cap > 0 { b.as_raw_ptr() } else { ptr::null_mut() }, cap)
                }
                None => (ptr::null_mut(), 0usize),
            }
        };

        let has_bias = !bias_sub_dev.is_null();
        let bias_ptr_key = if has_bias { bias_sub_dev as usize } else { 0 };
        let key = HipBlasLtAlgoKey {
            compute_type,
            scale_type,
            ab_type,
            cd_type,
            bias_type: if has_bias { bias_type } else { -1 },
            has_bias,
            bias_ptr_key,
            no_workspace,
            m: m_tile as u64,
            n: n as u64,
            k: k as u64,
            ld_a: k as i64,
            ld_b: k as i64,
            ld_cd: ld_cd as i64,
        };

        let alpha_i32: i32 = 1;
        let beta_i32: i32 = 0;
        let alpha_f32: f32 = alpha;
        let beta_f32: f32 = 0.0;
        let (alpha_ptr, beta_ptr): (*const c_void, *const c_void) = if scale_type == HIP_R_32I {
            (
                &alpha_i32 as *const i32 as *const c_void,
                &beta_i32 as *const i32 as *const c_void,
            )
        } else {
            (
                &alpha_f32 as *const f32 as *const c_void,
                &beta_f32 as *const f32 as *const c_void,
            )
        };

        if let Some(cached) = st.desc_cache.get(&key).cloned() {
            if cached.algo_ws > ws_bytes {
                if capturing {
                    return Err(format!(
                        "hipBLASLt cached workspace ({}) exceeds cap ({}) during hipGraph stream capture (m={}, n={}, k={})",
                        cached.algo_ws, ws_bytes, m_tile, n, k
                    ));
                }
                return Ok(false);
            }
            if has_bias && cached.last_bias_ptr != bias_sub_dev as usize {
                if capturing {
                    return Err(format!(
                        "hipBLASLt bias pointer mismatch ({:#x} vs cached {:#x}) during hipGraph stream capture (m={}, n={}, k={})",
                        bias_sub_dev as usize, cached.last_bias_ptr, m_tile, n, k
                    ));
                }
                let rc_b = unsafe {
                    (api.matmul_desc_set_attr)(
                        cached.mdesc,
                        HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
                        &bias_sub_dev as *const *const c_void as *const c_void,
                        std::mem::size_of::<*const c_void>(),
                    )
                };
                if rc_b != HIPBLAS_STATUS_SUCCESS {
                    return Ok(false);
                }
                if let Some(c_mut) = st.desc_cache.get_mut(&key) {
                    c_mut.last_bias_ptr = bias_sub_dev as usize;
                }
            }
            if !capturing {
                st.before_ws_matmul(cached.algo_ws, ws_ptr, stream)?;
            } else if cached.algo_ws > 0
                && !ws_ptr.is_null()
                && st.has_ws_event
                && st.last_ws_stream != stream as usize
            {
                return Err(
                    "hipBLASLt cross-stream workspace dependency inside hipGraph stream capture"
                        .to_string(),
                );
            }
            self.telemetry_hipblaslt_float_launches
                .fetch_add(1, Ordering::Relaxed);
            let rc_mm = unsafe {
                (api.matmul)(
                    st.handle,
                    cached.mdesc,
                    alpha_ptr,
                    w_tile_dev,
                    cached.a_lay,
                    x_dev,
                    cached.b_lay,
                    beta_ptr,
                    y_sub_dev as *const c_void,
                    cached.c_lay,
                    y_sub_dev,
                    cached.d_lay,
                    &cached.algo,
                    if cached.algo_ws > 0 { ws_ptr } else { ptr::null_mut() },
                    cached.algo_ws,
                    stream,
                )
            };
            if rc_mm == HIPBLAS_STATUS_SUCCESS {
                if !capturing {
                    st.after_ws_matmul(cached.algo_ws, ws_ptr, stream)?;
                }
                return Ok(true);
            }
            if capturing {
                return Err(format!(
                    "hipblasLtMatmul failed during hipGraph stream capture (rc={}, m={}, n={}, k={}, cd_type={}, has_bias={}, no_workspace={})",
                    rc_mm, m_tile, n, k, cd_type, has_bias, no_workspace
                ));
            }
            return Ok(false);
        }

        if capturing {
            return Err(format!(
                "hipBLASLt descriptor cache miss during hipGraph stream capture (m={}, n={}, k={}, ab_type={}, cd_type={}, bias_type={}, has_bias={}, bias_ptr={:#x}, no_workspace={}) — pre-warm before hipStreamBeginCapture",
                m_tile, n, k, ab_type, cd_type, key.bias_type, has_bias, bias_ptr_key, no_workspace
            ));
        }

        let mut mdesc: *mut c_void = ptr::null_mut();
        let mut a_lay: *mut c_void = ptr::null_mut();
        let mut b_lay: *mut c_void = ptr::null_mut();
        let mut c_lay: *mut c_void = ptr::null_mut();
        let mut d_lay: *mut c_void = ptr::null_mut();
        let mut pref: *mut c_void = ptr::null_mut();

        struct LtCleanup<'a> {
            api: &'a HipBlasLtApi,
            mdesc: *mut c_void,
            a_lay: *mut c_void,
            b_lay: *mut c_void,
            c_lay: *mut c_void,
            d_lay: *mut c_void,
            pref: *mut c_void,
        }
        impl<'a> Drop for LtCleanup<'a> {
            /// Destroy uncached `hipBLASLt` preference, matrix-layout, and matmul descriptors on early exit or scope end.
            ///
            /// Used by: Rust `Drop` glue inside `HipBackend::hipblaslt_matmul_with_state_ex`.
            /// Calls: `HipBlasLtApi::{pref_destroy, matrix_layout_destroy, matmul_desc_destroy}`.
            fn drop(&mut self) {
                unsafe {
                    if !self.pref.is_null() {
                        let _ = (self.api.pref_destroy)(self.pref);
                    }
                    if !self.d_lay.is_null() {
                        let _ = (self.api.matrix_layout_destroy)(self.d_lay);
                    }
                    if !self.c_lay.is_null() {
                        let _ = (self.api.matrix_layout_destroy)(self.c_lay);
                    }
                    if !self.b_lay.is_null() {
                        let _ = (self.api.matrix_layout_destroy)(self.b_lay);
                    }
                    if !self.a_lay.is_null() {
                        let _ = (self.api.matrix_layout_destroy)(self.a_lay);
                    }
                    if !self.mdesc.is_null() {
                        let _ = (self.api.matmul_desc_destroy)(self.mdesc);
                    }
                }
            }
        }

        let rc_md = unsafe { (api.matmul_desc_create)(&mut mdesc, compute_type, scale_type) };
        let mut guard = LtCleanup {
            api: &api,
            mdesc,
            a_lay: ptr::null_mut(),
            b_lay: ptr::null_mut(),
            c_lay: ptr::null_mut(),
            d_lay: ptr::null_mut(),
            pref: ptr::null_mut(),
        };
        if rc_md != HIPBLAS_STATUS_SUCCESS || mdesc.is_null() {
            return Ok(false);
        }

        let op_t: i32 = HIPBLAS_OP_T;
        let op_n: i32 = HIPBLAS_OP_N;
        let epi: u32 = if has_bias {
            HIPBLASLT_EPILOGUE_BIAS
        } else {
            HIPBLASLT_EPILOGUE_DEFAULT
        };
        unsafe {
            if (api.matmul_desc_set_attr)(
                mdesc,
                HIPBLASLT_MATMUL_DESC_TRANSA,
                &op_t as *const i32 as *const c_void,
                std::mem::size_of::<i32>(),
            ) != HIPBLAS_STATUS_SUCCESS
            {
                return Ok(false);
            }
            if (api.matmul_desc_set_attr)(
                mdesc,
                HIPBLASLT_MATMUL_DESC_TRANSB,
                &op_n as *const i32 as *const c_void,
                std::mem::size_of::<i32>(),
            ) != HIPBLAS_STATUS_SUCCESS
            {
                return Ok(false);
            }
            if (api.matmul_desc_set_attr)(
                mdesc,
                HIPBLASLT_MATMUL_DESC_EPILOGUE,
                &epi as *const u32 as *const c_void,
                std::mem::size_of::<u32>(),
            ) != HIPBLAS_STATUS_SUCCESS
            {
                return Ok(false);
            }
            if has_bias {
                if (api.matmul_desc_set_attr)(
                    mdesc,
                    HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                    &bias_type as *const i32 as *const c_void,
                    std::mem::size_of::<i32>(),
                ) != HIPBLAS_STATUS_SUCCESS
                {
                    return Ok(false);
                }
                if (api.matmul_desc_set_attr)(
                    mdesc,
                    HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
                    &bias_sub_dev as *const *const c_void as *const c_void,
                    std::mem::size_of::<*const c_void>(),
                ) != HIPBLAS_STATUS_SUCCESS
                {
                    return Ok(false);
                }
            }

            if (api.matrix_layout_create)(&mut a_lay, ab_type, k as u64, m_tile as u64, k as i64)
                != HIPBLAS_STATUS_SUCCESS
            {
                return Ok(false);
            }
            guard.a_lay = a_lay;
            if (api.matrix_layout_create)(&mut b_lay, ab_type, k as u64, n as u64, k as i64)
                != HIPBLAS_STATUS_SUCCESS
            {
                return Ok(false);
            }
            guard.b_lay = b_lay;
            if (api.matrix_layout_create)(
                &mut c_lay,
                cd_type,
                m_tile as u64,
                n as u64,
                ld_cd as i64,
            ) != HIPBLAS_STATUS_SUCCESS
            {
                return Ok(false);
            }
            guard.c_lay = c_lay;
            if (api.matrix_layout_create)(
                &mut d_lay,
                cd_type,
                m_tile as u64,
                n as u64,
                ld_cd as i64,
            ) != HIPBLAS_STATUS_SUCCESS
            {
                return Ok(false);
            }
            guard.d_lay = d_lay;
        }

        let algo_pair = if let Some(&cached) = st.algo_cache.get(&key) {
            Some(cached)
        } else {
            unsafe {
                if (api.pref_create)(&mut pref) != HIPBLAS_STATUS_SUCCESS || pref.is_null() {
                    return Ok(false);
                }
                guard.pref = pref;
                let max_ws_u64 = ws_bytes as u64;
                if (api.pref_set_attr)(
                    pref,
                    HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    &max_ws_u64 as *const u64 as *const c_void,
                    std::mem::size_of::<u64>(),
                ) != HIPBLAS_STATUS_SUCCESS
                {
                    return Ok(false);
                }
                let mut heur = [HipBlasLtMatmulHeuristicResult::default(); 4];
                let mut ret_cnt: i32 = 0;
                let rc_h = (api.algo_get_heuristic)(
                    st.handle,
                    mdesc,
                    a_lay,
                    b_lay,
                    c_lay,
                    d_lay,
                    pref,
                    4,
                    heur.as_mut_ptr(),
                    &mut ret_cnt,
                );
                if rc_h != HIPBLAS_STATUS_SUCCESS || ret_cnt <= 0 {
                    None
                } else {
                    let mut chosen = None;
                    for item in heur.iter().take((ret_cnt as usize).min(4)) {
                        if item.state == HIPBLAS_STATUS_SUCCESS && item.workspace_size <= ws_bytes {
                            chosen = Some((item.algo, item.workspace_size));
                            break;
                        }
                    }
                    if let Some(pair) = chosen {
                        if st.algo_cache.len() < 16384 {
                            st.algo_cache.insert(key, pair);
                        }
                    }
                    chosen
                }
            }
        };

        let Some((algo, algo_ws)) = algo_pair else {
            return Ok(false);
        };

        st.before_ws_matmul(algo_ws, ws_ptr, stream)?;
        self.telemetry_hipblaslt_float_launches
            .fetch_add(1, Ordering::Relaxed);
        let rc_mm = unsafe {
            (api.matmul)(
                st.handle,
                mdesc,
                alpha_ptr,
                w_tile_dev,
                a_lay,
                x_dev,
                b_lay,
                beta_ptr,
                y_sub_dev as *const c_void,
                c_lay,
                y_sub_dev,
                d_lay,
                &algo,
                if algo_ws > 0 { ws_ptr } else { ptr::null_mut() },
                algo_ws,
                stream,
            )
        };
        if rc_mm == HIPBLAS_STATUS_SUCCESS {
            st.after_ws_matmul(algo_ws, ws_ptr, stream)?;
        }
        if rc_mm == HIPBLAS_STATUS_SUCCESS && st.desc_cache.len() < 16384 {
            guard.mdesc = ptr::null_mut();
            guard.a_lay = ptr::null_mut();
            guard.b_lay = ptr::null_mut();
            guard.c_lay = ptr::null_mut();
            guard.d_lay = ptr::null_mut();
            st.desc_cache.insert(
                key,
                HipBlasLtCachedDescs {
                    mdesc,
                    a_lay,
                    b_lay,
                    c_lay,
                    d_lay,
                    algo,
                    algo_ws,
                    last_bias_ptr: bias_sub_dev as usize,
                },
            );
        }
        Ok(rc_mm == HIPBLAS_STATUS_SUCCESS)
    }
}

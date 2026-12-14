// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Persistent typed Video Random-Access Memory (`VRAM`) buffers (`HipBuffer<T>`) and uploaded GPU
//! weight handles (`engine/src/backends/hip/device_buffer.rs`).
//!
//! Stage 2 of the AMD ROCm Heterogeneous-Compute Interface for Portability (`HIP`) backend pipeline:
//! provides `RAII`-managed device allocations (`hipMalloc` / `hipFree`), synchronous Host-to-Device
//! (`H2D`) and Device-to-Host (`D2H`) transfers, capacity-reusing scratch growth, and persistent
//! weight-buffer structs implementing `crate::backends::traits::GpuWeightHandle`.
//!
//! Used by: `crate::backends::hip::{stream_workspace, hipblaslt_bridge, kernel_launchers}`,
//! `crate::runtime`, `crate::verification`, and `crate::gpu_hip`.
//! Calls: `crate::backends::hip::driver_ffi::{HipApi, HIP_MEMCPY_DEVICE_TO_HOST, HIP_MEMCPY_HOST_TO_DEVICE}`
//! and `crate::backends::traits::GpuWeightHandle`.

use crate::backends::hip::driver_ffi::{
    HipApi, HIP_MEMCPY_DEVICE_TO_HOST, HIP_MEMCPY_HOST_TO_DEVICE,
};
use crate::backends::traits::GpuWeightHandle;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr;
use std::sync::Arc;
use std::time::Instant;

/// Persistent typed Video Random-Access Memory (`VRAM`) buffer allocated via `hipMalloc`, reusable
/// across repeated launches, and automatically released via `hipFree` on `Drop`.
///
/// Exactness: Enforces a minimum 4-byte physical allocation (`cap_bytes = logical_bytes.max(4)`) so
/// zero-length placeholder buffers still carry a valid non-null device pointer while `len()` and
/// `byte_len()` track the exact logical element and byte counts.
///
/// Used by: `HipWorkspace`, `HipStreamExecWorkspace`, `HipBlasLtState`, `HipBackend`, and `crate::runtime`.
/// Calls: `HipApi` (`malloc`, `free`, `memcpy`).
pub struct HipBuffer<T: Copy> {
    pub(crate) api: Arc<HipApi>,
    pub(crate) ptr: *mut c_void,
    len: usize,
    logical_bytes: usize,
    cap_bytes: usize,
    owns_alloc: bool,
    _keep_owner: Option<Arc<HipBuffer<u8>>>,
    _marker: PhantomData<T>,
}

unsafe impl<T: Copy + Send> Send for HipBuffer<T> {}
unsafe impl<T: Copy + Sync> Sync for HipBuffer<T> {}

impl<T: Copy> HipBuffer<T> {
    /// Allocate an uninitialized device buffer of `len` elements directly from `api`.
    ///
    /// Used by: `Self::alloc`, `Self::upload_raw`, `HipWorkspace`, `HipStreamExecWorkspace`, and `HipBlasLtState`.
    /// Calls: `HipApi::malloc`.
    pub(crate) fn alloc_raw(api: &Arc<HipApi>, len: usize) -> Result<Self, String> {
        let logical_bytes = len * std::mem::size_of::<T>();
        let cap_bytes = logical_bytes.max(4);
        let mut dptr: *mut c_void = ptr::null_mut();
        let rc = unsafe { (api.malloc)(&mut dptr, cap_bytes) };
        if rc != 0 || dptr.is_null() {
            return Err(format!("hipMalloc({} B) failed with code {}", cap_bytes, rc));
        }
        api.malloc_calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Self {
            api: Arc::clone(api),
            ptr: dptr,
            len,
            logical_bytes,
            cap_bytes,
            owns_alloc: true,
            _keep_owner: None,
            _marker: PhantomData,
        })
    }

    /// Wrap an existing device address `dev_ptr` (`len` elements) without calling `hipMalloc` or `hipFree`
    /// on drop, optionally retaining an `Arc<HipBuffer<u8>>` backing allocation.
    ///
    /// Used by: `Lsi4Runtime::try_bind_v3_hip_plan_from_exec_meta` and `HipBuffer::upload_into_slab`.
    /// Calls: `Arc::clone`.
    pub(crate) fn non_owning_view(
        api: &Arc<HipApi>,
        dev_ptr: *mut c_void,
        len: usize,
        keep_owner: Option<Arc<HipBuffer<u8>>>,
    ) -> Self {
        let logical_bytes = len * std::mem::size_of::<T>();
        Self {
            api: Arc::clone(api),
            ptr: dev_ptr,
            len,
            logical_bytes,
            cap_bytes: logical_bytes,
            owns_alloc: false,
            _keep_owner: keep_owner,
            _marker: PhantomData,
        }
    }

    /// Sub-allocate and upload `slice` at `byte_offset` inside an existing `Arc<HipBuffer<u8>>` slab
    /// without invoking `hipMalloc`.
    ///
    /// Used by: `Lsi4Runtime::upload_plan_slice_from_slab`.
    /// Calls: `HipApi::memcpy`, `HipBuffer::non_owning_view`, and `Arc::clone`.
    pub(crate) fn upload_into_slab(
        slab: &Arc<HipBuffer<u8>>,
        byte_offset: usize,
        slice: &[T],
    ) -> Result<Self, String> {
        let needed_bytes = slice.len() * std::mem::size_of::<T>();
        let end = byte_offset
            .checked_add(needed_bytes)
            .ok_or("slab suballocation byte overflow")?;
        if end > slab.cap_bytes {
            return Err("slab suballocation exceeds slab capacity".to_string());
        }
        let dst = unsafe { slab.ptr.byte_add(byte_offset) };
        if needed_bytes > 0 {
            let rc = unsafe {
                (slab.api.memcpy)(
                    dst,
                    slice.as_ptr() as *const c_void,
                    needed_bytes,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                )
            };
            if rc != 0 {
                return Err(format!("hipMemcpy slab H2D failed with code {}", rc));
            }
        }
        Ok(Self {
            api: Arc::clone(&slab.api),
            ptr: dst,
            len: slice.len(),
            logical_bytes: needed_bytes,
            cap_bytes: needed_bytes,
            owns_alloc: false,
            _keep_owner: Some(Arc::clone(slab)),
            _marker: PhantomData,
        })
    }

    /// Allocate a device buffer and copy `slice` from host to device, returning `(buffer, h2d_ms)`.
    ///
    /// Used by: `Self::upload`, `HipWorkspace`, and `HipBackend` weight/dequantization uploaders.
    /// Calls: `Self::alloc_raw` and `Self::update_from_slice`.
    pub(crate) fn upload_raw(api: &Arc<HipApi>, slice: &[T]) -> Result<(Self, f64), String> {
        let mut buf = Self::alloc_raw(api, slice.len())?;
        let h2d_ms = buf.update_from_slice(slice)?;
        Ok((buf, h2d_ms))
    }

    /// Allocate an uninitialized (zero-length-safe) persistent VRAM buffer of `len` elements.
    ///
    /// Used by: `HipBackend::alloc_bytes` and `crate::runtime`.
    /// Calls: `Self::alloc_raw`.
    pub fn alloc(
        backend: &crate::backends::hip::kernel_launchers::HipBackend,
        len: usize,
    ) -> Result<Self, String> {
        Self::alloc_raw(&backend.api, len)
    }

    /// Allocate a persistent VRAM buffer and upload `slice` via Host-to-Device (`H2D`) Direct Memory
    /// Access (`DMA`), returning `(buffer, h2d_ms)`.
    ///
    /// Used by: `HipBackend::upload_bytes` and `crate::runtime`.
    /// Calls: `Self::upload_raw`.
    pub fn upload(
        backend: &crate::backends::hip::kernel_launchers::HipBackend,
        slice: &[T],
    ) -> Result<(Self, f64), String> {
        Self::upload_raw(&backend.api, slice)
    }

    /// Copy `slice` into this persistent VRAM allocation, reallocating only if `slice` exceeds `cap_bytes`.
    ///
    /// Exactness: Copies `slice.len() * size_of::<T>()` raw bytes verbatim without reformatting.
    ///
    /// Used by: `Self::upload_raw` and `HipWorkspace::{upload_x_u32, upload_x_f32}`.
    /// Calls: `HipApi::malloc`, `HipApi::free`, and `HipApi::memcpy`.
    pub fn update_from_slice(&mut self, slice: &[T]) -> Result<f64, String> {
        let needed_bytes = slice.len() * std::mem::size_of::<T>();
        if needed_bytes > self.cap_bytes || !self.owns_alloc {
            let new_cap = needed_bytes.max(4);
            let mut new_ptr: *mut c_void = ptr::null_mut();
            let rc = unsafe { (self.api.malloc)(&mut new_ptr, new_cap) };
            if rc != 0 || new_ptr.is_null() {
                return Err(format!("hipMalloc({} B) failed with code {}", new_cap, rc));
            }
            self.api
                .malloc_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if self.owns_alloc && !self.ptr.is_null() {
                unsafe {
                    let _ = (self.api.free)(self.ptr);
                }
            }
            self.ptr = new_ptr;
            self.cap_bytes = new_cap;
            self.owns_alloc = true;
            self._keep_owner = None;
        }
        self.len = slice.len();
        self.logical_bytes = needed_bytes;

        if needed_bytes == 0 {
            return Ok(0.0);
        }
        let t0 = Instant::now();
        let rc = unsafe {
            (self.api.memcpy)(
                self.ptr,
                slice.as_ptr() as *const c_void,
                needed_bytes,
                HIP_MEMCPY_HOST_TO_DEVICE,
            )
        };
        if rc != 0 {
            return Err(format!("hipMemcpy H2D failed with code {}", rc));
        }
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// Ensure capacity covers at least `len` elements without copying from host memory.
    ///
    /// Used by: `HipWorkspace::ensure_out_f32`.
    /// Calls: `HipApi::malloc` and `HipApi::free`.
    pub fn ensure_len(&mut self, len: usize) -> Result<(), String> {
        let needed_bytes = len * std::mem::size_of::<T>();
        if needed_bytes > self.cap_bytes || !self.owns_alloc {
            let new_cap = needed_bytes.max(4);
            let mut new_ptr: *mut c_void = ptr::null_mut();
            let rc = unsafe { (self.api.malloc)(&mut new_ptr, new_cap) };
            if rc != 0 || new_ptr.is_null() {
                return Err(format!("hipMalloc({} B) failed with code {}", new_cap, rc));
            }
            self.api
                .malloc_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if self.owns_alloc && !self.ptr.is_null() {
                unsafe {
                    let _ = (self.api.free)(self.ptr);
                }
            }
            self.ptr = new_ptr;
            self.cap_bytes = new_cap;
            self.owns_alloc = true;
            self._keep_owner = None;
        }
        self.len = len;
        self.logical_bytes = needed_bytes;
        Ok(())
    }

    /// Copy `out.len()` elements from GPU VRAM into host slice `out`, returning `d2h_ms`.
    ///
    /// Used by: `Self::download_vec` and `HipBackend` benchmark methods.
    /// Calls: `HipApi::memcpy`.
    pub fn download(&self, out: &mut [T]) -> Result<f64, String> {
        if out.len() > self.len {
            return Err(format!(
                "download slice length {} exceeds HipBuffer length {}",
                out.len(),
                self.len
            ));
        }
        let copy_len = out.len() * std::mem::size_of::<T>();
        if copy_len == 0 {
            return Ok(0.0);
        }
        let t0 = Instant::now();
        let rc = unsafe {
            (self.api.memcpy)(
                out.as_mut_ptr() as *mut c_void,
                self.ptr as *const c_void,
                copy_len,
                HIP_MEMCPY_DEVICE_TO_HOST,
            )
        };
        if rc != 0 {
            return Err(format!("hipMemcpy D2H failed with code {}", rc));
        }
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// Allocate a `Vec<T>` of `self.len()` elements and download the entire buffer from GPU VRAM.
    ///
    /// Used by: `HipBackend::{dequant_bf16, dequant_f32, gemm_octave_2of4_clz_f32}` and tests.
    /// Calls: `Self::download`.
    pub fn download_vec(&self) -> Result<(Vec<T>, f64), String>
    where
        T: Default,
    {
        let mut out = vec![T::default(); self.len];
        let ms = self.download(&mut out)?;
        Ok((out, ms))
    }

    /// Return the logical element count of this buffer.
    ///
    /// Used by: `HipBackend` launch bounds checks and `crate::runtime`.
    /// Calls: None.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Return `true` when `self.len() == 0`.
    ///
    /// Used by: Callers checking empty buffer state.
    /// Calls: None.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Return the logical byte length (`self.len() * size_of::<T>()`).
    ///
    /// Used by: `HipBackend` VRAM accounting, `HipStreamExecWorkspace`, `HipBlasLtState`, and `crate::runtime`.
    /// Calls: None.
    pub fn byte_len(&self) -> usize {
        self.logical_bytes
    }

    /// Return the raw device pointer (`*mut c_void`) suitable for HIP kernel arguments.
    ///
    /// Used by: `HipStreamExecWorkspace`, `HipBlasLtState`, and `crate::runtime`.
    /// Calls: None.
    pub fn as_raw_ptr(&self) -> *mut c_void {
        self.ptr
    }
}

impl<T: Copy> Drop for HipBuffer<T> {
    /// Free the owned device memory allocation via `hipFree` when `self.owns_alloc` is true and `ptr` is non-null.
    ///
    /// Used by: Rust `Drop` glue across all `HipBuffer<T>` owners.
    /// Calls: `HipApi::free`.
    fn drop(&mut self) {
        if self.owns_alloc && !self.ptr.is_null() {
            unsafe {
                let _ = (self.api.free)(self.ptr);
            }
        }
    }
}

/// Page-aligned host-pinned buffer mapped into HIP device address space (`hipHostRegisterMapped`)
/// so oversized `ExactFunnel` `Plane-B` remainders stream directly from host RAM with `0` VRAM cost.
///
/// Exactness: Allocates `4096`-byte page-aligned zeroed host memory owned solely by this struct,
/// registers the allocation with `hipHostRegister(..., HIP_HOST_REGISTER_MAPPED)`, and resolves
/// a device-accessible pointer via `hipHostGetDevicePointer`, unregistering before deallocation on drop.
///
/// Used by: `crate::runtime::plan_binder` (`V3HipPlan::_mapped_plane_b`) and `HipBackend`.
/// Calls: `HipApi::{host_register, host_unregister, host_get_device_pointer}`.
pub struct HipMappedHostBuffer {
    api: Arc<HipApi>,
    host_ptr: *mut u8,
    alloc_layout: std::alloc::Layout,
    logical_bytes: usize,
    dev_ptr: *mut c_void,
    registered: bool,
}

unsafe impl Send for HipMappedHostBuffer {}
unsafe impl Sync for HipMappedHostBuffer {}

impl HipMappedHostBuffer {
    /// Copy `src` into a `4096`-byte page-aligned host allocation and map it into GPU address space
    /// via `hipHostRegister(..., HIP_HOST_REGISTER_MAPPED)` + `hipHostGetDevicePointer`.
    pub(crate) fn from_slice_mapped(api: &Arc<HipApi>, src: &[u8]) -> Result<Self, String> {
        if src.is_empty() {
            return Err("HipMappedHostBuffer::from_slice_mapped: empty source slice".to_string());
        }
        let host_register = api
            .host_register
            .ok_or_else(|| "libamdhip64 missing hipHostRegister".to_string())?;
        let _host_unregister = api
            .host_unregister
            .ok_or_else(|| "libamdhip64 missing hipHostUnregister".to_string())?;
        let host_get_device_pointer = api
            .host_get_device_pointer
            .ok_or_else(|| "libamdhip64 missing hipHostGetDevicePointer".to_string())?;

        let padded_size = src
            .len()
            .max(4096)
            .checked_next_multiple_of(4096)
            .ok_or_else(|| "HipMappedHostBuffer size overflow".to_string())?;
        let layout = std::alloc::Layout::from_size_align(padded_size, 4096)
            .map_err(|e| format!("HipMappedHostBuffer layout error: {}", e))?;
        let host_ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if host_ptr.is_null() {
            return Err(format!(
                "HipMappedHostBuffer alloc_zeroed({}) failed",
                padded_size
            ));
        }

        let mut buf = Self {
            api: Arc::clone(api),
            host_ptr,
            alloc_layout: layout,
            logical_bytes: src.len(),
            dev_ptr: std::ptr::null_mut(),
            registered: false,
        };
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), buf.host_ptr, src.len());
        }

        let rc_reg = unsafe {
            host_register(
                buf.host_ptr as *mut c_void,
                layout.size(),
                super::driver_ffi::HIP_HOST_REGISTER_MAPPED,
            )
        };
        if rc_reg != 0 {
            return Err(format!(
                "hipHostRegister(..., hipHostRegisterMapped) failed with code {}",
                rc_reg
            ));
        }
        buf.registered = true;

        let mut dptr: *mut c_void = std::ptr::null_mut();
        let rc_dp = unsafe { host_get_device_pointer(&mut dptr, buf.host_ptr as *mut c_void, 0) };
        if rc_dp != 0 || dptr.is_null() {
            return Err(format!("hipHostGetDevicePointer failed with code {}", rc_dp));
        }
        buf.dev_ptr = dptr;
        Ok(buf)
    }

    /// Return the GPU-mapped device pointer (`hipHostGetDevicePointer`) backing this host buffer.
    #[inline]
    pub fn dev_ptr(&self) -> *const c_void {
        self.dev_ptr as *const c_void
    }

    /// Return the logical host byte length originally copied from `src`.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.logical_bytes
    }

    /// Return a read-only host view of the mapped buffer (`&[u8]` of `byte_len()` bytes).
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.host_ptr, self.logical_bytes) }
    }
}

impl Drop for HipMappedHostBuffer {
    fn drop(&mut self) {
        if self.registered && !self.host_ptr.is_null() {
            unsafe {
                let _ = (self.api.device_synchronize)();
            }
            if let Some(unreg) = self.api.host_unregister {
                unsafe {
                    let _ = unreg(self.host_ptr as *mut c_void);
                }
            }
        }
        if !self.host_ptr.is_null() {
            unsafe {
                std::alloc::dealloc(self.host_ptr, self.alloc_layout);
            }
            self.host_ptr = std::ptr::null_mut();
        }
    }
}

/// Persistent GPU VRAM weight buffers for direct 4-bit micro-scaled floating-point (`NVFP4`,
/// `4.50` bits/weight) in-register `GEMM` and `GEMV`.
///
/// Exactness: Stores 8 packed `E2M1` nibbles per `u32` word (`w_nvfp4_u32`), 4 packed unsigned
/// `UE4M3` block scales per `u32` word (`w_scale_e4m3_pk`), and the exact IEEE-754 `f32` tensor
/// scale `tensor_scale_secondary`.
///
/// Used by: `HipBackend::upload_nvfp4_weights`, `HipBackend::launch_nvfp4_inreg_gemm_f32`,
/// `HipBackend::bench_nvfp4_inreg_gemm_f32_ws`, `HipBackend::launch_nvfp4_inreg_gemv_f32`,
/// `HipBackend::bench_nvfp4_inreg_gemv_f32_ws`, and `GpuVerifyBackend`.
/// Calls: `HipBuffer::drop` on release.
pub struct HipNvfp4Weights {
    pub w_nvfp4_u32: HipBuffer<u32>,
    pub w_scale_e4m3_pk: HipBuffer<u32>,
    pub tensor_scale_secondary: f32,
    pub m: u32,
    pub k: u32,
    pub vram_bytes: usize,
    pub h2d_ms: f64,
}

impl GpuWeightHandle for HipNvfp4Weights {
    /// Return the total GPU VRAM footprint in bytes occupied by `self`.
    ///
    /// Used by: `GpuVerifyBackend::bench_nvfp4_pair` and verification telemetry.
    /// Calls: None (field accessor).
    #[inline]
    fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }
    /// Return the cumulative host-to-device (`H2D`) upload latency in milliseconds for `self`.
    ///
    /// Used by: `GpuVerifyBackend::bench_nvfp4_pair` and verification telemetry.
    /// Calls: None (field accessor).
    #[inline]
    fn h2d_ms(&self) -> f64 {
        self.h2d_ms
    }
}

/// Persistent GPU VRAM weight buffers for Two-Plane `ExactFunnel` Plane-A (`8.50` bits/weight)
/// `GEMM` and `GEMV`.
///
/// Exactness: Stores 4 signed 8-bit top-mantissa integer weights per `u32` word (`plane_a_i8_packed`) and
/// 4 shared 16-element biased exponents per `u32` word (`plane_a_exp_max_packed`).
///
/// Used by: `HipBackend::upload_funnel_plane_a_weights`, `HipBackend::launch_funnel_plane_a_gemm_f32`,
/// `HipBackend::bench_funnel_plane_a_gemm_f32_ws`, `HipBackend::launch_funnel_gemv_f32`,
/// `HipBackend::bench_funnel_gemv_f32_ws`, and `GpuVerifyBackend`.
/// Calls: `HipBuffer::drop` on release.
pub struct HipFunnelPlaneAWeights {
    pub plane_a_i8_packed: HipBuffer<u32>,
    pub plane_a_exp_max_packed: HipBuffer<u32>,
    pub m: u32,
    pub k: u32,
    pub vram_bytes: usize,
    pub h2d_ms: f64,
}

impl GpuWeightHandle for HipFunnelPlaneAWeights {
    /// Return the total GPU VRAM footprint in bytes occupied by `self`.
    ///
    /// Used by: `GpuVerifyBackend::bench_funnel_plane_a_pair` and verification telemetry.
    /// Calls: None (field accessor).
    #[inline]
    fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }
    /// Return the cumulative host-to-device (`H2D`) upload latency in milliseconds for `self`.
    ///
    /// Used by: `GpuVerifyBackend::bench_funnel_plane_a_pair` and verification telemetry.
    /// Calls: None (field accessor).
    #[inline]
    fn h2d_ms(&self) -> f64 {
        self.h2d_ms
    }
}

/// Persistent GPU VRAM weight buffers for full-cascade lossless 16-bit brain-float (`BF16`) interior
/// `GEMM` (`q_hi8` + `u_lo4` + shared `e_max` + tail/escape Compressed Sparse Row sidebands).
///
/// Exactness: Retains all 9 dense and sparse planes so interior `BF16` weights reconstruct with
/// zero bit loss before dot-product accumulation.
///
/// Used by: `HipBackend::upload_full_bf16_weights`, `HipBackend::launch_full_bf16_gemm_f32`,
/// `HipBackend::bench_full_bf16_gemm_f32_ws`, and `GpuVerifyBackend`.
/// Calls: `HipBuffer::drop` on release.
pub struct HipFullBf16Weights {
    pub plane_a_i8_packed: HipBuffer<u32>,
    pub w_ulo4_u32: HipBuffer<u32>,
    pub plane_a_exp_max_packed: HipBuffer<u32>,
    pub row_tail_offsets: HipBuffer<u32>,
    pub tail_k_indices: HipBuffer<u32>,
    pub tail_sm8_meta: HipBuffer<u32>,
    pub row_esc_offsets: HipBuffer<u32>,
    pub esc_k_indices: HipBuffer<u32>,
    pub esc_raw_hi16: HipBuffer<u32>,
    pub m: u32,
    pub k: u32,
    pub vram_bytes: usize,
    pub h2d_ms: f64,
}

impl GpuWeightHandle for HipFullBf16Weights {
    /// Return the total GPU VRAM footprint in bytes occupied by `self`.
    ///
    /// Used by: `GpuVerifyBackend::bench_full_bf16` and verification telemetry.
    /// Calls: None (field accessor).
    #[inline]
    fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }
    /// Return the cumulative host-to-device (`H2D`) upload latency in milliseconds for `self`.
    ///
    /// Used by: `GpuVerifyBackend::bench_full_bf16` and verification telemetry.
    /// Calls: None (field accessor).
    #[inline]
    fn h2d_ms(&self) -> f64 {
        self.h2d_ms
    }
}

/// Persistent GPU VRAM weight buffer for native 16-bit brain-float (`BF16`, `16.00` bits/weight)
/// baseline `GEMM` and `GEMV`.
///
/// Exactness: Packs two consecutive IEEE-style `BF16` `u16` words per `u32` element (`w_bf16_pairs`).
///
/// Used by: `HipBackend::upload_native_bf16_weights`, `HipBackend::launch_native_bf16_gemv_f32`,
/// `HipBackend::bench_native_bf16_gemv_f32_ws`, `HipBackend::launch_native_bf16_gemm_f32`,
/// `HipBackend::bench_native_bf16_gemm_f32_ws`, and `GpuVerifyBackend`.
/// Calls: `HipBuffer::drop` on release.
pub struct HipNativeBf16Weights {
    pub w_bf16_pairs: HipBuffer<u32>,
    pub m: u32,
    pub k: u32,
    pub vram_bytes: usize,
    pub h2d_ms: f64,
}

impl GpuWeightHandle for HipNativeBf16Weights {
    /// Return the total GPU VRAM footprint in bytes occupied by `self`.
    ///
    /// Used by: `GpuVerifyBackend::bench_native_bf16_pair` and verification telemetry.
    /// Calls: None (field accessor).
    #[inline]
    fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }
    /// Return the cumulative host-to-device (`H2D`) upload latency in milliseconds for `self`.
    ///
    /// Used by: `GpuVerifyBackend::bench_native_bf16_pair` and verification telemetry.
    /// Calls: None (field accessor).
    #[inline]
    fn h2d_ms(&self) -> f64 {
        self.h2d_ms
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backends::hip::driver_ffi::HIP_MEMCPY_DEVICE_TO_DEVICE;
    use crate::backends::hip::HipBackend;

    #[test]
    fn test_hip_mapped_host_buffer_mapped_ptr_roundtrip() {
        let Ok(hip) = HipBackend::new() else {
            return;
        };
        let api = hip.api_arc();
        let src: Vec<u8> = (0..65_540usize)
            .map(|i| ((i.wrapping_mul(131) ^ (i >> 5)) & 0xFF) as u8)
            .collect();
        let mapped = HipMappedHostBuffer::from_slice_mapped(&api, &src)
            .expect("hipHostRegisterMapped must succeed on page-aligned host allocation");
        assert_eq!(mapped.byte_len(), src.len());
        assert_eq!(mapped.as_slice(), &src[..]);
        assert!(!mapped.dev_ptr().is_null());

        let gpu_dst = HipBuffer::<u8>::alloc(&hip, src.len()).unwrap();
        let rc = unsafe {
            (api.memcpy)(
                gpu_dst.as_raw_ptr(),
                mapped.dev_ptr(),
                src.len(),
                HIP_MEMCPY_DEVICE_TO_DEVICE,
            )
        };
        assert_eq!(rc, 0, "hipMemcpy from hipHostGetDevicePointer failed");
        let (back, _) = gpu_dst.download_vec().unwrap();
        assert_eq!(back, src);
    }
}

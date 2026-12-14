// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Exported `liblsi4.so` C Application Binary Interface (`C-ABI`) entrypoints matching `include/lsi4_runtime.h`.
//!
//! Defines fixed-size Mixture-of-Experts (`MoE`) projection descriptors (`40`-byte `Lsi4MoeProjInputC`,
//! `120`-byte `Lsi4MoeExpertTripletC`) and all `42` `#[no_mangle] pub extern "C" fn lsi4_*` symbols
//! in chronological lifecycle order: thread-local error reporting and option/auxiliary defaults ->
//! `Lsi4Runtime` creation/telemetry -> precompiled `Lsi4LinearPlan` / `Lsi4EmbedPlan` /
//! `Lsi4MoeGroupedPlan` / `Lsi4MoeExpertsPlan` lifecycles -> descriptor-level linear, `ExactFunnel`,
//! embedding, grouped `MoE`, 3-projection `SwiGLU` `MoE`, and dequantization entrypoints ->
//! `Lsi4ModelHandle` / `Lsi4TensorHandle` checkpoint and cached `MoE` layer entrypoints.
//!
//! Used by: External C/C++ callers (`integrations/c_abi_demo/`), Python `ctypes` bindings
//! (`integrations/lsi4_hf/abi.py`, `integrations/lsi4_vllm/`), and Rust C-ABI integration tests.
//! Calls: `crate::common::disable_flags`, `crate::common::dtypes`, `crate::common::gpu_abi_layout`,
//! `crate::runtime::pointer_and_aux`, `crate::runtime::plan_binder`,
//! `crate::runtime::linear_executor`, `crate::runtime::embedding_executor`,
//! `crate::runtime::funnel_executor`, `crate::runtime::moe_executor`, and
//! `crate::runtime::model_handle`.

use crate::common::disable_flags::{
    effective_disabled_dtypes_mask, parse_disabled_dtypes_csv_lossy,
};
use crate::common::dtypes::{LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32};
use crate::common::gpu_abi_layout::{
    Lsi4AuxTensors, Lsi4Conv3dShapeC, Lsi4RuntimeOpts, TensorRuntimeDesc, LSI4_BACKEND_AUTO,
    LSI4_BACKEND_HIP, LSI4_BACKEND_VULKAN, LSI4_MEM_ALL_HOST,
};
use crate::runtime::conv_executor::Lsi4ConvPlan;
use crate::runtime::model_handle::{Lsi4ModelHandle, Lsi4TensorHandle};
use crate::runtime::model_runner::{Lsi4ModelRunner, Lsi4ModelRunnerInfo};
use crate::runtime::moe_executor::{
    Lsi4MoeExpertTriplet, Lsi4MoeExpertsPlan, Lsi4MoeGroupedPlan, Lsi4MoeProjInput,
};
use crate::runtime::plan_binder::{
    fast_sample_hash64, Lsi4EmbedPlan, Lsi4LinearPlan, Lsi4Runtime, Lsi4RuntimeTelemetry,
};
use crate::runtime::pointer_and_aux::read_desc_safe_with_vk;
use std::cell::RefCell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::mem::{align_of, offset_of, size_of};
use std::sync::Arc;

/// Exact byte size (`40`) of `Lsi4MoeProjInputC` (`include/lsi4_runtime.h::LSI4_MOE_PROJ_INPUT_SIZE`).
pub const LSI4_MOE_PROJ_INPUT_SIZE: u32 = 40;
/// Exact byte size (`120`) of `Lsi4MoeExpertTripletC` (`include/lsi4_runtime.h::LSI4_MOE_EXPERT_TRIPLET_SIZE`).
pub const LSI4_MOE_EXPERT_TRIPLET_SIZE: u32 = 120;

/// Exact `40`-byte `#[repr(C)]` Mixture-of-Experts projection input descriptor matching
/// `include/lsi4_runtime.h::Lsi4MoeProjInputC` bit-for-bit across C, C++, Rust, and Python `ctypes`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Lsi4MoeProjInputC {
    pub desc: *const TensorRuntimeDesc, // +0:  64-byte TensorRuntimeDesc pointer
    pub planes_ptr: *const c_void,      // +8:  encoded .lsi4_planes or raw passthrough weight buffer
    pub planes_len: u64,                // +16: exact byte length of planes_ptr
    pub aux_opt: *const Lsi4AuxTensors, // +24: optional 96-byte companion bundle (nullable)
    pub mem_flags: u32,                 // +32: Lsi4MemFlags residency mode for desc and planes_ptr
    pub reserved: u32,                  // +36: explicit zero-filled alignment word completing 40 bytes
}

impl Default for Lsi4MoeProjInputC {
    /// Construct a zeroed `40`-byte `Lsi4MoeProjInputC` descriptor with null pointers and zero flags.
    ///
    /// Used by: `Lsi4MoeExpertTripletC::default` and C-ABI layout/lifecycle tests.
    /// Calls: `std::ptr::null`.
    fn default() -> Self {
        Self {
            desc: std::ptr::null(),
            planes_ptr: std::ptr::null(),
            planes_len: 0,
            aux_opt: std::ptr::null(),
            mem_flags: 0,
            reserved: 0,
        }
    }
}

/// Exact `120`-byte `#[repr(C)]` gated feed-forward `(gate, up, down)` expert triplet descriptor
/// matching `include/lsi4_runtime.h::Lsi4MoeExpertTripletC` bit-for-bit.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Lsi4MoeExpertTripletC {
    pub gate: Lsi4MoeProjInputC, // +0:  40-byte gate_proj / w1 input
    pub up: Lsi4MoeProjInputC,   // +40: 40-byte up_proj   / w3 input
    pub down: Lsi4MoeProjInputC, // +80: 40-byte down_proj / w2 input
}

const _: () = {
    assert!(size_of::<Lsi4MoeProjInputC>() == 40);
    assert!(align_of::<Lsi4MoeProjInputC>() == 8);
    assert!(offset_of!(Lsi4MoeProjInputC, desc) == 0);
    assert!(offset_of!(Lsi4MoeProjInputC, planes_ptr) == 8);
    assert!(offset_of!(Lsi4MoeProjInputC, planes_len) == 16);
    assert!(offset_of!(Lsi4MoeProjInputC, aux_opt) == 24);
    assert!(offset_of!(Lsi4MoeProjInputC, mem_flags) == 32);
    assert!(offset_of!(Lsi4MoeProjInputC, reserved) == 36);
    assert!(size_of::<Lsi4MoeExpertTripletC>() == 120);
    assert!(align_of::<Lsi4MoeExpertTripletC>() == 8);
    assert!(offset_of!(Lsi4MoeExpertTripletC, gate) == 0);
    assert!(offset_of!(Lsi4MoeExpertTripletC, up) == 40);
    assert!(offset_of!(Lsi4MoeExpertTripletC, down) == 80);
};

/// Decoded host copy of a single `Lsi4MoeProjInputC` record whose `64`-byte `TensorRuntimeDesc`
/// has been safely resolved across host or device memory via `read_desc_safe`.
struct DecodedMoeProjC {
    desc: TensorRuntimeDesc,
    planes_ptr: *const c_void,
    planes_len: usize,
    aux_opt: *const Lsi4AuxTensors,
    mem_flags: u32,
}

impl DecodedMoeProjC {
    /// Validate non-null `planes_ptr` and safely read `raw.desc` from host or HIP device memory.
    ///
    /// Used by: `lsi4_moe_experts_plan_create_stacked`, `lsi4_moe_experts_plan_create_per_expert`,
    /// and `lsi4_exec_moe_experts`.
    /// Calls: `read_desc_safe`.
    #[inline]
    unsafe fn from_c(
        raw: &Lsi4MoeProjInputC,
        rt: &Lsi4Runtime,
        hip_stream: *mut c_void,
    ) -> Result<Self, String> {
        if raw.planes_ptr.is_null() || raw.planes_len == 0 {
            return Err("null or empty planes_ptr in Lsi4MoeProjInputC".to_string());
        }
        let desc = read_desc_safe_with_vk(
            raw.desc,
            raw.mem_flags,
            rt.hip.as_ref(),
            rt.vulkan.as_ref(),
            hip_stream,
        )?;
        Ok(Self {
            desc,
            planes_ptr: raw.planes_ptr,
            planes_len: raw.planes_len as usize,
            aux_opt: raw.aux_opt,
            mem_flags: raw.mem_flags,
        })
    }

    /// Borrow `self` as a Rust `Lsi4MoeProjInput<'_>` descriptor for `Lsi4Runtime` MoE plan builders and executors.
    ///
    /// Used by: `lsi4_moe_experts_plan_create_stacked`, `lsi4_moe_experts_plan_create_per_expert`,
    /// and `lsi4_exec_moe_experts`.
    /// Calls: None (pointer null check and struct construction).
    #[inline]
    unsafe fn as_proj_input(&self) -> Lsi4MoeProjInput<'_> {
        Lsi4MoeProjInput {
            desc: &self.desc,
            planes_ptr: self.planes_ptr,
            planes_len: self.planes_len,
            aux: if self.aux_opt.is_null() {
                None
            } else {
                Some(&*self.aux_opt)
            },
            mem_flags: self.mem_flags,
        }
    }
}

/// Compute a collision-resistant `128`-bit cache key for a per-expert `SwiGLU` `MoE` triplet slice,
/// folding a sample hash on `LSI4_MEM_ALL_HOST` buffers so reused host addresses never collide.
///
/// Used by: `lsi4_exec_moe_experts`.
/// Calls: `std::slice::from_raw_parts` and `fast_sample_hash64`.
#[inline]
unsafe fn hash_per_expert_triplets_u128(
    decoded: &[(DecodedMoeProjC, DecodedMoeProjC, DecodedMoeProjC)],
) -> u128 {
    let mix64 = |mut z: u64| -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut lo: u64 = 0x4D4F_455F_5045_5245 ^ (decoded.len() as u64);
    let mut hi: u64 = 0x9E37_79B9_7F4A_7C15 ^ ((decoded.len() as u64).rotate_left(19));
    for (idx, (g, u, d)) in decoded.iter().enumerate() {
        let gp = g.planes_ptr as usize as u64;
        let up = u.planes_ptr as usize as u64;
        let dp = d.planes_ptr as usize as u64;
        let meta = ((g.desc.m_rows as u64) << 32)
            | (g.desc.k_cols as u64)
            | ((g.desc.native_dtype as u64) << 56)
            | ((g.desc.flags as u64) << 40);
        let aux_mix = (g.aux_opt as usize as u64)
            ^ (u.aux_opt as usize as u64).rotate_left(21)
            ^ (d.aux_opt as usize as u64).rotate_left(42);
        lo = mix64(lo ^ gp ^ up.rotate_left(17) ^ dp.rotate_left(37) ^ (idx as u64));
        hi = mix64(
            hi ^ (g.planes_len as u64)
                ^ (d.planes_len as u64).rotate_left(23)
                ^ meta
                ^ aux_mix,
        );
        if idx == 0 && (g.mem_flags & 0xFF) == LSI4_MEM_ALL_HOST {
            let s = std::slice::from_raw_parts(g.planes_ptr as *const u8, g.planes_len);
            lo = mix64(lo ^ fast_sample_hash64(s));
        }
    }
    ((hi as u128) << 64) | (lo as u128)
}

thread_local! {
    /// Thread-local null-terminated UTF-8 buffer backing `lsi4_last_error()`.
    static LAST_ERR_CSTRING: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

/// Store human-readable error message `msg` (replacing interior NUL bytes with spaces) in
/// `LAST_ERR_CSTRING` and return the canonical C-ABI failure status `-1`.
///
/// Used by: All fallible `lsi4_*` C-ABI entrypoints in this module.
/// Calls: `CString::new`.
fn set_last_error(msg: impl Into<String>) -> i32 {
    let s = msg.into().replace('\0', " ");
    LAST_ERR_CSTRING.with(|slot| {
        *slot.borrow_mut() =
            CString::new(s).unwrap_or_else(|_| CString::new("lsi4 error").unwrap());
    });
    -1
}

/// Reset the calling thread's `LAST_ERR_CSTRING` to the empty string `""` before executing a C-ABI call.
///
/// Used by: All fallible `lsi4_*` C-ABI entrypoints in this module.
/// Calls: `CString::new`.
fn clear_last_error() {
    LAST_ERR_CSTRING.with(|slot| {
        *slot.borrow_mut() = CString::new("").unwrap();
    });
}

/// Return a borrowed pointer to the calling thread's most recent NUL-terminated error string.
///
/// ABI exactness: Remains valid on the calling thread until the next `lsi4_*` call on that thread.
///
/// Used by: C/C++/Python callers inspecting non-zero `lsi4_*` return codes and `lsi4_model_open` / `lsi4_runtime_create` errors.
/// Calls: `LAST_ERR_CSTRING::with`.
#[no_mangle]
pub extern "C" fn lsi4_last_error() -> *const c_char {
    LAST_ERR_CSTRING.with(|slot| slot.borrow().as_ptr())
}

/// Parse a NUL-terminated comma-separated list of disabled data-type tokens (`csv`) into a `DisabledDtypesMask` `u32`.
///
/// Used by: C/Python runtime configuration builders (`include/lsi4_runtime.h::lsi4_parse_disabled_dtypes`).
/// Calls: `CStr::from_ptr`, `parse_disabled_dtypes_csv_lossy`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_parse_disabled_dtypes(csv: *const c_char) -> u32 {
    if csv.is_null() {
        return 0;
    }
    let s = CStr::from_ptr(csv).to_string_lossy();
    parse_disabled_dtypes_csv_lossy(&s)
}

/// Combine `explicit_mask` with `LSI4_DISABLE_DTYPES` environment flags when `honor_env != 0`.
///
/// Used by: C/Python runtime configuration builders (`include/lsi4_runtime.h::lsi4_effective_disabled_dtypes`).
/// Calls: `effective_disabled_dtypes_mask`.
#[no_mangle]
pub extern "C" fn lsi4_effective_disabled_dtypes(explicit_mask: u32, honor_env: u8) -> u32 {
    effective_disabled_dtypes_mask(explicit_mask, honor_env != 0)
}

/// Populate `*out_opts` (`32` bytes) with canonical `Lsi4RuntimeOpts::default()` values.
///
/// Used by: C/C++/Python callers prior to `lsi4_runtime_create` or `lsi4_model_open`.
/// Calls: `Lsi4RuntimeOpts::default`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_runtime_opts_default(out_opts: *mut Lsi4RuntimeOpts) {
    if !out_opts.is_null() {
        *out_opts = Lsi4RuntimeOpts::default();
    }
}

/// Populate `*out_aux` (`96` bytes) with canonical `Lsi4AuxTensors::default()` values (`size_bytes = 96`, null pointers).
///
/// Used by: C/C++/Python callers constructing companion descriptor bundles.
/// Calls: `Lsi4AuxTensors::default`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_aux_tensors_default(out_aux: *mut Lsi4AuxTensors) {
    if !out_aux.is_null() {
        *out_aux = Lsi4AuxTensors::default();
    }
}

/// Create a heap-allocated `Lsi4Runtime` context in `*out_ctx`, returning `0` on success or `-1` on error.
///
/// Used by: `integrations/lsi4_hf/abi.py`, `integrations/c_abi_demo/`, and C-ABI parity tests.
/// Calls: `clear_last_error`, `Lsi4Runtime::new`, `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_runtime_create(
    opts: *const Lsi4RuntimeOpts,
    out_ctx: *mut *mut Lsi4Runtime,
) -> i32 {
    clear_last_error();
    if out_ctx.is_null() {
        return set_last_error("lsi4_runtime_create: out_ctx is null");
    }
    let opts_ref = if opts.is_null() { None } else { Some(&*opts) };
    match Lsi4Runtime::new(opts_ref) {
        Ok(rt) => {
            *out_ctx = Box::into_raw(Box::new(rt));
            0
        }
        Err(e) => set_last_error(e),
    }
}

/// Destroy an `Lsi4Runtime` context previously returned by `lsi4_runtime_create` (no-op when `ctx` is null).
///
/// Used by: C/C++/Python context destructors.
/// Calls: `Box::from_raw`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_runtime_destroy(ctx: *mut Lsi4Runtime) {
    if !ctx.is_null() {
        drop(Box::from_raw(ctx));
    }
}

/// Query the active hardware backend code (`LSI4_BACKEND_CPU = 1`, `LSI4_BACKEND_HIP = 2`, `LSI4_BACKEND_VULKAN = 3`)
/// selected by `ctx`.
///
/// Used by: C/C++/Python runtime diagnostics and backend verification tests.
/// Calls: None.
#[no_mangle]
pub unsafe extern "C" fn lsi4_runtime_active_backend(ctx: *const Lsi4Runtime) -> u32 {
    if ctx.is_null() {
        return LSI4_BACKEND_AUTO as u32;
    }
    (*ctx).active_backend as u32
}

/// Reset all atomic kernel-launch and stream-synchronization telemetry counters on `ctx` to zero.
///
/// Used by: Python benchmark harnesses and `hipblaslt_wmma_and_telemetry.rs`.
/// Calls: `clear_last_error`, `Lsi4Runtime::reset_telemetry`, `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_runtime_reset_telemetry(ctx: *mut Lsi4Runtime) -> i32 {
    clear_last_error();
    if ctx.is_null() {
        return set_last_error("lsi4_runtime_reset_telemetry: null ctx");
    }
    (*ctx).reset_telemetry();
    0
}

/// Snapshot `56`-byte `Lsi4RuntimeTelemetry` counters from `ctx` into `*out_telemetry`.
///
/// Used by: Python residency/sync auditors and `hipblaslt_wmma_and_telemetry.rs`.
/// Calls: `clear_last_error`, `Lsi4Runtime::get_telemetry`, `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_runtime_get_telemetry(
    ctx: *const Lsi4Runtime,
    out_telemetry: *mut Lsi4RuntimeTelemetry,
) -> i32 {
    clear_last_error();
    if ctx.is_null() || out_telemetry.is_null() {
        return set_last_error("lsi4_runtime_get_telemetry: null pointer");
    }
    *out_telemetry = (*ctx).get_telemetry();
    0
}

/// Bind and compile a zero-parse `Lsi4LinearPlan` handle once at layer load time, returning null on error.
///
/// Used by: `integrations/lsi4_hf/linear.py`, `integrations/lsi4_vllm/linear_method.py`, and plan parity tests.
/// Calls: `clear_last_error`, `read_desc_safe`, `Lsi4Runtime::create_linear_plan`, `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_linear_plan_create(
    ctx: *mut Lsi4Runtime,
    desc: *const TensorRuntimeDesc,
    planes_ptr: *const c_void,
    planes_len: usize,
    aux_opt: *const Lsi4AuxTensors,
    mem_flags: u32,
    sibling_tag: u32,
) -> *mut Lsi4LinearPlan {
    clear_last_error();
    if ctx.is_null() || desc.is_null() {
        let _ = set_last_error("lsi4_linear_plan_create: null ctx or desc");
        return std::ptr::null_mut();
    }
    let rt = &*ctx;
    let d = match read_desc_safe_with_vk(
        desc,
        mem_flags,
        rt.hip.as_ref(),
        rt.vulkan.as_ref(),
        std::ptr::null_mut(),
    ) {
        Ok(v) => v,
        Err(e) => {
            let _ = set_last_error(e);
            return std::ptr::null_mut();
        }
    };
    let aux_ref = if aux_opt.is_null() {
        None
    } else {
        Some(&*aux_opt)
    };
    match rt.create_linear_plan(&d, planes_ptr, planes_len, aux_ref, mem_flags, sibling_tag) {
        Ok(p) => Box::into_raw(Box::new(p)),
        Err(e) => {
            let _ = set_last_error(e);
            std::ptr::null_mut()
        }
    }
}

/// Destroy an `Lsi4LinearPlan` handle previously returned by `lsi4_linear_plan_create`.
///
/// Used by: Python `Lsi4Linear` / `vLLM` layer destructors and Rust tests.
/// Calls: `Box::from_raw`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_linear_plan_destroy(plan: *mut Lsi4LinearPlan) {
    if !plan.is_null() {
        drop(Box::from_raw(plan));
    }
}

/// Execute a precompiled `Lsi4LinearPlan` handle (`Y = X * W^T + bias`) on `hip_stream`.
///
/// Used by: `integrations/lsi4_hf/linear.py`, `integrations/lsi4_vllm/linear_method.py`, and plan parity tests.
/// Calls: `clear_last_error`, `Lsi4Runtime::exec_linear_plan`, `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_exec_linear_plan(
    ctx: *mut Lsi4Runtime,
    plan: *const Lsi4LinearPlan,
    x_ptr: *const c_void,
    y_ptr: *mut c_void,
    act_dtype: u8,
    out_dtype: u8,
    n_tokens: u32,
    hip_stream: *mut c_void,
) -> i32 {
    clear_last_error();
    if ctx.is_null() || plan.is_null() {
        return set_last_error("lsi4_exec_linear_plan: null ctx or plan");
    }
    let rt = &*ctx;
    let p = &*plan;
    match rt.exec_linear_plan(p, x_ptr, y_ptr, act_dtype, out_dtype, n_tokens, hip_stream) {
        Ok(()) => 0,
        Err(e) => set_last_error(e),
    }
}

/// Execute a precompiled `Lsi4LinearPlan` handle through the two-plane `ExactFunnel` language-model
/// head pipeline (`lm_head`), optionally writing surviving candidate row counts into `*out_n_surv_opt`.
///
/// Used by: `integrations/lsi4_hf/linear.py`, `integrations/lsi4_vllm/linear_method.py`, and funnel plan tests.
/// Calls: `clear_last_error`, `Lsi4Runtime::exec_lm_head_funnel_plan`, `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_exec_lm_head_funnel_plan(
    ctx: *mut Lsi4Runtime,
    plan: *const Lsi4LinearPlan,
    x_ptr: *const c_void,
    y_ptr: *mut c_void,
    act_dtype: u8,
    out_dtype: u8,
    n_tokens: u32,
    hip_stream: *mut c_void,
    out_n_surv_opt: *mut u64,
) -> i32 {
    clear_last_error();
    if ctx.is_null() || plan.is_null() {
        return set_last_error("lsi4_exec_lm_head_funnel_plan: null ctx or plan");
    }
    let rt = &*ctx;
    let p = &*plan;
    let surv_ref = if out_n_surv_opt.is_null() {
        None
    } else {
        Some(&mut *out_n_surv_opt)
    };
    match rt.exec_lm_head_funnel_plan(
        p,
        x_ptr,
        y_ptr,
        act_dtype,
        out_dtype,
        n_tokens,
        hip_stream,
        surv_ref,
    ) {
        Ok(()) => 0,
        Err(e) => set_last_error(e),
    }
}

/// Inspect whether a host V3 `.lsi4_planes` buffer is eligible for zero-VRAM host-mapped
/// `ExactFunnel` `Plane-B` offloading on the active HIP backend.
///
/// Writes `(out_plane_b_base_off, out_plane_b_byte_len)` and returns `1` when eligible, `0` when
/// ineligible, or `-1` on error.
///
/// Used by: `integrations/lsi4_hf/{abi.py, linear.py}`.
/// Calls: `clear_last_error`, `read_desc_safe`, `Lsi4Runtime::query_v3_plane_b_split`, `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_query_v3_plane_b_split(
    ctx: *mut Lsi4Runtime,
    desc: *const TensorRuntimeDesc,
    planes_ptr: *const c_void,
    planes_len: usize,
    out_plane_b_base_off: *mut u64,
    out_plane_b_byte_len: *mut u64,
) -> i32 {
    clear_last_error();
    if ctx.is_null() || desc.is_null() || planes_ptr.is_null() || planes_len == 0 {
        return set_last_error("lsi4_query_v3_plane_b_split: null pointer or empty payload");
    }
    let rt = &*ctx;
    let d = match read_desc_safe_with_vk(
        desc,
        0,
        rt.hip.as_ref(),
        rt.vulkan.as_ref(),
        std::ptr::null_mut(),
    ) {
        Ok(v) => v,
        Err(e) => return set_last_error(e),
    };
    let planes_s = std::slice::from_raw_parts(planes_ptr as *const u8, planes_len);
    match rt.query_v3_plane_b_split(&d, planes_s) {
        Some((off, len)) => {
            if !out_plane_b_base_off.is_null() {
                *out_plane_b_base_off = off as u64;
            }
            if !out_plane_b_byte_len.is_null() {
                *out_plane_b_byte_len = len as u64;
            }
            1
        }
        None => {
            if !out_plane_b_base_off.is_null() {
                *out_plane_b_base_off = 0;
            }
            if !out_plane_b_byte_len.is_null() {
                *out_plane_b_byte_len = 0;
            }
            0
        }
    }
}

/// Precompile a reusable `Lsi4LinearPlan` with an explicit host `Plane-B` tail buffer
/// (`[plane_b_base_off..orig_len)`) registered via `hipHostRegisterMapped` when supported,
/// keeping only `Plane-A` in GPU VRAM.
///
/// Used by: `integrations/lsi4_hf/linear.py`.
/// Calls: `clear_last_error`, `read_desc_safe`, `Lsi4Runtime::create_linear_plan_with_plane_b`, `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_linear_plan_create_with_plane_b(
    ctx: *mut Lsi4Runtime,
    desc: *const TensorRuntimeDesc,
    planes_ptr: *const c_void,
    planes_len: usize,
    aux_opt: *const Lsi4AuxTensors,
    plane_b_tail_ptr: *const c_void,
    plane_b_tail_len: usize,
    plane_b_base_off: usize,
    mem_flags: u32,
    sibling_tag: u32,
) -> *mut Lsi4LinearPlan {
    clear_last_error();
    if ctx.is_null() || desc.is_null() {
        let _ = set_last_error("lsi4_linear_plan_create_with_plane_b: null ctx or desc");
        return std::ptr::null_mut();
    }
    let rt = &*ctx;
    let d = match read_desc_safe_with_vk(
        desc,
        mem_flags,
        rt.hip.as_ref(),
        rt.vulkan.as_ref(),
        std::ptr::null_mut(),
    ) {
        Ok(v) => v,
        Err(e) => {
            let _ = set_last_error(e);
            return std::ptr::null_mut();
        }
    };
    let aux_ref = if aux_opt.is_null() {
        None
    } else {
        Some(&*aux_opt)
    };
    match rt.create_linear_plan_with_plane_b(
        &d,
        planes_ptr,
        planes_len,
        aux_ref,
        plane_b_tail_ptr,
        plane_b_tail_len,
        plane_b_base_off,
        mem_flags,
        sibling_tag,
    ) {
        Ok(p) => Box::into_raw(Box::new(p)),
        Err(e) => {
            let _ = set_last_error(e);
            std::ptr::null_mut()
        }
    }
}

/// Precompile a reusable zero-allocation `Lsi4EmbedPlan` once at model load time.
///
/// Used by: `integrations/lsi4_hf/embedding.py`, `integrations/c_abi_demo/`, and embed plan parity tests.
/// Calls: `clear_last_error`, `read_desc_safe`, `Lsi4Runtime::create_embed_plan`, `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_embed_plan_create(
    ctx: *mut Lsi4Runtime,
    desc: *const TensorRuntimeDesc,
    planes_ptr: *const c_void,
    planes_len: usize,
    aux_opt: *const Lsi4AuxTensors,
    mem_flags: u32,
) -> *mut Lsi4EmbedPlan {
    clear_last_error();
    if ctx.is_null() || desc.is_null() {
        let _ = set_last_error("lsi4_embed_plan_create: null ctx or desc");
        return std::ptr::null_mut();
    }
    let rt = &*ctx;
    let d = match read_desc_safe_with_vk(
        desc,
        mem_flags,
        rt.hip.as_ref(),
        rt.vulkan.as_ref(),
        std::ptr::null_mut(),
    ) {
        Ok(v) => v,
        Err(e) => {
            let _ = set_last_error(e);
            return std::ptr::null_mut();
        }
    };
    let aux_ref = if aux_opt.is_null() {
        None
    } else {
        Some(&*aux_opt)
    };
    match rt.create_embed_plan(&d, planes_ptr, planes_len, aux_ref, mem_flags) {
        Ok(p) => Box::into_raw(Box::new(p)),
        Err(e) => {
            let _ = set_last_error(e);
            std::ptr::null_mut()
        }
    }
}

/// Destroy an `Lsi4EmbedPlan` handle previously returned by `lsi4_embed_plan_create`.
///
/// Used by: `integrations/lsi4_hf/embedding.py` destructor and Rust/C++ callers.
/// Calls: `Box::from_raw`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_embed_plan_destroy(plan: *mut Lsi4EmbedPlan) {
    if !plan.is_null() {
        drop(Box::from_raw(plan));
    }
}

/// Execute a precompiled `Lsi4EmbedPlan` handle (`Y[tok] = W[token_ids[tok]]`) on `hip_stream`.
///
/// Used by: `integrations/lsi4_hf/embedding.py` and embed plan parity tests.
/// Calls: `clear_last_error`, `Lsi4Runtime::exec_embed_plan`, `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_exec_embed_plan(
    ctx: *mut Lsi4Runtime,
    plan: *const Lsi4EmbedPlan,
    token_ids_ptr: *const c_void,
    id_dtype: u8,
    y_ptr: *mut c_void,
    out_dtype: u8,
    n_tokens: u32,
    exec_mem_flags: u32,
    hip_stream: *mut c_void,
) -> i32 {
    clear_last_error();
    if ctx.is_null() || plan.is_null() {
        return set_last_error("lsi4_exec_embed_plan: null ctx or plan");
    }
    let rt = &*ctx;
    let p = &*plan;
    match rt.exec_embed_plan(
        p,
        token_ids_ptr,
        id_dtype,
        y_ptr,
        out_dtype,
        n_tokens,
        exec_mem_flags,
        hip_stream,
    ) {
        Ok(()) => 0,
        Err(e) => set_last_error(e),
    }
}

/// Precompile and upload a device-resident `Lsi4MoeGroupedPlan` (`128 * num_experts` bytes in VRAM)
/// once at load time for a single grouped Mixture-of-Experts projection, returning null on error.
///
/// Used by: `include/lsi4_runtime.h`, `integrations/lsi4_hf/abi.py`, `integrations/c_abi_demo/lsi4_c_abi_demo.cpp`,
/// and `engine/tests/cli_and_abi_integration.rs`.
/// Calls: `clear_last_error`, `read_desc_safe`, `Lsi4Runtime::create_moe_grouped_plan`, `Box::into_raw`,
/// and `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_moe_grouped_plan_create(
    ctx: *mut Lsi4Runtime,
    desc: *const TensorRuntimeDesc,
    planes_ptr: *const c_void,
    planes_len: usize,
    aux_opt: *const Lsi4AuxTensors,
    mem_flags: u32,
) -> *mut Lsi4MoeGroupedPlan {
    clear_last_error();
    if ctx.is_null() || desc.is_null() {
        let _ = set_last_error("lsi4_moe_grouped_plan_create: null ctx or desc");
        return std::ptr::null_mut();
    }
    let rt = &*ctx;
    let d = match read_desc_safe_with_vk(
        desc,
        mem_flags,
        rt.hip.as_ref(),
        rt.vulkan.as_ref(),
        std::ptr::null_mut(),
    ) {
        Ok(v) => v,
        Err(e) => {
            let _ = set_last_error(e);
            return std::ptr::null_mut();
        }
    };
    let aux_ref = if aux_opt.is_null() {
        None
    } else {
        Some(&*aux_opt)
    };
    match rt.create_moe_grouped_plan(&d, planes_ptr, planes_len, aux_ref, mem_flags) {
        Ok(p) => Box::into_raw(Box::new(p)),
        Err(e) => {
            let _ = set_last_error(e);
            std::ptr::null_mut()
        }
    }
}

/// Execute a precompiled `Lsi4MoeGroupedPlan` handle across `n_tokens` routed to `top_k` experts
/// per token with zero per-token device allocations and zero host syncs on GPU pointers.
///
/// Used by: `include/lsi4_runtime.h`, `integrations/lsi4_hf/abi.py`, `integrations/c_abi_demo/lsi4_c_abi_demo.cpp`,
/// and `engine/tests/cli_and_abi_integration.rs`.
/// Calls: `clear_last_error`, `Lsi4Runtime::exec_moe_grouped_plan`, and `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_moe_grouped_plan_exec(
    ctx: *mut Lsi4Runtime,
    plan: *const Lsi4MoeGroupedPlan,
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
) -> i32 {
    clear_last_error();
    if ctx.is_null() || plan.is_null() {
        return set_last_error("lsi4_moe_grouped_plan_exec: null ctx or plan");
    }
    let rt = &*ctx;
    let p = &*plan;
    match rt.exec_moe_grouped_plan(
        p,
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
    ) {
        Ok(()) => 0,
        Err(e) => set_last_error(e),
    }
}

/// Free an `Lsi4MoeGroupedPlan` handle previously returned by `lsi4_moe_grouped_plan_create`.
///
/// Used by: `include/lsi4_runtime.h`, `integrations/lsi4_hf/abi.py`, `integrations/c_abi_demo/lsi4_c_abi_demo.cpp`,
/// and `engine/tests/cli_and_abi_integration.rs`.
/// Calls: `Box::from_raw` and `<Lsi4MoeGroupedPlan as Drop>::drop`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_moe_grouped_plan_free(plan: *mut Lsi4MoeGroupedPlan) {
    if !plan.is_null() {
        drop(Box::from_raw(plan));
    }
}

/// Precompile and upload a device-resident 4-launch `SwiGLU` `Lsi4MoeExpertsPlan` from stacked 3D
/// `gate`, `up`, and `down` `Lsi4MoeProjInputC` descriptors, returning null on error.
///
/// Used by: `include/lsi4_runtime.h`, `integrations/lsi4_hf/abi.py`, `integrations/c_abi_demo/lsi4_c_abi_demo.cpp`,
/// and `engine/tests/cli_and_abi_integration.rs`.
/// Calls: `clear_last_error`, `DecodedMoeProjC::from_c`, `DecodedMoeProjC::as_proj_input`,
/// `Lsi4Runtime::create_moe_experts_plan_stacked`, `Box::into_raw`, and `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_moe_experts_plan_create_stacked(
    ctx: *mut Lsi4Runtime,
    gate: *const Lsi4MoeProjInputC,
    up: *const Lsi4MoeProjInputC,
    down: *const Lsi4MoeProjInputC,
) -> *mut Lsi4MoeExpertsPlan {
    clear_last_error();
    if ctx.is_null() || gate.is_null() || up.is_null() || down.is_null() {
        let _ = set_last_error("lsi4_moe_experts_plan_create_stacked: null pointer");
        return std::ptr::null_mut();
    }
    let rt = &*ctx;
    let g_dec = match DecodedMoeProjC::from_c(&*gate, rt, std::ptr::null_mut()) {
        Ok(v) => v,
        Err(e) => {
            let _ = set_last_error(e);
            return std::ptr::null_mut();
        }
    };
    let u_dec = match DecodedMoeProjC::from_c(&*up, rt, std::ptr::null_mut()) {
        Ok(v) => v,
        Err(e) => {
            let _ = set_last_error(e);
            return std::ptr::null_mut();
        }
    };
    let d_dec = match DecodedMoeProjC::from_c(&*down, rt, std::ptr::null_mut()) {
        Ok(v) => v,
        Err(e) => {
            let _ = set_last_error(e);
            return std::ptr::null_mut();
        }
    };
    match rt.create_moe_experts_plan_stacked(
        g_dec.as_proj_input(),
        u_dec.as_proj_input(),
        d_dec.as_proj_input(),
    ) {
        Ok(p) => Box::into_raw(Box::new(p)),
        Err(e) => {
            let _ = set_last_error(e);
            std::ptr::null_mut()
        }
    }
}

/// Precompile and upload a device-resident 4-launch `SwiGLU` `Lsi4MoeExpertsPlan` from `num_experts`
/// per-expert `Lsi4MoeExpertTripletC` descriptors, returning null on error.
///
/// Used by: `include/lsi4_runtime.h`, `integrations/lsi4_hf/abi.py`, `integrations/c_abi_demo/lsi4_c_abi_demo.cpp`,
/// and `engine/tests/cli_and_abi_integration.rs`.
/// Calls: `clear_last_error`, `DecodedMoeProjC::from_c`, `DecodedMoeProjC::as_proj_input`,
/// `Lsi4Runtime::create_moe_experts_plan_per_expert`, `Box::into_raw`, and `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_moe_experts_plan_create_per_expert(
    ctx: *mut Lsi4Runtime,
    experts: *const Lsi4MoeExpertTripletC,
    num_experts: u32,
) -> *mut Lsi4MoeExpertsPlan {
    clear_last_error();
    if ctx.is_null() || experts.is_null() || num_experts == 0 {
        let _ = set_last_error(
            "lsi4_moe_experts_plan_create_per_expert: null pointer or zero num_experts",
        );
        return std::ptr::null_mut();
    }
    let rt = &*ctx;
    let raw_slice = std::slice::from_raw_parts(experts, num_experts as usize);
    let mut decoded: Vec<(DecodedMoeProjC, DecodedMoeProjC, DecodedMoeProjC)> =
        Vec::with_capacity(raw_slice.len());
    for t in raw_slice {
        let g = match DecodedMoeProjC::from_c(&t.gate, rt, std::ptr::null_mut()) {
            Ok(v) => v,
            Err(e) => {
                let _ = set_last_error(e);
                return std::ptr::null_mut();
            }
        };
        let u = match DecodedMoeProjC::from_c(&t.up, rt, std::ptr::null_mut()) {
            Ok(v) => v,
            Err(e) => {
                let _ = set_last_error(e);
                return std::ptr::null_mut();
            }
        };
        let d = match DecodedMoeProjC::from_c(&t.down, rt, std::ptr::null_mut()) {
            Ok(v) => v,
            Err(e) => {
                let _ = set_last_error(e);
                return std::ptr::null_mut();
            }
        };
        decoded.push((g, u, d));
    }
    let triplets: Vec<Lsi4MoeExpertTriplet<'_>> = decoded
        .iter()
        .map(|(g, u, d)| Lsi4MoeExpertTriplet {
            gate: g.as_proj_input(),
            up: u.as_proj_input(),
            down: d.as_proj_input(),
        })
        .collect();
    match rt.create_moe_experts_plan_per_expert(&triplets) {
        Ok(p) => Box::into_raw(Box::new(p)),
        Err(e) => {
            let _ = set_last_error(e);
            std::ptr::null_mut()
        }
    }
}

/// Execute a precompiled 4-launch `SwiGLU` `Lsi4MoeExpertsPlan` handle on `hip_stream` with zero
/// per-token device allocations and zero host stream synchronizations on GPU pointers.
///
/// Used by: `include/lsi4_runtime.h`, `integrations/lsi4_hf/abi.py`, `integrations/c_abi_demo/lsi4_c_abi_demo.cpp`,
/// and `engine/tests/cli_and_abi_integration.rs`.
/// Calls: `clear_last_error`, `Lsi4Runtime::exec_moe_experts_plan`, and `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_moe_experts_plan_exec(
    ctx: *mut Lsi4Runtime,
    plan: *const Lsi4MoeExpertsPlan,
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
) -> i32 {
    clear_last_error();
    if ctx.is_null() || plan.is_null() {
        return set_last_error("lsi4_moe_experts_plan_exec: null ctx or plan");
    }
    let rt = &*ctx;
    let p = &*plan;
    match rt.exec_moe_experts_plan(
        p,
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
    ) {
        Ok(()) => 0,
        Err(e) => set_last_error(e),
    }
}

/// Free an `Lsi4MoeExpertsPlan` handle previously returned by `lsi4_moe_experts_plan_create_stacked`
/// or `lsi4_moe_experts_plan_create_per_expert`.
///
/// Used by: `include/lsi4_runtime.h`, `integrations/lsi4_hf/abi.py`, `integrations/c_abi_demo/lsi4_c_abi_demo.cpp`,
/// and `engine/tests/cli_and_abi_integration.rs`.
/// Calls: `Box::from_raw` and `<Lsi4MoeExpertsPlan as Drop>::drop`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_moe_experts_plan_free(plan: *mut Lsi4MoeExpertsPlan) {
    if !plan.is_null() {
        drop(Box::from_raw(plan));
    }
}

/// Precompile and bind a reusable zero-allocation grouped `Conv1d`/`Conv2d`/`Conv3d` plan once at
/// model load time from flattened row-major weight planes `[out_channels, (in_channels / groups) * k_d * k_h * k_w]`.
///
/// Used by: `include/lsi4_runtime.h`, `integrations/lsi4_hf/conv.py`, and C/C++ callers.
/// Calls: `clear_last_error`, `read_desc_safe`, `Lsi4Runtime::create_conv_plan`, `Box::into_raw`,
/// and `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_conv_plan_create(
    ctx: *mut Lsi4Runtime,
    desc: *const TensorRuntimeDesc,
    planes_ptr: *const c_void,
    planes_len: usize,
    aux_opt: *const Lsi4AuxTensors,
    shape: *const Lsi4Conv3dShapeC,
    mem_flags: u32,
) -> *mut Lsi4ConvPlan {
    clear_last_error();
    if ctx.is_null() || desc.is_null() || shape.is_null() {
        let _ = set_last_error("lsi4_conv_plan_create: null ctx, desc, or shape");
        return std::ptr::null_mut();
    }
    let rt = &*ctx;
    let d = match read_desc_safe_with_vk(
        desc,
        mem_flags,
        rt.hip.as_ref(),
        rt.vulkan.as_ref(),
        std::ptr::null_mut(),
    ) {
        Ok(v) => v,
        Err(e) => {
            let _ = set_last_error(e);
            return std::ptr::null_mut();
        }
    };
    let aux_ref = if aux_opt.is_null() {
        None
    } else {
        Some(&*aux_opt)
    };
    let shape_ref = &*shape;
    match rt.create_conv_plan(&d, planes_ptr, planes_len, aux_ref, shape_ref, mem_flags) {
        Ok(p) => Box::into_raw(Box::new(p)),
        Err(e) => {
            let _ = set_last_error(e);
            std::ptr::null_mut()
        }
    }
}

/// Execute a precompiled `Lsi4ConvPlan` across dynamic `(batch_size, d_in, h_in, w_in)` dimensions on
/// `hip_stream` using pure-integer RDNA 4 `im2col`, zero-unpack Matrix-Core GEMM, and `NHWC -> NCHW` transpose.
///
/// Used by: `include/lsi4_runtime.h`, `integrations/lsi4_hf/conv.py`, and C/C++ callers.
/// Calls: `clear_last_error`, `Lsi4Runtime::exec_conv_plan`, and `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_conv_plan_exec(
    ctx: *mut Lsi4Runtime,
    plan: *const Lsi4ConvPlan,
    x_ptr: *const c_void,
    y_ptr: *mut c_void,
    act_dtype: u8,
    out_dtype: u8,
    batch_size: u32,
    d_in: u32,
    h_in: u32,
    w_in: u32,
    mem_flags: u32,
    hip_stream: *mut c_void,
) -> i32 {
    clear_last_error();
    if ctx.is_null() || plan.is_null() {
        return set_last_error("lsi4_conv_plan_exec: null ctx or plan");
    }
    let rt = &*ctx;
    let p = &*plan;
    match rt.exec_conv_plan(
        p,
        x_ptr,
        y_ptr,
        act_dtype,
        out_dtype,
        batch_size,
        d_in,
        h_in,
        w_in,
        mem_flags,
        hip_stream,
    ) {
        Ok(()) => 0,
        Err(e) => set_last_error(e),
    }
}

/// Release an `Lsi4ConvPlan` handle previously created by `lsi4_conv_plan_create` (null-safe).
///
/// Used by: `include/lsi4_runtime.h`, `integrations/lsi4_hf/conv.py` destructors, and C/C++ callers.
/// Calls: `Box::from_raw` and `<Lsi4ConvPlan as Drop>::drop`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_conv_plan_free(plan: *mut Lsi4ConvPlan) {
    if !plan.is_null() {
        drop(Box::from_raw(plan));
    }
}

/// Execute a descriptor-level linear projection (`Y = X * W^T + bias`) from `64`-byte `desc` and `planes_ptr`.
///
/// Used by: C/C++/Python descriptor callers and `cli_and_abi_integration.rs`.
/// Calls: `clear_last_error`, `read_desc_safe`, `Lsi4Runtime::exec_linear_desc`, `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_exec_linear_desc(
    ctx: *mut Lsi4Runtime,
    desc: *const TensorRuntimeDesc,
    planes_ptr: *const c_void,
    planes_len: usize,
    aux_opt: *const Lsi4AuxTensors,
    x_ptr: *const c_void,
    y_ptr: *mut c_void,
    act_dtype: u8,
    out_dtype: u8,
    n_tokens: u32,
    mem_flags: u32,
    hip_stream: *mut c_void,
) -> i32 {
    clear_last_error();
    if ctx.is_null() {
        return set_last_error("lsi4_exec_linear_desc: ctx is null");
    }
    let rt = &*ctx;
    let d = match read_desc_safe_with_vk(
        desc,
        mem_flags,
        rt.hip.as_ref(),
        rt.vulkan.as_ref(),
        hip_stream,
    ) {
        Ok(v) => v,
        Err(e) => return set_last_error(e),
    };
    let aux = if aux_opt.is_null() {
        None
    } else {
        Some(&*aux_opt)
    };
    match rt.exec_linear_desc(
        &d,
        planes_ptr,
        planes_len,
        aux,
        x_ptr,
        y_ptr,
        act_dtype,
        out_dtype,
        n_tokens,
        mem_flags,
        hip_stream,
    ) {
        Ok(()) => 0,
        Err(e) => set_last_error(e),
    }
}

/// Execute a descriptor-level row-chunk linear slice directly into `[n_tokens, total_rows]` strided output
/// at column `row_offset` (`include/lsi4_runtime.h::lsi4_exec_linear_strided_desc`).
///
/// Used by: `include/lsi4_runtime.h`, `integrations/lsi4_hf/abi.py`, and
/// `engine/tests/runtime_parity/hipblaslt_wmma_and_telemetry.rs`.
/// Calls: `clear_last_error`, `read_desc_safe`, `Lsi4Runtime::exec_linear_strided_desc`, and `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_exec_linear_strided_desc(
    ctx: *mut Lsi4Runtime,
    desc: *const TensorRuntimeDesc,
    planes_ptr: *const c_void,
    planes_len: usize,
    aux_opt: *const Lsi4AuxTensors,
    x_ptr: *const c_void,
    y_ptr: *mut c_void,
    row_offset: u32,
    total_rows: u32,
    act_dtype: u8,
    out_dtype: u8,
    n_tokens: u32,
    mem_flags: u32,
    hip_stream: *mut c_void,
) -> i32 {
    clear_last_error();
    if ctx.is_null() {
        return set_last_error("lsi4_exec_linear_strided_desc: ctx is null");
    }
    let rt = &*ctx;
    let d = match read_desc_safe_with_vk(
        desc,
        mem_flags,
        rt.hip.as_ref(),
        rt.vulkan.as_ref(),
        hip_stream,
    ) {
        Ok(v) => v,
        Err(e) => return set_last_error(e),
    };
    let aux = if aux_opt.is_null() {
        None
    } else {
        Some(&*aux_opt)
    };
    match rt.exec_linear_strided_desc(
        &d,
        planes_ptr,
        planes_len,
        aux,
        x_ptr,
        y_ptr,
        row_offset,
        total_rows,
        act_dtype,
        out_dtype,
        n_tokens,
        mem_flags,
        hip_stream,
    ) {
        Ok(()) => 0,
        Err(e) => set_last_error(e),
    }
}

/// Execute a descriptor-level `ExactFunnel` language-model head projection (`lm_head`), optionally
/// writing surviving vocabulary candidate count into `*out_n_surv_opt`.
///
/// Used by: `integrations/lsi4_hf/linear.py` (`is_lm_head=True`) and `ExactFunnel` C-ABI tests.
/// Calls: `clear_last_error`, `read_desc_safe`, `Lsi4Runtime::exec_lm_head_funnel_desc`, `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_exec_lm_head_funnel_desc(
    ctx: *mut Lsi4Runtime,
    desc: *const TensorRuntimeDesc,
    planes_ptr: *const c_void,
    planes_len: usize,
    aux_opt: *const Lsi4AuxTensors,
    x_ptr: *const c_void,
    y_ptr: *mut c_void,
    act_dtype: u8,
    out_dtype: u8,
    n_tokens: u32,
    mem_flags: u32,
    hip_stream: *mut c_void,
    out_n_surv_opt: *mut u64,
) -> i32 {
    clear_last_error();
    if ctx.is_null() {
        return set_last_error("lsi4_exec_lm_head_funnel_desc: ctx is null");
    }
    let rt = &*ctx;
    let d = match read_desc_safe_with_vk(
        desc,
        mem_flags,
        rt.hip.as_ref(),
        rt.vulkan.as_ref(),
        hip_stream,
    ) {
        Ok(v) => v,
        Err(e) => return set_last_error(e),
    };
    let aux = if aux_opt.is_null() {
        None
    } else {
        Some(&*aux_opt)
    };
    let surv_ref = if out_n_surv_opt.is_null() {
        None
    } else {
        Some(&mut *out_n_surv_opt)
    };
    match rt.exec_lm_head_funnel_desc(
        &d,
        planes_ptr,
        planes_len,
        aux,
        x_ptr,
        y_ptr,
        act_dtype,
        out_dtype,
        n_tokens,
        mem_flags,
        hip_stream,
        surv_ref,
    ) {
        Ok(()) => 0,
        Err(e) => set_last_error(e),
    }
}

/// Execute a descriptor-level `O(1)` embedding gather (`Y[tok] = W[token_ids[tok]]`).
///
/// Used by: `integrations/lsi4_hf/embedding.py` and embedding C-ABI tests.
/// Calls: `clear_last_error`, `read_desc_safe`, `Lsi4Runtime::exec_embed_desc`, `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_exec_embed_desc(
    ctx: *mut Lsi4Runtime,
    desc: *const TensorRuntimeDesc,
    planes_ptr: *const c_void,
    planes_len: usize,
    aux_opt: *const Lsi4AuxTensors,
    token_ids_ptr: *const c_void,
    id_dtype: u8,
    y_ptr: *mut c_void,
    out_dtype: u8,
    n_tokens: u32,
    mem_flags: u32,
    hip_stream: *mut c_void,
) -> i32 {
    clear_last_error();
    if ctx.is_null() {
        return set_last_error("lsi4_exec_embed_desc: ctx is null");
    }
    let rt = &*ctx;
    let d = match read_desc_safe_with_vk(
        desc,
        mem_flags,
        rt.hip.as_ref(),
        rt.vulkan.as_ref(),
        hip_stream,
    ) {
        Ok(v) => v,
        Err(e) => return set_last_error(e),
    };
    let aux = if aux_opt.is_null() {
        None
    } else {
        Some(&*aux_opt)
    };
    match rt.exec_embed_desc(
        &d,
        planes_ptr,
        planes_len,
        aux,
        token_ids_ptr,
        id_dtype,
        y_ptr,
        out_dtype,
        n_tokens,
        mem_flags,
        hip_stream,
    ) {
        Ok(()) => 0,
        Err(e) => set_last_error(e),
    }
}

/// Execute a descriptor-level grouped Mixture-of-Experts (`MoE`) routed projection.
///
/// Used by: `integrations/lsi4_hf/moe_experts.py`, `integrations/lsi4_vllm/moe_method.py`, and MoE C-ABI tests.
/// Calls: `clear_last_error`, `read_desc_safe`, `Lsi4Runtime::exec_moe_grouped_desc`, `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_exec_moe_grouped_desc(
    ctx: *mut Lsi4Runtime,
    desc: *const TensorRuntimeDesc,
    planes_ptr: *const c_void,
    planes_len: usize,
    aux_opt: *const Lsi4AuxTensors,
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
) -> i32 {
    clear_last_error();
    if ctx.is_null() {
        return set_last_error("lsi4_exec_moe_grouped_desc: ctx is null");
    }
    let rt = &*ctx;
    let d = match read_desc_safe_with_vk(
        desc,
        mem_flags,
        rt.hip.as_ref(),
        rt.vulkan.as_ref(),
        hip_stream,
    ) {
        Ok(v) => v,
        Err(e) => return set_last_error(e),
    };
    let aux = if aux_opt.is_null() {
        None
    } else {
        Some(&*aux_opt)
    };
    match rt.exec_moe_grouped_desc(
        &d,
        planes_ptr,
        planes_len,
        aux,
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
    ) {
        Ok(()) => 0,
        Err(e) => set_last_error(e),
    }
}

/// Execute a 3-projection `SwiGLU` Mixture-of-Experts (`MoE`) layer from either stacked 3D weights
/// (`num_triplets == 1`) or `num_triplets` per-expert 2D `Lsi4MoeExpertTripletC` descriptors,
/// caching compiled device-resident `Lsi4MoeExpertsPlan` tables across steady-state GPU dispatches.
///
/// Used by: `include/lsi4_runtime.h`, `integrations/lsi4_hf/abi.py`, `integrations/c_abi_demo/lsi4_c_abi_demo.cpp`,
/// and `engine/tests/cli_and_abi_integration.rs`.
/// Calls: `clear_last_error`, `DecodedMoeProjC::from_c`, `DecodedMoeProjC::as_proj_input`,
/// `Lsi4Runtime::exec_moe_experts_swiglu_desc`, `hash_per_expert_triplets_u128`,
/// `Lsi4Runtime::create_moe_experts_plan_per_expert`, `Lsi4Runtime::exec_moe_experts_plan`,
/// and `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_exec_moe_experts(
    ctx: *mut Lsi4Runtime,
    triplets: *const Lsi4MoeExpertTripletC,
    num_triplets: u32,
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
) -> i32 {
    clear_last_error();
    if ctx.is_null() || triplets.is_null() || num_triplets == 0 {
        return set_last_error("lsi4_exec_moe_experts: null ctx/triplets or zero num_triplets");
    }
    let rt = &*ctx;
    if num_triplets == 1 {
        let t0 = &*triplets;
        let g = match DecodedMoeProjC::from_c(&t0.gate, rt, hip_stream) {
            Ok(v) => v,
            Err(e) => return set_last_error(e),
        };
        let u = match DecodedMoeProjC::from_c(&t0.up, rt, hip_stream) {
            Ok(v) => v,
            Err(e) => return set_last_error(e),
        };
        let d = match DecodedMoeProjC::from_c(&t0.down, rt, hip_stream) {
            Ok(v) => v,
            Err(e) => return set_last_error(e),
        };
        return match rt.exec_moe_experts_swiglu_desc(
            g.as_proj_input(),
            u.as_proj_input(),
            d.as_proj_input(),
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
        ) {
            Ok(()) => 0,
            Err(e) => set_last_error(e),
        };
    }

    let raw_slice = std::slice::from_raw_parts(triplets, num_triplets as usize);
    let mut decoded: Vec<(DecodedMoeProjC, DecodedMoeProjC, DecodedMoeProjC)> =
        Vec::with_capacity(raw_slice.len());
    for t in raw_slice {
        let g = match DecodedMoeProjC::from_c(&t.gate, rt, hip_stream) {
            Ok(v) => v,
            Err(e) => return set_last_error(e),
        };
        let u = match DecodedMoeProjC::from_c(&t.up, rt, hip_stream) {
            Ok(v) => v,
            Err(e) => return set_last_error(e),
        };
        let d = match DecodedMoeProjC::from_c(&t.down, rt, hip_stream) {
            Ok(v) => v,
            Err(e) => return set_last_error(e),
        };
        decoded.push((g, u, d));
    }

    if rt.active_backend == LSI4_BACKEND_HIP {
        if let Some(ref hip) = rt.hip {
            let allow_cache = (rt.opts.flags & 1) != 0;
            let key = hash_per_expert_triplets_u128(&decoded);
            if allow_cache {
                let hit = hip
                    .moe_plan_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&key)
                    .and_then(|a| Arc::clone(a).downcast::<Lsi4MoeExpertsPlan>().ok());
                if let Some(plan) = hit {
                    return match rt.exec_moe_experts_plan(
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
                    ) {
                        Ok(()) => 0,
                        Err(e) => set_last_error(e),
                    };
                }
            }
            let inputs: Vec<Lsi4MoeExpertTriplet<'_>> = decoded
                .iter()
                .map(|(g, u, d)| Lsi4MoeExpertTriplet {
                    gate: g.as_proj_input(),
                    up: u.as_proj_input(),
                    down: d.as_proj_input(),
                })
                .collect();
            let plan = match rt.create_moe_experts_plan_per_expert(&inputs) {
                Ok(p) => Arc::new(p),
                Err(e) => return set_last_error(e),
            };
            let res = rt.exec_moe_experts_plan(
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
            if !plan.device_expert_table_ptr().is_null() {
                if allow_cache {
                    hip.moe_plan_cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(key, plan);
                } else {
                    hip.retain_uncached_arc_on_stream(hip_stream, plan);
                }
            }
            return match res {
                Ok(()) => 0,
                Err(e) => set_last_error(e),
            };
        }
    } else if rt.active_backend == LSI4_BACKEND_VULKAN {
        if let Some(ref vk) = rt.vulkan {
            let allow_cache = (rt.opts.flags & 1) != 0;
            let key = hash_per_expert_triplets_u128(&decoded);
            if allow_cache {
                let hit = vk
                    .moe_plan_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&key)
                    .and_then(|a| Arc::clone(a).downcast::<Lsi4MoeExpertsPlan>().ok());
                if let Some(plan) = hit {
                    return match rt.exec_moe_experts_plan(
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
                    ) {
                        Ok(()) => 0,
                        Err(e) => set_last_error(e),
                    };
                }
            }
            let inputs: Vec<Lsi4MoeExpertTriplet<'_>> = decoded
                .iter()
                .map(|(g, u, d)| Lsi4MoeExpertTriplet {
                    gate: g.as_proj_input(),
                    up: u.as_proj_input(),
                    down: d.as_proj_input(),
                })
                .collect();
            let plan = match rt.create_moe_experts_plan_per_expert(&inputs) {
                Ok(p) => Arc::new(p),
                Err(e) => return set_last_error(e),
            };
            let res = rt.exec_moe_experts_plan(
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
            return match res {
                Ok(()) => 0,
                Err(e) => set_last_error(e),
            };
        }
    }

    let inputs: Vec<Lsi4MoeExpertTriplet<'_>> = decoded
        .iter()
        .map(|(g, u, d)| Lsi4MoeExpertTriplet {
            gate: g.as_proj_input(),
            up: u.as_proj_input(),
            down: d.as_proj_input(),
        })
        .collect();
    let plan = match rt.create_moe_experts_plan_per_expert(&inputs) {
        Ok(p) => p,
        Err(e) => return set_last_error(e),
    };
    match rt.exec_moe_experts_plan(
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
    ) {
        Ok(()) => 0,
        Err(e) => set_last_error(e),
    }
}

/// Reconstruct dense weights from descriptor `desc` and `planes_ptr` into `out_ptr`.
///
/// Used by: `integrations/lsi4_hf/abi.py` and dequantization parity tests.
/// Calls: `clear_last_error`, `read_desc_safe`, `Lsi4Runtime::dequant_desc`, `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_dequant_desc(
    ctx: *mut Lsi4Runtime,
    desc: *const TensorRuntimeDesc,
    planes_ptr: *const c_void,
    planes_len: usize,
    aux_opt: *const Lsi4AuxTensors,
    out_ptr: *mut c_void,
    out_dtype: u8,
    mem_flags: u32,
    hip_stream: *mut c_void,
) -> i32 {
    clear_last_error();
    if ctx.is_null() {
        return set_last_error("lsi4_dequant_desc: ctx is null");
    }
    let rt = &*ctx;
    let d = match read_desc_safe_with_vk(
        desc,
        mem_flags,
        rt.hip.as_ref(),
        rt.vulkan.as_ref(),
        hip_stream,
    ) {
        Ok(v) => v,
        Err(e) => return set_last_error(e),
    };
    let aux = if aux_opt.is_null() {
        None
    } else {
        Some(&*aux_opt)
    };
    match rt.dequant_desc(
        &d,
        planes_ptr,
        planes_len,
        aux,
        out_ptr,
        out_dtype,
        mem_flags,
        hip_stream,
    ) {
        Ok(()) => 0,
        Err(e) => set_last_error(e),
    }
}

/// Execute a descriptor-level grouped `Conv1d` / `Conv2d` / `Conv3d` projection (`Y[B, C_out, D_out, H_out, W_out]`)
/// over `X[B, C_in, D_in, H_in, W_in]` with zero runtime weight repacking or unpacking.
///
/// Used by: `include/lsi4_runtime.h`, `integrations/lsi4_hf/conv.py`, and parity tests.
/// Calls: `clear_last_error`, `read_desc_safe`, `Lsi4Runtime::exec_conv3d_desc`, and `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_exec_conv3d_desc(
    ctx: *mut Lsi4Runtime,
    desc: *const TensorRuntimeDesc,
    planes_ptr: *const c_void,
    planes_len: usize,
    aux_opt: *const Lsi4AuxTensors,
    shape: *const Lsi4Conv3dShapeC,
    x_ptr: *const c_void,
    y_ptr: *mut c_void,
    act_dtype: u8,
    out_dtype: u8,
    mem_flags: u32,
    hip_stream: *mut c_void,
) -> i32 {
    clear_last_error();
    if ctx.is_null() || desc.is_null() || shape.is_null() {
        return set_last_error("lsi4_exec_conv3d_desc: null ctx, desc, or shape");
    }
    let rt = &*ctx;
    let d = match read_desc_safe_with_vk(
        desc,
        mem_flags,
        rt.hip.as_ref(),
        rt.vulkan.as_ref(),
        hip_stream,
    ) {
        Ok(v) => v,
        Err(e) => return set_last_error(e),
    };
    let aux = if aux_opt.is_null() {
        None
    } else {
        Some(&*aux_opt)
    };
    let shape_ref = &*shape;
    match rt.exec_conv3d_desc(
        &d,
        planes_ptr,
        planes_len,
        aux,
        shape_ref,
        x_ptr,
        y_ptr,
        act_dtype,
        out_dtype,
        mem_flags,
        hip_stream,
    ) {
        Ok(()) => 0,
        Err(e) => set_last_error(e),
    }
}

/// Open a checkpoint directory, `.safetensors` shard, or `.lsi4` file into `*out_model`.
///
/// Used by: `integrations/c_abi_demo/lsi4_c_abi_demo.cpp` and `model_handles_and_block64.rs`.
/// Calls: `clear_last_error`, `CStr::from_ptr`, `Lsi4ModelHandle::open`, `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_model_open(
    path: *const c_char,
    opts: *const Lsi4RuntimeOpts,
    out_model: *mut *mut Lsi4ModelHandle,
) -> i32 {
    clear_last_error();
    if path.is_null() || out_model.is_null() {
        return set_last_error("lsi4_model_open: null argument");
    }
    let path_str = CStr::from_ptr(path).to_string_lossy();
    let opts_ref = if opts.is_null() { None } else { Some(&*opts) };
    match Lsi4ModelHandle::open(&path_str, opts_ref) {
        Ok(mh) => {
            *out_model = Box::into_raw(Box::new(mh));
            0
        }
        Err(e) => set_last_error(e),
    }
}

/// Close and free an `Lsi4ModelHandle` previously returned by `lsi4_model_open`.
///
/// Used by: `integrations/c_abi_demo/lsi4_c_abi_demo.cpp` and `model_handles_and_block64.rs`.
/// Calls: `Box::from_raw`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_model_close(model: *mut Lsi4ModelHandle) {
    if !model.is_null() {
        drop(Box::from_raw(model));
    }
}

/// Look up a named tensor inside `model`, writing a borrowed `*mut Lsi4TensorHandle` into `*out_tensor`
/// and optionally copying its `64`-byte `TensorRuntimeDesc` into `*out_desc_opt`.
///
/// Used by: `integrations/c_abi_demo/lsi4_c_abi_demo.cpp` and `model_handles_and_block64.rs`.
/// Calls: `clear_last_error`, `CStr::from_ptr`, `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_tensor_lookup(
    model: *mut Lsi4ModelHandle,
    name: *const c_char,
    out_tensor: *mut *mut Lsi4TensorHandle,
    out_desc_opt: *mut TensorRuntimeDesc,
) -> i32 {
    clear_last_error();
    if model.is_null() || name.is_null() || out_tensor.is_null() {
        return set_last_error("lsi4_tensor_lookup: null argument");
    }
    let m = &mut *model;
    let key = CStr::from_ptr(name).to_string_lossy();
    let lookup_name = key
        .strip_suffix(".lsi4_planes")
        .or_else(|| key.strip_suffix(".lsi4_desc"))
        .unwrap_or(&key);
    let Some(th) = m.tensors.get_mut(lookup_name) else {
        return set_last_error(format!("tensor '{}' not found", lookup_name));
    };
    if !out_desc_opt.is_null() {
        *out_desc_opt = th.desc;
    }
    *out_tensor = (&mut **th) as *mut Lsi4TensorHandle;
    0
}

/// Execute a `BF16 -> BF16` linear projection on `tensor` inside `model` using cached `OwnedModelAux`
/// and cached `Lsi4LinearPlan` (`0` per-call `.safetensors` companion disk reads).
///
/// Used by: `integrations/c_abi_demo/lsi4_c_abi_demo.cpp` and `model_handles_and_block64.rs`.
/// Calls: `Lsi4ModelHandle::get_or_build_tensor_linear_plan`, `Lsi4Runtime::exec_linear_plan_with_mem`,
/// `Lsi4ModelHandle::load_tensor_planes`, `Lsi4Runtime::exec_linear_desc`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_linear_exec_bf16(
    model: *mut Lsi4ModelHandle,
    tensor: *mut Lsi4TensorHandle,
    x_ptr: *const c_void,
    y_ptr: *mut c_void,
    n_tokens: u32,
    mem_flags: u32,
    hip_stream: *mut c_void,
) -> i32 {
    clear_last_error();
    if model.is_null() || tensor.is_null() {
        return set_last_error("lsi4_linear_exec_bf16: null handle");
    }
    let m = &*model;
    let th = &*tensor;
    match m.get_or_build_tensor_linear_plan(th) {
        Ok(Some(plan)) => {
            return match m.runtime.exec_linear_plan_with_mem(
                &plan,
                x_ptr,
                y_ptr,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tokens,
                mem_flags,
                hip_stream,
            ) {
                Ok(()) => 0,
                Err(e) => set_last_error(e),
            };
        }
        Ok(None) => {}
        Err(e) => return set_last_error(e),
    }
    let planes = match m.load_tensor_planes(th) {
        Ok(b) => b,
        Err(e) => return set_last_error(e),
    };
    match m.runtime.exec_linear_desc(
        &th.desc,
        planes.as_ptr() as *const c_void,
        planes.len(),
        th.aux_opt(),
        x_ptr,
        y_ptr,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16,
        n_tokens,
        mem_flags,
        hip_stream,
    ) {
        Ok(()) => 0,
        Err(e) => set_last_error(e),
    }
}

/// Execute an `F16 -> F16` linear projection on `tensor` inside `model` using cached `OwnedModelAux`
/// and cached `Lsi4LinearPlan` (`0` per-call `.safetensors` companion disk reads).
///
/// Used by: C/C++ model-handle callers (`include/lsi4_runtime.h::lsi4_linear_exec_f16`).
/// Calls: `Lsi4ModelHandle::get_or_build_tensor_linear_plan`, `Lsi4Runtime::exec_linear_plan_with_mem`,
/// `Lsi4ModelHandle::load_tensor_planes`, `Lsi4Runtime::exec_linear_desc`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_linear_exec_f16(
    model: *mut Lsi4ModelHandle,
    tensor: *mut Lsi4TensorHandle,
    x_ptr: *const c_void,
    y_ptr: *mut c_void,
    n_tokens: u32,
    mem_flags: u32,
    hip_stream: *mut c_void,
) -> i32 {
    clear_last_error();
    if model.is_null() || tensor.is_null() {
        return set_last_error("lsi4_linear_exec_f16: null handle");
    }
    let m = &*model;
    let th = &*tensor;
    match m.get_or_build_tensor_linear_plan(th) {
        Ok(Some(plan)) => {
            return match m.runtime.exec_linear_plan_with_mem(
                &plan,
                x_ptr,
                y_ptr,
                LSI4_DTYPE_F16,
                LSI4_DTYPE_F16,
                n_tokens,
                mem_flags,
                hip_stream,
            ) {
                Ok(()) => 0,
                Err(e) => set_last_error(e),
            };
        }
        Ok(None) => {}
        Err(e) => return set_last_error(e),
    }
    let planes = match m.load_tensor_planes(th) {
        Ok(b) => b,
        Err(e) => return set_last_error(e),
    };
    match m.runtime.exec_linear_desc(
        &th.desc,
        planes.as_ptr() as *const c_void,
        planes.len(),
        th.aux_opt(),
        x_ptr,
        y_ptr,
        LSI4_DTYPE_F16,
        LSI4_DTYPE_F16,
        n_tokens,
        mem_flags,
        hip_stream,
    ) {
        Ok(()) => 0,
        Err(e) => set_last_error(e),
    }
}

/// Execute an `F32 -> F32` linear projection on `tensor` inside `model` using cached `OwnedModelAux`
/// and cached `Lsi4LinearPlan` (`0` per-call `.safetensors` companion disk reads).
///
/// Used by: C/C++ model-handle callers (`include/lsi4_runtime.h::lsi4_linear_exec_f32`).
/// Calls: `Lsi4ModelHandle::get_or_build_tensor_linear_plan`, `Lsi4Runtime::exec_linear_plan_with_mem`,
/// `Lsi4ModelHandle::load_tensor_planes`, `Lsi4Runtime::exec_linear_desc`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_linear_exec_f32(
    model: *mut Lsi4ModelHandle,
    tensor: *mut Lsi4TensorHandle,
    x_ptr: *const c_void,
    y_ptr: *mut c_void,
    n_tokens: u32,
    mem_flags: u32,
    hip_stream: *mut c_void,
) -> i32 {
    clear_last_error();
    if model.is_null() || tensor.is_null() {
        return set_last_error("lsi4_linear_exec_f32: null handle");
    }
    let m = &*model;
    let th = &*tensor;
    match m.get_or_build_tensor_linear_plan(th) {
        Ok(Some(plan)) => {
            return match m.runtime.exec_linear_plan_with_mem(
                &plan,
                x_ptr,
                y_ptr,
                LSI4_DTYPE_F32,
                LSI4_DTYPE_F32,
                n_tokens,
                mem_flags,
                hip_stream,
            ) {
                Ok(()) => 0,
                Err(e) => set_last_error(e),
            };
        }
        Ok(None) => {}
        Err(e) => return set_last_error(e),
    }
    let planes = match m.load_tensor_planes(th) {
        Ok(b) => b,
        Err(e) => return set_last_error(e),
    };
    match m.runtime.exec_linear_desc(
        &th.desc,
        planes.as_ptr() as *const c_void,
        planes.len(),
        th.aux_opt(),
        x_ptr,
        y_ptr,
        LSI4_DTYPE_F32,
        LSI4_DTYPE_F32,
        n_tokens,
        mem_flags,
        hip_stream,
    ) {
        Ok(()) => 0,
        Err(e) => set_last_error(e),
    }
}

/// Execute a vocabulary embedding gather (`Y[tok] = W[token_ids[tok]]`) on `tensor` inside `model`
/// using cached `OwnedModelAux` and cached `Lsi4EmbedPlan` (`0` per-call `.safetensors` companion disk reads).
///
/// Used by: `integrations/c_abi_demo/lsi4_c_abi_demo.cpp` and model-handle tests.
/// Calls: `Lsi4ModelHandle::get_or_build_tensor_embed_plan`, `Lsi4Runtime::exec_embed_plan`,
/// `Lsi4ModelHandle::load_tensor_planes`, `Lsi4Runtime::exec_embed_desc`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_embed_gather(
    model: *mut Lsi4ModelHandle,
    tensor: *mut Lsi4TensorHandle,
    token_ids_ptr: *const c_void,
    id_dtype: u8,
    y_ptr: *mut c_void,
    out_dtype: u8,
    n_tokens: u32,
    mem_flags: u32,
    hip_stream: *mut c_void,
) -> i32 {
    clear_last_error();
    if model.is_null() || tensor.is_null() {
        return set_last_error("lsi4_embed_gather: null handle");
    }
    let m = &*model;
    let th = &*tensor;
    match m.get_or_build_tensor_embed_plan(th) {
        Ok(Some(plan)) => {
            return match m.runtime.exec_embed_plan(
                &plan,
                token_ids_ptr,
                id_dtype,
                y_ptr,
                out_dtype,
                n_tokens,
                mem_flags,
                hip_stream,
            ) {
                Ok(()) => 0,
                Err(e) => set_last_error(e),
            };
        }
        Ok(None) => {}
        Err(e) => return set_last_error(e),
    }
    let planes = match m.load_tensor_planes(th) {
        Ok(b) => b,
        Err(e) => return set_last_error(e),
    };
    match m.runtime.exec_embed_desc(
        &th.desc,
        planes.as_ptr() as *const c_void,
        planes.len(),
        th.aux_opt(),
        token_ids_ptr,
        id_dtype,
        y_ptr,
        out_dtype,
        n_tokens,
        mem_flags,
        hip_stream,
    ) {
        Ok(()) => 0,
        Err(e) => set_last_error(e),
    }
}

/// Execute an `ExactFunnel` language-model head projection on `tensor` inside `model` using cached
/// `OwnedModelAux` and cached `Lsi4LinearPlan` (`0` per-call `.safetensors` companion disk reads).
///
/// Used by: `integrations/c_abi_demo/lsi4_c_abi_demo.cpp` and model-handle tests.
/// Calls: `Lsi4ModelHandle::get_or_build_tensor_linear_plan`, `Lsi4Runtime::exec_lm_head_funnel_plan_with_mem`,
/// `Lsi4ModelHandle::load_tensor_planes`, `Lsi4Runtime::exec_lm_head_funnel_desc`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_lm_head_funnel(
    model: *mut Lsi4ModelHandle,
    tensor: *mut Lsi4TensorHandle,
    x_ptr: *const c_void,
    y_ptr: *mut c_void,
    act_dtype: u8,
    out_dtype: u8,
    n_tokens: u32,
    mem_flags: u32,
    hip_stream: *mut c_void,
    out_n_surv_opt: *mut u64,
) -> i32 {
    clear_last_error();
    if model.is_null() || tensor.is_null() {
        return set_last_error("lsi4_lm_head_funnel: null handle");
    }
    let m = &*model;
    let th = &*tensor;
    let surv_ref = if out_n_surv_opt.is_null() {
        None
    } else {
        Some(&mut *out_n_surv_opt)
    };
    match m.get_or_build_tensor_linear_plan(th) {
        Ok(Some(plan)) => {
            return match m.runtime.exec_lm_head_funnel_plan_with_mem(
                &plan,
                x_ptr,
                y_ptr,
                act_dtype,
                out_dtype,
                n_tokens,
                mem_flags,
                hip_stream,
                surv_ref,
            ) {
                Ok(()) => 0,
                Err(e) => set_last_error(e),
            };
        }
        Ok(None) => {}
        Err(e) => return set_last_error(e),
    }
    let planes = match m.load_tensor_planes(th) {
        Ok(b) => b,
        Err(e) => return set_last_error(e),
    };
    match m.runtime.exec_lm_head_funnel_desc(
        &th.desc,
        planes.as_ptr() as *const c_void,
        planes.len(),
        th.aux_opt(),
        x_ptr,
        y_ptr,
        act_dtype,
        out_dtype,
        n_tokens,
        mem_flags,
        hip_stream,
        surv_ref,
    ) {
        Ok(()) => 0,
        Err(e) => set_last_error(e),
    }
}

/// Execute a grouped Mixture-of-Experts (`MoE`) projection on `tensor` inside `model` borrowing
/// pre-cached `OwnedModelAux` (`0` per-call `.safetensors` companion disk reads).
///
/// Used by: C/C++ model-handle callers (`include/lsi4_runtime.h::lsi4_moe_grouped_exec`).
/// Calls: `Lsi4ModelHandle::load_tensor_planes`, `Lsi4TensorHandle::aux_opt`, `Lsi4Runtime::exec_moe_grouped_desc`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_moe_grouped_exec(
    model: *mut Lsi4ModelHandle,
    tensor: *mut Lsi4TensorHandle,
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
) -> i32 {
    clear_last_error();
    if model.is_null() || tensor.is_null() {
        return set_last_error("lsi4_moe_grouped_exec: null handle");
    }
    let m = &*model;
    let th = &*tensor;
    match m.get_or_build_tensor_moe_grouped_plan(th) {
        Ok(Some(plan)) => {
            return match m.runtime.exec_moe_grouped_plan(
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
            ) {
                Ok(()) => 0,
                Err(e) => set_last_error(e),
            };
        }
        Ok(None) => {}
        Err(e) => return set_last_error(e),
    }
    let planes = match m.load_tensor_planes(th) {
        Ok(b) => b,
        Err(e) => return set_last_error(e),
    };
    match m.runtime.exec_moe_grouped_desc(
        &th.desc,
        planes.as_ptr() as *const c_void,
        planes.len(),
        th.aux_opt(),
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
    ) {
        Ok(()) => 0,
        Err(e) => set_last_error(e),
    }
}

/// Pre-build and cache device-resident `Lsi4MoeExpertPtrs` tables for all Mixture-of-Experts
/// layers discovered in `model` at load time, writing the compiled plan count into `*out_num_plans_opt`.
///
/// Used by: `include/lsi4_runtime.h`, `integrations/lsi4_hf/abi.py`, `integrations/c_abi_demo/lsi4_c_abi_demo.cpp`,
/// and `engine/tests/cli_and_abi_integration.rs`.
/// Calls: `clear_last_error`, `Lsi4ModelHandle::prebuild_all_moe_plans`, and `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_model_prebuild_moe_plans(
    model: *mut Lsi4ModelHandle,
    out_num_plans_opt: *mut u32,
) -> i32 {
    clear_last_error();
    if model.is_null() {
        return set_last_error("lsi4_model_prebuild_moe_plans: model is null");
    }
    let m = &*model;
    match m.prebuild_all_moe_plans() {
        Ok(cnt) => {
            if !out_num_plans_opt.is_null() {
                *out_num_plans_opt = cnt as u32;
            }
            0
        }
        Err(e) => set_last_error(e),
    }
}

/// Execute a 4-launch `SwiGLU` Mixture-of-Experts layer identified by `layer_prefix` inside `model`
/// using its cached device-resident `Lsi4MoeExpertsPlan`.
///
/// Used by: `include/lsi4_runtime.h`, `integrations/lsi4_hf/abi.py`, `integrations/c_abi_demo/lsi4_c_abi_demo.cpp`,
/// and `engine/tests/cli_and_abi_integration.rs`.
/// Calls: `clear_last_error`, `CStr::from_ptr`, `Lsi4ModelHandle::exec_moe_layer`, and `set_last_error`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_model_exec_moe_layer(
    model: *mut Lsi4ModelHandle,
    layer_prefix: *const c_char,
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
) -> i32 {
    clear_last_error();
    if model.is_null() || layer_prefix.is_null() {
        return set_last_error("lsi4_model_exec_moe_layer: null model or layer_prefix");
    }
    let m = &*model;
    let pfx = CStr::from_ptr(layer_prefix).to_string_lossy();
    match m.exec_moe_layer(
        &pfx,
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
    ) {
        Ok(()) => 0,
        Err(e) => set_last_error(e),
    }
}

/// Reconstruct dense weights of `tensor` inside `model` into `out_ptr` borrowing pre-cached
/// `OwnedModelAux` (`0` per-call `.safetensors` companion disk reads).
///
/// Used by: `integrations/c_abi_demo/lsi4_c_abi_demo.cpp` and `model_handles_and_block64.rs`.
/// Calls: `Lsi4ModelHandle::load_tensor_planes`, `Lsi4TensorHandle::aux_opt`, `Lsi4Runtime::dequant_desc`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_dequant_tensor(
    model: *mut Lsi4ModelHandle,
    tensor: *mut Lsi4TensorHandle,
    out_ptr: *mut c_void,
    out_dtype: u8,
    mem_flags: u32,
    hip_stream: *mut c_void,
) -> i32 {
    clear_last_error();
    if model.is_null() || tensor.is_null() {
        return set_last_error("lsi4_dequant_tensor: null handle");
    }
    let m = &*model;
    let th = &*tensor;
    let planes = match m.load_tensor_planes(th) {
        Ok(b) => b,
        Err(e) => return set_last_error(e),
    };
    match m.runtime.dequant_desc(
        &th.desc,
        planes.as_ptr() as *const c_void,
        planes.len(),
        th.aux_opt(),
        out_ptr,
        out_dtype,
        mem_flags,
        hip_stream,
    ) {
        Ok(()) => 0,
        Err(e) => set_last_error(e),
    }
}

// ============================================================================
// 10. Backend-Agnostic Full-Model Engine Runner C-ABI (`Vulkan` + `HIP`)
// ============================================================================

/// Open a full-model runner from `model_dir` on `backend_pref` (`LSI4_BACKEND_VULKAN` or
/// `LSI4_BACKEND_HIP`). Returns null on error (inspect `lsi4_last_error()`).
///
/// Used by: `integrations/lsi4_hf/engine_runner.py` and C/C++ callers.
/// Calls: `Lsi4ModelRunner::open`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_model_runner_create(
    model_dir: *const c_char,
    backend_pref: u32,
    max_seq_len: u32,
    vram_budget_bytes: u64,
) -> *mut Lsi4ModelRunner {
    clear_last_error();
    if model_dir.is_null() {
        let _ = set_last_error("lsi4_model_runner_create: model_dir is null");
        return std::ptr::null_mut();
    }
    let dir_str = match CStr::from_ptr(model_dir).to_str() {
        Ok(s) => s,
        Err(e) => {
            let _ = set_last_error(format!("lsi4_model_runner_create: invalid utf8 path: {}", e));
            return std::ptr::null_mut();
        }
    };
    match Lsi4ModelRunner::open(
        std::path::Path::new(dir_str),
        backend_pref,
        max_seq_len,
        vram_budget_bytes,
    ) {
        Ok(r) => Box::into_raw(Box::new(r)),
        Err(e) => {
            let _ = set_last_error(e);
            std::ptr::null_mut()
        }
    }
}

/// Destroy an `Lsi4ModelRunner` handle created by `lsi4_model_runner_create` (null-safe).
///
/// Used by: `integrations/lsi4_hf/engine_runner.py` and C/C++ callers.
/// Calls: `Box::from_raw`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_model_runner_destroy(runner: *mut Lsi4ModelRunner) {
    if !runner.is_null() {
        drop(Box::from_raw(runner));
    }
}

/// Copy the 64-byte `Lsi4ModelRunnerInfo` metadata record from `runner` into `*out_info`.
///
/// Used by: `integrations/lsi4_hf/engine_runner.py`.
/// Calls: `Lsi4ModelRunner::info`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_model_runner_info(
    runner: *const Lsi4ModelRunner,
    out_info: *mut Lsi4ModelRunnerInfo,
) -> i32 {
    clear_last_error();
    if runner.is_null() || out_info.is_null() {
        return set_last_error("lsi4_model_runner_info: null runner or out_info");
    }
    *out_info = (*runner).info();
    0
}

/// Reset runtime telemetry counters owned by `runner` to zero.
///
/// Used by: `integrations/lsi4_hf/engine_runner.py`.
/// Calls: `Lsi4ModelRunner::reset_telemetry`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_model_runner_reset_telemetry(
    runner: *const Lsi4ModelRunner,
) -> i32 {
    clear_last_error();
    if runner.is_null() {
        return set_last_error("lsi4_model_runner_reset_telemetry: null runner");
    }
    (*runner).reset_telemetry();
    0
}

/// Snapshot runtime telemetry counters owned by `runner` into `*out_telemetry`.
///
/// Used by: `integrations/lsi4_hf/engine_runner.py`.
/// Calls: `Lsi4ModelRunner::get_telemetry`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_model_runner_get_telemetry(
    runner: *const Lsi4ModelRunner,
    out_telemetry: *mut Lsi4RuntimeTelemetry,
) -> i32 {
    clear_last_error();
    if runner.is_null() || out_telemetry.is_null() {
        return set_last_error("lsi4_model_runner_get_telemetry: null runner or out_telemetry");
    }
    *out_telemetry = (*runner).get_telemetry();
    0
}

/// Execute prompt prefill and greedy autoregressive decoding on GPU (`0` intra-layer host syncs).
///
/// Used by: `integrations/lsi4_hf/engine_runner.py`.
/// Calls: `Lsi4ModelRunner::generate_greedy`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_model_runner_generate_greedy(
    runner: *const Lsi4ModelRunner,
    prompt_ids: *const u32,
    prompt_len: u32,
    max_new_tokens: u32,
    use_graph: u32,
    out_tokens: *mut u32,
    out_first_logits_f32_opt: *mut f32,
    out_prefill_ms_opt: *mut f64,
    out_decode_ms_opt: *mut f64,
) -> i32 {
    clear_last_error();
    if runner.is_null() || prompt_ids.is_null() || (max_new_tokens > 0 && out_tokens.is_null()) {
        return set_last_error("lsi4_model_runner_generate_greedy: null pointer argument");
    }
    let pids = std::slice::from_raw_parts(prompt_ids, prompt_len as usize);
    let want_logits = !out_first_logits_f32_opt.is_null();
    match (*runner).generate_greedy(pids, max_new_tokens, use_graph != 0, want_logits) {
        Ok(res) => {
            if max_new_tokens > 0 {
                let dst = std::slice::from_raw_parts_mut(out_tokens, max_new_tokens as usize);
                dst.copy_from_slice(&res.generated_tokens[..max_new_tokens as usize]);
            }
            if let Some(logits) = res.first_step_logits {
                if !out_first_logits_f32_opt.is_null() {
                    let dst = std::slice::from_raw_parts_mut(out_first_logits_f32_opt, logits.len());
                    dst.copy_from_slice(&logits);
                }
            }
            if !out_prefill_ms_opt.is_null() {
                *out_prefill_ms_opt = res.prefill_ms;
            }
            if !out_decode_ms_opt.is_null() {
                *out_decode_ms_opt = res.decode_ms;
            }
            0
        }
        Err(e) => set_last_error(e),
    }
}

/// Measure warmed single-token decode throughput (`tok/s`) using Eager or Graph replay.
///
/// Used by: `integrations/lsi4_hf/engine_runner.py`.
/// Calls: `Lsi4ModelRunner::benchmark_decode`.
#[no_mangle]
pub unsafe extern "C" fn lsi4_model_runner_benchmark_decode(
    runner: *const Lsi4ModelRunner,
    prompt_ids: *const u32,
    prompt_len: u32,
    gen_tokens: u32,
    warmup_ms: u32,
    min_iters: u32,
    use_graph: u32,
    out_tok_s: *mut f64,
    out_mean_tok_s_opt: *mut f64,
    out_median_iter_ms_opt: *mut f64,
) -> i32 {
    clear_last_error();
    if runner.is_null() || prompt_ids.is_null() || out_tok_s.is_null() {
        return set_last_error("lsi4_model_runner_benchmark_decode: null pointer argument");
    }
    let pids = std::slice::from_raw_parts(prompt_ids, prompt_len as usize);
    match (*runner).benchmark_decode(pids, gen_tokens, warmup_ms, min_iters, use_graph != 0) {
        Ok(res) => {
            *out_tok_s = res.tok_per_sec;
            if !out_mean_tok_s_opt.is_null() {
                *out_mean_tok_s_opt = res.mean_tok_per_sec;
            }
            if !out_median_iter_ms_opt.is_null() {
                *out_median_iter_ms_opt = res.median_iter_ms;
            }
            0
        }
        Err(e) => set_last_error(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::dtypes::{LSI4_DTYPE_I8};
    use crate::common::gpu_abi_layout::{DESC_FLAG_IS_PASSTHROUGH, LSI4_BACKEND_CPU};

    /// Verify C-ABI fixed-size structure byte sizes/offsets (`64`/`32`/`96`/`56`/`40`/`120` bytes),
    /// null-pointer error guards, and CPU execution of `lsi4_exec_moe_experts`,
    /// `lsi4_moe_grouped_plan_*`, and `lsi4_moe_experts_plan_*`.
    #[test]
    fn test_c_abi_moe_struct_layouts_and_cpu_lifecycle() {
        assert_eq!(size_of::<TensorRuntimeDesc>(), 64);
        assert_eq!(size_of::<Lsi4RuntimeOpts>(), 32);
        assert_eq!(size_of::<Lsi4AuxTensors>(), 96);
        assert_eq!(size_of::<Lsi4RuntimeTelemetry>(), 56);
        assert_eq!(size_of::<Lsi4MoeProjInputC>(), LSI4_MOE_PROJ_INPUT_SIZE as usize);
        assert_eq!(size_of::<Lsi4MoeExpertTripletC>(), LSI4_MOE_EXPERT_TRIPLET_SIZE as usize);
        assert_eq!(offset_of!(Lsi4MoeProjInputC, desc), 0);
        assert_eq!(offset_of!(Lsi4MoeProjInputC, planes_ptr), 8);
        assert_eq!(offset_of!(Lsi4MoeProjInputC, planes_len), 16);
        assert_eq!(offset_of!(Lsi4MoeProjInputC, aux_opt), 24);
        assert_eq!(offset_of!(Lsi4MoeProjInputC, mem_flags), 32);
        assert_eq!(offset_of!(Lsi4MoeProjInputC, reserved), 36);
        assert_eq!(offset_of!(Lsi4MoeExpertTripletC, gate), 0);
        assert_eq!(offset_of!(Lsi4MoeExpertTripletC, up), 40);
        assert_eq!(offset_of!(Lsi4MoeExpertTripletC, down), 80);

        unsafe {
            assert!(lsi4_moe_grouped_plan_create(
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
            )
            .is_null());
            assert!(lsi4_moe_experts_plan_create_stacked(
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
            )
            .is_null());
            assert!(lsi4_moe_experts_plan_create_per_expert(
                std::ptr::null_mut(),
                std::ptr::null(),
                0,
            )
            .is_null());
            assert_eq!(
                lsi4_exec_moe_experts(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    1,
                    1,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                ),
                -1
            );
            assert_eq!(
                lsi4_model_prebuild_moe_plans(std::ptr::null_mut(), std::ptr::null_mut()),
                -1
            );
            assert_eq!(
                lsi4_model_exec_moe_layer(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    1,
                    1,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                ),
                -1
            );
            lsi4_moe_grouped_plan_free(std::ptr::null_mut());
            lsi4_moe_experts_plan_free(std::ptr::null_mut());

            let mut opts = Lsi4RuntimeOpts::default();
            opts.backend_pref = LSI4_BACKEND_CPU;
            let mut ctx: *mut Lsi4Runtime = std::ptr::null_mut();
            assert_eq!(lsi4_runtime_create(&opts, &mut ctx), 0);
            assert!(!ctx.is_null());

            let e = 2usize;
            let inter = 16usize;
            let hid = 64usize;
            let n_tok = 2usize;
            let top_k = 2usize;
            let w_g: Vec<i8> = (0..(e * inter * hid))
                .map(|i| ((i % 5) as i8) - 2)
                .collect();
            let w_u: Vec<i8> = (0..(e * inter * hid))
                .map(|i| (((i * 3 + 1) % 5) as i8) - 2)
                .collect();
            let w_d: Vec<i8> = (0..(e * hid * inter))
                .map(|i| (((i * 7 + 2) % 5) as i8) - 2)
                .collect();

            let make_desc = |m: usize, k: usize, ne: usize| -> TensorRuntimeDesc {
                let mut d = TensorRuntimeDesc::default();
                d.native_dtype = LSI4_DTYPE_I8;
                d.flags = DESC_FLAG_IS_PASSTHROUGH;
                d.m_rows = m as u32;
                d.k_cols = k as u32;
                d.num_experts = ne as u32;
                d.tensor_scale_secondary = 0.0625;
                d.planes_byte_len = (ne * m * k) as u64;
                d
            };
            let gd_st = make_desc(inter, hid, e);
            let ud_st = make_desc(inter, hid, e);
            let dd_st = make_desc(hid, inter, e);

            let stacked_triplet = Lsi4MoeExpertTripletC {
                gate: Lsi4MoeProjInputC {
                    desc: &gd_st,
                    planes_ptr: w_g.as_ptr() as *const c_void,
                    planes_len: w_g.len() as u64,
                    aux_opt: std::ptr::null(),
                    mem_flags: LSI4_MEM_ALL_HOST,
                    reserved: 0,
                },
                up: Lsi4MoeProjInputC {
                    desc: &ud_st,
                    planes_ptr: w_u.as_ptr() as *const c_void,
                    planes_len: w_u.len() as u64,
                    aux_opt: std::ptr::null(),
                    mem_flags: LSI4_MEM_ALL_HOST,
                    reserved: 0,
                },
                down: Lsi4MoeProjInputC {
                    desc: &dd_st,
                    planes_ptr: w_d.as_ptr() as *const c_void,
                    planes_len: w_d.len() as u64,
                    aux_opt: std::ptr::null(),
                    mem_flags: LSI4_MEM_ALL_HOST,
                    reserved: 0,
                },
            };

            let gd_pe = make_desc(inter, hid, 1);
            let ud_pe = make_desc(inter, hid, 1);
            let dd_pe = make_desc(hid, inter, 1);
            let per_expert_triplets: Vec<Lsi4MoeExpertTripletC> = (0..e)
                .map(|eid| Lsi4MoeExpertTripletC {
                    gate: Lsi4MoeProjInputC {
                        desc: &gd_pe,
                        planes_ptr: w_g[eid * inter * hid..].as_ptr() as *const c_void,
                        planes_len: (inter * hid) as u64,
                        aux_opt: std::ptr::null(),
                        mem_flags: LSI4_MEM_ALL_HOST,
                        reserved: 0,
                    },
                    up: Lsi4MoeProjInputC {
                        desc: &ud_pe,
                        planes_ptr: w_u[eid * inter * hid..].as_ptr() as *const c_void,
                        planes_len: (inter * hid) as u64,
                        aux_opt: std::ptr::null(),
                        mem_flags: LSI4_MEM_ALL_HOST,
                        reserved: 0,
                    },
                    down: Lsi4MoeProjInputC {
                        desc: &dd_pe,
                        planes_ptr: w_d[eid * hid * inter..].as_ptr() as *const c_void,
                        planes_len: (hid * inter) as u64,
                        aux_opt: std::ptr::null(),
                        mem_flags: LSI4_MEM_ALL_HOST,
                        reserved: 0,
                    },
                })
                .collect();

            let x_f32: Vec<f32> = (0..(n_tok * hid))
                .map(|i| ((i % 5) as f32 - 2.0) * 0.25)
                .collect();
            let eids: [i32; 4] = [1, 0, 0, 1];
            let ews: [f32; 4] = [0.75, 0.25, 0.5, 0.5];
            let mut y_st = vec![0.0f32; n_tok * hid];
            let mut y_pe = vec![0.0f32; n_tok * hid];
            let mut y_plan_st = vec![0.0f32; n_tok * hid];
            let mut y_plan_pe = vec![0.0f32; n_tok * hid];

            assert_eq!(
                lsi4_exec_moe_experts(
                    ctx,
                    &stacked_triplet,
                    1,
                    x_f32.as_ptr() as *const c_void,
                    eids.as_ptr() as *const c_void,
                    ews.as_ptr() as *const c_void,
                    y_st.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_F32,
                    LSI4_DTYPE_F32,
                    n_tok as u32,
                    top_k as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                ),
                0
            );
            assert_eq!(
                lsi4_exec_moe_experts(
                    ctx,
                    per_expert_triplets.as_ptr(),
                    e as u32,
                    x_f32.as_ptr() as *const c_void,
                    eids.as_ptr() as *const c_void,
                    ews.as_ptr() as *const c_void,
                    y_pe.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_F32,
                    LSI4_DTYPE_F32,
                    n_tok as u32,
                    top_k as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                ),
                0
            );

            let plan_st = lsi4_moe_experts_plan_create_stacked(
                ctx,
                &stacked_triplet.gate,
                &stacked_triplet.up,
                &stacked_triplet.down,
            );
            assert!(!plan_st.is_null());
            let plan_pe = lsi4_moe_experts_plan_create_per_expert(
                ctx,
                per_expert_triplets.as_ptr(),
                e as u32,
            );
            assert!(!plan_pe.is_null());

            assert_eq!(
                lsi4_moe_experts_plan_exec(
                    ctx,
                    plan_st,
                    x_f32.as_ptr() as *const c_void,
                    eids.as_ptr() as *const c_void,
                    ews.as_ptr() as *const c_void,
                    y_plan_st.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_F32,
                    LSI4_DTYPE_F32,
                    n_tok as u32,
                    top_k as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                ),
                0
            );
            assert_eq!(
                lsi4_moe_experts_plan_exec(
                    ctx,
                    plan_pe,
                    x_f32.as_ptr() as *const c_void,
                    eids.as_ptr() as *const c_void,
                    ews.as_ptr() as *const c_void,
                    y_plan_pe.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_F32,
                    LSI4_DTYPE_F32,
                    n_tok as u32,
                    top_k as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                ),
                0
            );

            for idx in 0..(n_tok * hid) {
                assert_eq!(y_st[idx].to_bits(), y_plan_st[idx].to_bits());
                assert_eq!(y_pe[idx].to_bits(), y_plan_pe[idx].to_bits());
                assert!((y_st[idx] - y_pe[idx]).abs() <= 1e-6);
            }

            let gplan = lsi4_moe_grouped_plan_create(
                ctx,
                &gd_st,
                w_g.as_ptr() as *const c_void,
                w_g.len(),
                std::ptr::null(),
                LSI4_MEM_ALL_HOST,
            );
            assert!(!gplan.is_null());
            let mut y_gp = vec![0.0f32; n_tok * inter];
            assert_eq!(
                lsi4_moe_grouped_plan_exec(
                    ctx,
                    gplan,
                    x_f32.as_ptr() as *const c_void,
                    eids.as_ptr() as *const c_void,
                    ews.as_ptr() as *const c_void,
                    y_gp.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_F32,
                    LSI4_DTYPE_F32,
                    n_tok as u32,
                    top_k as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                ),
                0
            );

            lsi4_moe_grouped_plan_free(gplan);
            lsi4_moe_experts_plan_free(plan_pe);
            lsi4_moe_experts_plan_free(plan_st);
            lsi4_runtime_destroy(ctx);
        }
    }

    /// Verify `80`-byte `Lsi4Conv3dShapeC` C-ABI layout, null-pointer guards, and end-to-end
    /// `lsi4_conv_plan_create` / `lsi4_conv_plan_exec` / `lsi4_exec_conv3d_desc` / `lsi4_conv_plan_free`
    /// parity across standard (`groups == 1`) and grouped (`groups == 2`) convolutions.
    #[test]
    fn test_c_abi_conv_plan_and_desc_lifecycle() {
        use crate::common::gpu_abi_layout::{
            TensorRole, LSI4_CONV3D_SHAPE_SIZE, LSI4_CONV_PAD_ZERO,
        };

        assert_eq!(
            size_of::<Lsi4Conv3dShapeC>(),
            LSI4_CONV3D_SHAPE_SIZE as usize
        );
        unsafe {
            assert!(lsi4_conv_plan_create(
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null(),
                0,
            )
            .is_null());
            lsi4_conv_plan_free(std::ptr::null_mut());

            let mut opts = Lsi4RuntimeOpts::default();
            lsi4_runtime_opts_default(&mut opts);
            opts.backend_pref = LSI4_BACKEND_CPU;
            let mut ctx: *mut Lsi4Runtime = std::ptr::null_mut();
            assert_eq!(lsi4_runtime_create(&opts, &mut ctx), 0);
            assert!(!ctx.is_null());

            // Grouped 2D convolution: B=2, C_in=4, C_out=32, G=2, H=5, W=6, K=(3,3), stride=(2,1), pad=(1,1), dil=(1,2)
            let shape = Lsi4Conv3dShapeC {
                batch_size: 2,
                in_channels: 4,
                out_channels: 32,
                groups: 2,
                d_in: 1,
                h_in: 5,
                w_in: 6,
                k_d: 1,
                k_h: 3,
                k_w: 3,
                stride_d: 1,
                stride_h: 2,
                stride_w: 1,
                pad_d: 0,
                pad_h: 1,
                pad_w: 1,
                dil_d: 1,
                dil_h: 1,
                dil_w: 2,
                padding_mode: LSI4_CONV_PAD_ZERO,
            };
            let c_in_g = (shape.in_channels / shape.groups) as usize;
            let k_patch = c_in_g * 3 * 3;
            let w_f32: Vec<f32> = (0..(32 * k_patch))
                .map(|i| (((i * 17 + 5) % 29) as f32 - 14.0) * 0.125)
                .collect();
            let w_bytes: &[u8] = bytemuck::cast_slice(&w_f32);
            let bias_f32: Vec<f32> = (0..32).map(|c| (c as f32 - 15.5) * 0.0625).collect();

            let mut desc = TensorRuntimeDesc::default();
            desc.role = TensorRole::Conv1dWeight as u8;
            desc.flags = DESC_FLAG_IS_PASSTHROUGH;
            desc.native_dtype = LSI4_DTYPE_F32;
            desc.num_experts = 1;
            desc.m_rows = 32;
            desc.k_cols = k_patch as u32;
            desc.planes_byte_len = w_bytes.len() as u64;

            let mut aux = Lsi4AuxTensors::default();
            lsi4_aux_tensors_default(&mut aux);
            aux.bias_ptr = bias_f32.as_ptr() as *const c_void;
            aux.bias_dtype = LSI4_DTYPE_F32;

            let x_f32: Vec<f32> = (0..(2 * 4 * 5 * 6))
                .map(|i| (((i * 13 + 3) % 23) as f32 - 11.0) * 0.25)
                .collect();
            let h_out = ((5 + 2 - 3) / 2) + 1; // 3
            let w_out = ((6 + 2 - 5) / 1) + 1; // 4
            let mut y_plan = vec![0.0f32; 2 * 32 * h_out * w_out];
            let mut y_desc = vec![0.0f32; 2 * 32 * h_out * w_out];

            // Create with unbound dynamic spatial dims (0) and override in lsi4_conv_plan_exec.
            let mut template_shape = shape;
            template_shape.batch_size = 0;
            template_shape.d_in = 0;
            template_shape.h_in = 0;
            template_shape.w_in = 0;
            let cplan = lsi4_conv_plan_create(
                ctx,
                &desc,
                w_bytes.as_ptr() as *const c_void,
                w_bytes.len(),
                &aux,
                &template_shape,
                LSI4_MEM_ALL_HOST,
            );
            assert!(!cplan.is_null());
            assert_eq!(
                lsi4_conv_plan_exec(
                    ctx,
                    cplan,
                    x_f32.as_ptr() as *const c_void,
                    y_plan.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_F32,
                    LSI4_DTYPE_F32,
                    2,
                    1,
                    5,
                    6,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                ),
                0
            );
            assert_eq!(
                lsi4_exec_conv3d_desc(
                    ctx,
                    &desc,
                    w_bytes.as_ptr() as *const c_void,
                    w_bytes.len(),
                    &aux,
                    &shape,
                    x_f32.as_ptr() as *const c_void,
                    y_desc.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_F32,
                    LSI4_DTYPE_F32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                ),
                0
            );

            // Explicit direct reference convolution check.
            for b in 0..2usize {
                for g in 0..2usize {
                    for mg in 0..16usize {
                        let oc = g * 16 + mg;
                        for oh in 0..h_out {
                            for ow in 0..w_out {
                                let mut acc = bias_f32[oc];
                                for icg in 0..2usize {
                                    let ic = g * 2 + icg;
                                    for kh in 0..3usize {
                                        for kw in 0..3usize {
                                            let ih = (oh * 2 + kh) as isize - 1;
                                            let iw = (ow * 1 + kw * 2) as isize - 1;
                                            if ih >= 0 && ih < 5 && iw >= 0 && iw < 6 {
                                                let xv = x_f32[((b * 4 + ic) * 5 + ih as usize) * 6
                                                    + iw as usize];
                                                let wv = w_f32
                                                    [oc * k_patch + (icg * 3 + kh) * 3 + kw];
                                                acc += xv * wv;
                                            }
                                        }
                                    }
                                }
                                let idx = ((b * 32 + oc) * h_out + oh) * w_out + ow;
                                assert_eq!(y_plan[idx].to_bits(), y_desc[idx].to_bits());
                                assert!((y_plan[idx] - acc).abs() <= 1e-5);
                            }
                        }
                    }
                }
            }

            lsi4_conv_plan_free(cplan);
            lsi4_runtime_destroy(ctx);
        }
    }
}

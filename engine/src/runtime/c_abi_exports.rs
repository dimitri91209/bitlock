// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Exported `libbitlock` C Application Binary Interface (`C-ABI`) entrypoints matching
//! `include/bitlock_runtime.h`.
//!
//! Ordered chronologically in call lifecycle order:
//! 1. Thread-local error reporting (`bitlock_last_error` plus internal `set_last_error` / `clear_last_error`).
//! 2. Full-model runner lifecycle (`bitlock_model_runner_create`, `bitlock_model_runner_destroy`).
//! 3. Runner metadata, sampling defaults, and telemetry inspection (`bitlock_model_runner_info`,
//!    `bitlock_model_runner_sampling_defaults`, `bitlock_model_runner_reset_telemetry`,
//!    `bitlock_model_runner_get_telemetry`).
//! 4. Greedy/stochastic generation and decode throughput benchmarking (`bitlock_model_runner_generate`,
//!    `bitlock_model_runner_generate_greedy`, `bitlock_model_runner_benchmark_decode`).
//!
//! Used by: External C/C++ callers (`include/bitlock_runtime.h`) and Python `ctypes` bindings
//! (`integrations/bitlock/engine_runner.py`).
//! Calls: `crate::common::{prng, sampling_config}` and
//! `crate::runtime::model_runner::{BitLockModelRunner, BitLockModelRunnerInfo, BitLockRuntimeTelemetry}`.

use crate::common::prng::next_fallback_sampling_seed;
use crate::common::sampling_config::{
    BitLockSamplingDefaults, BitLockSamplingOptions, SamplingParamOverrides,
    BITLOCK_FINISH_REASON_LENGTH, BITLOCK_SAMPLING_OVERRIDE_USE_SELF_SPEC,
};
use crate::runtime::model_runner::{
    BitLockModelRunner, BitLockModelRunnerInfo, BitLockRuntimeTelemetry,
};
use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::path::Path;

// ============================================================================
// 1. Thread-Local Error Reporting
// ============================================================================

thread_local! {
    /// Thread-local null-terminated UTF-8 buffer backing `bitlock_last_error()`.
    static LAST_ERR_CSTRING: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

/// Store human-readable error message `message` (replacing interior NUL bytes with spaces) in
/// `LAST_ERR_CSTRING` and return the canonical C-ABI failure status `-1`.
///
/// Used by: All fallible `bitlock_model_runner_*` C-ABI entrypoints in this module.
/// Calls: `CString::new`.
fn set_last_error(message: impl Into<String>) -> i32 {
    let sanitized = message.into().replace('\0', " ");
    LAST_ERR_CSTRING.with(|slot| {
        *slot.borrow_mut() =
            CString::new(sanitized).unwrap_or_else(|_| CString::new("bitlock error").unwrap());
    });
    -1
}

/// Reset the calling thread's `LAST_ERR_CSTRING` to the empty string `""` before executing a C-ABI call.
///
/// Used by: All fallible `bitlock_model_runner_*` C-ABI entrypoints in this module.
/// Calls: `CString::new`.
fn clear_last_error() {
    LAST_ERR_CSTRING.with(|slot| {
        *slot.borrow_mut() = CString::new("").unwrap();
    });
}

/// Return a borrowed pointer to the calling thread's most recent NUL-terminated error string.
///
/// ABI exactness: Remains valid on the calling thread until the next `bitlock_*` call on that thread.
///
/// Used by: C/C++ callers and `integrations/bitlock/engine_runner.py` inspecting non-zero return codes.
/// Calls: `LAST_ERR_CSTRING::with`.
#[no_mangle]
pub extern "C" fn bitlock_last_error() -> *const c_char {
    LAST_ERR_CSTRING.with(|slot| slot.borrow().as_ptr())
}

// ============================================================================
// 2. Full-Model Runner Lifecycle
// ============================================================================

/// Open a full-model Vulkan runner from `model_dir` on `backend_pref` (`0 = auto` or
/// `BITLOCK_BACKEND_VULKAN = 3`). Returns null on error (inspect `bitlock_last_error()`).
///
/// Used by: `integrations/bitlock/engine_runner.py` and C/C++ callers.
/// Calls: `BitLockModelRunner::open`.
#[no_mangle]
pub unsafe extern "C" fn bitlock_model_runner_create(
    model_dir: *const c_char,
    backend_pref: u32,
    max_seq_len: u32,
    vram_budget_bytes: u64,
) -> *mut BitLockModelRunner {
    clear_last_error();
    if model_dir.is_null() {
        let _ = set_last_error("bitlock_model_runner_create: model_dir is null");
        return std::ptr::null_mut();
    }
    let dir_str = match CStr::from_ptr(model_dir).to_str() {
        Ok(valid_utf8) => valid_utf8,
        Err(err) => {
            let _ = set_last_error(format!(
                "bitlock_model_runner_create: invalid utf8 path: {}",
                err
            ));
            return std::ptr::null_mut();
        }
    };
    match BitLockModelRunner::open(
        Path::new(dir_str),
        backend_pref,
        max_seq_len,
        vram_budget_bytes,
    ) {
        Ok(runner) => Box::into_raw(Box::new(runner)),
        Err(err) => {
            let _ = set_last_error(err);
            std::ptr::null_mut()
        }
    }
}

/// Destroy a `BitLockModelRunner` handle created by `bitlock_model_runner_create` (null-safe).
///
/// Used by: `integrations/bitlock/engine_runner.py` and C/C++ callers.
/// Calls: `Box::from_raw`.
#[no_mangle]
pub unsafe extern "C" fn bitlock_model_runner_destroy(runner: *mut BitLockModelRunner) {
    if !runner.is_null() {
        drop(Box::from_raw(runner));
    }
}

// ============================================================================
// 3. Runner Metadata & Telemetry Inspection
// ============================================================================

/// Copy the `64`-byte `BitLockModelRunnerInfo` metadata record from `runner` into `*out_info`.
///
/// Used by: `integrations/bitlock/engine_runner.py` and C/C++ callers.
/// Calls: `BitLockModelRunner::info`.
#[no_mangle]
pub unsafe extern "C" fn bitlock_model_runner_info(
    runner: *const BitLockModelRunner,
    out_info: *mut BitLockModelRunnerInfo,
) -> i32 {
    clear_last_error();
    if runner.is_null() || out_info.is_null() {
        return set_last_error("bitlock_model_runner_info: null runner or out_info");
    }
    *out_info = (*runner).info();
    0
}

/// Copy the `168`-byte resolved `BitLockSamplingDefaults` snapshot from `runner` into `*out_defaults`.
///
/// Used by: `integrations/bitlock/engine_runner.py` and C/C++ callers.
/// Calls: `BitLockModelRunner::sampling_defaults` and `CheckpointSamplingDefaults::to_c_abi`.
#[no_mangle]
pub unsafe extern "C" fn bitlock_model_runner_sampling_defaults(
    runner: *const BitLockModelRunner,
    out_defaults: *mut BitLockSamplingDefaults,
) -> i32 {
    clear_last_error();
    if runner.is_null() || out_defaults.is_null() {
        return set_last_error(
            "bitlock_model_runner_sampling_defaults: null runner or out_defaults",
        );
    }
    *out_defaults = (*runner).sampling_defaults().to_c_abi();
    0
}

/// Reset runtime telemetry counters owned by `runner` to zero.
///
/// Used by: `integrations/bitlock/engine_runner.py` and C/C++ callers.
/// Calls: `BitLockModelRunner::reset_telemetry`.
#[no_mangle]
pub unsafe extern "C" fn bitlock_model_runner_reset_telemetry(
    runner: *const BitLockModelRunner,
) -> i32 {
    clear_last_error();
    if runner.is_null() {
        return set_last_error("bitlock_model_runner_reset_telemetry: null runner");
    }
    (*runner).reset_telemetry();
    0
}

/// Snapshot runtime telemetry counters owned by `runner` into `*out_telemetry`.
///
/// Used by: `integrations/bitlock/engine_runner.py` and C/C++ callers.
/// Calls: `BitLockModelRunner::get_telemetry`.
#[no_mangle]
pub unsafe extern "C" fn bitlock_model_runner_get_telemetry(
    runner: *const BitLockModelRunner,
    out_telemetry: *mut BitLockRuntimeTelemetry,
) -> i32 {
    clear_last_error();
    if runner.is_null() || out_telemetry.is_null() {
        return set_last_error("bitlock_model_runner_get_telemetry: null runner or out_telemetry");
    }
    *out_telemetry = (*runner).get_telemetry();
    0
}

// ============================================================================
// 4. Greedy / Stochastic Generation & Decode Benchmarking
// ============================================================================

/// Execute prompt prefill and GPU-resident greedy or stochastic autoregressive decoding using
/// resolved checkpoint defaults merged with optional `options_opt` overrides.
///
/// Used by: `integrations/bitlock/engine_runner.py` and C/C++ callers.
/// Calls: `CheckpointSamplingDefaults::resolve_sampling_params` and
/// `BitLockModelRunner::generate_with_sampling`.
#[no_mangle]
pub unsafe extern "C" fn bitlock_model_runner_generate(
    runner: *const BitLockModelRunner,
    prompt_ids: *const u32,
    prompt_len: u32,
    max_new_tokens: u32,
    options_opt: *const BitLockSamplingOptions,
    out_tokens: *mut u32,
    out_token_count: *mut u32,
    out_finish_reason_opt: *mut u32,
    out_prefill_ms_opt: *mut f64,
    out_decode_ms_opt: *mut f64,
) -> i32 {
    clear_last_error();
    if runner.is_null()
        || prompt_ids.is_null()
        || out_token_count.is_null()
        || (max_new_tokens > 0 && out_tokens.is_null())
    {
        return set_last_error("bitlock_model_runner_generate: null pointer argument");
    }
    if prompt_len == 0 {
        return set_last_error("bitlock_model_runner_generate: prompt_len must be > 0");
    }
    if max_new_tokens == 0 {
        *out_token_count = 0;
        if !out_finish_reason_opt.is_null() {
            *out_finish_reason_opt = BITLOCK_FINISH_REASON_LENGTH;
        }
        if !out_prefill_ms_opt.is_null() {
            *out_prefill_ms_opt = 0.0;
        }
        if !out_decode_ms_opt.is_null() {
            *out_decode_ms_opt = 0.0;
        }
        return 0;
    }
    let defaults = (*runner).sampling_defaults();
    let (overrides, use_graph, use_self_spec_opt, ignore_eos) = if options_opt.is_null() {
        (SamplingParamOverrides::default(), true, None, false)
    } else {
        let opts = *options_opt;
        let (ovr, ug, uss, ie) = opts.to_overrides();
        let uss_opt =
            ((opts.override_flags & BITLOCK_SAMPLING_OVERRIDE_USE_SELF_SPEC) != 0).then_some(uss);
        (ovr, ug, uss_opt, ie)
    };
    let sampling = match defaults.resolve_sampling_params(&overrides, next_fallback_sampling_seed()) {
        Ok(params) => params,
        Err(err) => return set_last_error(format!("bitlock_model_runner_generate: {err}")),
    };
    let eos_ids: &[u32] = if ignore_eos {
        &[]
    } else {
        &defaults.eos_token_ids
    };
    let prompt_slice = std::slice::from_raw_parts(prompt_ids, prompt_len as usize);
    match (*runner).generate_with_sampling(
        prompt_slice,
        max_new_tokens,
        eos_ids,
        use_graph,
        use_self_spec_opt,
        &sampling,
        None,
    ) {
        Ok(result) => {
            let n = result.generated_tokens.len().min(max_new_tokens as usize);
            if n > 0 {
                let dst = std::slice::from_raw_parts_mut(out_tokens, n);
                dst.copy_from_slice(&result.generated_tokens[..n]);
            }
            *out_token_count = n as u32;
            if !out_finish_reason_opt.is_null() {
                *out_finish_reason_opt = result.finish_reason.as_c_abi_u32();
            }
            if !out_prefill_ms_opt.is_null() {
                *out_prefill_ms_opt = result.prefill_ms;
            }
            if !out_decode_ms_opt.is_null() {
                *out_decode_ms_opt = result.decode_ms;
            }
            0
        }
        Err(err) => set_last_error(err),
    }
}

/// Execute prompt prefill and greedy autoregressive decoding on GPU (`0` intra-layer host syncs).
///
/// Used by: `integrations/bitlock/engine_runner.py` and C/C++ callers.
/// Calls: `BitLockModelRunner::generate_greedy`.
#[no_mangle]
pub unsafe extern "C" fn bitlock_model_runner_generate_greedy(
    runner: *const BitLockModelRunner,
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
        return set_last_error("bitlock_model_runner_generate_greedy: null pointer argument");
    }
    let prompt_slice = std::slice::from_raw_parts(prompt_ids, prompt_len as usize);
    let want_logits = !out_first_logits_f32_opt.is_null();
    match (*runner).generate_greedy(prompt_slice, max_new_tokens, use_graph != 0, want_logits) {
        Ok(result) => {
            if max_new_tokens > 0 {
                let dst = std::slice::from_raw_parts_mut(out_tokens, max_new_tokens as usize);
                dst.copy_from_slice(&result.generated_tokens[..max_new_tokens as usize]);
            }
            if let Some(logits) = result.first_step_logits {
                if !out_first_logits_f32_opt.is_null() {
                    let dst = std::slice::from_raw_parts_mut(out_first_logits_f32_opt, logits.len());
                    dst.copy_from_slice(&logits);
                }
            }
            if !out_prefill_ms_opt.is_null() {
                *out_prefill_ms_opt = result.prefill_ms;
            }
            if !out_decode_ms_opt.is_null() {
                *out_decode_ms_opt = result.decode_ms;
            }
            0
        }
        Err(err) => set_last_error(err),
    }
}

/// Measure warmed single-token decode throughput (`tok/s`) using Eager or Graph replay.
///
/// Used by: `integrations/bitlock/engine_runner.py` and C/C++ callers.
/// Calls: `BitLockModelRunner::benchmark_decode`.
#[no_mangle]
pub unsafe extern "C" fn bitlock_model_runner_benchmark_decode(
    runner: *const BitLockModelRunner,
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
        return set_last_error("bitlock_model_runner_benchmark_decode: null pointer argument");
    }
    let prompt_slice = std::slice::from_raw_parts(prompt_ids, prompt_len as usize);
    match (*runner).benchmark_decode(prompt_slice, gen_tokens, warmup_ms, min_iters, use_graph != 0) {
        Ok(result) => {
            *out_tok_s = result.tok_per_sec;
            if !out_mean_tok_s_opt.is_null() {
                *out_mean_tok_s_opt = result.mean_tok_per_sec;
            }
            if !out_median_iter_ms_opt.is_null() {
                *out_median_iter_ms_opt = result.median_iter_ms;
            }
            0
        }
        Err(err) => set_last_error(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    /// Verify fixed C-ABI struct sizes/offsets (`64` B info, `56` B telemetry) and null-pointer guards.
    #[test]
    fn model_runner_c_abi_layouts_and_null_guards() {
        assert_eq!(size_of::<BitLockModelRunnerInfo>(), 64);
        assert_eq!(align_of::<BitLockModelRunnerInfo>(), 8);
        assert_eq!(offset_of!(BitLockModelRunnerInfo, active_backend), 0);
        assert_eq!(offset_of!(BitLockModelRunnerInfo, weight_vram_bytes), 40);
        assert_eq!(offset_of!(BitLockModelRunnerInfo, checkpoint_disk_bytes), 48);

        assert_eq!(size_of::<BitLockRuntimeTelemetry>(), 56);
        assert_eq!(align_of::<BitLockRuntimeTelemetry>(), 8);
        assert_eq!(offset_of!(BitLockRuntimeTelemetry, matrix_core_launches), 0);
        assert_eq!(offset_of!(BitLockRuntimeTelemetry, stream_sync_calls), 48);

        assert_eq!(size_of::<crate::common::sampling_config::SamplingDecimal>(), 16);
        assert_eq!(align_of::<crate::common::sampling_config::SamplingDecimal>(), 8);

        assert_eq!(size_of::<BitLockSamplingOptions>(), 120);
        assert_eq!(align_of::<BitLockSamplingOptions>(), 8);
        assert_eq!(offset_of!(BitLockSamplingOptions, override_flags), 0);
        assert_eq!(offset_of!(BitLockSamplingOptions, top_k), 4);
        assert_eq!(offset_of!(BitLockSamplingOptions, temperature), 8);
        assert_eq!(offset_of!(BitLockSamplingOptions, seed), 104);
        assert_eq!(offset_of!(BitLockSamplingOptions, use_graph), 112);
        assert_eq!(offset_of!(BitLockSamplingOptions, use_self_spec), 116);

        assert_eq!(size_of::<BitLockSamplingDefaults>(), 168);
        assert_eq!(align_of::<BitLockSamplingDefaults>(), 8);
        assert_eq!(offset_of!(BitLockSamplingDefaults, temperature), 0);
        assert_eq!(offset_of!(BitLockSamplingDefaults, top_k), 96);
        assert_eq!(offset_of!(BitLockSamplingDefaults, do_sample), 100);
        assert_eq!(offset_of!(BitLockSamplingDefaults, eos_token_count), 124);
        assert_eq!(offset_of!(BitLockSamplingDefaults, eos_token_ids), 128);
        assert_eq!(offset_of!(BitLockSamplingDefaults, source_tier_mask), 160);

        unsafe {
            assert!(bitlock_model_runner_create(std::ptr::null(), 3, 128, 0).is_null());
            let err_msg = CStr::from_ptr(bitlock_last_error()).to_string_lossy();
            assert!(err_msg.contains("model_dir is null"));

            bitlock_model_runner_destroy(std::ptr::null_mut());
            assert_eq!(
                bitlock_model_runner_info(std::ptr::null(), std::ptr::null_mut()),
                -1
            );
            assert_eq!(
                bitlock_model_runner_sampling_defaults(std::ptr::null(), std::ptr::null_mut()),
                -1
            );
            assert_eq!(bitlock_model_runner_reset_telemetry(std::ptr::null()), -1);
            assert_eq!(
                bitlock_model_runner_get_telemetry(std::ptr::null(), std::ptr::null_mut()),
                -1
            );
            assert_eq!(
                bitlock_model_runner_generate(
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                -1
            );
            assert_eq!(
                bitlock_model_runner_generate_greedy(
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    0,
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                -1
            );
            assert_eq!(
                bitlock_model_runner_benchmark_decode(
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    1,
                    0,
                    1,
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                -1
            );
        }
    }
}

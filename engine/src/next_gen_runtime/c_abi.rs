// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Clean C-ABI exports for the next-generation Vulkan `1.3+` lossless runtime (`libbitlock.so`).
//!
//! Declared in `include/bitlock_nextgen_runtime.h` and consumed by Python (`integrations/bitlock/`)
//! and C/C++ callers.
//!
//! Used by: `libbitlock.so` external callers.
//! Calls: `crate::next_gen_runtime::{vulkan_context, transformer_runner}`.

use crate::next_gen_runtime::transformer_runner::NextGenTransformerRunner;
use crate::next_gen_runtime::vulkan_context::NextGenVulkanContext;
use std::ffi::{c_char, CStr};
use std::path::Path;
use std::ptr;

/// Opaque C-ABI handle owning a `NextGenTransformerRunner`.
pub struct BitLockNextGenModelHandle {
    pub runner: NextGenTransformerRunner,
}

/// Summary telemetry returned by `bitlock_nextgen_model_info`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BitLockNextGenModelInfo {
    pub total_file_bytes: u64,
    pub vram_weight_bytes: u64,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub num_hidden_layers: u32,
    pub num_experts: u32,
    pub is_nextgen_quantized: u32,
    pub supports_mode_a_speculative: u32,
}

/// Load a next-generation (or native baseline) `.safetensors` checkpoint directory into Vulkan VRAM.
/// Returns `null` on failure.
#[no_mangle]
pub unsafe extern "C" fn bitlock_nextgen_load_model(
    model_dir_utf8: *const c_char,
    max_seq_len: u32,
    max_batch_n: u32,
) -> *mut BitLockNextGenModelHandle {
    if model_dir_utf8.is_null() {
        return ptr::null_mut();
    }
    let Ok(dir_str) = CStr::from_ptr(model_dir_utf8).to_str() else {
        return ptr::null_mut();
    };
    let Ok(ctx) = NextGenVulkanContext::new() else {
        return ptr::null_mut();
    };
    match NextGenTransformerRunner::load(ctx, Path::new(dir_str), max_seq_len, max_batch_n) {
        Ok(runner) => Box::into_raw(Box::new(BitLockNextGenModelHandle { runner })),
        Err(e) => {
            eprintln!("bitlock_nextgen_load_model error: {e}");
            ptr::null_mut()
        }
    }
}

/// Query file size, VRAM weight footprint, and model dimensions for a loaded handle.
/// Returns `0` on success, `-1` on invalid pointer.
#[no_mangle]
pub unsafe extern "C" fn bitlock_nextgen_model_info(
    handle: *const BitLockNextGenModelHandle,
    out_info: *mut BitLockNextGenModelInfo,
) -> i32 {
    if handle.is_null() || out_info.is_null() {
        return -1;
    }
    let h = &*handle;
    *out_info = BitLockNextGenModelInfo {
        total_file_bytes: h.runner.arena.total_file_bytes,
        vram_weight_bytes: h.runner.arena.vram_weight_bytes,
        vocab_size: h.runner.config.vocab_size,
        hidden_size: h.runner.config.hidden_size,
        num_hidden_layers: h.runner.config.num_hidden_layers,
        num_experts: h.runner.config.num_experts,
        is_nextgen_quantized: u32::from(h.runner.arena.is_nextgen_quantized),
        supports_mode_a_speculative: u32::from(h.runner.resolved.supports_mode_a_speculative),
    };
    0
}

/// Destroy a loaded `BitLockNextGenModelHandle` and release all Vulkan VRAM allocations.
#[no_mangle]
pub unsafe extern "C" fn bitlock_nextgen_free_model(handle: *mut BitLockNextGenModelHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// Run free-running greedy autoregressive generation on a loaded handle.
/// Writes up to `max_new_tokens` generated token IDs into `out_tokens`, sets `*out_count`,
/// sets `*out_decode_tok_s` (if non-null), and returns `0` on success or `-1` on error.
#[no_mangle]
pub unsafe extern "C" fn bitlock_nextgen_generate_greedy(
    handle: *mut BitLockNextGenModelHandle,
    prompt_ids: *const u32,
    prompt_len: u32,
    max_new_tokens: u32,
    out_tokens: *mut u32,
    out_count: *mut u32,
    out_decode_tok_s: *mut f64,
) -> i32 {
    if handle.is_null() || prompt_ids.is_null() || out_tokens.is_null() || out_count.is_null() {
        return -1;
    }
    let h = &mut *handle;
    let prompt = core::slice::from_raw_parts(prompt_ids, prompt_len as usize);
    match h.runner.generate_greedy_eager(prompt, max_new_tokens) {
        Ok((tokens, tok_s)) => {
            let n = tokens.len().min(max_new_tokens as usize);
            core::ptr::copy_nonoverlapping(tokens.as_ptr(), out_tokens, n);
            *out_count = n as u32;
            if !out_decode_tok_s.is_null() {
                *out_decode_tok_s = tok_s;
            }
            0
        }
        Err(e) => {
            eprintln!("bitlock_nextgen_generate_greedy error: {e}");
            -1
        }
    }
}

/// Run pre-recorded `4`-graph self-speculative burst decoding (`enable_speculative != 0`) or
/// pre-recorded static `cmd_direct_n1` decoding (`enable_speculative == 0`).
#[no_mangle]
pub unsafe extern "C" fn bitlock_nextgen_generate_graphed(
    handle: *mut BitLockNextGenModelHandle,
    prompt_ids: *const u32,
    prompt_len: u32,
    max_new_tokens: u32,
    enable_speculative: u32,
    out_tokens: *mut u32,
    out_count: *mut u32,
    out_decode_tok_s: *mut f64,
) -> i32 {
    if handle.is_null() || prompt_ids.is_null() || out_tokens.is_null() || out_count.is_null() {
        return -1;
    }
    let h = &mut *handle;
    let prompt = core::slice::from_raw_parts(prompt_ids, prompt_len as usize);
    match h
        .runner
        .generate_greedy_graphed(prompt, max_new_tokens, enable_speculative != 0)
    {
        Ok((tokens, tok_s)) => {
            let n = tokens.len().min(max_new_tokens as usize);
            core::ptr::copy_nonoverlapping(tokens.as_ptr(), out_tokens, n);
            *out_count = n as u32;
            if !out_decode_tok_s.is_null() {
                *out_decode_tok_s = tok_s;
            }
            0
        }
        Err(e) => {
            eprintln!("bitlock_nextgen_generate_graphed error: {e}");
            -1
        }
    }
}

/// Execute all multimodal `Conv1d`/`Conv2d`/`Conv3d` weights on GPU and return count,
/// FNV-1a 64-bit hash of exact BF16 outputs, and total output element count (`D-04`).
#[no_mangle]
pub unsafe extern "C" fn bitlock_nextgen_run_multimodal_convs(
    handle: *mut BitLockNextGenModelHandle,
    out_num_convs: *mut u32,
    out_hash_u64: *mut u64,
    out_total_elems: *mut u64,
) -> i32 {
    if handle.is_null()
        || out_num_convs.is_null()
        || out_hash_u64.is_null()
        || out_total_elems.is_null()
    {
        return -1;
    }
    let h = &mut *handle;
    match h.runner.run_multimodal_convs_bf16() {
        Ok((n, hash, elems)) => {
            *out_num_convs = n;
            *out_hash_u64 = hash;
            *out_total_elems = elems;
            0
        }
        Err(e) => {
            eprintln!("bitlock_nextgen_run_multimodal_convs error: {e}");
            -1
        }
    }
}

/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 BitLock Maintainers & Contributors
 */
#ifndef BITLOCK_RUNTIME_H
#define BITLOCK_RUNTIME_H

/*
 * include/bitlock_runtime.h — Public Model-Runner C Application Binary Interface for BitLock (`libbitlock.so`)
 *
 * What this header defines:
 *   Defines the stable C99/C11/C++17 binary interface for the BitLock full-model Vulkan 1.3+
 *   execution engine exported by `engine/src/runtime/c_abi_exports.rs` (`libbitlock.so`):
 *     1. Backend preference enumeration (`BitLockBackendPref`).
 *     2. Fixed-size binary records and compile-time size/offset assertions
 *        (56-byte `BitLockRuntimeTelemetry`, 64-byte `BitLockModelRunnerInfo`, plus the shared
 *        sampling ABI records in `include/bitlock_sampling_abi.h`: 16-byte `BitLockDecimal`,
 *        120-byte `BitLockSamplingOptions`, and 168-byte `BitLockSamplingDefaults`).
 *     3. Opaque `BitLockModelRunner` handle.
 *     4. Thread-local error reporting (`bitlock_last_error`).
 *     5. Full-model runner lifecycle, metadata, sampling defaults, telemetry, greedy/stochastic
 *        generation, and decode benchmarking entrypoints (`bitlock_model_runner_*`).
 *
 *   For the lower-level next-gen Vulkan C-ABI (`bitlock_nextgen_*`), see
 *   `include/bitlock_nextgen_runtime.h`.
 *
 * Why its layout is exact:
 *   Every exported struct uses natural alignment with explicit fixed-width integer fields and
 *   compile-time static assertions (`sizeof` and `offsetof`) so zero compiler-dependent padding
 *   discrepancies can occur across C11, C++17, Rust `#[repr(C)]`, and Python `ctypes`.
 *
 * Used by:
 *   - `integrations/bitlock/engine_runner.py` (Python `ctypes` mirror)
 *   - `engine/src/runtime/model_runner.rs` (Rust `#[repr(C)]` layout mirror)
 *   - `engine/src/runtime/c_abi_exports.rs` (exported `extern "C"` symbols)
 *
 * Calls:
 *   - Implemented by exported `extern "C"` symbols in `libbitlock.so`
 *     (`engine/src/runtime/c_abi_exports.rs`).
 */

#include <stddef.h>
#include <stdint.h>
#include "bitlock_sampling_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Backend Preference Enumeration
 * ============================================================================ */

/*
 * BitLockBackendPref — Hardware execution backend preference passed to
 * `bitlock_model_runner_create` and reported in `BitLockModelRunnerInfo.active_backend`.
 *
 * BitLock executes on Vulkan 1.3+ (`BITLOCK_BACKEND_AUTO` resolves to
 * `BITLOCK_BACKEND_VULKAN`). Legacy CPU and HIP numeric codes are retained solely for
 * C-ABI enum value stability.
 *
 * Used by:
 *   - `bitlock_model_runner_create`, `BitLockModelRunnerInfo.active_backend`,
 *     `engine/src/common/gpu_abi_layout.rs`, and `integrations/bitlock/engine_runner.py`.
 * Calls: None (enumeration contract).
 */
typedef enum BitLockBackendPref {
    BITLOCK_BACKEND_AUTO   = 0, /* Automatically select the active Vulkan 1.3+ GPU backend */
    BITLOCK_BACKEND_CPU    = 1, /* Retired legacy CPU code (retained for numeric ABI stability) */
    BITLOCK_BACKEND_HIP    = 2, /* Retired legacy AMD HIP code (retained for numeric ABI stability) */
    BITLOCK_BACKEND_VULKAN = 3  /* Vulkan 1.3+ pure-integer compute-shader execution backend */
} BitLockBackendPref;

/* ============================================================================
 * 2. Fixed-Size C-ABI Structures & Compile-Time Layout Assertions
 * ============================================================================ */

/*
 * BitLockRuntimeTelemetry — Exact 56-byte counter snapshot auditing GPU matrix-core kernel
 * launches, activation-slice cache hits, embedding launches, fallback dispatches, and host syncs.
 *
 * Why its layout is exact:
 *   Seven consecutive 64-bit unsigned integers (`7 * 8 = 56` bytes, 8-byte aligned) with zero
 *   padding holes, matching Rust `BitLockRuntimeTelemetry` and Python `BitLockRuntimeTelemetryC`.
 *
 * Used by:
 *   - `bitlock_model_runner_get_telemetry`, `engine/src/runtime/model_runner.rs`, and
 *     `integrations/bitlock/engine_runner.py`.
 * Calls: None (plain old data layout contract).
 */
typedef struct BitLockRuntimeTelemetry {
    uint64_t matrix_core_launches;     /* +0:  Hardware integer matrix-core kernel launches */
    uint64_t h64_act_quant_launches;   /* +8:  Activation transform / integer slicing launches */
    uint64_t act_cache_hits;           /* +16: Sibling projection activation-slice cache reuses */
    uint64_t embed_gpu_launches;       /* +24: Direct GPU embedding-gather kernel launches */
    uint64_t hipblaslt_float_launches; /* +32: External float BLAS fallback launches (must be 0) */
    uint64_t scratch_unpack_launches;  /* +40: Temporary scratch weight-unpack launches (must be 0) */
    uint64_t stream_sync_calls;        /* +48: Host-blocking intra-step sync calls (must be 0) */
} BitLockRuntimeTelemetry;

/*
 * BitLockModelRunnerInfo — Exact 64-byte metadata record describing a loaded full-model runner.
 *
 * Why its layout is exact:
 *   Ten consecutive 32-bit unsigned integers (`+0..+39`) followed by three 64-bit unsigned
 *   integers (`+40..+63`) totaling 64 bytes (8-byte aligned, zero implicit padding), matching
 *   Rust `engine/src/runtime/model_runner.rs::BitLockModelRunnerInfo` and Python
 *   `integrations/bitlock/engine_runner.py::BitLockModelRunnerInfoC` byte-for-byte.
 *
 * Used by:
 *   - `bitlock_model_runner_info`, `engine/src/runtime/model_runner.rs`, and
 *     `integrations/bitlock/engine_runner.py`.
 * Calls: None (plain old data layout contract).
 */
typedef struct BitLockModelRunnerInfo {
    uint32_t active_backend;        /* +0:  Active BitLockBackendPref code (BITLOCK_BACKEND_VULKAN = 3) */
    uint32_t arch_code;             /* +4:  0=Llama, 1=GPTNeoX, 2=Olmoe, 3=UniversalVlm, 4=UniversalAudio, 5=UniversalDiverseMoe */
    uint32_t is_bitlock_checkpoint; /* +8:  1=BitLock quantized checkpoint, 0=unmodified native .safetensors */
    uint32_t act_dtype;             /* +12: Activation/hidden dtype code (BF16=3, F16=4, F32=5) */
    uint32_t vocab_size;            /* +16: Vocabulary size (rows of lm_head) */
    uint32_t hidden_size;           /* +20: Transformer hidden width */
    uint32_t num_layers;            /* +24: Number of decoder transformer layers */
    uint32_t max_seq_len;           /* +28: Maximum allocated KV-cache sequence length */
    uint32_t bitlock_plan_count;    /* +32: Count of bound compressed BitLock weight tensors */
    uint32_t native_raw_op_count;   /* +36: Count of unmodified Passthrough weight tensors */
    uint64_t weight_vram_bytes;     /* +40: Total weight VRAM bytes uploaded/bound */
    uint64_t checkpoint_disk_bytes; /* +48: Total on-disk .safetensors bytes across all shards */
    uint64_t reserved;              /* +56: Zero-initialized padding for forward ABI stability */
} BitLockModelRunnerInfo;

#if defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(BitLockRuntimeTelemetry) == 56, "BitLockRuntimeTelemetry must be 56 bytes");
static_assert(offsetof(BitLockRuntimeTelemetry, matrix_core_launches) == 0, "matrix_core_launches offset must be 0");
static_assert(offsetof(BitLockRuntimeTelemetry, h64_act_quant_launches) == 8, "h64_act_quant_launches offset must be 8");
static_assert(offsetof(BitLockRuntimeTelemetry, act_cache_hits) == 16, "act_cache_hits offset must be 16");
static_assert(offsetof(BitLockRuntimeTelemetry, embed_gpu_launches) == 24, "embed_gpu_launches offset must be 24");
static_assert(offsetof(BitLockRuntimeTelemetry, hipblaslt_float_launches) == 32, "hipblaslt_float_launches offset must be 32");
static_assert(offsetof(BitLockRuntimeTelemetry, scratch_unpack_launches) == 40, "scratch_unpack_launches offset must be 40");
static_assert(offsetof(BitLockRuntimeTelemetry, stream_sync_calls) == 48, "stream_sync_calls offset must be 48");
static_assert(sizeof(BitLockModelRunnerInfo) == 64, "BitLockModelRunnerInfo must be 64 bytes");
static_assert(offsetof(BitLockModelRunnerInfo, active_backend) == 0, "active_backend offset must be 0");
static_assert(offsetof(BitLockModelRunnerInfo, weight_vram_bytes) == 40, "weight_vram_bytes offset must be 40");
static_assert(offsetof(BitLockModelRunnerInfo, checkpoint_disk_bytes) == 48, "checkpoint_disk_bytes offset must be 48");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(BitLockRuntimeTelemetry) == 56, "BitLockRuntimeTelemetry must be 56 bytes");
_Static_assert(offsetof(BitLockRuntimeTelemetry, matrix_core_launches) == 0, "matrix_core_launches offset must be 0");
_Static_assert(offsetof(BitLockRuntimeTelemetry, h64_act_quant_launches) == 8, "h64_act_quant_launches offset must be 8");
_Static_assert(offsetof(BitLockRuntimeTelemetry, act_cache_hits) == 16, "act_cache_hits offset must be 16");
_Static_assert(offsetof(BitLockRuntimeTelemetry, embed_gpu_launches) == 24, "embed_gpu_launches offset must be 24");
_Static_assert(offsetof(BitLockRuntimeTelemetry, hipblaslt_float_launches) == 32, "hipblaslt_float_launches offset must be 32");
_Static_assert(offsetof(BitLockRuntimeTelemetry, scratch_unpack_launches) == 40, "scratch_unpack_launches offset must be 40");
_Static_assert(offsetof(BitLockRuntimeTelemetry, stream_sync_calls) == 48, "stream_sync_calls offset must be 48");
_Static_assert(sizeof(BitLockModelRunnerInfo) == 64, "BitLockModelRunnerInfo must be 64 bytes");
_Static_assert(offsetof(BitLockModelRunnerInfo, active_backend) == 0, "active_backend offset must be 0");
_Static_assert(offsetof(BitLockModelRunnerInfo, weight_vram_bytes) == 40, "weight_vram_bytes offset must be 40");
_Static_assert(offsetof(BitLockModelRunnerInfo, checkpoint_disk_bytes) == 48, "checkpoint_disk_bytes offset must be 48");
#endif

/* ============================================================================
 * 3. Opaque Full-Model Runner Handle & Thread-Local Error Reporting
 * ============================================================================ */

/* Opaque heap-allocated full-model runner owned by `libbitlock.so`. */
typedef struct BitLockModelRunner BitLockModelRunner;

/*
 * Return a null-terminated UTF-8 description of the most recent error on the calling thread.
 * Used by: `integrations/bitlock/engine_runner.py` and C/C++ callers after any failure return.
 * Calls: `engine/src/runtime/c_abi_exports.rs::bitlock_last_error`.
 */
const char* bitlock_last_error(void);

/* ============================================================================
 * 4. Full-Model Vulkan Engine Runner Entrypoints
 * ============================================================================ */

/*
 * Open a full-model runner from a HuggingFace `.safetensors` directory (either unmodified native
 * `.safetensors` or a BitLock quantized checkpoint) on `backend_pref` (`BITLOCK_BACKEND_AUTO` or
 * `BITLOCK_BACKEND_VULKAN`). Returns NULL on error (inspect `bitlock_last_error()`).
 *
 * Used by: `integrations/bitlock/engine_runner.py`, `bitlock model-bench`, and C/C++ callers.
 * Calls: `engine/src/runtime/c_abi_exports.rs::bitlock_model_runner_create`.
 */
BitLockModelRunner* bitlock_model_runner_create(
    const char* model_dir,
    uint32_t backend_pref,
    uint32_t max_seq_len,
    uint64_t vram_budget_bytes
);

/*
 * Destroy a `BitLockModelRunner` handle created by `bitlock_model_runner_create` (null-safe).
 *
 * Used by: `integrations/bitlock/engine_runner.py` and C/C++ callers.
 * Calls: `engine/src/runtime/c_abi_exports.rs::bitlock_model_runner_destroy`.
 */
void bitlock_model_runner_destroy(BitLockModelRunner* runner);

/*
 * Copy the 64-byte `BitLockModelRunnerInfo` metadata record from `runner` into `*out_info`.
 * Returns 0 on success or a negative error code on failure.
 *
 * Used by: `integrations/bitlock/engine_runner.py` and C/C++ callers.
 * Calls: `engine/src/runtime/c_abi_exports.rs::bitlock_model_runner_info`.
 */
int32_t bitlock_model_runner_info(
    const BitLockModelRunner* runner,
    BitLockModelRunnerInfo* out_info
);

/*
 * Reset runtime telemetry counters owned by `runner` to zero.
 * Returns 0 on success or a negative error code on failure.
 *
 * Used by: `integrations/bitlock/engine_runner.py` and C/C++ callers.
 * Calls: `engine/src/runtime/c_abi_exports.rs::bitlock_model_runner_reset_telemetry`.
 */
int32_t bitlock_model_runner_reset_telemetry(const BitLockModelRunner* runner);

/*
 * Snapshot runtime telemetry counters owned by `runner` into `*out_telemetry`.
 * Returns 0 on success or a negative error code on failure.
 *
 * Used by: `integrations/bitlock/engine_runner.py` and C/C++ callers.
 * Calls: `engine/src/runtime/c_abi_exports.rs::bitlock_model_runner_get_telemetry`.
 */
int32_t bitlock_model_runner_get_telemetry(
    const BitLockModelRunner* runner,
    BitLockRuntimeTelemetry* out_telemetry
);

/*
 * Execute prompt prefill and greedy autoregressive decoding on GPU (`0` intra-layer host syncs).
 * Writes `max_new_tokens` generated token IDs into `out_tokens[0..max_new_tokens)`, and when
 * `out_first_logits_f32_opt` is non-null writes `vocab_size` FP32 prompt-end logits.
 * Returns 0 on success or a negative error code on failure.
 *
 * Used by: `integrations/bitlock/engine_runner.py` and C/C++ callers.
 * Calls: `engine/src/runtime/c_abi_exports.rs::bitlock_model_runner_generate_greedy`.
 */
int32_t bitlock_model_runner_generate_greedy(
    const BitLockModelRunner* runner,
    const uint32_t* prompt_ids,
    uint32_t prompt_len,
    uint32_t max_new_tokens,
    uint32_t use_graph,
    uint32_t* out_tokens,
    float* out_first_logits_f32_opt,
    double* out_prefill_ms_opt,
    double* out_decode_ms_opt
);

/*
 * Copy the 168-byte resolved `BitLockSamplingDefaults` snapshot from `runner` into `*out_defaults`.
 * Returns 0 on success or a negative error code on failure.
 *
 * Used by: `integrations/bitlock/engine_runner.py` and C/C++ callers.
 * Calls: `engine/src/runtime/c_abi_exports.rs::bitlock_model_runner_sampling_defaults`.
 */
int32_t bitlock_model_runner_sampling_defaults(
    const BitLockModelRunner* runner,
    BitLockSamplingDefaults* out_defaults
);

/*
 * Execute prompt prefill and GPU-resident greedy or stochastic autoregressive decoding using
 * resolved checkpoint defaults merged with optional `options_opt` overrides.
 * Writes `*out_token_count` generated token IDs (`<= max_new_tokens`) into `out_tokens`.
 * Returns 0 on success or a negative error code on failure (inspect `bitlock_last_error()`).
 *
 * Used by: `integrations/bitlock/engine_runner.py` and C/C++ callers.
 * Calls: `engine/src/runtime/c_abi_exports.rs::bitlock_model_runner_generate`.
 */
int32_t bitlock_model_runner_generate(
    const BitLockModelRunner* runner,
    const uint32_t* prompt_ids,
    uint32_t prompt_len,
    uint32_t max_new_tokens,
    const BitLockSamplingOptions* options_opt,
    uint32_t* out_tokens,
    uint32_t* out_token_count,
    uint32_t* out_finish_reason_opt,
    double* out_prefill_ms_opt,
    double* out_decode_ms_opt
);

/*
 * Measure warmed single-token decode throughput (`tok/s`) using single-submission Eager or Graph replay.
 * Returns 0 on success or a negative error code on failure.
 *
 * Used by: `integrations/bitlock/engine_runner.py`, `bitlock model-bench`, and C/C++ callers.
 * Calls: `engine/src/runtime/c_abi_exports.rs::bitlock_model_runner_benchmark_decode`.
 */
int32_t bitlock_model_runner_benchmark_decode(
    const BitLockModelRunner* runner,
    const uint32_t* prompt_ids,
    uint32_t prompt_len,
    uint32_t gen_tokens,
    uint32_t warmup_ms,
    uint32_t min_iters,
    uint32_t use_graph,
    double* out_tok_s,
    double* out_mean_tok_s_opt,
    double* out_median_iter_ms_opt
);

#ifdef __cplusplus
}
#endif

#endif /* BITLOCK_RUNTIME_H */

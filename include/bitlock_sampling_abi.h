/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 BitLock Maintainers & Contributors
 */
#ifndef BITLOCK_SAMPLING_ABI_H
#define BITLOCK_SAMPLING_ABI_H

/*
 * include/bitlock_sampling_abi.h — Canonical Sampling C-ABI Types & Layout Assertions
 *
 * What this header defines:
 *   Single canonical definition of BitLock's fixed-size, pure-integer stochastic sampling C-ABI
 *   records shared across both the full-model runner (`include/bitlock_runtime.h`) and the
 *   next-gen runtime (`include/bitlock_nextgen_runtime.h`):
 *     - Override bitmask constants (`BITLOCK_SAMPLING_OVERRIDE_*`, `BITLOCK_SAMPLING_FLAG_IGNORE_EOS`)
 *     - Finish-reason codes (`BITLOCK_FINISH_REASON_*`)
 *     - 16-byte `BitLockDecimal` (signed base-10 rational decimal, `0` binary float rounding)
 *     - 120-byte `BitLockSamplingOptions` (per-call sampling overrides)
 *     - 168-byte `BitLockSamplingDefaults` (4-tier resolved checkpoint defaults snapshot)
 *     - Compile-time C11 `_Static_assert` / C++11+ `static_assert` size & offset checks.
 *
 * Why its layout is exact:
 *   All structs use natural alignment with explicit fixed-width integer fields and zero implicit
 *   padding holes, matching Rust `engine/src/common/sampling_config.rs` (`#[repr(C)]`) and Python
 *   `integrations/bitlock/engine_runner.py` (`ctypes.Structure`) byte-for-byte.
 *
 * Used by:
 *   - `include/bitlock_runtime.h`
 *   - `include/bitlock_nextgen_runtime.h`
 *   - `integrations/bitlock/engine_runner.py` (Python `ctypes` mirror)
 * Calls: None (plain old data layout contract).
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef BITLOCK_SAMPLING_ABI_TYPES_DEFINED
#define BITLOCK_SAMPLING_ABI_TYPES_DEFINED
#endif

enum {
    BITLOCK_SAMPLING_OVERRIDE_TEMPERATURE        = (1u << 0),
    BITLOCK_SAMPLING_OVERRIDE_TOP_P              = (1u << 1),
    BITLOCK_SAMPLING_OVERRIDE_TOP_K              = (1u << 2),
    BITLOCK_SAMPLING_OVERRIDE_MIN_P              = (1u << 3),
    BITLOCK_SAMPLING_OVERRIDE_REPETITION_PENALTY = (1u << 4),
    BITLOCK_SAMPLING_OVERRIDE_FREQUENCY_PENALTY  = (1u << 5),
    BITLOCK_SAMPLING_OVERRIDE_PRESENCE_PENALTY   = (1u << 6),
    BITLOCK_SAMPLING_OVERRIDE_SEED               = (1u << 7),
    BITLOCK_SAMPLING_OVERRIDE_USE_GRAPH          = (1u << 8),
    BITLOCK_SAMPLING_OVERRIDE_USE_SELF_SPEC      = (1u << 9),
    BITLOCK_SAMPLING_FLAG_IGNORE_EOS             = (1u << 16)
};

enum {
    BITLOCK_FINISH_REASON_LENGTH = 0u,
    BITLOCK_FINISH_REASON_STOP   = 1u,
    BITLOCK_FINISH_REASON_ABORT  = 2u
};

/*
 * BitLockDecimal — Exact 16-byte signed base-10 rational decimal (`value = mantissa / 10^scale`,
 * align = 8, 0 padding holes, 0 binary float rounding on JSON/text import).
 *
 * Used by:
 *   - `BitLockSamplingOptions`, `BitLockSamplingDefaults`, `engine/src/common/sampling_config.rs`,
 *     and `integrations/bitlock/engine_runner.py`.
 * Calls: None (plain old data layout contract).
 */
typedef struct BitLockDecimal {
    int64_t  mantissa;            /* +0:  Signed base-10 significand (|mantissa| <= 10^18) */
    uint32_t scale;               /* +8:  Base-10 fractional exponent (0..=45) */
    uint32_t reserved_zero;       /* +12: Explicit zero padding for 16-byte alignment (must be 0) */
} BitLockDecimal;

/*
 * BitLockSamplingOptions — Exact 120-byte per-call sampling override record (align = 8, 0 padding holes, 0 floats).
 * Zero-initialized `{0}` (or NULL pointer) inherits 100% of checkpoint defaults + graph + self_spec.
 *
 * Used by:
 *   - `bitlock_model_runner_generate`, `bitlock_nextgen_generate`,
 *     `engine/src/common/sampling_config.rs`, and `integrations/bitlock/engine_runner.py`.
 * Calls: None (plain old data layout contract).
 */
typedef struct BitLockSamplingOptions {
    uint32_t       override_flags;      /* +0:   Bitmask of BITLOCK_SAMPLING_OVERRIDE_* / FLAG_* */
    uint32_t       top_k;               /* +4:   0 = disabled, 1 = greedy, >= 2 = top-k */
    BitLockDecimal temperature;         /* +8:   >= 0 (0 => deterministic greedy) */
    BitLockDecimal top_p;               /* +24:  (0, 1] */
    BitLockDecimal min_p;               /* +40:  [0, 1] */
    BitLockDecimal repetition_penalty;  /* +56:  > 0 (1 = neutral) */
    BitLockDecimal frequency_penalty;   /* +72:  [-2, 2] (0 = neutral) */
    BitLockDecimal presence_penalty;    /* +88:  [-2, 2] (0 = neutral) */
    uint64_t       seed;                /* +104: Deterministic SplitMix64 64-bit seed */
    uint32_t       use_graph;           /* +112: 1 = graphed decode, 0 = eager */
    uint32_t       use_self_spec;       /* +116: 1 = self-speculative burst (when supported), 0 = N=1 */
} BitLockSamplingOptions;

/*
 * BitLockSamplingDefaults — Exact 168-byte resolved checkpoint defaults snapshot (align = 8, 0 padding holes, 0 floats).
 *
 * Used by:
 *   - `bitlock_model_runner_sampling_defaults`, `bitlock_nextgen_sampling_defaults`,
 *     `engine/src/common/sampling_config.rs`, and `integrations/bitlock/engine_runner.py`.
 * Calls: None (plain old data layout contract).
 */
typedef struct BitLockSamplingDefaults {
    BitLockDecimal temperature;         /* +0 */
    BitLockDecimal top_p;               /* +16 */
    BitLockDecimal min_p;               /* +32 */
    BitLockDecimal repetition_penalty;  /* +48 */
    BitLockDecimal frequency_penalty;   /* +64 */
    BitLockDecimal presence_penalty;    /* +80 */
    uint32_t       top_k;               /* +96 */
    uint32_t       do_sample;           /* +100: 1 = stochastic default, 0 = greedy default */
    uint32_t       max_new_tokens;      /* +104 */
    uint32_t       has_bos_token_id;    /* +108 */
    uint32_t       bos_token_id;        /* +112 */
    uint32_t       has_pad_token_id;    /* +116 */
    uint32_t       pad_token_id;        /* +120 */
    uint32_t       eos_token_count;     /* +124: 0..=8 */
    uint32_t       eos_token_ids[8];    /* +128..+160 */
    uint64_t       source_tier_mask;    /* +160: 4-bit provenance code per field (0=default..4=tokenizer_config) */
} BitLockSamplingDefaults;

#if defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(BitLockDecimal) == 16, "BitLockDecimal must be 16 bytes");
static_assert(offsetof(BitLockDecimal, mantissa) == 0, "mantissa offset must be 0");
static_assert(offsetof(BitLockDecimal, scale) == 8, "scale offset must be 8");
static_assert(offsetof(BitLockDecimal, reserved_zero) == 12, "reserved_zero offset must be 12");
static_assert(sizeof(BitLockSamplingOptions) == 120, "BitLockSamplingOptions must be 120 bytes");
static_assert(offsetof(BitLockSamplingOptions, override_flags) == 0, "override_flags offset must be 0");
static_assert(offsetof(BitLockSamplingOptions, top_k) == 4, "top_k offset must be 4");
static_assert(offsetof(BitLockSamplingOptions, temperature) == 8, "temperature offset must be 8");
static_assert(offsetof(BitLockSamplingOptions, seed) == 104, "seed offset must be 104");
static_assert(offsetof(BitLockSamplingOptions, use_graph) == 112, "use_graph offset must be 112");
static_assert(offsetof(BitLockSamplingOptions, use_self_spec) == 116, "use_self_spec offset must be 116");
static_assert(sizeof(BitLockSamplingDefaults) == 168, "BitLockSamplingDefaults must be 168 bytes");
static_assert(offsetof(BitLockSamplingDefaults, temperature) == 0, "temperature offset must be 0");
static_assert(offsetof(BitLockSamplingDefaults, top_k) == 96, "top_k offset must be 96");
static_assert(offsetof(BitLockSamplingDefaults, do_sample) == 100, "do_sample offset must be 100");
static_assert(offsetof(BitLockSamplingDefaults, eos_token_count) == 124, "eos_token_count offset must be 124");
static_assert(offsetof(BitLockSamplingDefaults, eos_token_ids) == 128, "eos_token_ids offset must be 128");
static_assert(offsetof(BitLockSamplingDefaults, source_tier_mask) == 160, "source_tier_mask offset must be 160");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(BitLockDecimal) == 16, "BitLockDecimal must be 16 bytes");
_Static_assert(offsetof(BitLockDecimal, mantissa) == 0, "mantissa offset must be 0");
_Static_assert(offsetof(BitLockDecimal, scale) == 8, "scale offset must be 8");
_Static_assert(offsetof(BitLockDecimal, reserved_zero) == 12, "reserved_zero offset must be 12");
_Static_assert(sizeof(BitLockSamplingOptions) == 120, "BitLockSamplingOptions must be 120 bytes");
_Static_assert(offsetof(BitLockSamplingOptions, override_flags) == 0, "override_flags offset must be 0");
_Static_assert(offsetof(BitLockSamplingOptions, top_k) == 4, "top_k offset must be 4");
_Static_assert(offsetof(BitLockSamplingOptions, temperature) == 8, "temperature offset must be 8");
_Static_assert(offsetof(BitLockSamplingOptions, seed) == 104, "seed offset must be 104");
_Static_assert(offsetof(BitLockSamplingOptions, use_graph) == 112, "use_graph offset must be 112");
_Static_assert(offsetof(BitLockSamplingOptions, use_self_spec) == 116, "use_self_spec offset must be 116");
_Static_assert(sizeof(BitLockSamplingDefaults) == 168, "BitLockSamplingDefaults must be 168 bytes");
_Static_assert(offsetof(BitLockSamplingDefaults, temperature) == 0, "temperature offset must be 0");
_Static_assert(offsetof(BitLockSamplingDefaults, top_k) == 96, "top_k offset must be 96");
_Static_assert(offsetof(BitLockSamplingDefaults, do_sample) == 100, "do_sample offset must be 100");
_Static_assert(offsetof(BitLockSamplingDefaults, eos_token_count) == 124, "eos_token_count offset must be 124");
_Static_assert(offsetof(BitLockSamplingDefaults, eos_token_ids) == 128, "eos_token_ids offset must be 128");
_Static_assert(offsetof(BitLockSamplingDefaults, source_tier_mask) == 160, "source_tier_mask offset must be 160");
#endif

#ifdef __cplusplus
}
#endif

#endif /* BITLOCK_SAMPLING_ABI_H */

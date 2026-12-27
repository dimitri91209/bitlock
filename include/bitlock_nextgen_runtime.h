/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 BitLock Maintainers & Contributors */
/* Next-Generation Lossless Vulkan 1.3+ Runtime C-ABI (`libbitlock.so`). */

#ifndef BITLOCK_NEXTGEN_RUNTIME_H
#define BITLOCK_NEXTGEN_RUNTIME_H

#include <stddef.h>
#include <stdint.h>
#include "bitlock_sampling_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BitLockNextGenModelHandle BitLockNextGenModelHandle;

typedef struct BitLockNextGenModelInfo {
    uint64_t total_file_bytes;
    uint64_t vram_weight_bytes;
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t num_hidden_layers;
    uint32_t num_experts;
    uint32_t is_nextgen_quantized;
    uint32_t supports_mode_a_speculative;
} BitLockNextGenModelInfo;

#if defined(__cplusplus)
static_assert(sizeof(BitLockNextGenModelInfo) == 40u, "BitLockNextGenModelInfo must be 40 bytes");
static_assert(offsetof(BitLockNextGenModelInfo, vram_weight_bytes) == 8u, "vram_weight_bytes offset");
static_assert(offsetof(BitLockNextGenModelInfo, vocab_size) == 16u, "vocab_size offset");
static_assert(offsetof(BitLockNextGenModelInfo, supports_mode_a_speculative) == 36u, "supports_mode_a_speculative offset");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(BitLockNextGenModelInfo) == 40u, "BitLockNextGenModelInfo must be 40 bytes");
_Static_assert(offsetof(BitLockNextGenModelInfo, vram_weight_bytes) == 8u, "vram_weight_bytes offset");
_Static_assert(offsetof(BitLockNextGenModelInfo, vocab_size) == 16u, "vocab_size offset");
_Static_assert(offsetof(BitLockNextGenModelInfo, supports_mode_a_speculative) == 36u, "supports_mode_a_speculative offset");
#endif

BitLockNextGenModelHandle* bitlock_nextgen_load_model(
    const char* model_dir_utf8,
    uint32_t max_seq_len,
    uint32_t max_batch_n
);

int32_t bitlock_nextgen_model_info(
    const BitLockNextGenModelHandle* handle,
    BitLockNextGenModelInfo* out_info
);

void bitlock_nextgen_free_model(BitLockNextGenModelHandle* handle);

int32_t bitlock_nextgen_generate_greedy(
    BitLockNextGenModelHandle* handle,
    const uint32_t* prompt_ids,
    uint32_t prompt_len,
    uint32_t max_new_tokens,
    uint32_t* out_tokens,
    uint32_t* out_count,
    double* out_decode_tok_s
);

int32_t bitlock_nextgen_generate_graphed(
    BitLockNextGenModelHandle* handle,
    const uint32_t* prompt_ids,
    uint32_t prompt_len,
    uint32_t max_new_tokens,
    uint32_t enable_speculative,
    uint32_t* out_tokens,
    uint32_t* out_count,
    double* out_decode_tok_s
);

int32_t bitlock_nextgen_sampling_defaults(
    const BitLockNextGenModelHandle* handle,
    BitLockSamplingDefaults* out_defaults
);

int32_t bitlock_nextgen_generate(
    BitLockNextGenModelHandle* handle,
    const uint32_t* prompt_ids,
    uint32_t prompt_len,
    uint32_t max_new_tokens,
    const BitLockSamplingOptions* options_opt,
    uint32_t* out_tokens,
    uint32_t* out_token_count,
    uint32_t* out_finish_reason_opt,
    double* out_decode_tok_s_opt
);

int32_t bitlock_nextgen_run_multimodal_convs(
    BitLockNextGenModelHandle* handle,
    uint32_t* out_num_convs,
    uint64_t* out_hash_u64,
    uint64_t* out_total_elems
);

#ifdef __cplusplus
}
#endif

#endif /* BITLOCK_NEXTGEN_RUNTIME_H */

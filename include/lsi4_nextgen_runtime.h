/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 BitLock Maintainers & Contributors */
/* Next-Generation Lossless Vulkan 1.3+ Runtime C-ABI (`liblsi4.so`). */

#ifndef LSI4_NEXTGEN_RUNTIME_H
#define LSI4_NEXTGEN_RUNTIME_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Lsi4NextGenModelHandle Lsi4NextGenModelHandle;

typedef struct Lsi4NextGenModelInfo {
    uint64_t total_file_bytes;
    uint64_t vram_weight_bytes;
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t num_hidden_layers;
    uint32_t num_experts;
    uint32_t is_nextgen_quantized;
    uint32_t supports_mode_a_speculative;
} Lsi4NextGenModelInfo;

Lsi4NextGenModelHandle* lsi4_nextgen_load_model(
    const char* model_dir_utf8,
    uint32_t max_seq_len,
    uint32_t max_batch_n
);

int32_t lsi4_nextgen_model_info(
    const Lsi4NextGenModelHandle* handle,
    Lsi4NextGenModelInfo* out_info
);

void lsi4_nextgen_free_model(Lsi4NextGenModelHandle* handle);

int32_t lsi4_nextgen_generate_greedy(
    Lsi4NextGenModelHandle* handle,
    const uint32_t* prompt_ids,
    uint32_t prompt_len,
    uint32_t max_new_tokens,
    uint32_t* out_tokens,
    uint32_t* out_count,
    double* out_decode_tok_s
);

int32_t lsi4_nextgen_generate_graphed(
    Lsi4NextGenModelHandle* handle,
    const uint32_t* prompt_ids,
    uint32_t prompt_len,
    uint32_t max_new_tokens,
    uint32_t enable_speculative,
    uint32_t* out_tokens,
    uint32_t* out_count,
    double* out_decode_tok_s
);

int32_t lsi4_nextgen_run_multimodal_convs(
    Lsi4NextGenModelHandle* handle,
    uint32_t* out_num_convs,
    uint64_t* out_hash_u64,
    uint64_t* out_total_elems
);

#ifdef __cplusplus
}
#endif

#endif /* LSI4_NEXTGEN_RUNTIME_H */

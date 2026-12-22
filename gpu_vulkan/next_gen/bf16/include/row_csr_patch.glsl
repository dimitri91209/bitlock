// SPDX-License-Identifier: Apache-2.0
// 4 B (BF16) 64K-Chunked Row-CSR Exact Patch Helper (ZERO_TO_ONE_SPEC.md §1.3)
// Requires `sticky_i64_uvec2.glsl` included before this header.
// Entry format: (uint(raw_bf16_u16) << 16u) | uint(col_in_64k_chunk)
#ifndef NEXTGEN_ROW_CSR_PATCH_GLSL
#define NEXTGEN_ROW_CSR_PATCH_GLSL

// Unpack a raw BF16 weight (entry >> 16) and multiply by exact raw BF16 activation,
// merging into StickyAccI64.
StickyAccI64 merge_bf16_csr_entry(StickyAccI64 acc, uint csr_entry_u32, uint act_bf16_u16) {
    uint w_bf16 = csr_entry_u32 >> 16u;
    StickyAccI64 prod = sticky_i64_from_bf16_product(w_bf16, act_bf16_u16);
    return sticky_merge_i64(acc, prod);
}

#endif // NEXTGEN_ROW_CSR_PATCH_GLSL

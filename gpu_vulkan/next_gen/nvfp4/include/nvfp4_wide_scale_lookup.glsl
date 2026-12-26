// SPDX-License-Identifier: Apache-2.0
// Canonical wide-scale exception table binary search helper for FormatId::Nvfp4E2M1Delta4Scales (9).
// Include strictly after declaring `primary_weight_buf` (binding 0) and `pc` (Nvfp4Delta4PushConstants).
//
// Used by: gpu_vulkan/next_gen/nvfp4/gemv/gemv_nvfp4_draft_e2m1_delta4_sdot.comp,
//          gpu_vulkan/next_gen/nvfp4/moe/moe_gemv_3d_nvfp4_exact_n1.comp,
//          gpu_vulkan/next_gen/nvfp4/moe/moe_gemv_3d_nvfp4_draft_n1.comp
#ifndef NEXTGEN_NVFP4_WIDE_SCALE_LOOKUP_GLSL
#define NEXTGEN_NVFP4_WIDE_SCALE_LOOKUP_GLSL

uint nvfp4_lookup_wide_scale_row_buf1(uint global_tile_idx, uint row_local) {
    uint key = (global_tile_idx << 4u) | row_local;
    uint lo  = 0u;
    uint hi  = pc.wide_scale_exception_count;
    [[dont_unroll]] while (lo < hi) {
        uint mid       = lo + ((hi - lo) >> 1u);
        uint entry_key = primary_weight_buf.data[pc.wide_scale_table_u32 + (mid << 1u)];
        if (entry_key == key) {
            return primary_weight_buf.data[pc.wide_scale_table_u32 + (mid << 1u) + 1u];
        }
        if (entry_key < key) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return 0xFFFFFFFFu;
}

uint nvfp4_load_row_four_scales_buf1(uint global_tile_idx, uint tile_buf1_base, uint row_local, bool has_wide) {
    uint raw_four_scales = 0xFFFFFFFFu;
    if (has_wide) {
        uint bitmap_word = primary_weight_buf.data[pc.wide_scale_bitmap_u32 + (global_tile_idx >> 5u)];
        if (((bitmap_word >> (global_tile_idx & 31u)) & 1u) != 0u) {
            raw_four_scales = nvfp4_lookup_wide_scale_row_buf1(global_tile_idx, row_local);
        }
    }
    if (raw_four_scales == 0xFFFFFFFFu) {
        uint row_quad   = row_local >> 2u;
        uint scale_base = tile_buf1_base + 96u + row_quad * 3u;
        uint word24     = nvfp4_extract_row_scale24(
            primary_weight_buf.data[scale_base + 0u],
            primary_weight_buf.data[scale_base + 1u],
            primary_weight_buf.data[scale_base + 2u],
            row_local & 3u
        );
        raw_four_scales = nvfp4_unpack_delta4_to_raw4(word24);
    }
    return raw_four_scales;
}

#endif // NEXTGEN_NVFP4_WIDE_SCALE_LOOKUP_GLSL

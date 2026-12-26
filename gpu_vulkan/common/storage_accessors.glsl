// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef BITLOCK_GPU_VULKAN_STORAGE_ACCESSORS_GLSL
#define BITLOCK_GPU_VULKAN_STORAGE_ACCESSORS_GLSL

// gpu_vulkan/common/storage_accessors.glsl — Unified Cross-Vendor Memory Access Layer Across
// Profile_Full (KHR_8bit/16bit_storage + shaderInt8/16/64 + optional BDA) and Profile_Core13
// (Packed uint32_t Bitfield Extraction/Stores + Wait-Free 16-Bit Atomic Tail Stores).
//
// What this module computes:
//   Single canonical definition of bounds-safe byte/halfword/word SSBO loaders, typed element
//   loaders (FP32, BF16, FP16, FP8 E4M3/E5M2, UE4M3, E8M0, INT8/UINT8, NVFP4, INT4/UINT4, NF4),
//   companion scale and zero-point loaders, swizzled-tile scale loaders, and wait-free 16-bit
//   output slot writers that execute bit-identically on both Profile_Full and Profile_Core13.
//
// Used by:
//   - All compute shaders under gpu_vulkan/{epilogue,gemv,gemm,moe,funnel,conv}/.
//
// Calls:
//   - Pure-integer bijections in gpu_vulkan/include/{common_types, integer_float_bijections}.glsl.

#include "common_types.glsl"
#include "integer_float_bijections.glsl"

// ============================================================================
// 1. Word-Packed SSBO Safe Byte / Halfword / Unaligned-Word Access Macros
// ============================================================================

#define BITLOCK_LOAD_BYTE_UNCHECKED(arr_u32, byte_off) \
    (((arr_u32)[(byte_off) >> 2u] >> (((byte_off) & 3u) << 3u)) & 0xFFu)

#define BITLOCK_LOAD_U16_ALIGNED(arr_u32, byte_off) \
    (((arr_u32)[(byte_off) >> 2u] >> (((byte_off) & 2u) << 3u)) & 0xFFFFu)

#define BITLOCK_LOAD_U16_ELEM(arr_u32, elem16_idx) \
    (((arr_u32)[(elem16_idx) >> 1u] >> (((elem16_idx) & 1u) << 4u)) & 0xFFFFu)

#define BITLOCK_LOAD_BYTE_SAFE(arr_u32, byte_len, byte_off, out_byte) \
    do { \
        uint _bo = (byte_off); \
        uint _bl = (byte_len); \
        uint _mw = (_bl + 3u) >> 2u; \
        uint _wi = _bo >> 2u; \
        uint _sw = (_wi < _mw) ? _wi : 0u; \
        uint _w = (_mw > 0u) ? (arr_u32)[_sw] : 0u; \
        uint _b = (_w >> ((_bo & 3u) << 3u)) & 0xFFu; \
        (out_byte) = (_bo < _bl) ? _b : 0u; \
    } while (false)

#define BITLOCK_LOAD_U16_SAFE(arr_u32, byte_len, byte_off, out_u16) \
    do { \
        uint _b0_u16 = 0u; \
        uint _b1_u16 = 0u; \
        BITLOCK_LOAD_BYTE_SAFE((arr_u32), (byte_len), (byte_off), _b0_u16); \
        BITLOCK_LOAD_BYTE_SAFE((arr_u32), (byte_len), (byte_off) + 1u, _b1_u16); \
        (out_u16) = _b0_u16 | (_b1_u16 << 8u); \
    } while (false)

#define BITLOCK_LOAD_U32_SAFE(arr_u32, byte_len, byte_off, out_u32) \
    do { \
        uint _bo = (byte_off); \
        uint _bl = (byte_len); \
        uint _mw = (_bl + 3u) >> 2u; \
        uint _w0 = _bo >> 2u; \
        uint _sw0 = (_w0 < _mw) ? _w0 : 0u; \
        uint _lo = (_mw > 0u) ? (arr_u32)[_sw0] : 0u; \
        uint _hi = (_w0 + 1u < _mw) ? (arr_u32)[_w0 + 1u] : 0u; \
        uint _rem = _bo & 3u; \
        uint _val = (_rem == 0u) ? _lo : ((_lo >> (_rem * 8u)) | (_hi << ((4u - _rem) * 8u))); \
        (out_u32) = (_bo < _bl) ? _val : 0u; \
    } while (false)

// Wait-free 16-bit halfword write into packed uint32_t SSBO (0 CAS loops, 0 16-bit storage needed).
#define BITLOCK_ATOMIC_STORE_U16_SLOT(arr_u32, elem16_idx, h16) \
    do { \
        uint _eidx = (elem16_idx); \
        uint _widx = _eidx >> 1u; \
        uint _hi = _eidx & 1u; \
        uint _keep = (_hi != 0u) ? 0x0000FFFFu : 0xFFFF0000u; \
        uint _ins = (_hi != 0u) ? (((h16) & 0xFFFFu) << 16u) : ((h16) & 0xFFFFu); \
        atomicAnd((arr_u32)[_widx], _keep); \
        atomicOr((arr_u32)[_widx], _ins); \
    } while (false)

// ============================================================================
// 2. Typed Element Word-Index Helper & Pure-Integer Value Decoders
// ============================================================================

uint bitlock_elem_word_idx(uint idx, uint dtype) {
    if (dtype == BITLOCK_GPU_DTYPE_F32 || dtype == BITLOCK_GPU_DTYPE_I32 || dtype == BITLOCK_GPU_DTYPE_U32) {
        return idx;
    }
    if (dtype == BITLOCK_GPU_DTYPE_BF16 || dtype == BITLOCK_GPU_DTYPE_F16
        || dtype == BITLOCK_GPU_DTYPE_U16 || dtype == BITLOCK_GPU_DTYPE_I16) {
        return idx >> 1u;
    }
    if (dtype == BITLOCK_GPU_DTYPE_I4_PACKED || dtype == BITLOCK_GPU_DTYPE_U4_PACKED
        || dtype == BITLOCK_GPU_DTYPE_NVFP4 || dtype == BITLOCK_GPU_DTYPE_NF4) {
        return idx >> 3u;
    }
    return idx >> 2u;
}

uint bitlock_decode_act_word_f32_bits(uint raw_word, uint idx, uint dtype) {
    if (dtype == BITLOCK_GPU_DTYPE_F32) {
        return raw_word;
    }
    if (dtype == BITLOCK_GPU_DTYPE_BF16 || dtype == BITLOCK_GPU_DTYPE_F16) {
        uint h = (raw_word >> ((idx & 1u) << 4u)) & 0xFFFFu;
        return (dtype == BITLOCK_GPU_DTYPE_F16) ? f16_to_f32_bits_int(h) : bf16_to_f32_bits_int(h);
    }
    if (dtype == BITLOCK_GPU_DTYPE_F8_E4M3 || dtype == BITLOCK_GPU_DTYPE_F8_E5M2
        || dtype == BITLOCK_GPU_DTYPE_UE4M3 || dtype == BITLOCK_GPU_DTYPE_E8M0) {
        uint b = (raw_word >> ((idx & 3u) << 3u)) & 0xFFu;
        if (dtype == BITLOCK_GPU_DTYPE_E8M0) return decode_e8m0_to_f32_bits_int(b);
        return (dtype == BITLOCK_GPU_DTYPE_F8_E5M2)
            ? decode_f8e5m2_to_f32_bits_int(b)
            : decode_f8e4m3_to_f32_bits_int((dtype == BITLOCK_GPU_DTYPE_UE4M3) ? (b & 0x7Fu) : b);
    }
    if (dtype == BITLOCK_GPU_DTYPE_NF4) {
        uint nib = (raw_word >> ((idx & 7u) << 2u)) & 0xFu;
        return decode_nf4_exact_to_f32_bits_int(nib);
    }
    int vi = 0;
    int exp_adj = 0;
    if (dtype == BITLOCK_GPU_DTYPE_I8 || dtype == BITLOCK_GPU_DTYPE_U8) {
        uint b = (raw_word >> ((idx & 3u) << 3u)) & 0xFFu;
        vi = (dtype == BITLOCK_GPU_DTYPE_I8) ? sign_extend_i8(b) : int(b);
    } else {
        uint nib = (raw_word >> ((idx & 7u) << 2u)) & 0xFu;
        if (dtype == BITLOCK_GPU_DTYPE_NVFP4) {
            vi = decode_e2m1_twice_i32(nib);
            exp_adj = -1;
        } else if (dtype == BITLOCK_GPU_DTYPE_I4_PACKED) {
            vi = sign_extend_i4(nib);
        } else {
            vi = int(nib);
        }
    }
    return small_i32_exp2_to_f32_bits_int(vi, exp_adj);
}

int bitlock_decode_discrete_i8_word(uint raw_word, uint idx, uint act_dtype) {
    bool is8 = (act_dtype == BITLOCK_GPU_DTYPE_I8 || act_dtype == BITLOCK_GPU_DTYPE_U8);
    if (is8) {
        uint b = (raw_word >> ((idx & 3u) << 3u)) & 0xFFu;
        return (act_dtype == BITLOCK_GPU_DTYPE_I8) ? sign_extend_i8(b) : int(b);
    }
    uint nib = (raw_word >> ((idx & 7u) << 2u)) & 0xFu;
    if (act_dtype == BITLOCK_GPU_DTYPE_NVFP4) return decode_e2m1_twice_i32(nib);
    if (act_dtype == BITLOCK_GPU_DTYPE_I4_PACKED) return sign_extend_i4(nib);
    return int(nib);
}

int bitlock_decode_int_fp4_twice_word(uint raw_word, uint idx, uint dtype) {
    bool is_8b = (dtype == BITLOCK_GPU_DTYPE_I8 || dtype == BITLOCK_GPU_DTYPE_U8);
    if (is_8b) {
        uint b = (raw_word >> ((idx & 3u) << 3u)) & 0xFFu;
        return shl_i32_safe((dtype == BITLOCK_GPU_DTYPE_I8) ? sign_extend_i8(b) : int(b), 1u);
    }
    uint nib = (raw_word >> ((idx & 7u) << 2u)) & 0xFu;
    if (dtype == BITLOCK_GPU_DTYPE_NVFP4) {
        return decode_e2m1_twice_i32(nib);
    }
    return shl_i32_safe((dtype == BITLOCK_GPU_DTYPE_I4_PACKED) ? sign_extend_i4(nib) : int(nib), 1u);
}

uint bitlock_decode_scale_word_f32_bits(uint raw_word, uint s_idx, uint scale_dtype) {
    if (scale_dtype == BITLOCK_GPU_DTYPE_F32) {
        return raw_word;
    }
    if (scale_dtype == BITLOCK_GPU_DTYPE_BF16 || scale_dtype == BITLOCK_GPU_DTYPE_F16) {
        uint h = (raw_word >> ((s_idx & 1u) << 4u)) & 0xFFFFu;
        return (scale_dtype == BITLOCK_GPU_DTYPE_F16) ? f16_to_f32_bits_int(h) : bf16_to_f32_bits_int(h);
    }
    uint b = (raw_word >> ((s_idx & 3u) << 3u)) & 0xFFu;
    if (scale_dtype == BITLOCK_GPU_DTYPE_E8M0) return decode_e8m0_to_f32_bits_int(b);
    if (scale_dtype == BITLOCK_GPU_DTYPE_F8_E5M2) return decode_f8e5m2_to_f32_bits_int(b);
    return decode_f8e4m3_to_f32_bits_int((scale_dtype == BITLOCK_GPU_DTYPE_UE4M3) ? (b & 0x7Fu) : b);
}

#define BITLOCK_LOAD_ACT_DYADIC(arr_u32, idx, dtype) \
    unpack_word_to_dyadic_int((arr_u32)[bitlock_elem_word_idx((idx), (dtype))], (idx), (dtype))

#define BITLOCK_LOAD_ACT_F32_BITS(arr_u32, idx, dtype) \
    bitlock_decode_act_word_f32_bits((arr_u32)[bitlock_elem_word_idx((idx), (dtype))], (idx), (dtype))

#define BITLOCK_LOAD_DISCRETE_I8(arr_u32, idx, dtype) \
    bitlock_decode_discrete_i8_word((arr_u32)[bitlock_elem_word_idx((idx), (dtype))], (idx), (dtype))

#define BITLOCK_LOAD_SCALE_F32_BITS(arr_u32, s_idx, scale_dtype) \
    bitlock_decode_scale_word_f32_bits((arr_u32)[bitlock_elem_word_idx((s_idx), (scale_dtype))], (s_idx), (scale_dtype))

#define BITLOCK_LOAD_INT_FP4_TWICE_I32(arr_u32, idx, dtype) \
    bitlock_decode_int_fp4_twice_word((arr_u32)[bitlock_elem_word_idx((idx), (dtype))], (idx), (dtype))

#define BITLOCK_LOAD_TILE_SCALE_BITS(arr_u32, sc_base_word, scale_fmt, row16, slot, out_bits) \
    do { \
        uint _sf = (scale_fmt); \
        uint _r = (row16); \
        uint _sl = (slot); \
        uint _bw = (sc_base_word); \
        if (_sf == BITLOCK_GPU_TILE_SCALE_BF16_16 || (_sf == BITLOCK_GPU_TILE_SCALE_BF16_PAIR_16 && _sl != 2u)) { \
            if (_sf == BITLOCK_GPU_TILE_SCALE_BF16_16 && _sl != 0u) { \
                (out_bits) = 0u; \
            } else { \
                uint _base = (_sl == 1u) ? 8u : 0u; \
                uint _w = (arr_u32)[_bw + _base + (_r >> 1u)]; \
                uint _h = (_w >> ((_r & 1u) << 4u)) & 0xFFFFu; \
                (out_bits) = bf16_to_f32_bits_int(_h); \
            } \
        } else if (_sf == BITLOCK_GPU_TILE_SCALE_F32_16 || (_sf == BITLOCK_GPU_TILE_SCALE_F32_AFFINE_16 && _sl != 1u)) { \
            if (_sf == BITLOCK_GPU_TILE_SCALE_F32_16 && _sl != 0u) { \
                (out_bits) = 0u; \
            } else { \
                uint _base = (_sl == 2u) ? 16u : 0u; \
                (out_bits) = (arr_u32)[_bw + _base + _r]; \
            } \
        } else { \
            (out_bits) = (_sf == BITLOCK_GPU_TILE_SCALE_NONE && _sl == 0u) ? 0x3F800000u : 0u; \
        } \
    } while (false)

#endif // BITLOCK_GPU_VULKAN_STORAGE_ACCESSORS_GLSL

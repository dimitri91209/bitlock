// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/funnel/funnel_pass1_vdot_wmma.hpp — Stage 3C (RDNA 4 Wave32): ExactFunnel Pass-1
// Plane-A Screening Kernels Using 1-Cycle V_DOT (N = 1) & 8-Bit Integer Matrix-Core WMMA (N > 1),
// Plus Shared ExactFunnel Element-Unpack & Epilogue Helpers.
//
// What this module computes:
//   Evaluates ExactFunnel Pass-1 Plane-A vocabulary scores across all M rows on RDNA 4 (gfx1201,
//   gfx1200, Wave32):
//     1. lsi4_rdna4_funnel_plane_a_mc_f32: Block-64 two-plane / raw Matrix-Core Plane-A evaluator.
//     2. lsi4_rdna4_funnel_int8_plane_a_mc_f32: 8-Wave (256-thread) swizzled INT8 (subformat 7)
//        Matrix-Core Plane-A evaluator for multi-token N > 1 batches.
//     3. lsi4_rdna4_funnel_int8_plane_a_n1_mc_f32: Dedicated single-token N = 1 inline-sliced
//        8-Wave swizzled INT8 (subformat 7) Plane-A evaluator using 1-cycle v_dot4_i32_iu8 +
//        __builtin_amdgcn_permlanex16 cross-half reduction (0 ds_bpermute, <= 96 VGPRs).
//
// Why its math is exact:
//   Plane-A weights and BFP24/BFP16/INT8 sliced activations multiply in exact 32-bit integer
//   dot/WMMA instructions, shift-combine in 64-bit integers, and merge inside StickyAccI64 before
//   one ties-to-even IEEE-754 conversion for scores_colmajor and optional direct y_out_u32 output.
//
// Used by:
//   - Included by gpu_amd/rdna4/funnel/funnel_pass3_exact.hpp and gpu_amd/lsi4_rdna4_gfx120x.cpp.
//   - Launched by engine/src/backends/hip/kernel_launchers.rs and
//     engine/src/runtime/funnel_executor.rs.
//
// Calls:
//   - Shared primitives in gpu_amd/rdna4/common/ieee754_chunk_epilogue.hpp.

#include "../common/ieee754_chunk_epilogue.hpp"

// Dedicated 1,088-byte RDNA 4 Wave32 Local Data Share layout (<= 2,048 B/wave -> full 16-wave/CU
// occupancy and zero rsrc1_hw_vgpr padding traps on gfx1201/gfx1200; accumulators live in VGPRs).
template <bool USE_U128>
struct __attribute__((aligned(16))) Rdna4FunnelMcLds {
    i32 q_exp_s[16];
    u32 rem_sig[8][32];
};

template <bool ALLOW_F8 = true>
static __attribute__((always_inline)) u32 load_funnel_f32_bits_rdna4(
    CGPtr<u32> ptr, u32 idx, u32 dt_in
) {
    u32 dt = __builtin_amdgcn_readfirstlane(dt_in);
    if (dt == LSI4_GPU_DTYPE_F32) {
        return ptr[idx];
    }
    if (!ALLOW_F8 || dt == LSI4_GPU_DTYPE_BF16 || dt == LSI4_GPU_DTYPE_F16) {
        u32 h = (ptr[idx >> 1u] >> ((idx & 1u) << 4u)) & 0xFFFFu;
        return (dt == LSI4_GPU_DTYPE_F16) ? f16_to_f32_bits_int(h) : (h << 16u);
    }
    u32 b = (ptr[idx >> 2u] >> ((idx & 3u) << 3u)) & 0xFFu;
    if (dt == LSI4_GPU_DTYPE_E8M0) return decode_e8m0_to_f32_bits_int(b);
    if (dt == LSI4_GPU_DTYPE_F8_E5M2) return decode_f8e5m2_to_f32_bits_int(b);
    return decode_f8e4m3_to_f32_bits_int((dt == LSI4_GPU_DTYPE_UE4M3) ? (b & 0x7Fu) : b);
}

static __attribute__((always_inline)) u32 funnel_u32_at_byte_clamped(
    CGPtr<u32> buf, u32 max_words, u32 byte_off
) {
    u32 wi = byte_off >> 2u;
    if (wi >= max_words) return 0u;
    u32 w0 = buf[wi];
    u32 w1 = (wi + 1u < max_words) ? buf[wi + 1u] : 0u;
    u32 sel = 0x03020100u + (byte_off & 3u) * 0x01010101u;
    return __builtin_amdgcn_perm(w1, w0, sel);
}

static __attribute__((always_inline)) void resolve_v3_plane_b_view_g_rdna4(
    CGPtr<u32> planes_u32,
    u32 planes_len,
    CGPtr<u32> plan_desc_u32,
    CGPtr<u32>& out_b_u32,
    u32& out_b_len,
    u32& out_b_base
) {
    resolve_v3_plane_b_view<true>(planes_u32, planes_len, plan_desc_u32, out_b_u32, out_b_len, out_b_base);
}

// Compact raw/block64 element decoder (0 float ops) for ExactFunnel.
template <bool ALLOW_SPLIT3, bool ALLOW_CLZ_KB1>
static __attribute__((always_inline)) u32 decode_funnel_block64_or_raw_f32_bits_rdna4(
    CGPtr<u32> planes_u32,
    u32 max_words,
    u32 planes_len,
    CGPtr<u32> b_u32,
    u32 b_max_words,
    u32 b_len,
    u32 off_a,
    u32 meta_a,
    u32 off_b,
    u32 meta_b,
    u32 native_dtype,
    u32 E_bits,
    u32 P_bits,
    u32 lane64,
    bool include_plane_b
) {
    u32 enc_a = meta_a & LSI4_GPU_BLK_META_ENC_MASK;
    if (enc_a == LSI4_GPU_ENC_ZERO_SENTINEL) {
        return 0u;
    }
    CGPtr<u32> raw_u32 = planes_u32;
    u32 raw_max_words = max_words;
    u32 raw_len = planes_len;
    u32 raw_off = off_a;
    u32 raw_idx = lane64;
    u32 raw_dt = native_dtype;
    bool use_raw = false;
    u32 ieee_raw = 0u;

    if (enc_a == LSI4_GPU_ENC_PASSTHROUGH || enc_a == LSI4_GPU_ENC_BF16_CAST
        || enc_a == LSI4_GPU_ENC_F16_CAST || enc_a == LSI4_GPU_ENC_F32_CAST) {
        use_raw = true;
        raw_dt = (enc_a == LSI4_GPU_ENC_BF16_CAST) ? LSI4_GPU_DTYPE_BF16
               : ((enc_a == LSI4_GPU_ENC_F16_CAST) ? LSI4_GPU_DTYPE_F16
               : ((enc_a == LSI4_GPU_ENC_F32_CAST) ? LSI4_GPU_DTYPE_F32 : native_dtype));
    } else if ((ALLOW_SPLIT3 && enc_a == LSI4_GPU_ENC_SPLIT3_BF16)
               || (ALLOW_CLZ_KB1 && enc_a == LSI4_GPU_ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ)) {
        u32 hdr = funnel_u32_at_byte_clamped(planes_u32, max_words, off_a);
        u32 e_max = hdr & 0xFFFFu;
        u32 hdr_flags = (hdr >> 16u) & 0xFFu;
        u32 esc_count = (hdr >> 24u) & 0xFFu;
        u32 de_bits = hdr_flags & 0x0Fu;
        bool has_z = (hdr_flags & 0x80u) != 0u;
        bool has_e = esc_count > 0u;
        u32 pos = off_a + 4u;
        u32 z_lo = has_z ? funnel_u32_at_byte_clamped(planes_u32, max_words, pos) : 0u;
        u32 z_hi = has_z ? funnel_u32_at_byte_clamped(planes_u32, max_words, pos + 4u) : 0u;
        pos += has_z ? 8u : 0u;
        u32 e_lo = has_e ? funnel_u32_at_byte_clamped(planes_u32, max_words, pos) : 0u;
        u32 e_hi = has_e ? funnel_u32_at_byte_clamped(planes_u32, max_words, pos + 4u) : 0u;
        pos += has_e ? 8u : 0u;
        if (mask64_test_bit_v3(z_lo, z_hi, lane64) != 0u) {
            return 0u;
        }
        u32 s_lo = z_lo | e_lo;
        u32 s_hi = z_hi | e_hi;
        u32 n_coded = 64u - ((u32)__builtin_popcount(s_lo) + (u32)__builtin_popcount(s_hi));
        bool is_esc = (mask64_test_bit_v3(e_lo, e_hi, lane64) != 0u);
        u32 coded_idx = lane64 - mask64_popcnt_below_v3(s_lo, s_hi, lane64);
        u32 esc_idx = mask64_popcnt_below_v3(e_lo, e_hi, lane64);
        if (ALLOW_CLZ_KB1 && (!ALLOW_SPLIT3 || enc_a == LSI4_GPU_ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ)) {
            u32 L_bits = 1u + de_bits + P_bits;
            if (is_esc) {
                use_raw = true;
                raw_off = pos + ((n_coded * L_bits + 7u) >> 3u);
                raw_idx = esc_idx;
            } else {
                u32 bit_pos = coded_idx * L_bits;
                u32 w_m = funnel_u32_at_byte_clamped(planes_u32, max_words, pos + (bit_pos >> 3u)) >> (bit_pos & 7u);
                u32 mant = w_m & ((1u << P_bits) - 1u);
                u32 top_pos = bit_pos + P_bits;
                u32 w_t = funnel_u32_at_byte_clamped(planes_u32, max_words, pos + (top_pos >> 3u)) >> (top_pos & 7u);
                u32 de = w_t & ((1u << de_bits) - 1u);
                u32 sign = (w_t >> de_bits) & 1u;
                ieee_raw = (sign << (E_bits + P_bits)) | ((e_max - de) << P_bits) | mant;
            }
        } else if constexpr (ALLOW_SPLIT3) {
            u32 hi_m = 7u - de_bits;
            u32 lo_m = P_bits - hi_m;
            bool use_b = include_plane_b
                && ((meta_b & LSI4_GPU_BLK_META_ENC_MASK) != LSI4_GPU_ENC_ZERO_SENTINEL);
            if (is_esc) {
                if (!use_b) return 0u;
                use_raw = true;
                raw_u32 = b_u32;
                raw_max_words = b_max_words;
                raw_len = b_len;
                raw_off = off_b + ((n_coded * lo_m + 7u) >> 3u);
                raw_idx = esc_idx;
            } else {
                u32 ba = funnel_u32_at_byte_clamped(planes_u32, max_words, pos + coded_idx) & 0xFFu;
                u32 sign = (ba >> 7u) & 1u;
                u32 de = (ba >> hi_m) & ((1u << de_bits) - 1u);
                u32 mant_hi = ba & ((1u << hi_m) - 1u);
                u32 low_part = (lo_m >= 1u) ? (1u << (lo_m - 1u)) : 0u;
                if (use_b) {
                    u32 bit_lo = coded_idx * lo_m;
                    u32 w_lo = funnel_u32_at_byte_clamped(b_u32, b_max_words, off_b + (bit_lo >> 3u)) >> (bit_lo & 7u);
                    low_part = (lo_m > 0u) ? (w_lo & ((1u << lo_m) - 1u)) : 0u;
                }
                ieee_raw = (sign << (E_bits + P_bits)) | ((e_max - de) << P_bits) | (mant_hi << lo_m) | low_part;
            }
        }
    } else {
        return 0u;
    }

    if (use_raw) {
        u32 elem_bytes = (raw_dt == LSI4_GPU_DTYPE_F32) ? 4u
                       : ((raw_dt == LSI4_GPU_DTYPE_BF16 || raw_dt == LSI4_GPU_DTYPE_F16) ? 2u : 1u);
        u32 bo = raw_off + raw_idx * elem_bytes;
        if (bo + elem_bytes > raw_len) return 0u;
        u32 w = funnel_u32_at_byte_clamped(raw_u32, raw_max_words, bo);
        if (elem_bytes == 4u) return w;
        ieee_raw = (elem_bytes == 2u) ? (w & 0xFFFFu) : (w & 0xFFu);
        native_dtype = raw_dt;
    }

    if (native_dtype == LSI4_GPU_DTYPE_F32) return ieee_raw;
    if (native_dtype == LSI4_GPU_DTYPE_BF16) return (ieee_raw & 0xFFFFu) << 16u;
    if (native_dtype == LSI4_GPU_DTYPE_F16) return f16_to_f32_bits_int(ieee_raw);
    if (native_dtype == LSI4_GPU_DTYPE_F8_E5M2) return decode_f8e5m2_to_f32_bits_int(ieee_raw);
    return decode_f8e4m3_to_f32_bits_int(ieee_raw);
}

static __attribute__((always_inline)) void mul_dyadic_w_by_f32_bits_rdna4(
    i64& w_sig, i32& w_exp, u32 sc_bits
) {
    u32 mag_sc = sc_bits & 0x7FFFFFFFu;
    if (w_sig == 0LL || mag_sc == 0u || mag_sc >= 0x7F800000u) {
        w_sig = 0LL; w_exp = 0; return;
    }
    u32 eraw = mag_sc >> 23u;
    u32 frac = mag_sc & 0x007FFFFFu;
    u32 lz = (eraw == 0u) ? ((u32)__builtin_clz(frac | 1u) - 8u) : 0u;
    i64 s24 = (i64)((eraw == 0u) ? (frac << lz) : (0x00800000u | frac));
    if ((sc_bits >> 31u) != 0u) s24 = -s24;
    i32 es = (eraw == 0u) ? (-149 - (i32)lz) : ((i32)eraw - 150);
    w_sig *= s24;
    w_exp += es;
}

template <bool INC_PLANE_B, bool IS_SUBFMT7_FAM>
static __attribute__((always_inline)) void decode_funnel_elem_sig32_rdna4(
    CGPtr<u32> planes_u32,
    u32 max_words,
    u32 planes_len,
    CGPtr<u32> plan_desc_u32,
    CGPtr<u32> mc_plan_u32,
    CGPtr<u32> tile_dir_u32,
    CGPtr<u32> blk_dir_a_u32,
    CGPtr<u32> blk_dir_b_u32,
    u32 row_m,
    u32 kg,
    u32 M,
    u32 K,
    u32 native_dtype,
    u32 E_bits,
    u32 P_bits,
    bool rt_inc_b,
    bool has_plane_b,
    u32& sig32_out,
    i32& lsb_exp_out,
    u32& sign_out,
    u32& is_h64_out
) {
    sig32_out = 0u;
    lsb_exp_out = -32768;
    sign_out = 0u;
    is_h64_out = 0u;
    if (kg >= K || row_m >= M) {
        return;
    }

    i64 w_sig = 0LL;
    i32 w_exp = 0;
    u32 elem_idx = row_m * K + kg;
    u32 blk64 = elem_idx >> 6u;
    u32 lane64 = elem_idx & 63u;
    bool do_b = INC_PLANE_B && rt_inc_b && has_plane_b;
    CGPtr<u32> b_u32 = planes_u32;
    u32 b_len = planes_len, b_base = 0u;
    if constexpr (INC_PLANE_B) {
        if (do_b) {
            resolve_v3_plane_b_view_g_rdna4(planes_u32, planes_len, plan_desc_u32, b_u32, b_len, b_base);
        }
    }
    u32 b_max_words = (b_len + 3u) >> 2u;

    if constexpr (IS_SUBFMT7_FAM) {
        (void)blk_dir_a_u32; (void)E_bits; (void)P_bits;
        u32 num_b64 = (K + 63u) >> 6u;
        u32 tile_id = (row_m >> 4u) * num_b64 + (kg >> 6u);
        u32 j = kg & 63u, r = row_m & 15u;
        u32 bo_iu8 = (j >> 4u) * 256u + ((((j >> 3u) & 1u) << 4u) | r) * 8u + (j & 7u);

        #pragma clang loop unroll(disable)
        for (u32 pl = 0u; pl < (do_b ? 2u : 1u); ++pl) {
            i64 t_sig = 0LL;
            i32 t_exp = 0;
            u32 p_off = 0u, va_rel = 0u, sc_rel = 0u, scale_fmt = 0u, va_slices = 0u, t_idx = tile_id;
            CGPtr<u32> src_u32 = (pl == 0u) ? planes_u32 : b_u32;
            u32 src_words = (pl == 0u) ? max_words : b_max_words;
            u32 src_len = (pl == 0u) ? planes_len : b_len;
            bool run_swiz = false;

            if (pl == 0u) {
                if (mc_plan_u32 != nullptr) {
                    u32 b_idx = 0u, dir_sub = 7u;
                    if (tile_dir_u32 != nullptr) {
                        t_idx = tile_dir_u32[tile_id * 2u + 0u];
                        u32 bm = tile_dir_u32[tile_id * 2u + 1u];
                        dir_sub = (bm >> 8u) & 0xFFu;
                        b_idx = bm & 0xFFu;
                    }
                    if (dir_sub != LSI4_GPU_TILE_SUBFMT_ZERO && b_idx < mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]) {
                        u32 bbase = LSI4_MC_HEADER_WORDS + b_idx * LSI4_MC_BUCKET_WORDS;
                        u32 cfg4 = mc_plan_u32[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG];
                        if ((cfg4 & 0xFFu) == LSI4_GPU_TILE_SUBFMT_DENSE_INT8) {
                            scale_fmt = (cfg4 >> 8u) & 0xFFu;
                            va_slices = (cfg4 >> 16u) & 0xFFu;
                            is_h64_out = (mc_plan_u32[bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG] >> 8u) & 1u;
                            p_off = mc_plan_u32[bbase + LSI4_MC_BUCKET_PLANE_OFF];
                            va_rel = mc_plan_u32[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF];
                            sc_rel = mc_plan_u32[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF];
                            run_swiz = true;
                        }
                    }
                }
            } else {
                u32 uni_b_meta = plan_desc_u32[LSI4_V3_DESC_UNI_B_META];
                if (blk_dir_b_u32 == nullptr && (uni_b_meta & LSI4_GPU_BLK_META_ENC_MASK) == LSI4_GPU_ENC_SWIZZLED_INT8) {
                    u32 raw_p_off = plan_desc_u32[LSI4_V3_DESC_UNI_B_OFF];
                    p_off = (raw_p_off >= b_base) ? (raw_p_off - b_base) : 0u;
                    if (p_off + 32u <= src_len && funnel_u32_at_byte_clamped(src_u32, src_words, p_off) == LSI4_GPU_V3_TILE_PLANE_MAGIC) {
                        u32 w1 = funnel_u32_at_byte_clamped(src_u32, src_words, p_off + 4u);
                        u32 tcnt = funnel_u32_at_byte_clamped(src_u32, src_words, p_off + 8u);
                        va_rel = funnel_u32_at_byte_clamped(src_u32, src_words, p_off + 16u);
                        sc_rel = funnel_u32_at_byte_clamped(src_u32, src_words, p_off + 20u);
                        u32 idx_rel = funnel_u32_at_byte_clamped(src_u32, src_words, p_off + 28u);
                        scale_fmt = (w1 >> 8u) & 0xFFu;
                        va_slices = (w1 >> 16u) & 0xFFu;
                        if ((w1 & 0xFFu) == LSI4_GPU_TILE_SUBFMT_DENSE_INT8 && idx_rel == 0u && tile_id < tcnt) {
                            t_idx = tile_id;
                            run_swiz = true;
                        }
                    }
                } else {
                    u32 raw_off_b = (blk_dir_b_u32 != nullptr) ? blk_dir_b_u32[blk64 * 2u] : (plan_desc_u32[LSI4_V3_DESC_UNI_B_OFF] + blk64 * plan_desc_u32[LSI4_V3_DESC_UNI_B_STRIDE]);
                    u32 off_b = (raw_off_b >= b_base) ? (raw_off_b - b_base) : 0u;
                    u32 meta_b = (blk_dir_b_u32 != nullptr) ? blk_dir_b_u32[blk64 * 2u + 1u] : uni_b_meta;
                    u32 enc_b = meta_b & LSI4_GPU_BLK_META_ENC_MASK;
                    if (enc_b == LSI4_GPU_ENC_PASSTHROUGH || enc_b == LSI4_GPU_ENC_BF16_CAST
                        || enc_b == LSI4_GPU_ENC_F16_CAST || enc_b == LSI4_GPU_ENC_F32_CAST) {
                        u32 rdt = (enc_b == LSI4_GPU_ENC_BF16_CAST) ? LSI4_GPU_DTYPE_BF16
                                : ((enc_b == LSI4_GPU_ENC_F16_CAST) ? LSI4_GPU_DTYPE_F16
                                : ((enc_b == LSI4_GPU_ENC_F32_CAST) ? LSI4_GPU_DTYPE_F32 : native_dtype));
                        u32 eb = (rdt == LSI4_GPU_DTYPE_F32) ? 4u : ((rdt == LSI4_GPU_DTYPE_BF16 || rdt == LSI4_GPU_DTYPE_F16) ? 2u : 1u);
                        u32 bo = off_b + lane64 * eb;
                        if (bo + eb <= src_len) {
                            u32 rw = funnel_u32_at_byte_clamped(src_u32, src_words, bo);
                            u32 fb = (rdt == LSI4_GPU_DTYPE_F32) ? rw
                                   : ((rdt == LSI4_GPU_DTYPE_BF16) ? ((rw & 0xFFFFu) << 16u)
                                   : ((rdt == LSI4_GPU_DTYPE_F16) ? f16_to_f32_bits_int(rw & 0xFFFFu) : 0u));
                            StickyAccI64 tu = unpack_ieee_f32_bits_to_sticky_i64(fb);
                            t_sig = tu.acc; t_exp = tu.exp2;
                        }
                    }
                }
            }

            if (run_swiz) {
                u32 sc_stride = tile_scale_byte_stride(scale_fmt);
                u32 va_off = p_off + va_rel + t_idx * va_slices * 256u;
                u32 sc_off = p_off + sc_rel + t_idx * sc_stride;
                i32 q8 = sign_extend_i8(funnel_u32_at_byte_clamped(src_u32, src_words, va_off + bo_iu8) & 0xFFu);
                if (q8 != 0) {
                    if (scale_fmt == LSI4_GPU_TILE_SCALE_EXP8_16) {
                        u32 e_top = funnel_u32_at_byte_clamped(src_u32, src_words, sc_off + r) & 0xFFu;
                        if (e_top != 0u) { t_sig = (i64)q8; t_exp = (i32)e_top - 141; }
                    } else {
                        t_sig = (i64)q8;
                        if (scale_fmt != LSI4_GPU_TILE_SCALE_NONE) {
                            u32 s_dt = (scale_fmt == 1u) ? LSI4_GPU_DTYPE_BF16 : LSI4_GPU_DTYPE_F32;
                            mul_dyadic_w_by_f32_bits_rdna4(t_sig, t_exp, load_funnel_f32_bits_rdna4<false>(ptr_add_g_u32_masked(src_u32, sc_off >> 2u), r, s_dt));
                        }
                    }
                }
            }

            if (t_sig != 0LL) {
                if (w_sig == 0LL) {
                    w_sig = t_sig; w_exp = t_exp;
                } else {
                    if (t_exp > w_exp) {
                        i64 ts = w_sig; i32 te = w_exp;
                        w_sig = t_sig; w_exp = t_exp;
                        t_sig = ts; t_exp = te;
                    }
                    u32 d = (u32)(w_exp - t_exp);
                    if (d <= 28u) {
                        w_sig = shl_i64_safe(w_sig, d) + t_sig;
                        w_exp = t_exp;
                    } else {
                        u32 shr = d - 28u;
                        u64 tm = u64_abs_i64(t_sig);
                        u64 tq = (shr >= 64u) ? 0ULL : (tm >> shr);
                        u64 tst = (ctz64_u64(tm) < shr) ? 1ULL : 0ULL;
                        w_sig = shl_i64_safe(w_sig, 28u) + ((t_sig < 0LL) ? -(i64)(tq | tst) : (i64)(tq | tst));
                        w_exp -= 28;
                    }
                }
            }
        }
    } else {
        (void)mc_plan_u32; (void)tile_dir_u32;
        u32 off_a = (blk_dir_a_u32 != nullptr) ? blk_dir_a_u32[blk64 * 2u] : (plan_desc_u32[LSI4_V3_DESC_UNI_A_OFF] + blk64 * plan_desc_u32[LSI4_V3_DESC_UNI_A_STRIDE]);
        u32 meta_a = (blk_dir_a_u32 != nullptr) ? blk_dir_a_u32[blk64 * 2u + 1u] : plan_desc_u32[LSI4_V3_DESC_UNI_A_META];
        is_h64_out = (meta_a >> 11u) & 1u;
        u32 off_b = 0u, meta_b = LSI4_GPU_ENC_ZERO_SENTINEL;
        if constexpr (INC_PLANE_B) {
            if (do_b) {
                off_b = (blk_dir_b_u32 != nullptr) ? blk_dir_b_u32[blk64 * 2u] : (plan_desc_u32[LSI4_V3_DESC_UNI_B_OFF] + blk64 * plan_desc_u32[LSI4_V3_DESC_UNI_B_STRIDE]);
                off_b = (off_b >= b_base) ? (off_b - b_base) : 0u;
                meta_b = (blk_dir_b_u32 != nullptr) ? blk_dir_b_u32[blk64 * 2u + 1u] : plan_desc_u32[LSI4_V3_DESC_UNI_B_META];
            }
        } else {
            (void)blk_dir_b_u32;
        }
        u32 fb = decode_funnel_block64_or_raw_f32_bits_rdna4<true, INC_PLANE_B>(
            planes_u32, max_words, planes_len, b_u32, b_max_words, b_len,
            off_a, meta_a, off_b, meta_b,
            native_dtype, E_bits, P_bits, lane64, do_b);
        StickyAccI64 t = unpack_ieee_f32_bits_to_sticky_i64(fb);
        w_sig = t.acc;
        w_exp = t.exp2;
    }

    if (w_sig == 0LL) {
        return;
    }
    sign_out = (w_sig < 0LL) ? 1u : 0u;
    u64 mag = u64_abs_i64(w_sig);
    i32 le = w_exp;
    if (mag > 0xFFFFFFFFULL) {
        u32 shr = (63u - clz64_u64(mag)) - 31u;
        mag = (mag >> shr) | ((ctz64_u64(mag) < shr) ? 1ULL : 0ULL);
        le += (i32)shr;
    }
    sig32_out = (u32)mag;
    lsb_exp_out = le;
}

template <bool R_SINGLE, typename MergeFn>
static __attribute__((always_inline)) void peel_wmma_iu8_subblock_rdna4(
    __attribute__((address_space(3))) Rdna4FunnelMcLds<R_SINGLE>& lds,
    u64 lp_lo64,
    u64 lp_hi64,
    u32 sgn_mask8,
    u32 row_is_h64,
    CGPtr<u32> act_nat_tiles_u32,
    CGPtr<u32> act_h64_tiles_u32,
    u32 lane,
    u32 id16,
    u32 half,
    u32 tok_n,
    bool tok_valid,
    u32 num_b64,
    u32 blk64,
    u32 g,
    u32 r_beg,
    MergeFn&& merge_fn
) {
    constexpr u32 R_CNT = R_SINGLE ? 1u : 2u;
    i32x8 zero_c = {0, 0, 0, 0, 0, 0, 0, 0};

    #pragma clang loop unroll(disable)
    for (u32 dom = 0u; dom < 2u; ++dom) {
        CGPtr<u32> act_src = (dom == 0u) ? act_nat_tiles_u32 : act_h64_tiles_u32;
        if (act_src == nullptr) continue;
        bool dom_match = (dom == 0u) ? (row_is_h64 == 0u) : (row_is_h64 != 0u);
        u32 init_nz = 0u;
        if (dom_match) {
            #pragma unroll
            for (u32 j = 0u; j < 8u; ++j) init_nz |= lds.rem_sig[j][lane];
        }
        if (__builtin_amdgcn_ballot_w32(init_nz != 0u) == 0u) continue;

        CGPtr<u32> act_gmem = ptr_add_g_u32_masked(
            act_src, ((tok_valid ? tok_n : 0u) * num_b64 + blk64) * ACT_TILE_U32_STRIDE);
        if (__builtin_amdgcn_ballot_w32((tok_valid ? act_gmem[LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD] : 0u) != 0u) == 0u) {
            continue;
        }
        u32 act_flags = tok_valid ? act_gmem[LSI4_RDNA4_ACT_FLAGS_WORD] : 0u;
        bool skip_b1 = (__builtin_amdgcn_ballot_w32(tok_valid && ((act_flags & 8u) == 0u)) == 0u);
        bool b0_any = (__builtin_amdgcn_ballot_w32(tok_valid && ((act_flags & (1u << (8u + g))) != 0u)) != 0u);
        bool sx_zero = false;
        i32 sx16_exp = ieee_pow2_bits_to_exp2_int(tok_valid ? act_gmem[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + g] : 0u, sx_zero);
        u32 n_bl = b0_any ? 3u : (skip_b1 ? 1u : 2u);

        #pragma clang loop unroll(disable)
        for (u32 win = 0u; win < 64u; ++win) {
            i32 e_max_8 = -32768, e_win = -32768, q_exp = 0;
            u32 lane_nz = 0u, w0 = 0u, w1 = 0u;
            bool aborted = false;

            #pragma unroll
            for (u32 sub_p = 0u; sub_p < 2u; ++sub_p) {
                if (dom_match && (sub_p == 0u || e_win > -32000)) {
                    #pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) {
                        u32 rs = lds.rem_sig[j][lane];
                        if (rs != 0u) {
                            u32 raw16 = (u32)(((j < 4u) ? lp_lo64 : lp_hi64) >> ((j & 3u) * 16u)) & 0xFFFFu;
                            i32 le = unpack_i16_from_lo16(raw16);
                            i32 te = le + 31 - (i32)__builtin_clz(rs);
                            if (sub_p == 0u) {
                                lane_nz = 1u;
                                if (te > e_max_8) e_max_8 = te;
                            } else if (te >= q_exp) {
                                u32 shr = (u32)((q_exp > le) ? (q_exp - le) : 0);
                                u32 mag7 = (le >= q_exp) ? (rs << (u32)(le - q_exp)) : ((shr < 32u) ? (rs >> shr) : 0u);
                                lds.rem_sig[j][lane] = (le >= q_exp) ? 0u : ((shr < 32u) ? (rs & ((1u << shr) - 1u)) : rs);
                                i32 q8 = (((sgn_mask8 >> j) & 1u) != 0u) ? -(i32)mag7 : (i32)mag7;
                                u32 qb = ((u32)q8 & 0xFFu) << ((j & 3u) * 8u);
                                if (j < 4u) w0 |= qb;
                                else w1 |= qb;
                            }
                        }
                    }
                }
                if (sub_p == 0u) {
                    if (__builtin_amdgcn_ballot_w32(lane_nz != 0u) == 0u) {
                        aborted = true;
                        break;
                    }
                    i32 peer_emax = __builtin_amdgcn_ds_bpermute((i32)((lane ^ 16u) << 2u), e_max_8);
                    e_win = (peer_emax > e_max_8) ? peer_emax : e_max_8;
                    q_exp = (e_win > -32000) ? (e_win - 6) : 0;
                    if (half == 0u) lds.q_exp_s[id16] = q_exp;
                    _wave32_lds_fence();
                }
            }
            if (aborted) break;
            i32x2 va = {(i32)w0, (i32)w1};
            i64 d64_r0 = 0LL, d64_r1 = 0LL;
            #pragma clang loop unroll(disable)
            for (u32 bl = 0u; bl < n_bl; ++bl) {
                if (bl == 1u && skip_b1) continue;
                u32 boff = (bl == 0u) ? LSI4_RDNA4_ACT_IU8_B2_OFF : ((bl == 1u) ? LSI4_RDNA4_ACT_IU8_B1_OFF : LSI4_RDNA4_ACT_IU8_B0_OFF);
                i32x2 vb = (tok_valid && !sx_zero) ? ((CGPtr<i32x2>)ptr_add_g_u32_masked(act_gmem, boff))[g * 2u + half] : (i32x2){0, 0};
                i32x8 cb = (bl == 0u)
                    ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, va, 1, vb, zero_c, 0)
                    : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, va, 0, vb, zero_c, 0);
                u32 sh = (b0_any ? (16u - bl * 8u) : (8u - bl * 8u));
                u32 s_rb = __builtin_amdgcn_readfirstlane(r_beg);
                if constexpr (R_SINGLE) {
                    i32 c0 = (i32)opaque_u32_v((u32)cb[0]), c1 = (i32)opaque_u32_v((u32)cb[1]);
                    i32 c2 = (i32)opaque_u32_v((u32)cb[2]), c3 = (i32)opaque_u32_v((u32)cb[3]);
                    i32 c4 = (i32)opaque_u32_v((u32)cb[4]), c5 = (i32)opaque_u32_v((u32)cb[5]);
                    i32 c6 = (i32)opaque_u32_v((u32)cb[6]), c7 = (i32)opaque_u32_v((u32)cb[7]);
                    i32 v_r0 = (s_rb < 4u)
                        ? ((s_rb < 2u) ? ((s_rb == 0u) ? c0 : c1) : ((s_rb == 2u) ? c2 : c3))
                        : ((s_rb < 6u) ? ((s_rb == 4u) ? c4 : c5) : ((s_rb == 6u) ? c6 : c7));
                    d64_r0 += shl_i64_safe((i64)v_r0, sh);
                } else {
                    i32 c0 = (i32)opaque_u32_v((u32)cb[0]), c1 = (i32)opaque_u32_v((u32)cb[1]);
                    i32 c2 = (i32)opaque_u32_v((u32)cb[2]), c3 = (i32)opaque_u32_v((u32)cb[3]);
                    i32 c4 = (i32)opaque_u32_v((u32)cb[4]), c5 = (i32)opaque_u32_v((u32)cb[5]);
                    i32 c6 = (i32)opaque_u32_v((u32)cb[6]), c7 = (i32)opaque_u32_v((u32)cb[7]);
                    i32 v_r0 = (s_rb == 0u) ? c0 : ((s_rb == 2u) ? c2 : ((s_rb == 4u) ? c4 : c6));
                    i32 v_r1 = (s_rb == 0u) ? c1 : ((s_rb == 2u) ? c3 : ((s_rb == 4u) ? c5 : c7));
                    d64_r0 += shl_i64_safe((i64)v_r0, sh);
                    d64_r1 += shl_i64_safe((i64)v_r1, sh);
                }
            }

            #pragma unroll
            for (u32 r_loc = 0u; r_loc < R_CNT; ++r_loc) {
                i64 d64 = (r_loc == 0u) ? d64_r0 : d64_r1;
                if (tok_valid && !sx_zero && d64 != 0LL) {
                    u32 r16 = half * 8u + r_beg + r_loc;
                    i32 tot_e = lds.q_exp_s[r16] + sx16_exp - (b0_any ? 8 : 0);
                    merge_fn(r_loc, d64, tot_e);
                }
            }
            _wave32_lds_fence();
        }
    }
}

template <bool ROW_ACROSS_LANES = false>
static __attribute__((always_inline)) void finish_funnel_plane_a_epilogue_rdna4(
    StickyAccI64 v,
    u32 r,
    u32 rm,
    u32 M,
    CGPtr<u32> row_sc_u32,
    u32 row_sc_dt,
    CGPtr<u32> bias_u32,
    u32 bias_dtype,
    u32 s2_sig32,
    u32 s2_exp_flags,
    u32 tot_sig32,
    u32 tot_exp_flags,
    u32 bias_inv_ps_bits,
    u32 out_dtype,
    GPtr<u32> scores_u32,
    u32 score_row_base,
    GPtr<u32> y_out_u32,
    u32 out_row_base,
    u32& prev_lo16,
    u32 lane = 0u,
    bool lane_valid = true
) {
    u32 rsc_bits = 0x3F800000u;
    u32 bb_bits = 0u;
    if (!ROW_ACROSS_LANES || lane_valid) {
        #pragma unroll
        for (u32 ld_pass = 0u; ld_pass < 2u; ++ld_pass) {
            CGPtr<u32> lptr = (ld_pass == 0u) ? row_sc_u32 : bias_u32;
            u32 ldt = (ld_pass == 0u) ? row_sc_dt : bias_dtype;
            if (lptr == nullptr || (ld_pass == 1u && ldt == 0u)) continue;
            u32 fb = load_funnel_f32_bits_rdna4(lptr, rm, ldt);
            if (ld_pass == 0u) rsc_bits = fb;
            else bb_bits = fb;
        }
    }

    #pragma unroll
    for (u32 ep_pass = 0u; ep_pass < 2u; ++ep_pass) {
        if ((ep_pass == 0u && scores_u32 == nullptr) || (ep_pass == 1u && y_out_u32 == nullptr)) {
            continue;
        }
        u32 p_sig = (ep_pass == 0u) ? s2_sig32 : tot_sig32;
        u32 p_ef  = (ep_pass == 0u) ? s2_exp_flags : tot_exp_flags;
        u32 p_dt  = (ep_pass == 0u) ? LSI4_GPU_DTYPE_F32 : out_dtype;
        u64 comb_sig56 = 0ULL; i32 comb_exp = 0;
        u32 neg_sc = 0u, zero_sc = 0u, nf_sc = 0u;
        combine_post_sig32_and_row_sc_int(
            p_sig, p_ef, row_sc_u32 != nullptr, rsc_bits,
            comb_sig56, comb_exp, neg_sc, zero_sc, nf_sc);
        u32 sum_zero = (v.acc == 0LL) ? 1u : 0u;
        u32 sum_neg  = (v.acc < 0LL) ? 1u : 0u;
        StickyAccI64 scaled = (sum_zero == 0u && nf_sc == 0u && zero_sc == 0u)
            ? apply_int_post_scale_sig56_sticky_i64(v, comb_sig56, comb_exp, neg_sc)
            : sticky_acc_i64_zero();
        u32 zero_neg = (sum_zero != 0u || zero_sc != 0u) ? ((sum_neg ^ neg_sc) & 1u) : 0u;
        u32 nonfin_bits = 0u;
        if (nf_sc != 0u) {
            u32 lhs = (sum_zero != 0u) ? (sum_neg << 31u) : ((sum_neg << 31u) | 0x3F800000u);
            nonfin_bits = ieee_nonfin_mul_bits_int(lhs, nf_sc);
        }
        bool add_b = (bias_u32 != nullptr && bias_dtype != 0u) && (ep_pass == 1u || bias_inv_ps_bits != 0u);
        if (add_b) {
            u32 b_mag = bb_bits & 0x7FFFFFFFu;
            if (nonfin_bits != 0u || b_mag >= 0x7F800000u) {
                u32 lhs = (nonfin_bits != 0u)
                    ? nonfin_bits
                    : ((scaled.acc == 0LL) ? (zero_neg << 31u) : ((scaled.acc < 0LL) ? 0xBF800000u : 0x3F800000u));
                nonfin_bits = ieee_nonfin_add_bits_int(lhs, bb_bits);
            } else if (b_mag == 0u) {
                if (scaled.acc == 0LL) zero_neg &= (bb_bits >> 31u);
            } else {
                StickyAccI64 bu = unpack_ieee_f32_bits_to_sticky_i64(bb_bits);
                i64 bs = bu.acc; i32 be = bu.exp2;
                if (ep_pass == 0u && bias_inv_ps_bits != 0x3F800000u) {
                    mul_dyadic_w_by_f32_bits_rdna4(bs, be, bias_inv_ps_bits);
                }
                scaled = sticky_acc_i64_merge(scaled, sticky_acc_i64_from_i64(bs, be));
                if (scaled.acc == 0LL) zero_neg = 0u;
            }
        }
        u32 enc = (nonfin_bits == 0u && scaled.acc == 0LL)
            ? ((zero_neg != 0u) ? ((p_dt == LSI4_GPU_DTYPE_F32) ? 0x80000000u : 0x8000u) : 0u)
            : encode_sticky_or_nonfin_to_dtype_int(scaled, nonfin_bits, p_dt);
        if (ep_pass == 0u) {
            if (!ROW_ACROSS_LANES || lane_valid) {
                scores_u32[score_row_base + r] = enc;
            }
        } else if constexpr (ROW_ACROSS_LANES) {
            (void)prev_lo16;
            u32 dst_idx = out_row_base + r;
            if (out_dtype == LSI4_GPU_DTYPE_F32) {
                if (lane_valid) y_out_u32[dst_idx] = enc;
            } else {
                u32 peer_enc = (u32)__builtin_amdgcn_update_dpp(0, (i32)enc, 0xB1, 0xF, 0xF, true);
                if (lane_valid) {
                    if (((out_row_base & 1u) == 0u) && ((r & 1u) == 0u) && (rm + 1u < M)) {
                        y_out_u32[dst_idx >> 1u] = pack_u16_pair_perm_07060302(enc, peer_enc);
                    } else if (((out_row_base & 1u) != 0u) || ((rm & 1u) == 0u && rm + 1u == M)) {
                        atomic_write_g_u16_slot_v3(y_out_u32, dst_idx, enc);
                    }
                }
            }
        } else {
            (void)lane; (void)lane_valid;
            u32 dst_idx = out_row_base + r;
            if (out_dtype == LSI4_GPU_DTYPE_F32) {
                y_out_u32[dst_idx] = enc;
            } else if (((out_row_base & 1u) == 0u) && ((rm | 1u) < M)) {
                if ((r & 1u) == 0u) prev_lo16 = enc;
                else y_out_u32[(dst_idx - 1u) >> 1u] = pack_u16_pair_perm_07060302(prev_lo16, enc);
            } else {
                atomic_write_g_u16_slot_v3(y_out_u32, dst_idx, enc);
            }
        }
    }
}

// ExactFunnel Pass-1 RDNA 4 Wave32 Matrix-Core Plane-A evaluator for block-64 two-plane / raw weights.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_rdna4_funnel_plane_a_mc.
// Calls: decode_funnel_elem_sig32_rdna4<false, false>, peel_wmma_iu8_subblock_rdna4<false>, finish_funnel_plane_a_epilogue_rdna4.
extern "C" LSI4_RDNA4_REQD_WG32 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32)))
void lsi4_rdna4_funnel_plane_a_mc_f32(
    CGPtr<u32> __restrict__ planes_u32,
    CGPtr<u32> __restrict__ plan_desc_u32,
    CGPtr<u32> __restrict__ act_nat_tiles_u32,
    CGPtr<u32> __restrict__ act_h64_tiles_u32,
    CGPtr<u32> __restrict__ bias_u32,
    GPtr<f32> __restrict__ scores_colmajor,
    GPtr<u32> __restrict__ y_out_u32,
    u32 s2_sig32,
    u32 s2_exp_flags,
    u32 tot_sig32,
    u32 tot_exp_flags,
    u32 bias_inv_ps_bits,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 row_offset,
    u32 out_row_stride
) {
    __lds Rdna4FunnelMcLds<false> lds;
    u32 lane = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 tile_n = __builtin_amdgcn_workgroup_id_x();
    u32 tile_m = __builtin_amdgcn_workgroup_id_y();
    if (tile_m * 16u >= M) return;
    u32 planes_len = __builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_PLANES_BYTE_LEN]);
    if (planes_len == 0u) return;
    u32 max_words = (planes_len + 3u) >> 2u;
    u32 static_flags = __builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_STATIC_FLAGS]);
    bool has_companion = (static_flags & 2u) != 0u;
    u32 comp_cfg0 = __builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_COMPANION_DTYPE_CFG]);
    bool per_row_comp_only = has_companion
        && (((comp_cfg0 >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW)
        && (((comp_cfg0 >> 8u) & 0xFFu) == 0u);
    CGPtr<u32> blk_dir_a_u32 = load_desc_ptr_g_u32_v3(plan_desc_u32, LSI4_V3_DESC_BLK_DIR_A_PTR_LO);
    CGPtr<u32> row_sc_u32 = per_row_comp_only ? load_desc_ptr_g_u32_v3(plan_desc_u32, LSI4_V3_DESC_SCALE_PTR_LO) : nullptr;
    u32 row_sc_dt = per_row_comp_only ? (comp_cfg0 & 0xFFu) : 0u;

    u32 dt_pk = __builtin_amdgcn_readfirstlane(dtypes_packed);
    u32 native_dtype = dt_pk & 0xFFu;
    u32 out_dtype = (dt_pk >> 16u) & 0xFFu;
    u32 bias_dtype = (dt_pk >> 24u) & 0xFFu;
    u32 E_bits = 8u, P_bits = 7u;
    float_dtype_exp_mant_bits(native_dtype, E_bits, P_bits);

    u32 id16 = lane & 15u;
    u32 half = lane >> 4u;
    u32 row_ld = tile_m * 16u + id16;
    u32 tok_n = tile_n * 16u + id16;
    bool tok_valid = (tok_n < N);
    u32 num_b64 = (K + 63u) >> 6u;
    u32 eff_stride = (out_row_stride >= row_offset + M) ? out_row_stride : (row_offset + M);

    #pragma clang loop unroll(disable)
    for (u32 r_grp = 0u; r_grp < 4u; ++r_grp) {
        u32 r_beg = r_grp * 2u;
        StickyAccI64 acc0 = sticky_acc_i64_zero();
        StickyAccI64 acc1 = sticky_acc_i64_zero();
        _wave32_lds_fence();

        #pragma clang loop unroll(disable)
        for (u32 blk64 = 0u; blk64 < num_b64; ++blk64) {
            #pragma clang loop unroll(disable)
            for (u32 g = 0u; g < 4u; ++g) {
                u64 lp_lo64 = 0ULL, lp_hi64 = 0ULL;
                u32 sgn_mask8 = 0u, row_is_h64 = 0u;
                u32 kg_base = blk64 * 64u + g * 16u + half * 8u;
                #pragma clang loop unroll(disable)
                for (u32 j = 0u; j < 8u; ++j) {
                    u32 s32 = 0u, sgn = 0u, h64 = 0u; i32 le = -32768;
                    decode_funnel_elem_sig32_rdna4<false, false>(
                        planes_u32, max_words, planes_len, plan_desc_u32, nullptr,
                        nullptr, blk_dir_a_u32, nullptr,
                        row_ld, kg_base + j, M, K, native_dtype, E_bits, P_bits,
                        false, false, s32, le, sgn, h64);
                    lds.rem_sig[j][lane] = s32;
                    u64 le16 = (u64)((u32)le & 0xFFFFu) << ((j & 3u) * 16u);
                    if (j < 4u) lp_lo64 |= le16; else lp_hi64 |= le16;
                    sgn_mask8 |= (sgn << j); row_is_h64 |= h64;
                }
                row_is_h64 |= (u32)__builtin_amdgcn_ds_bpermute((i32)((lane ^ 16u) << 2u), (i32)row_is_h64);
                peel_wmma_iu8_subblock_rdna4<false>(
                    lds, lp_lo64, lp_hi64, sgn_mask8, row_is_h64,
                    act_nat_tiles_u32, act_h64_tiles_u32, lane, id16, half, tok_n, tok_valid, num_b64, blk64, g, r_beg,
                    [&](u32 r_loc, i64 d64, i32 tot_e) __attribute__((always_inline)) {
                        StickyAccI64 cur = (r_loc == 0u) ? acc0 : acc1;
                        StickyAccI64 m = sticky_acc_i64_merge(cur, sticky_acc_i64_from_i64(d64, tot_e));
                        if (r_loc == 0u) acc0 = m; else acc1 = m;
                    });
            }
        }
        if (!tok_valid) continue;
        u32 row_base = tile_m * 16u + half * 8u;
        u32 score_row_base = tok_n * ((scores_colmajor != nullptr && out_row_stride == 0u) ? M : eff_stride) + row_offset + row_base;
        u32 out_row_base = tok_n * eff_stride + row_offset + row_base;
        u32 prev_lo16 = 0u;
        #pragma unroll
        for (u32 r_loc = 0u; r_loc < 2u; ++r_loc) {
            u32 r = r_beg + r_loc, rm = row_base + r;
            if (rm >= M) continue;
            StickyAccI64 v = (r_loc == 0u) ? acc0 : acc1;
            finish_funnel_plane_a_epilogue_rdna4(
                v, r, rm, M, row_sc_u32, row_sc_dt, bias_u32, bias_dtype,
                s2_sig32, s2_exp_flags, tot_sig32, tot_exp_flags, bias_inv_ps_bits,
                out_dtype, (GPtr<u32>)scores_colmajor, score_row_base, y_out_u32, out_row_base, prev_lo16);
        }
        _wave32_lds_fence();
    }
}

struct __attribute__((aligned(16))) Rdna4Funnel8WaveRedLds {
    i64 acc_sig[8][32];
    i32 acc_exp[8][32];
};

// ExactFunnel Pass-1 RDNA 4 8-Wave (256-thread) direct swizzled INT8 (subfmt 7 + T0_ZERO) Matrix-Core kernel.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_rdna4_funnel_subfmt7_pa_mc.
// Calls: __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12, finish_funnel_plane_a_epilogue_rdna4<true>.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
extern "C" LSI4_RDNA4_REQD_WG256 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_funnel_int8_plane_a_mc_f32(
    CGPtr<u32> __restrict__ planes_u32,
    CGPtr<u32> __restrict__ plan_desc_u32,
    CGPtr<u32> __restrict__ act_nat_tiles_u32,
    CGPtr<u32> __restrict__ act_h64_tiles_u32,
    CGPtr<u32> __restrict__ bias_u32,
    GPtr<f32> __restrict__ scores_colmajor,
    GPtr<u32> __restrict__ y_out_u32,
    u32 s2_sig32,
    u32 s2_exp_flags,
    u32 tot_sig32,
    u32 tot_exp_flags,
    u32 bias_inv_ps_bits,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 row_offset,
    u32 out_row_stride
) {
    __lds Rdna4Funnel8WaveRedLds lds;
    u32 wave_id = __builtin_amdgcn_readfirstlane(opaque_u32_v(__builtin_amdgcn_workitem_id_x()) >> 5u);
    u32 tile_n = __builtin_amdgcn_workgroup_id_x();
    u32 tile_m = __builtin_amdgcn_workgroup_id_y();
    u32 base_tok = tile_n * 16u;
    if (base_tok >= N || tile_m * 16u >= M) return;
    CGPtr<u32> mc_plan_u32 = load_desc_ptr_g_u32_v3(plan_desc_u32, LSI4_V3_DESC_MC_PLAN_PTR_LO);
    if (mc_plan_u32 == nullptr) return;
    CGPtr<u32> tile_dir_u32 = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO);
    u32 bkt_cnt = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]);
    if (bkt_cnt == 0u) return;

    u32 rem_n = __builtin_amdgcn_readfirstlane(((N - base_tok) < 16u) ? (N - base_tok) : 16u);
    u32 r_pairs = __builtin_amdgcn_readfirstlane((rem_n + 1u) >> 1u);
    u32 num_b64 = (K + 63u) >> 6u;
    i32x8 zero_c = {0, 0, 0, 0, 0, 0, 0, 0};

    i64 a_sig0 = 0LL, a_sig1 = 0LL, a_sig2 = 0LL, a_sig3 = 0LL;
    i64 a_sig4 = 0LL, a_sig5 = 0LL, a_sig6 = 0LL, a_sig7 = 0LL;
    i32 a_exp0 = 0, a_exp1 = 0, a_exp2 = 0, a_exp3 = 0;
    i32 a_exp4 = 0, a_exp5 = 0, a_exp6 = 0, a_exp7 = 0;

    #pragma clang loop unroll(disable)
    for (u32 blk64 = wave_id; blk64 < num_b64; blk64 += 8u) {
        u32 tile_id = tile_m * num_b64 + blk64;
        u32 t_idx = tile_id, b_idx = 0u, dir_sub = 0xFFu;
        if (tile_dir_u32 != nullptr) {
            t_idx = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 0u]);
            u32 bmeta = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 1u]);
            dir_sub = (bmeta >> 8u) & 0xFFu; b_idx = bmeta & 0xFFu;
        }
        if (dir_sub == LSI4_GPU_TILE_SUBFMT_ZERO || b_idx >= bkt_cnt) continue;
        u32 bbase = __builtin_amdgcn_readfirstlane(LSI4_MC_HEADER_WORDS + b_idx * LSI4_MC_BUCKET_WORDS);
        u32 cfg4   = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
        u32 is_h64 = (__builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG]) >> 8u) & 1u;
        u32 p_off  = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_PLANE_OFF]);
        u32 va_rel = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF]);
        u32 sc_rel = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF]);
        if ((cfg4 & 0xFFu) != LSI4_GPU_TILE_SUBFMT_DENSE_INT8) continue;
        u32 scale_fmt = (cfg4 >> 8u) & 0xFFu;
        u32 va_slices = (cfg4 >> 16u) & 0xFFu;
        u32 sc_stride = tile_scale_byte_stride(scale_fmt);
        CGPtr<u32> sc_ptr = ptr_add_g_u32_masked(planes_u32, (p_off + sc_rel + t_idx * sc_stride) >> 2u);
        CGPtr<i32x2> va_tile_base = (CGPtr<i32x2>)ptr_add_g_u32_masked(planes_u32, (p_off + va_rel + t_idx * va_slices * 256u) >> 2u);
        CGPtr<u32> act_src = (is_h64 != 0u) ? act_h64_tiles_u32 : act_nat_tiles_u32;
        if (act_src == nullptr) continue;

        u32 lane_t = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
        u32 id16_t = lane_t & 15u;
        u32 tok_a_loc = ((id16_t & 7u) << 1u) | (id16_t >> 3u);
        bool valid_a_t = (tok_a_loc < rem_n);
        CGPtr<u32> act_a_gmem = ptr_add_g_u32_masked(act_src, ((valid_a_t ? (base_tok + tok_a_loc) : base_tok) * num_b64 + blk64) * ACT_TILE_U32_STRIDE);
        if (__builtin_amdgcn_ballot_w32((valid_a_t ? act_a_gmem[LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD] : 0u) != 0u) == 0u) continue;

        if (scale_fmt == LSI4_GPU_TILE_SCALE_EXP8_16) {
            u32 et_chk = (sc_ptr[id16_t >> 2u] >> ((id16_t & 3u) << 3u)) & 0xFFu;
            if (__builtin_amdgcn_ballot_w32((tile_m * 16u + id16_t) < M && et_chk != 0u) == 0u) continue;
        }

        u32 act_flags = valid_a_t ? act_a_gmem[LSI4_RDNA4_ACT_FLAGS_WORD] : 0u;
        bool skip_b1 = (__builtin_amdgcn_ballot_w32(valid_a_t && ((act_flags & 8u) == 0u)) == 0u);

        bool fast_n1 = false;
        u32 s_fl = 0u, z_mask4 = 0u;
        i32 s_emin = 0, e0 = 0, e1 = 0, e2 = 0, e3 = 0;
        if (rem_n == 1u) {
            s_fl = __builtin_amdgcn_readfirstlane(act_flags);
            bool z0 = false, z1 = false, z2 = false, z3 = false;
            e0 = ieee_pow2_bits_to_exp2_int(__builtin_amdgcn_readfirstlane(act_a_gmem[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + 0u]), z0) - (((s_fl & (1u << 8u)) != 0u) ? 8 : 0);
            e1 = ieee_pow2_bits_to_exp2_int(__builtin_amdgcn_readfirstlane(act_a_gmem[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + 1u]), z1) - (((s_fl & (1u << 9u)) != 0u) ? 8 : 0);
            e2 = ieee_pow2_bits_to_exp2_int(__builtin_amdgcn_readfirstlane(act_a_gmem[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + 2u]), z2) - (((s_fl & (1u << 10u)) != 0u) ? 8 : 0);
            e3 = ieee_pow2_bits_to_exp2_int(__builtin_amdgcn_readfirstlane(act_a_gmem[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + 3u]), z3) - (((s_fl & (1u << 11u)) != 0u) ? 8 : 0);
            z_mask4 = __builtin_amdgcn_readfirstlane((z0 ? 1u : 0u) | (z1 ? 2u : 0u) | (z2 ? 4u : 0u) | (z3 ? 8u : 0u));
            if (z_mask4 == 0xFu) continue;
            i32 mn = 0x3FFFFFFF, mx = -0x3FFFFFFF;
            if (!z0) { mn = e0; mx = e0; }
            if (!z1) { if (e1 < mn) mn = e1; if (e1 > mx) mx = e1; }
            if (!z2) { if (e2 < mn) mn = e2; if (e2 > mx) mx = e2; }
            if (!z3) { if (e3 < mn) mn = e3; if (e3 > mx) mx = e3; }
            s_emin = __builtin_amdgcn_readfirstlane(mn);
            i32 s_emax = __builtin_amdgcn_readfirstlane(mx);
            fast_n1 = ((s_emax - s_emin) <= 26);
        }

        i64 tile_d64 = 0LL;
        u32 n_sg = fast_n1 ? 1u : 4u;
        #pragma clang loop unroll(disable)
        for (u32 s_g = 0u; s_g < n_sg; ++s_g) {
            u32 g = __builtin_amdgcn_readfirstlane(s_g);
            u32 lane_g = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
            u32 half_g = lane_g >> 4u;
            CGPtr<i32x2> va_lane_base = va_tile_base + lane_g;
            i32 ch0 = 0, ch1 = 0, ch2 = 0, ch3 = 0, ch4 = 0, ch5 = 0, ch6 = 0, ch7 = 0;
            i32 c0_0 = 0, c0_1 = 0, c0_2 = 0, c0_3 = 0, c0_4 = 0, c0_5 = 0, c0_6 = 0, c0_7 = 0;
            u32 sx_a_bits = 0u;
            bool nz_g = true, b0_any = false;
            if (fast_n1) {
                CGPtr<u32> act_n1_gmem = ptr_add_g_u32_masked(act_src, (base_tok * num_b64 + blk64) * ACT_TILE_U32_STRIDE);
                i32x2 vb0 = va_lane_base[0u];
                i32x2 vb1 = va_lane_base[32u];
                i32x2 vb2 = va_lane_base[64u];
                i32x2 vb3 = va_lane_base[96u];
                CGPtr<i32x2> act_b2_p = (CGPtr<i32x2>)ptr_add_g_u32_masked(act_n1_gmem, LSI4_RDNA4_ACT_IU8_B2_OFF);
                CGPtr<i32x2> act_b1_p = (CGPtr<i32x2>)ptr_add_g_u32_masked(act_n1_gmem, LSI4_RDNA4_ACT_IU8_B1_OFF);
                CGPtr<i32x2> act_b0_p = (CGPtr<i32x2>)ptr_add_g_u32_masked(act_n1_gmem, LSI4_RDNA4_ACT_IU8_B0_OFF);
                #pragma unroll
                for (u32 fg = 0u; fg < 4u; ++fg) {
                    if (((z_mask4 >> fg) & 1u) == 0u) {
                        i32x2 vb_fg = (fg == 0u) ? vb0 : ((fg == 1u) ? vb1 : ((fg == 2u) ? vb2 : vb3));
                        bool b0_fg = (((s_fl >> (8u + fg)) & 1u) != 0u);
                        i32 eg = (fg == 0u) ? e0 : ((fg == 1u) ? e1 : ((fg == 2u) ? e2 : e3));
                        i32x2 va2 = act_b2_p[fg * 2u + half_g];
                        i32x8 cb2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, va2, 1, vb_fg, zero_c, 0);
                        i32 ch_fg = shl_i32_safe(cb2[0], 8u);
                        if (!skip_b1) {
                            i32x2 va1 = act_b1_p[fg * 2u + half_g];
                            i32x8 cb1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va1, 1, vb_fg, zero_c, 0);
                            ch_fg += cb1[0];
                        }
                        i64 dg = b0_fg ? shl_i64_safe((i64)ch_fg, 8u) : (i64)ch_fg;
                        if (b0_fg) {
                            i32x2 va0 = act_b0_p[fg * 2u + half_g];
                            i32x8 cb0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va0, 1, vb_fg, zero_c, 0);
                            dg += (i64)cb0[0];
                        }
                        tile_d64 += shl_i64_safe(dg, (u32)(eg - s_emin));
                    }
                }
            } else {
                u32 id16_g = lane_g & 15u;
                u32 tok_loc_g = ((id16_g & 7u) << 1u) | (id16_g >> 3u);
                bool valid_a_g = (tok_loc_g < rem_n);
                CGPtr<u32> act_g_gmem = ptr_add_g_u32_masked(act_src, ((valid_a_g ? (base_tok + tok_loc_g) : base_tok) * num_b64 + blk64) * ACT_TILE_U32_STRIDE);
                sx_a_bits = valid_a_g ? act_g_gmem[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + g] : 0u;
                nz_g = (__builtin_amdgcn_ballot_w32(valid_a_g && ((sx_a_bits & 0x7FFFFFFFu) != 0u)) != 0u);
                if (nz_g) {
                    u32 fl_g = valid_a_g ? act_g_gmem[LSI4_RDNA4_ACT_FLAGS_WORD] : 0u;
                    b0_any = (__builtin_amdgcn_ballot_w32(valid_a_g && ((fl_g & (1u << (8u + g))) != 0u)) != 0u);
                    bool ld_a = valid_a_g && ((sx_a_bits & 0x7FFFFFFFu) != 0u);
                    i32x2 vb_wt = va_lane_base[g * 32u];
                    i32x2 va2 = ld_a ? ((CGPtr<i32x2>)ptr_add_g_u32_masked(act_g_gmem, LSI4_RDNA4_ACT_IU8_B2_OFF))[g * 2u + half_g] : (i32x2){0, 0};
                    i32x2 va1 = (ld_a && !skip_b1) ? ((CGPtr<i32x2>)ptr_add_g_u32_masked(act_g_gmem, LSI4_RDNA4_ACT_IU8_B1_OFF))[g * 2u + half_g] : (i32x2){0, 0};
                    i32x2 va0 = (ld_a && b0_any) ? ((CGPtr<i32x2>)ptr_add_g_u32_masked(act_g_gmem, LSI4_RDNA4_ACT_IU8_B0_OFF))[g * 2u + half_g] : (i32x2){0, 0};
                    i32x8 cb2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, va2, 1, vb_wt, zero_c, 0);
                    ch0 = shl_i32_safe(cb2[0], 8u); ch1 = shl_i32_safe(cb2[1], 8u);
                    ch2 = shl_i32_safe(cb2[2], 8u); ch3 = shl_i32_safe(cb2[3], 8u);
                    ch4 = shl_i32_safe(cb2[4], 8u); ch5 = shl_i32_safe(cb2[5], 8u);
                    ch6 = shl_i32_safe(cb2[6], 8u); ch7 = shl_i32_safe(cb2[7], 8u);
                    if (!skip_b1) {
                        i32x8 cb1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va1, 1, vb_wt, zero_c, 0);
                        ch0 += cb1[0]; ch1 += cb1[1]; ch2 += cb1[2]; ch3 += cb1[3];
                        ch4 += cb1[4]; ch5 += cb1[5]; ch6 += cb1[6]; ch7 += cb1[7];
                    }
                    if (b0_any) {
                        i32x8 cb0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va0, 1, vb_wt, zero_c, 0);
                        c0_0 = cb0[0]; c0_1 = cb0[1]; c0_2 = cb0[2]; c0_3 = cb0[3];
                        c0_4 = cb0[4]; c0_5 = cb0[5]; c0_6 = cb0[6]; c0_7 = cb0[7];
                    }
                }
            }
            if (nz_g) {
                u32 lane_r = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
                u32 id16_r = lane_r & 15u, half_r = lane_r >> 4u;
                u32 rm_r = tile_m * 16u + id16_r;
                u32 e_top_m = (scale_fmt == LSI4_GPU_TILE_SCALE_EXP8_16)
                    ? ((sc_ptr[id16_r >> 2u] >> ((id16_r & 3u) << 3u)) & 0xFFu)
                    : 141u;
                u32 r_loop = (r_pairs == 1u) ? 1u : 8u;
                #pragma clang loop unroll(disable)
                for (u32 r = 0u; r < r_loop; ++r) {
                    u32 tok_h = base_tok + r * 2u + half_r;
                    bool sx_zero = false;
                    i32 d_exp = s_emin;
                    if (!fast_n1) {
                        u32 sx_h_bits = (rem_n == 1u)
                            ? __builtin_amdgcn_readfirstlane(sx_a_bits)
                            : ((tok_h < N) ? act_src[(tok_h * num_b64 + blk64) * ACT_TILE_U32_STRIDE + LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + g] : 0u);
                        d_exp = ieee_pow2_bits_to_exp2_int(sx_h_bits, sx_zero) - (b0_any ? 8 : 0);
                    }
                    if (r < r_pairs && tok_h < N && rm_r < M && !sx_zero && e_top_m != 0u) {
                        i64 d64 = fast_n1 ? tile_d64 : (b0_any ? (shl_i64_safe((i64)ch0, 8u) + (i64)c0_0) : (i64)ch0);
                        if (d64 != 0LL) {
                            StickyAccI64 dg = sticky_acc_i64_from_i64(d64, d_exp);
                            if (scale_fmt == LSI4_GPU_TILE_SCALE_EXP8_16) {
                                dg.exp2 += (i32)e_top_m - 141;
                            } else if (scale_fmt != LSI4_GPU_TILE_SCALE_NONE) {
                                u32 ts_bits_m = load_funnel_f32_bits_rdna4(sc_ptr, id16_r, (scale_fmt == 1u) ? LSI4_GPU_DTYPE_BF16 : LSI4_GPU_DTYPE_F32);
                                dg = scale_sticky_f32_bits_compact(dg, ts_bits_m);
                            }
                            if (dg.acc != 0LL) {
                                StickyAccI64 m = sticky_acc_i64_merge(StickyAccI64{a_sig0, a_exp0}, dg);
                                a_sig0 = m.acc;
                                a_exp0 = m.exp2;
                            }
                        }
                    }
                    if (r_pairs > 1u) {
                        i64 ts = a_sig0; a_sig0 = a_sig1; a_sig1 = a_sig2; a_sig2 = a_sig3;
                        a_sig3 = a_sig4; a_sig4 = a_sig5; a_sig5 = a_sig6; a_sig6 = a_sig7; a_sig7 = ts;
                        i32 te = a_exp0; a_exp0 = a_exp1; a_exp1 = a_exp2; a_exp2 = a_exp3;
                        a_exp3 = a_exp4; a_exp4 = a_exp5; a_exp5 = a_exp6; a_exp6 = a_exp7; a_exp7 = te;
                        ch0 = ch1; ch1 = ch2; ch2 = ch3; ch3 = ch4; ch4 = ch5; ch5 = ch6; ch6 = ch7;
                        c0_0 = c0_1; c0_1 = c0_2; c0_2 = c0_3; c0_3 = c0_4; c0_4 = c0_5; c0_5 = c0_6; c0_6 = c0_7;
                    }
                }
            }
        }
    }

    u32 static_flags = __builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_STATIC_FLAGS]);
    u32 comp_cfg0 = __builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_COMPANION_DTYPE_CFG]);
    bool per_row_comp_only = ((static_flags & 2u) != 0u)
        && (((comp_cfg0 >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW)
        && (((comp_cfg0 >> 8u) & 0xFFu) == 0u);
    CGPtr<u32> row_sc_u32 = per_row_comp_only ? load_desc_ptr_g_u32_v3(plan_desc_u32, LSI4_V3_DESC_SCALE_PTR_LO) : nullptr;
    u32 row_sc_dt = per_row_comp_only ? (comp_cfg0 & 0xFFu) : 0u;
    u32 dt_pk = __builtin_amdgcn_readfirstlane(dtypes_packed);
    u32 out_dtype = (dt_pk >> 16u) & 0xFFu;
    u32 bias_dtype = (dt_pk >> 24u) & 0xFFu;
    u32 eff_stride = (out_row_stride >= row_offset + M) ? out_row_stride : (row_offset + M);
    u32 score_stride = (scores_colmajor != nullptr && out_row_stride == 0u) ? M : eff_stride;
    u32 dummy_prev = 0u;
    #pragma clang loop unroll(disable)
    for (u32 r = 0u; r < r_pairs; ++r) {
        u32 lane_ep = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
        u32 id16_ep = lane_ep & 15u, half_ep = lane_ep >> 4u;
        u32 rm_ep = tile_m * 16u + id16_ep;
        lds.acc_sig[wave_id][lane_ep] = a_sig0;
        lds.acc_exp[wave_id][lane_ep] = a_exp0;
        a_sig0 = a_sig1; a_sig1 = a_sig2; a_sig2 = a_sig3; a_sig3 = a_sig4;
        a_sig4 = a_sig5; a_sig5 = a_sig6; a_sig6 = a_sig7;
        a_exp0 = a_exp1; a_exp1 = a_exp2; a_exp2 = a_exp3; a_exp3 = a_exp4;
        a_exp4 = a_exp5; a_exp5 = a_exp6; a_exp6 = a_exp7;
        _strict_barrier();
        if (wave_id == 0u) {
            u32 tok_out = base_tok + r * 2u + half_ep;
            bool lane_valid = (tok_out < N) && (rm_ep < M);
            StickyAccI64 sum = sticky_acc_i64_zero();
            if (lane_valid) {
                #pragma unroll
                for (u32 w = 0u; w < 8u; ++w) {
                    StickyAccI64 wt{lds.acc_sig[w][lane_ep], lds.acc_exp[w][lane_ep]};
                    if (wt.acc != 0LL) sum = sticky_acc_i64_merge(sum, wt);
                }
            }
            u32 score_row_base = tok_out * score_stride + row_offset + tile_m * 16u;
            u32 out_row_base = tok_out * eff_stride + row_offset + tile_m * 16u;
            finish_funnel_plane_a_epilogue_rdna4<true>(
                sum, id16_ep, rm_ep, M, row_sc_u32, row_sc_dt, bias_u32, bias_dtype,
                s2_sig32, s2_exp_flags, tot_sig32, tot_exp_flags, bias_inv_ps_bits,
                out_dtype, (GPtr<u32>)scores_colmajor, score_row_base, y_out_u32, out_row_base,
                dummy_prev, lane_ep, lane_valid);
        }
        if (r + 1u < r_pairs) {
            _strict_barrier();
        }
    }
}

struct __attribute__((aligned(16))) Rdna4FunnelN1RedLds {
    i64 sig[8][16];
    i32 exp[8][16];
};

// Dedicated N == 1 inline-sliced ExactFunnel Pass-1 RDNA 4 8-Wave direct swizzled INT8 (subfmt 7)
// kernel using 1-cycle v_dot4_i32_iu8 + permlanex16 (0 ds_bpermute, <= 96 VGPRs, 0 spills).
// Used by: engine/src/backends/hip/kernel_launchers.rs and engine/src/runtime/funnel_executor.rs.
// Calls: slice_act_float_dyadic_n1_from_raw_rdna4, gather_act_va_k16_zero_ds_rdna4,
//   __builtin_amdgcn_sudot4, __builtin_amdgcn_permlanex16, finish_funnel_plane_a_epilogue_rdna4<true>.
extern "C" LSI4_RDNA4_REQD_WG256 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_funnel_int8_plane_a_n1_mc_f32(
    CGPtr<u32> __restrict__ planes_u32,
    CGPtr<u32> __restrict__ plan_desc_u32,
    CGPtr<u32> __restrict__ x_raw_u32,
    CGPtr<u32> __restrict__ bias_u32,
    GPtr<f32>  __restrict__ scores_out,
    GPtr<u32>  __restrict__ y_out_u32,
    u32 s2_sig32,
    u32 s2_exp_flags,
    u32 tot_sig32,
    u32 tot_exp_flags,
    u32 bias_inv_ps_bits,
    u32 M,
    u32 K,
    u32 dtypes_packed,
    u32 row_offset,
    u32 out_row_stride
) {
    __lds Rdna4FunnelN1RedLds lds;
    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wave_id = __builtin_amdgcn_readfirstlane(tid >> 5u);
    u32 tile_m = __builtin_amdgcn_workgroup_id_y();
    if (tile_m * 16u >= M || K == 0u || x_raw_u32 == nullptr) return;
    CGPtr<u32> mc_plan_u32 = load_desc_ptr_g_u32_v3(plan_desc_u32, LSI4_V3_DESC_MC_PLAN_PTR_LO);
    if (mc_plan_u32 == nullptr) return;
    CGPtr<u32> tile_dir_u32 = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO);
    u32 num_b64 = (K + 63u) >> 6u;
    u32 bkt_cnt = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]);
    if (bkt_cnt == 0u) return;

    u32 b0_cfg4 = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_HEADER_WORDS + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
    u32 b0_scf = (b0_cfg4 >> 8u) & 0xFFu;
    u32 b0_va_slices = (b0_cfg4 >> 16u) & 0xFFu;
    u32 b0_p_off = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_HEADER_WORDS + LSI4_MC_BUCKET_PLANE_OFF]);
    u32 b0_va_base = __builtin_amdgcn_readfirstlane(b0_p_off + mc_plan_u32[LSI4_MC_HEADER_WORDS + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF]);
    u32 b0_sc_base = __builtin_amdgcn_readfirstlane(b0_p_off + mc_plan_u32[LSI4_MC_HEADER_WORDS + LSI4_MC_BUCKET_SCALE_REL_OFF]);
    u32 b0_sc_stride = tile_scale_byte_stride(b0_scf);
    bool b0_is_sub7 = ((b0_cfg4 & 0xFFu) == LSI4_GPU_TILE_SUBFMT_DENSE_INT8);
    bool uniform_b0 = (tile_dir_u32 == nullptr) && b0_is_sub7;

    u32 s_dt_pk = __builtin_amdgcn_readfirstlane(dtypes_packed);
    u32 act_dt = (s_dt_pk >> 8u) & 0xFFu;
    bool is_f32_x = (act_dt == LSI4_GPU_DTYPE_F32);
    u32 s_K = __builtin_amdgcn_readfirstlane(K);
    bool aligned_k64 = ((s_K & 63u) == 0u);

    i64 a_sig = 0LL;
    i32 a_exp = 0;

    // Standalone 2-tile A/B ping-pong loop for uniform single-bucket swizzled INT8 (subformat 7) Plane-A
    // with even per-wave tile counts ((num_b64 & 15) == 0, covering K = 1024, 2048, 3072, 4096...).
    // Unconditionally consumes (vb0..vb3, sc_raw, xr0, xr1) on every path and skips prefetch on the
    // final pair so zero loop-header s_wait_loadcnt 0x0 stalls and zero dummy tail loads occur.
    bool fast_uni_pipe = uniform_b0 && (bkt_cnt == 1u) && aligned_k64 && ((num_b64 & 15u) == 0u)
        && (b0_scf != 0u) && (wave_id < num_b64);
    u32 scan_b64 = wave_id;

    if (__builtin_expect(fast_uni_pipe, 1)) {
        auto issue_uni_p1_loads = [&](u32 b64_idx, u32& ox0, u32& ox1, u32& osc,
                                      i32x2& ov0, i32x2& ov1, i32x2& ov2, i32x2& ov3) __attribute__((always_inline)) {
            u32 lane_ld = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
            u32 id16_ld = lane_ld & 15u;
            u32 k0 = b64_idx * 64u + lane_ld;
            u32 k1 = k0 + 32u;
            ox0 = x_raw_u32[is_f32_x ? k0 : (k0 >> 1u)];
            ox1 = x_raw_u32[is_f32_x ? k1 : (k1 >> 1u)];
            u32 t_idx_ld = tile_m * num_b64 + b64_idx;
            u32 s_va_w = __builtin_amdgcn_readfirstlane((b0_va_base + t_idx_ld * b0_va_slices * 256u) >> 2u);
            u32 s_sc_w = __builtin_amdgcn_readfirstlane((b0_sc_base + t_idx_ld * b0_sc_stride) >> 2u);
            CGPtr<u32> sc_ptr = ptr_add_g_u32_masked(planes_u32, s_sc_w);
            CGPtr<u64> va_p64 = (CGPtr<u64>)ptr_add_g_u32_masked(planes_u32, s_va_w + lane_ld * 2u);
            u32 sc_idx = (b0_scf == 5u) ? (id16_ld >> 2u) : ((b0_scf == 2u) ? id16_ld : (id16_ld >> 1u));
            osc = sc_ptr[sc_idx];
            u64 q0 = va_p64[0u], q1 = va_p64[32u], q2 = va_p64[64u], q3 = va_p64[96u];
            ov0 = {(i32)(u32)q0, (i32)(u32)(q0 >> 32u)};
            ov1 = {(i32)(u32)q1, (i32)(u32)(q1 >> 32u)};
            ov2 = {(i32)(u32)q2, (i32)(u32)(q2 >> 32u)};
            ov3 = {(i32)(u32)q3, (i32)(u32)(q3 >> 32u)};
        };
        auto eval_p1_fast_tile = [&](u32 cur_b64, u32 xr0, u32 xr1, u32 sc_raw,
                                     i32x2 vb0, i32x2 vb1, i32x2 vb2, i32x2 vb3) __attribute__((always_inline)) -> bool {
            u32 b2_w4 = 0u, b1_w4 = 0u, b0_w4 = 0u, s_act_fl = 0u;
            i32 sx0 = 0, sx1 = 0, sx2 = 0, sx3 = 0;
            slice_act_float_dyadic_n1_from_raw_rdna4(
                xr0, xr1, cur_b64, K, act_dt,
                b2_w4, b1_w4, b0_w4, sx0, sx1, sx2, sx3, s_act_fl);
            bool all_zero_x = ((s_act_fl >> 5u) == 0xFu);
            i32 mn = all_zero_x ? 0 : 0x3FFFFFFF;
            i32 mx = all_zero_x ? 0 : -0x3FFFFFFF;
            if (((s_act_fl >> 5u) & 1u) == 0u) { mn = sx0; mx = sx0; }
            if (((s_act_fl >> 6u) & 1u) == 0u) { if (sx1 < mn) mn = sx1; if (sx1 > mx) mx = sx1; }
            if (((s_act_fl >> 7u) & 1u) == 0u) { if (sx2 < mn) mn = sx2; if (sx2 > mx) mx = sx2; }
            if (((s_act_fl >> 8u) & 1u) == 0u) { if (sx3 < mn) mn = sx3; if (sx3 > mx) mx = sx3; }
            i32 s_emin = __builtin_amdgcn_readfirstlane(mn);
            i32 s_emax = __builtin_amdgcn_readfirstlane(mx);
            if (__builtin_expect((s_emax - s_emin) > 26, 0)) return false;
            bool skip_b1 = (s_act_fl & 1u) != 0u;
            u32 lane_cur = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
            u32 id16_cur = lane_cur & 15u;
            u32 half_cur = lane_cur >> 4u;
            u32 e_top_m = (b0_scf == LSI4_GPU_TILE_SCALE_EXP8_16)
                ? ((sc_raw >> ((id16_cur & 3u) << 3u)) & 0xFFu) : 141u;
            u32 ts_bits_m = (b0_scf == 2u) ? sc_raw : (((sc_raw >> ((id16_cur & 1u) << 4u)) & 0xFFFFu) << 16u);
            i64 tile_d64 = 0LL;
            #pragma unroll
            for (u32 s_g = 0u; s_g < 4u; ++s_g) {
                i32x2 vb_g = (s_g == 0u) ? vb0 : ((s_g == 1u) ? vb1 : ((s_g == 2u) ? vb2 : vb3));
                i32 sxg_cur = (s_g == 0u) ? sx0 : ((s_g == 1u) ? sx1 : ((s_g == 2u) ? sx2 : sx3));
                u32 g = __builtin_amdgcn_readfirstlane(s_g);
                // Always consume vb_g via 2-cycle sudot4 (act_b2 == 0 when group g is zero) so LLVM
                // proves vb0..vb3 are awaited on 100% of loop-continuing paths (0 header s_wait_loadcnt 0x0).
                i32x2 act_b2 = gather_act_va_k16_zero_ds_rdna4(half_cur, g, b2_w4);
                i32 d_b2 = __builtin_amdgcn_sudot4(true, act_b2[0], true, vb_g[0], 0, false);
                d_b2 = __builtin_amdgcn_sudot4(true, act_b2[1], true, vb_g[1], d_b2, false);
                if (((s_act_fl >> (5u + g)) & 1u) == 0u) {
                    bool b0_any = (((s_act_fl >> (1u + g)) & 1u) != 0u);
                    i32 ch_g = shl_i32_safe(d_b2, 8u);
                    if (!skip_b1) {
                        i32x2 act_b1 = gather_act_va_k16_zero_ds_rdna4(half_cur, g, b1_w4);
                        i32 d_b1 = __builtin_amdgcn_sudot4(false, act_b1[0], true, vb_g[0], 0, false);
                        d_b1 = __builtin_amdgcn_sudot4(false, act_b1[1], true, vb_g[1], d_b1, false);
                        ch_g += d_b1;
                    }
                    i64 dg = shl_i64_safe((i64)ch_g, 8u);
                    if (b0_any) {
                        i32x2 act_b0 = gather_act_va_k16_zero_ds_rdna4(half_cur, g, b0_w4);
                        i32 d_b0 = __builtin_amdgcn_sudot4(false, act_b0[0], true, vb_g[0], 0, false);
                        d_b0 = __builtin_amdgcn_sudot4(false, act_b0[1], true, vb_g[1], d_b0, false);
                        dg += (i64)d_b0;
                    }
                    tile_d64 += shl_i64_safe(dg, (u32)(sxg_cur - s_emin));
                }
            }
            u32 td_lo = (u32)tile_d64, td_hi = (u32)((u64)tile_d64 >> 32u);
            u32 p_lo = __builtin_amdgcn_permlanex16(td_lo, td_lo, 0x76543210u, 0xFEDCBA98u, false, true);
            u32 p_hi = __builtin_amdgcn_permlanex16(td_hi, td_hi, 0x76543210u, 0xFEDCBA98u, false, true);
            tile_d64 += (i64)(((u64)p_hi << 32u) | (u64)p_lo);
            if (lane_cur < 16u && (tile_m * 16u + lane_cur) < M && e_top_m != 0u && tile_d64 != 0LL) {
                StickyAccI64 tg_acc = sticky_acc_i64_from_i64(tile_d64, s_emin);
                if (b0_scf == LSI4_GPU_TILE_SCALE_EXP8_16) {
                    tg_acc.exp2 += (i32)e_top_m - 141;
                } else if (b0_scf != LSI4_GPU_TILE_SCALE_NONE) {
                    tg_acc = scale_sticky_f32_bits_compact(tg_acc, ts_bits_m);
                }
                if (tg_acc.acc != 0LL) {
                    StickyAccI64 m = sticky_acc_i64_merge(StickyAccI64{a_sig, a_exp}, tg_acc);
                    a_sig = m.acc;
                    a_exp = m.exp2;
                }
            } else {
                asm volatile("" : : "v"(e_top_m), "v"(ts_bits_m));
            }
            return true;
        };

        u32 a_xr0 = 0u, a_xr1 = 0u, a_sc = 0x3F800000u;
        i32x2 a_v0 = {0, 0}, a_v1 = {0, 0}, a_v2 = {0, 0}, a_v3 = {0, 0};
        u32 b_xr0 = 0u, b_xr1 = 0u, b_sc = 0x3F800000u;
        i32x2 b_v0 = {0, 0}, b_v1 = {0, 0}, b_v2 = {0, 0}, b_v3 = {0, 0};
        issue_uni_p1_loads(wave_id, a_xr0, a_xr1, a_sc, a_v0, a_v1, a_v2, a_v3);
        __builtin_amdgcn_sched_barrier(0);
        scan_b64 = num_b64;

        #pragma clang loop unroll(disable)
        for (u32 pair_b64 = wave_id; ; pair_b64 += 16u) {
            u32 b_odd = __builtin_amdgcn_readfirstlane(pair_b64 + 8u);
            __builtin_amdgcn_sched_barrier(0);
            issue_uni_p1_loads(b_odd, b_xr0, b_xr1, b_sc, b_v0, b_v1, b_v2, b_v3);
            __builtin_amdgcn_sched_barrier(0);
            if (__builtin_expect(!eval_p1_fast_tile(pair_b64, a_xr0, a_xr1, a_sc, a_v0, a_v1, a_v2, a_v3), 0)) {
                scan_b64 = pair_b64;
                break;
            }
            bool has_nx_pair = (pair_b64 + 16u < num_b64);
            if (has_nx_pair) {
                u32 b_ev_nx = __builtin_amdgcn_readfirstlane(pair_b64 + 16u);
                __builtin_amdgcn_sched_barrier(0);
                issue_uni_p1_loads(b_ev_nx, a_xr0, a_xr1, a_sc, a_v0, a_v1, a_v2, a_v3);
                __builtin_amdgcn_sched_barrier(0);
            }
            if (__builtin_expect(!eval_p1_fast_tile(b_odd, b_xr0, b_xr1, b_sc, b_v0, b_v1, b_v2, b_v3), 0)) {
                scan_b64 = b_odd;
                break;
            }
            if (!has_nx_pair) break;
        }
    }

    #pragma clang loop unroll(disable)
    while (scan_b64 < num_b64) {
        u32 cur_b64 = 0xFFFFFFFFu;
        u32 cur_scf = b0_scf;
        i32x2 vb0 = {0, 0}, vb1 = {0, 0}, vb2 = {0, 0}, vb3 = {0, 0};
        u32 sc_raw = 0x3F800000u, xr0 = 0u, xr1 = 0u;
        #pragma clang loop unroll(disable)
        while (scan_b64 < num_b64) {
            u32 cand_b64 = __builtin_amdgcn_readfirstlane(scan_b64);
            scan_b64 = __builtin_amdgcn_readfirstlane(cand_b64 + 8u);
            u32 tile_id = tile_m * num_b64 + cand_b64;
            u32 t_idx = tile_id;
            u32 s_scf = b0_scf;
            u32 va_slices = b0_va_slices;
            u32 va_off = b0_va_base;
            u32 sc_off = b0_sc_base;
            u32 sc_stride = b0_sc_stride;
            if (!uniform_b0) {
                u32 b_idx = 0u, dir_sub = 0xFFu;
                if (tile_dir_u32 != nullptr) {
                    const u32 __attribute__((address_space(4))) * td_s =
                        (const u32 __attribute__((address_space(4))) *)tile_dir_u32;
                    t_idx = __builtin_amdgcn_readfirstlane(td_s[tile_id * 2u + 0u]);
                    u32 bmeta = __builtin_amdgcn_readfirstlane(td_s[tile_id * 2u + 1u]);
                    dir_sub = (bmeta >> 8u) & 0xFFu;
                    b_idx = bmeta & 0xFFu;
                }
                if (dir_sub == LSI4_GPU_TILE_SUBFMT_ZERO || b_idx >= bkt_cnt) continue;
                if (b_idx != 0u) {
                    u32 bbase = __builtin_amdgcn_readfirstlane(LSI4_MC_HEADER_WORDS + b_idx * LSI4_MC_BUCKET_WORDS);
                    u32 cfg4 = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
                    if ((cfg4 & 0xFFu) != LSI4_GPU_TILE_SUBFMT_DENSE_INT8) continue;
                    s_scf = (cfg4 >> 8u) & 0xFFu;
                    va_slices = (cfg4 >> 16u) & 0xFFu;
                    u32 p_off = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_PLANE_OFF]);
                    va_off = p_off + __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF]);
                    sc_off = p_off + __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF]);
                    sc_stride = tile_scale_byte_stride(s_scf);
                } else if (!b0_is_sub7) {
                    continue;
                }
            }

            u32 lane_ld = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
            u32 id16_ld = lane_ld & 15u;
            u32 s_va_w = __builtin_amdgcn_readfirstlane((va_off + t_idx * va_slices * 256u) >> 2u);
            u32 s_sc_w = __builtin_amdgcn_readfirstlane((sc_off + t_idx * sc_stride) >> 2u);
            CGPtr<u64> va_p64 = (CGPtr<u64>)ptr_add_g_u32_masked(planes_u32, s_va_w + lane_ld * 2u);
            CGPtr<u32> sc_ptr = ptr_add_g_u32_masked(planes_u32, s_sc_w);
            u64 q0 = va_p64[0u], q1 = va_p64[32u], q2 = va_p64[64u], q3 = va_p64[96u];
            vb0 = {(i32)(u32)q0, (i32)(u32)(q0 >> 32u)};
            vb1 = {(i32)(u32)q1, (i32)(u32)(q1 >> 32u)};
            vb2 = {(i32)(u32)q2, (i32)(u32)(q2 >> 32u)};
            vb3 = {(i32)(u32)q3, (i32)(u32)(q3 >> 32u)};
            u32 sc_idx = (s_scf == 5u) ? (id16_ld >> 2u) : ((s_scf == 2u) ? id16_ld : (id16_ld >> 1u));
            sc_raw = (s_scf == 0u) ? 0x3F800000u : sc_ptr[sc_idx];
            u32 k0 = cand_b64 * 64u + lane_ld;
            u32 k1 = k0 + 32u;
            xr0 = (k0 < K) ? x_raw_u32[is_f32_x ? k0 : (k0 >> 1u)] : 0u;
            xr1 = (k1 < K) ? x_raw_u32[is_f32_x ? k1 : (k1 >> 1u)] : 0u;
            cur_b64 = cand_b64;
            cur_scf = __builtin_amdgcn_readfirstlane(s_scf);
            break;
        }
        if (cur_b64 >= num_b64) break;

        u32 b2_w4 = 0u, b1_w4 = 0u, b0_w4 = 0u, s_act_fl = 0u;
        i32 sx0 = 0, sx1 = 0, sx2 = 0, sx3 = 0;
        slice_act_float_dyadic_n1_from_raw_rdna4(
            xr0, xr1, cur_b64, K, act_dt,
            b2_w4, b1_w4, b0_w4, sx0, sx1, sx2, sx3, s_act_fl);
        if ((s_act_fl >> 5u) == 0xFu) continue;

        i32 mn = 0x3FFFFFFF, mx = -0x3FFFFFFF;
        if (((s_act_fl >> 5u) & 1u) == 0u) { mn = sx0; mx = sx0; }
        if (((s_act_fl >> 6u) & 1u) == 0u) { if (sx1 < mn) mn = sx1; if (sx1 > mx) mx = sx1; }
        if (((s_act_fl >> 7u) & 1u) == 0u) { if (sx2 < mn) mn = sx2; if (sx2 > mx) mx = sx2; }
        if (((s_act_fl >> 8u) & 1u) == 0u) { if (sx3 < mn) mn = sx3; if (sx3 > mx) mx = sx3; }
        i32 s_emin = __builtin_amdgcn_readfirstlane(mn);
        i32 s_emax = __builtin_amdgcn_readfirstlane(mx);
        bool fast_tile = ((s_emax - s_emin) <= 26);
        bool skip_b1 = (s_act_fl & 1u) != 0u;

        u32 lane_cur = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
        u32 id16_cur = lane_cur & 15u;
        u32 half_cur = lane_cur >> 4u;
        u32 e_top_m = (cur_scf == LSI4_GPU_TILE_SCALE_EXP8_16)
            ? ((sc_raw >> ((id16_cur & 3u) << 3u)) & 0xFFu) : 141u;
        u32 ts_bits_m = (cur_scf == 2u) ? sc_raw : (((sc_raw >> ((id16_cur & 1u) << 4u)) & 0xFFFFu) << 16u);

        i64 tile_d64 = 0LL;
        #pragma clang loop unroll(disable)
        for (u32 s_g = 0u; s_g < 4u; ++s_g) {
            i32x2 vb_g = (s_g == 0u) ? vb0 : ((s_g == 1u) ? vb1 : ((s_g == 2u) ? vb2 : vb3));
            i32 sxg_cur = (s_g == 0u) ? sx0 : ((s_g == 1u) ? sx1 : ((s_g == 2u) ? sx2 : sx3));
            u32 g = __builtin_amdgcn_readfirstlane(s_g);
            if (((s_act_fl >> (5u + g)) & 1u) == 0u) {
                bool b0_any = (((s_act_fl >> (1u + g)) & 1u) != 0u);
                i32x2 act_b2 = gather_act_va_k16_zero_ds_rdna4(half_cur, g, b2_w4);
                i32 d_b2 = __builtin_amdgcn_sudot4(true, act_b2[0], true, vb_g[0], 0, false);
                d_b2 = __builtin_amdgcn_sudot4(true, act_b2[1], true, vb_g[1], d_b2, false);
                i32 ch_g = shl_i32_safe(d_b2, 8u);
                if (!skip_b1) {
                    i32x2 act_b1 = gather_act_va_k16_zero_ds_rdna4(half_cur, g, b1_w4);
                    i32 d_b1 = __builtin_amdgcn_sudot4(false, act_b1[0], true, vb_g[0], 0, false);
                    d_b1 = __builtin_amdgcn_sudot4(false, act_b1[1], true, vb_g[1], d_b1, false);
                    ch_g += d_b1;
                }
                i64 dg = shl_i64_safe((i64)ch_g, 8u);
                if (b0_any) {
                    i32x2 act_b0 = gather_act_va_k16_zero_ds_rdna4(half_cur, g, b0_w4);
                    i32 d_b0 = __builtin_amdgcn_sudot4(false, act_b0[0], true, vb_g[0], 0, false);
                    d_b0 = __builtin_amdgcn_sudot4(false, act_b0[1], true, vb_g[1], d_b0, false);
                    dg += (i64)d_b0;
                }
                if (__builtin_expect(fast_tile, 1)) {
                    tile_d64 += shl_i64_safe(dg, (u32)(sxg_cur - s_emin));
                } else {
                    u32 dg_lo = (u32)dg, dg_hi = (u32)((u64)dg >> 32u);
                    u32 p_lo = __builtin_amdgcn_permlanex16(dg_lo, dg_lo, 0x76543210u, 0xFEDCBA98u, false, true);
                    u32 p_hi = __builtin_amdgcn_permlanex16(dg_hi, dg_hi, 0x76543210u, 0xFEDCBA98u, false, true);
                    i64 dg_full = dg + (i64)(((u64)p_hi << 32u) | (u64)p_lo);
                    if (lane_cur < 16u && (tile_m * 16u + lane_cur) < M && e_top_m != 0u && dg_full != 0LL) {
                        StickyAccI64 sg_acc = sticky_acc_i64_from_i64(dg_full, sxg_cur);
                        if (cur_scf == LSI4_GPU_TILE_SCALE_EXP8_16) {
                            sg_acc.exp2 += (i32)e_top_m - 141;
                        } else if (cur_scf != LSI4_GPU_TILE_SCALE_NONE) {
                            sg_acc = scale_sticky_f32_bits_compact(sg_acc, ts_bits_m);
                        }
                        if (sg_acc.acc != 0LL) {
                            StickyAccI64 m = sticky_acc_i64_merge(StickyAccI64{a_sig, a_exp}, sg_acc);
                            a_sig = m.acc;
                            a_exp = m.exp2;
                        }
                    }
                }
            }
        }
        if (__builtin_expect(fast_tile, 1)) {
            u32 td_lo = (u32)tile_d64, td_hi = (u32)((u64)tile_d64 >> 32u);
            u32 p_lo = __builtin_amdgcn_permlanex16(td_lo, td_lo, 0x76543210u, 0xFEDCBA98u, false, true);
            u32 p_hi = __builtin_amdgcn_permlanex16(td_hi, td_hi, 0x76543210u, 0xFEDCBA98u, false, true);
            tile_d64 += (i64)(((u64)p_hi << 32u) | (u64)p_lo);
            if (lane_cur < 16u && (tile_m * 16u + lane_cur) < M && e_top_m != 0u && tile_d64 != 0LL) {
                StickyAccI64 tg_acc = sticky_acc_i64_from_i64(tile_d64, s_emin);
                if (cur_scf == LSI4_GPU_TILE_SCALE_EXP8_16) {
                    tg_acc.exp2 += (i32)e_top_m - 141;
                } else if (cur_scf != LSI4_GPU_TILE_SCALE_NONE) {
                    tg_acc = scale_sticky_f32_bits_compact(tg_acc, ts_bits_m);
                }
                if (tg_acc.acc != 0LL) {
                    StickyAccI64 m = sticky_acc_i64_merge(StickyAccI64{a_sig, a_exp}, tg_acc);
                    a_sig = m.acc;
                    a_exp = m.exp2;
                }
            }
        }
    }

    u32 lane_ep = opaque_u32_v(__builtin_amdgcn_workitem_id_x() & 31u);
    if (wave_id > 0u && lane_ep < 16u) {
        lds.sig[wave_id][lane_ep] = a_sig;
        lds.exp[wave_id][lane_ep] = a_exp;
    }
    _strict_barrier();

    if (wave_id == 0u) {
        u32 rm_ep = tile_m * 16u + (lane_ep & 15u);
        bool lane_valid = (lane_ep < 16u) && (rm_ep < M);
        StickyAccI64 sum = lane_valid ? StickyAccI64{a_sig, a_exp} : sticky_acc_i64_zero();
        if (lane_valid) {
            #pragma clang loop unroll(disable)
            for (u32 w = 1u; w < 8u; ++w) {
                StickyAccI64 wt{lds.sig[w][lane_ep], lds.exp[w][lane_ep]};
                if (wt.acc != 0LL) sum = sticky_acc_i64_merge(sum, wt);
            }
        }
        u32 static_flags = __builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_STATIC_FLAGS]);
        u32 comp_cfg0 = __builtin_amdgcn_readfirstlane(plan_desc_u32[LSI4_V3_DESC_COMPANION_DTYPE_CFG]);
        bool per_row_comp_only = ((static_flags & 2u) != 0u)
            && (((comp_cfg0 >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW)
            && (((comp_cfg0 >> 8u) & 0xFFu) == 0u);
        CGPtr<u32> row_sc_u32 = per_row_comp_only ? load_desc_ptr_g_u32_v3(plan_desc_u32, LSI4_V3_DESC_SCALE_PTR_LO) : nullptr;
        u32 row_sc_dt = per_row_comp_only ? (comp_cfg0 & 0xFFu) : 0u;
        u32 out_dtype = (s_dt_pk >> 16u) & 0xFFu;
        u32 bias_dtype = (s_dt_pk >> 24u) & 0xFFu;
        u32 base_row = row_offset + tile_m * 16u;
        u32 dummy_prev = 0u;
        (void)out_row_stride;
        finish_funnel_plane_a_epilogue_rdna4<true>(
            sum, lane_ep & 15u, rm_ep, M, row_sc_u32, row_sc_dt, bias_u32, bias_dtype,
            s2_sig32, s2_exp_flags, tot_sig32, tot_exp_flags, bias_inv_ps_bits,
            out_dtype, (GPtr<u32>)scores_out, base_row, y_out_u32, base_row,
            dummy_prev, lane_ep, lane_valid);
    }
}
#pragma clang diagnostic pop

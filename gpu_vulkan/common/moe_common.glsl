// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_VULKAN_MOE_COMMON_GLSL
#define LSI4_GPU_VULKAN_MOE_COMMON_GLSL

// gpu_vulkan/common/moe_common.glsl — Canonical Shared Grouped 2D/3D MoE Descriptor Layout,
// Dual BDA (Profile_Full) / Packed-Slab (Profile_Core13) Accessors, and Division-/FMA-Free
// Non-Contracted SwiGLU (100% u128-Free).
//
// What this module defines:
//   1. Uniform 32-word (128 B) per-projection / 96-word (384 B) per-expert descriptor table
//      supporting 2D per-expert, shared_expert, separate stacked 3D, fused stacked 3D
//      gate_up_proj (0 duplicate VRAM uploads via row_offset), mixed Passthrough/compressed
//      experts, and grouped Conv (groups > 1).
//   2. Zero-overhead dual memory addressing:
//        - LSI4_VK_USE_BDA == 1 (Profile_Full): VK_KHR_buffer_device_address 64-bit pointers.
//        - LSI4_VK_USE_BDA == 0 (Profile_Core13): packed SSBO slab word offsets (0 BDA/Int64).
//   3. Division-free, FMA-free, OpNoContraction IEEE-754 SwiGLU (silu(g) * u) with optional
//      LSI4_VK_MOE_DTYPE_TORCH_STAGE_RNE per-stage rounding (guarded out when
//      LSI4_VK_MOE_PURE_INT_ONLY == 1 for pure-integer shaders).
//
// Used by:
//   - All 8 grouped MoE shaders under gpu_vulkan/moe/*.comp.
//
// Calls:
//   - gpu_vulkan/include/{common_types, integer_float_bijections}.glsl (0 u128 includes).

#include "common_types.glsl"
#include "integer_float_bijections.glsl"

// ============================================================================
// 1. Canonical VulkanMoE Expert & Projection Descriptor Layout (32 / 96 Words)
// ============================================================================

const uint LSI4_VK_MOE_PROJ_WORDS       = 32u;
const uint LSI4_VK_MOE_EXPERT_WORDS     = 96u; // 3 * 32: 0=gate, 1=up, 2=down

const uint LSI4_VK_MOE_W_PLANES_LO      = 0u;
const uint LSI4_VK_MOE_W_MC_PLAN_LO     = 2u;
const uint LSI4_VK_MOE_W_TILE_DIR_LO    = 4u;
const uint LSI4_VK_MOE_W_SCALE_LO       = 6u;
const uint LSI4_VK_MOE_W_QZEROS_LO      = 8u;
const uint LSI4_VK_MOE_W_G_IDX_LO       = 10u;
const uint LSI4_VK_MOE_W_CSR_RO_LO      = 12u;
const uint LSI4_VK_MOE_W_CSR_CK_LO      = 14u;
const uint LSI4_VK_MOE_W_CSR_CV_LO      = 16u;
const uint LSI4_VK_MOE_W_BIAS_LO        = 18u;
const uint LSI4_VK_MOE_W_ROW_OFFSET     = 20u;
const uint LSI4_VK_MOE_W_M_TOTAL_ROWS   = 21u;
const uint LSI4_VK_MOE_W_K_COLS         = 22u;
const uint LSI4_VK_MOE_W_PS_SIG32       = 23u;
const uint LSI4_VK_MOE_W_PS_EXP_FLAGS   = 24u;
const uint LSI4_VK_MOE_W_S2_BITS        = 25u;
const uint LSI4_VK_MOE_W_DTYPES_PK      = 26u; // [7:0]=native_dt, [15:8]=bias_dt, [23:16]=family, [31:24]=aux_flags
const uint LSI4_VK_MOE_W_SCALE_CFG      = 27u; // [7:0]=scale_dt, [15:8]=zero_dt, [23:16]=scale_mode, [24]=gptq_p1
const uint LSI4_VK_MOE_W_GROUP_SIZE_PK  = 28u; // [15:0]=group_size, [31:16]=block_n
const uint LSI4_VK_MOE_W_SCALE_COLS     = 29u;
const uint LSI4_VK_MOE_W_PLANES_BYTES   = 30u;
const uint LSI4_VK_MOE_W_PROJ_FLAGS     = 31u; // bit0=active, bit1=has_up_swiglu, bit2=is_passthrough, bit3=gptq_k_major

const uint LSI4_VK_MOE_AUX_TILE_DIR     = (1u << 0u);
const uint LSI4_VK_MOE_AUX_SCALE        = (1u << 1u);
const uint LSI4_VK_MOE_AUX_QZEROS       = (1u << 2u);
const uint LSI4_VK_MOE_AUX_G_IDX        = (1u << 3u);
const uint LSI4_VK_MOE_AUX_CSR          = (1u << 4u);
const uint LSI4_VK_MOE_AUX_BIAS         = (1u << 5u);
const uint LSI4_VK_MOE_AUX_PASSTHROUGH  = (1u << 6u);
const uint LSI4_VK_MOE_AUX_STRICT       = (1u << 7u);

const uint LSI4_VK_MOE_DTYPE_TORCH_STAGE_RNE = (1u << 8u);
const uint LSI4_VK_MOE_DTYPE_TORCH_N1        = (1u << 10u);

const uint LSI4_VK_MOE_DOWN_INDEX_BY_TOK     = (1u << 0u);
const uint LSI4_VK_MOE_DOWN_DIRECT_WRITE_Y   = (1u << 1u);
const uint LSI4_VK_MOE_DOWN_HAS_DOWN_SCALE   = (1u << 2u);
const uint LSI4_VK_MOE_DOWN_OUT_F32_DIRECT   = (1u << 3u);

// ============================================================================
// 2. Dual BDA (Profile_Full) vs Packed SSBO Slab (Profile_Core13) Accessors
// ============================================================================

#if LSI4_VK_USE_BDA == 1 && !defined(LSI4_VK_MOE_NO_BDA)
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Lsi4VkU32Ref {
    uint data[];
};
#define LSI4_MOE_REF_T Lsi4VkU32Ref
#define LSI4_MOE_MAKE_REF(lo_u32, hi_u32) Lsi4VkU32Ref(packUint2x32(uvec2((lo_u32), (hi_u32))))
#define LSI4_MOE_REF_VALID(lo_u32, hi_u32) (((lo_u32) | (hi_u32)) != 0u)
#define LSI4_MOE_READ(ref_val, idx_u32) ((ref_val).data[(idx_u32)])
#elif !defined(LSI4_VK_MOE_NO_BDA)
#define LSI4_MOE_REF_T uint
#define LSI4_MOE_MAKE_REF(lo_u32, hi_u32) (lo_u32)
#define LSI4_MOE_REF_VALID(lo_u32, hi_u32) ((hi_u32) != 0u)
#define LSI4_MOE_READ(ref_val, idx_u32) (slab_buf.data[(ref_val) + (idx_u32)])
#endif

// Safe 4-byte aligned uvec2 read (immune to V3LT PLANE_OFF == 4 mod 8; 0 bit-0 truncation).
#ifndef LSI4_VK_MOE_NO_BDA
#define moe_read_uvec2(planes_ref, word_idx) \
    uvec2(LSI4_MOE_READ((planes_ref), (word_idx)), LSI4_MOE_READ((planes_ref), (word_idx) + 1u))
#endif

// Read a typed scalar (FP32 / BF16 / FP16 / FP8 / UE4M3 / E8M0) from a BDA/slab ref as FP32 bits.
#define LSI4_MOE_LOAD_AUX_F32_BITS(ref_val, elem_idx, aux_dt) \
    lsi4_decode_scale_word_f32_bits(LSI4_MOE_READ((ref_val), lsi4_elem_word_idx((elem_idx), (aux_dt))), (elem_idx), (aux_dt))

// Read a tile scale word (BF16_16, F32_16, BF16_PAIR_16, F32_AFFINE_16) from BDA/slab ref.
#define LSI4_MOE_LOAD_TILE_SCALE_BITS(ref_val, sc_base_word, scale_fmt, row16, slot, out_bits) \
    do { \
        uint _sf = (scale_fmt); \
        uint _r = (row16); \
        uint _sl = (slot); \
        uint _bw = (sc_base_word); \
        if (_sf == LSI4_GPU_TILE_SCALE_BF16_16 || (_sf == LSI4_GPU_TILE_SCALE_BF16_PAIR_16 && _sl != 2u)) { \
            if (_sf == LSI4_GPU_TILE_SCALE_BF16_16 && _sl != 0u) { \
                (out_bits) = 0u; \
            } else { \
                uint _base = (_sl == 1u) ? 8u : 0u; \
                uint _w = LSI4_MOE_READ((ref_val), _bw + _base + (_r >> 1u)); \
                uint _h = (_w >> ((_r & 1u) << 4u)) & 0xFFFFu; \
                (out_bits) = bf16_to_f32_bits_int(_h); \
            } \
        } else if (_sf == LSI4_GPU_TILE_SCALE_F32_16 || (_sf == LSI4_GPU_TILE_SCALE_F32_AFFINE_16 && _sl != 1u)) { \
            if (_sf == LSI4_GPU_TILE_SCALE_F32_16 && _sl != 0u) { \
                (out_bits) = 0u; \
            } else { \
                uint _base = (_sl == 2u) ? 16u : 0u; \
                (out_bits) = LSI4_MOE_READ((ref_val), _bw + _base + _r); \
            } \
        } else { \
            (out_bits) = (_sf == LSI4_GPU_TILE_SCALE_NONE && _sl == 0u) ? 0x3F800000u : 0u; \
        } \
    } while (false)

// ============================================================================
// 3. Division-Free, FMA-Free, OpNoContraction SwiGLU (silu(g) * u)
// ============================================================================

#ifndef LSI4_VK_MOE_PURE_INT_ONLY

float vk_moe_eval_post_scale_f32(uint ps_sig32, uint ps_exp_flags) {
    uint flags = ps_exp_flags >> 16u;
    if ((flags & LSI4_POST_SCALE_FLAG_ZERO) != 0u || ps_sig32 == 0u) {
        return ((flags & LSI4_POST_SCALE_FLAG_NEGATIVE) != 0u) ? -0.0 : 0.0;
    }
    int exp2 = unpack_i16_from_lo16(ps_exp_flags);
    uint sig24 = ps_sig32 >> 8u;
    precise float mag = ldexp(float(sig24), exp2 - 24);
    return ((flags & LSI4_POST_SCALE_FLAG_NEGATIVE) != 0u) ? -mag : mag;
}

// Hazard-free SwiGLU (silu(g) * u) rounded to inter_dtype (BF16 / FP16 / FP32):
//   - 0 OpFDiv, 0 OpExtInst Fma, 0 Sqrt, 100% explicit `precise` (OpNoContraction).
//   - Supports LSI4_VK_MOE_DTYPE_TORCH_STAGE_RNE matching OlmoeExperts / PyTorch per-stage rounding.
uint eval_swiglu_rounded_f32_bits_vk(uint g_bits, uint u_bits, uint inter_dtype_in) {
    uint inter_dtype = inter_dtype_in & 0xFFu;
    bool stage_rne = (inter_dtype_in & LSI4_VK_MOE_DTYPE_TORCH_STAGE_RNE) != 0u;
    if ((g_bits & 0x7FFFFFFFu) > 0x7F800000u || (u_bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC00000u;
    }
    uint g_rnd = stage_rne ? round_f32_bits_to_dtype_f32_bits_int(g_bits, inter_dtype) : g_bits;
    uint u_rnd = stage_rne ? round_f32_bits_to_dtype_f32_bits_int(u_bits, inter_dtype) : u_bits;
    float g = uintBitsToFloat(g_rnd);
    float u = uintBitsToFloat(u_rnd);

    float silu = 0.0;
    if (g > -88.722839) {
        if (g >= 18.0) {
            silu = g;
        } else {
            float x = -g;
            precise float x_log2e = x * 1.4426950408889634;
            float kf = roundEven(x_log2e);
            int k = int(kf);
            precise float kf_hi = kf * 0.693145751953125;
            precise float r_hi = x - kf_hi;
            precise float kf_lo = kf * 1.428606765330187045e-6;
            precise float r = r_hi - kf_lo;

            // Exact Knuth TwoSum(1.0, r) compensated Horner for exp(r) = (1 + r) + r^2 * Q(r)
            // (0 OpFDiv, 0 OpExtInst Fma, 100% explicit `precise` OpNoContraction).
            precise float q = 0.0000248015873015873;
            precise float tm1 = q * r; q = tm1 + 0.00019841270113829523;
            precise float t0 = q * r; q = t0 + 0.0013888889225199819;
            precise float t1 = q * r; q = t1 + 0.008333333767950535;
            precise float t2 = q * r; q = t2 + 0.0416666679084301;
            precise float t3 = q * r; q = t3 + 0.1666666716337204;
            precise float t4 = q * r; q = t4 + 0.5;
            precise float r2 = r * r;
            precise float tail = r2 * q;
            precise float s_hi = 1.0 + r;
            precise float v_ts = s_hi - 1.0;
            precise float e_hi = s_hi - v_ts;
            precise float e_1 = 1.0 - e_hi;
            precise float e_r = r - v_ts;
            precise float s_lo = e_1 + e_r;
            precise float tail_comp = tail + s_lo;
            precise float p = s_hi + tail_comp;

            precise float exp_x = ldexp(p, k);
            precise float denom = 1.0 + exp_x;
            int ed = int((floatBitsToUint(denom) >> 23u) & 0xFFu) - 127;
            float d_s = ldexp(denom, -ed);
            float g_s = ldexp(g, -ed);

            // 4-step Newton-Raphson reciprocal in [1, 2) + exact Veltkamp/Dekker residual (0 Fma, 0 OpFDiv).
            precise float nr_init = -0.47058824 * d_s;
            precise float r0 = nr_init + 1.4117647;
            for (uint it = 0u; it < 4u; ++it) {
                precise float dr = d_s * r0;
                precise float err = 1.0 - dr;
                precise float corr = r0 * err;
                r0 = r0 + corr;
            }
            precise float q0 = g_s * r0;
            precise float qd = q0 * d_s;
            precise float cq = 4097.0 * q0;
            precise float q_hi = cq - (cq - q0);
            precise float q_lo = q0 - q_hi;
            precise float cd = 4097.0 * d_s;
            precise float d_hi = cd - (cd - d_s);
            precise float d_lo = d_s - d_hi;
            precise float pp0 = q_hi * d_hi;
            precise float pe0 = pp0 - qd;
            precise float pp1 = q_hi * d_lo;
            precise float pe1 = pe0 + pp1;
            precise float pp2 = q_lo * d_hi;
            precise float pe2 = pe1 + pp2;
            precise float pp3 = q_lo * d_lo;
            precise float err_qd = pe2 + pp3;
            precise float rem_hi = g_s - qd;
            precise float rem = rem_hi - err_qd;
            precise float rem_r = rem * r0;
            precise float silu_p = q0 + rem_r;
            silu = silu_p;
        }
    }

    uint silu_bits = floatBitsToUint(silu);
    uint silu_rnd = stage_rne ? round_f32_bits_to_dtype_f32_bits_int(silu_bits, inter_dtype) : silu_bits;
    precise float prod_f = uintBitsToFloat(silu_rnd) * u;
    uint pb = floatBitsToUint(prod_f);
    uint pmag = pb & 0x7FFFFFFFu;
    if (pmag == 0u) {
        return 0u;
    }
    if (pmag > 0x7F800000u) {
        return 0x7FC00000u;
    }
    uint final_b = round_f32_bits_to_dtype_f32_bits_int(pb, inter_dtype);
    return ((final_b & 0x7FFFFFFFu) == 0u) ? 0u : final_b;
}

#endif // !LSI4_VK_MOE_PURE_INT_ONLY

#endif // LSI4_GPU_VULKAN_MOE_COMMON_GLSL

// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_AMD_COMMON_TYPES_HPP
#define LSI4_GPU_AMD_COMMON_TYPES_HPP

// gpu_amd/include/common_types.hpp — Shared Freestanding Scalar/Vector Types, Register Pinning,
// Safe Integer Bit-Shift / Wide-Multiply Primitives, Shared-Memory Barriers, and Bounds-Checked
// 32-Bit Byte/Word Readers for AMD RDNA 4 (gfx1201, gfx1200) & Instinct CDNA 3/4 (gfx942, gfx950).
//
// What this module computes and defines:
//   Provides the foundational freestanding 32-bit and 64-bit types, bit-reinterpretation helpers,
//   undefined-behavior-free signed integer left shifts, 64-bit leading-zero count and 64x32-to-128
//   unsigned multiplication without compiler runtime library calls, 16-bit signed exponent packing
//   inside 32-bit registers, vector-register pinning barriers, architecture-specific shared-memory
//   synchronization fences, bounds-safe byte/halfword/word readers, 64-bit bitmask rank/test
//   primitives, and wait-free 16-bit slot writers.
//
// Why its math and instruction selection are exact:
//   Every sub-32-bit memory access and 16-bit signed exponent field is synthesized from aligned
//   32-bit word operations and hardware byte-permute (__builtin_amdgcn_perm) or 32-bit shift-mask
//   arithmetic so zero 16-bit sub-register True16 instructions are ever emitted under -O3.
//   Signed left shifts cast to unsigned width prior to shifting so negative operands never trigger
//   C++ signed left-shift undefined behavior under aggressive LLVM optimization.
//
// Used by:
//   - gpu_amd/include/{sticky_int32_accumulator, sticky_int64_accumulator,
//     sticky_int128_accumulator, integer_float_bijections, walsh_hadamard_integer,
//     inline_outlier_strip, exact_funnel_bounds, splitk_epilogue_common}.hpp
//   - All stage headers under gpu_amd/rdna4/ and gpu_amd/cdna/
//
// Calls:
//   - Imports binary layout constants from include/lsi4_gpu_abi.h and compiler AMDGCN builtins.

#include "../../include/lsi4_gpu_abi.h"

// ============================================================================
// 1. Freestanding Scalar & Clang Extended Vector Type Aliases
// ============================================================================

using u32 = unsigned int;
using i32 = int;
using u64 = unsigned long;
using i64 = long;
using f32 = float;
using f64 = double;
using i32x2 = i32 __attribute__((ext_vector_type(2)));
using i32x4 = i32 __attribute__((ext_vector_type(4)));
using i32x8 = i32 __attribute__((ext_vector_type(8)));
using f32x8 = f32 __attribute__((ext_vector_type(8)));
#if defined(__gfx1200__) || defined(__gfx1201__)
typedef short short2 __attribute__((ext_vector_type(2)));
typedef unsigned short ushort2 __attribute__((ext_vector_type(2)));
typedef short short8 __attribute__((ext_vector_type(8)));
typedef unsigned short ushort8 __attribute__((ext_vector_type(8)));
typedef _Float16 half2 __attribute__((ext_vector_type(2)));
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef float float8 __attribute__((ext_vector_type(8)));
#endif

template <typename T> using GPtr = T __attribute__((address_space(1))) *;
template <typename T> using CGPtr = const T __attribute__((address_space(1))) *;

static constexpr u32 ACT_TILE_U32_STRIDE = LSI4_GPU_RDNA4_ACT_TILE_STRIDE;
static constexpr u32 CDNA_ACT_TILE_U32_STRIDE = LSI4_GPU_CDNA_ACT_TILE_STRIDE;

// ============================================================================
// 2. Exact 32-Bit IEEE-754 Bit-Pattern Reinterpretation Helpers
// ============================================================================

// Exact 32-bit union reinterpreting unsigned integers, signed integers, and IEEE-754 bit containers
// without arithmetic conversion or signaling-NaN mutation.
union Bits32 {
    u32 u;
    i32 i;
    f32 f;
};

// Reinterpret raw 32-bit unsigned integer bits as a 32-bit float ABI container (0 instructions).
static __attribute__((always_inline)) f32 u32_to_f32(u32 v) {
    Bits32 b;
    b.u = v;
    return b.f;
}

// Reinterpret a 32-bit float ABI container as raw 32-bit unsigned IEEE-754 bits (0 instructions).
static __attribute__((always_inline)) u32 f32_to_u32_bits(f32 v) {
    Bits32 b;
    b.f = v;
    return b.u;
}

// Reinterpret a 32-bit float ABI container as raw 32-bit signed integer bits (0 instructions).
static __attribute__((always_inline)) i32 f32_to_i32(f32 v) {
    Bits32 b;
    b.f = v;
    return b.i;
}

// Reinterpret raw 32-bit signed integer bits as a 32-bit float ABI container (0 instructions).
static __attribute__((always_inline)) f32 i32_to_f32(i32 v) {
    Bits32 b;
    b.i = v;
    return b.f;
}

// ============================================================================
// 3. Safe Signed Shifts, 32-Bit-Only Signed-16 Packing & Freestanding Wide Integer Math
// ============================================================================

// Shift signed 32-bit integer x left by sh in [0, 31] via unsigned two's-complement arithmetic,
// avoiding C++ signed left-shift undefined behavior on negative values.
static __attribute__((always_inline)) i32 shl_i32_safe(i32 x, u32 sh) {
    return (i32)((u32)x << sh);
}

// Shift signed 64-bit integer x left by sh in [0, 63] via unsigned two's-complement arithmetic,
// avoiding C++ signed left-shift undefined behavior on negative values.
static __attribute__((always_inline)) i64 shl_i64_safe(i64 x, u32 sh) {
    return (i64)((u64)x << sh);
}

// Compute the exact unsigned 64-bit magnitude |x| for any signed 64-bit integer x (including INT64_MIN).
static __attribute__((always_inline)) u64 u64_abs_i64(i64 x) {
    u64 ux = (u64)x;
    return (x < 0LL) ? (0ULL - ux) : ux;
}

// Count leading zeros of a non-zero 64-bit unsigned integer x in [0, 63] (returns 64 when x == 0)
// using two 32-bit hardware count-leading-zeros instructions and zero compiler runtime calls.
static __attribute__((always_inline)) u32 clz64_u64(u64 x) {
    if (x == 0ULL) {
        return 64u;
    }
    u32 hi = (u32)(x >> 32u);
    u32 lo = (u32)x;
    return (hi != 0u) ? (u32)__builtin_clz(hi) : (32u + (u32)__builtin_clz(lo));
}

// Count trailing zeros of a 64-bit unsigned integer x in [0, 63] (returns 64 when x == 0)
// using two 32-bit hardware count-trailing-zeros instructions and zero compiler runtime calls.
static __attribute__((always_inline)) u32 ctz64_u64(u64 x) {
    u32 lo = (u32)x;
    u32 hi = (u32)(x >> 32u);
    return (lo != 0u) ? (u32)__builtin_ctz(lo) : ((hi != 0u) ? (32u + (u32)__builtin_ctz(hi)) : 64u);
}

// Pack a low 16-bit unsigned flags field lo16 and a signed 16-bit two's-complement integer s16
// into one 32-bit word ([15:0] = lo16, [31:16] = s16) using pure 32-bit operations (0 True16 ops).
static __attribute__((always_inline)) u32 pack_u16_lo_i16_hi(u32 lo16, i32 s16) {
    return (lo16 & 0xFFFFu) | (((u32)s16 & 0xFFFFu) << 16u);
}

// Sign-extend a signed 16-bit two's-complement integer stored in bits [31:16] of word to i32 (0 True16 ops).
static __attribute__((always_inline)) i32 unpack_i16_from_hi16(u32 word) {
    return ((i32)word) >> 16;
}

// Sign-extend a signed 16-bit two's-complement integer stored in bits [15:0] of word to i32 (0 True16 / s_sext_i32_i16 ops).
static __attribute__((always_inline)) i32 unpack_i16_from_lo16(u32 word) {
    u32 vw = word;
    asm volatile("" : "+v"(vw));
    return shl_i32_safe((i32)vw, 16u) >> 16;
}

// Multiply an unsigned 64-bit integer a by an unsigned 32-bit integer b into an exact 96/128-bit
// unsigned product (hi64, lo64) without invoking 128-bit compiler runtime helpers under -nogpulib.
static __attribute__((always_inline)) void mul_u64_u32_to_u128(
    u64 a,
    u32 b,
    u64& hi64,
    u64& lo64
) {
    u64 a_lo = a & 0xFFFFFFFFULL;
    u64 a_hi = a >> 32u;
    u64 p0 = a_lo * (u64)b;
    u64 p1 = a_hi * (u64)b;
    u64 mid = (p0 >> 32u) + (p1 & 0xFFFFFFFFULL);
    lo64 = (p0 & 0xFFFFFFFFULL) | (mid << 32u);
    hi64 = (p1 >> 32u) + (mid >> 32u);
}

// Multiply two unsigned 64-bit integers a and b into an exact 128-bit unsigned product (hi64, lo64)
// using four 32x32->64-bit integer multiplies (zero __int128 runtime calls under -nogpulib).
static __attribute__((always_inline)) void mul_u64_u64_to_u128(
    u64 a,
    u64 b,
    u64& hi64,
    u64& lo64
) {
    u64 a0 = a & 0xFFFFFFFFULL;
    u64 a1 = a >> 32u;
    u64 b0 = b & 0xFFFFFFFFULL;
    u64 b1 = b >> 32u;
    u64 p00 = a0 * b0;
    u64 p01 = a0 * b1;
    u64 p10 = a1 * b0;
    u64 p11 = a1 * b1;
    u64 mid_lo = (p00 >> 32u) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    lo64 = (p00 & 0xFFFFFFFFULL) | (mid_lo << 32u);
    hi64 = p11 + (p01 >> 32u) + (p10 >> 32u) + (mid_lo >> 32u);
}

// Add two unsigned 128-bit integers (a_hi, a_lo) + (b_hi, b_lo) -> (out_hi, out_lo).
static __attribute__((always_inline)) void add_u128_pair(
    u64 a_hi,
    u64 a_lo,
    u64 b_hi,
    u64 b_lo,
    u64& out_hi,
    u64& out_lo
) {
    u64 s_lo = a_lo + b_lo;
    u64 carry = (s_lo < a_lo) ? 1ULL : 0ULL;
    out_lo = s_lo;
    out_hi = a_hi + b_hi + carry;
}

// Subtract two unsigned 128-bit integers (a_hi, a_lo) - (b_hi, b_lo) assuming a >= b.
static __attribute__((always_inline)) void sub_u128_pair(
    u64 a_hi,
    u64 a_lo,
    u64 b_hi,
    u64 b_lo,
    u64& out_hi,
    u64& out_lo
) {
    u64 borrow = (a_lo < b_lo) ? 1ULL : 0ULL;
    out_lo = a_lo - b_lo;
    out_hi = a_hi - b_hi - borrow;
}

// Pure-integer unsigned 32-bit restoring divmod (num / den, rem_out = num % den) with power-of-2
// fast path and ZERO compiler-emitted floating-point v_rcp_f32 / v_cvt_f32 instructions.
static __attribute__((always_inline)) u32 divmod_u32_pure_int(u32 num, u32 den, u32& rem_out) {
    if (den <= 1u) {
        rem_out = 0u;
        return (den == 0u) ? 0u : num;
    }
    if ((den & (den - 1u)) == 0u) {
        u32 sh = 31u - (u32)__builtin_clz(den);
        rem_out = num & (den - 1u);
        return num >> sh;
    }
    if (num < den) {
        rem_out = num;
        return 0u;
    }
    u32 q = 0u;
    u32 rem = 0u;
    #pragma clang loop unroll(disable)
    for (u32 step = 32u; step > 0u; --step) {
        u32 b = step - 1u;
        rem = (rem << 1u) | ((num >> b) & 1u);
        if (rem >= den) {
            rem -= den;
            q |= (1u << b);
        }
    }
    rem_out = rem;
    return q;
}

static __attribute__((always_inline)) u32 div_u32_pure_int(u32 num, u32 den) {
    u32 unused_rem = 0u;
    return divmod_u32_pure_int(num, den, unused_rem);
}

template <typename T>
static __attribute__((always_inline)) T load_wt_nontemp_cond(const T* ptr, bool nontemporal) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return nontemporal ? __builtin_nontemporal_load(ptr) : *ptr;
#else
    (void)nontemporal;
    return *ptr;
#endif
}

// ============================================================================
// 4. Vector-Register Pinning & 64-Bit Descriptor Pointer Readers
// ============================================================================

// Pin a 32-bit value inside a 32-bit vector general-purpose register via an empty inline
// assembly constraint so LLVM does not hoist divergent indices into scalar waterfall loops
// or merge adjacent 16-bit operations into forbidden True16 instructions.
static __attribute__((always_inline)) u32 opaque_u32_v(u32 x) {
    asm("" : "+v"(x));
    return x;
}

// Keep non-inline 32-bit literal masks inside vector registers on Wave64 CDNA targets so LLVM
// does not hoist loop-invariant 32-bit constants into scarce scalar general-purpose registers.
static __attribute__((always_inline)) u32 w64_vgpr_const(u32 c) {
#if !defined(__gfx1200__) && !defined(__gfx1201__)
    asm("" : "+v"(c));
#endif
    return c;
}

// Load a 64-bit device pointer stored as two consecutive little-endian 32-bit words
// desc[word_idx] (low 32 bits) and desc[word_idx + 1] (high 32 bits) using a vector-pinned index.
static __attribute__((always_inline)) const u32* load_vptr_u32_v3(const u32* desc, u32 word_idx) {
    u32 wi = opaque_u32_v(word_idx);
    u64 addr = (u64)desc[wi] | ((u64)desc[wi + 1u] << 32u);
    return (const u32*)addr;
}

// Load a 64-bit device pointer stored at uniform word offset word_idx inside desc, preserving PtrT's address space.
template <typename PtrT>
static __attribute__((always_inline)) PtrT load_desc_ptr_t_u32_v3(PtrT desc, u32 word_idx) {
    u64 addr = (u64)desc[word_idx] | ((u64)desc[word_idx + 1u] << 32u);
    return (PtrT)addr;
}

static __attribute__((always_inline)) const u32* load_desc_ptr_u32_v3(const u32* desc, u32 word_idx) {
    return load_desc_ptr_t_u32_v3(desc, word_idx);
}

// Pin both 32-bit halves of a 64-bit pointer into vector general-purpose registers to bound
// scalar register pressure inside large Wave64 CDNA kernels.
static __attribute__((always_inline)) const u32* pin_ptr_to_vgpr(const void* p) {
    u64 a = (u64)p;
    u32 lo = opaque_u32_v((u32)a);
    u32 hi = opaque_u32_v((u32)(a >> 32u));
    return (const u32*)(((u64)hi << 32u) | (u64)lo);
}

// ============================================================================
// 5. Architecture-Specific Local Data Share Declaration & Synchronization Fences
// ============================================================================

#define __lds [[clang::loader_uninitialized]] static __attribute__((address_space(3)))

// Drain pending on-chip Local Data Share shared-memory operations and synchronize all wavefronts
// in the cooperative workgroup using architecture-native instructions (s_wait_dscnt + split
// barrier on RDNA 4 gfx1200/gfx1201; s_waitcnt lgkmcnt(0) + s_barrier on Instinct CDNA 3/4).
static __attribute__((always_inline)) void _strict_barrier() {
    __builtin_amdgcn_sched_barrier(0);
#if defined(__gfx1200__) || defined(__gfx1201__)
    asm volatile("s_wait_dscnt 0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#endif
    __builtin_amdgcn_sched_barrier(0);
}

#if defined(__gfx1200__) || defined(__gfx1201__)
// Order intra-wavefront 32-lane Local Data Share stores before subsequent reads within the same
// RDNA 4 Wave32 wavefront without stalling sibling wavefronts in the workgroup.
static __attribute__((always_inline)) void _wave32_lds_fence() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}
#endif

// Alias for full cooperative workgroup shared-memory synchronization.
static __attribute__((always_inline)) void workgroup_barrier() {
    _strict_barrier();
}

// ============================================================================
// 6. Bounds-Safe 32-Bit Byte/Halfword/Word Readers, 64-Bit Bitmasks & Atomic Slot Writers
// ============================================================================

// Read one unsigned byte at byte_off from 32-bit word buffer buf of total size byte_len bytes,
// clamping out-of-range word addresses to index 0 and returning 0 when byte_off >= byte_len.
static __attribute__((always_inline)) u32 load_byte_safe_v3(
    const u32* buf,
    u32 byte_len,
    u32 byte_off
) {
    u32 max_words = (byte_len + 3u) >> 2u;
    u32 w_idx = byte_off >> 2u;
    u32 safe_w = (w_idx < max_words) ? w_idx : 0u;
    u32 w = buf[safe_w];
    u32 b = (w >> ((byte_off & 3u) << 3u)) & 0xFFu;
    return opaque_u32_v((byte_off < byte_len) ? b : 0u);
}

// Read one unaligned little-endian 16-bit unsigned integer at byte_off from buf without emitting
// any 16-bit memory or sub-register instructions.
static __attribute__((always_inline)) u32 load_u16_safe_v3(
    const u32* buf,
    u32 byte_len,
    u32 byte_off
) {
    u32 b0 = load_byte_safe_v3(buf, byte_len, byte_off);
    u32 b1 = load_byte_safe_v3(buf, byte_len, byte_off + 1u);
    return opaque_u32_v(b0 | (b1 << 8u));
}

// Read one unaligned little-endian 32-bit unsigned word at arbitrary byte offset byte_off from
// buf using two clamped 32-bit aligned loads and a single hardware v_perm_b32 byte funnel.
static __attribute__((always_inline)) u32 load_u32_safe_v3(
    const u32* buf,
    u32 byte_len,
    u32 byte_off
) {
    u32 max_words = (byte_len + 3u) >> 2u;
    u32 w0 = byte_off >> 2u;
    u32 safe_w0 = (w0 < max_words) ? w0 : 0u;
    u32 safe_w1 = (w0 + 1u < max_words) ? (w0 + 1u) : 0u;
    u32 lo = buf[safe_w0];
    u32 hi = (w0 + 1u < max_words) ? buf[safe_w1] : 0u;
    u32 rem = byte_off & 3u;
    u32 val = __builtin_amdgcn_perm(hi, lo, w64_vgpr_const(0x03020100u) + rem * w64_vgpr_const(0x01010101u));
    return (byte_off < byte_len) ? val : 0u;
}

// Test bit lane64 in [0, 63] of a 64-bit bitmask split across 32-bit words (m_lo, m_hi).
static __attribute__((always_inline)) u32 mask64_test_bit_v3(u32 m_lo, u32 m_hi, u32 lane64) {
    u32 sh = lane64 & 31u;
    u32 src = (lane64 < 32u) ? m_lo : m_hi;
    return (src >> sh) & 1u;
}

// Count the number of set bits strictly below bit position lane64 in [0, 63] within a 64-bit
// bitmask (m_lo, m_hi) to compute dense prefix-sum stream ranks in O(1) instructions.
static __attribute__((always_inline)) u32 mask64_popcnt_below_v3(u32 m_lo, u32 m_hi, u32 lane64) {
    u32 sh = lane64 & 31u;
    u32 mask = (sh == 0u) ? 0u : ((1u << sh) - 1u);
    u32 lo_cnt = (u32)__builtin_popcount(m_lo & mask);
    u32 hi_cnt = (u32)__builtin_popcount(m_lo) + (u32)__builtin_popcount(m_hi & mask);
    return (lane64 < 32u) ? lo_cnt : hi_cnt;
}

// Extract an aligned pair of 4-bit nibbles (1 byte) starting at even nibble offset even_nib_off
// in {0, 2, ..., 14} from a 64-bit 16-nibble payload stored as two 32-bit words (w0, w1).
static __attribute__((always_inline)) u32 extract_pair_nibbles(u32 w0, u32 w1, u32 even_nib_off) {
    u32 word = (even_nib_off < 8u) ? w0 : w1;
    u32 shift = (even_nib_off & 6u) << 2u;
    return (word >> shift) & 0xFFu;
}

// Return true when 16-element micro-block blk_idx belongs to quantization tier active_tier
// (or unconditionally true when block_tiers_pk is null), preserving PtrT's address space.
template <typename PtrT>
static __attribute__((always_inline)) bool block_matches_tier(
    PtrT block_tiers_pk,
    u32 active_tier,
    u32 blk_idx
) {
    if (block_tiers_pk == nullptr) {
        return true;
    }
    u32 w = block_tiers_pk[blk_idx >> 2u];
    u32 t = (w >> ((blk_idx & 3u) << 3u)) & 0xFFu;
    return t == active_tier;
}

// Write a single 16-bit halfword h16 into element slot elem16_idx of packed 32-bit word array
// out_u32 using wait-free 32-bit relaxed atomic bitmask operations (zero 16-bit stores, zero
// compare-and-swap retry loops), preserving MutPtrT's address space.
template <typename MutPtrT>
static __attribute__((always_inline)) void atomic_write_u16_slot_v3(
    MutPtrT out_u32,
    u32 elem16_idx,
    u32 h16
) {
    u32 word_idx = elem16_idx >> 1u;
    u32 hi = elem16_idx & 1u;
    u32 keep_mask = (hi != 0u) ? 0x0000FFFFu : 0xFFFF0000u;
    u32 ins = (hi != 0u) ? ((h16 & 0xFFFFu) << 16u) : (h16 & 0xFFFFu);
    __atomic_fetch_and(&out_u32[word_idx], keep_mask, __ATOMIC_RELAXED);
    __atomic_fetch_or(&out_u32[word_idx], ins, __ATOMIC_RELAXED);
}

// Return the per-[16 x 64]-tile scale byte stride for Lsi4GpuTileScaleFormat scale_fmt in {0..5}:
//   0 (NONE) -> 0 B, 1 (BF16_16) -> 32 B, 2 (F32_16) -> 64 B, 3 (BF16_PAIR_16) -> 64 B,
//   4 (F32_AFFINE_16) -> 128 B, 5 (EXP8_16) -> 16 B (pure 32-bit nibble LUT, 0 64-bit SGPR pairs).
static __attribute__((always_inline)) u32 tile_scale_byte_stride(u32 scale_fmt) {
    return (scale_fmt < 6u) ? (((0x184420u >> (scale_fmt * 4u)) & 0xFu) << 4u) : 0u;
}

// Resolve IEEE-754 exponent width E_bits and mantissa precision width P_bits for Lsi4GpuDtypeCode dtype.
static __attribute__((always_inline)) void float_dtype_exp_mant_bits(
    u32 dtype,
    u32& e_bits_out,
    u32& p_bits_out
) {
    e_bits_out = (dtype == LSI4_GPU_DTYPE_F16 || dtype == LSI4_GPU_DTYPE_F8_E5M2) ? 5u
               : ((dtype == LSI4_GPU_DTYPE_F8_E4M3) ? 4u : 8u);
    p_bits_out = (dtype == LSI4_GPU_DTYPE_F16) ? 10u
               : ((dtype == LSI4_GPU_DTYPE_F32) ? 23u
               : ((dtype == LSI4_GPU_DTYPE_F8_E5M2) ? 2u
               : ((dtype == LSI4_GPU_DTYPE_F8_E4M3) ? 3u : 7u)));
}

// ============================================================================
// 7. Shared 16-Bit Pair Byte-Permute Packer & 56-Bit Integer Post-Scale Combiner
// ============================================================================

// Pack two 16-bit halfwords (lo16 in bits [15:0], hi16 in bits [15:0]) into one 32-bit word
// (lo16 in [15:0], hi16 in [31:16]) using a single 32-bit hardware v_perm_b32 instruction
// with selector 0x07060302u (zero 16-bit sub-register True16 instructions).
static __attribute__((always_inline)) u32 pack_u16_pair_perm_07060302(u32 lo16, u32 hi16) {
    return __builtin_amdgcn_perm(hi16 << 16u, lo16 << 16u, 0x07060302u);
}

// Branchless fold of a runtime 32-bit normalized (s2 * post_scale) significand and optional
// per-row IEEE-754 FP32 scale bit pattern into an exact 56-bit integer scale (0 EXEC branches).
static __attribute__((always_inline)) void combine_post_sig32_and_row_sc_int(
    u32 ps_sig32,
    u32 ps_exp_flags,
    bool has_row_sc,
    u32 row_sc_f32_bits,
    u64& comb_sig56_out,
    i32& comb_exp_out,
    u32& neg_scale_out,
    u32& is_zero_scale_out,
    u32& nonfin_scale_bits_out
) {
    u32 ps_flags = ps_exp_flags >> 16u;
    i32 ps_exp2 = unpack_i16_from_lo16(ps_exp_flags);
    u32 ps_neg = ((ps_flags & LSI4_POST_SCALE_FLAG_NEGATIVE) != 0u) ? 1u : 0u;
    bool ps_nan = (ps_flags & LSI4_POST_SCALE_RT_FLAG_NAN) != 0u;
    bool ps_inf = (ps_flags & LSI4_POST_SCALE_RT_FLAG_INF) != 0u;
    bool ps_zero = ((ps_flags & LSI4_POST_SCALE_FLAG_ZERO) != 0u)
                || (!ps_nan && !ps_inf && ps_sig32 == 0u);

    u32 eff_rb = has_row_sc ? row_sc_f32_bits : 0x3F800000u;
    u32 r_mag = eff_rb & 0x7FFFFFFFu;
    u32 r_neg = eff_rb >> 31u;
    u32 neg = ps_neg ^ r_neg;
    bool r_nan = (r_mag > 0x7F800000u);
    bool r_inf = (r_mag == 0x7F800000u);
    bool r_zero = (r_mag == 0u);
    bool out_nan = ps_nan || r_nan || (ps_inf && r_zero) || (ps_zero && r_inf);
    bool out_inf = !out_nan && (ps_inf || r_inf);
    bool out_zero = !out_nan && !out_inf && (ps_zero || r_zero);
    bool out_fin = !out_nan && !out_inf && !out_zero;

    u32 eraw = r_mag >> 23u;
    u32 frac = r_mag & 0x007FFFFFu;
    u32 lz = (eraw == 0u) ? ((u32)__builtin_clz(frac | 1u) - 8u) : 0u;
    u32 r_sig24 = (eraw == 0u) ? (frac << lz) : (0x00800000u | frac);
    i32 r_exp2 = (eraw == 0u) ? (-125 - (i32)lz) : ((i32)eraw - 126);
    u64 prod56 = out_fin ? ((u64)ps_sig32 * (u64)r_sig24) : 0ULL;
    bool sh1 = out_fin && (prod56 < (1ULL << 55u));

    comb_sig56_out = sh1 ? (prod56 << 1u) : prod56;
    comb_exp_out = out_fin ? (ps_exp2 + r_exp2 - (sh1 ? 1 : 0)) : 0;
    neg_scale_out = neg;
    is_zero_scale_out = out_zero ? 1u : 0u;
    nonfin_scale_bits_out = out_nan ? 0x7FC00000u : (out_inf ? ((neg << 31u) | 0x7F800000u) : 0u);
}

#endif // LSI4_GPU_AMD_COMMON_TYPES_HPP

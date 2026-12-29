// SPDX-License-Identifier: Apache-2.0
// Universal Vulkan 1.3+ / SPIR-V 1.6 ABI Header (Next-Gen Lossless BF16 Foundation)
//   - SpecId 0..5 dynamic hardware specialization (Core Rule 16, 0 #ifdef wave/WG variants)
//   - Universal 112 B (28 x u32 <= 128 B) MatrixPushConstants
//   - 160 B SpecControlState (+ Spec 04 §4.3 Twin-Tree extension offsets)
//   - Stage A sliced_activations (binding 2) canonical word layout
//   - Branchless 0-div umulExtended divmod & shift-UB-safe bitfield helpers
#ifndef NEXTGEN_COMMON_ABI_GLSL
#define NEXTGEN_COMMON_ABI_GLSL

layout(constant_id = 0) const uint SPEC_CM_M = 16u;
layout(constant_id = 1) const uint SPEC_CM_N = 16u;
layout(constant_id = 2) const uint SPEC_CM_K = 16u;
layout(constant_id = 3) const uint SPEC_SG_SIZE = 32u;
layout(constant_id = 4) const uint SPEC_STORAGE_FLAGS = 0u;
layout(constant_id = 5) const uint SPEC_LOCAL_SIZE_X = 128u;

#define NEXTGEN_DECLARE_LOCAL_SIZE_1D() \
    layout(local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in

#ifndef NEXTGEN_CUSTOM_PUSH_CONSTANT_BLOCK
// Universal 112 B (28 x u32) Push Constants (ZERO_TO_ONE_SPEC.md §6.3)
layout(push_constant) uniform MatrixPushConstants {
    uint M;
    uint N;
    uint K;
    uint num_blk64;

    uint flags;
    uint split_k_slices;
    uint split_k_tiles_per_slice;
    uint num_experts_or_survivors;

    uint buf1_tile_off_u32;
    uint buf1_tiles_data_u32;
    uint buf1_csr_rowptr_u32;
    uint buf1_csr_entries_u32;

    uint buf2_tile_off_u32;
    uint buf2_tiles_data_u32;
    uint act_b1_or_rem_u32;
    uint act_xT_u32;

    uint out_row_stride_u32;
    uint bias_word_offset;
    uint scale_word_offset;
    uint moe_expert_desc_u32;

    uint num_m_tiles;
    uint recip_num_blk64_mul;   // unused legacy slot retained to preserve 112 B offset alignment across 7-dtype ABIs
    uint recip_num_blk64_shift; // unused legacy slot retained to preserve 112 B offset alignment across 7-dtype ABIs
    uint tensor_scale_exp_bias;

    uint funnel_norms_word_off;
    uint aux_word_offset;
    uint token_offset;
    uint group_k_blocks;
} pc;

// Stage A super-block width accessor
uint pc_stage_a_group_k_blocks()        { return max(pc.group_k_blocks, 1u); }
#endif

// Push-constant `flags` bitfields
const uint PC_FLAG_IS_MODE_A_DRAFT       = 1u << 12u;
const uint PC_FLAG_HAS_COL_SHIFT         = 1u << 13u;
const uint PC_FLAG_HAS_BIAS              = 1u << 14u;
const uint PC_FLAG_HAS_ROW_SCALE         = 1u << 15u;
const uint PC_FLAG_ROW_FITS_STICKY_I32   = 1u << 16u;
const uint PC_FLAG_IS_SPLIT_K_PASS1      = 1u << 17u;
const uint PC_FLAG_IS_MOE_3D             = 1u << 18u;
const uint PC_FLAG_IS_FUNNEL_PASS3       = 1u << 19u;
const uint PC_FLAG_HAS_O1_ROW_OFFSETS    = 1u << 20u;
const uint PC_FLAG_USE_SWAR_4LANE            = 1u << 21u;
const uint PC_FLAG_READ_DYNAMIC_N_AUX        = 1u << 22u;
const uint PC_FLAG_PLANE_A_IS_8BIT           = 1u << 23u;
const uint PC_FLAG_EMIT_ACT_SUBBLOCK_NORMS   = 1u << 24u;
const uint PC_FLAG_STAGE_A_KARATSUBA         = 1u << 25u;
const uint PC_FLAG_PLANE_A_IS_S8             = 1u << 26u;
const uint PC_FLAG_HAS_BUF2_TAIL_CSR                = 1u << 27u;
const uint PC_FLAG_SUBTRACTIVE_RAGGED_ZERO_PAD      = 1u << 27u; // valid when pc_format_id() == FMT_BF16_SUBTRACTIVE_SEVEN_OCTAVE
const uint PC_FLAG_BITNEST_1R                       = 1u << 28u;
const uint PC_FLAG_W0_B6_TIGHT                      = 1u << 29u;
const uint PC_FLAG_SUBTRACTIVE_HAS_NON_PRIMARY_MODES = 1u << 29u; // valid when pc_format_id() == FMT_BF16_SUBTRACTIVE_SEVEN_OCTAVE
const uint PC_FLAG_KULISCH_SLOT_1                    = 1u << 29u; // valid when pc_format_id() == FMT_PASSTHROUGH
const uint PC_FLAG_ACT_LAYOUT_MODE_SHIFT            = 30u;
const uint PC_ACT_LAYOUT_MODE_STANDARD       = 0u;
const uint PC_ACT_LAYOUT_MODE_DUAL_COLPACK   = 1u;
const uint PC_ACT_LAYOUT_MODE_TRIPLE_COLPACK = 2u;
const uint PC_ACT_LAYOUT_MODE_RAW_FP16       = 3u;

uint flags_out_dtype(uint flags)       { return flags & 0xFu; }
uint flags_act_dtype(uint flags)       { return (flags >> 4u) & 0xFu; }
uint flags_format_id(uint flags)       { return (flags >> 8u) & 0xFu; }
uint flags_act_layout_mode(uint flags) { return (flags >> PC_FLAG_ACT_LAYOUT_MODE_SHIFT) & 3u; }

#ifndef NEXTGEN_CUSTOM_PUSH_CONSTANT_BLOCK
uint pc_out_dtype()      { return flags_out_dtype(pc.flags); }
uint pc_act_dtype()      { return flags_act_dtype(pc.flags); }
uint pc_format_id()      { return flags_format_id(pc.flags); }
uint pc_act_layout_mode(){ return flags_act_layout_mode(pc.flags); }
#endif

// Buffer2Header (6 x u32 = 24 B at words 0..5 of weight_buf2_u32)
const uint BUF2_HDR_WORDS_U32           = 6u;
const uint BUF2_HDR_OFF_TAIL_ROWPTR_U32 = 4u;
const uint BUF2_HDR_OFF_TAIL_SECOND_U32 = 5u; // legacy: tail_entries_off; BitNest-1R: tail16_blk_cnt_u4_off

// Output / Activation dtype codes
const uint DTYPE_BF16 = 0u;
const uint DTYPE_FP16 = 1u;
const uint DTYPE_FP32 = 2u;

// Format IDs (ZERO_TO_ONE_SPEC.md §1.2 & STRICT_3PASS_6OCT_OFFLINE_SPEC.md)
const uint FMT_PASSTHROUGH                        = 0u;
const uint FMT_BF16_CHAINED_POPCOUNT_12OCT_SPLIT  = 1u;
const uint FMT_BF16_CHAINED_POPCOUNT_12OCT_DIRECT = 2u;
const uint FMT_BF16_CHAINED_POPCOUNT_20OCT_DIRECT = 3u;
const uint FMT_BF16_SWAR_4LANE_12OCT_DIRECT       = 4u;
const uint FMT_BF16_SUBTRACTIVE_SEVEN_OCTAVE      = 10u;
const uint FMT_FP16_SUBTRACTIVE_FOUR_OCTAVE       = 11u;

// Super-block encoding modes for FMT_BF16_SUBTRACTIVE_SEVEN_OCTAVE
const uint SUPERBLOCK_MODE_PRIMARY_DENSE = 0u;
const uint SUPERBLOCK_MODE_DUAL_DENSE    = 1u;
const uint SUPERBLOCK_MODE_QUAD_DENSE    = 2u;
const uint SUPERBLOCK_MODE_SPARSE_ONLY   = 3u;

// Stage A `sliced_activations` (binding 2) fixed per-(tok, blk64) block stride:
// Indexed by `blk_idx = tok * pc.num_blk64 + blk`:
//   [0..3]   header (4 u32):
//              0: block_max_exp (i32 bits, biased BF16 exp + col_shift)
//              1: window_flags (bit0=has_a1, bit1=has_a2, bit2=has_cold, bit3=is_all_zero)
//              2: cold_mask_lo (lanes 0..31: exp_delta_x >= 18 or subnormal or Inf/NaN)
//              3: cold_mask_hi (lanes 32..63)
//   [4..19]  A0 x_high (16 u32 = 64 x SINT8, centered radix-128 for exp_delta_x in [0..5])
//   [20..35] A0 x_low  (16 u32 = 64 x SINT8)
//   [36..51] A0 x_sum  (16 u32 = 64 x SINT8 = x_high + x_low)
//   [52..67] A1 x_high (16 u32 = 64 x SINT8, exp_delta_x in [6..11])
//   [68..83] A1 x_low  (16 u32 = 64 x SINT8)
//   [84..99] A1 x_sum  (16 u32 = 64 x SINT8)
//   [100..115] A2 x_high (16 u32 = 64 x SINT8, exp_delta_x in [12..17])
//   [116..131] A2 x_low  (16 u32 = 64 x SINT8)
//   [132..147] A2 x_sum  (16 u32 = 64 x SINT8)
//   [148..179] x_raw16 (32 u32 = 64 x packed BF16 pairs, 0 for k >= K, unshifted for exact Row-CSR & cold lanes)
//   [180..195] col_shift (16 u32 = 64 x packed i8 col_shifts, written for tok == 0u when PC_FLAG_HAS_COL_SHIFT != 0)
// Total per (tok, blk64) = 196 u32 = 784 bytes (16 B-aligned).
const uint ACT_BLK_STRIDE_U32           = 196u;
const uint ACT_COLPACK_BTILE_STRIDE_U32 = 768u; // 3 Karatsuba planes (HI/LO/SUM) x 16 cols x 16 u32/col at pc.act_b1_or_rem_u32
const uint ACT_OFF_COL_SHIFT_U32 = 180u;
const uint ACT_OFF_HDR_U32     = 0u;
const uint ACT_OFF_A0_HI_U32   = 4u;
const uint ACT_OFF_A0_LO_U32   = 20u;
const uint ACT_OFF_A0_SUM_U32  = 36u;
const uint ACT_OFF_A1_HI_U32   = 52u;
const uint ACT_OFF_A1_LO_U32   = 68u;
const uint ACT_OFF_A1_SUM_U32  = 84u;
const uint ACT_OFF_A2_HI_U32   = 100u;
const uint ACT_OFF_A2_LO_U32   = 116u;
const uint ACT_OFF_A2_SUM_U32  = 132u;
const uint ACT_OFF_RAW16_U32   = 148u;

const uint ACT_FLAG_HAS_A1      = 1u << 0u;
const uint ACT_FLAG_HAS_B1      = 1u << 0u;
const uint ACT_FLAG_HAS_A2      = 1u << 1u;
const uint ACT_FLAG_HAS_COLD    = 1u << 2u;
const uint ACT_FLAG_IS_ALL_ZERO = 1u << 3u;

// Compact Stage A dual 8-octave B0 + B1 split layout (`(pc.flags & PC_FLAG_STAGE_A_KARATSUBA) == 0`, N < 178):
//   - Hot B0 slab at word 0 (`36 u32 = 144 B` per `blk_idx = tok * pc.num_blk64 + blk`):
//       [0]      block_max_exp (i32 bits, incorporating +1 eff_exp guard on +255 lanes)
//       [1]      window_flags (bit0=ACT_FLAG_HAS_B1, bit2=ACT_FLAG_HAS_COLD, bit3=ACT_FLAG_IS_ALL_ZERO)
//       [2..3]   cold_mask_lo / cold_mask_hi (exp_delta >= 16 or subnormal or Inf/NaN)
//       [4..19]  B0_hi (16 u32 = 64 x SINT8, b_hi = (z + 128) >> 8 in [-127..+127], exp_delta in [0..7])
//       [20..35] B0_lo (16 u32 = 64 x SINT8, b_lo = z - (b_hi << 8) in [-128..+127], 256*b_hi + b_lo = z)
//   - Rare B1 slab at `pc.act_b1_or_rem_u32 + blk_idx * 32u` (`32 u32 = 128 B`, written/read ONLY if ACT_FLAG_HAS_B1):
//       [0..15]  B1_hi (16 u32 = 64 x SINT8, exp_delta in [8..15])
//       [16..31] B1_lo (16 u32 = 64 x SINT8)
//   - Cold / CSR raw BF16 + column_shift slab at `pc.act_xT_u32 + blk_idx * 48u` (`48 u32 = 192 B`):
//       [0..31]  x_raw16 (32 u32 = 64 x packed BF16 pairs, 0 for k >= K)
//       [32..47] col_shift (16 u32 = 64 x packed i8 col_shifts, written when PC_FLAG_HAS_COL_SHIFT != 0)
const uint B0_BLK_STRIDE_U32       = 36u;
const uint B0_OFF_HDR_U32          = 0u;
const uint B0_OFF_HI_U32           = 4u;
const uint B0_OFF_LO_U32           = 20u;
const uint B1_BLK_STRIDE_U32       = 32u;
const uint B1_OFF_HI_U32           = 0u;
const uint B1_OFF_LO_U32           = 16u;
const uint XT_BLK_STRIDE_U32       = 48u;
const uint XT_OFF_RAW16_U32        = 0u;
const uint XT_OFF_COL_SHIFT_U32    = 32u;

// Expand 4 byte-lane 0/1 flags (`0x01010101u`-masked) to `0x00`/`0xFF` masks without quarter-rate `v_mul_lo_u32`
uint expand_bytes01_to_ff(uint b01) {
    return (b01 << 8u) - b01;
}

// Zero-safe, borrow-free 4-byte SWAR two's-complement negation for byte magnitudes in [0..127]
uint swar_borrow_free_neg4(uint mag4, uint sm4) {
    uint neg4 = (0x80808080u - mag4) ^ 0x80808080u;
    return (neg4 & sm4) | (mag4 & (~sm4));
}

// Spread 4-bit nibble `nib` (`[3:0]`) to byte-lane 0/1 flags (`0x01010101u`-masked)
uint spread_nibble_to_bytes01(uint nib) {
    return ((nib & 0xFu) * 0x00204081u) & 0x01010101u;
}

// Pure 4-byte 8-octave (`sh = 4*sh4 + 2*sh2 + sh1 in [0..7]`) SWAR `256 * w_hi + w_lo` BFP16 unpacker
//   - Proved in Lean 4 (`wave18_swar_4byte_8oct_bfp16_and_spec_k15_q8_rates_exact`): zero `2x16` pair splits,
//     zero `v_mul_lo_u32`, strictly borrow/carry-free across all 4 byte lanes, exact `+32,640` `ovf01` iff.
//   - Inputs: `m8` = 4 unsigned bytes (`0` for masked-out lanes, `0x80|m7` for active lanes);
//             `sh4_01`, `sh2_01`, `sh1_01`, `sp_01` = `0x01010101u`-masked per-byte 0/1 flags.
void unpack_4byte_8oct_swar(
    uint m8,
    uint sh4_01,
    uint sh2_01,
    uint sh1_01,
    uint sp_01,
    out int  w_hi4,
    out int  w_lo4,
    out uint ovf01
) {
    uint k4  = expand_bytes01_to_ff(sh4_01);
    uint lo  = (((m8 & 0x0F0F0F0Fu) << 4u) & k4) | (m8 & (~k4));
    uint hi  = ((m8 >> 4u) & 0x0F0F0F0Fu) & k4;

    uint k2  = expand_bytes01_to_ff(sh2_01);
    uint hi2 = ((hi & 0x3F3F3F3Fu) << 2u) | ((lo >> 6u) & 0x03030303u);
    uint lo2 = (lo & 0x3F3F3F3Fu) << 2u;
    hi = (hi2 & k2) | (hi & (~k2));
    lo = (lo2 & k2) | (lo & (~k2));

    uint k1  = expand_bytes01_to_ff(sh1_01);
    uint hi1 = ((hi & 0x7F7F7F7Fu) << 1u) | ((lo >> 7u) & 0x01010101u);
    uint lo1 = (lo & 0x7F7F7F7Fu) << 1u;
    hi = (hi1 & k1) | (hi & (~k1));
    lo = (lo1 & k1) | (lo & (~k1));

    uint sm4     = expand_bytes01_to_ff(sp_01);
    uint adj_01  = ((lo & ((lo | 0x80808080u) - sp_01)) >> 7u) & 0x01010101u;
    uint hi_mag  = hi + adj_01;
    uint neg_hi  = (0x80808080u - hi_mag) ^ 0x80808080u;
    uint neg_lo  = (0x80808080u - (lo & 0x7F7F7F7Fu)) ^ ((~lo) & 0x80808080u);
    uint raw_hi4 = (neg_hi & sm4) | (hi_mag & (~sm4));
    uint raw_lo4 = (neg_lo & sm4) | (lo & (~sm4));
    ovf01 = ((raw_hi4 & (~sm4)) >> 7u) & 0x01010101u;
    w_hi4 = int(raw_hi4);
    w_lo4 = int(raw_lo4);
}

// Preserved Alternative 4-Byte 8-Octave (`sh in [0..7]`) 3-Limb Radix-16 (`256*w8 + 16*w4 + w0`) SWAR Unpacker
//   - Proved in Lean 4 (`wave18_swar_4byte_8oct_radix16_3limb_exact`): splits `m8 = 16*m_hi4 + m_lo4`, shifts
//     by `sh & 3` (`<= 120 <= 127` in `SINT8`, zero cross-byte carries), negates via `swar_borrow_free_neg4`,
//     and slides by `sh4_01` with ZERO `+32,640` (`0x80`) overflow branch (`12` `OpSDot`s across `B0+B1` vs. `8`
//     fused `OpSDot`s + `subgroupAny(ovf01 != 0)` in `unpack_4byte_8oct_swar`). Preserved for architectures
//     without fused `OpSDot` accumulate or fast subgroup ballot (`0` SPIR-V/VGPR cost when not called).
void unpack_4byte_8oct_radix16_3limb(
    uint m8,
    uint sh4_01,
    uint sh2_01,
    uint sh1_01,
    uint sp_01,
    out int w8_4,
    out int w4_4,
    out int w0_4
) {
    uint mh  = (m8 >> 4u) & 0x0F0F0F0Fu;
    uint ml  = m8 & 0x0F0F0F0Fu;
    uint k2  = expand_bytes01_to_ff(sh2_01);
    mh = ((mh << 2u) & k2) | (mh & (~k2));
    ml = ((ml << 2u) & k2) | (ml & (~k2));
    uint k1  = expand_bytes01_to_ff(sh1_01);
    mh = ((mh << 1u) & k1) | (mh & (~k1));
    ml = ((ml << 1u) & k1) | (ml & (~k1));
    uint sm4 = expand_bytes01_to_ff(sp_01);
    uint shs = swar_borrow_free_neg4(mh, sm4);
    uint sls = swar_borrow_free_neg4(ml, sm4);
    uint k4  = expand_bytes01_to_ff(sh4_01);
    w8_4 = int(shs & k4);
    w4_4 = int((sls & k4) | (shs & (~k4)));
    w0_4 = int(sls & (~k4));
}

// 4-lane 8-octave `256 * w_hi + w_lo` BFP16 SWAR unpack + `+32,640` top-edge detector (pure 4-byte SWAR)
void unpack_swar_8oct_group4(
    uint ms,
    uint sh4_s,
    uint ew_s,
    uint zero_s,
    out int  w_hi4,
    out int  w_lo4,
    out uint ovf01
) {
    uint keep_ff = expand_bytes01_to_ff((~zero_s) & 0x01010101u);
    uint m8      = ((ms & 0x7F7F7F7Fu) | 0x80808080u) & keep_ff;
    uint sp_01   = (ms >> 7u) & 0x01010101u;
    unpack_4byte_8oct_swar(
        m8,
        sh4_s & 0x01010101u,
        (ew_s >> 1u) & 0x01010101u,
        ew_s & 0x01010101u,
        sp_01,
        w_hi4, w_lo4, ovf01
    );
}

// 160 B SpecControlState word offsets (K <= 31 / N <= 32)
const uint SPEC_OFF_KV_LEN              = 0u;
const uint SPEC_OFF_ACTIVE_DRAFT_K      = 1u;
const uint SPEC_OFF_LAST_ACCEPTED       = 2u;
const uint SPEC_OFF_EMA_ACCEPT_Q8       = 3u;
const uint SPEC_OFF_LOW_ACCEPT_COOLDOWN = 4u;
const uint SPEC_OFF_GENERATED_COUNT     = 5u;
const uint SPEC_OFF_EOS_HIT             = 6u;
const uint SPEC_OFF_DRAFT_TOKENS_BASE   = 7u; // [7..39] = draft_tokens[0..32] ([0] anchor + [1..31] drafted + [32] bonus)
const uint SPEC_STATE_WORDS_U32         = 40u;

// Spec 04 §4.3 Relocatable GPU-Driven Twin-Tree block offsets (relative to tree_base = pc.aux_word_offset,
// placed after output_token_ring in SpecControlBuffers.device_buf so words 24.. remain 100% e84e768-compatible)
const uint SPEC_TREE_OFF_POS_BASE        = 0u;  // [0..15]  = tree_position_id_u32[16]
const uint SPEC_TREE_OFF_ANC_MASK_BASE   = 16u; // [16..23] = packed tree_ancestor_mask_u16[16] (2 x u16 / u32)
const uint SPEC_TREE_OFF_PARENT_BASE     = 24u; // [24..27] = packed tree_parent_idx_u8[16] (4 x u8 / u32)
const uint SPEC_TREE_OFF_FORK_BUDGET_REM = 28u; // [28]     = fork_budget_rem_u32
const uint SPEC_TREE_OFF_KV_SRC_SLOT_BASE= 29u; // [29..32] = packed kv_compact_src_slot_u8[16] (4 x u8 / u32)
const uint SPEC_TREE_OFF_KV_COMPACT_CNT  = 33u; // [33]     = kv_compact_count_u32
const uint SPEC_TREE_BLOCK_WORDS_U32     = 36u; // 144 B (aligned up to 256 B in SpecControlBuffers)

// Branchless 0-div unsigned division via precomputed (mul, shift) (d in [2..4096], n < 2^31)
uint umul_div(uint n, uint recip_mul, uint recip_shift) {
    uint hi, lo;
    umulExtended(n, recip_mul, hi, lo);
    return hi >> recip_shift;
}

// Sign-extend i8 from packed u32 word at byte lane (0..3) without shaderInt8
int unpack_i8_from_u32(uint word, uint byte_idx) {
    uint sh = (3u - byte_idx) << 3u;
    return int(word << sh) >> 24;
}

// Compute 64K CSR chunk count from K in 2 ops (0 OpUDiv)
uint csr_chunk_count_from_k(uint k) {
    return (k + 65535u) >> 16u;
}

// SpecId 4 (`SPEC_STORAGE_FLAGS`) bit definitions for `next_gen_runtime`.
// Matches `NEXTGEN_STORAGE_FLAG_*` in `engine/src/next_gen_runtime/abi.rs:994-1024`
// (`nextgen_spec_constants_from_profile`). Do NOT confuse with `BITLOCK_VK_STORAGE_FLAG_*`
// in `gpu_vulkan/include/common_types.glsl:81-86` / `backends/vulkan/device_caps.rs:65-70`!
const uint STORAGE_FLAG_COOP_MAT       = 1u << 0u;
const uint STORAGE_FLAG_INT_DOT        = 1u << 1u;
const uint STORAGE_FLAG_SHADER_INT64   = 1u << 2u;
const uint STORAGE_FLAG_16BIT_STORAGE  = 1u << 3u;

// Pure-ALU Core Vulkan 1.3 packed 4x8-bit signed dot product (0 OpCapability DotProduct).
// Exact equivalent of SPIR-V OpSDot / dotPacked4x8EXT(int, int) (`VulkanPortableRuntime.lean:L1292`).
int packed_4x8_signed_dot_alu(int packed_a, int packed_b) {
    return bitfieldExtract(packed_a,  0, 8) * bitfieldExtract(packed_b,  0, 8)
         + bitfieldExtract(packed_a,  8, 8) * bitfieldExtract(packed_b,  8, 8)
         + bitfieldExtract(packed_a, 16, 8) * bitfieldExtract(packed_b, 16, 8)
         + bitfieldExtract(packed_a, 24, 8) * bitfieldExtract(packed_b, 24, 8);
}

// Pure-ALU Core Vulkan 1.3 packed 4x8-bit unsigned dot product (0 OpCapability DotProduct).
// Exact equivalent of SPIR-V OpUDot / dotPacked4x8EXT(uint, uint) (`VulkanPortableRuntime.lean:L1292`).
uint packed_4x8_unsigned_dot_alu(uint packed_a, uint packed_b) {
    return (packed_a & 0xFFu) * (packed_b & 0xFFu)
         + ((packed_a >>  8u) & 0xFFu) * ((packed_b >>  8u) & 0xFFu)
         + ((packed_a >> 16u) & 0xFFu) * ((packed_b >> 16u) & 0xFFu)
         + (packed_a >> 24u) * (packed_b >> 24u);
}

#endif // NEXTGEN_COMMON_ABI_GLSL

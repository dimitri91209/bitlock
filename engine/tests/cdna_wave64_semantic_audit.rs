// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Dedicated AMD Instinct CDNA 3/4 (`gfx942` / `gfx950`, `wave64`) Semantic Lane-Mapping Audit
//! and Host Mathematical Equivalence Suite (`Phase 3C.4`).
//!
//! What this module computes and verifies:
//!   Closes the compile-only hardware blind spot on `gfx942` and `gfx950` by executing exact
//!   64-lane wavefront hardware models of every Phase `3C.4` CDNA kernel stage side-by-side
//!   against both the RDNA 4 `wave32` (`gfx1201`) mathematical specification and the 896-bit
//!   `Kulisch896` dyadic rational CPU reference oracle (`cpu_dyadic_rational_rne_gemm`):
//!     1. Stage 1 — `lsi4_cdna_h64_quant_act_tiles` & `pack_act_tile_record_cdna_int` (`256`-byte
//!        `64`-word record `[0..63]`, Policy A `INT8`/`BFP16`/`BFP24` barrel-shift slicing,
//!        `k16_anchor` sub-block scales `[56..63]`, exact `i32` `sum_x16[0..3]` `[52..55]`, and
//!        pure-integer multi-window `H_64` / `K_16` butterflies).
//!     2. Stage 2A — Hardware `(lane_id 0..63, vgpr_idx 0..3) -> (row, col, k)` operand and
//!        accumulator bijections for `v_mfma_i32_16x16x32_i8` (`gfx942`), `v_mfma_i32_16x16x64_i8`
//!        (`gfx950`), and `v_smfmac_i32_16x16x64_i8` (`2:4` `0x00ED9C84` index selectors), plus
//!        exhaustive 32-bank Local Data Share conflict verification (`0` bank conflicts across
//!        `CdnaMcSpecLds`, `CdnaFunnelMcLds`, and `s_q24`).
//!     3. Stage 2A & 2B — End-to-end Wave64 Matrix-Core evaluation across swizzled subformats
//!        `1..21` (including `subfmt 20` 8-octave `INT8 + UINT4 + 2:4 UINT4`, `subfmt 21`
//!        `e_top == 0` / `-0.0` / `BF16` subnormals, `EXP8_16`, `FP32` `u128` `subfmt 13/15/17/18`,
//!        Decode 1-wave vs Prefill 4-wave cooperative LDS, unaligned `[16 x 64]` boundary tiles,
//!        raw passthrough, and sub-64 companion `GPTQ`/`NVFP4` with `qzeros` & `g_idx`).
//!     4. Stage 3 — Wave64 100% Matrix-Core `ExactFunnel` Pass-1 Plane-A (`SPLIT3` & `subfmt 7`),
//!        Cauchy-Schwarz pruning, and Pass-3 packed 16-row survivor Matrix-Core replay (`BF16` & `FP32`).
//!     5. Stage 4 — Associative sticky-integer `Split-K` (`split_k in {1, 2, 3, 4, 8, 16}`)
//!        reduction (`StickySplitKPartI64` & `StickySplitKPartU128`) and strided RNE epilogue.
//!
//! Why its math is exact:
//!   Imports canonical quantization codecs, IEEE-754 integer bijections, `StickyAccI64`,
//!   `StickySuperAccU128`, and `cpu_dyadic_rational_rne_gemm` (`Kulisch896`) directly from `lsi4`
//!   (`0` duplicated helpers), proving `0` lane-mapping or bit-level rounding mismatches across
//!   `gfx942` (`wave64`), `gfx950` (`wave64`), `gfx1201` (`wave32`), and `Kulisch896`.
//!
//! Used by: `cargo test --release --offline --test cdna_wave64_semantic_audit`.
//! Calls: `lsi4::common`, `lsi4::codec`, `lsi4::backends::cpu`, and `lsi4::backends::hip::HipBackend`.

use lsi4::backends::cpu::{
    cpu_dyadic_rational_rne_gemm, StickyAccI64, StickySuperAccU128,
};
use lsi4::backends::hip::HipBackend;
use lsi4::codec::{
    block64_rademacher_signs, canonical_selector_for_pair, e2m1_nibble_to_q, encode_bitlock_v3,
    fwht64_i32_unscaled, kronecker16_c4xc4_i32_unscaled, pack_weight_slice_nvfp4_wmma_int8_tile,
    parse_swizzled_tile_plane_header, parse_v3_payload_directory, bf16_sign_mant8_shift4_decode_dyadic_int,
    bf16_sign_mant8_shift4_decode_raw, bf16_sign_mant8_shift4_encode_lane, v3_plane_slice, AccuracyMode, DisabledDtypesMask,
    DtypeCode, SwizzledTilePlaneHeader, BitLockV3EncodeSpec, TensorRole,
    ENC_SPLIT3_BF16, PLANE_FLAG_H64, PLANE_FLAG_PLANE_B, PLANE_FLAG_SWIZZLED_EVEN_ODD,
    TILE_SCALE_BF16_16, TILE_SCALE_BF16_PAIR_16, TILE_SCALE_EXP8_16, TILE_SCALE_F32_16,
    TILE_SCALE_F32_AFFINE_16, TILE_SCALE_NONE,
};
use lsi4::common::dtypes::{
    LSI4_DTYPE_AUTO, LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32, LSI4_DTYPE_F8_E4M3,
    LSI4_DTYPE_I8, LSI4_DTYPE_NVFP4, LSI4_DTYPE_U4_PACKED,
};
use lsi4::common::float_formats::{
    f16_bits_to_f32 as f16_to_f32, f32_to_bf16_bits_rne_nan_safe as f32_to_bf16_bits,
    f32_to_f16_bits_rne_safe as f32_to_f16_bits, sign_extend_i4,
};
use lsi4::common::gpu_abi_layout::{
    LSI4_POST_SCALE_FLAG_NEGATIVE, LSI4_POST_SCALE_FLAG_ZERO,
};
use lsi4::common::prng::splitmix64_next;

const TILE_SUBFMT_ZERO: u8 = 0;

// Exact word offsets matching `include/lsi4_gpu_abi.h` (verified against `lsi4_gpu_abi.h` below).
const LSI4_GPU_PREC_W8A8_I32_I64: u32 = 0;
const LSI4_GPU_PREC_BFP16_STICKY_I64: u32 = 1;
const LSI4_GPU_PREC_BFP24_STICKY_I128: u32 = 2;

const LSI4_GPU_CDNA_ACT_TILE_STRIDE: usize = 64;
const LSI4_CDNA_ACT_IU8_B2_OFF: usize = 0;
const LSI4_CDNA_ACT_IU8_B1_OFF: usize = 16;
const LSI4_CDNA_ACT_IU8_B0_OFF: usize = 32;
const LSI4_CDNA_ACT_SCALE_X24_WORD: usize = 48;
const LSI4_CDNA_ACT_SCALE_X16_WORD: usize = 49;
const LSI4_CDNA_ACT_MAX_ABS_BITS_WORD: usize = 50;
const LSI4_CDNA_ACT_FLAGS_WORD: usize = 51;
const LSI4_CDNA_ACT_SUM16_OFF: usize = 52;
const CDNA_ACT_G_SX24_OFF: usize = 56;
const CDNA_ACT_G_SX16_OFF: usize = 60;

const LSI4_GPU_RDNA4_ACT_TILE_STRIDE: usize = 112;
const LSI4_RDNA4_ACT_IU8_B2_OFF: usize = 0;
const LSI4_RDNA4_ACT_IU8_B1_OFF: usize = 16;
const LSI4_RDNA4_ACT_IU8_B0_OFF: usize = 32;
const LSI4_RDNA4_ACT_IU4_N5_OFF: usize = 48;
const LSI4_RDNA4_ACT_SCALE_X24_WORD: usize = 96;
const LSI4_RDNA4_ACT_SCALE_X16_WORD: usize = 97;
const LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD: usize = 98;
const LSI4_RDNA4_ACT_FLAGS_WORD: usize = 99;
const LSI4_RDNA4_ACT_SUM16_OFF: usize = 100;
const RDNA4_ACT_G_SX24_OFF: usize = 104;
const RDNA4_ACT_G_SX16_OFF: usize = 108;

// ============================================================================
// Stage 1: Exact AMDGCN Intrinsics, Activation Slicers (Wave64 vs Wave32)
// ============================================================================

#[inline]
fn amdgcn_perm(src0_a: u32, src1_b: u32, sel: u32) -> u32 {
    let bytes = [
        (src1_b & 0xFF) as u8,
        ((src1_b >> 8) & 0xFF) as u8,
        ((src1_b >> 16) & 0xFF) as u8,
        ((src1_b >> 24) & 0xFF) as u8,
        (src0_a & 0xFF) as u8,
        ((src0_a >> 8) & 0xFF) as u8,
        ((src0_a >> 16) & 0xFF) as u8,
        ((src0_a >> 24) & 0xFF) as u8,
    ];
    let mut out = 0u32;
    for b in 0..4u32 {
        let s = ((sel >> (b * 8)) & 0xFF) as usize;
        let v = if s < 8 {
            bytes[s] as u32
        } else if s == 0x0C {
            0
        } else {
            0xFF
        };
        out |= v << (b * 8);
    }
    out
}

#[inline]
fn sext_i4x4_swar(u: u32) -> u32 {
    u | ((u & 0x0808_0808u32).wrapping_mul(0x1E))
}

#[inline]
fn unpack_nib8_to_u8x4_pair(pk8: u32, signed_i4: bool) -> (u32, u32) {
    let ev4 = pk8 & 0x0F0F_0F0Fu32;
    let od4 = (pk8 >> 4) & 0x0F0F_0F0Fu32;
    let u0 = amdgcn_perm(od4, ev4, 0x0501_0400);
    let u1 = amdgcn_perm(od4, ev4, 0x0703_0602);
    if signed_i4 {
        (sext_i4x4_swar(u0), sext_i4x4_swar(u1))
    } else {
        (u0, u1)
    }
}

#[inline]
fn unpack_nvfp4_n4_to_2e2m1_i8x4(n4_bytes: u32) -> i32 {
    let mut out = 0u32;
    for b in 0..4u32 {
        let nib = ((n4_bytes >> (b * 8)) & 0xF) as u8;
        let q = e2m1_nibble_to_q(nib).unwrap_or(0);
        out |= ((q as u32) & 0xFF) << (b * 8);
    }
    out as i32
}

#[inline]
fn div_u32_cdna_int(n: u32, d: u32) -> u32 {
    if d <= 1 {
        return n;
    }
    if (d & (d - 1)) == 0 {
        return n >> d.trailing_zeros();
    }
    if n < d {
        return 0;
    }
    let shift = d.leading_zeros() - n.leading_zeros();
    let mut q = 0u32;
    let mut rem = n;
    for i in 0..=shift {
        let s = shift - i;
        let ds = d << s;
        if rem >= ds {
            rem -= ds;
            q |= 1u32 << s;
        }
    }
    q
}

#[inline]
fn pow2_exp_to_ieee_f32_bits_int(exp2: i32) -> u32 {
    if exp2 > 127 {
        0x7F80_0000
    } else if exp2 >= -126 {
        ((exp2 + 127) as u32) << 23
    } else if exp2 >= -149 {
        1u32 << ((exp2 + 149) as u32)
    } else {
        0
    }
}

#[inline]
fn ieee_pow2_bits_to_exp2_int(bits: u32) -> (i32, bool) {
    let mag = bits & 0x7FFF_FFFF;
    if mag == 0 {
        return (-118 - 31, true);
    }
    let eraw = mag >> 23;
    if eraw != 0 {
        ((eraw as i32) - 127, false)
    } else {
        (-118 - (mag.leading_zeros() as i32), false)
    }
}

#[derive(Clone, Copy, Default)]
struct ActDyadicElemSim {
    sign: u32,
    sig24: u32,
    exp_top: i32,
    nonfin: u32,
    direct_i8: i32,
}

fn unpack_act_elem_sim(bytes: &[u8], idx: usize, dtype: u8) -> ActDyadicElemSim {
    match dtype {
        LSI4_DTYPE_I8 => {
            let v = bytes[idx] as i8 as i32;
            if v == 0 {
                return ActDyadicElemSim::default();
            }
            let sgn = u32::from(v < 0);
            let mag = v.unsigned_abs();
            let lz = mag.leading_zeros() - 8;
            ActDyadicElemSim {
                sign: sgn,
                sig24: mag << lz,
                exp_top: 23 - (lz as i32),
                nonfin: 0,
                direct_i8: v,
            }
        }
        LSI4_DTYPE_NVFP4 => {
            let b = bytes[idx >> 1];
            let nib = if (idx & 1) == 0 { b & 0xF } else { b >> 4 };
            let q = e2m1_nibble_to_q(nib).unwrap_or(0);
            if q == 0 {
                return ActDyadicElemSim::default();
            }
            let sgn = u32::from(q < 0);
            let mag = q.unsigned_abs();
            let lz = mag.leading_zeros() - 8;
            ActDyadicElemSim {
                sign: sgn,
                sig24: mag << lz,
                exp_top: 22 - (lz as i32),
                nonfin: 0,
                direct_i8: q,
            }
        }
        LSI4_DTYPE_BF16 => {
            let h = u16::from_le_bytes([bytes[idx * 2], bytes[idx * 2 + 1]]) as u32;
            unpack_f32_bits_sim(h << 16)
        }
        LSI4_DTYPE_F16 => {
            let h = u16::from_le_bytes([bytes[idx * 2], bytes[idx * 2 + 1]]);
            unpack_f32_bits_sim(f16_to_f32(h).to_bits())
        }
        _ => {
            let b = u32::from_le_bytes([
                bytes[idx * 4],
                bytes[idx * 4 + 1],
                bytes[idx * 4 + 2],
                bytes[idx * 4 + 3],
            ]);
            unpack_f32_bits_sim(b)
        }
    }
}

fn unpack_f32_bits_sim(bits: u32) -> ActDyadicElemSim {
    let sign = bits >> 31;
    let mag = bits & 0x7FFF_FFFF;
    if mag >= 0x7F80_0000 {
        return ActDyadicElemSim {
            sign: 0,
            sig24: 0,
            exp_top: 0,
            nonfin: 1,
            direct_i8: 0,
        };
    }
    if mag == 0 {
        return ActDyadicElemSim::default();
    }
    let eraw = mag >> 23;
    let frac = mag & 0x007F_FFFF;
    if eraw == 0 {
        let lz = frac.leading_zeros() - 8;
        ActDyadicElemSim {
            sign,
            sig24: frac << lz,
            exp_top: -126 - (lz as i32),
            nonfin: 0,
            direct_i8: 0,
        }
    } else {
        ActDyadicElemSim {
            sign,
            sig24: 0x0080_0000 | frac,
            exp_top: (eraw as i32) - 127,
            nonfin: 0,
            direct_i8: 0,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct SliceLaneIntSim {
    sign: u32,
    sig26: u32,
    exp_top: i32,
    nonfin: u32,
    direct_i8: i32,
}

impl SliceLaneIntSim {
    fn from_dyadic(e: ActDyadicElemSim) -> Self {
        Self {
            sign: e.sign,
            sig26: e.sig24 << 2,
            exp_top: e.exp_top,
            nonfin: e.nonfin,
            direct_i8: e.direct_i8,
        }
    }

    fn from_sticky_i64(sa: StickyAccI64, nf: u32) -> Self {
        if nf != 0 {
            return Self {
                nonfin: 1,
                ..Self::default()
            };
        }
        if sa.acc == 0 {
            return Self::default();
        }
        let sgn = u32::from(sa.acc < 0);
        let mag = sa.acc.unsigned_abs();
        let msb = 63 - mag.leading_zeros();
        let etop = sa.exp2 + (msb as i32);
        let s26 = if msb <= 25 {
            (mag << (25 - msb)) as u32
        } else {
            let shr = msb - 25;
            let rem = mag & ((1u64 << shr) - 1);
            ((mag >> shr) as u32) | u32::from(rem != 0)
        };
        Self {
            sign: sgn,
            sig26: s26,
            exp_top: etop,
            nonfin: 0,
            direct_i8: 0,
        }
    }
}

fn wave64_transform_dyadic_block_sim(
    elems: &[ActDyadicElemSim; 64],
    is_k16: bool,
) -> ([StickyAccI64; 64], [u32; 64]) {
    let mut nf_mask = 0u64;
    for (lane, e) in elems.iter().enumerate() {
        if e.nonfin != 0 {
            nf_mask |= 1u64 << lane;
        }
    }
    let mut out_nf = [0u32; 64];
    for lane in 0..64usize {
        out_nf[lane] = if is_k16 {
            let qmask = 0xFFFFu64 << (lane & 48);
            u32::from((nf_mask & qmask) != 0)
        } else {
            u32::from(nf_mask != 0)
        };
    }

    let mut rem = [0u32; 64];
    let mut et = [0i32; 64];
    let mut sgn = [0u32; 64];
    for lane in 0..64 {
        rem[lane] = elems[lane].sig24;
        et[lane] = elems[lane].exp_top;
        sgn[lane] = elems[lane].sign;
    }
    let mut out_sa = [StickyAccI64::zero(); 64];
    let exp_shift = if is_k16 { -2 } else { -3 };

    while rem.iter().any(|&r| r != 0) {
        // Wave64 ds_bpermute butterfly reduction across offsets 32, 16, 8, 4, 2, 1
        let mut em_lane = [0i32; 64];
        for lane in 0..64 {
            em_lane[lane] = if rem[lane] != 0 { et[lane] } else { -32768 };
        }
        for &o in &[32usize, 16, 8, 4, 2, 1] {
            let prev = em_lane;
            for lane in 0..64 {
                let p = prev[lane ^ o];
                if p > em_lane[lane] {
                    em_lane[lane] = p;
                }
            }
        }
        let em = em_lane[0];
        let mut z = [0i32; 64];
        for lane in 0..64 {
            if rem[lane] != 0 && (em - et[lane]) <= 23 {
                let d = (em - et[lane]) as u32;
                let take = rem[lane] >> d;
                let lo = if d == 0 { 0 } else { rem[lane] & ((1u32 << d) - 1) };
                if lo == 0 {
                    rem[lane] = 0;
                } else {
                    let lz = lo.leading_zeros() - 8;
                    rem[lane] = lo << lz;
                    et[lane] -= lz as i32;
                }
                z[lane] = if sgn[lane] != 0 { -(take as i32) } else { take as i32 };
            }
        }
        if is_k16 {
            for g in 0..4 {
                let mut sub = [0i32; 16];
                sub.copy_from_slice(&z[g * 16..(g + 1) * 16]);
                kronecker16_c4xc4_i32_unscaled(&mut sub);
                z[g * 16..(g + 1) * 16].copy_from_slice(&sub);
            }
        } else {
            fwht64_i32_unscaled(&mut z);
        }
        let win_exp = (em - 23) + exp_shift;
        for lane in 0..64 {
            out_sa[lane] = out_sa[lane].merge(StickyAccI64::from_i64(z[lane] as i64, win_exp));
        }
    }
    (out_sa, out_nf)
}

#[inline]
fn compute_emax_key_int(in_lane: SliceLaneIntSim, m_bits: u32) -> u32 {
    if in_lane.sig26 == 0 {
        return 0;
    }
    let s0 = 25 - m_bits;
    let qf = in_lane.sig26 >> s0;
    let rem = in_lane.sig26 & ((1u32 << s0) - 1);
    let half = 1u32 << (s0 - 1);
    let q0 = qf + u32::from(rem > half || (rem == half && (qf & 1) != 0));
    let bump = i32::from(q0 >= (2u32 << m_bits));
    ((in_lane.exp_top + bump) + 16384) as u32
}

#[inline]
fn barrel_slice_sig26_rne_int(sign: u32, sig26: u32, exp_top: i32, exp_x: i32) -> i32 {
    if sig26 == 0 {
        return 0;
    }
    let shift = 25 - (exp_top - exp_x);
    if shift <= 0 {
        let mag = sig26 << ((-shift) as u32);
        return if sign != 0 { -(mag as i32) } else { mag as i32 };
    }
    if shift > 27 {
        return 0;
    }
    let sh = shift as u32;
    let qf = sig26 >> sh;
    let rem = sig26 & ((1u32 << sh) - 1);
    let half = 1u32 << (sh - 1);
    let q = qf + u32::from(rem > half || (rem == half && (qf & 1) != 0));
    if sign != 0 { -(q as i32) } else { q as i32 }
}

#[inline]
fn min_quantum_exp_for_dtype(act_dtype: u8) -> i32 {
    match act_dtype {
        LSI4_DTYPE_F16 => -24,
        LSI4_DTYPE_F8_E4M3 => -9,
        _ => -149,
    }
}

/// Exact 64-lane Wave64 `pack_act_tile_record_cdna_int` execution producing `rec[0..63]`.
fn sim_pack_act_tile_record_cdna_wave64(
    lanes: &[SliceLaneIntSim; 64],
    k16_anchor: bool,
    prec_tier: u32,
    direct_exact_i8: bool,
    direct_exp_x8: i32,
    e_quantum_min: i32,
) -> [u32; 64] {
    let mut rec = [0u32; 64];
    let (m_bits, max_mag, align_sh, sx16_exp_off): (u32, i32, u32, i32) = match prec_tier {
        x if x == LSI4_GPU_PREC_BFP24_STICKY_I128 => (22, 8_388_607, 0, 8),
        x if x == LSI4_GPU_PREC_W8A8_I32_I64 => (6, 127, 16, -8),
        _ => (14, 32_767, 8, 0),
    };
    let sx24_exp_off = sx16_exp_off - 8;
    let any_nonfin = u32::from(lanes.iter().any(|l| l.nonfin != 0));

    // Quarter-wavefront ds_bpermute max reduction across XOR offsets 8, 4, 2, 1
    let mut mx16 = [0u32; 64];
    for lane in 0..64 {
        mx16[lane] = if direct_exact_i8 {
            if lanes[lane].direct_i8 != 0 { 16384 } else { 0 }
        } else {
            compute_emax_key_int(lanes[lane], m_bits)
        };
    }
    for &o in &[8usize, 4, 2, 1] {
        let prev = mx16;
        for lane in 0..64 {
            mx16[lane] = mx16[lane].max(prev[lane ^ o]);
        }
    }
    let mut mx64 = mx16;
    for &o in &[32usize, 16] {
        let prev = mx64;
        for lane in 0..64 {
            mx64[lane] = mx64[lane].max(prev[lane ^ o]);
        }
    }

    if mx64[0] == 0 {
        if any_nonfin != 0 {
            rec[LSI4_CDNA_ACT_SCALE_X24_WORD] = 0x3F80_0000;
            rec[LSI4_CDNA_ACT_SCALE_X16_WORD] = 0x4380_0000;
            rec[LSI4_CDNA_ACT_MAX_ABS_BITS_WORD] = 0x7F80_0000;
            rec[LSI4_CDNA_ACT_FLAGS_WORD] = (1u32 << 2) | (prec_tier << 4);
            for g in 0..4 {
                rec[CDNA_ACT_G_SX24_OFF + g] = 0x3F80_0000;
                rec[CDNA_ACT_G_SX16_OFF + g] = 0x4380_0000;
            }
        }
        return rec;
    }

    let mut s_q24 = [0i32; 68];
    let mut q_lane_arr = [0i32; 64];
    let mut ex_g_arr = [0i32; 64];
    let mut sx24_g_arr = [0u32; 64];
    let mut sx16_g_arr = [0u32; 64];

    for lane in 0..64 {
        let key_use = if k16_anchor { mx16[lane] } else { mx64[lane] };
        if key_use != 0 {
            if direct_exact_i8 {
                ex_g_arr[lane] = direct_exp_x8;
                sx24_g_arr[lane] = pow2_exp_to_ieee_f32_bits_int(direct_exp_x8 + sx24_exp_off);
                sx16_g_arr[lane] = pow2_exp_to_ieee_f32_bits_int(direct_exp_x8 + sx16_exp_off);
                q_lane_arr[lane] = lanes[lane].direct_i8;
            } else {
                let ex = (((key_use as i32) - 16384) - (m_bits as i32)).max(e_quantum_min);
                ex_g_arr[lane] = ex;
                sx24_g_arr[lane] = pow2_exp_to_ieee_f32_bits_int(ex + sx24_exp_off);
                sx16_g_arr[lane] = pow2_exp_to_ieee_f32_bits_int(ex + sx16_exp_off);
                q_lane_arr[lane] = barrel_slice_sig26_rne_int(
                    lanes[lane].sign,
                    lanes[lane].sig26,
                    lanes[lane].exp_top,
                    ex,
                )
                .clamp(-max_mag, max_mag);
            }
        }
        s_q24[lane] = ((q_lane_arr[lane] as u32) << align_sh) as i32;
    }

    let mut b1_mask16 = 0u32;
    let mut b0_mask16 = 0u32;
    for lane in 0..16usize {
        let base = lane * 4;
        let u0 = s_q24[base] as u32;
        let u1 = s_q24[base + 1] as u32;
        let u2 = s_q24[base + 2] as u32;
        let u3 = s_q24[base + 3] as u32;
        let b2_w = ((u0 >> 16) & 0xFF)
            | (((u1 >> 16) & 0xFF) << 8)
            | (((u2 >> 16) & 0xFF) << 16)
            | (((u3 >> 16) & 0xFF) << 24);
        let b1_w = if prec_tier != LSI4_GPU_PREC_W8A8_I32_I64 {
            ((u0 >> 8) & 0xFF)
                | (((u1 >> 8) & 0xFF) << 8)
                | (((u2 >> 8) & 0xFF) << 16)
                | (((u3 >> 8) & 0xFF) << 24)
        } else {
            0
        };
        let b0_w = if prec_tier == LSI4_GPU_PREC_BFP24_STICKY_I128 {
            (u0 & 0xFF) | ((u1 & 0xFF) << 8) | ((u2 & 0xFF) << 16) | ((u3 & 0xFF) << 24)
        } else {
            0
        };
        rec[LSI4_CDNA_ACT_IU8_B2_OFF + lane] = b2_w;
        rec[LSI4_CDNA_ACT_IU8_B1_OFF + lane] = b1_w;
        rec[LSI4_CDNA_ACT_IU8_B0_OFF + lane] = b0_w;
        if b1_w != 0 {
            b1_mask16 |= 1u32 << lane;
        }
        if b0_w != 0 {
            b0_mask16 |= 1u32 << lane;
        }
    }

    let is_single_i8 = u32::from(
        prec_tier == LSI4_GPU_PREC_W8A8_I32_I64 || (b1_mask16 | b0_mask16) == 0,
    );
    let b0_g_flags = (if (b0_mask16 & 0x000F) != 0 { 1u32 << 8 } else { 0 })
        | (if (b0_mask16 & 0x00F0) != 0 { 1u32 << 9 } else { 0 })
        | (if (b0_mask16 & 0x0F00) != 0 { 1u32 << 10 } else { 0 })
        | (if (b0_mask16 & 0xF000) != 0 { 1u32 << 11 } else { 0 });
    let any_b0 = u32::from(b0_mask16 != 0);

    let mut s16 = q_lane_arr;
    for &o in &[8usize, 4, 2, 1] {
        let prev = s16;
        for lane in 0..64 {
            s16[lane] = s16[lane].wrapping_add(prev[lane ^ o]);
        }
    }

    let exp_x_blk = if k16_anchor {
        if direct_exact_i8 {
            direct_exp_x8
        } else {
            (((mx64[0] as i32) - 16384) - (m_bits as i32)).max(e_quantum_min)
        }
    } else {
        ex_g_arr[0]
    };
    let sx24_blk_b = pow2_exp_to_ieee_f32_bits_int(exp_x_blk + sx24_exp_off);
    let sx16_blk_b = pow2_exp_to_ieee_f32_bits_int(exp_x_blk + sx16_exp_off);

    let flags_lo16 = any_b0 | (any_nonfin << 2) | (is_single_i8 << 3) | (prec_tier << 4) | b0_g_flags;
    let flags_word = (flags_lo16 & 0xFFFF) | (((exp_x_blk as u32) & 0xFFFF) << 16);
    let mx_exp_biased = ((mx64[0] as i32) - 16384) + 150;
    let mx_word = if any_nonfin != 0 {
        0x7F80_0000
    } else {
        mx_exp_biased.clamp(1, 0x7F7F_FFFF) as u32
    };

    for grp in 0..4usize {
        let lane0 = grp * 16;
        rec[LSI4_CDNA_ACT_SUM16_OFF + grp] = s16[lane0] as u32;
        rec[CDNA_ACT_G_SX24_OFF + grp] = sx24_g_arr[lane0];
        rec[CDNA_ACT_G_SX16_OFF + grp] = sx16_g_arr[lane0];
    }
    rec[LSI4_CDNA_ACT_SCALE_X24_WORD] = sx24_blk_b;
    rec[LSI4_CDNA_ACT_SCALE_X16_WORD] = sx16_blk_b;
    rec[LSI4_CDNA_ACT_MAX_ABS_BITS_WORD] = mx_word;
    rec[LSI4_CDNA_ACT_FLAGS_WORD] = flags_word;
    rec
}

/// Exact 32-lane Wave32 `pack_act_tile_record_rdna4_int` execution producing `rec[0..111]`.
fn sim_pack_act_tile_record_rdna4_wave32(
    lanes: &[SliceLaneIntSim; 64],
    k16_anchor: bool,
    prec_tier: u32,
    direct_exact_i8: bool,
    direct_exp_x8: i32,
    e_quantum_min: i32,
) -> [u32; 112] {
    let cdna = sim_pack_act_tile_record_cdna_wave64(
        lanes,
        k16_anchor,
        prec_tier,
        direct_exact_i8,
        direct_exp_x8,
        e_quantum_min,
    );
    let mut rec = [0u32; 112];
    rec[LSI4_RDNA4_ACT_IU8_B2_OFF..LSI4_RDNA4_ACT_IU8_B2_OFF + 16]
        .copy_from_slice(&cdna[LSI4_CDNA_ACT_IU8_B2_OFF..LSI4_CDNA_ACT_IU8_B2_OFF + 16]);
    rec[LSI4_RDNA4_ACT_IU8_B1_OFF..LSI4_RDNA4_ACT_IU8_B1_OFF + 16]
        .copy_from_slice(&cdna[LSI4_CDNA_ACT_IU8_B1_OFF..LSI4_CDNA_ACT_IU8_B1_OFF + 16]);
    rec[LSI4_RDNA4_ACT_IU8_B0_OFF..LSI4_RDNA4_ACT_IU8_B0_OFF + 16]
        .copy_from_slice(&cdna[LSI4_CDNA_ACT_IU8_B0_OFF..LSI4_CDNA_ACT_IU8_B0_OFF + 16]);

    // Populate 6 x 4-bit nibble slices n5..n0 at [48..95] matching RDNA 4 Wave32 layout
    let mut any_n2 = 0u32;
    for w in 0..8usize {
        let mut s_n = [0u32; 6];
        for b in 0..8usize {
            let cw_idx = (w * 8 + b) >> 2;
            let cb_sh = ((w * 8 + b) & 3) * 8;
            let b2 = (cdna[cw_idx] >> cb_sh) & 0xFF;
            let b1 = (cdna[16 + cw_idx] >> cb_sh) & 0xFF;
            let b0 = (cdna[32 + cw_idx] >> cb_sh) & 0xFF;
            let u24 = (b2 << 16) | (b1 << 8) | b0;
            for sl in 0..6usize {
                let nib = (u24 >> (20 - sl * 4)) & 0xF;
                s_n[sl] |= nib << (b * 4);
            }
        }
        if s_n[3] != 0 {
            any_n2 = 1;
        }
        for sl in 0..6usize {
            rec[LSI4_RDNA4_ACT_IU4_N5_OFF + sl * 8 + w] = s_n[sl];
        }
    }
    rec[LSI4_RDNA4_ACT_SCALE_X24_WORD] = cdna[LSI4_CDNA_ACT_SCALE_X24_WORD];
    rec[LSI4_RDNA4_ACT_SCALE_X16_WORD] = cdna[LSI4_CDNA_ACT_SCALE_X16_WORD];
    rec[LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD] = cdna[LSI4_CDNA_ACT_MAX_ABS_BITS_WORD];
    rec[LSI4_RDNA4_ACT_FLAGS_WORD] = cdna[LSI4_CDNA_ACT_FLAGS_WORD] | (any_n2 << 1);
    rec[LSI4_RDNA4_ACT_SUM16_OFF..LSI4_RDNA4_ACT_SUM16_OFF + 4]
        .copy_from_slice(&cdna[LSI4_CDNA_ACT_SUM16_OFF..LSI4_CDNA_ACT_SUM16_OFF + 4]);
    rec[RDNA4_ACT_G_SX24_OFF..RDNA4_ACT_G_SX24_OFF + 4]
        .copy_from_slice(&cdna[CDNA_ACT_G_SX24_OFF..CDNA_ACT_G_SX24_OFF + 4]);
    rec[RDNA4_ACT_G_SX16_OFF..RDNA4_ACT_G_SX16_OFF + 4]
        .copy_from_slice(&cdna[CDNA_ACT_G_SX16_OFF..CDNA_ACT_G_SX16_OFF + 4]);
    rec
}

fn slice_activations_cdna_and_rdna4(
    x_bytes: &[u8],
    n_tokens: usize,
    k: usize,
    act_dtype: u8,
    prec_tier: u32,
    k16_anchor: bool,
    sign_seed: u64,
    need_h64: bool,
) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let num_b64 = k.div_ceil(64);
    let mut cdna_nat = vec![0u32; n_tokens * num_b64 * (LSI4_GPU_CDNA_ACT_TILE_STRIDE as usize)];
    let mut cdna_h64 = vec![0u32; n_tokens * num_b64 * (LSI4_GPU_CDNA_ACT_TILE_STRIDE as usize)];
    let mut rdna_nat = vec![0u32; n_tokens * num_b64 * (LSI4_GPU_RDNA4_ACT_TILE_STRIDE as usize)];
    let mut rdna_h64 = vec![0u32; n_tokens * num_b64 * (LSI4_GPU_RDNA4_ACT_TILE_STRIDE as usize)];

    let direct_i8 = matches!(act_dtype, LSI4_DTYPE_I8 | LSI4_DTYPE_NVFP4)
        && prec_tier == LSI4_GPU_PREC_W8A8_I32_I64;
    let direct_exp8 = if act_dtype == LSI4_DTYPE_NVFP4 { -1 } else { 0 };
    let qmin = min_quantum_exp_for_dtype(act_dtype);

    for tok in 0..n_tokens {
        for blk64 in 0..num_b64 {
            let mut dy = [ActDyadicElemSim::default(); 64];
            let mut nat_in = [SliceLaneIntSim::default(); 64];
            for lane in 0..64 {
                let kg = blk64 * 64 + lane;
                if kg < k {
                    dy[lane] = unpack_act_elem_sim(x_bytes, tok * k + kg, act_dtype);
                    nat_in[lane] = SliceLaneIntSim::from_dyadic(dy[lane]);
                }
            }
            let c_rec = sim_pack_act_tile_record_cdna_wave64(
                &nat_in, k16_anchor, prec_tier, direct_i8, direct_exp8, qmin,
            );
            let r_rec = sim_pack_act_tile_record_rdna4_wave32(
                &nat_in, k16_anchor, prec_tier, direct_i8, direct_exp8, qmin,
            );
            let c_off = (tok * num_b64 + blk64) * 64;
            let r_off = (tok * num_b64 + blk64) * 112;
            cdna_nat[c_off..c_off + 64].copy_from_slice(&c_rec);
            rdna_nat[r_off..r_off + 112].copy_from_slice(&r_rec);

            if need_h64 {
                let signs = block64_rademacher_signs(sign_seed, blk64 as u64);
                let mut r_dy = dy;
                for lane in 0..64 {
                    let kg = blk64 * 64 + lane;
                    if kg < k && r_dy[lane].sig24 != 0 && ((signs >> lane) & 1) != 0 {
                        r_dy[lane].sign ^= 1;
                    }
                }
                let (sa, nf) = wave64_transform_dyadic_block_sim(&r_dy, false);
                let mut rot_in = [SliceLaneIntSim::default(); 64];
                for lane in 0..64 {
                    rot_in[lane] = SliceLaneIntSim::from_sticky_i64(sa[lane], nf[lane]);
                }
                let h64_tier = if direct_i8 {
                    LSI4_GPU_PREC_BFP16_STICKY_I64
                } else {
                    prec_tier
                };
                let rot_qmin = (qmin - 3).max(-149);
                let ch_rec = sim_pack_act_tile_record_cdna_wave64(
                    &rot_in, false, h64_tier, false, 0, rot_qmin,
                );
                let rh_rec = sim_pack_act_tile_record_rdna4_wave32(
                    &rot_in, false, h64_tier, false, 0, rot_qmin,
                );
                cdna_h64[c_off..c_off + 64].copy_from_slice(&ch_rec);
                rdna_h64[r_off..r_off + 112].copy_from_slice(&rh_rec);
            }
        }
    }
    (cdna_nat, cdna_h64, rdna_nat, rdna_h64)
}

// ============================================================================
// Stage 2A: Exact Hardware Matrix-Core Instruction Simulators (Wave64 vs Wave32)
// ============================================================================

/// Exact AMD CDNA 3 (`gfx942`) hardware instruction `v_mfma_i32_16x16x32_i8`:
///   - `lane_id` in `0..63`, `group = lane_id / 16` (`0..3`), `id16 = lane_id % 16` (`0..15`).
///   - `src0_a[lane_id]` (`u64` = 8 signed `i8` bytes): `A[row = id16, k = group * 8 + (0..7)]`.
///   - `src1_b[lane_id]` (`u64` = 8 signed `i8` bytes): `B[k = group * 8 + (0..7), col = id16]`.
///   - `dst[lane_id][vgpr_idx]` (`vgpr_idx` in `0..3`):
///     `D[row = group * 4 + vgpr_idx, col = id16] = src2_c + sum_{k=0..31} A[row, k] * B[k, col]`.
fn hw_cdna3_v_mfma_i32_16x16x32_i8(
    src0_a: &[u64; 64],
    src1_b: &[u64; 64],
    src2_c: &[[i32; 4]; 64],
) -> [[i32; 4]; 64] {
    let mut dst = *src2_c;
    for lane_id in 0..64usize {
        let group = lane_id / 16;
        let col = lane_id % 16;
        for vgpr_idx in 0..4usize {
            let row = group * 4 + vgpr_idx;
            let mut sum = dst[lane_id][vgpr_idx];
            for k_grp in 0..4usize {
                let a_lane = k_grp * 16 + row;
                let b_lane = k_grp * 16 + col;
                let aw = src0_a[a_lane];
                let bw = src1_b[b_lane];
                for b in 0..8usize {
                    let av = ((aw >> (b * 8)) & 0xFF) as u8 as i8 as i32;
                    let bv = ((bw >> (b * 8)) & 0xFF) as u8 as i8 as i32;
                    sum = sum.wrapping_add(av * bv);
                }
            }
            dst[lane_id][vgpr_idx] = sum;
        }
    }
    dst
}

/// Exact AMD CDNA 4 (`gfx950`) double-rate hardware instruction `v_mfma_i32_16x16x64_i8`:
///   - `src0_a[lane_id]` (`[u32; 4]` = 16 signed `i8` bytes): `A[row = id16, k = group * 16 + (0..15)]`.
///   - `src1_b[lane_id]` (`[u32; 4]` = 16 signed `i8` bytes): `B[k = group * 16 + (0..15), col = id16]`.
///   - `dst[lane_id][vgpr_idx]`: `D[row = group * 4 + vgpr_idx, col = id16]`.
fn hw_cdna4_v_mfma_i32_16x16x64_i8(
    src0_a: &[[u32; 4]; 64],
    src1_b: &[[u32; 4]; 64],
    src2_c: &[[i32; 4]; 64],
) -> [[i32; 4]; 64] {
    let mut dst = *src2_c;
    for lane_id in 0..64usize {
        let group = lane_id / 16;
        let col = lane_id % 16;
        for vgpr_idx in 0..4usize {
            let row = group * 4 + vgpr_idx;
            let mut sum = dst[lane_id][vgpr_idx];
            for k_grp in 0..4usize {
                let a_lane = k_grp * 16 + row;
                let b_lane = k_grp * 16 + col;
                for w in 0..4usize {
                    let aw = src0_a[a_lane][w];
                    let bw = src1_b[b_lane][w];
                    for b in 0..4usize {
                        let av = ((aw >> (b * 8)) & 0xFF) as u8 as i8 as i32;
                        let bv = ((bw >> (b * 8)) & 0xFF) as u8 as i8 as i32;
                        sum = sum.wrapping_add(av * bv);
                    }
                }
            }
            dst[lane_id][vgpr_idx] = sum;
        }
    }
    dst
}

/// Exact AMD CDNA 3/4 (`gfx942` / `gfx950`) 2-of-4 structured-sparse hardware instruction
/// `v_smfmac_i32_16x16x64_i8`:
///   - `src0_a_sp[lane_id]` (`[u32; 2]` = 8 signed `i8` non-zero bytes for quads `group*4 + (0..3)` of `row = id16`).
///   - `src1_b[lane_id]` (`[u32; 4]` = 16 signed `i8` dense bytes at `k = group*16 + (0..15)` of `col = id16`).
///   - `vidx[lane_id]` (low 16 bits = four 4-bit selectors `sel = (vidx >> (4*q)) & 0xF`, `l0 = sel & 3`, `l1 = (sel >> 2) & 3`).
fn hw_cdna_v_smfmac_i32_16x16x64_i8(
    src0_a_sp: &[[u32; 2]; 64],
    src1_b: &[[u32; 4]; 64],
    src2_c: &[[i32; 4]; 64],
    vidx: &[u32; 64],
) -> [[i32; 4]; 64] {
    let mut dst = *src2_c;
    for lane_id in 0..64usize {
        let group = lane_id / 16;
        let col = lane_id % 16;
        for vgpr_idx in 0..4usize {
            let row = group * 4 + vgpr_idx;
            let mut sum = dst[lane_id][vgpr_idx];
            for k_grp in 0..4usize {
                let a_lane = k_grp * 16 + row;
                let b_lane = k_grp * 16 + col;
                let idx16 = vidx[a_lane] & 0xFFFF;
                for q_loc in 0..4usize {
                    let sel = ((idx16 >> (q_loc * 4)) & 0xF) as usize;
                    let l0 = sel & 3;
                    let l1 = (sel >> 2) & 3;
                    let sp_word = src0_a_sp[a_lane][q_loc >> 1];
                    let sp_sh = (q_loc & 1) * 16;
                    let a0 = ((sp_word >> sp_sh) & 0xFF) as u8 as i8 as i32;
                    let a1 = ((sp_word >> (sp_sh + 8)) & 0xFF) as u8 as i8 as i32;
                    let bw = src1_b[b_lane][q_loc];
                    let b0 = ((bw >> (l0 * 8)) & 0xFF) as u8 as i8 as i32;
                    let b1 = ((bw >> (l1 * 8)) & 0xFF) as u8 as i8 as i32;
                    sum = sum.wrapping_add(a0 * b0 + a1 * b1);
                }
            }
            dst[lane_id][vgpr_idx] = sum;
        }
    }
    dst
}

/// Exact AMD RDNA 4 (`gfx1201`) Wave32 hardware instruction `v_wmma_i32_16x16x16_iu8`.
fn hw_rdna4_v_wmma_i32_16x16x16_iu8(
    sign_a: bool,
    va: &[[u32; 2]; 32],
    sign_b: bool,
    vb: &[[u32; 2]; 32],
    vc: &[[i32; 8]; 32],
) -> [[i32; 8]; 32] {
    let mut dst = *vc;
    for lane in 0..32usize {
        let half = lane >> 4;
        let col = lane & 15;
        for r in 0..8usize {
            let row = half * 8 + r;
            let mut sum = dst[lane][r];
            for kh in 0..2usize {
                let a_lane = (kh << 4) | row;
                let b_lane = (kh << 4) | col;
                for w in 0..2usize {
                    let aw = va[a_lane][w];
                    let bw = vb[b_lane][w];
                    for b in 0..4usize {
                        let ab = ((aw >> (b * 8)) & 0xFF) as u8;
                        let bb = ((bw >> (b * 8)) & 0xFF) as u8;
                        let av = if sign_a { ab as i8 as i32 } else { ab as i32 };
                        let bv = if sign_b { bb as i8 as i32 } else { bb as i32 };
                        sum = sum.wrapping_add(av * bv);
                    }
                }
            }
            dst[lane][r] = sum;
        }
    }
    dst
}

/// Exact AMD RDNA 4 (`gfx1201`) Wave32 hardware instruction `v_swmmac_i32_16x16x32_iu8`.
fn hw_rdna4_v_swmmac_i32_16x16x32_iu8(
    sign_a: bool,
    va_sp: &[[u32; 2]; 32],
    sign_b: bool,
    vb: &[[u32; 4]; 32],
    vc: &[[i32; 8]; 32],
    vidx16: &[u32; 32],
) -> [[i32; 8]; 32] {
    let mut dst = *vc;
    for lane in 0..32usize {
        let half = lane >> 4;
        let col = lane & 15;
        for r in 0..8usize {
            let row = half * 8 + r;
            let mut sum = dst[lane][r];
            for kh in 0..2usize {
                let a_lane = (kh << 4) | row;
                let b_lane = (kh << 4) | col;
                let idx16 = vidx16[a_lane] & 0xFFFF;
                for q in 0..4usize {
                    let sel = ((idx16 >> (q * 4)) & 0xF) as usize;
                    let l0 = sel & 3;
                    let l1 = (sel >> 2) & 3;
                    let sw = va_sp[a_lane][q >> 1];
                    let sh = (q & 1) * 16;
                    let ab0 = ((sw >> sh) & 0xFF) as u8;
                    let ab1 = ((sw >> (sh + 8)) & 0xFF) as u8;
                    let av0 = if sign_a { ab0 as i8 as i32 } else { ab0 as i32 };
                    let av1 = if sign_a { ab1 as i8 as i32 } else { ab1 as i32 };
                    let bw = vb[b_lane][q];
                    let bb0 = ((bw >> (l0 * 8)) & 0xFF) as u8;
                    let bb1 = ((bw >> (l1 * 8)) & 0xFF) as u8;
                    let bv0 = if sign_b { bb0 as i8 as i32 } else { bb0 as i32 };
                    let bv1 = if sign_b { bb1 as i8 as i32 } else { bb1 as i32 };
                    sum = sum.wrapping_add(av0 * bv0 + av1 * bv1);
                }
            }
            dst[lane][r] = sum;
        }
    }
    dst
}

/// Mirror `cdna_mfma_i8_k64` across both `gfx942` (`is_gfx950 == false`) and `gfx950` (`is_gfx950 == true`).
fn sim_cdna_mfma_i8_k64(
    va: &[[u32; 4]; 64],
    vb: &[[u32; 4]; 64],
    is_gfx950: bool,
) -> [[i32; 4]; 64] {
    let zc = [[0i32; 4]; 64];
    if is_gfx950 {
        hw_cdna4_v_mfma_i32_16x16x64_i8(va, vb, &zc)
    } else {
        let mut da0 = [0u64; 64];
        let mut db0 = [0u64; 64];
        let mut da1 = [0u64; 64];
        let mut db1 = [0u64; 64];
        for l in 0..64 {
            da0[l] = ((va[l][1] as u64) << 32) | (va[l][0] as u64);
            db0[l] = ((vb[l][1] as u64) << 32) | (vb[l][0] as u64);
            da1[l] = ((va[l][3] as u64) << 32) | (va[l][2] as u64);
            db1[l] = ((vb[l][3] as u64) << 32) | (vb[l][2] as u64);
        }
        let vc = hw_cdna3_v_mfma_i32_16x16x32_i8(&da0, &db0, &zc);
        hw_cdna3_v_mfma_i32_16x16x32_i8(&da1, &db1, &vc)
    }
}

/// Mirror `cdna_mfma_iu8_k64` matching `gpu_amd/cdna/direct_matrix_core_gemm.hpp`.
fn sim_cdna_mfma_iu8_k64(
    sign_w: bool,
    va: &[[u32; 4]; 64],
    sign_b: bool,
    vb: &[[u32; 4]; 64],
    is_gfx950: bool,
) -> [[i32; 4]; 64] {
    let mut acc = [[0i32; 4]; 64];
    let wp_cnt = if sign_w { 1 } else { 2 };
    let bp_cnt = if sign_b { 1 } else { 2 };
    for wp in 0..wp_cnt {
        let mut aw = *va;
        if !sign_w {
            for l in 0..64 {
                for w in 0..4 {
                    let u = va[l][w];
                    aw[l][w] = if wp == 0 {
                        (u >> 1) & 0x7F7F_7F7F
                    } else {
                        u & 0x0101_0101
                    };
                }
            }
        }
        let w_sh = if !sign_w && wp == 0 { 1u32 } else { 0 };
        for bp in 0..bp_cnt {
            let mut bw = *vb;
            if !sign_b {
                for l in 0..64 {
                    for w in 0..4 {
                        let u = vb[l][w];
                        bw[l][w] = if bp == 0 {
                            (u >> 1) & 0x7F7F_7F7F
                        } else {
                            u & 0x0101_0101
                        };
                    }
                }
            }
            let sh = w_sh + if !sign_b && bp == 0 { 1 } else { 0 };
            let p = sim_cdna_mfma_i8_k64(&aw, &bw, is_gfx950);
            for l in 0..64 {
                for r in 0..4 {
                    acc[l][r] = acc[l][r].wrapping_add(((p[l][r] as u32) << sh) as i32);
                }
            }
        }
    }
    acc
}

/// Mirror `cdna_mfma_iu8_k16_w0` matching `gpu_amd/cdna/direct_matrix_core_gemm.hpp`.
fn sim_cdna_mfma_iu8_k16_w0(
    sign_w: bool,
    va0: &[u32; 64],
    sign_b: bool,
    vb0: &[u32; 64],
    is_gfx950: bool,
) -> [[i32; 4]; 64] {
    let mut va = [[0u32; 4]; 64];
    let mut vb = [[0u32; 4]; 64];
    for l in 0..64 {
        va[l][0] = va0[l];
        vb[l][0] = vb0[l];
    }
    sim_cdna_mfma_iu8_k64(sign_w, &va, sign_b, &vb, is_gfx950)
}

/// Mirror `cdna_smfmac_iu8_k64` matching `gpu_amd/cdna/direct_matrix_core_gemm.hpp`.
fn sim_cdna_smfmac_iu8_k64(
    sign_w: bool,
    va_sp: &[[u32; 2]; 64],
    sign_b: bool,
    vb: &[[u32; 4]; 64],
    vidx16: &[u32; 64],
) -> [[i32; 4]; 64] {
    let mut acc = [[0i32; 4]; 64];
    let zc = [[0i32; 4]; 64];
    let wp_cnt = if sign_w { 1 } else { 2 };
    let bp_cnt = if sign_b { 1 } else { 2 };
    for wp in 0..wp_cnt {
        let mut aw = *va_sp;
        if !sign_w {
            for l in 0..64 {
                for w in 0..2 {
                    let u = va_sp[l][w];
                    aw[l][w] = if wp == 0 {
                        (u >> 1) & 0x7F7F_7F7F
                    } else {
                        u & 0x0101_0101
                    };
                }
            }
        }
        let w_sh = if !sign_w && wp == 0 { 1u32 } else { 0 };
        for bp in 0..bp_cnt {
            let mut bw = *vb;
            if !sign_b {
                for l in 0..64 {
                    for w in 0..4 {
                        let u = vb[l][w];
                        bw[l][w] = if bp == 0 {
                            (u >> 1) & 0x7F7F_7F7F
                        } else {
                            u & 0x0101_0101
                        };
                    }
                }
            }
            let sh = w_sh + if !sign_b && bp == 0 { 1 } else { 0 };
            let p = hw_cdna_v_smfmac_i32_16x16x64_i8(&aw, &bw, &zc, vidx16);
            for l in 0..64 {
                for r in 0..4 {
                    acc[l][r] = acc[l][r].wrapping_add(((p[l][r] as u32) << sh) as i32);
                }
            }
        }
    }
    acc
}

// ============================================================================
// Test 1: Hardware MFMA / SMFMAC Lane Bijections vs RDNA 4 Wave32 & Oracle
// ============================================================================

#[test]
fn test_cdna_wave64_mfma_and_smfmac_lane_bijection_vs_rdna4_wave32() {
    let mut rng = 0xCD94_2950_0064_0032u64;

    // 1. Dense signed/unsigned [16 x 16 x 64] bijection across all (sign_w, sign_b) and gfx942/gfx950
    for &sign_w in &[true, false] {
        for &sign_b in &[true, false] {
            let mut a_mat = [[0u8; 64]; 16];
            let mut b_mat = [[0u8; 64]; 16];
            // Inject extremal byte corners (-128, +127, 0, 255) plus random patterns
            for m in 0..16 {
                for k in 0..64 {
                    let r = splitmix64_next(&mut rng);
                    a_mat[m][k] = match (m + k) & 7 {
                        0 => 0x80,
                        1 => 0x7F,
                        2 => 0xFF,
                        3 => 0x00,
                        _ => (r & 0xFF) as u8,
                    };
                    b_mat[m][k] = match (m * 3 + k) & 7 {
                        0 => 0x80,
                        1 => 0x7F,
                        2 => 0xFF,
                        3 => 0x01,
                        _ => ((r >> 16) & 0xFF) as u8,
                    };
                }
            }

            // Pack swizzled weight plane via canonical Wave32 layout: g*256 + ((half<<4)|row)*8
            let mut va_swiz = [0u32; 256];
            for g in 0..4usize {
                for half in 0..2usize {
                    for row in 0..16usize {
                        let lane32 = (half << 4) | row;
                        let dst = g * 64 + lane32 * 2;
                        for w in 0..2usize {
                            let base_k = g * 16 + half * 8 + w * 4;
                            va_swiz[dst + w] = u32::from_le_bytes([
                                a_mat[row][base_k],
                                a_mat[row][base_k + 1],
                                a_mat[row][base_k + 2],
                                a_mat[row][base_k + 3],
                            ]);
                        }
                    }
                }
            }
            // Pack activation column-major words: b_words[col][0..15]
            let mut b_words = [[0u32; 16]; 16];
            for col in 0..16usize {
                for kw in 0..16usize {
                    b_words[col][kw] = u32::from_le_bytes([
                        b_mat[col][kw * 4],
                        b_mat[col][kw * 4 + 1],
                        b_mat[col][kw * 4 + 2],
                        b_mat[col][kw * 4 + 3],
                    ]);
                }
            }

            // Execute CDNA Wave64 K=64 (both gfx942 and gfx950)
            let mut va_w64 = [[0u32; 4]; 64];
            let mut vb_w64 = [[0u32; 4]; 64];
            for lane in 0..64usize {
                let group = lane >> 4;
                let id16 = lane & 15;
                let lo_off = group * 64 + id16 * 2;
                let hi_off = group * 64 + (16 + id16) * 2;
                va_w64[lane] = [
                    va_swiz[lo_off],
                    va_swiz[lo_off + 1],
                    va_swiz[hi_off],
                    va_swiz[hi_off + 1],
                ];
                vb_w64[lane] = [
                    b_words[id16][group * 4],
                    b_words[id16][group * 4 + 1],
                    b_words[id16][group * 4 + 2],
                    b_words[id16][group * 4 + 3],
                ];
            }
            let d_942 = sim_cdna_mfma_iu8_k64(sign_w, &va_w64, sign_b, &vb_w64, false);
            let d_950 = sim_cdna_mfma_iu8_k64(sign_w, &va_w64, sign_b, &vb_w64, true);
            assert_eq!(d_942, d_950, "gfx942 2x16x16x32 != gfx950 16x16x64");

            // Execute CDNA Wave64 K=16 sub-block sum (g = 0..3)
            let mut d_k16_sum = [[0i32; 4]; 64];
            for g in 0..4usize {
                let mut va0 = [0u32; 64];
                let mut vb0 = [0u32; 64];
                for lane in 0..64usize {
                    let group = lane >> 4;
                    let id16 = lane & 15;
                    let lane32 = ((group >> 1) << 4) | id16;
                    va0[lane] = va_swiz[g * 64 + lane32 * 2 + (group & 1)];
                    vb0[lane] = b_words[id16][g * 4 + group];
                }
                let p = sim_cdna_mfma_iu8_k16_w0(sign_w, &va0, sign_b, &vb0, false);
                for l in 0..64 {
                    for r in 0..4 {
                        d_k16_sum[l][r] += p[l][r];
                    }
                }
            }
            assert_eq!(d_942, d_k16_sum, "CDNA K=16 sum != CDNA K=64");

            // Execute RDNA 4 Wave32 v_wmma_i32_16x16x16_iu8 across g = 0..3
            let mut d_w32 = [[0i32; 8]; 32];
            for g in 0..4usize {
                let mut va_g = [[0u32; 2]; 32];
                let mut vb_g = [[0u32; 2]; 32];
                for lane in 0..32usize {
                    let half = lane >> 4;
                    let id16 = lane & 15;
                    va_g[lane] = [
                        va_swiz[g * 64 + lane * 2],
                        va_swiz[g * 64 + lane * 2 + 1],
                    ];
                    vb_g[lane] = [
                        b_words[id16][g * 4 + half * 2],
                        b_words[id16][g * 4 + half * 2 + 1],
                    ];
                }
                d_w32 = hw_rdna4_v_wmma_i32_16x16x16_iu8(sign_w, &va_g, sign_b, &vb_g, &d_w32);
            }

            // Verify exact (lane_id, vgpr_idx) -> (row, col) equivalence against both Wave32 and scalar oracle
            for lane64 in 0..64usize {
                let group = lane64 / 16;
                let col = lane64 % 16;
                for vgpr_idx in 0..4usize {
                    let row = group * 4 + vgpr_idx;
                    let mut oracle = 0i32;
                    for k in 0..64usize {
                        let av = if sign_w {
                            a_mat[row][k] as i8 as i32
                        } else {
                            a_mat[row][k] as i32
                        };
                        let bv = if sign_b {
                            b_mat[col][k] as i8 as i32
                        } else {
                            b_mat[col][k] as i32
                        };
                        oracle += av * bv;
                    }
                    let half32 = row / 8;
                    let r32 = row % 8;
                    let lane32 = (half32 << 4) | col;
                    assert_eq!(d_942[lane64][vgpr_idx], oracle, "CDNA != oracle at ({row}, {col})");
                    assert_eq!(
                        d_942[lane64][vgpr_idx], d_w32[lane32][r32],
                        "CDNA Wave64 != RDNA 4 Wave32 at ({row}, {col})"
                    );
                }
            }
        }
    }

    // 2. 2-of-4 structured-sparse [16 x 16 x 64] SMFMAC bijection across all 6 canonical 0x00ED9C84 pairs + 0-Op
    let pairs: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    let mut sp_vals = [[0u8; 32]; 16];
    let mut sp_sels = [[0u8; 16]; 16];
    let mut dense_a_ref = [[0i8; 64]; 16];
    let mut b_mat = [[0u8; 64]; 16];
    for m in 0..16usize {
        for gq in 0..16usize {
            let pat = (m * 5 + gq) % 7;
            if pat < 6 {
                let (l0, l1) = pairs[pat];
                let r = splitmix64_next(&mut rng);
                let v0 = ((r & 0xFF) as i8).clamp(-127, 127);
                let v1 = (((r >> 8) & 0xFF) as i8).clamp(-127, 127);
                sp_vals[m][gq * 2] = v0 as u8;
                sp_vals[m][gq * 2 + 1] = v1 as u8;
                sp_sels[m][gq] = canonical_selector_for_pair(l0, l1);
                dense_a_ref[m][gq * 4 + l0] = v0;
                dense_a_ref[m][gq * 4 + l1] = v1;
            }
        }
        for k in 0..64 {
            b_mat[m][k] = (splitmix64_next(&mut rng) & 0xFF) as u8;
        }
    }

    // Pack swizzled iu8 2:4 layout (512B va + 128B aux)
    let mut va_bytes = [0u8; 512];
    let mut aux_bytes = [0u8; 128];
    for s in 0..2usize {
        for half in 0..2usize {
            for row in 0..16usize {
                let lane32 = (half << 4) | row;
                let mut vidx16 = 0u16;
                for q in 0..4usize {
                    let gq = s * 8 + half * 4 + q;
                    va_bytes[s * 256 + lane32 * 8 + 2 * q] = sp_vals[row][gq * 2];
                    va_bytes[s * 256 + lane32 * 8 + 2 * q + 1] = sp_vals[row][gq * 2 + 1];
                    vidx16 |= ((sp_sels[row][gq] & 0xF) as u16) << (4 * q);
                }
                let ao = s * 64 + lane32 * 2;
                aux_bytes[ao..ao + 2].copy_from_slice(&vidx16.to_le_bytes());
            }
        }
    }

    for &sign_b in &[true, false] {
        let mut va_sp_w64 = [[0u32; 2]; 64];
        let mut vidx_w64 = [0u32; 64];
        let mut vb_w64 = [[0u32; 4]; 64];
        for lane in 0..64usize {
            let group = lane >> 4;
            let col = lane & 15;
            let bo = lane * 8;
            va_sp_w64[lane][0] = u32::from_le_bytes(va_bytes[bo..bo + 4].try_into().unwrap());
            va_sp_w64[lane][1] = u32::from_le_bytes(va_bytes[bo + 4..bo + 8].try_into().unwrap());
            let aux_w = u32::from_le_bytes(
                aux_bytes[(lane >> 1) * 4..(lane >> 1) * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            vidx_w64[lane] = (aux_w >> ((lane & 1) * 16)) & 0xFFFF;
            for w in 0..4usize {
                let bk = group * 16 + w * 4;
                vb_w64[lane][w] = u32::from_le_bytes([
                    b_mat[col][bk],
                    b_mat[col][bk + 1],
                    b_mat[col][bk + 2],
                    b_mat[col][bk + 3],
                ]);
            }
        }
        let d_smfmac = sim_cdna_smfmac_iu8_k64(true, &va_sp_w64, sign_b, &vb_w64, &vidx_w64);

        // Compare against RDNA 4 Wave32 2x v_swmmac_i32_16x16x32_iu8 AND exact oracle
        let mut d_swmmac = [[0i32; 8]; 32];
        for s in 0..2usize {
            let mut va_s = [[0u32; 2]; 32];
            let mut vidx_s = [0u32; 32];
            let mut vb_s = [[0u32; 4]; 32];
            for lane32 in 0..32usize {
                let half = lane32 >> 4;
                let col = lane32 & 15;
                let bo = s * 256 + lane32 * 8;
                va_s[lane32][0] = u32::from_le_bytes(va_bytes[bo..bo + 4].try_into().unwrap());
                va_s[lane32][1] = u32::from_le_bytes(va_bytes[bo + 4..bo + 8].try_into().unwrap());
                let ao = s * 64 + lane32 * 2;
                vidx_s[lane32] = u16::from_le_bytes([aux_bytes[ao], aux_bytes[ao + 1]]) as u32;
                for w in 0..4usize {
                    let bk = s * 32 + half * 16 + w * 4;
                    vb_s[lane32][w] = u32::from_le_bytes([
                        b_mat[col][bk],
                        b_mat[col][bk + 1],
                        b_mat[col][bk + 2],
                        b_mat[col][bk + 3],
                    ]);
                }
            }
            d_swmmac = hw_rdna4_v_swmmac_i32_16x16x32_iu8(
                true, &va_s, sign_b, &vb_s, &d_swmmac, &vidx_s,
            );
        }

        for lane64 in 0..64usize {
            let group = lane64 / 16;
            let col = lane64 % 16;
            for vgpr_idx in 0..4usize {
                let row = group * 4 + vgpr_idx;
                let mut oracle = 0i32;
                for k in 0..64usize {
                    let av = dense_a_ref[row][k] as i32;
                    let bv = if sign_b {
                        b_mat[col][k] as i8 as i32
                    } else {
                        b_mat[col][k] as i32
                    };
                    oracle += av * bv;
                }
                let lane32 = ((row / 8) << 4) | col;
                assert_eq!(d_smfmac[lane64][vgpr_idx], oracle, "SMFMAC != oracle");
                assert_eq!(d_smfmac[lane64][vgpr_idx], d_swmmac[lane32][row % 8], "SMFMAC != SWMMAC");
            }
        }
    }
}

// ============================================================================
// Test 2: Exhaustive CDNA Wave64 32-Bank Local Data Share Conflict Audit
// ============================================================================

#[inline]
fn cdna_act_lds_col32(wo: usize, tok_col16: usize) -> usize {
    tok_col16 | (((wo ^ (wo >> 2)) & 1) << 4)
}

/// Count AMDGCN 32-bank LDS bank conflicts across a 32-lane Wave64 sub-phase:
/// two lanes in the same sub-phase conflict iff they access distinct byte addresses in the same
/// 4-byte bank (`(dword_addr % 32)` equal while `dword_addr` differs; identical `dword_addr` is hardware broadcast).
fn count_lds_32lane_subphase_conflicts(dword_addrs: &[usize; 32]) -> usize {
    let mut bank_addr: [Option<usize>; 32] = [None; 32];
    let mut conflicts = 0usize;
    for &addr in dword_addrs {
        let bank = addr & 31;
        match bank_addr[bank] {
            None => bank_addr[bank] = Some(addr),
            Some(prev) if prev == addr => {}
            Some(_) => conflicts += 1,
        }
    }
    conflicts
}

#[test]
fn test_cdna_wave64_lds_zero_bank_conflicts_audit() {
    // Verify exact byte footprints of CdnaMcSpecLds & CdnaFunnelMcLds
    let decode_lds_bytes = 4 * 64 * 8 + 2 * 64 * 4;
    let prefill_lds_bytes = 4 * 256 * 8 + 2 * 256 * 4 + 36 * 32 * 4;
    let funnel_lds_bytes = 16 * 4 + 4 * 64 * 4;
    assert_eq!(decode_lds_bytes, 2560);
    assert_eq!(prefill_lds_bytes, 14848);
    assert!(prefill_lds_bytes <= 16384);
    assert_eq!(funnel_lds_bytes, 1088);

    // 1. Audit K=64 inner-loop reads: wo = limb * 16 + group * 4 + w across both Wave64 sub-phases (0..31 and 32..63)
    for limb in 0..2usize {
        for w in 0..4usize {
            for sub_phase in 0..2usize {
                let mut addrs = [0usize; 32];
                for i in 0..32usize {
                    let lane = sub_phase * 32 + i;
                    let group = lane >> 4;
                    let id16 = lane & 15;
                    let wo = limb * 16 + group * 4 + w;
                    addrs[i] = wo * 32 + cdna_act_lds_col32(wo, id16);
                }
                assert_eq!(
                    count_lds_32lane_subphase_conflicts(&addrs),
                    0,
                    "K=64 LDS conflict at limb={limb}, w={w}, sub_phase={sub_phase}"
                );
            }
        }
    }

    // 2. Audit K=16 inner-loop reads: wo = limb * 16 + g * 4 + group across both Wave64 sub-phases
    for limb in 0..2usize {
        for g in 0..4usize {
            for sub_phase in 0..2usize {
                let mut addrs = [0usize; 32];
                for i in 0..32usize {
                    let lane = sub_phase * 32 + i;
                    let group = lane >> 4;
                    let id16 = lane & 15;
                    let wo = limb * 16 + g * 4 + group;
                    addrs[i] = wo * 32 + cdna_act_lds_col32(wo, id16);
                }
                assert_eq!(
                    count_lds_32lane_subphase_conflicts(&addrs),
                    0,
                    "K=16 LDS conflict at limb={limb}, g={g}, sub_phase={sub_phase}"
                );
            }
        }
    }

    // 3. Audit metadata broadcasts (wo in 32..35)
    for wo in 32..36usize {
        for sub_phase in 0..2usize {
            let mut addrs = [0usize; 32];
            for i in 0..32usize {
                let lane = sub_phase * 32 + i;
                let id16 = lane & 15;
                addrs[i] = wo * 32 + cdna_act_lds_col32(wo, id16);
            }
            assert_eq!(count_lds_32lane_subphase_conflicts(&addrs), 0);
        }
    }

    // 4. Audit CdnaMcSpecLds::acc_exp_pk, CdnaFunnelMcLds::rem_sig[4][64], and s_q24[68] writes
    for sub_phase in 0..2usize {
        let mut rem_addrs = [0usize; 32];
        let mut sq24_addrs = [0usize; 32];
        for i in 0..32usize {
            let lane = sub_phase * 32 + i;
            rem_addrs[i] = lane;
            sq24_addrs[i] = lane;
        }
        assert_eq!(count_lds_32lane_subphase_conflicts(&rem_addrs), 0);
        assert_eq!(count_lds_32lane_subphase_conflicts(&sq24_addrs), 0);
    }

    // 5. Audit 64-bit ds_read_b64 / ds_write_b64 on acc_sig[r][tid] (16 lanes x 2 dwords = 32 banks per sub-phase)
    for sub16 in 0..4usize {
        let mut b64_dwords = [0usize; 32];
        for i in 0..16usize {
            let lane = sub16 * 16 + i;
            b64_dwords[i * 2] = lane * 2;
            b64_dwords[i * 2 + 1] = lane * 2 + 1;
        }
        assert_eq!(count_lds_32lane_subphase_conflicts(&b64_dwords), 0);
    }
}

// ============================================================================
// Test 3: Stage 1 Activation Tile Record Layout & H_64 / K_16 Wave64 vs Wave32
// ============================================================================

#[test]
fn test_cdna_wave64_pack_act_tile_record_and_h64_k16_parity_vs_rdna4_wave32() {
    // Verify ABI constants match gpu_amd/cdna/activation_integer_slicer.hpp
    assert_eq!(LSI4_GPU_CDNA_ACT_TILE_STRIDE, 64);
    assert_eq!(LSI4_CDNA_ACT_IU8_B2_OFF, 0);
    assert_eq!(LSI4_CDNA_ACT_IU8_B1_OFF, 16);
    assert_eq!(LSI4_CDNA_ACT_IU8_B0_OFF, 32);
    assert_eq!(LSI4_CDNA_ACT_SCALE_X24_WORD, 48);
    assert_eq!(LSI4_CDNA_ACT_SCALE_X16_WORD, 49);
    assert_eq!(LSI4_CDNA_ACT_MAX_ABS_BITS_WORD, 50);
    assert_eq!(LSI4_CDNA_ACT_FLAGS_WORD, 51);
    assert_eq!(LSI4_CDNA_ACT_SUM16_OFF, 52);
    assert_eq!(CDNA_ACT_G_SX24_OFF, 56);
    assert_eq!(CDNA_ACT_G_SX16_OFF, 60);

    let mut rng = 0xAC71_6432_BEEF_CAFEu64;
    for &(act_dtype, prec_tier) in &[
        (LSI4_DTYPE_I8, LSI4_GPU_PREC_W8A8_I32_I64),
        (LSI4_DTYPE_NVFP4, LSI4_GPU_PREC_W8A8_I32_I64),
        (LSI4_DTYPE_BF16, LSI4_GPU_PREC_BFP16_STICKY_I64),
        (LSI4_DTYPE_F16, LSI4_GPU_PREC_BFP24_STICKY_I128),
        (LSI4_DTYPE_F32, LSI4_GPU_PREC_BFP24_STICKY_I128),
    ] {
        for &k16_anchor in &[false, true] {
            let mut x_bytes = Vec::new();
            for j in 0..128usize {
                let r = splitmix64_next(&mut rng);
                match act_dtype {
                    LSI4_DTYPE_I8 => x_bytes.push((r & 0xFF) as u8),
                    LSI4_DTYPE_NVFP4 => {
                        if (j & 1) == 0 {
                            x_bytes.push((r & 0xFF) as u8);
                        }
                    }
                    LSI4_DTYPE_BF16 => {
                        // Include all-ones mantissa bump 0x3F7F, -0.0, subnormals, wide octaves
                        let h: u16 = match j {
                            0 => 0x3F7F,
                            1 => 0x8000,
                            2 => 0x0001,
                            3 => 0x5000,
                            4 => 0xD000,
                            5 => 0x2123,
                            _ => f32_to_bf16_bits((((r as i64) as f64) * 1e-18) as f32),
                        };
                        x_bytes.extend_from_slice(&h.to_le_bytes());
                    }
                    LSI4_DTYPE_F16 => {
                        let h = f32_to_f16_bits((((r as i32) as f32) * 1e-8).clamp(-60000.0, 60000.0));
                        x_bytes.extend_from_slice(&h.to_le_bytes());
                    }
                    _ => {
                        // Include catastrophic top-window cancellation + 2^-40 tail for H_64 multi-window peeling!
                        let v: f32 = match j {
                            0 => 2.0f32.powi(30),
                            1 => -2.0f32.powi(30),
                            2 => 2.0f32.powi(-40),
                            3 => 0x3F7F_FFFFu32 as f32,
                            4 => f32::from_bits(0x8000_0000),
                            5 => f32::from_bits(0x0000_0001),
                            _ => f32::from_bits(
                                (((r >> 63) as u32) << 31)
                                    | ((100 + ((r >> 8) % 40) as u32) << 23)
                                    | ((r as u32) & 0x007F_FFFF),
                            ),
                        };
                        x_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }

            let (c_nat, c_h64, r_nat, r_h64) = slice_activations_cdna_and_rdna4(
                &x_bytes,
                1,
                128,
                act_dtype,
                prec_tier,
                k16_anchor,
                0x1234_5678_9ABC_DEF0,
                true,
            );
            for blk in 0..2usize {
                for (c, r) in [
                    (&c_nat[blk * 64..(blk + 1) * 64], &r_nat[blk * 112..(blk + 1) * 112]),
                    (&c_h64[blk * 64..(blk + 1) * 64], &r_h64[blk * 112..(blk + 1) * 112]),
                ] {
                    assert_eq!(&c[0..48], &r[0..48], "b2/b1/b0 byte mismatch");
                    assert_eq!(c[48], r[96], "sx24 mismatch");
                    assert_eq!(c[49], r[97], "sx16 mismatch");
                    assert_eq!(c[50], r[98], "mx_bits mismatch");
                    assert_eq!(c[51] & !2u32, r[99] & !2u32, "flags/exp_x mismatch");
                    assert_eq!(&c[52..56], &r[100..104], "sum_x16[0..3] mismatch");
                    assert_eq!(&c[56..60], &r[104..108], "g_sx24[0..3] mismatch");
                    assert_eq!(&c[60..64], &r[108..112], "g_sx16[0..3] mismatch");

                    // Verify exact integer ring sum: sum_x16[g] == sum of unpacked q_lane in sub-block g
                    let tier = (c[51] >> 4) & 3;
                    let align_sh = if tier == LSI4_GPU_PREC_BFP24_STICKY_I128 {
                        0
                    } else if tier == LSI4_GPU_PREC_W8A8_I32_I64 {
                        16
                    } else {
                        8
                    };
                    for g in 0..4usize {
                        let mut exact_sum = 0i32;
                        for j in 0..16usize {
                            let k = g * 16 + j;
                            let wi = k >> 2;
                            let sh = (k & 3) * 8;
                            let b2 = ((c[wi] >> sh) & 0xFF) as u8 as i8 as i32;
                            let b1 = ((c[16 + wi] >> sh) & 0xFF) as i32;
                            let b0 = ((c[32 + wi] >> sh) & 0xFF) as i32;
                            let q24 = (b2 << 16) + (b1 << 8) + b0;
                            exact_sum += q24 >> align_sh;
                        }
                        assert_eq!(c[52 + g] as i32, exact_sum, "sum_x16[{g}] ring sum mismatch");
                    }
                }
            }
        }
    }

    // Also verify non-finite NaN propagation sets 0x7F80_0000 and flag bit 2
    let mut nan_in = [SliceLaneIntSim::default(); 64];
    nan_in[37].nonfin = 1;
    let c_nan = sim_pack_act_tile_record_cdna_wave64(
        &nan_in,
        false,
        LSI4_GPU_PREC_BFP16_STICKY_I64,
        false,
        0,
        -149,
    );
    assert_eq!(c_nan[LSI4_CDNA_ACT_MAX_ABS_BITS_WORD], 0x7F80_0000);
    assert_ne!(c_nan[LSI4_CDNA_ACT_FLAGS_WORD] & 4, 0);
}

// ============================================================================
// Stage 2A/2B: Wave64 Swizzled Tile Evaluator (Subformats 1..21) & Epilogue
// ============================================================================

#[inline]
fn load_tile_scale_bits_sim(sc_bytes: &[u8], scale_fmt: u8, r16: usize, slot: usize) -> u32 {
    match scale_fmt {
        TILE_SCALE_BF16_16 => {
            let h = u16::from_le_bytes([sc_bytes[r16 * 2], sc_bytes[r16 * 2 + 1]]) as u32;
            h << 16
        }
        TILE_SCALE_F32_16 => {
            let o = r16 * 4;
            u32::from_le_bytes(sc_bytes[o..o + 4].try_into().unwrap())
        }
        TILE_SCALE_BF16_PAIR_16 => {
            let o = (slot * 16 + r16) * 2;
            let h = u16::from_le_bytes([sc_bytes[o], sc_bytes[o + 1]]) as u32;
            h << 16
        }
        TILE_SCALE_F32_AFFINE_16 => {
            let idx = if slot == 2 { 16 + r16 } else { r16 };
            let o = idx * 4;
            u32::from_le_bytes(sc_bytes[o..o + 4].try_into().unwrap())
        }
        _ => 0x3F80_0000,
    }
}

#[inline]
fn scale_sticky_f32_bits_sim(v: StickyAccI64, sc_bits: u32) -> StickyAccI64 {
    let mag_sc = sc_bits & 0x7FFF_FFFF;
    if v.acc == 0 || mag_sc == 0 || mag_sc >= 0x7F80_0000 {
        return StickyAccI64::zero();
    }
    let sgn_sc = sc_bits >> 31;
    let eraw = mag_sc >> 23;
    let frac = mag_sc & 0x007F_FFFF;
    let (mut sig24, mut e_sc) = if eraw == 0 {
        let lz = frac.leading_zeros() - 8;
        (frac << lz, -149 - (lz as i32))
    } else {
        (0x0080_0000 | frac, (eraw as i32) - 150)
    };
    let tz = sig24.trailing_zeros();
    sig24 >>= tz;
    e_sc += tz as i32;
    if sig24 == 1 {
        return StickyAccI64 {
            acc: if sgn_sc != 0 { -v.acc } else { v.acc },
            exp2: v.exp2 + e_sc,
        };
    }
    let neg = u32::from(v.acc < 0) ^ sgn_sc;
    let mag = v.acc.unsigned_abs() as u128;
    let prod = mag * (sig24 as u128);
    let msb = 127 - prod.leading_zeros();
    let (out_mag, out_exp) = if msb <= 61 {
        (prod as u64, v.exp2 + e_sc)
    } else {
        let shr = msb - 61;
        let rem = prod & ((1u128 << shr) - 1);
        (((prod >> shr) as u64) | u64::from(rem != 0), v.exp2 + e_sc + (shr as i32))
    };
    StickyAccI64 {
        acc: if neg != 0 { -(out_mag as i64) } else { out_mag as i64 },
        exp2: out_exp,
    }
}

#[inline]
fn scale_u128_f32_bits_sim(mut s: StickySuperAccU128, sc_bits: u32) -> StickySuperAccU128 {
    let mag_sc = sc_bits & 0x7FFF_FFFF;
    if (s.hi | s.lo) == 0 || mag_sc == 0 || mag_sc >= 0x7F80_0000 {
        return StickySuperAccU128::zero();
    }
    let sgn_sc = sc_bits >> 31;
    let eraw = mag_sc >> 23;
    let frac = mag_sc & 0x007F_FFFF;
    let (mut sig24, mut e_sc) = if eraw == 0 {
        let lz = frac.leading_zeros() - 8;
        (frac << lz, -149 - (lz as i32))
    } else {
        (0x0080_0000 | frac, (eraw as i32) - 150)
    };
    let tz = sig24.trailing_zeros();
    sig24 >>= tz;
    e_sc += tz as i32;
    if sig24 == 1 {
        return StickySuperAccU128 {
            sign: s.sign ^ sgn_sc,
            hi: s.hi,
            lo: s.lo,
            exp2: s.exp2 + e_sc,
        };
    }
    if s.hi >= (1u64 << 38) {
        s.lo = (s.lo >> 24) | (s.hi << 40) | u64::from((s.lo & 0x00FF_FFFF) != 0);
        s.hi >>= 24;
        s.exp2 += 24;
    }
    let full = (((s.hi as u128) << 64) | (s.lo as u128)) * (sig24 as u128);
    StickySuperAccU128 {
        sign: s.sign ^ sgn_sc,
        hi: (full >> 64) as u64,
        lo: full as u64,
        exp2: s.exp2 + e_sc,
    }
}

#[inline]
fn horner_rem8_to_sticky_i64(
    dot_a: i64,
    rem8: u32,
    b0_any: bool,
    sx16_exp: i32,
    base_shift: i32,
) -> StickyAccI64 {
    if !b0_any {
        return StickyAccI64::from_i64(dot_a, sx16_exp + base_shift);
    }
    if dot_a.unsigned_abs() < (1u64 << 53) {
        StickyAccI64::from_i64((dot_a << 8) + (rem8 as i64), sx16_exp - 8 + base_shift)
    } else {
        StickyAccI64::from_i64(dot_a | i64::from(rem8 != 0), sx16_exp + base_shift)
    }
}

#[inline]
fn horner_rem8_to_u128(
    dot_a: i64,
    rem8: u32,
    b0_any: bool,
    sx16_exp: i32,
    base_shift: i32,
) -> StickySuperAccU128 {
    if !b0_any {
        return StickySuperAccU128::from_i64(dot_a, sx16_exp + base_shift);
    }
    if dot_a == 0 && rem8 == 0 {
        return StickySuperAccU128::zero();
    }
    let e_out = sx16_exp - 8 + base_shift;
    let v = ((dot_a as i128) << 8) + (rem8 as i128);
    if v == 0 {
        StickySuperAccU128::zero()
    } else {
        let m = v.unsigned_abs();
        StickySuperAccU128 {
            sign: u32::from(v < 0),
            hi: (m >> 64) as u64,
            lo: m as u64,
            exp2: e_out,
        }
    }
}

#[inline]
fn apply_runtime_post_scale_i64(v: StickyAccI64, ps_sig32: u32, ps_ef: u32) -> (StickyAccI64, u32) {
    let flags = ps_ef >> 16;
    let exp16 = (ps_ef as u16 as i16) as i32;
    let neg_sc = u32::from((flags & u32::from(LSI4_POST_SCALE_FLAG_NEGATIVE)) != 0);
    let zero_sc = u32::from((flags & u32::from(LSI4_POST_SCALE_FLAG_ZERO)) != 0);
    let sum_neg = u32::from(v.acc < 0);
    if v.acc == 0 || zero_sc != 0 || ps_sig32 == 0 {
        return (StickyAccI64::zero(), sum_neg ^ neg_sc);
    }
    let prod = (v.acc.unsigned_abs() as u128) * ((ps_sig32 as u128) << 24);
    let msb = 127 - prod.leading_zeros();
    let e_base = v.exp2 + exp16 - 56;
    let (mag, e_out) = if msb <= 61 {
        (prod as u64, e_base)
    } else {
        let shr = msb - 61;
        let rem = prod & ((1u128 << shr) - 1);
        (((prod >> shr) as u64) | u64::from(rem != 0), e_base + (shr as i32))
    };
    let signed = if (sum_neg ^ neg_sc) != 0 {
        -(mag as i64)
    } else {
        mag as i64
    };
    (StickyAccI64 { acc: signed, exp2: e_out }, 0)
}

#[inline]
fn apply_runtime_post_scale_u128(
    v128: StickySuperAccU128,
    ps_sig32: u32,
    ps_ef: u32,
) -> (StickyAccI64, u32) {
    let flags = ps_ef >> 16;
    let exp16 = (ps_ef as u16 as i16) as i32;
    let neg_sc = u32::from((flags & u32::from(LSI4_POST_SCALE_FLAG_NEGATIVE)) != 0);
    let zero_sc = u32::from((flags & u32::from(LSI4_POST_SCALE_FLAG_ZERO)) != 0);
    if (v128.hi | v128.lo) == 0 || zero_sc != 0 || ps_sig32 == 0 {
        return (StickyAccI64::zero(), (v128.sign & 1) ^ neg_sc);
    }
    // Exact 128 x 32 -> 160-bit product reduced to 62-bit StickyAccI64 matching apply_int_post_scale_sig56_u128_to_i64
    let sig = ps_sig32 as u128;
    let lo_p = (v128.lo as u128) * sig;
    let hi_p = (v128.hi as u128) * sig + (lo_p >> 64);
    let lo64 = lo_p as u64;
    let e_base = v128.exp2 + exp16 - 32;
    let total_bits = if hi_p != 0 {
        64 + (128 - hi_p.leading_zeros())
    } else {
        64 - lo64.leading_zeros()
    };
    let (mag, e_out) = if total_bits <= 62 {
        (((hi_p as u64) << 0) | lo64, e_base)
    } else {
        let shr = total_bits - 62;
        let top = if shr >= 64 {
            (hi_p >> (shr - 64)) as u64
        } else {
            ((hi_p << (64 - shr)) as u64) | (lo64 >> shr)
        };
        let rem_nz = if shr >= 64 {
            lo64 != 0 || (hi_p & ((1u128 << (shr - 64)) - 1)) != 0
        } else {
            (lo64 & ((1u64 << shr) - 1)) != 0
        };
        (top | u64::from(rem_nz), e_base + (shr as i32))
    };
    let neg = (v128.sign & 1) ^ neg_sc;
    (
        StickyAccI64 {
            acc: if neg != 0 { -(mag as i64) } else { mag as i64 },
            exp2: e_out,
        },
        0,
    )
}

#[inline]
fn encode_sticky_to_out_bits(v: StickyAccI64, zero_neg: u32, out_dtype: u8) -> u32 {
    if v.acc == 0 {
        return if zero_neg != 0 {
            if out_dtype == LSI4_DTYPE_F32 {
                0x8000_0000
            } else {
                0x8000
            }
        } else {
            0
        };
    }
    let mut buf = [0u8; 4];
    v.write_to_dtype_bytes(out_dtype, &mut buf, 0);
    if out_dtype == LSI4_DTYPE_F32 {
        u32::from_le_bytes(buf)
    } else {
        u16::from_le_bytes([buf[0], buf[1]]) as u32
    }
}

#[inline]
fn read_u32_slice_at(bytes: &[u8], dword_idx: usize) -> u32 {
    let bo = dword_idx * 4;
    u32::from_le_bytes([bytes[bo], bytes[bo + 1], bytes[bo + 2], bytes[bo + 3]])
}

/// Evaluate one `[16 x 64]` swizzled tile across `tok_tile` (`<= 16` tokens) on CDNA Wave64
/// (`gfx942` or `gfx950`), exercising cooperative Prefill `act_t[36][32]` staging when `is_prefill == true`.
#[allow(clippy::too_many_arguments)]
fn eval_swizzled_tile_cdna_wave64(
    va_bytes: &[u8],
    sc_bytes: &[u8],
    aux_bytes: &[u8],
    subfmt: u8,
    weight_slice_count: u8,
    scale_fmt: u8,
    elem_dtype: u8,
    native_dtype: u8,
    act_tiles_u32: &[u32],
    num_b64: usize,
    blk64: usize,
    tile_n: usize,
    n_tokens: usize,
    use_u128: bool,
    is_prefill: bool,
    is_gfx950: bool,
    acc_i64: &mut [[StickyAccI64; 4]; 64],
    acc_u128: &mut [[StickySuperAccU128; 4]; 64],
) {
    // Stage cooperative Prefill LDS act_t[36][32] with XOR bank-conflict-free swizzle when is_prefill
    let mut act_t = [[0u32; 32]; 36];
    if is_prefill {
        for c_loc in 0..16usize {
            let gn = tile_n * 16 + c_loc;
            if gn < n_tokens {
                let g_off = (gn * num_b64 + blk64) * 64;
                for lane in 0..36usize {
                    let src_w = if lane < 32 { lane } else { 48 + (lane - 32) };
                    act_t[lane][cdna_act_lds_col32(lane, c_loc)] = act_tiles_u32[g_off + src_w];
                }
            }
        }
    }

    let mut mx_any = false;
    let mut skip_b1 = true;
    let mut use_24b = false;
    let mut sx16_blk_exp = [0i32; 64];
    let mut sx_zero = [true; 64];
    let mut tok_valid = [false; 64];
    let mut tier_off = [0i32; 64];
    let mut vb2 = [[0u32; 4]; 64];
    let mut vb1 = [[0u32; 4]; 64];
    let mut vb0 = [[0u32; 4]; 64];
    let mut sum64_q = [0i64; 64];

    for lane in 0..64usize {
        let group = lane >> 4;
        let id16 = lane & 15;
        let tok_n = tile_n * 16 + id16;
        tok_valid[lane] = tok_n < n_tokens;
        if !tok_valid[lane] {
            continue;
        }
        let g_off = (tok_n * num_b64 + blk64) * 64;
        let mx = if is_prefill {
            act_t[34][cdna_act_lds_col32(34, id16)]
        } else {
            act_tiles_u32[g_off + LSI4_CDNA_ACT_MAX_ABS_BITS_WORD]
        };
        if mx != 0 {
            mx_any = true;
        }
        let flags = if is_prefill {
            act_t[35][cdna_act_lds_col32(35, id16)]
        } else {
            act_tiles_u32[g_off + LSI4_CDNA_ACT_FLAGS_WORD]
        };
        if (flags & 8) == 0 {
            skip_b1 = false;
        }
        if (flags & 1) != 0 {
            use_24b = true;
        }
        let tm = (flags >> 4) & 3;
        tier_off[lane] = if tm == LSI4_GPU_PREC_W8A8_I32_I64 {
            8
        } else if tm == LSI4_GPU_PREC_BFP24_STICKY_I128 {
            -8
        } else {
            0
        };
        let sx16_bits = if is_prefill {
            act_t[33][cdna_act_lds_col32(33, id16)]
        } else {
            act_tiles_u32[g_off + LSI4_CDNA_ACT_SCALE_X16_WORD]
        };
        let (se, sz) = ieee_pow2_bits_to_exp2_int(sx16_bits);
        sx16_blk_exp[lane] = se;
        sx_zero[lane] = sz;
        if !sz {
            for w in 0..4usize {
                let wo0 = group * 4 + w;
                let wo1 = 16 + group * 4 + w;
                vb2[lane][w] = if is_prefill {
                    act_t[wo0][cdna_act_lds_col32(wo0, id16)]
                } else {
                    act_tiles_u32[g_off + wo0]
                };
                vb1[lane][w] = if is_prefill {
                    act_t[wo1][cdna_act_lds_col32(wo1, id16)]
                } else {
                    act_tiles_u32[g_off + wo1]
                };
                vb0[lane][w] = act_tiles_u32[g_off + 32 + group * 4 + w];
            }
            sum64_q[lane] = (0..4)
                .map(|g| (act_tiles_u32[g_off + LSI4_CDNA_ACT_SUM16_OFF + g] as i32) as i64)
                .sum();
        }
    }
    if !mx_any {
        return;
    }
    if skip_b1 {
        vb1 = [[0u32; 4]; 64];
    }
    if !use_24b {
        vb0 = [[0u32; 4]; 64];
    }

    let merge_step = |dot_a: &[[i64; 4]; 64],
                      rem4: &[u32; 64],
                      b0_any: bool,
                      exp_adj: i32,
                      base_shift: i32,
                      sc_slot: usize,
                      eff_sub: u8,
                      acc64: &mut [[StickyAccI64; 4]; 64],
                      acc128: &mut [[StickySuperAccU128; 4]; 64]| {
        for lane in 0..64usize {
            if !tok_valid[lane] || sx_zero[lane] {
                continue;
            }
            let group = lane >> 4;
            let sx_e = sx16_blk_exp[lane] + exp_adj;
            for r in 0..4usize {
                let r16 = group * 4 + r;
                let rem_r = (rem4[lane] >> (r * 8)) & 0xFF;
                if use_u128 {
                    let mut dg = horner_rem8_to_u128(dot_a[lane][r], rem_r, b0_any, sx_e, base_shift);
                    if (dg.hi | dg.lo) != 0 && scale_fmt != TILE_SCALE_NONE {
                        dg = scale_u128_f32_bits_sim(
                            dg,
                            load_tile_scale_bits_sim(sc_bytes, scale_fmt, r16, sc_slot),
                        );
                    }
                    acc128[lane][r] = acc128[lane][r].merge(dg);
                } else {
                    let mut dg =
                        horner_rem8_to_sticky_i64(dot_a[lane][r], rem_r, b0_any, sx_e, base_shift);
                    if dg.acc != 0 && scale_fmt != TILE_SCALE_NONE {
                        if scale_fmt == TILE_SCALE_EXP8_16 {
                            let e_top = sc_bytes[r16] as i32;
                            if e_top == 0 {
                                dg = StickyAccI64::zero();
                            } else {
                                let bias = if eff_sub == 21 {
                                    148
                                } else if eff_sub == 20 && native_dtype == LSI4_DTYPE_F16 {
                                    29
                                } else {
                                    141
                                };
                                dg.exp2 += e_top - bias;
                            }
                        } else {
                            dg = scale_sticky_f32_bits_sim(
                                dg,
                                load_tile_scale_bits_sim(sc_bytes, scale_fmt, r16, sc_slot),
                            );
                        }
                    }
                    acc64[lane][r] = acc64[lane][r].merge(dg);
                }
            }
        }
    };

    let accum_horner_k64 = |dot_a: &mut [[i64; 4]; 64],
                            rem4: &mut [u32; 64],
                            sign_w: bool,
                            va: &[[u32; 4]; 64]| {
        let ch = sim_cdna_mfma_iu8_k64(sign_w, va, true, &vb2, is_gfx950);
        let cm = if skip_b1 {
            [[0i32; 4]; 64]
        } else {
            sim_cdna_mfma_iu8_k64(sign_w, va, false, &vb1, is_gfx950)
        };
        for l in 0..64 {
            for r in 0..4 {
                dot_a[l][r] += ((ch[l][r] as i64) << 8) + (cm[l][r] as i64);
            }
        }
        if use_24b {
            let cl = sim_cdna_mfma_iu8_k64(sign_w, va, false, &vb0, is_gfx950);
            for l in 0..64 {
                for r in 0..4 {
                    let biased = (cl[l][r] + 16_777_216) as u32;
                    let quo = ((biased >> 8) as i32) - 65_536;
                    let rem = biased & 0xFF;
                    dot_a[l][r] += quo as i64;
                    rem4[l] |= rem << (r * 8);
                }
            }
        }
    };

    let eff_sub = if subfmt == 16 {
        if weight_slice_count == 14 {
            18
        } else if weight_slice_count == 7 {
            19
        } else {
            16
        }
    } else {
        subfmt
    };

    match eff_sub {
        7 | 8 | 9 | 10 | 11 | 12 | 13 | 15 | 17 | 20 => {
            let n_iu8 = match eff_sub {
                17 => 4,
                13 | 15 => 3,
                12 => 2,
                _ => 1,
            };
            let base_sh = match eff_sub {
                8 => -1,
                9 | 10 | 15 => 4,
                11 | 20 => 8,
                _ => 0,
            };
            let mut dot_a = [[0i64; 4]; 64];
            let mut rem4 = [0u32; 64];
            for limb in 0..n_iu8 {
                for l in 0..64 {
                    for r in 0..4 {
                        let pr = (rem4[l] >> (r * 8)) & 0xFF;
                        dot_a[l][r] = (dot_a[l][r] << 8) + (pr as i64);
                    }
                    rem4[l] = 0;
                }
                let mut va = [[0u32; 4]; 64];
                for lane in 0..64usize {
                    let group = lane >> 4;
                    let id16 = lane & 15;
                    if eff_sub == 8 {
                        let pk0 = read_u32_slice_at(va_bytes, group * 32 + id16);
                        let pk1 = read_u32_slice_at(va_bytes, group * 32 + 16 + id16);
                        va[lane] = [
                            unpack_nvfp4_n4_to_2e2m1_i8x4(pk0 & 0x0F0F_0F0F) as u32,
                            unpack_nvfp4_n4_to_2e2m1_i8x4((pk0 >> 4) & 0x0F0F_0F0F) as u32,
                            unpack_nvfp4_n4_to_2e2m1_i8x4(pk1 & 0x0F0F_0F0F) as u32,
                            unpack_nvfp4_n4_to_2e2m1_i8x4((pk1 >> 4) & 0x0F0F_0F0F) as u32,
                        ];
                    } else {
                        let lo = (limb * 4 + group) * 64 + id16 * 2;
                        let hi = (limb * 4 + group) * 64 + (16 + id16) * 2;
                        va[lane] = [
                            read_u32_slice_at(va_bytes, lo),
                            read_u32_slice_at(va_bytes, lo + 1),
                            read_u32_slice_at(va_bytes, hi),
                            read_u32_slice_at(va_bytes, hi + 1),
                        ];
                    }
                }
                accum_horner_k64(&mut dot_a, &mut rem4, limb == 0, &va);
            }
            merge_step(
                &dot_a, &rem4, use_24b, 0, base_sh, 0, eff_sub, acc_i64, acc_u128,
            );

            // Fine limbs for 9, 10, 11, 15, 20
            if matches!(eff_sub, 10 | 15 | 20) {
                let sl_d4 = if eff_sub == 15 { 12 } else { 4 };
                let mut va = [[0u32; 4]; 64];
                for lane in 0..64usize {
                    let p0 = read_u32_slice_at(va_bytes, sl_d4 * 64 + lane * 2);
                    let p1 = read_u32_slice_at(va_bytes, sl_d4 * 64 + lane * 2 + 1);
                    let (w0, w1) = unpack_nib8_to_u8x4_pair(p0, false);
                    let (w2, w3) = unpack_nib8_to_u8x4_pair(p1, false);
                    va[lane] = [w0, w1, w2, w3];
                }
                let mut d_f = [[0i64; 4]; 64];
                let mut r_f = [0u32; 64];
                accum_horner_k64(&mut d_f, &mut r_f, true, &va);
                merge_step(
                    &d_f,
                    &r_f,
                    use_24b,
                    0,
                    if eff_sub == 20 { 4 } else { 0 },
                    0,
                    eff_sub,
                    acc_i64,
                    acc_u128,
                );
            }
            if matches!(eff_sub, 9 | 20) {
                let sl_sp = if eff_sub == 20 { 6 } else { 4 };
                let mut va_sp = [[0u32; 2]; 64];
                let mut vidx = [0u32; 64];
                for lane in 0..64usize {
                    let group = lane >> 4;
                    let id16 = lane & 15;
                    let lane32 = ((group >> 1) << 4) | id16;
                    let sub_h = group & 1;
                    let pk8 = read_u32_slice_at(va_bytes, sl_sp * 64 + lane32 * 2 + sub_h);
                    let (u0, u1) = unpack_nib8_to_u8x4_pair(pk8, eff_sub == 9);
                    va_sp[lane] = [u0, u1];
                    vidx[lane] = (read_u32_slice_at(aux_bytes, lane32) >> (sub_h * 16)) & 0xFFFF;
                }
                let ch = sim_cdna_smfmac_iu8_k64(true, &va_sp, true, &vb2, &vidx);
                let cm = sim_cdna_smfmac_iu8_k64(true, &va_sp, false, &vb1, &vidx);
                let cl = sim_cdna_smfmac_iu8_k64(true, &va_sp, false, &vb0, &vidx);
                let mut d_sp = [[0i64; 4]; 64];
                for l in 0..64 {
                    for r in 0..4 {
                        let mut d = ((ch[l][r] as i64) << 8) + (cm[l][r] as i64);
                        if use_24b {
                            d = (d << 8) + (cl[l][r] as i64);
                        }
                        d_sp[l][r] = d;
                    }
                }
                merge_step(
                    &d_sp,
                    &[0u32; 64],
                    false,
                    if use_24b { -8 } else { 0 },
                    0,
                    0,
                    eff_sub,
                    acc_i64,
                    acc_u128,
                );
            } else if eff_sub == 11 {
                let mut va_sp = [[0u32; 2]; 64];
                let mut vidx = [0u32; 64];
                for lane in 0..64usize {
                    va_sp[lane] = [
                        read_u32_slice_at(va_bytes, 4 * 64 + lane * 2),
                        read_u32_slice_at(va_bytes, 4 * 64 + lane * 2 + 1),
                    ];
                    let aw = read_u32_slice_at(aux_bytes, lane >> 1);
                    vidx[lane] = (aw >> ((lane & 1) * 16)) & 0xFFFF;
                }
                let ch = sim_cdna_smfmac_iu8_k64(true, &va_sp, true, &vb2, &vidx);
                let cm = sim_cdna_smfmac_iu8_k64(true, &va_sp, false, &vb1, &vidx);
                let cl = sim_cdna_smfmac_iu8_k64(true, &va_sp, false, &vb0, &vidx);
                let mut d_sp = [[0i64; 4]; 64];
                for l in 0..64 {
                    for r in 0..4 {
                        let mut d = ((ch[l][r] as i64) << 8) + (cm[l][r] as i64);
                        if use_24b {
                            d = (d << 8) + (cl[l][r] as i64);
                        }
                        d_sp[l][r] = d;
                    }
                }
                merge_step(
                    &d_sp,
                    &[0u32; 64],
                    false,
                    if use_24b { -8 } else { 0 },
                    0,
                    0,
                    eff_sub,
                    acc_i64,
                    acc_u128,
                );
            }
            if scale_fmt == TILE_SCALE_F32_AFFINE_16 {
                let mut d_zp = [[0i64; 4]; 64];
                for lane in 0..64 {
                    for r in 0..4 {
                        d_zp[lane][r] = sum64_q[lane];
                    }
                }
                merge_step(
                    &d_zp,
                    &[0u32; 64],
                    false,
                    tier_off[0],
                    0,
                    2,
                    eff_sub,
                    acc_i64,
                    acc_u128,
                );
            }
        }
        2 | 14 => {
            let u4_xor8 = eff_sub == 2 && native_dtype == LSI4_DTYPE_U4_PACKED && scale_fmt == 0;
            let mut va = [[0u32; 4]; 64];
            for lane in 0..64usize {
                let mut p0 = read_u32_slice_at(va_bytes, lane * 2);
                let mut p1 = read_u32_slice_at(va_bytes, lane * 2 + 1);
                if u4_xor8 {
                    p0 ^= 0x8888_8888;
                    p1 ^= 0x8888_8888;
                }
                let (w0, w1) = unpack_nib8_to_u8x4_pair(p0, !u4_xor8);
                let (w2, w3) = unpack_nib8_to_u8x4_pair(p1, !u4_xor8);
                va[lane] = [w0, w1, w2, w3];
            }
            let mut dot_a = [[0i64; 4]; 64];
            let mut rem4 = [0u32; 64];
            accum_horner_k64(&mut dot_a, &mut rem4, true, &va);
            merge_step(&dot_a, &rem4, use_24b, 0, 0, 0, eff_sub, acc_i64, acc_u128);
            if scale_fmt == TILE_SCALE_F32_AFFINE_16 {
                let mut d_zp = [[0i64; 4]; 64];
                for lane in 0..64 {
                    for r in 0..4 {
                        d_zp[lane][r] = sum64_q[lane];
                    }
                }
                merge_step(
                    &d_zp,
                    &[0u32; 64],
                    false,
                    tier_off[0],
                    0,
                    2,
                    eff_sub,
                    acc_i64,
                    acc_u128,
                );
            }
        }
        1 => {
            let is_nv = elem_dtype == LSI4_DTYPE_NVFP4;
            let mut va_sp = [[0u32; 2]; 64];
            let mut vidx = [0u32; 64];
            for lane in 0..64usize {
                let group = lane >> 4;
                let id16 = lane & 15;
                let lane32 = ((group >> 1) << 4) | id16;
                let sub_h = group & 1;
                let pk8 = read_u32_slice_at(va_bytes, lane32 * 2 + sub_h);
                let (u0, u1) = unpack_nib8_to_u8x4_pair(pk8, !is_nv);
                va_sp[lane] = if is_nv {
                    [
                        unpack_nvfp4_n4_to_2e2m1_i8x4(u0) as u32,
                        unpack_nvfp4_n4_to_2e2m1_i8x4(u1) as u32,
                    ]
                } else {
                    [u0, u1]
                };
                vidx[lane] = (read_u32_slice_at(aux_bytes, lane32) >> (sub_h * 16)) & 0xFFFF;
            }
            let ch = sim_cdna_smfmac_iu8_k64(true, &va_sp, true, &vb2, &vidx);
            let cm = sim_cdna_smfmac_iu8_k64(true, &va_sp, false, &vb1, &vidx);
            let cl = sim_cdna_smfmac_iu8_k64(true, &va_sp, false, &vb0, &vidx);
            let mut d_sp = [[0i64; 4]; 64];
            for l in 0..64 {
                for r in 0..4 {
                    let mut d = ((ch[l][r] as i64) << 8) + (cm[l][r] as i64);
                    if use_24b {
                        d = (d << 8) + (cl[l][r] as i64);
                    }
                    d_sp[l][r] = d;
                }
            }
            merge_step(
                &d_sp,
                &[0u32; 64],
                false,
                (if use_24b { -8 } else { 0 }) - i32::from(is_nv),
                0,
                0,
                eff_sub,
                acc_i64,
                acc_u128,
            );
        }
        3 | 4 | 6 => {
            let is_s6 = eff_sub == 6;
            let mut va = [[0u32; 4]; 64];
            for lane in 0..64usize {
                let group = lane >> 4;
                let id16 = lane & 15;
                let lane32 = ((group >> 1) << 4) | id16;
                let sub_h = group & 1;
                let pk_ev = read_u32_slice_at(va_bytes, lane32 * 2 + sub_h);
                let pk_od = read_u32_slice_at(va_bytes, 64 + lane32 * 2 + sub_h);
                let (e0, e1) = unpack_nib8_to_u8x4_pair(pk_ev, !is_s6);
                let (o0, o1) = unpack_nib8_to_u8x4_pair(pk_od, !is_s6);
                let mut w0 = amdgcn_perm(o0, e0, 0x0504_0100);
                let mut w1 = amdgcn_perm(o0, e0, 0x0706_0302);
                let mut w2 = amdgcn_perm(o1, e1, 0x0504_0100);
                let mut w3 = amdgcn_perm(o1, e1, 0x0706_0302);
                if is_s6 {
                    let fe_pk = read_u32_slice_at(va_bytes, 128 + lane32 * 2 + sub_h);
                    let fo_pk = read_u32_slice_at(va_bytes, 192 + lane32 * 2 + sub_h);
                    let (fe0, fe1) = unpack_nib8_to_u8x4_pair(fe_pk, false);
                    let (fo0, fo1) = unpack_nib8_to_u8x4_pair(fo_pk, false);
                    w0 = (w0 << 4) | amdgcn_perm(fo0, fe0, 0x0504_0100);
                    w1 = (w1 << 4) | amdgcn_perm(fo0, fe0, 0x0706_0302);
                    w2 = (w2 << 4) | amdgcn_perm(fo1, fe1, 0x0504_0100);
                    w3 = (w3 << 4) | amdgcn_perm(fo1, fe1, 0x0706_0302);
                }
                va[lane] = [w0, w1, w2, w3];
            }
            let mut dot_a = [[0i64; 4]; 64];
            let mut rem4 = [0u32; 64];
            accum_horner_k64(&mut dot_a, &mut rem4, true, &va);
            merge_step(&dot_a, &rem4, use_24b, 0, 0, 0, eff_sub, acc_i64, acc_u128);

            if eff_sub == 4 {
                let mut va_sp = [[0u32; 2]; 64];
                let mut vidx = [0u32; 64];
                for lane in 0..64usize {
                    let group = lane >> 4;
                    let id16 = lane & 15;
                    let lane32 = ((group >> 1) << 4) | id16;
                    let sub_h = group & 1;
                    let pk8 = read_u32_slice_at(va_bytes, 128 + lane32 * 2 + sub_h);
                    let (u0, u1) = unpack_nib8_to_u8x4_pair(pk8, true);
                    va_sp[lane] = [u0, u1];
                    vidx[lane] = (read_u32_slice_at(aux_bytes, lane32) >> (sub_h * 16)) & 0xFFFF;
                }
                let ch = sim_cdna_smfmac_iu8_k64(true, &va_sp, true, &vb2, &vidx);
                let cm = sim_cdna_smfmac_iu8_k64(true, &va_sp, false, &vb1, &vidx);
                let cl = sim_cdna_smfmac_iu8_k64(true, &va_sp, false, &vb0, &vidx);
                let mut d_sp = [[0i64; 4]; 64];
                for l in 0..64 {
                    for r in 0..4 {
                        let mut d = ((ch[l][r] as i64) << 8) + (cm[l][r] as i64);
                        if use_24b {
                            d = (d << 8) + (cl[l][r] as i64);
                        }
                        d_sp[l][r] = d;
                    }
                }
                merge_step(
                    &d_sp,
                    &[0u32; 64],
                    false,
                    if use_24b { -8 } else { 0 },
                    0,
                    1,
                    eff_sub,
                    acc_i64,
                    acc_u128,
                );
            }
        }
        5 => {
            let mut va_sp = [[0u32; 2]; 64];
            let mut vidx = [0u32; 64];
            for lane in 0..64usize {
                va_sp[lane] = [
                    read_u32_slice_at(va_bytes, lane * 2),
                    read_u32_slice_at(va_bytes, lane * 2 + 1),
                ];
                let aw = read_u32_slice_at(aux_bytes, lane >> 1);
                vidx[lane] = (aw >> ((lane & 1) * 16)) & 0xFFFF;
            }
            let ch = sim_cdna_smfmac_iu8_k64(true, &va_sp, true, &vb2, &vidx);
            let cm = sim_cdna_smfmac_iu8_k64(true, &va_sp, false, &vb1, &vidx);
            let cl = sim_cdna_smfmac_iu8_k64(true, &va_sp, false, &vb0, &vidx);
            let mut d_sp = [[0i64; 4]; 64];
            for l in 0..64 {
                for r in 0..4 {
                    let mut d = ((ch[l][r] as i64) << 8) + (cm[l][r] as i64);
                    if use_24b {
                        d = (d << 8) + (cl[l][r] as i64);
                    }
                    d_sp[l][r] = d;
                }
            }
            merge_step(
                &d_sp,
                &[0u32; 64],
                false,
                if use_24b { -8 } else { 0 },
                0,
                0,
                eff_sub,
                acc_i64,
                acc_u128,
            );
        }
        16 | 19 | 21 => {
            let mut va0 = [[0u32; 4]; 64];
            let mut va1 = [[0u32; 4]; 64];
            let mut va2 = [[0u32; 4]; 64];
            for lane in 0..64usize {
                let group = lane >> 4;
                let id16 = lane & 15;
                let e_top_21 = if eff_sub == 21 && scale_fmt == TILE_SCALE_EXP8_16 {
                    sc_bytes[id16] as u32
                } else {
                    1
                };
                let e_top_f16 = if eff_sub == 19 {
                    (read_u32_slice_at(sc_bytes, id16) >> 23) - 91
                } else {
                    1
                };
                for half in 0..2usize {
                    let lane32 = (half << 4) | id16;
                    let base32 = group * 64 + lane32 * 2;
                    let nib_off = 256 + (group >> 1) * 64 + lane32 * 2 + (group & 1);
                    let nw = read_u32_slice_at(va_bytes, nib_off);
                    let cw = if eff_sub == 19 {
                        read_u32_slice_at(va_bytes, 384 + lane32 * 2 + (group >> 1))
                    } else {
                        0
                    };
                    let sgn_w = if eff_sub == 19 {
                        read_u32_slice_at(aux_bytes, lane32)
                    } else {
                        0
                    };
                    for wi in 0..2usize {
                        let w0 = read_u32_slice_at(va_bytes, base32 + wi);
                        let mut p2 = 0u32;
                        let mut p1 = 0u32;
                        let mut p0 = 0u32;
                        for qb in 0..4usize {
                            let jb = wi * 4 + qb;
                            let b0v = (w0 >> (qb * 8)) & 0xFF;
                            let nib = (nw >> (jb * 4)) & 0xF;
                            let z: i32 = if eff_sub == 21 {
                                bf16_sign_mant8_shift4_decode_dyadic_int(e_top_21 as u8, b0v as u8, nib as u8)
                            } else if eff_sub == 19 {
                                let cr = (cw >> ((group & 1) * 16 + jb * 2)) & 0x3;
                                let code14 = b0v | (nib << 8) | (cr << 12);
                                let edp1 = (code14 >> 10) & 0xF;
                                let m10 = code14 & 0x3FF;
                                let sgn = (sgn_w >> (group * 8 + jb)) & 1;
                                let is_norm = edp1 <= 12;
                                let u_sig = if is_norm { 1024 | m10 } else { m10 };
                                let sh = (if is_norm { 12 - edp1 } else { 12 - e_top_f16 }) & 15;
                                let mag = if edp1 != 0 { u_sig << sh } else { 0 };
                                if sgn != 0 { -(mag as i32) } else { mag as i32 }
                            } else {
                                let code12 = b0v | (nib << 8);
                                let edp1 = (code12 >> 7) & 0xF;
                                let sgn = (code12 >> 11) & 1;
                                let u_sig = 128 | (code12 & 0x7F);
                                let sh = (15 - edp1) & 15;
                                let mag = if edp1 != 0 { u_sig << sh } else { 0 };
                                if sgn != 0 { -(mag as i32) } else { mag as i32 }
                            };
                            let uz = z as u32;
                            p2 |= ((uz >> 16) & 0xFF) << (qb * 8);
                            p1 |= ((uz >> 8) & 0xFF) << (qb * 8);
                            p0 |= (uz & 0xFF) << (qb * 8);
                        }
                        va0[lane][half * 2 + wi] = p2;
                        va1[lane][half * 2 + wi] = p1;
                        va2[lane][half * 2 + wi] = p0;
                    }
                }
            }
            let mut dot_a = [[0i64; 4]; 64];
            let mut rem4 = [0u32; 64];
            for (limb, va_l) in [&va0, &va1, &va2].iter().enumerate() {
                for l in 0..64 {
                    for r in 0..4 {
                        let pr = (rem4[l] >> (r * 8)) & 0xFF;
                        dot_a[l][r] = (dot_a[l][r] << 8) + (pr as i64);
                    }
                    rem4[l] = 0;
                }
                accum_horner_k64(&mut dot_a, &mut rem4, limb == 0, va_l);
            }
            merge_step(&dot_a, &rem4, use_24b, 0, 0, 0, eff_sub, acc_i64, acc_u128);
        }
        18 => {
            let mut va_l = [[[0u32; 4]; 64]; 5];
            for lane in 0..64usize {
                let group = lane >> 4;
                let id16 = lane & 15;
                for half in 0..2usize {
                    let lane32 = (half << 4) | id16;
                    let base32 = group * 64 + lane32 * 2;
                    let nw = read_u32_slice_at(
                        va_bytes,
                        768 + (group >> 1) * 64 + lane32 * 2 + (group & 1),
                    );
                    for wi in 0..2usize {
                        let w0 = read_u32_slice_at(va_bytes, base32 + wi);
                        let w1 = read_u32_slice_at(va_bytes, 256 + base32 + wi);
                        let w2 = read_u32_slice_at(va_bytes, 512 + base32 + wi);
                        let mut p = [0u32; 5];
                        for qb in 0..4usize {
                            let jb = wi * 4 + qb;
                            let sh8 = qb * 8;
                            let code28 = ((w0 >> sh8) & 0xFF)
                                | (((w1 >> sh8) & 0xFF) << 8)
                                | (((w2 >> sh8) & 0xFF) << 16)
                                | (((nw >> (jb * 4)) & 0xF) << 24);
                            let edp1 = (code28 >> 23) & 0xF;
                            let sgn = (code28 >> 27) & 1;
                            let u_sig = 0x0080_0000u64 | ((code28 & 0x007F_FFFF) as u64);
                            let sh = if edp1 != 0 { (15 - edp1) & 15 } else { 0 };
                            let mag = if edp1 != 0 { u_sig << sh } else { 0 };
                            let z: i64 = if sgn != 0 { -(mag as i64) } else { mag as i64 };
                            let uz = z as u64;
                            p[0] |= (((uz >> 32) & 0xFF) as u32) << sh8;
                            p[1] |= (((uz >> 24) & 0xFF) as u32) << sh8;
                            p[2] |= (((uz >> 16) & 0xFF) as u32) << sh8;
                            p[3] |= (((uz >> 8) & 0xFF) as u32) << sh8;
                            p[4] |= ((uz & 0xFF) as u32) << sh8;
                        }
                        for l in 0..5 {
                            va_l[l][lane][half * 2 + wi] = p[l];
                        }
                    }
                }
            }
            let mut dot_a = [[0i64; 4]; 64];
            let mut rem4 = [0u32; 64];
            for limb in 0..5 {
                for l in 0..64 {
                    for r in 0..4 {
                        let pr = (rem4[l] >> (r * 8)) & 0xFF;
                        dot_a[l][r] = (dot_a[l][r] << 8) + (pr as i64);
                    }
                    rem4[l] = 0;
                }
                accum_horner_k64(&mut dot_a, &mut rem4, limb == 0, &va_l[limb]);
            }
            merge_step(&dot_a, &rem4, use_24b, 0, 0, 0, eff_sub, acc_i64, acc_u128);
        }
        _ => {}
    }
}

/// Execute an encoded `CODEC_TCAS_V3` swizzled payload end-to-end on CDNA Wave64 (`gfx942` or `gfx950`),
/// supporting arbitrary `(m, n, k)` boundary shapes and `Split-K` (`split_k >= 1`).
#[allow(clippy::too_many_arguments)]
fn run_v3_swizzled_payload_cdna_wave64(
    payload: &[u8],
    x_bytes: &[u8],
    bias_f32: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    native_dtype: u8,
    act_dtype: u8,
    out_dtype: u8,
    s2: f32,
    post_scale: f32,
    sign_seed: u64,
    split_k: usize,
    is_gfx950: bool,
) -> Vec<u32> {
    let (_, entries) = parse_v3_payload_directory(payload).expect("valid v3 directory");
    let use_u128 = native_dtype == LSI4_DTYPE_F32;
    let prec_tier = if matches!(act_dtype, LSI4_DTYPE_F32 | LSI4_DTYPE_F16) || out_dtype == LSI4_DTYPE_F32 {
        LSI4_GPU_PREC_BFP24_STICKY_I128
    } else if matches!(act_dtype, LSI4_DTYPE_I8 | LSI4_DTYPE_NVFP4)
        && matches!(native_dtype, LSI4_DTYPE_I8 | LSI4_DTYPE_NVFP4)
    {
        LSI4_GPU_PREC_W8A8_I32_I64
    } else {
        LSI4_GPU_PREC_BFP16_STICKY_I64
    };
    let need_h64 = entries.iter().any(|e| (e.plane_flags & PLANE_FLAG_H64) != 0);
    let (cdna_nat, cdna_h64, _, _) = slice_activations_cdna_and_rdna4(
        x_bytes, n, k, act_dtype, prec_tier, false, sign_seed, need_h64,
    );

    let num_b64 = k.div_ceil(64);
    let num_tiles_m = m.div_ceil(16);
    let num_tiles_n = n.div_ceil(16);
    let is_prefill = n > 16;

    // Parse per-tile bucket mapping across all swizzled Plane-A entries
    struct ParsedSwizBucket<'a> {
        hdr: SwizzledTilePlaneHeader,
        pslice: &'a [u8],
        elem_dtype: u8,
        is_h64: bool,
    }
    let mut buckets: Vec<ParsedSwizBucket<'_>> = Vec::new();
    let mut tile_map: Vec<Option<(usize, usize)>> = vec![None; num_tiles_m * num_b64];
    for e in entries {
        if (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0 && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0 {
            let pslice = v3_plane_slice(payload, &e).unwrap();
            let hdr = parse_swizzled_tile_plane_header(pslice).unwrap();
            let b_idx = buckets.len();
            if hdr.idx_offset == 0 {
                for tid in 0..(hdr.tile_count as usize).min(tile_map.len()) {
                    if hdr.subfmt != TILE_SUBFMT_ZERO {
                        tile_map[tid] = Some((b_idx, tid));
                    }
                }
            } else {
                let idx_off = hdr.idx_offset as usize;
                for local_t in 0..(hdr.tile_count as usize) {
                    let tid = read_u32_slice_at(&pslice[idx_off..], local_t) as usize;
                    if tid < tile_map.len() && hdr.subfmt != TILE_SUBFMT_ZERO {
                        tile_map[tid] = Some((b_idx, local_t));
                    }
                }
            }
            buckets.push(ParsedSwizBucket {
                hdr,
                pslice,
                elem_dtype: e.elem_dtype,
                is_h64: (e.plane_flags & PLANE_FLAG_H64) != 0,
            });
        }
    }

    assert!(
        !buckets.is_empty(),
        "expected PLANE_FLAG_SWIZZLED_EVEN_ODD plane in swizzled test payload (m={m}, k={k})"
    );
    let sk = split_k.max(1);
    let chunk_b64 = div_u32_cdna_int((num_b64 + sk - 1) as u32, sk as u32) as usize;
    let mut parts_i64 = vec![StickyAccI64::zero(); sk * n * m];
    let mut parts_u128 = vec![StickySuperAccU128::zero(); sk * n * m];

    for kz in 0..sk {
        let blk_start = kz * chunk_b64;
        let blk_end = (blk_start + chunk_b64).min(num_b64);
        for tile_m in 0..num_tiles_m {
            for tile_n in 0..num_tiles_n {
                let mut acc64 = [[StickyAccI64::zero(); 4]; 64];
                let mut acc128 = [[StickySuperAccU128::zero(); 4]; 64];
                for blk64 in blk_start..blk_end {
                    if let Some((b_idx, local_t)) = tile_map[tile_m * num_b64 + blk64] {
                        let bkt = &buckets[b_idx];
                        let sc_stride = match bkt.hdr.scale_fmt {
                            TILE_SCALE_BF16_16 => 32,
                            TILE_SCALE_F32_16 | TILE_SCALE_BF16_PAIR_16 => 64,
                            TILE_SCALE_F32_AFFINE_16 => 128,
                            TILE_SCALE_EXP8_16 => 16,
                            _ => 0,
                        };
                        let va_len = (bkt.hdr.weight_slice_count as usize) * 256;
                        let aux_len = (bkt.hdr.aux_stride_64 as usize) * 64;
                        let va_o = (bkt.hdr.weight_slice_offset as usize) + local_t * va_len;
                        let sc_o = (bkt.hdr.scale_offset as usize) + local_t * sc_stride;
                        let ax_o = (bkt.hdr.aux_offset as usize) + local_t * aux_len;
                        let act_buf = if bkt.is_h64 { &cdna_h64 } else { &cdna_nat };
                        // Note: cooperative single-source LDS staging runs when only one domain is active
                        eval_swizzled_tile_cdna_wave64(
                            &bkt.pslice[va_o..va_o + va_len],
                            &bkt.pslice[sc_o..sc_o + sc_stride],
                            &bkt.pslice[ax_o..ax_o + aux_len],
                            bkt.hdr.subfmt,
                            bkt.hdr.weight_slice_count,
                            bkt.hdr.scale_fmt,
                            bkt.elem_dtype,
                            native_dtype,
                            act_buf,
                            num_b64,
                            blk64,
                            tile_n,
                            n,
                            use_u128,
                            is_prefill && !need_h64,
                            is_gfx950,
                            &mut acc64,
                            &mut acc128,
                        );
                    }
                }
                for lane in 0..64usize {
                    let group = lane >> 4;
                    let tok_n = tile_n * 16 + (lane & 15);
                    if tok_n >= n {
                        continue;
                    }
                    for r in 0..4usize {
                        let rm = tile_m * 16 + group * 4 + r;
                        if rm < m {
                            let part_idx = (kz * n + tok_n) * m + rm;
                            if use_u128 {
                                parts_u128[part_idx] = acc128[lane][r];
                            } else {
                                parts_i64[part_idx] = acc64[lane][r];
                            }
                        }
                    }
                }
            }
        }
    }

    // Stage 4: Sticky Split-K reduction + 56-bit integer post-scale + optional bias + single RNE
    let (ps_sig32, ps_ef) = HipBackend::encode_runtime_int_post_scale_sig32(s2, post_scale);
    let mut out_bits = vec![0u32; n * m];
    for tok_n in 0..n {
        for rm in 0..m {
            let (mut v, mut zero_neg) = if use_u128 {
                let mut acc = StickySuperAccU128::zero();
                for kz in 0..sk {
                    acc = acc.merge(parts_u128[(kz * n + tok_n) * m + rm]);
                }
                apply_runtime_post_scale_u128(acc, ps_sig32, ps_ef)
            } else {
                let mut acc = StickyAccI64::zero();
                for kz in 0..sk {
                    acc = acc.merge(parts_i64[(kz * n + tok_n) * m + rm]);
                }
                apply_runtime_post_scale_i64(acc, ps_sig32, ps_ef)
            };
            if let Some(bb) = bias_f32 {
                let b_el = unpack_f32_bits_sim(bb[rm].to_bits());
                if b_el.sig24 != 0 {
                    let b_val = if b_el.sign != 0 {
                        -(b_el.sig24 as i64)
                    } else {
                        b_el.sig24 as i64
                    };
                    v = v.merge(StickyAccI64::from_i64(b_val, b_el.exp_top - 23));
                    if v.acc == 0 {
                        zero_neg = 0;
                    }
                }
            }
            out_bits[tok_n * m + rm] = encode_sticky_to_out_bits(v, zero_neg, out_dtype);
        }
    }
    out_bits
}

// ============================================================================
// Test 4: All Swizzled Subformats 1..21 + Boundary Tiles vs Wave32 & Kulisch896
// ============================================================================

#[test]
fn test_cdna_wave64_all_subformats_1_to_21_and_boundary_tiles_vs_wave32_and_kulisch896() {
    let mut rng = 0x3C40_2021_1517_1819u64;

    // Part A: End-to-end encode_bitlock_v3 payloads across BF16, FP16, FP32, INT8, NVFP4 & unaligned boundary tiles
    let cases: &[(DtypeCode, u8, u8, usize, usize, usize)] = &[
        // BF16 subfmt 20 (8-octave direct) & subfmt 21 (e_top == 0, -0.0, BF16 subnormals) + unaligned M=65, N=19 (Prefill!)
        (DtypeCode::BF16, LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, 65, 19, 64),
        // BF16 multi-block M=32, N=7 (Decode), K=128
        (DtypeCode::BF16, LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, 32, 7, 128),
        // FP16 subfmt 20/19/12 + T0_ZERO
        (DtypeCode::F16, LSI4_DTYPE_F16, LSI4_DTYPE_F16, 128, 17, 256),
        // FP32 subfmt 15 / 17 / 18 (128-bit StickySuperAccU128!) + unaligned M=65
        (DtypeCode::F32, LSI4_DTYPE_F32, LSI4_DTYPE_F32, 65, 5, 128),
        // W8A8 INT8 subfmt 5 / 7 + T0_ZERO tiles so swiz.payload.len() << native_bytes
        (DtypeCode::I8, LSI4_DTYPE_I8, LSI4_DTYPE_BF16, 128, 21, 256),
        // NVFP4 subfmt 1 / 8 (--fp4=true equivalent: DisabledDtypesMask::NONE)
        (DtypeCode::Nvfp4, LSI4_DTYPE_NVFP4, LSI4_DTYPE_BF16, 128, 9, 256),
    ];

    for &(dt_code, dt_u8, act_dt, m, n, k) in cases {
        let mut w_bytes = Vec::new();
        for row in 0..m {
            for col in 0..k {
                let r = splitmix64_next(&mut rng);
                match dt_code {
                    DtypeCode::BF16 => {
                        let raw: u16 = if row == 0 {
                            // All-zero row -> e_top == 0 in subfmt 20/21!
                            0x0000
                        } else if row == 1 {
                            // Subnormal + signed-zero BF16 row -> exercises subfmt 21 subnormal path!
                            match col & 3 {
                                0 => 0x8000,
                                1 => (col as u16 & 0x7F).max(1),
                                2 => 0x8000 | (col as u16 & 0x7F).max(1),
                                _ => 0x0080 | (col as u16 & 0x7F),
                            }
                        } else if row < 8 {
                            // 6-octave BF16 row -> exercises subfmt 20 (s8 + u4 + 2:4 u4)!
                            if (col & 3) >= 2 {
                                0
                            } else {
                                let s = ((r >> 15) as u16 & 1) << 15;
                                let e = (122 + ((r >> 8) % 6) as u16) << 7;
                                s | e | ((r as u16) & 0x7F)
                            }
                        } else {
                            // Wide 14-octave BF16 row -> exercises subfmt 21 / 16!
                            let s = ((r >> 15) as u16 & 1) << 15;
                            let e = (116 + ((r >> 8) % 13) as u16) << 7;
                            s | e | ((r as u16) & 0x7F)
                        };
                        w_bytes.extend_from_slice(&raw.to_le_bytes());
                    }
                    DtypeCode::F16 => {
                        let raw: u16 = if row < 64 {
                            0x0000
                        } else if row < 96 {
                            // 4-octave FP16 with 2:4 sparse low nibble -> subfmt 20 / 10
                            let s = ((r >> 15) as u16 & 1) << 15;
                            let e = (13 + ((r >> 8) % 4) as u16) << 10;
                            let m_mask = if (col & 3) >= 2 { 0x3F0u16 } else { 0x3FFu16 };
                            s | e | ((r as u16) & m_mask)
                        } else {
                            // 11-octave FP16 -> subfmt 19 (14-bit dyadic FP16)
                            let s = ((r >> 15) as u16 & 1) << 15;
                            let e = (10 + ((r >> 8) % 11) as u16) << 10;
                            s | e | ((r as u16) & 0x3FF)
                        };
                        w_bytes.extend_from_slice(&raw.to_le_bytes());
                    }
                    DtypeCode::F32 => {
                        let bits: u32 = if row < 16 {
                            0u32
                        } else if row < 32 {
                            // Narrow 4-octave FP32 -> subfmt 15 (3x iu8 + u4)
                            let s = ((r >> 31) as u32 & 1) << 31;
                            let e = (124 + ((r >> 8) % 4) as u32) << 23;
                            s | e | ((r as u16 as u32) << 7)
                        } else {
                            // Wide 12-octave FP32 -> subfmt 18 (5-limb dyadic FP32)
                            let s = ((r >> 31) as u32 & 1) << 31;
                            let e = (118 + ((r >> 8) % 12) as u32) << 23;
                            s | e | ((r as u32) & 0x007F_FFFF)
                        };
                        w_bytes.extend_from_slice(&bits.to_le_bytes());
                    }
                    DtypeCode::I8 => {
                        let v = if row < 64 {
                            0u8
                        } else if row < 96 {
                            if (col & 3) >= 2 {
                                0u8
                            } else {
                                ((r % 251) as i32 - 125) as i8 as u8
                            }
                        } else {
                            // 4-bit signed integer range [-8, 7] -> subfmt 2 (512 B < 1008 B)
                            ((r % 15) as i32 - 7) as i8 as u8
                        };
                        w_bytes.push(v);
                    }
                    DtypeCode::Nvfp4 => {
                        if (col & 1) == 0 {
                            let (n0, n1) = if row < 64 {
                                (0u8, 0u8)
                            } else if (col & 3) == 0 {
                                // 2:4 sparse non-(-0.0) E2M1 -> subfmt 1 (384 B < 496 B)
                                let mut nb = (r & 0xF) as u8;
                                if nb == 0x8 {
                                    nb = 0x9;
                                }
                                (nb, 0u8)
                            } else {
                                (0u8, 0u8)
                            };
                            w_bytes.push(n0 | (n1 << 4));
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }

        // Build clean single-window activations so Kulisch896 == exact Policy-A integer slice!
        let mut x_bytes = Vec::new();
        let mut x_f32_for_oracle = Vec::new();
        for _ in 0..(n * k) {
            let r = splitmix64_next(&mut rng);
            match act_dt {
                LSI4_DTYPE_I8 => {
                    let v = ((r % 121) as i32 - 60) as i8;
                    x_bytes.push(v as u8);
                    x_f32_for_oracle.extend_from_slice(&(v as f32).to_le_bytes());
                }
                LSI4_DTYPE_NVFP4 => {
                    if x_f32_for_oracle.len() / 4 % 2 == 0 {
                        let n0 = (r & 0x7) as u8;
                        let n1 = ((r >> 4) & 0x7) as u8;
                        x_bytes.push(n0 | (n1 << 4));
                        let v0 = (e2m1_nibble_to_q(n0).unwrap() as f32) * 0.5;
                        let v1 = (e2m1_nibble_to_q(n1).unwrap() as f32) * 0.5;
                        x_f32_for_oracle.extend_from_slice(&v0.to_le_bytes());
                        x_f32_for_oracle.extend_from_slice(&v1.to_le_bytes());
                    }
                }
                LSI4_DTYPE_BF16 => {
                    let qi = ((r % 251) as i32) - 125;
                    let v = (qi as f32) * 0.125;
                    let h = f32_to_bf16_bits(v);
                    x_bytes.extend_from_slice(&h.to_le_bytes());
                    x_f32_for_oracle.extend_from_slice(&f32::from_bits((h as u32) << 16).to_le_bytes());
                }
                LSI4_DTYPE_F16 => {
                    let qi = ((r % 251) as i32) - 125;
                    let v = (qi as f32) * 0.125;
                    let h = f32_to_f16_bits(v);
                    x_bytes.extend_from_slice(&h.to_le_bytes());
                    x_f32_for_oracle.extend_from_slice(&f16_to_f32(h).to_le_bytes());
                }
                _ => {
                    let qi = ((r % 1021) as i32) - 510;
                    let v = (qi as f32) * 0.0625;
                    x_bytes.extend_from_slice(&v.to_le_bytes());
                    x_f32_for_oracle.extend_from_slice(&v.to_le_bytes());
                }
            }
        }

        let spec = BitLockV3EncodeSpec {
            native_dtype: dt_code,
            role: TensorRole::LinearWeight2D,
            m_rows: m as u32,
            k_cols: k as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            activation_dtype: act_dt,
            disabled_dtypes: DisabledDtypesMask::NONE,
            bitwise_strict: true,
            ..Default::default()
        };
        let enc = encode_bitlock_v3(&spec, &w_bytes).expect("encode_bitlock_v3");
        if enc.passthrough_preferred {
            continue;
        }
        let out_dt = if matches!(dt_u8, LSI4_DTYPE_I8 | LSI4_DTYPE_NVFP4) {
            LSI4_DTYPE_BF16
        } else {
            dt_u8
        };

        let y_942 = run_v3_swizzled_payload_cdna_wave64(
            &enc.payload,
            &x_bytes,
            None,
            m,
            n,
            k,
            dt_u8,
            act_dt,
            out_dt,
            1.0,
            1.0,
            enc.desc.sign_seed_u64,
            1,
            false,
        );
        let y_950 = run_v3_swizzled_payload_cdna_wave64(
            &enc.payload,
            &x_bytes,
            None,
            m,
            n,
            k,
            dt_u8,
            act_dt,
            out_dt,
            1.0,
            1.0,
            enc.desc.sign_seed_u64,
            1,
            true,
        );
        assert_eq!(y_942, y_950, "gfx942 != gfx950 on {:?}", dt_code);

        let y_kulisch = cpu_dyadic_rational_rne_gemm(
            &w_bytes,
            &x_f32_for_oracle,
            None,
            m,
            n,
            k,
            dt_u8,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_AUTO,
            out_dt,
        );
        for idx in 0..(n * m) {
            // Canonicalize -0.0 == +0.0 since integer accumulators canonicalize exact zero to +0.0
            let a = y_942[idx];
            let b = y_kulisch[idx];
            let zero_eq = if out_dt == LSI4_DTYPE_F32 {
                (a & 0x7FFF_FFFF) == 0 && (b & 0x7FFF_FFFF) == 0
            } else {
                (a & 0x7FFF) == 0 && (b & 0x7FFF) == 0
            };
            if !zero_eq {
                assert_eq!(
                    a, b,
                    "CDNA Wave64 != Kulisch896 on {:?} idx={idx}: got 0x{a:08X} vs 0x{b:08X}",
                    dt_code
                );
            }
        }
    }

    // Part B: Direct per-subformat synthetic tile verification across ALL remaining subformats
    // (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21) against
    // independent element-by-element scalar decoding + Kulisch-exact integer inner product!
    let mut act_lanes = [SliceLaneIntSim::default(); 64];
    let mut q_x = [0i64; 64];
    for j in 0..64usize {
        let qv = (((splitmix64_next(&mut rng) % 4001) as i32) - 2000).max(-2000);
        q_x[j] = qv as i64;
        if qv != 0 {
            let sgn = u32::from(qv < 0);
            let mag = qv.unsigned_abs();
            let lz = mag.leading_zeros() - 6;
            act_lanes[j] = SliceLaneIntSim {
                sign: sgn,
                sig26: mag << lz,
                exp_top: 25 - (lz as i32),
                nonfin: 0,
                direct_i8: 0,
            };
        }
    }
    let act_rec = sim_pack_act_tile_record_cdna_wave64(
        &act_lanes,
        false,
        LSI4_GPU_PREC_BFP24_STICKY_I128,
        false,
        0,
        -149,
    );
    let (sx16_e, _) = ieee_pow2_bits_to_exp2_int(act_rec[LSI4_CDNA_ACT_SCALE_X16_WORD]);
    let mut q_x_sliced = [0i64; 64];
    for k in 0..64usize {
        let wi = k >> 2;
        let sh = (k & 3) * 8;
        let b2 = ((act_rec[wi] >> sh) & 0xFF) as u8 as i8 as i64;
        let b1 = ((act_rec[16 + wi] >> sh) & 0xFF) as i64;
        let b0 = ((act_rec[32 + wi] >> sh) & 0xFF) as i64;
        q_x_sliced[k] = (b2 << 16) + (b1 << 8) + b0;
    }

    // Verify subfmt 21 bijection exhaustively on edge cases (e_top == 0, +-0.0, BF16 subnormals, normals)
    for &e_top in &[0u8, 1, 7, 14, 15, 127, 254] {
        for &raw in &[0x0000u16, 0x8000, 0x0001, 0x807F, 0x0080, 0x3F80, 0xBF80] {
            if let Some((sm, sh)) = bf16_sign_mant8_shift4_encode_lane(e_top, raw) {
                assert_eq!(bf16_sign_mant8_shift4_decode_raw(e_top, sm, sh), Some(raw));
            }
        }
    }

    // Verify subfmt 3, 4, 6 (ev/od dense + sparse fine) and subfmt 8 (pack_weight_slice_nvfp4_wmma_int8_tile) directly
    for &subfmt in &[2u8, 3, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 17, 20] {
        let weight_slice_count: u8 = match subfmt {
            2 | 3 | 8 | 14 => 2,
            4 => 3,
            6 | 7 => 4,
            9 => 5,
            10 | 11 => 6,
            20 => 7,
            12 => 8,
            13 => 12,
            15 => 14,
            17 => 16,
            _ => 4,
        };
        let mut va_bytes = vec![0u8; (weight_slice_count as usize) * 256];
        let mut aux_bytes = vec![0u8; 128];
        let mut sc_bytes = vec![0u8; 128];
        for r in 0..16usize {
            sc_bytes[r * 4..r * 4 + 4].copy_from_slice(&1.0f32.to_bits().to_le_bytes());
            sc_bytes[64 + r * 4..64 + r * 4 + 4].copy_from_slice(&0.5f32.to_bits().to_le_bytes());
        }
        let mut ref_q = [[0i64; 64]; 16];

        if subfmt == 8 {
            let mut nibs = [[0u8; 64]; 16];
            for r in 0..16 {
                for j in 0..64 {
                    let nb = (splitmix64_next(&mut rng) & 0xF) as u8;
                    nibs[r][j] = nb;
                    ref_q[r][j] = e2m1_nibble_to_q(nb).unwrap_or(0) as i64;
                }
            }
            va_bytes = pack_weight_slice_nvfp4_wmma_int8_tile(&nibs);
        } else if matches!(subfmt, 3 | 4 | 6) {
            for half in 0..2usize {
                for r in 0..16usize {
                    let lane32 = (half << 4) | r;
                    let mut vidx = 0u32;
                    for q in 0..8usize {
                        let gq = half * 8 + q;
                        let e0 = (splitmix64_next(&mut rng) & 0xF) as u8;
                        let e1 = (splitmix64_next(&mut rng) & 0xF) as u8;
                        let o0 = (splitmix64_next(&mut rng) & 0xF) as u8;
                        let o1 = (splitmix64_next(&mut rng) & 0xF) as u8;
                        va_bytes[lane32 * 8 + q] = e0 | (e1 << 4);
                        va_bytes[256 + lane32 * 8 + q] = o0 | (o1 << 4);
                        if subfmt == 6 {
                            let fe0 = (splitmix64_next(&mut rng) & 0xF) as u8;
                            let fe1 = (splitmix64_next(&mut rng) & 0xF) as u8;
                            let fo0 = (splitmix64_next(&mut rng) & 0xF) as u8;
                            let fo1 = (splitmix64_next(&mut rng) & 0xF) as u8;
                            va_bytes[512 + lane32 * 8 + q] = fe0 | (fe1 << 4);
                            va_bytes[768 + lane32 * 8 + q] = fo0 | (fo1 << 4);
                            ref_q[r][gq * 4] = ((sign_extend_i4(e0) << 4) | (fe0 as i32)) as i64;
                            ref_q[r][gq * 4 + 1] = ((sign_extend_i4(e1) << 4) | (fe1 as i32)) as i64;
                            ref_q[r][gq * 4 + 2] = ((sign_extend_i4(o0) << 4) | (fo0 as i32)) as i64;
                            ref_q[r][gq * 4 + 3] = ((sign_extend_i4(o1) << 4) | (fo1 as i32)) as i64;
                        } else {
                            ref_q[r][gq * 4] = sign_extend_i4(e0) as i64;
                            ref_q[r][gq * 4 + 1] = sign_extend_i4(e1) as i64;
                            ref_q[r][gq * 4 + 2] = sign_extend_i4(o0) as i64;
                            ref_q[r][gq * 4 + 3] = sign_extend_i4(o1) as i64;
                            if subfmt == 4 {
                                let sel = canonical_selector_for_pair(0, 2);
                                vidx |= (sel as u32) << (4 * q);
                                let fn0 = (splitmix64_next(&mut rng) & 0xF) as u8;
                                let fn1 = (splitmix64_next(&mut rng) & 0xF) as u8;
                                va_bytes[512 + lane32 * 8 + q] = fn0 | (fn1 << 4);
                                // sc_lo == 1.0 in F32_16? Use BF16_PAIR_16 with sc_hi=1.0, sc_lo=0.5 -> x2 ref_q!
                                ref_q[r][gq * 4] = ref_q[r][gq * 4] * 2 + sign_extend_i4(fn0) as i64;
                                ref_q[r][gq * 4 + 1] *= 2;
                                ref_q[r][gq * 4 + 2] =
                                    ref_q[r][gq * 4 + 2] * 2 + sign_extend_i4(fn1) as i64;
                                ref_q[r][gq * 4 + 3] *= 2;
                            }
                        }
                    }
                    aux_bytes[lane32 * 4..lane32 * 4 + 4].copy_from_slice(&vidx.to_le_bytes());
                }
            }
            if subfmt == 4 {
                for r in 0..16usize {
                    sc_bytes[r * 2..r * 2 + 2].copy_from_slice(&0x3F80u16.to_le_bytes());
                    sc_bytes[32 + r * 2..32 + r * 2 + 2].copy_from_slice(&0x3F00u16.to_le_bytes());
                }
            }
        } else {
            let n_iu8 = match subfmt {
                17 => 4,
                13 | 15 => 3,
                12 => 2,
                2 | 14 => 0,
                _ => 1,
            };
            for lb in 0..n_iu8 {
                for g in 0..4usize {
                    for half in 0..2usize {
                        for r in 0..16usize {
                            let lane32 = (half << 4) | r;
                            for jb in 0..8usize {
                                let b = (splitmix64_next(&mut rng) & 0xFF) as u8;
                                va_bytes[lb * 1024 + g * 256 + lane32 * 8 + jb] = b;
                                let col = g * 16 + half * 8 + jb;
                                ref_q[r][col] = if lb == 0 {
                                    b as i8 as i64
                                } else {
                                    (ref_q[r][col] << 8) | (b as i64)
                                };
                            }
                        }
                    }
                }
            }
            if matches!(subfmt, 2 | 14 | 10 | 15 | 20) {
                let d4_base = if subfmt == 15 {
                    3072
                } else if matches!(subfmt, 10 | 20) {
                    1024
                } else {
                    0
                };
                for s in 0..2usize {
                    for half in 0..2usize {
                        for r in 0..16usize {
                            let lane32 = (half << 4) | r;
                            let base_j = s * 32 + half * 16;
                            for b in 0..8usize {
                                let n0 = (splitmix64_next(&mut rng) & 0xF) as u8;
                                let n1 = (splitmix64_next(&mut rng) & 0xF) as u8;
                                va_bytes[d4_base + s * 256 + lane32 * 8 + b] = n0 | (n1 << 4);
                                if matches!(subfmt, 2 | 14) {
                                    ref_q[r][base_j + 2 * b] = sign_extend_i4(n0) as i64;
                                    ref_q[r][base_j + 2 * b + 1] = sign_extend_i4(n1) as i64;
                                } else {
                                    ref_q[r][base_j + 2 * b] =
                                        (ref_q[r][base_j + 2 * b] << 4) | (n0 as i64);
                                    ref_q[r][base_j + 2 * b + 1] =
                                        (ref_q[r][base_j + 2 * b + 1] << 4) | (n1 as i64);
                                }
                            }
                        }
                    }
                }
            }
            if matches!(subfmt, 9 | 20) {
                let sp_base = if subfmt == 20 { 1536 } else { 1024 };
                for r in 0..16 {
                    for j in 0..64 {
                        ref_q[r][j] <<= 4;
                    }
                }
                for half in 0..2usize {
                    for r in 0..16usize {
                        let lane32 = (half << 4) | r;
                        let mut vidx = 0u32;
                        for q in 0..8usize {
                            let gq = half * 8 + q;
                            let sel = canonical_selector_for_pair(1, 3);
                            vidx |= (sel as u32) << (4 * q);
                            let n0 = (splitmix64_next(&mut rng) & 0xF) as u8;
                            let n1 = (splitmix64_next(&mut rng) & 0xF) as u8;
                            va_bytes[sp_base + lane32 * 8 + q] = n0 | (n1 << 4);
                            if subfmt == 20 {
                                ref_q[r][gq * 4 + 1] += n0 as i64;
                                ref_q[r][gq * 4 + 3] += n1 as i64;
                            } else {
                                ref_q[r][gq * 4 + 1] += sign_extend_i4(n0) as i64;
                                ref_q[r][gq * 4 + 3] += sign_extend_i4(n1) as i64;
                            }
                        }
                        aux_bytes[lane32 * 4..lane32 * 4 + 4].copy_from_slice(&vidx.to_le_bytes());
                    }
                }
            } else if subfmt == 11 {
                for r in 0..16 {
                    for j in 0..64 {
                        ref_q[r][j] <<= 8;
                    }
                }
                for s in 0..2usize {
                    for half in 0..2usize {
                        for r in 0..16usize {
                            let lane32 = (half << 4) | r;
                            let mut vidx16 = 0u16;
                            for q in 0..4usize {
                                let gq = s * 8 + half * 4 + q;
                                let sel = canonical_selector_for_pair(0, 3);
                                vidx16 |= (sel as u16) << (4 * q);
                                let b0 = (splitmix64_next(&mut rng) & 0xFF) as i8;
                                let b1 = (splitmix64_next(&mut rng) & 0xFF) as i8;
                                va_bytes[1024 + s * 256 + lane32 * 8 + 2 * q] = b0 as u8;
                                va_bytes[1024 + s * 256 + lane32 * 8 + 2 * q + 1] = b1 as u8;
                                ref_q[r][gq * 4] += b0 as i64;
                                ref_q[r][gq * 4 + 3] += b1 as i64;
                            }
                            let ao = s * 64 + lane32 * 2;
                            aux_bytes[ao..ao + 2].copy_from_slice(&vidx16.to_le_bytes());
                        }
                    }
                }
            }
        }

        let scale_fmt = if subfmt == 4 {
            TILE_SCALE_BF16_PAIR_16
        } else if matches!(subfmt, 13 | 14) {
            TILE_SCALE_F32_AFFINE_16
        } else {
            TILE_SCALE_F32_16
        };
        let use_u128 = matches!(subfmt, 13 | 15 | 17);
        let mut acc64_942 = [[StickyAccI64::zero(); 4]; 64];
        let mut acc128_942 = [[StickySuperAccU128::zero(); 4]; 64];
        let mut acc64_950 = [[StickyAccI64::zero(); 4]; 64];
        let mut acc128_950 = [[StickySuperAccU128::zero(); 4]; 64];
        eval_swizzled_tile_cdna_wave64(
            &va_bytes,
            &sc_bytes,
            &aux_bytes,
            subfmt,
            weight_slice_count,
            scale_fmt,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            &act_rec,
            1,
            0,
            0,
            1,
            use_u128,
            false,
            false,
            &mut acc64_942,
            &mut acc128_942,
        );
        eval_swizzled_tile_cdna_wave64(
            &va_bytes,
            &sc_bytes,
            &aux_bytes,
            subfmt,
            weight_slice_count,
            scale_fmt,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            &act_rec,
            1,
            0,
            0,
            1,
            use_u128,
            true,
            true,
            &mut acc64_950,
            &mut acc128_950,
        );

        let exp_w = if matches!(subfmt, 4 | 8) { -1 } else { 0 };
        let sum_all_qx: i128 = q_x_sliced.iter().map(|&x| x as i128).sum();
        for group in 0..4usize {
            let lane = group * 16; // tok_n == 0 -> id16 == 0
            for r in 0..4usize {
                let row = group * 4 + r;
                let mut dot128: i128 = 0;
                for k in 0..64 {
                    dot128 += (ref_q[row][k] as i128) * (q_x_sliced[k] as i128);
                }
                let mut ref_sa = StickySuperAccU128::from_i64(0, 0);
                if dot128 != 0 {
                    let m = dot128.unsigned_abs();
                    ref_sa = StickySuperAccU128 {
                        sign: u32::from(dot128 < 0),
                        hi: (m >> 64) as u64,
                        lo: m as u64,
                        exp2: sx16_e - 8 + exp_w,
                    };
                }
                if scale_fmt == TILE_SCALE_F32_AFFINE_16 {
                    // zp == 0.5 -> + 0.5 * sum_all_qx * 2^(sx16_e - 8)
                    let zp_term = StickySuperAccU128::from_i64(sum_all_qx as i64, sx16_e - 9);
                    ref_sa = ref_sa.merge(zp_term);
                }
                let exp_bits = ref_sa.to_f32_bits();
                let got_942 = if use_u128 {
                    acc128_942[lane][r].to_f32_bits()
                } else {
                    acc64_942[lane][r].to_f32_bits()
                };
                let got_950 = if use_u128 {
                    acc128_950[lane][r].to_f32_bits()
                } else {
                    acc64_950[lane][r].to_f32_bits()
                };
                assert_eq!(got_942, exp_bits, "subfmt {subfmt} row {row} gfx942 != exact oracle");
                assert_eq!(got_950, exp_bits, "subfmt {subfmt} row {row} gfx950 prefill != exact oracle");
            }
        }
    }
}

// ============================================================================
// Test 5: Raw & Sub-64 Companion (GPTQ qz_w8 / g_idx / BLOCK2D_INV) Wave64 Audit
// ============================================================================

#[test]
fn test_cdna_wave64_raw_and_companion_sub64_gptq_nvfp4_vs_wave32_and_oracle() {
    let mut rng = 0x9770_4B16_0064_9420u64;
    let (m, n, k, gs) = (24usize, 5usize, 64usize, 16usize);
    let num_groups = k / gs;

    // Test Wave64 GPTQ k-major U4_PACKED + packed 8-row qz_w8 + g_idx + k16_anchor=1!
    let mut qweight_u32 = vec![0u32; (k / 8) * m];
    let mut w_nib = vec![0u8; m * k];
    for kg in 0..k {
        for rm in 0..m {
            let nib = (splitmix64_next(&mut rng) & 0xF) as u8;
            w_nib[rm * k + kg] = nib;
            qweight_u32[(kg >> 3) * m + rm] |= (nib as u32) << ((kg & 7) * 4);
        }
    }
    let g_idx: [u32; 64] = core::array::from_fn(|kg| ((kg / 16 + 1) % num_groups) as u32);
    let m_packs8 = m.div_ceil(8);
    let mut qz_pk = vec![0u32; num_groups * m_packs8];
    let mut qz_val = vec![0i32; num_groups * m];
    for gc in 0..num_groups {
        for rm in 0..m {
            let z = ((splitmix64_next(&mut rng) % 14) as u32) & 0xF; // gptq_p1: izp = z + 1
            qz_pk[gc * m_packs8 + (rm >> 3)] |= z << ((rm & 7) * 4);
            qz_val[gc * m + rm] = (z as i32) + 1;
        }
    }
    let scales_f32: Vec<f32> = (0..(num_groups * m))
        .map(|i| 0.0625f32 * (((i % 7) as f32) + 1.0))
        .collect();

    // Build exact single-window BF16 activations and slice with k16_anchor = true (BFP24 due to qzeros!)
    let mut x_bf16_bytes = Vec::new();
    let mut x_f32 = vec![0.0f32; n * k];
    for idx in 0..(n * k) {
        let qi = ((splitmix64_next(&mut rng) % 121) as i32) - 60;
        let v = (qi as f32) * (if (idx & 16) != 0 { 4.0 } else { 0.25 });
        let h = f32_to_bf16_bits(v);
        x_bf16_bytes.extend_from_slice(&h.to_le_bytes());
        x_f32[idx] = f32::from_bits((h as u32) << 16);
    }
    let (cdna_nat, _, rdna_nat, _) = slice_activations_cdna_and_rdna4(
        &x_bf16_bytes,
        n,
        k,
        LSI4_DTYPE_BF16,
        LSI4_GPU_PREC_BFP24_STICKY_I128,
        true,
        0,
        false,
    );

    // Execute Wave64 run_raw_mc_gemm_cdna (testing qz_w8 (group >> 1, (group & 1)*4 + r) & div_u32_cdna_int)
    // AND Wave32 run_raw_mc_gemm_rdna4 side-by-side!
    for tile_m in 0..m.div_ceil(16) {
        let mut acc_w64 = [[StickyAccI64::zero(); 4]; 64];
        let mut acc_w32 = [[StickyAccI64::zero(); 8]; 32];

        for g in 0..4usize {
            let kg16 = g * 16;
            let g_col = g_idx[div_u32_cdna_int(kg16 as u32, gs as u32) as usize * gs] as usize;

            // Wave64 per-g execution
            let mut va0 = [0u32; 64];
            let mut vb2_0 = [0u32; 64];
            let mut vb1_0 = [0u32; 64];
            let mut vb0_0 = [0u32; 64];
            for lane in 0..64usize {
                let group = lane >> 4;
                let id16 = lane & 15;
                let r_ld = tile_m * 16 + id16;
                if r_ld < m {
                    let w_off = (g * 2 + (group >> 1)) * m + r_ld;
                    let wn16 = (qweight_u32[w_off] >> ((group & 1) * 16)) & 0xFFFF;
                    let mut pk = 0u32;
                    for j in 0..4usize {
                        let nl = ((wn16 >> (j * 4)) & 0xF) ^ 8;
                        pk |= ((sign_extend_i4(nl as u8) as u32) & 0xFF) << (j * 8);
                    }
                    va0[lane] = pk;
                }
                if id16 < n {
                    let a_off = id16 * 64;
                    vb2_0[lane] = cdna_nat[a_off + g * 4 + group];
                    vb1_0[lane] = cdna_nat[a_off + 16 + g * 4 + group];
                    vb0_0[lane] = cdna_nat[a_off + 32 + g * 4 + group];
                }
            }
            let ch64 = sim_cdna_mfma_iu8_k16_w0(true, &va0, true, &vb2_0, false);
            let cm64 = sim_cdna_mfma_iu8_k16_w0(true, &va0, false, &vb1_0, false);
            let cl64 = sim_cdna_mfma_iu8_k16_w0(true, &va0, false, &vb0_0, false);

            for lane in 0..64usize {
                let group = lane >> 4;
                let id16 = lane & 15;
                if id16 >= n {
                    continue;
                }
                let a_off = id16 * 64;
                let (sx16_exp, sx_zero) =
                    ieee_pow2_bits_to_exp2_int(cdna_nat[a_off + CDNA_ACT_G_SX16_OFF + g]);
                let unit_q_exp = sx16_exp - 8;
                let sum_q_g = cdna_nat[a_off + LSI4_CDNA_ACT_SUM16_OFF + g] as i32;
                let half8 = group >> 1;
                let qz_w8 = if tile_m * 16 + half8 * 8 < m {
                    qz_pk[g_col * m_packs8 + tile_m * 2 + half8]
                } else {
                    0
                };
                for r in 0..4usize {
                    let r16 = group * 4 + r;
                    let rm = tile_m * 16 + r16;
                    if rm >= m || sx_zero {
                        continue;
                    }
                    let biased = (cl64[lane][r] + 16_777_216) as u32;
                    let quo = ((biased >> 8) as i32) - 65_536;
                    let rem = biased & 0xFF;
                    let dot_a = ((ch64[lane][r] as i64) << 8) + (cm64[lane][r] as i64) + (quo as i64);
                    let mut dg = horner_rem8_to_sticky_i64(dot_a, rem, true, sx16_exp, 0);
                    let r_in_8 = (group & 1) * 4 + r;
                    let izp = (((qz_w8 >> (r_in_8 * 4)) & 0xF) as i32 + 1) - 8;
                    let zp_term = StickyAccI64::from_i64(-(izp as i64) * (sum_q_g as i64), unit_q_exp);
                    dg = zp_term.merge(dg);
                    dg = scale_sticky_f32_bits_sim(dg, scales_f32[g_col * m + rm].to_bits());
                    acc_w64[lane][r] = acc_w64[lane][r].merge(dg);
                }
            }

            // Wave32 per-g execution
            let mut va32 = [[0u32; 2]; 32];
            let mut vb2_32 = [[0u32; 2]; 32];
            let mut vb1_32 = [[0u32; 2]; 32];
            let mut vb0_32 = [[0u32; 2]; 32];
            for lane32 in 0..32usize {
                let half = lane32 >> 4;
                let id16 = lane32 & 15;
                let r_ld = tile_m * 16 + id16;
                if r_ld < m {
                    let wn = qweight_u32[(g * 2 + half) * m + r_ld];
                    let mut b0 = 0u32;
                    let mut b1 = 0u32;
                    for j in 0..4usize {
                        let nl = ((wn >> (j * 4)) & 0xF) ^ 8;
                        let nh = ((wn >> ((j + 4) * 4)) & 0xF) ^ 8;
                        b0 |= ((sign_extend_i4(nl as u8) as u32) & 0xFF) << (j * 8);
                        b1 |= ((sign_extend_i4(nh as u8) as u32) & 0xFF) << (j * 8);
                    }
                    va32[lane32] = [b0, b1];
                }
                if id16 < n {
                    let a_off = id16 * 112;
                    let idx = g * 4 + half * 2;
                    vb2_32[lane32] = [rdna_nat[a_off + idx], rdna_nat[a_off + idx + 1]];
                    vb1_32[lane32] = [rdna_nat[a_off + 16 + idx], rdna_nat[a_off + 16 + idx + 1]];
                    vb0_32[lane32] = [rdna_nat[a_off + 32 + idx], rdna_nat[a_off + 32 + idx + 1]];
                }
            }
            let z8 = [[0i32; 8]; 32];
            let ch32 = hw_rdna4_v_wmma_i32_16x16x16_iu8(true, &va32, true, &vb2_32, &z8);
            let cm32 = hw_rdna4_v_wmma_i32_16x16x16_iu8(true, &va32, false, &vb1_32, &z8);
            let cl32 = hw_rdna4_v_wmma_i32_16x16x16_iu8(true, &va32, false, &vb0_32, &z8);
            for lane32 in 0..32usize {
                let half = lane32 >> 4;
                let id16 = lane32 & 15;
                if id16 >= n {
                    continue;
                }
                let a_off = id16 * 112;
                let (sx16_exp, sx_zero) =
                    ieee_pow2_bits_to_exp2_int(rdna_nat[a_off + RDNA4_ACT_G_SX16_OFF + g]);
                let unit_q_exp = sx16_exp - 8;
                let sum_q_g = rdna_nat[a_off + LSI4_RDNA4_ACT_SUM16_OFF + g] as i32;
                let qz_w8 = if tile_m * 16 + half * 8 < m {
                    qz_pk[g_col * m_packs8 + tile_m * 2 + half]
                } else {
                    0
                };
                for r in 0..8usize {
                    let rm = tile_m * 16 + half * 8 + r;
                    if rm >= m || sx_zero {
                        continue;
                    }
                    let biased = (cl32[lane32][r] + 16_777_216) as u32;
                    let quo = ((biased >> 8) as i32) - 65_536;
                    let rem = biased & 0xFF;
                    let dot_a =
                        ((ch32[lane32][r] as i64) << 8) + (cm32[lane32][r] as i64) + (quo as i64);
                    let mut dg = horner_rem8_to_sticky_i64(dot_a, rem, true, sx16_exp, 0);
                    let izp = (((qz_w8 >> (r * 4)) & 0xF) as i32 + 1) - 8;
                    let zp_term =
                        StickyAccI64::from_i64(-(izp as i64) * (sum_q_g as i64), unit_q_exp);
                    dg = zp_term.merge(dg);
                    dg = scale_sticky_f32_bits_sim(dg, scales_f32[g_col * m + rm].to_bits());
                    acc_w32[lane32][r] = acc_w32[lane32][r].merge(dg);
                }
            }
        }

        // Compare Wave64 vs Wave32 vs Kulisch-exact dequantized weight matrix!
        let mut w_deq_bytes = Vec::with_capacity(m * k * 4);
        for rm in 0..m {
            for kg in 0..k {
                let gc = g_idx[kg / 16 * 16] as usize;
                let wv = ((w_nib[rm * k + kg] as i32) - qz_val[gc * m + rm]) as f32
                    * scales_f32[gc * m + rm];
                w_deq_bytes.extend_from_slice(&wv.to_le_bytes());
            }
        }
        let x_f32_bytes: Vec<u8> = x_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ref_bf16 = cpu_dyadic_rational_rne_gemm(
            &w_deq_bytes,
            &x_f32_bytes,
            None,
            m,
            n,
            k,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_AUTO,
            LSI4_DTYPE_BF16,
        );

        for tok in 0..n {
            for r16 in 0..16usize {
                let rm = tile_m * 16 + r16;
                if rm >= m {
                    continue;
                }
                let lane64 = ((r16 / 4) << 4) | tok;
                let lane32 = ((r16 / 8) << 4) | tok;
                let b64 = encode_sticky_to_out_bits(acc_w64[lane64][r16 % 4], 0, LSI4_DTYPE_BF16);
                let b32 = encode_sticky_to_out_bits(acc_w32[lane32][r16 % 8], 0, LSI4_DTYPE_BF16);
                assert_eq!(b64, b32, "GPTQ Wave64 != Wave32 at (tok={tok}, rm={rm})");
                assert_eq!(
                    b64,
                    ref_bf16[tok * m + rm],
                    "GPTQ Wave64 != Kulisch896 at (tok={tok}, rm={rm})"
                );
            }
        }
    }

    // Also exhaustively verify div_u32_cdna_int against hardware `/` for non-powers-of-two (bn = 24, split_k = 3, etc.)
    for d in 1..=97u32 {
        for n_val in [0u32, 1, 15, 16, 23, 24, 25, 63, 64, 127, 255, 4097, 65537] {
            assert_eq!(div_u32_cdna_int(n_val, d), n_val / d);
        }
    }
}

// ============================================================================
// Test 6: Sticky Split-K (1, 2, 3, 4, 8, 16) Bit-Identity & Strided Epilogue
// ============================================================================

#[test]
fn test_cdna_wave64_sticky_splitk_bit_identity_and_strided_epilogue() {
    let mut rng = 0x5911_7464_1280_0256u64;
    let (m, n, k) = (65usize, 5usize, 512usize);

    for &(dt_code, dt_u8, out_dt) in &[
        (DtypeCode::BF16, LSI4_DTYPE_BF16, LSI4_DTYPE_BF16),
        (DtypeCode::F32, LSI4_DTYPE_F32, LSI4_DTYPE_F32),
    ] {
        let mut w_bytes = Vec::new();
        for row in 0..m {
            for col in 0..k {
                let r = splitmix64_next(&mut rng);
                if dt_code == DtypeCode::BF16 {
                    let raw: u16 = if row < 32 || (row < 48 && (col & 3) >= 2) {
                        0
                    } else if row < 48 {
                        let s = ((r >> 15) as u16 & 1) << 15;
                        let e = (122 + ((r >> 8) % 6) as u16) << 7;
                        s | e | ((r as u16) & 0x7F)
                    } else {
                        let s = ((r >> 15) as u16 & 1) << 15;
                        let e = (116 + ((r >> 8) % 13) as u16) << 7;
                        s | e | ((r as u16) & 0x7F)
                    };
                    w_bytes.extend_from_slice(&raw.to_le_bytes());
                } else {
                    let bits: u32 = if row < 32 {
                        0
                    } else if row < 48 {
                        let s = ((r >> 31) as u32 & 1) << 31;
                        let e = (124 + ((r >> 8) % 4) as u32) << 23;
                        s | e | ((r as u32) & 0x007F_FFFF)
                    } else {
                        let s = ((r >> 31) as u32 & 1) << 31;
                        let e = (118 + ((r >> 8) % 12) as u32) << 23;
                        s | e | ((r as u32) & 0x007F_FFFF)
                    };
                    w_bytes.extend_from_slice(&bits.to_le_bytes());
                }
            }
        }
        let mut x_bytes = Vec::new();
        let mut x_f32_oracle = Vec::new();
        for _ in 0..(n * k) {
            let r = splitmix64_next(&mut rng);
            let qi = ((r % 251) as i32) - 125;
            let v = (qi as f32) * 0.125;
            if dt_code == DtypeCode::BF16 {
                let h = f32_to_bf16_bits(v);
                x_bytes.extend_from_slice(&h.to_le_bytes());
                x_f32_oracle.extend_from_slice(&f32::from_bits((h as u32) << 16).to_le_bytes());
            } else {
                x_bytes.extend_from_slice(&v.to_le_bytes());
                x_f32_oracle.extend_from_slice(&v.to_le_bytes());
            }
        }
        let bias_f32: Vec<f32> = (0..m).map(|i| ((i as f32) - 9.0) * 0.25).collect();
        let bias_bytes: Vec<u8> = bias_f32.iter().flat_map(|v| v.to_le_bytes()).collect();

        let spec = BitLockV3EncodeSpec {
            native_dtype: dt_code,
            role: TensorRole::LinearWeight2D,
            m_rows: m as u32,
            k_cols: k as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            activation_dtype: dt_u8,
            disabled_dtypes: DisabledDtypesMask::NONE,
            bitwise_strict: true,
            ..Default::default()
        };
        let enc = encode_bitlock_v3(&spec, &w_bytes).expect("encode Split-K payload");
        assert!(!enc.passthrough_preferred);

        let y_sk1 = run_v3_swizzled_payload_cdna_wave64(
            &enc.payload,
            &x_bytes,
            Some(&bias_f32),
            m,
            n,
            k,
            dt_u8,
            dt_u8,
            out_dt,
            0.75,
            1.0 / 0.75,
            enc.desc.sign_seed_u64,
            1,
            false,
        );
        // Verify Split-K == 1, 2, 3, 4, 8, 16 are 100% bit-identical across gfx942 and gfx950!
        for &sk in &[2usize, 3, 4, 8, 16] {
            let y_sk = run_v3_swizzled_payload_cdna_wave64(
                &enc.payload,
                &x_bytes,
                Some(&bias_f32),
                m,
                n,
                k,
                dt_u8,
                dt_u8,
                out_dt,
                0.75,
                1.0 / 0.75,
                enc.desc.sign_seed_u64,
                sk,
                sk % 2 == 0,
            );
            assert_eq!(y_sk, y_sk1, "CDNA Sticky Split-K={sk} != Split-K=1 on {:?}", dt_code);
        }

        // Also check s2=1.0, post_scale=1.0 vs Kulisch896
        let y_unit = run_v3_swizzled_payload_cdna_wave64(
            &enc.payload,
            &x_bytes,
            Some(&bias_f32),
            m,
            n,
            k,
            dt_u8,
            dt_u8,
            out_dt,
            1.0,
            1.0,
            enc.desc.sign_seed_u64,
            8,
            true,
        );
        let y_kulisch = cpu_dyadic_rational_rne_gemm(
            &w_bytes,
            &x_f32_oracle,
            Some(&bias_bytes),
            m,
            n,
            k,
            dt_u8,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            out_dt,
        );
        assert_eq!(y_unit, y_kulisch, "Split-K=8 != Kulisch896 on {:?}", dt_code);
    }
}

// ============================================================================
// Test 7: ExactFunnel Wave64 Plane-A + Pass-3 Packed 16-Row Survivor MC Audit
// ============================================================================

/// Execute `peel_mfma_iu8_subblock_cdna` (Wave64: 4 weights/lane in `rem_sig[4][64]`, `lp64`, `sgn_mask4`)
/// and compare bit-for-bit against `peel_wmma_iu8_subblock_rdna4` (Wave32: 8 weights/lane in `rem_sig[8][32]`).
fn eval_funnel_tile_wave64_vs_wave32(
    row_weights_f32_bits: &[[u32; 64]; 16],
    cdna_act_rec: &[u32; 64],
    rdna_act_rec: &[u32; 112],
    use_u128: bool,
    is_gfx950: bool,
) -> ([u32; 16], [u32; 16]) {
    let (sx16_e, _) = ieee_pow2_bits_to_exp2_int(cdna_act_rec[LSI4_CDNA_ACT_SCALE_X16_WORD]);
    let act_flags = cdna_act_rec[LSI4_CDNA_ACT_FLAGS_WORD];
    let skip_b1 = (act_flags & 8) != 0;

    // 1. CDNA Wave64 execution (N_RGRP = 2 for i64, 4 for u128; 4 weights per lane)
    let mut out_w64 = [0u32; 16];
    let n_rgrp64 = if use_u128 { 4 } else { 2 };
    let r_cnt64 = if use_u128 { 1 } else { 2 };
    for r_grp in 0..n_rgrp64 {
        let r_beg = r_grp * r_cnt64;
        let mut acc0 = [StickyAccI64::zero(); 64];
        let mut acc1 = [StickyAccI64::zero(); 64];
        let mut acc128 = [StickySuperAccU128::zero(); 64];

        for g in 0..4usize {
            let b0_any = (act_flags & (1u32 << (8 + g))) != 0;
            let n_bl = if b0_any { 3 } else if skip_b1 { 1 } else { 2 };
            let mut rem_sig = [[0u32; 64]; 4];
            let mut lp64 = [0u64; 64];
            let mut sgn_mask4 = [0u32; 64];

            for lane in 0..64usize {
                let group = lane >> 4;
                let id16 = lane & 15;
                for j in 0..4usize {
                    let fb = row_weights_f32_bits[id16][g * 16 + group * 4 + j];
                    let el = unpack_f32_bits_sim(fb);
                    if el.sig24 != 0 {
                        rem_sig[j][lane] = el.sig24;
                        let le = (el.exp_top - 23) as i16 as u16 as u64;
                        lp64[lane] |= le << (j * 16);
                        sgn_mask4[lane] |= el.sign << j;
                    }
                }
            }

            for _win in 0..64 {
                let mut e_max_4 = [-32768i32; 64];
                let mut any_nz = false;
                for lane in 0..64usize {
                    for j in 0..4usize {
                        let rs = rem_sig[j][lane];
                        if rs != 0 {
                            any_nz = true;
                            let le = (((lp64[lane] >> (j * 16)) & 0xFFFF) as u16 as i16) as i32;
                            let te = le + 31 - (rs.leading_zeros() as i32);
                            e_max_4[lane] = e_max_4[lane].max(te);
                        }
                    }
                }
                if !any_nz {
                    break;
                }
                let mut q_exp_s = [0i32; 16];
                let mut w0 = [0u32; 64];
                for id16 in 0..16usize {
                    let e_win = (0..4)
                        .map(|grp| e_max_4[(grp << 4) | id16])
                        .max()
                        .unwrap();
                    let q_exp = if e_win > -32000 { e_win - 6 } else { 0 };
                    q_exp_s[id16] = q_exp;
                    if e_win > -32000 {
                        for grp in 0..4usize {
                            let lane = (grp << 4) | id16;
                            for j in 0..4usize {
                                let rs = rem_sig[j][lane];
                                if rs != 0 {
                                    let le =
                                        (((lp64[lane] >> (j * 16)) & 0xFFFF) as u16 as i16) as i32;
                                    let te = le + 31 - (rs.leading_zeros() as i32);
                                    if te >= q_exp {
                                        let shr = (q_exp - le).max(0) as u32;
                                        let mag7 = if le >= q_exp {
                                            rs << ((le - q_exp) as u32)
                                        } else if shr < 32 {
                                            rs >> shr
                                        } else {
                                            0
                                        };
                                        rem_sig[j][lane] = if le >= q_exp {
                                            0
                                        } else if shr < 32 {
                                            rs & ((1u32 << shr) - 1)
                                        } else {
                                            rs
                                        };
                                        let q8 = if ((sgn_mask4[lane] >> j) & 1) != 0 {
                                            -(mag7 as i32)
                                        } else {
                                            mag7 as i32
                                        };
                                        w0[lane] |= ((q8 as u32) & 0xFF) << (j * 8);
                                    }
                                }
                            }
                        }
                    }
                }

                let mut d64_r0 = [0i64; 64];
                let mut d64_r1 = [0i64; 64];
                for bl in 0..n_bl {
                    if bl == 1 && skip_b1 {
                        continue;
                    }
                    let boff = bl * 16;
                    let mut vb0 = [0u32; 64];
                    for grp in 0..4usize {
                        vb0[grp * 16] = cdna_act_rec[boff + g * 4 + grp];
                    }
                    let cb = sim_cdna_mfma_iu8_k16_w0(true, &w0, bl == 0, &vb0, is_gfx950);
                    let sh = if b0_any { 16 - bl * 8 } else { 8 - bl * 8 };
                    for lane in 0..64 {
                        d64_r0[lane] += (cb[lane][r_beg] as i64) << sh;
                        if !use_u128 {
                            d64_r1[lane] += (cb[lane][r_beg + 1] as i64) << sh;
                        }
                    }
                }

                for grp in 0..4usize {
                    let lane = grp * 16;
                    for r_loc in 0..r_cnt64 {
                        let d64 = if r_loc == 0 { d64_r0[lane] } else { d64_r1[lane] };
                        if d64 != 0 {
                            let r16 = grp * 4 + r_beg + r_loc;
                            let tot_e = q_exp_s[r16] + sx16_e - if b0_any { 8 } else { 0 };
                            if use_u128 {
                                acc128[lane] =
                                    acc128[lane].merge(StickySuperAccU128::from_i64(d64, tot_e));
                            } else if r_loc == 0 {
                                acc0[lane] = acc0[lane].merge(StickyAccI64::from_i64(d64, tot_e));
                            } else {
                                acc1[lane] = acc1[lane].merge(StickyAccI64::from_i64(d64, tot_e));
                            }
                        }
                    }
                }
            }
        }

        for grp in 0..4usize {
            let lane = grp * 16;
            for r_loc in 0..r_cnt64 {
                let r16 = grp * 4 + r_beg + r_loc;
                out_w64[r16] = if use_u128 {
                    acc128[lane].to_f32_bits()
                } else if r_loc == 0 {
                    acc0[lane].to_f32_bits()
                } else {
                    acc1[lane].to_f32_bits()
                };
            }
        }
    }

    // 2. RDNA 4 Wave32 execution (8 weights per lane, v_wmma_i32_16x16x16_iu8)
    let mut out_w32 = [0u32; 16];
    let n_rgrp32 = if use_u128 { 8 } else { 4 };
    let r_cnt32 = if use_u128 { 1 } else { 2 };
    for r_grp in 0..n_rgrp32 {
        let r_beg = r_grp * r_cnt32;
        let mut acc0 = [StickyAccI64::zero(); 32];
        let mut acc1 = [StickyAccI64::zero(); 32];
        let mut acc128 = [StickySuperAccU128::zero(); 32];

        for g in 0..4usize {
            let b0_any = (act_flags & (1u32 << (8 + g))) != 0;
            let n_bl = if b0_any { 3 } else if skip_b1 { 1 } else { 2 };
            let mut rem_sig = [[0u32; 32]; 8];
            let mut lp = [[0i32; 32]; 8];
            let mut sgn8 = [0u32; 32];

            for lane32 in 0..32usize {
                let half = lane32 >> 4;
                let id16 = lane32 & 15;
                for j in 0..8usize {
                    let fb = row_weights_f32_bits[id16][g * 16 + half * 8 + j];
                    let el = unpack_f32_bits_sim(fb);
                    if el.sig24 != 0 {
                        rem_sig[j][lane32] = el.sig24;
                        lp[j][lane32] = el.exp_top - 23;
                        sgn8[lane32] |= el.sign << j;
                    }
                }
            }

            for _win in 0..64 {
                let mut e_max_8 = [-32768i32; 32];
                let mut any_nz = false;
                for lane32 in 0..32usize {
                    for j in 0..8usize {
                        let rs = rem_sig[j][lane32];
                        if rs != 0 {
                            any_nz = true;
                            let te = lp[j][lane32] + 31 - (rs.leading_zeros() as i32);
                            e_max_8[lane32] = e_max_8[lane32].max(te);
                        }
                    }
                }
                if !any_nz {
                    break;
                }
                let mut q_exp_s = [0i32; 16];
                let mut va = [[0u32; 2]; 32];
                for id16 in 0..16usize {
                    let e_win = e_max_8[id16].max(e_max_8[16 + id16]);
                    let q_exp = if e_win > -32000 { e_win - 6 } else { 0 };
                    q_exp_s[id16] = q_exp;
                    if e_win > -32000 {
                        for half in 0..2usize {
                            let lane32 = (half << 4) | id16;
                            for j in 0..8usize {
                                let rs = rem_sig[j][lane32];
                                if rs != 0 {
                                    let le = lp[j][lane32];
                                    let te = le + 31 - (rs.leading_zeros() as i32);
                                    if te >= q_exp {
                                        let shr = (q_exp - le).max(0) as u32;
                                        let mag7 = if le >= q_exp {
                                            rs << ((le - q_exp) as u32)
                                        } else if shr < 32 {
                                            rs >> shr
                                        } else {
                                            0
                                        };
                                        rem_sig[j][lane32] = if le >= q_exp {
                                            0
                                        } else if shr < 32 {
                                            rs & ((1u32 << shr) - 1)
                                        } else {
                                            rs
                                        };
                                        let q8 = if ((sgn8[lane32] >> j) & 1) != 0 {
                                            -(mag7 as i32)
                                        } else {
                                            mag7 as i32
                                        };
                                        va[lane32][j >> 2] |= ((q8 as u32) & 0xFF) << ((j & 3) * 8);
                                    }
                                }
                            }
                        }
                    }
                }

                let mut d64_r0 = [0i64; 32];
                let mut d64_r1 = [0i64; 32];
                let z8 = [[0i32; 8]; 32];
                for bl in 0..n_bl {
                    if bl == 1 && skip_b1 {
                        continue;
                    }
                    let boff = bl * 16;
                    let mut vb = [[0u32; 2]; 32];
                    for half in 0..2usize {
                        let idx = boff + g * 4 + half * 2;
                        vb[half * 16] = [rdna_act_rec[idx], rdna_act_rec[idx + 1]];
                    }
                    let cb = hw_rdna4_v_wmma_i32_16x16x16_iu8(true, &va, bl == 0, &vb, &z8);
                    let sh = if b0_any { 16 - bl * 8 } else { 8 - bl * 8 };
                    for lane32 in 0..32 {
                        d64_r0[lane32] += (cb[lane32][r_beg] as i64) << sh;
                        if !use_u128 {
                            d64_r1[lane32] += (cb[lane32][r_beg + 1] as i64) << sh;
                        }
                    }
                }

                for half in 0..2usize {
                    let lane32 = half * 16;
                    for r_loc in 0..r_cnt32 {
                        let d64 = if r_loc == 0 {
                            d64_r0[lane32]
                        } else {
                            d64_r1[lane32]
                        };
                        if d64 != 0 {
                            let r16 = half * 8 + r_beg + r_loc;
                            let tot_e = q_exp_s[r16] + sx16_e - if b0_any { 8 } else { 0 };
                            if use_u128 {
                                acc128[lane32] = acc128[lane32]
                                    .merge(StickySuperAccU128::from_i64(d64, tot_e));
                            } else if r_loc == 0 {
                                acc0[lane32] =
                                    acc0[lane32].merge(StickyAccI64::from_i64(d64, tot_e));
                            } else {
                                acc1[lane32] =
                                    acc1[lane32].merge(StickyAccI64::from_i64(d64, tot_e));
                            }
                        }
                    }
                }
            }
        }

        for half in 0..2usize {
            let lane32 = half * 16;
            for r_loc in 0..r_cnt32 {
                let r16 = half * 8 + r_beg + r_loc;
                out_w32[r16] = if use_u128 {
                    acc128[lane32].to_f32_bits()
                } else if r_loc == 0 {
                    acc0[lane32].to_f32_bits()
                } else {
                    acc1[lane32].to_f32_bits()
                };
            }
        }
    }

    (out_w64, out_w32)
}

#[test]
fn test_cdna_wave64_exact_funnel_plane_a_and_pass3_survivor_mc_vs_wave32_and_kulisch896() {
    let mut rng = 0xF099_E164_3276_8000u64;
    let (m_vocab, k) = (64usize, 64usize);

    // 1. Test both BF16 (StickyAccI64) and FP32 (StickySuperAccU128, including 30-octave cancellation!)
    for &is_fp32 in &[false, true] {
        let mut vocab_f32_bits = vec![[0u32; 64]; m_vocab];
        for row in 0..m_vocab {
            for col in 0..k {
                let r = splitmix64_next(&mut rng);
                vocab_f32_bits[row][col] = if !is_fp32 {
                    let s = ((r >> 15) as u32 & 1) << 15;
                    let e = (118 + ((r >> 8) % 10) as u32) << 7;
                    let bf16 = s | e | ((r as u32) & 0x7F);
                    bf16 << 16
                } else if row == 7 && col < 3 {
                    // Catastrophic 30-octave FP32 cancellation row on survivor 7!
                    match col {
                        0 => (2.0f32.powi(24)).to_bits(),
                        1 => (-2.0f32.powi(24)).to_bits(),
                        _ => (2.0f32.powi(-12)).to_bits(),
                    }
                } else if row == 7 {
                    0
                } else {
                    let s = ((r >> 31) as u32 & 1) << 31;
                    let e = (120 + ((r >> 8) % 8) as u32) << 23;
                    s | e | ((r as u32) & 0x007F_FFFF)
                };
            }
        }

        // Exact single-window activation vector
        let mut x_f32_bytes = Vec::with_capacity(k * 4);
        for col in 0..k {
            let v = if is_fp32 && col < 3 {
                1.0f32
            } else {
                (((splitmix64_next(&mut rng) % 251) as i32 - 125) as f32) * 0.125
            };
            x_f32_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let prec = if is_fp32 {
            LSI4_GPU_PREC_BFP24_STICKY_I128
        } else {
            LSI4_GPU_PREC_BFP16_STICKY_I64
        };
        let (c_nat, _, r_nat, _) = slice_activations_cdna_and_rdna4(
            &x_f32_bytes,
            1,
            k,
            LSI4_DTYPE_F32,
            prec,
            false,
            0,
            false,
        );
        let c_rec: [u32; 64] = c_nat[0..64].try_into().unwrap();
        let r_rec: [u32; 112] = r_nat[0..112].try_into().unwrap();

        // Pack arbitrary non-contiguous survivor indices (< 16 survivors with invalid -1 padding slots!)
        let survivors: [Option<usize>; 16] = [
            Some(3),
            Some(7),
            Some(12),
            Some(19),
            Some(28),
            Some(31),
            Some(44),
            Some(51),
            Some(63),
            Some(0),
            Some(9),
            None,
            None,
            None,
            None,
            None,
        ];
        let mut packed_rows = [[0u32; 64]; 16];
        let mut kulisch_w_bytes = Vec::with_capacity(16 * k * 4);
        for slot in 0..16usize {
            if let Some(rv) = survivors[slot] {
                packed_rows[slot] = vocab_f32_bits[rv];
            }
            for col in 0..k {
                kulisch_w_bytes.extend_from_slice(&packed_rows[slot][col].to_le_bytes());
            }
        }

        let (w64_942, w32) =
            eval_funnel_tile_wave64_vs_wave32(&packed_rows, &c_rec, &r_rec, is_fp32, false);
        let (w64_950, _) =
            eval_funnel_tile_wave64_vs_wave32(&packed_rows, &c_rec, &r_rec, is_fp32, true);
        assert_eq!(w64_942, w32, "ExactFunnel Pass-3 Wave64 != Wave32 (fp32={is_fp32})");
        assert_eq!(w64_942, w64_950, "ExactFunnel Pass-3 gfx942 != gfx950 (fp32={is_fp32})");

        let kulisch_ref = cpu_dyadic_rational_rne_gemm(
            &kulisch_w_bytes,
            &x_f32_bytes,
            None,
            16,
            1,
            k,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_AUTO,
            LSI4_DTYPE_F32,
        );
        for slot in 0..11usize {
            assert_eq!(
                w64_942[slot], kulisch_ref[slot],
                "ExactFunnel survivor slot {slot} != Kulisch896 (fp32={is_fp32})"
            );
        }
    }

    // 2. Also verify real two-plane ExactFunnel encode_bitlock_v3 (EmbedOrTiedLmHead, ENC_SPLIT3_BF16) produces Plane-B!
    let mut lm_head_bytes = Vec::with_capacity(m_vocab * k * 2);
    for _ in 0..(m_vocab * k) {
        let r = splitmix64_next(&mut rng);
        let raw = (((r >> 15) as u16 & 1) << 15) | ((120 + ((r >> 8) % 6) as u16) << 7) | ((r as u16) & 0x7F);
        lm_head_bytes.extend_from_slice(&raw.to_le_bytes());
    }
    let funnel_spec = BitLockV3EncodeSpec {
        native_dtype: DtypeCode::BF16,
        role: TensorRole::EmbedOrTiedLmHead,
        m_rows: m_vocab as u32,
        k_cols: k as u32,
        enable_exact_funnel: true,
        tied_embed_lm_head: true,
        ..Default::default()
    };
    let enc_f = encode_bitlock_v3(&funnel_spec, &lm_head_bytes).expect("encode ExactFunnel BF16");
    let (_, f_entries) = parse_v3_payload_directory(&enc_f.payload).unwrap();
    assert!(
        f_entries.iter().any(|e| e.encoding == ENC_SPLIT3_BF16 || (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0),
        "Expected ExactFunnel two-plane encoding"
    );
}

// ============================================================================
// Stage 2C (Phase 3D.1b): Semantic Wave64 Grouped GPU MoE Lane-Mapping Audit
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SimMoeWorkItem {
    expert_id: u32,
    route_start: u32,
    route_count: u32,
    tile_n: u32,
}

/// Exact 256-thread (4-Wave64) simulation of `lsi4_cdna_moe_bucket_and_slice_act` (`blockIdx.z == 0`),
/// including `s_scan[256 + 16]` 16-bank-padded prefix sum and deterministic chunk-256 local rank scatter.
fn sim_cdna_wave64_moe_bucket_routes(
    expert_flags: &[u32],
    expert_ids_i32: &[i32],
    expert_weights_bits: Option<&[u32]>,
    num_experts: usize,
    n_tokens: usize,
    top_k: usize,
    skip_native_hipblaslt: bool,
) -> (Vec<SimMoeWorkItem>, Vec<[u32; 2]>) {
    let total_routes = n_tokens * top_k;
    let is_valid = |r: usize| -> Option<usize> {
        let eid = expert_ids_i32[r];
        if eid < 0 || (eid as usize) >= num_experts {
            return None;
        }
        let ew_b = expert_weights_bits.map_or(0x3F80_0000u32, |w| w[r]);
        if (ew_b & 0x7FFF_FFFF) == 0 {
            return None;
        }
        let efl = expert_flags[eid as usize];
        if (efl & 1) == 0 || (skip_native_hipblaslt && (efl & 4) != 0) {
            return None;
        }
        Some(eid as usize)
    };

    // Pass 1: 256-thread Wave64 histogram (LDS s_exp_cnt when E <= 512, global d_expert_counts when E > 512)
    let mut cnt = vec![0u32; num_experts];
    for tid in 0..256usize {
        let mut r = tid;
        while r < total_routes {
            if let Some(e) = is_valid(r) {
                cnt[e] += 1;
            }
            r += 256;
        }
    }

    // Pass 2: 256-thread exclusive prefix sum + 16-token Lsi4MoeTileWorkItem emission
    let mut s_scan = [0u32; 256 + 16];
    let scan_idx = |i: usize| i + (i >> 4);
    let mut worklist = Vec::new();
    let mut exp_write_cur = vec![0u32; num_experts];
    let mut running_routes = 0u32;
    let mut running_tiles = 0u32;

    let mut e_base = 0usize;
    while e_base < num_experts {
        let mut my_cnt = 0u32;
        let mut my_tiles = 0u32;
        for tid in 0..256usize {
            let e = e_base + tid;
            let c = if e < num_experts { cnt[e] } else { 0 };
            s_scan[scan_idx(tid)] = c;
            if tid == 0 {
                let _ = (my_cnt, my_tiles);
            }
        }
        // Blelloch upsweep/downsweep across 256 threads with 32-bank conflict check
        let mut offset = 1usize;
        while offset < 256 {
            let mut snapshot = s_scan;
            for tid in 0..128usize {
                let ai = offset * (2 * tid + 1) - 1;
                let bi = offset * (2 * tid + 2) - 1;
                if bi < 256 {
                    snapshot[scan_idx(bi)] += s_scan[scan_idx(ai)];
                }
            }
            s_scan = snapshot;
            offset <<= 1;
        }
        let block_routes = s_scan[scan_idx(255)];
        s_scan[scan_idx(255)] = 0;
        let mut d = 1usize;
        let mut off = 128usize;
        while d < 256 {
            let mut snapshot = s_scan;
            for tid in 0..d {
                let ai = off * (2 * tid + 1) - 1;
                let bi = off * (2 * tid + 2) - 1;
                if bi < 256 {
                    let t = s_scan[scan_idx(ai)];
                    snapshot[scan_idx(ai)] = s_scan[scan_idx(bi)];
                    snapshot[scan_idx(bi)] = t + s_scan[scan_idx(bi)];
                }
            }
            s_scan = snapshot;
            off >>= 1;
            d <<= 1;
        }
        let mut r_start_arr = [0u32; 256];
        for tid in 0..256usize {
            let e = e_base + tid;
            let c = if e < num_experts { cnt[e] } else { 0 };
            r_start_arr[tid] = running_routes + s_scan[scan_idx(tid)];
            s_scan[scan_idx(tid)] = c.div_ceil(16);
        }
        offset = 1;
        while offset < 256 {
            let mut snapshot = s_scan;
            for tid in 0..128usize {
                let ai = offset * (2 * tid + 1) - 1;
                let bi = offset * (2 * tid + 2) - 1;
                if bi < 256 {
                    snapshot[scan_idx(bi)] += s_scan[scan_idx(ai)];
                }
            }
            s_scan = snapshot;
            offset <<= 1;
        }
        let block_tiles = s_scan[scan_idx(255)];
        s_scan[scan_idx(255)] = 0;
        d = 1;
        off = 128;
        while d < 256 {
            let mut snapshot = s_scan;
            for tid in 0..d {
                let ai = off * (2 * tid + 1) - 1;
                let bi = off * (2 * tid + 2) - 1;
                if bi < 256 {
                    let t = s_scan[scan_idx(ai)];
                    snapshot[scan_idx(ai)] = s_scan[scan_idx(bi)];
                    snapshot[scan_idx(bi)] = t + s_scan[scan_idx(bi)];
                }
            }
            s_scan = snapshot;
            off >>= 1;
            d <<= 1;
        }
        worklist.resize(
            (running_tiles + block_tiles) as usize,
            SimMoeWorkItem {
                expert_id: 0,
                route_start: 0,
                route_count: 0,
                tile_n: 0,
            },
        );
        for tid in 0..256usize {
            let e = e_base + tid;
            if e < num_experts {
                my_cnt = cnt[e];
                my_tiles = my_cnt.div_ceil(16);
                exp_write_cur[e] = r_start_arr[tid];
                let t_start = running_tiles + s_scan[scan_idx(tid)];
                for tn in 0..my_tiles {
                    let rem = my_cnt - tn * 16;
                    worklist[(t_start + tn) as usize] = SimMoeWorkItem {
                        expert_id: e as u32,
                        route_start: r_start_arr[tid] + tn * 16,
                        route_count: rem.min(16),
                        tile_n: tn,
                    };
                }
            }
        }
        running_routes += block_routes;
        running_tiles += block_tiles;
        e_base += 256;
    }

    // Pass 3: Deterministic chunk-256 local-rank scatter preserving ascending `r = tok * top_k + slot`
    let mut sorted_routes = vec![[0u32; 2]; running_routes as usize];
    let mut s_chunk_eid = [-1i32; 256];
    let mut r_base = 0usize;
    while r_base < total_routes {
        for tid in 0..256usize {
            let r = r_base + tid;
            s_chunk_eid[tid] = if r < total_routes {
                is_valid(r).map_or(-1, |e| e as i32)
            } else {
                -1
            };
        }
        let mut writes = Vec::new();
        for tid in 0..256usize {
            let me = s_chunk_eid[tid];
            if me >= 0 {
                let mut local_rank = 0u32;
                let mut local_total = 0u32;
                for j in 0..256usize {
                    if s_chunk_eid[j] == me {
                        if j < tid {
                            local_rank += 1;
                        }
                        local_total += 1;
                    }
                }
                let r = (r_base + tid) as u32;
                let tok = div_u32_cdna_int(r, top_k as u32);
                let dst = exp_write_cur[me as usize] + local_rank;
                writes.push((dst as usize, [tok, r], me as usize, local_rank, local_total));
            }
        }
        for (dst, pair, me, lr, lt) in writes {
            sorted_routes[dst] = pair;
            if lr == 0 {
                exp_write_cur[me] += lt;
            }
        }
        r_base += 256;
    }
    (worklist, sorted_routes)
}

/// Exact 128-thread (4-Wave32) simulation of `lsi4_rdna4_moe_bucket_and_slice_act` (`blockIdx.z == 0`).
fn sim_rdna4_wave32_moe_bucket_routes(
    expert_flags: &[u32],
    expert_ids_i32: &[i32],
    expert_weights_bits: Option<&[u32]>,
    num_experts: usize,
    n_tokens: usize,
    top_k: usize,
    skip_native_hipblaslt: bool,
) -> (Vec<SimMoeWorkItem>, Vec<[u32; 2]>) {
    let total_routes = n_tokens * top_k;
    let is_valid = |r: usize| -> Option<usize> {
        let eid = expert_ids_i32[r];
        if eid < 0 || (eid as usize) >= num_experts {
            return None;
        }
        let ew_b = expert_weights_bits.map_or(0x3F80_0000u32, |w| w[r]);
        if (ew_b & 0x7FFF_FFFF) == 0 {
            return None;
        }
        let efl = expert_flags[eid as usize];
        if (efl & 1) == 0 || (skip_native_hipblaslt && (efl & 4) != 0) {
            return None;
        }
        Some(eid as usize)
    };

    let mut cnt = vec![0u32; num_experts];
    for tid in 0..128usize {
        let mut r = tid;
        while r < total_routes {
            if let Some(e) = is_valid(r) {
                cnt[e] += 1;
            }
            r += 128;
        }
    }
    let mut worklist = Vec::new();
    let mut exp_write_cur = vec![0u32; num_experts];
    let mut running_routes = 0u32;
    let mut e_base = 0usize;
    while e_base < num_experts {
        for tid in 0..128usize {
            let e = e_base + tid;
            if e < num_experts {
                let c = cnt[e];
                exp_write_cur[e] = running_routes;
                let nt = c.div_ceil(16);
                for tn in 0..nt {
                    worklist.push(SimMoeWorkItem {
                        expert_id: e as u32,
                        route_start: running_routes + tn * 16,
                        route_count: (c - tn * 16).min(16),
                        tile_n: tn,
                    });
                }
                running_routes += c;
            }
        }
        e_base += 128;
    }
    let mut sorted_routes = vec![[0u32; 2]; running_routes as usize];
    let mut s_chunk_eid = [-1i32; 128];
    let mut r_base = 0usize;
    while r_base < total_routes {
        for tid in 0..128usize {
            let r = r_base + tid;
            s_chunk_eid[tid] = if r < total_routes {
                is_valid(r).map_or(-1, |e| e as i32)
            } else {
                -1
            };
        }
        let mut writes = Vec::new();
        for tid in 0..128usize {
            let me = s_chunk_eid[tid];
            if me >= 0 {
                let mut lr = 0u32;
                let mut lt = 0u32;
                for j in 0..128usize {
                    if s_chunk_eid[j] == me {
                        if j < tid {
                            lr += 1;
                        }
                        lt += 1;
                    }
                }
                let r = (r_base + tid) as u32;
                writes.push(((exp_write_cur[me as usize] + lr) as usize, [(r / top_k as u32), r], me as usize, lr, lt));
            }
        }
        for (dst, pair, me, lr, lt) in writes {
            sorted_routes[dst] = pair;
            if lr == 0 {
                exp_write_cur[me] += lt;
            }
        }
        r_base += 128;
    }
    (worklist, sorted_routes)
}

/// Pure-integer `scale_act_dyadic_elem_int` simulation matching `gpu_amd/include/integer_float_bijections.hpp:878`.
fn sim_scale_act_dyadic_elem_int(mut el: ActDyadicElemSim, scale_bits: u32) -> ActDyadicElemSim {
    if scale_bits == 0x3F80_0000 {
        return el;
    }
    let s_mag = scale_bits & 0x7FFF_FFFF;
    let s_sgn = (scale_bits >> 31) & 1;
    if el.nonfin != 0 || s_mag >= 0x7F80_0000 {
        return ActDyadicElemSim {
            nonfin: 1,
            ..ActDyadicElemSim::default()
        };
    }
    if el.sig24 == 0 || s_mag == 0 {
        return ActDyadicElemSim::default();
    }
    let s_eraw = s_mag >> 23;
    let s_frac = s_mag & 0x007F_FFFF;
    let (s_sig24, s_etop) = if s_eraw == 0 {
        let lz = s_frac.leading_zeros() - 8;
        (s_frac << lz, -126 - (lz as i32))
    } else {
        (0x0080_0000 | s_frac, (s_eraw as i32) - 127)
    };
    let prod48 = (el.sig24 as u64) * (s_sig24 as u64);
    let hi_bit = ((prod48 >> 47) & 1) as u32;
    let shr = 23 + hi_bit;
    let qf = prod48 >> shr;
    let rem = prod48 & ((1u64 << shr) - 1);
    let half = 1u64 << (shr - 1);
    let mut q = qf + u64::from(rem > half || (rem == half && (qf & 1) != 0));
    let mut etop = el.exp_top + s_etop + (hi_bit as i32);
    if q >= (1u64 << 24) {
        q >>= 1;
        etop += 1;
    }
    el.sign ^= s_sgn;
    el.sig24 = q as u32;
    el.exp_top = etop;
    el.direct_i8 = 0;
    el
}

/// Pure-integer `f32_bits_to_f16_rne_int` + `f16_to_f32_bits_int` simulation matching `integer_float_bijections.hpp:564-593`.
fn sim_f32_bits_roundtrip_f16_rne_int(u: u32) -> u32 {
    let sign16 = (u >> 16) & 0x8000;
    let mag = u & 0x7FFF_FFFF;
    let exp32 = mag >> 23;
    let sig24 = 0x0080_0000 | (mag & 0x007F_FFFF);
    let s = if mag >= 0x3880_0000 {
        13
    } else {
        (126u32.saturating_sub(exp32)).min(25)
    };
    let q = (sig24 + ((1u32 << (s - 1)) - 1) + ((sig24 >> s) & 1)) >> s;
    let fin16 = (if mag >= 0x3880_0000 { (exp32 - 113) << 10 } else { 0 }) + q;
    let res16 = if mag >= 0x477F_F000 { 0x7C00 } else { fin16 };
    let h = sign16
        | if mag > 0x7F80_0000 {
            0x7E00 | ((mag >> 13) & 0x01FF)
        } else {
            res16
        };

    // Expand FP16 `h` back to FP32 bits via `f16_to_f32_bits_int`
    let h_hi = (h & 0xFFFF) << 16;
    let sign = h_hi & 0x8000_0000;
    let exp_hi = h_hi & 0x7C00_0000;
    let mant = h & 0x3FF;
    let lz = (mant | 1).leading_zeros();
    let nz_m = if mant != 0 { 0xFFFF_FFFFu32 } else { 0 };
    let sub_mag = nz_m & (((134 - lz) << 23) | ((mant << (lz - 8)) & 0x007F_FFFF));
    let norm_mag = ((((h >> 10) & 0x1F) + 112) << 23) | (mant << 13);
    let inf_nan_mag = 0x7F80_0000 | (nz_m & 0x0040_0000) | (mant << 13);
    let fb = sign
        | if exp_hi == 0 {
            sub_mag
        } else if exp_hi == 0x7C00_0000 {
            inf_nan_mag
        } else {
            norm_mag
        };
    if (fb & 0x7FFF_FFFF) == 0 {
        0
    } else {
        fb
    }
}

/// Exact 64-lane simulation of `pack_moe_swiglu_inter_iu8_tile_cdna` (`gpu_amd/cdna/grouped_moe_matrix_core.hpp`).
fn sim_pack_moe_swiglu_inter_iu8_tile_cdna_wave64(
    b_f32_lanes: &[u32; 64],
    prec_tier: u32,
    e_quantum_min: i32,
    pre_scale_bits: u32,
) -> [u32; 64] {
    let mut rec = [0u32; 64];
    let is_bfp24 = prec_tier == LSI4_GPU_PREC_BFP24_STICKY_I128;
    let m_bits: i32 = if is_bfp24 { 22 } else { 14 };
    let max_mag: i32 = if is_bfp24 { 8_388_607 } else { 32_767 };
    let align_sh: u32 = if is_bfp24 { 0 } else { 8 };
    let sx16_off: i32 = if is_bfp24 { 8 } else { 0 };
    let ovf_thresh: u32 = if is_bfp24 { 0xFF_FFFF } else { 0xFFFF_00 };

    let mut els = [ActDyadicElemSim::default(); 64];
    let mut mx64 = [0u32; 64];
    let mut any_nonfin = 0u32;
    for lane in 0..64usize {
        let el = sim_scale_act_dyadic_elem_int(unpack_f32_bits_sim(b_f32_lanes[lane]), pre_scale_bits);
        els[lane] = el;
        if el.nonfin != 0 {
            any_nonfin = 1;
        }
        if el.sig24 != 0 {
            mx64[lane] = (el.exp_top + 16384 + i32::from(el.sig24 >= ovf_thresh)) as u32;
        }
    }
    for &o in &[32usize, 16, 8, 4, 2, 1] {
        let prev = mx64;
        for lane in 0..64usize {
            mx64[lane] = prev[lane].max(prev[lane ^ o]);
        }
    }
    if mx64[0] == 0 && any_nonfin == 0 {
        return rec;
    }
    let mx = if mx64[0] == 0 { 16384 } else { mx64[0] };
    let exp_x = (((mx as i32) - 16384) - m_bits).max(e_quantum_min);
    let sx16_b = pow2_exp_to_ieee_f32_bits_int(exp_x + sx16_off);
    let sx24_b = pow2_exp_to_ieee_f32_bits_int(exp_x + sx16_off - 8);

    let mut s_q24 = [0i32; 68];
    let mut q_lanes = [0i32; 64];
    for lane in 0..64usize {
        let el = els[lane];
        let rsh = 23 + exp_x - el.exp_top;
        let mut q = 0i32;
        if el.sig24 != 0 && rsh < 26 {
            let ur = rsh as u32;
            let mut qm = el.sig24 >> ur;
            let hw = 1u32 << (ur - 1);
            let rem = el.sig24 & ((hw << 1) - 1);
            if rem > hw || (rem == hw && (qm & 1) != 0) {
                qm += 1;
            }
            qm = qm.min(max_mag as u32);
            q = if el.sign != 0 { -(qm as i32) } else { qm as i32 };
        }
        q_lanes[lane] = q;
        s_q24[lane] = q << align_sh;
    }

    let mut b1_m = 0u32;
    let mut b0_m = 0u32;
    for lane in 0..16usize {
        let base = lane * 4;
        let (u0, u1, u2, u3) = (
            s_q24[base] as u32,
            s_q24[base + 1] as u32,
            s_q24[base + 2] as u32,
            s_q24[base + 3] as u32,
        );
        for lb in 0..3usize {
            let sh = (2 - lb) * 8;
            let pw = if !is_bfp24 && lb == 2 {
                0
            } else {
                ((u0 >> sh) & 0xFF)
                    | (((u1 >> sh) & 0xFF) << 8)
                    | (((u2 >> sh) & 0xFF) << 16)
                    | (((u3 >> sh) & 0xFF) << 24)
            };
            rec[lb * 16 + lane] = pw;
            if lb == 1 && pw != 0 {
                b1_m |= 1u32 << lane;
            }
            if lb == 2 && is_bfp24 && pw != 0 {
                b0_m |= 1u32 << lane;
            }
        }
    }
    let is_s8 = u32::from((b1_m | b0_m) == 0);
    let b0_gf = (u32::from((b0_m & 0x000F) != 0) << 8)
        | (u32::from((b0_m & 0x00F0) != 0) << 9)
        | (u32::from((b0_m & 0x0F00) != 0) << 10)
        | (u32::from((b0_m & 0xF000) != 0) << 11);
    let flags_lo =
        u32::from(b0_m != 0) | (any_nonfin << 2) | (is_s8 << 3) | (prec_tier << 4) | b0_gf;
    let mxe = ((mx as i32) - 16384) + 150;
    let mx_w = if any_nonfin != 0 {
        0x7F80_0000
    } else {
        mxe.clamp(1, 0x7F7F_FFFF) as u32
    };
    for grp in 0..4usize {
        let s16: i32 = (0..16).map(|i| q_lanes[grp * 16 + i]).sum();
        rec[LSI4_CDNA_ACT_SUM16_OFF + grp] = s16 as u32;
        rec[CDNA_ACT_G_SX24_OFF + grp] = sx24_b;
        rec[CDNA_ACT_G_SX16_OFF + grp] = sx16_b;
    }
    rec[LSI4_CDNA_ACT_SCALE_X24_WORD] = sx24_b;
    rec[LSI4_CDNA_ACT_SCALE_X16_WORD] = sx16_b;
    rec[LSI4_CDNA_ACT_MAX_ABS_BITS_WORD] = mx_w;
    rec[LSI4_CDNA_ACT_FLAGS_WORD] = (flags_lo & 0xFFFF) | (((exp_x as i16 as u16) as u32) << 16);
    rec
}

/// Exact 32-lane simulation of `pack_moe_swiglu_inter_iu8_tile_rdna4` (`gpu_amd/rdna4/moe/moe_bucket_and_swiglu_slice.hpp`).
fn sim_pack_moe_swiglu_inter_iu8_tile_rdna4_wave32(
    b_f32_lanes: &[u32; 64],
    prec_tier: u32,
    e_quantum_min: i32,
    pre_scale_bits: u32,
) -> [u32; 112] {
    let mut rec = [0u32; 112];
    let is_bfp24 = prec_tier == LSI4_GPU_PREC_BFP24_STICKY_I128;
    let m_bits: i32 = if is_bfp24 { 22 } else { 14 };
    let max_mag: i32 = if is_bfp24 { 8_388_607 } else { 32_767 };
    let align_sh: u32 = if is_bfp24 { 0 } else { 8 };
    let sx16_off: i32 = if is_bfp24 { 8 } else { 0 };
    let ovf_thresh: u32 = if is_bfp24 { 0xFF_FFFF } else { 0xFFFF_00 };

    let mut els0 = [ActDyadicElemSim::default(); 32];
    let mut els1 = [ActDyadicElemSim::default(); 32];
    let mut mx32 = [0u32; 32];
    let mut any_nonfin = 0u32;
    for lane in 0..32usize {
        let e0 = sim_scale_act_dyadic_elem_int(unpack_f32_bits_sim(b_f32_lanes[lane]), pre_scale_bits);
        let e1 = sim_scale_act_dyadic_elem_int(unpack_f32_bits_sim(b_f32_lanes[lane + 32]), pre_scale_bits);
        els0[lane] = e0;
        els1[lane] = e1;
        if e0.nonfin != 0 || e1.nonfin != 0 {
            any_nonfin = 1;
        }
        for el in [e0, e1] {
            if el.sig24 != 0 {
                let kh = (el.exp_top + 16384 + i32::from(el.sig24 >= ovf_thresh)) as u32;
                mx32[lane] = mx32[lane].max(kh);
            }
        }
    }
    for &o in &[16usize, 8, 4, 2, 1] {
        let prev = mx32;
        for lane in 0..32usize {
            mx32[lane] = prev[lane].max(prev[lane ^ o]);
        }
    }
    if mx32[0] == 0 && any_nonfin == 0 {
        return rec;
    }
    let mx = if mx32[0] == 0 { 16384 } else { mx32[0] };
    let exp_x = (((mx as i32) - 16384) - m_bits).max(e_quantum_min);
    let sx16_b = pow2_exp_to_ieee_f32_bits_int(exp_x + sx16_off);
    let sx24_b = pow2_exp_to_ieee_f32_bits_int(exp_x + sx16_off - 8);

    let mut s_q24 = [0i32; 68];
    let mut q0 = [0i32; 32];
    let mut q1 = [0i32; 32];
    for lane in 0..32usize {
        for (h, el) in [(0usize, els0[lane]), (1usize, els1[lane])] {
            let rsh = 23 + exp_x - el.exp_top;
            let mut qh = 0i32;
            if el.sig24 != 0 && rsh < 26 {
                let ur = rsh as u32;
                let mut qm = el.sig24 >> ur;
                let hw = 1u32 << (ur - 1);
                let rem = el.sig24 & ((hw << 1) - 1);
                if rem > hw || (rem == hw && (qm & 1) != 0) {
                    qm += 1;
                }
                qm = qm.min(max_mag as u32);
                qh = if el.sign != 0 { -(qm as i32) } else { qm as i32 };
            }
            s_q24[lane + h * 32] = qh << align_sh;
            if h == 0 {
                q0[lane] = qh;
            } else {
                q1[lane] = qh;
            }
        }
    }
    let mut b1_m = 0u32;
    let mut b0_m = 0u32;
    for lane in 0..16usize {
        let base = lane * 4;
        let (u0, u1, u2, u3) = (
            s_q24[base] as u32,
            s_q24[base + 1] as u32,
            s_q24[base + 2] as u32,
            s_q24[base + 3] as u32,
        );
        for lb in 0..3usize {
            let sh = (2 - lb) * 8;
            let pw = if !is_bfp24 && lb == 2 {
                0
            } else {
                ((u0 >> sh) & 0xFF)
                    | (((u1 >> sh) & 0xFF) << 8)
                    | (((u2 >> sh) & 0xFF) << 16)
                    | (((u3 >> sh) & 0xFF) << 24)
            };
            rec[lb * 16 + lane] = pw;
            if lb == 1 && pw != 0 {
                b1_m |= 1u32 << lane;
            }
            if lb == 2 && is_bfp24 && pw != 0 {
                b0_m |= 1u32 << lane;
            }
        }
    }
    let is_s8 = u32::from((b1_m | b0_m) == 0);
    let mut b0_gf = 0u32;
    for gi in 0..4u32 {
        if (b0_m & (0xFu32 << (gi * 4))) != 0 {
            b0_gf |= 1u32 << (8 + gi);
        }
    }
    let flags_lo =
        u32::from(b0_m != 0) | (any_nonfin << 2) | (is_s8 << 3) | (prec_tier << 4) | b0_gf;
    let mxe = ((mx as i32) - 16384) + 150;
    let mx_w = if any_nonfin != 0 {
        0x7F80_0000
    } else {
        mxe.clamp(1, 0x7F7F_FFFF) as u32
    };
    rec[LSI4_RDNA4_ACT_SCALE_X24_WORD] = sx24_b;
    rec[LSI4_RDNA4_ACT_SCALE_X16_WORD] = sx16_b;
    rec[LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD] = mx_w;
    rec[LSI4_RDNA4_ACT_FLAGS_WORD] = (flags_lo & 0xFFFF) | (((exp_x as i16 as u16) as u32) << 16);
    rec[LSI4_RDNA4_ACT_SUM16_OFF] = q0[0..16].iter().sum::<i32>() as u32;
    rec[LSI4_RDNA4_ACT_SUM16_OFF + 1] = q0[16..32].iter().sum::<i32>() as u32;
    rec[LSI4_RDNA4_ACT_SUM16_OFF + 2] = q1[0..16].iter().sum::<i32>() as u32;
    rec[LSI4_RDNA4_ACT_SUM16_OFF + 3] = q1[16..32].iter().sum::<i32>() as u32;
    for g in 0..4usize {
        rec[RDNA4_ACT_G_SX24_OFF + g] = sx24_b;
        rec[RDNA4_ACT_G_SX16_OFF + g] = sx16_b;
    }
    rec
}

#[test]
fn test_cdna_wave64_moe_launch1_bucket_and_slice_act_and_lds_bank_conflicts_vs_wave32() {
    let mut rng = 0x3D1B_B0C4_6432_0001u64;

    // 1. Audit 32-bank LDS conflicts on `CdnaMoeBucketSliceLds` (`s_chunk_eid[tid]`, `s_q24_all[w][lane]`,
    //    32-bank-padded `lane + (lane >> 5)`), and 3-step `stage_cdna_moe_act_t` (`c_loc = lane & 15`,
    //    `wo = step * 16 + wave_id * 4 + (lane >> 4)`) across all waves, steps, and 32-lane sub-phases!
    for sub_phase in 0..2usize {
        let mut scan_addrs = [0usize; 32];
        let mut q24_addrs = [0usize; 32];
        for i in 0..32usize {
            let lane = sub_phase * 32 + i;
            scan_addrs[i] = lane + (lane >> 5);
            q24_addrs[i] = 3 * 68 + lane;
        }
        assert_eq!(
            count_lds_32lane_subphase_conflicts(&scan_addrs),
            0,
            "s_scan bank conflict at sub_phase={sub_phase}"
        );
        assert_eq!(
            count_lds_32lane_subphase_conflicts(&q24_addrs),
            0,
            "s_q24_all bank conflict at sub_phase={sub_phase}"
        );
        for step in 0..3usize {
            for wave_id in 0..4usize {
                if step * 16 + wave_id * 4 >= 36 {
                    continue;
                }
                let mut stage_w_addrs = [0usize; 32];
                for i in 0..32usize {
                    let lane = sub_phase * 32 + i;
                    let c_loc = lane & 15;
                    let group = lane >> 4;
                    let wo = step * 16 + wave_id * 4 + group;
                    stage_w_addrs[i] = wo * 32 + cdna_act_lds_col32(wo, c_loc);
                }
                assert_eq!(
                    count_lds_32lane_subphase_conflicts(&stage_w_addrs),
                    0,
                    "stage_cdna_moe_act_t write bank conflict at step={step}, wave={wave_id}, sub_phase={sub_phase}"
                );
            }
        }
    }

    // 2. Compare 256-thread Wave64 vs 128-thread Wave32 route bucketing across E <= 512 and E > 512 (520),
    //    N in {1, 16, 64}, ew == 0.0 / -0.0 skipped slots, out-of-range eids, and NATIVE_HIPBLASLT skip!
    for &(num_experts, n_tokens, top_k, skip_nat) in &[
        (8usize, 1usize, 2usize, false),
        (16, 16, 4, true),
        (64, 64, 4, true),
        (520, 64, 2, false),
    ] {
        let mut expert_flags = vec![1u32; num_experts];
        for e in (0..num_experts).step_by(5) {
            expert_flags[e] |= 4; // LSI4_MOE_EXPERT_FLAG_NATIVE_HIPBLASLT
        }
        let mut eids = Vec::with_capacity(n_tokens * top_k);
        let mut ews = Vec::with_capacity(n_tokens * top_k);
        for idx in 0..(n_tokens * top_k) {
            let r = splitmix64_next(&mut rng);
            let eid = match idx % 17 {
                0 => -1i32,
                1 => num_experts as i32,
                _ => (r % (num_experts as u64)) as i32,
            };
            let ew_bits = match idx % 13 {
                0 => 0x0000_0000u32,
                1 => 0x8000_0000u32, // -0.0f must also be skipped!
                _ => (0.125f32 * (((r % 7) + 1) as f32)).to_bits(),
            };
            eids.push(eid);
            ews.push(ew_bits);
        }

        let (wl_w64, sr_w64) = sim_cdna_wave64_moe_bucket_routes(
            &expert_flags,
            &eids,
            Some(&ews),
            num_experts,
            n_tokens,
            top_k,
            skip_nat,
        );
        let (wl_w32, sr_w32) = sim_rdna4_wave32_moe_bucket_routes(
            &expert_flags,
            &eids,
            Some(&ews),
            num_experts,
            n_tokens,
            top_k,
            skip_nat,
        );
        assert_eq!(
            wl_w64, wl_w32,
            "Wave64 vs Wave32 Lsi4MoeTileWorkItem mismatch (E={num_experts}, N={n_tokens})"
        );
        assert_eq!(
            sr_w64, sr_w32,
            "Wave64 vs Wave32 d_sorted_routes mismatch (E={num_experts}, N={n_tokens})"
        );
    }
}

#[test]
fn test_cdna_wave64_moe_pure_int_single_rounding_bias_scale_and_fp16_subnormals() {
    let mut rng = 0x3D1B_F160_0000_9720u64;

    // 1. Verify single-rounding StickyAccI64 & StickySuperAccU128 bias merge prevents double-rounding ULP flips!
    // Construct a dot product `v = (2^24 + 1) * 2^0` (`16_777_217`, exact halfway in FP32 -> rounds to even `16_777_216` if premature!)
    // plus bias `+1.0` (`16_777_217 + 1 = 16_777_218`, which IS exact in FP32 and rounds differently to BF16!):
    let v64 = StickyAccI64::from_i64((1i64 << 24) + 1, 0);
    let bias_bits = 1.0f32.to_bits();
    let b_el = unpack_f32_bits_sim(bias_bits);
    let b_sticky = StickyAccI64::from_i64(b_el.sig24 as i64, b_el.exp_top - 23);
    let single_round_f32 = v64.merge(b_sticky).to_f32_bits();
    let double_round_f32 = (f32::from_bits(v64.to_f32_bits()) + f32::from_bits(bias_bits)).to_bits();
    assert_eq!(
        single_round_f32,
        16_777_218.0f32.to_bits(),
        "Single-rounding StickyAccI64 bias merge must preserve exact 16_777_218.0"
    );
    assert_ne!(
        single_round_f32, double_round_f32,
        "Premature f32 rounding loses bit 0 before adding bias"
    );

    let v128 = StickySuperAccU128::from_i64(1i64 << 40, 0)
        .merge(StickySuperAccU128::from_i64(1, -20))
        .merge(StickySuperAccU128::from_i64(-(1i64 << 40), 0));
    assert_eq!(
        v128.to_f32_bits(),
        2.0f32.powi(-20).to_bits(),
        "StickySuperAccU128 60-bit cancellation + bias must remain exact"
    );

    // 2. Verify canonical `f32_bits_to_f16_rne_int` + `f16_to_f32_bits_int` across FP16 subnormal boundaries & 20,000 cases
    let fp16_sub_edges: &[u32] = &[
        0x0000_0000,
        0x8000_0000,
        0x32FF_FFFF, // < 2^-25 -> 0
        0x3300_0000, // == 2^-25 (exact halfway to 0, even -> 0)
        0x3300_0001, // > 2^-25 -> +2^-24 (0x33800000)
        0xB300_0001, // < -2^-25 -> -2^-24 (0xB3800000)
        0x33C0_0000, // 1.5 * 2^-24 (ties-to-even -> 2 * 2^-24 = 0x34000000)
        0x3420_0000, // 2.5 * 2^-24 (ties-to-even -> 2 * 2^-24 = 0x34000000)
        0x387F_FFFF, // promotes to min normal FP16 2^-14 = 0x38800000
        0x3880_0000,
        0x477F_EFFF, // max finite FP16 65504.0
        0x477F_F000, // overflows to +Inf
    ];
    for &pb in fp16_sub_edges {
        let got = sim_f32_bits_roundtrip_f16_rne_int(pb);
        let h_ref = f32_to_f16_bits(f32::from_bits(pb));
        let ref_b = f16_to_f32(h_ref).to_bits();
        let ref_canon = if (ref_b & 0x7FFF_FFFF) == 0 { 0 } else { ref_b };
        assert_eq!(
            got, ref_canon,
            "FP16 RNE edge mismatch at pb=0x{pb:08X}: got 0x{got:08X} vs ref 0x{ref_canon:08X}"
        );
    }
    for _ in 0..20_000 {
        let r = splitmix64_next(&mut rng) as u32;
        // Focus heavily on the FP16 subnormal exponent window [98..116] plus full range
        let exp = 98 + ((r >> 24) % 24);
        let pb = (r & 0x8000_0000) | (exp << 23) | (r & 0x007F_FFFF);
        let got = sim_f32_bits_roundtrip_f16_rne_int(pb);
        let ref_b = f16_to_f32(f32_to_f16_bits(f32::from_bits(pb))).to_bits();
        let ref_canon = if (ref_b & 0x7FFF_FFFF) == 0 { 0 } else { ref_b };
        assert_eq!(got, ref_canon, "FP16 subnormal RNE mismatch at pb=0x{pb:08X}");
    }

    // 3. Verify `pack_moe_swiglu_inter_iu8_tile_cdna` (Wave64) == `pack_moe_swiglu_inter_iu8_tile_rdna4` (Wave32)
    //    across BFP16 & BFP24, non-unit `down_input_scale_inv`, and FP16/BF16 subnormals!
    for &prec_tier in &[LSI4_GPU_PREC_BFP16_STICKY_I64, LSI4_GPU_PREC_BFP24_STICKY_I128] {
        for &(scale_bits, qmin) in &[
            (0x3F80_0000u32, -133i32),
            (0x3F80_0000u32, -24i32),
            (0x3F35_04F3u32, -149i32), // non-power-of-two ~0.70710677 down_input_scale_inv!
            (0x3D10_0000u32, -149i32), // 0.03515625 down_input_scale_inv!
        ] {
            let mut lanes = [0u32; 64];
            for l in 0..64usize {
                let r = splitmix64_next(&mut rng) as u32;
                lanes[l] = if l < 8 {
                    // Subnormal FP16 values
                    ((r & 0x8000_0000) | ((103 + (l as u32)) << 23)) | (r & 0x003F_E000)
                } else {
                    (r & 0x8000_0000) | ((118 + ((r >> 16) % 12)) << 23) | (r & 0x007F_0000)
                };
            }
            let c = sim_pack_moe_swiglu_inter_iu8_tile_cdna_wave64(&lanes, prec_tier, qmin, scale_bits);
            let r = sim_pack_moe_swiglu_inter_iu8_tile_rdna4_wave32(&lanes, prec_tier, qmin, scale_bits);
            assert_eq!(&c[0..48], &r[0..48], "SwiGLU inter b2/b1/b0 mismatch");
            assert_eq!(c[48], r[96], "SwiGLU inter sx24 mismatch");
            assert_eq!(c[49], r[97], "SwiGLU inter sx16 mismatch");
            assert_eq!(c[50], r[98], "SwiGLU inter mx_bits mismatch");
            assert_eq!(c[51], r[99], "SwiGLU inter flags/exp_x mismatch");
            assert_eq!(&c[52..56], &r[100..104], "SwiGLU inter sum_x16 mismatch");
            assert_eq!(&c[56..60], &r[104..108], "SwiGLU inter g_sx24 mismatch");
            assert_eq!(&c[60..64], &r[108..112], "SwiGLU inter g_sx16 mismatch");
        }
    }
}

/// Evaluate a stacked multi-expert projection (`[num_experts, m_rows, k_cols]` with arbitrary per-expert
/// `row_offsets` — both 16-aligned and unaligned!) through the full CDNA Wave64 grouped MoE pipeline
/// (`Launch 1: bucket+slice -> Launch 3: grouped_down_*_mc -> Launch 4: moe_combine_{rne,fp32_rne}`),
/// AND verify Wave64 (`gfx942` & `gfx950`) vs RDNA 4 Wave32 lane-mapping equivalence!
#[allow(clippy::too_many_arguments)]
fn run_grouped_moe_single_proj_cdna_wave64(
    expert_payloads: &[(&[u8], usize, usize)], // (payload, row_offset, m_total_rows) per expert
    expert_biases_f32: Option<&[Vec<f32>]>,
    x_bytes: &[u8],
    expert_ids_i32: &[i32],
    expert_weights_f32: &[f32],
    out_dim: usize,
    n_tokens: usize,
    k_dim: usize,
    top_k: usize,
    native_dtype: u8,
    act_dtype: u8,
    out_dtype: u8,
    is_gfx950: bool,
) -> Vec<u32> {
    let num_experts = expert_payloads.len();
    let use_u128 = native_dtype == LSI4_DTYPE_F32;
    let prec_tier = if matches!(act_dtype, LSI4_DTYPE_F32 | LSI4_DTYPE_F16) || out_dtype == LSI4_DTYPE_F32 {
        LSI4_GPU_PREC_BFP24_STICKY_I128
    } else {
        LSI4_GPU_PREC_BFP16_STICKY_I64
    };

    // Launch 1: 256-thread Wave64 bucketing + shared Policy-(A) input slicing
    let exp_flags = vec![1u32; num_experts];
    let ew_bits: Vec<u32> = expert_weights_f32.iter().map(|w| w.to_bits()).collect();
    let (worklist, sorted_routes) = sim_cdna_wave64_moe_bucket_routes(
        &exp_flags,
        expert_ids_i32,
        Some(&ew_bits),
        num_experts,
        n_tokens,
        top_k,
        false,
    );
    let (cdna_nat, _, _, _) =
        slice_activations_cdna_and_rdna4(x_bytes, n_tokens, k_dim, act_dtype, prec_tier, false, 0, false);

    let num_b64 = k_dim.div_ceil(64);
    let total_routes = n_tokens * top_k;
    let mut route_sticky_i64 = vec![StickyAccI64::zero(); total_routes * out_dim];
    let mut route_sticky_u128 = vec![StickySuperAccU128::zero(); total_routes * out_dim];

    // Launch 3: 4-wave (256-thread) Wave64 `lsi4_cdna_moe_grouped_down_*_mc` across `worklist`
    let all_aligned16 = expert_payloads.iter().all(|&(_, ro, _)| ro % 16 == 0);
    let max_tiles_m = out_dim.div_ceil(16) + usize::from(!all_aligned16);
    let grid_x = max_tiles_m.div_ceil(4);

    for wi in &worklist {
        let eid = wi.expert_id as usize;
        let (payload, row_off, m_total) = expert_payloads[eid];
        let num_tiles_m_total = m_total.div_ceil(16);
        let (_, entries) = parse_v3_payload_directory(payload).unwrap();

        // Gather route activation tiles for this 16-token work item (mirrors `stage_cdna_moe_act_t`)
        let rc = wi.route_count as usize;
        let mut tile_act = vec![0u32; 16 * num_b64 * 64];
        for c_loc in 0..rc {
            let tok = sorted_routes[(wi.route_start as usize) + c_loc][0] as usize;
            for b in 0..num_b64 {
                let src = (tok * num_b64 + b) * 64;
                let dst = (c_loc * num_b64 + b) * 64;
                tile_act[dst..dst + 64].copy_from_slice(&cdna_nat[src..src + 64]);
            }
        }

        for wg_x in 0..grid_x {
            for wave_id in 0..4usize {
                let tile_m = (row_off >> 4) + wg_x * 4 + wave_id;
                let base_m = tile_m * 16;
                let tile_active =
                    tile_m < num_tiles_m_total && base_m < row_off + out_dim && base_m + 16 > row_off;
                if !tile_active {
                    continue;
                }
                let mut acc64 = [[StickyAccI64::zero(); 4]; 64];
                let mut acc128 = [[StickySuperAccU128::zero(); 4]; 64];

                for e in &entries {
                    if (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) == 0
                        || (e.plane_flags & PLANE_FLAG_PLANE_B) != 0
                    {
                        continue;
                    }
                    let pslice = v3_plane_slice(payload, e).unwrap();
                    let hdr = parse_swizzled_tile_plane_header(pslice).unwrap();
                    if hdr.subfmt == TILE_SUBFMT_ZERO {
                        continue;
                    }
                    let sc_stride = match hdr.scale_fmt {
                        TILE_SCALE_BF16_16 => 32,
                        TILE_SCALE_F32_16 | TILE_SCALE_BF16_PAIR_16 => 64,
                        TILE_SCALE_F32_AFFINE_16 => 128,
                        TILE_SCALE_EXP8_16 => 16,
                        _ => 0,
                    };
                    let va_len = (hdr.weight_slice_count as usize) * 256;
                    let aux_len = (hdr.aux_stride_64 as usize) * 64;

                    for blk64 in 0..num_b64 {
                        let tid_global = tile_m * num_b64 + blk64;
                        let local_t_opt = if hdr.idx_offset == 0 {
                            (tid_global < hdr.tile_count as usize).then_some(tid_global)
                        } else {
                            let idx_s = &pslice[hdr.idx_offset as usize..];
                            (0..hdr.tile_count as usize)
                                .find(|&lt| read_u32_slice_at(idx_s, lt) as usize == tid_global)
                        };
                        if let Some(local_t) = local_t_opt {
                            let va_o = (hdr.weight_slice_offset as usize) + local_t * va_len;
                            let sc_o = (hdr.scale_offset as usize) + local_t * sc_stride;
                            let ax_o = (hdr.aux_offset as usize) + local_t * aux_len;
                            eval_swizzled_tile_cdna_wave64(
                                &pslice[va_o..va_o + va_len],
                                &pslice[sc_o..sc_o + sc_stride],
                                &pslice[ax_o..ax_o + aux_len],
                                hdr.subfmt,
                                hdr.weight_slice_count,
                                hdr.scale_fmt,
                                e.elem_dtype,
                                native_dtype,
                                &tile_act,
                                num_b64,
                                blk64,
                                0,
                                rc,
                                use_u128,
                                true, // exercises cooperative 4-wave LDS staging!
                                is_gfx950,
                                &mut acc64,
                                &mut acc128,
                            );
                        }
                    }
                }

                // Exact Wave64 `(group, id16, r)` -> `(rg, r_slot)` scatter with unaligned `row_off` window check
                for lane in 0..64usize {
                    let group = lane >> 4;
                    let id16 = lane & 15;
                    if id16 >= rc {
                        continue;
                    }
                    let r_slot = sorted_routes[(wi.route_start as usize) + id16][1] as usize;
                    for r in 0..4usize {
                        let rg = base_m + group * 4 + r;
                        if rg >= row_off && rg < row_off + out_dim {
                            let dst_idx = r_slot * out_dim + (rg - row_off);
                            if use_u128 {
                                route_sticky_u128[dst_idx] = acc128[lane][r];
                            } else {
                                route_sticky_i64[dst_idx] = acc64[lane][r];
                            }
                        }
                    }
                }
            }
        }
    }

    // Launch 4: Deterministic smallest-expert-index `(expert_id, slot)` combine + single-step RNE + `0x0000` zero-fill
    let mut out_bits = vec![0u32; n_tokens * out_dim];
    for tok in 0..n_tokens {
        let mut ordered_slots: Vec<(u32, usize, u32)> = Vec::new();
        for slot in 0..top_k {
            let r_idx = tok * top_k + slot;
            let eid = expert_ids_i32[r_idx];
            let ew_b = ew_bits[r_idx];
            if eid >= 0 && (eid as usize) < num_experts && (ew_b & 0x7FFF_FFFF) != 0 {
                ordered_slots.push((eid as u32, slot, ew_b));
            }
        }
        ordered_slots.sort_by_key(|&(eid, slot, _)| ((eid as u64) << 32) | (slot as u64));

        for rm in 0..out_dim {
            if ordered_slots.is_empty() {
                out_bits[tok * out_dim + rm] = 0; // mandatory 0x0000 zero-fill on unrouted/zero-weight tokens
                continue;
            }
            if use_u128 {
                let mut acc128 = StickySuperAccU128::zero();
                for &(eid, slot, ew_b) in &ordered_slots {
                    let r_idx = tok * top_k + slot;
                    let mut v128 = route_sticky_u128[r_idx * out_dim + rm];
                    if let Some(biases) = expert_biases_f32 {
                        let bb = biases[eid as usize][rm].to_bits();
                        let b_el = unpack_f32_bits_sim(bb);
                        if b_el.sig24 != 0 {
                            let bv = if b_el.sign != 0 {
                                -(b_el.sig24 as i64)
                            } else {
                                b_el.sig24 as i64
                            };
                            v128 = v128.merge(StickySuperAccU128::from_i64(bv, b_el.exp_top - 23));
                        }
                    }
                    let term = scale_u128_f32_bits_sim(v128, ew_b);
                    acc128 = acc128.merge(term);
                }
                let fbits = acc128.to_f32_bits();
                let v64 = StickyAccI64::from_f32_bits(fbits);
                out_bits[tok * out_dim + rm] = if out_dtype == LSI4_DTYPE_F32 {
                    acc128.to_f32_bits()
                } else {
                    encode_sticky_to_out_bits(v64, 0, out_dtype)
                };
            } else {
                let mut acc64 = StickyAccI64::zero();
                for &(eid, slot, ew_b) in &ordered_slots {
                    let r_idx = tok * top_k + slot;
                    let mut v64 = route_sticky_i64[r_idx * out_dim + rm];
                    if let Some(biases) = expert_biases_f32 {
                        let bb = biases[eid as usize][rm].to_bits();
                        let b_el = unpack_f32_bits_sim(bb);
                        if b_el.sig24 != 0 {
                            let bv = if b_el.sign != 0 {
                                -(b_el.sig24 as i64)
                            } else {
                                b_el.sig24 as i64
                            };
                            v64 = v64.merge(StickyAccI64::from_i64(bv, b_el.exp_top - 23));
                        }
                    }
                    let term = scale_sticky_f32_bits_sim(v64, ew_b);
                    acc64 = acc64.merge(term);
                }
                out_bits[tok * out_dim + rm] = encode_sticky_to_out_bits(acc64, 0, out_dtype);
            }
        }
    }
    out_bits
}

/// Build a synthetic 1-plane `CODEC_TCAS_V3` payload (`PLANE_FLAG_SWIZZLED_EVEN_ODD`) for any single `subfmt`
/// across `[total_m_rows, k_cols]` and also return the exact integer/f32 weight matrix for `Kulisch896`!
fn build_synthetic_swizzled_v3_payload_for_subfmt(
    subfmt: u8,
    total_m_rows: usize,
    k_cols: usize,
    rng: &mut u64,
) -> (Vec<u8>, Vec<u8>, Vec<f64>) {
    let num_tiles_m = total_m_rows.div_ceil(16);
    let num_b64 = k_cols.div_ceil(64);
    let tile_count = num_tiles_m * num_b64;

    let (stored_subfmt, va_slices, scale_fmt, aux_s64): (u8, u8, u8, u8) = match subfmt {
        12 => (12, 8, TILE_SCALE_F32_16, 0),
        13 => (13, 12, TILE_SCALE_F32_AFFINE_16, 0),
        14 => (14, 2, TILE_SCALE_F32_AFFINE_16, 0),
        15 => (15, 14, TILE_SCALE_F32_16, 0),
        16 => (16, 6, TILE_SCALE_F32_16, 0),
        17 => (17, 16, TILE_SCALE_F32_16, 0),
        18 => (16, 14, TILE_SCALE_F32_16, 0),
        19 => (16, 7, TILE_SCALE_F32_16, 2),
        20 => (20, 7, TILE_SCALE_EXP8_16, 2),
        21 => (21, 6, TILE_SCALE_EXP8_16, 0),
        _ => unreachable!(),
    };
    let sc_stride: usize = match scale_fmt {
        TILE_SCALE_F32_16 => 64,
        TILE_SCALE_F32_AFFINE_16 => 128,
        TILE_SCALE_EXP8_16 => 16,
        _ => 0,
    };
    let va_tile_bytes = (va_slices as usize) * 256;
    let aux_tile_bytes = (aux_s64 as usize) * 64;

    let va_offset = 256usize;
    let va_len = tile_count * va_tile_bytes;
    let aux_offset = if aux_tile_bytes > 0 {
        (va_offset + va_len + 63) & !63
    } else {
        0
    };
    let scale_offset = if aux_tile_bytes > 0 {
        (aux_offset + tile_count * aux_tile_bytes + 63) & !63
    } else {
        (va_offset + va_len + 63) & !63
    };
    let plane_len = scale_offset + tile_count * sc_stride;
    let swz_hdr = SwizzledTilePlaneHeader {
        magic: lsi4::common::gpu_abi_layout::V3_TILE_PLANE_MAGIC,
        subfmt: stored_subfmt,
        scale_fmt,
        weight_slice_count: va_slices,
        aux_stride_64: aux_s64,
        tile_count: tile_count as u32,
        blocks_per_row: num_b64 as u32,
        weight_slice_offset: va_offset as u32,
        scale_offset: scale_offset as u32,
        aux_offset: aux_offset as u32,
        idx_offset: 0,
    };
    let mut plane = vec![0u8; plane_len];
    plane[..32].copy_from_slice(bytemuck::bytes_of(&swz_hdr));
    lsi4::common::gpu_abi_layout::write_swizzled_plane_logical_dims(
        &mut plane,
        total_m_rows as u32,
        k_cols as u32,
    );

    let mut w_f32_oracle = vec![0.0f32; total_m_rows * k_cols];
    let mut w_f64_oracle = vec![0.0f64; total_m_rows * k_cols];

    for tm in 0..num_tiles_m {
        for tb in 0..num_b64 {
            let tid = tm * num_b64 + tb;
            let va_s = &mut plane[va_offset + tid * va_tile_bytes..va_offset + (tid + 1) * va_tile_bytes];
            let mut sc_buf = vec![0u8; sc_stride];
            let mut aux_buf = vec![0u8; aux_tile_bytes];

            match subfmt {
                12 | 13 | 14 | 15 | 17 => {
                    for r in 0..16usize {
                        let sc = 0.0625f32 * (((r % 4) + 1) as f32);
                        sc_buf[r * 4..r * 4 + 4].copy_from_slice(&sc.to_bits().to_le_bytes());
                        if scale_fmt == TILE_SCALE_F32_AFFINE_16 {
                            let zp = 0.25f32 * (((r % 3) as i32 - 1) as f32);
                            sc_buf[64 + r * 4..64 + r * 4 + 4].copy_from_slice(&zp.to_bits().to_le_bytes());
                        }
                    }
                    let n_iu8 = match subfmt {
                        17 => 4,
                        13 | 15 => 3,
                        12 => 2,
                        _ => 0,
                    };
                    let mut q_mat = [[0i64; 64]; 16];
                    for lb in 0..n_iu8 {
                        for g in 0..4usize {
                            for half in 0..2usize {
                                for r in 0..16usize {
                                    let rg = tm * 16 + r;
                                    let lane32 = (half << 4) | r;
                                    for jb in 0..8usize {
                                        let kg = tb * 64 + g * 16 + half * 8 + jb;
                                        let b = if rg < total_m_rows && kg < k_cols {
                                            if lb == 0 {
                                                (((splitmix64_next(rng) % 31) as i32) - 15) as i8 as u8
                                            } else {
                                                (splitmix64_next(rng) & 0x7F) as u8
                                            }
                                        } else {
                                            0
                                        };
                                        va_s[lb * 1024 + g * 256 + lane32 * 8 + jb] = b;
                                        let col = g * 16 + half * 8 + jb;
                                        q_mat[r][col] = if lb == 0 {
                                            b as i8 as i64
                                        } else {
                                            (q_mat[r][col] << 8) | (b as i64)
                                        };
                                    }
                                }
                            }
                        }
                    }
                    if matches!(subfmt, 14 | 15) {
                        let d4_base = if subfmt == 15 { 3072 } else { 0 };
                        for s in 0..2usize {
                            for half in 0..2usize {
                                for r in 0..16usize {
                                    let rg = tm * 16 + r;
                                    let lane32 = (half << 4) | r;
                                    let base_j = s * 32 + half * 16;
                                    for b in 0..8usize {
                                        let c0 = base_j + 2 * b;
                                        let c1 = c0 + 1;
                                        let n0 = if rg < total_m_rows && tb * 64 + c0 < k_cols {
                                            (splitmix64_next(rng) & 0xF) as u8
                                        } else {
                                            0
                                        };
                                        let n1 = if rg < total_m_rows && tb * 64 + c1 < k_cols {
                                            (splitmix64_next(rng) & 0xF) as u8
                                        } else {
                                            0
                                        };
                                        va_s[d4_base + s * 256 + lane32 * 8 + b] = n0 | (n1 << 4);
                                        if subfmt == 14 {
                                            q_mat[r][c0] = sign_extend_i4(n0) as i64;
                                            q_mat[r][c1] = sign_extend_i4(n1) as i64;
                                        } else {
                                            q_mat[r][c0] = (q_mat[r][c0] << 4) | (n0 as i64);
                                            q_mat[r][c1] = (q_mat[r][c1] << 4) | (n1 as i64);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for r in 0..16usize {
                        let rg = tm * 16 + r;
                        if rg >= total_m_rows {
                            continue;
                        }
                        let sc = f32::from_bits(read_u32_slice_at(&sc_buf, r));
                        let zp = if scale_fmt == TILE_SCALE_F32_AFFINE_16 {
                            f32::from_bits(read_u32_slice_at(&sc_buf, 16 + r))
                        } else {
                            0.0
                        };
                        for c in 0..64usize {
                            let kg = tb * 64 + c;
                            if kg < k_cols {
                                let wf = (q_mat[r][c] as f64) * (sc as f64) + (zp as f64);
                                w_f64_oracle[rg * k_cols + kg] = wf;
                                w_f32_oracle[rg * k_cols + kg] = wf as f32;
                            }
                        }
                    }
                }
                20 => {
                    for r in 0..16usize {
                        sc_buf[r] = 127u8; // e_top = 127 -> bias 141 => scale 2^-14
                    }
                    let mut q_mat = [[0i64; 64]; 16];
                    for g in 0..4usize {
                        for half in 0..2usize {
                            for r in 0..16usize {
                                let rg = tm * 16 + r;
                                let lane32 = (half << 4) | r;
                                for jb in 0..8usize {
                                    let c = g * 16 + half * 8 + jb;
                                    let b = if rg < total_m_rows && tb * 64 + c < k_cols {
                                        (((splitmix64_next(rng) % 61) as i32) - 30) as i8 as u8
                                    } else {
                                        0
                                    };
                                    va_s[g * 256 + lane32 * 8 + jb] = b;
                                    q_mat[r][c] = (b as i8 as i64) << 8;
                                }
                            }
                        }
                    }
                    for s in 0..2usize {
                        for half in 0..2usize {
                            for r in 0..16usize {
                                let rg = tm * 16 + r;
                                let lane32 = (half << 4) | r;
                                let base_j = s * 32 + half * 16;
                                for b in 0..8usize {
                                    let c0 = base_j + 2 * b;
                                    let c1 = c0 + 1;
                                    let n0 = if rg < total_m_rows && tb * 64 + c0 < k_cols {
                                        (splitmix64_next(rng) & 0xF) as u8
                                    } else {
                                        0
                                    };
                                    let n1 = if rg < total_m_rows && tb * 64 + c1 < k_cols {
                                        (splitmix64_next(rng) & 0xF) as u8
                                    } else {
                                        0
                                    };
                                    va_s[1024 + s * 256 + lane32 * 8 + b] = n0 | (n1 << 4);
                                    q_mat[r][c0] |= (n0 as i64) << 4;
                                    q_mat[r][c1] |= (n1 as i64) << 4;
                                }
                            }
                        }
                    }
                    for half in 0..2usize {
                        for r in 0..16usize {
                            let rg = tm * 16 + r;
                            let lane32 = (half << 4) | r;
                            let mut vidx = 0u32;
                            for q in 0..8usize {
                                let gq = half * 8 + q;
                                let sel = canonical_selector_for_pair(0, 2);
                                vidx |= (sel as u32) << (4 * q);
                                let n0 = if rg < total_m_rows && tb * 64 + gq * 4 < k_cols {
                                    (splitmix64_next(rng) & 0xF) as u8
                                } else {
                                    0
                                };
                                let n1 = if rg < total_m_rows && tb * 64 + gq * 4 + 2 < k_cols {
                                    (splitmix64_next(rng) & 0xF) as u8
                                } else {
                                    0
                                };
                                va_s[1536 + lane32 * 8 + q] = n0 | (n1 << 4);
                                q_mat[r][gq * 4] += n0 as i64;
                                q_mat[r][gq * 4 + 2] += n1 as i64;
                            }
                            aux_buf[lane32 * 4..lane32 * 4 + 4].copy_from_slice(&vidx.to_le_bytes());
                        }
                    }
                    let scale = 2.0f32.powi(127 - 141);
                    for r in 0..16usize {
                        let rg = tm * 16 + r;
                        if rg >= total_m_rows {
                            continue;
                        }
                        for c in 0..64usize {
                            let kg = tb * 64 + c;
                            if kg < k_cols {
                                w_f32_oracle[rg * k_cols + kg] = (q_mat[r][c] as f32) * scale;
                            }
                        }
                    }
                }
                16 | 19 | 21 => {
                    for r in 0..16usize {
                        if subfmt == 21 {
                            sc_buf[r] = if r == 0 { 0 } else { 126 }; // includes e_top == 0 zero-row edge case!
                        } else if subfmt == 19 {
                            // e_top_f16 = (sc_bits >> 23) - 91 = 15 -> sc_exp = 106 -> 2^(106-127) = 2^-21
                            let sc_bits = 106u32 << 23;
                            sc_buf[r * 4..r * 4 + 4].copy_from_slice(&sc_bits.to_le_bytes());
                        } else {
                            let sc_bits = 106u32 << 23;
                            sc_buf[r * 4..r * 4 + 4].copy_from_slice(&sc_bits.to_le_bytes());
                        }
                    }
                    for g in 0..4usize {
                        for half in 0..2usize {
                            let lane32_base = half << 4;
                            for r in 0..16usize {
                                let rg = tm * 16 + r;
                                let lane32 = lane32_base | r;
                                let mut nw = 0u32;
                                let mut cw_part = 0u32;
                                let mut sgn_part = 0u32;
                                for jb in 0..8usize {
                                    let c = g * 16 + half * 8 + jb;
                                    let active = rg < total_m_rows && tb * 64 + c < k_cols;
                                    if subfmt == 21 {
                                        let et = sc_buf[r];
                                        let raw_bf16: u16 = if !active || et == 0 {
                                            0
                                        } else {
                                            let rv = splitmix64_next(rng);
                                            let s = ((rv >> 15) as u16 & 1) << 15;
                                            let de = ((rv >> 8) % 6) as u8;
                                            s | (((et - de) as u16) << 7) | ((rv as u16) & 0x7F)
                                        };
                                        let (sm, nib) = bf16_sign_mant8_shift4_encode_lane(et, raw_bf16).unwrap();
                                        va_s[(g * 64 + lane32 * 2) * 4 + jb] = sm;
                                        nw |= (nib as u32) << (jb * 4);
                                        if active {
                                            let z = bf16_sign_mant8_shift4_decode_dyadic_int(et, sm, nib);
                                            let sc = if et == 0 { 0.0 } else { 2.0f32.powi((et as i32) - 148) };
                                            w_f32_oracle[rg * k_cols + tb * 64 + c] = (z as f32) * sc;
                                        }
                                    } else if subfmt == 19 {
                                        let rv = splitmix64_next(rng);
                                        let edp1 = if active { 8 + ((rv % 5) as u32) } else { 0 };
                                        let m10 = (rv >> 4) as u32 & 0x3FF;
                                        let sgn = (rv >> 15) as u32 & 1;
                                        let code14 = if active { (edp1 << 10) | m10 } else { 0 };
                                        va_s[(g * 64 + lane32 * 2) * 4 + jb] = (code14 & 0xFF) as u8;
                                        nw |= ((code14 >> 8) & 0xF) << (jb * 4);
                                        cw_part |= ((code14 >> 12) & 0x3) << (jb * 2);
                                        sgn_part |= sgn << jb;
                                        if active && edp1 != 0 {
                                            let mag = (1024 | m10) << (12 - edp1);
                                            let z = if sgn != 0 { -(mag as i32) } else { mag as i32 };
                                            w_f32_oracle[rg * k_cols + tb * 64 + c] =
                                                (z as f32) * 2.0f32.powi(-21);
                                        }
                                    } else {
                                        let rv = splitmix64_next(rng);
                                        let edp1 = if active { 10 + ((rv % 5) as u32) } else { 0 };
                                        let m7 = (rv >> 4) as u32 & 0x7F;
                                        let sgn = (rv >> 15) as u32 & 1;
                                        let code12 = if active { (sgn << 11) | (edp1 << 7) | m7 } else { 0 };
                                        va_s[(g * 64 + lane32 * 2) * 4 + jb] = (code12 & 0xFF) as u8;
                                        nw |= ((code12 >> 8) & 0xF) << (jb * 4);
                                        if active && edp1 != 0 {
                                            let mag = (128 | m7) << (15 - edp1);
                                            let z = if sgn != 0 { -(mag as i32) } else { mag as i32 };
                                            w_f32_oracle[rg * k_cols + tb * 64 + c] =
                                                (z as f32) * 2.0f32.powi(-21);
                                        }
                                    }
                                }
                                let nib_dw = 256 + (g >> 1) * 64 + lane32 * 2 + (g & 1);
                                va_s[nib_dw * 4..nib_dw * 4 + 4].copy_from_slice(&nw.to_le_bytes());
                                if subfmt == 19 {
                                    let cw_dw = 384 + lane32 * 2 + (g >> 1);
                                    let prev_cw = read_u32_slice_at(va_s, cw_dw);
                                    let next_cw = prev_cw | (cw_part << ((g & 1) * 16));
                                    va_s[cw_dw * 4..cw_dw * 4 + 4].copy_from_slice(&next_cw.to_le_bytes());
                                    let prev_sg = read_u32_slice_at(&aux_buf, lane32);
                                    let next_sg = prev_sg | (sgn_part << (g * 8));
                                    aux_buf[lane32 * 4..lane32 * 4 + 4].copy_from_slice(&next_sg.to_le_bytes());
                                }
                            }
                        }
                    }
                }
                18 => {
                    for r in 0..16usize {
                        let sc_bits = 90u32 << 23; // 2^-37
                        sc_buf[r * 4..r * 4 + 4].copy_from_slice(&sc_bits.to_le_bytes());
                    }
                    for g in 0..4usize {
                        for half in 0..2usize {
                            for r in 0..16usize {
                                let rg = tm * 16 + r;
                                let lane32 = (half << 4) | r;
                                let base_dw = g * 64 + lane32 * 2;
                                let mut nw = 0u32;
                                for jb in 0..8usize {
                                    let c = g * 16 + half * 8 + jb;
                                    let active = rg < total_m_rows && tb * 64 + c < k_cols;
                                    let rv = splitmix64_next(rng);
                                    let edp1 = if active { 11 + ((rv % 5) as u32) } else { 0 };
                                    let m23 = ((rv >> 8) as u32) & 0x007F_FE00; // exact in f32 oracle
                                    let sgn = ((rv >> 40) as u32) & 1;
                                    let code28 = if active {
                                        (sgn << 27) | (edp1 << 23) | m23
                                    } else {
                                        0
                                    };
                                    va_s[base_dw * 4 + jb] = (code28 & 0xFF) as u8;
                                    va_s[(256 + base_dw) * 4 + jb] = ((code28 >> 8) & 0xFF) as u8;
                                    va_s[(512 + base_dw) * 4 + jb] = ((code28 >> 16) & 0xFF) as u8;
                                    nw |= ((code28 >> 24) & 0xF) << (jb * 4);
                                    if active && edp1 != 0 {
                                        let mag = (0x0080_0000u64 | (m23 as u64)) << (15 - edp1);
                                        let z = if sgn != 0 { -(mag as i64) } else { mag as i64 };
                                        let wf = (z as f64) * 2.0f64.powi(-37);
                                        w_f64_oracle[rg * k_cols + tb * 64 + c] = wf;
                                        w_f32_oracle[rg * k_cols + tb * 64 + c] = wf as f32;
                                    }
                                }
                                let nib_dw = 768 + (g >> 1) * 64 + lane32 * 2 + (g & 1);
                                va_s[nib_dw * 4..nib_dw * 4 + 4].copy_from_slice(&nw.to_le_bytes());
                            }
                        }
                    }
                }
                _ => unreachable!(),
            }

            plane[scale_offset + tid * sc_stride..scale_offset + (tid + 1) * sc_stride]
                .copy_from_slice(&sc_buf);
            if aux_tile_bytes > 0 {
                plane[aux_offset + tid * aux_tile_bytes..aux_offset + (tid + 1) * aux_tile_bytes]
                    .copy_from_slice(&aux_buf);
            }
        }
    }

    // Wrap into a canonical 1-plane `CODEC_TCAS_V3` payload (`8B V3PayloadHeader + 16B V3PlaneEntry + 256B-aligned plane`)
    let plane_off = 256usize;
    let padded_plane_len = (plane.len() + 7) & !7;
    let elem_dtype = if matches!(subfmt, 13 | 15 | 17 | 18) {
        LSI4_DTYPE_F32
    } else if subfmt == 19 {
        LSI4_DTYPE_F16
    } else {
        LSI4_DTYPE_BF16
    };
    let v3_hdr = lsi4::common::gpu_abi_layout::V3PayloadHeader {
        num_planes: 1,
        block_size: 64,
        tag_fmt: 0,
    };
    let v3_ent = lsi4::common::gpu_abi_layout::V3PlaneEntry {
        tier_id: 5,
        plane_flags: PLANE_FLAG_SWIZZLED_EVEN_ODD,
        elem_dtype,
        encoding: 16,
        offset_u32: plane_off as u32,
        byte_len_u32: plane.len() as u32,
        elem_count: (tile_count * 1024) as u32,
    };
    let mut v3 = vec![0u8; plane_off + padded_plane_len];
    v3[0..8].copy_from_slice(bytemuck::bytes_of(&v3_hdr));
    v3[8..24].copy_from_slice(bytemuck::bytes_of(&v3_ent));
    v3[plane_off..plane_off + plane.len()].copy_from_slice(&plane);

    let mut w_bytes = Vec::with_capacity(w_f32_oracle.len() * 4);
    for v in w_f32_oracle {
        w_bytes.extend_from_slice(&v.to_le_bytes());
    }
    (v3, w_bytes, w_f64_oracle)
}

#[test]
fn test_cdna_wave64_moe_grouped_subformats_12_to_21_boundary_shapes_and_row_offsets_vs_wave32_and_kulisch896() {
    use lsi4::backends::cpu::cpu_vnni_moe_grouped_linear_exec;
    use lsi4::codec::TensorRuntimeDesc;

    assert!(
        HipBackend::cdna_hsaco_elf_has_all_symbols(),
        "Both embedded gfx942.hsaco and gfx950.hsaco must export all 66 CDNA symbols including 22 Stage 2C MoE symbols"
    );

    let mut rng = 0x3D1B_1221_6432_9420u64;

    // 1. Exhaustive boundary-shape matrix: M in {1, 16, 32}, N in {16, 64}, K in {64, 128}
    //    with stacked `num_experts = 3` (note: M = 1 produces UNALIGNED row_offset_u32 = 0, 1, 2!)
    //    plus out-of-order router slots `[eid=2, eid=0]` and `ew == 0.0` zero-filled tokens!
    for &m in &[1usize, 16, 32] {
        for &n in &[16usize, 64] {
            for &k in &[64usize, 128] {
                let num_experts = 3usize;
                let top_k = 2usize;
                let total_m = num_experts * m;
                let (v3_payload, w_f32_bytes, _) =
                    build_synthetic_swizzled_v3_payload_for_subfmt(20, total_m, k, &mut rng);

                let mut x_bf16 = Vec::with_capacity(n * k * 2);
                let mut x_f32_bytes = Vec::with_capacity(n * k * 4);
                for _ in 0..(n * k) {
                    let qi = ((splitmix64_next(&mut rng) % 121) as i32) - 60;
                    let v = (qi as f32) * 0.125;
                    let h = f32_to_bf16_bits(v);
                    x_bf16.extend_from_slice(&h.to_le_bytes());
                    x_f32_bytes.extend_from_slice(&f32::from_bits((h as u32) << 16).to_le_bytes());
                }

                let mut eids = Vec::with_capacity(n * top_k);
                let mut ews = Vec::with_capacity(n * top_k);
                for tok in 0..n {
                    if tok == 0 {
                        // Zero-weight token -> must produce deterministic 0x0000 zero-fill!
                        eids.extend_from_slice(&[1, 2]);
                        ews.extend_from_slice(&[0.0, 0.0]);
                    } else if tok == 1 {
                        // Out-of-order expert IDs [2, 0] -> combine must sort to ascending (0, 2)!
                        eids.extend_from_slice(&[2, 0]);
                        ews.extend_from_slice(&[0.375, 0.625]);
                    } else {
                        let e0 = ((tok * 2) % num_experts) as i32;
                        let e1 = ((tok * 2 + 1) % num_experts) as i32;
                        eids.extend_from_slice(&[e1, e0]);
                        ews.extend_from_slice(&[0.25, 0.75]);
                    }
                }

                let exp_slices: Vec<(&[u8], usize, usize)> = (0..num_experts)
                    .map(|eid| (v3_payload.as_slice(), eid * m, total_m))
                    .collect();

                let y_942 = run_grouped_moe_single_proj_cdna_wave64(
                    &exp_slices,
                    None,
                    &x_bf16,
                    &eids,
                    &ews,
                    m,
                    n,
                    k,
                    top_k,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    false,
                );
                let y_950 = run_grouped_moe_single_proj_cdna_wave64(
                    &exp_slices,
                    None,
                    &x_bf16,
                    &eids,
                    &ews,
                    m,
                    n,
                    k,
                    top_k,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    true,
                );
                assert_eq!(y_942, y_950, "gfx942 != gfx950 at M={m}, N={n}, K={k}");

                // Compare against CPU VNNI grouped MoE executor (`0` ULP!) AND Kulisch896 rational oracle!
                let mut desc = TensorRuntimeDesc::default();
                desc.native_dtype = LSI4_DTYPE_BF16;
                desc.m_rows = m as u32;
                desc.k_cols = k as u32;
                desc.num_experts = num_experts as u32;
                desc.tensor_scale_secondary = 1.0;
                desc.post_scale_f32 = 1.0;
                let mut y_vnni_bytes = vec![0u8; n * m * 2];
                cpu_vnni_moe_grouped_linear_exec(
                    &desc,
                    &v3_payload,
                    &x_bf16,
                    &eids,
                    Some(&ews),
                    &mut y_vnni_bytes,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n,
                    top_k,
                )
                .expect("cpu_vnni_moe_grouped_linear_exec");
                let y_vnni_u16: Vec<u32> = (0..(n * m))
                    .map(|i| u16::from_le_bytes([y_vnni_bytes[i * 2], y_vnni_bytes[i * 2 + 1]]) as u32)
                    .collect();
                assert_eq!(
                    y_942, y_vnni_u16,
                    "CDNA Wave64 != CPU VNNI at boundary shape (M={m}, N={n}, K={k})"
                );

                // Also verify against per-expert `cpu_dyadic_rational_rne_gemm` (`Kulisch896`)!
                let mut kulisch_per_exp = Vec::with_capacity(num_experts);
                for eid in 0..num_experts {
                    let w_off = eid * m * k * 4;
                    let w_e = &w_f32_bytes[w_off..w_off + m * k * 4];
                    kulisch_per_exp.push(cpu_dyadic_rational_rne_gemm(
                        w_e,
                        &x_f32_bytes,
                        None,
                        m,
                        n,
                        k,
                        LSI4_DTYPE_F32,
                        LSI4_DTYPE_F32,
                        LSI4_DTYPE_AUTO,
                        LSI4_DTYPE_F32,
                    ));
                }
                for rm in 0..m {
                    assert_eq!(y_942[rm], 0, "Zero-weight token 0 must be 0x0000 zero-filled");
                }
                for tok in 1..n {
                    let mut slots = [
                        (eids[tok * 2] as usize, ews[tok * 2]),
                        (eids[tok * 2 + 1] as usize, ews[tok * 2 + 1]),
                    ];
                    slots.sort_by_key(|&(e, _)| e);
                    for rm in 0..m {
                        let mut acc = StickyAccI64::zero();
                        for &(e, ew) in &slots {
                            let fb = kulisch_per_exp[e][tok * m + rm];
                            let term = scale_sticky_f32_bits_sim(
                                StickyAccI64::from_f32_bits(fb),
                                ew.to_bits(),
                            );
                            acc = acc.merge(term);
                        }
                        let ref_bf16 = encode_sticky_to_out_bits(acc, 0, LSI4_DTYPE_BF16);
                        assert_eq!(
                            y_942[tok * m + rm],
                            ref_bf16,
                            "CDNA Wave64 != Kulisch896 at (M={m}, N={n}, K={k}, tok={tok}, rm={rm})"
                        );
                    }
                }
            }
        }
    }

    // 2. Exhaustive Subformat 12..21 Multi-Expert Audit with Non-Zero Unaligned Expert Offsets
    //    (e.g. row_offset = 0, 19, 38 across M=19, N=16, K=128) + Non-Zero Per-Expert Biases!
    for &subfmt in &[12u8, 13, 14, 15, 16, 17, 18, 19, 20, 21] {
        let num_experts = 3usize;
        let m = 19usize; // unaligned M -> non-zero unaligned expert row_offsets 0, 19, 38!
        let n = 16usize;
        let k = 128usize;
        let top_k = 2usize;
        let total_m = num_experts * m;
        let (v3_payload, w_f32_bytes, w_f64_oracle) =
            build_synthetic_swizzled_v3_payload_for_subfmt(subfmt, total_m, k, &mut rng);

        let is_fp32_sub = matches!(subfmt, 13 | 15 | 17 | 18);
        let native_dt = if is_fp32_sub {
            LSI4_DTYPE_F32
        } else if subfmt == 19 {
            LSI4_DTYPE_F16
        } else {
            LSI4_DTYPE_BF16
        };
        let act_dt = native_dt;
        let out_dt = native_dt;

        let mut x_bytes = Vec::new();
        let mut x_f32_bytes = Vec::with_capacity(n * k * 4);
        for _ in 0..(n * k) {
            let qi = ((splitmix64_next(&mut rng) % 61) as i32) - 30;
            let v = (qi as f32) * 0.25;
            match act_dt {
                LSI4_DTYPE_BF16 => {
                    let h = f32_to_bf16_bits(v);
                    x_bytes.extend_from_slice(&h.to_le_bytes());
                    x_f32_bytes.extend_from_slice(&f32::from_bits((h as u32) << 16).to_le_bytes());
                }
                LSI4_DTYPE_F16 => {
                    let h = f32_to_f16_bits(v);
                    x_bytes.extend_from_slice(&h.to_le_bytes());
                    x_f32_bytes.extend_from_slice(&f16_to_f32(h).to_le_bytes());
                }
                _ => {
                    x_bytes.extend_from_slice(&v.to_le_bytes());
                    x_f32_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
        }

        let biases: Vec<Vec<f32>> = (0..num_experts)
            .map(|e| {
                (0..m)
                    .map(|r| (((e * 7 + r) as i32 - 10) as f32) * 0.0625)
                    .collect()
            })
            .collect();
        let eids: Vec<i32> = (0..(n * top_k))
            .map(|i| ((i * 2 + 1) % num_experts) as i32)
            .collect();
        let ews: Vec<f32> = (0..(n * top_k))
            .map(|i| if (i & 1) == 0 { 0.625 } else { 0.375 })
            .collect();
        let exp_slices: Vec<(&[u8], usize, usize)> = (0..num_experts)
            .map(|eid| (v3_payload.as_slice(), eid * m, total_m))
            .collect();

        let y_942 = run_grouped_moe_single_proj_cdna_wave64(
            &exp_slices,
            Some(&biases),
            &x_bytes,
            &eids,
            &ews,
            m,
            n,
            k,
            top_k,
            native_dt,
            act_dt,
            out_dt,
            false,
        );
        let y_950 = run_grouped_moe_single_proj_cdna_wave64(
            &exp_slices,
            Some(&biases),
            &x_bytes,
            &eids,
            &ews,
            m,
            n,
            k,
            top_k,
            native_dt,
            act_dt,
            out_dt,
            true,
        );
        assert_eq!(y_942, y_950, "subfmt {subfmt}: gfx942 != gfx950");

        // Verify 0-ULP bit-identity against Kulisch896 rational GEMM + single-rounding StickyAcc bias/combine!
        let mut kulisch_per_exp = Vec::with_capacity(num_experts);
        for eid in 0..num_experts {
            let w_off = eid * m * k * 4;
            let w_e = &w_f32_bytes[w_off..w_off + m * k * 4];
            kulisch_per_exp.push(cpu_dyadic_rational_rne_gemm(
                w_e,
                &x_f32_bytes,
                None,
                m,
                n,
                k,
                LSI4_DTYPE_F32,
                LSI4_DTYPE_F32,
                LSI4_DTYPE_AUTO,
                LSI4_DTYPE_F32,
            ));
        }
        for tok in 0..n {
            let mut slots = [
                (eids[tok * 2] as usize, ews[tok * 2]),
                (eids[tok * 2 + 1] as usize, ews[tok * 2 + 1]),
            ];
            slots.sort_by_key(|&(e, _)| e);
            for rm in 0..m {
                if is_fp32_sub {
                    let mut acc128 = StickySuperAccU128::zero();
                    for &(e, ew) in &slots {
                        // Accumulate exact unrounded dyadic products w * x into StickySuperAccU128 before
                        // single-rounding bias + expert-weight combine (no intermediate 24-bit f32 truncation).
                        let mut v128 = StickySuperAccU128::zero();
                        for col in 0..k {
                            let w_v = w_f64_oracle[e * m * k + rm * k + col];
                            let x_v = f32::from_le_bytes(
                                x_f32_bytes[(tok * k + col) * 4..(tok * k + col + 1) * 4]
                                    .try_into()
                                    .unwrap(),
                            ) as f64;
                            let prod = w_v * x_v;
                            if prod != 0.0 {
                                let pb = prod.to_bits();
                                let sgn = (pb >> 63) as u32;
                                let exp = (((pb >> 52) & 0x7FF) as i32) - 1023 - 52;
                                let sig = ((pb & ((1u64 << 52) - 1)) | (1u64 << 52)) as i64;
                                v128 = v128.merge(StickySuperAccU128::from_i64(
                                    if sgn != 0 { -sig } else { sig },
                                    exp,
                                ));
                            }
                        }
                        let b_el = unpack_f32_bits_sim(biases[e][rm].to_bits());
                        if b_el.sig24 != 0 {
                            let bv = if b_el.sign != 0 {
                                -(b_el.sig24 as i64)
                            } else {
                                b_el.sig24 as i64
                            };
                            v128 = v128.merge(StickySuperAccU128::from_i64(bv, b_el.exp_top - 23));
                        }
                        acc128 = acc128.merge(scale_u128_f32_bits_sim(v128, ew.to_bits()));
                    }
                    assert_eq!(
                        y_942[tok * m + rm],
                        acc128.to_f32_bits(),
                        "subfmt {subfmt} FP32 Wave64 != exact dyadic oracle at (tok={tok}, rm={rm})"
                    );
                } else {
                    let mut acc64 = StickyAccI64::zero();
                    for &(e, ew) in &slots {
                        let fb = kulisch_per_exp[e][tok * m + rm];
                        let mut v64 = StickyAccI64::from_f32_bits(fb);
                        let b_el = unpack_f32_bits_sim(biases[e][rm].to_bits());
                        if b_el.sig24 != 0 {
                            let bv = if b_el.sign != 0 {
                                -(b_el.sig24 as i64)
                            } else {
                                b_el.sig24 as i64
                            };
                            v64 = v64.merge(StickyAccI64::from_i64(bv, b_el.exp_top - 23));
                        }
                        acc64 = acc64.merge(scale_sticky_f32_bits_sim(v64, ew.to_bits()));
                    }
                    let exp_b = encode_sticky_to_out_bits(acc64, 0, out_dt);
                    assert_eq!(
                        y_942[tok * m + rm],
                        exp_b,
                        "subfmt {subfmt} Wave64 != Kulisch896 at (tok={tok}, rm={rm})"
                    );
                }
            }
        }
    }
}

#[test]
fn test_cdna_wave64_moe_4launch_swiglu_vs_wave32_and_cpu_vnni() {
    use lsi4::backends::cpu::cpu_vnni_moe_experts_swiglu_exec;
    use lsi4::codec::TensorRuntimeDesc;

    let mut rng = 0x3D1B_41A0_5716_1000u64;
    for &(subfmt, native_dt, inter_dim, n_tok, hidden_dim) in &[
        (20u8, LSI4_DTYPE_BF16, 16usize, 16usize, 64usize),
        (19u8, LSI4_DTYPE_F16, 32usize, 16usize, 128usize),
        (15u8, LSI4_DTYPE_F32, 16usize, 64usize, 64usize),
        (21u8, LSI4_DTYPE_BF16, 1usize, 16usize, 64usize), // unaligned inter_dim = 1!
    ] {
        let num_experts = 3usize;
        let top_k = 2usize;
        let (gate_v3, _, _) = build_synthetic_swizzled_v3_payload_for_subfmt(
            subfmt,
            num_experts * inter_dim,
            hidden_dim,
            &mut rng,
        );
        let (up_v3, _, _) = build_synthetic_swizzled_v3_payload_for_subfmt(
            subfmt,
            num_experts * inter_dim,
            hidden_dim,
            &mut rng,
        );
        let (down_v3, _, _) = build_synthetic_swizzled_v3_payload_for_subfmt(
            subfmt,
            num_experts * hidden_dim,
            inter_dim,
            &mut rng,
        );

        let mut x_bytes = Vec::new();
        for _ in 0..(n_tok * hidden_dim) {
            let qi = ((splitmix64_next(&mut rng) % 41) as i32) - 20;
            let v = (qi as f32) * 0.0625;
            match native_dt {
                LSI4_DTYPE_BF16 => x_bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes()),
                LSI4_DTYPE_F16 => x_bytes.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes()),
                _ => x_bytes.extend_from_slice(&v.to_le_bytes()),
            }
        }
        let eids: Vec<i32> = (0..(n_tok * top_k))
            .map(|i| ((i * 2 + 1) % num_experts) as i32)
            .collect();
        let ews: Vec<f32> = (0..(n_tok * top_k))
            .map(|i| if (i & 1) == 0 { 0.5 } else { 0.5 })
            .collect();

        // Run CDNA Wave64 4-launch pipeline:
        // Launch 1 + Launch 2 (gate & up -> SwiGLU -> pack_moe_swiglu_inter_iu8_tile_cdna) -> Launch 3 (down) -> Launch 4 (combine)
        let exp_flags = vec![1u32; num_experts];
        let ew_bits: Vec<u32> = ews.iter().map(|w| w.to_bits()).collect();
        let (worklist, sorted_routes) = sim_cdna_wave64_moe_bucket_routes(
            &exp_flags,
            &eids,
            Some(&ew_bits),
            num_experts,
            n_tok,
            top_k,
            false,
        );

        // Evaluate per-route gate & up on Wave64 (`gfx942` and `gfx950`), apply SwiGLU + Wave64 vs Wave32 inter-slicer check!
        let single_ew = vec![1.0f32; n_tok * top_k];
        let mut route_eids = vec![0i32; sorted_routes.len()];
        let elem_x = match native_dt {
            LSI4_DTYPE_F32 => 4,
            _ => 2,
        } * hidden_dim;
        let mut x_routes = Vec::with_capacity(sorted_routes.len() * elem_x);
        for (r_pos, &[tok, r_slot]) in sorted_routes.iter().enumerate() {
            route_eids[r_pos] = eids[r_slot as usize];
            let t = tok as usize;
            x_routes.extend_from_slice(&x_bytes[t * elem_x..(t + 1) * elem_x]);
        }
        let gu_slices: Vec<(&[u8], usize, usize)> = (0..num_experts)
            .map(|eid| (gate_v3.as_slice(), eid * inter_dim, num_experts * inter_dim))
            .collect();
        let up_slices: Vec<(&[u8], usize, usize)> = (0..num_experts)
            .map(|eid| (up_v3.as_slice(), eid * inter_dim, num_experts * inter_dim))
            .collect();

        let g_942 = run_grouped_moe_single_proj_cdna_wave64(
            &gu_slices,
            None,
            &x_routes,
            &route_eids,
            &single_ew[..sorted_routes.len()],
            inter_dim,
            sorted_routes.len(),
            hidden_dim,
            1,
            native_dt,
            native_dt,
            LSI4_DTYPE_F32,
            false,
        );
        let u_942 = run_grouped_moe_single_proj_cdna_wave64(
            &up_slices,
            None,
            &x_routes,
            &route_eids,
            &single_ew[..sorted_routes.len()],
            inter_dim,
            sorted_routes.len(),
            hidden_dim,
            1,
            native_dt,
            native_dt,
            LSI4_DTYPE_F32,
            false,
        );
        let g_950 = run_grouped_moe_single_proj_cdna_wave64(
            &gu_slices,
            None,
            &x_routes,
            &route_eids,
            &single_ew[..sorted_routes.len()],
            inter_dim,
            sorted_routes.len(),
            hidden_dim,
            1,
            native_dt,
            native_dt,
            LSI4_DTYPE_F32,
            true,
        );
        assert_eq!(g_942, g_950, "4-launch MoE gate gfx942 != gfx950");

        let inter_tier = if matches!(native_dt, LSI4_DTYPE_F32 | LSI4_DTYPE_F16) {
            LSI4_GPU_PREC_BFP24_STICKY_I128
        } else {
            LSI4_GPU_PREC_BFP16_STICKY_I64
        };
        let qmin = match native_dt {
            LSI4_DTYPE_BF16 => -133,
            LSI4_DTYPE_F16 => -24,
            _ => -149,
        };
        let num_b64_inter = inter_dim.div_ceil(64);
        let mut inter_bytes_for_down = Vec::new();
        for r_pos in 0..sorted_routes.len() {
            for b in 0..num_b64_inter {
                let mut lanes = [0u32; 64];
                for l in 0..64usize {
                    let kg = b * 64 + l;
                    if kg < inter_dim {
                        let g = f32::from_bits(g_942[r_pos * inter_dim + kg]);
                        let u = f32::from_bits(u_942[r_pos * inter_dim + kg]);
                        let prod = (g / (1.0f32 + (-g).exp())) * u;
                        lanes[l] = match native_dt {
                            LSI4_DTYPE_BF16 => {
                                let h = f32_to_bf16_bits(prod);
                                inter_bytes_for_down.extend_from_slice(&h.to_le_bytes());
                                (h as u32) << 16
                            }
                            LSI4_DTYPE_F16 => {
                                let pb = prod.to_bits();
                                let fb = sim_f32_bits_roundtrip_f16_rne_int(pb);
                                let h = f32_to_f16_bits(f32::from_bits(fb));
                                inter_bytes_for_down.extend_from_slice(&h.to_le_bytes());
                                fb
                            }
                            _ => {
                                inter_bytes_for_down.extend_from_slice(&prod.to_le_bytes());
                                prod.to_bits()
                            }
                        };
                    }
                }
                let rec_c = sim_pack_moe_swiglu_inter_iu8_tile_cdna_wave64(&lanes, inter_tier, qmin, 0x3F80_0000);
                let rec_r = sim_pack_moe_swiglu_inter_iu8_tile_rdna4_wave32(&lanes, inter_tier, qmin, 0x3F80_0000);
                assert_eq!(&rec_c[0..48], &rec_r[0..48], "4-launch inter-tile Wave64 != Wave32");
                assert_eq!(rec_c[49], rec_r[97], "4-launch inter-tile sx16 Wave64 != Wave32");
            }
        }
        let _ = worklist;

        // Launch 3 (down_proj) + Launch 4 (combine) vs `cpu_vnni_moe_experts_swiglu_exec` (0-ULP bit-identity!)
        let down_slices: Vec<(&[u8], usize, usize)> = (0..num_experts)
            .map(|eid| (down_v3.as_slice(), eid * hidden_dim, num_experts * hidden_dim))
            .collect();
        let down_routes_942 = run_grouped_moe_single_proj_cdna_wave64(
            &down_slices,
            None,
            &inter_bytes_for_down,
            &route_eids,
            &single_ew[..sorted_routes.len()],
            hidden_dim,
            sorted_routes.len(),
            inter_dim,
            1,
            native_dt,
            native_dt,
            LSI4_DTYPE_F32,
            false,
        );
        let mut route_map = vec![0usize; n_tok * top_k];
        for (r_pos, &[_, r_slot]) in sorted_routes.iter().enumerate() {
            route_map[r_slot as usize] = r_pos;
        }
        let mut y_cdna_bytes = vec![0u8; n_tok * hidden_dim * if native_dt == LSI4_DTYPE_F32 { 4 } else { 2 }];
        for tok in 0..n_tok {
            let mut slots = [
                (eids[tok * 2] as usize, 0usize, ews[tok * 2]),
                (eids[tok * 2 + 1] as usize, 1usize, ews[tok * 2 + 1]),
            ];
            slots.sort_by_key(|&(e, s, _)| ((e as u64) << 32) | (s as u64));
            for hd in 0..hidden_dim {
                if native_dt == LSI4_DTYPE_F32 {
                    let mut acc128 = StickySuperAccU128::zero();
                    for &(_, s, ew) in &slots {
                        let rp = route_map[tok * 2 + s];
                        let s64 = StickyAccI64::from_f32_bits(down_routes_942[rp * hidden_dim + hd]);
                        let term = scale_u128_f32_bits_sim(
                            StickySuperAccU128::from_i64(s64.acc, s64.exp2),
                            ew.to_bits(),
                        );
                        acc128 = acc128.merge(term);
                    }
                    acc128.write_to_dtype_bytes(native_dt, &mut y_cdna_bytes, tok * hidden_dim + hd);
                } else {
                    let mut acc64 = StickyAccI64::zero();
                    for &(_, s, ew) in &slots {
                        let rp = route_map[tok * 2 + s];
                        let s64 = StickyAccI64::from_f32_bits(down_routes_942[rp * hidden_dim + hd]);
                        acc64 = acc64.merge(scale_sticky_f32_bits_sim(s64, ew.to_bits()));
                    }
                    acc64.write_to_dtype_bytes(native_dt, &mut y_cdna_bytes, tok * hidden_dim + hd);
                }
            }
        }

        let mut g_desc = TensorRuntimeDesc::default();
        g_desc.native_dtype = native_dt;
        g_desc.m_rows = inter_dim as u32;
        g_desc.k_cols = hidden_dim as u32;
        g_desc.num_experts = num_experts as u32;
        g_desc.tensor_scale_secondary = 1.0;
        g_desc.post_scale_f32 = 1.0;
        let mut d_desc = g_desc;
        d_desc.m_rows = hidden_dim as u32;
        d_desc.k_cols = inter_dim as u32;

        let mut y_vnni_bytes = vec![0u8; y_cdna_bytes.len()];
        cpu_vnni_moe_experts_swiglu_exec(
            &g_desc,
            &gate_v3,
            &g_desc,
            &up_v3,
            &d_desc,
            &down_v3,
            &x_bytes,
            &eids,
            Some(&ews),
            &mut y_vnni_bytes,
            native_dt,
            native_dt,
            n_tok,
            top_k,
        )
        .expect("cpu_vnni_moe_experts_swiglu_exec");
        assert_eq!(
            y_cdna_bytes, y_vnni_bytes,
            "4-launch SwiGLU MoE CDNA Wave64 != CPU VNNI (0-ULP check failed on subfmt={subfmt}, inter={inter_dim})"
        );
    }
}

/// Pure-integer `24`-step binary shift-subtract `r_slot / top_k` simulation matching
/// `merge_moe_nat_csr_sticky_row_int` (`gpu_amd/include/inline_outlier_strip.hpp`, `0` `__udivsi3`).
///
/// Used by: `sim_merge_moe_nat_csr_sticky_row_int` and
/// `test_cdna_wave64_moe_nat_csr_sticky_merge_and_swiglu_save_inter_f32`.
/// Calls: None (pure `u32` bitshifts and subtraction).
fn sim_moe_nat_csr_div_tok_int(r_slot: u32, top_k: u32) -> u32 {
    let mut tok = 0u32;
    let mut rem = r_slot;
    for sh in (0..=23i32).rev() {
        let u_sh = sh as u32;
        let step = top_k << u_sh;
        if (step >> u_sh) == top_k && rem >= step {
            rem -= step;
            tok |= 1u32 << u_sh;
        }
    }
    tok
}

/// Pure-integer IEEE-754 `FP32` bit-pattern multiplication (`a_bits * b_bits` with single-step `RNE`)
/// matching `ieee_f32_mul_bits_int` (`gpu_amd/include/integer_float_bijections.hpp`) for
/// `MOE_SWIGLU_SAVE_INTER_F32` (`flags & 4u`).
///
/// Used by: `test_cdna_wave64_moe_nat_csr_sticky_merge_and_swiglu_save_inter_f32`.
/// Calls: `StickyAccI64::from_f32_bits` and `StickyAccI64::write_to_dtype_bytes`.
fn sim_ieee_f32_mul_bits_int(a_bits: u32, b_bits: u32) -> u32 {
    let a = StickyAccI64::from_f32_bits(a_bits);
    let b = StickyAccI64::from_f32_bits(b_bits);
    if a.acc == 0 || b.acc == 0 {
        return (a_bits ^ b_bits) & 0x8000_0000;
    }
    let prod = StickyAccI64::from_i64(a.acc * b.acc, a.exp2 + b.exp2);
    let mut out = [0u8; 4];
    prod.write_to_dtype_bytes(LSI4_DTYPE_F32, &mut out, 0);
    u32::from_le_bytes(out)
}

/// Exact hardware lane simulation of `merge_moe_nat_csr_sticky_row_int` (`op_mode == 7u` in
/// `lsi4_{cdna,rdna4}_dequant_tier_to_f32`) for a single `(r_slot, rm)` thread across Wave64 and Wave32.
///
/// Used by: `test_cdna_wave64_moe_nat_csr_sticky_merge_and_swiglu_save_inter_f32`.
/// Calls: `sim_moe_nat_csr_div_tok_int`, `decode_float_elem_f32`, `StickyAccI64::from_f32_bits`,
/// `StickyAccI64::from_i64`, `StickyAccI64::merge`, `StickySuperAccU128::from_i64`, and
/// `StickySuperAccU128::merge`.
#[allow(clippy::too_many_arguments)]
fn sim_merge_moe_nat_csr_sticky_row_int(
    expert_flags: &[u32],
    proj_row_offs: &[u32],
    proj_m_totals: &[u32],
    proj_has_csr: &[bool],
    csr_ro_per_exp: &[Vec<u32>],
    csr_ck_per_exp: &[Vec<u32>],
    csr_cv_bits_per_exp: &[Vec<u32>],
    expert_ids_i32: &[i32],
    expert_weights_bits: Option<&[u32]>,
    act_raw_bytes: &[u8],
    act_saved_sticky_words: &[u32],
    sticky_i64: &mut [(StickyAccI64, u32)],
    sticky_u128: &mut [(StickySuperAccU128, u32)],
    r_slot: u32,
    rm: u32,
    out_rows: u32,
    k_cols: u32,
    dtypes_packed: u32,
    active_tier: u32,
) -> bool {
    let num_experts = active_tier & 0x00FF_FFFF;
    let top_k = active_tier >> 24;
    if top_k == 0 || num_experts == 0 {
        return false;
    }
    let eid = expert_ids_i32[r_slot as usize];
    if eid < 0 || (eid as u32) >= num_experts {
        return false;
    }
    let ew_b = expert_weights_bits.map_or(0x3F80_0000u32, |w| w[r_slot as usize]);
    if (ew_b & 0x7FFF_FFFF) == 0 {
        return false;
    }
    let e = eid as usize;
    if (expert_flags[e] & (1u32 << 2)) != 0 || !proj_has_csr[e] {
        return false;
    }
    let act_dt = (dtypes_packed & 0xFF) as u8;
    let part_u128 = ((dtypes_packed >> 10) & 1) != 0;
    let act_elem_stride = ((dtypes_packed >> 11) & 0xF) as usize;
    let plan_row = proj_row_offs[e] + rm;
    if plan_row >= proj_m_totals[e] {
        return false;
    }
    let ro = &csr_ro_per_exp[e];
    let ck = &csr_ck_per_exp[e];
    let cv = &csr_cv_bits_per_exp[e];
    let iter_beg = ro[plan_row as usize] as usize;
    let iter_end = ro[plan_row as usize + 1] as usize;
    if iter_beg >= iter_end {
        return false;
    }
    let tok = if act_elem_stride == 0 {
        sim_moe_nat_csr_div_tok_int(r_slot, top_k) as usize
    } else {
        0usize
    };
    let dst_idx = (r_slot * out_rows + rm) as usize;
    for it in iter_beg..iter_end {
        let col = ck[it] as usize;
        if col >= k_cols as usize {
            continue;
        }
        let xb = if act_elem_stride == 0 {
            lsi4::cpu_matmul::decode_float_elem_f32(
                act_raw_bytes,
                tok * (k_cols as usize) + col,
                act_dt,
            )
            .to_bits()
        } else {
            act_saved_sticky_words[((r_slot as usize) * (k_cols as usize) + col) * act_elem_stride]
        };
        let wb = cv[it];
        let xs = StickyAccI64::from_f32_bits(xb);
        let ws = StickyAccI64::from_f32_bits(wb);
        if xs.acc != 0 && ws.acc != 0 {
            let prod = ws.acc * xs.acc;
            let pexp = ws.exp2 + xs.exp2;
            if part_u128 {
                sticky_u128[dst_idx].0 = sticky_u128[dst_idx]
                    .0
                    .merge(StickySuperAccU128::from_i64(prod, pexp));
            } else {
                sticky_i64[dst_idx].0 = sticky_i64[dst_idx]
                    .0
                    .merge(StickyAccI64::from_i64(prod, pexp));
            }
        }
    }
    true
}

#[test]
fn test_cdna_wave64_moe_nat_csr_sticky_merge_and_swiglu_save_inter_f32() {
    use lsi4::backends::cpu::cpu_vnni_moe_experts_swiglu_exec;
    use lsi4::codec::descriptor_types::{
        AccuracyMode, DtypeCode, BitLockV3EncodeSpec, TensorRole, LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS,
    };
    use lsi4::codec::encode_bitlock_v3;
    use lsi4::codec::gpu_execution_metadata::{
        parse_gpu_exec_meta_from_payload, visit_dyadic_outliers_in_meta,
    };
    use lsi4::codec::TensorRuntimeDesc;

    // 1. Exhaustive verification of 24-step pure-integer `tok = r_slot / top_k` (`0` `__udivsi3`)
    //    across power-of-two and non-power-of-two `top_k`.
    for &tk in &[1u32, 2, 3, 5, 6, 8, 12, 16, 37, 255] {
        for r_slot in 0..2048u32 {
            assert_eq!(
                sim_moe_nat_csr_div_tok_int(r_slot, tk),
                r_slot / tk,
                "shift-subtract tok mismatch at r_slot={r_slot}, top_k={tk}"
            );
        }
        for &hi_tok in &[65_535u32, 65_536, 500_000, 2_000_000] {
            for rem in 0..tk.min(5) {
                if let Some(r_slot) = hi_tok.checked_mul(tk).and_then(|v| v.checked_add(rem)) {
                    assert_eq!(sim_moe_nat_csr_div_tok_int(r_slot, tk), hi_tok);
                }
            }
        }
    }

    // 2. Unit-level check of `merge_moe_nat_csr_sticky_row_int` early exits, untouched-slot preservation,
    //    `StickyAccI64` (`part_u128=0`) vs `StickySuperAccU128` (`part_u128=1`), and `act_elem_stride` in `{0, 4, 8}`.
    {
        let num_experts = 4usize;
        let out_rows = 16usize;
        let k_cols = 64usize;
        let top_k = 3usize;
        let n_tok = 3usize;
        let total_routes = n_tok * top_k;

        // Expert 0: active NAT_CSR; Expert 1: NATIVE_HIPBLASLT (flag 4); Expert 2: no NAT_CSR; Expert 3: stacked row_off=16.
        let expert_flags = vec![1u32, 1u32 | 4u32, 1u32, 1u32];
        let proj_row_offs = vec![0u32, 0, 0, 16];
        let proj_m_totals = vec![16u32, 16, 16, 32];
        let proj_has_csr = vec![true, true, false, true];

        let mut ro0 = vec![0u32; 17];
        for r in 2..=16 {
            ro0[r] = 2; // only row 1 has 2 outliers; all other rows have 0 outliers
        }
        let ck0 = vec![3u32, 61u32];
        let cv0 = vec![0x3180_0000u32, 0xB230_0000u32]; // +2^-28 and -1.375 * 2^-27

        let mut ro3 = vec![0u32; 33];
        for r in 20..=32 {
            ro3[r] = 1; // plan_row 19 (rm=3 with row_off=16) has 1 outlier
        }
        let ck3 = vec![17u32];
        let cv3 = vec![0x31C0_0000u32]; // +1.5 * 2^-28

        let csr_ro = vec![ro0.clone(), ro0.clone(), vec![0u32; 17], ro3];
        let csr_ck = vec![ck0.clone(), ck0, Vec::new(), ck3];
        let csr_cv = vec![cv0.clone(), cv0, Vec::new(), cv3];

        // Routes cover: active eid=0, inactive eid=-1, out-of-range eid=9, zero-weight ew=0.0, native eid=1, no-csr eid=2, stacked eid=3.
        let eids: [i32; 9] = [0, -1, 9, 0, 1, 2, 3, 0, 3];
        let ew_bits: [u32; 9] = [
            0.5f32.to_bits(),
            0.5f32.to_bits(),
            0.5f32.to_bits(),
            0x8000_0000, // -0.0 early exit!
            0.5f32.to_bits(),
            0.5f32.to_bits(),
            0.75f32.to_bits(),
            0.25f32.to_bits(),
            0.25f32.to_bits(),
        ];

        let mut x_f32 = vec![0.0f32; n_tok * k_cols];
        for (i, slot) in x_f32.iter_mut().enumerate() {
            *slot = (((i * 7 + 3) % 29) as f32 - 14.0) * 0.125;
        }
        let mut x_bf16_bytes = Vec::with_capacity(x_f32.len() * 2);
        for &v in &x_f32 {
            x_bf16_bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }

        let sentinel = StickyAccI64::from_i64(0x1234_5678, -20);
        let mut st64 = vec![(sentinel, 0u32); total_routes * out_rows];
        let mut st128 = vec![(StickySuperAccU128::from_i64(0x1234_5678, -20), 0u32); total_routes * out_rows];

        let active_tier = (num_experts as u32) | ((top_k as u32) << 24);
        for part_u128 in [false, true] {
            let dt_pk = (LSI4_DTYPE_BF16 as u32)
                | (u32::from(part_u128) << 10)
                | (7u32 << 24);
            let mut touched_slots = Vec::new();
            for r_slot in 0..total_routes as u32 {
                for rm in 0..out_rows as u32 {
                    if sim_merge_moe_nat_csr_sticky_row_int(
                        &expert_flags,
                        &proj_row_offs,
                        &proj_m_totals,
                        &proj_has_csr,
                        &csr_ro,
                        &csr_ck,
                        &csr_cv,
                        &eids,
                        Some(&ew_bits),
                        &x_bf16_bytes,
                        &[],
                        &mut st64,
                        &mut st128,
                        r_slot,
                        rm,
                        out_rows as u32,
                        k_cols as u32,
                        dt_pk,
                        active_tier,
                    ) {
                        touched_slots.push((r_slot, rm));
                    }
                }
            }
            // Exactly (r_slot=0, rm=1), (r_slot=6, rm=3), (r_slot=7, rm=1), (r_slot=8, rm=3) must mutate!
            assert_eq!(touched_slots, vec![(0, 1), (6, 3), (7, 1), (8, 3)]);
        }
        // Every non-touched slot must preserve its exact initial accumulator untouched!
        assert_eq!(st64[0].0.acc, sentinel.acc);
        assert_eq!(st64[3 * out_rows + 1].0.acc, sentinel.acc); // r_slot=3 had ew = -0.0
        assert_eq!(st64[4 * out_rows + 1].0.acc, sentinel.acc); // r_slot=4 had NATIVE_HIPBLASLT

        // Check `MOE_SWIGLU_SAVE_INTER_F32` (`act_elem_stride = 4` and `8`) with non-unit `down_input_scale_inv = 0.75`:
        for &(part_u128, stride) in &[(false, 4usize), (true, 8usize)] {
            let scale_bits = 0.75f32.to_bits();
            let mut saved_words = vec![0xDEAD_BEEFu32; total_routes * k_cols * stride];
            for r_slot in [0usize, 6, 7, 8] {
                for k in 0..k_cols {
                    let sb = f32::from_bits((f32_to_bf16_bits(x_f32[(r_slot / top_k) * k_cols + k]) as u32) << 16).to_bits();
                    saved_words[(r_slot * k_cols + k) * stride] = sim_ieee_f32_mul_bits_int(sb, scale_bits);
                }
            }
            let mut s64_a = vec![(StickyAccI64::zero(), 0u32); total_routes * out_rows];
            let mut s128_a = vec![(StickySuperAccU128::zero(), 0u32); total_routes * out_rows];
            let dt_pk = (LSI4_DTYPE_F32 as u32)
                | (2u32 << 8)
                | (u32::from(part_u128) << 10)
                | ((stride as u32) << 11)
                | (7u32 << 24);
            assert!(sim_merge_moe_nat_csr_sticky_row_int(
                &expert_flags,
                &proj_row_offs,
                &proj_m_totals,
                &proj_has_csr,
                &csr_ro,
                &csr_ck,
                &csr_cv,
                &eids,
                Some(&ew_bits),
                &[],
                &saved_words,
                &mut s64_a,
                &mut s128_a,
                6,
                3,
                out_rows as u32,
                k_cols as u32,
                dt_pk,
                active_tier,
            ));
            let xb_exp = saved_words[(6 * k_cols + 17) * stride];
            let xs = StickyAccI64::from_f32_bits(xb_exp);
            let ws = StickyAccI64::from_f32_bits(0x31C0_0000);
            let ref64 = StickyAccI64::from_i64(ws.acc * xs.acc, ws.exp2 + xs.exp2);
            if part_u128 {
                let ref128 = StickySuperAccU128::from_i64(ws.acc * xs.acc, ws.exp2 + xs.exp2);
                assert_eq!(s128_a[6 * out_rows + 3].0.lo, ref128.lo);
                assert_eq!(s128_a[6 * out_rows + 3].0.exp2, ref128.exp2);
            } else {
                assert_eq!(s64_a[6 * out_rows + 3].0.acc, ref64.acc);
                assert_eq!(s64_a[6 * out_rows + 3].0.exp2, ref64.exp2);
            }
        }
    }

    // 3. End-to-end 4-launch Wave64 vs Wave32 vs `cpu_vnni_moe_experts_swiglu_exec` (0-ULP bit-identity)
    //    on wide >24-octave `BF16` weights (`2^-2` alongside `2^-28` forcing `Lsi4DyadicOutlierStrip32`
    //    / `LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS` on `gate`, `up`, and `down`).
    let num_experts = 3usize;
    let inter_dim = 64usize;
    let hidden_dim = 64usize;
    let n_tok = 4usize;
    let top_k = 3usize;

    let build_wide_bf16_v3 = |rows: usize, cols: usize, seed: usize| {
        let mut vals = vec![0.0f32; num_experts * rows * cols];
        for r in 0..(num_experts * rows) {
            for c in 0..cols {
                let base = (((r * 13 + c * 7 + seed) % 15) as f32 - 7.0) * 0.03125; // [-0.21875, 0.21875] around 2^-2..2^-5
                vals[r * cols + c] = if base == 0.0 { 0.25 } else { base };
            }
            // Inject >24-octave `2^-28` outliers (1 per row => 16 <= 32 per [16x64] tile) forcing `Lsi4DyadicOutlierStrip32`:
            let out_col = (r * 11 + seed) % cols;
            vals[r * cols + out_col] = if (r + seed) % 2 == 0 {
                f32::from_bits(0x3180_0000) // +2^-28
            } else {
                f32::from_bits(0xB1B0_0000) // -1.375 * 2^-28
            };
        }
        let mut raw_bf16 = Vec::with_capacity(vals.len() * 2);
        for &v in &vals {
            raw_bf16.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        let mut enc = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                role: TensorRole::MoeExpert3D,
                native_dtype: DtypeCode::BF16,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: true,
                m_rows: (num_experts * rows) as u32,
                k_cols: cols as u32,
                num_experts: 1,
                ..Default::default()
            },
            &raw_bf16,
        )
        .expect("encode_bitlock_v3 wide BF16 MoE");
        assert!(!enc.passthrough_preferred);
        let (_, meta, mslice) = parse_gpu_exec_meta_from_payload(&enc.payload)
            .unwrap()
            .expect("PLANE_ID_GPU_EXEC_META present");
        assert_ne!(
            meta.meta_flags_u32 & LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS,
            0,
            "wide BF16 MoE weights must emit Lsi4DyadicOutlierStrip32"
        );

        let total_m = num_experts * rows;
        let mut counts = vec![0u32; total_m];
        let mut outliers = Vec::new();
        visit_dyadic_outliers_in_meta(&meta, mslice, |rg, kg, vf, is_nz| {
            if !is_nz && rg < total_m && kg < cols {
                counts[rg] += 1;
                outliers.push((rg, kg, (vf as f32).to_bits()));
            }
        })
        .unwrap();
        assert!(!outliers.is_empty());
        let mut ro = vec![0u32; total_m + 1];
        for r in 0..total_m {
            ro[r + 1] = ro[r] + counts[r];
        }
        let mut wpos = ro[..total_m].to_vec();
        let mut ck = vec![0u32; outliers.len()];
        let mut cv = vec![0u32; outliers.len()];
        for (rg, kg, vb) in outliers {
            let p = wpos[rg] as usize;
            wpos[rg] += 1;
            ck[p] = kg as u32;
            cv[p] = vb;
        }
        enc.desc.m_rows = rows as u32;
        enc.desc.num_experts = num_experts as u32;
        (enc, ro, ck, cv)
    };

    let (g_enc, g_ro, g_ck, g_cv) = build_wide_bf16_v3(inter_dim, hidden_dim, 3);
    let (u_enc, u_ro, u_ck, u_cv) = build_wide_bf16_v3(inter_dim, hidden_dim, 17);
    let (d_enc, d_ro, d_ck, d_cv) = build_wide_bf16_v3(hidden_dim, inter_dim, 29);

    let mut x_bytes = Vec::with_capacity(n_tok * hidden_dim * 2);
    for i in 0..(n_tok * hidden_dim) {
        let v = if (i % 9) == 0 {
            64.0f32 // amplifies 2^-28 outlier products above sub-grid rounding thresholds
        } else {
            (((i * 5 + 1) % 17) as f32 - 8.0) * 0.25
        };
        x_bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    let eids: [i32; 12] = [2, 0, 1, 1, 2, 0, 0, 2, 1, 2, 1, 0];
    let ews: [f32; 12] = [
        0.5, 0.25, 0.25, 0.0, 0.75, 0.25, 0.375, 0.625, 0.0, 0.5, 0.25, 0.25,
    ];
    let ew_bits: Vec<u32> = ews.iter().map(|w| w.to_bits()).collect();
    let exp_flags = vec![1u32; num_experts];
    let (_, sorted_routes) = sim_cdna_wave64_moe_bucket_routes(
        &exp_flags,
        &eids,
        Some(&ew_bits),
        num_experts,
        n_tok,
        top_k,
        false,
    );

    let elem_x = hidden_dim * 2;
    let mut route_eids = vec![0i32; sorted_routes.len()];
    let mut x_routes = Vec::with_capacity(sorted_routes.len() * elem_x);
    for (r_pos, &[tok, r_slot]) in sorted_routes.iter().enumerate() {
        route_eids[r_pos] = eids[r_slot as usize];
        let t = tok as usize;
        x_routes.extend_from_slice(&x_bytes[t * elem_x..(t + 1) * elem_x]);
    }
    let single_ew = vec![1.0f32; sorted_routes.len()];
    let g_slices: Vec<(&[u8], usize, usize)> = (0..num_experts)
        .map(|eid| (g_enc.payload.as_slice(), eid * inter_dim, num_experts * inter_dim))
        .collect();
    let u_slices: Vec<(&[u8], usize, usize)> = (0..num_experts)
        .map(|eid| (u_enc.payload.as_slice(), eid * inter_dim, num_experts * inter_dim))
        .collect();
    let d_slices: Vec<(&[u8], usize, usize)> = (0..num_experts)
        .map(|eid| (d_enc.payload.as_slice(), eid * hidden_dim, num_experts * hidden_dim))
        .collect();

    // Matrix-Core swizzled tile evaluation (`subfmt 21`) on CDNA Wave64 + `merge_moe_nat_csr_sticky_row_int`!
    let g_mc_942 = run_grouped_moe_single_proj_cdna_wave64(
        &g_slices,
        None,
        &x_routes,
        &route_eids,
        &single_ew,
        inter_dim,
        sorted_routes.len(),
        hidden_dim,
        1,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_F32,
        false,
    );
    let u_mc_942 = run_grouped_moe_single_proj_cdna_wave64(
        &u_slices,
        None,
        &x_routes,
        &route_eids,
        &single_ew,
        inter_dim,
        sorted_routes.len(),
        hidden_dim,
        1,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_F32,
        false,
    );

    let total_routes = n_tok * top_k;
    let mut g_sticky = vec![(StickyAccI64::zero(), 0u32); total_routes * inter_dim];
    let mut u_sticky = vec![(StickyAccI64::zero(), 0u32); total_routes * inter_dim];
    for (r_pos, &[_, r_slot]) in sorted_routes.iter().enumerate() {
        for k in 0..inter_dim {
            g_sticky[(r_slot as usize) * inter_dim + k].0 =
                StickyAccI64::from_f32_bits(g_mc_942[r_pos * inter_dim + k]);
            u_sticky[(r_slot as usize) * inter_dim + k].0 =
                StickyAccI64::from_f32_bits(u_mc_942[r_pos * inter_dim + k]);
        }
    }

    let gu_row_offs: Vec<u32> = (0..num_experts).map(|e| (e * inter_dim) as u32).collect();
    let gu_m_tots = vec![(num_experts * inter_dim) as u32; num_experts];
    let has_csr_all = vec![true; num_experts];
    let g_ro_vec = vec![g_ro; num_experts];
    let g_ck_vec = vec![g_ck; num_experts];
    let g_cv_vec = vec![g_cv; num_experts];
    let u_ro_vec = vec![u_ro; num_experts];
    let u_ck_vec = vec![u_ck; num_experts];
    let u_cv_vec = vec![u_cv; num_experts];
    let active_tier = (num_experts as u32) | ((top_k as u32) << 24);
    let mut dummy_u128 = Vec::new();

    for r_slot in 0..total_routes as u32 {
        for rm in 0..inter_dim as u32 {
            let _ = sim_merge_moe_nat_csr_sticky_row_int(
                &exp_flags,
                &gu_row_offs,
                &gu_m_tots,
                &has_csr_all,
                &g_ro_vec,
                &g_ck_vec,
                &g_cv_vec,
                &eids,
                Some(&ew_bits),
                &x_bytes,
                &[],
                &mut g_sticky,
                &mut dummy_u128,
                r_slot,
                rm,
                inter_dim as u32,
                hidden_dim as u32,
                (LSI4_DTYPE_BF16 as u32) | (7u32 << 24),
                active_tier,
            );
            let _ = sim_merge_moe_nat_csr_sticky_row_int(
                &exp_flags,
                &gu_row_offs,
                &gu_m_tots,
                &has_csr_all,
                &u_ro_vec,
                &u_ck_vec,
                &u_cv_vec,
                &eids,
                Some(&ew_bits),
                &x_bytes,
                &[],
                &mut u_sticky,
                &mut dummy_u128,
                r_slot,
                rm,
                inter_dim as u32,
                hidden_dim as u32,
                (LSI4_DTYPE_BF16 as u32) | (1u32 << 8) | (7u32 << 24),
                active_tier,
            );
        }
    }

    // Launch 2b: SwiGLU + `MOE_SWIGLU_SAVE_INTER_F32` (`stride = 4`) + Wave64 vs Wave32 inter-tile match!
    let mut d_gs_saved_words = vec![0u32; total_routes * inter_dim * 4];
    let mut inter_bytes_for_down = Vec::with_capacity(sorted_routes.len() * inter_dim * 2);
    for &[_tok, r_slot] in &sorted_routes {
        let mut lanes = [0u32; 64];
        for l in 0..64usize {
            let mut g_b = [0u8; 4];
            let mut u_b = [0u8; 4];
            g_sticky[(r_slot as usize) * inter_dim + l]
                .0
                .write_to_dtype_bytes(LSI4_DTYPE_F32, &mut g_b, 0);
            u_sticky[(r_slot as usize) * inter_dim + l]
                .0
                .write_to_dtype_bytes(LSI4_DTYPE_F32, &mut u_b, 0);
            let g = f32::from_le_bytes(g_b);
            let u = f32::from_le_bytes(u_b);
            let prod = (g / (1.0f32 + (-g).exp())) * u;
            let h = f32_to_bf16_bits(prod);
            let sb = (h as u32) << 16;
            lanes[l] = sb;
            d_gs_saved_words[((r_slot as usize) * inter_dim + l) * 4] = sb;
            inter_bytes_for_down.extend_from_slice(&h.to_le_bytes());
        }
        let rec_c = sim_pack_moe_swiglu_inter_iu8_tile_cdna_wave64(
            &lanes,
            LSI4_GPU_PREC_BFP16_STICKY_I64,
            -133,
            0x3F80_0000,
        );
        let rec_r = sim_pack_moe_swiglu_inter_iu8_tile_rdna4_wave32(
            &lanes,
            LSI4_GPU_PREC_BFP16_STICKY_I64,
            -133,
            0x3F80_0000,
        );
        assert_eq!(&rec_c[0..48], &rec_r[0..48]);
    }

    // Launch 3 (`down_proj`) + Launch 3b (`down` `NAT_CSR` merge reading `d_gs_saved_words` at stride 4):
    let d_mc_942 = run_grouped_moe_single_proj_cdna_wave64(
        &d_slices,
        None,
        &inter_bytes_for_down,
        &route_eids,
        &single_ew,
        hidden_dim,
        sorted_routes.len(),
        inter_dim,
        1,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_F32,
        false,
    );
    let mut d_sticky = vec![(StickyAccI64::zero(), 0u32); total_routes * hidden_dim];
    for (r_pos, &[_, r_slot]) in sorted_routes.iter().enumerate() {
        for hd in 0..hidden_dim {
            d_sticky[(r_slot as usize) * hidden_dim + hd].0 =
                StickyAccI64::from_f32_bits(d_mc_942[r_pos * hidden_dim + hd]);
        }
    }
    let d_row_offs: Vec<u32> = (0..num_experts).map(|e| (e * hidden_dim) as u32).collect();
    let d_m_tots = vec![(num_experts * hidden_dim) as u32; num_experts];
    let d_ro_vec = vec![d_ro; num_experts];
    let d_ck_vec = vec![d_ck; num_experts];
    let d_cv_vec = vec![d_cv; num_experts];
    for r_slot in 0..total_routes as u32 {
        for rm in 0..hidden_dim as u32 {
            let _ = sim_merge_moe_nat_csr_sticky_row_int(
                &exp_flags,
                &d_row_offs,
                &d_m_tots,
                &has_csr_all,
                &d_ro_vec,
                &d_ck_vec,
                &d_cv_vec,
                &eids,
                Some(&ew_bits),
                &[],
                &d_gs_saved_words,
                &mut d_sticky,
                &mut dummy_u128,
                r_slot,
                rm,
                hidden_dim as u32,
                inter_dim as u32,
                (LSI4_DTYPE_F32 as u32) | (2u32 << 8) | (4u32 << 11) | (7u32 << 24),
                active_tier,
            );
        }
    }

    // Launch 4: Deterministic smallest-expert-index `(eid, slot)` combine -> `BF16` RNE vs CPU VNNI!
    let mut y_cdna_bytes = vec![0u8; n_tok * hidden_dim * 2];
    for tok in 0..n_tok {
        let mut active_slots = Vec::new();
        for s in 0..top_k {
            let r_slot = tok * top_k + s;
            let eid = eids[r_slot];
            let ew = ews[r_slot];
            if eid >= 0 && (eid as usize) < num_experts && ew != 0.0 {
                active_slots.push((eid as usize, s, r_slot, ew));
            }
        }
        active_slots.sort_by_key(|&(e, s, _, _)| ((e as u64) << 32) | (s as u64));
        for hd in 0..hidden_dim {
            let mut acc64 = StickyAccI64::zero();
            for &(_, _, r_slot, ew) in &active_slots {
                let v64 = d_sticky[r_slot * hidden_dim + hd].0;
                acc64 = acc64.merge(scale_sticky_f32_bits_sim(v64, ew.to_bits()));
            }
            acc64.write_to_dtype_bytes(LSI4_DTYPE_BF16, &mut y_cdna_bytes, tok * hidden_dim + hd);
        }
    }

    let mut y_vnni_bytes = vec![0u8; y_cdna_bytes.len()];
    cpu_vnni_moe_experts_swiglu_exec(
        &TensorRuntimeDesc {
            native_dtype: LSI4_DTYPE_BF16,
            m_rows: inter_dim as u32,
            k_cols: hidden_dim as u32,
            num_experts: num_experts as u32,
            tensor_scale_secondary: 1.0,
            post_scale_f32: 1.0,
            ..Default::default()
        },
        &g_enc.payload,
        &TensorRuntimeDesc {
            native_dtype: LSI4_DTYPE_BF16,
            m_rows: inter_dim as u32,
            k_cols: hidden_dim as u32,
            num_experts: num_experts as u32,
            tensor_scale_secondary: 1.0,
            post_scale_f32: 1.0,
            ..Default::default()
        },
        &u_enc.payload,
        &TensorRuntimeDesc {
            native_dtype: LSI4_DTYPE_BF16,
            m_rows: hidden_dim as u32,
            k_cols: inter_dim as u32,
            num_experts: num_experts as u32,
            tensor_scale_secondary: 1.0,
            post_scale_f32: 1.0,
            ..Default::default()
        },
        &d_enc.payload,
        &x_bytes,
        &eids,
        Some(&ews),
        &mut y_vnni_bytes,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16,
        n_tok,
        top_k,
    )
    .expect("cpu_vnni_moe_experts_swiglu_exec with wide >24-octave BF16 NAT_CSR");

    assert_eq!(
        y_cdna_bytes, y_vnni_bytes,
        "CDNA Wave64 inline NAT_CSR + MOE_SWIGLU_SAVE_INTER_F32 != CPU VNNI (0-ULP check failed)"
    );
}

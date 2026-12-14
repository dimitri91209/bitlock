// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Comprehensive unit and double-precision oracle-parity verification for the `CODEC_BITLOCK_V3`
//! TOPS-tiered 64-point Walsh-Hadamard (`H_64`) quantization codec across all 8 `.safetensors`
//! data-type families (`NVFP4`/`NF4`, packed `INT4`/`UINT4`, `FP8`, `INT8`/`UINT8`, `BF16`, `FP16`, `FP32`, `FP64`).
//!
//! Used by: Cargo integration test target `tcas_v3_codec_parity`.
//! Calls: `common::{assert_tensor_runtime_desc_abi_64b, build_structured_tensor, decode_elements_to_f64,
//! lcg_f64_uniform, lcg_next, lcg_normal_approx, matmul_f64_oracle}`, `lsi4::codec`, and `lsi4::codec`.

mod common;

use common::{
    assert_tensor_runtime_desc_abi_64b, build_structured_tensor, decode_elements_to_f64,
    lcg_f64_uniform, lcg_next, lcg_normal_approx, matmul_f64_oracle,
};
use lsi4::codec::{
    pack_exact_funnel_matrix, pack_exact_funnel_matrix_u32, pack_exact_funnel_matrix_u64, FloatFormat,
    QuantTier,
};
use lsi4::codec::{
    balanced_dual_s4_combine, balanced_dual_s4_split, block16_rademacher_signs,
    block64_rademacher_signs, canonical_neg_zero_flush, decode_exp_delta_plane_a_mid_block64,
    decode_exp_delta_two_plane_block64, decode_swizzled_tile_rows_f64, decode_bitlock_v3,
    decode_bitlock_v3_with_dtype, e2m1_nib_to_f32, e2m1_pair_split, e8m0_ceil_from_f32, e8m0_to_f32,
    encode_bitlock_v3, f16_bits_to_f32, f32_to_bf16_bits_rne_nan_safe, f32_to_e2m1_nib_fast,
    f32_to_e4m3fn_signed_byte_rne, f32_to_e5m2_signed_byte_rne, f32_to_f16_bits_rne_safe,
    f32_to_ue4m3_byte_exact, forward_h64_block_exact, forward_k16_block_exact,
    fp8_e4m3fn_to_i32_exact, fwht64_i32_unscaled, fwht64_i64_unscaled, fwht64_ortho_f64,
    inverse_h64_block_exact, inverse_k16_block_exact, kronecker16_c4xc4_forward_f64,
    kronecker16_c4xc4_inverse_f64, mixed_s4u4_combine, mixed_s4u4_split, nf4_q16_to_dual_i4,
    parse_gpu_exec_meta_from_payload, parse_swizzled_tile_plane_header, parse_v3_payload_directory,
    sparse_2of4_rank_to_selector,
    sparse_2of4_selector_complement, sparse_2of4_selector_to_lanes, roofline_tier_beats_native,
    bf16_sign_mant8_shift4_decode_dyadic_int, bf16_sign_mant8_shift4_decode_raw, bf16_sign_mant8_shift4_encode_lane, tile_scale_stride_bytes,
    tolerance_for_block_tier_mode, ue4m3_to_bf16_bits, ue4m3_to_f32, unsigned_mid_riser_combine,
    unsigned_mid_riser_split, v3_plane_slice, sum16_paired_e2m1_packed, AccuracyMode, BasisFlags,
    DisabledDtypesMask, DtypeCode, RuntimeIntPrecisionTier, BitLockV3EncodeSpec, TensorRole,
    TensorRuntimeDesc, QuantTierV3, TransformKind, CODEC_BITLOCK_V3, DESC_FLAG_HAS_POST_SCALE,
    DESC_FLAG_HAS_QZEROS, DESC_FLAG_HAS_SIMHASH_FUNNEL, DESC_FLAG_HAS_W_SUM, DESC_FLAG_USE_24BIT_ACT_LOW,
    ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ, ENC_BF16_CAST, ENC_COMPACT_DELTA_INT8, ENC_E2M1_PAIR_SPLIT, ENC_F16_CAST,
    ENC_FP8_CAST, ENC_H64_SLICE1_INT4, ENC_INT8_SCALED, ENC_MULTI_SLICE_INT4, ENC_NF4_LUT_Q16,
    ENC_SPLIT3_BF16, ENC_SWIZZLED_INT8, LSI4_DESC_MAGIC_V3,
    LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS, PLANE_FLAG_H64,
    PLANE_FLAG_INDEXED_BLOCKS, PLANE_FLAG_NATIVE_REMAINDER, PLANE_FLAG_PLANE_B,
    PLANE_FLAG_SIDEBAND, PLANE_FLAG_SWIZZLED_EVEN_ODD, PLANE_TIER_ROW_ENVELOPE, PLANE_TIER_SIMHASH,
    PLANE_TIER_W_SUM, TILE_SCALE_EXP8_16, TILE_SUBFMT_BF16_8OCT_11BIT,
    TILE_SUBFMT_FP16_8OCT_14BIT, TILE_SUBFMT_FP32_8OCT_27BIT, TILE_SUBFMT_FP8_8OCT_7BIT,
    TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4, TILE_SUBFMT_HYBRID_12B_INT8_DENSE4,
    TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4, TILE_SUBFMT_SPLIT3_24B_INT8,
    TILE_SUBFMT_SPLIT4_28B_INT8_INT4,
};

/// Verify `TensorRuntimeDesc` 64-byte C-ABI field offsets, serialization round-trip, `gfx1201`
/// hardware peak `TOPS` constants (`1,531.0 TOPS`), and `DisabledDtypesMask` bit positions.
///
/// Used by: `cargo test --test tcas_v3_codec_parity`.
/// Calls: `assert_tensor_runtime_desc_abi_64b`, `TensorRuntimeDesc::to_bytes`, `TensorRuntimeDesc::from_bytes`,
/// `QuantTierV3::rdna4_peak_tops`, `QuantTier::rdna4_peak_tops`.
#[test]
fn test_descriptor_abi_and_tops_constants() {
    assert_tensor_runtime_desc_abi_64b();
    assert_eq!(CODEC_BITLOCK_V3, 5);
    assert_eq!(LSI4_DESC_MAGIC_V3, 0x3349_534C);

    // Serialization round-trip
    let desc = TensorRuntimeDesc {
        magic_ver: LSI4_DESC_MAGIC_V3,
        role: TensorRole::MoeExpert3D as u8,
        native_dtype: DtypeCode::BF16 as u8,
        transform_kind: TransformKind::Wht64Dyadic as u8,
        encoding_variant: 3,
        accuracy_mode: AccuracyMode::OutputReferred as u8,
        residency_hint: 2,
        flags: DESC_FLAG_HAS_POST_SCALE | DESC_FLAG_HAS_SIMHASH_FUNNEL,
        tier_mask: 0b0001_0111,
        basis_flags: BasisFlags::Mixed as u8,
        dispersion_mod_b: 128,
        m_rows: 1024,
        k_cols: 4096,
        num_experts: 8,
        disabled_dtypes_mask: DisabledDtypesMask::FP8 | DisabledDtypesMask::FP16,
        sign_seed_u64: 0xDEAD_BEEF_CAFE_BABEu64,
        tensor_scale_secondary: 0.125,
        post_scale_f32: 0.0625,
        input_scale_f32: 1.5,
        downstream_alpha_f32: 0.75,
        planes_byte_len: 987654,
    };
    let bytes = desc.to_bytes();
    let decoded = TensorRuntimeDesc::from_bytes(&bytes).expect("valid v3 desc");
    assert_eq!(desc, decoded);

    let mut bad = bytes;
    bad[0] ^= 0xFF;
    assert!(TensorRuntimeDesc::from_bytes(&bad).is_err());

    // Official gfx1201 TOPS roofline constants (v0.3 and v0.2 baost4)
    assert_eq!(QuantTierV3::T1Sparse2of4.rdna4_peak_tops(), 1531.0);
    assert_eq!(QuantTierV3::T2H64Slice1OrFp4.rdna4_peak_tops(), 765.5);
    assert_eq!(QuantTierV3::T3H64FineSlice.rdna4_peak_tops(), 510.3);
    assert_eq!(QuantTierV3::T4H64DualInt4Or8Bit.rdna4_peak_tops(), 382.8);
    assert_eq!(QuantTierV3::T5Bf16OrFp16.rdna4_peak_tops(), 191.4);
    assert_eq!(QuantTierV3::T6Fp32OrCsr.rdna4_peak_tops(), 48.0);
    assert_eq!(QuantTierV3::T7Fp64OrPassthrough.rdna4_peak_tops(), 3.0);

    assert_eq!(QuantTier::Sparse2of4Int4.rdna4_peak_tops(), 1531.0);
    assert_eq!(QuantTier::DenseInt4.rdna4_peak_tops(), 765.5);
    assert_eq!(QuantTier::Int8OrFp8.rdna4_peak_tops(), 382.8);
    assert_eq!(QuantTier::CascadeBf16.rdna4_peak_tops(), 191.4);
    assert_eq!(QuantTier::CascadeFp32.rdna4_peak_tops(), 48.0);
    assert_eq!(QuantTier::CascadeFp64.rdna4_peak_tops(), 3.0);

    // Bitmask alignment invariants shared with stream.rs & Python ABI
    assert_eq!(DisabledDtypesMask::FP4, 1 << 0);
    assert_eq!(DisabledDtypesMask::SPARSE_INT4, 1 << 1);
    assert_eq!(DisabledDtypesMask::DENSE_INT4, 1 << 2);
    assert_eq!(DisabledDtypesMask::FP8, 1 << 3);
    assert_eq!(DisabledDtypesMask::INT8, 1 << 4);
    assert_eq!(DisabledDtypesMask::BF16, 1 << 5);
    assert_eq!(DisabledDtypesMask::FP16, 1 << 6);
    assert_eq!(DisabledDtypesMask::FP32, 1 << 7);
    assert_eq!(DisabledDtypesMask::F64, 1 << 8);
}

/// Verify `ExactFunnel` Plane-A `BF16` out-of-window (`delta == 4`, `q = 8`) non-clamping and
/// 64-bit `F64` `u32`-pair vs `u64` non-truncation invariants.
///
/// Used by: `cargo test --test tcas_v3_codec_parity`.
/// Calls: `f32_to_bf16_bits_rne_nan_safe`, `pack_exact_funnel_matrix`, `pack_exact_funnel_matrix_u64`, `pack_exact_funnel_matrix_u32`.
#[test]
fn test_baost4_v02_fixes_bf16_clamp_and_f64_u32_truncation() {
    // 1) baost4.rs:3965 BF16 out-of-window clamp fix: delta == 4 allows quantized value 8 (not clamped to 7)
    let k = 16usize;
    let mut vals = vec![0.0f32; k];
    // 16.0 => emax=131, scale_a = 2^(131-133) = 0.25.
    // 1.9921875 (BF16 0x3FFF, exp=127 => emax - exp = 4 > 3) triggers else branch:
    // 1.9921875 / 0.25 = 7.96875 -> rounds to 8 (`residual = 0.0078125`), whereas pre-fix [-7,7] clamp gave 7 (`0.2421875`)!
    vals[0] = 16.0;
    vals[1] = 1.9921875;
    let mut raw = Vec::with_capacity(k * 2);
    for &v in &vals {
        let bf = f32_to_bf16_bits_rne_nan_safe(v);
        raw.extend_from_slice(&bf.to_le_bytes());
    }
    let funnel = pack_exact_funnel_matrix(FloatFormat::BF16, &raw, 1, k);
    assert!(
        funnel.row_max_res[0] < 0.01,
        "BF16 delta=4 value 1.9921875 (q=8) leaked residual {} due to [-7,7] clamp bug!",
        funnel.row_max_res[0]
    );

    // 2) baost4.rs:4063 F64 u32-pair & u64 non-truncation fix
    let mut f64_vals = vec![0.0f64; k];
    for (idx, item) in f64_vals.iter_mut().enumerate() {
        // Distinct low 32 bits AND distinct high 32 bits!
        *item = 1.25 + (idx as f64) * 1e-11;
    }
    let bits_u64: Vec<u64> = f64_vals.iter().map(|v| v.to_bits()).collect();
    let mut u32_pairs = Vec::with_capacity(2 * k);
    for &b in &bits_u64 {
        u32_pairs.push((b & 0xFFFF_FFFF) as u32);
        u32_pairs.push((b >> 32) as u32);
    }
    let f_u64 = pack_exact_funnel_matrix_u64(FloatFormat::F64, &bits_u64, 1, k);
    let f_u32_pairs = pack_exact_funnel_matrix_u32(FloatFormat::F64, &u32_pairs, 1, k);
    assert_eq!(f_u64.plane_a_exp_max_packed, f_u32_pairs.plane_a_exp_max_packed);
    assert_eq!(f_u64.plane_a_i8_packed, f_u32_pairs.plane_a_i8_packed);
    assert_eq!(f_u64.host_plane_b_bytes, f_u32_pairs.host_plane_b_bytes);

    // Passing truncated m*k u32 array for F64 must panic rather than silently shifting zeros into high 32 bits!
    let truncated: Vec<u32> = bits_u64.iter().map(|&b| b as u32).collect();
    let panic_res = std::panic::catch_unwind(|| {
        let _ = pack_exact_funnel_matrix_u32(FloatFormat::F64, &truncated, 1, k);
    });
    assert!(panic_res.is_err(), "pack_exact_funnel_matrix_u32 must reject truncated m*k F64 input");
}

/// Exhaustively verify branchless `E2M1`, `UE4M3`, `BF16` NaN-safe RNE, `F16` software RNE, `E8M0`,
/// `FP8 -> i32`, `NF4 -> Dual-INT4`, `2:4` selector LUTs, and Dual-INT4 split/combine bijections.
///
/// Used by: `cargo test --test tcas_v3_codec_parity`.
/// Calls: `f32_to_e2m1_nib_fast`, `e2m1_nib_to_f32`, `f32_to_ue4m3_byte_exact`, `ue4m3_to_bf16_bits`,
/// `f32_to_bf16_bits_rne_nan_safe`, `f32_to_f16_bits_rne_safe`, `f16_bits_to_f32`, `e8m0_ceil_from_f32`,
/// `fp8_e4m3fn_to_i32_exact`, `e2m1_pair_split`, `sum16_paired_e2m1_packed`, `nf4_q16_to_dual_i4`, `sparse_2of4_rank_to_selector`.
#[test]
fn test_verified_hardware_bithacks_exhaustive() {
    // 1) f32_to_e2m1_nib_fast: boundary ties + exhaustive scan across active magnitude range
    fn ref_e2m1(x: f32) -> u8 {
        if x.is_nan() {
            return 0;
        }
        let sign = if x.to_bits() >> 31 != 0 { 8u8 } else { 0u8 };
        let ax = x.abs();
        const MAGS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let mut best_code = 0u8;
        let mut best_d = f32::INFINITY;
        for (c, &m) in MAGS.iter().enumerate() {
            let d = (ax - m).abs();
            // Round to nearest, ties to even bit0
            if d < best_d || (d == best_d && (c & 1) == 0) {
                best_d = d;
                best_code = c as u8;
            }
        }
        sign | best_code
    }

    let boundaries: [f32; 21] = [
        0.0, -0.0, 0.25, -0.25, 0.375, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, 7.0, -0.375, -0.75,
        -1.25, -1.75, -2.5, -3.5, -5.0, -7.0,
    ];
    for &x in &boundaries {
        let fast = f32_to_e2m1_nib_fast(x);
        let r = ref_e2m1(x);
        assert_eq!(fast, r, "E2M1 tie mismatch on x={}: fast={}, ref={}", x, fast, r);
    }
    // Exhaustive sweep over all mantissas & active E2M1 transition windows +/- 64 ULPs around every midpoint
    for mid in [0.25f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0] {
        let mb = mid.to_bits();
        for d in -128i32..=128i32 {
            let pos = f32::from_bits(mb.wrapping_add_signed(d));
            let neg = -pos;
            assert_eq!(f32_to_e2m1_nib_fast(pos), ref_e2m1(pos), "pos ulp mismatch at {}", pos);
            assert_eq!(f32_to_e2m1_nib_fast(neg), ref_e2m1(neg), "neg ulp mismatch at {}", neg);
        }
    }
    // Dense sweep across [0, 8.0] (every 128th F32 bit pattern across 2^23 * 64)
    let mut bits = 0x3800_0000u32;
    while bits <= 0x4100_0000u32 {
        let x = f32::from_bits(bits);
        assert_eq!(f32_to_e2m1_nib_fast(x), ref_e2m1(x), "sweep mismatch at 0x{:08x} ({})", bits, x);
        assert_eq!(f32_to_e2m1_nib_fast(-x), ref_e2m1(-x), "neg sweep mismatch at 0x{:08x}", bits);
        bits += 97;
    }

    // 2) f32_to_ue4m3_byte_exact & ue4m3_to_bf16_bits across ALL 0..=0x7E
    assert_eq!(f32_to_ue4m3_byte_exact(448.0), 0x7E);
    assert_eq!(f32_to_ue4m3_byte_exact(9999.0), 0x7E);
    assert_eq!(f32_to_ue4m3_byte_exact(0.0), 0x00);
    assert_eq!(f32_to_ue4m3_byte_exact(-1.0), 0x00);
    for b in 0u8..=0x7Eu8 {
        let f_ref = ue4m3_to_f32(b);
        let roundtrip = f32_to_ue4m3_byte_exact(f_ref);
        assert_eq!(roundtrip, b, "UE4M3 round-trip mismatch at byte 0x{:02x} (f={})", b, f_ref);

        let bf_bits = ue4m3_to_bf16_bits(b);
        let bf_f32 = f32::from_bits((bf_bits as u32) << 16);
        let expected_bf = f32_to_bf16_bits_rne_nan_safe(f_ref);
        assert_eq!(
            bf_bits, expected_bf,
            "ue4m3_to_bf16_bits mismatch at 0x{:02x}: got 0x{:04x} ({}) vs expected 0x{:04x} ({})",
            b, bf_bits, bf_f32, expected_bf, f_ref
        );
    }

    // 3) f32_to_f16_bits_rne_safe overflow / Inf / subnormals / -0.0 / NaN
    assert_eq!(f32_to_f16_bits_rne_safe(1e30), 0x7C00); // +Inf (never 0x26DB)
    assert_eq!(f32_to_f16_bits_rne_safe(-1e30), 0xFC00); // -Inf
    assert_eq!(f32_to_f16_bits_rne_safe(-0.0), 0x8000);
    assert_eq!(f32_to_f16_bits_rne_safe(0.0), 0x0000);
    assert_eq!(f16_bits_to_f32(f32_to_f16_bits_rne_safe(1.0009765625)), 1.0009765625);
    let qnan16 = f32_to_f16_bits_rne_safe(f32::from_bits(0x7FC0_0001));
    assert_eq!(qnan16 & 0x7C00, 0x7C00);
    assert_ne!(qnan16 & 0x03FF, 0);

    // 4) e8m0_ceil_from_f32 & fp8_e4m3fn_to_i32_exact
    let e = e8m0_ceil_from_f32(3.0);
    assert_eq!(e8m0_to_f32(e), 4.0);
    assert_eq!(e8m0_to_f32(e8m0_ceil_from_f32(4.0)), 4.0);
    assert_eq!(fp8_e4m3fn_to_i32_exact(0x7F), 0);
    assert_eq!(fp8_e4m3fn_to_i32_exact(0xFF), 0);
    assert_eq!(fp8_e4m3fn_to_i32_exact(0x7E), (14 << 5) << 9); // 448 * 2^9 = 229376
    for b in 0u8..=255 {
        let f = FloatFormat::F8E4M3.raw_bits_to_f64(b as u32);
        let expected = if f.is_finite() { (f * 512.0) as i32 } else { 0 };
        assert_eq!(fp8_e4m3fn_to_i32_exact(b), expected, "E4M3 exact i32 mismatch at 0x{:02x}", b);
    }

    // 5) e2m1_pair_split (all 16 E2M1 nibbles -> b0+b1 == 2*E2M1) & sum16_paired_e2m1_packed
    for nib in 0u8..16 {
        let (a, b) = e2m1_pair_split(nib);
        let sum_half = ((a as f32) + (b as f32)) * 0.5;
        assert_eq!(sum_half, e2m1_nib_to_f32(nib), "e2m1_pair_split failed on nib {}", nib);
    }
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    for _ in 0..2000 {
        let mut nibs = [0u8; 16];
        for n in &mut nibs {
            *n = (lcg_next(&mut rng) & 0xF) as u8;
        }
        let mut lo_bytes = [0u8; 4];
        let mut hi_bytes = [0u8; 4];
        for i in 0..4 {
            lo_bytes[i] = nibs[i * 2] | (nibs[i * 2 + 1] << 4);
            hi_bytes[i] = nibs[8 + i * 2] | (nibs[8 + i * 2 + 1] << 4);
        }
        let swar = sum16_paired_e2m1_packed(u32::from_le_bytes(lo_bytes), u32::from_le_bytes(hi_bytes));
        let scalar: f32 = nibs.iter().map(|&n| e2m1_nib_to_f32(n)).sum();
        assert_eq!((swar as f32) * 0.5, scalar);
    }

    // 6) NF4 Q_16 exact LUT identity: 16*hi + lo == NF4_Q16_LEVELS[code]
    const EXP_NF4_Q16: [i8; 16] = [-119, -90, -70, -55, -41, -29, -17, -6, 6, 17, 29, 41, 55, 70, 90, 119];
    for code in 0u8..16 {
        let (hi, lo) = nf4_q16_to_dual_i4(code);
        let q16 = 16 * (hi as i32) + (lo as i32);
        assert_eq!(q16, EXP_NF4_Q16[code as usize] as i32, "NF4 Q_16 mismatch at {}", code);
    }

    // 7) 3 Dual-INT4 codecs across ALL [-128, 127] / [0, 255] + adversarial q=120..=127
    for q in -128i16..=127 {
        let qi = q as i8;
        let (hi, lo) = mixed_s4u4_split(qi);
        assert!((-8..=7).contains(&hi));
        assert!(lo <= 15);
        assert_eq!(mixed_s4u4_combine(hi, lo), qi);
    }
    for q in -120i16..=119 {
        let qi = q as i8;
        let (hi, lo) = balanced_dual_s4_split(qi);
        assert!((-8..=7).contains(&hi) && (-8..=7).contains(&lo));
        assert_eq!(balanced_dual_s4_combine(hi, lo), qi);
    }
    // Adversarial q=120..127 clamp test: MixedS4U4 stays exact, BalancedDualS4 clamps cleanly to +119
    for q in 120i8..=127 {
        let (mhi, mlo) = mixed_s4u4_split(q);
        assert_eq!(mixed_s4u4_combine(mhi, mlo), q);
        let (bhi, blo) = balanced_dual_s4_split(q);
        assert_eq!(balanced_dual_s4_combine(bhi, blo), 119);
    }
    for u in 0u8..=255 {
        let (s_hi, s_lo) = unsigned_mid_riser_split(u);
        assert_eq!(unsigned_mid_riser_combine(s_hi, s_lo), u);
    }

    // 8) 2:4 selector permutation complements across all 6 ranks
    for rank in 0u8..6 {
        let s_a = sparse_2of4_rank_to_selector(rank);
        let s_b = sparse_2of4_selector_complement(rank);
        let (a0, a1) = sparse_2of4_selector_to_lanes(s_a);
        let (b0, b1) = sparse_2of4_selector_to_lanes(s_b);
        let mask = (1 << a0) | (1 << a1) | (1 << b0) | (1 << b1);
        assert_eq!(mask, 0b1111, "rank {} failed full {{0,1,2,3}} complement", rank);
    }
}

/// Verify exact zero-float 18-octave integer `H_64` (`fwht64_i32_unscaled` / `fwht64_i64_unscaled`)
/// involution and 16-point Kronecker `K_16 = C_4 x C_4` Parseval Euclidean norm preservation.
///
/// Used by: `cargo test --test tcas_v3_codec_parity`.
/// Calls: `fwht64_i32_unscaled`, `fwht64_i64_unscaled`, `fwht64_ortho_f64`, `forward_h64_block_exact`,
/// `inverse_h64_block_exact`, `kronecker16_c4xc4_forward_f64`, `kronecker16_c4xc4_inverse_f64`.
#[test]
fn test_exact_zero_float_h64_18_octave_and_k16_isometry() {
    // Int32 FWHT_64 at 18-octave max integer dynamic range (2^17 * 15 = 1,966,080; * 64 = 125M << i32::MAX)
    let mut x = [0i32; 64];
    for (i, slot) in x.iter_mut().enumerate() {
        *slot = if i == 0 {
            15 << 17
        } else if i % 2 == 0 {
            (i as i32) * 3 - 64
        } else {
            -((i as i32) * 5)
        };
    }
    let orig = x;
    fwht64_i32_unscaled(&mut x);
    let mut x_inv = x;
    fwht64_i32_unscaled(&mut x_inv);
    for i in 0..64 {
        assert_eq!(x_inv[i], orig[i] * 64);
    }

    let mut x64: [i64; 64] = x.map(|v| v as i64);
    fwht64_i64_unscaled(&mut x64);
    for i in 0..64 {
        assert_eq!(x64[i], (orig[i] as i64) * 64);
    }

    // K_16 = (1/4)(C_4 x C_4) exact orthogonality & Parseval norm
    let mut v16 = [0.0f64; 16];
    let mut rng = 0xABCD_0123_4567_89EFu64;
    for item in &mut v16 {
        *item = lcg_f64_uniform(&mut rng) * 10.0;
    }
    let orig16 = v16;
    let norm_before: f64 = orig16.iter().map(|v| v * v).sum();
    kronecker16_c4xc4_forward_f64(&mut v16);
    let norm_mid: f64 = v16.iter().map(|v| v * v).sum();
    assert!((norm_before - norm_mid).abs() < 1e-11);
    kronecker16_c4xc4_inverse_f64(&mut v16);
    for i in 0..16 {
        assert!((v16[i] - orig16[i]).abs() < 1e-12);
    }

    // Adversarial `exp8 = 16` boundary (`17`-octave vs `25`-octave dynamic range in BF16 / F32 / F64)
    for (dtype, octaves) in [
        (DtypeCode::BF16, 17i32), // exact integer kernel path (18-oct window)
        (DtypeCode::BF16, 25i32), // >17 octaves -> f64 ortho fallback
        (DtypeCode::F16, 15i32),  // F16 max normal exponent power is 2^15 = 32768 (< 65504)
        (DtypeCode::F32, 17i32),
        (DtypeCode::F32, 30i32),
    ] {
        let mut vals = [0.0f64; 64];
        let mut raw = [0u64; 64];
        vals[0] = 2.0f64.powi(octaves);
        vals[1] = 1.0;
        for j in 2..64 {
            vals[j] = ((j as i32 - 32) as f64) * 0.5;
        }
        for j in 0..64 {
            raw[j] = match dtype {
                DtypeCode::BF16 => {
                    let b = f32_to_bf16_bits_rne_nan_safe(vals[j] as f32);
                    vals[j] = FloatFormat::BF16.raw_bits_to_f64(b as u32);
                    b as u64
                }
                DtypeCode::F16 => {
                    let b = f32_to_f16_bits_rne_safe(vals[j] as f32);
                    vals[j] = FloatFormat::F16.raw_bits_to_f64(b as u32);
                    b as u64
                }
                DtypeCode::F32 => {
                    let f = vals[j] as f32;
                    vals[j] = f as f64;
                    f.to_bits() as u64
                }
                _ => unreachable!(),
            };
        }
        let sign = block64_rademacher_signs(0x42, 3);
        let h64 = forward_h64_block_exact(dtype, &raw, &vals, sign);
        let rec = inverse_h64_block_exact(&h64, sign);
        for j in 0..64 {
            let err = (rec[j] - vals[j]).abs();
            let bound = (vals[0].abs() * 1e-12).max(1e-12);
            assert!(
                err <= bound,
                "H64 exact inverse drift at {:?} octaves={} j={}: got {} vs {}",
                dtype, octaves, j, rec[j], vals[j]
            );
        }
    }

    // Double check fwht64_ortho_f64
    let mut vf = [1.5f64; 64];
    vf[5] = -99.25;
    let vf_orig = vf;
    fwht64_ortho_f64(&mut vf);
    fwht64_ortho_f64(&mut vf);
    for i in 0..64 {
        assert!((vf[i] - vf_orig[i]).abs() < 1e-12);
    }
}

/// Verify `0.0-ULP` `StrictBitwise` round-trip across all 12 concrete `DtypeCode` variants (spanning
/// all 8 `.safetensors` dtype families) and confirm `F16` remains strictly distinct from `BF16`.
///
/// Used by: `cargo test --test tcas_v3_codec_parity`.
/// Calls: `build_structured_tensor`, `encode_bitlock_v3`, `decode_bitlock_v3`, `decode_bitlock_v3_with_dtype`.
#[test]
fn test_all_8_dtype_families_strict_bitwise_roundtrip_and_f16_vs_bf16() {
    let all_dtypes = [
        DtypeCode::Nvfp4,
        DtypeCode::Nf4,
        DtypeCode::I4,
        DtypeCode::U4,
        DtypeCode::F8E4M3,
        DtypeCode::F8E5M2,
        DtypeCode::I8,
        DtypeCode::U8,
        DtypeCode::BF16,
        DtypeCode::F16,
        DtypeCode::F32,
        DtypeCode::F64,
    ];

    let m = 64u32;
    let k = 128u32;
    for &dtype in &all_dtypes {
        for &sparse in &[true, false] {
            let raw = build_structured_tensor(dtype, m as usize, k as usize, sparse, 0xCAFE_0000 + (dtype as u64));
            let spec = BitLockV3EncodeSpec {
                native_dtype: dtype,
                role: TensorRole::LinearWeight2D,
                m_rows: m,
                k_cols: k,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: true,
                ..Default::default()
            };
            let enc = encode_bitlock_v3(&spec, &raw).expect("encode strict");
            assert!(
                enc.tier_stats.stored_bytes <= enc.tier_stats.native_bytes,
                "{:?} sparse={} inflated stored {} > native {}",
                dtype, sparse, enc.tier_stats.stored_bytes, enc.tier_stats.native_bytes
            );
            if sparse && !matches!(dtype, DtypeCode::Nf4) {
                // Sparse tensors should compress strictly smaller than native across every sparse-capable format!
                assert!(
                    enc.tier_stats.stored_bytes < enc.tier_stats.native_bytes,
                    "{:?} sparse=true unexpectedly failed to shrink ({} vs {})",
                    dtype, enc.tier_stats.stored_bytes, enc.tier_stats.native_bytes
                );
            }

            let mut dec = Vec::new();
            decode_bitlock_v3(&enc.desc, &enc.payload, &mut dec).expect("decode v3 strict");
            assert_eq!(dec, raw, "0-ULP strict bitwise mismatch for {:?} sparse={}", dtype, sparse);

            let mut dec2 = Vec::new();
            let elems = (m * k) as usize;
            decode_bitlock_v3_with_dtype(dtype, elems, enc.desc.sign_seed_u64, &enc.payload, &mut dec2)
                .expect("decode_with_dtype strict");
            assert_eq!(dec2, raw);
        }
    }

    // Explicit F16 vs BF16 distinctness check:
    // 1) High-precision F16 mantissas (1 + 2^-10 = 1.0009765625) cannot fit in BF16 (7-bit mantissa) -> MUST NOT collapse to BF16
    let m16 = 32usize;
    let k16 = 64usize;
    let mut f16_raw = Vec::with_capacity(m16 * k16 * 2);
    for idx in 0..(m16 * k16) {
        let v = 1.0f32 + ((idx % 8) as f32) * (1.0 / 1024.0);
        let b16 = f32_to_f16_bits_rne_safe(v);
        f16_raw.extend_from_slice(&b16.to_le_bytes());
    }
    let enc_f16 = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::F16,
            role: TensorRole::LinearWeight2D,
            m_rows: m16 as u32,
            k_cols: k16 as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        },
        &f16_raw,
    )
    .unwrap();
    let mut dec_f16 = Vec::new();
    decode_bitlock_v3(&enc_f16.desc, &enc_f16.payload, &mut dec_f16).unwrap();
    assert_eq!(dec_f16, f16_raw, "F16 10-bit mantissas corrupted!");

    // 2) Wide-exponent BF16 values (e.g. 1e20) overflow F16 max (65504) -> MUST NOT collapse to F16
    let mut bf16_raw = Vec::with_capacity(m16 * k16 * 2);
    for idx in 0..(m16 * k16) {
        let v = if idx % 2 == 0 { 1e20f32 } else { 1.5f32 };
        let b16 = f32_to_bf16_bits_rne_nan_safe(v);
        bf16_raw.extend_from_slice(&b16.to_le_bytes());
    }
    let enc_bf16 = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            role: TensorRole::LinearWeight2D,
            m_rows: m16 as u32,
            k_cols: k16 as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        },
        &bf16_raw,
    )
    .unwrap();
    let mut dec_bf16 = Vec::new();
    decode_bitlock_v3(&enc_bf16.desc, &enc_bf16.payload, &mut dec_bf16).unwrap();
    assert_eq!(dec_bf16, bf16_raw, "BF16 8-bit exponent values corrupted!");

    // 3) GPTQ I32 `g_idx` sequential integer compression (`ENC_COMPACT_DELTA_INT8`) with 0-ULP strict identity
    let g_idx_bytes: Vec<u8> = (0..(m16 * k16) as i32)
        .flat_map(|i| (i / 128).to_le_bytes())
        .collect();
    let enc_gidx = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::I32,
            role: TensorRole::CompanionScaleOrZero,
            m_rows: 1,
            k_cols: (m16 * k16) as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        },
        &g_idx_bytes,
    )
    .unwrap();
    assert!(
        enc_gidx.tier_stats.stored_bytes < enc_gidx.tier_stats.native_bytes / 2,
        "GPTQ I32 g_idx should compress cleanly via affine delta: {} vs {}",
        enc_gidx.tier_stats.stored_bytes, enc_gidx.tier_stats.native_bytes
    );
    let mut dec_gidx = Vec::new();
    decode_bitlock_v3(&enc_gidx.desc, &enc_gidx.payload, &mut dec_gidx).unwrap();
    assert_eq!(dec_gidx, g_idx_bytes);
}

/// Verify `OutputReferredBH7` (`compact`) linear projection parity and `0`-greedy-divergence equivalence
/// against the exact `f64` matrix-multiplication oracle across `BF16`, `F16`, `F32`, `F64`, and mandatory-exact roles.
///
/// Used by: `cargo test --test tcas_v3_codec_parity`.
/// Calls: `build_structured_tensor`, `encode_bitlock_v3`, `decode_bitlock_v3`, `decode_elements_to_f64`, `matmul_f64_oracle`.
#[test]
fn test_h64_output_referred_bh7_oracle_and_greedy_equivalence() {
    let m = 64usize;
    let k = 128usize;
    let b = 4usize;

    // Input activations X [B, K]
    let mut rng_x = 0x9999_8888_7777_6666u64;
    let x: Vec<f64> = (0..(b * k)).map(|_| lcg_normal_approx(&mut rng_x)).collect();

    for &dtype in &[
        DtypeCode::F64,
        DtypeCode::F32,
        DtypeCode::BF16,
        DtypeCode::F16,
        DtypeCode::F8E4M3,
        DtypeCode::I8,
    ] {
        let mut raw = build_structured_tensor(dtype, m, k, false, 0xFACE_0100 + (dtype as u64));
        // Inject well-separated dominant class direction on row `row_star = row_idx + 17` for greedy argmax oracle check!
        // Plus add a strong 2^13 outlier spike on BF16/F32/F64 to exercise linear natural CSR outlier peeling!
        let mut w_native = decode_elements_to_f64(dtype, &raw);
        if matches!(dtype, DtypeCode::BF16 | DtypeCode::F32 | DtypeCode::F64) {
            // Write exact spike 512.0 at (0, 3)
            match dtype {
                DtypeCode::F64 => raw[3 * 8..4 * 8].copy_from_slice(&512.0f64.to_le_bytes()),
                DtypeCode::F32 => raw[3 * 4..4 * 4].copy_from_slice(&512.0f32.to_le_bytes()),
                DtypeCode::BF16 => {
                    let bf = f32_to_bf16_bits_rne_nan_safe(512.0);
                    raw[3 * 2..4 * 2].copy_from_slice(&bf.to_le_bytes());
                }
                _ => {}
            }
            w_native[3] = 512.0;
        }

        let spec = BitLockV3EncodeSpec {
            native_dtype: dtype,
            role: TensorRole::EmbedOrTiedLmHead,
            m_rows: m as u32,
            k_cols: k as u32,
            accuracy_mode: AccuracyMode::OutputReferred,
            bitwise_strict: false,
            sign_seed_u64: 0x0102_0304_0506_0708,
            tensor_scale_secondary: 1.0,
            post_scale_f32: 0.25,
            enable_exact_funnel: true,
            tied_embed_lm_head: true,
            ..Default::default()
        };
        let enc = encode_bitlock_v3(&spec, &raw).expect("encode H64 BH7");
        assert!(
            enc.tier_stats.stored_bytes <= enc.tier_stats.native_bytes,
            "{:?} H64 inflated: {} > {}",
            dtype, enc.tier_stats.stored_bytes, enc.tier_stats.native_bytes
        );

        // Verify post_scale_f32 stays strictly deferred in desc (never folded into weights!)
        assert_eq!(enc.desc.post_scale_f32, 0.25);
        assert_ne!(enc.desc.flags & DESC_FLAG_HAS_POST_SCALE, 0);

        // Verify 0-bit exact exponent-delta / Two-Plane compression is active on 16b/32b/64b float matrices
        if matches!(dtype, DtypeCode::F64 | DtypeCode::F32 | DtypeCode::BF16 | DtypeCode::F16) {
            assert!(
                !enc.passthrough_preferred,
                "{:?} should compress via Two-Plane/Single-Plane exp-delta, got passthrough",
                dtype
            );
            assert!(
                enc.tier_stats.stored_bytes < enc.tier_stats.native_bytes,
                "{:?} expected compression < native ({} vs {})",
                dtype, enc.tier_stats.stored_bytes, enc.tier_stats.native_bytes
            );
            assert!(
                enc.tier_stats.h64_blocks > 0 || (enc.desc.tier_mask & (1 << 5 | 1 << 6 | 1 << 7)) != 0,
                "{:?} expected T5/T6/T7 compression activation",
                dtype
            );
        }

        // Verify 0 dead SimHash bloat + ExactFunnel RowEnvelope & Plane-B presence when active (#367/#371/#375)
        let (_hdr, dirs) = parse_v3_payload_directory(&enc.payload).unwrap();
        assert!(
            dirs.iter().all(|e| e.tier_id != PLANE_TIER_SIMHASH),
            "{:?} must emit 0 bytes of dead PLANE_TIER_SIMHASH",
            dtype
        );
        if (enc.desc.flags & DESC_FLAG_HAS_SIMHASH_FUNNEL) != 0 {
            let env = dirs.iter().find(|e| e.tier_id == PLANE_TIER_ROW_ENVELOPE);
            let pb = dirs
                .iter()
                .find(|e| e.encoding == ENC_SPLIT3_BF16 && (e.plane_flags & PLANE_FLAG_PLANE_B) != 0);
            assert!(env.is_some() && pb.is_some(), "{:?} Funnel must carry RowEnvelope + Plane-B", dtype);
            assert_eq!(env.unwrap().byte_len_u32 as usize, m * 16);
        }

        // Decode via both TensorRuntimeDesc and with_dtype (proving 0-bit exact reconstruction!)
        let mut dec_raw = Vec::new();
        decode_bitlock_v3(&enc.desc, &enc.payload, &mut dec_raw).expect("decode BH7");
        let mut dec_raw2 = Vec::new();
        decode_bitlock_v3_with_dtype(dtype, m * k, enc.desc.sign_seed_u64, &enc.payload, &mut dec_raw2)
            .expect("decode_with_dtype BH7 M>1");
        assert_eq!(dec_raw2, dec_raw, "{:?} decode_with_dtype mismatch for M>1 seed!=0", dtype);
        let mut canon_raw = raw.clone();
        canonical_neg_zero_flush(dtype, &mut canon_raw);
        assert_eq!(
            dec_raw, canon_raw,
            "{:?} OutputReferredBH7 must be 0-bit exact (modulo canonical -0.0 -> +0.0)",
            dtype
        );
        let w_dec = decode_elements_to_f64(dtype, &dec_raw);
        assert_eq!(w_dec.len(), w_native.len());

        let y_ref = matmul_f64_oracle(&x, &w_native, b, m, k);
        let y_dec = matmul_f64_oracle(&x, &w_dec, b, m, k);
        let mut diff_sq = 0.0;
        let mut ref_sq = 0.0;
        for (a, b) in y_ref.iter().zip(y_dec.iter()) {
            let d = a - b;
            diff_sq += d * d;
            ref_sq += a * a;
        }
        let rel_l2 = if ref_sq > 0.0 { (diff_sq / ref_sq).sqrt() } else { 0.0 };
        assert_eq!(
            rel_l2, 0.0,
            "{:?} output-referred rel L2 must be strictly 0.0, got {:.9}",
            dtype, rel_l2
        );

        // Verify Static W_sum plane (if emitted) matches reconstructed block sums
        let (_hdr, dirs) = parse_v3_payload_directory(&enc.payload).unwrap();
        if let Some(wsum_entry) = dirs.iter().find(|e| e.tier_id == PLANE_TIER_W_SUM) {
            let ws_bytes = v3_plane_slice(&enc.payload, wsum_entry).unwrap();
            for (blk_idx, ch) in ws_bytes.chunks_exact(4).enumerate() {
                let recorded = f32::from_bits(u32::from_le_bytes(ch.try_into().unwrap())) as f64;
                let actual: f64 = w_dec[blk_idx * 64..(blk_idx + 1) * 64].iter().sum();
                assert!(
                    (recorded - actual).abs() <= 0.05 * actual.abs().max(1.0),
                    "{:?} w_sum mismatch blk {}: {} vs {}",
                    dtype, blk_idx, recorded, actual
                );
            }
        }
    }

    // Greedy argmax equivalence test (`output_lsi4 == output_native`) on logit projection matrix
    // Construct X_logits = W[winner] * 2.0 + small noise so greedy argmax has clear margin matching real LLM logits
    let w_f32_raw = build_structured_tensor(DtypeCode::F32, m, k, false, 0x7777_1111);
    let w_f32 = decode_elements_to_f64(DtypeCode::F32, &w_f32_raw);
    let mut x_prompts = vec![0.0f64; b * k];
    for p in 0..b {
        let winner_row = (p * 13 + 5) % m;
        for c in 0..k {
            x_prompts[p * k + c] = w_f32[winner_row * k + c];
        }
    }
    let enc_lm = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::F32,
            role: TensorRole::EmbedOrTiedLmHead,
            m_rows: m as u32,
            k_cols: k as u32,
            accuracy_mode: AccuracyMode::OutputReferred,
            bitwise_strict: false,
            enable_exact_funnel: true,
            ..Default::default()
        },
        &w_f32_raw,
    )
    .unwrap();
    let mut dec_lm_raw = Vec::new();
    decode_bitlock_v3(&enc_lm.desc, &enc_lm.payload, &mut dec_lm_raw).unwrap();
    let w_lm_dec = decode_elements_to_f64(DtypeCode::F32, &dec_lm_raw);
    let logits_ref = matmul_f64_oracle(&x_prompts, &w_f32, b, m, k);
    let logits_lsi4 = matmul_f64_oracle(&x_prompts, &w_lm_dec, b, m, k);
    for p in 0..b {
        let argmax = |slice: &[f64]| -> usize {
            slice
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        let a_ref = argmax(&logits_ref[p * m..(p + 1) * m]);
        let a_dec = argmax(&logits_lsi4[p * m..(p + 1) * m]);
        assert_eq!(a_dec, a_ref, "greedy argmax divergence at prompt {}: {} != {}", p, a_dec, a_ref);
    }

    // MoeExpert3D 3D decode_bitlock_v3 test (`num_experts = 3`)
    let exp_m = 16usize;
    let exp_k = 64usize;
    let num_experts = 3usize;
    let moe_raw = build_structured_tensor(DtypeCode::BF16, exp_m * num_experts, exp_k, true, 0x3333_4444);
    let enc_moe = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            role: TensorRole::MoeExpert3D,
            m_rows: exp_m as u32,
            k_cols: exp_k as u32,
            num_experts: num_experts as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        },
        &moe_raw,
    )
    .unwrap();
    let mut dec_moe = Vec::new();
    decode_bitlock_v3(&enc_moe.desc, &enc_moe.payload, &mut dec_moe).unwrap();
    assert_eq!(dec_moe, moe_raw);
}

/// Verify discrete integer (`I8`, `U8`) and narrow `FP8` blocks achieve `0` integer reconstruction error
/// across `T0`, `T1`, `T2`, `ENC_COMPACT_DELTA_INT8`, and `T7` passthrough without lossy `H_64` drift.
///
/// Used by: `cargo test --test tcas_v3_codec_parity`.
/// Calls: `encode_bitlock_v3`, `decode_bitlock_v3`.
#[test]
fn test_i8_u8_bh7_zero_integer_error_cascade() {
    // Mixed 8-block per row [16, 256] I8 and U8 tensors spanning ALL regimes:
    // col blk 0: T0 zero
    // col blk 1: T1 2:4 sparse containing -8 (tests exact integer scale including -8)
    // col blk 2: T2 dense [-8..=7] (tests dense I4 even when --disable-int8 is set)
    // col blk 3: shifted [40..=55] (tests ENC_COMPACT_DELTA_INT8 span<16: 4b, or 5b if dense-int4 disabled)
    // col blk 4+: full-span [-127..=127] / [0..=255] (must NEVER enter lossy H_64; stays T7 native)
    let m = 16usize;
    let k = 320usize; // 5 * 64 blocks per row
    let mut i8_raw = vec![0u8; m * k];
    let mut u8_raw = vec![0u8; m * k];
    for r in 0..m {
        for c in 0..k {
            let b = c / 64;
            let j = c % 64;
            let vi8: i8 = match b {
                0 => 0,
                1 => {
                    if j % 4 >= 2 {
                        0
                    } else if j == 0 {
                        -8
                    } else {
                        ((j % 7) as i8) - 3
                    }
                }
                2 => ((j % 16) as i8) - 8,
                3 => 40 + ((j % 15) as i8),
                _ => (((r * 37 + j * 13) % 255) as i32 - 127) as i8,
            };
            i8_raw[r * k + c] = vi8 as u8;
            let vu8: u8 = match b {
                0 => 0,
                1 => {
                    if j % 4 >= 2 {
                        0
                    } else {
                        ((j % 7) + 1) as u8
                    }
                }
                2 => (j % 8) as u8,
                3 => 100 + (j % 15) as u8,
                _ => ((r * 41 + j * 19) % 256) as u8,
            };
            u8_raw[r * k + c] = vu8;
        }
    }

    for (dtype, raw) in [(DtypeCode::I8, &i8_raw), (DtypeCode::U8, &u8_raw)] {
        for mask in [
            DisabledDtypesMask::NONE,
            DisabledDtypesMask(DisabledDtypesMask::INT8),
            DisabledDtypesMask(DisabledDtypesMask::DENSE_INT4),
            DisabledDtypesMask(DisabledDtypesMask::SPARSE_INT4),
            DisabledDtypesMask(DisabledDtypesMask::FP4),
        ] {
            let enc = encode_bitlock_v3(
                &BitLockV3EncodeSpec {
                    native_dtype: dtype,
                    role: TensorRole::LinearWeight2D,
                    m_rows: m as u32,
                    k_cols: k as u32,
                    accuracy_mode: AccuracyMode::OutputReferred,
                    bitwise_strict: false,
                    disabled_dtypes: mask,
                    ..Default::default()
                },
                raw,
            )
            .unwrap();
            assert_eq!(
                enc.tier_stats.h64_blocks, 0,
                "{:?} under OutputReferredBH7 must NEVER emit lossy H_64 blocks (mask=0x{:x})",
                dtype, mask.0
            );
            assert!(enc.tier_stats.stored_bytes <= enc.tier_stats.native_bytes);
            if mask == DisabledDtypesMask::NONE {
                assert!(
                    enc.tier_stats.stored_bytes < enc.tier_stats.native_bytes,
                    "{:?} mixed integer tensor should compress strictly below native",
                    dtype
                );
            }
            if mask == DisabledDtypesMask(DisabledDtypesMask::INT8) {
                assert_ne!(
                    enc.desc.tier_mask & (1 << 2),
                    0,
                    "{:?} [-8..=7] / [0..=7] block should use T2 dense I4 when INT8 disabled",
                    dtype
                );
            }
            let mut dec = Vec::new();
            decode_bitlock_v3(&enc.desc, &enc.payload, &mut dec).unwrap();
            assert_eq!(
                &dec, raw,
                "{:?} OutputReferredBH7 MUST be 0-integer-error bit-exact (mask=0x{:x})",
                dtype, mask.0
            );
        }
    }

    // Also verify F8_E5M2 and F8_E4M3 (already-8-bit float inputs) suffer 0.0 lossy H64 error under OutputReferredBH7!
    for f8_dtype in [DtypeCode::F8E5M2, DtypeCode::F8E4M3] {
        let raw_f8 = build_structured_tensor(f8_dtype, 64, 128, false, 0xF800 + (f8_dtype as u64));
        for mask in [
            DisabledDtypesMask::NONE,
            DisabledDtypesMask(DisabledDtypesMask::FP8),
            DisabledDtypesMask(DisabledDtypesMask::INT4),
        ] {
            let enc = encode_bitlock_v3(
                &BitLockV3EncodeSpec {
                    native_dtype: f8_dtype,
                    role: TensorRole::LinearWeight2D,
                    m_rows: 64,
                    k_cols: 128,
                    accuracy_mode: AccuracyMode::OutputReferred,
                    bitwise_strict: false,
                    disabled_dtypes: mask,
                    ..Default::default()
                },
                &raw_f8,
            )
            .unwrap();
            assert!(enc.tier_stats.stored_bytes <= enc.tier_stats.native_bytes);
            let mut dec = Vec::new();
            decode_bitlock_v3(&enc.desc, &enc.payload, &mut dec).unwrap();
            let orig_vals = decode_elements_to_f64(f8_dtype, &raw_f8);
            let dec_vals = decode_elements_to_f64(f8_dtype, &dec);
            for (ov, dv) in orig_vals.iter().zip(dec_vals.iter()) {
                assert_eq!(
                    dv, ov,
                    "{:?} under OutputReferredBH7 MUST have 0.0 weight error (mask=0x{:x})",
                    f8_dtype, mask.0
                );
            }
        }
    }
}

/// Verify every individual `--disable-*` bit in `DisabledDtypesMask` suppresses its target tier/encoding
/// while falling back losslessly to permitted tiers or native original-dtype remainders.
///
/// Used by: `cargo test --test tcas_v3_codec_parity`.
/// Calls: `DisabledDtypesMask::from_csv`, `build_structured_tensor`, `encode_bitlock_v3`, `decode_bitlock_v3`, `parse_v3_payload_directory`.
#[test]
fn test_individual_disable_dtype_flags_and_native_remainder() {
    // 1) Parse CSV & env flags covering all individual flags + sparse/dense decoupled
    let parsed = DisabledDtypesMask::from_csv(
        "fp4,sparse-int4,dense-int4,fp8,int8,bf16,fp16,fp32,f64",
    )
    .unwrap();
    assert!(!parsed.allows_fp4());
    assert!(!parsed.allows_sparse_int4());
    assert!(!parsed.allows_dense_int4());
    assert!(!parsed.allows_int4_any());
    assert!(!parsed.allows_fp8());
    assert!(!parsed.allows_int8());
    assert!(!parsed.allows_bf16());
    assert!(!parsed.allows_fp16());
    assert!(!parsed.allows_fp32());
    assert!(!parsed.allows_f64());
    assert_eq!(
        parsed.to_disabled_names(),
        vec!["fp4", "int4", "fp8", "int8", "bf16", "fp16", "fp32", "f64"]
    );
    assert_eq!(
        DisabledDtypesMask::from_csv("sparse-int4").unwrap().0,
        DisabledDtypesMask::SPARSE_INT4
    );
    assert_eq!(
        DisabledDtypesMask::from_csv("dense-int4").unwrap().0,
        DisabledDtypesMask::DENSE_INT4
    );
    assert!(DisabledDtypesMask::from_csv("bad-dtype").is_err());

    // 2) Verify every individual flag across input dtypes:
    //    - Disabled target dtype NEVER appears on quantized/cast weight planes
    //    - Unquantizable remainders ALWAYS stay strictly in `native_dtype` (0 inflation / 0 lossy demotion)
    //    - `stored_bytes <= native_bytes` holds universally
    let m = 64u32;
    let k = 128u32;
    let input_dtypes = [
        DtypeCode::F64,
        DtypeCode::F32,
        DtypeCode::BF16,
        DtypeCode::F16,
        DtypeCode::F8E4M3,
        DtypeCode::I8,
        DtypeCode::U8,
        DtypeCode::I4,
        DtypeCode::Nvfp4,
    ];
    let masks = [
        DisabledDtypesMask(DisabledDtypesMask::FP4),
        DisabledDtypesMask(DisabledDtypesMask::SPARSE_INT4),
        DisabledDtypesMask(DisabledDtypesMask::DENSE_INT4),
        DisabledDtypesMask(DisabledDtypesMask::INT4),
        DisabledDtypesMask(DisabledDtypesMask::FP8),
        DisabledDtypesMask(DisabledDtypesMask::INT8),
        DisabledDtypesMask(DisabledDtypesMask::BF16),
        DisabledDtypesMask(DisabledDtypesMask::FP16),
        DisabledDtypesMask(DisabledDtypesMask::FP32),
        DisabledDtypesMask(DisabledDtypesMask::F64),
        parsed, // ALL output dtypes disabled -> native remainder passthrough!
    ];

    for &dtype in &input_dtypes {
        let raw_sparse = build_structured_tensor(dtype, m as usize, k as usize, true, 0xA11_0000 + (dtype as u64));
        let raw_dense = build_structured_tensor(dtype, m as usize, k as usize, false, 0xB22_0000 + (dtype as u64));

        for (raw, mode, strict) in [
            (&raw_sparse, AccuracyMode::StrictBitwise, true),
            (&raw_dense, AccuracyMode::OutputReferred, false),
        ] {
            for &mask in &masks {
                let enc = encode_bitlock_v3(
                    &BitLockV3EncodeSpec {
                        native_dtype: dtype,
                        role: TensorRole::LinearWeight2D,
                        m_rows: m,
                        k_cols: k,
                        accuracy_mode: mode,
                        bitwise_strict: strict,
                        disabled_dtypes: mask,
                        ..Default::default()
                    },
                    raw,
                )
                .expect("encode with disable mask");

                assert!(
                    enc.tier_stats.stored_bytes <= enc.tier_stats.native_bytes,
                    "mask 0x{:x} on {:?} inflated bytes {} > {}",
                    mask.0, dtype, enc.tier_stats.stored_bytes, enc.tier_stats.native_bytes
                );

                // Inspect directory entries
                if !enc.passthrough_preferred {
                    let (_hdr, dirs) = parse_v3_payload_directory(&enc.payload).unwrap();
                    for e in &dirs {
                        if (e.plane_flags & PLANE_FLAG_SIDEBAND) != 0 {
                            continue;
                        }
                        if e.tier_id == 7 && (e.plane_flags & PLANE_FLAG_NATIVE_REMAINDER) != 0 {
                            assert_eq!(
                                e.elem_dtype, dtype as u8,
                                "NativeRemainder MUST keep original dtype {:?}, got {}",
                                dtype, e.elem_dtype
                            );
                            continue;
                        }
                        if e.tier_id == 1 && !mask.allows_sparse_int4() {
                            panic!("T1 sparse emitted even though SPARSE_INT4 disabled! mask=0x{:x}", mask.0);
                        }
                        let ed = DtypeCode::from_u8(e.elem_dtype).unwrap();
                        let allowed = if e.tier_id == 1 && matches!(ed, DtypeCode::I4 | DtypeCode::U4) {
                            mask.allows_sparse_int4()
                        } else {
                            mask.allows_dtype_code(ed)
                        };
                        assert!(
                            allowed,
                            "Disabled dtype {:?} (tier={}, enc={}) emitted for input {:?} under mask 0x{:x}",
                            ed, e.tier_id, e.encoding, dtype, mask.0
                        );
                    }
                } else {
                    // Passthrough stays native to input dtype!
                    assert_eq!(enc.desc.native_dtype, dtype as u8);
                }

                // Decode succeeds cleanly
                let mut dec = Vec::new();
                decode_bitlock_v3(&enc.desc, &enc.payload, &mut dec).unwrap();
                assert_eq!(dec.len(), raw.len());
                if strict {
                    assert_eq!(&dec, raw, "strict bitwise mismatch under mask 0x{:x} for {:?}", mask.0, dtype);
                }
            }
        }
    }

    // 3) Explicitly verify decoupled `sparse-int4` vs `dense-int4`:
    // On sparse BF16 H64 tensor: with SPARSE_INT4 disabled only -> T1 skipped, T2/T4 dense INT4 still active!
    let raw_sparse_bf16 = build_structured_tensor(DtypeCode::BF16, m as usize, k as usize, true, 0x5555);
    let enc_no_sp = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            role: TensorRole::LinearWeight2D,
            m_rows: m,
            k_cols: k,
            accuracy_mode: AccuracyMode::OutputReferred,
            disabled_dtypes: DisabledDtypesMask(DisabledDtypesMask::SPARSE_INT4),
            ..Default::default()
        },
        &raw_sparse_bf16,
    )
    .unwrap();
    assert_eq!(enc_no_sp.desc.tier_mask & (1 << 1), 0, "T1 sparse must not run");
    assert_ne!(
        enc_no_sp.desc.tier_mask & ((1 << 2) | (1 << 4)),
        0,
        "Dense INT4 should still be allowed when only SPARSE_INT4 is disabled"
    );

    // With DENSE_INT4 disabled only -> T1 sparse INT4 IS STILL ALLOWED on sparse blocks!
    let enc_no_dense = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            role: TensorRole::LinearWeight2D,
            m_rows: m,
            k_cols: k,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            disabled_dtypes: DisabledDtypesMask(DisabledDtypesMask::DENSE_INT4),
            ..Default::default()
        },
        &raw_sparse_bf16,
    )
    .unwrap();
    assert_ne!(
        enc_no_dense.desc.tier_mask & (1 << 1),
        0,
        "T1 sparse 2:4 MUST still run when only DENSE_INT4 is disabled"
    );

    // 4) Verifier #285 regression: all-2:4-sparse Nvfp4 (`16x64`, quads `[0x9, 0x5, 0, 0]`) under `--disable-fp4`
    //    MUST NOT emit FP4 on T1..T6 and MUST NOT relabel raw E2M1 codewords as I4; non-zero blocks must stay Nvfp4 native/passthrough!
    let nvfp4_all_sparse: Vec<u8> = std::iter::repeat_n([0x59u8, 0x00u8], (16 * 64) / 4)
        .flatten()
        .collect();
    let enc_nvfp4_nofp4 = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::Nvfp4,
            role: TensorRole::LinearWeight2D,
            m_rows: 16,
            k_cols: 64,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            disabled_dtypes: DisabledDtypesMask(DisabledDtypesMask::FP4),
            ..Default::default()
        },
        &nvfp4_all_sparse,
    )
    .unwrap();
    assert_eq!(
        enc_nvfp4_nofp4.desc.tier_mask & (1 << 1),
        0,
        "Nvfp4 under --disable-fp4 must NOT emit raw E2M1 nibbles on T1 relabeled as I4"
    );
    assert!(enc_nvfp4_nofp4.passthrough_preferred);
    assert_eq!(enc_nvfp4_nofp4.desc.native_dtype, DtypeCode::Nvfp4 as u8);
    assert_eq!(enc_nvfp4_nofp4.tier_stats.stored_bytes, nvfp4_all_sparse.len() as u64);
    let mut dec_nvfp4_nofp4 = Vec::new();
    decode_bitlock_v3(&enc_nvfp4_nofp4.desc, &enc_nvfp4_nofp4.payload, &mut dec_nvfp4_nofp4).unwrap();
    assert_eq!(dec_nvfp4_nofp4, nvfp4_all_sparse);

    // Mixed 50% T0Zero + 50% 2:4-sparse Nvfp4 under `--disable-fp4`: T0 compresses zero blocks, non-zero stays Nvfp4 NativeRemainder
    let mut nvfp4_half_zero = vec![0u8; (16 * 64) / 2];
    for blk in 0..((16 * 64) / 16) {
        if blk % 2 == 1 {
            for q in 0..4 {
                nvfp4_half_zero[blk * 8 + q * 2] = 0x59;
            }
        }
    }
    let enc_nvfp4_half = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::Nvfp4,
            role: TensorRole::LinearWeight2D,
            m_rows: 16,
            k_cols: 64,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            disabled_dtypes: DisabledDtypesMask(DisabledDtypesMask::FP4),
            ..Default::default()
        },
        &nvfp4_half_zero,
    )
    .unwrap();
    assert!(enc_nvfp4_half.tier_stats.stored_bytes <= nvfp4_half_zero.len() as u64);
    if !enc_nvfp4_half.passthrough_preferred {
        let (_h, dirs) = parse_v3_payload_directory(&enc_nvfp4_half.payload).unwrap();
        for e in &dirs {
            if (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0 {
                assert_ne!(e.elem_dtype, DtypeCode::I4 as u8);
                assert_eq!(e.tier_id, 7);
                assert_ne!(e.plane_flags & PLANE_FLAG_NATIVE_REMAINDER, 0);
                assert_eq!(e.elem_dtype, DtypeCode::Nvfp4 as u8);
            }
        }
    }
    let mut dec_nvfp4_half = Vec::new();
    decode_bitlock_v3(&enc_nvfp4_half.desc, &enc_nvfp4_half.payload, &mut dec_nvfp4_half).unwrap();
    assert_eq!(dec_nvfp4_half, nvfp4_half_zero);

    // 5) Verifier #380 regression: narrow-span (`span <= 15`, outside `[-8..=7]`) I8/U8/I32 block16 tensors
    //    under `--disable-int8` MUST NEVER emit `ENC_COMPACT_DELTA_INT8 (19)` or `ENC_INT8_SCALED (25)`.
    let narrow_i8: Vec<u8> = (0..128).map(|i| if i < 16 { 0 } else { (40 + (i % 12)) as u8 }).collect();
    let narrow_u8: Vec<u8> = (0..128).map(|i| if i < 16 { 0 } else { (100 + (i % 12)) as u8 }).collect();
    let narrow_i32: Vec<u8> = (0..128i32)
        .flat_map(|i| (if i < 16 { 0i32 } else { (i / 16) * 10 + (i % 12) }).to_le_bytes())
        .collect();
    for (dt, raw_int) in [
        (DtypeCode::I8, &narrow_i8),
        (DtypeCode::U8, &narrow_u8),
        (DtypeCode::I32, &narrow_i32),
    ] {
        let enc_no_i8 = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: dt,
                role: TensorRole::CompanionScaleOrZero,
                m_rows: 1,
                k_cols: 128,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: true,
                disabled_dtypes: DisabledDtypesMask(DisabledDtypesMask::INT8),
                ..Default::default()
            },
            raw_int,
        )
        .unwrap();
        assert!(enc_no_i8.tier_stats.stored_bytes <= raw_int.len() as u64);
        if !enc_no_i8.passthrough_preferred {
            let (_h, dirs) = parse_v3_payload_directory(&enc_no_i8.payload).unwrap();
            for e in &dirs {
                if (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                    && (e.plane_flags & PLANE_FLAG_NATIVE_REMAINDER) == 0
                {
                    assert_ne!(
                        e.encoding, ENC_COMPACT_DELTA_INT8,
                        "{:?} emitted ENC_COMPACT_DELTA_INT8 (19) under --disable-int8!",
                        dt
                    );
                    assert_ne!(
                        e.encoding, ENC_INT8_SCALED,
                        "{:?} emitted ENC_INT8_SCALED (25) under --disable-int8!",
                        dt
                    );
                }
            }
        }
        let mut dec_no_i8 = Vec::new();
        decode_bitlock_v3(&enc_no_i8.desc, &enc_no_i8.payload, &mut dec_no_i8).unwrap();
        assert_eq!(&dec_no_i8, raw_int);
    }
}

/// Verify adversarial floating-point edge cases (`-0.0` preservation vs flushing, quiet/signaling `NaN`,
/// subnormals, unaligned `K` tails, and truncated payload directory rejection).
///
/// Used by: `cargo test --test tcas_v3_codec_parity`.
/// Calls: `encode_bitlock_v3`, `decode_bitlock_v3`, `canonical_neg_zero_flush`, `parse_v3_payload_directory`.
#[test]
fn test_adversarial_edge_cases_neg_zero_qnan_subnormals_tails() {
    // 1) Signed -0.0 preservation (bitwise_strict=true) vs canonicalization (bitwise_strict=false) across floats
    for &dtype in &[
        DtypeCode::F64,
        DtypeCode::F32,
        DtypeCode::BF16,
        DtypeCode::F16,
        DtypeCode::F8E4M3,
        DtypeCode::F8E5M2,
    ] {
        let neg_zero_bytes: Vec<u8> = match dtype {
            DtypeCode::F64 => (-0.0f64).to_le_bytes().to_vec(),
            DtypeCode::F32 => (-0.0f32).to_le_bytes().to_vec(),
            DtypeCode::BF16 => 0x8000u16.to_le_bytes().to_vec(),
            DtypeCode::F16 => 0x8000u16.to_le_bytes().to_vec(),
            DtypeCode::F8E4M3 | DtypeCode::F8E5M2 => vec![0x80u8],
            _ => unreachable!(),
        };
        let n = 64usize;
        let raw: Vec<u8> = std::iter::repeat_n(neg_zero_bytes.as_slice(), n)
            .flatten()
            .copied()
            .collect();

        // strict: -0.0 bits must survive identically!
        let enc_strict = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: dtype,
                role: TensorRole::NormScaleBias1D,
                m_rows: 1,
                k_cols: n as u32,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: true,
                ..Default::default()
            },
            &raw,
        )
        .unwrap();
        let mut dec_strict = Vec::new();
        decode_bitlock_v3(&enc_strict.desc, &enc_strict.payload, &mut dec_strict).unwrap();
        assert_eq!(dec_strict, raw, "-0.0 violated in bitwise_strict for {:?}", dtype);

        // non-strict: -0.0 flushed to +0.0 (`T0 Zero`)!
        let enc_canon = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: dtype,
                role: TensorRole::LinearWeight2D,
                m_rows: 1,
                k_cols: n as u32,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: false,
                ..Default::default()
            },
            &raw,
        )
        .unwrap();
        let mut dec_canon = Vec::new();
        decode_bitlock_v3(&enc_canon.desc, &enc_canon.payload, &mut dec_canon).unwrap();
        assert!(dec_canon.iter().all(|&b| b == 0), "-0.0 failed to canonicalize to +0.0 for {:?}", dtype);
    }

    // 2) qNaN, sNaN, +Inf, -Inf, subnormals across non-multiple-of-16/64 tail shapes (`17` elems, `65` elems)
    for &n in &[1usize, 17, 65] {
        let mut f32_raw = Vec::with_capacity(n * 4);
        for i in 0..n {
            let bits: u32 = match i % 5 {
                0 => 0x7FC0_0001, // qNaN with payload
                1 => 0x7F80_0000, // +Inf
                2 => 0xFF80_0000, // -Inf
                3 => 0x0000_0005, // F32 subnormal
                _ => 0x8000_0000, // -0.0
            };
            f32_raw.extend_from_slice(&bits.to_le_bytes());
        }
        let enc = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::F32,
                role: TensorRole::GenericNd,
                m_rows: 1,
                k_cols: n as u32,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: true,
                ..Default::default()
            },
            &f32_raw,
        )
        .unwrap();
        assert!(enc.tier_stats.stored_bytes <= enc.tier_stats.native_bytes);
        let mut dec = Vec::new();
        decode_bitlock_v3(&enc.desc, &enc.payload, &mut dec).unwrap();
        assert_eq!(dec, f32_raw, "qNaN/Inf/subnormal round-trip failed for len={}", n);
    }

    // 3) Empty tensor & roofline helper check
    let enc_empty = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::F32,
            role: TensorRole::GenericNd,
            m_rows: 0,
            k_cols: 0,
            ..Default::default()
        },
        &[],
    )
    .unwrap();
    let mut dec_empty = Vec::new();
    decode_bitlock_v3(&enc_empty.desc, &enc_empty.payload, &mut dec_empty).unwrap();
    assert!(dec_empty.is_empty());

    assert!(roofline_tier_beats_native(DtypeCode::BF16, QuantTierV3::T2H64Slice1OrFp4, 36, 128, 0));
    assert!(!roofline_tier_beats_native(DtypeCode::BF16, QuantTierV3::T2H64Slice1OrFp4, 128, 128, 0));

    // 4) Reject raw zero-prefixed buffers mistaken as V3 directory, accept valid 8B T0Zero
    let fake_raw_zeros = vec![0u8; 64];
    assert!(parse_v3_payload_directory(&fake_raw_zeros).is_err());
    let valid_t0_zero: [u8; 8] = [0, 0, 0, 0, 16, 0, 0, 0];
    assert!(parse_v3_payload_directory(&valid_t0_zero).is_ok());
}

/// Verify single-plane exponent-delta `ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ` and two-plane `ExactFunnel` `ENC_SPLIT3_BF16`
/// encodings across `BF16`, `F16`, `F32`, and `F64` achieve `0`-divergence argmax and strict round-trip.
///
/// Used by: `cargo test --test tcas_v3_codec_parity`.
/// Calls: `lcg_normal_approx`, `encode_bitlock_v3`, `decode_bitlock_v3`, `decode_exp_delta_plane_a_mid_block64`,
/// `decode_exp_delta_two_plane_block64`, `matmul_f64_oracle`.
#[test]
fn test_exp_delta_single_and_two_plane_exact_funnel_and_strict_f16() {
    let m = 64usize;
    let k = 512usize; // 8 blocks/row (`RowEnvelope` = 2 B/blk -> even F16 Two-Plane is 126 B < 128 B!)
    let num_blocks = (m * k) / 64;

    // Build realistic multi-octave Gaussian weights (`std = 0.02`, matching LLM checkpoints)
    // plus adversarial lanes (`-0.0`, `+0.0`, subnormals, tiny 15-octave normals) for Single-Plane,
    // and clean normal Gaussian weights (`|w| >= 1e-4`) for Two-Plane ExactFunnel across all 4 float dtypes!
    for &dtype in &[DtypeCode::BF16, DtypeCode::F16, DtypeCode::F32, DtypeCode::F64] {
        let mut rng = 0xC0DE_C375_0000u64 ^ (dtype as u64);
        let base_scale = if dtype == DtypeCode::F16 { 1.0 } else { 0.02 };
        let floor_mag = if dtype == DtypeCode::F16 { 0.02 } else { 1.5e-4 };
        let mut vals = Vec::with_capacity(m * k);
        for idx in 0..(m * k) {
            let mut g = lcg_normal_approx(&mut rng) * base_scale;
            if g.abs() < floor_mag {
                g = if g >= 0.0 { floor_mag } else { -floor_mag };
            }
            // Inject 8..11 octave dynamic range into 1/3 of blocks so fixed Kb=1 (`e_span<=3`) fails
            // while staying in normal exponent range (`de_bits = 4` flat Two-Plane active even on F16!)
            if idx % 192 == 7 {
                g *= 0.004;
            }
            vals.push(g);
        }

        let encode_raw_vec = |src: &[f64]| -> Vec<u8> {
            match dtype {
                DtypeCode::BF16 => src
                    .iter()
                    .flat_map(|&v| f32_to_bf16_bits_rne_nan_safe(v as f32).to_le_bytes())
                    .collect(),
                DtypeCode::F16 => src
                    .iter()
                    .flat_map(|&v| f32_to_f16_bits_rne_safe(v as f32).to_le_bytes())
                    .collect(),
                DtypeCode::F32 => src.iter().flat_map(|&v| (v as f32).to_le_bytes()).collect(),
                DtypeCode::F64 => src.iter().flat_map(|&v| v.to_le_bytes()).collect(),
                _ => unreachable!(),
            }
        };

        let raw_clean = encode_raw_vec(&vals);
        let mut raw_adv = raw_clean.clone();
        // Inject `-0.0`, `+0.0`, and subnormal into block 0 & block 3 of `raw_adv`
        match dtype {
            DtypeCode::BF16 => {
                raw_adv[0..2].copy_from_slice(&0x8000u16.to_le_bytes()); // -0.0
                raw_adv[2..4].copy_from_slice(&0x0000u16.to_le_bytes()); // +0.0
                raw_adv[4..6].copy_from_slice(&0x0003u16.to_le_bytes()); // subnormal
            }
            DtypeCode::F16 => {
                raw_adv[0..2].copy_from_slice(&0x8000u16.to_le_bytes()); // -0.0
                raw_adv[2..4].copy_from_slice(&0x0000u16.to_le_bytes()); // +0.0
                raw_adv[4..6].copy_from_slice(&0x0005u16.to_le_bytes()); // subnormal
            }
            DtypeCode::F32 => {
                raw_adv[0..4].copy_from_slice(&0x8000_0000u32.to_le_bytes()); // -0.0
                raw_adv[4..8].copy_from_slice(&0x0000_0000u32.to_le_bytes()); // +0.0
                raw_adv[8..12].copy_from_slice(&0x0000_0007u32.to_le_bytes()); // subnormal
            }
            DtypeCode::F64 => {
                raw_adv[0..8].copy_from_slice(&0x8000_0000_0000_0000u64.to_le_bytes()); // -0.0
                raw_adv[8..16].copy_from_slice(&0u64.to_le_bytes()); // +0.0
                raw_adv[16..24].copy_from_slice(&9u64.to_le_bytes()); // subnormal
            }
            _ => unreachable!(),
        }

        // 1) StrictBitwise LinearWeight2D on `raw_adv`: must compress `< native_bytes` AND preserve `-0.0` & subnormals 0-bit exact!
        let enc_strict = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: dtype,
                role: TensorRole::LinearWeight2D,
                m_rows: m as u32,
                k_cols: k as u32,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: true,
                enable_exact_funnel: true, // even if caller sets true on LinearWeight2D, must NOT emit funnel!
                ..Default::default()
            },
            &raw_adv,
        )
        .unwrap();
        assert!(
            !enc_strict.passthrough_preferred && enc_strict.payload.len() < raw_adv.len(),
            "{:?} StrictBitwise multi-octave should compress < native ({} vs {})",
            dtype,
            enc_strict.payload.len(),
            raw_adv.len()
        );
        let (hdr_s, dirs_s) = parse_v3_payload_directory(&enc_strict.payload).unwrap();
        assert_eq!(hdr_s.block_size, 64);
        assert!(dirs_s.iter().any(|e| {
            matches!(
                e.encoding,
                ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ | ENC_MULTI_SLICE_INT4 | ENC_SWIZZLED_INT8
            )
        }));
        assert!(dirs_s.iter().all(|e| e.tier_id != PLANE_TIER_SIMHASH));
        assert!(dirs_s.iter().all(|e| e.tier_id != PLANE_TIER_ROW_ENVELOPE));
        assert!(dirs_s.iter().all(|e| e.tier_id != PLANE_TIER_W_SUM));
        assert_eq!(enc_strict.desc.flags & DESC_FLAG_HAS_W_SUM, 0);
        let mut dec_strict = Vec::new();
        decode_bitlock_v3(&enc_strict.desc, &enc_strict.payload, &mut dec_strict).unwrap();
        assert_eq!(dec_strict, raw_adv, "{:?} StrictBitwise 0-bit mismatch", dtype);

        // Verify PLANE_TIER_W_SUM IS emitted when DESC_FLAG_HAS_QZEROS is set
        let enc_qzeros = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: dtype,
                role: TensorRole::LinearWeight2D,
                m_rows: m as u32,
                k_cols: k as u32,
                accuracy_mode: AccuracyMode::OutputReferred,
                companion_flags: DESC_FLAG_HAS_QZEROS,
                ..Default::default()
            },
            &raw_clean,
        )
        .unwrap();
        if !enc_qzeros.passthrough_preferred {
            let (_, dirs_qz) = parse_v3_payload_directory(&enc_qzeros.payload).unwrap();
            let has_ws_plane = dirs_qz.iter().any(|e| e.tier_id == PLANE_TIER_W_SUM);
            assert_eq!(
                has_ws_plane,
                (enc_qzeros.desc.flags & DESC_FLAG_HAS_W_SUM) != 0,
                "{:?} DESC_FLAG_HAS_W_SUM must match PLANE_TIER_W_SUM directory presence",
                dtype
            );
            if matches!(dtype, DtypeCode::BF16 | DtypeCode::F32 | DtypeCode::F64) {
                assert!(
                    has_ws_plane,
                    "{:?} expected PLANE_TIER_W_SUM when DESC_FLAG_HAS_QZEROS is set",
                    dtype
                );
            }
        }

        // 2) OutputReferredBH7 EmbedOrTiedLmHead Two-Plane ExactFunnel (`ENC_SPLIT3_BF16 = 18`):
        let enc_funnel = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: dtype,
                role: TensorRole::EmbedOrTiedLmHead,
                m_rows: m as u32,
                k_cols: k as u32,
                accuracy_mode: AccuracyMode::OutputReferred,
                enable_exact_funnel: true,
                tied_embed_lm_head: true,
                ..Default::default()
            },
            &raw_clean,
        )
        .unwrap();
        assert!(
            !enc_funnel.passthrough_preferred && enc_funnel.payload.len() < raw_clean.len(),
            "{:?} EmbedOrTiedLmHead Two-Plane should compress < native ({} vs {})",
            dtype,
            enc_funnel.payload.len(),
            raw_clean.len()
        );
        assert!(
            enc_funnel.plane_a_bytes_est < enc_funnel.payload.len() as u64,
            "{:?} Plane-A VRAM footprint ({}) must be strictly smaller than total stored bytes ({})",
            dtype,
            enc_funnel.plane_a_bytes_est,
            enc_funnel.payload.len()
        );

        let (_hdr_f, dirs_f) = parse_v3_payload_directory(&enc_funnel.payload).unwrap();
        assert!(dirs_f.iter().all(|e| e.tier_id != PLANE_TIER_SIMHASH));
        let pa_e = dirs_f
            .iter()
            .find(|e| e.encoding == ENC_SPLIT3_BF16 && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0)
            .expect("missing Plane-A ENC_SPLIT3_BF16");
        let pb_e = dirs_f
            .iter()
            .find(|e| e.encoding == ENC_SPLIT3_BF16 && (e.plane_flags & PLANE_FLAG_PLANE_B) != 0)
            .expect("missing Plane-B ENC_SPLIT3_BF16");
        assert_ne!(pb_e.plane_flags & PLANE_FLAG_NATIVE_REMAINDER, 0);
        assert_eq!(pa_e.elem_dtype, dtype as u8);
        assert_eq!(pb_e.elem_dtype, dtype as u8);
        let env_e = dirs_f
            .iter()
            .find(|e| e.tier_id == PLANE_TIER_ROW_ENVELOPE)
            .expect("missing PLANE_TIER_ROW_ENVELOPE");
        assert_eq!(env_e.byte_len_u32 as usize, m * 16);

        // Full 0-bit exact decode check
        let mut dec_funnel = Vec::new();
        decode_bitlock_v3(&enc_funnel.desc, &enc_funnel.payload, &mut dec_funnel).unwrap();
        assert_eq!(dec_funnel, raw_clean, "{:?} Two-Plane 0-bit mismatch", dtype);

        // Simulate ExactFunnel Pass-1 (`Plane-A` midpoint) + Pass-2 Cauchy-Schwarz + Pass-3 (`Plane-A | Plane-B`)
        // when both Plane-A and Plane-B are flat unindexed `[0..num_blocks]`!
        if (pa_e.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0
            && (pb_e.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0
        {
            let pa_slice = v3_plane_slice(&enc_funnel.payload, pa_e).unwrap();
            let pb_slice = v3_plane_slice(&enc_funnel.payload, pb_e).unwrap();
            let env_slice = v3_plane_slice(&enc_funnel.payload, env_e).unwrap();
            let sa = pa_slice.len() / num_blocks;
            let sb = pb_slice.len() / num_blocks;

            let mut w_a_mid_mat = vec![0.0f64; m * k];
            let mut w_exact_or_mat = Vec::with_capacity(raw_clean.len());
            for blk_id in 0..num_blocks {
                let body_a = &pa_slice[blk_id * sa..(blk_id + 1) * sa];
                let body_b = &pb_slice[blk_id * sb..(blk_id + 1) * sb];
                let mid_blk = decode_exp_delta_plane_a_mid_block64(dtype, body_a).unwrap();
                w_a_mid_mat[blk_id * 64..(blk_id + 1) * 64].copy_from_slice(&mid_blk);
                let raw_or = decode_exp_delta_two_plane_block64(dtype, body_a, body_b).unwrap();
                for &r in &raw_or {
                    match dtype.elem_byte_width() {
                        2 => w_exact_or_mat.extend_from_slice(&(r as u16).to_le_bytes()),
                        4 => w_exact_or_mat.extend_from_slice(&(r as u32).to_le_bytes()),
                        8 => w_exact_or_mat.extend_from_slice(&r.to_le_bytes()),
                        _ => unreachable!(),
                    }
                }
            }
            assert_eq!(w_exact_or_mat, raw_clean);
            let w_true = decode_elements_to_f64(dtype, &raw_clean);

            // Verify upward-rounded `res_sq_ceil_f32` strictly bounds `||W_r - W_{A,mid,r}||_2` on every row
            let mut res_rad = vec![0.0f64; m];
            for r in 0..m {
                let mut d_sq = 0.0f64;
                for c in 0..k {
                    let d = w_true[r * k + c] - w_a_mid_mat[r * k + c];
                    d_sq += d * d;
                }
                let res_sq_f32 = f32::from_bits(u32::from_le_bytes(
                    env_slice[r * 16 + 12..r * 16 + 16].try_into().unwrap(),
                ));
                res_rad[r] = (res_sq_f32 as f64).sqrt();
                assert!(
                    res_rad[r] >= d_sq.sqrt(),
                    "{:?} RowEnvelope res_sq_ceil_f32 failed to upper-bound row {} residual: {} < {}",
                    dtype,
                    r,
                    res_rad[r],
                    d_sq.sqrt()
                );
            }

            // Run 8 query vectors with realistic peaked winner rows: verify 0 false negatives & pruning!
            let mut total_survivors = 0usize;
            for q in 0..8 {
                let target_row = (q * 9 + 3) % m;
                let mut x_q = vec![0.0f64; k];
                let mut x_sq = 0.0f64;
                for c in 0..k {
                    let xv = w_true[target_row * k + c] * 4.0 + lcg_normal_approx(&mut rng) * 0.005;
                    x_q[c] = xv;
                    x_sq += xv * xv;
                }
                let x_norm = x_sq.sqrt();
                let y_true = matmul_f64_oracle(&x_q, &w_true, 1, m, k);
                let y_mid = matmul_f64_oracle(&x_q, &w_a_mid_mat, 1, m, k);

                let true_winner = y_true
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0;

                // ExactFunnel lower-bound threshold: max_r (y_mid[r] - err_bound[r])
                let mut best_lb = f64::NEG_INFINITY;
                for r in 0..m {
                    let lb = y_mid[r] - res_rad[r] * x_norm;
                    if lb > best_lb {
                        best_lb = lb;
                    }
                }
                let survivors: Vec<usize> = (0..m)
                    .filter(|&r| y_mid[r] + res_rad[r] * x_norm >= best_lb)
                    .collect();
                total_survivors += survivors.len();
                assert!(
                    survivors.contains(&true_winner),
                    "{:?} ExactFunnel false negative on query {}! true_winner={} not in {:?}",
                    dtype,
                    q,
                    true_winner,
                    survivors
                );
            }
            assert!(
                total_survivors < 8 * m / 2,
                "{:?} ExactFunnel expected strong row pruning, got {}/{} survivors",
                dtype,
                total_survivors,
                8 * m
            );
        }
    }
}

/// Verify integer-only `< 16`-bit tier invariants (`0` sub-16-bit float re-encodings), lossless `FP8 -> INT8`
/// block lifting, and direct rotated-domain `H_64` storage (`0` inverse weight rotation on disk).
///
/// Used by: `cargo test --test tcas_v3_codec_parity`.
/// Calls: `f32_to_e4m3fn_signed_byte_rne`, `f32_to_e5m2_signed_byte_rne`, `encode_bitlock_v3`,
/// `parse_v3_payload_directory`, `decode_bitlock_v3`.
#[test]
fn test_434_integer_only_tiers_fp8_to_int8_and_rotated_h64_domain() {
    // 1) F8E4M3 / F8E5M2 lossless -> exact INT8 (shifted/unshifted ENC_COMPACT_DELTA_INT8 & ENC_INT8_SCALED)
    for &dtype in &[DtypeCode::F8E4M3, DtypeCode::F8E5M2] {
        let m = 16usize;
        let k = 256usize;
        let mut raw = Vec::with_capacity(m * k);
        for r in 0..m {
            for c in 0..k {
                let block_idx = (r * k + c) / 64;
                // Block pattern: low positive shifted integers + symmetric narrow integers + sparse zero-heavy
                let val = match block_idx % 3 {
                    0 => {
                        // Positive integers in [4, 24] * 2^-4 (shifted base_i8 > 0 or narrow span -> ENC_COMPACT_DELTA_INT8)
                        ((c % 16) + 4) as f32 * 0.0625
                    }
                    1 => {
                        // Negative/shifted integers in [-30, -10] * 2^-3 -> shifted ENC_COMPACT_DELTA_INT8 (0x80 bit!)
                        -(((c % 16) + 10) as f32) * 0.125
                    }
                    _ => {
                        // Symmetric integers in [-20, 20] * 2^-2 -> zero-delta or compact int8
                        ((c as i32 % 15) - 7) as f32 * 0.25
                    }
                };
                let b = if dtype == DtypeCode::F8E4M3 {
                    f32_to_e4m3fn_signed_byte_rne(val)
                } else {
                    f32_to_e5m2_signed_byte_rne(val)
                };
                raw.push(b);
            }
        }

        let spec = BitLockV3EncodeSpec {
            native_dtype: dtype,
            role: TensorRole::LinearWeight2D,
            m_rows: m as u32,
            k_cols: k as u32,
            accuracy_mode: AccuracyMode::OutputReferred,
            ..Default::default()
        };
        let enc = encode_bitlock_v3(&spec, &raw).expect("encode fp8 lossless");
        assert!(
            enc.payload.len() <= raw.len(),
            "{:?} payload {} > native {}",
            dtype,
            enc.payload.len(),
            raw.len()
        );
        let (_, entries) = parse_v3_payload_directory(&enc.payload).expect("valid v3 dir");
        assert!(
            entries.iter().any(|e| {
                matches!(
                    e.encoding,
                    ENC_COMPACT_DELTA_INT8
                        | ENC_INT8_SCALED
                        | ENC_MULTI_SLICE_INT4
                        | ENC_SWIZZLED_INT8
                )
            }),
            "{:?} expected INT8/INT4 swizzled or block encoding for lossless FP8, got {:?}",
            dtype,
            entries.iter().map(|e| e.encoding).collect::<Vec<_>>()
        );
        for e in &entries {
            assert_ne!(e.encoding, ENC_E2M1_PAIR_SPLIT);
            assert_ne!(e.encoding, ENC_FP8_CAST);
            assert_ne!(e.encoding, ENC_NF4_LUT_Q16);
        }

        let mut decoded = Vec::new();
        decode_bitlock_v3(&enc.desc, &enc.payload, &mut decoded).expect("decode fp8");
        assert_eq!(decoded, raw, "{:?} FP8 -> INT8 lossless roundtrip mismatch", dtype);

        // Disabled INT8 must block ENC_COMPACT_DELTA_INT8 & ENC_INT8_SCALED cleanly
        let spec_no_i8 = BitLockV3EncodeSpec {
            disabled_dtypes: DisabledDtypesMask(DisabledDtypesMask::INT8),
            ..spec
        };
        let enc_no_i8 = encode_bitlock_v3(&spec_no_i8, &raw).expect("encode fp8 no int8");
        let (_, entries_no_i8) = parse_v3_payload_directory(&enc_no_i8.payload).unwrap();
        for e in &entries_no_i8 {
            assert_ne!(e.encoding, ENC_COMPACT_DELTA_INT8);
            assert_ne!(e.encoding, ENC_INT8_SCALED);
            assert_ne!(e.encoding, ENC_SWIZZLED_INT8);
            assert_ne!(e.encoding, ENC_E2M1_PAIR_SPLIT);
            assert_ne!(e.encoding, ENC_FP8_CAST);
        }
        let mut decoded_no_i8 = Vec::new();
        decode_bitlock_v3(&enc_no_i8.desc, &enc_no_i8.payload, &mut decoded_no_i8).unwrap();
        assert_eq!(decoded_no_i8, raw);
    }

    // 2) BF16 / F16 / F32: zero sub-16-bit float re-encodings ever emitted
    for &dtype in &[DtypeCode::BF16, DtypeCode::F16, DtypeCode::F32] {
        let mut st = 0x4340_0001u64;
        let m = 16usize;
        let k = 128usize;
        let mut raw = Vec::new();
        for _ in 0..(m * k) {
            let val = (lcg_normal_approx(&mut st) * 0.25) as f32;
            match dtype {
                DtypeCode::BF16 => raw.extend_from_slice(&f32_to_bf16_bits_rne_nan_safe(val).to_le_bytes()),
                DtypeCode::F16 => raw.extend_from_slice(&f32_to_f16_bits_rne_safe(val).to_le_bytes()),
                DtypeCode::F32 => raw.extend_from_slice(&val.to_le_bytes()),
                _ => unreachable!(),
            }
        }
        let spec = BitLockV3EncodeSpec {
            native_dtype: dtype,
            role: TensorRole::LinearWeight2D,
            m_rows: m as u32,
            k_cols: k as u32,
            accuracy_mode: AccuracyMode::OutputReferred,
            ..Default::default()
        };
        let enc = encode_bitlock_v3(&spec, &raw).unwrap();
        let (_, entries) = parse_v3_payload_directory(&enc.payload).unwrap();
        for e in &entries {
            assert_ne!(e.encoding, ENC_E2M1_PAIR_SPLIT);
            assert_ne!(e.encoding, ENC_FP8_CAST);
            assert_ne!(e.encoding, ENC_NF4_LUT_Q16);
        }
    }

    // 3) Rotated-domain H_64 exactness: construct BF16 block whose natural span exceeds INT8 [-127, 127]
    // (`sum = 20*7 + 1 = 141 > 127`, step 1/8 bit-exact in BF16) while its H_64 transform fits
    // cleanly in [-7, +7] INT4 (`ENC_H64_SLICE1_INT4` + `PLANE_FLAG_H64`) with 0-bit roundtrip.
    {
        let m = 16usize;
        let k = 128usize;
        let seed = 0x1234_5678_9ABC_DEF0u64;
        let mut w_bf16 = Vec::with_capacity(m * k * 2);
        for _r in 0..m {
            for blk in 0..2 {
                let signs = block64_rademacher_signs(seed, blk as u64);
                let mut h_in = [0.0f64; 64];
                for j in 0..20 {
                    h_in[j] = 7.0;
                }
                h_in[20] = 1.0;
                let w_blk = inverse_h64_block_exact(&h_in, signs);
                for &v in &w_blk {
                    w_bf16.extend_from_slice(&f32_to_bf16_bits_rne_nan_safe(v as f32).to_le_bytes());
                }
            }
        }
        let spec_h64 = BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            role: TensorRole::LinearWeight2D,
            m_rows: m as u32,
            k_cols: k as u32,
            accuracy_mode: AccuracyMode::OutputReferred,
            transform_kind: Some(TransformKind::Wht64Dyadic),
            sign_seed_u64: seed,
            ..Default::default()
        };
        let enc_h64 = encode_bitlock_v3(&spec_h64, &w_bf16).unwrap();
        let (_, entries_h64) = parse_v3_payload_directory(&enc_h64.payload).unwrap();
        assert!(
            entries_h64.iter().any(|e| {
                (e.plane_flags & PLANE_FLAG_H64) != 0
                    && matches!(e.encoding, ENC_H64_SLICE1_INT4 | ENC_MULTI_SLICE_INT4)
            }),
            "expected H64 INT4 plane with PLANE_FLAG_H64, got {:?}",
            entries_h64.iter().map(|e| (e.encoding, e.plane_flags)).collect::<Vec<_>>()
        );
        let mut dec_h64 = Vec::new();
        decode_bitlock_v3(&enc_h64.desc, &enc_h64.payload, &mut dec_h64).unwrap();
        assert_eq!(dec_h64, w_bf16);
    }
}

/// Verify Phase 3B.1 offline pre-sliced Matrix-Core tiles (`subfmt 20` `BF16`/`F16`, `subfmt 21`
/// `1,552`-byte `BF16`, `subfmt 15` `F32`), `TILE_SCALE_EXP8_16`, all `10` `--disable-*` flags,
/// and lossless native preservation of unaligned `(M, N, K)` tails.
///
/// Used by: `cargo test --test tcas_v3_codec_parity`.
/// Calls: `encode_bitlock_v3`, `decode_bitlock_v3`, `parse_v3_payload_directory`,
/// `parse_swizzled_tile_plane_header`, `decode_swizzled_tile_rows_f64`, `matmul_f64_oracle`.
#[test]
fn test_phase3b1_subfmt_20_21_15_direct_load_and_disable_flags() {
    assert_eq!(tile_scale_stride_bytes(TILE_SCALE_EXP8_16), 16);

    // 1) `subfmt 20` on 8-octave `BF16` (`[64, 128]`), including an all-zero row (`e_top == 0`),
    //    negative zero under `StrictBitwise`, and exact 2-of-4 fine-octave `u_lo4` lanes (`de = 6`).
    let m20 = 64usize;
    let k20 = 128usize;
    let mut bf16_8oct = Vec::with_capacity(m20 * k20 * 2);
    for r in 0..m20 {
        for c in 0..k20 {
            let bits: u16 = if r == 3 {
                if c == 5 { 0x8000 } else { 0x0000 }
            } else if r == 7 && (16..20).contains(&c) {
                // 2 fine-octave (`de = 6`) values in one 4-lane quad (`l = 0, 2`) -> exact 2-of-4 `sp4`
                let l = c - 16;
                if l == 0 || l == 2 {
                    let sign = (((l >> 1) & 1) as u16) << 15;
                    let exp = (125 - 6) as u16;
                    let mant = (19 + l * 23) as u16; // odd mantissa => `u_lo4 != 0` at `de = 6`
                    sign | (exp << 7) | mant
                } else {
                    f32_to_bf16_bits_rne_nan_safe(0.25)
                }
            } else {
                let de = ((r * 5 + c * 3) % 8) as i32; // `0..=7` octaves (`8`-octave window)
                let sign = if ((r + c) & 1) == 0 { 1.0f32 } else { -1.0f32 };
                // Ensure `de >= 4` occurs at most twice per 4-lane quad on regular rows
                let eff_de = if (c & 3) >= 2 && de >= 4 { de - 4 } else { de };
                let mant = 1.0f32 + (((r * 17 + c * 13) % 127) as f32) / 128.0f32;
                let v = sign * mant * 2.0f32.powi(-2 - eff_de);
                f32_to_bf16_bits_rne_nan_safe(v)
            };
            bf16_8oct.extend_from_slice(&bits.to_le_bytes());
        }
    }

    for &(strict, mode) in &[
        (true, AccuracyMode::StrictBitwise),
        (false, AccuracyMode::OutputReferred),
    ] {
        let enc20 = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                role: TensorRole::LinearWeight2D,
                m_rows: m20 as u32,
                k_cols: k20 as u32,
                accuracy_mode: mode,
                bitwise_strict: strict,
                ..Default::default()
            },
            &bf16_8oct,
        )
        .unwrap();
        assert!(!enc20.passthrough_preferred);
        assert!(enc20.payload.len() < bf16_8oct.len());
        let (_, entries20) = parse_v3_payload_directory(&enc20.payload).unwrap();
        let swiz_e20 = entries20
            .iter()
            .find(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
            .expect("expected swizzled plane for 8-octave BF16");
        let pslice20 = v3_plane_slice(&enc20.payload, swiz_e20).unwrap();
        let shdr20 = parse_swizzled_tile_plane_header(pslice20).unwrap();
        assert_eq!(shdr20.subfmt, TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4);
        assert_eq!(shdr20.scale_fmt, TILE_SCALE_EXP8_16);
        assert_eq!(shdr20.weight_slice_count, 7);
        assert_eq!(shdr20.aux_stride_64, 2);
        let rows0 = decode_swizzled_tile_rows_f64(
            pslice20,
            &shdr20,
            0,
            DtypeCode::BF16,
            DtypeCode::I4,
        )
        .unwrap();
        assert!(rows0[3].iter().all(|&v| v == 0.0));

        let mut dec20 = Vec::new();
        decode_bitlock_v3(&enc20.desc, &enc20.payload, &mut dec20).unwrap();
        if strict {
            assert_eq!(dec20, bf16_8oct);
        } else {
            let mut flushed = bf16_8oct.clone();
            canonical_neg_zero_flush(DtypeCode::BF16, &mut flushed);
            assert_eq!(dec20, flushed);
        }

        // Verify f64 matmul oracle matches 0-ULP
        let w_f64 = decode_elements_to_f64(DtypeCode::BF16, &dec20);
        let x_f64: Vec<f64> = (0..(4 * k20)).map(|i| ((i % 13) as f64 - 6.0) * 0.125).collect();
        let y_ref = matmul_f64_oracle(&w_f64, &x_f64, m20, 4, k20);
        let w_orig_f64 = decode_elements_to_f64(DtypeCode::BF16, &bf16_8oct);
        let y_orig = matmul_f64_oracle(&w_orig_f64, &x_f64, m20, 4, k20);
        assert_eq!(y_ref, y_orig);
    }

    // Disabling dense-int4 or sparse-int4 on 8-octave BF16 routes cleanly to `Preliminary #1` (`subfmt 22`, `1,424 B/tile`).
    for mask in [
        DisabledDtypesMask(DisabledDtypesMask::DENSE_INT4),
        DisabledDtypesMask(DisabledDtypesMask::SPARSE_INT4),
    ] {
        let enc_fb = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                role: TensorRole::LinearWeight2D,
                m_rows: m20 as u32,
                k_cols: k20 as u32,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: true,
                disabled_dtypes: mask,
                ..Default::default()
            },
            &bf16_8oct,
        )
        .unwrap();
        let (_, ents) = parse_v3_payload_directory(&enc_fb.payload).unwrap();
        let se = ents
            .iter()
            .find(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
            .expect("expected subfmt 22 Preliminary #1 plane");
        let sh = parse_swizzled_tile_plane_header(v3_plane_slice(&enc_fb.payload, se).unwrap()).unwrap();
        assert_eq!(sh.subfmt, TILE_SUBFMT_BF16_8OCT_11BIT);
        assert_eq!(sh.scale_fmt, TILE_SCALE_EXP8_16);
        assert_eq!(sh.weight_slice_count, 5);
        assert_eq!(sh.aux_stride_64, 2);
        let mut dec_fb = Vec::new();
        decode_bitlock_v3(&enc_fb.desc, &enc_fb.payload, &mut dec_fb).unwrap();
        assert_eq!(dec_fb, bf16_8oct);
    }

    // 2) `subfmt 20` on 5-octave `F16` (`[32, 128]`) where >= 3 lanes per quad carry `u_mid4 != 0`
    //    (so `subfmt 11` `2-of-4 lo8` cannot hold all 4 lanes, while `u_lo4` has <= 2 active lanes -> `subfmt 20`!).
    let mut f16_5oct = Vec::with_capacity(m20 * k20 * 2);
    for r in 0..m20 {
        for c in 0..k20 {
            let de = ((c & 3) + 1).min(4) as u16; // `de in {1, 2, 3, 4}` -> `u_lo4 != 0` only when `de >= 2` & low mantissa bits != 0
            let exp = 15u16 - de;
            // Clear low bits on `c & 3 >= 2` so `u_lo4 == 0` on 2 of the 4 quad lanes while `u_mid4 != 0` on all 4!
            let mant: u16 = if (c & 3) < 2 {
                0x2B5 ^ (((r * 7 + c) as u16) & 0x3FF)
            } else {
                (0x2B0 ^ (((r * 5 + c) as u16) & 0x3F0)) & 0x3F0
            };
            let sign = (((r + c) & 1) as u16) << 15;
            let bits = sign | (exp << 10) | (mant & 0x3FF);
            f16_5oct.extend_from_slice(&bits.to_le_bytes());
        }
    }
    let enc_f16_20 = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::F16,
            role: TensorRole::LinearWeight2D,
            m_rows: m20 as u32,
            k_cols: k20 as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        },
        &f16_5oct,
    )
    .unwrap();
    let (_, ents_f16) = parse_v3_payload_directory(&enc_f16_20.payload).unwrap();
    let se_f16 = ents_f16
        .iter()
        .find(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
        .expect("expected F16 subfmt 20 swizzled plane");
    let sh_f16 = parse_swizzled_tile_plane_header(v3_plane_slice(&enc_f16_20.payload, se_f16).unwrap()).unwrap();
    assert_eq!(sh_f16.subfmt, TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4);
    let mut dec_f16_20 = Vec::new();
    decode_bitlock_v3(&enc_f16_20.desc, &enc_f16_20.payload, &mut dec_f16_20).unwrap();
    assert_eq!(dec_f16_20, f16_5oct);

    // 3) `subfmt 21` (`1,552 B/tile`) on 14-octave `BF16` (`0 <= e_top - exp <= 14` + `e_top == 0` zero row + 1 CSR escape).
    let mut bf16_15oct = Vec::with_capacity(m20 * k20 * 2);
    for r in 0..m20 {
        for c in 0..k20 {
            let bits: u16 = if r == 2 {
                0x0000
            } else if r == 5 && c == 9 {
                // 20-octave tiny outlier -> exact CSR escape
                f32_to_bf16_bits_rne_nan_safe(2.0f32.powi(-24))
            } else {
                let de = ((r * 3 + c * 5) % 15) as i32; // `0..=14` octaves
                let sgn = if ((r * 11 + c) & 1) == 0 { 1.0f32 } else { -1.0f32 };
                let mant = 1.0f32 + (((r * 29 + c * 7) % 127) as f32) / 128.0f32;
                f32_to_bf16_bits_rne_nan_safe(sgn * mant * 2.0f32.powi(-1 - de))
            };
            bf16_15oct.extend_from_slice(&bits.to_le_bytes());
        }
    }
    let enc21 = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            role: TensorRole::LinearWeight2D,
            m_rows: m20 as u32,
            k_cols: k20 as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        },
        &bf16_15oct,
    )
    .unwrap();
    let (_, ents21) = parse_v3_payload_directory(&enc21.payload).unwrap();
    let se21 = ents21
        .iter()
        .find(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
        .expect("expected BF16 subfmt 21 plane");
    let sh21 = parse_swizzled_tile_plane_header(v3_plane_slice(&enc21.payload, se21).unwrap()).unwrap();
    assert_eq!(sh21.subfmt, TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4);
    assert_eq!(sh21.scale_fmt, TILE_SCALE_EXP8_16);
    assert_eq!(sh21.weight_slice_count, 6);
    let mut dec21 = Vec::new();
    decode_bitlock_v3(&enc21.desc, &enc21.payload, &mut dec21).unwrap();
    assert_eq!(dec21, bf16_15oct);

    // 4) `subfmt 15` (`32`-bit float 4-octave direct-load `28`-bit split-4) on `[32, 128]` `F32`.
    let mut f32_4oct = Vec::with_capacity(m20 * k20 * 4);
    for r in 0..m20 {
        for c in 0..k20 {
            let de = ((r + c * 3) % 4) as u32; // `0..=3` octaves (`4`-octave window, full 23-bit mantissa)
            let exp = (126 - de) & 0xFF;
            let mant = ((r as u32).wrapping_mul(0x13_579B) ^ (c as u32).wrapping_mul(0x24_68AC) ^ 0x55_AA55)
                & 0x7F_FFFF;
            let sign = (((r + c) & 1) as u32) << 31;
            let bits = sign | (exp << 23) | mant;
            f32_4oct.extend_from_slice(&bits.to_le_bytes());
        }
    }
    let enc15 = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::F32,
            role: TensorRole::LinearWeight2D,
            m_rows: m20 as u32,
            k_cols: k20 as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        },
        &f32_4oct,
    )
    .unwrap();
    let (_, ents15) = parse_v3_payload_directory(&enc15.payload).unwrap();
    let se15 = ents15
        .iter()
        .find(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
        .expect("expected F32 subfmt 15 plane");
    let sh15 = parse_swizzled_tile_plane_header(v3_plane_slice(&enc15.payload, se15).unwrap()).unwrap();
    assert_eq!(sh15.subfmt, TILE_SUBFMT_SPLIT4_28B_INT8_INT4);
    assert_eq!(sh15.weight_slice_count, 14);
    let mut dec15 = Vec::new();
    decode_bitlock_v3(&enc15.desc, &enc15.payload, &mut dec15).unwrap();
    assert_eq!(dec15, f32_4oct);

    // 5) All `10` `--disable-*` flags & unaligned `(M, K)` tails (`[19, 128]`, `[16, 70]`, `[17, 37]`).
    let all_10_flags = [
        DisabledDtypesMask::FP4,
        DisabledDtypesMask::SPARSE_INT4,
        DisabledDtypesMask::DENSE_INT4,
        DisabledDtypesMask::INT4,
        DisabledDtypesMask::FP8,
        DisabledDtypesMask::INT8,
        DisabledDtypesMask::FP16,
        DisabledDtypesMask::BF16,
        DisabledDtypesMask::FP32,
        DisabledDtypesMask::F64,
    ];
    for &flag in &all_10_flags {
        let enc_m = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                role: TensorRole::LinearWeight2D,
                m_rows: m20 as u32,
                k_cols: k20 as u32,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: true,
                disabled_dtypes: DisabledDtypesMask(flag),
                ..Default::default()
            },
            &bf16_8oct,
        )
        .unwrap();
        assert!(enc_m.payload.len() <= bf16_8oct.len() + 64);
        let mut dec_m = Vec::new();
        decode_bitlock_v3(&enc_m.desc, &enc_m.payload, &mut dec_m).unwrap();
        assert_eq!(dec_m, bf16_8oct);
    }

    for &(um, uk) in &[(19usize, 128usize), (16usize, 70usize), (17usize, 37usize)] {
        let raw_unaligned = build_structured_tensor(DtypeCode::BF16, um, uk, false, 0xBEEF_1234);
        for mode in [AccuracyMode::StrictBitwise, AccuracyMode::OutputReferred] {
            let enc_u = encode_bitlock_v3(
                &BitLockV3EncodeSpec {
                    native_dtype: DtypeCode::BF16,
                    role: TensorRole::LinearWeight2D,
                    m_rows: um as u32,
                    k_cols: uk as u32,
                    accuracy_mode: mode,
                    bitwise_strict: mode == AccuracyMode::StrictBitwise,
                    transform_kind: if uk % 64 == 0 {
                        Some(TransformKind::Wht64Dyadic)
                    } else {
                        None
                    },
                    sign_seed_u64: 0xCAFE_BABE_1122_3344,
                    ..Default::default()
                },
                &raw_unaligned,
            )
            .unwrap();
            let mut dec_u = Vec::new();
            decode_bitlock_v3(&enc_u.desc, &enc_u.payload, &mut dec_u).unwrap();
            assert_eq!(dec_u.len(), raw_unaligned.len());
            let mut exp_full = raw_unaligned.clone();
            if mode != AccuracyMode::StrictBitwise {
                canonical_neg_zero_flush(DtypeCode::BF16, &mut exp_full);
            }
            assert_eq!(dec_u, exp_full);
        }
    }
}

/// Verify Phase 3B.2 pure-integer `forward_k16_block_exact` (`K_16 = (1/4) * (C_4 x C_4)` on
/// `K % 64 != 0, K % 16 == 0`), untied `embed_tokens` direct `O(1)` layout (`0` funnel sidebands),
/// lossless `MoeRouterGate` integer Matrix-Core encoding, and strict rejection of lossy accuracy modes.
#[test]
fn test_phase3b1_k16_exact_transform_untied_o1_embed_and_near_lossless_modes() {
    // 1) `AccuracyMode` lossless-only invariants (`0` = `strict`, `1` = `bh7`/`compact`; `>= 2` rejected).
    for &(code, canon) in &[(0u8, "strict"), (1u8, "bh7")] {
        let m = AccuracyMode::from_u8(code).unwrap();
        assert_eq!(m.as_str(), canon);
        assert!(m.is_lossless());
        assert_eq!(AccuracyMode::parse_str(canon).unwrap(), m);
    }
    assert!(AccuracyMode::parse_str("compact").unwrap() == AccuracyMode::OutputReferred);
    assert!(AccuracyMode::from_u8(2).is_none() && AccuracyMode::from_u8(3).is_none());
    for rejected in ["h64-dual-int4", "h64-sparse-fine", "lossy", "unknown"] {
        assert!(AccuracyMode::parse_str(rejected).is_err());
    }
    assert_eq!(
        tolerance_for_block_tier_mode(
            AccuracyMode::OutputReferred,
            DtypeCode::BF16,
            1.0,
            10.0,
            QuantTierV3::T4H64DualInt4Or8Bit,
        ),
        0.0
    );

    // 2) Pure-integer `forward_k16_block_exact` vs `kronecker16_c4xc4_forward_f64` + `Stage B1` `K_16` (`K = 48`).
    let seed16 = 0x5152_5354_5556_5758u64;
    let mk16 = 16usize;
    let kk16 = 48usize; // `48 % 64 != 0 && 48 % 16 == 0`
    let mut k16_bf16 = Vec::with_capacity(mk16 * kk16 * 2);
    for _r in 0..mk16 {
        for cb in 0..(kk16 / 16) {
            let sbits = block16_rademacher_signs(seed16, cb as u64);
            let mut rot = [0.0f64; 16];
            // Pick rotated coordinates `4.0 * [15, ±14, ...]` whose inverse `K_16` (`1/4 * sum`) is dyadically
            // exact in BF16 (`[±225.0, ±1.0, ...]`) yet exceeds natural `INT8` (`225 > 127` with odd unit step `1.0`)!
            for j in 0..16 {
                let c_sign = if (((j / 4 == 3) as u8) ^ ((j % 4 == 3) as u8)) != 0 {
                    -1.0
                } else {
                    1.0
                };
                rot[j] = if j == 0 { c_sign * 56.0 + 4.0 } else { c_sign * 56.0 };
            }
            let nat = inverse_k16_block_exact(&rot, sbits);
            let mut raw16 = [0u64; 16];
            let mut vals16 = [0.0f64; 16];
            for j in 0..16 {
                let b = f32_to_bf16_bits_rne_nan_safe(nat[j] as f32);
                raw16[j] = b as u64;
                vals16[j] = f32::from_bits((b as u32) << 16) as f64;
                k16_bf16.extend_from_slice(&b.to_le_bytes());
            }
            let fwd_int = forward_k16_block_exact(DtypeCode::BF16, &raw16, &vals16, sbits);
            let mut signed = vals16;
            for j in 0..16 {
                if ((sbits >> j) & 1) != 0 {
                    signed[j] = -signed[j];
                }
            }
            kronecker16_c4xc4_forward_f64(&mut signed);
            for j in 0..16 {
                assert_eq!(fwd_int[j], signed[j]);
                assert_eq!(fwd_int[j], rot[j]);
            }
        }
    }
    let enc_k16 = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            role: TensorRole::LinearWeight2D,
            m_rows: mk16 as u32,
            k_cols: kk16 as u32,
            accuracy_mode: AccuracyMode::OutputReferred,
            transform_kind: Some(TransformKind::Kronecker16C4xC4),
            sign_seed_u64: seed16,
            ..Default::default()
        },
        &k16_bf16,
    )
    .unwrap();
    assert_eq!(enc_k16.desc.transform_kind, TransformKind::Kronecker16C4xC4 as u8);
    let (_, ents_k16) = parse_v3_payload_directory(&enc_k16.payload).unwrap();
    assert!(ents_k16.iter().any(|e| (e.plane_flags & PLANE_FLAG_H64) != 0));
    let mut dec_k16 = Vec::new();
    decode_bitlock_v3(&enc_k16.desc, &enc_k16.payload, &mut dec_k16).unwrap();
    assert_eq!(dec_k16, k16_bf16);

    // 3) Untied `embed_tokens` (`enable_exact_funnel = false`) -> direct `O(1)` single-plane layout (`0` sidebands).
    let ve = 64usize;
    let ke = 128usize;
    let mut emb_raw = Vec::with_capacity(ve * ke * 2);
    for r in 0..ve {
        for c in 0..ke {
            let de = ((r * 3 + c * 5) % 6) as i32;
            let sgn = if ((r + c) & 1) == 0 { 1.0f32 } else { -1.0f32 };
            let v = sgn * (1.0 + ((c % 63) as f32) / 64.0) * 2.0f32.powi(-3 - de);
            emb_raw.extend_from_slice(&f32_to_bf16_bits_rne_nan_safe(v).to_le_bytes());
        }
    }
    let enc_untied = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            role: TensorRole::EmbedOrTiedLmHead,
            m_rows: ve as u32,
            k_cols: ke as u32,
            accuracy_mode: AccuracyMode::OutputReferred,
            enable_exact_funnel: false,
            tied_embed_lm_head: false,
            ..Default::default()
        },
        &emb_raw,
    )
    .unwrap();
    assert!(!enc_untied.passthrough_preferred);
    assert!(enc_untied.payload.len() < emb_raw.len());
    assert_eq!(enc_untied.desc.flags & DESC_FLAG_HAS_SIMHASH_FUNNEL, 0);
    let (_, ents_untied) = parse_v3_payload_directory(&enc_untied.payload).unwrap();
    for e in &ents_untied {
        assert_ne!(e.tier_id, PLANE_TIER_ROW_ENVELOPE);
        assert_eq!(e.plane_flags & PLANE_FLAG_PLANE_B, 0);
        assert_eq!(e.encoding, ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ);
    }
    let mut dec_untied = Vec::new();
    decode_bitlock_v3(&enc_untied.desc, &enc_untied.payload, &mut dec_untied).unwrap();
    assert_eq!(dec_untied, emb_raw);

    // 4) Lossless `MoeRouterGate`, `NormScaleBias1D`, and `EmbedOrTiedLmHead` role routing.
    let mut st = 0x9988_7766_5544_3322u64;
    let mn = 32usize;
    let kn = 128usize;
    let mut gauss_bf16 = Vec::with_capacity(mn * kn * 2);
    for _ in 0..(mn * kn) {
        let v = (lcg_normal_approx(&mut st) * 0.125) as f32;
        gauss_bf16.extend_from_slice(&f32_to_bf16_bits_rne_nan_safe(v).to_le_bytes());
    }
    for role in [
        TensorRole::MoeRouterGate,
        TensorRole::NormScaleBias1D,
        TensorRole::EmbedOrTiedLmHead,
    ] {
        let enc_role = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                role,
                m_rows: mn as u32,
                k_cols: kn as u32,
                accuracy_mode: AccuracyMode::OutputReferred,
                transform_kind: Some(TransformKind::Wht64Dyadic),
                sign_seed_u64: 0x1111_2222_3333_4444,
                ..Default::default()
            },
            &gauss_bf16,
        )
        .unwrap();
        assert!(AccuracyMode::from_u8(enc_role.desc.accuracy_mode).unwrap().is_lossless());
        if role == TensorRole::MoeRouterGate {
            assert!(!enc_role.passthrough_preferred);
            assert!(enc_role.payload.len() < gauss_bf16.len());
        }
        let mut dec_role = Vec::new();
        decode_bitlock_v3(&enc_role.desc, &enc_role.payload, &mut dec_role).unwrap();
        let mut exp_role = gauss_bf16.clone();
        if !role.is_mandatory_exact_keep() {
            canonical_neg_zero_flush(DtypeCode::BF16, &mut exp_role);
        }
        assert_eq!(dec_role, exp_role);
    }
}

/// Verify Phase 3B.2 exhaustive `subfmt 21` Lean invariants (`e_max == 0`, `+0.0`/`-0.0`, all `254`
/// IEEE-754 `BF16` subnormals across `e_top in 1..=14`, subnormal-only rows `e_top == 1`), multi-limb
/// Matrix-Core promotion (`subfmt 10/12/13/15/17`), `ENC_BF16_CAST`/`ENC_F16_CAST` pruning,
/// `RuntimeIntPrecisionTier` dtype detection, revived `Stage B1` `H_64`, `[16 x 64]` boundary zero-padding,
/// and exact dyadic rational `Q -> RNE` + CPU/HIP runtime execution parity.
#[test]
fn test_phase3b2_lean_subfmt21_exhaustive_promotion_dtype_tier_and_rational_oracle() {
    use common::{gpu_is_idle, GPU_TEST_MUTEX};
    use lsi4::backends::cpu::cpu_dyadic_rational_rne_gemm;
    use lsi4::runtime_exec::{
        Lsi4Runtime, Lsi4RuntimeOpts, LSI4_BACKEND_CPU, LSI4_BACKEND_HIP, LSI4_DTYPE_AUTO,
        LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32, LSI4_DTYPE_F8_E4M3, LSI4_DTYPE_I4_PACKED,
        LSI4_DTYPE_I8, LSI4_DTYPE_NVFP4, LSI4_DTYPE_U4_PACKED, LSI4_MEM_ALL_HOST,
        LSI4_MEM_HIP_DATA_HOST_DESC,
    };
    use std::ffi::c_void;

    // 1) Exhaustive `subfmt 21` Lean bijection check across `e_top == 0`, `+0.0`/`-0.0`, all `254`
    //    `BF16` IEEE subnormals (`exp == 0, 1 <= mant <= 127`) for `e_top in 1..=14`, and all `15`-octave normals!
    assert_eq!(bf16_sign_mant8_shift4_encode_lane(0, 0x0000), Some((0x00, 0)));
    assert_eq!(bf16_sign_mant8_shift4_encode_lane(0, 0x8000), Some((0x80, 0)));
    assert_eq!(bf16_sign_mant8_shift4_decode_raw(0, 0x00, 0), Some(0x0000));
    assert_eq!(bf16_sign_mant8_shift4_decode_raw(0, 0x80, 0), Some(0x8000));
    assert_eq!(bf16_sign_mant8_shift4_decode_dyadic_int(0, 0x80, 0), 0);

    for raw in 0u16..=u16::MAX {
        let exp = ((raw >> 7) & 0xFF) as u8;
        let mant = (raw & 0x7F) as u8;
        if exp == 255 {
            assert_eq!(bf16_sign_mant8_shift4_encode_lane(127, raw), None);
            continue;
        }
        if exp == 0 && mant == 0 {
            for e_top in [0u8, 1, 14, 127, 254] {
                let (sm, sh) = bf16_sign_mant8_shift4_encode_lane(e_top, raw).unwrap();
                assert_eq!(sh, 0);
                assert_eq!(bf16_sign_mant8_shift4_decode_raw(e_top, sm, sh), Some(raw));
                assert_eq!(bf16_sign_mant8_shift4_decode_dyadic_int(e_top, sm, sh), 0);
            }
        } else if exp == 0 {
            // IEEE-754 `BF16` subnormal: exact for every `e_top in 1..=14`!
            let exact_f64 = f32::from_bits((raw as u32) << 16) as f64;
            for e_top in 1u8..=14u8 {
                let (sm, sh) = bf16_sign_mant8_shift4_encode_lane(e_top, raw).expect("subnormal in 1..=14");
                assert_eq!(sh, e_top + 1);
                assert_eq!(bf16_sign_mant8_shift4_decode_raw(e_top, sm, sh), Some(raw));
                let z = bf16_sign_mant8_shift4_decode_dyadic_int(e_top, sm, sh);
                let rec_f64 = (z as f64) * 2.0_f64.powi((e_top as i32) - 148);
                assert_eq!(rec_f64.to_bits(), exact_f64.to_bits());
            }
            assert_eq!(bf16_sign_mant8_shift4_encode_lane(15, raw), None);
        } else {
            // Normal `BF16` (`1 <= exp <= 254`): test at `e_top = exp` (`sh = 1`) and `e_top = (exp + 14).min(254)`!
            let exact_f64 = f32::from_bits((raw as u32) << 16) as f64;
            for e_top in [exp, exp.saturating_add(14).min(254)] {
                let (sm, sh) = bf16_sign_mant8_shift4_encode_lane(e_top, raw).unwrap();
                assert!((1..=15).contains(&sh));
                assert_eq!(bf16_sign_mant8_shift4_decode_raw(e_top, sm, sh), Some(raw));
                let z = bf16_sign_mant8_shift4_decode_dyadic_int(e_top, sm, sh);
                let rec_f64 = (z as f64) * 2.0_f64.powi((e_top as i32) - 148);
                assert_eq!(rec_f64.to_bits(), exact_f64.to_bits());
            }
        }
    }

    // 2) Detected `(weight_dtype, activation_dtype)` -> `RuntimeIntPrecisionTier` (`0` 128/256-bit overkill on <=16b).
    assert_eq!(
        RuntimeIntPrecisionTier::select(LSI4_DTYPE_I8, LSI4_DTYPE_I8),
        RuntimeIntPrecisionTier::W8A8Int32Int64
    );
    assert_eq!(
        RuntimeIntPrecisionTier::select(LSI4_DTYPE_F8_E4M3, LSI4_DTYPE_F8_E4M3),
        RuntimeIntPrecisionTier::W8A8Int32Int64
    );
    for &(w_dt, a_dt) in &[
        (LSI4_DTYPE_BF16, LSI4_DTYPE_BF16),
        (LSI4_DTYPE_F16, LSI4_DTYPE_F16),
        (LSI4_DTYPE_NVFP4, LSI4_DTYPE_BF16),
        (LSI4_DTYPE_I4_PACKED, LSI4_DTYPE_BF16),
        (LSI4_DTYPE_U4_PACKED, LSI4_DTYPE_F16),
    ] {
        let tier = RuntimeIntPrecisionTier::select(w_dt, a_dt);
        assert_eq!(tier, RuntimeIntPrecisionTier::Bfp16StickyInt64);
        assert!(!tier.uses_bfp24());
    }
    let f32_tier = RuntimeIntPrecisionTier::select(LSI4_DTYPE_F32, LSI4_DTYPE_F32);
    assert_eq!(f32_tier, RuntimeIntPrecisionTier::Bfp24StickyInt128);
    assert!(f32_tier.uses_bfp24());

    // 3) Build `[32 x 128]` `subfmt 21` tile containing `e_top == 0` row (`r=0`), subnormal-only row
    //    (`r=1, e_top=1`), mixed subnormal + `e_top=12` normal row (`r=2`), and `e_top=126` 15-octave rows (`r>=3`),
    //    plus `[19 x 128]`, `[16 x 70]`, `[17 x 37]` `[16 x 64]` boundary zero-padded tiles, multi-limb promoted
    //    `subfmt 10/12/13/15/17` tensors, and revived `Stage B1` `H_64` (`subfmt 7`), verifying `0` `ENC_BF16_CAST` /
    //    `ENC_F16_CAST` planes AND rational `Q -> RNE` + CPU/HIP runtime parity!
    let m32 = 32usize;
    let k128 = 128usize;
    let mut sub21_subnorm_bf16 = Vec::with_capacity(m32 * k128 * 2);
    for r in 0..m32 {
        for c in 0..k128 {
            let bits: u16 = if r == 0 {
                if c == 7 { 0x8000 } else { 0x0000 }
            } else if r == 1 {
                // Subnormal-only row (`e_top == 1`, `exp == 0`, `mant in 0..127`)
                let sign = (((c * 3) & 1) as u16) << 15;
                let mant = ((c * 5 + 1) % 128) as u16;
                sign | mant
            } else if r == 2 {
                // Mixed subnormal (`exp == 0`) and small normal (`1 <= exp <= 12`, `e_top == 12 <= 14`)
                let sign = ((c & 1) as u16) << 15;
                if c % 3 == 0 {
                    sign | (((c * 7 + 3) % 127 + 1) as u16)
                } else {
                    let exp = ((c % 12) + 1) as u16;
                    let mant = ((c * 11) & 0x7F) as u16;
                    sign | (exp << 7) | mant
                }
            } else {
                let de = ((r * 3 + c * 5) % 15) as u16;
                let exp = 126u16 - de;
                let sign = (((r + c) & 1) as u16) << 15;
                let mant = ((r * 19 + c * 7) & 0x7F) as u16;
                sign | (exp << 7) | mant
            };
            sub21_subnorm_bf16.extend_from_slice(&bits.to_le_bytes());
        }
    }
    let enc21_sub = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: LSI4_DTYPE_BF16,
            role: TensorRole::LinearWeight2D,
            m_rows: m32 as u32,
            k_cols: k128 as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            disabled_dtypes: DisabledDtypesMask(DisabledDtypesMask::INT4),
            ..Default::default()
        },
        &sub21_subnorm_bf16,
    )
    .unwrap();
    assert!(!enc21_sub.passthrough_preferred);
    assert_eq!(enc21_sub.desc.flags & DESC_FLAG_USE_24BIT_ACT_LOW, 0);
    let (_, ents21_sub) = parse_v3_payload_directory(&enc21_sub.payload).unwrap();
    assert!(ents21_sub.iter().all(|e| e.encoding != ENC_BF16_CAST && e.encoding != ENC_F16_CAST));
    let sw_e21 = ents21_sub
        .iter()
        .find(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
        .expect("subfmt 21 swizzled plane");
    let sh21_sub =
        parse_swizzled_tile_plane_header(v3_plane_slice(&enc21_sub.payload, sw_e21).unwrap()).unwrap();
    assert_eq!(sh21_sub.subfmt, TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4);
    // Zero CSR escapes needed for subnormals in `1 <= e_top <= 14` (only the single `-0.0` at `(0, 7)` uses CSR)!
    let mut dec21_sub = Vec::new();
    decode_bitlock_v3(&enc21_sub.desc, &enc21_sub.payload, &mut dec21_sub).unwrap();
    assert_eq!(dec21_sub, sub21_subnorm_bf16);

    // Multi-limb promotion (`subfmt 10` on 4-octave BF16; `subfmt 12` / `13` / `17` on mixed tiles where
    // compact tiles save enough bytes to promote wide/dense-quad tiles without CSR!).
    let mut promo_bf16 = vec![0u8; m32 * k128 * 2];
    // Tile `(tile_m=0, col_blk=0)` is 4-octave BF16 -> `subfmt 10` (`1,552` B);
    // Tile `(tile_m=1, col_blk=0)` has 8-octave BF16 with ALL 4 lanes per quad active in `u_lo4` -> promotes to `subfmt 12` (`2,112` B);
    // Remaining 2 tiles are all-zero (`T0`, `0` B), so total stored bytes `<< 8,192` native bytes!
    for r in 0..16 {
        for c in 0..64 {
            let b0 = ((126u16 - ((c % 4) as u16)) << 7) | (((r * 13 + c * 7) & 0x7F) as u16);
            let off0 = (r * k128 + c) * 2;
            promo_bf16[off0..off0 + 2].copy_from_slice(&b0.to_le_bytes());

            let b1 = if c == 0 {
                126u16 << 7
            } else {
                ((126u16 - 5) << 7) | ((((r + c) & 0x3F) as u16) * 2 + 1)
            }; // `row_e_max = 126`, odd mantissa at `de = 5` -> quads `1..15` have all 4 lanes with `u_lo4 != 0`!
            let off1 = ((16 + r) * k128 + c) * 2;
            promo_bf16[off1..off1 + 2].copy_from_slice(&b1.to_le_bytes());
        }
    }
    let enc_promo = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: LSI4_DTYPE_BF16,
            role: TensorRole::LinearWeight2D,
            m_rows: m32 as u32,
            k_cols: k128 as u32,
            accuracy_mode: AccuracyMode::OutputReferred,
            ..Default::default()
        },
        &promo_bf16,
    )
    .unwrap();
    assert!(!enc_promo.passthrough_preferred);
    let (_, promo_ents) = parse_v3_payload_directory(&enc_promo.payload).unwrap();
    let promo_subfmts: Vec<u8> = promo_ents
        .iter()
        .filter(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
        .map(|e| {
            parse_swizzled_tile_plane_header(v3_plane_slice(&enc_promo.payload, e).unwrap())
                .unwrap()
                .subfmt
        })
        .collect();
    assert!(promo_subfmts.contains(&TILE_SUBFMT_HYBRID_12B_INT8_DENSE4));
    assert!(promo_subfmts.contains(&TILE_SUBFMT_BF16_8OCT_11BIT));

    // Also verify `FP32` `subfmt 13` (`24b`) and `Preliminary #1` `subfmt 24` (`27b`, no `16`-bit over-promotion)!
    let mut promo_f32 = vec![0u8; m32 * k128 * 4];
    for r in 0..16 {
        for c in 0..64 {
            // Tile 0: exact `24`-bit signed `FP32` (`de = 0`, 22-bit mantissa) -> `subfmt 13` (`3,136` B < `4,096` B)
            let bits24 = (126u32 << 23) | (((r * 977 + c * 313 + 2) as u32) & 0x7F_FFFE);
            let o0 = (r * k128 + c) * 4;
            promo_f32[o0..o0 + 4].copy_from_slice(&bits24.to_le_bytes());
            // Tile 2 (`rows 16..31, cols 0..63`): `8`-octave `FP32` (`de in 0..=7`, full 23-bit mantissa) -> promotes to `subfmt 17` (`4,160` B)
            let de8 = (c % 8) as u32;
            let bits32 = ((126u32 - de8) << 23) | (((r * 1337 + c * 571 + 3) as u32) & 0x7F_FFFF);
            let o1 = ((16 + r) * k128 + c) * 4;
            promo_f32[o1..o1 + 4].copy_from_slice(&bits32.to_le_bytes());
        }
    }
    let enc_f32_promo = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::F32,
            activation_dtype: LSI4_DTYPE_F32,
            role: TensorRole::LinearWeight2D,
            m_rows: m32 as u32,
            k_cols: k128 as u32,
            accuracy_mode: AccuracyMode::OutputReferred,
            ..Default::default()
        },
        &promo_f32,
    )
    .unwrap();
    assert!(!enc_f32_promo.passthrough_preferred);
    assert_ne!(enc_f32_promo.desc.flags & DESC_FLAG_USE_24BIT_ACT_LOW, 0);
    let (_, f32_ents) = parse_v3_payload_directory(&enc_f32_promo.payload).unwrap();
    let f32_subfmts: Vec<u8> = f32_ents
        .iter()
        .filter(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
        .map(|e| {
            parse_swizzled_tile_plane_header(v3_plane_slice(&enc_f32_promo.payload, e).unwrap())
                .unwrap()
                .subfmt
        })
        .collect();
    assert!(f32_subfmts.contains(&TILE_SUBFMT_SPLIT3_24B_INT8));
    assert!(f32_subfmts.contains(&TILE_SUBFMT_FP32_8OCT_27BIT));

    // 4) Rational `Q -> RNE` oracle (`cpu_dyadic_rational_rne_gemm`) + live CPU & HIP runtime parity across
    //    `subfmt 21` (with subnormals!), `subfmt 10/12` `BF16` promotion, `subfmt 13/17` `FP32`, and
    //    `[19 x 128]`, `[16 x 70]`, `[17 x 37]` `[16 x 64]` boundary zero-padded tensors!
    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();
    let rt_hip = if gpu_is_idle() {
        Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
            backend_pref: LSI4_BACKEND_HIP,
            ..Default::default()
        }))
        .ok()
        .filter(|r| r.active_backend == LSI4_BACKEND_HIP)
    } else {
        None
    };

    // Check `subfmt 21` (subnormal + normal rows) and `promo_bf16` against `cpu_dyadic_rational_rne_gemm` on CPU & HIP!
    let n_tok = 3usize;
    let x_bf16: Vec<u8> = (0..(n_tok * k128))
        .flat_map(|i| f32_to_bf16_bits_rne_nan_safe(((i % 11) as f32 - 5.0) * 0.25).to_le_bytes())
        .collect();
    for (label, w_raw, enc_case) in [
        ("subfmt21_subnormals", &sub21_subnorm_bf16, &enc21_sub),
        ("bf16_promoted_10_12", &promo_bf16, &enc_promo),
    ] {
        let ref_rne_f32_bits = cpu_dyadic_rational_rne_gemm(
            w_raw,
            &x_bf16,
            None,
            m32,
            n_tok,
            k128,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_AUTO,
            LSI4_DTYPE_F32,
        );
        let mut y_cpu = vec![0.0f32; m32 * n_tok];
        rt_cpu
            .exec_linear_desc(
                &enc_case.desc,
                enc_case.payload.as_ptr() as *const c_void,
                enc_case.payload.len(),
                None,
                x_bf16.as_ptr() as *const c_void,
                y_cpu.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n_tok as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
        for i in 0..(m32 * n_tok) {
            let ref_f = f32::from_bits(ref_rne_f32_bits[i]);
            let tol = ref_f.abs() * 1e-6 + 1e-44;
            assert!(
                (y_cpu[i] - ref_f).abs() <= tol,
                "{} CPU vs Q->RNE mismatch at {}: got {:e} vs {:e}",
                label,
                i,
                y_cpu[i],
                ref_f
            );
        }
        if let Some(ref rth) = rt_hip {
            let hip = rth.hip.as_ref().unwrap();
            let d_p = hip.upload_bytes(&enc_case.payload).unwrap();
            let d_x = hip.upload_bytes(&x_bf16).unwrap();
            let d_y = hip.alloc_bytes(m32 * n_tok * 4).unwrap();
            rth.exec_linear_desc(
                &enc_case.desc,
                d_p.as_raw_ptr(),
                enc_case.payload.len(),
                None,
                d_x.as_raw_ptr(),
                d_y.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n_tok as u32,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                std::ptr::null_mut(),
            )
            .unwrap();
            let mut y_hip = vec![0.0f32; m32 * n_tok];
            hip.download_bytes_async(
                bytemuck::cast_slice_mut(&mut y_hip),
                d_y.as_raw_ptr(),
                std::ptr::null_mut(),
            )
            .unwrap();
            hip.device_synchronize().unwrap();
            for i in 0..(m32 * n_tok) {
                let ref_f = f32::from_bits(ref_rne_f32_bits[i]);
                let tol = ref_f.abs() * 1e-5 + 1e-43;
                assert!(
                    (y_hip[i] - ref_f).abs() <= tol,
                    "{} HIP vs Q->RNE mismatch at {}: got {:e} vs {:e}",
                    label,
                    i,
                    y_hip[i],
                    ref_f
                );
            }
        }
    }

    // Check `[19 x 128]`, `[16 x 70]`, `[33 x 70]` (`M % 16 != 0, K % 64 != 0`), and `[17 x 37]` against `Q -> RNE`!
    for &(bm, bk, expect_swiz) in &[
        (19usize, 128usize, true),
        (16usize, 70usize, true),
        (33usize, 70usize, true),
        (17usize, 37usize, false),
    ] {
        let mut w_pad = Vec::with_capacity(bm * bk * 2);
        for r in 0..bm {
            for c in 0..bk {
                let bits = if (c & 3) < 2 {
                    f32_to_bf16_bits_rne_nan_safe((((r + c) % 7) as f32 - 3.0) * 0.5)
                } else {
                    0u16
                };
                w_pad.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let enc_pad = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                activation_dtype: LSI4_DTYPE_BF16,
                role: TensorRole::LinearWeight2D,
                m_rows: bm as u32,
                k_cols: bk as u32,
                accuracy_mode: AccuracyMode::OutputReferred,
                ..Default::default()
            },
            &w_pad,
        )
        .unwrap();
        assert!(
            !enc_pad.passthrough_preferred,
            "expected [{} x {}] boundary-padded tile to compress below native",
            bm, bk
        );
        let (_, pad_ents) = parse_v3_payload_directory(&enc_pad.payload).unwrap();
        if expect_swiz {
            assert!(pad_ents.iter().any(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0));
            assert!(pad_ents.iter().all(|e| (e.plane_flags & PLANE_FLAG_NATIVE_REMAINDER) == 0));
        }

        let x_b: Vec<u8> = (0..(2 * bk))
            .flat_map(|i| f32_to_bf16_bits_rne_nan_safe(((i % 9) as f32 - 4.0) * 0.25).to_le_bytes())
            .collect();
        let ref_pad = cpu_dyadic_rational_rne_gemm(
            &w_pad,
            &x_b,
            None,
            bm,
            2,
            bk,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_AUTO,
            LSI4_DTYPE_F32,
        );
        let mut y_pad_cpu = vec![0.0f32; bm * 2];
        rt_cpu
            .exec_linear_desc(
                &enc_pad.desc,
                enc_pad.payload.as_ptr() as *const c_void,
                enc_pad.payload.len(),
                None,
                x_b.as_ptr() as *const c_void,
                y_pad_cpu.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                2,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
        for i in 0..(bm * 2) {
            assert_eq!(
                y_pad_cpu[i].to_bits(),
                ref_pad[i],
                "[{} x {}] CPU boundary-padded mismatch at {}",
                bm,
                bk,
                i
            );
        }
    }
}

#[test]
fn prelim1_subfmt_22_23_24_25_and_flat_outliers_roundtrip() {
    use common::{gpu_is_idle, GPU_TEST_MUTEX};
    use lsi4::backends::cpu::cpu_dyadic_rational_rne_gemm;
    use lsi4::runtime_exec::{
        Lsi4Runtime, Lsi4RuntimeOpts, LSI4_BACKEND_CPU, LSI4_BACKEND_HIP, LSI4_DTYPE_AUTO,
        LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32, LSI4_DTYPE_F8_E4M3, LSI4_MEM_ALL_HOST,
        LSI4_MEM_HIP_DATA_HOST_DESC,
    };
    use std::ffi::c_void;

    // 1) `[128 x 1024]` (`128 >= 64` tiles) realistic Model Weight distributions across all 4
    //    `Preliminary #1` float dtypes (`BF16`, `F16`, `F32`, `F8E4M3`): verify uniform single-bucket
    //    `subfmt 22/23/24/25`, zero `subfmt 21/16/18`, strict compression ratios, `HAS_FLAT_OUTLIERS`,
    //    bit-exact `decode_bitlock_v3`, and `Lsi4Runtime` CPU/HIP `Q -> RNE` parity!
    let (m, k) = (128usize, 1024usize);
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut bf16_bytes = Vec::with_capacity(m * k * 2);
    let mut fp16_bytes = Vec::with_capacity(m * k * 2);
    let mut fp32_bytes = Vec::with_capacity(m * k * 4);
    let mut fp8_bytes = Vec::with_capacity(m * k);

    for r in 0..m {
        for c in 0..k {
            // Mix `>32` outliers per `[16 x 64]` tile (tiny normal + IEEE subnormal + `-0.0`)
            // with 8-octave normal body matching empirical LLM linear weights (~12 outliers/tile
            // on even rows, 38 outliers/tile on rows `0..4`).
            let tile_c = c % 64;
            let val_f32: Option<f32> = if tile_c < 3 && (r % 16) < 2 {
                // Deliberate outlier (> 8 octaves below row peak, subnormal, or `-0.0`)
                if tile_c == 0 && (r % 16) == 0 {
                    Some(-0.0f32)
                } else {
                    Some(1.0e-5f32 * if (r + c) & 1 == 0 { 1.0 } else { -1.0 })
                }
            } else {
                None
            };
            let next_unit = |st: &mut u64| -> f32 {
                let w = lcg_next(st);
                let u = ((w >> 40) as f32) * (1.0 / 16_777_216.0);
                // 7-octave normal body (+/- sign, avoiding sentinel de3=7) plus explicit outliers
                let oct = ((w >> 16) % 7) as i32;
                let s = if (w & 1) == 0 { 1.0f32 } else { -1.0f32 };
                s * (1.0 + u) * 2.0f32.powi(-2 - oct)
            };
            let v = val_f32.unwrap_or_else(|| next_unit(&mut rng));

            let b16 = if v.to_bits() == 0x8000_0000 {
                0x8000u16
            } else {
                f32_to_bf16_bits_rne_nan_safe(v)
            };
            bf16_bytes.extend_from_slice(&b16.to_le_bytes());

            let h16 = if v.to_bits() == 0x8000_0000 {
                0x8000u16
            } else if tile_c == 1 && (r % 16) == 0 {
                0x0015u16 // FP16 subnormal
            } else {
                f32_to_f16_bits_rne_safe(v)
            };
            fp16_bytes.extend_from_slice(&h16.to_le_bytes());

            let f32b = if v.to_bits() == 0x8000_0000 {
                0x8000_0000u32
            } else if tile_c == 1 && (r % 16) == 0 {
                0x1234_5678u32 // FP32 23-bit mantissa outlier (exercises 2-word flat dyadic split)
            } else {
                v.to_bits()
            };
            fp32_bytes.extend_from_slice(&f32b.to_le_bytes());

            let e8 = if v.to_bits() == 0x8000_0000 {
                0x80u8
            } else if tile_c < 3 && (r % 16) < 2 {
                if tile_c == 1 && (r % 16) == 0 {
                    0x03u8 // FP8 subnormal outlier
                } else {
                    0x08u8 // 2^-6 exact small normal outlier (8+ octaves below 16.0 peak)
                }
            } else {
                f32_to_e4m3fn_signed_byte_rne(v * 64.0)
            };
            fp8_bytes.push(e8);
        }
    }

    let cases = [
        (
            "BF16",
            DtypeCode::BF16,
            LSI4_DTYPE_BF16,
            &bf16_bytes,
            TILE_SUBFMT_BF16_8OCT_11BIT,
            0.78f64,
        ),
        (
            "FP16",
            DtypeCode::F16,
            LSI4_DTYPE_F16,
            &fp16_bytes,
            TILE_SUBFMT_FP16_8OCT_14BIT,
            0.94f64,
        ),
        (
            "FP32",
            DtypeCode::F32,
            LSI4_DTYPE_F32,
            &fp32_bytes,
            TILE_SUBFMT_FP32_8OCT_27BIT,
            0.90f64,
        ),
        (
            "FP8",
            DtypeCode::F8E4M3,
            LSI4_DTYPE_F8_E4M3,
            &fp8_bytes,
            TILE_SUBFMT_FP8_8OCT_7BIT,
            0.96f64,
        ),
    ];

    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();
    let rt_hip = if gpu_is_idle() {
        Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
            backend_pref: LSI4_BACKEND_HIP,
            ..Default::default()
        }))
        .ok()
        .filter(|r| r.active_backend == LSI4_BACKEND_HIP)
    } else {
        None
    };

    for &(name, dtype, raw_d, raw_bytes, exp_subfmt, max_ratio) in &cases {
        let enc = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: dtype,
                activation_dtype: raw_d,
                role: TensorRole::LinearWeight2D,
                m_rows: m as u32,
                k_cols: k as u32,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: true,
                ..Default::default()
            },
            raw_bytes,
        )
        .unwrap();
        assert!(!enc.passthrough_preferred, "{} bounced to passthrough", name);
        let ratio = (enc.payload.len() as f64) / (raw_bytes.len() as f64);
        assert!(
            ratio <= max_ratio,
            "{} ratio {:.4} exceeded {:.4} ({} vs {} bytes)",
            name,
            ratio,
            max_ratio,
            enc.payload.len(),
            raw_bytes.len()
        );
        let (_, ents) = parse_v3_payload_directory(&enc.payload).unwrap();
        let swiz: Vec<_> = ents
            .iter()
            .filter(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
            .collect();
        assert_eq!(swiz.len(), 1, "{} expected uniform single bucket", name);
        let sh = parse_swizzled_tile_plane_header(v3_plane_slice(&enc.payload, swiz[0]).unwrap())
            .unwrap();
        assert_eq!(sh.subfmt, exp_subfmt, "{} unexpected subfmt", name);
        let (_, meta_hdr, _) = parse_gpu_exec_meta_from_payload(&enc.payload)
            .unwrap()
            .expect("expected GPU exec meta");
        assert_ne!(
            meta_hdr.meta_flags_u32 & LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS,
            0,
            "{} expected HAS_FLAT_OUTLIERS",
            name
        );

        let mut dec = Vec::new();
        decode_bitlock_v3(&enc.desc, &enc.payload, &mut dec).unwrap();
        assert_eq!(dec, *raw_bytes, "{} decode_bitlock_v3 not bit-exact", name);

        let n_tok = 2usize;
        let x_bf16: Vec<u8> = (0..(n_tok * k))
            .flat_map(|i| {
                f32_to_bf16_bits_rne_nan_safe(((i % 13) as f32 - 6.0) * 0.25).to_le_bytes()
            })
            .collect();
        let ref_rne = cpu_dyadic_rational_rne_gemm(
            raw_bytes,
            &x_bf16,
            None,
            m,
            n_tok,
            k,
            raw_d,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_AUTO,
            LSI4_DTYPE_F32,
        );
        let mut y_cpu = vec![0.0f32; m * n_tok];
        rt_cpu
            .exec_linear_desc(
                &enc.desc,
                enc.payload.as_ptr() as *const c_void,
                enc.payload.len(),
                None,
                x_bf16.as_ptr() as *const c_void,
                y_cpu.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n_tok as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
        for i in 0..(m * n_tok) {
            let rf = f32::from_bits(ref_rne[i]);
            let tol = rf.abs() * 1e-6 + 1e-44;
            assert!(
                (y_cpu[i] - rf).abs() <= tol,
                "{} CPU vs Q->RNE mismatch at {}: {} vs {}",
                name,
                i,
                y_cpu[i],
                rf
            );
        }
        if let Some(ref rth) = rt_hip {
            let hip = rth.hip.as_ref().unwrap();
            let d_p = hip.upload_bytes(&enc.payload).unwrap();
            let d_x = hip.upload_bytes(&x_bf16).unwrap();
            let d_y = hip.alloc_bytes(m * n_tok * 4).unwrap();
            rth.exec_linear_desc(
                &enc.desc,
                d_p.as_raw_ptr(),
                enc.payload.len(),
                None,
                d_x.as_raw_ptr(),
                d_y.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n_tok as u32,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                std::ptr::null_mut(),
            )
            .unwrap();
            let mut y_hip = vec![0.0f32; m * n_tok];
            hip.download_bytes_async(
                bytemuck::cast_slice_mut(&mut y_hip),
                d_y.as_raw_ptr(),
                std::ptr::null_mut(),
            )
            .unwrap();
            hip.device_synchronize().unwrap();
            for i in 0..(m * n_tok) {
                let rf = f32::from_bits(ref_rne[i]);
                let tol = rf.abs() * 1e-5 + 1e-43;
                assert!(
                    (y_hip[i] - rf).abs() <= tol,
                    "{} HIP vs Q->RNE mismatch at {}: {} vs {}",
                    name,
                    i,
                    y_hip[i],
                    rf
                );
            }
        }
    }

    // 2) Stress test: `[31 x 125]` unaligned (`M % 16 != 0`, `K % 64 != 0`) with `36 > 32` outliers
    //    inside Tile 0 (`-0.0` + tiny normals) must still encode cleanly and roundtrip 0-bit exact!
    let (um, uk) = (31usize, 125usize);
    let mut w_unaligned = Vec::with_capacity(um * uk * 2);
    for r in 0..um {
        for c in 0..uk {
            let v = if r == 0 && c < 36 {
                if c == 0 {
                    -0.0f32
                } else {
                    1.0e-6f32 * if c & 1 == 0 { 1.0 } else { -1.0 }
                }
            } else {
                let oct = (c % 8) as i32;
                let s = if (r + c) & 1 == 0 { 1.0f32 } else { -1.0f32 };
                s * (1.0 + ((c % 7) as f32) * 0.125) * 2.0f32.powi(-1 - oct)
            };
            let b = if v.to_bits() == 0x8000_0000 {
                0x8000u16
            } else {
                f32_to_bf16_bits_rne_nan_safe(v)
            };
            w_unaligned.extend_from_slice(&b.to_le_bytes());
        }
    }
    let enc_u = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: LSI4_DTYPE_BF16,
            role: TensorRole::LinearWeight2D,
            m_rows: um as u32,
            k_cols: uk as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        },
        &w_unaligned,
    )
    .unwrap();
    assert!(!enc_u.passthrough_preferred);
    let mut dec_u = Vec::new();
    decode_bitlock_v3(&enc_u.desc, &enc_u.payload, &mut dec_u).unwrap();
    assert_eq!(dec_u, w_unaligned);
}

#[test]
fn test_raw_preswizzle_i8_nvfp4_and_mapped_plane_b_abi_parity() {
    use common::{gpu_is_idle, GPU_TEST_MUTEX};
    use lsi4::common::gpu_abi_layout::{
        DESC_FLAG_HAS_SCALE, DESC_FLAG_HAS_SCALE2, DESC_FLAG_IS_PASSTHROUGH, DESC_FLAG_STRICT,
    };
    use lsi4::runtime_exec::{
        lsi4_exec_linear_plan, lsi4_exec_lm_head_funnel_plan, lsi4_linear_plan_create_with_plane_b,
        lsi4_linear_plan_destroy, lsi4_query_v3_plane_b_split, lsi4_runtime_create,
        lsi4_runtime_destroy, Lsi4AuxTensors, Lsi4Runtime, Lsi4RuntimeOpts, LSI4_BACKEND_CPU,
        LSI4_BACKEND_HIP, LSI4_DTYPE_BF16, LSI4_DTYPE_F32, LSI4_DTYPE_I8, LSI4_DTYPE_NVFP4,
        LSI4_DTYPE_UE4M3,
    };
    use std::ffi::c_void;

    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(rt_hip) = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_HIP,
        disabled_dtypes_mask: 0,
        ..Default::default()
    })) else {
        return;
    };
    if rt_hip.active_backend != LSI4_BACKEND_HIP || !gpu_is_idle() {
        return;
    }

    let (m, n, k) = (32usize, 2usize, 128usize);
    let x_bf16: Vec<u8> = (0..(n * k))
        .flat_map(|i| f32_to_bf16_bits_rne_nan_safe(((i % 11) as f32 - 5.0) * 0.25).to_le_bytes())
        .collect();

    // 1) Raw INT8 (W8A8) with F32 per-row scales -> pre-swizzled 1.0x subfmt 7 on RDNA 4.
    let w_i8: Vec<u8> = (0..(m * k))
        .map(|i| (((i * 7 + (i >> 4)) % 201) as i32 - 100) as i8 as u8)
        .collect();
    let sc_i8_f32: Vec<f32> = (0..m).map(|r| 0.015625f32 * ((r % 5 + 1) as f32)).collect();
    let sc_i8_bytes: Vec<u8> = sc_i8_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let raw_i8_desc = TensorRuntimeDesc {
        magic_ver: LSI4_DESC_MAGIC_V3,
        role: TensorRole::LinearWeight2D as u8,
        native_dtype: LSI4_DTYPE_I8,
        transform_kind: 0,
        encoding_variant: 0,
        accuracy_mode: 0,
        residency_hint: 0,
        flags: DESC_FLAG_IS_PASSTHROUGH | DESC_FLAG_HAS_SCALE | DESC_FLAG_STRICT,
        tier_mask: 0,
        basis_flags: 0,
        dispersion_mod_b: 0,
        m_rows: m as u32,
        k_cols: k as u32,
        num_experts: 1,
        disabled_dtypes_mask: 0,
        sign_seed_u64: 0,
        tensor_scale_secondary: 1.0,
        post_scale_f32: 1.0,
        input_scale_f32: 1.0,
        downstream_alpha_f32: 1.0,
        planes_byte_len: w_i8.len() as u64,
    };
    let aux_i8 = Lsi4AuxTensors {
        size_bytes: std::mem::size_of::<Lsi4AuxTensors>() as u32,
        scale_dtype: LSI4_DTYPE_F32,
        scale_kind: 2,
        bias_dtype: 0,
        zero_dtype: 0,
        group_size: k as u32,
        scale_rows: m as u32,
        scale_cols: 1,
        aux_mem_flags: 1,
        weight_scale_ptr: sc_i8_bytes.as_ptr() as *const c_void,
        ..Default::default()
    };
    let i8_plan = rt_hip
        .create_linear_plan(&raw_i8_desc, w_i8.as_ptr() as *const _, w_i8.len(), Some(&aux_i8), 0, 0)
        .unwrap();
    let mut y_i8 = vec![0u8; n * m * 2];
    rt_hip
        .exec_linear_plan(
            &i8_plan,
            x_bf16.as_ptr() as *const _,
            y_i8.as_mut_ptr() as *mut _,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n as u32,
            std::ptr::null_mut(),
        )
        .unwrap();
    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        disabled_dtypes_mask: 0,
        ..Default::default()
    }))
    .unwrap();
    let mut y_i8_cpu = vec![0u8; n * m * 2];
    rt_cpu
        .exec_linear_desc(
            &raw_i8_desc,
            w_i8.as_ptr() as *const _,
            w_i8.len(),
            Some(&aux_i8),
            x_bf16.as_ptr() as *const _,
            y_i8_cpu.as_mut_ptr() as *mut _,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n as u32,
            0,
            std::ptr::null_mut(),
        )
        .unwrap();
    assert_eq!(y_i8, y_i8_cpu, "raw I8 subfmt 7 pre-swizzle mismatch vs CPU");

    // 2) Raw NVFP4 (`disabled_dtypes_mask == 0`) with blk16 UE4M3 scales -> 1.0x subfmt 8 on RDNA 4.
    let w_fp4: Vec<u8> = (0..(m * (k / 2)))
        .map(|i| (((i * 5) & 0xF) as u8) | ((((i * 3 + 1) & 0xF) as u8) << 4))
        .collect();
    let sc_fp4_ue4m3: Vec<u8> = (0..(m * (k / 16)))
        .map(|i| (0x38 + (i % 7)) as u8)
        .collect();
    let raw_fp4_desc = TensorRuntimeDesc {
        magic_ver: LSI4_DESC_MAGIC_V3,
        role: TensorRole::LinearWeight2D as u8,
        native_dtype: LSI4_DTYPE_NVFP4,
        transform_kind: 0,
        encoding_variant: 0,
        accuracy_mode: 0,
        residency_hint: 0,
        flags: DESC_FLAG_IS_PASSTHROUGH | DESC_FLAG_HAS_SCALE | DESC_FLAG_HAS_SCALE2 | DESC_FLAG_STRICT,
        tier_mask: 0,
        basis_flags: 0,
        dispersion_mod_b: 0,
        m_rows: m as u32,
        k_cols: k as u32,
        num_experts: 1,
        disabled_dtypes_mask: 0,
        sign_seed_u64: 0,
        tensor_scale_secondary: 0.25,
        post_scale_f32: 1.0,
        input_scale_f32: 1.0,
        downstream_alpha_f32: 1.0,
        planes_byte_len: w_fp4.len() as u64,
    };
    let s2_bytes: [u8; 4] = 0.25f32.to_le_bytes();
    let aux_fp4 = Lsi4AuxTensors {
        size_bytes: std::mem::size_of::<Lsi4AuxTensors>() as u32,
        scale_dtype: LSI4_DTYPE_UE4M3,
        scale_kind: 3,
        bias_dtype: 0,
        zero_dtype: 0,
        group_size: 16,
        scale_rows: m as u32,
        scale_cols: (k / 16) as u32,
        aux_mem_flags: 1,
        weight_scale_ptr: sc_fp4_ue4m3.as_ptr() as *const c_void,
        weight_scale_2_ptr: s2_bytes.as_ptr() as *const c_void,
        ..Default::default()
    };
    let fp4_plan = rt_hip
        .create_linear_plan(&raw_fp4_desc, w_fp4.as_ptr() as *const _, w_fp4.len(), Some(&aux_fp4), 0, 0)
        .unwrap();
    let mut y_fp4 = vec![0u8; n * m * 2];
    rt_hip
        .exec_linear_plan(
            &fp4_plan,
            x_bf16.as_ptr() as *const _,
            y_fp4.as_mut_ptr() as *mut _,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n as u32,
            std::ptr::null_mut(),
        )
        .unwrap();
    let mut y_fp4_cpu = vec![0u8; n * m * 2];
    rt_cpu
        .exec_linear_desc(
            &raw_fp4_desc,
            w_fp4.as_ptr() as *const _,
            w_fp4.len(),
            Some(&aux_fp4),
            x_bf16.as_ptr() as *const _,
            y_fp4_cpu.as_mut_ptr() as *mut _,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n as u32,
            0,
            std::ptr::null_mut(),
        )
        .unwrap();
    assert_eq!(y_fp4, y_fp4_cpu, "raw NVFP4 subfmt 8 pre-swizzle mismatch vs CPU");

    // 3) C-ABI `lsi4_query_v3_plane_b_split` + `lsi4_linear_plan_create_with_plane_b` on ExactFunnel BF16.
    let (fm, fk) = (64usize, 128usize);
    let mut f_bf16 = Vec::with_capacity(fm * fk * 2);
    for r in 0..fm {
        for c in 0..fk {
            let v = (((r * 13 + c * 5) % 41) as f32 - 20.0) * 0.0625;
            f_bf16.extend_from_slice(&f32_to_bf16_bits_rne_nan_safe(v).to_le_bytes());
        }
    }
    let f_enc = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: LSI4_DTYPE_BF16,
            role: TensorRole::EmbedOrTiedLmHead,
            m_rows: fm as u32,
            k_cols: fk as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        },
        &f_bf16,
    )
    .unwrap();
    unsafe {
        let mut ctx = std::ptr::null_mut();
        let opts = Lsi4RuntimeOpts {
            backend_pref: LSI4_BACKEND_HIP,
            disabled_dtypes_mask: 0,
            ..Default::default()
        };
        assert_eq!(lsi4_runtime_create(&opts, &mut ctx), 0);
        let mut b_off = 0u64;
        let mut b_len = 0u64;
        let q_rc = lsi4_query_v3_plane_b_split(
            ctx,
            &f_enc.desc,
            f_enc.payload.as_ptr() as *const _,
            f_enc.payload.len(),
            &mut b_off,
            &mut b_len,
        );
        assert!(q_rc >= 0);
        let split_at = if q_rc == 1 {
            b_off as usize
        } else {
            f_enc.payload.len() / 2
        };
        let plan = lsi4_linear_plan_create_with_plane_b(
            ctx,
            &f_enc.desc,
            f_enc.payload[..split_at].as_ptr() as *const _,
            split_at,
            std::ptr::null(),
            f_enc.payload[split_at..].as_ptr() as *const _,
            f_enc.payload.len() - split_at,
            split_at,
            0,
            0,
        );
        assert!(!plan.is_null());
        let mut y_f_gpu = vec![0u8; n * fm * 2];
        assert_eq!(
            lsi4_exec_lm_head_funnel_plan(
                ctx,
                plan,
                x_bf16.as_ptr() as *const _,
                y_f_gpu.as_mut_ptr() as *mut _,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n as u32,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            0
        );
        let mut y_f_cpu = vec![0u8; n * fm * 2];
        rt_cpu
            .exec_lm_head_funnel_desc(
                &f_enc.desc,
                f_enc.payload.as_ptr() as *const _,
                f_enc.payload.len(),
                None,
                x_bf16.as_ptr() as *const _,
                y_f_cpu.as_mut_ptr() as *mut _,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n as u32,
                0,
                std::ptr::null_mut(),
                None,
            )
            .unwrap();
        assert_eq!(y_f_gpu, y_f_cpu, "ExactFunnel Plane-B split C-ABI mismatch vs CPU");
        let _ = lsi4_exec_linear_plan;
        lsi4_linear_plan_destroy(plan);
        lsi4_runtime_destroy(ctx);
    }
}

/// Live RDNA 4 (`gfx1201`) HIP Matrix-Core execution parity test across `Preliminary #1`
/// `subfmt 22..25` (including `[128x128]` `FP8` `weight_scale_inv` + peeled flat dyadic outliers),
/// `N = 1` decode / `Split-K` + `N = 32` prefill, and host-mapped `Plane-B`.
///
/// Used by: `cargo test --test tcas_v3_codec_parity`.
#[test]
fn test_rdna4_prelim1_22_25_and_splitk_live_parity() {
    use common::{gpu_is_idle, GPU_TEST_MUTEX};
    use lsi4::common::gpu_abi_layout::DESC_FLAG_HAS_WEIGHT_SCALE_INV;
    use lsi4::runtime_exec::{
        lsi4_exec_lm_head_funnel_plan, lsi4_linear_plan_create_with_plane_b,
        lsi4_linear_plan_destroy, lsi4_query_v3_plane_b_split, lsi4_runtime_create,
        lsi4_runtime_destroy, Lsi4AuxTensors, Lsi4Runtime, Lsi4RuntimeOpts, LSI4_BACKEND_CPU,
        LSI4_BACKEND_HIP, LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32, LSI4_DTYPE_F8_E4M3,
    };
    use std::ffi::c_void;

    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(rt_hip) = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_HIP,
        disabled_dtypes_mask: 0,
        ..Default::default()
    })) else {
        return;
    };
    if rt_hip.active_backend != LSI4_BACKEND_HIP || !gpu_is_idle() {
        return;
    }
    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        disabled_dtypes_mask: 0,
        ..Default::default()
    }))
    .unwrap();

    let (m, k) = (128usize, 512usize);
    let mut rng = 0x517C_C1B7_2722_0A95u64;
    let mut bf16_bytes = Vec::with_capacity(m * k * 2);
    let mut fp16_bytes = Vec::with_capacity(m * k * 2);
    let mut fp32_bytes = Vec::with_capacity(m * k * 4);
    let mut fp8_bytes = Vec::with_capacity(m * k);

    for r in 0..m {
        for c in 0..k {
            let tile_c = c % 64;
            let val_f32: Option<f32> = if tile_c < 2 && (r % 16) < 2 {
                if tile_c == 0 && (r % 16) == 0 {
                    Some(-0.0f32)
                } else {
                    Some(1.0e-5f32 * if (r + c) & 1 == 0 { 1.0 } else { -1.0 })
                }
            } else {
                None
            };
            let w = lcg_next(&mut rng);
            let u = ((w >> 40) as f32) * (1.0 / 16_777_216.0);
            let oct = ((w >> 16) % 7) as i32;
            let s = if (w & 1) == 0 { 1.0f32 } else { -1.0f32 };
            let v = val_f32.unwrap_or_else(|| s * (1.0 + u) * 2.0f32.powi(-2 - oct));

            bf16_bytes.extend_from_slice(
                &if v.to_bits() == 0x8000_0000 {
                    0x8000u16
                } else {
                    f32_to_bf16_bits_rne_nan_safe(v)
                }
                .to_le_bytes(),
            );
            fp16_bytes.extend_from_slice(
                &if v.to_bits() == 0x8000_0000 {
                    0x8000u16
                } else {
                    f32_to_f16_bits_rne_safe(v)
                }
                .to_le_bytes(),
            );
            fp32_bytes.extend_from_slice(
                &if v.to_bits() == 0x8000_0000 {
                    0x8000_0000u32
                } else {
                    v.to_bits()
                }
                .to_le_bytes(),
            );
            fp8_bytes.push(if v.to_bits() == 0x8000_0000 {
                0x80u8
            } else if tile_c < 2 && (r % 16) < 2 {
                0x08u8
            } else {
                f32_to_e4m3fn_signed_byte_rne(v * 64.0)
            });
        }
    }

    let fp8_inv_scales: Vec<f32> = vec![0.03125, 0.0625, 0.015625, 0.046875];
    let fp8_inv_bytes: Vec<u8> = fp8_inv_scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    let aux_fp8 = Lsi4AuxTensors {
        size_bytes: std::mem::size_of::<Lsi4AuxTensors>() as u32,
        scale_dtype: LSI4_DTYPE_F32,
        scale_kind: 4, // SCALE_KIND_BLOCK2D_INV ([128x128])
        bias_dtype: 0,
        zero_dtype: 0,
        group_size: 128,
        scale_rows: (m / 128) as u32,
        scale_cols: (k / 128) as u32,
        aux_mem_flags: 1,
        weight_scale_ptr: fp8_inv_bytes.as_ptr() as *const c_void,
        scale_inv_block_n: 128,
        scale_inv_block_k: 128,
        ..Default::default()
    };

    let cases = [
        ("BF16", DtypeCode::BF16, LSI4_DTYPE_BF16, &bf16_bytes, TILE_SUBFMT_BF16_8OCT_11BIT, false),
        ("FP16", DtypeCode::F16, LSI4_DTYPE_F16, &fp16_bytes, TILE_SUBFMT_FP16_8OCT_14BIT, false),
        ("FP32", DtypeCode::F32, LSI4_DTYPE_F32, &fp32_bytes, TILE_SUBFMT_FP32_8OCT_27BIT, false),
        ("FP8", DtypeCode::F8E4M3, LSI4_DTYPE_F8_E4M3, &fp8_bytes, TILE_SUBFMT_FP8_8OCT_7BIT, true),
    ];

    for &(name, dtype, raw_d, raw_bytes, exp_subfmt, use_fp8_inv) in &cases {
        let mut enc = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: dtype,
                activation_dtype: raw_d,
                role: TensorRole::LinearWeight2D,
                m_rows: m as u32,
                k_cols: k as u32,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: true,
                ..Default::default()
            },
            raw_bytes,
        )
        .unwrap();
        let (_, ents) = parse_v3_payload_directory(&enc.payload).unwrap();
        let swiz = ents.iter().find(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0).unwrap();
        let sh = parse_swizzled_tile_plane_header(v3_plane_slice(&enc.payload, swiz).unwrap()).unwrap();
        assert_eq!(sh.subfmt, exp_subfmt, "{} unexpected subfmt", name);
        let (_, meta_hdr, _) = parse_gpu_exec_meta_from_payload(&enc.payload).unwrap().unwrap();
        assert_ne!(meta_hdr.meta_flags_u32 & LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS, 0);

        if use_fp8_inv {
            enc.desc.flags |= DESC_FLAG_HAS_WEIGHT_SCALE_INV;
        }
        let aux_opt = if use_fp8_inv { Some(&aux_fp8) } else { None };
        let plan = rt_hip
            .create_linear_plan(&enc.desc, enc.payload.as_ptr() as *const _, enc.payload.len(), aux_opt, 0, 0)
            .unwrap();

        let act_d = if raw_d == LSI4_DTYPE_F8_E4M3 { LSI4_DTYPE_BF16 } else { raw_d };
        let act_elem_bytes = if act_d == LSI4_DTYPE_F32 { 4usize } else { 2usize };
        for &n_tok in &[1usize, 32usize] {
            let mut x_bytes = Vec::with_capacity(n_tok * k * act_elem_bytes);
            for i in 0..(n_tok * k) {
                let xv = (((i * 7 + n_tok) % 19) as f32 - 9.0) * 0.125;
                if act_d == LSI4_DTYPE_F32 {
                    x_bytes.extend_from_slice(&xv.to_le_bytes());
                } else if act_d == LSI4_DTYPE_F16 {
                    x_bytes.extend_from_slice(&f32_to_f16_bits_rne_safe(xv).to_le_bytes());
                } else {
                    x_bytes.extend_from_slice(&f32_to_bf16_bits_rne_nan_safe(xv).to_le_bytes());
                }
            }
            let mut y_hip = vec![0u8; n_tok * m * act_elem_bytes];
            let mut y_cpu = vec![0u8; n_tok * m * act_elem_bytes];
            rt_hip
                .exec_linear_plan(
                    &plan,
                    x_bytes.as_ptr() as *const _,
                    y_hip.as_mut_ptr() as *mut _,
                    act_d,
                    act_d,
                    n_tok as u32,
                    std::ptr::null_mut(),
                )
                .unwrap();
            rt_cpu
                .exec_linear_desc(
                    &enc.desc,
                    enc.payload.as_ptr() as *const _,
                    enc.payload.len(),
                    aux_opt,
                    x_bytes.as_ptr() as *const _,
                    y_cpu.as_mut_ptr() as *mut _,
                    act_d,
                    act_d,
                    n_tok as u32,
                    0,
                    std::ptr::null_mut(),
                )
                .unwrap();
            assert_eq!(y_hip, y_cpu, "{} RDNA4 live HIP vs CPU mismatch at N={}", name, n_tok);
        }
    }

    // Verify mapped Plane-B split on ExactFunnel at both N=1 decode and N=32 prefill.
    let f_enc = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: LSI4_DTYPE_BF16,
            role: TensorRole::EmbedOrTiedLmHead,
            m_rows: m as u32,
            k_cols: k as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        },
        &bf16_bytes,
    )
    .unwrap();
    unsafe {
        let mut ctx = std::ptr::null_mut();
        let opts = Lsi4RuntimeOpts {
            backend_pref: LSI4_BACKEND_HIP,
            disabled_dtypes_mask: 0,
            ..Default::default()
        };
        assert_eq!(lsi4_runtime_create(&opts, &mut ctx), 0);
        let mut b_off = 0u64;
        let mut b_len = 0u64;
        let q_rc = lsi4_query_v3_plane_b_split(
            ctx,
            &f_enc.desc,
            f_enc.payload.as_ptr() as *const _,
            f_enc.payload.len(),
            &mut b_off,
            &mut b_len,
        );
        assert!(q_rc >= 0);
        let split_at = if q_rc == 1 { b_off as usize } else { f_enc.payload.len() / 2 };
        let plan = lsi4_linear_plan_create_with_plane_b(
            ctx,
            &f_enc.desc,
            f_enc.payload[..split_at].as_ptr() as *const _,
            split_at,
            std::ptr::null(),
            f_enc.payload[split_at..].as_ptr() as *const _,
            f_enc.payload.len() - split_at,
            split_at,
            0,
            0,
        );
        assert!(!plan.is_null());
        for &n_tok in &[1usize, 32usize] {
            let x_bf16: Vec<u8> = (0..(n_tok * k))
                .flat_map(|i| f32_to_bf16_bits_rne_nan_safe(((i % 13) as f32 - 6.0) * 0.25).to_le_bytes())
                .collect();
            let mut y_gpu = vec![0u8; n_tok * m * 2];
            let mut y_cpu = vec![0u8; n_tok * m * 2];
            assert_eq!(
                lsi4_exec_lm_head_funnel_plan(
                    ctx,
                    plan,
                    x_bf16.as_ptr() as *const _,
                    y_gpu.as_mut_ptr() as *mut _,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n_tok as u32,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                0
            );
            rt_cpu
                .exec_lm_head_funnel_desc(
                    &f_enc.desc,
                    f_enc.payload.as_ptr() as *const _,
                    f_enc.payload.len(),
                    None,
                    x_bf16.as_ptr() as *const _,
                    y_cpu.as_mut_ptr() as *mut _,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n_tok as u32,
                    0,
                    std::ptr::null_mut(),
                    None,
                )
                .unwrap();
            assert_eq!(y_gpu, y_cpu, "Mapped Plane-B ExactFunnel mismatch at N={}", n_tok);
        }
        lsi4_linear_plan_destroy(plan);
        lsi4_runtime_destroy(ctx);
    }
}

/// Verify adaptive outlier-capped TOPS cascade mixes `subfmt 22` (`<= 24` flat outlier words/tile)
/// and `15`-octave `subfmt 21` (`> 24` 8-octave outliers routed to `subfmt 21`) in a single
/// `HAS_FLAT_OUTLIERS` payload with `100%` bit-exact round-trip and evaluation parity.
#[test]
fn test_mixed_subfmt22_and_subfmt21_adaptive_cascade_parity() {
    use lsi4::backends::cpu::cpu_dyadic_rational_rne_gemm;
    use lsi4::runtime_exec::{
        Lsi4Runtime, Lsi4RuntimeOpts, LSI4_BACKEND_CPU, LSI4_DTYPE_AUTO, LSI4_DTYPE_BF16,
        LSI4_DTYPE_F32, LSI4_MEM_ALL_HOST,
    };
    use std::ffi::c_void;

    let (m, k) = (128usize, 1024usize);
    let mut bf16_bytes = Vec::with_capacity(m * k * 2);
    for r in 0..m {
        for c in 0..k {
            let bits: u16 = if r < 64 {
                // Rows 0..63: 7-octave body + 4 outliers per [16x64] tile -> subfmt 22
                if (c % 64) < 2 && (r % 16) < 2 {
                    if (c % 64) == 0 && (r % 16) == 0 {
                        0x8000u16 // -0.0
                    } else {
                        f32_to_bf16_bits_rne_nan_safe(2.0f32.powi(-20))
                    }
                } else {
                    let oct = ((r * 3 + c * 5) % 7) as i32;
                    let s = if ((r + c) & 1) == 0 { 1.0f32 } else { -1.0f32 };
                    let mant = 1.0f32 + (((r * 17 + c * 11) % 63) as f32) / 128.0f32;
                    f32_to_bf16_bits_rne_nan_safe(s * mant * 2.0f32.powi(-1 - oct))
                }
            } else {
                // Rows 64..127: heavy 14-octave spread (>28 elems beyond 8 octaves) + 1 subnormal outlier -> subfmt 21
                if (c % 64) == 7 && (r % 16) == 3 {
                    f32_to_bf16_bits_rne_nan_safe(2.0f32.powi(-30))
                } else {
                    let oct = ((r * 5 + c * 3) % 14) as i32;
                    let s = if ((r ^ c) & 1) == 0 { 1.0f32 } else { -1.0f32 };
                    let mant = 1.0f32 + (((r * 13 + c * 29) % 127) as f32) / 128.0f32;
                    f32_to_bf16_bits_rne_nan_safe(s * mant * 2.0f32.powi(-1 - oct))
                }
            };
            bf16_bytes.extend_from_slice(&bits.to_le_bytes());
        }
    }

    let enc = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: LSI4_DTYPE_BF16,
            role: TensorRole::LinearWeight2D,
            m_rows: m as u32,
            k_cols: k as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        },
        &bf16_bytes,
    )
    .unwrap();
    assert!(!enc.passthrough_preferred);
    assert!(
        enc.payload.len() < bf16_bytes.len(),
        "expected strict shrink: {} vs {}",
        enc.payload.len(),
        bf16_bytes.len()
    );

    let (_, ents) = parse_v3_payload_directory(&enc.payload).unwrap();
    let subfmts: Vec<u8> = ents
        .iter()
        .filter(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
        .map(|e| parse_swizzled_tile_plane_header(v3_plane_slice(&enc.payload, e).unwrap()).unwrap().subfmt)
        .collect();
    assert!(
        subfmts.contains(&TILE_SUBFMT_BF16_8OCT_11BIT)
            && subfmts.contains(&TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4),
        "expected mixed subfmt 22 + 21 buckets, got {:?}",
        subfmts
    );
    let (_, meta_hdr, _) = parse_gpu_exec_meta_from_payload(&enc.payload).unwrap().unwrap();
    assert_ne!(
        meta_hdr.meta_flags_u32 & LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS,
        0,
        "expected shared HAS_FLAT_OUTLIERS across mixed buckets"
    );

    let mut dec = Vec::new();
    decode_bitlock_v3(&enc.desc, &enc.payload, &mut dec).unwrap();
    assert_eq!(dec, bf16_bytes, "mixed subfmt 22+21 decode_bitlock_v3 not bit-exact");

    let n_tok = 2usize;
    let x_bf16: Vec<u8> = (0..(n_tok * k))
        .flat_map(|i| f32_to_bf16_bits_rne_nan_safe(((i % 13) as f32 - 6.0) * 0.25).to_le_bytes())
        .collect();
    let ref_rne = cpu_dyadic_rational_rne_gemm(
        &bf16_bytes,
        &x_bf16,
        None,
        m,
        n_tok,
        k,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_AUTO,
        LSI4_DTYPE_F32,
    );
    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();
    let mut y_cpu = vec![0.0f32; n_tok * m];
    rt_cpu
        .exec_linear_desc(
            &enc.desc,
            enc.payload.as_ptr() as *const c_void,
            enc.payload.len(),
            None,
            x_bf16.as_ptr() as *const c_void,
            y_cpu.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            n_tok as u32,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
    for i in 0..(m * n_tok) {
        let rf = f32::from_bits(ref_rne[i]);
        let tol = rf.abs() * 1e-6 + 1e-44;
        assert!(
            (y_cpu[i] - rf).abs() <= tol,
            "mixed subfmt 22+21 runtime CPU eval mismatch at {}: {} vs {}",
            i,
            y_cpu[i],
            rf
        );
    }
}

/// Verify compact row-indexed `LPB7` `Plane-B` layout (`16`-byte header, slice-relative `row_offs`,
/// `4`-byte-aligned `blk_len_m1`, zero `sub16_hdr`), physical-tail `Plane-B` (`V3TailPartition`),
/// conservative upward-rounded `row_err` under `BFP24` activation slicing, bit-exact round-trip,
/// and CPU runtime `ExactFunnel` + embedding gather execution across `BF16`, `FP16`, and `FP32`.
#[test]
fn test_compact_lpb7_row_indexed_exact_funnel_and_physical_tail_all_float_dtypes() {
    use lsi4::codec::{
        decode_funnel_plane_b_row_f64, is_split3_plane_b, payload_has_split3_plane_b,
        LSI4_FUNNEL_PLANE_B_RESIDUAL_MAGIC,
    };
    use lsi4::common::gpu_abi_layout::{
        LSI4_EXEC_META_FLAG_HAS_ROW_ERR_NEXTUP, PLANE_ID_GPU_EXEC_META,
    };
    use lsi4::runtime_exec::{
        Lsi4Runtime, Lsi4RuntimeOpts, LSI4_BACKEND_CPU, LSI4_DTYPE_BF16, LSI4_DTYPE_F16,
        LSI4_DTYPE_F32, LSI4_DTYPE_I64, LSI4_MEM_ALL_HOST,
    };
    use std::ffi::c_void;

    let m = 1024usize;
    let k = 512usize;
    let bpr = k / 64;
    let total_b64 = m * bpr;
    let expected_blk_len_off = 16 + 4 * (m + 1);
    let expected_row0_off = expected_blk_len_off + ((total_b64 + 3) & !3);
    const OCT_DIST: [u64; 8] = [0, 0, 0, 1, 1, 1, 2, 3];

    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();

    for (dtype, raw_dt) in [
        (DtypeCode::BF16, LSI4_DTYPE_BF16),
        (DtypeCode::F16, LSI4_DTYPE_F16),
        (DtypeCode::F32, LSI4_DTYPE_F32),
    ] {
        let elem_w = dtype.elem_byte_width();
        let mut raw = vec![0u8; m * k * elem_w];
        for r in 0..m {
            for c in 0..k {
                let idx = r * k + c;
                let bits: u64 = if r == 7 {
                    0
                } else if r < 32 && idx % 251 == 0 {
                    match dtype {
                        DtypeCode::F32 => 0x8000_0000,
                        _ => 0x8000,
                    }
                } else if r < 32 && idx % 311 == 0 {
                    match dtype {
                        DtypeCode::F32 => 0x0000_0123,
                        _ => 0x0015,
                    }
                } else if r < 32 && idx % 397 == 0 {
                    match dtype {
                        DtypeCode::BF16 => 0x0080 | ((idx as u64) & 0x7F),
                        DtypeCode::F16 => 0x0400 | ((idx as u64) & 0x3FF),
                        DtypeCode::F32 => 0x0080_0000 | ((idx as u64) & 0x7F_FFFF),
                        _ => unreachable!(),
                    }
                } else {
                    let sign = ((idx.wrapping_mul(17) >> 3) & 1) as u64;
                    let oct = if r >= 32 {
                        OCT_DIST[c & 7]
                    } else {
                        ((c * 5 + r * 3) % 6) as u64
                    };
                    match dtype {
                        DtypeCode::BF16 => {
                            let exp = 124u64 - oct;
                            let mant = ((idx.wrapping_mul(37)) & 0x7F) as u64;
                            (sign << 15) | (exp << 7) | mant
                        }
                        DtypeCode::F16 => {
                            let exp = 14u64 - oct;
                            let mant = ((idx.wrapping_mul(53)) & 0x3FF) as u64;
                            (sign << 15) | (exp << 10) | mant
                        }
                        DtypeCode::F32 => {
                            let exp = 124u64 - oct;
                            let mant = ((idx.wrapping_mul(2_654_435_761)) & 0x7F_FFFF) as u64;
                            (sign << 31) | (exp << 23) | mant
                        }
                        _ => unreachable!(),
                    }
                };
                match elem_w {
                    2 => raw[idx * 2..idx * 2 + 2].copy_from_slice(&(bits as u16).to_le_bytes()),
                    4 => raw[idx * 4..idx * 4 + 4].copy_from_slice(&(bits as u32).to_le_bytes()),
                    _ => unreachable!(),
                }
            }
        }

        for &(strict, companion_flags) in &[(true, 0u16), (false, DESC_FLAG_HAS_QZEROS)] {
            let spec = BitLockV3EncodeSpec {
                role: TensorRole::EmbedOrTiedLmHead,
                native_dtype: dtype,
                activation_dtype: raw_dt,
                m_rows: m as u32,
                k_cols: k as u32,
                bitwise_strict: strict,
                enable_exact_funnel: true,
                tied_embed_lm_head: false,
                companion_flags,
                ..BitLockV3EncodeSpec::default()
            };
            let enc = encode_bitlock_v3(&spec, &raw).unwrap();
            assert!(!enc.passthrough_preferred);
            assert!(
                enc.payload.len() < raw.len(),
                "expected strict compression for {:?} strict={}: {} >= {}",
                dtype,
                strict,
                enc.payload.len(),
                raw.len()
            );
            assert!(payload_has_split3_plane_b(&enc.payload));
            if companion_flags != 0 {
                assert_ne!(enc.desc.flags & DESC_FLAG_HAS_W_SUM, 0);
            }

            // 1. Verify `V3TailPartition`: `Plane-B` sits strictly last at `b_off`, after `Plane-A`,
            //    `RowEnvelope`, optional `W_SUM`, and `PLANE_ID_GPU_EXEC_META`.
            let (_hdr, entries) = parse_v3_payload_directory(&enc.payload).unwrap();
            let pb_idx = entries
                .iter()
                .position(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) != 0)
                .expect("missing LPB7 Plane-B");
            assert_eq!(pb_idx, entries.len() - 1, "Plane-B must be the very last physical plane");
            let pb = &entries[pb_idx];
            let b_off = pb.offset_u32 as usize;
            assert_eq!(b_off % 4, 0);
            assert!(entries[..pb_idx].iter().any(|e| e.tier_id == PLANE_TIER_ROW_ENVELOPE));
            assert!(entries[..pb_idx].iter().any(|e| e.tier_id == PLANE_ID_GPU_EXEC_META));
            if companion_flags != 0 {
                assert!(entries[..pb_idx].iter().any(|e| e.tier_id == PLANE_TIER_W_SUM));
            }
            for e in &entries[..pb_idx] {
                assert_eq!(e.plane_flags & PLANE_FLAG_PLANE_B, 0);
                assert!(
                    (e.offset_u32 as usize) + (e.byte_len_u32 as usize) <= b_off,
                    "non-Plane-B entry {:?} crossed b_off={}",
                    e,
                    b_off
                );
            }

            // Verify VRAM prefix `enc.payload[..b_off]` retains 100% of `PLANE_ID_GPU_EXEC_META`.
            let (meta_off, meta_hdr, meta_slice) =
                parse_gpu_exec_meta_from_payload(&enc.payload[..b_off])
                    .unwrap()
                    .expect("VRAM prefix [..b_off] must contain complete Lsi4GpuExecMeta");
            assert!(meta_off + meta_slice.len() <= b_off);
            assert_eq!(meta_hdr.plane_b_entries_mask_u32, 1u32 << pb_idx);
            assert_ne!(meta_hdr.meta_flags_u32 & LSI4_EXEC_META_FLAG_HAS_ROW_ERR_NEXTUP, 0);
            assert_eq!(meta_hdr.row_err_count_u32 as usize, m);

            // 2. Verify frozen compact `LPB7` binary structure (`0` `sub16_hdr`).
            let pb_s = v3_plane_slice(&enc.payload, pb).unwrap();
            assert!(is_split3_plane_b(pb_s));
            assert_eq!(pb_s.len() % 4, 0);
            assert_eq!(
                u32::from_le_bytes(pb_s[0..4].try_into().unwrap()),
                LSI4_FUNNEL_PLANE_B_RESIDUAL_MAGIC
            );
            assert_eq!(u32::from_le_bytes(pb_s[4..8].try_into().unwrap()) as usize, m);
            assert_eq!(u32::from_le_bytes(pb_s[8..12].try_into().unwrap()) as usize, bpr);
            assert_eq!(u32::from_le_bytes(pb_s[12..16].try_into().unwrap()), 0);

            let row0 = u32::from_le_bytes(pb_s[16..20].try_into().unwrap()) as usize;
            let row_end = u32::from_le_bytes(
                pb_s[16 + m * 4..20 + m * 4].try_into().unwrap(),
            ) as usize;
            assert_eq!(row0, expected_row0_off);
            assert_eq!(row_end, pb_s.len());
            for &pad_b in &pb_s[expected_blk_len_off + total_b64..expected_row0_off] {
                assert_eq!(pad_b, 0);
            }
            let mut min_lm1 = u8::MAX;
            let mut max_lm1 = 0u8;
            for r in 0..m {
                let ro0 = u32::from_le_bytes(
                    pb_s[16 + r * 4..20 + r * 4].try_into().unwrap(),
                ) as usize;
                let ro1 = u32::from_le_bytes(
                    pb_s[20 + r * 4..24 + r * 4].try_into().unwrap(),
                ) as usize;
                let mut row_sum = 0usize;
                for cb in 0..bpr {
                    let lm1 = pb_s[expected_blk_len_off + r * bpr + cb];
                    assert!(lm1 >= 7, "blk_len_m1 must represent >= 8 bytes, got {}", lm1);
                    min_lm1 = min_lm1.min(lm1);
                    max_lm1 = max_lm1.max(lm1);
                    row_sum += (lm1 as usize) + 1;
                }
                if r + 1 < m {
                    assert_eq!(ro1 - ro0, row_sum, "contiguous row stride mismatch at r={}", r);
                } else {
                    let pad_tail = ro1 - (ro0 + row_sum);
                    assert!(pad_tail <= 3);
                    for &tb in &pb_s[ro0 + row_sum..ro1] {
                        assert_eq!(tb, 0);
                    }
                }
            }
            assert!(
                min_lm1 < max_lm1,
                "expected variable per-block residual byte lengths for {:?}, got uniform {}",
                dtype,
                min_lm1
            );

            // 3. Verify conservative upward-rounded `row_err` bound under `BFP24` activation slicing.
            let pa = entries
                .iter()
                .find(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
                .unwrap();
            let pa_s = v3_plane_slice(&enc.payload, pa).unwrap();
            let pa_hdr = parse_swizzled_tile_plane_header(pa_s).unwrap();
            let mut expected = raw.clone();
            if !strict {
                canonical_neg_zero_flush(dtype, &mut expected);
            }
            let w_full_f64 = decode_elements_to_f64(dtype, &expected);
            let re_off = meta_hdr.row_err_off_u32 as usize;
            let row_err_slice: &[f32] =
                bytemuck::cast_slice(&meta_slice[re_off..re_off + m * 4]);
            let mut x_f64 = vec![0.0f64; k];
            let mut x_bfp24 = vec![0.0f64; k];
            let mut x_sq = 0.0f64;
            let mut x_abs_max = 0.0f64;
            for c in 0..k {
                let xv = (((c * 13 + 5) % 29) as f32 - 14.0) * 0.1375f32;
                x_f64[c] = xv as f64;
                x_sq += x_f64[c] * x_f64[c];
                x_abs_max = x_abs_max.max(x_f64[c].abs());
            }
            let x_l2 = x_sq.sqrt();
            let x_exp = (x_abs_max as f32).log2().floor() as i32;
            let bfp24_step = 2.0f64.powi(x_exp - 22);
            for c in 0..k {
                x_bfp24[c] = (x_f64[c] / bfp24_step).trunc() * bfp24_step;
            }
            for check_r in [0usize, 7, 15, 33, 511, 1023] {
                let tile_m = check_r / 16;
                let lane_m = check_r % 16;
                let mut dot_pa = 0.0f64;
                for cb in 0..bpr {
                    let tile_idx = tile_m * bpr + cb;
                    let w_pa_tile =
                        decode_swizzled_tile_rows_f64(pa_s, &pa_hdr, tile_idx, dtype, DtypeCode::I8)
                            .unwrap();
                    for j in 0..64 {
                        dot_pa += w_pa_tile[lane_m][j] * x_bfp24[cb * 64 + j];
                    }
                }
                let mut dot_exact = 0.0f64;
                for c in 0..k {
                    dot_exact += w_full_f64[check_r * k + c] * x_f64[c];
                }
                let actual_err = (dot_exact - dot_pa).abs();
                let cert_bound = (row_err_slice[check_r] as f64) * x_l2;
                assert!(
                    actual_err <= cert_bound,
                    "row_err underestimated BFP24 + Plane-A gap at r={} ({:?}): {} > {}",
                    check_r,
                    dtype,
                    actual_err,
                    cert_bound
                );
            }

            // 4. Verify `0`-bit round-trip across descriptor, dtype, and row-indexed decoders.
            let mut dec = Vec::new();
            decode_bitlock_v3(&enc.desc, &enc.payload, &mut dec).unwrap();
            assert_eq!(dec, expected);
            let mut dec2 = Vec::new();
            decode_bitlock_v3_with_dtype(dtype, m * k, 0, &enc.payload, &mut dec2).unwrap();
            assert_eq!(dec2, expected);
            let mut row_f64 = vec![0.0f64; k];
            for check_r in [0usize, 7, 33, 511, 1023] {
                decode_funnel_plane_b_row_f64(dtype, pa_s, pb_s, m, k, check_r, &mut row_f64)
                    .unwrap();
                for c in 0..k {
                    assert_eq!(row_f64[c].to_bits(), w_full_f64[check_r * k + c].to_bits());
                }
            }

            // 5. Verify CPU runtime `exec_lm_head_funnel_desc` (`N = 1` & `N = 4`) and `exec_embed_desc`!
            if companion_flags == 0 {
                for &n_tok in &[1usize, 4usize] {
                    let mut x_f32 = Vec::with_capacity(n_tok * k);
                    let mut x_oracle = Vec::with_capacity(n_tok * k);
                    for i in 0..(n_tok * k) {
                        let xv = (((i * 11 + n_tok) % 23) as f32 - 11.0) * 0.0625f32;
                        x_f32.push(xv);
                        x_oracle.push(xv as f64);
                    }
                    let y_ref = matmul_f64_oracle(&x_oracle, &w_full_f64, n_tok, m, k);
                    let mut y_cpu = vec![0.0f32; n_tok * m];
                    let mut n_surv = 0u64;
                    rt_cpu
                        .exec_lm_head_funnel_desc(
                            &enc.desc,
                            enc.payload.as_ptr() as *const c_void,
                            enc.payload.len(),
                            None,
                            x_f32.as_ptr() as *const c_void,
                            y_cpu.as_mut_ptr() as *mut c_void,
                            LSI4_DTYPE_F32,
                            LSI4_DTYPE_F32,
                            n_tok as u32,
                            LSI4_MEM_ALL_HOST,
                            std::ptr::null_mut(),
                            Some(&mut n_surv),
                        )
                        .unwrap();
                    for b_i in 0..n_tok {
                        let base = b_i * m;
                        let ref_top1 = (0..m)
                            .max_by(|&a, &b| y_ref[base + a].total_cmp(&y_ref[base + b]))
                            .unwrap();
                        let cpu_top1 = (0..m)
                            .max_by(|&a, &b| y_cpu[base + a].total_cmp(&y_cpu[base + b]))
                            .unwrap();
                        assert_eq!(cpu_top1, ref_top1, "Top-1 mismatch for {:?} N={}", dtype, n_tok);
                        let rf = y_ref[base + ref_top1] as f32;
                        let tol = rf.abs() * 1e-6 + 1e-6;
                        assert!(
                            (y_cpu[base + cpu_top1] - rf).abs() <= tol,
                            "Top-1 logit drift for {:?}: {} vs {}",
                            dtype,
                            y_cpu[base + cpu_top1],
                            rf
                        );
                    }
                }

                let tok_ids: [i64; 5] = [0, 7, 33, 511, 1023];
                let mut emb_out = vec![0u8; tok_ids.len() * k * elem_w];
                rt_cpu
                    .exec_embed_desc(
                        &enc.desc,
                        enc.payload.as_ptr() as *const c_void,
                        enc.payload.len(),
                        None,
                        tok_ids.as_ptr() as *const c_void,
                        LSI4_DTYPE_I64,
                        emb_out.as_mut_ptr() as *mut c_void,
                        raw_dt,
                        tok_ids.len() as u32,
                        LSI4_MEM_ALL_HOST,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                for (ti, &rid) in tok_ids.iter().enumerate() {
                    let r = rid as usize;
                    assert_eq!(
                        &emb_out[ti * k * elem_w..(ti + 1) * k * elem_w],
                        &expected[r * k * elem_w..(r + 1) * k * elem_w],
                        "LPB7 embed gather mismatch at row {} for {:?}",
                        r,
                        dtype
                    );
                }
            }
        }
    }
}

/// Verify physical-tail `Plane-B` (`V3TailPartition`) and post-reorder `blk_dir_b` offsets on
/// tied two-plane `ExactFunnel` payloads (`m = 256, k = 512`) across `BF16`, `FP16`, and `FP32`.
#[test]
fn test_two_plane_tied_head_physical_tail_plane_b_and_block_directory_offsets() {
    use lsi4::common::gpu_abi_layout::{
        LSI4_EXEC_META_FLAG_HAS_BLK_DIR_B, PLANE_ID_GPU_EXEC_META,
    };
    use lsi4::runtime_exec::{LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32};

    let (m, k) = (256usize, 512usize);
    let total_b64 = m * (k / 64);
    for (dtype, act_dt) in [
        (DtypeCode::BF16, LSI4_DTYPE_BF16),
        (DtypeCode::F16, LSI4_DTYPE_F16),
        (DtypeCode::F32, LSI4_DTYPE_F32),
    ] {
        let ew = dtype.elem_byte_width();
        let mut raw = vec![0u8; m * k * ew];
        // Leave block 0 all-zero (`0..64`) and zero every 4th lane (`25%` sparsity) so adaptive
        // indexed `Plane-B` (`HAS_BLK_DIR_B`) shrinks `BF16`, `FP16`, and `FP32` well below `native_bytes`.
        for idx in 64..(m * k) {
            if (idx & 3) == 0 {
                continue;
            }
            let sign = if (idx & 1) == 0 { 1.0f32 } else { -1.0f32 };
            let oct = ((idx * 5 + 3) % 4) as i32;
            let mant = 1.0f32 + (((idx * 37 + 11) & 0x7F) as f32) / 128.0f32;
            let v = sign * mant * 2.0f32.powi(-1 - oct);
            match dtype {
                DtypeCode::BF16 => {
                    raw[idx * 2..idx * 2 + 2]
                        .copy_from_slice(&f32_to_bf16_bits_rne_nan_safe(v).to_le_bytes());
                }
                DtypeCode::F16 => {
                    raw[idx * 2..idx * 2 + 2]
                        .copy_from_slice(&f32_to_f16_bits_rne_safe(v).to_le_bytes());
                }
                DtypeCode::F32 => {
                    let bits = v.to_bits() | ((idx as u32) & 0xFF);
                    raw[idx * 4..idx * 4 + 4].copy_from_slice(&bits.to_le_bytes());
                }
                _ => unreachable!(),
            }
        }
        let enc = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                role: TensorRole::EmbedOrTiedLmHead,
                native_dtype: dtype,
                activation_dtype: act_dt,
                m_rows: m as u32,
                k_cols: k as u32,
                bitwise_strict: true,
                enable_exact_funnel: true,
                tied_embed_lm_head: true,
                companion_flags: DESC_FLAG_HAS_QZEROS,
                ..Default::default()
            },
            &raw,
        )
        .unwrap();
        assert!(!enc.passthrough_preferred);
        assert!(enc.payload.len() < raw.len());

        let (_hdr, entries) = parse_v3_payload_directory(&enc.payload).unwrap();
        let pb_idx = entries
            .iter()
            .position(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) != 0)
            .expect("expected Plane-B on tied ExactFunnel");
        assert_eq!(pb_idx, entries.len() - 1, "Plane-B must sit at physical tail");
        let b_off = entries[pb_idx].offset_u32 as usize;
        let b_end = b_off + entries[pb_idx].byte_len_u32 as usize;
        assert_eq!(b_off % 4, 0);
        for e in &entries[..pb_idx] {
            assert!((e.offset_u32 as usize) + (e.byte_len_u32 as usize) <= b_off);
        }
        assert!(entries[..pb_idx].iter().any(|e| e.tier_id == PLANE_ID_GPU_EXEC_META));

        let (meta_off, meta_hdr, meta_slice) =
            parse_gpu_exec_meta_from_payload(&enc.payload[..b_off])
                .unwrap()
                .expect("metadata must parse from VRAM prefix [..b_off]");
        assert!(meta_off + meta_slice.len() <= b_off);
        assert_eq!(meta_hdr.plane_b_entries_mask_u32, 1u32 << pb_idx);
        assert_ne!(meta_hdr.meta_flags_u32 & LSI4_EXEC_META_FLAG_HAS_BLK_DIR_B, 0);
        let dir_b_off = meta_hdr.blk_dir_b_off_u32 as usize;
        for blk_id in 0..total_b64 {
            let word_off = dir_b_off + blk_id * 8;
            let blk_off =
                u32::from_le_bytes(meta_slice[word_off..word_off + 4].try_into().unwrap()) as usize;
            let blk_meta =
                u32::from_le_bytes(meta_slice[word_off + 4..word_off + 8].try_into().unwrap());
            if blk_id == 0 {
                assert_eq!(blk_meta, 0x3F);
            } else if blk_meta != 0x3F {
                assert!(
                    blk_off >= b_off && blk_off < b_end,
                    "blk_dir_b[{}] offset {} outside physical-tail Plane-B [{}..{})",
                    blk_id,
                    blk_off,
                    b_off,
                    b_end
                );
            }
        }

        let mut dec = Vec::new();
        decode_bitlock_v3(&enc.desc, &enc.payload, &mut dec).unwrap();
        assert_eq!(dec, raw);
    }
}

/// Verify `BF16` (`subfmt 22`) and `FP16` (`subfmt 23`) Matrix-Core cascade activation whenever
/// `stored_bytes < native_bytes`, `ExactFunnel` retention on `EmbedOrTiedLmHead`, and strict
/// tensor-boundary enforcement (`payload.len() < native_bytes`) falling back to verbatim
/// `Passthrough` or `1.0x RawMc` on incompressible unscaled and companion-scaled tensors.
#[test]
fn test_bf16_fp16_cascade_and_strict_tensor_boundary_shrink_gate() {
    use lsi4::codec::{EncodingVariant, DESC_FLAG_HAS_WEIGHT_SCALE_INV, DESC_FLAG_IS_PASSTHROUGH};
    use lsi4::runtime_exec::{LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32};

    // 1. `BF16` (`subfmt 22`) and `FP16` (`subfmt 23`) compress cleanly when `stored_bytes < native_bytes`.
    let (m, k) = (64usize, 512usize);
    let mut bf16_w = Vec::with_capacity(m * k * 2);
    let mut fp16_w = Vec::with_capacity(m * k * 2);
    for r in 0..m {
        for c in 0..k {
            let v = if (c % 64) < 2 && (r % 16) < 2 {
                if (c % 64) == 0 && (r % 16) == 0 {
                    -0.0f32
                } else {
                    2.0f32.powi(-20)
                }
            } else {
                let oct = ((r * 3 + c * 5) % 7) as i32;
                let sign = if ((r + c) & 1) == 0 { 1.0f32 } else { -1.0f32 };
                let mant = 1.0f32 + (((r * 17 + c * 11 + 1) & 0x7F) as f32) / 128.0f32;
                sign * mant * 2.0f32.powi(-1 - oct)
            };
            bf16_w.extend_from_slice(
                &if v.to_bits() == 0x8000_0000 {
                    0x8000u16
                } else {
                    f32_to_bf16_bits_rne_nan_safe(v)
                }
                .to_le_bytes(),
            );
            fp16_w.extend_from_slice(
                &if v.to_bits() == 0x8000_0000 {
                    0x8000u16
                } else {
                    f32_to_f16_bits_rne_safe(v)
                }
                .to_le_bytes(),
            );
        }
    }
    for (dtype, act_dt, raw_w, exp_subfmt) in [
        (DtypeCode::BF16, LSI4_DTYPE_BF16, &bf16_w, TILE_SUBFMT_BF16_8OCT_11BIT),
        (DtypeCode::F16, LSI4_DTYPE_F16, &fp16_w, TILE_SUBFMT_FP16_8OCT_14BIT),
    ] {
        let enc = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                role: TensorRole::LinearWeight2D,
                native_dtype: dtype,
                activation_dtype: act_dt,
                m_rows: m as u32,
                k_cols: k as u32,
                bitwise_strict: true,
                ..Default::default()
            },
            raw_w,
        )
        .unwrap();
        assert!(!enc.passthrough_preferred);
        assert!(enc.payload.len() < raw_w.len());
        let (_, ents) = parse_v3_payload_directory(&enc.payload).unwrap();
        let sw = ents
            .iter()
            .find(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
            .unwrap();
        let sh = parse_swizzled_tile_plane_header(v3_plane_slice(&enc.payload, sw).unwrap()).unwrap();
        assert_eq!(sh.subfmt, exp_subfmt);
        let mut dec = Vec::new();
        decode_bitlock_v3(&enc.desc, &enc.payload, &mut dec).unwrap();
        assert_eq!(&dec, raw_w);
    }

    // 2. Single-tile `[16 x 64]` `FP32` (`4,096 B`) with wide `15`-octave full-mantissa spread cannot
    //    fit `subfmt 16` + header + metadata inside `< 4,096 B` and must return `Passthrough` (`0` inflation!).
    let mut wide_f32 = Vec::with_capacity(16 * 64 * 4);
    for idx in 0..(16 * 64usize) {
        let sign = ((idx & 1) as u32) << 31;
        let exp = (126u32 - ((idx % 15) as u32)) << 23;
        let mant = ((idx.wrapping_mul(2_654_435_761)) as u32 & 0x7F_FFFF) | 1;
        wide_f32.extend_from_slice(&(sign | exp | mant).to_le_bytes());
    }
    let enc_f32_1tile = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            role: TensorRole::LinearWeight2D,
            native_dtype: DtypeCode::F32,
            activation_dtype: LSI4_DTYPE_F32,
            m_rows: 16,
            k_cols: 64,
            bitwise_strict: true,
            ..Default::default()
        },
        &wide_f32,
    )
    .unwrap();
    assert!(
        enc_f32_1tile.passthrough_preferred,
        "incompressible single-tile [16x64] FP32 must prefer Passthrough instead of inflating ({} vs 4096)",
        enc_f32_1tile.payload.len()
    );
    assert_eq!(enc_f32_1tile.tier_stats.stored_bytes, wide_f32.len() as u64);
    assert_ne!(enc_f32_1tile.desc.flags & DESC_FLAG_IS_PASSTHROUGH, 0);
    let mut dec_f32 = Vec::new();
    decode_bitlock_v3(&enc_f32_1tile.desc, &enc_f32_1tile.payload, &mut dec_f32).unwrap();
    assert_eq!(dec_f32, wide_f32);

    // 3. Outlier-saturated `24`-octave `BF16` (`[32 x 128]`) and companion-scaled `FP8 E4M3` (`> 24`
    //    subnormal/wide-octave elements per `[16 x 64]` tile) must fall back to `passthrough_preferred = true`
    //    (`Passthrough` or `1.0x RawMc` preserving companion flags) whenever `payload.len() >= native_bytes`.
    let mut incomp_bf16 = Vec::with_capacity(32 * 128 * 2);
    let mut incomp_fp8 = Vec::with_capacity(32 * 128);
    for idx in 0..(32 * 128usize) {
        let sign16 = ((idx & 1) as u16) << 15;
        let exp16 = (200u16 - ((idx % 32) as u16) * 4) << 7;
        let mant16 = ((idx * 37 + 1) & 0x7F) as u16;
        incomp_bf16.extend_from_slice(&(sign16 | exp16 | mant16).to_le_bytes());

        let sign8 = ((idx & 1) as u8) << 7;
        let exp8 = (14u8 - ((idx % 14) as u8)) << 3;
        let mant8 = ((idx * 5 + 1) & 0x7) as u8;
        incomp_fp8.push(sign8 | exp8 | mant8);
    }
    let enc_bf16_incomp = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            role: TensorRole::LinearWeight2D,
            native_dtype: DtypeCode::BF16,
            activation_dtype: LSI4_DTYPE_BF16,
            m_rows: 32,
            k_cols: 128,
            bitwise_strict: true,
            ..Default::default()
        },
        &incomp_bf16,
    )
    .unwrap();
    assert!(enc_bf16_incomp.passthrough_preferred);
    assert_eq!(enc_bf16_incomp.desc.encoding_variant, EncodingVariant::Passthrough as u8);
    let mut dec_bf16_incomp = Vec::new();
    decode_bitlock_v3(&enc_bf16_incomp.desc, &enc_bf16_incomp.payload, &mut dec_bf16_incomp).unwrap();
    assert_eq!(dec_bf16_incomp, incomp_bf16);

    let enc_fp8_scaled = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            role: TensorRole::LinearWeight2D,
            native_dtype: DtypeCode::F8E4M3,
            activation_dtype: LSI4_DTYPE_BF16,
            m_rows: 32,
            k_cols: 128,
            bitwise_strict: true,
            companion_flags: DESC_FLAG_HAS_WEIGHT_SCALE_INV,
            ..Default::default()
        },
        &incomp_fp8,
    )
    .unwrap();
    assert!(enc_fp8_scaled.passthrough_preferred);
    assert_ne!(enc_fp8_scaled.desc.flags & DESC_FLAG_HAS_WEIGHT_SCALE_INV, 0);
    assert_ne!(enc_fp8_scaled.desc.flags & DESC_FLAG_IS_PASSTHROUGH, 0);
    let mut dec_fp8_scaled = Vec::new();
    decode_bitlock_v3(&enc_fp8_scaled.desc, &enc_fp8_scaled.payload, &mut dec_fp8_scaled).unwrap();
    assert_eq!(dec_fp8_scaled, incomp_fp8);
}

/// Verify that two-plane `ExactFunnel` for untied `[1024, 128]` floating-point output heads
/// (`BF16`, `FP16`, `FP32`) emits zero `INT8` or `ENC_SWIZZLED_INT8` planes when
/// `DisabledDtypesMask::INT8` is set, obeys `stored_bytes <= native_bytes`, and decodes
/// 100% bit-for-bit identically to the original input bytes.
#[test]
fn v3_exact_funnel_respects_disable_int8_mask() {
    use lsi4::codec::payload_has_split3_plane_b;
    use lsi4::runtime_exec::{LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32};

    let m = 1024usize;
    let k = 128usize;
    const OCT_DIST: [u64; 8] = [0, 0, 0, 1, 1, 1, 2, 3];

    for (dtype, act_dt) in [
        (DtypeCode::BF16, LSI4_DTYPE_BF16),
        (DtypeCode::F16, LSI4_DTYPE_F16),
        (DtypeCode::F32, LSI4_DTYPE_F32),
    ] {
        let elem_w = dtype.elem_byte_width();
        let mut raw = vec![0u8; m * k * elem_w];
        for idx in 0..(m * k) {
            let sign = ((idx.wrapping_mul(17) >> 3) & 1) as u64;
            let oct = OCT_DIST[idx.wrapping_mul(13) & 7];
            let bits: u64 = match dtype {
                DtypeCode::BF16 => {
                    let exp = 124u64 - oct;
                    let mant = ((idx.wrapping_mul(37) + 1) & 0x7F) as u64;
                    (sign << 15) | (exp << 7) | mant
                }
                DtypeCode::F16 => {
                    let exp = 14u64 - oct;
                    let mant = ((idx.wrapping_mul(53) + 1) & 0x3FF) as u64;
                    (sign << 15) | (exp << 10) | mant
                }
                DtypeCode::F32 => {
                    let exp = 124u64 - oct;
                    let mant = ((idx.wrapping_mul(2_654_435_761) + 1) & 0x7F_FFFF) as u64;
                    (sign << 31) | (exp << 23) | mant
                }
                _ => unreachable!(),
            };
            match elem_w {
                2 => raw[idx * 2..idx * 2 + 2].copy_from_slice(&(bits as u16).to_le_bytes()),
                4 => raw[idx * 4..idx * 4 + 4].copy_from_slice(&(bits as u32).to_le_bytes()),
                _ => unreachable!(),
            }
        }

        // Control check: with `INT8` enabled, this tensor uses `subfmt 7` `INT8` `Plane-A` + `LPB7`.
        let base_enc = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                role: TensorRole::EmbedOrTiedLmHead,
                native_dtype: dtype,
                activation_dtype: act_dt,
                m_rows: m as u32,
                k_cols: k as u32,
                accuracy_mode: AccuracyMode::OutputReferred,
                bitwise_strict: false,
                enable_exact_funnel: true,
                tied_embed_lm_head: false,
                disabled_dtypes: DisabledDtypesMask::NONE,
                ..Default::default()
            },
            &raw,
        )
        .unwrap();
        assert!(
            payload_has_split3_plane_b(&base_enc.payload),
            "baseline {:?} control should engage subfmt 7 ExactFunnel when INT8 is enabled",
            dtype
        );

        // Under `DisabledDtypesMask::INT8`, zero `INT8` / `ENC_SWIZZLED_INT8` planes may be emitted.
        let enc = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                role: TensorRole::EmbedOrTiedLmHead,
                native_dtype: dtype,
                activation_dtype: act_dt,
                m_rows: m as u32,
                k_cols: k as u32,
                accuracy_mode: AccuracyMode::OutputReferred,
                bitwise_strict: false,
                enable_exact_funnel: true,
                tied_embed_lm_head: false,
                disabled_dtypes: DisabledDtypesMask(DisabledDtypesMask::INT8),
                ..Default::default()
            },
            &raw,
        )
        .unwrap();

        assert!(
            !payload_has_split3_plane_b(&enc.payload),
            "{:?} emitted subfmt 7 INT8 Plane-A despite DisabledDtypesMask::INT8",
            dtype
        );
        assert_eq!(
            enc.desc.tier_mask & (1u8 << (QuantTierV3::T4H64DualInt4Or8Bit as u8)),
            0,
            "{:?} tier_mask included T4 INT8 bit under DisabledDtypesMask::INT8",
            dtype
        );
        assert!(
            enc.tier_stats.stored_bytes <= enc.tier_stats.native_bytes,
            "{:?} stored_bytes {} > native_bytes {}",
            dtype,
            enc.tier_stats.stored_bytes,
            enc.tier_stats.native_bytes
        );
        let (_hdr, entries) = parse_v3_payload_directory(&enc.payload).unwrap();
        for e in &entries {
            assert_ne!(
                e.elem_dtype,
                DtypeCode::I8 as u8,
                "{:?} emitted I8 plane under DisabledDtypesMask::INT8: {:?}",
                dtype,
                e
            );
            assert_ne!(
                e.elem_dtype,
                DtypeCode::U8 as u8,
                "{:?} emitted U8 plane under DisabledDtypesMask::INT8: {:?}",
                dtype,
                e
            );
            assert_ne!(
                e.encoding,
                ENC_SWIZZLED_INT8,
                "{:?} emitted ENC_SWIZZLED_INT8 plane under DisabledDtypesMask::INT8: {:?}",
                dtype,
                e
            );
        }

        let mut dec = Vec::new();
        decode_bitlock_v3(&enc.desc, &enc.payload, &mut dec).unwrap();
        assert_eq!(
            dec, raw,
            "{:?} decoded bytes diverged under DisabledDtypesMask::INT8",
            dtype
        );
    }
}

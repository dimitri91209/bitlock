// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Exact GPU-matching BF16 sliced-activation NVFP4 kernels (`ExactMoEAcc`, scalar row dot,
//! and Gate+Up / Down tile kernels matching `moe_nvfp4_gemv_3d_exact_n1_sdot.comp` with zero loss).
//!
//! Used by: `nvfp4_cpu_kernels/{mod, exact_bf16_avx512}.rs`, hybrid CPU/GPU MoE worker pool.
//! Calls: `super::{active_cpu_isa, exact_bf16_avx512, scalar_and_lut}`,
//! `super::super::{cpu_caps, nvfp4_cpu_math, nvfp4_cpu_quant}`.

#[cfg(target_arch = "x86_64")]
use super::exact_bf16_avx512::nvfp4_8row_dot_bf16_exact_avx512_vnni;
use super::scalar_and_lut::block16_biased_dot_scalar;
use super::{active_cpu_isa, Nvfp4ExpertSlices};
#[cfg(target_arch = "x86_64")]
use super::super::cpu_caps::Nvfp4CpuIsa;
use super::super::nvfp4_cpu_math::{
    f32_bits_to_exact_dyadic, mul_bf16_exact_rne, silu_bf16_transcendental, StickyAccI64,
    E2M1_BIASED_U8,
};
use super::super::nvfp4_cpu_quant::Bf16SlicedActivation;

/// Exact `StickyAccI64` plus IEEE-754 non-finite sticky flags matching
/// `gpu_vulkan/next_gen/nvfp4/moe/moe_nvfp4_gemv_3d_exact_n1_sdot.comp`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExactMoEAcc {
    pub acc: StickyAccI64,
    pub nan: bool,
    /// `0` = finite, `+1` = `+Inf`, `-1` = `-Inf`.
    pub inf_sign: i8,
}

impl ExactMoEAcc {
    pub const ZERO: Self = Self {
        acc: StickyAccI64::ZERO,
        nan: false,
        inf_sign: 0,
    };

    #[inline]
    pub fn merge_inf(&mut self, sign: i8) {
        if self.nan || sign == 0 {
            return;
        }
        if self.inf_sign == 0 {
            self.inf_sign = sign;
        } else if self.inf_sign != sign {
            self.nan = true;
            self.inf_sign = 0;
        }
    }

    /// Apply per-expert `FP32` global scale and perform a single final `RNE` cast to `BF16`,
    /// matching `nvfp4_apply_f32_scale_sticky_i64` + `nvfp4_sticky_i64_to_bf16_rne`.
    #[inline]
    pub fn apply_f32_scale_and_to_bf16_rne(self, s2_f32_bits: u32) -> u16 {
        if self.nan {
            return 0x7FC0;
        }
        if self.inf_sign != 0 {
            return if self.inf_sign < 0 { 0xFF80 } else { 0x7F80 };
        }
        if s2_f32_bits == 0x3F80_0000 {
            return self.acc.to_bf16_rne();
        }
        match f32_bits_to_exact_dyadic(s2_f32_bits) {
            Some((neg, exp2, sig)) => self.acc.apply_dyadic_scale(neg, sig, exp2).to_bf16_rne(),
            None => 0x7FC0,
        }
    }
}

/// Exact `F8_E4M3FN` scale decode matching `nvfp4_decode_f8_e4m3_scale` in GLSL:
/// `scale = (-1)^sign_bit * sig4 * 2^(eff_exp - 10)`.
#[inline]
pub(super) const fn decode_e4m3_sig4_eff_exp(sbyte: u8) -> (bool, i32, i32) {
    let sign = (sbyte >> 7) != 0;
    let raw_exp = (sbyte >> 3) & 0x0F;
    let mant3 = sbyte & 0x07;
    if raw_exp == 0 {
        (sign, mant3 as i32, 1)
    } else if raw_exp == 0x0F && mant3 == 0x07 {
        (sign, 0, 1)
    } else {
        (sign, (8 | mant3) as i32, raw_exp as i32)
    }
}

/// Merge cold `BF16` elements for one 16-element NVFP4 group matching
/// `moe_nvfp4_gemv_3d_exact_n1_sdot.comp:218-338`.
#[inline]
pub(super) fn merge_cold_group16(
    acc: &mut ExactMoEAcc,
    packed_w8: &[u8],
    scale_sign: bool,
    scale_sig4: i32,
    scale_eff_exp: i32,
    grp_in_blk: usize,
    cold_list: &[(u8, u16)],
) {
    let lo_col = (grp_in_blk * 16) as u8;
    let hi_col = lo_col + 16;
    for &(elem_in_blk, x_bf16) in cold_list {
        if elem_in_blk < lo_col || elem_in_blk >= hi_col {
            continue;
        }
        let x_exp = (x_bf16 >> 7) & 0xFF;
        if scale_sig4 == 0 {
            if x_exp == 0xFF {
                acc.nan = true;
            }
            continue;
        }
        let elem = (elem_in_blk - lo_col) as usize;
        let w_byte = packed_w8[elem >> 1];
        let nib = if (elem & 1) == 0 {
            w_byte & 0x0F
        } else {
            (w_byte >> 4) & 0x0F
        };
        let w_twice = (E2M1_BIASED_U8[nib as usize] as i32) - 12;
        if w_twice == 0 {
            if x_exp == 0xFF {
                acc.nan = true;
            }
            continue;
        }
        let x_mant = x_bf16 & 0x7F;
        if x_exp == 0 && x_mant == 0 {
            continue;
        }
        let mut w_scaled = w_twice * scale_sig4;
        if scale_sign {
            w_scaled = -w_scaled;
        }
        if x_exp == 0xFF {
            if x_mant != 0 {
                acc.nan = true;
            } else {
                let x_neg = (x_bf16 >> 15) != 0;
                let prod_neg = (w_scaled < 0) ^ x_neg;
                acc.merge_inf(if prod_neg { -1 } else { 1 });
            }
        } else {
            let x_sig = if x_exp == 0 {
                x_mant as i64
            } else {
                (0x80u16 | x_mant) as i64
            };
            let x_e2 = if x_exp == 0 { -133 } else { (x_exp as i32) - 134 };
            let x_signed = if (x_bf16 >> 15) != 0 { -x_sig } else { x_sig };
            let term = (w_scaled as i64) * x_signed;
            acc.acc.merge_term(term, (scale_eff_exp - 11) + x_e2);
        }
    }
}

/// Exact bit-for-bit scalar row dot product over [`Bf16SlicedActivation`], matching
/// `gpu_vulkan/next_gen/nvfp4/moe/moe_nvfp4_gemv_3d_exact_n1_sdot.comp` line-for-line.
pub fn nvfp4_row_dot_bf16_exact_scalar(
    packed_w_row: &[u8],
    scales_e4m3_row: &[u8],
    act: &Bf16SlicedActivation,
) -> ExactMoEAcc {
    let mut out = ExactMoEAcc::ZERO;
    for blk in 0..act.n_blocks64 {
        let has_cold = !act.block_cold[blk].is_empty();
        if act.block_all_zero_norm[blk] && !has_cold {
            continue;
        }
        let has_b1 = act.block_has_b1[blk];
        let act_exp = act.block_act_exp[blk];
        for grp_in_blk in 0..4 {
            let g = blk * 4 + grp_in_blk;
            let (s_sign, s_sig4, s_eff_exp) = decode_e4m3_sig4_eff_exp(scales_e4m3_row[g]);
            let w_blk = &packed_w_row[g * 8..(g + 1) * 8];
            if s_sig4 == 0 {
                if has_cold {
                    merge_cold_group16(
                        &mut out,
                        w_blk,
                        s_sign,
                        0,
                        s_eff_exp,
                        grp_in_blk,
                        &act.block_cold[blk],
                    );
                }
                continue;
            }
            let wp: &[u8; 8] = w_blk.try_into().expect("8 packed bytes per NVFP4 group");
            let e0 = g * 16;
            let nb0 = g * 4;
            let dot_b0_hi = block16_biased_dot_scalar(
                wp,
                (&act.b0_hi[e0..e0 + 16]).try_into().expect("16"),
                (&act.b0_hi_nb[nb0..nb0 + 4]).try_into().expect("4"),
            );
            let dot_b0_lo = block16_biased_dot_scalar(
                wp,
                (&act.b0_lo[e0..e0 + 16]).try_into().expect("16"),
                (&act.b0_lo_nb[nb0..nb0 + 4]).try_into().expect("4"),
            );
            let mut scaled_band0 = ((dot_b0_hi << 8) + dot_b0_lo) * s_sig4;
            if s_sign {
                scaled_band0 = -scaled_band0;
            }
            if has_b1 {
                let dot_b1_hi = block16_biased_dot_scalar(
                    wp,
                    (&act.b1_hi[e0..e0 + 16]).try_into().expect("16"),
                    (&act.b1_hi_nb[nb0..nb0 + 4]).try_into().expect("4"),
                );
                let dot_b1_lo = block16_biased_dot_scalar(
                    wp,
                    (&act.b1_lo[e0..e0 + 16]).try_into().expect("16"),
                    (&act.b1_lo_nb[nb0..nb0 + 4]).try_into().expect("4"),
                );
                let mut scaled_band1 = ((dot_b1_hi << 8) + dot_b1_lo) * s_sig4;
                if s_sign {
                    scaled_band1 = -scaled_band1;
                }
                let sum64 = ((scaled_band0 as i64) << 8) + (scaled_band1 as i64);
                if sum64 != 0 {
                    out.acc.merge_term(sum64, s_eff_exp + act_exp - 160);
                }
            } else if scaled_band0 != 0 {
                out.acc
                    .merge_term(scaled_band0 as i64, s_eff_exp + act_exp - 152);
            }
            if has_cold {
                merge_cold_group16(
                    &mut out,
                    w_blk,
                    s_sign,
                    s_sig4,
                    s_eff_exp,
                    grp_in_blk,
                    &act.block_cold[blk],
                );
            }
        }
    }
    out
}

/// Exact GPU-matching Gate + Up tile kernel writing `h_bf16 = silu(g) * u` (`0` quantization loss).
pub fn gu_tile_bf16_exact_into_raw(
    expert: &Nvfp4ExpertSlices<'_>,
    act: &Bf16SlicedActivation,
    row0: usize,
    row_count: usize,
    h_bf16_out: &mut [u16],
) -> Result<(), String> {
    if row0 + row_count > expert.inter_dim || h_bf16_out.len() < row_count {
        return Err(format!(
            "gu_tile_bf16_exact_into_raw: invalid tile [{}, {}) for inter_dim={}",
            row0,
            row0 + row_count,
            expert.inter_dim
        ));
    }
    let w_stride = expert.hidden_dim / 2;
    let s_stride = expert.hidden_dim / 16;
    let isa = active_cpu_isa();
    let gate_s2 = expert.scales.gate_s2_f32_bits;
    let up_s2 = expert.scales.up_s2_f32_bits;
    let mut i = 0usize;

    #[cfg(target_arch = "x86_64")]
    {
        let use_avx512 = isa == Nvfp4CpuIsa::Avx512Vnni
            && act.n_blocks64 >= 2
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vbmi")
            && std::is_x86_feature_detected!("avx512vnni");
        if use_avx512 {
            let mut g8 = [ExactMoEAcc::ZERO; 8];
            let mut u8_acc = [ExactMoEAcc::ZERO; 8];
            while i + 8 <= row_count {
                let r = row0 + i;
                unsafe {
                    nvfp4_8row_dot_bf16_exact_avx512_vnni(
                        expert.gate_packed_w.as_ptr().add(r * w_stride),
                        w_stride,
                        expert.gate_scales_e4m3.as_ptr().add(r * s_stride),
                        s_stride,
                        act,
                        &mut g8,
                    );
                    nvfp4_8row_dot_bf16_exact_avx512_vnni(
                        expert.up_packed_w.as_ptr().add(r * w_stride),
                        w_stride,
                        expert.up_scales_e4m3.as_ptr().add(r * s_stride),
                        s_stride,
                        act,
                        &mut u8_acc,
                    );
                }
                for lane in 0..8 {
                    let g_b = g8[lane].apply_f32_scale_and_to_bf16_rne(gate_s2);
                    let u_b = u8_acc[lane].apply_f32_scale_and_to_bf16_rne(up_s2);
                    h_bf16_out[i + lane] = mul_bf16_exact_rne(silu_bf16_transcendental(g_b), u_b);
                }
                i += 8;
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = isa;

    while i < row_count {
        let r = row0 + i;
        let g = nvfp4_row_dot_bf16_exact_scalar(
            &expert.gate_packed_w[r * w_stride..(r + 1) * w_stride],
            &expert.gate_scales_e4m3[r * s_stride..(r + 1) * s_stride],
            act,
        );
        let u = nvfp4_row_dot_bf16_exact_scalar(
            &expert.up_packed_w[r * w_stride..(r + 1) * w_stride],
            &expert.up_scales_e4m3[r * s_stride..(r + 1) * s_stride],
            act,
        );
        let g_b = g.apply_f32_scale_and_to_bf16_rne(gate_s2);
        let u_b = u.apply_f32_scale_and_to_bf16_rne(up_s2);
        h_bf16_out[i] = mul_bf16_exact_rne(silu_bf16_transcendental(g_b), u_b);
        i += 1;
    }
    Ok(())
}

/// Exact GPU-matching Down projection tile kernel over [`Bf16SlicedActivation`] (`0` loss).
pub fn down_tile_bf16_exact_into_slice(
    expert: &Nvfp4ExpertSlices<'_>,
    hidden_act: &Bf16SlicedActivation,
    row0: usize,
    row_count: usize,
    out_slice: &mut [u16],
) -> Result<(), String> {
    if row0 + row_count > expert.hidden_dim || out_slice.len() < row_count {
        return Err(format!(
            "down_tile_bf16_exact_into_slice: invalid tile [{}, {}) for hidden_dim={}",
            row0,
            row0 + row_count,
            expert.hidden_dim
        ));
    }
    let w_stride = expert.inter_dim / 2;
    let s_stride = expert.inter_dim / 16;
    let isa = active_cpu_isa();
    let down_s2 = expert.scales.down_s2_f32_bits;
    let mut i = 0usize;

    #[cfg(target_arch = "x86_64")]
    {
        let use_avx512 = isa == Nvfp4CpuIsa::Avx512Vnni
            && hidden_act.n_blocks64 >= 2
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vbmi")
            && std::is_x86_feature_detected!("avx512vnni");
        if use_avx512 {
            let mut d8 = [ExactMoEAcc::ZERO; 8];
            while i + 8 <= row_count {
                let r = row0 + i;
                unsafe {
                    nvfp4_8row_dot_bf16_exact_avx512_vnni(
                        expert.down_packed_w.as_ptr().add(r * w_stride),
                        w_stride,
                        expert.down_scales_e4m3.as_ptr().add(r * s_stride),
                        s_stride,
                        hidden_act,
                        &mut d8,
                    );
                }
                for lane in 0..8 {
                    out_slice[i + lane] = d8[lane].apply_f32_scale_and_to_bf16_rne(down_s2);
                }
                i += 8;
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = isa;

    while i < row_count {
        let r = row0 + i;
        let d = nvfp4_row_dot_bf16_exact_scalar(
            &expert.down_packed_w[r * w_stride..(r + 1) * w_stride],
            &expert.down_scales_e4m3[r * s_stride..(r + 1) * s_stride],
            hidden_act,
        );
        out_slice[i] = d.apply_f32_scale_and_to_bf16_rne(down_s2);
        i += 1;
    }
    Ok(())
}

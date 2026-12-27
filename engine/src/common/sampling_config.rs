// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Single canonical sampling configuration, 4-tier checkpoint-default resolver, pure-integer Q30
//! probability math, C-ABI binary structs (`16 B` / `120 B` / `168 B`), and CPU reference sampler (`Core Rules 1, 2, 4, 13 & 14`).
//!
//! Resolves per-checkpoint sampling and special-token defaults once at load/inspect time (`0` tensor
//! payload reads) in strict 4-tier precedence:
//! `generation_config.json -> .safetensors __metadata__ (bare keys, then bitlock.sampling.*) -> config.json (text_config, then root) -> tokenizer_config.json (EOS/BOS fallback) -> safe deterministic defaults`.
//!
//! All Q30 rounding, normalization, and rejection math uses exact integer arithmetic (`0` `f64`),
//! backed formally by `proofs/BitLock/UniversalStochasticSamplingSpec.lean`.
//!
//! Used by: `crate::next_gen_codec`, `crate::next_gen_runtime`, `crate::runtime`, `crate::serve`,
//! `crate::cli`, and C-ABI / Python bindings.
//! Calls: `crate::common::prng::{universal_rng_uniform_q30, SAMPLING_RNG_STREAM_TOKEN_PICK}`,
//! `crate::common::safetensors_header::read_safetensors_header_from_file`.

use crate::common::prng::{universal_rng_uniform_q30, SAMPLING_RNG_STREAM_TOKEN_PICK};
use crate::common::safetensors_header::read_safetensors_header_from_file;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;

/// Exact Q30 probability denominator (`2^30`, matching `UniversalStochasticSamplingSpec.Q30_ONE`).
pub const SAMPLING_Q30_ONE: u32 = 1u32 << 30;

/// Maximum EOS stop-token IDs embedded directly in the `128 B` GPU `SamplingControlBlock`.
pub const MAX_DEVICE_EOS_TOKEN_IDS: usize = 8;

/// Default fallback `max_new_tokens` when neither checkpoint metadata nor caller specifies one.
pub const DEFAULT_MAX_NEW_TOKENS: usize = 2048;

/// GPU `SamplingControlBlock` flag bits (`word 10`, shared with `gpu_vulkan/common/stochastic_verify_common.glsl`).
pub const SCTRL_FLAG_HAS_LOGIT_BIAS: u32 = 1u32 << 0;
pub const SCTRL_FLAG_HAS_PENALTIES: u32 = 1u32 << 1;
pub const SCTRL_FLAG_DOWNWARD_PENALTIES: u32 = 1u32 << 2;
pub const SCTRL_FLAG_POINT_MASS_ARGMAX: u32 = 1u32 << 3;
pub const SCTRL_FLAG_HAS_FREQ_PENALTY: u32 = 1u32 << 4;

/// C-ABI `BitLockSamplingOptions::override_flags` bitmask constants (`include/bitlock_sampling_abi.h`).
pub const BITLOCK_SAMPLING_OVERRIDE_TEMPERATURE: u32 = 1u32 << 0;
pub const BITLOCK_SAMPLING_OVERRIDE_TOP_P: u32 = 1u32 << 1;
pub const BITLOCK_SAMPLING_OVERRIDE_TOP_K: u32 = 1u32 << 2;
pub const BITLOCK_SAMPLING_OVERRIDE_MIN_P: u32 = 1u32 << 3;
pub const BITLOCK_SAMPLING_OVERRIDE_REPETITION_PENALTY: u32 = 1u32 << 4;
pub const BITLOCK_SAMPLING_OVERRIDE_FREQUENCY_PENALTY: u32 = 1u32 << 5;
pub const BITLOCK_SAMPLING_OVERRIDE_PRESENCE_PENALTY: u32 = 1u32 << 6;
pub const BITLOCK_SAMPLING_OVERRIDE_SEED: u32 = 1u32 << 7;
pub const BITLOCK_SAMPLING_OVERRIDE_USE_GRAPH: u32 = 1u32 << 8;
pub const BITLOCK_SAMPLING_OVERRIDE_USE_SELF_SPEC: u32 = 1u32 << 9;
pub const BITLOCK_SAMPLING_FLAG_IGNORE_EOS: u32 = 1u32 << 16;

/// C-ABI finish-reason codes (`include/bitlock_sampling_abi.h`).
pub const BITLOCK_FINISH_REASON_LENGTH: u32 = 0;
pub const BITLOCK_FINISH_REASON_STOP: u32 = 1;
pub const BITLOCK_FINISH_REASON_ABORT: u32 = 2;

/// Provenance tier codes encoded into 4-bit nibbles of `CheckpointSamplingDefaults::source_tier_mask`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SamplingDefaultSource {
    Default = 0,
    GenerationConfig = 1,
    SafetensorsMetadata = 2,
    ConfigJson = 3,
    TokenizerConfig = 4,
}

impl SamplingDefaultSource {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::GenerationConfig => "generation_config.json",
            Self::SafetensorsMetadata => "safetensors.__metadata__",
            Self::ConfigJson => "config.json",
            Self::TokenizerConfig => "tokenizer_config.json",
        }
    }
}

/// Exact IEEE-754 `FP32` -> `Q30` (`[0, 2^30]`) round-to-nearest-even using pure `u32` bit shifts
/// (`0` float ops, `0` `f64`).
///
/// Backed by `UniversalStochasticSamplingSpec.{fp32ProbToQ30Rne_bounds, fp32ProbToQ30Rne_subnormal_cutoff_zero, fp32ProbToQ30Rne_exp96_boundary_exact, rneShiftRight_nearest_even_spec}`.
#[inline]
pub const fn f32_prob_bits_to_q30_rne(bits: u32) -> u32 {
    if (bits & 0x7FFF_FFFF) == 0 || (bits >> 31) != 0 {
        return 0;
    }
    let exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF && mant != 0 {
        return 0; // NaN -> 0 (matches `sample_logits_common.glsl` across all 2^32 u32 inputs)
    }
    if exp >= 127 {
        return SAMPLING_Q30_ONE;
    }
    if exp <= 95 {
        return 0; // < 2^-31 => prob * 2^30 < 0.5
    }
    let sig24 = 0x0080_0000 | mant;
    if exp >= 120 {
        return sig24 << (exp - 120); // exact integer in [2^23, 2^30 - 64]
    }
    let shift = 120 - exp; // 1..=24 (exp=96 => shift=24: mant==0 is exact 0.5 tie -> even 0)
    let q = sig24 >> shift;
    let rem = sig24 & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    let round_up = (rem > half) || (rem == half && (q & 1) != 0);
    q + (round_up as u32)
}

/// Canonicalize `-0.0f32` (`0x8000_0000`) to `+0.0f32` (`0x0000_0000`).
#[inline]
pub const fn canonicalize_f32_zero_bits(bits: u32) -> u32 {
    if (bits & 0x7FFF_FFFF) == 0 {
        0
    } else {
        bits
    }
}

/// Host-precomputed `1.0f32 / val` for `val > 0`, clamped to `f32::MAX` (`0x7F7F_FFFF`) when
/// `val <= 2^-127` so subnormal positive temperatures or penalties never produce `+Inf`
/// (`0.0 * Inf = NaN` impossible).
#[inline]
pub fn safe_positive_inv_f32_bits(val: f32) -> u32 {
    let bits = val.to_bits();
    if (bits & 0x7FFF_FFFF) == 0 || (bits >> 31) != 0 {
        return 0;
    }
    let inv = 1.0f32 / val;
    if inv.is_finite() {
        inv.to_bits()
    } else {
        0x7F7F_FFFFu32
    }
}

/// Order-preserving unsigned `u32` key for IEEE-754 `FP32` bits matching `sample_logits_common.glsl`:
/// maps `NaN` / `-Inf` to `0u` and canonicalizes `-0.0` to `+0.0`.
#[inline]
pub const fn fp32_to_ordered_u32(bits: u32) -> u32 {
    let exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF && (mant != 0 || (bits >> 31) != 0) {
        return 0;
    }
    let clean = canonicalize_f32_zero_bits(bits);
    let mask = (((clean as i32) >> 31) as u32) | 0x8000_0000u32;
    clean ^ mask
}

/// Inverse of `fp32_to_ordered_u32`: recovers IEEE-754 `FP32` bits (`0u` -> `-Inf`).
#[inline]
pub const fn ordered_u32_to_fp32_bits(ord: u32) -> u32 {
    if ord == 0 {
        return 0xFF80_0000u32;
    }
    let mask = if (ord & 0x8000_0000u32) != 0 {
        0x8000_0000u32
    } else {
        0xFFFF_FFFFu32
    };
    ord ^ mask
}

/// Normalize unnormalized non-negative Q30 weights so the returned vector sums to `2^30`
/// identically by absorbing the floor-scaling remainder into `leader_idx`
/// (`UniversalStochasticSamplingSpec.q30_argmax_remainder_exact`).
pub fn normalize_weights_q30(weights_q30: &[u32], leader_idx: usize) -> Vec<u32> {
    let total: u64 = weights_q30.iter().map(|&w| w as u64).sum();
    if weights_q30.is_empty() || total == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(weights_q30.len());
    let mut sum_floor: u64 = 0;
    for &w in weights_q30 {
        let q = (((w as u64) << 30) / total) as u32;
        sum_floor += q as u64;
        out.push(q);
    }
    let rem = (SAMPLING_Q30_ONE as u64).saturating_sub(sum_floor) as u32;
    let target_idx = leader_idx.min(out.len() - 1);
    out[target_idx] = out[target_idx].saturating_add(rem);
    out
}

/// Exact coupled Leviathan/Chen rejection step in pure `u64` Q30 arithmetic:
/// accepts `draft_idx` iff `u_accept_q30 * q_q30[draft_idx] < (p_q30[draft_idx] << 30)`
/// (both sides `<= 2^60`). On reject, resamples from `max(0, p_q30 - q_q30)` using exact
/// cross-multiplication (accepting `draft_idx` when `Z_res == 0`).
///
/// Backed by `UniversalStochasticSamplingSpec.{speculative_rejection_sampling_distribution_exact, q30_accept_cross_mul_fits_u64}`.
/// Returns `(accepted, emitted_vocab_idx)`.
pub fn verify_coupled_q30(
    draft_idx: usize,
    target_p_q30: &[u32],
    draft_q_q30: &[u32],
    u_accept_q30: u32,
    u_resid_q30: u32,
) -> (bool, usize) {
    debug_assert_eq!(target_p_q30.len(), draft_q_q30.len());
    if target_p_q30.is_empty() || draft_idx >= target_p_q30.len() {
        return (false, 0);
    }
    let p_d = target_p_q30[draft_idx] as u64;
    let q_d = draft_q_q30[draft_idx] as u64;
    if (u_accept_q30 as u64) * q_d < (p_d << 30) {
        return (true, draft_idx);
    }
    let z_res: u64 = target_p_q30
        .iter()
        .zip(draft_q_q30.iter())
        .map(|(&p, &q)| p.saturating_sub(q) as u64)
        .sum();
    if z_res == 0 {
        return (true, draft_idx);
    }
    let rhs = (u_resid_q30 as u64) * z_res;
    let mut cum: u64 = 0;
    let mut last_pos = draft_idx;
    for (idx, (&p, &q)) in target_p_q30.iter().zip(draft_q_q30.iter()).enumerate() {
        let r = p.saturating_sub(q) as u64;
        if r == 0 {
            continue;
        }
        last_pos = idx;
        cum += r;
        if (cum << 30) > rhs {
            return (false, idx);
        }
    }
    (false, last_pos)
}

/// Exact `16`-byte signed base-10 rational decimal (`value = mantissa / 10^scale`, `0` binary float rounding).
///
/// Matches `BitLockDecimal` in `include/bitlock_sampling_abi.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SamplingDecimal {
    pub mantissa: i64,
    pub scale: u32,
    pub reserved_zero: u32,
}

impl SamplingDecimal {
    pub const MAX_MANTISSA: i64 = 1_000_000_000_000_000_000;
    pub const MAX_SCALE: u32 = 45;

    pub const ZERO: Self = Self {
        mantissa: 0,
        scale: 0,
        reserved_zero: 0,
    };
    pub const ONE: Self = Self {
        mantissa: 1,
        scale: 0,
        reserved_zero: 0,
    };
    pub const TWO: Self = Self {
        mantissa: 2,
        scale: 0,
        reserved_zero: 0,
    };
    pub const NEG_TWO: Self = Self {
        mantissa: -2,
        scale: 0,
        reserved_zero: 0,
    };
    pub const HUNDRED: Self = Self {
        mantissa: 100,
        scale: 0,
        reserved_zero: 0,
    };
    pub const NEG_HUNDRED: Self = Self {
        mantissa: -100,
        scale: 0,
        reserved_zero: 0,
    };

    /// Construct a canonical base-10 decimal (`mantissa / 10^scale`) stripping trailing fractional zeros.
    #[inline]
    pub const fn new(mut mantissa: i64, mut scale: u32) -> Self {
        if mantissa == 0 {
            return Self::ZERO;
        }
        while scale > 0 && (mantissa % 10) == 0 {
            mantissa /= 10;
            scale -= 1;
        }
        Self {
            mantissa,
            scale,
            reserved_zero: 0,
        }
    }

    #[inline]
    pub const fn from_i64(val: i64) -> Self {
        Self {
            mantissa: val,
            scale: 0,
            reserved_zero: 0,
        }
    }

    #[inline]
    pub const fn is_zero(&self) -> bool {
        self.mantissa == 0
    }

    #[inline]
    pub const fn is_valid(&self) -> bool {
        self.reserved_zero == 0
            && self.scale <= Self::MAX_SCALE
            && self.mantissa >= -Self::MAX_MANTISSA
            && self.mantissa <= Self::MAX_MANTISSA
    }

    #[inline]
    pub fn canonical(self) -> Result<Self, String> {
        if !self.is_valid() {
            return Err(if self.reserved_zero != 0 {
                "decimal reserved_zero padding field must be 0".to_string()
            } else {
                "decimal out of representable base-10 range".to_string()
            });
        }
        Ok(Self::new(self.mantissa, self.scale))
    }

    /// Exact integer order comparison across `|mantissa| <= 10^18`, `scale <= 45` (`0` floats, `0` overflow).
    #[inline]
    pub fn cmp_exact(&self, other: &Self) -> Ordering {
        let a = Self::new(self.mantissa, self.scale.min(Self::MAX_SCALE));
        let b = Self::new(other.mantissa, other.scale.min(Self::MAX_SCALE));
        if a.mantissa == 0 || b.mantissa == 0 {
            return a.mantissa.cmp(&b.mantissa);
        }
        if (a.mantissa < 0) != (b.mantissa < 0) {
            return a.mantissa.cmp(&b.mantissa);
        }
        if a.scale == b.scale {
            return a.mantissa.cmp(&b.mantissa);
        }
        if a.scale < b.scale {
            let diff = b.scale - a.scale;
            if diff > 18 {
                return if a.mantissa > 0 {
                    Ordering::Greater
                } else {
                    Ordering::Less
                };
            }
            let lhs = (a.mantissa as i128) * 10_i128.pow(diff);
            lhs.cmp(&(b.mantissa as i128))
        } else {
            let diff = a.scale - b.scale;
            if diff > 18 {
                return if a.mantissa > 0 {
                    Ordering::Less
                } else {
                    Ordering::Greater
                };
            }
            let rhs = (b.mantissa as i128) * 10_i128.pow(diff);
            (a.mantissa as i128).cmp(&rhs)
        }
    }

    /// Parse a decimal or scientific-notation ASCII string directly into `(mantissa, scale)` (`0` floats).
    pub fn parse_str(raw: &str) -> Result<Self, String> {
        let s = raw.trim();
        if s.is_empty() {
            return Err("empty decimal string".to_string());
        }
        let bytes = s.as_bytes();
        let mut idx = 0usize;
        let mut neg = false;
        if bytes[idx] == b'-' {
            neg = true;
            idx += 1;
        } else if bytes[idx] == b'+' {
            idx += 1;
        }
        if idx >= bytes.len() {
            return Err(format!("invalid decimal {raw:?}"));
        }

        let (mant_part, exp10) = match s[idx..].find(['e', 'E']) {
            Some(epos) => {
                let exp_str = &s[idx + epos + 1..];
                let e = exp_str
                    .parse::<i64>()
                    .map_err(|_| format!("invalid decimal exponent in {raw:?}"))?;
                (&s[idx..idx + epos], e)
            }
            None => (&s[idx..], 0i64),
        };
        if mant_part.is_empty() {
            return Err(format!("invalid decimal {raw:?}"));
        }

        let mut digits: Vec<u8> = Vec::with_capacity(mant_part.len());
        let mut frac_digits: i64 = 0;
        let mut seen_dot = false;
        let mut seen_digit = false;
        for ch in mant_part.bytes() {
            if ch == b'.' {
                if seen_dot {
                    return Err(format!("multiple decimal points in {raw:?}"));
                }
                seen_dot = true;
            } else if ch.is_ascii_digit() {
                seen_digit = true;
                digits.push(ch - b'0');
                if seen_dot {
                    frac_digits += 1;
                }
            } else {
                return Err(format!("invalid decimal {raw:?}"));
            }
        }
        if !seen_digit {
            return Err(format!("invalid decimal {raw:?}"));
        }

        let first_nz = digits.iter().position(|&d| d != 0);
        let Some(start) = first_nz else {
            return Ok(Self::ZERO);
        };
        let mut end = digits.len();
        let mut eff_scale = frac_digits
            .checked_sub(exp10)
            .ok_or_else(|| format!("decimal exponent overflow in {raw:?}"))?;
        while end > start + 1 && digits[end - 1] == 0 {
            end -= 1;
            eff_scale = eff_scale
                .checked_sub(1)
                .ok_or_else(|| format!("decimal magnitude too large in {raw:?}"))?;
        }
        let sig = &digits[start..end];
        if eff_scale < 0 {
            if eff_scale < -19 {
                return Err(format!("decimal magnitude too large in {raw:?}"));
            }
            let zeros_to_append = (-eff_scale) as usize;
            if sig.len().saturating_add(zeros_to_append) > 19 {
                return Err(format!("decimal magnitude too large in {raw:?}"));
            }
            let mut acc: i128 = 0;
            for &d in sig {
                acc = acc * 10 + (d as i128);
            }
            for _ in 0..zeros_to_append {
                acc *= 10;
            }
            if acc > Self::MAX_MANTISSA as i128 {
                return Err(format!("decimal magnitude too large in {raw:?}"));
            }
            let signed = if neg { -(acc as i64) } else { acc as i64 };
            return Ok(Self::new(signed, 0));
        }

        // Single-step base-10 RNE across both >18 significant digits and eff_scale > MAX_SCALE (45).
        let drop_for_digits = sig.len().saturating_sub(18) as i64;
        let drop_for_scale = (eff_scale - Self::MAX_SCALE as i64).max(0);
        let drop_cnt = drop_for_digits.max(drop_for_scale);
        if drop_cnt > sig.len() as i64 {
            return Ok(Self::ZERO);
        }
        let keep_len = sig.len() - (drop_cnt as usize);
        let final_scale = eff_scale - drop_cnt;
        if final_scale < 0 {
            return Err(format!("decimal magnitude too large in {raw:?}"));
        }
        let mut acc: i128 = 0;
        for &d in &sig[..keep_len] {
            acc = acc * 10 + (d as i128);
        }
        if keep_len < sig.len() {
            let next_d = sig[keep_len];
            let tail_nz = sig[keep_len + 1..].iter().any(|&d| d != 0);
            let round_up = next_d > 5 || (next_d == 5 && (tail_nz || (acc & 1) == 1));
            if round_up {
                acc += 1;
            }
        }
        let mut sc_u32 = final_scale as u32;
        if acc > Self::MAX_MANTISSA as i128 {
            acc /= 10;
            sc_u32 = sc_u32.saturating_sub(1);
        }
        let signed = if neg { -(acc as i64) } else { acc as i64 };
        Ok(Self::new(signed, sc_u32))
    }

    /// Parse a JSON `Number` or `String` directly from its decimal representation (`0` float math).
    pub fn from_json_value(val: &Value) -> Option<Self> {
        match val {
            Value::Number(n) => Self::parse_str(&n.to_string()).ok(),
            Value::String(s) => Self::parse_str(s).ok(),
            _ => None,
        }
    }

    /// Convert to hardware `f32` strictly at the final GPU `SamplingControlBlock` upload boundary.
    #[inline]
    pub fn to_gpu_f32(self) -> f32 {
        if self.mantissa == 0 {
            return 0.0;
        }
        self.to_string().parse::<f32>().unwrap_or(0.0)
    }
}

impl PartialEq for SamplingDecimal {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.cmp_exact(other) == Ordering::Equal
    }
}

impl Eq for SamplingDecimal {}

impl PartialOrd for SamplingDecimal {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp_exact(other))
    }
}

impl Ord for SamplingDecimal {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.cmp_exact(other)
    }
}

impl fmt::Display for SamplingDecimal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let c = Self::new(self.mantissa, self.scale.min(Self::MAX_SCALE));
        if c.mantissa == 0 {
            return f.write_str("0");
        }
        if c.mantissa < 0 {
            f.write_str("-")?;
        }
        let digits = c.mantissa.unsigned_abs().to_string();
        let sc = c.scale as usize;
        if sc == 0 {
            f.write_str(&digits)
        } else if digits.len() <= sc {
            f.write_str("0.")?;
            for _ in 0..(sc - digits.len()) {
                f.write_str("0")?;
            }
            f.write_str(&digits)
        } else {
            let split = digits.len() - sc;
            f.write_str(&digits[..split])?;
            f.write_str(".")?;
            f.write_str(&digits[split..])
        }
    }
}

impl FromStr for SamplingDecimal {
    type Err = String;

    #[inline]
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_str(s)
    }
}

impl Serialize for SamplingDecimal {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let text = self.to_string();
        match serde_json::Number::from_str(&text) {
            Ok(num) => num.serialize(serializer),
            Err(_) => serializer.serialize_str(&text),
        }
    }
}

impl<'de> Deserialize<'de> for SamplingDecimal {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let v = Value::deserialize(deserializer)?;
        Self::from_json_value(&v)
            .ok_or_else(|| serde::de::Error::custom(format!("invalid sampling decimal: {v}")))
    }
}

/// Optional per-request overrides merged on top of `CheckpointSamplingDefaults`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SamplingParamOverrides {
    pub temperature: Option<SamplingDecimal>,
    pub top_p: Option<SamplingDecimal>,
    pub top_k: Option<u32>,
    pub min_p: Option<SamplingDecimal>,
    pub repetition_penalty: Option<SamplingDecimal>,
    pub frequency_penalty: Option<SamplingDecimal>,
    pub presence_penalty: Option<SamplingDecimal>,
    pub seed: Option<u64>,
}

impl SamplingParamOverrides {
    /// Validate every explicitly supplied override field before merging with checkpoint defaults.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(t) = self.temperature {
            let tc = t.canonical()?;
            if tc < SamplingDecimal::ZERO {
                return Err("temperature must be a finite number >= 0.0".to_string());
            }
        }
        if let Some(p) = self.top_p {
            let pc = p.canonical()?;
            if pc <= SamplingDecimal::ZERO || pc > SamplingDecimal::ONE {
                return Err("top_p must be a finite number in (0.0, 1.0]".to_string());
            }
        }
        if let Some(mp) = self.min_p {
            let mpc = mp.canonical()?;
            if mpc < SamplingDecimal::ZERO || mpc > SamplingDecimal::ONE {
                return Err("min_p must be a finite number in [0.0, 1.0]".to_string());
            }
        }
        if let Some(rp) = self.repetition_penalty {
            let rpc = rp.canonical()?;
            if rpc <= SamplingDecimal::ZERO {
                return Err("repetition_penalty must be a finite number > 0.0".to_string());
            }
        }
        if let Some(fp) = self.frequency_penalty {
            let fpc = fp.canonical()?;
            if fpc < SamplingDecimal::NEG_TWO || fpc > SamplingDecimal::TWO {
                return Err("frequency_penalty must be a finite number in [-2.0, 2.0]".to_string());
            }
        }
        if let Some(pp) = self.presence_penalty {
            let ppc = pp.canonical()?;
            if ppc < SamplingDecimal::NEG_TWO || ppc > SamplingDecimal::TWO {
                return Err("presence_penalty must be a finite number in [-2.0, 2.0]".to_string());
            }
        }
        Ok(())
    }
}

/// Canonical validated per-request sampling parameters shared across Runtime, Serve, CLI, C-ABI, and Python.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplingParams {
    pub temperature: SamplingDecimal,
    pub top_p: SamplingDecimal,
    pub top_k: u32,
    pub min_p: SamplingDecimal,
    pub repetition_penalty: SamplingDecimal,
    pub frequency_penalty: SamplingDecimal,
    pub presence_penalty: SamplingDecimal,
    pub seed: u64,
}

impl Default for SamplingParams {
    #[inline]
    fn default() -> Self {
        Self::greedy()
    }
}

impl SamplingParams {
    /// Deterministic pure-greedy sampling parameters (`0` penalties, `temperature = 0`).
    #[inline]
    pub const fn greedy() -> Self {
        Self {
            temperature: SamplingDecimal::ZERO,
            top_p: SamplingDecimal::ONE,
            top_k: 0,
            min_p: SamplingDecimal::ZERO,
            repetition_penalty: SamplingDecimal::ONE,
            frequency_penalty: SamplingDecimal::ZERO,
            presence_penalty: SamplingDecimal::ZERO,
            seed: 0,
        }
    }

    /// Pure integer check (`0` float arithmetic): `true` iff scalar sampling parameters reduce to
    /// deterministic greedy argmax. Runtime routing MUST call `is_pure_greedy_with_bias(has_logit_bias)`
    /// so non-empty `logit_bias` at `temperature = 0` is never dropped.
    #[inline]
    pub const fn is_pure_greedy(&self) -> bool {
        self.is_point_mass_argmax() && !self.has_penalties()
    }

    /// Returns `true` iff execution can take the zero-overhead unmodified greedy fast path.
    #[inline]
    pub const fn is_pure_greedy_with_bias(&self, has_logit_bias: bool) -> bool {
        self.is_pure_greedy() && !has_logit_bias
    }

    /// Returns `true` iff the temperature/top-k stage collapses to deterministic argmax (`T == 0 || top_k == 1`).
    #[inline]
    pub const fn is_point_mass_argmax(&self) -> bool {
        self.temperature.mantissa == 0 || self.top_k == 1
    }

    /// Returns `true` iff any repetition, frequency, or presence penalty is non-neutral.
    #[inline]
    pub const fn has_penalties(&self) -> bool {
        let rep_c = SamplingDecimal::new(self.repetition_penalty.mantissa, self.repetition_penalty.scale);
        let rep_is_one = rep_c.mantissa == 1 && rep_c.scale == 0;
        !rep_is_one || self.frequency_penalty.mantissa != 0 || self.presence_penalty.mantissa != 0
    }

    /// Returns `true` iff all active penalties are monotone non-increasing on seen tokens
    /// (`rep >= 1`, `freq >= 0`, `pres >= 0`), enabling unseen-witness
    /// `ExactFunnel` / `FlashProve` top-`K` pruning (`unseen_witness_downward_penalty_mixed_topk_exact`).
    #[inline]
    pub fn has_downward_only_penalties(&self) -> bool {
        self.repetition_penalty >= SamplingDecimal::ONE
            && self.frequency_penalty.mantissa >= 0
            && self.presence_penalty.mantissa >= 0
    }

    /// Returns `true` iff `frequency_penalty != 0` (the sole case requiring GPU `recent_counts_buf`).
    #[inline]
    pub const fn has_frequency_penalty(&self) -> bool {
        self.frequency_penalty.mantissa != 0
    }

    /// Validate all scalar bounds (`Err(String)` maps cleanly to HTTP `400`, CLI exit `1`, C-ABI `-1`).
    pub fn validate(&self) -> Result<(), String> {
        if !self.temperature.is_valid() || self.temperature < SamplingDecimal::ZERO {
            return Err("temperature must be a finite number >= 0.0".to_string());
        }
        if !self.top_p.is_valid()
            || self.top_p <= SamplingDecimal::ZERO
            || self.top_p > SamplingDecimal::ONE
        {
            return Err("top_p must be a finite number in (0.0, 1.0]".to_string());
        }
        if !self.min_p.is_valid()
            || self.min_p < SamplingDecimal::ZERO
            || self.min_p > SamplingDecimal::ONE
        {
            return Err("min_p must be a finite number in [0.0, 1.0]".to_string());
        }
        if !self.repetition_penalty.is_valid() || self.repetition_penalty <= SamplingDecimal::ZERO {
            return Err("repetition_penalty must be a finite number > 0.0".to_string());
        }
        if !self.frequency_penalty.is_valid()
            || self.frequency_penalty < SamplingDecimal::NEG_TWO
            || self.frequency_penalty > SamplingDecimal::TWO
        {
            return Err("frequency_penalty must be a finite number in [-2.0, 2.0]".to_string());
        }
        if !self.presence_penalty.is_valid()
            || self.presence_penalty < SamplingDecimal::NEG_TWO
            || self.presence_penalty > SamplingDecimal::TWO
        {
            return Err("presence_penalty must be a finite number in [-2.0, 2.0]".to_string());
        }
        Ok(())
    }

    /// Populate the canonical `128 B` (`32 x u32`) GPU `SamplingControlBlock` (`§3.1`) from validated
    /// per-request `SamplingParams`, `eos_token_ids`, and `vocab_size` (`0` `f64`, `0` NaN/Inf hazards).
    #[allow(clippy::too_many_arguments)]
    pub fn to_control_block_words(
        &self,
        vocab_size: u32,
        request_max_new_tokens: u32,
        eos_token_ids: &[u32],
        ignore_eos: bool,
        has_logit_bias: bool,
        seen_token_bitmap_word_off: u32,
        seen_row_bitmap_word_off: u32,
    ) -> [u32; 32] {
        let point_mass = self.is_point_mass_argmax();
        let temp_f32 = self.temperature.to_gpu_f32();
        let top_p_f32 = self.top_p.to_gpu_f32();
        let min_p_f32 = self.min_p.to_gpu_f32();
        let rep_f32 = self.repetition_penalty.to_gpu_f32();
        let freq_f32 = self.frequency_penalty.to_gpu_f32();
        let pres_f32 = self.presence_penalty.to_gpu_f32();

        let inv_temp_bits = if point_mass {
            0u32
        } else {
            safe_positive_inv_f32_bits(temp_f32)
        };
        let eff_top_k = if self.top_k >= vocab_size {
            0
        } else {
            self.top_k
        };
        // Domain `top_p in (0.0, 1.0]`: clamp `>= 1` so tiny `0 < top_p < 2^-31` never rounds to `0u` ("disabled").
        let top_p_q30 = f32_prob_bits_to_q30_rne(top_p_f32.to_bits()).max(1);
        let min_p_q30 = f32_prob_bits_to_q30_rne(min_p_f32.to_bits());
        let has_pen = self.has_penalties();
        let downward_pen = self.has_downward_only_penalties();
        let has_freq_pen = self.has_frequency_penalty();
        let control_flags = (if has_logit_bias { SCTRL_FLAG_HAS_LOGIT_BIAS } else { 0 })
            | (if has_pen { SCTRL_FLAG_HAS_PENALTIES } else { 0 })
            | (if downward_pen { SCTRL_FLAG_DOWNWARD_PENALTIES } else { 0 })
            | (if point_mass { SCTRL_FLAG_POINT_MASS_ARGMAX } else { 0 })
            | (if has_freq_pen { SCTRL_FLAG_HAS_FREQ_PENALTY } else { 0 });
        let funnel_effective_top_k =
            if (1..=64).contains(&eff_top_k) && downward_pen && !has_logit_bias {
                eff_top_k
            } else {
                0
            };
        let n_eos = if ignore_eos {
            0
        } else {
            eos_token_ids.len().min(MAX_DEVICE_EOS_TOKEN_IDS)
        };
        let mut w = [0u32; 32];
        w[0] = inv_temp_bits;
        w[1] = eff_top_k;
        w[2] = top_p_q30;
        w[3] = min_p_q30;
        w[4] = rep_f32.to_bits();
        w[5] = safe_positive_inv_f32_bits(rep_f32);
        w[6] = canonicalize_f32_zero_bits(freq_f32.to_bits());
        w[7] = canonicalize_f32_zero_bits(pres_f32.to_bits());
        w[8] = self.seed as u32;
        w[9] = (self.seed >> 32) as u32;
        w[10] = control_flags;
        w[11] = funnel_effective_top_k;
        w[12] = request_max_new_tokens;
        w[13] = n_eos as u32;
        for (slot, &eos_id) in eos_token_ids.iter().take(n_eos).enumerate() {
            w[14 + slot] = eos_id;
        }
        w[22] = seen_token_bitmap_word_off;
        w[23] = seen_row_bitmap_word_off;
        w
    }

    /// Reference CPU computation of normalized `p_q30[0..vocab_size)` (`sum == 2^30`, `0` `f64`),
    /// matching `gpu_vulkan/common/sample_logits_common.glsl` step-for-step:
    /// 1. Non-finite sanitize -> sparse `logit_bias` -> `repetition`/`frequency`/`presence` penalties.
    /// 2. Exact `fp32_to_ordered_u32` argmax (`orig_token_id` ascending tie-break).
    /// 3. Pre-`exp` `(ordered_logit_u32 DESC, orig_token_id ASC)` `top_k`.
    /// 4. Single `f32::exp` (`>= -22.0`) -> pure-integer `f32_prob_bits_to_q30_rne` -> `min_p`.
    /// 5. Pure-integer tie-safe `(w_q30 DESC, orig_token_id ASC)` `top_p`.
    /// 6. Exact Q30 floor normalization with remainder absorbed into smallest `w_q30 == 2^30` leader.
    pub fn compute_target_probs_q30_reference_cpu(
        &self,
        logits: &[f32],
        seen_tokens: &[u32],
        logit_bias: Option<&[(u32, f32)]>,
    ) -> Vec<u32> {
        let vocab_size = logits.len();
        if vocab_size == 0 {
            return Vec::new();
        }
        let mut bias_map = BTreeMap::<u32, f32>::new();
        if let Some(pairs) = logit_bias {
            for &(tok, val) in pairs {
                if (tok as usize) < vocab_size {
                    bias_map.insert(tok, val);
                }
            }
        }
        let has_pen = self.has_penalties();
        let mut counts = if has_pen && !seen_tokens.is_empty() {
            let mut c = vec![0u32; vocab_size];
            for &tok in seen_tokens {
                if (tok as usize) < vocab_size {
                    c[tok as usize] = c[tok as usize].saturating_add(1);
                }
            }
            c
        } else {
            Vec::new()
        };
        let temp_f32 = self.temperature.to_gpu_f32();
        let top_p_f32 = self.top_p.to_gpu_f32();
        let min_p_f32 = self.min_p.to_gpu_f32();
        let rep_f32 = self.repetition_penalty.to_gpu_f32();
        let freq_f32 = self.frequency_penalty.to_gpu_f32();
        let pres_f32 = self.presence_penalty.to_gpu_f32();

        let has_rep = rep_f32.to_bits() != 0x3F80_0000u32;
        let inv_rep = f32::from_bits(safe_positive_inv_f32_bits(rep_f32));
        let has_freq = self.has_frequency_penalty();
        let has_pres = (pres_f32.to_bits() & 0x7FFF_FFFF) != 0;

        let mut ordered = vec![0u32; vocab_size];
        let mut best_ord = 0u32;
        let mut argmax_tok = 0usize;
        let mut found_any = false;
        let mut finite_cnt = 0usize;

        for (tok_id, &raw) in logits.iter().enumerate() {
            let raw_bits = raw.to_bits();
            let exp_f = (raw_bits >> 23) & 0xFF;
            let mant = raw_bits & 0x007F_FFFF;
            let ord = if exp_f == 0xFF && (mant != 0 || (raw_bits >> 31) != 0) {
                0u32
            } else if exp_f == 0xFF {
                fp32_to_ordered_u32(0x7F80_0000u32)
            } else {
                let mut val = raw;
                if let Some(&b) = bias_map.get(&(tok_id as u32)) {
                    val += b;
                }
                if has_pen && !counts.is_empty() {
                    let cnt = counts[tok_id];
                    if cnt > 0 {
                        if has_rep {
                            let scale = if val <= 0.0 { rep_f32 } else { inv_rep };
                            val *= scale;
                        }
                        if has_freq {
                            let freq_term = freq_f32 * (cnt as f32);
                            let fp_sum = freq_term + pres_f32;
                            val -= fp_sum;
                        } else if has_pres {
                            val -= pres_f32;
                        }
                    }
                }
                fp32_to_ordered_u32(val.to_bits())
            };
            ordered[tok_id] = ord;
            if ord > 0 {
                finite_cnt += 1;
            }
            if !found_any || ord > best_ord {
                found_any = true;
                best_ord = ord;
                argmax_tok = tok_id;
            }
        }
        counts.clear();
        if finite_cnt == 0 {
            argmax_tok = 0;
            best_ord = 0;
        }

        let max_bits = ordered_u32_to_fp32_bits(best_ord);
        let is_point_mass = self.is_point_mass_argmax()
            || finite_cnt == 0
            || ((max_bits >> 23) & 0xFF) == 0xFF;
        if is_point_mass {
            let mut one_hot = vec![0u32; vocab_size];
            one_hot[argmax_tok] = SAMPLING_Q30_ONE;
            return one_hot;
        }

        // Pre-`exp` exact `(ordered_logit_u32 DESC, orig_token_id ASC)` top_k filter.
        let eff_top_k = if self.top_k as usize >= vocab_size {
            0usize
        } else {
            self.top_k as usize
        };
        let mut surviving_tokens: Vec<(usize, u32)> = ordered
            .iter()
            .enumerate()
            .filter_map(|(tok_id, &ord)| (ord > 0).then_some((tok_id, ord)))
            .collect();
        if eff_top_k > 0 && surviving_tokens.len() > eff_top_k {
            surviving_tokens.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            surviving_tokens.truncate(eff_top_k);
        }

        // Single transcendental `exp` + pure-integer `FP32 -> Q30` RNE + `min_p`.
        let max_logit = f32::from_bits(max_bits);
        let inv_temp = f32::from_bits(safe_positive_inv_f32_bits(temp_f32));
        let min_p_q30 = f32_prob_bits_to_q30_rne(min_p_f32.to_bits());
        let mut weights = vec![0u32; vocab_size];
        let mut q30_leader_tok = argmax_tok;
        let mut active: Vec<(usize, u32)> = Vec::with_capacity(surviving_tokens.len());

        for (tok_id, ord) in surviving_tokens {
            let mut w_q30 = if ord == best_ord || tok_id == argmax_tok {
                SAMPLING_Q30_ONE
            } else {
                let val = f32::from_bits(ordered_u32_to_fp32_bits(ord));
                let shifted = (val - max_logit) * inv_temp;
                if shifted < -22.0 {
                    0u32
                } else {
                    f32_prob_bits_to_q30_rne(shifted.min(0.0).exp().to_bits())
                }
            };
            if min_p_q30 > 0 && tok_id != argmax_tok && w_q30 < min_p_q30 {
                w_q30 = 0;
            }
            if w_q30 > 0 {
                weights[tok_id] = w_q30;
                active.push((tok_id, w_q30));
                if w_q30 == SAMPLING_Q30_ONE && tok_id < q30_leader_tok {
                    q30_leader_tok = tok_id;
                }
            }
        }

        // Pure-integer tie-safe `(w_q30 DESC, orig_token_id ASC)` top_p cutoff.
        let top_p_q30 = f32_prob_bits_to_q30_rne(top_p_f32.to_bits()).max(1);
        if top_p_q30 < SAMPLING_Q30_ONE && active.len() > 1 {
            let total_before: u64 = active.iter().map(|&(_, w)| w as u64).sum();
            let target = ((total_before as u128) * (top_p_q30 as u128))
                .div_ceil(SAMPLING_Q30_ONE as u128)
                .max(1) as u64;
            active.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut cum: u64 = 0;
            let mut keep_len = 1usize;
            for (pos, &(_, w)) in active.iter().enumerate() {
                cum += w as u64;
                keep_len = pos + 1;
                if cum >= target {
                    break;
                }
            }
            for &(tok_id, _) in &active[keep_len..] {
                weights[tok_id] = 0;
            }
        }

        normalize_weights_q30(&weights, q30_leader_tok)
    }

    /// Reference CPU token sampler (`0` `f64`, pre-`exp` `top_k`, bit-identical to GPU
    /// `sample_logits_f32` + `spec_verify_reject_and_kv_rollback` on identical `exp` values).
    pub fn sample_from_f32_logits_reference_cpu(
        &self,
        logits: &[f32],
        abs_pos: u32,
        seen_tokens: &[u32],
        logit_bias: Option<&[(u32, f32)]>,
    ) -> u32 {
        let probs = self.compute_target_probs_q30_reference_cpu(logits, seen_tokens, logit_bias);
        if probs.is_empty() {
            return 0;
        }
        let u_pick = universal_rng_uniform_q30(
            self.seed,
            abs_pos,
            0,
            0,
            SAMPLING_RNG_STREAM_TOKEN_PICK,
        );
        let mut cum: u64 = 0;
        let mut last_nonzero = 0usize;
        for (tok_id, &p) in probs.iter().enumerate() {
            if p == 0 {
                continue;
            }
            last_nonzero = tok_id;
            cum += p as u64;
            if cum > u_pick as u64 {
                return tok_id as u32;
            }
        }
        last_nonzero as u32
    }
}

/// Exact `120 B` C-ABI per-call sampling override record (`align = 8`, `0` padding holes, `0` floats).
/// Matches `BitLockSamplingOptions` in `include/bitlock_sampling_abi.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BitLockSamplingOptions {
    pub override_flags: u32,
    pub top_k: u32,
    pub temperature: SamplingDecimal,
    pub top_p: SamplingDecimal,
    pub min_p: SamplingDecimal,
    pub repetition_penalty: SamplingDecimal,
    pub frequency_penalty: SamplingDecimal,
    pub presence_penalty: SamplingDecimal,
    pub seed: u64,
    pub use_graph: u32,
    pub use_self_spec: u32,
}

impl BitLockSamplingOptions {
    /// Convert C-ABI `BitLockSamplingOptions` into `(overrides, use_graph, use_self_spec, ignore_eos)`.
    /// Unset `USE_GRAPH` / `USE_SELF_SPEC` bits default to `true` (`{0}` inherits checkpoint defaults + graph + self-spec).
    #[inline]
    pub fn to_overrides(&self) -> (SamplingParamOverrides, bool, bool, bool) {
        let f = self.override_flags;
        let overrides = SamplingParamOverrides {
            temperature: ((f & BITLOCK_SAMPLING_OVERRIDE_TEMPERATURE) != 0)
                .then_some(self.temperature),
            top_p: ((f & BITLOCK_SAMPLING_OVERRIDE_TOP_P) != 0).then_some(self.top_p),
            top_k: ((f & BITLOCK_SAMPLING_OVERRIDE_TOP_K) != 0).then_some(self.top_k),
            min_p: ((f & BITLOCK_SAMPLING_OVERRIDE_MIN_P) != 0).then_some(self.min_p),
            repetition_penalty: ((f & BITLOCK_SAMPLING_OVERRIDE_REPETITION_PENALTY) != 0)
                .then_some(self.repetition_penalty),
            frequency_penalty: ((f & BITLOCK_SAMPLING_OVERRIDE_FREQUENCY_PENALTY) != 0)
                .then_some(self.frequency_penalty),
            presence_penalty: ((f & BITLOCK_SAMPLING_OVERRIDE_PRESENCE_PENALTY) != 0)
                .then_some(self.presence_penalty),
            seed: ((f & BITLOCK_SAMPLING_OVERRIDE_SEED) != 0).then_some(self.seed),
        };
        let use_graph = if (f & BITLOCK_SAMPLING_OVERRIDE_USE_GRAPH) != 0 {
            self.use_graph != 0
        } else {
            true
        };
        let use_self_spec = if (f & BITLOCK_SAMPLING_OVERRIDE_USE_SELF_SPEC) != 0 {
            self.use_self_spec != 0
        } else {
            true
        };
        let ignore_eos = (f & BITLOCK_SAMPLING_FLAG_IGNORE_EOS) != 0;
        (overrides, use_graph, use_self_spec, ignore_eos)
    }
}

/// Exact `168 B` C-ABI resolved checkpoint defaults snapshot (`align = 8`, `0` padding holes, `0` floats).
/// Matches `BitLockSamplingDefaults` in `include/bitlock_sampling_abi.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BitLockSamplingDefaults {
    pub temperature: SamplingDecimal,
    pub top_p: SamplingDecimal,
    pub min_p: SamplingDecimal,
    pub repetition_penalty: SamplingDecimal,
    pub frequency_penalty: SamplingDecimal,
    pub presence_penalty: SamplingDecimal,
    pub top_k: u32,
    pub do_sample: u32,
    pub max_new_tokens: u32,
    pub has_bos_token_id: u32,
    pub bos_token_id: u32,
    pub has_pad_token_id: u32,
    pub pad_token_id: u32,
    pub eos_token_count: u32,
    pub eos_token_ids: [u32; MAX_DEVICE_EOS_TOKEN_IDS],
    pub source_tier_mask: u64,
}

const _: () = {
    assert!(std::mem::size_of::<SamplingDecimal>() == 16);
    assert!(std::mem::align_of::<SamplingDecimal>() == 8);
    assert!(std::mem::size_of::<BitLockSamplingOptions>() == 120);
    assert!(std::mem::align_of::<BitLockSamplingOptions>() == 8);
    assert!(std::mem::size_of::<BitLockSamplingDefaults>() == 168);
    assert!(std::mem::align_of::<BitLockSamplingDefaults>() == 8);
};

/// Canonical resolved sampling and special-token defaults for a checkpoint directory or shard.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointSamplingDefaults {
    pub temperature: SamplingDecimal,
    pub top_p: SamplingDecimal,
    pub top_k: u32,
    pub min_p: SamplingDecimal,
    pub repetition_penalty: SamplingDecimal,
    pub frequency_penalty: SamplingDecimal,
    pub presence_penalty: SamplingDecimal,
    pub max_new_tokens: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: Option<u32>,
    pub do_sample: bool,
    /// Provenance map recording which metadata tier supplied each resolved field.
    pub sources: BTreeMap<String, String>,
    /// Packed 4-bit provenance nibbles (`0=default, 1=generation_config, 2=safetensors.__metadata__, 3=config.json, 4=tokenizer_config`)
    /// across nibbles `0..=11` (`temperature, top_p, top_k, min_p, repetition_penalty, frequency_penalty, presence_penalty, do_sample, max_new_tokens, bos_token_id, pad_token_id, eos_token_ids`).
    #[serde(skip)]
    pub source_tier_mask: u64,
}

impl Default for CheckpointSamplingDefaults {
    fn default() -> Self {
        Self::resolve_from_sources(None, &[], None, None, DEFAULT_MAX_NEW_TOKENS as u64)
    }
}

impl CheckpointSamplingDefaults {
    /// Resolve checkpoint sampling defaults from a checkpoint directory or standalone `.safetensors`
    /// file (`0` tensor payload reads).
    pub fn resolve_from_dir(model_path: &Path) -> Result<Self, String> {
        let (search_dir, shard_paths): (PathBuf, Vec<PathBuf>) = if model_path.is_file() {
            let parent = model_path
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."));
            (parent, vec![model_path.to_path_buf()])
        } else if model_path.is_dir() {
            let mut shards = Vec::new();
            if let Ok(rd) = fs::read_dir(model_path) {
                for entry in rd.flatten() {
                    let p = entry.path();
                    if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("safetensors")
                    {
                        shards.push(p);
                    }
                }
            }
            shards.sort();
            (model_path.to_path_buf(), shards)
        } else {
            return Err(format!(
                "Checkpoint path '{}' does not exist",
                model_path.display()
            ));
        };

        let gen_cfg = read_optional_json_file(&search_dir.join("generation_config.json"));
        let model_cfg = read_optional_json_file(&search_dir.join("config.json"));
        let tok_cfg = read_optional_json_file(&search_dir.join("tokenizer_config.json"));

        let mut shard_metas: Vec<Map<String, Value>> = Vec::with_capacity(shard_paths.len());
        for shard in &shard_paths {
            if let Ok((_hdr_len, _raw, _tensors, Some(Value::Object(map)))) =
                read_safetensors_header_from_file(shard)
            {
                shard_metas.push(map);
            }
        }

        let max_pos = extract_max_position_embeddings(model_cfg.as_ref());
        Ok(Self::resolve_from_sources(
            gen_cfg.as_ref(),
            &shard_metas,
            model_cfg.as_ref(),
            tok_cfg.as_ref(),
            max_pos,
        ))
    }

    /// Resolve checkpoint sampling defaults in strict 4-tier precedence:
    /// 1. `generation_config.json`
    /// 2a. `.safetensors` `__metadata__` bare `<key>` across ALL sorted shards `0..N`
    /// 2b. `.safetensors` `__metadata__` `"bitlock.sampling.<key>"` across ALL sorted shards `0..N`
    /// 3a. `config.json["text_config"][<key>]` before root `config.json[<key>]`
    /// 3b. `tokenizer_config.json["added_tokens_decoder"]` fallback for `eos_token_ids` / `bos_token_id`
    /// 4. Safe deterministic defaults (including `temperature = 1.0` whenever `do_sample == true` and `temperature` is omitted).
    pub fn resolve_from_sources(
        gen_cfg: Option<&Value>,
        shard_metas: &[Map<String, Value>],
        model_cfg: Option<&Value>,
        tok_cfg: Option<&Value>,
        max_position_embeddings: u64,
    ) -> Self {
        let mut sources = BTreeMap::<String, String>::new();
        let mut source_tier_mask = 0u64;
        let gen_map = gen_cfg.and_then(Value::as_object);
        let root_cfg = model_cfg.and_then(Value::as_object);
        let text_cfg = root_cfg
            .and_then(|m| m.get("text_config"))
            .and_then(Value::as_object);

        // Typed generic helper scanning all tiers/shards in strict 4-tier precedence for the first
        // *valid* non-null value (`§1.2.1`), so empty/out-of-domain higher-tier entries cleanly
        // fall through to subsequent shards or lower tiers.
        fn scan_tiers<T>(
            keys: &[&str],
            gen_map: Option<&Map<String, Value>>,
            shard_metas: &[Map<String, Value>],
            text_cfg: Option<&Map<String, Value>>,
            root_cfg: Option<&Map<String, Value>>,
            parse_fn: impl Fn(&Value) -> Option<T>,
        ) -> Option<(T, SamplingDefaultSource)> {
            for &k in keys {
                if let Some(v) = gen_map.and_then(|m| m.get(k)).filter(|v| !v.is_null()) {
                    if let Some(ok) = parse_fn(v) {
                        return Some((ok, SamplingDefaultSource::GenerationConfig));
                    }
                }
            }
            for &k in keys {
                for meta in shard_metas {
                    if let Some(v) = meta.get(k).filter(|v| !v.is_null()) {
                        if let Some(ok) = parse_fn(v) {
                            return Some((ok, SamplingDefaultSource::SafetensorsMetadata));
                        }
                    }
                }
            }
            for &k in keys {
                let prefixed = format!("bitlock.sampling.{k}");
                for meta in shard_metas {
                    if let Some(v) = meta.get(&prefixed).filter(|v| !v.is_null()) {
                        if let Some(ok) = parse_fn(v) {
                            return Some((ok, SamplingDefaultSource::SafetensorsMetadata));
                        }
                    }
                }
            }
            for &k in keys {
                if let Some(v) = text_cfg.and_then(|m| m.get(k)).filter(|v| !v.is_null()) {
                    if let Some(ok) = parse_fn(v) {
                        return Some((ok, SamplingDefaultSource::ConfigJson));
                    }
                }
            }
            for &k in keys {
                if let Some(v) = root_cfg.and_then(|m| m.get(k)).filter(|v| !v.is_null()) {
                    if let Some(ok) = parse_fn(v) {
                        return Some((ok, SamplingDefaultSource::ConfigJson));
                    }
                }
            }
            None
        }

        let mut record_source = |field: &str, nibble: u32, src: SamplingDefaultSource| {
            sources.insert(field.to_string(), src.as_str().to_string());
            source_tier_mask |= ((src as u64) & 0xF) << (nibble * 4);
        };

        let do_sample_explicit = scan_tiers(
            &["do_sample"],
            gen_map,
            shard_metas,
            text_cfg,
            root_cfg,
            parse_bool_val,
        );
        let temp_explicit = scan_tiers(
            &["temperature"],
            gen_map,
            shard_metas,
            text_cfg,
            root_cfg,
            |v| SamplingDecimal::from_json_value(v).filter(|&t| t >= SamplingDecimal::ZERO),
        );

        let do_sample = match do_sample_explicit {
            Some((b, src)) => {
                record_source("do_sample", 7, src);
                b
            }
            None => {
                record_source("do_sample", 7, SamplingDefaultSource::Default);
                temp_explicit.is_some_and(|(t, _)| t > SamplingDecimal::ZERO)
            }
        };

        // HF `GenerationConfig.save_pretrained()` (`to_diff_dict()`) omits `"temperature": 1.0`.
        // When `do_sample == true` and `temperature` is omitted across Tiers 1..3, resolve `1.0`!
        let temperature = match temp_explicit {
            Some((t, src)) => {
                record_source("temperature", 0, src);
                t
            }
            None => {
                record_source("temperature", 0, SamplingDefaultSource::Default);
                if do_sample {
                    SamplingDecimal::ONE
                } else {
                    SamplingDecimal::ZERO
                }
            }
        };

        let top_p = match scan_tiers(
            &["top_p"],
            gen_map,
            shard_metas,
            text_cfg,
            root_cfg,
            |v| {
                SamplingDecimal::from_json_value(v)
                    .filter(|&p| p > SamplingDecimal::ZERO && p <= SamplingDecimal::ONE)
            },
        ) {
            Some((p, src)) => {
                record_source("top_p", 1, src);
                p
            }
            None => {
                record_source("top_p", 1, SamplingDefaultSource::Default);
                SamplingDecimal::ONE
            }
        };

        let top_k = match scan_tiers(
            &["top_k"],
            gen_map,
            shard_metas,
            text_cfg,
            root_cfg,
            parse_u64_val,
        ) {
            Some((k, src)) => {
                record_source("top_k", 2, src);
                u32::try_from(k).unwrap_or(u32::MAX)
            }
            None => {
                record_source("top_k", 2, SamplingDefaultSource::Default);
                0
            }
        };

        let min_p = match scan_tiers(
            &["min_p"],
            gen_map,
            shard_metas,
            text_cfg,
            root_cfg,
            |v| {
                SamplingDecimal::from_json_value(v)
                    .filter(|mp| (SamplingDecimal::ZERO..=SamplingDecimal::ONE).contains(mp))
            },
        ) {
            Some((mp, src)) => {
                record_source("min_p", 3, src);
                mp
            }
            None => {
                record_source("min_p", 3, SamplingDefaultSource::Default);
                SamplingDecimal::ZERO
            }
        };

        let repetition_penalty = match scan_tiers(
            &["repetition_penalty"],
            gen_map,
            shard_metas,
            text_cfg,
            root_cfg,
            |v| SamplingDecimal::from_json_value(v).filter(|&rp| rp > SamplingDecimal::ZERO),
        ) {
            Some((rp, src)) => {
                record_source("repetition_penalty", 4, src);
                rp
            }
            None => {
                record_source("repetition_penalty", 4, SamplingDefaultSource::Default);
                SamplingDecimal::ONE
            }
        };

        let frequency_penalty = match scan_tiers(
            &["frequency_penalty"],
            gen_map,
            shard_metas,
            text_cfg,
            root_cfg,
            |v| {
                SamplingDecimal::from_json_value(v)
                    .filter(|fp| (SamplingDecimal::NEG_TWO..=SamplingDecimal::TWO).contains(fp))
            },
        ) {
            Some((fp, src)) => {
                record_source("frequency_penalty", 5, src);
                fp
            }
            None => {
                record_source("frequency_penalty", 5, SamplingDefaultSource::Default);
                SamplingDecimal::ZERO
            }
        };

        let presence_penalty = match scan_tiers(
            &["presence_penalty"],
            gen_map,
            shard_metas,
            text_cfg,
            root_cfg,
            |v| {
                SamplingDecimal::from_json_value(v)
                    .filter(|pp| (SamplingDecimal::NEG_TWO..=SamplingDecimal::TWO).contains(pp))
            },
        ) {
            Some((pp, src)) => {
                record_source("presence_penalty", 6, src);
                pp
            }
            None => {
                record_source("presence_penalty", 6, SamplingDefaultSource::Default);
                SamplingDecimal::ZERO
            }
        };

        let max_ctx =
            usize::try_from(max_position_embeddings.max(1)).unwrap_or(DEFAULT_MAX_NEW_TOKENS);
        let max_new_tokens = match scan_tiers(
            &["max_new_tokens"],
            gen_map,
            shard_metas,
            text_cfg,
            root_cfg,
            |v| parse_u64_val(v).filter(|&m| m > 0),
        ) {
            Some((m, src)) => {
                record_source("max_new_tokens", 8, src);
                usize::try_from(m).unwrap_or(DEFAULT_MAX_NEW_TOKENS).min(max_ctx)
            }
            None => {
                record_source("max_new_tokens", 8, SamplingDefaultSource::Default);
                DEFAULT_MAX_NEW_TOKENS.min(max_ctx)
            }
        };

        let bos_token_id = match scan_tiers(
            &["bos_token_id"],
            gen_map,
            shard_metas,
            text_cfg,
            root_cfg,
            |v| parse_token_id_list(v).first().copied(),
        ) {
            Some((id, src)) => {
                record_source("bos_token_id", 9, src);
                Some(id)
            }
            None => match tok_cfg.and_then(|tc| resolve_tokenizer_special_token_id(tc, "bos_token"))
            {
                Some(id) => {
                    record_source("bos_token_id", 9, SamplingDefaultSource::TokenizerConfig);
                    Some(id)
                }
                None => None,
            },
        };

        let pad_token_id = scan_tiers(
            &["pad_token_id"],
            gen_map,
            shard_metas,
            text_cfg,
            root_cfg,
            |v| parse_token_id_list(v).first().copied(),
        )
        .map(|(id, src)| {
            record_source("pad_token_id", 10, src);
            id
        });

        let eos_token_ids = match scan_tiers(
            &["eos_token_id", "eos_token_ids"],
            gen_map,
            shard_metas,
            text_cfg,
            root_cfg,
            |v| {
                let ids = parse_token_id_list(v);
                (!ids.is_empty()).then_some(ids)
            },
        ) {
            Some((ids, src)) => {
                record_source("eos_token_ids", 11, src);
                ids
            }
            None => match tok_cfg.and_then(|tc| resolve_tokenizer_special_token_id(tc, "eos_token"))
            {
                Some(id) => {
                    record_source("eos_token_ids", 11, SamplingDefaultSource::TokenizerConfig);
                    vec![id]
                }
                None => Vec::new(),
            },
        };

        Self {
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            max_new_tokens,
            bos_token_id,
            eos_token_ids,
            pad_token_id,
            do_sample,
            sources,
            source_tier_mask,
        }
    }

    /// Merge optional per-request overrides against resolved checkpoint defaults, enforcing the
    /// Explicit-Greedy Penalty Neutralization Law (`§1.2.1`): explicit `temperature = Some(0.0)` or
    /// `top_k = Some(1)` neutralizes omitted penalties (`1.0`, `0.0`, `0.0`) so explicit greedy
    /// requests always take the zero-overhead pure-greedy fast path.
    pub fn resolve_sampling_params(
        &self,
        overrides: &SamplingParamOverrides,
        fallback_seed: u64,
    ) -> Result<SamplingParams, String> {
        overrides.validate()?;
        let default_temp = if self.do_sample {
            self.temperature
        } else {
            SamplingDecimal::ZERO
        };
        let explicit_greedy = overrides.temperature.is_some_and(|t| t.is_zero())
            || overrides.top_k == Some(1);
        let params = SamplingParams {
            temperature: overrides
                .temperature
                .unwrap_or(default_temp)
                .canonical()?,
            top_p: overrides.top_p.unwrap_or(self.top_p).canonical()?,
            top_k: overrides.top_k.unwrap_or(self.top_k),
            min_p: overrides.min_p.unwrap_or(self.min_p).canonical()?,
            repetition_penalty: overrides
                .repetition_penalty
                .unwrap_or(if explicit_greedy {
                    SamplingDecimal::ONE
                } else {
                    self.repetition_penalty
                })
                .canonical()?,
            frequency_penalty: overrides
                .frequency_penalty
                .unwrap_or(if explicit_greedy {
                    SamplingDecimal::ZERO
                } else {
                    self.frequency_penalty
                })
                .canonical()?,
            presence_penalty: overrides
                .presence_penalty
                .unwrap_or(if explicit_greedy {
                    SamplingDecimal::ZERO
                } else {
                    self.presence_penalty
                })
                .canonical()?,
            seed: overrides.seed.unwrap_or(fallback_seed),
        };
        params.validate()?;
        Ok(params)
    }

    /// Convert resolved checkpoint defaults to the exact `168 B` C-ABI snapshot struct.
    pub fn to_c_abi(&self) -> BitLockSamplingDefaults {
        let mut eos = [0u32; MAX_DEVICE_EOS_TOKEN_IDS];
        let n_eos = self.eos_token_ids.len().min(MAX_DEVICE_EOS_TOKEN_IDS);
        for (slot, &id) in self.eos_token_ids.iter().take(n_eos).enumerate() {
            eos[slot] = id;
        }
        BitLockSamplingDefaults {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
            repetition_penalty: self.repetition_penalty,
            frequency_penalty: self.frequency_penalty,
            presence_penalty: self.presence_penalty,
            do_sample: u32::from(self.do_sample),
            max_new_tokens: u32::try_from(self.max_new_tokens).unwrap_or(u32::MAX),
            has_bos_token_id: u32::from(self.bos_token_id.is_some()),
            bos_token_id: self.bos_token_id.unwrap_or(0),
            has_pad_token_id: u32::from(self.pad_token_id.is_some()),
            pad_token_id: self.pad_token_id.unwrap_or(0),
            eos_token_count: n_eos as u32,
            eos_token_ids: eos,
            source_tier_mask: self.source_tier_mask,
        }
    }

    /// Stamp non-default resolved sampling/special-token fields from external JSON sidecars
    /// (`generation_config.json`, `config.json`, `tokenizer_config.json`) into shard-`0`
    /// `.safetensors` `__metadata__` under `"bitlock.sampling.<field>"` (`§1.3` #3).
    ///
    /// Skips `"default"`-tier fields and any field already present in upstream `__metadata__`.
    pub fn stamp_into_metadata(&self, meta: &mut BTreeMap<String, String>) {
        let should_stamp = |field: &str, upstream_keys: &[&str], meta: &BTreeMap<String, String>| {
            let from_sidecar = matches!(
                self.sources.get(field).map(String::as_str),
                Some("generation_config.json" | "config.json" | "tokenizer_config.json")
            );
            from_sidecar && !upstream_keys.iter().any(|&k| meta.contains_key(k))
        };

        if should_stamp("do_sample", &["do_sample"], meta) {
            meta.insert(
                "bitlock.sampling.do_sample".to_string(),
                self.do_sample.to_string(),
            );
        }
        if should_stamp("temperature", &["temperature"], meta) {
            meta.insert(
                "bitlock.sampling.temperature".to_string(),
                self.temperature.to_string(),
            );
        }
        if should_stamp("top_p", &["top_p"], meta) {
            meta.insert(
                "bitlock.sampling.top_p".to_string(),
                self.top_p.to_string(),
            );
        }
        if should_stamp("top_k", &["top_k"], meta) {
            meta.insert(
                "bitlock.sampling.top_k".to_string(),
                self.top_k.to_string(),
            );
        }
        if should_stamp("min_p", &["min_p"], meta) {
            meta.insert(
                "bitlock.sampling.min_p".to_string(),
                self.min_p.to_string(),
            );
        }
        if should_stamp("repetition_penalty", &["repetition_penalty"], meta) {
            meta.insert(
                "bitlock.sampling.repetition_penalty".to_string(),
                self.repetition_penalty.to_string(),
            );
        }
        if should_stamp("frequency_penalty", &["frequency_penalty"], meta) {
            meta.insert(
                "bitlock.sampling.frequency_penalty".to_string(),
                self.frequency_penalty.to_string(),
            );
        }
        if should_stamp("presence_penalty", &["presence_penalty"], meta) {
            meta.insert(
                "bitlock.sampling.presence_penalty".to_string(),
                self.presence_penalty.to_string(),
            );
        }
        if should_stamp("max_new_tokens", &["max_new_tokens"], meta) {
            meta.insert(
                "bitlock.sampling.max_new_tokens".to_string(),
                self.max_new_tokens.to_string(),
            );
        }
        if let Some(bos) = self.bos_token_id {
            if should_stamp("bos_token_id", &["bos_token_id"], meta) {
                meta.insert("bitlock.sampling.bos_token_id".to_string(), bos.to_string());
            }
        }
        if let Some(pad) = self.pad_token_id {
            if should_stamp("pad_token_id", &["pad_token_id"], meta) {
                meta.insert("bitlock.sampling.pad_token_id".to_string(), pad.to_string());
            }
        }
        if !self.eos_token_ids.is_empty()
            && should_stamp("eos_token_ids", &["eos_token_id", "eos_token_ids"], meta)
        {
            if let Ok(json_arr) = serde_json::to_string(&self.eos_token_ids) {
                meta.insert("bitlock.sampling.eos_token_ids".to_string(), json_arr);
            }
        }
    }
}

/// Free function alias matching `§1.3` #3 helper name.
#[inline]
pub fn stamp_sampling_defaults_into_metadata(
    meta: &mut BTreeMap<String, String>,
    defaults: &CheckpointSamplingDefaults,
) {
    defaults.stamp_into_metadata(meta);
}

/// Read and parse an optional JSON sidecar file, returning `None` if absent or malformed.
///
/// Used by: `CheckpointSamplingDefaults::resolve_from_dir` and `crate::serve::model_metadata`.
/// Calls: `std::fs::read_to_string`, `serde_json::from_str`.
pub fn read_optional_json_file(path: &Path) -> Option<Value> {
    let text = fs::read_to_string(path).ok()?;
    serde_json::from_str::<Value>(&text).ok()
}

fn extract_max_position_embeddings(model_cfg: Option<&Value>) -> u64 {
    let root = model_cfg.and_then(Value::as_object);
    let text = root
        .and_then(|m| m.get("text_config"))
        .and_then(Value::as_object);
    let keys = [
        "max_position_embeddings",
        "n_positions",
        "n_ctx",
        "seq_length",
    ];
    for &k in &keys {
        if let Some(v) = text.and_then(|m| m.get(k)).and_then(parse_u64_val) {
            if v > 0 {
                return v;
            }
        }
    }
    for &k in &keys {
        if let Some(v) = root.and_then(|m| m.get(k)).and_then(parse_u64_val) {
            if v > 0 {
                return v;
            }
        }
    }
    DEFAULT_MAX_NEW_TOKENS as u64
}

fn parse_u64_val(val: &Value) -> Option<u64> {
    match val {
        Value::Number(n) => n.as_u64(),
        Value::String(s) => s.trim().parse::<u64>().ok(),
        _ => None,
    }
}

fn parse_bool_val(val: &Value) -> Option<bool> {
    match val {
        Value::Bool(b) => Some(*b),
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => Some(true),
            "false" | "0" | "no" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

fn parse_token_id_list(val: &Value) -> Vec<u32> {
    let mut out = Vec::new();
    match val {
        Value::Number(n) => {
            if let Some(id) = n.as_u64().and_then(|x| u32::try_from(x).ok()) {
                out.push(id);
            }
        }
        Value::String(s) => {
            let trimmed = s.trim();
            if let Ok(id) = trimmed.parse::<u32>() {
                out.push(id);
            } else if trimmed.starts_with('[') {
                if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
                    return parse_token_id_list(&parsed);
                }
            } else if trimmed.contains(',') {
                for part in trimmed.split(',') {
                    if let Ok(id) = part.trim().parse::<u32>() {
                        if !out.contains(&id) {
                            out.push(id);
                        }
                    }
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                if let Some(id) = item.as_u64().and_then(|x| u32::try_from(x).ok()) {
                    if !out.contains(&id) {
                        out.push(id);
                    }
                }
            }
        }
        _ => {}
    }
    out
}

/// Resolve `"eos_token"` or `"bos_token"` via `tokenizer_config.json["added_tokens_decoder"]`
/// without loading multi-MB `tokenizer.json`.
fn resolve_tokenizer_special_token_id(tok_cfg: &Value, field: &str) -> Option<u32> {
    let obj = tok_cfg.as_object()?;
    let target_str = match obj.get(field)? {
        Value::String(s) => s.as_str(),
        Value::Object(m) => m.get("content")?.as_str()?,
        _ => return None,
    };
    let decoder = obj.get("added_tokens_decoder")?.as_object()?;
    let mut best: Option<u32> = None;
    for (id_str, entry) in decoder {
        let Some(content) = entry.as_object().and_then(|m| m.get("content")).and_then(Value::as_str)
        else {
            continue;
        };
        if content == target_str {
            if let Ok(id) = id_str.parse::<u32>() {
                best = Some(best.map_or(id, |cur| cur.min(id)));
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp32_prob_to_q30_rne_exact_boundaries() {
        assert_eq!(f32_prob_bits_to_q30_rne(0.0f32.to_bits()), 0);
        assert_eq!(f32_prob_bits_to_q30_rne((-0.0f32).to_bits()), 0);
        assert_eq!(f32_prob_bits_to_q30_rne((-0.5f32).to_bits()), 0);
        assert_eq!(f32_prob_bits_to_q30_rne(f32::NAN.to_bits()), 0);
        assert_eq!(f32_prob_bits_to_q30_rne(0x7FC0_0001u32), 0);
        assert_eq!(f32_prob_bits_to_q30_rne(1.0f32.to_bits()), SAMPLING_Q30_ONE);
        assert_eq!(f32_prob_bits_to_q30_rne(2.0f32.to_bits()), SAMPLING_Q30_ONE);
        // exp = 95 => < 2^-31 => 0
        assert_eq!(f32_prob_bits_to_q30_rne((95u32 << 23) | 0x007F_FFFF), 0);
        // exp = 96, mant = 0 => exact 0.5 * 2^-30 tie-to-even -> 0
        assert_eq!(f32_prob_bits_to_q30_rne(96u32 << 23), 0);
        // exp = 96, mant = 1 => strictly > 0.5 * 2^-30 -> 1
        assert_eq!(f32_prob_bits_to_q30_rne((96u32 << 23) | 1), 1);
        // exp = 120, mant = 1 => exact odd integer 2^23 + 1 = 8,388,609 (no +0.5f corruption!)
        assert_eq!(
            f32_prob_bits_to_q30_rne((120u32 << 23) | 1),
            (1u32 << 23) + 1
        );
        // 0.5 => 2^29
        assert_eq!(f32_prob_bits_to_q30_rne(0.5f32.to_bits()), 1u32 << 29);
    }

    #[test]
    fn sampling_decimal_exact_json_and_c_abi_roundtrip() {
        let t = SamplingDecimal::parse_str("0.60").expect("parse 0.60");
        assert_eq!(t.mantissa, 6);
        assert_eq!(t.scale, 1);
        assert_eq!(t.to_string(), "0.6");
        assert_eq!(serde_json::to_string(&t).unwrap(), "0.6");

        let p = SamplingDecimal::from_json_value(&serde_json::json!(0.95)).expect("parse 0.95");
        assert_eq!(p.mantissa, 95);
        assert_eq!(p.scale, 2);
        assert_eq!(p.to_string(), "0.95");
        assert_eq!(serde_json::to_string(&p).unwrap(), "0.95");

        let neg = SamplingDecimal::parse_str("-0.25").expect("parse -0.25");
        assert_eq!(neg, SamplingDecimal::new(-25, 2));
        assert!(neg < SamplingDecimal::ZERO);
    }

    #[test]
    fn sampling_decimal_i64_exponent_single_step_rne_and_reserved_zero() {
        // 1. i64 exponent / scale overflow checks (never panic in debug or wrap to ZERO in release).
        assert!(SamplingDecimal::parse_str("100e2147483647").is_err());
        assert!(SamplingDecimal::parse_str("10e2147483647").is_err());
        assert!(SamplingDecimal::parse_str("100e9223372036854775807").is_err());
        assert!(SamplingDecimal::parse_str("10e9223372036854775807").is_err());

        // 2. Single-step RNE when eff_scale > MAX_SCALE (45) and >18 significant digits.
        let sub_f32 = SamplingDecimal::parse_str("1.23456789012345678e-29").expect("parse 18-digit e-29");
        assert_eq!(sub_f32.mantissa, 12_345_678_901_234_568);
        assert_eq!(sub_f32.scale, 45);
        assert_eq!(sub_f32.reserved_zero, 0);

        // No double-rounding: 0.12345678901234567946 rounds to ...79 (not ...80).
        let no_double = SamplingDecimal::parse_str("0.12345678901234567946").expect("single-step RNE");
        assert_eq!(no_double.mantissa, 123_456_789_012_345_679);
        assert_eq!(no_double.scale, 18);

        // Exact 0.5e-45 tie-to-even (0) vs strictly > 0.5e-45 (1e-45) vs < 0.5e-45 (0).
        assert_eq!(SamplingDecimal::parse_str("5e-46").unwrap(), SamplingDecimal::ZERO);
        assert_eq!(SamplingDecimal::parse_str("4.9999e-46").unwrap(), SamplingDecimal::ZERO);
        assert_eq!(SamplingDecimal::parse_str("1e-100").unwrap(), SamplingDecimal::ZERO);
        let tie_plus = SamplingDecimal::parse_str("5.0001e-46").unwrap();
        assert_eq!(tie_plus.mantissa, 1);
        assert_eq!(tie_plus.scale, 45);
        let neg_over = SamplingDecimal::parse_str("-6e-46").unwrap();
        assert_eq!(neg_over.mantissa, -1);
        assert_eq!(neg_over.scale, 45);

        // 3. MAX_MANTISSA (10^18) round-trip and >10^18 rejection.
        let max_pos = SamplingDecimal::parse_str("1000000000000000000").expect("round-trip +10^18");
        assert_eq!(max_pos.mantissa, SamplingDecimal::MAX_MANTISSA);
        assert_eq!(max_pos.scale, 0);
        let max_neg = SamplingDecimal::parse_str("-1000000000000000000").expect("round-trip -10^18");
        assert_eq!(max_neg.mantissa, -SamplingDecimal::MAX_MANTISSA);
        assert_eq!(max_neg.scale, 0);
        assert!(SamplingDecimal::parse_str("1000000000000000001").is_err());
        assert!(SamplingDecimal::parse_str("1000000000000000000.4").is_err());

        // 4. Non-zero reserved_zero C-ABI padding must fail validation & canonicalization.
        let bad_pad = SamplingDecimal {
            mantissa: 7,
            scale: 1,
            reserved_zero: 1,
        };
        assert!(!bad_pad.is_valid());
        assert!(bad_pad.canonical().is_err());
    }

    #[test]
    fn hf_omitted_temperature_with_do_sample_true_resolves_one_point_zero() {
        let gen = serde_json::json!({
            "do_sample": true,
            "top_p": 0.95,
            "top_k": 20
        });
        let defs = CheckpointSamplingDefaults::resolve_from_sources(Some(&gen), &[], None, None, 4096);
        assert!(defs.do_sample);
        assert_eq!(defs.temperature, SamplingDecimal::ONE);
        assert_eq!(defs.sources.get("temperature").map(String::as_str), Some("default"));
        assert_eq!(defs.sources.get("do_sample").map(String::as_str), Some("generation_config.json"));

        let resolved = defs
            .resolve_sampling_params(&SamplingParamOverrides::default(), 42)
            .expect("resolve");
        assert_eq!(resolved.temperature, SamplingDecimal::ONE);
        assert!(!resolved.is_pure_greedy());
    }

    #[test]
    fn explicit_greedy_neutralizes_checkpoint_penalties() {
        let gen = serde_json::json!({
            "do_sample": true,
            "temperature": 0.7,
            "repetition_penalty": 1.15,
            "frequency_penalty": 0.4,
            "presence_penalty": 1.5
        });
        let defs = CheckpointSamplingDefaults::resolve_from_sources(Some(&gen), &[], None, None, 4096);
        let greedy = defs
            .resolve_sampling_params(
                &SamplingParamOverrides {
                    temperature: Some(SamplingDecimal::ZERO),
                    ..Default::default()
                },
                0,
            )
            .expect("resolve greedy");
        assert!(greedy.is_pure_greedy_with_bias(false));
        assert!(!greedy.is_pure_greedy_with_bias(true));
        assert_eq!(greedy.repetition_penalty, SamplingDecimal::ONE);
        assert_eq!(greedy.frequency_penalty, SamplingDecimal::ZERO);
        assert_eq!(greedy.presence_penalty, SamplingDecimal::ZERO);

        // Explicitly overriding a penalty alongside temperature=0 preserves that penalty.
        let penalized_greedy = defs
            .resolve_sampling_params(
                &SamplingParamOverrides {
                    temperature: Some(SamplingDecimal::ZERO),
                    repetition_penalty: Some(SamplingDecimal::new(12, 1)),
                    ..Default::default()
                },
                0,
            )
            .expect("resolve penalized greedy");
        assert!(!penalized_greedy.is_pure_greedy());
        assert_eq!(penalized_greedy.repetition_penalty, SamplingDecimal::new(12, 1));
    }

    #[test]
    fn four_tier_precedence_multishard_text_config_and_tokenizer_fallback() {
        // Shard 0 has bitlock.sampling.top_k, Shard 1 has upstream bare top_k and min_p.
        let mut s0 = Map::new();
        s0.insert("bitlock.sampling.top_k".to_string(), Value::String("50".to_string()));
        s0.insert("bitlock.sampling.temperature".to_string(), Value::String("0.8".to_string()));
        let mut s1 = Map::new();
        s1.insert("top_k".to_string(), Value::String("32".to_string()));
        s1.insert("min_p".to_string(), Value::String("0.05".to_string()));

        // Multimodal config.json with nested text_config (takes priority over root).
        let cfg = serde_json::json!({
            "eos_token_id": 999,
            "text_config": {
                "repetition_penalty": 1.1
            }
        });
        // tokenizer_config.json supplies BOS fallback when Tiers 1..3a omit it.
        let tok_cfg = serde_json::json!({
            "bos_token": {"content": "<|begin|>"},
            "eos_token": "<|end|>",
            "added_tokens_decoder": {
                "101": {"content": "<|begin|>"},
                "102": {"content": "<|end|>"}
            }
        });

        let defs = CheckpointSamplingDefaults::resolve_from_sources(
            None,
            &[s0, s1],
            Some(&cfg),
            Some(&tok_cfg),
            8192,
        );
        // Tier 2a (bare key on shard 1) beats Tier 2b (`bitlock.sampling.top_k` on shard 0).
        assert_eq!(defs.top_k, 32);
        // Tier 2b supplies temperature from shard 0.
        assert_eq!(defs.temperature, SamplingDecimal::new(8, 1));
        assert_eq!(defs.min_p, SamplingDecimal::new(5, 2));
        assert_eq!(defs.repetition_penalty, SamplingDecimal::new(11, 1));
        assert_eq!(defs.eos_token_ids, vec![999]);
        assert_eq!(defs.bos_token_id, Some(101));
        assert_eq!(
            defs.sources.get("bos_token_id").map(String::as_str),
            Some("tokenizer_config.json")
        );

        let c_abi = defs.to_c_abi();
        assert_eq!(c_abi.has_bos_token_id, 1);
        assert_eq!(c_abi.bos_token_id, 101);
        assert_eq!(c_abi.eos_token_count, 1);
        assert_eq!(c_abi.eos_token_ids[0], 999);
        // Check nibble 9 (bos_token_id) == TokenizerConfig (4), nibble 0 (temperature) == SafetensorsMetadata (2).
        assert_eq!((c_abi.source_tier_mask >> (9 * 4)) & 0xF, SamplingDefaultSource::TokenizerConfig as u64);
        assert_eq!(c_abi.source_tier_mask & 0xF, SamplingDefaultSource::SafetensorsMetadata as u64);
    }

    #[test]
    fn control_block_and_reference_sampler_edge_cases() {
        let params = SamplingParams {
            temperature: SamplingDecimal::new(7, 1),
            top_p: SamplingDecimal::new(1, 30), // tiny positive top_p must clamp top_p_q30 >= 1 (never 0!)
            top_k: 2,
            min_p: SamplingDecimal::ZERO,
            repetition_penalty: SamplingDecimal::new(11, 1),
            frequency_penalty: SamplingDecimal::ZERO,
            presence_penalty: SamplingDecimal::new(25, 2),
            seed: 0x1234_5678_9ABC_DEF0,
        };
        let words = params.to_control_block_words(100, 64, &[1, 2], false, false, 128, 128);
        assert_eq!(words[2], 1, "tiny positive top_p must clamp to >= 1");
        assert_eq!(words[11], 2, "downward-only penalties enable funnel_effective_top_k");
        assert_eq!(words[10] & SCTRL_FLAG_HAS_FREQ_PENALTY, 0);
        assert_ne!(words[10] & SCTRL_FLAG_DOWNWARD_PENALTIES, 0);

        let logits = [1.0f32, 3.0, 2.0, 0.5];
        let probs = params.compute_target_probs_q30_reference_cpu(&logits, &[1], None);
        assert_eq!(probs.iter().map(|&p| p as u64).sum::<u64>(), SAMPLING_Q30_ONE as u64);
        let tok = params.sample_from_f32_logits_reference_cpu(&logits, 5, &[1], None);
        assert!((tok as usize) < logits.len());
    }
}

// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Canonical disabled output data-type bitmask, CLI/YAML boolean flags, and environment parsers.
//!
//! Defines the 9-bit `DisabledDtypesMask` shared bit-for-bit across the Rust quantizer, runtime
//! execution engine, C application binary interface (`include/lsi4_runtime.h::Lsi4DisabledDtypeBits`),
//! YAML configuration files (`bitlock.yaml`), and Python integrations, honoring all 10 CLI `--disable-*`
//! flags (`--disable-fp4`, `--disable-int4`, `--disable-sparse-int4`, `--disable-dense-int4`,
//! `--disable-fp8`, `--disable-int8`, `--disable-bf16`, `--disable-fp16`, `--disable-fp32`, `--disable-f64`).
//!
//! Used by: `crate::cli::{yaml_config, args}`, `crate::config_yaml`, and integration tests in `engine/tests/`.
//! Calls: `crate::common::dtypes::DtypeCode`, `crate::common::hardware_specs::arch_has_native_fp4_tensor_cores`,
//! and standard library string/environment utilities.

use crate::common::dtypes::{
    DtypeCode, LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32, LSI4_DTYPE_F64,
    LSI4_DTYPE_F8_E4M3, LSI4_DTYPE_F8_E5M2, LSI4_DTYPE_I4_PACKED, LSI4_DTYPE_I8, LSI4_DTYPE_NF4,
    LSI4_DTYPE_NVFP4, LSI4_DTYPE_U4_PACKED, LSI4_DTYPE_U8,
};
use crate::common::gpu_abi_layout::{
    parse_swizzled_tile_plane_header, parse_v3_payload_directory_slice, v3_plane_slice,
    V3PlaneEntry, ENC_BALANCED_DUAL_S4, ENC_BF16_CAST, ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ,
    ENC_COMPACT_DELTA_INT8, ENC_DIRECT_NVFP4, ENC_E2M1_PAIR_SPLIT, ENC_F16_CAST, ENC_F32_CAST,
    ENC_FINE_SLICE_2OF4, ENC_FP8_CAST, ENC_FP8_POS_COMPACT_5B, ENC_FP8_POS_COMPACT_6B,
    ENC_H64_SLICE1_INT4, ENC_INT8_SCALED, ENC_LEGACY_CASCADE_V2_COMPAT, ENC_MIXED_S4_U4,
    ENC_MULTI_SLICE_INT4, ENC_NF4_LUT_Q16, ENC_PASSTHROUGH, ENC_SPARSE_2OF4, ENC_SPLIT3_BF16,
    ENC_SWIZZLED_INT8, ENC_UNSIGNED_MID_RISER, PLANE_FLAG_CSR_PATCH,
    PLANE_FLAG_NATIVE_REMAINDER, PLANE_FLAG_SIDEBAND, PLANE_FLAG_SWIZZLED_EVEN_ODD,
    TILE_SUBFMT_ASYM_AFFINE_INT4, TILE_SUBFMT_BF16_8OCT_11BIT,
    TILE_SUBFMT_BF16_SHIFTED_2BIT_OCTAVE_SPLIT, TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4,
    TILE_SUBFMT_BF16_SPLIT15_6P6, TILE_SUBFMT_BF16_SPLIT8_6P5, TILE_SUBFMT_BF16_TAPERED10,
    TILE_SUBFMT_BF16_TAPERED9, TILE_SUBFMT_BF16_TWO_PLANE_4BIT, TILE_SUBFMT_DENSE_INT4_WMMA,
    TILE_SUBFMT_DENSE_INT8, TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4, TILE_SUBFMT_DUAL_16B_INT8,
    TILE_SUBFMT_DUAL_S4U4_INT8, TILE_SUBFMT_DYADIC_EXPDELTA_INT8, TILE_SUBFMT_FP16_8OCT_14BIT,
    TILE_SUBFMT_FP32_8OCT_27BIT, TILE_SUBFMT_FP8_8OCT_7BIT, TILE_SUBFMT_HYBRID_12B_INT8_DENSE4,
    TILE_SUBFMT_HYBRID_12B_INT8_SPARSE4, TILE_SUBFMT_HYBRID_16B_INT8_SPARSE8,
    TILE_SUBFMT_NVFP4_E2M1_INT8, TILE_SUBFMT_SPARSE_FINE_INT4, TILE_SUBFMT_SPARSE_INT4_2OF4,
    TILE_SUBFMT_SPARSE_INT8_2OF4, TILE_SUBFMT_SPLIT3_24B_INT8,
    TILE_SUBFMT_SPLIT4_28B_INT8_INT4, TILE_SUBFMT_SPLIT4_32B_INT8,
    TILE_SUBFMT_SWMMAC_INT4_EVEN_ODD_DENSE,
};
use crate::common::hardware_specs::arch_has_native_fp4_tensor_cores;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

/// Bit 0 (`1 << 0`): Disable 4-bit floating-point (`NVFP4` / `E2M1` / `NF4`) output encodings.
/// Used by: `DisabledDtypesMask::FP4` and CLI/ABI callers.
/// Calls: None (constant).
pub const DISABLE_FP4: u32 = 1 << 0;

/// Bit 1 (`1 << 1`): Disable structured 2-of-4 sparse 4-bit signed integer (`Sparse-INT4`) output encodings.
/// Used by: `DisabledDtypesMask::SPARSE_INT4` and CLI/ABI callers.
/// Calls: None (constant).
pub const DISABLE_SPARSE_INT4: u32 = 1 << 1;

/// Bit 2 (`1 << 2`): Disable dense 4-bit integer (`Dense-INT4` / `Dual-INT4`) output encodings.
/// Used by: `DisabledDtypesMask::DENSE_INT4` and CLI/ABI callers.
/// Calls: None (constant).
pub const DISABLE_DENSE_INT4: u32 = 1 << 2;

/// Combined mask (`DISABLE_SPARSE_INT4 | DISABLE_DENSE_INT4`) disabling all 4-bit integer encodings (`--disable-int4`).
/// Used by: `DisabledDtypesMask::INT4` and CLI/ABI callers.
/// Calls: None (constant).
pub const DISABLE_INT4: u32 = DISABLE_SPARSE_INT4 | DISABLE_DENSE_INT4;

/// Bit 3 (`1 << 3`): Disable 8-bit floating-point (`F8_E4M3` / `F8_E5M2`) output encodings.
/// Used by: `DisabledDtypesMask::FP8` and CLI/ABI callers.
/// Calls: None (constant).
pub const DISABLE_FP8: u32 = 1 << 3;

/// Bit 4 (`1 << 4`): Disable 8-bit integer (`I8` / `U8`) output encodings.
/// Used by: `DisabledDtypesMask::INT8` and CLI/ABI callers.
/// Calls: None (constant).
pub const DISABLE_INT8: u32 = 1 << 4;

/// Bit 5 (`1 << 5`): Disable 16-bit brain floating-point (`BF16`) output encodings.
/// Used by: `DisabledDtypesMask::BF16` and CLI/ABI callers.
/// Calls: None (constant).
pub const DISABLE_BF16: u32 = 1 << 5;

/// Bit 6 (`1 << 6`): Disable 16-bit IEEE-754 half-precision (`FP16`) output encodings.
/// Used by: `DisabledDtypesMask::FP16` and CLI/ABI callers.
/// Calls: None (constant).
pub const DISABLE_FP16: u32 = 1 << 6;

/// Bit 7 (`1 << 7`): Disable 32-bit IEEE-754 single-precision (`FP32`) output encodings.
/// Used by: `DisabledDtypesMask::FP32` and CLI/ABI callers.
/// Calls: None (constant).
pub const DISABLE_FP32: u32 = 1 << 7;

/// Bit 8 (`1 << 8`): Disable 64-bit IEEE-754 double-precision (`FP64`) output encodings.
/// Used by: `DisabledDtypesMask::F64` and CLI/ABI callers.
/// Calls: None (constant).
pub const DISABLE_F64: u32 = 1 << 8;

/// Transparent `u32` bitmask controlling individual disabled output data types.
///
/// Matches `Lsi4DisabledDtypeBits` in `include/lsi4_runtime.h` and `TensorRuntimeDesc.disabled_dtypes_mask`
/// at byte offset `+28`. Notice `SPARSE_INT4` (`1 << 1`) and `DENSE_INT4` (`1 << 2`) are independent
/// bits so users can disable 2-of-4 sparse INT4 while keeping dense INT4 enabled (or vice versa), while
/// `INT4` sets both bits simultaneously.
///
/// Used by: Quantization cascade tier filters, runtime plane filters, CLI flag resolvers, and tests.
/// Calls: `DtypeCode` matchers and `std::env::var`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, Pod, Zeroable)]
pub struct DisabledDtypesMask(pub u32);

impl DisabledDtypesMask {
    /// Empty mask (`0`): all output data types permitted.
    pub const NONE: Self = Self(0);
    /// Bit 0 (`1 << 0`): 4-bit floating-point (`FP4`).
    pub const FP4: u32 = DISABLE_FP4;
    /// Bit 1 (`1 << 1`): 2-of-4 sparse 4-bit integer (`Sparse-INT4`).
    pub const SPARSE_INT4: u32 = DISABLE_SPARSE_INT4;
    /// Bit 2 (`1 << 2`): dense 4-bit integer (`Dense-INT4`).
    pub const DENSE_INT4: u32 = DISABLE_DENSE_INT4;
    /// Bits 1 and 2 (`(1 << 1) | (1 << 2)`): all 4-bit integer tiers (`INT4`).
    pub const INT4: u32 = DISABLE_INT4;
    /// Bit 3 (`1 << 3`): 8-bit floating-point (`FP8`).
    pub const FP8: u32 = DISABLE_FP8;
    /// Bit 4 (`1 << 4`): 8-bit integer (`INT8`).
    pub const INT8: u32 = DISABLE_INT8;
    /// Bit 5 (`1 << 5`): 16-bit brain floating-point (`BF16`).
    pub const BF16: u32 = DISABLE_BF16;
    /// Bit 6 (`1 << 6`): 16-bit half-precision floating-point (`FP16`).
    pub const FP16: u32 = DISABLE_FP16;
    /// Bit 7 (`1 << 7`): 32-bit single-precision floating-point (`FP32`).
    pub const FP32: u32 = DISABLE_FP32;
    /// Bit 8 (`1 << 8`): 64-bit double-precision floating-point (`FP64`).
    pub const F64: u32 = DISABLE_F64;

    /// Return a new mask with `bit` bitwise-ORed into `self`.
    ///
    /// Used by: Fluent mask builders in unit tests.
    /// Calls: None.
    #[inline]
    pub const fn with_flag(self, bit: u32) -> Self {
        Self(self.0 | bit)
    }

    /// Set `bit` in-place inside `self`.
    ///
    /// Used by: `DisabledDtypesMask::from_csv`.
    /// Calls: None.
    #[inline]
    pub fn set(&mut self, bit: u32) {
        self.0 |= bit;
    }

    /// Return `true` if any bit in `bit` is set in `self`.
    ///
    /// Used by: Individual flag inspectors.
    /// Calls: None.
    #[inline]
    pub const fn has(self, bit: u32) -> bool {
        (self.0 & bit) != 0
    }

    /// Return `true` when 4-bit floating-point (`FP4` / `NVFP4` / `NF4`) output is allowed.
    /// Used by: `allows_dtype_code`, `to_disabled_names`, and codec tier selectors.
    /// Calls: None.
    #[inline]
    pub const fn allows_fp4(self) -> bool {
        (self.0 & Self::FP4) == 0
    }

    /// Return `true` when 2-of-4 sparse 4-bit integer (`Sparse-INT4`) output is allowed.
    /// Used by: `allows_int4_any`, `to_disabled_names`, and codec tier selectors.
    /// Calls: None.
    #[inline]
    pub const fn allows_sparse_int4(self) -> bool {
        (self.0 & Self::SPARSE_INT4) == 0
    }

    /// Return `true` when dense 4-bit integer (`Dense-INT4` / `Dual-INT4`) output is allowed.
    /// Used by: `allows_int4_any`, `allows_dtype_code`, `to_disabled_names`, and codec tier selectors.
    /// Calls: None.
    #[inline]
    pub const fn allows_dense_int4(self) -> bool {
        (self.0 & Self::DENSE_INT4) == 0
    }

    /// Return `true` when at least one 4-bit integer family (sparse or dense) is allowed.
    /// Used by: Codec preconditioning gates.
    /// Calls: `allows_sparse_int4`, `allows_dense_int4`.
    #[inline]
    pub const fn allows_int4_any(self) -> bool {
        self.allows_sparse_int4() || self.allows_dense_int4()
    }

    /// Return `true` when 8-bit floating-point (`FP8`) output is allowed.
    /// Used by: `allows_dtype_code` and `to_disabled_names`.
    /// Calls: None.
    #[inline]
    pub const fn allows_fp8(self) -> bool {
        (self.0 & Self::FP8) == 0
    }

    /// Return `true` when 8-bit integer (`INT8`) output is allowed.
    /// Used by: `allows_dtype_code`, `to_disabled_names`, and codec tier selectors.
    /// Calls: None.
    #[inline]
    pub const fn allows_int8(self) -> bool {
        (self.0 & Self::INT8) == 0
    }

    /// Return `true` when 16-bit brain floating-point (`BF16`) output is allowed.
    /// Used by: `allows_dtype_code` and `to_disabled_names`.
    /// Calls: None.
    #[inline]
    pub const fn allows_bf16(self) -> bool {
        (self.0 & Self::BF16) == 0
    }

    /// Return `true` when 16-bit half-precision floating-point (`FP16`) output is allowed.
    /// Used by: `allows_dtype_code` and `to_disabled_names`.
    /// Calls: None.
    #[inline]
    pub const fn allows_fp16(self) -> bool {
        (self.0 & Self::FP16) == 0
    }

    /// Return `true` when 32-bit single-precision floating-point (`FP32`) output is allowed.
    /// Used by: `allows_dtype_code` and `to_disabled_names`.
    /// Calls: None.
    #[inline]
    pub const fn allows_fp32(self) -> bool {
        (self.0 & Self::FP32) == 0
    }

    /// Return `true` when 64-bit double-precision floating-point (`FP64`) output is allowed.
    /// Used by: `allows_dtype_code` and `to_disabled_names`.
    /// Calls: None.
    #[inline]
    pub const fn allows_f64(self) -> bool {
        (self.0 & Self::F64) == 0
    }

    /// Check whether emitting an encoded plane of element type `code` is permitted by this mask.
    ///
    /// Used by: Quantization cascade and runtime fallback plane selectors.
    /// Calls: `allows_fp4`, `allows_dense_int4`, `allows_fp8`, `allows_int8`, `allows_bf16`, `allows_fp16`, `allows_fp32`, `allows_f64`.
    #[inline]
    pub const fn allows_dtype_code(self, code: DtypeCode) -> bool {
        match code {
            DtypeCode::Nvfp4 | DtypeCode::Nf4 => self.allows_fp4(),
            DtypeCode::I4 | DtypeCode::U4 => self.allows_dense_int4(),
            DtypeCode::F8E4M3 | DtypeCode::F8E5M2 => self.allows_fp8(),
            DtypeCode::I8 | DtypeCode::U8 => self.allows_int8(),
            DtypeCode::BF16 => self.allows_bf16(),
            DtypeCode::F16 => self.allows_fp16(),
            DtypeCode::F32 => self.allows_fp32(),
            DtypeCode::F64 => self.allows_f64(),
            _ => true,
        }
    }

    /// Check whether raw C-ABI element dtype code `d` (`1..=20`) is permitted by this mask.
    #[inline]
    pub const fn allows_raw_dtype_code(self, d: u8) -> bool {
        match d {
            LSI4_DTYPE_NVFP4 | LSI4_DTYPE_NF4 => self.allows_fp4(),
            LSI4_DTYPE_I4_PACKED | LSI4_DTYPE_U4_PACKED => self.allows_dense_int4(),
            LSI4_DTYPE_F8_E4M3 | LSI4_DTYPE_F8_E5M2 => self.allows_fp8(),
            LSI4_DTYPE_I8 | LSI4_DTYPE_U8 => self.allows_int8(),
            LSI4_DTYPE_BF16 => self.allows_bf16(),
            LSI4_DTYPE_F16 => self.allows_fp16(),
            LSI4_DTYPE_F32 => self.allows_fp32(),
            LSI4_DTYPE_F64 => self.allows_f64(),
            _ => true,
        }
    }

    /// Check whether a pre-swizzled `[16 x 64]` Matrix-Core tile `subfmt` (`1..=25`) is permitted under `self`.
    #[inline]
    pub const fn allows_swizzled_subfmt(self, subfmt: u8, elem_dtype: u8) -> bool {
        match subfmt {
            TILE_SUBFMT_SPARSE_INT4_2OF4 => {
                if elem_dtype == LSI4_DTYPE_NVFP4 {
                    self.allows_fp4() && self.allows_sparse_int4()
                } else {
                    self.allows_sparse_int4()
                }
            }
            TILE_SUBFMT_DENSE_INT4_WMMA
            | TILE_SUBFMT_SWMMAC_INT4_EVEN_ODD_DENSE
            | TILE_SUBFMT_DUAL_S4U4_INT8
            | TILE_SUBFMT_ASYM_AFFINE_INT4 => self.allows_dense_int4(),
            TILE_SUBFMT_SPARSE_FINE_INT4 => self.allows_dense_int4() && self.allows_sparse_int4(),
            TILE_SUBFMT_SPARSE_INT8_2OF4
            | TILE_SUBFMT_DENSE_INT8
            | TILE_SUBFMT_HYBRID_16B_INT8_SPARSE8
            | TILE_SUBFMT_DUAL_16B_INT8
            | TILE_SUBFMT_SPLIT3_24B_INT8
            | TILE_SUBFMT_DYADIC_EXPDELTA_INT8
            | TILE_SUBFMT_SPLIT4_32B_INT8
            | TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4
            | TILE_SUBFMT_BF16_8OCT_11BIT
            | TILE_SUBFMT_BF16_SPLIT15_6P6
            | TILE_SUBFMT_BF16_SPLIT8_6P5
            | TILE_SUBFMT_BF16_TAPERED10
            | TILE_SUBFMT_BF16_TAPERED9
            | TILE_SUBFMT_BF16_SHIFTED_2BIT_OCTAVE_SPLIT
            | TILE_SUBFMT_BF16_TWO_PLANE_4BIT
            | TILE_SUBFMT_FP32_8OCT_27BIT => self.allows_int8(),
            TILE_SUBFMT_NVFP4_E2M1_INT8 => self.allows_fp4(),
            TILE_SUBFMT_HYBRID_12B_INT8_SPARSE4 => self.allows_int8() && self.allows_sparse_int4(),
            TILE_SUBFMT_HYBRID_12B_INT8_DENSE4
            | TILE_SUBFMT_SPLIT4_28B_INT8_INT4
            | TILE_SUBFMT_FP16_8OCT_14BIT
            | TILE_SUBFMT_FP8_8OCT_7BIT => self.allows_int8() && self.allows_dense_int4(),
            TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4 => {
                self.allows_int8() && self.allows_dense_int4() && self.allows_sparse_int4()
            }
            _ => true,
        }
    }

    /// Check whether a runtime `V3PlaneEntry` tier encoding is permitted under `self` for `native_dtype`.
    #[inline]
    pub const fn allows_v3_plane_entry(self, entry: &V3PlaneEntry, native_dtype: u8) -> bool {
        if (entry.plane_flags & PLANE_FLAG_SIDEBAND) != 0 {
            return true;
        }
        if entry.tier_id == 0
            || entry.encoding == ENC_PASSTHROUGH
            || (entry.plane_flags & PLANE_FLAG_CSR_PATCH) != 0
        {
            return true;
        }
        if matches!(
            entry.encoding,
            ENC_COMPACT_DELTA_INT8 | ENC_INT8_SCALED | ENC_SWIZZLED_INT8
        ) {
            return self.allows_int8();
        }
        if entry.encoding == ENC_DIRECT_NVFP4 {
            return self.allows_fp4();
        }
        if entry.encoding == ENC_MULTI_SLICE_INT4 {
            return match entry.tier_id {
                5 | 6 => self.allows_int8() && (self.allows_dense_int4() || self.allows_sparse_int4()),
                _ => self.allows_dense_int4(),
            };
        }
        if (entry.plane_flags & PLANE_FLAG_NATIVE_REMAINDER) != 0 {
            return entry.elem_dtype == native_dtype;
        }
        if matches!(entry.encoding, ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ | ENC_SPLIT3_BF16) {
            return self.allows_raw_dtype_code(native_dtype);
        }
        if (entry.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0
            && matches!(entry.elem_dtype, LSI4_DTYPE_I8 | LSI4_DTYPE_U8)
        {
            return self.allows_int8();
        }
        match (entry.tier_id, entry.encoding) {
            (1, ENC_SPARSE_2OF4) => {
                if entry.elem_dtype == LSI4_DTYPE_NVFP4 {
                    self.allows_fp4()
                } else {
                    self.allows_sparse_int4()
                }
            }
            (2, ENC_H64_SLICE1_INT4) | (2, ENC_E2M1_PAIR_SPLIT) | (2, _) => {
                if entry.elem_dtype == LSI4_DTYPE_NVFP4 {
                    self.allows_fp4()
                } else {
                    self.allows_dense_int4()
                }
            }
            (3, ENC_FINE_SLICE_2OF4) => self.allows_dense_int4() && self.allows_sparse_int4(),
            (4, ENC_MIXED_S4_U4) | (4, ENC_BALANCED_DUAL_S4) | (4, ENC_UNSIGNED_MID_RISER) => {
                self.allows_dense_int4()
            }
            (4, ENC_NF4_LUT_Q16) => self.allows_fp4(),
            (_, ENC_FP8_POS_COMPACT_5B | ENC_FP8_POS_COMPACT_6B) => self.allows_fp8(),
            (4, ENC_FP8_CAST) | (4, _) => self.allows_fp8(),
            (5, ENC_BF16_CAST) => self.allows_bf16() || native_dtype == LSI4_DTYPE_BF16,
            (5, ENC_F16_CAST) => self.allows_fp16() || native_dtype == LSI4_DTYPE_F16,
            (6, ENC_F32_CAST) => self.allows_fp32() || native_dtype == LSI4_DTYPE_F32,
            _ => true,
        }
    }

    /// Validate that every serialized `V3PlaneEntry` inside `payload` honors `self` and matches
    /// `native_dtype` on `PLANE_FLAG_NATIVE_REMAINDER` planes.
    pub fn validate_v3_payload(self, payload: &[u8], native_dtype: u8) -> Result<(), String> {
        let disabled_mask = self.0;
        let (_hdr, entries) = parse_v3_payload_directory_slice(payload)?;
        for e in entries.iter() {
            if e.tier_id >= 0x80 || (e.plane_flags & PLANE_FLAG_SIDEBAND) != 0 {
                continue;
            }
            if (e.plane_flags & PLANE_FLAG_NATIVE_REMAINDER) != 0 {
                if e.elem_dtype != native_dtype {
                    return Err(format!(
                        "native remainder dtype mismatch: plane elem_dtype={} != native_dtype={}",
                        e.elem_dtype, native_dtype
                    ));
                }
                continue;
            }
            if e.encoding == ENC_PASSTHROUGH || disabled_mask == 0 {
                continue;
            }
            if e.encoding == ENC_LEGACY_CASCADE_V2_COMPAT {
                return Err(format!(
                    "disabled dtype violation: ENC_LEGACY_CASCADE_V2_COMPAT emitted under mask 0x{:x}",
                    disabled_mask
                ));
            }
            if (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0 {
                if e.elem_dtype == native_dtype {
                    continue;
                }
            } else if (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0 {
                let plane_slice = v3_plane_slice(payload, e)?;
                let shdr = parse_swizzled_tile_plane_header(plane_slice)?;
                if !self.allows_swizzled_subfmt(shdr.subfmt, e.elem_dtype) {
                    return Err(format!(
                        "disabled dtype violation: swizzled tile subfmt={} elem_dtype={} emitted under mask 0x{:x}",
                        shdr.subfmt, e.elem_dtype, disabled_mask
                    ));
                }
                continue;
            }
            if (e.tier_id == 1 || e.encoding == ENC_SPARSE_2OF4) && !self.allows_sparse_int4() {
                return Err(format!(
                    "disabled dtype violation: SparseInt4 plane (tier={}, enc={}) emitted under mask 0x{:x}",
                    e.tier_id, e.encoding, disabled_mask
                ));
            }
            if (e.tier_id == 3
                || matches!(e.encoding, 1 | 2 | 3 | 4 | 20 | 22 | 24 | ENC_MULTI_SLICE_INT4))
                && !self.allows_dense_int4()
            {
                return Err(format!(
                    "disabled dtype violation: DenseInt4 plane (tier={}, enc={}) emitted under mask 0x{:x}",
                    e.tier_id, e.encoding, disabled_mask
                ));
            }
            if matches!(e.encoding, 5 | 6 | 21) && !self.allows_fp4() {
                return Err(format!(
                    "disabled dtype violation: FP4 plane (tier={}, enc={}) emitted under mask 0x{:x}",
                    e.tier_id, e.encoding, disabled_mask
                ));
            }
            if matches!(e.encoding, 7 | 8) && !self.allows_fp8() {
                return Err(format!(
                    "disabled dtype violation: FP8 plane (tier={}, enc={}) emitted under mask 0x{:x}",
                    e.tier_id, e.encoding, disabled_mask
                ));
            }
            if matches!(e.encoding, 19 | 25 | ENC_SWIZZLED_INT8) && !self.allows_int8() {
                return Err(format!(
                    "disabled dtype violation: INT8 plane (tier={}, enc={}) emitted under mask 0x{:x}",
                    e.tier_id, e.encoding, disabled_mask
                ));
            }
            if let Some(dt) = DtypeCode::from_u8(e.elem_dtype) {
                let allowed = match dt {
                    DtypeCode::I4 | DtypeCode::U4 if e.tier_id == 1 => self.allows_sparse_int4(),
                    _ => self.allows_dtype_code(dt),
                };
                if !allowed {
                    return Err(format!(
                        "disabled dtype violation: quantized plane {:?} (tier={}, enc={}) emitted under mask 0x{:x}",
                        dt, e.tier_id, e.encoding, disabled_mask
                    ));
                }
            }
        }
        Ok(())
    }

    /// Parse a comma-, semicolon-, or whitespace-delimited list of disabled data-type names into a `DisabledDtypesMask`.
    ///
    /// Returns an `Err` naming the unrecognized token if an invalid label is supplied.
    ///
    /// Used by: `parse_disabled_dtypes_csv`, `parse_disabled_dtypes_flags`, and `from_env`.
    /// Calls: `DisabledDtypesMask::set`.
    pub fn from_csv(csv: &str) -> Result<Self, String> {
        let mut mask = Self::NONE;
        for raw_tok in csv.split([',', ';', ' ']) {
            let tok = raw_tok.trim().to_ascii_lowercase();
            if tok.is_empty() || tok == "none" {
                continue;
            }
            match tok.as_str() {
                "fp4" | "nvfp4" | "e2m1" | "nf4" | "f4" => mask.set(Self::FP4),
                "int4" | "i4" | "u4" | "uint4" => mask.set(Self::INT4),
                "sparse-int4" | "sparse_int4" | "sparse-i4" | "sparse_i4" | "2of4" | "2:4" => {
                    mask.set(Self::SPARSE_INT4)
                }
                "dense-int4" | "dense_int4" | "dense-i4" | "dual-int4" | "dual_int4" => {
                    mask.set(Self::DENSE_INT4)
                }
                "fp8" | "f8" | "e4m3" | "e5m2" | "f8_e4m3" | "f8_e5m2" | "ue4m3" => {
                    mask.set(Self::FP8)
                }
                "int8" | "i8" | "u8" | "uint8" => mask.set(Self::INT8),
                "bf16" | "bfloat16" => mask.set(Self::BF16),
                "fp16" | "f16" | "float16" | "half" => mask.set(Self::FP16),
                "fp32" | "f32" | "float32" | "float" => mask.set(Self::FP32),
                "fp64" | "f64" | "float64" | "double" => mask.set(Self::F64),
                _ => return Err(format!("unknown dtype in disable-dtypes: '{}'", raw_tok.trim())),
            }
        }
        Ok(mask)
    }

    /// Read and parse `LSI4_DISABLE_DTYPES` (falling back to `BITLOCK_DISABLE_DTYPES` when unset) from the process environment.
    ///
    /// Used by: `parse_disabled_dtypes_flags` and `crate::cli::args::CommonFlags::resolve_disabled_mask`.
    /// Calls: `std::env::var`, `DisabledDtypesMask::from_csv`.
    pub fn from_env() -> Result<Self, String> {
        match std::env::var("LSI4_DISABLE_DTYPES") {
            Ok(v) if !v.trim().is_empty() => Self::from_csv(&v),
            Ok(_) | Err(std::env::VarError::NotPresent) => match std::env::var("BITLOCK_DISABLE_DTYPES") {
                Ok(b) if !b.trim().is_empty() => Self::from_csv(&b),
                Ok(_) | Err(std::env::VarError::NotPresent) => Ok(Self::NONE),
                Err(e) => Err(format!("failed reading BITLOCK_DISABLE_DTYPES: {}", e)),
            },
            Err(e) => Err(format!("failed reading LSI4_DISABLE_DTYPES: {}", e)),
        }
    }

    /// Read and parse `LSI4_ENABLE_DTYPES` (falling back to `BITLOCK_ENABLE_DTYPES` when unset) from the process environment.
    ///
    /// Used by: `crate::cli::args::CommonFlags::resolve_disabled_mask` to clear architecture-default `DISABLE_FP4` bits.
    /// Calls: `std::env::var`, `DisabledDtypesMask::from_csv`.
    pub fn from_enable_env() -> Result<Self, String> {
        match std::env::var("LSI4_ENABLE_DTYPES") {
            Ok(v) if !v.trim().is_empty() => Self::from_csv(&v),
            Ok(_) | Err(std::env::VarError::NotPresent) => match std::env::var("BITLOCK_ENABLE_DTYPES") {
                Ok(b) if !b.trim().is_empty() => Self::from_csv(&b),
                Ok(_) | Err(std::env::VarError::NotPresent) => Ok(Self::NONE),
                Err(e) => Err(format!("failed reading BITLOCK_ENABLE_DTYPES: {}", e)),
            },
            Err(e) => Err(format!("failed reading LSI4_ENABLE_DTYPES: {}", e)),
        }
    }

    /// Format this bitmask as canonical ordered lowercase string tokens (`"fp4"`, `"int4"` or `"sparse-int4"`/`"dense-int4"`, etc.).
    ///
    /// Used by: `disabled_dtypes_names`.
    /// Calls: `allows_*` predicates.
    pub fn to_disabled_names(self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if !self.allows_fp4() {
            out.push("fp4");
        }
        if (self.0 & Self::INT4) == Self::INT4 {
            out.push("int4");
        } else {
            if !self.allows_sparse_int4() {
                out.push("sparse-int4");
            }
            if !self.allows_dense_int4() {
                out.push("dense-int4");
            }
        }
        if !self.allows_fp8() {
            out.push("fp8");
        }
        if !self.allows_int8() {
            out.push("int8");
        }
        if !self.allows_bf16() {
            out.push("bf16");
        }
        if !self.allows_fp16() {
            out.push("fp16");
        }
        if !self.allows_fp32() {
            out.push("fp32");
        }
        if !self.allows_f64() {
            out.push("f64");
        }
        out
    }
}

/// Structured boolean toggle set for all 10 `--disable-*` / YAML `disable:` options.
///
/// Used by: `crate::cli::yaml_config::BitLockYamlConfig`, `crate::cli::args::CommonFlags`, and `crate::config_yaml`.
/// Calls: `DisabledDtypesMask` conversion helpers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DisableConfig {
    /// Disable 4-bit floating-point (`fp4`).
    pub fp4: bool,
    /// Disable both sparse and dense 4-bit integer (`int4`).
    pub int4: bool,
    /// Disable 2-of-4 sparse 4-bit integer (`sparse-int4`).
    pub sparse_int4: bool,
    /// Disable dense 4-bit integer (`dense-int4`).
    pub dense_int4: bool,
    /// Disable 8-bit floating-point (`fp8`).
    pub fp8: bool,
    /// Disable 8-bit integer (`int8`).
    pub int8: bool,
    /// Disable 16-bit brain floating-point (`bf16`).
    pub bf16: bool,
    /// Disable 16-bit IEEE-754 half-precision floating-point (`fp16`).
    pub fp16: bool,
    /// Disable 32-bit IEEE-754 single-precision floating-point (`fp32`).
    pub fp32: bool,
    /// Disable 64-bit IEEE-754 double-precision floating-point (`f64`).
    pub f64: bool,
}

impl DisableConfig {
    /// Return the 10 `(canonical_name, is_disabled)` pairs in deterministic CLI/YAML order.
    ///
    /// Used by: `to_disabled_tokens` and `crate::cli::args::CommonFlags::resolve_disabled_mask`.
    /// Calls: None.
    #[inline]
    pub const fn as_flag_pairs(&self) -> [(&'static str, bool); 10] {
        [
            ("fp4", self.fp4),
            ("int4", self.int4),
            ("sparse-int4", self.sparse_int4),
            ("dense-int4", self.dense_int4),
            ("fp8", self.fp8),
            ("int8", self.int8),
            ("bf16", self.bf16),
            ("fp16", self.fp16),
            ("fp32", self.fp32),
            ("f64", self.f64),
        ]
    }

    /// Merge boolean `disable:` toggles with `extra_csv` strings into deduplicated canonical hyphenated tokens.
    ///
    /// Used by: `crate::cli::yaml_config` tests and external configuration serializers.
    /// Calls: `DisableConfig::as_flag_pairs`.
    pub fn to_disabled_tokens(&self, extra_csv: &[String]) -> Vec<String> {
        let mut out = Vec::new();
        for (name, flag) in self.as_flag_pairs() {
            if flag {
                out.push(name.to_string());
            }
        }
        for raw in extra_csv {
            for part in raw.split(',') {
                let s = part.trim().to_ascii_lowercase().replace('_', "-");
                if !s.is_empty() && !out.iter().any(|existing| existing == &s) {
                    out.push(s);
                }
            }
        }
        out
    }

    /// Convert all `true` toggles in this `DisableConfig` into their corresponding `DISABLE_*` bitmask (`false` stays neutral `0`).
    ///
    /// Used by: `crate::cli::args::CommonFlags::apply_yaml` for both `disable:` and `enable:` YAML sections.
    /// Calls: None.
    #[inline]
    pub const fn to_mask(&self) -> u32 {
        let mut m = 0u32;
        if self.fp4 {
            m |= DISABLE_FP4;
        }
        if self.int4 {
            m |= DISABLE_INT4;
        }
        if self.sparse_int4 {
            m |= DISABLE_SPARSE_INT4;
        }
        if self.dense_int4 {
            m |= DISABLE_DENSE_INT4;
        }
        if self.fp8 {
            m |= DISABLE_FP8;
        }
        if self.int8 {
            m |= DISABLE_INT8;
        }
        if self.bf16 {
            m |= DISABLE_BF16;
        }
        if self.fp16 {
            m |= DISABLE_FP16;
        }
        if self.fp32 {
            m |= DISABLE_FP32;
        }
        if self.f64 {
            m |= DISABLE_F64;
        }
        m
    }
}

/// Canonical `(cli_name, disable_bit)` lookup table across all 10 user-configurable data-type toggles.
///
/// Used by: `crate::cli::args::CommonFlags::try_consume` and `crate::cli::yaml_config::parse_yaml_str`.
/// Calls: None.
pub const CANONICAL_DTYPE_FLAG_BITS: [(&str, u32); 10] = [
    ("fp4", DISABLE_FP4),
    ("int4", DISABLE_INT4),
    ("sparse-int4", DISABLE_SPARSE_INT4),
    ("dense-int4", DISABLE_DENSE_INT4),
    ("fp8", DISABLE_FP8),
    ("int8", DISABLE_INT8),
    ("bf16", DISABLE_BF16),
    ("fp16", DISABLE_FP16),
    ("fp32", DISABLE_FP32),
    ("f64", DISABLE_F64),
];

/// Return the default disabled-dtype bitmask for `target_arch`: `0` on compiler-verified native-`FP4`
/// Tensor/Matrix-Core targets (`gfx950`, `gfx1250`, `gfx1251`, Blackwell `sm_100`/`sm_120`), and
/// `DISABLE_FP4` (`1 << 0`) on `gfx120x` (`gfx1200`/`gfx1201`), `gfx942`, `cpu`, `vulkan`, `None`, and all other arches.
///
/// Used by: `resolve_disabled_mask_for_arch` and unit/CLI tests.
/// Calls: `arch_has_native_fp4_tensor_cores`.
#[inline]
pub fn default_disabled_mask_for_arch(target_arch: Option<&str>) -> u32 {
    if arch_has_native_fp4_tensor_cores(target_arch) {
        0
    } else {
        DISABLE_FP4
    }
}

/// Resolve the effective disabled-dtype bitmask for `target_arch`, applying environment (`LSI4_ENABLE_DTYPES` /
/// `LSI4_DISABLE_DTYPES`), YAML (`enable:` / `disable:`), and command-line (`--fp4=true` / `--enable-*` /
/// `--disable-*`) overrides in increasing precedence order.
///
/// Exactness: Starts from `default_disabled_mask_for_arch(target_arch)`, then applies `&= !enable` followed by
/// `|= disable` at each layer (`env -> yaml -> cli`) so explicit `--fp4=true` or `enable.fp4: true` clears
/// `DISABLE_FP4` on `gfx1201`, while `--fp4=false` or `--disable-fp4` sets `DISABLE_FP4` even on `gfx950`/`gfx1250`.
///
/// Used by: `crate::cli::args::CommonFlags::resolve_disabled_mask` and unit/integration tests.
/// Calls: `default_disabled_mask_for_arch`.
#[inline]
pub fn resolve_disabled_mask_for_arch(
    target_arch: Option<&str>,
    env_disable: u32,
    env_enable: u32,
    yaml_disable: u32,
    yaml_enable: u32,
    cli_disable: u32,
    cli_enable: u32,
) -> u32 {
    let mut mask = default_disabled_mask_for_arch(target_arch);
    mask &= !env_enable;
    mask |= env_disable;
    mask &= !yaml_enable;
    mask |= yaml_disable;
    mask &= !cli_enable;
    mask |= cli_disable;
    mask
}

/// Parse a CSV string of disabled data-type labels into a raw `u32` bitmask, returning `Err` on unknown names.
///
/// Used by: CLI flag validation and integration tests.
/// Calls: `DisabledDtypesMask::from_csv`.
#[inline]
pub fn parse_disabled_dtypes_csv(csv: &str) -> Result<u32, String> {
    DisabledDtypesMask::from_csv(csv).map(|m| m.0)
}

/// Parse a CSV string of disabled data-type labels into a raw `u32` bitmask, returning `0` on parse error (C-ABI semantics).
///
/// Used by: `effective_disabled_dtypes_mask` and C-ABI `lsi4_parse_disabled_dtypes`.
/// Calls: `DisabledDtypesMask::from_csv`.
#[inline]
pub fn parse_disabled_dtypes_csv_lossy(csv: &str) -> u32 {
    DisabledDtypesMask::from_csv(csv).map(|m| m.0).unwrap_or(0)
}

/// Combine process environment variables (`LSI4_DISABLE_DTYPES` / `BITLOCK_DISABLE_DTYPES`), optional
/// `--disable-dtypes <csv>`, and individual `--disable-*` booleans into a validated `u32` bitmask.
///
/// Used by: `crate::cli::args::CommonFlags::resolve_disabled_mask` and `cli_and_abi_integration.rs`.
/// Calls: `DisabledDtypesMask::from_env`, `DisabledDtypesMask::from_csv`.
pub fn parse_disabled_dtypes_flags(
    cli_csv: Option<&str>,
    individual_flags: &[(&str, bool)],
) -> Result<u32, String> {
    let mut mask = DisabledDtypesMask::from_env()?.0;
    if let Some(csv) = cli_csv {
        mask |= DisabledDtypesMask::from_csv(csv)?.0;
    }
    for &(name, enabled) in individual_flags {
        if enabled {
            mask |= DisabledDtypesMask::from_csv(name)?.0;
        }
    }
    Ok(mask)
}

/// Compute the effective runtime `u32` disable bitmask by optionally ORing `LSI4_DISABLE_DTYPES` into `explicit_mask`.
///
/// Used by: Runtime context initialization and C-ABI `lsi4_effective_disabled_dtypes`.
/// Calls: `parse_disabled_dtypes_csv_lossy`.
pub fn effective_disabled_dtypes_mask(explicit_mask: u32, honor_env: bool) -> u32 {
    let mut mask = explicit_mask;
    if honor_env {
        if let Ok(env_val) = std::env::var("LSI4_DISABLE_DTYPES") {
            mask |= parse_disabled_dtypes_csv_lossy(&env_val);
        }
    }
    mask
}

/// Convert a raw `u32` disable bitmask into canonical owned lowercase string names for `config.json` and CLI env propagation.
///
/// Used by: `crate::cli::args::CommonFlags::propagate_runtime_env`, `crate::cli::commands_emit_configs`, and `crate::cli::commands_bench`.
/// Calls: `DisabledDtypesMask::to_disabled_names`.
pub fn disabled_dtypes_names(mask: u32) -> Vec<String> {
    DisabledDtypesMask(mask)
        .to_disabled_names()
        .into_iter()
        .map(|s| s.to_string())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decoupled_sparse_and_dense_int4_bits() {
        let m_s = DisabledDtypesMask::from_csv("sparse-int4").unwrap();
        let m_d = DisabledDtypesMask::from_csv("dense-int4").unwrap();
        let m_both = DisabledDtypesMask::from_csv("int4").unwrap();
        assert!(!m_s.allows_sparse_int4() && m_s.allows_dense_int4());
        assert!(m_d.allows_sparse_int4() && !m_d.allows_dense_int4());
        assert_eq!(m_s.0 | m_d.0, m_both.0);
        assert_eq!(disabled_dtypes_names(m_both.0), vec!["int4"]);
    }

    #[test]
    fn test_arch_default_disable_fp4_and_override_precedence() {
        for arch in [None, Some("gfx1200"), Some("gfx1201"), Some("gfx942"), Some("cpu"), Some("vulkan")] {
            assert_eq!(default_disabled_mask_for_arch(arch), DISABLE_FP4);
        }
        for arch in [Some("gfx950"), Some("gfx1250"), Some("gfx1251"), Some("sm_100"), Some("sm_120")] {
            assert_eq!(default_disabled_mask_for_arch(arch), 0);
        }
        // Default on gfx1201 disables FP4; YAML or CLI enable clears it; CLI disable overrides YAML enable.
        assert_eq!(
            resolve_disabled_mask_for_arch(Some("gfx1201"), 0, 0, 0, 0, 0, 0),
            DISABLE_FP4
        );
        assert_eq!(
            resolve_disabled_mask_for_arch(Some("gfx1201"), 0, 0, 0, DISABLE_FP4, 0, 0),
            0
        );
        assert_eq!(
            resolve_disabled_mask_for_arch(Some("gfx1201"), 0, 0, 0, 0, 0, DISABLE_FP4),
            0
        );
        assert_eq!(
            resolve_disabled_mask_for_arch(Some("gfx1201"), 0, 0, 0, DISABLE_FP4, DISABLE_FP4, 0),
            DISABLE_FP4
        );
        assert_eq!(
            resolve_disabled_mask_for_arch(Some("gfx950"), 0, 0, 0, 0, DISABLE_FP4, 0),
            DISABLE_FP4
        );
    }
}

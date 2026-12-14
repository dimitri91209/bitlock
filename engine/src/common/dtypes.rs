// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Canonical data-type identifiers, floating-point format specifications, and byte-width helpers.
//!
//! Defines the single source of truth for numeric data-type codes (`0..=22`), `.safetensors`
//! string mappings, bit-level floating-point format parameters (`FloatFormat` and `FloatSpec`),
//! and element byte-length computations shared across Rust quantization, container streaming,
//! command-line tools, runtime execution, C application binary interface headers, and tests.
//!
//! Used by: `crate::common::{float_formats, disable_flags, safetensors_header, gpu_abi_layout}`,
//! `crate::cli`, `crate::verification`, and integration tests in `engine/tests/`.
//! Calls: Standard library traits and `serde` serialization traits only.

use serde::{Deserialize, Serialize};

/// Automatic data-type sentinel (`0`), instructing runtime calls to infer the tensor data type.
/// Used by: `crate::common::gpu_abi_layout::Lsi4AuxTensors::default` and C application binary interface callers.
/// Calls: None (constant).
pub const LSI4_DTYPE_AUTO: u8 = 0;

/// 8-bit floating-point format with 1 sign bit, 5 exponent bits, and 2 mantissa bits (`1`).
/// Used by: `DtypeCode::F8E5M2`, `FloatFormat::F8E5M2`, and `safetensors_dtype_to_code`.
/// Calls: None (constant).
pub const LSI4_DTYPE_F8_E5M2: u8 = 1;

/// 8-bit floating-point format with 1 sign bit, 4 exponent bits, and 3 mantissa bits (`2`).
/// Used by: `DtypeCode::F8E4M3`, `FloatFormat::F8E4M3`, and `safetensors_dtype_to_code`.
/// Calls: None (constant).
pub const LSI4_DTYPE_F8_E4M3: u8 = 2;

/// 16-bit brain floating-point format with 1 sign bit, 8 exponent bits, and 7 mantissa bits (`3`).
/// Used by: `DtypeCode::BF16`, `FloatFormat::BF16`, and `safetensors_dtype_to_code`.
/// Calls: None (constant).
pub const LSI4_DTYPE_BF16: u8 = 3;

/// Institute of Electrical and Electronics Engineers 754 16-bit half-precision floating-point format (`4`).
/// Used by: `DtypeCode::F16`, `FloatFormat::F16`, and `safetensors_dtype_to_code`.
/// Calls: None (constant).
pub const LSI4_DTYPE_F16: u8 = 4;

/// Institute of Electrical and Electronics Engineers 754 32-bit single-precision floating-point format (`5`).
/// Used by: `DtypeCode::F32`, `FloatFormat::F32`, and `safetensors_dtype_to_code`.
/// Calls: None (constant).
pub const LSI4_DTYPE_F32: u8 = 5;

/// Institute of Electrical and Electronics Engineers 754 64-bit double-precision floating-point format (`6`).
/// Used by: `DtypeCode::F64`, `FloatFormat::F64`, and `safetensors_dtype_to_code`.
/// Calls: None (constant).
pub const LSI4_DTYPE_F64: u8 = 6;

/// Signed 8-bit two's-complement integer format (`7`).
/// Used by: `DtypeCode::I8` and `safetensors_dtype_to_code`.
/// Calls: None (constant).
pub const LSI4_DTYPE_I8: u8 = 7;

/// Unsigned 8-bit integer format (`8`), also used by `.safetensors` shards storing packed byte payloads.
/// Used by: `DtypeCode::U8` and `safetensors_dtype_to_code`.
/// Calls: None (constant).
pub const LSI4_DTYPE_U8: u8 = 8;

/// Packed signed 4-bit two's-complement integer format (`9`), storing two 4-bit nibbles per byte.
/// Used by: `DtypeCode::I4`, `dtype_elem_bits`, and `safetensors_dtype_to_code`.
/// Calls: None (constant).
pub const LSI4_DTYPE_I4_PACKED: u8 = 9;

/// Packed 4-bit micro-scaled floating-point format (`10`) with 1 sign bit, 2 exponent bits, and 1 mantissa bit.
/// Used by: `DtypeCode::Nvfp4`, `CascadeInputFormat::Nvfp4`, and `dtype_elem_bits`.
/// Calls: None (constant).
pub const LSI4_DTYPE_NVFP4: u8 = 10;

/// Packed unsigned 4-bit integer format (`11`), storing two 4-bit unsigned nibbles per byte.
/// Used by: `DtypeCode::U4`, `dtype_elem_bits`, and `safetensors_dtype_to_code`.
/// Calls: None (constant).
pub const LSI4_DTYPE_U4_PACKED: u8 = 11;

/// Packed 4-bit NormalFloat lookup-table format (`12`), storing two 4-bit codebook indices per byte.
/// Used by: `DtypeCode::Nf4` and `dtype_elem_bits`.
/// Calls: None (constant).
pub const LSI4_DTYPE_NF4: u8 = 12;

/// Signed 32-bit two's-complement integer format (`13`).
/// Used by: `DtypeCode::I32` and `safetensors_dtype_to_code`.
/// Calls: None (constant).
pub const LSI4_DTYPE_I32: u8 = 13;

/// Signed 64-bit two's-complement integer format (`14`).
/// Used by: `DtypeCode::I64` and `safetensors_dtype_to_code`.
/// Calls: None (constant).
pub const LSI4_DTYPE_I64: u8 = 14;

/// Unsigned 16-bit integer format (`15`).
/// Used by: `DtypeCode::U16` and `safetensors_dtype_to_code`.
/// Calls: None (constant).
pub const LSI4_DTYPE_U16: u8 = 15;

/// Signed 16-bit two's-complement integer format (`16`).
/// Used by: `DtypeCode::I16` and `safetensors_dtype_to_code`.
/// Calls: None (constant).
pub const LSI4_DTYPE_I16: u8 = 16;

/// Unsigned 32-bit integer format (`17`).
/// Used by: `DtypeCode::U32` and `safetensors_dtype_to_code`.
/// Calls: None (constant).
pub const LSI4_DTYPE_U32: u8 = 17;

/// Unsigned 64-bit integer format (`18`).
/// Used by: `DtypeCode::U64` and `safetensors_dtype_to_code`.
/// Calls: None (constant).
pub const LSI4_DTYPE_U64: u8 = 18;

/// 1-byte boolean tensor element format (`19`).
/// Used by: `DtypeCode::Bool` and `safetensors_dtype_to_code`.
/// Calls: None (constant).
pub const LSI4_DTYPE_BOOL: u8 = 19;

/// Unclassified passthrough byte-stream tensor format (`20`).
/// Used by: `DtypeCode::Other` and `safetensors_dtype_to_code`.
/// Calls: None (constant).
pub const LSI4_DTYPE_OTHER: u8 = 20;

/// Unsigned 8-bit micro-block scale format with 4 exponent bits and 3 mantissa bits (`21`).
/// Used by: `dtype_elem_bits` and companion scale descriptors for 4-bit micro-scaled weights.
/// Calls: None (constant).
pub const LSI4_DTYPE_UE4M3: u8 = 21;

/// Unsigned 8-bit shared power-of-two exponent scale format with 8 exponent bits and 0 mantissa bits (`22`).
/// Used by: `dtype_elem_bits` and block-floating-point scale descriptors.
/// Calls: None (constant).
pub const LSI4_DTYPE_E8M0: u8 = 22;

/// Compatibility constant alias for `LSI4_DTYPE_F8_E5M2` (`1`).
/// Used by: Container streaming headers and integration tests.
/// Calls: None (constant).
pub const DTYPE_CODE_F8_E5M2: u8 = LSI4_DTYPE_F8_E5M2;

/// Compatibility constant alias for `LSI4_DTYPE_F8_E4M3` (`2`).
/// Used by: Container streaming headers and integration tests.
/// Calls: None (constant).
pub const DTYPE_CODE_F8_E4M3: u8 = LSI4_DTYPE_F8_E4M3;

/// Compatibility constant alias for `LSI4_DTYPE_BF16` (`3`).
/// Used by: Container streaming headers and integration tests.
/// Calls: None (constant).
pub const DTYPE_CODE_BF16: u8 = LSI4_DTYPE_BF16;

/// Compatibility constant alias for `LSI4_DTYPE_F16` (`4`).
/// Used by: Container streaming headers and integration tests.
/// Calls: None (constant).
pub const DTYPE_CODE_F16: u8 = LSI4_DTYPE_F16;

/// Compatibility constant alias for `LSI4_DTYPE_F32` (`5`).
/// Used by: Container streaming headers and integration tests.
/// Calls: None (constant).
pub const DTYPE_CODE_F32: u8 = LSI4_DTYPE_F32;

/// Compatibility constant alias for `LSI4_DTYPE_F64` (`6`).
/// Used by: Container streaming headers and integration tests.
/// Calls: None (constant).
pub const DTYPE_CODE_F64: u8 = LSI4_DTYPE_F64;

/// Compatibility constant alias for `LSI4_DTYPE_I8` (`7`).
/// Used by: Container streaming headers and integration tests.
/// Calls: None (constant).
pub const DTYPE_CODE_I8: u8 = LSI4_DTYPE_I8;

/// Compatibility constant alias for `LSI4_DTYPE_U8` (`8`).
/// Used by: Container streaming headers and integration tests.
/// Calls: None (constant).
pub const DTYPE_CODE_U8: u8 = LSI4_DTYPE_U8;

/// Compatibility constant alias for `LSI4_DTYPE_I4_PACKED` (`9`).
/// Used by: Container streaming headers and integration tests.
/// Calls: None (constant).
pub const DTYPE_CODE_I4_PACKED: u8 = LSI4_DTYPE_I4_PACKED;

/// Compatibility constant alias for `LSI4_DTYPE_NVFP4` (`10`).
/// Used by: Container streaming headers and integration tests.
/// Calls: None (constant).
pub const DTYPE_CODE_NVFP4: u8 = LSI4_DTYPE_NVFP4;

/// Compatibility constant alias for `LSI4_DTYPE_U4_PACKED` (`11`).
/// Used by: Container streaming headers and integration tests.
/// Calls: None (constant).
pub const DTYPE_CODE_U4_PACKED: u8 = LSI4_DTYPE_U4_PACKED;

/// Compatibility constant alias for `LSI4_DTYPE_NF4` (`12`).
/// Used by: Container streaming headers and integration tests.
/// Calls: None (constant).
pub const DTYPE_CODE_NF4: u8 = LSI4_DTYPE_NF4;

/// Compatibility constant alias for `LSI4_DTYPE_I32` (`13`).
/// Used by: Container streaming headers and integration tests.
/// Calls: None (constant).
pub const DTYPE_CODE_I32: u8 = LSI4_DTYPE_I32;

/// Compatibility constant alias for `LSI4_DTYPE_I64` (`14`).
/// Used by: Container streaming headers and integration tests.
/// Calls: None (constant).
pub const DTYPE_CODE_I64: u8 = LSI4_DTYPE_I64;

/// Compatibility constant alias for `LSI4_DTYPE_U16` (`15`).
/// Used by: Container streaming headers and integration tests.
/// Calls: None (constant).
pub const DTYPE_CODE_U16: u8 = LSI4_DTYPE_U16;

/// Compatibility constant alias for `LSI4_DTYPE_I16` (`16`).
/// Used by: Container streaming headers and integration tests.
/// Calls: None (constant).
pub const DTYPE_CODE_I16: u8 = LSI4_DTYPE_I16;

/// Compatibility constant alias for `LSI4_DTYPE_U32` (`17`).
/// Used by: Container streaming headers and integration tests.
/// Calls: None (constant).
pub const DTYPE_CODE_U32: u8 = LSI4_DTYPE_U32;

/// Compatibility constant alias for `LSI4_DTYPE_U64` (`18`).
/// Used by: Container streaming headers and integration tests.
/// Calls: None (constant).
pub const DTYPE_CODE_U64: u8 = LSI4_DTYPE_U64;

/// Compatibility constant alias for `LSI4_DTYPE_BOOL` (`19`).
/// Used by: Container streaming headers and integration tests.
/// Calls: None (constant).
pub const DTYPE_CODE_BOOL: u8 = LSI4_DTYPE_BOOL;

/// Compatibility constant alias for `LSI4_DTYPE_OTHER` (`20`).
/// Used by: Container streaming headers and integration tests.
/// Calls: None (constant).
pub const DTYPE_CODE_OTHER: u8 = LSI4_DTYPE_OTHER;

/// Supported native floating-point formats parameterized by exponent and mantissa bit widths.
///
/// Each variant maps bijectively onto a `FloatSpec` describing its IEEE-754 or Open Compute Project
/// 8-bit floating-point bit layout so quantization and dequantization routines operate on exact
/// integer bit fields without intermediate rounding.
///
/// Used by: `FloatSpec`, `DtypeCode::to_float_format`, `CascadeInputFormat`, and `crate::common::float_formats`.
/// Calls: `FloatFormat::spec`, `FloatFormat::short_name`, `FloatFormat::safetensors_dtype`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FloatFormat {
    /// 8-bit floating-point format with 5 exponent bits (bias 15) and 2 mantissa bits.
    F8E5M2,
    /// 8-bit floating-point format with 4 exponent bits (bias 7) and 3 mantissa bits (finite-only, `0x7F`/`0xFF` not-a-number).
    F8E4M3,
    /// 16-bit brain floating-point format with 8 exponent bits (bias 127) and 7 mantissa bits.
    BF16,
    /// 16-bit IEEE-754 half-precision floating-point format with 5 exponent bits (bias 15) and 10 mantissa bits.
    F16,
    /// 32-bit IEEE-754 single-precision floating-point format with 8 exponent bits (bias 127) and 23 mantissa bits.
    F32,
    /// 64-bit IEEE-754 double-precision floating-point format with 11 exponent bits (bias 1023) and 52 mantissa bits.
    F64,
}

/// Bit-level structural parameters of a `FloatFormat`.
///
/// Records exact bit widths (`1 + e_bits + p_bits == total_bits`), byte width (`total_bits / 8`),
/// exponent bias, maximum normal biased exponent, 4-bit octave slice count, and C-ABI `dtype_code`.
///
/// Used by: `FloatFormat::spec` and bit-exact floating-point classifiers/decomposers.
/// Calls: None (plain data structure).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FloatSpec {
    /// Enumerated floating-point format variant.
    pub format: FloatFormat,
    /// Total bit width per scalar element (`8`, `16`, `32`, or `64`).
    pub total_bits: u32,
    /// Byte width per scalar element (`1`, `2`, `4`, or `8`).
    pub byte_width: usize,
    /// Number of biased exponent bits (`4`, `5`, `8`, or `11`).
    pub e_bits: u32,
    /// Number of explicit trailing mantissa bits (`2`, `3`, `7`, `10`, `23`, or `52`).
    pub p_bits: u32,
    /// Exponent bias subtracted from normal biased exponents (`7`, `15`, `127`, or `1023`).
    pub bias: i32,
    /// Largest biased exponent value representing a finite normal number (`15`, `30`, `254`, or `2046`).
    pub max_normal_exp: u32,
    /// Number of 4-bit integer slices required to cover the full normal significand (`1 + p_bits` bits).
    pub n_slices: usize,
    /// Canonical numeric data-type identifier (`1..=6`) matching `include/lsi4_runtime.h::Lsi4DtypeCode`.
    pub dtype_code: u8,
}

impl FloatFormat {
    /// Return the exact bit-field specification for this floating-point format.
    ///
    /// Mathematical exactness: Every constant matches the IEEE-754 or Open Compute Project FP8
    /// bit-layout specification (`1 + e_bits + p_bits == total_bits`), and `n_slices` satisfies
    /// `4 * n_slices - 1 >= 1 + p_bits` so signed/unsigned 4-bit slicing spans every mantissa bit.
    ///
    /// Used by: `CascadeInputFormat::dtype_code` and `crate::common::float_formats`.
    /// Calls: None (pure table lookup).
    #[inline]
    pub const fn spec(self) -> FloatSpec {
        match self {
            FloatFormat::F8E5M2 => FloatSpec {
                format: self,
                total_bits: 8,
                byte_width: 1,
                e_bits: 5,
                p_bits: 2,
                bias: 15,
                max_normal_exp: 30,
                n_slices: 2,
                dtype_code: LSI4_DTYPE_F8_E5M2,
            },
            FloatFormat::F8E4M3 => FloatSpec {
                format: self,
                total_bits: 8,
                byte_width: 1,
                e_bits: 4,
                p_bits: 3,
                bias: 7,
                max_normal_exp: 15,
                n_slices: 2,
                dtype_code: LSI4_DTYPE_F8_E4M3,
            },
            FloatFormat::BF16 => FloatSpec {
                format: self,
                total_bits: 16,
                byte_width: 2,
                e_bits: 8,
                p_bits: 7,
                bias: 127,
                max_normal_exp: 254,
                n_slices: 3,
                dtype_code: LSI4_DTYPE_BF16,
            },
            FloatFormat::F16 => FloatSpec {
                format: self,
                total_bits: 16,
                byte_width: 2,
                e_bits: 5,
                p_bits: 10,
                bias: 15,
                max_normal_exp: 30,
                n_slices: 4,
                dtype_code: LSI4_DTYPE_F16,
            },
            FloatFormat::F32 => FloatSpec {
                format: self,
                total_bits: 32,
                byte_width: 4,
                e_bits: 8,
                p_bits: 23,
                bias: 127,
                max_normal_exp: 254,
                n_slices: 7,
                dtype_code: LSI4_DTYPE_F32,
            },
            FloatFormat::F64 => FloatSpec {
                format: self,
                total_bits: 64,
                byte_width: 8,
                e_bits: 11,
                p_bits: 52,
                bias: 1023,
                max_normal_exp: 2046,
                n_slices: 15,
                dtype_code: LSI4_DTYPE_F64,
            },
        }
    }

    /// Return the compact uppercase identifier for human-readable reports (`"BF16"`, `"F32"`, etc.).
    ///
    /// Used by: Diagnostics, verification summaries, and benchmark reports.
    /// Calls: None (pure string lookup).
    #[inline]
    pub const fn short_name(self) -> &'static str {
        match self {
            FloatFormat::F8E5M2 => "F8E5M2",
            FloatFormat::F8E4M3 => "F8E4M3",
            FloatFormat::BF16 => "BF16",
            FloatFormat::F16 => "F16",
            FloatFormat::F32 => "F32",
            FloatFormat::F64 => "F64",
        }
    }

    /// Return the canonical `.safetensors` JSON header `"dtype"` string for this format.
    ///
    /// Used by: `.safetensors` header writers and format round-trip tests.
    /// Calls: None (pure string lookup).
    #[inline]
    pub const fn safetensors_dtype(self) -> &'static str {
        match self {
            FloatFormat::F8E5M2 => "F8_E5M2",
            FloatFormat::F8E4M3 => "F8_E4M3",
            FloatFormat::BF16 => "BF16",
            FloatFormat::F16 => "F16",
            FloatFormat::F32 => "F32",
            FloatFormat::F64 => "F64",
        }
    }

    /// Parse a `.safetensors` JSON header `"dtype"` string into a `FloatFormat` if it is a supported float.
    ///
    /// Used by: `.safetensors` scalar companion readers and streaming quantizer dispatchers.
    /// Calls: None (exact string match).
    #[inline]
    pub fn from_safetensors_dtype(dt: &str) -> Option<Self> {
        match dt {
            "F8_E5M2" => Some(FloatFormat::F8E5M2),
            "F8_E4M3" => Some(FloatFormat::F8E4M3),
            "BF16" => Some(FloatFormat::BF16),
            "F16" => Some(FloatFormat::F16),
            "F32" => Some(FloatFormat::F32),
            "F64" => Some(FloatFormat::F64),
            _ => None,
        }
    }

    /// Convert a numeric `Lsi4DtypeCode` (`1..=6`) into its corresponding `FloatFormat`.
    ///
    /// Used by: `CascadeInputFormat::from_dtype_code` and container chunk decoders.
    /// Calls: None (integer match).
    #[inline]
    pub const fn from_dtype_code(code: u8) -> Option<Self> {
        match code {
            LSI4_DTYPE_F8_E5M2 => Some(FloatFormat::F8E5M2),
            LSI4_DTYPE_F8_E4M3 => Some(FloatFormat::F8E4M3),
            LSI4_DTYPE_BF16 => Some(FloatFormat::BF16),
            LSI4_DTYPE_F16 => Some(FloatFormat::F16),
            LSI4_DTYPE_F32 => Some(FloatFormat::F32),
            LSI4_DTYPE_F64 => Some(FloatFormat::F64),
            _ => None,
        }
    }
}

/// Unified input format enum covering native floating-point formats and 4-bit micro-scaled `NVFP4`.
///
/// Used by: `DtypeCode::to_cascade_input_format` and legacy/streaming tier-cascade chunk codecs.
/// Calls: `FloatFormat::spec`, `FloatFormat::from_dtype_code`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CascadeInputFormat {
    /// Standard IEEE-754 or 8-bit floating-point tensor format (`codes 1..=6`).
    Float(FloatFormat),
    /// Packed 4-bit `E2M1` micro-scaled floating-point tensor format (`code 10`).
    Nvfp4,
}

impl From<FloatFormat> for CascadeInputFormat {
    /// Wrap a `FloatFormat` inside `CascadeInputFormat::Float`.
    ///
    /// Used by: Generic codec entrypoints accepting `impl Into<CascadeInputFormat>`.
    /// Calls: None.
    #[inline]
    fn from(fmt: FloatFormat) -> Self {
        CascadeInputFormat::Float(fmt)
    }
}

impl CascadeInputFormat {
    /// Return the canonical numeric `dtype_code` (`1..=6` or `10`) for this input format.
    ///
    /// Used by: Chunk header serialization.
    /// Calls: `FloatFormat::spec`.
    #[inline]
    pub const fn dtype_code(self) -> u8 {
        match self {
            CascadeInputFormat::Float(ff) => ff.spec().dtype_code,
            CascadeInputFormat::Nvfp4 => LSI4_DTYPE_NVFP4,
        }
    }

    /// Reconstruct a `CascadeInputFormat` from its numeric `dtype_code` (`1..=6` or `10`).
    ///
    /// Used by: Chunk header deserialization.
    /// Calls: `FloatFormat::from_dtype_code`.
    #[inline]
    pub const fn from_dtype_code(code: u8) -> Option<Self> {
        if code == LSI4_DTYPE_NVFP4 {
            Some(CascadeInputFormat::Nvfp4)
        } else {
            match FloatFormat::from_dtype_code(code) {
                Some(ff) => Some(CascadeInputFormat::Float(ff)),
                None => None,
            }
        }
    }
}

/// Canonical 1-byte tensor element data-type enumeration (`codes 1..=20`).
///
/// Matches `include/lsi4_runtime.h::Lsi4DtypeCode` bit-for-bit (`#[repr(u8)]`) so serialized
/// `TensorRuntimeDesc` and `V3PlaneEntry` bytes require zero translation across Rust, C++, and Python.
///
/// Used by: `crate::common::{float_formats, disable_flags, safetensors_header, gpu_abi_layout}` and tests.
/// Calls: `FloatFormat` and `CascadeInputFormat` conversion helpers.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DtypeCode {
    /// 8-bit floating-point (`1` sign, `5` exponent, `2` mantissa).
    F8E5M2 = LSI4_DTYPE_F8_E5M2,
    /// 8-bit floating-point (`1` sign, `4` exponent, `3` mantissa).
    F8E4M3 = LSI4_DTYPE_F8_E4M3,
    /// 16-bit brain floating-point (`1` sign, `8` exponent, `7` mantissa).
    BF16 = LSI4_DTYPE_BF16,
    /// 16-bit IEEE-754 half-precision floating-point (`1` sign, `5` exponent, `10` mantissa).
    F16 = LSI4_DTYPE_F16,
    /// 32-bit IEEE-754 single-precision floating-point (`1` sign, `8` exponent, `23` mantissa).
    F32 = LSI4_DTYPE_F32,
    /// 64-bit IEEE-754 double-precision floating-point (`1` sign, `11` exponent, `52` mantissa).
    F64 = LSI4_DTYPE_F64,
    /// Signed 8-bit integer.
    I8 = LSI4_DTYPE_I8,
    /// Unsigned 8-bit integer.
    U8 = LSI4_DTYPE_U8,
    /// Packed signed 4-bit integer (`2` elements per byte).
    I4 = LSI4_DTYPE_I4_PACKED,
    /// Packed 4-bit `E2M1` micro-scaled floating-point (`2` elements per byte).
    Nvfp4 = LSI4_DTYPE_NVFP4,
    /// Packed unsigned 4-bit integer (`2` elements per byte).
    U4 = LSI4_DTYPE_U4_PACKED,
    /// Packed 4-bit NormalFloat codebook index (`2` elements per byte).
    Nf4 = LSI4_DTYPE_NF4,
    /// Signed 32-bit integer.
    I32 = LSI4_DTYPE_I32,
    /// Signed 64-bit integer.
    I64 = LSI4_DTYPE_I64,
    /// Unsigned 16-bit integer.
    U16 = LSI4_DTYPE_U16,
    /// Signed 16-bit integer.
    I16 = LSI4_DTYPE_I16,
    /// Unsigned 32-bit integer.
    U32 = LSI4_DTYPE_U32,
    /// Unsigned 64-bit integer.
    U64 = LSI4_DTYPE_U64,
    /// 1-byte boolean flag.
    Bool = LSI4_DTYPE_BOOL,
    /// Unclassified raw byte tensor.
    Other = LSI4_DTYPE_OTHER,
}

impl DtypeCode {
    /// Convert a raw byte (`1..=20`) into a typed `DtypeCode`, returning `None` for out-of-range bytes.
    ///
    /// Used by: Binary descriptor and plane-entry validators.
    /// Calls: None (exact discriminant match).
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::F8E5M2),
            2 => Some(Self::F8E4M3),
            3 => Some(Self::BF16),
            4 => Some(Self::F16),
            5 => Some(Self::F32),
            6 => Some(Self::F64),
            7 => Some(Self::I8),
            8 => Some(Self::U8),
            9 => Some(Self::I4),
            10 => Some(Self::Nvfp4),
            11 => Some(Self::U4),
            12 => Some(Self::Nf4),
            13 => Some(Self::I32),
            14 => Some(Self::I64),
            15 => Some(Self::U16),
            16 => Some(Self::I16),
            17 => Some(Self::U32),
            18 => Some(Self::U64),
            19 => Some(Self::Bool),
            20 => Some(Self::Other),
            _ => None,
        }
    }

    /// Map a `.safetensors` JSON `"dtype"` string to its canonical `DtypeCode`.
    ///
    /// Unknown or custom `.safetensors` dtype labels map losslessly to `DtypeCode::Other` so raw
    /// byte passthrough preserves unrecognized tensors without failing checkpoint loads.
    ///
    /// Used by: `safetensors_dtype_to_code` and `crate::common::safetensors_header::SafetensorsTensorMeta::dtype_code`.
    /// Calls: None (exact string match).
    #[inline]
    pub fn from_safetensors_dtype(dt: &str) -> Self {
        match dt {
            "F8_E5M2" => Self::F8E5M2,
            "F8_E4M3" => Self::F8E4M3,
            "BF16" => Self::BF16,
            "F16" => Self::F16,
            "F32" => Self::F32,
            "F64" => Self::F64,
            "I8" => Self::I8,
            "U8" => Self::U8,
            "I4" => Self::I4,
            "U4" => Self::U4,
            "F4_E2M1" | "FP4" => Self::Nvfp4,
            "NF4" => Self::Nf4,
            "I32" => Self::I32,
            "I64" => Self::I64,
            "U16" => Self::U16,
            "I16" => Self::I16,
            "U32" => Self::U32,
            "U64" => Self::U64,
            "BOOL" => Self::Bool,
            _ => Self::Other,
        }
    }

    /// Return the standard `.safetensors` JSON `"dtype"` string used when writing tensor headers.
    ///
    /// Sub-byte formats without universal HuggingFace `.safetensors` tags (`Nvfp4`, `Nf4`, `Other`)
    /// serialize as `"U8"` byte arrays accompanied by explicit descriptor metadata.
    ///
    /// Used by: `.safetensors` shard packagers and dequantizers.
    /// Calls: None (pure string lookup).
    #[inline]
    pub const fn safetensors_dtype(self) -> &'static str {
        match self {
            Self::F8E5M2 => "F8_E5M2",
            Self::F8E4M3 => "F8_E4M3",
            Self::BF16 => "BF16",
            Self::F16 => "F16",
            Self::F32 => "F32",
            Self::F64 => "F64",
            Self::I8 => "I8",
            Self::U8 => "U8",
            Self::I4 => "I4",
            Self::Nvfp4 => "U8",
            Self::U4 => "U4",
            Self::Nf4 => "U8",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::U16 => "U16",
            Self::I16 => "I16",
            Self::U32 => "U32",
            Self::U64 => "U64",
            Self::Bool => "BOOL",
            Self::Other => "U8",
        }
    }

    /// Return the canonical lowercase human-readable name for JSON inspection reports.
    ///
    /// Used by: Checkpoint inspection reports and benchmark summaries.
    /// Calls: None (pure string lookup).
    #[inline]
    pub const fn short_name(self) -> &'static str {
        match self {
            Self::F8E5M2 => "fp8_e5m2",
            Self::F8E4M3 => "fp8_e4m3",
            Self::BF16 => "bf16",
            Self::F16 => "fp16",
            Self::F32 => "fp32",
            Self::F64 => "f64",
            Self::I8 => "int8",
            Self::U8 => "uint8",
            Self::I4 => "int4",
            Self::Nvfp4 => "nvfp4",
            Self::U4 => "uint4",
            Self::Nf4 => "nf4",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U16 => "u16",
            Self::I16 => "i16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::Bool => "bool",
            Self::Other => "other",
        }
    }

    /// Return `true` when two logical elements are packed into each physical byte (`4` bits/element).
    ///
    /// Used by: Logical element-count and byte-length calculations.
    /// Calls: None.
    #[inline]
    pub const fn is_packed_4bit(self) -> bool {
        matches!(self, Self::I4 | Self::Nvfp4 | Self::U4 | Self::Nf4)
    }

    /// Return the physical storage unit width in bytes (`1`, `2`, `4`, or `8`; `1` for packed 4-bit pairs).
    ///
    /// Used by: `crate::common::float_formats::canonical_neg_zero_flush` and unaligned element readers.
    /// Calls: None.
    #[inline]
    pub const fn elem_byte_width(self) -> usize {
        match self {
            Self::F64 | Self::I64 | Self::U64 => 8,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::BF16 | Self::F16 | Self::I16 | Self::U16 => 2,
            _ => 1,
        }
    }

    /// Return the nominal bit width per logical weight element (`4.0`, `8.0`, `16.0`, `32.0`, or `64.0`).
    ///
    /// Used by: Compression ratio and bits-per-weight telemetry calculations.
    /// Calls: None.
    #[inline]
    pub const fn bits_per_weight(self) -> f64 {
        match self {
            Self::I4 | Self::U4 | Self::Nvfp4 | Self::Nf4 => 4.0,
            Self::F8E5M2 | Self::F8E4M3 | Self::I8 | Self::U8 | Self::Bool => 8.0,
            Self::BF16 | Self::F16 | Self::I16 | Self::U16 => 16.0,
            Self::F32 | Self::I32 | Self::U32 => 32.0,
            Self::F64 | Self::I64 | Self::U64 => 64.0,
            Self::Other => 8.0,
        }
    }

    /// Convert floating-point `DtypeCode` variants (`1..=6`) to `FloatFormat`, or `None` for integer/4-bit types.
    ///
    /// Used by: `to_cascade_input_format` and floating-point bit-field codecs.
    /// Calls: None.
    #[inline]
    pub const fn to_float_format(self) -> Option<FloatFormat> {
        match self {
            Self::F8E5M2 => Some(FloatFormat::F8E5M2),
            Self::F8E4M3 => Some(FloatFormat::F8E4M3),
            Self::BF16 => Some(FloatFormat::BF16),
            Self::F16 => Some(FloatFormat::F16),
            Self::F32 => Some(FloatFormat::F32),
            Self::F64 => Some(FloatFormat::F64),
            _ => None,
        }
    }

    /// Convert floating-point and `Nvfp4` variants into `CascadeInputFormat`.
    ///
    /// Used by: Streaming v0.2/v0.3 codec bridges.
    /// Calls: `DtypeCode::to_float_format`.
    #[inline]
    pub const fn to_cascade_input_format(self) -> Option<CascadeInputFormat> {
        match self {
            Self::Nvfp4 => Some(CascadeInputFormat::Nvfp4),
            _ => match self.to_float_format() {
                Some(ff) => Some(CascadeInputFormat::Float(ff)),
                None => None,
            },
        }
    }

    /// Map standard `.safetensors` `"dtype"` strings (`"F8_E5M2"`, `"F8_E4M3"`, `"BF16"`, `"F16"`,
    /// `"F32"`, `"F64"`, `"I8"`, `"U8"`, `"I4"`, `"U4"`, `"I32"`, `"I64"`, `"U16"`, `"I16"`,
    /// `"U32"`, `"U64"`, `"BOOL"`) to 1-byte compact header codes (`1..=9`, `11`, `13..=19`).
    #[inline]
    pub fn to_compact_safetensors_code(dtype: &str) -> Option<u8> {
        if matches!(dtype, "F4_E2M1" | "FP4" | "NF4") {
            return None;
        }
        let dt = Self::from_safetensors_dtype(dtype);
        if matches!(dt, Self::Nvfp4 | Self::Nf4 | Self::Other) {
            None
        } else {
            Some(dt as u8)
        }
    }

    /// Map a 1-byte compact header code (`1..=9`, `11`, `13..=19`) back to its exact `.safetensors` `"dtype"` string.
    #[inline]
    pub const fn from_compact_safetensors_code(code: u8) -> Option<&'static str> {
        match Self::from_u8(code) {
            Some(dt) if !matches!(dt, Self::Nvfp4 | Self::Nf4 | Self::Other) => {
                Some(dt.safetensors_dtype())
            }
            _ => None,
        }
    }
}

/// Return the uppercase `.safetensors` / diagnostic name for a numeric C-ABI `dtype_code` (`1..=20`).
#[inline]
pub const fn dtype_code_name(code: u8) -> &'static str {
    match code {
        DTYPE_CODE_F8_E5M2 => "F8_E5M2",
        DTYPE_CODE_F8_E4M3 => "F8_E4M3",
        DTYPE_CODE_BF16 => "BF16",
        DTYPE_CODE_F16 => "F16",
        DTYPE_CODE_F32 => "F32",
        DTYPE_CODE_F64 => "F64",
        DTYPE_CODE_I8 => "I8",
        DTYPE_CODE_U8 => "U8",
        DTYPE_CODE_I4_PACKED => "I4",
        DTYPE_CODE_NVFP4 => "NVFP4",
        DTYPE_CODE_U4_PACKED => "U4",
        DTYPE_CODE_NF4 => "NF4",
        DTYPE_CODE_I32 => "I32",
        DTYPE_CODE_I64 => "I64",
        DTYPE_CODE_U16 => "U16",
        DTYPE_CODE_I16 => "I16",
        DTYPE_CODE_U32 => "U32",
        DTYPE_CODE_U64 => "U64",
        DTYPE_CODE_BOOL => "BOOL",
        _ => "OTHER",
    }
}

/// Return the physical storage unit width in bytes (`1`, `2`, `4`, or `8`) for a `.safetensors` `"dtype"` string.
#[inline]
pub fn passthrough_elem_width(dtype: &str) -> usize {
    DtypeCode::from_safetensors_dtype(dtype).elem_byte_width()
}

/// Compute the exact raw `.safetensors` payload byte length for a tensor of `dtype` and `shape`.
///
/// Packed 4-bit `.safetensors` types (`"I4"` and `"U4"`) round odd element counts upward via
/// `(elems + 1) / 2`, while byte-aligned types multiply `elems * passthrough_elem_width(dtype)` using `saturating_mul`.
#[inline]
pub fn safetensors_tensor_byte_len(dtype: &str, shape: &[usize]) -> usize {
    let elems = shape.iter().fold(1usize, |a, &d| a.saturating_mul(d));
    match dtype {
        "I4" | "U4" => (elems + 1) / 2,
        _ => elems.saturating_mul(passthrough_elem_width(dtype)),
    }
}

/// Map a `.safetensors` `"dtype"` header string directly to its raw numeric byte code (`1..=20`).
///
/// Used by: `.safetensors` streaming container writers and runtime tensor loaders.
/// Calls: `DtypeCode::from_safetensors_dtype`.
#[inline]
pub fn safetensors_dtype_to_code(dtype: &str) -> u8 {
    DtypeCode::from_safetensors_dtype(dtype) as u8
}

/// Return the exact bit width per logical element for any C-ABI data-type code (`0..=22`).
///
/// Unrecognized codes default to `16` bits (2 bytes) matching runtime fallback conventions.
///
/// Used by: `dtype_byte_len`.
/// Calls: None (integer match).
#[inline]
pub const fn dtype_elem_bits(dtype: u8) -> usize {
    match dtype {
        LSI4_DTYPE_I4_PACKED | LSI4_DTYPE_NVFP4 | LSI4_DTYPE_U4_PACKED | LSI4_DTYPE_NF4 => 4,
        LSI4_DTYPE_F8_E5M2
        | LSI4_DTYPE_F8_E4M3
        | LSI4_DTYPE_I8
        | LSI4_DTYPE_U8
        | LSI4_DTYPE_BOOL
        | LSI4_DTYPE_UE4M3
        | LSI4_DTYPE_E8M0 => 8,
        LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_U16 | LSI4_DTYPE_I16 => 16,
        LSI4_DTYPE_F32 | LSI4_DTYPE_I32 | LSI4_DTYPE_U32 => 32,
        LSI4_DTYPE_F64 | LSI4_DTYPE_I64 | LSI4_DTYPE_U64 => 64,
        _ => 16,
    }
}

/// Compute the exact physical byte length needed to store `elem_count` elements of `dtype`.
///
/// Mathematical exactness: For 4-bit packed formats, odd element counts round upward via
/// `elem_count.div_ceil(2)` so the trailing nibble is never truncated; byte-multiple formats
/// multiply `elem_count * (bits / 8)`.
///
/// Used by: Runtime buffer allocation validators and test fixture builders.
/// Calls: `dtype_elem_bits`.
#[inline]
pub const fn dtype_byte_len(dtype: u8, elem_count: usize) -> usize {
    let bits = dtype_elem_bits(dtype);
    if bits == 4 {
        elem_count.div_ceil(2)
    } else {
        elem_count * (bits / 8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dtype_codes_and_float_specs_bijection() {
        for code in 1u8..=20u8 {
            let dt = DtypeCode::from_u8(code).expect("all codes 1..=20 must be valid");
            assert_eq!(dt as u8, code);
        }
        assert_eq!(DtypeCode::from_u8(0), None);
        assert_eq!(DtypeCode::from_u8(21), None);

        for fmt in [
            FloatFormat::F8E5M2,
            FloatFormat::F8E4M3,
            FloatFormat::BF16,
            FloatFormat::F16,
            FloatFormat::F32,
            FloatFormat::F64,
        ] {
            let sp = fmt.spec();
            assert_eq!(1 + sp.e_bits + sp.p_bits, sp.total_bits);
            assert_eq!(sp.byte_width * 8, sp.total_bits as usize);
            assert_eq!(FloatFormat::from_dtype_code(sp.dtype_code), Some(fmt));
            assert_eq!(FloatFormat::from_safetensors_dtype(fmt.safetensors_dtype()), Some(fmt));
        }

        assert_eq!(dtype_byte_len(LSI4_DTYPE_NVFP4, 65), 33);
        assert_eq!(dtype_byte_len(LSI4_DTYPE_BF16, 64), 128);
        assert_eq!(dtype_byte_len(LSI4_DTYPE_UE4M3, 16), 16);
    }
}

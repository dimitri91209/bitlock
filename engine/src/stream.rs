// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Compatibility re-export module aggregating `crate::packaging::{memory_budget, safetensors_io, lsi4_container}`
//! alongside shared `crate::common` and `crate::codec` container constants and types.
//!
//! Used by: `crate::cli::commands_quantize`, `crate::runtime_exec`, and integration tests in `engine/tests/`.
//! Calls: Re-exports `crate::packaging`, `crate::common`, and `crate::codec` symbols (`0` local logic).

pub use crate::common::binary_io::hex_encode;
#[allow(unused_imports)]
pub(crate) use crate::common::binary_io::{fadvise_dontneed_range as fadvise_dontneed, pad8};
pub use crate::common::checksum::{crc32c as crc32c_castagnoli, crc32c_update as crc32c_castagnoli_update};
pub use crate::common::disable_flags::{
    disabled_dtypes_names, parse_disabled_dtypes_csv, parse_disabled_dtypes_flags, DISABLE_BF16, DISABLE_DENSE_INT4,
    DISABLE_F64, DISABLE_FP16, DISABLE_FP32, DISABLE_FP4, DISABLE_FP8, DISABLE_INT4, DISABLE_INT8, DISABLE_SPARSE_INT4,
};
pub use crate::common::dtypes::{
    DTYPE_CODE_BF16, DTYPE_CODE_BOOL, DTYPE_CODE_F16, DTYPE_CODE_F32, DTYPE_CODE_F64, DTYPE_CODE_F8_E4M3, DTYPE_CODE_F8_E5M2,
    DTYPE_CODE_I16, DTYPE_CODE_I32, DTYPE_CODE_I4_PACKED, DTYPE_CODE_I64, DTYPE_CODE_I8, DTYPE_CODE_NF4, DTYPE_CODE_NVFP4,
    DTYPE_CODE_OTHER, DTYPE_CODE_U16, DTYPE_CODE_U32, DTYPE_CODE_U4_PACKED, DTYPE_CODE_U64, DTYPE_CODE_U8,
};
pub use crate::packaging::{lsi4_container::*, memory_budget::*, safetensors_io::*};
#[allow(unused_imports)]
pub(crate) use crate::packaging::lsi4_container::{
    count_outcome_mismatches, decode_chunk_payload_any, encode_bitlock_v3_chunk_spec, estimate_vram_plane_a_chunk_bytes,
    observe_payload_quant_tiers, shannon_entropy_from_counts, Lsi4StreamReader, RunningInspector,
};
#[allow(unused_imports)]
pub(crate) use crate::packaging::safetensors_io::{
    decode_compact_st_header, decode_bitlock_v3_chunk_adapter, encode_compact_st_header, neg_zero_canonicalize_slice,
    passthrough_elem_width, safetensors_tensor_byte_len, v3_payload_plane_a_and_b_bytes, validate_v3_payload_disabled_dtypes, OutSink,
};
pub use crate::common::checksum::crc32c;
pub use crate::codec::{
    canonical_neg_zero_flush, decode_bitlock_v3, decode_bitlock_v3_with_dtype, derive_sibling_sign_seed_u64,
    encode_bitlock_v3, estimate_v3_plane_a_bytes, parse_v3_payload_directory, v3_plane_slice, AccuracyMode, BasisFlags,
    BitLockV3EncodeSpec, BitLockV3Encoded, DisabledDtypesMask, DtypeCode, EncodingVariant, Lsi4DyadicOutlierStrip32,
    Lsi4GpuExecMeta, Lsi4IntPostScale, Lsi4OutlierTileEntry, QuantTierV3, QuantTierV3Stats, ResidencyHint, TensorRole,
    TensorRuntimeDesc, TransformKind, V3PayloadHeader, V3PlaneEntry, CODEC_BITLOCK_V3, DESC_FLAG_EVEN_ODD_SINGLEBUF,
    DESC_FLAG_HAS_BIAS, DESC_FLAG_HAS_INPUT_SCALE, DESC_FLAG_HAS_POST_SCALE, DESC_FLAG_HAS_QZEROS, DESC_FLAG_HAS_SCALE,
    DESC_FLAG_HAS_SCALE2, DESC_FLAG_HAS_SIGN_MASK, DESC_FLAG_HAS_SIMHASH_FUNNEL, DESC_FLAG_HAS_WEIGHT_SCALE_INV,
    DESC_FLAG_HAS_W_SUM, DESC_FLAG_IS_MULTI_CHUNK_PLANES, DESC_FLAG_IS_PASSTHROUGH, DESC_FLAG_STRICT,
    DESC_FLAG_TIED_EMBED_LM_HEAD, DESC_FLAG_USE_24BIT_ACT_LOW, ENC_GPU_EXEC_META, ENC_LEGACY_CASCADE_V2_COMPAT,
    ENC_MULTI_SLICE_INT4, ENC_PASSTHROUGH, ENC_SPARSE_2OF4, ENC_SWIZZLED_INT8, LSI4_DESC_MAGIC_V3,
    LSI4_GPU_EXEC_META_MAGIC, LSI4_MULTI_CHUNK_MAGIC, PLANE_FLAG_CSR_PATCH, PLANE_FLAG_H64, PLANE_FLAG_INDEXED_BLOCKS,
    PLANE_FLAG_NATIVE_REMAINDER, PLANE_FLAG_PLANE_B, PLANE_FLAG_SIDEBAND, PLANE_FLAG_SWIZZLED_EVEN_ODD,
    PLANE_ID_GPU_EXEC_META, PLANE_TIER_ROW_ENVELOPE, PLANE_TIER_SIMHASH, PLANE_TIER_W_SUM,
};

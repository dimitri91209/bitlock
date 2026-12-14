/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 BitLock Maintainers & Contributors
 */
#ifndef LSI4_RUNTIME_H
#define LSI4_RUNTIME_H

/*
 * include/lsi4_runtime.h — Public Host and Device C Application Binary Interface for BitLock (liblsi4.so)
 *
 * What this module defines:
 *   Defines the stable C99/C11/C++17 binary interface shared across the Rust runtime engine,
 *   standalone C and C++ applications, and Python foreign-function bindings. Every enumeration
 *   constant, bitflag, fixed-size descriptor structure (64-byte Lsi4TensorRuntimeDesc, 32-byte
 *   Lsi4RuntimeOpts, 96-byte Lsi4AuxTensors, 40-byte Lsi4MoeProjInputC, 120-byte
 *   Lsi4MoeExpertTripletC, 80-byte Lsi4Conv3dShapeC, and 56-byte Lsi4RuntimeTelemetry), and exported
 *   execution entrypoint is laid out in chronological lifecycle order:
 *     1. Magic constants, canonical data-type codes, and disable-mask bitflags.
 *     2. Tensor roles, orthogonal transform kinds, encoding variants, and memory/backend/scale enums.
 *     3. Fixed-size binary descriptor structures and compile-time byte-offset assertions.
 *     4. Opaque runtime, model, tensor, and precompiled linear/embedding/Mixture-of-Experts/convolution plan handles.
 *     5. Error reporting, disable-mask parsing, and default structure initializers.
 *     6. Runtime context lifecycle management.
 *     7. Zero-copy raw-pointer execution entrypoints (linear, language-model head funnel,
 *        token embedding gather, single-projection and 3-projection SwiGLU Mixture-of-Experts,
 *        grouped 1D/2D/3D convolution, and full-tensor dequantization).
 *     8. Model-file, tensor-handle, and cached Mixture-of-Experts layer execution entrypoints.
 *     9. Precompiled zero-allocation GPU linear, ExactFunnel, embedding, Mixture-of-Experts, and
 *        grouped 1D/2D/3D convolution execution plans and runtime telemetry queries.
 *
 * Why its layout is exact:
 *   All structures use natural alignment with explicit fixed-width integer and 32-bit IEEE-754
 *   floating-point fields verified by compile-time static assertions so zero compiler-dependent
 *   padding discrepancies can occur across C, C++, Rust #[repr(C)], and Python ctypes.
 *
 * Used by:
 *   - integrations/c_abi_demo/lsi4_c_abi_demo.cpp (linked directly in C++17)
 *   - engine/src/common/gpu_abi_layout.rs and engine/src/runtime/c_abi_exports.rs (Rust #[repr(C)] mirror)
 *   - integrations/lsi4_hf/abi.py (Python ctypes binary mirror)
 *   - include/lsi4_gpu_abi.h (shares canonical data-type, transform, and scale numeric codes)
 *
 * Calls:
 *   - Implemented by exported extern "C" symbols in liblsi4.so (engine/src/runtime/c_abi_exports.rs).
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Binary Container Magic Constants & Exact Structure Byte Sizes
 *
 * What these constants define:
 *   Little-endian 32-bit ASCII magic words identifying persisted version-0.3 tensor descriptors
 *   ("LSI3") and multi-chunk planes directories ("L3MC"), plus exact byte sizes used
 *   for Application Binary Interface handshake validation on structure initialization.
 *
 * Used by:
 *   - Lsi4TensorRuntimeDesc.magic_ver, lsi4_runtime_opts_default, lsi4_aux_tensors_default,
 *     engine/src/common/gpu_abi_layout.rs, engine/src/runtime/c_abi_exports.rs, and integrations/lsi4_hf/abi.py.
 * Calls: None (compile-time constants).
 * ============================================================================ */
#define LSI4_DESC_MAGIC_V3      0x3349534Cu  /* Little-endian ASCII "LSI3" tensor descriptor magic */
#define LSI4_MC_PLANES_MAGIC_V3 0x434D334Cu  /* Little-endian ASCII "L3MC" multi-chunk planes directory magic */
#define LSI4_RUNTIME_OPTS_SIZE       32u          /* Exact byte size of Lsi4RuntimeOpts */
#define LSI4_AUX_TENSORS_SIZE        96u          /* Exact byte size of Lsi4AuxTensors */
#define LSI4_DESC_SIZE               64u          /* Exact byte size of Lsi4TensorRuntimeDesc */
#define LSI4_MOE_PROJ_INPUT_SIZE     40u          /* Exact byte size of Lsi4MoeProjInputC */
#define LSI4_MOE_EXPERT_TRIPLET_SIZE 120u         /* Exact byte size of Lsi4MoeExpertTripletC */
#define LSI4_CONV3D_SHAPE_SIZE       80u          /* Exact byte size of Lsi4Conv3dShapeC */

/* ============================================================================
 * 2. Canonical Data-Type Codes & Output Data-Type Disable Bitflags
 * ============================================================================ */

/*
 * Lsi4DtypeCode — Canonical numeric identifiers for scalar, packed sub-byte, and micro-scaled
 * floating-point data types across quantized checkpoints, companion scales, activations, and outputs.
 *
 * Why its numbering is exact:
 *   Matches Rust DtypeCode discriminants, Python integrations/lsi4_hf/abi.py DTYPE_* constants,
 *   and GPU kernel dtypes_packed bitfields bit-for-bit.
 *
 * Used by:
 *   - Lsi4TensorRuntimeDesc.native_dtype, Lsi4AuxTensors.{scale_dtype, bias_dtype, zero_dtype},
 *     and all lsi4_exec_* / lsi4_dequant_* C-ABI functions.
 * Calls: None (enumeration contract).
 */
typedef enum Lsi4DtypeCode {
    LSI4_DTYPE_AUTO      = 0,   /* Automatic or inherited tensor data type */
    LSI4_DTYPE_F8_E5M2   = 1,   /* 8-bit floating-point: 1 sign bit, 5 exponent bits (bias 15), 2 mantissa bits */
    LSI4_DTYPE_F8_E4M3   = 2,   /* 8-bit Open Compute floating-point: 1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits */
    LSI4_DTYPE_BF16      = 3,   /* 16-bit brain floating-point: 1 sign bit, 8 exponent bits (bias 127), 7 mantissa bits */
    LSI4_DTYPE_F16       = 4,   /* 16-bit IEEE-754 half-precision floating-point: 1 sign bit, 5 exponent bits (bias 15), 10 mantissa bits */
    LSI4_DTYPE_F32       = 5,   /* 32-bit IEEE-754 single-precision floating-point */
    LSI4_DTYPE_F64       = 6,   /* 64-bit IEEE-754 double-precision floating-point */
    LSI4_DTYPE_I8        = 7,   /* 8-bit two's-complement signed integer */
    LSI4_DTYPE_U8        = 8,   /* 8-bit unsigned integer */
    LSI4_DTYPE_I4_PACKED = 9,   /* Packed 4-bit two's-complement signed integer (2 nibbles per byte) */
    LSI4_DTYPE_NVFP4     = 10,  /* Packed 4-bit E2M1 micro-scaled floating-point (1 sign, 2 exponent, 1 mantissa bit) */
    LSI4_DTYPE_U4_PACKED = 11,  /* Packed 4-bit unsigned integer (2 nibbles per byte) */
    LSI4_DTYPE_NF4       = 12,  /* Packed 4-bit NormalFloat 16-entry quantile codebook index */
    LSI4_DTYPE_I32       = 13,  /* 32-bit two's-complement signed integer */
    LSI4_DTYPE_I64       = 14,  /* 64-bit two's-complement signed integer */
    LSI4_DTYPE_U16       = 15,  /* 16-bit unsigned integer */
    LSI4_DTYPE_I16       = 16,  /* 16-bit two's-complement signed integer */
    LSI4_DTYPE_U32       = 17,  /* 32-bit unsigned integer */
    LSI4_DTYPE_U64       = 18,  /* 64-bit unsigned integer */
    LSI4_DTYPE_BOOL      = 19,  /* 8-bit boolean truth value */
    LSI4_DTYPE_OTHER     = 20,  /* Unclassified opaque data type */
    LSI4_DTYPE_UE4M3     = 21,  /* Unsigned 8-bit E4M3 micro-block scale (0 sign, 4 exponent, 3 mantissa bits) */
    LSI4_DTYPE_E8M0      = 22   /* Unsigned 8-bit pure power-of-two shared exponent scale (bias 127, 0 mantissa bits) */
} Lsi4DtypeCode;

/*
 * Lsi4DisabledDtypeBits — Bitmask flags disabling specific quantized storage or runtime execution
 * tiers via CLI (--disable-* / --disable-dtypes), YAML configuration, or LSI4_DISABLE_DTYPES.
 *
 * Why its bit positions are exact:
 *   Matches engine/src/common/disable_flags.rs::DisabledDtypesMask and integrations/lsi4_hf/abi.py::DISABLE_BIT_*.
 *
 * Used by:
 *   - Lsi4TensorRuntimeDesc.disabled_dtypes_mask, Lsi4RuntimeOpts.disabled_dtypes_mask,
 *     lsi4_parse_disabled_dtypes, and lsi4_effective_disabled_dtypes.
 * Calls: None (bitmask contract).
 */
enum Lsi4DisabledDtypeBits {
    LSI4_DISABLE_FP4         = (1u << 0),  /* Disable 4-bit floating-point (E2M1 / NormalFloat-4) tiers */
    LSI4_DISABLE_SPARSE_INT4 = (1u << 1),  /* Disable 2-of-4 structured sparse 4-bit integer tiers */
    LSI4_DISABLE_DENSE_INT4  = (1u << 2),  /* Disable dense 4-bit integer tiers */
    LSI4_DISABLE_INT4        = (LSI4_DISABLE_SPARSE_INT4 | LSI4_DISABLE_DENSE_INT4), /* Disable both sparse and dense 4-bit integer tiers */
    LSI4_DISABLE_FP8         = (1u << 3),  /* Disable 8-bit floating-point tiers */
    LSI4_DISABLE_INT8        = (1u << 4),  /* Disable 8-bit integer tiers */
    LSI4_DISABLE_BF16        = (1u << 5),  /* Disable 16-bit brain floating-point cast/fallback tiers */
    LSI4_DISABLE_FP16        = (1u << 6),  /* Disable 16-bit IEEE-754 half-precision floating-point tiers */
    LSI4_DISABLE_FP32        = (1u << 7),  /* Disable 32-bit IEEE-754 single-precision floating-point tiers */
    LSI4_DISABLE_F64         = (1u << 8)   /* Disable 64-bit IEEE-754 double-precision floating-point tiers */
};

/* ============================================================================
 * 3. Architectural Tensor Roles, Orthogonal Transforms, Encodings & Execution Enums
 * ============================================================================ */

/*
 * Lsi4TensorRole — Structural role of a model parameter tensor within a neural network checkpoint,
 * governing offline quantization tier selection and runtime operator dispatch.
 *
 * Used by:
 *   - Lsi4TensorRuntimeDesc.role, engine/src/packaging/checkpoint_packager.rs,
 *     engine/src/runtime/plan_binder.rs, and integrations/lsi4_hf/abi.py.
 * Calls: None (enumeration contract).
 */
typedef enum Lsi4TensorRole {
    LSI4_ROLE_GENERIC_ND         = 0,  /* Generic N-dimensional tensor preserved without matrix tiling */
    LSI4_ROLE_LINEAR_WEIGHT_2D   = 1,  /* Two-dimensional linear projection weight matrix [M_out, K_in] */
    LSI4_ROLE_MOE_EXPERT_3D      = 2,  /* Three-dimensional Mixture-of-Experts weight tensor [E, M_out, K_in] */
    LSI4_ROLE_EMBED_OR_TIED_HEAD = 3,  /* Token embedding table or tied language-model output head [V_vocab, K_in] */
    LSI4_ROLE_MOE_ROUTER_GATE    = 4,  /* Mixture-of-Experts router gating projection */
    LSI4_ROLE_NORM_SCALE_BIAS_1D = 5,  /* One-dimensional layer normalization weight or additive bias vector */
    LSI4_ROLE_CONV1D_WEIGHT      = 6,  /* One-dimensional depthwise or causal convolution kernel */
    LSI4_ROLE_GDN_RECURRENT      = 7,  /* Gated Delta Network recurrent state-transition parameter */
    LSI4_ROLE_COMPANION_SCALE    = 8   /* Auxiliary quantization scale, zero-point, or group-index tensor */
} Lsi4TensorRole;

/*
 * Lsi4TransformKind —Involutive or orthogonal block transform applied along the reduction axis K
 * during offline quantization and inverted/matched on input activations at runtime.
 *
 * Why its math is exact:
 *   Normalized 64-point Walsh-Hadamard (1/8 * H_64) and 16-point Kronecker (C_4 x C_4) transforms
 *   have dyadic entries (powers of two and half-integers), preserving Euclidean inner products
 *   without irrational rounding error: <W * D * H^T, x * D * H^T> = <W, x>.
 *
 * Used by:
 *   - Lsi4TensorRuntimeDesc.transform_kind, engine/src/codec/orthogonal_transforms.rs,
 *     engine/src/runtime/plan_binder.rs, and GPU kernels lsi4_{h64_quant_act_tiles, v3_embed_gather_gpu}.
 * Calls: None (enumeration contract).
 */
typedef enum Lsi4TransformKind {
    LSI4_TRANSFORM_NONE               = 0,  /* Identity basis (natural unrotated coordinates) */
    LSI4_TRANSFORM_WHT64_DYADIC       = 1,  /* 64-point Walsh-Hadamard transform with deterministic Rademacher sign flips */
    LSI4_TRANSFORM_KRONECKER16_C4X4   = 2,  /* 16-point Kronecker product of two 4x4 circulant orthogonal matrices */
    LSI4_TRANSFORM_LITTLEWOOD_WHT64   = 3   /* 64-point Littlewood-seeded Walsh-Hadamard orthogonal transform */
} Lsi4TransformKind;

/*
 * Lsi4EncodingVariant — Primary quantization encoding family recorded in Lsi4TensorRuntimeDesc.encoding_variant.
 *
 * Used by:
 *   - Lsi4TensorRuntimeDesc.encoding_variant, engine/src/codec/cascade_selector.rs,
 *     and engine/src/runtime/linear_executor.rs.
 * Calls: None (enumeration contract).
 */
typedef enum Lsi4EncodingVariant {
    LSI4_ENC_AUTO_MIXED         = 0,   /* Per-tile or per-block adaptive multi-tier cascade selection */
    LSI4_ENC_MIXED_S4U4         = 1,   /* Two-slice 8-bit integer: signed 4-bit high nibble * 16 + unsigned 4-bit low nibble */
    LSI4_ENC_BALANCED_DUAL_S4   = 2,   /* Two-slice balanced signed 4-bit integer: signed high * 16 + signed low */
    LSI4_ENC_UNSIGNED_MID_RISER = 3,   /* Symmetric mid-riser dual 4-bit integer with +136 / +8.5 half-step offset */
    LSI4_ENC_ASYM_AFFINE_INT4   = 4,   /* Asymmetric affine unsigned 4-bit integer with scale and zero-point */
    LSI4_ENC_E2M1_PAIR_SPLIT    = 5,   /* Exact decomposition of 2 * E2M1 into two signed 4-bit integer slices qa + qb */
    LSI4_ENC_NF4_LUT_Q16        = 6,   /* 16-entry NormalFloat-4 quantile lookup table */
    LSI4_ENC_FP8_COMPACT        = 7,   /* Compact 8-bit floating-point block encoding */
    LSI4_ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ = 8, /* Bit-aligned octave-sliced 2-of-4 sparse 4-bit count-leading-zeros bijection */
    LSI4_ENC_AFFINE_U8_ZP       = 9,   /* Asymmetric affine 8-bit integer with zero-point */
    LSI4_ENC_DIRECT_NVFP4       = 10,  /* Direct 4-bit E2M1 weights with micro-block E4M3/UE4M3 scales */
    LSI4_ENC_FINE_SLICE_2OF4    = 11,  /* Dense 4-bit coarse slice plus 2-of-4 structured sparse 4-bit fine slice */
    LSI4_ENC_PASSTHROUGH        = 12   /* Uncompressed native tensor elements stored verbatim */
} Lsi4EncodingVariant;

/*
 * Lsi4AccuracyMode — Lossless quantization and runtime accuracy policy recorded at byte offset +8
 * of Lsi4TensorRuntimeDesc and byte offset +10 of Lsi4RuntimeOpts.
 *
 * Both modes guarantee zero floating-point value error (0.0 ULP) across BF16, FP16, FP32, FP8,
 * NVFP4, INT8, INT4, GPTQ, and AWQ tensors; mode 0 additionally preserves IEEE-754 -0.0 sign bits
 * verbatim, while mode 1 canonicalizes -0.0 to +0.0 for denser lossless Matrix-Core packing.
 *
 * Used by:
 *   - Lsi4TensorRuntimeDesc.accuracy_mode, Lsi4RuntimeOpts.accuracy_mode,
 *     engine/src/common/gpu_abi_layout.rs::AccuracyMode, and integrations/lsi4_hf/options.py.
 * Calls: None (enumeration contract).
 */
typedef enum Lsi4AccuracyMode {
    LSI4_ACCURACY_STRICT_BITWISE     = 0,  /* Lossless bitwise-exact encoding preserving IEEE-754 -0.0 sign bits */
    LSI4_ACCURACY_OUTPUT_REFERRED    = 1   /* Lossless 0.0-ULP value-exact encoding canonicalizing -0.0 to +0.0 */
} Lsi4AccuracyMode;

/*
 * Lsi4DescFlags — 16-bit capability and sideband presence bitflags stored at byte offset +10
 * of Lsi4TensorRuntimeDesc.
 *
 * Used by:
 *   - Lsi4TensorRuntimeDesc.flags, engine/src/packaging/checkpoint_packager.rs,
 *     engine/src/runtime/plan_binder.rs, and integrations/lsi4_hf/abi.py.
 * Calls: None (bitmask contract).
 */
enum Lsi4DescFlags {
    LSI4_DESC_FLAG_STRICT             = (1u << 0),   /* Bitwise-exact zero-tolerance lossless encoding certified */
    LSI4_DESC_FLAG_HAS_SCALE          = (1u << 1),   /* Primary companion weight_scale tensor present */
    LSI4_DESC_FLAG_HAS_SCALE2         = (1u << 2),   /* Secondary global weight_scale_2 scalar present */
    LSI4_DESC_FLAG_HAS_QZEROS         = (1u << 3),   /* Companion quantized zero-point tensor (qzeros) present */
    LSI4_DESC_FLAG_HAS_W_SUM          = (1u << 4),   /* Precomputed per-row static weight sums present */
    LSI4_DESC_FLAG_HAS_SIGN_MASK      = (1u << 5),   /* Explicit Rademacher sign-flip bitmask plane present */
    LSI4_DESC_FLAG_HAS_SIMHASH_FUNNEL = (1u << 6),   /* Two-plane ExactFunnel Cauchy-Schwarz row-error bounds present */
    LSI4_DESC_FLAG_HAS_POST_SCALE     = (1u << 7),   /* Post-accumulation scalar multiplier post_scale_f32 active */
    LSI4_DESC_FLAG_TIED_EMBED_LM_HEAD = (1u << 8),   /* Tensor serves jointly as input token embedding and output language-model head */
    LSI4_DESC_FLAG_HAS_INPUT_SCALE    = (1u << 9),   /* Static input-activation scale divisor input_scale_f32 active */
    LSI4_DESC_FLAG_HAS_BIAS           = (1u << 10),  /* Additive output bias vector present */
    LSI4_DESC_FLAG_MULTI_CHUNK_PLANES = (1u << 11),  /* Planes buffer is partitioned into bounded-memory row chunks */
    LSI4_DESC_FLAG_IS_PASSTHROUGH     = (1u << 12),  /* Planes pointer addresses raw unquantized native tensor bytes directly */
    LSI4_DESC_FLAG_HAS_SCALE_INV      = (1u << 13),  /* Two-dimensional block-wise weight_scale_inv companion tensor present */
    LSI4_DESC_FLAG_EVEN_ODD_SINGLEBUF = (1u << 14),  /* Pre-swizzled full-wavefront even/odd single-buffer Matrix-Core tiles present */
    LSI4_DESC_FLAG_USE_24BIT_ACT_LOW  = (1u << 15)   /* Enable 24-bit block-floating-point low activation slices for strict precision */
};

/*
 * Lsi4MemFlags — Pointer residency mode passed to C-ABI execution functions so callers with
 * known GPU device pointers avoid driver pointer-attribute queries and host synchronizations.
 *
 * Used by:
 *   - lsi4_exec_linear_desc, lsi4_exec_lm_head_funnel_desc, lsi4_exec_embed_desc,
 *     lsi4_exec_moe_grouped_desc, lsi4_dequant_desc, lsi4_linear_plan_create, and model-handle exec calls.
 * Calls: None (enumeration contract).
 */
typedef enum Lsi4MemFlags {
    LSI4_MEM_ALL_HOST              = 0,     /* Every tensor, descriptor, activation, and output pointer resides in CPU host RAM */
    LSI4_MEM_HIP_DATA_HOST_DESC    = 1,     /* Tensor planes, companion tensors, activations, and outputs are AMD HIP GPU pointers; desc is CPU host RAM */
    LSI4_MEM_AUTO                  = 2,     /* Inspect each pointer dynamically via hipPointerGetAttributes */
    LSI4_MEM_ALL_HIP_DEVICE        = 3,     /* Every pointer including desc resides in AMD HIP GPU device memory */
    LSI4_MEM_FLAG_MOE_TORCH_STAGE_RNE = 0x100 /* Match PyTorch per-stage BF16/F16 RNE across MoE gate/up/SiLU/combine */
} Lsi4MemFlags;

/* High-bit sibling_tag flag opting OlmoeForCausalLM linear/router plans into RDNA 4 cyclic StaggerU + pre-WMMA CSR patch */
#define LSI4_SIBLING_TAG_TORCH_STAGE_RNE 0x80000000u
#define LSI4_SIBLING_TAG_VALUE_MASK      0x7FFFFFFFu

/*
 * Lsi4BackendPref — Hardware execution backend preference requested at runtime context creation.
 *
 * Used by:
 *   - Lsi4RuntimeOpts.backend_pref, lsi4_runtime_create, and lsi4_runtime_active_backend.
 * Calls: None (enumeration contract).
 */
typedef enum Lsi4BackendPref {
    LSI4_BACKEND_AUTO   = 0,  /* Automatically select AMD HIP GPU -> Vulkan GPU -> CPU AVX-512 */
    LSI4_BACKEND_CPU    = 1,  /* Force CPU execution (AMD Zen 4 AVX-512 VNNI or portable scalar reference) */
    LSI4_BACKEND_HIP    = 2,  /* Force AMD HIP GPU Matrix-Core execution (RDNA 4 or Instinct CDNA 3/4) */
    LSI4_BACKEND_VULKAN = 3   /* Force zero-ROCm Vulkan compute-shader execution */
} Lsi4BackendPref;

/*
 * Lsi4ScaleKind — Granularity and indexing geometry of an optional companion weight scale tensor
 * supplied in Lsi4AuxTensors.
 *
 * Used by:
 *   - Lsi4AuxTensors.scale_kind, engine/src/runtime/pointer_and_aux.rs, and integrations/lsi4_hf/abi.py.
 * Calls: None (enumeration contract).
 */
typedef enum Lsi4ScaleKind {
    LSI4_SCALE_NONE        = 0,  /* No external companion scale tensor */
    LSI4_SCALE_SCALAR      = 1,  /* Single per-tensor scalar multiplier */
    LSI4_SCALE_PER_ROW     = 2,  /* One scale per output row M_out [M_out] */
    LSI4_SCALE_PER_BLK16   = 3,  /* One micro-block scale per 16 reduction elements [M_out, K_in / 16] */
    LSI4_SCALE_BLOCK2D_INV = 4,  /* Two-dimensional block scale [ceil(M_out / block_n), ceil(K_in / block_k)] */
    LSI4_SCALE_GROUP_WISE  = 5,  /* Group-quantized (GPTQ / AWQ) scale per group_size reduction elements */
    LSI4_SCALE_PER_COL     = 6   /* One scale per input column K_in [K_in] */
} Lsi4ScaleKind;

/* ============================================================================
 * 4. Exact Fixed-Size Binary Descriptor Structures (64B / 32B / 96B)
 * ============================================================================ */

/*
 * Lsi4TensorRuntimeDesc — Exact 64-byte persisted tensor metadata record stored in .safetensors
 * under "<prefix>.lsi4_desc" and passed to zero-copy C-ABI execution functions.
 *
 * Why its layout is exact:
 *   Every field is naturally aligned with zero implicit padding holes, totaling exactly 64 bytes
 *   (1 CPU cache line). Compile-time static_assert checks verify total size and key field offsets.
 *
 * Used by:
 *   - Persisted by engine/src/packaging/{checkpoint_packager, safetensors_io, lsi4_container}.rs during offline quantization;
 *   - Read by lsi4_exec_*, lsi4_dequant_desc, lsi4_tensor_lookup, lsi4_linear_plan_create,
 *     integrations/c_abi_demo/lsi4_c_abi_demo.cpp, and integrations/lsi4_hf/abi.py.
 * Calls: None (plain old data layout contract).
 */
typedef struct Lsi4TensorRuntimeDesc {
    uint32_t magic_ver;            /* +0:  Magic version word 0x3349534C ("LSI3" little-endian) */
    uint8_t  role;                 /* +4:  Lsi4TensorRole structural role code */
    uint8_t  native_dtype;         /* +5:  Lsi4DtypeCode original checkpoint element data type */
    uint8_t  transform_kind;       /* +6:  Lsi4TransformKind orthogonal basis transform code */
    uint8_t  encoding_variant;     /* +7:  Lsi4EncodingVariant primary quantization family code */
    uint8_t  accuracy_mode;        /* +8:  Lsi4AccuracyMode: 0=strict bitwise lossless, 1=compact value-exact lossless */
    uint8_t  residency_hint;       /* +9:  Memory placement hint: 0=Auto, 1=VRAM Plane-A, 2=Host Pinned Plane-B, 3=Cold MoE, 4=Passthrough */
    uint16_t flags;                /* +10: Bitwise OR of Lsi4DescFlags capability and sideband presence flags */
    uint8_t  tier_mask;            /* +12: Bitmask of active quantization tiers (bit t set => tier T_t present) */
    uint8_t  basis_flags;          /* +13: Coordinate basis summary: 0 = natural only, 1 = rotated H_64 only, 2 = mixed per-tile */
    uint16_t dispersion_mod_b;     /* +14: Cyclic column-dispersion modulus (0 when unused) */
    uint32_t m_rows;               /* +16: Output row dimension M_out (1 for 1-dimensional vectors) */
    uint32_t k_cols;               /* +20: Reduction / input column dimension K_in */
    uint32_t num_experts;          /* +24: Number of Mixture-of-Experts slices E (1 for 2-dimensional matrices) */
    uint32_t disabled_dtypes_mask; /* +28: Lsi4DisabledDtypeBits bitmask honored when this tensor was quantized */
    uint64_t sign_seed_u64;        /* +32: Deterministic 64-bit SplitMix64 seed generating Rademacher +-1 sign flips */
    float    tensor_scale_secondary; /* +40: Global per-tensor floating-point secondary scale multiplier (1.0f default) */
    float    post_scale_f32;       /* +44: Post-accumulation output scale multiplier (1.0f default) */
    float    input_scale_f32;      /* +48: Static input-activation quantization scale divisor (1.0f default) */
    float    downstream_alpha_f32; /* +52: Downstream layer sensitivity attenuation factor (1.0f default) */
    uint64_t planes_byte_len;      /* +56: Exact byte length of the associated "<prefix>.lsi4_planes" payload */
} Lsi4TensorRuntimeDesc;

typedef Lsi4TensorRuntimeDesc TensorRuntimeDesc;

/*
 * Lsi4RuntimeOpts — Exact 32-byte configuration structure initializing an Lsi4RuntimeCtx or Lsi4ModelHandle.
 *
 * Used by:
 *   - lsi4_runtime_opts_default, lsi4_runtime_create, lsi4_model_open,
 *     integrations/c_abi_demo/lsi4_c_abi_demo.cpp, and integrations/lsi4_hf/abi.py.
 * Calls: None (plain old data layout contract).
 */
typedef struct Lsi4RuntimeOpts {
    uint32_t size_bytes;           /* +0:  ABI handshake size; must equal LSI4_RUNTIME_OPTS_SIZE (32) */
    uint32_t disabled_dtypes_mask; /* +4:  Bitwise OR of Lsi4DisabledDtypeBits runtime tier exclusions */
    uint8_t  backend_pref;         /* +8:  Lsi4BackendPref requested execution backend */
    uint8_t  honor_env;            /* +9:  Nonzero merges LSI4_DISABLE_DTYPES environment variable into disabled_dtypes_mask */
    uint8_t  accuracy_mode;        /* +10: Lsi4AccuracyMode runtime policy (0=strict bitwise lossless, 1=compact value-exact lossless) */
    uint8_t  flags;                /* +11: Runtime flags: bit 0 = allow_vram_resident, bit 1 = prefer_swmmac */
    int32_t  device_id;            /* +12: Target GPU device ordinal (default 0) */
    uint64_t vram_max_bytes;       /* +16: Maximum GPU video memory budget in bytes (0 = automatic ~85% free VRAM) */
    uint64_t mem_max_bytes;        /* +24: Maximum CPU host memory budget in bytes (0 = automatic ~50% available RAM) */
} Lsi4RuntimeOpts;

/*
 * Lsi4AuxTensors — Exact 96-byte optional companion-tensor pointer bundle binding external scales,
 * zero-points, column permutation indices, input scales, and additive biases during execution.
 *
 * Used by:
 *   - lsi4_aux_tensors_default, lsi4_exec_linear_desc, lsi4_exec_lm_head_funnel_desc,
 *     lsi4_exec_embed_desc, lsi4_exec_moe_grouped_desc, lsi4_dequant_desc, lsi4_linear_plan_create,
 *     and integrations/lsi4_hf/abi.py.
 * Calls: None (plain old data layout contract).
 */
typedef struct Lsi4AuxTensors {
    uint32_t    size_bytes;        /* +0:  ABI handshake size; must equal LSI4_AUX_TENSORS_SIZE (96) */
    uint8_t     scale_dtype;       /* +4:  Lsi4DtypeCode of weight_scale_ptr elements */
    uint8_t     scale_kind;        /* +5:  Lsi4ScaleKind indexing geometry of weight_scale_ptr */
    uint8_t     bias_dtype;        /* +6:  Lsi4DtypeCode of additive output bias_ptr elements */
    uint8_t     zero_dtype;        /* +7:  Lsi4DtypeCode of quantized zero-point qzeros_ptr elements */
    uint32_t    group_size;        /* +8:  Reduction group size along K_in (e.g., 16, 64, or 128) */
    uint32_t    scale_rows;        /* +12: Row count of weight_scale_ptr (or total element count for 1D scales) */
    uint32_t    scale_cols;        /* +16: Column count of 2D or group-wise weight_scale_ptr */
    uint32_t    aux_mem_flags;     /* +20: Companion pointer residency override: 0=inherit mem_flags, 1=CPU host, 2=AMD HIP GPU */
    const void* weight_scale_ptr;  /* +24: Primary weight scale buffer (nullable) */
    const void* weight_scale_2_ptr;/* +32: Secondary scalar per-tensor weight_scale_2 pointer (nullable) */
    const void* qzeros_ptr;        /* +40: Quantized zero-point buffer for asymmetric GPTQ/AWQ weights (nullable) */
    const void* g_idx_ptr;         /* +48: Optional 32-bit integer column-to-group permutation array [K_in] (nullable) */
    const void* input_scale_ptr;   /* +56: Optional static input-activation scale scalar pointer (nullable) */
    const void* bias_ptr;          /* +64: Optional 1D additive output bias vector [M_out] (nullable) */
    const void* k_scale_ptr;       /* +72: Reserved attention key cache scale pointer (nullable) */
    const void* v_scale_ptr;       /* +80: Reserved attention value cache scale pointer (nullable) */
    uint16_t    scale_inv_block_n; /* +88: Output-row tile height block_n for 2D weight_scale_inv (e.g., 128) */
    uint16_t    scale_inv_block_k; /* +90: Reduction-column tile width block_k for 2D weight_scale_inv (e.g., 128) */
    uint32_t    reserved;          /* +92: Explicit zero-filled alignment word completing 96 bytes */
} Lsi4AuxTensors;

/*
 * Lsi4MoeProjInputC — Exact 40-byte C-ABI projection descriptor binding one Mixture-of-Experts
 * weight matrix (either stacked 3D [num_experts, m_rows, k_cols] or single-expert 2D [m_rows, k_cols])
 * together with its encoded plane slice, optional 96-byte companion bundle, and pointer residency mode.
 *
 * Why its layout is exact:
 *   Four naturally aligned 8-byte fields (+0..+31) followed by two 32-bit unsigned integers (+32..+39)
 *   totaling 40 bytes (alignment 8) with zero compiler-dependent padding holes on 64-bit targets.
 *
 * Used by:
 *   - Lsi4MoeExpertTripletC, lsi4_exec_moe_experts, lsi4_moe_experts_plan_create_stacked,
 *     lsi4_moe_experts_plan_create_per_expert, integrations/c_abi_demo/lsi4_c_abi_demo.cpp,
 *     and integrations/lsi4_hf/abi.py.
 * Calls: None (plain old data layout contract).
 */
typedef struct Lsi4MoeProjInputC {
    const Lsi4TensorRuntimeDesc* desc;       /* +0:  Pointer to 64-byte Lsi4TensorRuntimeDesc */
    const void*                  planes_ptr; /* +8:  Encoded .lsi4_planes or raw passthrough weight buffer */
    uint64_t                     planes_len; /* +16: Exact byte length of planes_ptr */
    const Lsi4AuxTensors*        aux_opt;    /* +24: Optional 96-byte companion scale/zero-point/bias bundle (nullable) */
    uint32_t                     mem_flags;  /* +32: Lsi4MemFlags pointer residency mode for desc and planes_ptr */
    uint32_t                     reserved;   /* +36: Explicit zero-filled alignment word completing 40 bytes */
} Lsi4MoeProjInputC;

/*
 * Lsi4MoeExpertTripletC — Exact 120-byte C-ABI gated feed-forward expert descriptor bundling
 * (gate, up, down) projections for SwiGLU Mixture-of-Experts execution and plan compilation.
 *
 * Used by:
 *   - lsi4_exec_moe_experts, lsi4_moe_experts_plan_create_per_expert,
 *     integrations/c_abi_demo/lsi4_c_abi_demo.cpp, and integrations/lsi4_hf/abi.py.
 * Calls: None (plain old data layout contract).
 */
typedef struct Lsi4MoeExpertTripletC {
    Lsi4MoeProjInputC gate; /* +0:  40-byte gate_proj / w1 input [inter_dim, hidden_dim] (or [E, inter_dim, hidden_dim]) */
    Lsi4MoeProjInputC up;   /* +40: 40-byte up_proj   / w3 input [inter_dim, hidden_dim] (or [E, inter_dim, hidden_dim]) */
    Lsi4MoeProjInputC down; /* +80: 40-byte down_proj / w2 input [hidden_dim, inter_dim] (or [E, hidden_dim, inter_dim]) */
} Lsi4MoeExpertTripletC;

/*
 * Lsi4ConvPaddingMode — Spatial boundary padding mode stored in Lsi4Conv3dShapeC.padding_mode.
 *
 * Used by: Lsi4Conv3dShapeC, lsi4_conv_plan_create, and lsi4_exec_conv3d_desc.
 * Calls: None (enumeration contract).
 */
typedef enum Lsi4ConvPaddingMode {
    LSI4_CONV_PAD_ZERO = 0 /* Standard zero-padding outside [0..D_in) x [0..H_in) x [0..W_in) */
} Lsi4ConvPaddingMode;

/*
 * Lsi4Conv3dShapeC — Exact 80-byte (20 x uint32_t) C-ABI spatial geometry descriptor unifying
 * grouped Conv1d (d_in=h_in=k_d=k_h=stride_d=stride_h=dil_d=dil_h=1, pad_d=pad_h=0),
 * grouped Conv2d (d_in=k_d=stride_d=dil_d=1, pad_d=0), and grouped Conv3d (including vision/video
 * patch_embed projections) without runtime weight repacking.
 *
 * Why its layout is exact:
 *   Twenty contiguous 32-bit unsigned integers (+0..+79) totaling 80 bytes (alignment 4) with zero
 *   compiler-dependent padding holes across C11, C++17, Rust #[repr(C)], and Python ctypes.
 *
 * Used by:
 *   - lsi4_conv_plan_create, lsi4_exec_conv3d_desc, engine/src/common/gpu_abi_layout.rs,
 *     engine/src/runtime/c_abi_exports.rs, and integrations/lsi4_hf/abi.py.
 * Calls: None (plain old data layout contract).
 */
typedef struct Lsi4Conv3dShapeC {
    uint32_t batch_size;   /* +0:  Batch dimension B (>= 1) */
    uint32_t in_channels;  /* +4:  Total input channels C_in = groups * C_in_g */
    uint32_t out_channels; /* +8:  Total output channels C_out = groups * M_g */
    uint32_t groups;       /* +12: Convolution group count G (>= 1, divides in_channels and out_channels) */
    uint32_t d_in;         /* +16: Input depth D_in (1 for Conv1d and Conv2d) */
    uint32_t h_in;         /* +20: Input height H_in (1 for Conv1d) */
    uint32_t w_in;         /* +24: Input width / sequence length W_in (>= 1) */
    uint32_t k_d;          /* +28: Kernel depth K_d (1 for Conv1d and Conv2d) */
    uint32_t k_h;          /* +32: Kernel height K_h (1 for Conv1d) */
    uint32_t k_w;          /* +36: Kernel width K_w (>= 1) */
    uint32_t stride_d;     /* +40: Depth stride (>= 1; 1 for Conv1d and Conv2d) */
    uint32_t stride_h;     /* +44: Height stride (>= 1; 1 for Conv1d) */
    uint32_t stride_w;     /* +48: Width stride (>= 1) */
    uint32_t pad_d;        /* +52: Symmetric zero-padding depth (0 for Conv1d and Conv2d) */
    uint32_t pad_h;        /* +56: Symmetric zero-padding height (0 for Conv1d) */
    uint32_t pad_w;        /* +60: Symmetric zero-padding width */
    uint32_t dil_d;        /* +64: Depth dilation (>= 1; 1 for Conv1d and Conv2d) */
    uint32_t dil_h;        /* +68: Height dilation (>= 1; 1 for Conv1d) */
    uint32_t dil_w;        /* +72: Width dilation (>= 1) */
    uint32_t padding_mode; /* +76: Lsi4ConvPaddingMode (0 = LSI4_CONV_PAD_ZERO zero padding) */
} Lsi4Conv3dShapeC;

#if defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(Lsi4TensorRuntimeDesc) == 64, "Lsi4TensorRuntimeDesc must be 64 bytes");
static_assert(sizeof(Lsi4RuntimeOpts) == 32, "Lsi4RuntimeOpts must be 32 bytes");
static_assert(sizeof(Lsi4AuxTensors) == 96, "Lsi4AuxTensors must be 96 bytes");
static_assert(sizeof(Lsi4MoeProjInputC) == 40, "Lsi4MoeProjInputC must be 40 bytes");
static_assert(sizeof(Lsi4MoeExpertTripletC) == 120, "Lsi4MoeExpertTripletC must be 120 bytes");
static_assert(sizeof(Lsi4Conv3dShapeC) == 80, "Lsi4Conv3dShapeC must be 80 bytes");
static_assert(offsetof(Lsi4TensorRuntimeDesc, m_rows) == 16, "m_rows offset must be 16");
static_assert(offsetof(Lsi4TensorRuntimeDesc, sign_seed_u64) == 32, "sign_seed_u64 offset must be 32");
static_assert(offsetof(Lsi4TensorRuntimeDesc, planes_byte_len) == 56, "planes_byte_len offset must be 56");
static_assert(offsetof(Lsi4MoeProjInputC, planes_len) == 16, "planes_len offset must be 16");
static_assert(offsetof(Lsi4MoeProjInputC, mem_flags) == 32, "mem_flags offset must be 32");
static_assert(offsetof(Lsi4MoeExpertTripletC, up) == 40, "up offset must be 40");
static_assert(offsetof(Lsi4MoeExpertTripletC, down) == 80, "down offset must be 80");
static_assert(offsetof(Lsi4Conv3dShapeC, batch_size) == 0, "batch_size offset must be 0");
static_assert(offsetof(Lsi4Conv3dShapeC, in_channels) == 4, "in_channels offset must be 4");
static_assert(offsetof(Lsi4Conv3dShapeC, out_channels) == 8, "out_channels offset must be 8");
static_assert(offsetof(Lsi4Conv3dShapeC, groups) == 12, "groups offset must be 12");
static_assert(offsetof(Lsi4Conv3dShapeC, d_in) == 16, "d_in offset must be 16");
static_assert(offsetof(Lsi4Conv3dShapeC, h_in) == 20, "h_in offset must be 20");
static_assert(offsetof(Lsi4Conv3dShapeC, w_in) == 24, "w_in offset must be 24");
static_assert(offsetof(Lsi4Conv3dShapeC, k_d) == 28, "k_d offset must be 28");
static_assert(offsetof(Lsi4Conv3dShapeC, k_h) == 32, "k_h offset must be 32");
static_assert(offsetof(Lsi4Conv3dShapeC, k_w) == 36, "k_w offset must be 36");
static_assert(offsetof(Lsi4Conv3dShapeC, stride_d) == 40, "stride_d offset must be 40");
static_assert(offsetof(Lsi4Conv3dShapeC, stride_h) == 44, "stride_h offset must be 44");
static_assert(offsetof(Lsi4Conv3dShapeC, stride_w) == 48, "stride_w offset must be 48");
static_assert(offsetof(Lsi4Conv3dShapeC, pad_d) == 52, "pad_d offset must be 52");
static_assert(offsetof(Lsi4Conv3dShapeC, pad_h) == 56, "pad_h offset must be 56");
static_assert(offsetof(Lsi4Conv3dShapeC, pad_w) == 60, "pad_w offset must be 60");
static_assert(offsetof(Lsi4Conv3dShapeC, dil_d) == 64, "dil_d offset must be 64");
static_assert(offsetof(Lsi4Conv3dShapeC, dil_h) == 68, "dil_h offset must be 68");
static_assert(offsetof(Lsi4Conv3dShapeC, dil_w) == 72, "dil_w offset must be 72");
static_assert(offsetof(Lsi4Conv3dShapeC, padding_mode) == 76, "padding_mode offset must be 76");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(Lsi4TensorRuntimeDesc) == 64, "Lsi4TensorRuntimeDesc must be 64 bytes");
_Static_assert(sizeof(Lsi4RuntimeOpts) == 32, "Lsi4RuntimeOpts must be 32 bytes");
_Static_assert(sizeof(Lsi4AuxTensors) == 96, "Lsi4AuxTensors must be 96 bytes");
_Static_assert(sizeof(Lsi4MoeProjInputC) == 40, "Lsi4MoeProjInputC must be 40 bytes");
_Static_assert(sizeof(Lsi4MoeExpertTripletC) == 120, "Lsi4MoeExpertTripletC must be 120 bytes");
_Static_assert(sizeof(Lsi4Conv3dShapeC) == 80, "Lsi4Conv3dShapeC must be 80 bytes");
_Static_assert(offsetof(Lsi4MoeProjInputC, planes_len) == 16, "planes_len offset must be 16");
_Static_assert(offsetof(Lsi4MoeProjInputC, mem_flags) == 32, "mem_flags offset must be 32");
_Static_assert(offsetof(Lsi4MoeExpertTripletC, up) == 40, "up offset must be 40");
_Static_assert(offsetof(Lsi4MoeExpertTripletC, down) == 80, "down offset must be 80");
_Static_assert(offsetof(Lsi4Conv3dShapeC, batch_size) == 0, "batch_size offset must be 0");
_Static_assert(offsetof(Lsi4Conv3dShapeC, in_channels) == 4, "in_channels offset must be 4");
_Static_assert(offsetof(Lsi4Conv3dShapeC, out_channels) == 8, "out_channels offset must be 8");
_Static_assert(offsetof(Lsi4Conv3dShapeC, groups) == 12, "groups offset must be 12");
_Static_assert(offsetof(Lsi4Conv3dShapeC, d_in) == 16, "d_in offset must be 16");
_Static_assert(offsetof(Lsi4Conv3dShapeC, h_in) == 20, "h_in offset must be 20");
_Static_assert(offsetof(Lsi4Conv3dShapeC, w_in) == 24, "w_in offset must be 24");
_Static_assert(offsetof(Lsi4Conv3dShapeC, k_d) == 28, "k_d offset must be 28");
_Static_assert(offsetof(Lsi4Conv3dShapeC, k_h) == 32, "k_h offset must be 32");
_Static_assert(offsetof(Lsi4Conv3dShapeC, k_w) == 36, "k_w offset must be 36");
_Static_assert(offsetof(Lsi4Conv3dShapeC, stride_d) == 40, "stride_d offset must be 40");
_Static_assert(offsetof(Lsi4Conv3dShapeC, stride_h) == 44, "stride_h offset must be 44");
_Static_assert(offsetof(Lsi4Conv3dShapeC, stride_w) == 48, "stride_w offset must be 48");
_Static_assert(offsetof(Lsi4Conv3dShapeC, pad_d) == 52, "pad_d offset must be 52");
_Static_assert(offsetof(Lsi4Conv3dShapeC, pad_h) == 56, "pad_h offset must be 56");
_Static_assert(offsetof(Lsi4Conv3dShapeC, pad_w) == 60, "pad_w offset must be 60");
_Static_assert(offsetof(Lsi4Conv3dShapeC, dil_d) == 64, "dil_d offset must be 64");
_Static_assert(offsetof(Lsi4Conv3dShapeC, dil_h) == 68, "dil_h offset must be 68");
_Static_assert(offsetof(Lsi4Conv3dShapeC, dil_w) == 72, "dil_w offset must be 72");
_Static_assert(offsetof(Lsi4Conv3dShapeC, padding_mode) == 76, "padding_mode offset must be 76");
#endif

/* Opaque heap-allocated handles managed by liblsi4.so across C-ABI calls. */
typedef struct Lsi4RuntimeCtx Lsi4RuntimeCtx;     /* Hardware backend + per-stream scratch workspace context */
typedef struct Lsi4ModelHandle Lsi4ModelHandle;   /* Memory-mapped .safetensors / .lsi4 checkpoint handle */
typedef struct Lsi4TensorHandle Lsi4TensorHandle; /* Borrowed tensor descriptor + plane slice inside Lsi4ModelHandle */

/* ============================================================================
 * 5. Error Inspection, Disable-Mask Parsing & Structure Default Initializers
 * ============================================================================ */

/*
 * Return a null-terminated UTF-8 description of the most recent error on the calling thread.
 * Used by: C/C++/Python callers after any negative return code. Calls: Rust thread-local error slot.
 */
const char* lsi4_last_error(void);

/*
 * Parse a comma-separated list of data-type names (e.g., "fp4,sparse-int4") into Lsi4DisabledDtypeBits.
 * Used by: CLI/C++/Python option parsers and integrations/c_abi_demo/lsi4_c_abi_demo.cpp.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_parse_disabled_dtypes -> DisabledDtypesMask::from_csv.
 */
uint32_t lsi4_parse_disabled_dtypes(const char* csv);

/*
 * Compute the effective Lsi4DisabledDtypeBits bitmask, optionally merging LSI4_DISABLE_DTYPES when honor_env != 0.
 * Used by: lsi4_runtime_create and Python integrations. Calls: lsi4_parse_disabled_dtypes.
 */
uint32_t lsi4_effective_disabled_dtypes(uint32_t explicit_mask, uint8_t honor_env);

/*
 * Populate *out_opts with safe zeroed defaults and size_bytes = 32 (LSI4_RUNTIME_OPTS_SIZE).
 * Used by: C/C++ callers prior to lsi4_runtime_create or lsi4_model_open. Calls: None (leaf initializer).
 */
void lsi4_runtime_opts_default(Lsi4RuntimeOpts* out_opts);

/*
 * Populate *out_aux with null companion pointers and size_bytes = 96 (LSI4_AUX_TENSORS_SIZE).
 * Used by: C/C++ callers prior to lsi4_exec_*_desc or lsi4_linear_plan_create. Calls: None (leaf initializer).
 */
void lsi4_aux_tensors_default(Lsi4AuxTensors* out_aux);

/* ============================================================================
 * 6. Runtime Context Lifecycle Management
 * ============================================================================ */

/*
 * Initialize a hardware runtime context (probing AMD HIP, Vulkan, and CPU AVX-512 per opts->backend_pref).
 * Returns 0 on success and writes the allocated context pointer to *out_ctx; returns negative on error.
 * Used by: integrations/lsi4_hf/abi.py, integrations/lsi4_vllm/, and integrations/c_abi_demo/lsi4_c_abi_demo.cpp.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_runtime_create -> Lsi4Runtime::new.
 */
int32_t lsi4_runtime_create(const Lsi4RuntimeOpts* opts, Lsi4RuntimeCtx** out_ctx);

/*
 * Release all GPU modules, stream scratch workspaces, and host allocations owned by ctx (null-safe).
 * Used by: C/C++ callers and Python atexit cleanup in integrations/lsi4_hf/abi.py.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_runtime_destroy.
 */
void    lsi4_runtime_destroy(Lsi4RuntimeCtx* ctx);

/*
 * Return the active Lsi4BackendPref backend code (1 = CPU, 2 = AMD HIP, 3 = Vulkan) bound to ctx.
 * Used by: integrations/lsi4_hf/abi.py and integrations/c_abi_demo/lsi4_c_abi_demo.cpp.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_runtime_active_backend.
 */
uint32_t lsi4_runtime_active_backend(const Lsi4RuntimeCtx* ctx);

/* ============================================================================
 * 7. Zero-Copy Descriptor + Pointer Execution Entrypoints
 * ============================================================================ */

/*
 * Execute a dense or quantized 2D linear projection Y[n_tokens, m_rows] = X[n_tokens, k_cols] * W^T + bias
 * directly from caller-owned host or GPU device pointers on the specified AMD HIP stream (or Vulkan/CPU).
 * Returns 0 on success or a negative error code (inspectable via lsi4_last_error).
 * Used by: integrations/lsi4_hf/linear.py, integrations/lsi4_vllm/linear_method.py, and engine parity tests.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_exec_linear_desc -> Lsi4Runtime::exec_linear_desc.
 */
int32_t lsi4_exec_linear_desc(
    Lsi4RuntimeCtx* ctx,
    const Lsi4TensorRuntimeDesc* desc,
    const void* planes_ptr,
    size_t planes_len,
    const Lsi4AuxTensors* aux_opt,
    const void* x_ptr,
    void* y_ptr,
    uint8_t act_dtype,
    uint8_t out_dtype,
    uint32_t n_tokens,
    uint32_t mem_flags,
    void* hip_stream
);

/*
 * Execute a row-chunk 2D linear slice Y[:, row_offset .. row_offset + desc->m_rows] = X[n_tokens, k_cols] * W_chunk^T + bias
 * directly into a strided [n_tokens, total_rows] output buffer without intermediate full-tensor materialization.
 * Used by: Multi-chunk streaming executors and engine strided parity tests.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_exec_linear_strided_desc -> Lsi4Runtime::exec_linear_strided_desc.
 */
int32_t lsi4_exec_linear_strided_desc(
    Lsi4RuntimeCtx* ctx,
    const Lsi4TensorRuntimeDesc* desc,
    const void* planes_ptr,
    size_t planes_len,
    const Lsi4AuxTensors* aux_opt,
    const void* x_ptr,
    void* y_ptr,
    uint32_t row_offset,
    uint32_t total_rows,
    uint8_t act_dtype,
    uint8_t out_dtype,
    uint32_t n_tokens,
    uint32_t mem_flags,
    void* hip_stream
);

/*
 * Execute a two-plane ExactFunnel language-model output head projection Y[n_tokens, V_vocab] = X * W^T,
 * screening vocabulary rows on GPU Plane-A via exact Cauchy-Schwarz bounds and replaying only surviving
 * candidate rows against full-precision Plane-B. Writes total survivor count to *out_survivor_count_opt if non-null.
 * Used by: integrations/lsi4_hf/linear.py (lm_head) and engine ExactFunnel parity tests.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_exec_lm_head_funnel_desc -> Lsi4Runtime::exec_lm_head_funnel_desc.
 */
int32_t lsi4_exec_lm_head_funnel_desc(
    Lsi4RuntimeCtx* ctx,
    const Lsi4TensorRuntimeDesc* desc,
    const void* planes_ptr,
    size_t planes_len,
    const Lsi4AuxTensors* aux_opt,
    const void* x_ptr,
    void* y_ptr,
    uint8_t act_dtype,
    uint8_t out_dtype,
    uint32_t n_tokens,
    uint32_t mem_flags,
    void* hip_stream,
    uint64_t* out_survivor_count_opt
);

/*
 * Gather n_tokens embedding rows from a compressed or passthrough vocabulary table [V_vocab, k_cols]
 * in O(1) work per token, inverting any 64-point Walsh-Hadamard or 16-point Kronecker transform in registers.
 * Used by: integrations/lsi4_hf/embedding.py (Lsi4Embedding) and engine embedding parity tests.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_exec_embed_desc -> Lsi4Runtime::exec_embed_desc.
 */
int32_t lsi4_exec_embed_desc(
    Lsi4RuntimeCtx* ctx,
    const Lsi4TensorRuntimeDesc* desc,
    const void* planes_ptr,
    size_t planes_len,
    const Lsi4AuxTensors* aux_opt,
    const void* token_ids_ptr,
    uint8_t id_dtype,
    void* y_ptr,
    uint8_t out_dtype,
    uint32_t n_tokens,
    uint32_t mem_flags,
    void* hip_stream
);

/*
 * Execute a routed Mixture-of-Experts projection over 3D expert weights [num_experts, m_rows, k_cols]
 * weighted by top_k routing probabilities per token.
 * Used by: integrations/lsi4_hf/moe_experts.py (Lsi4MoeGroupedLinear) and engine MoE parity tests.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_exec_moe_grouped_desc -> Lsi4Runtime::exec_moe_grouped_desc.
 */
int32_t lsi4_exec_moe_grouped_desc(
    Lsi4RuntimeCtx* ctx,
    const Lsi4TensorRuntimeDesc* desc,
    const void* planes_ptr,
    size_t planes_len,
    const Lsi4AuxTensors* aux_opt,
    const void* x_ptr,
    const void* expert_ids_ptr,
    const void* expert_weights_ptr,
    void* y_ptr,
    uint8_t act_dtype,
    uint8_t out_dtype,
    uint32_t n_tokens,
    uint32_t top_k,
    uint32_t mem_flags,
    void* hip_stream
);

/*
 * Execute a full 3-projection SwiGLU Mixture-of-Experts layer
 *   Y[tok] = sum_{slot=0..top_k-1} expert_weights[tok, slot] * down_e(silu(gate_e(X[tok])) * up_e(X[tok]))
 * supporting both stacked 3D expert tensors (num_triplets == 1 with gate/up/down->desc->num_experts == E)
 * and per-expert 2D expert triplets (num_triplets == E with triplets[0 .. E-1]).
 * Dispatches the 4-launch integer Matrix-Core GPU pipeline (or normal hipBLASLt on native float passthrough)
 * with zero host stream synchronizations on device pointers, or pure-integer AVX-512 VNNI on CPU.
 * Used by: integrations/lsi4_hf/moe_experts.py, integrations/lsi4_vllm/moe_method.py, and C++ callers.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_exec_moe_experts.
 */
int32_t lsi4_exec_moe_experts(
    Lsi4RuntimeCtx* ctx,
    const Lsi4MoeExpertTripletC* triplets,
    uint32_t num_triplets,
    const void* x_ptr,
    const void* expert_ids_ptr,
    const void* expert_weights_ptr,
    void* y_ptr,
    uint8_t act_dtype,
    uint8_t out_dtype,
    uint32_t n_tokens,
    uint32_t top_k,
    uint32_t mem_flags,
    void* hip_stream
);

/*
 * Reconstruct the full dense weight tensor [m_rows, k_cols] (or [num_experts, m_rows, k_cols])
 * from compressed BitLock planes into caller-allocated buffer out_ptr formatted as out_dtype.
 * Used by: integrations/lsi4_hf/linear.py (dequantize=True) and checkpoint verification suites.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_dequant_desc -> Lsi4Runtime::dequant_desc.
 */
int32_t lsi4_dequant_desc(
    Lsi4RuntimeCtx* ctx,
    const Lsi4TensorRuntimeDesc* desc,
    const void* planes_ptr,
    size_t planes_len,
    const Lsi4AuxTensors* aux_opt,
    void* out_ptr,
    uint8_t out_dtype,
    uint32_t mem_flags,
    void* hip_stream
);

/*
 * Execute a dense or quantized grouped 1D/2D/3D convolution Y[B, C_out, D_out, H_out, W_out]
 * over X[B, C_in, D_in, H_in, W_in] via zero-padded im2col, zero-unpack row-major 2D Matrix-Core
 * GEMM against flattened weights [C_out, (C_in / G) * K_d * K_h * K_w], and coalesced NHWC -> NCHW
 * transpose (0 runtime weight repacking). Returns 0 on success or negative on error (lsi4_last_error).
 * Used by: integrations/lsi4_hf/conv.py, C/C++ vision/audio/multimodal callers, and parity tests.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_exec_conv3d_desc -> Lsi4Runtime::exec_conv3d_desc.
 */
int32_t lsi4_exec_conv3d_desc(
    Lsi4RuntimeCtx* ctx,
    const Lsi4TensorRuntimeDesc* desc,
    const void* planes_ptr,
    size_t planes_len,
    const Lsi4AuxTensors* aux_opt,
    const Lsi4Conv3dShapeC* shape,
    const void* x_ptr,
    void* y_ptr,
    uint8_t act_dtype,
    uint8_t out_dtype,
    uint32_t mem_flags,
    void* hip_stream
);

/* ============================================================================
 * 8. Memory-Mapped Checkpoint & Tensor-Handle C-ABI Entrypoints
 * ============================================================================ */

/*
 * Open a quantized .safetensors file, multi-shard directory, or .lsi4 container from disk.
 * Used by: integrations/c_abi_demo/lsi4_c_abi_demo.cpp, scripts/run_checkpoint.py, and native C/C++ runners.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_model_open -> Lsi4ModelHandle::open.
 */
int32_t lsi4_model_open(const char* path, const Lsi4RuntimeOpts* opts, Lsi4ModelHandle** out_model);

/*
 * Close and unmap an Lsi4ModelHandle opened by lsi4_model_open (null-safe).
 * Used by: integrations/c_abi_demo/lsi4_c_abi_demo.cpp and scripts/run_checkpoint.py.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_model_close.
 */
void    lsi4_model_close(Lsi4ModelHandle* model);

/*
 * Look up a named tensor inside model, returning its handle in *out_tensor and copying its 64-byte
 * Lsi4TensorRuntimeDesc into *out_desc_opt when non-null.
 * Used by: integrations/c_abi_demo/lsi4_c_abi_demo.cpp.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_tensor_lookup -> Lsi4ModelHandle::lookup.
 */
int32_t lsi4_tensor_lookup(
    Lsi4ModelHandle* model,
    const char* name,
    Lsi4TensorHandle** out_tensor,
    Lsi4TensorRuntimeDesc* out_desc_opt
);

/*
 * Execute a 16-bit brain floating-point (BF16) linear projection against a looked-up Lsi4TensorHandle.
 * Used by: integrations/c_abi_demo/lsi4_c_abi_demo.cpp. Calls: lsi4_exec_linear_desc.
 */
int32_t lsi4_linear_exec_bf16(
    Lsi4ModelHandle* model,
    Lsi4TensorHandle* tensor,
    const void* x_ptr,
    void* y_ptr,
    uint32_t n_tokens,
    uint32_t mem_flags,
    void* hip_stream
);

/*
 * Execute a 16-bit IEEE-754 half-precision (F16) linear projection against a looked-up Lsi4TensorHandle.
 * Used by: C/C++ model-handle callers. Calls: lsi4_exec_linear_desc.
 */
int32_t lsi4_linear_exec_f16(
    Lsi4ModelHandle* model,
    Lsi4TensorHandle* tensor,
    const void* x_ptr,
    void* y_ptr,
    uint32_t n_tokens,
    uint32_t mem_flags,
    void* hip_stream
);

/*
 * Execute a 32-bit IEEE-754 single-precision (F32) linear projection against a looked-up Lsi4TensorHandle.
 * Used by: C/C++ model-handle callers. Calls: lsi4_exec_linear_desc.
 */
int32_t lsi4_linear_exec_f32(
    Lsi4ModelHandle* model,
    Lsi4TensorHandle* tensor,
    const void* x_ptr,
    void* y_ptr,
    uint32_t n_tokens,
    uint32_t mem_flags,
    void* hip_stream
);

/*
 * Execute a routed 3D Mixture-of-Experts projection against a looked-up Lsi4TensorHandle.
 * Used by: C/C++ model-handle callers. Calls: lsi4_exec_moe_grouped_desc.
 */
int32_t lsi4_moe_grouped_exec(
    Lsi4ModelHandle* model,
    Lsi4TensorHandle* tensor,
    const void* x_ptr,
    const void* expert_ids_ptr,
    const void* expert_weights_ptr,
    void* y_ptr,
    uint8_t act_dtype,
    uint8_t out_dtype,
    uint32_t n_tokens,
    uint32_t top_k,
    uint32_t mem_flags,
    void* hip_stream
);

/*
 * Pre-build and upload device-resident 128-byte-per-expert Lsi4MoeExpertPtrs tables for all stacked
 * or per-expert Mixture-of-Experts layers discovered in model at load time. Writes the number of
 * compiled layer plans to *out_num_plans_opt when non-null and returns 0 on success (-1 on error).
 * Used by: C/C++/Python model-handle runners.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_model_prebuild_moe_plans.
 */
int32_t lsi4_model_prebuild_moe_plans(
    Lsi4ModelHandle* model,
    uint32_t* out_num_plans_opt
);

/*
 * Execute a 4-launch SwiGLU Mixture-of-Experts layer identified by layer_prefix (for example,
 * "model.layers.0.mlp.experts") inside model using its cached device-resident Lsi4MoeExpertsPlan
 * with zero companion disk reads, zero per-token device allocations, and zero host syncs on GPU pointers.
 * Used by: C/C++/Python model-handle runners.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_model_exec_moe_layer.
 */
int32_t lsi4_model_exec_moe_layer(
    Lsi4ModelHandle* model,
    const char* layer_prefix,
    const void* x_ptr,
    const void* expert_ids_ptr,
    const void* expert_weights_ptr,
    void* y_ptr,
    uint8_t act_dtype,
    uint8_t out_dtype,
    uint32_t n_tokens,
    uint32_t top_k,
    uint32_t mem_flags,
    void* hip_stream
);

/*
 * Gather token embeddings from a looked-up Lsi4TensorHandle vocabulary table.
 * Used by: C/C++ model-handle callers. Calls: lsi4_exec_embed_desc.
 */
int32_t lsi4_embed_gather(
    Lsi4ModelHandle* model,
    Lsi4TensorHandle* tensor,
    const void* token_ids_ptr,
    uint8_t id_dtype,
    void* y_ptr,
    uint8_t out_dtype,
    uint32_t n_tokens,
    uint32_t mem_flags,
    void* hip_stream
);

/*
 * Execute a two-plane ExactFunnel language-model output head against a looked-up Lsi4TensorHandle.
 * Used by: C/C++ model-handle callers. Calls: lsi4_exec_lm_head_funnel_desc.
 */
int32_t lsi4_lm_head_funnel(
    Lsi4ModelHandle* model,
    Lsi4TensorHandle* tensor,
    const void* x_ptr,
    void* y_ptr,
    uint8_t act_dtype,
    uint8_t out_dtype,
    uint32_t n_tokens,
    uint32_t mem_flags,
    void* hip_stream,
    uint64_t* out_survivor_count_opt
);

/*
 * Reconstruct a dense weight tensor in out_dtype from a looked-up Lsi4TensorHandle.
 * Used by: integrations/c_abi_demo/lsi4_c_abi_demo.cpp. Calls: lsi4_dequant_desc.
 */
int32_t lsi4_dequant_tensor(
    Lsi4ModelHandle* model,
    Lsi4TensorHandle* tensor,
    void* out_ptr,
    uint8_t out_dtype,
    uint32_t mem_flags,
    void* hip_stream
);

/* ============================================================================
 * 9. Precompiled Zero-Allocation GPU Linear/Funnel/Embedding Plans & Telemetry
 * ============================================================================ */

typedef Lsi4RuntimeCtx Lsi4Runtime;
typedef Lsi4AuxTensors Lsi4AuxBindings;
typedef struct Lsi4LinearPlan Lsi4LinearPlan;         /* Prebound GPU linear & ExactFunnel execution plan */
typedef struct Lsi4EmbedPlan Lsi4EmbedPlan;           /* Prebound GPU/host vocabulary embedding-gather plan */
typedef struct Lsi4MoeGroupedPlan Lsi4MoeGroupedPlan; /* Prebound device-resident single-projection MoE plan */
typedef struct Lsi4MoeExpertsPlan Lsi4MoeExpertsPlan; /* Prebound device-resident 4-launch SwiGLU MoE layer plan */
typedef struct Lsi4ConvPlan Lsi4ConvPlan;             /* Prebound device-resident grouped 1D/2D/3D convolution plan */

/*
 * Lsi4RuntimeTelemetry — Exact 56-byte counter snapshot auditing GPU Matrix-Core kernel launches,
 * sibling activation-slice cache hits, fallback dispatches, and stream synchronization calls.
 *
 * Used by:
 *   - lsi4_runtime_get_telemetry, integrations/lsi4_hf/abi.py, and scripts/verify_model_equivalence.py.
 * Calls: None (plain old data layout contract).
 */
typedef struct Lsi4RuntimeTelemetry {
    uint64_t matrix_core_launches;     /* +0:  Hardware integer Matrix-Core GEMM kernel launches */
    uint64_t h64_act_quant_launches;   /* +8:  Online activation transform and integer tile-slicing launches */
    uint64_t act_cache_hits;           /* +16: Sibling projection (q/k/v or gate/up) activation-slice cache reuses */
    uint64_t embed_gpu_launches;       /* +24: Direct GPU compressed embedding-gather kernel launches */
    uint64_t hipblaslt_float_launches; /* +32: External hipBLASLt floating-point fallback launches */
    uint64_t scratch_unpack_launches;  /* +40: Temporary scratch-buffer weight-unpacking launches */
    uint64_t stream_sync_calls;        /* +48: Host-blocking HIP stream synchronization calls */
} Lsi4RuntimeTelemetry;

#if defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(Lsi4RuntimeTelemetry) == 56, "Lsi4RuntimeTelemetry must be 56 bytes");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(Lsi4RuntimeTelemetry) == 56, "Lsi4RuntimeTelemetry must be 56 bytes");
#endif

/*
 * Precompile and bind a reusable zero-allocation GPU linear execution plan once at model load time.
 * sibling_tag groups sibling layers sharing identical input activations (e.g., q_proj/k_proj/v_proj)
 * so sliced activation tiles are computed once per token and reused across siblings.
 * Used by: integrations/lsi4_hf/linear.py (Lsi4Linear) and integrations/lsi4_vllm/linear_method.py.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_linear_plan_create -> Lsi4Runtime::create_linear_plan.
 */
Lsi4LinearPlan* lsi4_linear_plan_create(
    Lsi4RuntimeCtx* ctx,
    const Lsi4TensorRuntimeDesc* desc,
    const void* planes_ptr,
    size_t planes_len,
    const Lsi4AuxTensors* aux_opt,
    uint32_t mem_flags,
    uint32_t sibling_tag
);

/*
 * Inspect whether a V3 host .lsi4_planes buffer is eligible for zero-VRAM host-mapped Plane-B
 * offloading on the active GPU backend; writes (plane_b_base_off, plane_b_byte_len) and returns 1
 * when eligible, 0 otherwise, or -1 on error.
 */
int32_t lsi4_query_v3_plane_b_split(
    Lsi4RuntimeCtx* ctx,
    const Lsi4TensorRuntimeDesc* desc,
    const void* planes_ptr,
    size_t planes_len,
    uint64_t* out_plane_b_base_off,
    uint64_t* out_plane_b_byte_len
);

/*
 * Precompile and bind a reusable Lsi4LinearPlan with an explicit host Plane-B tail buffer
 * (`[plane_b_base_off..orig_len)`) registered via hipHostRegisterMapped when supported, keeping
 * only Plane-A resident in GPU VRAM. When plane_b_tail_ptr is null or empty, behaves identically
 * to lsi4_linear_plan_create.
 */
Lsi4LinearPlan* lsi4_linear_plan_create_with_plane_b(
    Lsi4RuntimeCtx* ctx,
    const Lsi4TensorRuntimeDesc* desc,
    const void* planes_ptr,
    size_t planes_len,
    const Lsi4AuxTensors* aux_opt,
    const void* plane_b_tail_ptr,
    size_t plane_b_tail_len,
    size_t plane_b_base_off,
    uint32_t mem_flags,
    uint32_t sibling_tag
);

/*
 * Destroy an Lsi4LinearPlan created by lsi4_linear_plan_create (null-safe).
 * Used by: Lsi4Linear destructor in integrations/lsi4_hf/linear.py and integrations/lsi4_vllm/linear_method.py.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_linear_plan_destroy.
 */
void lsi4_linear_plan_destroy(Lsi4LinearPlan* plan);

/*
 * Execute a precompiled Lsi4LinearPlan on hip_stream with zero header parsing and zero allocations.
 * Used by: integrations/lsi4_hf/linear.py (Lsi4Linear.forward) and integrations/lsi4_vllm/linear_method.py.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_exec_linear_plan -> Lsi4Runtime::exec_linear_plan.
 */
int32_t lsi4_exec_linear_plan(
    Lsi4RuntimeCtx* ctx,
    const Lsi4LinearPlan* plan,
    const void* x_ptr,
    void* y_ptr,
    uint8_t act_dtype,
    uint8_t out_dtype,
    uint32_t n_tokens,
    void* hip_stream
);

/*
 * Execute a precompiled two-plane ExactFunnel vocabulary projection plan (lm_head) on hip_stream
 * with prebound Plane-A Matrix-Core directories, row-error envelopes, and ResolvedAux metadata
 * (zero header parsing, zero companion resolution, and zero device allocations per forward call),
 * optionally writing total unpruned candidate rows across n_tokens into *out_survivor_count_opt.
 * Used by: integrations/lsi4_hf/linear.py (Lsi4Linear) and integrations/lsi4_vllm/linear_method.py.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_exec_lm_head_funnel_plan.
 */
int32_t lsi4_exec_lm_head_funnel_plan(
    Lsi4RuntimeCtx* ctx,
    const Lsi4LinearPlan* plan,
    const void* x_ptr,
    void* y_ptr,
    uint8_t act_dtype,
    uint8_t out_dtype,
    uint32_t n_tokens,
    void* hip_stream,
    uint64_t* out_survivor_count_opt
);

/*
 * Precompile and bind a reusable zero-allocation vocabulary embedding-gather plan once at model load time.
 * Pre-uploads or binds compressed V3 tile planes, raw passthrough device buffers, and companion scales
 * so per-step token gathering incurs zero header parsing, zero hipMalloc calls, and zero host syncs.
 * Used by: integrations/lsi4_hf/embedding.py (Lsi4Embedding) and integrations/c_abi_demo/lsi4_c_abi_demo.cpp.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_embed_plan_create.
 */
Lsi4EmbedPlan* lsi4_embed_plan_create(
    Lsi4RuntimeCtx* ctx,
    const Lsi4TensorRuntimeDesc* desc,
    const void* planes_ptr,
    size_t planes_len,
    const Lsi4AuxTensors* aux_opt,
    uint32_t mem_flags
);

/*
 * Destroy an Lsi4EmbedPlan created by lsi4_embed_plan_create (null-safe).
 * Used by: Lsi4Embedding destructor in integrations/lsi4_hf/embedding.py and C/C++ callers.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_embed_plan_destroy.
 */
void lsi4_embed_plan_destroy(Lsi4EmbedPlan* plan);

/*
 * Execute a precompiled Lsi4EmbedPlan for n_tokens token identifiers (id_dtype in I32, U32, I64)
 * onto hip_stream using exec_mem_flags for token_ids_ptr and y_ptr residency classification.
 * Used by: integrations/lsi4_hf/embedding.py (Lsi4Embedding.forward) and C/C++ callers.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_exec_embed_plan.
 */
int32_t lsi4_exec_embed_plan(
    Lsi4RuntimeCtx* ctx,
    const Lsi4EmbedPlan* plan,
    const void* token_ids_ptr,
    uint8_t id_dtype,
    void* y_ptr,
    uint8_t out_dtype,
    uint32_t n_tokens,
    uint32_t exec_mem_flags,
    void* hip_stream
);

/*
 * Precompile and upload a device-resident Lsi4MoeGroupedPlan (128 * num_experts bytes in VRAM)
 * once at load time for a single grouped Mixture-of-Experts projection [num_experts, m_rows, k_cols].
 * Returns NULL on error (inspectable via lsi4_last_error).
 * Used by: integrations/lsi4_vllm/moe_method.py and C/C++ callers.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_moe_grouped_plan_create.
 */
Lsi4MoeGroupedPlan* lsi4_moe_grouped_plan_create(
    Lsi4RuntimeCtx* ctx,
    const Lsi4TensorRuntimeDesc* desc,
    const void* planes_ptr,
    size_t planes_len,
    const Lsi4AuxTensors* aux_opt,
    uint32_t mem_flags
);

/*
 * Execute a precompiled Lsi4MoeGroupedPlan across n_tokens routed to top_k experts per token
 * (expert_ids_ptr: I32 [n_tokens, top_k]; expert_weights_ptr: optional F32 [n_tokens, top_k])
 * with zero per-token device allocations and zero host stream synchronizations on GPU pointers.
 * Used by: integrations/lsi4_vllm/moe_method.py and C/C++ callers.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_moe_grouped_plan_exec.
 */
int32_t lsi4_moe_grouped_plan_exec(
    Lsi4RuntimeCtx* ctx,
    const Lsi4MoeGroupedPlan* plan,
    const void* x_ptr,
    const void* expert_ids_ptr,
    const void* expert_weights_ptr,
    void* y_ptr,
    uint8_t act_dtype,
    uint8_t out_dtype,
    uint32_t n_tokens,
    uint32_t top_k,
    uint32_t mem_flags,
    void* hip_stream
);

/*
 * Release an Lsi4MoeGroupedPlan created by lsi4_moe_grouped_plan_create (null-safe).
 * Used by: integrations/lsi4_vllm/moe_method.py and C/C++ callers.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_moe_grouped_plan_free.
 */
void lsi4_moe_grouped_plan_free(Lsi4MoeGroupedPlan* plan);

/*
 * Precompile and upload a device-resident 4-launch SwiGLU Lsi4MoeExpertsPlan (128 * num_experts
 * bytes in VRAM) from stacked 3D gate [E, inter_dim, hidden_dim], up [E, inter_dim, hidden_dim],
 * and down [E, hidden_dim, inter_dim] projections. Returns NULL on error (lsi4_last_error).
 * Used by: integrations/lsi4_hf/moe_experts.py, integrations/lsi4_vllm/moe_method.py, and C/C++ callers.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_moe_experts_plan_create_stacked.
 */
Lsi4MoeExpertsPlan* lsi4_moe_experts_plan_create_stacked(
    Lsi4RuntimeCtx* ctx,
    const Lsi4MoeProjInputC* gate,
    const Lsi4MoeProjInputC* up,
    const Lsi4MoeProjInputC* down
);

/*
 * Precompile and upload a device-resident 4-launch SwiGLU Lsi4MoeExpertsPlan (128 * num_experts
 * bytes in VRAM) from num_experts individual 2D (gate, up, down) Lsi4MoeExpertTripletC descriptors.
 * Returns NULL on error (lsi4_last_error).
 * Used by: integrations/lsi4_hf/moe_experts.py, integrations/lsi4_vllm/moe_method.py, and C/C++ callers.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_moe_experts_plan_create_per_expert.
 */
Lsi4MoeExpertsPlan* lsi4_moe_experts_plan_create_per_expert(
    Lsi4RuntimeCtx* ctx,
    const Lsi4MoeExpertTripletC* experts,
    uint32_t num_experts
);

/*
 * Execute a precompiled 4-launch SwiGLU Lsi4MoeExpertsPlan (bucket+slice -> gate_up_swiglu ->
 * grouped_down -> combine) across n_tokens routed to top_k experts per token with zero per-token
 * device allocations and zero host stream synchronizations on GPU pointers.
 * Used by: integrations/lsi4_hf/moe_experts.py, integrations/lsi4_vllm/moe_method.py, and C/C++ callers.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_moe_experts_plan_exec.
 */
int32_t lsi4_moe_experts_plan_exec(
    Lsi4RuntimeCtx* ctx,
    const Lsi4MoeExpertsPlan* plan,
    const void* x_ptr,
    const void* expert_ids_ptr,
    const void* expert_weights_ptr,
    void* y_ptr,
    uint8_t act_dtype,
    uint8_t out_dtype,
    uint32_t n_tokens,
    uint32_t top_k,
    uint32_t mem_flags,
    void* hip_stream
);

/*
 * Release an Lsi4MoeExpertsPlan created by lsi4_moe_experts_plan_create_stacked or
 * lsi4_moe_experts_plan_create_per_expert (null-safe).
 * Used by: integrations/lsi4_hf/moe_experts.py, integrations/lsi4_vllm/moe_method.py, and C/C++ callers.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_moe_experts_plan_free.
 */
void lsi4_moe_experts_plan_free(Lsi4MoeExpertsPlan* plan);

/*
 * Precompile and bind a reusable zero-allocation grouped 1D/2D/3D convolution plan once at model
 * load time from flattened row-major weight planes [out_channels, (in_channels / groups) * k_d * k_h * k_w]
 * (0 runtime weight repacking). For groups == 1 binds one Lsi4LinearPlan; for groups > 1 binds G
 * per-group row-sliced linear plans sharing the uploaded weight buffer. Returns NULL on error (lsi4_last_error).
 * Used by: integrations/lsi4_hf/conv.py (Lsi4Conv1d, Lsi4Conv2d, Lsi4Conv3d) and C/C++ callers.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_conv_plan_create.
 */
Lsi4ConvPlan* lsi4_conv_plan_create(
    Lsi4RuntimeCtx* ctx,
    const Lsi4TensorRuntimeDesc* desc,
    const void* planes_ptr,
    size_t planes_len,
    const Lsi4AuxTensors* aux_opt,
    const Lsi4Conv3dShapeC* shape,
    uint32_t mem_flags
);

/*
 * Execute a precompiled Lsi4ConvPlan across dynamic spatial/batch dimensions (batch_size, d_in, h_in, w_in)
 * on hip_stream using pure-integer RDNA 4 im2col + zero-unpack Matrix-Core GEMM + coalesced NHWC -> NCHW
 * transpose (with zero per-forward device allocations in steady state and zero host stream syncs on GPU pointers).
 * Used by: integrations/lsi4_hf/conv.py and C/C++ callers.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_conv_plan_exec.
 */
int32_t lsi4_conv_plan_exec(
    Lsi4RuntimeCtx* ctx,
    const Lsi4ConvPlan* plan,
    const void* x_ptr,
    void* y_ptr,
    uint8_t act_dtype,
    uint8_t out_dtype,
    uint32_t batch_size,
    uint32_t d_in,
    uint32_t h_in,
    uint32_t w_in,
    uint32_t mem_flags,
    void* hip_stream
);

/*
 * Release an Lsi4ConvPlan created by lsi4_conv_plan_create (null-safe).
 * Used by: Lsi4Conv{1d,2d,3d} destructors in integrations/lsi4_hf/conv.py and C/C++ callers.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_conv_plan_free.
 */
void lsi4_conv_plan_free(Lsi4ConvPlan* plan);

/*
 * Reset all atomic runtime telemetry counters on ctx to zero.
 * Used by: integrations/lsi4_hf/abi.py and benchmark/equivalence scripts.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_runtime_reset_telemetry.
 */
int32_t lsi4_runtime_reset_telemetry(Lsi4RuntimeCtx* ctx);

/*
 * Read a snapshot of all atomic runtime telemetry counters from ctx into *out_telemetry.
 * Used by: integrations/lsi4_hf/abi.py and benchmark/equivalence scripts.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_runtime_get_telemetry.
 */
int32_t lsi4_runtime_get_telemetry(
    const Lsi4RuntimeCtx* ctx,
    Lsi4RuntimeTelemetry* out_telemetry
);

/* ============================================================================
 * 10. Backend-Agnostic Full-Model Engine Runner (`Vulkan` + `AMD RDNA 4 HIP`)
 * ============================================================================ */

typedef struct Lsi4ModelRunner Lsi4ModelRunner;

/*
 * Fixed 64-byte metadata record describing a loaded full-model runner instance.
 * Matches Rust `engine/src/runtime/model_runner.rs::Lsi4ModelRunnerInfo` byte-for-byte.
 */
typedef struct {
    uint32_t active_backend;        /* LSI4_BACKEND_VULKAN (3) or LSI4_BACKEND_HIP (2) */
    uint32_t arch_code;             /* 0=Llama, 1=GPTNeoX, 2=Olmoe, 3=UniversalVlm, 4=UniversalAudio, 5=UniversalDiverseMoe */
    uint32_t is_bitlock_checkpoint; /* 1=BitLock compressed checkpoint, 0=unmodified native .safetensors */
    uint32_t act_dtype;             /* LSI4_DTYPE_* activation/hidden dtype */
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t max_seq_len;
    uint32_t bitlock_plan_count;
    uint32_t native_raw_op_count;
    uint64_t weight_vram_bytes;
    uint64_t checkpoint_disk_bytes;
    uint64_t reserved;
} Lsi4ModelRunnerInfo;

#if defined(__cplusplus)
static_assert(sizeof(Lsi4ModelRunnerInfo) == 64, "Lsi4ModelRunnerInfo must be 64 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(Lsi4ModelRunnerInfo) == 64, "Lsi4ModelRunnerInfo must be 64 bytes");
#endif

/*
 * Open a full-model runner from a HuggingFace .safetensors directory (either unmodified native
 * .safetensors or compressed BitLock checkpoint) on backend_pref (LSI4_BACKEND_VULKAN or LSI4_BACKEND_HIP).
 * Returns NULL on error (inspect lsi4_last_error()).
 * Used by: integrations/lsi4_hf/engine_runner.py, bitlock model-bench, and C/C++ callers.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_model_runner_create.
 */
Lsi4ModelRunner* lsi4_model_runner_create(
    const char* model_dir,
    uint32_t backend_pref,
    uint32_t max_seq_len,
    uint64_t vram_budget_bytes
);

/*
 * Destroy an Lsi4ModelRunner handle created by lsi4_model_runner_create (null-safe).
 * Used by: integrations/lsi4_hf/engine_runner.py and C/C++ callers.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_model_runner_destroy.
 */
void lsi4_model_runner_destroy(Lsi4ModelRunner* runner);

/*
 * Copy the 64-byte Lsi4ModelRunnerInfo metadata record into *out_info.
 * Used by: integrations/lsi4_hf/engine_runner.py.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_model_runner_info.
 */
int32_t lsi4_model_runner_info(
    const Lsi4ModelRunner* runner,
    Lsi4ModelRunnerInfo* out_info
);

/*
 * Reset runtime telemetry counters owned by runner to zero.
 * Used by: integrations/lsi4_hf/engine_runner.py.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_model_runner_reset_telemetry.
 */
int32_t lsi4_model_runner_reset_telemetry(const Lsi4ModelRunner* runner);

/*
 * Snapshot runtime telemetry counters owned by runner into *out_telemetry.
 * Used by: integrations/lsi4_hf/engine_runner.py.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_model_runner_get_telemetry.
 */
int32_t lsi4_model_runner_get_telemetry(
    const Lsi4ModelRunner* runner,
    Lsi4RuntimeTelemetry* out_telemetry
);

/*
 * Execute prompt prefill and greedy autoregressive decoding on GPU (0 intra-layer host syncs).
 * Writes max_new_tokens generated token IDs into out_tokens[0..max_new_tokens), and when
 * out_first_logits_f32_opt is non-null writes vocab_size FP32 prompt-end logits.
 * Used by: integrations/lsi4_hf/engine_runner.py.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_model_runner_generate_greedy.
 */
int32_t lsi4_model_runner_generate_greedy(
    const Lsi4ModelRunner* runner,
    const uint32_t* prompt_ids,
    uint32_t prompt_len,
    uint32_t max_new_tokens,
    uint32_t use_graph,
    uint32_t* out_tokens,
    float* out_first_logits_f32_opt,
    double* out_prefill_ms_opt,
    double* out_decode_ms_opt
);

/*
 * Measure warmed single-token decode throughput (tok/s) using single-submission Eager or Graph replay.
 * Used by: integrations/lsi4_hf/engine_runner.py and bitlock model-bench.
 * Calls: engine/src/runtime/c_abi_exports.rs::lsi4_model_runner_benchmark_decode.
 */
int32_t lsi4_model_runner_benchmark_decode(
    const Lsi4ModelRunner* runner,
    const uint32_t* prompt_ids,
    uint32_t prompt_len,
    uint32_t gen_tokens,
    uint32_t warmup_ms,
    uint32_t min_iters,
    uint32_t use_graph,
    double* out_tok_s,
    double* out_mean_tok_s_opt,
    double* out_median_iter_ms_opt
);

#ifdef __cplusplus
}
#endif

#endif /* LSI4_RUNTIME_H */

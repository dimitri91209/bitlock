// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//
// gpu_amd/lsi4_cdna_instinct.cpp — Freestanding AMD Instinct CDNA 3/4 (gfx942, gfx950) Wave64
// Kernel Translation Unit Ordered Top-to-Bottom by Forward-Pass Execution Stage.
//
// What this module compiles:
//   Assembles all 66 freestanding 32-bit AMDGCN C++ kernels for AMD Instinct CDNA 3 (gfx942:
//   MI300X / MI308X / MI325X) and CDNA 4 (gfx950: MI350X / MI355X) in native 64-lane wavefront
//   mode into bin/gfx942.hsaco and bin/gfx950.hsaco in chronological forward-pass order:
//     1. Stage 1 — Online orthogonal transform & 24-bit/16-bit integer activation tile slicing
//        (cdna/activation_integer_slicer.hpp).
//     2. Stage 2A — Direct 32-bit integer MFMA_i8 / SMFMAC_i8 tile primitives & shared epilogue
//        (cdna/direct_matrix_core_gemm.hpp).
//     3. Stage 2B — Full-Wave64 pre-swizzled & dyadic Matrix-Core GEMM & compressed-VRAM replay
//        (cdna/dyadic_swar_matrix_core_gemm.hpp).
//     4. Stage 2C — 4-launch grouped Mixture-of-Experts Matrix-Core pipeline, hipBLASLt unpackers,
//        CSR patch & scratch unpacker (cdna/grouped_moe_matrix_core.hpp).
//     5. Stage 3 — Constant-time token embedding gather & Matrix-Core ExactFunnel vocabulary pruning
//        (cdna/exact_funnel_and_embed.hpp).
//     6. Stage 4 — Associative sticky-integer Split-K reduction & round-to-nearest-even epilogues
//        (cdna/splitk_integer_epilogue.hpp).
//     7. Stage 5 — Version-0.2 count-leading-zeros dequantizers, carry-rippled SMFMAC & MFMA kernels
//        (cdna/legacy_v2_kernels.hpp).
//
// Why its compilation settings are exact:
//   Compiled with `#pragma clang fp contract(off)`, `-O3`, `-nogpulib`, and
//   `-Xclang -target-feature -Xclang -real-true16` so fused floating-point contraction is
//   disabled and zero 16-bit sub-register True16 instructions or register spills are emitted.
//
// Used by:
//   - Compiled offline by gpu_amd/build_and_audit.py into gpu_amd/bin/{gfx942,gfx950}.hsaco
//   - Embedded via include_bytes! in engine/src/backends/hip/driver_ffi.rs (HSACO_GFX942, HSACO_GFX950)
//
// Calls:
//   - Includes gpu_amd/cdna/{activation_integer_slicer, direct_matrix_core_gemm,
//     dyadic_swar_matrix_core_gemm, grouped_moe_matrix_core, exact_funnel_and_embed,
//     splitk_integer_epilogue, legacy_v2_kernels}.hpp (which import gpu_amd/include/*.hpp
//     and include/lsi4_gpu_abi.h).

#pragma clang fp contract(off)

#include "cdna/activation_integer_slicer.hpp"
#include "cdna/direct_matrix_core_gemm.hpp"
#include "cdna/dyadic_swar_matrix_core_gemm.hpp"
#include "cdna/grouped_moe_matrix_core.hpp"
#include "cdna/exact_funnel_and_embed.hpp"
#include "cdna/splitk_integer_epilogue.hpp"
#include "cdna/legacy_v2_kernels.hpp"

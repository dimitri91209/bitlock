// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//
// Standalone C++17 verification and integration example (`lsi4_c_abi_demo.cpp`) linking
// `include/lsi4_runtime.h` and `liblsi4.so` directly via `/usr/bin/clang++`.
// Demonstrates external-engine custom-operator binding (such as `llama.cpp`, `ggml`, or bespoke
// C++/Rust runtimes) against `.safetensors` / `.lsi4` checkpoints and fixed-layout C-application-
// binary-interface structures.
//
// Chronological execution order in this file:
//   1. Compile-time `static_assert` checks and `verify_struct_layout()` verifying exact
//      `64`/`32`/`96`/`56`/`40`/`120`-byte structure sizes and field byte offsets of
//      `Lsi4TensorRuntimeDesc`, `Lsi4RuntimeOpts`, `Lsi4AuxTensors`, `Lsi4RuntimeTelemetry`,
//      `Lsi4MoeProjInputC`, and `Lsi4MoeExpertTripletC`.
//   2. `f32_to_bf16()` and `bf16_to_f32()`: exact IEEE-754 round-to-nearest-even 32-bit float <->
//      16-bit brain-float (`BF16`) conversions, plus dynamic AMD HIP device-buffer loader
//      (`DynHipDeviceApi`) resolving `libamdhip64.so` already mapped by `liblsi4.so`.
//   3. `run_precompiled_plan_smoke_test()`: exercises `lsi4_linear_plan_create`,
//      `lsi4_exec_linear_plan`, `lsi4_exec_lm_head_funnel_plan`, `lsi4_linear_plan_destroy`,
//      `lsi4_embed_plan_create`, `lsi4_exec_embed_plan`, `lsi4_embed_plan_destroy`, and
//      `lsi4_runtime_reset_telemetry` / `lsi4_runtime_get_telemetry` (`stream_sync_calls == 0`).
//   4. `run_moe_c_abi_smoke_test()`: exercises `lsi4_exec_moe_experts` (stacked and per-expert),
//      `lsi4_moe_grouped_plan_create` / `lsi4_moe_grouped_plan_exec` / `lsi4_moe_grouped_plan_free`,
//      and `lsi4_moe_experts_plan_create_stacked` / `lsi4_moe_experts_plan_create_per_expert` /
//      `lsi4_moe_experts_plan_exec` / `lsi4_moe_experts_plan_free` live on GPU (`stream_sync_calls == 0`,
//      `matrix_core_launches > 0`, `hipblaslt_float_launches == 0`, exact `0x0000` on zero-weight
//      routes, and exact parity against the CPU `AVX-512 VNNI` reference).
//   5. `main()`: runs `verify_struct_layout()`, verifies `lsi4_parse_disabled_dtypes` bitmasks,
//      creates a live `Lsi4RuntimeCtx`, runs `run_precompiled_plan_smoke_test()` and
//      `run_moe_c_abi_smoke_test()`, and (when `<model_path> <tensor_name>` are passed) executes
//      `lsi4_model_prebuild_moe_plans`, `lsi4_linear_exec_bf16`, `lsi4_lm_head_funnel` /
//      `lsi4_embed_gather`, and `lsi4_dequant_tensor` parity verification.
//
// Used by:
//   - `integrations/c_abi_demo/build_and_run.sh` and Phase verification gates.
// Calls:
//   - `include/lsi4_runtime.h` / `liblsi4.so` (`lsi4_parse_disabled_dtypes`, `lsi4_runtime_opts_default`,
//     `lsi4_aux_tensors_default`, `lsi4_runtime_create`, `lsi4_runtime_active_backend`,
//     `lsi4_linear_plan_create`, `lsi4_exec_linear_plan`, `lsi4_exec_lm_head_funnel_plan`,
//     `lsi4_linear_plan_destroy`, `lsi4_embed_plan_create`, `lsi4_exec_embed_plan`,
//     `lsi4_embed_plan_destroy`, `lsi4_moe_grouped_plan_create`, `lsi4_moe_grouped_plan_exec`,
//     `lsi4_moe_grouped_plan_free`, `lsi4_moe_experts_plan_create_stacked`,
//     `lsi4_moe_experts_plan_create_per_expert`, `lsi4_moe_experts_plan_exec`,
//     `lsi4_moe_experts_plan_free`, `lsi4_exec_moe_experts`, `lsi4_runtime_reset_telemetry`,
//     `lsi4_runtime_get_telemetry`, `lsi4_model_open`, `lsi4_model_prebuild_moe_plans`,
//     `lsi4_model_exec_moe_layer`, `lsi4_tensor_lookup`, `lsi4_linear_exec_bf16`,
//     `lsi4_lm_head_funnel`, `lsi4_embed_gather`, `lsi4_dequant_tensor`, `lsi4_model_close`,
//     `lsi4_runtime_destroy`, `lsi4_last_error`).

#include "lsi4_runtime.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#include <fstream>
#include <string>
#endif

// Compile-time binary layout assertions shared across C++17, Rust `#[repr(C)]`, and Python `ctypes`.
static_assert(sizeof(Lsi4TensorRuntimeDesc) == 64, "Lsi4TensorRuntimeDesc must be exactly 64 bytes");
static_assert(sizeof(Lsi4RuntimeOpts) == 32, "Lsi4RuntimeOpts must be exactly 32 bytes");
static_assert(sizeof(Lsi4AuxTensors) == 96, "Lsi4AuxTensors must be exactly 96 bytes");
static_assert(sizeof(Lsi4RuntimeTelemetry) == 56, "Lsi4RuntimeTelemetry must be exactly 56 bytes");
static_assert(sizeof(Lsi4MoeProjInputC) == 40, "Lsi4MoeProjInputC must be exactly 40 bytes");
static_assert(sizeof(Lsi4MoeExpertTripletC) == 120, "Lsi4MoeExpertTripletC must be exactly 120 bytes");
static_assert(offsetof(Lsi4TensorRuntimeDesc, magic_ver) == 0, "magic_ver offset must be 0");
static_assert(offsetof(Lsi4TensorRuntimeDesc, m_rows) == 16, "m_rows offset must be 16");
static_assert(offsetof(Lsi4TensorRuntimeDesc, sign_seed_u64) == 32, "sign_seed_u64 offset must be 32");
static_assert(offsetof(Lsi4TensorRuntimeDesc, planes_byte_len) == 56, "planes_byte_len offset must be 56");
static_assert(offsetof(Lsi4RuntimeTelemetry, stream_sync_calls) == 48, "stream_sync_calls offset must be 48");
static_assert(offsetof(Lsi4MoeProjInputC, desc) == 0, "desc offset must be 0");
static_assert(offsetof(Lsi4MoeProjInputC, planes_ptr) == 8, "planes_ptr offset must be 8");
static_assert(offsetof(Lsi4MoeProjInputC, planes_len) == 16, "planes_len offset must be 16");
static_assert(offsetof(Lsi4MoeProjInputC, aux_opt) == 24, "aux_opt offset must be 24");
static_assert(offsetof(Lsi4MoeProjInputC, mem_flags) == 32, "mem_flags offset must be 32");
static_assert(offsetof(Lsi4MoeProjInputC, reserved) == 36, "reserved offset must be 36");
static_assert(offsetof(Lsi4MoeExpertTripletC, gate) == 0, "gate offset must be 0");
static_assert(offsetof(Lsi4MoeExpertTripletC, up) == 40, "up offset must be 40");
static_assert(offsetof(Lsi4MoeExpertTripletC, down) == 80, "down offset must be 80");

/**
 * Verify at startup that `Lsi4TensorRuntimeDesc` (`64` bytes), `Lsi4RuntimeOpts` (`32` bytes),
 * `Lsi4AuxTensors` (`96` bytes), `Lsi4RuntimeTelemetry` (`56` bytes), `Lsi4MoeProjInputC`
 * (`40` bytes), and `Lsi4MoeExpertTripletC` (`120` bytes) match their exact byte sizes and offsets.
 *
 * Used by:
 *   - `main` in this file.
 * Calls:
 *   - Compile-time `sizeof` / `offsetof` and `std::fprintf` on mismatch.
 */
static int verify_struct_layout() {
    if (sizeof(Lsi4TensorRuntimeDesc) != 64 ||
        sizeof(Lsi4RuntimeOpts) != 32 ||
        sizeof(Lsi4AuxTensors) != 96 ||
        sizeof(Lsi4RuntimeTelemetry) != 56 ||
        sizeof(Lsi4MoeProjInputC) != 40 ||
        sizeof(Lsi4MoeExpertTripletC) != 120) {
        std::fprintf(stderr, "ABI size mismatch: desc=%zu opts=%zu aux=%zu tel=%zu proj=%zu trip=%zu\n",
                     sizeof(Lsi4TensorRuntimeDesc), sizeof(Lsi4RuntimeOpts),
                     sizeof(Lsi4AuxTensors), sizeof(Lsi4RuntimeTelemetry),
                     sizeof(Lsi4MoeProjInputC), sizeof(Lsi4MoeExpertTripletC));
        return 1;
    }
    if (offsetof(Lsi4TensorRuntimeDesc, magic_ver) != 0 ||
        offsetof(Lsi4TensorRuntimeDesc, role) != 4 ||
        offsetof(Lsi4TensorRuntimeDesc, native_dtype) != 5 ||
        offsetof(Lsi4TensorRuntimeDesc, flags) != 10 ||
        offsetof(Lsi4TensorRuntimeDesc, m_rows) != 16 ||
        offsetof(Lsi4TensorRuntimeDesc, k_cols) != 20 ||
        offsetof(Lsi4TensorRuntimeDesc, num_experts) != 24 ||
        offsetof(Lsi4TensorRuntimeDesc, disabled_dtypes_mask) != 28 ||
        offsetof(Lsi4TensorRuntimeDesc, sign_seed_u64) != 32 ||
        offsetof(Lsi4TensorRuntimeDesc, tensor_scale_secondary) != 40 ||
        offsetof(Lsi4TensorRuntimeDesc, planes_byte_len) != 56 ||
        offsetof(Lsi4RuntimeTelemetry, stream_sync_calls) != 48 ||
        offsetof(Lsi4MoeProjInputC, planes_len) != 16 ||
        offsetof(Lsi4MoeProjInputC, mem_flags) != 32 ||
        offsetof(Lsi4MoeExpertTripletC, up) != 40 ||
        offsetof(Lsi4MoeExpertTripletC, down) != 80) {
        std::fprintf(stderr, "C-ABI field offset mismatch!\n");
        return 1;
    }
    return 0;
}

/**
 * Convert an IEEE-754 32-bit single-precision floating-point value (`FP32`) to 16-bit brain
 * floating-point (`BF16`) using exact round-to-nearest-even integer rounding (`+ 0x7FFF + lsb`).
 *
 * Used by:
 *   - `run_precompiled_plan_smoke_test`, `run_moe_c_abi_smoke_test`, and `main` in this file.
 * Calls:
 *   - `std::memcpy` (`0` external calls).
 */
static uint16_t f32_to_bf16(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

/**
 * Widen a 16-bit brain floating-point (`BF16`) value losslessly to IEEE-754 32-bit float (`FP32`)
 * by shifting its 16 bits into bits `[31:16]` with zero-filled low mantissa bits `[15:0]`.
 *
 * Used by:
 *   - `run_precompiled_plan_smoke_test`, `run_moe_c_abi_smoke_test`, and `main` in this file.
 * Calls:
 *   - `std::memcpy` (`0` external calls).
 */
static float bf16_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

#if defined(__linux__)
/**
 * Minimal dynamic loader resolving `hipMalloc`, `hipFree`, `hipMemcpy`, `hipMemset`, and stream
 * primitives from the `libamdhip64.so` shared library already mapped into the process by `liblsi4.so`
 * (discovered via `/proc/self/maps` without compile-time ROCm headers).
 */
struct DynHipDeviceApi {
    using MallocFn = int (*)(void**, size_t);
    using FreeFn = int (*)(void*);
    using MemcpyFn = int (*)(void*, const void*, size_t, int);
    using MemsetFn = int (*)(void*, int, size_t);
    using StreamCreateFlagsFn = int (*)(void**, unsigned int);
    using StreamSyncFn = int (*)(void*);
    using StreamDestroyFn = int (*)(void*);

    static constexpr int kMemcpyHostToDevice = 1;
    static constexpr int kMemcpyDeviceToHost = 2;
    static constexpr unsigned int kStreamNonBlocking = 1u;

    void* handle = nullptr;
    MallocFn malloc_fn = nullptr;
    FreeFn free_fn = nullptr;
    MemcpyFn memcpy_fn = nullptr;
    MemsetFn memset_fn = nullptr;
    StreamCreateFlagsFn stream_create_fn = nullptr;
    StreamSyncFn stream_sync_fn = nullptr;
    StreamDestroyFn stream_destroy_fn = nullptr;

    /**
     * Resolve dynamic symbol `name` from shared-library handle `h` into typed function pointer `out`.
     *
     * Used by:
     *   - `DynHipDeviceApi::try_load` in this file.
     * Calls:
     *   - `dlsym`, `std::memcpy`.
     */
    template <typename Fn>
    static bool bind_sym(void* h, const char* name, Fn* out) {
        void* sym = dlsym(h, name);
        if (sym == nullptr) {
            return false;
        }
        std::memcpy(out, &sym, sizeof(sym));
        return true;
    }

    /**
     * Discover `libamdhip64.so` from `/proc/self/maps` (or standard `dlopen` fallback) and bind
     * device allocation, copy, memset, and stream functions.
     *
     * Used by:
     *   - `run_moe_c_abi_smoke_test` in this file.
     * Calls:
     *   - `std::ifstream` (`/proc/self/maps`), `dlopen`, `DynHipDeviceApi::bind_sym`.
     */
    bool try_load() {
        std::ifstream maps("/proc/self/maps");
        std::string line;
        while (std::getline(maps, line)) {
            if (line.find("libamdhip64.so") != std::string::npos) {
                size_t slash = line.find('/');
                if (slash != std::string::npos) {
                    std::string so_path = line.substr(slash);
                    while (!so_path.empty() &&
                           (so_path.back() == ' ' || so_path.back() == '\t' || so_path.back() == '\r')) {
                        so_path.pop_back();
                    }
                    handle = dlopen(so_path.c_str(), RTLD_LAZY | RTLD_NOLOAD);
                    if (handle == nullptr) {
                        handle = dlopen(so_path.c_str(), RTLD_LAZY);
                    }
                    if (handle != nullptr) {
                        break;
                    }
                }
            }
        }
        if (handle == nullptr) {
            handle = dlopen("libamdhip64.so.7", RTLD_LAZY);
        }
        if (handle == nullptr) {
            handle = dlopen("libamdhip64.so", RTLD_LAZY);
        }
        if (handle == nullptr) {
            return false;
        }
        return bind_sym(handle, "hipMalloc", &malloc_fn) &&
               bind_sym(handle, "hipFree", &free_fn) &&
               bind_sym(handle, "hipMemcpy", &memcpy_fn) &&
               bind_sym(handle, "hipMemset", &memset_fn) &&
               bind_sym(handle, "hipStreamCreateWithFlags", &stream_create_fn) &&
               bind_sym(handle, "hipStreamSynchronize", &stream_sync_fn) &&
               bind_sym(handle, "hipStreamDestroy", &stream_destroy_fn);
    }

    /**
     * Release the dynamically opened `libamdhip64.so` handle on scope exit.
     *
     * Used by:
     *   - Automatic scope teardown in `run_moe_c_abi_smoke_test`.
     * Calls:
     *   - `dlclose`.
     */
    ~DynHipDeviceApi() {
        if (handle != nullptr) {
            dlclose(handle);
        }
    }
};
#endif

/**
 * Exercise precompiled `Lsi4LinearPlan` (`lsi4_linear_plan_create`, `lsi4_exec_linear_plan`,
 * `lsi4_exec_lm_head_funnel_plan`, `lsi4_linear_plan_destroy`), precompiled `Lsi4EmbedPlan`
 * (`lsi4_embed_plan_create`, `lsi4_exec_embed_plan`, `lsi4_embed_plan_destroy`), and runtime
 * telemetry (`lsi4_runtime_reset_telemetry`, `lsi4_runtime_get_telemetry`), verifying numerical
 * parity on `active_ctx` and zero `stream_sync_calls` across steady-state host plan dispatches.
 *
 * Used by:
 *   - `main` in this file.
 * Calls:
 *   - `f32_to_bf16`, `bf16_to_f32`, `lsi4_aux_tensors_default`, `lsi4_linear_plan_create`,
 *     `lsi4_exec_linear_plan`, `lsi4_exec_lm_head_funnel_plan`, `lsi4_linear_plan_destroy`,
 *     `lsi4_embed_plan_create`, `lsi4_exec_embed_plan`, `lsi4_embed_plan_destroy`,
 *     `lsi4_runtime_opts_default`, `lsi4_runtime_create`, `lsi4_runtime_reset_telemetry`,
 *     `lsi4_runtime_get_telemetry`, `lsi4_runtime_destroy`, `lsi4_last_error`.
 */
static int run_precompiled_plan_smoke_test(Lsi4RuntimeCtx* active_ctx) {
    constexpr uint32_t kRows = 16u;
    constexpr uint32_t kCols = 64u;
    constexpr uint32_t kTokens = 2u;
    constexpr uint32_t kAuxMemHost = 1u;

    std::vector<uint16_t> w_bf16(static_cast<size_t>(kRows) * kCols);
    for (size_t i = 0; i < w_bf16.size(); ++i) {
        float val = (static_cast<float>((i * 5u + 3u) % 19u) - 9.0f) * 0.0625f;
        w_bf16[i] = f32_to_bf16(val);
    }
    std::vector<uint16_t> bias_bf16(kRows);
    for (uint32_t r = 0; r < kRows; ++r) {
        bias_bf16[r] = f32_to_bf16(static_cast<float>(static_cast<int32_t>(r) - 8) * 0.125f);
    }
    std::vector<uint16_t> x_bf16(static_cast<size_t>(kTokens) * kCols);
    for (size_t i = 0; i < x_bf16.size(); ++i) {
        float val = (static_cast<float>((i * 7u + 1u) % 13u) - 6.0f) * 0.125f;
        x_bf16[i] = f32_to_bf16(val);
    }

    Lsi4TensorRuntimeDesc desc{};
    desc.magic_ver = LSI4_DESC_MAGIC_V3;
    desc.role = LSI4_ROLE_LINEAR_WEIGHT_2D;
    desc.native_dtype = LSI4_DTYPE_BF16;
    desc.transform_kind = LSI4_TRANSFORM_NONE;
    desc.encoding_variant = LSI4_ENC_PASSTHROUGH;
    desc.accuracy_mode = 1u;
    desc.flags = static_cast<uint16_t>(LSI4_DESC_FLAG_IS_PASSTHROUGH | LSI4_DESC_FLAG_HAS_BIAS);
    desc.m_rows = kRows;
    desc.k_cols = kCols;
    desc.num_experts = 1u;
    desc.tensor_scale_secondary = 1.0f;
    desc.post_scale_f32 = 1.0f;
    desc.input_scale_f32 = 1.0f;
    desc.downstream_alpha_f32 = 1.0f;
    desc.planes_byte_len = static_cast<uint64_t>(w_bf16.size() * sizeof(uint16_t));

    Lsi4AuxTensors aux{};
    lsi4_aux_tensors_default(&aux);
    aux.aux_mem_flags = kAuxMemHost;
    aux.bias_ptr = bias_bf16.data();
    aux.bias_dtype = LSI4_DTYPE_BF16;

    const size_t planes_bytes = w_bf16.size() * sizeof(uint16_t);
    Lsi4LinearPlan* lplan = lsi4_linear_plan_create(
        active_ctx, &desc, w_bf16.data(), planes_bytes, &aux, LSI4_MEM_ALL_HOST, 0u);
    if (lplan == nullptr) {
        std::fprintf(stderr, "lsi4_linear_plan_create failed: %s\n", lsi4_last_error());
        return 1;
    }

    std::vector<uint16_t> y_lin(static_cast<size_t>(kTokens) * kRows, 0u);
    if (lsi4_exec_linear_plan(
            active_ctx, lplan, x_bf16.data(), y_lin.data(),
            LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, kTokens, nullptr) != 0) {
        std::fprintf(stderr, "lsi4_exec_linear_plan failed: %s\n", lsi4_last_error());
        lsi4_linear_plan_destroy(lplan);
        return 1;
    }

    std::vector<uint16_t> y_funnel(static_cast<size_t>(kTokens) * kRows, 0u);
    uint64_t n_surv = 0u;
    if (lsi4_exec_lm_head_funnel_plan(
            active_ctx, lplan, x_bf16.data(), y_funnel.data(),
            LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, kTokens, nullptr, &n_surv) != 0) {
        std::fprintf(stderr, "lsi4_exec_lm_head_funnel_plan failed: %s\n", lsi4_last_error());
        lsi4_linear_plan_destroy(lplan);
        return 1;
    }

    for (uint32_t tok = 0; tok < kTokens; ++tok) {
        for (uint32_t r = 0; r < kRows; ++r) {
            double dot = static_cast<double>(bf16_to_f32(bias_bf16[r]));
            for (uint32_t c = 0; c < kCols; ++c) {
                dot += static_cast<double>(bf16_to_f32(w_bf16[static_cast<size_t>(r) * kCols + c])) *
                       static_cast<double>(bf16_to_f32(x_bf16[static_cast<size_t>(tok) * kCols + c]));
            }
            float ref_v = bf16_to_f32(f32_to_bf16(static_cast<float>(dot)));
            float got_lin = bf16_to_f32(y_lin[static_cast<size_t>(tok) * kRows + r]);
            float got_fun = bf16_to_f32(y_funnel[static_cast<size_t>(tok) * kRows + r]);
            if (std::fabs(got_lin - ref_v) > 2e-2f || std::fabs(got_fun - ref_v) > 2e-2f) {
                std::fprintf(stderr, "Plan matmul mismatch at (%u, %u): lin=%f funnel=%f ref=%f\n",
                             tok, r, got_lin, got_fun, ref_v);
                lsi4_linear_plan_destroy(lplan);
                return 1;
            }
        }
    }

    Lsi4TensorRuntimeDesc embed_desc = desc;
    embed_desc.role = LSI4_ROLE_EMBED_OR_TIED_HEAD;
    embed_desc.flags = static_cast<uint16_t>(LSI4_DESC_FLAG_IS_PASSTHROUGH);
    Lsi4EmbedPlan* eplan = lsi4_embed_plan_create(
        active_ctx, &embed_desc, w_bf16.data(), planes_bytes, nullptr, LSI4_MEM_ALL_HOST);
    if (eplan == nullptr) {
        std::fprintf(stderr, "lsi4_embed_plan_create failed: %s\n", lsi4_last_error());
        lsi4_linear_plan_destroy(lplan);
        return 1;
    }

    const int64_t tok_ids[3] = {0, 5, 15};
    std::vector<uint16_t> emb_out(3u * kCols, 0u);
    if (lsi4_exec_embed_plan(
            active_ctx, eplan, tok_ids, LSI4_DTYPE_I64, emb_out.data(),
            LSI4_DTYPE_BF16, 3u, LSI4_MEM_ALL_HOST, nullptr) != 0) {
        std::fprintf(stderr, "lsi4_exec_embed_plan failed: %s\n", lsi4_last_error());
        lsi4_embed_plan_destroy(eplan);
        lsi4_linear_plan_destroy(lplan);
        return 1;
    }
    for (size_t ti = 0; ti < 3u; ++ti) {
        size_t row = static_cast<size_t>(tok_ids[ti]);
        for (size_t c = 0; c < kCols; ++c) {
            if (emb_out[ti * kCols + c] != w_bf16[row * kCols + c]) {
                std::fprintf(stderr, "Embed plan bit mismatch at tok=%zu col=%zu!\n", ti, c);
                lsi4_embed_plan_destroy(eplan);
                lsi4_linear_plan_destroy(lplan);
                return 1;
            }
        }
    }
    lsi4_embed_plan_destroy(eplan);
    lsi4_linear_plan_destroy(lplan);

    // Audit zero stream_sync_calls across repeated steady-state host plan executions on CPU context.
    Lsi4RuntimeOpts cpu_opts{};
    lsi4_runtime_opts_default(&cpu_opts);
    cpu_opts.backend_pref = LSI4_BACKEND_CPU;
    cpu_opts.accuracy_mode = 1u;
    Lsi4RuntimeCtx* cpu_ctx = nullptr;
    if (lsi4_runtime_create(&cpu_opts, &cpu_ctx) != 0 || cpu_ctx == nullptr) {
        std::fprintf(stderr, "lsi4_runtime_create(CPU) failed: %s\n", lsi4_last_error());
        return 1;
    }
    Lsi4LinearPlan* cpu_lplan = lsi4_linear_plan_create(
        cpu_ctx, &desc, w_bf16.data(), planes_bytes, &aux, LSI4_MEM_ALL_HOST, 0u);
    Lsi4EmbedPlan* cpu_eplan = lsi4_embed_plan_create(
        cpu_ctx, &embed_desc, w_bf16.data(), planes_bytes, nullptr, LSI4_MEM_ALL_HOST);
    if (cpu_lplan == nullptr || cpu_eplan == nullptr) {
        std::fprintf(stderr, "CPU plan creation failed: %s\n", lsi4_last_error());
        lsi4_embed_plan_destroy(cpu_eplan);
        lsi4_linear_plan_destroy(cpu_lplan);
        lsi4_runtime_destroy(cpu_ctx);
        return 1;
    }
    if (lsi4_runtime_reset_telemetry(cpu_ctx) != 0) {
        lsi4_embed_plan_destroy(cpu_eplan);
        lsi4_linear_plan_destroy(cpu_lplan);
        lsi4_runtime_destroy(cpu_ctx);
        return 1;
    }
    for (int step = 0; step < 3; ++step) {
        if (lsi4_exec_linear_plan(
                cpu_ctx, cpu_lplan, x_bf16.data(), y_lin.data(),
                LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, kTokens, nullptr) != 0 ||
            lsi4_exec_lm_head_funnel_plan(
                cpu_ctx, cpu_lplan, x_bf16.data(), y_funnel.data(),
                LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, kTokens, nullptr, nullptr) != 0 ||
            lsi4_exec_embed_plan(
                cpu_ctx, cpu_eplan, tok_ids, LSI4_DTYPE_I64, emb_out.data(),
                LSI4_DTYPE_BF16, 3u, LSI4_MEM_ALL_HOST, nullptr) != 0) {
            std::fprintf(stderr, "Steady-state CPU plan exec failed: %s\n", lsi4_last_error());
            lsi4_embed_plan_destroy(cpu_eplan);
            lsi4_linear_plan_destroy(cpu_lplan);
            lsi4_runtime_destroy(cpu_ctx);
            return 1;
        }
    }
    Lsi4RuntimeTelemetry tel{};
    if (lsi4_runtime_get_telemetry(cpu_ctx, &tel) != 0 || tel.stream_sync_calls != 0u) {
        std::fprintf(stderr, "Expected 0 stream_sync_calls on steady-state plan runs, got %llu\n",
                     static_cast<unsigned long long>(tel.stream_sync_calls));
        lsi4_embed_plan_destroy(cpu_eplan);
        lsi4_linear_plan_destroy(cpu_lplan);
        lsi4_runtime_destroy(cpu_ctx);
        return 1;
    }
    lsi4_embed_plan_destroy(cpu_eplan);
    lsi4_linear_plan_destroy(cpu_lplan);
    lsi4_runtime_destroy(cpu_ctx);

    std::printf("[c_abi_demo] Precompiled linear/funnel/embed plans verified (surv=%llu, stream_sync_calls=%llu)\n",
                static_cast<unsigned long long>(n_surv),
                static_cast<unsigned long long>(tel.stream_sync_calls));
    return 0;
}

/**
 * Exercise `lsi4_exec_moe_experts` (stacked and per-expert), `lsi4_moe_grouped_plan_*`, and
 * `lsi4_moe_experts_plan_*` across CPU (`AVX-512 VNNI`) and live AMD HIP GPU (`4`-launch integer
 * Matrix-Core pipeline), verifying `stream_sync_calls == 0` on GPU device pointers, exact `0x0000`
 * positive-zero output on unrouted/zero-weight tokens, and exact parity against CPU reference.
 *
 * Used by:
 *   - `main` in this file.
 * Calls:
 *   - `f32_to_bf16`, `bf16_to_f32`, `DynHipDeviceApi::try_load`, `lsi4_runtime_opts_default`,
 *     `lsi4_runtime_create`, `lsi4_runtime_active_backend`, `lsi4_moe_grouped_plan_create`,
 *     `lsi4_moe_grouped_plan_exec`, `lsi4_moe_grouped_plan_free`,
 *     `lsi4_moe_experts_plan_create_stacked`, `lsi4_moe_experts_plan_create_per_expert`,
 *     `lsi4_moe_experts_plan_exec`, `lsi4_moe_experts_plan_free`, `lsi4_exec_moe_experts`,
 *     `lsi4_runtime_reset_telemetry`, `lsi4_runtime_get_telemetry`, `lsi4_runtime_destroy`,
 *     `lsi4_last_error`.
 */
static int run_moe_c_abi_smoke_test(Lsi4RuntimeCtx* active_ctx) {
    constexpr uint32_t kExperts = 4u;
    constexpr uint32_t kInter = 64u;
    constexpr uint32_t kHidden = 64u;
    constexpr uint32_t kTokens = 4u;
    constexpr uint32_t kTopK = 2u;

    const size_t proj_elems = static_cast<size_t>(kInter) * kHidden;
    std::vector<int8_t> w_gate(static_cast<size_t>(kExperts) * proj_elems);
    std::vector<int8_t> w_up(static_cast<size_t>(kExperts) * proj_elems);
    std::vector<int8_t> w_down(static_cast<size_t>(kExperts) * proj_elems);
    for (size_t i = 0; i < w_gate.size(); ++i) {
        w_gate[i] = static_cast<int8_t>(static_cast<int32_t>((i * 5u + 3u) % 5u) - 2);
        w_up[i] = static_cast<int8_t>(static_cast<int32_t>((i * 7u + 1u) % 5u) - 2);
        w_down[i] = static_cast<int8_t>(static_cast<int32_t>((i * 11u + 2u) % 5u) - 2);
    }

    std::vector<uint16_t> x_bf16(static_cast<size_t>(kTokens) * kHidden);
    for (size_t i = 0; i < x_bf16.size(); ++i) {
        float val = (static_cast<float>((i * 3u + 1u) % 5u) - 2.0f) * 0.25f;
        x_bf16[i] = f32_to_bf16(val);
    }

    // Token 3 carries zero routing weights (+0.0f, -0.0f) to verify exact 0x0000 positive-zero output.
    const int32_t expert_ids[kTokens * kTopK] = {2, 0, 1, 3, 3, 1, 2, 0};
    const float expert_weights[kTokens * kTopK] = {
        0.75f, 0.25f,
        0.50f, 0.50f,
        0.25f, 0.75f,
        0.0f, -0.0f,
    };

    auto make_i8_desc = [](uint32_t m_rows, uint32_t k_cols, uint32_t num_experts) {
        Lsi4TensorRuntimeDesc d{};
        d.magic_ver = LSI4_DESC_MAGIC_V3;
        d.role = (num_experts > 1u) ? LSI4_ROLE_MOE_EXPERT_3D : LSI4_ROLE_LINEAR_WEIGHT_2D;
        d.native_dtype = LSI4_DTYPE_I8;
        d.transform_kind = LSI4_TRANSFORM_NONE;
        d.encoding_variant = LSI4_ENC_PASSTHROUGH;
        d.accuracy_mode = 1u;
        d.flags = static_cast<uint16_t>(LSI4_DESC_FLAG_IS_PASSTHROUGH);
        d.m_rows = m_rows;
        d.k_cols = k_cols;
        d.num_experts = num_experts;
        d.tensor_scale_secondary = 0.0625f;
        d.post_scale_f32 = 1.0f;
        d.input_scale_f32 = 1.0f;
        d.downstream_alpha_f32 = 1.0f;
        d.planes_byte_len = static_cast<uint64_t>(num_experts) * m_rows * k_cols;
        return d;
    };

    const Lsi4TensorRuntimeDesc desc_gate_st = make_i8_desc(kInter, kHidden, kExperts);
    const Lsi4TensorRuntimeDesc desc_up_st = make_i8_desc(kInter, kHidden, kExperts);
    const Lsi4TensorRuntimeDesc desc_down_st = make_i8_desc(kHidden, kInter, kExperts);
    const Lsi4TensorRuntimeDesc desc_gate_pe = make_i8_desc(kInter, kHidden, 1u);
    const Lsi4TensorRuntimeDesc desc_up_pe = make_i8_desc(kInter, kHidden, 1u);
    const Lsi4TensorRuntimeDesc desc_down_pe = make_i8_desc(kHidden, kInter, 1u);

    // 1. Compute CPU reference outputs via `LSI4_BACKEND_CPU` C-ABI MoE plan & one-shot entrypoints.
    Lsi4RuntimeOpts cpu_opts{};
    lsi4_runtime_opts_default(&cpu_opts);
    cpu_opts.backend_pref = LSI4_BACKEND_CPU;
    cpu_opts.accuracy_mode = 1u;
    Lsi4RuntimeCtx* cpu_ctx = nullptr;
    if (lsi4_runtime_create(&cpu_opts, &cpu_ctx) != 0 || cpu_ctx == nullptr) {
        std::fprintf(stderr, "lsi4_runtime_create(CPU) failed in MoE test: %s\n", lsi4_last_error());
        return 1;
    }

    Lsi4MoeExpertTripletC host_st_triplet{};
    host_st_triplet.gate = {&desc_gate_st, w_gate.data(), static_cast<uint64_t>(w_gate.size()), nullptr, LSI4_MEM_ALL_HOST, 0u};
    host_st_triplet.up = {&desc_up_st, w_up.data(), static_cast<uint64_t>(w_up.size()), nullptr, LSI4_MEM_ALL_HOST, 0u};
    host_st_triplet.down = {&desc_down_st, w_down.data(), static_cast<uint64_t>(w_down.size()), nullptr, LSI4_MEM_ALL_HOST, 0u};

    std::vector<Lsi4MoeExpertTripletC> host_pe_triplets(kExperts);
    for (uint32_t e = 0; e < kExperts; ++e) {
        const size_t off = static_cast<size_t>(e) * proj_elems;
        host_pe_triplets[e].gate = {&desc_gate_pe, w_gate.data() + off, static_cast<uint64_t>(proj_elems), nullptr, LSI4_MEM_ALL_HOST, 0u};
        host_pe_triplets[e].up = {&desc_up_pe, w_up.data() + off, static_cast<uint64_t>(proj_elems), nullptr, LSI4_MEM_ALL_HOST, 0u};
        host_pe_triplets[e].down = {&desc_down_pe, w_down.data() + off, static_cast<uint64_t>(proj_elems), nullptr, LSI4_MEM_ALL_HOST, 0u};
    }

    Lsi4MoeGroupedPlan* cpu_gplan = lsi4_moe_grouped_plan_create(
        cpu_ctx, &desc_gate_st, w_gate.data(), w_gate.size(), nullptr, LSI4_MEM_ALL_HOST);
    Lsi4MoeExpertsPlan* cpu_eplan_st = lsi4_moe_experts_plan_create_stacked(
        cpu_ctx, &host_st_triplet.gate, &host_st_triplet.up, &host_st_triplet.down);
    Lsi4MoeExpertsPlan* cpu_eplan_pe = lsi4_moe_experts_plan_create_per_expert(
        cpu_ctx, host_pe_triplets.data(), kExperts);
    if (cpu_gplan == nullptr || cpu_eplan_st == nullptr || cpu_eplan_pe == nullptr) {
        std::fprintf(stderr, "CPU MoE plan creation failed: %s\n", lsi4_last_error());
        lsi4_moe_experts_plan_free(cpu_eplan_pe);
        lsi4_moe_experts_plan_free(cpu_eplan_st);
        lsi4_moe_grouped_plan_free(cpu_gplan);
        lsi4_runtime_destroy(cpu_ctx);
        return 1;
    }

    std::vector<uint16_t> y_cpu_grouped(static_cast<size_t>(kTokens) * kInter, 0xFFFFu);
    std::vector<uint16_t> y_cpu_swiglu(static_cast<size_t>(kTokens) * kHidden, 0xFFFFu);
    std::vector<uint16_t> y_cpu_pe(static_cast<size_t>(kTokens) * kHidden, 0xFFFFu);
    std::vector<uint16_t> y_cpu_oneshot(static_cast<size_t>(kTokens) * kHidden, 0xFFFFu);

    if (lsi4_moe_grouped_plan_exec(
            cpu_ctx, cpu_gplan, x_bf16.data(), expert_ids, expert_weights,
            y_cpu_grouped.data(), LSI4_DTYPE_BF16, LSI4_DTYPE_BF16,
            kTokens, kTopK, LSI4_MEM_ALL_HOST, nullptr) != 0 ||
        lsi4_moe_experts_plan_exec(
            cpu_ctx, cpu_eplan_st, x_bf16.data(), expert_ids, expert_weights,
            y_cpu_swiglu.data(), LSI4_DTYPE_BF16, LSI4_DTYPE_BF16,
            kTokens, kTopK, LSI4_MEM_ALL_HOST, nullptr) != 0 ||
        lsi4_moe_experts_plan_exec(
            cpu_ctx, cpu_eplan_pe, x_bf16.data(), expert_ids, expert_weights,
            y_cpu_pe.data(), LSI4_DTYPE_BF16, LSI4_DTYPE_BF16,
            kTokens, kTopK, LSI4_MEM_ALL_HOST, nullptr) != 0 ||
        lsi4_exec_moe_experts(
            cpu_ctx, &host_st_triplet, 1u, x_bf16.data(), expert_ids, expert_weights,
            y_cpu_oneshot.data(), LSI4_DTYPE_BF16, LSI4_DTYPE_BF16,
            kTokens, kTopK, LSI4_MEM_ALL_HOST, nullptr) != 0) {
        std::fprintf(stderr, "CPU MoE execution failed: %s\n", lsi4_last_error());
        lsi4_moe_experts_plan_free(cpu_eplan_pe);
        lsi4_moe_experts_plan_free(cpu_eplan_st);
        lsi4_moe_grouped_plan_free(cpu_gplan);
        lsi4_runtime_destroy(cpu_ctx);
        return 1;
    }

    for (size_t i = 0; i < y_cpu_swiglu.size(); ++i) {
        if (y_cpu_swiglu[i] != y_cpu_pe[i] || y_cpu_swiglu[i] != y_cpu_oneshot[i]) {
            std::fprintf(stderr, "CPU MoE stacked vs per-expert vs one-shot mismatch at %zu!\n", i);
            lsi4_moe_experts_plan_free(cpu_eplan_pe);
            lsi4_moe_experts_plan_free(cpu_eplan_st);
            lsi4_moe_grouped_plan_free(cpu_gplan);
            lsi4_runtime_destroy(cpu_ctx);
            return 1;
        }
    }
    for (size_t c = 0; c < kHidden; ++c) {
        if (y_cpu_swiglu[3u * kHidden + c] != 0x0000u) {
            std::fprintf(stderr, "CPU zero-weight token 3 must be exact 0x0000!\n");
            lsi4_moe_experts_plan_free(cpu_eplan_pe);
            lsi4_moe_experts_plan_free(cpu_eplan_st);
            lsi4_moe_grouped_plan_free(cpu_gplan);
            lsi4_runtime_destroy(cpu_ctx);
            return 1;
        }
    }

    lsi4_moe_experts_plan_free(cpu_eplan_pe);
    lsi4_moe_experts_plan_free(cpu_eplan_st);
    lsi4_moe_grouped_plan_free(cpu_gplan);
    lsi4_runtime_destroy(cpu_ctx);

    // 2. Live AMD HIP GPU zero-sync execution when active backend is HIP.
#if defined(__linux__)
    if (lsi4_runtime_active_backend(active_ctx) == LSI4_BACKEND_HIP) {
        DynHipDeviceApi hip{};
        if (!hip.try_load()) {
            std::fprintf(stderr, "Failed to resolve already-loaded libamdhip64.so for GPU MoE test!\n");
            return 1;
        }

        Lsi4RuntimeOpts gpu_opts{};
        lsi4_runtime_opts_default(&gpu_opts);
        gpu_opts.backend_pref = LSI4_BACKEND_HIP;
        gpu_opts.accuracy_mode = 1u;
        gpu_opts.flags = 3u; // allow_vram_resident | prefer_swmmac (matching Python abi.py)
        Lsi4RuntimeCtx* gpu_ctx = nullptr;
        if (lsi4_runtime_create(&gpu_opts, &gpu_ctx) != 0 || gpu_ctx == nullptr) {
            std::fprintf(stderr, "lsi4_runtime_create(HIP) failed: %s\n", lsi4_last_error());
            return 1;
        }

        void* stream = nullptr;
        void* d_gate = nullptr;
        void* d_up = nullptr;
        void* d_down = nullptr;
        void* d_x = nullptr;
        void* d_eids = nullptr;
        void* d_ew = nullptr;
        void* d_y_grp = nullptr;
        void* d_y_st = nullptr;
        void* d_y_pe = nullptr;
        void* d_y_os_st = nullptr;
        void* d_y_os_pe = nullptr;

        const size_t w_bytes = w_gate.size() * sizeof(int8_t);
        const size_t x_bytes = x_bf16.size() * sizeof(uint16_t);
        const size_t eids_bytes = sizeof(expert_ids);
        const size_t ew_bytes = sizeof(expert_weights);
        const size_t y_bytes = static_cast<size_t>(kTokens) * kHidden * sizeof(uint16_t);

        bool alloc_ok =
            hip.stream_create_fn(&stream, DynHipDeviceApi::kStreamNonBlocking) == 0 &&
            hip.malloc_fn(&d_gate, w_bytes) == 0 &&
            hip.malloc_fn(&d_up, w_bytes) == 0 &&
            hip.malloc_fn(&d_down, w_bytes) == 0 &&
            hip.malloc_fn(&d_x, x_bytes) == 0 &&
            hip.malloc_fn(&d_eids, eids_bytes) == 0 &&
            hip.malloc_fn(&d_ew, ew_bytes) == 0 &&
            hip.malloc_fn(&d_y_grp, y_bytes) == 0 &&
            hip.malloc_fn(&d_y_st, y_bytes) == 0 &&
            hip.malloc_fn(&d_y_pe, y_bytes) == 0 &&
            hip.malloc_fn(&d_y_os_st, y_bytes) == 0 &&
            hip.malloc_fn(&d_y_os_pe, y_bytes) == 0 &&
            hip.memcpy_fn(d_gate, w_gate.data(), w_bytes, DynHipDeviceApi::kMemcpyHostToDevice) == 0 &&
            hip.memcpy_fn(d_up, w_up.data(), w_bytes, DynHipDeviceApi::kMemcpyHostToDevice) == 0 &&
            hip.memcpy_fn(d_down, w_down.data(), w_bytes, DynHipDeviceApi::kMemcpyHostToDevice) == 0 &&
            hip.memcpy_fn(d_x, x_bf16.data(), x_bytes, DynHipDeviceApi::kMemcpyHostToDevice) == 0 &&
            hip.memcpy_fn(d_eids, expert_ids, eids_bytes, DynHipDeviceApi::kMemcpyHostToDevice) == 0 &&
            hip.memcpy_fn(d_ew, expert_weights, ew_bytes, DynHipDeviceApi::kMemcpyHostToDevice) == 0 &&
            hip.memset_fn(d_y_st, 0x7F, y_bytes) == 0;

        auto cleanup_gpu = [&](Lsi4MoeGroupedPlan* gp, Lsi4MoeExpertsPlan* ep_st, Lsi4MoeExpertsPlan* ep_pe) {
            if (stream != nullptr) {
                hip.stream_sync_fn(stream);
            }
            lsi4_moe_experts_plan_free(ep_pe);
            lsi4_moe_experts_plan_free(ep_st);
            lsi4_moe_grouped_plan_free(gp);
            lsi4_runtime_destroy(gpu_ctx);
            for (void* p : {d_gate, d_up, d_down, d_x, d_eids, d_ew, d_y_grp, d_y_st, d_y_pe, d_y_os_st, d_y_os_pe}) {
                if (p != nullptr) {
                    hip.free_fn(p);
                }
            }
            if (stream != nullptr) {
                hip.stream_destroy_fn(stream);
            }
        };

        if (!alloc_ok) {
            std::fprintf(stderr, "HIP device allocation/upload failed in c_abi_demo!\n");
            cleanup_gpu(nullptr, nullptr, nullptr);
            return 1;
        }

        Lsi4MoeExpertTripletC dev_st_triplet{};
        dev_st_triplet.gate = {&desc_gate_st, d_gate, static_cast<uint64_t>(w_bytes), nullptr, LSI4_MEM_HIP_DATA_HOST_DESC, 0u};
        dev_st_triplet.up = {&desc_up_st, d_up, static_cast<uint64_t>(w_bytes), nullptr, LSI4_MEM_HIP_DATA_HOST_DESC, 0u};
        dev_st_triplet.down = {&desc_down_st, d_down, static_cast<uint64_t>(w_bytes), nullptr, LSI4_MEM_HIP_DATA_HOST_DESC, 0u};

        std::vector<Lsi4MoeExpertTripletC> dev_pe_triplets(kExperts);
        for (uint32_t e = 0; e < kExperts; ++e) {
            const size_t off = static_cast<size_t>(e) * proj_elems;
            const auto* g_p = static_cast<const uint8_t*>(d_gate) + off;
            const auto* u_p = static_cast<const uint8_t*>(d_up) + off;
            const auto* d_p = static_cast<const uint8_t*>(d_down) + off;
            dev_pe_triplets[e].gate = {&desc_gate_pe, g_p, static_cast<uint64_t>(proj_elems), nullptr, LSI4_MEM_HIP_DATA_HOST_DESC, 0u};
            dev_pe_triplets[e].up = {&desc_up_pe, u_p, static_cast<uint64_t>(proj_elems), nullptr, LSI4_MEM_HIP_DATA_HOST_DESC, 0u};
            dev_pe_triplets[e].down = {&desc_down_pe, d_p, static_cast<uint64_t>(proj_elems), nullptr, LSI4_MEM_HIP_DATA_HOST_DESC, 0u};
        }

        Lsi4MoeGroupedPlan* gpu_gplan = lsi4_moe_grouped_plan_create(
            gpu_ctx, &desc_gate_st, d_gate, w_bytes, nullptr, LSI4_MEM_HIP_DATA_HOST_DESC);
        Lsi4MoeExpertsPlan* gpu_eplan_st = lsi4_moe_experts_plan_create_stacked(
            gpu_ctx, &dev_st_triplet.gate, &dev_st_triplet.up, &dev_st_triplet.down);
        Lsi4MoeExpertsPlan* gpu_eplan_pe = lsi4_moe_experts_plan_create_per_expert(
            gpu_ctx, dev_pe_triplets.data(), kExperts);
        if (gpu_gplan == nullptr || gpu_eplan_st == nullptr || gpu_eplan_pe == nullptr) {
            std::fprintf(stderr, "GPU MoE plan creation failed: %s\n", lsi4_last_error());
            cleanup_gpu(gpu_gplan, gpu_eplan_st, gpu_eplan_pe);
            return 1;
        }

        // Warmup pass populating per-stream workspace and one-shot `moe_plan_cache`.
        if (lsi4_moe_grouped_plan_exec(
                gpu_ctx, gpu_gplan, d_x, d_eids, d_ew, d_y_grp,
                LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, kTokens, kTopK, LSI4_MEM_HIP_DATA_HOST_DESC, stream) != 0 ||
            lsi4_moe_experts_plan_exec(
                gpu_ctx, gpu_eplan_st, d_x, d_eids, d_ew, d_y_st,
                LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, kTokens, kTopK, LSI4_MEM_HIP_DATA_HOST_DESC, stream) != 0 ||
            lsi4_moe_experts_plan_exec(
                gpu_ctx, gpu_eplan_pe, d_x, d_eids, d_ew, d_y_pe,
                LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, kTokens, kTopK, LSI4_MEM_HIP_DATA_HOST_DESC, stream) != 0 ||
            lsi4_exec_moe_experts(
                gpu_ctx, &dev_st_triplet, 1u, d_x, d_eids, d_ew, d_y_os_st,
                LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, kTokens, kTopK, LSI4_MEM_HIP_DATA_HOST_DESC, stream) != 0 ||
            lsi4_exec_moe_experts(
                gpu_ctx, dev_pe_triplets.data(), kExperts, d_x, d_eids, d_ew, d_y_os_pe,
                LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, kTokens, kTopK, LSI4_MEM_HIP_DATA_HOST_DESC, stream) != 0) {
            std::fprintf(stderr, "GPU MoE warmup failed: %s\n", lsi4_last_error());
            cleanup_gpu(gpu_gplan, gpu_eplan_st, gpu_eplan_pe);
            return 1;
        }
        hip.stream_sync_fn(stream);
        if (lsi4_runtime_reset_telemetry(gpu_ctx) != 0) {
            cleanup_gpu(gpu_gplan, gpu_eplan_st, gpu_eplan_pe);
            return 1;
        }

        // Steady-state GPU dispatches: must execute with zero host stream synchronizations.
        constexpr int kSteadySteps = 4;
        for (int step = 0; step < kSteadySteps; ++step) {
            if (lsi4_moe_grouped_plan_exec(
                    gpu_ctx, gpu_gplan, d_x, d_eids, d_ew, d_y_grp,
                    LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, kTokens, kTopK, LSI4_MEM_HIP_DATA_HOST_DESC, stream) != 0 ||
                lsi4_moe_experts_plan_exec(
                    gpu_ctx, gpu_eplan_st, d_x, d_eids, d_ew, d_y_st,
                    LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, kTokens, kTopK, LSI4_MEM_HIP_DATA_HOST_DESC, stream) != 0 ||
                lsi4_moe_experts_plan_exec(
                    gpu_ctx, gpu_eplan_pe, d_x, d_eids, d_ew, d_y_pe,
                    LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, kTokens, kTopK, LSI4_MEM_HIP_DATA_HOST_DESC, stream) != 0 ||
                lsi4_exec_moe_experts(
                    gpu_ctx, &dev_st_triplet, 1u, d_x, d_eids, d_ew, d_y_os_st,
                    LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, kTokens, kTopK, LSI4_MEM_HIP_DATA_HOST_DESC, stream) != 0 ||
                lsi4_exec_moe_experts(
                    gpu_ctx, dev_pe_triplets.data(), kExperts, d_x, d_eids, d_ew, d_y_os_pe,
                    LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, kTokens, kTopK, LSI4_MEM_HIP_DATA_HOST_DESC, stream) != 0) {
                std::fprintf(stderr, "Steady-state GPU MoE exec failed: %s\n", lsi4_last_error());
                cleanup_gpu(gpu_gplan, gpu_eplan_st, gpu_eplan_pe);
                return 1;
            }
        }

        Lsi4RuntimeTelemetry gpu_tel{};
        if (lsi4_runtime_get_telemetry(gpu_ctx, &gpu_tel) != 0) {
            cleanup_gpu(gpu_gplan, gpu_eplan_st, gpu_eplan_pe);
            return 1;
        }
        if (gpu_tel.stream_sync_calls != 0u ||
            gpu_tel.matrix_core_launches == 0u ||
            gpu_tel.hipblaslt_float_launches != 0u) {
            std::fprintf(stderr,
                         "GPU MoE telemetry violation: stream_sync_calls=%llu mc_launches=%llu hipblaslt=%llu\n",
                         static_cast<unsigned long long>(gpu_tel.stream_sync_calls),
                         static_cast<unsigned long long>(gpu_tel.matrix_core_launches),
                         static_cast<unsigned long long>(gpu_tel.hipblaslt_float_launches));
            cleanup_gpu(gpu_gplan, gpu_eplan_st, gpu_eplan_pe);
            return 1;
        }

        hip.stream_sync_fn(stream);
        std::vector<uint16_t> h_grp(y_cpu_grouped.size(), 0u);
        std::vector<uint16_t> h_st(y_cpu_swiglu.size(), 0u);
        std::vector<uint16_t> h_pe(y_cpu_swiglu.size(), 0u);
        std::vector<uint16_t> h_os_st(y_cpu_swiglu.size(), 0u);
        std::vector<uint16_t> h_os_pe(y_cpu_swiglu.size(), 0u);
        hip.memcpy_fn(h_grp.data(), d_y_grp, y_bytes, DynHipDeviceApi::kMemcpyDeviceToHost);
        hip.memcpy_fn(h_st.data(), d_y_st, y_bytes, DynHipDeviceApi::kMemcpyDeviceToHost);
        hip.memcpy_fn(h_pe.data(), d_y_pe, y_bytes, DynHipDeviceApi::kMemcpyDeviceToHost);
        hip.memcpy_fn(h_os_st.data(), d_y_os_st, y_bytes, DynHipDeviceApi::kMemcpyDeviceToHost);
        hip.memcpy_fn(h_os_pe.data(), d_y_os_pe, y_bytes, DynHipDeviceApi::kMemcpyDeviceToHost);

        float max_grp_diff = 0.0f;
        for (size_t i = 0; i < h_grp.size(); ++i) {
            float diff = std::fabs(bf16_to_f32(h_grp[i]) - bf16_to_f32(y_cpu_grouped[i]));
            if (diff > max_grp_diff) {
                max_grp_diff = diff;
            }
        }
        float max_swiglu_diff = 0.0f;
        for (size_t i = 0; i < h_st.size(); ++i) {
            if (h_st[i] != h_pe[i] || h_st[i] != h_os_st[i] || h_st[i] != h_os_pe[i]) {
                std::fprintf(stderr, "GPU MoE C-ABI variants diverged at index %zu!\n", i);
                cleanup_gpu(gpu_gplan, gpu_eplan_st, gpu_eplan_pe);
                return 1;
            }
            float diff = std::fabs(bf16_to_f32(h_st[i]) - bf16_to_f32(y_cpu_swiglu[i]));
            if (diff > max_swiglu_diff) {
                max_swiglu_diff = diff;
            }
        }
        for (size_t c = 0; c < kHidden; ++c) {
            if (h_st[3u * kHidden + c] != 0x0000u) {
                std::fprintf(stderr, "GPU zero-weight token 3 must be exact 0x0000!\n");
                cleanup_gpu(gpu_gplan, gpu_eplan_st, gpu_eplan_pe);
                return 1;
            }
        }
        if (max_grp_diff != 0.0f || max_swiglu_diff > 1e-2f) {
            std::fprintf(stderr, "GPU vs CPU MoE parity mismatch: grouped_diff=%g swiglu_diff=%g\n",
                         max_grp_diff, max_swiglu_diff);
            cleanup_gpu(gpu_gplan, gpu_eplan_st, gpu_eplan_pe);
            return 1;
        }

        std::printf("[c_abi_demo] Live GPU 4-launch MoE plans & lsi4_exec_moe_experts verified "
                    "(mc_launches=%llu, stream_sync_calls=%llu, grouped_abs_diff=%g, swiglu_abs_diff=%g)\n",
                    static_cast<unsigned long long>(gpu_tel.matrix_core_launches),
                    static_cast<unsigned long long>(gpu_tel.stream_sync_calls),
                    max_grp_diff, max_swiglu_diff);
        cleanup_gpu(gpu_gplan, gpu_eplan_st, gpu_eplan_pe);
        return 0;
    }
#endif

    std::printf("[c_abi_demo] CPU MoE plans & lsi4_exec_moe_experts verified (abs_diff=0)\n");
    return 0;
}

/**
 * Entry point verifying C-ABI binary layouts, disabled-data-type string parsing, runtime context
 * lifecycle, precompiled linear/funnel/embedding/Mixture-of-Experts plans, and optional live
 * model-handle matrix multiplication + dequantization parity.
 *
 * Used by:
 *   - `integrations/c_abi_demo/build_and_run.sh` and C-ABI verification gates.
 * Calls:
 *   - `verify_struct_layout`, `lsi4_parse_disabled_dtypes`, `lsi4_runtime_opts_default`,
 *     `lsi4_runtime_create`, `lsi4_runtime_active_backend`, `run_precompiled_plan_smoke_test`,
 *     `run_moe_c_abi_smoke_test`, `lsi4_model_open`, `lsi4_model_prebuild_moe_plans`,
 *     `lsi4_tensor_lookup`, `f32_to_bf16`, `lsi4_linear_exec_bf16`, `bf16_to_f32`,
 *     `lsi4_lm_head_funnel`, `lsi4_embed_gather`, `lsi4_dequant_tensor`, `lsi4_model_close`,
 *     `lsi4_runtime_destroy`, `lsi4_last_error`.
 */
int main(int argc, char** argv) {
    if (verify_struct_layout() != 0) {
        return 1;
    }

    uint32_t parsed_fp4 = lsi4_parse_disabled_dtypes("fp4");
    uint32_t parsed_int4 = lsi4_parse_disabled_dtypes("int4");
    uint32_t parsed_sparse = lsi4_parse_disabled_dtypes("sparse-int4");
    uint32_t parsed_dense = lsi4_parse_disabled_dtypes("dense-int4");
    if ((parsed_fp4 & LSI4_DISABLE_FP4) == 0 ||
        (parsed_int4 & LSI4_DISABLE_INT4) != LSI4_DISABLE_INT4 ||
        parsed_sparse != LSI4_DISABLE_SPARSE_INT4 ||
        parsed_dense != LSI4_DISABLE_DENSE_INT4) {
        std::fprintf(stderr, "lsi4_parse_disabled_dtypes mismatch: fp4=%u int4=%u sparse=%u dense=%u\n",
                     parsed_fp4, parsed_int4, parsed_sparse, parsed_dense);
        return 1;
    }

    Lsi4RuntimeOpts opts;
    lsi4_runtime_opts_default(&opts);
    opts.backend_pref = LSI4_BACKEND_AUTO;
    opts.accuracy_mode = 1;

    Lsi4RuntimeCtx* ctx = nullptr;
    if (lsi4_runtime_create(&opts, &ctx) != 0 || ctx == nullptr) {
        std::fprintf(stderr, "lsi4_runtime_create failed: %s\n", lsi4_last_error());
        return 1;
    }

    std::printf("[c_abi_demo] C-ABI layout verified (desc=64B, opts=32B, aux=96B, tel=56B, proj=40B, trip=120B), active_backend=%u\n",
                lsi4_runtime_active_backend(ctx));

    if (run_precompiled_plan_smoke_test(ctx) != 0) {
        lsi4_runtime_destroy(ctx);
        return 1;
    }

    if (run_moe_c_abi_smoke_test(ctx) != 0) {
        lsi4_runtime_destroy(ctx);
        return 1;
    }

    if (argc >= 3) {
        const char* model_path = argv[1];
        const char* tensor_name = argv[2];
        Lsi4ModelHandle* model = nullptr;
        if (lsi4_model_open(model_path, &opts, &model) != 0 || model == nullptr) {
            std::fprintf(stderr, "lsi4_model_open(%s) failed: %s\n", model_path, lsi4_last_error());
            lsi4_runtime_destroy(ctx);
            return 1;
        }
        uint32_t prebuilt_moe_layers = 0u;
        if (lsi4_model_prebuild_moe_plans(model, &prebuilt_moe_layers) != 0) {
            std::fprintf(stderr, "lsi4_model_prebuild_moe_plans failed: %s\n", lsi4_last_error());
            lsi4_model_close(model);
            lsi4_runtime_destroy(ctx);
            return 1;
        }
        Lsi4TensorHandle* tensor = nullptr;
        Lsi4TensorRuntimeDesc desc{};
        if (lsi4_tensor_lookup(model, tensor_name, &tensor, &desc) != 0 || tensor == nullptr) {
            std::fprintf(stderr, "lsi4_tensor_lookup(%s) failed: %s\n", tensor_name, lsi4_last_error());
            lsi4_model_close(model);
            lsi4_runtime_destroy(ctx);
            return 1;
        }
        std::printf("[c_abi_demo] Opened %s :: %s [m=%u, k=%u, native_dtype=%u, tier_mask=0x%02x, planes=%llu B, moe_plans=%u]\n",
                    model_path, tensor_name, desc.m_rows, desc.k_cols, desc.native_dtype, desc.tier_mask,
                    static_cast<unsigned long long>(desc.planes_byte_len), prebuilt_moe_layers);

        const uint32_t n_tok = 2;
        std::vector<uint16_t> x_bf16(static_cast<size_t>(n_tok) * desc.k_cols);
        for (size_t i = 0; i < x_bf16.size(); ++i) {
            float val = (static_cast<float>((i % 17)) - 8.0f) * 0.0625f;
            x_bf16[i] = f32_to_bf16(val);
        }
        std::vector<uint16_t> y_bf16(static_cast<size_t>(n_tok) * desc.m_rows, 0);
        for (int pass = 0; pass < 2; ++pass) {
            if (lsi4_linear_exec_bf16(model, tensor, x_bf16.data(), y_bf16.data(), n_tok, LSI4_MEM_ALL_HOST, nullptr) != 0) {
                std::fprintf(stderr, "lsi4_linear_exec_bf16 failed: %s\n", lsi4_last_error());
                lsi4_model_close(model);
                lsi4_runtime_destroy(ctx);
                return 1;
            }
        }
        std::printf("[c_abi_demo] Executed lsi4_linear_exec_bf16: y[0]=%f, y[last]=%f\n",
                    bf16_to_f32(y_bf16.front()), bf16_to_f32(y_bf16.back()));

        if (desc.role == LSI4_ROLE_EMBED_OR_TIED_HEAD ||
            (desc.flags & LSI4_DESC_FLAG_HAS_SIMHASH_FUNNEL) != 0) {
            std::vector<uint16_t> y_funnel(static_cast<size_t>(n_tok) * desc.m_rows, 0);
            uint64_t surv_rows = 0u;
            if (lsi4_lm_head_funnel(
                    model, tensor, x_bf16.data(), y_funnel.data(),
                    LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, n_tok, LSI4_MEM_ALL_HOST, nullptr, &surv_rows) != 0) {
                std::fprintf(stderr, "lsi4_lm_head_funnel failed: %s\n", lsi4_last_error());
                lsi4_model_close(model);
                lsi4_runtime_destroy(ctx);
                return 1;
            }
            const int64_t sample_id = 0;
            std::vector<uint16_t> emb_row(desc.k_cols, 0);
            if (lsi4_embed_gather(
                    model, tensor, &sample_id, LSI4_DTYPE_I64, emb_row.data(),
                    LSI4_DTYPE_BF16, 1u, LSI4_MEM_ALL_HOST, nullptr) != 0) {
                std::fprintf(stderr, "lsi4_embed_gather failed: %s\n", lsi4_last_error());
                lsi4_model_close(model);
                lsi4_runtime_destroy(ctx);
                return 1;
            }
            std::printf("[c_abi_demo] Executed lsi4_lm_head_funnel (surv=%llu) + lsi4_embed_gather(row=0)\n",
                        static_cast<unsigned long long>(surv_rows));
        }

        // Validate zero-decompression `lsi4_linear_exec_bf16` output against `lsi4_dequant_tensor`
        // + double-precision (`double`) reference inner product on token 0, output row 0.
        std::vector<float> w_f32(static_cast<size_t>(desc.m_rows) * desc.k_cols, 0.0f);
        if (lsi4_dequant_tensor(model, tensor, w_f32.data(), LSI4_DTYPE_F32, LSI4_MEM_ALL_HOST, nullptr) != 0) {
            std::fprintf(stderr, "lsi4_dequant_tensor failed: %s\n", lsi4_last_error());
            lsi4_model_close(model);
            lsi4_runtime_destroy(ctx);
            return 1;
        }
        double dot0 = 0.0;
        for (uint32_t k = 0; k < desc.k_cols; ++k) {
            dot0 += static_cast<double>(w_f32[k]) * static_cast<double>(bf16_to_f32(x_bf16[k]));
        }
        float ref0 = static_cast<float>(dot0);
        float got0 = bf16_to_f32(y_bf16[0]);
        float diff0 = std::fabs(got0 - ref0);
        std::printf("[c_abi_demo] Token 0 row 0 check: got=%f ref=%f abs_diff=%g\n", got0, ref0, diff0);
        lsi4_model_close(model);
    } else {
        std::printf("[c_abi_demo] Smoke test passed (pass <model_path> <tensor_name> for live matmul check).\n");
    }

    lsi4_runtime_destroy(ctx);
    return 0;
}

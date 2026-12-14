// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Integration tests for C application binary interface descriptor layout, `--disable-*` flag parsing,
//! and end-to-end `bitlock` / `lsi4` command-line subcommand execution (`quantize-model`, `verify`,
//! `emit-configs`, and `bitlock.yaml` configuration overrides).
//!
//! Used by: Cargo integration test target `cli_and_abi_integration`.
//! Calls: `common::{EphemeralTestDir, assert_tensor_runtime_desc_abi_64b, f32_to_bf16_bits, write_safetensors_borrowed}`,
//! `lsi4::common::disable_flags::*`, and compiled `bitlock` / `lsi4` CLI binaries.

mod common;

use common::{
    assert_tensor_runtime_desc_abi_64b, f32_to_bf16_bits, write_safetensors_borrowed,
    EphemeralTestDir,
};
use lsi4::common::disable_flags::{
    disabled_dtypes_names, parse_disabled_dtypes_csv, parse_disabled_dtypes_flags, DISABLE_BF16,
    DISABLE_DENSE_INT4, DISABLE_F64, DISABLE_FP16, DISABLE_FP32, DISABLE_FP4, DISABLE_FP8,
    DISABLE_INT4, DISABLE_INT8, DISABLE_SPARSE_INT4,
};

/// Verify the exact 64-byte size, 8-byte alignment, `"LSI3"` magic, and 20 field byte offsets of `TensorRuntimeDesc`.
///
/// Used by: `cargo test --test cli_and_abi_integration`.
/// Calls: `common::assert_tensor_runtime_desc_abi_64b`.
#[test]
fn test_tensor_runtime_desc_abi_layout_64b() {
    assert_tensor_runtime_desc_abi_64b();
}

/// Verify individual and decoupled `--disable-*` / `LSI4_DISABLE_DTYPES` bitmask flags (`sparse-int4` != `dense-int4`,
/// `sparse-int4 | dense-int4 == int4`) across all 10 supported disable tokens.
///
/// Used by: `cargo test --test cli_and_abi_integration`.
/// Calls: `parse_disabled_dtypes_csv`, `parse_disabled_dtypes_flags`, `disabled_dtypes_names`.
#[test]
fn test_disabled_dtypes_individual_and_decoupled_flags() {
    assert_eq!(parse_disabled_dtypes_csv("fp4").unwrap(), DISABLE_FP4);
    assert_eq!(parse_disabled_dtypes_csv("int4").unwrap(), DISABLE_INT4);
    assert_eq!(
        parse_disabled_dtypes_csv("sparse-int4").unwrap(),
        DISABLE_SPARSE_INT4
    );
    assert_eq!(
        parse_disabled_dtypes_csv("dense-int4").unwrap(),
        DISABLE_DENSE_INT4
    );
    assert_ne!(DISABLE_SPARSE_INT4, DISABLE_DENSE_INT4);
    assert_eq!(DISABLE_SPARSE_INT4 | DISABLE_DENSE_INT4, DISABLE_INT4);
    assert_eq!(parse_disabled_dtypes_csv("fp8").unwrap(), DISABLE_FP8);
    assert_eq!(parse_disabled_dtypes_csv("int8").unwrap(), DISABLE_INT8);
    assert_eq!(parse_disabled_dtypes_csv("bf16").unwrap(), DISABLE_BF16);
    assert_eq!(parse_disabled_dtypes_csv("fp16").unwrap(), DISABLE_FP16);
    assert_eq!(parse_disabled_dtypes_csv("fp32").unwrap(), DISABLE_FP32);
    assert_eq!(parse_disabled_dtypes_csv("f64").unwrap(), DISABLE_F64);

    let all_ind = [
        ("fp4", true),
        ("int4", false),
        ("sparse-int4", true),
        ("dense-int4", false),
        ("fp8", true),
        ("int8", false),
        ("bf16", true),
        ("fp16", false),
        ("fp32", true),
        ("f64", false),
    ];
    let prev = std::env::var("LSI4_DISABLE_DTYPES").ok();
    std::env::set_var("LSI4_DISABLE_DTYPES", "f64");
    let mask = parse_disabled_dtypes_flags(Some("int8"), &all_ind).unwrap();
    if let Some(p) = prev {
        std::env::set_var("LSI4_DISABLE_DTYPES", p);
    } else {
        std::env::remove_var("LSI4_DISABLE_DTYPES");
    }
    assert_eq!(
        mask,
        DISABLE_FP4
            | DISABLE_SPARSE_INT4
            | DISABLE_FP8
            | DISABLE_INT8
            | DISABLE_BF16
            | DISABLE_FP32
            | DISABLE_F64
    );
    let names = disabled_dtypes_names(mask);
    assert!(names.contains(&"fp4".to_string()));
    assert!(names.contains(&"sparse-int4".to_string()));
    assert!(!names.contains(&"dense-int4".to_string()));
    assert!(names.contains(&"f64".to_string()));
}

/// Verify `lsi4 emit-configs` generates isolated `transformers serve`, OpenCode (`XDG_CONFIG_HOME`),
/// and Lemonade launch scripts honoring `--mem-max`, `--vram-max`, and persisted `disabled_dtypes`.
///
/// Used by: `cargo test --test cli_and_abi_integration`.
/// Calls: `EphemeralTestDir::new`, `std::process::Command` (`lsi4 emit-configs`).
#[test]
fn test_emit_configs_creates_isolated_runtime_artifacts() {
    let exe = env!("CARGO_BIN_EXE_lsi4");
    let eph = EphemeralTestDir::new("cli_emit");
    let model_dir = eph.path.join("dummy_model__lsi4");
    let out_dir = eph.path.join("runtime_configs");
    std::fs::create_dir_all(&model_dir).unwrap();
    std::fs::write(
        model_dir.join("config.json"),
        serde_json::json!({
            "max_position_embeddings": 16384,
            "quantization_config": {
                "quant_method": "lsi4",
                "disabled_dtypes": ["fp4", "sparse-int4"]
            }
        })
        .to_string(),
    )
    .unwrap();

    let out = std::process::Command::new(exe)
        .args([
            "emit-configs",
            "--model",
            model_dir.to_str().unwrap(),
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--model-id",
            "test-lsi4-model",
            "--port",
            "8097",
            "--lemonade-port",
            "13307",
            "--mem-max",
            "512M",
            "--vram-max",
            "4G",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "emit-configs failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let serve_sh =
        std::fs::read_to_string(out_dir.join("run_transformers_lsi4_serve.sh")).unwrap();
    assert!(serve_sh.contains("LSI4_MAX_MEMORY=\"${LSI4_MAX_MEMORY:-512M}\""));
    assert!(serve_sh.contains("LSI4_MEM_MAX=\"${LSI4_MEM_MAX:-$LSI4_MAX_MEMORY}\""));
    assert!(serve_sh.contains("LSI4_VRAM_MAX=\"${LSI4_VRAM_MAX:-4G}\""));
    assert!(serve_sh.contains("LSI4_DISABLE_DTYPES=\"fp4,sparse-int4\""));
    assert!(serve_sh.contains("python_autoload"));

    let opencode_sh = std::fs::read_to_string(out_dir.join("run_opencode_lsi4.sh")).unwrap();
    assert!(opencode_sh.contains("XDG_CONFIG_HOME="));
    assert!(!opencode_sh.contains("~/.config"));

    let opencode_cfg: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out_dir.join("xdg/opencode/opencode.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(opencode_cfg["model"], "lsi4/test-lsi4-model");
    assert_eq!(opencode_cfg["permission"]["external_directory"], "allow");
    assert_eq!(
        opencode_cfg["provider"]["lsi4"]["options"]["baseURL"],
        "http://127.0.0.1:8097/v1"
    );
    assert_eq!(
        opencode_cfg["provider"]["lsi4"]["models"]["test-lsi4-model"]["tool_call"],
        true
    );

    let lem_sh = std::fs::read_to_string(out_dir.join("run_lemonade_lsi4.sh")).unwrap();
    assert!(lem_sh.contains("lemond --no-broadcast --host"));
    assert!(lem_sh.contains("13307"));
    assert!(lem_sh.contains("LEMONADE_LSI4_API_KEY"));
}

/// Verify end-to-end `lsi4 quantize-model` and `lsi4 verify --with-inspect` CLI subcommands with
/// `--disable-fp4 --disable-sparse-int4` recorded in `config.json`.
///
/// Used by: `cargo test --test cli_and_abi_integration`.
/// Calls: `EphemeralTestDir::new`, `f32_to_bf16_bits`, `write_safetensors_borrowed`, `std::process::Command`.
#[test]
fn test_quantize_model_verify_inspect_with_disable_flags() {
    let exe = env!("CARGO_BIN_EXE_lsi4");
    let eph = EphemeralTestDir::new("cli_quantize");
    let in_dir = eph.path.join("in_model");
    let out_dir = eph.path.join("out_model");
    std::fs::create_dir_all(&in_dir).unwrap();
    std::fs::write(
        in_dir.join("config.json"),
        "{\"architectures\":[\"Qwen3ForCausalLM\"],\"hidden_size\":256}\n",
    )
    .unwrap();

    let m = 128usize;
    let k = 256usize;
    let mut raw = Vec::with_capacity(m * k * 2);
    for idx in 0..(m * k) {
        let val = ((idx % 19) as f32 - 9.0) * 0.0625f32;
        raw.extend_from_slice(&f32_to_bf16_bits(val).to_le_bytes());
    }
    write_safetensors_borrowed(
        &in_dir.join("model.safetensors"),
        None,
        &[("model.layers.0.proj.weight", "BF16", vec![m, k], &raw)],
    );

    let q_out = std::process::Command::new(exe)
        .args([
            "quantize-model",
            "--input",
            in_dir.to_str().unwrap(),
            "--output",
            out_dir.to_str().unwrap(),
            "--format",
            "safetensors",
            "--accuracy-mode",
            "bh7",
            "--disable-fp4",
            "--disable-sparse-int4",
            "--max-memory",
            "512M",
        ])
        .output()
        .unwrap();
    assert!(
        q_out.status.success(),
        "quantize-model failed: {}",
        String::from_utf8_lossy(&q_out.stderr)
    );

    let cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out_dir.join("config.json")).unwrap())
            .unwrap();
    assert_eq!(cfg["quantization_config"]["quant_method"], "lsi4");
    assert_eq!(
        cfg["quantization_config"]["disabled_dtypes_mask"].as_u64(),
        Some((DISABLE_FP4 | DISABLE_SPARSE_INT4) as u64)
    );

    let v_out = std::process::Command::new(exe)
        .args([
            "verify",
            "--input",
            out_dir.to_str().unwrap(),
            "--original",
            in_dir.to_str().unwrap(),
            "--with-inspect",
        ])
        .output()
        .unwrap();
    assert!(
        v_out.status.success(),
        "verify failed: {}",
        String::from_utf8_lossy(&v_out.stderr)
    );
}

/// Verify bare `bitlock --config bitlock.yaml` execution, CLI flag override precedence (`--max-memory 512M`
/// overriding `256M` and `--disable-bf16` ORing onto YAML `disable.fp4`), and `bitlock verify --config`.
///
/// Used by: `cargo test --test cli_and_abi_integration`.
/// Calls: `EphemeralTestDir::new`, `f32_to_bf16_bits`, `write_safetensors_borrowed`, `std::process::Command`.
#[test]
fn test_bitlock_yaml_config_and_cli_overrides() {
    let exe = env!("CARGO_BIN_EXE_bitlock");
    let eph = EphemeralTestDir::new("bitlock_yaml");
    let in_dir = eph.path.join("in_model");
    let out_dir = eph.path.join("out_model");
    let yaml_path = eph.path.join("bitlock.yaml");
    let report_path = eph.path.join("report.json");
    std::fs::create_dir_all(&in_dir).unwrap();
    std::fs::write(
        in_dir.join("config.json"),
        "{\"architectures\":[\"Qwen3ForCausalLM\"],\"hidden_size\":256}\n",
    )
    .unwrap();

    let m = 128usize;
    let k = 256usize;
    let mut raw = Vec::with_capacity(m * k * 2);
    for idx in 0..(m * k) {
        let val = ((idx % 17) as f32 - 8.0) * 0.0625f32;
        raw.extend_from_slice(&f32_to_bf16_bits(val).to_le_bytes());
    }
    write_safetensors_borrowed(
        &in_dir.join("model.safetensors"),
        None,
        &[("model.layers.0.proj.weight", "BF16", vec![m, k], &raw)],
    );

    let yaml_text = format!(
        "input: \"{}\"\noutput: \"{}\"\nmax_memory: \"256M\"\nmode: compact\nformat: safetensors\ndisable:\n  fp4: true\n  fp8: false\n",
        in_dir.display(),
        out_dir.display()
    );
    std::fs::write(&yaml_path, &yaml_text).unwrap();

    let q_out = std::process::Command::new(exe)
        .args([
            "--config",
            yaml_path.to_str().unwrap(),
            "--max-memory",
            "512M",
            "--disable-bf16",
            "--report-out",
            report_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        q_out.status.success(),
        "bitlock --config failed: {}",
        String::from_utf8_lossy(&q_out.stderr)
    );

    let rep: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&report_path).unwrap()).unwrap();
    assert_eq!(rep["mem_max"], "512M");
    let cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out_dir.join("config.json")).unwrap())
            .unwrap();
    assert_eq!(
        cfg["quantization_config"]["disabled_dtypes_mask"].as_u64(),
        Some((DISABLE_FP4 | DISABLE_BF16) as u64)
    );

    let v_out = std::process::Command::new(exe)
        .args(["verify", "--config", yaml_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        v_out.status.success(),
        "bitlock verify --config failed: {}",
        String::from_utf8_lossy(&v_out.stderr)
    );
}

/// Verify Phase 3B.1 architecture-aware default `DISABLE_FP4` policy (`gfx1200`/`gfx1201`/`gfx942`/`cpu`/`vulkan`/`None`
/// defaulting to `DISABLE_FP4 = 1`, while `gfx950`/`gfx1250`/`gfx1251`/`sm_100`/`sm_120` default to `0`)
/// and explicit `--fp4=true` / `--enable-fp4` / `enable.fp4: true` overrides across CLI and `bitlock.yaml`.
#[test]
fn test_phase3b1_arch_default_disable_fp4_and_cli_yaml_overrides() {
    use lsi4::common::disable_flags::{default_disabled_mask_for_arch, resolve_disabled_mask_for_arch};
    use lsi4::common::hardware_specs::arch_has_native_fp4_tensor_cores;

    for non_fp4 in [None, Some("gfx1200"), Some("gfx1201"), Some("gfx942"), Some("cpu"), Some("vulkan")] {
        assert!(!arch_has_native_fp4_tensor_cores(non_fp4));
        assert_eq!(default_disabled_mask_for_arch(non_fp4), DISABLE_FP4);
        assert_eq!(
            resolve_disabled_mask_for_arch(non_fp4, 0, 0, 0, 0, 0, DISABLE_FP4),
            0
        );
    }
    for native_fp4 in ["gfx950", "gfx1250", "gfx1251", "sm_100", "sm_120"] {
        assert!(arch_has_native_fp4_tensor_cores(Some(native_fp4)));
        assert_eq!(default_disabled_mask_for_arch(Some(native_fp4)), 0);
        assert_eq!(
            resolve_disabled_mask_for_arch(Some(native_fp4), 0, 0, 0, 0, DISABLE_FP4, 0),
            DISABLE_FP4
        );
    }

    let exe = env!("CARGO_BIN_EXE_bitlock");
    let eph = EphemeralTestDir::new("cli_fp4_default_policy");
    let in_dir = eph.path.join("in_model");
    std::fs::create_dir_all(&in_dir).unwrap();
    std::fs::write(
        in_dir.join("config.json"),
        "{\"architectures\":[\"Qwen3ForCausalLM\"],\"hidden_size\":128}\n",
    )
    .unwrap();
    let raw = vec![0u8; 32 * 128 * 2];
    write_safetensors_borrowed(
        &in_dir.join("model.safetensors"),
        None,
        &[("model.layers.0.proj.weight", "BF16", vec![32, 128], &raw)],
    );

    let run_quantize_mask = |extra_args: &[&str], tag: &str| -> u64 {
        let out_dir = eph.path.join(tag);
        let mut cmd = std::process::Command::new(exe);
        cmd.env_remove("LSI4_DISABLE_DTYPES")
            .env_remove("BITLOCK_DISABLE_DTYPES")
            .env_remove("LSI4_ENABLE_DTYPES")
            .env_remove("BITLOCK_ENABLE_DTYPES")
            .env_remove("BITLOCK_TARGET_ARCH")
            .env_remove("LSI4_TARGET_ARCH")
            .args([
                "quantize-model",
                "--input",
                in_dir.to_str().unwrap(),
                "--output",
                out_dir.to_str().unwrap(),
                "--format",
                "safetensors",
                "--accuracy-mode",
                "bh7",
                "--max-memory",
                "256M",
            ])
            .args(extra_args);
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "bitlock {} failed: {}",
            tag,
            String::from_utf8_lossy(&out.stderr)
        );
        let cfg: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(out_dir.join("config.json")).unwrap())
                .unwrap();
        cfg["quantization_config"]["disabled_dtypes_mask"]
            .as_u64()
            .unwrap()
    };

    // 1) `--target-arch gfx1201` defaults to `DISABLE_FP4`.
    assert_eq!(
        run_quantize_mask(&["--target-arch", "gfx1201"], "out_gfx1201_default"),
        DISABLE_FP4 as u64
    );
    // 2) `--target-arch gfx1201 --fp4=true` overrides default to `0`.
    assert_eq!(
        run_quantize_mask(&["--target-arch", "gfx1201", "--fp4=true"], "out_gfx1201_fp4_true"),
        0
    );
    // 3) `enable.fp4: true` in `bitlock.yaml` overrides `gfx1201` default to `0`.
    let yaml_enable = eph.path.join("enable_fp4.yaml");
    std::fs::write(
        &yaml_enable,
        "target_arch: \"gfx1201\"\nenable:\n  fp4: true\ndisable:\n  fp4: false\n",
    )
    .unwrap();
    assert_eq!(
        run_quantize_mask(&["--config", yaml_enable.to_str().unwrap()], "out_yaml_enable_fp4"),
        0
    );
    // 4) `--target-arch gfx950` defaults to `0`, and `--fp4=false` sets `DISABLE_FP4`.
    assert_eq!(
        run_quantize_mask(&["--target-arch", "gfx950"], "out_gfx950_default"),
        0
    );
    assert_eq!(
        run_quantize_mask(&["--target-arch", "gfx950", "--fp4=false"], "out_gfx950_fp4_false"),
        DISABLE_FP4 as u64
    );
}

/// Verify Phase 3D.2 C-ABI fixed-size struct layouts (`64`/`32`/`96`/`56`/`40`/`120` bytes),
/// C++17 header `static_assert` and function-pointer signature parity in `include/lsi4_runtime.h`,
/// and end-to-end CPU + live AMD HIP GPU zero-sync execution across `lsi4_exec_moe_experts`,
/// `lsi4_moe_grouped_plan_*`, `lsi4_moe_experts_plan_*`, `lsi4_model_prebuild_moe_plans`,
/// and `lsi4_model_exec_moe_layer`.
#[test]
fn test_phase3d2_c_abi_moe_structs_plans_and_model_layer_zero_sync() {
    use common::{
        assert_runtime_opts_and_aux_abi, decode_bytes_to_f64_vec, encode_f32_to_bytes, gpu_is_idle,
        GPU_TEST_MUTEX,
    };
    use lsi4::cpu_matmul::check_bh_new_7;
    use lsi4::runtime::{
        lsi4_exec_moe_experts, lsi4_model_close, lsi4_model_exec_moe_layer, lsi4_model_open,
        lsi4_model_prebuild_moe_plans, lsi4_moe_experts_plan_create_per_expert,
        lsi4_moe_experts_plan_create_stacked, lsi4_moe_experts_plan_exec,
        lsi4_moe_experts_plan_free, lsi4_moe_grouped_exec, lsi4_moe_grouped_plan_create,
        lsi4_moe_grouped_plan_exec, lsi4_moe_grouped_plan_free, lsi4_runtime_create,
        lsi4_runtime_destroy, lsi4_runtime_get_telemetry, lsi4_runtime_reset_telemetry,
        lsi4_tensor_lookup, Lsi4MoeExpertTripletC, Lsi4MoeProjInputC, Lsi4Runtime,
        Lsi4RuntimeOpts, Lsi4RuntimeTelemetry, LSI4_BACKEND_CPU, LSI4_BACKEND_HIP,
        LSI4_DTYPE_BF16, LSI4_MEM_ALL_HIP_DEVICE, LSI4_MEM_ALL_HOST, LSI4_MEM_HIP_DATA_HOST_DESC,
        LSI4_MOE_EXPERT_TRIPLET_SIZE, LSI4_MOE_PROJ_INPUT_SIZE,
    };
    use lsi4::codec::{
        encode_bitlock_v3, AccuracyMode, DtypeCode, BitLockV3EncodeSpec, TensorRole, TensorRuntimeDesc,
    };
    use std::ffi::{c_void, CString};
    use std::mem::{align_of, offset_of, size_of};
    use std::path::PathBuf;

    // 1. Rust C-ABI struct sizes, alignments, and byte offsets.
    assert_tensor_runtime_desc_abi_64b();
    assert_runtime_opts_and_aux_abi();
    assert_eq!(size_of::<Lsi4RuntimeTelemetry>(), 56);
    assert_eq!(offset_of!(Lsi4RuntimeTelemetry, stream_sync_calls), 48);
    assert_eq!(size_of::<Lsi4MoeProjInputC>(), 40);
    assert_eq!(align_of::<Lsi4MoeProjInputC>(), 8);
    assert_eq!(LSI4_MOE_PROJ_INPUT_SIZE, 40);
    assert_eq!(offset_of!(Lsi4MoeProjInputC, desc), 0);
    assert_eq!(offset_of!(Lsi4MoeProjInputC, planes_ptr), 8);
    assert_eq!(offset_of!(Lsi4MoeProjInputC, planes_len), 16);
    assert_eq!(offset_of!(Lsi4MoeProjInputC, aux_opt), 24);
    assert_eq!(offset_of!(Lsi4MoeProjInputC, mem_flags), 32);
    assert_eq!(offset_of!(Lsi4MoeProjInputC, reserved), 36);
    assert_eq!(size_of::<Lsi4MoeExpertTripletC>(), 120);
    assert_eq!(align_of::<Lsi4MoeExpertTripletC>(), 8);
    assert_eq!(LSI4_MOE_EXPERT_TRIPLET_SIZE, 120);
    assert_eq!(offset_of!(Lsi4MoeExpertTripletC, gate), 0);
    assert_eq!(offset_of!(Lsi4MoeExpertTripletC, up), 40);
    assert_eq!(offset_of!(Lsi4MoeExpertTripletC, down), 80);

    // 2. C++17 `include/lsi4_runtime.h` compile-time layout and exact signature verification.
    let eph = EphemeralTestDir::new("abi_moe_3d2");
    let cpp_path = eph.path.join("moe_abi_sig_check.cpp");
    let obj_path = eph.path.join("moe_abi_sig_check.o");
    let hdr_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../include");
    let cpp_src = r#"
#include "lsi4_runtime.h"
#include <cstddef>
#include <cstdint>
#include <type_traits>

static_assert(sizeof(Lsi4TensorRuntimeDesc) == 64, "desc 64B");
static_assert(sizeof(Lsi4RuntimeOpts) == 32, "opts 32B");
static_assert(sizeof(Lsi4AuxTensors) == 96, "aux 96B");
static_assert(sizeof(Lsi4RuntimeTelemetry) == 56, "telemetry 56B");
static_assert(sizeof(Lsi4MoeProjInputC) == 40, "proj_input 40B");
static_assert(sizeof(Lsi4MoeExpertTripletC) == 120, "triplet 120B");
static_assert(offsetof(Lsi4MoeProjInputC, desc) == 0, "desc +0");
static_assert(offsetof(Lsi4MoeProjInputC, planes_ptr) == 8, "planes_ptr +8");
static_assert(offsetof(Lsi4MoeProjInputC, planes_len) == 16, "planes_len +16");
static_assert(offsetof(Lsi4MoeProjInputC, aux_opt) == 24, "aux_opt +24");
static_assert(offsetof(Lsi4MoeProjInputC, mem_flags) == 32, "mem_flags +32");
static_assert(offsetof(Lsi4MoeProjInputC, reserved) == 36, "reserved +36");
static_assert(offsetof(Lsi4MoeExpertTripletC, gate) == 0, "gate +0");
static_assert(offsetof(Lsi4MoeExpertTripletC, up) == 40, "up +40");
static_assert(offsetof(Lsi4MoeExpertTripletC, down) == 80, "down +80");

static_assert(std::is_same_v<
    decltype(&lsi4_exec_moe_experts),
    int32_t (*)(Lsi4RuntimeCtx*, const Lsi4MoeExpertTripletC*, uint32_t,
                const void*, const void*, const void*, void*,
                uint8_t, uint8_t, uint32_t, uint32_t, uint32_t, void*)>);
static_assert(std::is_same_v<
    decltype(&lsi4_moe_grouped_plan_create),
    Lsi4MoeGroupedPlan* (*)(Lsi4RuntimeCtx*, const Lsi4TensorRuntimeDesc*,
                            const void*, size_t, const Lsi4AuxTensors*, uint32_t)>);
static_assert(std::is_same_v<
    decltype(&lsi4_moe_grouped_plan_exec),
    int32_t (*)(Lsi4RuntimeCtx*, const Lsi4MoeGroupedPlan*,
                const void*, const void*, const void*, void*,
                uint8_t, uint8_t, uint32_t, uint32_t, uint32_t, void*)>);
static_assert(std::is_same_v<
    decltype(&lsi4_moe_grouped_plan_free),
    void (*)(Lsi4MoeGroupedPlan*)>);
static_assert(std::is_same_v<
    decltype(&lsi4_moe_experts_plan_create_stacked),
    Lsi4MoeExpertsPlan* (*)(Lsi4RuntimeCtx*, const Lsi4MoeProjInputC*,
                            const Lsi4MoeProjInputC*, const Lsi4MoeProjInputC*)>);
static_assert(std::is_same_v<
    decltype(&lsi4_moe_experts_plan_create_per_expert),
    Lsi4MoeExpertsPlan* (*)(Lsi4RuntimeCtx*, const Lsi4MoeExpertTripletC*, uint32_t)>);
static_assert(std::is_same_v<
    decltype(&lsi4_moe_experts_plan_exec),
    int32_t (*)(Lsi4RuntimeCtx*, const Lsi4MoeExpertsPlan*,
                const void*, const void*, const void*, void*,
                uint8_t, uint8_t, uint32_t, uint32_t, uint32_t, void*)>);
static_assert(std::is_same_v<
    decltype(&lsi4_moe_experts_plan_free),
    void (*)(Lsi4MoeExpertsPlan*)>);
static_assert(std::is_same_v<
    decltype(&lsi4_model_prebuild_moe_plans),
    int32_t (*)(Lsi4ModelHandle*, uint32_t*)>);
static_assert(std::is_same_v<
    decltype(&lsi4_model_exec_moe_layer),
    int32_t (*)(Lsi4ModelHandle*, const char*, const void*, const void*, const void*,
                void*, uint8_t, uint8_t, uint32_t, uint32_t, uint32_t, void*)>);
"#;
    std::fs::write(&cpp_path, cpp_src).unwrap();
    let cxx_out = std::process::Command::new("/usr/bin/clang++")
        .args([
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-c",
            cpp_path.to_str().unwrap(),
            "-I",
            hdr_dir.to_str().unwrap(),
            "-o",
            obj_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        cxx_out.status.success(),
        "C++17 header signature check failed: {}",
        String::from_utf8_lossy(&cxx_out.stderr)
    );

    // 3. Build compressed BF16 stacked and per-expert MoE fixtures.
    let e = 4usize;
    let inter = 64usize;
    let hid = 64usize;
    let n_tok = 6usize;
    let top_k = 2usize;

    let gen_bf16 = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let vals: Vec<f32> = (0..(rows * cols))
            .map(|i| {
                let sgn = if ((i * 7 + seed) % 3) == 0 { -1.0f32 } else { 1.0f32 };
                let oct = ((i * 5 + seed) % 4) as i32;
                let frac = 1.0f32 + (((i * 29 + seed * 11) & 0x7F) as f32) / 128.0f32;
                sgn * frac * (2.0f32).powi(-3 - oct)
            })
            .collect();
        encode_f32_to_bytes(&vals, LSI4_DTYPE_BF16)
    };

    let raw_g = gen_bf16(e * inter, hid, 13);
    let raw_u = gen_bf16(e * inter, hid, 29);
    let raw_d = gen_bf16(e * hid, inter, 43);

    let enc_stacked = |raw: &[u8], m_per_e: usize, k_cols: usize| {
        let mut enc = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                role: TensorRole::LinearWeight2D,
                native_dtype: DtypeCode::BF16,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: true,
                m_rows: (e * m_per_e) as u32,
                k_cols: k_cols as u32,
                num_experts: 1,
                ..Default::default()
            },
            raw,
        )
        .unwrap();
        enc.desc.m_rows = m_per_e as u32;
        enc.desc.num_experts = e as u32;
        enc
    };

    let enc_g_st = enc_stacked(&raw_g, inter, hid);
    let enc_u_st = enc_stacked(&raw_u, inter, hid);
    let enc_d_st = enc_stacked(&raw_d, hid, inter);

    let mut enc_pe = Vec::with_capacity(e);
    for eid in 0..e {
        let g_slice = &raw_g[eid * inter * hid * 2..(eid + 1) * inter * hid * 2];
        let u_slice = &raw_u[eid * inter * hid * 2..(eid + 1) * inter * hid * 2];
        let d_slice = &raw_d[eid * hid * inter * 2..(eid + 1) * hid * inter * 2];
        let eg = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                role: TensorRole::LinearWeight2D,
                native_dtype: DtypeCode::BF16,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: true,
                m_rows: inter as u32,
                k_cols: hid as u32,
                num_experts: 1,
                ..Default::default()
            },
            g_slice,
        )
        .unwrap();
        let eu = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                role: TensorRole::LinearWeight2D,
                native_dtype: DtypeCode::BF16,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: true,
                m_rows: inter as u32,
                k_cols: hid as u32,
                num_experts: 1,
                ..Default::default()
            },
            u_slice,
        )
        .unwrap();
        let ed = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                role: TensorRole::LinearWeight2D,
                native_dtype: DtypeCode::BF16,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: true,
                m_rows: hid as u32,
                k_cols: inter as u32,
                num_experts: 1,
                ..Default::default()
            },
            d_slice,
        )
        .unwrap();
        enc_pe.push((eg, eu, ed));
    }

    let x_bf16 = encode_f32_to_bytes(
        &(0..(n_tok * hid))
            .map(|i| (((i * 11 + 3) as f32) * 0.13).cos() * 0.75)
            .collect::<Vec<f32>>(),
        LSI4_DTYPE_BF16,
    );
    // Token 4 has zero weights (+0.0, -0.0) to verify exact 0x0000 output.
    let eids: [i32; 12] = [3, 0, 1, 2, 2, 2, 0, 3, 1, 0, 3, 1];
    let ews: [f32; 12] = [0.6, 0.4, 0.7, 0.3, 0.45, 0.55, 0.25, 0.75, 0.0, -0.0, 0.8, 0.2];

    // Write a quantized per-expert + stacked grouped `.safetensors` checkpoint for `Lsi4ModelHandle` C-ABI tests.
    let ckpt_dir = eph.path.join("moe_ckpt");
    std::fs::create_dir_all(&ckpt_dir).unwrap();
    let mut st_items: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    for (eid, (eg, eu, ed)) in enc_pe.iter().enumerate() {
        for (pname, enc) in [("gate_proj", eg), ("up_proj", eu), ("down_proj", ed)] {
            let pfx = format!("model.layers.0.mlp.experts.{}.{}", eid, pname);
            st_items.push((
                format!("{}.lsi4_desc", pfx),
                "U8",
                vec![64],
                enc.desc.to_bytes().to_vec(),
            ));
            st_items.push((
                format!("{}.lsi4_planes", pfx),
                "U8",
                vec![enc.payload.len()],
                enc.payload.clone(),
            ));
        }
    }
    st_items.push((
        "model.layers.0.grouped_gate.lsi4_desc".to_string(),
        "U8",
        vec![64],
        enc_g_st.desc.to_bytes().to_vec(),
    ));
    st_items.push((
        "model.layers.0.grouped_gate.lsi4_planes".to_string(),
        "U8",
        vec![enc_g_st.payload.len()],
        enc_g_st.payload.clone(),
    ));
    let borrowed: Vec<(&str, &str, Vec<usize>, &[u8])> = st_items
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.as_slice()))
        .collect();
    write_safetensors_borrowed(&ckpt_dir.join("model.safetensors"), None, &borrowed);

    // 4. Execute CPU C-ABI MoE plans, one-shot `lsi4_exec_moe_experts`, and `Lsi4ModelHandle` layer calls.
    let mut y_cpu_grp = vec![0xFFu8; n_tok * inter * 2];
    let mut y_cpu_swiglu = vec![0xFFu8; n_tok * hid * 2];
    unsafe {
        let cpu_opts = Lsi4RuntimeOpts {
            backend_pref: LSI4_BACKEND_CPU,
            ..Default::default()
        };
        let mut cpu_ctx: *mut Lsi4Runtime = std::ptr::null_mut();
        assert_eq!(lsi4_runtime_create(&cpu_opts, &mut cpu_ctx), 0);

        let st_triplet = Lsi4MoeExpertTripletC {
            gate: Lsi4MoeProjInputC {
                desc: &enc_g_st.desc,
                planes_ptr: enc_g_st.payload.as_ptr() as *const c_void,
                planes_len: enc_g_st.payload.len() as u64,
                aux_opt: std::ptr::null(),
                mem_flags: LSI4_MEM_ALL_HOST,
                reserved: 0,
            },
            up: Lsi4MoeProjInputC {
                desc: &enc_u_st.desc,
                planes_ptr: enc_u_st.payload.as_ptr() as *const c_void,
                planes_len: enc_u_st.payload.len() as u64,
                aux_opt: std::ptr::null(),
                mem_flags: LSI4_MEM_ALL_HOST,
                reserved: 0,
            },
            down: Lsi4MoeProjInputC {
                desc: &enc_d_st.desc,
                planes_ptr: enc_d_st.payload.as_ptr() as *const c_void,
                planes_len: enc_d_st.payload.len() as u64,
                aux_opt: std::ptr::null(),
                mem_flags: LSI4_MEM_ALL_HOST,
                reserved: 0,
            },
        };
        let pe_triplets: Vec<Lsi4MoeExpertTripletC> = enc_pe
            .iter()
            .map(|(eg, eu, ed)| Lsi4MoeExpertTripletC {
                gate: Lsi4MoeProjInputC {
                    desc: &eg.desc,
                    planes_ptr: eg.payload.as_ptr() as *const c_void,
                    planes_len: eg.payload.len() as u64,
                    aux_opt: std::ptr::null(),
                    mem_flags: LSI4_MEM_ALL_HOST,
                    reserved: 0,
                },
                up: Lsi4MoeProjInputC {
                    desc: &eu.desc,
                    planes_ptr: eu.payload.as_ptr() as *const c_void,
                    planes_len: eu.payload.len() as u64,
                    aux_opt: std::ptr::null(),
                    mem_flags: LSI4_MEM_ALL_HOST,
                    reserved: 0,
                },
                down: Lsi4MoeProjInputC {
                    desc: &ed.desc,
                    planes_ptr: ed.payload.as_ptr() as *const c_void,
                    planes_len: ed.payload.len() as u64,
                    aux_opt: std::ptr::null(),
                    mem_flags: LSI4_MEM_ALL_HOST,
                    reserved: 0,
                },
            })
            .collect();

        let gplan = lsi4_moe_grouped_plan_create(
            cpu_ctx,
            &enc_g_st.desc,
            enc_g_st.payload.as_ptr() as *const c_void,
            enc_g_st.payload.len(),
            std::ptr::null(),
            LSI4_MEM_ALL_HOST,
        );
        let eplan_st = lsi4_moe_experts_plan_create_stacked(
            cpu_ctx,
            &st_triplet.gate,
            &st_triplet.up,
            &st_triplet.down,
        );
        let eplan_pe = lsi4_moe_experts_plan_create_per_expert(
            cpu_ctx,
            pe_triplets.as_ptr(),
            e as u32,
        );
        assert!(!gplan.is_null() && !eplan_st.is_null() && !eplan_pe.is_null());

        assert_eq!(
            lsi4_moe_grouped_plan_exec(
                cpu_ctx,
                gplan,
                x_bf16.as_ptr() as *const c_void,
                eids.as_ptr() as *const c_void,
                ews.as_ptr() as *const c_void,
                y_cpu_grp.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            ),
            0
        );
        assert_eq!(
            lsi4_moe_experts_plan_exec(
                cpu_ctx,
                eplan_st,
                x_bf16.as_ptr() as *const c_void,
                eids.as_ptr() as *const c_void,
                ews.as_ptr() as *const c_void,
                y_cpu_swiglu.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            ),
            0
        );

        let mut y_cpu_pe = vec![0u8; n_tok * hid * 2];
        let mut y_cpu_os = vec![0u8; n_tok * hid * 2];
        assert_eq!(
            lsi4_moe_experts_plan_exec(
                cpu_ctx,
                eplan_pe,
                x_bf16.as_ptr() as *const c_void,
                eids.as_ptr() as *const c_void,
                ews.as_ptr() as *const c_void,
                y_cpu_pe.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            ),
            0
        );
        assert_eq!(
            lsi4_exec_moe_experts(
                cpu_ctx,
                pe_triplets.as_ptr(),
                e as u32,
                x_bf16.as_ptr() as *const c_void,
                eids.as_ptr() as *const c_void,
                ews.as_ptr() as *const c_void,
                y_cpu_os.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            ),
            0
        );
        assert_eq!(y_cpu_swiglu, y_cpu_pe);
        assert_eq!(y_cpu_swiglu, y_cpu_os);
        assert!(y_cpu_swiglu[4 * hid * 2..5 * hid * 2].iter().all(|&b| b == 0));

        lsi4_moe_experts_plan_free(eplan_pe);
        lsi4_moe_experts_plan_free(eplan_st);
        lsi4_moe_grouped_plan_free(gplan);
        lsi4_runtime_destroy(cpu_ctx);

        // Verify `lsi4_model_prebuild_moe_plans`, `lsi4_model_exec_moe_layer`, and `lsi4_moe_grouped_exec` on CPU.
        let c_ckpt = CString::new(ckpt_dir.to_str().unwrap()).unwrap();
        let c_pfx = CString::new("model.layers.0.mlp.experts").unwrap();
        let c_gname = CString::new("model.layers.0.grouped_gate").unwrap();
        let mut mh_cpu = std::ptr::null_mut();
        assert_eq!(lsi4_model_open(c_ckpt.as_ptr(), &cpu_opts, &mut mh_cpu), 0);
        let mut n_plans: u32 = 0;
        assert_eq!(lsi4_model_prebuild_moe_plans(mh_cpu, &mut n_plans), 0);
        assert_eq!(n_plans, 1);
        let mut y_mh = vec![0u8; n_tok * hid * 2];
        assert_eq!(
            lsi4_model_exec_moe_layer(
                mh_cpu,
                c_pfx.as_ptr(),
                x_bf16.as_ptr() as *const c_void,
                eids.as_ptr() as *const c_void,
                ews.as_ptr() as *const c_void,
                y_mh.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            ),
            0
        );
        assert_eq!(y_mh, y_cpu_swiglu);

        let mut th_grp = std::ptr::null_mut();
        let mut grp_desc = TensorRuntimeDesc::default();
        assert_eq!(lsi4_tensor_lookup(mh_cpu, c_gname.as_ptr(), &mut th_grp, &mut grp_desc), 0);
        let mut y_mh_grp = vec![0u8; n_tok * inter * 2];
        assert_eq!(
            lsi4_moe_grouped_exec(
                mh_cpu,
                th_grp,
                x_bf16.as_ptr() as *const c_void,
                eids.as_ptr() as *const c_void,
                ews.as_ptr() as *const c_void,
                y_mh_grp.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            ),
            0
        );
        assert_eq!(y_mh_grp, y_cpu_grp);
        lsi4_model_close(mh_cpu);
    }

    // 5. Live AMD HIP GPU zero-sync execution across all 10 MoE C-ABI entrypoints.
    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|err| err.into_inner());
    if !gpu_is_idle() {
        return;
    }
    unsafe {
        let mut hip_opts = Lsi4RuntimeOpts::default();
        hip_opts.backend_pref = LSI4_BACKEND_HIP;
        hip_opts.flags = 3; // allow_vram_resident | prefer_swmmac
        let mut hip_ctx: *mut Lsi4Runtime = std::ptr::null_mut();
        if lsi4_runtime_create(&hip_opts, &mut hip_ctx) != 0 || hip_ctx.is_null() {
            return;
        }
        let rt_ref = &*hip_ctx;
        if rt_ref.active_backend != LSI4_BACKEND_HIP {
            lsi4_runtime_destroy(hip_ctx);
            return;
        }
        let hip = rt_ref.hip.as_ref().unwrap();
        if !hip.is_rdna4() {
            lsi4_runtime_destroy(hip_ctx);
            return;
        }

        let stream = hip.stream_create_nonblocking().unwrap();
        let d_g = hip.upload_bytes(&enc_g_st.payload).unwrap();
        let d_u = hip.upload_bytes(&enc_u_st.payload).unwrap();
        let d_d = hip.upload_bytes(&enc_d_st.payload).unwrap();
        let d_pe_bufs: Vec<_> = enc_pe
            .iter()
            .map(|(eg, eu, ed)| {
                (
                    hip.upload_bytes(&eg.payload).unwrap(),
                    hip.upload_bytes(&eu.payload).unwrap(),
                    hip.upload_bytes(&ed.payload).unwrap(),
                )
            })
            .collect();
        let d_x = hip.upload_bytes(&x_bf16).unwrap();
        let d_eids = hip.upload_bytes(bytemuck::cast_slice(&eids)).unwrap();
        let d_ew = hip.upload_bytes(bytemuck::cast_slice(&ews)).unwrap();
        let d_y_grp = hip.alloc_bytes(n_tok * inter * 2).unwrap();
        let d_y_st = hip.alloc_bytes(n_tok * hid * 2).unwrap();
        let d_y_pe = hip.alloc_bytes(n_tok * hid * 2).unwrap();
        let d_y_os_st = hip.alloc_bytes(n_tok * hid * 2).unwrap();
        let d_y_os_pe = hip.alloc_bytes(n_tok * hid * 2).unwrap();

        let dev_st_triplet = Lsi4MoeExpertTripletC {
            gate: Lsi4MoeProjInputC {
                desc: &enc_g_st.desc,
                planes_ptr: d_g.as_raw_ptr() as *const c_void,
                planes_len: enc_g_st.payload.len() as u64,
                aux_opt: std::ptr::null(),
                mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                reserved: 0,
            },
            up: Lsi4MoeProjInputC {
                desc: &enc_u_st.desc,
                planes_ptr: d_u.as_raw_ptr() as *const c_void,
                planes_len: enc_u_st.payload.len() as u64,
                aux_opt: std::ptr::null(),
                mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                reserved: 0,
            },
            down: Lsi4MoeProjInputC {
                desc: &enc_d_st.desc,
                planes_ptr: d_d.as_raw_ptr() as *const c_void,
                planes_len: enc_d_st.payload.len() as u64,
                aux_opt: std::ptr::null(),
                mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                reserved: 0,
            },
        };
        let dev_pe_triplets: Vec<Lsi4MoeExpertTripletC> = enc_pe
            .iter()
            .zip(d_pe_bufs.iter())
            .map(|((eg, eu, ed), (dg, du, dd))| Lsi4MoeExpertTripletC {
                gate: Lsi4MoeProjInputC {
                    desc: &eg.desc,
                    planes_ptr: dg.as_raw_ptr() as *const c_void,
                    planes_len: eg.payload.len() as u64,
                    aux_opt: std::ptr::null(),
                    mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                    reserved: 0,
                },
                up: Lsi4MoeProjInputC {
                    desc: &eu.desc,
                    planes_ptr: du.as_raw_ptr() as *const c_void,
                    planes_len: eu.payload.len() as u64,
                    aux_opt: std::ptr::null(),
                    mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                    reserved: 0,
                },
                down: Lsi4MoeProjInputC {
                    desc: &ed.desc,
                    planes_ptr: dd.as_raw_ptr() as *const c_void,
                    planes_len: ed.payload.len() as u64,
                    aux_opt: std::ptr::null(),
                    mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                    reserved: 0,
                },
            })
            .collect();

        let gpu_gplan = lsi4_moe_grouped_plan_create(
            hip_ctx,
            &enc_g_st.desc,
            d_g.as_raw_ptr() as *const c_void,
            enc_g_st.payload.len(),
            std::ptr::null(),
            LSI4_MEM_HIP_DATA_HOST_DESC,
        );
        let gpu_eplan_st = lsi4_moe_experts_plan_create_stacked(
            hip_ctx,
            &dev_st_triplet.gate,
            &dev_st_triplet.up,
            &dev_st_triplet.down,
        );
        let gpu_eplan_pe = lsi4_moe_experts_plan_create_per_expert(
            hip_ctx,
            dev_pe_triplets.as_ptr(),
            e as u32,
        );
        assert!(!gpu_gplan.is_null() && !gpu_eplan_st.is_null() && !gpu_eplan_pe.is_null());

        // Warmup 1 pass, synchronize, reset telemetry, then audit 4 steady-state zero-sync passes.
        for pass in 0..5 {
            assert_eq!(
                lsi4_moe_grouped_plan_exec(
                    hip_ctx,
                    gpu_gplan,
                    d_x.as_raw_ptr() as *const c_void,
                    d_eids.as_raw_ptr() as *const c_void,
                    d_ew.as_raw_ptr() as *const c_void,
                    d_y_grp.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n_tok as u32,
                    top_k as u32,
                    LSI4_MEM_ALL_HIP_DEVICE,
                    stream,
                ),
                0
            );
            assert_eq!(
                lsi4_moe_experts_plan_exec(
                    hip_ctx,
                    gpu_eplan_st,
                    d_x.as_raw_ptr() as *const c_void,
                    d_eids.as_raw_ptr() as *const c_void,
                    d_ew.as_raw_ptr() as *const c_void,
                    d_y_st.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n_tok as u32,
                    top_k as u32,
                    LSI4_MEM_ALL_HIP_DEVICE,
                    stream,
                ),
                0
            );
            assert_eq!(
                lsi4_moe_experts_plan_exec(
                    hip_ctx,
                    gpu_eplan_pe,
                    d_x.as_raw_ptr() as *const c_void,
                    d_eids.as_raw_ptr() as *const c_void,
                    d_ew.as_raw_ptr() as *const c_void,
                    d_y_pe.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n_tok as u32,
                    top_k as u32,
                    LSI4_MEM_ALL_HIP_DEVICE,
                    stream,
                ),
                0
            );
            assert_eq!(
                lsi4_exec_moe_experts(
                    hip_ctx,
                    &dev_st_triplet,
                    1,
                    d_x.as_raw_ptr() as *const c_void,
                    d_eids.as_raw_ptr() as *const c_void,
                    d_ew.as_raw_ptr() as *const c_void,
                    d_y_os_st.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n_tok as u32,
                    top_k as u32,
                    LSI4_MEM_ALL_HIP_DEVICE,
                    stream,
                ),
                0
            );
            assert_eq!(
                lsi4_exec_moe_experts(
                    hip_ctx,
                    dev_pe_triplets.as_ptr(),
                    e as u32,
                    d_x.as_raw_ptr() as *const c_void,
                    d_eids.as_raw_ptr() as *const c_void,
                    d_ew.as_raw_ptr() as *const c_void,
                    d_y_os_pe.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n_tok as u32,
                    top_k as u32,
                    LSI4_MEM_ALL_HIP_DEVICE,
                    stream,
                ),
                0
            );
            if pass == 0 {
                hip.stream_synchronize(stream).unwrap();
                hip.reset_telemetry();
                assert_eq!(lsi4_runtime_reset_telemetry(hip_ctx), 0);
            }
        }

        let mut tel = Lsi4RuntimeTelemetry {
            matrix_core_launches: 0,
            h64_act_quant_launches: 0,
            act_cache_hits: 0,
            embed_gpu_launches: 0,
            hipblaslt_float_launches: 0,
            scratch_unpack_launches: 0,
            stream_sync_calls: 99,
        };
        assert_eq!(lsi4_runtime_get_telemetry(hip_ctx, &mut tel), 0);
        assert_eq!(tel.stream_sync_calls, 0, "expected 0 host syncs on GPU MoE C-ABI calls");
        assert_eq!(hip.d2h_transfer_bytes(), 0);
        assert_eq!(hip.hip_malloc_calls(), 0);
        assert_eq!(hip.pointer_query_calls(), 0);
        assert_eq!(tel.hipblaslt_float_launches, 0);
        assert!(tel.matrix_core_launches >= 4 * 9);

        hip.stream_synchronize(stream).unwrap();
        let mut h_grp = vec![0u8; n_tok * inter * 2];
        let mut h_st = vec![0u8; n_tok * hid * 2];
        let mut h_pe = vec![0u8; n_tok * hid * 2];
        let mut h_os_st = vec![0u8; n_tok * hid * 2];
        let mut h_os_pe = vec![0u8; n_tok * hid * 2];
        d_y_grp.download(&mut h_grp).unwrap();
        d_y_st.download(&mut h_st).unwrap();
        d_y_pe.download(&mut h_pe).unwrap();
        d_y_os_st.download(&mut h_os_st).unwrap();
        d_y_os_pe.download(&mut h_os_pe).unwrap();

        assert_eq!(h_st, h_pe);
        assert_eq!(h_st, h_os_st);
        assert_eq!(h_st, h_os_pe);
        assert!(h_st[4 * hid * 2..5 * hid * 2].iter().all(|&b| b == 0));

        let bh_grp = check_bh_new_7(
            &decode_bytes_to_f64_vec(&h_grp, n_tok * inter, LSI4_DTYPE_BF16),
            &decode_bytes_to_f64_vec(&y_cpu_grp, n_tok * inter, LSI4_DTYPE_BF16),
            LSI4_DTYPE_BF16,
            1.5,
        );
        assert!(bh_grp.passed, "GPU vs CPU grouped MoE C-ABI failed: {:?}", bh_grp);
        let bh_sw = check_bh_new_7(
            &decode_bytes_to_f64_vec(&h_st, n_tok * hid, LSI4_DTYPE_BF16),
            &decode_bytes_to_f64_vec(&y_cpu_swiglu, n_tok * hid, LSI4_DTYPE_BF16),
            LSI4_DTYPE_BF16,
            1.5,
        );
        assert!(bh_sw.passed, "GPU vs CPU SwiGLU MoE C-ABI failed: {:?}", bh_sw);

        // Also verify `Lsi4ModelHandle` C-ABI `lsi4_model_prebuild_moe_plans` + `lsi4_model_exec_moe_layer` on GPU with 0 syncs!
        let c_ckpt = CString::new(ckpt_dir.to_str().unwrap()).unwrap();
        let c_pfx = CString::new("model.layers.0.mlp.experts").unwrap();
        let mut mh_hip = std::ptr::null_mut();
        assert_eq!(lsi4_model_open(c_ckpt.as_ptr(), &hip_opts, &mut mh_hip), 0);
        let mut mh_plans: u32 = 0;
        assert_eq!(lsi4_model_prebuild_moe_plans(mh_hip, &mut mh_plans), 0);
        assert_eq!(mh_plans, 1);
        let mh_hip_dev = (*mh_hip).runtime.hip.as_ref().unwrap();
        let mh_stream = mh_hip_dev.stream_create_nonblocking().unwrap();
        let mh_dx = mh_hip_dev.upload_bytes(&x_bf16).unwrap();
        let mh_deids = mh_hip_dev.upload_bytes(bytemuck::cast_slice(&eids)).unwrap();
        let mh_dew = mh_hip_dev.upload_bytes(bytemuck::cast_slice(&ews)).unwrap();
        let mh_dy = mh_hip_dev.alloc_bytes(n_tok * hid * 2).unwrap();

        assert_eq!(
            lsi4_model_exec_moe_layer(
                mh_hip,
                c_pfx.as_ptr(),
                mh_dx.as_raw_ptr() as *const c_void,
                mh_deids.as_raw_ptr() as *const c_void,
                mh_dew.as_raw_ptr() as *const c_void,
                mh_dy.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_ALL_HIP_DEVICE,
                mh_stream,
            ),
            0
        );
        mh_hip_dev.stream_synchronize(mh_stream).unwrap();
        mh_hip_dev.reset_telemetry();
        assert_eq!(
            lsi4_model_exec_moe_layer(
                mh_hip,
                c_pfx.as_ptr(),
                mh_dx.as_raw_ptr() as *const c_void,
                mh_deids.as_raw_ptr() as *const c_void,
                mh_dew.as_raw_ptr() as *const c_void,
                mh_dy.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_ALL_HIP_DEVICE,
                mh_stream,
            ),
            0
        );
        assert_eq!((*mh_hip).runtime.get_telemetry().stream_sync_calls, 0);
        assert_eq!(mh_hip_dev.hip_malloc_calls(), 0);
        mh_hip_dev.stream_synchronize(mh_stream).unwrap();
        let mut h_mh = vec![0u8; n_tok * hid * 2];
        mh_dy.download(&mut h_mh).unwrap();
        assert_eq!(h_mh, h_st);
        drop(mh_dy);
        drop(mh_dew);
        drop(mh_deids);
        drop(mh_dx);
        mh_hip_dev.stream_destroy(mh_stream).unwrap();
        lsi4_model_close(mh_hip);

        lsi4_moe_experts_plan_free(gpu_eplan_pe);
        lsi4_moe_experts_plan_free(gpu_eplan_st);
        lsi4_moe_grouped_plan_free(gpu_gplan);
        drop(d_y_os_pe);
        drop(d_y_os_st);
        drop(d_y_pe);
        drop(d_y_st);
        drop(d_y_grp);
        drop(d_ew);
        drop(d_eids);
        drop(d_x);
        drop(d_pe_bufs);
        drop(d_d);
        drop(d_u);
        drop(d_g);
        hip.stream_destroy(stream).unwrap();
        lsi4_runtime_destroy(hip_ctx);
    }
}

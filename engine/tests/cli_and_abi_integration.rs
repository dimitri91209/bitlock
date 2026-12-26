// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! End-to-end integration tests for `--disable-*` flag parsing, `bitlock` CLI subcommands
//! (`quantize`, `quantize-model`, `verify`, `dequantize --output -`, `emit-configs`), and
//! `bitlock.yaml` configuration overrides.
//!
//! Used by: Cargo integration test target `cli_and_abi_integration`.
//! Calls: `common::{EphemeralTestDir, write_safetensors_borrowed}`,
//! `bitlock::common::{disable_flags, float_formats, hardware_specs}`,
//! `bitlock::next_gen_codec::inspect_and_dequantize::dequantize_safetensors_path`,
//! and compiled `bitlock` CLI binary.

mod common;

use bitlock::common::disable_flags::{
    disabled_dtypes_names, parse_disabled_dtypes_csv, parse_disabled_dtypes_flags, DISABLE_BF16,
    DISABLE_DENSE_INT4, DISABLE_F64, DISABLE_FP16, DISABLE_FP32, DISABLE_FP4, DISABLE_FP8,
    DISABLE_INT4, DISABLE_INT8, DISABLE_SPARSE_INT4,
};
use bitlock::common::float_formats::f32_to_bf16_bits_trunc as f32_to_bf16_bits;
use common::{write_safetensors_borrowed, EphemeralTestDir};

/// Verify individual and decoupled `--disable-*` / `BITLOCK_DISABLE_DTYPES` bitmask flags (`sparse-int4` != `dense-int4`,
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
    let prev = std::env::var("BITLOCK_DISABLE_DTYPES").ok();
    std::env::set_var("BITLOCK_DISABLE_DTYPES", "f64");
    let mask = parse_disabled_dtypes_flags(Some("int8"), &all_ind).unwrap();
    if let Some(p) = prev {
        std::env::set_var("BITLOCK_DISABLE_DTYPES", p);
    } else {
        std::env::remove_var("BITLOCK_DISABLE_DTYPES");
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

/// Verify `bitlock emit-configs` generates isolated native `bitlock --serve`, OpenCode (`XDG_CONFIG_HOME`),
/// and Lemonade launch scripts honoring `--mem-max`, `--vram-max`, and persisted `disabled_dtypes`.
///
/// Used by: `cargo test --test cli_and_abi_integration`.
/// Calls: `EphemeralTestDir::new`, `std::process::Command` (`bitlock emit-configs`).
#[test]
fn test_emit_configs_creates_isolated_runtime_artifacts() {
    let exe = env!("CARGO_BIN_EXE_bitlock");
    let eph = EphemeralTestDir::new("cli_emit");
    let model_dir = eph.path.join("dummy_model__bitlock");
    let out_dir = eph.path.join("runtime_configs");
    std::fs::create_dir_all(&model_dir).unwrap();
    std::fs::write(
        model_dir.join("config.json"),
        serde_json::json!({
            "max_position_embeddings": 16384,
            "quantization_config": {
                "quant_method": "bitlock",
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
            "test-bitlock-model",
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

    let serve_sh = std::fs::read_to_string(out_dir.join("run_bitlock_serve.sh")).unwrap();
    assert!(serve_sh.contains("BITLOCK_MAX_MEMORY=\"${BITLOCK_MAX_MEMORY:-512M}\""));
    assert!(serve_sh.contains("BITLOCK_MEM_MAX=\"${BITLOCK_MEM_MAX:-$BITLOCK_MAX_MEMORY}\""));
    assert!(serve_sh.contains("BITLOCK_VRAM_MAX=\"${BITLOCK_VRAM_MAX:-4G}\""));
    assert!(serve_sh.contains("BITLOCK_DISABLE_DTYPES=\"fp4,sparse-int4\""));
    assert!(serve_sh.contains("--serve"));
    assert!(!serve_sh.contains("python_autoload"));

    let opencode_sh = std::fs::read_to_string(out_dir.join("run_opencode_bitlock.sh")).unwrap();
    assert!(opencode_sh.contains("XDG_CONFIG_HOME="));
    assert!(!opencode_sh.contains("~/.config"));

    let opencode_cfg: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out_dir.join("xdg/opencode/opencode.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(opencode_cfg["model"], "bitlock/test-bitlock-model");
    assert_eq!(opencode_cfg["permission"]["external_directory"], "allow");
    assert_eq!(
        opencode_cfg["provider"]["bitlock"]["options"]["baseURL"],
        "http://127.0.0.1:8097/v1"
    );
    assert_eq!(
        opencode_cfg["provider"]["bitlock"]["models"]["test-bitlock-model"]["tool_call"],
        true
    );

    let lem_sh = std::fs::read_to_string(out_dir.join("run_lemonade_bitlock.sh")).unwrap();
    assert!(lem_sh.contains("lemond --no-broadcast --host"));
    assert!(lem_sh.contains("13307"));
    assert!(lem_sh.contains("LEMONADE_BITLOCK_API_KEY"));
}

/// Verify end-to-end `bitlock quantize-model` and `bitlock verify --with-inspect` CLI subcommands with
/// `--disable-fp4 --disable-sparse-int4` recorded in `config.json`.
///
/// Used by: `cargo test --test cli_and_abi_integration`.
/// Calls: `EphemeralTestDir::new`, `f32_to_bf16_bits`, `write_safetensors_borrowed`, `std::process::Command`.
#[test]
fn test_quantize_model_verify_inspect_with_disable_flags() {
    let exe = env!("CARGO_BIN_EXE_bitlock");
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
    assert_eq!(cfg["quantization_config"]["quant_method"], "bitlock");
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
        "input: \"{}\"\noutput: \"{}\"\nmax_memory: \"256M\"\ndisable:\n  fp4: true\n  fp8: false\n",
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

/// Verify architecture-aware default `DISABLE_FP4` policy (`gfx1200`/`gfx1201`/`gfx942`/`cpu`/`vulkan`/`None`
/// defaulting to `DISABLE_FP4 = 1`, while `gfx950`/`gfx1250`/`gfx1251`/`sm_100`/`sm_120` default to `0`)
/// and explicit `--fp4=true` / `--enable-fp4` / `enable.fp4: true` overrides across CLI and `bitlock.yaml`.
///
/// Used by: `cargo test --test cli_and_abi_integration`.
/// Calls: `default_disabled_mask_for_arch`, `resolve_disabled_mask_for_arch`, `arch_has_native_fp4_tensor_cores`.
#[test]
fn test_phase3b1_arch_default_disable_fp4_and_cli_yaml_overrides() {
    use bitlock::common::disable_flags::{default_disabled_mask_for_arch, resolve_disabled_mask_for_arch};
    use bitlock::common::hardware_specs::arch_has_native_fp4_tensor_cores;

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
        cmd.env_remove("BITLOCK_DISABLE_DTYPES")
            .env_remove("BITLOCK_ENABLE_DTYPES")
            .env_remove("BITLOCK_TARGET_ARCH")
            .args([
                "quantize-model",
                "--input",
                in_dir.to_str().unwrap(),
                "--output",
                out_dir.to_str().unwrap(),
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

/// Verify `bitlock dequantize --output -` streams bit-exact `.safetensors` bytes to standard output
/// without creating a literal `"-"` file on disk, and rejects directory inputs cleanly.
///
/// Used by: `cargo test --test cli_and_abi_integration`.
/// Calls: `EphemeralTestDir::new`, `write_safetensors_borrowed`, `std::process::Command`,
/// `bitlock::next_gen_codec::inspect_and_dequantize::dequantize_safetensors_path`,
/// `bitlock::next_gen_codec::LoadedSafetensors::open`.
#[test]
fn test_dequantize_safetensors_stdout_dash() {
    let exe = env!("CARGO_BIN_EXE_bitlock");
    let eph = EphemeralTestDir::new("cli_dequant_stdout_dash");

    let rows = 128usize;
    let cols = 256usize;
    let mut bf16_raw = Vec::with_capacity(rows * cols * 2);
    for r in 0..rows {
        for c in 0..cols {
            let bits = if r < 64 {
                0u16
            } else {
                f32_to_bf16_bits(((r + c) % 7 + 1) as f32 * 0.25)
            };
            bf16_raw.extend_from_slice(&bits.to_le_bytes());
        }
    }

    let orig_st = eph.path.join("orig.safetensors");
    write_safetensors_borrowed(
        &orig_st,
        None,
        &[("model.layers.0.mlp.gate_proj.weight", "BF16", vec![rows, cols], &bf16_raw)],
    );

    let quant_st = eph.path.join("quant.safetensors");
    let q_out = std::process::Command::new(exe)
        .args([
            "quantize",
            "--input",
            orig_st.to_str().unwrap(),
            "--output",
            quant_st.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        q_out.status.success(),
        "quantize failed: {}",
        String::from_utf8_lossy(&q_out.stderr)
    );

    let cwd_dir = eph.path.join("run_cwd");
    std::fs::create_dir_all(&cwd_dir).unwrap();
    let dq_out = std::process::Command::new(exe)
        .current_dir(&cwd_dir)
        .args([
            "dequantize",
            "--input",
            quant_st.to_str().unwrap(),
            "--output",
            "-",
        ])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .output()
        .unwrap();
    assert!(
        dq_out.status.success(),
        "dequantize --output - failed: {}",
        String::from_utf8_lossy(&dq_out.stderr)
    );
    assert!(
        !cwd_dir.join("-").exists(),
        "BUG: dequantize --output - created a literal ./- file"
    );

    // Parse stdout bytes back as a .safetensors shard and confirm bit-exact tensor round-trip.
    let decoded_st = eph.path.join("decoded_from_stdout.safetensors");
    std::fs::write(&decoded_st, &dq_out.stdout).unwrap();
    let loaded =
        bitlock::next_gen_codec::safetensors_io::LoadedSafetensors::open(&decoded_st).unwrap();
    let rec_bytes = loaded
        .tensor_bytes("model.layers.0.mlp.gate_proj.weight")
        .unwrap();
    assert_eq!(rec_bytes, bf16_raw.as_slice());

    // Directory input -> `--output -` must fail cleanly without creating a literal `./-` path.
    let q_dir = eph.path.join("quant_dir");
    std::fs::create_dir_all(&q_dir).unwrap();
    std::fs::copy(&quant_st, q_dir.join("model.safetensors")).unwrap();
    let dir_out = std::process::Command::new(exe)
        .current_dir(&cwd_dir)
        .args([
            "dequantize",
            "--input",
            q_dir.to_str().unwrap(),
            "--output",
            "-",
        ])
        .output()
        .unwrap();
    assert!(
        !dir_out.status.success(),
        "dequantize directory --output - must return non-zero error"
    );
    assert!(
        !cwd_dir.join("-").exists(),
        "BUG: directory dequantize --output - created a literal ./- path"
    );
}

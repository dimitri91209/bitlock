// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! CLI handler for `emit-configs` generating isolated native `bitlock --serve`, OpenCode, and Lemonade scripts.
//!
//! Writes self-contained launch scripts and `opencode.json` configurations inside `--out-dir`
//! (`runtime_configs/` by default) without mutating global user home directories (`~/.config`).
//!
//! Used by: `crate::cli::run_cli_from_args`.
//! Calls: `crate::cli::args::{CommonFlags, emit_json, load_optional_config, print_usage}`,
//! `crate::common::disable_flags::disabled_dtypes_names`, `serde_json`, `std::env`, and `std::fs`.

use crate::cli::args::{emit_json, load_optional_config, print_usage, CommonFlags};
use crate::common::disable_flags::disabled_dtypes_names;
use serde_json::{json, Value};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

/// Locate the repository root directory containing both `integrations/` and `engine/`.
///
/// Walks ancestors of the running executable first, then ancestors of the current working directory.
///
/// Used by: `run_emit_configs`.
/// Calls: `env::current_exe`, `env::current_dir`, `Path::ancestors`.
fn find_repo_root() -> PathBuf {
    if let Ok(exe) = env::current_exe() {
        for anc in exe.ancestors() {
            if anc.join("integrations").is_dir() && anc.join("engine").is_dir() {
                return anc.to_path_buf();
            }
        }
    }
    if let Ok(cwd) = env::current_dir() {
        for anc in cwd.ancestors() {
            if anc.join("integrations").is_dir() && anc.join("engine").is_dir() {
                return anc.to_path_buf();
            }
        }
    }
    env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

/// Write UTF-8 script `content` to `path` and mark it executable (`0o755`) on Unix systems.
///
/// Used by: `run_emit_configs`.
/// Calls: `fs::write`, `fs::metadata`, `fs::set_permissions`.
fn write_executable_script(path: &Path, content: &str) -> Result<(), String> {
    fs::write(path, content).map_err(|e| format!("failed writing '{}': {}", path.display(), e))?;
    #[cfg(unix)]
    {
        let mut perms = fs::metadata(path).map_err(|e| e.to_string())?.permissions();
        perms.set_mode(0o755);
        fs::set_permissions(path, perms).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Execute `bitlock emit-configs` to create isolated native serving scripts for a model directory.
///
/// Used by: `crate::cli::run_cli_from_args`.
/// Calls: `load_optional_config`, `CommonFlags`, `find_repo_root`, `disabled_dtypes_names`,
/// `write_executable_script`, `emit_json`.
pub fn run_emit_configs(rest: &[String]) -> Result<(), String> {
    let mut model: Option<String> = None;
    let mut out_dir = "runtime_configs".to_string();
    let mut model_id: Option<String> = None;
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8096;
    let mut lemonade_port: u16 = 13306;
    let mut backend = "vulkan".to_string();
    let mut common = CommonFlags::new();

    if let Some(yaml_cfg) = load_optional_config(rest)? {
        common.apply_yaml(&yaml_cfg)?;
        if model.is_none() {
            model = yaml_cfg.output.clone().or(yaml_cfg.input.clone());
        }
        if let Some(ref b) = yaml_cfg.backend {
            backend = b.clone();
        }
        if let Some(ref s) = yaml_cfg.serve.out_dir {
            out_dir = s.clone();
        }
        if let Some(ref id) = yaml_cfg.serve.model_id {
            model_id = Some(id.clone());
        }
        if let Some(ref h) = yaml_cfg.serve.host {
            host = h.clone();
        }
        if let Some(p) = yaml_cfg.serve.port {
            port = p;
        }
        if let Some(lp) = yaml_cfg.serve.lemonade_port {
            lemonade_port = lp;
        }
    }

    let mut i = 0;
    while i < rest.len() {
        let arg = rest[i].as_str();
        if common.try_consume(arg, rest, &mut i)? {
            i += 1;
            continue;
        }
        match arg {
            "--model" | "-m" => {
                i += 1;
                model = rest.get(i).cloned();
            }
            "--out-dir" | "-o" => {
                i += 1;
                out_dir = rest.get(i).ok_or("missing --out-dir")?.clone();
            }
            "--model-id" => {
                i += 1;
                model_id = rest.get(i).cloned();
            }
            "--host" => {
                i += 1;
                host = rest.get(i).ok_or("missing --host")?.clone();
            }
            "--port" => {
                i += 1;
                port = rest
                    .get(i)
                    .ok_or("missing --port")?
                    .parse()
                    .map_err(|_| "invalid --port")?;
            }
            "--lemonade-port" => {
                i += 1;
                lemonade_port = rest
                    .get(i)
                    .ok_or("missing --lemonade-port")?
                    .parse()
                    .map_err(|_| "invalid --lemonade-port")?;
            }
            "--device" | "--dtype" => {
                // Retired transformers-serve flags: accepted as no-ops for script compatibility.
                i += 1;
                let _ = rest.get(i);
            }
            "--backend" => {
                i += 1;
                backend = rest.get(i).ok_or("missing --backend")?.clone();
            }
            "--native-serve" => {
                // Native `bitlock --serve` is now always the default; accepted as a no-op.
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("unknown flag '{}' for emit-configs", other)),
        }
        i += 1;
    }

    let raw_model = model.ok_or("emit-configs requires --model <quant_dir>")?;
    let model_abs = fs::canonicalize(&raw_model).unwrap_or_else(|_| PathBuf::from(&raw_model));
    let model_str = model_abs.to_string_lossy().to_string();

    let out_root = {
        let p = PathBuf::from(&out_dir);
        fs::create_dir_all(&p)
            .map_err(|e| format!("failed creating '{}': {}", p.display(), e))?;
        fs::canonicalize(&p).unwrap_or(p)
    };
    let repo_root = find_repo_root();
    let repo_str = repo_root.to_string_lossy().to_string();

    let resolved_id = model_id.unwrap_or_else(|| {
        model_abs
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("bitlock-model")
            .to_string()
    });

    let mut context_limit: u64 = 32768;
    let mut cfg_disabled: Vec<String> = Vec::new();
    let cfg_path = model_abs.join("config.json");
    if cfg_path.is_file() {
        if let Ok(txt) = fs::read_to_string(&cfg_path) {
            if let Ok(val) = serde_json::from_str::<Value>(&txt) {
                if let Some(mpe) = val.get("max_position_embeddings").and_then(|v| v.as_u64()) {
                    context_limit = mpe;
                }
                if let Some(arr) = val
                    .get("quantization_config")
                    .and_then(|q| q.get("disabled_dtypes"))
                    .and_then(|d| d.as_array())
                {
                    for item in arr {
                        if let Some(s) = item.as_str() {
                            cfg_disabled.push(s.to_string());
                        }
                    }
                }
            }
        }
    }

    let cli_mask = common.resolve_disabled_mask()?;
    let cli_names = disabled_dtypes_names(cli_mask);
    let effective_disabled = if common.has_explicit_dtype_overrides() || cfg_disabled.is_empty() {
        cli_names
    } else {
        cfg_disabled
    };
    let disable_env_str = effective_disabled.join(",");
    let compute_units_env_str = match common.compute_units {
        Some(Some(n)) => n.to_string(),
        Some(None) => "auto".to_string(),
        None => env::var("BITLOCK_COMPUTE_UNITS")
            .ok()
            .map(|v| v.trim().to_string())
            .unwrap_or_default(),
    };

    let xdg_opencode_dir = out_root.join("xdg").join("opencode");
    fs::create_dir_all(&xdg_opencode_dir).map_err(|e| e.to_string())?;
    let lem_cache_dir = out_root.join("lemonade_cache");
    let lem_cfg_dir = out_root.join("lemonade_config");
    fs::create_dir_all(&lem_cache_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&lem_cfg_dir).map_err(|e| e.to_string())?;

    let serve_script = out_root.join("run_bitlock_serve.sh");
    let serve_sh = format!(
        "#!/usr/bin/env bash
set -euo pipefail
export BITLOCK_MAX_MEMORY=\"${{BITLOCK_MAX_MEMORY:-{mem_max}}}\"
export BITLOCK_MEM_MAX=\"${{BITLOCK_MEM_MAX:-$BITLOCK_MAX_MEMORY}}\"
export BITLOCK_VRAM_MAX=\"${{BITLOCK_VRAM_MAX:-{vram_max}}}\"
if [[ -n \"{disable_csv}\" && -z \"${{BITLOCK_DISABLE_DTYPES:-}}\" ]]; then
  export BITLOCK_DISABLE_DTYPES=\"{disable_csv}\"
fi
if [[ -n \"{compute_units}\" && -z \"${{BITLOCK_COMPUTE_UNITS:-}}\" ]]; then
  export BITLOCK_COMPUTE_UNITS=\"{compute_units}\"
fi
BITLOCK_BIN=\"${{BITLOCK_BIN:-$(command -v bitlock || echo bitlock)}}\"
exec \"$BITLOCK_BIN\" --serve \\
  --model \"{model_path}\" \\
  --host \"${{BITLOCK_HOST:-{host}}}\" \\
  --port \"${{BITLOCK_PORT:-{port}}}\" \\
  --backend \"${{BITLOCK_BACKEND:-{backend}}}\" \\
  \"$@\"
",
        mem_max = common.mem_max,
        vram_max = common.vram_max,
        disable_csv = disable_env_str,
        compute_units = compute_units_env_str,
        model_path = model_str,
        host = host,
        port = port,
        backend = backend,
    );
    write_executable_script(&serve_script, &serve_sh)?;

    let serve_ps1_script = out_root.join("run_bitlock_serve.ps1");
    let serve_ps1 = format!(
        "$ErrorActionPreference = 'Stop'
if (-not $env:BITLOCK_MAX_MEMORY) {{ $env:BITLOCK_MAX_MEMORY = \"{mem_max}\" }}
if (-not $env:BITLOCK_MEM_MAX) {{ $env:BITLOCK_MEM_MAX = $env:BITLOCK_MAX_MEMORY }}
if (-not $env:BITLOCK_VRAM_MAX) {{ $env:BITLOCK_VRAM_MAX = \"{vram_max}\" }}
if (\"{disable_csv}\" -and -not $env:BITLOCK_DISABLE_DTYPES) {{ $env:BITLOCK_DISABLE_DTYPES = \"{disable_csv}\" }}
if (\"{compute_units}\" -and -not $env:BITLOCK_COMPUTE_UNITS) {{ $env:BITLOCK_COMPUTE_UNITS = \"{compute_units}\" }}
$hostArg = if ($env:BITLOCK_HOST) {{ $env:BITLOCK_HOST }} else {{ \"{host}\" }}
$portArg = if ($env:BITLOCK_PORT) {{ $env:BITLOCK_PORT }} else {{ \"{port}\" }}
$backendArg = if ($env:BITLOCK_BACKEND) {{ $env:BITLOCK_BACKEND }} else {{ \"{backend}\" }}
$bin = if ($env:BITLOCK_BIN) {{ $env:BITLOCK_BIN }} else {{ 'bitlock' }}
& $bin --serve --model \"{model_path}\" --host $hostArg --port $portArg --backend $backendArg @args
",
        mem_max = common.mem_max,
        vram_max = common.vram_max,
        disable_csv = disable_env_str,
        compute_units = compute_units_env_str,
        model_path = model_str,
        host = host,
        port = port,
        backend = backend,
    );
    fs::write(&serve_ps1_script, serve_ps1)
        .map_err(|e| format!("failed writing {}: {}", serve_ps1_script.display(), e))?;

    let opencode_json_path = xdg_opencode_dir.join("opencode.json");
    let opencode_json = json!({
        "$schema": "https://opencode.ai/config.json",
        "enabled_providers": ["bitlock"],
        "model": format!("bitlock/{}", resolved_id),
        "small_model": format!("bitlock/{}", resolved_id),
        "permission": {
            "external_directory": "allow"
        },
        "provider": {
            "bitlock": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "bitlock (native bitlock --serve)",
                "options": {
                    "baseURL": format!("http://{}:{}/v1", host, port),
                    "apiKey": "local",
                    "timeout": 1800000
                },
                "models": {
                    resolved_id.clone(): {
                        "name": format!("{} (BitLock)", resolved_id),
                        "tool_call": true,
                        "reasoning": true,
                        "variants": {
                            "none": {
                                "reasoningEffort": "none"
                            },
                            "minimal": {
                                "reasoningEffort": "none"
                            },
                            "xhigh": {
                                "reasoningEffort": "xhigh"
                            }
                        },
                        "limit": {
                            "context": context_limit,
                            "output": 8192
                        }
                    }
                }
            }
        },
        "compaction": {
            "auto": false,
            "prune": false
        }
    });
    fs::write(
        &opencode_json_path,
        serde_json::to_string_pretty(&opencode_json).unwrap() + "\n",
    )
    .map_err(|e| format!("failed writing opencode.json: {}", e))?;

    let opencode_script = out_root.join("run_opencode_bitlock.sh");
    let opencode_sh = format!(
        "#!/usr/bin/env bash
set -euo pipefail
if [[ \"$(uname -s)\" == \"Darwin\" ]]; then
  BITLOCK_CACHE_BASE=\"${{BITLOCK_CACHE_DIR:-$HOME/Library/Caches/bitlock}}\"
  BITLOCK_DATA_BASE=\"${{BITLOCK_DATA_DIR:-$HOME/Library/Application Support/bitlock}}\"
else
  BITLOCK_CACHE_BASE=\"${{BITLOCK_CACHE_DIR:-${{XDG_CACHE_HOME:-$HOME/.cache}}/bitlock}}\"
  BITLOCK_DATA_BASE=\"${{BITLOCK_DATA_DIR:-${{XDG_DATA_HOME:-$HOME/.local/share}}/bitlock}}\"
fi
export XDG_CONFIG_HOME=\"{xdg_home}\"
export XDG_DATA_HOME=\"$BITLOCK_DATA_BASE/opencode_data\"
export XDG_STATE_HOME=\"$BITLOCK_DATA_BASE/opencode_state\"
export XDG_CACHE_HOME=\"$BITLOCK_CACHE_BASE/opencode_cache\"
mkdir -p \"$XDG_DATA_HOME\" \"$XDG_STATE_HOME\" \"$XDG_CACHE_HOME\"
exec opencode \"$@\"
",
        xdg_home = out_root.join("xdg").display(),
    );
    write_executable_script(&opencode_script, &opencode_sh)?;

    let lemonade_script = out_root.join("run_lemonade_bitlock.sh");
    let lemonade_sh = format!(
        "#!/usr/bin/env bash
set -euo pipefail
export LEMONADE_BITLOCK_API_KEY=\"${{LEMONADE_BITLOCK_API_KEY:-local}}\"
exec lemond --no-broadcast --host \"{host}\" --port \"${{LEMONADE_PORT:-{lport}}}\" \"{cache}\" \"{cfg}\" \"$@\"
",
        host = host,
        lport = lemonade_port,
        cache = lem_cache_dir.display(),
        cfg = lem_cfg_dir.display(),
    );
    write_executable_script(&lemonade_script, &lemonade_sh)?;

    let register_lem_script = out_root.join("register_lemonade_bitlock.sh");
    let register_lem_sh = format!(
        "#!/usr/bin/env bash
set -euo pipefail
export LEMONADE_HOST=\"{host}\"
export LEMONADE_PORT=\"${{LEMONADE_PORT:-{lport}}}\"
export LEMONADE_BITLOCK_API_KEY=\"${{LEMONADE_BITLOCK_API_KEY:-local}}\"
BASE_URL=\"http://{host}:{sport}/v1\"
if command -v lemonade >/dev/null 2>&1; then
  lemonade cloud install bitlock --base-url \"$BASE_URL\" --api-key \"$LEMONADE_BITLOCK_API_KEY\" --allow-insecure-http
else
  curl -sS -X POST \"http://{host}:$LEMONADE_PORT/v1/install\" \\
    -H \"Content-Type: application/json\" \\
    -d \"{{\\\"backend\\\":\\\"cloud\\\",\\\"provider\\\":\\\"bitlock\\\",\\\"base_url\\\":\\\"$BASE_URL\\\",\\\"api_key\\\":\\\"$LEMONADE_BITLOCK_API_KEY\\\",\\\"allow_insecure_http\\\":true}}\"
fi
",
        host = host,
        lport = lemonade_port,
        sport = port,
    );
    write_executable_script(&register_lem_script, &register_lem_sh)?;

    let summary = json!({
        "repo_root": repo_str,
        "model": model_str,
        "model_id": resolved_id,
        "out_dir": out_root.to_string_lossy(),
        "native_serve": true,
        "serve_url": format!("http://{}:{}/v1", host, port),
        "lemonade_url": format!("http://{}:{}/v1", host, lemonade_port),
        "lemonade_cloud_model": format!("bitlock.{}", resolved_id),
        "disabled_dtypes": effective_disabled,
        "max_memory": common.mem_max,
        "mem_max": common.mem_max,
        "vram_max": common.vram_max,
        "compute_units": if compute_units_env_str.is_empty() { Value::Null } else { json!(compute_units_env_str) },
        "files": {
            "serve_script": serve_script.to_string_lossy(),
            "serve_ps1_script": serve_ps1_script.to_string_lossy(),
            "opencode_config": opencode_json_path.to_string_lossy(),
            "opencode_script": opencode_script.to_string_lossy(),
            "lemonade_script": lemonade_script.to_string_lossy(),
            "lemonade_register_script": register_lem_script.to_string_lossy(),
            "lemonade_cache_dir": lem_cache_dir.to_string_lossy(),
            "lemonade_config_dir": lem_cfg_dir.to_string_lossy(),
        }
    });
    emit_json(&summary, &common.report_out, false)
}

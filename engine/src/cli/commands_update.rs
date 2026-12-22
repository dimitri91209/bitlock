// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Source-universal `bitlock --update` command (Linux, Windows, macOS, Android Termux).
//!
//! Checks crates.io for SemVer-safe updates to the three pre-vendored pure-Rust runtime crates
//! (`tokenizers`, `minijinja`, `minijinja-contrib`), prints a `package | current | latest` table,
//! optionally prompts `[y/N]`, updates `Cargo.lock` + `engine/vendor/`, and rebuilds `--offline`.
//!
//! Normal BitLock builds remain `100% --offline`; only `bitlock --update` touches crates.io.
//!
//! Used by: `crate::cli::run_cli_from_args`.
//! Calls: `std::process::Command`, `std::io`, `crate::serve::{BITLOCK_VERSION, ...}`.

use crate::serve::{
    BITLOCK_VERSION, MINIJINJA_CONTRIB_VERSION, MINIJINJA_VERSION, TOKENIZERS_VERSION,
};
use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Managed runtime crates refreshed by `bitlock --update`.
pub const MANAGED_CRATES: [&str; 3] = ["tokenizers", "minijinja", "minijinja-contrib"];

/// One parsed package version transition reported by `cargo update --dry-run`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageUpdate {
    pub name: String,
    pub current: String,
    pub latest: String,
    pub note: Option<String>,
}

/// Parsed CLI options for `bitlock --update`.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct UpdateOptions {
    pub check_only: bool,
    pub assume_yes: bool,
    pub show_help: bool,
}

/// Parse flags passed to `bitlock --update` / `bitlock update`.
pub fn parse_update_args(args: &[String]) -> Result<UpdateOptions, String> {
    let mut opts = UpdateOptions::default();
    for raw in args {
        match raw.as_str() {
            "--check" => opts.check_only = true,
            "--yes" | "-y" => opts.assume_yes = true,
            "--help" | "-h" => opts.show_help = true,
            "--update" => {}
            other => {
                return Err(format!(
                    "unknown flag '{}' for --update (expected --check, --yes, or --help)",
                    other
                ));
            }
        }
    }
    Ok(opts)
}

/// Print usage text for `bitlock --update`.
pub fn print_update_usage() {
    eprintln!(
        "USAGE:
  bitlock --update [--check] [--yes|-y]

Check and update the pre-vendored pure-Rust serving dependencies
(tokenizers, minijinja, minijinja-contrib), refresh engine/vendor/,
and rebuild release binaries offline.

OPTIONS:
  --check       Query crates.io (dry-run only) and print version table without modifying files.
  --yes, -y     Skip the interactive [y/N] confirmation prompt and apply updates.
  --help, -h    Show this help message.

Current compiled versions:
  bitlock           {BITLOCK_VERSION}
  tokenizers        {TOKENIZERS_VERSION}
  minijinja         {MINIJINJA_VERSION}
  minijinja-contrib {MINIJINJA_CONTRIB_VERSION}"
    );
}

/// Return the compile-time version string for each managed crate.
pub fn current_compiled_versions() -> [(&'static str, &'static str); 3] {
    [
        ("tokenizers", TOKENIZERS_VERSION),
        ("minijinja", MINIJINJA_VERSION),
        ("minijinja-contrib", MINIJINJA_CONTRIB_VERSION),
    ]
}

fn is_engine_manifest_dir(dir: &Path) -> bool {
    dir.join("Cargo.toml").is_file() && dir.join("src").join("cli").join("commands_update.rs").is_file()
}

/// Locate the `engine/` directory containing `Cargo.toml` and `vendor/`.
///
/// Prefers compile-time `CARGO_MANIFEST_DIR` if still valid, then walks up from `current_exe()`
/// and `current_dir()`.
pub fn locate_engine_dir() -> Result<PathBuf, String> {
    let baked = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if is_engine_manifest_dir(&baked) {
        return Ok(baked);
    }

    let mut search_roots = Vec::new();
    if let Ok(exe) = env::current_exe() {
        search_roots.push(exe);
    }
    if let Ok(cwd) = env::current_dir() {
        search_roots.push(cwd);
    }

    for root in search_roots {
        for anc in root.ancestors() {
            if is_engine_manifest_dir(anc) {
                return Ok(anc.to_path_buf());
            }
            let sub = anc.join("engine");
            if is_engine_manifest_dir(&sub) {
                return Ok(sub);
            }
        }
    }

    Err(format!(
        "could not locate BitLock engine/Cargo.toml (baked CARGO_MANIFEST_DIR was '{}')",
        baked.display()
    ))
}

fn strip_leading_v(ver: &str) -> &str {
    ver.strip_prefix('v').unwrap_or(ver)
}

/// Parse `cargo update --dry-run` output (stderr/stdout combined) for managed crate updates.
///
/// Handles both `Updating <pkg> v<old> -> v<new>` (classic Cargo output) and
/// `Locking <pkg> v<old> -> v<new>` as well as trailing parenthetical notes like `(available: v...)`.
pub fn parse_cargo_update_dry_run(output: &str) -> Vec<PackageUpdate> {
    let mut updates = Vec::new();
    for raw_line in output.lines() {
        let line = raw_line.trim();
        let body = if let Some(rest) = line.strip_prefix("Updating ") {
            rest
        } else if let Some(rest) = line.strip_prefix("Locking ") {
            rest
        } else {
            continue;
        };

        let (main_part, note) = match body.split_once(" (") {
            Some((left, right)) => (left.trim(), Some(right.trim_end_matches(')').trim().to_string())),
            None => (body, None),
        };

        let mut parts = main_part.split_whitespace();
        let Some(name) = parts.next() else {
            continue;
        };
        if !MANAGED_CRATES.contains(&name) {
            continue;
        }
        let Some(current_raw) = parts.next() else {
            continue;
        };
        if parts.next() != Some("->") {
            continue;
        }
        let Some(latest_raw) = parts.next() else {
            continue;
        };

        let current = strip_leading_v(current_raw).to_string();
        let latest = strip_leading_v(latest_raw).to_string();
        if current == latest && note.is_none() {
            continue;
        }

        if let Some(existing) = updates.iter_mut().find(|u: &&mut PackageUpdate| u.name == name) {
            existing.current = current;
            existing.latest = latest;
            existing.note = note;
        } else {
            updates.push(PackageUpdate {
                name: name.to_string(),
                current,
                latest,
                note,
            });
        }
    }
    updates
}

/// Format a clean ASCII `package | current | latest` table for terminal display.
pub fn format_update_table(updates: &[PackageUpdate]) -> String {
    let mut out = String::new();
    let header_pkg = "package";
    let header_cur = "current";
    let header_lat = "latest";

    let w_pkg = updates
        .iter()
        .map(|u| u.name.len())
        .max()
        .unwrap_or(0)
        .max(header_pkg.len());
    let w_cur = updates
        .iter()
        .map(|u| u.current.len())
        .max()
        .unwrap_or(0)
        .max(header_cur.len());
    let w_lat = updates
        .iter()
        .map(|u| u.latest.len())
        .max()
        .unwrap_or(0)
        .max(header_lat.len());

    out.push_str(&format!(
        "{:<w_pkg$} | {:<w_cur$} | {:<w_lat$}\n",
        header_pkg, header_cur, header_lat
    ));
    out.push_str(&format!(
        "{}-+-{}-+-{}\n",
        "-".repeat(w_pkg),
        "-".repeat(w_cur),
        "-".repeat(w_lat)
    ));
    for u in updates {
        match &u.note {
            Some(note) => out.push_str(&format!(
                "{:<w_pkg$} | {:<w_cur$} | {:<w_lat$}  ({})\n",
                u.name, u.current, u.latest, note
            )),
            None => out.push_str(&format!(
                "{:<w_pkg$} | {:<w_cur$} | {:<w_lat$}\n",
                u.name, u.current, u.latest
            )),
        }
    }
    out
}

/// RAII temporary empty directory used as `cwd` when bypassing `engine/.cargo/config.toml`
/// so Cargo consults crates.io instead of the vendored source directory.
struct TempWorkingDir(PathBuf);

impl TempWorkingDir {
    fn create() -> Result<Self, String> {
        let base = env::temp_dir();
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = base.join(format!("bitlock_update_{}_{}", pid, nanos));
        fs::create_dir_all(&dir)
            .map_err(|e| format!("failed to create temp directory '{}': {}", dir.display(), e))?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempWorkingDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn find_cargo_binary() -> String {
    env::var("CARGO").unwrap_or_else(|_| "cargo".to_string())
}

fn build_package_args(cmd: &mut Command) {
    for pkg in MANAGED_CRATES {
        cmd.arg("-p").arg(pkg);
    }
}

fn run_command_capture(cmd: &mut Command, label: &str) -> Result<String, String> {
    let output = cmd
        .output()
        .map_err(|e| format!("failed to spawn {}: {}", label, e))?;
    let mut combined = String::new();
    combined.push_str(&String::from_utf8_lossy(&output.stdout));
    if !combined.is_empty() && !combined.ends_with('\n') {
        combined.push('\n');
    }
    combined.push_str(&String::from_utf8_lossy(&output.stderr));
    if !output.status.success() {
        return Err(format!(
            "{} failed with status {}:\n{}",
            label, output.status, combined
        ));
    }
    Ok(combined)
}

fn confirm_prompt(prompt: &str) -> Result<bool, String> {
    print!("{}", prompt);
    io::stdout()
        .flush()
        .map_err(|e| format!("failed flushing stdout: {}", e))?;
    let stdin = io::stdin();
    let mut line = String::new();
    stdin
        .lock()
        .read_line(&mut line)
        .map_err(|e| format!("failed reading confirmation input: {}", e))?;
    let trimmed = line.trim().to_ascii_lowercase();
    Ok(trimmed == "y" || trimmed == "yes")
}

/// Entrypoint for `bitlock --update` / `bitlock update`.
pub fn run_update(args: &[String]) -> Result<(), String> {
    let opts = parse_update_args(args)?;
    if opts.show_help {
        print_update_usage();
        return Ok(());
    }

    println!("BitLock {} — dependency update check", BITLOCK_VERSION);
    for (name, ver) in current_compiled_versions() {
        println!("  {:<18} {}", name, ver);
    }

    let engine_dir = locate_engine_dir()?;
    let manifest_path = engine_dir.join("Cargo.toml");
    let vendor_dir = engine_dir.join("vendor");
    let cargo = find_cargo_binary();
    let tmp_cwd = TempWorkingDir::create()?;

    let mut dry_cmd = Command::new(&cargo);
    dry_cmd
        .current_dir(tmp_cwd.path())
        .arg("update")
        .arg("--dry-run")
        .arg("--manifest-path")
        .arg(&manifest_path);
    build_package_args(&mut dry_cmd);

    let dry_out = run_command_capture(&mut dry_cmd, "cargo update --dry-run")?;
    let updates = parse_cargo_update_dry_run(&dry_out);

    if updates.is_empty() {
        println!("\nAll managed crates are up to date (SemVer-compatible).");
        return Ok(());
    }

    println!("\nAvailable SemVer-compatible updates:\n");
    print!("{}", format_update_table(&updates));

    if opts.check_only {
        return Ok(());
    }

    if !opts.assume_yes {
        let proceed = confirm_prompt("\nUpdate these packages and rebuild? [y/N]: ")?;
        if !proceed {
            println!("Aborted; no files modified.");
            return Ok(());
        }
    }

    println!("\n[1/3] Updating Cargo.lock...");
    let mut upd_cmd = Command::new(&cargo);
    upd_cmd
        .current_dir(tmp_cwd.path())
        .arg("update")
        .arg("--manifest-path")
        .arg(&manifest_path);
    build_package_args(&mut upd_cmd);
    let _ = run_command_capture(&mut upd_cmd, "cargo update")?;

    println!("[2/3] Refreshing engine/vendor/...");
    let mut vendor_cmd = Command::new(&cargo);
    vendor_cmd
        .current_dir(tmp_cwd.path())
        .arg("vendor")
        .arg("--manifest-path")
        .arg(&manifest_path)
        .arg(&vendor_dir);
    let _ = run_command_capture(&mut vendor_cmd, "cargo vendor")?;

    println!("[3/3] Rebuilding release binaries offline...");
    let mut build_cmd = Command::new(&cargo);
    build_cmd
        .current_dir(&engine_dir)
        .arg("build")
        .arg("--release")
        .arg("--offline")
        .arg("--manifest-path")
        .arg(&manifest_path)
        .arg("--bins");
    let status = build_cmd
        .status()
        .map_err(|e| format!("failed to spawn cargo build: {}", e))?;
    if !status.success() {
        return Err(format!("offline release rebuild failed with status {}", status));
    }

    println!("Update complete.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_update_args_supports_check_and_yes() {
        let opts = parse_update_args(&["--check".to_string()]).unwrap();
        assert!(opts.check_only && !opts.assume_yes && !opts.show_help);

        let opts = parse_update_args(&["-y".to_string()]).unwrap();
        assert!(opts.assume_yes && !opts.check_only);

        let opts = parse_update_args(&["--update".to_string(), "--yes".to_string()]).unwrap();
        assert!(opts.assume_yes);

        assert!(parse_update_args(&["--bogus".to_string()]).is_err());
    }

    #[test]
    fn parse_cargo_update_dry_run_classic_and_notes() {
        let sample = "\
    Updating crates.io index
    Updating tokenizers v1.0.0 -> v1.0.2
    Updating minijinja v3.1.0 -> v3.1.3 (available: v3.2.0)
    Updating serde_json v1.0.130 -> v1.0.135
    Locking minijinja-contrib v3.1.0 -> v3.1.3
warning: aborting update due to dry run
";
        let updates = parse_cargo_update_dry_run(sample);
        assert_eq!(updates.len(), 3);
        assert_eq!(
            updates[0],
            PackageUpdate {
                name: "tokenizers".to_string(),
                current: "1.0.0".to_string(),
                latest: "1.0.2".to_string(),
                note: None,
            }
        );
        assert_eq!(
            updates[1],
            PackageUpdate {
                name: "minijinja".to_string(),
                current: "3.1.0".to_string(),
                latest: "3.1.3".to_string(),
                note: Some("available: v3.2.0".to_string()),
            }
        );
        assert_eq!(
            updates[2],
            PackageUpdate {
                name: "minijinja-contrib".to_string(),
                current: "3.1.0".to_string(),
                latest: "3.1.3".to_string(),
                note: None,
            }
        );
    }

    #[test]
    fn parse_cargo_update_dry_run_up_to_date_is_empty() {
        let sample = "    Updating crates.io index\nnote: pass `--verbose` to see unchanged dependencies\n";
        assert!(parse_cargo_update_dry_run(sample).is_empty());
    }

    #[test]
    fn parse_cargo_update_dry_run_ignores_noop_same_version() {
        let sample = "    Updating tokenizers v1.0.0 -> v1.0.0\n";
        assert!(parse_cargo_update_dry_run(sample).is_empty());
    }

    #[test]
    fn format_update_table_aligns_columns() {
        let updates = vec![
            PackageUpdate {
                name: "tokenizers".to_string(),
                current: "1.0.0".to_string(),
                latest: "1.0.1".to_string(),
                note: None,
            },
            PackageUpdate {
                name: "minijinja-contrib".to_string(),
                current: "3.1.0".to_string(),
                latest: "3.1.2".to_string(),
                note: Some("available: v4.0.0".to_string()),
            },
        ];
        let table = format_update_table(&updates);
        assert!(table.contains("package           | current | latest"));
        assert!(table.contains("tokenizers        | 1.0.0   | 1.0.1"));
        assert!(table.contains("minijinja-contrib | 3.1.0   | 3.1.2   (available: v4.0.0)"));
    }

    #[test]
    fn locate_engine_dir_finds_manifest() {
        let dir = locate_engine_dir().expect("should locate engine/");
        assert!(dir.join("Cargo.toml").is_file());
    }
}

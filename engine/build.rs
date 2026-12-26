// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Build script exposing compile-time vendored dependency versions from `Cargo.lock` for
//! `bitlock --update` and `GET /api/status`.
//!
//! Pure `std` with zero external build dependencies and cross-OS path handling.

use std::env;
use std::fs;
use std::path::PathBuf;

fn extract_lock_version(lock_text: &str, crate_name: &str) -> Option<String> {
    let mut in_matching_pkg = false;
    let target_name_line = format!("name = \"{}\"", crate_name);
    for raw_line in lock_text.lines() {
        let line = raw_line.trim();
        if line == "[[package]]" {
            in_matching_pkg = false;
            continue;
        }
        if line == target_name_line {
            in_matching_pkg = true;
            continue;
        }
        if in_matching_pkg {
            if let Some(rest) = line.strip_prefix("version = \"") {
                if let Some(ver) = rest.strip_suffix('"') {
                    return Some(ver.to_string());
                }
            }
        }
    }
    None
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    let version_path = manifest_dir.join("..").join("VERSION");
    println!("cargo:rerun-if-changed={}", version_path.display());
    let bitlock_version = fs::read_to_string(&version_path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.0.0".to_string()));
    println!("cargo:rustc-env=BITLOCK_VERSION={}", bitlock_version);

    let lock_path = manifest_dir.join("Cargo.lock");
    println!("cargo:rerun-if-changed={}", lock_path.display());

    let lock_text = fs::read_to_string(&lock_path).unwrap_or_default();
    for (pkg, env_key) in [
        ("tokenizers", "BITLOCK_DEP_TOKENIZERS_VERSION"),
        ("minijinja", "BITLOCK_DEP_MINIJINJA_VERSION"),
        (
            "minijinja-contrib",
            "BITLOCK_DEP_MINIJINJA_CONTRIB_VERSION",
        ),
    ] {
        let ver = extract_lock_version(&lock_text, pkg).unwrap_or_else(|| "unknown".to_string());
        println!("cargo:rustc-env={}={}", env_key, ver);
    }
}

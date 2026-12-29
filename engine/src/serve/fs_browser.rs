// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Cross-OS host filesystem directory browser for `bitlock --serve` (`GET /api/browse-dirs`).
//!
//! Works uniformly across Linux, macOS, Windows, and Android (including Termux and LAN/phone
//! browsers) using pure `std::fs` and `std::path` without external GUI tools or OS-specific crates.
//!
//! Used by: `crate::serve::openai_api::router`, `crate::cli::serve::{engine, preferences_and_vram}`,
//! `crate::serve::model_metadata`.
//! Calls: `std::env`, `std::fs`, `std::path`, `serde_json`.

use serde_json::{json, Value};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf, MAIN_SEPARATOR};

/// Maximum subdirectory entries returned in a single `/api/browse-dirs` response.
pub const MAX_BROWSE_ENTRIES: usize = 1000;

/// Strip the Windows extended-length verbatim path prefix (`\\?\` or `\\?\UNC\`) so canonicalized
/// paths display cleanly and round-trip across UI inputs and CLI flags.
///
/// Used by: `browse_directories`, `crate::cli::serve::engine`, `crate::serve::model_metadata`.
/// Calls: `strip_windows_verbatim_str`.
pub fn strip_windows_verbatim_prefix(path: &Path) -> PathBuf {
    let raw = path.to_string_lossy();
    let stripped = strip_windows_verbatim_str(&raw);
    if stripped.len() == raw.len() {
        path.to_path_buf()
    } else {
        PathBuf::from(stripped)
    }
}

/// Pure string helper removing Windows `\\?\` and `\\?\UNC\` prefixes (testable on every OS).
pub fn strip_windows_verbatim_str(raw: &str) -> String {
    if let Some(unc_rest) = raw
        .strip_prefix(r"\\?\UNC\")
        .or_else(|| raw.strip_prefix(r"\\?\unc\"))
    {
        return format!(r"\\{}", unc_rest);
    }
    if let Some(rest) = raw.strip_prefix(r"\\?\") {
        return rest.to_string();
    }
    raw.to_string()
}

/// Return `true` when `path` is a Windows drive root such as `C:`, `C:\`, or `C:/`.
pub fn is_windows_drive_root(path: &str) -> bool {
    let b = path.as_bytes();
    match b.len() {
        2 => b[0].is_ascii_alphabetic() && b[1] == b':',
        3 => b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/'),
        _ => false,
    }
}

/// Normalize a user-provided directory path string for either Windows or POSIX semantics.
///
/// - Strips surrounding whitespace and Windows `\\?\` verbatim prefixes.
/// - On Windows, turns bare drive specs (`"C:"`) into `"C:\\"` and normalizes `'/'` to `'\\'`.
/// - On POSIX, collapses trailing redundant `'/'` while preserving root `"/"`.
pub fn normalize_browse_input(raw: &str, is_windows: bool) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if is_windows {
        let no_verbatim = strip_windows_verbatim_str(trimmed);
        let with_bs = no_verbatim.replace('/', "\\");
        let bytes = with_bs.as_bytes();
        if bytes.len() == 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
            return format!("{}\\", with_bs);
        }
        if is_windows_drive_root(&with_bs) {
            return format!("{}:\\", (bytes[0] as char).to_ascii_uppercase());
        }
        let stripped = with_bs.trim_end_matches('\\');
        if is_windows_drive_root(stripped) {
            return format!("{}:\\", (stripped.as_bytes()[0] as char).to_ascii_uppercase());
        }
        if stripped.is_empty() {
            return String::new();
        }
        stripped.to_string()
    } else {
        if trimmed == "/" {
            return "/".to_string();
        }
        let stripped = trimmed.trim_end_matches('/');
        if stripped.is_empty() {
            "/".to_string()
        } else {
            stripped.to_string()
        }
    }
}

/// Compute the parent directory path string for cross-OS navigation.
///
/// - On Windows: a drive root (`C:\`) navigates up to `Some("")` (the virtual drive list),
///   while `""` itself has `None`.
/// - On POSIX: `"/"` has `None`, and `"/foo"` navigates up to `Some("/")`.
pub fn compute_parent_path(path: &str, is_windows: bool) -> Option<String> {
    let norm = normalize_browse_input(path, is_windows);
    if norm.is_empty() {
        return None;
    }
    if is_windows {
        if is_windows_drive_root(&norm) {
            return Some(String::new());
        }
        // Handle UNC share root `\\server\share` -> virtual root `""`.
        if let Some(unc_body) = norm.strip_prefix(r"\\") {
            let parts: Vec<&str> = unc_body.split('\\').filter(|p| !p.is_empty()).collect();
            if parts.len() <= 2 {
                return Some(String::new());
            }
            return Some(format!(r"\\{}", parts[..parts.len() - 1].join("\\")));
        }
        let idx = norm.rfind('\\')?;
        let head = &norm[..idx];
        if head.is_empty() {
            return Some(String::new());
        }
        if is_windows_drive_root(head) {
            return Some(format!("{}\\", head));
        }
        Some(head.to_string())
    } else {
        if norm == "/" {
            return None;
        }
        match norm.rfind('/') {
            Some(0) => Some("/".to_string()),
            Some(idx) => Some(norm[..idx].to_string()),
            None => None,
        }
    }
}

fn non_empty_env_dir(key: &str) -> Option<PathBuf> {
    let val = std::env::var_os(key)?;
    if val.is_empty() {
        return None;
    }
    let p = PathBuf::from(val);
    if p.is_dir() {
        Some(p)
    } else {
        None
    }
}

fn canonical_clean(path: &Path) -> PathBuf {
    let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    strip_windows_verbatim_prefix(&canon)
}

#[cfg(target_os = "windows")]
fn enumerate_windows_drives() -> Vec<PathBuf> {
    let mut drives = Vec::new();
    for letter in b'A'..=b'Z' {
        let p = PathBuf::from(format!("{}:\\", letter as char));
        if p.is_dir() {
            drives.push(p);
        }
    }
    drives
}

fn user_home_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        non_empty_env_dir("USERPROFILE").or_else(|| {
            let drive = std::env::var_os("HOMEDRIVE")?;
            let path = std::env::var_os("HOMEPATH")?;
            let mut joined = PathBuf::from(drive);
            joined.push(path);
            if joined.is_dir() {
                Some(joined)
            } else {
                None
            }
        })
    }
    #[cfg(not(target_os = "windows"))]
    {
        non_empty_env_dir("HOME")
    }
}

fn collect_quick_roots() -> Vec<Value> {
    let mut roots: Vec<Value> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    let mut push_root = |label: &str, path_str: String| {
        let key = if cfg!(target_os = "windows") {
            path_str.to_ascii_lowercase()
        } else {
            path_str.clone()
        };
        if seen.insert(key) {
            roots.push(json!({
                "label": label,
                "path": path_str,
            }));
        }
    };

    if let Some(home) = user_home_dir() {
        let clean = canonical_clean(&home);
        push_root("Home", clean.to_string_lossy().into_owned());
    }

    if let Ok(cwd) = std::env::current_dir() {
        if cwd.is_dir() {
            let clean = canonical_clean(&cwd);
            push_root("Working Dir", clean.to_string_lossy().into_owned());
        }
    }

    #[cfg(target_os = "windows")]
    {
        push_root("Drives", String::new());
        for drv in enumerate_windows_drives() {
            let s = drv.to_string_lossy().into_owned();
            let lbl = s.trim_end_matches('\\').to_string();
            push_root(&lbl, s);
        }
    }

    #[cfg(target_os = "macos")]
    {
        let vols = Path::new("/Volumes");
        if vols.is_dir() {
            push_root("Volumes", "/Volumes".to_string());
        }
        push_root("Root", "/".to_string());
    }

    #[cfg(target_os = "android")]
    {
        if let Some(ext) = non_empty_env_dir("EXTERNAL_STORAGE") {
            let clean = canonical_clean(&ext);
            push_root("Storage", clean.to_string_lossy().into_owned());
        } else {
            let emulated = Path::new("/storage/emulated/0");
            if emulated.is_dir() {
                push_root("Storage", "/storage/emulated/0".to_string());
            }
        }
        if let Some(prefix) = non_empty_env_dir("PREFIX") {
            let clean = canonical_clean(&prefix);
            push_root("Termux", clean.to_string_lossy().into_owned());
        }
        push_root("Root", "/".to_string());
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "android")))]
    {
        push_root("Root", "/".to_string());
    }

    roots
}

fn dir_safetensors_info(dir: &Path) -> (bool, usize, Option<String>, Vec<String>, bool) {
    let Ok(rd) = fs::read_dir(dir) else {
        return (false, 0, None, Vec::new(), false);
    };
    let mut count = 0usize;
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_file()
            && p.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
        {
            count += 1;
        }
    }
    if count == 0 {
        return (false, 0, None, Vec::new(), false);
    }
    match crate::serve::model_metadata::ModelMetadata::inspect_checkpoint(dir) {
        Ok(meta) => (
            true,
            count,
            Some(meta.source_dtype),
            meta.source_dtypes,
            meta.quant.is_quantized,
        ),
        Err(_) => (true, count, None, Vec::new(), false),
    }
}

fn direct_safetensors_files(
    dir: &Path,
    dir_dtype: Option<&str>,
    dir_dtypes: &[String],
    dir_is_quant: bool,
) -> Vec<Value> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<(String, PathBuf, u64)> = Vec::new();
    for entry in rd.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        if !p
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
        {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
        files.push((name, strip_windows_verbatim_prefix(&p), size));
    }
    files.sort_by(|(a, _, _), (b, _, _)| {
        a.to_ascii_lowercase()
            .cmp(&b.to_ascii_lowercase())
            .then_with(|| a.cmp(b))
    });
    files
        .into_iter()
        .map(|(name, path, size_bytes)| {
            json!({
                "name": name,
                "path": path.to_string_lossy(),
                "size_bytes": size_bytes,
                "dtype": dir_dtype,
                "dtypes": dir_dtypes,
                "is_quantized": dir_is_quant,
            })
        })
        .collect()
}

/// Recursively scan subfolders under `requested` for directories containing `.safetensors` files,
/// returning compact metadata with one-time detected `dtype` and `is_quantized` flags.
///
/// Bounded safely (max depth 6, max visited dirs 2000, max detected models 200, skipping symlinks)
/// so scanning large drives stays fast and responsive.
pub fn scan_safetensors_recursive(requested: &str, show_hidden: bool) -> Result<Value, String> {
    const MAX_DEPTH: usize = 6;
    const MAX_VISITED: usize = 2000;
    const MAX_RESULTS: usize = 200;

    let is_windows = cfg!(target_os = "windows");
    let norm = normalize_browse_input(requested, is_windows);
    let root_cand = PathBuf::from(&norm);
    if !root_cand.is_dir() {
        return Err(format!("directory does not exist: '{}'", root_cand.display()));
    }
    let root = canonical_clean(&root_cand);

    let mut stack: Vec<(PathBuf, usize)> = vec![(root.clone(), 0)];
    let mut visited = 0usize;
    let mut truncated = false;
    let mut results: Vec<Value> = Vec::new();
    let mut seen_paths: HashSet<String> = HashSet::new();

    while let Some((dir, depth)) = stack.pop() {
        if visited >= MAX_VISITED || results.len() >= MAX_RESULTS {
            truncated = true;
            break;
        }
        visited += 1;

        let (has_st, st_count, dtype, dtypes, is_quant) = dir_safetensors_info(&dir);
        if has_st {
            let path_str = dir.to_string_lossy().into_owned();
            let seen_key = if is_windows {
                path_str.to_ascii_lowercase()
            } else {
                path_str.clone()
            };
            if seen_paths.insert(seen_key) {
                let rel = dir
                    .strip_prefix(&root)
                    .ok()
                    .and_then(|p| {
                        let s = p.to_string_lossy().into_owned();
                        if s.is_empty() { None } else { Some(s) }
                    })
                    .unwrap_or_else(|| {
                        dir.file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| path_str.clone())
                    });
                let name = dir
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path_str.clone());
                results.push(json!({
                    "name": name,
                    "path": path_str,
                    "relative_path": rel,
                    "safetensors_count": st_count,
                    "dtype": dtype,
                    "dtypes": dtypes,
                    "is_quantized": is_quant,
                }));
            }
            // Don't recurse past a model checkpoint folder into shard/cache subdirs.
            continue;
        }

        if depth >= MAX_DEPTH {
            continue;
        }
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        let mut children: Vec<PathBuf> = Vec::new();
        for entry in rd.flatten() {
            let fname = entry.file_name().to_string_lossy().into_owned();
            if !show_hidden && fname.starts_with('.') {
                continue;
            }
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_dir() && !ft.is_symlink() {
                children.push(strip_windows_verbatim_prefix(&entry.path()));
            }
        }
        children.sort_by(|a, b| {
            b.to_string_lossy()
                .to_ascii_lowercase()
                .cmp(&a.to_string_lossy().to_ascii_lowercase())
        });
        for child in children {
            stack.push((child, depth + 1));
        }
    }

    results.sort_by(|a, b| {
        let ra = a.get("relative_path").and_then(Value::as_str).unwrap_or("");
        let rb = b.get("relative_path").and_then(Value::as_str).unwrap_or("");
        ra.to_ascii_lowercase().cmp(&rb.to_ascii_lowercase())
    });

    Ok(json!({
        "root_path": root.to_string_lossy(),
        "visited_dirs": visited,
        "truncated": truncated,
        "results": results,
    }))
}

/// Find the nearest existing directory starting from `candidate` (checking `candidate`, its parent
/// if it is a file, or walking up ancestors if the path does not exist yet).
fn resolve_nearest_existing_dir(candidate: &Path) -> Option<PathBuf> {
    if candidate.is_dir() {
        return Some(candidate.to_path_buf());
    }
    let mut cur = candidate.parent();
    while let Some(p) = cur {
        if p.as_os_str().is_empty() {
            break;
        }
        if p.is_dir() {
            return Some(p.to_path_buf());
        }
        cur = p.parent();
    }
    None
}

fn default_start_dir() -> Option<PathBuf> {
    if let Some(home) = user_home_dir() {
        return Some(home);
    }
    if let Ok(cwd) = std::env::current_dir() {
        if cwd.is_dir() {
            return Some(cwd);
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let root = PathBuf::from("/");
        if root.is_dir() {
            return Some(root);
        }
    }
    None
}

/// Browse host directories at `requested` (or OS default start directory when `None`), returning
/// JSON suitable for the browser directory-picker modal across Linux, macOS, Windows, and Android.
///
/// When `exact` is `false` and `requested` does not exist yet (for example a suggested
/// `<model>-bitlock` output directory before quantization starts), walks up to the nearest existing
/// ancestor directory and populates `"notice"`. When `exact` is `true`, returns `Err` if the target
/// directory does not exist.
pub fn browse_directories(
    requested: Option<&str>,
    show_hidden: bool,
    exact: bool,
) -> Result<Value, String> {
    let is_windows = cfg!(target_os = "windows");
    let roots = collect_quick_roots();
    let sep = MAIN_SEPARATOR.to_string();

    // Virtual Windows drive list when explicitly navigating above a drive root (`path=""`).
    #[cfg(target_os = "windows")]
    if matches!(requested, Some("")) {
        let entries: Vec<Value> = enumerate_windows_drives()
            .into_iter()
            .map(|drv| {
                let s = drv.to_string_lossy().into_owned();
                json!({
                    "name": s,
                    "path": s,
                    "has_safetensors": false,
                })
            })
            .collect();
        return Ok(json!({
            "platform": std::env::consts::OS,
            "separator": sep,
            "current_path": "",
            "display_path": "Drives",
            "parent_path": Value::Null,
            "can_select_current": false,
            "show_hidden": show_hidden,
            "truncated": false,
            "notice": Value::Null,
            "roots": roots,
            "entries": entries,
        }));
    }

    let mut notice: Option<String> = None;
    let target_dir: PathBuf = match requested.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => {
            let norm = normalize_browse_input(raw, is_windows);
            let cand = PathBuf::from(&norm);
            if cand.is_dir() {
                cand
            } else if exact {
                return Err(format!("directory does not exist: '{}'", cand.display()));
            } else if let Some(ancestor) = resolve_nearest_existing_dir(&cand) {
                notice = Some(format!(
                    "'{}' does not exist yet; showing nearest parent folder.",
                    raw
                ));
                ancestor
            } else if let Some(fallback) = default_start_dir() {
                notice = Some(format!(
                    "'{}' was not found; showing default folder.",
                    raw
                ));
                fallback
            } else {
                return Err(format!("directory does not exist: '{}'", cand.display()));
            }
        }
        None => match default_start_dir() {
            Some(dir) => dir,
            None => {
                #[cfg(target_os = "windows")]
                {
                    return browse_directories(Some(""), show_hidden, false);
                }
                #[cfg(not(target_os = "windows"))]
                {
                    return Err("could not determine a readable starting directory".to_string());
                }
            }
        },
    };

    let clean_dir = canonical_clean(&target_dir);
    let current_path = clean_dir.to_string_lossy().into_owned();
    let parent_path = compute_parent_path(&current_path, is_windows);

    let rd = fs::read_dir(&clean_dir)
        .map_err(|e| format!("cannot read directory '{}': {}", clean_dir.display(), e))?;

    let mut subdirs: Vec<(String, PathBuf)> = Vec::new();
    for entry in rd.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !show_hidden && name.starts_with('.') {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            subdirs.push((name, path));
        }
    }

    subdirs.sort_by(|(a, _), (b, _)| {
        a.to_ascii_lowercase()
            .cmp(&b.to_ascii_lowercase())
            .then_with(|| a.cmp(b))
    });

    let (_cur_has_st, _cur_st_count, cur_dtype, cur_dtypes, cur_is_quant) = dir_safetensors_info(&clean_dir);
    let safetensors_files = direct_safetensors_files(&clean_dir, cur_dtype.as_deref(), &cur_dtypes, cur_is_quant);

    let truncated = subdirs.len() > MAX_BROWSE_ENTRIES;
    let entries: Vec<Value> = subdirs
        .into_iter()
        .take(MAX_BROWSE_ENTRIES)
        .map(|(name, path)| {
            let clean_child = strip_windows_verbatim_prefix(&path);
            let (has_st, st_count, dtype, dtypes, is_quant) = dir_safetensors_info(&clean_child);
            json!({
                "name": name,
                "path": clean_child.to_string_lossy(),
                "has_safetensors": has_st,
                "safetensors_count": st_count,
                "dtype": dtype,
                "dtypes": dtypes,
                "is_quantized": is_quant,
            })
        })
        .collect();

    Ok(json!({
        "platform": std::env::consts::OS,
        "separator": sep,
        "current_path": current_path,
        "display_path": current_path,
        "parent_path": parent_path,
        "can_select_current": true,
        "show_hidden": show_hidden,
        "truncated": truncated,
        "notice": notice,
        "roots": roots,
        "entries": entries,
        "safetensors_files": safetensors_files,
        "current_dtype": cur_dtype,
        "current_dtypes": cur_dtypes,
        "current_is_quantized": cur_is_quant,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_windows_verbatim_prefixes_cleanly() {
        assert_eq!(strip_windows_verbatim_str(r"\\?\C:\models\qwen"), r"C:\models\qwen");
        assert_eq!(strip_windows_verbatim_str(r"\\?\UNC\nas\models"), r"\\nas\models");
        assert_eq!(strip_windows_verbatim_str("/data/models"), "/data/models");
    }

    #[test]
    fn normalizes_and_navigates_windows_paths_and_drive_roots() {
        assert_eq!(normalize_browse_input("c:", true), "c:\\");
        assert_eq!(normalize_browse_input("C:/models/qwen/", true), r"C:\models\qwen");
        assert_eq!(normalize_browse_input(r"\\?\D:\checkpoints\", true), r"D:\checkpoints");

        assert_eq!(
            compute_parent_path(r"C:\models\qwen", true),
            Some(r"C:\models".to_string())
        );
        assert_eq!(
            compute_parent_path(r"C:\models", true),
            Some(r"C:\".to_string())
        );
        assert_eq!(
            compute_parent_path(r"C:\", true),
            Some(String::new())
        );
        assert_eq!(compute_parent_path("", true), None);
        assert_eq!(
            compute_parent_path(r"\\nas\share\models", true),
            Some(r"\\nas\share".to_string())
        );
        assert_eq!(
            compute_parent_path(r"\\nas\share", true),
            Some(String::new())
        );
    }

    #[test]
    fn normalizes_and_navigates_posix_paths() {
        assert_eq!(normalize_browse_input("/data/models/", false), "/data/models");
        assert_eq!(normalize_browse_input("/", false), "/");
        assert_eq!(
            compute_parent_path("/data/models/qwen", false),
            Some("/data/models".to_string())
        );
        assert_eq!(compute_parent_path("/data", false), Some("/".to_string()));
        assert_eq!(compute_parent_path("/", false), None);
    }

    #[test]
    fn browse_directories_lists_subdirs_respects_hidden_and_walks_up_missing_output() {
        let base = std::env::temp_dir().join(format!(
            "bitlock_fs_browser_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let alpha = base.join("alpha_model");
        let beta = base.join("BetaDir");
        let hidden = base.join(".hidden_dir");
        fs::create_dir_all(&alpha).unwrap();
        fs::create_dir_all(&beta).unwrap();
        fs::create_dir_all(&hidden).unwrap();
        fs::write(alpha.join("model.safetensors"), b"stub").unwrap();
        fs::write(base.join("plain_file.txt"), b"hello").unwrap();

        let res = browse_directories(Some(&base.to_string_lossy()), false, true).unwrap();
        assert_eq!(res["can_select_current"], true);
        let entries = res["entries"].as_array().unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0]["name"], "alpha_model");
        assert_eq!(entries[0]["has_safetensors"], true);
        assert_eq!(entries[1]["name"], "BetaDir");
        assert_eq!(entries[1]["has_safetensors"], false);

        let res_hidden = browse_directories(Some(&base.to_string_lossy()), true, true).unwrap();
        assert_eq!(res_hidden["entries"].as_array().unwrap().len(), 3);

        // Non-existent suggested output path walks up cleanly when exact=false, fails when exact=true.
        let future_out = base.join("new_model-bitlock");
        let walked = browse_directories(Some(&future_out.to_string_lossy()), false, false).unwrap();
        assert!(walked["notice"].as_str().is_some());
        assert_eq!(
            PathBuf::from(walked["current_path"].as_str().unwrap()),
            canonical_clean(&base)
        );
        assert!(browse_directories(Some(&future_out.to_string_lossy()), false, true).is_err());

        let _ = fs::remove_dir_all(&base);
    }
}

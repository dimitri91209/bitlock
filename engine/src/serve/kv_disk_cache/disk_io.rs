// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Cross-OS positional file I/O, copy-on-write prefix cloning, and binary span serialization.
//!
//! Wraps `crate::common::positioned_io` for offset-addressed reads/writes, uses Linux
//! `copy_file_range` with chunked fallback for CoW slot forks, and encodes/decodes
//! `tokens.bin` and `images.bin` payloads with prefix CRC verification.
//!
//! Used by: `crate::serve::kv_disk_cache::{manager, persistence, worker}`.
//! Calls: `crate::common::positioned_io`, `crate::serve::kv_disk_cache::format`.

use super::format::{crc32c, CkptImgSpan, KvGeometry, CKPT_TOK_BYTES};
use crate::common::positioned_io::{read_exact_at, write_all_at};
use std::fs::{self, File, OpenOptions};
use std::path::Path;

// ---- Cross-OS positional file I/O (delegated to `crate::common::positioned_io`) ----------------

pub(super) fn pwrite_all_file(path: &Path, offset: u64, data: &[u8]) -> std::io::Result<()> {
    let file = OpenOptions::new().write(true).create(true).open(path)?;
    write_all_at(&file, offset, data)?;
    file.sync_all()
}

pub(super) fn pread_range_file(path: &Path, offset: u64, dst: &mut [u8]) -> std::io::Result<()> {
    let file = File::open(path)?;
    read_exact_at(&file, offset, dst)
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn try_copy_file_range(src: &File, dst: &File, mut src_off: i64, mut dst_off: i64, len: usize) -> Option<usize> {
    use std::os::unix::io::AsRawFd;
    extern "C" {
        fn copy_file_range(
            fd_in: i32,
            off_in: *mut i64,
            fd_out: i32,
            off_out: *mut i64,
            len: usize,
            flags: u32,
        ) -> isize;
    }
    let n = unsafe {
        copy_file_range(
            src.as_raw_fd(),
            &mut src_off,
            dst.as_raw_fd(),
            &mut dst_off,
            len,
            0,
        )
    };
    if n > 0 { Some(n as usize) } else { None }
}

pub(super) fn clone_file_prefix(src_path: &Path, dst_path: &Path, bytes: u64, chunk_bytes: usize) -> std::io::Result<()> {
    let src = File::open(src_path)?;
    let dst = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(dst_path)?;
    let step = chunk_bytes.max(64 * 1024);
    let mut done = 0u64;
    let mut scratch = Vec::new();
    while done < bytes {
        let want = (bytes - done).min(step as u64) as usize;
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        if let Some(copied) = try_copy_file_range(&src, &dst, done as i64, done as i64, want) {
            done += copied as u64;
            continue;
        }
        scratch.resize(want, 0);
        read_exact_at(&src, done, &mut scratch)?;
        write_all_at(&dst, done, &scratch)?;
        done += want as u64;
    }
    dst.sync_all()
}

pub(super) fn encode_token_ids(ids: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ids.len() * CKPT_TOK_BYTES);
    for &id in ids {
        out.extend_from_slice(&id.to_le_bytes());
    }
    out
}

pub(super) fn decode_token_ids(bytes: &[u8]) -> Vec<u32> {
    let count = bytes.len() / CKPT_TOK_BYTES;
    let mut ids = Vec::with_capacity(count);
    for chunk in bytes[..count * CKPT_TOK_BYTES].chunks_exact(4) {
        ids.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    ids
}

pub(super) fn read_images_bin(path: &Path) -> Vec<CkptImgSpan> {
    let Ok(raw) = fs::read(path) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(raw.len() / 16);
    for chunk in raw.chunks_exact(16) {
        out.push(CkptImgSpan {
            cell: i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            n_tok: i32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
            hash: u64::from_le_bytes([
                chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14],
                chunk[15],
            ]),
        });
    }
    out
}

pub(super) fn write_images_bin(path: &Path, imgs: &[CkptImgSpan]) -> std::io::Result<()> {
    if imgs.is_empty() {
        let _ = fs::remove_file(path);
        return Ok(());
    }
    let mut buf = Vec::with_capacity(imgs.len() * 16);
    for sp in imgs {
        buf.extend_from_slice(&sp.cell.to_le_bytes());
        buf.extend_from_slice(&sp.n_tok.to_le_bytes());
        buf.extend_from_slice(&sp.hash.to_le_bytes());
    }
    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;
    write_all_at(&file, 0, &buf)?;
    file.set_len(buf.len() as u64)?;
    file.sync_all()
}

pub(super) fn sync_dir_if_supported(dir: &Path) {
    #[cfg(unix)]
    {
        if let Ok(d) = File::open(dir) {
            let _ = d.sync_all();
        }
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
    }
}

pub(super) fn crc_prefix_on_disk(
    slot_dir: &Path,
    geometry: &KvGeometry,
    prefix_len: usize,
) -> Option<(u32, u32)> {
    if prefix_len == 0 {
        return Some((0, 0));
    }
    let rec_bytes = geometry.tok_record_bytes()?;
    let need_kv = (prefix_len as u64).checked_mul(rec_bytes as u64)?;
    let need_tok = (prefix_len as u64).checked_mul(CKPT_TOK_BYTES as u64)?;

    let kv_path = slot_dir.join("kv_stream.bin");
    let tok_path = slot_dir.join("tokens.bin");
    if fs::metadata(&kv_path).ok()?.len() < need_kv
        || fs::metadata(&tok_path).ok()?.len() < need_tok
    {
        return None;
    }

    let kv_file = File::open(&kv_path).ok()?;
    let chunk_tokens = geometry.chunk_tokens();
    let mut kv_crc = 0u32;
    let mut buf = Vec::new();
    let mut base = 0usize;
    while base < prefix_len {
        let hi = (base + chunk_tokens).min(prefix_len);
        let want = (hi - base) * rec_bytes;
        buf.resize(want, 0);
        let off = (base as u64) * (rec_bytes as u64);
        read_exact_at(&kv_file, off, &mut buf).ok()?;
        kv_crc = crc32c(&buf, kv_crc);
        base = hi;
    }

    let tok_file = File::open(&tok_path).ok()?;
    buf.resize(need_tok as usize, 0);
    read_exact_at(&tok_file, 0, &mut buf).ok()?;
    let tok_crc = crc32c(&buf, 0);
    Some((kv_crc, tok_crc))
}


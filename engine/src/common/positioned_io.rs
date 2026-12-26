// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Cross-OS positional file I/O helpers using pure Rust `std` (`0` external crates, `0` `unsafe`).
//!
//! Uses `std::os::unix::fs::FileExt` (`read_at` / `write_at`) on Unix,
//! `std::os::windows::fs::FileExt` (`seek_read` / `seek_write`) on Windows, and a
//! `try_clone + seek + read_exact/write_all` fallback on all other targets.
//!
//! Used by: `crate::serve::kv_disk_cache`, `crate::next_gen_codec` (streaming ingest/verify),
//! `crate::next_gen_runtime::ple_reader`, and `crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::disk_expert_source`.
//! Calls: Rust `std::fs::File` and target-native `FileExt` only.

use std::fs::File;
use std::io;

/// Write all bytes of `data` to `file` starting at byte `offset` without mutating the shared cursor
/// on Unix/Windows. Loops until the entire slice is written or returns `WriteZero` on a zero-byte write.
pub fn write_all_at(file: &File, offset: u64, data: &[u8]) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let mut written_total = 0usize;
        while written_total < data.len() {
            let chunk_off = offset.checked_add(written_total as u64).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "positional write offset overflow")
            })?;
            let written = file.write_at(&data[written_total..], chunk_off)?;
            if written == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "short positional write",
                ));
            }
            written_total += written;
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut written_total = 0usize;
        while written_total < data.len() {
            let chunk_off = offset.checked_add(written_total as u64).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "positional write offset overflow")
            })?;
            let written = file.seek_write(&data[written_total..], chunk_off)?;
            if written == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "short positional write",
                ));
            }
            written_total += written;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut cloned = file.try_clone()?;
        cloned.seek(SeekFrom::Start(offset))?;
        cloned.write_all(data)
    }
}

/// Read exactly `dst.len()` bytes from `file` starting at byte `offset` without mutating the shared
/// cursor on Unix/Windows. Loops until `dst` is full or returns `UnexpectedEof` on a short read.
pub fn read_exact_at(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let mut read_total = 0usize;
        while read_total < dst.len() {
            let chunk_off = offset.checked_add(read_total as u64).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "positional read offset overflow")
            })?;
            let n = file.read_at(&mut dst[read_total..], chunk_off)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short positional read",
                ));
            }
            read_total += n;
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut read_total = 0usize;
        while read_total < dst.len() {
            let chunk_off = offset.checked_add(read_total as u64).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "positional read offset overflow")
            })?;
            let n = file.seek_read(&mut dst[read_total..], chunk_off)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short positional read",
                ));
            }
            read_total += n;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut cloned = file.try_clone()?;
        cloned.seek(SeekFrom::Start(offset))?;
        cloned.read_exact(dst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;
    use std::sync::Arc;
    use std::thread;

    fn temp_test_path(label: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::path::PathBuf::from("/dev/shm/bitlock_ephemeral_qwen4impl_posio");
        let _ = std::fs::create_dir_all(&dir);
        dir.join(format!("{}_{}_{}.bin", label, std::process::id(), nanos))
    }

    #[test]
    fn positional_write_read_multi_offset_and_eof() {
        let path = temp_test_path("multi_offset");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .expect("create temp file");

        let pattern_a = [0x11u8, 0x22, 0x33, 0x44, 0x55];
        let pattern_b = [0xAAu8, 0xBB, 0xCC, 0xDD];
        write_all_at(&file, 0, &pattern_a).expect("write at 0");
        write_all_at(&file, 1024, &pattern_b).expect("write at 1024");

        let mut out_b = [0u8; 4];
        let mut out_a = [0u8; 5];
        read_exact_at(&file, 1024, &mut out_b).expect("read at 1024");
        read_exact_at(&file, 0, &mut out_a).expect("read at 0");
        assert_eq!(out_a, pattern_a);
        assert_eq!(out_b, pattern_b);

        // Short read beyond EOF must return UnexpectedEof.
        let mut short_buf = [0u8; 8];
        let err = read_exact_at(&file, 1024, &mut short_buf).expect_err("expected EOF");
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);

        // Empty slice at any valid offset is a no-op.
        let mut empty = [];
        read_exact_at(&file, 1028, &mut empty).expect("empty read");
        write_all_at(&file, 1028, &empty).expect("empty write");

        drop(file);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn positional_read_concurrent_per_worker_handles() {
        let path = temp_test_path("concurrent");
        let total_len = 64usize * 256usize;
        let payload: Vec<u8> = (0..total_len).map(|i| (i.wrapping_mul(37) ^ (i >> 3)) as u8).collect();
        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .expect("create concurrent file");
        write_all_at(&file, 0, &payload).expect("seed payload");
        drop(file);

        let expected = Arc::new(payload);
        let path_arc = Arc::new(path.clone());
        let handles: Vec<_> = (0..4usize)
            .map(|worker_idx| {
                let expected = Arc::clone(&expected);
                let p = Arc::clone(&path_arc);
                thread::spawn(move || {
                    let f = File::open(&*p).expect("worker open");
                    let mut buf = vec![0u8; 256];
                    for chunk in (worker_idx..64).step_by(4) {
                        let off = (chunk * 256) as u64;
                        read_exact_at(&f, off, &mut buf).expect("worker read");
                        assert_eq!(&buf[..], &expected[chunk * 256..(chunk + 1) * 256]);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().expect("worker join");
        }
        let _ = std::fs::remove_file(&path);
    }
}

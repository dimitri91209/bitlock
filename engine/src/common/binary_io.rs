// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Little-endian binary slice readers/writers, alignment padders, variable-length integers, and OS memory helpers.
//!
//! Centralizes bounds-checked little-endian primitive readers (`u16`, `u32`, `u64`, `i32`, `f32`, `f64`),
//! width-parameterized raw element accessors, 4-bit nibble packers, unsigned little-endian base-128
//! (`ULEB128`) variable-length integer codecs, lowercase hexadecimal formatting, process resident-set-size
//! queries, file-descriptor soft-limit raising, and Linux page-cache release hints.
//!
//! Used by: `crate::common::{float_formats, safetensors_header}`, `crate::cli`, `engine/tests/common/`,
//! and streaming/runtime modules.
//! Calls: Standard library `std::fs`, `std::io`, and `libc` POSIX system calls on Unix/Linux.

use crate::common::dtypes::DtypeCode;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Compute the number of trailing pad bytes (`0..=7`) needed to align byte length `n` up to an 8-byte boundary.
///
/// Mathematical exactness: `(8 - (n & 7)) & 7` evaluates to `0` when `n % 8 == 0` and `8 - (n % 8)` otherwise,
/// without overflow for any `usize`.
///
/// Used by: `.lsi4` chunk/plane serializers and `.safetensors` header builders.
/// Calls: None (pure bitwise arithmetic).
#[inline]
pub const fn pad8(n: usize) -> usize {
    (8 - (n & 7)) & 7
}

/// Compute the number of trailing pad bytes (`0..=255`) needed to align byte length `n` up to a 256-byte boundary.
///
/// Mathematical exactness: `(256 - (n & 255)) & 255` evaluates to `0` when `n % 256 == 0` and `256 - (n % 256)`
/// otherwise, matching 32-lane GPU wavefront Structure-of-Arrays (`32 * 8 = 256` bytes) alignment requirements.
///
/// Used by: Swizzled Matrix-Core tile plane packers and GPU execution metadata builders.
/// Calls: None (pure bitwise arithmetic).
#[inline]
pub const fn pad256(n: usize) -> usize {
    (256 - (n & 255)) & 255
}

/// Read element `idx` as a little-endian `u16` from `bytes`, returning `0` on out-of-bounds access.
///
/// Used by: CPU float decoders, scale readers, and integration tests.
/// Calls: `u16::from_le_bytes`.
#[inline]
pub fn read_u16_le(bytes: &[u8], idx: usize) -> u16 {
    let o = idx.saturating_mul(2);
    if o.saturating_add(2) > bytes.len() {
        return 0;
    }
    u16::from_le_bytes([bytes[o], bytes[o + 1]])
}

/// Read element `idx` as a little-endian `u32` from `bytes`, returning `0` on out-of-bounds access.
///
/// Used by: Tile index directories, packed `INT4` / `GPTQ` readers, and `read_f32_le`.
/// Calls: `u32::from_le_bytes`.
#[inline]
pub fn read_u32_le(bytes: &[u8], idx: usize) -> u32 {
    let o = idx.saturating_mul(4);
    if o.saturating_add(4) > bytes.len() {
        return 0;
    }
    u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
}

/// Read element `idx` as a little-endian signed `i32` from `bytes`, returning `0` on out-of-bounds access.
///
/// Used by: Token identifier and group-index (`g_idx`) readers.
/// Calls: `read_u32_le`.
#[inline]
pub fn read_i32_le(bytes: &[u8], idx: usize) -> i32 {
    read_u32_le(bytes, idx) as i32
}

/// Read element `idx` as a little-endian `u64` from `bytes`, returning `0` on out-of-bounds access.
///
/// Used by: 64-bit token identifier readers and `read_f64_le`.
/// Calls: `u64::from_le_bytes`.
#[inline]
pub fn read_u64_le_at(bytes: &[u8], idx: usize) -> u64 {
    let o = idx.saturating_mul(8);
    if o.saturating_add(8) > bytes.len() {
        return 0;
    }
    u64::from_le_bytes([
        bytes[o],
        bytes[o + 1],
        bytes[o + 2],
        bytes[o + 3],
        bytes[o + 4],
        bytes[o + 5],
        bytes[o + 6],
        bytes[o + 7],
    ])
}

/// Read element `idx` as an IEEE-754 little-endian `f32` from `bytes`, returning `0.0` on out-of-bounds access.
///
/// Used by: Bias, row-envelope, and `F32` tensor readers.
/// Calls: `read_u32_le`, `f32::from_bits`.
#[inline]
pub fn read_f32_le(bytes: &[u8], idx: usize) -> f32 {
    f32::from_bits(read_u32_le(bytes, idx))
}

/// Read element `idx` as an IEEE-754 little-endian `f64` from `bytes`, returning `0.0` on out-of-bounds access.
///
/// Used by: Exact `F64` tensor readers and oracle parity comparators.
/// Calls: `read_u64_le_at`, `f64::from_bits`.
#[inline]
pub fn read_f64_le(bytes: &[u8], idx: usize) -> f64 {
    f64::from_bits(read_u64_le_at(bytes, idx))
}

/// Read element `idx` of byte width `width` (`1`, `2`, `4`, or `8`) from `bytes` zero-extended to `u64`.
///
/// Used by: `crate::common::float_formats::canonical_neg_zero_flush` and generic multi-width codecs.
/// Calls: `u16::from_le_bytes`, `u32::from_le_bytes`, `u64::from_le_bytes`.
#[inline]
pub fn read_width_u64_le(bytes: &[u8], width: usize, idx: usize) -> u64 {
    let off = idx * width;
    match width {
        1 => bytes[off] as u64,
        2 => u16::from_le_bytes([bytes[off], bytes[off + 1]]) as u64,
        4 => u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as u64,
        8 => u64::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ]),
        _ => unreachable!("unsupported element byte width"),
    }
}

/// Write the low `width` bytes (`1`, `2`, `4`, or `8`) of `val` in little-endian order at element `idx` of `out`.
///
/// Used by: `crate::common::float_formats::canonical_neg_zero_flush` and generic multi-width decoders.
/// Calls: `to_le_bytes`.
#[inline]
pub fn write_width_u64_le(out: &mut [u8], width: usize, idx: usize, val: u64) {
    let off = idx * width;
    match width {
        1 => out[off] = val as u8,
        2 => out[off..off + 2].copy_from_slice(&(val as u16).to_le_bytes()),
        4 => out[off..off + 4].copy_from_slice(&(val as u32).to_le_bytes()),
        8 => out[off..off + 8].copy_from_slice(&val.to_le_bytes()),
        _ => unreachable!("unsupported element byte width"),
    }
}

/// Pack a slice of 4-bit nibbles (`nibs[i] & 0xF`) two-per-byte in little-endian nibble order
/// (`even` index in bits `0..3`, `odd` index in bits `4..7`).
///
/// Used by: `engine/tests/common/tensor_generators.rs` and 4-bit weight packers.
/// Calls: None (pure bitwise packing).
#[inline]
pub fn pack_4bit_nibbles(nibs: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; nibs.len().div_ceil(2)];
    for (i, &n) in nibs.iter().enumerate() {
        out[i >> 1] |= (n & 0xF) << ((i & 1) * 4);
    }
    out
}

/// Append a 64-bit unsigned integer `v` encoded in unsigned little-endian base-128 (`ULEB128`) format.
///
/// Mathematical exactness: Each byte emits 7 payload bits with bit 7 (`0x80`) set iff higher nonzero
/// bits remain, yielding an injective prefix-free encoding of all `u64` values in `1..=10` bytes.
///
/// Used by: Compact `.lsi4` header serializers.
/// Calls: `Vec::push`.
#[inline]
pub fn write_uleb128(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

/// Decode an unsigned little-endian base-128 (`ULEB128`) `u64` from `src` starting at `*pos`, advancing `*pos`.
///
/// Returns `None` if the stream ends mid-integer or shifts past 64 bits.
///
/// Used by: Compact `.lsi4` header deserializers.
/// Calls: None.
#[inline]
pub fn read_uleb128(src: &[u8], pos: &mut usize) -> Option<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    while *pos < src.len() {
        let b = src[*pos];
        *pos += 1;
        if shift >= 64 {
            return None;
        }
        val |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Some(val);
        }
        shift += 7;
    }
    None
}

/// Format an arbitrary byte slice as a lowercase hexadecimal string (`2 * bytes.len()` ASCII characters).
///
/// Used by: `SHA-256` digest formatters in streaming packagers, verifiers, and integration tests.
/// Calls: `String::with_capacity`, `String::push`.
pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xF) as usize] as char);
    }
    s
}

/// Read the current process peak high-water mark (`VmHWM`) and live resident set size (`VmRSS`) in kibibytes
/// Return the host OS virtual-memory page size in bytes (cached once via `OnceLock`).
///
/// Queries `sysconf(_SC_PAGESIZE)` on Unix (handling `4 KiB`, `16 KiB` Apple Silicon / Android 15,
/// and `64 KiB` ARM64 kernels) and `GetSystemInfo` on Windows, falling back to `4096`.
///
/// Used by: `madvise_cold_slice` and `crate::packaging::lsi4_container::MmapLsi4File::dontneed_range`.
/// Calls: `libc::sysconf` (Unix) or Win32 `GetSystemInfo` (Windows).
#[inline]
pub fn host_page_size() -> usize {
    static PAGE_SIZE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        #[cfg(unix)]
        {
            let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            if ps > 0 && (ps as usize).is_power_of_two() {
                return ps as usize;
            }
            4096
        }
        #[cfg(target_os = "windows")]
        {
            #[repr(C)]
            struct SystemInfo {
                w_processor_architecture: u16,
                w_reserved: u16,
                dw_page_size: u32,
                lp_min_app_addr: *mut std::ffi::c_void,
                lp_max_app_addr: *mut std::ffi::c_void,
                dw_active_processor_mask: usize,
                dw_number_of_processors: u32,
                dw_processor_type: u32,
                dw_allocation_granularity: u32,
                w_processor_level: u16,
                w_processor_revision: u16,
            }
            extern "system" {
                fn GetSystemInfo(lp_system_info: *mut SystemInfo);
            }
            let mut si = std::mem::MaybeUninit::<SystemInfo>::zeroed();
            unsafe {
                GetSystemInfo(si.as_mut_ptr());
                let ps = si.assume_init().dw_page_size as usize;
                if ps > 0 && ps.is_power_of_two() {
                    return ps;
                }
            }
            4096
        }
        #[cfg(not(any(unix, target_os = "windows")))]
        {
            4096
        }
    })
}

/// Read `(peak_rss_kib, current_rss_kib)` (`VmHWM`, `VmRSS`) for the current process natively across
/// Linux/Android (`/proc/self/status`), macOS (`mach_task_basic_info`), and Windows (`K32GetProcessMemoryInfo`).
///
/// Used by: `crate::cli::commands_quantize::run_slice_safetensors`, `crate::cli::commands_bench::run_cpu_bench`,
/// and streaming packager telemetry.
/// Calls: `std::fs::read_to_string` (Linux/Android), Mach `task_info` (macOS), or `K32GetProcessMemoryInfo` (Windows).
pub fn read_proc_self_rss_kib() -> (u64, u64) {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let mut hwm = 0u64;
        let mut rss = 0u64;
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    if let Some(tok) = rest.split_whitespace().next() {
                        hwm = tok.parse().unwrap_or(0);
                    }
                } else if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(tok) = rest.split_whitespace().next() {
                        rss = tok.parse().unwrap_or(0);
                    }
                }
            }
        }
        (hwm, rss)
    }
    #[cfg(target_os = "macos")]
    {
        let mut info: libc::mach_task_basic_info = unsafe { std::mem::zeroed() };
        let mut count = (std::mem::size_of::<libc::mach_task_basic_info>()
            / std::mem::size_of::<libc::natural_t>()) as libc::mach_msg_type_number_t;
        let kr = unsafe {
            libc::task_info(
                libc::mach_task_self(),
                libc::MACH_TASK_BASIC_INFO,
                (&mut info as *mut libc::mach_task_basic_info) as libc::task_info_t,
                &mut count,
            )
        };
        if kr == libc::KERN_SUCCESS {
            let cur_kib = (info.resident_size as u64) / 1024;
            let peak_kib = (info.resident_size_max as u64) / 1024;
            (peak_kib.max(cur_kib), cur_kib)
        } else {
            (0, 0)
        }
    }
    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn K32GetProcessMemoryInfo(
                process: *mut std::ffi::c_void,
                ppsmem_counters: *mut ProcessMemoryCounters,
                cb: u32,
            ) -> i32;
        }
        let mut pmc = std::mem::MaybeUninit::<ProcessMemoryCounters>::zeroed();
        let cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), pmc.as_mut_ptr(), cb) };
        if ok != 0 {
            let pmc = unsafe { pmc.assume_init() };
            let peak_kib = (pmc.peak_working_set_size as u64) / 1024;
            let cur_kib = (pmc.working_set_size as u64) / 1024;
            (peak_kib.max(cur_kib), cur_kib)
        } else {
            (0, 0)
        }
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "windows"
    )))]
    {
        (0, 0)
    }
}

/// Raise the process open-file-descriptor soft limit (`RLIMIT_NOFILE`) to at least `4096` (clamped by
/// the kernel hard limit) so multi-hundred-shard checkpoints never fail with `EMFILE` ("too many open files").
///
/// Used by: Multi-shard model packagers, runtime model loaders, and `v03_streaming_packager.rs`.
/// Calls: `libc::getrlimit`, `libc::setrlimit`.
pub fn ensure_rlimit_nofile_4096() -> u64 {
    #[cfg(unix)]
    unsafe {
        let mut rlim = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        if libc::getrlimit(libc::RLIMIT_NOFILE, &mut rlim) != 0 {
            return 0;
        }
        let target = 4096u64.min(rlim.rlim_max as u64);
        if (rlim.rlim_cur as u64) < target {
            rlim.rlim_cur = target as libc::rlim_t;
            let _ = libc::setrlimit(libc::RLIMIT_NOFILE, &rlim);
        }
        if libc::getrlimit(libc::RLIMIT_NOFILE, &mut rlim) == 0 {
            rlim.rlim_cur as u64
        } else {
            target
        }
    }
    #[cfg(not(unix))]
    {
        0
    }
}

/// Advise the kernel page cache via `POSIX_FADV_DONTNEED` that `[offset, offset + len)` in `file`
/// is no longer needed, preventing multi-gigabyte streaming reads/writes from evicting active heap memory.
///
/// Used by: Bounded-memory `.safetensors` / `.lsi4` streaming readers and runtime shard loaders.
/// Calls: `libc::posix_fadvise`.
#[inline]
pub fn fadvise_dontneed_range(file: &File, offset: u64, len: u64) {
    if len == 0 {
        return;
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    unsafe {
        use std::os::unix::io::AsRawFd;
        let _ = libc::posix_fadvise(
            file.as_raw_fd(),
            offset as libc::off_t,
            len as libc::off_t,
            libc::POSIX_FADV_DONTNEED,
        );
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        let _ = (file, offset);
    }
}

/// Mark full interior host-page-aligned pages of `buf` cold via Linux/Android `MADV_COLD` without
/// zeroing anonymous heap memory (querying `host_page_size()` so `16 KiB` / `64 KiB` kernels never `EINVAL`).
///
/// Safety & exactness: Unlike `MADV_DONTNEED` (which destructively zeroes anonymous private pages on Linux),
/// `MADV_COLD` is purely a non-destructive reclaim hint safe for caller-owned and memory-mapped slices.
///
/// Used by: Streaming runtime tensor readers.
/// Calls: `host_page_size`, `libc::madvise`.
#[inline]
pub fn madvise_cold_slice(buf: &[u8]) {
    let page = host_page_size();
    if buf.len() < page {
        return;
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    unsafe {
        let page_mask = page - 1;
        let start = (buf.as_ptr() as usize + page_mask) & !page_mask;
        let end = (buf.as_ptr() as usize + buf.len()) & !page_mask;
        if end > start {
            let _ = libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_COLD);
        }
    }
}

/// Extract a little-endian unsigned bitfield of `width` bits (`0..=64`) starting at `bit_pos` inside `buf`.
/// Extract `width` (`0..=64`) unsigned bits starting at little-endian bit offset `bit_pos` inside `buf`.
///
/// Mathematical exactness: Accumulates up to `9` consecutive bytes into a `u128` register so arbitrary
/// unaligned `64`-bit windows (`bit_off` in `0..=7`) never shift out high bits.
///
/// Used by: `crate::codec::dyadic_bijections::unpack_bitstream_le`.
/// Calls: None (pure integer bit extraction).
#[inline]
pub fn extract_le_bits_u64(buf: &[u8], bit_pos: usize, width: usize) -> u64 {
    if width == 0 {
        return 0;
    }
    let byte_idx = bit_pos >> 3;
    let bit_off = bit_pos & 7;
    let mut acc: u128 = 0;
    let max_b = (width + bit_off)
        .div_ceil(8)
        .min(buf.len().saturating_sub(byte_idx));
    for i in 0..max_b {
        acc |= (buf[byte_idx + i] as u128) << (i * 8);
    }
    let mask = if width >= 64 {
        u64::MAX as u128
    } else {
        (1u128 << width) - 1
    };
    ((acc >> bit_off) & mask) as u64
}

/// Read scalar element `idx` of `dtype` (4-bit packed nibble or 1/2/4/8-byte little-endian word)
/// from `raw`, zero-extended to `u64`.
#[inline]
pub fn read_raw_elem_u64(dtype: DtypeCode, raw: &[u8], idx: usize) -> u64 {
    if dtype.is_packed_4bit() {
        let b = raw[idx >> 1];
        let nib = if (idx & 1) == 0 { b & 0xF } else { b >> 4 };
        return nib as u64;
    }
    read_width_u64_le(raw, dtype.elem_byte_width(), idx)
}

/// Write scalar element `idx` of `dtype` (4-bit packed nibble or 1/2/4/8-byte little-endian word)
/// into `out` from the low bits of `val`.
#[inline]
pub fn write_raw_elem_u64(dtype: DtypeCode, out: &mut [u8], idx: usize, val: u64) {
    if dtype.is_packed_4bit() {
        let byte_idx = idx >> 1;
        let nib = (val as u8) & 0xF;
        if (idx & 1) == 0 {
            out[byte_idx] = (out[byte_idx] & 0xF0) | nib;
        } else {
            out[byte_idx] = (out[byte_idx] & 0x0F) | (nib << 4);
        }
        return;
    }
    write_width_u64_le(out, dtype.elem_byte_width(), idx, val);
}

/// Append the low `1`, `2`, `4`, or `8` bytes of `raw` in little-endian order onto `dst` according
/// to `dtype.elem_byte_width()`.
#[inline]
pub fn push_raw_elem_le(dtype: DtypeCode, raw: u64, dst: &mut Vec<u8>) {
    match dtype.elem_byte_width() {
        1 => dst.push(raw as u8),
        2 => dst.extend_from_slice(&(raw as u16).to_le_bytes()),
        4 => dst.extend_from_slice(&(raw as u32).to_le_bytes()),
        8 => dst.extend_from_slice(&raw.to_le_bytes()),
        _ => unreachable!(),
    }
}

static NEXT_EPH_SEQ: AtomicU64 = AtomicU64::new(1);

/// Scope-bound ephemeral directory that deletes its entire directory tree when dropped.
///
/// Creates unique per-test scratch directories under `LSI4_TEST_TMPDIR` (when set), `/dev/shm`
/// (on Linux RAM disk), or `std::env::temp_dir()`, removing the directory tree automatically on
/// `Drop` so zero `/dev/shm/lsi4*` leftovers remain after unit or integration test completion or panics.
///
/// Used by: `crate::runtime::model_handle::tests` and all file-backed integration tests in `engine/tests/`.
/// Calls: `EphemeralTestDir::new`, `Drop::drop`.
pub struct EphemeralTestDir {
    /// Absolute filesystem path to the isolated temporary directory.
    pub path: PathBuf,
}

impl EphemeralTestDir {
    /// Create a fresh empty temporary directory labeled with `tag`, process ID, and an atomic sequence counter.
    ///
    /// Honors `LSI4_TEST_TMPDIR` first so resource-governed test runs keep scratch I/O strictly inside
    /// an agent-scoped `/dev/shm/lsi4_ephemeral_<agent>/` folder, and otherwise allocates a flat
    /// `/dev/shm/lsi4_ephemeral_test_<tag>_<pid>_<seq>` directory whose entire path is removed on drop.
    ///
    /// Used by: Unit tests in `crate::runtime::model_handle` and integration tests across `engine/tests/`.
    /// Calls: `std::env::var`, `fs::remove_dir_all`, `fs::create_dir_all`.
    pub fn new(tag: &str) -> Self {
        let pid = std::process::id();
        let seq = NEXT_EPH_SEQ.fetch_add(1, Ordering::Relaxed);
        let base = if let Ok(custom) = std::env::var("LSI4_TEST_TMPDIR") {
            let p = PathBuf::from(custom);
            let _ = fs::create_dir_all(&p);
            p
        } else if Path::new("/dev/shm").is_dir() {
            PathBuf::from("/dev/shm")
        } else {
            std::env::temp_dir()
        };
        let clean_tag: String = tag
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
            .collect();
        let path = base.join(format!("lsi4_ephemeral_test_{}_{}_{}", clean_tag, pid, seq));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("failed creating ephemeral test directory");
        Self { path }
    }
}

impl std::ops::Deref for EphemeralTestDir {
    type Target = Path;

    /// Borrow `self.path` as `&Path` so callers can invoke `dir.join(...)` directly.
    ///
    /// Used by: `crate::runtime::model_handle::tests` and integration tests in `engine/tests/`.
    /// Calls: `PathBuf::as_path`.
    #[inline]
    fn deref(&self) -> &Path {
        self.path.as_path()
    }
}

impl AsRef<Path> for EphemeralTestDir {
    /// Borrow `self.path` as `&Path` for standard-library filesystem and `Command::current_dir` APIs.
    ///
    /// Used by: Integration tests in `engine/tests/v03_streaming_packager.rs`.
    /// Calls: `PathBuf::as_path`.
    #[inline]
    fn as_ref(&self) -> &Path {
        self.path.as_path()
    }
}

impl Drop for EphemeralTestDir {
    /// Recursively delete `self.path` on scope exit (normal return or unwinding panic).
    ///
    /// Used by: Rust compiler automatic drop glue at the end of each test scope.
    /// Calls: `fs::remove_dir_all`.
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pad_uleb128_and_le_readers() {
        assert_eq!(pad8(0), 0);
        assert_eq!(pad8(5), 3);
        assert_eq!(pad256(0), 0);
        assert_eq!(pad256(257), 255);

        let mut buf = Vec::new();
        for &v in &[0u64, 1, 127, 128, 16_384, u64::MAX >> 1] {
            let start = buf.len();
            write_uleb128(v, &mut buf);
            let mut pos = start;
            assert_eq!(read_uleb128(&buf, &mut pos), Some(v));
            assert_eq!(pos, buf.len());
        }
        assert_eq!(hex_encode(&[0x00, 0xAB, 0xFF]), "00abff");
        assert_eq!(pack_4bit_nibbles(&[0x3, 0xA, 0x7]), vec![0xA3, 0x07]);
    }

    #[test]
    fn test_host_page_size_and_rss_reporting() {
        let ps = host_page_size();
        assert!(ps >= 4096, "page size must be >= 4096, got {}", ps);
        assert!(ps.is_power_of_two(), "page size must be power of two, got {}", ps);
        let (peak_kib, cur_kib) = read_proc_self_rss_kib();
        assert!(peak_kib >= cur_kib, "peak RSS ({}) < current RSS ({})", peak_kib, cur_kib);
        #[cfg(any(target_os = "linux", target_os = "android", target_os = "macos", target_os = "windows"))]
        assert!(cur_kib > 0, "expected non-zero current RSS on supported OS");
    }
}

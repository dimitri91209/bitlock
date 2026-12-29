// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! OS-agnostic multimodal media decoder and dynamic checkpoint preprocessor.
//!
//! Converts OpenAI-compatible encoded payloads (`image_url` data URIs, `video_url`, `input_audio`)
//! or raw numeric tensors (`pixel_values`, `mel`) into validated `VlmMediaInput` / `AudioMelInput`
//! honoring each checkpoint's dynamic `MediaPreprocessorSpec` (`preprocessor_config.json`,
//! `video_preprocessor_config.json`, `processor_config.json`, `config.json`).
//!
//! Pure-Rust zero-dependency decoders work identically on Windows, macOS, Linux, and Android:
//! - Images: uncompressed BMP (24/32-bit) and PPM/PGM (`P6`/`P5`/`P3`).
//! - Audio: RIFF/WAVE PCM (`8/16/24/32`-bit int, `32`-bit IEEE float, extensible PCM/float) -> log-mel.
//! - Other containers (PNG, JPEG, WebP, GIF, AVIF, MP4, WebM, MP3, OGG, FLAC, M4A): optional runtime
//!   `ffmpeg` lookup via `PATH` + `std::env::consts::EXE_SUFFIX` (stdin/stdout piped, temp file in
//!   `std::env::temp_dir()` only for seekable video containers, cleaned unconditionally via RAII).
//!
//! Fails fast with explicit error strings (HTTP `400 invalid_media`) — never silently drops media.
//!
//! Used by: `crate::cli::serve::engine`.
//! Calls: `crate::serve::model_metadata::{MediaPreprocessorSpec, VisionPreprocessorSpec, AudioPreprocessorSpec}`,
//! `crate::serve::openai_api::media::{MediaPayload, ImagePayload, VideoPayload, AudioPayload}`,
//! `crate::next_gen_runtime::{multimodal_vlm, multimodal_audio}`.

use super::media::{AudioPayload, ImagePayload, MediaPayload, VideoPayload};
use crate::next_gen_runtime::multimodal_audio::AudioMelInput;
use crate::next_gen_runtime::multimodal_vlm::{VlmImageInput, VlmMediaInput, VlmVideoInput};
use crate::serve::model_metadata::{
    AudioPreprocessorSpec, MediaPreprocessorSpec, VisionPreprocessorSpec,
};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

const MAX_DECODED_IMAGE_BYTES: usize = 64 * 1024 * 1024;
const MAX_VIDEO_FRAMES_HARD_CAP: u32 = 16;
const DEFAULT_MAX_PIXELS_CAP: u64 = 1_048_576; // 1024 x 1024 cap for server-side decode safety.
static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Decoded interleaved 8-bit RGB image (`width * height * 3` bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedRgbImage {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

/// RAII temp file guard using `std::env::temp_dir()` (OS-agnostic, never hardcoded `/tmp`).
struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    fn create(bytes: &[u8], ext: &str) -> Result<Self, String> {
        let safe_ext: String = ext
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .take(8)
            .collect();
        let suffix = if safe_ext.is_empty() { "bin" } else { safe_ext.as_str() };
        let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let name = format!("bitlock_media_{}_{}.{}", std::process::id(), seq, suffix);
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, bytes)
            .map_err(|e| format!("failed writing temp media file '{}': {e}", path.display()))?;
        Ok(Self { path })
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Exact integer floor square root (`isqrt(n)`) with zero floating point math.
fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = 1u128 << ((128 - n.leading_zeros() + 1) / 2);
    loop {
        let next = (x + n / x) / 2;
        if next >= x {
            return x;
        }
        x = next;
    }
}

/// Round `val` to the nearest positive multiple of `factor` using pure integer arithmetic.
fn round_to_factor(val: u64, factor: u64) -> u64 {
    let f = factor.max(1);
    let rounded = ((val + f / 2) / f) * f;
    rounded.max(f)
}

/// Compute target `(dst_height, dst_width)` dynamically from `VisionPreprocessorSpec`
/// using exact integer arithmetic (`0` floating point math).
pub fn smart_resize_dims(
    src_h: u32,
    src_w: u32,
    spec: &VisionPreprocessorSpec,
    use_video_edges: bool,
) -> (u32, u32) {
    let patch = spec.patch_size.max(1) as u64;
    let merge = spec.merge_size.max(1) as u64;
    let factor = patch.saturating_mul(merge).max(1);

    if !use_video_edges {
        if let (Some(fh), Some(fw)) = (spec.fixed_height, spec.fixed_width) {
            return (
                round_to_factor(fh as u64, factor) as u32,
                round_to_factor(fw as u64, factor) as u32,
            );
        }
    }

    let sh = (src_h.max(1)) as u64;
    let sw = (src_w.max(1)) as u64;
    let mut h_bar = round_to_factor(sh, factor);
    let mut w_bar = round_to_factor(sw, factor);

    let max_pixels = (if use_video_edges {
        spec.video_longest_edge.or(spec.longest_edge)
    } else {
        spec.longest_edge
    })
    .map(|v| v as u64)
    .unwrap_or(DEFAULT_MAX_PIXELS_CAP)
    .min(DEFAULT_MAX_PIXELS_CAP)
    .max(factor * factor);

    let min_pixels = (if use_video_edges {
        spec.video_shortest_edge.or(spec.shortest_edge)
    } else {
        spec.shortest_edge
    })
    .map(|v| v as u64)
    .unwrap_or(factor * factor)
    .min(max_pixels);

    let cur_area = (h_bar as u128).saturating_mul(w_bar as u128);
    if cur_area > max_pixels as u128 {
        // scale = sqrt(max_pixels / (sh * sw)) -> floor to factor multiples
        let num = (sh as u128) * (max_pixels as u128);
        let den = (sw as u128).max(1);
        let h_target = isqrt_u128(num / den) as u64;
        let w_target = isqrt_u128(((sw as u128) * (max_pixels as u128)) / (sh as u128).max(1)) as u64;
        h_bar = ((h_target / factor) * factor).max(factor);
        w_bar = ((w_target / factor) * factor).max(factor);
        while (h_bar as u128) * (w_bar as u128) > max_pixels as u128 && (h_bar > factor || w_bar > factor) {
            if h_bar >= w_bar && h_bar > factor {
                h_bar -= factor;
            } else if w_bar > factor {
                w_bar -= factor;
            } else {
                break;
            }
        }
    } else if cur_area < min_pixels as u128 {
        let h_target = isqrt_u128(((sh as u128) * (min_pixels as u128)) / (sw as u128).max(1)) as u64;
        let w_target = isqrt_u128(((sw as u128) * (min_pixels as u128)) / (sh as u128).max(1)) as u64;
        h_bar = (((h_target + factor - 1) / factor) * factor).max(factor);
        w_bar = (((w_target + factor - 1) / factor) * factor).max(factor);
        while (h_bar as u128) * (w_bar as u128) > max_pixels as u128 && (h_bar > factor || w_bar > factor) {
            if h_bar >= w_bar && h_bar > factor {
                h_bar -= factor;
            } else if w_bar > factor {
                w_bar -= factor;
            } else {
                break;
            }
        }
    }

    (h_bar.min(u32::MAX as u64) as u32, w_bar.min(u32::MAX as u64) as u32)
}

/// Resize interleaved RGB8 image using pure-integer nearest-neighbor sampling and convert to
/// normalized CHW `f32` tensor matching `VisionPreprocessorSpec`.
pub fn rgb_to_normalized_chw(
    img: &DecodedRgbImage,
    dst_h: u32,
    dst_w: u32,
    spec: &VisionPreprocessorSpec,
    use_video_norm: bool,
) -> Vec<f32> {
    let sh = img.height as usize;
    let sw = img.width as usize;
    let dh = dst_h as usize;
    let dw = dst_w as usize;
    let plane = dh * dw;
    let mut out = vec![0.0f32; 3 * plane];

    let rescale = if spec.do_rescale { spec.rescale_factor } else { 1.0 };
    let mean = if use_video_norm {
        spec.video_image_mean.unwrap_or(spec.image_mean)
    } else {
        spec.image_mean
    };
    let std = if use_video_norm {
        spec.video_image_std.unwrap_or(spec.image_std)
    } else {
        spec.image_std
    };
    let inv_std = [
        if std[0].abs() > 1e-8 { 1.0 / std[0] } else { 1.0 },
        if std[1].abs() > 1e-8 { 1.0 / std[1] } else { 1.0 },
        if std[2].abs() > 1e-8 { 1.0 / std[2] } else { 1.0 },
    ];

    for dy in 0..dh {
        let sy = (((dy as u64) * (sh as u64)) / (dh as u64)) as usize;
        let src_row = sy * sw * 3;
        let dst_row = dy * dw;
        for dx in 0..dw {
            let sx = (((dx as u64) * (sw as u64)) / (dw as u64)) as usize;
            let src_idx = src_row + sx * 3;
            for c in 0..3 {
                let mut v = (img.rgb[src_idx + c] as f32) * rescale;
                if spec.do_normalize {
                    v = (v - mean[c]) * inv_std[c];
                }
                out[c * plane + dst_row + dx] = v;
            }
        }
    }
    out
}

/// Find `ffmpeg` (or `ffmpeg.exe` on Windows) strictly via `PATH` (zero hardcoded OS paths).
pub fn find_ffmpeg_exe() -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    let exe_name = format!("ffmpeg{}", std::env::consts::EXE_SUFFIX);
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(&exe_name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

/// Decode uncompressed 24-bit BGR or 32-bit BGRA BMP image (pure Rust, zero external deps).
pub fn decode_bmp(bytes: &[u8]) -> Result<DecodedRgbImage, String> {
    if bytes.len() < 54 || &bytes[0..2] != b"BM" {
        return Err("not a valid BMP image".to_string());
    }
    let pixel_offset = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
    let dib_size = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
    if dib_size < 40 {
        return Err(format!("unsupported BMP header size {dib_size}"));
    }
    let width_i32 = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
    let height_i32 = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
    let planes = u16::from_le_bytes([bytes[26], bytes[27]]);
    let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
    let compression = u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]]);

    if width_i32 <= 0 || height_i32 == 0 || planes != 1 {
        return Err("invalid BMP dimensions or plane count".to_string());
    }
    if bpp != 24 && bpp != 32 {
        return Err(format!("unsupported BMP bit depth {bpp} (expected 24 or 32)"));
    }
    if compression != 0 && !(compression == 3 && bpp == 32) {
        return Err(format!("unsupported BMP compression mode {compression}"));
    }

    let width = width_i32 as u32;
    let top_down = height_i32 < 0;
    let height = height_i32.unsigned_abs();
    let out_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| "BMP image size overflow".to_string())?;
    if out_bytes > MAX_DECODED_IMAGE_BYTES {
        return Err(format!("BMP image exceeds {MAX_DECODED_IMAGE_BYTES} bytes"));
    }

    let bytes_per_px = (bpp / 8) as usize;
    let raw_row = (width as usize)
        .checked_mul(bytes_per_px)
        .ok_or_else(|| "BMP row overflow".to_string())?;
    let stride = (raw_row + 3) & !3;
    let required = pixel_offset
        .checked_add(stride.checked_mul(height as usize).ok_or_else(|| "BMP stride overflow".to_string())?)
        .ok_or_else(|| "BMP pixel offset overflow".to_string())?;
    if bytes.len() < required {
        return Err("truncated BMP pixel payload".to_string());
    }

    let mut rgb = vec![0u8; out_bytes];
    for y in 0..height as usize {
        let src_y = if top_down { y } else { (height as usize - 1) - y };
        let src_row = pixel_offset + src_y * stride;
        let dst_row = y * (width as usize) * 3;
        for x in 0..width as usize {
            let si = src_row + x * bytes_per_px;
            let di = dst_row + x * 3;
            rgb[di] = bytes[si + 2];
            rgb[di + 1] = bytes[si + 1];
            rgb[di + 2] = bytes[si];
        }
    }
    Ok(DecodedRgbImage { width, height, rgb })
}

fn next_pnm_token<'a>(bytes: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b.is_ascii_whitespace() {
            *pos += 1;
        } else if b == b'#' {
            while *pos < bytes.len() && bytes[*pos] != b'\n' {
                *pos += 1;
            }
        } else {
            break;
        }
    }
    let start = *pos;
    while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() && bytes[*pos] != b'#' {
        *pos += 1;
    }
    if *pos > start {
        Some(&bytes[start..*pos])
    } else {
        None
    }
}

fn parse_pnm_usize(bytes: &[u8], pos: &mut usize) -> Result<usize, String> {
    let tok = next_pnm_token(bytes, pos).ok_or_else(|| "unexpected EOF in PNM header".to_string())?;
    let s = std::str::from_utf8(tok).map_err(|_| "invalid UTF-8 in PNM header".to_string())?;
    s.parse::<usize>().map_err(|_| format!("invalid PNM integer '{s}'"))
}

/// Parse one PPM/PGM image (`P6`, `P5`, or `P3`) from `bytes[start..]` returning `(img, next_offset)`.
fn decode_pnm_one(bytes: &[u8], start: usize) -> Result<(DecodedRgbImage, usize), String> {
    let mut pos = start;
    let magic = next_pnm_token(bytes, &mut pos).ok_or_else(|| "empty PNM payload".to_string())?;
    if magic != b"P6" && magic != b"P5" && magic != b"P3" {
        return Err("unsupported PNM format (expected P6, P5, or P3)".to_string());
    }
    let width = parse_pnm_usize(bytes, &mut pos)?;
    let height = parse_pnm_usize(bytes, &mut pos)?;
    let maxval = parse_pnm_usize(bytes, &mut pos)?;
    if width == 0 || height == 0 || maxval == 0 || maxval > 65535 {
        return Err("invalid PNM dimensions or maxval".to_string());
    }
    let out_bytes = width
        .checked_mul(height)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| "PNM image size overflow".to_string())?;
    if out_bytes > MAX_DECODED_IMAGE_BYTES {
        return Err(format!("PNM image exceeds {MAX_DECODED_IMAGE_BYTES} bytes"));
    }

    let sample_bytes = if maxval > 255 { 2 } else { 1 };
    let scale_u8 = |v: usize| -> u8 {
        if maxval == 255 {
            v as u8
        } else {
            (((v as u64) * 255 + (maxval as u64) / 2) / (maxval as u64)).min(255) as u8
        }
    };

    let mut rgb = vec![0u8; out_bytes];
    if magic == b"P3" {
        for px in rgb.iter_mut() {
            let v = parse_pnm_usize(bytes, &mut pos)?;
            *px = scale_u8(v);
        }
    } else {
        // Consume exactly one whitespace byte separating header from binary payload.
        if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
            return Err("missing whitespace separator in binary PNM header".to_string());
        }
        pos += 1;
        let channels = if magic == b"P6" { 3 } else { 1 };
        let need = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(channels))
            .and_then(|v| v.checked_mul(sample_bytes))
            .ok_or_else(|| "PNM binary payload overflow".to_string())?;
        if pos + need > bytes.len() {
            return Err("truncated PNM binary payload".to_string());
        }
        let raw = &bytes[pos..pos + need];
        pos += need;
        if magic == b"P6" && maxval == 255 {
            rgb.copy_from_slice(raw);
        } else {
            let px_count = width * height;
            for i in 0..px_count {
                if magic == b"P6" {
                    for c in 0..3 {
                        let off = (i * 3 + c) * sample_bytes;
                        let val = if sample_bytes == 1 {
                            raw[off] as usize
                        } else {
                            u16::from_be_bytes([raw[off], raw[off + 1]]) as usize
                        };
                        rgb[i * 3 + c] = scale_u8(val);
                    }
                } else {
                    let off = i * sample_bytes;
                    let val = if sample_bytes == 1 {
                        raw[off] as usize
                    } else {
                        u16::from_be_bytes([raw[off], raw[off + 1]]) as usize
                    };
                    let g = scale_u8(val);
                    rgb[i * 3] = g;
                    rgb[i * 3 + 1] = g;
                    rgb[i * 3 + 2] = g;
                }
            }
        }
    }

    Ok((
        DecodedRgbImage {
            width: width as u32,
            height: height as u32,
            rgb,
        },
        pos,
    ))
}

/// Decode one PPM/PGM image (pure Rust).
pub fn decode_pnm(bytes: &[u8]) -> Result<DecodedRgbImage, String> {
    let (img, _) = decode_pnm_one(bytes, 0)?;
    Ok(img)
}

/// Parse concatenated PPM frames emitted by `ffmpeg -f image2pipe -vcodec ppm`.
fn decode_pnm_stream(bytes: &[u8], max_frames: usize) -> Result<Vec<DecodedRgbImage>, String> {
    let mut frames = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() && frames.len() < max_frames {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let (img, next_pos) = decode_pnm_one(bytes, pos)?;
        frames.push(img);
        pos = next_pos;
    }
    Ok(frames)
}

fn run_ffmpeg_pipe(ffmpeg: &PathBuf, args: &[&str], input: &[u8]) -> Result<Vec<u8>, String> {
    let mut child = Command::new(ffmpeg)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed launching ffmpeg '{}': {e}", ffmpeg.display()))?;

    let input_owned = input.to_vec();
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "failed opening ffmpeg stdin".to_string())?;
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(&input_owned);
    });

    let mut stdout_buf = Vec::new();
    let mut stderr_buf = Vec::new();
    if let Some(mut out) = child.stdout.take() {
        out.read_to_end(&mut stdout_buf)
            .map_err(|e| format!("failed reading ffmpeg stdout: {e}"))?;
    }
    if let Some(mut err) = child.stderr.take() {
        let _ = err.read_to_end(&mut stderr_buf);
    }
    let status = child
        .wait()
        .map_err(|e| format!("failed waiting for ffmpeg: {e}"))?;
    let _ = writer.join();

    if !status.success() {
        let msg = String::from_utf8_lossy(&stderr_buf);
        return Err(format!("ffmpeg decode failed ({status}): {}", msg.trim()));
    }
    Ok(stdout_buf)
}

fn mime_to_ext(mime_or_fmt: &str) -> String {
    let low = mime_or_fmt.trim().to_ascii_lowercase();
    let tail = low.split('/').next_back().unwrap_or(low.as_str());
    match tail {
        "jpeg" | "jpg" => "jpg".to_string(),
        "png" => "png".to_string(),
        "webp" => "webp".to_string(),
        "gif" => "gif".to_string(),
        "bmp" => "bmp".to_string(),
        "avif" => "avif".to_string(),
        "mp4" => "mp4".to_string(),
        "webm" => "webm".to_string(),
        "quicktime" | "mov" => "mov".to_string(),
        "x-matroska" | "mkv" => "mkv".to_string(),
        "wav" | "x-wav" | "wave" => "wav".to_string(),
        "mpeg" | "mp3" => "mp3".to_string(),
        "ogg" | "opus" => "ogg".to_string(),
        "flac" => "flac".to_string(),
        "m4a" | "mp4a" | "aac" => "m4a".to_string(),
        other => other.to_string(),
    }
}

/// Decode encoded image bytes (pure-Rust BMP/PPM first, then optional `ffmpeg` via `PATH`).
pub fn decode_image_bytes(mime_type: &str, bytes: &[u8]) -> Result<DecodedRgbImage, String> {
    if bytes.starts_with(b"BM") {
        return decode_bmp(bytes);
    }
    if bytes.len() >= 2 && bytes[0] == b'P' && matches!(bytes[1], b'3' | b'5' | b'6') {
        return decode_pnm(bytes);
    }
    if let Some(ffmpeg) = find_ffmpeg_exe() {
        let out = run_ffmpeg_pipe(
            &ffmpeg,
            &["-v", "error", "-i", "pipe:0", "-frames:v", "1", "-f", "image2pipe", "-vcodec", "ppm", "pipe:1"],
            bytes,
        )?;
        return decode_pnm(&out);
    }
    Err(format!(
        "cannot decode image MIME '{mime_type}': pure-Rust supports BMP/PPM, and 'ffmpeg' was not found on PATH; supply raw 'pixel_values' [3, H, W] or install ffmpeg"
    ))
}

/// Decode encoded video bytes into RGB frames using optional `ffmpeg` via `PATH` and RAII temp file.
pub fn decode_video_bytes(
    mime_type: &str,
    bytes: &[u8],
    max_frames: u32,
) -> Result<Vec<DecodedRgbImage>, String> {
    let cap = max_frames.clamp(1, MAX_VIDEO_FRAMES_HARD_CAP) as usize;
    let Some(ffmpeg) = find_ffmpeg_exe() else {
        return Err(format!(
            "cannot decode video MIME '{mime_type}': 'ffmpeg' was not found on PATH; supply raw 'pixel_values' [3, T, H, W] or install ffmpeg"
        ));
    };
    let ext = mime_to_ext(mime_type);
    let tmp = TempFileGuard::create(bytes, &ext)?;
    let tmp_str = tmp
        .path
        .to_str()
        .ok_or_else(|| "temp video path is not valid UTF-8".to_string())?;
    let cap_str = cap.to_string();
    let output = Command::new(&ffmpeg)
        .args([
            "-v",
            "error",
            "-i",
            tmp_str,
            "-frames:v",
            &cap_str,
            "-f",
            "image2pipe",
            "-vcodec",
            "ppm",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("failed running ffmpeg for video decode: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "ffmpeg video decode failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let frames = decode_pnm_stream(&output.stdout, cap)?;
    if frames.is_empty() {
        return Err(format!("video '{mime_type}' produced zero decoded frames"));
    }
    Ok(frames)
}

/// Decode RIFF/WAVE PCM (`8/16/24/32`-bit int or `32`-bit IEEE float) into mono `f32` samples in `[-1, 1]`.
pub fn decode_wav_mono_f32(bytes: &[u8]) -> Result<(u32, Vec<f32>), String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a valid RIFF/WAVE audio file".to_string());
    }
    let mut pos = 12usize;
    let mut audio_format: Option<u16> = None;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        if pos + chunk_size > bytes.len() {
            return Err("truncated WAV chunk".to_string());
        }
        let chunk = &bytes[pos..pos + chunk_size];
        if chunk_id == b"fmt " && chunk.len() >= 16 {
            let mut fmt_tag = u16::from_le_bytes([chunk[0], chunk[1]]);
            channels = u16::from_le_bytes([chunk[2], chunk[3]]);
            sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            bits_per_sample = u16::from_le_bytes([chunk[14], chunk[15]]);
            if fmt_tag == 0xFFFE && chunk.len() >= 40 {
                // WAVE_FORMAT_EXTENSIBLE: first 2 bytes of SubFormat GUID carry real format tag.
                fmt_tag = u16::from_le_bytes([chunk[24], chunk[25]]);
            }
            audio_format = Some(fmt_tag);
        } else if chunk_id == b"data" {
            data_slice = Some(chunk);
        }
        pos += chunk_size + (chunk_size & 1);
    }

    let fmt = audio_format.ok_or_else(|| "WAV missing 'fmt ' chunk".to_string())?;
    let data = data_slice.ok_or_else(|| "WAV missing 'data' chunk".to_string())?;
    if channels == 0 || sample_rate == 0 {
        return Err("invalid WAV channels or sample_rate".to_string());
    }
    let ch = channels as usize;
    let bps = (bits_per_sample / 8) as usize;
    if bps == 0 {
        return Err("invalid WAV bits_per_sample".to_string());
    }
    let frame_bytes = ch * bps;
    let n_frames = data.len() / frame_bytes;
    if n_frames == 0 {
        return Err("WAV contains zero audio samples".to_string());
    }

    let mut mono = Vec::with_capacity(n_frames);
    let inv_ch = 1.0f32 / (ch as f32);
    for frame in data.chunks_exact(frame_bytes) {
        let mut acc = 0.0f32;
        for c in 0..ch {
            let s = &frame[c * bps..(c + 1) * bps];
            let sample = match (fmt, bits_per_sample) {
                (1, 8) => (s[0] as f32 - 128.0) / 128.0,
                (1, 16) => (i16::from_le_bytes([s[0], s[1]]) as f32) / 32768.0,
                (1, 24) => {
                    let raw = ((s[0] as i32) | ((s[1] as i32) << 8) | ((s[2] as i32) << 16)) << 8 >> 8;
                    (raw as f32) / 8_388_608.0
                }
                (1, 32) => (i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32) / 2_147_483_648.0,
                (3, 32) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                _ => {
                    return Err(format!(
                        "unsupported WAV format tag {fmt} with {bits_per_sample}-bit samples"
                    ));
                }
            };
            acc += if sample.is_finite() { sample } else { 0.0 };
        }
        mono.push(acc * inv_ch);
    }
    Ok((sample_rate, mono))
}

/// Decode encoded audio bytes into mono `f32` PCM (pure-Rust WAV first, else optional `ffmpeg` via `PATH`).
pub fn decode_audio_bytes_mono_f32(
    format: &str,
    bytes: &[u8],
    target_sample_rate: u32,
) -> Result<(u32, Vec<f32>), String> {
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return decode_wav_mono_f32(bytes);
    }
    if let Some(ffmpeg) = find_ffmpeg_exe() {
        let sr = target_sample_rate.max(8_000).to_string();
        let pcm = run_ffmpeg_pipe(
            &ffmpeg,
            &["-v", "error", "-i", "pipe:0", "-vn", "-ac", "1", "-ar", &sr, "-f", "s16le", "pipe:1"],
            bytes,
        )?;
        let samples: Vec<f32> = pcm
            .chunks_exact(2)
            .map(|c| (i16::from_le_bytes([c[0], c[1]]) as f32) / 32768.0)
            .collect();
        if samples.is_empty() {
            return Err(format!("ffmpeg decoded zero audio samples for '{format}'"));
        }
        return Ok((target_sample_rate.max(8_000), samples));
    }
    Err(format!(
        "cannot decode audio format '{format}': pure-Rust supports RIFF/WAVE PCM, and 'ffmpeg' was not found on PATH; supply raw 'mel' [num_mel_bins, num_frames] or install ffmpeg"
    ))
}

fn resample_linear(samples: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if src_sr == dst_sr || samples.is_empty() || src_sr == 0 || dst_sr == 0 {
        return samples.to_vec();
    }
    let out_len = (((samples.len() as u64) * (dst_sr as u64)) / (src_sr as u64)).max(1) as usize;
    let mut out = Vec::with_capacity(out_len);
    let max_idx = samples.len() - 1;
    for i in 0..out_len {
        let pos = (i as f64) * (src_sr as f64) / (dst_sr as f64);
        let idx0 = (pos.floor() as usize).min(max_idx);
        let idx1 = (idx0 + 1).min(max_idx);
        let frac = (pos - idx0 as f64) as f32;
        out.push(samples[idx0] * (1.0 - frac) + samples[idx1] * frac);
    }
    out
}

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

/// Extract log-mel spectrogram `[n_mels, n_frames]` from mono PCM matching `AudioPreprocessorSpec`.
pub fn pcm_to_log_mel(
    samples: &[f32],
    src_sr: u32,
    spec: &AudioPreprocessorSpec,
) -> Result<AudioMelInput, String> {
    if samples.is_empty() {
        return Err("cannot compute mel spectrogram from empty audio".to_string());
    }
    let target_sr = spec.sample_rate.max(8_000);
    let wav = resample_linear(samples, src_sr, target_sr);
    let n_fft = spec.n_fft.max(64) as usize;
    let hop = spec.hop_length.max(1) as usize;
    let n_mels = spec.n_mels.max(1) as usize;
    let n_bins = n_fft / 2 + 1;

    let mut padded = wav;
    if padded.len() < n_fft {
        padded.resize(n_fft, 0.0);
    }
    let max_frames = spec.audio_input_frames.unwrap_or(3000) as usize;
    let n_frames = (((padded.len() - n_fft) / hop) + 1).clamp(1, max_frames.max(1));

    // Precompute Hann window.
    let window: Vec<f32> = (0..n_fft)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * (i as f32) / (n_fft as f32)).cos())
        .collect();

    // Build triangular mel filterbank weights over [0, target_sr / 2].
    let mel_min = hz_to_mel(0.0);
    let mel_max = hz_to_mel((target_sr as f32) * 0.5);
    let mut mel_pts = Vec::with_capacity(n_mels + 2);
    for m in 0..(n_mels + 2) {
        let frac = (m as f32) / ((n_mels + 1) as f32);
        mel_pts.push(mel_to_hz(mel_min + frac * (mel_max - mel_min)));
    }
    let bin_hz = (target_sr as f32) / (n_fft as f32);
    let mut filters: Vec<Vec<(usize, f32)>> = Vec::with_capacity(n_mels);
    for m in 0..n_mels {
        let left = mel_pts[m];
        let center = mel_pts[m + 1];
        let right = mel_pts[m + 2];
        let mut taps = Vec::new();
        for k in 0..n_bins {
            let hz = (k as f32) * bin_hz;
            let w = if hz >= left && hz <= center && center > left {
                (hz - left) / (center - left)
            } else if hz > center && hz <= right && right > center {
                (right - hz) / (right - center)
            } else {
                0.0
            };
            if w > 0.0 {
                taps.push((k, w));
            }
        }
        filters.push(taps);
    }

    let mut mel_values = vec![0.0f32; n_mels * n_frames];
    let mut power = vec![0.0f32; n_bins];
    let mut windowed = vec![0.0f32; n_fft];

    // Exact DFT magnitude^2 (fast enough for typical short clips; zero external FFT crate).
    for frame_idx in 0..n_frames {
        let start = frame_idx * hop;
        for i in 0..n_fft {
            windowed[i] = padded[start + i] * window[i];
        }
        for (k, slot) in power.iter_mut().enumerate() {
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            let omega = -2.0 * std::f32::consts::PI * (k as f32) / (n_fft as f32);
            for (n, &x) in windowed.iter().enumerate() {
                let ang = omega * (n as f32);
                re += x * ang.cos();
                im += x * ang.sin();
            }
            *slot = re * re + im * im;
        }
        for (m, taps) in filters.iter().enumerate() {
            let mut energy = 0.0f32;
            for &(k, w) in taps {
                energy += power[k] * w;
            }
            mel_values[m * n_frames + frame_idx] = energy.max(1e-10).log10();
        }
    }

    Ok(AudioMelInput {
        num_mel_bins: n_mels as u32,
        num_frames: n_frames as u32,
        mel_values,
    })
}

/// Convert a `MediaPayload` into `(Option<VlmMediaInput>, Option<AudioMelInput>)` using
/// the checkpoint's dynamic `MediaPreprocessorSpec`.
///
/// Fails loudly with descriptive error strings instead of silently dropping encoded media bytes.
pub fn decode_media_for_spec(
    media: &MediaPayload,
    spec: &MediaPreprocessorSpec,
) -> Result<(Option<VlmMediaInput>, Option<AudioMelInput>), String> {
    let default_vis = VisionPreprocessorSpec::default();
    let vis_spec = spec.vision.as_ref().unwrap_or(&default_vis);
    let default_aud = AudioPreprocessorSpec::default();
    let aud_spec = spec.audio.as_ref().unwrap_or(&default_aud);

    let mut image: Option<VlmImageInput> = None;
    for item in &media.images {
        if image.is_some() {
            break;
        }
        match item {
            ImagePayload::PixelValues(tensor) => {
                if tensor.shape.len() != 3 || tensor.shape[0] != 3 {
                    return Err(format!(
                        "image pixel_values must have CHW shape [3, H, W], got {:?}",
                        tensor.shape
                    ));
                }
                let h = u32::try_from(tensor.shape[1])
                    .map_err(|_| "image height exceeds u32".to_string())?;
                let w = u32::try_from(tensor.shape[2])
                    .map_err(|_| "image width exceeds u32".to_string())?;
                let img = VlmImageInput {
                    height: h,
                    width: w,
                    chw_values: tensor.to_f32_values()?,
                };
                img.validate(vis_spec.patch_size)?;
                image = Some(img);
            }
            ImagePayload::EncodedBytes { mime_type, bytes } => {
                let decoded = decode_image_bytes(mime_type, bytes)?;
                let (dst_h, dst_w) = smart_resize_dims(decoded.height, decoded.width, vis_spec, false);
                let chw = rgb_to_normalized_chw(&decoded, dst_h, dst_w, vis_spec, false);
                let img = VlmImageInput {
                    height: dst_h,
                    width: dst_w,
                    chw_values: chw,
                };
                img.validate(vis_spec.patch_size)?;
                image = Some(img);
            }
            ImagePayload::Url(url) => {
                return Err(format!(
                    "remote image URL '{url}' fetching is disabled; send a data URI or raw 'pixel_values' [3, H, W]"
                ));
            }
        }
    }

    let mut video: Option<VlmVideoInput> = None;
    for item in &media.videos {
        if video.is_some() {
            break;
        }
        match item {
            VideoPayload::PixelValues(tensor) => {
                if tensor.shape.len() != 4 || tensor.shape[0] != 3 {
                    return Err(format!(
                        "video pixel_values must have CTHW shape [3, T, H, W], got {:?}",
                        tensor.shape
                    ));
                }
                let t = u32::try_from(tensor.shape[1])
                    .map_err(|_| "video frames exceeds u32".to_string())?;
                let h = u32::try_from(tensor.shape[2])
                    .map_err(|_| "video height exceeds u32".to_string())?;
                let w = u32::try_from(tensor.shape[3])
                    .map_err(|_| "video width exceeds u32".to_string())?;
                let vid = VlmVideoInput {
                    frames: t,
                    height: h,
                    width: w,
                    cthw_values: tensor.to_f32_values()?,
                };
                vid.validate(vis_spec.temporal_patch_size, vis_spec.patch_size)?;
                video = Some(vid);
            }
            VideoPayload::EncodedBytes { mime_type, bytes } => {
                let max_f = vis_spec.video_max_frames.unwrap_or(4);
                let mut frames = decode_video_bytes(mime_type, bytes, max_f)?;
                let tp = vis_spec.temporal_patch_size.max(1) as usize;
                while frames.len() % tp != 0 {
                    if let Some(last) = frames.last().cloned() {
                        frames.push(last);
                    } else {
                        break;
                    }
                }
                let (dst_h, dst_w) = smart_resize_dims(frames[0].height, frames[0].width, vis_spec, true);
                let t = frames.len() as u32;
                let plane = (dst_h as usize) * (dst_w as usize);
                let t_usize = frames.len();
                let mut cthw = vec![0.0f32; 3 * t_usize * plane];
                for (ti, frame) in frames.iter().enumerate() {
                    let chw = rgb_to_normalized_chw(frame, dst_h, dst_w, vis_spec, true);
                    for c in 0..3 {
                        let dst_off = (c * t_usize + ti) * plane;
                        cthw[dst_off..dst_off + plane]
                            .copy_from_slice(&chw[c * plane..(c + 1) * plane]);
                    }
                }
                let vid = VlmVideoInput {
                    frames: t,
                    height: dst_h,
                    width: dst_w,
                    cthw_values: cthw,
                };
                vid.validate(vis_spec.temporal_patch_size, vis_spec.patch_size)?;
                video = Some(vid);
            }
            VideoPayload::Url(url) => {
                return Err(format!(
                    "remote video URL '{url}' fetching is disabled; send a data URI or raw 'pixel_values' [3, T, H, W]"
                ));
            }
        }
    }

    let mut audio: Option<AudioMelInput> = None;
    for item in &media.audios {
        if audio.is_some() {
            break;
        }
        match item {
            AudioPayload::Mel(tensor) => {
                if tensor.shape.len() != 2 {
                    return Err(format!(
                        "audio mel must have 2D shape [num_mel_bins, num_frames], got {:?}",
                        tensor.shape
                    ));
                }
                let mel = AudioMelInput {
                    num_mel_bins: u32::try_from(tensor.shape[0])
                        .map_err(|_| "num_mel_bins exceeds u32".to_string())?,
                    num_frames: u32::try_from(tensor.shape[1])
                        .map_err(|_| "num_frames exceeds u32".to_string())?,
                    mel_values: tensor.to_f32_values()?,
                };
                mel.validate(aud_spec.n_mels)?;
                audio = Some(mel);
            }
            AudioPayload::EncodedBytes { format, bytes } => {
                let (sr, pcm) = decode_audio_bytes_mono_f32(format, bytes, aud_spec.sample_rate)?;
                let mel = pcm_to_log_mel(&pcm, sr, aud_spec)?;
                mel.validate(aud_spec.n_mels)?;
                audio = Some(mel);
            }
            AudioPayload::Url(url) => {
                return Err(format!(
                    "remote audio URL '{url}' fetching is disabled; send a data URI or raw 'mel' [num_mel_bins, num_frames]"
                ));
            }
        }
    }

    let vlm = if image.is_some() || video.is_some() {
        Some(VlmMediaInput { image, video })
    } else {
        None
    };
    Ok((vlm, audio))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_bmp_24(width: u32, height: u32, rgb: [u8; 3]) -> Vec<u8> {
        let row_raw = (width * 3) as usize;
        let stride = (row_raw + 3) & !3;
        let img_bytes = stride * height as usize;
        let file_size = 54 + img_bytes;
        let mut out = vec![0u8; file_size];
        out[0..2].copy_from_slice(b"BM");
        out[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
        out[10..14].copy_from_slice(&54u32.to_le_bytes());
        out[14..18].copy_from_slice(&40u32.to_le_bytes());
        out[18..22].copy_from_slice(&(width as i32).to_le_bytes());
        out[22..26].copy_from_slice(&(height as i32).to_le_bytes());
        out[26..28].copy_from_slice(&1u16.to_le_bytes());
        out[28..30].copy_from_slice(&24u16.to_le_bytes());
        for y in 0..height as usize {
            for x in 0..width as usize {
                let off = 54 + y * stride + x * 3;
                out[off] = rgb[2];
                out[off + 1] = rgb[1];
                out[off + 2] = rgb[0];
            }
        }
        out
    }

    fn make_wav_16bit(sr: u32, samples: &[i16]) -> Vec<u8> {
        let data_len = (samples.len() * 2) as u32;
        let mut out = Vec::with_capacity(44 + data_len as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_len).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&1u16.to_le_bytes()); // mono
        out.extend_from_slice(&sr.to_le_bytes());
        out.extend_from_slice(&(sr * 2).to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn smart_resize_honors_patch_and_merge_size() {
        let spec = VisionPreprocessorSpec {
            patch_size: 16,
            merge_size: 2,
            shortest_edge: Some(65_536),
            longest_edge: Some(16_777_216),
            ..Default::default()
        };
        let (h, w) = smart_resize_dims(500, 300, &spec, false);
        assert_eq!(h % 32, 0);
        assert_eq!(w % 32, 0);
        assert!((h as u64) * (w as u64) >= 65_536);
        assert!((h as u64) * (w as u64) <= DEFAULT_MAX_PIXELS_CAP);
    }

    #[test]
    fn bmp_and_pnm_decode_and_validate_with_vlm_spec() {
        let vis = VisionPreprocessorSpec {
            patch_size: 16,
            merge_size: 2,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            shortest_edge: Some(1024),
            longest_edge: Some(65_536),
            ..Default::default()
        };
        let bmp = make_bmp_24(32, 32, [255, 128, 0]);
        let payload = MediaPayload {
            images: vec![ImagePayload::EncodedBytes {
                mime_type: "image/bmp".to_string(),
                bytes: bmp,
            }],
            videos: vec![],
            audios: vec![],
        };
        let spec = MediaPreprocessorSpec {
            vision: Some(vis.clone()),
            audio: None,
        };
        let (vlm, aud) = decode_media_for_spec(&payload, &spec).expect("decode bmp");
        assert!(aud.is_none());
        let img = vlm.expect("vlm").image.expect("img");
        img.validate(vis.patch_size).expect("valid patch dims");
        assert_eq!((img.height, img.width), (32, 32));
        // Red channel 255 -> (1.0 - 0.5) / 0.5 = 1.0, Blue channel 0 -> -1.0
        assert!((img.chw_values[0] - 1.0).abs() < 1e-4);
        assert!((img.chw_values[2 * 32 * 32] - (-1.0)).abs() < 1e-4);

        // PPM P6 decode
        let ppm = b"P6\n# test\n2 2\n255\n\xff\x00\x00\x00\xff\x00\x00\x00\xff\xff\xff\xff";
        let decoded = decode_pnm(ppm).expect("decode ppm");
        assert_eq!((decoded.width, decoded.height), (2, 2));
        assert_eq!(&decoded.rgb[0..6], &[255, 0, 0, 0, 255, 0]);
    }

    #[test]
    fn wav_pcm_decodes_to_valid_audio_mel_input() {
        let pcm: Vec<i16> = (0..1600)
            .map(|i| (((i as f32) * 0.1).sin() * 16000.0) as i16)
            .collect();
        let wav = make_wav_16bit(16_000, &pcm);
        let aud_spec = AudioPreprocessorSpec {
            sample_rate: 16_000,
            n_mels: 80,
            n_fft: 256,
            hop_length: 160,
            chunk_length: None,
            audio_input_frames: Some(70),
            source: "test".to_string(),
        };
        let payload = MediaPayload {
            images: vec![],
            videos: vec![],
            audios: vec![AudioPayload::EncodedBytes {
                format: "wav".to_string(),
                bytes: wav,
            }],
        };
        let spec = MediaPreprocessorSpec {
            vision: None,
            audio: Some(aud_spec.clone()),
        };
        let (vlm, aud) = decode_media_for_spec(&payload, &spec).expect("decode wav");
        assert!(vlm.is_none());
        let mel = aud.expect("mel");
        mel.validate(aud_spec.n_mels).expect("valid mel");
        assert_eq!(mel.num_mel_bins, 80);
        assert!(mel.num_frames >= 1);
    }

    #[test]
    fn remote_url_and_corrupt_bytes_fail_loudly() {
        let spec = MediaPreprocessorSpec::default();
        let url_payload = MediaPayload {
            images: vec![ImagePayload::Url("https://example.com/a.png".to_string())],
            videos: vec![],
            audios: vec![],
        };
        assert!(decode_media_for_spec(&url_payload, &spec).is_err());

        let corrupt = MediaPayload {
            images: vec![ImagePayload::EncodedBytes {
                mime_type: "image/png".to_string(),
                bytes: vec![0, 1, 2, 3],
            }],
            videos: vec![],
            audios: vec![],
        };
        assert!(decode_media_for_spec(&corrupt, &spec).is_err());
    }
}

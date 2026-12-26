// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Multimodal payload decoding, chat message normalization, and stop-sequence parsing.
//!
//! Validates and normalizes OpenAI-compatible `messages` arrays (including developer role,
//! content-part arrays, base64/data-URI media blobs, and raw numeric `pixel_values`/`mel`
//! tensors) before handing them to chat templates and multimodal runners.
//!
//! Used by: `crate::serve::openai_api::{types, completions, mod}`, `crate::cli::serve`.
//! Calls: `crate::next_gen_runtime::{multimodal_vlm, multimodal_audio}`, `serde_json`.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Normalized chat message ready to pass to `minijinja` chat templates.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NormalizedMessage {
    pub role: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Value>,
}

/// Validated raw numeric media tensor decoded from JSON (`pixel_values` or `mel`).
///
/// Used by: `ImagePayload`, `VideoPayload`, `AudioPayload`, and downstream multimodal frontends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaTensorPayload {
    pub shape: Vec<usize>,
    pub dtype: String,
    pub data_bytes: Vec<u8>,
}

/// Decoded image payload extracted from an OpenAI chat message part or top-level field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImagePayload {
    Url(String),
    EncodedBytes { mime_type: String, bytes: Vec<u8> },
    PixelValues(MediaTensorPayload),
}

/// Decoded video payload extracted from an OpenAI chat message part or top-level field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VideoPayload {
    Url(String),
    EncodedBytes { mime_type: String, bytes: Vec<u8> },
    PixelValues(MediaTensorPayload),
}

/// Decoded audio payload extracted from an OpenAI chat message part or top-level field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioPayload {
    Url(String),
    EncodedBytes { format: String, bytes: Vec<u8> },
    Mel(MediaTensorPayload),
}

/// Aggregated multimodal payloads attached to a single `/v1/chat/completions` request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MediaPayload {
    pub images: Vec<ImagePayload>,
    pub videos: Vec<VideoPayload>,
    pub audios: Vec<AudioPayload>,
}

impl MediaTensorPayload {
    /// Validate tensor dtype, non-zero positive dimensions, byte length, and platform bounds
    /// without allocating converted `f32` elements.
    pub fn validate_spec(&self) -> Result<(usize, usize), String> {
        let elem_bytes = media_dtype_elem_bytes(&self.dtype)?;
        let mut total_elems: usize = 1;
        for &dim in &self.shape {
            if dim == 0 {
                return Err(format!("media tensor shape {:?} contains zero dimension", self.shape));
            }
            total_elems = total_elems
                .checked_mul(dim)
                .ok_or_else(|| "media tensor element count overflow".to_string())?;
        }
        let expected_bytes = total_elems
            .checked_mul(elem_bytes)
            .ok_or_else(|| "media tensor byte size overflow".to_string())?;
        if self.data_bytes.len() != expected_bytes {
            return Err(format!(
                "media tensor byte length {} does not match expected {} for shape {:?} dtype '{}'",
                self.data_bytes.len(),
                expected_bytes,
                self.shape,
                self.dtype
            ));
        }
        Ok((total_elems, expected_bytes))
    }

    /// Convert validated raw tensor bytes (`bf16`, `f16`, `f32`, or `u8`) losslessly into `f32`
    /// elements for [`crate::next_gen_runtime::multimodal_vlm`] /
    /// [`crate::next_gen_runtime::multimodal_audio`] frontends.
    pub fn to_f32_values(&self) -> Result<Vec<f32>, String> {
        use crate::common::float_formats::{bf16_to_f32, f16_bits_to_f32};
        let _ = self.validate_spec()?;
        match self.dtype.as_str() {
            "f32" => Ok(self
                .data_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            "bf16" => Ok(self
                .data_bytes
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect()),
            "f16" => Ok(self
                .data_bytes
                .chunks_exact(2)
                .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect()),
            "u8" => Ok(self.data_bytes.iter().map(|&b| f32::from(b)).collect()),
            other => Err(format!("unsupported media tensor dtype '{other}'")),
        }
    }
}

impl MediaPayload {
    /// Returns `true` when no image, video, or audio payloads were supplied.
    pub fn is_empty(&self) -> bool {
        self.images.is_empty() && self.videos.is_empty() && self.audios.is_empty()
    }

    /// Returns `true` when at least one numeric image or video `pixel_values` tensor is present.
    pub fn has_vlm_tensor(&self) -> bool {
        self.images
            .iter()
            .any(|i| matches!(i, ImagePayload::PixelValues(_)))
            || self
                .videos
                .iter()
                .any(|v| matches!(v, VideoPayload::PixelValues(_)))
    }

    /// Returns `true` when at least one numeric audio `mel` tensor is present.
    pub fn has_audio_tensor(&self) -> bool {
        self.audios
            .iter()
            .any(|a| matches!(a, AudioPayload::Mel(_)))
    }

    /// Validate that every attached modality has a well-formed numeric tensor (`pixel_values` /
    /// `mel`), failing loudly when raw encoded containers (PNG/JPEG/MP4/WAV) or remote URLs are
    /// supplied without a corresponding numeric tensor (zero external decoder crates).
    pub fn validate_numeric_media(&self) -> Result<(), String> {
        let mut has_image_tensor = false;
        let mut has_image_non_tensor = false;
        for item in &self.images {
            match item {
                ImagePayload::PixelValues(tensor) => {
                    if !has_image_tensor {
                        if tensor.shape.len() != 3 || tensor.shape[0] != 3 {
                            return Err(format!(
                                "image pixel_values must have CHW shape [3, H, W], got {:?}",
                                tensor.shape
                            ));
                        }
                        u32::try_from(tensor.shape[1])
                            .map_err(|_| "image height exceeds u32".to_string())?;
                        u32::try_from(tensor.shape[2])
                            .map_err(|_| "image width exceeds u32".to_string())?;
                        let _ = tensor.validate_spec()?;
                        has_image_tensor = true;
                    }
                }
                ImagePayload::EncodedBytes { .. } | ImagePayload::Url(_) => {
                    has_image_non_tensor = true;
                }
            }
        }
        if has_image_non_tensor && !has_image_tensor {
            return Err(
                "encoded image container decoding (PNG/JPEG/etc.) and remote URL fetching are not \
                 supported without external decoder crates; supply numeric 'pixel_values' with \
                 CHW shape [3, H, W]"
                    .to_string(),
            );
        }

        let mut has_video_tensor = false;
        let mut has_video_non_tensor = false;
        for item in &self.videos {
            match item {
                VideoPayload::PixelValues(tensor) => {
                    if !has_video_tensor {
                        if tensor.shape.len() != 4 || tensor.shape[0] != 3 {
                            return Err(format!(
                                "video pixel_values must have CTHW shape [3, T, H, W], got {:?}",
                                tensor.shape
                            ));
                        }
                        u32::try_from(tensor.shape[1])
                            .map_err(|_| "video frames exceeds u32".to_string())?;
                        u32::try_from(tensor.shape[2])
                            .map_err(|_| "video height exceeds u32".to_string())?;
                        u32::try_from(tensor.shape[3])
                            .map_err(|_| "video width exceeds u32".to_string())?;
                        let _ = tensor.validate_spec()?;
                        has_video_tensor = true;
                    }
                }
                VideoPayload::EncodedBytes { .. } | VideoPayload::Url(_) => {
                    has_video_non_tensor = true;
                }
            }
        }
        if has_video_non_tensor && !has_video_tensor {
            return Err(
                "encoded video container decoding and remote URL fetching are not supported \
                 without external decoder crates; supply numeric 'pixel_values' with CTHW shape \
                 [3, T, H, W]"
                    .to_string(),
            );
        }

        let mut has_audio_tensor = false;
        let mut has_audio_non_tensor = false;
        for item in &self.audios {
            match item {
                AudioPayload::Mel(tensor) => {
                    if !has_audio_tensor {
                        if tensor.shape.len() != 2 {
                            return Err(format!(
                                "audio mel must have 2D shape [num_mel_bins, num_frames], got {:?}",
                                tensor.shape
                            ));
                        }
                        u32::try_from(tensor.shape[0])
                            .map_err(|_| "num_mel_bins exceeds u32".to_string())?;
                        u32::try_from(tensor.shape[1])
                            .map_err(|_| "num_frames exceeds u32".to_string())?;
                        let _ = tensor.validate_spec()?;
                        has_audio_tensor = true;
                    }
                }
                AudioPayload::EncodedBytes { .. } | AudioPayload::Url(_) => {
                    has_audio_non_tensor = true;
                }
            }
        }
        if has_audio_non_tensor && !has_audio_tensor {
            return Err(
                "encoded audio container decoding (WAV/MP3/etc.) and remote URL fetching are not \
                 supported without external decoder crates; supply numeric 'mel' with 2D shape \
                 [num_mel_bins, num_frames]"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// Convert any raw `pixel_values` image/video tensors into a `VlmMediaInput`.
    /// Returns `Ok(None)` if only URL/encoded bytes (no raw pixel tensors) were attached.
    pub fn to_vlm_media_input(
        &self,
    ) -> Result<Option<crate::next_gen_runtime::multimodal_vlm::VlmMediaInput>, String> {
        use crate::next_gen_runtime::multimodal_vlm::{
            VlmImageInput, VlmMediaInput, VlmVideoInput,
        };
        let mut image = None;
        for item in &self.images {
            if let ImagePayload::PixelValues(tensor) = item {
                if tensor.shape.len() != 3 || tensor.shape[0] != 3 {
                    return Err(format!(
                        "image pixel_values must have CHW shape [3, H, W], got {:?}",
                        tensor.shape
                    ));
                }
                image = Some(VlmImageInput {
                    height: u32::try_from(tensor.shape[1])
                        .map_err(|_| "image height exceeds u32".to_string())?,
                    width: u32::try_from(tensor.shape[2])
                        .map_err(|_| "image width exceeds u32".to_string())?,
                    chw_values: tensor.to_f32_values()?,
                });
                break;
            }
        }
        let mut video = None;
        for item in &self.videos {
            if let VideoPayload::PixelValues(tensor) = item {
                if tensor.shape.len() != 4 || tensor.shape[0] != 3 {
                    return Err(format!(
                        "video pixel_values must have CTHW shape [3, T, H, W], got {:?}",
                        tensor.shape
                    ));
                }
                video = Some(VlmVideoInput {
                    frames: u32::try_from(tensor.shape[1])
                        .map_err(|_| "video frames exceeds u32".to_string())?,
                    height: u32::try_from(tensor.shape[2])
                        .map_err(|_| "video height exceeds u32".to_string())?,
                    width: u32::try_from(tensor.shape[3])
                        .map_err(|_| "video width exceeds u32".to_string())?,
                    cthw_values: tensor.to_f32_values()?,
                });
                break;
            }
        }
        if image.is_none() && video.is_none() {
            Ok(None)
        } else {
            Ok(Some(VlmMediaInput { image, video }))
        }
    }

    /// Convert any raw `mel` spectrogram tensor into an `AudioMelInput`.
    /// Returns `Ok(None)` if only URL/encoded audio bytes (no raw mel tensor) were attached.
    pub fn to_audio_mel_input(
        &self,
    ) -> Result<Option<crate::next_gen_runtime::multimodal_audio::AudioMelInput>, String> {
        use crate::next_gen_runtime::multimodal_audio::AudioMelInput;
        for item in &self.audios {
            if let AudioPayload::Mel(tensor) = item {
                if tensor.shape.len() != 2 {
                    return Err(format!(
                        "audio mel must have 2D shape [num_mel_bins, num_frames], got {:?}",
                        tensor.shape
                    ));
                }
                return Ok(Some(AudioMelInput {
                    num_mel_bins: u32::try_from(tensor.shape[0])
                        .map_err(|_| "num_mel_bins exceeds u32".to_string())?,
                    num_frames: u32::try_from(tensor.shape[1])
                        .map_err(|_| "num_frames exceeds u32".to_string())?,
                    mel_values: tensor.to_f32_values()?,
                }));
            }
        }
        Ok(None)
    }
}

const MAX_MEDIA_DECODED_BYTES: usize = 64 * 1024 * 1024;

/// Strictly decode RFC-4648 base64 (ignoring ASCII whitespace) with zero external dependencies.
fn decode_base64_strict(input: &str) -> Result<Vec<u8>, String> {
    let mut cleaned = Vec::with_capacity(input.len());
    for byte in input.bytes() {
        if matches!(byte, b' ' | b'\n' | b'\r' | b'\t') {
            continue;
        }
        cleaned.push(byte);
    }
    if cleaned.is_empty() {
        return Err("base64 payload is empty".to_string());
    }
    if cleaned.len() % 4 != 0 {
        return Err("base64 payload length must be a multiple of 4".to_string());
    }
    let max_out = (cleaned.len() / 4) * 3;
    if max_out > MAX_MEDIA_DECODED_BYTES + 3 {
        return Err(format!(
            "base64 payload exceeds maximum size of {} bytes",
            MAX_MEDIA_DECODED_BYTES
        ));
    }
    let decode_sextet = |b: u8| -> Result<u8, String> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(format!("invalid base64 byte 0x{b:02X}")),
        }
    };

    let mut out = Vec::with_capacity(max_out);
    let num_chunks = cleaned.len() / 4;
    for (chunk_idx, chunk) in cleaned.chunks_exact(4).enumerate() {
        let is_last = chunk_idx + 1 == num_chunks;
        let pad2 = chunk[2] == b'=';
        let pad3 = chunk[3] == b'=';
        if (pad2 && !pad3) || ((pad2 || pad3) && !is_last) {
            return Err("invalid base64 padding position".to_string());
        }
        let v0 = decode_sextet(chunk[0])?;
        let v1 = decode_sextet(chunk[1])?;
        out.push((v0 << 2) | (v1 >> 4));
        if !pad2 {
            let v2 = decode_sextet(chunk[2])?;
            out.push(((v1 & 0x0F) << 4) | (v2 >> 2));
            if !pad3 {
                let v3 = decode_sextet(chunk[3])?;
                out.push(((v2 & 0x03) << 6) | v3);
            }
        }
    }
    if out.len() > MAX_MEDIA_DECODED_BYTES {
        return Err(format!(
            "decoded media payload ({} bytes) exceeds limit of {} bytes",
            out.len(),
            MAX_MEDIA_DECODED_BYTES
        ));
    }
    Ok(out)
}

/// Parse `data:<mime>;base64,<payload>` into `(mime_type, decoded_bytes)`.
fn parse_base64_data_uri(uri: &str) -> Result<Option<(String, Vec<u8>)>, String> {
    let Some(rest) = uri.strip_prefix("data:") else {
        return Ok(None);
    };
    let (meta, payload) = rest
        .split_once(',')
        .ok_or_else(|| "malformed data URI: missing ',' separator".to_string())?;
    let Some(mime_raw) = meta.strip_suffix(";base64") else {
        return Err("data URI must use ';base64' encoding".to_string());
    };
    let mime_type = mime_raw.trim().to_ascii_lowercase();
    if mime_type.is_empty() {
        return Err("data URI missing MIME type".to_string());
    }
    let bytes = decode_base64_strict(payload)?;
    Ok(Some((mime_type, bytes)))
}

fn media_dtype_elem_bytes(dtype: &str) -> Result<usize, String> {
    match dtype {
        "u8" => Ok(1),
        "bf16" | "f16" => Ok(2),
        "f32" => Ok(4),
        other => Err(format!(
            "unsupported media tensor dtype '{other}' (expected 'u8', 'bf16', 'f16', or 'f32')"
        )),
    }
}

/// Parse a structured JSON tensor object (`shape`, `dtype`, and `data_b64` or `data`).
fn parse_media_tensor(
    val: &Value,
    field_name: &str,
    allowed_ranks: &[usize],
) -> Result<MediaTensorPayload, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| format!("'{field_name}' must be an object with 'shape' and 'data_b64'/'data'"))?;
    let shape_arr = obj
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("'{field_name}.shape' must be an array of positive integers"))?;
    if !allowed_ranks.contains(&shape_arr.len()) {
        return Err(format!(
            "'{field_name}.shape' has rank {} (expected one of {:?})",
            shape_arr.len(),
            allowed_ranks
        ));
    }
    let mut shape = Vec::with_capacity(shape_arr.len());
    let mut total_elems: usize = 1;
    for dim_val in shape_arr {
        let dim_u64 = dim_val
            .as_u64()
            .filter(|&d| d > 0)
            .ok_or_else(|| format!("'{field_name}.shape' dimensions must be positive integers"))?;
        let dim = usize::try_from(dim_u64)
            .map_err(|_| format!("'{field_name}.shape' dimension exceeds platform usize"))?;
        total_elems = total_elems
            .checked_mul(dim)
            .ok_or_else(|| format!("'{field_name}.shape' element count overflow"))?;
        shape.push(dim);
    }

    let dtype = obj
        .get("dtype")
        .and_then(Value::as_str)
        .unwrap_or("f32")
        .trim()
        .to_ascii_lowercase();
    let elem_bytes = media_dtype_elem_bytes(&dtype)?;
    let expected_bytes = total_elems
        .checked_mul(elem_bytes)
        .ok_or_else(|| format!("'{field_name}' byte size overflow"))?;
    if expected_bytes > MAX_MEDIA_DECODED_BYTES {
        return Err(format!(
            "'{field_name}' byte size ({expected_bytes}) exceeds maximum of {MAX_MEDIA_DECODED_BYTES}"
        ));
    }

    let data_bytes = if let Some(b64) = obj.get("data_b64").and_then(Value::as_str) {
        let bytes = decode_base64_strict(b64)?;
        if bytes.len() != expected_bytes {
            return Err(format!(
                "'{field_name}.data_b64' decoded to {} bytes, expected {} bytes for shape {:?} dtype '{}'",
                bytes.len(),
                expected_bytes,
                shape,
                dtype
            ));
        }
        bytes
    } else if let Some(arr) = obj.get("data").and_then(Value::as_array) {
        if arr.len() != total_elems {
            return Err(format!(
                "'{field_name}.data' has {} elements, expected {} for shape {:?}",
                arr.len(),
                total_elems,
                shape
            ));
        }
        let mut bytes = Vec::with_capacity(expected_bytes);
        match dtype.as_str() {
            "u8" => {
                for (i, item) in arr.iter().enumerate() {
                    let v = item
                        .as_u64()
                        .filter(|&n| n <= u8::MAX as u64)
                        .ok_or_else(|| format!("'{field_name}.data[{i}]' must be integer 0..=255"))?
                        as u8;
                    bytes.push(v);
                }
            }
            "bf16" | "f16" => {
                for (i, item) in arr.iter().enumerate() {
                    let bits = item
                        .as_u64()
                        .filter(|&n| n <= u16::MAX as u64)
                        .ok_or_else(|| {
                            format!(
                                "'{field_name}.data[{i}]' must be raw uint16 bits (0..=65535) for dtype '{dtype}'"
                            )
                        })? as u16;
                    bytes.extend_from_slice(&bits.to_le_bytes());
                }
            }
            "f32" => {
                for (i, item) in arr.iter().enumerate() {
                    let v = item
                        .as_f64()
                        .ok_or_else(|| format!("'{field_name}.data[{i}]' must be numeric for dtype 'f32'"))?
                        as f32;
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            _ => unreachable!("dtype already validated"),
        }
        bytes
    } else {
        return Err(format!("'{field_name}' must contain 'data_b64' or 'data'"));
    };

    Ok(MediaTensorPayload {
        shape,
        dtype,
        data_bytes,
    })
}

fn parse_url_or_data_uri(
    raw_url: &str,
    field_name: &str,
    default_mime: &str,
) -> Result<(Option<String>, Option<(String, Vec<u8>)>), String> {
    let trimmed = raw_url.trim();
    if trimmed.is_empty() {
        return Err(format!("'{field_name}' URL must not be empty"));
    }
    if let Some((mime, bytes)) = parse_base64_data_uri(trimmed)? {
        let resolved_mime = if mime.is_empty() {
            default_mime.to_string()
        } else {
            mime
        };
        Ok((None, Some((resolved_mime, bytes))))
    } else {
        Ok((Some(trimmed.to_string()), None))
    }
}

fn parse_image_value(val: &Value, field_name: &str) -> Result<ImagePayload, String> {
    if let Some(url_str) = val.as_str() {
        return match parse_url_or_data_uri(url_str, field_name, "image/octet-stream")? {
            (Some(url), None) => Ok(ImagePayload::Url(url)),
            (None, Some((mime_type, bytes))) => Ok(ImagePayload::EncodedBytes { mime_type, bytes }),
            _ => unreachable!(),
        };
    }
    let obj = val
        .as_object()
        .ok_or_else(|| format!("'{field_name}' must be a URL string or object"))?;
    if let Some(url_str) = obj.get("url").and_then(Value::as_str) {
        return match parse_url_or_data_uri(url_str, field_name, "image/octet-stream")? {
            (Some(url), None) => Ok(ImagePayload::Url(url)),
            (None, Some((mime_type, bytes))) => Ok(ImagePayload::EncodedBytes { mime_type, bytes }),
            _ => unreachable!(),
        };
    }
    if let Some(pv) = obj.get("pixel_values") {
        let tensor = parse_media_tensor(pv, &format!("{field_name}.pixel_values"), &[3])?;
        return Ok(ImagePayload::PixelValues(tensor));
    }
    Err(format!("'{field_name}' requires 'url' or 'pixel_values'"))
}

fn parse_video_value(val: &Value, field_name: &str) -> Result<VideoPayload, String> {
    if let Some(url_str) = val.as_str() {
        return match parse_url_or_data_uri(url_str, field_name, "video/octet-stream")? {
            (Some(url), None) => Ok(VideoPayload::Url(url)),
            (None, Some((mime_type, bytes))) => Ok(VideoPayload::EncodedBytes { mime_type, bytes }),
            _ => unreachable!(),
        };
    }
    let obj = val
        .as_object()
        .ok_or_else(|| format!("'{field_name}' must be a URL string or object"))?;
    if let Some(url_str) = obj.get("url").and_then(Value::as_str) {
        return match parse_url_or_data_uri(url_str, field_name, "video/octet-stream")? {
            (Some(url), None) => Ok(VideoPayload::Url(url)),
            (None, Some((mime_type, bytes))) => Ok(VideoPayload::EncodedBytes { mime_type, bytes }),
            _ => unreachable!(),
        };
    }
    if let Some(pv) = obj.get("pixel_values") {
        let tensor = parse_media_tensor(pv, &format!("{field_name}.pixel_values"), &[4])?;
        return Ok(VideoPayload::PixelValues(tensor));
    }
    Err(format!("'{field_name}' requires 'url' or 'pixel_values'"))
}

fn parse_audio_value(val: &Value, field_name: &str) -> Result<AudioPayload, String> {
    if let Some(url_str) = val.as_str() {
        return match parse_url_or_data_uri(url_str, field_name, "audio/wav")? {
            (Some(url), None) => Ok(AudioPayload::Url(url)),
            (None, Some((mime_type, bytes))) => Ok(AudioPayload::EncodedBytes {
                format: mime_type,
                bytes,
            }),
            _ => unreachable!(),
        };
    }
    let obj = val
        .as_object()
        .ok_or_else(|| format!("'{field_name}' must be a URL string or object"))?;
    if let Some(data_b64) = obj.get("data").and_then(Value::as_str) {
        let format = obj
            .get("format")
            .and_then(Value::as_str)
            .unwrap_or("wav")
            .trim()
            .to_ascii_lowercase();
        if format.is_empty() {
            return Err(format!("'{field_name}.format' must not be empty"));
        }
        let bytes = decode_base64_strict(data_b64)?;
        return Ok(AudioPayload::EncodedBytes { format, bytes });
    }
    if let Some(url_str) = obj.get("url").and_then(Value::as_str) {
        return match parse_url_or_data_uri(url_str, field_name, "audio/wav")? {
            (Some(url), None) => Ok(AudioPayload::Url(url)),
            (None, Some((mime_type, bytes))) => Ok(AudioPayload::EncodedBytes {
                format: mime_type,
                bytes,
            }),
            _ => unreachable!(),
        };
    }
    if let Some(mel) = obj.get("mel") {
        let tensor = parse_media_tensor(mel, &format!("{field_name}.mel"), &[2])?;
        return Ok(AudioPayload::Mel(tensor));
    }
    Err(format!("'{field_name}' requires 'data', 'url', or 'mel'"))
}

/// Extract and validate multimodal media payloads (`image_url`, `video`, `audio`/`input_audio`,
/// `pixel_values`, and `mel`) from both `messages[*].content[*]` parts and top-level request fields.
///
/// Used by: `ServeState::handle_chat_completions`.
/// Calls: `parse_image_value`, `parse_video_value`, `parse_audio_value`, `parse_media_tensor`.
pub fn extract_media_payload(messages_raw: &Value, body: &Value) -> Result<MediaPayload, String> {
    let mut payload = MediaPayload::default();

    if let Some(arr) = messages_raw.as_array() {
        for (msg_idx, msg) in arr.iter().enumerate() {
            let Some(parts) = msg
                .as_object()
                .and_then(|o| o.get("content"))
                .and_then(Value::as_array)
            else {
                continue;
            };
            for (part_idx, part) in parts.iter().enumerate() {
                let Some(pobj) = part.as_object() else {
                    continue;
                };
                let ptype = pobj.get("type").and_then(Value::as_str).unwrap_or("text");
                let label = format!("messages[{msg_idx}].content[{part_idx}]");
                match ptype {
                    "image_url" | "input_image" => {
                        let inner = pobj
                            .get("image_url")
                            .or_else(|| pobj.get("input_image"))
                            .ok_or_else(|| format!("{label} missing '{ptype}' field"))?;
                        payload.images.push(parse_image_value(inner, &label)?);
                    }
                    "video" | "video_url" => {
                        let inner = pobj
                            .get("video")
                            .or_else(|| pobj.get("video_url"))
                            .ok_or_else(|| format!("{label} missing '{ptype}' field"))?;
                        payload.videos.push(parse_video_value(inner, &label)?);
                    }
                    "audio" | "input_audio" => {
                        let inner = pobj
                            .get("input_audio")
                            .or_else(|| pobj.get("audio"))
                            .ok_or_else(|| format!("{label} missing '{ptype}' field"))?;
                        payload.audios.push(parse_audio_value(inner, &label)?);
                    }
                    "pixel_values" => {
                        let pv = pobj
                            .get("pixel_values")
                            .ok_or_else(|| format!("{label} missing 'pixel_values' field"))?;
                        let tensor = parse_media_tensor(pv, &label, &[3, 4])?;
                        if tensor.shape.len() == 3 {
                            payload.images.push(ImagePayload::PixelValues(tensor));
                        } else {
                            payload.videos.push(VideoPayload::PixelValues(tensor));
                        }
                    }
                    "mel" => {
                        let mel = pobj
                            .get("mel")
                            .ok_or_else(|| format!("{label} missing 'mel' field"))?;
                        let tensor = parse_media_tensor(mel, &label, &[2])?;
                        payload.audios.push(AudioPayload::Mel(tensor));
                    }
                    _ => {}
                }
            }
        }
    }

    if let Some(obj) = body.as_object() {
        if let Some(pv) = obj.get("pixel_values").filter(|v| !v.is_null()) {
            let tensor = parse_media_tensor(pv, "pixel_values", &[3, 4])?;
            if tensor.shape.len() == 3 {
                payload.images.push(ImagePayload::PixelValues(tensor));
            } else {
                payload.videos.push(VideoPayload::PixelValues(tensor));
            }
        }
        if let Some(mel) = obj.get("mel").filter(|v| !v.is_null()) {
            let tensor = parse_media_tensor(mel, "mel", &[2])?;
            payload.audios.push(AudioPayload::Mel(tensor));
        }
        if let Some(img) = obj.get("image_url").filter(|v| !v.is_null()) {
            payload.images.push(parse_image_value(img, "image_url")?);
        }
        if let Some(vid) = obj.get("video").filter(|v| !v.is_null()) {
            payload.videos.push(parse_video_value(vid, "video")?);
        }
        if let Some(aud) = obj.get("audio").filter(|v| !v.is_null()) {
            payload.audios.push(parse_audio_value(aud, "audio")?);
        }
    }

    Ok(payload)
}

/// Normalize one OpenAI `messages[i]` JSON object.
///
/// - Accepts `content` as plain string, `null`, or multimodal array of parts
///   (`[{"type":"text","text":"..."}]`, extracting text parts cleanly).
/// - Maps `"role": "developer"` to `"system"` for Jinja template compatibility.
/// - Preserves `"role": "tool"`, `tool_call_id`, `name`, and `assistant.tool_calls`.
pub fn normalize_messages(raw: &Value) -> Result<Vec<NormalizedMessage>, String> {
    let arr = raw
        .as_array()
        .ok_or_else(|| "'messages' must be an array".to_string())?;
    if arr.is_empty() {
        return Err("'messages' must not be empty".to_string());
    }
    let mut out = Vec::with_capacity(arr.len());
    for (idx, msg) in arr.iter().enumerate() {
        let obj = msg
            .as_object()
            .ok_or_else(|| format!("messages[{}] must be an object", idx))?;
        let raw_role = obj
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("messages[{}] missing string 'role'", idx))?
            .trim();
        let role = if raw_role.eq_ignore_ascii_case("developer") {
            "system".to_string()
        } else {
            raw_role.to_ascii_lowercase()
        };

        let content = match obj.get("content") {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(parts)) => {
                let mut joined = String::new();
                for part in parts {
                    if let Some(pobj) = part.as_object() {
                        let ptype = pobj.get("type").and_then(Value::as_str).unwrap_or("text");
                        if ptype == "text" || ptype == "input_text" {
                            if let Some(txt) = pobj.get("text").and_then(Value::as_str) {
                                joined.push_str(txt);
                            }
                        }
                    } else if let Some(txt) = part.as_str() {
                        joined.push_str(txt);
                    }
                }
                joined
            }
            Some(other) => {
                return Err(format!(
                    "messages[{}].content must be string, array, or null (got {})",
                    idx, other
                ));
            }
        };

        let name = obj.get("name").and_then(Value::as_str).map(String::from);
        let tool_call_id = obj
            .get("tool_call_id")
            .and_then(Value::as_str)
            .map(String::from);
        let tool_calls = obj.get("tool_calls").cloned();

        out.push(NormalizedMessage {
            role,
            content,
            name,
            tool_call_id,
            tool_calls,
        });
    }
    Ok(out)
}

/// Extract stop sequences from OpenAI `stop` (string, array of strings, or null).
pub fn parse_stop_sequences(val: Option<&Value>) -> Result<Vec<String>, String> {
    match val {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => {
            if s.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![s.clone()])
            }
        }
        Some(Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let s = item
                    .as_str()
                    .ok_or_else(|| "'stop' array elements must be strings".to_string())?;
                if !s.is_empty() {
                    out.push(s.to_string());
                }
            }
            Ok(out)
        }
        Some(_) => Err("'stop' must be a string or array of strings".to_string()),
    }
}

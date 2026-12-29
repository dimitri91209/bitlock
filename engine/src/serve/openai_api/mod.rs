// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! OpenAI-compatible HTTP/SSE request router and control-plane API (`bitlock --serve`).
//!
//! Decouples HTTP framing (`crate::serve::http`) and output framing (`crate::serve::tool_parser`)
//! from the concrete GPU runner behind the [`ServeEngine`] trait so every endpoint, normalization
//! rule, stop-sequence lookahead, `<think>` split, tool-call parse, context-overflow `400`,
//! lock-free `/api/stop`, and disconnect abort can be integration-tested over `127.0.0.1:0`
//! with or without a live GPU checkpoint.
//!
//! Used by: `crate::cli::serve`.
//! Calls: `crate::serve::http`, `crate::serve::tool_parser`, `serde_json`.

mod completions;
mod media;
mod media_decode;
mod router;
mod types;

#[cfg(test)]
mod tests;

pub use media::{
    extract_media_payload, normalize_messages, parse_stop_sequences, AudioPayload, ImagePayload,
    MediaPayload, MediaTensorPayload, NormalizedMessage, VideoPayload,
};
pub use media_decode::{decode_media_for_spec, find_ffmpeg_exe, smart_resize_dims};
pub use router::{run_http_server, run_http_server_rebindable, ServeState};
pub use types::{
    CkptConfigSnapshot, EngineStatusSnapshot, GenerationParams, GenerationStats, LoadModelRequest,
    RuntimeConfigSnapshot, ServeEngine, ServerVersions, UpdateCkptConfigRequest,
    UpdateRuntimeConfigRequest,
};

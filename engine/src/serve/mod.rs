// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Native offline Rust serving stack (`bitlock --serve`): checkpoint metadata, pure-Rust
//! Hugging Face `tokenizers` + `minijinja` chat templates, OpenAI-compatible HTTP/1.1 + SSE
//! server, tool-call parsers, persistent append-only KV disk cache, and embedded browser UI.
//!
//! Used by: `crate::cli::commands_serve`, `crate::cli::commands_update`, and integration tests.

pub mod fs_browser;
pub mod http;
pub mod kv_disk_cache;
pub mod model_metadata;
pub mod openai_api;
pub mod tokenizer;
pub mod tool_parser;

/// Compile-time BitLock version ingested from repo root `VERSION`.
pub const BITLOCK_VERSION: &str = env!("BITLOCK_VERSION");

/// Compile-time vendored `tokenizers` version extracted from `engine/Cargo.lock`.
pub const TOKENIZERS_VERSION: &str = env!("BITLOCK_DEP_TOKENIZERS_VERSION");

/// Compile-time vendored `minijinja` version extracted from `engine/Cargo.lock`.
pub const MINIJINJA_VERSION: &str = env!("BITLOCK_DEP_MINIJINJA_VERSION");

/// Compile-time vendored `minijinja-contrib` version extracted from `engine/Cargo.lock`.
pub const MINIJINJA_CONTRIB_VERSION: &str = env!("BITLOCK_DEP_MINIJINJA_CONTRIB_VERSION");

/// Embedded single-file offline browser chat UI (`engine/src/serve/ui.html`).
pub const EMBEDDED_UI_HTML: &str = include_str!("ui.html");

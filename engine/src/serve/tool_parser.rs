// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Streaming output framing: stop-sequence lookahead, `<think>` splitter, and tool-call parsers.
//!
//! All helpers operate incrementally on UTF-8 text chunks across SSE token boundaries so:
//! 1. Partial stop-sequence suffixes are held back until either completed (stopped cleanly
//!    without leaking the stop string) or disproved by subsequent characters.
//! 2. `<think>...</think>` blocks are split cleanly into `reasoning_content` vs. `content`
//!    (or suppressed when `enable_thinking == false`), even when tags split mid-token.
//! 3. Model-emitted tool calls (`<tool_call>{...}</tool_call>` for Qwen3/Hermes and
//!    fenced JSON-block fallback) are extracted into OpenAI `tool_calls` payloads.
//!
//! Used by: `crate::serve::openai_api`.
//! Calls: `serde_json`, `std::sync::atomic`.

use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_TOOL_CALL_ID: AtomicU64 = AtomicU64::new(1);

/// Generate a unique OpenAI-compatible `call_<N>` tool call identifier.
pub fn next_tool_call_id() -> String {
    let id = NEXT_TOOL_CALL_ID.fetch_add(1, Ordering::Relaxed);
    format!("call_{}", id)
}

/// Incremental UTF-8-safe buffer that withholds suffixes matching prefixes of any stop string.
#[derive(Debug, Clone)]
pub struct StopSequenceBuffer {
    stops: Vec<String>,
    pending: String,
    matched_stop: Option<String>,
}

impl StopSequenceBuffer {
    /// Create a new stop-sequence filter ignoring empty stop strings.
    pub fn new(stops: &[String]) -> Self {
        let filtered: Vec<String> = stops
            .iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect();
        Self {
            stops: filtered,
            pending: String::new(),
            matched_stop: None,
        }
    }

    /// Return `true` if a stop sequence has already been matched.
    pub fn is_stopped(&self) -> bool {
        self.matched_stop.is_some()
    }

    /// Return the matched stop string, if any.
    pub fn matched(&self) -> Option<&str> {
        self.matched_stop.as_deref()
    }

    /// Push newly decoded text and return the safe prefix ready to emit plus optional matched stop.
    pub fn push(&mut self, chunk: &str) -> (String, Option<String>) {
        if self.matched_stop.is_some() {
            return (String::new(), self.matched_stop.clone());
        }
        if self.stops.is_empty() {
            return (chunk.to_string(), None);
        }
        self.pending.push_str(chunk);

        // Find the earliest complete occurrence of any stop string in `pending`.
        let mut earliest: Option<(usize, usize)> = None;
        for (idx, stop) in self.stops.iter().enumerate() {
            if let Some(pos) = self.pending.find(stop.as_str()) {
                match earliest {
                    None => earliest = Some((pos, idx)),
                    Some((best_pos, _)) if pos < best_pos => earliest = Some((pos, idx)),
                    _ => {}
                }
            }
        }
        if let Some((pos, idx)) = earliest {
            let emit = self.pending[..pos].to_string();
            let hit = self.stops[idx].clone();
            self.pending.clear();
            self.matched_stop = Some(hit.clone());
            return (emit, Some(hit));
        }

        // Otherwise hold back the longest suffix of `pending` that is a proper prefix of any stop.
        let mut hold = 0usize;
        for (byte_idx, _) in self.pending.char_indices() {
            let suffix = &self.pending[byte_idx..];
            if self.stops.iter().any(|s| s.starts_with(suffix)) {
                hold = suffix.len();
                break;
            }
        }
        let emit_len = self.pending.len() - hold;
        let emit = self.pending[..emit_len].to_string();
        self.pending.drain(..emit_len);
        (emit, None)
    }

    /// Flush any remaining buffered text at normal end-of-stream (when no stop matched).
    pub fn flush(&mut self) -> String {
        if self.matched_stop.is_some() {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

/// Output produced by one incremental `<think>` splitter step.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ThinkChunk {
    /// Text belonging to `reasoning_content` (inside `<think>...</think>`).
    pub reasoning: String,
    /// User-visible answer text (outside `<think>...</think>`).
    pub content: String,
}

/// Incremental state machine separating `<think>...</think>` from visible answer text.
#[derive(Debug, Clone)]
pub struct ThinkSplitter {
    enabled: bool,
    emit_reasoning: bool,
    in_think: bool,
    saw_close: bool,
    trim_leading_after_close: bool,
    pending: String,
}

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

impl ThinkSplitter {
    /// Create a splitter.
    ///
    /// - When `enabled == false`, `<think>` tags are ignored completely (pass-through).
    /// - When `enabled == true` and `emit_reasoning == false`, reasoning content inside
    ///   `<think>...</think>` is stripped/suppressed (used when client sets `enable_thinking: false`).
    pub fn new(enabled: bool, emit_reasoning: bool) -> Self {
        Self {
            enabled,
            emit_reasoning,
            in_think: false,
            saw_close: false,
            trim_leading_after_close: false,
            pending: String::new(),
        }
    }

    /// Return the longest trailing suffix of `text` that could be a proper prefix of `tag`.
    fn partial_tag_hold(text: &str, tag: &str) -> usize {
        for (byte_idx, _) in text.char_indices() {
            let suffix = &text[byte_idx..];
            if suffix.len() < tag.len() && tag.starts_with(suffix) {
                return suffix.len();
            }
        }
        0
    }

    /// Feed a new chunk of decoded text and return newly settled `reasoning` and `content` slices.
    pub fn push(&mut self, chunk: &str) -> ThinkChunk {
        if !self.enabled {
            return ThinkChunk {
                reasoning: String::new(),
                content: chunk.to_string(),
            };
        }
        self.pending.push_str(chunk);
        let mut out = ThinkChunk::default();

        loop {
            if self.trim_leading_after_close {
                let trimmed_len = self
                    .pending
                    .len()
                    .saturating_sub(self.pending.trim_start_matches(['\r', '\n']).len());
                if trimmed_len > 0 {
                    self.pending.drain(..trimmed_len);
                }
                if !self.pending.is_empty() {
                    self.trim_leading_after_close = false;
                } else {
                    break;
                }
            }

            if self.in_think {
                if let Some(pos) = self.pending.find(THINK_CLOSE) {
                    if self.emit_reasoning {
                        out.reasoning.push_str(&self.pending[..pos]);
                    }
                    self.pending.drain(..pos + THINK_CLOSE.len());
                    self.in_think = false;
                    self.saw_close = true;
                    self.trim_leading_after_close = true;
                    continue;
                }
                let hold = Self::partial_tag_hold(&self.pending, THINK_CLOSE);
                let emit_len = self.pending.len() - hold;
                if emit_len > 0 && self.emit_reasoning {
                    out.reasoning.push_str(&self.pending[..emit_len]);
                }
                self.pending.drain(..emit_len);
                break;
            } else {
                if !self.saw_close {
                    if let Some(pos) = self.pending.find(THINK_OPEN) {
                        out.content.push_str(&self.pending[..pos]);
                        self.pending.drain(..pos + THINK_OPEN.len());
                        self.in_think = true;
                        continue;
                    }
                    let hold = Self::partial_tag_hold(&self.pending, THINK_OPEN);
                    let emit_len = self.pending.len() - hold;
                    if emit_len > 0 {
                        out.content.push_str(&self.pending[..emit_len]);
                    }
                    self.pending.drain(..emit_len);
                    break;
                }
                out.content.push_str(&self.pending);
                self.pending.clear();
                break;
            }
        }
        out
    }

    /// Flush any leftover characters held waiting for a tag completion at end-of-stream.
    pub fn flush(&mut self) -> ThinkChunk {
        let mut out = ThinkChunk::default();
        if self.pending.is_empty() {
            return out;
        }
        if self.in_think {
            if self.emit_reasoning {
                out.reasoning = std::mem::take(&mut self.pending);
            } else {
                self.pending.clear();
            }
        } else {
            out.content = std::mem::take(&mut self.pending);
        }
        out
    }
}

/// Template-family selector for incoming tool-call parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolCallFamily {
    /// Try `<tool_call>...</tool_call>` first, then fenced JSON-block fallback.
    Auto,
    /// Qwen3 / Hermes XML-wrapped `<tool_call>{...}</tool_call>` format.
    Qwen3,
    /// Standalone fenced ```` ```json {...} ``` ```` fallback.
    JsonBlock,
}

/// Parsed OpenAI-compatible function tool call extracted from assistant output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

impl ParsedToolCall {
    /// Serialize as an OpenAI non-streaming `message.tool_calls[i]` JSON object.
    pub fn to_openai_value(&self) -> Value {
        json!({
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments,
            }
        })
    }

    /// Serialize as an OpenAI streaming `delta.tool_calls[i]` JSON object.
    pub fn to_openai_delta(&self, index: usize) -> Value {
        json!({
            "index": index,
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments,
            }
        })
    }
}

/// Parse one JSON object representing `{ "name": "...", "arguments": ... }`.
fn parse_tool_json_object(raw: &str) -> Option<ParsedToolCall> {
    let val: Value = serde_json::from_str(raw.trim()).ok()?;
    let obj = val.as_object()?;
    let name = obj.get("name")?.as_str()?.trim().to_string();
    if name.is_empty() {
        return None;
    }
    let arguments = match obj.get("arguments") {
        Some(Value::String(s)) => s.clone(),
        Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
        None => "{}".to_string(),
    };
    Some(ParsedToolCall {
        id: next_tool_call_id(),
        name,
        arguments,
    })
}

/// Extract `<tool_call>...</tool_call>` blocks and return `(cleaned_text, calls)`.
fn extract_qwen_tool_calls(text: &str) -> (String, Vec<ParsedToolCall>) {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";
    let mut cleaned = String::with_capacity(text.len());
    let mut calls = Vec::new();
    let mut cursor = 0usize;

    while let Some(rel_start) = text[cursor..].find(OPEN) {
        let start = cursor + rel_start;
        let inner_start = start + OPEN.len();
        let Some(rel_end) = text[inner_start..].find(CLOSE) else {
            break;
        };
        let end = inner_start + rel_end;
        let inner = &text[inner_start..end];
        if let Some(call) = parse_tool_json_object(inner) {
            cleaned.push_str(&text[cursor..start]);
            calls.push(call);
            cursor = end + CLOSE.len();
        } else {
            // Preserve unparseable block verbatim so nothing is silently dropped.
            cleaned.push_str(&text[cursor..end + CLOSE.len()]);
            cursor = end + CLOSE.len();
        }
    }
    cleaned.push_str(&text[cursor..]);
    (cleaned.trim().to_string(), calls)
}

/// Extract fenced ```` ```json ... ``` ```` tool-call blocks containing `{name, arguments}`.
fn extract_json_block_tool_calls(text: &str) -> (String, Vec<ParsedToolCall>) {
    const FENCE_OPEN: &str = "```json";
    const FENCE_CLOSE: &str = "```";
    let mut cleaned = String::with_capacity(text.len());
    let mut calls = Vec::new();
    let mut cursor = 0usize;

    while let Some(rel_start) = text[cursor..].find(FENCE_OPEN) {
        let start = cursor + rel_start;
        let inner_start = start + FENCE_OPEN.len();
        let Some(rel_end) = text[inner_start..].find(FENCE_CLOSE) else {
            break;
        };
        let end = inner_start + rel_end;
        let inner = text[inner_start..end].trim();
        let parsed = parse_tool_json_object(inner).and_then(|c| {
            // Require explicit `"arguments"` key on fenced fallback so normal JSON examples stay text.
            let v: Value = serde_json::from_str(inner).ok()?;
            if v.as_object()?.contains_key("arguments") {
                Some(c)
            } else {
                None
            }
        });
        if let Some(call) = parsed {
            cleaned.push_str(&text[cursor..start]);
            calls.push(call);
            cursor = end + FENCE_CLOSE.len();
        } else {
            cleaned.push_str(&text[cursor..end + FENCE_CLOSE.len()]);
            cursor = end + FENCE_CLOSE.len();
        }
    }
    cleaned.push_str(&text[cursor..]);
    (cleaned.trim().to_string(), calls)
}

/// Parse tool calls from completed assistant content using the requested template family.
pub fn parse_tool_calls(text: &str, family: ToolCallFamily) -> (String, Vec<ParsedToolCall>) {
    match family {
        ToolCallFamily::Qwen3 => extract_qwen_tool_calls(text),
        ToolCallFamily::JsonBlock => extract_json_block_tool_calls(text),
        ToolCallFamily::Auto => {
            let (cleaned, calls) = extract_qwen_tool_calls(text);
            if !calls.is_empty() {
                (cleaned, calls)
            } else {
                extract_json_block_tool_calls(text)
            }
        }
    }
}

/// Return `true` if `text` currently contains an unclosed `<tool_call>` opening tag.
pub fn has_open_tool_call_tag(text: &str) -> bool {
    match text.rfind("<tool_call>") {
        Some(open_idx) => !text[open_idx..].contains("</tool_call>"),
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_sequence_lookahead_holds_partial_match() {
        let mut buf = StopSequenceBuffer::new(&["<|end|>".to_string(), "STOP".to_string()]);
        let (o1, s1) = buf.push("hello <|");
        assert_eq!(o1, "hello ");
        assert!(s1.is_none());
        let (o2, s2) = buf.push("world");
        assert_eq!(o2, "<|world");
        assert!(s2.is_none());
        let (o3, s3) = buf.push(" ST");
        assert_eq!(o3, " ");
        assert!(s3.is_none());
        let (o4, s4) = buf.push("OP trailing");
        assert_eq!(o4, "");
        assert_eq!(s4.as_deref(), Some("STOP"));
        assert_eq!(buf.flush(), "");
    }

    #[test]
    fn stop_sequence_handles_utf8_boundaries() {
        let mut buf = StopSequenceBuffer::new(&["é!".to_string()]);
        let (o1, s1) = buf.push("café");
        assert_eq!(o1, "caf");
        assert!(s1.is_none());
        let (o2, s2) = buf.push("!");
        assert_eq!(o2, "");
        assert_eq!(s2.as_deref(), Some("é!"));
    }

    #[test]
    fn think_splitter_splits_across_chunk_boundaries() {
        let mut sp = ThinkSplitter::new(true, true);
        let c1 = sp.push("<th");
        assert_eq!(c1, ThinkChunk::default());
        let c2 = sp.push("ink>step 1</thi");
        assert_eq!(c2.reasoning, "step 1");
        assert_eq!(c2.content, "");
        let c3 = sp.push("nk>\n\nFinal answer");
        assert_eq!(c3.reasoning, "");
        assert_eq!(c3.content, "Final answer");
        assert_eq!(sp.flush(), ThinkChunk::default());
    }

    #[test]
    fn think_splitter_suppresses_reasoning_when_disabled() {
        let mut sp = ThinkSplitter::new(true, false);
        let c1 = sp.push("<think>hidden plan</think>\nVisible");
        assert_eq!(c1.reasoning, "");
        assert_eq!(c1.content, "Visible");
    }

    #[test]
    fn parses_qwen_tool_calls_and_json_fallback() {
        let raw = "Sure!\n<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}}</tool_call>";
        let (cleaned, calls) = parse_tool_calls(raw, ToolCallFamily::Auto);
        assert_eq!(cleaned, "Sure!");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments, "{\"path\":\"a.rs\"}");

        let fenced = "Calling:\n```json\n{\"name\":\"ls\",\"arguments\":{\"dir\":\".\"}}\n```";
        let (cleaned2, calls2) = parse_tool_calls(fenced, ToolCallFamily::Auto);
        assert_eq!(cleaned2, "Calling:");
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0].name, "ls");
    }
}

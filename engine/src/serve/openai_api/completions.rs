// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! OpenAI `/v1/chat/completions` and `/v1/completions` streaming and JSON handlers.
//!
//! Implements SSE token streaming, `<think>` reasoning tag splitting, XML/JSON tool-call
//! lookahead buffering, stop-sequence trimming, multimodal payload forwarding, and
//! disconnect/cancellation propagation.
//!
//! Used by: `crate::serve::openai_api::router`.
//! Calls: `crate::serve::http`, `crate::serve::tool_parser`, `crate::serve::openai_api::{media, types}`.

use super::media::{extract_media_payload, normalize_messages, parse_stop_sequences};
use super::router::ServeState;
use super::types::GenerationParams;
use crate::common::sampling_config::SamplingDecimal;
use crate::serve::http::{HttpRequest, HttpResponse, SseWriter};
use crate::serve::tool_parser::{
    parse_tool_calls, StopSequenceBuffer, ThinkSplitter, ToolCallFamily,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::net::TcpStream;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static NEXT_REQ_ID: AtomicU64 = AtomicU64::new(1);

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn next_completion_id(prefix: &str) -> String {
    let seq = NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed);
    format!("{}-{}-{}", prefix, unix_timestamp_secs(), seq)
}

/// Look up an optional JSON field at the request top level first, then under `"bitlock_options"`.
fn body_field_or_bitlock_option<'a>(body: &'a Value, key: &str) -> Option<&'a Value> {
    body.get(key)
        .filter(|v| !v.is_null())
        .or_else(|| body.get("bitlock_options").and_then(|o| o.get(key)).filter(|v| !v.is_null()))
}

fn parse_optional_decimal_field(body: &Value, key: &str) -> Result<Option<SamplingDecimal>, String> {
    match body_field_or_bitlock_option(body, key) {
        None => Ok(None),
        Some(v) => SamplingDecimal::from_json_value(v)
            .map(Some)
            .ok_or_else(|| format!("'{}' must be a finite number", key)),
    }
}

fn parse_optional_u32_field(body: &Value, key: &str) -> Result<Option<u32>, String> {
    match body_field_or_bitlock_option(body, key) {
        None => Ok(None),
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| format!("'{}' must be a non-negative integer", key))?;
            u32::try_from(n)
                .map(Some)
                .map_err(|_| format!("'{}' exceeds u32::MAX", key))
        }
    }
}

fn parse_optional_u64_field(body: &Value, key: &str) -> Result<Option<u64>, String> {
    match body_field_or_bitlock_option(body, key) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("'{}' must be a non-negative integer", key)),
    }
}

fn parse_optional_bool_field(body: &Value, key: &str) -> Result<Option<bool>, String> {
    match body_field_or_bitlock_option(body, key) {
        None => Ok(None),
        Some(v) => v
            .as_bool()
            .map(Some)
            .ok_or_else(|| format!("'{}' must be a boolean", key)),
    }
}

/// Parse OpenAI `"logit_bias": { "<token_id>": <bias_f32>, ... }` into sorted `(token_id, bias)` pairs.
fn parse_optional_logit_bias(body: &Value) -> Result<Option<Vec<(u32, f32)>>, String> {
    let Some(raw) = body_field_or_bitlock_option(body, "logit_bias") else {
        return Ok(None);
    };
    let map = raw
        .as_object()
        .ok_or_else(|| "'logit_bias' must be a JSON object mapping token_id strings to numbers".to_string())?;
    if map.is_empty() {
        return Ok(None);
    }
    let mut parsed: BTreeMap<u32, f32> = BTreeMap::new();
    for (k, v) in map {
        let token_id = k
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("'logit_bias' key {:?} is not a valid u32 token_id", k))?;
        let bias_dec = SamplingDecimal::from_json_value(v)
            .ok_or_else(|| format!("'logit_bias' value for token_id {} must be a number", token_id))?;
        if !(SamplingDecimal::NEG_HUNDRED..=SamplingDecimal::HUNDRED).contains(&bias_dec) {
            return Err(format!(
                "logit_bias for token_id {} must be a finite number in [-100.0, 100.0]",
                token_id
            ));
        }
        parsed.insert(token_id, bias_dec.to_gpu_f32());
    }
    Ok(Some(parsed.into_iter().collect()))
}

/// Parse optional `"stop_token_ids": [u32, ...]` (deduplicated in order).
fn parse_stop_token_ids(body: &Value) -> Result<Vec<u32>, String> {
    let Some(raw) = body_field_or_bitlock_option(body, "stop_token_ids") else {
        return Ok(Vec::new());
    };
    let arr = raw
        .as_array()
        .ok_or_else(|| "'stop_token_ids' must be an array of non-negative integers".to_string())?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let n = item
            .as_u64()
            .ok_or_else(|| "'stop_token_ids' entries must be non-negative integers".to_string())?;
        let tok_id = u32::try_from(n)
            .map_err(|_| "'stop_token_ids' entry exceeds u32::MAX".to_string())?;
        if !out.contains(&tok_id) {
            out.push(tok_id);
        }
    }
    Ok(out)
}

/// Extract all OpenAI / BitLock sampling overrides from a request body once (`Core Rule 2`),
/// shared by both `/v1/chat/completions` and `/v1/completions`.
fn extract_generation_params(
    body: &Value,
    max_new_tokens: u32,
    enable_thinking: bool,
    reasoning_effort: Option<String>,
    media: Option<super::media::MediaPayload>,
) -> Result<GenerationParams, String> {
    let params = GenerationParams {
        max_new_tokens,
        temperature: parse_optional_decimal_field(body, "temperature")?,
        top_p: parse_optional_decimal_field(body, "top_p")?,
        top_k: parse_optional_u32_field(body, "top_k")?,
        min_p: parse_optional_decimal_field(body, "min_p")?,
        repetition_penalty: parse_optional_decimal_field(body, "repetition_penalty")?,
        frequency_penalty: parse_optional_decimal_field(body, "frequency_penalty")?,
        presence_penalty: parse_optional_decimal_field(body, "presence_penalty")?,
        logit_bias: parse_optional_logit_bias(body)?,
        stop_token_ids: parse_stop_token_ids(body)?,
        seed: parse_optional_u64_field(body, "seed")?,
        use_graph: parse_optional_bool_field(body, "use_graph")?,
        use_self_spec: parse_optional_bool_field(body, "use_self_spec")?,
        enable_thinking,
        reasoning_effort,
        use_disk_cache: parse_optional_bool_field(body, "use_disk_cache")?,
        media,
    };
    params.validate_sampling()?;
    Ok(params)
}

impl ServeState {
    pub(super) fn handle_chat_completions(&self, req: &HttpRequest, mut stream: TcpStream) {
        let body = match req.json_body() {
            Ok(v) => v,
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("invalid_json"),
                )
                .write_to(&mut stream);
                return;
            }
        };

        let messages_raw = match body.get("messages").ok_or_else(|| "missing 'messages'".to_string()) {
            Ok(v) => v,
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("invalid_messages"),
                )
                .write_to(&mut stream);
                return;
            }
        };
        let messages = match normalize_messages(messages_raw) {
            Ok(m) => m,
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("invalid_messages"),
                )
                .write_to(&mut stream);
                return;
            }
        };
        let media_payload = match extract_media_payload(messages_raw, &body) {
            Ok(m) => {
                if m.is_empty() {
                    None
                } else {
                    Some(m)
                }
            }
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("invalid_media"),
                )
                .write_to(&mut stream);
                return;
            }
        };

        let stops = match parse_stop_sequences(body.get("stop")) {
            Ok(s) => s,
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("invalid_stop"),
                )
                .write_to(&mut stream);
                return;
            }
        };

        let stream_resp = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
        let include_usage = body
            .get("stream_options")
            .and_then(|o| o.get("include_usage"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let tools = body.get("tools").filter(|v| !v.is_null());
        let enable_thinking = body
            .get("enable_thinking")
            .and_then(Value::as_bool)
            .or_else(|| {
                body.get("chat_template_kwargs")
                    .and_then(|o| o.get("enable_thinking"))
                    .and_then(Value::as_bool)
            })
            .unwrap_or(true);
        let reasoning_effort = body
            .get("reasoning_effort")
            .and_then(Value::as_str)
            .or_else(|| {
                body.get("chat_template_kwargs")
                    .and_then(|o| o.get("reasoning_effort"))
                    .and_then(Value::as_str)
            })
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let requested_max_tokens = body
            .get("max_tokens")
            .or_else(|| body.get("max_completion_tokens"))
            .and_then(Value::as_u64)
            .map(|n| n.min(u32::MAX as u64) as u32);

        // Queue cleanly behind the single runner lock.
        self.queue_depth.fetch_add(1, Ordering::AcqRel);
        let mut engine = match self.runner.lock() {
            Ok(g) => g,
            Err(_) => {
                self.queue_depth.fetch_sub(1, Ordering::AcqRel);
                let _ = HttpResponse::openai_error(500, "runner lock poisoned", "server_error", None)
                    .write_to(&mut stream);
                return;
            }
        };
        struct BusyGuard<'a>(&'a ServeState);
        impl<'a> Drop for BusyGuard<'a> {
            fn drop(&mut self) {
                self.0.busy.store(false, Ordering::Release);
            }
        }
        self.queue_depth.fetch_sub(1, Ordering::AcqRel);
        self.busy.store(true, Ordering::Release);
        self.cancel_flag.store(false, Ordering::Release);
        let _busy_guard = BusyGuard(self);

        let snap = engine.status_snapshot();
        if !snap.loaded {
            let _ = HttpResponse::openai_error(
                503,
                "no model is currently loaded; POST /api/load first",
                "server_error",
                Some("model_not_loaded"),
            )
            .write_to(&mut stream);
            return;
        }
        let model_id = snap
            .model_id
            .clone()
            .unwrap_or_else(|| "bitlock-model".to_string());

        let prompt = match engine.render_chat_prompt(
            &messages,
            tools,
            enable_thinking,
            reasoning_effort.as_deref(),
        ) {
            Ok(p) => p,
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("template_error"),
                )
                .write_to(&mut stream);
                return;
            }
        };
        let prompt_ids = match engine.encode(&prompt) {
            Ok(ids) => ids,
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    500,
                    &msg,
                    "server_error",
                    Some("tokenize_error"),
                )
                .write_to(&mut stream);
                return;
            }
        };

        let prompt_len = prompt_ids.len() as u32;
        if prompt_len >= snap.max_seq_len {
            let _ = HttpResponse::openai_error(
                400,
                &format!(
                    "This model's maximum context length is {} tokens, however your messages resulted in {} tokens.",
                    snap.max_seq_len, prompt_len
                ),
                "invalid_request_error",
                Some("context_length_exceeded"),
            )
            .write_to(&mut stream);
            return;
        }
        let remaining_ctx = snap.max_seq_len - prompt_len;
        let default_max = snap.default_max_new_tokens.max(1);
        let max_new_tokens = match requested_max_tokens {
            Some(n) => n.min(remaining_ctx).max(1),
            None => remaining_ctx.min(default_max).max(1),
        };

        if let Some(ref media) = media_payload {
            if let Err(msg) = engine.validate_media_payload(media) {
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("invalid_media"),
                )
                .write_to(&mut stream);
                return;
            }
        }

        let params = match extract_generation_params(
            &body,
            max_new_tokens,
            enable_thinking,
            reasoning_effort,
            media_payload,
        ) {
            Ok(p) => p,
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("invalid_sampling"),
                )
                .write_to(&mut stream);
                return;
            }
        };
        if let Err(msg) = engine.validate_sampling_params(&params) {
            let _ = HttpResponse::openai_error(400, &msg, "invalid_request_error", Some("invalid_sampling"))
                .write_to(&mut stream);
            return;
        }

        let id = next_completion_id("chatcmpl");
        let created = unix_timestamp_secs();
        let think_enabled = snap.supports_thinking || enable_thinking;
        let mut stop_buf = StopSequenceBuffer::new(&stops);
        let mut think_splitter = ThinkSplitter::new(think_enabled, enable_thinking);
        let detect_tools = tools.is_some() || snap.supports_tools;
        let allow_json_block_tools = tools.is_some();
        let tool_family = if allow_json_block_tools {
            ToolCallFamily::Auto
        } else {
            ToolCallFamily::Qwen3
        };
        let mut tool_pending = String::new();
        let mut in_tool_buffer = false;

        if stream_resp {
            let mut sse = SseWriter::new(&mut stream);
            if sse.start().is_err() {
                return;
            }
            // Emit initial assistant role frame.
            let init_chunk = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "delta": { "role": "assistant" },
                    "finish_reason": Value::Null,
                }]
            });
            if sse.send_json(&init_chunk).is_err() {
                return;
            }

            let mut write_err = false;
            let mut collected_for_tools = String::new();
            let gen_res = engine.generate_stream(
                &prompt_ids,
                &params,
                &self.cancel_flag,
                &mut |text_piece| {
                    let (safe_text, hit_stop) = stop_buf.push(text_piece);
                    if !safe_text.is_empty() {
                        let tc = think_splitter.push(&safe_text);
                        if !tc.reasoning.is_empty()
                            && !emit_chat_delta(&mut sse, &mut write_err, &id, created, &model_id, &tc.reasoning, "")
                        {
                            return false;
                        }
                        if !tc.content.is_empty() {
                            if detect_tools {
                                tool_pending.push_str(&tc.content);
                                // Hold back content once `<tool_call` or ```` ```json ```` starts.
                                if in_tool_buffer {
                                    collected_for_tools.push_str(&tc.content);
                                    tool_pending.clear();
                                } else if let Some(pos) =
                                    find_potential_tool_start(&tool_pending, allow_json_block_tools)
                                {
                                    let prefix = &tool_pending[..pos];
                                    if !prefix.is_empty()
                                        && !emit_chat_delta(&mut sse, &mut write_err, &id, created, &model_id, "", prefix)
                                    {
                                        return false;
                                    }
                                    collected_for_tools.push_str(&tool_pending[pos..]);
                                    tool_pending.clear();
                                    in_tool_buffer = true;
                                } else if let Some(hold) =
                                    partial_tool_open_hold(&tool_pending, allow_json_block_tools)
                                {
                                    let emit_len = tool_pending.len() - hold;
                                    if emit_len > 0
                                        && !emit_chat_delta(
                                            &mut sse,
                                            &mut write_err,
                                            &id,
                                            created,
                                            &model_id,
                                            "",
                                            &tool_pending[..emit_len],
                                        )
                                    {
                                        return false;
                                    }
                                    tool_pending.drain(..emit_len);
                                } else {
                                    let to_send = std::mem::take(&mut tool_pending);
                                    if !emit_chat_delta(&mut sse, &mut write_err, &id, created, &model_id, "", &to_send) {
                                        return false;
                                    }
                                }
                            } else if !emit_chat_delta(&mut sse, &mut write_err, &id, created, &model_id, "", &tc.content) {
                                return false;
                            }
                        }
                    }
                    if hit_stop.is_some() {
                        return false;
                    }
                    true
                },
            );

            self.refresh_caches(&**engine);
            let stats = match gen_res {
                Ok(s) => s,
                Err(msg) => {
                    let _ = sse.send_json(&json!({
                        "error": { "message": msg, "type": "server_error" }
                    }));
                    let _ = sse.send_done();
                    return;
                }
            };

            if !write_err {
                let tail_stop = stop_buf.flush();
                if !tail_stop.is_empty() {
                    let tc = think_splitter.push(&tail_stop);
                    let _ = emit_chat_delta(&mut sse, &mut write_err, &id, created, &model_id, &tc.reasoning, "");
                    if detect_tools {
                        if in_tool_buffer {
                            collected_for_tools.push_str(&tc.content);
                        } else {
                            tool_pending.push_str(&tc.content);
                        }
                    } else {
                        let _ = emit_chat_delta(&mut sse, &mut write_err, &id, created, &model_id, "", &tc.content);
                    }
                }
                let final_tc = think_splitter.flush();
                let _ = emit_chat_delta(&mut sse, &mut write_err, &id, created, &model_id, &final_tc.reasoning, "");
                if detect_tools {
                    if in_tool_buffer {
                        collected_for_tools.push_str(&final_tc.content);
                    } else {
                        tool_pending.push_str(&final_tc.content);
                    }
                } else {
                    let _ = emit_chat_delta(&mut sse, &mut write_err, &id, created, &model_id, "", &final_tc.content);
                }

                let mut emitted_tool_calls = false;
                if detect_tools && (!collected_for_tools.is_empty() || !tool_pending.is_empty()) {
                    let combined = format!("{}{}", tool_pending, collected_for_tools);
                    let (cleaned, parsed_calls) = parse_tool_calls(&combined, tool_family);
                    if !parsed_calls.is_empty() {
                        if !cleaned.is_empty() {
                            let _ = emit_chat_delta(&mut sse, &mut write_err, &id, created, &model_id, "", &cleaned);
                        }
                        let deltas: Vec<Value> = parsed_calls
                            .iter()
                            .enumerate()
                            .map(|(i, c)| c.to_openai_delta(i))
                            .collect();
                        let _ = sse.send_json(&json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{
                                "index": 0,
                                "delta": { "tool_calls": deltas },
                                "finish_reason": Value::Null,
                            }]
                        }));
                        emitted_tool_calls = true;
                    } else if !combined.is_empty() {
                        let _ = emit_chat_delta(&mut sse, &mut write_err, &id, created, &model_id, "", &combined);
                    }
                }

                let finish_reason = if emitted_tool_calls {
                    "tool_calls"
                } else if stop_buf.is_stopped() || stats.finish_reason == "stop" {
                    "stop"
                } else if stats.finish_reason == "length" {
                    "length"
                } else {
                    "stop"
                };

                let end_chunk = json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": finish_reason,
                    }],
                    "timings": {
                        "prefill_ms": stats.prefill_ms,
                        "decode_tok_s": stats.decode_tok_s,
                        "kv_cache_hit_tokens": stats.kv_cache_hit_tokens,
                        "aborted": stats.finish_reason == "abort" && !stop_buf.is_stopped(),
                    }
                });
                let _ = sse.send_json(&end_chunk);
                if include_usage {
                    let usage_chunk = json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": stats.prompt_tokens,
                            "completion_tokens": stats.completion_tokens,
                            "total_tokens": stats.prompt_tokens.saturating_add(stats.completion_tokens),
                        }
                    });
                    let _ = sse.send_json(&usage_chunk);
                }
                let _ = sse.send_done();
            }
            return;
        }

        // Non-streaming chat completion.
        let mut raw_reasoning = String::new();
        let mut raw_content = String::new();
        let gen_res = engine.generate_stream(
            &prompt_ids,
            &params,
            &self.cancel_flag,
            &mut |text_piece| {
                let (safe_text, hit_stop) = stop_buf.push(text_piece);
                if !safe_text.is_empty() {
                    let tc = think_splitter.push(&safe_text);
                    raw_reasoning.push_str(&tc.reasoning);
                    raw_content.push_str(&tc.content);
                }
                hit_stop.is_none()
            },
        );
        self.refresh_caches(&**engine);
        let stats = match gen_res {
            Ok(s) => s,
            Err(msg) => {
                let _ = HttpResponse::openai_error(500, &msg, "server_error", None)
                    .write_to(&mut stream);
                return;
            }
        };
        let tail = stop_buf.flush();
        if !tail.is_empty() {
            let tc = think_splitter.push(&tail);
            raw_reasoning.push_str(&tc.reasoning);
            raw_content.push_str(&tc.content);
        }
        let final_tc = think_splitter.flush();
        raw_reasoning.push_str(&final_tc.reasoning);
        raw_content.push_str(&final_tc.content);

        let (final_content, parsed_calls) = if detect_tools {
            parse_tool_calls(&raw_content, tool_family)
        } else {
            (raw_content, Vec::new())
        };
        let finish_reason = if !parsed_calls.is_empty() {
            "tool_calls"
        } else if stop_buf.is_stopped() || stats.finish_reason == "stop" {
            "stop"
        } else if stats.finish_reason == "length" {
            "length"
        } else {
            "stop"
        };

        let mut msg = serde_json::Map::new();
        msg.insert("role".to_string(), Value::String("assistant".to_string()));
        if parsed_calls.is_empty() || !final_content.is_empty() {
            msg.insert("content".to_string(), Value::String(final_content));
        } else {
            msg.insert("content".to_string(), Value::Null);
        }
        if !raw_reasoning.is_empty() {
            msg.insert("reasoning_content".to_string(), Value::String(raw_reasoning));
        }
        if !parsed_calls.is_empty() {
            let vals: Vec<Value> = parsed_calls.iter().map(|c| c.to_openai_value()).collect();
            msg.insert("tool_calls".to_string(), Value::Array(vals));
        }

        let payload = json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": msg,
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": stats.prompt_tokens,
                "completion_tokens": stats.completion_tokens,
                "total_tokens": stats.prompt_tokens.saturating_add(stats.completion_tokens),
            },
            "timings": {
                "prefill_ms": stats.prefill_ms,
                "decode_tok_s": stats.decode_tok_s,
                "kv_cache_hit_tokens": stats.kv_cache_hit_tokens,
                "aborted": stats.finish_reason == "abort",
            }
        });
        let _ = HttpResponse::json(200, &payload).write_to(&mut stream);
    }

    pub(super) fn handle_completions(&self, req: &HttpRequest, mut stream: TcpStream) {
        let body = match req.json_body() {
            Ok(v) => v,
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("invalid_json"),
                )
                .write_to(&mut stream);
                return;
            }
        };
        let prompt = match body.get("prompt") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(arr)) => arr
                .first()
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            _ => {
                let _ = HttpResponse::openai_error(
                    400,
                    "'prompt' must be a string",
                    "invalid_request_error",
                    Some("invalid_prompt"),
                )
                .write_to(&mut stream);
                return;
            }
        };
        let stops = match parse_stop_sequences(body.get("stop")) {
            Ok(s) => s,
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("invalid_stop"),
                )
                .write_to(&mut stream);
                return;
            }
        };
        let stream_resp = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
        let include_usage = body
            .get("stream_options")
            .and_then(|o| o.get("include_usage"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let requested_max_tokens = body
            .get("max_tokens")
            .and_then(Value::as_u64)
            .map(|n| n.min(u32::MAX as u64) as u32);

        self.queue_depth.fetch_add(1, Ordering::AcqRel);
        let mut engine = match self.runner.lock() {
            Ok(g) => g,
            Err(_) => {
                self.queue_depth.fetch_sub(1, Ordering::AcqRel);
                let _ = HttpResponse::openai_error(500, "runner lock poisoned", "server_error", None)
                    .write_to(&mut stream);
                return;
            }
        };
        struct BusyGuard<'a>(&'a ServeState);
        impl<'a> Drop for BusyGuard<'a> {
            fn drop(&mut self) {
                self.0.busy.store(false, Ordering::Release);
            }
        }
        self.queue_depth.fetch_sub(1, Ordering::AcqRel);
        self.busy.store(true, Ordering::Release);
        self.cancel_flag.store(false, Ordering::Release);
        let _busy_guard = BusyGuard(self);

        let snap = engine.status_snapshot();
        if !snap.loaded {
            let _ = HttpResponse::openai_error(
                503,
                "no model is currently loaded; POST /api/load first",
                "server_error",
                Some("model_not_loaded"),
            )
            .write_to(&mut stream);
            return;
        }
        let model_id = snap
            .model_id
            .clone()
            .unwrap_or_else(|| "bitlock-model".to_string());
        let prompt_ids = match engine.encode(&prompt) {
            Ok(ids) => ids,
            Err(msg) => {
                let _ = HttpResponse::openai_error(500, &msg, "server_error", Some("tokenize_error"))
                    .write_to(&mut stream);
                return;
            }
        };
        let prompt_len = prompt_ids.len() as u32;
        if prompt_len >= snap.max_seq_len {
            let _ = HttpResponse::openai_error(
                400,
                &format!(
                    "This model's maximum context length is {} tokens, however your prompt resulted in {} tokens.",
                    snap.max_seq_len, prompt_len
                ),
                "invalid_request_error",
                Some("context_length_exceeded"),
            )
            .write_to(&mut stream);
            return;
        }
        let remaining_ctx = snap.max_seq_len - prompt_len;
        let max_new_tokens = match requested_max_tokens {
            Some(n) => n.min(remaining_ctx).max(1),
            None => remaining_ctx.min(snap.default_max_new_tokens.max(1)).max(1),
        };
        let params = match extract_generation_params(&body, max_new_tokens, false, None, None) {
            Ok(p) => p,
            Err(msg) => {
                let _ = HttpResponse::openai_error(
                    400,
                    &msg,
                    "invalid_request_error",
                    Some("invalid_sampling"),
                )
                .write_to(&mut stream);
                return;
            }
        };
        if let Err(msg) = engine.validate_sampling_params(&params) {
            let _ = HttpResponse::openai_error(400, &msg, "invalid_request_error", Some("invalid_sampling"))
                .write_to(&mut stream);
            return;
        }
        let id = next_completion_id("cmpl");
        let created = unix_timestamp_secs();
        let mut stop_buf = StopSequenceBuffer::new(&stops);

        if stream_resp {
            let mut sse = SseWriter::new(&mut stream);
            if sse.start().is_err() {
                return;
            }
            let mut write_err = false;
            let gen_res = engine.generate_stream(
                &prompt_ids,
                &params,
                &self.cancel_flag,
                &mut |text_piece| {
                    let (safe_text, hit_stop) = stop_buf.push(text_piece);
                    if !safe_text.is_empty() {
                        let chunk = json!({
                            "id": id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{
                                "index": 0,
                                "text": safe_text,
                                "finish_reason": Value::Null,
                            }]
                        });
                        if sse.send_json(&chunk).is_err() {
                            write_err = true;
                            return false;
                        }
                    }
                    hit_stop.is_none()
                },
            );
            self.refresh_caches(&**engine);
            let stats = match gen_res {
                Ok(s) => s,
                Err(msg) => {
                    let _ = sse.send_json(&json!({ "error": { "message": msg, "type": "server_error" } }));
                    let _ = sse.send_done();
                    return;
                }
            };
            if !write_err {
                let tail = stop_buf.flush();
                if !tail.is_empty() {
                    let _ = sse.send_json(&json!({
                        "id": id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "text": tail,
                            "finish_reason": Value::Null,
                        }]
                    }));
                }
                let finish_reason = if stop_buf.is_stopped() || stats.finish_reason == "stop" {
                    "stop"
                } else if stats.finish_reason == "length" {
                    "length"
                } else {
                    "stop"
                };
                let _ = sse.send_json(&json!({
                    "id": id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [{
                        "index": 0,
                        "text": "",
                        "finish_reason": finish_reason,
                    }],
                    "timings": {
                        "prefill_ms": stats.prefill_ms,
                        "decode_tok_s": stats.decode_tok_s,
                    }
                }));
                if include_usage {
                    let _ = sse.send_json(&json!({
                        "id": id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": stats.prompt_tokens,
                            "completion_tokens": stats.completion_tokens,
                            "total_tokens": stats.prompt_tokens.saturating_add(stats.completion_tokens),
                        }
                    }));
                }
                let _ = sse.send_done();
            }
            return;
        }

        let mut text = String::new();
        let gen_res = engine.generate_stream(
            &prompt_ids,
            &params,
            &self.cancel_flag,
            &mut |text_piece| {
                let (safe_text, hit_stop) = stop_buf.push(text_piece);
                text.push_str(&safe_text);
                hit_stop.is_none()
            },
        );
        self.refresh_caches(&**engine);
        let stats = match gen_res {
            Ok(s) => s,
            Err(msg) => {
                let _ = HttpResponse::openai_error(500, &msg, "server_error", None)
                    .write_to(&mut stream);
                return;
            }
        };
        text.push_str(&stop_buf.flush());
        let finish_reason = if stop_buf.is_stopped() || stats.finish_reason == "stop" {
            "stop"
        } else if stats.finish_reason == "length" {
            "length"
        } else {
            "stop"
        };
        let payload = json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model_id,
            "choices": [{
                "index": 0,
                "text": text,
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": stats.prompt_tokens,
                "completion_tokens": stats.completion_tokens,
                "total_tokens": stats.prompt_tokens.saturating_add(stats.completion_tokens),
            },
            "timings": {
                "prefill_ms": stats.prefill_ms,
                "decode_tok_s": stats.decode_tok_s,
            }
        });
        let _ = HttpResponse::json(200, &payload).write_to(&mut stream);
    }
}

fn emit_chat_delta(
    sse: &mut SseWriter<'_>,
    write_err: &mut bool,
    id: &str,
    created: u64,
    model_id: &str,
    reasoning: &str,
    content: &str,
) -> bool {
    if *write_err {
        return false;
    }
    if reasoning.is_empty() && content.is_empty() {
        return true;
    }
    let mut delta = serde_json::Map::new();
    if !reasoning.is_empty() {
        delta.insert("reasoning_content".to_string(), Value::String(reasoning.to_string()));
    }
    if !content.is_empty() {
        delta.insert("content".to_string(), Value::String(content.to_string()));
    }
    let chunk = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": Value::Null,
        }]
    });
    if sse.send_json(&chunk).is_err() {
        *write_err = true;
        return false;
    }
    true
}

fn find_potential_tool_start(text: &str, allow_json_block: bool) -> Option<usize> {
    let a = text.find("<tool_call>");
    let b = if allow_json_block {
        text.find("```json")
    } else {
        None
    };
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

fn partial_tool_open_hold(text: &str, allow_json_block: bool) -> Option<usize> {
    const TAGS_BOTH: &[&str] = &["<tool_call>", "```json"];
    const TAGS_XML: &[&str] = &["<tool_call>"];
    let tags = if allow_json_block { TAGS_BOTH } else { TAGS_XML };
    for (byte_idx, _) in text.char_indices() {
        let suffix = &text[byte_idx..];
        if tags.iter().any(|t| suffix.len() < t.len() && t.starts_with(suffix)) {
            return Some(suffix.len());
        }
    }
    None
}

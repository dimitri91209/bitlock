// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Universal HuggingFace tokenizer, incremental UTF-8 streaming decoder, and Jinja chat templates.
//!
//! Uses pre-vendored `tokenizers` (`fancy-regex`, zero C `onig`), `minijinja`, and
//! `minijinja-contrib` (`pycompat`) so encoding, decoding, and chat prompt rendering match
//! HuggingFace Python `AutoTokenizer` 1:1 completely offline without Python.
//!
//! Used by: `crate::serve::{http, openai_api}` and `crate::cli::commands_serve`.
//! Calls: `tokenizers::Tokenizer`, `minijinja::Environment`, `minijinja_contrib::pycompat`.

use minijinja::{value::Value as JinjaValue, Environment, Error as JinjaError, ErrorKind};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};

/// Maximum consecutive tokens to hold back when waiting for an incomplete UTF-8 multibyte sequence
/// before flushing literal replacement characters (`U+FFFD`).
const MAX_UTF8_HOLD_TOKENS: usize = 4;

/// Normalized OpenAI-style chat message passed into Jinja chat templates or fallback formatting.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// Options controlling `ModelTokenizer::apply_chat_template` / `encode_chat`.
#[derive(Debug, Clone)]
pub struct ChatTemplateOptions<'a> {
    pub add_generation_prompt: bool,
    pub tools: Option<&'a [Value]>,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<&'a str>,
    pub template_name: Option<&'a str>,
}

impl Default for ChatTemplateOptions<'_> {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            tools: None,
            enable_thinking: None,
            reasoning_effort: None,
            template_name: None,
        }
    }
}

/// Incremental UTF-8-safe streaming decoder preserving SentencePiece leading spaces and buffering
/// incomplete multi-byte UTF-8 sequences across token boundaries.
///
/// Decodes from a sliding window starting at the most recent safe boundary (whitespace / newline
/// with no pending replacement char), so amortized per-token cost stays bounded even on long turns.
#[derive(Debug, Clone)]
pub struct StreamingDecoder {
    tokens: Vec<u32>,
    window_start: usize,
    emitted_window_text: String,
    last_emit_token_len: usize,
    skip_special_tokens: bool,
}

impl StreamingDecoder {
    /// Construct a new empty streaming decoder.
    pub fn new(skip_special_tokens: bool) -> Self {
        Self {
            tokens: Vec::new(),
            window_start: 0,
            emitted_window_text: String::new(),
            last_emit_token_len: 0,
            skip_special_tokens,
        }
    }

    /// Reset internal buffers for a new generation turn.
    pub fn reset(&mut self) {
        self.tokens.clear();
        self.window_start = 0;
        self.emitted_window_text.clear();
        self.last_emit_token_len = 0;
    }

    /// Push one generated token ID and return the newly finalized UTF-8 text delta (possibly empty
    /// if the token ended mid-UTF-8 character).
    pub fn push(&mut self, token_id: u32, tok: &ModelTokenizer) -> Result<String, String> {
        self.tokens.push(token_id);
        let decoded = tok.decode(&self.tokens[self.window_start..], self.skip_special_tokens)?;
        let held_tokens = self.tokens.len().saturating_sub(self.last_emit_token_len);

        // Hold back trailing U+FFFD while waiting for remaining bytes of a split UTF-8 codepoint.
        let safe_str: &str = if decoded.ends_with('\u{FFFD}') && held_tokens < MAX_UTF8_HOLD_TOKENS {
            let trimmed_end = decoded.trim_end_matches('\u{FFFD}');
            if trimmed_end.len() <= self.emitted_window_text.len() {
                return Ok(String::new());
            }
            trimmed_end
        } else {
            decoded.as_str()
        };

        let delta = extract_incremental_delta(&self.emitted_window_text, safe_str);
        if !delta.is_empty() {
            self.emitted_window_text.clear();
            self.emitted_window_text.push_str(safe_str);
            self.last_emit_token_len = self.tokens.len();

            // Keep a 2-token anchor window so decode stays O(1) on long turns while preserving
            // SentencePiece leading-space context across window advances.
            if self.tokens.len().saturating_sub(self.window_start) >= 64
                && !decoded.ends_with('\u{FFFD}')
            {
                let new_start = self.tokens.len() - 2;
                let new_prefix =
                    tok.decode(&self.tokens[new_start..], self.skip_special_tokens)?;
                if !new_prefix.ends_with('\u{FFFD}') {
                    self.window_start = new_start;
                    self.emitted_window_text = new_prefix;
                    self.last_emit_token_len = self.tokens.len();
                }
            }
        }
        Ok(delta)
    }

    /// Flush any held trailing bytes (e.g., at end-of-sequence).
    pub fn flush(&mut self, tok: &ModelTokenizer) -> Result<String, String> {
        if self.tokens.len() <= self.last_emit_token_len {
            return Ok(String::new());
        }
        let decoded = tok.decode(&self.tokens[self.window_start..], self.skip_special_tokens)?;
        let delta = extract_incremental_delta(&self.emitted_window_text, &decoded);
        self.window_start = self.tokens.len();
        self.emitted_window_text.clear();
        self.last_emit_token_len = self.tokens.len();
        Ok(delta)
    }
}

fn extract_incremental_delta(already_emitted: &str, current: &str) -> String {
    if let Some(rest) = current.strip_prefix(already_emitted) {
        return rest.to_string();
    }
    // Fallback when a tokenizer normalization/spacing pass slightly rewrites the prefix tail:
    // advance by the longest shared UTF-8 char boundary prefix.
    let mut matched = 0usize;
    for ((i, a), (_, b)) in already_emitted.char_indices().zip(current.char_indices()) {
        if a == b {
            matched = i + a.len_utf8();
        } else {
            break;
        }
    }
    if matched < current.len() {
        current[matched..].to_string()
    } else {
        String::new()
    }
}

/// Loaded HuggingFace `tokenizer.json` paired with compiled `minijinja` chat templates and special tokens.
pub struct ModelTokenizer {
    inner: Tokenizer,
    bos_token: Option<String>,
    eos_token: Option<String>,
    bos_token_id: Option<u32>,
    eos_token_ids: Vec<u32>,
    add_bos_token: bool,
    templates: BTreeMap<String, String>,
    default_template_name: Option<String>,
}

impl std::fmt::Debug for ModelTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelTokenizer")
            .field("vocab_size", &self.inner.get_vocab_size(true))
            .field("bos_token_id", &self.bos_token_id)
            .field("eos_token_ids", &self.eos_token_ids)
            .field("default_template_name", &self.default_template_name)
            .finish()
    }
}

impl ModelTokenizer {
    /// Load `tokenizer.json`, `tokenizer_config.json`, optional `special_tokens_map.json`, and
    /// optional `chat_template.jinja` from `model_dir`.
    pub fn load(model_dir: &Path, eos_token_ids_override: &[u32]) -> Result<Self, String> {
        let tok_path = model_dir.join("tokenizer.json");
        if !tok_path.is_file() {
            return Err(format!("missing tokenizer.json in '{}'", model_dir.display()));
        }
        let inner = tokenizers::from_file(&tok_path)
            .map_err(|e| format!("failed loading '{}': {}", tok_path.display(), e))?;

        let tok_cfg: Option<Value> = fs::read_to_string(model_dir.join("tokenizer_config.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());
        let special_map: Option<Value> =
            fs::read_to_string(model_dir.join("special_tokens_map.json"))
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok());

        let bos_token = extract_special_token_str(tok_cfg.as_ref(), "bos_token")
            .or_else(|| extract_special_token_str(special_map.as_ref(), "bos_token"));
        let eos_token = extract_special_token_str(tok_cfg.as_ref(), "eos_token")
            .or_else(|| extract_special_token_str(special_map.as_ref(), "eos_token"));

        let bos_token_id = bos_token
            .as_deref()
            .and_then(|t| inner.token_to_id(t));

        let mut eos_token_ids: Vec<u32> = eos_token_ids_override.to_vec();
        if eos_token_ids.is_empty() {
            if let Some(id) = eos_token.as_deref().and_then(|t| inner.token_to_id(t)) {
                eos_token_ids.push(id);
            }
        } else if let Some(id) = eos_token.as_deref().and_then(|t| inner.token_to_id(t)) {
            if !eos_token_ids.contains(&id) {
                eos_token_ids.push(id);
            }
        }

        let add_bos_token = tok_cfg
            .as_ref()
            .and_then(|v| v.get("add_bos_token"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let (templates, default_template_name) = load_templates(model_dir, tok_cfg.as_ref());

        Ok(Self {
            inner,
            bos_token,
            eos_token,
            bos_token_id,
            eos_token_ids,
            add_bos_token,
            templates,
            default_template_name,
        })
    }

    /// Encode text into token IDs (`add_special_tokens = true` for raw completions,
    /// `false` for pre-rendered chat templates).
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, String> {
        let opts = EncodeOptions::default().with_add_special_tokens(add_special_tokens);
        let mut encodings = self
            .inner
            .encode(text, &opts)
            .wait()
            .map_err(|e| format!("tokenizer encode failed: {}", e))?;
        let enc = encodings
            .pop()
            .ok_or_else(|| "tokenizer encode returned empty batch".to_string())?;
        Ok(enc.ids().to_vec())
    }

    /// Decode a slice of token IDs into UTF-8 text.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, String> {
        let opts = DecodeOptions::default().with_skip_special_tokens(skip_special_tokens);
        self.inner
            .decode(ids, &opts)
            .map_err(|e| format!("tokenizer decode failed: {}", e))
    }

    /// Create a new incremental UTF-8 streaming decoder bound to this tokenizer's semantics.
    pub fn new_streaming_decoder(&self, skip_special_tokens: bool) -> StreamingDecoder {
        StreamingDecoder::new(skip_special_tokens)
    }

    /// Render a list of chat messages using the checkpoint's Jinja chat template (or clean OpenAI
    /// fallback formatting for base models such as `Pythia-410M` that lack a template).
    pub fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        opts: &ChatTemplateOptions<'_>,
    ) -> Result<String, String> {
        let chosen_tpl: Option<&str> = match opts.template_name {
            Some(name) => self.templates.get(name).map(String::as_str),
            None => self
                .default_template_name
                .as_deref()
                .and_then(|n| self.templates.get(n))
                .map(String::as_str),
        };

        let Some(template_src) = chosen_tpl else {
            return Ok(apply_fallback_chat_template(messages, opts));
        };

        let mut env = Environment::new();
        // Match HuggingFace transformers' ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).
        if let Ok(syntax) = minijinja::syntax::SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()
        {
            env.set_syntax(syntax);
        }
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", raise_exception_fn);
        env.add_filter("tojson", tojson_python_filter);
        env.add_template("chat", template_src)
            .map_err(|e| format!("failed compiling chat_template: {}", e))?;

        let tpl = env
            .get_template("chat")
            .map_err(|e| format!("failed retrieving chat_template: {}", e))?;

        let mut ctx_map = serde_json::Map::new();
        ctx_map.insert(
            "messages".to_string(),
            serde_json::to_value(messages).map_err(|e| format!("serialize messages failed: {}", e))?,
        );
        ctx_map.insert(
            "add_generation_prompt".to_string(),
            Value::Bool(opts.add_generation_prompt),
        );
        ctx_map.insert(
            "bos_token".to_string(),
            Value::String(self.bos_token.clone().unwrap_or_default()),
        );
        ctx_map.insert(
            "eos_token".to_string(),
            Value::String(self.eos_token.clone().unwrap_or_default()),
        );
        if let Some(tools) = opts.tools {
            if !tools.is_empty() {
                ctx_map.insert("tools".to_string(), Value::Array(tools.to_vec()));
            }
        }
        if let Some(thinking) = opts.enable_thinking {
            ctx_map.insert("enable_thinking".to_string(), Value::Bool(thinking));
        }
        if let Some(effort) = opts.reasoning_effort.filter(|s| !s.trim().is_empty()) {
            ctx_map.insert(
                "reasoning_effort".to_string(),
                Value::String(effort.to_string()),
            );
        }

        let ctx = JinjaValue::from(minijinja::value::Serde(&Value::Object(ctx_map)));
        tpl.render(ctx)
            .map_err(|e| format!("failed rendering chat_template: {}", e))
    }

    /// Render the chat template and encode the resulting prompt with `add_special_tokens = false`
    /// (matching HuggingFace `apply_chat_template(..., tokenize=True)` so templates emitting
    /// `{{ bos_token }}` never double-prepend BOS).
    pub fn encode_chat(
        &self,
        messages: &[ChatMessage],
        opts: &ChatTemplateOptions<'_>,
    ) -> Result<(String, Vec<u32>), String> {
        let prompt = self.apply_chat_template(messages, opts)?;
        let add_special = !self.has_chat_template() && self.add_bos_token;
        let ids = self.encode(&prompt, add_special)?;
        Ok((prompt, ids))
    }

    /// Return all known EOS token IDs (deduplicated, preserving checkpoint priority order).
    #[inline]
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    #[inline]
    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    #[inline]
    pub fn bos_token(&self) -> Option<&str> {
        self.bos_token.as_deref()
    }

    #[inline]
    pub fn eos_token(&self) -> Option<&str> {
        self.eos_token.as_deref()
    }

    #[inline]
    pub fn has_chat_template(&self) -> bool {
        self.default_template_name.is_some()
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }
}

fn raise_exception_fn(msg: String) -> Result<String, JinjaError> {
    Err(JinjaError::new(ErrorKind::InvalidOperation, msg))
}

fn format_json_python_spaced(val: &Value, indent: Option<usize>, depth: usize) -> String {
    match val {
        Value::Null => "null".to_string(),
        Value::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string()),
        Value::Array(arr) => {
            if arr.is_empty() {
                return "[]".to_string();
            }
            if let Some(ind) = indent {
                let pad = " ".repeat(ind * (depth + 1));
                let close_pad = " ".repeat(ind * depth);
                let mut out = String::from("[\n");
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                    }
                    out.push_str(&pad);
                    out.push_str(&format_json_python_spaced(item, indent, depth + 1));
                }
                out.push('\n');
                out.push_str(&close_pad);
                out.push(']');
                out
            } else {
                let mut out = String::from("[");
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&format_json_python_spaced(item, None, depth + 1));
                }
                out.push(']');
                out
            }
        }
        Value::Object(map) => {
            if map.is_empty() {
                return "{}".to_string();
            }
            if let Some(ind) = indent {
                let pad = " ".repeat(ind * (depth + 1));
                let close_pad = " ".repeat(ind * depth);
                let mut out = String::from("{\n");
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                    }
                    out.push_str(&pad);
                    out.push_str(&serde_json::to_string(k).unwrap_or_else(|_| "\"\"".to_string()));
                    out.push_str(": ");
                    out.push_str(&format_json_python_spaced(v, indent, depth + 1));
                }
                out.push('\n');
                out.push_str(&close_pad);
                out.push('}');
                out
            } else {
                let mut out = String::from("{");
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&serde_json::to_string(k).unwrap_or_else(|_| "\"\"".to_string()));
                    out.push_str(": ");
                    out.push_str(&format_json_python_spaced(v, None, depth + 1));
                }
                out.push('}');
                out
            }
        }
    }
}

/// Match Python `json.dumps(..., ensure_ascii=False)` spacing (`", "` and `": "`) without
/// HTML-escaping `<`, `>`, `&`, or `'`, so Jinja tool schemas match HF `AutoTokenizer` 1:1.
fn tojson_python_filter(
    value: JinjaValue,
    indent: Option<JinjaValue>,
    kwargs: minijinja::value::Kwargs,
) -> Result<String, JinjaError> {
    let indent_opt: Option<usize> = match indent {
        Some(v) => match bool::try_from(v.clone()).ok() {
            Some(true) => Some(2),
            Some(false) => None,
            None => Some(usize::try_from(v)?),
        },
        None => match kwargs.get::<Option<JinjaValue>>("indent")? {
            Some(v) => match bool::try_from(v.clone()).ok() {
                Some(true) => Some(2),
                Some(false) => None,
                None => Some(usize::try_from(v)?),
            },
            None => None,
        },
    };
    let sort_keys = kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    let _ensure_ascii = kwargs.get::<Option<bool>>("ensure_ascii")?;
    let mut json_val: Value = serde_json::to_value(&value)
        .map_err(|e| JinjaError::new(ErrorKind::InvalidOperation, e.to_string()))?;
    if sort_keys {
        sort_json_keys_recursive(&mut json_val);
    }
    Ok(format_json_python_spaced(&json_val, indent_opt, 0))
}

fn sort_json_keys_recursive(val: &mut Value) {
    match val {
        Value::Array(arr) => {
            for item in arr {
                sort_json_keys_recursive(item);
            }
        }
        Value::Object(map) => {
            let mut sorted: BTreeMap<String, Value> = BTreeMap::new();
            let old = std::mem::take(map);
            for (k, mut v) in old {
                sort_json_keys_recursive(&mut v);
                sorted.insert(k, v);
            }
            for (k, v) in sorted {
                map.insert(k, v);
            }
        }
        _ => {}
    }
}

fn extract_special_token_str(val: Option<&Value>, key: &str) -> Option<String> {
    let entry = val?.get(key)?;
    match entry {
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        Value::Object(obj) => obj
            .get("content")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        _ => None,
    }
}

fn load_templates(model_dir: &Path, tok_cfg: Option<&Value>) -> (BTreeMap<String, String>, Option<String>) {
    let mut map = BTreeMap::new();
    let mut default_name = None;

    let jinja_path = model_dir.join("chat_template.jinja");
    if let Ok(src) = fs::read_to_string(&jinja_path) {
        if !src.trim().is_empty() {
            map.insert("default".to_string(), src);
            default_name = Some("default".to_string());
        }
    }

    if let Some(ct) = tok_cfg.and_then(|v| v.get("chat_template")) {
        match ct {
            Value::String(s) if !s.trim().is_empty() => {
                if !map.contains_key("default") {
                    map.insert("default".to_string(), s.clone());
                    default_name = Some("default".to_string());
                }
            }
            Value::Array(arr) => {
                for item in arr {
                    let Some(obj) = item.as_object() else { continue };
                    let Some(name) = obj.get("name").and_then(|v| v.as_str()) else { continue };
                    let Some(tpl) = obj.get("template").and_then(|v| v.as_str()) else { continue };
                    if tpl.trim().is_empty() {
                        continue;
                    }
                    map.entry(name.to_string()).or_insert_with(|| tpl.to_string());
                    if default_name.is_none() || name == "default" {
                        default_name = Some(name.to_string());
                    }
                }
            }
            _ => {}
        }
    }

    (map, default_name)
}

/// Deterministic fallback OpenAI-style prompt formatter for base models without a `chat_template`
/// (e.g., `Pythia-410M`).
fn apply_fallback_chat_template(messages: &[ChatMessage], opts: &ChatTemplateOptions<'_>) -> String {
    let mut out = String::new();
    if let Some(tools) = opts.tools {
        if !tools.is_empty() {
            out.push_str("Tools:\n");
            for tool in tools {
                if let Ok(s) = serde_json::to_string(tool) {
                    out.push_str(&s);
                    out.push('\n');
                }
            }
            out.push('\n');
        }
    }
    for msg in messages {
        let label = match msg.role.as_str() {
            "system" | "developer" => "System",
            "assistant" => "Assistant",
            "tool" => "Tool",
            _ => "User",
        };
        out.push_str(label);
        out.push_str(": ");
        out.push_str(&msg.content);
        if let Some(tcs) = &msg.tool_calls {
            for tc in tcs {
                if let Ok(s) = serde_json::to_string(tc) {
                    out.push('\n');
                    out.push_str(&s);
                }
            }
        }
        out.push('\n');
    }
    if opts.add_generation_prompt {
        out.push_str("Assistant:");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: content.to_string(),
            ..Default::default()
        }
    }

    fn external_model_dir(name: &str) -> Option<PathBuf> {
        let root = std::env::var_os("BITLOCK_MODELS_DIR")?;
        let candidate = PathBuf::from(root).join(name);
        if candidate.is_dir() {
            Some(candidate)
        } else {
            None
        }
    }

    #[test]
    fn encode_decode_and_chat_templates_on_local_checkpoints() {
        let mut cases: Vec<(PathBuf, bool)> = vec![
            (PathBuf::from("../test_models/tinyllama_1_1b_bf16"), true),
            (PathBuf::from("../test_models/pythia_410m_fp16"), false),
        ];
        if let Some(p) = external_model_dir("Qwen--Qwen3-8B") {
            cases.push((p, true));
        }
        if let Some(p) = external_model_dir("allenai--OLMoE-1B-7B-0924-Instruct") {
            cases.push((p, true));
        }
        for (p, expect_tpl) in cases {
            if !p.is_dir() {
                continue;
            }
            let dir = p.display().to_string();
            let tok = ModelTokenizer::load(&p, &[]).unwrap_or_else(|e| panic!("load {}: {}", dir, e));
            assert_eq!(tok.has_chat_template(), expect_tpl, "template flag for {}", dir);
            let text = "Hello, BitLock! 🌍 1+1=2.";
            let ids = tok.encode(text, false).expect("encode");
            let dec = tok.decode(&ids, true).expect("decode");
            assert_eq!(dec, text, "roundtrip mismatch on {}", dir);

            // Incremental streaming decoder must match bulk decode with zero U+FFFD leaks.
            let mut sd = tok.new_streaming_decoder(true);
            let mut streamed = String::new();
            for &id in &ids {
                streamed.push_str(&sd.push(id, &tok).expect("stream push"));
            }
            streamed.push_str(&sd.flush(&tok).expect("stream flush"));
            assert_eq!(streamed, dec, "streaming decode mismatch on {}", dir);
            assert!(!streamed.contains('\u{FFFD}'), "U+FFFD leaked on {}", dir);

            // Render chat prompt (including fallback for Pythia-410M).
            let msgs = vec![
                msg("system", "You are concise."),
                msg("user", "What is 2+2?"),
            ];
            let opts = ChatTemplateOptions::default();
            let (prompt, chat_ids) = tok.encode_chat(&msgs, &opts).expect("encode_chat");
            assert!(!prompt.is_empty());
            assert!(!chat_ids.is_empty());
        }
    }

    #[test]
    fn qwen3_template_supports_tools_and_enable_thinking_false() {
        let Some(p) = external_model_dir("Qwen--Qwen3-8B") else {
            return;
        };
        let tok = ModelTokenizer::load(&p, &[151645, 151643]).expect("load qwen3");
        let msgs = vec![msg("user", "Weather in Paris?")];
        let tool = serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        });
        let rendered = tok
            .apply_chat_template(
                &msgs,
                &ChatTemplateOptions {
                    add_generation_prompt: true,
                    tools: Some(&[tool]),
                    enable_thinking: Some(false),
                    reasoning_effort: None,
                    template_name: None,
                },
            )
            .expect("qwen3 template with tools");
        assert!(rendered.contains("<tools>"), "missing <tools>");
        assert!(rendered.contains("get_weather"), "missing tool name");
        // Verify Python json.dumps spaced separators (": " and ", "), no HTML escaping.
        assert!(
            rendered.contains("\"type\": \"function\"")
                && rendered.contains("\"name\": \"get_weather\"")
                && rendered.contains("\"city\": {\"type\": \"string\"}"),
            "tojson must match Python spaced JSON separators: {}",
            rendered
        );
        assert!(
            rendered.contains("<think>\n\n</think>\n\n"),
            "enable_thinking=false marker missing: {}",
            rendered
        );
    }

    #[test]
    fn encode_matches_hf_python_reference_prompt_ids_exact() {
        // Exact DEFAULT_PROMPTS from scripts/common/metrics.py
        let prompts = [
            "Explain how evaporation drives the water cycle in one sentence:",
            "Compute 17 + 25 = ",
            "In Python, a function to compute factorial is:\ndef factorial(n):\n",
        ];
        let mut cases: Vec<(PathBuf, &str)> = vec![
            (PathBuf::from("../test_models/tinyllama_1_1b_bf16"), "../test_models/hf_reference/tinyllama_1_1b_bf16.json"),
            (PathBuf::from("../test_models/pythia_410m_fp16"), "../test_models/hf_reference/pythia_410m_fp16.json"),
        ];
        if let Some(p) = external_model_dir("Qwen--Qwen3-8B") {
            cases.push((p, "../test_models/hf_reference/qwen3_8b.json"));
        }
        if let Some(p) = external_model_dir("allenai--OLMoE-1B-7B-0924-Instruct") {
            cases.push((p, "../test_models/hf_reference/olmoe_1b_7b_instruct.json"));
        }
        for (mp, ref_path) in cases {
            let rp = Path::new(ref_path);
            if !mp.is_dir() || !rp.is_file() {
                continue;
            }
            let model_dir = mp.display().to_string();
            let raw = fs::read_to_string(rp).expect("read hf_reference json");
            let val: Value = serde_json::from_str(&raw).expect("parse hf_reference json");
            let ref_batches = val
                .get("prompt_ids")
                .and_then(|v| v.as_array())
                .expect("prompt_ids array");
            let tok = ModelTokenizer::load(&mp, &[]).unwrap_or_else(|e| panic!("load {}: {}", model_dir, e));
            for (idx, prompt) in prompts.iter().enumerate() {
                let expected: Vec<u32> = ref_batches[idx]
                    .as_array()
                    .expect("inner prompt_ids")
                    .iter()
                    .map(|x| x.as_u64().expect("u64 id") as u32)
                    .collect();
                let actual = tok.encode(prompt, true).expect("encode prompt");
                assert_eq!(
                    actual, expected,
                    "HF AutoTokenizer ID mismatch on {} prompt {}",
                    model_dir, idx
                );
            }
        }
    }

    #[test]
    fn qwen3_template_tool_roundtrip_and_reasoning() {
        let Some(p) = external_model_dir("Qwen--Qwen3-8B") else {
            return;
        };
        let tok = ModelTokenizer::load(&p, &[151645, 151643]).expect("load qwen3");
        let msgs = vec![
            msg("system", "Use tools when needed."),
            msg("user", "Check 2+2"),
            ChatMessage {
                role: "assistant".to_string(),
                content: String::new(),
                reasoning_content: Some("Let me call calc.".to_string()),
                tool_calls: Some(vec![serde_json::json!({
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "calc", "arguments": {"expr": "2+2"}}
                })]),
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "tool".to_string(),
                content: "4".to_string(),
                tool_call_id: Some("call_1".to_string()),
                ..Default::default()
            },
        ];
        let rendered = tok
            .apply_chat_template(&msgs, &ChatTemplateOptions::default())
            .expect("qwen3 tool roundtrip render");
        assert!(rendered.contains("<tool_call>\n{\"name\": \"calc\", \"arguments\": {\"expr\": \"2+2\"}}\n</tool_call>"), "bad tool_call: {}", rendered);
        assert!(rendered.contains("<tool_response>\n4\n</tool_response>"), "bad tool_response: {}", rendered);
        assert!(rendered.contains("<think>\nLet me call calc.\n</think>"), "bad reasoning: {}", rendered);
        assert!(rendered.ends_with("<|im_start|>assistant\n"), "bad gen prompt: {}", rendered);
    }

    #[test]
    fn olmoe_and_tinyllama_chat_template_exact_text() {
        let tiny = Path::new("../test_models/tinyllama_1_1b_bf16");
        if tiny.is_dir() {
            let tok = ModelTokenizer::load(tiny, &[2]).expect("load tinyllama");
            let msgs = vec![msg("user", "Hi")];
            let rendered = tok
                .apply_chat_template(&msgs, &ChatTemplateOptions::default())
                .expect("tinyllama chat");
            assert_eq!(rendered, "<|user|>\nHi</s>\n<|assistant|>\n");
        }
        if let Some(olmoe) = external_model_dir("allenai--OLMoE-1B-7B-0924-Instruct") {
            let tok = ModelTokenizer::load(&olmoe, &[50279]).expect("load olmoe");
            let msgs = vec![msg("user", "Hi")];
            let rendered = tok
                .apply_chat_template(&msgs, &ChatTemplateOptions::default())
                .expect("olmoe chat");
            assert_eq!(rendered, "<|endoftext|><|user|>\nHi\n<|assistant|>\n");
        }
    }
}

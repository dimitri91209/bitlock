// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Checkpoint quantization, multimodal, chat-template, and generation-default detectors.
//!
//! Inspects parsed JSON configuration files (`config.json`, `generation_config.json`,
//! `tokenizer_config.json`, `chat_template.jinja`) and `.safetensors` header metadata
//! without reading tensor payloads.
//!
//! Used by: `crate::serve::model_metadata::{mod, benchmark_catalog}`.
//! Calls: `crate::next_gen_codec::binary_format::FormatId`, `serde_json`.

use super::{
    GenerationDefaults, MultimodalCapabilities, NativeKvDtype, QuantFormatInfo,
    TemplateCapabilities, DEFAULT_MAX_NEW_TOKENS,
};
use crate::next_gen_codec::binary_format::FormatId;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

pub fn format_id_label(id: u32) -> String {
    match FormatId::from_u32(id) {
        Some(FormatId::Passthrough) => "Passthrough".to_string(),
        Some(FormatId::Bf16ChainedPopcount12OctSplitDraft) => {
            "Bf16ChainedPopcount12OctSplitDraft".to_string()
        }
        Some(FormatId::Bf16ChainedPopcount12OctDirect) => "Bf16ChainedPopcount12OctDirect".to_string(),
        Some(FormatId::Bf16ChainedPopcount20OctDirect) => "Bf16ChainedPopcount20OctDirect".to_string(),
        Some(FormatId::Bf16Swar4Lane12OctDirect) => "Bf16Swar4Lane12OctDirect".to_string(),
        Some(FormatId::Fp16ChainedPopcount10OctDirect) => "Fp16ChainedPopcount10OctDirect".to_string(),
        Some(FormatId::Fp32ChainedPopcount11OctDirect) => "Fp32ChainedPopcount11OctDirect".to_string(),
        Some(FormatId::Int8Centered7BitSwarTile) => "Int8Centered7BitSwarTile".to_string(),
        Some(FormatId::Fp8E4M3Modal2BitTile) => "Fp8E4M3Modal2BitTile".to_string(),
        Some(FormatId::Nvfp4E2M1Delta4Scales) => "Nvfp4E2M1Delta4Scales".to_string(),
        Some(FormatId::Bf16SubtractiveSevenOctave) => "Bf16SubtractiveSevenOctave".to_string(),
        Some(FormatId::Fp16SubtractiveFourOctave) => "Fp16SubtractiveFourOctave".to_string(),
        Some(FormatId::Fp32SevenOctaveSplitDraft) => "Fp32SevenOctaveSplitDraft".to_string(),
        Some(FormatId::GptqInt4SplitThreeBitCore) => "GptqInt4SplitThreeBitCore".to_string(),
        Some(FormatId::Fp8E4M3SevenOctaveSplitDraft) => "Fp8E4M3SevenOctaveSplitDraft".to_string(),
        None => format!("FormatId({})", id),
    }
}

pub(super) fn detect_quant_format(
    header_meta_list: &[serde_json::Map<String, Value>],
    has_bitlock_tensors: bool,
    native_dtype: NativeKvDtype,
) -> QuantFormatInfo {
    let mut format_ids_set: BTreeSet<u32> = BTreeSet::new();
    let mut has_nextgen = false;
    let mut has_legacy = has_bitlock_tensors;
    let mut orig_bytes_estimate: Option<u64> = None;

    for meta in header_meta_list {
        if let Some(raw_desc) = meta.get("tensor_descriptors_json").and_then(|v| v.as_str()) {
            has_nextgen = true;
            if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(raw_desc) {
                for desc in map.values() {
                    if let Some(fid) = desc.get("format_id").and_then(|v| v.as_u64()) {
                        format_ids_set.insert(fid as u32);
                    }
                }
            }
        }
        if meta.contains_key("bitlock_tensor_specs") || meta.contains_key("bitlock_accuracy_mode") {
            has_legacy = true;
        }
        if orig_bytes_estimate.is_none() {
            for k in ["orig_total_bytes", "bitlock_orig_total_bytes"] {
                if let Some(n) = meta.get(k).and_then(|v| match v {
                    Value::String(s) => s.parse::<u64>().ok(),
                    Value::Number(num) => num.as_u64(),
                    _ => None,
                }) {
                    orig_bytes_estimate = Some(n);
                    break;
                }
            }
        }
    }

    let format_ids: Vec<u32> = format_ids_set.into_iter().collect();
    let format_names: Vec<String> = format_ids.iter().map(|&id| format_id_label(id)).collect();
    let non_passthrough_ids: Vec<u32> = format_ids.iter().copied().filter(|&id| id != 0).collect();

    if has_nextgen && has_legacy {
        return QuantFormatInfo {
            kind: "mixed".to_string(),
            summary: format!("BitLock Mixed ({})", format_names.join(", ")),
            format_ids,
            format_names,
            is_quantized: true,
            orig_bytes_estimate,
        };
    }
    if has_nextgen {
        let is_quantized = !non_passthrough_ids.is_empty();
        let summary = if non_passthrough_ids.len() == 1 {
            let fid = non_passthrough_ids[0];
            format!("FormatId {} ({})", fid, format_id_label(fid))
        } else if non_passthrough_ids.is_empty() {
            format!("Native {} (NextGen Passthrough)", native_dtype.display_name())
        } else {
            let labels: Vec<String> = non_passthrough_ids
                .iter()
                .map(|&fid| format!("{}", fid))
                .collect();
            format!("BitLock NextGen (FormatIds {})", labels.join(", "))
        };
        return QuantFormatInfo {
            kind: "bitlock_nextgen".to_string(),
            summary,
            format_ids,
            format_names,
            is_quantized,
            orig_bytes_estimate,
        };
    }
    if has_legacy {
        return QuantFormatInfo {
            kind: "bitlock_legacy".to_string(),
            summary: "BitLock Legacy (bitlock)".to_string(),
            format_ids,
            format_names,
            is_quantized: true,
            orig_bytes_estimate,
        };
    }

    QuantFormatInfo {
        kind: "native".to_string(),
        summary: format!("Native {}", native_dtype.display_name()),
        format_ids: Vec::new(),
        format_names: Vec::new(),
        is_quantized: false,
        orig_bytes_estimate: None,
    }
}

pub(super) fn detect_multimodal_capabilities(
    root_cfg: Option<&serde_json::Map<String, Value>>,
    architectures: &[String],
    model_type: &str,
) -> MultimodalCapabilities {
    let mut vision = false;
    let mut audio = false;
    let mut markers = Vec::new();

    if let Some(cfg) = root_cfg {
        for key in [
            "vision_tower",
            "vision_config",
            "visual",
            "image_token_id",
            "image_token_index",
            "mm_projector",
            "mm_projector_type",
            "multi_modal_projector",
            "video_token_id",
            "vision_encoder",
        ] {
            if let Some(val) = cfg.get(key) {
                if !val.is_null() {
                    vision = true;
                    markers.push(key.to_string());
                }
            }
        }
        for key in [
            "audio_tower",
            "audio_config",
            "audio_token_id",
            "audio_token_index",
            "audio_encoder",
        ] {
            if let Some(val) = cfg.get(key) {
                if !val.is_null() {
                    audio = true;
                    markers.push(key.to_string());
                }
            }
        }
    }

    let mt = model_type.to_ascii_lowercase();
    if mt.contains("vl") || mt.contains("vision") || mt.contains("llava") {
        vision = true;
    }
    if mt.contains("audio") || mt.contains("whisper") {
        audio = true;
    }
    for arch in architectures {
        let al = arch.to_ascii_lowercase();
        if al.contains("vision") || al.contains("vl") || al.contains("llava") || al.contains("multimodal") {
            vision = true;
        }
        if al.contains("audio") || al.contains("whisper") {
            audio = true;
        }
    }

    MultimodalCapabilities {
        text: true,
        vision,
        audio,
        display_only_multimodal: vision || audio,
        detected_markers: markers,
    }
}

fn extract_primary_chat_template(tok_cfg: Option<&Value>) -> (Option<String>, Option<String>) {
    let Some(obj) = tok_cfg.and_then(|v| v.as_object()) else {
        return (None, None);
    };
    let Some(ct) = obj.get("chat_template") else {
        return (None, None);
    };
    match ct {
        Value::String(s) if !s.trim().is_empty() => {
            (Some(s.clone()), Some("tokenizer_config.json".to_string()))
        }
        Value::Array(arr) => {
            // Prefer entry named "default"; otherwise take the first valid entry.
            let mut first: Option<(String, String)> = None;
            for item in arr {
                let Some(entry) = item.as_object() else { continue };
                let name = entry.get("name").and_then(|v| v.as_str()).unwrap_or("unnamed");
                let tpl = entry.get("template").and_then(|v| v.as_str()).unwrap_or("");
                if tpl.trim().is_empty() {
                    continue;
                }
                if name == "default" {
                    return (
                        Some(tpl.to_string()),
                        Some("tokenizer_config.json[default]".to_string()),
                    );
                }
                if first.is_none() {
                    first = Some((tpl.to_string(), format!("tokenizer_config.json[{}]", name)));
                }
            }
            match first {
                Some((t, src)) => (Some(t), Some(src)),
                None => (None, None),
            }
        }
        _ => (None, None),
    }
}

pub(super) fn detect_template_capabilities(
    model_dir: &Path,
    has_chat_template_file: bool,
    header_meta_list: &[serde_json::Map<String, Value>],
    tok_cfg: Option<&Value>,
    model_cfg: Option<&Value>,
    model_type: &str,
) -> TemplateCapabilities {
    let (template_text, template_source) = if has_chat_template_file {
        let text = fs::read_to_string(model_dir.join("chat_template.jinja")).ok();
        (text, Some("chat_template.jinja".to_string()))
    } else {
        extract_primary_chat_template(tok_cfg)
    };

    let has_chat_template = template_text.as_deref().map(|s| !s.trim().is_empty()).unwrap_or(false);
    let tpl_str = template_text.as_deref().unwrap_or("");

    let mut has_think_added = false;
    let mut has_tool_added = false;
    if let Some(dec) = tok_cfg
        .and_then(|v| v.as_object())
        .and_then(|m| m.get("added_tokens_decoder"))
        .and_then(|v| v.as_object())
    {
        for entry in dec.values() {
            if let Some(content) = entry.get("content").and_then(|v| v.as_str()) {
                if content == "<think>" || content == "</think>" {
                    has_think_added = true;
                }
                if content == "<tool_call>" || content == "</tool_call>" {
                    has_tool_added = true;
                }
            }
        }
    }

    let effort_levels = extract_native_effort_levels(tpl_str, header_meta_list, tok_cfg, model_cfg);
    let supports_thinking = has_think_added
        || !effort_levels.is_empty()
        || tpl_str.contains("<think>")
        || tpl_str.contains("enable_thinking")
        || tpl_str.contains("reasoning_content")
        || tpl_str.contains("reasoning_effort");
    let thinking_mode = if !effort_levels.is_empty() {
        "effort".to_string()
    } else if supports_thinking {
        "boolean".to_string()
    } else {
        "none".to_string()
    };
    let supports_tools = has_tool_added
        || tpl_str.contains("<tool_call>")
        || tpl_str.contains("tool_calls")
        || tpl_str.contains("if tools");

    let tool_format_hint = if !supports_tools {
        None
    } else if tpl_str.contains("<tool_call>") || has_tool_added || model_type.to_ascii_lowercase().starts_with("qwen") {
        Some("qwen3_xml".to_string())
    } else {
        Some("json_block".to_string())
    };

    TemplateCapabilities {
        has_chat_template,
        chat_template_source: if has_chat_template { template_source } else { None },
        supports_thinking,
        thinking_mode,
        effort_levels,
        supports_tools,
        tool_format_hint,
    }
}

/// Extract valid `reasoning_effort` / `effort` level labels natively from `.safetensors`
/// `__metadata__`, `tokenizer_config.json`, `config.json`, or the Jinja chat template.
///
/// Passes the exact model-defined labels straight through with zero hardcoded cap or invented levels.
pub(super) fn extract_native_effort_levels(
    tpl_str: &str,
    header_meta_list: &[serde_json::Map<String, Value>],
    tok_cfg: Option<&Value>,
    model_cfg: Option<&Value>,
) -> Vec<String> {
    let mut levels: Vec<String> = Vec::new();
    let push_unique = |out: &mut Vec<String>, s: &str| {
        let trimmed = s.trim();
        if !trimmed.is_empty()
            && trimmed.len() <= 32
            && trimmed
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            && !out.iter().any(|existing| existing == trimmed)
        {
            out.push(trimmed.to_string());
        }
    };
    let push_value = |out: &mut Vec<String>, val: &Value| match val {
        Value::Array(arr) => {
            for item in arr {
                if let Some(s) = item.as_str() {
                    push_unique(out, s);
                }
            }
        }
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.starts_with('[') {
                if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(trimmed) {
                    for item in arr {
                        if let Some(lbl) = item.as_str() {
                            push_unique(out, lbl);
                        }
                    }
                    return;
                }
            }
            for part in trimmed.split(',') {
                push_unique(out, part.trim_matches(|c| c == '"' || c == '\''));
            }
        }
        _ => {}
    };

    let keys = ["reasoning_effort_levels", "effort_levels", "thinking_levels"];
    for meta in header_meta_list {
        for key in keys {
            if let Some(v) = meta.get(key) {
                push_value(&mut levels, v);
            }
        }
    }
    if !levels.is_empty() {
        return levels;
    }

    for src in [tok_cfg, model_cfg].into_iter().flatten() {
        for key in keys {
            if let Some(v) = src.get(key) {
                push_value(&mut levels, v);
            }
        }
    }
    if !levels.is_empty() {
        return levels;
    }

    // Parse quoted string lists in `<var> in [...]` / `<var> in (...)` inside chat template.
    for needle in [
        "reasoning_effort in [",
        "reasoning_effort in (",
        "thinking_effort in [",
        "thinking_effort in (",
    ] {
        let mut rest = tpl_str;
        while let Some(pos) = rest.find(needle) {
            let after = &rest[pos + needle.len()..];
            let close = if needle.ends_with('[') { ']' } else { ')' };
            if let Some(end) = after.find(close) {
                let inner = &after[..end];
                for part in inner.split(',') {
                    let p = part.trim().trim_matches(|c| c == '"' || c == '\'');
                    push_unique(&mut levels, p);
                }
            }
            rest = after;
        }
    }

    // Parse chained equality checks: `reasoning_effort == "low"` or `reasoning_effort == 'xhigh'`.
    for needle in [
        "reasoning_effort == \"",
        "reasoning_effort == '",
        "reasoning_effort==\"",
        "reasoning_effort=='",
    ] {
        let quote = needle.chars().last().unwrap_or('"');
        let mut rest = tpl_str;
        while let Some(pos) = rest.find(needle) {
            let after = &rest[pos + needle.len()..];
            if let Some(end) = after.find(quote) {
                push_unique(&mut levels, &after[..end]);
            }
            rest = after;
        }
    }

    levels
}

fn parse_token_id_list(val: &Value) -> Vec<u32> {
    let mut out = Vec::new();
    match val {
        Value::Number(n) => {
            if let Some(id) = n.as_u64().and_then(|x| u32::try_from(x).ok()) {
                out.push(id);
            }
        }
        Value::String(s) => {
            if let Ok(id) = s.trim().parse::<u32>() {
                out.push(id);
            } else if let Ok(parsed) = serde_json::from_str::<Value>(s) {
                return parse_token_id_list(&parsed);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                if let Some(id) = item.as_u64().and_then(|x| u32::try_from(x).ok()) {
                    if !out.contains(&id) {
                        out.push(id);
                    }
                }
            }
        }
        _ => {}
    }
    out
}

fn parse_f64_val(val: &Value) -> Option<f64> {
    match val {
        Value::Number(n) => n.as_f64().filter(|x| x.is_finite()),
        Value::String(s) => s.trim().parse::<f64>().ok().filter(|x| x.is_finite()),
        _ => None,
    }
}

fn parse_u64_val(val: &Value) -> Option<u64> {
    match val {
        Value::Number(n) => n.as_u64(),
        Value::String(s) => s.trim().parse::<u64>().ok(),
        _ => None,
    }
}

fn parse_bool_val(val: &Value) -> Option<bool> {
    match val {
        Value::Bool(b) => Some(*b),
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => Some(true),
            "false" | "0" | "no" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

/// Resolve generation defaults in strict precedence order:
/// `generation_config.json` -> `.safetensors` `__metadata__` -> `config.json` -> safe defaults.
pub(super) fn resolve_generation_defaults(
    gen_cfg: Option<&Value>,
    header_meta_list: &[serde_json::Map<String, Value>],
    model_cfg: Option<&Value>,
    max_position_embeddings: u64,
) -> GenerationDefaults {
    let mut sources: BTreeMap<String, String> = BTreeMap::new();
    let gen_map = gen_cfg.and_then(|v| v.as_object());
    let cfg_map = model_cfg.and_then(|v| v.as_object());
    let meta_map = header_meta_list.first();

    let lookup = |keys: &[&str]| -> Option<(&Value, &'static str)> {
        for &k in keys {
            if let Some(v) = gen_map.and_then(|m| m.get(k)).filter(|v| !v.is_null()) {
                return Some((v, "generation_config.json"));
            }
        }
        for &k in keys {
            if let Some(v) = meta_map.and_then(|m| m.get(k)).filter(|v| !v.is_null()) {
                return Some((v, "safetensors.__metadata__"));
            }
        }
        for &k in keys {
            if let Some(v) = cfg_map.and_then(|m| m.get(k)).filter(|v| !v.is_null()) {
                return Some((v, "config.json"));
            }
        }
        None
    };

    let do_sample_explicit = lookup(&["do_sample"]).and_then(|(v, src)| {
        parse_bool_val(v).map(|b| (b, src))
    });

    let temperature = match lookup(&["temperature"]) {
        Some((v, src)) => match parse_f64_val(v) {
            Some(t) if t >= 0.0 => {
                sources.insert("temperature".to_string(), src.to_string());
                t
            }
            _ => {
                sources.insert("temperature".to_string(), "default".to_string());
                0.0
            }
        },
        None => {
            sources.insert("temperature".to_string(), "default".to_string());
            0.0
        }
    };

    let do_sample = match do_sample_explicit {
        Some((b, src)) => {
            sources.insert("do_sample".to_string(), src.to_string());
            b
        }
        None => {
            sources.insert("do_sample".to_string(), "default".to_string());
            temperature > 0.0
        }
    };

    let top_p = match lookup(&["top_p"]).and_then(|(v, src)| parse_f64_val(v).map(|x| (x, src))) {
        Some((p, src)) if p > 0.0 && p <= 1.0 => {
            sources.insert("top_p".to_string(), src.to_string());
            p
        }
        _ => {
            sources.insert("top_p".to_string(), "default".to_string());
            1.0
        }
    };

    let top_k = match lookup(&["top_k"]).and_then(|(v, src)| parse_u64_val(v).map(|x| (x, src))) {
        Some((k, src)) => {
            sources.insert("top_k".to_string(), src.to_string());
            u32::try_from(k).unwrap_or(u32::MAX)
        }
        None => {
            sources.insert("top_k".to_string(), "default".to_string());
            0
        }
    };

    let min_p = match lookup(&["min_p"]).and_then(|(v, src)| parse_f64_val(v).map(|x| (x, src))) {
        Some((mp, src)) if (0.0..=1.0).contains(&mp) => {
            sources.insert("min_p".to_string(), src.to_string());
            mp
        }
        _ => {
            sources.insert("min_p".to_string(), "default".to_string());
            0.0
        }
    };

    let repetition_penalty = match lookup(&["repetition_penalty"])
        .and_then(|(v, src)| parse_f64_val(v).map(|x| (x, src)))
    {
        Some((rp, src)) if rp > 0.0 => {
            sources.insert("repetition_penalty".to_string(), src.to_string());
            rp
        }
        _ => {
            sources.insert("repetition_penalty".to_string(), "default".to_string());
            1.0
        }
    };

    let max_ctx = usize::try_from(max_position_embeddings.max(1)).unwrap_or(DEFAULT_MAX_NEW_TOKENS);
    let max_new_tokens = match lookup(&["max_new_tokens"])
        .and_then(|(v, src)| parse_u64_val(v).map(|x| (x, src)))
    {
        Some((m, src)) if m > 0 => {
            sources.insert("max_new_tokens".to_string(), src.to_string());
            usize::try_from(m).unwrap_or(DEFAULT_MAX_NEW_TOKENS).min(max_ctx)
        }
        _ => {
            sources.insert("max_new_tokens".to_string(), "default".to_string());
            DEFAULT_MAX_NEW_TOKENS.min(max_ctx)
        }
    };

    let bos_token_id = lookup(&["bos_token_id"]).and_then(|(v, src)| {
        let ids = parse_token_id_list(v);
        ids.first().copied().map(|id| {
            sources.insert("bos_token_id".to_string(), src.to_string());
            id
        })
    });

    let pad_token_id = lookup(&["pad_token_id"]).and_then(|(v, src)| {
        let ids = parse_token_id_list(v);
        ids.first().copied().map(|id| {
            sources.insert("pad_token_id".to_string(), src.to_string());
            id
        })
    });

    let eos_token_ids = match lookup(&["eos_token_id", "eos_token_ids"]) {
        Some((v, src)) => {
            let ids = parse_token_id_list(v);
            if !ids.is_empty() {
                sources.insert("eos_token_ids".to_string(), src.to_string());
            }
            ids
        }
        None => Vec::new(),
    };

    GenerationDefaults {
        temperature,
        top_p,
        top_k,
        min_p,
        repetition_penalty,
        max_new_tokens,
        bos_token_id,
        eos_token_ids,
        pad_token_id,
        do_sample,
        sources,
    }
}

pub(super) fn sanitize_model_id(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut last_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '.' || ch == '_' || ch == '-' {
            out.push(ch);
            last_dash = false;
        } else if !last_dash && !out.is_empty() {
            out.push('-');
            last_dash = true;
        }
    }
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "model".to_string()
    } else {
        trimmed
    }
}

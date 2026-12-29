// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Integration and unit tests for the OpenAI-compatible HTTP/SSE server.
//!
//! Used by: unit test runner (`serve::openai_api::tests`).
//! Calls: `crate::serve::openai_api::*`.

use super::*;
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

struct MockEngine {
    loaded: bool,
    model_id: String,
    max_seq_len: u32,
    chunks: Vec<String>,
    delay_ms: u64,
}

impl MockEngine {
    fn new(chunks: Vec<&str>) -> Self {
        Self {
            loaded: true,
            model_id: "mock-qwen3".to_string(),
            max_seq_len: 128,
            chunks: chunks.into_iter().map(String::from).collect(),
            delay_ms: 0,
        }
    }
}

impl ServeEngine for MockEngine {
    fn list_models_rich(&self) -> Vec<Value> {
        vec![json!({ "id": self.model_id, "max_seq_len": self.max_seq_len })]
    }

    fn list_models_openai(&self) -> Vec<Value> {
        vec![json!({ "id": self.model_id, "object": "model", "owned_by": "bitlock" })]
    }

    fn status_snapshot(&self) -> EngineStatusSnapshot {
        EngineStatusSnapshot {
            loaded: self.loaded,
            model_id: Some(self.model_id.clone()),
            max_seq_len: self.max_seq_len,
            kv_dtype: Some("bf16".to_string()),
            supported_kv_dtypes: vec!["bf16".to_string()],
            default_max_new_tokens: 64,
            supports_thinking: true,
            supports_tools: true,
            ..Default::default()
        }
    }

    fn render_chat_prompt(
        &self,
        messages: &[NormalizedMessage],
        _tools: Option<&Value>,
        _enable_thinking: bool,
        _reasoning_effort: Option<&str>,
    ) -> Result<String, String> {
        let mut out = String::new();
        for m in messages {
            out.push_str(&format!("<{}>: {}\n", m.role, m.content));
        }
        Ok(out)
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        Ok((0..text.split_whitespace().count().max(1))
            .map(|i| i as u32)
            .collect())
    }

    fn generate_stream(
        &mut self,
        prompt_ids: &[u32],
        _params: &GenerationParams,
        cancel: &AtomicBool,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<GenerationStats, String> {
        let mut emitted = 0u32;
        let mut finish_reason = "stop";
        for ch in &self.chunks {
            if cancel.load(Ordering::Acquire) {
                finish_reason = "abort";
                break;
            }
            if self.delay_ms > 0 {
                thread::sleep(Duration::from_millis(self.delay_ms));
            }
            emitted += 1;
            if !on_text(ch) {
                finish_reason = "stop";
                break;
            }
        }
        Ok(GenerationStats {
            prompt_tokens: prompt_ids.len() as u32,
            completion_tokens: emitted,
            prefill_ms: 1.5,
            decode_tok_s: 100.0,
            finish_reason: finish_reason.to_string(),
            kv_cache_hit_tokens: 0,
        })
    }

    fn load_model(&mut self, req: &LoadModelRequest) -> Result<EngineStatusSnapshot, String> {
        if let Some(ref m) = req.model {
            self.model_id = m.clone();
        }
        if let Some(n) = req.max_seq_len {
            self.max_seq_len = n;
        }
        self.loaded = true;
        Ok(self.status_snapshot())
    }

    fn unload_model(&mut self) -> EngineStatusSnapshot {
        self.loaded = false;
        self.status_snapshot()
    }
}

fn send_raw(addr: std::net::SocketAddr, raw: &str) -> String {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s.write_all(raw.as_bytes()).unwrap();
    let mut buf = Vec::new();
    let _ = s.read_to_end(&mut buf);
    String::from_utf8_lossy(&buf).into_owned()
}

#[test]
fn normalizes_developer_and_content_array_messages() {
    let val = json!([
        { "role": "developer", "content": "Be concise." },
        { "role": "user", "content": [
            { "type": "text", "text": "Hello " },
            { "type": "text", "text": "world!" }
        ]},
        { "role": "tool", "tool_call_id": "call_1", "name": "ls", "content": "a.rs" }
    ]);
    let norm = normalize_messages(&val).unwrap();
    assert_eq!(norm[0].role, "system");
    assert_eq!(norm[1].content, "Hello world!");
    assert_eq!(norm[2].role, "tool");
    assert_eq!(norm[2].tool_call_id.as_deref(), Some("call_1"));
}

#[test]
fn extracts_and_validates_multimodal_payloads() {
    let messages = json!([
        {
            "role": "user",
            "content": [
                { "type": "text", "text": "Describe these inputs." },
                { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAECAw==" } },
                { "type": "image_url", "image_url": { "url": "https://example.com/cat.png" } },
                { "type": "video", "video": { "url": "data:video/mp4;base64,BAUG" } },
                { "type": "input_audio", "input_audio": { "data": "BwgJ", "format": "wav" } }
            ]
        }
    ]);
    let body = json!({
        "pixel_values": { "shape": [3, 2, 2], "dtype": "bf16", "data": [16256, 16256, 16256, 16256, 16256, 16256, 16256, 16256, 16256, 16256, 16256, 16256] },
        "mel": { "shape": [2, 3], "dtype": "f16", "data_b64": "AAECAwQFBgcICQoL" }
    });
    let media = extract_media_payload(&messages, &body).unwrap();
    assert_eq!(media.images.len(), 3);
    assert_eq!(
        media.images[0],
        ImagePayload::EncodedBytes {
            mime_type: "image/png".to_string(),
            bytes: vec![0, 1, 2, 3],
        }
    );
    assert_eq!(
        media.images[1],
        ImagePayload::Url("https://example.com/cat.png".to_string())
    );
    match &media.images[2] {
        ImagePayload::PixelValues(t) => {
            assert_eq!(t.shape, vec![3, 2, 2]);
            assert_eq!(t.dtype, "bf16");
            assert_eq!(t.data_bytes.len(), 24);
        }
        other => panic!("expected PixelValues, got {other:?}"),
    }
    assert_eq!(
        media.videos[0],
        VideoPayload::EncodedBytes {
            mime_type: "video/mp4".to_string(),
            bytes: vec![4, 5, 6],
        }
    );
    assert_eq!(media.audios.len(), 2);
    assert_eq!(
        media.audios[0],
        AudioPayload::EncodedBytes {
            format: "wav".to_string(),
            bytes: vec![7, 8, 9],
        }
    );
    match &media.audios[1] {
        AudioPayload::Mel(t) => {
            assert_eq!(t.shape, vec![2, 3]);
            assert_eq!(t.dtype, "f16");
            assert_eq!(t.data_bytes.len(), 12);
        }
        other => panic!("expected Mel, got {other:?}"),
    }

    // Verify 1:1 bridge into VlmMediaInput & AudioMelInput (including bf16/f16 lossless widening).
    let vlm_media = media.to_vlm_media_input().unwrap().expect("expected VlmMediaInput");
    let img = vlm_media.image.unwrap();
    assert_eq!((img.height, img.width, img.chw_values.len()), (2, 2, 12));
    assert!(img.chw_values.iter().all(|&v| v == 1.0));
    let mel_in = media.to_audio_mel_input().unwrap().expect("expected AudioMelInput");
    assert_eq!((mel_in.num_mel_bins, mel_in.num_frames, mel_in.mel_values.len()), (2, 3, 6));

    // Invalid channel count on CHW image must be rejected by to_vlm_media_input.
    let bad_ch = json!({ "pixel_values": { "shape": [4, 2, 2], "dtype": "u8", "data": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] } });
    let parsed_bad_ch = extract_media_payload(&json!([]), &bad_ch).unwrap();
    assert!(parsed_bad_ch.to_vlm_media_input().is_err());

    // Invalid base64, shape mismatch, and unsupported dtype must fail cleanly.
    let bad_b64 = json!([{ "role": "user", "content": [{ "type": "image_url", "image_url": { "url": "data:image/png;base64,!!!" } }] }]);
    assert!(extract_media_payload(&bad_b64, &json!({})).is_err());
    let bad_shape = json!({ "mel": { "shape": [2, 2], "dtype": "bf16", "data": [1, 2, 3] } });
    assert!(extract_media_payload(&json!([]), &bad_shape).is_err());
    let bad_dtype = json!({ "mel": { "shape": [2, 2], "dtype": "fp99", "data": [1, 2, 3, 4] } });
    assert!(extract_media_payload(&json!([]), &bad_dtype).is_err());

    // Encoded-only container bytes must fail validate_numeric_media loudly (no decoder crates).
    let encoded_only_img = json!([{ "role": "user", "content": [{ "type": "image_url", "image_url": { "url": "data:image/png;base64,AAECAw==" } }] }]);
    let encoded_img_payload = extract_media_payload(&encoded_only_img, &json!({})).unwrap();
    assert!(encoded_img_payload.validate_numeric_media().is_err());
    let encoded_only_wav = json!([{ "role": "user", "content": [{ "type": "input_audio", "input_audio": { "data": "BwgJ", "format": "wav" } }] }]);
    let encoded_wav_payload = extract_media_payload(&encoded_only_wav, &json!({})).unwrap();
    assert!(encoded_wav_payload.validate_numeric_media().is_err());
    let numeric_only = json!({
        "pixel_values": { "shape": [3, 2, 2], "dtype": "bf16", "data": vec![16256; 12] },
        "mel": { "shape": [2, 3], "dtype": "f16", "data_b64": "AAECAwQFBgcICQoL" }
    });
    let numeric_payload = extract_media_payload(&json!([]), &numeric_only).unwrap();
    assert!(numeric_payload.validate_numeric_media().is_ok());
    assert!(numeric_payload.has_vlm_tensor());
    assert!(numeric_payload.has_audio_tensor());
}

#[test]
fn chat_completions_forwards_media_and_rejects_malformed_payload() {
    struct RecordingMediaEngine {
        seen_media: Arc<Mutex<Option<MediaPayload>>>,
    }
    impl ServeEngine for RecordingMediaEngine {
        fn list_models_rich(&self) -> Vec<Value> { vec![] }
        fn list_models_openai(&self) -> Vec<Value> { vec![] }
        fn status_snapshot(&self) -> EngineStatusSnapshot {
            EngineStatusSnapshot {
                loaded: true,
                model_id: Some("mock-vlm".to_string()),
                max_seq_len: 128,
                default_max_new_tokens: 16,
                ..Default::default()
            }
        }
        fn render_chat_prompt(
            &self,
            messages: &[NormalizedMessage],
            _tools: Option<&Value>,
            _enable_thinking: bool,
            _reasoning_effort: Option<&str>,
        ) -> Result<String, String> {
            Ok(messages.iter().map(|m| m.content.as_str()).collect::<Vec<_>>().join(" "))
        }
        fn encode(&self, _text: &str) -> Result<Vec<u32>, String> { Ok(vec![1, 2, 3]) }
        fn generate_stream(
            &mut self,
            prompt_ids: &[u32],
            params: &GenerationParams,
            _cancel: &AtomicBool,
            on_text: &mut dyn FnMut(&str) -> bool,
        ) -> Result<GenerationStats, String> {
            *self.seen_media.lock().unwrap() = params.media.clone();
            on_text("ok");
            Ok(GenerationStats {
                prompt_tokens: prompt_ids.len() as u32,
                completion_tokens: 1,
                finish_reason: "stop".to_string(),
                ..Default::default()
            })
        }
        fn load_model(&mut self, _req: &LoadModelRequest) -> Result<EngineStatusSnapshot, String> {
            Ok(self.status_snapshot())
        }
        fn unload_model(&mut self) -> EngineStatusSnapshot { self.status_snapshot() }
    }

    let seen_media = Arc::new(Mutex::new(None));
    let engine = RecordingMediaEngine {
        seen_media: Arc::clone(&seen_media),
    };
    let state = ServeState::new(Box::new(engine), None, ServerVersions::default(), "<html></html>");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let sd_cl = Arc::clone(&shutdown);
    let st_cl = Arc::clone(&state);
    let handle = thread::spawn(move || run_http_server(listener, st_cl, sd_cl, 4).unwrap());

    let valid_body = json!({
        "messages": [{
            "role": "user",
            "content": [
                { "type": "text", "text": "describe" },
                { "type": "audio", "audio": { "url": "data:audio/wav;base64,AAEC" } }
            ]
        }],
        "pixel_values": { "shape": [3, 1, 2, 2], "dtype": "u8", "data": [1,2,3,4,5,6,7,8,9,10,11,12] }
    }).to_string();
    let resp = send_raw(
        addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{}",
            valid_body.len(),
            valid_body
        ),
    );
    assert!(resp.contains("200 OK"), "resp={resp}");
    let captured = seen_media.lock().unwrap().clone().expect("expected media payload");
    assert_eq!(captured.audios.len(), 1);
    assert_eq!(captured.videos.len(), 1);

    let invalid_body = json!({
        "messages": [{ "role": "user", "content": "hi" }],
        "mel": { "shape": [2], "dtype": "f32", "data": [1.0, 2.0] }
    }).to_string();
    let bad_resp = send_raw(
        addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{}",
            invalid_body.len(),
            invalid_body
        ),
    );
    assert!(bad_resp.contains("400 Bad Request"), "resp={bad_resp}");
    assert!(bad_resp.contains("invalid_media"), "resp={bad_resp}");

    shutdown.store(true, Ordering::Release);
    handle.join().unwrap();
}

#[test]
fn chat_completions_returns_400_before_sse_when_validate_media_payload_rejects() {
    struct StrictNumericMediaEngine;
    impl ServeEngine for StrictNumericMediaEngine {
        fn list_models_rich(&self) -> Vec<Value> { vec![] }
        fn list_models_openai(&self) -> Vec<Value> { vec![] }
        fn status_snapshot(&self) -> EngineStatusSnapshot {
            EngineStatusSnapshot {
                loaded: true,
                model_id: Some("mock-vlm".to_string()),
                max_seq_len: 128,
                default_max_new_tokens: 16,
                ..Default::default()
            }
        }
        fn render_chat_prompt(
            &self,
            messages: &[NormalizedMessage],
            _tools: Option<&Value>,
            _enable_thinking: bool,
            _reasoning_effort: Option<&str>,
        ) -> Result<String, String> {
            Ok(messages.iter().map(|m| m.content.as_str()).collect::<Vec<_>>().join(" "))
        }
        fn encode(&self, _text: &str) -> Result<Vec<u32>, String> { Ok(vec![1, 2, 3]) }
        fn validate_media_payload(&self, media: &MediaPayload) -> Result<(), String> {
            media.validate_numeric_media()
        }
        fn generate_stream(
            &mut self,
            _prompt_ids: &[u32],
            _params: &GenerationParams,
            _cancel: &AtomicBool,
            _on_text: &mut dyn FnMut(&str) -> bool,
        ) -> Result<GenerationStats, String> {
            panic!("generate_stream must not run when validate_media_payload rejects");
        }
        fn load_model(&mut self, _req: &LoadModelRequest) -> Result<EngineStatusSnapshot, String> {
            Ok(self.status_snapshot())
        }
        fn unload_model(&mut self) -> EngineStatusSnapshot { self.status_snapshot() }
    }

    let state = ServeState::new(
        Box::new(StrictNumericMediaEngine),
        None,
        ServerVersions::default(),
        "<html></html>",
    );
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let sd_cl = Arc::clone(&shutdown);
    let st_cl = Arc::clone(&state);
    let handle = thread::spawn(move || run_http_server(listener, st_cl, sd_cl, 4).unwrap());

    for stream_flag in [false, true] {
        let body = json!({
            "stream": stream_flag,
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAECAw==" } }
                ]
            }]
        }).to_string();
        let resp = send_raw(
            addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            ),
        );
        assert!(resp.contains("400 Bad Request"), "stream={stream_flag} resp={resp}");
        assert!(resp.contains("invalid_media"), "stream={stream_flag} resp={resp}");
        assert!(!resp.contains("text/event-stream"), "stream={stream_flag} resp={resp}");
    }

    shutdown.store(true, Ordering::Release);
    handle.join().unwrap();
}

#[test]
fn integration_endpoints_sse_think_tools_overflow_and_stop() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let engine = MockEngine::new(vec![
        "<th",
        "ink>plan</thi",
        "nk>\n\nHello ",
        "<tool_call>{\"name\":\"ls\",\"arguments\":{\"dir\":\".\"}}</tool_call>",
        " STOP tail",
    ]);
    let state = ServeState::new(Box::new(engine), None, ServerVersions::default(), "<html>ok</html>");
    let shutdown = Arc::new(AtomicBool::new(false));
    let sd_cl = Arc::clone(&shutdown);
    let st_cl = Arc::clone(&state);
    let handle = thread::spawn(move || run_http_server(listener, st_cl, sd_cl, 8).unwrap());

    // 1. /health + / + /v1/models + /api/status
    assert!(send_raw(addr, "GET /health HTTP/1.1\r\nHost: x\r\n\r\n").contains("\"ok\""));
    assert!(send_raw(addr, "GET / HTTP/1.1\r\nHost: x\r\n\r\n").contains("<html>ok</html>"));
    assert!(send_raw(addr, "GET /v1/models/mock-qwen3 HTTP/1.1\r\nHost: x\r\n\r\n").contains("mock-qwen3"));
    assert!(send_raw(addr, "GET /api/status HTTP/1.1\r\nHost: x\r\n\r\n").contains("\"busy\":false"));

    // 2. Non-streaming chat completion splits <think> + tool_calls + stop lookahead
    let body = json!({
        "messages": [
            { "role": "developer", "content": "sys" },
            { "role": "user", "content": [{ "type": "text", "text": "go" }] }
        ],
        "tools": [{ "type": "function", "function": { "name": "ls" } }],
        "stop": ["STOP"]
    })
    .to_string();
    let resp = send_raw(
        addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        ),
    );
    assert!(resp.contains("200 OK"), "resp={}", resp);
    assert!(resp.contains("\"reasoning_content\":\"plan\""), "resp={}", resp);
    assert!(resp.contains("\"finish_reason\":\"tool_calls\""), "resp={}", resp);
    assert!(resp.contains("\"name\":\"ls\""), "resp={}", resp);
    assert!(!resp.contains("tail"), "resp={}", resp);

    // 3. Context overflow returns 400 context_length_exceeded
    let huge = (0..140).map(|_| "tok").collect::<Vec<_>>().join(" ");
    let ov_body = json!({ "prompt": huge }).to_string();
    let ov_resp = send_raw(
        addr,
        &format!(
            "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{}",
            ov_body.len(),
            ov_body
        ),
    );
    assert!(ov_resp.contains("400 Bad Request"), "resp={}", ov_resp);
    assert!(ov_resp.contains("context_length_exceeded"), "resp={}", ov_resp);

    // 4. Streaming SSE chat completion with include_usage
    let sse_body = json!({
        "messages": [{ "role": "user", "content": "hi" }],
        "tools": [{ "type": "function", "function": { "name": "ls" } }],
        "stream": true,
        "stream_options": { "include_usage": true },
        "stop": ["STOP"]
    })
    .to_string();
    let sse_resp = send_raw(
        addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{}",
            sse_body.len(),
            sse_body
        ),
    );
    assert!(sse_resp.contains("text/event-stream"), "resp={}", sse_resp);
    assert!(sse_resp.contains("\"reasoning_content\":\"plan\""), "resp={}", sse_resp);
    assert!(sse_resp.contains("\"tool_calls\""), "resp={}", sse_resp);
    assert!(sse_resp.contains("data: [DONE]"), "resp={}", sse_resp);

    // 5. /api/stop sets flag lock-free & /api/load hot-swaps
    let stop_resp = send_raw(addr, "POST /api/stop HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n");
    assert!(stop_resp.contains("\"stopping\""));
    let load_body = json!({ "model": "reloaded-model", "max_seq_len": 256 }).to_string();
    let load_resp = send_raw(
        addr,
        &format!(
            "POST /api/load HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{}",
            load_body.len(),
            load_body
        ),
    );
    assert!(load_resp.contains("reloaded-model"), "resp={}", load_resp);

    // 6. Lock-free /api/status + /api/stop while a slow request holds the runner lock,
    //    plus queued request execution after stop releases the runner.
    let slow_engine = MockEngine {
        loaded: true,
        model_id: "slow-model".to_string(),
        max_seq_len: 128,
        chunks: (0..20).map(|i| format!("tok{} ", i)).collect(),
        delay_ms: 25,
    };
    let slow_state = ServeState::new(
        Box::new(slow_engine),
        None,
        ServerVersions::default(),
        "<html>slow</html>",
    );
    let slow_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let slow_addr = slow_listener.local_addr().unwrap();
    let slow_sd = Arc::new(AtomicBool::new(false));
    let slow_sd_cl = Arc::clone(&slow_sd);
    let slow_st_cl = Arc::clone(&slow_state);
    let slow_handle =
        thread::spawn(move || run_http_server(slow_listener, slow_st_cl, slow_sd_cl, 8).unwrap());

    let gen_body = json!({
        "messages": [{ "role": "user", "content": "count" }],
        "stream": false
    })
    .to_string();
    let gen_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{}",
        gen_body.len(),
        gen_body
    );
    let gen_thread = thread::spawn(move || send_raw(slow_addr, &gen_req));

    // Wait until slow generation holds the runner lock.
    let mut saw_busy = false;
    for _ in 0..40 {
        if slow_state.busy.load(Ordering::Acquire) {
            saw_busy = true;
            break;
        }
        thread::sleep(Duration::from_millis(5));
    }
    assert!(saw_busy, "expected slow request to enter busy state");

    // /api/status and /api/stop must respond immediately without waiting for the 500ms run.
    let status_busy = send_raw(slow_addr, "GET /api/status HTTP/1.1\r\nHost: x\r\n\r\n");
    assert!(status_busy.contains("\"busy\":true"), "status={}", status_busy);

    let stop_busy = send_raw(
        slow_addr,
        "POST /api/stop HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n",
    );
    assert!(stop_busy.contains("\"was_busy\":true"), "stop={}", stop_busy);

    let aborted_resp = gen_thread.join().unwrap();
    assert!(aborted_resp.contains("\"aborted\":true"), "aborted={}", aborted_resp);

    // Server stays alive and serves subsequent requests normally.
    let health_after = send_raw(slow_addr, "GET /health HTTP/1.1\r\nHost: x\r\n\r\n");
    assert!(health_after.contains("\"ok\""));

    // 7. Disconnected SSE client aborts generation cleanly without crashing.
    {
        let mut s = TcpStream::connect(slow_addr).unwrap();
        let sse_req_body = json!({
            "messages": [{ "role": "user", "content": "count" }],
            "stream": true
        })
        .to_string();
        let sse_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{}",
            sse_req_body.len(),
            sse_req_body
        );
        s.write_all(sse_req.as_bytes()).unwrap();
        drop(s); // close socket immediately
    }
    thread::sleep(Duration::from_millis(100));
    let health_final = send_raw(slow_addr, "GET /health HTTP/1.1\r\nHost: x\r\n\r\n");
    assert!(health_final.contains("\"ok\""));

    let qopts = send_raw(addr, "GET /api/quant-options HTTP/1.1\r\nHost: x\r\n\r\n");
    assert!(qopts.contains("\"benchmark_status\""), "qopts={}", qopts);
    assert!(qopts.contains("\"recommended_formats\""), "qopts={}", qopts);

    let browse = send_raw(addr, "GET /api/browse-dirs HTTP/1.1\r\nHost: x\r\n\r\n");
    assert!(browse.starts_with("HTTP/1.1 200 OK"), "browse={}", browse);
    assert!(browse.contains("\"entries\""), "browse={}", browse);
    assert!(browse.contains("\"roots\""), "browse={}", browse);
    assert!(browse.contains("\"separator\""), "browse={}", browse);

    let browse_bad = send_raw(
        addr,
        "GET /api/browse-dirs?path=/bitlock_nonexistent_dir_xyz_999&exact=1 HTTP/1.1\r\nHost: x\r\n\r\n",
    );
    assert!(
        browse_bad.starts_with("HTTP/1.1 400 Bad Request"),
        "browse_bad={}",
        browse_bad
    );

    slow_sd.store(true, Ordering::Release);
    slow_handle.join().unwrap();

    shutdown.store(true, Ordering::Release);
    handle.join().unwrap();
}

#[test]
fn test_generation_params_validate_sampling() {
    use crate::common::sampling_config::SamplingDecimal;

    let base = GenerationParams {
        max_new_tokens: 16,
        temperature: Some(SamplingDecimal::ZERO),
        top_p: Some(SamplingDecimal::ONE),
        top_k: Some(0),
        min_p: Some(SamplingDecimal::ZERO),
        repetition_penalty: Some(SamplingDecimal::ONE),
        frequency_penalty: Some(SamplingDecimal::ZERO),
        presence_penalty: Some(SamplingDecimal::ZERO),
        logit_bias: Some(vec![(42, 1.5), (100, -100.0)]),
        stop_token_ids: vec![2, 151645],
        seed: Some(42),
        use_graph: None,
        use_self_spec: Some(true),
        enable_thinking: false,
        reasoning_effort: None,
        use_disk_cache: None,
        media: None,
    };
    assert!(base.validate_sampling().is_ok());

    let mut bad_temp = base.clone();
    bad_temp.temperature = Some(SamplingDecimal::new(-5, 1));
    assert!(bad_temp.validate_sampling().is_err());

    let mut bad_top_p = base.clone();
    bad_top_p.top_p = Some(SamplingDecimal::ZERO);
    assert!(bad_top_p.validate_sampling().is_err());
    bad_top_p.top_p = Some(SamplingDecimal::new(11, 1));
    assert!(bad_top_p.validate_sampling().is_err());

    let mut bad_rep = base.clone();
    bad_rep.repetition_penalty = Some(SamplingDecimal::ZERO);
    assert!(bad_rep.validate_sampling().is_err());

    let mut bad_freq = base.clone();
    bad_freq.frequency_penalty = Some(SamplingDecimal::new(25, 1));
    assert!(bad_freq.validate_sampling().is_err());
    bad_freq.frequency_penalty = Some(SamplingDecimal::new(-21, 1));
    assert!(bad_freq.validate_sampling().is_err());

    let mut bad_pres = base.clone();
    bad_pres.presence_penalty = Some(SamplingDecimal::new(21, 1));
    assert!(bad_pres.validate_sampling().is_err());
    bad_pres.presence_penalty = Some(SamplingDecimal {
        mantissa: 1,
        scale: 99,
        reserved_zero: 0,
    });
    assert!(bad_pres.validate_sampling().is_err());

    let mut bad_bias = base.clone();
    bad_bias.logit_bias = Some(vec![(7, 100.5)]);
    assert!(bad_bias.validate_sampling().is_err());
    bad_bias.logit_bias = Some(vec![(7, -100.5)]);
    assert!(bad_bias.validate_sampling().is_err());
}

#[test]
fn live_password_update_and_lan_rebind_preserve_loaded_model() {
    use crate::serve::http::ListenerRebindRequest;
    use std::sync::mpsc;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (rebind_tx, rebind_rx) = mpsc::channel::<ListenerRebindRequest>();
    let state = ServeState::with_network(
        Box::new(MockEngine::new(vec!["ok"])),
        None,
        false,
        addr.to_string(),
        addr.port(),
        Some(rebind_tx),
        ServerVersions::default(),
        "<html>ok</html>",
    );
    let shutdown = Arc::new(AtomicBool::new(false));
    let state_bg = Arc::clone(&state);
    let sd_bg = Arc::clone(&shutdown);
    let handle = thread::spawn(move || {
        let _ = run_http_server_rebindable(listener, state_bg, sd_bg, Some(rebind_rx), 16);
    });

    // 1. Starts open with LAN disabled and mock model loaded.
    let st0 = send_raw(addr, "GET /api/status HTTP/1.1\r\nHost: x\r\n\r\n");
    assert!(st0.starts_with("HTTP/1.1 200 OK"), "st0={}", st0);
    assert!(st0.contains("\"loaded\":true"), "st0={}", st0);
    assert!(st0.contains("\"lan\":false"), "st0={}", st0);
    assert!(st0.contains("\"password_set\":false"), "st0={}", st0);

    // 2. Live password set (no restart, model stays loaded).
    let set_pw = "{\"password\":\"hunter2\"}";
    let set_resp = send_raw(
        addr,
        &format!(
            "POST /api/access HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            set_pw.len(),
            set_pw
        ),
    );
    assert!(set_resp.starts_with("HTTP/1.1 200 OK"), "set_resp={}", set_resp);
    assert!(set_resp.contains("\"password_set\":true"), "set_resp={}", set_resp);

    // Unauthenticated requests to ANY API/non-public URL (incl. query/path tricks) return 401.
    for raw_req in [
        "GET /api/status HTTP/1.1\r\nHost: x\r\n\r\n",
        "GET /api/status?password=hunter2 HTTP/1.1\r\nHost: x\r\n\r\n",
        "GET /api/models HTTP/1.1\r\nHost: x\r\n\r\n",
        "GET /api/browse-dirs HTTP/1.1\r\nHost: x\r\n\r\n",
        "GET /api/access HTTP/1.1\r\nHost: x\r\n\r\n",
        "GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n",
        "GET /../api/models HTTP/1.1\r\nHost: x\r\n\r\n",
        "GET /unknown-route HTTP/1.1\r\nHost: x\r\n\r\n",
        "POST /api/access HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: 15\r\n\r\n{\"password\":\"\"}",
    ] {
        let unauth = send_raw(addr, raw_req);
        assert!(
            unauth.starts_with("HTTP/1.1 401 Unauthorized"),
            "expected 401 for {:?}, got {}",
            raw_req,
            unauth
        );
    }

    let auth = send_raw(
        addr,
        "GET /api/status HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer hunter2\r\n\r\n",
    );
    assert!(auth.starts_with("HTTP/1.1 200 OK"), "auth={}", auth);
    assert!(auth.contains("\"loaded\":true"), "auth={}", auth);

    // 3. Live LAN toggle ON (127.0.0.1 -> 0.0.0.0) and back OFF (0.0.0.0 -> 127.0.0.1) without unloading model.
    let lan_on = "{\"lan\":true}";
    let lan_on_resp = send_raw(
        addr,
        &format!(
            "POST /api/access HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer hunter2\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            lan_on.len(),
            lan_on
        ),
    );
    assert!(lan_on_resp.starts_with("HTTP/1.1 200 OK"), "lan_on_resp={}", lan_on_resp);
    assert!(lan_on_resp.contains("\"lan\":true"), "lan_on_resp={}", lan_on_resp);

    let st_after_lan = send_raw(
        addr,
        "GET /api/status HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer hunter2\r\n\r\n",
    );
    assert!(st_after_lan.starts_with("HTTP/1.1 200 OK"), "st_after_lan={}", st_after_lan);
    assert!(st_after_lan.contains("\"loaded\":true"), "st_after_lan={}", st_after_lan);
    assert!(st_after_lan.contains("\"lan\":true"), "st_after_lan={}", st_after_lan);

    // Clear password + turn LAN back off in one call.
    let reset_body = "{\"lan\":false,\"password\":\"\"}";
    let reset_resp = send_raw(
        addr,
        &format!(
            "POST /api/access HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer hunter2\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            reset_body.len(),
            reset_body
        ),
    );
    assert!(reset_resp.starts_with("HTTP/1.1 200 OK"), "reset_resp={}", reset_resp);
    assert!(reset_resp.contains("\"lan\":false"), "reset_resp={}", reset_resp);
    assert!(reset_resp.contains("\"password_set\":false"), "reset_resp={}", reset_resp);

    let st_open = send_raw(addr, "GET /api/status HTTP/1.1\r\nHost: x\r\n\r\n");
    assert!(st_open.starts_with("HTTP/1.1 200 OK"), "st_open={}", st_open);
    assert!(st_open.contains("\"loaded\":true"), "st_open={}", st_open);

    shutdown.store(true, Ordering::Release);
    handle.join().unwrap();
}

#[test]
fn chat_and_completions_extract_and_validate_extended_sampling_fields() {
    struct CaptureParamsEngine {
        captured: Arc<Mutex<Option<GenerationParams>>>,
        vocab_size: u32,
    }
    impl ServeEngine for CaptureParamsEngine {
        fn list_models_rich(&self) -> Vec<Value> { vec![] }
        fn list_models_openai(&self) -> Vec<Value> { vec![] }
        fn status_snapshot(&self) -> EngineStatusSnapshot {
            EngineStatusSnapshot {
                loaded: true,
                model_id: Some("cap-model".to_string()),
                max_seq_len: 256,
                default_max_new_tokens: 32,
                ..Default::default()
            }
        }
        fn render_chat_prompt(
            &self,
            messages: &[NormalizedMessage],
            _tools: Option<&Value>,
            _enable_thinking: bool,
            _reasoning_effort: Option<&str>,
        ) -> Result<String, String> {
            Ok(messages.iter().map(|m| m.content.as_str()).collect::<Vec<_>>().join(" "))
        }
        fn encode(&self, _text: &str) -> Result<Vec<u32>, String> { Ok(vec![1, 2, 3]) }
        fn validate_sampling_params(&self, params: &GenerationParams) -> Result<(), String> {
            params.validate_sampling()?;
            if let Some(ref biases) = params.logit_bias {
                for &(tok_id, _) in biases {
                    if tok_id >= self.vocab_size {
                        return Err(format!(
                            "logit_bias token_id {} >= vocab_size {}",
                            tok_id, self.vocab_size
                        ));
                    }
                }
            }
            Ok(())
        }
        fn generate_stream(
            &mut self,
            prompt_ids: &[u32],
            params: &GenerationParams,
            _cancel: &AtomicBool,
            on_text: &mut dyn FnMut(&str) -> bool,
        ) -> Result<GenerationStats, String> {
            *self.captured.lock().unwrap() = Some(params.clone());
            on_text("ok");
            Ok(GenerationStats {
                prompt_tokens: prompt_ids.len() as u32,
                completion_tokens: 1,
                finish_reason: "stop".to_string(),
                ..Default::default()
            })
        }
        fn load_model(&mut self, _req: &LoadModelRequest) -> Result<EngineStatusSnapshot, String> {
            Ok(self.status_snapshot())
        }
        fn unload_model(&mut self) -> EngineStatusSnapshot { self.status_snapshot() }
    }

    let captured = Arc::new(Mutex::new(None));
    let engine = CaptureParamsEngine {
        captured: Arc::clone(&captured),
        vocab_size: 1000,
    };
    let state = ServeState::new(Box::new(engine), None, ServerVersions::default(), "<html></html>");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let sd_cl = Arc::clone(&shutdown);
    let st_cl = Arc::clone(&state);
    let handle = thread::spawn(move || run_http_server(listener, st_cl, sd_cl, 4).unwrap());

    // 1. Valid extended sampling fields (mix of top-level and bitlock_options).
    let ok_body = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.7,
        "frequency_penalty": 0.5,
        "presence_penalty": -0.25,
        "logit_bias": {"42": 1.5, "7": -10.0},
        "bitlock_options": {
            "stop_token_ids": [151645, 151643, 151645],
            "use_self_spec": false
        }
    })
    .to_string();
    let resp = send_raw(
        addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            ok_body.len(),
            ok_body
        ),
    );
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "resp={}", resp);
    let got = captured.lock().unwrap().clone().expect("captured params");
    assert_eq!(
        got.frequency_penalty,
        Some(crate::common::sampling_config::SamplingDecimal::new(5, 1))
    );
    assert_eq!(
        got.presence_penalty,
        Some(crate::common::sampling_config::SamplingDecimal::new(-25, 2))
    );
    assert_eq!(got.logit_bias, Some(vec![(7, -10.0), (42, 1.5)]));
    assert_eq!(got.stop_token_ids, vec![151645, 151643]);
    assert_eq!(got.use_self_spec, Some(false));

    // 2. Out-of-range logit_bias token_id >= vocab_size rejected with HTTP 400 invalid_sampling even when stream=true.
    let bad_vocab_body = json!({
        "prompt": "hello",
        "stream": true,
        "logit_bias": {"1000": 1.0}
    })
    .to_string();
    let bad_resp = send_raw(
        addr,
        &format!(
            "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            bad_vocab_body.len(),
            bad_vocab_body
        ),
    );
    assert!(bad_resp.starts_with("HTTP/1.1 400"), "bad_resp={}", bad_resp);
    assert!(bad_resp.contains("invalid_sampling"), "bad_resp={}", bad_resp);

    // 3. Out-of-range frequency_penalty rejected with HTTP 400 invalid_sampling.
    let bad_freq_body = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "frequency_penalty": 2.5
    })
    .to_string();
    let bad_freq_resp = send_raw(
        addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            bad_freq_body.len(),
            bad_freq_body
        ),
    );
    assert!(bad_freq_resp.starts_with("HTTP/1.1 400"), "bad_freq_resp={}", bad_freq_resp);
    assert!(bad_freq_resp.contains("invalid_sampling"), "bad_freq_resp={}", bad_freq_resp);

    shutdown.store(true, Ordering::Release);
    handle.join().unwrap();
}

#[test]
fn runtime_config_endpoints_validate_persist_require_auth_and_invalidate_graphs() {
    use crate::cli::serve::preferences_and_vram::PersistedDiskCachePrefs;

    struct RuntimeConfigMockEngine {
        prefs_path: std::path::PathBuf,
        prefs: PersistedDiskCachePrefs,
        auto_compute_units: u32,
        gpu_name: String,
        override_cus: Option<u32>,
        graph_invalidations: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl ServeEngine for RuntimeConfigMockEngine {
        fn list_models_rich(&self) -> Vec<Value> { vec![] }
        fn list_models_openai(&self) -> Vec<Value> { vec![] }
        fn status_snapshot(&self) -> EngineStatusSnapshot {
            EngineStatusSnapshot {
                loaded: true,
                model_id: Some("mock-cu".to_string()),
                max_seq_len: 128,
                runtime_config: self.runtime_config_snapshot(),
                ..Default::default()
            }
        }
        fn runtime_config_snapshot(&self) -> RuntimeConfigSnapshot {
            RuntimeConfigSnapshot {
                compute_units_override: self.override_cus,
                effective_compute_units: self.override_cus.unwrap_or(self.auto_compute_units),
                auto_compute_units: self.auto_compute_units,
                gpu_name: self.gpu_name.clone(),
            }
        }
        fn update_runtime_config(
            &mut self,
            req: &UpdateRuntimeConfigRequest,
        ) -> Result<RuntimeConfigSnapshot, String> {
            let parsed = req.parse_compute_units()?;
            self.prefs.compute_units = parsed;
            self.prefs.save_to(&self.prefs_path)?;
            self.override_cus = parsed;
            self.graph_invalidations.fetch_add(1, Ordering::AcqRel);
            Ok(self.runtime_config_snapshot())
        }
        fn render_chat_prompt(
            &self,
            _messages: &[NormalizedMessage],
            _tools: Option<&Value>,
            _enable_thinking: bool,
            _reasoning_effort: Option<&str>,
        ) -> Result<String, String> {
            Ok(String::new())
        }
        fn encode(&self, _text: &str) -> Result<Vec<u32>, String> { Ok(vec![1]) }
        fn generate_stream(
            &mut self,
            _prompt_ids: &[u32],
            _params: &GenerationParams,
            _cancel: &AtomicBool,
            _on_text: &mut dyn FnMut(&str) -> bool,
        ) -> Result<GenerationStats, String> {
            Ok(GenerationStats::default())
        }
        fn load_model(&mut self, _req: &LoadModelRequest) -> Result<EngineStatusSnapshot, String> {
            Ok(self.status_snapshot())
        }
        fn unload_model(&mut self) -> EngineStatusSnapshot { self.status_snapshot() }
    }

    let tmp_prefs = std::env::temp_dir().join(format!(
        "bitlock_runtime_cfg_test_{}_{}.json",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let invalidations = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let engine = RuntimeConfigMockEngine {
        prefs_path: tmp_prefs.clone(),
        prefs: PersistedDiskCachePrefs::default(),
        auto_compute_units: 64,
        gpu_name: "AMD Radeon RX 9070 XT".to_string(),
        override_cus: None,
        graph_invalidations: Arc::clone(&invalidations),
    };
    let state = ServeState::new(
        Box::new(engine),
        Some("topsecret".to_string()),
        ServerVersions::default(),
        "<html></html>",
    );
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let sd_cl = Arc::clone(&shutdown);
    let st_cl = Arc::clone(&state);
    let handle = thread::spawn(move || run_http_server(listener, st_cl, sd_cl, 4).unwrap());

    // 1. Auth enforcement: unauthenticated GET & POST must return 401.
    let unauth_get = send_raw(addr, "GET /api/runtime-config HTTP/1.1\r\nHost: x\r\n\r\n");
    assert!(unauth_get.starts_with("HTTP/1.1 401"), "unauth_get={}", unauth_get);
    let unauth_post_body = r#"{"compute_units":84}"#;
    let unauth_post = send_raw(
        addr,
        &format!(
            "POST /api/runtime-config HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            unauth_post_body.len(),
            unauth_post_body
        ),
    );
    assert!(unauth_post.starts_with("HTTP/1.1 401"), "unauth_post={}", unauth_post);

    // 2. Authenticated GET returns auto defaults and /api/status embeds runtime_config.
    let auth_get = send_raw(
        addr,
        "GET /api/runtime-config HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer topsecret\r\n\r\n",
    );
    assert!(auth_get.starts_with("HTTP/1.1 200 OK"), "auth_get={}", auth_get);
    assert!(auth_get.contains("\"effective_compute_units\":64"), "auth_get={}", auth_get);
    assert!(auth_get.contains("\"compute_units_override\":null"), "auth_get={}", auth_get);
    let status_resp = send_raw(
        addr,
        "GET /api/status HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer topsecret\r\n\r\n",
    );
    assert!(status_resp.starts_with("HTTP/1.1 200 OK"), "status_resp={}", status_resp);
    assert!(status_resp.contains("\"runtime_config\""), "status_resp={}", status_resp);

    // 3. Valid custom N updates live, persists to disk, refreshes status cache, and invalidates decode graphs.
    let custom_body = r#"{"compute_units":84}"#;
    let custom_resp = send_raw(
        addr,
        &format!(
            "POST /api/runtime-config HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer topsecret\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            custom_body.len(),
            custom_body
        ),
    );
    assert!(custom_resp.starts_with("HTTP/1.1 200 OK"), "custom_resp={}", custom_resp);
    assert!(custom_resp.contains("\"compute_units_override\":84"), "custom_resp={}", custom_resp);
    assert!(custom_resp.contains("\"effective_compute_units\":84"), "custom_resp={}", custom_resp);
    assert_eq!(invalidations.load(Ordering::Acquire), 1);
    let persisted = PersistedDiskCachePrefs::load_from(&tmp_prefs);
    assert_eq!(persisted.compute_units, Some(84));

    // 4. Reset to auto via `"auto"` and `0` both succeed and persist `None`.
    for reset_body in [r#"{"compute_units":"auto"}"#, r#"{"compute_units":0}"#] {
        let reset_resp = send_raw(
            addr,
            &format!(
                "POST /api/runtime-config HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer topsecret\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                reset_body.len(),
                reset_body
            ),
        );
        assert!(reset_resp.starts_with("HTTP/1.1 200 OK"), "reset_resp={}", reset_resp);
        assert!(reset_resp.contains("\"compute_units_override\":null"), "reset_resp={}", reset_resp);
        assert!(reset_resp.contains("\"effective_compute_units\":64"), "reset_resp={}", reset_resp);
    }
    assert_eq!(invalidations.load(Ordering::Acquire), 3);
    assert_eq!(PersistedDiskCachePrefs::load_from(&tmp_prefs).compute_units, None);

    // 5. Invalid values (out-of-range 99999, negative -1, float 64.5, non-numeric) return HTTP 400.
    for bad_body in [
        r#"{"compute_units":99999}"#,
        r#"{"compute_units":-1}"#,
        r#"{"compute_units":64.5}"#,
        r#"{"compute_units":"invalid"}"#,
    ] {
        let bad_resp = send_raw(
            addr,
            &format!(
                "POST /api/runtime-config HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer topsecret\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                bad_body.len(),
                bad_body
            ),
        );
        assert!(bad_resp.starts_with("HTTP/1.1 400"), "bad_body={} bad_resp={}", bad_body, bad_resp);
        assert!(bad_resp.contains("invalid_runtime_config"), "bad_resp={}", bad_resp);
    }
    assert_eq!(invalidations.load(Ordering::Acquire), 3);

    let _ = std::fs::remove_file(&tmp_prefs);
    shutdown.store(true, Ordering::Release);
    handle.join().unwrap();
}

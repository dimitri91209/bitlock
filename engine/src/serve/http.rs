// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Minimal offline HTTP/1.1 + SSE server built strictly on `std::net::TcpListener`.
//!
//! Avoids async/HTTP crate dependencies so normal `bitlock` builds stay `100% --offline`
//! and portable across Linux, Windows, macOS, and Android Termux. Supports bounded
//! concurrent handler threads, `Content-Length` and chunked request bodies, CORS
//! headers, optional constant-time Bearer server password validation, graceful stop signaling
//! via a shared `AtomicBool`, live listener rebind (LAN toggle without unloading models), and
//! streaming Server-Sent Events (`text/event-stream`).
//!
//! Used by: `crate::serve::openai_api`, `crate::cli::serve`.
//! Calls: `std::net`, `std::io`, `std::sync`, `std::thread`, `serde_json`.

use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::Duration;

/// Default maximum request body size accepted by the server (64 MiB).
pub const MAX_REQUEST_BODY_BYTES: usize = 64 * 1024 * 1024;
/// Default maximum HTTP request line + header section size (64 KiB).
pub const MAX_HEADER_LINE_BYTES: usize = 64 * 1024;
/// Default maximum number of header lines per request.
pub const MAX_HEADER_COUNT: usize = 256;
/// Default maximum simultaneous client handler threads.
pub const DEFAULT_MAX_CONNECTIONS: usize = 64;

/// Parsed HTTP/1.1 request received from a client socket.
#[derive(Debug, Clone)]
pub struct HttpRequest {
    /// Uppercase HTTP method (e.g. `"GET"`, `"POST"`, `"OPTIONS"`).
    pub method: String,
    /// Path component without query string (e.g. `"/v1/chat/completions"`).
    pub path: String,
    /// Optional raw query string (without leading `'?'`).
    pub query: Option<String>,
    /// Request headers normalized to ASCII lowercase keys.
    pub headers: HashMap<String, String>,
    /// Raw decoded request body bytes.
    pub body: Vec<u8>,
}

impl HttpRequest {
    /// Return a header value by case-insensitive ASCII name.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .get(&name.to_ascii_lowercase())
            .map(String::as_str)
    }

    /// Return `true` if the client explicitly asked to close the connection.
    pub fn wants_close(&self) -> bool {
        self.header("connection")
            .map(|v| v.to_ascii_lowercase().contains("close"))
            .unwrap_or(false)
    }

    /// Decode the request body as JSON, returning a descriptive error on failure.
    pub fn json_body(&self) -> Result<Value, String> {
        serde_json::from_slice(&self.body).map_err(|e| format!("invalid JSON body: {}", e))
    }

    /// Extract the Bearer token from `Authorization`, if present.
    pub fn bearer_token(&self) -> Option<&str> {
        let auth = self.header("authorization")?.trim();
        let (scheme, token) = auth.split_once(' ')?;
        if scheme.eq_ignore_ascii_case("bearer") {
            Some(token.trim())
        } else {
            None
        }
    }
}

/// Complete buffered HTTP/1.1 response with automatic CORS headers.
#[derive(Debug, Clone)]
pub struct HttpResponse {
    pub status: u16,
    pub reason: &'static str,
    pub content_type: &'static str,
    pub extra_headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    /// Construct a buffered response with the given status code, content type, and bytes.
    pub fn new(status: u16, content_type: &'static str, body: impl Into<Vec<u8>>) -> Self {
        Self {
            status,
            reason: status_reason(status),
            content_type,
            extra_headers: Vec::new(),
            body: body.into(),
        }
    }

    /// Construct a `200 OK` UTF-8 HTML response.
    pub fn html(status: u16, html: &'static str) -> Self {
        Self::new(status, "text/html; charset=utf-8", html.as_bytes().to_vec())
    }

    /// Construct a JSON response from any `serde_json::Value`.
    pub fn json(status: u16, value: &Value) -> Self {
        let body = serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
        Self::new(status, "application/json; charset=utf-8", body)
    }

    /// Construct an OpenAI-format JSON error response.
    pub fn openai_error(status: u16, message: &str, err_type: &str, code: Option<&str>) -> Self {
        let payload = json!({
            "error": {
                "message": message,
                "type": err_type,
                "param": Value::Null,
                "code": code,
            }
        });
        Self::json(status, &payload)
    }

    /// Construct an empty `204 No Content` CORS preflight response.
    pub fn cors_preflight() -> Self {
        Self::new(204, "text/plain; charset=utf-8", Vec::new())
    }

    /// Append a custom response header.
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.extra_headers.push((name.into(), value.into()));
        self
    }

    /// Write the serialized HTTP/1.1 response to `writer` and flush.
    pub fn write_to(&self, writer: &mut impl Write) -> io::Result<()> {
        write!(
            writer,
            "HTTP/1.1 {} {}\r\n\
             Content-Type: {}\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\
             Access-Control-Allow-Origin: *\r\n\
             Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
             Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With\r\n",
            self.status,
            self.reason,
            self.content_type,
            self.body.len(),
        )?;
        for (k, v) in &self.extra_headers {
            write!(writer, "{}: {}\r\n", k, v)?;
        }
        writer.write_all(b"\r\n")?;
        if !self.body.is_empty() {
            writer.write_all(&self.body)?;
        }
        writer.flush()
    }
}

/// Map common HTTP status codes to their canonical HTTP/1.1 reason phrases.
pub fn status_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Unknown",
    }
}

/// Streaming Server-Sent Events (`text/event-stream`) writer wrapping a `TcpStream`.
pub struct SseWriter<'a> {
    stream: &'a mut TcpStream,
    headers_sent: bool,
}

impl<'a> SseWriter<'a> {
    /// Wrap `stream` for SSE streaming; headers are written on first `start()` or `send_*()`.
    pub fn new(stream: &'a mut TcpStream) -> Self {
        Self {
            stream,
            headers_sent: false,
        }
    }

    /// Emit the HTTP `200 OK` SSE headers if not already sent.
    pub fn start(&mut self) -> io::Result<()> {
        if self.headers_sent {
            return Ok(());
        }
        self.stream.write_all(
            b"HTTP/1.1 200 OK\r\n\
              Content-Type: text/event-stream; charset=utf-8\r\n\
              Cache-Control: no-cache, no-transform\r\n\
              Connection: close\r\n\
              X-Accel-Buffering: no\r\n\
              Access-Control-Allow-Origin: *\r\n\
              Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
              Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With\r\n\r\n",
        )?;
        self.stream.flush()?;
        self.headers_sent = true;
        Ok(())
    }

    /// Send a single `data: <line>\n\n` event (splitting embedded newlines safely).
    pub fn send_data(&mut self, payload: &str) -> io::Result<()> {
        self.start()?;
        for line in payload.split('\n') {
            self.stream.write_all(b"data: ")?;
            self.stream.write_all(line.as_bytes())?;
            self.stream.write_all(b"\n")?;
        }
        self.stream.write_all(b"\n")?;
        self.stream.flush()
    }

    /// Serialize a `serde_json::Value` and emit it as an SSE `data:` frame.
    pub fn send_json(&mut self, value: &Value) -> io::Result<()> {
        let encoded = serde_json::to_string(value)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        self.send_data(&encoded)
    }

    /// Send a named SSE event (`event: <name>\ndata: <payload>\n\n`).
    pub fn send_event(&mut self, event: &str, payload: &str) -> io::Result<()> {
        self.start()?;
        self.stream.write_all(b"event: ")?;
        self.stream.write_all(event.as_bytes())?;
        self.stream.write_all(b"\n")?;
        for line in payload.split('\n') {
            self.stream.write_all(b"data: ")?;
            self.stream.write_all(line.as_bytes())?;
            self.stream.write_all(b"\n")?;
        }
        self.stream.write_all(b"\n")?;
        self.stream.flush()
    }

    /// Emit the OpenAI terminal `data: [DONE]\n\n` frame.
    pub fn send_done(&mut self) -> io::Result<()> {
        self.send_data("[DONE]")
    }

    /// Emit a lightweight SSE comment (`: <text>\n\n`) used as a keep-alive heartbeat.
    pub fn send_comment(&mut self, text: &str) -> io::Result<()> {
        self.start()?;
        self.stream.write_all(b": ")?;
        self.stream.write_all(text.as_bytes())?;
        self.stream.write_all(b"\n\n")?;
        self.stream.flush()
    }
}

/// Outcome of attempting to read one HTTP/1.1 request from a buffered reader.
#[derive(Debug)]
pub enum ParseError {
    /// Clean EOF before any request line bytes arrived.
    Eof,
    /// Malformed HTTP syntax or missing required framing.
    BadRequest(String),
    /// Request body exceeded `MAX_REQUEST_BODY_BYTES`.
    PayloadTooLarge(String),
    /// Underlying socket I/O error.
    Io(io::Error),
}

/// Read a single line capped at `max_bytes` so malicious clients cannot OOM the server.
fn read_bounded_line(reader: &mut impl BufRead, max_bytes: usize) -> io::Result<Option<String>> {
    let mut buf = Vec::new();
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if buf.len() + take > max_bytes {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "HTTP header line exceeds limit",
                ));
            }
            buf.extend_from_slice(&available[..take]);
            reader.consume(take);
            break;
        }
        let len = available.len();
        if buf.len() + len > max_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "HTTP header line exceeds limit",
            ));
        }
        buf.extend_from_slice(available);
        reader.consume(len);
    }
    let line = String::from_utf8(buf)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF-8 HTTP header line"))?;
    Ok(Some(line))
}

/// Decode an HTTP/1.1 `Transfer-Encoding: chunked` body up to `max_body_bytes`.
fn read_chunked_body(reader: &mut impl BufRead, max_body_bytes: usize) -> Result<Vec<u8>, ParseError> {
    let mut body = Vec::new();
    loop {
        let size_line = read_bounded_line(reader, MAX_HEADER_LINE_BYTES)
            .map_err(ParseError::Io)?
            .ok_or_else(|| ParseError::BadRequest("unexpected EOF in chunk size".to_string()))?;
        let trimmed = size_line.trim_end_matches(&['\r', '\n'][..]);
        let hex = trimmed.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex, 16)
            .map_err(|_| ParseError::BadRequest(format!("invalid chunk size '{}'", hex)))?;
        if chunk_len == 0 {
            // Drain optional trailer headers until blank line.
            loop {
                let trailer = read_bounded_line(reader, MAX_HEADER_LINE_BYTES)
                    .map_err(ParseError::Io)?
                    .unwrap_or_default();
                if trailer == "\r\n" || trailer == "\n" || trailer.is_empty() {
                    break;
                }
            }
            break;
        }
        if body.len().saturating_add(chunk_len) > max_body_bytes {
            return Err(ParseError::PayloadTooLarge(format!(
                "chunked body exceeds {} bytes",
                max_body_bytes
            )));
        }
        let start = body.len();
        body.resize(start + chunk_len, 0);
        reader.read_exact(&mut body[start..]).map_err(ParseError::Io)?;
        let crlf = read_bounded_line(reader, 16).map_err(ParseError::Io)?;
        if crlf.as_deref() != Some("\r\n") && crlf.as_deref() != Some("\n") {
            return Err(ParseError::BadRequest("missing CRLF after chunk".to_string()));
        }
    }
    Ok(body)
}

/// Parse one HTTP/1.1 request from `reader` with bounded headers and body size.
pub fn read_http_request(
    reader: &mut impl BufRead,
    max_body_bytes: usize,
) -> Result<HttpRequest, ParseError> {
    let request_line = match read_bounded_line(reader, MAX_HEADER_LINE_BYTES).map_err(ParseError::Io)? {
        Some(l) => l,
        None => return Err(ParseError::Eof),
    };
    let trimmed = request_line.trim_end_matches(&['\r', '\n'][..]);
    if trimmed.is_empty() {
        return Err(ParseError::BadRequest("empty request line".to_string()));
    }
    let mut parts = trimmed.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| ParseError::BadRequest("missing HTTP method".to_string()))?
        .to_ascii_uppercase();
    let raw_target = parts
        .next()
        .ok_or_else(|| ParseError::BadRequest("missing HTTP request target".to_string()))?;
    let _version = parts
        .next()
        .ok_or_else(|| ParseError::BadRequest("missing HTTP version".to_string()))?;

    let (path, query) = match raw_target.split_once('?') {
        Some((p, q)) => (p.to_string(), Some(q.to_string())),
        None => (raw_target.to_string(), None),
    };

    let mut headers = HashMap::new();
    for _ in 0..MAX_HEADER_COUNT {
        let line = read_bounded_line(reader, MAX_HEADER_LINE_BYTES)
            .map_err(ParseError::Io)?
            .ok_or_else(|| ParseError::BadRequest("unexpected EOF in headers".to_string()))?;
        let line_trim = line.trim_end_matches(&['\r', '\n'][..]);
        if line_trim.is_empty() {
            break;
        }
        let (k, v) = line_trim
            .split_once(':')
            .ok_or_else(|| ParseError::BadRequest(format!("malformed header '{}'", line_trim)))?;
        headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);

    let body = if is_chunked {
        read_chunked_body(reader, max_body_bytes)?
    } else if let Some(cl_raw) = headers.get("content-length") {
        let content_len = cl_raw
            .parse::<usize>()
            .map_err(|_| ParseError::BadRequest(format!("invalid Content-Length '{}'", cl_raw)))?;
        if content_len > max_body_bytes {
            return Err(ParseError::PayloadTooLarge(format!(
                "Content-Length {} exceeds limit {}",
                content_len, max_body_bytes
            )));
        }
        let mut buf = vec![0u8; content_len];
        if content_len > 0 {
            reader.read_exact(&mut buf).map_err(ParseError::Io)?;
        }
        buf
    } else {
        Vec::new()
    };

    Ok(HttpRequest {
        method,
        path,
        query,
        headers,
        body,
    })
}

/// Constant-time equality comparison for optional server passwords.
pub fn constant_time_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let max_len = ab.len().max(bb.len());
    let mut diff = ab.len() ^ bb.len();
    for i in 0..max_len {
        let x = ab.get(i).copied().unwrap_or(0);
        let y = bb.get(i).copied().unwrap_or(0);
        diff |= (x ^ y) as usize;
    }
    diff == 0
}

/// Check optional Bearer server password authorization. Returns `true` if authorized.
pub fn check_password(req: &HttpRequest, expected: Option<&str>) -> bool {
    let Some(password) = expected.filter(|s| !s.is_empty()) else {
        return true;
    };
    match req.bearer_token() {
        Some(tok) => constant_time_eq(tok, password),
        None => false,
    }
}

/// Request sent to the HTTP accept loop to live-rebind the listening socket (e.g. `127.0.0.1` <-> `0.0.0.0`)
/// on the same port without dropping open client streams or unloading the active model.
pub struct ListenerRebindRequest {
    pub host: String,
    pub reply: mpsc::SyncSender<Result<SocketAddr, String>>,
}

/// Probe the OS routing table via an unconnected UDP socket (zero packets sent) to find the LAN IPv4 address.
pub fn detect_lan_ip() -> Option<String> {
    let socket = UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("192.0.2.1:80").ok()?;
    let addr = socket.local_addr().ok()?;
    if addr.ip().is_unspecified() || addr.ip().is_loopback() {
        None
    } else {
        Some(addr.ip().to_string())
    }
}

/// Run a bounded-concurrency HTTP/1.1 accept loop until `shutdown` becomes `true`.
///
/// The listener is placed in non-blocking mode with a short poll sleep so `Ctrl+C` or
/// test shutdown flags stop the loop promptly without blocking on a pending `accept()`.
pub fn serve_listener<F>(
    listener: TcpListener,
    shutdown: Arc<AtomicBool>,
    max_connections: usize,
    handler: F,
) -> io::Result<()>
where
    F: Fn(HttpRequest, TcpStream) + Send + Sync + 'static,
{
    serve_listener_rebindable(listener, shutdown, None, max_connections, handler)
}

/// Bind `addr` with brief retries for transient `AddrInUse` right after dropping the previous socket.
fn bind_listener_with_retry(addr: &str) -> io::Result<TcpListener> {
    let mut last_err = None;
    for attempt in 0..8 {
        match TcpListener::bind(addr) {
            Ok(l) => return Ok(l),
            Err(e) if e.kind() == io::ErrorKind::AddrInUse && attempt < 7 => {
                last_err = Some(e);
                thread::sleep(Duration::from_millis(20));
            }
            Err(e) => return Err(e),
        }
    }
    Err(last_err.unwrap_or_else(|| io::Error::new(io::ErrorKind::AddrInUse, "address in use")))
}

/// Run a bounded-concurrency HTTP/1.1 accept loop that also honors live [`ListenerRebindRequest`]
/// messages so LAN binding (`127.0.0.1` <-> `0.0.0.0`) can be toggled without unloading models.
pub fn serve_listener_rebindable<F>(
    listener: TcpListener,
    shutdown: Arc<AtomicBool>,
    rebind_rx: Option<mpsc::Receiver<ListenerRebindRequest>>,
    max_connections: usize,
    handler: F,
) -> io::Result<()>
where
    F: Fn(HttpRequest, TcpStream) + Send + Sync + 'static,
{
    listener.set_nonblocking(true)?;
    let mut active_listener = Some(listener);
    let handler = Arc::new(handler);
    let active = Arc::new(AtomicUsize::new(0));
    let cap = max_connections.max(1);

    while !shutdown.load(Ordering::Acquire) {
        if let Some(ref rx) = rebind_rx {
            while let Ok(req) = rx.try_recv() {
                let current_addr = match active_listener.as_ref().and_then(|l| l.local_addr().ok())
                {
                    Some(addr) => addr,
                    None => {
                        let _ = req.reply.send(Err("listener is not active".to_string()));
                        continue;
                    }
                };
                if current_addr.ip().to_string() == req.host {
                    let _ = req.reply.send(Ok(current_addr));
                    continue;
                }
                let target_addr = format!("{}:{}", req.host, current_addr.port());
                // Drop old socket first so OS allows binding the same port on the new interface.
                // Already-accepted client TcpStreams stay open and finish writing their responses.
                drop(active_listener.take());
                match bind_listener_with_retry(&target_addr) {
                    Ok(new_listener) => {
                        if let Err(e) = new_listener.set_nonblocking(true) {
                            drop(new_listener);
                            if let Ok(old_listener) =
                                bind_listener_with_retry(&current_addr.to_string())
                            {
                                let _ = old_listener.set_nonblocking(true);
                                active_listener = Some(old_listener);
                            }
                            let _ = req.reply.send(Err(format!(
                                "failed to set non-blocking on {}: {}",
                                target_addr, e
                            )));
                            continue;
                        }
                        let bound = new_listener.local_addr().unwrap_or(current_addr);
                        active_listener = Some(new_listener);
                        eprintln!("[bitlock serve] Rebound listener to http://{}", bound);
                        let _ = req.reply.send(Ok(bound));
                    }
                    Err(bind_err) => {
                        let old_str = current_addr.to_string();
                        if let Ok(old_listener) = bind_listener_with_retry(&old_str) {
                            let _ = old_listener.set_nonblocking(true);
                            active_listener = Some(old_listener);
                        }
                        let _ = req.reply.send(Err(format!(
                            "failed to bind {}: {}",
                            target_addr, bind_err
                        )));
                    }
                }
            }
        }

        let Some(ref listener) = active_listener else {
            thread::sleep(Duration::from_millis(25));
            continue;
        };

        match listener.accept() {
            Ok((stream, _peer)) => {
                if let Err(e) = stream.set_nonblocking(false) {
                    let _ = e;
                    continue;
                }
                let _ = stream.set_nodelay(true);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));

                let prev = active.fetch_add(1, Ordering::AcqRel);
                if prev >= cap {
                    active.fetch_sub(1, Ordering::AcqRel);
                    let mut s = stream;
                    let resp = HttpResponse::openai_error(
                        503,
                        "server connection limit reached; retry shortly",
                        "server_error",
                        Some("overloaded"),
                    );
                    let _ = resp.write_to(&mut s);
                    continue;
                }

                let handler_cl = Arc::clone(&handler);
                let active_cl = Arc::clone(&active);
                let spawned = thread::Builder::new()
                    .name("bitlock-http".to_string())
                    .spawn(move || {
                        struct ActiveGuard(Arc<AtomicUsize>);
                        impl Drop for ActiveGuard {
                            fn drop(&mut self) {
                                self.0.fetch_sub(1, Ordering::AcqRel);
                            }
                        }
                        let _guard = ActiveGuard(active_cl);
                        let mut reader = match stream.try_clone() {
                            Ok(cloned) => BufReader::new(cloned),
                            Err(_) => return,
                        };
                        match read_http_request(&mut reader, MAX_REQUEST_BODY_BYTES) {
                            Ok(req) => handler_cl(req, stream),
                            Err(ParseError::Eof) => {}
                            Err(ParseError::BadRequest(msg)) => {
                                let mut s = stream;
                                let _ = HttpResponse::openai_error(
                                    400,
                                    &msg,
                                    "invalid_request_error",
                                    Some("bad_request"),
                                )
                                .write_to(&mut s);
                            }
                            Err(ParseError::PayloadTooLarge(msg)) => {
                                let mut s = stream;
                                let _ = HttpResponse::openai_error(
                                    413,
                                    &msg,
                                    "invalid_request_error",
                                    Some("payload_too_large"),
                                )
                                .write_to(&mut s);
                            }
                            Err(ParseError::Io(_)) => {}
                        }
                    });
                if spawned.is_err() {
                    active.fetch_sub(1, Ordering::AcqRel);
                }
            }
            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(15));
            }
            Err(e) => {
                if shutdown.load(Ordering::Acquire) {
                    break;
                }
                eprintln!("[bitlock serve] accept error: {}", e);
                thread::sleep(Duration::from_millis(50));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn parses_content_length_request_with_query_and_bearer() {
        let raw = b"POST /v1/chat/completions?foo=bar HTTP/1.1\r\n\
Host: 127.0.0.1:8096\r\n\
Authorization: Bearer secret-123\r\n\
Content-Type: application/json\r\n\
Content-Length: 13\r\n\
\r\n\
{\"ok\": true}\n";
        let mut cursor = Cursor::new(&raw[..]);
        let req = read_http_request(&mut cursor, MAX_REQUEST_BODY_BYTES).unwrap();
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/v1/chat/completions");
        assert_eq!(req.query.as_deref(), Some("foo=bar"));
        assert_eq!(req.bearer_token(), Some("secret-123"));
        assert!(check_password(&req, Some("secret-123")));
        assert!(!check_password(&req, Some("wrong")));
        assert!(check_password(&req, None));
        assert_eq!(req.json_body().unwrap()["ok"], true);
    }

    #[test]
    fn parses_chunked_request_body() {
        let raw = b"POST /v1/completions HTTP/1.1\r\n\
Transfer-Encoding: chunked\r\n\
\r\n\
7\r\n\
{\"a\":1}\r\n\
0\r\n\
\r\n";
        let mut cursor = Cursor::new(&raw[..]);
        let req = read_http_request(&mut cursor, MAX_REQUEST_BODY_BYTES).unwrap();
        assert_eq!(req.body, b"{\"a\":1}");
    }

    #[test]
    fn rejects_oversized_content_length() {
        let raw = b"POST /v1/completions HTTP/1.1\r\nContent-Length: 100\r\n\r\n";
        let mut cursor = Cursor::new(&raw[..]);
        let err = read_http_request(&mut cursor, 32).unwrap_err();
        assert!(matches!(err, ParseError::PayloadTooLarge(_)));
    }
}

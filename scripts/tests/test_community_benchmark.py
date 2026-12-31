#!/usr/bin/env python3
"""
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors

scripts/tests/test_community_benchmark.py — Stdlib Unit Tests for Community Benchmark Runner.

What this module verifies:
  Exercises all 6 mandatory unit-test groups for `scripts/community_benchmark.py`
  using Python 3 standard library `unittest` only (zero third-party dependencies,
  zero external network calls, zero GPU calls):
    1. HuggingFace Hub API manifest parsing (`?blobs=true` + `/tree/main` fallback),
       strict top-level allowlist enforcement, sharded `index.json` requirement,
       `HF_TOKEN` non-leakage, and cross-host redirect `Authorization` stripping.
    2. Resumable HTTPS file downloads against a local `http.server` in `tempfile`
       (`206` resume + `Content-Range` total verification, `200` full restart,
       `416` recovery, atomic rename on exact byte match, refusal to rename on
       truncated size).
    3. Pure-integer and exact `Decimal` math and formatting helpers (zero float
       accumulators or tolerances).
    4. OS-agnostic binary discovery, version normalization, Termux-safe
       `LD_LIBRARY_PATH` stripping, `--compute-units` / `--max-memory` validation,
       `/dev/shm` skip conditions, `--work-dir` child isolation, and cleanup handlers.
    5. Subcommand contract regression tests for `quantize-model`, `verify`, and
       `generate --compare-native` non-zero exit handling with forbidden field stripping.
    6. Rule-#1 Markdown and JSON self-lint checks, including boundary-safe privacy
       validation for short usernames such as `USER="no"`.

Used by:
  - `python3 -m unittest discover -s scripts/tests -p 'test_community_benchmark.py' -v`

Calls:
  - `scripts/community_benchmark.py` and Python 3 standard library modules only.
"""

from __future__ import annotations

from collections import namedtuple
from decimal import Decimal
import http.server
import json
import os
from pathlib import Path
import socketserver
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.request

sys.dont_write_bytecode = True

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import community_benchmark  # noqa: E402


_DiskUsageTuple = namedtuple("DiskUsageTuple", ["total", "used", "free"])


class _ReusableTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    """Local threaded HTTP server bound to an ephemeral loopback port for unit tests."""

    allow_reuse_address = True
    daemon_threads = True


def _start_local_http_server(
    handler_class: type[http.server.BaseHTTPRequestHandler],
) -> tuple[_ReusableTCPServer, threading.Thread, str]:
    """Start a loopback HTTP server on an OS-assigned port and return its base URL."""
    server = _ReusableTCPServer(("127.0.0.1", 0), handler_class)
    server_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server_port}"


def _stop_local_http_server(
    server: _ReusableTCPServer,
    thread: threading.Thread,
) -> None:
    """Shut down and close a loopback HTTP test server cleanly."""
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _build_sample_json_report(verify_eager: bool = False) -> dict[str, object]:
    """Build a valid pure-integer schema_version=1 report fixture for lint tests."""
    environment_info = {
        "bitlock_version": "bitlock 0.6.10",
        "os_name": "Linux",
        "os_release": "6.12.0",
        "machine_arch": "x86_64",
        "python_version": "3.14.0",
        "host_ram_total_bytes": 34_359_738_368,
        "gpu_device_name": "Test Vulkan GPU",
        "vulkan_api_version": "1.3.296",
        "vulkan_driver_name": "radv",
        "vulkan_driver_version": "25.0.0",
        "configured_compute_units": "64",
        "estimated_compute_units": 64,
        "subgroup_size": 32,
        "coop_int8_shape": "16x16x16",
        "gpu_verify_passed": True,
        "gpu_verify_elapsed_ms": 420,
        "gpu_verify_nvfp4_mismatches": 0,
        "gpu_verify_gptq_mismatches": 0,
        "gpu_verify_int8_nans": 0,
    }
    benchmark_config = {
        "preset": "quick",
        "gen_tokens": 256,
        "iters": 3,
        "max_seq_len": 1024,
        "verify_tokens_per_prompt": 192,
        "verify_eager": verify_eager,
        "max_memory": "12G",
    }
    results = [
        {
            "model_key": "tinyllama_1_1b_bf16",
            "display_name": "TinyLlama-1.1B (BF16)",
            "source_dtype": "bf16",
            "source_kind": "local_models_dir",
            "orig_bytes": 2_200_119_864,
            "quant_bytes": 1_595_086_901,
            "shrink_basis_points": 2750,
            "shrink_pct_display": "-27.50%",
            "weight_vram_bytes": 1_600_000_000,
            "quantize_elapsed_ms": 13_860,
            "quantize_elapsed_display": "13.86 s",
            "verify_outcome_lossless_match": True,
            "verify_aligned_256_ok": True,
            "verify_strict_shrink_ok": True,
            "verify_status": "PASS",
            "tok_per_sec_x100": 19_849,
            "tok_per_sec_display": "198.49",
            "gen_tokens": 256,
            "timed_iters": 3,
            "supports_mode_a_speculative": True,
            "use_speculative_burst": True,
            "decode_mode": "spec",
            "telemetry_clean": True,
            "exactness_flips": 0,
            "exactness_compared_tokens": 1152 if verify_eager else 576,
            "exactness_first_diff": None,
            "exactness_prompt_source": "tokenizer_prompts",
            "exactness_status": "PASS",
            "exactness_notes": [],
        }
    ]
    return community_benchmark.build_json_report(environment_info, benchmark_config, results)


# =============================================================================
# Group 1: HuggingFace Hub API Manifest Parser & Cross-Host Redirect Security
# =============================================================================


class TestHuggingFaceManifestAndRedirects(unittest.TestCase):
    """Tests for manifest discovery, strict allowlisting, auth handling, and redirects."""

    def test_fetch_manifest_uses_blobs_and_falls_back_to_tree_when_sizes_missing(
        self,
    ) -> None:
        recorded_requests: list[tuple[str, str | None]] = []

        class _MockHubHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                recorded_requests.append((self.path, self.headers.get("Authorization")))
                if self.path == "/api/models/org/repo?blobs=true":
                    payload = {
                        "siblings": [
                            {"rfilename": "config.json", "size": 512},
                            {"rfilename": "tokenizer.json"},
                            {"rfilename": "model.safetensors"},
                        ]
                    }
                    body = json.dumps(payload).encode("utf-8")
                elif self.path == "/api/models/org/repo/tree/main":
                    payload = [
                        {"type": "file", "path": "config.json", "size": 512},
                        {"type": "file", "path": "tokenizer.json", "size": 2048},
                        {
                            "type": "file",
                            "path": "model.safetensors",
                            "lfs": {"size": 65536},
                        },
                        {"type": "directory", "path": "onnx"},
                    ]
                    body = json.dumps(payload).encode("utf-8")
                else:
                    self.send_response(404)
                    self.end_headers()
                    return

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return

        server, thread, base_url = _start_local_http_server(_MockHubHandler)
        try:
            manifest = community_benchmark.fetch_hf_model_manifest(
                repo_id="org/repo",
                hf_token="hf_secret_token_value",
                api_base_url=base_url,
            )
        finally:
            _stop_local_http_server(server, thread)

        self.assertEqual(
            [item[0] for item in recorded_requests],
            [
                "/api/models/org/repo?blobs=true",
                "/api/models/org/repo/tree/main",
            ],
        )
        self.assertEqual(
            [item[1] for item in recorded_requests],
            [
                "Bearer hf_secret_token_value",
                "Bearer hf_secret_token_value",
            ],
        )
        manifest_map = {entry["rfilename"]: entry["size"] for entry in manifest}
        self.assertEqual(manifest_map["config.json"], 512)
        self.assertEqual(manifest_map["tokenizer.json"], 2048)
        self.assertEqual(manifest_map["model.safetensors"], 65536)

    def test_fetch_manifest_http_error_does_not_leak_hf_token(self) -> None:
        secret_token = "hf_super_secret_token_987654"

        class _ErrorHubHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(401)
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:
                return

        server, thread, base_url = _start_local_http_server(_ErrorHubHandler)
        try:
            with self.assertRaises(RuntimeError) as error_context:
                community_benchmark.fetch_hf_model_manifest(
                    repo_id="org/private-repo",
                    hf_token=secret_token,
                    api_base_url=base_url,
                )
        finally:
            _stop_local_http_server(server, thread)

        self.assertNotIn(secret_token, str(error_context.exception))

    def test_select_downloadable_files_enforces_strict_top_level_allowlist(
        self,
    ) -> None:
        raw_manifest = [
            {"rfilename": "", "size": 10},
            {"rfilename": ".", "size": 10},
            {"rfilename": "..", "size": 10},
            {"rfilename": "onnx/model.safetensors", "size": 100},
            {"rfilename": "nested\\config.json", "size": 100},
            {"rfilename": "../escape.safetensors", "size": 100},
            {"rfilename": "pytorch_model.bin", "size": 1000},
            {"rfilename": "weights.pt", "size": 1000},
            {"rfilename": "model.onnx", "size": 1000},
            {"rfilename": "README.md", "size": 250},
            {"rfilename": "config.json", "size": 512},
            {"rfilename": "tokenizer.json", "size": 1024},
            {"rfilename": "tokenizer_config.json", "size": 256},
            {"rfilename": "quantize_config.json", "size": 128},
            {"rfilename": "chat_template.jinja", "size": 64},
            {"rfilename": "model.safetensors", "size": 4096},
        ]
        selected = community_benchmark.select_downloadable_files(
            raw_manifest, expected_safetensors_bytes=4096
        )
        selected_names = [entry["rfilename"] for entry in selected]
        self.assertEqual(
            selected_names,
            [
                "chat_template.jinja",
                "config.json",
                "model.safetensors",
                "quantize_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
            ],
        )

    def test_select_downloadable_files_requires_index_json_for_sharded_weights(
        self,
    ) -> None:
        sharded_missing_index = [
            {"rfilename": "config.json", "size": 512},
            {"rfilename": "tokenizer.json", "size": 1024},
            {"rfilename": "model-00001-of-00002.safetensors", "size": 2048},
            {"rfilename": "model-00002-of-00002.safetensors", "size": 2048},
        ]
        with self.assertRaises(ValueError) as error_context:
            community_benchmark.select_downloadable_files(sharded_missing_index)
        self.assertIn("model.safetensors.index.json", str(error_context.exception))

        sharded_with_index = sharded_missing_index + [
            {"rfilename": "model.safetensors.index.json", "size": 512}
        ]
        selected = community_benchmark.select_downloadable_files(
            sharded_with_index, expected_safetensors_bytes=4096
        )
        self.assertIn(
            "model.safetensors.index.json",
            [entry["rfilename"] for entry in selected],
        )

    def test_cross_host_redirect_strips_authorization_and_keeps_range_and_user_agent(
        self,
    ) -> None:
        cdn_received_headers: dict[str, str | None] = {}
        payload_bytes = b"0123456789ABCDEF"

        class _CdnTargetHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                cdn_received_headers["Authorization"] = self.headers.get("Authorization")
                cdn_received_headers["Range"] = self.headers.get("Range")
                cdn_received_headers["User-Agent"] = self.headers.get("User-Agent")
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload_bytes)))
                self.end_headers()
                self.wfile.write(payload_bytes)

            def log_message(self, format: str, *args: object) -> None:
                return

        cdn_server, cdn_thread, cdn_base_url = _start_local_http_server(
            _CdnTargetHandler
        )
        cdn_target_url = f"{cdn_base_url}/signed/blob.safetensors"

        class _HubRedirectHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(302)
                self.send_header("Location", cdn_target_url)
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:
                return

        hub_server, hub_thread, hub_base_url = _start_local_http_server(
            _HubRedirectHandler
        )
        try:
            opener = community_benchmark._build_hf_url_opener()
            request = urllib.request.Request(
                f"{hub_base_url}/org/repo/resolve/main/model.safetensors",
                headers={
                    "Authorization": "Bearer hf_cross_host_secret_token",
                    "Range": "bytes=4-",
                    "User-Agent": community_benchmark.DOWNLOAD_USER_AGENT,
                },
                method="GET",
            )
            with opener.open(request, timeout=10) as response:
                body = response.read()
        finally:
            _stop_local_http_server(hub_server, hub_thread)
            _stop_local_http_server(cdn_server, cdn_thread)

        self.assertEqual(body, payload_bytes)
        self.assertIsNone(cdn_received_headers["Authorization"])
        self.assertEqual(cdn_received_headers["Range"], "bytes=4-")
        self.assertEqual(cdn_received_headers["User-Agent"], community_benchmark.DOWNLOAD_USER_AGENT)

    def test_redirect_handler_keeps_authorization_on_same_host(self) -> None:
        handler = community_benchmark.StripAuthOnCrossHostRedirect()
        original_request = urllib.request.Request(
            "https://huggingface.co/org/repo/resolve/main/model.safetensors",
            headers={
                "Authorization": "Bearer hf_same_host_secret",
                "Range": "bytes=16-",
                "User-Agent": community_benchmark.DOWNLOAD_USER_AGENT,
            },
        )
        same_host_redirect = handler.redirect_request(
            original_request,
            fp=None,
            code=302,
            msg="Found",
            headers={},
            newurl="https://huggingface.co/org/repo/resolve/rev2/model.safetensors",
        )
        self.assertIsNotNone(same_host_redirect)
        assert same_host_redirect is not None
        redirect_headers_lower = {
            header_name.lower(): header_value
            for header_name, header_value in same_host_redirect.header_items()
        }
        self.assertEqual(
            redirect_headers_lower.get("authorization"),
            "Bearer hf_same_host_secret",
        )
        self.assertEqual(redirect_headers_lower.get("range"), "bytes=16-")
        self.assertEqual(
            redirect_headers_lower.get("user-agent"), community_benchmark.DOWNLOAD_USER_AGENT
        )


# =============================================================================
# Group 2: Resumable Downloader Against Local http.server
# =============================================================================


class TestResumableDownloader(unittest.TestCase):
    """Tests for 206 resume, Content-Range verification, 200 restart, 416, and atomic rename."""

    def test_download_206_resume_and_atomic_rename_on_exact_match(self) -> None:
        full_payload = b"BITLOCK_WEIGHT_PAYLOAD_" * 64
        prefix_len = 128
        seen_range_headers: list[str | None] = []

        class _RangeResumeHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                range_header = self.headers.get("Range")
                seen_range_headers.append(range_header)
                if range_header == f"bytes={prefix_len}-":
                    remaining = full_payload[prefix_len:]
                    self.send_response(206)
                    self.send_header(
                        "Content-Range",
                        f"bytes {prefix_len}-{len(full_payload) - 1}/{len(full_payload)}",
                    )
                    self.send_header("Content-Length", str(len(remaining)))
                    self.end_headers()
                    self.wfile.write(remaining)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(full_payload)))
                self.end_headers()
                self.wfile.write(full_payload)

            def log_message(self, format: str, *args: object) -> None:
                return

        server, thread, base_url = _start_local_http_server(_RangeResumeHandler)
        try:
            with tempfile.TemporaryDirectory() as temp_dir_str:
                dest_path = Path(temp_dir_str) / "model.safetensors"
                part_path = Path(temp_dir_str) / "model.safetensors.part"
                part_path.write_bytes(full_payload[:prefix_len])

                downloaded_bytes = community_benchmark.download_file_resumable(
                    url=f"{base_url}/model.safetensors",
                    dest_path=dest_path,
                    expected_size=len(full_payload),
                    chunk_bytes=256,
                    retry_delays_seconds=(0, 0, 0),
                )

                self.assertEqual(downloaded_bytes, len(full_payload))
                self.assertEqual(seen_range_headers, [f"bytes={prefix_len}-"])
                self.assertTrue(dest_path.is_file())
                self.assertFalse(part_path.exists())
                self.assertEqual(dest_path.read_bytes(), full_payload)
        finally:
            _stop_local_http_server(server, thread)

    def test_download_206_content_range_total_mismatch_restarts_cleanly(self) -> None:
        full_payload = b"CLEAN_RESTART_BYTES_" * 32
        request_count = {"calls": 0}

        class _MismatchRangeHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                request_count["calls"] += 1
                if request_count["calls"] == 1:
                    self.send_response(206)
                    self.send_header(
                        "Content-Range",
                        f"bytes 64-{len(full_payload) - 1}/{len(full_payload) + 999}",
                    )
                    self.send_header("Content-Length", str(len(full_payload) - 64))
                    self.end_headers()
                    self.wfile.write(full_payload[64:])
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(full_payload)))
                self.end_headers()
                self.wfile.write(full_payload)

            def log_message(self, format: str, *args: object) -> None:
                return

        server, thread, base_url = _start_local_http_server(_MismatchRangeHandler)
        try:
            with tempfile.TemporaryDirectory() as temp_dir_str:
                dest_path = Path(temp_dir_str) / "model.safetensors"
                part_path = Path(temp_dir_str) / "model.safetensors.part"
                part_path.write_bytes(b"STALE_PREFIX" + b"X" * 52)

                downloaded_bytes = community_benchmark.download_file_resumable(
                    url=f"{base_url}/model.safetensors",
                    dest_path=dest_path,
                    expected_size=len(full_payload),
                    chunk_bytes=256,
                    retry_delays_seconds=(0, 0, 0),
                )

                self.assertEqual(downloaded_bytes, len(full_payload))
                self.assertEqual(request_count["calls"], 2)
                self.assertEqual(dest_path.read_bytes(), full_payload)
                self.assertFalse(part_path.exists())
        finally:
            _stop_local_http_server(server, thread)

    def test_download_200_response_overwrites_partial_file_from_zero(self) -> None:
        full_payload = b"FULL_200_OVERWRITE_CONTENT" * 16

        class _IgnoreRangeHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Length", str(len(full_payload)))
                self.end_headers()
                self.wfile.write(full_payload)

            def log_message(self, format: str, *args: object) -> None:
                return

        server, thread, base_url = _start_local_http_server(_IgnoreRangeHandler)
        try:
            with tempfile.TemporaryDirectory() as temp_dir_str:
                dest_path = Path(temp_dir_str) / "tokenizer.json"
                part_path = Path(temp_dir_str) / "tokenizer.json.part"
                part_path.write_bytes(b"OLD_CORRUPT_PREFIX")

                downloaded_bytes = community_benchmark.download_file_resumable(
                    url=f"{base_url}/tokenizer.json",
                    dest_path=dest_path,
                    expected_size=len(full_payload),
                    chunk_bytes=128,
                    retry_delays_seconds=(0, 0),
                )

                self.assertEqual(downloaded_bytes, len(full_payload))
                self.assertEqual(dest_path.read_bytes(), full_payload)
                self.assertFalse(part_path.exists())
        finally:
            _stop_local_http_server(server, thread)

    def test_download_416_recovers_by_clearing_part_and_restarting(self) -> None:
        full_payload = b"RECOVERED_AFTER_416_PAYLOAD" * 10
        request_ranges: list[str | None] = []

        class _Range416Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                range_header = self.headers.get("Range")
                request_ranges.append(range_header)
                if range_header is not None:
                    self.send_response(416)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(full_payload)))
                self.end_headers()
                self.wfile.write(full_payload)

            def log_message(self, format: str, *args: object) -> None:
                return

        server, thread, base_url = _start_local_http_server(_Range416Handler)
        try:
            with tempfile.TemporaryDirectory() as temp_dir_str:
                dest_path = Path(temp_dir_str) / "config.json"
                part_path = Path(temp_dir_str) / "config.json.part"
                part_path.write_bytes(b"0123456789")

                downloaded_bytes = community_benchmark.download_file_resumable(
                    url=f"{base_url}/config.json",
                    dest_path=dest_path,
                    expected_size=len(full_payload),
                    chunk_bytes=128,
                    retry_delays_seconds=(0, 0, 0),
                )

                self.assertEqual(downloaded_bytes, len(full_payload))
                self.assertEqual(request_ranges, ["bytes=10-", None])
                self.assertEqual(dest_path.read_bytes(), full_payload)
                self.assertFalse(part_path.exists())
        finally:
            _stop_local_http_server(server, thread)

    def test_download_refuses_atomic_rename_on_truncated_payload(self) -> None:
        truncated_payload = b"SHORT_BODY"

        class _TruncatedHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Length", str(len(truncated_payload)))
                self.end_headers()
                self.wfile.write(truncated_payload)

            def log_message(self, format: str, *args: object) -> None:
                return

        server, thread, base_url = _start_local_http_server(_TruncatedHandler)
        try:
            with tempfile.TemporaryDirectory() as temp_dir_str:
                dest_path = Path(temp_dir_str) / "model.safetensors"
                part_path = Path(temp_dir_str) / "model.safetensors.part"

                with self.assertRaises(RuntimeError) as error_context:
                    community_benchmark.download_file_resumable(
                        url=f"{base_url}/model.safetensors",
                        dest_path=dest_path,
                        expected_size=1024,
                        chunk_bytes=64,
                        retry_delays_seconds=(0,),
                    )

                self.assertIn("Incomplete download", str(error_context.exception))
                self.assertFalse(dest_path.exists())
                self.assertTrue(part_path.is_file())
        finally:
            _stop_local_http_server(server, thread)


# =============================================================================
# Group 3: Pure-Integer & Exact Decimal Math / Formatting Helpers
# =============================================================================


class TestPureIntegerAndDecimalMath(unittest.TestCase):
    """Tests for exact integer basis points, SI formatting, Decimal median, and no-float checks."""

    def test_compute_shrink_basis_points_positive_zero_negative_and_half_up(
        self,
    ) -> None:
        self.assertEqual(community_benchmark.compute_shrink_basis_points(10_000, 7_250), 2750)
        self.assertEqual(community_benchmark.compute_shrink_basis_points(10_000, 10_000), 0)
        self.assertEqual(community_benchmark.compute_shrink_basis_points(10_000, 10_125), -125)
        self.assertEqual(community_benchmark.compute_shrink_basis_points(0, 0), 0)
        self.assertEqual(community_benchmark.compute_shrink_basis_points(-100, 50), 0)
        # Exact half-up boundary: 1 / 20_000 = 0.5 bps -> rounds to 1 bps.
        self.assertEqual(community_benchmark.compute_shrink_basis_points(20_000, 19_999), 1)
        # Symmetric negative half-up boundary: -1 / 20_000 = -0.5 bps -> rounds to -1 bps.
        self.assertEqual(community_benchmark.compute_shrink_basis_points(20_000, 20_001), -1)
        # Below half-up threshold: 1 / 40_000 = 0.25 bps -> rounds to 0 bps.
        self.assertEqual(community_benchmark.compute_shrink_basis_points(40_000, 39_999), 0)

    def test_format_basis_points_saved(self) -> None:
        self.assertEqual(community_benchmark.format_basis_points_saved(2750), "-27.50%")
        self.assertEqual(community_benchmark.format_basis_points_saved(5), "-0.05%")
        self.assertEqual(community_benchmark.format_basis_points_saved(0), "0.00%")
        self.assertEqual(community_benchmark.format_basis_points_saved(-125), "+1.25%")

    def test_format_si_bytes_all_units_and_negative_guard(self) -> None:
        self.assertEqual(community_benchmark.format_si_bytes(2_200_119_864), "2.20 GB")
        self.assertEqual(community_benchmark.format_si_bytes(16_381_516_776), "16.38 GB")
        self.assertEqual(community_benchmark.format_si_bytes(911_373_632), "911 MB")
        self.assertEqual(community_benchmark.format_si_bytes(1_500_000), "2 MB")
        self.assertEqual(community_benchmark.format_si_bytes(1_500), "2 KB")
        self.assertEqual(community_benchmark.format_si_bytes(1_499), "1 KB")
        self.assertEqual(community_benchmark.format_si_bytes(999), "999 B")
        self.assertEqual(community_benchmark.format_si_bytes(0), "0 B")
        with self.assertRaises(ValueError):
            community_benchmark.format_si_bytes(-1)

    def test_format_scaled_x100_and_negative_guard(self) -> None:
        self.assertEqual(community_benchmark.format_scaled_x100(19_849), "198.49")
        self.assertEqual(community_benchmark.format_scaled_x100(5), "0.05")
        self.assertEqual(community_benchmark.format_scaled_x100(0), "0.00")
        with self.assertRaises(ValueError):
            community_benchmark.format_scaled_x100(-1)

    def test_format_elapsed_centiseconds_and_negative_guard(self) -> None:
        self.assertEqual(community_benchmark.format_elapsed_centiseconds(13_860), "13.86 s")
        self.assertEqual(community_benchmark.format_elapsed_centiseconds(13_865), "13.87 s")
        self.assertEqual(community_benchmark.format_elapsed_centiseconds(13_864), "13.86 s")
        self.assertEqual(community_benchmark.format_elapsed_centiseconds(0), "0.00 s")
        with self.assertRaises(ValueError):
            community_benchmark.format_elapsed_centiseconds(-1)

    def test_exact_median_decimal_empty_odd_and_even(self) -> None:
        self.assertIsNone(community_benchmark.exact_median_decimal([]))
        self.assertEqual(
            community_benchmark.exact_median_decimal(
                [Decimal("201.10"), Decimal("195.00"), Decimal("198.49")]
            ),
            Decimal("198.49"),
        )
        self.assertEqual(
            community_benchmark.exact_median_decimal(
                [
                    Decimal("10.10"),
                    Decimal("20.20"),
                    Decimal("30.30"),
                    Decimal("40.40"),
                ]
            ),
            Decimal("25.25"),
        )

    def test_parse_last_json_object_handles_noise_and_decimal_parsing(self) -> None:
        mixed_stdout = (
            "[info] warming up Vulkan device\n"
            '{"stage": "warmup", "tok_per_sec": 100.25}\n'
            "[info] {not valid json}\n"
            '{"stage": "final", "tok_per_sec": 198.49, "flips": 0}\n'
            "trailing non-json log line\n"
        )
        parsed = community_benchmark.parse_last_json_object(mixed_stdout)
        self.assertEqual(parsed["stage"], "final")
        self.assertEqual(parsed["tok_per_sec"], Decimal("198.49"))
        self.assertIsInstance(parsed["tok_per_sec"], Decimal)
        self.assertEqual(parsed["flips"], 0)

        with self.assertRaises(ValueError):
            community_benchmark.parse_last_json_object("no json object anywhere here")

    def test_assert_no_float_values_accepts_integers_and_rejects_floats(self) -> None:
        clean_payload = {
            "count": 42,
            "nested": [Decimal("12.34"), {"ok": True, "empty": None}],
        }
        community_benchmark.assert_no_float_values(clean_payload)

        forbidden_float = float("1.25")
        with self.assertRaises(ValueError):
            community_benchmark.assert_no_float_values({"metrics": [{"bad": forbidden_float}]})
        with self.assertRaises(ValueError):
            community_benchmark.assert_no_float_values({forbidden_float: "bad_key"})


# =============================================================================
# Group 4: OS-Agnostic Helpers, Validation, Workspace Selection & Cleanup
# =============================================================================


class TestOsAgnosticHelpersAndWorkspace(unittest.TestCase):
    """Tests for binary lookup, version normalization, env hygiene, validation, and cleanup."""

    def test_discover_bitlock_binary_posix_and_windows(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir_str:
            repo_root = Path(temp_dir_str)
            release_dir = repo_root / "engine" / "target" / "release"
            debug_dir = repo_root / "engine" / "target" / "debug"
            release_dir.mkdir(parents=True, exist_ok=True)
            debug_dir.mkdir(parents=True, exist_ok=True)

            posix_debug = debug_dir / "bitlock"
            posix_debug.write_text("#!/bin/sh\n", encoding="utf-8")
            found_debug, is_debug = community_benchmark.discover_bitlock_binary(
                repo_root=repo_root, is_windows=False
            )
            self.assertEqual(found_debug, posix_debug)
            self.assertTrue(is_debug)

            posix_release = release_dir / "bitlock"
            posix_release.write_text("#!/bin/sh\n", encoding="utf-8")
            found_release, is_debug = community_benchmark.discover_bitlock_binary(
                repo_root=repo_root, is_windows=False
            )
            self.assertEqual(found_release, posix_release)
            self.assertFalse(is_debug)

            windows_release = release_dir / "bitlock.exe"
            windows_release.write_bytes(b"MZ")
            found_windows, is_debug = community_benchmark.discover_bitlock_binary(
                repo_root=repo_root, is_windows=True
            )
            self.assertEqual(found_windows, windows_release)
            self.assertFalse(is_debug)

            windows_bundle = repo_root / "bitlock.exe"
            windows_bundle.write_bytes(b"MZ")
            found_bundle, is_debug = community_benchmark.discover_bitlock_binary(
                repo_root=repo_root, is_windows=True
            )
            self.assertEqual(found_bundle, windows_bundle)
            self.assertFalse(is_debug)

            with self.assertRaises(FileNotFoundError):
                community_benchmark.discover_bitlock_binary(
                    explicit_path=repo_root / "nonexistent_bitlock"
                )

    def test_normalize_bitlock_version_prevents_double_prefix(self) -> None:
        self.assertEqual(community_benchmark.normalize_bitlock_version("bitlock 0.6.10\n"), "bitlock 0.6.10")
        self.assertEqual(
            community_benchmark.normalize_bitlock_version("bitlock bitlock 0.6.10"), "bitlock 0.6.10"
        )
        self.assertEqual(community_benchmark.normalize_bitlock_version("0.6.10"), "bitlock 0.6.10")
        self.assertEqual(community_benchmark.normalize_bitlock_version("   "), "bitlock unknown")

    def test_build_clean_vulkan_environment_preserves_termux_and_strips_rocm(
        self,
    ) -> None:
        termux_lib = "/data/data/com.termux/files/usr/lib"
        rocm_lib = "/opt/rocm-6.3/lib"
        rocm_sdk = "/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib"
        base_env = {
            "PATH": "/usr/bin",
            "LD_LIBRARY_PATH": os.pathsep.join([termux_lib, rocm_lib, rocm_sdk]),
            "ROCM_PATH": "/opt/rocm",
            "HIP_VISIBLE_DEVICES": "0",
            "LD_PRELOAD": "/tmp/fake.so",
            "PYTHONPATH": "/tmp/py",
        }
        cleaned = community_benchmark.build_clean_vulkan_environment(
            base_env=base_env, vulkan_device="0"
        )
        self.assertEqual(cleaned["PYTHONDONTWRITEBYTECODE"], "1")
        self.assertEqual(cleaned["LD_LIBRARY_PATH"], termux_lib)
        self.assertEqual(cleaned["BITLOCK_VULKAN_DEVICE"], "0")
        for removed_var in (
            "ROCM_PATH",
            "HIP_VISIBLE_DEVICES",
            "LD_PRELOAD",
            "PYTHONPATH",
        ):
            self.assertNotIn(removed_var, cleaned)

        only_rocm_env = {"LD_LIBRARY_PATH": os.pathsep.join([rocm_lib, rocm_sdk])}
        cleaned_only_rocm = community_benchmark.build_clean_vulkan_environment(base_env=only_rocm_env)
        self.assertNotIn("LD_LIBRARY_PATH", cleaned_only_rocm)

    def test_validate_compute_units_and_max_memory(self) -> None:
        self.assertEqual(community_benchmark.validate_compute_units("auto"), "auto")
        self.assertEqual(community_benchmark.validate_compute_units("AUTO"), "auto")
        self.assertEqual(community_benchmark.validate_compute_units("0"), "auto")
        self.assertEqual(community_benchmark.validate_compute_units("1"), "1")
        self.assertEqual(community_benchmark.validate_compute_units("64"), "64")
        self.assertEqual(community_benchmark.validate_compute_units("4096"), "4096")
        for invalid_compute_units in ("-1", "4097", "abc", ""):
            with self.assertRaises(ValueError):
                community_benchmark.validate_compute_units(invalid_compute_units)

        self.assertEqual(community_benchmark.validate_max_memory("auto"), "auto")
        self.assertEqual(community_benchmark.validate_max_memory("1048576"), "1048576")
        self.assertEqual(community_benchmark.validate_max_memory("4096B"), "4096B")
        self.assertEqual(community_benchmark.validate_max_memory("1024K"), "1024K")
        self.assertEqual(community_benchmark.validate_max_memory("512KiB"), "512KiB")
        self.assertEqual(community_benchmark.validate_max_memory("256M"), "256M")
        self.assertEqual(community_benchmark.validate_max_memory("256MB"), "256MB")
        self.assertEqual(community_benchmark.validate_max_memory("256MiB"), "256MiB")
        self.assertEqual(community_benchmark.validate_max_memory("12G"), "12G")
        self.assertEqual(community_benchmark.validate_max_memory("12GB"), "12GB")
        self.assertEqual(community_benchmark.validate_max_memory("12GiB"), "12GiB")
        for invalid_max_memory in ("0", "0G", "-4G", "12.5G", "12TB", "unlimited", ""):
            with self.assertRaises(ValueError):
                community_benchmark.validate_max_memory(invalid_max_memory)

    def test_choose_ephemeral_workspace_skips_dev_shm_when_non_linux_termux_or_low_space(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as fake_temp_root:
            with mock.patch("tempfile.gettempdir", return_value=fake_temp_root):
                darwin_workspace = community_benchmark.choose_ephemeral_workspace(
                    required_temp_bytes=1024,
                    platform_name="darwin",
                )
                try:
                    self.assertEqual(darwin_workspace.parent, Path(fake_temp_root))
                    self.assertTrue(
                        darwin_workspace.name.startswith("bitlock_ephemeral_community_")
                    )
                finally:
                    community_benchmark.remove_directory_force(darwin_workspace)

                termux_workspace = community_benchmark.choose_ephemeral_workspace(
                    required_temp_bytes=1024,
                    platform_name="linux",
                    env={"TERMUX_VERSION": "0.118.0"},
                )
                try:
                    self.assertEqual(termux_workspace.parent, Path(fake_temp_root))
                finally:
                    community_benchmark.remove_directory_force(termux_workspace)

                def _mock_disk_usage(path: os.PathLike[str] | str) -> _DiskUsageTuple:
                    if str(path) == "/dev/shm":
                        return _DiskUsageTuple(10_000, 9_500, 500)
                    return _DiskUsageTuple(10_000_000, 1_000_000, 9_000_000)

                with mock.patch("shutil.disk_usage", side_effect=_mock_disk_usage):
                    low_shm_workspace = community_benchmark.choose_ephemeral_workspace(
                        required_temp_bytes=1024,
                        platform_name="linux",
                        env={},
                    )
                    try:
                        self.assertEqual(low_shm_workspace.parent, Path(fake_temp_root))
                    finally:
                        community_benchmark.remove_directory_force(low_shm_workspace)

    def test_choose_ephemeral_workspace_work_dir_creates_isolated_child_and_cleanup_keeps_parent(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as parent_temp_str:
            parent_dir = Path(parent_temp_str) / "user_work_root"
            parent_dir.mkdir(parents=True, exist_ok=True)
            sentinel_file = parent_dir / "keep_me.txt"
            sentinel_file.write_text("do not delete parent", encoding="utf-8")

            child_workspace = community_benchmark.choose_ephemeral_workspace(
                required_temp_bytes=1024,
                explicit_work_dir=parent_dir,
            )
            self.assertEqual(child_workspace.parent, parent_dir.resolve())
            self.assertEqual(
                child_workspace.name, f"bitlock_ephemeral_community_{os.getpid()}"
            )
            (child_workspace / "ephemeral.bin").write_bytes(b"temp")

            saved_roots = list(community_benchmark._REGISTERED_EPHEMERAL_ROOTS)
            saved_child = community_benchmark._ACTIVE_CHILD_PROCESS
            mock_child = mock.MagicMock()
            mock_child.poll.return_value = None
            try:
                community_benchmark._REGISTERED_EPHEMERAL_ROOTS.clear()
                community_benchmark._REGISTERED_EPHEMERAL_ROOTS.append(child_workspace)
                community_benchmark._ACTIVE_CHILD_PROCESS = mock_child

                community_benchmark._terminate_active_child_and_cleanup()

                mock_child.terminate.assert_called_once()
                self.assertFalse(child_workspace.exists())
                self.assertTrue(parent_dir.is_dir())
                self.assertTrue(sentinel_file.is_file())
            finally:
                community_benchmark._REGISTERED_EPHEMERAL_ROOTS.clear()
                community_benchmark._REGISTERED_EPHEMERAL_ROOTS.extend(saved_roots)
                community_benchmark._ACTIVE_CHILD_PROCESS = saved_child


# =============================================================================
# Group 5: Subcommand Contract Trap Regression Tests
# =============================================================================


class TestSubcommandContractTraps(unittest.TestCase):
    """Regression tests for verified Rust CLI JSON keys and exit-code traps."""

    def test_run_quantize_stage_uses_quantize_model_exact_keys(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir_str:
            temp_root = Path(temp_dir_str)
            orig_dir = temp_root / "orig"
            quant_dir = temp_root / "quant"
            orig_dir.mkdir()
            quant_dir.mkdir()
            (orig_dir / "model.safetensors").write_bytes(b"A" * 2000)
            (quant_dir / "model.safetensors").write_bytes(b"B" * 1400)

            fake_report = {
                "codec_family": "next_gen_bf16",
                "orig_bytes": 2000,
                "out_safetensors_bytes": 1400,
                "size_le_native": True,
                "encoded_count": 200,
                "passthrough_count": 3,
            }
            with mock.patch.object(
                community_benchmark,
                "_run_bitlock_json_command",
                return_value=(0, fake_report, "", ""),
            ):
                result = community_benchmark.run_quantize_stage(
                    bitlock_bin=Path("/usr/bin/bitlock"),
                    orig_dir=orig_dir,
                    quant_dir=quant_dir,
                    report_out=temp_root / "reports" / "quantize.json",
                    compute_units="64",
                    max_memory="12G",
                    env={},
                )

            self.assertEqual(result["orig_bytes"], 2000)
            self.assertEqual(result["out_safetensors_bytes"], 1400)
            self.assertTrue(result["size_le_native"])
            self.assertEqual(result["encoded_count"], 200)

            failing_report = dict(fake_report, size_le_native=False)
            with mock.patch.object(
                community_benchmark,
                "_run_bitlock_json_command",
                return_value=(0, failing_report, "", ""),
            ):
                with self.assertRaises(RuntimeError):
                    community_benchmark.run_quantize_stage(
                        bitlock_bin=Path("/usr/bin/bitlock"),
                        orig_dir=orig_dir,
                        quant_dir=quant_dir,
                        report_out=temp_root / "reports" / "quantize_fail.json",
                        compute_units="64",
                        max_memory="12G",
                        env={},
                    )

    def test_run_verify_stage_uses_verify_exact_keys_and_strict_shrink_gate(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir_str:
            temp_root = Path(temp_dir_str)
            passing_report = {
                "outcome_lossless_match": True,
                "bit_exact_match": True,
                "aligned_256_ok": True,
                "original_bytes": 2_200_119_864,
                "quantized_bytes": 1_595_086_901,
                "strict_shrink_ok": True,
                "mismatches": [],
            }
            with mock.patch.object(
                community_benchmark,
                "_run_bitlock_json_command",
                return_value=(0, passing_report, "", ""),
            ):
                pass_result = community_benchmark.run_verify_stage(
                    bitlock_bin=Path("/usr/bin/bitlock"),
                    quant_dir=temp_root / "quant",
                    orig_dir=temp_root / "orig",
                    report_out=temp_root / "verify.json",
                    max_memory="12G",
                    env={},
                )

            self.assertEqual(pass_result["verify_status"], "PASS")
            self.assertEqual(pass_result["original_bytes"], 2_200_119_864)
            self.assertEqual(pass_result["quantized_bytes"], 1_595_086_901)
            self.assertTrue(pass_result["strict_shrink_ok"])

            failing_report = dict(passing_report, strict_shrink_ok=False)
            with mock.patch.object(
                community_benchmark,
                "_run_bitlock_json_command",
                return_value=(0, failing_report, "", ""),
            ):
                fail_result = community_benchmark.run_verify_stage(
                    bitlock_bin=Path("/usr/bin/bitlock"),
                    quant_dir=temp_root / "quant",
                    orig_dir=temp_root / "orig",
                    report_out=temp_root / "verify_fail.json",
                    max_memory="12G",
                    env={},
                )
            self.assertEqual(fail_result["verify_status"], "FAIL")

    def test_run_exactness_compare_nonzero_exit_with_zero_flips_passes_and_strips_forbidden_fields(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir_str:
            temp_root = Path(temp_dir_str)
            nonzero_report = {
                "generated_count": 192,
                "compare_native": {
                    "flips_vs_native_vk": 0,
                    "first_diff": -1,
                    "strict_shrink_ok": True,
                    "speedup_vs_native": Decimal("0.98"),
                    "native_decode_tok_s": Decimal("150.25"),
                },
            }
            with mock.patch.object(
                community_benchmark,
                "_run_bitlock_json_command",
                return_value=(1, nonzero_report, "", ""),
            ) as mocked_runner:
                result = community_benchmark.run_exactness_compare_stage(
                    bitlock_bin=Path("/usr/bin/bitlock"),
                    quant_dir=temp_root / "quant",
                    orig_dir=temp_root / "orig",
                    report_dir=temp_root / "reports",
                    compute_units="64",
                    env={},
                    verify_tokens_per_prompt=192,
                    verify_eager=False,
                )

            self.assertEqual(mocked_runner.call_count, 3)
            self.assertEqual(result["exactness_status"], "PASS")
            self.assertEqual(result["exactness_flips"], 0)
            self.assertEqual(result["exactness_compared_tokens"], 576)
            self.assertIsNone(result["exactness_first_diff"])
            self.assertEqual(result["exactness_prompt_source"], "tokenizer_prompts")
            serialized = json.dumps(result)
            self.assertNotIn("speedup_vs_native", serialized)
            self.assertNotIn("native_decode_tok_s", serialized)
            self.assertTrue(
                any("despite 0 flips" in note for note in result["exactness_notes"])
            )

    def test_run_exactness_compare_records_flip_and_first_diff_as_fail(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir_str:
            temp_root = Path(temp_dir_str)
            flip_report = {
                "generated_count": 192,
                "compare_native": {
                    "flips_vs_native_vk": 2,
                    "first_diff": 47,
                    "strict_shrink_ok": True,
                },
            }
            with mock.patch.object(
                community_benchmark,
                "_run_bitlock_json_command",
                return_value=(1, flip_report, "", ""),
            ):
                result = community_benchmark.run_exactness_compare_stage(
                    bitlock_bin=Path("/usr/bin/bitlock"),
                    quant_dir=temp_root / "quant",
                    orig_dir=temp_root / "orig",
                    report_dir=temp_root / "reports",
                    compute_units="64",
                    env={},
                    verify_tokens_per_prompt=192,
                    verify_eager=False,
                )

            self.assertEqual(result["exactness_status"], "FAIL")
            self.assertEqual(result["exactness_flips"], 6)
            self.assertEqual(result["exactness_first_diff"], 47)


# =============================================================================
# Group 6: Rule-#1 Markdown & JSON Self-Lint + Boundary-Safe Privacy Checks
# =============================================================================


class TestRuleOneMarkdownAndJsonSelfLint(unittest.TestCase):
    """Tests for Rule-#1 terminology enforcement, zero-float JSON, and privacy lint."""

    def test_clean_rendered_report_passes_lint_including_short_user_no(self) -> None:
        json_report = _build_sample_json_report(verify_eager=False)
        markdown_report = community_benchmark.render_github_issue_markdown(json_report)

        self.assertIn("no PyTorch/HF baseline", markdown_report)
        self.assertIn("> *Notes:*", markdown_report)
        self.assertNotIn("bitlock bitlock", markdown_report)

        community_benchmark.assert_rule_one_report_clean(
            markdown_text=markdown_report,
            json_report=json_report,
            env={"USER": "no", "USERNAME": "no", "HF_TOKEN": "hf_secret_123456"},
            home_dir="/home/no",
        )

    def test_short_user_no_catches_path_segment_leaks_without_false_positives(
        self,
    ) -> None:
        json_report = _build_sample_json_report(verify_eager=False)
        markdown_report = community_benchmark.render_github_issue_markdown(json_report)

        with self.assertRaises(ValueError):
            community_benchmark.assert_rule_one_report_clean(
                markdown_text=markdown_report + "\nLeaked path: /home/no/secret\n",
                json_report=json_report,
                env={"USER": "no"},
                home_dir="/home/otheruser",
            )

        with self.assertRaises(ValueError):
            community_benchmark.assert_rule_one_report_clean(
                markdown_text=markdown_report + "\nLeaked win path: C:\\Users\\no\\secret\n",
                json_report=json_report,
                env={"USERNAME": "no"},
                home_dir="/home/otheruser",
            )

        windows_json_leak = json.loads(json.dumps(json_report), parse_float=Decimal)
        windows_json_leak["results"][0]["exactness_notes"] = ["C:\\Users\\no\\secret"]
        with self.assertRaises(ValueError):
            community_benchmark.assert_rule_one_report_clean(
                markdown_text=markdown_report,
                json_report=windows_json_leak,
                env={"USERNAME": "no"},
                home_dir="/home/otheruser",
            )

    def test_moltenvk_driver_with_unrelated_multiplier_in_other_json_field_passes(
        self,
    ) -> None:
        moltenvk_report = json.loads(
            json.dumps(_build_sample_json_report(verify_eager=False)),
            parse_float=Decimal,
        )
        moltenvk_report["environment"]["vulkan_driver_name"] = "MoltenVK"
        moltenvk_report["results"][0]["exactness_notes"] = ["2x retries succeeded"]
        markdown_report = community_benchmark.render_github_issue_markdown(
            moltenvk_report
        )
        community_benchmark.assert_rule_one_report_clean(
            markdown_text=markdown_report,
            json_report=moltenvk_report,
            env={"USER": "no"},
            home_dir="/Users/otheruser",
        )

    def test_redirect_handler_strips_authorization_on_https_to_http_downgrade(
        self,
    ) -> None:
        handler = community_benchmark.StripAuthOnCrossHostRedirect()
        original_request = urllib.request.Request(
            "https://huggingface.co/repo/resolve/main/model.safetensors",
            headers={
                "Authorization": "Bearer hf_downgrade_secret",
                "Range": "bytes=128-",
                "User-Agent": "BitLockTest/1.0",
            },
        )
        redirected = handler.redirect_request(
            original_request,
            fp=None,
            code=302,
            msg="Found",
            headers={},
            newurl="http://huggingface.co/repo/resolve/main/model.safetensors",
        )
        self.assertIsNotNone(redirected)
        assert redirected is not None
        self.assertIsNone(redirected.get_header("Authorization"))
        self.assertEqual(redirected.get_header("Range"), "bytes=128-")
        self.assertEqual(redirected.get_header("User-agent"), "BitLockTest/1.0")

    def test_download_retries_midstream_eof_and_connection_reset_and_resumes(
        self,
    ) -> None:
        payload = b"ABCDEFGHIJKLMNOPQRST"

        class _PrematureEofThenResumeHandler(http.server.BaseHTTPRequestHandler):
            attempt_count = 0

            def do_GET(self) -> None:
                type(self).attempt_count += 1
                if type(self).attempt_count == 1:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload[:8])
                    self.wfile.flush()
                    return

                range_header = self.headers.get("Range")
                if range_header == "bytes=8-":
                    remaining = payload[8:]
                    self.send_response(206)
                    self.send_header(
                        "Content-Range",
                        f"bytes 8-{len(payload) - 1}/{len(payload)}",
                    )
                    self.send_header("Content-Length", str(len(remaining)))
                    self.end_headers()
                    self.wfile.write(remaining)
                    return

                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format_text: str, *args: object) -> None:
                return

        server, thread, base_url = _start_local_http_server(
            _PrematureEofThenResumeHandler
        )
        try:
            with tempfile.TemporaryDirectory() as temp_dir_str:
                destination_path = Path(temp_dir_str) / "model.safetensors"
                downloaded_size = community_benchmark.download_file_resumable(
                    url=f"{base_url}/model.safetensors",
                    dest_path=destination_path,
                    expected_size=len(payload),
                    chunk_bytes=4,
                    retry_delays_seconds=(0, 0, 0),
                )
                self.assertEqual(downloaded_size, len(payload))
                self.assertEqual(destination_path.read_bytes(), payload)
                self.assertEqual(_PrematureEofThenResumeHandler.attempt_count, 2)
        finally:
            _stop_local_http_server(server, thread)

        class _ResettingResponse:
            def __init__(
                self,
                status: int,
                headers: dict[str, str],
                chunks: list[bytes],
                raise_after: bool,
            ) -> None:
                self.status = status
                self.headers = headers
                self._chunks = list(chunks)
                self._raise_after = raise_after

            def __enter__(self) -> "_ResettingResponse":
                return self

            def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
                return None

            def getcode(self) -> int:
                return self.status

            def read(self, _size: int = -1) -> bytes:
                if self._chunks:
                    return self._chunks.pop(0)
                if self._raise_after:
                    self._raise_after = False
                    raise ConnectionResetError("Simulated TCP RST during body read")
                return b""

        class _ResettingOpener:
            def __init__(self) -> None:
                self.calls = 0

            def open(
                self,
                request: urllib.request.Request,
                timeout: int = 30,
            ) -> _ResettingResponse:
                self.calls += 1
                if self.calls == 1:
                    return _ResettingResponse(
                        status=200,
                        headers={"Content-Length": str(len(payload))},
                        chunks=[payload[:8]],
                        raise_after=True,
                    )
                range_header = request.get_header("Range")
                if range_header != "bytes=8-":
                    raise AssertionError(f"Expected Range bytes=8-, got {range_header!r}")
                return _ResettingResponse(
                    status=206,
                    headers={
                        "Content-Range": f"bytes 8-{len(payload) - 1}/{len(payload)}",
                        "Content-Length": str(len(payload) - 8),
                    },
                    chunks=[payload[8:]],
                    raise_after=False,
                )

        opener = _ResettingOpener()
        with tempfile.TemporaryDirectory() as temp_dir_str:
            destination_path = Path(temp_dir_str) / "model_reset.safetensors"
            downloaded_size = community_benchmark.download_file_resumable(
                url="https://huggingface.co/test/model.safetensors",
                dest_path=destination_path,
                expected_size=len(payload),
                opener=opener,  # type: ignore[arg-type]
                chunk_bytes=8,
                retry_delays_seconds=(0, 0, 0),
            )
            self.assertEqual(downloaded_size, len(payload))
            self.assertEqual(destination_path.read_bytes(), payload)
            self.assertEqual(opener.calls, 2)

    def test_self_lint_rejects_forbidden_rule_one_phrases_and_ratios(self) -> None:
        json_report = _build_sample_json_report(verify_eager=False)
        clean_markdown = community_benchmark.render_github_issue_markdown(json_report)

        forbidden_additions = (
            "speedup_vs_native: 1.25",
            "native_decode_tok_s: 120",
            "1.42x faster than pure-int VK",
            "Compared against vk_native baseline",
            "Compared against native vulkan baseline",
            "Compared against native passthrough baseline",
        )
        for bad_line in forbidden_additions:
            with self.subTest(bad_line=bad_line):
                with self.assertRaises(ValueError):
                    community_benchmark.assert_rule_one_report_clean(
                        markdown_text=clean_markdown + f"\n{bad_line}\n",
                        json_report=json_report,
                        env={},
                        home_dir="/home/nobody",
                    )

    def test_self_lint_rejects_home_token_and_python_float_leaks(self) -> None:
        json_report = _build_sample_json_report(verify_eager=False)
        clean_markdown = community_benchmark.render_github_issue_markdown(json_report)

        with self.assertRaises(ValueError):
            community_benchmark.assert_rule_one_report_clean(
                markdown_text=clean_markdown + "\nPath: /home/alice/models\n",
                json_report=json_report,
                env={"USER": "alice"},
                home_dir="/home/alice",
            )

        with self.assertRaises(ValueError):
            community_benchmark.assert_rule_one_report_clean(
                markdown_text=clean_markdown + "\nToken: hf_leaked_token_999\n",
                json_report=json_report,
                env={"HF_TOKEN": "hf_leaked_token_999"},
                home_dir="/home/nobody",
            )

        float_polluted_report = json.loads(json.dumps(json_report), parse_float=Decimal)
        float_polluted_report["results"][0]["bad_float_field"] = float("1.5")
        with self.assertRaises(ValueError):
            community_benchmark.assert_rule_one_report_clean(
                markdown_text=clean_markdown,
                json_report=float_polluted_report,
                env={},
                home_dir="/home/nobody",
            )


if __name__ == "__main__":
    unittest.main()

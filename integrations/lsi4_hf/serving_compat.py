# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
OpenAI-compatible HTTP serving interoperability adapter (`install_serving_compat`) for upstream
`transformers serve` when launched under `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./integrations/python_autoload`.

Without modifying any files inside the Python virtual environment, this module installs three
in-memory request/route adapters when `transformers.cli.serving.server` loads:
  1. `GET /v1/models` route advertisement: exposes the locally pinned `force_model` checkpoint under
     its clean short alias (`LSI4_SERVE_MODEL_ID` or directory basename) so client discovery tools
     (such as `lemond` or OpenCode) detect `lsi4.<model_id>`.
  2. Short-alias model routing & OpenAI request-field normalization: maps short or provider-prefixed
     model identifiers back to `force_model`, translates `max_completion_tokens` -> `max_tokens`,
     maps `reasoning_effort` / `enable_thinking` into `chat_template_kwargs`, and strips benign
     OpenAI client metadata fields rejected by `UNUSED_CHAT_COMPLETION_FIELDS`.
  3. Server-Sent Events (`SSE`) termination sentinel: appends `data: [DONE]\\n\\n` at the end of
     streaming responses for strict OpenAI client parsers.

Used by:
  - `integrations/python_autoload/sitecustomize.py` (`_Lsi4PostImportLoader.exec_module` and
    module-level `transformers.cli.serving.server` hook).
Calls:
  - `transformers.cli.serving.{chat_completion, completion, model_manager, response, server}`
  - `fastapi.responses.{JSONResponse, StreamingResponse}`
"""

from __future__ import annotations

import os
from pathlib import Path

_PATCHED = False


def install_serving_compat() -> None:
    """
    Idempotently patch `transformers.cli.serving` server routes, model-name resolution, request
    field validation, and Server-Sent Events stream termination in memory.

    Used by:
      - `integrations/python_autoload/sitecustomize.py`
    Calls:
      - `transformers.cli.serving.server.build_server`
      - `ChatCompletionHandler`, `CompletionHandler`, and `ResponseHandler` methods
    """
    global _PATCHED
    if _PATCHED:
        return
    try:
        from transformers.cli.serving import chat_completion, completion, model_manager, response, server
    except Exception:
        return

    _PATCHED = True

    # Step 1: Advertise local `force_model` in `GET /v1/models` so client discovery finds it.
    orig_build_server = server.build_server

    def _alias_for_force_model(force_model: str) -> str:
        """
        Resolve the short OpenAI model identifier from `LSI4_SERVE_MODEL_ID` or `Path(force_model).name`.

        Used by:
          - `patched_build_server` and `patched_resolve` in `install_serving_compat`.
        Calls:
          - `os.environ.get`, `Path`
        """
        env_alias = os.environ.get("LSI4_SERVE_MODEL_ID", "").strip()
        if env_alias:
            return env_alias
        p = Path(force_model)
        return p.name if p.name else force_model

    def patched_build_server(
        mm: model_manager.ModelManager,
        chat_handler,
        completion_handler,
        response_handler,
        transcription_handler,
        generation_state,
        enable_cors: bool = False,
    ):
        """
        Wrap `server.build_server` to advertise `mm.force_model` on `GET /v1/models`.

        Used by:
          - `transformers.cli.serving.server.build_server` once `install_serving_compat` runs.
        Calls:
          - `orig_build_server`, `_alias_for_force_model`
        """
        app = orig_build_server(
            mm,
            chat_handler,
            completion_handler,
            response_handler,
            transcription_handler,
            generation_state,
            enable_cors=enable_cors,
        )
        if getattr(mm, "force_model", None):
            alias = _alias_for_force_model(mm.force_model)
            for route in app.routes:
                if getattr(route, "path", None) == "/v1/models" and "GET" in (getattr(route, "methods", set()) or set()):
                    from fastapi.responses import JSONResponse

                    def _list_models_with_force():
                        """
                        Return an OpenAI-formatted model list containing the active `lsi4` `force_model` alias.

                        Used by:
                          - FastAPI `GET /v1/models` endpoint installed by `patched_build_server`.
                        Calls:
                          - `fastapi.responses.JSONResponse`
                        """
                        entries = [
                            {
                                "id": alias,
                                "object": "model",
                                "owned_by": "lsi4",
                                "created": 0,
                            }
                        ]
                        return JSONResponse({"object": "list", "data": entries})

                    route.endpoint = _list_models_with_force
                    if hasattr(route, "dependant") and route.dependant is not None:
                        route.dependant.call = _list_models_with_force
        return app

    server.build_server = patched_build_server

    # Step 2: Map short or `lsi4.`-prefixed model aliases to `force_model` and normalize OpenAI fields.
    for handler_cls in (
        chat_completion.ChatCompletionHandler,
        completion.CompletionHandler,
        response.ResponseHandler,
    ):
        orig_resolve = handler_cls._resolve_model

        def _make_resolve(fn):
            """
            Bind `orig_resolve` (`fn`) into a closure rewriting short or `lsi4.`-prefixed model IDs.

            Used by:
              - `install_serving_compat` loop over serving request handlers.
            Calls:
              - Defines and returns `patched_resolve`.
            """
            def patched_resolve(self, body: dict):
                """
                Rewrite `body["model"]` to `self.model_manager.force_model` when matching the short alias.

                Used by:
                  - `ChatCompletionHandler._resolve_model`, `CompletionHandler._resolve_model`,
                    and `ResponseHandler._resolve_model`.
                Calls:
                  - `_alias_for_force_model`, `Path`, `fn` (`orig_resolve`)
                """
                fm = getattr(self.model_manager, "force_model", None)
                if fm is not None:
                    alias = _alias_for_force_model(fm)
                    req = body.get("model")
                    if req in (alias, f"lsi4.{alias}", f"lsi4/{alias}") or (
                        isinstance(req, str) and (req == Path(fm).name or req.endswith(f".{alias}"))
                    ):
                        body["model"] = fm
                return fn(self, body)

            return patched_resolve

        handler_cls._resolve_model = _make_resolve(orig_resolve)

    orig_validate = chat_completion.ChatCompletionHandler._validate_request

    def patched_validate(self, body: dict) -> None:
        """
        Normalize `max_completion_tokens`, `reasoning_effort`, and `enable_thinking` fields and
        strip benign OpenAI client metadata before delegating to `orig_validate`.

        Used by:
          - `ChatCompletionHandler._validate_request`.
        Calls:
          - `orig_validate`
        """
        if "max_completion_tokens" in body and "max_tokens" not in body:
            body["max_tokens"] = body.pop("max_completion_tokens")
        else:
            body.pop("max_completion_tokens", None)

        for eff_key in ("reasoning_effort", "reasoningEffort"):
            if eff_key in body:
                eff = str(body.pop(eff_key) or "").strip().lower()
                ctk = dict(body.get("chat_template_kwargs") or {})
                if eff in ("none", "minimal", "off", "false", "0"):
                    ctk.setdefault("enable_thinking", False)
                elif eff:
                    ctk.setdefault("enable_thinking", True)
                body["chat_template_kwargs"] = ctk

        for tk_key in ("enable_thinking", "thinking"):
            if tk_key in body:
                val = bool(body.pop(tk_key))
                ctk = dict(body.get("chat_template_kwargs") or {})
                ctk.setdefault("enable_thinking", val)
                body["chat_template_kwargs"] = ctk

        # Strip benign OpenAI client metadata fields rejected by upstream `UNUSED_CHAT_COMPLETION_FIELDS`.
        for benign in (
            "stream_options",
            "tool_choice",
            "parallel_tool_calls",
            "presence_penalty",
            "frequency_penalty",
            "logit_bias",
            "logprobs",
            "top_logprobs",
            "metadata",
            "store",
            "user",
            "service_tier",
        ):
            body.pop(benign, None)

        return orig_validate(self, body)

    chat_completion.ChatCompletionHandler._validate_request = patched_validate

    # Step 3: Append OpenAI-standard `data: [DONE]\n\n` sentinel at the end of Server-Sent Events streams.
    for stream_cls in (chat_completion.ChatCompletionHandler, completion.CompletionHandler):
        orig_handle = stream_cls.handle_request

        def _make_handle(fn):
            """
            Bind `orig_handle` (`fn`) into an async wrapper appending `data: [DONE]\\n\\n` to SSE streams.

            Used by:
              - `install_serving_compat` loop over streaming request handlers.
            Calls:
              - Defines and returns `patched_handle`.
            """
            async def patched_handle(self, body: dict, request_id: str):
                """
                Execute `fn(self, body, request_id)` and wrap `StreamingResponse.body_iterator` with `_with_done`.

                Used by:
                  - `ChatCompletionHandler.handle_request` and `CompletionHandler.handle_request`.
                Calls:
                  - `fn` (`orig_handle`), `_with_done`
                """
                resp = await fn(self, body, request_id)
                from fastapi.responses import StreamingResponse

                if isinstance(resp, StreamingResponse):
                    orig_iter = resp.body_iterator

                    async def _with_done():
                        """
                        Yield all upstream Server-Sent Events chunks followed by `b"data: [DONE]\\n\\n"`.

                        Used by:
                          - `patched_handle` as `StreamingResponse.body_iterator`.
                        Calls:
                          - Iterates `orig_iter`.
                        """
                        async for chunk in orig_iter:
                            yield chunk
                        yield b"data: [DONE]\n\n"

                    resp.body_iterator = _with_done()
                return resp

            return patched_handle

        stream_cls.handle_request = _make_handle(orig_handle)


__all__ = ["install_serving_compat"]

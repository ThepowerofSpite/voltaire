#!/usr/bin/env python3 -I
# SPDX-License-Identifier: AGPL-3.0-only
"""server.py — OpenAI chat completions over any Backend, model-agnostic.

  python3 -I server.py --backend mock [--port 8082] [--chat serve.mock_chat]

Endpoints: GET /v1/models, POST /v1/chat/completions (stream and non-stream).
Model-specific work lives in the chat adapter module (chat_qwen4.py, later
chat_mistral.py); an adapter needs:

  model_id                      str
  stop_ids                      ids the engine ends on (added to every request)
  stop_to_ids(stop)             request 'stop' strings -> ids
  encode(messages, tools)       -> prompt ids
  feed(tid) -> delta dict|None  one generated id -> OpenAI delta chunk
  saw_tool                      True once the adapter parsed a tool call
  new_parser() -> parser        per-request feed/final/saw_tool object (shared
                                adapter keeps only tokenizer/config; optional,
                                the adapter itself is used when absent)

Requirements taken from the old Qwen4 server's gaps: stop sequences,
temperature/top_p pass-through, cancel on client disconnect, correct
finish_reason (stop / length / tool_calls). API key comes from a file and is
never printed. Binds to 127.0.0.1 unless told otherwise.
"""
from __future__ import annotations

import argparse
import hmac
import importlib
import json
import os
import select
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer as _HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from backend import CapacityExceeded, Cancelled, MockBackend, Sampling  # noqa: E402

MAX_BODY = 32 << 20
THINKING_SIGNATURE = "voltaflow-signature-placeholder"  # fixed placeholder (t21: emit one)
_RETRY_AFTER = {"Retry-After": "1"}   # sent with every 429 (audit 2, item 6)


class ThreadingHTTPServer(_HTTPServer):
    # Absorb simultaneous connections from all lanes even on Python 3.13.
    request_queue_size = 64


class ApiError(Exception):
    def __init__(self, status, code, message, headers=None):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message
        self.headers = headers or {}


def _count(srv, stream, sent):
    """One more answer for the lifetime counter, if it was given to its end."""
    conv = getattr(stream, "_conv", None)
    if getattr(srv, "tally", None) and conv is not None and conv.finished and not conv.cancelled and not getattr(conv, "error", None) \
            and getattr(stream, "end_reason", None) != "cancel":
        srv.tally.answer(sent)


class _HangUp:
    """Cancels a request whose client hangs up before anything is written to it.

    A closed connection shows up in a write only, and while a long prompt is read
    there is none: the engine would read all of it for nobody."""

    def __init__(self, sock, cancel):
        self._done = threading.Event()
        threading.Thread(target=self._watch, args=(sock, cancel), daemon=True).start()

    def _watch(self, sock, cancel):
        try:
            while not self._done.is_set():
                if select.select([sock], [], [], 0.5)[0] and not self._done.is_set():
                    if not sock.recv(1, socket.MSG_PEEK):
                        cancel()
                    return              # gone, or it sent something more: a live client
        except ConnectionError:
            cancel()
        except (OSError, ValueError):
            pass                        # our side closed the socket: the request is over

    def stop(self):
        self._done.set()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "voltaire-serve/0.1"

    def log_message(self, fmt, *args):  # keep the console clean; never log bodies
        pass

    # ---- helpers ----------------------------------------------------------
    def _send_json(self, status, obj, headers=None):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # A disconnected client cannot receive a cancellation response.
            self.close_connection = True

    def _read_body(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise ApiError(400, "invalid_request", "bad Content-Length")
        if length < 0 or length > MAX_BODY:
            raise ApiError(413, "request_too_large", "body too large")
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw)
        except ValueError:
            raise ApiError(400, "invalid_json", "request body is not JSON")
        if not isinstance(body, dict):
            raise ApiError(400, "invalid_request", "body must be an object")
        return body

    def _authorized(self):
        key = self.server.api_key
        if key is None:
            return True
        kb = key.encode("utf-8")
        header = self.headers.get("Authorization", "")
        scheme, _, token = header.partition(" ")
        if scheme.lower() == "bearer" and hmac.compare_digest(token.strip().encode("utf-8"), kb):
            return True
        xkey = self.headers.get("x-api-key", "")
        if xkey and hmac.compare_digest(xkey.strip().encode("utf-8"), kb):
            return True
        raise ApiError(401, "authentication_error", "missing or invalid API key")

    # ---- routes -----------------------------------------------------------
    def do_GET(self):
        if self.path.split("?")[0] == "/health":                            # no key needed; it says nothing but this
            state = self.server.backend.health() if getattr(self.server, "engine_announces", False) else "unknown"
            busy = state in ("loading", "stopped")
            self._send_json(503 if busy else 200, {"status": state}, {"Retry-After": "5"} if busy else None)
            return
        try:
            self._authorized()
            if self.path.split("?")[0] == "/v1/models":
                cap = self.server.backend.capacity()
                name = self.server.chat.model_id
                self._send_json(200, {"object": "list", "data": [{
                    "id": i, "object": "model",
                    "created": int(time.time()), "owned_by": "voltaire",
                    # names follow vLLM (max_model_len) and OpenRouter
                    # (context_length) by convention, see README
                    "context_length": cap.max_positions,
                    "max_model_len": cap.max_positions,
                    "max_output_tokens": self.server.default_max_tokens,
                    **_efforts(self.server.chat),
                    "max_context_per_request": True,
                    "elastic_cache": bool(getattr(self.server.backend, "elastic", False)),
                } for i in ([name, name + STEERED] if getattr(self.server.backend, "steers", False) else [name])]})
            elif self.path.split("?")[0] == "/v1/monitor" and getattr(self.server, "monitor", None):
                ask = self.path.partition("?")[2].split("&")
                self._send_json(200, self.server.monitor.snapshot(text="text=0" not in ask, chip="map=1" in ask, cores="cores=1" in ask))
            else:
                self._send_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
        except ApiError as e:
            self._send_json(e.status, {"error": {"message": e.message, "type": e.code}},
                            e.headers)

    def do_POST(self):
        path = self.path.split("?")[0]
        anthropic = path in ("/v1/messages", "/v1/messages/count_tokens")
        if not anthropic and path != "/v1/chat/completions":
            self._send_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
            return
        try:
            self._authorized()
            body = self._read_body()
            if path == "/v1/chat/completions":
                self._chat(body)
            elif path == "/v1/messages":
                self._messages(body)
            else:
                self._count_tokens(body)
        except ApiError as e:
            if anthropic:
                self._send_json(e.status, {"type": "error",
                                           "error": {"type": e.code, "message": e.message}},
                                e.headers)
            else:
                self._send_json(e.status, {"error": {"message": e.message, "type": e.code}},
                                e.headers)
        except Exception:
            import traceback
            traceback.print_exc()   # stderr only, no bodies
            code = "api_error" if anthropic else "server_error"
            msg = "Internal server error" if anthropic else "internal error"
            if anthropic:
                self._send_json(500, {"type": "error", "error": {"type": code, "message": msg}})
            else:
                self._send_json(500, {"error": {"message": msg, "type": code}})

    def _chat(self, body):
        srv = self.server
        adapter, backend = srv.chat, srv.backend
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ApiError(400, "invalid_request", "messages must be a non-empty array")
        tools = _effective_tools(body.get("tools"), body.get("tool_choice"))
        try:
            prompt_ids = _encode_effort(adapter, messages, tools,
                                        body.get("reasoning_effort"))
        except ValueError as e:
            raise ApiError(400, "invalid_request", str(e))
        max_new = body.get("max_tokens", body.get("max_completion_tokens"))
        if max_new is None:
            max_new = srv.default_max_tokens
        if not isinstance(max_new, int) or max_new < 1:
            raise ApiError(400, "invalid_request", "max_tokens must be a positive integer")
        sampling = _sampling(srv, body)
        stop = body.get("stop") or []
        if isinstance(stop, str):
            stop = [stop]
        stop_ids = list(adapter.stop_ids) + adapter.stop_to_ids(stop)

        cap = backend.capacity()
        if backend.active() >= cap.max_conversations:
            raise ApiError(429, "rate_limit_exceeded", "server busy: no conversation slot free",
                           headers=_RETRY_AFTER)
        max_new = _fit(srv, cap, prompt_ids, max_new, body.get("max_context"))
        pos_ok = (backend.allows_positions(len(prompt_ids), max_new)
                  if hasattr(backend, "allows_positions")
                  else len(prompt_ids) + max_new <= cap.max_positions)
        if not pos_ok:
            msg = (backend.position_error(len(prompt_ids), max_new)
                   if hasattr(backend, "position_error")
                   else f"prompt ({len(prompt_ids)}) + max_tokens ({max_new}) exceeds {cap.max_positions} positions")
            raise ApiError(400, "exceed_context_size_error", msg)

        # backend key is always server-generated: a client-chosen conversation_id
        # must not collide two clients or let one cancel the other (audit 2)
        conv = uuid.uuid4().hex
        try:
            stream = backend.start(conv, prompt_ids, sampling, max_new, stop_ids)
        except CapacityExceeded as e:
            raise ApiError(429, "rate_limit_exceeded", str(e), headers=_RETRY_AFTER)
        parser = _parser(adapter)   # per-request parsing state
        gone = _HangUp(self.connection, lambda: backend.cancel(conv))
        try:
            if body.get("stream"):
                self._stream(stream, parser, backend, conv, prompt_ids, max_new, body)
            else:
                self._complete(stream, parser, prompt_ids, max_new)
        finally:
            gone.stop()
            stream.close()
            _count(self.server, stream, len(prompt_ids))

    # ---- non-streaming ----------------------------------------------------
    def _complete(self, stream, adapter, prompt_ids, max_new):
        ids = []
        try:
            for tid in stream:
                ids.append(tid)
        except Cancelled:
            self._send_json(499, {"error": {"message": "cancelled", "type": "cancelled"}})
            return
        adapter.whole = getattr(stream, "stopped_by", None) is not None   # for an adapter that asks for a damaged tool call again
        completion = adapter.final(ids)   # may set adapter.saw_tool
        # a stop id that fired counts as a stop even if it arrived exactly at
        # the cap (the backend checks stops before max_new); an engine end
        # reason of 'length' (ran out of positions below max_tokens) is length
        if getattr(stream, "stopped_by", None) is not None:
            finish = "tool_calls" if adapter.saw_tool else "stop"
        elif getattr(stream, "end_reason", None) == "length" or len(ids) >= max_new:
            finish = "length"
        else:
            finish = "tool_calls" if adapter.saw_tool else "stop"
        usage = {"prompt_tokens": len(prompt_ids), "completion_tokens": len(ids),
                 "total_tokens": len(prompt_ids) + len(ids)}
        self._send_json(200, {
            "id": "cmpl-" + uuid.uuid4().hex[:24], "object": "chat.completion",
            "created": int(time.time()), "model": adapter.model_id,
            "choices": [{"index": 0, "message": {"role": "assistant", **completion},
                         "finish_reason": finish}],
            "usage": usage,
        })

    # ---- streaming --------------------------------------------------------
    def _stream(self, stream, adapter, backend, conv, prompt_ids, max_new, body):
        want_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def emit(obj):
            data = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
            self.wfile.write(b"data: " + data.encode() + b"\r\n\r\n")
            self.wfile.flush()

        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        emitted = 0
        ids = []
        finish = "stop"
        try:
            emit({"id": cid, "object": "chat.completion.chunk",
                  "created": created, "model": adapter.model_id,
                  "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""},
                               "finish_reason": None}]})
            for delta in _deltas(stream, adapter, ids):
                emitted = len(ids)
                if delta:
                    emit({"id": cid, "object": "chat.completion.chunk",
                          "created": created, "model": adapter.model_id,
                          "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
            adapter.final(ids)   # may set adapter.saw_tool, as in _complete
            if getattr(stream, "stopped_by", None) is not None:
                finish = "tool_calls" if adapter.saw_tool else "stop"
            elif getattr(stream, "end_reason", None) == "length" or emitted >= max_new:
                finish = "length"
            else:
                finish = "tool_calls" if adapter.saw_tool else "stop"
            usage = {"prompt_tokens": len(prompt_ids), "completion_tokens": emitted,
                     "total_tokens": len(prompt_ids) + emitted}
            if want_usage:
                # OpenAI order: finish chunk, then one final chunk with
                # choices: [] and usage (with id/object/created/model), [DONE]
                emit({"id": cid, "object": "chat.completion.chunk",
                      "created": created, "model": adapter.model_id,
                      "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
                emit({"id": cid, "object": "chat.completion.chunk",
                      "created": created, "model": adapter.model_id,
                      "choices": [], "usage": usage})
            else:
                emit({"id": cid, "object": "chat.completion.chunk",
                      "created": created, "model": adapter.model_id,
                      "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                      "usage": usage})
            self.wfile.write(b"data: [DONE]\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, Cancelled):
            # client went away: stop the engine work behind this request
            backend.cancel(conv)
        except ApiError as e:
            # engine error after the 200 header: one SSE error event, then stop
            # (never a second HTTP response into the open stream), and cancel
            # the backend work behind this request
            try:
                emit({"error": {"message": e.message, "type": e.code}})
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            backend.cancel(conv)
        except Exception:
            try:
                emit({"error": {"message": "internal error", "type": "server_error"}})
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            backend.cancel(conv)

    # ---- Anthropic Messages API -------------------------------------------
    def _messages(self, body):
        srv = self.server
        adapter, backend = srv.chat, srv.backend
        if not isinstance(body.get("max_tokens"), int) or body["max_tokens"] < 1:
            raise ApiError(400, "invalid_request_error", "max_tokens: field required, positive integer")
        messages, tools, want_thinking = anthropic_to_openai(body, getattr(self.server.chat, "supports_images", False),
                                                                 getattr(self.server.chat, "late_system", False))
        if not messages:
            raise ApiError(400, "invalid_request_error", "messages: field required, non-empty array")
        tools = _anthropic_tool_choice(body.get("tool_choice"), tools)
        try:
            prompt_ids = _encode_effort(adapter, messages, tools, _anthropic_effort(body))
        except ValueError as e:
            raise ApiError(400, "invalid_request_error", str(e))
        max_new = body["max_tokens"]
        sampling = _sampling(srv, body)
        stop = body.get("stop_sequences") or []
        if isinstance(stop, str):
            stop = [stop]
        stop_ids = list(adapter.stop_ids) + adapter.stop_to_ids(stop)
        stop_map = {}
        for s in stop:
            for sid in adapter.stop_to_ids([s]):
                stop_map.setdefault(sid, s)

        cap = backend.capacity()
        if backend.active() >= cap.max_conversations:
            raise ApiError(429, "rate_limit_error", "server busy: no conversation slot free",
                           headers=_RETRY_AFTER)
        max_new = _fit(srv, cap, prompt_ids, max_new, body.get("max_context"), anthropic=True)
        pos_ok = (backend.allows_positions(len(prompt_ids), max_new)
                  if hasattr(backend, "allows_positions")
                  else len(prompt_ids) + max_new <= cap.max_positions)
        if not pos_ok:
            msg = (backend.position_error(len(prompt_ids), max_new)
                   if hasattr(backend, "position_error")
                   else f"prompt ({len(prompt_ids)}) + max_tokens ({max_new}) exceeds {cap.max_positions} positions")
            raise ApiError(400, "invalid_request_error", msg)

        # backend key is always server-generated (audit 2), as in _chat
        conv = uuid.uuid4().hex
        try:
            stream = backend.start(conv, prompt_ids, sampling, max_new, stop_ids)
        except CapacityExceeded as e:
            raise ApiError(429, "rate_limit_error", str(e), headers=_RETRY_AFTER)
        parser = _parser(adapter)   # per-request parsing state
        gone = _HangUp(self.connection, lambda: backend.cancel(conv))
        try:
            if body.get("stream"):
                self._messages_stream(stream, parser, backend, conv, prompt_ids, max_new,
                                      want_thinking, stop_map)
            else:
                self._messages_complete(stream, parser, prompt_ids, max_new, want_thinking, stop_map)
        finally:
            gone.stop()
            stream.close()
            _count(self.server, stream, len(prompt_ids))

    def _count_tokens(self, body):
        adapter = self.server.chat
        messages, tools, _ = anthropic_to_openai(body, getattr(self.server.chat, "supports_images", False),
                                                                 getattr(self.server.chat, "late_system", False))
        if not messages:
            raise ApiError(400, "invalid_request_error", "messages: field required, non-empty array")
        tools = _anthropic_tool_choice(body.get("tool_choice"), tools)
        try:
            ids = _encode_effort(adapter, messages, tools, _anthropic_effort(body))
        except ValueError as e:
            raise ApiError(400, "invalid_request_error", str(e))
        self._send_json(200, {"input_tokens": len(ids)})

    def _messages_complete(self, stream, adapter, prompt_ids, max_new, want_thinking, stop_map):
        ids = []
        try:
            for tid in stream:
                ids.append(tid)
        except Cancelled:
            self._send_json(499, {"type": "error", "error": {"type": "api_error", "message": "cancelled"}})
            return
        adapter.whole = getattr(stream, "stopped_by", None) is not None   # for an adapter that asks for a damaged tool call again
        completion = adapter.final(ids)   # may set adapter.saw_tool
        stop_reason, stop_sequence = _anthropic_stop_reason(
            stream, adapter, len(ids), max_new, stop_map)
        self._send_json(200, {
            "id": "msg_" + uuid.uuid4().hex[:24], "type": "message", "role": "assistant",
            "content": anthropic_blocks(completion, want_thinking),
            "model": adapter.model_id, "stop_reason": stop_reason, "stop_sequence": stop_sequence,
            "usage": {"input_tokens": len(prompt_ids), "output_tokens": len(ids)},
        })


    def _messages_stream(self, stream, adapter, backend, conv, prompt_ids, max_new,
                         want_thinking, stop_map):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def ev(name, obj):
            self.wfile.write(b"event: " + name.encode() + b"\ndata: "
                             + json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()
                             + b"\n\n")
            self.wfile.flush()

        emitted = 0
        ids = []
        cur = None       # {"kind", "index"} of the open content block
        next_index = 0

        def open_block(kind, content):
            nonlocal cur, next_index
            close_block()
            cur = {"kind": kind, "index": next_index}
            next_index += 1
            ev("content_block_start", {"type": "content_block_start",
                                       "index": cur["index"], "content_block": content})

        def close_block():
            nonlocal cur
            if cur is None:
                return
            if cur["kind"] == "thinking":
                ev("content_block_delta", {"type": "content_block_delta", "index": cur["index"],
                                           "delta": {"type": "signature_delta",
                                                     "signature": THINKING_SIGNATURE}})
            ev("content_block_stop", {"type": "content_block_stop", "index": cur["index"]})
            cur = None

        try:
            ev("message_start", {"type": "message_start", "message": {
                "id": "msg_" + uuid.uuid4().hex[:24], "type": "message", "role": "assistant",
                "content": [], "model": adapter.model_id,
                "stop_reason": None, "stop_sequence": None,
                "usage": {"input_tokens": len(prompt_ids), "output_tokens": 0}}})
            for delta in _deltas(stream, adapter, ids):
                emitted = len(ids)
                if not delta:
                    continue
                if delta.get("content"):
                    if cur is None or cur["kind"] != "text":
                        open_block("text", {"type": "text", "text": ""})
                    ev("content_block_delta", {"type": "content_block_delta", "index": cur["index"],
                                               "delta": {"type": "text_delta", "text": delta["content"]}})
                elif delta.get("reasoning_content"):
                    if want_thinking:
                        if cur is None or cur["kind"] != "thinking":
                            open_block("thinking", {"type": "thinking", "thinking": "",
                                                   "signature": ""})
                        ev("content_block_delta", {"type": "content_block_delta", "index": cur["index"],
                                                   "delta": {"type": "thinking_delta",
                                                             "thinking": delta["reasoning_content"]}})
                    # thinking not requested: dropped
                elif delta.get("tool_calls"):
                    close_block()
                    for tc in delta["tool_calls"]:
                        fn = tc.get("function", {})
                        open_block("tool_use", {"type": "tool_use",
                                                "id": "toolu_" + uuid.uuid4().hex[:20],
                                                "name": fn.get("name", ""), "input": {}})
                        ev("content_block_delta", {"type": "content_block_delta", "index": cur["index"],
                                                   "delta": {"type": "input_json_delta",
                                                             "partial_json": fn.get("arguments", "")}})
                        close_block()
            close_block()
            adapter.final(ids)   # may set adapter.saw_tool, as in _messages_complete
            stop_reason, stop_sequence = _anthropic_stop_reason(
                stream, adapter, emitted, max_new, stop_map)
            ev("message_delta", {"type": "message_delta",
                                 "delta": {"stop_reason": stop_reason, "stop_sequence": stop_sequence},
                                 "usage": {"output_tokens": emitted}})
            ev("message_stop", {"type": "message_stop"})
        except (BrokenPipeError, ConnectionResetError, Cancelled):
            backend.cancel(conv)
        except ApiError as e:
            # stream already started: the error goes out as an SSE event, then
            # the backend work behind this request is cancelled
            try:
                ev("error", {"type": "error", "error": {"type": e.code, "message": e.message}})
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            backend.cancel(conv)
        except Exception:
            try:
                ev("error", {"type": "error", "error": {"type": "api_error",
                                                        "message": "Internal server error"}})
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            backend.cancel(conv)


def _fit(srv, cap, prompt_ids, max_new, max_context=None, *, anthropic=False):
    """--fit-answers: an answer may be as long as the room left, instead of a refusal when prompt + max_tokens is too much.
    Coding tools ask for 32,000 tokens every time; refusing would lock them out of the last quarter of the memory."""
    limit = cap.max_positions
    if max_context is not None and max_context != "auto":
        if type(max_context) is not int or max_context < 1:
            raise ApiError(400, "invalid_request_error" if anthropic else "invalid_request",
                           "max_context must be a positive token count or auto")
        limit = min(limit, max_context)
    room = limit - len(prompt_ids)
    if getattr(srv, "fit_answers", False) and room > 0:
        max_new = min(max_new, room)
    if max_context is not None and room < max_new:
        raise ApiError(400, "invalid_request_error" if anthropic else "exceed_context_size_error",
                       f"prompt ({len(prompt_ids)}) + max_tokens ({max_new}) exceeds "
                       f"effective max_context ({limit})")
    return max_new


def _deltas(stream, adapter, ids):
    """What each token adds, then what the end of the answer adds. The stop id itself never comes through the stream, so
    an adapter that holds a tool call back until it is whole hands over the last one in finish()."""
    for tid in stream:
        ids.append(tid)
        yield adapter.feed(tid)
    adapter.whole = getattr(stream, "stopped_by", None) is not None
    if hasattr(adapter, "finish"):
        yield adapter.finish()


def _anthropic_stop_reason(stream, adapter, emitted, max_new, stop_map):
    """(stop_reason, stop_sequence) for both modes; backend reports which stop fired.
    A fired stop beats the cap: a stop id arriving exactly at max_new is not
    max_tokens (the backend checks stops before max_new)."""
    fired = getattr(stream, "stopped_by", None)
    if fired is not None and fired in stop_map:
        return "stop_sequence", stop_map[fired]
    if (fired is None and emitted >= max_new) or getattr(stream, "end_reason", None) == "length":
        return "max_tokens", None
    if adapter.saw_tool:
        return "tool_use", None
    return "end_turn", None


# ---- reasoning effort pass-through ----------------------------------------
# Ascending ladder; "off" (thinking disabled) sits below everything.
EFFORT_LADDER = ("off", "minimal", "low", "medium", "high", "xhigh", "max")
_EFFORT_RANK = {n: i for i, n in enumerate(EFFORT_LADDER)}
_DISABLED_WORDS = ("none", "off", "disabled", "no")


def map_effort(value, values):
    """Map a client effort string to the nearest value the adapter has.

    Exact match wins; otherwise nearest on the ladder, ties resolving UPWARD.
    Disabled words (none/off/disabled/no) map to the adapter's lowest value.
    Anything else raises ValueError (-> 400).
    """
    v = str(value).strip().lower()
    if v in _DISABLED_WORDS:
        return min(values, key=lambda x: _EFFORT_RANK.get(x, 0))
    if v in values:
        return v
    if v not in _EFFORT_RANK:
        raise ValueError(f"unknown reasoning_effort {value!r}")
    target = _EFFORT_RANK[v]
    return min(values, key=lambda x: (abs(_EFFORT_RANK.get(x, 0) - target),
                                      -_EFFORT_RANK.get(x, 0)))


def _efforts(adapter):
    """What /v1/models says about thinking, so a client can offer exactly the levels this model has:
    reasoning_efforts, lowest first, and reasoning_effort_default (what a request without one gets) when the
    adapter names it. Nothing for an adapter without levels."""
    values = list(getattr(adapter, "effort_values", None) or ())
    if not values:
        return {}
    out = {"reasoning_efforts": sorted(values, key=lambda x: _EFFORT_RANK.get(x, 0))}
    default = getattr(adapter, "effort_default", None)
    if default in values:
        out["reasoning_effort_default"] = default
    return out


def _effective_tools(tools, tool_choice):
    """OpenAI tool_choice: 'none' drops the tools from the prompt, 'auto' or
    absent keeps them; anything else is not supported yet (400, not silent)."""
    if tool_choice is None:
        return tools
    if isinstance(tool_choice, str):
        if tool_choice == "none":
            return None
        if tool_choice == "auto":
            return tools
        raise ApiError(400, "invalid_request",
                       f"tool_choice {tool_choice!r} is not supported yet "
                       "(only 'auto' and 'none')")
    raise ApiError(400, "invalid_request",
                   f"tool_choice {tool_choice!r} is not supported yet "
                   "(only 'auto' and 'none')")


def _anthropic_tool_choice(tool_choice, tools):
    """Anthropic tool_choice {type: none|auto|any|tool}: none drops, auto keeps,
    any/tool not supported yet (400)."""
    if tool_choice is None:
        return tools
    if isinstance(tool_choice, dict) and tool_choice.get("type") in ("none", "auto"):
        return None if tool_choice["type"] == "none" else tools
    raise ApiError(400, "invalid_request_error",
                   f"tool_choice {tool_choice!r} is not supported yet "
                   "(only {'type': 'none'} and {'type': 'auto'})")


def _sampling_defaults(adapter, can_sample, temperature=None, top_p=None):
    defaults = getattr(adapter, "sampling_defaults", None) if can_sample else None
    t, p, k = defaults or (0.0, 1.0, None)
    return (t if temperature is None else temperature, p if top_p is None else top_p, k)


def _sampling(srv, body):
    defaults = getattr(srv, "default_sampling", (0.0, 1.0))
    return Sampling.from_request({
        "temperature": _number(body, "temperature", defaults[0], 0, 10),
        "top_p": _number(body, "top_p", defaults[1], 0, 1) or 1e-6,
        "top_k": _number(body, "top_k", defaults[2] if len(defaults) > 2 else None, 1, 1 << 20),
        "seed": _number(body, "seed", None, -(2 ** 63), 2 ** 64),
        "steer": _steer(srv, body),
    })


def _number(body, key, default, low, high):
    v = body.get(key)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not low <= v <= high:
        raise ApiError(400, "invalid_request", f"{key} must be a number from {low} to {high}")
    return int(v) if key in ("top_k", "seed") else v


STEERED = "-steered"     # MODEL-steered is the same model with the engine's direction taken out


def _steer(srv, body):
    """The share of the engine's steering direction to take out for this request: 0 unless the request says "steer": true
    (or a number up to 2), or names the model MODEL-steered. "steer": false wins over the name."""
    v = body.get("steer")
    if v is None:
        v = str(body.get("model") or "").endswith(STEERED)
    if isinstance(v, bool):
        v = 1.0 if v else 0.0
    if not isinstance(v, (int, float)) or not 0 <= v <= 2:
        raise ApiError(400, "invalid_request", "steer must be true, false or a number from 0 to 2")
    if v and not getattr(srv.backend, "steers", False):
        raise ApiError(400, "invalid_request", "this server has no steering direction loaded")
    return float(v)


def _parser(adapter):
    """Per-request parser object; adapters without new_parser() are used
    directly (they must then be stateless across requests)."""
    if hasattr(adapter, "new_parser"):
        return adapter.new_parser()
    return adapter


def _encode_effort(adapter, messages, tools, effort):
    """encode(), passing reasoning_effort only when the adapter has the option
    (effort_values); adapters without it ignore the request's effort."""
    values = list(getattr(adapter, "effort_values", None) or ())
    if effort is None or not values:
        return adapter.encode(messages, tools)
    return adapter.encode(messages, tools, reasoning_effort=map_effort(effort, values))


def _anthropic_effort(body):
    """Effort for /v1/messages: output_config.effort; thinking disabled -> the
    adapter's lowest (sent as 'disabled', mapped by map_effort)."""
    if (body.get("thinking") or {}).get("type") == "disabled":
        return "disabled"
    oc = body.get("output_config")
    if isinstance(oc, dict) and isinstance(oc.get("effort"), str):
        return oc["effort"]
    return None


def _anthropic_picture(block):
    """image block -> OpenAI image part; only pictures sent along, never an address to fetch."""
    src = block.get("source") or {}
    if src.get("type") != "base64" or not isinstance(src.get("data"), str):
        raise ApiError(400, "invalid_request_error", "image: only base64 sources are supported")
    return {"type": "image_url", "image_url": {"url": f"data:{src.get('media_type', 'image/png')};base64,{src['data']}"}}


def _content(parts):
    """str pieces and picture parts -> plain string when there is no picture, else a list of parts."""
    if all(isinstance(p, str) for p in parts):
        return "".join(parts)
    return [{"type": "text", "text": p} if isinstance(p, str) else p for p in parts]


def anthropic_to_openai(body, images=False, late_system=False):
    """Anthropic request -> (adapter messages, adapter tools, want_thinking).

    system: string or text blocks. messages: string or block content with
    text / tool_use (assistant) / tool_result (user). tools: input_schema ->
    function parameters.
    """
    messages = []
    system = body.get("system")
    if system is not None:
        if isinstance(system, str):
            messages.append({"role": "system", "content": system})
        elif isinstance(system, list):
            text = "".join(b.get("text", "") for b in system
                           if isinstance(b, dict) and b.get("type") == "text")
            if text:
                messages.append({"role": "system", "content": text})
        else:
            raise ApiError(400, "invalid_request_error",
                            "system: must be a string or a list of text blocks")
    raw = body.get("messages")
    if raw is not None and not isinstance(raw, list):
        raise ApiError(400, "invalid_request_error", "messages: must be an array")
    for m in raw or []:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant", "system"):
            raise ApiError(400, "invalid_request_error",
                            "messages: each turn must be a user, assistant or system object")
        role, content = m["role"], m.get("content")
        if role == "system":                                  # a note between turns (newer Claude Code): text only
            blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
            if not isinstance(blocks, list) or not all(isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str) for b in blocks):
                raise ApiError(400, "invalid_request_error", "messages: a system turn takes text only")
            note = "\n\n".join(b["text"] for b in blocks)
            messages.append({"role": "system", "content": note} if late_system else
                            {"role": "user", "content": f"<system-reminder>\n{note}\n</system-reminder>"})
            continue
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            raise ApiError(400, "invalid_request_error",
                            f"messages[{len(messages)}]: content must be a string or block array")
        texts, tool_calls = [], []
        for b in content:
            if not isinstance(b, dict):
                raise ApiError(400, "invalid_request_error", "content blocks must be objects")
            t = b.get("type")
            if t == "text":
                texts.append(b.get("text", ""))
            elif t == "image" and role == "user" and images:
                texts.append(_anthropic_picture(b))
            elif t in ("thinking", "redacted_thinking"):
                # accepted with any signature; dropped from the prompt (t21)
                continue
            elif t == "tool_use" and role == "assistant":
                tool_calls.append({
                    "id": str(b.get("id") or "toolu_" + uuid.uuid4().hex[:20]),
                    "type": "function",
                    "function": {"name": b.get("name", ""),
                                 "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False)}})
            elif t == "tool_result" and role == "user":
                if texts:
                    messages.append({"role": "user", "content": _content(texts)})
                    texts = []
                c = b.get("content")
                if isinstance(c, list):
                    c = _content([x.get("text", "") if x.get("type") == "text" else _anthropic_picture(x) for x in c
                                  if isinstance(x, dict) and (x.get("type") == "text" or (images and x.get("type") == "image"))])
                    pictures = isinstance(c, list)
                else:
                    pictures = False
                if not isinstance(c, str) and not pictures:
                    c = json.dumps(c, ensure_ascii=False)
                if b.get("is_error"):
                    c = [{"type": "text", "text": "Error: "}, *c] if pictures else "Error: " + c
                messages.append({"role": "tool", "content": c,
                                 "tool_call_id": str(b.get("tool_use_id") or "")})
            else:
                raise ApiError(400, "invalid_request_error",
                               f"unsupported content block type: {t!r} in {role} turn")
        if tool_calls:
            messages.append({"role": "assistant", "content": "".join(texts), "tool_calls": tool_calls})
        elif texts:
            messages.append({"role": role, "content": _content(texts)})
    tools = []
    for t in body.get("tools") or []:
        if not isinstance(t, dict):
            raise ApiError(400, "invalid_request_error", "tools: each entry must be an object")
        if "input_schema" not in t:
            continue   # server tools (type field, no input_schema): skipped (t21)
        if not t.get("name"):
            raise ApiError(400, "invalid_request_error", "tools: each entry needs a name")
        fn = {"name": t["name"]}
        if t.get("description"):
            fn["description"] = t["description"]
        fn["parameters"] = t["input_schema"]
        tools.append({"type": "function", "function": fn})
    thinking = body.get("thinking")
    want_thinking = isinstance(thinking, dict) and thinking.get("type") in ("enabled", "adaptive")
    return messages, tools or None, want_thinking


def anthropic_blocks(completion, want_thinking):
    """adapter final message dict -> Anthropic content blocks."""
    blocks = []
    reasoning = completion.get("reasoning_content")
    if want_thinking and reasoning:
        blocks.append({"type": "thinking", "thinking": reasoning,
                       "signature": THINKING_SIGNATURE})
    content = completion.get("content")
    if content:
        blocks.append({"type": "text", "text": content})
    for tc in completion.get("tool_calls") or []:
        fn = tc.get("function", tc)
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"raw": args}
        tcid = str(tc.get("id") or "")
        if not tcid:
            tcid = "toolu_" + uuid.uuid4().hex[:20]
        elif not tcid.startswith("toolu_"):
            tcid = "toolu_" + tcid
        blocks.append({"type": "tool_use", "id": tcid, "name": fn.get("name", ""), "input": args})
    return blocks


def load_adapter(spec: str):
    mod = importlib.import_module(spec)
    return mod.ADAPTER


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", default="mock", choices=["mock", "pipe"])
    ap.add_argument("--chat", default="mock_chat", help="adapter module name on sys.path")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8082)
    ap.add_argument("--api-key-file", default="", help="file holding the bearer key (never printed)")
    ap.add_argument("--max-tokens", type=int, default=512, help="default max_tokens")
    ap.add_argument("--fit-answers", action="store_true", help="shorten max_tokens to the room left instead of refusing")
    ap.add_argument("--rate", type=float, default=500.0, help="mock backend tokens/second")
    ap.add_argument("--mock-length", type=int, default=4096,
                    help="length of the mock backend's replay sequence")
    ap.add_argument("--engine-cmd", default="",
                    help="persistent engine command line for --backend pipe")
    ap.add_argument("--pipe-batch-size", type=int, default=8,
                    help="engine slot count / max requests per pipe batch")
    ap.add_argument("--pipe-queue", type=int, default=None,
                    help="waiting requests beyond the engine slots (default 4 x batch size); "
                         "429 with Retry-After beyond it")
    ap.add_argument("--pipe-window", type=float, default=0.05,
                    help="seconds to collect waiting requests into a pipe batch")
    ap.add_argument("--pipe-max-positions", type=int, default=131072,
                    help="per-conversation capacity for --backend pipe")
    ap.add_argument("--pipe-draft-width", "--pipe-qwen4-width", dest="pipe_draft_width",
                    type=int, default=None,
                    help="Qwen4 draft width W: admit only if L + max_tokens - 2 + W <= CAPACITY (and L <= CAPACITY)")
    ap.add_argument("--pipe-require-end-reason", action="store_true",
                    help="require '<slot> end stop|length|cancel' (Mistral); default accepts bare end (Qwen4)")
    ap.add_argument("--pipe-cancel", action=argparse.BooleanOptionalAction, default=True,
                    help="send '<slot> cancel' when the engine's first stdout line announces caps cancel (space-separated tokens, e.g. 'caps cancel join'; default on; --no-pipe-cancel disables)")
    ap.add_argument("--pipe-announces", action="store_true",
                    help="the engine prints its caps line when it is loaded, so GET /health can answer 503 loading until then")
    ap.add_argument("--pipe-any-temperature", action="store_true",
                    help="accept requests with a temperature above 0 and answer them greedily, instead of refusing them; the engine cannot sample")
    ap.add_argument("--pipe-samples", action="store_true",
                    help="the engine announces caps sample: pass temperature, top_p, top_k and seed on to it")
    ap.add_argument("--default-temperature", type=float, help="override the adapter's temperature when omitted")
    ap.add_argument("--default-top-p", type=float, help="override the adapter's top-p when omitted")
    ap.add_argument("--monitor", action="store_true", help="answer GET /v1/monitor (needs the API key, if there is one) for monitor/voltamon")
    ap.add_argument("--lifetime", default="", help="with --monitor: the file that adds up tokens and answers over all restarts (default ~/.local/state/voltaire/lifetime.json)")
    a = ap.parse_args(argv)
    if a.host != "127.0.0.1":
        if not a.api_key_file:
            ap.error("non-loopback listeners require --api-key-file")
        if a.monitor:
            ap.error("administrative options require --host 127.0.0.1")
    if a.monitor:                                             # the engine is a child and inherits this
        from monitor import Monitor, weights_name, default_path
        live = os.environ.setdefault("MUSE_LIVE", default_path(a.port))
        import tally
        counter = tally.Tally(a.lifetime or tally.default_path(), live, load_adapter(a.chat).model_id)   # before the old run's file goes
        for old in (live, live + ".count"):                   # an old run's numbers
            try:
                os.unlink(old)
            except OSError:
                pass

    api_key = None
    if a.api_key_file:
        api_key = Path(a.api_key_file).read_text().strip()
        if not api_key:
            ap.error("api key file is empty")  # never print the key itself

    if a.backend == "pipe":
        if not a.engine_cmd:
            ap.error("--backend pipe requires --engine-cmd")
        from backend_pipe import PipeBackend
        backend = PipeBackend(a.engine_cmd, batch_size=a.pipe_batch_size,
                              max_positions=a.pipe_max_positions,
                              batch_window=a.pipe_window,
                              require_end_reason=a.pipe_require_end_reason,
                              draft_width=a.pipe_draft_width,
                              cancel_line=a.pipe_cancel,
                              queue_size=a.pipe_queue,
                              greedy_only=not a.pipe_any_temperature,
                              samples=a.pipe_samples)
        backend_desc = f"pipe batch={a.pipe_batch_size} window={a.pipe_window:g}s"
    else:
        backend = MockBackend({"default": [(i % 26) + 1 for i in range(a.mock_length)]}, rate=a.rate)
        backend_desc = f"mock {a.rate} tok/s"
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.chat = load_adapter(a.chat)
    srv.backend = backend
    srv.monitor = Monitor(backend, srv.chat, live, weights=weights_name(a.engine_cmd), tally=counter) if a.monitor else None
    srv.tally = counter if a.monitor else None
    srv.api_key = api_key
    srv.default_max_tokens = a.max_tokens
    srv.fit_answers = a.fit_answers
    srv.default_sampling = _sampling_defaults(srv.chat, a.backend == "pipe" and a.pipe_samples,
                                              a.default_temperature, a.default_top_p)
    srv.engine_announces = a.pipe_announces and hasattr(backend, "health")
    print(f"listening on http://{a.host}:{a.port} (model {srv.chat.model_id}, "
          f"backend {backend_desc}, auth {'on' if api_key else 'off'})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
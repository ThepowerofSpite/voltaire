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
import sys
import threading
import time
import traceback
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


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "voltaflow-serve/0.1"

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

    def _release_lease(self):
        if self._lease:
            pool, ticket = self._lease
            self._lease = None
            pool.release(ticket)

    def _requested_tier(self, body):
        """Optional explicit context tier from body.context_tier, X-VoltaFlow-Tier, or model:tier."""
        from backend_pipe import parse_tier_spec
        raw = body.get("context_tier")
        if raw is None:
            raw = self.headers.get("X-VoltaFlow-Tier")
        if raw is None:
            model = body.get("model")
            if isinstance(model, str) and ":" in model:
                _, suffix = model.rsplit(":", 1)
                suffix = suffix.split("@", 1)[0]
                if suffix.lower() == "auto" or suffix[:-1].isdigit() or suffix.isdigit():
                    raw = suffix
        try:
            return parse_tier_spec(raw)
        except ValueError as e:
            raise ApiError(400, "invalid_request", str(e))

    def _requested_role(self, body):
        """Optional slot role from body.slot_role / agent_role / role, X-VoltaFlow-Role, or model@role."""
        from backend_pipe import normalize_role
        raw = body.get("slot_role")
        if raw is None:
            raw = body.get("agent_role")
        if raw is None:
            raw = body.get("role")
        if raw is None:
            raw = self.headers.get("X-VoltaFlow-Role")
        if raw is None:
            model = body.get("model")
            if isinstance(model, str) and "@" in model:
                _, suffix = model.rsplit("@", 1)
                raw = suffix.split(":", 1)[0]
        try:
            return normalize_role(raw)
        except ValueError as e:
            raise ApiError(400, "invalid_request", str(e))

    # ---- routes -----------------------------------------------------------
    def do_GET(self):
        if self.path.split("?")[0] == "/health":
            srv = self.server
            mgr = getattr(srv, "engine_manager", None)
            ready = (not mgr or not (mgr.switching or mgr.unavailable)) and getattr(srv.backend, "ready", lambda: True)()
            self._send_json(200 if ready else 503, {"ready": ready})
            return
        try:
            self._authorized()
            if self.path.split("?")[0] == "/v1/models":
                pool = getattr(self.server, "agent_pool", None)
                wait = getattr(self.server.backend, "wait_caps", None)
                if wait and (pool is None or pool.steers is None):
                    wait()   # a starting engine has not yet said whether it steers or takes pictures
                steers = getattr(self.server.backend, "steers", False)
                if pool:
                    # A layout change reloads the same weights. Helpers must see
                    # the model's capabilities during that reload, too.
                    pool.steers = bool(pool.steers or steers)
                    steers = pool.steers
                cap = self.server.backend.capacity()
                now = int(time.time())
                base_entry = {
                    "id": self.server.chat.model_id, "object": "model",
                    "created": now, "owned_by": "voltaflow",
                    # names follow vLLM (max_model_len) and OpenRouter
                    # (context_length) by convention, see README
                    "context_length": cap.max_positions,
                    "max_model_len": cap.max_positions,
                    "max_output_tokens": self.server.default_max_tokens,
                }
                if pool:
                    base_entry.update(pool.metadata())
                efforts = list(getattr(self.server.chat, "effort_values", None) or ())
                if efforts:
                    base_entry["reasoning_efforts"] = efforts
                    base_entry["reasoning_effort_default"] = "high" if "high" in efforts else efforts[0]
                # pictures: the same test the request paths use (allow_images), so a
                # client can tell before it sends one
                chat = self.server.chat
                # an adapter that takes pictures only through a worker (Qwen4) sees nothing without one
                base_entry["input_modalities"] = ["text", "image"] if (
                    getattr(chat, "vision_client", None) is not None
                    or (hasattr(chat, "encode_multimodal") and not hasattr(chat, "vision_client"))) else ["text"]
                mgr = getattr(self.server, "engine_manager", None)
                if mgr is not None:
                    base_entry["engine_profile"] = mgr.active_id
                    base_entry["engine_profiles"] = mgr.summary()
                    vram = mgr.vram_info(self.server.backend)
                    if vram:
                        base_entry.update(vram)
                data = [base_entry]
                if steers:         # MODEL-steered: the same engine with its direction taken out
                    data.append({**base_entry, "id": base_entry["id"] + STEERED})
                if hasattr(self.server.backend, "slot_summary"):
                    base_entry["slots"] = self.server.backend.slot_summary()
                    base_entry["slot_roles"] = self.server.backend.role_summary()
                    base_entry["slot_layout"] = self.server.backend.layout_spec
                if hasattr(self.server.backend, "tier_summary"):
                    tiers = self.server.backend.tier_summary()
                    base_entry["context_tiers"] = tiers
                    if len(tiers) > 1:
                        for t in tiers:
                            alias = dict(base_entry)
                            alias["id"] = f"{self.server.chat.model_id}:{t['label']}"
                            alias["context_length"] = t["capacity"]
                            alias["max_model_len"] = t["capacity"]
                            alias["tier_slots"] = t["slots"]
                            alias["tier_free"] = t["free"]
                            data.append(alias)
                self._send_json(200, {"object": "list", "data": data})
            elif self.path.split("?")[0] == "/v1/monitor" and getattr(self.server, "monitor", None):
                ask = self.path.partition("?")[2]
                view = self.server.monitor.snapshot(text="text=0" not in ask, chip="map=1" in ask, cores="cores=1" in ask)
                pool = getattr(self.server, "agent_pool", None)
                if pool:
                    view["waiting"] += len(pool.waiting)
                    view["cache_slots"] = self.server.backend.slot_caps
                    if pool.shared:
                        with pool.condition:
                            view["kv_pool"] = dict(shared_tokens=pool.shared, lanes=pool.lanes,
                                                   active_grants=[pool.cost(n) for n in pool.running.values()])
                self._send_json(200, view)
            elif self.path.split("?")[0] == "/v1/engine":
                mgr = getattr(self.server, "engine_manager", None)
                slots = self.server.backend.slot_summary() if hasattr(self.server.backend, "slot_summary") else []
                roles = self.server.backend.role_summary() if hasattr(self.server.backend, "role_summary") else []
                layout = getattr(self.server.backend, "layout_spec", "")
                if mgr is None:
                    self._send_json(200, {
                        "active": None,
                        "switching": False,
                        "model": self.server.chat.model_id,
                        "slot_layout": layout,
                        "slots": slots,
                        "slot_roles": roles,
                        "profiles": [],
                    })
                else:
                    out = {
                        "active": mgr.active_id,
                        "switching": mgr.switching,
                        "model": self.server.chat.model_id,
                        "slot_layout": layout,
                        "slots": slots,
                        "slot_roles": roles,
                        "profiles": mgr.summary(),
                    }
                    out.update(mgr.vram_info(self.server.backend))
                    self._send_json(200, out)
            else:
                self._send_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
        except ApiError as e:
            self._send_json(e.status, {"error": {"message": e.message, "type": e.code}},
                            e.headers)

    def do_POST(self):
        path = self.path.split("?")[0]
        if path == "/v1/engine/switch":
            try:
                if not getattr(self.server, "allow_switch", False) or self.client_address[0] != "127.0.0.1":
                    self.close_connection = True
                    raise ApiError(403, "forbidden", "local switching disabled")
                self._authorized()
                body = self._read_body()
                self._switch_engine(body)
            except ApiError as e:
                self._send_json(e.status, {"error": {"message": e.message, "type": e.code}},
                                e.headers)
            except Exception as e:
                traceback.print_exc()
                self._send_json(500, {"error": {"message": str(e), "type": "server_error"}})
            return
        anthropic = path in ("/v1/messages", "/v1/messages/count_tokens")
        if not anthropic and path != "/v1/chat/completions":
            self._send_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
            return
        self._lease = None
        self._vision_lock = None
        out, rec, failed = self.wfile, None, None
        try:
            self._authorized()
            body = self._read_body()
            self._rec = None
            if getattr(self.server, "recorder", None) and path != "/v1/messages/count_tokens":
                rec = self._rec = self.server.recorder.begin(path, body, self.headers)   # after the key was checked; it is not kept
                self.wfile = rec.tee(out)
            if path == "/v1/chat/completions":
                self._chat(body)
            elif path == "/v1/messages":
                self._messages(body)
            else:
                self._count_tokens(body)
        except ApiError as e:
            failed = f"{e.status} {e.code}: {e.message}"
            if anthropic:
                self._send_json(e.status, {"type": "error",
                                           "error": {"type": e.code, "message": e.message}},
                                e.headers)
            else:
                self._send_json(e.status, {"error": {"message": e.message, "type": e.code}},
                                e.headers)
        except Exception:
            traceback.print_exc()   # stderr only, no bodies
            code = "api_error" if anthropic else "server_error"
            msg = "Internal server error" if anthropic else "internal error"
            if anthropic:
                self._send_json(500, {"type": "error", "error": {"type": code, "message": msg}})
            else:
                self._send_json(500, {"error": {"message": msg, "type": code}})
            failed = "500 internal error (see the server's stderr)"
        finally:
            if self._vision_lock:
                self._vision_lock.release()
            self._release_lease()
            self.wfile, self._rec = out, None
            if rec is not None:
                try:
                    rec.end(failed)
                except Exception:
                    traceback.print_exc()

    def _tap(self, stream, prompt_ids):
        """The stream of token ids as it is, counted for /v1/monitor and copied for --record when those are on."""
        srv, rec = self.server, getattr(self, "_rec", None)
        model = getattr(srv.chat, "model_id", "?")
        if getattr(srv, "meter", None) is not None:
            stream = srv.meter.tap(stream, len(prompt_ids), model)
        if rec is not None:
            rec.chat = type(srv.chat).__module__          # the adapter replay.py needs to read the ids again
            stream = rec.tap(stream, prompt_ids, model)
        return stream

    def _switch_engine(self, body):
        mgr = getattr(self.server, "engine_manager", None)
        if mgr is None:
            raise ApiError(400, "invalid_request", "server has no switchable engine configured")
        pid = body.get("profile")
        if pid is None or (isinstance(pid, str) and not pid.strip()):
            pid = mgr.active_id
        elif not isinstance(pid, str):
            raise ApiError(400, "invalid_request", "'profile' must be a string")
        slot_caps = body.get("slot_caps")
        if slot_caps is None:
            slot_caps = body.get("slots")
        draft_width = body.get("draft_width")
        force = bool(body.get("force", False))
        pool = getattr(self.server, "agent_pool", None)
        if pool:
            res = pool.manual_switch(self.server, pid.strip(), slot_caps, draft_width)
        else:
            res = mgr.switch(self.server, pid.strip(), slot_caps=slot_caps,
                             draft_width=draft_width, force=force)
        self._send_json(200, res)

    def _check_available(self, adapter):
        mgr = getattr(self.server, "engine_manager", None)
        if mgr and (mgr.switching or mgr.unavailable or adapter is not self.server.chat):
            raise ApiError(503, "unavailable", "engine unavailable or changing, retry later")

    def _encode(self, adapter, messages, tools, effort):
        self._check_available(adapter)
        self._adapter = adapter
        client = getattr(adapter, "vision_client", None)
        if client:
            from chat_qwen4 import _extract_images
            if _extract_images(messages):
                if not client.reservation.acquire(blocking=False):
                    raise ApiError(429, "busy", "another image request is in progress")
                self._vision_lock = client.reservation
                if getattr(self.server.backend, "vision_busy", lambda: False)():
                    raise ApiError(429, "busy", "previous image request is finishing")
        return _encode_effort(adapter, messages, tools, effort)

    def _admit(self, body, prompt_len, max_new, min_tier):
        srv = self.server
        backend = srv.backend
        self._check_available(self._adapter)
        pool = getattr(srv, "agent_pool", None)
        if not pool:
            return backend, max_new
        ticket, backend, max_new = pool.acquire(srv, body, prompt_len, max_new, min_tier)
        self._lease = pool, ticket
        if (body.get("steer") or str(body.get("model", "")).endswith(STEERED)) and hasattr(backend, "wait_caps"):
            backend.wait_caps(120)
        return backend, max_new

    def _chat(self, body):
        srv = self.server
        adapter = srv.chat
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ApiError(400, "invalid_request", "messages must be a non-empty array")
        tools = _effective_tools(body.get("tools"), body.get("tool_choice"))
        try:
            prompt_ids = self._encode(adapter, messages, tools,
                                        body.get("reasoning_effort"))
        except ValueError as e:
            raise ApiError(400, "invalid_request", str(e))
        max_new = body.get("max_tokens", body.get("max_completion_tokens"))
        if max_new is None:
            max_new = srv.default_max_tokens
        if isinstance(max_new, bool) or not isinstance(max_new, int) or max_new < 1:
            raise ApiError(400, "invalid_request", "max_tokens must be a positive integer")
        try:
            sampling = Sampling.from_request({
                "temperature": body.get("temperature"),
                "top_p": body.get("top_p"),
                "seed": body.get("seed"),
            })
        except ValueError as e:
            raise ApiError(400, "invalid_request", str(e))
        stop = body.get("stop") or []
        if isinstance(stop, str):
            stop = [stop]
        stop_ids = list(adapter.stop_ids) + adapter.stop_to_ids(stop)

        min_tier = self._requested_tier(body)
        want_role = self._requested_role(body)
        backend, max_new = self._admit(body, len(prompt_ids), max_new, min_tier)
        cap = backend.capacity()
        if backend.active() >= cap.max_conversations:
            raise ApiError(429, "rate_limit_exceeded", "server busy: no conversation slot free",
                           headers=_RETRY_AFTER)
        max_new = _fit(srv, backend, len(prompt_ids), max_new, min_tier, want_role)
        if hasattr(backend, "allows_positions"):
            kw = {}
            if min_tier is not None:
                kw["min_tier"] = min_tier
            if want_role:
                kw["role"] = want_role
            try:
                pos_ok = backend.allows_positions(len(prompt_ids), max_new, **kw)
            except TypeError:
                kw.pop("role", None)
                pos_ok = backend.allows_positions(len(prompt_ids), max_new, **kw)
        else:
            pos_ok = len(prompt_ids) + max_new <= cap.max_positions
        if not pos_ok:
            if hasattr(backend, "position_error"):
                kw = {}
                if min_tier is not None:
                    kw["min_tier"] = min_tier
                if want_role:
                    kw["role"] = want_role
                try:
                    msg = backend.position_error(len(prompt_ids), max_new, **kw)
                except TypeError:
                    kw.pop("role", None)
                    msg = backend.position_error(len(prompt_ids), max_new, **kw)
            else:
                msg = f"prompt ({len(prompt_ids)}) + max_tokens ({max_new}) exceeds {cap.max_positions} positions"
            raise ApiError(400, "exceed_context_size_error", msg + OVERFLOW)

        # backend key is always server-generated: a client-chosen conversation_id
        # must not collide two clients or let one cancel the other (audit 2)
        conv = uuid.uuid4().hex
        sampling.steer = _steer(srv, body)
        try:
            skw = {}
            if min_tier is not None:
                skw["min_tier"] = min_tier
            if want_role:
                skw["role"] = want_role
            try:
                stream = backend.start(conv, prompt_ids, sampling, max_new, stop_ids, **skw)
            except TypeError:
                skw.pop("role", None)
                stream = backend.start(conv, prompt_ids, sampling, max_new, stop_ids, **skw)
        except CapacityExceeded as e:
            raise ApiError(429, "rate_limit_exceeded", str(e), headers=_RETRY_AFTER)
        stream = self._tap(stream, prompt_ids)
        parser = _parser(adapter, prompt_ids)
        try:
            if body.get("stream"):
                self._stream(stream, parser, backend, conv, prompt_ids, max_new, body)
            else:
                self._complete(stream, parser, prompt_ids, max_new)
        finally:
            stream.close()
            self._release_lease()

    # ---- non-streaming ----------------------------------------------------
    def _complete(self, stream, adapter, prompt_ids, max_new):
        ids = []
        try:
            for tid in stream:
                ids.append(tid)
        except Cancelled:
            stream.close()
            self._release_lease()
            self._send_json(499, {"error": {"message": "cancelled", "type": "cancelled"}})
            return
        stopped_by = getattr(stream, "stopped_by", None)
        end_reason = getattr(stream, "end_reason", None)
        stream.close()
        self._release_lease()
        completion = adapter.final(ids)   # may set adapter.saw_tool
        # Normalize flat adapter tool_calls ({name, arguments}) to standard OpenAI shape
        # ({id, index, type: "function", function: {name, arguments: json_str}}) for /v1/chat/completions.
        if isinstance(completion, dict) and completion.get("tool_calls"):
            norm_tcs = []
            for idx, tc in enumerate(completion["tool_calls"]):
                if isinstance(tc, dict) and "function" in tc:
                    norm_tcs.append(tc)
                elif isinstance(tc, dict):
                    raw_args = tc.get("arguments", {})
                    args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
                    norm_tcs.append({
                        "id": str(tc.get("id") or f"call_{idx}"),
                        "index": int(tc.get("index", idx)),
                        "type": "function",
                        "function": {"name": str(tc.get("name", "")), "arguments": args_str},
                    })
            completion = {**completion, "tool_calls": norm_tcs}
        # a stop id that fired counts as a stop even if it arrived exactly at
        # the cap (the backend checks stops before max_new); an engine end
        # reason of 'length' (ran out of positions below max_tokens) is length
        if stopped_by is not None:
            finish = "tool_calls" if adapter.saw_tool else "stop"
        elif end_reason == "length" or len(ids) >= max_new:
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
            for tid in stream:
                ids.append(tid)
                delta = adapter.feed(tid)
                emitted += 1
                if delta:
                    emit({"id": cid, "object": "chat.completion.chunk",
                          "created": created, "model": adapter.model_id,
                          "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
            if hasattr(adapter, "flush"):
                tail_delta = adapter.flush()
                if tail_delta:
                    emit({"id": cid, "object": "chat.completion.chunk",
                          "created": created, "model": adapter.model_id,
                          "choices": [{"index": 0, "delta": tail_delta, "finish_reason": None}]})
            stopped_by = getattr(stream, "stopped_by", None)
            end_reason = getattr(stream, "end_reason", None)
            stream.close()
            self._release_lease()
            adapter.final(ids)   # may set adapter.saw_tool, as in _complete
            if stopped_by is not None:
                finish = "tool_calls" if adapter.saw_tool else "stop"
            elif end_reason == "length" or emitted >= max_new:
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
        adapter = srv.chat
        raw_mt = body.get("max_tokens")
        if isinstance(raw_mt, bool) or not isinstance(raw_mt, int) or raw_mt < 1:
            raise ApiError(400, "invalid_request_error", "max_tokens: field required, positive integer")
        messages, tools, want_thinking = anthropic_to_openai(
            body, allow_images=(hasattr(adapter, "encode_multimodal") or getattr(adapter, "vision_client", None) is not None))
        if not messages:
            raise ApiError(400, "invalid_request_error", "messages: field required, non-empty array")
        tools = _anthropic_tool_choice(body.get("tool_choice"), tools)
        try:
            prompt_ids = self._encode(adapter, messages, tools, _anthropic_effort(body))
        except ValueError as e:
            raise ApiError(400, "invalid_request_error", str(e))
        max_new = raw_mt
        try:
            sampling = Sampling.from_request({
                "temperature": body.get("temperature"),
                "top_p": body.get("top_p"),
                "seed": body.get("seed"),
            })
        except ValueError as e:
            raise ApiError(400, "invalid_request_error", str(e))
        stop = body.get("stop_sequences") or []
        if isinstance(stop, str):
            stop = [stop]
        stop_ids = list(adapter.stop_ids) + adapter.stop_to_ids(stop)
        stop_map = {}
        for s in stop:
            for sid in adapter.stop_to_ids([s]):
                stop_map.setdefault(sid, s)

        min_tier = self._requested_tier(body)
        want_role = self._requested_role(body)
        backend, max_new = self._admit(body, len(prompt_ids), max_new, min_tier)
        cap = backend.capacity()
        if backend.active() >= cap.max_conversations:
            raise ApiError(429, "rate_limit_error", "server busy: no conversation slot free",
                           headers=_RETRY_AFTER)
        max_new = _fit(srv, backend, len(prompt_ids), max_new, min_tier, want_role)
        if hasattr(backend, "allows_positions"):
            kw = {}
            if min_tier is not None:
                kw["min_tier"] = min_tier
            if want_role:
                kw["role"] = want_role
            try:
                pos_ok = backend.allows_positions(len(prompt_ids), max_new, **kw)
            except TypeError:
                kw.pop("role", None)
                pos_ok = backend.allows_positions(len(prompt_ids), max_new, **kw)
        else:
            pos_ok = len(prompt_ids) + max_new <= cap.max_positions
        if not pos_ok:
            if hasattr(backend, "position_error"):
                kw = {}
                if min_tier is not None:
                    kw["min_tier"] = min_tier
                if want_role:
                    kw["role"] = want_role
                try:
                    msg = backend.position_error(len(prompt_ids), max_new, **kw)
                except TypeError:
                    kw.pop("role", None)
                    msg = backend.position_error(len(prompt_ids), max_new, **kw)
            else:
                msg = f"prompt ({len(prompt_ids)}) + max_tokens ({max_new}) exceeds {cap.max_positions} positions"
            raise ApiError(400, "invalid_request_error", "prompt is too long: " + msg)   # Anthropic's words: Claude Code shortens the chat on them

        # backend key is always server-generated (audit 2), as in _chat
        conv = uuid.uuid4().hex
        sampling.steer = _steer(srv, body)
        try:
            skw = {}
            if min_tier is not None:
                skw["min_tier"] = min_tier
            if want_role:
                skw["role"] = want_role
            try:
                stream = backend.start(conv, prompt_ids, sampling, max_new, stop_ids, **skw)
            except TypeError:
                skw.pop("role", None)
                stream = backend.start(conv, prompt_ids, sampling, max_new, stop_ids, **skw)
        except CapacityExceeded as e:
            raise ApiError(429, "rate_limit_error", str(e), headers=_RETRY_AFTER)
        stream = self._tap(stream, prompt_ids)
        parser = _parser(adapter, prompt_ids)
        try:
            if body.get("stream"):
                self._messages_stream(stream, parser, backend, conv, prompt_ids, max_new,
                                      want_thinking, stop_map)
            else:
                self._messages_complete(stream, parser, prompt_ids, max_new, want_thinking, stop_map)
        finally:
            stream.close()
            self._release_lease()

    def _count_tokens(self, body):
        adapter = self.server.chat
        messages, tools, _ = anthropic_to_openai(
            body, allow_images=(hasattr(adapter, "encode_multimodal") or getattr(adapter, "vision_client", None) is not None))
        if not messages:
            raise ApiError(400, "invalid_request_error", "messages: field required, non-empty array")
        tools = _anthropic_tool_choice(body.get("tool_choice"), tools)
        try:
            ids = self._encode(adapter, messages, tools, _anthropic_effort(body))
        except ValueError as e:
            raise ApiError(400, "invalid_request_error", str(e))
        self._send_json(200, {"input_tokens": len(ids)})

    def _messages_complete(self, stream, adapter, prompt_ids, max_new, want_thinking, stop_map):
        ids = []
        try:
            for tid in stream:
                ids.append(tid)
        except Cancelled:
            stream.close()
            self._release_lease()
            self._send_json(499, {"type": "error", "error": {"type": "api_error", "message": "cancelled"}})
            return
        stream.close()
        self._release_lease()
        completion = adapter.final(ids)   # may set adapter.saw_tool
        # Normalize flat adapter tool_calls ({name, arguments}) to standard OpenAI shape
        # ({id, index, type: "function", function: {name, arguments: json_str}}) for /v1/chat/completions.
        if isinstance(completion, dict) and completion.get("tool_calls"):
            norm_tcs = []
            for idx, tc in enumerate(completion["tool_calls"]):
                if isinstance(tc, dict) and "function" in tc:
                    norm_tcs.append(tc)
                elif isinstance(tc, dict):
                    raw_args = tc.get("arguments", {})
                    args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
                    norm_tcs.append({
                        "id": str(tc.get("id") or f"call_{idx}"),
                        "index": int(tc.get("index", idx)),
                        "type": "function",
                        "function": {"name": str(tc.get("name", "")), "arguments": args_str},
                    })
            completion = {**completion, "tool_calls": norm_tcs}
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
            def _emit_msg_delta(delta):
                if not delta:
                    return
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

            for tid in stream:
                ids.append(tid)
                delta = adapter.feed(tid)
                emitted += 1
                _emit_msg_delta(delta)
            if hasattr(adapter, "flush"):
                _emit_msg_delta(adapter.flush())
            close_block()
            stream.close()
            self._release_lease()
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


# Ends every "too long for the slot" refusal. Coding tools know a full chat by its wording, not by the error type, and
# shorten the chat and ask again only then; these are llama.cpp's words, which Pi, opencode and others look for.
OVERFLOW = ": the request exceeds the available context size, reduce the length of the messages"

STEERED = "-steered"     # MODEL-steered is the same model with the engine's direction taken out


def _steer(srv, body):
    """The share of the engine's steering direction to take out for this request: 0 unless the request says "steer": true
    (or a number up to 2), or names the model MODEL-steered. "steer": false wins over the name. Same rule as the Muse server."""
    v = body.get("steer")
    if v is None:
        v = isinstance(body.get("model"), str) and body["model"].split(":")[0].split("@")[0].endswith(STEERED)
    if isinstance(v, bool):
        v = 1.0 if v else 0.0
    if not isinstance(v, (int, float)) or not 0 <= v <= 2:
        raise ApiError(400, "invalid_request", "steer must be true, false or a number from 0 to 2")
    if v and not getattr(srv.backend, "steers", False):
        raise ApiError(400, "invalid_request", "this server has no steering direction loaded")
    return float(v)


def _fit(srv, backend, prompt_len, max_new, min_tier, role):
    """--fit-answers: an answer may be as long as the room left, instead of a refusal when prompt + max_tokens is too much.
    Coding tools ask for tens of thousands of tokens every time; refusing would lock them out of the end of the memory."""
    if not getattr(srv, "fit_answers", False):
        return max_new
    if hasattr(backend, "fit_max_new"):
        return backend.fit_max_new(prompt_len, max_new, min_tier=min_tier, role=role)
    room = backend.capacity().max_positions - prompt_len
    return min(max_new, room) if room > 0 else max_new


def _parser(adapter, prompt_ids=None):
    """Per-request parser object; adapters without new_parser() are used
    directly (they must then be stateless across requests)."""
    if prompt_ids is not None and hasattr(adapter, "parser_for_prompt"):
        return adapter.parser_for_prompt(prompt_ids)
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


def anthropic_to_openai(body, allow_images: bool = False):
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
        if isinstance(m, dict) and m.get("role") in ("system", "developer"):
            # Claude Code (2.1.x) puts later instructions between the turns as system turns. Kept in their place, as text:
            # a server that refuses them makes Claude Code send every first request twice.
            c = m.get("content")
            if isinstance(c, list) and all(isinstance(b, dict) and b.get("type") == "text" for b in c):
                c = "".join(b.get("text", "") for b in c)
            if not isinstance(c, str):
                raise ApiError(400, "invalid_request_error", "messages: a system turn must be a string or a list of text blocks")
            if c:
                messages.append({"role": "system", "content": c})
            continue
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            raise ApiError(400, "invalid_request_error",
                            "messages: each turn must be a user, assistant or system object")
        role, content = m["role"], m.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            raise ApiError(400, "invalid_request_error",
                            f"messages[{len(messages)}]: content must be a string or block array")
        texts, tool_calls, multimodal = [], [], []
        has_image = False
        for b in content:
            if not isinstance(b, dict):
                raise ApiError(400, "invalid_request_error", "content blocks must be objects")
            t = b.get("type")
            if t == "text":
                txt = b.get("text", "")
                texts.append(txt)
                multimodal.append({"type": "text", "text": txt})
            elif t == "image" and role == "user" and allow_images:
                src = b.get("source") or {}
                if src.get("type") == "base64" and src.get("data"):
                    media = src.get("media_type") or "image/png"
                    url = f"data:{media};base64,{src['data']}"
                elif src.get("type") == "url" and src.get("url"):
                    url = src["url"]
                else:
                    raise ApiError(400, "invalid_request_error", "image block needs base64 or url source")
                has_image = True
                multimodal.append({"type": "image_url", "image_url": {"url": url}})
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
                if has_image:
                    messages.append({"role": "user", "content": multimodal})
                    multimodal, texts, has_image = [], [], False
                elif texts:
                    messages.append({"role": "user", "content": "".join(texts)})
                    texts, multimodal = [], []
                c = b.get("content")
                if isinstance(c, list):
                    c = "".join(x.get("text", "") for x in c
                                if isinstance(x, dict) and x.get("type") == "text")
                if not isinstance(c, str):
                    c = json.dumps(c, ensure_ascii=False)
                if b.get("is_error"):
                    c = "Error: " + c
                messages.append({"role": "tool", "content": c,
                                 "tool_call_id": str(b.get("tool_use_id") or "")})
            else:
                raise ApiError(400, "invalid_request_error",
                               f"unsupported content block type: {t!r} in {role} turn")
        if tool_calls:
            messages.append({"role": "assistant", "content": "".join(texts), "tool_calls": tool_calls})
        elif has_image:
            messages.append({"role": role, "content": multimodal})
        elif texts:
            messages.append({"role": role, "content": "".join(texts)})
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


def load_adapter(spec: str, model_id_override: str | None = None, vision_client=None):
    mod = importlib.import_module(spec)
    adapter = mod.ADAPTER
    need_copy = bool(model_id_override and getattr(adapter, "model_id", None) != model_id_override) or (vision_client is not None)
    if need_copy:
        import copy
        adapter = copy.copy(adapter)
        if model_id_override:
            adapter.model_id = model_id_override
        if vision_client is not None and hasattr(adapter, "vision_client"):
            adapter.vision_client = vision_client
    return adapter


def _vision_worker_cmd(cfg: dict):
    """The picture worker's command line, made from "bundle" (the folder with the vision weights) when "worker_cmd" is empty:
    this Python (or "python": the worker needs torch, which the server does not), the worker beside this file, and the profile's own pictures file. Without a bundle folder there is no worker,
    the server says so once, and /v1/models lists text only, so a client knows before it sends a picture.
    "mode": "synthetic" needs no bundle and no card (for tests)."""
    bundle, mode = str(cfg.get("bundle") or ""), str(cfg.get("mode") or "stream")
    if not cfg.get("pictures"):
        return None
    if mode != "synthetic":
        if not bundle:
            print("[vision] off: the profiles file names neither vision.worker_cmd nor vision.bundle", flush=True)
            return None
        if not Path(bundle).is_dir():
            print(f"[vision] off: vision.bundle {bundle} is not a folder on this machine", flush=True)
            return None
    cmd = [str(cfg.get("python") or sys.executable), str(Path(__file__).resolve().parent / "qwen4_vision_worker.py"), "--pictures", str(cfg["pictures"]),
           "--slots", str(int(cfg.get("slots", 16))), "--mode", mode, "--device", str(cfg.get("device") or "cuda:0")]
    return cmd + (["--bundle", bundle] if bundle else [])


class EngineManager:
    """Hot-swappable engine profile & dynamic slot/role layout manager."""

    def __init__(self, profiles: list[dict], default_id: str | None = None, vision_cfg: dict | None = None):
        if not profiles:
            raise ValueError("profiles list cannot be empty")
        self._profiles: dict[str, dict] = {}
        self._order: list[str] = []
        for p in profiles:
            pid = str(p["id"]).strip()
            if not pid or pid in self._profiles:
                raise ValueError(f"invalid or duplicate profile id: {pid!r}")
            self._profiles[pid] = dict(p)
            self._order.append(pid)
        self.active_id: str = default_id or self._order[0]
        if self.active_id not in self._profiles:
            raise ValueError(f"unknown default profile {self.active_id!r}")
        self._vision_cfg: dict | None = dict(vision_cfg) if vision_cfg else None
        self._vision_client = None
        self._vision_pictures: str | None = None
        if self._vision_cfg and self._vision_cfg.get("enabled", True):
            pic = self._vision_cfg.get("pictures")
            if pic:
                from qwen4_vision_worker import ensure_pictures_file
                ensure_pictures_file(Path(pic), slots=int(self._vision_cfg.get("slots", 16)))
                self._vision_pictures = str(pic)
            wcmd = self._vision_cfg.get("worker_cmd") or _vision_worker_cmd(self._vision_cfg)
            if wcmd:
                from qwen4_vision_worker import VisionWorkerClient
                self._vision_client = VisionWorkerClient(wcmd)
        self._active_slot_caps: list[int] | None = None
        self._active_slot_roles: list[str] | None = None
        self._active_draft_width: int | None = None
        self._lock = threading.Lock()
        self.switching = False
        self.unavailable = False

    def _profile_vram_base(self, cfg: dict) -> float | None:
        if cfg.get("vram_base_mib") is not None:
            return float(cfg["vram_base_mib"])
        pid = str(cfg.get("id", "")).lower()
        if "lamq" in pid:
            return 8680.0
        if "q4" in pid:
            return 10850.0
        return None

    def _profile_vram_budget(self, cfg: dict) -> float:
        return float(cfg.get("vram_budget_mib", 15600.0))

    def vram_info(self, backend) -> dict:
        cfg = self._profiles.get(self.active_id, {})
        if cfg.get("kv_pool_tokens"):
            # The virtual address ranges have no fixed VRAM cost.
            return {"cache_pool_tokens": cfg["kv_pool_tokens"]}
        base = self._profile_vram_base(cfg)
        caps = getattr(backend, "slot_caps", None)
        if base is None or not caps:
            return {}
        from backend_pipe import estimate_vram_mib
        est = round(estimate_vram_mib(caps, base, float(cfg.get("kv_mib_per_k", 5.271))), 1)
        budget = round(self._profile_vram_budget(cfg), 1)
        return {"vram_est_mib": est, "vram_budget_mib": budget}

    def _check_vram(self, cfg: dict, caps: list[int], force: bool) -> float | None:
        base = self._profile_vram_base(cfg)
        if base is None:
            return None
        from backend_pipe import estimate_vram_mib, format_slot_layout
        est = estimate_vram_mib(caps, base, float(cfg.get("kv_mib_per_k", 5.271)))
        budget = self._profile_vram_budget(cfg)
        if est > budget and not force:
            hint = ""
            for oid in self._order:
                if oid == cfg["id"]:
                    continue
                ob = self._profile_vram_base(self._profiles[oid])
                if ob is not None:
                    oest = estimate_vram_mib(caps, ob, float(self._profiles[oid].get("kv_mib_per_k", 5.271)))
                    if oest <= self._profile_vram_budget(self._profiles[oid]):
                        hint = f" Switch to '{oid}' (~{oest:.0f} MiB/card) or reduce slots/context."
                        break
            raise ApiError(
                400, "vram_budget_exceeded",
                f"layout {format_slot_layout(caps)} needs ~{est:.0f} MiB/card on '{cfg['id']}', "
                f"exceeding 16 GB V100 budget ({budget:.0f} MiB/card).{hint}"
            )
        return round(est, 1)

    def _build(self, cfg: dict, slot_caps_override=None, draft_width_override=None, force: bool = False, *, preflight=False, require_ready=False):
        from backend_pipe import (
            PipeBackend, format_slot_layout, parse_slot_layout, rewrite_serve_cmd,
        )
        kind = cfg.get("backend", "pipe")
        chat = load_adapter(cfg.get("chat", "chat_qwen4"), cfg.get("model_id"),
                            vision_client=self._vision_client)
        max_tokens = int(cfg.get("max_tokens", 512))
        raw_slots = slot_caps_override if slot_caps_override is not None else cfg.get("slot_caps")
        if cfg.get("kv_pool_tokens") and (slot_caps_override is not None or draft_width_override is not None):
            raise ApiError(400, "invalid_request", "Native cache configuration is fixed at launch")
        dw = draft_width_override if draft_width_override is not None else cfg.get("draft_width")
        if dw is not None and (type(dw) is not int or not 1 <= dw <= 8):
            raise ApiError(400, "invalid_request", "draft_width must be an integer from 1 to 8")
        caps = roles = None
        if raw_slots is not None and raw_slots != "":
            try:
                caps, roles = parse_slot_layout(raw_slots)
            except ValueError as e:
                raise ApiError(400, "invalid_request", str(e))
            self._check_vram(cfg, caps, force=force)
        if kind == "pipe":
            cmd = cfg["engine_cmd"]
            import shlex
            import shutil
            args = shlex.split(cmd) if isinstance(cmd, str) else cmd
            if not args or not shutil.which(args[0]):
                raise ApiError(400, "invalid_request", "engine executable missing or not executable")
            for path in cfg.get("required_files", ()):
                if not Path(path).is_file():
                    raise ApiError(400, "invalid_request", f"required file missing: {Path(path).name}")
            if caps is not None:
                if len(caps) > 16 or max(caps) > 1048576:
                    raise ApiError(400, "invalid_request", "slot layout exceeds engine limits")
                cmd = rewrite_serve_cmd(cmd, len(caps), max(caps), draft_width=dw)
            extra_env = dict(cfg.get("env") or {})
            if self._vision_pictures and "VF_PICTURES" not in extra_env:
                extra_env["VF_PICTURES"] = self._vision_pictures
            import math
            lanes = len(caps) if caps else int(cfg.get("batch_size", 6))
            capacity = max(caps) if caps else int(cfg.get("max_positions", 131072))
            window = float(cfg.get("batch_window", 0.05))
            timeout = float(cfg.get("startup_timeout", 180))
            queue = cfg.get("queue_size")
            if not (1 <= lanes <= 16 and 1 <= capacity <= 1048576 and
                    math.isfinite(timeout) and timeout > 0 and math.isfinite(window) and
                    window >= 0 and (queue is None or int(queue) >= 0) and max_tokens > 0):
                raise ApiError(400, "invalid_request", "invalid pipe limits or timeouts")
            if dw is not None and lanes * dw > 64:
                raise ApiError(400, "invalid_request", "batch size times draft width exceeds 64")
            if preflight:
                return
            backend = PipeBackend(
                cmd,
                batch_size=lanes, max_positions=capacity, batch_window=window,
                require_end_reason=bool(cfg.get("require_end_reason", False)),
                draft_width=dw,
                cancel_line=bool(cfg.get("cancel_line", True)),
                queue_size=queue,
                slot_caps=caps,
                slot_roles=roles,
                extra_env=extra_env or None,
            )
            if require_ready or cfg.get("require_ready"):
                if not backend.wait_caps(timeout) or not backend.ready():
                    backend.shutdown()
                    raise ApiError(503, "unavailable", "engine failed to announce readiness")
            layout = backend.layout_spec
            desc = f"profile={cfg['id']} pipe batch={backend.batch_size} layout={layout}"
        elif kind == "mock":
            if preflight:
                return
            length = int(cfg.get("mock_length", 4096))
            rate = float(cfg.get("rate", 500.0))
            backend = MockBackend({"default": [(i % 26) + 1 for i in range(length)]}, rate=rate)
            if caps is not None:
                backend.slot_caps = caps
                backend.slot_roles = roles
                backend.layout_spec = format_slot_layout(caps, roles)
                backend.slot_summary = lambda c=caps, r=roles: [
                    {"slot": i, "capacity": x, "label": f"{x//1024}k" if x % 1024 == 0 else str(x),
                     "role": rr, "busy": False}
                    for i, (x, rr) in enumerate(zip(c, r))
                ]
                backend.tier_summary = lambda c=caps: [
                    {"label": f"{k//1024}k" if k % 1024 == 0 else str(k), "capacity": k,
                     "slots": c.count(k), "free": c.count(k)}
                    for k in sorted(set(c), reverse=True)
                ]
                def _mock_roles(c=caps, r=roles):
                    out = {}
                    order = []
                    for x, rr in zip(c, r):
                        k = rr or "shared"
                        if k not in out:
                            order.append(k)
                            out[k] = {"role": k, "reserved": bool(rr), "slots": 0, "free": 0,
                                      "max_capacity": 0, "capacities": []}
                        out[k]["slots"] += 1
                        out[k]["free"] += 1
                        out[k]["max_capacity"] = max(out[k]["max_capacity"], x)
                        out[k]["capacities"].append(f"{x//1024}k" if x % 1024 == 0 else str(x))
                    return [out[k] for k in order]
                backend.role_summary = _mock_roles
            desc = f"profile={cfg['id']} mock {rate} tok/s"
        else:
            raise ValueError(f"unsupported profile backend {kind!r}")
        self._active_slot_caps = caps
        self._active_slot_roles = roles
        self._active_draft_width = dw
        return backend, chat, max_tokens, desc

    def start_initial(self):
        return self._build(self._profiles[self.active_id])

    def summary(self) -> list[dict]:
        out = []
        for pid in self._order:
            p = self._profiles[pid]
            out.append({
                "id": pid,
                "name": p.get("name") or pid,
                "description": p.get("description") or "",
                "model_id": p.get("model_id") or "",
                "slot_caps": p.get("slot_caps") or "",
                "draft_width": p.get("draft_width"),
                "vram_base_mib": self._profile_vram_base(p),
                "vram_budget_mib": self._profile_vram_budget(p),
                "active": pid == self.active_id,
            })
        return out

    def switch(self, srv, target_id: str, slot_caps=None, draft_width=None, force: bool = False) -> dict:
        if target_id not in self._profiles:
            raise ApiError(400, "invalid_request",
                           f"unknown engine profile {target_id!r}; available: {', '.join(self._order)}")
        with self._lock:
            from backend_pipe import format_slot_layout, parse_slot_layout
            cfg = self._profiles[target_id]
            old_layout = srv.backend.layout_spec if self._active_slot_caps else None
            old_width = self._active_draft_width
            if target_id == self.active_id:
                if slot_caps is None:
                    slot_caps = old_layout
                if draft_width is None and not cfg.get("kv_pool_tokens"):
                    draft_width = old_width
            try:
                self._build(cfg, slot_caps, draft_width, force, preflight=True)
            except (ImportError, AttributeError, KeyError, TypeError, ValueError, OSError) as e:
                raise ApiError(400, "invalid_request", "invalid engine profile or adapter") from e
            new_caps = new_roles = None
            if slot_caps is not None and slot_caps != "":
                try:
                    new_caps, new_roles = parse_slot_layout(slot_caps)
                except ValueError as e:
                    raise ApiError(400, "invalid_request", str(e))
                self._check_vram(cfg, new_caps, force=force)
            same_profile = (target_id == self.active_id)
            same_layout = (
                slot_caps is None
                or (new_caps == getattr(srv.backend, "slot_caps", None)
                    and new_roles == getattr(srv.backend, "slot_roles", None))
            )
            same_dw = (draft_width is None or int(draft_width) == self._active_draft_width)
            if same_profile and same_layout and same_dw and not self.unavailable and getattr(srv.backend, "ready", lambda: True)():
                res = {
                    "ok": True,
                    "switched": False,
                    "active": self.active_id,
                    "model": srv.chat.model_id,
                    "slot_layout": getattr(srv.backend, "layout_spec", ""),
                    "slots": srv.backend.slot_summary() if hasattr(srv.backend, "slot_summary") else [],
                    "slot_roles": srv.backend.role_summary() if hasattr(srv.backend, "role_summary") else [],
                    "context_tiers": srv.backend.tier_summary() if hasattr(srv.backend, "tier_summary") else [],
                    "profiles": self.summary(),
                }
                res.update(self.vram_info(srv.backend))
                return res
            active_now = srv.backend.active() if hasattr(srv.backend, "active") else 0
            if active_now > 0 and not force:
                raise ApiError(409, "conflict",
                               f"cannot reconfigure engine while {active_now} chat(s) are active (retry when idle or pass force=true)")
            self.switching = True
            old_backend = srv.backend
            try:
                from backend_pipe import PipeBackend
                if isinstance(old_backend, PipeBackend):
                    old_backend.shutdown(require_idle=not force)
                elif hasattr(old_backend, "shutdown"):
                    old_backend.shutdown()
                elif hasattr(old_backend, "_atexit_kill"):
                    old_backend._atexit_kill()
                try:
                    new_backend, new_chat, new_max_tokens, desc = self._build(
                        cfg, slot_caps, draft_width, force, require_ready=True)
                except Exception as failure:
                    previous = self._profiles[self.active_id]
                    try:
                        width = None if previous.get("kv_pool_tokens") else old_width
                        srv.backend, srv.chat, srv.default_max_tokens, _ = self._build(
                            previous, old_layout, width, True, require_ready=True)
                        self.unavailable = False
                    except Exception:
                        self.unavailable = True
                        traceback.print_exc()
                        raise ApiError(503, "unavailable", "replacement and recovery both failed") from failure
                    raise ApiError(503, "unavailable", "replacement failed, previous profile restored") from failure
                self.unavailable = False
                srv.backend = new_backend
                srv.chat = new_chat
                srv.default_max_tokens = new_max_tokens
                self.active_id = target_id
                if cfg.get("kv_pool_tokens") and getattr(srv, "agent_pool", None) is None:
                    from agent_pool import AgentPool
                    srv.agent_pool = AgentPool(self, [dict(profile=target_id)], ApiError)
                print(f"[engine] switched to {desc} (model {new_chat.model_id})", file=sys.stderr, flush=True)
                res = {
                    "ok": True,
                    "switched": True,
                    "active": self.active_id,
                    "model": new_chat.model_id,
                    "slot_layout": getattr(new_backend, "layout_spec", format_slot_layout(new_caps, new_roles) if new_caps else ""),
                    "slots": new_backend.slot_summary() if hasattr(new_backend, "slot_summary") else [],
                    "slot_roles": new_backend.role_summary() if hasattr(new_backend, "role_summary") else [],
                    "context_tiers": new_backend.tier_summary() if hasattr(new_backend, "tier_summary") else [],
                    "profiles": self.summary(),
                }
                res.update(self.vram_info(new_backend))
                return res
            finally:
                self.switching = False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", default="mock", choices=["mock", "pipe"])
    ap.add_argument("--chat", default="mock_chat", help="adapter module name on sys.path")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8082)
    ap.add_argument("--api-key-file", default="", help="file holding the bearer key (never printed)")
    ap.add_argument("--max-tokens", type=int, default=512, help="default max_tokens")
    ap.add_argument("--rate", type=float, default=500.0, help="mock backend tokens/second")
    ap.add_argument("--mock-length", type=int, default=4096,
                    help="length of the mock backend's replay sequence")
    ap.add_argument("--engine-cmd", default="",
                    help="persistent engine command line for --backend pipe")
    ap.add_argument("--profiles", default="",
                    help="JSON file listing hot-swappable engine profiles (e.g. q4ks & lamq)")
    ap.add_argument("--default-profile", default="",
                    help="profile id to start active when --profiles is set")
    ap.add_argument("--pipe-batch-size", type=int, default=8,
                    help="engine slot count / max requests per pipe batch")
    ap.add_argument("--pipe-queue", type=int, default=None,
                    help="waiting requests beyond the engine slots (default 4 x batch size); "
                         "429 with Retry-After beyond it")
    ap.add_argument("--record", default="", metavar="DIR",
                    help="keep every request and answer in DIR for replay.py (bodies and token ids, never the key). Off by default")
    ap.add_argument("--record-keep", type=int, default=500, help="with --record: how many of the newest are kept")
    ap.add_argument("--monitor", action="store_true",
                    help="answer GET /v1/monitor (needs the API key, if there is one): speed, slots, cards, lifetime counts")
    ap.add_argument("--lifetime", default="",
                    help="with --monitor: the file that adds up tokens and answers over all restarts (default ~/.local/state/voltaire/lifetime.json)")
    ap.add_argument("--fit-answers", action="store_true",
                    help="shorten max_tokens to the room left in the slot instead of refusing prompt + max_tokens that is too long")
    ap.add_argument("--pipe-window", type=float, default=0.05,
                    help="seconds to collect waiting requests into a pipe batch")
    ap.add_argument("--pipe-max-positions", type=int, default=131072,
                    help="per-conversation capacity for --backend pipe")
    ap.add_argument("--pipe-slot-caps", default="",
                    help="tiered per-slot capacities (e.g. '256k,128k,128k,64k,64k,32k'); sets VF_SLOT_CAPS and enables best-fit routing")
    ap.add_argument("--pipe-draft-width", "--pipe-qwen4-width", dest="pipe_draft_width",
                    type=int, default=None,
                    help="Qwen4 draft width W: admit only if L + max_tokens - 2 + W <= CAPACITY (and L <= CAPACITY)")
    ap.add_argument("--pipe-require-end-reason", action="store_true",
                    help="require '<slot> end stop|length|cancel' (Mistral); default accepts bare end (Qwen4)")
    ap.add_argument("--pipe-cancel", action=argparse.BooleanOptionalAction, default=True,
                    help="send '<slot> cancel' when the engine's first stdout line announces caps cancel (space-separated tokens, e.g. 'caps cancel join'; default on; --no-pipe-cancel disables)")
    ap.add_argument("--allow-switch", action="store_true", help="allow local engine changes")
    a = ap.parse_args(argv)
    if a.host != "127.0.0.1":
        if not a.api_key_file:
            ap.error("non-loopback listeners require --api-key-file")
        if a.monitor or a.allow_switch:
            ap.error("administrative options require --host 127.0.0.1")

    api_key = None
    if a.api_key_file:
        api_key = Path(a.api_key_file).read_text().strip()
        if not api_key:
            ap.error("api key file is empty")  # never print the key itself

    engine_manager = None
    if a.profiles:
        raw = json.loads(Path(a.profiles).read_text())
        plist = raw["profiles"] if isinstance(raw, dict) else raw
        default_id = a.default_profile or (raw.get("default") if isinstance(raw, dict) else None)
        vision_cfg = raw.get("vision") if isinstance(raw, dict) else None
        engine_manager = EngineManager(plist, default_id=default_id, vision_cfg=vision_cfg)
        backend, chat_adapter, default_max_tokens, backend_desc = engine_manager.start_initial()
    elif a.backend == "pipe":
        if not a.engine_cmd:
            ap.error("--backend pipe requires --engine-cmd")
        single_cfg = {
            "id": "default",
            "name": "Default",
            "backend": "pipe",
            "chat": a.chat,
            "engine_cmd": a.engine_cmd,
            "batch_size": a.pipe_batch_size,
            "max_positions": a.pipe_max_positions,
            "batch_window": a.pipe_window,
            "require_end_reason": a.pipe_require_end_reason,
            "draft_width": a.pipe_draft_width,
            "cancel_line": a.pipe_cancel,
            "queue_size": a.pipe_queue,
            "slot_caps": a.pipe_slot_caps or None,
            "max_tokens": a.max_tokens,
        }
        engine_manager = EngineManager([single_cfg], default_id="default")
        backend, chat_adapter, default_max_tokens, backend_desc = engine_manager.start_initial()
    else:
        backend = MockBackend({"default": [(i % 26) + 1 for i in range(a.mock_length)]}, rate=a.rate)
        chat_adapter = load_adapter(a.chat)
        default_max_tokens = a.max_tokens
        backend_desc = f"mock {a.rate} tok/s"
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.chat = chat_adapter
    srv.backend = backend
    srv.api_key = api_key
    srv.allow_switch = a.allow_switch
    srv.default_max_tokens = default_max_tokens
    srv.engine_manager = engine_manager
    if a.profiles and isinstance(raw, dict) and raw.get("cache_layouts"):
        from agent_pool import AgentPool
        srv.agent_pool = AgentPool(engine_manager, raw["cache_layouts"], ApiError)
    srv.fit_answers = a.fit_answers
    srv.recorder = srv.meter = srv.monitor = None
    if a.record:
        from record import Recorder
        srv.recorder = Recorder(a.record, keep=a.record_keep)
    if a.monitor:
        from monitor import Life, Meter, Monitor, default_path
        life = Life(a.lifetime or Life.default_path())
        srv.meter = Meter(life)
        # an engine that keeps a live file (MUSE_LIVE) is read from it; any other is counted by the meter
        srv.monitor = Monitor(srv, os.environ.get("MUSE_LIVE") or default_path(a.port), tally=life, meter=srv.meter, new_parser=_parser)
    print(f"listening on http://{a.host}:{a.port} (model {srv.chat.model_id}, "
          f"backend {backend_desc}, auth {'on' if api_key else 'off'})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())

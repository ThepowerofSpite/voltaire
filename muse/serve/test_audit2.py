#!/usr/bin/env python3 -I
# SPDX-License-Identifier: AGPL-3.0-only
"""test_audit2.py — audit batch 2; every check fails on the pre-fix code.

(1) An engine error AFTER the 200 header in /v1/chat/completions streaming:
    one well-formed SSE stream ending in a data: {"error": ...} event, no
    second HTTP response, backend cancelled.
(2) conversation_id is the client's: two concurrent streams with the same id
    must not collide, and closing one must not cancel the other.
(3) stream_options.include_usage: finish chunk first, then the choices: []
    usage chunk (with id/object/created/model), then [DONE].
(4) tool_choice: "none" drops tools from encode(); "auto"/absent as today;
    "required" or a named function 400 (OpenAI), {type: any|tool} 400
    (Anthropic).

  serve/.venv/bin/python -I test_audit2.py  -> TEST_AUDIT2 PASS/FAIL, exit 0/1
"""
from __future__ import annotations

import http.client
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import backend as B          # noqa: E402
import mock_chat             # noqa: E402
import server                # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  [{detail}]"))
    if not cond:
        FAILURES.append(name)


def start(backend, adapter, default_max=64):
    srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    srv.chat = adapter
    srv.backend = backend
    srv.api_key = None
    srv.default_max_tokens = default_max
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return port


def post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except ValueError:
            return e.code, {}


MSG = [{"role": "user", "content": "hi"}]
TOOLS = [{"type": "function", "function": {"name": "get_weather",
          "description": "d", "parameters": {"type": "object"}}}]


# ---- (1) backend whose stream raises mid-stream ----------------------------

class FaultStream(B.IdStream):
    """Yields 3 tokens, then raises (the engine exploded mid-generation)."""

    def __iter__(self):
        return self

    def __next__(self):
        if self._pos >= len(self._seq):
            raise StopIteration
        tid = self._seq[self._pos]
        self._pos += 1
        if self._pos == 3:
            raise RuntimeError("engine exploded after 3 tokens")
        return tid

    def close(self):
        pass

    @property
    def stopped_by(self):
        return None


class FaultBackend(B.Backend):
    def __init__(self):
        self.cancelled = []
        self._cap = B.Capacity(8, 131072)

    def capacity(self):
        return self._cap

    def active(self):
        return 0

    def start(self, cid, prompt_ids, sampling, max_new, stop_ids):
        s = FaultStream(self, object(), cid)
        s._seq = [5, 6, 7, 8, 9]
        return s

    def cancel(self, cid):
        self.cancelled.append(cid)


def raw_sse(port, body):
    """(status, body-text) via http.client: one response, no second status line."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    conn.request("POST", "/v1/chat/completions",
                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = conn.getresponse()
    status, data = r.status, r.read()
    conn.close()
    return status, data.decode()


def parse_sse(text):
    out = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        event, data = None, []
        for line in block.split("\n"):
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data.append(line[6:])
        if data:
            out.append((event, "\n".join(data)))
    return out


# ---- (4) adapter that records the tools encode() was called with -----------

class RecChat(mock_chat.MockChat):
    """MockChat plus a record of every encode() call's tools (class-level list
    so new_parser() copies share it)."""

    _log: list = []

    def encode(self, messages, tools=None, **kw):
        self._log.append(tools)
        return super().encode(messages, tools)


def main():
    a = mock_chat.ADAPTER

    # ---- (1) engine error after the 200 ------------------------------------
    fb = FaultBackend()
    port = start(fb, a)
    status, text = raw_sse(port, {"model": a.model_id, "messages": MSG,
                                  "max_tokens": 8, "stream": True})
    events = parse_sse(text)
    payloads = []
    for _, d in events:
        if d == "[DONE]":
            continue
        try:
            payloads.append(json.loads(d))
        except json.JSONDecodeError:
            payloads.append(None)
    errors = [p for p in payloads if isinstance(p, dict) and "error" in p]
    check("stream error: single 200 response", status == 200, str(status))
    check("stream error: one error event", len(errors) == 1, str(errors))
    check("stream error: every event well-formed json",
          all(p is not None for p in payloads), str(payloads))
    check("stream error: backend cancelled", len(fb.cancelled) == 1, str(fb.cancelled))
    check("stream error: no second status line",
          "HTTP/1.1" not in text and "Internal Server Error" not in text,
          text[:200])
    check("stream error: stream ends at the error event (no [DONE])",
          events and "[DONE]" not in events[-1][1]
          and "error" in events[-1][1], str(events[-1] if events else None))

    # ---- (2) same conversation_id from two clients -------------------------
    backend = B.MockBackend({"default": list(range(1, 41))}, rate=40.0,
                            max_conversations=8)
    port = start(backend, a)
    results = {}

    def client(tag, close_early):
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
            conn.request("POST", "/v1/chat/completions",
                         json.dumps({"model": a.model_id, "messages": MSG,
                                     "max_tokens": 40, "stream": True,
                                     "conversation_id": "same-id"}).encode(),
                         {"Content-Type": "application/json"})
            r = conn.getresponse()
            content = ""
            buf = b""
            while True:
                chunk = r.read(64)
                if not chunk:
                    break
                buf += chunk
                if close_early and buf.count(b"data: ") >= 3:
                    conn.close()
                    results[tag] = "closed-early"
                    return
            text = buf.decode(errors="replace")
            for _, d in parse_sse(text):
                if d == "[DONE]":
                    continue
                try:
                    c = json.loads(d)
                except json.JSONDecodeError:
                    continue
                ch = (c.get("choices") or [{}])[0]
                content += (ch.get("delta") or {}).get("content") or ""
            results[tag] = content
            conn.close()
        except Exception as e:  # noqa: BLE001
            results[tag] = f"ERROR {e!r}"

    t1 = threading.Thread(target=client, args=("a", True))
    t2 = threading.Thread(target=client, args=("b", False))
    t1.start(); t2.start(); t1.join(); t2.join()
    check("same conv id: closing client goes away cleanly",
          results.get("a") == "closed-early", str(results.get("a")))
    check("same conv id: other client completes fully",
          results.get("b") == "".join(chr(97 + t % 26) for t in range(1, 41)),
          repr(results.get("b"))[:120])

    # ---- (3) include_usage order and fields --------------------------------
    port = start(B.MockBackend({"default": [5, 6, 7, 2]}, rate=2000), a)
    status, text = raw_sse(port, {"model": a.model_id, "messages": MSG,
                                  "max_tokens": 8, "stream": True,
                                  "stream_options": {"include_usage": True}})
    events = parse_sse(text)
    chunks = []
    for _, d in events:
        if d == "[DONE]":
            chunks.append(("done", None))
            continue
        try:
            chunks.append(("chunk", json.loads(d)))
        except json.JSONDecodeError:
            chunks.append(("bad", d))
    finish_i = usage_i = None
    for i, (k, c) in enumerate(chunks):
        if k != "chunk":
            continue
        if c.get("choices") and c["choices"][0].get("finish_reason"):
            finish_i = i
        if c.get("choices") == [] and "usage" in c:
            usage_i = i
    check("usage: finish chunk before usage chunk",
          finish_i is not None and usage_i is not None and finish_i < usage_i,
          f"finish={finish_i} usage={usage_i}")
    u = chunks[usage_i][1] if usage_i is not None else {}
    check("usage: final chunk has id/object/created/model",
          all(f in u for f in ("id", "object", "created", "model")), str(u))
    check("usage: usage value correct",
          u.get("usage", {}).get("completion_tokens") == 4, str(u))
    check("usage: [DONE] last", chunks[-1][0] == "done", str([k for k, _ in chunks]))

    # ---- (4) tool_choice ----------------------------------------------------
    rec = RecChat()
    rec._log.clear()
    port = start(B.MockBackend({"default": [5, 6, 7]}, rate=2000), rec)
    # "none" drops the tools from the prompt
    post(port, "/v1/chat/completions", {"model": rec.model_id, "messages": MSG,
                                        "max_tokens": 4, "tools": TOOLS,
                                        "tool_choice": "none"})
    check("openai tool_choice none drops tools",
          rec._log and rec._log[-1] is None, str(rec._log[-1:]))
    post(port, "/v1/chat/completions", {"model": rec.model_id, "messages": MSG,
                                        "max_tokens": 4, "tools": TOOLS,
                                        "tool_choice": "auto"})
    check("openai tool_choice auto keeps tools",
          rec._log and rec._log[-1] == TOOLS, str(rec._log[-1:]))
    post(port, "/v1/chat/completions", {"model": rec.model_id, "messages": MSG,
                                        "max_tokens": 4})
    check("openai tool_choice absent keeps tools",
          rec._log and rec._log[-1] is None, str(rec._log[-1:]))
    code, r = post(port, "/v1/chat/completions", {"model": rec.model_id, "messages": MSG,
                                                  "max_tokens": 4, "tools": TOOLS,
                                                  "tool_choice": "required"})
    check("openai tool_choice required 400",
          code == 400 and "not supported" in json.dumps(r).lower(), str((code, r)))
    code, r = post(port, "/v1/chat/completions", {"model": rec.model_id, "messages": MSG,
                                                  "max_tokens": 4, "tools": TOOLS,
                                                  "tool_choice": {"type": "function",
                                                                  "function": {"name": "get_weather"}}})
    check("openai tool_choice named function 400",
          code == 400 and "not supported" in json.dumps(r).lower(), str((code, r)))

    # Anthropic (Anthropic-shaped tools: name + input_schema)
    ATTOOLS = [{"name": "get_weather", "description": "d",
                "input_schema": {"type": "object"}}]
    converted = [{"type": "function",
                  "function": {"name": "get_weather", "description": "d",
                               "parameters": {"type": "object"}}}]
    post(port, "/v1/messages", {"model": rec.model_id, "max_tokens": 4, "messages": MSG,
                                "tools": ATTOOLS, "tool_choice": {"type": "none"}})
    check("messages tool_choice none drops tools",
          rec._log and rec._log[-1] is None, str(rec._log[-1:]))
    post(port, "/v1/messages", {"model": rec.model_id, "max_tokens": 4, "messages": MSG,
                                "tools": ATTOOLS, "tool_choice": {"type": "auto"}})
    check("messages tool_choice auto keeps tools",
          rec._log and rec._log[-1] == converted, str(rec._log[-1:]))
    code, r = post(port, "/v1/messages", {"model": rec.model_id, "max_tokens": 4,
                                          "messages": MSG, "tools": ATTOOLS,
                                          "tool_choice": {"type": "any"}})
    check("messages tool_choice any 400",
          code == 400 and "not supported" in json.dumps(r).lower(), str((code, r)))
    code, r = post(port, "/v1/messages", {"model": rec.model_id, "max_tokens": 4,
                                          "messages": MSG, "tools": ATTOOLS,
                                          "tool_choice": {"type": "tool", "name": "get_weather"}})
    check("messages tool_choice tool 400",
          code == 400 and "not supported" in json.dumps(r).lower(), str((code, r)))

    print("TEST_AUDIT2 " + ("PASS" if not FAILURES else "FAIL"))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
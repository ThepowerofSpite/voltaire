#!/usr/bin/env python3 -I
# SPDX-License-Identifier: AGPL-3.0-only
"""test_server.py — end-to-end checks for server.py.

Streaming tests use the local loopback client in protocol.py.
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import backend as B          # noqa: E402
import mock_chat             # noqa: E402
import protocol              # noqa: E402
import server                # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  [{detail}]"))
    if not cond:
        FAILURES.append(name)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def mock_seq(n):
    return [(i % 26) + 1 for i in range(n)]


class RecordingBackend(B.MockBackend):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.calls = []
        self.cancelled = []
        self._lock = threading.Lock()

    def start(self, cid, prompt_ids, sampling, max_new, stop_ids):
        with self._lock:
            self.calls.append((cid, len(prompt_ids), sampling, max_new, list(stop_ids)))
        return super().start(cid, prompt_ids, sampling, max_new, stop_ids)

    def cancel(self, cid):
        with self._lock:
            self.cancelled.append(cid)
        super().cancel(cid)


def start(backend, adapter=mock_chat.ADAPTER, api_key=None, default_max=64):
    srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    srv.chat = adapter
    srv.backend = backend
    srv.api_key = api_key
    srv.default_max_tokens = default_max
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, port


def post_json(port, body, api_key=None, timeout=60):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except ValueError:
            return e.code, {}


def get_json(port, path, api_key=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, {}


def fetch_stream(port, body, timeout=60, cancel_ms=None):
    async def run():
        gate = asyncio.Event()
        gate.set()
        return await protocol.fetch(port, json.dumps(body).encode(), 0, gate, timeout, cancel_ms)

    return asyncio.run(run())


MSG = [{"role": "user", "content": "hello"}]


def main():
    # T1: models endpoint
    srv, port = start(RecordingBackend({"default": mock_seq(1000)}, rate=2000))
    status, obj = get_json(port, "/v1/models")
    check("models 200 + id", status == 200 and obj["data"][0]["id"] == "voltaflow-mock",
          f"{status} {obj}")

    # T2: non-stream, finish length + usage
    body = {"messages": MSG, "max_tokens": 20}
    status, obj = post_json(port, body)
    ch = obj.get("choices", [{}])[0]
    p_expected = len(mock_chat.ADAPTER.encode(MSG))
    check("non-stream length", status == 200 and ch.get("finish_reason") == "length"
          and len(ch["message"]["content"]) == 20, f"{status} {ch.get('finish_reason')}")
    u = obj.get("usage", {})
    check("non-stream usage", u.get("prompt_tokens") == p_expected
          and u.get("completion_tokens") == 20
          and u.get("total_tokens") == p_expected + 20, f"{u}")

    # T3: non-stream, finish stop (sequence shorter than max_tokens)
    srv2, port2 = start(RecordingBackend({"default": mock_seq(40)}, rate=2000))
    status, obj = post_json(port2, {"messages": MSG, "max_tokens": 200})
    ch = obj.get("choices", [{}])[0]
    check("non-stream stop", status == 200 and ch.get("finish_reason") == "stop"
          and obj["usage"]["completion_tokens"] == 40, f"{status} {ch} {obj.get('usage')}")

    # T4: streaming through the archived client, outcome ok
    body = {"messages": MSG, "max_tokens": 30, "stream": True,
            "stream_options": {"include_usage": True}}
    state = fetch_stream(port, body)
    check("stream outcome ok", state.outcome() == "ok", state.error or state.outcome())
    check("stream finish length", state.finish == "length", str(state.finish))
    check("stream usage 30", state.usage is not None
          and state.usage["reported_completion_tokens"] == 30
          and state.usage["prompt_tokens"] == len(mock_chat.ADAPTER.encode(MSG)),
          str(state.usage))
    check("stream visible 30 chars", state.visible_chars == 30, str(state.visible_chars))

    # T5: streaming finish stop
    state = fetch_stream(port2, {"messages": MSG, "max_tokens": 100, "stream": True,
                                 "stream_options": {"include_usage": True}})
    check("stream outcome ok (stop)", state.outcome() == "ok", state.error or state.outcome())
    check("stream finish stop", state.finish == "stop", str(state.finish))

    # T6: stop pass-through + sampling pass-through (recorded at backend)
    rec = RecordingBackend({"default": mock_seq(1000)}, rate=2000)
    srv3, port3 = start(rec)
    stop_word = "ZZZ"
    stop_id = mock_chat.ADAPTER.stop_to_ids([stop_word])[0]
    emitted = stop_id - 1  # sequence hits id stop_id first at position stop_id-1
    state = fetch_stream(port3, {"messages": MSG, "max_tokens": 100, "stream": True,
                                 "stop": [stop_word], "temperature": 0.7, "top_p": 0.9,
                                 "seed": 42, "stream_options": {"include_usage": True}})
    check("stop sequence honoured", state.outcome() == "ok" and state.finish == "stop"
          and state.usage["reported_completion_tokens"] == emitted,
          f"{state.error or state.outcome()} {state.finish} {state.usage}")
    cid, plen, sampling, max_new, stop_ids = rec.calls[-1]
    check("sampling pass-through", sampling.temperature == 0.7 and sampling.top_p == 0.9
          and sampling.seed == 42, f"{sampling}")
    check("stop ids at backend", stop_ids == [stop_id] and max_new == 100, f"{stop_ids} {max_new}")

    # T7: capacity 429
    rec4 = RecordingBackend({"default": mock_seq(60)}, rate=5, max_conversations=2)
    srv4, port4 = start(rec4)
    errors = []

    def slow_stream():
        try:
            fetch_stream(port4, {"messages": MSG, "max_tokens": 50, "stream": True}, timeout=30)
        except Exception as e:
            errors.append(e)

    ths = [threading.Thread(target=slow_stream) for _ in range(2)]
    for t in ths:
        t.start()
    deadline = time.time() + 10
    while rec4.active() < 2 and time.time() < deadline:
        time.sleep(0.05)
    status, obj = post_json(port4, {"messages": MSG, "max_tokens": 10}, timeout=10)
    check("429 when full", status == 429, f"{status} {obj}")
    for t in ths:
        t.join(timeout=30)

    # T8: auth — key required, never printed
    with tempfile.NamedTemporaryFile("w", suffix=".key", delete=False) as f:
        f.write("sekrit-token-123\n")
        keyfile = f.name
    port8 = free_port()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        threading.Thread(target=server.main,
                         args=(["--port", str(port8), "--api-key-file", keyfile,
                                "--rate", "2000"],), daemon=True).start()
        time.sleep(0.6)
    check("api key never printed", "sekrit-token-123" not in buf.getvalue(), buf.getvalue())
    status, _ = post_json(port8, {"messages": MSG, "max_tokens": 4})
    check("401 without key", status == 401, str(status))
    status, obj = post_json(port8, {"messages": MSG, "max_tokens": 4}, api_key="sekrit-token-123")
    check("200 with key", status == 200 and obj["choices"][0]["finish_reason"] == "length",
          f"{status}")

    # T9: cancel on disconnect
    rec9 = RecordingBackend({"default": mock_seq(300)}, rate=5)
    srv9, port9 = start(rec9)
    s = socket.create_connection(("127.0.0.1", port9), timeout=30)
    req_body = json.dumps({"messages": MSG, "max_tokens": 200, "stream": True}).encode()
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
              b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n%s"
              % (len(req_body), req_body))
    time.sleep(0.5)          # let a few events flow, then vanish
    s.close()
    deadline = time.time() + 5
    while not rec9.cancelled and time.time() < deadline:
        time.sleep(0.05)
    check("cancel on disconnect", bool(rec9.cancelled), f"cancelled={rec9.cancelled}")

    # T10: bad requests
    status, _ = post_json(port, {"messages": []})
    check("400 empty messages", status == 400, str(status))
    status, _ = post_json(port, {"messages": MSG, "max_tokens": 0})
    check("400 max_tokens 0", status == 400, str(status))
    status, _ = post_json(port, {"messages": [{"role": "user", "content": 5}]})
    check("400 bad content type", status == 400, str(status))
    srv10, port10 = start(RecordingBackend({"default": mock_seq(1000)}, rate=2000,
                                           max_positions=100))
    status, obj = post_json(port10, {"messages": MSG, "max_tokens": 500})
    check("400 exceed context", status == 400
          and obj.get("error", {}).get("type") == "exceed_context_size_error", f"{status} {obj}")

    for srv_ in (srv, srv2, srv3, srv4, srv9, srv10):
        srv_.shutdown()
    print("TEST_SERVER " + ("PASS" if not FAILURES else f"FAIL ({len(FAILURES)}): " + ", ".join(FAILURES)))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
#!/usr/bin/env python3 -I
# SPDX-License-Identifier: AGPL-3.0-only
"""test_messages.py — Anthropic Messages API checks over MockBackend.

Scripted adapter: ids 1..99 -> content letters, 100 -> reasoning, 101 -> a
complete tool call. Bounded runs (small max_tokens, fast mock rate).

  serve/.venv/bin/python -I test_messages.py   -> TEST_MESSAGES PASS/FAIL, exit 0/1
"""
from __future__ import annotations

import json
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import backend as B   # noqa: E402
import server         # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  [{detail}]"))
    if not cond:
        FAILURES.append(name)


class Scripted:
    model_id = "scripted-mock"
    stop_ids = ()

    def __init__(self):
        self.saw_tool = False
        self.seen = []

    def stop_to_ids(self, stop):
        return [zlib.crc32(s.encode()) % 26 + 1 for s in stop or []]

    def encode(self, messages, tools=None):
        self.seen.append((messages, tools))
        return [zlib.crc32(json.dumps(messages, sort_keys=True).encode()) % 100000 + 1]

    def feed(self, tid):
        if 1 <= tid <= 99:
            return {"content": chr(96 + tid % 26)}
        if tid == 100:
            return {"reasoning_content": "hmm"}
        if tid == 101:
            self.saw_tool = True
            return {"tool_calls": [{"index": 0, "type": "function",
                                    "function": {"name": "get_weather",
                                                 "arguments": '{"city": "Paris"}'}}]}
        return None

    def final(self, ids):
        msg = {"role": "assistant",
               "content": "".join(chr(96 + t % 26) for t in ids if 1 <= t <= 99)}
        if 100 in ids:
            msg["reasoning_content"] = "hmm"
        if 101 in ids:
            self.saw_tool = True
            msg["tool_calls"] = [{"id": "call_0", "type": "function",
                                  "function": {"name": "get_weather",
                                               "arguments": {"city": "Paris"}}}]
        return msg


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


def start(seq, adapter=None, api_key=None, **kw):
    backend = RecordingBackend({"default": list(seq)}, **{"rate": 2000, **kw})
    srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    srv.chat = adapter or Scripted()
    srv.backend = backend
    srv.api_key = api_key
    srv.default_max_tokens = 64
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, port, backend


def post(port, body, api_key=None, headers=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/messages",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    if api_key:
        req.add_header("x-api-key", api_key)
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read()), r.read
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), None


def post_raw(port, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/messages",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.status, r.read().decode()


def sse_events(text):
    out = []
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        name, data = None, None
        for line in block.split("\n"):
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        out.append((name, data))
    return out


def mbody(**kw):
    return {"messages": [{"role": "user", "content": "hi"}], **kw}


def main():
    # T1: non-stream text round trip
    srv, port, be = start([1, 2, 3])
    status, obj, _ = post(port, mbody(max_tokens=10, conversation_id="default"))
    check("non-stream 200 shape", status == 200 and obj.get("type") == "message"
          and obj.get("role") == "assistant" and obj["id"].startswith("msg_")
          and obj["model"] == "scripted-mock", f"{status} {obj}")
    check("non-stream text block", obj["content"] == [{"type": "text", "text": "abc"}],
          str(obj["content"]))
    check("non-stream end_turn + usage", obj["stop_reason"] == "end_turn"
          and obj["stop_sequence"] is None
          and obj["usage"]["output_tokens"] == 3
          and obj["usage"]["input_tokens"] == be.calls[-1][1], str(obj["usage"]))

    # T2: max_tokens required, Anthropic error shape
    status, obj, _ = post(port, mbody())
    check("400 missing max_tokens", status == 400 and obj.get("type") == "error"
          and obj["error"]["type"] == "invalid_request_error", f"{status} {obj}")

    # T3: max_tokens -> max_tokens stop_reason
    srv2, port2, _ = start(list(range(1, 60)))
    status, obj, _ = post(port2, mbody(max_tokens=2, conversation_id="default"))
    check("stop_reason max_tokens", obj["stop_reason"] == "max_tokens"
          and obj["usage"]["output_tokens"] == 2, str(obj))

    # T4: tool call non-stream
    srv3, port3, _ = start([1, 101])
    status, obj, _ = post(port3, mbody(max_tokens=10, conversation_id="default"))
    kinds = [b["type"] for b in obj["content"]]
    tu = next((b for b in obj["content"] if b["type"] == "tool_use"), None)
    check("tool_use blocks + stop_reason", obj["stop_reason"] == "tool_use"
          and kinds == ["text", "tool_use"]
          and tu["name"] == "get_weather" and tu["input"] == {"city": "Paris"}
          and tu["id"].startswith("toolu_"), f"{obj}")

    # T5: streaming event order (text)
    srv4, port4, _ = start([1, 2, 3])
    status, raw = post_raw(port4, mbody(max_tokens=10, stream=True, conversation_id="default"))
    evs = sse_events(raw)
    names = [n for n, _ in evs]
    expected = ["message_start", "content_block_start", "content_block_delta",
                "content_block_delta", "content_block_delta", "content_block_stop",
                "message_delta", "message_stop"]
    check("stream event order", status == 200 and names == expected, str(names))
    md = next(d for n, d in evs if n == "message_delta")
    check("stream message_delta", md["delta"]["stop_reason"] == "end_turn"
          and md["usage"]["output_tokens"] == 3, str(md))
    ms = next(d for n, d in evs if n == "message_start")
    check("stream message_start usage", ms["message"]["usage"]["output_tokens"] == 0
          and ms["message"]["usage"]["input_tokens"] > 0, str(ms))

    # T6: thinking mapping on and off
    srv5, port5, _ = start([100, 2])
    _, raw_on = post_raw(port5, mbody(max_tokens=10, stream=True, conversation_id="default",
                                     thinking={"type": "enabled", "budget_tokens": 1024}))
    kinds_on = [d["content_block"]["type"] for n, d in sse_events(raw_on) if n == "content_block_start"]
    has_think_delta = any(d["delta"]["type"] == "thinking_delta"
                          for n, d in sse_events(raw_on) if n == "content_block_delta")
    _, raw_off = post_raw(port5, mbody(max_tokens=10, stream=True, conversation_id="default"))
    kinds_off = [d["content_block"]["type"] for n, d in sse_events(raw_off) if n == "content_block_start"]
    check("thinking on -> thinking block", kinds_on == ["thinking", "text"] and has_think_delta,
          f"{kinds_on}")
    check("thinking off -> dropped", kinds_off == ["text"], str(kinds_off))
    status, obj, _ = post(port5, mbody(max_tokens=10, conversation_id="default",
                                      thinking={"type": "enabled", "budget_tokens": 1024}))
    check("non-stream thinking block", obj["content"][0]["type"] == "thinking"
          and obj["content"][0]["thinking"] == "hmm", str(obj["content"]))

    # T7: tools + tool_use/tool_result mapping onto the adapter
    adapter6 = Scripted()
    srv6, port6, _ = start([5], adapter=adapter6)
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    body = {"messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "checking"},
            {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": "18C"}]},
    ], "tools": [{"name": "get_weather", "description": "Weather.", "input_schema": schema}],
        "max_tokens": 5, "conversation_id": "default"}
    status, obj, _ = post(port6, body)
    messages, tools = adapter6.seen[-1]
    check("tools mapped", tools == [{"type": "function",
                                     "function": {"name": "get_weather", "description": "Weather.",
                                                  "parameters": schema}}], str(tools))
    check("tool_result mapped", {"role": "tool", "content": "18C", "tool_call_id": "toolu_1"} in messages,
          str(messages))
    check("tool_use mapped", any(m["role"] == "assistant" and m.get("tool_calls")
                                 and m["tool_calls"][0]["function"]["arguments"] == '{"city": "Paris"}'
                                 for m in messages), str(messages))

    # T8: system as string and as text blocks
    adapter7 = Scripted()
    srv7, port7, _ = start([5], adapter=adapter7)
    post(port7, mbody(max_tokens=5, system="be brief", conversation_id="default"))
    post(port7, mbody(max_tokens=5,
                     system=[{"type": "text", "text": "be brief"}, {"type": "text", "text": "!"}],
                     conversation_id="default"))
    first = [adapter7.seen[-2][0][0], adapter7.seen[-1][0][0]]
    check("system string + blocks", first == [{"role": "system", "content": "be brief"},
                                              {"role": "system", "content": "be brief!"}], str(first))

    # T9: auth — x-api-key and Authorization, 401 shape
    with tempfile.NamedTemporaryFile("w", suffix=".key", delete=False) as f:
        f.write("sekrit-messages\n")
        keyfile = f.name
    import io, contextlib
    buf = io.StringIO()
    free = socket.socket(); free.bind(("127.0.0.1", 0)); p9 = free.getsockname()[1]; free.close()
    with contextlib.redirect_stdout(buf):
        threading.Thread(target=server.main,
                         args=(["--port", str(p9), "--api-key-file", keyfile, "--rate", "2000"],),
                         daemon=True).start()
        time.sleep(0.6)
    check("key not printed", "sekrit-messages" not in buf.getvalue(), buf.getvalue())
    status, obj, _ = post(p9, mbody(max_tokens=4))
    check("401 anthropic shape", status == 401 and obj["type"] == "error"
          and obj["error"]["type"] == "authentication_error", f"{status} {obj}")
    status, _, _ = post(p9, mbody(max_tokens=4), api_key="sekrit-messages")
    check("x-api-key ok", status == 200, str(status))
    status, _, _ = post(p9, mbody(max_tokens=4),
                        headers={"Authorization": "Bearer sekrit-messages"})
    check("bearer ok", status == 200, str(status))

    # T10: count_tokens
    adapter9 = Scripted()
    srv9, port9, _ = start([5], adapter=adapter9)
    req = urllib.request.Request(f"http://127.0.0.1:{port9}/v1/messages/count_tokens",
                                 data=json.dumps(mbody(system="s",
                                                      tools=[{"name": "f", "input_schema": {}}])).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        ct = json.loads(r.read())
    msgs, tools = adapter9.seen[-1]
    expected_n = len(adapter9.encode(msgs, tools))
    check("count_tokens", ct["input_tokens"] == expected_n, f"{ct} vs {expected_n}")

    # T11: stop_sequences + sampling pass-through
    srv10, port10, be10 = start([1, 2, 3])
    post(port10, mbody(max_tokens=50, stop_sequences=["ZZZ"], temperature=0.3,
                      top_p=0.8, conversation_id="default"))
    _, plen, sampling, max_new, stop_ids = be10.calls[-1]
    want_stop = zlib.crc32(b"ZZZ") % 26 + 1
    check("stop_sequences pass-through", stop_ids == [want_stop], str(stop_ids))
    check("sampling pass-through", sampling.temperature == 0.3 and sampling.top_p == 0.8,
          str(sampling))

    # T12: 429 rate_limit_error shape
    srv11, port11, be11 = start(list(range(1, 60)), rate=2, max_conversations=1)
    hold = threading.Thread(target=lambda: post(port11, mbody(max_tokens=50,
                                                             conversation_id="default")), daemon=True)
    hold.start()
    while be11.active() < 1:
        time.sleep(0.05)
    status, obj, _ = post(port11, mbody(max_tokens=5))
    check("429 rate_limit_error", status == 429 and obj["type"] == "error"
          and obj["error"]["type"] == "rate_limit_error", f"{status} {obj}")

    # T13: cancel on disconnect (stream)
    srv12, port12, be12 = start(list(range(1, 300)), rate=5)
    s = socket.create_connection(("127.0.0.1", port12), timeout=30)
    req_body = json.dumps(mbody(max_tokens=200, stream=True,
                               conversation_id="default")).encode()
    s.sendall(b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
              b"Content-Length: %d\r\n\r\n%s" % (len(req_body), req_body))
    time.sleep(0.5)
    s.close()
    deadline = time.time() + 5
    while not be12.cancelled and time.time() < deadline:
        time.sleep(0.05)
    check("cancel on disconnect", bool(be12.cancelled), str(be12.cancelled))

    # T14: thinking signature — stream signature_delta + start signature, non-stream field
    srv13, port13, _ = start([100, 2])
    _, raw = post_raw(port13, mbody(max_tokens=10, stream=True, conversation_id="default",
                                    thinking={"type": "enabled", "budget_tokens": 1024}))
    evs = sse_events(raw)
    start0 = next(d["content_block"] for n, d in evs
                  if n == "content_block_start" and d["content_block"]["type"] == "thinking")
    sig = next((d["delta"] for n, d in evs if n == "content_block_delta"
                and d["delta"]["type"] == "signature_delta"), None)
    stop_i = next(i for i, (n, _) in enumerate(evs) if n == "content_block_stop")
    sig_before_stop = sig is not None and any(
        n == "content_block_delta" and d.get("delta", {}).get("type") == "signature_delta"
        for n, d in evs[:stop_i])
    check("stream thinking signature", start0.get("signature") == "" and sig
          and sig["signature"] and sig_before_stop, f"{start0} {sig}")
    status, obj, _ = post(port13, mbody(max_tokens=10, conversation_id="default",
                                        thinking={"type": "enabled", "budget_tokens": 1024}))
    tb = next(b for b in obj["content"] if b["type"] == "thinking")
    check("non-stream thinking signature", tb.get("signature") != "", str(tb))

    # T15: stop_reason stop_sequence in both modes
    z = zlib.crc32(b"ZZZ") % 26 + 1
    srv14, port14, _ = start([7, z, 8])
    status, obj, _ = post(port14, mbody(max_tokens=50, stop_sequences=["ZZZ"],
                                        conversation_id="default"))
    check("non-stream stop_sequence", obj["stop_reason"] == "stop_sequence"
          and obj["stop_sequence"] == "ZZZ", str(obj))
    _, raw = post_raw(port14, mbody(max_tokens=50, stream=True, stop_sequences=["ZZZ"],
                                    conversation_id="default"))
    md = next(d for n, d in sse_events(raw) if n == "message_delta")
    check("stream stop_sequence", md["delta"]["stop_reason"] == "stop_sequence"
          and md["delta"]["stop_sequence"] == "ZZZ", str(md))

    # T16: error after stream start -> event: error
    class Boom(Scripted):
        def feed(self, tid):
            if tid == 3:
                raise server.ApiError(400, "invalid_request_error", "boom")
            return super().feed(tid)

    srv15, port15, _ = start([1, 2, 3, 4], adapter=Boom())
    _, raw = post_raw(port15, mbody(max_tokens=10, stream=True, conversation_id="default"))
    evs = sse_events(raw)
    err = next((d for n, d in evs if n == "error"), None)
    check("stream error event", err and err["type"] == "error"
          and err["error"]["type"] == "invalid_request_error"
          and err["error"]["message"] == "boom"
          and not any(n == "message_stop" for n, _ in evs), str(err))

    # T17: tolerance — query string, headers, unknown fields, cache_control,
    #      adaptive thinking, server tools, is_error, image/document, input thinking
    adapter16 = Scripted()
    srv16, port16, _ = start([100, 1, 2], adapter=adapter16)
    hdrs = {"anthropic-version": "2023-06-01", "anthropic-beta": "fine-grained-tool-streaming-2025-05-14"}
    url = f"http://127.0.0.1:{port16}/v1/messages?beta=true"
    body = mbody(max_tokens=5, conversation_id="default", metadata={"user_id": "u"},
                 output_config={"effort": "low"}, context_management={"edits": []},
                 betas=["x"], speed="fast", service_tier="standard")
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **hdrs})
    with urllib.request.urlopen(req, timeout=30) as r:
        check("query+headers+unknown fields", r.status == 200, str(r.status))
    req = urllib.request.Request(
        f"http://127.0.0.1:{port16}/v1/messages/count_tokens?beta=true",
        data=json.dumps(mbody()).encode(),
        headers={"Content-Type": "application/json", **hdrs})
    with urllib.request.urlopen(req, timeout=30) as r:
        check("count_tokens query+headers", r.status == 200, str(r.status))

    cc = {"type": "ephemeral"}
    post(port16, mbody(max_tokens=5, conversation_id="default",
                       system=[{"type": "text", "text": "be brief", "cache_control": cc}],
                       messages=[{"role": "user",
                                  "content": [{"type": "text", "text": "hi", "cache_control": cc}]}],
                       tools=[{"name": "f", "description": "d", "input_schema": {},
                               "cache_control": cc}]))
    msgs16, tools16 = adapter16.seen[-1]
    check("cache_control ignored", msgs16[0] == {"role": "system", "content": "be brief"}
          and {"role": "user", "content": "hi"} in msgs16
          and tools16 == [{"type": "function", "function": {"name": "f", "description": "d",
                                                             "parameters": {}}}],
          f"{msgs16} {tools16}")

    _, raw = post_raw(port16, mbody(max_tokens=10, stream=True, conversation_id="default",
                                    thinking={"type": "adaptive"}))
    kinds = [d["content_block"]["type"] for n, d in sse_events(raw) if n == "content_block_start"]
    _, raw = post_raw(port16, mbody(max_tokens=10, stream=True, conversation_id="default",
                                    thinking={"type": "disabled"}))
    kinds_off = [d["content_block"]["type"] for n, d in sse_events(raw) if n == "content_block_start"]
    check("thinking adaptive on / disabled off", kinds and "thinking" in kinds
          and "thinking" not in kinds_off, f"{kinds} {kinds_off}")

    post(port16, mbody(max_tokens=5, conversation_id="default",
                       tools=[{"name": "f", "input_schema": {}},
                              {"type": "web_search_20250305", "name": "web_search",
                               "max_uses": 3}]))
    _, tools16 = adapter16.seen[-1]
    check("server tool skipped", len(tools16) == 1 and tools16[0]["function"]["name"] == "f",
          str(tools16))

    post(port16, mbody(max_tokens=5, conversation_id="default", messages=[
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "is_error": True,
             "content": [{"type": "text", "text": "no such file"}]}]}]))
    msgs16 = adapter16.seen[-1][0]
    check("tool_result list + is_error",
          {"role": "tool", "content": "Error: no such file", "tool_call_id": "toolu_1"} in msgs16,
          str(msgs16))

    for btype in ("image", "document"):
        block = ({"type": "image", "source": {"type": "base64", "data": "AA"}} if btype == "image"
                 else {"type": "document", "source": {"type": "base64", "data": "AA"}})
        status, obj, _ = post(port16, mbody(max_tokens=5, conversation_id="default",
                                            messages=[{"role": "user", "content": [block]}]))
        check(f"{btype} block 400", status == 400
              and obj["error"]["type"] == "invalid_request_error" and btype in obj["error"]["message"],
              f"{status} {obj}")

    post(port16, mbody(max_tokens=5, conversation_id="default", messages=[
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "hm", "signature": "abc"},
            {"type": "redacted_thinking", "data": "AA"},
            {"type": "text", "text": "ok"}]}]))
    msgs16 = adapter16.seen[-1][0]
    check("input thinking dropped", msgs16[-1] == {"role": "assistant", "content": "ok"},
          str(msgs16))

    for s_ in (srv, srv2, srv3, srv4, srv5, srv6, srv7, srv9, srv10, srv11, srv12,
               srv13, srv14, srv15, srv16):
        s_.shutdown()
    print("TEST_MESSAGES " + ("PASS" if not FAILURES else f"FAIL ({len(FAILURES)}): " + ", ".join(FAILURES)))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
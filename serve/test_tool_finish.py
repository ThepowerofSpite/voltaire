#!/usr/bin/env python3 -I
# SPDX-License-Identifier: AGPL-3.0-only
"""test_tool_finish.py — a generated tool call must be reported as
finish_reason "tool_calls" (/v1/chat/completions) and stop_reason "tool_use"
(/v1/messages), in non-stream AND stream mode, with the REAL adapters
(serve/chat_mistral.py, serve/chat_qwen4.py).

Regression this pins: the server used to compute the finish/stop reason
BEFORE calling adapter.final(), so an adapter that only reports the tool
call there (FinalOnly below) came back "stop" / "end_turn" on a tool call.

  serve/.venv/bin/python -I test_tool_finish.py  -> TEST_TOOL_FINISH PASS/FAIL, exit 0/1
"""
from __future__ import annotations

import json
import sys
import threading
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import backend as B          # noqa: E402
import chat_mistral          # noqa: E402
import chat_qwen4            # noqa: E402
import server                # noqa: E402
from encoding_qwen4 import (  # noqa: E402  (via chat_qwen4's sys.path)
    IM_END, THINK_C, THINK_O, TOOL_CALL_C, TOOL_CALL_O,
)

FAILURES = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if not cond else "")
          + ("" if cond else f"  [{detail}]"))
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


def post_json(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def sse_lines(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        text = r.read().decode()
    text = text.replace("\r\n", "\n")     # OpenAI stream uses CRLF, SSE uses LF
    out = []
    for block in text.split("\n\n"):
        event, data = None, []
        for line in block.split("\n"):
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data.append(line[5:])
        if not data:
            continue
        payload = "\n".join(data)
        if payload == "[DONE]":
            continue
        try:
            out.append((event, json.loads(payload)))
        except json.JSONDecodeError:
            continue
    return out


MSG = [{"role": "user", "content": "hi"}]

# ---- generated tool-call sequences for the real adapters -------------------

def mistral_tool_ids():
    """tool_one: validated against mistral-common in test_chat_mistral."""
    for line in (ROOT / "serve" / "fixtures" / "mistral" / "outputs.jsonl").open():
        r = json.loads(line)
        if r["id"] == "tool_one" and r["tool_calls"]:
            return r["ids"]
    raise SystemExit("no tool_one sequence in outputs.jsonl")


def qwen4_tool_ids():
    tok = chat_qwen4.ADAPTER.tok
    plain = lambda s: tok.tokenize_segment(s, allow_special=False)
    return ([tok.controls[THINK_O]] + plain("Checking.") + [tok.controls[THINK_C]]
            + plain("Sure.") + [tok.controls[TOOL_CALL_O]]
            + plain('\n<function=get_weather>\n<parameter=city>\n"Paris"\n</parameter>\n</function>\n')
            + [tok.controls[TOOL_CALL_C]] + [tok.controls[IM_END]])


class FinalOnly:
    """Adapter that reports the tool call ONLY in final() — the old ordering
    bug (finish computed before final()) turned this into 'stop'/'end_turn'."""
    model_id = "final-only"
    stop_ids = ()

    def __init__(self):
        self.saw_tool = False

    def stop_to_ids(self, stop):
        return []

    def encode(self, messages, tools=None):
        return [1]

    def feed(self, tid):
        # emits the tool delta but deliberately does NOT set saw_tool
        if 1 <= tid <= 3:
            return {"content": chr(96 + tid)}
        if tid == 7:
            return {"tool_calls": [{"index": 0, "type": "function",
                                    "function": {"name": "get_weather",
                                                 "arguments": '{"city": "Paris"}'}}]}
        return None

    def final(self, ids):
        msg = {"role": "assistant",
               "content": "".join(chr(96 + t) for t in ids if 1 <= t <= 3)}
        if 7 in ids:
            self.saw_tool = True
            msg["tool_calls"] = [{"id": "call_0", "type": "function",
                                  "function": {"name": "get_weather",
                                               "arguments": {"city": "Paris"}}}]
        return msg


def backend_for(seq):
    return B.MockBackend({"default": seq}, rate=2000)


def main():
    # ---- endpoint 1: /v1/chat/completions ----------------------------------
    for name, adapter, seq in (
        ("mistral", chat_mistral.MistralChat(), mistral_tool_ids()),
        ("qwen4", chat_qwen4.Qwen4Chat(), qwen4_tool_ids()),
        ("final-only", FinalOnly(), [1, 2, 3, 7]),
    ):
        port = start(backend_for(seq), adapter)
        r = post_json(port, "/v1/chat/completions",
                      {"model": adapter.model_id, "messages": MSG, "max_tokens": 64})
        ch = r["choices"][0]
        check(f"openai {name} finish tool_calls", ch["finish_reason"] == "tool_calls",
              str(ch.get("finish_reason")))
        check(f"openai {name} tool_calls in message",
              bool(ch["message"].get("tool_calls")), str(ch["message"])[:120])

        chunks = sse_lines(port, "/v1/chat/completions",
                           {"model": adapter.model_id, "messages": MSG,
                            "max_tokens": 64, "stream": True})
        finishes = [c["choices"][0]["finish_reason"] for _, c in chunks
                    if c.get("choices") and c["choices"][0].get("finish_reason")]
        check(f"openai {name} stream finish tool_calls", finishes == ["tool_calls"],
              str(finishes))

    # ---- endpoint 2: /v1/messages ------------------------------------------
    for name, adapter, seq in (
        ("mistral", chat_mistral.MistralChat(), mistral_tool_ids()),
        ("qwen4", chat_qwen4.Qwen4Chat(), qwen4_tool_ids()),
        ("final-only", FinalOnly(), [1, 2, 3, 7]),
    ):
        port = start(backend_for(seq), adapter)
        r = post_json(port, "/v1/messages",
                      {"model": adapter.model_id, "max_tokens": 64, "messages": MSG})
        check(f"messages {name} stop tool_use", r["stop_reason"] == "tool_use",
              str(r.get("stop_reason")))
        check(f"messages {name} tool_use block",
              any(b["type"] == "tool_use" for b in r["content"]), str(r["content"])[:120])

        events = sse_lines(port, "/v1/messages",
                           {"model": adapter.model_id, "max_tokens": 64,
                            "messages": MSG, "stream": True})
        deltas = [d["delta"]["stop_reason"] for ev, d in events
                  if ev == "message_delta" and d.get("delta", {}).get("stop_reason")]
        check(f"messages {name} stream stop tool_use", deltas == ["tool_use"], str(deltas))

    print("TEST_TOOL_FINISH " + ("PASS" if not FAILURES else "FAIL"))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
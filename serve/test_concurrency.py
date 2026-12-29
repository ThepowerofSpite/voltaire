#!/usr/bin/env python3 -I
# SPDX-License-Identifier: AGPL-3.0-only
"""test_concurrency.py — 8 concurrent streaming requests through the REAL
adapters (MistralChat, Qwen4Chat) with per-request streams from MockBackend,
tokens emitted slowly so the threads genuinely interleave.

Request kinds cycle: reasoning-then-content, tool call, multi-byte unicode
split across tokens, plain text. Every response must equal the response the
same request gets when run ALONE, on both endpoints and stream + non-stream.

This test FAILS on the shared-parser adapters (state bleeds between
requests) and passes once each adapter has new_parser().

  serve/.venv/bin/python -I test_concurrency.py  -> TEST_CONCURRENCY PASS/FAIL, exit 0/1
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
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def sse(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        text = r.read().decode()
    out = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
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


# ---- per-kind generated sequences -----------------------------------------

def mistral_seqs():
    a = chat_mistral.MistralChat()
    s = a.special
    eos = a.tok.eos
    txt = lambda t: a.tok.encode(t)
    tool_ids = None
    for line in (ROOT / "serve" / "fixtures" / "mistral" / "outputs.jsonl").open():
        r = json.loads(line)
        if r["id"] == "tool_one":
            tool_ids = r["ids"]
            break
    return {
        "plain": txt("Plain text response.") + [eos],
        "reasoning": [s["[THINK]"]] + txt("This needs thought.") + [s["[/THINK]"]]
                     + txt("The answer is 42.") + [eos],
        "tool": tool_ids,
        "unicode": txt("héllo 🌍 日本語 café naïve — ünïcödé mixed lengths") + [eos],
    }


def qwen4_seqs():
    from encoding_qwen4 import IM_END, THINK_C, THINK_O, TOOL_CALL_C, TOOL_CALL_O
    q = chat_qwen4.Qwen4Chat()
    tok = q.tok
    plain = lambda t: tok.tokenize_segment(t, allow_special=False)
    c = tok.controls
    return {
        "plain": plain("Plain text response.") + [c[IM_END]],
        "reasoning": [c[THINK_O]] + plain("This needs thought.") + [c[THINK_C]]
                     + plain("The answer is 42.") + [c[IM_END]],
        "tool": ([c[THINK_O]] + plain("Checking.") + [c[THINK_C]]
                 + plain("Sure.") + [c[TOOL_CALL_O]]
                 + plain('\n<function=get_weather>\n<parameter=city>\n"Paris"\n</parameter>\n</function>\n')
                 + [c[TOOL_CALL_C]] + [c[IM_END]]),
        "unicode": plain("héllo 🌍 日本語 café naïve — ünïcödé mixed lengths") + [c[IM_END]],
    }


# ---- response normalization -------------------------------------------------

def norm_openai_stream(events):
    content, reasoning, tools, finish = "", "", [], None
    for _, c in events:
        ch = (c.get("choices") or [{}])[0]
        d = ch.get("delta") or {}
        content += d.get("content") or ""
        reasoning += d.get("reasoning_content") or ""
        for tc in d.get("tool_calls") or []:
            tools.append((tc["function"]["name"], tc["function"]["arguments"]))
        if ch.get("finish_reason"):
            finish = ch["finish_reason"]
    return {"content": content, "reasoning": reasoning, "tools": tools, "finish": finish}


def norm_openai_json(r):
    m = r["choices"][0]["message"]
    tools = []
    for t in (m.get("tool_calls") or []):
        fn = t.get("function") or {}
        tools.append((fn.get("name"), json.dumps(fn.get("arguments"), sort_keys=True)))
    return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
            "tools": tools, "finish": r["choices"][0]["finish_reason"]}


def norm_msg_stream(events):
    content, reasoning, tools, stop = "", "", [], None
    for ev, d in events:
        if ev == "content_block_delta":
            dl = d["delta"]
            if dl.get("type") == "text_delta":
                content += dl["text"]
            elif dl.get("type") == "thinking_delta":
                reasoning += dl["thinking"]
            elif dl.get("type") == "input_json_delta":
                if tools:
                    tools[-1] = (tools[-1][0], tools[-1][1] + dl["partial_json"])
        elif ev == "content_block_start" and d["content_block"]["type"] == "tool_use":
            tools.append((d["content_block"]["name"], ""))
        elif ev == "message_delta" and d.get("delta", {}).get("stop_reason"):
            stop = d["delta"]["stop_reason"]
    return {"content": content, "reasoning": reasoning, "tools": tools, "stop": stop}


def norm_msg_json(r):
    content, reasoning, tools = "", "", []
    for b in r["content"]:
        if b["type"] == "text":
            content += b["text"]
        elif b["type"] == "thinking":
            reasoning += b["thinking"]
        elif b["type"] == "tool_use":
            tools.append((b["name"], json.dumps(b["input"], sort_keys=True)))
    return {"content": content, "reasoning": reasoning, "tools": tools, "stop": r["stop_reason"]}


KINDS = ["plain", "reasoning", "tool", "unicode"]
MSG_THINK = {"type": "enabled", "budget_tokens": 1000}


def prompt_text(adapter, ids):
    dec = getattr(adapter, "_decode_ids", None)   # MistralChat
    if dec is not None:
        return dec(ids)
    return adapter.tok.decode(list(ids))          # Qwen4Chat


class KindBackend(B.MockBackend):
    """MockBackend picks sequences by conversation id; the server now generates
    its own conv ids (audit 2), so the kind is recovered from the decoded
    prompt instead — every request's user content is the kind name."""

    def __init__(self, seqs, adapter, **kw):
        super().__init__(seqs, **kw)
        self._adapter = adapter
        self._cid_kind: dict[str, str] = {}

    def start(self, cid, prompt_ids, sampling, max_new, stop_ids):
        text = prompt_text(self._adapter, prompt_ids)
        kind = next((k for k in KINDS if k in text), None)
        if kind is None:
            raise ValueError(f"no kind marker in prompt {text[:80]!r}")
        self._cid_kind[cid] = kind
        return super().start(cid, prompt_ids, sampling, max_new, stop_ids)

    def _sequence(self, cid):
        return self._by_name[self._cid_kind[cid]]


class Shared:
    """--shared mode: hide new_parser() so the server falls back to the one
    shared adapter object — the pre-fix behavior, for showing this test fails
    on old code."""

    def __init__(self, adapter):
        object.__setattr__(self, "_a", adapter)

    def __getattr__(self, name):
        if name == "new_parser":
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "_a"), name)


def run_scenario(label, port, endpoint, stream_mode, req_fn, baseline_fn):
    """8 concurrent requests (kinds cycling); each must match its solo baseline."""
    barrier = threading.Barrier(len(KINDS) * 2)
    results = [None] * (len(KINDS) * 2)
    errors = [None] * len(results)

    def worker(i):
        kind = KINDS[i % len(KINDS)]
        try:
            barrier.wait()
            results[i] = req_fn(port, kind, str(i))
        except Exception as e:  # noqa: BLE001
            errors[i] = repr(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(results))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    for i, kind in enumerate(KINDS * 2):
        if errors[i]:
            check(f"{label} {kind}#{i} no error", False, errors[i])
            continue
        solo = baseline_fn(port, kind)
        check(f"{label} {kind}#{i}", results[i] == solo,
              f"got {results[i]} want {solo}")


def main():
    shared = "--shared" in sys.argv   # pre-fix behavior: one shared adapter
    mode = "shared" if shared else "parser"
    for name, adapter, seqs in (("mistral", chat_mistral.MistralChat(), mistral_seqs()),
                                ("qwen4", chat_qwen4.Qwen4Chat(), qwen4_seqs())):
        backend = KindBackend(seqs, adapter, rate=60.0, max_conversations=32)
        port = start(backend, Shared(adapter) if shared else adapter)

        # OpenAI endpoint, stream
        def openai_stream(port_, kind, cid):
            return norm_openai_stream(sse(port_, "/v1/chat/completions", {
                "model": adapter.model_id, "max_tokens": 256,
                "messages": [{"role": "user", "content": kind}],
                "stream": True, "conversation_id": f"oa-{kind}-{cid}"}))

        def openai_solo(port_, kind):
            return openai_stream(port_, kind, "solo")

        run_scenario(f"openai-stream-{name}-{mode}", port, "/v1/chat/completions", True,
                     openai_stream, openai_solo)

        # OpenAI endpoint, non-stream
        def openai_json(port_, kind, cid):
            return norm_openai_json(post(port_, "/v1/chat/completions", {
                "model": adapter.model_id, "max_tokens": 256,
                "messages": [{"role": "user", "content": kind}],
                "conversation_id": f"nj-{kind}-{cid}"}))

        def openai_json_solo(port_, kind):
            return openai_json(port_, kind, "solo")

        run_scenario(f"openai-json-{name}-{mode}", port, "/v1/chat/completions", False,
                     openai_json, openai_json_solo)

        # Anthropic endpoint, stream (thinking on)
        def msg_stream(port_, kind, cid):
            return norm_msg_stream(sse(port_, "/v1/messages", {
                "model": adapter.model_id, "max_tokens": 256,
                "messages": [{"role": "user", "content": kind}],
                "thinking": MSG_THINK, "stream": True, "conversation_id": f"ms-{kind}-{cid}"}))

        def msg_solo(port_, kind):
            return msg_stream(port_, kind, "solo")

        run_scenario(f"messages-stream-{name}-{mode}", port, "/v1/messages", True,
                     msg_stream, msg_solo)

        # Anthropic endpoint, non-stream
        def msg_json(port_, kind, cid):
            return norm_msg_json(post(port_, "/v1/messages", {
                "model": adapter.model_id, "max_tokens": 256,
                "messages": [{"role": "user", "content": kind}],
                "thinking": MSG_THINK, "conversation_id": f"mj-{kind}-{cid}"}))

        def msg_json_solo(port_, kind):
            return msg_json(port_, kind, "solo")

        run_scenario(f"messages-json-{name}-{mode}", port, "/v1/messages", False,
                     msg_json, msg_json_solo)

    if shared:
        # demonstration mode: failures are EXPECTED here (old behavior)
        print(f"TEST_CONCURRENCY(shared) {len(FAILURES)} failures, as expected on old code")
        return 0
    print("TEST_CONCURRENCY " + ("PASS" if not FAILURES else "FAIL"))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
#!/usr/bin/env python3 -I
# SPDX-License-Identifier: AGPL-3.0-only
"""test_audit3.py — audit batch 3; every check fails on the pre-fix code.

(7) tool call ids are unique per call: random 9 alphanumeric, in feed() and
    final() of BOTH adapters; Qwen4 stream deltas carry an id at all.
    Two requests differ; within one reply the ids differ; an end-to-end OpenAI
    stream delta carries the id on each call.
(9) encode() no longer writes shared stream state (Mistral's trailing
    _reset_stream() on the shared adapter).
(10) no user message -> ValueError (400), instead of silently dropping
    tools and model settings; with a user message it still works.

  serve/.venv/bin/python -I test_audit3.py  -> TEST_AUDIT3 PASS/FAIL, exit 0/1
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
import chat_mistral          # noqa: E402
import chat_qwen4            # noqa: E402
import server                # noqa: E402
from encoding_qwen4 import IM_END, TOOL_CALL_C, TOOL_CALL_O  # noqa: E402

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


def parse_sse(text):
    out = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        for line in block.split("\n"):
            if line.startswith("data: ") and line[6:] != "[DONE]":
                try:
                    out.append(json.loads(line[6:]))
                except json.JSONDecodeError:
                    out.append(None)
    return out


CALLS = [("get_weather", {"city": "Paris"}), ("read_file", {"path": "/tmp/x"})]


def mistral_ids(a):
    s = a.special
    ids = a.tok.encode("Sure.") + [s["[TOOL_CALLS]"]]
    ids += a.tok.encode(CALLS[0][0]) + [s["[ARGS]"]] + a.tok.encode(json.dumps(CALLS[0][1]))
    ids += [s["[TOOL_CALLS]"]]
    ids += a.tok.encode(CALLS[1][0]) + [s["[ARGS]"]] + a.tok.encode(json.dumps(CALLS[1][1]))
    ids += [a.tok.eos]
    return ids


def qwen4_ids(q):
    ids = q.tok.tokenize_segment("Sure.")
    for fn, args in CALLS:
        body = (f'\n<function={fn}>\n'
                + "".join(f'<parameter={k}>\n{json.dumps(v)}\n</parameter>\n'
                          for k, v in args.items())
                + '</function>\n')
        ids += [q.tok.controls[TOOL_CALL_O]] + q.tok.tokenize_segment(body) \
               + [q.tok.controls[TOOL_CALL_C]]
    ids += [q.tok.controls[IM_END]]
    return ids


def stream_ids(adapter, ids):
    """ids carried by the streamed tool-call deltas, in order."""
    p = adapter.new_parser()
    out = []
    for tid in ids:
        d = p.feed(tid)
        for tc in (d or {}).get("tool_calls") or []:
            out.append(tc.get("id"))
    return out


def main():
    a = chat_mistral.MistralChat()
    q = chat_qwen4.Qwen4Chat()

    # ---- (7) unique tool call ids ------------------------------------------
    for name, adapter, ids in (("mistral", a, mistral_ids(a)),
                               ("qwen4", q, qwen4_ids(q))):
        m1 = adapter.new_parser().final(ids)
        m2 = adapter.new_parser().final(ids)          # a second "request"
        ids1 = [tc.get("id") for tc in m1["tool_calls"]]
        ids2 = [tc.get("id") for tc in m2["tool_calls"]]
        check(f"{name} (7) final ids present", all(ids1) and all(ids2), str((ids1, ids2)))
        check(f"{name} (7) ids differ within one reply", len(set(ids1)) == 2, str(ids1))
        check(f"{name} (7) ids differ between replies", not (set(ids1) & set(ids2)),
              str((ids1, ids2)))
        check(f"{name} (7) ids are 9 alphanumeric",
              all(len(i) == 9 and i.isalnum() for i in ids1 + ids2), str(ids1 + ids2))
        sids = stream_ids(adapter, ids)
        check(f"{name} (7) stream deltas carry ids", all(sids) and len(sids) == 2, str(sids))
        check(f"{name} (7) stream ids unique", len(set(sids)) == 2, str(sids))

    # end-to-end: OpenAI stream deltas carry the id on each call
    ids = mistral_ids(a)
    port = start(B.MockBackend({"default": ids}, rate=4000), a)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    conn.request("POST", "/v1/chat/completions",
                 json.dumps({"model": a.model_id, "messages": [{"role": "user", "content": "x"}],
                             "max_tokens": 64, "stream": True}).encode(),
                 {"Content-Type": "application/json"})
    body = conn.getresponse().read().decode()
    conn.close()
    eids = []
    for c in parse_sse(body):
        if not c:
            continue
        ch = (c.get("choices") or [{}])[0]
        for tc in (ch.get("delta") or {}).get("tool_calls") or []:
            eids.append(tc.get("id"))
    check("mistral (7) http stream ids on each call",
          len(eids) == 2 and all(eids) and len(set(eids)) == 2, str(eids))

    # ---- (9) encode() writes no shared stream state ------------------------
    def snapshot():
        return (a.saw_tool, a._thinking, a._tool_state, a._tool_count,
                a._tool_name, a._tool_args)

    ids = mistral_ids(a)
    ti = ids.index(a.special["[TOOL_CALLS]"])
    a.feed(ids[ti])         # [TOOL_CALLS]: real stream state on the SHARED adapter
    a.feed(ids[ti + 1])     # a name token
    mid = snapshot()
    check("mistral (9) sanity: feed set state", mid[2] == "name" and mid[4], str(mid))
    a.encode([{"role": "user", "content": "hi"}],
             [{"type": "function", "function": {"name": "f", "parameters": {}}}])
    after = snapshot()
    check("mistral (9) encode leaves shared stream state alone", mid == after,
          f"mid={mid} after={after}")

    # ---- (10) no user message -> 400 ----------------------------------------
    TOOLS = [{"type": "function", "function": {"name": "get_weather",
              "description": "d", "parameters": {"type": "object"}}}]
    SYS_ONLY = [{"role": "system", "content": "you are helpful"}]
    try:
        a.encode(SYS_ONLY, TOOLS)
        check("mistral (10) encode without user raises", False, "no ValueError")
    except ValueError:
        check("mistral (10) encode without user raises", True)

    port = start(B.MockBackend({"default": [5, 6, 7]}, rate=2000), a)
    code, r = post(port, "/v1/chat/completions",
                   {"model": a.model_id, "messages": SYS_ONLY, "max_tokens": 4,
                    "tools": TOOLS, "reasoning_effort": "low"})
    check("openai (10) system-only 400", code == 400, str((code, r)))
    code, r = post(port, "/v1/chat/completions",
                   {"model": a.model_id,
                    "messages": SYS_ONLY + [{"role": "user", "content": "hi"}],
                    "max_tokens": 4, "tools": TOOLS})
    check("openai (10) with user 200", code == 200, str((code, r)))
    code, r = post(port, "/v1/messages",
                   {"model": a.model_id, "max_tokens": 4,
                    "system": "you are helpful", "tools": TOOLS,
                    "messages": [{"role": "user", "content": "hi"}]})
    check("messages (10) with user 200", code == 200, str((code, r)))

    print("TEST_AUDIT3 " + ("PASS" if not FAILURES else "FAIL"))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
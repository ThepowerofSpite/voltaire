#!/usr/bin/env python3 -I
# SPDX-License-Identifier: AGPL-3.0-only
"""test_effort_models.py — reasoning_effort pass-through and /v1/models fields.

(1) /v1/chat/completions reasoning_effort and /v1/messages output_config.effort
    (+ thinking disabled -> the adapter's lowest) reach adapter.encode mapped
    to the nearest supported value (ties upward); adapters without the option
    ignore it; unknown values 400.
(2) /v1/models reports context_length / max_model_len (backend start-up
    capacity) and max_output_tokens.

  serve/.venv/bin/python -I test_effort_models.py  -> TEST_EFFORT_MODELS PASS/FAIL, exit 0/1
"""
from __future__ import annotations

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
import mock_chat             # noqa: E402
import server                # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  [{detail}]"))
    if not cond:
        FAILURES.append(name)


class RecordingBackend(B.MockBackend):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.prompt_ids = []

    def start(self, cid, prompt_ids, sampling, max_new, stop_ids):
        self.prompt_ids.append(list(prompt_ids))
        return super().start(cid, prompt_ids, sampling, max_new, stop_ids)


def start(backend, adapter, default_max=64, max_positions=4096):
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


def get(port, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=30) as r:
        return json.loads(r.read())


MSG = [{"role": "user", "content": "hi"}]
SEQ = [3, 4, 5, 2]


def main():
    # ---- map_effort unit checks -------------------------------------------
    me = server.map_effort
    mistral_vals = ["low", "high", "max"]          # from tekken.json
    qwen4_vals = ["xhigh", "high", "low", "off"]   # official encoder
    check("map low/high/max exact", all(me(v, mistral_vals) == v for v in mistral_vals))
    check("map minimal->low", me("minimal", mistral_vals) == "low")
    check("map medium->high (tie up)", me("medium", mistral_vals) == "high")
    check("map xhigh->max (tie up)", me("xhigh", mistral_vals) == "max")
    check("map none->lowest", me("none", mistral_vals) == "low")
    check("map disabled->lowest", me("disabled", mistral_vals) == "low")
    check("map qwen4 medium->high", me("medium", qwen4_vals) == "high")
    check("map qwen4 none->off", me("none", qwen4_vals) == "off")
    check("map qwen4 minimal->low", me("minimal", qwen4_vals) == "low")
    try:
        me("banana", mistral_vals)
        check("map unknown raises", False)
    except ValueError:
        check("map unknown raises", True)

    # ---- /v1/models --------------------------------------------------------
    backend = RecordingBackend({"default": SEQ}, rate=2000, max_positions=4096)
    port = start(backend, mock_chat.ADAPTER, default_max=256)
    m = get(port, "/v1/models")["data"][0]
    check("models context_length", m.get("context_length") == 4096, str(m))
    check("models max_model_len", m.get("max_model_len") == 4096, str(m))
    check("models max_output_tokens", m.get("max_output_tokens") == 256, str(m))

    # ---- OpenAI endpoint, Mistral adapter ----------------------------------
    a = chat_mistral.MistralChat()
    backend = RecordingBackend({"default": SEQ}, rate=2000)
    port = start(backend, a)
    cases = [("low", "low"), ("high", "high"), ("max", "max"),
             ("minimal", "low"), ("medium", "high"), ("xhigh", "max"),
             ("none", "low"), ("disabled", "low")]
    for sent, expected in cases:
        post(port, "/v1/chat/completions",
             {"model": a.model_id, "messages": MSG, "max_tokens": 8,
              "reasoning_effort": sent})
        check(f"openai effort {sent}->{expected}",
              backend.prompt_ids[-1] == a.encode(MSG, None, reasoning_effort=expected),
              f"{backend.prompt_ids[-1][:12]}")
    code, _ = post(port, "/v1/chat/completions",
                   {"model": a.model_id, "messages": MSG, "max_tokens": 8,
                    "reasoning_effort": "banana"})
    check("openai unknown effort 400", code == 400, str(code))

    # ---- Anthropic endpoint, Mistral adapter -------------------------------
    backend = RecordingBackend({"default": SEQ}, rate=2000)
    port = start(backend, a)
    post(port, "/v1/messages", {"model": a.model_id, "max_tokens": 8, "messages": MSG,
                                "output_config": {"effort": "low"}})
    check("messages output_config low",
          backend.prompt_ids[-1] == a.encode(MSG, None, reasoning_effort="low"))
    post(port, "/v1/messages", {"model": a.model_id, "max_tokens": 8, "messages": MSG,
                                "output_config": {"effort": "medium"}})
    check("messages output_config medium->high",
          backend.prompt_ids[-1] == a.encode(MSG, None, reasoning_effort="high"))
    post(port, "/v1/messages", {"model": a.model_id, "max_tokens": 8, "messages": MSG,
                                "thinking": {"type": "disabled"}})
    check("messages thinking disabled->lowest",
          backend.prompt_ids[-1] == a.encode(MSG, None, reasoning_effort="low"))
    post(port, "/v1/messages", {"model": a.model_id, "max_tokens": 8, "messages": MSG,
                                "thinking": {"type": "disabled"},
                                "output_config": {"effort": "max"}})
    check("messages disabled beats effort",
          backend.prompt_ids[-1] == a.encode(MSG, None, reasoning_effort="low"))
    # count_tokens sees the same prompt
    code, r = post(port, "/v1/messages/count_tokens", {"model": a.model_id, "messages": MSG,
                                                       "output_config": {"effort": "low"}})
    check("count_tokens with effort",
          code == 200 and r.get("input_tokens") == len(a.encode(MSG, None, reasoning_effort="low")),
          str(r))

    # ---- Qwen4 adapter ------------------------------------------------------
    q = chat_qwen4.Qwen4Chat()
    backend = RecordingBackend({"default": SEQ}, rate=2000)
    port = start(backend, q)
    post(port, "/v1/chat/completions",
         {"model": q.model_id, "messages": MSG, "max_tokens": 8,
          "reasoning_effort": "medium"})
    check("qwen4 medium->high",
          backend.prompt_ids[-1] == q.encode(MSG, None, reasoning_effort="high"))
    post(port, "/v1/chat/completions",
         {"model": q.model_id, "messages": MSG, "max_tokens": 8,
          "reasoning_effort": "none"})
    check("qwen4 none->off",
          backend.prompt_ids[-1] == q.encode(MSG, None, reasoning_effort="off"))

    # ---- adapter without the option ignores it ------------------------------
    backend = RecordingBackend({"default": SEQ}, rate=2000)
    port = start(backend, mock_chat.ADAPTER)
    code, _ = post(port, "/v1/chat/completions",
                   {"model": mock_chat.ADAPTER.model_id, "messages": MSG,
                    "max_tokens": 8, "reasoning_effort": "xhigh"})
    check("no-option adapter ignores effort",
          code == 200 and backend.prompt_ids[-1] == mock_chat.ADAPTER.encode(MSG, None),
          str(code))

    print("TEST_EFFORT_MODELS " + ("PASS" if not FAILURES else "FAIL"))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
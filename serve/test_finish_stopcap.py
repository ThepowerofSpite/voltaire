#!/usr/bin/env python3 -I
# SPDX-License-Identifier: AGPL-3.0-only
"""test_finish_stopcap.py — a stop id that fires exactly AT max_tokens is a
stop, not 'length'/'max_tokens' (the backend checks stops before max_new).

  serve/.venv/bin/python -I test_finish_stopcap.py  -> TEST_FINISH_STOPCAP PASS/FAIL, exit 0/1
"""
from __future__ import annotations

import json
import sys
import threading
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


def start(backend, adapter):
    srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    srv.chat = adapter
    srv.backend = backend
    srv.api_key = None
    srv.default_max_tokens = 64
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return port


def post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def sse(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        text = r.read().decode()
    out = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        event, data = None, []
        for line in block.split("\n"):
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data.append(line[5:])
        if data:
            payload = "\n".join(data)
            if payload == "[DONE]":
                continue
            try:
                out.append((event, json.loads(payload)))
            except json.JSONDecodeError:
                continue
    return out


MSG = [{"role": "user", "content": "hi"}]


def stop_string_for(target_id):
    """A stop string MockChat maps to target_id."""
    for n in range(1000):
        s = f"stop-{n}"
        if mock_chat.ADAPTER.stop_to_ids([s]) == [target_id]:
            return s
    raise SystemExit("no stop string found")


def main():
    a = mock_chat.ADAPTER
    s7 = stop_string_for(7)          # stop id 7
    # stop arrives exactly at max_new=2
    port = start(B.MockBackend({"default": [9, 7]}, rate=2000), a)
    r = post(port, "/v1/chat/completions",
             {"model": a.model_id, "messages": MSG, "max_tokens": 2, "stop": [s7]})
    check("openai stop at cap = stop", r["choices"][0]["finish_reason"] == "stop",
          r["choices"][0]["finish_reason"])
    events = sse(port, "/v1/chat/completions",
                 {"model": a.model_id, "messages": MSG, "max_tokens": 2,
                  "stop": [s7], "stream": True})
    finishes = [ev["choices"][0]["finish_reason"] for _, ev in events
                if ev.get("choices") and ev["choices"][0].get("finish_reason")]
    check("openai stream stop at cap = stop", finishes == ["stop"], str(finishes))

    # messages: stop_sequences firing at the cap
    r = post(port, "/v1/messages",
             {"model": a.model_id, "messages": MSG, "max_tokens": 2,
              "stop_sequences": [s7]})
    check("messages stop at cap = stop_sequence",
          r["stop_reason"] == "stop_sequence" and r["stop_sequence"] == s7,
          f"{r.get('stop_reason')} {r.get('stop_sequence')}")
    events = sse(port, "/v1/messages",
                 {"model": a.model_id, "messages": MSG, "max_tokens": 2,
                  "stop_sequences": [s7], "stream": True})
    stops = [d["delta"]["stop_reason"] for ev, d in events
             if ev == "message_delta" and d.get("delta", {}).get("stop_reason")]
    check("messages stream stop at cap = stop_sequence", stops == ["stop_sequence"],
          str(stops))

    # genuine cap hit stays 'length'/'max_tokens'
    port2 = start(B.MockBackend({"default": [9, 10]}, rate=2000), a)
    r = post(port2, "/v1/chat/completions",
             {"model": a.model_id, "messages": MSG, "max_tokens": 2})
    check("openai real cap = length", r["choices"][0]["finish_reason"] == "length",
          r["choices"][0]["finish_reason"])
    r = post(port2, "/v1/messages",
             {"model": a.model_id, "messages": MSG, "max_tokens": 2})
    check("messages real cap = max_tokens", r["stop_reason"] == "max_tokens",
          str(r.get("stop_reason")))

    print("TEST_FINISH_STOPCAP " + ("PASS" if not FAILURES else "FAIL"))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
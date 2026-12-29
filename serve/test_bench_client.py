#!/usr/bin/env python3 -I
# SPDX-License-Identifier: AGPL-3.0-only
"""test_bench_client.py — checks for serve/bench_client.py against MockBackend.

Starts mock servers in-process at known rates and runs bench_client.py as a
subprocess for rate 50/500 tok/s x streams 1/8, both OpenAI and Anthropic
endpoints.  Checks every request line/summary line and that decode rates
within 5% of the mock rate (window and sum of streams), plus a sequential
two-stream server (window ~50, not 100), prompt-jsonl input, missing reported
tokens failure and errors-by-status non-zero exit.

60 s SIGALRM limit; exits non-zero on any failure or timeout.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import backend as B  # noqa: E402
import server        # noqa: E402

FAILURES = []


class LimitExceeded(Exception):
    pass


def _alarm(signum, frame):
    raise LimitExceeded("60 s test limit exceeded")


signal.signal(signal.SIGALRM, _alarm)
signal.alarm(60)


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("FAIL:", msg)


class RichChat:
    """Mock adapter whose deltas are NOT one per model token.

    Token 5,6 are the first half of a tool call, token 7 emits the complete
    tool_calls delta; token 8 is the first half of a split character and token
    9 completes it; other tokens emit one content delta.  First (tid 1) and
    last (tid 20 or 64) still emit deltas, so last_delta - first_delta spans
    reported_tokens - 1 intervals.
    """
    model_id = "rich-mock"
    stop_ids = ()

    def __init__(self):
        self.saw_tool = False

    def stop_to_ids(self, stop):
        return []

    def encode(self, messages, tools=None):
        return [1]

    def feed(self, tid):
        if tid in (5, 6, 8):
            return None
        if tid == 7:
            self.saw_tool = True
            return {"tool_calls": [{"index": 0, "type": "function",
                                    "function": {"name": "get_weather",
                                                 "arguments": '{"city":"Paris"}'}}]}
        if tid == 9:
            return {"content": "\u00e9"}
        return {"content": chr(97 + tid % 26)}

    def final(self, ids):
        self.saw_tool = 7 in ids
        return {"role": "assistant", "content": ""}


def start_server(rate=500, max_conversations=8, max_positions=131072, adapter=None):
    be = B.MockBackend({"default": [(i % 26) + 1 for i in range(4096)]},
                       rate=rate, max_conversations=max_conversations,
                       max_positions=max_positions)
    srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    srv.chat = adapter if adapter is not None else server.load_adapter("mock_chat")
    srv.backend = be
    srv.api_key = None
    srv.default_max_tokens = 64
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def run_client(port, args, expect_rc=0):
    cmd = [sys.executable, "-I", str(HERE / "bench_client.py"),
           "--base-url", f"http://127.0.0.1:{port}"] + args
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
    except subprocess.TimeoutExpired:
        check(False, f"bench_client timed out: {args}")
        return None
    check(p.returncode == expect_rc,
          f"bench_client rc {p.returncode} != {expect_rc} args={args} stderr={p.stderr[-300:]}")
    lines = [l for l in p.stdout.splitlines() if l.strip()]
    try:
        objs = [json.loads(l) for l in lines]
    except ValueError as e:
        check(False, f"bench_client non-JSON output {e}: {lines[:3]}")
        return None
    return objs


def rate_scenario(endpoint, rate, streams, max_tokens):
    srv, port = start_server(rate=rate, max_conversations=8, adapter=RichChat())
    try:
        objs = run_client(port, [
            "--endpoint", endpoint, "--streams", str(streams),
            "--max-tokens", str(max_tokens), "--prompt-tokens", "16",
            "--timeout", "20",
        ])
        if objs is None:
            return
        check(len(objs) == streams + 1,
              f"{endpoint} rate{rate} n{streams}: {len(objs)} output lines != {streams+1}")
        reqs = objs[:-1]
        summ = objs[-1]
        check(all(r.get("type") == "request" for r in reqs),
              f"{endpoint} rate{rate} n{streams}: request line type")
        check(summ.get("type") == "summary",
              f"{endpoint} rate{rate} n{streams}: last line not summary")
        check([r.get("request") for r in reqs] == list(range(streams)),
              f"{endpoint} rate{rate} n{streams}: request ids/order")
        expected_finish = "length" if endpoint == "openai" else "max_tokens"
        for i, r in enumerate(reqs):
            check(r.get("ok") is True and r.get("http_status") == 200,
                  f"{endpoint} rate{rate} n{streams} req{i}: not ok {r}")
            check(r.get("finish_reason") == expected_finish,
                  f"{endpoint} rate{rate} n{streams} req{i}: finish {r.get('finish_reason')}")
            check(r.get("reported_tokens") == max_tokens,
                  f"{endpoint} rate{rate} n{streams} req{i}: reported {r.get('reported_tokens')}")
            deltas = r.get("deltas_emitted")
            check(isinstance(deltas, int) and 0 < deltas < max_tokens,
                  f"{endpoint} rate{rate} n{streams} req{i}: expected fewer deltas than tokens, "
                  f"deltas={deltas} reported={r.get('reported_tokens')}")
            ttft = r.get("ttft_ms")
            check(isinstance(ttft, (int, float)) and ttft >= 0,
                  f"{endpoint} rate{rate} n{streams} req{i}: ttft {ttft}")
            tps = r.get("decode_tokens_per_s")
            check(tps is not None and 0.95 * rate <= tps <= 1.05 * rate,
                  f"{endpoint} rate{rate} n{streams} req{i}: decode tps {tps} outside 5% of {rate}")
            check(isinstance(r.get("total_ms"), (int, float)) and r["total_ms"] > 0,
                  f"{endpoint} rate{rate} n{streams} req{i}: total_ms {r.get('total_ms')}")
        check(summ.get("ok") == streams and summ.get("failed") == 0
              and summ.get("errors_by_status") == {},
              f"{endpoint} rate{rate} n{streams}: summary status {summ}")
        check(summ.get("generated_tokens_total") == streams * max_tokens,
              f"{endpoint} rate{rate} n{streams}: generated_tokens_total "
              f"{summ.get('generated_tokens_total')} != {streams * max_tokens}")
        check(summ.get("missing_reported_tokens") == 0,
              f"{endpoint} rate{rate} n{streams}: missing reported {summ.get('missing_reported_tokens')}")
        check(summ.get("deltas_emitted_total") < summ.get("generated_tokens_total"),
              f"{endpoint} rate{rate} n{streams}: deltas_total "
              f"{summ.get('deltas_emitted_total')} not < generated {summ.get('generated_tokens_total')}")
        dec = summ.get("decode_tokens_per_s_sum_of_streams")
        check(dec is not None and 0.95 * streams * rate <= dec <= 1.05 * streams * rate,
              f"{endpoint} rate{rate} n{streams}: decode_tokens_per_s_sum_of_streams {dec} "
              f"outside 5% of {streams * rate}")
        win = summ.get("decode_window_tokens_per_s")
        check(win is not None and 0.95 * streams * rate <= win <= 1.05 * streams * rate,
              f"{endpoint} rate{rate} n{streams}: decode_window_tokens_per_s {win} "
              f"outside 5% of {streams * rate}")
        med = summ.get("decode_tokens_per_s_median")
        check(med is not None and 0.95 * rate <= med <= 1.05 * rate,
              f"{endpoint} rate{rate} n{streams}: decode median {med} outside 5% of {rate}")
        e2e = summ.get("end_to_end_tokens_per_s")
        check(e2e is not None and 0.9 * streams * rate <= e2e <= 1.1 * streams * rate,
              f"{endpoint} rate{rate} n{streams}: end_to_end_tokens_per_s {e2e} outside 10% of "
              f"{streams * rate}")
        check(summ.get("ttft_p50_ms") is not None and summ.get("ttft_p90_ms") is not None
              and summ["ttft_p50_ms"] <= summ["ttft_p90_ms"],
              f"{endpoint} rate{rate} n{streams}: ttft percentiles {summ}")
        print(f"{endpoint} rate={rate} streams={streams} max_tokens={max_tokens}: "
              f"generated={summ['generated_tokens_total']} "
              f"deltas={summ['deltas_emitted_total']} "
              f"decode_window={win:.1f} (target {streams*rate}) "
              f"decode_sum={dec:.1f} "
              f"decode_median={med:.1f} (target {rate}) "
              f"e2e_tps={e2e:.1f} "
              f"ttft_p50={summ['ttft_p50_ms']:.2f}ms "
              f"ttft_p90={summ['ttft_p90_ms']:.2f}ms", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()


def test_prompts_file():
    srv, port = start_server(rate=500)
    try:
        with tempfile.TemporaryDirectory() as td:
            pf = Path(td) / "prompts.jsonl"
            pf.write_text("\n".join([
                json.dumps("a file prompt"),
                json.dumps({"system": "be brief", "prompt": "hello"}),
            ]) + "\n")
            objs = run_client(port, [
                "--endpoint", "openai", "--streams", "2", "--max-tokens", "8",
                "--prompts", str(pf), "--timeout", "20",
            ])
            if objs is None:
                return
            check(len(objs) == 3 and objs[-1].get("type") == "summary",
                  f"prompts-file output lines {len(objs)}")
            reqs = objs[:-1]
            check(all(r.get("ok") for r in reqs), f"prompts-file failed {reqs}")
            check([r.get("prompt_tokens") for r in reqs] == [1, 2],
                  f"prompts-file prompt_tokens {[r.get('prompt_tokens') for r in reqs]}")
            check(objs[-1].get("ok") == 2, f"prompts-file summary {objs[-1]}")
            check(objs[-1].get("generated_tokens_total") == 16
                  and objs[-1].get("deltas_emitted_total") == 16,
                  f"prompts-file totals {objs[-1]}")
    finally:
        srv.shutdown()
        srv.server_close()


def test_sequential_streams_window():
    """Two rate-50 streams serialized one after another: window ~50, not 100."""
    import http.server
    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        lock = threading.Lock()
        def log_message(self, *args):
            pass
        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0") or 0)
            self.rfile.read(n)
            self.close_connection = True
            with H.lock:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    for i in range(20):
                        if i > 0:
                            time.sleep(1.0 / 50.0)
                        chunk = {"choices": [{"index": 0,
                                              "delta": {"content": "a"},
                                              "finish_reason": None}]}
                        self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                        self.wfile.flush()
                    final = {"choices": [{"index": 0, "delta": {},
                                          "finish_reason": "length"}],
                             "usage": {"prompt_tokens": 1, "completion_tokens": 20,
                                       "total_tokens": 21}}
                    self.wfile.write(b"data: " + json.dumps(final).encode() + b"\n\n")
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except Exception:
                    pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.server_address[1]
        objs = run_client(port, [
            "--endpoint", "openai", "--streams", "2", "--max-tokens", "20",
            "--prompt-tokens", "4", "--timeout", "15",
        ])
        if objs is None:
            return
        reqs, summ = objs[:-1], objs[-1]
        check(len(reqs) == 2 and all(r.get("ok") for r in reqs),
              f"sequential requests {reqs}")
        win = summ.get("decode_window_tokens_per_s")
        check(win is not None and 0.95 * 50 <= win <= 1.05 * 50,
              f"sequential decode_window_tokens_per_s {win} not ~50")
        check(win is not None and win < 75,
              f"sequential decode_window_tokens_per_s {win} looks like 100")
        print(f"sequential 2 streams rate=50: decode_window={win:.1f} "
              f"decode_sum={summ.get('decode_tokens_per_s_sum_of_streams')} "
              f"decode_median={summ.get('decode_tokens_per_s_median')}", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()


def test_missing_reported_tokens_fails():
    """A 200 SSE stream without usage must fail bench_client (exit 1)."""
    import http.server
    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *args):
            pass
        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0") or 0)
            self.rfile.read(n)
            body = (
                'data: {"choices":[{"index":0,"delta":{"content":"a"},"finish_reason":null}]}\n\n'
                'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                'data: [DONE]\n\n'
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.server_address[1]
        objs = run_client(port, [
            "--endpoint", "openai", "--streams", "1", "--max-tokens", "2",
            "--prompt-tokens", "4", "--timeout", "10",
        ], expect_rc=1)
        if objs is None:
            return
        reqs, summ = objs[:-1], objs[-1]
        check(len(reqs) == 1 and reqs[0].get("ok") is False
              and "missing reported" in (reqs[0].get("error") or ""),
              f"missing-usage request line {reqs}")
        check(summ.get("failed") == 1 and summ.get("generated_tokens_total") is None
              and summ.get("missing_reported_tokens") == 1,
              f"missing-usage summary {summ}")
    finally:
        srv.shutdown()
        srv.server_close()


def test_errors_by_status_nonzero():
    srv, port = start_server(rate=500, max_positions=10)
    try:
        objs = run_client(port, [
            "--endpoint", "openai", "--streams", "2", "--max-tokens", "20",
            "--prompt-tokens", "4", "--timeout", "20",
        ], expect_rc=1)
        if objs is None:
            return
        check(len(objs) == 3, f"error-status output lines {len(objs)}")
        check(all(r.get("ok") is False and r.get("http_status") == 400 for r in objs[:-1]),
              f"error-status request lines {objs[:-1]}")
        summ = objs[-1]
        check(summ.get("failed") == 2 and summ.get("errors_by_status") == {"400": 2},
              f"error-status summary {summ}")
    finally:
        srv.shutdown()
        srv.server_close()


def main():
    for endpoint in ("openai", "anthropic"):
        for rate, max_tokens in ((50, 20), (500, 64)):
            for streams in (1, 8):
                rate_scenario(endpoint, rate, streams, max_tokens)
    test_prompts_file()
    test_errors_by_status_nonzero()
    test_sequential_streams_window()
    test_missing_reported_tokens_fails()


try:
    main()
except LimitExceeded:
    FAILURES.append("60 s test limit exceeded")
except Exception as e:
    import traceback
    traceback.print_exc()
    FAILURES.append(f"uncaught {type(e).__name__}: {e}")

signal.alarm(0)
if FAILURES:
    print(f"TEST_BENCH_CLIENT FAILED: {len(FAILURES)} problems")
    sys.exit(1)
print("TEST_BENCH_CLIENT PASS")
sys.exit(0)

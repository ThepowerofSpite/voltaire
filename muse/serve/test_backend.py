#!/usr/bin/env python3 -I
# SPDX-License-Identifier: AGPL-3.0-only
"""test_backend.py — MockBackend against expectations this code did not compute
inside backend.py: sequences are literals here, the rate is checked by wall
clock, stop/max_new/cancel/capacity are checked by independent consumption.
Exit 0 on pass, 1 on any failure.
"""
import os
import sys
import threading
import time

sys.path.insert(0, "/".join(__file__.split("/")[:-1]))
from backend import Capacity, CapacityExceeded, MockBackend, Sampling, serve_default
from backend_pipe import PipeBackend

FAILURES = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("FAIL:", msg)


def test_replay_and_rate():
    b = MockBackend({"c1": list(range(100, 140))}, rate=200.0)
    s = b.start("c1", [1, 2, 3], Sampling(), max_new=40, stop_ids=[])
    t0 = time.monotonic()
    got = list(s)
    dt = time.monotonic() - t0
    s.close()
    check(got == list(range(100, 140)), f"replay mismatch: {got[:5]}... len {len(got)}")
    # 40 tokens at 200/s spans ~39 gaps ~ 0.195 s; allow generous bounds
    check(0.1 < dt < 0.6, f"rate wrong: 40 tokens took {dt:.3f}s at 200/s")


def test_stop_and_max_new():
    b = MockBackend({"c": [10, 11, 99, 12, 13]}, rate=1000.0)
    s = b.start("c", [0], Sampling(), max_new=10, stop_ids=[99])
    got = list(s)
    s.close()
    check(got == [10, 11], f"stop id not honored: {got}")
    b = MockBackend({"c": [10, 11, 99, 12, 13]}, rate=1000.0)
    s = b.start("c", [0], Sampling(), max_new=2, stop_ids=[])
    got = list(s)
    s.close()
    check(got == [10, 11], f"max_new not honored: {got}")


def test_cancel():
    b = MockBackend({"c": list(range(1000))}, rate=20.0)
    s = b.start("c", [0], Sampling(), max_new=1000, stop_ids=[])
    first = next(iter(s))
    check(first == 0, "first id")  # range(1000) starts at 0
    b.cancel("c")
    got = []
    try:
        for tid in s:
            got.append(tid)
    except Exception as e:
        check(type(e).__name__ == "Cancelled", f"cancel raised {type(e).__name__}")
    check(len(got) <= 2, f"cancel did not stop the stream: {len(got)} more ids")
    b.cancel("c")  # idempotent
    b.cancel("nope")  # unknown ignored
    s.close()


def test_capacity():
    b = MockBackend({"x": [7]}, rate=5.0, max_conversations=2, max_positions=100)
    cap = b.capacity()
    check(cap == Capacity(2, 100) if hasattr(Capacity, "__eq__") else
          (cap.max_conversations, cap.max_positions) == (2, 100), "capacity reported")
    s1 = b.start("a", [1] * 90, Sampling(), max_new=10, stop_ids=[])
    check(b.active() == 1, "active count")
    try:
        b.start("b", [1] * 95, Sampling(), max_new=10, stop_ids=[])
        check(False, "positions cap not enforced")
    except CapacityExceeded:
        pass
    s1.close()
    b.cancel("a")
    s2 = b.start("b", [1] * 10, Sampling(), max_new=10, stop_ids=[])
    s3 = b.start("c", [1] * 10, Sampling(), max_new=10, stop_ids=[])
    try:
        b.start("d", [1] * 10, Sampling(), max_new=10, stop_ids=[])
        check(False, "conversation cap not enforced")
    except CapacityExceeded:
        pass
    for s in (s2, s3):
        list(s)
        s.close()


def test_default():
    b = serve_default()
    s = b.start("anything", [0], Sampling(), max_new=5, stop_ids=[])
    got = list(s)
    s.close()
    check(len(got) == 5, f"default sequence length {len(got)}")


FAKE_ENGINE = r'''
import sys, time, threading
time.sleep(0.3); print("caps cancel join", flush=True)
def write(slot, n):
    for i in range(n): print(slot, 100 + i, flush=True); time.sleep(0.02)
    print(slot, "end length", flush=True)
for line in sys.stdin:
    f = line.split()
    if len(f) > 3: threading.Thread(target=write, args=(f[0], int(f[-1])), daemon=True).start()
'''


def until(test, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if test():
            return True
        time.sleep(0.02)
    return False


def answer(stream, out):
    try:
        for tid in stream:
            out.append(tid)
        out.append("end")
    except Exception as e:
        out.append("told")


def test_engine_killed():
    """The engine dies while it writes, while it idles, and while a request is handed over: every client is told,
    and the engine is loaded again without waiting for a request (a client may be waiting for /health to say ready)."""
    b = PipeBackend([sys.executable, "-c", FAKE_ENGINE], batch_size=4, batch_window=0.01)
    try:
        check(until(lambda: b.health() == "ready"), "fake engine did not start")
        outs = [[], []]
        ts = [threading.Thread(target=answer, args=(b.start(f"w{i}", [1, 2], Sampling(), 500, []), outs[i]), daemon=True) for i in range(2)]
        [t.start() for t in ts]
        check(until(lambda: all(len(o) > 3 for o in outs)), "no words before the kill")
        b._proc.kill()
        [t.join(3) for t in ts]
        check([o[-1] for o in outs] == ["told", "told"], f"clients of a killed engine got {[o[-1] for o in outs]}")
        check(until(lambda: b.health() == "ready"), "not loaded again after dying while writing")
        b._proc.kill()
        check(until(lambda: b.engine_starts == 3 and b.health() == "ready"), "not loaded again after dying while idle")
        out = []
        answer(b.start("next", [1, 2], Sampling(), 3, []), out)
        check(out == [100, 101, 102, "end"], f"first answer afterwards: {out}")

        # a request is handed over just as the engine dies: the one already writing must be told too
        old, first = b._proc, []
        t = threading.Thread(target=answer, args=(b.start("writing", [1, 2], Sampling(), 500, []), first), daemon=True)
        t.start()
        until(lambda: len(first) > 3)

        class Broken:
            def write(self, s):
                old.kill()
                time.sleep(0.0)
                raise BrokenPipeError("gone")

            def flush(self):
                pass

            def close(self):
                pass
        old.stdin, keep = Broken(), old.stdin
        second = []
        answer(b.start("handed", [1, 2], Sampling(), 5, []), second)
        t.join(3)
        keep.close()
        check(second == ["told"], f"the request handed over got {second}")
        check(first[-1] == "told", "the session that was writing was never told")
        check(until(lambda: b.health() == "ready"), "not loaded again after a failed hand-over")
    finally:
        b.shutdown()
    n = b.engine_starts
    time.sleep(0.6)
    check(b.engine_starts == n and b.health() == "stopped", "shutdown started an engine")


def test_engine_that_cannot_load():
    b = PipeBackend([sys.executable, "-c", "raise SystemExit(3)"], batch_size=1)
    time.sleep(1.0)
    check(b.engine_starts == 1, f"an engine that never loads was started {b.engine_starts} times")
    b.shutdown()
    b = PipeBackend([sys.executable, "-c", "print('caps cancel join', flush=True)"], batch_size=1)
    time.sleep(1.5)
    check(b.engine_starts == 4, f"an engine that always dies was started {b.engine_starts} times")
    b.shutdown()


def test_client_hangs_up():
    """Nothing is written while a prompt is read, so the server has to look by itself whether the client is still there."""
    import json as j, socket, threading, server
    class Slow(MockBackend):                    # says nothing for 4 s, as an engine that reads a long prompt
        def _replay(self, conv, *a):
            for _ in range(80):
                time.sleep(0.05)
                if conv.cancelled:
                    break
            super()._replay(conv, *a)
    b = Slow([[7, 8, 9, 10]], rate=1000.0)
    srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    srv.chat, srv.backend, srv.monitor, srv.api_key = server.load_adapter("mock_chat"), b, None, None
    srv.default_max_tokens, srv.fit_answers, srv.default_sampling, srv.engine_announces = 16, False, (0.0, 1.0), False
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    def call(path, stream):
        body = j.dumps({"model": "m", "max_tokens": 4, "stream": stream, "messages": [{"role": "user", "content": "hi"}]}).encode()
        s = socket.create_connection(srv.server_address)
        s.sendall(b"POST " + path + b" HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        return s
    for path in (b"/v1/chat/completions", b"/v1/messages"):
        for stream in (True, False):
            s = call(path, stream)
            check(until(lambda: b.active() == 1), f"{path} never started")
            t0 = time.time(); s.close()
            check(until(lambda: b.active() == 0, 2.5), f"{path} stream={stream}: still at work {time.time() - t0:.1f} s after the client hung up")
            s, got = call(path, stream), b""    # one that stays gets its answer, silence or not
            while x := s.recv(65536):
                got += x
            check(b" 200 " in got.split(b"\r\n")[0] and b"cancelled" not in got and len(got) > 200, f"{path} stream={stream}: a patient client got {got[:200]!r}")
    srv.shutdown()


def test_steering():
    """Off unless asked for; asked for by "steer" or by the model's second name; refused, not ignored, when the engine cannot."""
    import http.client, json as j, tempfile
    from http.server import ThreadingHTTPServer
    from server import Handler, load_adapter
    from backend_pipe import PipeBackend
    for caps, samples in ((True, True), (False, True), (True, False)):
        can = caps and samples
        with tempfile.TemporaryDirectory() as d:
            eng, log = d + "/e.py", d + "/asked"
            open(eng, "w").write(f"""
import sys
print("caps cancel join reject sample{' steer' if caps else ''}", flush=True)
for line in sys.stdin:
    if not line.strip(): continue
    open({log!r}, "a").write(line); s = line.split()[0]; print(s, 65, flush=True); print(s, "end length", flush=True)
""")
            b = PipeBackend([sys.executable, eng], batch_size=2, samples=samples)
            check(until(lambda: b._stdout_started), "engine not up"); check(b.steers == can, f"caps steer read as {b.steers}")
            srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler); srv.daemon_threads = True; srv.backend, srv.chat, srv.api_key = b, load_adapter("mock_chat"), None
            srv.default_max_tokens, srv.fit_answers, srv.default_sampling, srv.engine_announces = 16, False, (0.0, 1.0), False
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            def tail(line): f = line.split(); return " ".join(f[2 + int(f[1]):]) if f else ""
            def ask(path, **more):
                c = http.client.HTTPConnection(*srv.server_address, timeout=10); n = len(open(log).readlines()) if os.path.exists(log) else 0
                c.request("GET" if path.endswith("models") else "POST", path, None if path.endswith("models") else j.dumps({"max_tokens": 4, "messages": [{"role": "user", "content": "hi"}], **more})); r = c.getresponse(); out = j.loads(r.read())
                return r.status, out, tail((open(log).readlines()[n:] or [""])[0]) if os.path.exists(log) else ""
            names = [m["id"] for m in ask("/v1/models")[1]["data"]]; check(names == ([srv.chat.model_id, srv.chat.model_id + "-steered"] if can else [srv.chat.model_id]), f"models {names}")
            m0 = ask("/v1/models")[1]["data"][0]; check("reasoning_efforts" not in m0, f"levels named for a model without them: {m0}")
            srv.chat.effort_values, srv.chat.effort_default = ["high", "low", "xhigh"], "high"; m0 = ask("/v1/models")[1]["data"][0]; del srv.chat.effort_values, srv.chat.effort_default
            check(m0.get("reasoning_efforts") == ["low", "high", "xhigh"] and m0.get("reasoning_effort_default") == "high", f"thinking levels in the model list: {m0}")
            for path in ("/v1/chat/completions", "/v1/messages"):
                for more, want in (({"model": "Tiny"}, "4"), ({"model": "Tiny", "steer": False}, "4"), *([({"model": "Tiny", "temperature": .5, "seed": 7}, "4 0.5 1 64 7")] if samples else []), ({"model": "Tiny-steered", "steer": False}, "4")):
                    st, out, got = ask(path, **more); check(st == 200 and got == want, f"{path} {more}: {st} {got!r}")
                for more, want in (({"model": "Tiny", "steer": True}, "4 steer 1"), ({"model": "Tiny-steered"}, "4 steer 1"), ({"model": "Tiny", "steer": .5, "temperature": .5, "seed": 7}, "4 0.5 1 64 7 steer 0.5")):
                    st, out, got = ask(path, **more); check((st, got) == ((200, want) if can else (400, "")), f"{path} {more} can={can} samples={samples}: {st} {got!r} {out}")
                check(ask(path, model="Tiny", steer="yes")[0] == 400 and ask(path, model="Tiny", steer=3)[0] == 400, "nonsense taken")
            srv.shutdown(); b.close() if hasattr(b, "close") else None


for fn in (test_replay_and_rate, test_stop_and_max_new, test_cancel,
           test_capacity, test_default, test_engine_killed,
           test_engine_that_cannot_load, test_client_hangs_up, test_steering):
    fn()

if FAILURES:
    print(f"TEST_BACKEND FAILED: {len(FAILURES)} problems")
    sys.exit(1)
print("TEST_BACKEND PASS")
sys.exit(0)
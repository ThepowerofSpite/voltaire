#!/usr/bin/env python3 -I
# SPDX-License-Identifier: AGPL-3.0-only
"""test_backend_pipe.py — checks for backend_pipe.py with a fake engine.

The fake engine is a persistent script speaking the agreed line protocol:
stdin '<slot> <prompt_len> ids... <max_tokens>' lines, blank line ends batch;
stdout '<slot> <id>' and '<slot> end [stop|length]'.  Its token values are
deterministic literals computed here (base + batch_salt*batch + slot*stride +
step), independent of the backend.  Covers: two consecutive batches, mixed
prompt/max_tokens lengths, streaming from a slow engine, stop-id end and drain,
engine-suppressed stop reasoning, client cancel without killing the engine,
engine death mid-batch -> 502 and restart on next request, options, capacity,
temperature rejection, and malformed/bad engine command.

Run with a 60 s limit; exits non-zero on failure or timeout:
  serve/.venv/bin/python -I serve/test_backend_pipe.py
"""
from __future__ import annotations

import json
import os
import shlex
import signal
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from backend import CapacityExceeded, Cancelled, Sampling  # noqa: E402
import server  # noqa: E402,F401  (so backend_pipe raises server.ApiError)
from backend_pipe import PipeBackend  # noqa: E402

FAILURES: list[str] = []


class LimitExceeded(Exception):
    pass


def _on_alarm(signum, frame):
    raise LimitExceeded("60 s test limit exceeded")


signal.signal(signal.SIGALRM, _on_alarm)
signal.alarm(60)


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("FAIL:", msg)


FAKE_ENGINE = r'''#!/usr/bin/env python3
import json, os, queue, sys, threading, time

cfg = json.loads(open(sys.argv[1]).read())
log_path = cfg["log"]
announce = bool(cfg.get("announce_cancel", False))

def log(obj):
    with open(log_path, "a") as f:
        f.write(json.dumps(obj) + "\n")

def noise(msg):
    if cfg.get("stderr_noise"):
        sys.stderr.write("diag: %s\n" % msg)
        sys.stderr.flush()

if announce:
    sys.stdout.write("caps cancel\n")
    sys.stdout.flush()
log({"event": "start", "pid": os.getpid()})
noise("99 123")

in_q = None
if announce:
    in_q = queue.Queue()
    def reader():
        try:
            while True:
                line = sys.stdin.readline()
                if line == "":
                    in_q.put(None)
                    break
                in_q.put(line)
        except Exception:
            in_q.put(None)
    threading.Thread(target=reader, daemon=True).start()

pending_lines = []
eof_flag = False

def get_line(block=True):
    global eof_flag
    if pending_lines:
        return pending_lines.pop(0)
    if not announce:
        return sys.stdin.readline()
    if eof_flag:
        return ""
    try:
        item = in_q.get() if block else in_q.get_nowait()
    except queue.Empty:
        return None
    if item is None:
        eof_flag = True
        return ""
    return item

def drain_cancels(states, batch):
    global eof_flag
    if not announce:
        return
    while True:
        line = get_line(block=False)
        if line is None:
            return
        if line == "":
            eof_flag = True
            return
        s = line.strip()
        if not s:
            continue
        f = s.split()
        if len(f) == 2 and f[1] == "cancel":
            try:
                slot = int(f[0])
            except ValueError:
                continue
            st = states.get(slot)
            if st is not None and not st["done"]:
                st["done"] = True
                log({"event": "cancel", "pid": os.getpid(), "batch": batch,
                     "slot": slot, "emitted": st["emitted"]})
                sys.stdout.write("%d end cancel\n" % slot)
                sys.stdout.flush()
            continue
        pending_lines.append(line)

batch = 0
while True:
    first = get_line(block=True)
    if first == "":
        break
    if first is None:
        continue
    if first.strip() == "":
        continue
    ff = first.split()
    if announce and len(ff) == 2 and ff[1] == "cancel":
        continue
    reqs = []
    line = first
    while line != "" and line.strip() != "":
        sline = line.strip()
        f = sline.split()
        if announce and len(f) == 2 and f[1] == "cancel":
            line = get_line(block=True)
            if line is None:
                line = ""
            continue
        try:
            slot = int(f[0])
            L = int(f[1])
            if len(f) != 3 + L:
                raise ValueError("length")
            ids = [int(x) for x in f[2:2 + L]]
            mx = int(f[2 + L])
        except Exception:
            sys.stderr.write("bad request line: %r\n" % line)
            sys.exit(2)
        reqs.append({"slot": slot, "len": L, "ids": ids, "max_tokens": mx})
        line = get_line(block=True)
        if line is None:
            line = ""
    log({"event": "batch", "pid": os.getpid(), "batch": batch, "reqs": reqs})
    noise("batch %d" % batch)
    die = None
    for p in cfg.get("die_files", []):
        if os.path.exists(p):
            try:
                os.unlink(p)
            except OSError:
                pass
            die = int(cfg.get("die_after_tokens", 1))
            break
    states = {}
    for r in reqs:
        slot = r["slot"]
        toks = [int(cfg.get("base", 1000)) + int(cfg.get("batch_salt", 100)) * batch
                + slot * int(cfg.get("slot_stride", 10)) + step
                for step in range(r["max_tokens"])]
        inject = cfg.get("inject", {}).get("%d:%d" % (batch, slot))
        if inject:
            for k, v in inject.items():
                idx = int(k)
                if idx < len(toks):
                    toks[idx] = int(v)
        states[slot] = {"r": r, "toks": toks, "i": 0, "done": False, "emitted": 0}

    def endline(slot, reason):
        if cfg.get("end_reason", True):
            return "%d end %s\n" % (slot, reason)
        return "%d end\n" % slot

    maxsteps = max((r["max_tokens"] for r in reqs), default=0)
    emitted = 0
    for step in range(maxsteps):
        if announce:
            drain_cancels(states, batch)
        for r in reqs:
            slot = r["slot"]
            st = states[slot]
            if st["done"]:
                continue
            if announce:
                drain_cancels(states, batch)
                if st["done"]:
                    continue
            early = (cfg.get("early_end", {}).get("%d:%d" % (batch, slot))
                     or cfg.get("early_end", {}).get("*:%d" % slot))
            if early and st["i"] == int(early["after"]):
                if early.get("emit_id") is not None:
                    sys.stdout.write("%d %d\n" % (slot, int(early["emit_id"])))
                    sys.stdout.flush()
                    st["emitted"] += 1
                    emitted += 1
                    if die is not None and emitted >= die:
                        log({"event": "die", "pid": os.getpid(), "batch": batch})
                        sys.exit(int(cfg.get("die_rc", 3)))
                reason = early.get("reason", "stop")
                sys.stdout.write(endline(slot, reason))
                sys.stdout.flush()
                st["done"] = True
                continue
            tid = st["toks"][st["i"]]
            sys.stdout.write("%d %d\n" % (slot, tid))
            sys.stdout.flush()
            st["emitted"] += 1
            emitted += 1
            if die is not None and emitted >= die:
                log({"event": "die", "pid": os.getpid(), "batch": batch})
                sys.exit(int(cfg.get("die_rc", 3)))
            delay = float(cfg.get("delay", 0))
            if delay:
                end_t = time.monotonic() + delay
                while True:
                    if announce:
                        drain_cancels(states, batch)
                    if st["done"]:
                        break
                    rem = end_t - time.monotonic()
                    if rem <= 0:
                        break
                    time.sleep(min(0.005, rem))
            if st["done"]:
                continue
            st["i"] += 1
            if st["i"] >= len(st["toks"]):
                sys.stdout.write(endline(slot, "length"))
                sys.stdout.flush()
                st["done"] = True
    if announce:
        drain_cancels(states, batch)
    log({"event": "batch_done", "pid": os.getpid(), "batch": batch,
         "emitted": {str(s): states[s]["emitted"] for s in states}})
    if cfg.get("exit_after_batch") == batch:
        log({"event": "exit_between", "pid": os.getpid(), "batch": batch})
        sys.exit(int(cfg.get("exit_rc", 0)))
    batch += 1
'''


def make(tmp: Path, cfg: dict):
    fake = tmp / "fake_engine.py"
    fake.write_text(FAKE_ENGINE)
    fake.chmod(0o755)
    log = tmp / "engine.log"
    cfg = dict(cfg)
    cfg["log"] = str(log)
    cfg_path = tmp / "engine.json"
    cfg_path.write_text(json.dumps(cfg))
    return fake, cfg_path, log


FAKE_SSH_WRAPPER = r'''#!/bin/bash
# Fake ssh-like wrapper: stdin -> cat -> engine stdin, engine stdout -> cat -> stdout;
# engine stderr stays on wrapper stderr (separate from protocol).
set -u
d=$(mktemp -d) || exit 1
cleanup(){ rm -rf "$d"; }
trap cleanup EXIT
mkfifo "$d/in" "$d/out" || exit 1
cat <&0 > "$d/in" 2>/dev/null & c1=$!
cat "$d/out" & c2=$!
"$@" < "$d/in" > "$d/out" &
e=$!
wait "$e"; rc=$?
kill "$c1" "$c2" 2>/dev/null
wait "$c1" "$c2" 2>/dev/null
exit "$rc"
'''


def make_wrapper(tmp: Path) -> Path:
    w = tmp / "fake_ssh.sh"
    w.write_text(FAKE_SSH_WRAPPER)
    w.chmod(0o755)
    return w


def read_log(log: Path) -> list[dict]:
    if not log.exists():
        return []
    return [json.loads(l) for l in log.read_text().splitlines() if l.strip()]


def drain(stream, out=None):
    if out is None:
        out = []
    try:
        for tid in stream:
            out.append(tid)
    except Exception as e:
        return out, e
    return out, None


def test_two_batches_mixed_lengths():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        fake, cfg, log = make(tmp, {"end_reason": True, "batch_salt": 100,
                                    "slot_stride": 10})
        b = PipeBackend([str(fake), str(cfg)], batch_size=8, batch_window=0.15,
                        max_positions=1000, require_end_reason=True)
        try:
            pA, pB = [1, 2, 3], [4, 5, 6, 7, 8]
            sA = b.start("A", pA, Sampling(), 2, [])
            sB = b.start("B", pB, Sampling(), 4, [])
            gotA, gotB = list(sA), list(sB)
            check(gotA == [1000, 1001], f"batch0 A {gotA} != [1000, 1001]")
            check(gotB == [1010, 1011, 1012, 1013],
                  f"batch0 B {gotB} != [1010, 1011, 1012, 1013]")
            check(sA.stopped_by is None and sB.stopped_by is None,
                  "batch0 unexpected stopped_by")
            sA.close(); sB.close()

            pC, pD = [9, 9, 9, 9, 9, 9], [10, 11]
            sC = b.start("C", pC, Sampling(), 3, [])
            sD = b.start("D", pD, Sampling(), 1, [])
            gotC, gotD = list(sC), list(sD)
            check(gotC == [1100, 1101, 1102], f"batch1 C {gotC} != [1100, 1101, 1102]")
            check(gotD == [1110], f"batch1 D {gotD} != [1110]")
            sC.close(); sD.close()
            check(b.engine_starts == 1, f"engine starts {b.engine_starts} != 1")
        finally:
            b.shutdown()
        ev = read_log(log)
        starts = [e for e in ev if e["event"] == "start"]
        batches = [e for e in ev if e["event"] == "batch"]
        check(len(starts) == 1, f"expected 1 engine start, got {len(starts)}")
        check(len(batches) == 2, f"expected 2 batches, got {len(batches)}")
        if len(batches) == 2:
            b0, b1 = batches
            check(b0["pid"] == b1["pid"] == starts[0]["pid"],
                  "two batches did not use the same persistent pid")
            check(b0["reqs"] == [
                {"slot": 0, "len": 3, "ids": pA, "max_tokens": 2},
                {"slot": 1, "len": 5, "ids": pB, "max_tokens": 4}],
                f"batch0 request lines {b0['reqs']}")
            check(b1["reqs"] == [
                {"slot": 0, "len": 6, "ids": pC, "max_tokens": 3},
                {"slot": 1, "len": 2, "ids": pD, "max_tokens": 1}],
                f"batch1 request lines {b1['reqs']}")


def test_stop_id_and_drain():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        fake, cfg, log = make(tmp, {
            "end_reason": True, "batch_salt": 100, "slot_stride": 10,
            "inject": {"0:0": {"2": 999}},
        })
        b = PipeBackend([str(fake), str(cfg)], batch_size=4, batch_window=0.1,
                        max_positions=1000, require_end_reason=True)
        try:
            sA = b.start("A", [1, 2], Sampling(), 5, [999])
            sB = b.start("B", [3, 4], Sampling(), 2, [])
            gotA, gotB = list(sA), list(sB)
            check(gotA == [1000, 1001], f"stop A ids {gotA} != [1000, 1001]")
            check(sA.stopped_by == 999, f"stop A stopped_by {sA.stopped_by} != 999")
            check(gotB == [1010, 1011], f"B while A stopped {gotB}")
            sA.close(); sB.close()
            # engine must still be alive; its remaining A tokens are drained
            sC = b.start("C", [5, 6], Sampling(), 2, [])
            gotC = list(sC)
            check(gotC == [1100, 1101], f"next batch C {gotC} != [1100, 1101]")
            sC.close()
            check(b.engine_starts == 1, f"engine restarted after stop ({b.engine_starts})")
        finally:
            b.shutdown()
        batches = [e for e in read_log(log) if e["event"] == "batch"]
        check(len(batches) == 2 and len({e["pid"] for e in batches}) == 1,
              "engine process changed after stop id")


def test_mistral_printed_stop_token():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        fake, cfg, log = make(tmp, {
            "end_reason": True, "batch_salt": 100, "slot_stride": 10,
            "early_end": {"0:0": {"after": 1, "emit_id": 2, "reason": "stop"}},
        })
        b = PipeBackend([str(fake), str(cfg)], batch_size=4, batch_window=0.05,
                        max_positions=1000, require_end_reason=True)
        try:
            s = b.start("A", [1, 2], Sampling(), 4, [2])   # Mistral adapter stop id
            got = list(s)
            check(got == [1000], f"mistral printed stop ids {got} != [1000]")
            check(s.stopped_by == 2, f"mistral printed stop stopped_by {s.stopped_by} != 2")
            s.close()
            s2 = b.start("B", [3, 4], Sampling(), 2, [])
            got2 = list(s2)
            check(got2 == [1100, 1101], f"mistral next batch {got2} != [1100, 1101]")
            s2.close()
            check(b.engine_starts == 1, "mistral stop killed engine")
        finally:
            b.shutdown()


def test_qwen_bare_end_fallback():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        fake, cfg, log = make(tmp, {
            "end_reason": False, "batch_salt": 100, "slot_stride": 10,
            "early_end": {"0:0": {"after": 1, "emit_id": None, "reason": "length"}},
        })
        b = PipeBackend([str(fake), str(cfg)], batch_size=4, batch_window=0.05,
                        max_positions=1000, require_end_reason=False)
        try:
            sA = b.start("A", [1, 2], Sampling(), 4, [777])
            gotA = list(sA)
            check(gotA == [1000], f"qwen early end ids {gotA} != [1000]")
            # bare end has no reason: backend attributes to first stop id
            check(sA.stopped_by == 777, f"qwen fallback stopped_by {sA.stopped_by} != 777")
            sA.close()
            sB = b.start("B", [3, 4], Sampling(), 2, [])
            gotB = list(sB)
            check(gotB == [1100, 1101], f"qwen batch2 {gotB} != [1100, 1101]")
            sB.close()
            check(b.engine_starts == 1, "qwen engine restarted unexpectedly")
        finally:
            b.shutdown()

        # require_end_reason=True on the same bare-end engine is a protocol error
        b2 = PipeBackend([str(fake), str(cfg)], batch_size=4, batch_window=0.05,
                         max_positions=1000, require_end_reason=True)
        try:
            s = b2.start("X", [1, 2], Sampling(), 2, [])
            got, err = drain(s)
            check(got == [1000], f"required-reason partial ids {got} != [1000]")
            check(err is not None and type(err).__name__ == "ApiError"
                  and getattr(err, "status", None) == 502
                  and "missing end reason" in str(err),
                  f"required-reason error wrong: {type(err).__name__} {err}")
            s.close()
        finally:
            b2.shutdown()


def test_slow_streaming():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        fake, cfg, log = make(tmp, {"end_reason": True, "delay": 0.2,
                                    "batch_salt": 100, "slot_stride": 10})
        b = PipeBackend([str(fake), str(cfg)], batch_size=4, batch_window=0.05,
                        max_positions=1000)
        try:
            t0 = time.monotonic()
            sA = b.start("A", [1, 2], Sampling(), 3, [])
            sB = b.start("B", [3, 4, 5], Sampling(), 3, [])
            first = next(sA)
            t_first = time.monotonic() - t0
            check(first == 1000, f"slow first token {first} != 1000")
            check(t_first < 0.8, f"first token not streamed early: {t_first:.2f}s")
            gotA = [first] + list(sA)
            gotB = list(sB)
            total = time.monotonic() - t0
            check(gotA == [1000, 1001, 1002], f"slow A {gotA}")
            check(gotB == [1010, 1011, 1012], f"slow B {gotB}")
            check(total >= 0.8, f"slow engine finished too fast ({total:.2f}s)")
            check(t_first < total - 0.5, "streaming did not overlap generation")
            sA.close(); sB.close()
        finally:
            b.shutdown()


def test_cancel_mid_batch():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        fake, cfg, log = make(tmp, {"end_reason": True, "delay": 0.05,
                                    "batch_salt": 100, "slot_stride": 10})
        b = PipeBackend([str(fake), str(cfg)], batch_size=4, batch_window=0.05,
                        max_positions=1000)
        try:
            sA = b.start("A", [1, 2], Sampling(), 6, [])
            sB = b.start("B", [3, 4], Sampling(), 3, [])
            first = next(sA)
            check(first == 1000, f"cancel first token {first} != 1000")
            b.cancel("A")
            gotA = [first]
            got_cancel = False
            try:
                for tid in sA:
                    gotA.append(tid)
                    if len(gotA) > 3:
                        break
            except Cancelled:
                got_cancel = True
            check(got_cancel, f"cancel did not raise Cancelled (got {gotA})")
            gotB = list(sB)
            check(gotB == [1010, 1011, 1012], f"slot B after cancel {gotB}")
            sA.close(); sB.close()
            sC = b.start("C", [5, 6], Sampling(), 2, [])
            gotC = list(sC)
            check(gotC == [1100, 1101], f"batch after cancel {gotC} != [1100, 1101]")
            sC.close()
            check(b.engine_starts == 1, f"engine restarted after cancel ({b.engine_starts})")
            check(b.cancel_announced is False and b.cancel_enabled is False,
                  "old engine without caps should have cancel off")
        finally:
            b.shutdown()
        ev = read_log(log)
        starts = [e for e in ev if e["event"] == "start"]
        check(len(starts) == 1, f"cancel killed/restarted engine: {len(starts)} starts")
        check(not [e for e in ev if e["event"] == "cancel"],
              "old engine without caps received a cancel line")
        done = [e for e in ev if e["event"] == "batch_done" and e["batch"] == 0]
        check(len(done) == 1 and done[0]["emitted"].get("0") == 6,
              f"old engine should keep generating cancelled slot to max: {done}")


def test_cancel_line_cap_ends_slot_at_once():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        fake, cfg, log = make(tmp, {
            "end_reason": True, "delay": 0.1, "announce_cancel": True,
            "batch_salt": 100, "slot_stride": 10,
        })
        b = PipeBackend([str(fake), str(cfg)], batch_size=4, batch_window=0.05,
                        max_positions=1000, require_end_reason=True)
        try:
            t0 = time.monotonic()
            sA = b.start("A", [1, 2], Sampling(), 25, [])
            sB = b.start("B", [3, 4], Sampling(), 3, [])
            first = next(sA)
            check(first == 1000, f"cap cancel first token {first} != 1000")
            check(b.cancel_announced is True and b.cancel_enabled is True,
                  f"caps cancel not enabled: announced={b.cancel_announced} "
                  f"enabled={b.cancel_enabled}")
            b.cancel("A")
            gotA = [first]
            got_cancel = False
            try:
                for tid in sA:
                    gotA.append(tid)
            except Cancelled:
                got_cancel = True
            check(got_cancel, f"cap cancel did not raise Cancelled (got {gotA})")
            check(len(gotA) <= 2, f"cancelled slot delivered too many tokens: {gotA}")
            gotB = list(sB)
            check(gotB == [1010, 1011, 1012], f"other slot after cap cancel {gotB}")
            sA.close(); sB.close()
            sC = b.start("C", [5, 6], Sampling(), 2, [])
            gotC = list(sC)
            elapsed = time.monotonic() - t0
            check(gotC == [1100, 1101], f"batch after cap cancel {gotC} != [1100, 1101]")
            check(elapsed < 1.2,
                  f"cancelled slot did not end at once (next batch at {elapsed:.2f}s)")
            sC.close()
            check(b.engine_starts == 1, "cap cancel restarted engine")
        finally:
            b.shutdown()
        ev = read_log(log)
        cancels = [e for e in ev if e["event"] == "cancel"]
        check(len(cancels) == 1 and cancels[0]["slot"] == 0
              and cancels[0]["emitted"] == 1,
              f"expected one engine cancel for slot 0 after 1 token: {cancels}")
        bd = [e for e in ev if e["event"] == "batch_done" and e["batch"] == 0]
        check(len(bd) == 1 and bd[0]["emitted"].get("0") == 1
              and bd[0]["emitted"].get("1") == 3,
              f"cap cancel batch emitted counts wrong: {bd}")
        check(not [e for e in ev if e["event"] == "batch" and e["batch"] == 0
                   and e["reqs"][0]["max_tokens"] != 25],
              "batch 0 request changed")


def test_cancel_option_off_with_announcing_engine():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        fake, cfg, log = make(tmp, {
            "end_reason": False, "delay": 0.03, "announce_cancel": True,
            "batch_salt": 100, "slot_stride": 10,
        })
        b = PipeBackend([str(fake), str(cfg)], batch_size=4, batch_window=0.05,
                        max_positions=1000, cancel_line=False)
        try:
            sA = b.start("A", [1, 2], Sampling(), 5, [])
            sB = b.start("B", [3, 4], Sampling(), 3, [])
            first = next(sA)
            check(first == 1000, f"no-cancel option first token {first} != 1000")
            b.cancel("A")
            gotA = [first]
            got_cancel = False
            try:
                for tid in sA:
                    gotA.append(tid)
            except Cancelled:
                got_cancel = True
            check(got_cancel, "no-cancel option did not raise Cancelled")
            check(list(sB) == [1010, 1011, 1012], "no-cancel option affected slot B")
            sA.close(); sB.close()
            sC = b.start("C", [5, 6], Sampling(), 2, [])
            check(list(sC) == [1100, 1101], "no-cancel option next batch wrong")
            sC.close()
            check(b.cancel_announced is True and b.cancel_enabled is False,
                  "caps line should be consumed but cancel disabled by option")
        finally:
            b.shutdown()
        ev = read_log(log)
        check(not [e for e in ev if e["event"] == "cancel"],
              "cancel line sent despite cancel_line=False")
        bd = [e for e in ev if e["event"] == "batch_done" and e["batch"] == 0]
        check(len(bd) == 1 and bd[0]["emitted"].get("0") == 5,
              f"option-off engine should generate cancelled slot to max: {bd}")
        starts = [e for e in ev if e["event"] == "start"]
        check(len(starts) == 1, f"option-off restarted engine: {len(starts)}")


def test_stop_id_sends_cancel_with_cap():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        fake, cfg, log = make(tmp, {
            "end_reason": True, "delay": 0.04, "announce_cancel": True,
            "batch_salt": 100, "slot_stride": 10,
            "inject": {"0:0": {"2": 999}},
        })
        b = PipeBackend([str(fake), str(cfg)], batch_size=4, batch_window=0.05,
                        max_positions=1000, require_end_reason=True)
        try:
            t0 = time.monotonic()
            sA = b.start("A", [1, 2], Sampling(), 20, [999])
            gotA = list(sA)
            dt = time.monotonic() - t0
            check(gotA == [1000, 1001], f"stop-with-cap ids {gotA} != [1000, 1001]")
            check(sA.stopped_by == 999, f"stop-with-cap stopped_by {sA.stopped_by}")
            sA.close()
            sB = b.start("B", [3, 4], Sampling(), 2, [])
            check(list(sB) == [1100, 1101], "stop-with-cap next batch wrong")
            sB.close()
            check(dt < 0.7, f"stop-with-cap did not stop early ({dt:.2f}s)")
            check(b.engine_starts == 1, "stop-with-cap restarted engine")
        finally:
            b.shutdown()
        ev = read_log(log)
        cancels = [e for e in ev if e["event"] == "cancel"]
        check(len(cancels) == 1 and cancels[0]["slot"] == 0
              and cancels[0]["emitted"] == 3,
              f"stop id should send cancel after 3 tokens: {cancels}")
        bd = [e for e in ev if e["event"] == "batch_done" and e["batch"] == 0]
        check(len(bd) == 1 and bd[0]["emitted"].get("0") == 3,
              f"stop-with-cap emitted counts wrong: {bd}")


def test_engine_dies_mid_batch_and_restarts():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        flag = tmp / "die_once.flag"
        fake, cfg, log = make(tmp, {"end_reason": True, "batch_salt": 100,
                                    "slot_stride": 10, "die_files": [str(flag)],
                                    "die_after_tokens": 1, "die_rc": 3})
        b = PipeBackend([str(fake), str(cfg)], batch_size=4, batch_window=0.05,
                        max_positions=1000)
        try:
            s0 = b.start("zero", [1, 2], Sampling(), 2, [])
            got0 = list(s0)
            check(got0 == [1000, 1001], f"pre-death batch {got0} != [1000, 1001]")
            s0.close()
            pid1 = b._proc.pid
            flag.write_text("die")

            sA = b.start("A", [1, 2], Sampling(), 3, [])
            sB = b.start("B", [3, 4, 5], Sampling(), 2, [])
            gotA, errA = drain(sA)
            gotB, errB = drain(sB)
            check(gotA == [1100], f"dying batch partial A {gotA} != [1100]")
            check(errA is not None and type(errA).__name__ == "ApiError"
                  and getattr(errA, "status", None) == 502,
                  f"dying batch A error wrong: {type(errA).__name__} {errA}")
            check("died" in str(errA) and "3" in str(errA),
                  f"dying batch A message unclear: {errA}")
            check(gotB == [], f"dying batch B got tokens {gotB}")
            check(errB is not None and type(errB).__name__ == "ApiError"
                  and getattr(errB, "status", None) == 502,
                  f"dying batch B error wrong: {type(errB).__name__} {errB}")
            sA.close(); sB.close()

            sC = b.start("C", [5, 6], Sampling(), 2, [])
            gotC = list(sC)
            check(gotC == [1000, 1001], f"restarted batch {gotC} != [1000, 1001]")
            sC.close()
            check(b.engine_starts == 2, f"engine starts {b.engine_starts} != 2")
            pid2 = b._proc.pid
            check(pid2 != pid1, "restart reused the dead pid")
        finally:
            b.shutdown()
        ev = read_log(log)
        starts = [e for e in ev if e["event"] == "start"]
        dies = [e for e in ev if e["event"] == "die"]
        check(len(starts) == 2 and starts[0]["pid"] != starts[1]["pid"],
              f"expected two different engine starts: {starts}")
        check(len(dies) == 1 and dies[0]["pid"] == starts[0]["pid"],
              f"expected one death from first engine: {dies}")


def test_capacity_and_temperature_and_bad_engine():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        fake, cfg, log = make(tmp, {"end_reason": True})
        b = PipeBackend([str(fake), str(cfg)], batch_size=2, batch_window=0.05,
                        max_positions=50)
        try:
            try:
                b.start("hot", [1, 2], Sampling(temperature=0.5), 2, [])
                check(False, "temperature 0.5 accepted")
            except Exception as e:
                check(type(e).__name__ == "ApiError"
                      and getattr(e, "status", None) == 400
                      and "greedy" in str(e) and "temperature" in str(e),
                      f"temperature error wrong: {type(e).__name__} {e}")
            try:
                b.start("long", [1] * 49, Sampling(), 2, [])
                check(False, "positions capacity not enforced")
            except CapacityExceeded:
                pass
            # batch_size=2 slots plus the default waiting queue (4 x 2 = 8)
            convs = []
            try:
                for i in range(10):
                    convs.append(b.start(f"q{i}", [1, 2], Sampling(), 2, []))
                try:
                    b.start("over", [1, 2], Sampling(), 2, [])
                    check(False, "queue overflow accepted (expected CapacityExceeded)")
                except CapacityExceeded:
                    pass
            except CapacityExceeded as e:
                check(False, f"queue admission rejected after only {len(convs)}: {e}")
            for s in convs:
                s.close()
        finally:
            b.shutdown()

        bad = PipeBackend(["/nonexistent/engine-binary"], batch_size=2,
                          batch_window=0.02, max_positions=50)
        try:
            s = bad.start("x", [1, 2], Sampling(), 2, [])
            got, err = drain(s)
            check(err is not None and type(err).__name__ == "ApiError"
                  and getattr(err, "status", None) == 502
                  and "failed to start" in str(err),
                  f"bad engine error wrong: {type(err).__name__} {err}")
            s.close()
        finally:
            bad.shutdown()


def test_engine_dies_between_batches():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        fake, cfg, log = make(tmp, {
            "end_reason": True, "batch_salt": 100, "slot_stride": 10,
            "exit_after_batch": 0, "exit_rc": 4,
        })
        b = PipeBackend([str(fake), str(cfg)], batch_size=4, batch_window=0.05,
                        max_positions=1000)
        try:
            s0 = b.start("zero", [1, 2], Sampling(), 2, [])
            got0 = list(s0)
            check(got0 == [1000, 1001], f"between-batch first {got0} != [1000, 1001]")
            s0.close()
            pid1 = b._proc.pid
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and b._proc is not None and b._proc.poll() is None:
                time.sleep(0.01)
            check(b._proc is not None and b._proc.poll() == 4,
                  f"engine did not die between batches, rc "
                  f"{b._proc.poll() if b._proc else None}")
            check(b.engine_starts == 1, "unexpected restart before next request")
            # next request sees the dead process and restarts it transparently
            s1 = b.start("one", [3, 4], Sampling(), 2, [])
            got1, err1 = drain(s1)
            check(err1 is None, f"request after idle death raised {err1}")
            check(got1 == [1000, 1001],
                  f"restarted engine batch ids {got1} != [1000, 1001]")
            s1.close()
            check(b.engine_starts == 2, f"engine starts {b.engine_starts} != 2")
            pid2 = b._proc.pid
            check(pid2 != pid1, "restart after idle death reused pid")
        finally:
            b.shutdown()
        ev = read_log(log)
        starts = [e for e in ev if e["event"] == "start"]
        exits = [e for e in ev if e["event"] == "exit_between"]
        check(len(starts) == 2 and starts[0]["pid"] != starts[1]["pid"],
              f"expected two starts with different pids: {starts}")
        check(len(exits) >= 1 and exits[0]["pid"] == starts[0]["pid"],
              f"expected exit_between from first engine: {exits}")


def test_ssh_like_cat_wrapper():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        flag = tmp / "die_once.flag"
        fake, cfg, log = make(tmp, {
            "end_reason": True, "delay": 0.12, "batch_salt": 100,
            "slot_stride": 10, "stderr_noise": True,
            "die_files": [str(flag)], "die_after_tokens": 1, "die_rc": 3,
        })
        wrapper = make_wrapper(tmp)
        cmd = (f"{shlex.quote(str(wrapper))} {shlex.quote(str(fake))} "
               f"{shlex.quote(str(cfg))}")
        b = PipeBackend(cmd, batch_size=4, batch_window=0.05,
                        max_positions=1000, require_end_reason=True)
        wrapper_pid = None
        try:
            t0 = time.monotonic()
            sA = b.start("A", [1, 2], Sampling(), 3, [])
            sB = b.start("B", [3, 4, 5], Sampling(), 2, [])
            first = next(sA)
            t_first = time.monotonic() - t0
            check(first == 1000, f"wrapper first token {first} != 1000")
            check(t_first < 0.8, f"wrapper first token late: {t_first:.2f}s")
            gotA = [first] + list(sA)
            gotB = list(sB)
            total = time.monotonic() - t0
            check(gotA == [1000, 1001, 1002], f"wrapper A {gotA}")
            check(gotB == [1010, 1011], f"wrapper B {gotB}")
            check(total >= 0.3, f"wrapper slow batch too fast ({total:.2f}s)")
            check(t_first < total - 0.2, "wrapper/cat did not stream line by line")
            sA.close(); sB.close()
            check(b.engine_starts == 1, "wrapper engine count before second batch")

            sC = b.start("C", [6], Sampling(), 1, [])
            gotC = list(sC)
            check(gotC == [1100], f"wrapper second batch {gotC} != [1100]")
            sC.close()
            check(b.engine_starts == 1, "wrapper engine restarted between normal batches")
            pid1 = b._proc.pid

            flag.write_text("die")
            sD = b.start("D", [1, 2], Sampling(), 2, [])
            sE = b.start("E", [3, 4], Sampling(), 2, [])
            gotD, errD = drain(sD)
            gotE, errE = drain(sE)
            check(gotD == [1200], f"wrapper dying D {gotD} != [1200]")
            check(errD is not None and type(errD).__name__ == "ApiError"
                  and getattr(errD, "status", None) == 502
                  and "died" in str(errD) and "3" in str(errD),
                  f"wrapper dying D error {type(errD).__name__} {errD}")
            check(gotE == [] and errE is not None
                  and type(errE).__name__ == "ApiError"
                  and getattr(errE, "status", None) == 502,
                  f"wrapper dying E got {gotE}, err {errE}")
            sD.close(); sE.close()

            sF = b.start("F", [7], Sampling(), 1, [])
            gotF = list(sF)
            check(gotF == [1000], f"wrapper restarted batch {gotF} != [1000]")
            sF.close()
            check(b.engine_starts == 2, f"wrapper engine starts {b.engine_starts} != 2")
            check(b._proc.pid != pid1, "wrapper restart reused dead wrapper pid")
            wrapper_pid = b._proc.pid
        finally:
            t_s = time.monotonic()
            b.shutdown()
            dt_shutdown = time.monotonic() - t_s
            check(dt_shutdown < 2.5, f"wrapper EOF shutdown took {dt_shutdown:.2f}s")
        check(b._proc is None, "backend still holds engine after shutdown")
        if wrapper_pid is not None:
            alive = True
            try:
                os.kill(wrapper_pid, 0)
            except ProcessLookupError:
                alive = False
            except PermissionError:
                alive = True
            check(not alive, f"wrapper pid {wrapper_pid} still alive after shutdown")
        ev = read_log(log)
        starts = [e for e in ev if e["event"] == "start"]
        dies = [e for e in ev if e["event"] == "die"]
        check(len(starts) == 2 and starts[0]["pid"] != starts[1]["pid"],
              f"wrapper expected two engine starts: {starts}")
        check(len(dies) == 1 and dies[0]["pid"] == starts[0]["pid"],
              f"wrapper expected one engine death: {dies}")


def test_qwen4_capacity_option_http():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        fake, cfg, log = make(tmp, {"end_reason": True, "batch_salt": 100,
                                    "slot_stride": 10})
        b = PipeBackend([str(fake), str(cfg)], batch_size=4,
                        max_positions=100, draft_width=16, batch_window=0.02)
        srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        srv.chat = server.load_adapter("mock_chat")
        srv.backend = b
        srv.api_key = None
        srv.default_max_tokens = 64
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        port = srv.server_address[1]

        def post(body):
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())

        try:
            check(b.allows_positions(80, 6) is True, "80+6-2+16=100 should fit")
            check(b.allows_positions(80, 7) is False, "80+7-2+16=101 should not fit")
            check(b.allows_positions(100, 1) is True, "Qwen4 max_tokens=1 only needs L<=CAP")
            check(b.allows_positions(101, 1) is False, "L > CAP must fail")
            msgs = [{"role": "user", "content": f"m{i}"} for i in range(80)]
            st, obj = post({"messages": msgs, "max_tokens": 7})
            check(st == 400 and obj.get("error", {}).get("type") == "exceed_context_size_error",
                  f"Qwen4 over-capacity HTTP {st} {obj}")
            check("Qwen4" in obj.get("error", {}).get("message", "")
                  and "draft width" in obj.get("error", {}).get("message", ""),
                  f"Qwen4 capacity message unclear: {obj}")
            check([e for e in read_log(log) if e["event"] == "batch"] == [],
                  "rejected Qwen4 request was sent to engine")
            st, obj = post({"messages": msgs, "max_tokens": 6})
            check(st == 200 and obj.get("usage", {}).get("prompt_tokens") == 80
                  and obj.get("usage", {}).get("completion_tokens") == 6,
                  f"Qwen4 boundary request HTTP {st} {obj}")
        finally:
            srv.shutdown(); srv.server_close(); b.shutdown()
        batches = [e for e in read_log(log) if e["event"] == "batch"]
        check(len(batches) == 1 and len(batches[0]["reqs"]) == 1
              and batches[0]["reqs"][0]["len"] == 80
              and batches[0]["reqs"][0]["max_tokens"] == 6,
              f"Qwen4 accepted request batch {batches}")


def _pipe_http_case(reason):
    """Audit (5): engine '<slot> end length' with fewer tokens than max_tokens.

    The stream keeps the engine's end reason (end_reason); the server reports
    length / max_tokens when it says length, stop / end_turn when it says stop.
    """
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        fake, cfg, log = make(tmp, {"end_reason": True, "batch_salt": 100,
                                    "slot_stride": 10,
                                    "early_end": {"*:0": {"after": 2, "reason": reason}}})
        b = PipeBackend([str(fake), str(cfg)], batch_size=4, batch_window=0.05,
                        max_positions=1000, require_end_reason=True)
        srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        srv.chat = server.load_adapter("mock_chat")
        srv.backend = b
        srv.api_key = None
        srv.default_max_tokens = 64
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        port = srv.server_address[1]

        def post(path, body):
            req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                         data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"},
                                         method="POST")
            try:
                with urllib.request.urlopen(req, timeout=20) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())

        def post_stream_finish(body):
            import http.client
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
            conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                         {"Content-Type": "application/json"})
            r = conn.getresponse()
            text = r.read().decode()
            conn.close()
            finish = None
            for block in text.replace("\r\n", "\n").split("\n\n"):
                for line in block.split("\n"):
                    if line.startswith("data: ") and line[6:] != "[DONE]":
                        try:
                            c = json.loads(line[6:])
                        except ValueError:
                            continue
                        ch = (c.get("choices") or [{}])[0]
                        if ch.get("finish_reason"):
                            finish = ch["finish_reason"]
            return finish

        want_finish = "length" if reason == "length" else "stop"
        want_stop = "max_tokens" if reason == "length" else "end_turn"
        try:
            sA = b.start("A", [1, 2], Sampling(), 8, [])
            gotA = list(sA)
            check(gotA == [1000, 1001], f"end-{reason} ids {gotA} != [1000, 1001]")
            check(getattr(sA, "end_reason", None) == reason,
                  f"stream end_reason {getattr(sA, 'end_reason', 'MISSING')!r} != {reason!r}")
            sA.close()

            body = {"model": "voltaflow-mock",
                    "messages": [{"role": "user", "content": "x"}], "max_tokens": 8}
            st, obj = post("/v1/chat/completions", body)
            got = obj.get("choices", [{}])[0].get("finish_reason") if st == 200 else f"HTTP {st}"
            check(got == want_finish, f"finish_reason for engine end {reason}: {got!r} != {want_finish!r}")
            got = post_stream_finish(dict(body, stream=True))
            check(got == want_finish, f"stream finish_reason for engine end {reason}: {got!r} != {want_finish!r}")
            st, obj = post("/v1/messages", {"model": "voltaflow-mock", "max_tokens": 8,
                                            "messages": [{"role": "user", "content": "x"}]})
            got = obj.get("stop_reason") if st == 200 else f"HTTP {st}"
            check(got == want_stop, f"stop_reason for engine end {reason}: {got!r} != {want_stop!r}")
        finally:
            srv.shutdown(); srv.server_close(); b.shutdown()


def test_end_length_reports_length():
    _pipe_http_case("length")


def test_end_stop_control():
    _pipe_http_case("stop")


def test_queue_and_429():
    """Audit (6): beyond the engine slots a waiting queue (default 4 x batch
    size) admits requests; beyond it, 429 with Retry-After."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        fake, cfg, log = make(tmp, {"end_reason": True, "batch_salt": 100,
                                    "slot_stride": 10, "delay": 0.02})
        b = PipeBackend([str(fake), str(cfg)], batch_size=2, batch_window=0.05,
                        max_positions=1000)
        srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        srv.chat = server.load_adapter("mock_chat")
        srv.backend = b
        srv.api_key = None
        srv.default_max_tokens = 64
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        port = srv.server_address[1]
        streams = []
        try:
            for i in range(10):    # 2 slots + 8 waiting
                streams.append(b.start(f"q{i}", [1, 2], Sampling(), 1, []))
            try:
                b.start("over", [1, 2], Sampling(), 1, [])
                check(False, "queue overflow accepted (expected CapacityExceeded)")
            except CapacityExceeded:
                pass
        except CapacityExceeded as e:
            check(False, f"queue admission rejected after only {len(streams)}: {e}")

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"model": "voltaflow-mock",
                             "messages": [{"role": "user", "content": "x"}],
                             "max_tokens": 1}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                check(False, f"overflow HTTP request accepted ({r.status})")
        except urllib.error.HTTPError as e:
            check(e.code == 429, f"overflow HTTP status {e.code} != 429")
            check(e.headers.get("Retry-After") is not None,
                  f"overflow HTTP missing Retry-After (headers {dict(e.headers)})")

        for i, s in enumerate(streams):
            got, err = drain(s)
            check(err is None and len(got) == 1, f"queued q{i} got {got} err {err!r}")
            s.close()
        check(b.engine_starts == 1, f"engine restarted during queue drain ({b.engine_starts})")
        srv.shutdown(); srv.server_close(); b.shutdown()



FAKE_JOIN_ENGINE = r'''#!/usr/bin/env python3
# Fake build-13 join engine: caps cancel join, concurrent submissions.
import json, os, queue, sys, threading, time

cfg = json.loads(open(sys.argv[1]).read())
log_path = cfg["log"]
announce = cfg.get("announce", "caps cancel join")

def log(obj):
    with open(log_path, "a") as f:
        f.write(json.dumps(obj) + "\n")

log({"event": "start", "pid": os.getpid()})
if announce:
    sys.stdout.write(announce + "\n")
    sys.stdout.flush()

q = queue.Queue()
def reader():
    try:
        while True:
            line = sys.stdin.readline()
            if line == "":
                q.put(("eof", None))
                break
            q.put(("line", line))
    except Exception:
        q.put(("eof", None))
threading.Thread(target=reader, daemon=True).start()

active = {}
pending_reqs = []
cancelled = set()
eof = False
base = int(cfg.get("base", 1000))
stride = int(cfg.get("slot_stride", 10))
delay = float(cfg.get("delay", 0))
prefill_delay = float(cfg.get("prefill_delay", 0))

def emit(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()

def poll_input(block=False):
    global eof
    while True:
        try:
            kind, line = q.get(block=block, timeout=0.01 if block else 0)
        except queue.Empty:
            return None
        if kind == "eof":
            eof = True
            return None
        s = line.strip()
        if not s:
            if pending_reqs:
                reqs = pending_reqs[:]
                pending_reqs.clear()
                return reqs
            continue
        f = s.split()
        if (len(f) == 2 and f[1] == "cancel"
                and f[0].lstrip("-").isdigit()):
            slot = int(f[0])
            if slot in active and not active[slot]["ended"]:
                cancelled.add(slot)
                log({"event": "cancel", "slot": slot, "emitted": active[slot]["emitted"]})
            continue
        pending_reqs.append(f)
        if not block:
            continue

def poll_cancels():
    for slot, st in list(active.items()):
        if slot in cancelled and not st["ended"]:
            st["ended"] = "cancel"
            emit("%d end cancel" % slot)
            log({"event": "end", "slot": slot, "reason": "cancel", "emitted": st["emitted"]})
            active.pop(slot, None)

def accept_submission(reqs):
    slots = [int(f[0]) for f in reqs]
    for f in reqs:
        slot = int(f[0]); L = int(f[1])
        mx = int(f[2+L])
        if slot in active or slots.count(slot) > 1:
            log({"event": "error", "why": "slot_active", "slot": slot})
            sys.exit(5)
        log({"event": "submission", "slots": slots})
        log({"event": "prefill", "slot": slot, "len": L, "max_tokens": mx})
        if prefill_delay:
            time.sleep(prefill_delay)
        st = {"slot": slot, "max": mx, "n": 0, "ended": None, "emitted": 0}
        tok = base + slot * stride + st["n"]
        st["n"] += 1; st["emitted"] += 1
        emit("%d %d" % (slot, tok))
        log({"event": "token", "slot": slot, "tok": tok})
        if st["n"] >= st["max"]:
            st["ended"] = "length"
            emit("%d end length" % slot)
            log({"event": "end", "slot": slot, "reason": "length", "emitted": st["emitted"]})
        else:
            active[slot] = st

while True:
    reqs = poll_input(block=(not active and not pending_reqs))
    if reqs:
        accept_submission(reqs)
    if active and delay:
        time.sleep(delay)
    poll_cancels()
    for slot, st in list(active.items()):
        if st["ended"]:
            active.pop(slot, None); continue
        tok = base + slot * stride + st["n"]
        st["n"] += 1; st["emitted"] += 1
        emit("%d %d" % (slot, tok))
        log({"event": "token", "slot": slot, "tok": tok})
        if st["n"] >= st["max"]:
            st["ended"] = "length"
            emit("%d end length" % slot)
            log({"event": "end", "slot": slot, "reason": "length", "emitted": st["emitted"]})
            active.pop(slot, None)
    if eof and not active:
        break
log({"event": "exit", "pid": os.getpid()})
sys.exit(0)
'''


def make_join(tmp: Path, cfg: dict):
    fake = tmp / "fake_join_engine.py"
    fake.write_text(FAKE_JOIN_ENGINE)
    fake.chmod(0o755)
    log = tmp / "engine.log"
    cfg = dict(cfg)
    cfg["log"] = str(log)
    cfg_path = tmp / "engine.json"
    cfg_path.write_text(json.dumps(cfg))
    return fake, cfg_path, log


def test_caps_token_parser_and_join():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        fake, cfg, log = make_join(tmp, {"delay": 0.05})
        b = PipeBackend([str(fake), str(cfg)], batch_size=4, batch_window=0.02,
                        max_positions=1000, require_end_reason=True)
        try:
            sA = b.start("A", [1, 2, 3], Sampling(), 8, [])
            gotA0 = next(sA)
            check(gotA0 == 1000, f"join A first {gotA0} != 1000")
            check(b.join_announced and b.cancel_announced and b.join_enabled,
                  f"join caps not parsed: join={b.join_announced} cancel={b.cancel_announced}")
            sB = b.start("B", [4, 5], Sampling(), 2, [])
            gotB, errB = drain(sB)
            check(errB is None and gotB == [1010, 1011],
                  f"join B got {gotB} err {errB!r}")
            restA, errA = drain(sA)
            check(errA is None and [gotA0] + restA == list(range(1000, 1008)),
                  f"join A got {[gotA0] + restA} err {errA!r}")
            sA.close(); sB.close()
            deadline = time.monotonic() + 2.0
            while b.active() > 0 and time.monotonic() < deadline:
                time.sleep(0.01)
            ev = read_log(log)
            prefills = [e for e in ev if e["event"] == "prefill"]
            ends = [e for e in ev if e["event"] == "end"]
            check([e["slot"] for e in prefills] == [0, 1],
                  f"join prefill slots {[e['slot'] for e in prefills]}")
            check(ends and ends[0]["slot"] == 1 and ends[-1]["slot"] == 0,
                  f"join did not finish B before A: {ends}")
            sC = b.start("C", [6, 7], Sampling(), 1, [])
            gotC, errC = drain(sC)
            check(errC is None and gotC == [1000], f"join reuse C got {gotC} err {errC!r}")
            sC.close()
            ev2 = read_log(log)
            check([e["slot"] for e in ev2 if e["event"] == "prefill"] == [0, 1, 0],
                  "join did not reuse freed slot 0")
            check(b.engine_starts == 1, f"join restarted engine ({b.engine_starts})")
        finally:
            b.shutdown()


def test_join_cancel_then_slot_reuse():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        fake, cfg, log = make_join(tmp, {"delay": 0.05})
        b = PipeBackend([str(fake), str(cfg)], batch_size=4, batch_window=0.02,
                        max_positions=1000, require_end_reason=True)
        try:
            sA = b.start("A", [1, 2], Sampling(), 20, [])
            next(sA)
            sB = b.start("B", [3, 4], Sampling(), 3, [])
            time.sleep(0.06)
            b.cancel("A")
            gotA, errA = drain(sA)
            check(errA is not None and type(errA).__name__ == "Cancelled",
                  f"join cancel A err {errA!r}")
            gotB, errB = drain(sB)
            check(errB is None and gotB == [1010, 1011, 1012],
                  f"join B after A cancel got {gotB} err {errB!r}")
            sA.close(); sB.close()
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and b._active_slots:
                time.sleep(0.01)
            sC = b.start("C", [5, 6], Sampling(), 1, [])
            gotC, errC = drain(sC)
            check(errC is None and gotC == [1000], f"join C reuse got {gotC} err {errC!r}")
            sC.close()
            ev = read_log(log)
            check(any(e["event"] == "cancel" and e["slot"] == 0 for e in ev),
                  f"join engine saw no cancel for slot 0: {ev}")
            check(b.engine_starts == 1, "join cancel restarted engine")
        finally:
            b.shutdown()

for fn in (test_two_batches_mixed_lengths, test_stop_id_and_drain,
           test_mistral_printed_stop_token, test_qwen_bare_end_fallback,
           test_slow_streaming, test_cancel_mid_batch,
           test_cancel_line_cap_ends_slot_at_once,
           test_cancel_option_off_with_announcing_engine,
           test_stop_id_sends_cancel_with_cap,
           test_engine_dies_mid_batch_and_restarts,
           test_engine_dies_between_batches, test_ssh_like_cat_wrapper,
           test_qwen4_capacity_option_http,
           test_end_length_reports_length, test_end_stop_control,
           test_queue_and_429,
           test_caps_token_parser_and_join, test_join_cancel_then_slot_reuse,
           test_capacity_and_temperature_and_bad_engine):
    try:
        fn()
    except LimitExceeded:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        FAILURES.append(f"{fn.__name__} raised {type(e).__name__}: {e}")

signal.alarm(0)
if FAILURES:
    print(f"TEST_BACKEND_PIPE FAILED: {len(FAILURES)} problems")
    sys.exit(1)
print("TEST_BACKEND_PIPE PASS")
sys.exit(0)

#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""No-GPU fake-engine test for the reject protocol in serve/backend_pipe.py."""
from __future__ import annotations
import json, signal, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "serve"))
import server  # noqa: E402,F401  (so backend_pipe raises server.ApiError)
from backend import Sampling  # noqa: E402
from backend_pipe import PipeBackend  # noqa: E402

FAILS: list[str] = []
def check(cond, msg):
    if not cond:
        FAILS.append(msg); print("FAIL:", msg)

class LimitExceeded(Exception): pass
def _alarm(signum, frame): raise LimitExceeded("60 s test limit exceeded")
signal.signal(signal.SIGALRM, _alarm); signal.alarm(60)

FAKE = r'''#!/usr/bin/env python3
import json, sys
cfg = json.loads(open(sys.argv[1]).read())
caps = cfg.get("caps", "")
if caps:
    sys.stdout.write(caps + "\n"); sys.stdout.flush()
def emit(s):
    sys.stdout.write(s + "\n"); sys.stdout.flush()
while True:
    first = sys.stdin.readline()
    if first == "": break
    s = first.strip()
    if not s: continue
    reqs = []
    while s:
        f = s.split()
        try:
            slot = int(f[0]); L = int(f[1])
            ids = [int(x) for x in f[2:2+L]]; mx = int(f[2+L])
        except Exception:
            sys.exit(2)
        reqs.append((slot, ids, mx))
        nxt = sys.stdin.readline()
        if nxt == "": nxt = ""
        s = nxt.strip()
    for slot, ids, mx in reqs:
        act = cfg.get("actions", {}).get(str(ids[0]), "normal")
        if act.startswith("reject:"):
            emit("reject %d %s" % (slot, act.split(":", 1)[1]))
        elif act == "reject_capacity":
            emit("reject %d capacity" % slot)
        elif act == "reject_token":
            emit("reject %d token_id" % slot)
        elif act == "stream_then_reject":
            emit("%d 1000" % slot)
            emit("reject %d slot_live" % slot)
            emit("%d 1001" % slot)
            emit("%d end length" % slot)
        elif act == "reject_unknown_then_stream":
            emit("%d 1000" % slot)
            emit("reject 99 slot_range")
            emit("%d 1001" % slot)
            emit("%d end length" % slot)
        elif act == "reject_no_cap":
            emit("reject %d capacity" % slot)
        else:
            emit("%d 1000" % slot)
            emit("%d 1001" % slot)
            emit("%d end length" % slot)
'''

def make(tmp: Path, cfg: dict):
    fake = tmp / "fake.py"; fake.write_text(FAKE); fake.chmod(0o755)
    p = tmp / "cfg.json"; p.write_text(json.dumps(cfg))
    return [sys.executable, str(fake), str(p)]

def drain(stream):
    out = []
    try:
        for tid in stream: out.append(tid)
        return out, None
    except Exception as e:
        return out, e

def test_reject_before_streaming():
    with tempfile.TemporaryDirectory() as td:
        cmd = make(Path(td), {"caps": "caps cancel join reject", "actions": {
            "1": "reject_capacity", "2": "normal", "3": "reject_token"}})
        b = PipeBackend(cmd, batch_size=2, batch_window=0.02, max_positions=1000,
                        require_end_reason=True)
        try:
            s = b.start("cap", [1], Sampling(), 2, [])
            got, err = drain(s)
            check(b.reject_announced and b.reject_enabled, "reject cap not parsed")
            check(got == [], f"reject-before got tokens {got}")
            check(err is not None and type(err).__name__ == "ApiError"
                  and err.status == 400 and err.code == "exceed_context_size_error"
                  and "capacity" in str(err),
                  f"capacity reject error wrong: {type(err).__name__} {err!r}")
            s.close()
            s2 = b.start("ok", [2], Sampling(), 2, [])
            got2 = list(s2)
            check(got2 == [1000, 1001], f"after reject next request {got2}")
            s2.close()
            s3 = b.start("bad", [3], Sampling(), 2, [])
            got3, err3 = drain(s3)
            check(got3 == [], f"token reject got tokens {got3}")
            check(err3 is not None and type(err3).__name__ == "ApiError"
                  and err3.status == 400 and err3.code == "invalid_request"
                  and "token_id" in str(err3),
                  f"invalid reject error wrong: {type(err3).__name__} {err3!r}")
            s3.close()
            check(b.engine_starts == 1, f"engine restarted after reject ({b.engine_starts})")
        finally:
            b.shutdown()

def test_reject_while_streaming():
    with tempfile.TemporaryDirectory() as td:
        cmd = make(Path(td), {"caps": "caps cancel join reject",
                              "actions": {"4": "stream_then_reject"}})
        b = PipeBackend(cmd, batch_size=2, batch_window=0.02, max_positions=1000,
                        require_end_reason=True)
        try:
            s = b.start("A", [4], Sampling(), 2, [])
            got, err = drain(s)
            check(err is None, f"stream reject caused error {err!r}")
            check(got == [1000, 1001], f"stream reject touched conversation {got}")
            check(getattr(s, "end_reason", None) == "length",
                  f"stream reject end reason {getattr(s, 'end_reason', None)!r}")
            s.close()
            check(b.engine_starts == 1, f"stream reject restarted engine ({b.engine_starts})")
        finally:
            b.shutdown()

def test_reject_unknown_slot():
    with tempfile.TemporaryDirectory() as td:
        cmd = make(Path(td), {"caps": "caps cancel join reject", "actions": {
            "5": "reject_unknown_then_stream", "6": "normal"}})
        b = PipeBackend(cmd, batch_size=2, batch_window=0.02, max_positions=1000,
                        require_end_reason=True)
        try:
            s = b.start("A", [5], Sampling(), 2, [])
            got, err = drain(s)
            check(err is None, f"unknown-slot reject caused error {err!r}")
            check(got == [1000, 1001], f"unknown-slot reject touched conversation {got}")
            s.close()
            s2 = b.start("B", [6], Sampling(), 2, [])
            got2 = list(s2)
            check(got2 == [1000, 1001], f"request after unknown reject {got2}")
            s2.close()
            check(b.engine_starts == 1, f"unknown reject restarted engine ({b.engine_starts})")
        finally:
            b.shutdown()

def test_engine_without_reject_cap():
    with tempfile.TemporaryDirectory() as td:
        cmd = make(Path(td), {"caps": "caps cancel join", "actions": {
            "7": "normal", "8": "reject_no_cap"}})
        b = PipeBackend(cmd, batch_size=2, batch_window=0.02, max_positions=1000,
                        require_end_reason=True)
        try:
            s = b.start("A", [7], Sampling(), 2, [])
            got = list(s)
            check(not b.reject_announced and not b.reject_enabled,
                  "reject cap should be absent")
            check(got == [1000, 1001], f"no-cap normal request {got}")
            s.close()
            # Without the cap a reject line must keep the old bad-slot behaviour.
            s2 = b.start("B", [8], Sampling(), 2, [])
            got2, err2 = drain(s2)
            check(got2 == [], f"no-cap reject line got tokens {got2}")
            check(err2 is not None and type(err2).__name__ == "ApiError"
                  and err2.status == 502 and "bad slot line" in str(err2),
                  f"no-cap reject old behaviour wrong: {type(err2).__name__} {err2!r}")
            s2.close()
        finally:
            b.shutdown()

def test_reject_error_classes():
    actions = {}
    cases = [
        (10, "slot_live", 502, "api_error"),
        (11, "duplicate_slot", 502, "api_error"),
        (12, "too_many", 502, "api_error"),
        (13, "slot_range", 502, "api_error"),
        (14, "weird_reason", 502, "api_error"),
        (15, "prompt_length", 400, "invalid_request"),
        (16, "prompt_ids", 400, "invalid_request"),
        (17, "token_id", 400, "invalid_request"),
        (18, "max_tokens", 400, "invalid_request"),
        (19, "trailing_field", 400, "invalid_request"),
        (20, "capacity", 400, "exceed_context_size_error"),
    ]
    for tok, reason, _, _ in cases:
        actions[str(tok)] = "reject:" + reason
    with tempfile.TemporaryDirectory() as td:
        cmd = make(Path(td), {"caps": "caps cancel join reject", "actions": actions})
        b = PipeBackend(cmd, batch_size=2, batch_window=0.02, max_positions=1000,
                        require_end_reason=True)
        try:
            for tok, reason, status, code in cases:
                s = b.start("r%d" % tok, [tok], Sampling(), 1, [])
                got, err = drain(s)
                check(got == [], f"reject {reason} got tokens {got}")
                check(err is not None and type(err).__name__ == "ApiError"
                      and err.status == status and err.code == code
                      and reason in str(err),
                      f"reject {reason} mapped wrong: {type(err).__name__} "
                      f"{getattr(err, 'status', None)} {getattr(err, 'code', None)} {err!r}")
                s.close()
            check(b.engine_starts == 1,
                  f"reject error classes restarted engine ({b.engine_starts})")
        finally:
            b.shutdown()

def main():
    for fn in (test_reject_before_streaming, test_reject_while_streaming,
               test_reject_unknown_slot, test_engine_without_reject_cap,
               test_reject_error_classes):
        fn()
    if FAILS:
        print("FAILED", len(FAILS)); return 1
    print("PASS test_backend_pipe_reject: all 5 reject-protocol checks")
    return 0
if __name__ == "__main__":
    sys.exit(main())

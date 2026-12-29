#!/usr/bin/env python3 -I
# SPDX-License-Identifier: AGPL-3.0-only
"""test_backend.py — MockBackend against expectations this code did not compute
inside backend.py: sequences are literals here, the rate is checked by wall
clock, stop/max_new/cancel/capacity are checked by independent consumption.
Exit 0 on pass, 1 on any failure.
"""
import sys
import time

sys.path.insert(0, "/".join(__file__.split("/")[:-1]))
from backend import Capacity, CapacityExceeded, MockBackend, Sampling, serve_default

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


for fn in (test_replay_and_rate, test_stop_and_max_new, test_cancel,
           test_capacity, test_default):
    fn()

if FAILURES:
    print(f"TEST_BACKEND FAILED: {len(FAILURES)} problems")
    sys.exit(1)
print("TEST_BACKEND PASS")
sys.exit(0)
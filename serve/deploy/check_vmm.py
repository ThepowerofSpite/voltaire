# SPDX-License-Identifier: AGPL-3.0-only
"""Check a single staged engine, with a dedicated GPU pair and synthetic prompts.

Usage: check_vmm.py BASE_PROFILES STAGED_PROFILES FAMILY reference|candidate.
Run in a disposable test folder. Never use production chat logs for this test.
"""
import json
from pathlib import Path
import sys
import time
import os
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for variable in list(os.environ):
    if variable.startswith("VF_") or variable == "EXPERIMENT":
        del os.environ[variable]
import server
from agent_pool import AgentPool

base, root, family, mode = sys.argv[1:]
candidate = mode == "candidate"
assert mode in {"candidate", "reference"} and family in {"mistral", "qwen"}
cfg = json.loads((Path(root if candidate else base) / (family + ".json")).read_text())
mgr = server.EngineManager(cfg["profiles"], cfg["default"], cfg.get("vision"))
pool = AgentPool(mgr, cfg["cache_layouts"], server.ApiError)
backend, chat, _, _ = mgr.start_initial()
backend.batch_window = 0
model_pid = backend._proc.pid
print("process", model_pid, "model", chat.model_id, "lanes", backend.batch_size, flush=True)
if candidate:
    assert pool.shared and backend.slot_caps == [1048576]*backend.batch_size
    assert backend.batch_size == (6 if family == "qwen" else 3)


def stream(tag, ids, reply):
    return backend.start(str(tag), ids, None, reply, [])


def turn(ids, n=16):
    s = stream("one", ids, n)
    try:
        result = list(s)
        assert result, "no tokens"
        return result
    finally:
        s.close()


def encode(i, repeat=1):
    text = f"Item {i}. " + ("Compare lists of numbers in sorted order. " * repeat)
    text += f"Write Python to merge {i+3} sorted lists. Explain each step."
    return list(server._encode_effort(chat, [dict(role="user", content=text)], None, None))


def check():
    prompts = [encode(i, 1+(i%6)) for i in range(60)]
    # Include genuinely cold compressed storage beyond the Qwen hot ring.
    prompts.append(encode(72, 320))
    path = Path(f"{family}-reference.json")
    if not candidate:
        truth = [turn(p) for p in prompts]
        path.write_text(json.dumps(dict(prompts=prompts, truth=truth)))
        print(f"reference ready: {len(truth)} prompts, longest {len(prompts[-1])}", flush=True)
        return
    baseline = json.loads(path.read_text())
    assert prompts == baseline["prompts"]
    expected = baseline["truth"]

    def compare(i, got):
        if got != expected[i]:
            raise RuntimeError(f"token mismatch for {i}, lengths {len(got)}/{len(expected[i])}, "
                               f"first difference {next((j for j,t in enumerate(zip(got,expected[i])) if t[0]!=t[1]),'end')}")

    compare(0,turn(prompts[0]))
    print("warmup matches",flush=True)
    overlap = 0
    for i in range(0, 60, 2):
        a = stream("a", prompts[i], 16)
        try:
            head = next(a)
            b = stream("b", prompts[i+1], 16)
            try:
                # Count actual concurrent assignments, not just submitted jobs.
                deadline = time.monotonic()+.15
                while time.monotonic()<deadline:
                    with backend._lock:
                        if len(backend._active_slots)>=2:
                            overlap += 1
                            break
                    time.sleep(.0005)
                compare(i, [head, *a])
                compare(i+1, list(b))
            finally:
                b.close()
        finally:
            a.close()
    print("staggered pairs exact 30/30, overlapping pairs", overlap, flush=True)
    assert overlap > 0
    group = [stream(str(i), prompts[i], 16) for i in range(backend.batch_size)]
    try:
        for i,s in enumerate(group):
            compare(i,list(s))
    finally:
        for s in group:
            s.close()
    print("all lanes matched",flush=True)
    compare(-1,turn(prompts[-1]))
    print("longer prefill matched",len(prompts[-1]),flush=True)
    if family == "mistral":
        # Change the resident expert table with another lane still writing.
        # A partial grant must leave both resident and streamed experts usable.
        live = stream("live", prompts[8], 16)
        try:
            head = next(live)
            medium = stream("medium", prompts[13], 384*1024-len(prompts[13])-pool.guard)
            try:
                assert next(medium) == expected[13][0]
                with backend._lock:
                    assert len(backend._active_slots) == 2
                backend.cancel("medium")
            finally:
                medium.close()
            compare(8,[head,*live])
        finally:
            live.close()
        print("384K resize and cancellation beside decode matched",flush=True)
    # Ask for a full grant but cancel after a single token. This measures
    # addressability and reclamation, not full-window quality or speed.
    p = prompts[3]
    limit = 1048576-len(p)-pool.guard
    huge = stream("full",p,limit)
    try:
        assert next(huge)==expected[3][0]
        backend.cancel("full")
    finally:
        huge.close()
    until = time.monotonic()+15
    while time.monotonic()<until:
        with backend._lock:
            if not backend._active_slots:
                break
        time.sleep(.02)
    print("full grant cancelled",flush=True)
    compare(-1,turn(prompts[-1]))
    compare(0,turn(prompts[0]))
    assert backend._proc.pid==model_pid and backend.engine_starts==1
    print("match after reclaim, stable PID",model_pid,flush=True)


try:
    check()
finally:
    backend.shutdown()

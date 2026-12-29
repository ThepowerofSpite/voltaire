#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""--record and replay.py, GET /v1/monitor with the server's own count, steering plumbing, --fit-answers. A fake engine; no GPU."""
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import server  # noqa: E402
from monitor import Meter, Monitor  # noqa: E402

bad = []


def check(ok, what):
    print("ok  " if ok else "BAD ", what, flush=True)
    ok or bad.append(what)


FAKE = r'''#!/usr/bin/env python3
# caps from argv; a request line is: slot n id*n max_new [steer SHARE]. Answers 5 (or 20 when steered), then 1 2 3, never more than max_new.
import sys, time
time.sleep(1.5 if "late" in sys.argv else 0)   # a real engine opens its weights before it says what it can do
print("caps " + " ".join(sys.argv[1:]), flush=True)
for line in sys.stdin:
    p = line.split()
    if len(p) < 4 or not p[0].isdigit():
        continue
    steered = len(p) >= 2 and p[-2] == "steer"
    max_new = int(p[2 + int(p[1])])
    for t in ([20 if steered else 5, 1, 2, 3])[:max_new]:
        print(p[0], t, flush=True)
        time.sleep(.4 if "slow" in sys.argv else 0)
    print(p[0], "end", flush=True)
'''


def port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    n = s.getsockname()[1]
    s.close()
    return n


def start(td, caps, *more):
    fake = Path(td) / "fake.py"
    fake.write_text(FAKE)
    os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
    n = port()
    threading.Thread(target=server.main, daemon=True, args=([
        "--backend", "pipe", "--chat", "mock_chat", "--engine-cmd", f"{sys.executable} {fake} {caps}", "--port", str(n),
        "--pipe-max-positions", "64", "--pipe-window", "0.01", *more],)).start()
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", n), timeout=.2).close()
            break
        except OSError:
            time.sleep(.05)
    return f"http://127.0.0.1:{n}"


def ask(url, path, body=None, key=None, raw=False):
    h = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    r = urllib.request.Request(url + path, data=json.dumps(body).encode() if body is not None else None, headers=h, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(r, timeout=10) as resp:
            b = resp.read().decode()
            return resp.status, (b if raw else json.loads(b))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def kept(rec, n=None, newer=None):
    """The kept files, oldest first, once the one just asked for has been written (it is written after the answer is sent)."""
    for _ in range(100):
        files = sorted(rec.rglob("*.json"))
        if (n is None or len(files) == n) and (newer is None or (files and files[-1] != newer)):
            break
        time.sleep(.02)
    return files


def main():
    KEY = "k" * 40
    with tempfile.TemporaryDirectory() as td:
        live = Path(td) / "previous-engine.json"
        live.write_text('{"wrote": 25070, "live": []}')
        os.utime(live, (1, 1))
        meter = Meter()
        monitor = Monitor(None, live, cards=object(), meter=meter)
        stream = meter.tap(iter([7, 8]), 42, "test")
        next(stream)
        current = monitor._engine()
        check(current.get("wrote") == 1 and current["live"][0]["state"] == "write",
              "a previous engine's file cannot hide a live server-counted stream")
        fresh = live.with_suffix(".new")
        fresh.write_text('{"wrote": 123, "live": []}')
        os.utime(fresh, (monitor.t0 + 1, monitor.t0 + 1))
        fresh.replace(live)
        check(monitor._engine()["wrote"] == 123, "a fresh engine snapshot takes over on the same port")
        rec, life, keyf = Path(td) / "rec", Path(td) / "life.json", Path(td) / "key"
        keyf.write_text(KEY + "\n")
        a = start(td, "cancel join steer", "--record", str(rec), "--record-keep", "3", "--monitor", "--lifetime", str(life), "--fit-answers", "--api-key-file", str(keyf))
        msg = [{"role": "user", "content": "hello there"}]
        st, m = ask(a, "/v1/models", key=KEY)
        ids = [x["id"] for x in m["data"]]
        model = ids[0]
        check(st == 200 and model + "-steered" in ids, f"an engine that announces a direction is also listed as MODEL-steered: {ids}")
        st, r = ask(a, "/v1/chat/completions", {"model": model, "messages": msg, "max_tokens": 8}, KEY)
        check(st == 200 and r["choices"][0]["message"]["content"] == "fbcd", f"a plain answer: {r if st != 200 else r['choices'][0]['message']['content']}")
        files = kept(rec, 1)
        check(len(files) == 1, "the request left one file")
        k = json.loads(files[0].read_text())
        check(k["request"]["messages"] == msg and k["answer_ids"] == [5, 1, 2, 3] and len(k["prompt_ids"]) > 0 and k["status"] == 200 and "fbcd" in k["response"] and k["chat"] == "mock_chat", "with the request, the prompt and answer as token ids, and what was sent back")
        check(KEY not in files[0].read_text() and "uthorization" not in files[0].read_text(), "and the key is not in it")
        check(stat.S_IMODE(files[0].stat().st_mode) == 0o600 and stat.S_IMODE(rec.stat().st_mode) == 0o700, "the file and its folder are for the owner only")
        p = subprocess.run([sys.executable, "-B", str(HERE / "replay.py"), str(files[0])], capture_output=True, text=True)
        check(p.returncode == 0 and "SAME" in p.stdout and "fbcd" in p.stdout, f"replay.py reads the ids again and gets the same answer: {p.stdout[-200:]} {p.stderr[-300:]}")
        k["answer_ids"] = [5, 1, 2]
        broken = Path(td) / "broken.json"
        broken.write_text(json.dumps(k))
        p = subprocess.run([sys.executable, "-B", str(HERE / "replay.py"), str(broken)], capture_output=True, text=True)
        check(p.returncode == 1 and "DIFFERENT" in p.stdout, "and says so when the ids and the answer do not agree")
        p = subprocess.run([sys.executable, "-B", str(HERE / "replay.py"), str(files[0]), "--send", a, "--key-file", str(keyf)], capture_output=True, text=True)
        check(p.returncode == 0 and "SAME" in p.stdout, f"replay.py --send asks the server again: {p.stdout[-200:]} {p.stderr[-300:]}")
        last = kept(rec, 2)[-1]
        st, r = ask(a, "/v1/chat/completions", {"model": model, "messages": msg, "max_tokens": 8, "stream": True}, KEY, raw=True)
        last = kept(rec, newer=last)[-1]
        k = json.loads(last.read_text())
        check(st == 200 and "data:" in k["response"] and k["answer_ids"] == [5, 1, 2, 3], "a streamed answer is kept as it was sent")
        st, r = ask(a, "/v1/chat/completions", {"model": model, "messages": msg, "max_tokens": 0}, KEY)
        last = kept(rec, newer=last)[-1]
        k = json.loads(last.read_text())
        check(st == 400 and k["status"] == 400 and k["error"].startswith("400") and k["answer_ids"] == [], "a refused request is kept too, with the reason")
        st, r = ask(a, "/v1/messages", {"model": model, "messages": msg, "max_tokens": 8}, KEY)
        after = kept(rec, 3, newer=last)
        check(st == 200 and len(after) == 3 and files[0] not in after, f"only the newest three are kept: {len(after)}")
        st, r = ask(a, "/v1/chat/completions", {"model": model, "messages": msg, "max_tokens": 8, "steer": True}, KEY)
        check(st == 200 and r["choices"][0]["message"]["content"] == "ubcd", f"steer true reaches the engine: {r}")
        st, r = ask(a, "/v1/chat/completions", {"model": model + "-steered", "messages": msg, "max_tokens": 8}, KEY)
        check(st == 200 and r["choices"][0]["message"]["content"] == "ubcd", "and so does naming MODEL-steered")
        st, r = ask(a, "/v1/chat/completions", {"model": model + "-steered", "messages": msg, "max_tokens": 8, "steer": False}, KEY)
        check(st == 200 and r["choices"][0]["message"]["content"] == "fbcd", "steer false wins over the name")
        st, r = ask(a, "/v1/chat/completions", {"model": model, "messages": msg, "max_tokens": 8, "steer": 3}, KEY)
        check(st == 400 and "0 to 2" in r["error"]["message"], "a share above 2 is refused")
        st, r = ask(a, "/v1/chat/completions", {"model": model, "messages": msg, "max_tokens": 5000}, KEY)
        check(st == 200 and r["choices"][0]["message"]["content"] == "fbcd", f"--fit-answers: an answer longer than the room left is shortened, not refused: {st}")
        st, r = ask(a, "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": f"line {i}"} for i in range(100)], "max_tokens": 8}, KEY)
        check(st == 400 and r["error"]["type"] == "exceed_context_size_error" and "exceeds the available context size" in r["error"]["message"], "a prompt that is itself too long is still refused, in words a coding tool knows as a full chat")
        st, r = ask(a, "/v1/messages", {"model": model, "max_tokens": 8, "messages": [{"role": "user", "content": "hello"}, {"role": "system", "content": [{"type": "text", "text": "a later instruction"}]}]}, KEY)
        st2, n2 = ask(a, "/v1/messages/count_tokens", {"model": model, "messages": [{"role": "user", "content": "hello"}, {"role": "system", "content": "a later instruction"}]}, KEY)
        check(st == 200 and st2 == 200 and n2["input_tokens"] == 2, f"/v1/messages takes a system turn between the others, as Claude Code sends them: {st} {st2} {n2}")
        st, r = ask(a, "/v1/messages", {"model": model, "max_tokens": 8, "messages": [{"role": "user", "content": f"line {i}"} for i in range(100)]}, KEY)
        check(st == 400 and "prompt is too long" in r["error"]["message"], "and a chat too long for the slot is refused there in Anthropic's words")
        st, _ = ask(a, "/v1/monitor")
        check(st == 401, "the monitor needs the key")
        st, m = ask(a, "/v1/monitor?text=0", key=KEY)
        e = m.get("engine") or {}
        check(st == 200 and m["health"] == "ready" and e.get("counted_by") == "server" and e.get("wrote") == 36 and e.get("read", 0) > 0 and e.get("live") == [] and isinstance(e.get("t"), float), f"the monitor: the server's own count of an engine that keeps no live file: {e}")
        check(m["life"][model]["answers"] == 9 and m["life"][model]["wrote"] == 36 and json.loads(life.read_text())["models"][model]["wrote"] == 36, f"and the lifetime count, in its file: {m['life']}")
        check(m["waiting"] == 0 and m["slots"] == {} and isinstance(m["cards"], list), "nobody waiting, no slot busy")

        b = start(td, "cancel join")
        st, m = ask(b, "/v1/models")
        check(st == 200 and len(m["data"]) == 1, "an engine without a direction is listed once")
        st, r = ask(b, "/v1/chat/completions", {"model": model, "messages": msg, "max_tokens": 8, "steer": True})
        check(st == 400 and "no steering direction" in r["error"]["message"], "and steering it is refused, with the reason")
        st, r = ask(b, "/v1/chat/completions", {"model": model, "messages": msg, "max_tokens": 5000})
        check(st == 400, "without --fit-answers the long answer is refused as before")
        st, _ = ask(b, "/v1/monitor")
        check(st == 404, "without --monitor there is no monitor")
        check(len(list(rec.rglob("*.json"))) == 3, "and a server without --record keeps nothing")
        d = start(td, "cancel join steer late")
        st, m = ask(d, "/v1/models")
        check(st == 200 and model + "-steered" in [x["id"] for x in m["data"]], "the model list waits for a starting engine to say whether it steers")
        c = start(td, "cancel join slow", "--monitor", "--lifetime", str(Path(td) / "life2.json"))
        got = {}
        t = threading.Thread(target=lambda: got.update(r=ask(c, "/v1/chat/completions", {"model": model, "messages": msg, "max_tokens": 8})))
        t.start()
        seen = None
        for _ in range(60):
            st, m = ask(c, "/v1/monitor")
            if m["slots"] and any(v["text"] for v in m["slots"].values()) and [(l["state"], l["slot"], l["from"], l["sess"], l["made"] > 0, l["i"] == l["prompt"] > 0) for l in (m["engine"] or {}).get("live", [])] == [("write", 0, 0, -1, True, True)]:
                seen = m
                break
            time.sleep(.05)
        t.join()
        v = next(iter(seen["slots"].values())) if seen else {}
        check(seen is not None and v["doing"] == "answer" and "fbcd".startswith(v["text"]), f"while an answer runs the monitor shows its slot, its text so far and one writer: {v}")
        st, m = ask(c, "/v1/monitor?text=0")
        check(m["slots"] == {} and m["engine"]["live"] == [] and got["r"][0] == 200, "and nothing once it has ended")
    print("TEST_RECORD_MONITOR", "PASS" if not bad else f"FAIL {len(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)

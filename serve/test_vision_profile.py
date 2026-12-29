#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Pictures through a profiles file: "bundle" starts the worker, a missing bundle turns pictures off and says so. Fake engine, synthetic worker; no GPU."""
import base64
import json
import os
import socket
import stat
import struct
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import server  # noqa: E402

bad = []


def check(ok, what):
    print("ok  " if ok else "BAD ", what, flush=True)
    ok or bad.append(what)


FAKE = r'''#!/usr/bin/env python3
# Writes every line it is given to a file, answers each request with one token.
import sys, time
from pathlib import Path
print("caps cancel join vision", flush=True)
log = open(sys.argv[1], "a")
for line in sys.stdin:
    p = line.split()
    log.write(line[:200].rstrip("\n") + "\n"); log.flush()
    if len(p) >= 4 and p[0].isdigit() and p[1].isdigit():
        hold = Path(sys.argv[1]+".hold")
        if hold.exists():
            hold.with_suffix(".active").touch()
            deadline = time.monotonic() + 5
            while hold.exists() and time.monotonic() < deadline:
                time.sleep(.01)
        print(p[0], 9906, flush=True)
        print(p[0], "end", flush=True)
'''


def png():
    def chunk(k, d):
        return struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * 32 for _ in range(32))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 32, 32, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def start(td, name, vision):
    fake, log = Path(td) / "fake.py", Path(td) / f"{name}.log"
    fake.write_text(FAKE)
    os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
    prof = Path(td) / f"{name}.json"
    prof.write_text(json.dumps({"default": "a", "vision": vision, "profiles": [{
        "id": "a", "name": "A", "backend": "pipe", "chat": "chat_qwen4", "model_id": "fake-qwen4",
        "engine_cmd": f"{sys.executable} {fake} {log}", "slot_caps": "8k,8k", "draft_width": 4, "max_tokens": 64}]}))
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    n = s.getsockname()[1]
    s.close()
    threading.Thread(target=server.main, daemon=True, args=(["--profiles", str(prof), "--port", str(n)],)).start()
    for _ in range(200):
        try:
            socket.create_connection(("127.0.0.1", n), timeout=.2).close()
            break
        except OSError:
            time.sleep(.05)
    return f"http://127.0.0.1:{n}", log


def ask(url, path, body=None):
    r = urllib.request.Request(url + path, data=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def main():
    pic = "data:image/png;base64," + base64.b64encode(png()).decode()
    look = {"model": "fake-qwen4", "max_tokens": 4, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "what is this"}, {"type": "image_url", "image_url": {"url": pic}}]}]}
    with tempfile.TemporaryDirectory() as td:
        a, log = start(td, "on", {"enabled": True, "pictures": str(Path(td) / "pics.bin"), "slots": 2, "mode": "synthetic", "worker_cmd": ""})
        st, m = ask(a, "/v1/models")
        check(st == 200 and m["data"][0]["input_modalities"] == ["text", "image"], f"with a worker the model is listed as taking pictures: {m['data'][0].get('input_modalities')}")
        for src in ("/tmp/photo.png", "http://example.org/photo.png"):
            invalid = json.loads(json.dumps(look))
            invalid["messages"][0]["content"][1]["image_url"]["url"] = src
            check(ask(a, "/v1/chat/completions", invalid)[0] == 400, "reject non-inline images")
        st, r = ask(a, "/v1/chat/completions", look)
        lines = log.read_text().splitlines() if log.exists() else []
        ids = [int(x) for l in lines for x in l.split()[2:] if x.isdigit()]
        check(st == 200, f"a picture is taken: {st} {json.dumps(r)[:300]}")
        check(any(i >= 248320 for i in ids), f"and the engine is given picture tokens (ids from 248320): {len([i for i in ids if i >= 248320])} of them")
        check((Path(td) / "pics.bin").stat().st_size == 2 * 2048 * 2048 * 4, "the pictures file has the size the profile asked for")

        hold, active = Path(str(log)+".hold"), Path(str(log)+".active")
        hold.touch()
        reply = []
        thread = threading.Thread(target=lambda: reply.append(ask(a, "/v1/chat/completions", look)))
        thread.start()
        try:
            deadline = time.monotonic() + 3
            while not active.exists() and time.monotonic() < deadline:
                time.sleep(.01)
            check(active.exists(), "first image request reached the engine")
            before = (Path(td) / "pics.bin").read_bytes()
            check(ask(a, "/v1/chat/completions", look)[0] == 429, "overlapping image request rejected")
            check((Path(td) / "pics.bin").read_bytes() == before, "shared image rows unchanged")
        finally:
            hold.unlink()
            thread.join(5)
        check(reply and reply[0][0] == 200, "the reserved request completes")
        check(ask(a, "/v1/chat/completions", look)[0] == 200, "next image request succeeds")

        b, _ = start(td, "off", {"enabled": True, "pictures": str(Path(td) / "pics2.bin"), "slots": 2, "bundle": str(Path(td) / "no-such-bundle"), "worker_cmd": ""})
        st, m = ask(b, "/v1/models")
        check(st == 200 and m["data"][0]["input_modalities"] == ["text"], f"a bundle that is not there: the model is listed as text only: {m['data'][0].get('input_modalities')}")
        st, r = ask(b, "/v1/chat/completions", look)
        check(st == 400 and "vision" in json.dumps(r), f"and a picture is refused with the reason: {st} {json.dumps(r)[:200]}")
        st, r = ask(b, "/v1/chat/completions", {"model": "fake-qwen4", "max_tokens": 4, "messages": [{"role": "user", "content": "hello"}]})
        check(st == 200, "text still works there")
    print("TEST_VISION_PROFILE", "PASS" if not bad else f"FAIL {len(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)

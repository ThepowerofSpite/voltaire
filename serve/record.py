# SPDX-License-Identifier: AGPL-3.0-only
"""record.py — keep requests and answers so that a bad answer can be looked at again and replayed.

Off unless the server is started with --record DIR. Then every POST to /v1/chat/completions and /v1/messages leaves one JSON file in
DIR/YYYY-MM-DD/: the request as it came, the prompt as token ids, the answer as token ids, the bytes sent back, the status and the time taken.
The API key is never written: no header is kept except the two that choose a slot. Files are for the owner only (0600), and only the newest
--record-keep of them stay.

    python3 replay.py FILE                  what the answer's token ids parse to now, beside what was sent then
    python3 replay.py FILE --send URL       ask a running server the same thing again and compare the token ids

These files hold everything that was said. Leave recording off on a server other people use.
"""
import json
import os
import threading
import time

MAX_SENT = 4 << 20          # bytes of an answer that are kept; a longer one is cut, and says so
KEEP_HEADERS = ("x-voltaflow-tier", "x-voltaflow-role", "anthropic-version", "anthropic-beta")


class _Tee:
    """The handler's output, copied as it is written."""

    def __init__(self, out, rec):
        self._out, self._rec = out, rec

    def write(self, data):
        self._rec.sent(data)
        return self._out.write(data)

    def __getattr__(self, name):
        return getattr(self._out, name)


class _Ids:
    """A stream of token ids, copied as it passes. Everything else is the stream's own."""

    def __init__(self, stream, rec):
        self._s, self._rec = stream, rec

    def __getattr__(self, name):
        return getattr(self._s, name)

    def __iter__(self):
        return self

    def __next__(self):
        tid = next(self._s)
        self._rec.ids.append(tid)
        return tid

    def close(self):
        try:
            r = getattr(self._s, "end_reason", None)
            self._rec.end_reason = r() if callable(r) else r
        except Exception:
            pass
        return self._s.close()


class Record:
    def __init__(self, recorder, path, body, headers):
        self.recorder, self.t0, self.ids, self.end_reason, self.prompt_ids, self.model, self.error = recorder, time.time(), [], None, None, None, None
        self.chat = None
        self.path, self.body, self._sent, self._cut = path, body, bytearray(), False
        self.headers = {k: v for k, v in ((k.lower(), headers.get(k)) for k in KEEP_HEADERS) if v}

    def tee(self, out):
        return _Tee(out, self)

    def tap(self, stream, prompt_ids, model):
        self.prompt_ids, self.model = list(prompt_ids), model
        return _Ids(stream, self)

    def sent(self, data):
        room = MAX_SENT - len(self._sent)
        if room <= 0:
            self._cut = self._cut or bool(data)
            return
        self._sent += bytes(data[:room])
        self._cut = self._cut or len(data) > room

    def end(self, error=None):
        raw = bytes(self._sent)
        head, _, rest = raw.partition(b"\r\n\r\n")
        try:
            status = int(head.split(b" ", 2)[1])
        except (IndexError, ValueError):
            status = None
        self.recorder.write({
            "v": 1, "time": self.t0, "seconds": round(time.time() - self.t0, 3), "path": self.path, "headers": self.headers, "model": self.model, "chat": self.chat,
            "request": self.body, "prompt_ids": self.prompt_ids, "answer_ids": self.ids, "end_reason": self.end_reason,
            "status": status, "response": rest.decode("utf-8", errors="replace"), "response_cut": self._cut,
            "error": error,
        }, self.t0, self.path)


class Recorder:
    def __init__(self, folder, keep=500):
        self.folder, self.keep, self.lock, self.n = os.path.abspath(folder), max(1, int(keep)), threading.Lock(), 0
        os.makedirs(self.folder, mode=0o700, exist_ok=True)
        os.chmod(self.folder, 0o700)

    def begin(self, path, body, headers):
        return Record(self, path, body, headers)

    def write(self, obj, t0, path):
        day = time.strftime("%Y-%m-%d", time.localtime(t0))
        with self.lock:
            self.n += 1
            name = "%s-%04d-%s.json" % (time.strftime("%H%M%S", time.localtime(t0)), self.n % 10000, path.strip("/").replace("/", "_"))
            try:
                d = os.path.join(self.folder, day)
                os.makedirs(d, mode=0o700, exist_ok=True)
                f = os.path.join(d, name)
                fd = os.open(f + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as out:
                    json.dump(obj, out, ensure_ascii=False)
                os.replace(f + ".tmp", f)
                self._prune()
            except OSError as e:                                  # a full disk must not take an answer down
                print(f"[record] not written: {e}", flush=True)

    def _prune(self):
        files = []
        for day in sorted(os.listdir(self.folder)):
            d = os.path.join(self.folder, day)
            if os.path.isdir(d):
                files += [os.path.join(d, n) for n in sorted(os.listdir(d)) if n.endswith(".json")]
        for old in files[:-self.keep]:
            try:
                os.unlink(old)
            except OSError:
                pass
        for day in os.listdir(self.folder):
            d = os.path.join(self.folder, day)
            try:
                if os.path.isdir(d) and not os.listdir(d):
                    os.rmdir(d)
            except OSError:
                pass

# SPDX-License-Identifier: AGPL-3.0-only
"""monitor.py — what GET /v1/monitor answers: the engine's live numbers, the cards, and what each session is writing.

The Muse engine replaces a small file up to 20 times a second (MUSE_LIVE). This module reads it when somebody asks, turns the token ids of the
running answers into text, and watches the cards with nvidia-smi for as long as somebody is watching. With ?text=0 no text is sent at all.
An engine that keeps no such file (the Qwen4 engine) is counted by the server itself: see Meter.
Brought over from the Muse server (branch long-sessions) on 2026-12-26; Meter, Life and the switchable backend are new here.
"""
import json
import os
import select
import shlex
import stat
import subprocess
import threading
import time

FIELDS = ("index", "name", "utilization.gpu", "utilization.memory", "memory.used", "memory.total", "temperature.gpu", "temperature.memory",
          "power.draw", "power.limit", "clocks.sm", "clocks.mem")
MORE = ("clocks.max.sm", "pcie.link.gen.current", "pcie.link.width.current", "ecc.errors.uncorrected.volatile.total",
        "clocks_throttle_reasons.active")          # asked for too; a driver that refuses one of them still gives the FIELDS
TAIL = 600          # characters of each answer that are kept
IDLE = 10.0         # seconds without a question after which the cards are no longer watched


def weights_name(cmd):
    """The model with its quant, from the weights file in the engine's command: the first .gguf in it that is not a helper file."""
    for w in shlex.split(cmd or ""):
        n = os.path.basename(w)
        if n.endswith(".gguf") and not n.startswith(("dflash-", "mmproj-")):
            return n[:-5]
    return None


def _num(v):
    try:
        return float(v)
    except ValueError:
        return None


class Cards:
    """nvidia-smi in a loop, only while somebody watches."""

    def __init__(self, cmd=None):
        self.cmd, self.fields, self.limits = cmd, FIELDS if cmd else FIELDS + MORE, None
        self.lock, self.asked, self.rows, self.busy, self.retry = threading.Lock(), 0.0, {}, False, 0.0

    def get(self):
        with self.lock:
            now = self.asked = time.monotonic()
            if not self.busy and now >= self.retry:
                self.busy = True
                threading.Thread(target=self._run, daemon=True, name="cards").start()
            return [v for _, v in sorted(self.rows.items())]

    def _heat(self):
        """What each card itself says it can take: where the chip slows down, and the most its memory should reach."""
        out, at = [], {"GPU Slowdown Temp": "slowdown", "Memory Max Operating Temp": "memory.max"}
        try:
            r = subprocess.run(["nvidia-smi", "-q", "-d", "TEMPERATURE"], capture_output=True, text=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            r = ""
        for line in r.splitlines():
            if line.startswith("GPU "):
                out.append({})
            k, _, v = line.partition(":")
            if out and k.strip() in at:
                out[-1][at[k.strip()]] = _num(v.replace("C", "").strip())
        return out

    def _run(self):
        p, got = None, False
        try:
            if self.limits is None:
                self.limits = [] if self.cmd else self._heat()
            p = subprocess.Popen(self.cmd or ["nvidia-smi", "--query-gpu=" + ",".join(self.fields), "--format=csv,noheader,nounits", "-lms", "500"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True)
            while True:
                if time.monotonic() - self.asked > IDLE:
                    break
                ready, _, _ = select.select([p.stdout], [], [], 1.0)
                if not ready:
                    if p.poll() is not None:
                        break
                    continue
                line = p.stdout.readline()
                if not line:
                    break
                v = [x.strip() for x in line.split(",")]
                if len(v) == len(self.fields) and v[0].isdigit():
                    row = {k: (x if k in ("name", "clocks_throttle_reasons.active") else _num(x)) for k, x in zip(self.fields, v)}
                    if int(v[0]) < len(self.limits):
                        row.update(self.limits[int(v[0])])
                    got = True
                    with self.lock:
                        self.rows[int(v[0])] = row
        except OSError:
            pass
        finally:
            if p is not None:
                p.kill()
                p.wait()
            if not got:
                self.fields = FIELDS
            with self.lock:
                self.busy, self.rows, self.retry = False, {}, time.monotonic() + 5


class NoText:         # an adapter whose one parser is in use by the answers themselves
    def feed(self, tid):
        return None


class Reader:
    """One running answer: its ids so far, as text and as what the model is doing."""

    def __init__(self, parser):
        self.parser, self.at, self.kind, self.text = parser, 0, "", ""

    def feed(self, ids):
        for tid in ids:
            d = self.parser.feed(tid) or {}
            if d.get("reasoning_content"):
                self._add("think", d["reasoning_content"])
            elif d.get("content"):
                self._add("answer", d["content"])
            elif d.get("tool_calls"):
                for c in d["tool_calls"]:
                    self._add("tool", "%s %s\n" % (c["function"]["name"], c["function"]["arguments"]))
            elif getattr(self.parser, "_to", None) not in (None, "self", "user", "commentary"):
                self.kind = "tool"
        self.at += len(ids)

    def _add(self, kind, text):
        if kind != self.kind and self.text:
            self.text += "\n"
        self.kind, self.text = kind, (self.text + text)[-TAIL:]


class Meter:
    """What the server itself can count when the engine keeps no live file (the Qwen4 engine): prompts taken, tokens written, who is reading and writing.

    The numbers have the engine file's names, so a watcher reads either. "read" is the length of the prompts that were taken up, not what the cards
    really read: an engine that remembers the turn before reads less. It is added when the first token of an answer comes, since that is when reading ended.
    """

    def __init__(self, life=None):
        self.lock, self.t0, self.read, self.wrote, self.live, self.life = threading.Lock(), time.time(), 0, 0, {}, life

    def tap(self, stream, prompt_len, model):
        return _Tap(self, stream, prompt_len, model)

    def engine(self):
        with self.lock:
            return {"t": time.time(), "up": time.time() - self.t0, "read": self.read, "wrote": self.wrote, "counted_by": "server",
                    "live": [{"slot": k, "state": "write" if n else "read", "made": n, "i": p if n else 0, "prompt": p, "from": 0, "sess": -1}
                             for k, (n, p) in enumerate(self.live.values())]}   # the fields the engine file has, as far as the server knows them


class _Tap:
    """A stream of token ids that is counted as it passes. Everything else is the stream's own."""

    def __init__(self, meter, stream, prompt_len, model):
        self._m, self._s, self._p, self._model, self._n, self._open = meter, stream, prompt_len, model, 0, True
        with meter.lock:
            meter.live[id(self)] = (0, prompt_len)

    def __getattr__(self, name):
        return getattr(self._s, name)

    def __iter__(self):
        return self

    def __next__(self):
        tid = next(self._s)
        m = self._m
        with m.lock:
            if not self._n:
                m.read += self._p
            self._n += 1
            m.wrote += 1
            if self._open:
                m.live[id(self)] = (self._n, self._p)
        return tid

    def close(self):
        m = self._m
        with m.lock:
            was, self._open = self._open, False
            m.live.pop(id(self), None)
        if was and m.life is not None:
            m.life.add(self._model, sent=self._p, wrote=self._n, read=self._p if self._n else 0, answers=1 if self._n else 0)
        return self._s.close()


class Life:
    """Tokens and answers over all restarts, for each model, in the file the Muse server's tally keeps (same shape, so one file can serve both)."""
    KEYS = ("read", "wrote", "sent", "answers")

    def __init__(self, path):
        self.path, self.lock, self.n = path, threading.Lock(), {"v": 2, "models": {}, "engine": None}
        try:
            with open(path) as f:
                old = json.load(f)
            if old.get("v") != 2 or not isinstance(old.get("models"), dict):
                raise ValueError(path)
            self.n = old
        except FileNotFoundError:
            pass
        except (ValueError, OSError, AttributeError):                # never write over numbers that cannot be read
            try:
                os.replace(path, f"{path}.unreadable-{int(time.time())}")
            except OSError:
                pass

    def add(self, model, **more):
        with self.lock:
            m = self.n["models"].setdefault(model, {"since": time.time(), **dict.fromkeys(self.KEYS, 0)})
            for k, v in more.items():
                m[k] = m.get(k, 0) + v
            try:
                os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
                with open(self.path + ".tmp", "w") as f:
                    json.dump(self.n, f)
                os.replace(self.path + ".tmp", self.path)
            except OSError:
                pass

    def get(self):
        with self.lock:
            return {k: dict(v) for k, v in self.n["models"].items()}

    @staticmethod
    def default_path():
        return os.path.join(os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state"), "voltaire", "lifetime.json")


class Monitor:
    """`srv` is the HTTP server: its backend and chat adapter change when the engine is switched, so they are read when somebody asks."""

    def __init__(self, srv, path, cards=None, tally=None, meter=None, new_parser=None):
        self.srv, self.path, self.cards, self.tally, self.meter, self.new_parser = srv, path, cards or Cards(), tally, meter, new_parser
        self.lock, self.readers, self.t0 = threading.Lock(), {}, time.time()

    def _engine(self):
        try:
            fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            with os.fdopen(fd, "r", encoding="utf-8", errors="replace") as f:
                st = os.fstat(f.fileno())
                if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid():
                    return self.meter.engine() if self.meter else None
                # The per-port path survives a switch from Muse to Qwen. A file
                # older than this monitor belongs to the previous run. Check
                # the open descriptor since the engine replaces files atomically.
                if self.meter and st.st_mtime < self.t0:
                    return self.meter.engine()
                return json.load(f)
        except (OSError, ValueError):
            return self.meter.engine() if self.meter else None      # an engine without a live file: the server's own count

    def _slots(self):
        b = self.srv.backend
        if not hasattr(b, "_active_slots"):
            return [], 0
        with b._lock:
            return list(b._active_slots.items()), len(b._pending)

    def _health(self):
        b = self.srv.backend
        if hasattr(b, "health"):
            return b.health()
        p = getattr(b, "_proc", None)                                # the Qwen4 backend starts its engine at the first request
        return "ready" if p is None or p.poll() is None else "down"

    def _want(self, what):
        """Somebody is looking at the map or the cores: the engine measures them for the next ten seconds, and not otherwise."""
        try:
            p = self.path + what
            fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), 0o600)
            try:
                st = os.fstat(fd)
                if stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid():
                    os.utime(fd)
            finally:
                os.close(fd)
        except OSError:
            pass

    def snapshot(self, text=True, chip=False, cores=False):
        if chip or cores:
            self._want(".map")
        if cores:
            self._want(".cores")
        slots, waiting = self._slots()
        chat, out = self.srv.chat, {}
        with self.lock:
            alive = set()
            for n, st in slots:
                conv = st.req.conv
                alive.add(conv.cid)
                r = self.readers.get(conv.cid)
                if r is None:
                    try:
                        parser = self.new_parser(chat, st.req.prompt_ids) if (text and self.new_parser) else NoText()
                    except TypeError:
                        parser = self.new_parser(chat) if (text and self.new_parser) else NoText()
                    except Exception:
                        parser = NoText()
                    r = self.readers[conv.cid] = Reader(parser)
                try:
                    lock = getattr(conv, "lock", None) or getattr(conv, "event", None)
                    if lock is not None:
                        with lock:
                            tail = list(conv.queue)[r.at:] if not isinstance(conv.queue, list) else conv.queue[r.at:]
                    else:
                        tail = list(conv.queue)[r.at:] if not isinstance(conv.queue, list) else conv.queue[r.at:]
                    r.feed(tail)
                except Exception:
                    pass                                             # a watcher never disturbs an answer
                out[str(n)] = {"doing": r.kind, "text": r.text if text else "", "done": bool(getattr(st, "client_done", False))}
            for cid in [c for c in self.readers if c not in alive]:
                del self.readers[cid]
        health = self._health()
        e = self._engine() if health == "ready" else None
        mgr = getattr(self.srv, "engine_manager", None)
        return {"model": getattr(chat, "model_id", "?"), "profile": getattr(mgr, "active_id", None), "health": health, "time": time.time(),
                "server_up": time.time() - self.t0, "waiting": waiting, "slots": out, "engine": e, "cards": self.cards.get(),
                "life": self.tally.get() if self.tally else None}


def default_path(port):
    d = "/dev/shm" if os.path.isdir("/dev/shm") else os.environ.get("TMPDIR", "/tmp")
    return os.path.join(d, f"voltaire-{os.getuid()}-{port}.json")

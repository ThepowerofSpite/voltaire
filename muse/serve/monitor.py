# SPDX-License-Identifier: AGPL-3.0-only
"""monitor.py — what GET /v1/monitor answers: the engine's live numbers, the cards, and what each session is writing.

The engine replaces a small file up to 20 times a second (MUSE_LIVE). This module reads it when somebody asks, turns the token ids of the
running answers into text, and watches the cards with nvidia-smi for as long as somebody is watching. With ?text=0 no text is sent at all.
"""
import json
import os
import shlex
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
            for line in p.stdout:
                v = [x.strip() for x in line.split(",")]
                if len(v) == len(self.fields) and v[0].isdigit():
                    row = {k: (x if k in ("name", "clocks_throttle_reasons.active") else _num(x)) for k, x in zip(self.fields, v)}
                    if int(v[0]) < len(self.limits):
                        row.update(self.limits[int(v[0])])
                    got = True
                    with self.lock:
                        self.rows[int(v[0])] = row
                if time.monotonic() - self.asked > IDLE:
                    break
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


class Monitor:
    def __init__(self, backend, chat, path, cards=None, weights=None, tally=None):
        self.weights, self.tally = weights, tally
        self.backend, self.chat, self.path, self.cards = backend, chat, path, cards or Cards()
        self.lock, self.readers, self.t0 = threading.Lock(), {}, time.time()

    def _engine(self):
        try:
            with open(self.path, encoding="utf-8", errors="replace") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def _slots(self):
        b = self.backend
        if not hasattr(b, "_active_slots"):
            return [], 0
        with b._lock:
            return list(b._active_slots.items()), len(b._pending)

    def _want(self, what):
        """Somebody is looking at the map or the cores: the engine measures them for the next ten seconds, and not otherwise."""
        try:
            with open(self.path + what, "a"):
                os.utime(self.path + what)
        except OSError:
            pass

    def snapshot(self, text=True, chip=False, cores=False):
        if chip or cores:
            self._want(".map")
        if cores:
            self._want(".cores")
        slots, waiting = self._slots()
        out = {}
        with self.lock:
            alive = set()
            for n, st in slots:
                conv = st.req.conv
                alive.add(conv.cid)
                r = self.readers.get(conv.cid)
                if r is None:
                    r = self.readers[conv.cid] = Reader(self.chat.new_parser() if hasattr(self.chat, "new_parser") else NoText())
                r.feed(conv.queue[r.at:])
                out[str(n)] = {"doing": r.kind, "text": r.text if text else "", "done": st.client_done}
            for cid in [c for c in self.readers if c not in alive]:
                del self.readers[cid]
        health = self.backend.health() if hasattr(self.backend, "health") else "unknown"
        e = self._engine() if health == "ready" else None
        return {"model": self.weights or getattr(self.chat, "model_id", "?"), "health": health, "time": time.time(), "server_up": time.time() - self.t0,
                "waiting": waiting, "slots": out, "engine": e, "cards": self.cards.get(), "life": self.tally.get() if self.tally else None}


def default_path(port):
    d = "/dev/shm" if os.path.isdir("/dev/shm") else os.environ.get("TMPDIR", "/tmp")
    return os.path.join(d, f"voltaire-{os.getuid()}-{port}.json")

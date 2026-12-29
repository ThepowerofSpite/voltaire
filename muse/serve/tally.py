# SPDX-License-Identifier: AGPL-3.0-only
"""tally.py — what this server has done since it was first started, for each model: tokens read, tokens written, answers given.

The engine counts from zero each time it starts and leaves its numbers in the MUSE_LIVE file (an engine without a live screen: in MUSE_LIVE.count).
They are added up here in a small file that outlives restarts. "read" is what the cards really read; "sent" is the length of all prompts, most of
which the engine still remembers from the turn before.
"""
import json
import os
import threading
import time

KEYS = ("read", "wrote", "sent", "answers")


def default_path():
    return os.path.join(os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state"), "voltaire", "lifetime.json")


class Tally:
    def __init__(self, path, live, model, every=2.0):
        self.path, self.live, self.model, self.lock = path, live, model, threading.Lock()
        self.n = {"v": 2, "models": {}, "engine": None}
        try:
            with open(path) as f:
                old = json.load(f)
            if old["v"] == 1:                                   # one count, from before there were several models: Muse's
                old = {"v": 2, "models": {"Muse-Glimmer-1.5-30B": {k: old[k] for k in ("since", *KEYS)}}, "engine": old["engine"] and ["Muse-Glimmer-1.5-30B", *old["engine"]]}
            if any(not isinstance(m[k], (int, float)) for m in old["models"].values() for k in ("since", *KEYS)):
                raise ValueError(path)
            self.n = {"v": 2, "models": old["models"], "engine": old["engine"]}
        except FileNotFoundError:
            pass
        except (ValueError, KeyError, TypeError, AttributeError):  # never write over numbers that cannot be read
            os.replace(path, f"{path}.unreadable-{int(time.time())}")
            print(f"[tally] {path} could not be read; kept beside it, counting from zero", flush=True)
        last = self.n["engine"]
        self.look(last[0] if last else model)                   # what the last engine did after the last look, and that may have been another model
        if every:
            threading.Thread(target=self._run, args=(every,), daemon=True, name="tally").start()

    def _run(self, every):
        while True:
            time.sleep(every)
            try:
                self.look()
            except OSError as e:
                print(f"[tally] {e}", flush=True)
                time.sleep(60)

    def _of(self, model):
        return self.n["models"].setdefault(model, {"since": time.time(), **dict.fromkeys(KEYS, 0)})

    def look(self, model=None):
        """Adds what the engine has done since the last look."""
        model = model or self.model
        for p in (self.live + ".count", self.live):
            try:
                with open(p, encoding="utf-8", errors="replace") as f:
                    e = json.load(f)
                born, read, wrote = round(e["t"] - e["up"]), e["read"], e["wrote"]
                break
            except (OSError, ValueError, KeyError, TypeError):
                pass
        else:
            return
        with self.lock:
            last = self.n["engine"]
            same = last and last[0] == model and abs(last[1] - born) <= 1 and read >= last[2] and wrote >= last[3]
            r, w = (read - last[2], wrote - last[3]) if same else (read, wrote)
            if r or w or not same:
                m = self._of(model)
                m["read"] += r
                m["wrote"] += w
                self.n["engine"] = [model, born, read, wrote]
                self._save()

    def answer(self, sent):
        """An answer came to its end; one the client gave up on does not count."""
        with self.lock:
            m = self._of(self.model)
            m["answers"] += 1
            m["sent"] += sent
            try:
                self._save()
            except OSError as e:
                print(f"[tally] {e}", flush=True)

    def _save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path + ".new", "w") as f:
            json.dump(self.n, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(self.path + ".new", self.path)

    def get(self):
        with self.lock:
            return {k: dict(m) for k, m in self.n["models"].items()}

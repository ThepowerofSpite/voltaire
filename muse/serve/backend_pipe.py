# SPDX-License-Identifier: AGPL-3.0-only
"""backend_pipe.py — persistent engine process backend for serve/.

One engine process is started from `--engine-cmd` and speaks a line protocol
on stdin/stdout (Mistral 5 and Qwen4 agree on the request line):

  stdin, one line per request of a batch:
    <slot> <prompt_len> <token_0> ... <token_{prompt_len-1}> <max_tokens>
  a blank line ends the batch.

  stdout, flushed per line:
    caps <tokens...>            optional capability line; must be the FIRST
                                stdout line, once. Tokens are space separated:
                                cancel = accepts '<slot> cancel' on stdin;
                                join = accepts new request submissions (lines
                                plus blank line) into free slots while other
                                slots decode. Old engines print "caps cancel",
                                new Mistral build-13 prints "caps cancel join";
                                reject = prints 'reject <slot> <reason>' when a
                                submitted request is rejected before streaming.
    <slot> <id>                 accepted token
    <slot> end                  Qwen4
    <slot> end stop|length      Mistral (reason optional; accepted for both)
    <slot> end cancel           slot cancelled via stdin (both engines)
    reject <slot> <reason>      request rejected (only when caps has reject)

Optional cancel protocol (agreed with m5-chatm/m5-qbuild): an engine that
announces "cancel" in its first-line caps may receive `<slot> cancel` lines
on stdin while a batch is running.  Backend sends one for a client cancel or
stop id (if cancel_line option is on AND the engine announced it), stops that
slot's client stream immediately, and expects the engine to stop the slot and
print `<slot> end cancel`.  Engines without the capability never receive
cancel lines and behave as before (drain to end).

Join protocol (Mistral build-13): an engine that announces "join" accepts a
complete submission (one or more request lines plus a blank line) at any
time, using only currently free external slots 0..batch_size-1. Its decode
pauses for prefill of the new slot(s) while live slots wait. The backend
submits requests into free slots without waiting for the running batch to
finish and reuses slots as the engine emits their end line. Engines without
"join" keep the batch-at-a-time behavior (a request arriving while a batch is
running waits for the next batch). Keep/cache matching is engine-side and
needs no request field: the backend always sends the full prompt token ids.

Requests are collected for a short window (default 50 ms) up to the engine's
batch size (default 8).  A batch is written all at once and tokens are
streamed to the waiting request iterators as the engine prints them.  Up to a
waiting queue of 4 x batch_size requests (queue_size / --pipe-queue) are
admitted, beyond that start() raises CapacityExceeded (the server answers
429 with Retry-After).  The engine's end reason is kept on the stream as
`end_reason` ('stop'/'length'/'cancel'): '<slot> end length' below max_tokens
means the engine ran out of positions, and the server reports length.

Client disconnect/cancel or a stop id ends that slot's client stream; with
cancel capability the engine is told to stop the slot at once, otherwise the
backend keeps draining that slot's remaining engine lines (and ignores them)
until the engine prints its `<slot> end`, so the engine stays alive.  If the
engine exits, the active requests get a 502 ApiError and a fresh engine is
started at once, so /health goes back to ready by itself.  One that died before
it said anything, or for the fourth time in ten minutes, waits for the next
request, so a broken engine is never started in a loop.

Differences between engines are options:
  batch_size          engine slot count / max requests per batch
  max_positions       per-conversation token capacity (server capacity check)
  batch_window        seconds to collect waiting requests
  require_end_reason  True for `<slot> end stop|length|cancel`; default False
                      accepts both that and Qwen4's bare `<slot> end`
  cancel_line         send `<slot> cancel` when the engine announces
                      `caps cancel` (default True; effective only if announced;
                      False disables even for announcing engines)
  draft_width         Qwen4 draft width W for the L+max_tokens-2+W capacity rule
"""
from __future__ import annotations

import atexit
from concurrent.futures import Future
import shlex
import secrets
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from backend import Backend, Capacity, CapacityExceeded, Cancelled, IdStream  # noqa: E402


def _api_error(status: int, code: str, message: str) -> Exception:
    """Make server.py's ApiError so HTTP/SSE layers map it correctly."""
    for name in ("__main__", "server"):
        mod = sys.modules.get(name)
        cls = getattr(mod, "ApiError", None)
        if cls is not None:
            return cls(status, code, message)
    return RuntimeError(message)


class _Conv:
    def __init__(self, cid: str, prompt_len: int):
        self.lock = threading.Lock()
        self.event = threading.Condition(self.lock)
        self.cid = cid
        self.queue: list[int] = []
        self.cancelled = False
        self.finished = False
        self.error: tuple[int, str, str] | None = None
        self.prompt_len = prompt_len
        self.generated = 0
        self.stopped_by = None
        self.end_reason = None   # engine's '<slot> end' reason: stop|length|cancel


class _PipeStream(IdStream):
    """Iterator over a slot's streamed tokens (and its protocol errors)."""

    def __iter__(self):
        return self

    @property
    def end_reason(self):
        """The engine's end reason ('stop'/'length'/'cancel'), once known."""
        return getattr(self._conv, "end_reason", None)

    def __next__(self) -> int:
        conv = self._conv
        with conv.event:
            while True:
                if self._pos < len(conv.queue):
                    tid = conv.queue[self._pos]
                    self._pos += 1
                    conv.generated += 1
                    return tid
                if conv.error is not None:
                    raise _api_error(*conv.error)
                if conv.cancelled:
                    raise Cancelled
                if conv.finished:
                    raise StopIteration
                conv.event.wait(0.1)


class _Req:
    __slots__ = ("conv", "prompt_ids", "max_new", "stop_ids", "sampling")

    def __init__(self, conv, prompt_ids, max_new, stop_ids, sampling=None):
        self.conv = conv
        self.prompt_ids = list(prompt_ids)
        self.max_new = int(max_new)
        self.stop_ids = list(stop_ids)
        self.sampling = sampling

    def tail(self) -> str:
        """' TEMPERATURE TOP_P TOP_K SEED' for a sampled request, '' for a greedy one; then ' steer SHARE' if asked for."""
        s = self.sampling
        steer = f" steer {s.steer:.6g}" if s is not None and s.steer else ""
        if s is None or not s.temperature > 0:
            return steer
        seed = secrets.randbits(63) if s.seed is None else int(s.seed) & (2 ** 63 - 1)
        return f" {s.temperature:.6g} {s.top_p:.6g} {s.top_k or 64} {seed}{steer}"


class _Slot:
    """Engine-side state of one request in an active engine slot."""

    def __init__(self, slot: int, req: _Req):
        self.slot = slot
        self.req = req
        self.stop_set = set(req.stop_ids)
        self.ended = False
        self.cancel_sent = False
        self.client_done = False
        self.generated = 0
        self.proc = None
        self.submitted = False
        self.started_streaming = False

    def token(self, tid: int) -> bool:
        """Return True if the request's client stream just ended on a stop id."""
        conv = self.req.conv
        with conv.event:
            if conv.cancelled or self.client_done:
                return False
            if self.generated >= self.req.max_new:
                return False
            if tid in self.stop_set:
                conv.stopped_by = tid
                self.client_done = True
                conv.finished = True
                conv.event.notify_all()
                return True
            conv.queue.append(tid)
            self.generated += 1
            if self.generated >= self.req.max_new:
                # Engine should print <slot> end next; finish the client now.
                self.client_done = True
                conv.finished = True
            conv.event.notify_all()
            return False

    def end(self, reason: str | None) -> None:
        self.ended = True
        conv = self.req.conv
        with conv.event:
            conv.end_reason = reason   # keep it for the server (audit 2, item 5):
                                       # 'length' below max_tokens means the engine
                                       # ran out of positions, not a normal stop
            if conv.cancelled:
                conv.finished = True
                conv.event.notify_all()
                return
            if not self.client_done:
                if reason == "stop" or (reason is None and self.generated < self.req.max_new):
                    # Engine suppressed the stop id; attribute to the adapter's
                    # engine stop id (the first stop id the server passed).
                    if self.req.stop_ids:
                        conv.stopped_by = self.req.stop_ids[0]
                self.client_done = True
                conv.finished = True
                conv.event.notify_all()


class _Batch:
    """Currently submitted engine batch, for cancel-line lookup."""

    def __init__(self, proc: subprocess.Popen, slots: dict[int, _Slot]):
        self.proc = proc
        self.slots = slots
        self.by_cid = {st.req.conv.cid: st for st in slots.values()}
        self.submitted = False


class PipeBackend(Backend):
    """Backend over one persistent stdin/stdout engine process."""

    def __init__(self, engine_cmd, batch_size: int = 8, max_positions: int = 131072,
                 batch_window: float = 0.05, require_end_reason: bool = False,
                 greedy_only: bool = True, samples: bool = False, draft_width: int | None = None,
                 cancel_line: bool = True, queue_size: int | None = None):
        if not engine_cmd:
            raise ValueError("PipeBackend needs engine_cmd")
        self.engine_cmd = engine_cmd
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        # audit 2, item 6: requests beyond the engine slots wait in a queue
        # (default 4 x batch_size) instead of being refused; only beyond
        # slots + queue does start() raise CapacityExceeded (429 + Retry-After).
        if queue_size is None:
            queue_size = 4 * self.batch_size
        self.queue_size = int(queue_size)
        if self.queue_size < 0:
            raise ValueError("queue_size must be >= 0")
        self.batch_window = float(batch_window)
        self.require_end_reason = bool(require_end_reason)
        self.greedy_only = bool(greedy_only) and not samples
        self.samples = bool(samples)          # the engine takes sampling settings (caps sample)
        self.cancel_line = bool(cancel_line)
        if draft_width is not None:
            draft_width = int(draft_width)
            if draft_width < 1:
                raise ValueError("draft_width must be >= 1 (or None for the simple rule)")
        self.draft_width = draft_width
        self._cap = Capacity(self.batch_size + self.queue_size, int(max_positions))

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._convs: dict[str, _Conv] = {}
        self._pending: list[_Req] = []
        self._closed = False

        self._engine_lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self.engine_starts = 0
        self._reloads: list[float] = []       # when it was loaded again by itself
        self._stdin_lock = threading.Lock()
        self._active_batch: _Batch | None = None   # kept for compatibility
        self._active_slots: dict[int, _Slot] = {}
        self._slot_by_cid: dict[str, _Slot] = {}
        self.cancel_announced = False
        self.join_announced = False
        self.reject_announced = False
        self.steers = False                   # caps steer: the engine has a direction loaded
        self._stdout_started = False
        self.elastic = False
        self._voice_cap = False
        self._voice_pending = None

        self._thread = threading.Thread(target=self._coordinator, daemon=True,
                                        name="pipe-coordinator")
        self._thread.start()
        atexit.register(self._atexit_kill)
        # Start the persistent engine once at server start; if that fails,
        # the first request retries and reports 502 while later ones retry.
        try:
            self._ensure_engine()
        except Exception as e:
            print(f"[pipe] engine start failed: {e}", file=sys.stderr, flush=True)

    # ---- Backend interface ------------------------------------------------
    def capacity(self) -> Capacity:
        return self._cap

    def allows_positions(self, prompt_len: int, max_new: int) -> bool:
        """Admission check; Qwen4 rule when draft_width is set.

        Qwen4 --serve: L <= CAPACITY and, if max_tokens >= 2,
        L + max_tokens - 2 + W <= CAPACITY.  Default (no draft_width):
        prompt + max_new <= max_positions (Mistral).
        """
        cap = self._cap.max_positions
        if prompt_len < 1 or max_new < 1 or prompt_len > cap:
            return False
        if self.draft_width is not None:
            if max_new >= 2 and prompt_len + max_new - 2 + self.draft_width > cap:
                return False
            return True
        return prompt_len + max_new <= cap

    def position_error(self, prompt_len: int, max_new: int) -> str:
        cap = self._cap.max_positions
        if self.draft_width is not None:
            if max_new >= 2:
                need = prompt_len + max_new - 2 + self.draft_width
                return (f"prompt ({prompt_len}) + max_tokens ({max_new}) - 2 + draft width "
                        f"({self.draft_width}) = {need} exceeds {cap} positions "
                        f"(Qwen4 capacity rule)")
            return f"prompt ({prompt_len}) exceeds {cap} positions"
        return f"prompt ({prompt_len}) + max_tokens ({max_new}) exceeds {cap} positions"

    def health(self) -> str:
        """"ready", "loading" or "stopped". An engine that prints no caps line looks as if it were loading."""
        p = self._proc
        if p is None or p.poll() is not None:
            return "stopped"
        return "ready" if self._stdout_started else "loading"

    @property
    def cancel_enabled(self) -> bool:
        """True only when the option is on AND the engine announced caps cancel."""
        return bool(self.cancel_line and self.cancel_announced)

    @property
    def join_enabled(self) -> bool:
        """True when the engine announced the join capability (caps ... join)."""
        return bool(self.join_announced)

    @property
    def reject_enabled(self) -> bool:
        """True when the engine announced the reject capability (caps ... reject)."""
        return bool(self.reject_announced)

    def active(self) -> int:
        with self._lock:
            return len(self._convs)

    def _forget(self, cid: str) -> None:
        slot = None
        with self._lock:
            conv = self._convs.pop(cid, None)
            if conv is not None:
                self._pending = [r for r in self._pending if r.conv is not conv]
                self._cond.notify_all()
                slot = self._slot_by_cid.get(cid)
        if conv is not None and not conv.finished and not conv.cancelled:
            with conv.event:
                conv.cancelled = True
                conv.event.notify_all()
            if slot is not None:
                self._maybe_send_cancel(slot)

    def start(self, conversation_id: str, prompt_ids: list[int], sampling,
              max_new: int, stop_ids: list[int]) -> _PipeStream:
        if self.greedy_only:
            temp = 0.0 if sampling is None else float(getattr(sampling, "temperature", 0.0))
            if temp > 0.0:
                raise _api_error(
                    400, "invalid_request",
                    f"pipe engines are greedy only: temperature must be 0 or absent (got {temp:g})")
        if not isinstance(prompt_ids, (list, tuple)) or len(prompt_ids) < 1:
            raise _api_error(400, "invalid_request", "pipe backend needs a non-empty prompt")
        if not isinstance(max_new, int) or max_new < 1:
            raise _api_error(400, "invalid_request", "max_tokens must be a positive integer")
        with self._lock:
            if conversation_id in self._convs:
                raise ValueError(f"conversation {conversation_id} already live")
            if len(self._convs) >= self._cap.max_conversations:
                raise CapacityExceeded(
                    f"too many conversations ({self.batch_size} engine slots + "
                    f"{self.queue_size} waiting)")
            if not self.allows_positions(len(prompt_ids), max_new):
                raise CapacityExceeded(self.position_error(len(prompt_ids), max_new))
            conv = _Conv(conversation_id, len(prompt_ids))
            self._convs[conversation_id] = conv
            self._pending.append(_Req(conv, prompt_ids, max_new, stop_ids, sampling if self.samples else None))
            self._cond.notify_all()
        return _PipeStream(self, conv, conversation_id)

    def cancel(self, conversation_id: str) -> None:
        slot = None
        with self._lock:
            conv = self._convs.get(conversation_id)
            if conv is None:
                return
            self._pending = [r for r in self._pending if r.conv is not conv]
            self._cond.notify_all()
            slot = self._slot_by_cid.get(conversation_id)
        with conv.event:
            conv.cancelled = True
            conv.event.notify_all()
        if slot is not None:
            self._maybe_send_cancel(slot)

    def reserve_voice(self, gpu0_mib: int, gpu1_mib: int, timeout=10.0) -> int | None:
        """Absolute memory hold for a local supervisor. None means busy.

        Only one command may be outstanding, including after a timeout.
        On timeout the hold is unknown. Do not launch a worker. Wait for
        reconciliation and explicitly release the hold after worker exit.
        """
        if any(type(v) is not int or not 0 <= v <= 65536 for v in (gpu0_mib, gpu1_mib)):
            raise ValueError("voice reservations must be whole MiB in [0, 65536]")
        result = Future()
        with self._stdin_lock:
            with self._lock:
                proc = self._proc
                if self._closed or not self._voice_cap or proc is None:
                    raise RuntimeError("voice reservations unavailable")
                if self._voice_pending is not None:
                    raise RuntimeError("previous voice request still pending")
                self._voice_pending = (proc, result)
            try:
                proc.stdin.write(f"voice {gpu0_mib} {gpu1_mib}\n")
                proc.stdin.flush()
            except Exception:
                with self._lock:
                    if self._voice_pending == (proc, result):
                        self._voice_pending = None
                raise
        return result.result(timeout=timeout)

    def _finish_voice(self, proc, fields):
        with self._lock:
            pending = self._voice_pending
            if pending is None or pending[0] is not proc:
                return
            self._voice_pending = None
        future = pending[1]
        if fields == ["voice", "busy"]:
            future.set_result(None)
        elif (len(fields) == 3 and fields[:2] == ["voice", "ready"]
              and fields[2].isdigit() and int(fields[2]) > 0):
            future.set_result(int(fields[2]))
        else:
            future.set_exception(RuntimeError("voice reservation unconfirmed"))

    def _maybe_send_cancel(self, slot: _Slot) -> bool:
        """Write '<slot> cancel' once if option on, engine announced cap and
        the slot is submitted/active.  Must not hold self._lock."""
        with self._stdin_lock:
            with self._lock:
                if not (self.cancel_line and self.cancel_announced):
                    return False
                proc = self._proc
                if proc is None or slot.proc is not proc:
                    return False
                if self._active_slots.get(slot.slot) is not slot:
                    return False
                if not slot.submitted or slot.ended or slot.cancel_sent:
                    return False
                slot.cancel_sent = True
            try:
                proc.stdin.write(f"{slot.slot} cancel\n")
                proc.stdin.flush()
                return True
            except Exception:
                # Engine died; the reader loop will report EOF/death.
                return False

    def shutdown(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        p = self._proc
        if p is not None and p.poll() is None:
            # Let the engine finish the current batch and exit on EOF first.
            try:
                p.stdin.close()
            except Exception:
                pass
            try:
                p.wait(timeout=2.0)
            except Exception:
                pass
        self._kill_proc()
        self._thread.join(timeout=2.0)

    # ---- engine process ---------------------------------------------------
    def _start_cmd_list(self) -> list[str]:
        if isinstance(self.engine_cmd, (list, tuple)):
            return [str(x) for x in self.engine_cmd]
        return shlex.split(str(self.engine_cmd))

    def _ensure_engine(self) -> subprocess.Popen:
        with self._engine_lock:
            p = self._proc
            if p is not None:
                if p.poll() is None:
                    return p
                # The previous engine died while idle: drop it and restart.
                rc = p.returncode
                self._fail_active_slots(
                    (502, "api_error", f"pipe engine died mid-batch (exit {rc})"), p)
                self._proc = None
                try:
                    p.stdin.close()
                except Exception:
                    pass
                try:
                    p.stdout.close()
                except Exception:
                    pass
                print(f"[pipe] engine exited between batches (rc {rc}); restarting",
                      file=sys.stderr, flush=True)
            elif self._active_slots:
                self._fail_active_slots(
                    (502, "api_error", "pipe engine died mid-batch (exit None)"), None)
            cmd = self._start_cmd_list()
            if not cmd:
                raise ValueError("empty engine_cmd")
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=None, text=True, bufsize=1)
            self._proc = p
            self.engine_starts += 1
            with self._lock:
                self.cancel_announced = False
                self.join_announced = False
                self.reject_announced = False
                self.steers = False
                self.elastic = self._voice_cap = False
                self._stdout_started = False
            print(f"[pipe] engine started pid {p.pid}: {cmd[0]}", file=sys.stderr, flush=True)
            threading.Thread(target=self._read_engine, args=(p,), daemon=True,
                             name="pipe-reader").start()
            return p

    def _reload(self) -> None:
        """Load the engine again after it died, without waiting for a request. Not if it never got as far as speaking,
        and three times in ten minutes at most: then it would only fail again, and the next request tries."""
        now = time.monotonic()
        self._reloads = [t for t in self._reloads if now - t < 600]
        if self._closed or not self._stdout_started or len(self._reloads) >= 3:
            return
        self._reloads.append(now)
        try:
            self._ensure_engine()
        except Exception as e:
            print(f"[pipe] engine start failed: {e}", file=sys.stderr, flush=True)

    def _kill_proc(self, p: subprocess.Popen | None = None, terminate: bool = True) -> None:
        with self._engine_lock:
            if p is None:
                p = self._proc
            if p is None:
                return
            if self._proc is p:
                self._proc = None
        try:
            p.stdin.close()
        except Exception:
            pass
        if terminate and p.poll() is None:
            try:
                p.terminate()
                p.wait(timeout=2.0)
            except Exception:
                try:
                    p.kill()
                    p.wait(timeout=2.0)
                except Exception:
                    pass
        try:
            p.stdout.close()
        except Exception:
            pass

    def _atexit_kill(self) -> None:
        try:
            self._kill_proc()
        except Exception:
            pass

    # ---- engine stdout reader ---------------------------------------------
    def _fail_slots(self, slots: list[_Slot], err: tuple[int, str, str]) -> None:
        with self._lock:
            for st in slots:
                st.ended = True
                if self._active_slots.get(st.slot) is st:
                    del self._active_slots[st.slot]
                cid = st.req.conv.cid
                if self._slot_by_cid.get(cid) is st:
                    del self._slot_by_cid[cid]
            self._cond.notify_all()
        for st in slots:
            conv = st.req.conv
            with conv.event:
                if not conv.finished and not conv.cancelled:
                    conv.error = err
                    conv.finished = True
                    conv.event.notify_all()

    def _fail_active_slots(self, err: tuple[int, str, str],
                           proc: subprocess.Popen | None = None) -> None:
        with self._lock:
            targets = [st for st in self._active_slots.values()
                       if proc is None or st.proc is proc]
        if targets:
            self._fail_slots(targets, err)

    def _engine_protocol_error(self, p: subprocess.Popen, msg: str) -> None:
        print(f"[pipe] batch FAILED: {msg}", file=sys.stderr, flush=True)
        if self._proc is p:
            self._kill_proc(p)
            self._fail_active_slots((502, "api_error", msg), p)
            self._reload()

    def _handle_reject(self, p: subprocess.Popen, slot_id: int, reason: str) -> None:
        """Handle 'reject <slot> <reason>' from an engine announcing reject.

        Only a request that has not yet streamed a token is failed, and its
        engine slot is freed for reuse.  A slot whose conversation already
        started streaming is left untouched; an unknown slot is only logged.
        """
        with self._lock:
            st = self._active_slots.get(slot_id)
        if st is None or st.proc is not p:
            print(f"[pipe] ignored reject for unknown slot {slot_id}: {reason}",
                  file=sys.stderr, flush=True)
            return
        if st.started_streaming:
            print(f"[pipe] ignored reject for streaming slot {slot_id}: {reason}",
                  file=sys.stderr, flush=True)
            return
        if reason == "capacity":
            err = (400, "exceed_context_size_error",
                   f"engine rejected request on slot {slot_id}: {reason}")
        elif reason == "cache_memory":
            err = (503, "overloaded_error", "Muse could not back the requested KV blocks")
        elif reason in ("prompt_length", "prompt_ids", "token_id",
                        "max_tokens", "trailing_field"):
            err = (400, "invalid_request",
                   f"engine rejected request on slot {slot_id}: {reason}")
        else:
            # slot_live, duplicate_slot, too_many, slot_range or an unknown
            # reason mean server and engine disagree about slots: not caller.
            print(f"[pipe] PROTOCOL DESYNC: engine rejected slot {slot_id} "
                  f"with reason {reason!r}", file=sys.stderr, flush=True)
            err = (502, "api_error",
                   f"engine rejected request on slot {slot_id}: {reason}")
        self._fail_slots([st], err)

    def _read_engine(self, p: subprocess.Popen) -> None:
        try:
            while True:
                try:
                    line = p.stdout.readline()
                except Exception as e:
                    if self._proc is p:
                        msg = f"pipe engine read failed: {type(e).__name__}: {e}"
                        print(f"[pipe] batch FAILED: {msg}", file=sys.stderr, flush=True)
                        self._kill_proc(p)
                        self._fail_active_slots((502, "api_error", msg), p)
                    return
                if line == "":
                    rc = p.poll()
                    if rc is None:
                        try:
                            rc = p.wait(timeout=2.0)
                        except Exception:
                            rc = None
                    if self._proc is not p:
                        return
                    with self._lock:
                        has_active = any(st.proc is p for st in self._active_slots.values())
                    if has_active:
                        self._kill_proc(p)
                        self._fail_active_slots(
                            (502, "api_error",
                             f"pipe engine died mid-batch (exit {rc})"), p)
                    self._reload()
                    return
                raw = line.strip()
                if not raw or raw.startswith("#"):
                    continue
                if self._proc is not p:
                    return
                f = raw.split()
                if f and f[0] == "caps":
                    with self._lock:
                        if self._stdout_started:
                            late = True
                        else:
                            late = False
                            self._stdout_started = True
                            caps = set(f[1:])
                            self.elastic = "elastic" in caps
                            self._voice_cap = self.elastic and "voice" in caps
                            self.cancel_announced = "cancel" in caps
                            self.join_announced = "join" in caps
                            self.reject_announced = "reject" in caps
                            self.steers = "steer" in caps and self.samples      # without samples no settings are passed on
                            snapshot = list(self._active_slots.values())
                            self._cond.notify_all()
                    if late:
                        self._engine_protocol_error(
                            p, f"pipe engine protocol error: {raw!r} is not the first stdout line")
                        return
                    cap_txt = " ".join(f[1:]) or "(none)"
                    if self.cancel_announced and not self.cancel_line:
                        cap_txt += " (disabled by --no-pipe-cancel)"
                    print(f"[pipe] engine caps: {cap_txt}", file=sys.stderr, flush=True)
                    for st in snapshot:
                        if st.req.conv.cancelled and not st.ended:
                            self._maybe_send_cancel(st)
                    continue
                if self._voice_cap and f and f[0] == "voice":
                    self._finish_voice(p, f)
                    continue
                if self.reject_announced and f and f[0] == "reject":
                    with self._lock:
                        self._stdout_started = True
                    if len(f) != 3:
                        self._engine_protocol_error(
                            p, f"pipe engine protocol error: bad reject line {raw!r}")
                        return
                    try:
                        rslot = int(f[1])
                    except ValueError:
                        self._engine_protocol_error(
                            p, f"pipe engine protocol error: bad reject slot {raw!r}")
                        return
                    self._handle_reject(p, rslot, f[2])
                    continue
                with self._lock:
                    self._stdout_started = True
                try:
                    slot_id = int(f[0])
                except (ValueError, IndexError):
                    self._engine_protocol_error(
                        p, f"pipe engine protocol error: bad slot line {raw!r}")
                    return
                with self._lock:
                    st = self._active_slots.get(slot_id)
                if st is None:
                    self._engine_protocol_error(
                        p, f"pipe engine protocol error: unknown slot {slot_id} in {raw!r}")
                    return
                if len(f) == 2 and f[1] == "end":
                    reason = None
                elif len(f) == 2:
                    try:
                        tid = int(f[1])
                    except ValueError:
                        self._engine_protocol_error(
                            p, f"pipe engine protocol error: bad token line {raw!r}")
                        return
                    st.started_streaming = True
                    if st.token(tid):
                        # stop id ended the client stream early: ask engine to stop slot
                        self._maybe_send_cancel(st)
                    continue
                elif len(f) == 3 and f[1] == "end" and f[2] in ("stop", "length", "cancel"):
                    reason = f[2]
                else:
                    self._engine_protocol_error(
                        p, f"pipe engine protocol error: bad end line {raw!r}")
                    return
                if self.require_end_reason and reason is None:
                    self._engine_protocol_error(
                        p, f"pipe engine protocol error: missing end reason in {raw!r}")
                    return
                if not st.ended:
                    st.end(reason)
                    with self._lock:
                        if self._active_slots.get(slot_id) is st:
                            del self._active_slots[slot_id]
                        cid = st.req.conv.cid
                        if self._slot_by_cid.get(cid) is st:
                            del self._slot_by_cid[cid]
                        self._cond.notify_all()
        except Exception as e:
            if self._proc is p:
                traceback.print_exc()
                self._kill_proc(p)
                self._fail_active_slots(
                    (502, "api_error", f"pipe reader failure: {type(e).__name__}: {e}"), p)

        finally:
            self._finish_voice(p, [])

    # ---- batch coordinator ------------------------------------------------
    def _coordinator(self) -> None:
        while True:
            batch: list[_Req] | None = None
            with self._cond:
                while True:
                    if self._closed and not self._pending:
                        return
                    free = self.batch_size - len(self._active_slots)
                    join = self.join_announced
                    can_submit = (bool(self._pending) and free > 0
                                  and (join or not self._active_slots))
                    if can_submit:
                        limit = min(free, self.batch_size)
                        deadline = time.monotonic() + self.batch_window
                        while len(self._pending) < limit and not self._closed:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                break
                            self._cond.wait(remaining)
                        take = min(limit, len(self._pending))
                        chosen: list[_Req] = []
                        while self._pending and len(chosen) < take:
                            req = self._pending.pop(0)
                            if not req.conv.cancelled:
                                chosen.append(req)
                        if chosen:
                            batch = chosen
                            break
                        continue
                    if self._closed:
                        return
                    self._cond.wait(0.1)
            if batch is None:
                continue
            self._run_submission(batch)

    def _fail_batch(self, batch: list[_Req], err: tuple[int, str, str]) -> None:
        for req in batch:
            conv = req.conv
            with conv.event:
                if not conv.finished and not conv.cancelled:
                    conv.error = err
                    conv.finished = True
                    conv.event.notify_all()

    @staticmethod
    def _err_from(exc: Exception, fallback: str) -> tuple[int, str, str]:
        if getattr(exc, "status", None) is not None:
            return int(exc.status), str(getattr(exc, "code", "api_error")), str(exc)
        return 502, "api_error", f"{fallback}: {exc}"

    def _run_submission(self, reqs: list[_Req]) -> None:
        slots: list[_Slot] = []
        proc = None
        try:
            try:
                proc = self._ensure_engine()
            except Exception as e:
                raise _api_error(502, "api_error", f"pipe engine failed to start: {e}")

            with self._cond:
                used = set(self._active_slots)
                free_slots = [s for s in range(self.batch_size) if s not in used]
                if len(free_slots) < len(reqs):
                    # Should not happen with one coordinator; keep leftovers queued.
                    self._pending[0:0] = reqs[len(free_slots):]
                    reqs = reqs[:len(free_slots)]
                if not reqs:
                    return
                lines = []
                for req, slot_id in zip(reqs, free_slots):
                    st = _Slot(slot_id, req)
                    st.proc = proc
                    self._active_slots[slot_id] = st
                    self._slot_by_cid[req.conv.cid] = st
                    slots.append(st)
                    lines.append(f"{slot_id} {len(req.prompt_ids)} "
                                 + " ".join(str(x) for x in req.prompt_ids)
                                 + f" {req.max_new}{req.tail()}\n")
            payload = "".join(lines) + "\n"
            try:
                with self._stdin_lock:
                    proc.stdin.write(payload)
                    proc.stdin.flush()
            except Exception as e:
                raise _api_error(502, "api_error",
                                 f"pipe engine write failed: {type(e).__name__}: {e}")
            with self._lock:
                for st in slots:
                    st.submitted = True
                raced = [st for st in slots
                         if st.req.conv.cancelled and not st.ended]
            # A cancel that raced with submission waits until here.
            for st in raced:
                self._maybe_send_cancel(st)
        except Exception as e:
            err = self._err_from(e, "pipe engine failure")
            if err[0] == 502 and proc is not None:
                # make sure a broken engine cannot corrupt the next batch; its other sessions end here too, for
                # nobody reads what a dropped engine says
                self._kill_proc(proc)
                self._fail_active_slots(err, proc)
            if slots:
                self._fail_slots(slots, err)
            self._fail_batch(reqs, err)
            print(f"[pipe] batch FAILED: {err[2]}", file=sys.stderr, flush=True)
            if err[0] == 502 and proc is not None:
                self._reload()

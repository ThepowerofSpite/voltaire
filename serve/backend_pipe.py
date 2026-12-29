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
engine exits mid-batch the active requests get a 502 ApiError; the next
request starts a fresh engine process.  An engine that died while idle is
replaced on the next request.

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
import os
import shlex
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


def parse_tier_spec(val) -> int | None:
    """Parse a context tier spec ('auto', '256k', '128K', 262144) -> token capacity or None."""
    if val is None:
        return None
    if isinstance(val, int):
        if val < 1:
            raise ValueError(f"context tier must be positive, got {val}")
        return val
    s = str(val).strip().lower()
    if not s or s == "auto":
        return None
    mult = 1
    if s.endswith("k"):
        mult = 1024
        s = s[:-1]
    elif s.endswith("m"):
        mult = 1024 * 1024
        s = s[:-1]
    try:
        n = int(s) * mult
    except ValueError:
        raise ValueError(f"invalid context tier: {val!r}")
    if n < 1:
        raise ValueError(f"context tier must be positive, got {val!r}")
    return n


def parse_slot_layout(spec) -> tuple[list[int], list[str]]:
    """Parse tiered slot capacities with optional multipliers & role reservations.

    Supported forms:
      - '6x128k'
      - '256k:architect,128k:coder,128k:coder,64k:reviewer,64k,32k'
      - '1x256k:architect+2x128k:coder+1x64k:reviewer+2x64k'
      - [{'capacity': '256k', 'role': 'architect'}, '128k:coder', 65536]
    Returns (caps, roles) where roles[i] is lowercase role name or '' (unlabeled shared pool).
    """
    if isinstance(spec, str):
        tokens = [p.strip() for chunk in spec.replace("+", ",").split(",") for p in [chunk] if p.strip()]
    else:
        tokens = list(spec)
    caps: list[int] = []
    roles: list[str] = []
    for item in tokens:
        if isinstance(item, dict):
            cnt = int(item.get("count", 1))
            cap = parse_tier_spec(item.get("capacity") or item.get("cap") or item.get("size"))
            role = normalize_role(item.get("role"))
            if cap is None or cnt < 1:
                raise ValueError(f"invalid slot entry: {item!r}")
            caps.extend([cap] * cnt)
            roles.extend([role] * cnt)
            continue
        if isinstance(item, int):
            c = parse_tier_spec(item)
            if c is None:
                raise ValueError(f"slot capacity cannot be 'auto': {spec!r}")
            caps.append(c)
            roles.append("")
            continue
        raw = str(item).strip()
        if not raw:
            continue
        role = ""
        if ":" in raw:
            cap_part, role_part = raw.split(":", 1)
            role = normalize_role(role_part)
        else:
            cap_part = raw
        cnt = 1
        low = cap_part.strip().lower()
        if "x" in low:
            mul_s, sz_s = low.split("x", 1)
            if not mul_s.isdigit():
                raise ValueError(f"invalid slot multiplier in {item!r}")
            cnt = int(mul_s)
            if cnt < 1 or cnt > 16:
                raise ValueError(f"slot count must be 1..16 in {item!r}")
            cap_part = sz_s
        c = parse_tier_spec(cap_part)
        if c is None:
            raise ValueError(f"slot capacity cannot be 'auto': {spec!r}")
        caps.extend([c] * cnt)
        roles.extend([role] * cnt)
    if not caps:
        raise ValueError("slot_caps must be non-empty")
    if len(caps) > 16:
        raise ValueError(f"too many slots ({len(caps)} > max 16)")
    return caps, roles


def normalize_role(val) -> str:
    """Normalize a slot/request role name ('' for shared/none/auto)."""
    if val is None:
        return ""
    s = str(val).strip().lower()
    if s in ("", "none", "auto", "any", "shared", "default", "*"):
        return ""
    for ch in s:
        if not (ch.isalnum() or ch in ("-", "_")):
            raise ValueError(f"invalid role name {val!r}: use letters, digits, '-' or '_'")
    return s


def parse_slot_caps(spec) -> list[int]:
    """Parse slot capacities (ignoring optional :role suffixes)."""
    caps, _ = parse_slot_layout(spec)
    return caps


def format_tier_label(cap: int) -> str:
    if cap >= 1024 and cap % 1024 == 0:
        return f"{cap // 1024}k"
    return str(cap)


def format_slot_layout(caps: list[int], roles: list[str] | None = None) -> str:
    rs = roles or ([""] * len(caps))
    out = []
    for c, r in zip(caps, rs):
        lbl = format_tier_label(c)
        out.append(f"{lbl}:{r}" if r else lbl)
    return ",".join(out)


def estimate_vram_mib(caps: list[int], base_mib: float = 10850.0, kv_mib_per_k: float = 5.271) -> float:
    """Estimate per-card V100 VRAM usage (MiB) for Qwen 4 TP2 (accurate within ~25 MiB).

    Measured on dual V100-SXM2:
      - GDN recurrent + PLE ring: 40.0 MiB/slot/card
      - QSA Q6_K KV cache (11 layers): 5.271 MiB per 1k context tokens/card (674.6 MiB per 128k)
      - Misc runtime / CUDA graph / scratch: ~150 MiB/card
    """
    # Mixed-depth profiles use a different slope. Retain the same per-card guard.
    if not 0 < kv_mib_per_k < float("inf"):
        raise ValueError("KV MiB per 1024 positions must be finite and positive")
    return float(base_mib) + 40.0 * len(caps) + kv_mib_per_k * (sum(caps) / 1024.0) + 150.0


def rewrite_serve_cmd(engine_cmd, num_slots: int, max_cap: int, draft_width: int | None = None):
    """Update '<bin> --serve <model> <ple> <B> <W> <C>' args to match a new slot layout."""
    is_str = isinstance(engine_cmd, str)
    parts = shlex.split(engine_cmd) if is_str else list(engine_cmd)
    if "--serve" in parts:
        idx = parts.index("--serve")
        # Expect: --serve <model> <ple> <B> <W> <C>
        if idx + 5 < len(parts) and parts[idx + 3].isdigit() and parts[idx + 4].isdigit() and parts[idx + 5].isdigit():
            parts[idx + 3] = str(int(num_slots))
            if draft_width is not None:
                parts[idx + 4] = str(int(draft_width))
            parts[idx + 5] = str(int(max_cap))
    return " ".join(shlex.quote(x) for x in parts) if is_str else parts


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
    __slots__ = ("conv", "prompt_ids", "max_new", "stop_ids", "mrope_meta", "target_cap", "role", "steer")

    def __init__(self, conv, prompt_ids, max_new, stop_ids, mrope_meta=None,
                 target_cap: int = 0, role: str = "", steer: float = 0.0):
        self.steer = float(steer or 0.0)
        self.conv = conv
        self.prompt_ids = list(prompt_ids)
        self.max_new = int(max_new)
        self.stop_ids = list(stop_ids)
        self.mrope_meta = mrope_meta
        self.target_cap = int(target_cap)
        self.role = normalize_role(role)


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
                 greedy_only: bool = True, draft_width: int | None = None,
                 cancel_line: bool = True, queue_size: int | None = None,
                 slot_caps: list[int] | str | None = None,
                 slot_roles: list[str] | None = None,
                 extra_env: dict[str, str] | None = None):
        if not engine_cmd:
            raise ValueError("PipeBackend needs engine_cmd")
        self.engine_cmd = engine_cmd
        self._extra_env: dict[str, str] = {str(k): str(v) for k, v in (extra_env or {}).items()}
        self._explicit_slot_caps: list[int] | None = None
        parsed_roles: list[str] | None = None
        if slot_caps is not None:
            parsed_caps, parsed_roles = parse_slot_layout(slot_caps)
            self._explicit_slot_caps = parsed_caps
            batch_size = len(parsed_caps)
            max_positions = max(parsed_caps)
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.slot_caps: list[int] = (
            list(self._explicit_slot_caps) if self._explicit_slot_caps is not None
            else [int(max_positions)] * self.batch_size
        )
        if slot_roles is not None:
            if len(slot_roles) != self.batch_size:
                raise ValueError(f"slot_roles length ({len(slot_roles)}) must match batch_size ({self.batch_size})")
            self.slot_roles: list[str] = [normalize_role(r) for r in slot_roles]
        elif parsed_roles is not None:
            self.slot_roles = list(parsed_roles)
        else:
            self.slot_roles = [""] * self.batch_size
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
        self.greedy_only = bool(greedy_only)
        self.cancel_line = bool(cancel_line)
        if draft_width is not None:
            draft_width = int(draft_width)
            if draft_width < 1:
                raise ValueError("draft_width must be >= 1 (or None for the simple rule)")
        self.draft_width = draft_width
        self._cap = Capacity(self.batch_size + self.queue_size, max(self.slot_caps))

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._convs: dict[str, _Conv] = {}
        self._pending: list[_Req] = []
        self._closed = False

        self._engine_lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self.engine_starts = 0
        self._stdin_lock = threading.Lock()
        self._active_batch: _Batch | None = None   # kept for compatibility
        self._active_slots: dict[int, _Slot] = {}
        self._slot_by_cid: dict[str, _Slot] = {}
        self.cancel_announced = False
        self.join_announced = False
        self.reject_announced = False
        self.vision_announced = False
        self.prefix_announced = False
        self.steer_announced = False          # caps steer: the engine has a steering direction loaded
        self._stdout_started = self._caps_received = False
        self._engine_started_at = 0.0         # time.monotonic() when the running engine was started (for wait_caps)
        self._slot_prefixes: list[tuple[int, ...] | None] = [None] * self.batch_size
        self._slot_prefix_steer: list[float] = [0.0] * self.batch_size   # the share each prefix was read under
        self.prefix_hits = 0
        self.prefix_reused_tokens = 0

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

    def required_positions(self, prompt_len: int, max_new: int) -> int:
        if self.draft_width is not None:
            if max_new >= 2:
                return max(prompt_len, prompt_len + max_new - 2 + self.draft_width)
            return prompt_len
        return prompt_len + max_new

    def _slot_eligible(self, slot_id: int, target_cap: int, role: str) -> bool:
        """Named slots are reserved for their role; unlabeled ('') slots are a shared pool."""
        if self.slot_caps[slot_id] < target_cap:
            return False
        srole = self.slot_roles[slot_id]
        return (srole == "") or (srole == role)

    def _eligible_caps_for_role(self, role: str) -> list[int]:
        return [c for c, sr in zip(self.slot_caps, self.slot_roles) if sr == "" or sr == role]

    def allows_positions(self, prompt_len: int, max_new: int,
                         min_tier: int | None = None, role: str | None = None) -> bool:
        """Admission check; enforces capacity AND named-role slot reservations."""
        norm_role = normalize_role(role)
        elig_caps = self._eligible_caps_for_role(norm_role)
        if not elig_caps:
            return False
        cap = max(elig_caps)
        if prompt_len < 1 or max_new < 1 or prompt_len > cap:
            return False
        need = self.required_positions(prompt_len, max_new)
        if min_tier is not None and min_tier > cap:
            return False
        return max(need, min_tier or 0) <= cap

    def position_error(self, prompt_len: int, max_new: int,
                       min_tier: int | None = None, role: str | None = None) -> str:
        norm_role = normalize_role(role)
        elig_caps = self._eligible_caps_for_role(norm_role)
        if not elig_caps:
            named = sorted({r for r in self.slot_roles if r})
            if not norm_role:
                return f"all slots are reserved for named roles ({', '.join(named)}); specify a role"
            return f"no slot available for role {norm_role!r} (reserved roles: {', '.join(named) or 'none'})"
        cap = max(elig_caps)
        role_note = f" for role {norm_role!r}" if norm_role else ""
        if min_tier is not None and min_tier > cap:
            return f"requested context tier ({min_tier}) exceeds max slot capacity ({cap}){role_note}"
        if self.draft_width is not None:
            if max_new >= 2:
                need = prompt_len + max_new - 2 + self.draft_width
                return (f"prompt ({prompt_len}) + max_tokens ({max_new}) - 2 + draft width "
                        f"({self.draft_width}) = {need} exceeds {cap} positions{role_note} "
                        f"(Qwen4 capacity rule)")
            return f"prompt ({prompt_len}) exceeds {cap} positions{role_note}"
        return f"prompt ({prompt_len}) + max_tokens ({max_new}) exceeds {cap} positions{role_note}"

    def tier_summary(self) -> list[dict]:
        """Live per-tier slot capacities and free counts, sorted largest first."""
        with self._lock:
            used = set(self._active_slots)
            caps = list(self.slot_caps)
        counts: dict[int, list[int]] = {}
        for idx, c in enumerate(caps):
            entry = counts.setdefault(c, [0, 0])
            entry[0] += 1
            if idx not in used:
                entry[1] += 1
        return [
            {"label": format_tier_label(c), "capacity": c, "slots": tot, "free": free}
            for c, (tot, free) in sorted(counts.items(), reverse=True)
        ]

    def slot_summary(self) -> list[dict]:
        """Live per-slot layout with capacity, role reservation, and busy state."""
        with self._lock:
            used = set(self._active_slots)
            caps = list(self.slot_caps)
            roles = list(self.slot_roles)
        return [
            {
                "slot": idx,
                "capacity": c,
                "label": format_tier_label(c),
                "role": r,
                "busy": idx in used,
            }
            for idx, (c, r) in enumerate(zip(caps, roles))
        ]

    def role_summary(self) -> list[dict]:
        """Live per-role slot reservations (plus 'shared' if unlabeled slots exist)."""
        with self._lock:
            used = set(self._active_slots)
            caps = list(self.slot_caps)
            roles = list(self.slot_roles)
        by_role: dict[str, dict] = {}
        order: list[str] = []
        for idx, (c, r) in enumerate(zip(caps, roles)):
            key = r if r else "shared"
            if key not in by_role:
                order.append(key)
                by_role[key] = {"role": key, "reserved": bool(r), "slots": 0, "free": 0,
                                "max_capacity": 0, "capacities": []}
            rec = by_role[key]
            rec["slots"] += 1
            if idx not in used:
                rec["free"] += 1
            if c > rec["max_capacity"]:
                rec["max_capacity"] = c
            rec["capacities"].append(format_tier_label(c))
        return [by_role[k] for k in order]

    @property
    def has_roles(self) -> bool:
        return any(bool(r) for r in self.slot_roles)

    @property
    def layout_spec(self) -> str:
        return format_slot_layout(self.slot_caps, self.slot_roles)

    @property
    def is_tiered(self) -> bool:
        return len(set(self.slot_caps)) > 1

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

    @property
    def vision_enabled(self) -> bool:
        """True when the engine announced the vision capability (caps ... vision)."""
        return bool(self.vision_announced)

    @property
    def steers(self) -> bool:
        """True when the engine announced a loaded steering direction (caps ... steer). Only then does a request line
        end in ` steer SHARE` (SHARE from 0 to 2), as on the Muse engine."""
        return bool(self.steer_announced)

    def ready(self):
        with self._lock:
            return (not self._closed and self._caps_received
                    and self._proc is not None and self._proc.poll() is None)

    def vision_busy(self):
        # Cancellation can return HTTP control before the engine acknowledges it.
        with self._lock:
            return (any(r.mrope_meta for r in self._pending)
                    or any(s.req.mrope_meta for s in self._active_slots.values()))

    def wait_caps(self, timeout: float = 10.0) -> bool:
        """Wait for a starting engine's first line, which says what it can do. /v1/models asks this first: a client that
        lists the models while the engine is still starting would otherwise be told there is no MODEL-steered.
        Returns at once when no engine is running or it has already spoken. The time is counted from the engine's start,
        so an engine that never prints a caps line costs the callers this wait once, not on every call."""
        end = self._engine_started_at + timeout
        while time.monotonic() < end:
            with self._lock:
                p, heard = self._proc, self._stdout_started
            if heard or p is None or p.poll() is not None:
                return heard
            time.sleep(0.05)
        return False

    def fit_max_new(self, prompt_len: int, max_new: int, min_tier: int | None = None, role: str | None = None) -> int:
        """The longest answer up to max_new that still fits the largest slot this request may use; max_new itself if
        nothing would fit (the caller then refuses as before)."""
        elig = self._eligible_caps_for_role(normalize_role(role))
        if not elig or prompt_len < 1 or max_new < 1:
            return max_new
        cap = max(elig)
        if (min_tier is not None and min_tier > cap) or self.required_positions(prompt_len, max_new) <= cap:
            return max_new
        lo, hi = 0, max_new                          # required_positions grows with max_new
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.required_positions(prompt_len, mid) <= cap:
                lo = mid
            else:
                hi = mid
        return lo if lo >= 1 and self.required_positions(prompt_len, lo) <= cap else max_new

    @property
    def prefix_enabled(self) -> bool:
        """True when the engine announced the prefix cache capability (caps ... prefix)."""
        return bool(self.prefix_announced)

    def active(self) -> int:
        with self._lock:
            # Count both client-live conversations and still-draining engine slots.
            return len(set(self._convs) | set(self._slot_by_cid))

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
              max_new: int, stop_ids: list[int], min_tier: int | None = None,
              role: str | None = None) -> _PipeStream:
        if self.greedy_only:
            temp = 0.0 if sampling is None else float(getattr(sampling, "temperature", 0.0))
            if temp > 0.0:
                raise _api_error(
                    400, "invalid_request",
                    f"pipe engines are greedy only: temperature must be 0 or absent (got {temp:g})")
        if not isinstance(prompt_ids, (list, tuple)) or len(prompt_ids) < 1:
            raise _api_error(400, "invalid_request", "pipe backend needs a non-empty prompt")
        if isinstance(max_new, bool) or not isinstance(max_new, int) or max_new < 1:
            raise _api_error(400, "invalid_request", "max_tokens must be a positive integer")
        try:
            norm_role = normalize_role(role)
        except ValueError as e:
            raise _api_error(400, "invalid_request", str(e))
        with self._lock:
            if self._closed:
                raise _api_error(503, "unavailable", "engine is closed")
            if conversation_id in self._convs:
                raise ValueError(f"conversation {conversation_id} already live")
            if len(set(self._convs) | set(self._slot_by_cid)) >= self._cap.max_conversations:
                raise CapacityExceeded(
                    f"too many conversations ({self.batch_size} engine slots + "
                    f"{self.queue_size} waiting)")
            if not self.allows_positions(len(prompt_ids), max_new, min_tier=min_tier, role=norm_role):
                raise CapacityExceeded(self.position_error(len(prompt_ids), max_new, min_tier=min_tier, role=norm_role))
            target_cap = max(self.required_positions(len(prompt_ids), max_new), min_tier or 0)
            conv = _Conv(conversation_id, len(prompt_ids))
            self._convs[conversation_id] = conv
            mrope_meta = getattr(prompt_ids, "mrope_meta", None)
            self._pending.append(_Req(conv, prompt_ids, max_new, stop_ids,
                                      mrope_meta=mrope_meta, target_cap=target_cap,
                                      role=norm_role,
                                      steer=float(getattr(sampling, "steer", 0.0) or 0.0) if self.steers else 0.0))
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

    def shutdown(self, *, require_idle=False) -> None:
        with self._cond:
            if require_idle and self._convs:
                raise _api_error(409, "conflict", "engine still has active chats")
            self._closed = True
            pending, self._pending = self._pending, []
            self._cond.notify_all()
        self._fail_batch(pending, (503, "unavailable", "engine is closed"))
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
        self._fail_active_slots((503, "unavailable", "engine shut down"))
        self._thread.join(timeout=2.0)
        # Dynamic layout changes must not pin every retired KV prefix until exit.
        atexit.unregister(self._atexit_kill)

    # ---- engine process ---------------------------------------------------
    def _start_cmd_list(self) -> list[str]:
        if isinstance(self.engine_cmd, (list, tuple)):
            return [str(x) for x in self.engine_cmd]
        return shlex.split(str(self.engine_cmd))

    def _ensure_engine(self) -> subprocess.Popen:
        with self._engine_lock:
            if self._closed:
                raise RuntimeError("engine is closed")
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
            env = None
            if self._explicit_slot_caps is not None or self._extra_env:
                env = dict(os.environ)
                env.update(self._extra_env)
                if self._explicit_slot_caps is not None:
                    env["VF_SLOT_CAPS"] = ",".join(str(c) for c in self._explicit_slot_caps)
            self._engine_started_at = time.monotonic()
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=None, text=True, bufsize=1, env=env)
            self._proc = p
            self.engine_starts += 1
            with self._lock:
                self.cancel_announced = False
                self.join_announced = False
                self.reject_announced = False
                self.vision_announced = False
                self.prefix_announced = False
                self.steer_announced = False
                self._stdout_started = self._caps_received = False
                self._slot_prefixes = [None] * self.batch_size
                self._slot_prefix_steer = [0.0] * self.batch_size
            print(f"[pipe] engine started pid {p.pid}: {cmd[0]}", file=sys.stderr, flush=True)
            threading.Thread(target=self._read_engine, args=(p,), daemon=True,
                             name="pipe-reader").start()
            return p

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
        elif reason in ("prompt_length", "prompt_ids", "token_id",
                        "max_tokens", "trailing_field", "bad_steer", "mrope_bounds"):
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
                    # If idle, leave self._proc in place so _ensure_engine detects
                    # the exit on the next request and restarts it.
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
                            self._caps_received = True
                            caps = set(f[1:])
                            self.cancel_announced = "cancel" in caps
                            self.join_announced = "join" in caps
                            self.reject_announced = "reject" in caps
                            self.vision_announced = "vision" in caps
                            self.prefix_announced = "prefix" in caps
                            self.steer_announced = "steer" in caps
                            for tok in f[1:]:
                                if tok.startswith("slots="):
                                    try:
                                        announced_caps = parse_slot_caps(tok[6:])
                                        if len(announced_caps) == self.batch_size:
                                            self.slot_caps = announced_caps
                                            self._cap = Capacity(self.batch_size + self.queue_size,
                                                                 max(self.slot_caps))
                                    except ValueError:
                                        pass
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
                        if self.prefix_announced and 0 <= slot_id < len(self._slot_prefixes):
                            if st.started_streaming and not st.req.mrope_meta:
                                # Match chunk-aligned checkpoint length when prompt >= chunk (256),
                                # while keeping exact match for tiny unit-test prompts (< 256).
                                pids = st.req.prompt_ids
                                chunk = int(self._extra_env.get("VF_BATCH", "256") or 256)
                                keep = (len(pids) // chunk) * chunk if len(pids) >= chunk else len(pids)
                                self._slot_prefixes[slot_id] = tuple(pids[:keep])
                                self._slot_prefix_steer[slot_id] = st.req.steer
                            else:
                                self._slot_prefixes[slot_id] = None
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

    def _prefix_match_len_locked(self, slot_id: int, req: _Req) -> int:
        if not self.prefix_announced or req.mrope_meta:
            return 0
        saved = self._slot_prefixes[slot_id] if 0 <= slot_id < len(self._slot_prefixes) else None
        if not saved or len(req.prompt_ids) < len(saved):
            return 0
        if self._slot_prefix_steer[slot_id] != req.steer:   # the engine reads the text again under another share
            return 0
        # Fast exact prefix check against the slot's last checkpointed prompt
        n = len(saved)
        pids = req.prompt_ids
        for i in range(n):
            if pids[i] != saved[i]:
                return 0
        return n

    # ---- batch coordinator (best-fit tiered slot selector + prefix affinity) -
    def _best_fit_match_locked(self, free_slots: list[int], reqs: list[_Req]) -> list[tuple[_Req, int]]:
        """Assign requests to free slots using prefix-affinity + role-aware best-fit.

        When the engine supports prefix caching (`caps ... prefix`), a returning
        conversation whose prompt extends a free eligible slot's warm checkpoint
        is routed straight back to that warm slot (skipping redundant prefill).
        Otherwise, picks the smallest fitting free slot, preferring cold slots
        over evicting another agent's warm cache within the same tier.
        """
        if not free_slots or not reqs:
            return []
        avail = sorted(free_slots, key=lambda s: (self.slot_caps[s], s))
        has_any_roles = self.has_roles or any(r.role for r in reqs)
        has_any_warm = self.prefix_announced and any(self._slot_prefixes[s] is not None for s in avail)
        if not has_any_roles and not has_any_warm and len(set(self.slot_caps[s] for s in avail)) <= 1:
            # Uniform unlabeled cold free slots: exact FIFO order (preserves legacy tests)
            cap = self.slot_caps[avail[0]]
            out: list[tuple[_Req, int]] = []
            for req in reqs:
                if not avail:
                    break
                if req.target_cap <= cap:
                    out.append((req, avail.pop(0)))
            return out
        # Priority: warm prefix hits (longest match first), then named roles, then largest demand.
        def _best_match_for(req: _Req) -> int:
            best = 0
            for s in avail:
                if self._slot_eligible(s, req.target_cap, req.role):
                    m = self._prefix_match_len_locked(s, req)
                    if m > best:
                        best = m
            return best

        indexed = sorted(
            enumerate(reqs),
            key=lambda pair: (-_best_match_for(pair[1]), 0 if pair[1].role else 1, -pair[1].target_cap, pair[0]),
        )
        chosen: list[tuple[int, _Req, int]] = []
        for orig_idx, req in indexed:
            pick_idx = None
            # Pass 0: warm prefix hit on any eligible slot (prefer longest match, then exact role, then smallest cap)
            if self.prefix_announced and not req.mrope_meta:
                best_key = None
                for i, s in enumerate(avail):
                    if not self._slot_eligible(s, req.target_cap, req.role):
                        continue
                    mlen = self._prefix_match_len_locked(s, req)
                    if mlen > 0:
                        role_prio = 0 if (req.role and self.slot_roles[s] == req.role) else 1
                        key = (-mlen, role_prio, self.slot_caps[s], s)
                        if best_key is None or key < best_key:
                            best_key = key
                            pick_idx = i
            # Pass 1 (if request has a named role): prefer exact matching reserved slot (cold before warm within same cap)
            if pick_idx is None and req.role:
                best_key = None
                for i, s in enumerate(avail):
                    if self.slot_roles[s] == req.role and self.slot_caps[s] >= req.target_cap:
                        warm = 1 if (self.prefix_announced and self._slot_prefixes[s] is not None) else 0
                        key = (self.slot_caps[s], warm, s)
                        if best_key is None or key < best_key:
                            best_key = key
                            pick_idx = i
            # Pass 2: fall back to smallest fitting unlabeled shared-pool slot (cold before warm within same cap)
            if pick_idx is None:
                best_key = None
                for i, s in enumerate(avail):
                    if self.slot_roles[s] == "" and self.slot_caps[s] >= req.target_cap:
                        warm = 1 if (self.prefix_announced and self._slot_prefixes[s] is not None) else 0
                        key = (self.slot_caps[s], warm, s)
                        if best_key is None or key < best_key:
                            best_key = key
                            pick_idx = i
            if pick_idx is not None:
                chosen.append((orig_idx, req, avail.pop(pick_idx)))
        chosen.sort(key=lambda t: t[0])
        return [(req, s) for _, req, s in chosen]

    def _coordinator(self) -> None:
        while True:
            batch: list[_Req] | None = None
            with self._cond:
                while True:
                    if self._closed and not self._pending:
                        return
                    used = set(self._active_slots)
                    free_slots = [s for s in range(self.batch_size) if s not in used]
                    join = self.join_announced
                    live_pending = [r for r in self._pending if not r.conv.cancelled]
                    if len(live_pending) != len(self._pending):
                        self._pending = live_pending
                    any_fits = any(
                        self._slot_eligible(s, r.target_cap, r.role)
                        for r in self._pending for s in free_slots
                    )
                    can_submit = (any_fits and bool(free_slots)
                                  and (join or not self._active_slots))
                    if can_submit:
                        limit = min(len(free_slots), self.batch_size)
                        deadline = time.monotonic() + self.batch_window
                        while len(self._pending) < limit and not self._closed:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                break
                            self._cond.wait(remaining)
                        used = set(self._active_slots)
                        free_slots = [s for s in range(self.batch_size) if s not in used]
                        self._pending = [r for r in self._pending if not r.conv.cancelled]
                        matched = self._best_fit_match_locked(free_slots, self._pending)
                        if matched:
                            matched_ids = {id(req) for req, _ in matched}
                            self._pending = [r for r in self._pending if id(r) not in matched_ids]
                            batch = [req for req, _ in matched]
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
        try:
            try:
                proc = self._ensure_engine()
            except Exception as e:
                raise _api_error(502, "api_error", f"pipe engine failed to start: {e}")

            with self._cond:
                if self._closed:
                    raise _api_error(503, "unavailable", "engine is closed")
                reqs = [r for r in reqs if not r.conv.cancelled and self._convs.get(r.conv.cid) is r.conv]
                used = set(self._active_slots)
                free_slots = [s for s in range(self.batch_size) if s not in used]
                matched = self._best_fit_match_locked(free_slots, reqs)
                matched_ids = {id(req) for req, _ in matched}
                leftovers = [r for r in reqs if id(r) not in matched_ids]
                if leftovers:
                    self._pending[0:0] = leftovers
                if not matched:
                    return
                reqs = [req for req, _ in matched]
                lines = []
                for req, slot_id in matched:
                    mlen = self._prefix_match_len_locked(slot_id, req)
                    if mlen > 0:
                        self.prefix_hits += 1
                        self.prefix_reused_tokens += mlen
                    st = _Slot(slot_id, req)
                    st.proc = proc
                    self._active_slots[slot_id] = st
                    self._slot_by_cid[req.conv.cid] = st
                    slots.append(st)
                    if req.mrope_meta:
                        lines.append(f"{slot_id} {req.mrope_meta}\n")
                    lines.append(f"{slot_id} {len(req.prompt_ids)} "
                                 + " ".join(str(x) for x in req.prompt_ids)
                                 + f" {req.max_new}"
                                 + (f" steer {req.steer:.6g}" if req.steer else "") + "\n")
            payload = "".join(lines) + "\n"
            try:
                with self._stdin_lock:
                    proc.stdin.write(payload)
                    proc.stdin.flush()
            except Exception as e:
                self._kill_proc(proc)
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
            if err[0] == 502:
                # make sure a broken engine cannot corrupt the next batch
                self._kill_proc()
            if slots:
                self._fail_slots(slots, err)
            self._fail_batch(reqs, err)
            print(f"[pipe] batch FAILED: {err[2]}", file=sys.stderr, flush=True)

# SPDX-License-Identifier: AGPL-3.0-only
"""Admission for native elastic KV and legacy fixed-capacity CUDA slots.

Only operator-defined layouts of the same model participate. A lease spans
the entire HTTP response, including the gap before backend.start(). A layout
change drains the previous group in FIFO order and never forces a switch.
"""
from collections import deque
from dataclasses import dataclass
import threading

from backend_pipe import parse_slot_layout


@dataclass(frozen=True)
class Layout:
    profile: str
    caps: tuple[int, ...]
    override: bool

    def fits(self, demands):
        return len(demands) <= len(self.caps) and all(
            n <= cap for n, cap in zip(sorted(demands, reverse=True), self.caps))


class AgentPool:
    def __init__(self, manager, specs, error):
        self.error = error
        self.manager = manager
        self.layouts = []
        self.steers = None
        self.condition = threading.Condition()
        self.waiting = deque()
        self.running = {}
        self._switching = False
        first = manager._profiles[manager.active_id]
        self.shared = int(first.get("kv_pool_tokens", 0))
        self.block = 8192
        self.guard = max(0, (first.get("draft_width") or 0) - 2)
        for spec in specs:
            key = spec["profile"]
            cfg = manager._profiles[key]
            if any(first.get(k) != cfg.get(k) for k in ("chat", "model_id", "max_tokens", "draft_width")):
                raise ValueError("Cache layouts must use the same model, adapter and decoding limits")
            raw = spec.get("slots", cfg.get("slot_caps"))
            if raw:
                caps, roles = parse_slot_layout(raw)
                if any(roles):
                    raise ValueError("Adaptive slots must be shared")
                manager._check_vram(cfg, caps, force=False)
            else:
                caps = [int(cfg["max_positions"])] * int(cfg["batch_size"])
            if not caps or min(caps) <= self.guard or len(caps) > 16:
                raise ValueError("Invalid cache layout")
            self.layouts.append(Layout(key, tuple(sorted(caps, reverse=True)), bool(raw)))
        self.window = max(l.caps[0] for l in self.layouts)
        self.lanes = max(len(l.caps) for l in self.layouts)

        if self.shared and (len(self.layouts) != 1 or len(set(self.layouts[0].caps)) != 1
                or self.layouts[0].override or self.shared % self.block or not 0 < self.shared <= self.window):
            raise ValueError("Native KV needs uniform virtual lanes and a valid shared budget")

    def cost(self, need):
        return min(self.window, ((need + 64 + self.block - 1) // self.block) * self.block)

    def fits(self, demands):
        if self.shared:
            return len(demands) <= self.lanes and sum(map(self.cost, demands)) <= self.shared
        return self.current.fits(demands)

    def metadata(self):
        return dict(context_length=self.window, max_model_len=self.window,
                    max_context_per_request=True, elastic_cache=True,
                    cache_layouts=[l.caps for l in self.layouts], cache_guard=self.guard,
                    **({"cache_pool_tokens": self.shared, "cache_block_tokens": self.block,
                        "cache_block_guard": 64} if self.shared else {}))

    def plan(self, body, prompt, reply, tier=None):
        # Ceilings do not allocate KV. Size from the tokenizer's exact count,
        # the requested answer and any speculative decoding scratch positions.
        hard = body.get("max_context")
        if hard is None or hard == "auto":
            hard = self.window
        soft = body.get("shared_context", hard)
        peers = body.get("cache_peers", [])
        if (type(hard) is not int or hard < 1 or type(soft) is not int or soft < 1
                or not isinstance(peers, list) or len(peers) > 15
                or any(type(n) is not int or not 0 < n <= self.window for n in peers)):
            raise self.error(400, "invalid_request", "Invalid agent cache limits")
        room = min(hard, self.window) - prompt
        if room < 1 or (tier or 0) > self.window:
            raise self.error(400, "exceed_context_size_error",
                             f"prompt ({prompt}) exceeds available context ({min(hard, self.window)})")
        # A shared target is temporary. Preserve an overfull history and run
        # it separately instead of rejecting the chat or cutting off a tool call.
        if prompt + min(4096, reply) <= soft:
            room = min(room, soft - prompt)
        reply = min(reply, room, max(1, self.window - prompt - self.guard))
        need = max(tier or 0, prompt + reply + (self.guard if reply > 1 else 0))
        demands = [need, *(n + self.guard for n in peers)]
        target = next((l for l in self.layouts if l.fits(demands)), None)
        if target is None:
            target = next(l for l in self.layouts if l.fits([need]))
        return target, need, reply

    def acquire(self, srv, body, prompt, reply, tier):
        target, need, reply = self.plan(body, prompt, reply, tier)
        ticket = object()
        with self.condition:
            if getattr(srv, "agent_pool", self) is not self:
                raise self.error(409, "conflict", "Engine changed while tokenizing. Retry.")
            if len(self.waiting) >= 4 * self.lanes:
                raise self.error(429, "rate_limit_exceeded", "Agent queue full", {"Retry-After": "1"})
            self.waiting.append(ticket)
            try:
                while True:
                    if not self._switching and self.waiting[0] is ticket:
                        if getattr(srv, "agent_pool", self) is not self:
                            raise self.error(409, "conflict", "Engine changed while waiting. Retry.")
                        active_now = srv.backend.active() if hasattr(srv.backend, "active") else 0
                        if not self.running:
                            if active_now == 0:
                                if self.shared:
                                    if (self.manager.active_id != target.profile or
                                            tuple(srv.backend.slot_caps) != target.caps):
                                        raise self.error(409, "conflict", "Native KV configuration changed")
                                    self.current = target
                                    break
                                elif (self.manager.active_id != target.profile or
                                      tuple(srv.backend.slot_caps) != target.caps):
                                    self._switching = True
                                    self.condition.release()
                                    try:
                                        self.manager.switch(srv, target.profile,
                                                            slot_caps=list(target.caps) if target.override else None)
                                    finally:
                                        self.condition.acquire()
                                        self._switching = False
                                        self.condition.notify_all()
                                self.current = target
                                break
                        elif active_now <= len(self.running) and self.fits([*self.running.values(), need]):
                            break
                    self.condition.wait(timeout=0.05)
                self.running[ticket] = need
                return ticket, srv.backend, reply
            finally:
                if ticket in self.waiting:
                    self.waiting.remove(ticket)
                self.condition.notify_all()

    def release(self, ticket):
        with self.condition:
            self.running.pop(ticket, None)
            self.condition.notify_all()

    def manual_switch(self, srv, profile, slots, width):
        with self.condition:
            if self._switching or self.running or self.waiting:
                raise self.error(409, "conflict", "Wait for all active and queued agents to finish")
            if self.shared and profile == self.manager.active_id and (slots or width):
                raise self.error(400, "invalid_request", "This engine sizes KV automatically. Use /cache.")
            result = self.manager.switch(srv, profile, slot_caps=slots, draft_width=width)
            if result["switched"] and (slots or width or profile not in {l.profile for l in self.layouts}):
                # An explicit, custom layout belongs to the operator.
                srv.agent_pool = None
            return result

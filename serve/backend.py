# SPDX-License-Identifier: AGPL-3.0-only
"""backend.py — the ONE interface from the serving layer to an engine.

A backend turns (conversation id, prompt token ids, sampling, max_new, stop ids)
into an iterator of generated token ids, and answers capacity questions. The
serving layer (server.py, chat.py) knows nothing about engines beyond this file.

Thread model: start() may be called from many threads; the returned iterator is
pulled from exactly one thread (the request's). cancel() may be called from
another thread while the iterator is live.

MockBackend replays a fixed id sequence per conversation at a set rate, so the
whole serving layer is testable without a GPU.
"""
from __future__ import annotations

import threading
import time
import zlib
from dataclasses import dataclass


@dataclass(frozen=True)
class Capacity:
    max_conversations: int   # live conversations the engine can hold at once
    max_positions: int       # prompt + generated tokens per conversation


@dataclass
class Sampling:
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = None
    steer: float = 0.0       # share of the engine's steering direction to take out (0: none); only for an engine that announces caps steer

    @staticmethod
    def from_request(d: dict | None) -> "Sampling":
        d = d or {}
        raw_t = d.get("temperature")
        raw_p = d.get("top_p")
        if isinstance(raw_t, bool) or isinstance(raw_p, bool):
            raise ValueError("temperature and top_p must be numbers")
        try:
            temp = 0.0 if raw_t is None else float(raw_t)
            top_p = 1.0 if raw_p is None else float(raw_p)
        except (TypeError, ValueError) as e:
            raise ValueError("temperature and top_p must be numbers") from e
        return Sampling(
            temperature=temp,
            top_p=top_p,
            seed=d.get("seed"),
        )


class Cancelled(Exception):
    """Raised into the iterator's thread when the client goes away."""


class CapacityExceeded(Exception):
    """start() refused: too many conversations or too many positions."""


class Backend:
    """Interface. Subclasses implement _generate."""

    def start(self, conversation_id: str, prompt_ids: list[int], sampling: Sampling,
              max_new: int, stop_ids: list[int]) -> "IdStream":
        """Begin generation; return an iterator of generated ids (stops excluded).

        Raises CapacityExceeded when the load cannot be admitted. The iterator
        yields ids one at a time; a stop id ends the stream without being
        yielded; max_new caps the count; cancel() ends it early.

        When a stop id ends the stream, the backend records which id fired;
        the caller reads it from the stream's `stopped_by` property (None when
        the stream did not end on a stop id, or the backend cannot report it).
        A backend whose engine reports an end reason exposes it as the
        stream's `end_reason` ('stop'/'length'/'cancel', None when unknown):
        the server reports length/max_tokens when the engine says length,
        even below max_tokens (the engine ran out of positions).
        """
        raise NotImplementedError

    def cancel(self, conversation_id: str) -> None:
        """Stop a live conversation. Idempotent; unknown ids are ignored."""
        raise NotImplementedError

    def capacity(self) -> Capacity:
        raise NotImplementedError

    def active(self) -> int:
        """Live conversations right now."""
        raise NotImplementedError

class _Conv:
    def __init__(self):
        self.lock = threading.Lock()
        self.event = threading.Condition(self.lock)
        self.queue: list[int] = []
        self.cancelled = False
        self.finished = False
        self.prompt_len = 0
        self.generated = 0
        self.stopped_by = None   # stop id that ended the stream, if any


class IdStream:
    """Iterator over generated ids; close() releases backend bookkeeping."""

    def __init__(self, backend, conv: _Conv, conversation_id: str):
        self._backend = backend
        self._conv = conv
        self._cid = conversation_id
        self._pos = 0

    def __iter__(self):
        return self

    def __next__(self) -> int:
        conv = self._conv
        with conv.event:
            while True:
                if self._pos < len(conv.queue):
                    tid = conv.queue[self._pos]
                    self._pos += 1
                    conv.generated += 1
                    return tid
                if conv.finished:
                    raise StopIteration
                if conv.cancelled:
                    raise Cancelled
                conv.event.wait(0.1)

    def close(self) -> None:
        self._backend._forget(self._cid)

    @property
    def stopped_by(self) -> int | None:
        """The stop id that ended the stream, if the backend recorded one."""
        return getattr(self._conv, "stopped_by", None)


class MockBackend(Backend):
    """Replays fixed sequences at a rate, for tests without a GPU.

    sequences: {conversation pattern -> ids}; a conversation id picks a sequence
    by exact match, else by hashing to one of them. rate = tokens per second.
    """

    def __init__(self, sequences: dict[str, list[int]] | list[list[int]],
                 rate: float = 50.0, max_conversations: int = 8,
                 max_positions: int = 131072, clock=time.monotonic):
        if isinstance(sequences, dict):
            self._by_name = dict(sequences)
        else:
            self._by_name = {str(i): s for i, s in enumerate(sequences)}
        if not self._by_name:
            raise ValueError("MockBackend needs at least one sequence")
        self._names = sorted(self._by_name)
        self.rate = float(rate)
        self._cap = Capacity(max_conversations, max_positions)
        self._convs: dict[str, _Conv] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._lock = threading.Lock()
        self._clock = clock

    def capacity(self) -> Capacity:
        return self._cap

    def active(self) -> int:
        with self._lock:
            return len(self._convs)

    def _forget(self, cid: str) -> None:
        with self._lock:
            self._convs.pop(cid, None)
            self._threads.pop(cid, None)

    def _sequence(self, cid: str) -> list[int]:
        if cid in self._by_name:
            return self._by_name[cid]
        return self._by_name[self._names[zlib.crc32(cid.encode()) % len(self._names)]]

    def start(self, conversation_id: str, prompt_ids: list[int], sampling: Sampling,
              max_new: int, stop_ids: list[int]) -> IdStream:
        with self._lock:
            if conversation_id in self._convs:
                raise ValueError(f"conversation {conversation_id} already live")
            if len(self._convs) >= self._cap.max_conversations:
                raise CapacityExceeded("too many conversations")
            if len(prompt_ids) + max_new > self._cap.max_positions:
                raise CapacityExceeded("prompt + max_new exceeds max positions")
            conv = _Conv()
            conv.prompt_len = len(prompt_ids)
            self._convs[conversation_id] = conv
            seq = self._sequence(conversation_id)
        t = threading.Thread(target=self._replay, args=(conv, conversation_id, seq,
                                                        sampling, max_new, set(stop_ids)),
                             daemon=True, name=f"mock-{conversation_id}")
        self._threads[conversation_id] = t
        t.start()
        return IdStream(self, conv, conversation_id)

    def _replay(self, conv: _Conv, cid: str, seq: list[int], sampling: Sampling,
                max_new: int, stop_set: set[int]) -> None:
        next_at = self._clock()
        produced = 0
        for tid in seq:
            if tid in stop_set:
                with conv.event:
                    conv.stopped_by = tid
                break
            if produced >= max_new:
                break
            wait = next_at - self._clock()
            if wait > 0:
                time.sleep(wait)
            next_at += 1.0 / self.rate
            with conv.event:
                if conv.cancelled:
                    conv.finished = True
                    conv.event.notify_all()
                    return
                conv.queue.append(tid)
                conv.event.notify_all()
            produced += 1
        with conv.event:
            conv.finished = True
            conv.event.notify_all()

    def cancel(self, conversation_id: str) -> None:
        with self._lock:
            conv = self._convs.get(conversation_id)
        if conv is None:
            return
        with conv.event:
            conv.cancelled = True
            conv.event.notify_all()


def serve_default(sequences=None, **kw) -> MockBackend:
    """MockBackend with a friendly default sequence for smoke tests."""
    if sequences is None:
        sequences = {"default": [1, 2, 3, 4, 5]}
    return MockBackend(sequences, **kw)
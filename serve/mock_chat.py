# SPDX-License-Identifier: AGPL-3.0-only
"""mock_chat.py — stub chat adapter for server tests: no model, no tokenizer.

Implements the adapter protocol documented in server.py so the whole HTTP/SSE
layer can be exercised against MockBackend. Token id t decodes to the letter
chr(97 + t % 26); stop strings map to a stable id in 1..26 (the mock engine's
sequence cycles through exactly those ids, so a stop string is reachable).
"""
from __future__ import annotations

import copy
import zlib


class MockChat:
    model_id = "voltaflow-mock"
    stop_ids = ()  # mock engine emits no eos

    def __init__(self):
        self.saw_tool = False

    def new_parser(self):
        """Per-request parser (stateless adapter, but keep the protocol)."""
        p = copy.copy(self)
        p.saw_tool = False
        return p

    def stop_to_ids(self, stop):
        return [zlib.crc32(s.encode()) % 26 + 1 for s in stop]

    def encode(self, messages, tools=None):
        if not isinstance(messages, list):
            raise ValueError("messages must be an array")
        ids = []
        for m in messages:
            if not isinstance(m, dict) or "role" not in m:
                raise ValueError("every message needs a role")
            content = m.get("content") or ""
            if not isinstance(content, str):
                raise ValueError("message content must be a string")
            ids.append(zlib.crc32((m["role"] + ":" + content).encode()) % 100000 + 1)
        return ids or [1]

    def feed(self, tid):
        return {"content": chr(97 + tid % 26)}

    def final(self, ids):
        return {"content": "".join(chr(97 + t % 26) for t in ids)}


ADAPTER = MockChat()
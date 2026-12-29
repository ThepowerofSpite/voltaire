#!/usr/bin/env python3 -I
# SPDX-License-Identifier: AGPL-3.0-only
"""chat_qwen4.py — Qwen4 chat adapter for server.py.

Authority: the official Qwen4 chat encoding protocol shipped with the pinned
revision (Qwen/Qwen4-35B-A3B @ c93e56b88723044caa5fb44d752795e41f7a0cc8, in
assets/qwen4/). encoding_qwen4.py is pure stdlib and takes a small
TokenizerProtocol; this module supplies it exactly the way the official
Qwen4Tokenizer does (tiktoken.model BPE + pretokenize_regex + 276 special
slots), so no transformers/tiktoken-round-trip differences creep in.

Streaming: generated ids are classified by the protocol's control token ids
(<think>, </think>, <tool_call>, </tool_call>, <|im_end|>), matching
parse_assistant_response_ids; tool-call bodies are parsed with the same
<function=...>/<parameter=...> markup and JSON argument decoding.
"""
from __future__ import annotations

import codecs
import copy
import json
import os
import secrets
import string
import sys
from pathlib import Path

import tiktoken
from tiktoken.load import load_tiktoken_bpe

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets" / "qwen4"
sys.path.insert(0, str(ASSETS))

from encoding_qwen4 import (  # noqa: E402  (official, stdlib-only)
    IM_END, THINK_C, THINK_O, TOOL_CALL_C, TOOL_CALL_O,
    Qwen4ChatEncoder, _PARAMETER_RE, _TOOLCALL_RE, parse_assistant_response_ids,
)

NUM_RESERVED_SPECIAL = 276          # official Qwen4Tokenizer
EXPECTED_VOCAB = 248320
IMAGE_TOKEN_ID = 248056


class VisionTokenList(list):
    """list[int] carrying optional Qwen4 3D mRoPE metadata for PipeBackend."""

    def __init__(self, ids, mrope_meta: str | None = None):
        super().__init__(ids)
        self.mrope_meta = mrope_meta


def _extract_images(messages) -> list[str]:
    """Collect image sources from OpenAI-style multimodal content blocks in order."""
    sources: list[str] = []
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "image_url":
                iu = block.get("image_url")
                url = iu.get("url") if isinstance(iu, dict) else iu
                if not isinstance(url, str) or not url:
                    raise ValueError("image_url block requires a non-empty url")
                sources.append(url)
            elif btype == "image":
                url = block.get("url") or block.get("image")
                if not isinstance(url, str) or not url:
                    raise ValueError("image block requires inline image data")
                sources.append(url)
    if len(sources) > 64:
        raise ValueError("at most 64 images per request")
    for src in sources:
        if not src.startswith(tuple(f"data:image/{kind};base64," for kind in ("png", "jpeg", "webp", "gif"))):
            raise ValueError("images require inline base64 PNG, JPEG, WebP or GIF data")
    return sources


def _compute_mrope_delta(total_len: int, spans: list[tuple[int, int, int]]) -> int:
    """Exact Qwen4 rope_delta = max(position_ids_3d) + 1 - total_len."""
    if total_len <= 0:
        return 0
    cursor = 0
    pos = 0
    max_pos = 0
    for start, h_m, w_m in sorted(spans):
        if start > pos:
            max_pos = max(max_pos, cursor + (start - pos) - 1)
            cursor += start - pos
        max_pos = max(max_pos, cursor + max(h_m - 1, w_m - 1, 0))
        cursor += max(h_m, w_m)
        pos = start + h_m * w_m
    if total_len > pos:
        max_pos = max(max_pos, cursor + (total_len - pos) - 1)
    return max_pos + 1 - total_len

_ID_ALPHABET = string.ascii_lowercase + string.digits


def _new_call_id() -> str:
    """Random 9-alphanumeric tool-call id, unique per call (audit 3): the Qwen4
    protocol carries no ids in the stream, so clients keying tool results by id
    previously saw none (or, in Mistral, reused call_0/call_1 every turn)."""
    return "".join(secrets.choice(_ID_ALPHABET) for _ in range(9))


class Qwen4TokenizerLite:
    """TokenizerProtocol over tiktoken, built like the official Qwen4Tokenizer."""

    def __init__(self, assets: Path = ASSETS):
        cfg = json.loads((assets / "tokenizer_config.json").read_text())
        ranks = load_tiktoken_bpe(str(assets / "tiktoken.model"))
        known = {}
        for tid, tok in (cfg.get("added_tokens_decoder") or {}).items():
            content = tok.get("content") if isinstance(tok, dict) else str(tok)
            known[int(tid)] = content
        first = len(ranks)
        specials = {known.get(i, f"<|reserved_token_{i}|>"): i
                    for i in range(first, first + NUM_RESERVED_SPECIAL)}
        self.model = tiktoken.Encoding(
            name="tiktoken.model",
            pat_str=cfg["pretokenize_regex"],
            mergeable_ranks=ranks,
            special_tokens=specials,
        )
        if self.model.n_vocab != EXPECTED_VOCAB:
            raise ValueError(f"unexpected Qwen4 vocabulary size: {self.model.n_vocab}")
        self.eos_id = specials.get("<|im_end|>")
        self.pad_id = specials.get("<|endoftext|>")
        # control ids, computed the official way (each tag must be one token)
        self.controls = {}
        for tag in (THINK_O, THINK_C, TOOL_CALL_O, TOOL_CALL_C, IM_END):
            enc = self.tokenize_segment(tag, allow_special=True)
            if len(enc) != 1:
                raise ValueError(f"{tag!r} must encode to one control token id")
            self.controls[tag] = enc[0]
        if len(set(self.controls.values())) != len(self.controls):
            raise ValueError("protocol control token ids must be distinct")

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        if allow_special:
            return self.model.encode(text, allowed_special="all")
        return self.model.encode(text, disallowed_special=())

    def decode(self, token_ids, **kwargs) -> str:
        if kwargs:
            raise TypeError("decode kwargs unsupported")
        values = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        return self.model.decode(values)


class Qwen4Chat:
    """server.py adapter: official encoder in, OpenAI deltas out."""

    model_id = "Qwen4-35B-A3B"

    def __init__(self, assets: Path = ASSETS, vision_client=None):
        self.tok = Qwen4TokenizerLite(assets)
        self.enc = Qwen4ChatEncoder(self.tok)
        self.vision_client = vision_client
        if self.vision_client is None:
            vcmd = os.environ.get("VF_VISION_WORKER_CMD", "").strip()
            if vcmd:
                from qwen4_vision_worker import VisionWorkerClient
                self.vision_client = VisionWorkerClient(vcmd)
        self.saw_tool = False
        # streaming state (per request; see new_parser)
        self._in_think = False
        self._in_tool = False
        self._tool_buf = ""
        self._tool_count = 0
        # incremental UTF-8 decoders: a character split across tokens must
        # decode from the bytes of both tokens, not per-token alone
        self._dec = codecs.getincrementaldecoder("utf-8")("replace")
        self._reason_dec = codecs.getincrementaldecoder("utf-8")("replace")
        self._tool_dec = codecs.getincrementaldecoder("utf-8")("replace")

    @property
    def effort_values(self):
        """Effort levels encode() accepts (server maps client values to these)."""
        return list(Qwen4ChatEncoder.SUPPORTED_REASONING_EFFORTS)

    def new_parser(self):
        """Per-request parser: a copy with fresh stream state, sharing the
        immutable tokenizer. Concurrent requests must not share state."""
        p = copy.copy(self)
        p._prefilled_think = False
        p.saw_tool = False
        p._in_think = False
        p._in_tool = False
        p._tool_buf = ""
        p._tool_count = 0
        p._dec = codecs.getincrementaldecoder("utf-8")("replace")
        p._reason_dec = codecs.getincrementaldecoder("utf-8")("replace")
        p._tool_dec = codecs.getincrementaldecoder("utf-8")("replace")
        return p

    def parser_for_prompt(self, prompt_ids):
        """The template already supplied the opening think tag unless thinking is off."""
        p = self.new_parser()
        p._prefilled_think = p._in_think = bool(prompt_ids and prompt_ids[-1] == self.tok.controls[THINK_O])
        return p

    def _token_bytes(self, tid):
        return b"".join(self.tok.model.decode_tokens_bytes([tid]))

    # ---- prompt side ------------------------------------------------------
    @property
    def stop_ids(self):
        return (self.tok.eos_id,)

    def stop_to_ids(self, stop):
        """Single-token stop strings only; multi-token strings cannot stop an id stream."""
        out = []
        for s in stop or []:
            ids = self.tok.tokenize_segment(s, allow_special=False)
            if len(ids) == 1:
                out.append(ids[0])
        return out

    def encode(self, messages, tools=None, **kw):
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty array")
        for m in messages:
            if not isinstance(m, dict) or m.get("role") not in (
                    "system", "developer", "user", "assistant", "tool"):
                raise ValueError(f"unsupported message role: {m.get('role')!r}")
        kw.setdefault("add_generation_prompt", True)
        images = _extract_images(messages)
        ids = self.enc.render_tokens(messages, tools or [], **kw)
        if not images:
            return ids
        if self.vision_client is None:
            raise ValueError("vision requested but VF_VISION_WORKER_CMD / vision_client is not configured")
        encoded = self.vision_client.encode_images(images)
        if len(encoded) != len(images):
            raise ValueError(f"vision worker returned {len(encoded)} images for {len(images)} inputs")
        expanded: list[int] = []
        spans: list[tuple[int, int, int]] = []
        img_idx = 0
        for tid in ids:
            if tid == IMAGE_TOKEN_ID and img_idx < len(encoded):
                info = encoded[img_idx]
                img_idx += 1
                start = len(expanded)
                base_id = int(info["base_id"])
                n_tok = int(info["n_tokens"])
                expanded.extend(range(base_id, base_id + n_tok))
                spans.append((start, int(info["h_m"]), int(info["w_m"])))
            else:
                expanded.append(tid)
        if img_idx != len(encoded):
            raise ValueError(f"expected {len(encoded)} image placeholders in prompt, found {img_idx}")
        delta = _compute_mrope_delta(len(expanded), spans)
        flat_spans = " ".join(f"{s} {h} {w}" for s, h, w in spans)
        mrope_meta = f"mrope {delta} {len(spans)}" + (f" {flat_spans}" if flat_spans else "")
        return VisionTokenList(expanded, mrope_meta=mrope_meta)

    # ---- completion side --------------------------------------------------
    def _parse_tool_body(self, body: str):
        # same markup the official parse_assistant_response_ids accepts
        m = _TOOLCALL_RE.fullmatch(TOOL_CALL_O + body + TOOL_CALL_C)
        if m is None:
            return None
        args = {}
        for p in _PARAMETER_RE.finditer(m.group("body")):
            key, value = p.group("key"), p.group("value")
            try:
                args[key] = json.loads(value)
            except (json.JSONDecodeError, ValueError):
                args[key] = value
        return {"name": m.group("name"), "arguments": args}

    def feed(self, tid):
        """One generated id -> OpenAI delta (content / reasoning_content / tool_calls).

        Text goes through per-channel incremental UTF-8 decoders so characters
        split across tokens come out whole; tool calls carry incrementing
        indices (0, 1, ...) like the OpenAI stream convention.
        """
        c = self.tok.controls
        if tid == c[IM_END]:
            text = self._dec.decode(b"", final=True)
            self._dec = codecs.getincrementaldecoder("utf-8")("replace")
            return {"content": text} if text else None
        if not self._in_think and not self._in_tool:
            if tid == c[THINK_O]:
                # a dangling partial character at the switch must still come
                # out (final() decodes the whole prefix with replacement)
                text = self._flush_content()
                self._in_think = True
                return {"content": text} if text else None
            if tid == c[TOOL_CALL_O]:
                text = self._flush_content()
                self._in_tool, self._tool_buf = True, ""
                self._tool_dec = codecs.getincrementaldecoder("utf-8")("replace")
                return {"content": text} if text else None
            text = self._dec.decode(self._token_bytes(tid))
            return {"content": text} if text else None
        if self._in_think:
            if tid == c[THINK_C]:
                self._in_think = False
                text = self._reason_dec.decode(b"", final=True)
                self._reason_dec = codecs.getincrementaldecoder("utf-8")("replace")
                return {"reasoning_content": text} if text else None
            text = self._reason_dec.decode(self._token_bytes(tid))
            return {"reasoning_content": text} if text else None
        # in tool: accumulate until the closing control id
        if tid == c[TOOL_CALL_C]:
            self._in_tool = False
            self._tool_buf += self._tool_dec.decode(b"", final=True)
            call = self._parse_tool_body(self._tool_buf)
            if call is None:
                return None
            self.saw_tool = True
            idx = self._tool_count
            self._tool_count += 1
            return {"tool_calls": [{"index": idx, "id": _new_call_id(),
                                    "type": "function",
                                    "function": {"name": call["name"],
                                                 "arguments": json.dumps(call["arguments"],
                                                                        ensure_ascii=False)}}]}
        self._tool_buf += self._tool_dec.decode(self._token_bytes(tid))
        return None

    def _flush_content(self):
        """Flush the content decoder at a channel switch; returns the pending
        text (a dangling partial character decodes to U+FFFD here, matching
        final()'s whole-prefix decode)."""
        text = self._dec.decode(b"", final=True)
        self._dec = codecs.getincrementaldecoder("utf-8")("replace")
        return text

    def flush(self):
        """Flush any trailing incomplete UTF-8 bytes at end of stream."""
        if self._in_tool:
            return None
        if self._in_think:
            text = self._reason_dec.decode(b"", final=True)
            self._reason_dec = codecs.getincrementaldecoder("utf-8")("replace")
            return {"reasoning_content": text} if text else None
        text = self._flush_content()
        return {"content": text} if text else None

    def final(self, ids):
        """All generated ids -> assistant message (official parser)."""
        if getattr(self, "_prefilled_think", False):
            ids = [self.tok.controls[THINK_O], *ids]
            if self.tok.controls[THINK_C] not in ids:
                # A length limit can end a response while it is still reasoning.
                return {"role": "assistant", "content": None, "reasoning_content": self.tok.decode(ids[1:])}
        self.saw_tool = False
        self._in_think = self._in_tool = False
        self._tool_buf = ""
        self._tool_count = 0
        self._dec = codecs.getincrementaldecoder("utf-8")("replace")
        self._reason_dec = codecs.getincrementaldecoder("utf-8")("replace")
        self._tool_dec = codecs.getincrementaldecoder("utf-8")("replace")
        try:
            parsed = parse_assistant_response_ids(list(ids), self.tok)
        except ValueError:
            # A later block can be malformed (cut off by max_tokens) after the
            # stream already emitted complete calls: keep those and drop only
            # the truncated tail (audit 3). Fall back to raw text if none.
            salvaged = self._salvage(list(ids))
            if salvaged is not None:
                return salvaged
            return {"role": "assistant",
                    "content": self.tok.decode(list(ids)),
                    "tool_calls": None}
        msg = {"role": "assistant", "content": parsed["content"]}
        if parsed["reasoning_content"] is not None:
            msg["reasoning_content"] = parsed["reasoning_content"]
        if parsed["tool_calls"]:
            # index matches the stream's tool_calls indices (count and order);
            # ids are random 9-char alphanumerics, unique per call
            msg["tool_calls"] = [dict(call, index=i, id=_new_call_id())
                                 for i, call in enumerate(parsed["tool_calls"])]
            self.saw_tool = True
        return msg

    def _salvage(self, ids):
        """Complete tool calls only, when parse_assistant_response_ids rejects
        the tail (e.g. an unterminated block cut off by max_tokens). Returns
        None when there is nothing complete, so the caller serves raw text."""
        c = self.tok.controls
        controls = tuple(c.values())
        tool_calls = []
        content_parts = []
        reasoning = None
        i = 0
        if ids and ids[0] == c[THINK_O]:
            close = next((k for k in range(1, len(ids)) if ids[k] == c[THINK_C]), -1)
            if close == -1:
                return None          # unclosed think block: nothing to salvage
            reasoning = self.tok.decode(ids[1:close])
            i = close + 1
        while i < len(ids):
            tid = ids[i]
            if tid == c[TOOL_CALL_O]:
                close = next((k for k in range(i + 1, len(ids))
                              if ids[k] == c[TOOL_CALL_C]), -1)
                if close == -1:
                    break            # truncated tail: drop it
                call = self._parse_tool_body(self.tok.decode(ids[i + 1:close]))
                if call is None:
                    break            # malformed body: drop it
                tool_calls.append({"id": _new_call_id(), "type": "function",
                                   "function": {"name": call["name"],
                                                "arguments": json.dumps(
                                                    call["arguments"], ensure_ascii=False)}})
                i = close + 1
                continue
            if tid in controls:
                i += 1               # stray control id: skip
                continue
            j = i
            while j < len(ids) and ids[j] not in controls:
                j += 1
            content_parts.append(self.tok.decode(ids[i:j]))
            i = j
        if not tool_calls:
            return None
        msg = {"role": "assistant",
               "content": "".join(content_parts) or None}
        if reasoning is not None:
            msg["reasoning_content"] = reasoning
        msg["tool_calls"] = [dict(call, index=k) for k, call in enumerate(tool_calls)]
        self.saw_tool = True
        return msg


ADAPTER = Qwen4Chat()

#!/usr/bin/env python3 -I
# SPDX-License-Identifier: AGPL-3.0-only
"""chat_mistral.py — Mistral 5 Nano chat adapter for server.py.

Format authority: mistral-common 1.13.1 (MistralTokenizer.from_file on
assets/tekken.json, ChatCompletionRequest + encode_chat_completion).  The
tokenizer implementation itself is the repository's reference M5Tokenizer in
third_party/lamq/tokenizer.py, which is the same Tekken BPE.
Generated text is split into reasoning / content with the rules in
third_party/lamq/tokenizer.py (Completion, OutputParser) and
mistral-common's experimental content/think splitter; tool calls use
mistral-common's V13/V15 `[TOOL_CALLS]name[ARGS]{json}` format.

Mistral-common 1.13.1 supports this model's V15 file: system prompts,
[AVAILABLE_TOOLS], [MODEL_SETTINGS] reasoning_effort, [THINK]/[/THINK],
history tool calls and [TOOL_RESULTS].  Reasoning in history is encoded as
[THINK]...[/THINK] by AssistantMessage.from_openai; visible assistant content
is a normal message followed by </s>.  V15 does not encode tool-call ids in
the prompt; ids returned to the OpenAI client are local (`call_0`, ...).
"""
from __future__ import annotations

import codecs
import copy
import importlib.util
import json
import secrets
import string
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOKEN_FILE = HERE / "assets" / "tekken.json"
TOKENIZER_PY = HERE.parent / "third_party" / "lamq" / "tokenizer.py"


def _load_reference_tokenizer_module():
    spec = importlib.util.spec_from_file_location("_lamq_m5_tokenizer", TOKENIZER_PY)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {TOKENIZER_PY}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_m5tok = _load_reference_tokenizer_module()
Tekken = _m5tok.Tekken

REASONING_KEYS = ("reasoning_content", "reasoning")

_ID_ALPHABET = string.ascii_lowercase + string.digits


def _new_call_id() -> str:
    """Random 9-alphanumeric tool-call id, unique per call (audit 3): V15 does
    not encode ids in the prompt, so every reply used to hand out call_0/call_1
    and multi-turn sessions collided when clients key tool results by id."""
    return "".join(secrets.choice(_ID_ALPHABET) for _ in range(9))


class MistralChat:
    """server.py adapter: mistral-common V15 prompt ids in, OpenAI deltas out."""

    model_id = "Mistral-5-Nano-LookAtMyQuant-32GB"

    def __init__(self, tokenizer_file: Path = TOKEN_FILE):
        self.tokenizer_file = Path(tokenizer_file)
        self.tok = Tekken(self.tokenizer_file)
        self.special = self.tok.special
        self._load_model_settings()
        self.saw_tool = False
        self._reset_stream()

    # ---- tokenizer / config helpers --------------------------------------
    def _load_model_settings(self):
        data = json.loads(self.tokenizer_file.read_bytes())
        builder = data.get("model_settings_builder") or {}
        re_cfg = builder.get("reasoning_effort") or {}
        self._re_default = re_cfg.get("default")
        self._re_values = list(re_cfg.get("values") or [])
        self._re_accepts_none = bool(re_cfg.get("accepts_none", True))

    def _encode_text(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        return self.tok.encode(text)

    def _decode_ids(self, ids) -> str:
        """Decode regular ids, dropping special tokens (mistral-common IGNORE)."""
        off = self.tok.offset
        vocab = self.tok.vocab
        parts = []
        for tid in ids:
            if isinstance(tid, int) and off <= tid < off + len(vocab):
                parts.append(vocab[tid - off])
        return b"".join(parts).decode("utf-8", "replace")

    def _token_bytes(self, tid: int) -> bytes:
        off = self.tok.offset
        if isinstance(tid, int) and off <= tid < off + len(self.tok.vocab):
            return self.tok.vocab[tid - off]
        return b""

    # ---- prompt side ------------------------------------------------------
    @property
    def stop_ids(self):
        return (self.tok.eos,)

    def stop_to_ids(self, stop):
        out = []
        for s in stop or []:
            ids = self._encode_text(s)
            if len(ids) == 1 and ids[0] not in out:
                out.append(ids[0])
        return out

    @property
    def effort_values(self):
        """Effort levels encode() accepts (server maps client values to these)."""
        return list(self._re_values)

    def new_parser(self):
        """Per-request parser: a copy with fresh stream state, sharing the
        immutable tokenizer/config. Concurrent requests must not share state."""
        p = copy.copy(self)
        p.saw_tool = False
        p._reset_stream()
        return p

    def _settings_tokens(self, reasoning_effort=None, response_format=None) -> list[int]:
        settings = {}
        if reasoning_effort is None:
            effort = self._re_default
        else:
            effort = reasoning_effort
        if effort is not None:
            if self._re_values and effort not in self._re_values:
                raise ValueError(
                    f"reasoning_effort {effort!r} not supported; expected one of {self._re_values}"
                )
            settings["reasoning_effort"] = effort
        # response_format is not used by server.py; keep the V15 slot if given.
        if response_format is not None:
            if not isinstance(response_format, dict):
                raise ValueError("response_format must be an object")
            rtype = response_format.get("type", "text")
            schema = None
            if rtype == "json_schema":
                js = response_format.get("json_schema") or {}
                if not isinstance(js, dict):
                    raise ValueError("response_format.json_schema must be an object")
                schema = js.get("schema", js)
            elif rtype == "json_object":
                schema = {"anyOf": [{"type": "object"}, {"type": "array"}]}
            if schema is not None:
                settings["json_schema"] = schema
        if not settings:
            return []
        ordered = {k: settings[k] for k in sorted(settings)}
        text = json.dumps(ordered, ensure_ascii=False)
        s = self.special
        return [s["[MODEL_SETTINGS]"], *self._encode_text(text), s["[/MODEL_SETTINGS]"]]

    @staticmethod
    def _serialize_tool(tool) -> dict:
        if not isinstance(tool, dict):
            raise ValueError("tools must be objects")
        ttype = tool.get("type", "function")
        if ttype != "function":
            raise ValueError(f"unsupported tool type: {ttype!r}")
        fn = tool.get("function")
        if not isinstance(fn, dict):
            raise ValueError("tool.function must be an object")
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("tool.function.name must be a non-empty string")
        params = fn.get("parameters")
        if params is None:
            params = {}
        desc = fn.get("description")
        if desc is None:
            desc = ""
        # Order follows mistral-common Tool/Function model_dump with `strict`
        # excluded by the V13 encoder.
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": params,
            },
        }

    @staticmethod
    def _normalize_openai_content(raw, role: str):
        """OpenAI content -> str or list of Mistral-like chunks."""
        if raw is None:
            return None
        if isinstance(raw, str):
            return raw
        if not isinstance(raw, list):
            raise ValueError(f"{role} message content must be a string or block array")
        chunks = []
        for b in raw:
            if not isinstance(b, dict):
                raise ValueError(f"{role} content blocks must be objects")
            t = b.get("type")
            if t == "text":
                text = b.get("text", "")
                if not isinstance(text, str):
                    raise ValueError(f"{role} text block must have string text")
                chunks.append({"type": "text", "text": text})
            elif t == "thinking" and role == "assistant":
                th = b.get("thinking", "")
                if not isinstance(th, str):
                    raise ValueError("assistant thinking block must have string thinking")
                chunks.append({
                    "type": "thinking",
                    "thinking": th,
                    "closed": bool(b.get("closed", True)),
                })
            else:
                raise ValueError(f"unsupported content block type {t!r} in {role} message")
        return chunks

    @classmethod
    def _openai_to_message(cls, m: dict) -> dict:
        if not isinstance(m, dict):
            raise ValueError("each message must be an object")
        role = m.get("role")
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError(f"unsupported message role: {m.get('role')!r}")
        if role in ("system", "user"):
            content = cls._normalize_openai_content(m.get("content"), role)
            if content is None:
                raise ValueError(f"{role} message needs content")
            return {"role": role, "content": content}
        if role == "tool":
            if "tool_call_id" not in m:
                raise ValueError("tool message needs tool_call_id")
            content = cls._normalize_openai_content(m.get("content"), role)
            if content is None:
                content = ""
            return {"role": "tool", "content": content,
                    "tool_call_id": m.get("tool_call_id")}
        # assistant
        content = cls._normalize_openai_content(m.get("content"), "assistant")
        rc = m.get("reasoning_content")
        rr = m.get("reasoning")
        if rc is not None and rr is not None and rc != rr:
            raise ValueError("reasoning_content and reasoning should be equal")
        reasoning = rc if rc is not None else rr
        if reasoning is not None:
            if isinstance(content, list) and any(c.get("type") == "thinking" for c in content):
                raise ValueError("message cannot have both thinking chunks and reasoning_content")
            tchunk = {"type": "thinking", "thinking": reasoning, "closed": True}
            if isinstance(content, str):
                content = [tchunk, {"type": "text", "text": content}]
            elif content is None:
                content = [tchunk]
            else:
                content = [tchunk, *content]
        tcs = m.get("tool_calls")
        tool_calls = None
        if tcs is not None:
            if not isinstance(tcs, list):
                raise ValueError("tool_calls must be a list")
            tool_calls = []
            for tc in tcs:
                if not isinstance(tc, dict):
                    raise ValueError("each tool call must be an object")
                fn = tc.get("function")
                if not isinstance(fn, dict):
                    raise ValueError("each tool call needs a function object")
                tc_id = tc.get("id", "null")
                if tc_id is None:
                    tc_id = "null"
                args = fn.get("arguments")
                if args is None:
                    args = "{}"
                elif isinstance(args, dict):
                    args = json.dumps(args)
                elif not isinstance(args, str):
                    raise ValueError("tool call arguments must be a string or object")
                tool_calls.append({
                    "id": tc_id,
                    "name": fn.get("name", ""),
                    "arguments": args,
                })
        return {"role": "assistant", "content": content, "tool_calls": tool_calls}

    @staticmethod
    def _aggregate_content_chunks(contents) -> object:
        """Port of mistral-common _aggregate_content_chunks_impl (V15)."""
        msg_join = "\n\n"
        chunk_join = ""
        all_content = []
        cur_text = []

        def flush_text():
            if cur_text:
                all_content.append({"type": "text", "text": "".join(cur_text)})
                cur_text.clear()

        for content in contents:
            needs_new_msg_sep = bool(cur_text)
            if not content:
                continue
            if isinstance(content, str):
                join = msg_join if needs_new_msg_sep else ""
                cur_text.append(join + content)
            else:
                for chunk in content:
                    if chunk.get("type") == "text":
                        text = chunk.get("text", "")
                        if not text:
                            continue
                        if not cur_text:
                            join = ""
                        elif needs_new_msg_sep:
                            join = msg_join
                        else:
                            join = chunk_join
                        cur_text.append(join + text)
                        needs_new_msg_sep = False
                    else:
                        flush_text()
                        all_content.append(chunk)
        if not all_content:
            return "".join(cur_text)
        flush_text()
        return all_content

    @staticmethod
    def _normalize_json_content(content) -> str:
        if content is None or len(content) == 0:
            return "{}"
        try:
            return json.dumps(json.loads(content), ensure_ascii=False)
        except (json.JSONDecodeError, TypeError, ValueError):
            return content

    def _normalize_messages(self, messages) -> list[dict]:
        raw = [self._openai_to_message(m) for m in messages]
        out = []
        latest_call_ids: list[str] = []
        i = 0
        n = len(raw)
        while i < n:
            role = raw[i]["role"]
            j = i
            group = []
            while j < n and raw[j]["role"] == role:
                group.append(raw[j])
                j += 1
            if role == "system":
                for m in group:
                    content = self._aggregate_content_chunks([m["content"]])
                    if not isinstance(content, str):
                        raise ValueError("system message must contain text")
                    out.append({"role": "system", "content": content})
            elif role == "user":
                content = self._aggregate_content_chunks([m["content"] for m in group])
                if not isinstance(content, str):
                    raise ValueError("user message must contain text")
                out.append({"role": "user", "content": content})
            elif role == "assistant":
                content = self._aggregate_content_chunks([m["content"] for m in group])
                tool_calls = []
                for m in group:
                    for tc in m.get("tool_calls") or []:
                        args = self._normalize_json_content(tc["arguments"])
                        tool_calls.append({
                            "id": tc["id"],
                            "name": tc["name"],
                            "arguments": args,
                        })
                amsg = {"role": "assistant", "content": content,
                        "tool_calls": tool_calls or None}
                out.append(amsg)
                for tc in tool_calls:
                    latest_call_ids.append(tc["id"])
            elif role == "tool":
                tm = []
                for m in group:
                    content = self._aggregate_content_chunks([m["content"]])
                    if not isinstance(content, str):
                        raise ValueError("tool message must contain text")
                    tm.append({"role": "tool", "content": content,
                               "tool_call_id": m.get("tool_call_id")})
                id_to_call = {cid: k for k, cid in enumerate(latest_call_ids)}
                tm_sorted = sorted(
                    enumerate(tm),
                    key=lambda pair: (
                        id_to_call.get(pair[1].get("tool_call_id") or "null", float("inf")),
                        pair[0],
                    ),
                )
                out.extend(m for _, m in tm_sorted)
                latest_call_ids.clear()
            i = j
        if not out:
            out.append({"role": "user", "content": ""})
        return out

    def _encode_assistant(self, msg: dict) -> list[int]:
        tokens: list[int] = []
        content = msg.get("content")
        if content:
            if isinstance(content, str):
                tokens.extend(self._encode_text(content.rstrip(" ")))
            else:
                for chunk in content:
                    if chunk.get("type") == "text":
                        tokens.extend(self._encode_text(chunk.get("text", "")))
                    elif chunk.get("type") == "thinking":
                        tokens.append(self.special["[THINK]"])
                        tokens.extend(self._encode_text(chunk.get("thinking", "")))
                        if chunk.get("closed", True):
                            tokens.append(self.special["[/THINK]"])
                    else:
                        raise ValueError(f"unsupported assistant chunk {chunk.get('type')!r}")
        tool_calls = msg.get("tool_calls") or []
        if not content and not tool_calls:
            raise ValueError("assistant message needs content or tool_calls")
        if tool_calls:
            s = self.special
            for tc in tool_calls:
                if not tc.get("id") or tc.get("id") == "null":
                    raise ValueError("tool call id is required and must not be 'null'")
                raw_args = tc.get("arguments", "{}")
                try:
                    parsed = json.loads(raw_args)
                except (json.JSONDecodeError, TypeError, ValueError):
                    parsed = raw_args
                tokens.append(s["[TOOL_CALLS]"])
                tokens.extend(self._encode_text(tc["name"]))
                tokens.append(s["[ARGS]"])
                tokens.extend(self._encode_text(json.dumps(parsed, ensure_ascii=False)))
        tokens.append(self.tok.eos)
        return tokens

    def encode(self, messages, tools=None, **kw):
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty array")
        tools = tools or []
        if not isinstance(tools, list):
            raise ValueError("tools must be an array")
        reasoning_effort = kw.pop("reasoning_effort", None)
        response_format = kw.pop("response_format", None)
        if kw:
            raise ValueError(f"unsupported encode options: {sorted(kw)}")
        norm = self._normalize_messages(messages)
        s = self.special
        first_user = next((i for i, m in enumerate(norm) if m["role"] == "user"), -1)
        if first_user == -1:
            raise ValueError("messages must contain a user message: tools and "
                             "model settings are placed before the first user "
                             "turn and would be left out of the prompt otherwise")
        last_user = next((i for i in range(len(norm) - 1, -1, -1)
                          if norm[i]["role"] == "user"), -1)
        tool_tokens = []
        if tools:
            tools_json = json.dumps([self._serialize_tool(t) for t in tools],
                                   ensure_ascii=False)
            tool_tokens = [s["[AVAILABLE_TOOLS]"], *self._encode_text(tools_json),
                           s["[/AVAILABLE_TOOLS]"]]
        settings_tokens = self._settings_tokens(reasoning_effort, response_format)
        tokens = [self.tok.bos]
        for idx, m in enumerate(norm):
            role = m["role"]
            if role == "system":
                tokens.extend([s["[SYSTEM_PROMPT]"],
                               *self._encode_text(m["content"]),
                               s["[/SYSTEM_PROMPT]"]])
            elif role == "user":
                if idx == first_user:
                    tokens.extend(tool_tokens)
                    tokens.extend(settings_tokens)
                tokens.append(s["[INST]"])
                tokens.extend(self._encode_text(m["content"]))
                tokens.append(s["[/INST]"])
            elif role == "assistant":
                tokens.extend(self._encode_assistant(m))
            elif role == "tool":
                tokens.append(s["[TOOL_RESULTS]"])
                tokens.extend(self._encode_text(m["content"]))
                tokens.append(s["[/TOOL_RESULTS]"])
        return tokens

    # ---- completion side --------------------------------------------------
    def _reset_stream(self):
        self._thinking = False
        self._dec = codecs.getincrementaldecoder("utf-8")("replace")
        self._tool_state = "none"   # none | name | args | done
        self._tool_count = 0
        self._tool_name = ""
        self._tool_name_dec = codecs.getincrementaldecoder("utf-8")("replace")
        self._tool_args = ""
        self._tool_args_dec = codecs.getincrementaldecoder("utf-8")("replace")

    def _flush_text_decoder(self, out):
        text = self._dec.decode(b"", final=True)
        self._dec.reset()
        if text:
            key = "reasoning_content" if self._thinking else "content"
            out[key] = out.get(key, "") + text

    def flush(self):
        """Flush any trailing incomplete UTF-8 bytes at end of stream."""
        out = {}
        self._flush_text_decoder(out)
        return out or None

    def parser_for_prompt(self, prompt_ids):
        p = self.new_parser()
        if prompt_ids and prompt_ids[-1] == self.tok.begin:
            p._thinking = True
        return p

    def _finish_tool_call(self):
        """Return a tool-call delta if the current args are complete JSON."""
        if self._tool_state != "args":
            return None
        if not self._tool_args.rstrip().endswith("}"):
            return None
        try:
            parsed = json.loads(self._tool_args)
        except (json.JSONDecodeError, ValueError):
            return None
        if not isinstance(parsed, dict):
            return None
        idx = self._tool_count
        self._tool_count += 1
        self.saw_tool = True
        call = {
            "index": idx,
            "id": _new_call_id(),
            "type": "function",
            "function": {
                "name": self._tool_name,
                "arguments": json.dumps(parsed, ensure_ascii=False),
            },
        }
        self._tool_state = "done"
        self._tool_name = ""
        self._tool_args = ""
        self._tool_name_dec.reset()
        self._tool_args_dec.reset()
        return {"tool_calls": [call]}

    def feed(self, tid):
        """One generated id -> OpenAI delta (content / reasoning_content / tool_calls)."""
        s = self.special
        if tid == self.tok.eos:
            out = {}
            self._flush_text_decoder(out)
            self._tool_state = "none"
            return out or None
        if tid == s["[TOOL_CALLS]"]:
            out = {}
            self._flush_text_decoder(out)
            self._tool_state = "name"
            self._tool_name = ""
            self._tool_args = ""
            self._tool_name_dec.reset()
            self._tool_args_dec.reset()
            return out or None
        if self._tool_state != "none":
            if self._tool_state == "done":
                return None
            if tid == s["[ARGS]"]:
                text = self._tool_name_dec.decode(b"", final=True)
                self._tool_name_dec.reset()
                self._tool_name += text
                self._tool_state = "args"
                return None
            if tid < self.tok.offset:
                return None
            chunk = self._token_bytes(tid)
            if self._tool_state == "name":
                self._tool_name += self._tool_name_dec.decode(chunk)
            else:
                self._tool_args += self._tool_args_dec.decode(chunk)
                delta = self._finish_tool_call()
                if delta:
                    return delta
            return None
        # content / reasoning channel
        if tid == s["[THINK]"]:
            out = {}
            self._flush_text_decoder(out)
            self._thinking = True
            return out or None
        if tid == s["[/THINK]"]:
            out = {}
            self._flush_text_decoder(out)
            self._thinking = False
            return out or None
        if tid < self.tok.offset:
            return None
        chunk = self._token_bytes(tid)
        text = self._dec.decode(chunk)
        if not text:
            return None
        key = "reasoning_content" if self._thinking else "content"
        return {key: text}

    def final(self, ids):
        """All generated ids -> assistant message (reasoning, content, tool_calls)."""
        self.saw_tool = False
        ids = list(ids)
        s = self.special
        if self.tok.eos in ids:
            ids = ids[:ids.index(self.tok.eos)]
        try:
            first_tool = ids.index(s["[TOOL_CALLS]"])
        except ValueError:
            first_tool = len(ids)
        content_ids = ids[:first_tool]
        rest = ids[first_tool:]

        # Content/reasoning split (vendor/lamq tokenizer.py parse + OutputParser;
        # mistral-common experimental think splitter for begin/end semantics).
        thinking = (self.tok.end in content_ids and self.tok.begin not in content_ids)
        reasoning_bytes = bytearray()
        content_bytes = bytearray()
        reasoning_present = thinking
        for tid in content_ids:
            if tid == self.tok.begin:
                thinking = True
                reasoning_present = True
            elif tid == self.tok.end:
                thinking = False
            elif tid == self.tok.eos or tid < self.tok.offset:
                continue
            else:
                piece = self._token_bytes(tid)
                (reasoning_bytes if thinking else content_bytes).extend(piece)
        reasoning = reasoning_bytes.decode("utf-8", "replace")
        content = content_bytes.decode("utf-8", "replace")

        groups = []
        cur = None
        for tid in rest:
            if tid == s["[TOOL_CALLS]"]:
                if cur is not None:
                    groups.append(cur)
                cur = [tid]
            elif cur is not None:
                cur.append(tid)
        if cur is not None:
            groups.append(cur)

        tool_calls = []
        malformed = False
        for group in groups:
            try:
                args_positions = [k for k, t in enumerate(group) if t == s["[ARGS]"]]
                if len(args_positions) != 1:
                    raise ValueError("tool call needs one [ARGS]")
                ai = args_positions[0]
                name = self._decode_ids(group[:ai])
                args_text = self._decode_ids(group[ai + 1:])
                args = json.loads(args_text)
                if not isinstance(args, dict):
                    raise ValueError("tool call arguments must be a JSON object")
            except (ValueError, json.JSONDecodeError):
                # Malformed group (e.g. truncated by max_tokens): drop only it,
                # keep the complete calls the stream already emitted (audit 3).
                malformed = True
                continue
            tool_calls.append({
                "id": _new_call_id(),
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            })

        msg = {"role": "assistant",
               "content": content if content else None}
        if reasoning_present or reasoning:
            msg["reasoning_content"] = reasoning
        if tool_calls:
            msg["tool_calls"] = tool_calls
            self.saw_tool = True
            return msg
        if malformed:
            # Nothing complete: serve the raw text rather than fail (old behaviour)
            raw = self.tok.render(ids)
            return {"role": "assistant", "content": raw, "tool_calls": None}
        return msg


ADAPTER = MistralChat()

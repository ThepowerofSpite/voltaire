#!/usr/bin/env python3 -I
# SPDX-License-Identifier: AGPL-3.0-only
"""chat_muse.py — Muse Glimmer 1.5 chat adapter for server.py.

The prompt comes from the model's own chat template (assets/muse/muse_template.jinja, taken from the GGUF) and tokenizer.json.
An answer is a row of messages: '<|start|>assistant to=NAME<|message|>TEXT<|eom|>', the last one ends in <|eot|>. The prompt already
holds the first '<|start|>assistant'. NAME decides where TEXT goes: self = reasoning, commentary and user = content, else a tool call.
"""
from __future__ import annotations

import base64
import codecs
import copy
import datetime
import hashlib
import html
import json
import os
import re
import secrets
import shlex
import string
import subprocess
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

ASSETS = Path(__file__).resolve().parent / "assets" / "muse"
# A value may hold these very tags (a page about tool calls), so an end tag counts only when what follows it can follow it.
_NAME = r"""name=(?:"([^"]*)"|'([^']*)')\s*>"""
_LAST = r"</atem:invoke>\s*(?=<atem:invoke\s|</atem:function_calls>\s*\Z|\Z)"
_INVOKE = re.compile(r"\s*<atem:invoke\s+" + _NAME + r"\s*")
_PARAM = re.compile(r"<atem:parameter\s+" + _NAME + r"(.*?)</atem:parameter>\s*(?=<atem:parameter\s|" + _LAST + ")", re.S)
_END = re.compile(_LAST)
_NAMED = re.compile(r"""<atem:invoke\s+name=(?:"([^"]*)"|'([^']*)')""")
_ALPHABET = string.ascii_lowercase + string.digits


def _byte_table():
    """GPT-2 byte-level alphabet, character -> byte."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table, n = {chr(b): b for b in keep}, 0
    for b in range(256):
        if b not in keep:
            table[chr(256 + n)] = b
            n += 1
    return table


def _raise(msg):
    raise ValueError(msg)


class Pictures:
    """Turns pictures into numbered rows with the helper models/muse/see.cpp, started at the first picture (MUSE_SEE: its command line,
    MUSE_PICTURES: the file it shares with the engine). The same picture keeps its numbers, so the engine need not read it twice."""
    SLOTS, ROWS, DIM, VOCAB = 256, 2048, 6656, 202048

    def __init__(self):
        self.cmd, self.store = os.environ.get("MUSE_SEE", ""), os.environ.get("MUSE_PICTURES", "")
        self.ok = bool(self.cmd and self.store)
        self.lock, self.proc, self.serial, self.known = threading.Lock(), None, 0, OrderedDict()

    def _start(self):
        fd = os.open(self.store, os.O_RDWR | os.O_CREAT, 0o600)
        os.ftruncate(fd, self.SLOTS * self.ROWS * self.DIM * 4)
        os.close(fd)
        self.proc = subprocess.Popen([*shlex.split(self.cmd), self.store], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        if self.proc.stdout.readline().strip() != "ready":
            self.proc.kill()
            self.proc = None
            raise RuntimeError("the picture helper did not start")

    def ids(self, data):
        if not data.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
            raise ValueError("pictures must be PNG or JPEG")
        key = hashlib.sha256(data).digest()
        with self.lock:
            if key not in self.known:
                if self.proc is None or self.proc.poll() is not None:
                    self._start()
                self.serial += 1
                with tempfile.NamedTemporaryFile(prefix="muse-picture-") as f:
                    f.write(data)
                    f.flush()
                    self.proc.stdin.write(f"{self.serial} {f.name}\n")
                    self.proc.stdin.flush()
                    answer = self.proc.stdout.readline().split()
                if len(answer) != 4 or int(answer[0]) != self.serial:
                    self.proc.kill()
                    self.proc = None
                    raise RuntimeError("the picture helper stopped")
                self.known[key] = (self.serial, int(answer[1]))
                while len(self.known) >= self.SLOTS:           # its slot is about to be used again
                    self.known.popitem(last=False)
            serial, rows = self.known[key]
        if not rows:
            raise ValueError("the picture could not be read")
        first = self.VOCAB + serial * self.ROWS
        return range(first, first + rows)


class MuseChat:
    model_id = "Muse-Glimmer-1.5-30B"
    sampling_defaults = (1.0, 0.95, 64)  # temperature, top_p, top_k
    effort_values = ["low", "medium", "high", "xhigh"]
    effort_default = "xhigh"                                  # the template's own, when a request names none

    def __init__(self, assets: Path = ASSETS):
        self.tok = Tokenizer.from_file(str(assets / "tokenizer.json"))
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = lambda v, **k: json.dumps(v, ensure_ascii=False)
        env.globals["raise_exception"] = _raise
        env.globals["strftime_now"] = lambda f: datetime.datetime.now().strftime(f)
        text = (assets / "muse_template.jinja").read_text()
        self.template = env.from_string(re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "{#- -#}", text))
        self.bytes = _byte_table()
        self.START, self.MESSAGE, self.EOM, self.EOT = (self.tok.token_to_id(t) for t in ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>"))
        self.END = self.tok.token_to_id("<|end_of_text|>")
        if None in (self.START, self.MESSAGE, self.EOM, self.EOT, self.END):
            raise ValueError("tokenizer has no Muse control tokens")
        self.PATCH, self.PIC, self.PIC_END = (self.tok.token_to_id(t) for t in ("<|patch|>", "<|image_start|>", "<|image_end|>"))
        self.pictures = Pictures()
        self.supports_images = self.pictures.ok
        self.late_system = True                               # the template takes system messages anywhere
        self._asked = threading.local()                       # tool types of the prompt this thread encoded last
        self.types, self.needs = {}, {}
        self._noted = None                                    # the damaged call written down last: a streamed answer is read twice
        self.whole = True                                     # the server says no when the answer was cut off instead of ended by Muse
        self._reset()

    def _reset(self):
        self.saw_tool, self._calls, self._to, self._buf = False, 0, None, ""
        self._dec = codecs.getincrementaldecoder("utf-8")("replace")

    def new_parser(self):
        p = copy.copy(self)
        p.types, p.needs = getattr(self._asked, "types", {}), getattr(self._asked, "needs", {})
        p._noted = None
        p._reset()
        return p

    # ---- prompt ----
    @property
    def stop_ids(self):
        return (self.EOT, self.END)

    def stop_to_ids(self, stop):
        out = []
        for s in stop or []:
            ids = self.tok.encode(s, add_special_tokens=False).ids
            if len(ids) == 1:
                out.append(ids[0])
        return out

    def encode(self, messages, tools=None, **kw):
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty array")
        out = []
        for m in messages:
            if not isinstance(m, dict) or m.get("role") not in ("system", "developer", "user", "assistant", "tool"):
                raise ValueError("unsupported message role")
            if m.get("tool_calls"):
                m = copy.deepcopy(m)
                for c in m["tool_calls"]:
                    a = c["function"].get("arguments")
                    if isinstance(a, str):
                        a = json.loads(a) if a.strip() else {}
                    if not isinstance(a, dict):
                        raise ValueError("tool call arguments must be an object")
                    c["function"]["arguments"] = a
            out.append(m)
        types, needs = {}, {}
        self._asked.types, self._asked.needs = types, needs
        for t in tools or []:
            f = t.get("function", t)
            types[f.get("name")] = {k: v.get("type") for k, v in ((f.get("parameters") or {}).get("properties") or {}).items() if isinstance(v, dict)}
            needs[f.get("name")] = bool((f.get("parameters") or {}).get("required"))
        text = self.template.render(messages=out, tools=tools or None, add_generation_prompt=True, bos_token="<|begin_of_text|>", **kw)
        ids = self.tok.encode(text, add_special_tokens=False).ids
        found = [p for m in out if isinstance(m.get("content"), list) for p in m["content"] if isinstance(p, dict) and p.get("type") in ("image", "input_image", "image_url")]
        if not found:
            return ids
        if not self.supports_images:
            raise ValueError("this server was started without pictures")
        if len(found) != ids.count(self.PATCH) or len(found) > 64:
            raise ValueError("pictures belong in user messages and tool results, 64 at most")
        done, pics = [], iter(found)
        for i in ids:
            if i == self.PATCH:
                done += [self.PIC, *self.pictures.ids(self._picture(next(pics))), self.PIC_END]
            else:
                done.append(i)
        return done

    @staticmethod
    def _picture(part):
        url = part.get("image_url") or ""
        url = url.get("url", "") if isinstance(url, dict) else url
        m = re.match(r"data:image/[a-z+.-]+;base64,", url)
        if not m:                                             # never fetch an address for a caller
            raise ValueError("pictures must be sent as data:image/...;base64 addresses")
        try:
            return base64.b64decode(url[m.end():], validate=True)
        except ValueError:
            raise ValueError("the picture's base64 is damaged") from None

    # ---- answer ----
    def _text(self, tid, final=False):
        piece = self.tok.id_to_token(tid) if tid is not None else ""
        return self._dec.decode(bytes(self.bytes[c] for c in piece or "" if c in self.bytes), final=final)

    def _value(self, tool, key, raw):
        kind = self.types.get(tool, {}).get(key)
        if kind == "string":
            return raw
        try:
            return json.loads(raw)
        except ValueError:
            return raw

    def _tool(self, body):
        """The calls in body, or none at all if any part of it cannot be read: half a call must not run."""
        at = body.find("<atem:invoke")
        found = []
        while at >= 0 and (m := _INVOKE.match(body, at)):
            name, args, at = html.unescape(m.group(1) or m.group(2) or ""), {}, m.end()
            while p := _PARAM.match(body, at):
                key = html.unescape(p.group(1) or p.group(2) or "")
                args[key], at = self._value(name, key, p.group(3)), p.end()
            e = _END.match(body, at)
            if not e:
                return []
            found.append((name, args))
            at = e.end()
        if at < 0 or body[at:].strip() not in ("", "</atem:function_calls>"):
            return []
        out = []
        for name, args in found:
            out.append({"index": self._calls, "id": "".join(secrets.choice(_ALPHABET) for _ in range(9)), "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
            self._calls += 1
            self.saw_tool = True
        return out

    def _again(self, to, body):
        """A call Muse finished but nobody can read. Dropped in silence, the program at the other end sees an answer without a call and stops working.
        So it gets a call without its arguments: it must refuse that, and Muse reads the refusal and sends the call again. Only for a tool that
        cannot run without arguments."""
        for name in [html.unescape(a or b) for a, b in _NAMED.findall(body)] + [to]:
            if self.needs.get(name):
                self._calls += 1
                self.saw_tool = True
                return [{"index": self._calls - 1, "id": "".join(secrets.choice(_ALPHABET) for _ in range(9)), "type": "function", "function": {"name": name, "arguments": "{}"}}]
        return []

    def feed(self, tid):
        if tid == self.START:                                 # a new header
            self._to, self._buf = None, ""
            return None
        if tid == self.MESSAGE:
            m = re.search(r"to=(\S+)", self._buf + self._text(None, True))
            self._to, self._buf = (m.group(1) if m else "user"), ""
            self._dec.reset()
            return None
        if tid in (self.EOM, self.EOT, self.END):
            rest, to, body = self._text(None, True), self._to, self._buf
            self._dec.reset()
            self._to, self._buf = None, ""
            if to in ("user", "commentary"):
                return {"content": rest} if rest else None
            if to == "self":
                return {"reasoning_content": rest} if rest else None
            calls = self._tool(body + rest) if to else []
            if not calls and (body + rest).strip() and os.environ.get("MUSE_LOST") and self._noted != body + rest:       # a call nobody can read: keep it, to see why
                self._noted = body + rest
                with open(os.environ["MUSE_LOST"], "a") as f:
                    f.write(json.dumps({"to": to, "end": tid, "body": body + rest}, ensure_ascii=False) + "\n")
            if to and not calls and (body + rest).strip() and (self.whole or tid == self.EOM):
                calls = self._again(to, body + rest)
            return {"tool_calls": calls} if calls else None
        text = self._text(tid)
        if self._to in ("user", "commentary"):
            return {"content": text} if text else None
        if self._to == "self":
            return {"reasoning_content": text} if text else None
        self._buf += text                                     # header or tool call
        return None

    def finish(self):
        """The rest of the answer, once the stream is over: a tool call that ended on the stop id."""
        return self.feed(self.EOT)

    def final(self, ids):
        self._reset()
        content, reason, calls = "", "", []
        for tid in [*ids, self.EOT]:
            d = self.feed(tid) or {}
            content += d.get("content", "")
            reason += d.get("reasoning_content", "")
            calls += d.get("tool_calls", [])
        msg = {"role": "assistant", "content": content or (None if calls else "")}
        if reason:
            msg["reasoning_content"] = reason
        if calls:
            msg["tool_calls"] = calls
        return msg


ADAPTER = MuseChat()

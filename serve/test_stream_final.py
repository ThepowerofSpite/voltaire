#!/usr/bin/env python3 -I
# SPDX-License-Identifier: AGPL-3.0-only
"""test_stream_final.py — streaming deltas vs final() for the real adapters.

(A) Characters split across tokens: the concatenated stream deltas must equal
    final()'s content and reasoning EXACTLY (per-token decoding used to yield
    replacement characters; both adapters now decode through incremental
    UTF-8 decoders). Includes a sanity check that at least one test text
    genuinely splits characters across tokens.
(B) Two tool calls: the stream must emit indices 0 and 1, and final() must
    agree with the stream on count and order.

  serve/.venv/bin/python -I test_stream_final.py  -> TEST_STREAM_FINAL PASS/FAIL, exit 0/1
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import chat_mistral          # noqa: E402
import chat_qwen4            # noqa: E402
from encoding_qwen4 import (  # noqa: E402  (via chat_qwen4's sys.path)
    IM_END, THINK_C, THINK_O, TOOL_CALL_C, TOOL_CALL_O,
)

FAILURES = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  [{detail}]"))
    if not cond:
        FAILURES.append(name)


TEXTS = [
    ("plain", "Plain text answer."),
    ("accents", "héllo café naïve résumé"),
    ("emoji", "go 🎉🚀 home"),
    ("cjk", "日本語の漢字 mixed 中文"),
    ("mixed", "a🌍b🎉c日🚀déüñ"),
]


def stream_mistral(a, ids):
    p = a.new_parser()
    content = reasoning = ""
    tools = []
    for tid in ids:
        d = p.feed(tid)
        if not d:
            continue
        content += d.get("content") or ""
        reasoning += d.get("reasoning_content") or ""
        for tc in d.get("tool_calls") or []:
            tools.append((tc["index"], tc["function"]["name"],
                          json.loads(tc["function"]["arguments"])))
    return p.final(ids), content, reasoning, tools


def stream_qwen4(q, ids):
    p = q.new_parser()
    content = reasoning = ""
    tools = []
    for tid in ids:
        d = p.feed(tid)
        if not d:
            continue
        content += d.get("content") or ""
        reasoning += d.get("reasoning_content") or ""
        for tc in d.get("tool_calls") or []:
            tools.append((tc["index"], tc["function"]["name"],
                          json.loads(tc["function"]["arguments"])))
    return p.final(ids), content, reasoning, tools


def final_tools(m):
    """(name, arguments-dict) list from either final() shape."""
    out = []
    for tc in (m.get("tool_calls") or []):
        if "function" in tc:
            out.append((tc["function"]["name"],
                        json.loads(tc["function"]["arguments"])))
        else:
            out.append((tc["name"], tc["arguments"]))
    return out


def main():
    a = chat_mistral.MistralChat()
    q = chat_qwen4.Qwen4Chat()

    # sanity: Qwen4 tokenizes some characters across multiple tokens whose
    # per-token decode loses bytes (this is what broke streaming before)
    split_found = False
    for _, text in TEXTS:
        for tid in q.tok.tokenize_segment(text):
            if "\ufffd" in q.tok.decode([tid]):
                split_found = True
                break
        if split_found:
            break
    check("qwen4 split-character sanity", split_found)

    # dangling partial character at a channel switch: a token whose bytes end
    # mid-character, immediately followed by <think> or <tool_call>. The flush
    # at the switch must come out as a content delta (final() decodes the whole
    # prefix with replacement), not be thrown away.
    dangling = None
    for _, text in TEXTS:
        for tid in q.tok.tokenize_segment(text):
            if q.tok.decode([tid]).endswith("\ufffd"):
                dangling = tid
                break
        if dangling is not None:
            break
    check("qwen4 dangling-token sanity", dangling is not None,
          "no token found whose decode ends in U+FFFD")
    if dangling is not None:
        head = q.tok.tokenize_segment("hi ")
        # before <tool_call> final() decodes the whole prefix with replacement, so the
        # stream must deliver the dangling U+FFFD as a content delta.
        body = ('\n<function=get_weather>\n<parameter=city>\n"Paris"\n</parameter>\n</function>\n')
        ids = (head + [dangling, q.tok.controls[TOOL_CALL_O]]
               + q.tok.tokenize_segment(body) + [q.tok.controls[TOOL_CALL_C]]
               + [q.tok.controls[IM_END]])
        m, content, reasoning, tools = stream_qwen4(q, ids)
        check("qwen4 dangling before tool_call: stream content == final",
              content == (m.get("content") or ""),
              f"stream={content!r} final={(m.get('content') or '')!r}")
        check("qwen4 dangling before tool_call: delta carries the U+FFFD",
              "\ufffd" in content, repr(content))
        # before  a channel switch: the flush must not be thrown away. final()
        # only treats <think> as a boundary at position 0 (mid-stream it stays
        # literal text), so stream-vs-final does not apply here; assert the
        # content delta itself carries the U+FFFD and reasoning is unaffected.
        ids = (head + [dangling, q.tok.controls[THINK_O]]
               + q.tok.tokenize_segment("reasoning") + [q.tok.controls[THINK_C]]
               + q.tok.tokenize_segment("done") + [q.tok.controls[IM_END]])
        m, content, reasoning, tools = stream_qwen4(q, ids)
        want = ("".join(q.tok.decode([t]) for t in head)
                + q.tok.decode([dangling]) + "done")
        check("qwen4 dangling before think: flush kept as content delta",
              content == want, f"stream={content!r} want={want!r}")
        check("qwen4 dangling before think: reasoning unaffected",
              reasoning == "reasoning", repr(reasoning))

    for name, adapter, stream in (("mistral", a, stream_mistral),
                                  ("qwen4", q, stream_qwen4)):
        for label, text in TEXTS:
            if name == "mistral":
                s = a.special
                ids = ([s["[THINK]"]] + a.tok.encode("reasoning " + text)
                       + [s["[/THINK]"]] + a.tok.encode(text) + [a.tok.eos])
            else:
                ids = ([q.tok.controls[THINK_O]]
                       + q.tok.tokenize_segment("reasoning " + text)
                       + [q.tok.controls[THINK_C]]
                       + q.tok.tokenize_segment(text)
                       + [q.tok.controls[IM_END]])
            m, content, reasoning, tools = stream(adapter, ids)
            want_content = text if name == "qwen4" else text
            check(f"{name} {label} stream content == final",
                  content == (m.get("content") or "") == want_content,
                  f"stream={content!r} final={(m.get('content') or '')!r}")
            check(f"{name} {label} stream reasoning == final",
                  reasoning == (m.get("reasoning_content") or ""),
                  f"stream={reasoning!r} final={(m.get('reasoning_content') or '')!r}")

        # (B) two tool calls: indices 0 and 1, final agrees on count and order
        calls = [("get_weather", {"city": "Paris"}), ("read_file", {"path": "/tmp/x"})]
        if name == "mistral":
            s = a.special
            ids = a.tok.encode("Sure.") + [s["[TOOL_CALLS]"]]
            ids += a.tok.encode(calls[0][0]) + [s["[ARGS]"]] + a.tok.encode(json.dumps(calls[0][1]))
            ids += [s["[TOOL_CALLS]"]]
            ids += a.tok.encode(calls[1][0]) + [s["[ARGS]"]] + a.tok.encode(json.dumps(calls[1][1]))
            ids += [a.tok.eos]
        else:
            ids = q.tok.tokenize_segment("Sure.")
            for fn, args in calls:
                body = (f'\n<function={fn}>\n'
                        + "".join(f'<parameter={k}>\n{json.dumps(v)}\n</parameter>\n'
                                  for k, v in args.items())
                        + '</function>\n')
                ids += [q.tok.controls[TOOL_CALL_O]] + q.tok.tokenize_segment(body) \
                       + [q.tok.controls[TOOL_CALL_C]]
            ids += [q.tok.controls[IM_END]]
        m, content, reasoning, tools = stream(adapter, ids)
        check(f"{name} two tool calls indices 0,1",
              [t[0] for t in tools] == [0, 1], str(tools))
        check(f"{name} two tool calls final agrees",
              [(t[1], t[2]) for t in tools] == final_tools(m),
              f"stream={tools} final={final_tools(m)}")
        check(f"{name} two tool calls saw_tool", m.get("tool_calls") is not None)

        # batch 3 item (8): one COMPLETE call then one TRUNCATED call (args cut
        # off, no closing control): final() must keep the complete call and
        # drop only the malformed tail, agreeing with what the stream emitted.
        if name == "mistral":
            s = a.special
            ids = a.tok.encode("Sure.") + [s["[TOOL_CALLS]"]]
            ids += a.tok.encode(calls[0][0]) + [s["[ARGS]"]] + a.tok.encode(json.dumps(calls[0][1]))
            ids += [s["[TOOL_CALLS]"]]
            ids += a.tok.encode(calls[1][0]) + [s["[ARGS]"]] + a.tok.encode('{"path": "/tm')
        else:
            ids = q.tok.tokenize_segment("Sure.")
            body = (f'\n<function={calls[0][0]}>\n'
                    + "".join(f'<parameter={k}>\n{json.dumps(v)}\n</parameter>\n'
                              for k, v in calls[0][1].items())
                    + '</function>\n')
            ids += [q.tok.controls[TOOL_CALL_O]] + q.tok.tokenize_segment(body) \
                   + [q.tok.controls[TOOL_CALL_C]]
            ids += [q.tok.controls[TOOL_CALL_O]] \
                   + q.tok.tokenize_segment('\n<function=read_file>\n<parameter=pat')
        m, content, reasoning, tools = stream(adapter, ids)
        check(f"{name} truncated tail: stream has only the complete call",
              [(t[1], t[2]) for t in tools] == [(calls[0][0], calls[0][1])], str(tools))
        check(f"{name} truncated tail: final keeps the complete call",
              final_tools(m) == [(calls[0][0], calls[0][1])], str(final_tools(m)))
        check(f"{name} truncated tail: saw_tool with complete call",
              m.get("tool_calls") is not None, str(m)[:120])
        check(f"{name} truncated tail: content unaffected",
              content == "Sure." == (m.get("content") or ""),
              f"stream={content!r} final={(m.get('content') or '')!r}")

    print("TEST_STREAM_FINAL " + ("PASS" if not FAILURES else "FAIL"))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
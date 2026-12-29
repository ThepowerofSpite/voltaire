#!/usr/bin/env python3 -I
# SPDX-License-Identifier: AGPL-3.0-only
"""test_chat_qwen4.py — local checks for the Qwen4 adapter, no GPU, no network.

Ground truth: the exact id sequence printed in the official
assets/qwen4/README-tokenizer.md for its sample call.

  serve/.venv/bin/python -I test_chat_qwen4.py   -> TEST_CHAT_QWEN4 PASS/FAIL, exit 0/1
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import chat_qwen4  # noqa: E402
from encoding_qwen4 import (  # noqa: E402  (via chat_qwen4's sys.path)
    IM_END, THINK_C, THINK_O, TOOL_CALL_C, TOOL_CALL_O,
)

FAILURES = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  [{detail}]"))
    if not cond:
        FAILURES.append(name)


# README-tokenizer.md sample: user turn whose content itself contains <think>,
# tools=[], add_generation_prompt=True, reasoning_effort="high", preserve_thinking=True.
README_IDS = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
    248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278,
    11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068,
]


def main():
    a = chat_qwen4.ADAPTER
    tok = a.tok

    # T1: vocabulary and control ids (README: <|im_start|> 248045, <|im_end|> 248046, <think> 248068)
    check("vocab 248320", tok.model.n_vocab == 248320, str(tok.model.n_vocab))
    check("control ids", tok.controls[IM_END] == 248046 and tok.controls[THINK_O] == 248068,
          str(tok.controls))
    check("eos id", tok.eos_id == 248046, str(tok.eos_id))

    # T2: README ground-truth sequence, byte for byte
    ids = a.encode([{"role": "user",
                     "content": "Write a Python function to merge two sorted linked lists. <think>"}],
                   [], reasoning_effort="high", preserve_thinking=True)
    check("README ids exact", ids == README_IDS, f"got {ids[:12]}... n={len(ids)}")

    # T3: default effort is high (system line present)
    text = a.enc.render_string([{"role": "user", "content": "hi"}], [],
                               add_generation_prompt=True)
    check("default effort high", text.startswith("<|im_start|>system\nReasoning effort is set to high."),
          text[:60])

    # T4: tools block rendered
    tools = [{"type": "function", "function": {"name": "f", "description": "d",
             "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}}]
    text = a.enc.render_string([{"role": "user", "content": "hi"}], tools, add_generation_prompt=True)
    check("tools block", "# Tools" in text and "<tools>" in text and "</tools>" in text
          and "<tool_call>" in text, text[:120])

    # T5: special-like user text stays literal (content ids never equal control ids)
    literal = "</think>  <|im_start|>assistant"
    content_ids = tok.tokenize_segment(literal, allow_special=False)
    check("literal specials", not any(i in tok.controls.values() for i in content_ids),
          f"content_ids={content_ids}")
    text = a.enc.render_string([{"role": "user", "content": literal}], [],
                               add_generation_prompt=False)
    check("literal in render", text.count(literal) == 1, text)

    # T6: streaming feed agrees with the official final parse
    plain = lambda s: tok.tokenize_segment(s, allow_special=False)
    from server import _parser
    for level in ("low", "high", "xhigh", "off"):
        prompt = a.encode([{"role": "user", "content": "7 + 5?"}], [], reasoning_effort=level)
        parser = _parser(a, prompt)
        prefix = [] if level == "off" else plain("adding") + [tok.controls[THINK_C]]
        generated = prefix + plain("12")
        parts = [parser.feed(t) or {} for t in generated]
        message = parser.final(generated)
        check(f"{level} prefilled stream", "".join(d.get("content", "") for d in parts) == "12")
        check(f"{level} prefilled answer", message["content"] == "12")
        check(f"{level} reasoning", message.get("reasoning_content") == (None if level == "off" else "adding"))
        if level != "off":
            short = _parser(a, prompt).final(plain("adding"))
            check(f"{level} partial reasoning", not short["content"] and short["reasoning_content"] == "adding")
    gen = ([tok.controls[THINK_O]] + plain("Rayleigh scattering.") + [tok.controls[THINK_C]]
           + plain("Here you go.") + [tok.controls[TOOL_CALL_O]]
           + plain('\n<function=get_weather>\n<parameter=city>\n"Paris"\n</parameter>\n</function>\n')
           + [tok.controls[TOOL_CALL_C]] + [tok.controls[IM_END]])
    a2 = chat_qwen4.Qwen4Chat()
    content, reasoning, calls = "", "", []
    for tid in gen:
        d = a2.feed(tid)
        if not d:
            continue
        content += d.get("content") or ""
        reasoning += d.get("reasoning_content") or ""
        for c in d.get("tool_calls") or []:
            calls.append(c["function"])
    final = a2.final([t for t in gen if t != tok.controls[IM_END]])
    check("stream reasoning", reasoning == "Rayleigh scattering.", reasoning)
    check("stream content", content == "Here you go.", content)
    check("stream tool call", len(calls) == 1 and calls[0]["name"] == "get_weather"
          and json.loads(calls[0]["arguments"]) == {"city": "Paris"}, str(calls))
    check("final matches stream", final.get("reasoning_content") == "Rayleigh scattering."
          and final.get("content") == "Here you go."
          and final.get("tool_calls", [{}])[0].get("name") == "get_weather"
          and final["tool_calls"][0]["arguments"] == {"city": "Paris"}
          and a2.saw_tool, str(final))

    # T7: stop pass-through: single-token stops kept, multi-token dropped
    kept = a.stop_to_ids(["Paris"])
    dropped = a.stop_to_ids(["stop here now"])
    check("stop single kept", len(kept) == 1 and kept[0] not in tok.controls.values(), str(kept))
    check("stop multi dropped", dropped == [], str(dropped))
    check("stop_ids is eos", a.stop_ids == (248046,), str(a.stop_ids))

    # T8: bad roles rejected
    try:
        a.encode([{"role": "image", "content": "x"}])
        check("bad role rejected", False, "no error")
    except ValueError:
        check("bad role rejected", True)

    print("TEST_CHAT_QWEN4 " + ("PASS" if not FAILURES else f"FAIL ({len(FAILURES)}): " + ", ".join(FAILURES)))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())

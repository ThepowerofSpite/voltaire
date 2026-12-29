#!/usr/bin/env python3 -I
# SPDX-License-Identifier: AGPL-3.0-only
"""test_chat_mistral.py — local checks for the Mistral 5 Nano chat adapter.

Checks:
 1. 29 chat requests rendered by a rental cpu job with mistral-common 1.13.1
    (MistralTokenizer.from_file on tekken.json, ValidationMode.test) are
    compared id by id with chat_mistral.MistralChat.encode.  Reference files:
    serve/fixtures/mistral/reference.jsonl + requests.jsonl.
 2. Generated token sequences are parsed by mistral-common's experimental
    tool/think splitters (serve/fixtures/mistral/outputs.jsonl) and
    compared with final() and with the concatenation of feed() deltas.
 3. Small interface / error checks.

  serve/.venv/bin/python -I serve/test_chat_mistral.py  -> TEST_CHAT_MISTRAL PASS/FAIL, exit 0/1
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import chat_mistral  # noqa: E402

REF_DIR = HERE / "fixtures" / "mistral"
REQUESTS = REF_DIR / "requests.jsonl"
REFERENCE = REF_DIR / "reference.jsonl"
OUTPUTS = REF_DIR / "outputs.jsonl"

FAILURES = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  [{detail}]"))
    if not cond:
        FAILURES.append(name)


def tool_calls_norm(tcs):
    out = []
    for tc in tcs or []:
        fn = tc.get("function", tc)
        args = fn.get("arguments", {})
        if isinstance(args, str):
            args = json.loads(args)
        out.append({"name": fn.get("name"), "arguments": args})
    return out


def main():
    a = chat_mistral.ADAPTER
    tok = a.tok

    # T1: basic tokenizer/config ids
    check("eos id from tokenizer", a.stop_ids == (tok.eos,) and tok.eos == 2, str(a.stop_ids))
    check("stop_ids is eos", a.stop_ids == (2,), str(a.stop_ids))
    kept = a.stop_to_ids(["Paris"])
    dropped = a.stop_to_ids(["stop here now"])
    check("stop single kept", len(kept) == 1 and kept[0] not in a.special.values(), str(kept))
    check("stop multi dropped", dropped == [], str(dropped))
    check("special ids", a.special["[TOOL_CALLS]"] == 9 and a.special["[ARGS]"] == 32
          and a.special["[THINK]"] == 34 and a.special["[/THINK]"] == 35,
          str({k: a.special[k] for k in ("[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]")}))

    # T2: id-by-id match against mistral-common (independent rental job)
    if not REQUESTS.is_file() or not REFERENCE.is_file():
        check("reference files present", False, f"missing under {REF_DIR}")
    else:
        refs = {r["id"]: r for r in map(json.loads, REFERENCE.open())}
        reqs = [json.loads(l) for l in REQUESTS.open()]
        n_ok = 0
        for req in reqs:
            rid = req["id"]
            ref = refs.get(rid)
            if ref is None:
                check(f"id {rid}", False, "missing from reference.jsonl")
                continue
            try:
                ids = a.encode(req["messages"], req.get("tools"), **req.get("kw", {}))
                err = None
            except Exception as e:  # noqa: BLE001
                ids, err = None, f"{type(e).__name__}: {e}"
            if not ref.get("ok"):
                ok = err is not None
                detail = f"ref_error={ref.get('error')!r} ours={err!r}"
            else:
                ok = err is None and ids == ref["ids"]
                if ok:
                    detail = f"n={ref['n']}"
                elif err is not None:
                    detail = f"ours_error={err} ref_n={ref['n']}"
                else:
                    common = min(len(ids), len(ref["ids"]))
                    first = next((i for i in range(common) if ids[i] != ref["ids"][i]), common)
                    detail = (f"n ours={len(ids)} ref={ref['n']} first_diff_at={first} "
                              f"ours={ids[first:first+6]} ref={ref['ids'][first:first+6]}")
            print(("PASS " if ok else "DIFF ") + rid + "  " + detail)
            if ok:
                n_ok += 1
            else:
                FAILURES.append(f"ids:{rid}")
        check(f"mistral-common ids {n_ok}/{len(reqs)}", n_ok == len(reqs), f"{n_ok}/{len(reqs)}")
        check("at least 20 requests", len(reqs) >= 20, str(len(reqs)))

    # T3: generated-token parsing matches mistral-common experimental parsers
    if not OUTPUTS.is_file():
        check("outputs reference present", False, str(OUTPUTS))
    else:
        rows = [json.loads(l) for l in OUTPUTS.open()]
        for r in rows:
            ids = r["ids"]
            msg = a.final(ids)
            got_final = tool_calls_norm(msg.get("tool_calls"))
            exp_tc = r["tool_calls"]
            ok_final = ((msg.get("content") or "") == r["content"]
                        and (msg.get("reasoning_content") or "") == r["reasoning_content"]
                        and got_final == exp_tc)
            # feed: reset with encode, then accumulate deltas
            a.encode([{"role": "user", "content": "x"}])
            content, reasoning, calls = "", "", []
            for tid in ids:
                d = a.feed(tid)
                if not d:
                    continue
                content += d.get("content") or ""
                reasoning += d.get("reasoning_content") or ""
                for tc in d.get("tool_calls") or []:
                    fn = tc["function"]
                    calls.append({"name": fn["name"],
                                  "arguments": json.loads(fn["arguments"])})
            ok_feed = (content == r["content"]
                       and reasoning == r["reasoning_content"]
                       and calls == exp_tc)
            check(f"parse final {r['id']}", ok_final,
                  f"got content={msg.get('content')!r} reasoning={msg.get('reasoning_content')!r} calls={got_final} exp={r}")
            check(f"parse feed {r['id']}", ok_feed,
                  f"got content={content!r} reasoning={reasoning!r} calls={calls}")

    # T4: errors and interface checks
    try:
        a.encode([])
        check("empty messages rejected", False, "no error")
    except ValueError:
        check("empty messages rejected", True)
    try:
        a.encode([{"role": "image", "content": "x"}])
        check("bad role rejected", False, "no error")
    except ValueError:
        check("bad role rejected", True)
    try:
        a.encode([{"role": "user", "content": "x"}], reasoning_effort="medium")
        check("bad effort rejected", False, "no error")
    except ValueError:
        check("bad effort rejected", True)
    try:
        a.encode([{"role": "user", "content": "x"},
                  {"role": "assistant", "content": "", "tool_calls": [
                      {"type": "function", "function": {"name": "f", "arguments": "{}"}}]},
                  {"role": "tool", "tool_call_id": "x", "content": "r"},
                  {"role": "user", "content": "y"}], tools=[{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}])
        check("tool call without id rejected", False, "no error")
    except ValueError:
        check("tool call without id rejected", True)
    try:
        a.encode([{"role": "user", "content": "x"},
                  {"role": "assistant", "content": "", "tool_calls": [
                      {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
                  {"role": "tool", "content": "r"},
                  {"role": "user", "content": "y"}],
                 tools=[{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}])
        check("tool result without id rejected", False, "no error")
    except ValueError:
        check("tool result without id rejected", True)

    print("TEST_CHAT_MISTRAL " + ("PASS" if not FAILURES else f"FAIL ({len(FAILURES)}): " + ", ".join(FAILURES)))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())

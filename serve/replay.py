#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""replay.py — look again at a request the server kept with --record.

    replay.py FILE                              read the answer's token ids with today's adapter and compare with what was sent then
    replay.py FILE --send URL [--key-file F]    ask a running server the same thing again and compare its answer with the one kept

The first needs no engine: it shows whether a damaged answer (a broken tool call, lost text) came from the engine's tokens or from the
reading of them. Exit status 0 when both are the same, 1 when they differ, 2 when they cannot be compared.
"""
import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def said(response, path):
    """(text, tool calls as [name, arguments]) out of a kept response body: plain JSON or a stream of events, OpenAI or Anthropic."""
    text, tools, calls = "", [], {}
    try:
        whole = json.loads(response)
    except ValueError:
        whole = None
    if isinstance(whole, dict):
        if "choices" in whole:
            m = whole["choices"][0].get("message", {})
            return m.get("content") or "", [[c["function"]["name"], _args(c["function"]["arguments"])] for c in m.get("tool_calls") or []]
        if "content" in whole:
            for b in whole["content"]:
                if b.get("type") == "text":
                    text += b.get("text", "")
                elif b.get("type") == "tool_use":
                    tools.append([b.get("name"), b.get("input")])
            return text, tools
        return None
    for line in response.splitlines():
        if not line.startswith("data:") or line.strip() == "data: [DONE]":
            continue
        try:
            ev = json.loads(line[5:])
        except ValueError:
            continue
        for ch in ev.get("choices", []):
            d = ch.get("delta", {})
            text += d.get("content") or ""
            for c in d.get("tool_calls") or []:
                k = calls.setdefault(c.get("index", 0), {"name": "", "arguments": ""})
                f = c.get("function", {})
                k["name"] += f.get("name") or ""
                k["arguments"] += f.get("arguments") or ""
        if ev.get("type") == "content_block_start" and ev.get("content_block", {}).get("type") == "tool_use":
            calls[ev["index"]] = {"name": ev["content_block"].get("name", ""), "arguments": ""}
        if ev.get("type") == "content_block_delta":
            d = ev.get("delta", {})
            if d.get("type") == "text_delta":
                text += d.get("text", "")
            elif d.get("type") == "input_json_delta" and ev.get("index") in calls:
                calls[ev["index"]]["arguments"] += d.get("partial_json", "")
    return text, [[c["name"], _args(c["arguments"])] for _, c in sorted(calls.items())]


def _args(a):
    if isinstance(a, str):
        try:
            return json.loads(a) if a.strip() else {}
        except ValueError:
            return {"(not JSON)": a}
    return a


def read_again(rec):
    """What today's adapter makes of the kept token ids."""
    import server
    adapter = server.load_adapter(rec["chat"])
    m = server._parser(adapter, rec.get("prompt_ids")).final(list(rec["answer_ids"]))
    tools = []
    for c in m.get("tool_calls") or []:
        f = c.get("function", c)
        tools.append([f.get("name"), _args(f.get("arguments", {}))])
    return m.get("content") or "", tools


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("file")
    ap.add_argument("--send", default="", metavar="URL", help="the server to ask again, such as http://127.0.0.1:18090")
    ap.add_argument("--key-file", default="", help="with --send: the file with that server's key")
    a = ap.parse_args(argv)
    rec = json.loads(Path(a.file).read_text())
    then = said(rec.get("response") or "", rec["path"])
    print(f"{rec['path']}  status {rec.get('status')}  {rec.get('seconds')} s  model {rec.get('model')}  "
          f"prompt {len(rec.get('prompt_ids') or [])} tokens, answer {len(rec.get('answer_ids') or [])} tokens"
          + (f"  error: {rec['error']}" if rec.get("error") else "") + ("  (the kept answer was cut)" if rec.get("response_cut") else ""))
    if a.send:
        headers = {"Content-Type": "application/json", **{k: v for k, v in (rec.get("headers") or {}).items()}}
        if a.key_file:
            headers["Authorization"] = "Bearer " + Path(a.key_file).read_text().strip()
        req = urllib.request.Request(a.send.rstrip("/") + rec["path"], data=json.dumps(rec["request"]).encode(), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=3600) as r:
                now = said(r.read().decode("utf-8", errors="replace"), rec["path"])
        except urllib.error.HTTPError as e:
            print(f"the server answered {e.code}: {e.read().decode('utf-8', errors='replace')[:400]}")
            return 2
        what = "asked again"
    else:
        if not rec.get("chat") or not rec.get("answer_ids"):
            print("nothing to read again: no token ids were kept (the request was refused before the engine saw it)")
            return 2
        now, what = read_again(rec), "read again"
    if then is None:
        print("the kept answer is not one this tool can read")
        return 2
    for name, (text, tools) in (("then", then), (what, now)):
        print(f"--- {name}\n{text}" + "".join(f"\n[tool] {n} {json.dumps(x, ensure_ascii=False)}" for n, x in tools))
    same = (then[0].strip(), then[1]) == (now[0].strip(), now[1])
    print("SAME" if same else "DIFFERENT")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())

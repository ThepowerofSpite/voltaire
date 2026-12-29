# SPDX-License-Identifier: AGPL-3.0-only
"""Muse adapter and server helpers, no model needed: a streamed answer must hold exactly what the unstreamed one holds, whatever it ends with."""
import json
import server
from chat_muse import ADAPTER as A
TOOLS = [{"type": "function", "function": {"name": "Bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}}}}}]
U = [{"role": "user", "content": "go"}]
CALL = lambda c, **a: {"id": "x", "type": "function", "function": {"name": "Bash", "arguments": json.dumps({"command": c, **a})}}
def answer(m):                                                # the tokens Muse would write for this assistant message, by its own template
    base = A.encode(U, TOOLS); full = A.encode([*U, m, {"role": "user", "content": "next"}], TOOLS)
    n = next(i for i, (a, b) in enumerate(zip(base, full)) if a != b) if full[:len(base)] != base else len(base)
    ids = full[n:]; end = next(i for i in range(len(ids)) if ids[i] == A.EOT); return ids[:end]
def streamed(ids):
    p = A.new_parser(); text = reason = ""; calls = []; seen = []
    for d in server._deltas(iter(ids), p, seen):
        text += (d or {}).get("content", ""); reason += (d or {}).get("reasoning_content", ""); calls += (d or {}).get("tool_calls", [])
    return text, reason, [c["function"] for c in calls], seen
bad = 0
assert server._sampling_defaults(A, True) == (1.0, .95, 64)
assert server._sampling_defaults(A, True, 0, 1) == (0, 1, 64)
assert server._sampling_defaults(A, False) == (0, 1, None)
assert server._sampling_defaults(object(), True) == (0, 1, None)
print("PASS Muse and fallback sampling defaults")
for name, m in {"text": {"role": "assistant", "content": "All done, 5 lines."}, "one call": {"role": "assistant", "content": "", "tool_calls": [CALL("wc -l a.txt")]},
                "text and a call": {"role": "assistant", "content": "Running it.", "tool_calls": [CALL("cat <<'E'\n<b>&amp; é\nE", timeout=5000)]},
                "two calls": {"role": "assistant", "content": "", "tool_calls": [CALL("ls"), CALL("pwd")]}}.items():
    ids = answer(m); t, r, c, seen = streamed(ids); f = A.new_parser().final(ids); want = [x["function"] for x in m.get("tool_calls", [])]
    ok = seen == ids and t == (f["content"] or "") and r == f.get("reasoning_content", "") and c == [x["function"] for x in f.get("tool_calls", [])] and [json.loads(x["arguments"]) for x in c] == [json.loads(x["arguments"]) for x in want]
    bad += not ok; print("PASS" if ok else "FAIL", name, "" if ok else (t, c, f))
B = {"system": "S", "messages": [{"role": "user", "content": "a"}, {"role": "system", "content": [{"type": "text", "text": "note"}]}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]}
m = server.anthropic_to_openai(B, False, True)[0]; ok = [x["role"] for x in m] == ["system", "user", "system", "assistant", "user"] and m[2]["content"] == "note" and len(A.encode(m)) > 0; bad += not ok; print("PASS" if ok else "FAIL", "late system note, Muse")
m = server.anthropic_to_openai(B)[0]; ok = m[2]["role"] == "user" and "note" in m[2]["content"]; bad += not ok; print("PASS" if ok else "FAIL", "late system note, other models")
try: server.anthropic_to_openai({"messages": [{"role": "system", "content": [{"type": "tool_addition"}]}]}); ok = False
except server.ApiError: ok = True
bad += not ok; print("PASS" if ok else "FAIL", "unknown system block refused")
class S: fit_answers = True
class C: max_positions = 100
ok = [server._fit(S, C, [0] * n, 50) for n in (10, 80, 100, 120)] == [50, 20, 50, 50] and server._fit(object(), C, [0] * 80, 50) == 50; bad += not ok; print("PASS" if ok else "FAIL", "answers fitted to the room left")   # a full prompt is still refused
# calls as a model may really write them; whatever is not certain gives no call at all, never half of one
inv = lambda *p: '<atem:invoke name="save">\n' + "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in p) + "</atem:invoke>"
page = "a </atem:parameter> b </atem:invoke> c " + inv(("x", "y")) + " d"
for name, (body, want) in {"a page about tool calls, whole": ("<atem:function_calls>\n" + inv(("content", page), ("file", "f")) + "\n</atem:function_calls>", [{"content": page, "file": "f"}]),
        "two calls in one message": (inv(("a", "1x")) + "\n" + inv(("b", "2x")), [{"a": "1x"}, {"b": "2x"}]),
        "other quotes and spaces": ("<atem:invoke  name='save' >\n<atem:parameter name='a' >x</atem:parameter></atem:invoke>", [{"a": "x"}]),
        "no parameters": ('<atem:invoke name="next">\n</atem:invoke>', [{}]),
        "cut in a value": ('<atem:invoke name="save">\n<atem:parameter name="content">half a pa', []),
        "cut between values": (inv(("file", "f"))[:-len("</atem:invoke>")], []),
        "a good call and half a one": (inv(("a", "x")) + '\n<atem:invoke name="save">\n<atem:parameter name="b">ha', []),
        "not a call": ('{"file": "f"}', [])}.items():
    p = A.new_parser(); f = p.final([*A.tok.encode(" to=save", add_special_tokens=False).ids, A.MESSAGE, *A.tok.encode(body, add_special_tokens=False).ids])
    got = [json.loads(c["function"]["arguments"]) for c in f.get("tool_calls", [])]; ok = got == want and p.saw_tool == bool(want); bad += not ok; print("PASS" if ok else "FAIL", "call:", name, "" if ok else got)
# a call that Muse finished and nobody can read comes back to it as a refusal, but only where the program must refuse it
need = lambda n, r: {"type": "function", "function": {"name": n, "parameters": {"type": "object", "properties": {"a": {"type": "string"}}, "required": r}}}
half, both = '<atem:invoke name="save">\n<atem:parameter name="a">half', inv(("a", "x")) + '\n<atem:invoke name="save">\n<atem:parameter name="a">ha'
for name, (tools, to, body, by, want) in {"cut in a value": ([need("save", ["a"])], "save", half, A.EOT, [("save", {})]), "a good call and half a one: once, not half": ([need("save", ["a"])], "save", both, A.EOT, [("save", {})]),
        "only the header names the tool": ([need("save", ["a"])], "save", '{"a": "f"}', A.EOT, [("save", {})]), "a tool that runs without arguments": ([need("save", [])], "save", half, A.EOT, []),
        "a tool nobody offered": ([need("other", ["a"])], "save", half, A.EOT, []), "cut off by the limit": ([need("save", ["a"])], "save", half, None, []), "a whole call": ([need("save", ["a"])], "save", inv(("a", "x")), A.EOT, [("save", {"a": "x"})])}.items():
    A.encode(U, tools); ids = [*A.tok.encode(f" to={to}", add_special_tokens=False).ids, A.MESSAGE, *A.tok.encode(body, add_special_tokens=False).ids]; get = lambda cs: [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in cs]
    class Ended:                                              # a stream as the backend gives it: it knows which stop ended it
        stopped_by = by; __iter__ = lambda s: iter(ids)
    p = A.new_parser(); one = get([c for d in server._deltas(Ended(), p, []) for c in (d or {}).get("tool_calls", [])]); q = A.new_parser(); q.whole = by is not None; two = get(q.final(ids).get("tool_calls", []))
    ok = one == two == want and p.saw_tool == q.saw_tool == bool(want); bad += not ok; print("PASS" if ok else "FAIL", "again:", name, "" if ok else (one, two))
# the server reads a streamed answer twice, as it comes and once more at the end; a damaged call is kept once, and once more for the next answer
import os, tempfile
A.encode(U, [need("save", ["a"])]); ids = [*A.tok.encode(" to=save", add_special_tokens=False).ids, A.MESSAGE, *A.tok.encode(half, add_special_tokens=False).ids]; old = os.environ.get("MUSE_LOST")
with tempfile.TemporaryDirectory() as d:
    os.environ["MUSE_LOST"] = d + "/lost"; got = []
    for _ in range(2):
        p = A.new_parser(); [p.feed(t) for t in ids]; p.finish(); p.final(ids); got.append(len(open(d + "/lost").readlines()))
os.environ.pop("MUSE_LOST") if old is None else os.environ.update(MUSE_LOST=old)
ok = got == [1, 2]; bad += not ok; print("PASS" if ok else "FAIL", "a damaged call is kept once", "" if ok else got)
print("TEST_MUSE_CHAT", "FAIL" if bad else "PASS"); raise SystemExit(bool(bad))

#!/usr/bin/env python3 -I
# SPDX-License-Identifier: AGPL-3.0-only
"""bench_client.py — concurrent streaming benchmark client for serve/.

Standard library only.  Sends N concurrent streaming requests to either the
OpenAI-compatible endpoint (`/v1/chat/completions`) or the Anthropic endpoint
(`/v1/messages`) of serve/server.py (or any compatible server), and prints:

  - one compact JSON line per request, with its time to first token, tokens/s
    after the first token, total time, emitted token count, finish reason and
    status/error;
  - one final summary JSON line with total tokens/s over all streams, p50/p90
    time to first token, finish-reason counts and errors grouped by HTTP status.

Exit 0 only when every request succeeded (HTTP 200 + finish reason observed);
otherwise exit 1 (argument errors exit 2).

Prompts come from `--prompts FILE.jsonl` (one prompt per line: a JSON string,
or an object with `messages`, or `prompt`/`system` strings) cycled over the N
streams, or synthetic text of `--prompt-tokens LEN` whitespace words (approximate
tokenizer length; mock_chat counts one prompt id per message regardless).
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
import ssl
import sys
import threading
import time
import urllib.parse
from collections import Counter
from pathlib import Path


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="concurrent streaming client benchmark")
    p.add_argument("--base-url", default="http://127.0.0.1:8082",
                   help="server root URL, e.g. http://127.0.0.1:8082 (or .../v1)")
    p.add_argument("--endpoint", choices=["openai", "anthropic"], default="openai",
                   help="streaming API format to use (default openai)")
    p.add_argument("--streams", type=int, default=1, help="concurrent streaming requests (N)")
    p.add_argument("--max-tokens", type=int, default=64, help="max_tokens per request")
    p.add_argument("--prompts", default=None, help="jsonl file with prompts (cycled over N)")
    p.add_argument("--prompt-tokens", type=int, default=None,
                   help="synthetic prompt length in whitespace words (default 64 if no --prompts)")
    p.add_argument("--model", default="voltaflow", help="request model field")
    p.add_argument("--api-key", default=None, help="optional API key (Bearer / x-api-key)")
    p.add_argument("--timeout", type=float, default=300.0, help="per-request timeout seconds")
    a = p.parse_args(argv)
    if a.streams < 1:
        p.error("--streams must be >= 1")
    if a.max_tokens < 1:
        p.error("--max-tokens must be >= 1")
    if a.timeout <= 0:
        p.error("--timeout must be > 0")
    if a.prompts and a.prompt_tokens is not None:
        p.error("use either --prompts or --prompt-tokens, not both")
    if a.prompt_tokens is not None and a.prompt_tokens < 1:
        p.error("--prompt-tokens must be >= 1")
    return a


def load_prompts(path):
    prompts = []
    with Path(path).open() as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError as e:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {e}")
            if isinstance(obj, str):
                msgs = [{"role": "user", "content": obj}]
            elif isinstance(obj, dict):
                if "messages" in obj:
                    msgs = obj["messages"]
                    if not isinstance(msgs, list) or not msgs:
                        raise ValueError(f"{path}:{lineno}: messages must be a non-empty list")
                    msgs = [dict(m) for m in msgs]
                    if obj.get("system") and not any(m.get("role") == "system" for m in msgs):
                        msgs.insert(0, {"role": "system", "content": str(obj["system"])})
                elif "prompt" in obj:
                    msgs = []
                    if obj.get("system"):
                        msgs.append({"role": "system", "content": str(obj["system"])})
                    msgs.append({"role": "user", "content": str(obj["prompt"])})
                else:
                    raise ValueError(f"{path}:{lineno}: need messages, prompt or a JSON string")
            else:
                raise ValueError(f"{path}:{lineno}: prompt must be a string or object")
            prompts.append(msgs)
    if not prompts:
        raise ValueError(f"{path}: no prompts")
    return prompts


def synthetic_messages(n_words):
    # Approximate token length: whitespace words; real BPE counts may differ.
    text = " ".join([" token"] * n_words).strip() if n_words > 1 else " token"
    return [{"role": "user", "content": text}]


def anthropic_messages(messages):
    system_parts = []
    out = []
    for m in messages:
        if not isinstance(m, dict):
            raise ValueError("message must be an object")
        role = m.get("role")
        content = m.get("content")
        if role == "system":
            if isinstance(content, str):
                system_parts.append(content)
            elif isinstance(content, list):
                system_parts.extend(b.get("text", "") for b in content
                                    if isinstance(b, dict) and b.get("type") == "text")
            continue
        if role not in ("user", "assistant"):
            raise ValueError(f"Anthropic request cannot carry role {role!r}")
        out.append({"role": role, "content": content})
    if not out:
        raise ValueError("Anthropic request needs a user/assistant message")
    body = {"messages": out}
    if system_parts:
        body["system"] = "\n\n".join(system_parts)
    return body


def percentile(values, pct):
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    idx = max(0, math.ceil(len(vals) * pct / 100.0) - 1)
    return vals[idx]


def make_target(base_url, endpoint):
    u = urllib.parse.urlsplit(base_url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError(f"bad --base-url: {base_url!r}")
    host = u.hostname
    port = u.port or (443 if u.scheme == "https" else 80)
    prefix = u.path.rstrip("/")
    if endpoint == "openai":
        if prefix.endswith("/v1"):
            path = prefix + "/chat/completions"
        else:
            path = prefix + "/v1/chat/completions"
    else:
        if prefix.endswith("/v1"):
            path = prefix + "/messages"
        else:
            path = prefix + "/v1/messages"
    return u.scheme, host, port, path


def build_body(endpoint, model, messages, max_tokens):
    if endpoint == "openai":
        return {"model": model, "messages": messages, "max_tokens": max_tokens,
                "stream": True, "stream_options": {"include_usage": True}}
    body = {"model": model, "max_tokens": max_tokens, "stream": True}
    body.update(anthropic_messages(messages))
    return body


def _openai_delta_has_token(delta):
    if not isinstance(delta, dict):
        return False
    for k in ("content", "refusal", "reasoning_content", "reasoning", "thinking"):
        v = delta.get(k)
        if isinstance(v, str) and v:
            return True
    tc = delta.get("tool_calls")
    if isinstance(tc, list) and tc:
        for item in tc:
            if not isinstance(item, dict):
                continue
            fn = item.get("function")
            if isinstance(fn, dict):
                if fn.get("name") or fn.get("arguments"):
                    return True
            elif item:
                return True
    fc = delta.get("function_call")
    if isinstance(fc, dict) and (fc.get("name") or fc.get("arguments")):
        return True
    return False


def run_request(idx, target, endpoint, body_bytes, headers, timeout, api_key):
    scheme, host, port, path = target
    start_ns = time.perf_counter_ns()
    status = None
    first_ns = last_ns = None
    deltas = 0
    finish = None
    prompt_tokens = None
    reported_tokens = None
    error = None
    conn = None
    done = False

    def note_delta():
        nonlocal first_ns, last_ns, deltas
        now = time.perf_counter_ns()
        if first_ns is None:
            first_ns = now
        last_ns = now
        deltas += 1

    def handle_openai(payload):
        nonlocal finish, prompt_tokens, reported_tokens, error
        if payload.strip() == "[DONE]":
            return True
        obj = json.loads(payload)
        if obj.get("error") is not None:
            raise ValueError(f"server error: {obj.get('error')}")
        u = obj.get("usage")
        if isinstance(u, dict):
            if isinstance(u.get("prompt_tokens"), int):
                prompt_tokens = u["prompt_tokens"]
            if isinstance(u.get("completion_tokens"), int):
                reported_tokens = u["completion_tokens"]
        for ch in obj.get("choices") or []:
            if not isinstance(ch, dict):
                continue
            if _openai_delta_has_token(ch.get("delta")):
                note_delta()
            fr = ch.get("finish_reason")
            if fr is not None:
                finish = fr
        return False

    def handle_anthropic(event, payload):
        nonlocal finish, prompt_tokens, reported_tokens, error
        if event == "error":
            obj = json.loads(payload)
            raise ValueError(f"server error: {obj.get('error') or obj}")
        if event == "message_start":
            msg = json.loads(payload).get("message") or {}
            u = msg.get("usage") or {}
            if isinstance(u.get("input_tokens"), int):
                prompt_tokens = u["input_tokens"]
            if isinstance(u.get("output_tokens"), int) and u["output_tokens"]:
                reported_tokens = u["output_tokens"]
            return False
        obj = json.loads(payload)
        if event == "content_block_delta":
            d = obj.get("delta") or {}
            typ = d.get("type")
            if ((typ == "text_delta" and d.get("text"))
                    or (typ == "thinking_delta" and d.get("thinking"))
                    or (typ == "input_json_delta" and d.get("partial_json"))):
                note_delta()
            return False
        if event == "message_delta":
            d = obj.get("delta") or {}
            if d.get("stop_reason") is not None:
                finish = d["stop_reason"]
            u = obj.get("usage") or {}
            if isinstance(u.get("output_tokens"), int):
                reported_tokens = u["output_tokens"]
            return False
        if event == "message_stop":
            return True
        return False

    try:
        if scheme == "https":
            conn = http.client.HTTPSConnection(
                host, port, timeout=timeout,
                context=ssl.create_default_context())
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)
        conn.request("POST", path, body=body_bytes, headers=headers)
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            raw = resp.read(65536)
            msg = raw.decode("utf-8", "replace").strip().replace("\n", " ")
            error = f"HTTP {status}: {msg[:300]}"
        else:
            data_lines = []
            event_name = None

            def dispatch():
                nonlocal done
                if not data_lines:
                    return
                payload = "\n".join(data_lines)
                data_lines.clear()
                if endpoint == "openai":
                    is_done = handle_openai(payload)
                else:
                    is_done = handle_anthropic(event_name, payload)
                if is_done:
                    done = True

            while not done:
                raw = resp.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                if line == "":
                    dispatch()
                    event_name = None
                    data_lines.clear()
                    continue
                if line.startswith(":"):
                    continue
                field, sep, value = line.partition(":")
                if sep and value.startswith(" "):
                    value = value[1:]
                if field == "event":
                    event_name = value
                elif field == "data":
                    data_lines.append(value)
            if not done:
                dispatch()
            if error is None and finish is None:
                error = "stream ended without finish_reason"
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    end_ns = time.perf_counter_ns()
    if error is None and reported_tokens is None:
        error = "missing reported completion/output tokens"
    ok = (status == 200 and error is None)
    ttft_ms = ((first_ns - start_ns) / 1e6) if first_ns is not None else None
    after_first_ms = ((last_ns - first_ns) / 1e6
                      if first_ns is not None and last_ns is not None and last_ns > first_ns
                      else None)
    total_ms = (end_ns - start_ns) / 1e6
    decode_tps = None
    if reported_tokens is not None and reported_tokens >= 2 and after_first_ms and after_first_ms > 0:
        decode_tps = (reported_tokens - 1) * 1000.0 / after_first_ms
    return {
        "type": "request",
        "request": idx,
        "ok": ok,
        "http_status": status,
        "finish_reason": finish,
        "reported_tokens": reported_tokens,
        "deltas_emitted": deltas,
        "prompt_tokens": prompt_tokens,
        "ttft_ms": round(ttft_ms, 6) if ttft_ms is not None else None,
        "after_first_ms": round(after_first_ms, 6) if after_first_ms is not None else None,
        "decode_tokens_per_s": round(decode_tps, 6) if decode_tps is not None else None,
        "total_ms": round(total_ms, 6),
        "error": error,
        "_start_ns": start_ns,
        "_end_ns": end_ns,
        "_first_delta_ns": first_ns,
        "_last_delta_ns": last_ns,
    }


def main(argv=None):
    a = parse_args(argv)
    try:
        target = make_target(a.base_url, a.endpoint)
    except ValueError as e:
        print(f"bench_client: {e}", file=sys.stderr)
        return 2
    try:
        if a.prompts:
            prompts = load_prompts(a.prompts)
        else:
            n = a.prompt_tokens if a.prompt_tokens is not None else 64
            prompts = [synthetic_messages(n)]
    except (OSError, ValueError) as e:
        print(f"bench_client: {e}", file=sys.stderr)
        return 2

    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if a.endpoint == "anthropic":
        headers["anthropic-version"] = "2023-06-01"
        if a.api_key:
            headers["x-api-key"] = a.api_key
    elif a.api_key:
        headers["Authorization"] = f"Bearer {a.api_key}"

    results = [None] * a.streams
    barrier = threading.Barrier(a.streams + 1)
    gate = threading.Event()

    def worker(i):
        messages = prompts[i % len(prompts)]
        try:
            body = build_body(a.endpoint, a.model, messages, a.max_tokens)
            body_bytes = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        except Exception as e:
            now = time.perf_counter_ns()
            results[i] = {
                "type": "request", "request": i, "ok": False, "http_status": None,
                "finish_reason": None, "reported_tokens": None, "deltas_emitted": 0,
                "prompt_tokens": None, "ttft_ms": None, "after_first_ms": None,
                "decode_tokens_per_s": None, "total_ms": 0.0,
                "error": f"local error: {e}", "_start_ns": now, "_end_ns": now,
                "_first_delta_ns": None, "_last_delta_ns": None,
            }
            barrier.wait()
            return
        barrier.wait()
        gate.wait()
        results[i] = run_request(i, target, a.endpoint, body_bytes, dict(headers),
                                 a.timeout, a.api_key)

    threads = [threading.Thread(target=worker, args=(i,), daemon=True)
               for i in range(a.streams)]
    for t in threads:
        t.start()
    barrier.wait()
    wall_start = time.perf_counter_ns()
    gate.set()
    for t in threads:
        t.join()

    wall_end = max(r["_end_ns"] for r in results)
    for r in results:
        out = {k: v for k, v in r.items() if not k.startswith("_")}
        print(json.dumps(out, ensure_ascii=True, separators=(",", ":")), flush=True)
    wall_s = (wall_end - wall_start) / 1e9
    ok_results = [r for r in results if r["ok"]]
    missing = sum(1 for r in results if r["reported_tokens"] is None)
    generated_total = (sum(r["reported_tokens"] for r in results)
                       if missing == 0 else None)
    deltas_total = sum(r["deltas_emitted"] for r in results)
    ttfts = [r["ttft_ms"] for r in ok_results if r["ttft_ms"] is not None]
    totals = [r["total_ms"] for r in results]
    errors = Counter()
    for r in results:
        if not r["ok"]:
            key = str(r["http_status"]) if r["http_status"] is not None else "none"
            errors[key] += 1
    finishes = Counter(str(r["finish_reason"]) for r in results if r["finish_reason"] is not None)
    decode_entries = []
    for r in results:
        tps = r["decode_tokens_per_s"]
        f, l = r["_first_delta_ns"], r["_last_delta_ns"]
        if tps is not None and f is not None and l is not None and l > f:
            decode_entries.append((r, tps, f, l))

    def _overlaps(a, b):
        return max(a[2], b[2]) < min(a[3], b[3])

    decode_total = None
    decode_window = None
    decode_median = None
    decode_overlap_count = 0
    if decode_entries:
        rates = sorted(e[1] for e in decode_entries)
        n = len(rates)
        decode_median = (rates[n // 2] if n % 2 == 1
                         else (rates[n // 2 - 1] + rates[n // 2]) / 2.0)
        if len(decode_entries) == 1:
            overlapping = decode_entries
        else:
            overlapping = [e for i, e in enumerate(decode_entries)
                           if any(j != i and _overlaps(e, o)
                                  for j, o in enumerate(decode_entries))]
        decode_overlap_count = len(overlapping)
        decode_total = sum(e[1] for e in overlapping)
    window_entries = [(r["reported_tokens"], r["_first_delta_ns"], r["_last_delta_ns"])
                      for r in results
                      if r["reported_tokens"] is not None
                      and r["_first_delta_ns"] is not None
                      and r["_last_delta_ns"] is not None]
    if window_entries:
        first_min = min(e[1] for e in window_entries)
        last_max = max(e[2] for e in window_entries)
        span_s = (last_max - first_min) / 1e9
        window_tokens = sum(max(0, e[0] - 1) for e in window_entries)
        if span_s > 0:
            decode_window = window_tokens / span_s
    end_to_end = (generated_total / wall_s
                  if generated_total is not None and wall_s > 0 else None)
    summary = {
        "type": "summary",
        "endpoint": a.endpoint,
        "streams": a.streams,
        "max_tokens": a.max_tokens,
        "requests": len(results),
        "ok": len(ok_results),
        "failed": len(results) - len(ok_results),
        "errors_by_status": dict(sorted(errors.items())),
        "finish_reasons": dict(sorted(finishes.items())),
        "generated_tokens_total": generated_total,
        "deltas_emitted_total": deltas_total,
        "missing_reported_tokens": missing,
        "wall_s": round(wall_s, 6),
        "decode_window_tokens_per_s": round(decode_window, 6)
        if decode_window is not None else None,
        "decode_tokens_per_s_sum_of_streams": round(decode_total, 6)
        if decode_total is not None else None,
        "decode_tokens_per_s_median": round(decode_median, 6)
        if decode_median is not None else None,
        "decode_streams_overlapping": decode_overlap_count,
        "end_to_end_tokens_per_s": round(end_to_end, 6)
        if end_to_end is not None else None,
        "ttft_p50_ms": percentile(ttfts, 50),
        "ttft_p90_ms": percentile(ttfts, 90),
        "total_ms_p50": percentile(totals, 50),
        "total_ms_p90": percentile(totals, 90),
    }
    print(json.dumps(summary, ensure_ascii=True, separators=(",", ":")), flush=True)
    return 0 if len(ok_results) == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())

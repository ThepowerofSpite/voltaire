# SPDX-License-Identifier: AGPL-3.0-only
"""Loopback-only HTTP/1.x and SSE reader. Retain counts and timing, never payloads."""
import asyncio
import json
import re
import socket
from dataclasses import dataclass, field
from time import perf_counter_ns

HOST = '127.0.0.1'
PATH = '/v1/chat/completions'
MAX_BODY = 64 << 20
MAX_EVENT = 1 << 20
MAX_EVENTS = 65536
CLOCK = perf_counter_ns
ENDINGS = {'stop', 'length', 'tool_calls', 'function_call', 'content_filter',
           'cancelled', 'canceled', 'error'}
SUCCESS = {'stop', 'length', 'tool_calls', 'function_call'}


class Invalid(Exception):
    """The message is always a constant diagnostic code, never server content."""


def check(test, code):
    if not test:
        raise Invalid(code)


def natural(n):
    return type(n) is int and 0 <= n <= (1 << 53) - 1


def object_fields(value, code):
    check(isinstance(value, dict), code)
    return value


def duration(start, end):
    return None if end is None else (end - start) / 1_000_000


def unique_pairs(values):
    out = {}
    for k, v in values:
        check(k not in out, 'duplicate_json_key')
        out[k] = v
    return out


def invalid_constant(_):
    raise Invalid('malformed_json')


def read_usage(u):
    u = object_fields(u, 'malformed_usage')
    p, c = u.get('prompt_tokens'), u.get('completion_tokens')
    check(natural(p) and natural(c), 'malformed_usage')
    if 'total_tokens' in u:
        check(natural(u['total_tokens']) and u['total_tokens'] == p+c, 'inconsistent_usage')
    detail = u.get('completion_tokens_details')
    prompt = u.get('prompt_tokens_details')
    detail = {} if detail is None else object_fields(detail, 'malformed_usage')
    prompt = {} if prompt is None else object_fields(prompt, 'malformed_usage')
    cached = u.get('cached_prefix_tokens', prompt.get('cached_tokens'))
    if 'cached_prefix_tokens' in u and 'cached_tokens' in prompt:
        check(cached == prompt['cached_tokens'], 'inconsistent_usage')
    out = dict(prompt_tokens=p, reported_completion_tokens=c, cached_prefix_tokens=cached)
    check(cached is None or (natural(cached) and cached <= p), 'inconsistent_usage')
    for key in ('reasoning_tokens', 'accepted_prediction_tokens', 'rejected_prediction_tokens'):
        x = detail.get(key)
        check(x is None or (natural(x) and x <= c), 'inconsistent_usage')
        out[key] = x
    return out


def is_text(s):
    check(s is None or isinstance(s, str), 'malformed_delta')
    if s:
        try:
            s.encode('utf-8')
        except UnicodeError:
            raise Invalid('malformed_utf8') from None
    return bool(s)


def has_tool(delta):
    tools = delta.get('tool_calls')
    if tools is None:
        tools = []
    check(isinstance(tools, list), 'malformed_tool')
    calls = [object_fields(t, 'malformed_tool').get('function') for t in tools]
    if 'function_call' in delta:
        calls.append(delta['function_call'])
    payload = False
    for fn in calls:
        if fn is not None:
            obj = object_fields(fn, 'malformed_tool')
            for field_name in ('name', 'arguments'):
                payload |= is_text(obj.get(field_name))
    return payload


@dataclass
class Stream:
    lane: int
    start: int
    end: int | None = None
    headers: int | None = None
    first: int | None = None
    first_visible: int | None = None
    last: int | None = None
    finish_time: int | None = None
    done: bool = False
    finish: str | None = None
    error: str | None = None
    status: int | None = None
    usage: dict | None = None
    events: int = 0
    payload_events: int = 0
    body_bytes: int = 0
    body_reads: int = 0
    visible_chars: int = 0
    visible_bytes: int = 0
    reasoning_events: int = 0
    tool_events: int = 0
    gaps_ms: list = field(default_factory=list)

    def event(self, raw, now, name=''):
        check(not self.done, 'event_after_done')
        self.events += 1
        check(self.events <= MAX_EVENTS, 'too_many_events')
        if name == 'error':
            raise Invalid('server_error')
        if raw.strip() == b'[DONE]':
            self.done = True
            self.end = now
            return
        try:
            obj = json.loads(raw.decode('utf-8'), object_pairs_hook=unique_pairs,
                             parse_constant=invalid_constant)
        except UnicodeError:
            raise Invalid('malformed_utf8') from None
        except (ValueError, RecursionError):
            raise Invalid('malformed_json') from None
        obj = object_fields(obj, 'malformed_chunk')
        if obj.get('error') is not None:
            raise Invalid('server_error')
        if obj.get('usage') is not None:
            usage = read_usage(obj['usage'])
            check(self.usage is None or usage == self.usage, 'conflicting_usage')
            self.usage = usage
        choices = obj.get('choices', [])
        check(isinstance(choices, list) and len(choices) <= 1, 'multiple_or_invalid_choices')
        if not choices:
            check('usage' in obj, 'missing_choices')
            return
        choice = object_fields(choices[0], 'malformed_choice')
        check(natural(choice.get('index', 0)) and choice.get('index', 0) == 0, 'wrong_choice')
        check(self.finish is None, 'choice_after_finish')
        delta = object_fields(choice.get('delta', {}), 'malformed_delta')
        content = False
        visible = False
        for key in ('content', 'refusal'):
            text = delta.get(key)
            if is_text(text):
                content = True
                self.visible_chars += len(text)
                self.visible_bytes += len(text.encode('utf-8'))
                visible |= any(ch.isprintable() and not ch.isspace() for ch in text)
        reasoning = False
        for key in ('reasoning_content', 'reasoning', 'thinking'):
            reasoning |= is_text(delta.get(key))
        tool = has_tool(delta)
        if reasoning:
            self.reasoning_events += 1
        if tool:
            self.tool_events += 1
        if visible and self.first_visible is None:
            self.first_visible = now
        if content or reasoning or tool:
            if self.first is None:
                self.first = now
            if self.last is not None:
                self.gaps_ms.append(duration(self.last, now))
            self.last = now
            self.payload_events += 1
        reason = choice.get('finish_reason')
        if reason is not None:
            check(isinstance(reason, str), 'malformed_finish')
            self.finish = reason if reason in ENDINGS else 'unknown'
            self.finish_time = now
            if self.finish == 'error':
                raise Invalid('server_error')
            if self.finish in ('cancelled', 'canceled'):
                raise Invalid('server_cancelled')

    def outcome(self):
        if self.error:
            return self.error
        if not self.done:
            return 'incomplete_stream'
        if not self.finish:
            return 'missing_finish'
        if self.finish not in SUCCESS:
            return 'filtered' if self.finish == 'content_filter' else 'unknown_finish'
        if self.usage is None:
            return 'missing_usage'
        if self.usage['reported_completion_tokens'] == 0 and self.payload_events:
            return 'inconsistent_usage'
        return 'ok'


async def body_blocks(reader, state):
    raw = await reader.readuntil(b'\r\n\r\n')
    state.headers = CLOCK()
    lines = raw[:-4].split(b'\r\n')
    line = lines[0].split(b' ', 2)
    check(len(line) >= 2 and line[0] in (b'HTTP/1.0', b'HTTP/1.1')
          and len(line[1]) == 3 and line[1].isdigit(), 'bad_status')
    state.status = int(line[1])
    check(state.status == 200, 'http_error')
    h = {}
    for field in lines[1:]:
        k, sep, v = field.partition(b':')
        check(sep and k, 'bad_headers')
        key = k.strip().lower()
        if key in (b'content-type', b'transfer-encoding', b'content-length'):
            check(key not in h, 'bad_headers')
        h[key] = v.strip().lower()
    check(h.get(b'content-type', b'').split(b';')[0].strip() == b'text/event-stream',
          'wrong_content_type')
    check(h.get(b'content-encoding', b'identity') == b'identity', 'unsupported_encoding')
    te = h.get(b'transfer-encoding')
    length = h.get(b'content-length')
    check(te in (None, b'chunked') and not (te and length is not None), 'bad_framing')
    total = 0
    if length is not None:
        check(length.isdigit() and len(length) <= 10, 'bad_framing')
    remaining = int(length) if length is not None else None
    while True:
        if te:
            line = await reader.readuntil(b'\r\n')
            value = line[:-2].split(b';',1)[0].strip()
            check(0 < len(value) <= 12 and all(c in b'0123456789abcdefABCDEF' for c in value),
                  'bad_chunk')
            remaining = int(value, 16)
        if remaining == 0:
            return
        if remaining is not None:
            check(remaining <= MAX_BODY - total, 'body_too_large')
        while remaining is None or remaining > 0:
            data = await reader.read(min(16384, remaining) if remaining is not None else 16384)
            if not data:
                check(remaining is None, 'truncated_body')
                return
            total += len(data)
            check(total <= MAX_BODY, 'body_too_large')
            if remaining is not None:
                remaining -= len(data)
            yield data, CLOCK()
        if not te:
            return
        check(await reader.readexactly(2) == b'\r\n', 'bad_chunk')


class SSE:
    """Split on CR, LF or CRLF even when UTF-8 and delimiters cross wire chunks."""
    def __init__(self):
        self.buffer = bytearray()
        self.fields = []
        self.name = ''
        self.event_size = 0
        self.first_line = True
        self.after_cr = False

    def line(self, raw, state, now):
        if self.first_line:
            raw = raw.removeprefix(b'\xef\xbb\xbf')
            self.first_line = False
        if not raw:
            if self.fields or self.name == 'error':
                state.event(b'\n'.join(self.fields), now, self.name)
            self.fields = []
            self.name = ''
            self.event_size = 0
            return
        self.event_size += len(raw)+1
        check(self.event_size <= MAX_EVENT, 'event_too_large')
        key, _, value = raw.partition(b':')
        value = value.removeprefix(b' ')
        if key == b'data':
            self.fields.append(value)
        elif key == b'event':
            self.name = 'error' if value.strip() == b'error' else 'message'

    def feed(self, block, state, now):
        # Keep a partial line, including any split multi-byte character, as bytes.
        begin = 1 if self.after_cr and block.startswith(b'\n') else 0
        self.after_cr = block.endswith(b'\r')
        shift = begin
        for match in re.finditer(rb'\r\n?|\n', block[shift:]):
            left, right = match.span()
            left, right = left + shift, right + shift
            self.buffer.extend(block[begin:left])
            check(len(self.buffer) <= MAX_EVENT, 'event_too_large')
            self.line(bytes(self.buffer), state, now)
            self.buffer.clear()
            if state.done:
                return
            begin = right
        self.buffer.extend(block[begin:])
        check(len(self.buffer) <= MAX_EVENT, 'event_too_large')


async def read_stream(reader, state):
    sse = SSE()
    async for data, now in body_blocks(reader, state):
        state.body_reads += 1
        state.body_bytes += len(data)
        sse.feed(data, state, now)
        if state.done:
            return
    raise Invalid('incomplete_stream')


async def fetch(port, body, lane, start_gate, timeout_s, cancel_ms):
    await start_gate.wait()
    state = Stream(lane, CLOCK())
    writer = None

    async def request():
        nonlocal writer
        reader, writer = await asyncio.open_connection(HOST, port, family=socket.AF_INET)
        header = (f'POST {PATH} HTTP/1.1\r\nHost: {HOST}:{port}\r\n'
                  'Content-Type: application/json\r\nAccept: text/event-stream\r\n'
                  'Accept-Encoding: identity\r\nConnection: close\r\n'
                  f'Content-Length: {len(body)}\r\n\r\n').encode('ascii')
        writer.write(header + body)
        await writer.drain()
        await read_stream(reader, state)

    cancel = cancel_ms is not None and cancel_ms < timeout_s * 1000
    try:
        await asyncio.wait_for(request(), cancel_ms / 1000 if cancel else timeout_s)
    except asyncio.TimeoutError:
        state.error = 'client_cancelled' if cancel else 'timeout'
    except asyncio.CancelledError:
        state.error = 'client_cancelled'
    except Invalid as exc:
        state.error = str(exc)
    except asyncio.IncompleteReadError:
        state.error = 'truncated_body' if state.headers else 'missing_headers'
    except asyncio.LimitOverrunError:
        state.error = 'header_or_chunk_too_large'
    except OSError:
        state.error = 'transport_error'
    finally:
        if state.end is None:
            state.end = CLOCK()
        if writer:
            writer.close()
    return state

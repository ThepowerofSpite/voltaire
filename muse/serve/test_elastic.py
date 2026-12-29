# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only HTTP and pipe checks. Run with python3 serve/test_elastic.py."""
import http.client
import json
import sys
import threading
import time
import unittest

import backend
import backend_pipe
import mock_chat
import server


class ContextTest(unittest.TestCase):
    def setUp(self):
        self.srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.srv.chat = mock_chat.ADAPTER
        self.srv.backend = backend.MockBackend([[1, 2, 3, 4]], rate=10000, max_positions=5)
        self.srv.default_max_tokens = 4
        self.srv.api_key = None
        self.thread = threading.Thread(target=self.srv.serve_forever, args=(0.02,))
        self.thread.start()
        self.addCleanup(self.thread.join)
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)

    def request(self, path, **options):
        conn = http.client.HTTPConnection(*self.srv.server_address, timeout=3)
        try:
            body = dict(model="voltaflow-mock", messages=[dict(role="user", content="hi")],
                        max_tokens=4, **options)
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def test_sampling_defaults_and_overrides(self):
        from unittest.mock import patch
        self.srv.default_sampling = (1.0, 0.95, 64)
        with patch.object(self.srv.backend, "start", wraps=self.srv.backend.start) as start:
            for path in ("/v1/chat/completions", "/v1/messages"):
                for options, expected in [
                    ({}, (1.0, .95, 64, None)),
                    (dict(temperature=0), (0, .95, 64, None)),
                    (dict(top_p=.7, top_k=8, seed=0), (1.0, .7, 8, 0)),
                ]:
                    self.assertEqual(self.request(path, **options)[0], 200)
                    s = start.call_args.args[2]
                    self.assertEqual((s.temperature, s.top_p, s.top_k, s.seed), expected)

    def test_no_cap_and_invalid_values(self):
        for path in ("/v1/chat/completions", "/v1/messages"):
            self.assertEqual(self.request(path)[0], 200)
            for v in (None, "auto", 5, 999999):
                self.assertEqual(self.request(path, max_context=v)[0], 200)
            for v in (True, False, 0, -1, 1, 2, 4, 3.5, "128K", {}):
                self.assertEqual(self.request(path, max_context=v)[0], 400, v)

    def test_per_request_allowance_and_protected_prompt(self):
        self.srv.fit_answers = True
        for path, field in (("/v1/chat/completions", "completion_tokens"),
                            ("/v1/messages", "output_tokens")):
            for n in (2, 3, 4, 5, 100):
                status, result = self.request(path, max_context=n)
                self.assertEqual(status, 200, result)
                self.assertEqual(result["usage"][field], min(n-1, 4))
            self.assertEqual(self.request(path, max_context=1)[0], 400)
            self.assertEqual(self.request(path)[1]["usage"][field], 4)


FAKE_ENGINE = """
import sys, time
print("caps cancel reject join elastic voice", flush=True)
for line in sys.stdin:
    f = line.split()
    if not f: continue
    if f[0] == "voice":
        if f[1] == "99": time.sleep(0.15)
        print("voice busy" if f[1] == "9999" else "voice ready " + str(64-int(f[2])//52), flush=True)
    elif f[2] == "77":
        print("reject", f[0], "cache_memory", flush=True)
    else:
        print(f[0], 42, flush=True)
        print(f[0], "end stop", flush=True)
"""


class VoiceTest(unittest.TestCase):
    def setUp(self):
        self.pipe = backend_pipe.PipeBackend([sys.executable, "-u", "-c", FAKE_ENGINE],
                                            batch_window=0)
        self.addCleanup(self.pipe.shutdown)
        with self.pipe._cond:
            self.assertTrue(self.pipe._cond.wait_for(lambda: self.pipe.elastic, 2.0))

    def test_hold_release_and_pipe_survival(self):
        self.assertEqual(self.pipe.reserve_voice(5055, 2385), 19)
        self.assertIsNone(self.pipe.reserve_voice(9999, 0))
        self.assertEqual(self.pipe.reserve_voice(0, 0), 64)
        for value in (-1, "0", None, 0.5, True, 65537):
            with self.assertRaises(ValueError):
                self.pipe.reserve_voice(value, 0)
        with self.assertRaises(server.ApiError) as ex:
            list(self.pipe.start("a", [77], None, 1, []))
        self.assertEqual(ex.exception.status, 503)
        self.assertEqual(list(self.pipe.start("b", [1], None, 1, [])), [42])
        self.assertEqual(self.pipe.engine_starts, 1)

    def test_no_stale_acknowledgements(self):
        with self.assertRaises(TimeoutError):
            self.pipe.reserve_voice(99, 52, timeout=0.01)
        with self.assertRaises(RuntimeError):
            self.pipe.reserve_voice(0, 0)
        deadline = time.monotonic() + 2
        while self.pipe._voice_pending is not None and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertEqual(self.pipe.reserve_voice(0, 0), 64)


if __name__ == "__main__":
    unittest.main()

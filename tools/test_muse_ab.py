# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only tests for the matched Muse comparison."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import muse_ab as bench


class PressureTest(unittest.TestCase):
    def test_gpu_only_and_host_spill(self):
        from unittest.mock import Mock
        engine = Mock()
        engine.read.return_value = ["reject", "0", "capacity"]
        for window in (131072, 262144):
            bench.pressure_test(engine, [[1] * 8193], window)
        self.assertEqual(engine.read.call_count, 2)
        engine.batch.assert_not_called()
        bench.pressure_test(engine, [[1] * 8193], 1048576)
        engine.batch.assert_called_once()
        self.assertEqual(engine.send.call_count, 2)


class CompareTest(unittest.TestCase):
    def setUp(self):
        path = tempfile.TemporaryDirectory()
        self.addCleanup(path.cleanup)
        self.args = SimpleNamespace(old=Path(path.name)/"old", new=Path(path.name)/"new", threshold=10)
        self.rows = [dict(name=f"warm/short/1/{i}", inputs=str(i), ids=[[1, 2, i]], end=["length"],
                          rate=100, ttft=[.02]) for i in range(3)]
        self.rows.append(dict(name="done"))
        self.write(self.args.old)

    def write(self, path):
        path.write_text("".join(json.dumps(r)+"\n" for r in self.rows))

    def compare(self):
        self.write(self.args.new)
        with contextlib.redirect_stdout(io.StringIO()):
            bench.compare(self.args)

    def test_reject_incomplete(self):
        self.rows.pop()
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            self.compare()

    def test_reject_changed_input(self):
        self.rows[0]["inputs"] = "different"
        with self.assertRaisesRegex(RuntimeError, "different requests"):
            self.compare()

    def test_reject_changed_generation(self):
        self.rows[0]["ids"][0].pop()
        with self.assertRaisesRegex(RuntimeError, "output checks failed"):
            self.compare()

    def test_reject_changed_reason(self):
        self.rows[0]["end"] = ["stop"]
        with self.assertRaisesRegex(RuntimeError, "output checks failed"):
            self.compare()

    def test_same_replay_failure_on_both_is_still_a_failure(self):
        self.rows.insert(0, dict(self.rows[0], name="stagger/0"))
        self.rows.insert(1, dict(self.rows[1], name="solo/0/0", ids=[[1, 2, 8]]))
        self.write(self.args.old)
        with self.assertRaisesRegex(RuntimeError, "2 output checks failed"):
            self.compare()

    def test_first_difference(self):
        self.assertEqual(bench.first_difference([1, 2, 3], [1, 2]), 2)
        self.assertEqual(bench.first_difference([1, 2], [1, 9]), 1)

    def test_rate_median(self):
        self.rows[0]["rate"] = 50
        self.compare()
        self.rows[1]["rate"] = 89
        with self.assertRaises(SystemExit) as result:
            self.compare()
        self.assertEqual(result.exception.code, 2)

    def test_ttft_median(self):
        self.rows[0]["ttft"] = self.rows[1]["ttft"] = [.023]
        with self.assertRaises(SystemExit) as result:
            self.compare()
        self.assertEqual(result.exception.code, 2)


if __name__ == "__main__":
    unittest.main()

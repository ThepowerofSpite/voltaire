# SPDX-License-Identifier: AGPL-3.0-only
"""Check a Mistral check_vmm.py candidate log including engine stderr."""
from pathlib import Path
import sys


def verify(log):
    mib = 1 << 20
    events = [dict((k, int(v)) for k, v in (field.split("=") for field in line.split()[1:]))
              for line in log.splitlines() if line.startswith("[experts] ")]
    for card in (0, 1):
        rows = [row for row in events if row["card"] == card]
        assert rows and rows[0]["kv"] == 0 and rows[0]["records"] > 0, (card, rows)
        for row in rows:
            room = max(0, 2944*mib - max(row["kv"], 256*mib))
            assert row["extra"] == (room // (128*mib)) * (128*mib), row
            assert (row["extra"] > 0) == (row["records"] > 0), row
        partial = next(i for i, row in enumerate(rows)
                       if 0 < row["records"] < rows[0]["records"])
        full = next(i for i, row in enumerate(rows) if i > partial and row["extra"] == 0)
        # Another short request can already have arrived at restoration.
        assert full < len(rows)-1, rows
        assert all(rows[-1][k] == rows[0][k] for k in ("records", "extra")), rows
        print(f"GPU {card}: {rows[0]['records']} extra experts, "
              f"{rows[partial]['records']} at partial load, zero at full load, restored")
    assert "384K resize and cancellation beside decode matched" in log
    assert "match after reclaim, stable PID" in log


if __name__ == "__main__":
    verify(Path(sys.argv[1]).read_text())

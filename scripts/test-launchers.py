# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the actual launch command, adapters and model metadata with fake pipes."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from assets import ROOT, MUSE, DRAFT, QWEN, PLE

FAKE = """#!/usr/bin/env python3
import os, sys
from pathlib import Path
engine = Path(sys.argv[0]).name
assert 'EXPERIMENT' not in os.environ and 'VF_UNSET_ME' not in os.environ
if engine == 'muse':
    assert sys.argv[-1] == 'serve'
    assert os.environ['MUSE_ELASTIC_WINDOW'] == '1048576'
    assert os.environ['MUSE_CHAIN_OPT'] == '1'
    print('caps cancel join reject sample elastic voice', flush=True)
else:
    assert sys.argv[1] == '--serve'
    if engine == 'long':
        assert len(sys.argv) == 8 and sys.argv[-1] == '6'
        assert all(Path(p).is_file() for p in sys.argv[5:7])
        assert not any(k.startswith('VF_') for k in os.environ)
    elif engine == 'qwen':
        assert sys.argv[-3:] == ['6','7','1048576']
        assert os.environ['VF_KV_SHARED'] == '851968' and not os.environ['VF_SLOT_CAPS']
    else:
        assert sys.argv[-3:] == ['6','7','262144']
        assert len(os.environ['VF_SLOT_CAPS'].split(',')) == 6
    print('caps cancel join reject', flush=True)
for line in sys.stdin:
    pass
"""


def check(kind, weights):
    exe = weights / ("long" if kind == "mistral" else kind)
    exe.write_text(FAKE)
    exe.chmod(0o700)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [sys.executable, ROOT / "voltaire.py", kind, "--weights", weights,
           "--build", weights, "--port", str(port)]
    if kind == "muse":
        cmd.extend(["--window", "1048576"])
    url = f"http://127.0.0.1:{port}"
    with subprocess.Popen(cmd, cwd=weights, env=dict(os.environ, VF_UNSET_ME="1", EXPERIMENT="1")) as proc:
        try:
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    with urllib.request.urlopen(url + "/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(.1)
            else:
                raise AssertionError(f"{kind} failed to become ready")
            with urllib.request.urlopen(url + "/v1/models", timeout=3) as response:
                assert json.load(response)["data"][0]["id"]
            print(f"Launcher {kind} PASS")
        finally:
            proc.terminate()
            proc.wait(timeout=5)


with tempfile.TemporaryDirectory(prefix="model files ") as tmp:
    weights = Path(tmp)
    for file in [MUSE, DRAFT, QWEN, PLE, "model/embed_bf16/embed.bin", "model/spine.safetensors",
                 "model_vf/manifest_vf.json", *(f"codebooks/{i}.bin" for i in range(8))]:
        (weights / file).parent.mkdir(parents=True, exist_ok=True)
        (weights / file).touch()
    for kind in ("qwen", "qwen-fixed", "mistral", "muse"):
        check(kind, weights)

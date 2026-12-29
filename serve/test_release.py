# SPDX-License-Identifier: AGPL-3.0-only
"""Release regressions. No GPUs, cached profiles or live servers required."""
from contextlib import contextmanager
import hashlib
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys
import threading
import time

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backend_pipe
import server
from deploy.vmm_profiles import profile
from qwen4_vision_worker import PictureRing, ensure_pictures_file, PIC_BASE, PIC_DIM
from test_engine_switch import _req

GOOD = """import sys
print('caps cancel join', flush=True)
for line in sys.stdin:
    parts = line.split()
    if len(parts) > 3:
        print(parts[0], 1, flush=True)
        print(parts[0], 'end', flush=True)
"""
CHAT = dict(messages=[dict(role="user", content="hello")], max_tokens=2)


@contextmanager
def service(tmp_path):
    file = tmp_path / "fake.py"
    file.write_text(GOOD)
    def cfg(name, cmd):
        return dict(id=name, chat="mock_chat", engine_cmd=cmd, require_ready=True,
                    slot_caps="8k:coder,8k", draft_width=4, startup_timeout=2)
    mgr = server.EngineManager([
        cfg("working", [sys.executable, str(file)]),
        cfg("missing", [str(tmp_path / "absent")]),
        dict(cfg("bad-limit", [sys.executable, str(file)]), queue_size=-1),
        dict(cfg("bad-adapter", [sys.executable, str(file)]), chat="missing_adapter"),
        dict(cfg("bad-model", [sys.executable, str(file)]), required_files=[tmp_path / "missing.gguf"]),
        cfg("failed", [sys.executable, "-c", "raise SystemExit(1)"]),
    ])
    with ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as srv:
        srv.backend, srv.chat, srv.default_max_tokens, _ = mgr.start_initial()
        srv.engine_manager, srv.api_key = mgr, None
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            yield srv, f"http://127.0.0.1:{srv.server_port}"
        finally:
            srv.shutdown()
            srv.backend.shutdown()
            thread.join()


def test_switch_and_recovery(tmp_path):
    with service(tmp_path) as (srv, base):
        switch = base + "/v1/engine/switch"
        chat = base + "/v1/chat/completions"
        old = srv.backend
        assert _req(switch, "POST", {})[0] == 403
        srv.allow_switch = True
        for body in ({"draft_width": 0}, {"draft_width": True}, {"draft_width": 9},
                     {"profile": "missing"}, {"profile": "bad-limit"}, {"profile": "bad-model"},
                     {"profile": "bad-adapter"}, {"draft_width": 8, "slots": "9x8k"}):
            assert _req(switch, "POST", body)[0] == 400
            assert srv.backend is old and old.ready()
            assert _req(chat, "POST", CHAT)[0] == 200
        assert _req(switch, "POST", {"profile": "failed"})[0] == 503
        assert srv.engine_manager.active_id == "working"
        assert srv.backend is not old and srv.backend.layout_spec == "8k:coder,8k"
        assert _req(base + "/health")[0] == 200
        assert _req(chat, "POST", CHAT)[0] == 200
        with pytest.raises(server.ApiError, match="closed"):
            old.start("closed", [1], None, 1, [])


def test_failed_recovery_is_retryable(tmp_path):
    with service(tmp_path) as (srv, base):
        srv.allow_switch = True
        switch = base + "/v1/engine/switch"
        file = tmp_path / "fake.py"
        file.write_text("raise SystemExit(1)")
        assert _req(switch, "POST", {"profile": "failed"})[0] == 503
        assert _req(base + "/health")[0] == 503
        assert _req(base + "/v1/chat/completions", "POST", CHAT)[0] == 503
        file.write_text(GOOD)
        assert _req(switch, "POST", {"profile": "working"})[0] == 200
        assert _req(base + "/v1/chat/completions", "POST", CHAT)[0] == 200


def test_picture_batch(tmp_path):
    path = tmp_path / "pics"
    path.touch(mode=0o644)
    ring = PictureRing(path, slots=1)
    try:
        assert path.stat().st_mode & 0o777 == 0o600
        with pytest.raises(BlockingIOError):
            ensure_pictures_file(path, 2)
        src = np.ones((1200, PIC_DIM), dtype=np.float32)
        assert ring.write_batch(src) == PIC_BASE
        with pytest.raises(ValueError):
            ring.write_batch(np.concatenate([src, src * 2]))
        assert np.all(ring._arr[:1200] == 1)
        assert ring.write_batch(np.concatenate([src[:600] * 2, src[:600] * 3])) == PIC_BASE
        assert np.all(ring._arr[:600] == 2) and np.all(ring._arr[600:1200] == 3)
    finally:
        ring.close()
    alias = tmp_path / "alias"
    alias.symlink_to(path)
    with pytest.raises(OSError):
        ensure_pictures_file(alias)


def test_vision_cancellation(tmp_path):
    # Keep one slot busy and verify both queued cancellation and delayed acknowledgement.
    class Image(list):
        mrope_meta = "mrope 0 1 0 1 1"
    fake = tmp_path / "slow.py"
    fake.write_text("""import sys, time
print('caps cancel join vision', flush=True)
for line in sys.stdin:
    p = line.split()
    if len(p) > 3 and p[1].isdigit():
        time.sleep(.3)
        print('0 end cancel', flush=True)
""")
    be = backend_pipe.PipeBackend([sys.executable, str(fake)], batch_size=1)
    def wait(cond):
        end = time.monotonic() + 3
        while not cond() and time.monotonic() < end:
            time.sleep(.005)
        assert cond()
    try:
        assert be.wait_caps(2)
        first = be.start("first", [1], None, 1, [])
        wait(lambda: bool(be._active_slots))
        queued = be.start("queued", Image([PIC_BASE]), None, 1, [])
        assert be.vision_busy()
        be.cancel("queued")
        assert not be.vision_busy()
        wait(lambda: not be._active_slots)
        live = be.start("live", Image([PIC_BASE]), None, 1, [])
        wait(lambda: bool(be._active_slots))
        be.cancel("live")
        assert be.vision_busy()
        wait(lambda: not be.vision_busy())
    finally:
        be.shutdown()


def test_profiles(tmp_path):
    for kind, tail in (("qwen", ["6", "7", "1048576"]), ("qwen-fixed", ["6", "7", "262144"])):
        cfg = profile(kind, tmp_path, tmp_path, tmp_path)["profiles"][0]
        cmd = cfg["engine_cmd"]
        if "slot_caps" in cfg:
            caps, _ = backend_pipe.parse_slot_layout(cfg["slot_caps"])
            cmd = backend_pipe.rewrite_serve_cmd(cmd, len(caps), max(caps), cfg["draft_width"])
        assert cmd[-3:] == tail
    cfg = profile("mistral", tmp_path, tmp_path, tmp_path)["profiles"][0]
    assert cfg["engine_cmd"][-1] == "6"
    assert [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in cfg["engine_cmd"][5:7]] == [
        "99b95fa29eced964ecc2ec49c72a43263cd492baa66bc30b85c36431b05db780",
        "71e23e6c7fc496e9b0a1820a05bff359c60f6105c455b363bde97df8bfed7fde"]


def test_listener_guards():
    for options in (["--host", "0.0.0.0"], ["--host", "0.0.0.0", "--api-key-file", "unused", "--allow-switch"]):
        with pytest.raises(SystemExit) as error:
            server.main(options)
        assert error.value.code == 2

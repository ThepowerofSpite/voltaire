# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise shared/solo transitions with real HTTP and small fake pipe engines."""
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys
import threading
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server
from agent_pool import AgentPool
from test_engine_switch import _req


def test_demand_not_ceiling():
    manager = server.EngineManager([dict(id="q", slot_caps="6x128k", draft_width=7)])
    pool = AgentPool(manager, [{"profile": "q", "slots": s}
                               for s in ["6x128k", "256k+5x128k", "512k+5x64k", "1024k"]], server.ApiError)
    k = 1024
    assert pool.plan({"max_context": 1024*k}, 50, 16000)[0].caps == (128*k,) * 6
    assert pool.plan({}, 128*k-10, 6)[0].caps[0] == 256*k
    assert pool.plan({"cache_peers": [192*k]}, 42, 4096)[0].caps[0] == 256*k
    assert pool.plan({"cache_peers": [128*k]}, 600*k, 16384)[0].caps == (1024*k,)
    assert pool.plan({"shared_context": 64*k}, 70*k, 16000)[2] == 16000
    assert pool.plan({"max_context": 64*k}, 63*k, 4000)[2] == k
    assert pool.plan({}, 1024*k-21, 100)[2] == 16
    for data in ({"max_context": 50}, {"max_context": True}, {"cache_peers": [0]}):
        with pytest.raises(server.ApiError):
            pool.plan(data, 50, 100)


@pytest.mark.parametrize("fixed", [False, True])
def test_growth_shrink_and_queue(tmp_path, fixed):
    fake = tmp_path / "engine.py"
    fake.write_text("""import sys, time
print('caps cancel join', flush=True)
for line in sys.stdin:
    t = line.split()
    if len(t) > 3 and t[0].isdigit():
        time.sleep(0.15)
        print(t[0], 100, flush=True)
        print(t[0], 'end', flush=True)
""")
    cfg = dict(chat="mock_chat", engine_cmd=[sys.executable, str(fake)], batch_window=0.005, max_tokens=16)
    if fixed:
        profiles = [dict(cfg, id="many", max_positions=32, batch_size=3),
                    dict(cfg, id="solo", max_positions=128, batch_size=1)]
        layouts = [{"profile": "many"}, {"profile": "solo"}]
    else:
        profiles = [dict(cfg, id="many", slot_caps="3x32")]
        layouts = [{"profile": "many", "slots": s} for s in ("3x32", "128")]
    mgr = server.EngineManager(profiles)
    with ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as srv:
        srv.backend, srv.chat, srv.default_max_tokens, _ = mgr.start_initial()
        pool = srv.agent_pool = AgentPool(mgr, layouts, server.ApiError)
        srv.allow_switch = True
        srv.engine_manager, srv.api_key, srv.fit_answers = mgr, None, True
        base = f"http://127.0.0.1:{srv.server_port}/v1/"
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        def turn(n, **kw):
            data = dict(messages=[dict(role="user", content="abc")]*n, max_tokens=4, **kw)
            return _req(base+"chat/completions", "POST", data)
        def until(cond):
            deadline = time.monotonic()+3
            while not cond() and time.monotonic() < deadline:
                time.sleep(.005)
            assert cond()
        try:
            assert _req(base+"models")[1]["data"][0]["context_length"] == 128
            assert turn(5, max_context=5)[0] == 400
            assert not pool.running and not pool.waiting
            with ThreadPoolExecutor(max_workers=4) as threads:
                a = threads.submit(turn, 4, max_context=128)
                b = threads.submit(turn, 8, max_context=16)
                until(lambda: len(pool.running) == 2)
                old = srv.backend
                assert old.slot_caps == [32]*3
                c = threads.submit(turn, 91, shared_context=32)
                until(lambda: len(pool.waiting) == 1)
                assert srv.backend is old
                assert _req(base+"engine/switch", "POST", dict(force=True, slots="128"))[0] == 409
                assert a.result()[0] == b.result()[0] == 200
                assert c.result()[1]["usage"]["prompt_tokens"] == 91
                assert srv.backend.slot_caps == [128]
                assert turn(5, max_context=128)[0] == 200
                assert srv.backend.slot_caps == [32]*3
                # The client may have read the final byte just before the HTTP finally block.
                until(lambda: not pool.running and not pool.waiting)
        finally:
            srv.shutdown()
            thread.join()
            srv.backend.shutdown()


def test_vmm_growth_does_not_reload_or_overcommit():
    from types import SimpleNamespace
    from unittest.mock import Mock

    k = 1024
    cfg = dict(id="vmm", max_positions=1024*k, batch_size=3, kv_pool_tokens=792*k)
    mgr = server.EngineManager([cfg])
    mgr.switch = Mock(side_effect=AssertionError("no restart during resize"))
    pool = AgentPool(mgr, [{"profile":"vmm"}], server.ApiError)
    srv = SimpleNamespace(agent_pool=pool, backend=SimpleNamespace(slot_caps=[1024*k]*3,active=lambda:0))
    assert pool.metadata()["cache_pool_tokens"] == 792*k
    assert pool.fits([256*k]*3)
    assert not pool.fits([256*k,264*k,256*k])
    assert not pool.fits([1]*4)
    def turn(prompt):
        return pool.acquire(srv, {}, prompt, 1024, None)[0]
    first, second = turn(128*k), turn(96*k)
    with ThreadPoolExecutor(2) as workers:
        large = workers.submit(turn, 950*k)
        with pool.condition:
            assert pool.condition.wait_for(lambda:len(pool.waiting)==1,timeout=1)
        pool.release(first)
        assert not large.done()
        pool.release(second)
        ticket = large.result(2)
        helper = workers.submit(turn, 16*k)
        assert not helper.done()
        pool.release(ticket)
        pool.release(helper.result(2))
    assert not pool.waiting and not pool.running
    mgr.switch.assert_not_called()


def test_native_service_metadata_and_manual_profile(tmp_path):
    """The client must see the pool budget even while every lane can address 1M."""
    fake = tmp_path / "echo.py"
    fake.write_text("""import sys
print('caps cancel join', flush=True)
for line in sys.stdin:
    t = line.split()
    if len(t)>3:
        print(t[0], 100, flush=True)
        print(t[0], 'end', flush=True)
""")
    profiles = [
        dict(id="live", chat="mock_chat", engine_cmd=[sys.executable,str(fake)], batch_size=6,
             max_positions=1048576, draft_width=7, kv_pool_tokens=832*1024, batch_window=.002),
        dict(id="manual", backend="mock", chat="mock_chat", slot_caps="2x64k")]
    mgr = server.EngineManager(profiles)
    with ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as srv:
        srv.backend, srv.chat, srv.default_max_tokens, _ = mgr.start_initial()
        srv.agent_pool = AgentPool(mgr, [{"profile":"live"}], server.ApiError)
        srv.allow_switch = True
        srv.engine_manager, srv.api_key, srv.fit_answers = mgr, None, True
        base = f"http://127.0.0.1:{srv.server_port}/v1/"
        thread = threading.Thread(target=srv.serve_forever,daemon=True)
        thread.start()
        try:
            row = _req(base+"models")[1]["data"][0]
            assert row["cache_pool_tokens"] == 832*1024 and row["cache_block_tokens"] == 8192
            assert row["context_length"] == 1048576 and len(row["slots"]) == 6
            assert "vram_est_mib" not in row
            pid = srv.backend._proc.pid
            for grant in [1024, 1048576, 128*1024, 65536]:
                status, data = _req(base+"chat/completions","POST",dict(
                    messages=[dict(role="user",content="hello")],max_tokens=grant))
                assert status == 200 and data["usage"]["completion_tokens"] == 1
                assert srv.backend._proc.pid == pid
            assert _req(base+"engine/switch","POST",dict(slots="1x128k"))[0] == 400
            assert srv.backend._proc.pid == pid
            assert _req(base+"engine/switch","POST",dict(profile="manual"))[0] == 200
            assert srv.agent_pool is None
            assert _req(base+"engine/switch","POST",dict(profile="live"))[0] == 200
            assert srv.agent_pool.shared == 832*1024
        finally:
            srv.shutdown()
            thread.join()
            if hasattr(srv.backend,"shutdown"):
                srv.backend.shutdown()


def test_device_specific_environment(tmp_path):
    from deploy.vmm_profiles import profile

    # Mistral's long-session binary explicitly rejects every VF_ switch.
    def config(kind):
        return profile(kind, tmp_path, tmp_path, tmp_path)["profiles"][0]

    m = config("mistral")
    assert not any(k.startswith("VF_") for k in m["env"])
    assert m["batch_size"] == 3 and m["max_positions"] == 1048576
    q = config("qwen")
    assert "slot_caps" not in q and q["engine_cmd"][-3:] == ["6", "7", "1048576"]
    assert q["env"]["VF_KV_SHARED"] == str(q["kv_pool_tokens"])

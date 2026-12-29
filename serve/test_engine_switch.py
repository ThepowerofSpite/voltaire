#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Unit tests for hot-swappable engine profiles, dynamic /slots, VRAM checks, and role-reserved routing."""
import json
import os
import stat
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import backend_pipe
import server


def _req(url, method="GET", body=None):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    r = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(r, timeout=5) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_layout_parsers():
    caps, roles = backend_pipe.parse_slot_layout("1x256k:architect+2x128k:coder+1x64k:reviewer+1x64k+1x32k")
    assert caps == [262144, 131072, 131072, 65536, 65536, 32768]
    assert roles == ["architect", "coder", "coder", "reviewer", "", ""]
    assert backend_pipe.format_slot_layout(caps, roles) == "256k:architect,128k:coder,128k:coder,64k:reviewer,64k,32k"

    caps2, roles2 = backend_pipe.parse_slot_layout("8x128k")
    assert caps2 == [131072] * 8 and roles2 == [""] * 8

    cmd = "/path/vfdecode-serve --serve /m/model /m/ple 6 7 262144"
    rewritten = backend_pipe.rewrite_serve_cmd(cmd, 8, 131072, draft_width=4)
    assert rewritten.endswith(" 8 4 131072"), rewritten
    print("PASS layout parser, formatter, and serve cmd rewriter")


def test_role_reserved_routing():
    """Verify PipeBackend enforces named-role reservations + shared-pool fallback."""
    with tempfile.TemporaryDirectory() as td:
        fake = Path(td) / "fake_role_engine.py"
        fake.write_text(
            "#!/usr/bin/env python3\n"
            "import sys, time\n"
            "print('caps cancel join', flush=True)\n"
            "for line in sys.stdin:\n"
            "    s = line.strip()\n"
            "    if not s: continue\n"
            "    parts = s.split()\n"
            "    if len(parts) >= 4 and parts[0].isdigit():\n"
            "        slot = int(parts[0])\n"
            "        # Echo slot id as first token so caller verifies exact slot assignment!\n"
            "        time.sleep(0.08)\n"
            "        print(f'{slot} {100 + slot}', flush=True)\n"
            "        print(f'{slot} end', flush=True)\n"
        )
        os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
        be = backend_pipe.PipeBackend(
            f"{sys.executable} {fake}",
            slot_caps="256k:architect,128k:coder,64k",
            batch_window=0.02,
            draft_width=4,
        )
        try:
            deadline = time.monotonic() + 5.0
            while not be.join_announced and time.monotonic() < deadline:
                time.sleep(0.05)
            assert be.slot_roles == ["architect", "coder", ""]
            # Unlabeled request cannot exceed 64k (256k & 128k are reserved!)
            assert be.allows_positions(100, 16, role="") is True
            assert be.allows_positions(70000, 16, role="") is False
            assert be.allows_positions(70000, 16, role="coder") is True
            assert be.allows_positions(200000, 16, role="coder") is False
            assert be.allows_positions(200000, 16, role="architect") is True

            # Unlabeled request MUST land in slot 2 (64k), never stealing slot 0 or 1!
            t_shared = list(be.start("c_shared", [1, 2, 3], None, 4, [], role=""))
            assert t_shared == [102], f"unlabeled stole reserved slot: {t_shared}"

            # Architect lands in slot 0 (256k:architect), coder lands in slot 1 (128k:coder)
            t_arch = list(be.start("c_arch", [1, 2, 3], None, 4, [], role="architect"))
            t_code = list(be.start("c_code", [1, 2, 3], None, 4, [], role="coder"))
            assert t_arch == [100], f"architect expected slot 0, got {t_arch}"
            assert t_code == [101], f"coder expected slot 1, got {t_code}"

            # 2 concurrent coder requests: first takes slot 1 (coder), second spills to slot 2 (shared),
            # neither ever touches slot 0 (architect)!
            res = {}
            def run_one(cid, role):
                res[cid] = list(be.start(cid, [1, 2, 3], None, 4, [], role=role))
            ths = [
                threading.Thread(target=run_one, args=("c1", "coder")),
                threading.Thread(target=run_one, args=("c2", "coder")),
            ]
            for th in ths: th.start()
            for th in ths: th.join()
            got_slots = sorted([res["c1"][0] - 100, res["c2"][0] - 100])
            assert got_slots == [1, 2], f"expected coder + shared fallback [1, 2], got {got_slots}"
            print("PASS PipeBackend role reservation & shared-pool fallback")
        finally:
            be.shutdown()


def test_one_million_context():
    # Seven layers at K4/V4 save 896 MiB per card at 1M.
    cfg = dict(id="q4ks-1m", backend="mock", chat="mock_chat",
               model_id="Qwen4-35B", slot_caps="1024k", kv_mib_per_k=4.396,
               vram_budget_mib=15600, vram_base_mib=10850)
    mgr = server.EngineManager([cfg])
    backend, *_ = mgr.start_initial()
    assert backend.slot_caps == [1048576]
    info = mgr.vram_info(backend)
    assert info["vram_est_mib"] == mgr._check_vram(cfg, [1048576], False)
    assert backend_pipe.estimate_vram_mib([1048576]) > 15600 > info["vram_est_mib"]
    try:
        mgr._check_vram(cfg, [1048576, 131072], False)
    except server.ApiError:
        pass
    else:
        raise AssertionError("oversubscribed layout admitted")
    print("PASS single 1M context with mixed KV")

def test_server_profiles_slots_and_vram():
    profiles = [
        {
            "id": "q4ks",
            "name": "Qwen4 ISTA Q4_K_S",
            "description": "Fast daily driver",
            "backend": "mock",
            "chat": "mock_chat",
            "model_id": "Qwen4-35B-ISTA-Q4_K_S",
            "slot_caps": "256k:architect,128k:coder,128k:coder,64k:reviewer,64k,32k",
            "draft_width": 7,
            "max_tokens": 256,
            "vram_base_mib": 10850,
            "vram_budget_mib": 15600,
        },
        {
            "id": "lamq",
            "name": "Qwen4 LookAtMyQuant",
            "description": "High-capacity / BF16 PLE",
            "backend": "mock",
            "chat": "mock_chat",
            "model_id": "Qwen4-35B-LookAtMyQuant",
            "slot_caps": "256k:architect,256k:researcher,128k:coder,128k:coder,64k:reviewer,64k",
            "draft_width": 4,
            "max_tokens": 512,
            "vram_base_mib": 8680,
            "vram_budget_mib": 15600,
        },
    ]
    mgr = server.EngineManager(profiles, default_id="q4ks")
    backend, chat, max_toks, _ = mgr.start_initial()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    srv.chat = chat
    srv.backend = backend
    srv.api_key = None
    srv.default_max_tokens = max_toks
    srv.allow_switch = True
    srv.engine_manager = mgr
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    try:
        # 1. /v1/models advertises engine_profiles, slot_layout, slot_roles, vram_est_mib
        st, j = _req(f"{base}/v1/models")
        assert st == 200
        m0 = j["data"][0]
        assert m0["engine_profile"] == "q4ks"
        assert m0["slot_layout"] == "256k:architect,128k:coder,128k:coder,64k:reviewer,64k,32k"
        assert [r["role"] for r in m0["slot_roles"]] == ["architect", "coder", "reviewer", "shared"]
        assert 14500 < m0["vram_est_mib"] < 15100
        print("PASS /v1/models advertises engine_profiles, slot_roles, layout & VRAM")

        # 2. 16 GB V100 VRAM guardrail blocks 8x128k on q4ks and recommends lamq!
        st, j = _req(f"{base}/v1/engine/switch", "POST", {"slot_caps": "8x128k"})
        assert st == 400 and j["error"]["type"] == "vram_budget_exceeded"
        assert "lamq" in j["error"]["message"]
        print("PASS 16 GB V100 VRAM guardrail blocks 8x128k on q4ks & recommends lamq")

        # 3. 6x128k fits on q4ks!
        st, j = _req(f"{base}/v1/engine/switch", "POST", {"slot_caps": "6x128k"})
        assert st == 200 and j["switched"] is True and j["active"] == "q4ks"
        assert j["slot_layout"] == "128k,128k,128k,128k,128k,128k"
        print("PASS dynamic /slots 6x128k on q4ks")

        # 4. Switch to lamq + 8x128k in ONE call!
        st, j = _req(f"{base}/v1/engine/switch", "POST", {"profile": "lamq", "slot_caps": "8x128k"})
        assert st == 200 and j["switched"] is True and j["active"] == "lamq"
        assert len(j["slots"]) == 8 and j["vram_est_mib"] < 15000
        print("PASS combined switch to lamq + 8x128k")

        # 5. Reconfigure custom role layout on lamq
        st, j = _req(f"{base}/v1/engine/switch", "POST", {
            "slot_caps": "1x256k:architect+2x128k:coder+1x64k:reviewer+2x64k"
        })
        assert st == 200 and j["switched"] is True
        assert [r["role"] for r in j["slot_roles"]] == ["architect", "coder", "reviewer", "shared"]
        print("PASS custom role layout reconfiguration")

        # 6. Chat completion with slot_role succeeds
        st, j = _req(f"{base}/v1/chat/completions", "POST", {
            "model": "Qwen4-35B-LookAtMyQuant",
            "slot_role": "architect",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
        })
        assert st == 200 and j["choices"][0]["message"]["content"]
        print("PASS chat completion with slot_role")

        # 7. Busy protection (409) + force override
        srv.backend.active = lambda: 2
        st, j = _req(f"{base}/v1/engine/switch", "POST", {"profile": "q4ks"})
        assert st == 409
        st, j = _req(f"{base}/v1/engine/switch", "POST", {"profile": "q4ks", "force": True})
        assert st == 200 and j["active"] == "q4ks"
        print("PASS 409 busy protection + force override")
    finally:
        srv.shutdown()


def test_prefix_affinity_routing():
    """Verify PipeBackend routes returning conversations to their warm prefix slot."""
    with tempfile.TemporaryDirectory() as td:
        fake = Path(td) / "fake_prefix_engine.py"
        fake.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "print('caps cancel join prefix', flush=True)\n"
            "for line in sys.stdin:\n"
            "    s = line.strip()\n"
            "    if not s: continue\n"
            "    parts = s.split()\n"
            "    if len(parts) >= 4 and parts[0].isdigit():\n"
            "        slot = int(parts[0])\n"
            "        print(f'{slot} {200 + slot}', flush=True)\n"
            "        print(f'{slot} end', flush=True)\n"
        )
        os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
        be = backend_pipe.PipeBackend(
            f"{sys.executable} {fake}",
            slot_caps="128k:coder,128k:coder,64k",
            batch_window=0.01,
            draft_width=4,
        )
        try:
            deadline = time.monotonic() + 5.0
            while not be.prefix_announced and time.monotonic() < deadline:
                time.sleep(0.05)
            assert be.prefix_announced is True
            # Coder A runs first -> gets cold slot 0
            s_a1 = list(be.start("a1", [10, 20, 30, 40], None, 4, [], role="coder"))
            assert s_a1 == [200], f"expected slot 0, got {s_a1}"
            # Coder B (brand new prompt) -> must pick COLD slot 1 instead of evicting Coder A on slot 0!
            s_b1 = list(be.start("b1", [99, 88, 77, 66], None, 4, [], role="coder"))
            assert s_b1 == [201], f"expected cold slot 1, got {s_b1}"
            # Coder B Turn 2 (extends [99,88,77,66]) -> must route right back to warm slot 1!
            s_b2 = list(be.start("b2", [99, 88, 77, 66, 55, 44], None, 4, [], role="coder"))
            assert s_b2 == [201], f"expected warm slot 1 for Coder B, got {s_b2}"
            # Coder A Turn 2 (extends [10,20,30,40]) -> must route right back to warm slot 0!
            s_a2 = list(be.start("a2", [10, 20, 30, 40, 50, 60], None, 4, [], role="coder"))
            assert s_a2 == [200], f"expected warm slot 0 for Coder A, got {s_a2}"
            assert be.prefix_hits == 2 and be.prefix_reused_tokens == 8, (be.prefix_hits, be.prefix_reused_tokens)
            print("PASS PipeBackend warm-slot prefix affinity routing")
        finally:
            be.shutdown()


def main():
    test_layout_parsers()
    test_one_million_context()
    test_role_reserved_routing()
    test_prefix_affinity_routing()
    test_server_profiles_slots_and_vram()
    print("TEST_ENGINE_SWITCH PASS")


if __name__ == "__main__":
    main()

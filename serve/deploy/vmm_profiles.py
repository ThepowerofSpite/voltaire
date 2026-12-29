# SPDX-License-Identifier: AGPL-3.0-only
"""Generate standalone profiles from the selected engine and model directory."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXED = "256k:architect,128k:coder,128k:coder,64k:reviewer,64k,32k"


def priorities(directory):
    tables = json.loads((ROOT / "models/mistral5/hot_wide256_cut40.json").read_text())
    files = []
    for stage in (0, 1):
        rows = tables[f"stage{stage}"]
        if any(int(layer >= 40) != stage for layer, _ in rows):
            raise ValueError("priority list does not match cut 40")
        path = directory / f"priority{stage}"
        path.write_text("".join(f"{layer} {expert}\n" for layer, expert in rows))
        files.append(path)
    return files


def profile(kind, build, weights, directory, head=False):
    from scripts.assets import QWEN, PLE
    fixed = kind == "qwen-fixed"
    cfg = dict(id=kind, backend="pipe", require_ready=True, max_tokens=16384,
               max_positions=262144 if fixed else 1048576, batch_window=0.01)
    if kind in ("qwen", "qwen-fixed"):
        env = json.loads((ROOT / "models/qwen4/engine/defaults.json").read_text())
        cmd = [build / kind, "--serve", weights / QWEN, weights / PLE, 6, 7, cfg["max_positions"]]
        required = [weights / QWEN, weights / PLE]
        cfg.update(chat="chat_qwen4", model_id="Qwen4-35B-ISTA-Q4_K_S", batch_size=6,
                   draft_width=7, env=env)
        if fixed:
            cfg.update(slot_caps=FIXED, vram_base_mib=10850, vram_budget_mib=15600)
        else:
            cfg.update(kv_pool_tokens=832 * 1024)
            env.update(VF_KV_SHARED=str(cfg["kv_pool_tokens"]), VF_SLOT_CAPS="")
    elif kind == "mistral":
        cmd = [build / "long", "--serve", weights / "model", weights / "model_vf",
               weights / "codebooks", *priorities(directory), 6]
        required = [weights / f for f in ("model/embed_bf16/embed.bin", "model/spine.safetensors",
                                         "model_vf/manifest_vf.json")]
        required.extend(weights / f"codebooks/{i}.bin" for i in range(8))
        if head:
            required.extend([weights / "mtp/w/lm6.f32", weights / "mtp/mtp_rtr2/experts.bin"])
            cmd.extend(["--head", weights / "mtp/w", weights / "mtp/mtp_rtr2/experts.bin"])
        cfg.update(chat="chat_mistral", batch_size=3, kv_pool_tokens=792 * 1024,
                   require_end_reason=True, env={"CUDA_MODULE_LOADING": "EAGER"})
    else:
        raise ValueError(f"unknown engine {kind!r}")
    cfg["required_files"] = list(map(str, required))
    cfg["engine_cmd"] = list(map(str, cmd))
    doc = dict(default=kind, profiles=[cfg])
    if not fixed:
        doc["cache_layouts"] = [dict(profile=kind)]
    return doc

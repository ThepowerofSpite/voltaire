#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Start a single Voltaire engine on a dedicated GPU pair."""
import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile

from scripts.assets import ASSETS, DEST, DRAFT, MUSE, ROOT, check
from serve.deploy.vmm_profiles import profile


def clean_environment():
    for name in list(os.environ):
        if name.startswith(("VF_", "MUSE_")) or name == "EXPERIMENT":
            del os.environ[name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["qwen", "qwen-fixed", "mistral", "muse"])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--api-key-file")
    parser.add_argument("--head", action="store_true", help="enable prepared Mistral MTP weights")
    parser.add_argument("--window", type=int, choices=(131072, 262144, 1048576), help="Muse context")
    parser.add_argument("--export-profile", type=Path, help="write Qwen or Mistral configuration and exit")
    a = parser.parse_args()
    if a.head and a.engine != "mistral":
        parser.error("--head requires mistral")
    if a.window and a.engine != "muse":
        parser.error("--window requires muse")
    if a.export_profile and a.engine == "muse":
        parser.error("Muse uses its own server options")
    common = ["--host", a.host, "--port", str(a.port), "--fit-answers"]
    if a.api_key_file:
        common.extend(["--api-key-file", a.api_key_file])
    weights, build = a.weights.resolve(), a.build.resolve()
    clean_environment()
    muse = a.engine == "muse"
    if not a.export_profile:
        import hashlib
        kind = a.engine.split("-")[0]
        for name, expected in ASSETS[kind].items():
            path = ROOT / DEST[kind] / name
            if not path.is_file():
                parser.error(f"missing {name}, run scripts/assets.py {kind} --from-dir DIR")
            check(name, hashlib.sha256(path.read_bytes()).hexdigest(), expected)
    sys.path.insert(0, str(ROOT / ("muse/serve" if muse else "serve")))
    import server
    if muse:
        window = str(a.window or 131072)
        os.environ.update(json.loads((ROOT / "models/muse/defaults.json").read_text()))
        os.environ.update(MUSE_ELASTIC="1", MUSE_ELASTIC_WINDOW=window)
        cmd = [build / "muse", weights / MUSE, "-", weights / DRAFT, "serve"]
        for path in (cmd[0], cmd[1], cmd[3]):
            if not path.is_file():
                parser.error(f"missing {path}")
        return server.main(common + [
            "--backend", "pipe", "--chat", "chat_muse", "--pipe-batch-size", "4",
            "--pipe-announces", "--pipe-samples", "--pipe-max-positions", window,
            "--max-tokens", "32000", "--engine-cmd", shlex.join(map(str, cmd))])
    with tempfile.TemporaryDirectory(prefix="voltaire-") as tmp:
        directory = (a.export_profile or Path(tmp)).resolve()
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        doc = profile(a.engine, build, weights, directory, a.head)
        path = directory / f"{a.engine}.json"
        path.write_text(json.dumps(doc, indent=2) + "\n")
        if a.export_profile:
            print(path)
            return
        return server.main(common + ["--profiles", str(path)])


if __name__ == "__main__":
    sys.exit(main())

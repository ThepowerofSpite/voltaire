#!/usr/bin/env python3 -I
# SPDX-License-Identifier: AGPL-3.0-only
"""Verify converted expert files against manifest_vf.json.

Checks per file: exists, size == manifest bytes, sha256 == manifest sha256,
bytes == 512 * record_bytes, and record_bytes matches the checkpoint index
(from gen_index.py's manifest data, re-derived here from rate_x100 via the
same _layout arithmetic). Stdlib only; run with python3 -I.
"""
import hashlib
import json
import os
import sys

if len(sys.argv) != 2:
    raise SystemExit("Usage: verify_vft.py VFT_DIR")
VF_DIR = sys.argv[1]
MANIFEST = os.path.join(VF_DIR, "manifest_vf.json")
N_EXPERTS = 512  # params.json num_experts; also manifest "experts" field

# rate name -> bits-per-weight x100, mirroring RATES in runtime_mlx/mistral5/__init__.py
RATES_X100 = {200: "rtr2", 225: "rtr2p25", 250: "rtr2p5", 275: "rtr2p75",
              300: "rtr3", 350: "rtr3p5"}


def record_bytes(dim: int, inter: int, rate_x100: int) -> int:
    """Mirror of codecs._layout section sizes for rtr rates (I32 words)."""
    rate = rate_x100 / 100.0
    words1 = -(-int(dim * rate) // 32)  # ceil
    words2 = -(-int(inter * rate) // 32)
    return inter * 4 * words1 + inter * 2 + dim * 4 * words2 + dim * 2


def main() -> int:
    with open(MANIFEST, "rb") as f:
        man = json.load(f)
    assert man.get("format") == "voltaflow-tiled-rtr-v1", man.get("format")
    experts = man.get("experts")
    latent, hidden = man.get("latent"), man.get("hidden")
    files = man["files"]
    print(f"manifest_vf: {len(files)} files, experts={experts}, latent={latent}, "
          f"hidden={hidden}, record_alignment={man.get('record_alignment')}")
    if experts != N_EXPERTS:
        print(f"FAIL experts {experts} != {N_EXPERTS}")
        return 1

    bad = 0
    for name in sorted(files):
        info = files[name]
        layer = info["layer"]
        rb = info["record_bytes"]
        path = os.path.join(VF_DIR, name)
        # record arithmetic against the rate, independent of the file
        want_rb = record_bytes(latent, hidden, info["rate_x100"])
        if rb != want_rb:
            print(f"FAIL {name}: record_bytes {rb} != layout {want_rb} "
                  f"(rate {RATES_X100.get(info['rate_x100'], '?')})")
            bad += 1
            continue
        if info["bytes"] != N_EXPERTS * rb:
            print(f"FAIL {name}: bytes {info['bytes']} != 512*{rb}")
            bad += 1
            continue
        if not os.path.exists(path):
            print(f"MISSING {name}")
            bad += 1
            continue
        size = os.path.getsize(path)
        if size != info["bytes"]:
            print(f"FAIL {name}: size {size} != {info['bytes']}")
            bad += 1
            continue
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != info["sha256"]:
            print(f"FAIL {name}: sha256 {h.hexdigest()} != {info['sha256']}")
            bad += 1
            continue
        print(f"OK {name} layer {layer:02d} {size} B sha256 {h.hexdigest()[:16]}...")
    print(f"verify_vft: {len(files)} files, {bad} bad -> {'PASS' if bad == 0 else 'FAIL'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
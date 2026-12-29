#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Apply the audited SM70 cache hints. Keep software zero detection intact."""
from __future__ import annotations
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import os

ON = {"ef", "el", "stream", "attn_ef"}


def find_sections(blob: bytes) -> dict[str, tuple[int, int]]:
    table = struct.unpack_from("<Q", blob, 40)[0]
    step, n, shstr = struct.unpack_from("<HHH", blob, 58)
    nt = struct.unpack_from("<Q", blob, table + step * shstr + 24)[0]
    secs = {}
    for i in range(n):
        name, kind, flags, _, off, sz = struct.unpack_from("<IIQQQQ", blob, table + i * step)
        if kind == 1 and (flags & 4):
            sname = blob[nt + name : blob.index(0, nt + name)].decode()
            secs[sname] = (off, off + sz)
    return secs


def find_sm70_cubin(elf: bytes) -> tuple[int, int]:
    p = 0
    best = None
    while True:
        i = elf.find(b"\x50\xed\x55\xba", p)
        if i < 0:
            break
        magic, ver, hsz, fsz = struct.unpack_from("<IHHQ", elf, i)
        if fsz > 100_000:
            e = elf.find(b"\x7fELF", i + hsz, i + hsz + 256)
            if e >= 0:
                best = (e, i + hsz + fsz - e)
        p = i + 4
    if best is None:
        raise RuntimeError("Could not find uncompressed SM70 cubin in ELF!")
    return best


def patch_cubin(cubin: bytes) -> tuple[bytes, dict]:
    secs = find_sections(cubin)
    buf = bytearray(cubin)
    stats = {
        "many_ef": 0, "many_el": 0,
        "head_ef": 0, "head_el": 0,
        "pair_ef": 0, "pair_el": 0,
        "d64_ef": 0,  "d64_el": 0,
        "attn_ef": 0, "attn_zd": 0,
        "stream_ef": 0,
        "secs": [],
    }

    for sname, (s0, s1) in secs.items():
        if any(k in sname for k in ("k_many_chain", "k_head_chain_aff4", "affine_pair_chain", "k_draft64_chain")):
            key = ("head" if "k_head_chain_aff4" in sname
                   else "d64" if "k_draft64_chain" in sname
                   else "pair" if "affine_pair_chain" in sname
                   else "many")
            stats["secs"].append(sname)
            for off in range(s0, s1, 16):
                lo, hi = struct.unpack_from("<QQ", buf, off)
                if "k_many_chain_epi" in sname and (lo & 0xFFF) == 0x992:
                    break
                if (lo & 0xFFF) != 0x381:
                    continue
                guard = (lo >> 12) & 0xF
                if guard == 7:
                    if 'ef' not in ON: continue
                    hi = (hi & ~(7 << 20)) | (0 << 20)  # .EF
                    stats[f"{key}_ef"] += 1
                else:
                    if 'el' not in ON: continue
                    hi = (hi & ~(7 << 20)) | (2 << 20)  # .EL
                    stats[f"{key}_el"] += 1
                struct.pack_into("<QQ", buf, off, lo, hi)

        elif any(k in sname for k in ("k_top_chain", "d_top_chain", "k_top_odds_chain")):
            stats["secs"].append(sname)
            for off in range(s0, s1, 16):
                lo, hi = struct.unpack_from("<QQ", buf, off)
                if "k_many_chain_epi" in sname and (lo & 0xFFF) == 0x992:
                    break
                if (lo & 0xFFF) != 0x381 or 'stream' not in ON:
                    continue
                hi = (hi & ~(7 << 20)) | (0 << 20)  # .EF
                struct.pack_into("<QQ", buf, off, lo, hi)
                stats["stream_ef"] += 1

        elif "k_attn_chain" in sname or "k_attn_deferv_chain" in sname or "k_read_attn_chain" in sname:
            stats["secs"].append(sname)
            bar_cnt = 0
            need_bars = 2 if "k_attn_chain_g" in sname else 1
            for off in range(s0, s1, 16):
                lo, hi = struct.unpack_from("<QQ", buf, off)
                op = lo & 0xFFF
                if op == 0xB1D:
                    bar_cnt += 1
                elif (bar_cnt >= need_bars or "k_read_attn_chain" in sname) and op == 0x381:
                    if 'attn_ef' in ON and ("k_attn_chain" in sname or "k_attn_deferv_chain" in sname or ((lo >> 12) & 0xF) != 7):
                        hi = (hi & ~(7 << 20)) | (0 << 20)
                        struct.pack_into("<QQ", buf, off, lo, hi)
                        stats["attn_ef"] += 1

    return bytes(buf), stats


def main():
    if len(sys.argv) < 3:
        sys.exit("usage: patch_parts_v13.py IN_ELF OUT_ELF")
    inp, outp = Path(sys.argv[1]), Path(sys.argv[2])
    elf = bytearray(inp.read_bytes())
    c_off, c_len = find_sm70_cubin(bytes(elf))
    cubin = bytes(elf[c_off : c_off + c_len])
    patched, stats = patch_cubin(cubin)
    if len(patched) != len(cubin): raise RuntimeError("cubin size changed")

    nv = os.environ.get("NVDISASM") or shutil.which("nvdisasm")
    if not nv:
        sys.exit("set NVDISASM or add the CUDA toolkit to PATH")
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(patched); f.flush()
        r = subprocess.run([nv, "-c", f.name], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if r.returncode != 0:
            raise RuntimeError(f"nvdisasm audit FAILED:\n{r.stderr[:800]}")
        if ".ZD" in r.stdout or not all(stats[k] for k in ("many_ef", "many_el", "stream_ef", "attn_ef")):
            raise RuntimeError("Unexpected SM70 instruction mix or missing cache hints")
        print(f"SM70 audit passed, {len(stats['secs'])} sections, ZD=0")
    elf[c_off : c_off + c_len] = patched
    outp.write_bytes(bytes(elf))
    outp.chmod(0o700)
    print(f"Wrote patched ELF -> {outp}")


if __name__ == "__main__":
    main()

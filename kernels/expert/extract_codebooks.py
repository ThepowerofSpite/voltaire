# SPDX-License-Identifier: AGPL-3.0-only
"""Copy the raw tensor storages out of codebooks.pt without unpickling. usage: python3 -I extract_codebooks.py IN.pt OUTDIR
0 rtr2, 1 rtr2p25, 2 rtr2p5, 3 rtr2p75, 4 rtr3, 5 rtr3p5 (4096 FP16 each), 6 lm6 (64 FP16), 7 lm8 (256 FP16)."""
import pathlib, sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
out = pathlib.Path(sys.argv[2]); out.mkdir(exist_ok=True)
for n in z.namelist():
    if "/data/" in n:
        (out / (n.rsplit("/", 1)[1] + ".bin")).write_bytes(z.read(n))
print(sorted(p.name for p in out.iterdir()))

#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Out-of-process Qwen4 vision encoder worker (Muse see.cpp mmap pattern).

Runs as a separate subprocess
(uses Qwen4VisionCUDA in 'stream' or 'cpu' mode from vendor/lamq). Writes
FP32 [n_tokens, 2048] embeddings into the shared VF_PICTURES mmap ring file
and returns virtual token ranges (base_id >= 248320) + merged (h_m, w_m) grids.

Protocol (one JSON object per line on stdin -> one JSON object per line on stdout):
  stdin:  {"images": ["data:image/png;base64,..."], "public_only": true}
  stdout: {"ok": true, "images": [{"base_id": 248320, "n_tokens": 256, "h_m": 16, "w_m": 16}],
           "encode_ms": 48.2, "mode": "stream"}

Environment / CLI:
  --bundle DIR        Path to LAMQ vision bundle (e.g. 5.5bpw or bf16)
  --pictures FILE     Path to VF_PICTURES mmap backing file (created/resized if missing)
  --slots N           Number of 2048-row (16 MiB) slots in VF_PICTURES (default 16 = 256 MiB)
  --mode MODE         Vision mode: stream (default) | cpu | offload | auto
  --device DEV        Torch device: cuda:0 (default) | cpu
"""
from __future__ import annotations

import argparse
import json
import fcntl
import stat
import mmap
import os
import sys
import threading
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LAMQ_DIR = REPO_ROOT / "vendor" / "lamq"
if str(LAMQ_DIR) not in sys.path:
    sys.path.insert(0, str(LAMQ_DIR))

PIC_BASE = 248320
PIC_ROWS = 2048
PIC_DIM = 2048
SLOT_BYTES = PIC_ROWS * PIC_DIM * 4  # 16 MiB per slot


def _pictures_fd(path, slots):
    if not 1 <= slots <= 64:
        raise ValueError("expected 1 to 64 picture slots")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_CREAT, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid():
            raise ValueError("expected a private regular file")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.fchmod(fd, 0o600)
        os.ftruncate(fd, slots * SLOT_BYTES)
        return fd
    except BaseException:
        os.close(fd)
        raise


def ensure_pictures_file(path: Path, slots: int = 16) -> Path:
    os.close(_pictures_fd(path, slots))
    return path


class PictureRing:
    """Single-writer mmap ring for VF_PICTURES (FP32 [slots*2048, 2048])."""

    def __init__(self, path: Path, slots: int = 16):
        import numpy as np

        self.path = Path(path)
        self.slots = int(slots)
        self.total_rows = self.slots * PIC_ROWS
        self._fd = _pictures_fd(self.path, self.slots)
        self._mm = mmap.mmap(self._fd, self.slots * SLOT_BYTES, access=mmap.ACCESS_WRITE)
        self._arr = np.frombuffer(self._mm, dtype=np.float32).reshape(self.total_rows, PIC_DIM)
        self._cursor = 0  # row cursor (wraps cleanly, never splits one image across wrap)

    def write_batch(self, emb_f32) -> int:
        """Reserve and write all concatenated rows in a single contiguous range."""
        import numpy as np

        emb = np.ascontiguousarray(emb_f32, dtype=np.float32)
        if emb.ndim != 2 or emb.shape[1] != PIC_DIM:
            raise ValueError(f"expected [N, {PIC_DIM}] embeddings, got {emb.shape}")
        n = int(emb.shape[0])
        if n <= 0 or n > self.total_rows:
            raise ValueError(f"image token count {n} exceeds ring capacity {self.total_rows}")
        if self._cursor + n > self.total_rows:
            self._cursor = 0
        start = self._cursor
        self._arr[start : start + n] = emb
        self._cursor = (start + n) % self.total_rows
        return PIC_BASE + start

    def flush(self) -> None:
        self._mm.flush()

    def close(self) -> None:
        self._arr = None
        try:
            self._mm.close()
        finally:
            os.close(self._fd)


def run_synthetic_worker(args) -> int:
    """Zero-dependency synthetic vision worker for E2E mmap + 3D mRoPE pipeline smoke tests."""
    import hashlib
    import math
    import struct

    pic_path = Path(args.pictures)
    total_rows = int(args.slots) * PIC_ROWS
    fd = _pictures_fd(pic_path, args.slots)
    mm = mmap.mmap(fd, int(args.slots) * SLOT_BYTES, access=mmap.ACCESS_WRITE)
    cursor = 0
    print(
        f"[vision-worker] ready mode=synthetic pictures={args.pictures} slots={args.slots}",
        file=sys.stderr,
        flush=True,
    )
    try:
        for raw in sys.stdin:
            raw = raw.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw)
                sources = req.get("images") or []
                if not isinstance(sources, list) or not sources:
                    raise ValueError("images must be a non-empty list")
                if len(sources) > 64 or 4 * len(sources) > total_rows:
                    raise ValueError("too many images for the picture buffer")
                if cursor + 4 * len(sources) > total_rows:
                    cursor = 0
                out_imgs = []
                for src in sources:
                    h_m, w_m = 2, 2
                    n_tok = h_m * w_m
                    seed = int(hashlib.sha256(str(src).encode()).hexdigest()[:8], 16)
                    buf = bytearray(n_tok * PIC_DIM * 4)
                    for r_i in range(n_tok):
                        for c_i in range(PIC_DIM):
                            v = math.sin(((seed + r_i * 31 + c_i) & 0xFFFF) * 0.01) * 0.05
                            struct.pack_into("<f", buf, (r_i * PIC_DIM + c_i) * 4, v)
                    off = cursor * PIC_DIM * 4
                    mm[off : off + len(buf)] = buf
                    out_imgs.append({
                        "base_id": int(PIC_BASE + cursor),
                        "n_tokens": int(n_tok),
                        "h_m": int(h_m),
                        "w_m": int(w_m),
                    })
                    cursor = (cursor + n_tok) % total_rows
                mm.flush()
                resp = {"ok": True, "images": out_imgs, "encode_ms": 0.5, "mode": "synthetic", "resident_bytes": 0}
            except Exception as exc:
                resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    finally:
        mm.close()
        os.close(fd)
    return 0


def run_worker(args) -> int:
    if args.mode == "synthetic":
        return run_synthetic_worker(args)
    if not args.bundle:
        raise ValueError("--bundle is required unless --mode synthetic")
    from runtime_mlx.vision_common import _patches, _resize_images
    from runtime_cuda.qwen4.vision import Qwen4VisionCUDA

    ring = PictureRing(Path(args.pictures), slots=args.slots)
    tower = Qwen4VisionCUDA(args.bundle, mode=args.mode, device=args.device)
    merge = int(tower.vision_config.get("spatial_merge_size", 2))
    proc_cfg = tower.preprocessor_config

    # Ready banner on stderr only; stdout is strictly JSON-lines protocol.
    print(
        f"[vision-worker] ready bundle={args.bundle} mode={args.mode} device={args.device} "
        f"pictures={args.pictures} slots={args.slots}",
        file=sys.stderr,
        flush=True,
    )

    try:
        for raw in sys.stdin:
            raw = raw.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw)
                sources = req.get("images") or []
                public_only = True
                if not isinstance(sources, list) or not sources:
                    raise ValueError("images must be a non-empty list")
                imgs, grids = _resize_images(sources, proc_cfg, public_only=public_only)
                count = sum((h // merge) * (w // merge) for _, h, w in grids.tolist())
                if len(sources) > 64 or count > ring.total_rows:
                    raise ValueError("image batch exceeds picture capacity")
                pixels = _patches(imgs, grids, proc_cfg)
                embs = tower.encode(pixels, grids)  # torch BF16 tensor [total_vis, 2048]
                embs_f32 = embs.detach().to("cpu", dtype=__import__("torch").float32).numpy()
                del embs
                out_imgs = []
                if len(embs_f32) != count:
                    raise ValueError("vision tower returned an unexpected number of rows")
                batch_id = ring.write_batch(embs_f32)
                offset = 0
                for _, h, w in grids.tolist():
                    h_m, w_m = h // merge, w // merge
                    n_tok = h_m * w_m
                    base_id = batch_id + offset
                    out_imgs.append({
                        "base_id": int(base_id),
                        "n_tokens": int(n_tok),
                        "h_m": int(h_m),
                        "w_m": int(w_m),
                    })
                    offset += n_tok
                ring.flush()
                stats = tower.vision_stats
                resp = {
                    "ok": True,
                    "images": out_imgs,
                    "encode_ms": round(float(stats.get("encode_ms", 0.0)), 2),
                    "mode": stats.get("resolved_mode", args.mode),
                    "resident_bytes": int(stats.get("resident_bytes", 0)),
                }
            except Exception as exc:
                resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    finally:
        ring.close()
    return 0


class VisionWorkerClient:
    """Persistent client for serve/chat_qwen4.py talking to qwen4_vision_worker.py."""

    def __init__(self, worker_cmd: list[str] | str):
        import shlex

        self._cmd = shlex.split(worker_cmd) if isinstance(worker_cmd, str) else list(worker_cmd)
        self._lock = threading.Lock()
        self.reservation = threading.Lock()
        self._proc: subprocess.Popen | None = None

    def _ensure(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self._proc = subprocess.Popen(
            self._cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
        )
        return self._proc

    def encode_images(self, sources: list[str], *, public_only: bool = True) -> list[dict]:
        with self._lock:
            p = self._ensure()
            p.stdin.write(json.dumps({"images": sources, "public_only": public_only}) + "\n")
            p.stdin.flush()
            line = p.stdout.readline()
            if not line:
                rc = p.poll()
                self._proc = None
                raise RuntimeError(f"vision worker exited unexpectedly (rc={rc})")
            resp = json.loads(line)
            if not resp.get("ok"):
                raise ValueError(resp.get("error", "vision worker failed"))
            return resp["images"]

    def close(self) -> None:
        with self._lock:
            if self._proc is not None:
                try:
                    self._proc.stdin.close()
                except Exception:
                    pass
                try:
                    self._proc.wait(timeout=2.0)
                except Exception:
                    self._proc.kill()
                self._proc = None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Out-of-process Qwen4 mmap vision worker")
    ap.add_argument("--bundle", default="", help="LAMQ Qwen4 vision bundle directory (optional for --mode synthetic)")
    ap.add_argument("--pictures", required=True, help="VF_PICTURES mmap backing file path")
    ap.add_argument("--slots", type=int, default=16, help="Number of 2048-row slots (16 MiB each)")
    ap.add_argument("--mode", default="stream", choices=("auto", "offload", "stream", "resident", "cpu", "synthetic"))
    ap.add_argument("--device", default="cuda:0")
    return run_worker(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())

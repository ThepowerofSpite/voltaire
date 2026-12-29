#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""The draft head's weights as the raw files kernels/tail/mtp_head.cuh reads, like kernels/tail/mtp_prepare.py but without torch,
and without the main model's output matrix: the long engine hands the head its own.
usage: head_prepare.py MTP_DIR OUT_DIR     MTP_DIR holds manifest.json, dense.safetensors, codebooks.pt (mtp_rtr2 of the -mtp repo)
"""
import json, pickle, struct, sys, zipfile
from pathlib import Path
import numpy as np

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
mats = json.loads((src / "manifest.json").read_text())["dense"]["matrices"]

raw = (src / "dense.safetensors").read_bytes()
n = struct.unpack("<Q", raw[:8])[0]
head = json.loads(raw[8:8 + n])
head.pop("__metadata__", None)
def tensor(name):
    t = head[name]
    a, b = t["data_offsets"]
    return t["dtype"], t["shape"], raw[8 + n + a:8 + n + b]

lines, files = [], 0
for name, p in sorted(mats.items()):
    kind, shape, data = tensor(name + ".codes"); assert kind == "U8", (name, kind)
    (out / (name + ".codes")).write_bytes(data)
    kind, shape, data = tensor(name + ".scales"); assert kind == "F16", (name, kind)
    (out / (name + ".scales")).write_bytes(data)
    lines.append(f"matrix\t{name}\t{p['shape'][0]}\t{p['shape'][1]}\t{p['rate']}\t{p['seed']}\t{p.get('block', 0)}")
    files += 2
plain = [
    "mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_norm.weight",
    "mtp_layers.0.attention_norm.weight", "mtp_layers.0.ffn_norm.weight",
    "mtp_layers.0.shortcut_moe_pre_norm.weight", "mtp_layers.0.routed_expert_norm.weight",
    "mtp_layers.0.attention.wk.weight", "mtp_layers.0.attention.wv.weight",
    "mtp_layers.0.attention.indexer.wk.weight", "mtp_layers.0.attention.indexer.wq_b.weight",
    "mtp_layers.0.attention.indexer.weights_proj.weight",
    "mtp_layers.0.attention.indexer.k_norm.weight", "mtp_layers.0.attention.indexer.k_norm.bias",
    "mtp_layers.0.attention.indexer.q_input_norm.weight", "mtp_layers.0.attention.indexer.q_input_norm.bias",
    "mtp_layers.0.gate.weight", "mtp_layers.0.routed_expert_down_proj.weight",
    "mtp_layers.0.routed_expert_up_proj.weight", "mtp_layers.0.router_biases",
]
for name in plain:
    kind, shape, data = tensor(name)
    assert kind == ("F32" if name.endswith("router_biases") else "BF16"), (name, kind)
    (out / (name + ".raw")).write_bytes(data)
    lines.append(f"plain\t{name}\t{' '.join(map(str, shape))}\t{kind}")
    files += 1

# codebooks.pt: a zip with a pickle that names its tensors' storages; read without torch
kinds = {"FloatStorage": "<f4", "HalfStorage": "<f2", "DoubleStorage": "<f8", "BFloat16Storage": "bf16"}
z = zipfile.ZipFile(src / "codebooks.pt")
root = next(x for x in z.namelist() if x.endswith("/data.pkl"))[:-len("data.pkl")]
class Kind:
    def __init__(self, name): self.name = name
def rebuild(storage, offset, size, stride, *rest):
    kind, key = storage
    data = z.read(root + "data/" + key)
    if kind == "bf16":
        a = (np.frombuffer(data, "<u2").astype(np.uint32) << 16).view("<f4")
    else:
        a = np.frombuffer(data, kind).astype(np.float32)
    count = int(np.prod(size)) if size else 1
    assert all(s == 1 for s in stride[-1:]) or not size, stride
    return a[offset:offset + count].reshape(size)
class Reader(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "collections" and name == "OrderedDict":
            import collections; return collections.OrderedDict
        if module == "torch._utils" and name == "_rebuild_tensor_v2": return rebuild
        if module == "torch" and name in kinds: return Kind(kinds[name])
        raise pickle.UnpicklingError(f"not expected in codebooks.pt: {module}.{name}")
    def persistent_load(self, pid):
        assert pid[0] == "storage", pid
        return pid[1].name, pid[2]
books = Reader(z.open(root + "data.pkl")).load()
lm6, rtr2 = books["lm6"].reshape(-1), books["rtr2"].reshape(-1)
assert lm6.size == 64 and rtr2.size == 4096, (lm6.size, rtr2.size)
lm6.astype("<f4").tofile(out / "lm6.f32")
rtr2.astype("<f2").view("<u2").tofile(out / "rtr2_f16.u16")
(out / "meta.txt").write_text("\n".join(lines) + "\n")
print(f"PREP_OK {out}: {files + 3} files, {len(mats)} matrices, {len(plain)} plain tensors, lm6 {lm6[:3]}.., rtr2 {rtr2[:3]}..")

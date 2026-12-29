# SPDX-License-Identifier: AGPL-3.0-only
"""Install only checksum-matched local assets. No model downloads or imports."""
import argparse
import hashlib
import os
from pathlib import Path
import struct
import tempfile

ROOT = Path(__file__).resolve().parents[1]
QWEN = "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf"
PLE = "Qwen4-35B-A3B-PLE-Q8_0.gguf"
MUSE = "Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf"
DRAFT = "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
DEST = {"qwen": "serve/assets/qwen4", "mistral": "serve/assets", "muse": "muse/serve/assets/muse"}
ASSETS = {
    "qwen": {
        "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
        "tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
        "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
    },
    "mistral": {"tekken.json": "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"},
    "muse": {
        "tokenizer.json": "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
        "muse_template.jinja": "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3",
    },
}
WEIGHTS = {
    "qwen": {
        QWEN: "1176f80cdc04a581ce8490405217ee98112fd96fec488d02d8bd6d4f4390f374",
        PLE: "d40e5a44c5859d1a9c215c219feb1108d212898f8f3b74565703e3147d7bbf56",
    },
    "mistral": {
        "model/spine.safetensors": "7cb56a8f7f22747f4f65976e562b91822deeee7b08b82e85938129c59d64f5ea",
        "model/embed_bf16/embed.bin": "b3f42f3fb5c7bdb98093d5f9671498f423a0e6336fc6d79f918fae898e12ece3",
        "model/manifest.json": "c54136e235b49240c780e9523753edb3a6496d706605adcf9843a4c0c6bd6edf",
        "model/codebooks.pt": "a9bc79e78e4ecbb828de43b67a2a8162ad11d1b573621d2c5ddc056cfdd1372f",
    },
    "head": {
        "mtp/mtp_rtr2/manifest.json": "7539e971b441504248a13cb86544d327785defcfb7f4e2bf80a4ab0999dc12aa",
        "mtp/mtp_rtr2/codebooks.pt": "6575380f8c8877504c0ae98808dca2e4b270e8f7de316873d4f21e241486c79b",
        "mtp/mtp_rtr2/dense.safetensors": "0641e169225db9339d7062e9c98b1ecd48c74c3e395b6dfd3adfde6b7e474d0a",
        "mtp/mtp_rtr2/experts.bin": "58169def8cad494aa5ebec678729458e2a8d5b1c14a7d23488280e7a2ca8418a",
    },
    "muse": {
        MUSE: "99ffe674d68fe1fa100f27b635cf7f75387f08a1660accad96a27609b89f412b",
        DRAFT: "06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9",
    },
}


def template(path):
    # Only accept the known GGUF string field and a matching content digest.
    with path.open("rb") as f:
        data = f.read(64 << 20)
    key = b"tokenizer.chat_template"
    prefix = struct.pack("<Q", len(key)) + key + struct.pack("<I", 8)
    pos = data.index(prefix) + len(prefix)
    size, = struct.unpack_from("<Q", data, pos)
    return data[pos + 8:pos + 8 + size]


def check(name, actual, expected):
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {name}, got {actual}")
    print(f"{name} OK")


def install(kind, source, gguf=None, root=ROOT):
    files = {}
    for name, expected in ASSETS[kind].items():
        data = template(gguf) if gguf and name == "muse_template.jinja" else (source / name).read_bytes()
        check(name, hashlib.sha256(data).hexdigest(), expected)
        files[name] = data
    directory = root / DEST[kind]
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
            f.write(data)
        os.replace(f.name, directory / name)


def verify(kind, weights):
    for name, expected in WEIGHTS[kind].items():
        with (weights / name).open("rb") as f:
            check(name, hashlib.file_digest(f, "sha256").hexdigest(), expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=WEIGHTS)
    parser.add_argument("--from-dir", type=Path, help="local tokenizer files")
    parser.add_argument("--weights", type=Path, help="verify the model files and extract the Muse template")
    args = parser.parse_args()
    if args.engine == "head" and args.from_dir:
        parser.error("use head with --weights only")
    if not (args.weights or args.from_dir):
        parser.error("supply --weights and/or --from-dir")
    try:
        if args.weights:
            verify(args.engine, args.weights)
        if args.from_dir:
            install(args.engine, args.from_dir, args.weights / MUSE if args.weights else None)
    except (ValueError, OSError, struct.error) as e:
        parser.error(str(e))

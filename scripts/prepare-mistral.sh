#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Verify the input manifest and codebooks, then convert and round-trip all experts.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
weights=$(realpath -e "${1:?usage: scripts/prepare-mistral.sh WEIGHTS}")
bin=${OUT:-$root/build}/convert_experts
[[ -x $bin ]] || { echo 'Build mistral first.' >&2; exit 2; }
python3 -I "$root/scripts/assets.py" mistral --weights "$weights" --from-dir "$weights/model"
python3 -I "$root/kernels/expert/extract_codebooks.py" "$weights/model/codebooks.pt" "$weights/codebooks"
"$bin" convert "$weights/model" "$weights/model_vf" "$weights/model/manifest.json"
"$bin" verify "$weights/model_vf"
python3 -I "$root/tools/loader/verify_vft.py" "$weights/model_vf"

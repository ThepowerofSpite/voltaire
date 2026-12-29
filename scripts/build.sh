#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run from anywhere. The output directory may be shared between targets.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "${OUT:-$root/build}"
export OUT=$(cd "${OUT:-$root/build}" && pwd)
cd "$root"
command -v nvcc >/dev/null || { echo 'Set PATH to a CUDA 12.8 bin directory.' >&2; exit 2; }
case ${1:-} in
  qwen|qwen-fixed)
    mapfile -t flags < models/qwen4/engine/flags.txt
    if [[ $1 == qwen ]]; then flags+=(-DVF_KV_VMM); fi
    nvcc -O3 -std=c++17 -Xcompiler=-march=x86-64-v3,-fopenmp --cudart static \
      -arch=sm_70 -Wno-deprecated-gpu-targets "${flags[@]}" models/qwen4/engine/src/main.cu \
      -l:libcrypto.so.3 -lgomp -lcublas -lcublasLt -lcuda -o "$OUT/$1"
    ;;
  mistral)
    bash models/mistral5/build.sh long
    nvcc -arch=sm_70 -std=c++20 -O3 -Wno-deprecated-gpu-targets kernels/expert/convert_experts.cu \
      -o "$OUT/convert_experts" -lpthread
    ;;
  muse)
    ggml=$(realpath -e "${GGML:?set GGML to llama.cpp/ggml}")
    lib=$(realpath -e "${GGML_LIB:?set GGML_LIB to the matching libggml-base.so or .a}")
    (cd "$ggml" && sha256sum -c "$root/models/muse/ggml.sha256")
    nvcc -std=c++17 -O3 -arch=sm_70 -Wno-deprecated-gpu-targets \
      -Xcompiler=-mavx2,-mfma,-mf16c,-fopenmp -I"$ggml/include" -I"$ggml/src" \
      models/muse/engine.cu models/muse/grid.cpp -L"$(dirname "$lib")" -l:"$(basename "$lib")" -lcuda -ldl -lpthread -lgomp \
      -Xlinker -rpath -Xlinker "$(dirname "$lib")" -o "$OUT/muse.raw"
    python3 -I models/muse/chain/patch_parts_v13.py "$OUT/muse.raw" "$OUT/muse"
    ;;
  *) echo 'usage: scripts/build.sh qwen|qwen-fixed|mistral|muse' >&2; exit 2 ;;
esac

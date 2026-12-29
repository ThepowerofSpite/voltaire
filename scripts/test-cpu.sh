#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Standalone tests include scripts which exit during module import.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export PYTHONDONTWRITEBYTECODE=1
for file in core/test_kv_pages.cpp models/muse/test_elastic.cpp; do
  "${CXX:-c++}" -std=c++17 -O2 "$file" -o "$tmp/test"
  "$tmp/test"
done
python3 -m pytest -q -p no:cacheprovider serve/test_{agent_pool,engine_switch,release}.py
python3 models/qwen4/engine/test_backend_pipe_reject.py
python3 tools/test_muse_ab.py
if [[ ${1:-} == --core ]]; then
  for file in serve/test_{backend,backend_pipe,server}.py muse/serve/test_elastic.py; do
    python3 "$file"
  done
  exit 0
fi
python3 scripts/test-launchers.py
for file in serve/test_*.py muse/serve/test_*.py; do
  case "$file" in
    serve/test_agent_pool.py|serve/test_engine_switch.py|serve/test_release.py) continue ;;
    muse/*) python="${MUSE_PYTHON:-python3}" ;;
    *) python=python3 ;;
  esac
  echo "Testing $file"
  "$python" "$file"
done

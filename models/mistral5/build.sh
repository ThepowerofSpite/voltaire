#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Compiles every operation in parallel into objects and links PROGRAM into $OUT.
# Run via scripts/build.sh mistral. Isolate object and log files per build.
# The helpers' headers define non-static kernels, so each object's own strong symbols outside namespace m5 are made local before linking.
: "${OUT:?OUT is not set}"
target=$OUT
OUT=$(mktemp -d "$target/.objects.XXXXXXXX") || exit 1
trap 'rm -rf -- "$OUT"' EXIT
cd models/mistral5 || exit 1
jobs=${JOBS:-4}
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || exit 2
units="bank gdp dsa tail experts moe_rates moe200 moe225 moe250 moe275 moe300 draft mtp_attn"; pids=(); bad=0
c() {
  local o=$1
  shift
  if (( ${#pids[@]} >= jobs )); then
    wait "${pids[0]}" || bad=1
    pids=("${pids[@]:1}")
  fi
  nice -n 19 nvcc -arch=sm_70 -std=c++20 -O3 -Wno-deprecated-gpu-targets -c "$@" -o "$OUT/$o.o" >"$OUT/$o.log" 2>&1 & pids+=($!)
}
for u in bank gdp dsa tail experts draft; do c $u $u.cu; done; c mtp_attn ../../kernels/tail/mtp_attn_bf16.cu
c moe_rates moe_rates.cpp
for r in 200 225 250 275 300; do c moe$r -DRATE=$r moe.cu; done
for p in "$@"; do c "$p" "$p.cu"; done
for p in "${pids[@]}"; do wait "$p" || bad=1; done
if ((bad)); then cat "$OUT"/*.log >&2; exit 1; fi
set -e
objs=()
for u in $units; do
  nm "$OUT/$u.o" | awk '$2 ~ /^[TDBR]$/ && $3 !~ /^(_ZNK?2m5|mtp_attn_)/ {print $3}' >"$OUT/$u.local"
  [ -s "$OUT/$u.local" ] && { objcopy --localize-symbols="$OUT/$u.local" "$OUT/$u.o" || { echo "objcopy failed on $u"; exit 1; }; }   # an empty list makes objcopy return 1
  objs+=("$OUT/$u.o")
done
# two objects that define the same class of namespace m5 would silently share one of them
twice=$(for u in $units; do nm -C "$OUT/$u.o" | awk '$2 ~ /^[TDBRVWu]$/' | cut -d' ' -f3- | grep -E '^(vtable for )?m5::.*' | sort -u; done | sort | uniq -d | grep -E '^vtable for |::run\(' | head)
[ -z "$twice" ] || { echo "defined in more than one object:"; echo "$twice"; exit 1; }
for p in "$@"; do nvcc -arch=sm_70 -Wno-deprecated-gpu-targets "$OUT/$p.o" "${objs[@]}" -o "$OUT/$p" -lpthread -lcuda 2>&1 || { echo "link failed: $p"; exit 1; }; done
for p in "$@"; do mv "$OUT/$p" "$target/$p"; done

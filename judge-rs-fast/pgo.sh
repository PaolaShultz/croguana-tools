#!/bin/bash
# Profile-guided build of judge-rs-fast (30 Nov 2026). CPU only, nice 19, 2 build jobs.
# Usage: pgo.sh WORK_DIR TRAIN.jsonl [TRAIN_LIST_OK.jsonl]
# Result: target-pgo/release/judge-rs-fast. Training inputs should be disjoint from the benchmark samples.
set -euo pipefail
WORK=${1:?work dir}; TRAIN=${2:?training jsonl}; TRAIN_PDF=${3:-}
HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE"
PROFDATA=$(ls "$(rustc --print sysroot)"/lib/rustlib/*/bin/llvm-profdata)
mkdir -p "$WORK"; rm -rf "$WORK/pgo-raw"; mkdir -p "$WORK/pgo-raw"
RUSTFLAGS="-C target-cpu=native -C profile-generate=$WORK/pgo-raw" \
  nice -n 19 cargo build --release -j 2 --target-dir target-pgo-gen
nice -n 19 ./target-pgo-gen/release/judge-rs-fast < "$TRAIN" > /dev/null
[ -n "$TRAIN_PDF" ] && nice -n 19 ./target-pgo-gen/release/judge-rs-fast --list-ok < "$TRAIN_PDF" > /dev/null
"$PROFDATA" merge -o "$WORK/merged.profdata" "$WORK/pgo-raw"
RUSTFLAGS="-C target-cpu=native -C profile-use=$WORK/merged.profdata" \
  nice -n 19 cargo build --release -j 2 --target-dir target-pgo
echo "built target-pgo/release/judge-rs-fast"

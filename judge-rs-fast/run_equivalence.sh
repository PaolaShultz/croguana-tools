#!/bin/bash
# Equivalence test for judge-rs-fast (30 Nov 2026). CPU only, nice 19, at most 2 jobs/threads. Writes only under $OUT.
# Builds, regenerates every sample, runs the Python reference (real candidates.judge via ref_judge.py) and compares
# sha256 of: the JSONL mode single-thread and --threads 2, the --parquet mode (real-data samples), and the PGO binary
# if target-pgo/ exists. Exit status 1 if anything differs.
# Usage: run_equivalence.sh OUT_DIR
set -euo pipefail
OUT=${1:?output dir}; mkdir -p "$OUT"
HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE"
PY="nice -n 19 env PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= python"
FW=<DATA>/fineweb2-hrv/data/hrv_Latn/train; PDF=<DATA>/finepdfs-edu-hrv/data/hrv_Latn/train
nice -n 19 cargo build --release -j 2
BIN=./target/release/judge-rs-fast
# samples (same seeds/offsets as judge-rs, plus the scanner-targeted fuzz2 sets)
( for f in 001 002 003; do $PY make_sample.py $FW/${f}_00000.parquet 10000 50000; done ) > "$OUT/fw2-30k.jsonl"
( $PY make_sample.py $PDF/000_00001.parquet 4000 1000; $PY make_sample.py $PDF/000_00003.parquet 3000 2000 ) > "$OUT/pdf-7k.jsonl"
$PY make_sample.py $FW/000_00000.parquet 4000 10000 | $PY make_fuzz.py > "$OUT/fuzz-4k.jsonl"
$PY make_sample.py $FW/000_00000.parquet 3000 20000 | $PY make_fuzz2.py 8000 > "$OUT/fuzz2-8k.jsonl"
$PY make_sample.py $FW/000_00000.parquet 3000 30000 | $PY make_fuzz2.py 12000 7 > "$OUT/fuzz2b-12k.jsonl"
fail=0
check() {  # name file
  if cmp -s "$OUT/ref-$1.out" "$2"; then echo "IDENTICAL $1 $(basename "$2") $(sha256sum < "$2" | cut -c1-64)";
  else echo "DIFFERENT $1 $(basename "$2")"; fail=1; fi
}
for k in fw2-30k pdf-7k fuzz-4k fuzz2-8k fuzz2b-12k; do
  flag=""; [ $k = pdf-7k ] && flag=--list-ok
  /usr/bin/time -f "python $k %e s" $PY ref_judge.py $flag < "$OUT/$k.jsonl" > "$OUT/ref-$k.out"
  echo "docs $k $(wc -l < "$OUT/ref-$k.out")  sha256 $(sha256sum < "$OUT/ref-$k.out" | cut -c1-64)"
  /usr/bin/time -f "rust   $k %e s" nice -n 19 $BIN $flag < "$OUT/$k.jsonl" > "$OUT/rs-$k.out"; check $k "$OUT/rs-$k.out"
  nice -n 19 $BIN $flag --threads 2 < "$OUT/$k.jsonl" > "$OUT/rs2-$k.out"; check $k "$OUT/rs2-$k.out"
  if [ -x ./target-pgo/release/judge-rs-fast ]; then
    nice -n 19 ./target-pgo/release/judge-rs-fast $flag < "$OUT/$k.jsonl" > "$OUT/pgo-$k.out"; check $k "$OUT/pgo-$k.out"
  fi
done
( for f in 001 002 003; do nice -n 19 $BIN --parquet $FW/${f}_00000.parquet --skip 50000 --limit 10000; done ) > "$OUT/pq-fw2-30k.out"
check fw2-30k "$OUT/pq-fw2-30k.out"
( nice -n 19 $BIN --list-ok --threads 2 --parquet $PDF/000_00001.parquet --skip 1000 --limit 4000
  nice -n 19 $BIN --list-ok --parquet $PDF/000_00003.parquet --skip 2000 --limit 3000 ) > "$OUT/pq-pdf-7k.out"
check pdf-7k "$OUT/pq-pdf-7k.out"
[ $fail = 0 ] && echo "ALL IDENTICAL" || { echo "MISMATCH"; exit 1; }

#!/bin/bash
# Equivalence test for screen-rs (1 Dec 2026). CPU only, nice 19, at most 6 threads. Writes only under $OUT.
# Steps: build + unit tests; export the items with the real neardup.py head; item 5-gram counts (Python G) vs Rust;
# tokenizer fuzz (random + every code point) vs Python re/str.lower/xxhash; round(c/g, 3) parity for g <= 3000;
# (a) a subset of the v8.5 docs: Python reference (pack_v85.py screen() body, tools/ref_screen.py) vs Rust at
#     threshold 0.5 (the defaults) and 0.1, --output best and all, --threads 1 vs 6, --report 0.3;
# (c) planted-fragment fuzz vs Python and vs the known containment;
# (b) the full v8.5 docs vs the main session's screen.json, if it exists (never starts a full Python run).
# Usage: run_equivalence.sh OUT_DIR      exit 1 if anything differs
set -euo pipefail
OUT=${1:?output dir}; mkdir -p "$OUT"
HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE"
PY="nice -n 19 env PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= python"
V85=<TINYLMS>/current/prepared/minimind-hr-en-base-v8.5; DOCS=$V85/docs
nice -n 19 cargo build --release -j 4
nice -n 19 cargo test --release -j 4 2>&1 | grep -E "^test result"
BIN="nice -n 19 ./target/release/screen-rs"
fail=0; ok() { echo "PASS $1"; }; ko() { echo "FAIL $1"; fail=1; }
# items (the same items for both sides; items.jsonl lives in OUT/items)
$PY tools/export_items.py "$OUT/items"
RS="$BIN --quiet --items $OUT/items/items.jsonl --threads 6"
$RS --dump-item-grams > "$OUT/items/rs-item-grams.tsv"
cmp -s "$OUT/items/ref-item-grams.tsv" "$OUT/items/rs-item-grams.tsv" && ok "item grams ($(wc -l < "$OUT/items/rs-item-grams.tsv") judged items)" || ko "item grams"
# tokenizer fuzz
$PY tools/make_tok_fuzz.py "$OUT/tok" 20000 7
$BIN --tokenize < "$OUT/tok/tok-texts.jsonl" > "$OUT/tok/tok-rs.jsonl"
$PY -c "import json,sys; a=open(sys.argv[1]).readlines(); b=open(sys.argv[2]).readlines(); sys.exit(len(a)!=len(b) or any(json.loads(x)!=json.loads(y) for x,y in zip(a,b)))" "$OUT/tok/tok-ref.jsonl" "$OUT/tok/tok-rs.jsonl" && ok "tokenizer fuzz ($(wc -l < "$OUT/tok/tok-rs.jsonl") texts, words and 5-gram hashes)" || ko "tokenizer fuzz"
[ $fail = 0 ] && gzip -1 -f "$OUT/tok/tok-texts.jsonl" && rm -f "$OUT/tok/tok-ref.jsonl" "$OUT/tok/tok-rs.jsonl"   # ~0.8 GB; regenerated each run
# rounding
$PY tools/round_ref.py 3000 | $BIN --round-check && ok "round(c/g, 3)" || ko "round(c/g, 3)"
# (a) subset
mkdir -p "$OUT/subset"
for s in full-hr-classla-web full-hr-fineweb2; do (zcat $DOCS/$s.jsonl.gz || true) | head -20000 | gzip -1 > "$OUT/subset/$s.jsonl.gz"; done
(zcat $DOCS/full-hr-finepdfs.jsonl.gz || true) | head -5000 | gzip -1 > "$OUT/subset/full-hr-finepdfs.jsonl.gz"
(zcat $DOCS/full-hr-riznica-news.jsonl.gz || true) | head -3000 | gzip -1 > "$OUT/subset/full-hr-riznica-news.jsonl.gz"
cp $DOCS/mid-hr-exams.jsonl.gz $DOCS/mid-hr-chat-hy4.jsonl.gz "$OUT/subset/"
(zcat $DOCS/mid-en-mc.jsonl.gz || true) | head -2000 | gzip -1 > "$OUT/subset/mid-en-mc.jsonl.gz"   # must be skipped
for t in 0.5 0.1; do
  /usr/bin/time -f "python subset $t: %e s" $PY tools/ref_screen.py "$OUT/subset-ref-$t.json" $t "$OUT"/subset/*.jsonl.gz 2>&1 | grep python
  /usr/bin/time -f "rust   subset $t: %e s" $RS --threshold $t "$OUT"/subset/*.jsonl.gz > "$OUT/subset-rs-$t.json"
  $PY tools/compare.py "$OUT/subset-rs-$t.json" "$OUT/subset-ref-$t.json" && ok "(a) subset $t best" || ko "(a) subset $t best"
  $RS --threshold $t --output all "$OUT"/subset/*.jsonl.gz > "$OUT/subset-rs-$t-all.json"
  $PY tools/compare.py "$OUT/subset-rs-$t-all.json" "$OUT/subset-ref-$t.json" "$OUT/subset-ref-$t.json.all.json" && ok "(a) subset $t all" || ko "(a) subset $t all"
  $RS --threshold $t --output all --threads 1 --readers 1 "$OUT"/subset/*.jsonl.gz > "$OUT/subset-rs-$t-all-t1.json"
  cmp -s "$OUT/subset-rs-$t-all.json" "$OUT/subset-rs-$t-all-t1.json" && ok "(a) subset $t threads 1 == 6" || ko "(a) threads"
done
$RS --report 0.3 "$OUT"/subset/*.jsonl.gz > "$OUT/subset-rs-report.json"
$PY - "$OUT/subset-rs-report.json" "$OUT/subset-ref-0.1.json.all.json" <<'PYEOF' && ok "(a) --report 0.3 == Python items >= 0.3" || ko "(a) report"
import json, sys
r = json.load(open(sys.argv[1]))['report']; p = json.load(open(sys.argv[2]))
want = {(s, d, i, c) for s, m in p.items() for d, v in m.items() for i, c in v.items() if c >= 0.3}
got = {(s, d, i, c) for s, m in r.items() for d, v in m.items() for i, c in v}
print('report rows', len(got), 'python', len(want)); sys.exit(got != want)
PYEOF
# (c) planted fuzz
$PY tools/make_planted.py "$OUT/fuzz" 4000 11
F="$OUT/fuzz/fuzz-planted.jsonl.gz"
for t in 0.5 0.1; do
  $PY tools/ref_screen.py "$OUT/fuzz/ref-$t.json" $t "$F" 2>/dev/null
  $RS --threshold $t "$F" > "$OUT/fuzz/rs-$t.json"
  $PY tools/compare.py "$OUT/fuzz/rs-$t.json" "$OUT/fuzz/ref-$t.json" && ok "(c) fuzz $t best" || ko "(c) fuzz $t best"
  $RS --threshold $t --output all "$F" > "$OUT/fuzz/rs-$t-all.json"
  $PY tools/compare.py "$OUT/fuzz/rs-$t-all.json" "$OUT/fuzz/ref-$t.json" "$OUT/fuzz/ref-$t.json.all.json" && ok "(c) fuzz $t all" || ko "(c) fuzz $t all"
  $PY tools/check_planted.py "$OUT/fuzz/rs-$t-all.json" "$OUT/fuzz/fuzz-expected.json" $t && ok "(c) planted containment $t" || ko "(c) planted $t"
done
# config: defaults round trip, example file == defaults
$BIN --print-config > "$OUT/default.toml"
$BIN --config "$OUT/default.toml" --print-config | cmp -s - "$OUT/default.toml" && ok "print-config round trip" || ko "print-config"
$BIN --config screen.example.toml --print-config | cmp -s - "$OUT/default.toml" && ok "screen.example.toml == defaults" || ko "example config"
# (b) full docs vs the main session's Python screen.json (only if it exists)
if [ -f $V85/screen.json ]; then
  /usr/bin/time -f "rust full: %e s wall, %U s user, %M KB" $BIN --items "$OUT/items/items.jsonl" --threshold 0.5 --threads 6 \
    --skip-prefix full-en- --skip-prefix mid-en- $DOCS/*.jsonl.gz > "$OUT/full-rs-screen.json" 2> "$OUT/full-rs-screen.log"; tail -2 "$OUT/full-rs-screen.log"
  $PY tools/compare.py "$OUT/full-rs-screen.json" $V85/screen.json && ok "(b) full docs vs screen.json" || ko "(b) full"
  $RS --output all $DOCS/*.jsonl.gz > "$OUT/full-rs-screen-all.json"
  $PY tools/compare.py "$OUT/full-rs-screen-all.json" $V85/screen.json && ok "(b) full docs --output all" || ko "(b) full all"
else
  echo "PENDING (b): $V85/screen.json does not exist yet; rerun this script when it does"
fi
[ $fail = 0 ] && echo "ALL EQUIVALENT" || { echo "MISMATCH"; exit 1; }

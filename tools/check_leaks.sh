#!/usr/bin/env bash
# Refuse secrets, private paths, e-mail addresses, env files and big or binary artifacts.
# --all: scan the working tree; default: scan staged files (pre-commit hook).
set -uo pipefail
top=$(git rev-parse --show-toplevel 2>/dev/null) || { echo "check_leaks: not inside a git repo"; exit 1; }
cd "$top"
if [ "${1:-}" = "--all" ]; then files=$(git ls-files -co --exclude-standard 2>/dev/null || find . -type f -not -path './.git/*'); else files=$(git diff --cached --name-only --diff-filter=ACM); fi
bad=0
ALLOW_BIN='^judge-rs-fast/gen/flags\.bin$'
for f in $files; do
  [ -f "$f" ] || continue
  case "$f" in *.env|.env*|*/.env*|*.pt|*.bin|*.safetensors|*.gguf|*.parquet|*.jsonl|*.jsonl.gz|*.u16|*.npy|*.pkl|*.zip|*.tar*)
    [[ "$f" =~ $ALLOW_BIN ]] || { echo "BLOCKED file type: $f"; bad=1; continue; } ;; esac
  sz=$(stat -c %s "$f"); [ "$sz" -gt 2000000 ] && { echo "BLOCKED size $sz: $f"; bad=1; }
  [[ "$f" =~ $ALLOW_BIN ]] && continue
  [ "$f" = tools/check_leaks.sh ] && continue  # holds the patterns themselves
  if grep -nE 'sk-or-v1-[A-Za-z0-9]{8}|hf_[A-Za-z0-9]{30}|ghp_[A-Za-z0-9]{20}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY' "$f" >/dev/null; then echo "BLOCKED secret-like string: $f"; bad=1; fi
  if grep -nE '/home/[a-z]|/tmp/claude|scratchpad' "$f" >/dev/null; then echo "BLOCKED local path: $f"; grep -nE '/home/[a-z]|/tmp/claude|scratchpad' "$f" | head -3; bad=1; fi
  if grep -nE '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.(com|hr|net|org|eu|io)\b' "$f" | grep -vE 'noreply|example\.(com|org)|@anthropic\.com|a@b\.hr' >/dev/null; then echo "CHECK e-mail address: $f"; grep -nE '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.(com|hr|net|org|eu|io)\b' "$f" | grep -vE 'noreply|example\.(com|org)|@anthropic\.com|a@b\.hr' | head -3; bad=1; fi
done
[ $bad = 0 ] && echo "leak check: clean" || { echo "leak check: FAILED"; exit 1; }

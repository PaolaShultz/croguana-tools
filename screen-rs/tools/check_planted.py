"""Check that every planted item appears in a screen-rs --output all result with exactly its known containment
(when that containment >= the run's threshold), and nothing above threshold is missing (1 Dec 2026).
Usage: check_planted.py RUST_ALL.json EXPECTED.json THRESHOLD"""
import json, sys
rs = json.load(open(sys.argv[1]))['flagged'].get('fuzz-planted', {})
exp, thr = json.load(open(sys.argv[2])), float(sys.argv[3])
ok = bad = 0
for did, items in exp.items():
    got = {i: c for i, c in rs.get(did, [])}
    for it, c in items.items():
        if c >= thr + 0.0005 or c < thr - 0.0005:  # skip planted values whose rounding hides the threshold side
            want = c >= thr
            if want and got.get(it) == c or not want and it not in got:
                ok += 1
            else:
                bad += 1
                if bad <= 5: print('planted mismatch', did, it, 'expected', c, 'got', got.get(it))
print(f'planted checks {ok} ok, {bad} wrong (threshold {thr})')
sys.exit(bad > 0)

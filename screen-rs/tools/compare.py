"""Compare a screen-rs output with a Python screen.json (1 Dec 2026).
Checks: (1) the set of flagged (stream, doc_id) pairs is equal; (2) per pair, the Python item is among the Rust items
with the same containment (Rust --output all lists every item >= threshold; with --output best only that one item is
available, so the Python item must then be the best item or tie with it); (3) with PY_ALL (ref_screen.py's .all.json)
every (stream, doc, item, containment) equals the Rust all-items list exactly; (4) n equal. Byte identity is reported
too (expected whenever no document has two items over the threshold).
Usage: compare.py RUST.json PYTHON.json [PY_ALL.json]   exit 1 on any difference"""
import json, sys
rs_raw, py_raw = open(sys.argv[1], 'rb').read(), open(sys.argv[2], 'rb').read()
rs, py = json.loads(rs_raw), json.loads(py_raw)
pyall = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None
bad = []
def items_of(v):  # Rust best: [item, c]; all: [[item, c], ...]
    return [tuple(x) for x in v] if v and isinstance(v[0], list) else [tuple(v)]
rp = {(s, d): items_of(v) for s, m in rs['flagged'].items() for d, v in m.items()}
pp = {(s, d): tuple(v) for s, m in py['flagged'].items() for d, v in m.items()}
if set(rp) != set(pp):
    bad.append(f'pair sets differ: only rust {sorted(set(rp) - set(pp))[:10]} only python {sorted(set(pp) - set(rp))[:10]}')
multi = 0
for k in set(rp) & set(pp):
    it, c = pp[k]
    r = dict(rp[k])
    multi += len(r) > 1
    if it in r:
        if r[it] != c:
            bad.append(f'{k}: python {it} {c}, rust {it} {r[it]}')
    elif len(r) == 1 and rp[k][0][1] >= c:
        pass  # --output best: Python kept another item over the threshold; Rust's best is at least as high
    else:
        bad.append(f'{k}: python {it} {c} not in rust {rp[k]}')
if pyall is not None:
    pa = {(s, d, i): c for s, m in pyall.items() for d, v in m.items() for i, c in v.items()}
    ra = {(s, d, i): c for (s, d), v in rp.items() for i, c in v}
    if pa != ra:
        diff = sorted(set(pa.items()) ^ set(ra.items()))[:10]
        bad.append(f'all-items differ ({len(pa)} python vs {len(ra)} rust): {diff}')
    else:
        print(f'all-items IDENTICAL: {len(pa)} (stream, doc, item, containment) rows')
if rs['n'] != py['n']:
    bad.append(f"n differs: rust {rs['n']} python {py['n']}")
print(f"pairs rust {len(rp)} python {len(pp)}; docs with >1 item >= threshold: {multi}; n {rs['n']}/{py['n']}; "
      f"byte-identical: {rs_raw == py_raw}")
if bad:
    print('DIFFERENT'); [print(' ', b) for b in bad]; sys.exit(1)
print('EQUIVALENT')

"""Python reference for screen-rs (1 Dec 2026): the body of pack_v85.py screen() verbatim, on given files, with the
items from neardup.py's head (exec'd as screen() does). Writes the screen.json structure to OUT (Python semantics:
the last item >= threshold in Counter order per document) and OUT.all.json {stream: {doc_id: {item: containment}}}
with every item >= threshold, for the all-items comparison.
Usage: ref_screen.py OUT THRESHOLD FILE.jsonl.gz..."""
import gzip, json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, '<TINYLMS>/current/datasets/minimind-pretrain-curated-v1/deps')
NEAR = Path('<TINYLMS>/current/analysis/external-review-20261201/neardup.py')
out, thr, files = Path(sys.argv[1]), float(sys.argv[2]), [Path(p) for p in sys.argv[3:]]
head = NEAR.read_text().split("pk = json.loads")[0]
ns = {'__file__': str(NEAR), '__name__': 'neardup_head'}
exec(compile(head, 'neardup_head', 'exec'), ns)
G, index, grams = ns['G'], ns['index'], ns['grams']


def jl(p):  # pack_v85.jl
    op = gzip.open if str(p).endswith('.gz') else open
    with op(p, 'rt', encoding='utf-8') as f:
        for l in f:
            yield json.loads(l)


flagged, allf = {}, {}
for p in sorted(files, key=lambda x: x.name):
    stream = p.name.replace('.jsonl.gz', '')
    if stream.startswith(('full-en-', 'mid-en-')):
        continue
    for d in jl(p):
        t = d.get('text') or ' '.join((m.get('content') or '') for m in d['messages'])
        hits = Counter()
        for h in grams(t):
            for k in index.get(h, ()):
                hits[k] += 1
        for k, c in hits.items():
            if c / G[k] >= thr:
                flagged.setdefault(stream, {})[d['id']] = [k, round(c / G[k], 3)]
        # (test only) every item >= thr of THIS document; a later document with the same id replaces it, as the
        # [item, c] value in flagged is replaced
        doc_all = {k: round(c / G[k], 3) for k, c in hits.items() if c / G[k] >= thr}
        if doc_all:
            allf.setdefault(stream, {})[d['id']] = doc_all
    print(stream, 'flagged', len(flagged.get(stream, {})), file=sys.stderr, flush=True)
out.write_text(json.dumps(dict(threshold=thr, flagged=flagged, n=sum(len(v) for v in flagged.values())), indent=1, ensure_ascii=False))
Path(str(out) + '.all.json').write_text(json.dumps(allf, ensure_ascii=False))

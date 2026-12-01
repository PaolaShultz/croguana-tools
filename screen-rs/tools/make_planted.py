"""Planted-fragment fuzz for screen-rs (1 Dec 2026). Documents of random pseudo-words (syllables with Croatian
diacritics; they cannot form an item 5-gram) with contiguous runs of real item words planted at known containment
= |distinct item 5-grams inside the run| / G. Variants: one/two/three items per document, runs sized to land
exactly on, just below and just above 0.5, the whole item, uppercased runs, punctuation between words, a run
repeated (distinct-gram dedup), chat documents (text missing, "" or null; the run split over messages, content
null), integer ids, and duplicate ids (Python dict: the later document overwrites, first position kept).
Writes OUT/fuzz-planted.jsonl.gz (stream name 'fuzz-planted') and OUT/fuzz-expected.json
{doc_id: {item: containment rounded to 3}} for the planted items. Usage: make_planted.py OUT_DIR N SEED"""
import gzip, json, random, re, sys
from pathlib import Path
out, N, seed = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, '<TINYLMS>/current/datasets/minimind-pretrain-curated-v1/deps')
import xxhash
W = re.compile(r'\w+', re.U)
rnd = random.Random(seed)
items = [json.loads(l) for l in open(out.parent / 'items' / 'items.jsonl', encoding='utf-8')]
def words(t): return W.findall(t.lower())
def gset(w): return {xxhash.xxh3_64_intdigest(' '.join(w[i:i + 5])) for i in range(len(w) - 4)}
judged = []
for it in items:
    w = words(it['text']); g = gset(w)
    if len(g) >= 8:
        judged.append((it['id'], w, g))
syl = ['ka', 'ro', 'vi', 'če', 'ći', 'žu', 'šo', 'đa', 'mu', 'ne', 'ti', 'po', 'ze', 'lj', 'nj']
def filler(k): return [''.join(rnd.choice(syl) for _ in range(rnd.randint(3, 4))) + 'q' for _ in range(k)]
def run_for(w, g, target):
    """a contiguous run whose distinct-gram containment is as close as possible to target"""
    G = len(g); best = None
    for _ in range(40):
        k = max(5, min(len(w), round(target * G) + 4 + rnd.randint(-2, 2)))
        s = rnd.randint(0, len(w) - k) if len(w) > k else 0
        run = w[s:s + k]; c = len(gset(run) & g) / G
        if best is None or abs(c - target) < abs(best[1] - target):
            best = (run, c)
    return best
docs, expected = [], {}
for i in range(N):
    n_it = rnd.choice([1, 1, 1, 2, 3])
    parts, planted, runs = [filler(rnd.randint(0, 40))], {}, []
    for _ in range(n_it):
        iid, w, g = rnd.choice(judged)
        target = rnd.choice([0.5, 0.5, 0.49, 0.51, 1.0, rnd.random(), rnd.uniform(0.3, 0.7)])
        run, c = run_for(w, g, target)
        if rnd.random() < 0.15:
            run = [x.upper() for x in run]
        reps = 2 if rnd.random() < 0.1 else 1
        for _ in range(reps):
            parts.append(run); parts.append(filler(rnd.randint(1, 30)))
        planted[iid] = g
        runs.append([x.lower() for x in run])
    # known containment: the item's grams inside the union of all runs (runs are separated by pseudo-words, so no
    # 5-gram spans two runs; another planted item's run can share grams with this item)
    inside = set().union(*(gset(r) for r in runs))
    exp = {iid: len(inside & g) / len(g) for iid, g in planted.items()}
    toks = [x for p in parts for x in p]
    sep = rnd.choice([' ', ' ', '\n', ', ', ' - ', '... '])
    text = sep.join(toks)
    did = i if rnd.random() < 0.05 else f'doc{i}'
    if docs and rnd.random() < 0.03:
        did = docs[rnd.randrange(len(docs))]['id']  # duplicate id: the later document wins in Python's dict
    d = {'id': did}
    if rnd.random() < 0.25:  # chat: split the token stream over messages
        cut = sorted(rnd.sample(range(len(toks) + 1), min(2, len(toks) + 1)))
        segs = [toks[:cut[0]], toks[cut[0]:cut[-1]], toks[cut[-1]:]]
        d['messages'] = [{'role': r, 'content': ' '.join(s) if s or rnd.random() < 0.5 else None}
                         for r, s in zip(('system', 'user', 'assistant'), segs)]
        mode = rnd.choice(['missing', 'empty', 'null'])
        if mode == 'empty': d['text'] = ''
        if mode == 'null': d['text'] = None
    else:
        d['text'] = text
    docs.append(d)
    expected[str(did)] = {k: round(v, 3) for k, v in exp.items()}
with gzip.open(out / 'fuzz-planted.jsonl.gz', 'wt', encoding='utf-8') as f:
    for d in docs:
        f.write(json.dumps(d, ensure_ascii=False) + '\n')
(out / 'fuzz-expected.json').write_text(json.dumps(expected, ensure_ascii=False))
print('planted docs', len(docs), file=sys.stderr)

"""Pattern-concentration audit (29 Nov 2026): shares of the most common operation sequences, answer openings and whole
answer templates, per part, for zadaci-hr-v1 and racun-hr-v1. Lesson from the old word-problem SFT: 52% "× then −"."""
import gzip, json, re, collections, sys
from pathlib import Path
D = Path(__file__).resolve().parent.parent
NAMES = r'\b(Ana|Ivana|Petra|Maja|Lucija|Sara|Ema|Mia|Nika|Lana|Marta|Klara|Tena|Dora|Marko|Luka|Ivan|Josip|Filip|Karlo|Tomislav|Matej|Leon|David|Fran|Jakov|Roko|Niko)\b'
def shape(t):
    t = re.sub(NAMES, 'IME', t); t = re.sub(r'-?\d+(?:[.,]\d+)?', '#', t)
    return re.sub(r'\b[A-Z]\b', 'L', t)
def ops(t):
    return tuple(re.findall(r'# ([+\-×:·]) #', shape(t)))
files = sorted(D.glob('zadaci-hr-v1/out/zadaci-*.jsonl.gz')) + sorted(D.glob('racun-hr-v1/out/racun-*.jsonl.gz'))
allops = collections.Counter(); alln = 0
for f in files:
    if 'sheet' in f.name: continue
    rows = [json.loads(l) for l in gzip.open(f, 'rt')]
    A = [r['messages'][1]['content'] + ' ' + r['messages'][1].get('reasoning_content', '') for r in rows]
    U = [r['messages'][0]['content'] for r in rows]
    n = len(rows)
    def top(c, k=3): return ', '.join(f'{v / n:.0%} {k_[:60]!r}' for k_, v in c.most_common(k))
    o = collections.Counter(ops(a) for a in A); allops.update(o); alln += n
    print(f'\n## {f.name} ({n})')
    print('  op sequence :', top(o))
    print('  answer start:', top(collections.Counter(shape(a)[:25] for a in A)))
    print('  answer shape:', top(collections.Counter(shape(a) for a in A), 2))
    print('  prompt shape:', top(collections.Counter(shape(u.split('\n')[-1])[:40] for u in U), 2))
print('\n## all chat rows, op sequences:', ', '.join(f'{v / alln:.1%} {k}' for k, v in allops.most_common(8)))

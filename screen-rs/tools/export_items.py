"""Export the evaluation items for screen-rs (1 Dec 2026). Runs the item-loading head of
analysis/external-review-20261201/neardup.py exactly as pack_v85.py screen() does (exec of everything before
`pk = json.loads`, __file__ set), so Rust and Python screen the same items.
Writes OUT/items.jsonl ({"id","text"}, all items in dict order, including those with < 8 grams) and
OUT/ref-item-grams.tsv (id <TAB> distinct 5-gram count, judged items only, as Python's G) for the Rust self-check.
Usage: export_items.py OUT_DIR"""
import json, sys
from pathlib import Path
sys.path.insert(0, '<TINYLMS>/current/datasets/minimind-pretrain-curated-v1/deps')
NEAR = Path('<TINYLMS>/current/analysis/external-review-20261201/neardup.py')
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
head = NEAR.read_text().split("pk = json.loads")[0]
ns = {'__file__': str(NEAR), '__name__': 'neardup_head'}
exec(compile(head, 'neardup_head', 'exec'), ns)
with open(out / 'items.jsonl', 'w', encoding='utf-8') as f:
    for k, t in ns['items'].items():
        f.write(json.dumps({'id': k, 'text': t}, ensure_ascii=False) + '\n')
with open(out / 'ref-item-grams.tsv', 'w', encoding='utf-8') as f:
    for k, g in ns['G'].items():
        f.write(f'{k}\t{g}\n')
print('exported', len(ns['items']), 'items,', len(ns['G']), 'judged', file=sys.stderr)

"""Build croguana/racun-hr-v2 and croguana/zadaci-hr-v2, now v2.1 with the difficulty split (1 Dec 2026, user: mark the flawed datasets historical and
publish fixed ones). v2 = the published v1 rows with the v8.5 think policy applied
(prepared/minimind-posttraining-v8.5/think-policy/think_policy.py): a thinking block appears only when the prompt invites
it. Rows: same ids, same order; bare-answer prompts with a think block are split by difficulty (think_policy.hard: easy -> 
"think removed", hard -> "cue changed to an explicit invite, think kept"); uninvited thinking gets an invite cue. Worksheets
(sheet) and rows without thinking are byte-identical to v1. Writes publish/<repo>-v2/{data,source,README.md,stats.json}.
"""
import json, shutil, sys
from collections import Counter
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
CUR = HERE.parent
TP = CUR / 'prepared/minimind-posttraining-v8.5/think-policy'
sys.path.insert(0, str(TP))
import think_policy as T  # noqa: E402

for repo in ('racun-hr', 'zadaci-hr'):
    src, dst = HERE / repo, HERE / f'{repo}-v2'
    if dst.exists():
        shutil.rmtree(dst)
    (dst / 'source').mkdir(parents=True)
    stats = {}
    for part_dir in sorted((src / 'data').iterdir()):
        f = part_dir / 'train.parquet'; t = pq.read_table(f)
        out = dst / 'data' / part_dir.name; out.mkdir(parents=True)
        if 'messages' not in t.schema.names:  # worksheets: plain text, unchanged
            shutil.copy(f, out / 'train.parquet'); stats[part_dir.name] = dict(rows=t.num_rows, copied=True); continue
        rows, c = t.to_pylist(), Counter()
        for r in rows:
            msgs = [{k: v for k, v in m.items() if v is not None} for m in r['messages']]
            new, act = T.apply(msgs, r['id']); c[act] += 1
            r['messages'] = [dict(role=m['role'], content=m.get('content'), reasoning_content=m.get('reasoning_content')) for m in new]
            u = ' '.join(m['content'] for m in new if m['role'] == 'user')
            assert not (T.has_think(new[-1]) and not T.INVITE.search(u)), r['id']
        pq.write_table(pa.Table.from_pylist(rows, schema=t.schema), out / 'train.parquet')
        stats[part_dir.name] = dict(rows=len(rows), **c)
    for fname in ('gen.py',):
        shutil.copy(src / 'source' / fname, dst / 'source' / fname)
    shutil.copy(TP / 'think_policy.py', dst / 'source' / 'think_policy.py')
    shutil.copy(Path(__file__), dst / 'source' / 'build_v2_think.py')
    for p in (dst / 'source').glob('*.py'):  # local paths shortened as in v1
        s = p.read_text().replace('<TINYLMS>', '<TINYLMS>').replace('<HOME>', '<HOME>')
        p.write_text(s)
    if (src / 'croguana-500.png').exists():
        shutil.copy(src / 'croguana-500.png', dst / 'croguana-500.png')
    (dst / 'stats.json').write_text(json.dumps(stats, indent=1))
    print(repo, json.dumps({k: v for k, v in stats.items() if not v.get('copied')}))

"""Stage 1 for the curated v2 additions: clean, apply rule filters, score quality, write candidates.

python candidates.py finepdfs|fineweb2

For each parquet document (Croatian part of FinePDFs-Edu or FineWeb-2):
  - clean boilerplate lines (v1 heuristics.clean_text);
  - drop by rules: v1 heuristics.reject_reason (PDF text may contain lists), machine-translation domains (v1 list +
    hr. subdomain rule), Cyrillic, fewer than 7 diacritics per 100 words, Serbian markers;
  - score with the v1 fastText quality model (explanatory Croatian vs random web) -> 'q'.
Kept: work/<src>-candidates.jsonl {id,url,domain,words,q,edu,text}. Every decision is counted in work/<src>-counts.json,
and a 1-in-200 sample of rejects with reasons goes to work/<src>-rejects-sample.jsonl for reading.
Runs at low priority with a few worker processes, so the PC stays usable.

30 Nov 2026 (user: wire the Rust judge for the next run): the text judge (Cyrillic, clean_text, features,
reject_reason, diacritics) runs in `judge-rs-fast` (analysis/rust-factory-20261130/judge-rs-fast; byte-identical to
`judge` below on 61k test documents, ~120x faster per core). Python keeps the URL domain rule, fastText and the output.
CANDIDATES_JUDGE=python forces the old path; a missing binary falls back to it too. CANDIDATES_WORK overrides work/.
Pre-change copy: candidates.pre-rust.py.
"""
import glob
import subprocess
import json
import os
import re
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from urllib.parse import urlsplit

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
V1 = HERE.parent / 'minimind-pretrain-curated-v1'
sys.path.insert(0, str(V1 / 'deps'))
sys.path.insert(0, str(V1))
import heuristics as H  # noqa: E402
from select_classla import mt_domain, DIACRITIC  # noqa: E402

SOURCES = {
    'finepdfs': ('<DATA>/finepdfs-edu-hrv/data/hrv_Latn/*/*.parquet', True),
    'fineweb2': ('<DATA>/fineweb2-hrv/data/hrv_Latn/train/*.parquet', False),
}
WORK = Path(os.environ.get('CANDIDATES_WORK', HERE / 'work'))
JUDGE_RS = HERE.parents[1] / 'analysis/rust-factory-20261130/judge-rs-fast/target/release/judge-rs-fast'
USE_RS = os.environ.get('CANDIDATES_JUDGE', 'rust') == 'rust' and JUDGE_RS.exists()
_model = None


def norm(t, limit=600):
    return ' '.join(re.findall(r'\w+|[^\w\s]', t.casefold())[:limit])


def judge(text, url, list_ok):
    domain = (urlsplit(url).hostname or '').lower().removeprefix('www.')
    if mt_domain(domain):
        return 'machine-translation domain', None
    if H.CYRILLIC.search(text):
        return 'cyrillic', None
    t = H.clean_text(text)
    f = H.features(t)
    why = H.reject_reason(f, min_words=100, max_words=60000, list_ok=list_ok) if f['words'] else 'empty'
    if why:
        return why, None
    if 100 * len(DIACRITIC.findall(t)) / f['words'] < 7.0:
        return 'missing diacritics', None
    return None, (domain, f['words'], t)


def work(args):
    path, list_ok, src = args
    global _model
    if _model is None:
        os.nice(19)
        import fasttext
        _model = fasttext.load_model(str(V1 / 'work/quality.bin'))
    c, rej = Counter(), []
    out = WORK / f'{src}-parts' / (Path(path).parent.name + '-' + Path(path).stem + '.jsonl')
    fo = open(out.with_suffix('.tmp'), 'w')
    pf = pq.ParquetFile(path)
    cols = ['id', 'url', 'text'] + (['fw_edu_scores'] if src == 'finepdfs' else [])
    rs = None
    if USE_RS:  # one Rust process per file reads the same parquet text column, one decision line per row, in order
        rs = subprocess.Popen([str(JUDGE_RS), '--threads', '1', *(['--list-ok'] if list_ok else []), '--parquet', path],
                              stdout=subprocess.PIPE, text=True, encoding='utf-8', bufsize=1 << 20)
    for batch in pf.iter_batches(batch_size=2000, columns=cols):
        for r in batch.to_pylist():
            c['documents'] += 1
            if rs is None:
                why, ok = judge(r['text'], r['url'] or '', list_ok)
            else:
                d = json.loads(rs.stdout.readline())
                domain = (urlsplit(r['url'] or '').hostname or '').lower().removeprefix('www.')
                if mt_domain(domain):
                    why, ok = 'machine-translation domain', None
                elif 'r' in d:
                    why, ok = d['r'], None
                else:
                    why, ok = None, (domain, d['w'], d['t'])
            if why:
                c[why] += 1
                if c['documents'] % 200 == 0:
                    rej.append(dict(id=r['id'], url=r['url'], reason=why, text=r['text'][:1500]))
                continue
            domain, words, t = ok
            pairs = _model.f.predict(norm(t), 2, 0.0, 'strict')
            q = float({lab: p for p, lab in pairs}.get('__label__hq', 0.0))
            edu = max(r['fw_edu_scores']) if r.get('fw_edu_scores') else None
            c['kept'] += 1
            c['kept words'] += words
            fo.write(json.dumps(dict(id=r['id'], url=r['url'], domain=domain, words=words, q=round(q, 5), edu=edu,
                                     text=t), ensure_ascii=False) + '\n')
    if rs is not None:
        assert rs.stdout.readline() == '', 'judge-rs-fast returned more rows than the parquet file'
        assert rs.wait() == 0, 'judge-rs-fast failed'
        c['files judged by rust'] += 1
    fo.close()
    out.with_suffix('.tmp').replace(out)
    return c, rej


def main():
    src = sys.argv[1]
    pattern, list_ok = SOURCES[src]
    files = sorted(glob.glob(pattern))
    assert files, pattern
    (WORK / f'{src}-parts').mkdir(parents=True, exist_ok=True)
    total, rejects = Counter(), []
    with Pool(min(4, len(files))) as pool:
        for c, rej in pool.imap_unordered(work, [(f, list_ok, src) for f in files]):
            total.update(c)
            rejects += rej
            print(src, dict(c), flush=True)
    with open(WORK / f'{src}-candidates.jsonl', 'w') as out:
        for p in sorted((WORK / f'{src}-parts').glob('*.jsonl')):
            with open(p) as f:
                for line in f:
                    out.write(line)
    (WORK / f'{src}-counts.json').write_text(json.dumps(dict(files=files, **total), indent=1))
    with open(WORK / f'{src}-rejects-sample.jsonl', 'w') as f:
        for r in rejects:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('done', src, dict(total))


if __name__ == '__main__':
    main()

"""Choose search anchors for the JUNK_LINE literals (30 Nov 2026): for every lowercase pattern variant the Rust side
builds (ASCII-lowered literal, non-ASCII letters in both cases, anchored ones prefixed with '\\n'), pick the 4-byte
window that is rarest in a sample of real text, so the anchor filter rarely has to verify.
Only speed depends on this file: the Rust side verifies the whole pattern at every anchor hit, asserts that each anchor
occurs in its pattern, and falls back to the last 4 bytes for a variant missing here.
Usage: gen_anchors.py SAMPLE.jsonl  (writes gen/junk_anchors.txt: pattern hex <TAB> anchor hex)"""
import json, sys, collections
from pathlib import Path
GEN = Path(__file__).resolve().parent / 'gen'
members = collections.defaultdict(list)
for l in (GEN / 'classes.tsv').read_text().splitlines():
    m, r = (int(x, 16) for x in l.split('\t'))
    members[r].append(m)
rep = {m: r for r, ms in members.items() for m in ms}

pats = []
for l in (GEN / 'junk.txt').read_text().splitlines():
    if l == 'EMAIL':
        continue
    kind, lit = l.split('\t')
    vs = [b'\n' if kind == 'A' else b'']
    for ch in lit:
        c = ord(ch)
        opts = [chr(c).lower().encode()] if c < 128 else [chr(m).encode() for m in members[rep[c]]]
        vs = [v + o for v in vs for o in opts]
    pats += vs

text = []
for line in open(sys.argv[1], encoding='utf-8'):
    t = json.loads(line)['text']
    text.append('\n'.join(' '.join(x.split()) for x in t.split('\n')).encode().lower())
data = b'\n'.join(text)
# 4-byte anchors (3 for shorter patterns): the rarest window of each pattern variant
out = []
for p in pats:
    L = min(4, len(p))
    cands = sorted({p[i:i + L] for i in range(len(p) - L + 1)}, key=lambda a: (data.count(a), -p.rfind(a)))
    out.append(f'{p.hex()}\t{cands[0].hex()}\n')
(GEN / 'junk_anchors.txt').write_text(''.join(out))
print(len(out), 'anchors')

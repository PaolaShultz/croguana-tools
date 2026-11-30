"""Generate the tables for judge-rs-fast FROM THE PYTHON INTERPRETER that runs the pipeline (30 Nov 2026).

Extends judge-rs/gen_tables.py. Every assumption the hand-written Rust scanners rely on is asserted here against
Python's own `str` methods and `re` engine (scanning all 1,112,064 code points), so a different Python/Unicode version
or an edited heuristics.py either regenerates consistent tables or fails loudly.

Writes gen/:
  flags.bin     one byte per code point: 1 isalpha, 2 isdigit, 4 isupper, 8 re \\w, 16 isspace, 32 re \\d
  casefold.tsv  code point -> str.casefold() for every code point whose casefold differs
  classes.tsv   for every literal character of JUNK_LINE/SERBIAN/CROATIAN/ARCHAIC: each code point Python's re.I matches
                for it, with the literal (lowercase) as representative
  junk.txt      JUNK_LINE parsed into literal alternatives: L literal | A literal anchored at line start | D literal
                followed by one \\d char | EMAIL
  markers.txt   SERBIAN/CROATIAN/ARCHAIC parsed into E exact word | P word prefix | C word contains
  cyrillic.txt  the code points of CYRILLIC;  diacritic.txt  the code points of DIACRITIC
"""
import re, sys
from pathlib import Path
V1 = '<TINYLMS>/current/datasets/minimind-pretrain-curated-v1'
sys.path.insert(0, V1 + '/deps'); sys.path.insert(0, V1)
import heuristics as H
from select_classla import DIACRITIC

OUT = Path(__file__).resolve().parent / 'gen'
OUT.mkdir(exist_ok=True)
CPS = [c for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF]
BIG = ''.join(map(chr, CPS))


def cset(atom, fl=0):
    return {ord(m.group()) for m in re.finditer(atom, BIG, fl)}


W, WI, S, D, DI = cset(r'\w'), cset(r'\w', re.I), cset(r'\s'), cset(r'\d'), cset(r'\d', re.I)
assert W == WI and D == DI
flags = bytearray(0x110000)
for c in CPS:
    ch = chr(c); f = 0
    if ch.isalpha(): f |= 1
    if ch.isdigit(): f |= 2
    if ch.isupper(): f |= 4
    if c in W: f |= 8
    if ch.isspace(): f |= 16
    if c in D: f |= 32
    flags[c] = f
    assert (c in S) == ch.isspace(), c          # re \s == str.isspace == str.split() separators
    assert not (ch.isspace() and c in W), c     # collapsing whitespace never joins or splits \w runs
(OUT / 'flags.bin').write_bytes(bytes(flags))
# the scanner's ASCII byte table must agree with the code point table
for c in range(128):
    ch = chr(c)
    assert (ch.isalpha(), ch.isdigit(), ch.isupper()) == (ch.isascii() and ch.isalpha(), '0' <= ch <= '9', 'A' <= ch <= 'Z')
    assert (c in W) == (ch.isalnum() or ch == '_') and (c in D) == ('0' <= ch <= '9')
    assert ch.isspace() == (ch in ' \t\n\x0b\x0c\r\x1c\x1d\x1e\x1f')
# non-ASCII whitespace lead bytes the collapse scanner checks
assert {chr(c).encode()[0] for c in CPS if chr(c).isspace() and c >= 128} == {0xC2, 0xE1, 0xE2, 0xE3}
assert cset(r'[\w.+-]', re.I) == W | {ord('.'), ord('+'), ord('-')}
assert cset(r'[\w.-]', re.I) == W | {ord('.'), ord('-')}

with open(OUT / 'casefold.tsv', 'w') as f:
    for c in CPS:
        cf = chr(c).casefold()
        if cf != chr(c):
            f.write(f'{c:x}\t' + ' '.join(f'{ord(x):x}' for x in cf) + '\n')


def split_alts(s):
    out, depth, cur, i = [], 0, '', 0
    while i < len(s):
        ch = s[i]
        if ch == '\\':
            cur += s[i:i + 2]; i += 2; continue
        if ch == '[':
            j = s.index(']', i); cur += s[i:j + 1]; i = j + 1; continue
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
        if ch == '|' and depth == 0:
            out.append(cur); cur = ''
        else:
            cur += ch
        i += 1
    return out + [cur]


def expand(s):
    """Expand a regex made of literal characters, escaped punctuation, (a|b) groups, [abc] literal classes and `?`
    into the full list of literal strings it matches. Anything else raises."""
    items, i = [], 0
    while i < len(s):
        ch = s[i]
        if ch == '\\':
            assert not s[i + 1].isalnum(), s
            items.append([s[i + 1]]); i += 2
        elif ch == '(':
            depth, j = 1, i + 1
            while depth:
                depth += {'(': 1, ')': -1}.get(s[j], 0); j += 1
            body = s[i + 1:j - 1]
            items.append([x for a in split_alts(body) for x in expand(a)]); i = j
        elif ch == '[':
            j = s.index(']', i); body = s[i + 1:j]
            assert all(not c in '\\-^' for c in body), s
            items.append(list(body)); i = j + 1
        elif ch == '?':
            items[-1] = items[-1] + ['']; i += 1
        else:
            assert ch not in '.*+^$|){}', s
            items.append([ch]); i += 1
    res = ['']
    for opts in items:
        res = [r + o for r in res for o in opts]
    return res


lits = set()
junk = []
for alt in split_alts(H.JUNK_LINE.pattern):
    if alt == r'[\w.+-]+@[\w.-]+\.\w+':
        junk.append('EMAIL'); continue
    kind = 'L'
    if alt.startswith(r'^\s*'):
        kind, alt = 'A', alt[len(r'^\s*'):]
    elif alt.endswith(r'\d+'):
        kind, alt = 'D', alt[:-len(r'\d+')]
    for x in expand(alt):
        assert x and '\n' not in x
        junk.append(f'{kind}\t{x}'); lits.update(x)
assert H.JUNK_LINE.flags & re.I
(OUT / 'junk.txt').write_text(''.join(j + '\n' for j in junk))

markers = []
for name, p in (('SERBIAN', H.SERBIAN), ('CROATIAN', H.CROATIAN), ('ARCHAIC', H.ARCHAIC)):
    assert p.flags & re.I
    s = p.pattern
    assert s.startswith(r'\b(?:') and s.endswith(r')\b'), s[:12]
    for alt in split_alts(s[len(r'\b(?:'):-len(r')\b')]):
        alt = alt.removesuffix(r'\b')      # `vek[a]?\b` inside the group: redundant at a word end
        kind = 'E'
        if alt.startswith(r'\w*'):
            assert alt.endswith(r'\w*'); kind, alt = 'C', alt[3:-3]
        elif alt.endswith(r'\w*'):
            kind, alt = 'P', alt[:-3]
        for x in expand(alt):
            assert x and all(c.isalpha() for c in x), x
            markers.append(f'{name}\t{kind}\t{x}'); lits.update(x)
(OUT / 'markers.txt').write_text(''.join(m + '\n' for m in markers))

# Character classes of every literal under re.I; the scanners need them pairwise disjoint (or equal), ASCII literals
# may only pick up the four special non-ASCII forms below, and non-ASCII literals only their own upper/lower pair.
SPECIAL = {0x130: 'i', 0x131: 'i', 0x17F: 's', 0x212A: 'k'}
owner = {}
rows = []
for ch in sorted(lits):
    rep = ch.lower()
    assert len(rep) == 1
    members = cset(re.escape(ch), re.I)
    assert members == cset(re.escape(rep), re.I)
    for m in members:
        assert owner.get(m, rep) == rep, (ch, m)
        owner[m] = rep
    if ch.isascii():
        extra = {m for m in members if m >= 128}
        assert all(SPECIAL.get(m) == rep for m in extra), (ch, extra)
        assert {m for m in members if m < 128} == {ord(ch.lower()), ord(ch.upper())}
    else:
        assert members == {ord(ch.lower()), ord(ch.upper())}, (ch, members)
for m, rep in sorted(owner.items()):
    rows.append(f'{m:x}\t{ord(rep):x}\n')
for m, rep in SPECIAL.items():
    if rep in lits:
        assert owner[m] == rep
(OUT / 'classes.tsv').write_text(''.join(rows))

cyr, dia = cset(H.CYRILLIC.pattern, H.CYRILLIC.flags), cset(DIACRITIC.pattern, DIACRITIC.flags)
assert all(0x400 <= c <= 0x4FF for c in cyr)             # all have UTF-8 lead byte 0xD0 or 0xD1
assert all(0x100 <= c <= 0x17F for c in dia)             # all have UTF-8 lead byte 0xC4 or 0xC5
(OUT / 'cyrillic.txt').write_text(''.join(f'{c:x}\n' for c in sorted(cyr)))
(OUT / 'diacritic.txt').write_text(''.join(f'{c:x}\n' for c in sorted(dia)))
# reject_reason / features constants the Rust side hard-codes are checked by the equivalence run, STOP is exported:
(OUT / 'stop.txt').write_text(' '.join(sorted(H.STOP)) + '\n')
assert H.WORD.pattern == r'\w+'
print(len(junk), 'junk alternatives;', len(markers), 'marker alternatives;', len(owner), 'class members')

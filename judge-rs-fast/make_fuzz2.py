"""Scanner-targeted adversarial sample for judge-rs-fast (30 Nov 2026). Reads real FineWeb-2 JSONL {"text": ...} on
stdin, writes N seeded test documents aimed at the hand-written scanners of the fast port:

  whitespace / line splitting : empty lines, \\r\\n, \\r, U+2028/2029, U+0085, NBSP, U+1680, U+3000, U+FEFF/200B (not
                                space), \\x0b \\x0c \\x1c-\\x1f, runs of mixed whitespace, whitespace-only lines, NUL
  64-byte SIMD blocks         : 2/3/4-byte chars and words straddling block edges (random padding), very long lines,
                                thousands of tiny lines, words of 15/16/17 bytes (16-byte key edge), long words
  junk alternatives           : every literal in random case, with İ ı ſ K-sign and Č/č forms, at line start / middle /
                                end, `komentari (` + digits of other scripts and No-digits (², ½), tagovi:/oznake: behind
                                leading whitespace, e-mail edge cases, http/https/www, U+FFFD
  dedup / casefold            : repeated lines differing in case, ß/ss/ẞ, İ/i̇, K-sign/k, ſ/s, whitespace only
  markers                     : every SERBIAN/CROATIAN/ARCHAIC literal (exact, prefix+suffix, contains) in mixed case,
                                Turkish/Kelvin/long-s variants, ß inside, combining marks, near the decision thresholds
  output escaping             : \\x01-\\x08, \\x0e-\\x1b, \\x7f, quotes, backslashes
  JSON input                  : some lines ensure_ascii=True (\\uXXXX and surrogate pairs), extra keys before/after
Usage: make_fuzz2.py N [SEED] < real.jsonl > fuzz2.jsonl"""
import json, random, sys
from pathlib import Path

N = int(sys.argv[1])
rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 202611302)
GEN = Path(__file__).resolve().parent / 'gen'
real = [json.loads(l)['text'] for l in sys.stdin]
markers = [l.split('\t') for l in (GEN / 'markers.txt').read_text().splitlines()]
junk = [l.split('\t') for l in (GEN / 'junk.txt').read_text().splitlines() if l != 'EMAIL']

WS = [' ', '  ', '\t', '\r', '\x0b', '\x0c', '\x1c', '\x1d', '\x1e', '\x1f', '\x85', '\xa0', ' ', ' ',
      ' ', ' ', ' ', ' ', ' ', ' ', '　', ' \t \xa0 ']
NOT_WS = ['​', '﻿', '᠎', '\x00', '\x01', '\x08', '\x0e', '\x1b', '\x7f', '"', '\\', '\\n', '/']
SPECIAL = {'i': ['İ', 'ı', 'I'], 's': ['ſ', 'S'], 'k': ['K', 'K'], 'č': ['Č'], 'ć': ['Ć'], 'š': ['Š'],
           'ž': ['Ž'], 'đ': ['Đ']}
DIGITS = ['0', '7', '٣', '३', '৯', '３', '𝟘', '߁', '²', '½', '①', 'x', ' ']
WIDE = ['č', 'Ž', 'đ', '€', '…', '”', '»', '–', '𝐁', '😀', '𐍈', 'ǅ', '́', '̌', 'é', 'ß', 'ẞ', 'ﬁ', '²']
EMAILS = ['a@b.hr', 'x.y+z@mail-1.example.com', '@b.c', 'a@.c', 'a@b..c', 'a@b.', 'a@b', 'ž@đ.č', '_@_._',
          'a@b.c\n', '-@-.-', 'a@-.x', 'a@b.́', 'a @b.c', 'a@ b.c', '.@..a', 'a@b.²', '+@a.b']


def vary(word, p=0.3):
    out = []
    for ch in word:
        lo = ch.lower()
        r = rng.random()
        if lo in SPECIAL and r < p:
            out.append(rng.choice(SPECIAL[lo]))
        elif r < p + 0.2:
            out.append(ch.upper())
        else:
            out.append(ch)
    return ''.join(out)


def marker_word():
    name, kind, lit = rng.choice(markers)
    w = lit
    if kind in 'PC' and rng.random() < 0.7:
        w = w + rng.choice(['a', 'ima', 'u', 'ština', 'ćeg', '́', 'ß', 'İ', '_x', '2'])
    if kind == 'C' and rng.random() < 0.7:
        w = rng.choice(['p', 'za', 'ne', 'Ž', 'ss']) + w
    if rng.random() < 0.1:
        w = w.replace('s', 'ß', 1)
    return vary(w, 0.25)


def junk_piece():
    k, lit = rng.choice(junk)
    w = vary(lit, 0.2)
    if k == 'D':
        w += rng.choice(DIGITS) + rng.choice(['', '2)', ' komentara'])
    if k == 'A':
        w = rng.choice(['', ' ', '\t', '\xa0', '　 ']) + w
        return '\n' + w + ' ' + rng.choice(['x', 'vijesti, sport', ''])
    return w


def sentences(t):
    return [s for s in t.replace('\n', ' ').split('. ') if s.strip()]


def mutate(t, k, pool):
    for _ in range(k):
        p = rng.randrange(len(t) + 1)
        t = t[:p] + rng.choice(pool)() + t[p:]
    return t


def doc_inject():
    t = rng.choice(real)
    pool = [lambda: rng.choice(WS), lambda: rng.choice(NOT_WS), lambda: rng.choice(WIDE), marker_word,
            lambda: ' ' + marker_word() + ' ', junk_piece, lambda: rng.choice(EMAILS), lambda: '\n' * rng.randint(1, 3),
            lambda: '\r\n', lambda: rng.choice(DIGITS), lambda: '__' + rng.choice(['AB', 'X', 'ab', '', 'A_B']) + '__']
    return mutate(t, rng.randint(1, 30), pool)


def doc_markers():
    # real prose with a controlled number of marker words, around the serbian (>=2, > hr/2) and archaic (>=6) cuts
    words = rng.choice(real).split()
    for _ in range(rng.choice([1, 2, 3, 4, 6, 7, 9, 14])):
        words.insert(rng.randrange(len(words) + 1), marker_word())
    return ' '.join(words)


def doc_blocks():
    # words and multi-byte chars at every offset relative to 64-byte blocks and 16-byte keys
    out = []
    for _ in range(rng.randint(150, 700)):
        r = rng.random()
        if r < 0.15:
            w = 'a' * rng.choice([14, 15, 16, 17, 18, 31, 32, 33, 63, 64, 65]) + rng.choice(['', 'č', 'Č', 'ß', '𝐁'])
        elif r < 0.3:
            w = rng.choice(WIDE) * rng.randint(1, 5) + rng.choice(['je', 'i', 'se'])
        elif r < 0.4:
            w = marker_word()
        else:
            w = rng.choice(['je', 'i', 'u', 'na', 'da', 'se', 'kuća', 'Šibenik', 'ŽIVOT', 'što', 'već', 'Također',
                            'dobro', 'rijeka', 'prozor', 'čovjek', 'Đakovo', 'kći', 'ljudi', 'naš'])
        out.append(w)
        out.append(rng.choice([' '] * 12 + ['  ', '\n', '. ', '.\n', '\n\n', ' \r\n', ' ', ', ']))
    t = ''.join(out)
    if rng.random() < 0.3:
        t = t.replace('\n', ' ')  # one very long line
    return t


def doc_lines():
    # many tiny lines, duplicates in other case / casefold-equal forms, whitespace-only lines
    base = sentences(rng.choice(real))
    lines = []
    for _ in range(rng.randint(20, 400)):
        r = rng.random()
        if r < 0.5 and base:
            s = rng.choice(base) + '.'
        elif r < 0.6:
            s = rng.choice(WS) * rng.randint(0, 3)
        elif r < 0.7 and lines:
            s = rng.choice(lines)
            s = rng.choice([s.upper(), s.lower(), s.swapcase(), s.replace('ss', 'ß'), s.replace('ß', 'ss'),
                            s.replace('i', 'İ'), s.replace('k', 'K'), s.replace('s', 'ſ'), '  ' + s + ' \t'])
        elif r < 0.8:
            s = junk_piece().strip('\n')
        else:
            s = ' '.join(rng.choice(['je', 'da', 'se', 'Što', 'ŠTO', 'kuća', 'rijeka', marker_word()])
                         for _ in range(rng.randint(1, 8))) + rng.choice(['.', '', '!', '…', '”', '»', ')', ':', '?', '"'])
        lines.append(s)
    return rng.choice(['\n', '\r\n', '\n\n', '\n \n']).join(lines)


def doc_tiny():
    return rng.choice(['', ' ', '\n', '\n\n\n', '\t\r\n', ' ', 'a', 'Č', '__AB__', 'ab__CD__ef', '___X__',
                       '\x00', 'x@y.z', 'www.', 'tagovi:', '　tagovi: a', ' '.join(['riječ'] * 120),
                       ' '.join(['je'] * 150) + '.', 'đ' * 5000, ('kuća je lijepa. ' * 60).upper()])


KINDS = [(doc_inject, 0.35), (doc_markers, 0.25), (doc_blocks, 0.15), (doc_lines, 0.17), (doc_tiny, 0.08)]
for _ in range(N):
    r, acc = rng.random(), 0.0
    for f, w in KINDS:
        acc += w
        if r < acc:
            break
    t = f()
    if rng.random() < 0.15:
        t = t.upper()
    obj = {'text': t}
    if rng.random() < 0.1:
        obj = {'id': rng.randint(0, 9), 'text': t, 'url': 'https://x.hr/"a"', 'n': [1, {'b': None}]}
    sys.stdout.write(json.dumps(obj, ensure_ascii=rng.random() < 0.2) + '\n')

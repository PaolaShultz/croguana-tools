"""Tokenizer parity fuzz for screen-rs (1 Dec 2026). Writes OUT/tok-texts.jsonl ({"text"}) and OUT/tok-ref.jsonl
({"w": Python re.findall(r'\w+', text.lower()), "h": xxh3_64 of each ' '.join of 5 consecutive words, as strings}).
Texts: (1) random mixes of Croatian letters in both cases (č ć ž š đ, Č Ć Ž Š Đ, the dž/lj/nj digraph letters
U+01C4-01CC), digits, underscore, punctuation, mixed English words, decomposed diacritics (combining marks),
superscripts/fractions/roman numerals, connector punctuation, Greek sigma contexts, Turkish İ/ı, ß/ẞ, ligatures,
soft hyphen/ZWJ, emoji and random code points from the whole range; (2) an exhaustive pass that puts every
non-surrogate code point once inside and next to words and next to a capital sigma.
Usage: make_tok_fuzz.py OUT_DIR N SEED"""
import json, random, re, sys
from pathlib import Path
sys.path.insert(0, '<TINYLMS>/current/datasets/minimind-pretrain-curated-v1/deps')
import xxhash
out, N, seed = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
rnd = random.Random(seed)
W = re.compile(r'\w+', re.U)
hr = 'abcčćdđefghijklmnoprsštuvzž'
pools = [hr, hr.upper(), 'ǄǅǆǇǈǉǊǋǌ', '0123456789', '_', ' ' * 6 + '\n\t', '.,;:!?"\'()[]-–—…„“”‘’«»/\\@#%&*+=<>|~^`$',
         ''.join(map(chr, range(0x300, 0x370))), '²³¹½¼¾⁰⁴ⅠⅡⅫↀ①⑴٣३๓', '‿⁀⁔︳﹍＿', 'ΑΒΓΔΕΣσςΩαβγδεω', 'İıIi',
         'ßẞﬁﬂŉǰ', '­‍‌’·', '😀🎉👍🏽', 'ÀÉÎÕÜàéîõüÆæØøÅåŁłŃńŚśŹźŻżŐőŰű', 'АБВГабвгЉЊЏђћ']
words = ['the', 'Quick', 'BROWN', 'fox', 'jumps', 'kuća', 'ŽABA', 'Đurđevak', 'čovjek', 'Ćevapi', 'šuma', 'don\'t',
         'e-mail', 'x_y', 'v8.5', '2026.', 'ΟΔΟΣ', 'Σίσυφος', 'İstanbul', 'straße', 'naïve', 'café', 'čevap']
def rand_text():
    parts = []
    for _ in range(rnd.randint(1, 80)):
        r = rnd.random()
        if r < 0.35:
            parts.append(rnd.choice(words))
        elif r < 0.85:
            p = rnd.choice(pools); parts.append(''.join(rnd.choice(p) for _ in range(rnd.randint(1, 8))))
        else:
            cp = rnd.randrange(0x110000)
            while 0xD800 <= cp <= 0xDFFF:
                cp = rnd.randrange(0x110000)
            parts.append(chr(cp))
        parts.append(rnd.choice([' ', ' ', '', '\n', ', ']))
    return ''.join(parts)
texts = [rand_text() for _ in range(N)]
cps = [cp for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF]
for i in range(0, len(cps), 300):
    texts.append(' '.join(f'a{chr(c)}b Σ{chr(c)}α {chr(c)}Σ x{chr(c)}ΣA {chr(c).upper()}{chr(c)}' for c in cps[i:i + 300]))
with open(out / 'tok-texts.jsonl', 'w', encoding='utf-8') as ft, open(out / 'tok-ref.jsonl', 'w', encoding='utf-8') as fr:
    for t in texts:
        w = W.findall(t.lower())
        h = [str(xxhash.xxh3_64_intdigest(' '.join(w[i:i + 5]))) for i in range(len(w) - 4)]
        ft.write(json.dumps({'text': t}) + '\n')
        fr.write(json.dumps({'w': w, 'h': h}) + '\n')
print('tokenizer fuzz texts', len(texts), file=sys.stderr)

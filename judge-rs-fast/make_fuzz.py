"""Adversarial sample: real FineWeb-2 texts with Unicode edge cases injected (seeded). Characters chosen where Python
and Rust Unicode rules usually differ: Turkish i forms, Kelvin sign, long s, sharp s, combining marks, No-digits,
Python-only whitespace (U+001C-001F), NBSP/ogham/ideographic space, titlecase digraphs, marker words in odd case."""
import json, random, sys
rng = random.Random(20261130)
CH = list('İıKſßẞ́̌²½٣   \x1c\x1d\x1e\x1f\x85　​﻿_ǅǈǋ!…»”)') + [
    '__AB__', '__X__y__Z__', 'www.', 'a@b.hr', ' TAKOĐE ', ' Također ', ' RIEČ ', ' vrieme ', ' hiljadu ', ' ſveučilište ',
    ' GDJE ', ' gde ', ' vek ', ' veka ', ' veK ', ' kćİ ', ' tačno ', '\n\n', '\n- ', '\n1. ', ' Cookie ', ' KOLAČIĆ ', ' ↓ ',
    ' komentari (12 ', '\n tagovi: x\n', ' ŠTO ', ' Je ', ' će ', ' VEĆ ', ' 𝐁old ', ' ﬁ ', ' Ǆ ']
for line in sys.stdin:
    t = json.loads(line)['text']
    for _ in range(rng.randint(0, 40)):
        p = rng.randrange(len(t) + 1)
        t = t[:p] + rng.choice(CH) + t[p:]
    if rng.random() < 0.2:
        t = t.upper()
    if rng.random() < 0.1:
        t = t.replace('i', 'ı')
    sys.stdout.write(json.dumps({'text': t}, ensure_ascii=False) + '\n')

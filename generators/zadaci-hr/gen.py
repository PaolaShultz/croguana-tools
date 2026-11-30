"""zadaci-hr-v1: programmatic reasoning-format data for the gaps found in the v8.3 wide reading (29 Nov 2026, user request).

Source of the gaps: current/analysis/minimind-v83-failures-20261129/REPORT.md (addendum, 29 Nov 2026).

  wordprob4  word problems over all four operations and all two-step orders, the operation chosen from the story and
             named in the answer ("dijeli se jednako, pa dijelim"). Replaces the skew of the old word-problem SFT
             (52% "x then -").
  postotci   percent of a number, what percent, increase/decrease, reverse percent, percentage points, ratios,
             proportional and inverse proportional amounts, rates, map scale, fractions of a number, mixtures
  stanje     state tracking: turns and directions, coordinate moves, a robot with turns, apply a rule n times,
             alternating rules, sequences, list operations, swaps in a row, registers, relative position, queues
  jednadzbe  equations and inequalities: the rule (term moves across with the opposite operation; the sign turns
             when dividing by a negative), often as a think block with the bare answer (user idea)
  zapisi     find one fact in a long note (6-40 records, three layouts, needle at start/middle/end, a look-alike label,
             a later correction note, 15% asked for a field that is not there): the E6 loss
  logika     truth values of compound statements (balanced true/false), yes/no number questions (balanced Da/Ne),
             simple syllogisms (Da / Ne / ne može se zaključiti, balanced)
  sheet      pretrain documents: worksheets made of finished rows, then "Rješenja"

Provenance: every row is produced by this script (Python templates, white); all answers are computed. No teacher
model. Plain quotes only. Decontamination: racun-hr-v1's 10-word project screen and expression keys, plus a number
signature screen (a generated prompt whose multiset of numbers equals that of any wide-diagnostic, arithmetic-probe
or word-problem-dev item is dropped), plus exact text exclusion of the word-problem dev set.

python gen.py [--scale 1.0] [--no-screen]
"""
import argparse
import gzip
import json
import random
import re
import sys
from collections import Counter
from fractions import Fraction as Fr
from pathlib import Path

HERE = Path(__file__).resolve().parent
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location('racun_gen', HERE.parent / 'racun-hr-v1/gen.py')
R = importlib.util.module_from_spec(_spec)  # racun-hr-v1 helpers: grammar, screen, eval keys
_spec.loader.exec_module(R)

qn, slot, gpl, fem, name, NOUNS, GEN_NAME, s_ = R.qn, R.slot, R.gpl, R.fem, R.name, R.NOUNS, R.GEN_NAME, R.s_
CUR = R.CUR


def num(x):
    """Croatian number text: 12, 2,5, 0,75 (exact values only)."""
    x = Fr(x)
    if x.denominator == 1:
        return str(x.numerator)
    s = f'{float(x):.4f}'.rstrip('0').rstrip('.')
    assert Fr(s) == x, x
    return s.replace('.', ',')


def chat(user, assistant, reasoning=None):
    return R.chat(user, assistant, reasoning)


CUE = ['Odgovori samo konačnim rezultatom.', 'Napiši samo rezultat.', 'Samo odgovor, bez postupka.',
       'Odgovori kratko.', 'Daj samo konačni odgovor.']
LEAD = ['', '', '', 'Riješi korak po korak.\n', 'Objasni postupak.\n', 'Pokaži račun.\n']


def finish(rng, u, steps, answer, short):
    """Row with steps + answer, or (25%) a bare answer on a cue; a third of the bare rows keep the steps as reasoning."""
    if rng.random() < 0.25:
        r = rng.random()
        return chat(u + '\n' + rng.choice(CUE), short, '\n'.join(steps) if r < 0.35 else None)
    style = rng.randrange(3)
    if style == 0:
        body = '\n'.join(steps) + f'\nOdgovor: {answer}'
    elif style == 1:
        body = '\n'.join(f'{i + 1}. {s}' for i, s in enumerate(steps)) + f'\n\n{answer}'
    else:
        body = ' '.join(steps) + f' {answer}'
    return chat(rng.choice(LEAD) + u, body)


# ------------------------------------------------------------------ wordprob4
CONT = {  # nom, paucal, gen pl, acc sg, 'u svakoj ...' locative
    'kutija': ('kutija', 'kutije', 'kutija', 'kutiju', 'u svakoj kutiji', 'kutije'),
    'vrećica': ('vrećica', 'vrećice', 'vrećica', 'vrećicu', 'u svakoj vrećici', 'vrećice'),
    'košara': ('košara', 'košare', 'košara', 'košaru', 'u svakoj košari', 'košare'),
    'paket': ('paket', 'paketa', 'paketa', 'paket', 'u svakom paketu', 'pakete'),
    'tanjur': ('tanjur', 'tanjura', 'tanjura', 'tanjur', 'na svakom tanjuru', 'tanjure'),
    'red': ('red', 'reda', 'redova', 'red', 'u svakom redu', 'redove'),
}


def qc(n, c, acc=False):
    f = CONT[c]
    s = slot(n)
    return f'{n} {f[3] if (s == 0 and acc) else f[s]}'


def left(who, f, r, noun):
    """'Ostalo joj je 7 olovaka' (genitive plural) or '{who} sada ima 3 olovke' (where 'ostalo je' would not agree)."""
    return f'Ostalo {"joj" if f else "mu"} je {qn(r, noun)}.' if slot(r) == 2 else f'{who} sada ima {qn(r, noun, True)}.'


def dijel(n):
    return f'{n} ' + ('dio' if slot(n) == 0 else 'dijela' if slot(n) == 1 else 'dijelova')


def pb(n):
    return f'{n} ' + ('postotni bod' if slot(n) == 0 else 'postotna boda' if slot(n) == 1 else 'postotnih bodova')


def be(n):
    return 'su' if slot(n) == 1 else 'je'


def g_wordprob4(rng):
    noun = rng.choice(list(NOUNS))
    c = rng.choice(list(CONT))
    who, other = name(rng), name(rng)
    while other == who:
        other = name(rng)
    f = fem(who)
    G = gpl(noun)
    kind = rng.choice(['add', 'sub', 'mul', 'div_share', 'div_group', 'times_more',
                       'mul_add', 'mul_sub', 'add_div', 'sub_div', 'div_add', 'div_sub', 'add_mul', 'sub_mul'])
    loc = CONT[c][4]
    if kind == 'add':
        a, b = rng.randint(3, 400), rng.randint(3, 400)
        u = f'{who} ima {qn(a, noun, True)}. {"Dobila" if f else "Dobio"} je još {qn(b, noun, True)}. Koliko {G} sada ima?'
        r = a + b
        steps = [f'Dobiva još, pa zbrajam: {a} + {b} = {r}.']
        ans = f'{who} sada ima {qn(r, noun, True)}.'
        nums = (a, b)
    elif kind == 'sub':
        a = rng.randint(10, 500); b = rng.randint(2, a - 1)
        u = f'{who} ima {qn(a, noun, True)}. {"Potrošila" if f else "Potrošio"} je {qn(b, noun, True)}. Koliko {G} {"joj" if f else "mu"} je ostalo?'
        r = a - b
        steps = [f'Dio se troši, pa oduzimam: {a} - {b} = {r}.']
        ans = left(who, f, r, noun)
        nums = (a, b)
    elif kind == 'mul':
        k, m = rng.randint(2, 15), rng.randint(2, 25)
        u = f'{who} ima {qc(k, c, True)}. {loc[0].upper() + loc[1:]} {be(m)} {qn(m, noun)}. Koliko {G} ima ukupno?'
        r = k * m
        steps = [f'{k} {"jednake skupine" if slot(k) == 1 else "jednakih skupina"} po {m}, pa množim: {k} × {m} = {r}.']
        ans = f'Ukupno ima {qn(r, noun, True)}.'
        nums = (k, m)
    elif kind == 'div_share':
        k, m = rng.randint(2, 12), rng.randint(2, 25)
        t = k * m
        u = f'{who} ima {qn(t, noun, True)} i dijeli ih jednako među {k} prijatelja. Koliko {G} dobije svaki prijatelj?'
        steps = [f'Dijeli se na jednake dijelove, pa dijelim: {t} : {k} = {m}.']
        ans = f'Svaki prijatelj dobije {qn(m, noun, True)}.'
        r, nums = m, (t, k)
    elif kind == 'div_group':
        k, m = rng.randint(2, 20), rng.randint(2, 15)
        t = k * m
        u = f'{who} slaže {qn(t, noun, True)} u {CONT[c][5]} po {m}. Koliko {CONT[c][2]} {"joj" if f else "mu"} treba?'
        steps = [f'Tražim koliko puta {m} stane u {t}, pa dijelim: {t} : {m} = {k}.']
        ans = f'Treba {"joj" if f else "mu"} {qc(k, c)}.'
        r, nums = k, (t, m)
    elif kind == 'times_more':
        a, k = rng.randint(2, 60), rng.randint(2, 9)
        u = f'{who} ima {qn(a, noun, True)}, a {other} {k} puta više. Koliko {G} ima {other}?'
        r = a * k
        steps = [f'{k} puta više znači množenje: {a} × {k} = {r}.']
        ans = f'{other} ima {qn(r, noun, True)}.'
        nums = (a, k)
    elif kind == 'mul_add':
        k, m, e = rng.randint(2, 12), rng.randint(2, 20), rng.randint(1, 30)
        u = f'{who} ima {qc(k, c, True)} i {loc} {be(m)} {qn(m, noun)}. Uz to ima još {qn(e, noun, True)} izvan toga. Koliko {G} ima ukupno?'
        p = k * m; r = p + e
        steps = [f'Najprije jednake skupine: {k} × {m} = {p}.', f'Zatim dodajem ostatak: {p} + {e} = {r}.']
        ans = f'Ukupno ima {qn(r, noun, True)}.'
        nums = (k, m, e)
    elif kind == 'mul_sub':
        k, m = rng.randint(2, 12), rng.randint(3, 20)
        p = k * m; e = rng.randint(1, p - 1)
        u = f'{who} je {"kupila" if f else "kupio"} {qc(k, c, True)}, a {loc} {be(m)} {qn(m, noun)}. {"Poklonila" if f else "Poklonio"} je {qn(e, noun, True)} prijateljima. Koliko {G} {"joj" if f else "mu"} je ostalo?'
        r = p - e
        steps = [f'Najprije ukupno: {k} × {m} = {p}.', f'Zatim oduzimam poklonjene: {p} - {e} = {r}.']
        ans = left(who, f, r, noun)
        nums = (k, m, e)
    elif kind == 'add_div':
        k, m = rng.randint(2, 9), rng.randint(2, 20)
        t = k * m; a = rng.randint(1, t - 1); b = t - a
        u = f'{who} ima {qn(a, noun, True)}, a {other} {qn(b, noun, True)}. Sve zajedno podijele jednako među {k} prijatelja. Koliko {G} dobije svaki?'
        steps = [f'Najprije zbrajam: {a} + {b} = {t}.', f'Zatim dijelim jednako: {t} : {k} = {m}.']
        ans = f'Svaki dobije {qn(m, noun, True)}.'
        r, nums = m, (a, b, k)
    elif kind == 'sub_div':
        k, m = rng.randint(2, 9), rng.randint(2, 20)
        rest = k * m; e = rng.randint(1, 40); t = rest + e
        u = f'Od {t} {NOUNS[noun][2] if slot(t) == 2 else NOUNS[noun][1]} {e} ne valja. Ostatak se slaže u {CONT[c][5]} po {m}. Koliko {CONT[c][2]} se dobije?'
        steps = [f'Najprije oduzimam neispravne: {t} - {e} = {rest}.', f'Zatim dijelim na skupine po {m}: {rest} : {m} = {k}.']
        ans = f'{"Dobiju" if slot(k) == 1 else "Dobije"} se {qc(k, c)}.'
        r, nums = k, (t, e, m)
    elif kind == 'div_add':
        k, m, e = rng.randint(2, 9), rng.randint(2, 20), rng.randint(1, 15)
        t = k * m
        u = f'Učiteljica je jednako podijelila {qn(t, noun, True)} među {k} učenika. Među njima je i {who}. {"Ona" if f else "On"} je zatim {"dobila" if f else "dobio"} još {qn(e, noun, True)}. Koliko {G} sada ima {who}?'
        r = m + e
        steps = [f'Jednaka podjela: {t} : {k} = {m}.', f'Zatim zbrajam: {m} + {e} = {r}.']
        ans = f'{who} sada ima {qn(r, noun, True)}.'
        nums = (t, k, e)
    elif kind == 'div_sub':
        k, m = rng.randint(2, 9), rng.randint(3, 20)
        t = k * m; e = rng.randint(1, m - 1)
        u = f'Učiteljica je jednako podijelila {qn(t, noun, True)} među {k} učenika. Među njima je i {who}. {"Ona" if f else "On"} je zatim {"izgubila" if f else "izgubio"} {qn(e, noun, True)}. Koliko {G} {"joj" if f else "mu"} je ostalo?'
        r = m - e
        steps = [f'Jednaka podjela: {t} : {k} = {m}.', f'Zatim oduzimam izgubljene: {m} - {e} = {r}.']
        ans = left(who, f, r, noun)
        nums = (t, k, e)
    elif kind == 'add_mul':
        a, b, k = rng.randint(1, 12), rng.randint(1, 12), rng.randint(2, 12)
        u = f'{loc[0].upper() + loc[1:]} {be(a)} {a} crven{"a" if slot(a) == 0 else ("e" if slot(a) == 1 else "ih")} i {b} plav{"a" if slot(b) == 0 else ("e" if slot(b) == 1 else "ih")} kuglic{"a" if slot(b) == 0 else ("e" if slot(b) == 1 else "a")}. Koliko je kuglica u {k} {CONT[c][1] if slot(k) == 1 else CONT[c][2]}?'
        if c in ('paket', 'tanjur', 'red'):
            u = u.replace(f' u {k} {CONT[c][1] if slot(k) == 1 else CONT[c][2]}?', f' u {k} {CONT[c][1] if slot(k) == 1 else CONT[c][2]}?')
        s1 = a + b; r = s1 * k
        steps = [f'U jednoj skupini zbrajam: {a} + {b} = {s1}.', f'Zatim množim brojem skupina: {s1} × {k} = {r}.']
        ans = f'Ukupno je {r} kuglica.' if slot(r) == 2 else f'Ukupno {be(r)} {qn(r, "kuglica")}.'
        nums = (a, b, k)
    else:  # sub_mul
        p = rng.randint(4, 60); d = rng.randint(1, p - 1); k = rng.randint(2, 12)
        u = f'Ulaznica stoji {qn(p, "euro")}, a uz popust je {qn(d, "euro")} jeftinija. Koliko eura treba za {k} ulaznic{"e" if slot(k) == 1 else "a"} s popustom?'
        s1 = p - d; r = s1 * k
        steps = [f'Cijena s popustom: {p} - {d} = {s1}.', f'Za {k} ulaznica množim: {s1} × {k} = {r}.']
        ans = f'Treba {qn(r, "euro")}.'
        nums = (p, d, k)
    return finish(rng, u, steps, ans, str(r)), nums, u


# ------------------------------------------------------------------ postotci
PCTS = [1, 2, 4, 5, 10, 12, 15, 20, 25, 30, 35, 40, 50, 60, 70, 75, 80, 90]


def g_postotci(rng):
    kind = rng.choice(['of', 'what', 'change', 'reverse', 'twice', 'points', 'split', 'find', 'prop', 'inverse', 'rate',
                       'together', 'scale', 'frac', 'mix'])
    if kind == 'of':
        p = rng.choice(PCTS)
        n = rng.randint(1, 60) * (100 // __import__('math').gcd(100, p))
        r = Fr(n * p, 100)
        u = rng.choice([f'Koliko je {p}% od {n}?', f'Izračunaj {p}% od {n}.', f'Koliko iznosi {p} posto od {n}?'])
        steps = [f'{p}% znači {p} stotinki: {n} × {p} : 100.', f'{n} × {p} = {n * p}; {n * p} : 100 = {num(r)}.']
        return finish(rng, u, steps, f'{p}% od {n} je {num(r)}.', num(r)), (p, n), u
    if kind == 'what':
        p = rng.choice(PCTS); b = rng.randint(1, 40) * (100 // __import__('math').gcd(100, p)); a = b * p // 100
        u = rng.choice([f'Koliko je posto {a} od {b}?', f'Koliki postotak broja {b} čini {a}?', f'Koliki je postotak {a} od {b}?'])
        steps = [f'Dio dijelim cjelinom i množim sa 100: {a} : {b} × 100.', f'{a} : {b} = {num(Fr(a, b))}; {num(Fr(a, b))} × 100 = {p}.']
        return finish(rng, u, steps, f'{a} je {p}% od {b}.', f'{p}%'), (a, b), u
    if kind == 'change':
        p = rng.choice(PCTS[:16]); c = rng.randint(1, 50) * (100 // __import__('math').gcd(100, p)); up = rng.random() < 0.5
        d = c * p // 100; r = c + d if up else c - d
        u = f'Cijena od {qn(c, "euro")} {"poraste" if up else "padne"} za {p}%. Kolika je nova cijena?'
        steps = [f'{p}% od {c} je {c} × {p} : 100 = {d}.', f'{"Dodajem" if up else "Oduzimam"}: {c} {"+" if up else "-"} {d} = {r}.']
        return finish(rng, u, steps, f'Nova cijena je {qn(r, "euro")}.', qn(r, "euro")), (c, p), u
    if kind == 'reverse':
        p = rng.choice([5, 10, 20, 25, 50]); up = rng.random() < 0.5
        k = 100 + p if up else 100 - p
        o = rng.randint(1, 40) * (100 // __import__('math').gcd(100, k)) if True else 0
        o = o if (o * k) % 100 == 0 else o * 4
        v = o * k // 100
        u = f'Nakon {"poskupljenja" if up else "popusta"} od {p}% proizvod stoji {qn(v, "euro")}. Kolika je bila početna cijena?'
        steps = [f'Nova cijena je {k}% početne, odnosno {num(Fr(k, 100))} početne cijene.', f'Dijelim: {v} : {num(Fr(k, 100))} = {o}.',
                 f'Provjera: {p}% od {o} je {o * p // 100}, a {o} {"+" if up else "-"} {o * p // 100} = {v}.']
        return finish(rng, u, steps, f'Početna cijena bila je {qn(o, "euro")}.', qn(o, "euro")), (p, v), u
    if kind == 'twice':
        p = rng.choice([10, 20, 25, 50]); c = rng.choice([40, 80, 100, 120, 200, 400, 500, 800])
        up1 = c + c * p // 100; down = up1 - Fr(up1 * p, 100)
        u = f'Cijena od {c} eura najprije poraste za {p}%, a zatim padne za {p}%. Je li se vratila na početnu?'
        steps = [f'Poskupljenje: {c} + {c * p // 100} = {up1}.', f'Pojeftinjenje se računa od nove cijene: {p}% od {up1} je {num(Fr(up1 * p, 100))}; {up1} - {num(Fr(up1 * p, 100))} = {num(down)}.']
        return finish(rng, u, steps, f'Ne. Na kraju je {num(down)} eura, jer se drugi postotak računa od veće osnovice.', f'Ne, {num(down)} eura'), (c, p), u
    if kind == 'points':
        a = rng.choice([10, 20, 25, 40, 50]); b = a + rng.choice([2, 5, 10, 15, 20])
        rel = Fr(b - a, a) * 100
        u = f'Udio je porastao s {a}% na {b}%. Za koliko postotnih bodova, a za koliko posto?'
        steps = [f'Razlika udjela: {b} - {a} = {pb(b - a)}.', f'Relativni rast: {b - a} : {a} × 100 = {num(rel)}%.']
        return finish(rng, u, steps, f'Rast je {pb(b - a)}, odnosno {num(rel)}%.', f'{pb(b - a)}; {num(rel)}%'), (a, b), u
    if kind == 'split':
        a, b = rng.randint(1, 7), rng.randint(1, 7); k = rng.randint(2, 30); t = (a + b) * k
        who, other = name(rng), name(rng)
        while other == who:
            other = name(rng)
        u = f'{who} i {other} dijele {qn(t, "euro", True)} u omjeru {a}:{b}. Koliko dobije svatko?'
        steps = [f'Ukupno dijelova: {a} + {b} = {a + b}.', f'Jedan dio: {t} : {a + b} = {k}.', f'{who}: {a} × {k} = {a * k}; {other}: {b} × {k} = {b * k}.']
        return finish(rng, u, steps, f'{who} dobije {qn(a * k, "euro", True)}, a {other} {qn(b * k, "euro", True)}.', f'{a * k} i {b * k}'), (t, a, b), u
    if kind == 'find':
        a, b = rng.randint(1, 9), rng.randint(1, 9); k = rng.randint(2, 15); y = b * k
        u = f'Omjer A:B je {a}:{b}, a B iznosi {y}. Koliki je A?'
        steps = [f'Jedan dio: {y} : {b} = {k}.', f'A ima {dijel(a)}: {a} × {k} = {a * k}.']
        return finish(rng, u, steps, f'A iznosi {a * k}.', str(a * k)), (a, b, y), u
    if kind == 'prop':
        k = rng.randint(2, 9); price = rng.randint(1, 30); n = rng.randint(2, 15)
        while n == k:
            n = rng.randint(2, 15)
        noun = rng.choice(['bilježnica', 'olovka', 'knjiga', 'lopta'])
        u = f'{qn(k, noun).capitalize()} {"stoje" if slot(k) == 1 else "stoji"} {qn(k * price, "euro")}. Koliko stoji {qn(n, noun)}?'
        u = u.replace(' stoji ', ' stoji ')
        steps = [f'Jedna stoji {k * price} : {k} = {price} eura.', f'{n} × {price} = {n * price}.']
        return finish(rng, u, steps, f'{qn(n, noun).capitalize()} {"stoje" if slot(n) == 1 else "stoji"} {qn(n * price, "euro")}.', qn(n * price, "euro")), (k, k * price, n), u
    if kind == 'inverse':
        w = rng.randint(2, 12); h = rng.randint(2, 24); tot = w * h
        divs = [d for d in range(2, 25) if tot % d == 0 and d != w]
        if not divs:
            return g_postotci(rng)
        w2 = rng.choice(divs)
        u = f'{w} jednako brz{"a" if slot(w) == 1 else "ih"} radnika {"završe" if slot(w) == 1 else "završi"} posao za {qn(h, "sat", True)}. Za koliko sati isti posao {"završe" if slot(w2) == 1 else "završi"} {w2} radnika, uz isti tempo?'
        steps = [f'Posao je {w} × {h} = {tot} radnih sati.', f'Više radnika, manje vremena: {tot} : {w2} = {tot // w2}.']
        return finish(rng, u, steps, f'{w2} radnika {"završe" if slot(w2) == 1 else "završi"} posao za {qn(tot // w2, "sat", True)}.', qn(tot // w2, "sat")), (w, h, w2), u
    if kind == 'rate':
        r1, r2, t = rng.randint(2, 30), rng.randint(2, 30), rng.randint(2, 10)
        u = f'Jedan stroj napravi {r1} dijelova na sat, a drugi {r2}. Koliko dijelova naprave zajedno za {qn(t, "sat", True)}?'
        u = re.sub(r'(\d+) dijelova', lambda m: f'{m.group(1)} ' + ('dio' if slot(int(m.group(1))) == 0 else 'dijela' if slot(int(m.group(1))) == 1 else 'dijelova'), u)
        s = r1 + r2
        steps = [f'Zajedno na sat: {r1} + {r2} = {s}.', f'Za {qn(t, "sat", True)}: {s} × {t} = {s * t}.']
        return finish(rng, u, steps, f'Zajedno naprave {s * t} dijelova.' if slot(s * t) == 2 else f'Zajedno naprave {s * t} ' + ('dio.' if slot(s * t) == 0 else 'dijela.'), str(s * t)), (r1, r2, t), u
    if kind == 'together':
        a, b = rng.choice([(2, 2), (3, 6), (4, 4), (4, 12), (6, 12), (10, 15), (12, 24), (20, 30), (6, 6), (8, 24), (5, 20), (12, 12), (9, 18), (15, 30)])
        r = Fr(a * b, a + b)
        u = f'Jedna slavina napuni bazen za {qn(a, "sat", True)}, a druga za {qn(b, "sat", True)}. Za koliko sati ga napune zajedno?'
        steps = [f'Za sat prva napuni 1/{a}, a druga 1/{b} bazena.', f'Zajedno: 1/{a} + 1/{b} = {Fr(1, a) + Fr(1, b)} bazena na sat.', f'Vrijeme: 1 : {Fr(1, a) + Fr(1, b)} = {num(r)}.']
        return finish(rng, u, steps, f'Zajedno ga napune za {num(r)} h.', f'{num(r)} h'), (a, b), u
    if kind == 'scale':
        s = rng.choice([10000, 20000, 25000, 50000, 100000, 200000]); d = rng.randint(1, 20)
        cm = s * d; m = cm // 100; km = Fr(m, 1000)
        u = f'Na karti mjerila 1:{s} udaljenost je {d} cm. Kolika je stvarna udaljenost u kilometrima?'
        steps = [f'1 cm na karti je {s} cm u stvarnosti.', f'{d} × {s} = {cm} cm = {m} m = {num(km)} km.']
        return finish(rng, u, steps, f'Stvarna udaljenost je {num(km)} km.', f'{num(km)} km'), (s, d), u
    if kind == 'frac':
        q, word = rng.choice([(2, 'polovina'), (3, 'trećina'), (4, 'četvrtina'), (5, 'petina'), (10, 'desetina')])
        n = q * rng.randint(2, 40); k = rng.randint(1, q - 1) if q > 2 else 1
        fw = {2: ('polovina', 'polovine'), 3: ('trećina', 'trećine'), 4: ('četvrtina', 'četvrtine'), 5: ('petina', 'petine'), 10: ('desetina', 'desetina')}[q]
        frac_word = fw[0] if k == 1 else (f'{R.words(k) if k != 2 else "dvije"} {fw[1]}' if k < 5 else f'{R.words(k)} {fw[1] if q != 10 else "desetina"}')
        rest = rng.random() < 0.5
        r = n * k // q
        if rest:
            u = f'Od {n} učenika {frac_word} ide na izlet. Koliko učenika ne ide?'
            steps = [(f'{frac_word.capitalize()} od {n}: {n} : {q} × {k} = {r}.' if k > 1 else f'{frac_word.capitalize()} od {n}: {n} : {q} = {r}.'), f'Ne ide: {n} - {r} = {n - r}.']
            return finish(rng, u, steps, f'Na izlet ne ide {qn(n - r, "učenik")}.', str(n - r)), (n, q, k), u
        u = f'Koliko je {frac_word} od {n}?'
        steps = [f'Dijelim na {q} {"jednaka dijela" if q < 5 else "jednakih dijelova"}: {n} : {q} = {n // q}.'] + ([f'Uzimam {dijel(k)}: {n // q} × {k} = {r}.'] if k > 1 else [])
        return finish(rng, u, steps, f'{frac_word.capitalize()} od {n} je {r}.', str(r)), (n, q, k), u
    a, b = rng.randint(1, 9), rng.randint(1, 19)  # mix
    t = a + b; fr = Fr(a, t)
    u = f'Pomiješano je {qn(a, "litra") if False else str(a) + (" litra" if slot(a) == 0 else " litre" if slot(a) == 1 else " litara")} soka i {b} {"litra" if slot(b) == 0 else "litre" if slot(b) == 1 else "litara"} vode. Koliki je dio smjese sok?'
    steps = [f'Ukupno: {a} + {b} = {t} litara.', f'Udio soka: {a}/{t}' + (f' = {fr.numerator}/{fr.denominator}' if fr.denominator != t else '') + '.']
    pct = fr * 100
    ans_pct = f', odnosno {num(pct)}%' if (pct.denominator in (1, 2, 4, 5)) else ''
    return finish(rng, u, steps, f'Sok je {fr.numerator}/{fr.denominator} smjese{ans_pct}.', f'{fr.numerator}/{fr.denominator}'), (a, b), u


# ------------------------------------------------------------------ stanje
DIRS = ['sjever', 'istok', 'jug', 'zapad']
PREMA = {'sjever': 'sjeveru', 'istok': 'istoku', 'jug': 'jugu', 'zapad': 'zapadu'}
STEP = {'sjever': (0, 1), 'istok': (1, 0), 'jug': (0, -1), 'zapad': (-1, 0)}
ADV = {'sjever': 'sjeverno', 'istok': 'istočno', 'jug': 'južno', 'zapad': 'zapadno'}
TURN = {'desno': 1, 'lijevo': -1, 'okret': 2}
TURNW = {'desno': 'desno', 'lijevo': 'lijevo', 'okret': 'okret za 180°'}


def pt(p):
    return f'({p[0]}, {p[1]})'


def lst(xs):
    return '[' + ', '.join(str(x) for x in xs) + ']'


def g_stanje(rng):
    kind = rng.choice(['turns', 'moves', 'robot', 'rule', 'alt', 'seq', 'list', 'swap', 'reg', 'rel', 'queue'])
    if kind == 'turns':
        d = rng.choice(DIRS); n = rng.randint(1, 6)
        ts = [rng.choice(['desno', 'lijevo', 'desno', 'lijevo', 'okret']) for _ in range(n)]
        u = f'Gledaš prema {PREMA[d]}. Okreni se redom: {", ".join(TURNW[t] for t in ts)}. Kamo sada gledaš?'
        cur, steps = d, []
        for t in ts:
            nxt = DIRS[(DIRS.index(cur) + TURN[t]) % 4]
            steps.append(f'{TURNW[t].capitalize()}: {cur} → {nxt}.')
            cur = nxt
        return finish(rng, u, steps, f'Gledaš prema {PREMA[cur]}.', cur), (n,), u
    if kind == 'moves':
        p = (rng.randint(-5, 5), rng.randint(-5, 5)); n = rng.randint(1, 5)
        mv = [(rng.choice(DIRS), rng.randint(1, 9)) for _ in range(n)]
        u = f'Kreneš iz točke {pt(p)} (x raste prema istoku, y prema sjeveru). Ideš: ' + ', '.join(f'{k} {ADV[d]}' for d, k in mv) + '. Gdje si na kraju?'
        steps = []
        for d, k in mv:
            q = (p[0] + STEP[d][0] * k, p[1] + STEP[d][1] * k)
            steps.append(f'{k} {ADV[d]}: {pt(p)} → {pt(q)}.')
            p = q
        return finish(rng, u, steps, f'Na kraju si u točki {pt(p)}.', pt(p)), tuple(k for _, k in mv), u
    if kind == 'robot':
        d = rng.choice(DIRS); p = (0, 0); n = rng.randint(2, 6)
        cmds = []
        for i in range(n):
            cmds.append(('N', rng.randint(1, 5)) if i % 2 == 0 or rng.random() < 0.3 else (rng.choice(['desno', 'lijevo']), 0))
        u = (f'Robot stoji u (0, 0) i gleda prema {PREMA[d]}. Naredbe: ' + ', '.join(f'naprijed {k}' if c == 'N' else c for c, k in cmds)
             + '. Gdje je robot i kamo gleda?')
        steps = []
        for c, k in cmds:
            if c == 'N':
                q = (p[0] + STEP[d][0] * k, p[1] + STEP[d][1] * k)
                steps.append(f'Naprijed {k} prema {PREMA[d]}: {pt(p)} → {pt(q)}.')
                p = q
            else:
                nd = DIRS[(DIRS.index(d) + TURN[c]) % 4]
                steps.append(f'{c.capitalize()}: {d} → {nd}.')
                d = nd
        return finish(rng, u, steps, f'Robot je u {pt(p)} i gleda prema {PREMA[d]}.', f'{pt(p)}, {d}'), tuple(k for c, k in cmds if k), u
    if kind == 'rule':
        s = rng.randint(1, 20); n = rng.randint(2, 7)
        op, a = rng.choice([('dodaj', rng.randint(2, 15)), ('oduzmi', rng.randint(2, 9)), ('pomnoži s', rng.choice([2, 3])), ('udvostruči', 2)])
        x, steps = s, []
        for i in range(n):
            y = x + a if op == 'dodaj' else x - a if op == 'oduzmi' else x * a
            sym = '+' if op == 'dodaj' else '-' if op == 'oduzmi' else '×'
            steps.append(f'{i + 1}. put: {x} {sym} {a} = {y}.')
            x = y
        rule = f'"{op} {a}"' if op != 'udvostruči' else '"udvostruči"'
        if op == 'pomnoži s':
            rule = f'"pomnoži {s_(a)} {a}"'
        u = f'Počni od {s}. Primijeni pravilo {rule} {n} puta. Koji je konačni broj?'
        return [*finish(rng, u, [f'Pravilo primjenjujem točno {n} puta, svaki put na prethodni rezultat.'] + steps, f'Konačni broj je {x}.', str(x))], (s, a, n), u
    if kind == 'alt':
        s = rng.randint(1, 20); a, b = rng.randint(1, 9), rng.randint(1, 9); n = rng.randint(2, 8)
        x, steps = s, []
        for i in range(1, n + 1):
            y = x + a if i % 2 else x - b
            steps.append(f'Korak {i} ({"neparan" if i % 2 else "paran"}): {x} {"+" if i % 2 else "-"} {a if i % 2 else b} = {y}.')
            x = y
        u = f'Počni od {s}. Na neparnom koraku dodaj {a}, na parnom oduzmi {b}. Napravi {n} koraka. Koji je rezultat?'
        return finish(rng, u, steps, f'Rezultat je {x}.', str(x)), (s, a, b, n), u
    if kind == 'seq':
        n = rng.randint(5, 10)
        if rng.random() < 0.5:
            a, d = rng.randint(-10, 30), rng.choice([-5, -3, -2, 2, 3, 4, 5, 7, 10])
            xs = [a + i * d for i in range(n)]
            u = f'Niz počinje brojem {a}, a svaki sljedeći član je za {abs(d)} {"veći" if d > 0 else "manji"}. Napiši prvih {n} članova.'
            steps = [f'{xs[i]} {"+" if d > 0 else "-"} {abs(d)} = {xs[i + 1]}' for i in range(min(n - 1, 4))] + (['i tako dalje.'] if n > 5 else [])
        else:
            a, b = rng.choice([(1, 2), (2, 1), (2, 3), (3, 1), (1, 3), (2, 2), (3, 4), (1, 4), (4, 1), (5, 2)])
            xs = [a, b]
            while len(xs) < n:
                xs.append(xs[-1] + xs[-2])
            u = f'Niz počinje s {a}, {b}; svaki sljedeći član je zbroj prethodna dva. Napiši prvih {n} članova.'
            steps = [f'{xs[i]} + {xs[i + 1]} = {xs[i + 2]}' for i in range(n - 2)]
        return finish(rng, u, [s if s.endswith('.') else s + '.' for s in steps], 'Članovi: ' + ', '.join(map(str, xs)) + '.', ', '.join(map(str, xs))), (a, n), u
    if kind == 'list':
        xs = [rng.randint(1, 9) for _ in range(rng.randint(4, 8))]
        op = rng.choice(['dedupe', 'filter', 'filtermap', 'sort', 'sortd', 'rev', 'count', 'max', 'sum', 'every2'])
        if op == 'dedupe':
            out, seen, steps = [], set(), []
            for x in xs:
                steps.append(f'{x}: {"već postoji, preskačem" if x in seen else "prvi put, zadržavam"}.')
                if x not in seen:
                    seen.add(x); out.append(x)
            u = f'Iz liste {lst(xs)} zadrži samo prvo pojavljivanje svakog broja, bez sortiranja.'
            return finish(rng, u, steps, f'Rezultat: {lst(out)}.', lst(out)), tuple(xs), u
        if op in ('filter', 'filtermap'):
            k = rng.randint(2, 6); m = rng.randint(2, 5)
            keep = [x for x in xs if x > k]
            out = [x * m for x in keep] if op == 'filtermap' else keep
            u = (f'Iz liste {lst(xs)} zadrži brojeve veće od {k}' + (f' i svaki pomnoži {s_(m)} {m}' if op == 'filtermap' else '') + ', uz isti redoslijed.')
            steps = [f'Veći od {k}: {lst(keep)}.'] + ([f'Množim {s_(m)} {m}: {lst(out)}.'] if op == 'filtermap' else [])
            return finish(rng, u, steps, f'Rezultat: {lst(out)}.', lst(out)), tuple(xs), u
        if op in ('sort', 'sortd'):
            out = sorted(xs, reverse=op == 'sortd')
            u = f'Poredaj listu {lst(xs)} od {"najmanjeg prema najvećem" if op == "sort" else "najvećeg prema najmanjem"}.'
            return finish(rng, u, [f'Najmanji je {min(xs)}, najveći {max(xs)}.'], f'Rezultat: {lst(out)}.', lst(out)), tuple(xs), u
        if op == 'rev':
            u = f'Napiši listu {lst(xs)} obrnutim redoslijedom.'
            return finish(rng, u, [f'Zadnji element {xs[-1]} postaje prvi.'], f'Rezultat: {lst(xs[::-1])}.', lst(xs[::-1])), tuple(xs), u
        if op == 'count':
            x = rng.choice(xs); c = xs.count(x)
            u = f'Koliko se puta broj {x} pojavljuje u listi {lst(xs)}?'
            pos = [str(i + 1) for i, y in enumerate(xs) if y == x]
            return finish(rng, u, [f'{x} je na mjestima: {", ".join(pos)}.'], f'Broj {x} pojavljuje se {c} put{"a" if slot(c) == 1 else "" if slot(c) == 0 else "a"}.', str(c)), tuple(xs), u
        if op == 'max':
            u = f'Koji je najveći broj u listi {lst(xs)} i na kojem je mjestu prvi put?'
            m = max(xs)
            return finish(rng, u, [f'Uspoređujem redom i pamtim najveći: {m}.'], f'Najveći je {m}, prvi put na {xs.index(m) + 1}. mjestu.', f'{m}, {xs.index(m) + 1}. mjesto'), tuple(xs), u
        if op == 'sum':
            u = f'Koliki je zbroj svih brojeva u listi {lst(xs)}?'
            run, steps = 0, []
            for x in xs:
                steps.append(f'{run} + {x} = {run + x}')
                run += x
            return finish(rng, u, ['; '.join(steps) + '.'], f'Zbroj je {run}.', str(run)), tuple(xs), u
        out = xs[::2]
        u = f'Iz liste {lst(xs)} uzmi svaki drugi element, počevši od prvog.'
        return finish(rng, u, [f'Uzimam 1., 3., 5. ... element.'], f'Rezultat: {lst(out)}.', lst(out)), tuple(xs), u
    if kind == 'swap':
        row = rng.sample(list('ABCDEFG'), rng.randint(3, 6)); n = rng.randint(1, 4)
        sw = [tuple(rng.sample(row, 2)) for _ in range(n)]
        u = f'Kutije stoje u redu slijeva nadesno: {", ".join(row)}. Zamijeni redom: ' + ', '.join(f'{a} i {b}' for a, b in sw) + '. Kakav je red?'
        cur, steps = row[:], []
        for a, b in sw:
            i, j = cur.index(a), cur.index(b)
            cur[i], cur[j] = cur[j], cur[i]
            steps.append(f'Zamjena {a} i {b}: {", ".join(cur)}.')
        return finish(rng, u, steps, f'Red je: {", ".join(cur)}.', ', '.join(cur)), (n,), u
    if kind == 'reg':
        a, b = rng.randint(1, 20), rng.randint(1, 20)
        ops = []
        for _ in range(rng.randint(2, 4)):
            t = rng.choice(['A', 'B'])
            o = rng.choice(['A + B', 'A - B', 'B - A', f'{t} + {rng.randint(1, 9)}', f'{t} × 2'])
            ops.append((t, o))
        u = f'Na početku je A = {a}, B = {b}. Izvrši redom: ' + '; '.join(f'{t} = {o}' for t, o in ops) + '. Koliko su A i B na kraju?'
        steps = []
        for t, o in ops:
            v = eval(o.replace('×', '*'), {}, {'A': a, 'B': b})
            expr = o.replace('A', str(a)).replace('B', str(b))
            steps.append(f'{t} = {expr} = {v}.')
            a, b = (v, b) if t == 'A' else (a, v)
        return finish(rng, u, steps, f'Na kraju je A = {a}, B = {b}.', f'A = {a}, B = {b}'), (len(ops),), u
    if kind == 'rel':
        rel = rng.choice([('lijevo', 'desno'), ('desno', 'lijevo'), ('iznad', 'ispod'), ('ispod', 'iznad'),
                          ('sjeverno', 'južno'), ('južno', 'sjeverno'), ('istočno', 'zapadno'), ('zapadno', 'istočno'),
                          ('ispred', 'iza'), ('iza', 'ispred')])
        x, y = rng.sample(['A', 'B', 'C', 'D', 'K', 'M'], 2)
        u = f'{x} je {rel[0]} od {y}. Gdje je {y} u odnosu na {x}?'
        return finish(rng, u, [f'Odnos se obrće: ako je {x} {rel[0]} od {y}, onda je {y} {rel[1]} od {x}.'], f'{y} je {rel[1]} od {x}.', rel[1]), (), u
    k, m = rng.randint(2, 30), rng.randint(2, 30)  # queue
    who = name(rng)
    t = k + m - 1
    u = f'U redu je {who} {k}. od početka i {m}. od kraja. Koliko je ljudi u redu?'
    steps = [f'{k} + {m} = {k + m}, ali je {who} tako {"brojana" if fem(who) else "brojan"} dvaput.', f'{k + m} - 1 = {t}.']
    return finish(rng, u, steps, f'U redu je {t} ljudi.' if slot(t) == 2 else f'U redu {"su" if slot(t) == 1 else "je"} {t} {"čovjeka" if slot(t) == 1 else "čovjek"}.', str(t)), (k, m), u


# ------------------------------------------------------------------ logika
OPS = {
    'i': (lambda p, q: p and q, '"{a} i {b}" je istinito samo ako su obje istinite'),
    'ili': (lambda p, q: p or q, '"{a} ili {b}" je istinito ako je barem jedna istinita'),
    'xor': (lambda p, q: p != q, '"točno jedna od {a} i {b}" je istinito ako se razlikuju'),
    'ako': (lambda p, q: (not p) or q, '"ako {a}, onda {b}" je lažno samo kad je {a} istinito, a {b} lažno'),
    'akko': (lambda p, q: p == q, '"{a} ako i samo ako {b}" je istinito kad su jednake'),
}
TXT = {'i': '{a} i {b}', 'ili': '{a} ili {b}', 'xor': 'točno jedna od {a} i {b}', 'ako': 'ako {a}, onda {b}', 'akko': '{a} ako i samo ako {b}'}
LOGIC_TARGET = [0]


def tv(x, w):
    return w[0] if x else w[1]


def g_logika(rng):
    kind = rng.choice(['truth', 'truth', 'truth2', 'yesno', 'yesno', 'syl'])
    want = rng.random() < 0.5  # balance: the target answer is drawn first, items are resampled until they match
    for _ in range(200):
        if kind in ('truth', 'truth2'):
            w = rng.choice([('istinit', 'lažan', 'istinita', 'lažna', 'istinito', 'lažno'), ('točan', 'netočan', 'točna', 'netočna', 'točno', 'netočno')])
            F = lambda x: w[2] if x else w[3]   # izjava (f)
            M = lambda x: w[0] if x else w[1]   # izraz (m)
            V = lambda x: w[4] if x else w[5]   # value label
            a, b = rng.choice([('P', 'Q'), ('A', 'B'), ('X', 'Y'), ('M', 'N')])
            va, vb = rng.random() < 0.5, rng.random() < 0.5
            op = rng.choice(list(OPS))
            neg = rng.random() < 0.3
            ask_label = rng.random() < 0.4
            if kind == 'truth':
                inner = OPS[op][0](va, vb)
                val = (not inner) if neg else inner
                if val != want:
                    continue
                expr = TXT[op].format(a=a, b=b)
                e2 = f'ne ({expr})' if neg else expr
                if ask_label:
                    u = f'Izjava {a} je {F(va)}, a izjava {b} {F(vb)}. Odredi vrijednost izraza "{e2}". Odgovori: {w[4]} ili {w[5]}.'
                else:
                    u = f'Izjava {a} je {F(va)}, a izjava {b} {F(vb)}. Je li izraz "{e2}" {w[0]} ili {w[1]}?'
                steps = [OPS[op][1].format(a=a, b=b) + '.', f'{a}: {V(va)}, {b}: {V(vb)}, pa "{expr}": {V(inner)}.']
                if neg:
                    steps.append(f'Negacija obrće vrijednost: {V(val)}.')
                ans = f'Vrijednost je: {V(val)}.' if ask_label else f'Izraz je {M(val)}.'
                return finish(rng, u, steps, ans, V(val) if ask_label else M(val).capitalize() + '.'), (), u
            c = 'R' if a == 'P' else 'C' if a == 'A' else 'Z' if a == 'X' else 'K'
            vc = rng.random() < 0.5
            op2 = rng.choice(['i', 'ili'])
            inner = OPS[op][0](va, vb)
            val = OPS[op2][0](inner, vc)
            if val != want:
                continue
            expr = f'({TXT[op].format(a=a, b=b)}) {op2} {c}'
            u = f'Izjava {a} je {F(va)}, {b} je {F(vb)}, a {c} je {F(vc)}. Je li izraz "{expr}" {w[0]} ili {w[1]}? Navedi i vrijednost zagrade.'
            steps = [f'Zagrada "{TXT[op].format(a=a, b=b)}": {V(inner)}.', f'Zatim "{V(inner)} {op2} {V(vc)}": {V(val)}.']
            return finish(rng, u, steps, f'Zagrada je {F(inner)}, a cijeli izraz je {M(val)}.', M(val).capitalize() + '.'), (), u
        if kind == 'yesno':
            q = rng.choice(['gt', 'lt', 'even', 'div', 'eq'])
            x, y = rng.randint(1, 200), rng.randint(1, 200)
            if q == 'gt':
                val, u, why = x > y, f'Je li {x} veće od {y}?', f'{x} {">" if x > y else "<" if x < y else "="} {y}'
            elif q == 'lt':
                val, u, why = x < y, f'Je li {x} manje od {y}?', f'{x} {">" if x > y else "<" if x < y else "="} {y}'
            elif q == 'even':
                val, u, why = x % 2 == 0, f'Je li {x} paran broj?', f'{x} : 2 {"nema ostatka" if x % 2 == 0 else "daje ostatak 1"}'
            elif q == 'div':
                d = rng.randint(2, 9)
                val, u, why = x % d == 0, f'Je li {x} djeljiv {s_(d)} {d}?', f'{x} : {d} = {x // d}, ostatak {x % d}'
            else:
                a, b = rng.randint(2, 20), rng.randint(2, 20); c = a + b + rng.choice([0, 0, -1, 1, 2, -2])
                val, u, why = a + b == c, f'Je li {a} + {b} = {c}?', f'{a} + {b} = {a + b}'
                x, y = a, b
            if val != want:
                continue
            return finish(rng, u, [why[0].upper() + why[1:] + '.'], 'Da.' if val else 'Ne.', 'Da.' if val else 'Ne.'), (x, y), u
        # syllogism: three answers balanced by a third draw
        three = rng.randrange(3)
        who = name(rng); f = fem(who)
        club = rng.choice(['zbor', 'klub', 'tim', 'razred'])
        clubgen = {'zbor': 'zboru', 'klub': 'klubu', 'tim': 'timu', 'razred': 'razredu'}[club]
        thing = rng.choice([('nose plavu kapu', 'nosi plavu kapu'), ('sviraju gitaru', 'svira gitaru'), ('vole šah', 'voli šah'), ('dolaze biciklom', 'dolazi biciklom')])
        L = rng.choice('ABCDEK')
        if three == 0:
            u = f'Svi u {clubgen} {L} {thing[0]}. {who} je u {clubgen} {L}. {thing[1].split()[0].capitalize()} li {who} {" ".join(thing[1].split()[1:])}?'
            ans, short = f'Da. Pravilo vrijedi za sve u {clubgen} {L}, a {who} je {"članica" if f else "član"}.', 'Da.'
        elif three == 1:
            u = f'Nitko u {clubgen} {L} ne {thing[1].split()[0]} {" ".join(thing[1].split()[1:])}. {who} je u {clubgen} {L}. {thing[1].split()[0].capitalize()} li {who} {" ".join(thing[1].split()[1:])}?'
            ans, short = f'Ne. Nitko u {clubgen} {L} to ne čini, a {who} je u {clubgen}.', 'Ne.'
        else:
            u = f'Neki u {clubgen} {L} {thing[0]}. {who} je u {clubgen} {L}. {thing[1].split()[0].capitalize()} li {who} {" ".join(thing[1].split()[1:])}?'
            ans, short = f'Ne može se zaključiti. "Neki" ne znači "svi", pa se ne zna vrijedi li to i ovdje.', 'Ne može se zaključiti.'
        return finish(rng, u, ['Provjeravam vrijedi li pravilo za sve ili samo za neke.'], ans, short), (), u
    return g_logika(rng)


# ------------------------------------------------------------------ jednadzbe (user idea, 29 Nov 2026)
# "x + 4 = 10, nađi x": the steps name the rule (a term moves to the other side with the opposite operation), often as a
# think block (reasoning_content) followed by the bare "x = 6". Covers + - × :, two steps, brackets, x on both sides,
# and inequalities (the sign turns when dividing by a negative number).
ASK_EQ = ['Riješi jednadžbu {e}.', 'Nađi x: {e}', '{e}. Koliko je x?', 'Odredi x ako je {e}.', 'Riješi: {e}']


def side(expr, x):
    """Value of one side of our own generated equation at x (exact)."""
    t = re.sub(r'(\d)x', r'\1*x', expr); t = re.sub(r'(\d)\(', r'\1*(', t).replace(':', '/')
    return eval(t, {'__builtins__': {}}, {'x': Fr(x)})


def sub_x(expr, x):
    """'8x + 42' at x = -1 -> '8 · (-1) + 42'."""
    v = f'({x})' if x < 0 else str(x)
    t = re.sub(r'(\d)x', lambda m: f'{m.group(1)} · {v}', expr)
    t = re.sub(r'(\d)\(', r'\1 · (', t)
    t = re.sub(r'\(x', f'({x}', t)
    return re.sub(r'(?<![\d)])x', v, t)


def sg(n):
    return f'+ {n}' if n >= 0 else f'- {-n}'


def g_jednadzbe(rng):
    kind = rng.choice(['add', 'sub', 'rsub', 'mul', 'div', 'two', 'two_m', 'brack', 'both', 'right', 'ineq', 'ineq_neg'])
    x = rng.randint(-20, 60) if kind not in ('div', 'mul') else rng.randint(1, 40)
    a = rng.randint(2, 12); b = rng.randint(1, 60)
    steps, rel = [], '='
    if kind == 'add':
        c = x + b; e = f'x + {b} = {c}'
        steps = [f'{b} prebacujem na desnu stranu; zbrajanje postaje oduzimanje: x = {c} - {b}.', f'x = {x}.']
    elif kind == 'sub':
        c = x - b; e = f'x - {b} = {c}'
        steps = [f'{b} prebacujem na desnu stranu; oduzimanje postaje zbrajanje: x = {c} + {b}.', f'x = {x}.']
    elif kind == 'rsub':
        c = b - x; e = f'{b} - x = {c}'
        steps = [f'x prebacujem na desnu, a {c} na lijevu stranu, svaki s promijenjenim predznakom: {b} {sg(-c)} = x.', f'x = {x}.']
    elif kind == 'mul':
        c = a * x; e = f'{a}x = {c}'
        steps = [f'{a}x znači {a} · x. Množenje {s_(a)} {a} na drugoj strani postaje dijeljenje: x = {c} : {a}.', f'x = {x}.']
    elif kind == 'div':
        c = x; x = a * c; e = f'x : {a} = {c}' if rng.random() < 0.5 else f'x/{a} = {c}'
        steps = [f'Dijeljenje {s_(a)} {a} na drugoj strani postaje množenje: x = {c} · {a}.', f'x = {x}.']
    elif kind in ('two', 'two_m'):
        bb = b if kind == 'two' else -b
        c = a * x + bb; e = f'{a}x {sg(bb)} = {c}'
        steps = [f'Najprije {abs(bb)} prebacujem na desnu stranu s promijenjenim predznakom: {a}x = {c} {sg(-bb)} = {c - bb}.',
                 f'Zatim dijelim {s_(a)} {a}: x = {c - bb} : {a}.', f'x = {x}.']
    elif kind == 'brack':
        c = a * (x + b); e = f'{a}(x + {b}) = {c}'
        steps = [f'Dijelim obje strane {s_(a)} {a}: x + {b} = {c // a}.', f'{b} prebacujem na desnu stranu: x = {c // a} - {b}.', f'x = {x}.']
    elif kind == 'both':
        a2 = rng.randint(1, a - 1) if a > 1 else 1
        d = rng.randint(1, 40); bb = d + (a - a2) * x * -1 + 0
        # a x + bb = a2 x + d  ->  (a - a2) x = d - bb
        bb = d - (a - a2) * x
        e = f'{a}x {sg(bb)} = {"" if a2 == 1 else a2}x + {d}'
        steps = [f'x-eve skupljam lijevo, brojeve desno, uz promjenu predznaka pri prebacivanju: {a}x - {"" if a2 == 1 else a2}x = {d} {sg(-bb)}.',
                 f'{a - a2}x = {d - bb}.' if a - a2 != 1 else f'x = {d - bb}.'] + ([f'x = {d - bb} : {a - a2}.', f'x = {x}.'] if a - a2 != 1 else [])
    elif kind == 'right':
        c = x + b; e = f'{c} = x + {b}'
        steps = [f'x je na desnoj strani. {b} prebacujem na lijevu stranu s promijenjenim predznakom: {c} - {b} = x.', f'x = {x}.']
    elif kind == 'ineq':
        c = a * x + b; rel = rng.choice(['<', '>', '≤', '≥'])
        e = f'{a}x + {b} {rel} {c}'
        steps = [f'{b} prebacujem na desnu stranu: {a}x {rel} {c} - {b}, tj. {a}x {rel} {c - b}.',
                 f'Dijelim pozitivnim brojem {a}, znak ostaje isti: x {rel} {x}.']
    else:  # ineq_neg
        c = -a * x; rel = rng.choice(['<', '>', '≤', '≥'])
        flip = {'<': '>', '>': '<', '≤': '≥', '≥': '≤'}[rel]
        e = f'-{a}x {rel} {c}'
        steps = [f'Dijelim s -{a}. Kod dijeljenja negativnim brojem znak nejednakosti se okreće: x {flip} {c} : (-{a}).', f'x {flip} {x}.']
        rel = flip
    u = rng.choice(ASK_EQ).format(e=e) if kind not in ('ineq', 'ineq_neg') else rng.choice(['Riješi nejednadžbu {e}.', 'Za koje x vrijedi {e}?']).format(e=e)
    if kind not in ('ineq', 'ineq_neg'):
        L, R_ = e.split(' = ')
        steps.append(f'Provjera: {sub_x(L, x)} = {num(side(L, x))}, a {sub_x(R_, x)} = {num(side(R_, x))}. Obje strane su jednake.'
                     if not re.fullmatch(r'-?\d+', R_) else f'Provjera: {sub_x(L, x)} = {num(side(L, x))}.')
    final = f'x {rel} {x}'
    r = rng.random()
    if r < 0.45:   # think block, then the bare answer (the user's format)
        return chat(u, final, '\n'.join(steps)), (), u
    if r < 0.55:
        return chat(u + '\n' + rng.choice(CUE), final), (), u
    return chat(rng.choice(LEAD) + u, '\n'.join(steps) + f'\nRješenje: {final}'), (), u


# ------------------------------------------------------------------ zapisi: finding a fact in a long note (E6 loss)
DOMAINS = [
    dict(intro='Popis polica u knjižnici', item='knjiga', field='polica', who='posudila je', attr='izdanje'),
    dict(intro='Raspored spremišta', item='kutija', field='prostorija', who='zadužena je', attr='boja'),
    dict(intro='Evidencija opreme', item='uređaj', field='ured', who='zadužen je', attr='serija'),
    dict(intro='Popis parkirnih mjesta', item='vozilo', field='mjesto', who='vozi', attr='boja'),
]
COLORS = ['crvena', 'plava', 'zelena', 'žuta', 'siva', 'bijela', 'crna', 'smeđa']
TAGS = ['LIPA', 'BOR', 'JELA', 'HRAST', 'BUKVA', 'JAVOR', 'TOPOLA', 'VRBA', 'GRAB', 'BREZA', 'KESTEN', 'ORAH']


def g_zapisi(rng):
    n = rng.randint(6, 40)
    tags = rng.sample(TAGS, 2)
    target, twin = tags[0], (tags[0] + rng.choice(['A', 'IN', 'KO']))  # look-alike label (BOR / BORA)
    people = rng.sample(R.NAMES_F + R.NAMES_M, 4)
    rec = []
    for i in range(1, n + 1):
        rec.append(dict(label=f'{rng.choice("PRSTV")}{i}', qty=rng.randint(1, 60), room=rng.randint(1, 30), who=rng.choice(people), col=rng.choice(COLORS)))
    tq, tr, tw, tc = rng.randint(2, 90), rng.randint(1, 30), people[0], rng.choice(COLORS)
    pos = rng.choice(['start', 'middle', 'end'])
    k = 0 if pos == 'start' else n if pos == 'end' else n // 2
    special = dict(label=target, qty=tq, room=tr, who=tw, col=tc)
    rec.insert(k, special)
    twinrec = dict(label=twin, qty=rng.randint(2, 90), room=rng.randint(1, 30), who=people[1], col=rng.choice(COLORS))
    rec.insert(rng.randrange(len(rec) + 1), twinrec)
    moved = rng.random() < 0.35
    if moved:
        new_who = people[2]
    style = rng.randrange(3)
    lines = []
    for j, r in enumerate(rec, 1):
        if style == 0:
            lines.append(f'{j}. oznaka {r["label"]}: {r["qty"]} kom., prostorija {r["room"]}, {"zadužena" if fem(r["who"]) else "zadužen"} {r["who"]}, boja {r["col"]}.')
        elif style == 1:
            lines.append(f'{r["label"]} | {r["qty"]} | {r["room"]} | {r["who"]} | {r["col"]}')
        else:
            lines.append(f'Pod oznakom {r["label"]} vodi se {r["qty"]} kom. u prostoriji {r["room"]}; za to je {"zadužena" if fem(r["who"]) else "zadužen"} {r["who"]}, a boja je {r["col"]}.')
    head = 'Oznaka | količina | prostorija | zadužena osoba | boja\n' if style == 1 else ''
    note = head + '\n'.join(lines)
    if moved:
        note += f'\nNapomena na kraju: zaduženje za {target} {"preuzela" if fem(new_who) else "preuzeo"} je {new_who}.'
    absent = rng.random() < 0.15
    if absent:
        q, f = rng.choice([(f'Koliki je datum isteka za {target}?', 'datum isteka'), (f'Koja je cijena za {target}?', 'cijena')])
        ans = f'U bilješci nije naveden podatak "{f}" za {target}.'
        short = 'Nije navedeno.'
    else:
        what = rng.choice(['qty', 'room', 'who', 'col', 'two'])
        cur_who = new_who if moved else tw
        if what == 'qty':
            q, short = f'Kolika je količina za oznaku {target}?', str(tq)
        elif what == 'room':
            q, short = f'U kojoj je prostoriji {target}?', str(tr)
        elif what == 'who':
            q, short = f'Tko je sada zadužen za {target}?', cur_who
        elif what == 'col':
            q, short = f'Koje je boje {target}?', tc
        else:
            q, short = f'Navedi količinu i prostoriju za {target}.', f'{tq}; prostorija {tr}'
        where = 'na početku' if pos == 'start' else 'na kraju' if pos == 'end' else 'u sredini'
        why = [f'Tražim točno oznaku {target}, ne sličnu oznaku {twin}.', f'Redak za {target} je {where} popisa.']
        if what == 'who' and moved:
            why.append(f'Napomena na kraju mijenja zaduženje: prije {tw}, sada {new_who}.')
        ans = '\n'.join(why) + f'\nOdgovor: {short}'
    u = f'{note}\n\nPitanje: {q}'
    if absent:
        return chat(u, ans if rng.random() < 0.7 else short), (), u
    r = rng.random()
    if r < 0.4:
        return chat(u + ' Odgovori kratko.', short, ans.rsplit('\nOdgovor:', 1)[0]), (), u
    if r < 0.6:
        return chat(u + ' Odgovori kratko.', short), (), u
    return chat(u, ans), (), u


GEN = dict(wordprob4=g_wordprob4, postotci=g_postotci, stanje=g_stanje, logika=g_logika, jednadzbe=g_jednadzbe, zapisi=g_zapisi)
TITLES = {'wordprob4': ['Zadaci riječima', 'Problemski zadaci: sve četiri računske operacije'],
          'postotci': ['Postotci i omjeri', 'Vježba: postotci, omjeri i razmjeri'],
          'stanje': ['Smjerovi, koordinate i pravila', 'Zadaci praćenja stanja'],
          'logika': ['Istinitost izjava', 'Logika: istinito ili lažno'],
          'jednadzbe': ['Jednadžbe i nejednadžbe', 'Vježba: rješavanje jednadžbi'],
          'zapisi': ['Evidencija i pitanja', 'Vježba čitanja popisa']}


# ------------------------------------------------------------------ decontamination: number signatures
NUM = re.compile(r'\d+(?:[.,]\d+)?')


def sig(text):
    return tuple(sorted(NUM.findall(text)))


def eval_sigs():
    out = set()
    for l in open(CUR.parent / 'data/croguana-wide-diagnostic-v1/tasks.jsonl'):
        r = json.loads(l)
        for m in r['messages']:
            if m['role'] == 'user':
                s = sig(m['content'])
                if len(s) >= 2:
                    out.add(s)
    for f, key in ((R.MID / 'arith-probe-v82.jsonl', 'question'), (R.MID / 'wordprob-dev.jsonl', 'question')):
        for l in open(f):
            s = sig(json.loads(l)[key])
            if len(s) >= 2:
                out.add(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--no-screen', action='store_true')
    args = ap.parse_args()
    target = {k: int(v * args.scale) for k, v in dict(wordprob4=40000, postotci=30000, stanje=30000, logika=20000, jednadzbe=30000, zapisi=8000).items()}
    ekeys, etexts = R.eval_keys()
    esigs = eval_sigs()
    ok = (lambda t: True) if args.no_screen else R.screen()
    rng = random.Random(30112026)
    stats, kept, seen = {}, {}, set()
    for part, n in target.items():
        rows, drop, tries = [], Counter(), 0
        while len(rows) < n and tries < n * 6:
            tries += 1
            msgs, nums, utext = GEN[part](rng)
            if utext in etexts:
                drop['eval_text'] += 1
                continue
            if len(sig(utext)) >= 2 and sig(utext) in esigs:
                drop['eval_numbers'] += 1
                continue
            text = ' '.join(m['content'] + ' ' + m.get('reasoning_content', '') for m in msgs)
            exprs = {R.norm_key(op, int(a), int(b)) for a, op, b in R.EXPR.findall(msgs[0]['content'])}
            if exprs & ekeys:
                drop['eval_expr'] += 1
                continue
            assert not R.QUOTES.search(text), text
            s = msgs[0]['content'] + '\x00' + msgs[1]['content']
            if s in seen:
                drop['duplicate'] += 1
                continue
            if not ok(text):
                drop['screen'] += 1
                continue
            seen.add(s)
            rows.append(dict(id=f'zadaci:{part}:{len(rows)}', part=f'zadaci-{part}', messages=msgs))
        kept[part] = rows
        stats[part] = dict(rows=len(rows), dropped=dict(drop))
        print(part, stats[part], flush=True)
    sheets = []
    for part, rows in kept.items():
        if part == 'zapisi':  # long notes: a worksheet of 6-14 of them would be one huge document; the rows serve as text
            continue
        pool = [r['messages'] for r in rows if 'reasoning_content' not in r['messages'][1]]
        for i in range(int(1500 * args.scale)):
            sub = rng.sample(pool, rng.randint(6, 14))
            q = [f'{j + 1}. {m[0]["content"]}' for j, m in enumerate(sub)]
            a = [f'{j + 1}. {m[1]["content"]}' for j, m in enumerate(sub)]
            sheets.append(dict(id=f'zadaci:sheet:{len(sheets)}', part='zadaci-sheet',
                               text=f'{rng.choice(TITLES[part])}\n\n' + '\n'.join(q) + '\n\nRješenja\n\n' + '\n\n'.join(a)))
    stats['sheet'] = dict(rows=len(sheets))
    (HERE / 'out').mkdir(exist_ok=True)
    allp = list(kept.items()) + [('sheet', sheets)]
    for part, rows in allp:
        with gzip.open(HERE / f'out/zadaci-{part}.jsonl.gz', 'wt', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(CUR / 'prepared/minimind-hr-en-base-v8.3-anneal/tokenizer.json'))
        for part, rows in allp:
            texts = [r.get('text') or ' '.join(m['content'] + ' ' + m.get('reasoning_content', '') for m in r['messages']) for r in rows]
            stats[part]['tokens'] = sum(len(e.ids) for e in tok.encode_batch(texts))
        stats['total_tokens'] = sum(v.get('tokens', 0) for v in stats.values() if isinstance(v, dict))
    except Exception as e:
        stats['token_error'] = repr(e)
    stats['eval_signatures'] = len(esigs)
    (HERE / 'out/stats.json').write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == '__main__':
    main()

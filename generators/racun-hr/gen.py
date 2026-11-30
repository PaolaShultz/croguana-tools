"""racun-hr-v1: programmatic arithmetic data, focus on addition and subtraction (29 Nov 2026, user request).

Why: v8.3 knows multiplication-table facts but fails addition/subtraction (14 + 9 -> 20, 806 - 507 -> 100).
The existing steps.py (minimind-midtrain-v1) gives 60k column-method rows; what was missing is the base the column
method stands on, so this set adds:

  facts      all a + b and a - b with small operands, in many surface forms (bare answer only when asked)
  chains     "Zbroji 7 sa svim brojevima od 1 do 9", the full 1..9 x 1..9 addition grid, running sums,
             counting by n, subtracting by n
  mental     place-value decomposition: 47 + 28 = 47 + 20 + 8 = 67 + 8 = 75 (2-4 digits)
  column     column add/sub (also 3 addends) with an explicit last line that assembles the result digits
  think      hard sums asked "only the number": the column steps go into reasoning_content, the answer stays bare
  equation   missing number / x + 7 = 19 / "koliko nedostaje do 100" with the inverse operation
  check      "Provjeri: 47 + 28 = 75" (half are wrong) -> recompute, inverse check, verdict
  expr       a + b - c, a - (b - c): left to right, brackets first
  numbers    compare, round, place value, neighbours, negative results, Croatian number words
  symbols    signs <-> words <-> operations: 'napiši riječima 3 + 4 = 7', 'napiši formulom', <, >, ≤, ², √, names of terms
  money/time decimals with comma (2,50 eura), minutes/hours, measures (m/cm, kg/g)
  wordprob   one- and two-step add/sub word problems with Croatian number agreement
  sheet      pretrain documents: worksheets (tasks, then "Rješenja"), tables written as plain text

Provenance: every row is produced by this script (Python templates, white); numbers are computed and asserted.
No teacher model. Plain quotes only. Decontamination: (1) exact expression exclusion against the arithmetic probe,
the wide diagnostic arithmetic groups (A*; all groups go through the 10-word screen) and the word-problem dev set, both operand orders for + ; (2) the project 10-word
screen (reserved-v2 + SLE-hr + croguana-evals + exams dev + Stage B dev, as decontam_v2.py).

python gen.py [--scale 1.0]
"""
import argparse
import gzip
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CUR = HERE.parents[1]
MID = CUR / 'datasets/minimind-midtrain-v1'

# ------------------------------------------------------------------ Croatian grammar helpers
# nominative sg, paucal (2-4), genitive pl, accusative sg, gender
NOUNS = {
    'olovka': ('olovka', 'olovke', 'olovaka', 'olovku', 'f'), 'jabuka': ('jabuka', 'jabuke', 'jabuka', 'jabuku', 'f'),
    'knjiga': ('knjiga', 'knjige', 'knjiga', 'knjigu', 'f'), 'kruška': ('kruška', 'kruške', 'krušaka', 'krušku', 'f'),
    'naranča': ('naranča', 'naranče', 'naranča', 'naranču', 'f'), 'sličica': ('sličica', 'sličice', 'sličica', 'sličicu', 'f'),
    'marka': ('marka', 'marke', 'maraka', 'marku', 'f'), 'kuglica': ('kuglica', 'kuglice', 'kuglica', 'kuglicu', 'f'),
    'bilježnica': ('bilježnica', 'bilježnice', 'bilježnica', 'bilježnicu', 'f'), 'lopta': ('lopta', 'lopte', 'lopti', 'loptu', 'f'),
    'kolač': ('kolač', 'kolača', 'kolača', 'kolač', 'm'), 'balon': ('balon', 'balona', 'balona', 'balon', 'm'),
    'kamenčić': ('kamenčić', 'kamenčića', 'kamenčića', 'kamenčić', 'm'), 'orah': ('orah', 'oraha', 'oraha', 'orah', 'm'),
    'list': ('list', 'lista', 'listova', 'list', 'm'), 'cvijet': ('cvijet', 'cvijeta', 'cvjetova', 'cvijet', 'm'),
    'jaje': ('jaje', 'jajeta', 'jaja', 'jaje', 'n'), 'pismo': ('pismo', 'pisma', 'pisama', 'pismo', 'n'),
}
PEOPLE = {'putnik': ('putnik', 'putnika', 'putnika'), 'učenik': ('učenik', 'učenika', 'učenika'),
          'gost': ('gost', 'gosta', 'gostiju'), 'gledatelj': ('gledatelj', 'gledatelja', 'gledatelja')}
UNITS = {'euro': ('euro', 'eura', 'eura'), 'cent': ('cent', 'centa', 'centi'), 'minuta': ('minuta', 'minute', 'minuta'),
         'sat': ('sat', 'sata', 'sati'), 'metar': ('metar', 'metra', 'metara'), 'centimetar': ('centimetar', 'centimetra', 'centimetara'),
         'kilogram': ('kilogram', 'kilograma', 'kilograma'), 'gram': ('gram', 'grama', 'grama'), 'dan': ('dan', 'dana', 'dana'),
         'stupanj': ('stupanj', 'stupnja', 'stupnjeva'), 'kilometar': ('kilometar', 'kilometra', 'kilometara'),
         'stranica': ('stranica', 'stranice', 'stranica'), 'godina': ('godina', 'godine', 'godina')}
NAMES_F = ['Ana', 'Ivana', 'Petra', 'Maja', 'Lucija', 'Sara', 'Ema', 'Mia', 'Nika', 'Lana', 'Marta', 'Klara', 'Tena', 'Dora']
NAMES_M = ['Marko', 'Luka', 'Ivan', 'Josip', 'Filip', 'Karlo', 'Tomislav', 'Matej', 'Leon', 'David', 'Fran', 'Jakov', 'Roko', 'Niko']


GEN_NAME = {'Ana': 'Ane', 'Ivana': 'Ivane', 'Petra': 'Petre', 'Maja': 'Maje', 'Lucija': 'Lucije', 'Sara': 'Sare', 'Ema': 'Eme',
            'Mia': 'Mie', 'Nika': 'Nike', 'Lana': 'Lane', 'Marta': 'Marte', 'Klara': 'Klare', 'Tena': 'Tene', 'Dora': 'Dore',
            'Marko': 'Marka', 'Luka': 'Luke', 'Ivan': 'Ivana', 'Josip': 'Josipa', 'Filip': 'Filipa', 'Karlo': 'Karla',
            'Tomislav': 'Tomislava', 'Matej': 'Mateja', 'Leon': 'Leona', 'David': 'Davida', 'Fran': 'Frana', 'Jakov': 'Jakova',
            'Roko': 'Roka', 'Niko': 'Nike'}
ACC_U = {'minuta': 'minutu', 'stranica': 'stranicu', 'godina': 'godinu'}


def s_(n):
    """'s' or 'sa' before a number (sa before s, š, z, ž: 'podijeljeno sa sedam')."""
    return 'sa' if words(n)[0] in 'sšzž' else 's'


def slot(n):
    """0 = singular form, 1 = paucal, 2 = genitive plural (the number agreement rule)."""
    if n % 10 == 1 and n % 100 != 11:
        return 0
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return 1
    return 2


def qn(n, noun, acc=False):
    """'3 olovke', '5 olovaka', '21 olovka' (acc=True: '21 olovku')."""
    f = NOUNS.get(noun) or PEOPLE.get(noun) or UNITS[noun]
    s = slot(n)
    if s == 0 and acc and noun in NOUNS:
        return f'{n} {f[3]}'
    if s == 0 and acc and noun in ACC_U:
        return f'{n} {ACC_U[noun]}'
    return f'{n} {f[s]}'


def gpl(noun):
    return (NOUNS.get(noun) or PEOPLE.get(noun) or UNITS[noun])[2]


def name(rng):
    return rng.choice(NAMES_F + NAMES_M)


def fem(n):
    return n in NAMES_F


# ------------------------------------------------------------------ number words (0 .. 999999)
ONES = ['nula', 'jedan', 'dva', 'tri', 'četiri', 'pet', 'šest', 'sedam', 'osam', 'devet', 'deset', 'jedanaest', 'dvanaest',
        'trinaest', 'četrnaest', 'petnaest', 'šesnaest', 'sedamnaest', 'osamnaest', 'devetnaest']
TENS = ['', '', 'dvadeset', 'trideset', 'četrdeset', 'pedeset', 'šezdeset', 'sedamdeset', 'osamdeset', 'devedeset']
HUND = ['', 'sto', 'dvjesto', 'tristo', 'četiristo', 'petsto', 'šesto', 'sedamsto', 'osamsto', 'devetsto']


def words(n):
    assert 0 <= n < 1000000
    if n < 20:
        return ONES[n]
    if n < 100:
        t, u = divmod(n, 10)
        return TENS[t] + (f' i {ONES[u]}' if u else '')  # "dvadeset i tri" (also correct: "dvadeset tri")
    if n < 1000:
        h, r = divmod(n, 100)
        return HUND[h] + (f' {words(r)}' if r else '')
    k, r = divmod(n, 1000)
    if k == 1:
        th = 'tisuću'
    else:
        s = slot(k)
        kw = words(k)
        if s == 0:
            kw = kw[:-len('jedan')] + 'jedna' if kw.endswith('jedan') else kw
            th = f'{kw} tisuća'
        elif s == 1:
            kw = re.sub(r'dva$', 'dvije', kw)
            th = f'{kw} tisuće'
        else:
            th = f'{kw} tisuća'
    return th + (f' {words(r)}' if r else '')


# ------------------------------------------------------------------ core arithmetic texts
def digits(n):
    return [int(c) for c in str(n)][::-1]


def col_add_many(nums, hr):
    """Column addition of 2-3 addends with carries; last line assembles the result digits (right to left)."""
    ds = [digits(x) for x in nums]
    width = max(len(d) for d in ds)
    lines, carry, out = [], 0, []
    for i in range(width):
        col = [d[i] if i < len(d) else 0 for d in ds]
        s = sum(col) + carry
        expr = ' + '.join(map(str, col)) + (f' + {carry}' if carry else '')
        d, carry = s % 10, s // 10
        out.append(d)
        pl = (f', pamtim {carry}' if carry else '') if hr else (f', carry {carry}' if carry else '')
        lines.append(f'{expr} = {s}, ' + ('pišem ' if hr else 'write ') + f'{d}{pl}')
    while carry:
        out.append(carry % 10)
        lines.append(('pišem ' if hr else 'write ') + f'{carry % 10}')
        carry //= 10
    r = int(''.join(map(str, out[::-1])))
    assert r == sum(nums)
    e = ' + '.join(map(str, nums))
    head = 'Zbrajam stupce zdesna nalijevo:' if hr else 'Add the columns from right to left:'
    asm = ('Znamenke rezultata zdesna nalijevo: ' if hr else 'Result digits from right to left: ') + ', '.join(map(str, out))
    return '\n'.join([head] + lines + [asm, ('Rezultat: ' if hr else 'Result: ') + f'{e} = {r}']), r


def col_sub(a, b, hr):
    assert a >= b
    da, db = digits(a), digits(b)
    lines, borrow, out = [], 0, []
    for i in range(len(da)):
        d, y = da[i], (db[i] if i < len(db) else 0)
        x = d - borrow
        left = f'{d} - 1' if borrow else f'{d}'
        if x < y:
            lines.append(f'{left} < {y}, ' + ('posuđujem 1' if hr else 'borrow 1') + f': {x + 10} - {y} = {x + 10 - y}')
            out.append(x + 10 - y)
            borrow = 1
        else:
            lines.append(f'{left} - {y} = {x - y}')
            out.append(x - y)
            borrow = 0
    r = a - b
    assert int(''.join(map(str, out[::-1]))) == r
    head = 'Oduzimam stupce zdesna nalijevo (posuđeni 1 oduzimam od sljedeće znamenke):' if hr else \
        'Subtract the columns from right to left (a borrowed 1 is taken from the next digit):'
    asm = ('Znamenke rezultata zdesna nalijevo: ' if hr else 'Result digits from right to left: ') + ', '.join(map(str, out))
    if r != int(''.join(map(str, out[::-1]))) or str(r) != ''.join(map(str, out[::-1])):
        asm += ('; vodeće nule otpadaju' if hr else '; leading zeros drop')
    return '\n'.join([head] + lines + [asm, ('Rezultat: ' if hr else 'Result: ') + f'{a} - {b} = {r}']), r


def parts(n):
    """Place-value parts, largest first: 4827 -> [4000, 800, 20, 7] (zeros skipped)."""
    s = str(n)
    return [int(c) * 10 ** (len(s) - i - 1) for i, c in enumerate(s) if c != '0']


def mental_add(a, b, hr):
    """47 + 28: 47 + 20 = 67, 67 + 8 = 75."""
    steps, cur = [], a
    for p in parts(b):
        steps.append(f'{cur} + {p} = {cur + p}')
        cur += p
    assert cur == a + b
    lead = (f'Rastavljam {b} = ' if hr else f'Split {b} = ') + ' + '.join(map(str, parts(b))) + '.'
    if len(parts(b)) == 1:
        lead = ''
    return '\n'.join(([lead] if lead else []) + steps + [('Dakle ' if hr else 'So ') + f'{a} + {b} = {a + b}']), a + b


def mental_sub(a, b, hr):
    steps, cur = [], a
    for p in parts(b):
        steps.append(f'{cur} - {p} = {cur - p}')
        cur -= p
    assert cur == a - b
    lead = (f'Rastavljam {b} = ' if hr else f'Split {b} = ') + ' + '.join(map(str, parts(b))) + '.'
    if len(parts(b)) == 1:
        lead = ''
    return '\n'.join(([lead] if lead else []) + steps + [('Dakle ' if hr else 'So ') + f'{a} - {b} = {a - b}']), a - b


def bridge10(a, b, hr):
    """8 + 5 = 8 + 2 + 3 = 10 + 3 = 13 (bridging through ten, the school method for small facts)."""
    k = 10 - a % 10
    assert 0 < k < b
    r = a + b
    if hr:
        return f'Do sljedeće desetice nedostaje {k}: {a} + {k} = {a + k}.\nOstaje {b} - {k} = {b - k}.\n{a + k} + {b - k} = {r}', r
    return f'{k} more makes the next ten: {a} + {k} = {a + k}.\n{b} - {k} = {b - k} is left.\n{a + k} + {b - k} = {r}', r


# ------------------------------------------------------------------ prompt pools (Croatian 85 %, English 15 %)
CUE_HR = ['Odgovori samo konačnim brojem.', 'Odgovorite samo brojem.', 'Samo broj, bez postupka.', 'Napiši samo rezultat.',
          'Odgovori jednim brojem.']
CUE_EN = ['Answer with the final number only.', 'Give just the result.', 'Only the number, no steps.']
ASK_HR = ['Koliko je {e}?', 'Izračunaj {e}.', 'Izračunajte {e}.', '{e} = ?', 'Koliko iznosi {e}?', 'Kolika je vrijednost izraza {e}?']
ASK_EN = ['What is {e}?', 'Compute {e}.', '{e} = ?', 'Calculate {e}.']
STEP_HR = ['Izračunaj {e} postupno.', 'Koliko je {e}? Pokaži postupak.', 'Riješi korak po korak: {e}', 'Izračunaj pisano: {e}',
           'Izračunajte {e} i pokažite račun.', 'Objasni kako se računa {e}.']
STEP_EN = ['Compute {e} step by step.', 'What is {e}? Show the work.', 'Work out {e} and explain.']
MENTAL_HR = ['Izračunaj napamet {e} i objasni kako.', 'Kako se napamet računa {e}?', 'Izračunaj {e} rastavljanjem broja.',
             'Riješi {e} u glavi, korak po korak.']
MENTAL_EN = ['Compute {e} in your head and explain how.', 'How do you work out {e} mentally?']


def ask(rng, hr, pool_hr, pool_en, e):
    return rng.choice(pool_hr if hr else pool_en).format(e=e)


def cue(rng, hr):
    return rng.choice(CUE_HR if hr else CUE_EN)


def chat(user, assistant, reasoning=None):
    a = dict(role='assistant', content=assistant)
    if reasoning:
        a['reasoning_content'] = reasoning
    return [dict(role='user', content=user), a]


def nd(rng, lo, hi):
    k = rng.randint(lo, hi)
    return rng.randint(10 ** (k - 1), 10 ** k - 1)


# Every generator returns (messages or text, keys); keys are the (op, a, b) expressions the row is about.
def K(op, a, b):
    return ('+', min(a, b), max(a, b)) if op == '+' else (op, a, b)


# ------------------------------------------------------------------ generators
def g_facts(rng):
    hr = rng.random() < 0.85
    if rng.random() < 0.55:
        a, b = rng.randint(0, 20), rng.randint(0, 20)
        e, r, k = f'{a} + {b}', a + b, K('+', a, b)
    else:
        a = rng.randint(0, 40)
        b = rng.randint(0, a)
        e, r, k = f'{a} - {b}', a - b, K('-', a, b)
    form = rng.random()
    if form < 0.4:
        u = ask(rng, hr, ASK_HR, ASK_EN, e) + ' ' + cue(rng, hr)
        return chat(u, str(r)), [k]
    if form < 0.75:
        return chat(ask(rng, hr, ASK_HR, ASK_EN, e), f'{e} = {r}'), [k]
    if '+' in e and a % 10 + b % 10 > 10 and a < 10 and b < 10:  # bridging through ten, only where it applies
        t, _ = bridge10(a, b, hr)
        return chat(ask(rng, hr, MENTAL_HR, MENTAL_EN, e), t), [k]
    if hr:
        alt = rng.choice([f'Zbroj brojeva {a} i {b} je ?', f'Koji je broj za {b} veći od {a}?', f'Broj {a} uvećaj za {b}.'] if '+' in e else
                         [f'Razlika brojeva {a} i {b} je ?', f'Broj {a} umanji za {b}.', f'Koliko ostane kad od {a} oduzmeš {b}?'])
        if alt.startswith('Koji je broj'):
            return chat(alt, f'{a} + {b} = {r}. {r} je za {b} veći od {a}.'), [k]
        return chat(alt, f'{e} = {r}'), [k]
    return chat(f'What is {e}?', f'{e} = {r}'), [k]


def g_chain(rng):
    hr = rng.random() < 0.85
    kind = rng.choices(['table', 'grid', 'running', 'countby', 'subby', 'subtable'], [30, 6, 18, 18, 14, 14])[0]
    keys = []
    if kind == 'table':
        k = rng.randint(1, 20)
        lo = rng.choice([0, 1, 1, 1, 10, 11, 20])
        hi = lo + rng.choice([9, 9, 10, 12])
        lines = []
        for x in range(lo, hi + 1):
            lines.append(f'{k} + {x} = {k + x}')
            keys.append(K('+', k, x))
        u = (rng.choice([f'Zbroji {k} sa svim brojevima od {lo} do {hi}.', f'Napiši tablicu zbrajanja broja {k} od {lo} do {hi}.',
                         f'Dodaj {k} redom svakom broju od {lo} do {hi}.']) if hr else f'Add {k} to every number from {lo} to {hi}.')
        return chat(u, '\n'.join(lines)), keys
    if kind == 'grid':  # the user's example: every number 1..9 with every number 1..9
        lo, hi = rng.choice([(1, 9), (1, 9), (1, 9), (0, 9), (1, 5), (2, 9), (5, 9), (1, 6)])
        lo2, hi2 = (lo, hi) if rng.random() < 0.5 else rng.choice([(1, 9), (10, 15), (10, 19), (11, 20), (20, 25), (6, 9)])
        lines = []
        for x in range(lo, hi + 1):
            row = []
            for y in range(lo2, hi2 + 1):
                row.append(f'{x} + {y} = {x + y}')
                keys.append(K('+', x, y))
            lines.append('; '.join(row))
        u = (f'Zbroji sve brojeve od {lo} do {hi} sa svim brojevima od {lo2} do {hi2}.' if hr else
             f'Add every number from {lo} to {hi} to every number from {lo2} to {hi2}.')
        return chat(u, '\n'.join(lines)), keys
    if kind == 'running':
        start = rng.choice([1, 1, 1, rng.randint(2, 30)])
        n = rng.randint(5, 15)
        step = rng.choice([1, 1, 1, 2, 3, 5, 10])
        xs = [start + i * step for i in range(n)]
        cur, lines = xs[0], []
        for x in xs[1:]:
            lines.append(f'{cur} + {x} = {cur + x}')
            keys.append(K('+', cur, x))
            cur += x
        assert cur == sum(xs)
        u = (f'Zbrajaj redom brojeve {", ".join(map(str, xs))} i piši međuzbrojeve.' if hr else
             f'Add {", ".join(map(str, xs))} in order and write the running totals.')
        return chat(u, '\n'.join(lines) + ('\nUkupno: ' if hr else '\nTotal: ') + str(cur)), keys
    if kind == 'countby':
        step, start = rng.randint(2, 25), rng.randint(0, 50)
        n = rng.randint(6, 14)
        xs = [start + i * step for i in range(n)]
        keys += [K('+', xs[i], step) for i in range(n - 1)]
        u = (rng.choice([f'Broji po {step} od {start}. Napiši {n} brojeva.', f'Počni od {start} i dodaj po {step}, {n - 1} puta.'])
             if hr else f'Count by {step} from {start}, {n} numbers.')
        return chat(u, ', '.join(map(str, xs))), keys
    if kind == 'subby':
        step = rng.randint(2, 25)
        start = rng.randint(step * 6, 200)
        n = min(rng.randint(6, 14), start // step + 1)
        xs = [start - i * step for i in range(n)]
        keys += [K('-', xs[i], step) for i in range(n - 1)]
        u = (rng.choice([f'Od {start} oduzimaj po {step}. Napiši {n} brojeva.', f'Broji unatrag po {step} od {start}.'])
             if hr else f'Count back by {step} from {start}, {n} numbers.')
        return chat(u, ', '.join(map(str, xs))), keys
    k = rng.randint(1, 20)  # subtraction table: (k + x) - k = x
    lines = []
    for x in range(0, 11):
        lines.append(f'{k + x} - {k} = {x}')
        keys.append(K('-', k + x, k))
    u = (f'Napiši tablicu oduzimanja broja {k}, od {k} - {k} do {k + 10} - {k}.' if hr else
         f'Write the subtraction table for {k}, from {k} - {k} to {k + 10} - {k}.')
    return chat(u, '\n'.join(lines)), keys


def g_mental(rng):
    hr = rng.random() < 0.85
    if rng.random() < 0.5:
        a, b = nd(rng, 2, 4), nd(rng, 2, 3)
        t, r = mental_add(a, b, hr)
        e, k = f'{a} + {b}', K('+', a, b)
    else:
        a, b = sorted((nd(rng, 2, 4), nd(rng, 2, 3)), reverse=True)
        t, r = mental_sub(a, b, hr)
        e, k = f'{a} - {b}', K('-', a, b)
    return chat(ask(rng, hr, MENTAL_HR, MENTAL_EN, e), t), [k]


def g_column(rng):
    hr = rng.random() < 0.85
    kind = rng.choices(['add', 'add3', 'sub'], [40, 15, 45])[0]
    if kind == 'add':
        nums = [nd(rng, 2, 7), nd(rng, 1, 7)]
        t, r = col_add_many(nums, hr)
        keys = [K('+', *nums)]
    elif kind == 'add3':
        nums = [nd(rng, 2, 5) for _ in range(3)]
        t, r = col_add_many(nums, hr)
        keys = [K('+', nums[0], nums[1]), K('+', nums[1], nums[2])]
    else:
        a, b = sorted((nd(rng, 2, 7), nd(rng, 1, 7)), reverse=True)
        if rng.random() < 0.25:  # zeros in the minuend: the hard borrowing cases (1000 - 999, 70003 - 29998)
            a = int(str(rng.randint(1, 9)) + '0' * rng.randint(2, 5) + str(rng.randint(0, 9)))
            b = rng.randint(1, a)
        nums = [a, b]
        t, r = col_sub(a, b, hr)
        keys = [K('-', a, b)]
    e = (' + ' if kind != 'sub' else ' - ').join(map(str, nums))
    if rng.random() < 0.3:  # asked for the number only: steps go to reasoning, answer stays bare
        return chat(ask(rng, hr, ASK_HR, ASK_EN, e) + ' ' + cue(rng, hr), str(r), reasoning=t), keys
    return chat(ask(rng, hr, STEP_HR, STEP_EN, e), t), keys


def g_equation(rng):
    hr = rng.random() < 0.85
    kind = rng.choice(['x+b', 'a+x', 'x-b', 'a-x', 'missing100', 'box'])
    a, b = rng.randint(2, 500), rng.randint(2, 500)
    if kind == 'x+b':
        c = a + b
        u = f'Riješi: x + {b} = {c}' if hr else f'Solve: x + {b} = {c}'
        t = (f'Nepoznati pribrojnik dobijem oduzimanjem: x = {c} - {b} = {a}.\nProvjera: {a} + {b} = {c}.\nx = {a}' if hr else
             f'The unknown addend is found by subtracting: x = {c} - {b} = {a}.\nCheck: {a} + {b} = {c}.\nx = {a}')
        return chat(u, t), [K('+', a, b), K('-', c, b)]
    if kind == 'a+x':
        c = a + b
        u = f'Riješi jednadžbu {a} + x = {c}.' if hr else f'Solve {a} + x = {c}.'
        t = (f'x = {c} - {a} = {b}.\nProvjera: {a} + {b} = {c}.\nx = {b}' if hr else f'x = {c} - {a} = {b}.\nCheck: {a} + {b} = {c}.\nx = {b}')
        return chat(u, t), [K('+', a, b), K('-', c, a)]
    if kind == 'x-b':
        u = f'Riješi: x - {b} = {a}' if hr else f'Solve: x - {b} = {a}'
        t = (f'Nepoznati umanjenik dobijem zbrajanjem: x = {a} + {b} = {a + b}.\nProvjera: {a + b} - {b} = {a}.\nx = {a + b}' if hr else
             f'The unknown minuend is found by adding: x = {a} + {b} = {a + b}.\nCheck: {a + b} - {b} = {a}.\nx = {a + b}')
        return chat(u, t), [K('+', a, b), K('-', a + b, b)]
    if kind == 'a-x':
        c = a + b
        u = f'Riješi jednadžbu {c} - x = {a}.' if hr else f'Solve {c} - x = {a}.'
        t = (f'Nepoznati umanjitelj: x = {c} - {a} = {b}.\nProvjera: {c} - {b} = {a}.\nx = {b}' if hr else
             f'The unknown subtrahend: x = {c} - {a} = {b}.\nCheck: {c} - {b} = {a}.\nx = {b}')
        return chat(u, t), [K('-', c, a), K('-', c, b)]
    if kind == 'missing100':
        top = rng.choice([10, 20, 50, 100, 100, 100, 1000, 1000])
        x = rng.randint(1, top - 1)
        u = (rng.choice([f'Koliko nedostaje broju {x} do {top}?', f'Koji broj trebam dodati broju {x} da dobijem {top}?'])
             if hr else f'How much do you add to {x} to get {top}?')
        t = f'{top} - {x} = {top - x}' + (f'\nProvjera: {x} + {top - x} = {top}' if rng.random() < 0.5 else '')
        return chat(u, t), [K('-', top, x), K('+', x, top - x)]
    c = a + b  # "box" form: _ + b = c
    u = (f'Koji broj treba upisati na crtu: ___ + {b} = {c}?' if hr else f'Which number goes in the blank: ___ + {b} = {c}?')
    return chat(u, f'{c} - {b} = {a}, dakle {a} + {b} = {c}.' if hr else f'{c} - {b} = {a}, so {a} + {b} = {c}.'), [K('+', a, b), K('-', c, b)]


def g_check(rng):
    hr = rng.random() < 0.85
    if rng.random() < 0.5:
        a, b = nd(rng, 1, 4), nd(rng, 1, 4)
        r, op = a + b, '+'
    else:
        a, b = sorted((nd(rng, 1, 4), nd(rng, 1, 4)), reverse=True)
        r, op = a - b, '-'
    wrong = rng.random() < 0.5
    shown = r
    if wrong:
        shown = r + rng.choice([-10, -9, -2, -1, 1, 2, 9, 10, 100, -100])
        if shown < 0 or shown == r:
            shown = r + 1
    e = f'{a} {op} {b}'
    u = (rng.choice([f'Provjeri: {e} = {shown}', f'Je li točno {e} = {shown}?', f'Učenik je napisao {e} = {shown}. Je li u pravu?'])
         if hr else rng.choice([f'Check: {e} = {shown}', f'Is {e} = {shown} correct?']))
    inv = f'{r} - {b} = {a}' if op == '+' else f'{r} + {b} = {a}'
    if hr:
        v = rng.randrange(4)  # varied layouts (pattern audit, 29 Nov 2026: one opener carried 85% of this part)
        verdict = f'Netočno. Točno je {e} = {r}, a ne {shown}.' if wrong else f'Točno, {e} = {r}.'
        if v == 0:
            t = f'{rng.choice(["Računam", "Izračun", "Provjeravam"])}: {e} = {r}. Provjera obrnutom operacijom: {inv}.\n' + verdict
        elif v == 1:
            t = verdict + f' Obrnuta operacija to potvrđuje: {inv}.'
        elif v == 2:
            t = f'{e} = {r}, jer je {inv}.\n' + ('Napisani rezultat nije točan.' if wrong else 'Rezultat je točan.')
        else:
            t = f'Usporedim: {e} daje {r}' + (f', a napisano je {shown}. Netočno.' if wrong else '. Točno.')
    else:
        t = f'Compute: {e} = {r}. Inverse check: {inv}.\n'
        t += f'Incorrect. The right result is {e} = {r}, not {shown}.' if wrong else f'Correct, {e} = {r}.'
    return chat(u, t), [K(op, a, b), K('-' if op == '+' else '+', r, b)]


def g_expr(rng):
    hr = rng.random() < 0.85
    a, b, c = rng.randint(10, 999), rng.randint(10, 999), rng.randint(10, 999)
    kind = rng.choice(['a+b-c', 'a-b+c', 'a-(b-c)', 'a+b+c', 'a-b-c'])
    if kind in ('a-b+c', 'a-b-c') and b > a:
        a, b = b, a
    if kind == 'a-b-c' and b + c > a:
        a = b + c + rng.randint(0, 500)
    if kind == 'a-(b-c)' and c > b:
        b, c = c, b
    if kind == 'a-(b-c)' and b - c > a:
        a = b - c + rng.randint(0, 500)
    if kind == 'a+b-c' and c > a + b:
        c = rng.randint(1, a + b)
    if kind == 'a-(b-c)':
        m = b - c
        e = f'{a} - ({b} - {c})'
        r = a - m
        steps = [(f'Najprije zagrada: ' if hr else 'Brackets first: ') + f'{b} - {c} = {m}', f'{a} - {m} = {r}']
        keys = [K('-', b, c), K('-', a, m)]
    else:
        o1, o2 = kind[1], kind[3]
        m = a + b if o1 == '+' else a - b
        r = m + c if o2 == '+' else m - c
        e = f'{a} {o1} {b} {o2} {c}'
        steps = [(rng.choice(['Računam slijeva nadesno: ', 'Bez zagrada idem redom slijeva: ', 'Prvo lijevi dio: ', '']) if hr else 'Left to right: ') + f'{a} {o1} {b} = {m}', f'{m} {o2} {c} = {r}']
        keys = [K(o1, a, b), K(o2, m, c)]
    assert r == eval(e)
    if rng.random() < 0.25:
        return chat(ask(rng, hr, ASK_HR, ASK_EN, e) + ' ' + cue(rng, hr), str(r), reasoning='\n'.join(steps)), keys
    return chat(ask(rng, hr, STEP_HR, STEP_EN, e), '\n'.join(steps) + ('\nRezultat: ' if hr else '\nResult: ') + str(r)), keys


def g_numbers(rng):
    hr = rng.random() < 0.9
    kind = rng.choice(['compare', 'round', 'place', 'neighbours', 'negative', 'words', 'fromwords', 'order'])
    if kind == 'compare':
        a, b = nd(rng, 1, 6), nd(rng, 1, 6)
        if rng.random() < 0.3:
            b = a + rng.choice([-1, 1, 10, -10])
        rel = '>' if a > b else '<' if a < b else '='
        u = f'Usporedi brojeve {a} i {b} (>, < ili =).' if hr else f'Compare {a} and {b} (>, < or =).'
        if a != b:
            why = (f' Razlika je {max(a, b) - min(a, b)}.' if hr else f' The difference is {max(a, b) - min(a, b)}.')
        else:
            why = ''
        return chat(u, f'{a} {rel} {b}.' + why), ([K('-', max(a, b), min(a, b))] if a != b else [])
    if kind == 'round':
        n = nd(rng, 2, 6)
        to = rng.choice([10, 100, 1000])
        if to >= n:
            to = 10
        r = (n + to // 2) // to * to
        lab = {10: 'deseticu', 100: 'stoticu', 1000: 'tisućicu'}[to] if hr else {10: 'ten', 100: 'hundred', 1000: 'thousand'}[to]
        dig = n % to // (to // 10)
        u = f'Zaokruži {n} na najbližu {lab}.' if hr else f'Round {n} to the nearest {lab}.'
        if hr:
            t = f'Gledam znamenku iza mjesta zaokruživanja: {dig}. ' + ('Ona je 5 ili veća, pa zaokružujem prema gore' if dig >= 5 else 'Ona je manja od 5, pa zaokružujem prema dolje') + f': {n} ≈ {r}'
        else:
            t = f'The next digit is {dig}. ' + ('It is 5 or more, so round up' if dig >= 5 else 'It is less than 5, so round down') + f': {n} ≈ {r}'
        return chat(u, t), []
    if kind == 'place':
        n = nd(rng, 3, 6)
        s = str(n)
        names = ['jedinica', 'desetica', 'stotica', 'tisućica', 'desetica tisućica', 'stotica tisućica'] if hr else \
            ['ones', 'tens', 'hundreds', 'thousands', 'ten thousands', 'hundred thousands']
        i = rng.randrange(len(s))
        d = s[::-1][i]
        u = f'Koja je znamenka na mjestu {names[i]} u broju {n}?' if hr else f'Which digit is in the {names[i]} place of {n}?'
        rasp = ' + '.join(map(str, parts(n)))
        return chat(u, (f'{n} = {rasp}. Na mjestu {names[i]} je znamenka {d}.' if hr else f'{n} = {rasp}. The {names[i]} digit is {d}.')), []
    if kind == 'neighbours':
        n = nd(rng, 1, 6)
        st = rng.choice([1, 10, 100])
        u = (f'Koji su susjedi broja {n} kad brojimo po {st}?' if hr else f'What comes before and after {n} counting by {st}?')
        lo = n - st
        t = (f'Prethodnik: {n} - {st} = {lo}. Sljedbenik: {n} + {st} = {n + st}.' if hr else
             f'Before: {n} - {st} = {lo}. After: {n} + {st} = {n + st}.')
        return chat(u, t), [K('-', n, st), K('+', n, st)]
    if kind == 'negative':
        a, b = rng.randint(0, 50), rng.randint(1, 80)
        if b <= a:
            b = a + rng.randint(1, 30)
        u = ask(rng, hr, ASK_HR, ASK_EN, f'{a} - {b}')
        t = (f'Oduzimam veći broj od manjeg, pa je rezultat negativan: {b} - {a} = {b - a}, dakle {a} - {b} = -{b - a}.' if hr else
             f'The larger number is subtracted from the smaller, so the result is negative: {b} - {a} = {b - a}, so {a} - {b} = -{b - a}.')
        return chat(u, t), [K('-', a, b), K('-', b, a)]
    if kind == 'words':
        n = rng.choice([rng.randint(0, 100), nd(rng, 3, 6)])
        return chat(f'Napiši broj {n} riječima.', words(n)[0].upper() + words(n)[1:] + '.'), []
    if kind == 'fromwords':
        n = rng.choice([rng.randint(0, 100), nd(rng, 3, 6)])
        return chat(f'Napiši znamenkama: {words(n)}.', str(n)), []
    xs = rng.sample(range(1, 10 ** rng.randint(2, 5)), rng.randint(4, 7))
    up = rng.random() < 0.5
    u = (f'Poredaj brojeve od najmanjeg do najvećeg: {"; ".join(map(str, xs))}.' if up else
         f'Poredaj brojeve od najvećeg do najmanjeg: {"; ".join(map(str, xs))}.') if hr else \
        (f'Order from smallest to largest: {"; ".join(map(str, xs))}.' if up else f'Order from largest to smallest: {"; ".join(map(str, xs))}.')
    return chat(u, ', '.join(map(str, sorted(xs, reverse=not up)))), []


def eur(c):
    """cents -> '12,50 eura' (Croatian decimal comma)."""
    e, cc = divmod(c, 100)
    return f'{e},{cc:02d}'


def g_money_time(rng):
    kind = rng.choice(['money_add', 'money_change', 'time_add', 'time_diff', 'measure', 'temp'])
    if kind == 'money_add':
        a, b = rng.randint(1, 60) * 10 + rng.choice([0, 5]), rng.randint(1, 60) * 10 + rng.choice([0, 5])
        a, b = a * 1, b * 1
        u = f'{name(rng)} kupuje kruh za {eur(a)} eura i mlijeko za {eur(b)} eura. Koliko plaća ukupno?'
        t = f'Pretvaram u cente: {a} + {b} = {a + b} centi.\n{a + b} centi = {eur(a + b)} eura.\nUkupno plaća {eur(a + b)} eura.'
        return chat(u, t), [K('+', a, b)]
    if kind == 'money_change':
        price = rng.randint(50, 1900)
        pay = rng.choice([x for x in (500, 1000, 2000, 5000) if x > price])
        who = name(rng)
        u = f'{who} plaća račun od {eur(price)} eura novčanicom od {pay // 100} eura. Koliko dobiva natrag?'
        t = f'U centima: {pay} - {price} = {pay - price}.\n{pay - price} centi = {eur(pay - price)} eura.\n{who} dobiva natrag {eur(pay - price)} eura.'
        return chat(u, t), [K('-', pay, price)]
    if kind == 'time_add':
        h, m = rng.randint(6, 20), rng.choice(range(0, 60, 5))
        d = rng.randint(10, 150)
        tot = h * 60 + m + d
        h2, m2 = divmod(tot, 60)
        u = f'Film počinje u {h}:{m:02d} i traje {qn(d, "minuta", acc=True)}. Kad završava?'
        t = (f'{m} + {d} = {m + d} minuta.\n' + (f'{m + d} minuta = {(m + d) // 60} h {(m + d) % 60} min.\n' if m + d >= 60 else '') +
             f'{h}:{m:02d} + {d} min = {h2}:{m2:02d}.\nFilm završava u {h2}:{m2:02d}.')
        return chat(u, t), [K('+', m, d)]
    if kind == 'time_diff':
        h1, m1 = rng.randint(6, 14), rng.choice(range(0, 60, 5))
        dur = rng.randint(20, 300)
        t1 = h1 * 60 + m1
        h2, m2 = divmod(t1 + dur, 60)
        u = f'Vlak kreće u {h1}:{m1:02d}, a stiže u {h2}:{m2:02d}. Koliko traje vožnja?'
        hh, mm = divmod(dur, 60)
        t = (f'U minutama od ponoći: {h1} × 60 + {m1} = {t1}, {h2} × 60 + {m2} = {t1 + dur}.\n{t1 + dur} - {t1} = {dur} minuta' +
             (f' = {hh} h {mm} min' if hh else '') + '.')
        return chat(u, t), [K('-', t1 + dur, t1)]
    if kind == 'measure':
        a_m, a_cm, b_cm = rng.randint(1, 9), rng.randint(0, 99), rng.randint(10, 250)
        a = a_m * 100 + a_cm
        u = f'Daska je duga {a_m} m {a_cm} cm. Od nje odrežemo {b_cm} cm. Koliko ostaje?'
        if b_cm > a:
            b_cm = rng.randint(1, a)
            u = f'Daska je duga {a_m} m {a_cm} cm. Od nje odrežemo {b_cm} cm. Koliko ostaje?'
        r = a - b_cm
        t = f'{a_m} m {a_cm} cm = {a} cm.\n{a} - {b_cm} = {r} cm' + (f' = {r // 100} m {r % 100} cm' if r >= 100 else '') + '.'
        return chat(u, t), [K('-', a, b_cm)]
    t0, d = rng.randint(-10, 25), rng.randint(1, 15)
    up = rng.random() < 0.5
    t1 = t0 + d if up else t0 - d
    u = f'Ujutro je bilo {t0} °C. Do podneva je temperatura {"porasla" if up else "pala"} za {d} °C. Kolika je temperatura u podne?'
    return chat(u, f'{t0} {"+" if up else "-"} {d} = {t1}. U podne je {t1} °C.'), []


def g_wordprob(rng):
    """One- and two-step addition/subtraction problems, Croatian only."""
    noun = rng.choice(list(NOUNS))
    who = name(rng)
    other = name(rng)
    while other == who:
        other = name(rng)
    f = fem(who)
    a, b = rng.randint(2, 99), rng.randint(2, 99)
    kind = rng.choice(['get', 'give', 'together', 'more', 'bus', 'pages', 'twostep', 'twostep2', 'age'])
    G = gpl(noun)
    if kind == 'get':
        u = f'{who} ima {qn(a, noun, True)}. {"Dobila" if f else "Dobio"} je još {qn(b, noun, True)}. Koliko {G} sada ima?'
        calc, r, keys = f'{a} + {b} = {a + b}', a + b, [K('+', a, b)]
        ans = f'{who} sada ima {qn(r, noun, True)}.'
    elif kind == 'give':
        a, b = max(a, b) + 1, min(a, b)
        u = f'{who} ima {qn(a, noun, True)}. {"Poklonila" if f else "Poklonio"} je {qn(b, noun, True)} prijatelju. Koliko {G} {"joj" if f else "mu"} je ostalo?'
        calc, r, keys = f'{a} - {b} = {a - b}', a - b, [K('-', a, b)]
        ans = f'Ostalo {"joj" if f else "mu"} je {qn(r, noun)}.' if slot(r) == 2 else f'{who} sada ima {qn(r, noun, True)}.'
    elif kind == 'together':
        u = f'{who} ima {qn(a, noun, True)}, a {other} {qn(b, noun, True)}. Koliko {G} imaju zajedno?'
        calc, r, keys = f'{a} + {b} = {a + b}', a + b, [K('+', a, b)]
        ans = f'Zajedno imaju {qn(r, noun, True)}.'
    elif kind == 'more':
        a, b = max(a, b) + 1, min(a, b)
        u = f'{who} ima {qn(a, noun, True)}, a {other} {qn(b, noun, True)}. Za koliko {who} ima više {G} od {GEN_NAME[other]}?'
        calc, r, keys = f'{a} - {b} = {a - b}', a - b, [K('-', a, b)]
        ans = f'{who} ima {qn(r, noun, True)} više.'
    elif kind == 'bus':
        def five(lo, hi):  # numbers taking the genitive plural, so 'je ušlo' agrees
            while True:
                x = rng.randint(lo, hi)
                if slot(x) == 2:
                    return x
        a, b = rng.randint(10, 60), five(5, 30)
        c = five(5, a + b)
        be = lambda n: 'su' if slot(n) == 1 else 'je'
        u = (f'U autobusu {be(a)} {qn(a, "putnik")}. Na stanici je ušlo još {qn(b, "putnik")}, a izašlo {qn(c, "putnik")}. '
             f'Koliko je putnika sada u autobusu?')
        calc, r, keys = f'{a} + {b} = {a + b}; {a + b} - {c} = {a + b - c}', a + b - c, [K('+', a, b), K('-', a + b, c)]
        ans = f'U autobusu {be(r)} sada {qn(r, "putnik")}.'
    elif kind == 'pages':
        tot, read = rng.randint(80, 400), None
        read = rng.randint(10, tot - 1)
        u = f'Knjiga ima {qn(tot, "stranica", True)}. {who} je {"pročitala" if f else "pročitao"} {qn(read, "stranica", True)}. Koliko {gpl("stranica")} još treba pročitati?'
        u = u.replace(' stranica', ' stranica')
        calc, r, keys = f'{tot} - {read} = {tot - read}', tot - read, [K('-', tot, read)]
        ans = f'Treba pročitati još {qn(r, "stranica", True)}.'
        u = re.sub(r'(\d+) stranica\b', lambda m: f'{m.group(1)} ' + ('stranicu' if slot(int(m.group(1))) == 0 else 'stranica'), u)
        ans = re.sub(r'(\d+) stranica\b', lambda m: f'{m.group(1)} ' + ('stranicu' if slot(int(m.group(1))) == 0 else 'stranica'), ans)
    elif kind == 'twostep':
        c = rng.randint(2, a + b)
        u = (f'{who} je u ponedjeljak {"ubrala" if f else "ubrao"} {qn(a, noun, True)}, a u utorak {qn(b, noun, True)}. '
             f'Zatim je {qn(c, noun, True)} {"dala" if f else "dao"} susjedima. Koliko {G} {"joj" if f else "mu"} je ostalo?')
        calc, r, keys = f'{a} + {b} = {a + b}; {a + b} - {c} = {a + b - c}', a + b - c, [K('+', a, b), K('-', a + b, c)]
        ans = f'Ostalo {"joj" if f else "mu"} je {qn(r, noun)}.' if slot(r) == 2 else f'{who} sada ima {qn(r, noun, True)}.'
    elif kind == 'twostep2':
        d = rng.randint(2, 40)
        u = (f'{who} ima {qn(a, noun, True)}. {other} ima {d} više od {"nje" if f else "njega"}. Koliko {G} imaju zajedno?')
        calc, r, keys = f'{a} + {d} = {a + d}; {a} + {a + d} = {a + a + d}', a + a + d, [K('+', a, d), K('+', a, a + d)]
        ans = f'Zajedno imaju {qn(r, noun, True)}.'
    else:
        age, diff = rng.randint(5, 40), rng.randint(2, 35)
        yrs = rng.randint(2, 20)
        u = f'{who} ima {qn(age, "godina", True)}. {other} je {qn(diff, "godina", True)} {"starija" if fem(other) else "stariji"}. Koliko će godina imati {other} za {qn(yrs, "godina", True)}?'
        r = age + diff + yrs
        calc, keys = f'{age} + {diff} = {age + diff}; {age + diff} + {yrs} = {r}', [K('+', age, diff), K('+', age + diff, yrs)]
        ans = f'{other} će imati {qn(r, "godina", True)}.'
        u = re.sub(r'(\d+) godina\b', lambda m: f'{m.group(1)} ' + ('godinu' if slot(int(m.group(1))) == 0 else 'godine' if slot(int(m.group(1))) == 1 else 'godina'), u)
        ans = re.sub(r'(\d+) godina\b', lambda m: f'{m.group(1)} ' + ('godinu' if slot(int(m.group(1))) == 0 else 'godine' if slot(int(m.group(1))) == 1 else 'godina'), ans)
    if rng.random() < 0.25:
        return chat(u + '\n' + cue(rng, True), str(r)), keys, u
    lead = rng.choice(['', '', 'Riješi korak po korak.\n', 'Objasni račun.\n'])
    v = rng.randrange(4)  # varied layouts (pattern audit, 29 Nov 2026)
    if v == 0:
        body = f'{rng.choice(["Računam", "Račun", "Postupak"])}: {calc}.\nOdgovor: {ans}'
    elif v == 1:
        body = f'{calc}.\n{ans}'
    elif v == 2:
        body = '\n'.join(f'{i + 1}. {x.strip()}.' for i, x in enumerate(calc.split(';'))) + f'\n\n{ans}'
    else:
        body = f'{ans} ({calc})'
    return chat(lead + u, body), keys, u


SIGNS = [('+', 'plus', 'zbrajanje', 'plus'), ('-', 'minus', 'oduzimanje', 'minus'), ('×', 'puta', 'množenje', 'times'),
         ('·', 'puta', 'množenje', 'times'), ('*', 'puta (zvjezdica, u računalima)', 'množenje', 'times'),
         (':', 'podijeljeno s', 'dijeljenje', 'divided by'), ('÷', 'podijeljeno s', 'dijeljenje', 'divided by'),
         ('/', 'podijeljeno s (kosa crta, i razlomačka crta)', 'dijeljenje', 'divided by'), ('=', 'jednako', 'jednakost', 'equals'),
         ('≠', 'nije jednako', 'nejednakost', 'is not equal to'), ('<', 'manje od', 'usporedba: lijevi broj je manji', 'is less than'),
         ('>', 'veće od', 'usporedba: lijevi broj je veći', 'is greater than'), ('≤', 'manje ili jednako', 'usporedba', 'is at most'),
         ('≥', 'veće ili jednako', 'usporedba', 'is at least'), ('²', 'na kvadrat', 'kvadriranje: broj pomnožen sam sa sobom', 'squared'),
         ('³', 'na kub', 'kubiranje: broj tri puta pomnožen sam sa sobom', 'cubed'), ('√', 'drugi korijen iz', 'korjenovanje', 'square root of'),
         ('%', 'posto', 'postotak: dio od sto', 'percent')]
OPWORD = {'+': 'plus', '-': 'minus', '×': 'puta', '·': 'puta', '*': 'puta', ':': 'podijeljeno s', '/': 'podijeljeno s', '÷': 'podijeljeno s'}
OPWORD_EN = {'+': 'plus', '-': 'minus', '×': 'times', '·': 'times', '*': 'times', ':': 'divided by', '/': 'divided by', '÷': 'divided by'}
RELWORD = {'<': 'manje je od', '>': 'veće je od', '=': 'jednako je', '≤': 'manje je ili jednako', '≥': 'veće je ili jednako', '≠': 'nije jednako'}
NAMES_OP = {'+': ('zbroj', 'pribrojnik', 'pribrojnik'), '-': ('razlika', 'umanjenik', 'umanjitelj'),
            '×': ('umnožak', 'faktor', 'faktor'), ':': ('količnik', 'djeljenik', 'djelitelj')}


def g_symbols(rng):
    """Signs <-> words <-> operations (user, 29 Nov 2026): 'napiši riječima', 'napiši formulom', sign meanings,
    operation names, comparisons, squares, cubes, square roots."""
    kind = rng.choice(['say', 'say', 'formula', 'sign', 'names', 'relation', 'relation', 'square', 'root', 'sayen'])
    if kind in ('say', 'sayen'):
        op = rng.choice(list(OPWORD))
        if op in '+-':
            a, b = rng.randint(0, 120), rng.randint(0, 120)
            if op == '-' and b > a:
                a, b = b, a
            r = a + b if op == '+' else a - b
        elif op in '×·*':
            a, b = rng.randint(0, 12), rng.randint(0, 12)
            r = a * b
        else:
            b = rng.randint(1, 12)
            r = rng.randint(0, 12)
            a = b * r
        e = f'{a} {op} {b} = {r}'
        key = K({'·': '*', '×': '*', '*': '*', '÷': ':', '/': ':'}.get(op, op), a, b)
        if kind == 'sayen':
            return chat(f'Write in words: {e}', f'{a} {OPWORD_EN[op]} {b} equals {r}.'), [key]
        ow = OPWORD[op] if OPWORD[op] != 'podijeljeno s' else f'podijeljeno {s_(b)}'
        w = f'{words(a)} {ow} {words(b)} jednako je {words(r)}.'
        u = rng.choice([f'Napiši riječima: {e}', f'Kako se čita {e}?', f'Pročitaj naglas: {e}'])
        return chat(u, w[0].upper() + w[1:]), [key]
    if kind == 'formula':
        op = rng.choice(['+', '-', '×', ':'])
        b = rng.randint(2, 30)
        a = rng.randint(b, 200) if op != ':' else b * rng.randint(2, 20)
        r = {'+': a + b, '-': a - b, '×': a * b, ':': a // b}[op]
        nm, x, y = NAMES_OP[op]
        u = rng.choice([f'Napiši formulom: {nm} brojeva {a} i {b}.', f'Zapiši izraz: {nm} brojeva {a} i {b}, pa ga izračunaj.'])
        if op == '-':
            u = rng.choice([u, f'Napiši formulom: broj {a} umanjen za {b}.'])
        if op == ':':
            u = rng.choice([u, f'Napiši formulom: broj {a} podijeljen {s_(b)} {b}.'])
        return chat(u, f'{a} {op} {b} = {r}'), [K({'×': '*'}.get(op, op), a, b)]
    if kind == 'sign':
        s, w, what, en = rng.choice(SIGNS)
        u = rng.choice([f'Što znači znak {s}?', f'Kako se čita znak {s}?', f'Koji znak znači "{w.split(" (")[0]}"?'])
        if u.startswith('Koji'):
            return chat(u, f'Znak {s}.'), []
        ex = {'+': '3 + 4 = 7', '-': '9 - 5 = 4', '×': '6 × 7 = 42', '·': '2 · 8 = 16', '*': '5 * 3 = 15', ':': '12 : 4 = 3',
              '÷': '20 ÷ 5 = 4', '/': '1/2 je pola, 10 / 2 = 5', '=': '2 + 2 = 4', '≠': '3 ≠ 5', '<': '3 < 8', '>': '9 > 4',
              '≤': 'x ≤ 5 znači da je x najviše 5', '≥': 'x ≥ 18 znači da je x najmanje 18', '²': '5² = 5 × 5 = 25',
              '³': '2³ = 2 × 2 × 2 = 8', '√': '√49 = 7 jer je 7 × 7 = 49', '%': '50 % od 80 je 40'}[s]
        return chat(u, f'Znak {s} čita se "{w}". Označava {what}. Primjer: {ex}.'), []
    if kind == 'names':
        op = rng.choice(['+', '-', '×', ':'])
        b = rng.randint(2, 20)
        a = rng.randint(b, 99) if op != ':' else b * rng.randint(2, 12)
        r = {'+': a + b, '-': a - b, '×': a * b, ':': a // b}[op]
        nm, x, y = NAMES_OP[op]
        u = f'Kako se zovu brojevi u računu {a} {op} {b} = {r}?'
        if op in '+×':
            t = f'{a} i {b} su {x}i ({"pribrojnici" if op == "+" else "faktori"}), a {r} je {nm}.'
            t = t.replace('pribrojniki', 'pribrojnici').replace('faktori ', 'faktori ').replace('faktori (faktori)', 'faktori').replace('pribrojnici (pribrojnici)', 'pribrojnici')
        else:
            t = f'{a} je {x}, {b} je {y}, a {r} je {nm}.'
        return chat(u, t), [K({'×': '*'}.get(op, op), a, b)]
    if kind == 'relation':
        a, b = rng.randint(0, 999), rng.randint(0, 999)
        if rng.random() < 0.2:
            b = a
        rel = rng.choice(['<', '>', '=', '≤', '≥', '≠'])
        truth = {'<': a < b, '>': a > b, '=': a == b, '≤': a <= b, '≥': a >= b, '≠': a != b}[rel]
        q = rng.random()
        if q < 0.5:
            u = f'Je li točno: {a} {rel} {b}?'
            real = '<' if a < b else '>' if a > b else '='
            t = ('Da, ' if truth else 'Ne, ') + f'{a} {RELWORD[rel]} {b}' + (' je točno.' if truth else f' nije točno; točno je {a} {real} {b}.')
            t = t.replace(f'{a} {RELWORD[rel]} {b} je točno', f'tvrdnja "{a} {RELWORD[rel]} {b}" je točna').replace(
                f'{a} {RELWORD[rel]} {b} nije točno', f'tvrdnja "{a} {RELWORD[rel]} {b}" nije točna')
            return chat(u, t), []
        if q < 0.75:
            return chat(f'Napiši riječima: {a} {rel} {b}', f'{words(a)[0].upper() + words(a)[1:]} {RELWORD[rel]} {words(b)}.'), []
        lo = min(a, b)
        return chat(f'Koji je broj manji, {a} ili {b}?' if a != b else f'Koji je broj veći, {a} ili {b}?',
                    f'{lo} je manji, jer je {lo} < {max(a, b)}.' if a != b else f'Brojevi su jednaki: {a} = {b}.'), []
    if kind == 'square':
        n = rng.randint(1, 30)
        if rng.random() < 0.3 and n <= 12:
            return chat(rng.choice([f'Koliko je {n}³?', f'Izračunaj {n} na kub.']), f'{n}³ = {n} × {n} × {n} = {n * n} × {n} = {n ** 3}'), []
        u = rng.choice([f'Koliko je {n}²?', f'Izračunaj kvadrat broja {n}.', f'Koliko je {n} na kvadrat?', f'Što je {n}²? Napiši i riječima.'])
        t = f'{n}² = {n} × {n} = {n * n}'
        if 'riječima' in u:
            t += f'\nRiječima: {words(n)} na kvadrat jednako je {words(n * n)}.'
        return chat(u, t), []
    n = rng.randint(1, 30)
    u = rng.choice([f'Koliko je √{n * n}?', f'Koliko je drugi korijen iz {n * n}?', f'Koji broj pomnožen sam sa sobom daje {n * n}?'])
    return chat(u, f'√{n * n} = {n}, jer je {n} × {n} = {n * n}.'), []


GEN = dict(symbols=g_symbols, facts=g_facts, chains=g_chain, mental=g_mental, column=g_column, equation=g_equation, check=g_check,
           expr=g_expr, numbers=g_numbers, money_time=g_money_time)


def sheet(rng, pool):
    """Pretrain document: a worksheet of 8-20 tasks from finished rows, then 'Rješenja' with the answers."""
    n = rng.randint(8, 20)
    rows = rng.sample(pool, n)
    title = rng.choice(['Vježba: zbrajanje i oduzimanje', 'Radni listić iz matematike', 'Zadaci za vježbu', 'Domaća zadaća',
                        'Ponavljanje: računanje do milijun', 'Matematika, vježba računanja'])
    q = [f'{i + 1}. {r[0]["content"]}' for i, r in enumerate(rows)]
    a = [f'{i + 1}. {r[1]["content"]}' for i, r in enumerate(rows)]
    return f'{title}\n\n' + '\n'.join(q) + '\n\nRješenja\n\n' + '\n\n'.join(a)


# ------------------------------------------------------------------ decontamination
EXPR = re.compile(r'(\d+)\s*([+\-−×x*÷:/])\s*(?=(\d+))')


def eval_keys():
    keys = set()
    for l in open(MID / 'arith-probe-v82.jsonl'):
        r = json.loads(l)
        for a, op, b in EXPR.findall(r['question']):
            keys.add(norm_key(op, int(a), int(b)))
    bank = CUR.parent / 'data/croguana-wide-diagnostic-v1/tasks.jsonl'
    for l in open(bank):
        r = json.loads(l)
        if not r['id'].startswith('A'):  # arithmetic groups only; other groups' ranges/dates ("2-5") are not expressions
            continue
        for m in r['messages']:
            for a, op, b in EXPR.findall(m.get('content', '')):
                keys.add(norm_key(op, int(a), int(b)))
    texts = {json.loads(l)['question'] for l in open(MID / 'wordprob-dev.jsonl')}
    # Single-digit + and - facts (both operands <= 9) are the addition table itself and are not excluded: in the wide
    # A groups they occur only inside fraction/bracket items ("1/(1 + 1/2)", "7 - [3 - (2 - 5)]"), never as a tested
    # bare sum. Single-digit multiplication (6 x 7 is a real item) stays excluded.
    keys = {k for k in keys if not (k[0] in '+-' and k[1] <= 9 and k[2] <= 9)}
    return keys, texts


def norm_key(op, a, b):
    op = {'−': '-', 'x': '*', '×': '*', '÷': ':', '/': ':'}.get(op, op)
    return K(op, a, b)


def screen():
    sys.path.insert(0, str(CUR / 'analysis/provenance-migration-20261128'))
    import decontam_v2 as D
    import pickle
    auto = pickle.load(open(CUR / 'datasets/minimind-pretrain-curated-v2/work/reserved-v2.pkl', 'rb'))

    def add(texts):
        for t in texts:
            if isinstance(t, str) and len(t) >= 40:
                w = D.normal(t).split()
                for i in range(0, len(w) - 9, 4):
                    auto.add_word(' ' + ' '.join(w[i:i + 10]) + ' ', True)
    for f in sorted((CUR / 'analysis/balkan-bench-20261124/sle-hr-local/data').rglob('*.parquet')):  # all 9 SLE-hr tasks (publish copy removed 29 Nov)
        add(s for r in D.pq.read_table(f).to_pylist() for s in D.strings(r))
    for d in sorted(Path('<DATA>/croguana-evals').iterdir()):
        for f in d.glob('*.jsonl'):
            add(s for l in open(f) for s in D.strings(json.loads(l)))
    add(s for l in open(MID / 'exams-hr-dev.jsonl') for s in D.strings(json.loads(l)))
    add(s for l in open(CUR / 'prepared/yugogpt-croatian-v1/data/stageB/dev.jsonl') for s in D.strings(json.loads(l)['messages']))
    add(s for l in open(MID / 'wordprob-dev.jsonl') for s in D.strings(json.loads(l)))
    add(s for l in open(CUR.parent / 'data/croguana-wide-diagnostic-v1/tasks.jsonl') for s in D.strings(json.loads(l)['messages']))
    for r in ('xnli-hr-v1', 'truthfulqa-hr-v1', 'mmlu-hr-v1'):  # wave-3 evaluation sets (29 Nov 2026)
        for f in sorted((CUR / 'datasets' / r / 'translated').glob('*.jsonl')):
            add(s for l in open(f) for s in D.strings(json.loads(l)))
    auto.make_automaton()
    return lambda text: next(auto.iter(' ' + D.normal(text) + ' '), None) is None


QUOTES = re.compile('[„“”«»‘’‚]')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--no-screen', action='store_true')
    args = ap.parse_args()
    target = {k: int(v * args.scale) for k, v in dict(symbols=20000, facts=40000, chains=15000, mental=40000, column=40000, equation=20000,
                                                     check=20000, expr=20000, numbers=20000, money_time=15000,
                                                     wordprob=40000).items()}
    ekeys, etexts = eval_keys()
    ok = (lambda t: True) if args.no_screen else screen()
    rng = random.Random(29112026)
    stats, kept = {}, {}
    seen = set()
    for part, n in target.items():
        rows, drop = [], Counter()
        tries = 0
        while len(rows) < n and tries < n * 5:
            tries += 1
            if part == 'wordprob':
                msgs, keys, utext = g_wordprob(rng)
                if utext in etexts:
                    drop['eval_text'] += 1
                    continue
            else:
                msgs, keys = GEN[part](rng)
            if any(k in ekeys for k in keys):
                drop['eval_expr'] += 1
                continue
            text = ' '.join(m['content'] + ' ' + m.get('reasoning_content', '') for m in msgs)
            assert not QUOTES.search(text), text
            sig = msgs[0]['content'] + '\x00' + msgs[1]['content']
            if sig in seen:
                drop['duplicate'] += 1
                continue
            if not ok(text):
                drop['screen'] += 1
                continue
            seen.add(sig)
            rows.append(dict(id=f'racun:{part}:{len(rows)}', part=f'racun-{part}', messages=msgs))
        kept[part] = rows
        stats[part] = dict(rows=len(rows), dropped=dict(drop))
        print(part, stats[part], flush=True)
    # pretrain worksheets from Croatian rows without reasoning (the answer must be visible in the text)
    pool = [r['messages'] for p in ('symbols', 'facts', 'mental', 'column', 'equation', 'check', 'expr', 'numbers', 'money_time', 'wordprob')
            for r in kept[p] if 'reasoning_content' not in r['messages'][1] and not re.search(r'[A-Za-z]{3,}', '') ]
    pool = [m for m in pool if not re.search(r'\b(What|Compute|Solve|Add|Check|Is|Round|Order|Which|Count|How|Write|Calculate|Work)\b', m[0]['content'])]
    sheets = [dict(id=f'racun:sheet:{i}', part='racun-sheet', text=sheet(rng, pool)) for i in range(int(10000 * args.scale))]
    stats['sheet'] = dict(rows=len(sheets))
    for part, rows in list(kept.items()) + [('sheet', sheets)]:
        with gzip.open(HERE / f'out/racun-{part}.jsonl.gz', 'wt', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(CUR / 'prepared/minimind-hr-en-base-v8.3-anneal/tokenizer.json'))
        for part, rows in list(kept.items()) + [('sheet', sheets)]:
            texts = [r.get('text') or ' '.join(m['content'] + ' ' + m.get('reasoning_content', '') for m in r['messages']) for r in rows]
            stats[part]['tokens'] = sum(len(e.ids) for e in tok.encode_batch(texts))
        stats['total_tokens'] = sum(v.get('tokens', 0) for v in stats.values() if isinstance(v, dict))
    except Exception as e:  # token count is informative only
        stats['token_error'] = repr(e)
    stats['eval_keys'] = len(ekeys)
    (HERE / 'out/stats.json').write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in stats.items()}, ensure_ascii=False))


if __name__ == '__main__':
    main()

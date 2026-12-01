"""v8.5 think policy: think only when invited (1 Dec 2026, user: prep the v8.5 think fix in SFT and DPO data).

Diagnosis (analysis/v84-readout/NOTES.md, audit.py): racun-hr-v1 (column, expr) and every zadaci-hr-v1 part generate
"Odgovori samo konačnim brojem." -> <think> steps </think> -> bare answer (27,659 rows of the full sets; the same rows
are in the v8.4 mid streams and the SFT sample). v8.4 learned "only the number" = "think first": 71% of its GSM8K-hr
bare-answer replies open with <think> and run out of budget.

Rule from v8.5 on:  a think block appears  <=>  the prompt invites thinking.
  - BARE prompt (asks for only the number / letter / result / a short answer) + think block -> split by DIFFICULTY
    (v2.1, user 1 Dec; v2 used a 50/50 hash split): EASY (mental-sized, see hard()) -> think removed, bare answer only;
    HARD -> the bare cue replaced by an INVITE+bare cue ("Razmisli, a zatim napiši samo konačni broj."), think kept.
    So the model never trains on "only the number" for a computation it cannot do without written working.
  - Think block without any cue -> an invite cue is appended to the prompt (so thinking is always asked for).
  - No think block -> unchanged (visible worked steps in the answer are not affected).
Cue strings are software (generator-style templates). Used by the v8.5 SFT builder and the v8.5 mid/anneal packers.
"""
import hashlib, json, re

BARE = re.compile(r'samo (konačn\w+ )?(broj\w*|rezultat\w*|slov\w*|odgovor\w*|riječ\w*)|samo konačn\w*|bez postupka|'
                  r'odgovori kratko|kratko odgovori|daj samo|napiši samo|jednom riječju|jednim brojem|jednim brojkom|odgovori brojem|'
                  r'only the (final )?(number|answer|letter|result)|final number only|just the (result|number|answer)|'
                  r'answer with (only|just)|no steps|answer briefly', re.I)
INVITE = re.compile(r'razmisli|korak po korak|pokaži (račun|postupak)|objasni postupak|think (it )?through|think (first|before)|step by step|show (your )?(work|steps)', re.I)
INVITE_HR = ['Razmisli, a zatim napiši samo konačni broj.', 'Prvo razmisli korak po korak, a na kraju daj samo rezultat.',
             'Smiješ razmisliti prije odgovora; na kraju napiši samo konačni odgovor.']
INVITE_EN = ['Think it through, then give only the final number.', 'Think step by step, then give just the result.',
             'You may think first; end with only the final answer.']
INVITE_PLAIN_HR = ['Razmisli prije odgovora.', 'Razmisli korak po korak.', 'Prvo razmisli, pa odgovori.']
INVITE_PLAIN_EN = ['Think before you answer.', 'Think step by step.', 'Think first, then answer.']
# sentence-level bare cues to replace in variant B (the whole sentence that carries the bare instruction)
BARE_SENT = re.compile(r'[^.?!\n]*(' + BARE.pattern + r')[^.?!\n]*[.?!]?', re.I)


def _h(rid, salt=''):
    return int(hashlib.sha1((salt + rid).encode()).hexdigest(), 16)


def _en(text):
    return bool(re.search(r'\b(the|what|how|answer|give|only)\b', text, re.I)) and not re.search(r'[čćžšđ]', text, re.I)


NUM = re.compile(r'(?<![\d.,])\d+(?:[.,]\d+)?')
MULDIV = re.compile(r'\d\s*[×x*:/÷]\s*\d|puta|podijel|dijeli|posto|%', re.I)


def hard(prompt):
    """v2.1 (1 Dec 2026, user: split by difficulty, not 50/50). A bare-answer task is HARD (needs written working at 0.12B)
    when: any number has 4+ digits; or the prompt has 3+ numbers (multi-step, state tracking); or it multiplies,
    divides or takes a percentage with a number >= 100 or with two numbers >= 10 (57 × 63 is hard, 12 × 7 easy). Otherwise it is EASY (mental-sized) and is answered bare."""
    nums = [float(n.replace(',', '.')) for n in NUM.findall(prompt)]
    if not nums:
        return False  # non-numeric (logic, lookup in a note): the answer can be given directly
    if max(nums) >= 1000 or len(nums) >= 3:
        return True
    s = sorted(nums)
    return bool(MULDIV.search(prompt)) and (s[-1] >= 100 or (len(s) >= 2 and s[-2] >= 10))


def has_think(msg):
    return bool(msg.get('reasoning_content')) or '<think>' in (msg.get('content') or '')


def strip_think(msg):
    m = dict(msg); m.pop('reasoning_content', None)
    c = m.get('content') or ''
    if '<think>' in c:
        c = re.sub(r'<think>.*?</think>\s*', '', c, flags=re.S)
    m['content'] = c.strip()
    return m


def apply(messages, rid):
    """messages: list of {role, content[, reasoning_content]}. Returns (new_messages, action)."""
    users = [i for i, m in enumerate(messages) if m['role'] == 'user']
    asst = [i for i, m in enumerate(messages) if m['role'] == 'assistant']
    if not users or not asst or not has_think(messages[asst[-1]]):
        return messages, 'unchanged'
    ui, ai = users[-1], asst[-1]
    u = messages[ui]['content']; out = [dict(m) for m in messages]
    if INVITE.search(u):
        return messages, 'invited'
    en = _en(u)
    if BARE.search(u):
        if not hard(u):  # A (easy, mental-sized): obey the bare instruction, no thinking
            out[ai] = strip_think(out[ai])
            if not out[ai]['content']:
                return messages, 'unchanged'
            return out, 'bare_stripped'
        cue = (INVITE_EN if en else INVITE_HR)[_h(rid, 'c') % 3]  # B (hard): invite thinking explicitly, keep the think block
        new_u, n = BARE_SENT.subn(' ' + cue, u, count=1)
        out[ui] = dict(out[ui], content=re.sub(r'\s+\n', '\n', new_u).strip() if n else u.rstrip() + ' ' + cue)
        return out, 'bare_to_invite'
    cue = (INVITE_PLAIN_EN if en else INVITE_PLAIN_HR)[_h(rid, 'p') % 3]
    out[ui] = dict(out[ui], content=u.rstrip() + ('\n' if '\n' in u else ' ') + cue)
    return out, 'cue_added'


def bare_ok(prompt, answer):
    """For the v8.5 DPO check: when the prompt asks for a bare answer and does not invite thinking, the answer must
    not think and must be short (a number, a letter or a few words)."""
    if not BARE.search(prompt) or INVITE.search(prompt):
        return True
    a = answer.strip()
    return '<think>' not in a and len(a.split()) <= 8


if __name__ == '__main__':  # self-test on a few made-up rows (software strings)
    r1 = [dict(role='user', content='Koliko je 1128 - 71? Odgovori samo konačnim brojem.'),
          dict(role='assistant', content='1057', reasoning_content='1128 - 71 = 1057')]
    for rid in ('x1', 'x2'):
        m, a = apply(r1, rid); print(a, '|', m[0]['content'], '|', m[1])
    r3 = [dict(role='user', content='Koliko je 47 + 38? Odgovori samo konačnim brojem.'), dict(role='assistant', content='85', reasoning_content='47 + 38 = 85')]
    print(apply(r3, 'z1'))
    for q in ('Koliko je 2280469 - 45055?', 'Koliko je 12 × 7?', 'Koliko je 120 × 7?', 'Počni od 12, dodaj 5, oduzmi 7.', 'Je li 129 paran broj?', 'Koliko je posto 72 od 480?'):
        print(hard(q), q)
    r2 = [dict(role='user', content='Je li Delta proizvela Jake32?'), dict(role='assistant', content='Ne.', reasoning_content='...')]
    print(apply(r2, 'y1'))
    print(bare_ok('Koliko je 2+2? Odgovori samo konačnim brojem.', '<think>2+2=4</think>4'), bare_ok('Koliko je 2+2? Odgovori samo konačnim brojem.', '4'))

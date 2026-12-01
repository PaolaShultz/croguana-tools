"""v8.5 think policy: think only when invited (1 Dec 2026, user: prep the v8.5 think fix in SFT and DPO data).

Diagnosis (analysis/v84-readout/NOTES.md, audit.py): racun-hr-v1 (column, expr) and every zadaci-hr-v1 part generate
"Odgovori samo konačnim brojem." -> <think> steps </think> -> bare answer (27,659 rows of the full sets; the same rows
are in the v8.4 mid streams and the SFT sample). v8.4 learned "only the number" = "think first": 71% of its GSM8K-hr
bare-answer replies open with <think> and run out of budget.

Rule from v8.5 on:  a think block appears  <=>  the prompt invites thinking.
  - BARE prompt (asks for only the number / letter / result / a short answer) + think block -> split by a stable hash
    of the row id:  A) same prompt, think removed, bare answer only;  B) the bare cue replaced by an INVITE+bare cue
    ("Razmisli, a zatim napiši samo konačni broj."), think kept.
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
        if _h(rid) % 2 == 0:  # A: obey the bare instruction, no thinking
            out[ai] = strip_think(out[ai])
            if not out[ai]['content']:
                return messages, 'unchanged'
            return out, 'bare_stripped'
        cue = (INVITE_EN if en else INVITE_HR)[_h(rid, 'c') % 3]  # B: invite thinking explicitly, keep the think block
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
    for rid in ('x1', 'x2', 'x3', 'x4'):
        m, a = apply(r1, rid); print(a, '|', m[0]['content'], '|', m[1])
    r2 = [dict(role='user', content='Je li Delta proizvela Jake32?'), dict(role='assistant', content='Ne.', reasoning_content='...')]
    print(apply(r2, 'y1'))
    print(bare_ok('Koliko je 2+2? Odgovori samo konačnim brojem.', '<think>2+2=4</think>4'), bare_ok('Koliko je 2+2? Odgovori samo konačnim brojem.', '4'))

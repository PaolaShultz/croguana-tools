"""Shared document cleaning and quality heuristics for Croatian sources."""
import re
from collections import Counter

# Paragraph-level boilerplate removed before judging a document.
JUNK_LINE = re.compile(
    r'cookie|kolačić|kolačiće|prijavite se|registrirajte se|sva prava pridržana|all rights reserved|javascript|'
    r'klikni(te)? ovdje|pretplatite se|newsletter|politika privatnosti|uvjeti korištenja|dodaj u košaricu|'
    r'podijeli(te)? na|share on|facebook|twitter|instagram|whatsapp|pročitajte (još|i)|povezane vijesti|'
    r'komentari \(\d+|ostavite komentar|odgovori ↓|^\s*tagovi:|^\s*oznake:|�|[\w.+-]+@[\w.-]+\.\w+|https?://|www\.',
    re.I)
CYRILLIC = re.compile(r'[а-яА-ЯђћџљњЂЋЏЉЊ]')
# Standard Serbian (mostly ekavian) or Serbian-specific vocabulary unlikely in edited Croatian.
SERBIAN = re.compile(
    r'\b(?:takođe|uopšte|hiljad\w*|vreme|uvek|deca|dece|decom|lep|lepa|lepo|lepi|lepe|lepu|lepše|mleko|reka|reke|sledeć\w*|izveštaj\w*|'
    r'preduzeć\w*|opštin\w*|obaveštenj\w*|bezbedn\w*|pozorišt\w*|fudbal\w*|hleb\w*|tačno|tačk\w*|uslov\w*|istorij\w*|'
    r'hemij\w*|nedelj\w*|celokup\w*|cela|celu|gde|ovde|negde|uspeh\w*|'
    r'mesec\w*|vek[a]?\b|saradnj\w*|univerzitet\w*|vazduh\w*|kafa|kafu|kafe|šargarep\w*|'
    r'paradajz\w*|pasulj\w*|uspešn\w*|izvini|ćerk\w*|dešava\w*)\b', re.I)
# Croatian-specific vocabulary and spellings.
CROATIAN = re.compile(
    r'\b(?:također|tisuć\w*|vrijeme|uvijek|djeca|djece|lijep\w*|mlijeko|rijeka|rijeke|sljedeć\w*|izvješć\w*|'
    r'poduzeć\w*|općin\w*|obavijest\w*|sigurnost\w*|kazališt\w*|nogomet\w*|kruh\w*|točno|točk\w*|uvjet\w*|povijest\w*|'
    r'kemij\w*|tjedan\w*|cjelokup\w*|svijet\w*|cijel\w*|gdje|ovdje|negdje|uspjeh\w*|'
    r'mjesec\w*|stoljeć\w*|vrlo|provod\w*|suradnj\w*|sveučilišt\w*|zrak\w*|kava|kavu|kave|mrkv\w*|rajčic\w*|grah\w*|'
    r'uspješn\w*|oprosti|kćer\w*|događa\w*|glazb\w*|obitelj\w*|tvrtk\w*|zrakoplov\w*|kolodvor\w*|liječnik\w*)\b', re.I)
# Pre-1960s Croatian 'ie' orthography (rieč, viek, liepo) as an archaic-text signal.
ARCHAIC = re.compile(r'\b(?:\w*rie[čk]\w*|\w*viek\w*|liep\w*|piesn?\w*|tiel\w*|dielo\w*|svie[tć]\w*|vrieme\w*|mlie\w*)\b', re.I)
STOP = set('i u je na da se za su od s a koji koja koje što to kao ili ne ali iz o po sa bi biti će smo ste sam li te nije'
           ' kako kad kada jer već još samo može mogu sve ovo taj ta to tako onda bio bila bilo bili'.split())
WORD = re.compile(r'\w+', re.U)


def clean_text(text):
    """Drop boilerplate lines, collapse whitespace, remove exact repeated lines."""
    out, seen = [], set()
    text = re.sub(r'__[A-Z]+__', '', text)
    for line in text.split('\n'):
        s = ' '.join(line.split())
        if not s or JUNK_LINE.search(s):
            continue
        k = s.casefold()
        if k in seen:
            continue
        seen.add(k)
        out.append(s)
    return '\n'.join(out)


def features(text):
    words = WORD.findall(text)
    n = len(words)
    lines = [l for l in text.split('\n') if l]
    chars = len(text)
    f = dict(words=n, lines=len(lines), chars=chars)
    if not n or not chars:
        return f
    f['alpha'] = sum(c.isalpha() for c in text) / chars
    f['digit'] = sum(c.isdigit() for c in text) / chars
    f['upper'] = sum(c.isupper() for c in text) / max(1, sum(c.isalpha() for c in text))
    f['mean_word'] = sum(len(w) for w in words) / n
    low = [w.casefold() for w in words]
    f['stop'] = sum(w in STOP for w in low) / n
    f['end_punct'] = sum(len(l.split()) for l in lines if l.rstrip()[-1:] in '.!?:"”»)…') / max(1, sum(len(l.split()) for l in lines))
    f['short_lines'] = sum(len(l.split()) < 5 for l in lines) / len(lines)
    f['bullets'] = sum(l.lstrip()[:1] in '-•*–·' or bool(re.match(r'\d+[.)]\s', l)) for l in lines) / len(lines)
    tri = Counter(zip(low, low[1:], low[2:]))
    f['top3gram'] = (tri.most_common(1)[0][1] * 3 / n) if tri else 0.0
    f['dup3gram'] = (sum(v for v in tri.values() if v > 1) / max(1, len(low) - 2)) if tri else 0.0
    f['serbian'] = len(SERBIAN.findall(text))
    f['croatian'] = len(CROATIAN.findall(text))
    f['archaic'] = len(ARCHAIC.findall(text))
    f['excl'] = 100 * text.count('!') / n
    return f


def reject_reason(f, *, min_words=80, max_words=20000, list_ok=False):
    """Return a rejection reason or None. Thresholds follow Gopher/FineWeb-style rules, tuned on samples."""
    if f['words'] < min_words:
        return 'too short'
    if f['words'] > max_words:
        return 'too long'
    if f['alpha'] < 0.72 or f['digit'] > 0.08:
        return 'non-prose characters'
    if f['upper'] > 0.12:
        return 'capitalisation noise'
    if not 3.6 <= f['mean_word'] <= 8.5:
        return 'word length outlier'
    if f['stop'] < 0.12:
        return 'few function words'
    if f['top3gram'] > 0.12 or f['dup3gram'] > 0.25:
        return 'repetition'
    if not list_ok and (f['end_punct'] < 0.7 or f['short_lines'] > 0.5):
        return 'fragmented lines'
    if list_ok and (f['end_punct'] < 0.5 or f['short_lines'] > 0.7):
        return 'fragmented lines'
    if f['excl'] > 2.0:
        return 'exclamation noise'
    if f['serbian'] >= 2 and f['serbian'] > f['croatian'] * 0.5:
        return 'serbian markers'
    if f['archaic'] >= 6 and f['archaic'] > f['words'] * 0.004:
        return 'archaic orthography'
    return None

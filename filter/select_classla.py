"""Stage 3: choose CLASSLA candidates by quality score within per-genre word budgets and domain caps.

Reads work/classla-scored.jsonl, writes work/classla-selected.jsonl and work/classla-selection.json.
Within each genre, documents are taken in descending quality score above the genre's floor until the
word budget is met. A domain may supply at most DOMAIN_SHARE of a genre's budget.
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
# genre: (minimum quality score, word budget). Floors were set after reading samples across score bands (see REVIEW.md).
POLICY = {
    'Information/Explanation': (0.20, 90_000_000),
    'Instruction': (0.10, 25_000_000),
    'Opinion/Argumentation': (0.30, 20_000_000),
    'Forum': (0.10, 10_000_000),
    'Prose/Lyrical': (0.20, 6_000_000),
    'News': (0.10, 5_000_000),
}
DOMAIN_SHARE = 0.015
# Machine-translated content farms and document-dump mirrors found in the domain audit (REVIEW.md).
MT_FAMILIES = {'decorexpro.com', 'techinfus.com', 'desigusxpro.com', 'expertexpro.com', 'htgetrid.com', 'tomathouse.com',
               'tesear.com', 'objasnjeno.com', 'washerhouse.com', 'allreadable.com', 'zhufeng-chem.com', 'special-vehicle.com',
               'wiki34.com', 'abcdef.wiki', 'th-cam.com', 'pdfslide.tips', 'slidetodoc.com', 'infobloganje.com', 'iovite.com',
               'actacroatica.com'}  # last: generated surname-statistics pages
DIACRITIC = re.compile('[čćšžđČĆŠŽĐ]')
MIN_DIACRITICS_PER_100_WORDS = 7.0


def mt_domain(domain):
    """Foreign sites serving auto-translated Croatian (hr.example.com, iwarm-hr.example.com) and listed farms."""
    labels = domain.split('.')
    if '.'.join(labels[-2:]) in MT_FAMILIES:
        return True
    if labels[-1] == 'hr':
        return False
    return any(l == 'hr' or l.startswith('hr-') or l.endswith('-hr') for l in labels[:-2])


def exclusion(d):
    if mt_domain(d['domain']):
        return 'machine-translation domain'
    if 100 * len(DIACRITIC.findall(d['text'])) / max(1, d['words']) < MIN_DIACRITICS_PER_100_WORDS:
        return 'missing diacritics'
    return None


def main():
    by_genre = defaultdict(list)
    with open(HERE / 'work/classla-scored.jsonl') as f:
        for line in f:
            d = json.loads(line)
            by_genre[d['genre']].append((d['q'], d['id'], line))
    stats = {}
    with open(HERE / 'work/classla-selected.jsonl', 'w') as out:
        for genre, rows in by_genre.items():
            floor, budget = POLICY[genre]
            rows.sort(key=lambda r: (-r[0], r[1]))
            words, domains, c, low = 0, Counter(), Counter(), None
            for q, ident, line in rows:
                if q < floor:
                    c['below floor'] += 1
                    continue
                if words >= budget:
                    c['budget'] += 1
                    continue
                d = json.loads(line)
                why = exclusion(d)
                if why:
                    c[why] += 1
                    continue
                if domains[d['domain']] + d['words'] > budget * DOMAIN_SHARE:
                    c['domain cap'] += 1
                    continue
                domains[d['domain']] += d['words']
                words += d['words']
                c['selected'] += 1
                low = q
                out.write(line)
            c['selected words'] = words
            c['candidates'] = len(rows)
            c['lowest selected score'] = low
            stats[genre] = dict(c, floor=floor, budget=budget, top_domains=domains.most_common(10))
            print(genre, {k: v for k, v in c.items()})
    (HERE / 'work/classla-selection.json').write_text(json.dumps(stats, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()

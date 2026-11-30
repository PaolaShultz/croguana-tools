"""Deterministic synthetic Croatian-like JSONL corpus for speed benchmarks (no real data in this repo).
python3 tools/bench_corpus.py N > bench.jsonl   (N documents, default 20000)"""
import json, random, sys
WORDS = ("i u je se na za da su od s a ali ili što kako to ne li koji koja koje kao ima biti bio bila nije sam smo "
         "grad more škola učitelj djeca knjiga posao vrijeme godina dan noć kuća obitelj voda zemlja put ljudi rad "
         "hrvatski jezik riječ rečenica tekst primjer pitanje odgovor broj račun zadatak sveučilište knjižnica "
         "čovjek žena muškarac život svijet dio način mjesto stvar ruka glava oko srce zrak sunce kiša snijeg "
         "govoriti čitati pisati učiti raditi živjeti misliti znati vidjeti doći otići ostati početi završiti").split()
r = random.Random(20261130)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
for i in range(n):
    paras = []
    for _ in range(r.randint(2, 12)):
        sents = []
        for _ in range(r.randint(2, 8)):
            w = [r.choice(WORDS) for _ in range(r.randint(5, 22))]
            sents.append(" ".join(w).capitalize() + r.choice(".....?!"))
        paras.append(" ".join(sents))
    if i % 17 == 0:
        paras.append("Kontakt | Prijava | Košarica | Naslovnica")
    print(json.dumps({"text": "\n".join(paras)}, ensure_ascii=False))

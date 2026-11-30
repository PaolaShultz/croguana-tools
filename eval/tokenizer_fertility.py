"""Tokens per word on held-out Croatian/English text: our 24,576 BPE vs reference model tokenizers.
Texts: FLORES passages via Belebele (neutral, nobody's in-domain dev) and our own held-out *test* splits
(decoded losslessly from the v8.4 eval streams; in-domain for our tokenizer, so read with that caveat)."""
import json, numpy as np, os
from tokenizers import Tokenizer
from transformers import AutoTokenizer
V84 = "<TINYLMS>/current/prepared/minimind-hr-en-base-v8.4"
ours = Tokenizer.from_file(f"{V84}/tokenizer.json")
special = {ours.token_to_id(t) for t in ["<|pad|>","<|bos|>","<|end|>","<|system|>","<|user|>","<|assistant|>"]}

def flores(lang):
    seen, out = set(), []
    for line in open(f"belebele-{lang}.jsonl"):
        p = json.loads(line)["flores_passage"]
        if p not in seen: seen.add(p); out.append(p)
    return "\n".join(out)

def decoded(stream, max_tokens=400_000):
    ids = np.fromfile(f"{V84}/eval/{stream}-test.u16", dtype=np.uint16)[:max_tokens].tolist()
    docs, cur = [], []
    for i in ids:
        if i in special:
            if cur: docs.append(cur); cur = []
        else: cur.append(i)
    if cur: docs.append(cur[:-50])   # drop a possibly cut tail
    return "\n".join(ours.decode(d) for d in docs)

TEXTS = {
 "FLORES hr (Belebele)": flores("hrv_Latn"),
 "FLORES en (Belebele)": flores("eng_Latn"),
 "CLASSLA-web hr (test)": decoded("new-hr-classla-web"),
 "Wikisource hr (test)": decoded("new-hr-wikisource"),
 "ParlaMint hr (test)": decoded("v2-new-hr-parlamint"),
 "Riznica news hr (test)": decoded("v2-new-hr-riznica-news"),
 "Cosmopedia en (test)": decoded("new-en-cosmopedia"),
}
TOKS = {"ours (24,576)": None}
for name in ["gemma3","qwen2.5","qwen3","smollm2","eurollm","yugogpt"]:
    TOKS[name] = AutoTokenizer.from_pretrained(f"tok/{name}")
def count(tk, text):
    if tk is None: return len(ours.encode(text, add_special_tokens=False).ids)
    return len(tk(text, add_special_tokens=False)["input_ids"])
res = {"texts": {k: {"chars": len(v), "words": len(v.split())} for k, v in TEXTS.items()}, "vocab": {}, "tokens": {}}
for tn, tk in TOKS.items():
    res["vocab"][tn] = ours.get_vocab_size() if tk is None else len(tk)
    res["tokens"][tn] = {k: count(tk, v) for k, v in TEXTS.items()}
    print(tn, res["vocab"][tn], {k: round(n / res["texts"][k]["words"], 3) for k, n in res["tokens"][tn].items()}, flush=True)
json.dump(res, open("results.json", "w"), indent=1)

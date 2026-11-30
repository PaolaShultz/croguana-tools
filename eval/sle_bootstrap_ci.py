"""Paired bootstrap CIs on SLE-hr (7 MC tasks) from BalkanBench per_example.json; chance and majority baselines."""
import json, os, numpy as np
R = "<TINYLMS>/current/analysis/balkan-bench-20261124/runs"
TASKS = ["arc_easy","arc_challenge","boolq","hellaswag","openbookqa","piqa","winogrande"]
MODELS = {
 "ours v8.3 SFT": "full-sle-minimind-sft-v83", "ours v8.3 base": "full-sle-minimind-base-v83",
 "ours v8.3 DPO1": "full-sle-minimind-dpo-v83",
 "Gemma 3 1B-it": "full-sle-gemma-3-1b-it-bos", "Qwen2.5-1.5B-it": "full-sle-qwen2-5-1-5b-it",
 "SmolLM2-135M-it": "full-sle-smollm2-135m-it", "Qwen3-0.6B": "full-sle-qwen3-0-6b",
 "Gemma 3 270M": "full-sle-gemma-3-270m-bos", "Qwen2.5-0.5B-it": "full-sle-qwen2-5-0-5b-it",
 "SmolLM2-360M-it": "full-sle-smollm2-360m-it", "Gemma 3 270M-it": "full-sle-gemma-3-270m-it-bos",
}
def load(d, t):
    sub = os.path.join(R, d, "sle-hr"); sub = os.path.join(sub, os.listdir(sub)[0], t, "per_example.json")
    return {e["example_id"]: e for e in json.load(open(sub))}
data = {m: {t: load(d, t) for t in TASKS} for m, d in MODELS.items()}
ids = {t: sorted(set.intersection(*[set(data[m][t]) for m in MODELS])) for t in TASKS}
C = {m: {t: np.array([data[m][t][i]["correct"] for i in ids[t]], float) for t in TASKS} for m in MODELS}
# gold for binary tasks: prediction if correct else the other option (prediction in {0,1})
base = {}
for t in ["boolq","piqa","winogrande"]:
    e = data["Gemma 3 1B-it"][t]
    gold = np.array([e[i]["prediction"] if e[i]["correct"] else 1 - e[i]["prediction"] for i in ids[t]])
    base[t] = max(gold.mean(), 1 - gold.mean()) * 100
rng = np.random.default_rng(0); B = 10000
idx = {t: rng.integers(0, len(ids[t]), (B, len(ids[t]))) for t in TASKS}
def boot_mean(m):  # mean7 over bootstrap replicates
    return np.mean([C[m][t][idx[t]].mean(1) for t in TASKS], 0) * 100
out = {"n_items": {t: len(ids[t]) for t in TASKS}, "majority_baseline": base, "models": {}, "paired_vs_ours": {}}
ref = boot_mean("ours v8.3 SFT")
for m in MODELS:
    bm = boot_mean(m); point = np.mean([C[m][t].mean() for t in TASKS]) * 100
    out["models"][m] = {"mean7": point, "ci95": list(np.percentile(bm, [2.5, 97.5])),
                        "per_task": {t: C[m][t].mean() * 100 for t in TASKS}}
    if m != "ours v8.3 SFT":
        d = ref - bm
        out["paired_vs_ours"][m] = {"diff": float(np.mean([C["ours v8.3 SFT"][t].mean() - C[m][t].mean() for t in TASKS]) * 100),
                                    "ci95": list(np.percentile(d, [2.5, 97.5])), "p_ours_not_better": float((d <= 0).mean())}
json.dump(out, open("results.json", "w"), indent=1)
print("items", out["n_items"]); print("majority", {k: round(v, 1) for k, v in base.items()})
for m, v in out["models"].items():
    p = out["paired_vs_ours"].get(m)
    print(f"{m:18s} {v['mean7']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]" +
          (f"   ours-minus {p['diff']:+.2f} [{p['ci95'][0]:+.2f}, {p['ci95'][1]:+.2f}] p={p['p_ours_not_better']:.4f}" if p else ""))

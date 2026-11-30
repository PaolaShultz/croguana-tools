# croguana-tools

Tool code behind [CroGuana](https://huggingface.co/spaces/croguana/croguana): Croatian language models and open
Croatian datasets built on two home GPUs. Data and models live on Hugging Face
([huggingface.co/croguana](https://huggingface.co/croguana)); this repository holds only code.

| folder | what it is |
|---|---|
| `judge-rs-fast/` | Rust port of the corpus text filter (cleaning, rule filters, Serbian/archaic markers, diacritics). Output byte-identical to the Python filter on 61k test documents incl. adversarial Unicode; ~120x faster per core (FineWeb-2 hr: ~13k docs/s on one thread). Reads JSONL on stdin or parquet directly. See `NOTES.md`. |
| `filter/` | The Python reference filter (`heuristics.py`, `select_classla.py`) and the corpus stage `candidates.py`, which calls the Rust judge when it is built and falls back to Python otherwise. |
| `generators/` | `racun-hr` (addition/subtraction from facts to column method) and `zadaci-hr` (word problems, percentages, state tracking, logic, equations, long-note lookup): Python generators with every answer computed and asserted, plus the pattern-concentration audit. Datasets: [racun-hr](https://huggingface.co/datasets/croguana/racun-hr), [zadaci-hr](https://huggingface.co/datasets/croguana/zadaci-hr). |
| `lora/` | LoRA for MiniMind-style models: several named adapters, per-adapter and per-layer (also negative) strengths, merge to plain weights, parent check; CPU self-test. |
| `eval/` | Paired bootstrap confidence intervals for BalkanBench SLE results; tokenizer fertility (tokens per word) comparison. |
| `tools/` | `check_leaks.sh` (pre-commit guard of this repository), `bench_corpus.py` (synthetic benchmark text; CI benchmarks AVX2 vs SSE2 on one x86 CPU and the scalar fallback on ARM, results in the run summary). |

**Paths.** The code comes from a local research workspace. Machine-specific paths are replaced by placeholders
(`<TINYLMS>`, `<DATA>`, `<HOME>`); set them for your machine. The Rust judge and the generators run standalone
(`cargo build --release`; `python gen.py --no-screen`); the decontamination screen in the generators needs our local
evaluation files.

**Build the Rust judge**
```
cd judge-rs-fast && cargo build --release        # target-cpu=native is set in .cargo/config.toml
./target/release/judge-rs-fast [--list-ok] [--threads N] < texts.jsonl > decisions.jsonl
./target/release/judge-rs-fast --parquet file.parquet > decisions.jsonl   # parquet reading is on by default
```

**Author:** Tomislav Kraljević Shome. Built by one person with no other human contributors, using AI coding
assistants (Claude Code, Codex). The filter heuristics, generators and tests are original; the model code builds on
[MiniMind](https://github.com/jingyaogong/minimind) (Apache-2.0). Licence: MIT.

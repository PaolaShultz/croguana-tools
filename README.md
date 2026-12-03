# croguana-tools

Tool code behind [CroGuana](https://huggingface.co/spaces/croguana/croguana): Croatian language models and open
Croatian datasets built on two home GPUs. Data and models live on Hugging Face
([huggingface.co/croguana](https://huggingface.co/croguana)); this repository holds only code. The models are Croatian, but the code, comments and skills are in English on purpose: we hope
they are useful to other projects and languages too.

| folder | what it is |
|---|---|
| `judge-rs-fast/` | Rust port of the corpus text filter (cleaning, rule filters, Serbian/archaic markers, diacritics). Output byte-identical to the Python filter on 61k test documents incl. adversarial Unicode; ~120x faster per core (FineWeb-2 hr: ~13k docs/s on one thread). Reads JSONL on stdin or parquet directly. See `NOTES.md`. |
| `filter/` | The Python reference filter (`heuristics.py`, `select_classla.py`) and the corpus stage `candidates.py`, which calls the Rust judge when it is built and falls back to Python otherwise. |
| `generators/` | `racun-hr` (addition/subtraction from facts to column method) and `zadaci-hr` (word problems, percentages, state tracking, logic, equations, long-note lookup): Python generators with every answer computed and asserted, plus the pattern-concentration audit. Datasets: [racun-hr-v2](https://huggingface.co/datasets/croguana/racun-hr-v2), [zadaci-hr-v2](https://huggingface.co/datasets/croguana/zadaci-hr-v2) (v1 is historical, see the note below). |
| `screen-rs/` | Decontamination screen in Rust: per-document 5-gram containment of evaluation items in training documents (catches partial and PDF-mangled copies that exact n-gram windows miss). Byte-identical to our Python reference on the full v8.5 corpus, ~53x faster (8 s vs 7 min); TOML config (`screen.example.toml`); word split and lowercasing from tables generated out of Python 3.11 so results match exactly. |
| `lora/` | LoRA for MiniMind-style models: several named adapters, per-adapter and per-layer (also negative) strengths, merge to plain weights, parent check; CPU self-test. |
| `eval/` | Paired bootstrap confidence intervals for BalkanBench SLE results; tokenizer fertility (tokens per word) comparison. |
| `skills/` | Two agent skills (Claude Code format). `test-audit`: an agent skill (Claude Code format) for auditing evaluation tests before trusting their numbers: can the score move, can a shortcut pass it, does it follow content or a cue, are labels mapped right end to end, has training seen the test or its wording, is one rule both selecting training data and judging, do scorers pass self-tests that can fail, and who outside the test touches the same data. Every audit ends in the strongest claim the evidence supports. Built from failures we actually hit. `cross-check`: compares evaluation results with each other and with what is plausible (tests that need the same skill pointing different ways, an easier test losing to a harder one, a score that only matches the majority-class or chance floor, a small model far above its size class, a change with no matching cause in the data, averages lifted by tasks at the floor) and reports contradictions in plain words first. Made for people who are not ML engineers and cannot spot these themselves. |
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


## Install the skills (Claude Code)

The two agent skills in `skills/` (`test-audit`, `cross-check`) are packaged as the plugin `eval-audit-skills`; this
repository is its marketplace:

```
/plugin marketplace add PaolaShultz/croguana-tools
/plugin install eval-audit-skills@croguana-tools
```

From a shell: `claude plugin marketplace add PaolaShultz/croguana-tools` and
`claude plugin install eval-audit-skills@croguana-tools`. Other agents that read `SKILL.md` files can use the folders
in `skills/` directly (e.g. `npx skills add PaolaShultz/croguana-tools`).

## Known flaw in the v1 generators (1 Dec 2026)
`generators/racun-hr/gen.py` (column, expr) and `generators/zadaci-hr/gen.py` (logika, postotci, stanje, wordprob4, zapisi)
emit about 30,500 rows whose prompt asks for **only the final answer** ("Odgovori samo konačnim brojem.", "Odgovori jednim
brojem.", ...) while the answer opens with a thinking block. A model trained on them learns that "only the number" means
"think first" and ignores the instruction: in our 0.12B model the probability that a bare-answer reply starts with `<think>`
rose from 11% to 61% over two pretraining passes. Use `generators/think_policy.py` on the generator output
(**a thinking block only when the prompt invites it**, v2.1: easy tasks answer plainly, hard ones get an explicit invitation to think; `generators/build_v2_think.py` shows how the v2 datasets were
made). The v1 datasets stay published as historical (our v8.4 model was trained on them); use v2.

# screen-rs: the 5-gram containment decontamination screen in Rust (1 Dec 2026)

A Rust port of the v8.5 pre-pack decontamination screen (`prepared/minimind-hr-en-base-v8.5/pack_v85.py screen`,
built on the item loading and `grams()` of `analysis/external-review-20261201/neardup.py`). Plan:
`../SCREEN-RS-PLAN.md`. With the default configuration it gives the same result as Python: on the full v8.5 docs
its output is **byte-identical** to the main session's `screen.json`, in **8.1 s instead of 7 min 11 s** (6 threads).

## Usage

```bash
# 1. export the items once (exec of the neardup.py head, as pack_v85.py screen() does)
PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 python tools/export_items.py ITEMS_DIR
# 2. build and screen
nice -n 19 cargo build --release -j 4
nice -n 19 ./target/release/screen-rs --items ITEMS_DIR/items.jsonl --threshold 0.5 --threads 6 \
    --skip-prefix full-en- --skip-prefix mid-en- ../../../prepared/minimind-hr-en-base-v8.5/docs/*.jsonl.gz > screen.json
```

The JSON goes to stdout and the progress log to stderr (`--quiet` turns the log off). Python's
`items 40276 judged 39700 distinct item 5-grams 2306700` line shows up the same way.

Other modes: `--print-config` (the effective configuration as TOML), `--dump-item-grams` (`id<TAB>G` for each judged
item), `--tokenize < {"text"} JSONL` (words and shingle hashes for each line; used in testing),
`--round-check` (round(c/g, 3) parity; used in testing).

## Configuration (`--config FILE`, `screen.example.toml`)

Every key is optional. A missing key keeps the built-in default, and **the defaults reproduce the Python
reference**. Unknown keys and wrong types are errors. Command-line flags override the file.
`--print-config` prints the effective configuration (the file plus flags) as a loadable TOML file.
`screen.example.toml` is that output for the defaults, plus commented override examples.

| key | default | flag | meaning |
| --- | --- | --- | --- |
| `items` | `["items.jsonl"]` | `--items F` (repeatable, replaces) | item JSONL files `{"id","text"}`; ids must be unique across all files; paths are relative to the current directory |
| `threshold` | `0.5` | `--threshold X` | flag when hits / G >= X |
| `report` | `0.0` (off) | `--report X` | also write `"report": {stream: {doc: [[item, c], ...]}}` for every item >= X, plus `report_threshold` and `n_report` |
| `n` | `5` | `--n N` | shingle size in words |
| `min_grams` | `8` | `--min-grams N` | items with fewer distinct shingles are not judged |
| `lowercase` | `true` | `--no-lowercase` / `--lowercase` | Python `str.lower()` before splitting into words |
| `word_pattern` | `'\w+'` | `--word-pattern RE` | `\w+` = the exact Python `re.U` `\w+` (generated tables, see below); any other value is compiled with the Rust `regex` crate (Rust semantics) |
| `skip_prefixes` | `["full-en-", "mid-en-"]` | `--skip-prefix P` (repeatable, replaces), `--no-skip` | skip streams whose name starts with one of these |
| `threads` | `4` | `--threads N` | worker threads (0 = all cores) |
| `readers` | `2` | `--readers N` | number of files decompressed at once |
| `output` | `"best"` | `--output best\|all` | `best`: `[item, c]` per document; `all`: `[[item, c], ...]` for every item >= threshold, highest first |
| `[stream_threshold]` | empty | `--stream-threshold STREAM=X` (repeatable, adds) | per-stream threshold overrides |

The stream name is the file name without `.jsonl.gz`. Streams are processed in sorted file-name order, as in Python.
The document text follows `pack_v85.py`: `d['text']`, or, when that is missing, empty or null,
`' '.join(m['content'] or '' for m in d['messages'])`. This rule is fixed, not configurable.

## Design

- **Items and index:** the items are read from `items.jsonl`. Each item's distinct shingles go into an
  `FxHashMap<u64, (start, len)>` that points into a flat postings `Vec<u32>`. That is 2,306,700 keys today, built in
  1.2 s, with about 370 MB peak RSS for the whole run.
- **Words (exact Python parity):** Python's `re` `\w` is `str.isalnum() or '_'` in Unicode 14 (Python 3.11.11). Rust's
  `regex` `\w` and `str::to_lowercase` are different. They differ on combining marks (a decomposed `č` = `c` + U+030C
  is one word in Rust and two in Python), on superscripts, fractions and roman numerals, on connector punctuation
  other than `_`, and on the Unicode version. So `tools/gen_tables.py` generates `src/tables.rs` **from Python itself**:
  - every `\w` code point (734 ranges);
  - every `str.lower()` mapping, including full mappings such as `İ` → `i̇`, which Python then splits into the words `i` and `stanbul`;
  - the cased and case-ignorable properties that CPython's final-sigma rule uses (`Σ` → `ς` or `σ`). These are probed through `str.lower()` and applied with CPython's `handle_capital_sigma` logic.

  The tokenizer lowercases and splits in one pass, with an ASCII fast path. It writes the words into one buffer
  separated by single spaces, so each 5-gram is one contiguous slice. Hashing that slice with `xxh3_64` gives exactly
  `xxhash.xxh3_64_intdigest(' '.join(w[i:i+5]))`.
- **Documents:** `flate2` (zlib-rs backend) streams the gzip files. Each document is parsed by `serde_json` into
  borrowed strings. Reader threads (`readers`) send batches of 2048 lines through a bounded channel, and `rayon`
  screens a batch in parallel. Each thread has its own scratch space: a word buffer, a per-document `FxHashSet`
  for distinct shingles, per-item hit counters, and a list of touched items. Only shingles that are in the index are
  deduplicated, which gives the same counts as Python's full set. The containment is `hits as f64 / G as f64`,
  compared with `>=` exactly as Python does.
- **Output:** Python's `json.dumps(indent=1, ensure_ascii=False)` layout. Containment is written as Python's
  `round(c, 3)`: Rust `{:.3}` (exact decimal, half-even), printed in shortest-repr form. This matched all 4,504,500
  values c/g with g <= 3000. A repeated document id within a stream follows Python dict semantics: the later flagged
  document replaces the value and the first position is kept.
- **Errors instead of silent differences:** in each of these cases Python would crash, and screen-rs exits with
  status 2: an empty line, a document with neither text nor messages, a non-string content, a flagged document
  without a string or integer id.

## Equivalence (`run_equivalence.sh OUT_DIR`; last run: `test/run_equivalence.log`, outputs in `test/equiv/`)

The Python side is the real code. `tools/export_items.py` and `tools/ref_screen.py` `exec` the neardup.py head the
same way `pack_v85.py screen()` does, and `ref_screen.py` runs the `screen()` loop body verbatim. `tools/compare.py`
checks four things:

1. the set of flagged (stream, doc_id) pairs is equal;
2. for each pair, the Python item appears in Rust's output with the same rounded containment;
3. when given Python's all-items file, every (stream, doc, item, containment) row is equal;
4. `n` is equal.

| check | result |
| --- | --- |
| item shingle counts (Python `G`) | identical for all 39,700 judged items (of 40,276) |
| tokenizer fuzz: 20,000 random texts (Croatian letters in both cases, the dž/lj/nj digraph letters, digits, `_`, punctuation, English words, combining marks, superscripts and roman numerals, connector punctuation, Greek sigma contexts, `İ`/`ı`, `ß`/`ẞ`, ligatures, soft hyphen/ZWJ, emoji, random code points) + 3,707 texts that put **every** non-surrogate code point inside and next to words and next to `Σ` | words and 5-gram hashes identical for all 23,707 texts (8.1 M words, 8.0 M grams). A naive Rust `regex` `\w` differs on 23,707 of 23,707 |
| `round(c/g, 3)` for all 0 <= c <= g <= 3000 | 4,504,500 values identical |
| **(a) subset**: first 20k docs of classla-web and fineweb2, 5k finepdfs, 3k riznica-news, all of mid-hr-exams and mid-hr-chat-hy4, and 2k of mid-en-mc (skipped) | threshold 0.5 (the defaults): 3 pairs, **byte-identical**. Threshold 0.1: 991 pairs equal; all-items **2,644 rows identical**; 597 documents have more than one item over the threshold. `--threads 1` and `--threads 6` give identical output. `--report 0.3` equals Python's items >= 0.3 |
| **(b) full v8.5 docs** vs `prepared/minimind-hr-en-base-v8.5/screen.json` (main-session Python run) | **byte-identical**: 6 pairs (classla-web 1, finepdfs 1, fineweb2 2, mid-hr-exams 2), same items and containments; also equivalent with `--output all` (no document there has two items >= 0.5) |
| **(c) planted fuzz**: 4,000 docs of pseudo-words with 6,131 planted item runs (1,453 exactly at 0.5, 2,340 in [0.49, 0.51]), 1,067 chat docs (text missing, "" or null; content null), 195 integer ids, 137 duplicate ids, uppercased and repeated runs, varied separators | threshold 0.5: 3,089 pairs equal, all-items 9,417 rows identical, 4,678 planted containments exact. Threshold 0.1: 3,828 pairs, 77,534 rows identical, 6,129 planted exact |
| config | `--print-config` round-trips; `screen.example.toml` == the defaults; a config file gives the same output as the same CLI flags; a per-stream override changes only that stream; unknown keys are rejected |

## Speed (12-core machine shared with GPU training, everything at nice 19)

| run | wall |
| --- | --- |
| Python `pack_v85.py screen`, full v8.5 docs (3.44 GB of Croatian JSONL text, 1.75 M documents) | **431 s** (13:11:16 → 13:18:27; process start to `screen.json` mtime, including about 10 s of item loading) |
| screen-rs `--threads 6` (2 readers) | **8.1–8.4 s** (46 s user), 370 MB RSS: about **53×** |
| screen-rs `--threads 1 --readers 1` | 23.2 s (33 s user, with gzip on the reader thread): about 19× |
| subset (a), 0.5 | Python 50.2 s, Rust 2.0 s |

Decompression is now a large part of the time. Both 8 s runs are dominated by the two largest gzip files.

## Known differences from Python

- **Which item is shown when several items pass the threshold for one document.** Python writes
  `flagged[stream][id] = [k, c]` in a loop over the `Counter`, so the **last** item over the threshold in the
  Counter's insertion order wins. That order comes from the iteration order of the document's Python `set` of
  integer hashes, which is an implementation detail. screen-rs `--output best` (the default) shows the
  **highest-containment** item instead (ties: first in items.jsonl order), and `--output all` lists all of them. The
  flagged (stream, doc) set, `n`, and the containment of each listed item are the same. On the full v8.5 docs no
  document has two items over 0.5, so the output is byte-identical. On the subset at 0.1, the best item equals
  Python's last item in 429 of 991 pairs, and Python's item is always in the `all` list with the same value.
- `--output all`, `report`, per-stream thresholds and non-default `n`, `min_grams`, `lowercase` and `word_pattern`
  are additions. A custom `word_pattern` uses Rust `regex` semantics, not Python's.
- Float document ids (Python would print `str(float)`) and duplicate JSON keys inside one document (Python keeps the
  last one; serde rejects the document) are errors in screen-rs. Neither occurs in the v8.5 docs.
- The tables match Python 3.11.11 / Unicode 14.0. If the Python reference moves to a newer Python, regenerate
  `src/tables.rs` with `tools/gen_tables.py` and rerun `run_equivalence.sh`.

## Files

- `src/main.rs`: CLI, index, pipeline, output
- `src/tok.rs`: tokenizer, shingles, rounding
- `src/config.rs`: configuration
- `src/tables.rs`: generated
- `screen.example.toml`
- `run_equivalence.sh`
- `tools/`:
  - `export_items.py`: the items exporter
  - `gen_tables.py`
  - `ref_screen.py`: the Python reference
  - `compare.py`
  - `make_tok_fuzz.py`
  - `make_planted.py`
  - `check_planted.py`
  - `round_ref.py`
- `test/`:
  - `run_equivalence.log`
  - `equiv/`: all equivalence outputs
  - `full/`: the first full run
  - `python-screen-timing.txt`

Publication on the GitHub whitelist (`publish/github/export_tools.sh`) has not been done; that is the plan's next step,
with the leak check.

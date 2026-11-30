# judge-rs-fast: optimised Rust port of the curated-corpus text judge (30 Nov 2026)

Same job and contract as `../judge-rs/` (left untouched as the baseline): the text part of curated-v2
`candidates.judge` (Cyrillic check, `heuristics.clean_text`, the features `reject_reason` reads, `reject_reason` with
100–60,000 words, the ≥7 diacritics per 100 words rule). stdin JSONL `{"text": ...}` → stdout one line per non-blank
input line, `{"r": reason}` or `{"w": words, "t": cleaned}`, **byte-identical to the Python reference** (`ref_judge.py`
calls the real `candidates.judge`). The MT-domain rule (URL) and fastText stay in Python. Python sources were not
edited.

## Results (single thread unless stated; nice 19; load 10–12 from v8.4 training and an evaluation chain)

| sample | docs | input | Python `candidates.judge` | judge-rs (baseline) | **judge-rs-fast** | vs Python | vs judge-rs |
|---|---:|---:|---:|---:|---:|---:|---:|
| FineWeb-2 30k | 30,000 | 194.2 MB | 277–295 s (~105 docs/s, 0.68 MB/s) | 22.1 s (1,357 docs/s, 8.8 MB/s) | **2.27–2.38 s: 12,600–13,200 docs/s, 82–86 MB/s** | ~120x | ~9.5x |
| FinePDFs `--list-ok` 7k | 7,000 | 248.5 MB | 159–162 s (44 docs/s, 1.5 MB/s) | 12.0 s (583 docs/s, 20.7 MB/s) | **1.39 s: 5,040 docs/s, 179 MB/s** | ~115x | ~8.6x |

Times are the minimum CPU seconds (user+sys) over 3 interleaved runs (`bench.py`, wall time within 2% of CPU time);
Python times are the single reference runs of the equivalence suite (same load). MB/s counts the JSONL input bytes.

Multi-thread: the load stayed at 10–12 on 12 hardware threads (both GPUs at 100%) the whole session, above the
agreed limit of 8, so **the 4-thread benchmark was skipped**. The 2-thread runs of the equivalence suite (allowed for
tests) were timed: FineWeb-2 30k **1.43 s wall (21,000 docs/s, 136 MB/s, 1.59x)**, FinePDFs 7k **0.96 s wall
(258 MB/s, 1.44x)**, on a machine whose other cores were busy. Threads share nothing but the input block; output order
is preserved.

`--parquet` (reads the `text` column itself, zstd/snappy): 10,000 FineWeb-2 docs in 0.75 s, the same as the JSONL
mode on the same docs, and it removes the Python feeder (pyarrow `to_pylist` + `json.dumps` alone measured
66 µs/doc = 88 MB/s on FineWeb-2, i.e. as slow as one judge thread, so with N threads the feeder would be the
bottleneck).

Per stage on 5,000 FineWeb-2 docs (rdtsc profiler, Gticks): initial hand-written version 4.3–5.1, final 1.25–1.5
(intern 27%, markers 17%, junk scan 14%, trigram 9%, stats 8%, output 7%, collapse 6%, parse 5%, dedup 4%).


## What changed vs judge-rs

judge-rs used the `regex` crate on patterns generated from Python, `serde_json::Value`, `HashMap<char, String>`
casefolding, `HashSet<String>` dedup, a SipHash `HashMap<(&str, &str, &str)>` for trigrams and three regex calls per
word. judge-rs-fast has no regex engine and no per-document allocation in the hot path:

| stage | judge-rs | judge-rs-fast |
|---|---|---|
| JSON in | `serde_json::Value` per line | hand parser for the object, `memchr2` over `"`/`\`, decodes into a reused buffer; `simdutf8` validation per 1 MB chunk |
| Cyrillic | regex | `memchr2(0xD0, 0xD1)` + 128-bit set (every member has one of those lead bytes, asserted in `gen_tables.py`) |
| `__[A-Z]+__` | regex | `memmem("__")`, exact re-scan semantics (greedy, restart at p+1) |
| split + collapse | `split('\n')`, char splitter, `join` | one AVX2 pass builds a whitespace bitmap (non-ASCII spaces only via their 4 possible lead bytes, decoded); a lone `' '`/`'\n'` between non-spaces is already final, so text between "bad" runs is copied in bulk and each bad run becomes one `' '` or `'\n'` |
| JUNK_LINE | one big regex per line | all lines at once: ASCII-lowered copy (SWAR), 4-byte windows hashed into a 64 Kbit bitmap of rare 4-byte anchors (chosen from real text by `gen_anchors.py`), full-pattern verification at hits; `komentari (` + `\d` and `^\s*tagovi:` handled as pattern kinds; e-mail rule hand-coded around `memchr('@')` |
| dedup | `casefold()` into `HashSet<String>` | lines without casefold-changing non-ASCII chars hash the ASCII-lowered copy in place; others casefold into an arena; foldhash + `hashbrown::HashTable` |
| features pass | per-char loop, `Vec<&str>` words | AVX2 64-byte masks (letters/digits/upper/word/space/newline/`!`/continuation), non-ASCII chars decoded only at lead bytes, word starts/ends from bit transitions, popcounts; one pass yields every count plus words, lines, end punctuation, diacritics |
| words → ids | `casefold` per word into `String`, `HashSet` | one open-addressing table keyed by the casefold in registers: words ≤ 16 bytes are two masked u64 loads, ASCII-lowered by SWAR (non-ASCII words without casefold-changing chars too); longer/other words casefold into a buffer |
| stop words | `HashSet<&str>` | 512-slot table over the same (u64, len) key, once per distinct word |
| trigrams | SipHash map of string triples | ids < 65,536 packed into one u64, open addressing with Fibonacci hashing, max and duplicate mass tracked incrementally |
| SERBIAN/CROATIAN/ARCHAIC | 3 regex calls per word | once per distinct word: one pass mapping chars to re.I class symbols, trie walk for exact/prefix literals, rolling 8-symbol window for the `\w*…\w*` literals |
| JSON out | `serde_json::to_string` | AVX2 scan for `"`, `\`, control bytes; `json.dumps(ensure_ascii=False)` escapes |
| I/O, threads | line by line, 1 thread | 32 MB blocks, `--threads N` work-stealing over 1 MB sub-chunks, outputs written in input order; mimalloc; `--parquet` reads the `text` column itself |
| build | thin LTO | fat LTO, `codegen-units=1`, `panic=abort`, `target-cpu=native` (`.cargo/config.toml`), optional PGO (`pgo.sh`) |

### Why it is still exact

All Unicode facts come from the pipeline's own Python 3.11 (Unicode 14.0) through `gen_tables.py`, which now asserts
every assumption the scanners make, scanning all 1,112,064 code points with Python's `str` methods and `re`:
`re` `\s` == `str.isspace` == `str.split()` separators; no whitespace char is `\w`; non-ASCII whitespace lead bytes are
exactly `C2 E1 E2 E3`; `[\w.+-]` under `re.I` is `\w ∪ {.+-}`; `\w`/`\d` do not change under `re.I`; the ASCII byte
table equals the code-point table; the `re.I` class of every literal character in JUNK_LINE and the marker patterns is
pairwise disjoint, ASCII literals pick up only `İ ı ſ K` (U+212A) and non-ASCII literals only their own upper/lower
pair; Cyrillic and diacritic sets have the lead bytes the byte scanners use. The JUNK_LINE and marker regexes are
parsed into literal alternatives by the generator (anything else fails), so the Rust side never hand-copies a pattern.

Two semantic shortcuts are proved rather than assumed:
- **Casefold-keyed words.** Words are interned by `casefold` (what trigrams and STOP need). Marker matches depend on
  the raw word under `re.I`, which can differ between two words with the same casefold only through a char whose
  casefold is not one char of the same `re.I` class (ß→ss, İ→i̇, …). Those chars carry an `UNSAFE` bit (computed from
  the generated tables); words containing one get their markers per occurrence, all other words once per casefold.
- **Dedup without casefolding.** A line whose non-ASCII chars do not change under casefold has `casefold == ASCII
  lowercase`, i.e. exactly the lowered copy the junk scan already wrote; other lines (and documents containing
  `İ ı ſ K`, where the junk copy replaces those chars) are casefolded fully.

Ratio rules keep Python's integer-to-float divisions and comparisons (as in judge-rs). Inputs outside the contract
(lone surrogates, invalid UTF-8, null texts) abort with a message; Python would also fail on them.

## Optimisations and their measured effect

Stage profile = `cargo build --features prof` (per-thread `rdtsc` laps per stage), on the first 5,000 documents of
the FineWeb-2 sample, single thread, nice 19, while v8.4 training and an evaluation chain kept the load at 10–12 on
12 hardware threads. Units are billions of TSC ticks (about 3.9 GHz nominal; they include waiting on a busy SMT
sibling), and repeated runs varied by 10–20%, so only large steps are meaningful. Every kept step was checked
byte-identical before going on.

| # | change | effect (stage Gticks on 5k docs unless stated) | kept |
|---|---|---|---|
| 0 | judge-rs → first hand-written version (no regex, Aho-Corasick for JUNK, foldhash/hashbrown, raw-word + casefold tables) | fw2-30k 23.7 s → 8.3 s wall (both under load) | yes |
| 1 | per-document re-sizing of hash tables (a table grown by one 60k-word PDF made every later probe a cache miss) | trigram 0.69–0.98 → 0.37 | yes |
| 2 | 16-byte register keys for words, packed `contains` check | intern 1.2 → 0.85; markers 0.75 → 0.55 | yes |
| 3 | one table keyed by casefold (UNSAFE-bit proof for markers), ASCII words lowered in registers | intern 0.85 → 0.50–0.65 | yes |
| 4 | AVX2 64-byte masks for collapse and for the features pass | collapse 0.43 → 0.10; stats 0.53 → 0.13 | yes |
| 5 | own open-addressing trigram table instead of hashbrown entry API | trigram 0.33 → 0.15 | yes |
| 6 | own open-addressing word table (full hash in slot) | intern 0.70 → 0.60 | yes |
| 7 | markers in one pass (no symbol Vec), dense symbol table, contains test only at possible last symbols | markers 0.48 → 0.33 | yes |
| 8 | branch-free masked key loads (16 bytes padding after the text), casefold-char bitmap from the features pass, non-ASCII words without casefold changes kept in registers | intern 0.57 → 0.53 (within noise) | yes |
| 9 | dedup hashes the junk scan's lowered copy in place; AVX2 JSON escaping | dedup 0.18 → 0.07; output 0.20 → 0.10–0.15 | yes |
| 10 | Aho-Corasick: forced DFA vs automatic kind vs Teddy (`packed`) on the full patterns vs Teddy on rare 4-byte anchors | no change (junk 0.22–0.27 in all) | replaced by 11 |
| 11 | 4-byte anchors hashed into a 64 Kbit bitmap + verification (no Aho-Corasick dependency) | same speed as Teddy (the scan costs ~1.5 core cycles/byte either way) | yes (simpler, no dependency) |
| 12 | 2-byte anchor pairs for a SIMD pair filter | 41x more anchor hits (521k vs 12.8k), slower | dropped |
| 13 | stop words in a 512-slot table instead of binary search | intern share 29.5% → 27% | yes |
| 14 | cross-document cache of marker bits (direct-mapped 32k or 2k entries) | markers 0.26 → 0.41–0.52 (32k) / 0.37 (2k): cache misses cost more than recomputing | dropped |
| 15 | word table slot holds the key itself (one cache line per probe) | no measurable change | yes (neutral) |
| 16 | mimalloc vs system allocator | fw2-30k 2.38 vs 2.80 s CPU (−15%); FinePDFs 1.39 vs 1.44 s | yes |
| 17 | `target-cpu=native` (AVX2) vs portable build | 2.38 vs 5.60 s with the first scalar fallback; after adding an SSE2 fallback 2.27 vs 2.31 s | both kept (native default, SSE2 fallback) |
| 18 | PGO (`pgo.sh`, trained on FineWeb-2 000 docs 40,001–46,000 and FinePDFs 000_00000, disjoint from the test samples) | fw2-30k 2.365 vs 2.381 s, FinePDFs 1.595 vs 1.392 s: no gain | optional script, not the default |

Not done / not available: `perf` is blocked (`kernel.perf_event_paranoid=4`; lowering it with sudo was refused by the
session's permission classifier, so the user would have to run `sudo sysctl kernel.perf_event_paranoid=1` for a
sampling profile); BOLT (`llvm-bolt` is not in the rustup LLVM tools); nightly `std::simd` (unneeded: stable
`std::arch` AVX2/SSE2 intrinsics cover the hot loops); vectorscan/hyperscan (not installed; the junk scan is 14% of the
time, a dependency on a system library was not worth it); simd-json/sonic-rs (the input object has one string member;
the hand parser is 5% of the time).


## Equivalence

`./run_equivalence.sh SCRATCH` (final run 30 Nov 13:10, exit 0, "ALL IDENTICAL"): builds, regenerates every sample,
runs the real Python `candidates.judge` (`ref_judge.py`, Python 3.11.11) and compares the Rust output byte for byte in
three modes: JSONL single thread, JSONL `--threads 2`, and the PGO binary; the real-data samples also through
`--parquet`. The SSE2 (non-native) build was checked identical on all five samples as well.

| sample | docs | built from | sha256 of Python = every Rust mode |
|---|---:|---|---|
| FineWeb-2 30k | 30,000 | files 001–003, docs 50,001–60,000 each | `60d51f0d240e5febcad2dd9b0ff8e1cfdf9446c5f6dcb123957f64b46ccdc1cb` |
| FinePDFs `--list-ok` 7k | 7,000 | 000_00001 docs 1,001–5,000 + 000_00003 docs 2,001–5,000 | `232b15bffdd966265b1887af8489cdaa6caa1893d4df6c349e1704827c40fd0c` |
| fuzz (judge-rs) | 4,000 | `make_fuzz.py` on FineWeb-2 000 docs 10,001–14,000 | `0dfe44b51febab39cbbf087b5402760587f96e214d7d57e2b26cd29e8789d153` |
| fuzz2 (new) | 8,000 | `make_fuzz2.py 8000` (seed 202611302) on FineWeb-2 000 docs 20,001–23,000 | `c5d5a750513d957c6cbcc417014887b38f8a91ee618c9f5ff8c66b53fece56b0` |
| fuzz2b (new) | 12,000 | `make_fuzz2.py 12000 7` on FineWeb-2 000 docs 30,001–33,000 | `f92c4771f41e84caedb80ecc56a9b4a6ebd65951c220495b0ba9273894268ffb` |

The first three hashes equal judge-rs's report, so all three implementations agree. `make_fuzz2.py` targets the new
scanners: every whitespace kind Python splits on (and look-alikes it does not: U+200B, U+FEFF, U+180E, NUL), `\r\n`,
U+2028/2029, empty and whitespace-only lines, multi-byte chars and words at every 64-byte block offset, words of
14–18/31–33/63–65 bytes (16-byte key edge), one very long line, thousands of tiny lines, every junk literal in random
case with İ ı ſ K-sign and Č/č forms, `komentari (` + digits of other scripts and No-digits (², ½), `tagovi:` behind
NBSP/ideographic space, 18 e-mail edge cases, notes `__X__`, duplicate lines in other case / ß↔ss / i→İ / k→K-sign /
s→ſ, every marker literal (exact, prefix + suffix, contains) in mixed case with Turkish/Kelvin/long-s variants and ß
inside (UNSAFE path) and marker counts around the serbian/archaic cut-offs, control chars and quotes for output
escaping, `ensure_ascii=True` lines (`\uXXXX`, surrogate pairs) and objects with extra keys. fuzz2 outcomes: 2,626
kept, every rejection reason present (fragmented 1,508, capitalisation 1,312, empty 774, too short 710, word length
594, serbian 232, cyrillic 51, few function words 46, non-prose 43, archaic 38, repetition 34, exclamation 22,
missing diacritics 10).


## Run it

```bash
cd judge-rs-fast
nice -n 19 cargo build --release -j 2              # target-cpu=native via .cargo/config.toml
./target/release/judge-rs-fast [--list-ok] [--threads N] [--config judge.toml] < texts.jsonl > decisions.jsonl
./target/release/judge-rs-fast --print-config > judge.toml   # full default config with comments
./target/release/judge-rs-fast --parquet FILE.parquet [...] [--skip N --limit N] [--list-ok] [--threads N]
#   same output as: make_sample.py FILE LIMIT SKIP | judge-rs-fast   (all rows by default)
./pgo.sh SCRATCH train.jsonl [train-pdf.jsonl]     # optional PGO build -> target-pgo/release/judge-rs-fast
./run_equivalence.sh SCRATCH                       # builds, regenerates all samples, compares sha256 (exit 1 on mismatch)
```

## Config file (no recompiling)

`--config FILE.toml` switches parts of the engine on or off and overrides thresholds, character sets and word lists at
run time (added 30 Nov 2026; `src/config.rs`). `--print-config` prints the full default file with comments; the same
text is in `judge.example.toml`. Every key is optional, a missing key keeps the default, and the defaults reproduce the
Python reference byte for byte. Unknown keys, wrong types or impossible values stop the run with exit code 2 and a line
number. Command-line flags (`--list-ok`, `--min-words`, `--max-words`) override the file.

| section | keys |
|---|---|
| `[clean]` | `strip_placeholders` (`__WORD__`), `junk_lines` (master switch), `junk_email`, the full boilerplate phrase lists `junk_contains` (31 built-in: cookie, prijavite se, facebook, …), `junk_line_start` (`tagovi:`, `oznake:`), `junk_before_number` (`komentari (` + digit), `junk_ignore` (drop phrases without rewriting a list), `dedup_lines` |
| `[markers]` | the full word lists `serbian` (56), `croatian` (55), `archaic` (12) and `ignore`; patterns `word` (exact), `word*` (prefix), `*part*` (contains, ≤ 8 chars), whole words, case-insensitive |
| `[rules]` | one `true/false` per rejection reason: `cyrillic`, `length`, `non_prose`, `capitalisation`, `word_length`, `function_words`, `repetition`, `fragmented_lines`, `exclamation`, `serbian_markers`, `archaic`, `diacritics` (`empty` is always on; with `length = false` the 65,535-word cap still applies) |
| `[limits]` | every threshold: `min_words`, `max_words`, `min_alpha`, `max_digit`, `max_upper`, `min/max_mean_word`, `min_stop`, `max_top3gram`, `max_dup3gram`, `min_end_punct`, `max_short_lines` (+ `_list` variants and `list_ok`), `max_excl_per_100_words`, `serbian_min`, `serbian_vs_croatian`, `archaic_min`, `archaic_per_word`, `min_diacritics_per_100_words` |
| `[chars]` | `cyrillic_chars` + `cyrillic_ignore`, `diacritic_chars` + `diacritic_ignore` (any chars in U+0080–U+07FF, so e.g. Greek can be added to the reject set), `end_punct`, `stop_words` + `stop_words_add` + `stop_words_ignore` (casefolded, at most 16 bytes each) |

Setting a list replaces it: to add one entry, copy the list from `--print-config` and append to it; to remove one,
use the `ignore` key. New letters (e.g. `y`, `ü`) are fine: their case class is the letter plus its simple
upper/lower form, up to 63 distinct letters across all marker lists.

```toml
# example: keep list-like PDF text, accept Slovenian (no đ/ć), drop one Serbian marker
[rules]
serbian_markers = false
[limits]
list_ok = true
min_words = 50
[chars]
diacritic_ignore = "ćĆđĐ"
[markers]
ignore = ["fudbal*"]
```

The default lists come from `gen/junk.txt` and `gen/markers.txt` (compiled from the `heuristics.py` regexes by
`gen_tables.py`), so only the defaults are guaranteed Python-identical; edited lists follow the same matching rules.
Checked: with no config and with `--print-config` output as config, output is sha256-identical to the previous binary
(itself identical to Python) on all five equivalence samples (61k docs), at the same speed; each switch was tested on
FineWeb-2 30k and hand-made documents.

`--min-words/--max-words` exist for `classla.py` (max must stay < 65,536: trigram ids are packed in 16 bits).
Rerun `gen_tables.py` (pipeline Python) whenever the env's Python, `heuristics.py` or the diacritics pattern change,
and `gen_anchors.py SAMPLE.jsonl` after `gen_tables.py` changes the junk literals (anchors only affect speed; a
missing or stale anchor falls back to the pattern's last 4 bytes). The binary is built for this CPU (AVX2); a build
without `target-cpu=native` uses an SSE2 path (x86-64) or scalar code elsewhere.

Integration into `candidates.py` (not done, as for judge-rs): apply the domain rule in Python, stream texts through one
long-lived process (or let it read the parquet file with `--parquet` and zip its decisions with the Python side's
`id`/`url` columns row by row), keep fastText and output writing, and accept only if `*-candidates.jsonl`,
`*-counts.json` and the rejects sample are sha256-identical to a Python run on a few parquet files.

## Files

- `src/main.rs` the port; `Cargo.toml`, `.cargo/config.toml` (native CPU, 2 build jobs).
- `gen_tables.py` → `gen/flags.bin`, `casefold.tsv`, `classes.tsv`, `junk.txt`, `markers.txt`, `cyrillic.txt`,
  `diacritic.txt`, `stop.txt`; `gen_anchors.py` → `gen/junk_anchors.txt`.
- `ref_judge.py`, `make_sample.py`, `make_fuzz.py` (from judge-rs), `make_fuzz2.py` (new scanner-targeted fuzzer), `bench.py`,
  `run_equivalence.sh`, `pgo.sh`.
- `target*/` build output, rebuildable.

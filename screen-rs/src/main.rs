//! screen-rs: the 5-gram containment decontamination screen (pack_v85.py screen / neardup.py) in Rust.
//! See README.md. Usage:
//!   screen-rs [--config F] [--items F]... [--threshold X] [--report X] [--threads N] [--skip-prefix P]...
//!             [--no-skip] [--n N] [--min-grams N] [--no-lowercase] [--word-pattern RE] [--output best|all]
//!             [--stream-threshold STREAM=X]... [--readers N] [--quiet] docs/*.jsonl.gz > screen.json
//!   screen-rs --print-config [flags]            effective configuration as TOML
//!   screen-rs --dump-item-grams [flags]          id <TAB> distinct shingles, judged items (Python's G)
//!   screen-rs --tokenize [flags] < texts.jsonl   per line {"w": words, "h": [hash strings]} (test mode)

mod config;
mod tables;
mod tok;

use config::Config;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Deserialize;
use std::borrow::Cow;
use std::cell::RefCell;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::sync_channel;
use tok::Tok;

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("screen-rs: {msg}");
    std::process::exit(2)
}

// ------------------------------------------------------------------ items and index
struct Index {
    ids: Vec<String>,
    grams: Vec<u32>,                  // distinct shingles per item (0 = not judged)
    map: FxHashMap<u64, (u32, u32)>, // shingle hash -> postings range
    post: Vec<u32>,
    n_items: usize,
}

#[derive(Deserialize)]
struct ItemRow {
    id: String,
    text: String,
}

fn build_index(cfg: &Config, tok: &Tok) -> Index {
    let mut ids = Vec::new();
    let mut texts = Vec::new();
    let mut seen = FxHashSet::default();
    for p in &cfg.items {
        let f = std::fs::File::open(p).unwrap_or_else(|e| die(format!("{p}: {e}")));
        for (ln, l) in BufReader::new(f).lines().enumerate() {
            let l = l.unwrap_or_else(|e| die(format!("{p}: {e}")));
            if l.trim().is_empty() {
                continue;
            }
            let r: ItemRow = serde_json::from_str(&l).unwrap_or_else(|e| die(format!("{p}:{}: {e}", ln + 1)));
            if !seen.insert(r.id.clone()) {
                die(format!("{p}:{}: duplicate item id {}", ln + 1, r.id));
            }
            ids.push(r.id);
            texts.push(r.text);
        }
    }
    let n = cfg.n;
    let sets: Vec<Vec<u64>> = texts
        .par_iter()
        .map(|t| {
            let (mut buf, mut spans) = (String::new(), Vec::new());
            tok.words(t, &mut buf, &mut spans);
            let mut s = FxHashSet::default();
            tok::for_each_gram(&buf, &spans, n, |h| {
                s.insert(h);
            });
            s.into_iter().collect()
        })
        .collect();
    let mut grams = vec![0u32; ids.len()];
    let mut lists: FxHashMap<u64, Vec<u32>> = FxHashMap::default();
    for (i, s) in sets.iter().enumerate() {
        if s.len() >= cfg.min_grams {
            grams[i] = s.len() as u32;
            for &h in s {
                lists.entry(h).or_default().push(i as u32);
            }
        }
    }
    let mut map = FxHashMap::with_capacity_and_hasher(lists.len(), Default::default());
    let mut post = Vec::new();
    for (h, mut v) in lists {
        v.sort_unstable();
        map.insert(h, (post.len() as u32, v.len() as u32));
        post.extend(v);
    }
    let n_items = ids.len();
    Index { ids, grams, map, post, n_items }
}

// ------------------------------------------------------------------ documents
#[derive(Deserialize)]
struct Msg<'a> {
    #[serde(borrow, default)]
    content: Option<Cow<'a, str>>,
}

#[derive(Deserialize)]
struct Doc<'a> {
    #[serde(default)]
    id: Option<serde_json::Value>,
    #[serde(borrow, default)]
    text: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    messages: Option<Vec<Msg<'a>>>,
}

struct Scratch {
    buf: String,
    spans: Vec<(u32, u32)>,
    seen: FxHashSet<u64>,
    counts: Vec<u32>,
    touched: Vec<u32>,
    joined: String,
}

thread_local! {
    static SCRATCH: RefCell<Option<Scratch>> = const { RefCell::new(None) };
}

type Hits = Vec<(u32, f64)>; // (item, containment), highest first, then item order

struct DocOut {
    id: String,
    flagged: Hits,
    report: Hits,
}

fn id_key(v: &Option<serde_json::Value>) -> Result<String, String> {
    match v {
        Some(serde_json::Value::String(s)) => Ok(s.clone()),
        Some(serde_json::Value::Number(x)) if x.is_i64() || x.is_u64() => Ok(x.to_string()),
        other => Err(format!("document id must be a string or integer, got {other:?}")),
    }
}

/// One document: Python `t = d.get('text') or ' '.join((m.get('content') or '') for m in d['messages'])`, then
/// per item the number of the document's distinct shingles in the item, flagged when c / G >= threshold.
fn screen_doc(line: &str, ix: &Index, tok: &Tok, n: usize, thr: f64, rep: f64) -> Result<Option<DocOut>, String> {
    let d: Doc = serde_json::from_str(line).map_err(|e| e.to_string())?;
    SCRATCH.with(|cell| {
        let mut g = cell.borrow_mut();
        let s = g.get_or_insert_with(|| Scratch {
            buf: String::new(),
            spans: Vec::new(),
            seen: FxHashSet::default(),
            counts: vec![0; ix.n_items],
            touched: Vec::new(),
            joined: String::new(),
        });
        let mut joined = std::mem::take(&mut s.joined);
        let text: &str = match &d.text {
            Some(t) if !t.is_empty() => t,
            _ => {
                let msgs = d.messages.as_ref().ok_or("document has no text and no messages (Python KeyError)")?;
                joined.clear();
                for (i, m) in msgs.iter().enumerate() {
                    if i > 0 {
                        joined.push(' ');
                    }
                    if let Some(c) = &m.content {
                        joined.push_str(c);
                    }
                }
                &joined
            }
        };
        let Scratch { buf, spans, seen, counts, touched, .. } = s;
        tok.words(text, buf, spans);
        seen.clear();
        tok::for_each_gram(buf, spans, n, |h| {
            if let Some(&(a, len)) = ix.map.get(&h) {
                if seen.insert(h) {
                    for &it in &ix.post[a as usize..(a + len) as usize] {
                        let c = &mut counts[it as usize];
                        if *c == 0 {
                            touched.push(it);
                        }
                        *c += 1;
                    }
                }
            }
        });
        let mut flagged = Vec::new();
        let mut report = Vec::new();
        for &it in touched.iter() {
            let c = std::mem::take(&mut counts[it as usize]);
            let f = c as f64 / ix.grams[it as usize] as f64;
            if f >= thr {
                flagged.push((it, f));
            }
            if rep > 0.0 && f >= rep {
                report.push((it, f));
            }
        }
        touched.clear();
        s.joined = joined;
        if flagged.is_empty() && report.is_empty() {
            return Ok(None);
        }
        let ord = |a: &(u32, f64), b: &(u32, f64)| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0));
        flagged.sort_by(ord);
        report.sort_by(ord);
        Ok(Some(DocOut { id: id_key(&d.id)?, flagged, report }))
    })
}

// ------------------------------------------------------------------ output (Python json.dumps(indent=1, ensure_ascii=False))
/// insertion-ordered map with Python dict overwrite semantics (a repeated key keeps its first position)
#[derive(Default)]
struct OMap<V> {
    keys: Vec<String>,
    vals: Vec<V>,
    pos: FxHashMap<String, usize>,
}

impl<V> OMap<V> {
    fn set(&mut self, k: String, v: V) {
        if let Some(&i) = self.pos.get(&k) {
            self.vals[i] = v;
        } else {
            self.pos.insert(k.clone(), self.keys.len());
            self.keys.push(k);
            self.vals.push(v);
        }
    }
    fn len(&self) -> usize {
        self.keys.len()
    }
}

fn js(s: &str) -> String {
    serde_json::to_string(s).unwrap()
}

fn pair(out: &mut String, ind: &str, item: &str, c: f64) {
    *out += &format!("[\n{ind} {},\n{ind} {}\n{ind}]", js(item), tok::py_float(tok::round3(c)));
}

fn write_streams(out: &mut String, name: &str, m: &[(String, OMap<Hits>)], ix: &Index, all: bool, last: bool) {
    *out += &format!(" {}: ", js(name));
    let m: Vec<_> = m.iter().filter(|(_, d)| d.len() > 0).collect();
    if m.is_empty() {
        *out += "{}";
    } else {
        *out += "{\n";
        for (si, (stream, docs)) in m.iter().enumerate() {
            *out += &format!("  {}: {{\n", js(stream));
            for (di, (id, hits)) in docs.keys.iter().zip(&docs.vals).enumerate() {
                *out += &format!("   {}: ", js(id));
                if all {
                    *out += "[\n";
                    for (hi, &(it, c)) in hits.iter().enumerate() {
                        *out += "    ";
                        pair(out, "    ", &ix.ids[it as usize], c);
                        *out += if hi + 1 < hits.len() { ",\n" } else { "\n" };
                    }
                    *out += "   ]";
                } else {
                    let (it, c) = hits[0];
                    pair(out, "   ", &ix.ids[it as usize], c);
                }
                *out += if di + 1 < docs.len() { ",\n" } else { "\n" };
            }
            *out += "  }";
            *out += if si + 1 < m.len() { ",\n" } else { "\n" };
        }
        *out += " }";
    }
    *out += if last { "\n" } else { ",\n" };
}

// ------------------------------------------------------------------ CLI
struct Cli {
    cfg: Config,
    files: Vec<String>,
    print_config: bool,
    dump_grams: bool,
    tokenize: bool,
    quiet: bool,
}

fn parse_cli() -> Cli {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // the config file first, then flags override it
    let mut cfg = Config::default();
    if let Some(i) = args.iter().position(|a| a == "--config") {
        let p = args.get(i + 1).unwrap_or_else(|| die("--config needs a file"));
        cfg = Config::load(p).unwrap_or_else(|e| die(e));
    }
    let (mut items, mut skips, mut files) = (Vec::new(), Vec::new(), Vec::new());
    let (mut print_config, mut dump_grams, mut tokenize, mut quiet, mut no_skip) = (false, false, false, false, false);
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        let mut val = |name: &str| it.next().unwrap_or_else(|| die(format!("{name} needs a value")));
        let num = |name: &str, v: String| -> f64 { v.parse().unwrap_or_else(|_| die(format!("{name}: not a number: {v}"))) };
        let int = |name: &str, v: String| -> usize { v.parse().unwrap_or_else(|_| die(format!("{name}: not an integer: {v}"))) };
        match a.as_str() {
            "--config" => {
                val("--config");
            }
            "--items" => items.push(val("--items")),
            "--threshold" => cfg.threshold = num("--threshold", val("--threshold")),
            "--report" => cfg.report = num("--report", val("--report")),
            "--threads" => cfg.threads = int("--threads", val("--threads")),
            "--readers" => cfg.readers = int("--readers", val("--readers")),
            "--skip-prefix" => skips.push(val("--skip-prefix")),
            "--no-skip" => no_skip = true,
            "--n" => cfg.n = int("--n", val("--n")),
            "--min-grams" => cfg.min_grams = int("--min-grams", val("--min-grams")),
            "--no-lowercase" => cfg.lowercase = false,
            "--lowercase" => cfg.lowercase = true,
            "--word-pattern" => cfg.word_pattern = val("--word-pattern"),
            "--output" => cfg.output = val("--output"),
            "--stream-threshold" => {
                let v = val("--stream-threshold");
                let (s, x) = v.split_once('=').unwrap_or_else(|| die("--stream-threshold STREAM=X"));
                cfg.stream_threshold.insert(s.to_string(), num("--stream-threshold", x.to_string()));
            }
            "--print-config" => print_config = true,
            "--dump-item-grams" => dump_grams = true,
            "--tokenize" => tokenize = true,
            "--quiet" => quiet = true,
            "-h" | "--help" => {
                eprintln!("{}", include_str!("main.rs").lines().take_while(|l| l.starts_with("//!")).map(|l| &l[3..]).collect::<Vec<_>>().join("\n"));
                std::process::exit(0)
            }
            s if s.starts_with("--") => die(format!("unknown flag {s}")),
            _ => files.push(a),
        }
    }
    if !items.is_empty() {
        cfg.items = items;
    }
    if no_skip {
        cfg.skip_prefixes.clear();
    }
    if !skips.is_empty() {
        cfg.skip_prefixes = skips;
    }
    cfg.validate().unwrap_or_else(|e| die(e));
    Cli { cfg, files, print_config, dump_grams, tokenize, quiet }
}

fn stream_name(p: &str) -> String {
    let f = Path::new(p).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    f.strip_suffix(".jsonl.gz").or(f.strip_suffix(".jsonl")).unwrap_or(&f).to_string()
}

const BATCH: usize = 2048;

fn main() {
    // test mode: compare round3/py_float with Python's repr(round(c / g, 3)) lines "c g repr" (tools/round_ref.py)
    if std::env::args().nth(1).as_deref() == Some("--round-check") {
        let (mut n, mut bad) = (0, 0);
        for l in std::io::stdin().lock().lines() {
            let l = l.unwrap();
            let v: Vec<&str> = l.split(' ').collect();
            let (c, g): (u32, u32) = (v[0].parse().unwrap(), v[1].parse().unwrap());
            let r = tok::py_float(tok::round3(c as f64 / g as f64));
            n += 1;
            if r != v[2] {
                bad += 1;
                if bad <= 5 {
                    eprintln!("round {c}/{g}: rust {r} python {}", v[2]);
                }
            }
        }
        println!("round-check {n} values, {bad} differ");
        std::process::exit((bad > 0) as i32);
    }
    let cli = parse_cli();
    let cfg = &cli.cfg;
    if cli.print_config {
        print!("{}", cfg.to_toml());
        return;
    }
    rayon::ThreadPoolBuilder::new().num_threads(cfg.threads).build_global().unwrap();
    let tok = Tok::new(cfg.lowercase, &cfg.word_pattern).unwrap_or_else(|e| die(e));
    if cli.tokenize {
        let stdin = std::io::stdin();
        let mut o = std::io::BufWriter::new(std::io::stdout().lock());
        let (mut buf, mut spans) = (String::new(), Vec::new());
        for l in stdin.lock().lines() {
            let l = l.unwrap();
            let r: serde_json::Value = serde_json::from_str(&l).unwrap_or_else(|e| die(e));
            tok.words(r["text"].as_str().unwrap_or_else(|| die("--tokenize: {\"text\": str} per line")), &mut buf, &mut spans);
            let w: Vec<&str> = spans.iter().map(|&(a, b)| &buf[a as usize..b as usize]).collect();
            let mut h = Vec::new();
            tok::for_each_gram(&buf, &spans, cfg.n, |x| h.push(x.to_string()));
            writeln!(o, "{}", serde_json::json!({"w": w, "h": h})).unwrap();
        }
        return;
    }
    let t0 = std::time::Instant::now();
    let ix = build_index(cfg, &tok);
    let judged = ix.grams.iter().filter(|&&g| g > 0).count();
    if !cli.quiet {
        eprintln!("items {} judged {} distinct item {}-grams {} ({:.1} s)", ix.n_items, judged, cfg.n, ix.map.len(), t0.elapsed().as_secs_f64());
    }
    if cli.dump_grams {
        let mut o = std::io::BufWriter::new(std::io::stdout().lock());
        for (id, &g) in ix.ids.iter().zip(&ix.grams) {
            if g > 0 {
                writeln!(o, "{id}\t{g}").unwrap();
            }
        }
        return;
    }
    // streams in sorted file-name order (Python: sorted(DOCS.glob('*.jsonl.gz'))), skipped prefixes dropped
    let mut files: Vec<(String, String)> = cli.files.iter().map(|p| (stream_name(p), p.clone())).collect();
    files.sort_by(|a, b| Path::new(&a.1).file_name().cmp(&Path::new(&b.1).file_name()));
    files.retain(|(s, _)| !cfg.skip_prefixes.iter().any(|p| s.starts_with(p.as_str())));
    if files.is_empty() {
        die("no document files (after skip_prefixes)");
    }
    // readers: decompress files concurrently; batches (file, seq, lines, last) through one bounded channel
    let next = AtomicUsize::new(0);
    let (tx, rx) = sync_channel::<(usize, usize, Vec<String>, bool)>(cfg.readers.max(1) * 2);
    let mut results: Vec<Vec<Option<Vec<Option<DocOut>>>>> = files.iter().map(|_| Vec::new()).collect();
    let mut done = vec![false; files.len()];
    let mut docs_seen = vec![0usize; files.len()];
    std::thread::scope(|sc| {
        for _ in 0..cfg.readers.max(1) {
            let tx = tx.clone();
            let (next, files) = (&next, &files);
            sc.spawn(move || loop {
                let fi = next.fetch_add(1, Ordering::SeqCst);
                if fi >= files.len() {
                    break;
                }
                let p = &files[fi].1;
                let f = std::fs::File::open(p).unwrap_or_else(|e| die(format!("{p}: {e}")));
                let rd: Box<dyn std::io::Read> =
                    if p.ends_with(".gz") { Box::new(flate2::read::MultiGzDecoder::new(f)) } else { Box::new(f) };
                let mut rd = BufReader::with_capacity(1 << 20, rd);
                let (mut seq, mut batch) = (0, Vec::with_capacity(BATCH));
                loop {
                    let mut l = String::new();
                    let k = rd.read_line(&mut l).unwrap_or_else(|e| die(format!("{p}: {e}")));
                    if k == 0 {
                        break;
                    }
                    batch.push(l);
                    if batch.len() == BATCH {
                        tx.send((fi, seq, std::mem::replace(&mut batch, Vec::with_capacity(BATCH)), false)).unwrap();
                        seq += 1;
                    }
                }
                tx.send((fi, seq, batch, true)).unwrap();
            });
        }
        drop(tx);
        let mut last_seq = vec![usize::MAX; files.len()];
        for (fi, seq, lines, last) in rx {
            let stream = &files[fi].0;
            let thr = cfg.threshold_for(stream);
            let out: Vec<Option<DocOut>> = lines
                .par_iter()
                .map(|l| {
                    if l.trim().is_empty() {
                        die(format!("{}: empty line (Python json.loads would fail)", files[fi].1));
                    }
                    screen_doc(l, &ix, &tok, cfg.n, thr, cfg.report).unwrap_or_else(|e| die(format!("{}: {e}", files[fi].1)))
                })
                .collect();
            docs_seen[fi] += lines.len();
            let r = &mut results[fi];
            if r.len() <= seq {
                r.resize_with(seq + 1, || None);
            }
            r[seq] = Some(out);
            if last {
                last_seq[fi] = seq;
            }
            if last_seq[fi] != usize::MAX && r.len() == last_seq[fi] + 1 && r.iter().all(|x| x.is_some()) {
                done[fi] = true;
                if !cli.quiet {
                    let nf = r.iter().flatten().flatten().flatten().filter(|d| !d.flagged.is_empty()).count();
                    eprintln!("{} docs {} flagged {} ({:.1} s)", stream, docs_seen[fi], nf, t0.elapsed().as_secs_f64());
                }
            }
        }
    });
    assert!(done.iter().all(|&d| d));
    // assemble in stream order, Python dict semantics per stream
    let mut flagged: Vec<(String, OMap<Hits>)> = Vec::new();
    let mut report: Vec<(String, OMap<Hits>)> = Vec::new();
    let all = cfg.output == "all";
    for (fi, r) in results.into_iter().enumerate() {
        let (mut fm, mut rm) = (OMap::default(), OMap::default());
        for d in r.into_iter().flatten().flatten().flatten() {
            if !d.flagged.is_empty() {
                fm.set(d.id.clone(), d.flagged);
            }
            if !d.report.is_empty() {
                rm.set(d.id, d.report);
            }
        }
        flagged.push((files[fi].0.clone(), fm));
        report.push((files[fi].0.clone(), rm));
    }
    let n: usize = flagged.iter().map(|(_, m)| m.len()).sum();
    let mut out = String::from("{\n");
    out += &format!(" \"threshold\": {},\n", tok::py_float(cfg.threshold));
    write_streams(&mut out, "flagged", &flagged, &ix, all, false);
    if cfg.report > 0.0 {
        out += &format!(" \"report_threshold\": {},\n", tok::py_float(cfg.report));
        write_streams(&mut out, "report", &report, &ix, true, false);
        out += &format!(" \"n_report\": {},\n", report.iter().map(|(_, m)| m.len()).sum::<usize>());
    }
    out += &format!(" \"n\": {n}\n}}");
    std::io::stdout().write_all(out.as_bytes()).unwrap();
    if !cli.quiet {
        eprintln!("screen done {n} ({:.1} s)", t0.elapsed().as_secs_f64());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn words_basic() {
        let t = Tok::new(true, r"\w+").unwrap();
        let (mut b, mut s) = (String::new(), Vec::new());
        t.words("Čćžšđ ŽELJA_1 x²  İstanbul ΟΔΟΣ.", &mut b, &mut s);
        let w: Vec<&str> = s.iter().map(|&(a, c)| &b[a as usize..c as usize]).collect();
        assert_eq!(w, vec!["čćžšđ", "želja_1", "x²", "i", "stanbul", "οδος"]);
    }
    #[test]
    fn round() {
        assert_eq!(tok::round3(0.5625), 0.562); // Python round(0.5625, 3) == 0.562
        assert_eq!(tok::py_float(1.0), "1.0");
    }
}

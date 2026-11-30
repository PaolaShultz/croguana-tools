//! judge-rs-fast: optimised Rust port of the text part of curated-v2 `candidates.judge` (30 Nov 2026).
//!
//! Same contract as ../judge-rs: stdin JSONL objects with a "text" string, stdout one JSONL decision per non-blank
//! input line, `{"r": reason}` or `{"w": words, "t": cleaned}`, byte-identical to ref_judge.py (the real Python).
//! No regex engine: hand-written scanners whose Unicode facts come from gen/ (gen_tables.py, the pipeline's Python
//! 3.11, with every assumption asserted there). See README.md for the per-stage reasoning.
//!
//! args: [--list-ok] [--threads N] [--min-words N] [--max-words N]   (defaults 100 / 60000 as in candidates.py)
//!       [--parquet FILE... [--skip N] [--limit N]]  read the parquet "text" column instead of stdin JSONL
//!       [--config FILE.toml]  rule switches, thresholds, char sets, word lists (src/config.rs; flags override it)
//!       [--print-config]      print the full default config and exit
mod config;
use config::Config;
use hashbrown::HashTable;
use std::io::{Read, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

/// Stage profiler (cargo build --features prof): per-thread nanoseconds per stage, printed to stderr at exit.
#[cfg(feature = "prof")]
mod prof {
    use std::cell::Cell;
    pub const NAMES: [&str; 10] =
        ["parse", "cyrillic", "collapse", "junk", "dedup", "stats", "intern", "trigram", "markers", "output"];
    thread_local!(pub static T: [Cell<u64>; 10] = Default::default(); pub static L: Cell<u64> = Cell::new(0);
        pub static C: [Cell<u64>; 6] = Default::default());
    pub fn cnt(k: usize, v: u64) {
        C.with(|c| c[k].set(c[k].get() + v));
    }
    #[inline(always)]
    pub fn now() -> u64 {
        unsafe { core::arch::x86_64::_rdtsc() }
    }
    pub fn lap(k: usize) {
        let n = now();
        L.with(|l| {
            T.with(|t| t[k].set(t[k].get() + n - l.get()));
            l.set(n)
        });
    }
    pub fn start() {
        L.with(|l| l.set(now()));
    }
    pub fn dump() {
        T.with(|t| {
            let tot: u64 = t.iter().map(|c| c.get()).sum();
            C.with(|c| eprintln!("counters: {:?}", c.iter().map(|x| x.get()).collect::<Vec<_>>()));
            for (k, c) in t.iter().enumerate() {
                eprintln!("{:>9} {:6.2}%  {:.3} Gcyc", NAMES[k], 100.0 * c.get() as f64 / tot as f64, c.get() as f64 / 1e9);
            }
        });
    }
}
macro_rules! lap {
    ($k:expr) => {
        #[cfg(feature = "prof")]
        prof::lap($k);
    };
}

/// 64-byte block masks: bit i = byte i. AVX2 when the build has it (target-cpu=native on x86-64), scalar otherwise.
mod blk {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    mod imp {
        use std::arch::x86_64::*;
        #[inline(always)]
        fn mm(x: __m256i) -> u64 {
            unsafe { _mm256_movemask_epi8(x) as u32 as u64 }
        }
        #[inline(always)]
        fn ld(p: &[u8; 64]) -> (__m256i, __m256i) {
            unsafe {
                (_mm256_loadu_si256(p.as_ptr() as *const __m256i), _mm256_loadu_si256(p.as_ptr().add(32) as *const __m256i))
            }
        }
        #[inline(always)]
        pub fn eq(p: &[u8; 64], c: u8) -> u64 {
            unsafe {
                let (a, b) = ld(p);
                let s = _mm256_set1_epi8(c as i8);
                mm(_mm256_cmpeq_epi8(a, s)) | (mm(_mm256_cmpeq_epi8(b, s)) << 32)
            }
        }
        /// lo <= byte <= hi (unsigned)
        #[inline(always)]
        pub fn range(p: &[u8; 64], lo: u8, hi: u8) -> u64 {
            unsafe {
                let (a, b) = ld(p);
                let l = _mm256_set1_epi8(lo as i8);
                let k = _mm256_set1_epi8((hi - lo) as i8);
                let f = |x: __m256i| {
                    let d = _mm256_sub_epi8(x, l);
                    mm(_mm256_cmpeq_epi8(_mm256_min_epu8(d, k), d))
                };
                f(a) | (f(b) << 32)
            }
        }
    }
    // x86-64 without AVX2 (a build without target-cpu=native): SSE2 is part of the x86-64 baseline
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    mod imp {
        use std::arch::x86_64::*;
        #[inline(always)]
        fn quad(p: &[u8; 64], f: impl Fn(__m128i) -> __m128i) -> u64 {
            let mut m = 0u64;
            for k in 0..4 {
                let v = unsafe { _mm_loadu_si128(p.as_ptr().add(16 * k) as *const __m128i) };
                m |= (unsafe { _mm_movemask_epi8(f(v)) } as u16 as u64) << (16 * k);
            }
            m
        }
        #[inline(always)]
        pub fn eq(p: &[u8; 64], c: u8) -> u64 {
            quad(p, |v| unsafe { _mm_cmpeq_epi8(v, _mm_set1_epi8(c as i8)) })
        }
        #[inline(always)]
        pub fn range(p: &[u8; 64], lo: u8, hi: u8) -> u64 {
            quad(p, |v| unsafe {
                let d = _mm_sub_epi8(v, _mm_set1_epi8(lo as i8));
                _mm_cmpeq_epi8(_mm_min_epu8(d, _mm_set1_epi8((hi - lo) as i8)), d)
            })
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    mod imp {
        #[inline(always)]
        pub fn eq(p: &[u8; 64], c: u8) -> u64 {
            let mut m = 0u64;
            for (i, &x) in p.iter().enumerate() {
                m |= ((x == c) as u64) << i;
            }
            m
        }
        #[inline(always)]
        pub fn range(p: &[u8; 64], lo: u8, hi: u8) -> u64 {
            let mut m = 0u64;
            for (i, &x) in p.iter().enumerate() {
                m |= ((lo <= x && x <= hi) as u64) << i;
            }
            m
        }
    }
    pub use imp::{eq, range};
}

#[cfg_attr(not(feature = "sysalloc"), global_allocator)]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

static FLAGS_BIN: &[u8] = include_bytes!("../gen/flags.bin");
static CASEFOLD: &str = include_str!("../gen/casefold.tsv");
static CLASSES: &str = include_str!("../gen/classes.tsv");
static JUNK: &str = include_str!("../gen/junk.txt");
static MARKERS: &str = include_str!("../gen/markers.txt");
static CYRILLIC: &str = include_str!("../gen/cyrillic.txt");
static DIACRITIC: &str = include_str!("../gen/diacritic.txt");
static STOP_TXT: &str = include_str!("../gen/stop.txt");
static JUNK_ANCHORS: &str = include_str!("../gen/junk_anchors.txt");

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

const ALPHA: u8 = 1;
const DIGIT: u8 = 2;
const UPPER: u8 = 4;
const WORD: u8 = 8;
const SPACE: u8 = 16;
const DEC: u8 = 32;
const CF: u8 = 64; // casefold differs (runtime bit)
/// runtime bit: casefold is not one char of the same marker class, so marker matches of a word containing it can
/// differ from those of another word with the same casefold (e.g. ß -> ss, İ -> i + U+0307)
const UNSAFE: u8 = 128;

const K_LIT: u8 = 0;
const K_ANCHOR: u8 = 1;
const K_DEC: u8 = 2;

#[inline(always)]
fn hash_bytes(b: &[u8]) -> u64 {
    use std::hash::BuildHasher;
    foldhash::fast::FixedState::with_seed(0x9e37_79b9_7f4a_7c15).hash_one(b)
}

/// Decode the UTF-8 char starting at s[i] (input is validated UTF-8). Returns (code point, byte length).
#[inline(always)]
fn decode(s: &[u8], i: usize) -> (u32, usize) {
    let b0 = s[i] as u32;
    if b0 < 0x80 {
        (b0, 1)
    } else if b0 < 0xE0 {
        (((b0 & 0x1F) << 6) | (s[i + 1] as u32 & 0x3F), 2)
    } else if b0 < 0xF0 {
        (((b0 & 0x0F) << 12) | ((s[i + 1] as u32 & 0x3F) << 6) | (s[i + 2] as u32 & 0x3F), 3)
    } else {
        (
            ((b0 & 0x07) << 18) | ((s[i + 1] as u32 & 0x3F) << 12) | ((s[i + 2] as u32 & 0x3F) << 6) | (s[i + 3] as u32 & 0x3F),
            4,
        )
    }
}

fn push_char(o: &mut Vec<u8>, c: u32) {
    let mut buf = [0u8; 4];
    o.extend_from_slice(char::from_u32(c).unwrap().encode_utf8(&mut buf).as_bytes());
}

/// Read-only tables shared by all threads.
struct Tables {
    flags: Vec<u8>,
    /// casefold for code points < FOLD_DENSE: 0 = identity, else folded char, or 0x8000_0000 | off<<8 | len into pool
    fold_dense: Vec<u32>,
    fold_sparse: Vec<(u32, u32)>,
    fold_pool: Vec<u8>,
    cyr: [u64; 32], // bitset over 0..0x800 (config cyrillic set, 2-byte UTF-8 chars only)
    cyr_leads: Vec<u8>, // UTF-8 lead bytes of the cyrillic set
    cyr_lead: [bool; 256],
    dia: [u64; 32], // bitset over 0..0x800
    end_punct: Vec<u32>,
    stop_tab: Vec<(u64, u64, u32)>, // open addressing over (key16, len); len 0 = empty
    stop_shift: u32,
    pats: Vec<Vec<u8>>,
    anchors: Vec<(Vec<u8>, Vec<(u32, u32)>)>,
    anchor_bits: Vec<u64>,
    short_anchors: Vec<Vec<u8>>,
    ac_kind: Vec<u8>,
    has_email: bool,
    sym_ascii: [u8; 128],
    sym_dense: Vec<u8>,
    contains_last: u64,
    junk_special: Vec<(u32, u8)>, // non-ASCII members of ASCII literal classes -> ASCII rep
    special_lead: [bool; 256],
    trie: Vec<[u16; 64]>,
    trie_prefix: Vec<u8>,
    trie_exact: Vec<u8>,
    archaic_contains: Vec<(usize, u64, u64, u8)>, // 'contains' markers: (len, mask, packed symbols, marker bit)
}

const FOLD_DENSE: u32 = 0x2000;
const STOP_SLOTS_MIN: usize = 512;
const M_SR: u8 = 1;
const M_HR: u8 = 2;
const M_AR: u8 = 4;

fn hex(s: &str) -> u32 {
    u32::from_str_radix(s, 16).unwrap()
}

impl Tables {
    fn new(cfg: &Config) -> Self {
        let mut flags = FLAGS_BIN.to_vec();
        let mut fold_dense = vec![0u32; FOLD_DENSE as usize];
        let mut fold_sparse = Vec::new();
        let mut fold_pool = Vec::new();
        for l in CASEFOLD.lines() {
            let (a, b) = l.split_once('\t').unwrap();
            let k = hex(a);
            let v: Vec<u32> = b.split(' ').map(hex).collect();
            flags[k as usize] |= CF;
            let enc = if v.len() == 1 {
                v[0]
            } else {
                let off = fold_pool.len();
                for &c in &v {
                    push_char(&mut fold_pool, c);
                }
                let len = fold_pool.len() - off;
                assert!(off < (1 << 23) && len < 256);
                0x8000_0000 | ((off as u32) << 8) | len as u32
            };
            if k < FOLD_DENSE {
                fold_dense[k as usize] = enc;
            } else {
                fold_sparse.push((k, enc));
            }
        }
        let two_byte = |what: &str, ch: char| -> u32 {
            let c = ch as u32;
            if !(0x80..0x800).contains(&c) {
                eprintln!("config: {what} char {ch:?} (U+{c:04X}) must be in U+0080-U+07FF");
                std::process::exit(2);
            }
            c
        };
        let mut cyr = [0u64; 32];
        let mut cyr_leads = Vec::new();
        let mut cyr_lead = [false; 256];
        for ch in cfg.cyrillic_set() {
            let c = two_byte("cyrillic", ch);
            cyr[(c >> 6) as usize] |= 1 << (c & 63);
            let lead = (0xC0 | (c >> 6)) as u8;
            if !cyr_lead[lead as usize] {
                cyr_lead[lead as usize] = true;
                cyr_leads.push(lead);
            }
        }
        cyr_leads.sort();
        let mut dia = [0u64; 32];
        for ch in cfg.diacritic_set() {
            let c = two_byte("diacritic", ch);
            dia[(c >> 6) as usize] |= 1 << (c & 63);
        }
        let end_punct: Vec<u32> = cfg.end_punct.chars().map(|c| c as u32).collect();
        // character classes (re.I) -> representative; symbols for marker matching
        let mut reps: Vec<u32> = Vec::new();
        let mut members: Vec<(u32, u32)> = Vec::new();
        for l in CLASSES.lines() {
            let (a, b) = l.split_once('\t').unwrap();
            let (m, r) = (hex(a), hex(b));
            members.push((m, r));
            if !reps.contains(&r) {
                reps.push(r);
            }
        }
        // chars of configured junk phrases (non-ASCII) and marker patterns that the generated classes lack: the class
        // is the char plus its single-char lower/upper forms (simple case folding; the built-in lists never get here)
        let mut need: Vec<char> = Vec::new();
        for (_, l) in cfg.junk_lists() {
            for p in l {
                need.extend(p.chars().filter(|c| !c.is_ascii()));
            }
        }
        for (_, l) in cfg.marker_lists() {
            for p in l {
                need.extend(p.chars().filter(|&c| c != '*'));
            }
        }
        for ch in need {
            let c = ch as u32;
            if members.iter().any(|&(m, _)| m == c) {
                continue;
            }
            let single = |v: Vec<char>| if v.len() == 1 { v[0] } else { ch };
            let lo = single(ch.to_lowercase().collect());
            let up = single(ch.to_uppercase().collect());
            let r = members.iter().find(|&&(m, _)| m == lo as u32 || m == up as u32).map_or(lo as u32, |&(_, r)| r);
            for x in [ch, lo, up] {
                if !members.iter().any(|&(m, _)| m == x as u32) {
                    members.push((x as u32, r));
                }
            }
            if !reps.contains(&r) {
                reps.push(r);
            }
        }
        reps.sort();
        if reps.len() >= 64 {
            eprintln!("config: marker/junk lists use too many distinct letters ({}, at most 63)", reps.len());
            std::process::exit(2);
        }
        let sym = |r: u32| (reps.iter().position(|&x| x == r).unwrap() + 1) as u8;
        let mut sym_ascii = [0u8; 128];
        let mut sym_other = Vec::new();
        let mut junk_special = Vec::new();
        for &(m, r) in &members {
            if m < 128 {
                sym_ascii[m as usize] = sym(r);
            } else {
                sym_other.push((m, sym(r)));
                if r < 128 {
                    junk_special.push((m, r as u8));
                }
            }
        }
        sym_other.sort();
        {
            let symof = |c: u32| -> u8 {
                if c < 128 {
                    sym_ascii[c as usize]
                } else {
                    sym_other.binary_search_by_key(&c, |&(k, _)| k).map_or(0, |p| sym_other[p].1)
                }
            };
            for l in CASEFOLD.lines() {
                let (a, b) = l.split_once('\t').unwrap();
                let k = hex(a);
                let v: Vec<u32> = b.split(' ').map(hex).collect();
                if v.len() != 1 || symof(v[0]) != symof(k) {
                    flags[k as usize] |= UNSAFE;
                }
            }
            for c in 0..128usize {
                assert!(flags[c] & UNSAFE == 0);
            }
        }
        // junk alternatives -> one ASCII-case-insensitive Aho-Corasick automaton over the raw UTF-8 bytes
        let mut pats: Vec<Vec<u8>> = Vec::new();
        let mut ac_kind = Vec::new();
        let has_email = cfg.junk_lines && cfg.junk_email;
        let junk_src: Vec<String> =
            cfg.junk_lists().into_iter().flat_map(|(k, l)| l.into_iter().map(move |x| format!("{k}\t{x}"))).collect();
        for l in junk_src.iter().map(|s| s.as_str()) {
            let (k, lit) = l.split_once('\t').unwrap();
            let kind = match k {
                "L" => K_LIT,
                "A" => K_ANCHOR,
                "D" => K_DEC,
                _ => panic!("junk kind"),
            };
            // expand non-ASCII literal chars into their (lower, upper) class members
            let mut variants: Vec<Vec<u8>> = vec![if kind == K_ANCHOR { b"\n".to_vec() } else { Vec::new() }];
            for ch in lit.chars() {
                let c = ch as u32;
                let opts: Vec<u32> = if c < 128 {
                    vec![(c as u8).to_ascii_lowercase() as u32]
                } else {
                    let r = members.iter().find(|&&(m, _)| m == c).unwrap().1;
                    members.iter().filter(|&&(_, rr)| rr == r).map(|&(m, _)| m).collect()
                };
                let mut nv = Vec::new();
                for v in &variants {
                    for &o in &opts {
                        let mut w = v.clone();
                        push_char(&mut w, o);
                        nv.push(w);
                    }
                }
                variants = nv;
                if variants.len() > 4096 {
                    eprintln!("config: junk phrase {lit:?} has too many case variants; write it in lower case");
                    std::process::exit(2);
                }
            }
            for v in variants {
                pats.push(v);
                ac_kind.push(kind);
            }
        }
        // rare anchors (gen/junk_anchors.txt from gen_anchors.py; fallback: last 4 bytes) -> owners
        let given: std::collections::HashMap<Vec<u8>, Vec<u8>> = JUNK_ANCHORS
            .lines()
            .map(|l| {
                let (p, a) = l.split_once('\t').unwrap();
                (unhex(p), unhex(a))
            })
            .collect();
        let mut anchors: Vec<(Vec<u8>, Vec<(u32, u32)>)> = Vec::new();
        for (pi, p) in pats.iter().enumerate() {
            let a = match given.get(p) {
                Some(a) if !a.is_empty() && p.windows(a.len()).any(|w| w == &a[..]) => a.clone(),
                _ => p[p.len().saturating_sub(4)..].to_vec(),
            };
            let a = if a.len() > 4 { a[..4].to_vec() } else { a };
            let _ = match 0 {
                _ => (),
            };
            let k = match anchors.iter().position(|(x, _)| *x == a) {
                Some(k) => k,
                None => {
                    anchors.push((a.clone(), Vec::new()));
                    anchors.len() - 1
                }
            };
            for off in 0..=p.len() - a.len() {
                if p[off..].starts_with(&a) {
                    anchors[k].1.push((pi as u32, off as u32));
                }
            }
        }
        let mut anchor_bits = vec![0u64; 1 << 10];
        let mut short_anchors = Vec::new();
        for (a, _) in &anchors {
            if a.len() >= 4 {
                assert_eq!(a.len(), 4, "anchors are 4 bytes");
                let w = u32::from_le_bytes(a[..4].try_into().unwrap());
                let h = (w.wrapping_mul(0x9e37_79b1) >> 16) as usize;
                anchor_bits[h >> 6] |= 1 << (h & 63);
            } else {
                short_anchors.push(a.clone());
            }
        }
        let mut special_lead = [false; 256];
        for &(c, r) in &junk_special {
            let mut buf = [0u8; 4];
            special_lead[char::from_u32(c).unwrap().encode_utf8(&mut buf).as_bytes()[0] as usize] = true;
            assert!(r.is_ascii_lowercase());
        }
        // markers: trie over symbols for exact / prefix words, plain list for 'contains'
        let mut trie: Vec<[u16; 64]> = vec![[0; 64]];
        let mut trie_prefix = vec![0u8];
        let mut trie_exact = vec![0u8];
        let mut archaic_contains = Vec::new();
        let marker_src: Vec<(u8, &str, &str)> = cfg
            .marker_lists()
            .into_iter()
            .flat_map(|(name, l)| {
                let bit = match name {
                    "serbian" => M_SR,
                    "croatian" => M_HR,
                    _ => M_AR,
                };
                l.into_iter().map(move |p| {
                    if p.len() >= 3 && p.starts_with('*') && p.ends_with('*') {
                        (bit, "C", &p[1..p.len() - 1])
                    } else if let Some(x) = p.strip_suffix('*') {
                        (bit, "P", x)
                    } else {
                        (bit, "E", p)
                    }
                })
            })
            .collect();
        for &(bit, kind, lit) in &marker_src {
            let syms: Vec<u8> = lit
                .chars()
                .map(|ch| {
                    let c = ch as u32;
                    if flags[c as usize] & WORD == 0 {
                        eprintln!("config: marker {lit:?}: {ch:?} is not a word character (markers match whole words)");
                        std::process::exit(2);
                    }
                    let r = members.iter().find(|&&(m, _)| m == c).unwrap().1;
                    sym(r)
                })
                .collect();
            if kind == "C" {
                assert!((1..=8).contains(&syms.len()));
                let pat = syms.iter().fold(0u64, |h, &s| (h << 8) | s as u64);
                let mask = if syms.len() == 8 { u64::MAX } else { (1u64 << (8 * syms.len())) - 1 };
                archaic_contains.push((syms.len(), mask, pat, bit));
                continue;
            }
            let mut node = 0usize;
            for &s in &syms {
                let nx = trie[node][s as usize];
                node = if nx == 0 {
                    trie.push([0; 64]);
                    trie_prefix.push(0);
                    trie_exact.push(0);
                    let id = trie.len() - 1;
                    trie[node][s as usize] = id as u16;
                    id
                } else {
                    nx as usize
                };
            }
            match kind {
                "E" => trie_exact[node] |= bit,
                "P" => trie_prefix[node] |= bit,
                _ => panic!("marker kind"),
            }
        }
        let mut sym_dense = vec![0u8; sym_other.iter().map(|&(c, _)| c as usize + 1).max().unwrap_or(0)];
        for &(c, sy) in &sym_other {
            sym_dense[c as usize] = sy;
        }
        let contains_last = archaic_contains.iter().fold(0u64, |m, &(_, _, pat, _)| m | (1u64 << (pat & 0xff)));
        let stop_words = cfg.stop_set();
        let slots = (4 * stop_words.len()).next_power_of_two().max(STOP_SLOTS_MIN);
        let stop_shift = 64 - slots.trailing_zeros();
        let mut t = Tables {
            flags,
            fold_dense,
            fold_sparse,
            fold_pool,
            cyr,
            cyr_leads,
            cyr_lead,
            dia,
            end_punct,
            stop_tab: vec![(0u64, 0u64, 0u32); slots],
            stop_shift,
            pats,
            anchors,
            anchor_bits,
            short_anchors,
            ac_kind,
            has_email,
            sym_ascii,
            sym_dense,
            contains_last,
            junk_special,
            special_lead,
            trie,
            trie_prefix,
            trie_exact,
            archaic_contains,
        };
        // stop words are compared casefolded, so fold them the same way (needs the fold tables above)
        let mut keys: Vec<(u32, u64, u64)> = Vec::new();
        for w in &stop_words {
            let mut f = Vec::new();
            t.casefold_into(w.as_bytes(), &mut f);
            if f.is_empty() || f.len() > 16 {
                eprintln!("config: stop word {w:?} must be 1-16 bytes after casefolding");
                std::process::exit(2);
            }
            let (a, b) = key16(&f);
            keys.push((f.len() as u32, a, b));
        }
        keys.sort();
        keys.dedup();
        for &(l, a, b) in &keys {
            let mut i = t.stop_slot(a, b, l);
            while t.stop_tab[i].2 != 0 {
                i = (i + 1) & (t.stop_tab.len() - 1);
            }
            t.stop_tab[i] = (a, b, l);
        }
        t
    }

    #[inline(always)]
    fn stop_slot(&self, a: u64, b: u64, len: u32) -> usize {
        (mix(a, b, len) >> self.stop_shift) as usize
    }

    #[inline(always)]
    fn fl(&self, c: u32) -> u8 {
        unsafe { *self.flags.get_unchecked(c as usize) }
    }

    /// Append casefold(s) to o.
    fn casefold_into(&self, s: &[u8], o: &mut Vec<u8>) -> bool {
        let mut uns = false;
        let mut i = 0;
        let n = s.len();
        o.reserve(n + 16);
        while i < n {
            // SWAR: 8 ASCII bytes at a time
            if i + 8 <= n {
                let x = u64::from_le_bytes(s[i..i + 8].try_into().unwrap());
                if x & 0x8080_8080_8080_8080 == 0 {
                    let a = x.wrapping_add(0x3f3f_3f3f_3f3f_3f3f);
                    let b = x.wrapping_add(0x2525_2525_2525_2525);
                    let m = (a ^ b) & 0x8080_8080_8080_8080;
                    o.extend_from_slice(&(x | (m >> 2)).to_le_bytes());
                    i += 8;
                    continue;
                }
            }
            let b0 = s[i];
            if b0 < 0x80 {
                o.push(b0.to_ascii_lowercase());
                i += 1;
                continue;
            }
            let (c, l) = decode(s, i);
            let f = self.fl(c);
            uns |= f & UNSAFE != 0;
            if f & CF == 0 {
                o.extend_from_slice(&s[i..i + l]);
            } else {
                let enc = if c < FOLD_DENSE {
                    self.fold_dense[c as usize]
                } else {
                    self.fold_sparse[self.fold_sparse.binary_search_by_key(&c, |&(k, _)| k).unwrap()].1
                };
                if enc & 0x8000_0000 == 0 {
                    push_char(o, enc);
                } else {
                    let off = ((enc >> 8) & 0x7f_ffff) as usize;
                    let len = (enc & 0xff) as usize;
                    o.extend_from_slice(&self.fold_pool[off..off + len]);
                }
            }
            i += l;
        }
        uns
    }

    #[inline(always)]
    fn is_stop(&self, a: u64, b: u64, len: u32) -> bool {
        let mut i = self.stop_slot(a, b, len);
        let mask = self.stop_tab.len() - 1;
        loop {
            let (k, kb, l) = unsafe { *self.stop_tab.get_unchecked(i) };
            if l == 0 {
                return false;
            }
            if k == a && kb == b && l == len {
                return true;
            }
            i = (i + 1) & mask;
        }
    }

    /// SERBIAN / CROATIAN / ARCHAIC bits for one whole \w+ run (Python re.I semantics via the class symbols).
    fn markers(&self, w: &[u8]) -> u8 {
        let (mut node, mut alive, mut bits, mut h, mut nsym) = (0usize, true, 0u8, 0u64, 0usize);
        let mut i = 0;
        while i < w.len() {
            let b0 = w[i];
            let s = if b0 < 0x80 {
                i += 1;
                self.sym_ascii[b0 as usize]
            } else {
                let (c, l) = decode(w, i);
                i += l;
                self.sym_dense.get(c as usize).copied().unwrap_or(0)
            };
            nsym += 1;
            if alive {
                let nx = if s == 0 { 0 } else { unsafe { *self.trie.get_unchecked(node).get_unchecked(s as usize) } };
                if nx == 0 {
                    alive = false;
                } else {
                    node = nx as usize;
                    bits |= unsafe { *self.trie_prefix.get_unchecked(node) };
                }
            }
            // rolling window of the last 8 symbols against the packed 'contains' literals
            h = (h << 8) | s as u64;
            if (self.contains_last >> s) & 1 != 0 {
                for &(l, mask, pat, bit) in &self.archaic_contains {
                    if nsym >= l && h & mask == pat {
                        bits |= bit;
                    }
                }
            }
        }
        if alive {
            bits |= self.trie_exact[node];
        }
        bits
    }
}

#[derive(Clone, Copy, Default)]
struct Slot {
    a: u64,
    b: u64,
    len: u32,
    id: u32,
}

/// One distinct casefolded word of the document.
struct Uniq {
    off: u32,     // casefold bytes in cfarena (only when len > 16)
    raw: u32,     // first raw occurrence without UNSAFE chars (marker representative), u32::MAX if none
    raw_len: u32,
    mcount: u32,  // occurrences without UNSAFE chars
    stop: bool,
}

/// ASCII lowercase of the ASCII bytes of x, bytes >= 0x80 unchanged.
#[inline(always)]
fn lower8s(x: u64) -> u64 {
    let y = x & 0x7f7f_7f7f_7f7f_7f7f;
    let a = y.wrapping_add(0x3f3f_3f3f_3f3f_3f3f);
    let b = y.wrapping_add(0x2525_2525_2525_2525);
    x | ((((a ^ b) & !x) & 0x8080_8080_8080_8080) >> 2)
}

#[inline(always)]
fn lower8(x: u64) -> u64 {
    let a = x.wrapping_add(0x3f3f_3f3f_3f3f_3f3f);
    let b = x.wrapping_add(0x2525_2525_2525_2525);
    x | (((a ^ b) & 0x8080_8080_8080_8080) >> 2)
}

#[inline(always)]
fn rd64(s: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(s[i..i + 8].try_into().unwrap())
}
/// For n <= 16 the bytes zero-padded to 16 (little endian); for longer slices first and last 8 bytes.
#[inline(always)]
fn key16(s: &[u8]) -> (u64, u64) {
    let n = s.len();
    if n > 16 {
        (rd64(s, 0), rd64(s, n - 8))
    } else {
        let mut buf = [0u8; 16];
        buf[..n].copy_from_slice(s);
        (rd64(&buf, 0), rd64(&buf, 8))
    }
}

/// key16 of t[s..s+n] where t has at least 16 readable bytes after s (padded buffer): branch-free for n <= 16.
#[inline(always)]
fn key16p(t: &[u8], s: usize, n: usize) -> (u64, u64) {
    if n > 16 {
        return (rd64(t, s), rd64(t, s + n - 8));
    }
    let lo = rd64(t, s);
    let hi = rd64(t, s + 8);
    let m = if n == 16 { u128::MAX } else { (1u128 << (8 * n)) - 1 };
    (lo & m as u64, hi & (m >> 64) as u64)
}

/// any bit set in bits[s..e)
#[inline(always)]
fn any_bits(bits: &[u64], s: usize, e: usize) -> bool {
    let (ks, ke) = (s >> 6, (e - 1) >> 6);
    let ms = !0u64 << (s & 63);
    let me = !0u64 >> (63 - ((e - 1) & 63));
    if ks == ke {
        bits[ks] & ms & me != 0
    } else {
        bits[ks] & ms != 0 || bits[ks + 1..ke].iter().any(|&x| x != 0) || bits[ke] & me != 0
    }
}

#[inline(always)]
fn mix(a: u64, b: u64, len: u32) -> u64 {
    let m = ((a ^ 0x243f_6a88_85a3_08d3) as u128).wrapping_mul((b ^ (len as u64) ^ 0x1319_8a2e_0370_7344) as u128);
    (m as u64) ^ ((m >> 64) as u64)
}

/// Per-thread scratch buffers, reused for every document.
#[derive(Default)]
struct Scratch {
    text: Vec<u8>,
    noted: Vec<u8>,
    b: Vec<u8>,
    b2: Vec<u8>,
    wsbits: Vec<u64>,
    sepbits: Vec<u64>,
    wends: Vec<u32>,
    cfbits: Vec<u64>,
    cf_leads: Vec<u32>,
    special: bool,
    line_start: Vec<u32>,
    line_end: Vec<u32>,
    line_start2: Vec<u32>,
    junk: Vec<bool>,
    arena: Vec<u8>,
    seen: HashTable<(u64, u32, u32)>,
    t: Vec<u8>,
    words: Vec<(u32, u32)>,
    wslots: Vec<Slot>,
    uniq: Vec<Uniq>,
    cfarena: Vec<u8>,
    cfbuf: Vec<u8>,
    unsafe_words: Vec<(u32, u32)>,
    ids: Vec<u32>,
    tkeys: Vec<u64>,
    tcnt: Vec<u32>,
}

/// Is the char at s[i] (lead byte >= 0x80) whitespace? Returns its length if so.
#[inline(always)]
fn nonascii_space(tb: &Tables, s: &[u8], i: usize) -> usize {
    let b0 = s[i];
    if b0 == 0xC2 || (0xE1..=0xE3).contains(&b0) {
        let (c, l) = decode(s, i);
        if tb.fl(c) & SPACE != 0 {
            return l;
        }
    }
    0
}

pub struct Params {
    list_ok: bool,
    min_words: usize,
    max_words: usize,
    c: Config,
}

/// `'\n'.join(' '.join(l.split()) for l in src.split('\n') if l.split())`, prefixed with '\n', into b.
/// Bitmap of whitespace bytes (ASCII by SIMD compare, the few non-ASCII ones by decoding the candidate lead bytes);
/// a lone ' ' or '\n' between two non-space bytes is already in final form, so the text between "bad" whitespace runs
/// is copied in bulk and each bad run becomes one ' ' (or '\n' if it contains one).
fn collapse(tb: &Tables, src: &[u8], ws: &mut Vec<u64>, sep: &mut Vec<u64>, b: &mut Vec<u8>) {
    let n = src.len();
    let nw = (n + 63) / 64;
    ws.clear();
    ws.resize(nw + 1, 0);
    sep.clear();
    sep.resize(nw, 0);
    let mut tail = [0u8; 64];
    for k in 0..nw {
        let blk: &[u8; 64] = if (k + 1) * 64 <= n {
            src[k * 64..k * 64 + 64].try_into().unwrap()
        } else {
            tail[..n - k * 64].copy_from_slice(&src[k * 64..]);
            &tail
        };
        let sp = blk::eq(blk, b' ');
        let nl = blk::eq(blk, b'\n');
        ws[k] |= sp | blk::range(blk, 9, 13) | blk::range(blk, 0x1c, 0x1f);
        sep[k] = sp | nl;
        let mut c = blk::eq(blk, 0xC2) | blk::range(blk, 0xE1, 0xE3);
        while c != 0 {
            let p = k * 64 + c.trailing_zeros() as usize;
            c &= c - 1;
            let l = nonascii_space(tb, src, p);
            for q in p..p + l {
                ws[q >> 6] |= 1 << (q & 63);
            }
        }
    }
    if n % 64 != 0 {
        ws[nw - 1] |= !0u64 << (n % 64); // virtual whitespace past the end
    }
    ws[nw] = !0;
    b.clear();
    b.reserve(n + 1);
    b.push(b'\n');
    let mut cursor = 0usize;
    let mut k = 0usize;
    while k < nw {
        let w = ws[k];
        let prev = if k == 0 { 1 } else { ws[k - 1] >> 63 };
        let next = ws[k + 1] & 1;
        let mut bad = w & (!sep[k] | (w << 1) | prev | (w >> 1) | (next << 63));
        if cursor > k * 64 {
            bad &= !0u64 << (cursor - k * 64);
        }
        if bad == 0 {
            k += 1;
            continue;
        }
        let i = k * 64 + bad.trailing_zeros() as usize;
        if i >= n {
            break;
        }
        let mut r1 = i;
        while r1 < n {
            let kk = r1 >> 6;
            let x = !ws[kk] & (!0u64 << (r1 & 63));
            if x != 0 {
                r1 = kk * 64 + x.trailing_zeros() as usize;
                break;
            }
            r1 = (kk + 1) * 64;
        }
        let r1 = r1.min(n);
        b.extend_from_slice(&src[cursor..i]);
        if i > 0 && r1 < n {
            b.push(if memchr::memchr(b'\n', &src[i..r1]).is_some() { b'\n' } else { b' ' });
        }
        cursor = r1;
        if r1 >= n {
            break;
        }
        k = r1 >> 6;
    }
    if cursor < n {
        b.extend_from_slice(&src[cursor..n]);
    }
}

#[inline]
fn last_char(t: &[u8], end: usize) -> u32 {
    let mut p = end - 1;
    while t[p] & 0xC0 == 0x80 {
        p -= 1;
    }
    decode(t, p).0
}

impl Scratch {
    /// heuristics.clean_text, result in self.t. Returns false if t is empty.
    fn clean_text(&mut self, tb: &Tables, p: &Params) {
        // re.sub(r'__[A-Z]+__', '', text)
        let src: &[u8] = if p.c.strip_placeholders && memchr::memmem::find(&self.text, b"__").is_some() {
            let t = &self.text;
            let o = &mut self.noted;
            o.clear();
            let (mut i, mut copied) = (0usize, 0usize);
            while let Some(p) = memchr::memmem::find(&t[i..], b"__") {
                let p = p + i;
                let mut j = p + 2;
                while j < t.len() && t[j].is_ascii_uppercase() {
                    j += 1;
                }
                if j > p + 2 && j + 1 < t.len() && t[j] == b'_' && t[j + 1] == b'_' {
                    o.extend_from_slice(&t[copied..p]);
                    copied = j + 2;
                    i = j + 2;
                } else {
                    i = p + 1;
                }
            }
            o.extend_from_slice(&t[copied..]);
            &self.noted
        } else {
            &self.text
        };
        // split on '\n', collapse whitespace runs, drop empty lines; b = "\n" line "\n" line ...
        collapse(tb, src, &mut self.wsbits, &mut self.sepbits, &mut self.b);
        self.line_start.clear();
        self.line_end.clear();
        if self.b.len() > 1 {
            for q in memchr::memchr_iter(b'\n', &self.b) {
                if q > 0 {
                    self.line_end.push(q as u32);
                }
                self.line_start.push(q as u32 + 1);
            }
            self.line_end.push(self.b.len() as u32);
        }
        let nl = self.line_start.len();
        self.t.clear();
        if nl == 0 {
            return;
        }
        self.junk.clear();
        self.junk.resize(nl, false);
        lap!(2);
        self.mark_junk(tb);
        lap!(3);
        // dedup on casefold among non-junk lines
        // A line without casefold-changing non-ASCII chars has casefold == its ASCII-lowered form, which mark_junk
        // already wrote to b2 at the same offsets (unless the doc had special forms): hash that slice in place.
        // Other lines are casefolded into the arena.
        if self.seen.capacity() > 4 * nl + 64 {
            self.seen = HashTable::with_capacity(nl);
        }
        self.seen.clear();
        self.arena.clear();
        let mut kept_all = true;
        let mut cfc = 0usize;
        for li in 0..nl {
            let (s, e) = (self.line_start[li] as usize, self.line_end[li] as usize);
            let mut has_cf = false;
            while cfc < self.cf_leads.len() && (self.cf_leads[cfc] as usize) < e {
                has_cf |= self.cf_leads[cfc] as usize >= s;
                cfc += 1;
            }
            if self.junk[li] {
                kept_all = false;
                continue;
            }
            if !p.c.dedup_lines {
                continue;
            }
            let (key, tag, off): (&[u8], u32, usize) = if !has_cf && !self.special {
                (&self.b2[s..e], 0, s)
            } else {
                let off = self.arena.len();
                tb.casefold_into(&self.b[s..e], &mut self.arena);
                (&self.arena[off..], 1 << 31, off)
            };
            let h = hash_bytes(key);
            let (arena, b2) = (&self.arena, &self.b2);
            let dup = self
                .seen
                .find(h, |&(hh, o, l)| {
                    hh == h && {
                        let src = if o & (1 << 31) != 0 { &arena[..] } else { &b2[..] };
                        let o = (o & !(1 << 31)) as usize;
                        &src[o..o + l as usize] == key
                    }
                })
                .is_some();
            let l = key.len() as u32;
            if dup {
                if tag != 0 {
                    self.arena.truncate(off);
                }
                self.junk[li] = true;
                kept_all = false;
            } else {
                self.seen.insert_unique(h, (h, off as u32 | tag, l), |&(hh, _, _)| hh);
            }
        }
        if kept_all {
            self.t.extend_from_slice(&self.b[1..]);
        } else {
            for li in 0..nl {
                if !self.junk[li] {
                    if !self.t.is_empty() {
                        self.t.push(b'\n');
                    }
                    self.t
                        .extend_from_slice(&self.b[self.line_start[li] as usize..self.line_end[li] as usize]);
                }
            }
        }
    }

    /// JUNK_LINE.search per collapsed line (all lines at once over self.b).
    fn mark_junk(&mut self, tb: &Tables) {
        let b = &self.b;
        // ASCII-lowered copy for a case-sensitive automaton over lowercase patterns. Non-ASCII forms that Python's
        // re.I matches for an ASCII literal (İ ı ſ K-sign) are replaced by that letter; then the line structure
        // shifts, so line starts are recomputed.
        let o = &mut self.b2;
        let n = b.len();
        o.clear();
        o.reserve(n + 8);
        let mut i = 0;
        while i + 8 <= n {
            o.extend_from_slice(&lower8s(rd64(b, i)).to_le_bytes());
            i += 8;
        }
        while i < n {
            o.push(b[i].to_ascii_lowercase());
            i += 1;
        }
        // non-ASCII chars: note the special forms and every casefold-changing char (for the dedup fast path)
        self.cf_leads.clear();
        let mut special = false;
        let mut tail = [0u8; 64];
        for k in 0..(n + 63) / 64 {
            let base = k * 64;
            let blk: &[u8; 64] = if base + 64 <= n {
                b[base..base + 64].try_into().unwrap()
            } else {
                tail[..n - base].copy_from_slice(&b[base..]);
                &tail
            };
            let mut l = blk::range(blk, 0xC0, 0xFF);
            while l != 0 {
                let p = base + l.trailing_zeros() as usize;
                l &= l - 1;
                let (c, _) = decode(b, p);
                if tb.fl(c) & CF != 0 {
                    self.cf_leads.push(p as u32);
                }
                if tb.special_lead[b[p] as usize] && tb.junk_special.iter().any(|&(m, _)| m == c) {
                    special = true;
                }
            }
        }
        if special {
            o.clear();
            let mut i = 0;
            while i < n {
                let (c, l) = decode(b, i);
                if let Some(&(_, r)) = tb.junk_special.iter().find(|&&(m, _)| m == c) {
                    o.push(r);
                } else if l == 1 {
                    o.push(b[i].to_ascii_lowercase());
                } else {
                    o.extend_from_slice(&b[i..i + l]);
                }
                i += l;
            }
        }
        self.special = special;
        let (buf, starts): (&[u8], &[u32]) = if special {
            self.line_start2.clear();
            for q in memchr::memchr_iter(b'\n', &self.b2) {
                self.line_start2.push(q as u32 + 1);
            }
            (&self.b2, &self.line_start2)
        } else {
            (&self.b2, &self.line_start)
        };
        let line_of = |p: usize| -> usize { starts.partition_point(|&s| s as usize <= p) - 1 };
        let line_end_of = |li: usize| -> usize {
            if li + 1 < starts.len() {
                starts[li + 1] as usize - 1
            } else {
                buf.len()
            }
        };
        // Anchor filter: every 4-byte window is hashed into a 64 Kbit bitmap of the 4-byte anchors (1 multiply and 1
        // L1 bit test per byte); a hit verifies each pattern that owns an anchor matching there. Shorter anchors are
        // found with memmem. Any verified occurrence makes its line junk (Python only asks search()).
        let junk = &mut self.junk;
        let mut verify = |q: usize| -> usize {
            let mut next = q + 1;
            for (anchor, owners) in &tb.anchors {
                if !buf[q..].starts_with(anchor) {
                    continue;
                }
                for &(pi, off) in owners {
                    let (pi, off) = (pi as usize, off as usize);
                    if q < off {
                        continue;
                    }
                    let st = q - off;
                    let pat = &tb.pats[pi];
                    if !buf[st..].starts_with(pat) {
                        continue;
                    }
                    let kind = tb.ac_kind[pi];
                    let li = line_of(if kind == K_ANCHOR { st + 1 } else { st });
                    if kind == K_DEC {
                        let e = st + pat.len();
                        let ok = e < line_end_of(li) && {
                            let (c, _) = decode(buf, e);
                            tb.fl(c) & DEC != 0
                        };
                        if !ok {
                            continue;
                        }
                    }
                    junk[li] = true;
                    next = next.max(line_end_of(li));
                }
            }
            next
        };
        let n = buf.len();
        let bits = &tb.anchor_bits[..];
        let mut q = 0usize;
        while q + 4 <= n {
            let w = u32::from_le_bytes(unsafe { *(buf.as_ptr().add(q) as *const [u8; 4]) });
            let h = (w.wrapping_mul(0x9e37_79b1) >> 16) as usize;
            if unsafe { *bits.get_unchecked(h >> 6) } >> (h & 63) & 1 != 0 {
                #[cfg(feature = "prof")]
                prof::cnt(4, 1);
                q = verify(q);
            } else {
                q += 1;
            }
        }
        for a in &tb.short_anchors {
            for q in memchr::memmem::find_iter(buf, a) {
                verify(q);
            }
        }
        // [\w.+-]+@[\w.-]+\.\w+  on the original bytes
        if tb.has_email {
            let b = &self.b;
            for a in memchr::memchr_iter(b'@', b) {
                let li = self.line_start.partition_point(|&s| s as usize <= a) - 1;
                if self.junk[li] || a == 0 {
                    continue;
                }
                let le = self.line_end[li] as usize;
                // char before '@'
                let mut p = a - 1;
                while b[p] & 0xC0 == 0x80 {
                    p -= 1;
                }
                let (c, _) = decode(b, p);
                let okb = c == '.' as u32 || c == '+' as u32 || c == '-' as u32 || tb.fl(c) & WORD != 0;
                if !okb || p < self.line_start[li] as usize {
                    continue;
                }
                let mut i = a + 1;
                let mut k = 0usize;
                let mut prev_dot = false;
                while i < le {
                    let (c, l) = decode(b, i);
                    let w = tb.fl(c) & WORD != 0;
                    if prev_dot && w {
                        self.junk[li] = true;
                        break;
                    }
                    if !(w || c == '.' as u32 || c == '-' as u32) {
                        break;
                    }
                    prev_dot = c == '.' as u32 && k >= 1;
                    k += 1;
                    i += l;
                }
            }
        }
    }

    fn judge(&mut self, tb: &Tables, p: &Params) -> Result<usize, &'static str> {
        // CYRILLIC.search(text): every member is a 2-byte char; scan for its lead bytes (default: 0xD0/0xD1)
        if p.c.cyrillic && !tb.cyr_leads.is_empty() {
            let t = &self.text;
            let hit = |i: usize| {
                let c = (((t[i] as u32) & 0x1F) << 6) | (t[i + 1] as u32 & 0x3F);
                tb.cyr[(c >> 6) as usize] >> (c & 63) & 1 != 0
            };
            let found = match tb.cyr_leads[..] {
                [a] => memchr::memchr_iter(a, t).any(hit),
                [a, b] => memchr::memchr2_iter(a, b, t).any(hit),
                [a, b, c] => memchr::memchr3_iter(a, b, c, t).any(hit),
                _ => (0..t.len()).any(|i| tb.cyr_lead[t[i] as usize] && hit(i)),
            };
            if found {
                return Err("cyrillic");
            }
        }
        lap!(1);
        self.clean_text(tb, p);
        lap!(4);
        // 16 zero bytes of padding so word keys can be loaded without bounds branches; removed again below
        let tlen = self.t.len();
        self.t.extend_from_slice(&[0u8; 16]);
        let r = self.features(tb, p, tlen);
        self.t.truncate(tlen);
        r
    }

    fn features(&mut self, tb: &Tables, p: &Params, n_b: usize) -> Result<usize, &'static str> {
        let tp = &self.t[..];
        let t = &self.t[..n_b];
        let (mut chars, mut alpha, mut digit, mut upper, mut wchars, mut excl, mut dia) = (0usize, 0, 0, 0, 0, 0, 0);
        let (mut nlines, mut tok_all, mut tok_end, mut short) = (0usize, 0usize, 0usize, 0usize);
        let end_line = |last: u32, sp: usize, nlines: &mut usize, tok_all: &mut usize, tok_end: &mut usize, short: &mut usize| {
            let k = sp + 1;
            *nlines += 1;
            *tok_all += k;
            *short += (k < 5) as usize;
            if tb.end_punct.contains(&last) {
                *tok_end += k;
            }
        };
        self.words.clear();
        self.wends.clear();
        self.cfbits.clear();
        let nw = (n_b + 63) / 64;
        let mut tail = [0u8; 64];
        let (mut prev_w, mut carry_w) = (0u64, 0u64);
        let (mut sp_cum, mut sp_line0) = (0usize, 0usize);
        for k in 0..nw {
            let base = k * 64;
            let (blk, valid): (&[u8; 64], u64) = if base + 64 <= n_b {
                (t[base..base + 64].try_into().unwrap(), !0)
            } else {
                tail[..n_b - base].copy_from_slice(&t[base..]);
                (&tail, (1u64 << (n_b - base)) - 1)
            };
            let up = blk::range(blk, b'A', b'Z');
            let low = blk::range(blk, b'a', b'z');
            let dig = blk::range(blk, b'0', b'9');
            let us = blk::eq(blk, b'_');
            let sp = blk::eq(blk, b' ');
            let nl = blk::eq(blk, b'\n');
            let ex = blk::eq(blk, b'!');
            let cont = blk::range(blk, 0x80, 0xBF);
            let lead = blk::range(blk, 0xC0, 0xFF) & valid;
            let (mut am, mut dm, mut um, mut wm) = (up | low, dig, up, up | low | dig | us | carry_w);
            carry_w = 0;
            let mut cfm = 0u64;
            let mut l = lead;
            while l != 0 {
                let i = l.trailing_zeros() as usize;
                l &= l - 1;
                let (c, len) = decode(t, base + i);
                let f = tb.fl(c);
                let bit = 1u64 << i;
                cfm |= if f & CF != 0 { bit } else { 0 };
                am |= if f & ALPHA != 0 { bit } else { 0 };
                dm |= if f & DIGIT != 0 { bit } else { 0 };
                um |= if f & UPPER != 0 { bit } else { 0 };
                if f & WORD != 0 {
                    let m = ((1u128 << len) - 1) << i;
                    wm |= m as u64;
                    carry_w |= (m >> 64) as u64;
                }
                if c < 0x800 {
                    dia += (tb.dia[(c >> 6) as usize] >> (c & 63) & 1) as usize;
                }
            }
            wm &= valid;
            self.cfbits.push(cfm);
            chars += (valid & !cont).count_ones() as usize;
            alpha += am.count_ones() as usize;
            digit += dm.count_ones() as usize;
            upper += um.count_ones() as usize;
            wchars += (wm & !cont).count_ones() as usize;
            excl += ex.count_ones() as usize;
            let shifted = (wm << 1) | prev_w;
            let mut st = wm & !shifted;
            let mut en = !wm & shifted & valid;
            prev_w = wm >> 63;
            while st != 0 {
                self.words.push(((base + st.trailing_zeros() as usize) as u32, 0));
                st &= st - 1;
            }
            while en != 0 {
                self.wends.push((base + en.trailing_zeros() as usize) as u32);
                en &= en - 1;
            }
            let mut nm = nl & valid;
            while nm != 0 {
                let i = nm.trailing_zeros() as usize;
                nm &= nm - 1;
                let upto = sp_cum + (sp & ((1u64 << i) - 1)).count_ones() as usize;
                end_line(last_char(t, base + i), upto - sp_line0, &mut nlines, &mut tok_all, &mut tok_end, &mut short);
                sp_line0 = upto;
            }
            sp_cum += (sp & valid).count_ones() as usize;
        }
        if self.wends.len() < self.words.len() {
            self.wends.push(n_b as u32);
        }
        for (w, &e) in self.words.iter_mut().zip(self.wends.iter()) {
            w.1 = e;
        }
        if n_b > 0 {
            end_line(last_char(t, n_b), sp_cum - sp_line0, &mut nlines, &mut tok_all, &mut tok_end, &mut short);
        }
        let n = self.words.len();
        if n == 0 || chars == 0 {
            return Err("empty");
        }
        let c = &p.c;
        if c.length && n < p.min_words {
            return Err("too short");
        }
        if n > if c.length { p.max_words } else { config::HARD_MAX_WORDS } {
            return Err("too long");
        }
        let nf = n as f64;
        if c.non_prose && ((alpha as f64 / chars as f64) < c.min_alpha || digit as f64 / chars as f64 > c.max_digit) {
            return Err("non-prose characters");
        }
        if c.capitalisation && upper as f64 / alpha.max(1) as f64 > c.max_upper {
            return Err("capitalisation noise");
        }
        let mean_word = wchars as f64 / nf;
        if c.word_length && !(c.min_mean_word <= mean_word && mean_word <= c.max_mean_word) {
            return Err("word length outlier");
        }
        lap!(5);
        // intern raw words -> casefolded ids
        // tables keep the capacity of the largest document seen; a huge sparse table makes every probe of a
        // small document a cache miss, so re-size them to this document
        let wcap = (2 * n).next_power_of_two().max(16);
        let wshift = 64 - wcap.trailing_zeros();
        let wmask = wcap - 1;
        self.wslots.clear();
        self.wslots.resize(wcap, Slot::default());
        self.uniq.clear();
        self.cfarena.clear();
        self.ids.clear();
        self.unsafe_words.clear();
        let mut stop = 0usize;
        const HI: u64 = 0x8080_8080_8080_8080;
        for &(s, e) in &self.words {
            let w = &t[s as usize..e as usize];
            let len = w.len();
            let (ra, rb) = key16p(tp, s as usize, len);
            let mut uns = false;
            // casefold key: ASCII words up to 16 bytes are lowered in registers, the rest go through a buffer
            let (a, b, cl, slow) = if len <= 16 && (ra | rb) & HI == 0 {
                (lower8(ra), lower8(rb), len as u32, false)
            } else if len <= 16 && !any_bits(&self.cfbits, s as usize, e as usize) {
                (lower8s(ra), lower8s(rb), len as u32, false)
            } else {
                self.cfbuf.clear();
                uns = tb.casefold_into(w, &mut self.cfbuf);
                let (a, b) = key16(&self.cfbuf);
                (a, b, self.cfbuf.len() as u32, true)
            };
            let h = mix(a, b, cl);
            let (uniq, cfa, cfbuf) = (&self.uniq, &self.cfarena, &self.cfbuf);
            // open addressing; the slot holds the key itself (one cache line per probe), id 0 = empty, else id + 1
            let mut slot = (h >> wshift) as usize;
            let found = loop {
                let sl = unsafe { self.wslots.get_unchecked(slot) };
                if sl.id == 0 {
                    break None;
                }
                if sl.a == a && sl.b == b && sl.len == cl {
                    let id = sl.id - 1;
                    if cl <= 16 || {
                        let u = unsafe { uniq.get_unchecked(id as usize) };
                        &cfa[u.off as usize..(u.off + cl) as usize] == &cfbuf[..]
                    } {
                        break Some(id);
                    }
                }
                slot = (slot + 1) & wmask;
            };
            let id = match found {
                Some(id) => id,
                None => {
                    let off = if cl > 16 {
                        let o = self.cfarena.len();
                        self.cfarena.extend_from_slice(&self.cfbuf);
                        o
                    } else {
                        0
                    };
                    let st = cl <= 16 && tb.is_stop(a, b, cl);
                    let id = self.uniq.len() as u32;
                    self.uniq.push(Uniq { off: off as u32, raw: u32::MAX, raw_len: 0, mcount: 0, stop: st });
                    self.wslots[slot] = Slot { a, b, len: cl, id: id + 1 };
                    id
                }
            };
            let u = unsafe { self.uniq.get_unchecked_mut(id as usize) };
            stop += u.stop as usize;
            if uns {
                self.unsafe_words.push((s, e));
            } else {
                if u.raw == u32::MAX {
                    u.raw = s;
                    u.raw_len = e - s;
                }
                u.mcount += 1;
            }
            let _ = slow;
            self.ids.push(id);
        }
        lap!(6);
        #[cfg(feature = "prof")]
        {
            prof::cnt(0, n as u64);
            prof::cnt(1, self.uniq.len() as u64);
        }
        if c.function_words && (stop as f64 / nf) < c.min_stop {
            return Err("few function words");
        }
        let (mut top, mut dup) = (0.0f64, 0.0f64);
        if n >= 3 && c.repetition {
            // open addressing, linear probing, Fibonacci hashing; key + 1 so that 0 marks an empty slot
            let cap = (2 * (n - 2)).next_power_of_two().max(16);
            let shift = 64 - cap.trailing_zeros();
            let mask = cap - 1;
            self.tkeys.clear();
            self.tkeys.resize(cap, 0);
            self.tcnt.resize(cap.max(self.tcnt.len()), 0);
            let (keys, cnt) = (&mut self.tkeys[..], &mut self.tcnt[..]);
            let (mut mx, mut singles) = (0u32, 0usize);
            let ids = &self.ids;
            for k in 0..n - 2 {
                let key = (((ids[k] as u64) << 32) | ((ids[k + 1] as u64) << 16) | ids[k + 2] as u64) + 1;
                let mut h = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> shift) as usize;
                let v = loop {
                    let kk = unsafe { *keys.get_unchecked(h) };
                    if kk == key {
                        let c = unsafe { cnt.get_unchecked_mut(h) };
                        *c += 1;
                        break *c;
                    }
                    if kk == 0 {
                        unsafe {
                            *keys.get_unchecked_mut(h) = key;
                            *cnt.get_unchecked_mut(h) = 1;
                        }
                        break 1;
                    }
                    h = (h + 1) & mask;
                };
                match v {
                    1 => singles += 1,
                    2 => singles -= 1,
                    _ => {}
                }
                mx = mx.max(v);
            }
            let d = (n - 2) - singles;
            top = (mx as usize * 3) as f64 / nf;
            dup = d as f64 / (n - 2).max(1) as f64;
        }
        if top > c.max_top3gram || dup > c.max_dup3gram {
            return Err("repetition");
        }
        lap!(7);
        let end_punct = tok_end as f64 / tok_all.max(1) as f64;
        let short_lines = short as f64 / nlines as f64;
        if c.fragmented_lines && !p.list_ok && (end_punct < c.min_end_punct || short_lines > c.max_short_lines) {
            return Err("fragmented lines");
        }
        if c.fragmented_lines && p.list_ok && (end_punct < c.min_end_punct_list || short_lines > c.max_short_lines_list) {
            return Err("fragmented lines");
        }
        if c.exclamation && (100 * excl) as f64 / nf > c.max_excl_per_100_words {
            return Err("exclamation noise");
        }
        if !(c.serbian_markers || c.archaic) {
            return if c.diacritics && (100 * dia) as f64 / nf < c.min_diacritics_per_100_words {
                Err("missing diacritics")
            } else {
                Ok(n)
            };
        }
        let (mut sr, mut hr, mut ar) = (0usize, 0usize, 0usize);
        #[cfg(feature = "prof")]
        prof::cnt(3, self.uniq.len() as u64);
        for u in &self.uniq {
            if u.mcount == 0 {
                continue;
            }
            let m = tb.markers(&t[u.raw as usize..(u.raw + u.raw_len) as usize]);
            let c = u.mcount as usize;
            sr += if m & M_SR != 0 { c } else { 0 };
            hr += if m & M_HR != 0 { c } else { 0 };
            ar += if m & M_AR != 0 { c } else { 0 };
        }
        for &(s, e) in &self.unsafe_words {
            let m = tb.markers(&t[s as usize..e as usize]);
            sr += (m & M_SR != 0) as usize;
            hr += (m & M_HR != 0) as usize;
            ar += (m & M_AR != 0) as usize;
        }
        lap!(8);
        if c.serbian_markers && sr >= c.serbian_min && (sr as f64) > hr as f64 * c.serbian_vs_croatian {
            return Err("serbian markers");
        }
        if c.archaic && ar >= c.archaic_min && (ar as f64) > nf * c.archaic_per_word {
            return Err("archaic orthography");
        }
        if c.diacritics && (100 * dia) as f64 / nf < c.min_diacritics_per_100_words {
            return Err("missing diacritics");
        }
        Ok(n)
    }
}


/// json.dumps(str, ensure_ascii=False) body (without quotes).
fn escape_json(s: &[u8], o: &mut Vec<u8>) {
    let n = s.len();
    o.reserve(n + n / 8 + 16);
    let mut run = 0usize;
    let mut tail = [0u8; 64];
    for k in 0..(n + 63) / 64 {
        let base = k * 64;
        let (blk, valid): (&[u8; 64], u64) = if base + 64 <= n {
            (s[base..base + 64].try_into().unwrap(), !0)
        } else {
            tail[..n - base].copy_from_slice(&s[base..]);
            (&tail, (1u64 << (n - base)) - 1)
        };
        let mut m = (blk::range(blk, 0, 0x1f) | blk::eq(blk, b'"') | blk::eq(blk, b'\\')) & valid;
        while m != 0 {
            let i = base + m.trailing_zeros() as usize;
            m &= m - 1;
            let c = s[i];
            o.extend_from_slice(&s[run..i]);
            match c {
                b'"' => o.extend_from_slice(b"\\\""),
                b'\\' => o.extend_from_slice(b"\\\\"),
                b'\n' => o.extend_from_slice(b"\\n"),
                b'\r' => o.extend_from_slice(b"\\r"),
                b'\t' => o.extend_from_slice(b"\\t"),
                0x08 => o.extend_from_slice(b"\\b"),
                0x0c => o.extend_from_slice(b"\\f"),
                _ => {
                    const H: &[u8; 16] = b"0123456789abcdef";
                    o.extend_from_slice(b"\\u00");
                    o.push(H[(c >> 4) as usize]);
                    o.push(H[(c & 15) as usize]);
                }
            }
            run = i + 1;
        }
    }
    o.extend_from_slice(&s[run..]);
}

fn hexval(c: u8) -> u32 {
    match c {
        b'0'..=b'9' => (c - b'0') as u32,
        b'a'..=b'f' => (c - b'a' + 10) as u32,
        b'A'..=b'F' => (c - b'A' + 10) as u32,
        _ => panic!("bad \\u escape"),
    }
}

/// Decode the JSON string starting after its opening quote at s[i]; append to o; return index after closing quote.
fn json_string(s: &[u8], mut i: usize, o: &mut Vec<u8>) -> usize {
    loop {
        let p = memchr::memchr2(b'"', b'\\', &s[i..]).expect("unterminated JSON string") + i;
        o.extend_from_slice(&s[i..p]);
        if s[p] == b'"' {
            return p + 1;
        }
        let e = s[p + 1];
        i = p + 2;
        match e {
            b'"' => o.push(b'"'),
            b'\\' => o.push(b'\\'),
            b'/' => o.push(b'/'),
            b'b' => o.push(8),
            b'f' => o.push(12),
            b'n' => o.push(b'\n'),
            b'r' => o.push(b'\r'),
            b't' => o.push(b'\t'),
            b'u' => {
                let u = |k: usize| (hexval(s[k]) << 12) | (hexval(s[k + 1]) << 8) | (hexval(s[k + 2]) << 4) | hexval(s[k + 3]);
                let mut c = u(i);
                i += 4;
                if (0xD800..0xDC00).contains(&c) {
                    assert!(s[i] == b'\\' && s[i + 1] == b'u', "lone surrogate in input (outside the contract)");
                    let lo = u(i + 2);
                    assert!((0xDC00..0xE000).contains(&lo), "lone surrogate in input (outside the contract)");
                    c = 0x10000 + ((c - 0xD800) << 10) + (lo - 0xDC00);
                    i += 6;
                } else {
                    assert!(!(0xDC00..0xE000).contains(&c), "lone surrogate in input (outside the contract)");
                }
                push_char(o, c);
            }
            _ => panic!("bad JSON escape"),
        }
    }
}

#[inline]
fn skip_ws(s: &[u8], mut i: usize) -> usize {
    while i < s.len() && matches!(s[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

/// Skip one JSON value (not a string we need).
fn skip_value(s: &[u8], mut i: usize, tmp: &mut Vec<u8>) -> usize {
    match s[i] {
        b'"' => {
            tmp.clear();
            json_string(s, i + 1, tmp)
        }
        b'{' | b'[' => {
            let mut depth = 0i32;
            loop {
                match s[i] {
                    b'"' => {
                        tmp.clear();
                        i = json_string(s, i + 1, tmp);
                        continue;
                    }
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => {
                        depth -= 1;
                        if depth == 0 {
                            return i + 1;
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
        }
        _ => {
            while i < s.len() && !matches!(s[i], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
                i += 1;
            }
            i
        }
    }
}

/// Extract the "text" member of one JSON object line into o.
fn parse_line(s: &[u8], o: &mut Vec<u8>, key: &mut Vec<u8>) {
    let mut i = skip_ws(s, 0);
    assert!(s[i] == b'{', "JSON object expected");
    i += 1;
    let mut found = false;
    loop {
        i = skip_ws(s, i);
        if s[i] == b'}' {
            break;
        }
        assert!(s[i] == b'"', "JSON key expected");
        key.clear();
        i = json_string(s, i + 1, key);
        i = skip_ws(s, i);
        assert!(s[i] == b':');
        i = skip_ws(s, i + 1);
        if key.as_slice() == b"text" {
            assert!(s[i] == b'"', "\"text\" must be a string");
            o.clear();
            i = json_string(s, i + 1, o);
            found = true;
        } else {
            i = skip_value(s, i, key);
        }
        i = skip_ws(s, i);
        if s[i] == b',' {
            i += 1;
        }
    }
    assert!(found, "no \"text\" member");
}

/// Judge sc.text and append its decision line to out.
fn emit(tb: &Tables, p: &Params, sc: &mut Scratch, out: &mut Vec<u8>) {
    match sc.judge(tb, p) {
        Err(r) => {
            out.extend_from_slice(b"{\"r\": \"");
            out.extend_from_slice(r.as_bytes());
            out.extend_from_slice(b"\"}\n");
        }
        Ok(n) => {
            out.extend_from_slice(b"{\"w\": ");
            out.extend_from_slice(n.to_string().as_bytes());
            out.extend_from_slice(b", \"t\": \"");
            escape_json(&sc.t, out);
            out.extend_from_slice(b"\"}\n");
        }
    }
    lap!(9);
}

fn process_chunk(tb: &Tables, p: &Params, sc: &mut Scratch, chunk: &[u8], out: &mut Vec<u8>) {
    simdutf8::basic::from_utf8(chunk).expect("input is not valid UTF-8");
    let mut key = Vec::new();
    #[cfg(feature = "prof")]
    prof::start();
    for line in chunk.split(|&c| c == b'\n') {
        if line.iter().all(|c| matches!(c, b' ' | b'\t' | b'\r' | b'\x0b' | b'\x0c' | b'\x1c'..=b'\x1f')) {
            continue;
        }
        let mut text = std::mem::take(&mut sc.text);
        parse_line(line, &mut text, &mut key);
        sc.text = text;
        lap!(0);
        emit(tb, p, sc, out);
    }
}

/// Run f(chunk index, scratch, output) for chunks 0..n on `scratch.len()` threads (work-stealing by atomic counter);
/// outputs come back in chunk order.
fn run_chunks<F>(n: usize, scratch: &mut [Scratch], outs: &mut Vec<Vec<u8>>, f: F)
where
    F: Fn(usize, &mut Scratch, &mut Vec<u8>) + Sync,
{
    outs.resize_with(n.max(outs.len()), Vec::new);
    for o in outs.iter_mut() {
        o.clear();
    }
    if scratch.len() == 1 || n <= 1 {
        for c in 0..n {
            f(c, &mut scratch[0], &mut outs[c]);
        }
        return;
    }
    let next = AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Vec<u8>>> = outs.drain(..).map(std::sync::Mutex::new).collect();
    std::thread::scope(|s| {
        for sc in scratch.iter_mut() {
            let (next, slots, f) = (&next, &slots, &f);
            s.spawn(move || loop {
                let c = next.fetch_add(1, Ordering::Relaxed);
                if c >= n {
                    break;
                }
                let mut o = slots[c].lock().unwrap();
                f(c, sc, &mut o);
            });
        }
    });
    *outs = slots.into_iter().map(|m| m.into_inner().unwrap()).collect();
}

fn run_jsonl(tb: &Tables, p: &Params, scratch: &mut [Scratch], out: &mut impl Write) {
    let mut stdin = std::io::stdin().lock();
    const BLOCK: usize = 32 << 20;
    let sub = if scratch.len() == 1 { BLOCK } else { 1 << 20 };
    let mut want = BLOCK;
    let mut buf: Vec<u8> = Vec::with_capacity(BLOCK + (4 << 20));
    let mut outs: Vec<Vec<u8>> = Vec::new();
    let mut eof = false;
    while !eof {
        while buf.len() < want {
            let old = buf.len();
            buf.resize(old + (4 << 20), 0);
            let r = stdin.read(&mut buf[old..]).expect("read stdin");
            buf.truncate(old + r);
            if r == 0 {
                eof = true;
                break;
            }
        }
        let cut = if eof { buf.len() } else { memchr::memrchr(b'\n', &buf).map_or(0, |x| x + 1) };
        if cut == 0 && !eof {
            want *= 2; // one line longer than the block: read more
            continue;
        }
        want = BLOCK;
        let data = &buf[..cut];
        let mut bounds = vec![0usize];
        while *bounds.last().unwrap() < data.len() {
            let s = *bounds.last().unwrap();
            let e = if s + sub >= data.len() {
                data.len()
            } else {
                memchr::memchr(b'\n', &data[s + sub..]).map_or(data.len(), |x| s + sub + x + 1)
            };
            bounds.push(e);
        }
        let n = bounds.len() - 1;
        run_chunks(n, scratch, &mut outs, |c, sc, o| process_chunk(tb, p, sc, &data[bounds[c]..bounds[c + 1]], o));
        for o in &outs[..n] {
            out.write_all(o).expect("write stdout");
        }
        buf.drain(..cut);
    }
}

/// --parquet: read the "text" column of each file directly (row-group by row-group), output identical to piping
/// `make_sample.py FILE LIMIT SKIP` into the JSONL mode.
#[cfg(feature = "parquet")]
fn run_parquet(tb: &Tables, p: &Params, scratch: &mut [Scratch], out: &mut impl Write, files: &[String], skip: usize, limit: usize) {
    use parquet::column::reader::ColumnReader;
    use parquet::file::reader::{FileReader, SerializedFileReader};
    let mut outs: Vec<Vec<u8>> = Vec::new();
    let (mut seen, mut done) = (0usize, 0usize);
    for path in files {
        let reader = SerializedFileReader::new(std::fs::File::open(path).expect("open parquet")).expect("parquet");
        let md = reader.metadata();
        let schema = md.file_metadata().schema_descr();
        let ci = (0..schema.num_columns()).find(|&i| schema.column(i).path().string() == "text").expect("no text column");
        for rg in 0..md.num_row_groups() {
            if done >= limit {
                return;
            }
            let nrows = md.row_group(rg).num_rows() as usize;
            if seen + nrows <= skip {
                seen += nrows;
                continue;
            }
            let mut values = Vec::with_capacity(nrows);
            let mut def = Vec::with_capacity(nrows);
            match reader.get_row_group(rg).unwrap().get_column_reader(ci).unwrap() {
                ColumnReader::ByteArrayColumnReader(mut r) => {
                    let mut got = 0;
                    while got < nrows {
                        let (recs, _, _) = r.read_records(nrows - got, Some(&mut def), None, &mut values).unwrap();
                        if recs == 0 {
                            break;
                        }
                        got += recs;
                    }
                }
                _ => panic!("\"text\" is not a byte array column"),
            }
            assert_eq!(values.len(), nrows, "null or missing text values (outside the contract)");
            let lo = skip.saturating_sub(seen);
            let hi = nrows.min(lo + (limit - done));
            seen += nrows;
            done += hi - lo;
            let texts = &values[lo..hi];
            let per = if scratch.len() == 1 { texts.len().max(1) } else { 64 };
            let n = (texts.len() + per - 1) / per;
            run_chunks(n, scratch, &mut outs, |c, sc, o| {
                #[cfg(feature = "prof")]
                prof::start();
                for v in &texts[c * per..((c + 1) * per).min(texts.len())] {
                    let d = v.data();
                    simdutf8::basic::from_utf8(d).expect("text is not valid UTF-8");
                    sc.text.clear();
                    sc.text.extend_from_slice(d);
                    lap!(0);
                    emit(tb, p, sc, o);
                }
            });
            for o in &outs[..n] {
                out.write_all(o).expect("write stdout");
            }
        }
    }
}

fn tables(cfg: &Config) -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    let t = T.get_or_init(|| Tables::new(cfg));
    if std::env::var_os("JUDGE_DEBUG").is_some() {
        eprintln!("patterns: {}, anchors: {}", t.ac_kind.len(), t.anchors.len());
    }
    t
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    // the config file first, so that the flags below override it
    let mut cfg = Config::default();
    for k in 1..args.len() {
        match args[k].as_str() {
            "--config" => {
                let f = args.get(k + 1).expect("--config FILE");
                cfg = Config::load(f).unwrap_or_else(|e| {
                    eprintln!("config: {e}");
                    std::process::exit(2)
                });
            }
            "--print-config" => {
                print!("{}", Config::default().to_toml());
                return;
            }
            _ => {}
        }
    }
    let mut p = Params { list_ok: cfg.list_ok, min_words: cfg.min_words, max_words: cfg.max_words, c: cfg };
    let mut threads = 1usize;
    let (mut skip, mut limit, mut parquet) = (0usize, usize::MAX, Vec::<String>::new());
    let mut k = 1;
    while k < args.len() {
        match args[k].as_str() {
            "--list-ok" => p.list_ok = true,
            "--threads" => {
                k += 1;
                threads = args[k].parse().expect("--threads N");
            }
            "--min-words" => {
                k += 1;
                p.min_words = args[k].parse().expect("--min-words N");
            }
            "--max-words" => {
                k += 1;
                p.max_words = args[k].parse().expect("--max-words N");
            }
            "--skip" => {
                k += 1;
                skip = args[k].parse().expect("--skip N");
            }
            "--limit" => {
                k += 1;
                limit = args[k].parse().expect("--limit N");
            }
            "--config" => k += 1,
            "--parquet" => {
                while k + 1 < args.len() && !args[k + 1].starts_with("--") {
                    k += 1;
                    parquet.push(args[k].clone());
                }
            }
            a => panic!("unknown argument {a}"),
        }
        k += 1;
    }
    assert!(threads >= 1 && p.max_words < 65536, "trigram ids are packed in 16 bits");
    let tb = tables(&p.c);
    let mut scratch: Vec<Scratch> = (0..threads).map(|_| Scratch::default()).collect();
    let mut stdout = std::io::BufWriter::with_capacity(1 << 22, std::io::stdout().lock());
    if parquet.is_empty() {
        run_jsonl(tb, &p, &mut scratch, &mut stdout);
    } else {
        #[cfg(feature = "parquet")]
        run_parquet(tb, &p, &mut scratch, &mut stdout, &parquet, skip, limit);
        #[cfg(not(feature = "parquet"))]
        panic!("built without the parquet feature");
    }
    stdout.flush().expect("flush");
    #[cfg(feature = "prof")]
    prof::dump();
}

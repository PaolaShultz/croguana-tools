//! Runtime configuration (judge.toml): rule switches, thresholds, character sets and word lists.
//!
//! Every key is optional; a missing key keeps the built-in default, and the built-in defaults reproduce the Python
//! reference byte for byte. `--print-config` writes the full default file. The parser reads the TOML subset the file
//! needs (sections, `key = true/false/number/"string"/'string'/["list", ...]`, `#` comments) with no dependencies;
//! unknown keys and wrong types are errors, so a typo never silently does nothing.

use std::collections::BTreeMap;

#[derive(Clone, Debug)]
enum Val {
    Bool(bool),
    Num(f64, bool), // value, written as an integer
    Str(String),
    List(Vec<String>),
}

pub struct Config {
    // [clean]
    pub strip_placeholders: bool,
    pub junk_lines: bool,
    pub junk_email: bool,
    pub junk_contains: Vec<String>,
    pub junk_line_start: Vec<String>,
    pub junk_before_number: Vec<String>,
    pub junk_ignore: Vec<String>,
    pub dedup_lines: bool,
    // [markers]
    pub serbian: Vec<String>,
    pub croatian: Vec<String>,
    pub archaic_words: Vec<String>,
    pub markers_ignore: Vec<String>,
    // [rules]
    pub cyrillic: bool,
    pub length: bool,
    pub non_prose: bool,
    pub capitalisation: bool,
    pub word_length: bool,
    pub function_words: bool,
    pub repetition: bool,
    pub fragmented_lines: bool,
    pub exclamation: bool,
    pub serbian_markers: bool,
    pub archaic: bool,
    pub diacritics: bool,
    // [limits]
    pub list_ok: bool,
    pub min_words: usize,
    pub max_words: usize,
    pub min_alpha: f64,
    pub max_digit: f64,
    pub max_upper: f64,
    pub min_mean_word: f64,
    pub max_mean_word: f64,
    pub min_stop: f64,
    pub max_top3gram: f64,
    pub max_dup3gram: f64,
    pub min_end_punct: f64,
    pub max_short_lines: f64,
    pub min_end_punct_list: f64,
    pub max_short_lines_list: f64,
    pub max_excl_per_100_words: f64,
    pub serbian_min: usize,
    pub serbian_vs_croatian: f64,
    pub archaic_min: usize,
    pub archaic_per_word: f64,
    pub min_diacritics_per_100_words: f64,
    // [chars]
    pub cyrillic_chars: String,
    pub cyrillic_ignore: String,
    pub diacritic_chars: String,
    pub diacritic_ignore: String,
    pub end_punct: String,
    pub stop_words: Vec<String>,
    pub stop_words_add: Vec<String>,
    pub stop_words_ignore: Vec<String>,
}

/// built-in junk literals of one kind (gen/junk.txt: L contains, A line start, D followed by a digit)
fn junk_kind(k: &str) -> Vec<String> {
    crate::JUNK.lines().filter_map(|l| l.split_once('\t')).filter(|(a, _)| *a == k).map(|(_, b)| b.to_string()).collect()
}

/// built-in marker words of one list as patterns (gen/markers.txt: E word, P word*, C *word*)
fn marker_list(name: &str) -> Vec<String> {
    crate::MARKERS
        .lines()
        .filter_map(|l| {
            let v: Vec<&str> = l.split('\t').collect();
            (v[0] == name).then(|| match v[1] {
                "E" => v[2].to_string(),
                "P" => format!("{}*", v[2]),
                "C" => format!("*{}*", v[2]),
                k => panic!("marker kind {k}"),
            })
        })
        .collect()
}

fn hexchars(s: &str) -> String {
    s.lines().map(|l| char::from_u32(u32::from_str_radix(l.trim(), 16).unwrap()).unwrap()).collect()
}

impl Default for Config {
    fn default() -> Self {
        Config {
            strip_placeholders: true,
            junk_lines: true,
            junk_email: crate::JUNK.lines().any(|l| l == "EMAIL"),
            junk_contains: junk_kind("L"),
            junk_line_start: junk_kind("A"),
            junk_before_number: junk_kind("D"),
            junk_ignore: Vec::new(),
            dedup_lines: true,
            serbian: marker_list("SERBIAN"),
            croatian: marker_list("CROATIAN"),
            archaic_words: marker_list("ARCHAIC"),
            markers_ignore: Vec::new(),
            cyrillic: true,
            length: true,
            non_prose: true,
            capitalisation: true,
            word_length: true,
            function_words: true,
            repetition: true,
            fragmented_lines: true,
            exclamation: true,
            serbian_markers: true,
            archaic: true,
            diacritics: true,
            list_ok: false,
            min_words: 100,
            max_words: 60000,
            min_alpha: 0.72,
            max_digit: 0.08,
            max_upper: 0.12,
            min_mean_word: 3.6,
            max_mean_word: 8.5,
            min_stop: 0.12,
            max_top3gram: 0.12,
            max_dup3gram: 0.25,
            min_end_punct: 0.7,
            max_short_lines: 0.5,
            min_end_punct_list: 0.5,
            max_short_lines_list: 0.7,
            max_excl_per_100_words: 2.0,
            serbian_min: 2,
            serbian_vs_croatian: 0.5,
            archaic_min: 6,
            archaic_per_word: 0.004,
            min_diacritics_per_100_words: 7.0,
            cyrillic_chars: hexchars(crate::CYRILLIC),
            cyrillic_ignore: String::new(),
            diacritic_chars: hexchars(crate::DIACRITIC),
            diacritic_ignore: String::new(),
            end_punct: ".!?:\"\u{201d}\u{bb})\u{2026}".to_string(),
            stop_words: crate::STOP_TXT.split_whitespace().map(String::from).collect(),
            stop_words_add: Vec::new(),
            stop_words_ignore: Vec::new(),
        }
    }
}

/// Max words is capped because trigram ids are packed in 16 bits.
pub const HARD_MAX_WORDS: usize = 65535;

impl Config {
    pub fn load(path: &str) -> Result<Config, String> {
        let src = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let mut c = Config::default();
        c.apply(&src).map_err(|e| format!("{path}: {e}"))?;
        Ok(c)
    }

    fn apply(&mut self, src: &str) -> Result<(), String> {
        let kv = parse(src)?;
        for (k, (line, v)) in kv {
            self.set(&k, v).map_err(|e| format!("line {line}: {k}: {e}"))?;
        }
        if self.max_words > HARD_MAX_WORDS {
            return Err(format!("limits.max_words must be <= {HARD_MAX_WORDS} (trigram ids are 16-bit)"));
        }
        for s in self.junk_contains.iter().chain(&self.junk_line_start).chain(&self.junk_before_number) {
            if s.is_empty() || s.contains('\n') {
                return Err("junk phrases must be non-empty single lines".into());
            }
        }
        for (_, l) in self.marker_lists() {
            for m in l {
                let core = m.strip_prefix('*').and_then(|x| x.strip_suffix('*')).or(m.strip_suffix('*')).unwrap_or(m);
                if core.is_empty() || core.contains('*') {
                    return Err(format!("marker {m:?}: use word, word* (prefix) or *part* (contains)"));
                }
                if m.starts_with('*') && core.chars().count() > 8 {
                    return Err(format!("marker {m:?}: a *contains* part is at most 8 characters"));
                }
            }
        }
        Ok(())
    }

    fn set(&mut self, key: &str, v: Val) -> Result<(), String> {
        macro_rules! b {
            ($f:ident) => {
                self.$f = match v { Val::Bool(x) => x, _ => return Err("expected true or false".into()) }
            };
        }
        macro_rules! f {
            ($f:ident) => {
                self.$f = match v { Val::Num(x, _) => x, _ => return Err("expected a number".into()) }
            };
        }
        macro_rules! u {
            ($f:ident) => {
                self.$f = match v {
                    Val::Num(x, true) if x >= 0.0 => x as usize,
                    _ => return Err("expected a non-negative integer".into()),
                }
            };
        }
        macro_rules! s {
            ($f:ident) => {
                self.$f = match v { Val::Str(x) => x, _ => return Err("expected a string".into()) }
            };
        }
        macro_rules! l {
            ($f:ident) => {
                self.$f = match v { Val::List(x) => x, _ => return Err("expected a list of strings".into()) }
            };
        }
        match key {
            "clean.strip_placeholders" => b!(strip_placeholders),
            "clean.junk_lines" => b!(junk_lines),
            "clean.junk_email" => b!(junk_email),
            "clean.junk_contains" => l!(junk_contains),
            "clean.junk_line_start" => l!(junk_line_start),
            "clean.junk_before_number" => l!(junk_before_number),
            "clean.junk_ignore" => l!(junk_ignore),
            "markers.serbian" => l!(serbian),
            "markers.croatian" => l!(croatian),
            "markers.archaic" => l!(archaic_words),
            "markers.ignore" => l!(markers_ignore),
            "clean.dedup_lines" => b!(dedup_lines),
            "rules.cyrillic" => b!(cyrillic),
            "rules.length" => b!(length),
            "rules.non_prose" => b!(non_prose),
            "rules.capitalisation" => b!(capitalisation),
            "rules.word_length" => b!(word_length),
            "rules.function_words" => b!(function_words),
            "rules.repetition" => b!(repetition),
            "rules.fragmented_lines" => b!(fragmented_lines),
            "rules.exclamation" => b!(exclamation),
            "rules.serbian_markers" => b!(serbian_markers),
            "rules.archaic" => b!(archaic),
            "rules.diacritics" => b!(diacritics),
            "limits.list_ok" => b!(list_ok),
            "limits.min_words" => u!(min_words),
            "limits.max_words" => u!(max_words),
            "limits.min_alpha" => f!(min_alpha),
            "limits.max_digit" => f!(max_digit),
            "limits.max_upper" => f!(max_upper),
            "limits.min_mean_word" => f!(min_mean_word),
            "limits.max_mean_word" => f!(max_mean_word),
            "limits.min_stop" => f!(min_stop),
            "limits.max_top3gram" => f!(max_top3gram),
            "limits.max_dup3gram" => f!(max_dup3gram),
            "limits.min_end_punct" => f!(min_end_punct),
            "limits.max_short_lines" => f!(max_short_lines),
            "limits.min_end_punct_list" => f!(min_end_punct_list),
            "limits.max_short_lines_list" => f!(max_short_lines_list),
            "limits.max_excl_per_100_words" => f!(max_excl_per_100_words),
            "limits.serbian_min" => u!(serbian_min),
            "limits.serbian_vs_croatian" => f!(serbian_vs_croatian),
            "limits.archaic_min" => u!(archaic_min),
            "limits.archaic_per_word" => f!(archaic_per_word),
            "limits.min_diacritics_per_100_words" => f!(min_diacritics_per_100_words),
            "chars.cyrillic_chars" => s!(cyrillic_chars),
            "chars.cyrillic_ignore" => s!(cyrillic_ignore),
            "chars.diacritic_chars" => s!(diacritic_chars),
            "chars.diacritic_ignore" => s!(diacritic_ignore),
            "chars.end_punct" => s!(end_punct),
            "chars.stop_words" => l!(stop_words),
            "chars.stop_words_add" => l!(stop_words_add),
            "chars.stop_words_ignore" => l!(stop_words_ignore),
            _ => return Err("unknown key (see --print-config)".into()),
        }
        Ok(())
    }

    /// Effective junk phrases (kind L / A / D) after junk_ignore; empty when junk_lines is off.
    pub fn junk_lists(&self) -> Vec<(&'static str, Vec<&str>)> {
        if !self.junk_lines {
            return Vec::new();
        }
        let ig = &self.junk_ignore;
        vec![
            ("L", keep(&self.junk_contains, ig)),
            ("A", keep(&self.junk_line_start, ig)),
            ("D", keep(&self.junk_before_number, ig)),
        ]
    }
    /// The three marker lists after markers.ignore, as (name, patterns).
    pub fn marker_lists(&self) -> Vec<(&'static str, Vec<&str>)> {
        let ig = &self.markers_ignore;
        vec![("serbian", keep(&self.serbian, ig)), ("croatian", keep(&self.croatian, ig)), ("archaic", keep(&self.archaic_words, ig))]
    }

    /// Effective character sets / word list after the *_ignore / *_add overrides.
    pub fn cyrillic_set(&self) -> Vec<char> {
        minus(&self.cyrillic_chars, &self.cyrillic_ignore)
    }
    pub fn diacritic_set(&self) -> Vec<char> {
        minus(&self.diacritic_chars, &self.diacritic_ignore)
    }
    pub fn stop_set(&self) -> Vec<String> {
        let mut v: Vec<String> = Vec::new();
        for w in self.stop_words.iter().chain(&self.stop_words_add) {
            if !self.stop_words_ignore.contains(w) && !v.contains(w) {
                v.push(w.clone());
            }
        }
        v
    }

    pub fn to_toml(&self) -> String {
        let mut o = String::new();
        o.push_str(
            "# judge-rs-fast configuration. Use with --config FILE. Every key is optional: a missing key keeps the\n\
             # built-in default, and the defaults below reproduce the Python reference (curated-v2 candidates.judge)\n\
             # byte for byte. Command-line flags (--list-ok, --min-words, --max-words) override the file.\n\
             # Output reasons: empty, cyrillic, too short, too long, non-prose characters, capitalisation noise,\n\
             # word length outlier, few function words, repetition, fragmented lines, exclamation noise,\n\
             # serbian markers, archaic orthography, missing diacritics.\n\n",
        );
        o.push_str("[clean]   # text cleaning before the rules\n");
        kb(&mut o, "strip_placeholders", self.strip_placeholders, "remove __WORD__ tokens");
        kb(&mut o, "junk_lines", self.junk_lines, "drop boilerplate lines (master switch for the junk_* keys)");
        kb(&mut o, "junk_email", self.junk_email, "lines containing an e-mail address");
        kl(&mut o, "junk_contains", &self.junk_contains, "drop a line containing any of these (case-insensitive)");
        kl(&mut o, "junk_line_start", &self.junk_line_start, "drop a line starting with any of these");
        kl(&mut o, "junk_before_number", &self.junk_before_number, "drop a line where one is followed by a digit");
        kl(&mut o, "junk_ignore", &self.junk_ignore, "phrases removed from the three lists above without rewriting them");
        kb(&mut o, "dedup_lines", self.dedup_lines, "drop exact repeated lines (case-insensitive)");
        o.push_str("\n[rules]   # true = the rule can reject a document; 'empty' is always on\n");
        kb(&mut o, "cyrillic", self.cyrillic, "any char of chars.cyrillic_chars rejects the document");
        kb(&mut o, "length", self.length, "min_words / max_words (off: max stays capped at 65535)");
        kb(&mut o, "non_prose", self.non_prose, "min_alpha / max_digit");
        kb(&mut o, "capitalisation", self.capitalisation, "max_upper");
        kb(&mut o, "word_length", self.word_length, "min_mean_word / max_mean_word");
        kb(&mut o, "function_words", self.function_words, "min_stop (share of words in chars.stop_words)");
        kb(&mut o, "repetition", self.repetition, "max_top3gram / max_dup3gram");
        kb(&mut o, "fragmented_lines", self.fragmented_lines, "end punctuation and short lines");
        kb(&mut o, "exclamation", self.exclamation, "max_excl_per_100_words");
        kb(&mut o, "serbian_markers", self.serbian_markers, "Serbian vs Croatian marker words");
        kb(&mut o, "archaic", self.archaic, "archaic orthography markers");
        kb(&mut o, "diacritics", self.diacritics, "min_diacritics_per_100_words");
        o.push_str(
            "\n[markers]   # whole words, case-insensitive: \"word\" exact, \"word*\" prefix, \"*part*\" contains (part <= 8 chars)\n",
        );
        kl(&mut o, "serbian", &self.serbian, "Serbian / ekavian words (rules.serbian_markers)");
        kl(&mut o, "croatian", &self.croatian, "Croatian counterparts, the other side of the serbian_vs_croatian ratio");
        kl(&mut o, "archaic", &self.archaic_words, "pre-1960s 'ie' spellings (rules.archaic)");
        kl(&mut o, "ignore", &self.markers_ignore, "patterns removed from the three lists without rewriting them");
        o.push_str("\n[limits]\n");
        kb(&mut o, "list_ok", self.list_ok, "use the *_list values for fragmented_lines (same as --list-ok)");
        ku(&mut o, "min_words", self.min_words, "words = \\w+ runs after cleaning");
        ku(&mut o, "max_words", self.max_words, "at most 65535");
        kf(&mut o, "min_alpha", self.min_alpha, "letters / chars");
        kf(&mut o, "max_digit", self.max_digit, "digits / chars");
        kf(&mut o, "max_upper", self.max_upper, "upper-case / letters");
        kf(&mut o, "min_mean_word", self.min_mean_word, "mean word length in chars");
        kf(&mut o, "max_mean_word", self.max_mean_word, "");
        kf(&mut o, "min_stop", self.min_stop, "stop words / words");
        kf(&mut o, "max_top3gram", self.max_top3gram, "3 x count of the most common word trigram / words");
        kf(&mut o, "max_dup3gram", self.max_dup3gram, "trigrams occurring more than once / trigrams");
        kf(&mut o, "min_end_punct", self.min_end_punct, "share of words on lines ending in chars.end_punct");
        kf(&mut o, "max_short_lines", self.max_short_lines, "share of lines with < 5 words");
        kf(&mut o, "min_end_punct_list", self.min_end_punct_list, "the same two when list_ok");
        kf(&mut o, "max_short_lines_list", self.max_short_lines_list, "");
        kf(&mut o, "max_excl_per_100_words", self.max_excl_per_100_words, "'!' per 100 words");
        ku(&mut o, "serbian_min", self.serbian_min, "reject if serbian >= this and serbian > croatian x ratio");
        kf(&mut o, "serbian_vs_croatian", self.serbian_vs_croatian, "");
        ku(&mut o, "archaic_min", self.archaic_min, "reject if archaic >= this and archaic > words x ratio");
        kf(&mut o, "archaic_per_word", self.archaic_per_word, "");
        kf(&mut o, "min_diacritics_per_100_words", self.min_diacritics_per_100_words, "chars of chars.diacritic_chars per 100 words");
        o.push_str("\n[chars]   # sets are strings of characters; *_ignore removes chars from the set without rewriting it\n");
        ks(&mut o, "cyrillic_chars", &self.cyrillic_chars, "any chars in U+0080-U+07FF (e.g. add Greek)");
        ks(&mut o, "cyrillic_ignore", &self.cyrillic_ignore, "");
        ks(&mut o, "diacritic_chars", &self.diacritic_chars, "any chars in U+0080-U+07FF");
        ks(&mut o, "diacritic_ignore", &self.diacritic_ignore, "");
        ks(&mut o, "end_punct", &self.end_punct, "a line ending in one of these counts as finished");
        kl(&mut o, "stop_words", &self.stop_words, "function words, compared casefolded, at most 16 bytes each");
        kl(&mut o, "stop_words_add", &self.stop_words_add, "");
        kl(&mut o, "stop_words_ignore", &self.stop_words_ignore, "");
        o
    }
}

fn keep<'a>(v: &'a [String], ignore: &[String]) -> Vec<&'a str> {
    v.iter().filter(|x| !ignore.contains(x)).map(|x| x.as_str()).collect()
}

fn minus(set: &str, ign: &str) -> Vec<char> {
    let mut v: Vec<char> = set.chars().filter(|c| !ign.contains(*c)).collect();
    v.sort();
    v.dedup();
    v
}

fn comment(o: &mut String, c: &str) {
    if !c.is_empty() {
        o.push_str("   # ");
        o.push_str(c);
    }
    o.push('\n');
}
fn kb(o: &mut String, k: &str, v: bool, c: &str) {
    o.push_str(&format!("{k} = {v}"));
    comment(o, c);
}
fn ku(o: &mut String, k: &str, v: usize, c: &str) {
    o.push_str(&format!("{k} = {v}"));
    comment(o, c);
}
fn kf(o: &mut String, k: &str, v: f64, c: &str) {
    o.push_str(&format!("{k} = {v:?}"));
    comment(o, c);
}
fn quote(s: &str) -> String {
    let mut q = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' => q.push_str("\\\""),
            '\\' => q.push_str("\\\\"),
            '\n' => q.push_str("\\n"),
            '\t' => q.push_str("\\t"),
            c if (c as u32) < 0x20 || c == '\u{7f}' => q.push_str(&format!("\\u{:04X}", c as u32)),
            c => q.push(c),
        }
    }
    q.push('"');
    q
}
fn ks(o: &mut String, k: &str, v: &str, c: &str) {
    o.push_str(&format!("{k} = {}", quote(v)));
    comment(o, c);
}
fn kl(o: &mut String, k: &str, v: &[String], c: &str) {
    if v.len() <= 8 {
        o.push_str(&format!("{k} = [{}]", v.iter().map(|s| quote(s)).collect::<Vec<_>>().join(", ")));
        comment(o, c);
        return;
    }
    o.push_str(&format!("{k} = ["));
    comment(o, c);
    for chunk in v.chunks(12) {
        o.push_str("  ");
        o.push_str(&chunk.iter().map(|s| quote(s)).collect::<Vec<_>>().join(", "));
        o.push_str(",\n");
    }
    o.push_str("]\n");
}

// ---- minimal TOML-subset parser ----

struct P {
    s: Vec<char>,
    i: usize,
    line: usize,
}

impl P {
    fn peek(&self) -> Option<char> {
        self.s.get(self.i).copied()
    }
    fn bump(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.i += 1;
        if c == '\n' {
            self.line += 1;
        }
        Some(c)
    }
    /// spaces and tabs; with nl also newlines and comments
    fn skip(&mut self, nl: bool) {
        while let Some(c) = self.peek() {
            match c {
                ' ' | '\t' | '\r' => {
                    self.bump();
                }
                '\n' if nl => {
                    self.bump();
                }
                '#' if nl => {
                    while self.peek().is_some_and(|c| c != '\n') {
                        self.bump();
                    }
                }
                _ => break,
            }
        }
    }
    fn err<T>(&self, m: &str) -> Result<T, String> {
        Err(format!("line {}: {m}", self.line))
    }
    fn bare(&mut self) -> String {
        let mut k = String::new();
        while let Some(c) = self.peek() {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                k.push(c);
                self.bump();
            } else {
                break;
            }
        }
        k
    }
    fn string(&mut self) -> Result<String, String> {
        let q = self.bump().unwrap();
        let mut o = String::new();
        loop {
            match self.bump() {
                None | Some('\n') => return self.err("unterminated string"),
                Some(c) if c == q => return Ok(o),
                Some('\\') if q == '"' => {
                    let e = self.bump();
                    match e {
                        Some('"') => o.push('"'),
                        Some('\\') => o.push('\\'),
                        Some('n') => o.push('\n'),
                        Some('t') => o.push('\t'),
                        Some('r') => o.push('\r'),
                        Some(u @ ('u' | 'U')) => {
                            let n = if u == 'u' { 4 } else { 8 };
                            let h: String = (0..n).filter_map(|_| self.bump()).collect();
                            match u32::from_str_radix(&h, 16).ok().and_then(char::from_u32) {
                                Some(c) => o.push(c),
                                None => return self.err("bad \\u escape"),
                            }
                        }
                        _ => return self.err("unknown escape"),
                    }
                }
                Some(c) => o.push(c),
            }
        }
    }
    fn value(&mut self) -> Result<Val, String> {
        match self.peek() {
            Some('"') | Some('\'') => Ok(Val::Str(self.string()?)),
            Some('[') => {
                self.bump();
                let mut v = Vec::new();
                loop {
                    self.skip(true);
                    match self.peek() {
                        Some(']') => {
                            self.bump();
                            return Ok(Val::List(v));
                        }
                        Some('"') | Some('\'') => v.push(self.string()?),
                        _ => return self.err("lists hold strings only"),
                    }
                    self.skip(true);
                    match self.peek() {
                        Some(',') => {
                            self.bump();
                        }
                        Some(']') => {}
                        _ => return self.err("expected , or ] in list"),
                    }
                }
            }
            _ => {
                let w = self.bare_value();
                match w.as_str() {
                    "true" => Ok(Val::Bool(true)),
                    "false" => Ok(Val::Bool(false)),
                    _ => {
                        let clean = w.replace('_', "");
                        let int = !clean.contains(['.', 'e', 'E']);
                        match clean.parse::<f64>() {
                            Ok(x) if x.is_finite() => Ok(Val::Num(x, int)),
                            _ => self.err(&format!("bad value '{w}'")),
                        }
                    }
                }
            }
        }
    }
    fn bare_value(&mut self) -> String {
        let mut k = String::new();
        while let Some(c) = self.peek() {
            if c.is_ascii_alphanumeric() || "+-._".contains(c) {
                k.push(c);
                self.bump();
            } else {
                break;
            }
        }
        k
    }
}

fn parse(src: &str) -> Result<BTreeMap<String, (usize, Val)>, String> {
    let mut p = P { s: src.chars().collect(), i: 0, line: 1 };
    let mut out = BTreeMap::new();
    let mut section = String::new();
    loop {
        p.skip(true);
        let Some(c) = p.peek() else { break };
        if c == '[' {
            p.bump();
            p.skip(false);
            section = p.bare();
            p.skip(false);
            if p.bump() != Some(']') || section.is_empty() {
                return p.err("bad [section]");
            }
        } else {
            let line = p.line;
            let k = p.bare();
            if k.is_empty() {
                return p.err(&format!("unexpected '{c}'"));
            }
            p.skip(false);
            if p.bump() != Some('=') {
                return p.err("expected =");
            }
            p.skip(false);
            let v = p.value()?;
            let full = if section.is_empty() { k } else { format!("{section}.{k}") };
            if out.insert(full.clone(), (line, v)).is_some() {
                return Err(format!("line {line}: {full} set twice"));
            }
        }
        p.skip(false);
        match p.peek() {
            None | Some('\n') | Some('#') => {}
            Some(c) => return p.err(&format!("unexpected '{c}' after value")),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip_default() {
        let d = Config::default();
        let mut c = Config::default();
        c.min_words = 1;
        c.stop_words.clear();
        c.apply(&d.to_toml()).unwrap();
        assert_eq!(c.to_toml(), d.to_toml());
    }
    #[test]
    fn errors() {
        assert!(Config::default().apply("[rules]\ncyrilic = false\n").is_err());
        assert!(Config::default().apply("[limits]\nmin_words = 0.5\n").is_err());
        assert!(Config::default().apply("[limits]\nmax_words = 70000\n").is_err());
        assert!(Config::default().apply("[rules]\nlength = \"no\"\n").is_err());
        let mut c = Config::default();
        assert!(c.apply("[chars]\nend_punct = \".!\" # ok\n[rules]\nlength = false\n").is_ok());
        assert_eq!(c.end_punct, ".!");
        assert!(!c.length);
        assert!(Config::default().apply("[markers]\nserbian = [\"*a\"]\n").is_err());
        assert!(Config::default().apply("[markers]\narchaic = [\"*abcdefghi*\"]\n").is_err());
        assert!(Config::default().apply("[markers]\nserbian = [\"a*b\"]\n").is_err());
        assert!(Config::default().apply("[markers]\nserbian = [\"brate\", \"jbg*\", \"*rieč*\"]\n").is_ok());
    }
}

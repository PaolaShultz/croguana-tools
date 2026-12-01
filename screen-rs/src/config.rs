//! Runtime configuration (screen.toml, `--config FILE`). Every key is optional; a missing key keeps the built-in
//! default, and the defaults reproduce the Python reference (pack_v85.py screen / neardup.py) exactly. Unknown keys
//! and wrong types are errors, so a typo never silently does nothing. Command-line flags override the file;
//! `--print-config` prints the effective configuration as a loadable TOML file.

use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Config {
    /// item JSONL files ({"id","text"}); ids must be unique over all files
    pub items: Vec<String>,
    /// flag a document for an item when hits / item_grams >= threshold
    pub threshold: f64,
    /// also list every (document, item) with containment >= report in a separate "report" map (0 = off)
    pub report: f64,
    /// shingle size in words
    pub n: usize,
    /// items with fewer distinct shingles are not judged
    pub min_grams: usize,
    /// lowercase before splitting into words (Python str.lower)
    pub lowercase: bool,
    /// '\w+' = the exact Python re.U \w+ (generated tables); anything else = a Rust `regex` pattern
    pub word_pattern: String,
    /// streams (file name without .jsonl.gz) starting with one of these are skipped
    pub skip_prefixes: Vec<String>,
    /// worker threads (0 = all cores)
    pub threads: usize,
    /// files decompressed concurrently
    pub readers: usize,
    /// "best": [item, containment] with the highest containment per document; "all": [[item, c], ...] for every
    /// item >= threshold, highest first
    pub output: String,
    /// per-stream threshold overrides, e.g. "full-hr-ovh-math" = 0.6
    pub stream_threshold: BTreeMap<String, f64>,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            items: vec!["items.jsonl".into()],
            threshold: 0.5,
            report: 0.0,
            n: 5,
            min_grams: 8,
            lowercase: true,
            word_pattern: r"\w+".into(),
            skip_prefixes: vec!["full-en-".into(), "mid-en-".into()],
            threads: 4,
            readers: 2,
            output: "best".into(),
            stream_threshold: BTreeMap::new(),
        }
    }
}

fn q(s: &str) -> String {
    serde_json::to_string(s).unwrap() // a JSON string is a valid TOML basic string
}

fn ql(v: &[String]) -> String {
    format!("[{}]", v.iter().map(|s| q(s)).collect::<Vec<_>>().join(", "))
}

fn f(x: f64) -> String {
    crate::tok::py_float(x)
}

impl Config {
    pub fn load(path: &str) -> Result<Config, String> {
        let src = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let c: Config = toml::from_str(&src).map_err(|e| format!("{path}: {e}"))?;
        Ok(c)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n == 0 {
            return Err("n must be >= 1".into());
        }
        if self.items.is_empty() {
            return Err("items: at least one file".into());
        }
        if !(self.output == "best" || self.output == "all") {
            return Err(format!("output must be \"best\" or \"all\", not {:?}", self.output));
        }
        for (k, v) in std::iter::once(("threshold", &self.threshold))
            .chain(std::iter::once(("report", &self.report)))
            .chain(self.stream_threshold.iter().map(|(k, v)| (k.as_str(), v)))
        {
            if !(0.0..=1.0).contains(v) {
                return Err(format!("{k}: threshold must be in [0, 1]"));
            }
        }
        if self.threshold == 0.0 {
            return Err("threshold must be > 0".into());
        }
        Ok(())
    }

    pub fn threshold_for(&self, stream: &str) -> f64 {
        *self.stream_threshold.get(stream).unwrap_or(&self.threshold)
    }

    /// the effective configuration as a commented TOML file (also the source of screen.example.toml)
    pub fn to_toml(&self) -> String {
        let mut s = String::new();
        s += "# screen-rs configuration. Use with --config FILE. Every key is optional: a missing key keeps the\n";
        s += "# built-in default, and the defaults reproduce the Python reference (pack_v85.py screen, neardup.py)\n";
        s += "# exactly. Command-line flags override the file; --print-config prints the effective configuration.\n\n";
        s += &format!("items = {}   # item JSONL files {{\"id\",\"text\"}} (tools/export_items.py); ids unique over all files\n", ql(&self.items));
        s += &format!("threshold = {}   # flag a document when hits / item_grams >= threshold\n", f(self.threshold));
        s += &format!("report = {}   # also list every (document, item) >= report under \"report\" (0 = off)\n", f(self.report));
        s += &format!("n = {}   # shingle size in words\n", self.n);
        s += &format!("min_grams = {}   # items with fewer distinct shingles are not judged\n", self.min_grams);
        s += &format!("lowercase = {}   # Python str.lower() before the word split\n", self.lowercase);
        let wp = if self.word_pattern.contains('\'') || self.word_pattern.contains('\n') { q(&self.word_pattern) } else { format!("'{}'", self.word_pattern) };
        s += &format!("word_pattern = {wp}   # '\\w+' = exact Python re.U \\w+; anything else = a Rust regex\n");
        s += &format!("skip_prefixes = {}   # skip streams (file name without .jsonl.gz) with these prefixes\n", ql(&self.skip_prefixes));
        s += &format!("threads = {}   # worker threads (0 = all cores)\n", self.threads);
        s += &format!("readers = {}   # files decompressed concurrently\n", self.readers);
        s += &format!("output = {}   # \"best\": [item, c] per document; \"all\": [[item, c], ...] every item >= threshold\n", q(&self.output));
        s += "\n[stream_threshold]   # per-stream threshold overrides, e.g. \"full-hr-ovh-math\" = 0.6\n";
        for (k, v) in &self.stream_threshold {
            s += &format!("{} = {}\n", q(k), f(*v));
        }
        s
    }
}

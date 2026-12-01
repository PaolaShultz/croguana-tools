//! Words and shingles, identical to Python's `re.findall(r'\w+', text.lower())` (Python 3.11, Unicode 14) by default.
//!
//! The default path does not use Rust's own Unicode tables: `regex`'s `\w` (Alphabetic + marks + Nd + Pc + Join_Control)
//! and `str::to_lowercase` differ from Python on combining marks, superscript digits, connector punctuation and the
//! Unicode version. Instead `src/tables.rs` is generated from Python itself (tools/gen_tables.py): the `\w` code
//! points, every `str.lower()` mapping, and the two properties of Python's final-sigma rule. A custom
//! `word_pattern` (anything other than `\w+`) uses the `regex` crate with Rust semantics instead.
//!
//! Output: the lowercased words written into one buffer separated by a single space, plus word spans, so a shingle of
//! n words is one contiguous slice `buf[start[i]..end[i+n-1]]`, exactly the string Python hashes.

use crate::tables::{LOWER, SIGMA_CASED, SIGMA_IGN, WORD};
use regex::Regex;

fn in_ranges(t: &[(u32, u32)], c: u32) -> bool {
    match t.binary_search_by(|&(a, b)| {
        if b < c {
            std::cmp::Ordering::Less
        } else if a > c {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    }) {
        Ok(_) => true,
        Err(_) => false,
    }
}

pub struct Tok {
    lower: bool,
    custom: Option<Regex>,
    word_bmp: Vec<u64>, // bitmap of WORD for U+0000..U+FFFF
}

/// Python `\w` for one character (re.U): str.isalnum() or '_', from the generated table.
#[inline]
fn is_word_ascii(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

impl Tok {
    pub fn new(lower: bool, word_pattern: &str) -> Result<Tok, String> {
        let custom = if word_pattern == r"\w+" {
            None
        } else {
            Some(Regex::new(word_pattern).map_err(|e| format!("word_pattern: {e}"))?)
        };
        let mut word_bmp = vec![0u64; 1024];
        for &(a, b) in WORD.iter() {
            for c in a..=b.min(0xFFFF) {
                word_bmp[(c >> 6) as usize] |= 1 << (c & 63);
            }
        }
        Ok(Tok { lower, custom, word_bmp })
    }

    #[inline]
    fn is_word(&self, c: char) -> bool {
        let u = c as u32;
        if u <= 0xFFFF {
            self.word_bmp[(u >> 6) as usize] >> (u & 63) & 1 == 1
        } else {
            in_ranges(&WORD, u)
        }
    }

    /// Python's final-sigma decision for the U+03A3 at byte offset `pos` of `text` (CPython handle_capital_sigma).
    fn final_sigma(text: &str, pos: usize) -> bool {
        let cased = |c: char| in_ranges(&SIGMA_CASED, c as u32);
        let ign = |c: char| in_ranges(&SIGMA_IGN, c as u32);
        let before = text[..pos].chars().rev().find(|&c| !ign(c));
        match before {
            Some(c) if cased(c) => {}
            _ => return false,
        }
        let after = text[pos + 'Σ'.len_utf8()..].chars().find(|&c| !ign(c));
        match after {
            None => true,
            Some(c) => !cased(c),
        }
    }

    /// Python `text.lower()` (only used for a custom word pattern; the default path lowercases inline).
    pub fn lower_string(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        for (i, c) in text.char_indices() {
            self.lower_char(text, i, c, |x| out.push(x));
        }
        out
    }

    #[inline]
    fn lower_char(&self, text: &str, pos: usize, c: char, mut f: impl FnMut(char)) {
        if !self.lower {
            f(c);
        } else if c.is_ascii() {
            f(c.to_ascii_lowercase());
        } else if c == 'Σ' {
            f(if Self::final_sigma(text, pos) { 'ς' } else { 'σ' });
        } else {
            match LOWER.binary_search_by_key(&(c as u32), |&(k, _)| k) {
                Ok(i) => LOWER[i].1.chars().for_each(f),
                Err(_) => f(c),
            }
        }
    }

    /// Fill `buf` with the lowercased words separated by one space and `spans` with each word's byte range.
    pub fn words(&self, text: &str, buf: &mut String, spans: &mut Vec<(u32, u32)>) {
        buf.clear();
        spans.clear();
        if let Some(re) = &self.custom {
            let low;
            let t: &str = if self.lower {
                low = self.lower_string(text);
                &low
            } else {
                text
            };
            for m in re.find_iter(t) {
                if !spans.is_empty() {
                    buf.push(' ');
                }
                let s = buf.len() as u32;
                buf.push_str(m.as_str());
                spans.push((s, buf.len() as u32));
            }
            return;
        }
        let mut in_word = false;
        let mut start = 0u32;
        let bytes = text.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            if b < 0x80 {
                // ASCII fast path
                if is_word_ascii(b) {
                    if !in_word {
                        if !buf.is_empty() {
                            buf.push(' ');
                        }
                        start = buf.len() as u32;
                        in_word = true;
                    }
                    buf.push(if self.lower { b.to_ascii_lowercase() } else { b } as char);
                } else if in_word {
                    spans.push((start, buf.len() as u32));
                    in_word = false;
                }
                i += 1;
                continue;
            }
            let c = text[i..].chars().next().unwrap();
            let mut st = (in_word, start);
            self.lower_char(text, i, c, |x| {
                if self.is_word(x) {
                    if !st.0 {
                        if !buf.is_empty() {
                            buf.push(' ');
                        }
                        st.1 = buf.len() as u32;
                        st.0 = true;
                    }
                    buf.push(x);
                } else if st.0 {
                    spans.push((st.1, buf.len() as u32));
                    st.0 = false;
                }
            });
            (in_word, start) = st;
            i += c.len_utf8();
        }
        if in_word {
            spans.push((start, buf.len() as u32));
        }
    }
}

/// xxh3_64 of each n-word shingle (Python: xxhash.xxh3_64_intdigest(' '.join(w[i:i+n]))), with repeats.
pub fn for_each_gram(buf: &str, spans: &[(u32, u32)], n: usize, mut f: impl FnMut(u64)) {
    if spans.len() < n {
        return;
    }
    for i in 0..=spans.len() - n {
        let s = &buf.as_bytes()[spans[i].0 as usize..spans[i + n - 1].1 as usize];
        f(xxhash_rust::xxh3::xxh3_64(s));
    }
}

/// Python round(x, 3) (correctly rounded, half-even on the exact binary value), as the f64 Python would print.
pub fn round3(x: f64) -> f64 {
    format!("{x:.3}").parse().unwrap()
}

/// Python repr() of a float in [0, 1e16) as json.dumps writes it.
pub fn py_float(x: f64) -> String {
    let s = format!("{x}");
    if s.contains('.') || s.contains('e') || s.contains("inf") || s.contains("NaN") {
        s
    } else {
        s + ".0"
    }
}

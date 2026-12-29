//! Byte-level BPE tokenizer built from GGUF metadata (`tokenizer.ggml.*`).
//!
//! Behaviour follows llama.cpp's `llama-vocab.cpp` (MIT, commit 5c28615b8) for the `gpt2` model
//! with the `qwen35` / `qwen4` pre-tokenizers: special tokens are split out of the raw text
//! first (longest first), each remaining fragment is pre-tokenized into words, every word is
//! byte-encoded (GPT-2 mapping) and merged with BPE by merge rank (leftmost on ties). With
//! `ignore_merges` (`qwen4`) a word that is already a vocabulary entry becomes one token.

pub mod chat;
mod pretok;
mod unicode;
mod unicode_tables;

use std::collections::{BinaryHeap, HashMap};

use rustico_gguf::{GgufHeader, Value};

pub use chat::{ChatTemplate, ChatTemplateError};
pub use pretok::{split_qwen35, split_tekken_num3};

pub type TokenId = u32;

#[derive(Debug, thiserror::Error)]
pub enum TokenizerError {
    #[error("missing metadata key {0}")]
    Missing(&'static str),
    #[error("invalid metadata {key}: {msg}")]
    Invalid { key: &'static str, msg: String },
    #[error("unsupported tokenizer model {model:?} / pre-tokenizer {pre:?}")]
    Unsupported { model: String, pre: String },
}

type Result<T> = std::result::Result<T, TokenizerError>;

/// `tokenizer.ggml.token_type` values (llama.cpp `llama_token_type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenType {
    Undefined,
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

impl TokenType {
    fn from_i64(v: i64) -> Self {
        match v {
            1 => Self::Normal,
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            _ => Self::Undefined,
        }
    }
    /// Matched in raw text before pre-tokenization.
    fn is_special(self) -> bool {
        matches!(self, Self::Control | Self::UserDefined | Self::Unknown)
    }
    /// Only matched / printed when special tokens are enabled.
    fn needs_parse_special(self) -> bool {
        matches!(self, Self::Control | Self::Unknown)
    }
}

/// Pre-tokenizer selected by `tokenizer.ggml.pre` (or SentencePiece for `model == "llama"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreTokenizer {
    Qwen35,
    TekkenNum3,
    LlamaSpm,
}

pub struct Tokenizer {
    tokens: Vec<String>,
    types: Vec<TokenType>,
    scores: Vec<f32>,
    token_to_id: HashMap<String, TokenId>,
    /// Interned merge-part strings → id, and (left, right) ids → merge rank.
    part_id: HashMap<String, u32>,
    ranks: HashMap<(u32, u32), u32>,
    /// Special tokens, longest text first.
    special: Vec<TokenId>,
    pre: PreTokenizer,
    ignore_merges: bool,
    add_space_prefix: bool,
    byte_tokens: [Option<TokenId>; 256],
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    pub bos: Option<TokenId>,
    pub eos: Option<TokenId>,
    pub pad: Option<TokenId>,
    pub add_bos: bool,
    pub add_eos: bool,
    /// End-of-generation tokens, sorted.
    eog: Vec<TokenId>,
}

/// Token texts llama.cpp treats as end of generation whatever the metadata says
/// (`llama_vocab::impl::load`, `src/llama-vocab.cpp`, MIT; architecture-specific cases left out).
const EOG_TEXTS: &[&str] = &[
    "<|eot_id|>",
    "<|eot|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "[EOS]",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>",
    "[e~[",
    "<|ifm|im_end|>",
];

const K_MODEL: &str = "tokenizer.ggml.model";
const K_PRE: &str = "tokenizer.ggml.pre";
const K_TOKENS: &str = "tokenizer.ggml.tokens";
const K_TYPES: &str = "tokenizer.ggml.token_type";
const K_MERGES: &str = "tokenizer.ggml.merges";
const K_SCORES: &str = "tokenizer.ggml.scores";

impl Tokenizer {
    pub fn from_gguf(h: &GgufHeader) -> Result<Self> {
        let model = h.get_str(K_MODEL).ok_or(TokenizerError::Missing(K_MODEL))?;
        let pre = h.get_str(K_PRE).unwrap_or("default");
        let (pre_kind, ignore_merges) = match (model, pre) {
            (
                "gpt2",
                "qwen35" | "qwen2" | "llama-bpe" | "llama3" | "deepseek-llm" | "deepseek-v3"
                | "default",
            ) => (PreTokenizer::Qwen35, false),
            ("gpt2", "qwen4" | "inkling2") => (PreTokenizer::Qwen35, true),
            ("gpt2", "tekken-num3") => (PreTokenizer::TekkenNum3, true),
            ("llama", _) => (PreTokenizer::LlamaSpm, false),
            _ => {
                return Err(TokenizerError::Unsupported {
                    model: model.into(),
                    pre: pre.into(),
                });
            }
        };
        let str_array = |key: &'static str| -> Result<Vec<String>> {
            let a = h
                .get(key)
                .and_then(Value::as_array)
                .ok_or(TokenizerError::Missing(key))?
                .1;
            a.iter()
                .map(|v| {
                    v.as_str()
                        .map(str::to_owned)
                        .ok_or(TokenizerError::Invalid {
                            key,
                            msg: "expected strings".into(),
                        })
                })
                .collect()
        };
        let tokens = str_array(K_TOKENS)?;
        let types: Vec<TokenType> = match h.get(K_TYPES).and_then(Value::as_array).map(|a| a.1) {
            Some(a) if a.len() == tokens.len() => a
                .iter()
                .map(|v| v.as_i64().map(TokenType::from_i64))
                .collect::<Option<_>>()
                .ok_or(TokenizerError::Invalid {
                    key: K_TYPES,
                    msg: "expected integers".into(),
                })?,
            Some(a) => {
                return Err(TokenizerError::Invalid {
                    key: K_TYPES,
                    msg: format!("{} entries for {} tokens", a.len(), tokens.len()),
                });
            }
            None => vec![TokenType::Normal; tokens.len()],
        };
        let mut byte_tokens = [None; 256];
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            // llama.cpp keeps the last id for duplicate texts.
            token_to_id.insert(t.clone(), i as TokenId);
            if types[i] == TokenType::Byte
                && let Some(b) = t
                    .strip_prefix("<0x")
                    .and_then(|s| s.strip_suffix('>'))
                    .and_then(|hx| u8::from_str_radix(hx, 16).ok())
            {
                byte_tokens[b as usize] = Some(i as TokenId);
            }
        }

        let mut scores = Vec::new();
        let mut part_id: HashMap<String, u32> = HashMap::new();
        let mut ranks = HashMap::new();
        if pre_kind == PreTokenizer::LlamaSpm {
            if let Some(a) = h.get(K_SCORES).and_then(Value::as_array).map(|a| a.1) {
                scores = a
                    .iter()
                    .map(|v| v.as_f64().map(|x| x as f32))
                    .collect::<Option<_>>()
                    .ok_or(TokenizerError::Invalid {
                        key: K_SCORES,
                        msg: "expected floats".into(),
                    })?;
            }
            if scores.len() != tokens.len() {
                scores.resize(tokens.len(), 0.0);
            }
        } else {
            let merges = str_array(K_MERGES)?;
            ranks.reserve(merges.len());
            for (rank, m) in merges.iter().enumerate() {
                // llama.cpp splits at the first space after byte 0; malformed entries never match.
                let Some(sp) = m.bytes().skip(1).position(|b| b == b' ').map(|p| p + 1) else {
                    continue;
                };
                let mut intern = |s: &str| {
                    let n = part_id.len() as u32;
                    *part_id.entry(s.to_owned()).or_insert(n)
                };
                let (l, r) = (intern(&m[..sp]), intern(&m[sp + 1..]));
                ranks.entry((l, r)).or_insert(rank as u32);
            }
        }

        let mut special: Vec<TokenId> = (0..tokens.len() as TokenId)
            .filter(|&i| types[i as usize].is_special() && !tokens[i as usize].is_empty())
            .collect();
        special.sort_by_key(|&i| std::cmp::Reverse(tokens[i as usize].len()));

        let id = |key: &'static str| -> Result<Option<TokenId>> {
            match h.get_u64(key) {
                Some(v) if (v as usize) < tokens.len() => Ok(Some(v as TokenId)),
                Some(v) => Err(TokenizerError::Invalid {
                    key,
                    msg: format!("token id {v} out of range"),
                }),
                None => Ok(None),
            }
        };
        let byte_to_char = unicode::byte_to_char_table();
        let eos = id("tokenizer.ggml.eos_token_id")?;
        let mut eog: Vec<TokenId> = EOG_TEXTS
            .iter()
            .filter_map(|t| token_to_id.get(*t).copied())
            .collect();
        eog.extend(eos);
        eog.extend(id("tokenizer.ggml.eot_token_id")?);
        eog.extend(id("tokenizer.ggml.eom_token_id")?);
        eog.sort_unstable();
        eog.dedup();
        Ok(Self {
            bos: id("tokenizer.ggml.bos_token_id")?,
            eos,
            eog,
            pad: id("tokenizer.ggml.padding_token_id")?,
            add_bos: h.get_bool("tokenizer.ggml.add_bos_token").unwrap_or(false),
            add_eos: h.get_bool("tokenizer.ggml.add_eos_token").unwrap_or(false),
            char_to_byte: byte_to_char
                .iter()
                .enumerate()
                .map(|(b, &c)| (c, b as u8))
                .collect(),
            byte_to_char,
            tokens,
            types,
            scores,
            token_to_id,
            part_id,
            ranks,
            special,
            pre: pre_kind,
            ignore_merges,
            add_space_prefix: h
                .get_bool("tokenizer.ggml.add_space_prefix")
                .unwrap_or(pre_kind == PreTokenizer::LlamaSpm),
            byte_tokens,
        })
    }

    pub fn n_vocab(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_text(&self, id: TokenId) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    pub fn token_type(&self, id: TokenId) -> Option<TokenType> {
        self.types.get(id as usize).copied()
    }

    /// Whether generation stops at `id` (EOS, EOT, EOM or an end-of-turn token).
    pub fn is_eog(&self, id: TokenId) -> bool {
        self.eog.binary_search(&id).is_ok()
    }

    pub fn token_id(&self, text: &str) -> Option<TokenId> {
        self.token_to_id.get(text).copied()
    }

    /// Tokenizes `text`. `add_special` adds BOS/EOS as the model asks; `parse_special` lets
    /// control tokens written in the text (e.g. `<|im_start|>`) become their token.
    pub fn encode(&self, text: &str, add_special: bool, parse_special: bool) -> Vec<TokenId> {
        let mut out = Vec::new();
        if add_special && self.add_bos {
            out.extend(self.bos);
        }
        for frag in self.partition_special(text, parse_special) {
            match frag {
                Fragment::Token(t) => out.push(t),
                Fragment::Text(s) => self.encode_fragment(s, &mut out),
            }
        }
        if add_special && self.add_eos {
            out.extend(self.eos);
        }
        out
    }

    /// Tokenizes `text` as ordinary text: no special token of any kind, not even the user-defined
    /// ones [`encode`](Self::encode) always matches.
    pub fn encode_plain(&self, text: &str) -> Vec<TokenId> {
        let mut out = Vec::new();
        self.encode_fragment(text, &mut out);
        out
    }

    /// The texts of the special tokens, longest first.
    pub fn special_texts(&self) -> impl Iterator<Item = &str> {
        self.special
            .iter()
            .map(|&id| self.tokens[id as usize].as_str())
    }

    /// Bytes of one token (`token_to_piece`); control tokens only when `special`.
    pub fn token_bytes(&self, id: TokenId, special: bool) -> Vec<u8> {
        let (Some(text), Some(ty)) = (self.tokens.get(id as usize), self.token_type(id)) else {
            return Vec::new();
        };
        match ty {
            TokenType::Control | TokenType::Unknown if !special => Vec::new(),
            TokenType::Control | TokenType::Unknown | TokenType::UserDefined => {
                text.as_bytes().to_vec()
            }
            TokenType::Normal => {
                if self.pre == PreTokenizer::LlamaSpm {
                    return text.replace('\u{2581}', " ").into_bytes();
                }
                let mut v = Vec::with_capacity(text.len());
                for c in text.chars() {
                    match self.char_to_byte.get(&c) {
                        Some(&b) => v.push(b),
                        None => {
                            // Same marker as llama.cpp's llama_decode_text.
                            let mut buf = [0u8; 4];
                            let hex: String = c
                                .encode_utf8(&mut buf)
                                .bytes()
                                .map(|b| format!("{b:02x}"))
                                .collect();
                            v.extend_from_slice(format!("[UNK_BYTE_0x{hex}{text}]").as_bytes());
                        }
                    }
                }
                v
            }
            TokenType::Byte => text
                .strip_prefix("<0x")
                .and_then(|s| s.strip_suffix('>'))
                .and_then(|h| u8::from_str_radix(h, 16).ok())
                .map(|b| vec![b])
                .unwrap_or_default(),
            TokenType::Unused | TokenType::Undefined => Vec::new(),
        }
    }

    /// Concatenated bytes of `ids` (may end in an incomplete UTF-8 sequence while streaming).
    pub fn decode_bytes(&self, ids: &[TokenId], special: bool) -> Vec<u8> {
        ids.iter()
            .flat_map(|&t| self.token_bytes(t, special))
            .collect()
    }

    /// Decodes to a string, replacing invalid UTF-8.
    pub fn decode(&self, ids: &[TokenId], special: bool) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids, special)).into_owned()
    }

    fn partition_special<'a>(&self, text: &'a str, parse_special: bool) -> Vec<Fragment<'a>> {
        let mut frags = vec![Fragment::Text(text)];
        if text.is_empty() {
            return Vec::new();
        }
        for &id in &self.special {
            if !parse_special && self.types[id as usize].needs_parse_special() {
                continue;
            }
            let pat = self.tokens[id as usize].as_str();
            if !frags
                .iter()
                .any(|f| matches!(f, Fragment::Text(s) if s.contains(pat)))
            {
                continue;
            }
            let mut next = Vec::with_capacity(frags.len() + 2);
            for f in frags {
                let Fragment::Text(mut s) = f else {
                    next.push(f);
                    continue;
                };
                while let Some(p) = s.find(pat) {
                    if p > 0 {
                        next.push(Fragment::Text(&s[..p]));
                    }
                    next.push(Fragment::Token(id));
                    s = &s[p + pat.len()..];
                }
                if !s.is_empty() {
                    next.push(Fragment::Text(s));
                }
            }
            frags = next;
        }
        frags
    }

    fn encode_fragment(&self, text: &str, out: &mut Vec<TokenId>) {
        if self.pre == PreTokenizer::LlamaSpm {
            self.encode_spm(text, out);
            return;
        }
        let words = match self.pre {
            PreTokenizer::Qwen35 => split_qwen35(text),
            PreTokenizer::TekkenNum3 => split_tekken_num3(text),
            PreTokenizer::LlamaSpm => unreachable!(),
        };
        let mut word = String::new();
        let mut bpe = Bpe::default();
        for r in words {
            word.clear();
            for &b in text[r].as_bytes() {
                word.push(self.byte_to_char[b as usize]);
            }
            if self.ignore_merges
                && let Some(&id) = self.token_to_id.get(word.as_str())
            {
                out.push(id);
                continue;
            }
            bpe.run(self, &word);
            for sym in bpe.symbols.iter().filter(|s| s.len > 0) {
                let piece = &word[sym.start..sym.start + sym.len];
                match self.token_to_id.get(piece) {
                    Some(&id) => out.push(id),
                    None => {
                        // Byte fallback: one token per (encoded) byte, skipping missing ones.
                        for b in piece.bytes() {
                            let c = self.byte_to_char[b as usize];
                            if let Some(&id) =
                                self.token_to_id.get(c.encode_utf8(&mut [0; 4]) as &str)
                            {
                                out.push(id);
                            }
                        }
                    }
                }
            }
        }
    }

    fn encode_spm(&self, text: &str, out: &mut Vec<TokenId>) {
        if text.is_empty() {
            return;
        }
        let mut escaped = String::with_capacity(text.len() + 4);
        if self.add_space_prefix {
            escaped.push('\u{2581}');
        }
        for c in text.chars() {
            if c == ' ' {
                escaped.push('\u{2581}');
            } else {
                escaped.push(c);
            }
        }
        let mut symbols = Vec::with_capacity(escaped.len());
        for (start, ch) in escaped.char_indices() {
            let i = symbols.len();
            symbols.push(Symbol {
                start,
                len: ch.len_utf8(),
                prev: i.checked_sub(1),
                next: Some(i + 1),
            });
        }
        if let Some(last) = symbols.last_mut() {
            last.next = None;
        }
        let mut heap: BinaryHeap<SpmBigram> = BinaryHeap::new();
        let try_push = |heap: &mut BinaryHeap<SpmBigram>, syms: &[Symbol], l: usize, r: usize| {
            let (sl, sr) = (&syms[l], &syms[r]);
            if sl.len == 0 || sr.len == 0 {
                return;
            }
            let merged = &escaped[sl.start..sl.start + sl.len + sr.len];
            if let Some(&id) = self.token_to_id.get(merged) {
                heap.push(SpmBigram {
                    left: l,
                    right: r,
                    len: sl.len + sr.len,
                    score: self.scores[id as usize],
                });
            }
        };
        for i in 1..symbols.len() {
            try_push(&mut heap, &symbols, i - 1, i);
        }
        while let Some(b) = heap.pop() {
            let (l, r) = (symbols[b.left], symbols[b.right]);
            if l.len == 0 || r.len == 0 || l.len + r.len != b.len || l.next != Some(b.right) {
                continue;
            }
            symbols[b.left].len += r.len;
            symbols[b.left].next = r.next;
            if let Some(n) = r.next {
                symbols[n].prev = Some(b.left);
            }
            symbols[b.right].len = 0;
            if let Some(p) = l.prev {
                try_push(&mut heap, &symbols, p, b.left);
            }
            if let Some(n) = r.next {
                try_push(&mut heap, &symbols, b.left, n);
            }
        }
        for sym in symbols.iter().filter(|s| s.len > 0) {
            let piece = &escaped[sym.start..sym.start + sym.len];
            if let Some(&id) = self.token_to_id.get(piece) {
                out.push(id);
            } else {
                for &b in piece.as_bytes() {
                    if let Some(id) = self.byte_tokens[b as usize] {
                        out.push(id);
                    }
                }
            }
        }
    }

    fn rank(&self, word: &str, l: &Symbol, r: &Symbol) -> Option<u32> {
        let lid = self.part_id.get(&word[l.start..l.start + l.len])?;
        let rid = self.part_id.get(&word[r.start..r.start + r.len])?;
        self.ranks.get(&(*lid, *rid)).copied()
    }
}

enum Fragment<'a> {
    Text(&'a str),
    Token(TokenId),
}

#[derive(Clone, Copy)]
struct Symbol {
    start: usize,
    len: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

/// Merge candidate; the heap pops the lowest rank, then the leftmost.
#[derive(PartialEq, Eq)]
struct Bigram {
    rank: u32,
    left: usize,
    right: usize,
    size: usize,
}

impl Ord for Bigram {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.rank.cmp(&self.rank).then(o.left.cmp(&self.left))
    }
}
impl PartialOrd for Bigram {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

/// Reusable BPE state for one word (llama.cpp `llm_tokenizer_bpe_session`).
#[derive(Default)]
struct Bpe {
    symbols: Vec<Symbol>,
    queue: BinaryHeap<Bigram>,
}

impl Bpe {
    fn run(&mut self, tok: &Tokenizer, word: &str) {
        self.symbols.clear();
        self.queue.clear();
        let n_chars = word.chars().count();
        for (i, (start, c)) in word.char_indices().enumerate() {
            self.symbols.push(Symbol {
                start,
                len: c.len_utf8(),
                prev: i.checked_sub(1),
                next: (i + 1 < n_chars).then_some(i + 1),
            });
        }
        for i in 1..self.symbols.len() {
            self.add_bigram(tok, word, i - 1, i);
        }
        while let Some(b) = self.queue.pop() {
            let (l, r) = (self.symbols[b.left], self.symbols[b.right]);
            if l.len == 0 || r.len == 0 || l.len + r.len != b.size {
                continue;
            }
            self.symbols[b.left].len += r.len;
            self.symbols[b.right].len = 0;
            self.symbols[b.left].next = r.next;
            if let Some(n) = r.next {
                self.symbols[n].prev = Some(b.left);
            }
            if let Some(p) = l.prev {
                self.add_bigram(tok, word, p, b.left);
            }
            if let Some(n) = r.next {
                self.add_bigram(tok, word, b.left, n);
            }
        }
    }

    fn add_bigram(&mut self, tok: &Tokenizer, word: &str, left: usize, right: usize) {
        let (l, r) = (&self.symbols[left], &self.symbols[right]);
        if let Some(rank) = tok.rank(word, l, r) {
            self.queue.push(Bigram {
                rank,
                left,
                right,
                size: l.len + r.len,
            });
        }
    }
}

/// SentencePiece merge candidate; highest score first, leftmost on ties.
#[derive(PartialEq)]
struct SpmBigram {
    left: usize,
    right: usize,
    len: usize,
    score: f32,
}

impl Eq for SpmBigram {}

impl Ord for SpmBigram {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.left.cmp(&self.left))
    }
}

impl PartialOrd for SpmBigram {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(test)]
mod tests;

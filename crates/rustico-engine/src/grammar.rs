//! Grammar-constrained decoding: a GBNF grammar (llama.cpp's syntax) is compiled into rules over
//! bytes, a set of parse stacks follows the generated text, and before each sampling the tokens
//! whose bytes cannot continue it are removed from the logits.
//!
//! The grammar works on bytes, not on code points: a character class holds byte ranges, a
//! negated class accepts every byte of a multi-byte character, and a non-ASCII literal is its
//! UTF-8 bytes. That is exact for what JSON schemas need and keeps the matcher small; a class that
//! names a non-ASCII character is refused.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use thiserror::Error;

mod json_schema;

pub use json_schema::{gbnf_literal, json_object_gbnf, schema_to_gbnf, schemas_to_gbnf};

#[derive(Debug, Error, PartialEq, Eq)]
pub enum GrammarError {
    #[error("grammar: {0}")]
    Syntax(String),
    #[error("json schema: {0}")]
    Schema(String),
}

fn syn<T>(m: impl Into<String>) -> Result<T, GrammarError> {
    Err(GrammarError::Syntax(m.into()))
}

/// What a rule's alternative is made of.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Sym {
    /// One byte out of these inclusive ranges.
    Class(Vec<(u8, u8)>),
    Rule(usize),
}

/// A compiled grammar: `rules[r][a]` is alternative `a` of rule `r`.
#[derive(Clone, Debug)]
pub struct Grammar {
    rules: Vec<Vec<Vec<Sym>>>,
    root: usize,
}

struct Parser<'a> {
    s: &'a [u8],
    pos: usize,
    names: HashMap<String, usize>,
    defined: Vec<bool>,
    rules: Vec<Vec<Vec<Sym>>>,
}

impl<'a> Parser<'a> {
    fn rule_id(&mut self, name: &str) -> usize {
        if let Some(&i) = self.names.get(name) {
            return i;
        }
        let i = self.rules.len();
        self.rules.push(Vec::new());
        self.defined.push(false);
        self.names.insert(name.to_string(), i);
        i
    }

    fn anon(&mut self, alts: Vec<Vec<Sym>>) -> usize {
        let i = self.rules.len();
        self.rules.push(alts);
        self.defined.push(true);
        i
    }

    fn peek(&self) -> Option<u8> {
        self.s.get(self.pos).copied()
    }

    /// Skips blanks and comments; newlines only when `newline_ok`.
    fn space(&mut self, newline_ok: bool) {
        while let Some(c) = self.peek() {
            match c {
                b' ' | b'\t' => self.pos += 1,
                b'\r' | b'\n' if newline_ok => self.pos += 1,
                b'#' => {
                    while let Some(c) = self.peek() {
                        if c == b'\n' || c == b'\r' {
                            break;
                        }
                        self.pos += 1;
                    }
                }
                _ => break,
            }
        }
    }

    fn name(&mut self) -> Option<String> {
        let st = self.pos;
        while let Some(c) = self.peek() {
            if c.is_ascii_alphanumeric() || c == b'-' || c == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        (self.pos > st).then(|| String::from_utf8_lossy(&self.s[st..self.pos]).into_owned())
    }

    fn hex(&mut self, n: usize) -> Result<u32, GrammarError> {
        let mut v = 0u32;
        for _ in 0..n {
            let Some(c) = self.peek() else {
                return syn("truncated escape");
            };
            let d = (c as char)
                .to_digit(16)
                .ok_or_else(|| GrammarError::Syntax("bad hex digit in escape".into()))?;
            v = v * 16 + d;
            self.pos += 1;
        }
        Ok(v)
    }

    /// One (possibly escaped) character of a literal or a class, as a code point.
    fn char(&mut self) -> Result<u32, GrammarError> {
        let Some(c) = self.peek() else {
            return syn("unexpected end of grammar");
        };
        if c == b'\\' {
            self.pos += 1;
            let Some(e) = self.peek() else {
                return syn("truncated escape");
            };
            self.pos += 1;
            return Ok(match e {
                b'x' => self.hex(2)?,
                b'u' => self.hex(4)?,
                b'U' => self.hex(8)?,
                b'n' => 10,
                b'r' => 13,
                b't' => 9,
                b'\\' | b'"' | b'[' | b']' | b'^' | b'-' => e as u32,
                _ => return syn(format!("unknown escape \\{}", e as char)),
            });
        }
        // a UTF-8 character of the grammar text
        let len = match c {
            0..=0x7f => 1,
            0xc0..=0xdf => 2,
            0xe0..=0xef => 3,
            _ => 4,
        };
        let end = (self.pos + len).min(self.s.len());
        let st = std::str::from_utf8(&self.s[self.pos..end])
            .map_err(|_| GrammarError::Syntax("invalid UTF-8 in grammar".into()))?;
        self.pos = end;
        Ok(st.chars().next().map_or(0, |c| c as u32))
    }

    fn literal(&mut self) -> Result<Vec<Sym>, GrammarError> {
        self.pos += 1; // opening quote
        let mut out = Vec::new();
        loop {
            match self.peek() {
                None => return syn("unterminated literal"),
                Some(b'"') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => {
                    let cp = self.char()?;
                    let ch = char::from_u32(cp)
                        .ok_or_else(|| GrammarError::Syntax("bad code point".into()))?;
                    let mut b = [0u8; 4];
                    for &x in ch.encode_utf8(&mut b).as_bytes() {
                        out.push(Sym::Class(vec![(x, x)]));
                    }
                }
            }
        }
    }

    fn class(&mut self) -> Result<Sym, GrammarError> {
        self.pos += 1; // [
        let neg = self.peek() == Some(b'^');
        if neg {
            self.pos += 1;
        }
        let mut r: Vec<(u8, u8)> = Vec::new();
        loop {
            match self.peek() {
                None => return syn("unterminated character class"),
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    let lo = self.char()?;
                    let mut hi = lo;
                    if self.peek() == Some(b'-') && self.s.get(self.pos + 1) != Some(&b']') {
                        self.pos += 1;
                        hi = self.char()?;
                    }
                    if hi > 0x7f || lo > hi {
                        return syn(
                            "a character class holds ASCII characters only (or a bad range)",
                        );
                    }
                    r.push((lo as u8, hi as u8));
                }
            }
        }
        if neg {
            r.sort_unstable();
            let mut out = Vec::new();
            let mut next = 0u16;
            for (lo, hi) in r {
                if (lo as u16) > next {
                    out.push((next as u8, lo - 1));
                }
                next = next.max(hi as u16 + 1);
            }
            if next <= 255 {
                out.push((next as u8, 255));
            }
            r = out;
        }
        Ok(Sym::Class(r))
    }

    fn number(&mut self) -> Option<usize> {
        let st = self.pos;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.pos += 1;
        }
        std::str::from_utf8(&self.s[st..self.pos])
            .ok()?
            .parse()
            .ok()
    }

    /// `item` repeated as the quantifier says; returns the symbols that stand for it.
    fn repeat(&mut self, item: Vec<Sym>, min: usize, max: Option<usize>) -> Vec<Sym> {
        let one: Sym = if item.len() == 1 {
            item[0].clone()
        } else {
            Sym::Rule(self.anon(vec![item]))
        };
        let mut out: Vec<Sym> = (0..min).map(|_| one.clone()).collect();
        match max {
            None => {
                // star: R ::= one R | empty
                let r = self.anon(Vec::new());
                self.rules[r] = vec![vec![one.clone(), Sym::Rule(r)], vec![]];
                out.push(Sym::Rule(r));
            }
            Some(mx) if mx > min => {
                // (mx - min) nested optionals: R_k ::= one R_{k-1} | empty
                let mut tail: Option<usize> = None;
                for _ in 0..(mx - min) {
                    let mut a = vec![one.clone()];
                    if let Some(t) = tail {
                        a.push(Sym::Rule(t));
                    }
                    tail = Some(self.anon(vec![a, vec![]]));
                }
                out.push(Sym::Rule(tail.expect("at least one")));
            }
            Some(_) => {}
        }
        out
    }

    fn sequence(&mut self, nested: bool) -> Result<Vec<Sym>, GrammarError> {
        let mut seq: Vec<Sym> = Vec::new();
        loop {
            self.space(nested);
            let Some(c) = self.peek() else { break };
            let item: Vec<Sym> = match c {
                b'|' | b')' => break,
                b'\r' | b'\n' => break,
                b'"' => self.literal()?,
                b'[' => vec![self.class()?],
                b'.' => {
                    self.pos += 1;
                    vec![Sym::Class(vec![(0, 255)])]
                }
                b'(' => {
                    self.pos += 1;
                    let alts = self.alternates(true)?;
                    if self.peek() != Some(b')') {
                        return syn("expected )");
                    }
                    self.pos += 1;
                    vec![Sym::Rule(self.anon(alts))]
                }
                _ if c.is_ascii_alphanumeric() || c == b'-' || c == b'_' => {
                    let n = self.name().expect("name starts here");
                    // `name ::=` starts the next rule: the sequence stops before it
                    let save = self.pos;
                    self.space(false);
                    if self.s[self.pos..].starts_with(b"::=") {
                        self.pos = save - n.len();
                        break;
                    }
                    self.pos = save;
                    vec![Sym::Rule(self.rule_id(&n))]
                }
                _ => return syn(format!("unexpected character {:?}", c as char)),
            };
            // quantifier
            let item = match self.peek() {
                Some(b'*') => {
                    self.pos += 1;
                    self.repeat(item, 0, None)
                }
                Some(b'+') => {
                    self.pos += 1;
                    self.repeat(item, 1, None)
                }
                Some(b'?') => {
                    self.pos += 1;
                    self.repeat(item, 0, Some(1))
                }
                Some(b'{') => {
                    self.pos += 1;
                    self.space(false);
                    let min = self
                        .number()
                        .ok_or_else(|| GrammarError::Syntax("bad {m,n}".into()))?;
                    self.space(false);
                    let max = if self.peek() == Some(b',') {
                        self.pos += 1;
                        self.space(false);
                        if self.peek() == Some(b'}') {
                            None
                        } else {
                            Some(
                                self.number()
                                    .ok_or_else(|| GrammarError::Syntax("bad {m,n}".into()))?,
                            )
                        }
                    } else {
                        Some(min)
                    };
                    self.space(false);
                    if self.peek() != Some(b'}') {
                        return syn("expected }");
                    }
                    self.pos += 1;
                    if max.is_some_and(|m| m < min) {
                        return syn("{m,n} with n < m");
                    }
                    self.repeat(item, min, max)
                }
                _ => item,
            };
            seq.extend(item);
        }
        Ok(seq)
    }

    fn alternates(&mut self, nested: bool) -> Result<Vec<Vec<Sym>>, GrammarError> {
        let mut alts = vec![self.sequence(nested)?];
        loop {
            // an alternative may start on the next line of a rule
            let save = self.pos;
            self.space(true);
            if self.peek() == Some(b'|') {
                self.pos += 1;
                self.space(true);
                alts.push(self.sequence(nested)?);
            } else {
                self.pos = save;
                return Ok(alts);
            }
        }
    }

    fn rule(&mut self) -> Result<(), GrammarError> {
        let Some(n) = self.name() else {
            return syn("expected a rule name");
        };
        self.space(false);
        if !self.s[self.pos..].starts_with(b"::=") {
            return syn(format!("expected ::= after {n}"));
        }
        self.pos += 3;
        self.space(true);
        let id = self.rule_id(&n);
        if self.defined[id] {
            return syn(format!("rule {n} is defined twice"));
        }
        let alts = self.alternates(false)?;
        self.rules[id] = alts;
        self.defined[id] = true;
        Ok(())
    }
}

impl Grammar {
    /// Parses GBNF text; the start rule is `root`.
    pub fn parse(text: &str) -> Result<Self, GrammarError> {
        let mut p = Parser {
            s: text.as_bytes(),
            pos: 0,
            names: HashMap::new(),
            defined: Vec::new(),
            rules: Vec::new(),
        };
        loop {
            p.space(true);
            if p.peek().is_none() {
                break;
            }
            p.rule()?;
        }
        let Some(&root) = p.names.get("root") else {
            return syn("no `root` rule");
        };
        if let Some((n, _)) = p.names.iter().find(|(_, i)| !p.defined[**i]) {
            return syn(format!("rule {n} is used but never defined"));
        }
        let g = Self {
            rules: p.rules,
            root,
        };
        g.start_state()?; // refuses left recursion
        Ok(g)
    }

    /// The rule stacks before anything is generated.
    fn start_state(&self) -> Result<State, GrammarError> {
        let mut out = Vec::new();
        for a in 0..self.rules[self.root].len() {
            self.normalize(
                vec![Frame {
                    rule: self.root as u32,
                    alt: a as u32,
                    pos: 0,
                }],
                &mut out,
                0,
            )?;
        }
        Ok(State::from(out))
    }

    /// Expands rule references and pops finished frames until the top of each stack waits for a
    /// byte (or the stack is empty: complete).
    fn normalize(
        &self,
        mut st: Stack,
        out: &mut Vec<Stack>,
        depth: usize,
    ) -> Result<(), GrammarError> {
        if depth > 256 {
            return syn("rule recursion is too deep (left recursion?)");
        }
        loop {
            let Some(f) = st.last().copied() else {
                out.push(st);
                return Ok(());
            };
            let alt = &self.rules[f.rule as usize][f.alt as usize];
            if f.pos as usize >= alt.len() {
                st.pop();
                continue;
            }
            match &alt[f.pos as usize] {
                Sym::Class(_) => {
                    out.push(st);
                    return Ok(());
                }
                Sym::Rule(r) => {
                    st.last_mut().expect("not empty").pos += 1;
                    for a in 0..self.rules[*r].len() {
                        let mut s = st.clone();
                        s.push(Frame {
                            rule: *r as u32,
                            alt: a as u32,
                            pos: 0,
                        });
                        self.normalize(s, out, depth + 1)?;
                    }
                    return Ok(());
                }
            }
        }
    }

    fn step(&self, state: &State, b: u8) -> State {
        let mut out = Vec::new();
        for st in &state.stacks {
            let Some(f) = st.last() else { continue };
            let Sym::Class(r) = &self.rules[f.rule as usize][f.alt as usize][f.pos as usize] else {
                continue;
            };
            if r.iter().any(|&(lo, hi)| (lo..=hi).contains(&b)) {
                let mut s = st.clone();
                s.last_mut().expect("not empty").pos += 1;
                // cannot fail: the grammar was normalized once already
                let _ = self.normalize(s, &mut out, 0);
            }
        }
        State::from(out)
    }

    /// Whether `text` is a complete sentence of the grammar (tests, diagnostics).
    pub fn accepts(&self, text: &[u8]) -> bool {
        let mut s = self.start_state().expect("checked at parse");
        for &b in text {
            s = self.step(&s, b);
            if s.stacks.is_empty() {
                return false;
            }
        }
        s.complete()
    }

    /// Whether `text` can be the start of a sentence of the grammar.
    pub fn viable(&self, text: &[u8]) -> bool {
        let mut s = self.start_state().expect("checked at parse");
        for &b in text {
            s = self.step(&s, b);
            if s.stacks.is_empty() {
                return false;
            }
        }
        true
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Frame {
    rule: u32,
    alt: u32,
    pos: u32,
}

type Stack = Vec<Frame>;

/// The set of live parse stacks, sorted and without duplicates.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct State {
    stacks: Vec<Stack>,
}

impl State {
    fn from(mut v: Vec<Stack>) -> Self {
        v.sort();
        v.dedup();
        Self { stacks: v }
    }

    fn complete(&self) -> bool {
        self.stacks.iter().any(|s| s.is_empty())
    }
}

/// The bytes of every token, as a trie, plus the tokens that end the generation. Built once per
/// vocabulary and shared by every constrained request.
pub struct TokenTable {
    n: usize,
    bytes: Vec<Vec<u8>>,
    eog: Vec<u32>,
    /// `nodes[i].next`: (byte, child); `nodes[i].tokens`: ids whose bytes end here.
    nodes: Vec<Node>,
}

#[derive(Default)]
struct Node {
    next: Vec<(u8, u32)>,
    tokens: Vec<u32>,
}

impl TokenTable {
    /// `bytes[id]` is the text of token `id` (empty for control tokens, which are never allowed).
    pub fn new(bytes: &[Vec<u8>], eog: Vec<u32>) -> Self {
        let mut nodes = vec![Node::default()];
        for (id, b) in bytes.iter().enumerate() {
            if b.is_empty() {
                continue;
            }
            let mut cur = 0usize;
            for &x in b {
                let found = nodes[cur]
                    .next
                    .iter()
                    .find(|(c, _)| *c == x)
                    .map(|&(_, n)| n);
                cur = match found {
                    Some(n) => n as usize,
                    None => {
                        nodes.push(Node::default());
                        let n = nodes.len() - 1;
                        nodes[cur].next.push((x, n as u32));
                        n
                    }
                };
            }
            nodes[cur].tokens.push(id as u32);
        }
        Self {
            n: bytes.len(),
            bytes: bytes.to_vec(),
            eog,
            nodes,
        }
    }

    /// The text of token `id` (empty when unknown or a control token).
    pub fn bytes(&self, id: u32) -> &[u8] {
        self.bytes.get(id as usize).map_or(&[], |b| b.as_slice())
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
}

/// Which tokens a state allows.
struct Mask {
    bits: Vec<u64>,
    any: bool,
}

impl Mask {
    fn get(&self, id: usize) -> bool {
        self.bits
            .get(id / 64)
            .is_some_and(|w| w >> (id % 64) & 1 == 1)
    }
}

/// How many masks one constraint keeps (a mask is the vocabulary in bits).
const CACHE_MASKS: usize = 1024;
const UNKNOWN: u32 = u32::MAX;
const DEAD: u32 = u32::MAX - 1;

/// The states met so far, numbered, with the transitions and masks computed for them: the same
/// state (inside a JSON string, say) comes back all the time, and so does each byte from it.
#[derive(Default)]
struct Inner {
    states: Vec<State>,
    ids: HashMap<State, u32>,
    /// `trans[s][b]`: the state after byte `b` ([`UNKNOWN`] not computed yet, [`DEAD`] none).
    trans: Vec<[u32; 256]>,
    complete: Vec<bool>,
    masks: HashMap<u32, Arc<Mask>>,
}

impl Inner {
    fn intern(&mut self, s: State) -> u32 {
        if s.stacks.is_empty() {
            return DEAD;
        }
        if let Some(&i) = self.ids.get(&s) {
            return i;
        }
        let i = self.states.len() as u32;
        self.complete.push(s.complete());
        self.trans.push([UNKNOWN; 256]);
        self.ids.insert(s.clone(), i);
        self.states.push(s);
        i
    }
}

/// A grammar together with the vocabulary it constrains, and what was computed from them.
pub struct Constraint {
    grammar: Grammar,
    table: Arc<TokenTable>,
    inner: Mutex<Inner>,
}

impl std::fmt::Debug for Constraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Constraint({} rules)", self.grammar.rules.len())
    }
}

impl Constraint {
    pub fn new(grammar: Grammar, table: Arc<TokenTable>) -> Arc<Self> {
        Arc::new(Self {
            grammar,
            table,
            inner: Mutex::new(Inner::default()),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn start(&self) -> u32 {
        let s = self.grammar.start_state().expect("checked at parse");
        self.lock().intern(s)
    }

    fn step(&self, inner: &mut Inner, id: u32, b: u8) -> u32 {
        let t = inner.trans[id as usize][b as usize];
        if t != UNKNOWN {
            return t;
        }
        let ns = self.grammar.step(&inner.states[id as usize], b);
        let t = inner.intern(ns);
        inner.trans[id as usize][b as usize] = t;
        t
    }

    fn mask(&self, id: u32) -> Arc<Mask> {
        let mut inner = self.lock();
        if let Some(m) = inner.masks.get(&id) {
            return m.clone();
        }
        let mut m = Mask {
            bits: vec![0; self.table.n.div_ceil(64)],
            any: false,
        };
        // depth first over the trie, carrying the state number
        let mut todo: Vec<(usize, u32)> = vec![(0, id)];
        while let Some((node, s)) = todo.pop() {
            for &t in &self.table.nodes[node].tokens {
                m.bits[t as usize / 64] |= 1 << (t % 64);
                m.any = true;
            }
            for &(b, child) in &self.table.nodes[node].next {
                let ns = self.step(&mut inner, s, b);
                if ns != DEAD {
                    todo.push((child as usize, ns));
                }
            }
        }
        if inner.complete[id as usize] {
            for &e in &self.table.eog {
                if (e as usize) < self.table.n {
                    m.bits[e as usize / 64] |= 1 << (e % 64);
                    m.any = true;
                }
            }
        }
        let m = Arc::new(m);
        if inner.masks.len() >= CACHE_MASKS {
            inner.masks.clear();
        }
        inner.masks.insert(id, m.clone());
        m
    }

    /// Number of states and of cached masks (diagnostics).
    pub fn sizes(&self) -> (usize, usize) {
        let i = self.lock();
        (i.states.len(), i.masks.len())
    }
}

/// The tokens a [`Matcher`] allows next.
pub struct Allowed {
    m: Arc<Mask>,
    c: Arc<Constraint>,
}

impl Allowed {
    pub fn contains(&self, id: u32) -> bool {
        if self.m.any {
            self.m.get(id as usize)
        } else {
            self.c.table.eog.contains(&id)
        }
    }
}

/// A request's position in its grammar.
#[derive(Clone, Debug)]
pub struct Matcher {
    c: Arc<Constraint>,
    /// State number in the constraint, or [`DEAD`] after the text left the grammar.
    id: u32,
}

impl Matcher {
    pub fn new(c: Arc<Constraint>) -> Self {
        let id = c.start();
        Self { c, id }
    }

    /// The tokens that can come next. Past a dead end (the text left the grammar) only the
    /// end-of-generation tokens are allowed, so the request ends instead of stalling.
    pub fn allowed(&self) -> Allowed {
        let m = if self.id == DEAD {
            Arc::new(Mask {
                bits: Vec::new(),
                any: false,
            })
        } else {
            self.c.mask(self.id)
        };
        Allowed {
            m,
            c: self.c.clone(),
        }
    }

    /// Follows a generated token (an end-of-generation token changes nothing).
    pub fn advance(&mut self, token: u32) {
        if self.id == DEAD {
            return;
        }
        let c = self.c.clone();
        let mut inner = c.lock();
        for &b in c.table.bytes(token) {
            self.id = c.step(&mut inner, self.id, b);
            if self.id == DEAD {
                return;
            }
        }
    }

    /// Whether what was generated so far is a complete sentence.
    pub fn complete(&self) -> bool {
        self.id != DEAD && self.c.lock().complete[self.id as usize]
    }

    #[cfg(test)]
    fn constraint(&self) -> &Arc<Constraint> {
        &self.c
    }
}

#[cfg(test)]
mod tests;

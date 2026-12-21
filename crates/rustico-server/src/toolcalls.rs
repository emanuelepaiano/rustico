//! OpenAI-style `tool_calls` built from the model's native tool syntax.
//!
//! When a chat request carries `tools`, the chat template renders them into the prompt and the
//! model answers with its native call syntax — for Qwen4, `<function=` … `</function>`
//! (see the GGUF `tokenizer.chat_template`). This module parses that syntax out of the
//! generated text, incrementally and across chunk boundaries, and turns it into the OpenAI
//! `tool_calls` shape: the calls leave `content`, the prose around them stays.
//!
//! The parser mirrors `reasoning::Splitter`: `push` per generated piece, `finish` at the end of
//! the stream. Bytes are never dropped: a partial tag at a chunk boundary is held back until it
//! resolves, and an unclosed call at the end of the stream is emitted as literal text.
//!
//! The arguments come in the model's native parameter form (<parameter=NAME>value</parameter> blocks):
//! `arguments_to_json` converts them to a JSON object string so OpenAI clients can parse them.
//! Arguments the model already wrote as JSON pass through (re-serialised compactly); argument
//! text that is neither is kept as it stands.
//!
//! Other dialects (`ToolDialect`): Hermes JSON (`<tool_call>{…}</tool_call>`), DeepSeek
//! (`<｜tool▁calls▁begin｜>…`) and Mistral (`[TOOL_CALLS][{…}]`) go through one block parser;
//! `ToolDialect::Auto` picks from the chat template and the architecture. A block whose body
//! does not parse stays in the content as literal text.
//!
//! Known limitations: the first </function> closes a call (a nested one inside the arguments stays
//! in the argument text); `tool_choice` is not honoured — calls are parsed whenever the request
//! carries `tools`.

use serde_json::{Value, json};

/// What the parser makes of a piece of generated text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// Ordinary assistant text.
    Content(String),
    /// One complete call: the function name and the arguments as a JSON object string
    /// (see `arguments_to_json`; empty arguments become `{}`).
    Call { name: String, arguments: String },
}

const OPEN: &str = "<function=";
const CLOSE: &str = "</function>";
const OPENP: &str = "<parameter=";
const CLOSEP: &str = "</parameter>";

#[derive(Clone, Debug, PartialEq, Eq)]
enum State {
    /// Scanning for the start of a call.
    Scan,
    /// After the opening tag, before the `>` that ends the name.
    Name,
    /// After the name: accumulating arguments until the closing tag.
    Args { name: String },
}

/// The Qwen4 machine: `<function=NAME>` … `</function>`.
#[derive(Debug)]
struct Qwen4Parser {
    state: State,
    held: String,
}

impl Qwen4Parser {
    fn new() -> Self {
        Self {
            state: State::Scan,
            held: String::new(),
        }
    }

    fn push(&mut self, text: &str) -> Vec<Event> {
        self.held.push_str(text);
        self.drain(false)
    }

    fn finish(&mut self) -> Vec<Event> {
        self.drain(true)
    }

    fn drain(&mut self, end: bool) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        loop {
            let state = std::mem::replace(&mut self.state, State::Scan);
            match state {
                State::Scan => {
                    if let Some(i) = self.held.find(OPEN) {
                        if i > 0 {
                            out.push(Event::Content(self.held[..i].to_owned()));
                        }
                        self.held.drain(..i + OPEN.len());
                        self.state = State::Name;
                        continue;
                    }
                    let keep = if end {
                        0
                    } else {
                        crate::reasoning::partial_suffix(&self.held, OPEN)
                    };
                    let n = self.held.len() - keep;
                    if n > 0 {
                        out.push(Event::Content(self.held[..n].to_owned()));
                        self.held.drain(..n);
                    }
                    break;
                }
                State::Name => {
                    if let Some(i) = self.held.find('>') {
                        let name = self.held[..i].trim().to_owned();
                        self.held.drain(..i + 1);
                        self.state = State::Args { name };
                        continue;
                    }
                    if end {
                        // Never completed: the raw text stays visible as content.
                        out.push(Event::Content(format!("{OPEN}{}", self.held)));
                        self.held.clear();
                    } else {
                        self.state = State::Name;
                    }
                    break;
                }
                State::Args { name } => {
                    if let Some(i) = self.held.find(CLOSE) {
                        let args = arguments_to_json(&self.held[..i]);
                        self.held.drain(..i + CLOSE.len());
                        out.push(Event::Call {
                            name,
                            arguments: args,
                        });
                        self.state = State::Scan;
                        continue;
                    }
                    if end {
                        out.push(Event::Content(format!("{OPEN}{name}>{}", self.held)));
                        self.held.clear();
                    } else {
                        self.state = State::Args { name };
                    }
                    break;
                }
            }
        }
        merge(out)
    }
}

// ---------------------------------------------------------------------------------------------
// Dialects
// ---------------------------------------------------------------------------------------------

/// The syntax a model writes its tool calls in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ToolDialect {
    /// `<function=NAME><parameter=K>V</parameter></function>` (Qwen4, Qwen3-Coder).
    Qwen4,
    /// `<tool_call>{"name": …, "arguments": {…}}</tool_call>` (Hermes, Qwen2.5/3, many fine-tunes).
    HermesJson,
    /// DeepSeek-V3/R1: `<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>NAME` +
    /// a ```json fence + `<｜tool▁call▁end｜><｜tool▁calls▁end｜>`.
    DeepSeek,
    /// Mistral/Llama-style: `[TOOL_CALLS][{"name": …, "arguments": {…}}]`.
    Mistral,
    /// Decide from the chat template and the architecture (see [`ToolDialect::detect`]).
    #[default]
    Auto,
}

impl std::str::FromStr for ToolDialect {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "qwen4" | "qwen" | "qwen3_coder" | "xml" => Ok(Self::Qwen4),
            "hermes" | "hermes_json" | "json" | "qwen3" | "qwen2" => Ok(Self::HermesJson),
            "deepseek" | "deepseek_v3" | "deepseek_r1" => Ok(Self::DeepSeek),
            "mistral" | "llama" => Ok(Self::Mistral),
            "auto" | "" => Ok(Self::Auto),
            other => Err(format!(
                "unknown tool parser `{other}` (qwen4, hermes_json, deepseek, mistral, auto)"
            )),
        }
    }
}

impl ToolDialect {
    /// The concrete dialect for a model: the template's own markers first (the most specific
    /// evidence), then the architecture name; Qwen4 when nothing says otherwise.
    pub fn detect(template: &str, arch: &str) -> Self {
        if template.contains("<function=") {
            return Self::Qwen4;
        }
        if template.contains(DS_CALLS_BEGIN) || template.contains("tool_calls_begin") {
            return Self::DeepSeek;
        }
        if template.contains("[TOOL_CALLS]") {
            return Self::Mistral;
        }
        if template.contains("<tool_call>") {
            return Self::HermesJson;
        }
        let a = arch.to_ascii_lowercase();
        if a.starts_with("deepseek") {
            Self::DeepSeek
        } else if a.starts_with("mistral") || a.starts_with("mixtral") {
            Self::Mistral
        } else if a.starts_with("qwen2") || a.starts_with("qwen3") {
            Self::HermesJson
        } else {
            Self::Qwen4
        }
    }

    /// `Auto` resolved against a model; any other value is returned as it is.
    pub fn resolve(self, template: &str, arch: &str) -> Self {
        if self == Self::Auto {
            Self::detect(template, arch)
        } else {
            self
        }
    }
}

const DS_CALLS_BEGIN: &str = "<｜tool▁calls▁begin｜>";
const DS_CALLS_END: &str = "<｜tool▁calls▁end｜>";
const DS_CALL_BEGIN: &str = "<｜tool▁call▁begin｜>";
const DS_CALL_END: &str = "<｜tool▁call▁end｜>";
const DS_SEP: &str = "<｜tool▁sep｜>";

/// How a block ends.
#[derive(Clone, Copy, Debug)]
enum Close {
    /// A closing tag.
    Tag(&'static str),
    /// The end of the JSON value that starts right after the opening marker.
    Json,
}

type Calls = Vec<(String, String)>;

/// A call syntax made of one block: `open` … end, the body turned into calls by `body`.
#[derive(Debug)]
struct BlockParser {
    open: &'static str,
    close: Close,
    body: fn(&str) -> Option<Calls>,
    inside: bool,
    held: String,
}

impl BlockParser {
    fn new(open: &'static str, close: Close, body: fn(&str) -> Option<Calls>) -> Self {
        Self {
            open,
            close,
            body,
            inside: false,
            held: String::new(),
        }
    }

    fn push(&mut self, text: &str) -> Vec<Event> {
        self.held.push_str(text);
        self.drain(false)
    }

    fn finish(&mut self) -> Vec<Event> {
        self.drain(true)
    }

    /// Byte length of the body (up to the end) and of the end marker, when the block is complete.
    fn end_of(&self) -> Option<(usize, usize)> {
        match self.close {
            Close::Tag(t) => self.held.find(t).map(|i| (i, t.len())),
            Close::Json => json_end(&self.held).map(|e| (e, 0)),
        }
    }

    fn drain(&mut self, end: bool) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        loop {
            if !self.inside {
                if let Some(i) = self.held.find(self.open) {
                    if i > 0 {
                        out.push(Event::Content(self.held[..i].to_owned()));
                    }
                    self.held.drain(..i + self.open.len());
                    self.inside = true;
                    continue;
                }
                let keep = if end {
                    0
                } else {
                    crate::reasoning::partial_suffix(&self.held, self.open)
                };
                let n = self.held.len() - keep;
                if n > 0 {
                    out.push(Event::Content(self.held[..n].to_owned()));
                    self.held.drain(..n);
                }
                break;
            }
            if matches!(self.close, Close::Json) {
                // The value must start right here; anything else is not a call.
                let t = self.held.trim_start();
                if !t.is_empty() && !t.starts_with('[') && !t.starts_with('{') {
                    out.push(Event::Content(self.open.to_owned()));
                    self.inside = false;
                    continue;
                }
            }
            if let Some((n, m)) = self.end_of() {
                let body: String = self.held[..n].to_owned();
                let raw: String = self.held[..n + m].to_owned();
                self.held.drain(..n + m);
                self.inside = false;
                match (self.body)(&body) {
                    Some(calls) if !calls.is_empty() => {
                        out.extend(
                            calls
                                .into_iter()
                                .map(|(name, arguments)| Event::Call { name, arguments }),
                        );
                    }
                    _ => out.push(Event::Content(format!("{}{raw}", self.open))),
                }
                continue;
            }
            if end {
                out.push(Event::Content(format!("{}{}", self.open, self.held)));
                self.held.clear();
                self.inside = false;
            }
            break;
        }
        merge(out)
    }
}

/// Byte offset just past the JSON object or array that starts the text (after whitespace), or
/// `None` while it is not complete. String-aware: brackets inside strings do not count.
fn json_end(s: &str) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    let mut started = false;
    for (i, c) in s.char_indices() {
        if in_str {
            if esc {
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else if c == '"' {
                in_str = false;
            }
            continue;
        }
        match c {
            '"' if started => in_str = true,
            '[' | '{' => {
                started = true;
                depth += 1;
            }
            ']' | '}' if started => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(i + c.len_utf8());
                }
            }
            c if !started && c.is_whitespace() => {}
            _ if !started => return None,
            _ => {}
        }
    }
    None
}

/// `arguments` as the OpenAI string: an object is serialised compactly, a string that holds a JSON
/// object is re-serialised, anything else is kept as text.
fn args_string(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => "{}".to_owned(),
        Some(Value::String(s)) => arguments_to_json(s),
        Some(v) => serde_json::to_string(v).unwrap_or_else(|_| "{}".to_owned()),
    }
}

/// One `{"name": …, "arguments"|"parameters": …}` object (also the OpenAI wrapper
/// `{"function": {...}}`) as a call.
fn json_call(v: &Value) -> Option<(String, String)> {
    let f = v.get("function").filter(|f| f.is_object()).unwrap_or(v);
    let name = f.get("name")?.as_str()?.trim();
    if name.is_empty() {
        return None;
    }
    let args = f.get("arguments").or_else(|| f.get("parameters"));
    Some((name.to_owned(), args_string(args)))
}

/// A JSON object or an array of them as calls; `None` when any element is not a call.
fn json_calls(body: &str) -> Option<Calls> {
    let v: Value = serde_json::from_str(body.trim()).ok()?;
    match v {
        Value::Array(a) => a.iter().map(json_call).collect(),
        o => json_call(&o).map(|c| vec![c]),
    }
}

/// DeepSeek: the text between `calls▁begin` and `calls▁end`, one `call▁begin` … `call▁end` each.
/// Handles both `function<sep>NAME\n```json\n{…}\n```` (V3/R1) and `NAME<sep>{…}` (V3.1).
fn deepseek_calls(body: &str) -> Option<Calls> {
    let mut out = Vec::new();
    for seg in body.split(DS_CALL_BEGIN).skip(1) {
        let seg = seg.split(DS_CALL_END).next().unwrap_or(seg).trim();
        let (head, rest) = seg.split_once(DS_SEP)?;
        let (name, args) = if head.trim() == "function" {
            let (name, args) = rest.split_once('\n').unwrap_or((rest, ""));
            (name.trim(), args)
        } else {
            (head.trim(), rest)
        };
        if name.is_empty() {
            return None;
        }
        let args = args.trim();
        let args = match args.strip_prefix("```") {
            Some(f) => {
                let f = f.strip_prefix("json").unwrap_or(f);
                f.rsplit_once("```").map_or(f, |(a, _)| a)
            }
            None => args,
        };
        out.push((name.to_owned(), arguments_to_json(args)));
    }
    Some(out)
}

/// Incremental parser of the model's native tool-call syntax. See the module docs.
#[derive(Debug)]
pub struct Parser {
    inner: Inner,
}

#[derive(Debug)]
enum Inner {
    Qwen4(Qwen4Parser),
    Block(BlockParser),
}

impl Default for Parser {
    fn default() -> Self {
        Self::new()
    }
}

impl Parser {
    /// The Qwen4 syntax.
    pub fn new() -> Self {
        Self::with_dialect(ToolDialect::Qwen4)
    }

    /// A parser for `dialect`; `Auto` is not resolved here (resolve it against the model with
    /// [`ToolDialect::resolve`] first) and falls back to Qwen4.
    pub fn with_dialect(dialect: ToolDialect) -> Self {
        let inner = match dialect {
            ToolDialect::Qwen4 | ToolDialect::Auto => Inner::Qwen4(Qwen4Parser::new()),
            ToolDialect::HermesJson => Inner::Block(BlockParser::new(
                "<tool_call>",
                Close::Tag("</tool_call>"),
                json_calls,
            )),
            ToolDialect::DeepSeek => Inner::Block(BlockParser::new(
                DS_CALLS_BEGIN,
                Close::Tag(DS_CALLS_END),
                deepseek_calls,
            )),
            ToolDialect::Mistral => {
                Inner::Block(BlockParser::new("[TOOL_CALLS]", Close::Json, json_calls))
            }
        };
        Self { inner }
    }

    /// Parses `text`; the events come in order and are never empty.
    pub fn push(&mut self, text: &str) -> Vec<Event> {
        match &mut self.inner {
            Inner::Qwen4(p) => p.push(text),
            Inner::Block(p) => p.push(text),
        }
    }

    /// End of the stream: releases what was held; an unclosed call becomes literal text.
    pub fn finish(&mut self) -> Vec<Event> {
        match &mut self.inner {
            Inner::Qwen4(p) => p.finish(),
            Inner::Block(p) => p.finish(),
        }
    }
}

/// The argument text of a call as a JSON object string. Qwen4 writes the parameters as
/// <parameter=NAME>value</parameter> blocks; those are collected into an object (a repeated name keeps
/// the last value). Text that already looks like a JSON object is kept (re-serialised
/// compactly); argument text with no parameter blocks at all passes through trimmed, so
/// nothing the model wrote is silently lost. A value that looks like a JSON object or
/// array is embedded as structured data (nested arguments round-trip for strict clients);
/// numbers and booleans stay strings, since the native format carries no types.
fn arguments_to_json(raw: &str) -> String {
    let t = raw.trim();
    if t.is_empty() {
        return "{}".to_owned();
    }
    if t.starts_with('{') {
        return match serde_json::from_str::<Value>(t) {
            Ok(v) if v.is_object() => serde_json::to_string(&v).unwrap_or_else(|_| t.to_owned()),
            _ => t.to_owned(),
        };
    }
    let mut map = serde_json::Map::new();
    let mut rest = t;
    while let Some(i) = rest.find(OPENP) {
        let head = &rest[i + OPENP.len()..];
        let Some(j) = head.find('>') else { break };
        let name = head[..j].trim().to_owned();
        let mut v = &head[j + 1..];
        // The value ends at the closing tag or at the next opening tag, whichever comes first.
        let cut = match (v.find(CLOSEP), v.find(OPENP)) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let value = match cut {
            Some(k) => {
                let s = v[..k].trim().to_owned();
                v = &v[k..];
                s
            }
            None => {
                let s = v.trim().to_owned();
                v = "";
                s
            }
        };
        if v.starts_with(CLOSEP) {
            v = &v[CLOSEP.len()..];
        }
        if !name.is_empty() {
            // Values that look like JSON objects or arrays are embedded as structured
            // data: the native format carries no types, and this is what keeps nested
            // arguments (dates, attendee lists) round-tripping for strict OpenAI clients.
            // Numbers and booleans stay strings — "15" renders identically for both, and
            // guessing wrong would corrupt string-typed parameters.
            let val = if value.starts_with('{') || value.starts_with('[') {
                serde_json::from_str::<Value>(&value).unwrap_or(Value::String(value.clone()))
            } else {
                Value::String(value)
            };
            map.insert(name, val);
        }
        rest = v;
    }
    if map.is_empty() {
        // No parameter blocks at all: keep the text as the model wrote it.
        return t.to_owned();
    }
    serde_json::to_string(&Value::Object(map)).unwrap_or_else(|_| t.to_owned())
}

/// Merges neighbouring `Content` events (a push must not split prose).
fn merge(events: Vec<Event>) -> Vec<Event> {
    let mut out: Vec<Event> = Vec::with_capacity(events.len());
    for ev in events {
        match (out.last_mut(), ev) {
            (Some(Event::Content(last)), Event::Content(more)) => last.push_str(&more),
            (_, ev) => out.push(ev),
        }
    }
    out
}

/// A fresh tool-call id (`call_` + 24 hex digits): unique across requests, so a conversation that
/// carries several turns of calls never sees an id twice (the native syntax carries none).
pub fn new_call_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    static SEED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let seed = *SEED.get_or_init(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0x5eed, |d| d.as_nanos() as u64)
    });
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mix = |x: u64| {
        let x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    };
    format!("call_{:016x}{:08x}", mix(seed ^ n), mix(n) as u32)
}

/// One entry of the OpenAI `tool_calls` array, shared by the full response and the stream deltas:
/// a fresh id, the arguments as a JSON object string (empty becomes `{}`).
pub fn delta_call(index: usize, name: &str, arguments: &str) -> Value {
    json!({
        "index": index,
        "id": new_call_id(),
        "type": "function",
        "function": { "name": name, "arguments": if arguments.is_empty() { "{}" } else { arguments } },
    })
}

/// The OpenAI `tool_calls` array for completed calls.
pub fn tool_calls(calls: impl IntoIterator<Item = (String, String)>) -> Vec<Value> {
    calls
        .into_iter()
        .enumerate()
        .map(|(i, (name, args))| delta_call(i, &name, &args))
        .collect()
}

/// The OpenAI world carries `tool_calls[].function.arguments` as a JSON *string*; the Qwen4
/// chat template reads it as a dict and raises on anything else ("Unexpected argument types").
/// Parse those strings into objects before rendering, so a conversation with tool history can
/// go back through the template. Strings that are not a JSON object stay as they are: the
/// template skips a blank one and raises on the rest, as designed. Messages without
/// `tool_calls` are untouched.
pub fn normalize_tool_arguments(messages: &mut [Value]) {
    for m in messages.iter_mut() {
        let Some(calls) = m.get_mut("tool_calls").and_then(Value::as_array_mut) else {
            continue;
        };
        for c in calls.iter_mut() {
            let Some(slot) = c.get_mut("function").and_then(|f| f.get_mut("arguments")) else {
                continue;
            };
            if let Some(s) = slot.as_str() {
                if let Ok(v) = serde_json::from_str::<Value>(s) {
                    if v.is_object() {
                        *slot = v;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn content(s: &str) -> Vec<Event> {
        vec![Event::Content(s.to_owned())]
    }

    const CALL1: &str = r#"<function=get_weather>
{"city": "Rome"}
</function>"#;

    #[test]
    fn single_call_with_json_arguments() {
        let mut p = Parser::new();
        assert_eq!(
            p.push(CALL1),
            vec![Event::Call {
                name: "get_weather".into(),
                arguments: r#"{"city":"Rome"}"#.into(),
            }]
        );
        assert!(p.finish().is_empty());
    }

    #[test]
    fn byte_by_byte_pushes_give_one_call_and_no_content() {
        let mut p = Parser::new();
        let mut ev: Vec<Event> = Vec::new();
        for ch in CALL1.chars() {
            ev.extend(p.push(&ch.to_string()));
        }
        ev.extend(p.finish());
        assert_eq!(
            ev,
            vec![Event::Call {
                name: "get_weather".into(),
                arguments: r#"{"city":"Rome"}"#.into(),
            }]
        );
    }

    #[test]
    fn prose_around_and_between_calls() {
        let mut p = Parser::new();
        let mut ev = p.push("Sure! ");
        ev.extend(p.push(r#"<function=a>x</function>"#));
        ev.extend(p.push(" and "));
        ev.extend(p.push(
            r#"<function=b>
</function> done."#,
        ));
        ev.extend(p.finish());
        assert_eq!(
            ev,
            vec![
                Event::Content("Sure! ".into()),
                Event::Call {
                    name: "a".into(),
                    arguments: "x".into(),
                },
                Event::Content(" and ".into()),
                Event::Call {
                    name: "b".into(),
                    arguments: r#"{}"#.into(),
                },
                Event::Content(" done.".into()),
            ]
        );
    }

    #[test]
    fn unclosed_call_at_finish_is_literal_text() {
        let mut p = Parser::new();
        let ev = p.push(r#"text <function=foo>123"#);
        assert_eq!(ev, content("text "));
        assert_eq!(p.finish(), content(r#"<function=foo>123"#));
    }

    #[test]
    fn partial_open_tag_is_held_at_chunk_boundary() {
        let mut p = Parser::new();
        assert_eq!(p.push("hello <functio"), content("hello "));
        assert!(p.push("n=x>").is_empty());
        assert_eq!(
            p.push(r#"</function>"#),
            vec![Event::Call {
                name: "x".into(),
                arguments: r#"{}"#.into(),
            }]
        );
    }

    #[test]
    fn text_that_only_looks_like_a_tag_is_literal() {
        let mut p = Parser::new();
        assert_eq!(
            p.push("the tag <function is not a call"),
            content("the tag <function is not a call")
        );
        assert!(p.finish().is_empty());
    }

    #[test]
    fn inline_call_without_newlines() {
        let mut p = Parser::new();
        assert_eq!(
            p.push(r#"<function=add> {"a": 1} </function>"#),
            vec![Event::Call {
                name: "add".into(),
                arguments: r#"{"a":1}"#.into(),
            }]
        );
    }

    #[test]
    fn native_parameter_blocks_become_json() {
        let mut p = Parser::new();
        let call = r#"<function=get_weather>
<parameter=city>
Rome
</parameter>
</function>"#;
        assert_eq!(
            p.push(call),
            vec![Event::Call {
                name: "get_weather".into(),
                arguments: r#"{"city":"Rome"}"#.into(),
            }]
        );
        assert!(p.finish().is_empty());
    }

    #[test]
    fn multiple_parameters_and_stray_text() {
        let mut p = Parser::new();
        let raw = r#"<function=send>
Sure, sending now.
<parameter=to>ann@example.com</parameter>
<parameter=body>hello world</parameter>
trailing text
</function>"#;
        assert_eq!(
            p.push(raw),
            vec![Event::Call {
                name: "send".into(),
                arguments: r#"{"to":"ann@example.com","body":"hello world"}"#.into(),
            }]
        );
        assert!(p.finish().is_empty());
    }

    #[test]
    fn parameter_value_cut_at_the_function_close_keeps_what_there_is() {
        let mut p = Parser::new();
        assert_eq!(
            p.push(r#"<function=f><parameter=a>1</function>"#),
            vec![Event::Call {
                name: "f".into(),
                arguments: r#"{"a":"1"}"#.into(),
            }]
        );
    }

    #[test]
    fn argument_text_without_parameter_blocks_passes_through() {
        let mut p = Parser::new();
        assert_eq!(
            p.push(r#"<function=f>just some text</function>"#),
            vec![Event::Call {
                name: "f".into(),
                arguments: "just some text".into(),
            }]
        );
    }

    #[test]
    fn malformed_json_arguments_pass_through() {
        let mut p = Parser::new();
        assert_eq!(
            p.push(r#"<function=f>{"broken": }</function>"#),
            vec![Event::Call {
                name: "f".into(),
                arguments: r#"{"broken": }"#.into(),
            }]
        );
    }

    #[test]
    fn tool_calls_json_shape() {
        let v = tool_calls(vec![
            ("a".to_string(), String::new()),
            ("b".to_string(), r#"{"x": 1}"#.to_string()),
        ]);
        assert_eq!(v.len(), 2);
        assert_eq!(v[0]["index"], 0);
        let (a, b) = (v[0]["id"].as_str().unwrap(), v[1]["id"].as_str().unwrap());
        assert!(a.starts_with("call_") && a.len() == 29 && a != b);
        assert_eq!(v[0]["type"], "function");
        assert_eq!(v[0]["function"]["name"], "a");
        assert_eq!(v[0]["function"]["arguments"], "{}");
        assert_eq!(v[1]["index"], 1);
        assert_eq!(v[1]["function"]["arguments"], r#"{"x": 1}"#);
    }

    #[test]
    fn normalizes_string_arguments_to_objects() {
        let mut m = vec![
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"index": 0, "id": "call_0", "type": "function",
                 "function": {"name": "get_weather", "arguments": r#"{"city": "Rome"}"#}}
            ]}),
            json!({"role": "tool", "tool_call_id": "call_0", "content": "Sunny, 25C."}),
        ];
        normalize_tool_arguments(&mut m);
        assert_eq!(
            m[0]["tool_calls"][0]["function"]["arguments"],
            json!({"city": "Rome"})
        );
        assert_eq!(m[1]["content"], json!("Sunny, 25C."));
    }

    #[test]
    fn leaves_non_object_and_unparseable_arguments() {
        let mut m = vec![json!({"role": "assistant", "tool_calls": [
            {"function": {"name": "a", "arguments": "just text"}},
            {"function": {"name": "b", "arguments": "[1,2]"}},
            {"function": {"name": "c", "arguments": ""}},
            {"function": {"name": "d", "arguments": {"already": "dict"}}}
        ]})];
        normalize_tool_arguments(&mut m);
        assert_eq!(
            m[0]["tool_calls"][0]["function"]["arguments"],
            json!("just text")
        );
        assert_eq!(
            m[0]["tool_calls"][1]["function"]["arguments"],
            json!("[1,2]")
        );
        assert_eq!(m[0]["tool_calls"][2]["function"]["arguments"], json!(""));
        assert_eq!(
            m[0]["tool_calls"][3]["function"]["arguments"],
            json!({"already": "dict"})
        );
    }

    #[test]
    fn messages_without_tool_calls_are_untouched() {
        let mut m = vec![json!({"role": "user", "content": "hi"})];
        normalize_tool_arguments(&mut m);
        assert_eq!(m[0], json!({"role": "user", "content": "hi"}));
    }

    #[test]
    fn structured_values_embed_as_native_json() {
        let mut p = Parser::new();
        let raw = r#"<function=create_event>
<parameter=title>Team Sync</parameter>
<parameter=date>{"day": 15, "month": 3}</parameter>
<parameter=attendees>["alice@example.com", "bob@example.com"]</parameter>
</function>"#;
        assert_eq!(
            p.push(raw),
            vec![Event::Call {
                name: "create_event".into(),
                arguments: r#"{"title":"Team Sync","date":{"day":15,"month":3},"attendees":["alice@example.com","bob@example.com"]}"#.into(),
            }]
        );
        assert!(p.finish().is_empty());
    }

    // ----- dialects -----

    /// Feeds `text` in pieces of `n` chars, then finishes; returns (content, calls).
    fn run(d: ToolDialect, text: &str, n: usize) -> (String, Vec<(String, String)>) {
        let mut p = Parser::with_dialect(d);
        let chars: Vec<char> = text.chars().collect();
        let mut evs = Vec::new();
        for c in chars.chunks(n) {
            evs.extend(p.push(&c.iter().collect::<String>()));
        }
        evs.extend(p.finish());
        let (mut t, mut calls) = (String::new(), Vec::new());
        for e in evs {
            match e {
                Event::Content(c) => t.push_str(&c),
                Event::Call { name, arguments } => calls.push((name, arguments)),
            }
        }
        (t, calls)
    }

    #[test]
    fn hermes_json_calls_at_any_chunking() {
        let text = "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}\n</tool_call>\n<tool_call>{\"name\":\"b\",\"arguments\":\"{\\\"x\\\": 1}\"}</tool_call>";
        for n in [1, 2, 3, 7, 1000] {
            let (t, c) = run(ToolDialect::HermesJson, text, n);
            assert_eq!(t, "Let me check.\n\n", "chunk {n}");
            assert_eq!(
                c,
                vec![
                    ("get_weather".into(), r#"{"city":"Rome"}"#.into()),
                    ("b".into(), r#"{"x":1}"#.into())
                ],
                "chunk {n}"
            );
        }
    }

    #[test]
    fn hermes_bad_json_or_unclosed_stays_literal() {
        let bad = "a <tool_call>not json</tool_call> b";
        assert_eq!(
            run(ToolDialect::HermesJson, bad, 4),
            (bad.to_owned(), vec![])
        );
        let open = "x <tool_call>{\"name\": \"f\"";
        assert_eq!(
            run(ToolDialect::HermesJson, open, 5),
            (open.to_owned(), vec![])
        );
    }

    const DS: &str = "I will look.<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n```json\n{\"city\": \"Rome\"}\n```<｜tool▁call▁end｜>\n<｜tool▁call▁begin｜>function<｜tool▁sep｜>time\n```json\n{}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>";

    #[test]
    fn deepseek_calls_at_any_chunking() {
        for n in [1, 3, 5, 1000] {
            let (t, c) = run(ToolDialect::DeepSeek, DS, n);
            assert_eq!(t, "I will look.", "chunk {n}");
            assert_eq!(
                c,
                vec![
                    ("get_weather".into(), r#"{"city":"Rome"}"#.into()),
                    ("time".into(), "{}".into())
                ],
                "chunk {n}"
            );
        }
    }

    #[test]
    fn deepseek_v31_form_without_fence() {
        let t = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"city\": \"Rome\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
        let (text, c) = run(ToolDialect::DeepSeek, t, 6);
        assert_eq!(text, "");
        assert_eq!(c, vec![("get_weather".into(), r#"{"city":"Rome"}"#.into())]);
    }

    #[test]
    fn mistral_array_with_brackets_inside_strings() {
        let text = "ok [TOOL_CALLS][{\"name\": \"f\", \"arguments\": {\"s\": \"a]b}\"}}, {\"name\": \"g\", \"arguments\": {}}] bye";
        for n in [1, 4, 1000] {
            let (t, c) = run(ToolDialect::Mistral, text, n);
            assert_eq!(t, "ok  bye", "chunk {n}");
            assert_eq!(
                c,
                vec![
                    ("f".into(), r#"{"s":"a]b}"}"#.into()),
                    ("g".into(), "{}".into())
                ],
                "chunk {n}"
            );
        }
        // The marker without JSON after it is plain text.
        let plain = "see [TOOL_CALLS] docs";
        assert_eq!(
            run(ToolDialect::Mistral, plain, 3),
            (plain.to_owned(), vec![])
        );
    }

    #[test]
    fn dialect_names_and_detection() {
        assert_eq!("hermes_json".parse(), Ok(ToolDialect::HermesJson));
        assert_eq!("DeepSeek".parse(), Ok(ToolDialect::DeepSeek));
        assert_eq!("auto".parse(), Ok(ToolDialect::Auto));
        assert!("nope".parse::<ToolDialect>().is_err());
        assert_eq!(
            ToolDialect::detect("<function=x>", "qwen3moe"),
            ToolDialect::Qwen4
        );
        assert_eq!(
            ToolDialect::detect("<tool_call>", "qwen3moe"),
            ToolDialect::HermesJson
        );
        assert_eq!(ToolDialect::detect("", "deepseek2"), ToolDialect::DeepSeek);
        assert_eq!(
            ToolDialect::detect("x [TOOL_CALLS] y", "llama"),
            ToolDialect::Mistral
        );
        assert_eq!(ToolDialect::detect("", "qwen4exp"), ToolDialect::Qwen4);
        assert_eq!(
            ToolDialect::Qwen4.resolve("<tool_call>", ""),
            ToolDialect::Qwen4
        );
    }
}

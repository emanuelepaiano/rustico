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
//! Mistral's templates have their own syntax ([`Parser::mistral`]): `[TOOL_CALLS]NAME[ARGS]{…}`,
//! one after the other, the arguments a JSON object.
//!
//! The arguments may quote the syntax itself (an agent editing this very file): a value ends at the
//! `</parameter>` that another tag follows, and a call at the `</function>` outside its values.
//! With the request's `tools` ([`Parser::with_tools`]) a call without its `<tool_call>` marker
//! counts only if it names one of them, and the values take their declared types.
//!
//! An example of the syntax in a code block or between backticks is text, a slightly misspelt tool
//! name is that tool, and a call the model wrote while still thinking counts if nothing follows it
//! ([`ThoughtCalls`]). Several of these rules come from the field reports collected in Strata's
//! `terminal/serve/frontend.py` (MIT, see THIRD_PARTY.md); the code is our own.

use std::collections::HashMap;
use std::hash::BuildHasher;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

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
/// The markers around a Qwen4 call: control tokens, shown to the parser by the server.
pub const CALL_OPEN: &str = "<tool_call>";
pub const CALL_CLOSE: &str = "</tool_call>";
/// Longest function name waited for.
const MAX_NAME: usize = 256;
/// Closing tags with nothing to close, dropped at the start of an answer and after a call.
const STRAY: [&str; 3] = [CLOSE, CALL_CLOSE, "</think>"];
const MISTRAL_OPEN: &str = "[TOOL_CALLS]";
const MISTRAL_ARGS: &str = "[ARGS]";
const OPENP: &str = "<parameter=";
const CLOSEP: &str = "</parameter>";

#[derive(Clone, Debug, PartialEq, Eq)]
enum State {
    /// Scanning for the start of a call.
    Scan,
    /// After `<tool_call>`: a function tag should follow.
    Marked,
    /// After the opening tag, before the `>` that ends the name.
    Name,
    /// After the name: accumulating arguments until the closing tag.
    Args { name: String },
}

/// Where the text stands, to tell a call from a quoted one.
#[derive(Clone, Debug, Default)]
struct Prose {
    line: String,
    /// The open code block: its character and how many opened it.
    fence: Option<(char, usize)>,
}

impl Prose {
    fn feed(&mut self, text: &str) {
        for part in text.split_inclusive('\n') {
            self.line.push_str(part);
            if part.ends_with('\n') {
                self.end_line();
            }
        }
    }

    fn end_line(&mut self) {
        let line = std::mem::take(&mut self.line);
        let t = line.trim();
        let Some(c) = t.chars().next().filter(|c| matches!(c, '`' | '~')) else {
            return;
        };
        let n = t.chars().take_while(|&x| x == c).count();
        let info = &t[n..];
        match self.fence {
            Some((f, m)) if f == c && n >= m && info.is_empty() => self.fence = None,
            None if n >= 3 && !(c == '`' && info.contains('`')) => self.fence = Some((c, n)),
            _ => {}
        }
    }

    /// In a code block or inline code.
    fn quoted(&self) -> bool {
        self.fence.is_some() || self.line.matches('`').count() % 2 == 1
    }

    fn at_line_start(&self) -> bool {
        self.line.trim().is_empty()
    }
}

/// Incremental parser of native tool-call syntax. See the module docs.
#[derive(Clone, Debug)]
pub struct Parser {
    state: State,
    held: String,
    mistral: bool,
    /// Nothing but blanks since the start of the answer or the last call: blanks and stray
    /// closing tags are dropped here.
    lead: bool,
    /// The current call came after `<tool_call>`.
    marked: bool,
    /// Per tool of the request, the schemas of its parameters; empty: unknown.
    tools: HashMap<String, Value>,
    prose: Prose,
}

impl Default for Parser {
    fn default() -> Self {
        Self::new()
    }
}

impl Parser {
    pub fn new() -> Self {
        Self {
            state: State::Scan,
            held: String::new(),
            mistral: false,
            lead: true,
            marked: false,
            tools: HashMap::new(),
            prose: Prose::default(),
        }
    }

    /// Tells the parser the request's `tools` (the OpenAI array).
    pub fn with_tools(mut self, tools: &Value) -> Self {
        for t in tools.as_array().into_iter().flatten() {
            let f = t.get("function").unwrap_or(t);
            if let Some(name) = f.get("name").and_then(Value::as_str) {
                let params = f.pointer("/parameters/properties").cloned();
                self.tools
                    .insert(name.to_owned(), params.unwrap_or_default());
            }
        }
        self
    }

    /// The parser of `[TOOL_CALLS]NAME[ARGS]{…}`.
    pub fn mistral() -> Self {
        Self {
            mistral: true,
            ..Self::new()
        }
    }

    /// The declared tool a written name means: itself, or the only one it is a spelling of (a
    /// `tools.` or `functions.` prefix, `_` for `__` or `.`, the last part of a namespaced name).
    fn resolve(&self, name: &str) -> Option<String> {
        if self.tools.contains_key(name) {
            return Some(name.to_owned());
        }
        let bare = ["tools.", "functions.", "default_api."]
            .iter()
            .find_map(|p| name.strip_prefix(p))
            .unwrap_or(name);
        if bare.is_empty() {
            return None;
        }
        if self.tools.contains_key(bare) {
            return Some(bare.to_owned());
        }
        let flat = |s: &str| {
            let parts: Vec<&str> = s.split(['_', '.']).filter(|p| !p.is_empty()).collect();
            parts.join("_")
        };
        let only = |same: &dyn Fn(&str) -> bool| {
            let mut found = self.tools.keys().filter(|t| same(t));
            found.next().filter(|_| found.next().is_none()).cloned()
        };
        only(&|t| flat(t) == flat(bare)).or_else(|| {
            only(&|t| {
                t.strip_suffix(bare)
                    .is_some_and(|head| head.ends_with("__") || head.ends_with('.'))
            })
        })
    }

    /// Between calls, with nothing held but blanks.
    fn idle(&self) -> bool {
        self.lead && matches!(self.state, State::Scan) && self.held.trim().is_empty()
    }

    /// The first opening tag in the held text that is not quoted.
    fn opener(&self) -> Option<(usize, &'static str)> {
        let mut prose = self.prose.clone();
        let mut at = 0;
        loop {
            let (i, tag) = first_tag(&self.held[at..], &[OPEN, CALL_OPEN])?;
            prose.feed(&self.held[at..at + i]);
            // Without its marker, and with the tools known, a call starts its line.
            let bare = tag == OPEN && !self.tools.is_empty();
            if !prose.quoted() && (!bare || prose.at_line_start()) {
                return Some((at + i, tag));
            }
            prose.feed(tag);
            at += i + tag.len();
        }
    }

    /// Parses `text`; the events come in order and are never empty.
    pub fn push(&mut self, text: &str) -> Vec<Event> {
        self.held.push_str(text);
        // Inside a call only a complete tag can change anything.
        if !self.mistral && matches!(self.state, State::Args { .. }) && !text.contains('>') {
            return Vec::new();
        }
        self.drain(false)
    }

    /// End of the stream: releases what was held; an unclosed call becomes literal text.
    pub fn finish(&mut self) -> Vec<Event> {
        self.drain(true)
    }

    /// The Mistral form: a call ends where its JSON object does.
    fn drain_mistral(&mut self, end: bool) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        loop {
            match std::mem::replace(&mut self.state, State::Scan) {
                State::Marked => unreachable!("not a Mistral state"),
                State::Scan => {
                    if let Some(i) = self.held.find(MISTRAL_OPEN) {
                        if i > 0 {
                            out.push(Event::Content(self.held[..i].to_owned()));
                        }
                        self.held.drain(..i + MISTRAL_OPEN.len());
                        self.state = State::Name;
                        continue;
                    }
                    let keep = if end {
                        0
                    } else {
                        crate::reasoning::partial_suffix(&self.held, MISTRAL_OPEN)
                    };
                    let n = self.held.len() - keep;
                    if n > 0 {
                        out.push(Event::Content(self.held[..n].to_owned()));
                        self.held.drain(..n);
                    }
                }
                State::Name => {
                    if let Some(i) = self.held.find(MISTRAL_ARGS) {
                        let name = self.held[..i].trim().to_owned();
                        self.held.drain(..i + MISTRAL_ARGS.len());
                        self.state = State::Args { name };
                        continue;
                    }
                    if end {
                        out.push(Event::Content(format!("{MISTRAL_OPEN}{}", self.held)));
                        self.held.clear();
                    } else {
                        self.state = State::Name;
                    }
                }
                State::Args { name } => {
                    let mut values =
                        serde_json::Deserializer::from_str(&self.held).into_iter::<Value>();
                    match values.next() {
                        Some(Ok(v)) if v.is_object() => {
                            let used = values.byte_offset();
                            self.held.drain(..used);
                            out.push(Event::Call {
                                name,
                                arguments: v.to_string(),
                            });
                            continue;
                        }
                        // the object is not complete yet
                        Some(Err(e)) if e.is_eof() && !end => self.state = State::Args { name },
                        None if !end => self.state = State::Args { name },
                        // not an object: the raw text stays visible
                        _ => {
                            out.push(Event::Content(format!(
                                "{MISTRAL_OPEN}{name}{MISTRAL_ARGS}{}",
                                self.held
                            )));
                            self.held.clear();
                        }
                    }
                }
            }
            break;
        }
        merge(out)
    }

    fn drain(&mut self, end: bool) -> Vec<Event> {
        if self.mistral {
            return self.drain_mistral(end);
        }
        let mut out: Vec<Event> = Vec::new();
        loop {
            match std::mem::replace(&mut self.state, State::Scan) {
                State::Scan => {
                    if self.lead {
                        let t = self.held.trim_start();
                        if let Some(tag) = STRAY.iter().find(|c| t.starts_with(**c)) {
                            // The end of the call's marker, or a closing tag too many.
                            let cut = self.held.len() - t.len() + tag.len();
                            self.held.drain(..cut);
                            continue;
                        }
                        if t.is_empty() && end {
                            self.held.clear();
                            break;
                        }
                        if !end
                            && STRAY
                                .iter()
                                .chain(&[CALL_OPEN, OPEN])
                                .any(|c| c.starts_with(t))
                        {
                            break; // blanks, or maybe the start of a tag
                        }
                        if t.starts_with(CALL_OPEN) || t.starts_with(OPEN) {
                            let blanks = self.held.len() - t.len();
                            self.held.drain(..blanks);
                        }
                    }
                    if let Some((i, tag)) = self.opener() {
                        self.text(&mut out, i);
                        self.held.drain(..tag.len());
                        self.marked = tag == CALL_OPEN;
                        self.state = if self.marked {
                            State::Marked
                        } else {
                            State::Name
                        };
                        continue;
                    }
                    let keep = if end {
                        0
                    } else {
                        crate::reasoning::partial_suffix(&self.held, OPEN)
                            .max(crate::reasoning::partial_suffix(&self.held, CALL_OPEN))
                    };
                    self.text(&mut out, self.held.len() - keep);
                    break;
                }
                State::Marked => {
                    let t = self.held.trim_start();
                    if let Some(rest) = t.strip_prefix(OPEN) {
                        self.held = rest.to_owned();
                        self.state = State::Name;
                        continue;
                    }
                    if !end && [OPEN, CLOSE, CALL_CLOSE].iter().any(|c| c.starts_with(t)) {
                        self.state = State::Marked;
                        break;
                    }
                    if t.starts_with('{') {
                        // {"name": …, "arguments": …}, the form of earlier models.
                        let mut values = serde_json::Deserializer::from_str(t).into_iter::<Value>();
                        match values.next() {
                            Some(Err(e)) if e.is_eof() && !end => {
                                self.state = State::Marked;
                                break;
                            }
                            Some(Ok(v)) => {
                                let used = self.held.len() - t.len() + values.byte_offset();
                                if let Some(call) = self.json_call(&v) {
                                    self.held.drain(..used);
                                    out.push(call);
                                    self.called();
                                    continue;
                                }
                            }
                            _ => {}
                        }
                    }
                    if t.is_empty() || t.starts_with(CLOSE) || t.starts_with(CALL_CLOSE) {
                        self.called(); // an empty call
                    } else {
                        self.literal(&mut out, CALL_OPEN);
                    }
                }
                State::Name => {
                    // A missing `>`: the name ends with its line.
                    let Some(i) = self.held.find(['>', '\n']) else {
                        if end || self.held.len() > MAX_NAME {
                            self.literal(&mut out, OPEN);
                            continue;
                        }
                        self.state = State::Name;
                        break;
                    };
                    let name = self.held[..i].trim().to_owned();
                    let tool = self.resolve(&name);
                    let known = self.tools.is_empty() || tool.is_some();
                    if name.is_empty() || !(self.marked || known) {
                        // Text that quotes the syntax, not a call.
                        self.literal(&mut out, OPEN);
                        continue;
                    }
                    self.held.drain(..i + 1);
                    self.state = State::Args {
                        name: tool.unwrap_or(name),
                    };
                }
                State::Args { name } => {
                    let schema = self.tools.get(&name);
                    let split = split_args(&self.held, schema, true);
                    // The end of the answer: a call quoted in a value may be half of one, and a
                    // value may have lost its closing tag.
                    let split = split
                        .or_else(|| end.then(|| split_args(&self.held, schema, false)).flatten());
                    let found = match split {
                        None if end => self.held.rfind(CLOSE).map(|i| {
                            let args = arguments_to_json(&self.held[..i]);
                            (args, i + CLOSE.len())
                        }),
                        found => found.map(|(params, at, next)| {
                            let args = if params.is_empty() {
                                arguments_to_json(&self.held[..at])
                            } else {
                                params_to_json(&params, schema)
                            };
                            (args, next)
                        }),
                    };
                    if let Some((arguments, next)) = found {
                        self.held.drain(..next);
                        out.push(Event::Call { name, arguments });
                        self.called();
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

    /// Releases the first `n` held bytes as text.
    fn text(&mut self, out: &mut Vec<Event>, n: usize) {
        if n > 0 {
            let t: String = self.held.drain(..n).collect();
            self.literal(out, &t);
        }
    }

    fn literal(&mut self, out: &mut Vec<Event>, t: &str) {
        self.prose.feed(t);
        self.lead = false;
        out.push(Event::Content(t.to_owned()));
    }

    /// After a call: a new line, whatever came before.
    fn called(&mut self) {
        self.lead = true;
        self.prose = Prose::default();
    }

    fn json_call(&self, v: &Value) -> Option<Event> {
        let name = v.get("name")?.as_str()?;
        let name = if self.tools.is_empty() {
            name.to_owned()
        } else {
            self.resolve(name)?
        };
        let args = match v.get("arguments").or_else(|| v.get("parameters")) {
            None | Some(Value::Null) => json!({}),
            Some(Value::String(s)) => serde_json::from_str(s).ok()?,
            Some(a) => a.clone(),
        };
        args.is_object().then(|| Event::Call {
            name,
            arguments: args.to_string(),
        })
    }
}

/// Calls written in the thinking, before its closing tag. A model that does so has acted, not
/// thought: the turn would end with nothing. They count when only blanks (or more calls) follow
/// them in the block and the answer makes no call of its own; anything else stays reasoning.
#[derive(Debug)]
pub struct ThoughtCalls {
    fresh: Parser,
    /// The parser of the calls being read, and their text.
    open: Option<(Parser, String)>,
    calls: Vec<Event>,
    held: String,
    prose: Prose,
}

impl ThoughtCalls {
    /// `parser`: as the answer's, with the tools.
    pub fn new(parser: Parser) -> Self {
        Self {
            fresh: parser,
            open: None,
            calls: Vec::new(),
            held: String::new(),
            prose: Prose::default(),
        }
    }

    /// A piece of the thinking; returns what is certainly reasoning.
    pub fn push(&mut self, text: &str) -> String {
        self.held.push_str(text);
        self.drain(false)
    }

    /// The end of the thinking; `cut`: the output ran out there. The reasoning still held, and
    /// the calls.
    pub fn finish(&mut self, cut: bool) -> (String, Vec<Event>) {
        let mut out = self.drain(true);
        if let Some((mut p, raw)) = self.open.take() {
            let whole = p.idle();
            if !cut {
                self.calls.extend(p.finish());
            }
            let calls = std::mem::take(&mut self.calls);
            let ok = calls.iter().all(|e| matches!(e, Event::Call { .. }));
            if ok && !calls.is_empty() && (whole || !cut) {
                return (out, calls);
            }
            out.push_str(&raw);
        }
        (out, Vec::new())
    }

    fn drain(&mut self, end: bool) -> String {
        let mut out = String::new();
        loop {
            if let Some((p, raw)) = &mut self.open {
                let t = std::mem::take(&mut self.held);
                raw.push_str(&t);
                self.calls.extend(p.push(&t));
                if self.calls.iter().all(|e| matches!(e, Event::Call { .. })) {
                    return out;
                }
                // Text after the call: it was part of the thoughts.
                let (_, raw) = self.open.take().expect("just matched");
                self.calls.clear();
                let tag = first_tag(&raw, &[OPEN, CALL_OPEN]).map_or(0, |(i, t)| i + t.len());
                self.prose.feed(&raw[..tag]);
                out.push_str(&raw[..tag]);
                self.held = raw[tag..].to_owned();
            }
            let Some((i, tag)) = first_tag(&self.held, &[OPEN, CALL_OPEN]) else {
                let keep = if end {
                    0
                } else {
                    crate::reasoning::partial_suffix(&self.held, OPEN)
                        .max(crate::reasoning::partial_suffix(&self.held, CALL_OPEN))
                };
                let t: String = self.held.drain(..self.held.len() - keep).collect();
                self.prose.feed(&t);
                out.push_str(&t);
                return out;
            };
            let t: String = self.held.drain(..i).collect();
            self.prose.feed(&t);
            out.push_str(&t);
            if self.prose.at_line_start() && !self.prose.quoted() {
                self.open = Some((self.fresh.clone(), String::new()));
            } else {
                self.held.drain(..tag.len());
                self.prose.feed(tag);
                out.push_str(tag);
            }
        }
    }
}

/// What the request's `tool_choice` asks of the answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Choice {
    /// The model decides.
    Auto,
    /// No calls: the tools stay out of the prompt.
    None,
    /// A call to any tool.
    Required,
    /// A call to this one.
    Named(String),
}

/// Reads `tool_choice`. A shape we do not know leaves the choice to the model; a tool the
/// request does not declare is an error.
pub fn choice(v: Option<&Value>, tools: Option<&Value>) -> Result<Choice, String> {
    let names: Vec<&str> = tools
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|t| t.get("function").unwrap_or(t).get("name")?.as_str())
        .collect();
    match v {
        Some(Value::String(s)) if s == "none" => Ok(Choice::None),
        Some(Value::String(s)) if s == "required" => match names[..] {
            [] => Err("tool_choice is \"required\" but there are no tools".into()),
            [one] => Ok(Choice::Named(one.to_owned())),
            _ => Ok(Choice::Required),
        },
        Some(Value::Object(o)) => {
            let f = o.get("function").and_then(|f| f.get("name"));
            match f.or_else(|| o.get("name")).and_then(Value::as_str) {
                Some(n) if names.contains(&n) => Ok(Choice::Named(n.to_owned())),
                Some(n) => Err(format!("tool_choice names {n:?}, which is not in tools")),
                None => Ok(Choice::Auto),
            }
        }
        _ => Ok(Choice::Auto),
    }
}

/// The start of a call the server writes for the model, for a [`Choice`] that demands one.
pub fn opening(choice: &Choice, mistral: bool) -> Option<String> {
    match (choice, mistral) {
        (Choice::Auto | Choice::None, _) => None,
        (Choice::Required, true) => Some(MISTRAL_OPEN.into()),
        (Choice::Named(n), true) => Some(format!("{MISTRAL_OPEN}{n}{MISTRAL_ARGS}")),
        (Choice::Required, false) => Some(format!("{CALL_OPEN}\n")),
        (Choice::Named(n), false) => Some(format!("{CALL_OPEN}\n{OPEN}{n}>\n")),
    }
}

/// The parameters of a call (name, raw value).
type Params<'a> = Vec<(&'a str, &'a str)>;

/// Splits the text after a function tag into its parameters; also where the arguments end and
/// where the text after the call starts. `None`: the end is not there yet. `nested`: the tags of a
/// whole call quoted in a value belong to the value.
fn split_args<'a>(
    s: &'a str,
    schema: Option<&Value>,
    nested: bool,
) -> Option<(Params<'a>, usize, usize)> {
    let mut params = Vec::new();
    if s.trim_start().starts_with('{') {
        // JSON arguments: a closing tag inside a string leaves the object incomplete.
        return s.match_indices(CLOSE).find_map(|(i, _)| {
            let cut = serde_json::from_str::<Value>(s[..i].trim()).is_err_and(|e| e.is_eof());
            (!cut).then(|| (Vec::new(), i, i + CLOSE.len()))
        });
    }
    let mut at = 0;
    loop {
        let (i, tag) = first_tag(&s[at..], &[OPENP, CLOSE, CALL_CLOSE])?;
        let i = at + i;
        if tag == CLOSE {
            return Some((params, i, i + CLOSE.len()));
        }
        if tag == CALL_CLOSE {
            return Some((params, i, i));
        }
        let name = i + OPENP.len();
        let value = name + s[name..].find('>')? + 1;
        let pname = s[name..value - 1].trim();
        let types = declared(schema.and_then(|p| p.get(pname)), 0);
        let string = types.is_empty() || types.iter().any(|t| t == "string");
        let mut from = value;
        let stop = loop {
            let (k, tag) = first_tag(&s[from..], &[CLOSEP, CLOSE])?;
            let (k, next) = (from + k, from + k + tag.len());
            let rest = s[next..].trim_start();
            if nested && inside_quoted_call(&s[value..k]) {
                from = next;
                continue;
            }
            if tag == CLOSE {
                // Quoted, unless the call's marker closes too: then `</parameter>` is missing.
                if rest.starts_with(CALL_CLOSE) {
                    params.push((pname, &s[value..k]));
                    return Some((params, k, next));
                }
            } else {
                let (skip, after) = first_tag(rest, &[CLOSEP, OPENP, CLOSE, CALL_CLOSE])?;
                // Text may follow a closing tag placed as the opening one is (on a line of its
                // own or not); another `</parameter>` first means this one was quoted.
                let placed = !s[value..].starts_with('\n') || s[..k].ends_with('\n');
                // The same parameter again: a quoted pair, unless there is no text to quote it.
                let again = string && skip == 0 && after == OPENP && {
                    let n = rest[OPENP.len()..].split('>').next().unwrap_or("");
                    n.trim() == pname
                };
                if after != CLOSEP && !again && (skip == 0 || placed) {
                    at = next;
                    break k;
                }
            }
            from = next;
        };
        params.push((pname, &s[value..stop]));
    }
}

/// Whether `value`, up to a closing tag, has opened a call it has not closed.
fn inside_quoted_call(value: &str) -> bool {
    let opened = value
        .match_indices(OPEN)
        .filter(|&(i, _)| {
            let Some((name, rest)) = value[i + OPEN.len()..].split_once('>') else {
                return false;
            };
            let rest = rest.trim_start();
            !name.is_empty()
                && !name.contains(|c: char| c.is_whitespace() || c == '<')
                && (rest.is_empty() || rest.starts_with(OPENP) || rest.starts_with(CLOSE))
        })
        .count();
    opened > value.matches(CLOSE).count()
}

/// The JSON types a parameter's schema allows; empty: not said.
fn declared(p: Option<&Value>, depth: usize) -> Vec<String> {
    let Some(p) = p.filter(|_| depth < 8) else {
        return Vec::new();
    };
    match p.get("type") {
        Some(Value::String(t)) => return vec![t.clone()],
        Some(Value::Array(ts)) => {
            return ts
                .iter()
                .filter_map(Value::as_str)
                .map(Into::into)
                .collect();
        }
        _ => {}
    }
    let mut out = Vec::new();
    let any = p.get("anyOf").or_else(|| p.get("oneOf"));
    for b in any.and_then(Value::as_array).into_iter().flatten() {
        let t = declared(Some(b), depth + 1);
        if t.is_empty() {
            return t; // a branch that does not say
        }
        out.extend(t);
    }
    out
}

/// A parameter's text as a value of its declared `types`. `None`: left empty, or a `null` its
/// type does not allow; the parameter is as good as not written.
fn typed(v: &str, types: &[String]) -> Option<Value> {
    let is = |t: &str| types.iter().any(|d| d == t);
    let t = v.trim();
    let json = serde_json::from_str::<Value>(t).ok();
    let text = || Some(Value::String(v.to_owned()));
    if types.is_empty() {
        return match json {
            Some(j) if j.is_object() || j.is_array() => Some(j),
            _ => text(),
        };
    }
    if is("string") {
        return text();
    }
    if t.is_empty() || ["null", "None"].contains(&t) {
        return is("null").then_some(Value::Null);
    }
    // Python's spelling
    if is("boolean") && ["True", "False"].contains(&t) {
        return Some((t == "True").into());
    }
    let fits = |j: &Value| match j {
        Value::Object(_) => is("object"),
        Value::Array(_) => is("array"),
        Value::Bool(_) => is("boolean"),
        Value::Number(n) => is("number") || (is("integer") && !n.is_f64()),
        _ => false,
    };
    match json {
        Some(j) if fits(&j) => return Some(j),
        // an object or a list written as a JSON string of itself
        Some(Value::String(inner)) => {
            if let Ok(j) = serde_json::from_str::<Value>(&inner)
                && (j.is_object() || j.is_array())
                && fits(&j)
            {
                return Some(j);
            }
        }
        _ => {}
    }
    if is("integer") {
        let whole = t.parse::<f64>().ok().filter(|f| f.fract() == 0.0);
        let n = t.parse::<i64>().ok();
        if let Some(n) = n.or_else(|| whole.filter(|f| f.abs() < 9e15).map(|f| f as i64)) {
            return Some(n.into());
        }
    }
    if is("number")
        && let Some(n) = t.parse::<f64>().ok().and_then(serde_json::Number::from_f64)
    {
        return Some(n.into());
    }
    text()
}

/// The first of `tags` in `s`, and where it is.
fn first_tag<'t>(s: &str, tags: &[&'t str]) -> Option<(usize, &'t str)> {
    tags.iter()
        .filter_map(|&t| s.find(t).map(|i| (i, t)))
        .min_by_key(|t| t.0)
}

/// The parameters as a JSON object string (a repeated name keeps the last value). The template
/// puts each value on lines of its own: only those two line breaks go, the value's blanks stay.
/// `schema`: the parameters' schemas; a value whose type is declared becomes that type if it
/// reads as one, and stays text if it is a string.
fn params_to_json(params: &Params<'_>, schema: Option<&Value>) -> String {
    let mut map = serde_json::Map::new();
    for &(name, raw) in params {
        if name.is_empty() {
            continue;
        }
        let v = raw.strip_prefix('\n').unwrap_or(raw);
        let v = v.strip_suffix('\n').unwrap_or(v);
        let types = declared(schema.and_then(|s| s.get(name)), 0);
        match typed(v, &types) {
            Some(val) => {
                map.insert(name.to_owned(), val);
            }
            None => {
                map.remove(name);
            }
        }
    }
    // All the arguments as one object, under a name the tool does not have.
    if map.len() == 1
        && schema.is_some_and(|s| s.is_object() && s.get("arguments").is_none())
        && let Some(Value::Object(inner)) = map.get("arguments")
    {
        map = inner.clone();
    }
    Value::Object(map).to_string()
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

/// An id no other call has, of this answer or of any before: clients match results to calls by it
/// over a whole conversation. Nine letters and digits, the only form Mistral's templates take.
fn call_id() -> String {
    static KEY: OnceLock<std::hash::RandomState> = OnceLock::new();
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let mut h = KEY.get_or_init(Default::default).hash_one(n);
    (0..9)
        .map(|_| {
            let c = char::from_digit((h % 36) as u32, 36).expect("below 36");
            h /= 36;
            c
        })
        .collect()
}

/// One entry of the OpenAI `tool_calls` array, shared by the full response and the stream deltas:
/// a fresh id (the native syntax carries none), the arguments as a JSON object
/// string (empty becomes `{}`).
pub fn delta_call(index: usize, name: &str, arguments: &str) -> Value {
    json!({
        "index": index,
        "id": call_id(),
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
/// go back through the template. A call cut short by the output limit keeps the members it got
/// ([`cut_object`]); any other text goes under `arguments`: one odd call must not make the whole
/// conversation unusable. Messages without `tool_calls` are untouched.
pub fn normalize_tool_arguments(messages: &mut [Value]) {
    for m in messages.iter_mut() {
        let Some(calls) = m.get_mut("tool_calls").and_then(Value::as_array_mut) else {
            continue;
        };
        for c in calls.iter_mut() {
            let Some(slot) = c.get_mut("function").and_then(|f| f.get_mut("arguments")) else {
                continue;
            };
            *slot = match slot.take() {
                Value::Object(o) => Value::Object(o),
                Value::Null => json!({}),
                Value::String(s) if s.trim().is_empty() => json!({}),
                Value::String(s) => match serde_json::from_str::<Value>(&s) {
                    Ok(v) if v.is_object() => v,
                    Err(e) if e.is_eof() && s.trim_start().starts_with('{') => cut_object(&s),
                    _ => json!({"arguments": s}),
                },
                other => json!({"arguments": other.to_string()}),
            };
        }
    }
}

/// The members of a JSON object whose text stops halfway: the complete ones, and a last string as
/// far as it goes.
fn cut_object(s: &str) -> Value {
    // The last comma between members, and whether the text stops inside a member's string.
    let (mut depth, mut string, mut escape) = (0usize, false, false);
    let (mut comma, mut value) = (None, false);
    for (i, b) in s.bytes().enumerate() {
        if string {
            match b {
                _ if escape => escape = false,
                b'\\' => escape = true,
                b'"' => string = false,
                _ => {}
            }
            continue;
        }
        match b {
            b'"' => string = true,
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth = depth.saturating_sub(1),
            b',' if depth == 1 => (comma, value) = (Some(i), false),
            b':' if depth == 1 => value = true,
            _ => {}
        }
    }
    let parse = |t: String| serde_json::from_str::<Value>(&t).ok();
    let mut whole = None;
    if depth == 1 && value && string {
        // An escape may be cut too: at most `\uXXXX\uXXX`.
        whole = (0..12)
            .filter_map(|n| s.get(..s.len().checked_sub(n)?))
            .find_map(|t| parse(format!("{t}\"}}")));
    } else if depth == 1 && value && s.trim_end().ends_with(['"', '}', ']']) {
        whole = parse(format!("{s}}}"));
    }
    whole
        .or_else(|| parse(format!("{}}}", &s[..comma?])))
        .unwrap_or_else(|| json!({}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mistral_calls_across_chunks() {
        let mut p = Parser::mistral();
        let mut events = Vec::new();
        for ch in [
            "Sure. [TOOL_",
            "CALLS]get_weather[AR",
            "GS]{\"city\": \"Ro",
            "me\"}[TOOL_CALLS]now[ARGS]{}",
        ] {
            events.extend(p.push(ch));
        }
        events.extend(p.finish());
        let call = |n: &str, a: &str| Event::Call {
            name: n.into(),
            arguments: a.into(),
        };
        assert_eq!(
            events,
            [
                Event::Content("Sure. ".into()),
                call("get_weather", r#"{"city":"Rome"}"#),
                call("now", "{}"),
            ]
        );
        // an unfinished call stays as text
        let mut p = Parser::mistral();
        let mut events = p.push("[TOOL_CALLS]f[ARGS]{\"a\":");
        events.extend(p.finish());
        assert_eq!(
            events,
            [Event::Content("[TOOL_CALLS]f[ARGS]{\"a\":".into())]
        );
    }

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
        // Without `</parameter>` or `</tool_call>` the tag may be part of the value: decided at the end.
        let mut p = Parser::new();
        assert!(
            p.push(r#"<function=f><parameter=a>1</function>"#)
                .is_empty()
        );
        assert_eq!(
            p.finish(),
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
        let id = |i: usize| v[i]["id"].as_str().unwrap().to_owned();
        assert_ne!(id(0), id(1));
        assert_eq!(id(0).len(), 9);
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
    fn arguments_that_are_no_object_are_kept_under_a_name() {
        let mut m = vec![json!({"role": "assistant", "tool_calls": [
            {"function": {"name": "a", "arguments": "just text"}},
            {"function": {"name": "b", "arguments": "[1,2]"}},
            {"function": {"name": "c", "arguments": ""}},
            {"function": {"name": "d", "arguments": {"already": "dict"}}}
        ]})];
        normalize_tool_arguments(&mut m);
        assert_eq!(
            m[0]["tool_calls"][0]["function"]["arguments"],
            json!({"arguments": "just text"})
        );
        assert_eq!(
            m[0]["tool_calls"][1]["function"]["arguments"],
            json!({"arguments": "[1,2]"})
        );
        assert_eq!(m[0]["tool_calls"][2]["function"]["arguments"], json!({}));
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

    /// Every way of cutting the stream gives the same events (texts joined).
    fn parse(tools: &Value, raw: &str) -> Vec<Event> {
        let run = |n: usize| {
            let mut p = Parser::new().with_tools(tools);
            let chars: Vec<char> = raw.chars().collect();
            let mut ev: Vec<Event> = Vec::new();
            for c in chars.chunks(n) {
                ev.extend(p.push(&c.iter().collect::<String>()));
            }
            ev.extend(p.finish());
            merge(ev)
        };
        let whole = run(usize::MAX);
        for n in [1, 2, 3, 7, 20] {
            assert_eq!(run(n), whole, "pieces of {n} characters");
        }
        whole
    }

    fn tools() -> Value {
        json!([
            {"type": "function", "function": {"name": "write", "parameters": {"properties": {
                "path": {"type": "string"}, "content": {"type": "string"}}}}},
            {"type": "function", "function": {"name": "wait", "parameters": {"properties": {
                "seconds": {"type": "integer"}, "quiet": {"type": ["boolean", "null"]}}}}}
        ])
    }

    fn call(name: &str, args: Value) -> Event {
        Event::Call {
            name: name.into(),
            arguments: args.to_string(),
        }
    }

    #[test]
    fn a_value_may_quote_the_call_syntax() {
        let content = "re.compile(r\"<function=([^>]*)>(.*?)</function>\")\n# <parameter=x>1</parameter> and\n</function>\nend";
        let raw = format!(
            "Ok.\n\n<tool_call>\n<function=write>\n<parameter=path>\na.py\n</parameter>\n<parameter=content>\n{content}\n</parameter>\n</function>\n</tool_call>"
        );
        assert_eq!(
            parse(&tools(), &raw),
            [
                Event::Content("Ok.\n\n".into()),
                call("write", json!({"path": "a.py", "content": content})),
            ]
        );
    }

    #[test]
    fn stray_closing_tags_and_blanks_around_calls_are_dropped() {
        let one =
            "<tool_call>\n<function=wait>\n<parameter=seconds>\n5\n</parameter>\n</function>\n";
        let raw = format!("\n{one}</function>\n</tool_call>\n{one}</tool_call>\n");
        let c = call("wait", json!({"seconds": 5}));
        assert_eq!(parse(&tools(), &raw), [c.clone(), c]);
        assert_eq!(parse(&tools(), "</function>\n"), []);
        assert_eq!(parse(&tools(), "</function>\n\nYes."), content("\n\nYes."));
        assert_eq!(
            parse(&tools(), "<tool_call>\n</function>\n</tool_call>"),
            []
        );
        // in the middle of a text they are the text's
        let text = "Close it with </function> here.";
        assert_eq!(parse(&tools(), text), content(text));
    }

    #[test]
    fn quoted_syntax_is_not_a_call_unless_it_names_a_tool() {
        let text = "Write `<function=x>` then `</function>`.";
        assert_eq!(parse(&tools(), text), content(text));
        assert_eq!(
            parse(&tools(), "<function=wait>\n</function>"),
            [call("wait", json!({}))]
        );
        // with its marker an unknown name reaches the client, which can answer with an error
        assert_eq!(
            parse(
                &tools(),
                "<tool_call>\n<function=nope>\n</function>\n</tool_call>"
            ),
            [call("nope", json!({}))]
        );
    }

    #[test]
    fn values_keep_their_blanks_and_take_the_declared_types() {
        let wrap =
            |f: &str, p: &str| format!("<tool_call>\n<function={f}>\n{p}</function>\n</tool_call>");
        let raw = wrap(
            "write",
            "<parameter=path>\np.json\n</parameter>\n<parameter=content>\n    {\"a\": 1}\n\n</parameter>\n",
        );
        assert_eq!(
            parse(&tools(), &raw),
            [call(
                "write",
                json!({"path": "p.json", "content": "    {\"a\": 1}\n"})
            )]
        );
        let raw = wrap(
            "wait",
            "<parameter=seconds>\n20\n</parameter>\n<parameter=quiet>\ntrue\n</parameter>\n",
        );
        assert_eq!(
            parse(&tools(), &raw),
            [call("wait", json!({"seconds": 20, "quiet": true}))]
        );
        let raw = wrap("wait", "<parameter=seconds>\nsoon\n</parameter>\n");
        assert_eq!(
            parse(&tools(), &raw),
            [call("wait", json!({"seconds": "soon"}))]
        );
    }

    #[test]
    fn a_missing_parameter_close_ends_with_the_call_marker() {
        let raw = "<tool_call>\n<function=write>\n<parameter=path>\na\n</function>\n</tool_call>\n<tool_call>\n<function=wait>\n</function>\n</tool_call>";
        assert_eq!(
            parse(&tools(), raw),
            [call("write", json!({"path": "a"})), call("wait", json!({}))]
        );
    }

    #[test]
    fn json_arguments_may_quote_the_closing_tag() {
        assert_eq!(
            parse(
                &tools(),
                "<function=write>{\"content\": \"</function> x\"}</function>"
            ),
            [call("write", json!({"content": "</function> x"}))]
        );
    }

    fn wrap(f: &str, p: &str) -> String {
        format!("<tool_call>\n<function={f}>\n{p}</function>\n</tool_call>")
    }

    #[test]
    fn an_example_in_code_is_not_a_call() {
        let one = wrap("wait", "<parameter=seconds>\n5\n</parameter>\n");
        for text in [
            format!("So:\n```xml\n{one}\n```\nDone."),
            format!("So:\n~~~\n```\n{one}\n~~~\nDone."),
            "Write `<tool_call>` then `<function=wait>` and `</function>`.".to_owned(),
            "The tag <function=wait> opens it.".to_owned(),
        ] {
            assert_eq!(parse(&tools(), &text), content(&text));
        }
        // the block is closed: a call again
        assert_eq!(
            parse(&tools(), &format!("```\nx\n```\n{one}")),
            [
                Event::Content("```\nx\n```\n".into()),
                call("wait", json!({"seconds": 5}))
            ]
        );
    }

    #[test]
    fn a_value_may_quote_a_whole_call() {
        let quoted = wrap("wait", "<parameter=seconds>\n5\n</parameter>\n");
        let text = format!("# doc\n{quoted}\n\n{quoted}\nend");
        let p = format!(
            "<parameter=content>\n{text}\n</parameter>\n<parameter=path>\na\n</parameter>\n"
        );
        assert_eq!(
            parse(&tools(), &wrap("write", &p)),
            [call("write", json!({"content": text, "path": "a"}))]
        );
        // half of one: known only at the end of the answer
        let text = "<function=wait>\n<parameter=seconds>";
        let p = format!("<parameter=content>\n{text}\n</parameter>\n");
        assert_eq!(
            parse(&tools(), &wrap("write", &p)),
            [call("write", json!({"content": text}))]
        );
    }

    #[test]
    fn misspelt_names_of_a_declared_tool() {
        let t = json!([
            {"function": {"name": "write"}},
            {"function": {"name": "mcp__pg__nav"}},
            {"function": {"name": "mcp__a__list"}},
            {"function": {"name": "mcp__b__list"}}
        ]);
        for (written, meant) in [
            ("tools.write", "write"),
            ("functions.write", "write"),
            ("mcp_pg_nav", "mcp__pg__nav"),
            ("mcp.pg.nav", "mcp__pg__nav"),
            ("nav", "mcp__pg__nav"),
            // two tools it could be, or none: as written
            ("list", "list"),
            ("rite", "rite"),
        ] {
            assert_eq!(parse(&t, &wrap(written, "")), [call(meant, json!({}))]);
        }
    }

    #[test]
    fn values_of_union_and_python_types() {
        let t = json!([{"function": {"name": "f", "parameters": {"properties": {
            "n": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "b": {"type": "boolean"}, "x": {"type": "number"}, "l": {"type": "array"},
            "s": {"type": "string"}, "a": {"type": "object"}
        }}}}]);
        let p = |ps: &[(&str, &str)]| {
            let body: String = ps
                .iter()
                .map(|(k, v)| format!("<parameter={k}>\n{v}\n</parameter>\n"))
                .collect();
            parse(&t, &wrap("f", &body))
        };
        assert_eq!(
            p(&[("n", "5"), ("b", "True"), ("x", ".5"), ("s", "null")]),
            [call("f", json!({"n": 5, "b": true, "x": 0.5, "s": "null"}))]
        );
        assert_eq!(
            p(&[("n", "None"), ("b", ""), ("x", "3"), ("l", r#""[1]""#)]),
            [call("f", json!({"n": null, "x": 3, "l": [1]}))]
        );
        assert_eq!(p(&[("n", "7.0")]), [call("f", json!({"n": 7}))]);
        // written twice: the later one counts
        assert_eq!(p(&[("n", "1"), ("n", "2")]), [call("f", json!({"n": 2}))]);
        // the whole object under one invented name
        assert_eq!(
            p(&[("arguments", r#"{"n": 1}"#)]),
            [call("f", json!({"n": 1}))]
        );
    }

    #[test]
    fn a_json_object_between_the_markers_is_a_call() {
        let raw = r#"<tool_call>
{"name": "wait", "arguments": {"seconds": 5}}
</tool_call>"#;
        assert_eq!(parse(&tools(), raw), [call("wait", json!({"seconds": 5}))]);
        let raw = r#"<tool_call>{"name": "nope"}</tool_call>"#;
        assert_eq!(parse(&tools(), raw), content(raw));
    }

    /// The reasoning and the calls of a thinking block, the same however it is cut.
    fn think(raw: &str, cut: bool) -> (String, Vec<Event>) {
        let run = |n: usize| {
            let mut t = ThoughtCalls::new(Parser::new().with_tools(&tools()));
            let chars: Vec<char> = raw.chars().collect();
            let mut text = String::new();
            for c in chars.chunks(n) {
                text += &t.push(&c.iter().collect::<String>());
            }
            let (rest, calls) = t.finish(cut);
            (text + &rest, calls)
        };
        let whole = run(usize::MAX);
        for n in [1, 3, 11] {
            assert_eq!(run(n), whole, "pieces of {n} characters");
        }
        whole
    }

    #[test]
    fn a_call_at_the_end_of_the_thinking_counts() {
        let one = wrap("wait", "<parameter=seconds>\n5\n</parameter>\n");
        let c = call("wait", json!({"seconds": 5}));
        let bare = "<function=wait>\n<parameter=seconds>\n5\n</parameter>\n</function>";
        for (raw, n) in [
            (format!("Plan.\n{one}\n"), 1),
            (format!("Plan.\n{one}\n{one}"), 2),
            (format!("Plan.\n{bare}\n"), 1),
        ] {
            assert_eq!(think(&raw, false), ("Plan.\n".into(), vec![c.clone(); n]));
        }
        for raw in [
            format!("Plan.\n{one}\nNo, wait."),
            format!("As in\n```\n{one}\n```\n"),
            "I could use `<function=wait>` here".to_owned(),
            "<function=nope>\n</function>".to_owned(),
        ] {
            assert_eq!(think(&raw, false), (raw, Vec::new()));
        }
        // a first try that turns into thoughts, then the call
        assert_eq!(
            think(&format!("{one}\nNo.\n{one}"), false),
            (format!("{one}\nNo.\n"), vec![c.clone()])
        );
        // the output ran out: only whole calls
        assert_eq!(think(&one, true), (String::new(), vec![c]));
        let half = &one[..one.len() - 30];
        assert_eq!(think(half, true), (half.to_owned(), Vec::new()));
    }

    #[test]
    fn a_call_cut_short_goes_back_with_what_it_had() {
        for (raw, kept) in [
            (
                r#"{"path": "a", "content": "line\nha"#,
                json!({"path": "a", "content": "line\nha"}),
            ),
            (
                r#"{"path": "a", "content": "x\u00"#,
                json!({"path": "a", "content": "x"}),
            ),
            (r#"{"path": "a", "n": 12"#, json!({"path": "a"})),
            (r#"{"l": [1, 2], "m": {"a": [1,"#, json!({"l": [1, 2]})),
            (r#"{"l": [1, 2]"#, json!({"l": [1, 2]})),
            (r#"{"pa"#, json!({})),
            ("{", json!({})),
            (r#"{"a": }"#, json!({"arguments": r#"{"a": }"#})),
        ] {
            let mut m = vec![json!({"tool_calls": [{"function": {"arguments": raw}}]})];
            normalize_tool_arguments(&mut m);
            assert_eq!(
                m[0]["tool_calls"][0]["function"]["arguments"], kept,
                "{raw}"
            );
        }
    }

    #[test]
    fn tool_choice_shapes() {
        let t = tools();
        let c = |v: Value| choice(Some(&v), Some(&t));
        assert_eq!(choice(None, Some(&t)), Ok(Choice::Auto));
        assert_eq!(c(json!("auto")), Ok(Choice::Auto));
        assert_eq!(c(json!("none")), Ok(Choice::None));
        assert_eq!(c(json!("required")), Ok(Choice::Required));
        let named = json!({"type": "function", "function": {"name": "wait"}});
        assert_eq!(c(named), Ok(Choice::Named("wait".into())));
        assert!(c(json!({"type": "function", "function": {"name": "nope"}})).is_err());
        assert!(choice(Some(&json!("required")), None).is_err());
        let open = opening(&Choice::Named("wait".into()), false).unwrap();
        let rest = "<parameter=seconds>\n5\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(
            parse(&t, &format!("{open}{rest}")),
            [call("wait", json!({"seconds": 5}))]
        );
    }
}

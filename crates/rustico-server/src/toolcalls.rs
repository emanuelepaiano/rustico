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
//! Known limitations: a value quoting a whole call, closing tags included, ends there;
//! `tool_choice` is not honoured — calls are parsed whenever the request carries `tools`.

use std::collections::HashMap;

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

/// Incremental parser of native tool-call syntax. See the module docs.
#[derive(Debug)]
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
                        if let Some(tag) = [CLOSE, CALL_CLOSE].iter().find(|c| t.starts_with(**c)) {
                            // The end of the call's marker, or a closing tag too many.
                            let cut = self.held.len() - t.len() + tag.len();
                            self.held.drain(..cut);
                            continue;
                        }
                        if t.is_empty() && end {
                            self.held.clear();
                            break;
                        }
                        let tags = [CLOSE, CALL_CLOSE, CALL_OPEN, OPEN];
                        if !end && tags.iter().any(|c| c.starts_with(t)) {
                            break; // blanks, or maybe the start of a tag
                        }
                        if t.starts_with(CALL_OPEN) || t.starts_with(OPEN) {
                            let blanks = self.held.len() - t.len();
                            self.held.drain(..blanks);
                        }
                    }
                    let open = self.held.find(OPEN).map(|i| (i, OPEN, State::Name));
                    let mark = self
                        .held
                        .find(CALL_OPEN)
                        .map(|i| (i, CALL_OPEN, State::Marked));
                    let first = [open, mark].into_iter().flatten().min_by_key(|t| t.0);
                    if let Some((i, tag, next)) = first {
                        self.text(&mut out, i);
                        self.held.drain(..tag.len());
                        self.marked = tag == CALL_OPEN;
                        self.state = next;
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
                    if t.is_empty() || t.starts_with(CLOSE) || t.starts_with(CALL_CLOSE) {
                        self.lead = true; // an empty call
                    } else {
                        self.lead = false;
                        out.push(Event::Content(CALL_OPEN.to_owned()));
                    }
                }
                State::Name => {
                    // A missing `>`: the name ends with its line.
                    let Some(i) = self.held.find(['>', '\n']) else {
                        if end || self.held.len() > MAX_NAME {
                            out.push(Event::Content(OPEN.to_owned()));
                            self.lead = false;
                            continue;
                        }
                        self.state = State::Name;
                        break;
                    };
                    let name = self.held[..i].trim().to_owned();
                    let known = self.tools.is_empty() || self.tools.contains_key(&name);
                    if name.is_empty() || !(self.marked || known) {
                        // Text that quotes the syntax, not a call.
                        out.push(Event::Content(OPEN.to_owned()));
                        self.lead = false;
                        continue;
                    }
                    self.held.drain(..i + 1);
                    self.state = State::Args { name };
                }
                State::Args { name } => {
                    let schema = self.tools.get(&name);
                    let found = match split_args(&self.held) {
                        // The end of the answer: a value may have lost its closing tag.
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
                        self.lead = true;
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
            out.push(Event::Content(self.held.drain(..n).collect()));
            self.lead = false;
        }
    }
}

/// The parameters of a call (name, raw value).
type Params<'a> = Vec<(&'a str, &'a str)>;

/// Splits the text after a function tag into its parameters; also where the arguments end and
/// where the text after the call starts. `None`: the end is not there yet.
fn split_args(s: &str) -> Option<(Params<'_>, usize, usize)> {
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
        let mut from = value;
        let stop = loop {
            let (k, tag) = first_tag(&s[from..], &[CLOSEP, CLOSE])?;
            let (k, next) = (from + k, from + k + tag.len());
            let rest = s[next..].trim_start();
            if tag == CLOSE {
                // Quoted, unless the call's marker closes too: then `</parameter>` is missing.
                if rest.starts_with(CALL_CLOSE) {
                    params.push((s[name..value - 1].trim(), &s[value..k]));
                    return Some((params, k, next));
                }
            } else {
                let (skip, after) = first_tag(rest, &[CLOSEP, OPENP, CLOSE, CALL_CLOSE])?;
                // Text may follow a closing tag placed as the opening one is (on a line of its
                // own or not); another `</parameter>` first means this one was quoted.
                let placed = !s[value..].starts_with('\n') || s[..k].ends_with('\n');
                if after != CLOSEP && (skip == 0 || placed) {
                    at = next;
                    break k;
                }
            }
            from = next;
        };
        params.push((s[name..value - 1].trim(), &s[value..stop]));
    }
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
        let declared = schema.and_then(|s| s.get(name)).and_then(|p| p.get("type"));
        let is = |t: &str| match declared {
            Some(Value::String(d)) => d == t,
            Some(Value::Array(ds)) => ds.iter().any(|d| d == t),
            _ => false,
        };
        let text = || Value::String(v.to_owned());
        let val = match serde_json::from_str::<Value>(v.trim()) {
            _ if is("string") => text(),
            Ok(j) if declared.is_none() && (j.is_object() || j.is_array()) => j,
            Ok(j)
                if (j.is_object() && is("object"))
                    || (j.is_array() && is("array"))
                    || (j.is_boolean() && is("boolean"))
                    || (j.is_null() && is("null"))
                    || (j.is_number() && is("number"))
                    || ((j.is_i64() || j.is_u64()) && is("integer")) =>
            {
                j
            }
            _ => text(),
        };
        map.insert(name.to_owned(), val);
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

/// One entry of the OpenAI `tool_calls` array, shared by the full response and the stream deltas:
/// sequential `call_0…` ids (the native syntax carries none), the arguments as a JSON object
/// string (empty becomes `{}`).
pub fn delta_call(index: usize, name: &str, arguments: &str) -> Value {
    json!({
        "index": index,
        "id": format!("call_{index}"),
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
        assert_eq!(v[0]["id"], "call_0");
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
}

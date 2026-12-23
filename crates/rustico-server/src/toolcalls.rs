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
const MISTRAL_OPEN: &str = "[TOOL_CALLS]";
const MISTRAL_ARGS: &str = "[ARGS]";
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

/// Incremental parser of native tool-call syntax. See the module docs.
#[derive(Debug)]
pub struct Parser {
    state: State,
    held: String,
    mistral: bool,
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
        }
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
}

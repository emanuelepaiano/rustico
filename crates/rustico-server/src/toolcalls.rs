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
//! Known limitations (v1): the first `</function>` closes a call (a nested one inside the
//! arguments stays in the argument text); `tool_choice` is not honoured — calls are parsed
//! whenever the request carries `tools`; arguments are passed through as the model wrote them
//! (trimmed; empty becomes `{}`) without JSON validation.

use serde_json::{Value, json};

/// What the parser makes of a piece of generated text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// Ordinary assistant text.
    Content(String),
    /// One complete call: the function name and the raw argument text, trimmed.
    Call { name: String, arguments: String },
}

const OPEN: &str = "<function=";
const CLOSE: &str = "</function>";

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
                        let args = self.held[..i].trim().to_owned();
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
/// sequential `call_0…` ids (the native syntax carries none), the arguments as the model wrote
/// them (trimmed; empty becomes `{}`).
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

#[cfg(test)]
mod tests {
    use super::*;

    fn content(s: &str) -> Vec<Event> {
        vec![Event::Content(s.to_owned())]
    }

    const CALL1: &str = "<function=get_weather>\n{\"city\": \"Rome\"}\n</function>";

    #[test]
    fn single_call_with_json_arguments() {
        let mut p = Parser::new();
        assert_eq!(
            p.push(CALL1),
            vec![Event::Call {
                name: "get_weather".into(),
                arguments: "{\"city\": \"Rome\"}".into(),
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
                arguments: "{\"city\": \"Rome\"}".into(),
            }]
        );
    }

    #[test]
    fn prose_around_and_between_calls() {
        let mut p = Parser::new();
        let mut ev = p.push("Sure! ");
        ev.extend(p.push("<function=a>x</function>"));
        ev.extend(p.push(" and "));
        ev.extend(p.push("<function=b>\n</function> done."));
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
                    arguments: String::new(),
                },
                Event::Content(" done.".into()),
            ]
        );
    }

    #[test]
    fn unclosed_call_at_finish_is_literal_text() {
        let mut p = Parser::new();
        let ev = p.push("text <function=foo>123");
        assert_eq!(ev, content("text "));
        assert_eq!(p.finish(), content("<function=foo>123"));
    }

    #[test]
    fn partial_open_tag_is_held_at_chunk_boundary() {
        let mut p = Parser::new();
        assert_eq!(p.push("hello <functio"), content("hello "));
        assert!(p.push("n=x>\n").is_empty());
        assert_eq!(
            p.push("</function>"),
            vec![Event::Call {
                name: "x".into(),
                arguments: String::new(),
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
            p.push("<function=add> {\"a\": 1} </function>"),
            vec![Event::Call {
                name: "add".into(),
                arguments: "{\"a\": 1}".into(),
            }]
        );
    }

    #[test]
    fn tool_calls_json_shape() {
        let v = tool_calls(vec![
            ("a".to_string(), String::new()),
            ("b".to_string(), "{\"x\": 1}".to_string()),
        ]);
        assert_eq!(v.len(), 2);
        assert_eq!(v[0]["index"], 0);
        assert_eq!(v[0]["id"], "call_0");
        assert_eq!(v[0]["type"], "function");
        assert_eq!(v[0]["function"]["name"], "a");
        assert_eq!(v[0]["function"]["arguments"], "{}");
        assert_eq!(v[1]["index"], 1);
        assert_eq!(v[1]["function"]["arguments"], "{\"x\": 1}");
    }
}

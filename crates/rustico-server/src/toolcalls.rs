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
const WRAP_OPEN: &str = "<tool_call>";
const WRAP_CLOSE: &str = "</tool_call>";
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
    /// A call just ended: a `</tool_call>` that follows is the template's wrapper, not content.
    eat_wrapper: bool,
}

impl Qwen4Parser {
    fn new() -> Self {
        Self {
            state: State::Scan,
            held: String::new(),
            eat_wrapper: false,
        }
    }

    fn push(&mut self, text: &str) -> Vec<Event> {
        self.held.push_str(text);
        self.drain(false)
    }

    fn finish(&mut self) -> Vec<Event> {
        self.drain(true)
    }

    /// How many trailing bytes of `held` must wait for more text: a partial `<function=`, or the
    /// template's `<tool_call>` wrapper (with the whitespace after it) that may precede one.
    fn hold(held: &str) -> usize {
        let a = crate::reasoning::partial_suffix(held, OPEN);
        let b = match held.rfind(WRAP_OPEN) {
            // The wrapper is there: wait while what follows it can still become `<function=`.
            Some(w) if OPEN.starts_with(held[w + WRAP_OPEN.len()..].trim_start()) => held.len() - w,
            Some(_) => 0,
            None => crate::reasoning::partial_suffix(held, WRAP_OPEN),
        };
        a.max(b)
    }

    fn drain(&mut self, end: bool) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        loop {
            let state = std::mem::replace(&mut self.state, State::Scan);
            match state {
                State::Scan => {
                    if self.eat_wrapper {
                        let t = self.held.trim_start();
                        if t.starts_with(WRAP_CLOSE) {
                            let cut = self.held.len() - t.len() + WRAP_CLOSE.len();
                            self.held.drain(..cut);
                            self.eat_wrapper = false;
                        } else if WRAP_CLOSE.starts_with(t) && !end {
                            // Might still become the wrapper's close: wait.
                            break;
                        } else {
                            self.eat_wrapper = false;
                        }
                    }
                    if let Some(i) = self.held.find(OPEN) {
                        // `<tool_call>` right before the call is the template's wrapper.
                        let before = self.held[..i].trim_end();
                        let before = before.strip_suffix(WRAP_OPEN).unwrap_or(&self.held[..i]);
                        if !before.is_empty() {
                            out.push(Event::Content(before.to_owned()));
                        }
                        self.held.drain(..i + OPEN.len());
                        self.state = State::Name;
                        continue;
                    }
                    let keep = if end { 0 } else { Self::hold(&self.held) };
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
                        self.eat_wrapper = true;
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
    /// DeepSeek-V4.1 / V3.2 DSML: `<｜DSML｜ calls>` (or `<｜DSML｜function_calls>`) with
    /// `<｜DSML｜ invoke name="…">` and `<｜DSML｜ parameter name="…" string="true|false">`.
    DeepSeekDsml,
    /// Mistral/Llama-style: `[TOOL_CALLS][{"name": …, "arguments": {…}}]` or Mistral 5 / Tekken
    /// `[TOOL_CALLS]NAME([CALL_ID]ID)?[ARGS]{…}`.
    Mistral,
    /// Inkling-2: `<|message_model|>NAME<|content_invoke_tool_json|>{"name":…,"args":{…}}<|end_message|>`.
    Inkling2,
    /// Liquid LFM2 / LFM2.5: `<|tool_call_start|>[func(k="v")]<|tool_call_end|>` (or JSON).
    Lfm2,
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
            "deepseek_dsml" | "dsml" | "deepseek41" | "deepseek_v4" => Ok(Self::DeepSeekDsml),
            "mistral" | "llama" | "nemochonk" => Ok(Self::Mistral),
            "inkling" | "inkling2" => Ok(Self::Inkling2),
            "lfm2" | "lfm25" | "liquid" => Ok(Self::Lfm2),
            "auto" | "" => Ok(Self::Auto),
            other => Err(format!(
                "unknown tool parser `{other}` (qwen4, hermes_json, deepseek, deepseek_dsml, mistral, inkling2, lfm2, auto)"
            )),
        }
    }
}

impl ToolDialect {
    /// The concrete dialect for a model: the template's own markers first (the most specific
    /// evidence), then the architecture name; Qwen4 when nothing says otherwise.
    pub fn detect(template: &str, arch: &str) -> Self {
        if template.contains("｜DSML｜") {
            return Self::DeepSeekDsml;
        }
        if template.contains("<|content_invoke_tool_json|>") {
            return Self::Inkling2;
        }
        if template.contains("<|tool_call_start|>") {
            return Self::Lfm2;
        }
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
        if a.starts_with("deepseek41") {
            Self::DeepSeekDsml
        } else if a.starts_with("deepseek") {
            Self::DeepSeek
        } else if a.starts_with("mistral") || a.starts_with("mixtral") || a.starts_with("nemochonk")
        {
            Self::Mistral
        } else if a.starts_with("inkling") {
            Self::Inkling2
        } else if a.starts_with("lfm2") {
            Self::Lfm2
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

const DSML_OPENS: &[&str] = &["<｜DSML｜ calls>", "<｜DSML｜function_calls>"];
const DSML_CLOSES: &[&str] = &["</｜DSML｜ calls>", "</｜DSML｜function_calls>"];

/// How a block ends.
#[derive(Clone, Copy, Debug)]
enum Close {
    /// A closing tag.
    Tag(&'static str),
    /// Any one of several closing tags.
    AnyTag(&'static [&'static str]),
    /// Mistral `[TOOL_CALLS]`: either legacy JSON (`[{…}]` / `{…}`) right after the marker, or
    /// Mistral 5 / Tekken `NAME([CALL_ID]ID)?[ARGS]{…}`.
    Mistral,
}

type Calls = Vec<(String, String)>;

/// A call syntax made of one block: `open` … end, the body turned into calls by `body`.
#[derive(Debug)]
struct BlockParser {
    opens: &'static [&'static str],
    matched_open: &'static str,
    close: Close,
    body: fn(&str) -> Option<Calls>,
    inside: bool,
    held: String,
}

impl BlockParser {
    fn new(open: &'static str, close: Close, body: fn(&str) -> Option<Calls>) -> Self {
        Self::any(
            match open {
                "<tool_call>" => &["<tool_call>"],
                DS_CALLS_BEGIN => &[DS_CALLS_BEGIN],
                "[TOOL_CALLS]" => &["[TOOL_CALLS]"],
                "<|tool_call_start|>" => &["<|tool_call_start|>"],
                _ => &["<tool_call>"],
            },
            close,
            body,
        )
    }

    fn any(opens: &'static [&'static str], close: Close, body: fn(&str) -> Option<Calls>) -> Self {
        Self {
            opens,
            matched_open: opens[0],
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
            Close::AnyTag(tags) => tags
                .iter()
                .filter_map(|t| self.held.find(t).map(|i| (i, t.len())))
                .min_by_key(|&(i, _)| i),
            Close::Mistral => mistral_end(&self.held).map(|e| (e, 0)),
        }
    }

    fn drain(&mut self, end: bool) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        loop {
            if !self.inside {
                if let Some((i, tag)) = self
                    .opens
                    .iter()
                    .filter_map(|&t| self.held.find(t).map(|i| (i, t)))
                    .min_by_key(|&(i, _)| i)
                {
                    if i > 0 {
                        out.push(Event::Content(self.held[..i].to_owned()));
                    }
                    self.held.drain(..i + tag.len());
                    self.matched_open = tag;
                    self.inside = true;
                    continue;
                }
                let keep = if end {
                    0
                } else {
                    self.opens
                        .iter()
                        .map(|t| crate::reasoning::partial_suffix(&self.held, t))
                        .max()
                        .unwrap_or(0)
                };
                let n = self.held.len() - keep;
                if n > 0 {
                    out.push(Event::Content(self.held[..n].to_owned()));
                    self.held.drain(..n);
                }
                break;
            }
            if matches!(self.close, Close::Mistral) {
                // Bail out only if we already see `[ARGS]` followed by non-JSON, or if we have
                // accumulated a huge prefix with neither JSON start nor `[ARGS]`.
                let t = self.held.trim_start();
                if let Some(a) = self.held.find("[ARGS]") {
                    let after = self.held[a + "[ARGS]".len()..].trim_start();
                    if !after.is_empty() && !after.starts_with('{') && !after.starts_with('[') {
                        out.push(Event::Content(self.matched_open.to_owned()));
                        self.inside = false;
                        continue;
                    }
                } else if !t.is_empty()
                    && !t.starts_with('[')
                    && !t.starts_with('{')
                    && (t.contains('\n') || t.len() > 256)
                {
                    out.push(Event::Content(self.matched_open.to_owned()));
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
                    _ => out.push(Event::Content(format!("{}{raw}", self.matched_open))),
                }
                continue;
            }
            if end {
                out.push(Event::Content(format!(
                    "{}{}",
                    self.matched_open, self.held
                )));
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
    let args = f
        .get("arguments")
        .or_else(|| f.get("parameters"))
        .or_else(|| f.get("args"));
    Some((name.to_owned(), args_string(args)))
}

/// End of a Mistral `[TOOL_CALLS]` body: either a JSON value right after the marker (legacy v3)
/// or `NAME([CALL_ID]ID)?[ARGS]{…}` (Mistral 5 / Tekken).
fn mistral_end(s: &str) -> Option<usize> {
    let t = s.trim_start();
    if t.starts_with('[') || t.starts_with('{') {
        return json_end(s);
    }
    let a = s.find("[ARGS]")?;
    let off = a + "[ARGS]".len();
    json_end(&s[off..]).map(|e| off + e)
}

/// Parses either legacy Mistral JSON (`[{…}]`) or Mistral 5 Tekken (`NAME([CALL_ID]ID)?[ARGS]{…}`).
fn mistral_calls(body: &str) -> Option<Calls> {
    let t = body.trim_start();
    if t.starts_with('[') || t.starts_with('{') {
        return json_calls(body);
    }
    let (head, args) = body.split_once("[ARGS]")?;
    let name = head.split("[CALL_ID]").next().unwrap_or(head).trim();
    if name.is_empty() {
        return None;
    }
    Some(vec![(name.to_owned(), arguments_to_json(args.trim()))])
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

/// Extracts an XML-style attribute `attr="value"` from a tag header slice.
fn xml_attr<'a>(attrs: &'a str, attr: &str) -> Option<&'a str> {
    let mut rest = attrs;
    while let Some(i) = rest.find(attr) {
        let before_ok = i == 0
            || rest.as_bytes()[i - 1].is_ascii_whitespace()
            || rest.as_bytes()[i - 1] == b'<';
        let after = &rest[i + attr.len()..];
        if before_ok && let Some(after_eq) = after.trim_start().strip_prefix('=') {
            let v = after_eq.trim_start();
            if let Some(q) = v.strip_prefix('"') {
                return q.split_once('"').map(|(val, _)| val);
            }
            if let Some(q) = v.strip_prefix('\'') {
                return q.split_once('\'').map(|(val, _)| val);
            }
        }
        rest = &rest[i + attr.len()..];
    }
    None
}

/// DeepSeek-V4.1 / V3.2 DSML body parser:
/// `<｜DSML｜ invoke name="NAME"><｜DSML｜ parameter name="K" string="true|false">V</｜DSML｜ parameter></｜DSML｜ invoke>`
/// (also accepts the V3.2 no-space variants `<｜DSML｜invoke ...>` / `<｜DSML｜parameter ...>`).
fn deepseek_dsml_calls(body: &str) -> Option<Calls> {
    let mut out = Vec::new();
    let mut rest = body;
    while let Some((inv_pos, inv_tag)) = ["<｜DSML｜ invoke", "<｜DSML｜invoke"]
        .iter()
        .filter_map(|&t| rest.find(t).map(|i| (i, t)))
        .min_by_key(|&(i, _)| i)
    {
        let after_open = &rest[inv_pos + inv_tag.len()..];
        let gt = after_open.find('>')?;
        let inv_attrs = &after_open[..gt];
        let name = xml_attr(inv_attrs, "name")?.trim();
        if name.is_empty() {
            return None;
        }
        let after_gt = &after_open[gt + 1..];
        let (close_pos, close_len) = ["</｜DSML｜ invoke>", "</｜DSML｜invoke>"]
            .iter()
            .filter_map(|&t| after_gt.find(t).map(|i| (i, t.len())))
            .min_by_key(|&(i, _)| i)?;
        let inv_body = &after_gt[..close_pos];
        rest = &after_gt[close_pos + close_len..];

        let mut map = serde_json::Map::new();
        let mut p_rest = inv_body;
        while let Some((p_pos, p_tag)) = ["<｜DSML｜ parameter", "<｜DSML｜parameter"]
            .iter()
            .filter_map(|&t| p_rest.find(t).map(|i| (i, t)))
            .min_by_key(|&(i, _)| i)
        {
            let p_after = &p_rest[p_pos + p_tag.len()..];
            let p_gt = p_after.find('>')?;
            let p_attrs = &p_after[..p_gt];
            let pname = xml_attr(p_attrs, "name")?.trim();
            let is_str = xml_attr(p_attrs, "string")
                .map(|s| s.eq_ignore_ascii_case("true"))
                .unwrap_or(true);
            let p_val_area = &p_after[p_gt + 1..];
            let (p_close, p_close_len) = ["</｜DSML｜ parameter>", "</｜DSML｜parameter>"]
                .iter()
                .filter_map(|&t| p_val_area.find(t).map(|i| (i, t.len())))
                .min_by_key(|&(i, _)| i)?;
            let raw_val = &p_val_area[..p_close];
            p_rest = &p_val_area[p_close + p_close_len..];

            let val = if is_str {
                Value::String(raw_val.to_owned())
            } else {
                serde_json::from_str::<Value>(raw_val.trim())
                    .unwrap_or_else(|_| Value::String(raw_val.to_owned()))
            };
            if !pname.is_empty() {
                map.insert(pname.to_owned(), val);
            }
        }
        let args = if map.is_empty() && inv_body.trim().starts_with('{') {
            arguments_to_json(inv_body)
        } else {
            serde_json::to_string(&Value::Object(map)).unwrap_or_else(|_| "{}".to_owned())
        };
        out.push((name.to_owned(), args));
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Parses a single Pythonic keyword value (used by LFM2 `<|tool_call_start|>[fn(k=v)]<|tool_call_end|>`).
fn py_val(raw: &str) -> Value {
    let t = raw.trim();
    if t == "True" {
        return Value::Bool(true);
    }
    if t == "False" {
        return Value::Bool(false);
    }
    if t == "None" {
        return Value::Null;
    }
    if let Ok(v) = serde_json::from_str::<Value>(t) {
        return v;
    }
    if t.len() >= 2 && t.starts_with('\'') && t.ends_with('\'') {
        let inner = &t[1..t.len() - 1];
        let unesc = inner.replace("\\'", "'").replace("\\\\", "\\");
        return Value::String(unesc);
    }
    Value::String(t.to_owned())
}

/// Splits top-level comma-separated items (respecting quotes, `()`, `[]`, `{}`).
fn split_top_level(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut quote: Option<char> = None;
    let mut esc = false;
    let mut start = 0usize;
    for (i, c) in s.char_indices() {
        if let Some(q) = quote {
            if esc {
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            '"' | '\'' => quote = Some(c),
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                parts.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

/// LFM2 / LFM2.5 `<|tool_call_start|>…<|tool_call_end|>` parser: accepts JSON or Pythonic
/// `[func_a(k="v", n=3), func_b()]`.
fn lfm2_calls(body: &str) -> Option<Calls> {
    if let Some(c) = json_calls(body) {
        return Some(c);
    }
    let t = body.trim();
    let inner = t
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(t)
        .trim();
    if inner.is_empty() {
        return None;
    }
    let mut out = Vec::new();
    for item in split_top_level(inner) {
        let lp = item.find('(')?;
        let rp = item.rfind(')')?;
        if rp < lp {
            return None;
        }
        let name = item[..lp].trim();
        if name.is_empty() {
            return None;
        }
        let args_str = item[lp + 1..rp].trim();
        let mut map = serde_json::Map::new();
        if !args_str.is_empty() {
            for kv in split_top_level(args_str) {
                let (k, v) = kv.split_once('=')?;
                let k = k.trim().trim_matches(|c| c == '"' || c == '\'');
                if !k.is_empty() {
                    map.insert(k.to_owned(), py_val(v));
                }
            }
        }
        let args = serde_json::to_string(&Value::Object(map)).unwrap_or_else(|_| "{}".to_owned());
        out.push((name.to_owned(), args));
    }
    if out.is_empty() { None } else { Some(out) }
}

const INK_MODEL: &str = "<|message_model|>";
const INK_TEXT: &str = "<|content_text|>";
const INK_INVOKE: &str = "<|content_invoke_tool_json|>";
const INK_END: &str = "<|end_message|>";

/// Incremental parser for Inkling-2 blocks:
/// - `<|message_model|><|content_text|>TEXT<|end_message|>` -> `Event::Content(TEXT)`
/// - `<|message_model|>NAME<|content_invoke_tool_json|>{"name":…,"args":{…}}<|end_message|>` -> `Event::Call`
/// - Strips stray wrapper tokens cleanly so they never leak into user-visible `content`.
#[derive(Debug)]
struct Inkling2Parser {
    held: String,
    emit_calls: bool,
}

impl Inkling2Parser {
    fn new(emit_calls: bool) -> Self {
        Self {
            held: String::new(),
            emit_calls,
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
        let mut out = Vec::new();
        loop {
            // Strip leading control wrappers `<|content_text|>` or `<|end_message|>`.
            if self.held.starts_with(INK_TEXT) {
                self.held.drain(..INK_TEXT.len());
                continue;
            }
            if self.held.starts_with(INK_END) {
                self.held.drain(..INK_END.len());
                continue;
            }
            if self.held.starts_with(INK_MODEL) {
                let after = &self.held[INK_MODEL.len()..];
                if after.starts_with(INK_TEXT) {
                    self.held.drain(..INK_MODEL.len() + INK_TEXT.len());
                    continue;
                }
                if after.starts_with(INK_END) {
                    self.held.drain(..INK_MODEL.len() + INK_END.len());
                    continue;
                }
                if let Some(inv_i) = after.find(INK_INVOKE) {
                    let body_start = INK_MODEL.len() + inv_i + INK_INVOKE.len();
                    if let Some(end_rel) = self.held[body_start..].find(INK_END) {
                        let json_body = self.held[body_start..body_start + end_rel].to_owned();
                        self.held.drain(..body_start + end_rel + INK_END.len());
                        if self.emit_calls
                            && let Some(calls) = json_calls(&json_body)
                        {
                            out.extend(
                                calls
                                    .into_iter()
                                    .map(|(name, arguments)| Event::Call { name, arguments }),
                            );
                        } else if !self.emit_calls {
                            // Strip tool block if tools disabled, or emit raw JSON.
                            out.push(Event::Content(json_body));
                        } else {
                            out.push(Event::Content(json_body));
                        }
                        continue;
                    }
                    if !end {
                        break;
                    }
                } else if !end {
                    // Could still become `<|message_model|><|content_text|>` or
                    // `<|message_model|>NAME<|content_invoke_tool_json|>`.
                    let maybe_text = INK_TEXT.starts_with(after);
                    let maybe_invoke =
                        !after.contains('\n') && after.len() < 128 && !after.contains(INK_END);
                    if maybe_text || maybe_invoke {
                        break;
                    }
                }
                // Not a recognized block: drop the `<|message_model|>` marker and continue.
                self.held.drain(..INK_MODEL.len());
                continue;
            }
            if self.held.starts_with(INK_INVOKE) {
                let body_start = INK_INVOKE.len();
                if let Some(end_rel) = self.held[body_start..].find(INK_END) {
                    let json_body = self.held[body_start..body_start + end_rel].to_owned();
                    self.held.drain(..body_start + end_rel + INK_END.len());
                    if self.emit_calls
                        && let Some(calls) = json_calls(&json_body)
                    {
                        out.extend(
                            calls
                                .into_iter()
                                .map(|(name, arguments)| Event::Call { name, arguments }),
                        );
                    } else {
                        out.push(Event::Content(json_body));
                    }
                    continue;
                }
                if !end {
                    break;
                }
                self.held.drain(..INK_INVOKE.len());
                continue;
            }
            // Scan for the next Inkling control token.
            let next = [INK_MODEL, INK_TEXT, INK_INVOKE, INK_END]
                .iter()
                .filter_map(|&t| self.held.find(t))
                .min();
            if let Some(i) = next {
                if i > 0 {
                    out.push(Event::Content(self.held[..i].to_owned()));
                    self.held.drain(..i);
                }
                continue;
            }
            let keep = if end {
                0
            } else {
                [INK_MODEL, INK_TEXT, INK_INVOKE, INK_END]
                    .iter()
                    .map(|t| crate::reasoning::partial_suffix(&self.held, t))
                    .max()
                    .unwrap_or(0)
            };
            let n = self.held.len() - keep;
            if n > 0 {
                out.push(Event::Content(self.held[..n].to_owned()));
                self.held.drain(..n);
            }
            break;
        }
        merge(out)
    }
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
    Inkling2(Inkling2Parser),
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

    /// Inkling-2 wrapper stripper (without emitting `Event::Call`, for requests without `tools`).
    pub fn inkling2_strip() -> Self {
        Self {
            inner: Inner::Inkling2(Inkling2Parser::new(false)),
        }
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
            ToolDialect::DeepSeekDsml => Inner::Block(BlockParser::any(
                DSML_OPENS,
                Close::AnyTag(DSML_CLOSES),
                deepseek_dsml_calls,
            )),
            ToolDialect::Mistral => Inner::Block(BlockParser::new(
                "[TOOL_CALLS]",
                Close::Mistral,
                mistral_calls,
            )),
            ToolDialect::Inkling2 => Inner::Inkling2(Inkling2Parser::new(true)),
            ToolDialect::Lfm2 => Inner::Block(BlockParser::new(
                "<|tool_call_start|>",
                Close::Tag("<|tool_call_end|>"),
                lfm2_calls,
            )),
        };
        Self { inner }
    }

    /// Parses `text`; the events come in order and are never empty.
    pub fn push(&mut self, text: &str) -> Vec<Event> {
        match &mut self.inner {
            Inner::Qwen4(p) => p.push(text),
            Inner::Block(p) => p.push(text),
            Inner::Inkling2(p) => p.push(text),
        }
    }

    /// End of the stream: releases what was held; an unclosed call becomes literal text.
    pub fn finish(&mut self) -> Vec<Event> {
        match &mut self.inner {
            Inner::Qwen4(p) => p.finish(),
            Inner::Block(p) => p.finish(),
            Inner::Inkling2(p) => p.finish(),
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

// ---------------------------------------------------------------------------------------------
// `tool_choice`
// ---------------------------------------------------------------------------------------------

/// OpenAI's `tool_choice`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolChoice {
    /// The model decides (default).
    Auto,
    /// No tools: they are not shown to the model and nothing is parsed as a call.
    None,
    /// The answer must be one or more calls, of any tool.
    Required,
    /// The answer must be calls of this tool.
    Function(String),
}

impl ToolChoice {
    /// From the request value (`"auto"`, `"none"`, `"required"`,
    /// `{"type":"function","function":{"name":…}}`); `None` is `Auto`.
    pub fn from_value(v: Option<&Value>) -> Result<Self, String> {
        let Some(v) = v.filter(|v| !v.is_null()) else {
            return Ok(Self::Auto);
        };
        match v {
            Value::String(s) => match s.as_str() {
                "auto" => Ok(Self::Auto),
                "none" => Ok(Self::None),
                "required" => Ok(Self::Required),
                o => Err(format!(
                    "tool_choice {o:?} is not supported (auto, none, required or a function)"
                )),
            },
            Value::Object(_) => {
                let name = v
                    .pointer("/function/name")
                    .or_else(|| v.get("name"))
                    .and_then(Value::as_str);
                match (v.get("type").and_then(Value::as_str), name) {
                    (Some("function") | None, Some(n)) if !n.is_empty() => {
                        Ok(Self::Function(n.to_owned()))
                    }
                    _ => Err(
                        "tool_choice needs {\"type\":\"function\",\"function\":{\"name\":…}}"
                            .into(),
                    ),
                }
            }
            _ => Err("tool_choice must be a string or an object".into()),
        }
    }
}

/// `(name, parameters schema)` of every tool of a request's `tools` array
/// (`{"type":"function","function":{…}}`, or the flat form without the wrapper). A tool without
/// parameters takes any object.
fn tool_specs(tools: &Value) -> Result<Vec<(String, Value)>, String> {
    let arr = tools.as_array().ok_or("tools must be an array")?;
    arr.iter()
        .map(|t| {
            let f = t.get("function").filter(|f| f.is_object()).unwrap_or(t);
            let name = f
                .get("name")
                .and_then(Value::as_str)
                .filter(|n| !n.is_empty())
                .ok_or("every tool needs a function name")?;
            let schema = f
                .get("parameters")
                .filter(|p| p.is_object())
                .cloned()
                .unwrap_or_else(|| json!({"type": "object"}));
            Ok((name.to_owned(), schema))
        })
        .collect()
}

/// The GBNF that makes the answer a valid call in `dialect`, for `tool_choice` `Required` or
/// `Function`; `None` for `Auto` and `None` (nothing to enforce). `parallel` allows several calls
/// in one answer. The arguments follow the tool's JSON schema. For the Qwen4 dialect they are
/// written as one JSON object inside `<function=…>` (which `arguments_to_json` reads), not as
/// `<parameter=…>` blocks: a block's text value has no escaping to constrain.
pub fn tool_grammar(
    dialect: ToolDialect,
    tools: Option<&Value>,
    choice: &ToolChoice,
    parallel: bool,
) -> Result<Option<String>, String> {
    use rustico_engine::grammar::{gbnf_literal as lit, schemas_to_gbnf};
    let forced = match choice {
        ToolChoice::Auto | ToolChoice::None => return Ok(None),
        ToolChoice::Required => None,
        ToolChoice::Function(n) => Some(n.as_str()),
    };
    let Some(tools) = tools else {
        return Err("tool_choice needs `tools`".into());
    };
    let mut specs = tool_specs(tools)?;
    if let Some(n) = forced {
        specs.retain(|(name, _)| name == n);
        if specs.is_empty() {
            return Err(format!("tool_choice names `{n}`, which is not in `tools`"));
        }
    }
    if specs.is_empty() {
        return Err("tool_choice \"required\" needs at least one tool".into());
    }
    let schemas: Vec<Value> = specs.iter().map(|(_, s)| s.clone()).collect();
    let (mut g, roots) = schemas_to_gbnf(&schemas).map_err(|e| format!("tool schema: {e}"))?;
    let dialect = if dialect == ToolDialect::Auto {
        ToolDialect::Qwen4
    } else {
        dialect
    };
    let alts: Vec<String> = specs
        .iter()
        .zip(&roots)
        .map(|((name, _), args)| match dialect {
            ToolDialect::Qwen4 | ToolDialect::Auto => format!(
                "{} {args} {}",
                lit(&format!("<tool_call>\n<function={name}>\n")),
                lit("\n</function>\n</tool_call>")
            ),
            ToolDialect::HermesJson => format!(
                "{} {args} {}",
                lit(&format!(
                    "<tool_call>\n{{\"name\": \"{}\", \"arguments\": ",
                    json_escape(name)
                )),
                lit("}\n</tool_call>")
            ),
            ToolDialect::DeepSeek => format!(
                "{} {args} {}",
                lit(&format!("{DS_CALL_BEGIN}function{DS_SEP}{name}\n```json\n")),
                lit(&format!("\n```{DS_CALL_END}"))
            ),
            ToolDialect::DeepSeekDsml => format!(
                "{} {args} {}",
                lit(&format!(
                    "<｜DSML｜ invoke name=\"{}\">\n",
                    json_escape(name)
                )),
                lit("\n</｜DSML｜ invoke>")
            ),
            ToolDialect::Mistral => format!(
                "{} {args} {}",
                lit(&format!(
                    "{{\"name\": \"{}\", \"arguments\": ",
                    json_escape(name)
                )),
                lit("}")
            ),
            ToolDialect::Inkling2 => format!(
                "{} {args} {}",
                lit(&format!(
                    "{INK_MODEL}{name}{INK_INVOKE}{{\"name\":\"{}\",\"args\":",
                    json_escape(name)
                )),
                lit(&format!("}}{INK_END}"))
            ),
            ToolDialect::Lfm2 => format!(
                "{} {args} {}",
                lit(&format!(
                    "{{\"name\": \"{}\", \"arguments\": ",
                    json_escape(name)
                )),
                lit("}")
            ),
        })
        .collect();
    g.push_str(&format!("tcall ::= {}\n", alts.join(" | ")));
    let (sep, head, tail) = match dialect {
        ToolDialect::Qwen4 | ToolDialect::HermesJson | ToolDialect::Auto => ("\"\\n\"", "", ""),
        ToolDialect::DeepSeek => ("", DS_CALLS_BEGIN, DS_CALLS_END),
        ToolDialect::DeepSeekDsml => ("\"\\n\"", "<｜DSML｜ calls>\n", "\n</｜DSML｜ calls>"),
        ToolDialect::Mistral => ("\",\" ws", "[TOOL_CALLS][", "]"),
        ToolDialect::Inkling2 => ("", "", ""),
        ToolDialect::Lfm2 => ("\",\" ws", "<|tool_call_start|>[", "]<|tool_call_end|>"),
    };
    let calls = if parallel {
        format!("tcall ({sep} tcall)*")
    } else {
        "tcall".to_owned()
    };
    let head = if head.is_empty() {
        String::new()
    } else {
        format!("{} ", lit(head))
    };
    let tail = if tail.is_empty() {
        String::new()
    } else {
        format!(" {}", lit(tail))
    };
    g.push_str(&format!("root ::= {head}{calls}{tail}\n"));
    Ok(Some(g))
}

/// `s` as the inside of a JSON string literal.
fn json_escape(s: &str) -> String {
    let q = Value::String(s.to_owned()).to_string();
    q[1..q.len() - 1].to_owned()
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

    // ----- Qwen4 wrapper -----

    #[test]
    fn qwen4_template_wrapper_is_not_content() {
        let text = "Checking.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=time>\n</function>\n</tool_call>";
        for n in [1, 2, 5, 1000] {
            let (t, c) = run(ToolDialect::Qwen4, text, n);
            assert_eq!(t.trim_end(), "Checking.", "chunk {n}: {t:?}");
            assert_eq!(
                c,
                vec![
                    ("get_weather".into(), r#"{"city":"Rome"}"#.into()),
                    ("time".into(), "{}".into())
                ],
                "chunk {n}"
            );
        }
        // A lone `<tool_call>` that is not followed by a call is ordinary text.
        let lone = "use <tool_call> tags";
        assert_eq!(run(ToolDialect::Qwen4, lone, 3), (lone.to_owned(), vec![]));
    }

    // ----- tool_choice -----

    fn tools() -> Value {
        json!([
            {"type": "function", "function": {"name": "get_weather", "parameters": {
                "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
            {"type": "function", "function": {"name": "time"}}
        ])
    }

    #[test]
    fn tool_choice_values() {
        let c = |v: Value| ToolChoice::from_value(Some(&v));
        assert_eq!(ToolChoice::from_value(None), Ok(ToolChoice::Auto));
        assert_eq!(c(json!("none")), Ok(ToolChoice::None));
        assert_eq!(c(json!("required")), Ok(ToolChoice::Required));
        assert_eq!(
            c(json!({"type": "function", "function": {"name": "f"}})),
            Ok(ToolChoice::Function("f".into()))
        );
        assert!(c(json!("any")).is_err());
        assert!(c(json!({"type": "function"})).is_err());
        assert!(c(json!(3)).is_err());
    }

    /// The grammar of every dialect accepts a well-formed call, rejects a wrong one, and what it
    /// accepts is read back by the dialect's own parser.
    #[test]
    fn forced_grammars_round_trip_through_the_parsers() {
        use rustico_engine::grammar::Grammar;
        let cases = [
            (
                ToolDialect::Qwen4,
                "<tool_call>\n<function=get_weather>\n{\"city\": \"Rome\"}\n</function>\n</tool_call>",
            ),
            (
                ToolDialect::HermesJson,
                "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}\n</tool_call>",
            ),
            (
                ToolDialect::DeepSeek,
                "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n```json\n{\"city\": \"Rome\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
            ),
            (
                ToolDialect::Mistral,
                "[TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}]",
            ),
        ];
        let choice = ToolChoice::Function("get_weather".into());
        for (d, sample) in cases {
            let g = tool_grammar(d, Some(&tools()), &choice, true)
                .unwrap()
                .unwrap();
            let g = Grammar::parse(&g).unwrap_or_else(|e| panic!("{d:?}: {e}"));
            assert!(g.accepts(sample.as_bytes()), "{d:?} rejects its own call");
            let (t, calls) = run(d, sample, 4);
            assert_eq!(t, "", "{d:?}");
            assert_eq!(
                calls,
                vec![("get_weather".into(), r#"{"city":"Rome"}"#.into())],
                "{d:?}"
            );
            // plain prose, a missing required argument and another tool are all refused
            assert!(!g.accepts(b"The weather is sunny."), "{d:?}");
            assert!(
                !g.accepts(
                    sample
                        .replace("Rome", "")
                        .replace("\"city\": \"\"", "")
                        .as_bytes()
                ),
                "{d:?}"
            );
            assert!(
                !g.accepts(sample.replace("get_weather", "time").as_bytes()),
                "{d:?}"
            );
        }
    }

    #[test]
    fn required_allows_any_tool_and_parallel_calls() {
        use rustico_engine::grammar::Grammar;
        let g = tool_grammar(
            ToolDialect::HermesJson,
            Some(&tools()),
            &ToolChoice::Required,
            true,
        )
        .unwrap()
        .unwrap();
        let g = Grammar::parse(&g).unwrap();
        let a = "<tool_call>\n{\"name\": \"time\", \"arguments\": {}}\n</tool_call>";
        let b = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}\n</tool_call>";
        assert!(g.accepts(a.as_bytes()));
        assert!(g.accepts(format!("{a}\n{b}").as_bytes()));
        let single = tool_grammar(
            ToolDialect::HermesJson,
            Some(&tools()),
            &ToolChoice::Required,
            false,
        )
        .unwrap()
        .unwrap();
        let single = Grammar::parse(&single).unwrap();
        assert!(single.accepts(a.as_bytes()));
        assert!(!single.accepts(format!("{a}\n{b}").as_bytes()));
    }

    #[test]
    fn tool_grammar_errors_and_no_ops() {
        let t = tools();
        for c in [ToolChoice::Auto, ToolChoice::None] {
            assert_eq!(
                tool_grammar(ToolDialect::Qwen4, Some(&t), &c, true),
                Ok(None)
            );
        }
        let missing = ToolChoice::Function("nope".into());
        assert!(tool_grammar(ToolDialect::Qwen4, Some(&t), &missing, true).is_err());
        assert!(tool_grammar(ToolDialect::Qwen4, None, &ToolChoice::Required, true).is_err());
        assert!(
            tool_grammar(
                ToolDialect::Qwen4,
                Some(&json!([])),
                &ToolChoice::Required,
                true
            )
            .is_err()
        );
    }

    #[test]
    fn mistral5_tekken_tool_calls_single_multi_and_streaming() {
        let input = "Certo! Prima controllo.[TOOL_CALLS]glob[ARGS]{\"pattern\": \"*\"}[TOOL_CALLS]read[CALL_ID]c1[ARGS]{\"path\": \"a.html\"}";
        // Full chunk
        let mut p = Parser::with_dialect(ToolDialect::Mistral);
        let mut evs = p.push(input);
        evs.extend(p.finish());
        assert_eq!(
            evs,
            vec![
                Event::Content("Certo! Prima controllo.".into()),
                Event::Call {
                    name: "glob".into(),
                    arguments: "{\"pattern\":\"*\"}".into(),
                },
                Event::Call {
                    name: "read".into(),
                    arguments: "{\"path\":\"a.html\"}".into(),
                },
            ]
        );
        // 1-char-at-a-time streaming must yield identical events (after merging content)
        let mut p2 = Parser::with_dialect(ToolDialect::Mistral);
        let mut evs2 = Vec::new();
        for ch in input.chars() {
            let mut s = [0u8; 4];
            evs2.extend(p2.push(ch.encode_utf8(&mut s)));
        }
        evs2.extend(p2.finish());
        assert_eq!(merge(evs2), evs);

        // Legacy Mistral v3 JSON array still works
        let mut p3 = Parser::with_dialect(ToolDialect::Mistral);
        let mut evs3 =
            p3.push("[TOOL_CALLS][{\"name\":\"glob\",\"arguments\":{\"pattern\":\"*\"}}]");
        evs3.extend(p3.finish());
        assert_eq!(
            evs3,
            vec![Event::Call {
                name: "glob".into(),
                arguments: "{\"pattern\":\"*\"}".into(),
            }]
        );
    }

    #[test]
    fn deepseek41_dsml_single_multi_types_and_streaming() {
        assert_eq!(
            ToolDialect::detect("... {%- set DSML = \"｜DSML｜\" -%} ...", ""),
            ToolDialect::DeepSeekDsml
        );
        assert_eq!(
            ToolDialect::detect("", "deepseek41"),
            ToolDialect::DeepSeekDsml
        );

        let input = "Checking files.\n<｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"glob\">\n\
            <｜DSML｜ parameter name=\"pattern\" string=\"true\">*.rs</｜DSML｜ parameter>\n\
            <｜DSML｜ parameter name=\"limit\" string=\"false\">25</｜DSML｜ parameter>\n\
            <｜DSML｜ parameter name=\"hidden\" string=\"false\">false</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n\
            <｜DSML｜ invoke name=\"ping\">\n\
            </｜DSML｜ invoke>\n\
            </｜DSML｜ calls>";

        let mut p = Parser::with_dialect(ToolDialect::DeepSeekDsml);
        let mut evs = p.push(input);
        evs.extend(p.finish());
        assert_eq!(
            evs,
            vec![
                Event::Content("Checking files.\n".into()),
                Event::Call {
                    name: "glob".into(),
                    arguments: "{\"pattern\":\"*.rs\",\"limit\":25,\"hidden\":false}".into(),
                },
                Event::Call {
                    name: "ping".into(),
                    arguments: "{}".into(),
                },
            ]
        );

        // 1-char-at-a-time streaming across multi-byte UTF-8 DSML markers
        let mut p2 = Parser::with_dialect(ToolDialect::DeepSeekDsml);
        let mut evs2 = Vec::new();
        for ch in input.chars() {
            let mut s = [0u8; 4];
            evs2.extend(p2.push(ch.encode_utf8(&mut s)));
        }
        evs2.extend(p2.finish());
        assert_eq!(merge(evs2), evs);

        // DeepSeek-V3.2 no-space DSML variant
        let v32 = "<｜DSML｜function_calls><｜DSML｜invoke name=\"read\">\
                   <｜DSML｜parameter name=\"path\" string=\"true\">a.rs</｜DSML｜parameter>\
                   </｜DSML｜invoke></｜DSML｜function_calls>";
        let mut p3 = Parser::with_dialect(ToolDialect::DeepSeekDsml);
        let mut evs3 = p3.push(v32);
        evs3.extend(p3.finish());
        assert_eq!(
            evs3,
            vec![Event::Call {
                name: "read".into(),
                arguments: "{\"path\":\"a.rs\"}".into(),
            }]
        );
    }

    #[test]
    fn inkling2_tool_calls_and_streaming() {
        assert_eq!(
            ToolDialect::detect("... <|content_invoke_tool_json|> ...", ""),
            ToolDialect::Inkling2
        );
        let input = "<|message_model|><|content_text|>Let me check.<|end_message|>\
            <|message_model|>glob<|content_invoke_tool_json|>{\"name\":\"glob\",\"args\":{\"pattern\":\"*\"}}<|end_message|>";
        let mut p = Parser::with_dialect(ToolDialect::Inkling2);
        let mut evs = p.push(input);
        evs.extend(p.finish());
        assert_eq!(
            evs,
            vec![
                Event::Content("Let me check.".into()),
                Event::Call {
                    name: "glob".into(),
                    arguments: "{\"pattern\":\"*\"}".into(),
                },
            ]
        );
        let mut p2 = Parser::with_dialect(ToolDialect::Inkling2);
        let mut evs2 = Vec::new();
        for ch in input.chars() {
            let mut s = [0u8; 4];
            evs2.extend(p2.push(ch.encode_utf8(&mut s)));
        }
        evs2.extend(p2.finish());
        assert_eq!(merge(evs2), evs);
    }

    #[test]
    fn lfm2_pythonic_and_json_tool_calls_and_streaming() {
        assert_eq!(
            ToolDialect::detect("... <|tool_call_start|> ...", ""),
            ToolDialect::Lfm2
        );
        let input = "Sure.<|tool_call_start|>[get_weather(city=\"Rome\", days=3, metric=True), ping()]<|tool_call_end|>";
        let mut p = Parser::with_dialect(ToolDialect::Lfm2);
        let mut evs = p.push(input);
        evs.extend(p.finish());
        assert_eq!(
            evs,
            vec![
                Event::Content("Sure.".into()),
                Event::Call {
                    name: "get_weather".into(),
                    arguments: "{\"city\":\"Rome\",\"days\":3,\"metric\":true}".into(),
                },
                Event::Call {
                    name: "ping".into(),
                    arguments: "{}".into(),
                },
            ]
        );
        let mut p2 = Parser::with_dialect(ToolDialect::Lfm2);
        let mut evs2 = Vec::new();
        for ch in input.chars() {
            let mut s = [0u8; 4];
            evs2.extend(p2.push(ch.encode_utf8(&mut s)));
        }
        evs2.extend(p2.finish());
        assert_eq!(merge(evs2), evs);
    }
}

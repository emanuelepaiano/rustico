//! Reasoning ("thinking") of chat requests, as llama.cpp's server does it: the chat template is
//! told whether and how much to think (`enable_thinking`, `reasoning_effort`, any
//! `chat_template_kwargs`), the `<think>…</think>` block of the answer can be split into
//! `reasoning_content`, and a budget bounds the thinking: when it runs out the server closes the
//! block itself and the model goes on with the answer.

use serde_json::{Map, Value};

/// What to do with the thinking text of the answer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReasoningFormat {
    /// Leave it in `content`, tags included.
    None,
    /// Move it to `reasoning_content` (llama.cpp's `deepseek`, and what `auto` means here).
    #[default]
    Deepseek,
}

impl std::str::FromStr for ReasoningFormat {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "none" => Ok(Self::None),
            "deepseek" | "auto" => Ok(Self::Deepseek),
            _ => Err(format!(
                "reasoning format {s:?}: expected none, deepseek or auto"
            )),
        }
    }
}

/// Server-wide defaults (`--chat-template-kwargs`, `--reasoning-*`); a request overrides each.
#[derive(Clone, Debug)]
pub struct ChatDefaults {
    /// Template variables under the request's own.
    pub kwargs: Map<String, Value>,
    pub format: ReasoningFormat,
    /// Most thinking tokens: `None` unlimited, `Some(0)` no thinking.
    pub budget: Option<usize>,
    /// Text put before the closing tag when the budget runs out.
    pub budget_message: String,
    /// Syntax of the model's tool calls; `Auto` is resolved against the model at startup.
    pub tool_dialect: crate::toolcalls::ToolDialect,
}

impl Default for ChatDefaults {
    fn default() -> Self {
        Self {
            kwargs: Map::new(),
            format: ReasoningFormat::default(),
            budget: None,
            budget_message: DEFAULT_BUDGET_MESSAGE.into(),
            tool_dialect: Default::default(),
        }
    }
}

pub const DEFAULT_BUDGET_MESSAGE: &str = "Considering the limited time by the user, I have to give the solution based on the thinking directly now.";

/// A `reasoning_budget` as the API gives it: negative is unlimited.
pub fn budget_from(v: i64) -> Option<usize> {
    usize::try_from(v).ok()
}

/// OpenAI's efforts (`none`, `minimal`, `low`, `medium`, `high`) to the ones templates know
/// (`off`, `low`, `high`, …); anything else goes through as is.
pub fn effort_alias(e: &str) -> &str {
    match e {
        "none" => "off",
        "minimal" => "low",
        "medium" => "high",
        e => e,
    }
}

/// The markers around the thinking text of a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tags {
    pub open: &'static str,
    pub close: &'static str,
}

pub const THINK: Tags = Tags {
    open: "<think>",
    close: "</think>",
};

/// Mistral's control tokens.
pub const MISTRAL_THINK: Tags = Tags {
    open: "[THINK]",
    close: "[/THINK]",
};

/// Inkling-2's control tokens.
pub const INKLING_THINK: Tags = Tags {
    open: "<|content_thinking|>",
    close: "<|end_message|>",
};

impl Default for Tags {
    fn default() -> Self {
        THINK
    }
}

/// [`effort_alias`] for Mistral's templates, which know `low`, `high` and `max` only.
pub fn mistral_effort(e: &str) -> &str {
    match e {
        "none" | "off" | "minimal" => "low",
        "medium" => "high",
        "xhigh" => "max",
        e => e,
    }
}

/// Whether the rendered prompt already opened the thinking block (templates that end the
/// generation prompt with `<think>`): the answer then starts inside it.
pub fn prompt_opens_thinking(prompt: &str, tags: Tags) -> bool {
    prompt.trim_end().ends_with(tags.open)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Reasoning,
    Content,
}

/// Splits a stream of text into thinking and answer at `<think>` / `</think>`, holding back a
/// partial tag until it is complete.
#[derive(Debug)]
pub struct Splitter {
    state: State,
    held: String,
    /// The answer starts after the closing tag: its leading blanks are dropped.
    trim_content: bool,
    tags: Tags,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// Nothing seen yet and the prompt did not open a block: a leading `<think>` may come.
    Start,
    Reasoning,
    Content,
}

impl Splitter {
    /// `open`: the prompt ended inside a thinking block.
    pub fn new(open: bool) -> Self {
        Self {
            state: if open { State::Reasoning } else { State::Start },
            held: String::new(),
            trim_content: false,
            tags: THINK,
        }
    }

    /// The same for a model with other markers.
    pub fn with_tags(mut self, tags: Tags) -> Self {
        self.tags = tags;
        self
    }

    /// Splits `text`; the parts come in order and are never empty.
    pub fn push(&mut self, text: &str) -> Vec<(Part, String)> {
        self.held.push_str(text);
        self.drain(false)
    }

    /// The end of the stream: releases what was held.
    pub fn finish(&mut self) -> Vec<(Part, String)> {
        self.drain(true)
    }

    fn drain(&mut self, end: bool) -> Vec<(Part, String)> {
        let mut out: Vec<(Part, String)> = Vec::new();
        let mut emit = |p: Part, s: &str| {
            if s.is_empty() {
                return;
            }
            match out.last_mut() {
                Some((lp, ls)) if *lp == p => ls.push_str(s),
                _ => out.push((p, s.to_owned())),
            }
        };
        let Tags { open, close } = self.tags;
        loop {
            match self.state {
                State::Start => {
                    let lead = self.held.trim_start();
                    if let Some(rest) = lead.strip_prefix(open) {
                        self.held = rest.trim_start_matches('\n').to_owned();
                        self.state = State::Reasoning;
                    } else if !end && open.starts_with(lead) {
                        break; // maybe the start of the tag
                    } else {
                        self.state = State::Content;
                    }
                }
                State::Reasoning => {
                    if let Some(i) = self.held.find(close) {
                        emit(Part::Reasoning, &self.held[..i]);
                        self.held = self.held[i + close.len()..].to_owned();
                        self.state = State::Content;
                        self.trim_content = true;
                    } else {
                        let keep = if end {
                            0
                        } else {
                            partial_suffix(&self.held, close)
                        };
                        let n = self.held.len() - keep;
                        emit(Part::Reasoning, &self.held[..n]);
                        self.held.drain(..n);
                        break;
                    }
                }
                State::Content => {
                    if self.trim_content {
                        let t = self.held.trim_start();
                        if t.is_empty() && !end {
                            self.held.clear();
                            break;
                        }
                        self.held = t.to_owned();
                        self.trim_content = false;
                    }
                    let s = std::mem::take(&mut self.held);
                    emit(Part::Content, &s);
                    break;
                }
            }
        }
        out
    }
}

/// Length of the longest suffix of `s` that is a proper prefix of `tag`.
/// `pub(crate)`: shared with `toolcalls` (same hold-back logic at chunk boundaries).
pub(crate) fn partial_suffix(s: &str, tag: &str) -> usize {
    (1..tag.len())
        .rev()
        .find(|&n| {
            s.len() >= n && s.is_char_boundary(s.len() - n) && tag.starts_with(&s[s.len() - n..])
        })
        .unwrap_or(0)
}

/// Watches the generated text for the end of the thinking block, for the budget.
#[derive(Debug)]
pub struct ThinkWatch {
    pub open: bool,
    tail: String,
    tags: Tags,
}

impl ThinkWatch {
    pub fn new(open: bool) -> Self {
        Self {
            open,
            tail: String::new(),
            tags: THINK,
        }
    }

    pub fn with_tags(mut self, tags: Tags) -> Self {
        self.tags = tags;
        self
    }

    pub fn push(&mut self, text: &str) {
        if !self.open {
            return;
        }
        self.tail.push_str(text);
        if self.tail.contains(self.tags.close) {
            self.open = false;
            self.tail.clear();
        } else {
            let keep = partial_suffix(&self.tail, self.tags.close);
            let cut = self.tail.len() - keep;
            self.tail.drain(..cut);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(open: bool, chunks: &[&str]) -> (String, String) {
        let mut s = Splitter::new(open);
        let (mut r, mut c) = (String::new(), String::new());
        let mut add = |v: Vec<(Part, String)>| {
            for (p, t) in v {
                match p {
                    Part::Reasoning => r.push_str(&t),
                    Part::Content => c.push_str(&t),
                }
            }
        };
        for ch in chunks {
            add(s.push(ch));
        }
        add(s.finish());
        (r, c)
    }

    #[test]
    fn splits_when_the_prompt_opened_the_block() {
        let (r, c) = run(true, &["Let me ", "think</th", "ink>\n\nThe ans", "wer"]);
        assert_eq!((r.as_str(), c.as_str()), ("Let me think", "The answer"));
    }

    #[test]
    fn splits_a_block_the_model_opens_itself() {
        let (r, c) = run(false, &["<thi", "nk>\nhmm</think>", "42"]);
        assert_eq!((r.as_str(), c.as_str()), ("hmm", "42"));
    }

    #[test]
    fn plain_answers_and_unclosed_blocks() {
        assert_eq!(
            run(false, &["Hello ", "there"]),
            ("".into(), "Hello there".into())
        );
        assert_eq!(run(false, &["<thin"]), ("".into(), "<thin".into()));
        assert_eq!(
            run(true, &["still thinking <"]),
            ("still thinking <".into(), "".into())
        );
        // An empty block (thinking off): everything is the answer.
        assert_eq!(run(false, &["<think></think>Hi"]), ("".into(), "Hi".into()));
    }

    #[test]
    fn watch_sees_the_close_across_tokens() {
        let mut w = ThinkWatch::new(true);
        for t in ["a", "</", "thi", "nk", ">"] {
            assert!(w.open || t == ">");
            w.push(t);
        }
        assert!(!w.open);
        assert!(prompt_opens_thinking(
            "<|im_start|>assistant\n<think>\n",
            THINK
        ));
        assert!(!prompt_opens_thinking("<think></think>", THINK));
    }

    #[test]
    fn mistral_tags_and_efforts() {
        let mut s = Splitter::new(false).with_tags(MISTRAL_THINK);
        let mut got = (String::new(), String::new());
        for ch in ["[THI", "NK]17*20", "=340[/TH", "INK]391"] {
            for (p, t) in s.push(ch) {
                match p {
                    Part::Reasoning => got.0.push_str(&t),
                    Part::Content => got.1.push_str(&t),
                }
            }
        }
        assert_eq!(got, ("17*20=340".into(), "391".into()));
        let mut w = ThinkWatch::new(true).with_tags(MISTRAL_THINK);
        w.push("x</think>");
        assert!(w.open);
        w.push("[/THINK]");
        assert!(!w.open);
        assert_eq!(mistral_effort("none"), "low");
        assert_eq!(mistral_effort("medium"), "high");
        assert_eq!(mistral_effort("xhigh"), "max");
    }

    #[test]
    fn efforts_and_budgets() {
        assert_eq!(effort_alias("none"), "off");
        assert_eq!(effort_alias("xhigh"), "xhigh");
        assert_eq!(budget_from(-1), None);
        assert_eq!(budget_from(0), Some(0));
        assert_eq!(
            "auto".parse::<ReasoningFormat>(),
            Ok(ReasoningFormat::Deepseek)
        );
        assert!("x".parse::<ReasoningFormat>().is_err());
    }
}

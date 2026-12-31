//! Chat template and reasoning options shared by `serve`, `run` and `tokenize`, named as
//! llama.cpp's: `--chat-template`, `--chat-template-file`, `--chat-template-kwargs`,
//! `--reasoning`, `--reasoning-format`, `--reasoning-budget`.

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use rustico_server::reasoning::{ChatDefaults, DEFAULT_BUDGET_MESSAGE, ReasoningFormat};
use rustico_tokenizer::{ChatTemplate, Tokenizer};
use serde_json::{Map, Value};

/// ChatML, for `--chat-template chatml`.
const CHATML: &str = "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}";

#[derive(clap::Args, Clone, Default)]
pub struct ChatArgs {
    /// Chat template to use instead of the model's: Jinja text, or `chatml`.
    #[arg(long, value_name = "TEXT", env = "RUSTICO_CHAT_TEMPLATE")]
    pub chat_template: Option<String>,
    /// Chat template read from a file (instead of the model's).
    #[arg(long, value_name = "FILE", conflicts_with = "chat_template")]
    pub chat_template_file: Option<PathBuf>,
    /// Extra variables for the template, as a JSON object (e.g. '{"enable_thinking": false}');
    /// a request's `chat_template_kwargs` come on top.
    #[arg(long, value_name = "JSON", env = "RUSTICO_CHAT_TEMPLATE_KWARGS")]
    pub chat_template_kwargs: Option<String>,
    /// Thinking: `on` and `off` set the template's `enable_thinking`; `auto` leaves it to the
    /// template.
    #[arg(long, value_name = "on|off|auto", env = "RUSTICO_REASONING")]
    pub reasoning: Option<String>,
    /// Thinking effort for templates that take one (`low`, `high`, `xhigh`, `off`; OpenAI's
    /// `none`, `minimal`, `medium` are mapped).
    #[arg(long, value_name = "EFFORT", env = "RUSTICO_REASONING_EFFORT")]
    pub reasoning_effort: Option<String>,
    /// `none`: thinking stays in `content`; `deepseek` or `auto`: it goes to `reasoning_content`.
    #[arg(long, value_name = "FORMAT", default_value = "auto")]
    pub reasoning_format: String,
    /// Most thinking tokens (server): -1 unlimited, 0 no thinking; when it runs out the server
    /// closes the thinking block itself.
    #[arg(long, value_name = "N", default_value_t = -1, allow_negative_numbers = true)]
    pub reasoning_budget: i64,
    /// Syntax of the model's tool calls: `auto` (from the chat template and architecture),
    /// `qwen4`, `hermes_json`, `deepseek`, `deepseek_dsml`, `mistral`, `inkling2` or `lfm2`.
    #[arg(
        long,
        value_name = "DIALECT",
        default_value = "auto",
        env = "RUSTICO_TOOL_PARSER"
    )]
    pub tool_parser: String,
    /// Text written before the closing tag when the budget runs out.
    #[arg(long, value_name = "TEXT")]
    pub reasoning_budget_message: Option<String>,
}

impl ChatArgs {
    /// The template: the override if given, else the model's; `None` if neither exists.
    pub fn template(
        &self,
        header: &rustico_gguf::GgufHeader,
        tok: &Tokenizer,
    ) -> Result<Option<ChatTemplate>> {
        let src = match (&self.chat_template, &self.chat_template_file) {
            (Some(t), _) if t == "chatml" => Some(CHATML.to_owned()),
            (Some(t), _) => Some(t.clone()),
            (None, Some(f)) => Some(
                std::fs::read_to_string(f)
                    .with_context(|| format!("reading chat template {}", f.display()))?,
            ),
            _ => None,
        };
        match src {
            Some(s) => Ok(Some(
                ChatTemplate::from_source(&s, tok).context("--chat-template")?,
            )),
            None => Ok(ChatTemplate::from_gguf(header, tok)?),
        }
    }

    /// The template variables these options set (the JSON, then `--reasoning`, then the effort).
    pub fn kwargs(&self) -> Result<Map<String, Value>> {
        let mut m = match &self.chat_template_kwargs {
            Some(j) => match serde_json::from_str(j).context("--chat-template-kwargs")? {
                Value::Object(o) => o,
                _ => bail!("--chat-template-kwargs must be a JSON object"),
            },
            None => Map::new(),
        };
        match self.reasoning.as_deref() {
            None | Some("auto") => {}
            Some("on") => {
                m.insert("enable_thinking".into(), true.into());
            }
            Some("off") => {
                m.insert("enable_thinking".into(), false.into());
            }
            Some(o) => bail!("--reasoning {o:?}: expected on, off or auto"),
        }
        if let Some(e) = &self.reasoning_effort {
            m.insert(
                "reasoning_effort".into(),
                rustico_server::reasoning::effort_alias(e).into(),
            );
        }
        Ok(m)
    }

    /// The server's defaults.
    pub fn defaults(&self) -> Result<ChatDefaults> {
        let format: ReasoningFormat = self
            .reasoning_format
            .parse()
            .map_err(|e: String| anyhow::anyhow!(e))?;
        let tool_dialect = self
            .tool_parser
            .parse()
            .map_err(|e: String| anyhow::anyhow!(e))?;
        Ok(ChatDefaults {
            tool_dialect,
            kwargs: self.kwargs()?,
            format,
            budget: rustico_server::reasoning::budget_from(self.reasoning_budget),
            budget_message: self
                .reasoning_budget_message
                .clone()
                .unwrap_or_else(|| DEFAULT_BUDGET_MESSAGE.into()),
        })
    }

    /// Variables for a one-shot render (`run --chat`, `tokenize --chat`): the kwargs, and
    /// thinking off when the budget is 0.
    pub fn render_vars(&self, messages: Value) -> Result<Value> {
        let mut vars = serde_json::json!({"messages": messages, "add_generation_prompt": true});
        for (k, v) in self.kwargs()? {
            vars[k] = v;
        }
        if self.reasoning_budget == 0 {
            vars["enable_thinking"] = false.into();
        }
        Ok(vars)
    }
}

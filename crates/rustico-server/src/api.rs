//! Request and response bodies of the OpenAI-compatible and llama.cpp-like endpoints.

use std::collections::HashMap;

use rustico_engine::SamplerParams;
use rustico_engine::sampler::SEED_RANDOM;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// `prompt` of `/v1/completions`: text or token ids (one prompt per request).
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum Prompt {
    Text(String),
    Tokens(Vec<u32>),
    Texts(Vec<String>),
}

/// `stop`: one string or several.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum Stop {
    One(String),
    Many(Vec<String>),
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

/// Generation fields shared by the completion endpoints (OpenAI names, plus llama.cpp's
/// `top_k`, `min_p`, `repeat_penalty`, `repeat_last_n`, `n_predict`).
#[derive(Clone, Debug, Default, Deserialize)]
pub struct GenFields {
    pub max_tokens: Option<usize>,
    pub max_completion_tokens: Option<usize>,
    pub n_predict: Option<i64>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub min_p: Option<f32>,
    pub seed: Option<i64>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repeat_penalty: Option<f32>,
    pub repeat_last_n: Option<usize>,
    pub stop: Option<Stop>,
    /// Token id (as a string, the OpenAI form) → bias.
    pub logit_bias: Option<HashMap<String, f32>>,
    #[serde(default)]
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
    pub n: Option<usize>,
    /// `true` (chat) or a count (completions), with `top_logprobs`: stream the probabilities of
    /// the generated tokens (streaming only).
    pub logprobs: Option<serde_json::Value>,
    pub top_logprobs: Option<usize>,
    /// Scheduling priority, higher first (extension; default 0).
    pub priority: Option<i32>,
    /// OpenAI's `response_format`: `{"type":"json_object"}` or
    /// `{"type":"json_schema","json_schema":{"schema":{…}}}` (`{"type":"text"}`: no constraint).
    pub response_format: Option<Value>,
    /// llama.cpp's `json_schema` (the schema itself) and `grammar` (GBNF text) extensions.
    pub json_schema: Option<Value>,
    pub grammar: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CompletionRequest {
    pub model: Option<String>,
    pub prompt: Prompt,
    #[serde(flatten)]
    pub fields: GenFields,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ChatRequest {
    pub model: Option<String>,
    pub messages: Vec<Value>,
    pub tools: Option<Value>,
    /// `auto` (default), `none`, `required` or `{"type":"function","function":{"name":…}}`.
    pub tool_choice: Option<Value>,
    /// `false`: at most one call per answer (only enforced when `tool_choice` forces a call).
    pub parallel_tool_calls: Option<bool>,
    pub reasoning_effort: Option<String>,
    /// Extra template variables (`enable_thinking`, …), as llama.cpp's server accepts.
    pub chat_template_kwargs: Option<serde_json::Map<String, Value>>,
    /// `none` keeps the thinking in `content`; `deepseek`/`auto` moves it to `reasoning_content`.
    pub reasoning_format: Option<String>,
    /// Most thinking tokens (negative: unlimited, 0: no thinking); overrides `--reasoning-budget`.
    #[serde(alias = "thinking_budget_tokens", alias = "reasoning_budget_tokens")]
    pub reasoning_budget: Option<i64>,
    /// Shorthand for `chat_template_kwargs.enable_thinking`.
    pub enable_thinking: Option<bool>,
    #[serde(flatten)]
    pub fields: GenFields,
}

#[derive(Clone, Debug, Deserialize)]
pub struct TokenizeRequest {
    pub content: String,
    #[serde(default)]
    pub add_special: bool,
    #[serde(default)]
    pub parse_special: Option<bool>,
    #[serde(default)]
    pub with_pieces: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct DetokenizeRequest {
    pub tokens: Vec<u32>,
}

/// What a request asks of the scheduler and of the text post-processing.
#[derive(Clone, Debug, PartialEq)]
pub struct GenParams {
    pub max_tokens: Option<usize>,
    pub sampler: SamplerParams,
    pub stop: Vec<String>,
    pub logit_bias: Vec<(u32, f32)>,
    pub stream: bool,
    pub include_usage: bool,
    /// Scheduling priority (extension; higher first).
    pub priority: i32,
    /// Most likely tokens reported per generated token (0: none).
    pub top_logprobs: usize,
    /// The text must follow this GBNF grammar (from `grammar`, `json_schema` or
    /// `response_format`).
    pub grammar: Option<String>,
}

impl GenFields {
    /// The GBNF text the request constrains its output with, if any. Which of the three fields
    /// is used: `grammar`, then `json_schema`, then `response_format`.
    fn grammar_text(&self) -> Result<Option<String>, String> {
        use rustico_engine::grammar::{Grammar, json_object_gbnf, schema_to_gbnf};
        let text = if let Some(g) = &self.grammar {
            g.clone()
        } else if let Some(s) = &self.json_schema {
            schema_to_gbnf(s).map_err(|e| e.to_string())?
        } else if let Some(rf) = &self.response_format {
            match rf.get("type").and_then(Value::as_str) {
                None | Some("text") => return Ok(None),
                Some("json_object") => json_object_gbnf(),
                Some("json_schema") => {
                    let s = rf
                        .pointer("/json_schema/schema")
                        .or_else(|| rf.get("schema"))
                        .ok_or("response_format json_schema needs json_schema.schema")?;
                    schema_to_gbnf(s).map_err(|e| e.to_string())?
                }
                Some(t) => return Err(format!("response_format type {t:?} is not supported")),
            }
        } else {
            return Ok(None);
        };
        // refuse a broken grammar here, with a 400, not when the request is already running
        Grammar::parse(&text).map_err(|e| e.to_string())?;
        Ok(Some(text))
    }

    /// Sampler and limits, with llama.cpp's defaults for what is not given.
    pub fn params(&self, n_vocab: usize) -> Result<GenParams, String> {
        if self.n.is_some_and(|n| n != 1) {
            return Err("only n = 1 is supported".into());
        }
        let d = SamplerParams::default();
        let max_tokens = match (self.max_completion_tokens, self.max_tokens, self.n_predict) {
            (Some(n), _, _) | (None, Some(n), _) => Some(n),
            (None, None, Some(n)) if n >= 0 => Some(n as usize),
            _ => None,
        };
        let mut logit_bias = Vec::new();
        for (k, &b) in self.logit_bias.iter().flatten() {
            let t: u32 = k
                .parse()
                .map_err(|_| format!("logit_bias: {k:?} is not a token id"))?;
            if t as usize >= n_vocab {
                return Err(format!("logit_bias: token {t} ≥ n_vocab {n_vocab}"));
            }
            logit_bias.push((t, b));
        }
        logit_bias.sort_by_key(|&(t, _)| t);
        let stop = match &self.stop {
            None => Vec::new(),
            Some(Stop::One(s)) => vec![s.clone()],
            Some(Stop::Many(v)) => v.clone(),
        };
        let sampler = SamplerParams {
            temperature: self.temperature.unwrap_or(d.temperature),
            top_k: self.top_k.unwrap_or(d.top_k),
            top_p: self.top_p.unwrap_or(d.top_p),
            min_p: self.min_p.unwrap_or(d.min_p),
            seed: match self.seed {
                Some(s) if s >= 0 => s as u32,
                _ => SEED_RANDOM,
            },
            penalty_last_n: self.repeat_last_n.unwrap_or(d.penalty_last_n),
            repeat_penalty: self.repeat_penalty.unwrap_or(d.repeat_penalty),
            frequency_penalty: self.frequency_penalty.unwrap_or(d.frequency_penalty),
            presence_penalty: self.presence_penalty.unwrap_or(d.presence_penalty),
            ..d
        };
        let grammar = self.grammar_text()?;
        Ok(GenParams {
            max_tokens,
            grammar,
            sampler,
            stop,
            logit_bias,
            stream: self.stream,
            include_usage: self
                .stream_options
                .as_ref()
                .is_some_and(|o| o.include_usage),
            priority: self.priority.unwrap_or(0),
            top_logprobs: match (&self.logprobs, self.top_logprobs) {
                (Some(serde_json::Value::Bool(true)), n) => n.unwrap_or(1),
                (Some(serde_json::Value::Number(n)), _) => n.as_u64().unwrap_or(0) as usize,
                _ => 0,
            }
            .min(20),
        })
    }
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

/// llama.cpp-style timings of a request.
#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
pub struct Timings {
    pub cache_n: usize,
    pub prompt_n: usize,
    pub prompt_ms: f64,
    pub prompt_per_second: f64,
    pub predicted_n: usize,
    pub predicted_ms: f64,
    pub predicted_per_second: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_map_to_params() {
        let f: GenFields = serde_json::from_value(serde_json::json!({
            "max_tokens": 7, "temperature": 0, "top_k": 5, "seed": 3,
            "presence_penalty": 0.5, "stop": "END", "logit_bias": {"12": -100, "3": 2.5},
            "stream": true, "stream_options": {"include_usage": true}
        }))
        .unwrap();
        let p = f.params(100).unwrap();
        assert_eq!(p.max_tokens, Some(7));
        assert_eq!(p.sampler.temperature, 0.0);
        assert_eq!((p.sampler.top_k, p.sampler.seed), (5, 3));
        assert_eq!(p.sampler.presence_penalty, 0.5);
        assert_eq!(p.sampler.top_p, SamplerParams::default().top_p);
        assert_eq!(p.stop, vec!["END".to_string()]);
        assert_eq!(p.logit_bias, vec![(3, 2.5), (12, -100.0)]);
        assert!(p.stream && p.include_usage);

        let f: GenFields =
            serde_json::from_value(serde_json::json!({"stop": ["a", "b"], "n_predict": -1}))
                .unwrap();
        let p = f.params(100).unwrap();
        assert_eq!((p.max_tokens, p.sampler.seed), (None, SEED_RANDOM));
        assert_eq!(p.stop.len(), 2);

        let bad = |v| {
            serde_json::from_value::<GenFields>(v)
                .unwrap()
                .params(100)
                .unwrap_err()
        };
        assert!(bad(serde_json::json!({"n": 2})).contains("n = 1"));
        assert!(bad(serde_json::json!({"logit_bias": {"x": 1}})).contains("token id"));
        assert!(bad(serde_json::json!({"logit_bias": {"100": 1}})).contains("n_vocab"));
    }

    #[test]
    fn prompt_forms() {
        let p: CompletionRequest =
            serde_json::from_value(serde_json::json!({"prompt": [1, 2, 3]})).unwrap();
        assert!(matches!(p.prompt, Prompt::Tokens(ref t) if t == &[1, 2, 3]));
        let p: CompletionRequest =
            serde_json::from_value(serde_json::json!({"prompt": "hi", "max_tokens": 3})).unwrap();
        assert!(matches!(p.prompt, Prompt::Text(ref t) if t == "hi"));
        assert_eq!(p.fields.max_tokens, Some(3));
    }
}

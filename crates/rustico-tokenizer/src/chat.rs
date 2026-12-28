//! Chat templates (`tokenizer.chat_template`) rendered with `minijinja`.
//!
//! The templates shipped in GGUF files are written for HuggingFace's Jinja2 environment. This
//! module adds what that environment provides beyond standard Jinja: Python methods on values
//! (`dict.get`, `str.strip`, … through `minijinja-contrib`'s pycompat), `raise_exception`,
//! a `tojson` that formats like Python's `json.dumps(ensure_ascii=False)` and the
//! `{% generation %}` block (rendered transparently, it only marks the assistant loss mask).

use minijinja::{Environment, Error, ErrorKind, Value, context};

#[derive(Debug, thiserror::Error)]
pub enum ChatTemplateError {
    #[error("invalid chat template: {0}")]
    Parse(String),
    /// Raised by the template itself (`raise_exception`), e.g. an unsupported role.
    #[error("chat template error: {0}")]
    Raised(String),
    #[error("chat template rendering failed: {0}")]
    Render(String),
}

pub struct ChatTemplate {
    env: Environment<'static>,
    bos_token: String,
    eos_token: String,
    source: String,
    mistral: bool,
}

const NAME: &str = "chat";

impl ChatTemplate {
    pub fn new(source: &str, bos_token: &str, eos_token: &str) -> Result<Self, ChatTemplateError> {
        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |msg: String| -> Result<Value, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg).with_raised())
        });
        env.add_filter("tojson", tojson);
        env.add_template_owned(NAME, strip_generation_tags(source))
            .map_err(|e| ChatTemplateError::Parse(format!("{e:#}")))?;
        Ok(Self {
            env,
            bos_token: bos_token.into(),
            eos_token: eos_token.into(),
            source: source.into(),
            mistral: source.contains("[TOOL_CALLS]") || source.contains("[THINK]"),
        })
    }

    /// The template in `tokenizer.chat_template`, with BOS/EOS texts from the tokenizer.
    /// `Ok(None)` if the model has no template.
    pub fn from_gguf(
        h: &rustico_gguf::GgufHeader,
        tok: &crate::Tokenizer,
    ) -> Result<Option<Self>, ChatTemplateError> {
        let Some(src) = h.get_str("tokenizer.chat_template") else {
            return Ok(None);
        };
        let text = |id: Option<crate::TokenId>| {
            id.and_then(|i| tok.token_text(i))
                .unwrap_or_default()
                .to_owned()
        };
        Self::new(src, &text(tok.bos), &text(tok.eos)).map(Some)
    }

    /// A template given as text (`--chat-template`, `--chat-template-file`), with the BOS/EOS
    /// texts of `tok`.
    pub fn from_source(src: &str, tok: &crate::Tokenizer) -> Result<Self, ChatTemplateError> {
        let text = |id: Option<crate::TokenId>| {
            id.and_then(|i| tok.token_text(i))
                .unwrap_or_default()
                .to_owned()
        };
        Self::new(src, &text(tok.bos), &text(tok.eos))
    }

    /// The Jinja source of the template (for detecting the tool-call syntax it documents).
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Whether the template speaks Mistral's syntax: `[THINK]…[/THINK]` reasoning and
    /// `[TOOL_CALLS]name[ARGS]{…}` calls, instead of `<think>` and `<function=…>`.
    pub fn mistral(&self) -> bool {
        self.mistral
    }

    /// Renders with the given variables: `messages`, `tools`, `add_generation_prompt` and any
    /// template-specific option (`enable_thinking`, `reasoning_effort`, …).
    pub fn render(&self, vars: &serde_json::Value) -> Result<String, ChatTemplateError> {
        let t = self
            .env
            .get_template(NAME)
            .expect("template added in new()");
        let ctx = context! {
            bos_token => &self.bos_token,
            eos_token => &self.eos_token,
            ..Value::from(minijinja::value::Serde(vars))
        };
        t.render(ctx).map_err(|e| {
            let raised = std::iter::successors(Some(&e as &dyn std::error::Error), |e| e.source())
                .filter_map(|e| e.downcast_ref::<Error>())
                .find(|e| e.is_raised());
            match raised {
                Some(r) => {
                    let d = r.detail().unwrap_or_default();
                    ChatTemplateError::Raised(d.strip_prefix(RAISED_PREFIX).unwrap_or(d).to_owned())
                }
                None => ChatTemplateError::Render(format!("{e:#}")),
            }
        })
    }
}

/// Marker for errors coming from `raise_exception`.
trait Raised {
    fn with_raised(self) -> Self;
    fn is_raised(&self) -> bool;
}

const RAISED_PREFIX: &str = "\u{0}raised\u{0}";

impl Raised for Error {
    fn with_raised(self) -> Self {
        let detail = self.detail().unwrap_or_default().to_owned();
        Error::new(self.kind(), format!("{RAISED_PREFIX}{detail}"))
    }
    fn is_raised(&self) -> bool {
        self.detail().is_some_and(|d| d.starts_with(RAISED_PREFIX))
    }
}

impl ChatTemplateError {
    /// The bare message (for `Raised`, the text passed to `raise_exception`).
    pub fn message(&self) -> &str {
        match self {
            Self::Parse(m) | Self::Render(m) | Self::Raised(m) => m,
        }
    }
}

/// Turns `{% generation %}` / `{% endgeneration %}` (HF extension) into a no-op block,
/// keeping the whitespace-control markers.
fn strip_generation_tags(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(start) = rest.find("{%") {
        let Some(len) = rest[start..].find("%}") else {
            break;
        };
        let tag = &rest[start + 2..start + len];
        let inner = tag.trim_matches(|c: char| c == '-' || c == '+' || c.is_whitespace());
        let repl = match inner {
            "generation" => Some("if true"),
            "endgeneration" => Some("endif"),
            _ => None,
        };
        out.push_str(&rest[..start + 2]);
        match repl {
            Some(r) => {
                let lead = &tag[..tag.len() - tag.trim_start_matches(['-', '+']).len()];
                let trail = &tag[tag.trim_end_matches(['-', '+']).len()..];
                out.push_str(&format!("{lead} {r} {trail}"));
            }
            None => out.push_str(tag),
        }
        out.push_str("%}");
        rest = &rest[start + len + 2..];
    }
    out.push_str(rest);
    out
}

/// `tojson` as in HF's environment: `json.dumps(x, ensure_ascii=False)` with the default
/// `", "` / `": "` separators and key order preserved.
fn tojson(v: Value) -> Result<Value, Error> {
    let j = serde_json::to_value(&v)
        .map_err(|e| Error::new(ErrorKind::InvalidOperation, format!("tojson: {e}")))?;
    let mut s = String::new();
    write_py_json(&j, &mut s);
    Ok(Value::from_safe_string(s))
}

fn write_py_json(v: &serde_json::Value, out: &mut String) {
    use serde_json::Value as J;
    match v {
        J::Null => out.push_str("null"),
        J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        J::Number(n) => match (n.as_i64(), n.as_u64(), n.as_f64()) {
            (Some(i), _, _) => out.push_str(&i.to_string()),
            (_, Some(u), _) => out.push_str(&u.to_string()),
            (_, _, Some(f)) => out.push_str(&py_float_repr(f)),
            _ => out.push_str(&n.to_string()),
        },
        J::String(s) => out.push_str(&serde_json::to_string(s).expect("string serializes")),
        J::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_json(x, out);
            }
            out.push(']');
        }
        J::Object(o) => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(k).expect("string serializes"));
                out.push_str(": ");
                write_py_json(x, out);
            }
            out.push('}');
        }
    }
}

/// Python's `repr(float)`: shortest round-trip digits, exponent form when exp < -4 or >= 16.
fn py_float_repr(f: f64) -> String {
    if f.is_nan() {
        return "NaN".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    // `{:e}` gives the shortest round-trip mantissa, e.g. "2.5e0", "1e-6".
    let e = format!("{f:e}");
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let (sign, mant) = mant.strip_prefix('-').map_or(("", mant), |m| ("-", m));
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    if (-4..16).contains(&exp) {
        let point = exp + 1; // digits before the decimal point
        let s = if point <= 0 {
            format!("0.{}{}", "0".repeat((-point) as usize), digits)
        } else if point as usize >= digits.len() {
            format!("{}{}.0", digits, "0".repeat(point as usize - digits.len()))
        } else {
            format!(
                "{}.{}",
                &digits[..point as usize],
                &digits[point as usize..]
            )
        };
        format!("{sign}{s}")
    } else {
        let m = if digits.len() > 1 {
            format!("{}.{}", &digits[..1], &digits[1..])
        } else {
            digits
        };
        format!(
            "{sign}{m}e{}{:02}",
            if exp < 0 { '-' } else { '+' },
            exp.abs()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_repr_like_python() {
        for (f, s) in [
            (1.0, "1.0"),
            (2.5, "2.5"),
            (-0.1, "-0.1"),
            (1e-6, "1e-06"),
            (0.0001, "0.0001"),
            (123456789.125, "123456789.125"),
            (1e16, "1e+16"),
            (1.5e300, "1.5e+300"),
            (0.0, "0.0"),
        ] {
            assert_eq!(py_float_repr(f), s);
        }
    }

    #[test]
    fn generation_tags_become_noops() {
        assert_eq!(
            strip_generation_tags("a{%- generation -%}b{% endgeneration %}c{{ x }}"),
            "a{%- if true -%}b{% endif %}c{{ x }}"
        );
    }

    #[test]
    fn renders_with_python_methods_and_tojson() {
        let t = ChatTemplate::new(
            "{{ bos_token }}{% for m in messages %}{{ m.get('role') | upper }}:{{ m.content.strip() }}{% endfor %}{{ tools | tojson }}{{ eos_token }}",
            "<s>",
            "</s>",
        )
        .unwrap();
        let out = t
            .render(&serde_json::json!({
                "messages": [{"role": "user", "content": "  hi  "}],
                "tools": [{"b": 1, "a": [true, null, 0.5, "è\"x"]}],
            }))
            .unwrap();
        assert_eq!(
            out,
            "<s>USER:hi[{\"b\": 1, \"a\": [true, null, 0.5, \"è\\\"x\"]}]</s>"
        );
    }

    #[test]
    fn raise_exception_is_reported() {
        let t = ChatTemplate::new("{{ raise_exception('bad role ' ~ r) }}", "", "").unwrap();
        let e = t.render(&serde_json::json!({"r": "robot"})).unwrap_err();
        assert!(matches!(e, ChatTemplateError::Raised(_)), "{e:?}");
        assert_eq!(e.message(), "bad role robot");
    }
}

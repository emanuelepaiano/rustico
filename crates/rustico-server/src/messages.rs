//! Chat messages as agentic OpenAI clients send them, made fit for the chat template.
//!
//! Clients (OpenCode, Goose, `dsh`, OpenWebUI, the OpenAI SDK) send more than the classic
//! `system`/`user`/`assistant` strings: the `developer` role, `tool` results whose content is an
//! array of text parts, `assistant` turns with `tool_calls` and `reasoning_content` (or
//! `reasoning`) from the previous step. A template reads only what it was written for, so this
//! module adapts the messages to the one in use, looking at its source:
//!
//! - `developer` becomes `system` unless the template knows the role;
//! - text-only content arrays of `system`, `developer`, `assistant` and `tool` messages become a
//!   string (OpenAI allows both, templates mostly expect a string); a `tool` content that is
//!   neither a string nor an array is written as JSON, `null` becomes empty;
//! - `reasoning` is read as `reasoning_content`; that field is kept when the template renders it
//!   and dropped when it does not (the model then never sees thoughts it cannot place).
//!
//! Image parts are taken out earlier (`vision::extract_images`); `user` content is left alone.

use serde_json::Value;

/// Adapts `messages` to the template whose source is `template`.
pub fn normalize(messages: &mut [Value], template: &str) {
    let knows_developer = template.contains("developer");
    let keeps_reasoning = template.contains("reasoning_content");
    for m in messages.iter_mut() {
        let Some(obj) = m.as_object_mut() else {
            continue;
        };
        if !knows_developer && obj.get("role").and_then(Value::as_str) == Some("developer") {
            obj.insert("role".into(), "system".into());
        }
        let role = obj
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        if matches!(role.as_str(), "system" | "developer" | "assistant" | "tool") {
            if let Some(text) = obj.get("content").and_then(text_only) {
                obj.insert("content".into(), text.into());
            }
        }
        if role == "tool" {
            match obj.get("content") {
                None | Some(Value::Null) => {
                    obj.insert("content".into(), "".into());
                }
                Some(Value::String(_)) => {}
                Some(Value::Array(_)) => {}
                Some(other) => {
                    let s = other.to_string();
                    obj.insert("content".into(), s.into());
                }
            }
        }
        if role == "assistant" {
            if !obj.contains_key("reasoning_content") {
                if let Some(r) = obj.remove("reasoning") {
                    obj.insert("reasoning_content".into(), r);
                }
            } else {
                obj.remove("reasoning");
            }
            let empty = match obj.get("reasoning_content") {
                None => false,
                Some(Value::Null) => true,
                Some(Value::String(s)) => s.trim().is_empty(),
                Some(_) => false,
            };
            if !keeps_reasoning || empty {
                obj.remove("reasoning_content");
            }
        }
    }
}

/// The text of a content array made only of text parts (or bare strings), joined; `None` for a
/// string, anything else, or an array with a part that is not text.
fn text_only(content: &Value) -> Option<String> {
    let parts = content.as_array()?;
    let mut out = String::new();
    for p in parts {
        match p {
            Value::String(s) => out.push_str(s),
            Value::Object(o) if o.get("type").and_then(Value::as_str) == Some("text") => {
                out.push_str(o.get("text").and_then(Value::as_str).unwrap_or(""));
            }
            _ => return None,
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const PLAIN: &str = "{% for m in messages %}{{ m.content }}{% endfor %}";
    const THINKING: &str = "{{ m.reasoning_content }} developer";

    #[test]
    fn developer_becomes_system_unless_the_template_knows_it() {
        let mut a = vec![json!({"role": "developer", "content": "be brief"})];
        normalize(&mut a, PLAIN);
        assert_eq!(a[0]["role"], "system");
        let mut b = vec![json!({"role": "developer", "content": "be brief"})];
        normalize(&mut b, THINKING);
        assert_eq!(b[0]["role"], "developer");
    }

    #[test]
    fn text_arrays_become_strings_but_images_and_user_stay() {
        let mut m = vec![
            json!({"role": "tool", "tool_call_id": "c", "content": [
                {"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}),
            json!({"role": "system", "content": ["x", {"type": "text", "text": "y"}]}),
            json!({"role": "assistant", "content": [{"type": "refusal", "refusal": "no"}]}),
            json!({"role": "user", "content": [{"type": "text", "text": "hi"}]}),
        ];
        normalize(&mut m, PLAIN);
        assert_eq!(m[0]["content"], "ab");
        assert_eq!(m[0]["tool_call_id"], "c");
        assert_eq!(m[1]["content"], "xy");
        assert!(
            m[2]["content"].is_array(),
            "a non-text part is left as it is"
        );
        assert!(m[3]["content"].is_array(), "user content is not touched");
    }

    #[test]
    fn tool_content_of_any_shape_is_text() {
        let mut m = vec![
            json!({"role": "tool", "content": {"temp": 21}}),
            json!({"role": "tool", "content": null}),
            json!({"role": "tool"}),
            json!({"role": "tool", "content": 7}),
        ];
        normalize(&mut m, PLAIN);
        assert_eq!(m[0]["content"], r#"{"temp":21}"#);
        assert_eq!(m[1]["content"], "");
        assert_eq!(m[2]["content"], "");
        assert_eq!(m[3]["content"], "7");
    }

    #[test]
    fn reasoning_is_kept_for_templates_that_render_it_and_dropped_otherwise() {
        let turn = || {
            vec![
                json!({"role": "assistant", "content": "", "reasoning": "think", "tool_calls": []}),
                json!({"role": "assistant", "content": "a", "reasoning_content": "kept", "reasoning": "dup"}),
                json!({"role": "assistant", "content": "b", "reasoning_content": "  "}),
                json!({"role": "assistant", "content": "c", "reasoning_content": null}),
            ]
        };
        let mut with = turn();
        normalize(&mut with, "{{ message.reasoning_content }}");
        assert_eq!(with[0]["reasoning_content"], "think");
        assert!(with[0].get("reasoning").is_none());
        assert_eq!(with[1]["reasoning_content"], "kept");
        assert!(with[1].get("reasoning").is_none());
        assert!(
            with[2].get("reasoning_content").is_none(),
            "blank thoughts are dropped"
        );
        assert!(with[3].get("reasoning_content").is_none());
        let mut without = turn();
        normalize(&mut without, PLAIN);
        assert!(without.iter().all(|m| m.get("reasoning_content").is_none()));
        assert!(without.iter().all(|m| m.get("reasoning").is_none()));
    }

    #[test]
    fn plain_conversations_and_odd_entries_are_untouched() {
        let mut m = vec![
            json!({"role": "user", "content": "q"}),
            json!({"role": "assistant", "content": "a"}),
            json!("not an object"),
        ];
        let before = m.clone();
        normalize(&mut m, PLAIN);
        assert_eq!(m, before);
    }
}

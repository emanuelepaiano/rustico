//! Control tokens written in the text of a message.
//!
//! The rendered prompt is tokenized with its control tokens parsed, so one that a message merely
//! quotes (a file an agent read, a pasted chat template) would open or end a turn, a call or a
//! picture. Each is swapped for a private character before rendering and tokenized as ordinary
//! text after it. The idea is Strata's (`terminal/serve/frontend.py`, MIT, see THIRD_PARTY.md).

use rustico_tokenizer::Tokenizer;
use serde_json::Value;

/// First of the private characters (plane 16, which no icon font uses).
const BASE: u32 = 0x10_F000;
const END: u32 = 0x10_FFFD;

/// What an assistant message keeps as control tokens: a client may send back the raw text of a
/// call, where the model wrote them itself.
const CALLS: [&str; 6] = [
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "[TOOL_CALLS]",
    "[ARGS]",
];

fn marks(s: &str) -> bool {
    s.chars().any(|c| (BASE..=END).contains(&(c as u32)))
}

/// Applies `f` to every text of a message but its role, ids and types.
fn texts(v: &mut Value, f: &mut impl FnMut(&mut String)) {
    match v {
        Value::String(s) => f(s),
        Value::Array(a) => a.iter_mut().for_each(|v| texts(v, f)),
        Value::Object(o) => {
            for (k, v) in o.iter_mut() {
                if !matches!(k.as_str(), "role" | "type" | "id" | "tool_call_id") {
                    texts(v, f);
                }
            }
        }
        _ => {}
    }
}

fn swap(s: &mut String, specials: &[&str], keep: impl Fn(&str) -> bool) {
    for (i, t) in specials.iter().enumerate() {
        if s.contains(t) && !keep(t) {
            let c = char::from_u32(BASE + i as u32).expect("a private character");
            *s = s.replace(t, c.encode_utf8(&mut [0; 4]));
        }
    }
}

/// Swaps the control tokens quoted in `messages`. `tags`: the model's thinking markers, which an
/// assistant message that starts with them keeps for its first block. Whether any was swapped.
pub fn mark(messages: &mut [Value], tok: &Tokenizer, tags: crate::reasoning::Tags) -> bool {
    let specials = specials(tok);
    let (mut found, mut taken) = (false, false);
    for m in messages.iter_mut() {
        texts(m, &mut |s| {
            found |= specials.iter().any(|t| s.contains(t));
            taken |= marks(s);
        });
    }
    if !found || taken {
        return false;
    }
    for m in messages.iter_mut() {
        let own = m.get("role").and_then(Value::as_str) == Some("assistant");
        let keep = |t: &str| own && CALLS.contains(&t);
        // The thinking a client left in the content.
        let block = m
            .get("content")
            .and_then(Value::as_str)
            .filter(|c| own && c.trim_start().starts_with(tags.open))
            .and_then(|c| {
                let start = c.find(tags.open)? + tags.open.len();
                let len = c[start..].find(tags.close)?;
                let mut inner = c[start..start + len].to_owned();
                let mut rest = c[start + len + tags.close.len()..].to_owned();
                swap(&mut inner, &specials, keep);
                swap(&mut rest, &specials, keep);
                Some(format!("{}{inner}{}{rest}", &c[..start], tags.close))
            });
        texts(m, &mut |s| swap(s, &specials, keep));
        if let Some(c) = block {
            m["content"] = c.into();
        }
    }
    true
}

/// Tokenizes a prompt rendered from marked messages.
pub fn encode(prompt: &str, tok: &Tokenizer) -> Vec<u32> {
    let specials = specials(tok);
    let mut out = Vec::new();
    let mut at = 0;
    for (i, c) in prompt.char_indices() {
        let Some(t) = (c as u32)
            .checked_sub(BASE)
            .and_then(|n| specials.get(n as usize))
        else {
            continue;
        };
        out.extend(tok.encode(&prompt[at..i], at == 0, true));
        out.extend(tok.encode_plain(t));
        at = i + c.len_utf8();
    }
    out.extend(tok.encode(&prompt[at..], at == 0, true));
    out
}

fn specials(tok: &Tokenizer) -> Vec<&str> {
    tok.special_texts()
        .filter(|t| t.len() > 2 && t.starts_with(['<', '[']))
        .take((END - BASE) as usize)
        .collect()
}

//! Anthropic's Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`) on top of the
//! OpenAI chat path, so that Claude Code and other Anthropic clients can talk to `rustico`
//! without a translating proxy.
//!
//! Nothing here touches the engine: a request is translated to an OpenAI chat request and run by
//! [`crate::chat_completions`] (same template, tools, thinking and grammar machinery), and its
//! answer is translated back, as one JSON message or as Anthropic's event stream. Dropping the
//! stream (Ctrl-C in the client) drops the inner one, which cancels the request in the scheduler.
//!
//! What maps and how:
//! - `system` (string or text blocks) → a `system` message; `messages` blocks: `text`, `image`
//!   (base64 or URL), `tool_use` → `tool_calls`, `tool_result` → `tool` messages (sent first, as
//!   Anthropic orders them), `thinking` → `reasoning_content`;
//! - `tools` (`input_schema`) and `tool_choice` (`auto`, `any` → `required`, `tool`, `none`,
//!   `disable_parallel_tool_use`); server-side tools without a schema are ignored;
//! - `thinking {"type": "enabled", "budget_tokens": N}` → thinking on with a budget of `N` tokens
//!   (the server closes the block when it runs out); `disabled` → off; absent → the server's own
//!   default;
//! - `max_tokens`, `temperature`, `top_p`, `top_k`, `stop_sequences`, `stream`.
//!
//! Usage: `cache_read_input_tokens` is what the slot or prefix cache served (`timings.cache_n`).
//! With a `cache_control` marker anywhere in the request, the tokens that were evaluated are
//! reported as `cache_creation_input_tokens` (they are now cached) and `input_tokens` is 0;
//! without one they are `input_tokens`. The numbers arrive in the final `message_delta`, because
//! the prompt is not evaluated yet when `message_start` goes out (a `ping` every few seconds keeps
//! a long prefill from timing the client out). `cache_control` does not force a checkpoint: the
//! prefix cache keeps blocks on its own.

use std::convert::Infallible;
use std::time::Duration;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use http_body_util::BodyExt;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc::unbounded_channel;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::api::ChatRequest;
use crate::{AppState, JsonBody, messages, toolcalls, vision};
use std::sync::Arc;

/// A `ping` goes out when the inner stream has been silent this long (a long prefill).
const PING_EVERY: Duration = Duration::from_secs(10);

/// Anthropic's error body.
fn error_body(status: StatusCode, msg: &str) -> Value {
    let kind = match status.as_u16() {
        400 | 413 | 422 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        429 => "rate_limit_error",
        529 => "overloaded_error",
        _ => "api_error",
    };
    json!({"type": "error", "error": {"type": kind, "message": msg}})
}

fn error_response(status: StatusCode, msg: &str) -> Response {
    (status, axum::Json(error_body(status, msg))).into_response()
}

// ---------------------------------------------------------------------------------------------
// Request: Anthropic → OpenAI chat
// ---------------------------------------------------------------------------------------------

/// The text of a content that is a string or an array of text blocks.
fn plain_text(c: &Value) -> String {
    match c {
        Value::String(s) => s.clone(),
        Value::Array(a) => a
            .iter()
            .filter_map(|b| match b {
                Value::String(s) => Some(s.as_str()),
                b if b.get("type").and_then(Value::as_str) == Some("text") => {
                    b.get("text").and_then(Value::as_str)
                }
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn has_cache_control(v: &Value) -> bool {
    match v {
        Value::Object(o) => {
            o.get("cache_control").is_some_and(|c| !c.is_null())
                || o.values().any(has_cache_control)
        }
        Value::Array(a) => a.iter().any(has_cache_control),
        _ => false,
    }
}

/// An image block as an OpenAI `image_url` part.
fn image_part(b: &Value) -> Result<Value, String> {
    let src = b.get("source").ok_or("image block without `source`")?;
    let url = match src.get("type").and_then(Value::as_str) {
        Some("base64") => format!(
            "data:{};base64,{}",
            src.get("media_type")
                .and_then(Value::as_str)
                .unwrap_or("image/png"),
            src.get("data")
                .and_then(Value::as_str)
                .ok_or("image source without `data`")?
        ),
        Some("url") => src
            .get("url")
            .and_then(Value::as_str)
            .ok_or("image source without `url`")?
            .to_owned(),
        o => return Err(format!("image source type {o:?} is not supported")),
    };
    Ok(json!({"type": "image_url", "image_url": {"url": url}}))
}

fn user_message(content: &Value, out: &mut Vec<Value>) -> Result<(), String> {
    let blocks = match content {
        Value::String(s) => {
            out.push(json!({"role": "user", "content": s}));
            return Ok(());
        }
        Value::Array(a) => a,
        _ => return Err("message content must be a string or an array of blocks".into()),
    };
    let mut tools = Vec::new();
    let mut parts: Vec<Value> = Vec::new();
    for b in blocks {
        match b.get("type").and_then(Value::as_str) {
            Some("text") => {
                let t = b.get("text").and_then(Value::as_str).unwrap_or("");
                parts.push(json!({"type": "text", "text": t}));
            }
            Some("image") => parts.push(image_part(b)?),
            Some("tool_result") => {
                let id = b
                    .get("tool_use_id")
                    .and_then(Value::as_str)
                    .ok_or("tool_result without `tool_use_id`")?;
                let c = b.get("content").unwrap_or(&Value::Null);
                let mut text = plain_text(c);
                if c.as_array().is_some_and(|a| {
                    a.iter()
                        .any(|x| x.get("type").and_then(Value::as_str) == Some("image"))
                }) {
                    if !text.is_empty() {
                        text.push('\n');
                    }
                    text.push_str("[image]");
                }
                tools.push(json!({"role": "tool", "tool_call_id": id, "content": text}));
            }
            o => {
                return Err(format!(
                    "content block type {o:?} is not supported in a user message"
                ));
            }
        }
    }
    // Anthropic puts the tool results first in a user turn; so do we.
    out.extend(tools);
    if parts.iter().all(|p| p["type"] == "text") && !parts.is_empty() {
        let t: Vec<&str> = parts.iter().filter_map(|p| p["text"].as_str()).collect();
        out.push(json!({"role": "user", "content": t.join("\n\n")}));
    } else if !parts.is_empty() {
        out.push(json!({"role": "user", "content": parts}));
    }
    Ok(())
}

fn assistant_message(content: &Value, out: &mut Vec<Value>) -> Result<(), String> {
    let blocks = match content {
        Value::String(s) => {
            out.push(json!({"role": "assistant", "content": s}));
            return Ok(());
        }
        Value::Array(a) => a,
        _ => return Err("message content must be a string or an array of blocks".into()),
    };
    let (mut text, mut thinking) = (String::new(), String::new());
    let mut calls = Vec::new();
    for b in blocks {
        match b.get("type").and_then(Value::as_str) {
            Some("text") => text.push_str(b.get("text").and_then(Value::as_str).unwrap_or("")),
            Some("thinking") => {
                thinking.push_str(b.get("thinking").and_then(Value::as_str).unwrap_or(""));
            }
            Some("redacted_thinking") => {}
            Some("tool_use") => {
                let name = b
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or("tool_use without `name`")?;
                let id = b.get("id").and_then(Value::as_str).unwrap_or("");
                let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                calls.push(json!({"id": id, "type": "function",
                    "function": {"name": name, "arguments": input.to_string()}}));
            }
            o => {
                return Err(format!(
                    "content block type {o:?} is not supported in an assistant message"
                ));
            }
        }
    }
    let mut m = json!({"role": "assistant", "content": text});
    if !thinking.is_empty() {
        m["reasoning_content"] = thinking.into();
    }
    if !calls.is_empty() {
        m["tool_calls"] = calls.into();
    }
    out.push(m);
    Ok(())
}

/// The OpenAI chat request for an Anthropic one, and whether it carries a `cache_control` marker.
fn to_openai(req: &Value) -> Result<(Value, bool), String> {
    let cache = has_cache_control(req);
    let mut messages: Vec<Value> = Vec::new();
    if let Some(sys) = req.get("system").filter(|s| !s.is_null()) {
        let t = plain_text(sys);
        if !t.is_empty() {
            messages.push(json!({"role": "system", "content": t}));
        }
    }
    for m in req
        .get("messages")
        .and_then(Value::as_array)
        .ok_or("`messages` is required")?
    {
        let content = m.get("content").unwrap_or(&Value::Null);
        match m.get("role").and_then(Value::as_str) {
            Some("user") => user_message(content, &mut messages)?,
            Some("assistant") => assistant_message(content, &mut messages)?,
            o => return Err(format!("message role {o:?} is not supported")),
        }
    }
    let mut body = Map::new();
    body.insert("messages".into(), messages.into());
    if let Some(m) = req.get("model") {
        body.insert("model".into(), m.clone());
    }
    for k in ["max_tokens", "temperature", "top_p", "top_k", "stream"] {
        if let Some(v) = req.get(k).filter(|v| !v.is_null()) {
            body.insert(k.into(), v.clone());
        }
    }
    if let Some(s) = req.get("stop_sequences").filter(|s| s.is_array()) {
        body.insert("stop".into(), s.clone());
    }
    // Tools: only the ones with a schema (the server-side tools of Anthropic have none).
    let tools: Vec<Value> = req
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|t| {
            let schema = t.get("input_schema")?;
            Some(json!({"type": "function", "function": {
                "name": t.get("name")?, "description": t.get("description").cloned().unwrap_or(Value::Null),
                "parameters": schema}}))
        })
        .collect();
    if !tools.is_empty() {
        body.insert("tools".into(), tools.into());
        if let Some(tc) = req.get("tool_choice").filter(|t| t.is_object()) {
            let choice = match tc.get("type").and_then(Value::as_str) {
                Some("auto") | None => json!("auto"),
                Some("any") => json!("required"),
                Some("none") => json!("none"),
                Some("tool") => {
                    let n = tc
                        .get("name")
                        .and_then(Value::as_str)
                        .ok_or("tool_choice `tool` needs a `name`")?;
                    json!({"type": "function", "function": {"name": n}})
                }
                Some(o) => return Err(format!("tool_choice type {o:?} is not supported")),
            };
            body.insert("tool_choice".into(), choice);
            if tc.get("disable_parallel_tool_use").and_then(Value::as_bool) == Some(true) {
                body.insert("parallel_tool_calls".into(), false.into());
            }
        }
    }
    if let Some(t) = req.get("thinking").filter(|t| t.is_object()) {
        match t.get("type").and_then(Value::as_str) {
            Some("enabled") => {
                body.insert("enable_thinking".into(), true.into());
                if let Some(n) = t.get("budget_tokens").and_then(Value::as_i64) {
                    body.insert("reasoning_budget".into(), n.into());
                }
            }
            Some("disabled") => {
                body.insert("enable_thinking".into(), false.into());
            }
            _ => {}
        }
    }
    Ok((Value::Object(body), cache))
}

// ---------------------------------------------------------------------------------------------
// Answer: OpenAI chat → Anthropic
// ---------------------------------------------------------------------------------------------

fn stop_reason(finish: &str) -> &'static str {
    match finish {
        "tool_calls" => "tool_use",
        "length" | "context" => "max_tokens",
        _ => "end_turn",
    }
}

fn new_id(prefix: &str) -> String {
    format!(
        "{prefix}{}",
        toolcalls::new_call_id().trim_start_matches("call_")
    )
}

/// Anthropic's `usage` from the server's timings.
fn usage(timings: &Value, cache: bool) -> Value {
    let n = |k: &str| timings.get(k).and_then(Value::as_u64).unwrap_or(0);
    let fresh = n("prompt_n");
    let (input, created) = if cache { (0, fresh) } else { (fresh, 0) };
    json!({
        "input_tokens": input,
        "cache_creation_input_tokens": created,
        "cache_read_input_tokens": n("cache_n"),
        "output_tokens": n("predicted_n"),
    })
}

/// One OpenAI chat completion as an Anthropic message.
fn to_message(v: &Value, model: &str, cache: bool) -> Value {
    let choice = &v["choices"][0];
    let m = &choice["message"];
    let mut content: Vec<Value> = Vec::new();
    if let Some(t) = m["reasoning_content"]
        .as_str()
        .filter(|t| !t.trim().is_empty())
    {
        content.push(json!({"type": "thinking", "thinking": t.trim(), "signature": ""}));
    }
    if let Some(t) = m["content"]
        .as_str()
        .map(str::trim)
        .filter(|t| !t.is_empty())
    {
        content.push(json!({"type": "text", "text": t}));
    }
    for c in m["tool_calls"].as_array().into_iter().flatten() {
        let args = c["function"]["arguments"].as_str().unwrap_or("{}");
        content.push(json!({
            "type": "tool_use",
            "id": c["id"],
            "name": c["function"]["name"],
            "input": serde_json::from_str::<Value>(args).unwrap_or_else(|_| json!({})),
        }));
    }
    json!({
        "id": new_id("msg_"),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason(choice["finish_reason"].as_str().unwrap_or("stop")),
        "stop_sequence": null,
        "usage": usage(&v["timings"], cache),
    })
}

fn sse(name: &str, data: Value) -> SseEvent {
    SseEvent::default().event(name).data(data.to_string())
}

/// The block being written to the stream.
#[derive(PartialEq)]
enum Open {
    Thinking,
    Text,
}

/// Turns the OpenAI chunks of one answer into Anthropic events.
struct Stream {
    tx: tokio::sync::mpsc::UnboundedSender<Result<SseEvent, Infallible>>,
    index: usize,
    open: Option<Open>,
    /// Whitespace seen before the first text of a block: dropped if nothing follows.
    lead: String,
    stop: &'static str,
    usage: Value,
    cache: bool,
}

impl Stream {
    /// `false`: the client is gone.
    fn send(&self, name: &str, data: Value) -> bool {
        self.tx.send(Ok(sse(name, data))).is_ok()
    }

    fn close(&mut self) -> bool {
        if self.open.take().is_some() {
            let ok = self.send(
                "content_block_stop",
                json!({"type": "content_block_stop", "index": self.index}),
            );
            self.index += 1;
            return ok;
        }
        true
    }

    fn start(&mut self, kind: Open, block: Value) -> bool {
        if self.open.as_ref() == Some(&kind) {
            return true;
        }
        if !self.close() {
            return false;
        }
        self.open = Some(kind);
        self.send(
            "content_block_start",
            json!({"type": "content_block_start", "index": self.index, "content_block": block}),
        )
    }

    fn delta(&self, delta: Value) -> bool {
        self.send(
            "content_block_delta",
            json!({"type": "content_block_delta", "index": self.index, "delta": delta}),
        )
    }

    fn text(&mut self, t: &str) -> bool {
        if self.open != Some(Open::Text) {
            self.lead.push_str(t);
            if self.lead.trim().is_empty() {
                return true;
            }
            let all = std::mem::take(&mut self.lead);
            return self.start(Open::Text, json!({"type": "text", "text": ""}))
                && self.delta(json!({"type": "text_delta", "text": all}));
        }
        self.delta(json!({"type": "text_delta", "text": t}))
    }

    /// One OpenAI chunk. `false`: stop (client gone).
    fn chunk(&mut self, c: &Value) -> bool {
        if let Some(e) = c.get("error") {
            let msg = e["message"].as_str().unwrap_or("error");
            let _ = self.send("error", error_body(StatusCode::INTERNAL_SERVER_ERROR, msg));
            return false;
        }
        if c.get("timings").is_some_and(|t| !t.is_null()) {
            self.usage = usage(&c["timings"], self.cache);
        }
        for ch in c["choices"].as_array().into_iter().flatten() {
            let d = &ch["delta"];
            if let Some(t) = d["reasoning_content"].as_str().filter(|t| !t.is_empty()) {
                let ok = self.start(
                    Open::Thinking,
                    json!({"type": "thinking", "thinking": "", "signature": ""}),
                ) && self.delta(json!({"type": "thinking_delta", "thinking": t}));
                if !ok {
                    return false;
                }
            }
            if let Some(t) = d["content"].as_str().filter(|t| !t.is_empty())
                && !self.text(t)
            {
                return false;
            }
            for tc in d["tool_calls"].as_array().into_iter().flatten() {
                self.lead.clear();
                if !self.close() {
                    return false;
                }
                let args = tc["function"]["arguments"].as_str().unwrap_or("");
                let ok = self.send(
                    "content_block_start",
                    json!({"type": "content_block_start", "index": self.index, "content_block": {
                        "type": "tool_use", "id": tc["id"], "name": tc["function"]["name"], "input": {}}}),
                ) && (args.is_empty()
                    || self.delta(json!({"type": "input_json_delta", "partial_json": args})))
                    && self.send("content_block_stop", json!({"type": "content_block_stop", "index": self.index}));
                self.index += 1;
                if !ok {
                    return false;
                }
            }
            if let Some(f) = ch["finish_reason"].as_str() {
                self.stop = stop_reason(f);
            }
        }
        true
    }

    fn finish(&mut self) {
        self.lead.clear();
        if !self.close() {
            return;
        }
        let _ = self.send(
            "message_delta",
            json!({"type": "message_delta",
                   "delta": {"stop_reason": self.stop, "stop_sequence": null},
                   "usage": self.usage}),
        ) && self.send("message_stop", json!({"type": "message_stop"}));
    }
}

/// The inner answer is an error: its message, in Anthropic's shape.
async fn inner_error(res: Response) -> Response {
    let status = res.status();
    let bytes = res
        .into_body()
        .collect()
        .await
        .map(|b| b.to_bytes())
        .unwrap_or_default();
    let msg = serde_json::from_slice::<Value>(&bytes)
        .ok()
        .and_then(|v| v["error"]["message"].as_str().map(str::to_owned))
        .unwrap_or_else(|| String::from_utf8_lossy(&bytes).into_owned());
    error_response(status, &msg)
}

/// `POST /v1/messages`.
pub async fn messages(State(st): State<Arc<AppState>>, JsonBody(req): JsonBody<Value>) -> Response {
    let (body, cache) = match to_openai(&req) {
        Ok(x) => x,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, &e),
    };
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let model = req
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(&st.cfg.model_name)
        .to_owned();
    let chat: ChatRequest = match serde_json::from_value(body) {
        Ok(c) => c,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, &e.to_string()),
    };
    let res = match crate::chat_completions(State(st), JsonBody(chat)).await {
        Ok(r) => r,
        Err(e) => return inner_error(e.into_response()).await,
    };
    if res.status() != StatusCode::OK {
        return inner_error(res).await;
    }
    if !stream {
        let bytes = match res.into_body().collect().await {
            Ok(b) => b.to_bytes(),
            Err(e) => return error_response(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
        };
        return match serde_json::from_slice::<Value>(&bytes) {
            Ok(v) => axum::Json(to_message(&v, &model, cache)).into_response(),
            Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
        };
    }
    let (tx, rx) = unbounded_channel::<Result<SseEvent, Infallible>>();
    let mut body = res.into_body();
    tokio::spawn(async move {
        let mut s = Stream {
            tx: tx.clone(),
            index: 0,
            open: None,
            lead: String::new(),
            stop: "end_turn",
            usage: usage(&Value::Null, cache),
            cache,
        };
        let start = json!({"type": "message_start", "message": {
            "id": new_id("msg_"), "type": "message", "role": "assistant", "model": model,
            "content": [], "stop_reason": null, "stop_sequence": null, "usage": s.usage}});
        if !s.send("message_start", start) || !s.send("ping", json!({"type": "ping"})) {
            return;
        }
        let mut buf: Vec<u8> = Vec::new();
        let mut ping = tokio::time::interval(PING_EVERY);
        ping.tick().await;
        loop {
            tokio::select! {
                // The client left: dropping `body` cancels the request in the scheduler.
                () = tx.closed() => return,
                _ = ping.tick() => {
                    if !s.send("ping", json!({"type": "ping"})) {
                        return;
                    }
                }
                frame = body.frame() => {
                    let Some(Ok(frame)) = frame else { break };
                    let Ok(data) = frame.into_data() else { continue };
                    ping.reset();
                    buf.extend_from_slice(&data);
                    while let Some(i) = buf.windows(2).position(|w| w == b"\n\n") {
                        let raw: Vec<u8> = buf.drain(..i + 2).collect();
                        let text = String::from_utf8_lossy(&raw);
                        for line in text.lines() {
                            let Some(d) = line.strip_prefix("data: ") else { continue };
                            if d == "[DONE]" {
                                continue;
                            }
                            let Ok(c) = serde_json::from_str::<Value>(d) else { continue };
                            if !s.chunk(&c) {
                                return;
                            }
                        }
                    }
                }
            }
        }
        s.finish();
    });
    Sse::new(UnboundedReceiverStream::new(rx)).into_response()
}

/// `POST /v1/messages/count_tokens`: the prompt tokens of the request, with its tools, as the
/// chat template renders them. Images count as the one placeholder the template writes for them
/// (their real size depends on the picture and is not computed here).
pub async fn count_tokens(
    State(st): State<Arc<AppState>>,
    JsonBody(req): JsonBody<Value>,
) -> Response {
    let (body, _) = match to_openai(&req) {
        Ok(x) => x,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, &e),
    };
    let Some(ct) = &st.chat else {
        return error_response(StatusCode::BAD_REQUEST, "the model has no chat template");
    };
    let mut msgs: Vec<Value> = body["messages"].as_array().cloned().unwrap_or_default();
    if let Err(e) = vision::extract_images(&mut msgs) {
        return error_response(StatusCode::BAD_REQUEST, &e);
    }
    toolcalls::normalize_tool_arguments(&mut msgs);
    messages::normalize(&mut msgs, ct.source());
    let mut vars = json!({"messages": msgs, "add_generation_prompt": true});
    if let Some(t) = body.get("tools") {
        vars["tools"] = t.clone();
    }
    for (k, v) in &st.chat_defaults.kwargs {
        vars[k] = v.clone();
    }
    if let Some(b) = body.get("enable_thinking") {
        vars["enable_thinking"] = b.clone();
    }
    match ct.render(&vars) {
        Ok(text) => {
            let n = st.tokenizer.encode(&text, true, true).len();
            axum::Json(json!({"input_tokens": n})).into_response()
        }
        Err(e) => error_response(StatusCode::BAD_REQUEST, &format!("chat template: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_separates_cache_read_from_what_was_evaluated() {
        let t = json!({"cache_n": 900, "prompt_n": 100, "predicted_n": 7});
        assert_eq!(
            usage(&t, false),
            json!({"input_tokens": 100, "cache_creation_input_tokens": 0,
                   "cache_read_input_tokens": 900, "output_tokens": 7})
        );
        assert_eq!(
            usage(&t, true),
            json!({"input_tokens": 0, "cache_creation_input_tokens": 100,
                   "cache_read_input_tokens": 900, "output_tokens": 7})
        );
        assert_eq!(usage(&Value::Null, false)["output_tokens"], 0);
    }

    #[test]
    fn the_request_maps_field_by_field() {
        let (b, cache) = to_openai(&json!({
            "model": "m", "max_tokens": 9, "temperature": 0.3, "top_k": 5,
            "stop_sequences": ["END"], "thinking": {"type": "disabled"},
            "system": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
            "tools": [{"name": "t", "input_schema": {"type": "object"}},
                      {"type": "web_search_20250305", "name": "web_search"}],
            "tool_choice": {"type": "tool", "name": "t", "disable_parallel_tool_use": true},
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
                    {"type": "tool_result", "tool_use_id": "u1", "content": "ok"}]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "hm", "signature": "s"},
                    {"type": "text", "text": "x"},
                    {"type": "tool_use", "id": "u2", "name": "t", "input": {"k": 1}}]},
            ],
        }))
        .unwrap();
        assert!(!cache);
        assert_eq!(b["max_tokens"], 9);
        assert_eq!(b["top_k"], 5);
        assert_eq!(b["stop"], json!(["END"]));
        assert_eq!(b["enable_thinking"], false);
        assert_eq!(
            b["tools"].as_array().unwrap().len(),
            1,
            "a tool without a schema is ignored"
        );
        assert_eq!(
            b["tool_choice"],
            json!({"type": "function", "function": {"name": "t"}})
        );
        assert_eq!(b["parallel_tool_calls"], false);
        let m = b["messages"].as_array().unwrap();
        assert_eq!(m[0], json!({"role": "system", "content": "a\nb"}));
        // tool results first, then the rest of the user turn
        assert_eq!(
            m[1],
            json!({"role": "tool", "tool_call_id": "u1", "content": "ok"})
        );
        assert_eq!(m[2]["role"], "user");
        assert_eq!(
            m[2]["content"][1]["image_url"]["url"],
            "data:image/png;base64,AAAA"
        );
        assert_eq!(m[3]["reasoning_content"], "hm");
        assert_eq!(m[3]["tool_calls"][0]["function"]["arguments"], r#"{"k":1}"#);
    }

    #[test]
    fn thinking_enabled_carries_the_budget_and_cache_control_is_found_anywhere() {
        let (b, cache) = to_openai(&json!({
            "thinking": {"type": "enabled", "budget_tokens": 1500},
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "x", "cache_control": {"type": "ephemeral"}}]}],
        }))
        .unwrap();
        assert!(cache);
        assert_eq!(b["enable_thinking"], true);
        assert_eq!(b["reasoning_budget"], 1500);
    }

    #[test]
    fn whitespace_before_the_text_and_empty_text_blocks_are_dropped() {
        let v = json!({"choices": [{"finish_reason": "stop",
            "message": {"content": "\n\n", "reasoning_content": ""}}],
            "timings": {"cache_n": 0, "prompt_n": 3, "predicted_n": 1}});
        let m = to_message(&v, "m", false);
        assert_eq!(m["content"], json!([]));
        assert_eq!(m["stop_reason"], "end_turn");
    }
}

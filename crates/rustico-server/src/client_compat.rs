//! What the agentic clients send and expect, end to end through the HTTP layer.
//!
//! The model is a script (`Script`): it answers with the text a test gives it, byte by byte, so
//! the chat template (the real Qwen4 one from `tests/golden`), the request normalisation, the
//! tool-call parser, the reasoning splitter, the `tool_choice` grammar and the SSE framing all run
//! for real. The request bodies follow what OpenCode (AI SDK, streaming with usage), Goose
//! (multi-turn tool history), DeepSeek Harness (`dsh`: reasoning history, forced calls) and
//! OpenWebUI (browser CORS, content parts, side requests) send. They are shaped from those
//! clients' documented behaviour, not captured from a live run: the live check stays open in
//! MILESTONES (M17).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use axum::http::StatusCode;
use rustico_engine::scheduler::Forward;
use rustico_tokenizer::ChatTemplate;
use serde_json::{Value, json};

use crate::tests::{EOG, call, with_server_model};
use crate::toolcalls::ToolDialect;

#[derive(Debug, thiserror::Error)]
#[error("never")]
struct Never;

/// Per-request state: the tokens seen, how many tokens this request has produced, its script.
#[derive(Clone, Default)]
struct Seq {
    toks: Vec<u32>,
    gen_n: usize,
    script: Vec<u8>,
}

/// Answers each request with the next text of the list, then the end-of-generation token.
struct Script {
    texts: Arc<Mutex<VecDeque<String>>>,
    n_ctx: usize,
}

impl Script {
    fn new(texts: &[&str], n_ctx: usize) -> Self {
        Self {
            texts: Arc::new(Mutex::new(texts.iter().map(|t| t.to_string()).collect())),
            n_ctx,
        }
    }
}

impl Forward for Script {
    type State = Seq;
    type Checkpoint = Seq;
    type Error = Never;
    fn n_vocab(&self) -> usize {
        257
    }
    fn max_batch(&self) -> usize {
        self.n_ctx
    }
    fn new_state(&mut self) -> Result<Seq, Never> {
        Ok(Seq::default())
    }
    fn forward(
        &mut self,
        st: &mut Seq,
        tokens: &[u32],
        logits: Option<&mut [f32]>,
    ) -> Result<(), Never> {
        st.toks.extend_from_slice(tokens);
        let Some(out) = logits else { return Ok(()) };
        // A pass over several tokens ends a prompt: a new answer starts. One token is a decode step.
        if tokens.len() > 1 || st.gen_n == 0 && st.script.is_empty() {
            st.gen_n = 0;
            let next = self.texts.lock().unwrap().pop_front();
            st.script = next.unwrap_or_default().into_bytes();
        } else {
            st.gen_n += 1;
        }
        out.fill(0.0);
        let t = st.script.get(st.gen_n).map_or(EOG, |&b| u32::from(b));
        out[t as usize] = 100.0; // sharp enough for any sampling temperature
        Ok(())
    }
    fn embed_dim(&self) -> usize {
        2
    }
    fn forward_embed(&mut self, _: &mut Seq, _: &[u32], out: &mut [f32]) -> Result<(), Never> {
        out.fill(0.0);
        Ok(())
    }
    fn checkpoint(&mut self, st: &Seq) -> Result<Seq, Never> {
        Ok(st.clone())
    }
    fn rewind(&mut self, st: &mut Seq, cp: &Seq) -> Result<(), Never> {
        st.clone_from(cp);
        Ok(())
    }
}

const QWEN4: &str = include_str!("../../../tests/golden/chat-template/qwen4.jinja");
const CTX: usize = 8192;

fn qwen4() -> ChatTemplate {
    ChatTemplate::new(QWEN4, "", "").unwrap()
}

/// Runs `f` against a server whose model plays `texts`, one per request.
fn serve<R>(
    texts: &[&str],
    chat: ChatTemplate,
    defaults: crate::reasoning::ChatDefaults,
    cors: &[&str],
    f: impl AsyncFnOnce(axum::Router) -> R,
) -> R {
    with_server_model(
        Script::new(texts, CTX),
        CTX,
        None,
        None,
        Some(chat),
        defaults,
        cors,
        f,
    )
}

fn sse(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).unwrap_or_else(|e| panic!("bad chunk {d}: {e}")))
        .collect()
}

/// What a client rebuilds from the stream.
#[derive(Debug, Default)]
struct Rebuilt {
    content: String,
    reasoning: String,
    /// (id, name, arguments) per tool-call index.
    calls: Vec<(String, String, String)>,
    finish: Vec<String>,
    usage: Option<Value>,
    done: bool,
}

fn rebuild(body: &str) -> Rebuilt {
    let mut r = Rebuilt {
        done: body.contains("data: [DONE]"),
        ..Default::default()
    };
    for c in sse(body) {
        if let Some(u) = c.get("usage").filter(|u| !u.is_null()) {
            assert_eq!(c["choices"], json!([]), "usage rides on its own chunk");
            r.usage = Some(u.clone());
        }
        for ch in c["choices"].as_array().into_iter().flatten() {
            if let Some(f) = ch["finish_reason"].as_str() {
                r.finish.push(f.to_owned());
            }
            let d = &ch["delta"];
            r.content.push_str(d["content"].as_str().unwrap_or(""));
            r.reasoning
                .push_str(d["reasoning_content"].as_str().unwrap_or(""));
            for t in d["tool_calls"].as_array().into_iter().flatten() {
                let i = t["index"].as_u64().unwrap() as usize;
                while r.calls.len() <= i {
                    r.calls.push(Default::default());
                }
                if let Some(id) = t["id"].as_str() {
                    r.calls[i].0 = id.to_owned();
                }
                if let Some(n) = t["function"]["name"].as_str() {
                    r.calls[i].1.push_str(n);
                }
                if let Some(a) = t["function"]["arguments"].as_str() {
                    r.calls[i].2.push_str(a);
                }
            }
        }
    }
    r
}

fn tool(name: &str, props: Value, required: &[&str]) -> Value {
    json!({"type": "function", "function": {
        "name": name, "description": format!("the {name} tool"),
        "parameters": {"type": "object", "properties": props, "required": required}}})
}

const THINK: &str = "Need to look.\n</think>\n\n";

fn native_call(name: &str, params: &[(&str, &str)]) -> String {
    let mut s = format!("<tool_call>\n<function={name}>\n");
    for (k, v) in params {
        s.push_str(&format!("<parameter={k}>\n{v}\n</parameter>\n"));
    }
    s.push_str("</function>\n</tool_call>");
    s
}

#[test]
fn opencode_streams_parallel_tool_calls_with_usage() {
    let script = format!(
        "{THINK}I'll read both.\n{}\n{}",
        native_call("read", &[("path", "src/main.rs")]),
        native_call("bash", &[("command", "ls -la")]),
    );
    serve(&[&script], qwen4(), Default::default(), &[], async |app| {
        let (st, body) = call(
            &app,
            "POST",
            "/v1/chat/completions",
            json!({
                "model": "toy", "stream": true, "stream_options": {"include_usage": true},
                "temperature": 0, "max_completion_tokens": 512, "tool_choice": "auto",
                "messages": [
                    {"role": "system", "content": "You are a coding agent."},
                    {"role": "user", "content": "Show me main.rs and the directory."}],
                "tools": [
                    tool("read", json!({"path": {"type": "string"}}), &["path"]),
                    tool("bash", json!({"command": {"type": "string"}}), &["command"])],
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{body}");
        let r = rebuild(&body);
        assert!(r.done, "the stream ends with [DONE]");
        assert_eq!(r.reasoning.trim(), "Need to look.");
        assert_eq!(r.content.trim(), "I'll read both.");
        assert!(!r.content.contains("tool_call"), "{:?}", r.content);
        assert_eq!(r.calls.len(), 2, "{r:?}");
        assert_eq!(r.calls[0].1, "read");
        assert_eq!(r.calls[1].1, "bash");
        assert_eq!(
            serde_json::from_str::<Value>(&r.calls[0].2).unwrap(),
            json!({"path": "src/main.rs"})
        );
        assert_eq!(
            serde_json::from_str::<Value>(&r.calls[1].2).unwrap(),
            json!({"command": "ls -la"})
        );
        assert!(r.calls[0].0.starts_with("call_") && r.calls[0].0 != r.calls[1].0);
        assert_eq!(r.finish, ["tool_calls"], "one finish chunk, and not `stop`");
        let u = r.usage.expect("usage chunk");
        assert!(
            u["prompt_tokens"].as_u64().unwrap() > 100,
            "tools are in the prompt: {u}"
        );
        assert!(u["completion_tokens"].as_u64().unwrap() > 20);
    });
}

#[test]
fn goose_continues_a_conversation_with_tool_history() {
    let script = format!("{THINK}There are two files: a.txt and b.txt.");
    serve(&[&script], qwen4(), Default::default(), &[], async |app| {
        let (st, body) = call(
            &app,
            "POST",
            "/v1/chat/completions",
            json!({
                "model": "toy", "temperature": 0, "stream": false,
                "messages": [
                    {"role": "system", "content": "You are Goose."},
                    {"role": "user", "content": "What is in this folder?"},
                    {"role": "assistant", "content": "", "tool_calls": [{
                        "id": "call_abc", "type": "function",
                        "function": {"name": "shell", "arguments": "{\"command\": \"ls\"}"}}]},
                    {"role": "tool", "tool_call_id": "call_abc", "content": "a.txt\nb.txt"}],
                "tools": [tool("shell", json!({"command": {"type": "string"}}), &["command"])],
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        let m = &v["choices"][0];
        assert_eq!(m["finish_reason"], "stop");
        assert_eq!(
            m["message"]["content"].as_str().unwrap().trim(),
            "There are two files: a.txt and b.txt."
        );
        assert_eq!(m["message"]["reasoning_content"], "Need to look.");
        assert!(m["message"].get("tool_calls").is_none());
        assert!(v["usage"]["total_tokens"].as_u64().unwrap() > 0);
    });
}

#[test]
fn dsh_forced_call_after_reasoning_history_obeys_the_schema() {
    // Under `tool_choice: required` the grammar applies from the first token, so the script
    // writes what the grammar allows: the arguments as one JSON object.
    let script =
        "<tool_call>\n<function=get_weather>\n{\"city\": \"Rome\"}\n</function>\n</tool_call>";
    serve(&[script], qwen4(), Default::default(), &[], async |app| {
        let (st, body) = call(
            &app,
            "POST",
            "/v1/chat/completions",
            json!({
                "model": "toy", "temperature": 0, "stream": false,
                "tool_choice": "required", "parallel_tool_calls": false,
                "messages": [
                    {"role": "developer", "content": "You are dsh."},
                    {"role": "user", "content": "Weather in Paris, then in Rome?"},
                    {"role": "assistant", "content": null,
                     "reasoning_content": "First Paris, then Rome.",
                     "tool_calls": [{"id": "call_p", "type": "function",
                        "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
                    {"role": "tool", "tool_call_id": "call_p",
                     "content": [{"type": "text", "text": "Paris: 18C"}]}],
                "tools": [tool("get_weather", json!({"city": {"type": "string"}}), &["city"])],
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        let m = &v["choices"][0];
        assert_eq!(m["finish_reason"], "tool_calls");
        let c = &m["message"]["tool_calls"][0];
        assert_eq!(c["function"]["name"], "get_weather");
        assert_eq!(
            serde_json::from_str::<Value>(c["function"]["arguments"].as_str().unwrap()).unwrap(),
            json!({"city": "Rome"})
        );
        assert_eq!(m["message"]["tool_calls"].as_array().unwrap().len(), 1);
        // What the model saw: the developer message as system, the earlier reasoning and the
        // flattened tool result.
        let (_, list) = call(&app, "GET", "/api/requests", json!(null)).await;
        let list: Value = serde_json::from_str(&list).unwrap();
        let id = list["captured"][0]["id"].clone();
        let (_, d) = call(&app, "GET", &format!("/api/requests/{id}"), json!(null)).await;
        let d: Value = serde_json::from_str(&d).unwrap();
        let prompt = d["prompt"].as_str().unwrap();
        assert!(prompt.contains("system\nYou are dsh."), "{prompt}");
        assert!(prompt.contains("First Paris, then Rome."), "{prompt}");
        assert!(prompt.contains("Paris: 18C"), "{prompt}");
    });
}

#[test]
fn a_forced_call_that_names_a_missing_tool_is_a_400_with_a_message() {
    serve(&[], qwen4(), Default::default(), &[], async |app| {
        let (st, body) = call(
            &app,
            "POST",
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hi"}],
                   "tools": [tool("a", json!({}), &[])],
                   "tool_choice": {"type": "function", "function": {"name": "b"}}}),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert!(v["error"]["message"].as_str().unwrap().contains("`b`"));
    });
}

#[test]
fn tool_choice_none_keeps_call_looking_text_as_content() {
    let script = format!("{THINK}{}", native_call("read", &[("path", "x")]));
    serve(&[&script], qwen4(), Default::default(), &[], async |app| {
        let (st, body) = call(
            &app,
            "POST",
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hi"}], "temperature": 0,
                   "tools": [tool("read", json!({"path": {"type": "string"}}), &["path"])],
                   "tool_choice": "none"}),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        let m = &v["choices"][0];
        assert_eq!(m["finish_reason"], "stop");
        assert!(m["message"].get("tool_calls").is_none());
        assert!(
            m["message"]["content"]
                .as_str()
                .unwrap()
                .contains("<function=read>")
        );
    });
}

#[test]
fn hermes_models_get_their_own_syntax_parsed_and_forced() {
    let tpl = ChatTemplate::new(
        "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}<tool_call> assistant:",
        "",
        "",
    )
    .unwrap();
    let free =
        "I will call it.\n<tool_call>\n{\"name\": \"f\", \"arguments\": {\"x\": 1}}\n</tool_call>";
    let forced = "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"x\": 2}}\n</tool_call>";
    let defaults = crate::reasoning::ChatDefaults {
        // what `--tool-parser auto` resolves to for this template
        tool_dialect: ToolDialect::detect(tpl.source(), "qwen3moe"),
        ..Default::default()
    };
    assert_eq!(defaults.tool_dialect, ToolDialect::HermesJson);
    serve(&[free, forced], tpl, defaults, &[], async |app| {
        let tools = json!([tool("f", json!({"x": {"type": "integer"}}), &["x"])]);
        let ask = |extra: Value| {
            let mut b = json!({"messages": [{"role": "user", "content": "go"}],
                               "temperature": 0, "tools": tools});
            for (k, v) in extra.as_object().unwrap() {
                b[k] = v.clone();
            }
            b
        };
        let (st, body) = call(&app, "POST", "/v1/chat/completions", ask(json!({}))).await;
        assert_eq!(st, StatusCode::OK, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        let m = &v["choices"][0];
        assert_eq!(m["finish_reason"], "tool_calls");
        assert_eq!(
            m["message"]["content"].as_str().unwrap().trim(),
            "I will call it."
        );
        assert_eq!(m["message"]["tool_calls"][0]["function"]["name"], "f");
        assert_eq!(
            m["message"]["tool_calls"][0]["function"]["arguments"],
            r#"{"x":1}"#
        );
        // Forced: the grammar is Hermes', and what it allows is read back.
        let (st, body) = call(
            &app,
            "POST",
            "/v1/chat/completions",
            ask(json!({"tool_choice": {"type": "function", "function": {"name": "f"}}})),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        let c = &v["choices"][0]["message"]["tool_calls"][0];
        assert_eq!(c["function"]["arguments"], r#"{"x":2}"#);
    });
}

#[test]
fn openwebui_lists_models_from_the_browser_and_sends_content_parts() {
    let answer = format!("{THINK}Rome.");
    let title = format!("{THINK}Capital of Italy");
    serve(
        &[&answer, &title],
        qwen4(),
        Default::default(),
        &["http://localhost:3000"],
        async |app| {
            // The browser first asks what it may do, then lists the models.
            let pre = axum::http::Request::builder()
                .method("OPTIONS")
                .uri("/v1/models")
                .header("origin", "http://localhost:3000")
                .header("access-control-request-method", "GET")
                .header("access-control-request-headers", "authorization")
                .body(axum::body::Body::empty())
                .unwrap();
            let res = tower::ServiceExt::oneshot(app.clone(), pre).await.unwrap();
            assert_eq!(res.status(), StatusCode::NO_CONTENT);
            assert_eq!(
                res.headers()["access-control-allow-origin"],
                "http://localhost:3000"
            );
            let (st, body) = call(&app, "GET", "/v1/models", json!(null)).await;
            assert_eq!(st, StatusCode::OK);
            let v: Value = serde_json::from_str(&body).unwrap();
            let m = &v["data"][0];
            assert_eq!(m["id"], "toy");
            assert_eq!(m["context_length"], CTX);
            assert_eq!(m["capabilities"]["reasoning"], true);
            assert_eq!(m["status"], "loaded");

            // The chat, streamed, with content given as parts.
            let (st, body) = call(
                &app,
                "POST",
                "/v1/chat/completions",
                json!({"model": "toy", "stream": true, "stream_options": {"include_usage": true},
                       "messages": [{"role": "user", "content": [
                           {"type": "text", "text": "Capital of Italy?"}]}]}),
            )
            .await;
            assert_eq!(st, StatusCode::OK, "{body}");
            let r = rebuild(&body);
            assert_eq!(r.content.trim(), "Rome.", "{body}");
            assert_eq!(r.reasoning.trim(), "Need to look.");
            assert_eq!(r.finish, ["stop"]);
            assert!(r.usage.is_some() && r.done);

            // The side request for the title: short, answered on its own.
            let (st, body) = call(
                &app,
                "POST",
                "/v1/chat/completions",
                json!({"model": "toy", "stream": false, "max_tokens": 50, "temperature": 0.1,
                       "messages": [{"role": "user", "content": [{"type": "text", "text":
                           "### Task: generate a 3-5 word title for this chat."}]}]}),
            )
            .await;
            assert_eq!(st, StatusCode::OK, "{body}");
            let v: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(
                v["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap()
                    .trim(),
                "Capital of Italy"
            );
        },
    );
}

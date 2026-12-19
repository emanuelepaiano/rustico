//! `POST /v1/embeddings` and `POST /v1/rerank` (also `/rerank`), made with the chat model itself.
//!
//! * **Embeddings**: the text goes through the model, followed by an end-of-text token, and the
//!   embedding is the final hidden state of that last token (what the output matrix reads),
//!   L2-normalized. That is llama.cpp's `--pooling last` on a decoder; a generative model is not
//!   trained for it, so expect usable but not state-of-the-art vectors.
//! * **Rerank**: pointwise judging. For each document the model is asked, in a chat turn with the
//!   thinking closed, whether it answers the query, and the score is
//!   `P(yes) / (P(yes) + P(no))` of the first token.

use std::sync::Arc;
use std::time::Duration;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use rustico_engine::SamplerParams;
use rustico_engine::scheduler::{Event, Request, SubmitError};
use serde_json::{Value, json};

use crate::{ApiError, AppState, JsonBody};

/// Most inputs of one embeddings request, and most documents of one rerank request.
const MAX_ITEMS: usize = 128;
const MODEL_LOAD_WAIT: Duration = Duration::from_secs(300);

fn base64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut o = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n = (c[0] as u32) << 16
            | (*c.get(1).unwrap_or(&0) as u32) << 8
            | *c.get(2).unwrap_or(&0) as u32;
        o.push(T[(n >> 18) as usize & 63] as char);
        o.push(T[(n >> 12) as usize & 63] as char);
        o.push(if c.len() > 1 {
            T[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        o.push(if c.len() > 2 {
            T[n as usize & 63] as char
        } else {
            '='
        });
    }
    o
}

/// The inputs as token lists: a string, a list of strings, a list of token ids or a list of those.
fn inputs(st: &AppState, v: &Value) -> Result<Vec<Vec<u32>>, String> {
    let eos = st.eog.first().copied();
    let text = |s: &str| {
        let mut t = st.tokenizer.encode(s, true, true);
        t.extend(eos);
        t
    };
    let ids = |a: &[Value]| -> Result<Vec<u32>, String> {
        a.iter()
            .map(|x| {
                x.as_u64()
                    .map(|n| n as u32)
                    .ok_or_else(|| "token ids are integers".to_string())
            })
            .collect()
    };
    let empty_text = match v {
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.iter().any(|x| x.as_str().is_some_and(str::is_empty)),
        _ => false,
    };
    if empty_text {
        return Err(format!("input: 1 to {MAX_ITEMS} non-empty items"));
    }
    let out = match v {
        Value::String(s) => vec![text(s)],
        Value::Array(a) if a.iter().all(Value::is_string) => {
            a.iter().map(|s| text(s.as_str().unwrap_or(""))).collect()
        }
        Value::Array(a) if a.iter().all(Value::is_number) => vec![ids(a)?],
        Value::Array(a) if a.iter().all(Value::is_array) => a
            .iter()
            .map(|x| ids(x.as_array().map_or(&[][..], Vec::as_slice)))
            .collect::<Result<_, _>>()?,
        _ => {
            return Err("input: a string, a list of strings, token ids, or a list of those".into());
        }
    };
    if out.is_empty() || out.len() > MAX_ITEMS || out.iter().any(Vec::is_empty) {
        return Err(format!("input: 1 to {MAX_ITEMS} non-empty items"));
    }
    Ok(out)
}

async fn loaded(st: &Arc<AppState>) -> Result<(), ApiError> {
    let ctl = st.model.clone();
    tokio::task::spawn_blocking(move || ctl.ensure_loaded(MODEL_LOAD_WAIT))
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| ApiError(StatusCode::SERVICE_UNAVAILABLE, e))
}

pub(crate) async fn embeddings(
    State(st): State<Arc<AppState>>,
    JsonBody(r): JsonBody<Value>,
) -> Result<Response, ApiError> {
    let toks = inputs(&st, r.get("input").unwrap_or(&Value::Null)).map_err(ApiError::bad)?;
    let normalize = r.get("normalize").and_then(Value::as_bool).unwrap_or(true);
    let dims = r
        .get("dimensions")
        .and_then(Value::as_u64)
        .map(|d| d as usize);
    let b64 = match r.get("encoding_format").and_then(Value::as_str) {
        None | Some("float") => false,
        Some("base64") => true,
        Some(f) => {
            return Err(ApiError::bad(format!(
                "encoding_format {f:?}: float or base64"
            )));
        }
    };
    let used: usize = toks.iter().map(Vec::len).sum();
    loaded(&st).await?;
    let client = st.client.clone();
    let vecs = tokio::task::spawn_blocking(move || {
        toks.into_iter()
            .map(|t| client.embed(t))
            .collect::<Result<Vec<_>, _>>()
    })
    .await
    .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| ApiError(StatusCode::BAD_REQUEST, e))?;
    let data: Vec<Value> = vecs
        .into_iter()
        .enumerate()
        .map(|(i, mut v)| {
            if let Some(d) = dims.filter(|&d| d > 0 && d < v.len()) {
                v.truncate(d);
            }
            if normalize {
                let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                if n > 0.0 {
                    v.iter_mut().for_each(|x| *x /= n);
                }
            }
            let e: Value = if b64 {
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                base64(&bytes).into()
            } else {
                json!(v)
            };
            json!({"object": "embedding", "index": i, "embedding": e})
        })
        .collect();
    Ok(Json(json!({
        "object": "list",
        "data": data,
        "model": st.cfg.model_name,
        "usage": {"prompt_tokens": used, "total_tokens": used},
    }))
    .into_response())
}

const JUDGE: &str = "Judge whether the Document meets the requirements based on the Query and the \
Instruct provided. Note that the answer can only be \"yes\" or \"no\".";
const INSTRUCT: &str = "Given a search query, judge whether the passage is relevant to it";

pub(crate) async fn rerank(
    State(st): State<Arc<AppState>>,
    JsonBody(r): JsonBody<Value>,
) -> Result<Response, ApiError> {
    let query = r
        .get("query")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::bad("query: a string"))?
        .to_string();
    let docs: Vec<String> = r
        .get("documents")
        .and_then(Value::as_array)
        .ok_or_else(|| ApiError::bad("documents: a list"))?
        .iter()
        .map(|d| match d {
            Value::String(s) => Ok(s.clone()),
            Value::Object(o) => o
                .get("text")
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or("a document object has a `text`"),
            _ => Err("documents: strings or {\"text\": …}"),
        })
        .collect::<Result<_, _>>()
        .map_err(ApiError::bad)?;
    if docs.is_empty() || docs.len() > MAX_ITEMS {
        return Err(ApiError::bad(format!("documents: 1 to {MAX_ITEMS}")));
    }
    let top_n = r
        .get("top_n")
        .and_then(Value::as_u64)
        .map_or(docs.len(), |n| n as usize)
        .min(docs.len());
    let with_docs = r
        .get("return_documents")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let instruct = r
        .get("instruction")
        .and_then(Value::as_str)
        .unwrap_or(INSTRUCT);
    let Some(ct) = &st.chat else {
        return Err(ApiError::bad("the model has no chat template"));
    };
    // single-token spellings of the two answers
    let ids = |words: &[&str]| -> Vec<u32> {
        words
            .iter()
            .filter_map(|w| {
                let t = st.tokenizer.encode(w, false, false);
                (t.len() == 1).then(|| t[0])
            })
            .collect()
    };
    let (yes, no) = (ids(&["yes", "Yes", "YES"]), ids(&["no", "No", "NO"]));
    if yes.is_empty() || no.is_empty() {
        return Err(ApiError::bad("this tokenizer has no single-token yes / no"));
    }
    let mut prompts = Vec::new();
    for d in &docs {
        let vars = json!({
            "messages": [
                {"role": "system", "content": JUDGE},
                {"role": "user", "content": format!("<Instruct>: {instruct}\n<Query>: {query}\n<Document>: {d}")},
            ],
            "add_generation_prompt": true,
            "enable_thinking": false,
        });
        let text = ct
            .render(&vars)
            .map_err(|e| ApiError::bad(format!("chat template: {e}")))?;
        let t = st.tokenizer.encode(&text, true, true);
        if t.len() > st.cfg.n_ctx {
            return Err(ApiError::bad("a document does not fit the context"));
        }
        prompts.push(t);
    }
    let used: usize = prompts.iter().map(Vec::len).sum();
    loaded(&st).await?;
    // all at once: the slots work in parallel and the prefix cache shares the common head
    let mut handles = Vec::new();
    for p in prompts {
        let req = Request {
            stop_tokens: st.eog.clone(),
            top_logprobs: 20,
            ..Request::new(p, 1, SamplerParams::greedy())
        };
        handles.push(st.client.submit(req).map_err(|e| match e {
            SubmitError::QueueFull(_) => ApiError(StatusCode::TOO_MANY_REQUESTS, e.to_string()),
            SubmitError::Stopped => ApiError(StatusCode::SERVICE_UNAVAILABLE, e.to_string()),
        })?);
    }
    let scores = tokio::task::spawn_blocking(move || {
        handles
            .into_iter()
            .map(|h| {
                let mut top: Vec<(u32, f32)> = Vec::new();
                for ev in h.events.iter() {
                    match ev {
                        Event::Logprobs { top: t, .. } => top = t,
                        Event::Done(_) => break,
                        Event::Error(e) => return Err(e),
                        _ => {}
                    }
                }
                let p = |set: &[u32]| -> f32 {
                    top.iter()
                        .filter(|(i, _)| set.contains(i))
                        .map(|&(_, l)| l.exp())
                        .sum()
                };
                let (py, pn) = (p(&yes), p(&no));
                Ok(if py + pn > 0.0 { py / (py + pn) } else { 0.0 })
            })
            .collect::<Result<Vec<f32>, String>>()
    })
    .await
    .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    let mut order: Vec<usize> = (0..docs.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let results: Vec<Value> = order
        .into_iter()
        .take(top_n)
        .map(|i| {
            let mut o = json!({"index": i, "relevance_score": scores[i]});
            if with_docs {
                o["document"] = json!({"text": docs[i]});
            }
            o
        })
        .collect();
    Ok(Json(json!({
        "object": "list",
        "model": st.cfg.model_name,
        "results": results,
        "usage": {"prompt_tokens": used, "total_tokens": used},
    }))
    .into_response())
}

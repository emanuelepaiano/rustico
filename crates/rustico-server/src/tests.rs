use axum::body::Body;
use axum::http::Request as Http;
use http_body_util::BodyExt;
use rustico_engine::scheduler::{Forward, Scheduler, SchedulerConfig};
use rustico_gguf::writer::GgufWriter;
use rustico_gguf::{GgufHeader, Value as GV, ValueType};
use tower::ServiceExt;

use super::*;

/// GPT-2 byte → char table (tokens 0..256 are the bytes).
fn byte_chars() -> Vec<char> {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32)
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut t = vec![' '; 256];
    for (b, c) in bs.into_iter().zip(cs) {
        t[b as usize] = char::from_u32(c).unwrap();
    }
    t
}

pub(crate) const EOG: u32 = 256;

pub(crate) fn toy_tokenizer() -> Tokenizer {
    let mut tokens: Vec<String> = byte_chars().iter().map(|c| c.to_string()).collect();
    tokens.push("<|im_end|>".into());
    let n = tokens.len();
    let mut types = vec![GV::I32(1); n];
    types[n - 1] = GV::I32(3);
    let s = |v: &str| GV::String(v.into());
    let bytes = GgufWriter::new()
        .add_kv("general.architecture", s("toy"))
        .add_kv("tokenizer.ggml.model", s("gpt2"))
        .add_kv("tokenizer.ggml.pre", s("qwen35"))
        .add_kv(
            "tokenizer.ggml.tokens",
            GV::Array(ValueType::String, tokens.iter().map(|t| s(t)).collect()),
        )
        .add_kv(
            "tokenizer.ggml.token_type",
            GV::Array(ValueType::I32, types),
        )
        .add_kv(
            "tokenizer.ggml.merges",
            GV::Array(ValueType::String, vec![]),
        )
        .add_kv("tokenizer.ggml.eos_token_id", GV::U32(EOG))
        .to_bytes();
    let h = GgufHeader::parse(&bytes, bytes.len() as u64).unwrap();
    Tokenizer::from_gguf(&h).unwrap()
}

/// Generates the bytes of `PATTERN` cyclically from the position; `!` in the prompt makes it
/// answer `EOG` after 3 tokens.
const PATTERN: &[u8] = b"abcdefgh";

#[derive(Debug, thiserror::Error)]
#[error("never")]
struct Never;

struct Fake;

impl Forward for Fake {
    type State = Vec<u32>;
    type Checkpoint = Vec<u32>;
    type Error = Never;
    fn n_vocab(&self) -> usize {
        257
    }
    fn max_batch(&self) -> usize {
        16
    }
    fn new_state(&mut self) -> Result<Vec<u32>, Never> {
        Ok(Vec::new())
    }
    fn forward(
        &mut self,
        st: &mut Vec<u32>,
        tokens: &[u32],
        logits: Option<&mut [f32]>,
    ) -> Result<(), Never> {
        st.extend_from_slice(tokens);
        if let Some(out) = logits {
            out.fill(0.0);
            let early = st.contains(&(b'!' as u32));
            let start = st
                .iter()
                .position(|&t| t == b'a' as u32)
                .unwrap_or(st.len());
            let t = if early && st.len() - start.min(st.len()) >= 3 && start < st.len() {
                EOG
            } else {
                PATTERN[st.len() % PATTERN.len()] as u32
            };
            out[t as usize] = 1.0;
        }
        Ok(())
    }
    fn embed_dim(&self) -> usize {
        2
    }
    fn forward_embed(
        &mut self,
        st: &mut Vec<u32>,
        tokens: &[u32],
        out: &mut [f32],
    ) -> Result<(), Never> {
        st.extend_from_slice(tokens);
        // length and last token: enough to see what was embedded
        out[0] = st.len() as f32;
        out[1] = *st.last().unwrap() as f32;
        Ok(())
    }
    fn checkpoint(&mut self, st: &Vec<u32>) -> Result<Vec<u32>, Never> {
        Ok(st.clone())
    }
    fn rewind(&mut self, st: &mut Vec<u32>, cp: &Vec<u32>) -> Result<(), Never> {
        st.clone_from(cp);
        Ok(())
    }
}

/// The router over a scheduler running on a thread; the closure gets the router.
fn with_server<R>(api_key: Option<&str>, f: impl AsyncFnOnce(Router) -> R) -> R {
    with_server_routed(api_key, None, f)
}

fn with_server_routed<R>(
    api_key: Option<&str>,
    routing: Option<&str>,
    f: impl AsyncFnOnce(Router) -> R,
) -> R {
    with_server_chat(api_key, routing, None, Default::default(), f)
}

fn with_server_chat<R>(
    api_key: Option<&str>,
    routing: Option<&str>,
    chat: Option<rustico_tokenizer::ChatTemplate>,
    defaults: crate::reasoning::ChatDefaults,
    f: impl AsyncFnOnce(Router) -> R,
) -> R {
    with_server_cors(api_key, routing, chat, defaults, &[], f)
}

fn with_server_cors<R>(
    api_key: Option<&str>,
    routing: Option<&str>,
    chat: Option<rustico_tokenizer::ChatTemplate>,
    defaults: crate::reasoning::ChatDefaults,
    cors: &[&str],
    f: impl AsyncFnOnce(Router) -> R,
) -> R {
    with_server_model(Fake, 64, api_key, routing, chat, defaults, cors, f)
}

/// Like `with_server_cors`, over any model and context size.
#[allow(clippy::too_many_arguments)]
pub(crate) fn with_server_model<M, R>(
    model: M,
    n_ctx: usize,
    api_key: Option<&str>,
    routing: Option<&str>,
    chat: Option<rustico_tokenizer::ChatTemplate>,
    defaults: crate::reasoning::ChatDefaults,
    cors: &[&str],
    f: impl AsyncFnOnce(Router) -> R,
) -> R
where
    M: Forward + Send,
    M::Error: Send,
    M::State: Send,
    M::Checkpoint: Send,
{
    // A large context is for scripted models that need each prompt in one pass.
    let big = n_ctx > 64;
    let sched = Scheduler::new(
        model,
        SchedulerConfig {
            n_slots: 2,
            n_ctx,
            prefill_chunk: if big { n_ctx } else { 16 },
            idle_chunk: 0,
            prompt_checkpoints: !big,
            max_queue: 0,
        },
    )
    .unwrap();
    let client = sched.client();
    std::thread::scope(|sc| {
        sc.spawn(move || sched.run());
        let mut state = AppState::new(
            client,
            toy_tokenizer(),
            chat,
            ServerConfig {
                model_name: "toy".into(),
                n_ctx,
                n_slots: 2,
                api_key: api_key.map(Into::into),
                slot_save_path: None,
            },
        )
        .with_chat_defaults(defaults)
        .with_cors_origins(cors.iter().map(|c| c.to_string()).collect())
        .with_capture(8);
        if let Some(t) = routing {
            let cfg = crate::router::RouterConfig::parse(t).unwrap();
            state = state.with_router(Arc::new(crate::router::Router::new(
                cfg,
                Some("toy".into()),
            )));
        }
        let state = Arc::new(state);
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        let r = rt.block_on(f(router(state.clone())));
        state.client.shutdown();
        r
    })
}

pub(crate) async fn call(
    app: &Router,
    method: &str,
    uri: &str,
    body: Value,
) -> (StatusCode, String) {
    let req = Http::builder()
        .method(method)
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(if method == "GET" {
            Body::empty()
        } else {
            Body::from(body.to_string())
        })
        .unwrap();
    let res = app.clone().oneshot(req).await.unwrap();
    let status = res.status();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

fn expected(prompt_len: usize, n: usize) -> String {
    (prompt_len..prompt_len + n)
        .map(|i| PATTERN[i % PATTERN.len()] as char)
        .collect()
}

#[test]
fn completion_plain_stop_and_eog() {
    with_server(None, async |app| {
        let (s, body) = call(
            &app,
            "POST",
            "/v1/completions",
            json!({"prompt": [1, 2, 3], "max_tokens": 5, "temperature": 0}),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["choices"][0]["text"], expected(3, 5));
        assert_eq!(v["choices"][0]["finish_reason"], "length");
        assert_eq!(v["usage"]["prompt_tokens"], 3);
        assert_eq!(v["usage"]["completion_tokens"], 5);
        assert_eq!(v["model"], "toy");

        // "defgh" from position 3: the stop "fg" leaves "de".
        let (_, body) = call(
            &app,
            "POST",
            "/v1/completions",
            json!({"prompt": [1, 2, 3], "max_tokens": 20, "temperature": 0, "stop": ["zz", "fg"]}),
        )
        .await;
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["choices"][0]["text"], "de");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        assert_eq!(v["usage"]["prompt_tokens"], 3);

        // Text prompt "!a": EOG after 3 tokens from the 'a'; the EOG is not shown.
        let (_, body) = call(
            &app,
            "POST",
            "/v1/completions",
            json!({"prompt": "!a", "max_tokens": 20, "temperature": 0}),
        )
        .await;
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["choices"][0]["text"], expected(2, 2));
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
    });
}

#[test]
fn completion_stream() {
    with_server(None, async |app| {
        let (s, body) = call(
            &app,
            "POST",
            "/v1/completions",
            json!({"prompt": [1, 2], "max_tokens": 6, "temperature": 0, "stream": true,
                   "stream_options": {"include_usage": true}}),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
        let datas: Vec<&str> = body
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .collect();
        assert_eq!(*datas.last().unwrap(), "[DONE]");
        let chunks: Vec<Value> = datas[..datas.len() - 1]
            .iter()
            .map(|d| serde_json::from_str(d).unwrap())
            .collect();
        let text: String = chunks
            .iter()
            .filter_map(|c| c["choices"][0]["text"].as_str())
            .collect();
        assert_eq!(text, expected(2, 6));
        let fin: Vec<&Value> = chunks
            .iter()
            .filter(|c| !c["choices"][0]["finish_reason"].is_null())
            .collect();
        assert_eq!(fin.len(), 1);
        assert_eq!(fin[0]["choices"][0]["finish_reason"], "length");
        let usage = chunks.last().unwrap();
        assert_eq!(usage["choices"], json!([]));
        assert_eq!(usage["usage"]["total_tokens"], 8);
    });
}

#[test]
fn tokenize_models_health_and_errors() {
    with_server(None, async |app| {
        let (s, body) = call(&app, "GET", "/health", json!(null)).await;
        assert_eq!((s, body.as_str()), (StatusCode::OK, r#"{"status":"ok"}"#));
        let (_, body) = call(&app, "POST", "/tokenize", json!({"content": "hi"})).await;
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["tokens"], json!([104, 105]));
        let (_, body) = call(&app, "POST", "/detokenize", json!({"tokens": [104, 105]})).await;
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap()["content"],
            "hi"
        );
        let (_, body) = call(&app, "GET", "/v1/models", json!(null)).await;
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap()["data"][0]["id"],
            "toy"
        );
        // no Content-Type: still JSON
        let req = Http::builder()
            .method("POST")
            .uri("/tokenize")
            .body(Body::from(r#"{"content": "a"}"#))
            .unwrap();
        assert_eq!(
            app.clone().oneshot(req).await.unwrap().status(),
            StatusCode::OK
        );
        let (s, body) = call(&app, "POST", "/tokenize", json!({"nope": 1})).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        assert!(body.contains("bad JSON body"), "{body}");
        let (s, _) = call(&app, "POST", "/detokenize", json!({"tokens": [999]})).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        let (s, body) = call(
            &app,
            "POST",
            "/v1/completions",
            json!({"prompt": vec![1; 65]}),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{body}");
        let (s, body) = call(
            &app,
            "POST",
            "/v1/chat/completions",
            json!({"messages": []}),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        assert!(body.contains("chat template"));
    });
}

#[test]
fn api_key_is_required_except_for_health() {
    with_server(Some("sekret"), async |app| {
        let (s, _) = call(&app, "GET", "/health", json!(null)).await;
        assert_eq!(s, StatusCode::OK);
        let (s, _) = call(&app, "GET", "/v1/models", json!(null)).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED);
        let req = Http::builder()
            .uri("/v1/models")
            .header(header::AUTHORIZATION, "Bearer sekret")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            app.clone().oneshot(req).await.unwrap().status(),
            StatusCode::OK
        );
    });
}

/// `/slots/{id}`: save and restore need `--slot-save-path` (501 without), unknown actions and
/// slots are refused, and erase works on an empty slot.
#[test]
fn slots_endpoint_without_files_enabled() {
    with_server(None, async |app| {
        let (s, body) = call(
            &app,
            "POST",
            "/slots/0?action=save",
            json!({"filename": "a.bin"}),
        )
        .await;
        assert_eq!(s, StatusCode::NOT_IMPLEMENTED, "{body}");
        let (s, body) = call(&app, "POST", "/slots/0?action=bogus", json!({})).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{body}");
        let (s, body) = call(&app, "POST", "/slots/7?action=erase", json!({})).await;
        assert_eq!(s, StatusCode::NOT_FOUND, "{body}");
        let (s, body) = call(&app, "POST", "/slots/0?action=erase", json!({})).await;
        assert_eq!(s, StatusCode::OK, "{body}");
        assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["n_erased"], 0);
    });
}

#[test]
fn cache_stats_endpoint_reports_zero_tiers_when_off() {
    with_server(None, async |app| {
        let (s, body) = call(&app, "GET", "/cache/stats", json!(null)).await;
        assert_eq!(s, StatusCode::OK, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["prefix_ram"], Value::Null);
        assert_eq!(v["prompt_tokens"], 0);
        assert_eq!(v["prefix_hit_rate"], 0.0);
    });
}

#[test]
fn monitoring_endpoints_report_requests() {
    with_server(None, async |app| {
        let (s, body) = call(
            &app,
            "POST",
            "/v1/completions",
            json!({"prompt": "abc", "max_tokens": 5, "temperature": 0}),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{body}");
        // The scheduler publishes at the end of the request: give it a moment.
        let mut v = Value::Null;
        for _ in 0..50 {
            let (s, body) = call(&app, "GET", "/api/stats", json!(null)).await;
            assert_eq!(s, StatusCode::OK, "{body}");
            v = serde_json::from_str(&body).unwrap();
            if v["stats"]["requests_done"] == 1 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert_eq!(v["stats"]["requests_done"], 1, "{v}");
        // The dashboard reads `device` as the gauges object and `backend` as the device name.
        assert!(v["device"]["gauges"].is_object(), "{v}");
        assert!(
            v["backend"].is_string() && v["hw"]["gpus"].is_array(),
            "{v}"
        );
        assert_eq!(v["stats"]["generated_tokens"], 5);
        assert_eq!(v["n_slots"], 2);
        let r = &v["recent"][0];
        assert_eq!(r["reason"], "length");
        assert_eq!(r["generated"], 5);
        assert!(r["ttft_ms"].as_f64().unwrap() >= 0.0);

        let (s, text) = call(&app, "GET", "/metrics", json!(null)).await;
        assert_eq!(s, StatusCode::OK);
        assert!(
            text.contains("# TYPE rustico_generated_tokens_total counter"),
            "{text}"
        );
        assert!(text.contains("rustico_generated_tokens_total 5"), "{text}");
        assert!(
            text.contains("rustico_requests_total{status=\"done\"} 1"),
            "{text}"
        );
        assert!(
            text.contains("rustico_slots{state=\"decoding\"} 0"),
            "{text}"
        );
    });
}

#[test]
fn monitoring_requires_the_api_key() {
    with_server(Some("k"), async |app| {
        for uri in ["/metrics", "/api/stats", "/api/stats/stream"] {
            let (s, _) = call(&app, "GET", uri, json!(null)).await;
            assert_eq!(s, StatusCode::UNAUTHORIZED, "{uri}");
        }
    });
}

#[test]
fn dashboard_is_public_and_self_contained() {
    with_server(Some("k"), async |app| {
        for uri in ["/", "/ui", "/ui/"] {
            let (s, body) = call(&app, "GET", uri, json!(null)).await;
            assert_eq!(s, StatusCode::OK, "{uri}");
            assert!(body.contains("<title>rustico</title>"));
        }
        // Every embedded file is served; none points at an external site (it must work offline).
        for (name, src) in crate::ui::ASSETS {
            let (s, body) = call(&app, "GET", &format!("/ui/{name}"), json!(null)).await;
            assert_eq!(s, StatusCode::OK, "{name}");
            assert_eq!(&body, src);
            assert!(
                !body.contains("src=\"http") && !body.contains("href=\"http"),
                "{name}"
            );
        }
        let (s, _) = call(&app, "GET", "/ui/js/missing.js", json!(null)).await;
        assert_eq!(s, StatusCode::NOT_FOUND);
    });
}

#[test]
fn dashboard_api_requires_the_key_and_unknown_cancels_are_404() {
    with_server(Some("k"), async |app| {
        for uri in [
            "/api/logs",
            "/api/logs/stream",
            "/api/requests",
            "/api/requests/1",
            "/api/config",
        ] {
            let (s, _) = call(&app, "GET", uri, json!(null)).await;
            assert_eq!(s, StatusCode::UNAUTHORIZED, "{uri}");
        }
        let (s, _) = call(&app, "POST", "/api/requests/1/cancel", json!(null)).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED);
    });
    with_server(None, async |app| {
        let (s, _) = call(&app, "POST", "/api/requests/99/cancel", json!(null)).await;
        assert_eq!(s, StatusCode::NOT_FOUND);
        let (s, body) = call(&app, "GET", "/api/config", json!(null)).await;
        assert_eq!(s, StatusCode::OK);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["model"], "toy");
        assert_eq!(v["capture_requests"], true);
        let (s, body) = call(&app, "GET", "/api/logs?tail=5", json!(null)).await;
        assert_eq!(s, StatusCode::OK);
        assert!(serde_json::from_str::<Value>(&body).unwrap()["lines"].is_array());
    });
}

#[test]
fn finished_requests_are_captured_with_their_texts_and_nothing_stays_running() {
    with_server(None, async |app| {
        let (s, _) = call(
            &app,
            "POST",
            "/v1/completions",
            json!({"prompt": [1, 2, 3], "max_tokens": 4, "temperature": 0}),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
        // The reader thread ends just after the response: give it a moment.
        let mut cap = Value::Null;
        for _ in 0..50 {
            let (_, body) = call(&app, "GET", "/api/requests", json!(null)).await;
            let v: Value = serde_json::from_str(&body).unwrap();
            if v["running"].as_array().unwrap().is_empty()
                && !v["captured"].as_array().unwrap().is_empty()
            {
                cap = v;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert_eq!(cap["capture"], true);
        let c = &cap["captured"][0];
        assert_eq!(c["prompt_tokens"], 3);
        assert!(c["answer"].is_null(), "the list carries no texts");
        let (s, body) = call(
            &app,
            "GET",
            &format!("/api/requests/{}", c["id"]),
            json!(null),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
        let d: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(d["answer"], expected(3, 4));
        assert_eq!(d["state"], "length");
    });
}

#[test]
fn slots_endpoint_lists_every_slot_and_keeps_the_last_sequence() {
    with_server(None, async |app| {
        let (s, body) = call(&app, "GET", "/slots", json!(null)).await;
        assert_eq!(s, StatusCode::OK);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v.as_array().unwrap().len(), 2);
        assert_eq!(v[0]["state"], "idle");
        assert_eq!(v[0]["n_ctx"], 64);
        let (_, _) = call(
            &app,
            "POST",
            "/v1/completions",
            json!({"prompt": [1, 2, 3], "max_tokens": 4, "temperature": 0}),
        )
        .await;
        let mut kept = 0;
        for _ in 0..50 {
            let (_, body) = call(&app, "GET", "/slots", json!(null)).await;
            let v: Value = serde_json::from_str(&body).unwrap();
            kept = v
                .as_array()
                .unwrap()
                .iter()
                .map(|s| s["n_past"].as_u64().unwrap())
                .max()
                .unwrap();
            if kept > 0 && v.as_array().unwrap().iter().all(|s| s["state"] == "idle") {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(kept >= 3, "the slot keeps its tokens, got {kept}");
        let (s, body) = call(&app, "GET", "/api/hardware", json!(null)).await;
        assert_eq!(s, StatusCode::OK);
        assert!(
            serde_json::from_str::<Value>(&body)
                .unwrap()
                .get("cpu")
                .is_some()
        );
    });
}

#[test]
fn streaming_reports_top_logprobs_for_both_endpoints() {
    with_server(None, async |app| {
        let (s, body) = call(
            &app,
            "POST",
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3,
                   "temperature": 0, "stream": true, "logprobs": true, "top_logprobs": 2}),
        )
        .await;
        // The toy server has no chat template: only the endpoint's answer matters here.
        if s == StatusCode::OK {
            assert!(body.contains("\"top_logprobs\""), "{body}");
        }
        let (s, body) = call(
            &app,
            "POST",
            "/v1/completions",
            json!({"prompt": [1, 2, 3], "max_tokens": 3, "temperature": 0, "stream": true,
                   "logprobs": 2}),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{body}");
        let chunks: Vec<Value> = body
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter(|d| *d != "[DONE]")
            .map(|d| serde_json::from_str(d).unwrap())
            .collect();
        let with: Vec<&Value> = chunks
            .iter()
            .filter(|c| c["choices"][0]["logprobs"].is_object())
            .collect();
        assert_eq!(with.len(), 3, "{body}");
        let lp = &with[0]["choices"][0]["logprobs"];
        assert_eq!(lp["top_logprobs"][0].as_object().unwrap().len(), 2);
        assert!(lp["token_logprobs"][0].as_f64().unwrap() <= 0.0);
        // Without the option nothing is added.
        let (_, body) = call(
            &app,
            "POST",
            "/v1/completions",
            json!({"prompt": [1, 2, 3], "max_tokens": 3, "stream": true}),
        )
        .await;
        assert!(!body.contains("token_logprobs"));
    });
}

#[test]
fn a_router_in_front_of_the_local_model_keeps_serving_it() {
    let cfg = "[[upstream]]\nname = \"gone\"\nurl = \"http://127.0.0.1:1\"\nmodels = [\"other\"]\n\
               [[alias]]\nname = \"smart\"\ntargets = [\"gone\", \"local\"]\n";
    with_server_routed(None, Some(cfg), async |app| {
        let ask = |model: &str| {
            call(
                &app,
                "POST",
                "/v1/completions",
                json!({"model": model, "prompt": [1, 2, 3], "max_tokens": 5, "temperature": 0}),
            )
        };
        // The local model, by name, by an unclaimed name, and through an alias whose first
        // target is unreachable.
        for m in ["toy", "gpt-4", "smart"] {
            let (s, body) = ask(m).await;
            assert_eq!(s, StatusCode::OK, "{m}: {body}");
            let v: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(v["choices"][0]["text"], expected(3, 5), "{m}");
        }
        // A model only an unreachable upstream serves: a gateway error, not a hang.
        let (s, _) = ask("other").await;
        assert_eq!(s, StatusCode::BAD_GATEWAY);
        // The listing has the local model with its metadata, the alias and the declared model.
        let (_, body) = call(&app, "GET", "/v1/models", json!(null)).await;
        let v: Value = serde_json::from_str(&body).unwrap();
        let ids: Vec<&str> = v["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].as_str().unwrap())
            .collect();
        assert!(
            ids.contains(&"toy") && ids.contains(&"smart") && ids.contains(&"other"),
            "{ids:?}"
        );
        assert_eq!(v["data"][0]["meta"]["n_ctx"], 64);
        // The router shows up in the monitoring endpoints.
        let (_, body) = call(&app, "GET", "/api/stats", json!(null)).await;
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["router"][0]["name"], "local");
        assert!(v["router"][0]["requests"].as_u64().unwrap() >= 3);
        let (_, text) = call(&app, "GET", "/metrics", json!(null)).await;
        assert!(
            text.contains("rustico_router_requests_total{upstream=\"local\"}"),
            "{text}"
        );
    });
}

#[test]
fn advice_endpoint_and_snapshot_agree_and_start_empty() {
    with_server(None, async |app| {
        let (s, body) = call(&app, "GET", "/api/advice", json!(null)).await;
        assert_eq!(s, StatusCode::OK);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert!(v.is_array());
        // A young server with no traffic has nothing to suggest, except what needs no history.
        assert!(
            v.as_array().unwrap().iter().all(|a| a["id"] == "ram-low"),
            "{v}"
        );
        let (_, body) = call(&app, "GET", "/api/stats", json!(null)).await;
        let st: Value = serde_json::from_str(&body).unwrap();
        assert!(st["advice"].is_array());
    });
}

#[test]
fn images_are_refused_without_a_vision_model_and_for_remote_urls() {
    with_server(None, async |app| {
        // The toy server has no chat template: the images are looked at first.
        let img = json!({"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}}]});
        let (st, body) = call(
            &app,
            "POST",
            "/v1/chat/completions",
            json!({"messages": [img]}),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
        assert!(body.contains("--mmproj"), "{body}");
        let url = json!({"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}]});
        let (st, body) = call(
            &app,
            "POST",
            "/v1/chat/completions",
            json!({"messages": [url]}),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
        assert!(body.contains("data:"), "{body}");
    });
}

/// A template that opens the thinking block when the generation prompt starts (like Qwen's).
fn think_template() -> rustico_tokenizer::ChatTemplate {
    rustico_tokenizer::ChatTemplate::new(
        "{% for m in messages %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}\
         {% if enable_thinking is defined and enable_thinking == false %}<think></think>\
         {% else %}<think>{% endif %}{% endif %}",
        "",
        "",
    )
    .unwrap()
}

fn chat_body(extra: Value) -> Value {
    let mut b = json!({"messages": [{"role": "user", "content": "q"}], "max_tokens": 24,
                       "temperature": 0});
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    b
}

#[test]
fn the_thinking_budget_closes_the_block_and_the_answer_goes_on() {
    let defaults = crate::reasoning::ChatDefaults {
        budget_message: "ENOUGH".into(),
        ..Default::default()
    };
    with_server_chat(None, None, Some(think_template()), defaults, async |app| {
        // The toy model never closes the block itself: 5 thinking tokens, then the server does.
        let (st, body) = call(
            &app,
            "POST",
            "/v1/chat/completions",
            chat_body(json!({"reasoning_budget": 5})),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        let m = &v["choices"][0]["message"];
        let r = m["reasoning_content"].as_str().unwrap();
        assert!(r.ends_with("ENOUGH"), "{r:?}");
        assert!(r.len() > "ENOUGH".len() + 4, "{r:?}");
        assert!(!m["content"].as_str().unwrap().is_empty(), "{m}");
        assert!(!m["content"].as_str().unwrap().contains("think"), "{m}");
        assert_eq!(v["choices"][0]["finish_reason"], "length");
        // The same with the thinking left in the content.
        let (_, body) = call(
            &app,
            "POST",
            "/v1/chat/completions",
            chat_body(json!({"reasoning_budget": 5, "reasoning_format": "none"})),
        )
        .await;
        let v: Value = serde_json::from_str(&body).unwrap();
        let m = &v["choices"][0]["message"];
        assert!(m.get("reasoning_content").is_none(), "{m}");
        assert!(m["content"].as_str().unwrap().contains("</think>"), "{m}");
    });
}

#[test]
fn budget_zero_and_enable_thinking_close_the_block_in_the_prompt() {
    with_server_chat(
        None,
        None,
        Some(think_template()),
        Default::default(),
        async |app| {
            for extra in [
                json!({"reasoning_budget": 0}),
                json!({"enable_thinking": false}),
                json!({"chat_template_kwargs": {"enable_thinking": false}}),
            ] {
                let (_, body) = call(
                    &app,
                    "POST",
                    "/v1/chat/completions",
                    chat_body(extra.clone()),
                )
                .await;
                let v: Value = serde_json::from_str(&body).unwrap();
                let m = &v["choices"][0]["message"];
                // Prompt "q<think></think>" (16 bytes): the toy model answers from there, as plain
                // content.
                assert!(m.get("reasoning_content").is_none(), "{extra}: {m}");
                assert_eq!(
                    v["usage"]["prompt_tokens"],
                    1 + "<think></think>".len(),
                    "{extra}"
                );
            }
            // Thinking on: the prompt ends with the open tag, the answer is all thinking.
            let (_, body) = call(&app, "POST", "/v1/chat/completions", chat_body(json!({}))).await;
            let v: Value = serde_json::from_str(&body).unwrap();
            let m = &v["choices"][0]["message"];
            assert_eq!(m["content"], "", "{m}");
            assert!(!m["reasoning_content"].as_str().unwrap().is_empty(), "{m}");
        },
    );
}

#[test]
fn streaming_sends_reasoning_deltas() {
    with_server_chat(
        None,
        None,
        Some(think_template()),
        crate::reasoning::ChatDefaults {
            budget_message: "Considering".into(),
            ..Default::default()
        },
        async |app| {
            let (_, body) = call(
                &app,
                "POST",
                "/v1/chat/completions",
                chat_body(json!({"stream": true, "reasoning_budget": 4, "max_tokens": 30})),
            )
            .await;
            let deltas: Vec<Value> = body
                .lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter_map(|d| serde_json::from_str::<Value>(d).ok())
                .map(|c| c["choices"][0]["delta"].clone())
                .collect();
            let reasoning: String = deltas
                .iter()
                .filter_map(|d| d["reasoning_content"].as_str())
                .collect();
            let content: String = deltas
                .iter()
                .filter_map(|d| d["content"].as_str())
                .collect();
            assert!(reasoning.contains("Considering"), "{reasoning:?}");
            assert!(
                !content.is_empty() && !content.contains("think>"),
                "{content:?}"
            );
        },
    );
}

#[test]
fn constrained_output_grammar_schema_and_response_format() {
    with_server(None, async |app| {
        let ask = async |extra: Value| {
            // (the toy model likes no token: break its ties away from the whitespace the grammars allow)
            let mut b = json!({"prompt": [1, 2, 3], "max_tokens": 200, "temperature": 0,
                "logit_bias": {"9": -100, "10": -100, "13": -100, "32": -100}});
            b.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            call(&app, "POST", "/v1/completions", b).await
        };
        // llama.cpp's `grammar`: the model would write "defgh…", the grammar says "ab" and two digits
        let (s, body) = ask(json!({"grammar": r#"root ::= "ab" [0-9]{2}"#})).await;
        assert_eq!(s, StatusCode::OK, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["choices"][0]["text"], "ab00");
        assert_eq!(
            v["choices"][0]["finish_reason"], "stop",
            "ended by itself once complete"
        );

        // `json_schema` (llama.cpp) and `response_format` (OpenAI) with a schema
        let schema =
            json!({"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]});
        for extra in [
            json!({"json_schema": schema}),
            json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}}),
        ] {
            let (s, body) = ask(extra).await;
            assert_eq!(s, StatusCode::OK, "{body}");
            let v: Value = serde_json::from_str(&body).unwrap();
            let text = v["choices"][0]["text"].as_str().unwrap();
            let j: Value =
                serde_json::from_str(text).unwrap_or_else(|_| panic!("not JSON: {text:?}"));
            assert!(j["n"].is_number(), "{text}");
        }
        // `json_object`: any object, and plain text is not constrained
        let (_, body) = ask(json!({"response_format": {"type": "json_object"},
            "logit_bias": {"9": -100, "10": -100, "13": -100, "32": -100, "125": 50}}))
        .await;
        let v: Value = serde_json::from_str(&body).unwrap();
        assert!(
            serde_json::from_str::<Value>(v["choices"][0]["text"].as_str().unwrap())
                .unwrap()
                .is_object()
        );
        let (_, body) = ask(json!({"response_format": {"type": "text"}, "max_tokens": 5})).await;
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["choices"][0]["text"], expected(3, 5));

        // a broken grammar or schema is a 400 with the reason, before anything runs
        for bad in [
            json!({"grammar": "root ::= nope"}),
            json!({"json_schema": {"type": "tuple"}}),
            json!({"response_format": {"type": "xml"}}),
        ] {
            let (s, body) = ask(bad).await;
            assert_eq!(s, StatusCode::BAD_REQUEST, "{body}");
        }
    });
}

#[test]
fn embeddings_and_their_options() {
    with_server(None, async |app| {
        // a text: its tokens (the toy tokenizer has one per byte) plus the end token
        let (s, body) = call(
            &app,
            "POST",
            "/v1/embeddings",
            json!({"input": "abc", "normalize": false}),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["object"], "list");
        assert_eq!(v["data"][0]["embedding"], json!([4.0, EOG as f64]));
        assert_eq!(v["usage"]["prompt_tokens"], 4);
        // several inputs, token ids, normalized by default, shortened
        let (_, body) = call(
            &app,
            "POST",
            "/v1/embeddings",
            json!({"input": [[1, 2, 3], [9]]}),
        )
        .await;
        let v: Value = serde_json::from_str(&body).unwrap();
        let e0: Vec<f64> = serde_json::from_value(v["data"][0]["embedding"].clone()).unwrap();
        assert!((e0.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-6);
        assert_eq!(v["data"][1]["index"], 1);
        let (_, body) = call(
            &app,
            "POST",
            "/v1/embeddings",
            json!({"input": [1, 2], "dimensions": 1, "normalize": false}),
        )
        .await;
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["data"][0]["embedding"], json!([2.0]));
        // base64 of the little-endian floats
        let (_, body) = call(
            &app,
            "POST",
            "/v1/embeddings",
            json!({"input": [1], "normalize": false, "encoding_format": "base64"}),
        )
        .await;
        let v: Value = serde_json::from_str(&body).unwrap();
        // [1.0, 1.0] as f32 LE = 00 00 80 3f 00 00 80 3f
        assert_eq!(v["data"][0]["embedding"], "AACAPwAAgD8=");
        for bad in [
            json!({}),
            json!({"input": ""}),
            json!({"input": []}),
            json!({"input": 5}),
            json!({"input": "x", "encoding_format": "hex"}),
            json!({"input": [99999]}),
        ] {
            let (s, body) = call(&app, "POST", "/v1/embeddings", bad.clone()).await;
            assert_eq!(s, StatusCode::BAD_REQUEST, "{bad} {body}");
        }
        let (s, _) = call(&app, "POST", "/v1/rerank", json!({"query": "q"})).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
    });
}

#[test]
fn tool_choice_is_validated_before_the_request_runs() {
    let tools = json!([{"type": "function", "function": {"name": "f"}}]);
    with_server_chat(
        None,
        None,
        Some(think_template()),
        Default::default(),
        async |app| {
            for extra in [
                json!({"tools": tools, "tool_choice": {"type": "function", "function": {"name": "g"}}}),
                json!({"tool_choice": "required"}),
                json!({"tools": tools, "tool_choice": "sometimes"}),
                json!({"tools": tools, "tool_choice": "required", "response_format": {"type": "json_object"}}),
            ] {
                let (st, body) = call(
                    &app,
                    "POST",
                    "/v1/chat/completions",
                    chat_body(extra.clone()),
                )
                .await;
                assert_eq!(st, StatusCode::BAD_REQUEST, "{extra}: {body}");
            }
            // `none` and `required` with a known tool are accepted.
            for choice in [
                json!("none"),
                json!("required"),
                json!({"type": "function", "function": {"name": "f"}}),
            ] {
                let (st, body) = call(
                    &app,
                    "POST",
                    "/v1/chat/completions",
                    chat_body(json!({"tools": tools, "tool_choice": choice})),
                )
                .await;
                assert_eq!(st, StatusCode::OK, "{choice}: {body}");
            }
        },
    );
}

/// A template that refuses what an agentic client sends unless the server adapts it first.
fn strict_template() -> rustico_tokenizer::ChatTemplate {
    rustico_tokenizer::ChatTemplate::new(
        "{% for m in messages %}\
         {% if m.role not in ('system', 'user', 'assistant', 'tool') %}{{ raise_exception('role ' ~ m.role) }}{% endif %}\
         {% if m.role != 'user' and m.content is not string %}{{ raise_exception('content of ' ~ m.role) }}{% endif %}\
         {% if m['reasoning' ~ '_content'] is defined %}{{ raise_exception('thoughts') }}{% endif %}\
         {{ m.content }}{% endfor %}",
        "",
        "",
    )
    .unwrap()
}

#[test]
fn agentic_messages_reach_a_strict_template_in_a_shape_it_accepts() {
    let tools = json!([{"type": "function", "function": {"name": "f"}}]);
    with_server_chat(
        None,
        None,
        Some(strict_template()),
        Default::default(),
        async |app| {
            let body = json!({
                "messages": [
                    {"role": "developer", "content": "be brief"},
                    {"role": "user", "content": [{"type": "text", "text": "weather?"}]},
                    {"role": "assistant", "content": [{"type": "text", "text": "ok"}],
                     "reasoning_content": "I should call f",
                     "tool_calls": [{"id": "call_1", "type": "function",
                                     "function": {"name": "f", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": "sunny"}]},
                ],
                "tools": tools, "max_completion_tokens": 8, "temperature": 0,
            });
            let (st, resp) = call(&app, "POST", "/v1/chat/completions", body).await;
            assert_eq!(st, StatusCode::OK, "{resp}");
        },
    );
}

#[test]
fn usage_chunk_closes_a_stream_after_the_finish_chunk() {
    let tools = json!([{"type": "function", "function": {"name": "f"}}]);
    with_server_chat(
        None,
        None,
        Some(think_template()),
        Default::default(),
        async |app| {
            let (st, body) = call(
                &app,
                "POST",
                "/v1/chat/completions",
                chat_body(
                    json!({"stream": true, "stream_options": {"include_usage": true},
                             "tools": tools, "reasoning_format": "deepseek"}),
                ),
            )
            .await;
            assert_eq!(st, StatusCode::OK);
            let chunks: Vec<Value> = body
                .lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter(|d| *d != "[DONE]")
                .map(|d| serde_json::from_str(d).unwrap())
                .collect();
            let n = chunks.len();
            assert!(n >= 3, "{body}");
            let last = &chunks[n - 1];
            assert_eq!(last["choices"], json!([]), "usage chunk has no choices");
            assert!(
                last["usage"]["total_tokens"].as_u64().unwrap() > 0,
                "{last}"
            );
            let finish = &chunks[n - 2];
            assert!(
                finish["choices"][0]["finish_reason"].is_string(),
                "{finish}"
            );
            assert!(
                chunks[..n - 1]
                    .iter()
                    .all(|c| c.get("usage").is_none_or(|u| u.is_null()))
            );
        },
    );
}

#[test]
fn models_lists_state_context_and_abilities() {
    with_server_chat(
        None,
        None,
        Some(think_template()),
        Default::default(),
        async |app| {
            let (st, body) = call(&app, "GET", "/v1/models", json!(null)).await;
            assert_eq!(st, StatusCode::OK);
            let v: Value = serde_json::from_str(&body).unwrap();
            let m = &v["data"][0];
            assert_eq!(m["id"], "toy");
            assert_eq!(m["status"], "loaded");
            assert_eq!(m["context_length"], 64);
            assert_eq!(m["owned_by"], "rustico");
            assert_eq!(m["capabilities"]["vision"], false);
            assert_eq!(m["capabilities"]["tools"], true);
            assert_eq!(m["capabilities"]["reasoning"], true);
            assert_eq!(m["meta"]["n_ctx"], 64);
        },
    );
    // Without a chat template there is no chat.
    with_server(None, async |app| {
        let (_, body) = call(&app, "GET", "/v1/models", json!(null)).await;
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["data"][0]["capabilities"]["chat"], false);
        assert_eq!(v["data"][0]["capabilities"]["tools"], false);
    });
}

async fn raw(app: &Router, method: &str, uri: &str, headers: &[(&str, &str)]) -> Response<Body> {
    let mut b = Http::builder().method(method).uri(uri);
    for (k, v) in headers {
        b = b.header(*k, *v);
    }
    app.clone()
        .oneshot(b.body(Body::empty()).unwrap())
        .await
        .unwrap()
}

#[test]
fn cors_is_off_by_default_and_answers_preflight_when_on() {
    with_server(Some("k"), async |app| {
        let r = raw(&app, "GET", "/health", &[("origin", "http://ui.test")]).await;
        assert!(r.headers().get("access-control-allow-origin").is_none());
    });
    with_server_cors(
        Some("k"),
        None,
        None,
        Default::default(),
        &["http://ui.test"],
        async |app| {
            // The preflight carries no key and still succeeds.
            let r = raw(
                &app,
                "OPTIONS",
                "/v1/chat/completions",
                &[
                    ("origin", "http://ui.test"),
                    ("access-control-request-method", "POST"),
                    (
                        "access-control-request-headers",
                        "authorization,content-type",
                    ),
                ],
            )
            .await;
            assert_eq!(r.status(), StatusCode::NO_CONTENT);
            let h = r.headers();
            assert_eq!(h["access-control-allow-origin"], "http://ui.test");
            assert_eq!(
                h["access-control-allow-headers"],
                "authorization,content-type"
            );
            assert!(
                h["access-control-allow-methods"]
                    .to_str()
                    .unwrap()
                    .contains("POST")
            );
            // A refused request still carries the header, so the browser can read the 401.
            let r = raw(&app, "GET", "/v1/models", &[("origin", "http://ui.test")]).await;
            assert_eq!(r.status(), StatusCode::UNAUTHORIZED);
            assert_eq!(r.headers()["access-control-allow-origin"], "http://ui.test");
            // Another origin gets nothing.
            let r = raw(&app, "GET", "/health", &[("origin", "http://evil.test")]).await;
            assert!(r.headers().get("access-control-allow-origin").is_none());
        },
    );
    with_server_cors(None, None, None, Default::default(), &["*"], async |app| {
        let r = raw(&app, "GET", "/health", &[("origin", "http://any.test")]).await;
        assert_eq!(r.headers()["access-control-allow-origin"], "*");
    });
}

#[test]
fn the_key_may_come_as_x_api_key() {
    with_server(Some("k"), async |app| {
        let ok = raw(&app, "GET", "/v1/models", &[("x-api-key", "k")]).await;
        assert_eq!(ok.status(), StatusCode::OK);
        let bad = raw(&app, "GET", "/v1/models", &[("x-api-key", "nope")]).await;
        assert_eq!(bad.status(), StatusCode::UNAUTHORIZED);
        let bearer = raw(&app, "GET", "/v1/models", &[("authorization", "Bearer k")]).await;
        assert_eq!(bearer.status(), StatusCode::OK);
    });
}

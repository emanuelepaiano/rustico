//! HTTP API over the engine's scheduler (axum).
//!
//! OpenAI-compatible: `/v1/chat/completions` and `/v1/completions` (with SSE streaming),
//! `/v1/models`. llama.cpp-like: `/health`, `/props`, `/tokenize`, `/detokenize`.
//!
//! The model runs in the scheduler loop ([`rustico_engine::Scheduler::run`]) on its own thread;
//! the server only holds a [`Client`]. Each request reads its events on a blocking task, which
//! turns tokens into text (complete UTF-8 characters, stop strings held back) and passes
//! [`Piece`]s to the async handler. A client that goes away drops the chain and the request is
//! cancelled in the scheduler.

mod advice;
pub mod anthropic;
pub mod api;
mod embed;
mod hw;
mod inflight;
pub mod lifecycle;
pub mod logs;
pub mod manager;
mod messages;
mod monitor;
pub mod reasoning;
pub mod router;
pub mod toolcalls;
mod ui;
pub mod vision;

use std::convert::Infallible;
use std::future::IntoFuture;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::{FromRequest, Path, Query, Request as HttpRequest, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use rustico_engine::scheduler::{Client, Event, FinishReason, Request, SlotOp, SubmitError};
use rustico_engine::{SamplerParams, StopMatcher};
use rustico_tokenizer::{ChatTemplate, Tokenizer};
use serde_json::{Value, json};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio_stream::wrappers::UnboundedReceiverStream;

use api::{
    ChatRequest, CompletionRequest, DetokenizeRequest, GenParams, Prompt, Timings, TokenizeRequest,
    Usage,
};

/// Server settings.
#[derive(Clone, Debug)]
pub struct ServerConfig {
    /// Name reported by `/v1/models` and in the responses.
    pub model_name: String,
    /// Positions per slot.
    pub n_ctx: usize,
    pub n_slots: usize,
    /// Required as `Authorization: Bearer …` on every endpoint but `/health`.
    pub api_key: Option<String>,
    /// Directory of the files of `POST /slots/{id}?action=save|restore` (`None`: the endpoint
    /// answers 501 for those actions).
    pub slot_save_path: Option<std::path::PathBuf>,
}

/// What the handlers share.
pub struct AppState {
    pub client: Client,
    /// Loading and unloading the model (see [`lifecycle`]); fixed when nothing manages it.
    pub model: Arc<lifecycle::ModelControl>,
    pub tokenizer: Tokenizer,
    pub chat: Option<ChatTemplate>,
    pub cfg: ServerConfig,
    /// End-of-generation tokens: they end a request and are not shown.
    eog: Vec<u32>,
    /// Bytes of every token (built at the first constrained request) and the grammars compiled
    /// so far, by text.
    token_table: std::sync::OnceLock<Arc<rustico_engine::grammar::TokenTable>>,
    constraints: std::sync::Mutex<
        std::collections::HashMap<String, Arc<rustico_engine::grammar::Constraint>>,
    >,
    created: u64,
    next_id: AtomicU64,
    /// Routes requests to other engines too (see [`router`]).
    pub router: Option<Arc<router::Router>>,
    /// Turns the images of chat requests into embeddings (`--mmproj`); `None`: no vision.
    pub vision: Option<Arc<dyn vision::ImageEncoder>>,
    /// Whether `http://` image URLs of chat requests are fetched (`--allow-remote-media`).
    pub remote_media: bool,
    /// Template variables and reasoning settings of chat requests that do not give their own.
    pub chat_defaults: reasoning::ChatDefaults,
    /// The captured log (see [`logs::install`]); `None`: the log page is empty.
    pub logs: Option<Arc<logs::LogBuffer>>,
    /// Running and captured requests (dashboard).
    pub requests: Arc<inflight::Registry>,
    /// Serve the dashboard files from this directory instead of the embedded ones.
    pub ui_dir: Option<std::path::PathBuf>,
    /// Name of the compute device the engine runs on (e.g. `cuda`, `sycl:Intel(R) Arc(TM) …`),
    /// so the dashboard can mark that GPU.
    pub device: String,
    /// Origins allowed to call the API from a browser (`--cors-origin`); empty: no CORS headers.
    cors: Vec<String>,
}

impl AppState {
    /// The compiled constraint for a GBNF text (kept for the next requests that use it).
    fn constraint(&self, gbnf: &str) -> Result<Arc<rustico_engine::grammar::Constraint>, ApiError> {
        use rustico_engine::grammar::{Constraint, Grammar, TokenTable};
        let mut c = self.constraints.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(x) = c.get(gbnf) {
            return Ok(x.clone());
        }
        let table = self
            .token_table
            .get_or_init(|| {
                let bytes: Vec<Vec<u8>> = (0..self.tokenizer.n_vocab() as u32)
                    .map(|t| self.tokenizer.token_bytes(t, false))
                    .collect();
                Arc::new(TokenTable::new(&bytes, self.eog.clone()))
            })
            .clone();
        let g = Grammar::parse(gbnf).map_err(|e| ApiError::bad(e.to_string()))?;
        let x = Constraint::new(g, table);
        if c.len() >= 32 {
            c.clear();
        }
        c.insert(gbnf.to_string(), x.clone());
        Ok(x)
    }

    pub fn new(
        client: Client,
        tokenizer: Tokenizer,
        chat: Option<ChatTemplate>,
        cfg: ServerConfig,
    ) -> Self {
        let eog = (0..tokenizer.n_vocab() as u32)
            .filter(|&t| tokenizer.is_eog(t))
            .collect();
        Self {
            client,
            model: Arc::new(lifecycle::ModelControl::fixed()),
            tokenizer,
            chat,
            cfg,
            eog,
            token_table: std::sync::OnceLock::new(),
            constraints: std::sync::Mutex::new(std::collections::HashMap::new()),
            created: unix_now(),
            next_id: AtomicU64::new(0),
            router: None,
            vision: None,
            remote_media: false,
            chat_defaults: reasoning::ChatDefaults::default(),
            logs: logs::global(),
            requests: Arc::new(inflight::Registry::new(0)),
            ui_dir: None,
            device: String::new(),
            cors: Vec::new(),
        }
    }

    /// Allows browsers to call the API from these origins (`*` for any); empty turns CORS off.
    pub fn with_cors_origins(mut self, origins: Vec<String>) -> Self {
        self.cors = origins;
        self
    }

    /// Keeps the prompt, parameters and answer of the last `n` finished requests, for the
    /// dashboard (`--capture-requests`; 0: off, the default).
    pub fn with_capture(mut self, n: usize) -> Self {
        self.requests = Arc::new(inflight::Registry::new(n));
        self
    }

    /// Serves the dashboard from `dir` (for working on it without rebuilding).
    pub fn with_device(mut self, name: &str) -> Self {
        self.device = name.to_string();
        self
    }

    /// Lets the dashboard and the API load and unload the model (`rustico serve` does).
    pub fn with_model_control(mut self, c: Arc<lifecycle::ModelControl>) -> Self {
        self.model = c;
        self
    }

    pub fn with_ui_dir(mut self, dir: std::path::PathBuf) -> Self {
        self.ui_dir = Some(dir);
        self
    }

    /// Sets the chat defaults (`--chat-template-kwargs`, `--reasoning-*`).
    pub fn with_chat_defaults(mut self, d: reasoning::ChatDefaults) -> Self {
        self.chat_defaults = d;
        self
    }

    /// Fetches `http://` image URLs of chat requests (public addresses only, see [`vision::fetch`]).
    pub fn with_remote_media(mut self, on: bool) -> Self {
        self.remote_media = on;
        self
    }

    /// Accepts images in chat requests, encoded by `v`.
    pub fn with_vision(mut self, v: Arc<dyn vision::ImageEncoder>) -> Self {
        self.vision = Some(v);
        self
    }

    /// Serves requests for other models from the upstreams of `r` (built with this server's
    /// model name as its local model).
    pub fn with_router(mut self, r: Arc<router::Router>) -> Self {
        self.router = Some(r);
        self
    }
}

pub(crate) fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// An error answered as `{"error": {"message", "type"}}`.
#[derive(Debug)]
pub struct ApiError(StatusCode, String);

impl ApiError {
    fn bad(msg: impl Into<String>) -> Self {
        Self(StatusCode::BAD_REQUEST, msg.into())
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let kind = if self.0.is_server_error() {
            "server_error"
        } else if self.0 == StatusCode::UNAUTHORIZED {
            "authentication_error"
        } else {
            "invalid_request_error"
        };
        (
            self.0,
            Json(json!({"error": {"message": self.1, "type": kind, "code": self.0.as_u16()}})),
        )
            .into_response()
    }
}

/// A JSON body whatever the `Content-Type` (llama.cpp's server accepts `curl -d '{…}'`, sent as
/// a form).
pub struct JsonBody<T>(pub T);

impl<T: serde::de::DeserializeOwned, S: Send + Sync> FromRequest<S> for JsonBody<T> {
    type Rejection = ApiError;

    async fn from_request(req: HttpRequest, state: &S) -> Result<Self, ApiError> {
        let bytes = axum::body::Bytes::from_request(req, state)
            .await
            .map_err(|e| ApiError::bad(e.to_string()))?;
        serde_json::from_slice(&bytes)
            .map(JsonBody)
            .map_err(|e| ApiError::bad(format!("bad JSON body: {e}")))
    }
}

/// The routes, with the API key check when one is configured.
pub fn router(state: Arc<AppState>) -> Router {
    let api = Router::new()
        .route("/v1/models", get(models))
        .route("/props", get(props))
        .route("/tokenize", post(tokenize))
        .route("/detokenize", post(detokenize))
        .route("/slots", get(slots))
        .route("/slots/{id}", post(slot_action))
        .route("/api/hardware", get(hardware))
        .route("/cache/stats", get(cache_stats))
        .route("/metrics", get(monitor::metrics))
        .route("/api/stats", get(monitor::stats))
        .route("/api/advice", get(monitor::advice))
        .route("/api/stats/stream", get(monitor::stream))
        .route("/api/logs", get(logs::logs))
        .route("/api/logs/stream", get(logs::stream))
        .route("/api/requests", get(inflight::list))
        .route("/api/requests/{id}", get(inflight::detail))
        .route("/api/requests/{id}/cancel", post(inflight::cancel))
        .route("/api/requests/{id}/live", get(inflight::follow))
        .route("/api/config", get(config))
        .route("/api/model", get(model_status))
        .route("/api/model/load", post(model_load))
        .route("/api/model/unload", post(model_unload))
        .route_layer(middleware::from_fn_with_state(state.clone(), auth));
    let api = if state.router.is_some() {
        api.route("/v1/completions", post(routed_completions))
            .route("/v1/chat/completions", post(routed_chat))
            .route("/rerank", post(routed_other))
            .route("/v1/{*rest}", post(routed_other))
    } else {
        api.route("/v1/completions", post(completions))
            .route("/v1/chat/completions", post(chat_completions))
            .route("/v1/messages", post(anthropic::messages))
            .route("/v1/messages/count_tokens", post(anthropic::count_tokens))
            .route("/v1/embeddings", post(embed::embeddings))
            .route("/v1/rerank", post(embed::rerank))
            .route("/rerank", post(embed::rerank))
    }
    .route_layer(middleware::from_fn_with_state(state.clone(), auth));
    Router::new()
        .route("/health", get(health))
        .route("/", get(ui::index))
        .route("/ui", get(ui::index))
        .route("/ui/", get(ui::index))
        .route("/ui/{*file}", get(ui::file))
        .merge(api)
        .layer(middleware::from_fn_with_state(state.clone(), cors))
        .with_state(state)
}

/// CORS for browser clients (`--cors-origin`): answers preflight requests before the key check
/// and adds the allow headers to every other answer, errors included. The origin is echoed when
/// it is in the list (`*` allows any); without the option nothing is added.
async fn cors(State(st): State<Arc<AppState>>, req: HttpRequest, next: Next) -> Response {
    cors_with(&st.cors, req, next).await
}

pub(crate) async fn cors_with(origins: &[String], req: HttpRequest, next: Next) -> Response {
    if origins.is_empty() {
        return next.run(req).await;
    }
    let origin = req
        .headers()
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let any = origins.iter().any(|o| o == "*");
    let allowed = match &origin {
        Some(o) if origins.iter().any(|c| c == o) => Some(o.clone()),
        Some(_) if any => Some("*".to_owned()),
        None if any => Some("*".to_owned()),
        _ => None,
    };
    let preflight = req.method() == axum::http::Method::OPTIONS
        && req
            .headers()
            .contains_key(header::ACCESS_CONTROL_REQUEST_METHOD);
    let asked = req
        .headers()
        .get(header::ACCESS_CONTROL_REQUEST_HEADERS)
        .cloned();
    let mut res = if preflight {
        StatusCode::NO_CONTENT.into_response()
    } else {
        next.run(req).await
    };
    let Some(allow) = allowed else {
        return res;
    };
    let h = res.headers_mut();
    if let Ok(v) = allow.parse() {
        h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, v);
    }
    if allow != "*" {
        h.append(header::VARY, header::HeaderValue::from_static("Origin"));
    }
    if preflight {
        h.insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            header::HeaderValue::from_static("GET, POST, DELETE, OPTIONS"),
        );
        h.insert(
            header::ACCESS_CONTROL_ALLOW_HEADERS,
            asked.unwrap_or_else(|| {
                header::HeaderValue::from_static(
                    "authorization, content-type, x-api-key, anthropic-version",
                )
            }),
        );
        h.insert(
            header::ACCESS_CONTROL_MAX_AGE,
            header::HeaderValue::from_static("600"),
        );
    }
    res
}

/// Serves on `addr` until Ctrl-C, then asks the scheduler to stop. Blocks.
pub fn serve(state: AppState, addr: SocketAddr) -> std::io::Result<()> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let state = Arc::new(state);
    let r = rt.block_on(async {
        let listener = tokio::net::TcpListener::bind(addr).await?;
        tracing::info!("listening on {}", listener.local_addr()?);
        if let Some(r) = &state.router {
            r.spawn_health();
        }
        // Ctrl-C stops accepting and lets the responses in flight finish, but an SSE stream or a
        // long generation never would: after `SHUTDOWN_GRACE` (or a second Ctrl-C) the server
        // stops waiting and the runtime drops what is left.
        let stop = Arc::new(tokio::sync::Notify::new());
        let stopped = stop.clone();
        let serving = axum::serve(listener, router(state.clone()))
            .with_graceful_shutdown(async move { stopped.notified().await })
            .into_future();
        tokio::pin!(serving);
        tokio::select! {
            r = &mut serving => r,
            () = async {
                let _ = tokio::signal::ctrl_c().await;
                tracing::info!("shutting down (Ctrl-C again to stop at once)");
                stop.notify_one();
                tokio::select! {
                    () = tokio::time::sleep(SHUTDOWN_GRACE) => {}
                    _ = tokio::signal::ctrl_c() => {}
                }
            } => Ok(()),
        }
    });
    state.model.quit();
    state.client.shutdown();
    rt.shutdown_timeout(Duration::from_secs(1));
    r
}

/// How long a request waits for the model to be (re)loaded.
const MODEL_LOAD_WAIT: Duration = Duration::from_secs(300);

/// `GET /api/model`: loaded, loading, unloading or unloaded, and since when.
async fn model_status(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(st.model.status())
}

/// `POST /api/model/load`: loads the model if it is unloaded (answers at once; poll the state).
async fn model_load(State(st): State<Arc<AppState>>) -> Result<Json<Value>, ApiError> {
    if !st.model.can_unload() {
        return Err(ApiError(
            StatusCode::CONFLICT,
            "this server's model is not managed".into(),
        ));
    }
    st.model.request_load();
    Ok(Json(st.model.status()))
}

/// `POST /api/model/unload`: stops what is running, drops the model and frees its memory (RAM and
/// the device's). The next request, or `POST /api/model/load`, loads it again.
async fn model_unload(State(st): State<Arc<AppState>>) -> Result<Json<Value>, ApiError> {
    if !st.model.can_unload() {
        return Err(ApiError(
            StatusCode::CONFLICT,
            "this server's model is not managed".into(),
        ));
    }
    let cancelled = st.requests.cancel_all();
    if st.model.begin_unload() {
        st.client.shutdown();
    }
    let mut s = st.model.status();
    s["cancelled"] = json!(cancelled);
    Ok(Json(s))
}

/// How long a Ctrl-C waits for the responses in flight before closing them.
const SHUTDOWN_GRACE: Duration = Duration::from_secs(3);

async fn auth(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    req: HttpRequest,
    next: Next,
) -> Result<Response, ApiError> {
    if let Some(key) = &st.cfg.api_key {
        // `Authorization: Bearer <key>`, or `x-api-key: <key>` (Anthropic clients).
        let given = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .or_else(|| headers.get("x-api-key").and_then(|v| v.to_str().ok()));
        if given != Some(key.as_str()) {
            return Err(ApiError(StatusCode::UNAUTHORIZED, "invalid API key".into()));
        }
    }
    Ok(next.run(req).await)
}

/// `GET /api/config`: what the server runs with, for the dashboard's Config page.
async fn config(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "model": st.cfg.model_name,
        "n_ctx": st.cfg.n_ctx,
        "n_slots": st.cfg.n_slots,
        "n_vocab": st.tokenizer.n_vocab(),
        "api_key": st.cfg.api_key.is_some(),
        "chat_template": st.chat.is_some(),
        "vision": st.vision.is_some(),
        "router": st.router.is_some(),
        "slot_save_path": st.cfg.slot_save_path.as_ref().map(|p| p.display().to_string()),
        "capture_requests": st.requests.capturing(),
        "logs": st.logs.is_some(),
        "ui_dir": st.ui_dir.as_ref().map(|p| p.display().to_string()),
        "version": env!("CARGO_PKG_VERSION"),
    }))
}

/// `GET /slots` (llama.cpp shape, plus `n_past`, `prompt_tokens`, `generated`, `checkpoint`,
/// `priority`): what every slot holds.
async fn slots(State(st): State<Arc<AppState>>) -> Json<Value> {
    let t = st.client.telemetry();
    Json(Value::Array(
        t.slots
            .iter()
            .map(|s| {
                let r = s.request;
                json!({
                    "id": s.id,
                    "n_ctx": t.n_ctx,
                    "is_processing": s.busy,
                    "state": if !s.busy { "idle" } else if s.prefilling { "prefill" } else { "decode" },
                    "n_past": s.n_past,
                    "id_task": r.map(|r| r.0),
                    "prompt_tokens": r.map(|r| r.1),
                    "generated": r.map(|r| r.2),
                    "priority": r.map(|r| r.3),
                    "checkpoint": s.checkpoint,
                })
            })
            .collect(),
    ))
}

/// `GET /api/hardware`: CPU/GPU clocks, temperatures and throttling reasons.
async fn hardware() -> Json<Value> {
    Json(
        tokio::task::spawn_blocking(hw::sample)
            .await
            .unwrap_or(Value::Null),
    )
}

async fn health() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

/// What the model offers, for the clients that read it from `/v1/models` (OpenWebUI shows the
/// context and the abilities; llama-swap style UIs the state).
pub(crate) fn model_card(st: &AppState) -> Value {
    let src = st.chat.as_ref().map_or("", |c| c.source());
    let reasoning = ["enable_thinking", "reasoning_effort", "<think>"]
        .iter()
        .any(|k| src.contains(k));
    json!({
        "id": st.cfg.model_name,
        "name": st.cfg.model_name,
        "object": "model",
        "created": st.created,
        "owned_by": "rustico",
        "status": st.model.state().name(),
        "context_length": st.cfg.n_ctx,
        "meta": {"n_ctx": st.cfg.n_ctx, "n_vocab": st.tokenizer.n_vocab()},
        "capabilities": {
            "chat": st.chat.is_some(),
            "tools": st.chat.is_some(),
            "reasoning": reasoning,
            "vision": st.vision.is_some(),
            "embeddings": true,
        },
    })
}

async fn models(State(st): State<Arc<AppState>>) -> Json<Value> {
    if let Some(r) = &st.router {
        let mut data = r.models(st.created);
        if let Some(m) = data
            .iter_mut()
            .find(|m| m["id"] == st.cfg.model_name.as_str())
        {
            let card = model_card(&st);
            for (k, v) in card.as_object().into_iter().flatten() {
                if k != "owned_by" {
                    m[k] = v.clone();
                }
            }
        }
        return Json(json!({"object": "list", "data": data}));
    }
    Json(json!({"object": "list", "data": [model_card(&st)]}))
}

#[derive(serde::Deserialize)]
struct SlotQuery {
    action: String,
}

/// `POST /slots/{id}?action=save|restore|erase` (llama.cpp style): body `{"filename": "x.bin"}`
/// for save and restore, a file name inside `--slot-save-path`.
async fn slot_action(
    State(st): State<Arc<AppState>>,
    Path(id): Path<usize>,
    Query(q): Query<SlotQuery>,
    body: axum::body::Bytes,
) -> Result<Json<Value>, ApiError> {
    let t0 = std::time::Instant::now();
    let file = || -> Result<std::path::PathBuf, ApiError> {
        let dir = st.cfg.slot_save_path.as_ref().ok_or(ApiError(
            StatusCode::NOT_IMPLEMENTED,
            "slot files are disabled: start the server with --slot-save-path".into(),
        ))?;
        let v: Value = serde_json::from_slice(&body)
            .map_err(|e| ApiError::bad(format!("bad JSON body: {e}")))?;
        let name = v["filename"]
            .as_str()
            .ok_or_else(|| ApiError::bad("\"filename\" is required"))?;
        // A plain file name: no directories, no hidden files.
        let plain = !name.is_empty()
            && !name.starts_with('.')
            && name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
        if !plain {
            return Err(ApiError::bad("\"filename\" must be a plain file name"));
        }
        Ok(dir.join(name))
    };
    let (op, key) = match q.action.as_str() {
        "save" => (SlotOp::Save(file()?), "n_saved"),
        "restore" => (SlotOp::Restore(file()?), "n_restored"),
        "erase" => (SlotOp::Erase, "n_erased"),
        other => return Err(ApiError::bad(format!("unknown action {other:?}"))),
    };
    let client = st.client.clone();
    let r = tokio::task::spawn_blocking(move || client.slot_op(id, op))
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let info = r.map_err(|m| {
        let code = if m.contains("busy") {
            StatusCode::CONFLICT
        } else if m.contains("does not exist") || m.contains("No such file") {
            StatusCode::NOT_FOUND
        } else {
            StatusCode::BAD_REQUEST
        };
        ApiError(code, m)
    })?;
    let mut out = json!({
        "id_slot": id,
        "timings": {"ms": t0.elapsed().as_secs_f64() * 1e3},
    });
    out[key] = info.tokens.into();
    if info.bytes > 0 {
        out["n_written"] = info.bytes.into();
    }
    Ok(Json(out))
}

/// Hit rates and sizes of the cache tiers (prefix L1/L2, slots, n-gram).
async fn cache_stats(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(cache_json(&st.client.cache_metrics()))
}

pub(crate) fn cache_json(m: &rustico_engine::CacheMetrics) -> Value {
    let rate = |hit: u64, all: u64| {
        if all == 0 {
            0.0
        } else {
            hit as f64 / all as f64
        }
    };
    let prefix = m.prefix.map(|(s, used, budget)| {
        json!({
            "lookups": s.lookups, "hits": s.hits,
            "tokens_asked": s.tokens_asked, "tokens_hit": s.tokens_hit,
            "token_hit_rate": s.token_hit_rate(),
            "inserted_blocks": s.inserted_blocks, "evicted_blocks": s.evicted_blocks,
            "bytes_used": used, "bytes_budget": budget,
        })
    });
    let disk = m.disk.map(|d| {
        json!({
            "written_blocks": d.written_blocks, "written_bytes": d.written_bytes,
            "dropped_blocks": d.dropped_blocks, "read_hits": d.read_hits,
            "read_misses": d.read_misses, "hit_rate": rate(d.read_hits, d.read_hits + d.read_misses),
            "pruned_files": d.pruned_files,
        })
    });
    let ngram = m.ngram.map(|(n, s)| {
        json!({
            "contexts": n, "lookups": s.lookups, "hits": s.hits,
            "drafted_tokens": s.drafted_tokens, "hit_rate": s.hit_rate(),
        })
    });
    json!({
        "prompt_tokens": m.prompt_tokens,
        "slot_cached_tokens": m.slot_cached_tokens,
        "slot_hit_rate": rate(m.slot_cached_tokens, m.prompt_tokens),
        "prefix_restores": m.prefix_restores,
        "prefix_restored_tokens": m.prefix_restored_tokens,
        "prefix_hit_rate": rate(m.prefix_restored_tokens, m.prompt_tokens),
        "prefix_ram": prefix,
        "prefix_disk": disk,
        "ngram": ngram,
    })
}

async fn props(State(st): State<Arc<AppState>>) -> Json<Value> {
    let d = SamplerParams::default();
    Json(json!({
        "model_alias": st.cfg.model_name,
        "n_ctx": st.cfg.n_ctx,
        "total_slots": st.cfg.n_slots,
        "chat_template": st.chat.is_some(),
        "default_generation_settings": {
            "n_ctx": st.cfg.n_ctx,
            "params": {
                "temperature": d.temperature, "top_k": d.top_k, "top_p": d.top_p,
                "min_p": d.min_p, "repeat_last_n": d.penalty_last_n,
                "repeat_penalty": d.repeat_penalty, "presence_penalty": d.presence_penalty,
                "frequency_penalty": d.frequency_penalty,
            },
        },
        "build_info": concat!("rustico ", env!("CARGO_PKG_VERSION")),
    }))
}

async fn tokenize(
    State(st): State<Arc<AppState>>,
    JsonBody(r): JsonBody<TokenizeRequest>,
) -> Json<Value> {
    let tok = &st.tokenizer;
    let ids = tok.encode(&r.content, r.add_special, r.parse_special.unwrap_or(true));
    if r.with_pieces {
        let pieces: Vec<Value> = ids
            .iter()
            .map(|&id| {
                let b = tok.token_bytes(id, true);
                let piece = match String::from_utf8(b) {
                    Ok(s) => Value::String(s),
                    Err(e) => Value::from(e.into_bytes()),
                };
                json!({"id": id, "piece": piece})
            })
            .collect();
        Json(json!({"tokens": pieces}))
    } else {
        Json(json!({"tokens": ids}))
    }
}

async fn detokenize(
    State(st): State<Arc<AppState>>,
    JsonBody(r): JsonBody<DetokenizeRequest>,
) -> Result<Json<Value>, ApiError> {
    let n = st.tokenizer.n_vocab();
    if let Some(&t) = r.tokens.iter().find(|&&t| t as usize >= n) {
        return Err(ApiError::bad(format!("token {t} ≥ n_vocab {n}")));
    }
    Ok(Json(
        json!({"content": st.tokenizer.decode(&r.tokens, true)}),
    ))
}

/// What the blocking reader passes to the handler.
#[derive(Debug)]
enum Piece {
    Text(String),
    /// Probabilities of the token whose text follows (streaming with `logprobs`).
    Probs {
        token: String,
        logprob: f32,
        top: Vec<(String, f32)>,
    },
    Done {
        reason: &'static str,
        usage: Usage,
        timings: Timings,
    },
    Error(String),
}

/// How a chat request treats the thinking of the answer.
#[derive(Clone, Debug)]
pub(crate) struct Think {
    /// The prompt ended inside a `<think>` block.
    open: bool,
    /// Move the thinking to `reasoning_content`.
    split: bool,
    /// Most thinking tokens before the server closes the block.
    budget: Option<usize>,
    message: String,
}

impl Think {
    fn off() -> Self {
        Self {
            open: false,
            split: false,
            budget: None,
            message: String::new(),
        }
    }
}

/// Submits the request and starts the reader that turns its events into [`Piece`]s.
async fn start(
    st: &Arc<AppState>,
    prompt: Vec<u32>,
    media: Vec<rustico_engine::scheduler::Media>,
    think: &Think,
    p: &GenParams,
    kind: &'static str,
) -> Result<UnboundedReceiver<Piece>, ApiError> {
    let n_vocab = st.tokenizer.n_vocab();
    if let Some(&t) = prompt.iter().find(|&&t| t as usize >= n_vocab) {
        return Err(ApiError::bad(format!("token {t} ≥ n_vocab {n_vocab}")));
    }
    if prompt.is_empty() {
        return Err(ApiError::bad("empty prompt"));
    }
    if prompt.len() > st.cfg.n_ctx {
        return Err(ApiError::bad(format!(
            "the prompt has {} tokens, the context {}",
            prompt.len(),
            st.cfg.n_ctx
        )));
    }
    let n_prompt = prompt.len();
    let constraint = match &p.grammar {
        Some(g) => Some(st.constraint(g)?),
        None => None,
    };
    let req = Request {
        constraint,
        stop_tokens: st.eog.clone(),
        logit_bias: p.logit_bias.clone(),
        priority: p.priority,
        top_logprobs: if p.stream { p.top_logprobs } else { 0 },
        media,
        ..Request::new(prompt, p.max_tokens.unwrap_or(usize::MAX), p.sampler)
    };
    // A request that arrives while the model is unloaded loads it and waits.
    let ctl = st.model.clone();
    tokio::task::spawn_blocking(move || ctl.ensure_loaded(MODEL_LOAD_WAIT))
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| ApiError(StatusCode::SERVICE_UNAVAILABLE, e))?;
    let h = st.client.submit(req.clone()).map_err(|e| match e {
        SubmitError::QueueFull(_) => ApiError(StatusCode::TOO_MANY_REQUESTS, e.to_string()),
        SubmitError::Stopped => ApiError(StatusCode::SERVICE_UNAVAILABLE, e.to_string()),
    })?;
    let (tx, rx) = unbounded_channel();
    let capture = st.requests.capturing();
    let guard = st.requests.begin(
        h.id,
        kind,
        p.stream,
        n_prompt,
        h.cancel_flag(),
        capture.then(|| json!({"sampler": format!("{:?}", p.sampler), "max_tokens": p.max_tokens, "stream": p.stream, "stop": p.stop, "priority": p.priority})),
        capture.then(|| st.tokenizer.decode(&req.prompt, true)),
    );
    let st = st.clone();
    let stops = p.stop.clone();
    let watch = think.budget.map(|b| (b, think.message.clone()));
    tokio::task::spawn_blocking(move || {
        read_events(&st, h, req, n_prompt, stops, watch, tx, guard)
    });
    Ok(rx)
}

/// Runs on a blocking thread until the request ends or the handler goes away (dropping `h`
/// cancels the request).
#[allow(clippy::too_many_arguments)] // one request's whole context; a struct would only rename them
fn read_events(
    st: &AppState,
    h: rustico_engine::RequestHandle,
    tmpl: Request,
    n_prompt: usize,
    stops: Vec<String>,
    budget: Option<(usize, String)>,
    tx: UnboundedSender<Piece>,
    guard: inflight::Guard,
) {
    let tok = &st.tokenizer;
    let mut stop = StopMatcher::new(stops);
    let mut pending: Vec<u8> = Vec::new();
    let mut generated = 0usize;
    // Tokens the server wrote itself when the thinking budget ran out.
    let mut forced_n = 0usize;
    let mut cached = 0usize;
    let started = std::time::Instant::now();
    let mut first: Option<std::time::Instant> = None;
    let mut staged = false;
    let tags = think_tags(st.chat.as_ref());
    // The thinking budget: tokens so far, whether the block is still open, the ids to continue from.
    let mut watch = reasoning::ThinkWatch::new(budget.is_some()).with_tags(tags);
    let mut think_tokens = 0usize;
    let mut ids: Vec<u32> = Vec::new();
    let mut h = h;
    let is_inkling = st
        .chat
        .as_ref()
        .is_some_and(|c| c.source().contains("<|content_invoke_tool_json|>"));
    // Control tokens that the detokenizer would hide, but the reasoning splitter and tool-call
    // parser need their literal text (Qwen `<think>`/`<tool_call>`, Mistral 5 / Tekken `[THINK]`/
    // `[TOOL_CALLS]`/`[ARGS]`/`[CALL_ID]`, DeepSeek V3/R1, LFM2, and Inkling-2).
    let mut keep_tokens: Vec<&str> = vec![
        "<think>",
        "</think>",
        "[THINK]",
        "[/THINK]",
        "[TOOL_CALLS]",
        "[ARGS]",
        "[CALL_ID]",
        "<tool_call>",
        "</tool_call>",
        "<｜tool▁calls▁begin｜>",
        "<｜tool▁calls▁end｜>",
        "<｜tool▁call▁begin｜>",
        "<｜tool▁call▁end｜>",
        "<｜tool▁sep｜>",
        "<|tool_call_start|>",
        "<|tool_call_end|>",
    ];
    if is_inkling {
        keep_tokens.extend([
            "<|message_model|>",
            "<|content_thinking|>",
            "<|content_text|>",
            "<|content_invoke_tool_json|>",
            "<|end_message|>",
        ]);
    }
    let keep_ids: Vec<u32> = keep_tokens.iter().filter_map(|t| tok.token_id(t)).collect();
    'stage: loop {
        let mut force: Option<String> = None;
        for ev in h.events.iter() {
            match ev {
                Event::Started { cached: c, .. } => {
                    if !staged {
                        cached = c;
                    }
                }
                Event::Logprobs { id, token, top } => {
                    let text =
                        |t: u32| String::from_utf8_lossy(&tok.token_bytes(t, false)).into_owned();
                    let piece = Piece::Probs {
                        token: text(id),
                        logprob: token,
                        top: top.iter().map(|&(t, l)| (text(t), l)).collect(),
                    };
                    if tx.send(piece).is_err() {
                        return;
                    }
                }
                Event::Token(t) => {
                    generated += 1;
                    guard.live.set_generated(generated);
                    ids.push(t);
                    first.get_or_insert_with(std::time::Instant::now);
                    if st.eog.binary_search(&t).is_ok() {
                        continue;
                    }
                    if watch.open {
                        think_tokens += 1;
                    }
                    pending.extend(tok.token_bytes(t, keep_ids.contains(&t)));
                    let valid = utf8_prefix(&pending);
                    if valid > 0 {
                        let text = String::from_utf8_lossy(&pending[..valid]).into_owned();
                        pending.drain(..valid);
                        let r = stop.push(&text);
                        watch.push(&r.text);
                        guard.live.set_thinking(watch.open, think_tokens);
                        guard.live.push_text(&r.text);
                        if !r.text.is_empty() && tx.send(Piece::Text(r.text)).is_err() {
                            return;
                        }
                        if r.stop.is_some() {
                            // The stop string ended the request: report it ourselves;
                            // dropping `h` cancels it in the scheduler.
                            let now = std::time::Instant::now();
                            let f = first.unwrap_or(now);
                            let timings =
                                timings(cached, n_prompt, f - started, now - f, generated);
                            guard.live.finish_with("stop");
                            let _ = tx.send(Piece::Done {
                                reason: "stop",
                                usage: Usage {
                                    prompt_tokens: n_prompt,
                                    completion_tokens: generated + forced_n,
                                    total_tokens: n_prompt + generated + forced_n,
                                },
                                timings,
                            });
                            return;
                        }
                    }
                    if let Some((b, msg)) = &budget
                        && watch.open
                        && pending.is_empty()
                        && think_tokens >= *b
                    {
                        force = Some(format!("\n{msg}\n{}\n\n", tags.close));
                        break;
                    }
                }
                Event::Done(f) => {
                    let mut rest = String::from_utf8_lossy(&pending).into_owned();
                    let r = stop.push(&rest);
                    rest = r.text;
                    if r.stop.is_none() {
                        rest.push_str(&stop.finish());
                    }
                    guard.live.push_text(&rest);
                    if !rest.is_empty() && tx.send(Piece::Text(rest)).is_err() {
                        return;
                    }
                    let reason = match (r.stop, f.reason) {
                        (Some(_), _) | (None, FinishReason::Stop) => "stop",
                        (None, _) => "length",
                    };
                    guard.live.finish_with(reason);
                    let (usage, timings) = if staged {
                        let now = std::time::Instant::now();
                        let fi = first.unwrap_or(now);
                        (
                            Usage {
                                prompt_tokens: n_prompt,
                                completion_tokens: generated + forced_n,
                                total_tokens: n_prompt + generated + forced_n,
                            },
                            timings(cached, n_prompt, fi - started, now - fi, generated),
                        )
                    } else {
                        (
                            Usage {
                                prompt_tokens: f.prompt_tokens,
                                completion_tokens: f.generated,
                                total_tokens: f.prompt_tokens + f.generated,
                            },
                            timings(
                                f.cached_tokens,
                                f.prompt_tokens,
                                f.prefill,
                                f.decode,
                                f.generated,
                            ),
                        )
                    };
                    let _ = tx.send(Piece::Done {
                        reason,
                        usage,
                        timings,
                    });
                    return;
                }
                Event::Error(e) => {
                    let _ = tx.send(Piece::Error(e));
                    return;
                }
            }
        }
        // The loop ended: either the budget ran out (continue from the text so far with the
        // block closed) or the scheduler stopped.
        let Some(forced) = force else { break };
        guard.live.push_text(&forced);
        if tx.send(Piece::Text(forced.clone())).is_err() {
            return;
        }
        watch.open = false;
        let forced_ids = tok.encode(&forced, false, true);
        forced_n += forced_ids.len();
        let mut prompt = tmpl.prompt.clone();
        prompt.extend_from_slice(&ids);
        prompt.extend_from_slice(&forced_ids);
        let used = generated + forced_n;
        let req = Request {
            prompt,
            max_tokens: tmpl.max_tokens.saturating_sub(used),
            ..tmpl.clone()
        };
        if tmpl.max_tokens <= used {
            let now = std::time::Instant::now();
            let f = first.unwrap_or(now);
            let _ = tx.send(Piece::Done {
                reason: "length",
                usage: Usage {
                    prompt_tokens: n_prompt,
                    completion_tokens: used,
                    total_tokens: n_prompt + used,
                },
                timings: timings(cached, n_prompt, f - started, now - f, generated),
            });
            return;
        }
        // Dropping the old handle cancels it; the new request extends its slot's tokens.
        match st.client.submit(req) {
            Ok(nh) => {
                guard.live.set_flag(nh.cancel_flag());
                h = nh
            }
            Err(e) => {
                let _ = tx.send(Piece::Error(e.to_string()));
                return;
            }
        }
        pending.clear();
        staged = true;
        continue 'stage;
    }
    let _ = tx.send(Piece::Error("the scheduler has stopped".into()));
}

/// Length of the longest prefix of complete UTF-8 characters (invalid bytes are let through, to
/// be replaced).
fn utf8_prefix(b: &[u8]) -> usize {
    match std::str::from_utf8(b) {
        Ok(s) => s.len(),
        Err(e) if e.error_len().is_none() => e.valid_up_to(),
        Err(_) => b.len(),
    }
}

fn timings(
    cached: usize,
    prompt: usize,
    prefill: std::time::Duration,
    decode: std::time::Duration,
    generated: usize,
) -> Timings {
    let prompt_n = prompt - cached;
    let (pms, dms) = (prefill.as_secs_f64() * 1e3, decode.as_secs_f64() * 1e3);
    let per_s = |n: usize, ms: f64| if ms > 0.0 { n as f64 * 1e3 / ms } else { 0.0 };
    Timings {
        cache_n: cached,
        prompt_n,
        prompt_ms: pms,
        prompt_per_second: per_s(prompt_n, pms),
        predicted_n: generated,
        predicted_ms: dms,
        // the first token comes with the prompt
        predicted_per_second: per_s(generated.saturating_sub(1), dms),
    }
}

/// The two response shapes.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Completion,
    Chat,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Completion => "completion",
            Kind::Chat => "chat",
        }
    }

    fn id(self, st: &AppState) -> String {
        let n = st.next_id.fetch_add(1, Ordering::Relaxed);
        match self {
            Kind::Completion => format!("cmpl-{n}"),
            Kind::Chat => format!("chatcmpl-{n}"),
        }
    }

    /// The `logprobs` of a chunk about one token, in the endpoint's own format.
    fn logprobs(self, token: &str, logprob: f32, top: &[(String, f32)]) -> Value {
        match self {
            Kind::Chat => json!({"content": [{
                "token": token, "logprob": logprob, "bytes": null,
                "top_logprobs": top.iter()
                    .map(|(t, l)| json!({"token": t, "logprob": l, "bytes": null}))
                    .collect::<Vec<_>>(),
            }]}),
            Kind::Completion => json!({
                "tokens": [token], "token_logprobs": [logprob],
                "top_logprobs": [top.iter().map(|(t, l)| (t.clone(), json!(l)))
                    .collect::<serde_json::Map<_, _>>()],
            }),
        }
    }

    fn chunk(self, id: &str, model: &str, text: Option<&str>, finish: Option<&str>) -> Value {
        let created = unix_now();
        match self {
            Kind::Completion => json!({
                "id": id, "object": "text_completion", "created": created, "model": model,
                "choices": [{"index": 0, "text": text.unwrap_or(""), "logprobs": null,
                             "finish_reason": finish}],
            }),
            Kind::Chat => {
                let delta = match text {
                    Some(t) => json!({"content": t}),
                    None if finish.is_none() => json!({"role": "assistant", "content": ""}),
                    None => json!({}),
                };
                json!({
                    "id": id, "object": "chat.completion.chunk", "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                })
            }
        }
    }

    fn full(
        self,
        id: &str,
        model: &str,
        text: String,
        finish: &str,
        u: Usage,
        t: Timings,
    ) -> Value {
        let created = unix_now();
        let choice = match self {
            Kind::Completion => json!({"index": 0, "text": text, "logprobs": null,
                                       "finish_reason": finish}),
            Kind::Chat => json!({"index": 0, "message": {"role": "assistant", "content": text},
                                 "finish_reason": finish}),
        };
        let object = match self {
            Kind::Completion => "text_completion",
            Kind::Chat => "chat.completion",
        };
        json!({
            "id": id, "object": object, "created": created, "model": model,
            "choices": [choice], "usage": u, "timings": t,
        })
    }
}

/// Which endpoint of the local model a routed request may run on.
#[derive(Clone, Copy)]
enum LocalKind {
    Completion,
    Chat,
    Embeddings,
    Rerank,
    None,
}

async fn routed(
    st: Arc<AppState>,
    kind: LocalKind,
    path: String,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    let r = st.router.clone().expect("routed handlers need a router");
    let local = |b: axum::body::Bytes| {
        let st = st.clone();
        async move {
            let res = match kind {
                LocalKind::Completion => match serde_json::from_slice(&b) {
                    Ok(req) => completions(State(st), JsonBody(req)).await,
                    Err(e) => Err(ApiError::bad(format!("bad JSON body: {e}"))),
                },
                LocalKind::Chat => match serde_json::from_slice(&b) {
                    Ok(req) => chat_completions(State(st), JsonBody(req)).await,
                    Err(e) => Err(ApiError::bad(format!("bad JSON body: {e}"))),
                },
                LocalKind::Embeddings => match serde_json::from_slice(&b) {
                    Ok(req) => embed::embeddings(State(st), JsonBody(req)).await,
                    Err(e) => Err(ApiError::bad(format!("bad JSON body: {e}"))),
                },
                LocalKind::Rerank => match serde_json::from_slice(&b) {
                    Ok(req) => embed::rerank(State(st), JsonBody(req)).await,
                    Err(e) => Err(ApiError::bad(format!("bad JSON body: {e}"))),
                },
                LocalKind::None => {
                    Err(ApiError(StatusCode::NOT_FOUND, "not served locally".into()))
                }
            };
            res.unwrap_or_else(IntoResponse::into_response)
        }
    };
    r.handle(&axum::http::Method::POST, &path, &headers, body, local)
        .await
}

async fn routed_completions(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    routed(
        st,
        LocalKind::Completion,
        "/v1/completions".into(),
        headers,
        body,
    )
    .await
}

async fn routed_chat(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    routed(
        st,
        LocalKind::Chat,
        "/v1/chat/completions".into(),
        headers,
        body,
    )
    .await
}

/// Any other `/v1/*` POST (embeddings, …) goes to an upstream.
async fn routed_other(State(st): State<Arc<AppState>>, req: HttpRequest) -> Response {
    let (parts, body) = req.into_parts();
    let path = parts.uri.path().to_string();
    let Ok(body) = axum::body::to_bytes(body, 32 << 20).await else {
        return ApiError::bad("body too large").into_response();
    };
    let kind = match path.as_str() {
        "/v1/embeddings" => LocalKind::Embeddings,
        "/v1/rerank" | "/rerank" => LocalKind::Rerank,
        _ => LocalKind::None,
    };
    routed(st, kind, path, parts.headers, body).await
}

async fn completions(
    State(st): State<Arc<AppState>>,
    JsonBody(r): JsonBody<CompletionRequest>,
) -> Result<Response, ApiError> {
    let p = r
        .fields
        .params(st.tokenizer.n_vocab())
        .map_err(ApiError::bad)?;
    let prompt = match r.prompt {
        Prompt::Tokens(t) => t,
        Prompt::Text(s) => st.tokenizer.encode(&s, true, true),
        Prompt::Texts(v) if v.len() == 1 => st.tokenizer.encode(&v[0], true, true),
        Prompt::Texts(_) => return Err(ApiError::bad("only one prompt per request")),
    };
    respond(
        st,
        Kind::Completion,
        prompt,
        Vec::new(),
        Think::off(),
        false,
        p,
    )
    .await
}

async fn chat_completions(
    State(st): State<Arc<AppState>>,
    JsonBody(r): JsonBody<ChatRequest>,
) -> Result<Response, ApiError> {
    let mut p = r
        .fields
        .params(st.tokenizer.n_vocab())
        .map_err(ApiError::bad)?;
    let mut messages = r.messages;
    let refs = vision::extract_images(&mut messages).map_err(ApiError::bad)?;
    let mut images = Vec::with_capacity(refs.len());
    for r in refs {
        images.push(match r {
            vision::ImageRef::Data(b) => b,
            vision::ImageRef::Url(u) if st.remote_media => {
                vision::fetch(&u, false).await.map_err(ApiError::bad)?
            }
            vision::ImageRef::Url(_) => {
                return Err(ApiError::bad(
                    "http:// image URLs are not fetched (start the server with --allow-remote-media), send a data: URL",
                ));
            }
        });
    }
    toolcalls::normalize_tool_arguments(&mut messages);
    let encoded = if images.is_empty() {
        Vec::new()
    } else {
        let Some(enc) = st.vision.clone() else {
            return Err(ApiError::bad(
                "this server has no vision model (start it with --mmproj)",
            ));
        };
        // One at a time: the encoder uses every core.
        tokio::task::spawn_blocking(move || {
            images
                .iter()
                .map(|b| enc.encode(b))
                .collect::<Result<Vec<_>, _>>()
        })
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| ApiError::bad(format!("image: {e}")))?
    };
    let Some(ct) = &st.chat else {
        return Err(ApiError::bad("the model has no chat template"));
    };
    messages::normalize(&mut messages, ct.source());
    let d = &st.chat_defaults;
    let format = match r.reasoning_format.as_deref() {
        Some(f) => f.parse().map_err(ApiError::bad)?,
        None => d.format,
    };
    let budget = match r.reasoning_budget {
        Some(b) => reasoning::budget_from(b),
        None => d.budget,
    };
    let mut vars = json!({"messages": messages, "add_generation_prompt": true});
    let choice =
        toolcalls::ToolChoice::from_value(r.tool_choice.as_ref()).map_err(ApiError::bad)?;
    // `tool_choice: "none"`: the model is not told about the tools and nothing is parsed as a call.
    let tools = r.tools.filter(|_| choice != toolcalls::ToolChoice::None);
    let has_tools = tools.is_some();
    let dialect = d.tool_dialect.resolve(ct.source(), "");
    if let Some(g) = toolcalls::tool_grammar(
        dialect,
        tools.as_ref(),
        &choice,
        r.parallel_tool_calls.unwrap_or(true),
    )
    .map_err(ApiError::bad)?
    {
        if p.grammar.is_some() {
            return Err(ApiError::bad(
                "tool_choice \"required\" or a named function cannot be combined with response_format, json_schema or grammar",
            ));
        }
        p.grammar = Some(g);
    }
    if let Some(t) = tools {
        vars["tools"] = t;
    }
    for (k, v) in &d.kwargs {
        vars[k] = v.clone();
    }
    if budget == Some(0) {
        vars["enable_thinking"] = false.into();
    }
    if let Some(e) = &r.reasoning_effort {
        vars["reasoning_effort"] = reasoning::effort_alias(e).into();
    }
    // Constrained output starts at the first token: with the thinking block open the grammar
    // would apply to the thoughts. Unless the request says how to think, it does not.
    if p.grammar.is_some()
        && r.enable_thinking.is_none()
        && r.reasoning_effort.is_none()
        && !r.chat_template_kwargs.as_ref().is_some_and(|k| {
            k.contains_key("enable_thinking") || k.contains_key("reasoning_effort")
        })
    {
        vars["enable_thinking"] = false.into();
    }
    if let Some(b) = r.enable_thinking {
        vars["enable_thinking"] = b.into();
    }
    for (k, v) in r.chat_template_kwargs.into_iter().flatten() {
        vars[k] = v;
    }
    let text = ct
        .render(&vars)
        .map_err(|e| ApiError::bad(format!("chat template: {e}")))?;
    let tags = think_tags(Some(ct));
    let open = reasoning::prompt_opens_thinking(&text, tags);
    let think = Think {
        open,
        split: format == reasoning::ReasoningFormat::Deepseek,
        // A budget only bounds a block that is open; with 0 the template closed it.
        budget: budget.filter(|&b| b > 0 && open),
        message: d.budget_message.clone(),
    };
    let mut prompt = st.tokenizer.encode(&text, true, true);
    let mut media = Vec::new();
    if !encoded.is_empty() {
        let pad = st
            .tokenizer
            .token_id("<|image_pad|>")
            .or_else(|| st.tokenizer.token_id("<|unused_200054|>"))
            .or_else(|| st.tokenizer.token_id("<image>"))
            .or_else(|| st.tokenizer.token_id("[IMG]"))
            .ok_or_else(|| ApiError::bad("the model has no image placeholder token"))?;
        let counts: Vec<usize> = encoded.iter().map(|e| e.gh * e.gw).collect();
        let (tokens, starts) = vision::expand_pads(&prompt, pad, &counts).map_err(ApiError::bad)?;
        prompt = tokens;
        media = encoded
            .into_iter()
            .zip(starts)
            .map(|(e, start)| rustico_engine::scheduler::Media {
                start,
                gh: e.gh,
                gw: e.gw,
                embeds: Arc::new(e.embeds),
                hash: e.hash,
            })
            .collect();
    }
    respond(st, Kind::Chat, prompt, media, think, has_tools, p).await
}

async fn respond(
    st: Arc<AppState>,
    kind: Kind,
    prompt: Vec<u32>,
    media: Vec<rustico_engine::scheduler::Media>,
    think: Think,
    // The request carried `tools`: parse the model's native call syntax out of the answer.
    tools: bool,
    p: GenParams,
) -> Result<Response, ApiError> {
    let mut rx = start(&st, prompt, media, &think, &p, kind.name()).await?;
    let tags = think_tags(st.chat.as_ref());
    let mut splitter = (think.split && kind == Kind::Chat)
        .then(|| reasoning::Splitter::new(think.open).with_tags(tags));
    let is_inkling = st
        .chat
        .as_ref()
        .is_some_and(|c| c.source().contains("<|content_invoke_tool_json|>"));
    let mut tool_parser = if tools && kind == Kind::Chat {
        let d = st
            .chat_defaults
            .tool_dialect
            .resolve(st.chat.as_ref().map_or("", |c| c.source()), "");
        Some(toolcalls::Parser::with_dialect(d))
    } else if is_inkling && kind == Kind::Chat {
        Some(toolcalls::Parser::inkling2_strip())
    } else {
        None
    };
    let mut calls: Vec<(String, String)> = Vec::new();
    let id = kind.id(&st);
    let model = st.cfg.model_name.clone();
    if !p.stream {
        let mut text = String::new();
        let mut thinking = String::new();
        while let Some(piece) = rx.recv().await {
            match piece {
                Piece::Text(t) => {
                    let parts = match &mut splitter {
                        Some(sp) => sp.push(&t),
                        None => vec![(reasoning::Part::Content, t)],
                    };
                    route(
                        parts,
                        &mut thinking,
                        &mut text,
                        &mut calls,
                        &mut tool_parser,
                    );
                }
                Piece::Probs { .. } => {}
                Piece::Done {
                    reason,
                    usage,
                    timings,
                } => {
                    if let Some(sp) = &mut splitter {
                        route(
                            sp.finish(),
                            &mut thinking,
                            &mut text,
                            &mut calls,
                            &mut tool_parser,
                        );
                    }
                    if let Some(tp) = &mut tool_parser {
                        tool_events(tp.finish(), &mut text, &mut calls);
                    }
                    let reason = if calls.is_empty() {
                        reason
                    } else {
                        "tool_calls"
                    };
                    let mut v = kind.full(&id, &model, text, reason, usage, timings);
                    if !calls.is_empty() {
                        v["choices"][0]["message"]["tool_calls"] =
                            toolcalls::tool_calls(calls).into();
                    }
                    if splitter.is_some() && !thinking.is_empty() {
                        v["choices"][0]["message"]["reasoning_content"] = thinking.trim().into();
                    }
                    return Ok(Json(v).into_response());
                }
                Piece::Error(e) => {
                    return Err(ApiError(StatusCode::INTERNAL_SERVER_ERROR, e));
                }
            }
        }
        return Err(ApiError(
            StatusCode::INTERNAL_SERVER_ERROR,
            "generation ended without a result".into(),
        ));
    }

    // Streaming: a task turns pieces into SSE events; if the client leaves, `out` is dropped,
    // the task stops, `rx` is dropped and the reader cancels the request.
    let (out, events) = unbounded_channel::<Result<SseEvent, Infallible>>();
    let include_usage = p.include_usage;
    tokio::spawn(async move {
        let send = |v: Value| {
            out.send(Ok(SseEvent::default().data(v.to_string())))
                .is_ok()
        };
        if kind == Kind::Chat && !send(kind.chunk(&id, &model, None, None)) {
            return;
        }
        while let Some(piece) = rx.recv().await {
            match piece {
                Piece::Text(t) => {
                    let parts = match &mut splitter {
                        Some(sp) => sp.push(&t),
                        None => vec![(reasoning::Part::Content, t)],
                    };
                    for (part, t) in parts {
                        if part == reasoning::Part::Reasoning {
                            let mut c = kind.chunk(&id, &model, Some(&t), None);
                            c["choices"][0]["delta"] = json!({"reasoning_content": t});
                            if !send(c) {
                                return;
                            }
                        } else if let Some(tp) = &mut tool_parser {
                            for ev in tp.push(&t) {
                                if !emit_one(&send, kind, &id, &model, ev, &mut calls) {
                                    return;
                                }
                            }
                        } else {
                            let c = kind.chunk(&id, &model, Some(&t), None);
                            if !send(c) {
                                return;
                            }
                        }
                    }
                }
                Piece::Probs {
                    token,
                    logprob,
                    top,
                } => {
                    let mut c = kind.chunk(&id, &model, None, None);
                    c["choices"][0]["logprobs"] = kind.logprobs(&token, logprob, &top);
                    if kind == Kind::Chat {
                        c["choices"][0]["delta"] = json!({});
                    }
                    if !send(c) {
                        return;
                    }
                }
                Piece::Done {
                    reason,
                    usage,
                    timings,
                } => {
                    let parts = splitter.as_mut().map(|s| s.finish()).unwrap_or_default();
                    for (part, t) in parts {
                        if part == reasoning::Part::Reasoning {
                            let mut c = kind.chunk(&id, &model, Some(&t), None);
                            c["choices"][0]["delta"] = json!({"reasoning_content": t});
                            if !send(c) {
                                return;
                            }
                        } else if let Some(tp) = &mut tool_parser {
                            for ev in tp.push(&t) {
                                if !emit_one(&send, kind, &id, &model, ev, &mut calls) {
                                    return;
                                }
                            }
                        } else {
                            let c = kind.chunk(&id, &model, Some(&t), None);
                            if !send(c) {
                                return;
                            }
                        }
                    }
                    if let Some(tp) = &mut tool_parser {
                        for ev in tp.finish() {
                            if !emit_one(&send, kind, &id, &model, ev, &mut calls) {
                                return;
                            }
                        }
                    }
                    let reason = if calls.is_empty() {
                        reason
                    } else {
                        "tool_calls"
                    };
                    let mut last = kind.chunk(&id, &model, None, Some(reason));
                    last["timings"] = json!(timings);
                    if !send(last) {
                        return;
                    }
                    if include_usage {
                        let mut u = kind.chunk(&id, &model, None, None);
                        u["choices"] = json!([]);
                        u["usage"] = json!(usage);
                        if !send(u) {
                            return;
                        }
                    }
                    break;
                }
                Piece::Error(e) => {
                    send(json!({"error": {"message": e, "type": "server_error"}}));
                    break;
                }
            }
        }
        let _ = out.send(Ok(SseEvent::default().data("[DONE]")));
    });
    Ok(Sse::new(UnboundedReceiverStream::new(events))
        .keep_alive(KeepAlive::default())
        .into_response())
}

/// Picks the thinking open/close tags from the model's chat template.
fn think_tags(chat: Option<&ChatTemplate>) -> reasoning::Tags {
    match chat {
        Some(c) if c.mistral() => reasoning::MISTRAL_THINK,
        Some(c) if c.source().contains("<|content_thinking|>") => reasoning::INKLING_THINK,
        _ => reasoning::THINK,
    }
}

/// Routes think-split parts into the accumulators, through the tool parser when there is one.
fn route(
    parts: Vec<(reasoning::Part, String)>,
    thinking: &mut String,
    text: &mut String,
    calls: &mut Vec<(String, String)>,
    tp: &mut Option<toolcalls::Parser>,
) {
    for (part, s) in parts {
        match part {
            reasoning::Part::Reasoning => thinking.push_str(&s),
            reasoning::Part::Content => match tp {
                Some(p) => tool_events(p.push(&s), text, calls),
                None => text.push_str(&s),
            },
        }
    }
}

/// Routes tool-parser events into the accumulators (non-streaming path).
fn tool_events(ves: Vec<toolcalls::Event>, text: &mut String, calls: &mut Vec<(String, String)>) {
    for ev in ves {
        match ev {
            toolcalls::Event::Content(c) => text.push_str(&c),
            toolcalls::Event::Call { name, arguments } => calls.push((name, arguments)),
        }
    }
}

/// Emits one tool-parser event as an SSE chunk (streaming path). `false` = the client is gone.
fn emit_one(
    send: &dyn Fn(Value) -> bool,
    kind: Kind,
    id: &str,
    model: &str,
    ev: toolcalls::Event,
    calls: &mut Vec<(String, String)>,
) -> bool {
    match ev {
        toolcalls::Event::Content(c) => send(kind.chunk(id, model, Some(&c), None)),
        toolcalls::Event::Call { name, arguments } => {
            calls.push((name.clone(), arguments.clone()));
            let tc = toolcalls::delta_call(calls.len() - 1, &name, &arguments);
            let mut ch = kind.chunk(id, model, None, None);
            ch["choices"][0]["delta"] = json!({"tool_calls": [tc]});
            send(ch)
        }
    }
}

#[cfg(test)]
mod client_compat;
#[cfg(test)]
mod tests;

//! Several models in one process (M19, P3.2; `docs/adr/ADR-008-model-manager.it.md`).
//!
//! Each model keeps its own [`AppState`] and [`ModelControl`](crate::lifecycle::ModelControl),
//! exactly as the single-model server has them; this module only sits on top:
//!
//! - [`Registry`] maps every name (id, alias, route) to an [`Entry`], reads the `model` of a
//!   request, waits for that model to be loaded and hands the request to its own router;
//! - [`SwapGroup`] lets one model of a group hold the device at a time: a supervisor takes the
//!   group's token before loading, and an arbiter thread makes the holder drain and unload when
//!   another model of the group is waiting (first come, first served).
//!
//! Loading itself is the supervisor's job (in `rustico-cli`); nothing here touches the engine.

use std::collections::{BTreeMap, HashMap};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::extract::{Request as HttpRequest, State};
use axum::http::{HeaderMap, Method, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use rustico_engine::scheduler::Client;
use serde_json::{Value, json};
use tower::ServiceExt;

use crate::AppState;
use crate::lifecycle::{ModelControl, ModelState};

/// How long a request waits for its model to be loaded (a swap included).
const LOAD_WAIT: Duration = Duration::from_secs(300);
/// Largest request body read to find its `model` (images travel inside it).
const MAX_BODY: usize = 256 << 20;

/// Request defaults of a route: applied only where the request does not say otherwise.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RouteDefaults {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub enable_thinking: Option<bool>,
    pub system_prompt: Option<String>,
}

impl RouteDefaults {
    /// Fills in what `body` leaves out. `path` tells which API the body belongs to.
    pub fn apply(&self, path: &str, body: &mut Value) {
        let Some(o) = body.as_object_mut() else {
            return;
        };
        let missing =
            |o: &serde_json::Map<String, Value>, k: &str| o.get(k).is_none_or(Value::is_null);
        if let Some(t) = self.temperature
            && missing(o, "temperature")
        {
            o.insert("temperature".into(), json!(t));
        }
        if let Some(p) = self.top_p
            && missing(o, "top_p")
        {
            o.insert("top_p".into(), json!(p));
        }
        let chat = path.ends_with("/chat/completions");
        let messages = path.ends_with("/v1/messages");
        if chat
            && let Some(t) = self.enable_thinking
            && missing(o, "enable_thinking")
            && !o
                .get("chat_template_kwargs")
                .is_some_and(|k| k.get("enable_thinking").is_some())
        {
            o.insert("enable_thinking".into(), json!(t));
        }
        if let Some(s) = &self.system_prompt {
            if chat {
                if let Some(Value::Array(m)) = o.get_mut("messages")
                    && !m
                        .iter()
                        .any(|x| matches!(x["role"].as_str(), Some("system" | "developer")))
                {
                    m.insert(0, json!({"role": "system", "content": s}));
                }
            } else if messages && missing(o, "system") {
                o.insert("system".into(), json!(s));
            }
        }
    }
}

struct GroupInner {
    holder: Option<usize>,
    /// Supervisors waiting for the token, oldest first.
    waiting: Vec<usize>,
    stopped: bool,
}

/// The models that cannot be loaded together: one holds the token while it is loaded.
pub struct SwapGroup {
    pub name: String,
    inner: Mutex<GroupInner>,
    cv: Condvar,
    /// How long the holder gets to finish its requests before they are cancelled.
    drain: Duration,
}

impl SwapGroup {
    pub fn new(name: &str, drain: Duration) -> Arc<Self> {
        Arc::new(Self {
            name: name.to_string(),
            inner: Mutex::new(GroupInner {
                holder: None,
                waiting: Vec::new(),
                stopped: false,
            }),
            cv: Condvar::new(),
            drain,
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, GroupInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Supervisor of model `idx`: blocks until the token is free and this model is the oldest
    /// waiter. False when the group is stopping.
    pub fn acquire(&self, idx: usize) -> bool {
        let mut g = self.lock();
        if !g.waiting.contains(&idx) {
            g.waiting.push(idx);
        }
        self.cv.notify_all();
        loop {
            if g.stopped {
                g.waiting.retain(|&i| i != idx);
                return false;
            }
            if g.holder.is_none() && g.waiting.first() == Some(&idx) {
                g.waiting.remove(0);
                g.holder = Some(idx);
                self.cv.notify_all();
                return true;
            }
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Supervisor: the model is gone from the device.
    pub fn release(&self, idx: usize) {
        let mut g = self.lock();
        if g.holder == Some(idx) {
            g.holder = None;
        }
        self.cv.notify_all();
    }

    pub fn holder(&self) -> Option<usize> {
        self.lock().holder
    }

    pub fn stop(&self) {
        self.lock().stopped = true;
        self.cv.notify_all();
    }

    /// Blocks until a model other than the holder waits; returns the holder to evict.
    fn next_eviction(&self) -> Option<usize> {
        let mut g = self.lock();
        loop {
            if g.stopped {
                return None;
            }
            if let Some(h) = g.holder
                && g.waiting.iter().any(|&w| w != h)
            {
                return Some(h);
            }
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
}

struct Published {
    state: Arc<AppState>,
    app: Router,
}

/// One model: its control, its client (kept between loads) and, while loaded, its router.
pub struct Entry {
    pub id: String,
    pub aliases: Vec<String>,
    pub group: Option<Arc<SwapGroup>>,
    pub pinned: bool,
    /// Position in the registry (the identity the group uses).
    pub idx: usize,
    pub control: Arc<ModelControl>,
    pub client: Client,
    published: RwLock<Option<Published>>,
}

impl Entry {
    /// An entry that starts unloaded; the supervisor loads it when asked (or at start-up, for a
    /// pinned model).
    pub fn new(
        idx: usize,
        id: &str,
        aliases: Vec<String>,
        group: Option<Arc<SwapGroup>>,
        pinned: bool,
        idle_unload: Option<Duration>,
        max_queue: usize,
    ) -> Arc<Self> {
        let control = Arc::new(ModelControl::managed(idle_unload));
        control.set_state(ModelState::Unloaded);
        Arc::new(Self {
            id: id.to_string(),
            aliases,
            group,
            pinned,
            idx,
            control,
            client: Client::detached(max_queue),
            published: RwLock::new(None),
        })
    }

    /// Supervisor: the model is up; its handlers start answering. `state` has to use this
    /// entry's `control` and `client`.
    pub fn publish(&self, state: Arc<AppState>) {
        let app = crate::router(state.clone());
        *self.published.write().unwrap_or_else(|e| e.into_inner()) = Some(Published { state, app });
    }

    /// Supervisor: the model is going away.
    pub fn unpublish(&self) {
        *self.published.write().unwrap_or_else(|e| e.into_inner()) = None;
    }

    pub fn app(&self) -> Option<Router> {
        self.published
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|p| p.app.clone())
    }

    pub fn state(&self) -> Option<Arc<AppState>> {
        self.published
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|p| p.state.clone())
    }

    /// Blocking: makes sure the model is loaded, which may mean waiting for another model of its
    /// group to leave. A group held by a pinned model is refused at once.
    pub fn ensure_loaded(
        &self,
        timeout: Duration,
        entries: &[Arc<Entry>],
    ) -> Result<(), (StatusCode, String)> {
        self.check_group(entries)?;
        self.control
            .ensure_loaded(timeout)
            .map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, e))
    }

    /// A group held by a pinned model other than this one cannot be taken.
    pub fn check_group(&self, entries: &[Arc<Entry>]) -> Result<(), (StatusCode, String)> {
        if self.control.state() != ModelState::Loaded
            && let Some(g) = &self.group
            && let Some(h) = g.holder()
            && h != self.idx
            && entries[h].pinned
        {
            return Err((
                StatusCode::CONFLICT,
                format!(
                    "the device of group {} is held by the pinned model {}",
                    g.name, entries[h].id
                ),
            ));
        }
        Ok(())
    }

    fn card(&self, name: &str, created: u64) -> Value {
        match self.state() {
            Some(s) => {
                let mut c = crate::model_card(&s);
                c["id"] = json!(name);
                c["name"] = json!(name);
                c
            }
            None => json!({
                "id": name, "name": name, "object": "model", "created": created,
                "owned_by": "rustico", "status": self.control.state().name(),
            }),
        }
    }
}

#[derive(Clone)]
struct Target {
    entry: usize,
    defaults: Option<RouteDefaults>,
}

/// What a hot reload of the configuration changed: the routes (names with defaults) are
/// replaced; `notes` says what could not be applied without a restart.
pub struct Reload {
    pub routes: Vec<(String, usize, RouteDefaults)>,
    pub notes: Vec<String>,
}

/// Provided by the program that owns the configuration file.
pub struct Hooks {
    /// Re-reads the configuration.
    pub reload: Box<dyn Fn() -> Result<Reload, String> + Send + Sync>,
    /// `(group, total bytes, free bytes)` of the devices the groups use, for the models page.
    pub memory: Box<dyn Fn() -> Vec<(String, u64, u64)> + Send + Sync>,
}

pub struct Registry {
    pub entries: Vec<Arc<Entry>>,
    names: RwLock<BTreeMap<String, Target>>,
    pub api_key: Option<String>,
    cors: Vec<String>,
    last_used: AtomicUsize,
    created: u64,
    hooks: std::sync::OnceLock<Hooks>,
}

impl Registry {
    /// `routes`: `(name, entry index, defaults)` for the routes; ids and aliases come from the
    /// entries.
    pub fn new(
        entries: Vec<Arc<Entry>>,
        routes: Vec<(String, usize, RouteDefaults)>,
        api_key: Option<String>,
        cors: Vec<String>,
    ) -> Arc<Self> {
        let names = build_names(&entries, routes);
        Arc::new(Self {
            entries,
            names: RwLock::new(names),
            api_key,
            cors,
            last_used: AtomicUsize::new(0),
            created: crate::unix_now(),
            hooks: std::sync::OnceLock::new(),
        })
    }

    /// Lets the registry reload the configuration and report device memory (once).
    pub fn set_hooks(&self, hooks: Hooks) {
        let _ = self.hooks.set(hooks);
    }

    /// Re-reads the configuration and replaces the routes. Returns the notes of what needs a
    /// restart.
    pub fn reload(&self) -> Result<Vec<String>, String> {
        let h = self
            .hooks
            .get()
            .ok_or_else(|| "this server has no configuration file".to_string())?;
        let r = (h.reload)()?;
        let names = build_names(&self.entries, r.routes);
        *self.names.write().unwrap_or_else(|e| e.into_inner()) = names;
        Ok(r.notes)
    }

    /// Starts the arbiter of every swap group: when a model waits for a group another holds,
    /// the holder stops taking requests, finishes the ones in flight (up to the group's drain
    /// time, then cancels them) and shuts its scheduler down.
    pub fn start_arbiters(self: &Arc<Self>) {
        let mut seen: Vec<Arc<SwapGroup>> = Vec::new();
        for e in &self.entries {
            if let Some(g) = &e.group
                && !seen.iter().any(|s| Arc::ptr_eq(s, g))
            {
                seen.push(g.clone());
            }
        }
        for g in seen {
            let reg = self.clone();
            std::thread::spawn(move || {
                while let Some(h) = g.next_eviction() {
                    reg.evict(&g, h);
                }
            });
        }
    }

    fn evict(&self, g: &SwapGroup, idx: usize) {
        let e = &self.entries[idx];
        // The holder may still be loading: it can only be asked to leave once it is up.
        loop {
            match e.control.state() {
                ModelState::Loaded => break,
                _ if g.holder() != Some(idx) => return,
                _ => std::thread::sleep(Duration::from_millis(20)),
            }
            if g.lock().stopped {
                return;
            }
        }
        if !e.control.begin_unload() {
            return;
        }
        eprintln!("group {}: unloading {} to make room", g.name, e.id);
        let t0 = Instant::now();
        loop {
            let l = e.client.telemetry().load;
            if l.queued + l.prefilling + l.decoding == 0 {
                break;
            }
            if t0.elapsed() >= g.drain {
                let n = e.state().map_or(0, |s| s.requests.cancel_all());
                eprintln!(
                    "group {}: {} request(s) of {} still running after {:.0} s: cancelled",
                    g.name,
                    n,
                    e.id,
                    g.drain.as_secs_f64()
                );
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        e.client.shutdown();
    }

    /// The model that answers requests which name none: the last one used, else any loaded.
    fn default_entry(&self) -> usize {
        let last = self.last_used.load(Ordering::Relaxed);
        if self.entries[last].app().is_some() {
            return last;
        }
        self.entries
            .iter()
            .position(|e| e.app().is_some())
            .unwrap_or(last)
    }

    fn resolve(&self, name: &str) -> Option<(Arc<Entry>, Option<RouteDefaults>)> {
        self.names
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(name)
            .map(|t| (self.entries[t.entry].clone(), t.defaults.clone()))
    }

    /// The HTTP application.
    pub fn app(self: &Arc<Self>) -> Router {
        Router::new()
            .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
            .route("/v1/models", get(models))
            .route("/api/models", get(api_models))
            .route("/api/models/load", post(model_load))
            .route("/api/models/unload", post(model_unload))
            .route("/api/config/reload", post(config_reload))
            .route("/models", get(models_page))
            .route("/ui", get(dashboard_page))
            .route("/ui/", get(dashboard_page))
            .route("/ui/{*file}", get(ui_file))
            .fallback(dispatch)
            .route_layer(middleware::from_fn_with_state(self.clone(), auth))
            .layer(middleware::from_fn_with_state(self.clone(), cors))
            .with_state(self.clone())
    }

    /// Stops the supervisors and the arbiters (the server is going down).
    pub fn quit(&self) {
        for e in &self.entries {
            e.control.quit();
            e.client.shutdown();
            if let Some(g) = &e.group {
                g.stop();
            }
        }
    }
}

fn error(code: StatusCode, msg: &str) -> Response {
    let kind = if code.is_server_error() {
        "server_error"
    } else {
        "invalid_request_error"
    };
    (
        code,
        Json(json!({"error": {"message": msg, "type": kind, "code": code.as_u16()}})),
    )
        .into_response()
}

async fn auth(
    State(reg): State<Arc<Registry>>,
    headers: HeaderMap,
    req: HttpRequest,
    next: Next,
) -> Response {
    if let Some(key) = &reg.api_key
        && req.uri().path() != "/health"
    {
        let given = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .or_else(|| headers.get("x-api-key").and_then(|v| v.to_str().ok()));
        if given != Some(key.as_str()) {
            return error(StatusCode::UNAUTHORIZED, "invalid API key");
        }
    }
    next.run(req).await
}

async fn cors(State(reg): State<Arc<Registry>>, req: HttpRequest, next: Next) -> Response {
    crate::cors_with(&reg.cors, req, next).await
}

fn build_names(
    entries: &[Arc<Entry>],
    routes: Vec<(String, usize, RouteDefaults)>,
) -> BTreeMap<String, Target> {
    let mut names = BTreeMap::new();
    for (i, e) in entries.iter().enumerate() {
        for n in std::iter::once(&e.id).chain(&e.aliases) {
            names.insert(
                n.clone(),
                Target {
                    entry: i,
                    defaults: None,
                },
            );
        }
    }
    for (n, i, d) in routes {
        names.insert(
            n,
            Target {
                entry: i,
                defaults: Some(d),
            },
        );
    }
    names
}

async fn models(State(reg): State<Arc<Registry>>) -> Json<Value> {
    let names: Vec<(String, usize)> = reg
        .names
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|(n, t)| (n.clone(), t.entry))
        .collect();
    let data: Vec<Value> = names
        .iter()
        .map(|(n, i)| reg.entries[*i].card(n, reg.created))
        .collect();
    Json(json!({"object": "list", "data": data}))
}

async fn api_models(State(reg): State<Arc<Registry>>) -> Json<Value> {
    let data: Vec<Value> = reg
        .entries
        .iter()
        .map(|e| {
            json!({
                "id": e.id,
                "aliases": e.aliases,
                "group": e.group.as_ref().map(|g| g.name.clone()),
                "pinned": e.pinned,
                "status": e.control.status(),
            })
        })
        .collect();
    let mut seen: Vec<&Arc<SwapGroup>> = Vec::new();
    for e in &reg.entries {
        if let Some(g) = &e.group
            && !seen.iter().any(|s| Arc::ptr_eq(s, g))
        {
            seen.push(g);
        }
    }
    let memory = reg.hooks.get().map(|h| (h.memory)()).unwrap_or_default();
    let groups: Vec<Value> = seen
        .iter()
        .map(|g| {
            let mem = memory.iter().find(|m| m.0 == g.name);
            json!({
                "name": g.name,
                "holder": g.holder().map(|i| reg.entries[i].id.clone()),
                "total_bytes": mem.map(|m| m.1),
                "free_bytes": mem.map(|m| m.2),
            })
        })
        .collect();
    Json(json!({"object": "list", "data": data, "groups": groups}))
}

/// Names the model of a `load`/`unload` body (`{"model": "..."}`).
fn named_entry(reg: &Registry, body: &Value) -> Result<Arc<Entry>, Response> {
    let Some(n) = body["model"].as_str() else {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "the body needs {\"model\": \"...\"}",
        ));
    };
    reg.resolve(n)
        .map(|(e, _)| e)
        .ok_or_else(|| error(StatusCode::NOT_FOUND, &format!("model {n:?} not found")))
}

fn status_of(e: &Entry) -> Json<Value> {
    let mut s = e.control.status();
    s["id"] = json!(e.id);
    Json(s)
}

/// `POST /api/models/load` `{"model": ...}`: asks for the model to be loaded (answers at once;
/// `GET /api/models` shows the state). A model of a swap group makes the group's other model
/// leave first.
async fn model_load(State(reg): State<Arc<Registry>>, Json(body): Json<Value>) -> Response {
    let e = match named_entry(&reg, &body) {
        Ok(e) => e,
        Err(r) => return r,
    };
    if let Err((code, msg)) = e.check_group(&reg.entries) {
        return error(code, &msg);
    }
    e.control.request_load();
    status_of(&e).into_response()
}

/// `POST /api/models/unload` `{"model": ...}`: cancels what the model is running and frees its
/// memory.
async fn model_unload(State(reg): State<Arc<Registry>>, Json(body): Json<Value>) -> Response {
    let e = match named_entry(&reg, &body) {
        Ok(e) => e,
        Err(r) => return r,
    };
    unload(&e).await
}

async fn unload(e: &Entry) -> Response {
    if !e.control.can_unload() {
        return error(StatusCode::CONFLICT, "this model is not managed");
    }
    let cancelled = e.state().map_or(0, |s| s.requests.cancel_all());
    if e.control.begin_unload() {
        e.client.shutdown();
    }
    let mut s = e.control.status();
    s["id"] = json!(e.id);
    s["cancelled"] = json!(cancelled);
    Json(s).into_response()
}

/// `POST /api/config/reload`: re-reads `models.yaml` and applies the routes; says what needs a
/// restart (models added, removed or with other options).
async fn config_reload(State(reg): State<Arc<Registry>>) -> Response {
    let r = reg.clone();
    match tokio::task::spawn_blocking(move || r.reload()).await {
        Ok(Ok(notes)) => Json(json!({"reloaded": true, "restart_needed": notes})).into_response(),
        Ok(Err(e)) => error(StatusCode::UNPROCESSABLE_ENTITY, &e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

async fn dashboard_page() -> Response {
    crate::ui::asset_response("index.html")
}

async fn models_page() -> Response {
    crate::ui::asset_response("models.html")
}

async fn ui_file(axum::extract::Path(name): axum::extract::Path<String>) -> Response {
    crate::ui::asset_response(&name)
}

/// Paths that are answered by a model without it having to be loaded first by this request.
fn loads_the_model(path: &str) -> bool {
    path.starts_with("/v1/") || matches!(path, "/rerank" | "/tokenize" | "/detokenize")
}

async fn dispatch(State(reg): State<Arc<Registry>>, req: HttpRequest) -> Response {
    let (mut parts, body) = req.into_parts();
    let path = parts.uri.path().to_string();
    let post = parts.method == Method::POST;
    let mut bytes = Bytes::new();
    let mut json_body: Option<Value> = None;
    if post {
        bytes = match axum::body::to_bytes(body, MAX_BODY).await {
            Ok(b) => b,
            Err(e) => return error(StatusCode::BAD_REQUEST, &format!("reading the body: {e}")),
        };
        json_body = serde_json::from_slice(&bytes).ok();
    }
    if path == "/" && reg.entries.iter().all(|e| e.app().is_none()) {
        return axum::response::Redirect::temporary("/models").into_response();
    }
    // The dashboard's pages name the model they show in a header (they have no body).
    let viewed = parts
        .headers
        .get("x-rustico-model")
        .and_then(|v| v.to_str().ok())
        .filter(|v| !v.is_empty())
        .map(str::to_owned);
    let named = json_body
        .as_ref()
        .and_then(|b| b["model"].as_str())
        .map(str::to_owned);
    let by_body = named.is_some();
    let (entry, defaults) = match named.or(viewed) {
        Some(n) => match reg.resolve(&n) {
            Some((e, d)) => (e, d),
            None => return error(StatusCode::NOT_FOUND, &format!("model {n:?} not found")),
        },
        None => (reg.entries[reg.default_entry()].clone(), None),
    };
    if by_body {
        reg.last_used.store(entry.idx, Ordering::Relaxed);
    }
    // The model's own lifecycle endpoints work whether or not it is loaded.
    match (path.as_str(), &parts.method) {
        ("/api/model", &Method::GET) => return status_of(&entry).into_response(),
        ("/api/model/load", &Method::POST) => {
            if let Err((code, msg)) = entry.check_group(&reg.entries) {
                return error(code, &msg);
            }
            entry.control.request_load();
            return status_of(&entry).into_response();
        }
        ("/api/model/unload", &Method::POST) => return unload(&entry).await,
        _ => {}
    }
    if loads_the_model(&path) {
        let (e, all) = (entry.clone(), reg.entries.clone());
        let r = tokio::task::spawn_blocking(move || e.ensure_loaded(LOAD_WAIT, &all)).await;
        match r {
            Ok(Ok(())) => {}
            Ok(Err((code, msg))) => return error(code, &msg),
            Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
        }
    }
    let Some(app) = entry.app() else {
        return error(StatusCode::SERVICE_UNAVAILABLE, "no model is loaded");
    };
    if let (Some(d), Some(b)) = (&defaults, json_body.as_mut()) {
        d.apply(&path, b);
        bytes = Bytes::from(serde_json::to_vec(b).unwrap_or_default());
        parts.headers.remove(header::CONTENT_LENGTH);
    }
    let req = HttpRequest::from_parts(parts, Body::from(bytes));
    match app.oneshot(req).await {
        Ok(r) => r,
        Err(never) => match never {},
    }
}

/// Serves the registry on `addr` until Ctrl-C. Blocks.
pub fn serve(reg: Arc<Registry>, addr: SocketAddr) -> std::io::Result<()> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    reg.start_arbiters();
    let r = rt.block_on(async {
        let listener = tokio::net::TcpListener::bind(addr).await?;
        tracing::info!("listening on {}", listener.local_addr()?);
        let stop = Arc::new(tokio::sync::Notify::new());
        let stopped = stop.clone();
        let serving = std::future::IntoFuture::into_future(
            axum::serve(listener, reg.app())
                .with_graceful_shutdown(async move { stopped.notified().await }),
        );
        tokio::pin!(serving);
        tokio::select! {
            r = &mut serving => r,
            () = async {
                let _ = tokio::signal::ctrl_c().await;
                tracing::info!("shutting down (Ctrl-C again to stop at once)");
                stop.notify_one();
                tokio::select! {
                    () = tokio::time::sleep(Duration::from_secs(3)) => {}
                    _ = tokio::signal::ctrl_c() => {}
                }
            } => Ok(()),
        }
    });
    reg.quit();
    rt.shutdown_timeout(Duration::from_secs(1));
    r
}

/// Names of the entries, for logs.
pub fn describe(reg: &Registry) -> HashMap<String, String> {
    reg.names
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|(n, t)| (n.clone(), reg.entries[t.entry].id.clone()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ServerConfig;
    use crate::tests::{call, toy_tokenizer};
    use std::sync::atomic::AtomicBool;

    fn state_for(e: &Entry) -> Arc<AppState> {
        let cfg = ServerConfig {
            model_name: e.id.clone(),
            n_ctx: 64,
            n_slots: 1,
            api_key: None,
            slot_save_path: None,
        };
        Arc::new(
            AppState::new(e.client.clone(), toy_tokenizer(), None, cfg)
                .with_model_control(e.control.clone()),
        )
    }

    /// A supervisor that does what the one in `rustico-cli` does, with no model: waits for a
    /// load, takes the group's token, "loads" for a moment, serves until it is asked to unload.
    /// Records the order of loads in `log`.
    fn fake_supervisor(e: Arc<Entry>, log: Arc<Mutex<Vec<String>>>, stop: Arc<AtomicBool>) {
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                if e.control.wait_next() == crate::lifecycle::Next::Quit {
                    return;
                }
                e.control.set_state(ModelState::Loading);
                if let Some(g) = &e.group
                    && !g.acquire(e.idx)
                {
                    return;
                }
                log.lock().unwrap().push(format!("load {}", e.id));
                std::thread::sleep(Duration::from_millis(30));
                e.publish(state_for(&e));
                e.control.set_state(ModelState::Loaded);
                while e.control.state() == ModelState::Loaded {
                    std::thread::sleep(Duration::from_millis(5));
                }
                e.unpublish();
                log.lock().unwrap().push(format!("drop {}", e.id));
                e.control.set_state(ModelState::Unloaded);
                if let Some(g) = &e.group {
                    g.release(e.idx);
                }
            }
        });
    }

    fn setup(pinned_a: bool) -> (Arc<Registry>, Arc<Mutex<Vec<String>>>, Arc<AtomicBool>) {
        let g = SwapGroup::new("gpu", Duration::from_millis(200));
        let mk = |i, id: &str, al: &[&str], pinned| {
            Entry::new(
                i,
                id,
                al.iter().map(|s| s.to_string()).collect(),
                Some(g.clone()),
                pinned,
                None,
                8,
            )
        };
        let entries = vec![
            mk(0, "a", &["vision/a"], pinned_a),
            mk(1, "b", &[], false),
            mk(2, "c", &[], false),
        ];
        let reg = Registry::new(
            entries.clone(),
            vec![(
                "fast/a".into(),
                0,
                RouteDefaults {
                    temperature: Some(0.0),
                    ..Default::default()
                },
            )],
            None,
            vec![],
        );
        let log = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        for e in entries {
            fake_supervisor(e, log.clone(), stop.clone());
        }
        reg.start_arbiters();
        (reg, log, stop)
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_request_swaps_the_model_in_and_the_other_out() {
        let (reg, log, stop) = setup(false);
        let app = reg.app();
        let (code, _) = call(
            &app,
            "POST",
            "/tokenize",
            json!({"model": "a", "content": "hi"}),
        )
        .await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(reg.entries[0].control.state(), ModelState::Loaded);
        let (code, _) = call(
            &app,
            "POST",
            "/tokenize",
            json!({"model": "b", "content": "hi"}),
        )
        .await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(reg.entries[1].control.state(), ModelState::Loaded);
        assert_eq!(reg.entries[0].control.state(), ModelState::Unloaded);
        // An alias and a route reach the first model again, which swaps back.
        let (code, _) = call(
            &app,
            "POST",
            "/tokenize",
            json!({"model": "vision/a", "content": "x"}),
        )
        .await;
        assert_eq!(code, StatusCode::OK);
        let (code, _) = call(
            &app,
            "POST",
            "/tokenize",
            json!({"model": "fast/a", "content": "x"}),
        )
        .await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(
            *log.lock().unwrap(),
            ["load a", "drop a", "load b", "drop b", "load a"]
        );
        stop.store(true, Ordering::Relaxed);
        reg.quit();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn requests_for_the_model_being_loaded_share_one_load() {
        let (reg, log, stop) = setup(false);
        let app = reg.app();
        let calls = (0..4).map(|_| {
            let app = app.clone();
            tokio::spawn(async move {
                call(
                    &app,
                    "POST",
                    "/tokenize",
                    json!({"model": "c", "content": "x"}),
                )
                .await
                .0
            })
        });
        for c in calls {
            assert_eq!(c.await.unwrap(), StatusCode::OK);
        }
        assert_eq!(*log.lock().unwrap(), ["load c"]);
        stop.store(true, Ordering::Relaxed);
        reg.quit();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn waiting_models_take_the_device_in_the_order_they_asked() {
        let (reg, log, stop) = setup(false);
        let app = reg.app();
        let (code, _) = call(
            &app,
            "POST",
            "/tokenize",
            json!({"model": "a", "content": "x"}),
        )
        .await;
        assert_eq!(code, StatusCode::OK);
        let (b, c) = {
            let (a1, a2) = (app.clone(), app.clone());
            let b = tokio::spawn(async move {
                call(
                    &a1,
                    "POST",
                    "/tokenize",
                    json!({"model": "b", "content": "x"}),
                )
                .await
                .0
            });
            tokio::time::sleep(Duration::from_millis(60)).await;
            let c = tokio::spawn(async move {
                call(
                    &a2,
                    "POST",
                    "/tokenize",
                    json!({"model": "c", "content": "x"}),
                )
                .await
                .0
            });
            (b, c)
        };
        assert_eq!(b.await.unwrap(), StatusCode::OK);
        assert_eq!(c.await.unwrap(), StatusCode::OK);
        let l = log.lock().unwrap().clone();
        let at = |s: &str| l.iter().position(|x| x == s).unwrap();
        assert!(at("load b") < at("load c"), "{l:?}");
        stop.store(true, Ordering::Relaxed);
        reg.quit();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_pinned_model_keeps_the_device_and_unknown_names_are_404() {
        let (reg, _log, stop) = setup(true);
        let app = reg.app();
        let (code, _) = call(
            &app,
            "POST",
            "/tokenize",
            json!({"model": "a", "content": "x"}),
        )
        .await;
        assert_eq!(code, StatusCode::OK);
        let (code, body) = call(
            &app,
            "POST",
            "/tokenize",
            json!({"model": "b", "content": "x"}),
        )
        .await;
        assert_eq!(code, StatusCode::CONFLICT, "{body}");
        assert!(body.contains("pinned model a"), "{body}");
        let (code, _) = call(
            &app,
            "POST",
            "/tokenize",
            json!({"model": "nope", "content": "x"}),
        )
        .await;
        assert_eq!(code, StatusCode::NOT_FOUND);
        stop.store(true, Ordering::Relaxed);
        reg.quit();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_listings_show_every_name_with_its_state() {
        let (reg, _log, stop) = setup(false);
        let app = reg.app();
        let (_, _) = call(
            &app,
            "POST",
            "/tokenize",
            json!({"model": "b", "content": "x"}),
        )
        .await;
        let (code, body) = call(&app, "GET", "/v1/models", Value::Null).await;
        assert_eq!(code, StatusCode::OK);
        let v: Value = serde_json::from_str(&body).unwrap();
        let by: HashMap<&str, &str> = v["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| (m["id"].as_str().unwrap(), m["status"].as_str().unwrap()))
            .collect();
        assert_eq!(by["b"], "loaded");
        assert_eq!(by["a"], "unloaded");
        assert_eq!(by["vision/a"], "unloaded");
        assert_eq!(by["fast/a"], "unloaded");
        let (_, body) = call(&app, "GET", "/api/models", Value::Null).await;
        assert!(body.contains("\"group\":\"gpu\""), "{body}");
        stop.store(true, Ordering::Relaxed);
        reg.quit();
    }

    async fn state_of(app: &Router, id: &str) -> String {
        let (_, body) = call(app, "GET", "/api/models", Value::Null).await;
        let v: Value = serde_json::from_str(&body).unwrap();
        v["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["id"] == id)
            .map(|m| m["status"]["state"].as_str().unwrap().to_string())
            .unwrap()
    }

    async fn wait_state(app: &Router, id: &str, want: &str) {
        for _ in 0..200 {
            if state_of(app, id).await == want {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("{id} never became {want}: {}", state_of(app, id).await);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn load_and_unload_by_the_api_swap_the_group() {
        let (reg, _log, stop) = setup(false);
        let app = reg.app();
        let (code, body) = call(&app, "POST", "/api/models/load", json!({"model": "a"})).await;
        assert_eq!(code, StatusCode::OK, "{body}");
        wait_state(&app, "a", "loaded").await;
        // The alias names the same model; loading b makes a leave.
        let (code, _) = call(&app, "POST", "/api/models/load", json!({"model": "b"})).await;
        assert_eq!(code, StatusCode::OK);
        wait_state(&app, "b", "loaded").await;
        wait_state(&app, "a", "unloaded").await;
        let (code, body) = call(&app, "POST", "/api/models/unload", json!({"model": "b"})).await;
        assert_eq!(code, StatusCode::OK, "{body}");
        wait_state(&app, "b", "unloaded").await;
        let (code, _) = call(&app, "POST", "/api/models/load", json!({"model": "zzz"})).await;
        assert_eq!(code, StatusCode::NOT_FOUND);
        let (code, _) = call(&app, "POST", "/api/models/load", json!({})).await;
        assert_eq!(code, StatusCode::BAD_REQUEST);
        stop.store(true, Ordering::Relaxed);
        reg.quit();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_pinned_group_refuses_the_api_load_and_groups_report_memory() {
        let (reg, _log, stop) = setup(true);
        reg.set_hooks(Hooks {
            reload: Box::new(|| {
                Ok(Reload {
                    routes: vec![(
                        "slow/b".into(),
                        1,
                        RouteDefaults {
                            temperature: Some(1.0),
                            ..Default::default()
                        },
                    )],
                    notes: vec!["model z was added".into()],
                })
            }),
            memory: Box::new(|| vec![("gpu".into(), 6 << 30, 1 << 30)]),
        });
        let app = reg.app();
        let (code, _) = call(&app, "POST", "/api/models/load", json!({"model": "a"})).await;
        assert_eq!(code, StatusCode::OK);
        wait_state(&app, "a", "loaded").await;
        let (code, _) = call(&app, "POST", "/api/models/load", json!({"model": "b"})).await;
        assert_eq!(code, StatusCode::CONFLICT);
        let (_, body) = call(&app, "GET", "/api/models", Value::Null).await;
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["groups"][0]["holder"], "a");
        assert_eq!(v["groups"][0]["free_bytes"], 1u64 << 30);
        // The reload swaps the routes and reports what needs a restart.
        let (code, body) = call(&app, "POST", "/api/config/reload", Value::Null).await;
        assert_eq!(code, StatusCode::OK, "{body}");
        assert!(body.contains("model z was added"), "{body}");
        let (code, _) = call(
            &app,
            "POST",
            "/tokenize",
            json!({"model": "fast/a", "content": "x"}),
        )
        .await;
        assert_eq!(code, StatusCode::NOT_FOUND, "the old route is gone");
        let (_, body) = call(&app, "GET", "/v1/models", Value::Null).await;
        assert!(body.contains("slow/b"), "{body}");
        stop.store(true, Ordering::Relaxed);
        reg.quit();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn reload_without_hooks_fails_and_the_models_page_is_served() {
        let (reg, _log, stop) = setup(false);
        let app = reg.app();
        let (code, _) = call(&app, "POST", "/api/config/reload", Value::Null).await;
        assert_eq!(code, StatusCode::UNPROCESSABLE_ENTITY);
        let (code, body) = call(&app, "GET", "/models", Value::Null).await;
        assert_eq!(code, StatusCode::OK);
        assert!(body.contains("models.js"));
        let (code, _) = call(&app, "GET", "/ui/js/models.js", Value::Null).await;
        assert_eq!(code, StatusCode::OK);
        stop.store(true, Ordering::Relaxed);
        reg.quit();
    }

    /// Many clients asking for three models of one group at once: every request is answered, the
    /// group never holds two models (loads and drops alternate), and at the end nothing is left
    /// loaded behind (what a leak of device memory would be) once every model is unloaded.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_requests_for_three_models_never_overlap_on_the_device() {
        let (reg, log, stop) = setup(false);
        let app = reg.app();
        let mut tasks = Vec::new();
        for i in 0..60 {
            let app = app.clone();
            let name = ["a", "b", "c", "vision/a"][i % 4];
            tasks.push(tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis((i as u64 % 7) * 9)).await;
                call(
                    &app,
                    "POST",
                    "/tokenize",
                    json!({"model": name, "content": "x"}),
                )
                .await
                .0
            }));
        }
        for t in tasks {
            assert_eq!(t.await.unwrap(), StatusCode::OK);
        }
        for id in ["a", "b", "c"] {
            let _ = call(&app, "POST", "/api/models/unload", json!({"model": id})).await;
        }
        for id in ["a", "b", "c"] {
            wait_state(&app, id, "unloaded").await;
        }
        let l = log.lock().unwrap().clone();
        let mut on_device = 0i32;
        let (mut loads, mut drops) = (0, 0);
        for ev in &l {
            if ev.starts_with("load ") {
                on_device += 1;
                loads += 1;
            } else {
                on_device -= 1;
                drops += 1;
            }
            assert!((0..=1).contains(&on_device), "two models at once: {l:?}");
        }
        assert_eq!(on_device, 0, "a model is still on the device: {l:?}");
        assert_eq!(loads, drops);
        assert!(loads >= 3, "{l:?}");
        stop.store(true, Ordering::Relaxed);
        reg.quit();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_dashboard_header_picks_the_model_even_when_it_is_unloaded() {
        use axum::body::Body;
        let (reg, _log, stop) = setup(false);
        let app = reg.app();
        let get = |path: &str, method: &str, model: &str| {
            let req = HttpRequest::builder()
                .method(method)
                .uri(path)
                .header("x-rustico-model", model)
                .body(Body::empty())
                .unwrap();
            let app = app.clone();
            async move {
                let r = app.oneshot(req).await.unwrap();
                let code = r.status();
                let b = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
                (code, String::from_utf8_lossy(&b).to_string())
            }
        };
        let (code, body) = get("/api/model", "GET", "b").await;
        assert_eq!(code, StatusCode::OK, "{body}");
        assert!(body.contains("\"state\":\"unloaded\""), "{body}");
        let (code, _) = get("/api/model/load", "POST", "b").await;
        assert_eq!(code, StatusCode::OK);
        wait_state(&app, "b", "loaded").await;
        let (_, body) = get("/api/model", "GET", "b").await;
        assert!(body.contains("\"state\":\"loaded\""), "{body}");
        let (code, _) = get("/api/model/unload", "POST", "b").await;
        assert_eq!(code, StatusCode::OK);
        wait_state(&app, "b", "unloaded").await;
        let (code, _) = get("/api/model", "GET", "nope").await;
        assert_eq!(code, StatusCode::NOT_FOUND);
        stop.store(true, Ordering::Relaxed);
        reg.quit();
    }

    #[test]
    fn route_defaults_fill_only_what_the_request_leaves_out() {
        let d = RouteDefaults {
            temperature: Some(0.2),
            top_p: Some(0.9),
            enable_thinking: Some(false),
            system_prompt: Some("be brief".into()),
        };
        let mut b = json!({"messages": [{"role": "user", "content": "hi"}], "temperature": 0.7});
        d.apply("/v1/chat/completions", &mut b);
        assert_eq!(b["temperature"], 0.7);
        assert_eq!(b["top_p"], 0.9);
        assert_eq!(b["enable_thinking"], false);
        assert_eq!(b["messages"][0]["role"], "system");
        let mut b = json!({"messages": [{"role": "system", "content": "mine"}]});
        d.apply("/v1/chat/completions", &mut b);
        assert_eq!(b["messages"].as_array().unwrap().len(), 1);
        let mut b = json!({"messages": [], "chat_template_kwargs": {"enable_thinking": true}});
        d.apply("/v1/chat/completions", &mut b);
        assert!(b.get("enable_thinking").is_none());
        let mut b = json!({"messages": []});
        d.apply("/v1/messages", &mut b);
        assert_eq!(b["system"], "be brief");
        assert!(b.get("enable_thinking").is_none());
    }
}

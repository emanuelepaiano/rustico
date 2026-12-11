//! Router (M9): sends OpenAI-style requests to the local model or to other engines (llama.cpp,
//! vLLM, Ollama, anything speaking the OpenAI API over plain HTTP) by the request's `model`.
//!
//! - **Config** (`router.toml`): `[settings]`, `[[upstream]]` (name, url, key, weight, priority,
//!   models) and `[[alias]]` (a name that maps to an ordered list of upstream/model targets).
//! - **Routing**: an alias gives its targets in order; otherwise the upstreams (and the local
//!   model) that serve the model, lowest `priority` first, weighted at random inside a priority.
//!   Failures fall through to the next candidate: connection errors, timeouts before the
//!   response headers, and 429/502/503/504 answers (nothing of the answer has reached the client
//!   yet, so trying another engine is invisible to it).
//! - **Streaming**: the upstream's response body is passed on as it arrives (SSE included);
//!   dropping the client connection drops the upstream's.
//! - **Health**: a background probe of every upstream (`GET /v1/models`, which also learns the
//!   models it serves) and a circuit breaker: `breaker_failures` consecutive failures take the
//!   upstream out for `breaker_cooldown_s`, then one trial request decides.

use std::collections::HashMap;
use std::future::Future;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, header};
use axum::response::{IntoResponse, Response};
use http_body_util::BodyExt;
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::TokioExecutor;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("router config: {0}")]
    Invalid(String),
    #[error("router config: {0}")]
    Parse(#[from] toml::de::Error),
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub connect_timeout_s: f64,
    /// Wait for the response headers of an upstream (the first token of a stream comes after).
    pub request_timeout_s: f64,
    /// Other candidates tried after the first one fails.
    pub retries: usize,
    pub health_interval_s: f64,
    pub health_timeout_s: f64,
    pub breaker_failures: u32,
    pub breaker_cooldown_s: f64,
    pub max_body_mb: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            connect_timeout_s: 5.0,
            request_timeout_s: 600.0,
            retries: 2,
            health_interval_s: 10.0,
            health_timeout_s: 3.0,
            breaker_failures: 3,
            breaker_cooldown_s: 30.0,
            max_body_mb: 32,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct UpstreamCfg {
    pub name: String,
    /// `http://host:port` (no TLS in this build).
    pub url: String,
    /// Sent to the upstream as `Authorization: Bearer …` (the client's own key is not).
    pub api_key: Option<String>,
    #[serde(default = "one")]
    pub weight: u32,
    /// Lower first; upstreams with the same priority share the load by weight.
    #[serde(default)]
    pub priority: i32,
    /// Models it serves, besides those it reports itself (`"*"`: every model).
    #[serde(default)]
    pub models: Vec<String>,
}

fn one() -> u32 {
    1
}

/// An alias target: `"upstream"` or `{ upstream = "…", model = "…" }` (the model name the
/// upstream knows, when it differs from the alias).
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum TargetCfg {
    Name(String),
    Full {
        upstream: String,
        model: Option<String>,
    },
}

#[derive(Clone, Debug, Deserialize)]
pub struct AliasCfg {
    pub name: String,
    pub targets: Vec<TargetCfg>,
}

/// The local model inside `rustico serve --router …`.
#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct LocalCfg {
    pub priority: i32,
    pub weight: u32,
}

impl Default for LocalCfg {
    fn default() -> Self {
        Self {
            priority: 0,
            weight: 1,
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct RouterConfig {
    #[serde(default)]
    pub settings: Settings,
    #[serde(default)]
    pub local: LocalCfg,
    #[serde(default, rename = "upstream")]
    pub upstreams: Vec<UpstreamCfg>,
    #[serde(default, rename = "alias")]
    pub aliases: Vec<AliasCfg>,
}

impl RouterConfig {
    pub fn parse(text: &str) -> Result<Self, ConfigError> {
        let c: Self = toml::from_str(text)?;
        c.check()?;
        Ok(c)
    }

    fn check(&self) -> Result<(), ConfigError> {
        let bad = |m: String| Err(ConfigError::Invalid(m));
        let mut seen = std::collections::HashSet::new();
        for u in &self.upstreams {
            if u.name.is_empty() || u.name == "local" || !seen.insert(u.name.as_str()) {
                return bad(format!(
                    "upstream name {:?} is empty, reserved or repeated",
                    u.name
                ));
            }
            if !u.url.starts_with("http://") {
                return bad(format!(
                    "upstream {}: only http:// URLs are supported (got {:?}); put a TLS-terminating proxy in front of https engines",
                    u.name, u.url
                ));
            }
            if u.weight == 0 {
                return bad(format!("upstream {}: weight 0", u.name));
            }
        }
        for a in &self.aliases {
            if a.targets.is_empty() {
                return bad(format!("alias {}: no targets", a.name));
            }
            for t in &a.targets {
                let up = match t {
                    TargetCfg::Name(n) | TargetCfg::Full { upstream: n, .. } => n,
                };
                if up != "local" && !seen.contains(up.as_str()) {
                    return bad(format!("alias {}: unknown upstream {up:?}", a.name));
                }
            }
        }
        Ok(())
    }
}

/// Where a request can go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Local,
    Remote(usize),
}

/// A routing decision: the target and the model name to send it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub target: Target,
    pub model: Option<String>,
}

#[derive(Default)]
struct Health {
    /// Last probe succeeded (`None`: not probed yet).
    up: Option<bool>,
    failures: u32,
    open_until: Option<Instant>,
    /// A trial request is running after the cooldown.
    trial: bool,
    models: Vec<String>,
    last_error: Option<String>,
}

struct Upstream {
    cfg: UpstreamCfg,
    health: Mutex<Health>,
    in_flight: AtomicI64,
    requests: AtomicU64,
    failures: AtomicU64,
    /// Requests that were sent here after another candidate failed.
    fallbacks_in: AtomicU64,
    /// Sum of the time to the response headers (µs) and the number of answers.
    latency_us: AtomicU64,
    answers: AtomicU64,
}

impl Upstream {
    /// May a request go here now? Takes the trial slot when the breaker is half open.
    fn available(&self, now: Instant) -> bool {
        let mut h = self.health.lock().unwrap_or_else(|e| e.into_inner());
        if h.up == Some(false) && h.open_until.is_none() {
            return false;
        }
        match h.open_until {
            Some(t) if now < t => false,
            Some(_) if h.trial => false,
            Some(_) => {
                h.trial = true;
                true
            }
            None => true,
        }
    }

    fn state(&self, now: Instant) -> &'static str {
        let h = self.health.lock().unwrap_or_else(|e| e.into_inner());
        self.state_locked(&h, now)
    }
}

pub struct Router {
    cfg: RouterConfig,
    upstreams: Vec<Upstream>,
    local_model: Option<String>,
    client: Client<HttpConnector, Body>,
    rng: AtomicU64,
    local_requests: AtomicU64,
    local_failures: AtomicU64,
}

fn splitmix(x: &AtomicU64) -> u64 {
    let mut z = x
        .fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed)
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn secs(s: f64) -> Duration {
    Duration::from_secs_f64(s.max(0.0))
}

impl Router {
    /// `local_model`: the model of the process the router runs in, if any.
    pub fn new(cfg: RouterConfig, local_model: Option<String>) -> Self {
        let mut conn = HttpConnector::new();
        conn.set_connect_timeout(Some(secs(cfg.settings.connect_timeout_s)));
        conn.set_nodelay(true);
        let client = Client::builder(TokioExecutor::new()).build(conn);
        let upstreams = cfg
            .upstreams
            .iter()
            .map(|u| Upstream {
                cfg: u.clone(),
                health: Mutex::new(Health::default()),
                in_flight: AtomicI64::new(0),
                requests: AtomicU64::new(0),
                failures: AtomicU64::new(0),
                fallbacks_in: AtomicU64::new(0),
                latency_us: AtomicU64::new(0),
                answers: AtomicU64::new(0),
            })
            .collect();
        Self {
            cfg,
            upstreams,
            local_model,
            client,
            rng: AtomicU64::new(0x5EED_0001),
            local_requests: AtomicU64::new(0),
            local_failures: AtomicU64::new(0),
        }
    }

    pub fn set_seed(&self, seed: u64) {
        self.rng.store(seed, Ordering::Relaxed);
    }

    fn serves(&self, i: usize, model: &str) -> bool {
        let u = &self.upstreams[i];
        let seen = u.health.lock().unwrap_or_else(|e| e.into_inner());
        u.cfg.models.iter().any(|m| m == "*" || m == model)
            || seen.models.iter().any(|m| m == model)
    }

    /// The candidates for `model`, in the order to try them (availability is checked later, one
    /// by one, so that a half-open breaker only gives its trial slot to a request that is sent).
    pub fn plan(&self, model: &str) -> Vec<Candidate> {
        let target_of = |name: &str| {
            if name == "local" {
                self.local_model.as_ref().map(|_| Target::Local)
            } else {
                self.upstreams
                    .iter()
                    .position(|u| u.cfg.name == name)
                    .map(Target::Remote)
            }
        };
        if let Some(a) = self.cfg.aliases.iter().find(|a| a.name == model) {
            return a
                .targets
                .iter()
                .filter_map(|t| {
                    let (up, m) = match t {
                        TargetCfg::Name(n) => (n.as_str(), None),
                        TargetCfg::Full { upstream, model } => (upstream.as_str(), model.clone()),
                    };
                    target_of(up).map(|target| Candidate { target, model: m })
                })
                .collect();
        }
        // (priority, weight, target) of everything that serves the model.
        let mut all: Vec<(i32, u32, Target)> = (0..self.upstreams.len())
            .filter(|&i| self.serves(i, model))
            .map(|i| {
                (
                    self.upstreams[i].cfg.priority,
                    self.upstreams[i].cfg.weight,
                    Target::Remote(i),
                )
            })
            .collect();
        if self.local_model.as_deref() == Some(model) {
            all.push((
                self.cfg.local.priority,
                self.cfg.local.weight.max(1),
                Target::Local,
            ));
        }
        all.sort_by_key(|a| a.0);
        let mut out = Vec::with_capacity(all.len());
        let mut i = 0;
        while i < all.len() {
            let j = all[i..]
                .iter()
                .position(|a| a.0 != all[i].0)
                .map_or(all.len(), |n| i + n);
            let mut group: Vec<(u32, Target)> = all[i..j].iter().map(|a| (a.1, a.2)).collect();
            // Weighted order without replacement.
            while !group.is_empty() {
                let total: u64 = group.iter().map(|g| u64::from(g.0)).sum();
                let mut pick = splitmix(&self.rng) % total;
                let k = group
                    .iter()
                    .position(|g| {
                        if pick < u64::from(g.0) {
                            true
                        } else {
                            pick -= u64::from(g.0);
                            false
                        }
                    })
                    .unwrap_or(0);
                out.push(Candidate {
                    target: group.remove(k).1,
                    model: None,
                });
            }
            i = j;
        }
        if out.is_empty() && self.local_model.is_some() {
            // Clients name models freely (`gpt-4`): the local model answers what nobody claims.
            out.push(Candidate {
                target: Target::Local,
                model: None,
            });
        }
        out
    }

    fn record_failure(&self, i: usize, why: String) {
        let u = &self.upstreams[i];
        u.failures.fetch_add(1, Ordering::Relaxed);
        let mut h = u.health.lock().unwrap_or_else(|e| e.into_inner());
        h.failures += 1;
        h.last_error = Some(why);
        h.trial = false;
        if h.failures >= self.cfg.settings.breaker_failures.max(1) {
            h.open_until = Some(Instant::now() + secs(self.cfg.settings.breaker_cooldown_s));
        }
    }

    fn record_success(&self, i: usize) {
        let mut h = self.upstreams[i]
            .health
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        h.failures = 0;
        h.open_until = None;
        h.trial = false;
        h.up = Some(true);
    }

    /// Sends the request to upstream `i`; the answer streams back through the returned body.
    async fn forward(
        &self,
        i: usize,
        method: &Method,
        path: &str,
        headers: &HeaderMap,
        body: Bytes,
    ) -> Result<Response, String> {
        let u = &self.upstreams[i];
        let uri = format!("{}{}", u.cfg.url.trim_end_matches('/'), path);
        let mut req = axum::http::Request::builder()
            .method(method.clone())
            .uri(&uri);
        for (k, v) in headers {
            if k == header::HOST
                || k == header::CONTENT_LENGTH
                || k == header::AUTHORIZATION
                || k == header::CONNECTION
                || k == header::TRANSFER_ENCODING
                || k == header::UPGRADE
                || k.as_str() == "keep-alive"
                || k.as_str() == "proxy-connection"
            {
                continue;
            }
            req = req.header(k, v);
        }
        if let Some(key) = &u.cfg.api_key {
            req = req.header(header::AUTHORIZATION, format!("Bearer {key}"));
        }
        let req = req
            .header(header::CONTENT_LENGTH, body.len())
            .body(Body::from(body))
            .map_err(|e| e.to_string())?;
        u.in_flight.fetch_add(1, Ordering::Relaxed);
        let t0 = Instant::now();
        let r = tokio::time::timeout(
            secs(self.cfg.settings.request_timeout_s),
            self.client.request(req),
        )
        .await;
        u.in_flight.fetch_sub(1, Ordering::Relaxed);
        match r {
            Err(_) => Err("timed out waiting for the response".into()),
            Ok(Err(e)) => Err(format!("{e}")),
            Ok(Ok(resp)) => {
                u.latency_us
                    .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                u.answers.fetch_add(1, Ordering::Relaxed);
                let (mut parts, body) = resp.into_parts();
                for h in ["connection", "transfer-encoding", "keep-alive", "upgrade"] {
                    parts.headers.remove(h);
                }
                parts.headers.insert(
                    HeaderName::from_static("x-rustico-upstream"),
                    HeaderValue::from_str(&u.cfg.name).unwrap_or(HeaderValue::from_static("?")),
                );
                Ok(Response::from_parts(parts, Body::new(body)))
            }
        }
    }

    /// Routes one request. `local` runs it on the local model when that is the target.
    pub async fn handle<F, Fut>(
        &self,
        method: &Method,
        path: &str,
        headers: &HeaderMap,
        body: Bytes,
        local: F,
    ) -> Response
    where
        F: Fn(Bytes) -> Fut,
        Fut: Future<Output = Response>,
    {
        let mut json: Option<Value> = serde_json::from_slice(&body).ok();
        let model = json
            .as_ref()
            .and_then(|j| j["model"].as_str())
            .unwrap_or("")
            .to_string();
        let plan = self.plan(&model);
        if plan.is_empty() {
            return error(
                StatusCode::NOT_FOUND,
                format!("no upstream serves the model {model:?}"),
            );
        }
        let max_tries = 1 + self.cfg.settings.retries;
        let (mut tried, mut last) = (0usize, None::<(StatusCode, String)>);
        for c in plan {
            if tried >= max_tries {
                break;
            }
            let fallback = tried > 0;
            match c.target {
                Target::Local => {
                    tried += 1;
                    self.local_requests.fetch_add(1, Ordering::Relaxed);
                    let mut resp = local(body.clone()).await;
                    resp.headers_mut().insert(
                        HeaderName::from_static("x-rustico-upstream"),
                        HeaderValue::from_static("local"),
                    );
                    if matches!(resp.status().as_u16(), 429 | 502 | 503 | 504) {
                        self.local_failures.fetch_add(1, Ordering::Relaxed);
                        last = Some((resp.status(), "the local model is busy or failed".into()));
                        continue;
                    }
                    return resp;
                }
                Target::Remote(i) => {
                    let u = &self.upstreams[i];
                    if !u.available(Instant::now()) {
                        continue;
                    }
                    tried += 1;
                    u.requests.fetch_add(1, Ordering::Relaxed);
                    if fallback {
                        u.fallbacks_in.fetch_add(1, Ordering::Relaxed);
                    }
                    let sent = match (&c.model, json.as_mut()) {
                        (Some(m), Some(j)) => {
                            j["model"] = json!(m);
                            Bytes::from(j.to_string())
                        }
                        _ => body.clone(),
                    };
                    match self.forward(i, method, path, headers, sent).await {
                        Err(e) => {
                            self.record_failure(i, e.clone());
                            last = Some((StatusCode::BAD_GATEWAY, format!("{}: {e}", u.cfg.name)));
                        }
                        Ok(resp) => {
                            let s = resp.status().as_u16();
                            if (502..=504).contains(&s) {
                                self.record_failure(i, format!("HTTP {s}"));
                                last = Some((resp.status(), format!("{}: HTTP {s}", u.cfg.name)));
                            } else if s == 429 {
                                // Busy, not broken: no breaker, but another engine may be free.
                                let mut h = u.health.lock().unwrap_or_else(|e| e.into_inner());
                                h.trial = false;
                                last = Some((resp.status(), format!("{}: HTTP 429", u.cfg.name)));
                            } else {
                                self.record_success(i);
                                return resp;
                            }
                        }
                    }
                }
            }
        }
        match last {
            Some((s, m)) => error(
                if s == StatusCode::TOO_MANY_REQUESTS {
                    s
                } else {
                    StatusCode::BAD_GATEWAY
                },
                format!("every candidate failed; last: {m}"),
            ),
            None => error(
                StatusCode::SERVICE_UNAVAILABLE,
                format!("no upstream available for {model:?} (breakers open or engines down)"),
            ),
        }
    }

    /// Probes every upstream once: `GET /v1/models` (2xx = up; the ids it lists are the models
    /// it serves). A good probe closes the breaker.
    pub async fn probe_all(self: &Arc<Self>) {
        let mut set = tokio::task::JoinSet::new();
        for i in 0..self.upstreams.len() {
            let r = self.clone();
            set.spawn(async move { r.probe(i).await });
        }
        while set.join_next().await.is_some() {}
    }

    async fn probe(&self, i: usize) {
        let u = &self.upstreams[i];
        let mut headers = HeaderMap::new();
        headers.insert(header::ACCEPT, HeaderValue::from_static("application/json"));
        let t = secs(self.cfg.settings.health_timeout_s);
        let r = tokio::time::timeout(t, async {
            let resp = self
                .forward(i, &Method::GET, "/v1/models", &headers, Bytes::new())
                .await?;
            let status = resp.status();
            let body = resp
                .into_body()
                .collect()
                .await
                .map_err(|e| e.to_string())?
                .to_bytes();
            Ok::<_, String>((status, body))
        })
        .await;
        let mut h = u.health.lock().unwrap_or_else(|e| e.into_inner());
        match r {
            Ok(Ok((s, body))) if s.is_success() => {
                h.up = Some(true);
                h.failures = 0;
                h.open_until = None;
                h.trial = false;
                h.last_error = None;
                if let Ok(v) = serde_json::from_slice::<Value>(&body) {
                    let ids: Vec<String> = v["data"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|m| m["id"].as_str().map(String::from))
                        .collect();
                    if !ids.is_empty() {
                        h.models = ids;
                    }
                }
            }
            other => {
                h.up = Some(false);
                h.last_error = Some(match other {
                    Ok(Ok((s, _))) => format!("probe: HTTP {s}"),
                    Ok(Err(e)) => format!("probe: {e}"),
                    Err(_) => "probe: timed out".into(),
                });
            }
        }
    }

    /// Probes now and then every `health_interval_s` for as long as the router lives.
    pub fn spawn_health(self: &Arc<Self>) {
        let r = Arc::downgrade(self);
        let every = secs(self.cfg.settings.health_interval_s.max(0.05));
        tokio::spawn(async move {
            loop {
                let Some(router) = r.upgrade() else { break };
                router.probe_all().await;
                drop(router);
                tokio::time::sleep(every).await;
            }
        });
    }

    pub fn max_body(&self) -> usize {
        self.cfg.settings.max_body_mb << 20
    }

    /// `/v1/models`: the local model, the aliases and what the upstreams that are up serve.
    pub fn models(&self, created: u64) -> Vec<Value> {
        let mut seen = HashMap::new();
        let mut out = Vec::new();
        let mut add = |id: &str, owner: &str| {
            if seen.insert(id.to_string(), ()).is_none() {
                out.push(
                    json!({"id": id, "object": "model", "created": created, "owned_by": owner}),
                );
            }
        };
        if let Some(m) = &self.local_model {
            add(m, "local");
        }
        for a in &self.cfg.aliases {
            add(&a.name, "router");
        }
        let now = Instant::now();
        for u in &self.upstreams {
            if matches!(u.state(now), "down" | "open") {
                continue;
            }
            let h = u.health.lock().unwrap_or_else(|e| e.into_inner());
            for m in h
                .models
                .iter()
                .chain(u.cfg.models.iter().filter(|m| *m != "*"))
            {
                add(m, &u.cfg.name);
            }
        }
        out
    }

    /// Per-upstream state for the dashboard.
    pub fn stats(&self) -> Value {
        let now = Instant::now();
        let mut v: Vec<Value> = self
            .upstreams
            .iter()
            .map(|u| {
                let h = u.health.lock().unwrap_or_else(|e| e.into_inner());
                let answers = u.answers.load(Ordering::Relaxed);
                json!({
                    "name": u.cfg.name, "url": u.cfg.url, "priority": u.cfg.priority,
                    "weight": u.cfg.weight, "state": u.state_locked(&h, now),
                    "in_flight": u.in_flight.load(Ordering::Relaxed),
                    "requests": u.requests.load(Ordering::Relaxed),
                    "failures": u.failures.load(Ordering::Relaxed),
                    "fallbacks_in": u.fallbacks_in.load(Ordering::Relaxed),
                    "avg_ms": if answers == 0 { Value::Null } else {
                        json!(u.latency_us.load(Ordering::Relaxed) as f64 / answers as f64 / 1e3) },
                    "models": h.models, "last_error": h.last_error,
                })
            })
            .collect();
        if self.local_model.is_some() {
            v.insert(
                0,
                json!({
                    "name": "local", "url": "in process", "priority": self.cfg.local.priority,
                    "weight": self.cfg.local.weight, "state": "up", "in_flight": 0,
                    "requests": self.local_requests.load(Ordering::Relaxed),
                    "failures": self.local_failures.load(Ordering::Relaxed),
                    "fallbacks_in": 0, "avg_ms": null,
                    "models": self.local_model.iter().collect::<Vec<_>>(), "last_error": null,
                }),
            );
        }
        Value::Array(v)
    }

    /// Prometheus lines for the upstreams.
    pub fn prometheus(&self) -> String {
        use std::fmt::Write as _;
        let mut o = String::new();
        let rows = self.stats();
        for (name, kind, help, key) in [
            (
                "requests_total",
                "counter",
                "Requests sent to the upstream.",
                "requests",
            ),
            (
                "failures_total",
                "counter",
                "Requests that failed there (connection, timeout, 502/503/504).",
                "failures",
            ),
            (
                "fallbacks_total",
                "counter",
                "Requests it received after another candidate failed.",
                "fallbacks_in",
            ),
            (
                "in_flight",
                "gauge",
                "Requests waiting for its response headers.",
                "in_flight",
            ),
        ] {
            let _ = writeln!(
                o,
                "# HELP rustico_router_{name} {help}\n# TYPE rustico_router_{name} {kind}"
            );
            for u in rows.as_array().into_iter().flatten() {
                let _ = writeln!(
                    o,
                    "rustico_router_{name}{{upstream=\"{}\"}} {}",
                    u["name"].as_str().unwrap_or(""),
                    u[key]
                );
            }
        }
        let _ = writeln!(
            o,
            "# HELP rustico_router_up 1 if the upstream can take requests.\n# TYPE rustico_router_up gauge"
        );
        for u in rows.as_array().into_iter().flatten() {
            let up = u["state"] == "up" || u["state"] == "half-open" || u["state"] == "unknown";
            let _ = writeln!(
                o,
                "rustico_router_up{{upstream=\"{}\"}} {}",
                u["name"].as_str().unwrap_or(""),
                u8::from(up)
            );
        }
        o
    }
}

impl Upstream {
    fn state_locked(&self, h: &Health, now: Instant) -> &'static str {
        match (h.open_until, h.up) {
            (Some(t), _) if now < t => "open",
            (Some(_), _) => "half-open",
            (None, Some(false)) => "down",
            (None, Some(true)) => "up",
            (None, None) => "unknown",
        }
    }
}

fn error(status: StatusCode, msg: String) -> Response {
    (
        status,
        axum::Json(
            json!({"error": {"message": msg, "type": "server_error", "code": status.as_u16()}}),
        ),
    )
        .into_response()
}

/// The router alone, as its own server: `/v1/*` forwarded by model, `/v1/models`, `/health`,
/// `/metrics` and `/api/router`. The API key, if any, guards everything but `/health`.
pub fn standalone(router: Arc<Router>, api_key: Option<String>) -> axum::Router {
    use axum::extract::State;
    use axum::routing::{any, get};
    #[derive(Clone)]
    struct S {
        r: Arc<Router>,
        key: Option<String>,
    }
    async fn auth(
        State(s): State<S>,
        req: axum::extract::Request,
        next: axum::middleware::Next,
    ) -> Response {
        if let Some(k) = &s.key {
            let given = req
                .headers()
                .get(header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.strip_prefix("Bearer "));
            if given != Some(k.as_str()) {
                return error(StatusCode::UNAUTHORIZED, "invalid API key".into());
            }
        }
        next.run(req).await
    }
    async fn proxy(State(s): State<S>, req: axum::extract::Request) -> Response {
        let (parts, body) = req.into_parts();
        let path = parts
            .uri
            .path_and_query()
            .map_or_else(|| parts.uri.path().to_string(), |p| p.as_str().to_string());
        let body = match axum::body::to_bytes(body, s.r.max_body()).await {
            Ok(b) => b,
            Err(e) => return error(StatusCode::PAYLOAD_TOO_LARGE, e.to_string()),
        };
        s.r.handle(&parts.method, &path, &parts.headers, body, |_| async {
            error(
                StatusCode::NOT_FOUND,
                "no local model in the standalone router".into(),
            )
        })
        .await
    }
    let s = S {
        r: router,
        key: api_key,
    };
    let guarded = axum::Router::new()
        .route(
            "/v1/models",
            get(|State(s): State<S>| async move {
                axum::Json(json!({"object": "list", "data": s.r.models(0)}))
            }),
        )
        .route(
            "/metrics",
            get(|State(s): State<S>| async move {
                (
                    [(header::CONTENT_TYPE, "text/plain; version=0.0.4")],
                    s.r.prometheus(),
                )
            }),
        )
        .route(
            "/api/router",
            get(|State(s): State<S>| async move { axum::Json(s.r.stats()) }),
        )
        .route("/v1/{*rest}", any(proxy))
        .route_layer(axum::middleware::from_fn_with_state(s.clone(), auth));
    axum::Router::new()
        .route(
            "/health",
            get(|| async { axum::Json(json!({"status": "ok"})) }),
        )
        .merge(guarded)
        .with_state(s)
}

/// Serves [`standalone`] on `addr` until Ctrl-C. Blocks.
pub fn serve_standalone(
    cfg: RouterConfig,
    addr: std::net::SocketAddr,
    api_key: Option<String>,
) -> std::io::Result<()> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(async {
        let r = Arc::new(Router::new(cfg, None));
        r.spawn_health();
        let listener = tokio::net::TcpListener::bind(addr).await?;
        tracing::info!("router listening on {}", listener.local_addr()?);
        axum::serve(listener, standalone(r, api_key))
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await
    })
}

#[cfg(test)]
#[path = "router_tests.rs"]
mod tests;

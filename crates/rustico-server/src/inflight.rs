//! Requests as the dashboard sees them: the ones running now (with a cancel button) and, when
//! `--capture-requests N` is on, the prompt, parameters and answer of the last N finished ones.
//! Capture is **off by default**: texts are private and never go to the log.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use serde_json::{Value, json};

use crate::{ApiError, AppState};

/// Longest prompt or answer kept for one captured request, in bytes.
const MAX_TEXT: usize = 256 * 1024;

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn clip(s: &str) -> String {
    if s.len() <= MAX_TEXT {
        return s.to_string();
    }
    let mut n = MAX_TEXT;
    while !s.is_char_boundary(n) {
        n -= 1;
    }
    format!("{}…[cut]", &s[..n])
}

/// A request that is running.
pub struct Live {
    id: u64,
    kind: &'static str,
    stream: bool,
    prompt_tokens: usize,
    started: Instant,
    started_unix_ms: u64,
    generated: AtomicUsize,
    /// The model is inside a `<think>` block now, and the tokens it spent there so far.
    thinking: AtomicBool,
    think_tokens: AtomicUsize,
    /// Milliseconds from the start to the first token, plus one (0: none yet).
    first_ms: AtomicU64,
    cancel: Mutex<Arc<AtomicBool>>,
    cancelled: AtomicBool,
    reason: Mutex<&'static str>,
    /// Captured: parameters, prompt text, answer so far (only with capture on).
    params: Option<Value>,
    prompt: Option<String>,
    answer: Mutex<String>,
    /// The text so far, always kept while the request runs (for `GET /api/requests/{id}/live`,
    /// so a page opened late can follow it); dropped with the request.
    tail: Mutex<String>,
}

impl Live {
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Records whether the reply is inside its reasoning block, and how many tokens that took.
    pub fn set_thinking(&self, open: bool, tokens: usize) {
        self.thinking.store(open, Ordering::Relaxed);
        self.think_tokens.store(tokens, Ordering::Relaxed);
    }

    pub fn set_generated(&self, n: usize) {
        self.generated.store(n, Ordering::Relaxed);
        if n > 0 {
            let ms = self.started.elapsed().as_millis() as u64 + 1;
            let _ = self
                .first_ms
                .compare_exchange(0, ms, Ordering::Relaxed, Ordering::Relaxed);
        }
    }

    /// The scheduler request changed (a thinking-budget restart): cancel the new one.
    pub fn set_flag(&self, f: Arc<AtomicBool>) {
        if self.cancelled.load(Ordering::Relaxed) {
            f.store(true, Ordering::Relaxed);
        }
        *self.cancel.lock().unwrap_or_else(|e| e.into_inner()) = f;
    }

    pub fn finish_with(&self, reason: &'static str) {
        *self.reason.lock().unwrap_or_else(|e| e.into_inner()) = reason;
    }

    /// Appends answer text (kept only when capturing).
    pub fn push_text(&self, t: &str) {
        {
            let mut a = self.tail.lock().unwrap_or_else(|e| e.into_inner());
            if a.len() < MAX_TEXT {
                a.push_str(t);
            }
        }
        if self.params.is_some() {
            let mut a = self.answer.lock().unwrap_or_else(|e| e.into_inner());
            if a.len() < MAX_TEXT {
                a.push_str(t);
            }
        }
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
        self.cancel
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .store(true, Ordering::Relaxed);
    }

    fn summary(&self) -> Value {
        let g = self.generated.load(Ordering::Relaxed);
        let first = self.first_ms.load(Ordering::Relaxed);
        let thinking = self.thinking.load(Ordering::Relaxed);
        // Decode speed so far: the tokens after the first over the time since the first (thinking
        // tokens are decoded like any other, so they count).
        let since =
            (self.started.elapsed().as_millis() as u64).saturating_sub(first.saturating_sub(1));
        let rate =
            (first > 0 && g > 1 && since > 0).then(|| (g - 1) as f64 * 1000.0 / since as f64);
        json!({
            "id": self.id,
            "kind": self.kind,
            "stream": self.stream,
            "state": if self.cancelled.load(Ordering::Relaxed) { "cancelling" }
                     else if thinking { "thinking" }
                     else if g > 0 { "decode" } else { "waiting" },
            "think_tokens": self.think_tokens.load(Ordering::Relaxed),
            "decode_tok_s": rate,
            "prompt_tokens": self.prompt_tokens,
            "generated": g,
            "elapsed_ms": self.started.elapsed().as_millis() as u64,
            "ttft_ms": (first > 0).then(|| first - 1),
            "started": self.started_unix_ms,
        })
    }
}

/// Ends the request's entry when dropped (however the reader returns).
pub struct Guard {
    reg: Arc<Registry>,
    pub live: Arc<Live>,
}

impl Drop for Guard {
    fn drop(&mut self) {
        self.reg.finish(&self.live);
    }
}

/// Running and (optionally) captured requests.
pub struct Registry {
    running: Mutex<HashMap<u64, Arc<Live>>>,
    done: Mutex<VecDeque<Value>>,
    capture: usize,
}

impl Registry {
    /// `capture`: finished requests whose texts are kept (0: none).
    pub fn new(capture: usize) -> Self {
        Self {
            running: Mutex::new(HashMap::new()),
            done: Mutex::new(VecDeque::new()),
            capture,
        }
    }

    pub fn capturing(&self) -> bool {
        self.capture > 0
    }

    /// Asks every running request to stop; returns how many there were.
    pub fn cancel_all(&self) -> usize {
        let l = self.running.lock().unwrap_or_else(|e| e.into_inner());
        for r in l.values() {
            r.cancel();
        }
        l.len()
    }

    /// Registers a submitted request.
    #[allow(clippy::too_many_arguments)]
    pub fn begin(
        self: &Arc<Self>,
        id: u64,
        kind: &'static str,
        stream: bool,
        prompt_tokens: usize,
        cancel: Arc<AtomicBool>,
        params: Option<Value>,
        prompt: Option<String>,
    ) -> Guard {
        let live = Arc::new(Live {
            id,
            kind,
            stream,
            prompt_tokens,
            started: Instant::now(),
            started_unix_ms: unix_ms(),
            generated: AtomicUsize::new(0),
            thinking: AtomicBool::new(false),
            think_tokens: AtomicUsize::new(0),
            first_ms: AtomicU64::new(0),
            cancel: Mutex::new(cancel),
            cancelled: AtomicBool::new(false),
            reason: Mutex::new(""),
            params,
            prompt: prompt.map(|p| clip(&p)),
            answer: Mutex::new(String::new()),
            tail: Mutex::new(String::new()),
        });
        self.running
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id, live.clone());
        Guard {
            reg: self.clone(),
            live,
        }
    }

    fn finish(&self, l: &Live) {
        self.running
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&l.id);
        if self.capture == 0 {
            return;
        }
        let reason = if l.cancelled.load(Ordering::Relaxed) {
            "cancelled"
        } else {
            let r = *l.reason.lock().unwrap_or_else(|e| e.into_inner());
            if r.is_empty() { "ended" } else { r }
        };
        let mut v = l.summary();
        v["state"] = reason.into();
        v["params"] = l.params.clone().unwrap_or(Value::Null);
        v["prompt"] = l.prompt.clone().into();
        v["answer"] = clip(&l.answer.lock().unwrap_or_else(|e| e.into_inner())).into();
        let mut d = self.done.lock().unwrap_or_else(|e| e.into_inner());
        d.push_back(v);
        while d.len() > self.capture {
            d.pop_front();
        }
    }

    fn get(&self, id: u64) -> Option<Arc<Live>> {
        self.running
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&id)
            .cloned()
    }

    fn running_json(&self) -> Vec<Value> {
        let g = self.running.lock().unwrap_or_else(|e| e.into_inner());
        let mut v: Vec<_> = g.values().map(|l| l.summary()).collect();
        v.sort_by_key(|x| x["id"].as_u64());
        v
    }
}

/// `GET /api/requests`: the running requests and the capture setting.
pub(crate) async fn list(State(st): State<Arc<AppState>>) -> Json<Value> {
    let done: Vec<Value> = st
        .requests
        .done
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .rev()
        .map(|v| {
            // The list carries no texts: `GET /api/requests/{id}` does.
            let mut s = v.clone();
            for k in ["prompt", "answer", "params"] {
                s[k] = Value::Null;
            }
            s
        })
        .collect();
    Json(json!({
        "capture": st.requests.capturing(),
        "running": st.requests.running_json(),
        "captured": done,
    }))
}

/// `GET /api/requests/{id}`: a captured request with its texts.
pub(crate) async fn detail(
    State(st): State<Arc<AppState>>,
    Path(id): Path<u64>,
) -> Result<Json<Value>, ApiError> {
    let d = st.requests.done.lock().unwrap_or_else(|e| e.into_inner());
    d.iter()
        .find(|v| v["id"] == id)
        .cloned()
        .map(Json)
        .ok_or_else(|| {
            ApiError(
                StatusCode::NOT_FOUND,
                "no such captured request (start the server with --capture-requests N)".into(),
            )
        })
}

/// `GET /api/requests/{id}/live`: server-sent events following a running request: `{"text"}`
/// deltas (the text so far first), then `{"done":true}`. For a page opened while it runs.
pub(crate) async fn follow(
    State(st): State<Arc<AppState>>,
    Path(id): Path<u64>,
) -> Result<
    axum::response::sse::Sse<
        impl tokio_stream::Stream<Item = Result<axum::response::sse::Event, std::convert::Infallible>>,
    >,
    ApiError,
> {
    use axum::response::sse::{Event, KeepAlive, Sse};
    let live = st
        .requests
        .get(id)
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, "no such running request".into()))?;
    let (tx, rx) =
        tokio::sync::mpsc::unbounded_channel::<Result<Event, std::convert::Infallible>>();
    tokio::spawn(async move {
        let mut sent = 0usize;
        loop {
            let (delta, total) = {
                let t = live.tail.lock().unwrap_or_else(|e| e.into_inner());
                let mut from = sent.min(t.len());
                while !t.is_char_boundary(from) {
                    from -= 1;
                }
                (t[from..].to_string(), t.len())
            };
            sent = total;
            let g = live.generated.load(Ordering::Relaxed);
            if (!delta.is_empty()
                && tx
                    .send(Ok(
                        Event::default().data(json!({"text": delta, "generated": g}).to_string())
                    ))
                    .is_err())
                || tx.is_closed()
            {
                return;
            }
            // `Arc` held only by us and the registry's map: once the map let go, it is over.
            if Arc::strong_count(&live) <= 1 {
                let _ = tx.send(Ok(Event::default().data(json!({"done": true}).to_string())));
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
    });
    Ok(
        Sse::new(tokio_stream::wrappers::UnboundedReceiverStream::new(rx))
            .keep_alive(KeepAlive::default()),
    )
}

/// `POST /api/requests/{id}/cancel`.
pub(crate) async fn cancel(
    State(st): State<Arc<AppState>>,
    Path(id): Path<u64>,
) -> Result<Json<Value>, ApiError> {
    let l = st
        .requests
        .running
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&id)
        .cloned();
    match l {
        Some(l) => {
            l.cancel();
            Ok(Json(json!({"cancelled": id})))
        }
        None => Err(ApiError(
            StatusCode::NOT_FOUND,
            "no such running request".into(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn running_requests_are_listed_cancelled_and_captured() {
        let r = Arc::new(Registry::new(2));
        let flag = Arc::new(AtomicBool::new(false));
        let g = r.begin(
            7,
            "chat",
            true,
            10,
            flag.clone(),
            Some(json!({"t": 1})),
            Some("hi".into()),
        );
        g.live.set_generated(3);
        g.live.push_text("abc");
        assert_eq!(r.running_json()[0]["generated"], 3);
        // Inside a <think> block the state says so, and the tokens it took are counted.
        g.live.set_thinking(true, 3);
        let j = &r.running_json()[0];
        assert_eq!(
            (j["state"].as_str(), j["think_tokens"].as_u64()),
            (Some("thinking"), Some(3))
        );
        g.live.set_thinking(false, 3);
        assert_eq!(r.running_json()[0]["state"], "decode");
        g.live.cancel();
        assert!(flag.load(Ordering::Relaxed));
        drop(g);
        assert!(r.running_json().is_empty());
        let d = r.done.lock().unwrap();
        assert_eq!(d[0]["state"], "cancelled");
        assert_eq!(d[0]["answer"], "abc");
        assert_eq!(d[0]["prompt"], "hi");
    }

    #[test]
    fn nothing_is_kept_without_capture() {
        let r = Arc::new(Registry::new(0));
        let g = r.begin(
            1,
            "chat",
            false,
            1,
            Arc::new(AtomicBool::new(false)),
            None,
            None,
        );
        g.live.push_text("secret");
        drop(g);
        assert!(r.done.lock().unwrap().is_empty());
    }

    #[test]
    fn a_new_scheduler_request_inherits_a_cancel() {
        let r = Arc::new(Registry::new(0));
        let g = r.begin(
            1,
            "chat",
            false,
            1,
            Arc::new(AtomicBool::new(false)),
            None,
            None,
        );
        g.live.cancel();
        let f = Arc::new(AtomicBool::new(false));
        g.live.set_flag(f.clone());
        assert!(f.load(Ordering::Relaxed));
    }
}

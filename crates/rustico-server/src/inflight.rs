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
    /// Milliseconds from the start to the first token, plus one (0: none yet).
    first_ms: AtomicU64,
    cancel: Mutex<Arc<AtomicBool>>,
    cancelled: AtomicBool,
    reason: Mutex<&'static str>,
    /// Captured: parameters, prompt text, answer so far (only with capture on).
    params: Option<Value>,
    prompt: Option<String>,
    answer: Mutex<String>,
}

impl Live {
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
        json!({
            "id": self.id,
            "kind": self.kind,
            "stream": self.stream,
            "state": if self.cancelled.load(Ordering::Relaxed) { "cancelling" }
                     else if g > 0 { "decode" } else { "waiting" },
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
            first_ms: AtomicU64::new(0),
            cancel: Mutex::new(cancel),
            cancelled: AtomicBool::new(false),
            reason: Mutex::new(""),
            params,
            prompt: prompt.map(|p| clip(&p)),
            answer: Mutex::new(String::new()),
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

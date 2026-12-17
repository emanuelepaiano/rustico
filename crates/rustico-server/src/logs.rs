//! The server's log, for the dashboard: a ring buffer fed by a copy of everything the process
//! writes to stderr (the engine, the backends and the C++ runtimes print there, not through
//! `tracing`), and `GET /api/logs` + `GET /api/logs/stream` (SSE: the history, then new lines).

use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::{Query, State};
use axum::response::IntoResponse;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use serde_json::{Value, json};
use tokio::sync::mpsc::unbounded_channel;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::AppState;

/// One captured line.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    /// Increasing, never reused: a client resumes with `since=<seq>`.
    pub seq: u64,
    pub unix_ms: u64,
    /// `error`, `warn` or `info`, guessed from the text.
    pub level: &'static str,
    pub text: String,
}

impl Line {
    fn json(&self) -> Value {
        json!({"seq": self.seq, "t": self.unix_ms, "level": self.level, "text": self.text})
    }
}

/// Guesses a level from the words a line starts with or contains.
pub fn level_of(text: &str) -> &'static str {
    let l = text.to_ascii_lowercase();
    if l.contains("panicked")
        || l.contains("error")
        || l.contains("fatal")
        || l.contains("failed")
        || l.contains("out of memory")
    {
        "error"
    } else if l.contains("warn") || l.contains("throttl") {
        "warn"
    } else {
        "info"
    }
}

struct Inner {
    lines: VecDeque<Line>,
    bytes: usize,
}

/// A ring of the last lines, bounded in count and in bytes.
pub struct LogBuffer {
    inner: Mutex<Inner>,
    next: AtomicU64,
    max_lines: usize,
    max_bytes: usize,
}

impl LogBuffer {
    pub fn new(max_lines: usize, max_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(Inner {
                lines: VecDeque::new(),
                bytes: 0,
            }),
            next: AtomicU64::new(1),
            max_lines: max_lines.max(1),
            max_bytes: max_bytes.max(1024),
        }
    }

    /// Appends a line (without its newline); the oldest ones go when a bound is exceeded.
    pub fn push(&self, text: &str) {
        let text = text.trim_end_matches(['\r', '\n']);
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let seq = self.next.fetch_add(1, Ordering::Relaxed);
        let unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64);
        g.bytes += text.len() + 32;
        g.lines.push_back(Line {
            seq,
            unix_ms,
            level: level_of(text),
            text: text.to_string(),
        });
        while g.lines.len() > self.max_lines || g.bytes > self.max_bytes {
            match g.lines.pop_front() {
                Some(l) => g.bytes -= l.text.len() + 32,
                None => break,
            }
        }
    }

    /// The lines after `since` (0: all kept), at least `min_level`, containing `needle`.
    pub fn read(&self, since: u64, min_level: &str, needle: &str) -> Vec<Line> {
        let rank = |l: &str| match l {
            "error" => 2,
            "warn" => 1,
            _ => 0,
        };
        let min = rank(min_level);
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.lines
            .iter()
            .filter(|l| l.seq > since && rank(l.level) >= min && l.text.contains(needle))
            .cloned()
            .collect()
    }

    /// Lines dropped from the ring so far (the first kept line's seq, minus one).
    pub fn first_seq(&self) -> u64 {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.lines.front().map_or(0, |l| l.seq)
    }
}

static GLOBAL: OnceLock<Arc<LogBuffer>> = OnceLock::new();

/// The process-wide buffer, if [`install`] ran.
pub fn global() -> Option<Arc<LogBuffer>> {
    GLOBAL.get().cloned()
}

/// Redirects stderr into a pipe read by a thread that writes each line to the original stderr
/// and to a new global buffer of `max_lines` lines (2 MiB at most). Call once, early.
#[cfg(unix)]
pub fn install(max_lines: usize) -> std::io::Result<Arc<LogBuffer>> {
    use std::fs::File;
    use std::io::{Read, Write};
    use std::os::fd::FromRawFd;

    if let Some(b) = GLOBAL.get() {
        return Ok(b.clone());
    }
    let buf = Arc::new(LogBuffer::new(max_lines, 2 << 20));
    let mut fds = [0 as libc::c_int; 2];
    // SAFETY: `fds` has room for the two descriptors `pipe` writes.
    if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: fd 2 is open; `dup` returns a new descriptor we own or -1.
    let saved = unsafe { libc::dup(2) };
    if saved < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: both descriptors are valid; after `dup2` fd 2 is the pipe's write end, and the
    // extra copy of it is closed (the reader sees EOF only if fd 2 itself is closed).
    unsafe {
        if libc::dup2(fds[1], 2) < 0 {
            return Err(std::io::Error::last_os_error());
        }
        libc::close(fds[1]);
    }
    // SAFETY: `fds[0]` and `saved` are valid descriptors owned by nobody else; each `File`
    // takes ownership of one.
    let (mut rd, mut orig) = unsafe { (File::from_raw_fd(fds[0]), File::from_raw_fd(saved)) };
    let b = buf.clone();
    std::thread::Builder::new()
        .name("stderr-tee".into())
        .spawn(move || {
            let mut chunk = [0u8; 8192];
            let mut pend: Vec<u8> = Vec::new();
            loop {
                let n = match rd.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => n,
                };
                let _ = orig.write_all(&chunk[..n]);
                pend.extend_from_slice(&chunk[..n]);
                while let Some(i) = pend.iter().position(|&c| c == b'\n') {
                    let line: Vec<u8> = pend.drain(..=i).collect();
                    b.push(&String::from_utf8_lossy(&line));
                }
                // A progress line with no newline yet must not grow without bound.
                if pend.len() > 64 * 1024 {
                    b.push(&String::from_utf8_lossy(&pend));
                    pend.clear();
                }
            }
        })?;
    let _ = GLOBAL.set(buf.clone());
    Ok(buf)
}

#[cfg(not(unix))]
pub fn install(max_lines: usize) -> std::io::Result<Arc<LogBuffer>> {
    let buf = Arc::new(LogBuffer::new(max_lines, 2 << 20));
    let _ = GLOBAL.set(buf.clone());
    Ok(buf)
}

#[derive(serde::Deserialize, Default)]
pub(crate) struct LogQuery {
    #[serde(default)]
    since: u64,
    #[serde(default)]
    level: String,
    #[serde(default)]
    q: String,
    /// Most recent lines at most (0: all kept).
    #[serde(default)]
    tail: usize,
}

fn tail(mut v: Vec<Line>, n: usize) -> Vec<Line> {
    if n > 0 && v.len() > n {
        v.drain(..v.len() - n);
    }
    v
}

/// `GET /api/logs?since=&level=&q=&tail=`: the kept lines as JSON.
pub(crate) async fn logs(
    State(st): State<Arc<AppState>>,
    Query(q): Query<LogQuery>,
) -> Json<Value> {
    let Some(b) = &st.logs else {
        return Json(json!({"enabled": false, "lines": []}));
    };
    let lines = tail(b.read(q.since, &q.level, &q.q), q.tail);
    Json(json!({
        "enabled": true,
        "first_seq": b.first_seq(),
        "lines": lines.iter().map(Line::json).collect::<Vec<_>>(),
    }))
}

/// `GET /api/logs/stream`: the history (the last `tail` lines, default 500), then every new
/// line, as SSE events `{"lines": [...]}`; `since` resumes after a reconnection.
pub(crate) async fn stream(
    State(st): State<Arc<AppState>>,
    Query(q): Query<LogQuery>,
) -> impl IntoResponse {
    let (tx, rx) = unbounded_channel::<Result<SseEvent, Infallible>>();
    if let Some(b) = st.logs.clone() {
        tokio::spawn(async move {
            let mut last = q.since;
            let mut first = q.since == 0;
            let n = if q.tail == 0 { 500 } else { q.tail };
            let mut tick = tokio::time::interval(Duration::from_millis(250));
            loop {
                tick.tick().await;
                let mut v = b.read(last, &q.level, &q.q);
                if let Some(l) = v.last() {
                    last = l.seq;
                }
                if v.is_empty() {
                    // Filtered lines still move the cursor.
                    let all = b.read(last, "", "");
                    if let Some(l) = all.last() {
                        last = l.seq;
                    }
                    if !first {
                        continue;
                    }
                }
                if first {
                    v = tail(v, n);
                    first = false;
                }
                let data = json!({"lines": v.iter().map(Line::json).collect::<Vec<_>>()});
                if tx
                    .send(Ok(SseEvent::default().data(data.to_string())))
                    .is_err()
                {
                    break;
                }
            }
        });
    }
    Sse::new(UnboundedReceiverStream::new(rx)).keep_alive(KeepAlive::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ring_keeps_the_last_lines_and_numbers_them() {
        let b = LogBuffer::new(3, 1 << 20);
        for i in 0..5 {
            b.push(&format!("line {i}\n"));
        }
        let v = b.read(0, "", "");
        assert_eq!(
            v.iter().map(|l| l.text.as_str()).collect::<Vec<_>>(),
            ["line 2", "line 3", "line 4"]
        );
        assert_eq!(v[0].seq, 3);
        assert_eq!(b.read(4, "", "").len(), 1);
        assert_eq!(b.first_seq(), 3);
    }

    #[test]
    fn the_byte_bound_drops_old_lines() {
        let b = LogBuffer::new(1000, 2048);
        for _ in 0..100 {
            b.push(&"x".repeat(100));
        }
        assert!(b.read(0, "", "").len() < 20);
    }

    #[test]
    fn levels_and_filters() {
        let b = LogBuffer::new(10, 1 << 20);
        b.push("loaded model");
        b.push("warning: GPU throttling");
        b.push("thread 'x' panicked at y");
        assert_eq!(b.read(0, "warn", "").len(), 2);
        assert_eq!(b.read(0, "error", "").len(), 1);
        assert_eq!(b.read(0, "", "GPU").len(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn stderr_is_copied_into_the_buffer() {
        let b = install(100).unwrap();
        // Not `eprintln!`: the test harness captures that before it reaches fd 2.
        std::io::Write::write_all(&mut std::io::stderr(), b"hello from the stderr test\n").unwrap();
        for _ in 0..50 {
            if !b.read(0, "", "hello from the stderr test").is_empty() {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        panic!("the line never arrived");
    }
}

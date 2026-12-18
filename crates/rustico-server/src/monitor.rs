//! Monitoring: `/metrics` (Prometheus text), `/api/stats` (JSON snapshot) and
//! `/api/stats/stream` (the same snapshot as server-sent events, every 500 ms or `?interval=` ms).

use std::convert::Infallible;
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Duration;

use axum::Json;
use axum::extract::{Query, State};
use axum::http::header;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use rustico_engine::scheduler::FinishReason;
use rustico_engine::scheduler::{RequestRecord, Telemetry};
use serde_json::{Value, json};
use tokio::sync::mpsc::unbounded_channel;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::{AppState, cache_json};

fn reason(r: FinishReason) -> &'static str {
    match r {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::Context => "context",
        FinishReason::Cancelled => "cancelled",
    }
}

fn record_json(r: &RequestRecord) -> Value {
    let f = &r.finish;
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    let evaluated = f.prompt_tokens.saturating_sub(f.cached_tokens);
    let rate = |n: usize, d: Duration| {
        if d.is_zero() {
            0.0
        } else {
            n as f64 / d.as_secs_f64()
        }
    };
    json!({
        "id": r.id,
        "finished_unix": r.finished_unix,
        "reason": reason(f.reason),
        "prompt_tokens": f.prompt_tokens,
        "cached_tokens": f.cached_tokens,
        "generated": f.generated,
        "queued_ms": ms(f.queued),
        "ttft_ms": ms(f.queued + f.prefill),
        "prefill_ms": ms(f.prefill),
        "decode_ms": ms(f.decode),
        "prefill_tok_s": rate(evaluated, f.prefill),
        // The first token comes with the end of the prefill: the rest is the decode.
        "decode_tok_s": rate(f.generated.saturating_sub(1), f.decode),
    })
}

/// Host memory in bytes: the machine's total and available RAM and this process's resident
/// memory split into anonymous (heap: caches, buffers) and file-backed (the mapped model).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct HostMemory {
    pub total: u64,
    pub available: u64,
    pub rss: u64,
    pub rss_anon: u64,
    pub rss_file: u64,
}

/// Reads the `Key:   123 kB` lines of a `/proc` file.
fn proc_kb(text: &str, key: &str) -> Option<u64> {
    let rest = text.lines().find_map(|l| l.strip_prefix(key))?;
    let n: u64 = rest
        .strip_prefix(':')?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    Some(n * 1024)
}

pub(crate) fn parse_host_memory(meminfo: &str, status: &str) -> HostMemory {
    let g = |t: &str, k: &str| proc_kb(t, k).unwrap_or(0);
    HostMemory {
        total: g(meminfo, "MemTotal"),
        available: g(meminfo, "MemAvailable"),
        rss: g(status, "VmRSS"),
        rss_anon: g(status, "RssAnon"),
        rss_file: g(status, "RssFile"),
    }
}

/// `None` where `/proc` is not there.
pub(crate) fn host_memory() -> Option<HostMemory> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    Some(parse_host_memory(&meminfo, &status))
}

/// The snapshot shown by the dashboard.
pub(crate) fn snapshot(st: &AppState) -> Value {
    let mut v = raw_snapshot(st);
    let advice: Vec<Value> = crate::advice::advise(&v)
        .iter()
        .map(|a| a.to_json())
        .collect();
    v["advice"] = Value::Array(advice);
    v
}

fn raw_snapshot(st: &AppState) -> Value {
    let t: Telemetry = st.client.telemetry();
    let s = &t.stats;
    let spec = t.spec.map(|(c, k)| {
        json!({
            "max_draft": c.max_draft, "force": c.force, "mtp": c.mtp,
            "decode_ms": k.decode_ms, "verify_ms_per_token": k.verify_ms_per_token,
            "verify_extra_ms": k.verify_extra_ms,
            "rollback_ms": k.rollback_ms, "draft_ms": k.draft_ms, "accept": k.accept,
        })
    });
    let gauges: serde_json::Map<String, Value> = t
        .device
        .gauges
        .iter()
        .map(|(k, v)| (k.clone(), json!(v)))
        .collect();
    let heatmap = t.device.heatmap.as_ref().map(|h| {
        let max = h.score.iter().copied().fold(0.0f32, f32::max).max(1e-6);
        json!({
            "layers": h.layers, "experts": h.experts,
            "resident": h.resident.iter().map(|&r| if r != 0 { '1' } else { '0' }).collect::<String>(),
            "heat": h.score.iter().map(|&v| (255.0 * v / max).round() as u8).collect::<Vec<_>>(),
        })
    });
    json!({
        "model": st.cfg.model_name,
        "uptime_s": t.uptime_s,
        "n_slots": t.n_slots,
        "n_ctx": t.n_ctx,
        "load": {"queued": t.load.queued, "prefilling": t.load.prefilling, "decoding": t.load.decoding},
        "stats": {
            "requests_done": s.requests_done, "requests_cancelled": s.requests_cancelled,
            "requests_failed": s.requests_failed, "requests_rejected": s.requests_rejected,
            "prompt_tokens": s.prompt_tokens, "cached_tokens": s.cached_tokens,
            "generated_tokens": s.generated_tokens,
            "prefill_seconds": s.prefill_time.as_secs_f64(),
            "decode_seconds": s.decode_time.as_secs_f64(),
            "prefix_restores": s.prefix_restores,
            "spec_verifies": s.spec_verifies, "spec_drafted": s.spec_drafted,
            "spec_accepted": s.spec_accepted, "spec_rollbacks": s.spec_rollbacks,
        },
        "cache": cache_json(&st.client.cache_metrics()),
        "lifecycle": st.model.status(),
        "spec": spec,
        "router": st.router.as_ref().map(|r| r.stats()),
        "device": {"gauges": gauges, "heatmap": heatmap},
        "host": host_memory().map(|h| json!({
            "total": h.total, "available": h.available, "rss": h.rss,
            "rss_anon": h.rss_anon, "rss_file": h.rss_file,
        })),
        "hw": crate::hw::sample(),
        "backend": st.device,
        "recent": t.recent.iter().rev().map(record_json).collect::<Vec<_>>(),
    })
}

/// Only the suggestions (see [`crate::advice`]).
pub(crate) async fn advice(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(snapshot(&st)["advice"].take())
}

pub(crate) async fn stats(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(snapshot(&st))
}

/// Query of `/api/stats/stream`.
#[derive(serde::Deserialize)]
pub(crate) struct StreamQuery {
    /// Milliseconds between snapshots (default 500, clamped to 200..=60000).
    interval: Option<u64>,
}

/// Period of the stats stream: 500 ms by default, never below 200 ms (the snapshot is not free)
/// or above a minute.
fn stream_period(ms: Option<u64>) -> u64 {
    ms.unwrap_or(500).clamp(200, 60_000)
}

/// The snapshot every `?interval=` ms (500 by default) until the client goes away.
pub(crate) async fn stream(
    State(st): State<Arc<AppState>>,
    Query(q): Query<StreamQuery>,
) -> impl IntoResponse {
    let every = stream_period(q.interval);
    let (tx, rx) = unbounded_channel::<Result<SseEvent, Infallible>>();
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_millis(every));
        loop {
            tick.tick().await;
            let ev = SseEvent::default().data(snapshot(&st).to_string());
            if tx.send(Ok(ev)).is_err() {
                break;
            }
        }
    });
    Sse::new(UnboundedReceiverStream::new(rx)).keep_alive(KeepAlive::default())
}

/// Prometheus text exposition format.
pub(crate) async fn metrics(State(st): State<Arc<AppState>>) -> Response {
    let t = st.client.telemetry();
    let c = st.client.cache_metrics();
    let s = &t.stats;
    let mut o = String::new();
    let mut m = |name: &str, kind: &str, help: &str, samples: &[(&str, f64)]| {
        let _ = writeln!(
            o,
            "# HELP rustico_{name} {help}\n# TYPE rustico_{name} {kind}"
        );
        for (labels, v) in samples {
            let _ = writeln!(o, "rustico_{name}{labels} {v}");
        }
    };
    m(
        "uptime_seconds",
        "gauge",
        "Seconds since the scheduler started.",
        &[("", t.uptime_s)],
    );
    m(
        "requests_total",
        "counter",
        "Finished requests by outcome.",
        &[
            ("{status=\"done\"}", s.requests_done as f64),
            ("{status=\"cancelled\"}", s.requests_cancelled as f64),
            ("{status=\"failed\"}", s.requests_failed as f64),
            ("{status=\"rejected\"}", s.requests_rejected as f64),
        ],
    );
    m(
        "prompt_tokens_total",
        "counter",
        "Prompt tokens received.",
        &[("", s.prompt_tokens as f64)],
    );
    m(
        "prompt_tokens_cached_total",
        "counter",
        "Prompt tokens served from a cache instead of being evaluated.",
        &[("", s.cached_tokens as f64)],
    );
    m(
        "generated_tokens_total",
        "counter",
        "Tokens generated.",
        &[("", s.generated_tokens as f64)],
    );
    m(
        "prefill_seconds_total",
        "counter",
        "Time from admission to first token, summed.",
        &[("", s.prefill_time.as_secs_f64())],
    );
    m(
        "decode_seconds_total",
        "counter",
        "Time from first to last token, summed.",
        &[("", s.decode_time.as_secs_f64())],
    );
    m(
        "slots",
        "gauge",
        "Requests by state.",
        &[
            ("{state=\"queued\"}", t.load.queued as f64),
            ("{state=\"prefilling\"}", t.load.prefilling as f64),
            ("{state=\"decoding\"}", t.load.decoding as f64),
        ],
    );
    m(
        "slots_total",
        "gauge",
        "Configured slots.",
        &[("", t.n_slots as f64)],
    );
    m(
        "spec_total",
        "counter",
        "Speculative decoding: verification passes, drafted and accepted tokens, rollbacks.",
        &[
            ("{what=\"verifies\"}", s.spec_verifies as f64),
            ("{what=\"drafted\"}", s.spec_drafted as f64),
            ("{what=\"accepted\"}", s.spec_accepted as f64),
            ("{what=\"rollbacks\"}", s.spec_rollbacks as f64),
        ],
    );
    m(
        "prefix_restores_total",
        "counter",
        "Requests started from the prefix cache.",
        &[("", c.prefix_restores as f64)],
    );
    m(
        "prefix_restored_tokens_total",
        "counter",
        "Prompt tokens the prefix cache saved.",
        &[("", c.prefix_restored_tokens as f64)],
    );
    if let Some((p, used, budget)) = c.prefix {
        m(
            "prefix_ram_bytes",
            "gauge",
            "Prefix cache RAM tier: bytes used and budget.",
            &[
                ("{kind=\"used\"}", used as f64),
                ("{kind=\"budget\"}", budget as f64),
            ],
        );
        m(
            "prefix_ram_tokens_total",
            "counter",
            "Prefix cache RAM tier: tokens asked and found.",
            &[
                ("{kind=\"asked\"}", p.tokens_asked as f64),
                ("{kind=\"hit\"}", p.tokens_hit as f64),
            ],
        );
    }
    if let Some(d) = c.disk {
        m(
            "prefix_disk_reads_total",
            "counter",
            "Prefix cache disk tier reads.",
            &[
                ("{result=\"hit\"}", d.read_hits as f64),
                ("{result=\"miss\"}", d.read_misses as f64),
            ],
        );
    }
    if let Some((n, g)) = c.ngram {
        m(
            "ngram_contexts",
            "gauge",
            "Contexts in the dynamic n-gram cache.",
            &[("", n as f64)],
        );
        m(
            "ngram_lookups_total",
            "counter",
            "N-gram cache lookups and hits.",
            &[
                ("{result=\"lookup\"}", g.lookups as f64),
                ("{result=\"hit\"}", g.hits as f64),
            ],
        );
    }
    if let Some(h) = host_memory() {
        m(
            "host_memory_bytes",
            "gauge",
            "Host RAM: machine total and available; this process resident, heap and mapped file.",
            &[
                ("{kind=\"total\"}", h.total as f64),
                ("{kind=\"available\"}", h.available as f64),
                ("{kind=\"process_rss\"}", h.rss as f64),
                ("{kind=\"process_anon\"}", h.rss_anon as f64),
                ("{kind=\"process_file\"}", h.rss_file as f64),
            ],
        );
    }
    for (name, v) in &t.device.gauges {
        let kind = if name.ends_with("_bytes") && !name.contains("upload")
            || !name.contains("expert_cache")
        {
            "gauge"
        } else {
            "counter"
        };
        m(
            &format!("device_{name}"),
            kind,
            "Backend gauge.",
            &[("", *v)],
        );
    }
    if let Some(r) = &st.router {
        o.push_str(&r.prometheus());
    }
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], o).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stream_period_is_bounded() {
        assert_eq!(stream_period(None), 500);
        assert_eq!(stream_period(Some(2000)), 2000);
        assert_eq!(stream_period(Some(0)), 200);
        assert_eq!(stream_period(Some(u64::MAX)), 60_000);
    }

    #[test]
    fn host_memory_is_read_from_proc_text() {
        let meminfo =
            "MemTotal:       40761344 kB\nMemFree:  100 kB\nMemAvailable:   28123800 kB\n";
        let status =
            "Name:\trustico\nVmRSS:\t  450808 kB\nRssAnon:\t  165812 kB\nRssFile:\t  284996 kB\n";
        let h = parse_host_memory(meminfo, status);
        assert_eq!(h.total, 40761344 * 1024);
        assert_eq!(h.available, 28123800 * 1024);
        assert_eq!(
            (h.rss, h.rss_anon, h.rss_file),
            (450808 << 10, 165812 << 10, 284996 << 10)
        );
        // A missing key reads as zero rather than failing.
        assert_eq!(parse_host_memory("", "").total, 0);
    }
}

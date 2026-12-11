//! Suggestions from what the server sees of its own use (M14): rules over the monitoring
//! snapshot ([`crate::monitor::snapshot`]) that point at a flag worth changing.
//!
//! Every rule names its evidence and stays silent until there is enough of it (a minute of
//! uptime, ten finished requests): a suggestion from three requests is noise. They are hints,
//! not measurements: `rustico tune` is the tool that measures.

use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Info,
    Warn,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Advice {
    /// Stable name of the rule.
    pub id: &'static str,
    pub level: Level,
    pub title: String,
    /// The evidence, then what to try.
    pub detail: String,
}

impl Advice {
    pub fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "level": if self.level == Level::Warn { "warn" } else { "info" },
            "title": self.title, "detail": self.detail,
        })
    }
}

const MIN_UPTIME_S: f64 = 60.0;
const MIN_REQUESTS: usize = 10;
const GIB: f64 = (1u64 << 30) as f64;
const MIB: f64 = (1u64 << 20) as f64;

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn num(v: &Value, k: &str) -> f64 {
    v[k].as_f64().unwrap_or(0.0)
}

/// The rules that fire on `snap`, in a stable order (warnings first).
pub fn advise(snap: &Value) -> Vec<Advice> {
    let mut out = Vec::new();
    let recent: Vec<&Value> = snap["recent"]
        .as_array()
        .map(|a| a.iter().collect())
        .unwrap_or_default();
    let n_slots = snap["n_slots"].as_u64().unwrap_or(1).max(1) as f64;
    let slot_ctx = num(snap, "n_ctx") / n_slots;
    let enough = num(snap, "uptime_s") >= MIN_UPTIME_S && recent.len() >= MIN_REQUESTS;

    // Memory: this one does not need history, swapping is already happening or about to.
    if let Some(h) = snap["host"].as_object() {
        let avail = h
            .get("available")
            .and_then(Value::as_f64)
            .unwrap_or(f64::MAX);
        let total = h.get("total").and_then(Value::as_f64).unwrap_or(0.0);
        if total > 0.0 && (avail < 2.0 * GIB || avail < 0.05 * total) {
            out.push(Advice {
                id: "ram-low",
                level: Level::Warn,
                title: "Available RAM is low".into(),
                detail: format!(
                    "{:.1} GiB of {:.0} GiB available. The experts live in RAM: if the system swaps, decode slows down by a large factor. Lower --prefix-cache-ram, drop --hugepages/--mlock if set, or close other programs.",
                    avail / GIB,
                    total / GIB
                ),
            });
        }
    }

    // Requests are being refused: the queue limit or the slot count is too small for the load.
    let rejected = snap["stats"]["requests_rejected"].as_u64().unwrap_or(0);
    if rejected > 0 {
        out.push(Advice {
            id: "rejected",
            level: Level::Warn,
            title: "Requests were refused (HTTP 429)".into(),
            detail: format!("{rejected} request(s) found the queue full. Raise --max-queue, or serve more sequences at once with --parallel (each gets ctx / parallel positions)."),
        });
    }

    if enough {
        // Waiting for a slot.
        let waits: Vec<f64> = recent.iter().map(|r| num(r, "queued_ms")).collect();
        let wait = median(waits);
        if wait > 2000.0 {
            let n = n_slots as usize;
            // Slots share the context: more of them only helps if the longest recent prompt
            // (plus room to answer) still fits in each.
            let need = recent
                .iter()
                .map(|r| num(r, "prompt_tokens"))
                .fold(0.0, f64::max)
                + 256.0;
            let total_needed = need * (n + 1) as f64;
            let how = if total_needed <= num(snap, "n_ctx") {
                format!("--parallel {}", n + 1)
            } else {
                // Round up to a multiple of 1024.
                format!(
                    "--parallel {} together with --ctx {}",
                    n + 1,
                    (total_needed / 1024.0).ceil() as usize * 1024
                )
            };
            out.push(Advice {
                id: "queueing",
                level: Level::Warn,
                title: "Requests wait for a free slot".into(),
                detail: format!(
                    "Median wait before admission: {:.1} s over the last {} requests, with {n} slot(s). {how} lets them run together (the slots share the context; the longest recent prompt is {:.0} tokens).",
                    wait / 1e3, recent.len(), need - 256.0
                ),
            });
        }

        // Prompts that do not fit.
        let ctx_hits = recent.iter().filter(|r| r["reason"] == "context").count();
        let near = recent
            .iter()
            .filter(|r| slot_ctx > 0.0 && num(r, "prompt_tokens") >= 0.9 * slot_ctx)
            .count();
        if ctx_hits > 0 || near * 5 >= recent.len() {
            out.push(Advice {
                id: "context-pressure",
                level: Level::Warn,
                title: "Prompts are close to the context limit".into(),
                detail: format!(
                    "{ctx_hits} request(s) ended by running out of context and {near} of the last {} came within 10% of the {:.0}-position slot. Raise --ctx, or lower --parallel (the slots share the context).",
                    recent.len(), slot_ctx
                ),
            });
        }

        // Prefix cache.
        let prompts: Vec<f64> = recent.iter().map(|r| num(r, "prompt_tokens")).collect();
        let cached: f64 = recent.iter().map(|r| num(r, "cached_tokens")).sum();
        let total: f64 = prompts.iter().sum();
        match snap["cache"]["prefix_ram"].as_object() {
            None => {
                let med = median(prompts);
                if med >= 1000.0 && total > 0.0 && cached / total < 0.3 {
                    out.push(Advice {
                        id: "prefix-cache-off",
                        level: Level::Info,
                        title: "Long prompts are evaluated again every time".into(),
                        detail: format!(
                            "Median prompt of {med:.0} tokens and only {:.0}% of the prompt tokens were reused. If your requests share a beginning (system prompt, tool definitions, repository files), --prefix-cache-ram 2G (and --kv-disk-cache DIR to keep it across restarts) turns those into cache hits.",
                            100.0 * cached / total
                        ),
                    });
                }
            }
            Some(p) => {
                let used = p.get("bytes_used").and_then(Value::as_f64).unwrap_or(0.0);
                let budget = p.get("bytes_budget").and_then(Value::as_f64).unwrap_or(0.0);
                let ins = p
                    .get("inserted_blocks")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let ev = p
                    .get("evicted_blocks")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                if budget > 0.0 && used >= 0.9 * budget && ev >= 8.0 && ev >= 0.25 * ins {
                    let disk = !snap["cache"]["prefix_disk"].is_null();
                    out.push(Advice {
                        id: "prefix-cache-full",
                        level: Level::Info,
                        title: "The prefix cache (RAM) is full and evicting".into(),
                        detail: format!(
                            "{ev:.0} of {ins:.0} inserted blocks evicted; {:.0} of {:.0} MiB used. Raise --prefix-cache-ram (RAM permitting){}.",
                            used / MIB, budget / MIB,
                            if disk { "; the disk tier is already on" } else { ", or add --kv-disk-cache DIR so evicted blocks survive on disk" }
                        ),
                    });
                }
            }
        }
    }

    // Expert cache: cumulative gauges, so wait for a meaningful amount of traffic.
    let g = &snap["device"]["gauges"];
    let (hit, miss) = (
        num(g, "expert_cache_hit_bytes"),
        num(g, "expert_cache_miss_bytes"),
    );
    if hit + miss >= 2.0 * GIB && hit / (hit + miss) < 0.6 {
        out.push(Advice {
            id: "expert-cache-cold",
            level: Level::Info,
            title: "The expert cache hits less than 60% of the bytes".into(),
            detail: format!(
                "{:.0}% of the expert bytes came from the VRAM cache. The rest ran on the CPU. A warm start (--expert-stats FILE, kept between runs), a smaller --ctx or KV type q4_0 (more VRAM for experts) raise it; `rustico tune` measures which helps.",
                100.0 * hit / (hit + miss)
            ),
        });
    }

    out.sort_by_key(|a| a.level != Level::Warn);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(prompt: f64, cached: f64, queued_ms: f64, reason: &str) -> Value {
        json!({"prompt_tokens": prompt, "cached_tokens": cached, "queued_ms": queued_ms, "reason": reason})
    }

    fn snap(recent: Vec<Value>) -> Value {
        json!({
            "uptime_s": 600.0, "n_slots": 1, "n_ctx": 16384,
            "stats": {"requests_rejected": 0}, "cache": {"prefix_ram": null, "prefix_disk": null},
            "device": {"gauges": {}}, "host": {"total": 3.2e10, "available": 2.0e10},
            "recent": recent,
        })
    }

    fn ids(a: &[Advice]) -> Vec<&'static str> {
        a.iter().map(|a| a.id).collect()
    }

    #[test]
    fn a_quiet_healthy_server_gets_no_advice() {
        let s = snap((0..20).map(|_| rec(200.0, 150.0, 5.0, "stop")).collect());
        assert!(advise(&s).is_empty());
    }

    #[test]
    fn nothing_is_said_without_enough_evidence() {
        // Slow queue, but only three requests and a young server.
        let s = snap((0..3).map(|_| rec(200.0, 0.0, 9000.0, "stop")).collect());
        assert!(advise(&s).is_empty());
        let mut young = snap((0..20).map(|_| rec(200.0, 0.0, 9000.0, "stop")).collect());
        young["uptime_s"] = json!(20.0);
        assert!(advise(&young).is_empty());
    }

    #[test]
    fn queueing_and_context_pressure_are_reported_with_numbers() {
        let s = snap((0..12).map(|_| rec(15000.0, 0.0, 6000.0, "stop")).collect());
        let a = advise(&s);
        assert!(
            ids(&a).contains(&"queueing") && ids(&a).contains(&"context-pressure"),
            "{a:?}"
        );
        let q = a.iter().find(|a| a.id == "queueing").unwrap();
        assert!(
            q.detail.contains("6.0 s") && q.detail.contains("--parallel 2"),
            "{}",
            q.detail
        );
        let ended = snap(
            (0..12)
                .map(|i| rec(300.0, 0.0, 0.0, if i == 0 { "context" } else { "stop" }))
                .collect(),
        );
        assert!(ids(&advise(&ended)).contains(&"context-pressure"));
    }

    #[test]
    fn long_unreused_prompts_suggest_the_prefix_cache_only_if_it_is_off() {
        let s = snap((0..15).map(|_| rec(4000.0, 100.0, 5.0, "stop")).collect());
        assert!(ids(&advise(&s)).contains(&"prefix-cache-off"));
        // Same traffic, but mostly reused: nothing to say.
        let ok = snap((0..15).map(|_| rec(4000.0, 3800.0, 5.0, "stop")).collect());
        assert!(!ids(&advise(&ok)).contains(&"prefix-cache-off"));
        // With the cache on and full, the advice is to make it bigger.
        let mut full = snap((0..15).map(|_| rec(4000.0, 3800.0, 5.0, "stop")).collect());
        full["cache"]["prefix_ram"] = json!({"bytes_used": 2.0e9, "bytes_budget": 2.1e9, "inserted_blocks": 100, "evicted_blocks": 40});
        let a = advise(&full);
        assert_eq!(ids(&a), ["prefix-cache-full"]);
        assert!(a[0].detail.contains("--kv-disk-cache"));
        full["cache"]["prefix_disk"] = json!({"read_hits": 1});
        assert!(advise(&full)[0].detail.contains("already on"));
    }

    #[test]
    fn refusals_low_memory_and_cold_expert_cache_need_no_history() {
        let mut s = snap(vec![]);
        s["stats"]["requests_rejected"] = json!(3);
        s["host"]["available"] = json!(1.0e9);
        s["device"]["gauges"] =
            json!({"expert_cache_hit_bytes": 1.0e9, "expert_cache_miss_bytes": 4.0e9});
        let a = advise(&s);
        assert_eq!(
            ids(&a),
            ["ram-low", "rejected", "expert-cache-cold"],
            "warnings first, then info"
        );
        assert!(a[2].detail.contains("20%"));
        // A warm cache and little traffic: silent.
        let mut ok = snap(vec![]);
        ok["device"]["gauges"] =
            json!({"expert_cache_hit_bytes": 9.0e9, "expert_cache_miss_bytes": 1.0e9});
        assert!(advise(&ok).is_empty());
    }
}

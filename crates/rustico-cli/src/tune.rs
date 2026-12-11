//! `rustico tune`: picks the serving flags for a usage profile by measuring.
//!
//! 1. The memory planner (no model loaded) turns the profile into a few *candidate* configurations
//!    and discards those that do not fit: the profile as it is, a quantized KV cache that frees
//!    VRAM for experts, a larger VRAM budget when the GPU has room, a larger prefill batch.
//! 2. Each candidate is run as a real `rustico serve` child process (fresh caches, so no candidate
//!    inherits another's warm state) and driven with a synthetic workload of the profile, over
//!    HTTP, with the server's own timings.
//! 3. The profile defaults are measured twice, first and last: their difference is the noise
//!    (thermal throttling) of this session. A candidate wins only if its score beats the defaults
//!    by more than that noise and 5%; otherwise the answer is "keep the profile as it is".
//!
//! The workloads are synthetic stand-ins (repeated code-like text), so they measure speed and
//! cache behaviour, not answer quality.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::profile::{self, Profile};

#[derive(clap::Args)]
pub struct Args {
    /// First (or only) .gguf file of the model.
    #[arg(long)]
    model: PathBuf,
    /// Extra split files with non-standard names.
    #[arg(long = "split", value_name = "FILE")]
    splits: Vec<PathBuf>,
    /// Usage profile to tune for.
    #[arg(long, value_enum)]
    profile: Profile,
    /// Fewer candidates and a shorter workload (~2 min per candidate less).
    #[arg(long)]
    quick: bool,
    /// Port the candidate servers listen on.
    #[arg(long, default_value_t = 8199)]
    port: u16,
    /// VRAM budget of the baseline (default: as `rustico serve`).
    #[arg(long, default_value = "5.8G")]
    vram_budget: String,
    /// Where the report is written (default: `$RUSTICO_CACHE`, `~/.cache/rustico`).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Only print the candidates the planner proposes; start nothing.
    #[arg(long)]
    plan_only: bool,
    /// Flags passed to every candidate `rustico serve` (after `--`).
    #[arg(last = true)]
    extra: Vec<String>,
}

// ---------------------------------------------------------------------------------------------
// Candidates

#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub name: &'static str,
    pub why: String,
    pub flags: Vec<String>,
    /// Experts the VRAM cache holds per layer / share of the expert bytes (from the planner).
    pub slots: usize,
    pub cached: f64,
}

/// What the planner says about one configuration.
#[derive(Clone, Copy, Debug)]
pub struct PlanView {
    pub slots: usize,
    pub cached: f64,
}

/// The candidates for a profile, given what the planner reported for each variant (`None`: it
/// did not fit). The baseline is always first. At most `max` are returned.
pub fn candidates(
    p: Profile,
    base: PlanView,
    kv_q4: Option<PlanView>,
    big: Option<(PlanView, String)>,
    batch: Option<PlanView>,
    max: usize,
) -> Vec<Candidate> {
    let mut v = vec![Candidate {
        name: "profile",
        why: "the profile as it is".into(),
        flags: vec![],
        slots: base.slots,
        cached: base.cached,
    }];
    if let Some(k) = kv_q4
        && k.slots as f64 >= base.slots as f64 * 1.08 + 1.0
    {
        v.push(Candidate {
            name: "kv-q4",
            why: format!(
                "q4_0 KV frees VRAM: {} → {} expert slots per layer",
                base.slots, k.slots
            ),
            flags: ["--cache-type-k", "q4_0", "--cache-type-v", "q4_0"]
                .map(String::from)
                .to_vec(),
            slots: k.slots,
            cached: k.cached,
        });
    }
    if let Some((b, budget)) = big
        && b.slots > base.slots
    {
        v.push(Candidate {
            name: "big-budget",
            why: format!(
                "the GPU has room: --vram-budget {budget} → {} slots per layer",
                b.slots
            ),
            flags: vec!["--vram-budget".into(), budget],
            slots: b.slots,
            cached: b.cached,
        });
    }
    // Long prompts are prefill-bound: a bigger chunk may help them; chat and batch do not care.
    if matches!(p, Profile::Coding | Profile::Agent)
        && let Some(b) = batch
    {
        v.push(Candidate {
            name: "batch-1024",
            why: "prefill in chunks of 1024 tokens (long prompts)".into(),
            flags: vec!["--batch".into(), "1024".into()],
            slots: b.slots,
            cached: b.cached,
        });
    }
    v.truncate(max.max(1));
    v
}

// ---------------------------------------------------------------------------------------------
// Workloads

/// One chat request of a workload.
#[derive(Clone, Debug)]
pub struct Req {
    pub messages: Vec<(&'static str, String)>,
    pub max_tokens: usize,
    /// Expected to share a prefix with an earlier request (its prefill should be cheap).
    pub warm: bool,
}

/// Requests run one after the other (`concurrent: false`) or all at once.
#[derive(Clone, Debug)]
pub struct Phase {
    pub reqs: Vec<Req>,
    pub concurrent: bool,
}

/// About `tokens` tokens of code-like text (≈ 3.5 characters per token), deterministic.
pub fn code_text(tokens: usize, seed: usize) -> String {
    let mut s = String::new();
    let mut i = seed * 1000;
    while s.len() < tokens * 7 / 2 {
        s += &format!(
            "fn handler_{i}(state: &mut State, x: u32) -> u32 {{ state.count += x; x * {} + {} }}\n",
            i % 13 + 2,
            i % 7
        );
        i += 1;
    }
    s
}

fn req(messages: Vec<(&'static str, String)>, warm: bool) -> Req {
    Req {
        messages,
        max_tokens: 48,
        warm,
    }
}

pub fn workload(p: Profile, quick: bool) -> Vec<Phase> {
    let seq = |reqs| Phase {
        reqs,
        concurrent: false,
    };
    let par = |reqs| Phase {
        reqs,
        concurrent: true,
    };
    let slots = profile::preset(p).parallel;
    match p {
        Profile::Chat => {
            let turns = if quick { 4 } else { 6 };
            let mut hist = vec![("system", "You are a helpful assistant.".to_string())];
            let mut reqs = Vec::new();
            for t in 0..turns {
                hist.push((
                    "user",
                    format!(
                        "Question {t}: explain in a few words why the number {} is interesting.",
                        t * 7 + 3
                    ),
                ));
                reqs.push(req(hist.clone(), t > 0));
                hist.push(("assistant", format!("Because it is the answer number {t}, which people usually find curious for several reasons worth discussing.")));
            }
            vec![seq(reqs)]
        }
        Profile::Coding => {
            let n = if quick { 3 } else { 5 };
            let doc = format!(
                "Here is the repository:\n{}",
                code_text(if quick { 2000 } else { 3000 }, 1)
            );
            let reqs = (0..=n)
                .map(|i| {
                    req(
                        vec![
                            ("system", doc.clone()),
                            (
                                "user",
                                format!("In one sentence, what does handler_{} do?", i * 3),
                            ),
                        ],
                        i > 0,
                    )
                })
                .collect();
            vec![seq(reqs)]
        }
        Profile::Agent => {
            let sys = format!(
                "You are an agent. Tools:\n{}",
                code_text(if quick { 1000 } else { 1500 }, 2)
            );
            let calls = if quick { 3 } else { 5 };
            let mut hist = vec![
                ("system", sys.clone()),
                ("user", "Task: inspect the handlers.".to_string()),
            ];
            let mut reqs = Vec::new();
            for c in 0..calls {
                reqs.push(req(hist.clone(), c > 0));
                hist.push(("assistant", format!("CALL tool_{c}")));
                hist.push(("user", format!("RESULT {c}: {}", code_text(100, 10 + c))));
            }
            let tasks = (0..slots.max(2))
                .map(|i| {
                    req(
                        vec![
                            ("system", sys.clone()),
                            ("user", format!("Task {i}: list one handler.")),
                        ],
                        true,
                    )
                })
                .collect();
            vec![seq(reqs), par(tasks)]
        }
        Profile::Batch => {
            let rounds = if quick { 1 } else { 2 };
            (0..rounds)
                .map(|r| {
                    par((0..slots)
                        .map(|i| {
                            req(
                                vec![(
                                    "user",
                                    format!("Summarize: {}", code_text(250, r * 10 + i)),
                                )],
                                false,
                            )
                        })
                        .collect())
                })
                .collect()
        }
    }
}

// ---------------------------------------------------------------------------------------------
// HTTP (blocking, `Connection: close`, JSON bodies with a Content-Length)

fn http(
    addr: &str,
    method: &str,
    path: &str,
    body: Option<&str>,
    timeout: Duration,
) -> Result<(u16, String)> {
    let mut s = TcpStream::connect(addr).with_context(|| format!("connecting to {addr}"))?;
    s.set_read_timeout(Some(timeout))?;
    let body = body.unwrap_or("");
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    let mut r = BufReader::new(s);
    let mut line = String::new();
    r.read_line(&mut line)?;
    let status: u16 = line
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse().ok())
        .context("bad status line")?;
    let mut len = None;
    loop {
        line.clear();
        if r.read_line(&mut line)? == 0 || line == "\r\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':')
            && k.eq_ignore_ascii_case("content-length")
        {
            len = v.trim().parse::<usize>().ok();
        }
    }
    let mut out = Vec::new();
    match len {
        Some(n) => r.take(n as u64).read_to_end(&mut out)?,
        None => r.read_to_end(&mut out)?,
    };
    Ok((status, String::from_utf8_lossy(&out).into_owned()))
}

/// What the server reported for one request.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Done {
    pub prompt_ms: f64,
    pub cache_n: usize,
    pub prompt_n: usize,
    pub predicted_n: usize,
    pub tps: f64,
    pub wall_s: f64,
}

pub fn parse_done(body: &str, wall_s: f64) -> Result<Done> {
    let v: Value = serde_json::from_str(body).context("response is not JSON")?;
    let t = &v["timings"];
    if t.is_null() {
        bail!(
            "no timings in the response: {}",
            body.chars().take(200).collect::<String>()
        );
    }
    Ok(Done {
        prompt_ms: t["prompt_ms"].as_f64().unwrap_or(0.0),
        cache_n: t["cache_n"].as_u64().unwrap_or(0) as usize,
        prompt_n: t["prompt_n"].as_u64().unwrap_or(0) as usize,
        predicted_n: t["predicted_n"].as_u64().unwrap_or(0) as usize,
        tps: t["predicted_per_second"].as_f64().unwrap_or(0.0),
        wall_s,
    })
}

fn send(addr: &str, r: &Req) -> Result<Done> {
    let body = json!({
        "messages": r.messages.iter().map(|(role, c)| json!({"role": role, "content": c})).collect::<Vec<_>>(),
        "max_tokens": r.max_tokens, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": false},
    })
    .to_string();
    let t0 = Instant::now();
    let (st, resp) = http(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&body),
        Duration::from_secs(1800),
    )?;
    if st != 200 {
        bail!("HTTP {st}: {}", resp.chars().take(300).collect::<String>());
    }
    parse_done(&resp, t0.elapsed().as_secs_f64())
}

// ---------------------------------------------------------------------------------------------
// Metrics and scoring

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Metrics {
    /// Median decode speed of the sequential requests.
    pub tps: f64,
    /// Median prefill time of the requests that should hit a cache (ms); 0 if none.
    pub warm_ms: f64,
    /// Share of those requests' prompt tokens that came from the prefix cache.
    pub hit: f64,
    /// Tokens per second over the concurrent phases (0 if none).
    pub throughput: f64,
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// `runs[i]` are the results of phase `i`, in request order.
pub fn summarize(phases: &[Phase], runs: &[Vec<Done>]) -> Metrics {
    let (mut tps, mut warm, mut thr) = (vec![], vec![], vec![]);
    let (mut cached, mut total) = (0usize, 0usize);
    for (ph, rs) in phases.iter().zip(runs) {
        if ph.concurrent {
            let wall = rs.iter().map(|d| d.wall_s).fold(0.0, f64::max);
            let toks: usize = rs.iter().map(|d| d.predicted_n).sum();
            if wall > 0.0 {
                thr.push(toks as f64 / wall);
            }
        } else {
            tps.extend(rs.iter().filter(|d| d.tps > 0.0).map(|d| d.tps));
        }
        for (rq, d) in ph.reqs.iter().zip(rs) {
            if rq.warm {
                warm.push(d.prompt_ms);
                cached += d.cache_n;
                total += d.cache_n + d.prompt_n;
            }
        }
    }
    let mut all_tps = tps;
    if all_tps.is_empty() {
        // Only concurrent phases (batch): the per-request speed is still informative.
        all_tps = runs
            .iter()
            .flatten()
            .filter(|d| d.tps > 0.0)
            .map(|d| d.tps)
            .collect();
    }
    Metrics {
        tps: median(&mut all_tps),
        warm_ms: median(&mut warm),
        hit: if total > 0 {
            cached as f64 / total as f64
        } else {
            0.0
        },
        throughput: median(&mut thr),
    }
}

/// Weights of (decode speed, prefill latency of warm requests, concurrent throughput).
fn weights(p: Profile) -> (f64, f64, f64) {
    match p {
        Profile::Chat => (0.5, 0.5, 0.0),
        Profile::Coding => (0.3, 0.7, 0.0),
        Profile::Agent => (0.25, 0.35, 0.4),
        Profile::Batch => (0.0, 0.0, 1.0),
    }
}

/// Score of `m` relative to `base` (1.0 = as good): the weighted mean, over the metrics the
/// profile cares about and the baseline has, of the ratios (rates: m / base; latencies: base / m).
pub fn score(p: Profile, m: &Metrics, base: &Metrics) -> f64 {
    let (wt, wl, wp) = weights(p);
    let ratio = |a: f64, b: f64| if a > 0.0 && b > 0.0 { a / b } else { 1.0 };
    let terms = [
        (wt, base.tps, ratio(m.tps, base.tps)),
        (wl, base.warm_ms, ratio(base.warm_ms, m.warm_ms)),
        (wp, base.throughput, ratio(m.throughput, base.throughput)),
    ];
    let (mut sum, mut w) = (0.0, 0.0);
    for (weight, present, r) in terms {
        if weight > 0.0 && present > 0.0 {
            sum += weight * r;
            w += weight;
        }
    }
    if w > 0.0 { sum / w } else { 1.0 }
}

#[derive(Debug, PartialEq)]
pub enum Verdict {
    /// Keep the profile as it is: nothing beat it by more than the noise.
    KeepProfile {
        noise: f64,
    },
    Adopt {
        index: usize,
        gain: f64,
        noise: f64,
    },
}

/// `scores[0]` is the profile's first measurement (1.0 by definition), `repeat` its last one,
/// `scores[1..]` the candidates (relative to the mean of the two baseline measurements).
pub fn decide(scores: &[f64], repeat: Option<f64>) -> Verdict {
    let noise = repeat.map_or(0.0, |r| (r - 1.0).abs());
    let margin = noise.max(0.05);
    let best = scores
        .iter()
        .enumerate()
        .skip(1)
        .max_by(|a, b| a.1.total_cmp(b.1));
    match best {
        Some((i, &s)) if s - 1.0 > margin => Verdict::Adopt {
            index: i,
            gain: s - 1.0,
            noise,
        },
        _ => Verdict::KeepProfile { noise },
    }
}

// ---------------------------------------------------------------------------------------------
// Running the candidates

struct Server {
    child: Child,
    log: PathBuf,
}

impl Server {
    fn start(a: &Args, flags: &[String], dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        let log = dir.join("serve.log");
        let f = std::fs::File::create(&log)?;
        let mut c = Command::new(std::env::current_exe()?);
        c.arg("serve").arg("--model").arg(&a.model);
        for s in &a.splits {
            c.arg("--split").arg(s);
        }
        c.args(["--profile", a.profile.name(), "--port", &a.port.to_string()]);
        c.args(["--vram-budget", &a.vram_budget]);
        // Fresh caches: a candidate must not start from another one's warm state.
        c.arg("--expert-stats").arg(dir.join("experts.bin"));
        if profile::preset(a.profile).disk_cache {
            c.arg("--kv-disk-cache").arg(dir.join("kv"));
        }
        c.args(flags).args(&a.extra);
        c.stdout(Stdio::null()).stderr(f);
        Ok(Self {
            child: c.spawn().context("starting `rustico serve`")?,
            log,
        })
    }

    fn wait_ready(&mut self, addr: &str) -> Result<()> {
        let t0 = Instant::now();
        loop {
            if let Some(st) = self.child.try_wait()? {
                bail!(
                    "the server exited ({st}); log {}:\n{}",
                    self.log.display(),
                    tail(&self.log)
                );
            }
            if http(addr, "GET", "/health", None, Duration::from_secs(2))
                .is_ok_and(|(s, _)| s == 200)
            {
                return Ok(());
            }
            if t0.elapsed() > Duration::from_secs(900) {
                bail!("the server did not become ready in 15 minutes");
            }
            std::thread::sleep(Duration::from_millis(500));
        }
    }

    /// Ctrl-C (the server saves its statistics on it), then kill after a minute.
    fn stop(mut self) {
        let _ = Command::new("kill")
            .args(["-INT", &self.child.id().to_string()])
            .status();
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(60) {
            if self.child.try_wait().ok().flatten().is_some() {
                return;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn tail(p: &Path) -> String {
    let t = std::fs::read_to_string(p).unwrap_or_default();
    t.lines()
        .rev()
        .take(12)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<Vec<_>>()
        .join("\n")
}

fn measure(a: &Args, flags: &[String], dir: &Path) -> Result<(Metrics, Vec<Phase>)> {
    let addr = format!("127.0.0.1:{}", a.port);
    let mut srv = Server::start(a, flags, dir)?;
    let result = (|| {
        srv.wait_ready(&addr)?;
        // Warm-up: CUDA context, JIT, first-touch of the weights. Not counted.
        send(
            &addr,
            &Req {
                messages: vec![("user", "Hi".into())],
                max_tokens: 8,
                warm: false,
            },
        )?;
        let phases = workload(a.profile, a.quick);
        let mut runs = Vec::new();
        for ph in &phases {
            let rs: Vec<Done> = if ph.concurrent {
                std::thread::scope(|s| {
                    let hs: Vec<_> = ph.reqs.iter().map(|r| s.spawn(|| send(&addr, r))).collect();
                    hs.into_iter()
                        .map(|h| h.join().expect("request thread"))
                        .collect::<Result<Vec<_>>>()
                })?
            } else {
                ph.reqs
                    .iter()
                    .map(|r| send(&addr, r))
                    .collect::<Result<Vec<_>>>()?
            };
            runs.push(rs);
        }
        Ok((summarize(&phases, &runs), phases))
    })();
    srv.stop();
    result
}

// ---------------------------------------------------------------------------------------------
// Driver

fn plan_view(p: &rustico_moe::Plan) -> PlanView {
    PlanView {
        slots: p.slots_per_layer(),
        cached: p.cached_fraction(),
    }
}

fn propose(a: &Args) -> Result<Vec<Candidate>> {
    use rustico_moe::{PlanOptions, parse_size};
    let (m, cfg) = crate::load::open(&a.model, &a.splits)?;
    let d = rustico_model::qwen4exp::Dims::from_config(&cfg);
    let s = profile::preset(a.profile);
    let try_plan = |budget: u64, kv: &str, batch: usize| -> Option<PlanView> {
        let mut o = PlanOptions::new(budget, s.ctx / s.parallel.max(1));
        o.n_seq = s.parallel.max(1);
        o.cache_k = crate::inspect::cache_type(kv).ok()?;
        o.cache_v = o.cache_k;
        o.max_batch = batch;
        crate::inspect::plan_kv("auto", &m, &d, &mut o)
            .ok()
            .map(|p| plan_view(&p))
    };
    let budget = parse_size(&a.vram_budget)?;
    let base =
        try_plan(budget, "q8_0", 512).context("the profile does not fit in the VRAM budget")?;
    let free = free_vram();
    // More budget only if the GPU has more than a gibibyte of room beyond it.
    let big = free.filter(|f| *f > budget + (1 << 30)).and_then(|f| {
        let b = f - (512 << 20);
        try_plan(b, "q8_0", 512).map(|v| (v, format!("{:.1}G", b as f64 / (1u64 << 30) as f64)))
    });
    Ok(candidates(
        a.profile,
        base,
        try_plan(budget, "q4_0", 512),
        big,
        try_plan(budget, "q8_0", 1024),
        if a.quick { 2 } else { 4 },
    ))
}

#[cfg(feature = "cuda")]
fn free_vram() -> Option<u64> {
    rustico_cuda::hwbench::device_summary(0)
        .ok()
        .map(|d| d.free_mem as u64)
}

#[cfg(not(feature = "cuda"))]
fn free_vram() -> Option<u64> {
    None
}

fn cmdline(a: &Args, flags: &[String]) -> String {
    let mut s = format!(
        "rustico serve --model {} --profile {}",
        a.model.display(),
        a.profile.name()
    );
    if a.vram_budget != "5.8G" && !flags.iter().any(|f| f == "--vram-budget") {
        s += &format!(" --vram-budget {}", a.vram_budget);
    }
    for f in flags.iter().chain(&a.extra) {
        s += &format!(" {f}");
    }
    s
}

pub fn run(a: &Args) -> Result<()> {
    let cands = propose(a)?;
    eprintln!("profile {} — {}", a.profile.name(), a.profile.about());
    eprintln!("candidates (memory planner, nothing loaded yet):");
    for c in &cands {
        eprintln!(
            "  {:<11} {} slots/layer ({:.1}% of the experts) — {}",
            c.name,
            c.slots,
            c.cached * 100.0,
            c.why
        );
    }
    if a.plan_only {
        return Ok(());
    }
    let out = a.out.clone().unwrap_or_else(profile::cache_dir);
    let tmp = out.join("tune-run");
    let _ = std::fs::remove_dir_all(&tmp);
    // Order: profile, candidates…, profile again (the noise of the session).
    let mut order: Vec<(String, &Candidate)> =
        cands.iter().map(|c| (c.name.to_string(), c)).collect();
    order.push(("profile (again)".into(), &cands[0]));
    let mut results: Vec<Metrics> = Vec::new();
    for (i, (name, c)) in order.iter().enumerate() {
        eprintln!("[{}/{}] measuring {name} …", i + 1, order.len());
        let t0 = Instant::now();
        let (m, _) = measure(a, &c.flags, &tmp.join(format!("run{i}")))?;
        eprintln!(
            "      {:.1} tok/s, warm prefill {:.0} ms, prefix hit {:.0}%, throughput {:.1} tok/s ({:.0} s)",
            m.tps,
            m.warm_ms,
            m.hit * 100.0,
            m.throughput,
            t0.elapsed().as_secs_f64()
        );
        results.push(m);
    }
    let _ = std::fs::remove_dir_all(&tmp);
    let first = results[0];
    let repeat = results
        .last()
        .copied()
        .filter(|_| results.len() > 1)
        .map(|m| score(a.profile, &m, &first));
    // Candidates are scored against the mean of the two baseline measurements.
    let base = match repeat {
        Some(_) => {
            let r = results[results.len() - 1];
            Metrics {
                tps: (first.tps + r.tps) / 2.0,
                warm_ms: (first.warm_ms + r.warm_ms) / 2.0,
                hit: (first.hit + r.hit) / 2.0,
                throughput: (first.throughput + r.throughput) / 2.0,
            }
        }
        None => first,
    };
    let mut scores = vec![1.0];
    for m in &results[1..cands.len()] {
        scores.push(score(a.profile, m, &base));
    }
    let verdict = decide(&scores, repeat);
    let report = report(a, &cands, &results, &scores, repeat, &verdict);
    println!("{report}");
    std::fs::create_dir_all(&out)?;
    let file = out.join(format!("tune-{}-{}.md", a.profile.name(), chrono_stamp()));
    std::fs::write(&file, &report)?;
    eprintln!("report written to {}", file.display());
    Ok(())
}

fn chrono_stamp() -> String {
    let s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    format!("{s}")
}

fn report(
    a: &Args,
    cands: &[Candidate],
    results: &[Metrics],
    scores: &[f64],
    repeat: Option<f64>,
    v: &Verdict,
) -> String {
    let mut o = format!(
        "# rustico tune — profile {}\n\nModel: `{}`{}\n\n",
        a.profile.name(),
        a.model.display(),
        if a.quick { " (quick)" } else { "" }
    );
    o += "| configuration | tok/s | warm prefill ms | prefix hit | throughput tok/s | score |\n|---|--:|--:|--:|--:|--:|\n";
    for (i, m) in results.iter().enumerate() {
        let (name, sc) = if i < cands.len() {
            (cands[i].name.to_string(), scores[i])
        } else {
            ("profile (again)".to_string(), repeat.unwrap_or(1.0))
        };
        o += &format!(
            "| {name} | {:.1} | {:.0} | {:.0}% | {:.1} | {sc:.3} |\n",
            m.tps,
            m.warm_ms,
            m.hit * 100.0,
            m.throughput
        );
    }
    o += "\n";
    match v {
        Verdict::KeepProfile { noise } => {
            o += &format!(
                "**Result: keep the profile as it is** (nothing beat it by more than the margin; noise between the two baseline runs: {:.1}%).\n\n```\n{}\n```\n",
                noise * 100.0,
                cmdline(a, &[])
            );
        }
        Verdict::Adopt { index, gain, noise } => {
            o += &format!(
                "**Result: {}** scores {:.1}% above the profile (noise {:.1}%).\n\n```\n{}\n```\n",
                cands[*index].name,
                gain * 100.0,
                noise * 100.0,
                cmdline(a, &cands[*index].flags)
            );
        }
    }
    o += "\nThe workload is synthetic (repeated code-like text): it measures speed and cache behaviour, not answer quality. \
          A laptop that throttles makes small differences meaningless; the margin above already includes the drift seen between the two baseline runs.\n";
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pv(slots: usize) -> PlanView {
        PlanView {
            slots,
            cached: slots as f64 / 256.0,
        }
    }

    #[test]
    fn candidates_keep_the_baseline_first_and_only_real_gains() {
        let c = candidates(Profile::Coding, pv(60), Some(pv(75)), None, Some(pv(60)), 4);
        let names: Vec<_> = c.iter().map(|c| c.name).collect();
        assert_eq!(names, ["profile", "kv-q4", "batch-1024"]);
        assert!(c[0].flags.is_empty());
        // A KV type that frees no worthwhile VRAM is not worth a measurement.
        let c = candidates(Profile::Chat, pv(60), Some(pv(61)), None, Some(pv(60)), 4);
        assert_eq!(c.len(), 1);
        // Chat and batch do not get the big prefill chunk.
        assert!(
            !candidates(Profile::Batch, pv(60), None, None, Some(pv(60)), 4)
                .iter()
                .any(|c| c.name == "batch-1024")
        );
        // A bigger budget is a candidate only if it buys slots; `max` truncates, baseline stays.
        let big = Some((pv(120), "10.0G".to_string()));
        let c = candidates(Profile::Agent, pv(60), Some(pv(80)), big, Some(pv(60)), 2);
        assert_eq!(
            c.iter().map(|c| c.name).collect::<Vec<_>>(),
            ["profile", "kv-q4"]
        );
    }

    #[test]
    fn workloads_have_the_shape_of_their_profile() {
        let chat = workload(Profile::Chat, false);
        assert_eq!(chat.len(), 1);
        assert_eq!(chat[0].reqs.len(), 6);
        // History only grows, so each turn is a prefix of the next: the first is cold, the rest warm.
        assert!(!chat[0].reqs[0].warm && chat[0].reqs[1..].iter().all(|r| r.warm));
        assert!(
            chat[0]
                .reqs
                .windows(2)
                .all(|w| w[1].messages.len() > w[0].messages.len()
                    && w[1].messages[..w[0].messages.len()] == w[0].messages[..])
        );
        let coding = workload(Profile::Coding, true);
        assert!(
            coding[0]
                .reqs
                .windows(2)
                .all(|w| w[0].messages[0] == w[1].messages[0]),
            "same repository in every request"
        );
        let agent = workload(Profile::Agent, true);
        assert!(agent.iter().any(|p| p.concurrent) && agent.iter().any(|p| !p.concurrent));
        let batch = workload(Profile::Batch, true);
        assert!(
            batch
                .iter()
                .all(|p| p.concurrent && p.reqs.len() == profile::preset(Profile::Batch).parallel)
        );
        // Every request fits the slot of its profile (≈ 3.5 characters per token).
        for p in profile::ALL {
            let slot = profile::preset(p).ctx / profile::preset(p).parallel;
            for ph in workload(p, false) {
                for r in ph.reqs {
                    let chars: usize = r.messages.iter().map(|m| m.1.len()).sum();
                    assert!(
                        chars * 2 / 7 + r.max_tokens < slot,
                        "{} request of ~{} tokens",
                        p.name(),
                        chars * 2 / 7
                    );
                }
            }
        }
    }

    #[test]
    fn code_text_is_deterministic_and_about_the_right_size() {
        assert_eq!(code_text(500, 3), code_text(500, 3));
        assert_ne!(code_text(500, 3), code_text(500, 4));
        let n = code_text(1000, 1).len();
        assert!((3500..4000).contains(&n), "{n}");
    }

    #[test]
    fn done_is_read_from_the_server_timings() {
        let b = r#"{"choices":[],"timings":{"cache_n":512,"prompt_n":100,"prompt_ms":820.5,"predicted_n":48,"predicted_ms":1500.0,"predicted_per_second":31.3}}"#;
        let d = parse_done(b, 2.5).unwrap();
        assert_eq!((d.cache_n, d.prompt_n, d.predicted_n), (512, 100, 48));
        assert!(
            (d.prompt_ms - 820.5).abs() < 1e-9 && (d.tps - 31.3).abs() < 1e-9 && d.wall_s == 2.5
        );
        assert!(parse_done("{}", 1.0).is_err());
        assert!(parse_done("nope", 1.0).is_err());
    }

    fn done(prompt_ms: f64, cache: usize, prompt: usize, pred: usize, tps: f64, wall: f64) -> Done {
        Done {
            prompt_ms,
            cache_n: cache,
            prompt_n: prompt,
            predicted_n: pred,
            tps,
            wall_s: wall,
        }
    }

    #[test]
    fn summaries_separate_cold_warm_and_concurrent_requests() {
        let r = |warm| Req {
            messages: vec![],
            max_tokens: 1,
            warm,
        };
        let phases = vec![
            Phase {
                reqs: vec![r(false), r(true), r(true)],
                concurrent: false,
            },
            Phase {
                reqs: vec![r(true), r(true)],
                concurrent: true,
            },
        ];
        let runs = vec![
            vec![
                done(9000.0, 0, 3000, 48, 30.0, 11.0),
                done(400.0, 3000, 20, 48, 32.0, 2.0),
                done(600.0, 3000, 20, 48, 34.0, 2.0),
            ],
            vec![
                done(500.0, 3000, 20, 48, 20.0, 4.0),
                done(700.0, 3000, 20, 48, 20.0, 4.0),
            ],
        ];
        let m = summarize(&phases, &runs);
        assert_eq!(m.tps, 32.0, "median of the sequential requests only");
        assert_eq!(
            m.warm_ms, 600.0,
            "the cold first request is not in the warm median: 400,500,600,700 → 600 (upper)"
        );
        assert!(m.hit > 0.99);
        assert!((m.throughput - 24.0).abs() < 1e-9, "96 tokens in 4 s");
    }

    #[test]
    fn scores_weigh_what_the_profile_cares_about() {
        let base = Metrics {
            tps: 30.0,
            warm_ms: 1000.0,
            hit: 0.9,
            throughput: 0.0,
        };
        // Faster prefill only: great for coding (0.7 weight), modest for chat (0.5).
        let m = Metrics {
            warm_ms: 500.0,
            ..base
        };
        assert!((score(Profile::Coding, &m, &base) - (0.3 + 0.7 * 2.0)).abs() < 1e-9);
        assert!((score(Profile::Chat, &m, &base) - (0.5 + 0.5 * 2.0)).abs() < 1e-9);
        // Batch only looks at throughput; a baseline without it leaves the score neutral.
        assert_eq!(score(Profile::Batch, &m, &base), 1.0);
        let bt = Metrics {
            throughput: 50.0,
            ..base
        };
        assert!(
            (score(
                Profile::Batch,
                &Metrics {
                    throughput: 60.0,
                    ..bt
                },
                &bt
            ) - 1.2)
                .abs()
                < 1e-9
        );
        assert_eq!(score(Profile::Coding, &base, &base), 1.0);
    }

    #[test]
    fn a_candidate_must_beat_the_noise_to_be_adopted() {
        // 8% better with a quiet session: adopted.
        assert_eq!(
            decide(&[1.0, 1.08], Some(1.01)),
            Verdict::Adopt {
                index: 1,
                gain: 0.08000000000000007,
                noise: 0.010000000000000009
            }
        );
        // The same 8% when the two baseline runs differ by 12%: not trusted.
        assert!(matches!(
            decide(&[1.0, 1.08], Some(0.88)),
            Verdict::KeepProfile { .. }
        ));
        // Below 5% never wins, even with no repeat; the best of several is chosen.
        assert!(matches!(
            decide(&[1.0, 1.04], None),
            Verdict::KeepProfile { .. }
        ));
        assert!(matches!(
            decide(&[1.0, 1.1, 1.3, 1.2], None),
            Verdict::Adopt { index: 2, .. }
        ));
        assert!(matches!(decide(&[1.0], None), Verdict::KeepProfile { .. }));
    }
}

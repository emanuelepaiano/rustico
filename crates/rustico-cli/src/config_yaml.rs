//! `models.yaml` (M19, P3.1): several models for one server, in the style of `llama-swap`.
//!
//! The file only *describes* models. Each entry is turned into the argument list of
//! `rustico serve` ([`Model::argv`]), so every serving option keeps one definition (the clap
//! one) and a model served from the file behaves exactly like the same flags on the command
//! line. Nothing here touches the engine or the backends.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Deserialize;

/// A value of `flags:` (any serve option not covered by a typed key).
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum Scalar {
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
}

impl Scalar {
    fn text(&self) -> String {
        match self {
            Scalar::Bool(b) => b.to_string(),
            Scalar::Int(i) => i.to_string(),
            Scalar::Float(f) => f.to_string(),
            Scalar::Text(s) => s.clone(),
        }
    }
}

/// A size or a number written as `5.8G`, `6144` or `auto`.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum Amount {
    Number(f64),
    Text(String),
}

impl Amount {
    fn text(&self) -> String {
        match self {
            Amount::Number(n) => n.to_string(),
            Amount::Text(s) => s.clone(),
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Server {
    pub host: Option<String>,
    pub port: Option<u16>,
    pub api_key: Option<String>,
    pub cors_origin: Option<String>,
    /// Where the caches live (`--kv-disk-cache`, `--expert-stats`… default under it).
    pub cache_dir: Option<PathBuf>,
    /// Seconds of inactivity after which a model without its own `ttl_s` is unloaded (0: never).
    pub default_ttl_s: Option<f64>,
    /// Seconds to wait for the requests in flight before a swap (default 30).
    pub drain_timeout_s: Option<f64>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Group {
    /// At most one model of the group is loaded at a time; asking for another swaps it in.
    pub swap: bool,
    pub backend: Option<String>,
    pub device: Option<usize>,
    /// VRAM the models of the group may use (default for their `vram_budget`).
    pub vram_budget: Option<Amount>,
}

/// Request defaults of a route.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Defaults {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub enable_thinking: Option<bool>,
    pub tool_parser: Option<String>,
    pub system_prompt: Option<String>,
}

/// A virtual name for a model with its own request defaults; the model stays loaded, so using
/// it costs no swap.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Route {
    pub target: String,
    #[serde(default)]
    pub defaults: Defaults,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Model {
    /// First (or only) GGUF file.
    pub model: PathBuf,
    pub splits: Vec<PathBuf>,
    pub mmproj: Option<PathBuf>,
    /// RAM of the vision embedding cache, MiB.
    pub vision_cache_mb: Option<u64>,
    pub group: Option<String>,
    /// Other names the model answers to (may contain `/`).
    pub aliases: Vec<String>,
    pub backend: Option<String>,
    pub device: Option<usize>,
    pub ctx: Option<usize>,
    pub parallel: Option<usize>,
    pub vram_budget: Option<Amount>,
    pub ram_budget: Option<Amount>,
    pub cache_type_k: Option<String>,
    pub cache_type_v: Option<String>,
    pub kv_offload: Option<String>,
    pub spec: Vec<String>,
    pub spec_force: bool,
    pub spec_min_p: Option<f32>,
    pub pre_fault: bool,
    pub expert_stats: Option<PathBuf>,
    pub engram_stats: Option<PathBuf>,
    pub chat_template_file: Option<PathBuf>,
    pub reasoning_format: Option<String>,
    pub tool_parser: Option<String>,
    /// `true`: thinking on unless a request says otherwise; `false`: off.
    pub default_thinking: Option<bool>,
    /// Unload after this many idle seconds (0: never; default: `server.default_ttl_s`).
    pub ttl_s: Option<f64>,
    /// Loaded at start-up and never evicted by a swap.
    pub pinned: bool,
    /// Any other `rustico serve` option, by long name without the dashes (`prefix_cache_ram`).
    pub flags: BTreeMap<String, Scalar>,
}

/// Parsed and checked; `serve --config` does not route to upstreams yet.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
pub struct Upstream {
    pub name: String,
    pub url: String,
    pub api_key: Option<String>,
    #[serde(default)]
    pub weight: Option<u32>,
    #[serde(default)]
    pub priority: Option<i32>,
    #[serde(default)]
    pub models: Vec<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub server: Server,
    pub groups: BTreeMap<String, Group>,
    pub models: BTreeMap<String, Model>,
    pub routes: BTreeMap<String, Route>,
    pub upstreams: Vec<Upstream>,
}

/// What is wrong (or suspicious) in a file.
#[derive(Debug, PartialEq, Eq)]
pub enum Problem {
    Error(String),
    Warning(String),
}

impl Problem {
    pub fn is_error(&self) -> bool {
        matches!(self, Problem::Error(_))
    }
}

impl std::fmt::Display for Problem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Problem::Error(s) => write!(f, "error: {s}"),
            Problem::Warning(s) => write!(f, "warning: {s}"),
        }
    }
}

const BACKENDS: [&str; 4] = ["cuda", "sycl", "vulkan", "cpu"];

impl Config {
    pub fn parse(text: &str) -> Result<Self> {
        let mut c: Config = serde_yaml_ng::from_str(text).context("models.yaml")?;
        c.expand_home(std::env::var_os("HOME").map(PathBuf::from).as_deref());
        Ok(c)
    }

    /// `~/…` in every path becomes `$HOME/…`.
    fn expand_home(&mut self, home: Option<&Path>) {
        let Some(home) = home else { return };
        let fix = |p: &mut PathBuf| {
            if let Ok(rest) = p.strip_prefix("~") {
                *p = home.join(rest);
            }
        };
        if let Some(p) = &mut self.server.cache_dir {
            fix(p);
        }
        for m in self.models.values_mut() {
            fix(&mut m.model);
            m.splits.iter_mut().for_each(fix);
            for p in [
                &mut m.mmproj,
                &mut m.expert_stats,
                &mut m.engram_stats,
                &mut m.chat_template_file,
            ]
            .into_iter()
            .flatten()
            {
                fix(p);
            }
            for val in m.flags.values_mut() {
                if let Scalar::Text(s) = val
                    && let Some(rest) = s.strip_prefix("~/")
                {
                    *s = home.join(rest).to_string_lossy().into_owned();
                }
            }
        }
    }

    pub fn load(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::parse(&text).with_context(|| path.display().to_string())
    }

    /// The group a model belongs to, if it names one.
    pub fn group_of(&self, m: &Model) -> Option<&Group> {
        m.group.as_ref().and_then(|g| self.groups.get(g))
    }

    /// Every name a request may use, mapped to the model that serves it.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn names(&self) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        for (id, m) in &self.models {
            out.insert(id.clone(), id.clone());
            for a in &m.aliases {
                out.insert(a.clone(), id.clone());
            }
        }
        for (name, r) in &self.routes {
            out.insert(name.clone(), r.target.clone());
        }
        out
    }

    /// Static checks: references, unique names, values, and (with `files`) that the files exist.
    pub fn validate(&self, files: bool) -> Vec<Problem> {
        use Problem::{Error, Warning};
        let mut p = Vec::new();
        if self.models.is_empty() && self.upstreams.is_empty() {
            p.push(Error("no models and no upstreams".into()));
        }
        let mut seen: BTreeMap<&str, &str> = BTreeMap::new();
        for (id, m) in &self.models {
            for n in std::iter::once(id).chain(&m.aliases) {
                if n.trim().is_empty() {
                    p.push(Error(format!("model {id}: empty name")));
                } else if let Some(other) = seen.insert(n, id) {
                    p.push(Error(format!(
                        "the name {n:?} is used by {other} and by {id}"
                    )));
                }
            }
            if m.model.as_os_str().is_empty() {
                p.push(Error(format!(
                    "model {id}: `model` (the GGUF path) is missing"
                )));
            } else if files && !m.model.is_file() {
                p.push(Error(format!(
                    "model {id}: {} does not exist",
                    m.model.display()
                )));
            }
            if files {
                for f in m
                    .splits
                    .iter()
                    .chain(&m.mmproj)
                    .chain(&m.chat_template_file)
                {
                    if !f.is_file() {
                        p.push(Error(format!("model {id}: {} does not exist", f.display())));
                    }
                }
            }
            if let Some(g) = &m.group
                && !self.groups.contains_key(g)
            {
                p.push(Error(format!("model {id}: unknown group {g:?}")));
            }
            let backend = m
                .backend
                .as_deref()
                .or_else(|| self.group_of(m).and_then(|g| g.backend.as_deref()));
            if let Some(b) = backend
                && !BACKENDS.contains(&b)
            {
                p.push(Error(format!(
                    "model {id}: backend {b:?} (one of {})",
                    BACKENDS.join(", ")
                )));
            }
            if m.ttl_s.is_some_and(|v| v < 0.0) {
                p.push(Error(format!(
                    "model {id}: ttl_s must not be negative (0: never)"
                )));
            }
            if m.ctx == Some(0) || m.parallel == Some(0) {
                p.push(Error(format!("model {id}: ctx and parallel start at 1")));
            }
            if m.vision_cache_mb.is_some() && m.mmproj.is_none() {
                p.push(Error(format!("model {id}: vision_cache_mb needs mmproj")));
            }
            for k in m.flags.keys() {
                if reserved(k) {
                    p.push(Error(format!(
                        "model {id}: flags.{k} is set by a typed key or by the manager"
                    )));
                }
            }
            if backend == Some("cuda")
                && m.device
                    .or(self.group_of(m).and_then(|g| g.device))
                    .is_some_and(|d| d != 0)
            {
                p.push(Warning(format!(
                    "model {id}: this build runs CUDA on device 0 only; `device` is ignored"
                )));
            }
        }
        for (name, r) in &self.routes {
            if name.trim().is_empty() {
                p.push(Error("a route has an empty name".into()));
            } else if let Some(other) = seen.get(name.as_str()) {
                p.push(Error(format!(
                    "the name {name:?} is used by {other} and by a route"
                )));
            }
            if !self.models.contains_key(&r.target) {
                p.push(Error(format!(
                    "route {name}: unknown target model {:?}",
                    r.target
                )));
            }
        }
        // A swap group holds one model: two pinned ones can never both be loaded.
        for (name, g) in &self.groups {
            let pinned: Vec<&str> = self
                .models
                .iter()
                .filter(|(_, m)| m.group.as_deref() == Some(name) && m.pinned)
                .map(|(id, _)| id.as_str())
                .collect();
            if g.swap && pinned.len() > 1 {
                p.push(Error(format!(
                    "group {name} swaps (one model at a time) but {} are pinned: {}",
                    pinned.len(),
                    pinned.join(", ")
                )));
            }
        }
        let used: BTreeSet<&str> = self
            .models
            .values()
            .filter_map(|m| m.group.as_deref())
            .collect();
        for g in self.groups.keys() {
            if !used.contains(g.as_str()) {
                p.push(Warning(format!("group {g} has no model")));
            }
        }
        let mut names = BTreeSet::new();
        for u in &self.upstreams {
            if !names.insert(u.name.as_str()) {
                p.push(Error(format!("upstream {} appears twice", u.name)));
            }
            if !u.url.starts_with("http://") {
                p.push(Error(format!(
                    "upstream {}: the url starts with http:// (no TLS in this build)",
                    u.name
                )));
            }
            for n in &u.models {
                if n != "*"
                    && let Some(local) = seen.get(n.as_str())
                {
                    p.push(Warning(format!(
                        "upstream {} also lists {n:?}, which model {local} serves locally",
                        u.name
                    )));
                }
            }
        }
        p
    }
}

/// Options the typed keys (or the manager) own.
fn reserved(flag: &str) -> bool {
    matches!(
        flag.replace('-', "_").as_str(),
        "model"
            | "split"
            | "mmproj"
            | "alias"
            | "host"
            | "port"
            | "api_key"
            | "cors_origin"
            | "config"
            | "router"
            | "cpu"
            | "vulkan"
            | "sycl"
            | "idle_unload"
            | "ctx"
            | "parallel"
            | "vram_budget"
            | "ram_budget"
            | "cache_type_k"
            | "cache_type_v"
            | "kv_offload"
            | "spec"
            | "spec_force"
            | "spec_min_p"
            | "pre_fault"
            | "expert_stats"
            | "engram_stats"
            | "chat_template_file"
            | "reasoning_format"
            | "tool_parser"
            | "reasoning"
            | "vision_cache_ram"
    )
}

impl Model {
    /// The `rustico serve` arguments (after the subcommand) that serve this model.
    pub fn argv(&self, id: &str, cfg: &Config) -> Vec<String> {
        let group = cfg.group_of(self);
        let mut v: Vec<String> = Vec::new();
        let mut kv = |flag: &str, val: String| {
            v.push(format!("--{flag}"));
            v.push(val);
        };
        kv("model", self.model.display().to_string());
        for s in &self.splits {
            kv("split", s.display().to_string());
        }
        kv("alias", id.to_string());
        if let Some(f) = &self.mmproj {
            kv("mmproj", f.display().to_string());
            if let Some(mb) = self.vision_cache_mb {
                kv("vision-cache-ram", format!("{mb}M"));
            }
        }
        let backend = self
            .backend
            .as_deref()
            .or_else(|| group.and_then(|g| g.backend.as_deref()))
            .unwrap_or("cuda");
        let device = self
            .device
            .or_else(|| group.and_then(|g| g.device))
            .unwrap_or(0);
        match backend {
            "cpu" => v.push("--cpu".into()),
            "vulkan" => {
                v.push("--vulkan".into());
                v.push(device.to_string());
            }
            "sycl" => {
                v.push("--sycl".into());
                v.push(device.to_string());
            }
            _ => {}
        }
        let mut kv = |flag: &str, val: String| {
            v.push(format!("--{flag}"));
            v.push(val);
        };
        if let Some(n) = self.ctx {
            kv("ctx", n.to_string());
        }
        if let Some(n) = self.parallel {
            kv("parallel", n.to_string());
        }
        let vram = self
            .vram_budget
            .as_ref()
            .or_else(|| group.and_then(|g| g.vram_budget.as_ref()));
        if let Some(a) = vram {
            kv("vram-budget", a.text());
        }
        if let Some(a) = &self.ram_budget {
            kv("ram-budget", a.text());
        }
        for (flag, val) in [
            ("cache-type-k", &self.cache_type_k),
            ("cache-type-v", &self.cache_type_v),
            ("kv-offload", &self.kv_offload),
            ("reasoning-format", &self.reasoning_format),
            ("tool-parser", &self.tool_parser),
        ] {
            if let Some(s) = val {
                kv(flag, s.clone());
            }
        }
        if !self.spec.is_empty() {
            kv("spec", self.spec.join(","));
        }
        if let Some(p) = self.spec_min_p {
            kv("spec-min-p", p.to_string());
        }
        for (flag, val) in [
            ("expert-stats", &self.expert_stats),
            ("engram-stats", &self.engram_stats),
            ("chat-template-file", &self.chat_template_file),
        ] {
            if let Some(f) = val {
                kv(flag, f.display().to_string());
            }
        }
        if let Some(t) = self.default_thinking {
            kv("reasoning", if t { "on" } else { "off" }.into());
        }
        if let Some(s) = self.ttl_s.or(cfg.server.default_ttl_s)
            && s > 0.0
            && !self.pinned
        {
            kv("idle-unload", s.to_string());
        }
        for (flag, val) in &self.flags {
            let flag = flag.replace('_', "-");
            match val {
                Scalar::Bool(true) => v.push(format!("--{flag}")),
                Scalar::Bool(false) => {}
                other => {
                    v.push(format!("--{flag}"));
                    v.push(other.text());
                }
            }
        }
        if self.spec_force {
            v.push("--spec-force".into());
        }
        if self.pre_fault {
            v.push("--pre-fault".into());
        }
        v
    }
}

/// What one model needs: the plan with no limit (every expert cached) and with its budget.
struct Estimate {
    fixed: u64,
    experts: u64,
    /// With a numeric `vram_budget`: the share of the experts that stays cached.
    cached: Option<f64>,
}

fn estimate(args: &crate::serve::Args) -> Result<Estimate> {
    use rustico_moe::{PlanOptions, parse_budget, parse_size, plan};
    let (path, splits) = args.model_path();
    let is_other_arch = crate::deepseek41::is_deepseek41(path)
        || crate::minicpm::is_minicpm(path)
        || crate::moe_arch::is_general_moe(path)
        || crate::universal::detect_arch(path).is_some()
        || rustico_gguf::GgufFile::open(path)
            .ok()
            .and_then(|f| f.header.architecture().map(|a| a == "nemochonk"))
            .unwrap_or(false);
    if is_other_arch {
        let m = if splits.is_empty() {
            rustico_gguf::GgufModel::open(path)?
        } else {
            let mut all = vec![path.to_path_buf()];
            all.extend_from_slice(splits);
            rustico_gguf::GgufModel::open_files(&all)?
        };
        let mut fixed = 0u64;
        let mut experts = 0u64;
        for t in m.tensors() {
            let sz = m.tensor_data(&t.name).map_or(0, |d| d.len() as u64);
            if t.name.contains("_exps.") {
                experts += sz;
            } else {
                fixed += sz;
            }
        }
        return Ok(Estimate {
            fixed,
            experts,
            cached: None,
        });
    }
    let (m, cfg) = crate::load::open(path, splits)?;
    let d = rustico_model::qwen4exp::Dims::from_config(&cfg);
    let g = args.gpu_args();
    let mut o = PlanOptions::new(u64::MAX / 4, g.slot_ctx());
    o.n_seq = g.parallel.max(1);
    o.engram_cache = parse_size(&g.engram_cache)?;
    o.cache_k = crate::inspect::cache_type(&g.cache_type_k)?;
    o.cache_v = crate::inspect::cache_type(&g.cache_type_v)?;
    o.mtp = args.mtp();
    let full = plan(m.tensors(), &d, &o)?;
    let cached = match parse_budget(&g.vram_budget)? {
        Some(b) => {
            o.vram_budget = b;
            Some(plan(m.tensors(), &d, &o)?.cached_fraction())
        }
        None => None,
    };
    Ok(Estimate {
        fixed: full.vram_fixed,
        experts: full.experts.total,
        cached,
    })
}

/// `rustico config check`: prints the problems and the memory each model needs; fails on errors.
pub fn check(path: &Path, files: bool) -> Result<()> {
    let cfg = Config::load(path)?;
    let mut problems = cfg.validate(files);
    let mib = |b: u64| b >> 20;
    for (id, m) in &cfg.models {
        let argv = m.argv(id, &cfg);
        let args = match crate::serve::parse_args(&argv).map(|(a, _)| a) {
            Ok(a) => a,
            Err(e) => {
                problems.push(Problem::Error(format!("model {id}: {e}")));
                continue;
            }
        };
        if !files || !m.model.is_file() {
            continue;
        }
        match estimate(&args) {
            Ok(e) => {
                let budget = match e.cached {
                    Some(c) => format!(", {:.0}% of the experts cached in its budget", c * 100.0),
                    None => String::new(),
                };
                println!(
                    "{id}: {} MiB of VRAM fixed + {} MiB of experts{budget}",
                    mib(e.fixed),
                    mib(e.experts)
                );
            }
            Err(e) => problems.push(Problem::Error(format!("model {id}: {e:#}"))),
        }
    }
    for p in &problems {
        eprintln!("{p}");
    }
    let errors = problems.iter().filter(|p| p.is_error()).count();
    println!(
        "{}: {} model(s), {} group(s), {} upstream(s); {errors} error(s), {} warning(s)",
        path.display(),
        cfg.models.len(),
        cfg.groups.len(),
        cfg.upstreams.len(),
        problems.len() - errors
    );
    anyhow::ensure!(errors == 0, "the configuration has {errors} error(s)");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXAMPLE: &str = r#"
server:
  port: 9000
  default_ttl_s: 600
groups:
  rtx3060: { swap: true, backend: cuda, vram_budget: 5.8G }
  aux: { swap: false, backend: cpu }
models:
  qwen4:
    model: /m/qwen4.gguf
    group: rtx3060
    aliases: ["vision/qwen4"]
    ctx: 16384
    parallel: 2
    spec: [ngram, mtp]
    pre_fault: true
    default_thinking: false
    pinned: true
    flags: { prefix_cache_ram: 2G, no_prompt_checkpoints: true }
  bge:
    model: ~/bge.gguf
    group: aux
    ttl_s: 0
routes:
  "coding/qwen4": { target: qwen4, defaults: { temperature: 0.2, enable_thinking: false } }
upstreams:
  - { name: llama, url: "http://127.0.0.1:8081", models: ["qwen3-coder"] }
"#;

    fn cfg() -> Config {
        Config::parse(EXAMPLE).unwrap()
    }

    #[test]
    fn the_example_parses_and_validates_without_files() {
        let c = cfg();
        assert_eq!(c.models.len(), 2);
        let p = c.validate(false);
        assert!(p.iter().all(|p| !p.is_error()), "{p:?}");
    }

    #[test]
    fn every_name_maps_to_its_model() {
        let n = cfg().names();
        assert_eq!(n["vision/qwen4"], "qwen4");
        assert_eq!(n["coding/qwen4"], "qwen4");
        assert_eq!(n["bge"], "bge");
    }

    #[test]
    fn a_model_becomes_serve_arguments() {
        let c = cfg();
        let a = c.models["qwen4"].argv("qwen4", &c);
        let line = a.join(" ");
        assert!(
            line.starts_with("--model /m/qwen4.gguf --alias qwen4"),
            "{line}"
        );
        assert!(line.contains("--vram-budget 5.8G"), "{line}");
        assert!(line.contains("--ctx 16384 --parallel 2"), "{line}");
        assert!(line.contains("--spec ngram,mtp"), "{line}");
        assert!(line.contains("--reasoning off"), "{line}");
        assert!(line.contains("--prefix-cache-ram 2G"), "{line}");
        assert!(line.contains("--no-prompt-checkpoints"), "{line}");
        assert!(line.ends_with("--pre-fault"), "{line}");
        // pinned: never idle-unloaded, even with a default ttl.
        assert!(!line.contains("--idle-unload"), "{line}");
        let b = c.models["bge"].argv("bge", &c).join(" ");
        assert!(b.contains("--cpu"), "{b}");
        // ttl_s: 0 means never, whatever the server default is.
        assert!(!b.contains("--idle-unload"), "{b}");
    }

    #[test]
    fn unknown_keys_are_refused() {
        let e = Config::parse("models:\n  a: { model: x, contxt: 4 }\n").unwrap_err();
        assert!(format!("{e:#}").contains("contxt"), "{e:#}");
    }

    #[test]
    fn duplicates_and_dangling_references_are_errors() {
        let c = Config::parse(
            r#"
groups: { g: { swap: true } }
models:
  a: { model: x, group: g, pinned: true, aliases: [b] }
  b: { model: y, group: g, pinned: true }
  c: { model: z, group: nope, backend: tpu, ttl_s: -1, flags: { ctx: 4 } }
routes:
  r: { target: ghost }
  a: { target: b }
upstreams:
  - { name: u, url: "https://x" }
"#,
        )
        .unwrap();
        let text: Vec<String> = c.validate(false).iter().map(|p| p.to_string()).collect();
        let all = text.join("\n");
        assert!(all.contains("\"b\" is used by"), "{all}");
        assert!(all.contains("2 are pinned"), "{all}");
        assert!(all.contains("unknown group \"nope\""), "{all}");
        assert!(all.contains("backend \"tpu\""), "{all}");
        assert!(all.contains("ttl_s must not be negative"), "{all}");
        assert!(all.contains("unknown target model \"ghost\""), "{all}");
        assert!(all.contains("\"a\" is used by a and by a route"), "{all}");
        assert!(all.contains("flags.ctx"), "{all}");
        assert!(all.contains("http://"), "{all}");
    }

    #[test]
    fn missing_files_are_reported_only_when_asked() {
        let c = cfg();
        assert!(c.validate(false).iter().all(|p| !p.is_error()));
        let with = c.validate(true);
        assert!(
            with.iter()
                .any(|p| p.to_string().contains("/m/qwen4.gguf does not exist"))
        );
    }

    #[test]
    fn home_is_expanded_in_paths() {
        let mut c: Config = serde_yaml_ng::from_str(EXAMPLE).unwrap();
        c.expand_home(Some(Path::new("/home/x")));
        assert_eq!(c.models["bge"].model, PathBuf::from("/home/x/bge.gguf"));
        assert_eq!(c.models["qwen4"].model, PathBuf::from("/m/qwen4.gguf"));
    }

    #[test]
    fn home_is_expanded_in_flags() {
        let mut c: Config = serde_yaml_ng::from_str(
            "models:\n  a:\n    model: /m/a.gguf\n    flags:\n      kv_disk_cache: \"~/.cache/rustico/kv\"\n",
        )
        .unwrap();
        c.expand_home(Some(Path::new("/home/x")));
        let argv = c.models["a"].argv("a", &c).join(" ");
        assert!(
            argv.contains("--kv-disk-cache /home/x/.cache/rustico/kv"),
            "{argv}"
        );
    }
}

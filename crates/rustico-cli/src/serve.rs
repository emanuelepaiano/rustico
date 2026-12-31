//! `rustico serve`: the HTTP API (`rustico-server`) over the scheduler, with the model on the GPU
//! (hybrid MoE, as `rustico run`) or on the CPU reference backend (`--cpu`).
//!
//! The scheduler loop runs on this thread, next to the model; the HTTP server runs on its own
//! thread and only holds a client of the scheduler.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use rustico_backend::Backend;
use rustico_cpu::CpuBackend;
use rustico_engine::ModelRunner;
use rustico_engine::scheduler::{Scheduler, SchedulerConfig};
use rustico_model::qwen4exp::Model;
use rustico_server::{AppState, ServerConfig};
use rustico_tokenizer::Tokenizer;

use crate::gpu::GpuArgs;
use crate::hardware::{self, Hardware};
use crate::profile::{self, Profile};

/// Where the image tower runs (`--vision-device`).
#[derive(clap::ValueEnum, Clone, Copy, PartialEq, Eq, Debug)]
enum VisionDevice {
    Auto,
    Gpu,
    Cpu,
}

#[derive(clap::Args)]
pub struct Args {
    /// First (or only) .gguf file of the model (not with `--config`).
    #[arg(long, required_unless_present = "config")]
    model: Option<PathBuf>,
    /// Serve the models of this `models.yaml` instead of one (see docs/config.example.yaml and
    /// `rustico config check`): a request's `model` picks one, loading it on demand and swapping
    /// out another of its group when the device holds one at a time. `--host`, `--port`,
    /// `--api-key` and `--cors-origin` given here win over the file's `server:`.
    #[arg(long, value_name = "FILE")]
    config: Option<PathBuf>,
    /// Extra split files with non-standard names (also `RUSTICO_SPLIT`, comma separated).
    #[arg(
        long = "split",
        value_name = "FILE",
        env = "RUSTICO_SPLIT",
        value_delimiter = ','
    )]
    splits: Vec<PathBuf>,
    /// External Per-Layer Embedding (Engram) GGUF file for DeepSeek-V4.1 (also `RUSTICO_PLE`).
    #[arg(long, env = "RUSTICO_PLE", value_name = "FILE")]
    ple: Option<PathBuf>,
    #[command(flatten)]
    chat_opts: crate::chatopts::ChatArgs,
    /// NemoChonk adaptive top-k expert pruning: stop activating experts once cumulative router
    /// weight reaches `--adaptive-topk-mass`, keeping at least `--adaptive-topk-min` experts
    /// (excludes layers 0, 1, 27). Cuts host-RAM & VRAM expert work by ~25–40%.
    #[arg(long)]
    adaptive_topk: bool,
    /// Minimum experts kept per token with `--adaptive-topk`.
    #[arg(long, default_value_t = 5, requires = "adaptive_topk")]
    adaptive_topk_min: usize,
    /// Cumulative normalized router mass threshold with `--adaptive-topk`.
    #[arg(long, default_value_t = 0.87, requires = "adaptive_topk")]
    adaptive_topk_mass: f32,
    #[command(flatten)]
    steering: crate::cvector::SteeringArgs,
    /// Multimodal projector (`mmproj-*.gguf`): accept `image_url` parts in chat requests (also
    /// `RUSTICO_MMPROJ`). The vision tower runs on the GPU (streaming its weights; falls back to the CPU, ~12 s per image and 2 GB of RAM, with `--cpu` or when VRAM is short).
    #[arg(long, env = "RUSTICO_MMPROJ", value_name = "FILE")]
    mmproj: Option<PathBuf>,
    /// Where the image tower runs: `auto` (the GPU of the model, else the CPU; on SYCL the weights
    /// stay on the device only while 4 GiB stay free), `gpu` or `cpu` (keeps the memory of the
    /// device for the model; ~12 s for a photo).
    #[arg(long, value_enum, default_value = "auto", requires = "mmproj")]
    vision_device: VisionDevice,
    /// Fetch `http://` image URLs of chat requests (public addresses only: loopback, private and
    /// link-local ranges are refused, no redirects, 20 MB, 10 s); `https://` is not supported.
    /// Off: only `data:` URLs.
    #[arg(long, requires = "mmproj")]
    allow_remote_media: bool,
    /// RAM for the embeddings of the images already seen (an image sent again, as in the next turn
    /// of a conversation, is not encoded again); 0 turns it off.
    #[arg(long, default_value = "256M", requires = "mmproj")]
    vision_cache_ram: String,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Required as `Authorization: Bearer <key>` (default: none; also RUSTICO_API_KEY).
    #[arg(long, env = "RUSTICO_API_KEY", hide_env_values = true)]
    api_key: Option<String>,
    /// Origins a browser may call the API from, comma separated (`*` for any); default: none, no
    /// CORS headers. Needed for a web UI that talks to the server from the browser.
    #[arg(long, value_name = "ORIGINS", env = "RUSTICO_CORS_ORIGIN")]
    cors_origin: Option<String>,
    /// Model name reported by the API (default: the file name).
    #[arg(long)]
    alias: Option<String>,
    /// Prompt tokens per prefill forward pass (a long prompt yields to the decoding requests
    /// between chunks).
    #[arg(long, default_value_t = 512)]
    batch: usize,
    /// Prompt tokens per prefill pass while no request is generating (CUDA: a bigger piece
    /// shares each expert upload among more tokens, pp512 → pp4096 ≈ 2.2×; it also sizes the
    /// activation buffers, ~1.5 GB of VRAM at 4096). 0: as `--batch`. Default: 4096 on CUDA (falls
    /// back to `--batch` if the buffers do not fit), `--batch` elsewhere.
    #[arg(long)]
    idle_batch: Option<usize>,
    /// Do not checkpoint each slot at the end of its prompt (a later prompt starting with it
    /// would then be read again; the checkpoint is a ~63 MB host copy per request).
    #[arg(long)]
    no_prompt_checkpoints: bool,
    /// RAM for the prefix cache (L1): KV rows and recurrent states of prompt blocks, reused by
    /// any later prompt that starts the same way (e.g. `2G`; 0: off). A block costs ~63 MB
    /// of recurrent states plus its KV rows.
    #[arg(long, default_value = "0")]
    prefix_cache_ram: String,
    /// Tokens per prefix-cache block (rounded up to the attention's pooling block). Prompts
    /// are evaluated in pieces ending on these boundaries.
    #[arg(long, default_value_t = 1024)]
    prefix_block: usize,
    /// Directory of the disk tier (L2) of the prefix cache: blocks are written through to it and
    /// survive restarts (needs `--prefix-cache-ram`). One subdirectory per model/KV-type.
    #[arg(long)]
    kv_disk_cache: Option<PathBuf>,
    /// Size bound of the disk tier (oldest files are deleted first; 0: no limit).
    #[arg(long, default_value = "20G")]
    kv_disk_max: String,
    /// Compress the disk tier with zstd (smaller files, more CPU).
    #[arg(long)]
    kv_disk_zstd: bool,
    /// Directory for `POST /slots/{id}?action=save|restore` (llama.cpp style); without it those
    /// actions answer 501. `erase` always works.
    #[arg(long)]
    slot_save_path: Option<PathBuf>,
    /// Unload the model (freeing RAM and device memory) after this many seconds without work; the
    /// next request loads it again (it waits for the load). The dashboard can also unload and
    /// load it by hand. Off by default.
    #[arg(long, value_name = "SECONDS")]
    idle_unload: Option<f64>,
    /// Lines of the log kept for the dashboard's Logs page (a copy of stderr); 0: off.
    #[arg(long, default_value_t = 5000)]
    log_lines: usize,
    /// Keep the prompt, parameters and answer of the last N finished requests for the dashboard
    /// (private data, in memory only; 0: off, the default).
    #[arg(long, default_value_t = 0)]
    capture_requests: usize,
    /// Serve the dashboard from this directory (the repository's `web/`) instead of the embedded
    /// files, to edit it without rebuilding.
    #[arg(long, value_name = "DIR")]
    ui_dir: Option<PathBuf>,
    /// File of the persisted Engram access statistics: the hottest rows are loaded into the RAM
    /// row cache at start-up and the file is rewritten at shutdown (default with
    /// `--kv-disk-cache`: `engram.stats` in that directory's model subfolder).
    #[arg(long)]
    engram_stats: Option<PathBuf>,
    /// Dynamic n-gram cache file: learns from every finished request, saved every
    /// `--ngram-save-every` requests and at shutdown, loaded at start-up (for the speculative
    /// drafter).
    #[arg(long)]
    ngram_cache: Option<PathBuf>,
    /// Static n-gram cache (built with `rustico ngram-build`), read-only.
    #[arg(long)]
    ngram_static: Option<PathBuf>,
    /// Longest n-gram context of the dynamic cache.
    #[arg(long, default_value_t = 4)]
    ngram_n: usize,
    /// Contexts the dynamic n-gram cache may hold.
    #[arg(long, default_value_t = 4_000_000)]
    ngram_max: usize,
    /// Save the dynamic n-gram cache every this many finished requests.
    #[arg(long, default_value_t = 50)]
    ngram_save_every: u32,
    /// `router.toml` (see docs/router.example.toml): requests for other models go to the
    /// upstream engines it lists (llama.cpp, vLLM, Ollama, …) with ordered fallback, health
    /// checks and circuit breakers; this model is one of the targets.
    #[arg(long)]
    router: Option<PathBuf>,
    /// Speculative decoding for greedy requests (temperature 0): `ngram` drafts continuations
    /// from the request's own text and the n-gram caches (`--ngram-cache`, `--ngram-static`);
    /// `mtp` also drafts with the model's MTP block (blk.{n_layer}), which it loads; `dflash2`
    /// drafts with the DFlash 2 block drafter of `--drafter` instead (CPU reference). Empty: off.
    #[arg(long, value_delimiter = ',')]
    spec: Vec<String>,
    /// The DFlash 2 drafter (GGUF from `rustico convert-dflash`) or NemoChonk MTP drafter
    /// (GGUF from `rustico convert-nemochonk --mtp-only`).
    #[arg(long)]
    drafter: Option<PathBuf>,
    /// Optional JSON array of token IDs (e.g. 32K reduced draft vocab) for NemoChonk MTP head.
    #[arg(long, value_name = "FILE")]
    draft_vocab: Option<PathBuf>,
    /// Universal draft model GGUF for speculative decoding (M22 S2: any smaller model sharing
    /// the target's vocabulary).
    #[arg(long, value_name = "FILE")]
    draft_model: Option<PathBuf>,
    /// Where `--draft-model` runs: `auto` (same GPU as target, else CPU), `gpu` or `cpu`.
    #[arg(long, value_enum, default_value = "auto", requires = "draft_model")]
    draft_device: crate::run::DraftDevice,
    /// Most tokens drafted per verification pass. With `mtp`, long drafts are only used where the
    /// answer copies the text of the request: 48 suits editing and rewriting.
    #[arg(long, default_value_t = 8)]
    draft_max: usize,
    /// Draft even when the measured cost of a verification pass says plain decoding is faster
    /// (by default speculation switches itself off then; on a MoE with CPU experts it
    /// usually is).
    #[arg(long)]
    spec_force: bool,
    /// MTP: keep a drafted token only if the head gives it at least this probability (the chain
    /// stops before the first one below; 0: off). Default: 0.5 on hybrid offload GPUs, 0.0 when
    /// all experts fit in VRAM.
    #[arg(long)]
    spec_min_p: Option<f32>,
    /// Requests waiting for a slot at most; more are refused with 429 (0: no limit).
    #[arg(long, default_value_t = 64)]
    max_queue: usize,
    /// Usage profile: starting values for `--ctx`, `--parallel`, `--prefix-cache-ram`,
    /// `--kv-disk-cache`, `--max-queue` and `--expert-stats` (see `rustico profiles`). Flags you
    /// pass yourself always win; the caches live in `$RUSTICO_CACHE` (default `~/.cache/rustico`).
    #[arg(long, value_enum)]
    profile: Option<Profile>,
    /// Hardware profile: starting values for `--ram-budget`, `--ctx`, `--parallel`,
    /// `--cache-type-k/v`, `--kv-offload` and `--prefix-cache-ram` (see `rustico profiles`).
    /// `auto` picks the tier from the device's VRAM; `max` pushes the detected tier to the limit
    /// (no budgets, long context, several sequences, big caches). Flags you pass yourself, and
    /// those `--profile` sets, always win.
    #[arg(long, value_enum, default_value_t = Hardware::Auto)]
    hardware: Hardware,
    /// Threads of `--cpu` (default: one per physical core).
    #[arg(short, long)]
    threads: Option<usize>,
    /// Run on the CPU alone, without a GPU.
    #[arg(long)]
    cpu: bool,
    /// Run on the Vulkan device with this index (see `rustico hw`); needs the `vulkan` feature.
    #[arg(long, value_name = "INDEX")]
    vulkan: Option<usize>,
    /// Run on the SYCL device with this index (see `rustico hw`); needs the `sycl` feature.
    #[arg(long, value_name = "INDEX")]
    sycl: Option<usize>,
    #[command(flatten)]
    gpu: GpuArgs,
}

/// Sets one flag a profile chose.
fn set_flag(a: &mut Args, c: &profile::Change) -> Result<()> {
    if !a.gpu.set_flag(c.flag, &c.value)? {
        match c.flag {
            "prefix-cache-ram" => a.prefix_cache_ram = c.value.clone(),
            "max-queue" => a.max_queue = c.value.parse()?,
            "kv-disk-cache" => a.kv_disk_cache = Some(PathBuf::from(&c.value)),
            other => bail!("profile sets an unknown flag {other}"),
        }
    }
    eprintln!("  --{} {}", c.flag, c.value);
    Ok(())
}

/// Creates the cache directory when a change needs it.
fn ensure_cache_dir(changes: &[profile::Change], dir: &std::path::Path) -> Result<()> {
    if changes
        .iter()
        .any(|c| c.flag == "kv-disk-cache" || c.flag == "expert-stats")
    {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    Ok(())
}

/// Sets the flags of `a.profile` that the user did not type; prints what it did. Returns the
/// flags it set.
fn apply_profile(a: &mut Args, m: &clap::ArgMatches) -> Result<Vec<&'static str>> {
    let Some(p) = a.profile else {
        return Ok(Vec::new());
    };
    let typed = |f: &str| {
        m.value_source(&f.replace('-', "_"))
            .is_some_and(|s| s == clap::parser::ValueSource::CommandLine)
    };
    let dir = profile::cache_dir();
    let changes = profile::plan(p, &typed, profile::mem_available(), &dir);
    eprintln!("profile {}: {}", p.name(), p.about());
    for c in &changes {
        set_flag(a, c)?;
    }
    ensure_cache_dir(&changes, &dir)?;
    Ok(changes.iter().map(|c| c.flag).collect())
}

/// `(total, free)` memory of the device the model runs on.
#[cfg_attr(
    not(any(feature = "cuda", feature = "sycl", feature = "vulkan")),
    allow(dead_code)
)]
fn device_memory(a: &Args) -> Option<(u64, u64)> {
    crate::gpu::device_memory(a.cpu, a.vulkan, a.sycl)
}

/// Sets the flags of `a.hardware` that neither the user typed nor `--profile` set (`done`).
fn apply_hardware(a: &mut Args, m: &clap::ArgMatches, done: &[&'static str]) -> Result<()> {
    let dir = profile::cache_dir();
    let t = hardware::Target {
        cpu: a.cpu,
        vulkan: a.vulkan,
        sycl: a.sycl,
    };
    let changes = hardware::changes_for(a.hardware, t, m, done, &dir);
    for c in &changes {
        set_flag(a, c)?;
    }
    ensure_cache_dir(&changes, &dir)
}

/// What outlives a model: the client the HTTP handlers hold, the model's state and the server
/// thread. The model, its scheduler and the device buffers live in one [`session`] each.
struct Supervisor {
    client: rustico_engine::scheduler::Client,
    ctl: std::sync::Arc<rustico_server::lifecycle::ModelControl>,
    server: std::sync::Mutex<Option<std::thread::JoinHandle<std::io::Result<()>>>>,
    /// Set when the model is one of several (`--config`): its state is published there, and the
    /// HTTP server is the registry's, not this model's.
    entry: Option<std::sync::Arc<rustico_server::manager::Entry>>,
}

/// The `serve` options an argument list (without the subcommand) sets, as `rustico serve` would
/// read them; used to check a `models.yaml` entry before anything is loaded.
pub(crate) fn parse_args(argv: &[String]) -> Result<(Args, clap::ArgMatches)> {
    use clap::{CommandFactory, FromArgMatches, Parser};
    #[derive(Parser)]
    struct Wrap {
        #[command(flatten)]
        args: Args,
    }
    let it = std::iter::once("serve".to_string()).chain(argv.iter().cloned());
    let m = Wrap::command().try_get_matches_from(it)?;
    let w = Wrap::from_arg_matches(&m)?;
    Ok((w.args, m))
}

impl Args {
    /// The model file; `--model` is required unless `--config` is given, and that path never
    /// gets here.
    fn model_file(&self) -> &PathBuf {
        self.model
            .as_ref()
            .expect("--model is required without --config")
    }

    pub(crate) fn model_path(&self) -> (&PathBuf, &[PathBuf]) {
        (self.model_file(), &self.splits)
    }

    pub(crate) fn gpu_args(&self) -> &GpuArgs {
        &self.gpu
    }

    pub(crate) fn mtp(&self) -> bool {
        self.spec.iter().any(|s| s == "mtp")
    }
}

pub fn run(mut args: Args, matches: &clap::ArgMatches) -> Result<()> {
    if let Some(c) = args.config.clone() {
        return run_config(&c, &args, matches);
    }
    let done = apply_profile(&mut args, matches)?;
    apply_hardware(&mut args, matches, &done)?;
    let a = &args;
    if a.log_lines > 0 {
        // Before anything is printed: the Logs page shows the loading messages too.
        rustico_server::logs::install(a.log_lines)?;
    }
    let threads = a
        .threads
        .unwrap_or_else(|| rustico_cpu::threads::physical_cores().len().max(1));
    rustico_cpu::reference::set_threads(threads);
    let idle = match a.idle_unload {
        Some(s) if s > 0.0 => Some(Duration::from_secs_f64(s)),
        Some(_) => bail!("--idle-unload: seconds, more than 0"),
        None => None,
    };
    let sup = Supervisor {
        client: rustico_engine::scheduler::Client::detached(a.max_queue),
        ctl: std::sync::Arc::new(rustico_server::lifecycle::ModelControl::managed(idle)),
        server: std::sync::Mutex::new(None),
        entry: None,
    };
    let mut first = true;
    loop {
        sup.ctl
            .set_state(rustico_server::lifecycle::ModelState::Loading);
        let t_load = Instant::now();
        match session(a, matches, &sup, t_load) {
            Ok(files) => {
                // Unloaded: hand the file cache back too, so the RAM is really free.
                drop_file_cache(&files);
                if !sup.ctl.quitting() {
                    eprintln!("model unloaded; RAM and device memory released");
                    sup.ctl
                        .set_state(rustico_server::lifecycle::ModelState::Unloaded);
                }
            }
            Err(e) if first => {
                sup.ctl.quit();
                if let Some(h) = sup.server.lock().unwrap_or_else(|e| e.into_inner()).take() {
                    let _ = h.join();
                }
                return Err(e);
            }
            Err(e) => {
                eprintln!("loading the model failed: {e:#}");
                sup.ctl.load_failed(format!("{e:#}"));
            }
        }
        first = false;
        if sup.ctl.quitting() {
            break;
        }
        match sup.ctl.wait_next() {
            rustico_server::lifecycle::Next::Load => {
                eprintln!("loading the model again");
            }
            rustico_server::lifecycle::Next::Quit => break,
        }
    }
    let handle = sup.server.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(h) = handle {
        match h.join() {
            Ok(r) => r.context("HTTP server")?,
            Err(_) => bail!("the HTTP server thread panicked"),
        }
    }
    Ok(())
}

/// Asks the kernel to drop the cached pages of the model files (they stay in the page cache after
/// the mapping is gone, and would show as used RAM).
fn drop_file_cache(files: &[PathBuf]) {
    use std::os::fd::AsRawFd;
    for p in files {
        if let Ok(f) = std::fs::File::open(p) {
            // SAFETY: a valid open descriptor; POSIX_FADV_DONTNEED only drops clean cached pages.
            unsafe {
                libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
            }
        }
    }
}

/// One loading of the model: opens it, builds the scheduler, serves until the scheduler stops
/// (Ctrl-C, or an unload), and drops everything. Returns the model files, to free their cache.
fn session(
    a: &Args,
    _matches: &clap::ArgMatches,
    sup: &Supervisor,
    t_load: Instant,
) -> Result<Vec<PathBuf>> {
    if !crate::universal::wants_gpu(a.cpu, a.vulkan, a.sycl) {
        if crate::minicpm::is_minicpm(a.model_file()) {
            return session_minicpm(a, sup, t_load);
        }
        if crate::moe_arch::is_general_moe(a.model_file()) {
            return session_general_moe(a, sup, t_load);
        }
    }
    if crate::universal::detect_arch(a.model_file()).is_some() {
        return session_universal(a, sup, t_load);
    }
    if crate::deepseek41::is_deepseek41(a.model_file()) {
        return session_deepseek41(a, sup, t_load);
    }
    #[cfg(any(feature = "cuda", feature = "sycl", feature = "vulkan"))]
    if crate::nemochonk::is_nemochonk(a.model_file()) {
        return session_nemochonk(a, sup, t_load);
    }
    let (m, cfg) = crate::load::open(a.model_file(), &a.splits)?;
    let files: Vec<PathBuf> = m.files().iter().map(|f| f.path.clone()).collect();
    if a.cpu && crate::cpu::reference() {
        let mut model = Model::load(CpuBackend::new(), &m, &cfg)?;
        if a.spec.iter().any(|s| s == "mtp") {
            model.load_mtp(&m)?;
        }
        serve(
            a,
            &m,
            &mut model,
            t_load,
            a.gpu.ram_bytes()?,
            Placement::default(),
            sup,
        )?;
        return Ok(files);
    }
    if a.cpu {
        let mut model = Model::load(crate::cpu::backend(&a.gpu, a.threads)?, &m, &cfg)?;
        if a.spec.iter().any(|s| s == "mtp") {
            model.load_mtp(&m)?;
        }
        serve(
            a,
            &m,
            &mut model,
            t_load,
            a.gpu.ram_bytes()?,
            Placement::default(),
            sup,
        )?;
        return Ok(files);
    }
    if let Some(idx) = a.vulkan {
        #[cfg(feature = "vulkan")]
        {
            let mtp = a.spec.iter().any(|s| s == "mtp");
            let need = crate::gpu::device_need(&a.gpu, &m, &cfg, mtp)?;
            let ram_left = crate::gpu::check_device(&a.gpu, &need, device_memory(a))?;
            let mut model = Model::load(
                rustico_vulkan::VulkanBackend::new(idx)?
                    .with_engram_cache(rustico_moe::parse_size(&a.gpu.engram_cache)? as usize),
                &m,
                &cfg,
            )?;
            if mtp {
                model.load_mtp(&m)?;
            }
            serve(
                a,
                &m,
                &mut model,
                t_load,
                ram_left,
                Placement::default(),
                sup,
            )?;
            return Ok(files);
        }
        #[cfg(not(feature = "vulkan"))]
        bail!("built without the `vulkan` feature (device {idx})");
    }
    if let Some(idx) = a.sycl {
        #[cfg(feature = "sycl")]
        {
            let mtp = a.spec.iter().any(|s| s == "mtp");
            let need = crate::gpu::device_need(&a.gpu, &m, &cfg, mtp)?;
            let ram_left = crate::gpu::check_device(&a.gpu, &need, device_memory(a))?;
            let mut model = Model::load(
                rustico_sycl::SyclBackend::new(idx)?
                    .with_engram_cache(rustico_moe::parse_size(&a.gpu.engram_cache)? as usize),
                &m,
                &cfg,
            )?;
            if mtp {
                model.load_mtp(&m)?;
            }
            serve(
                a,
                &m,
                &mut model,
                t_load,
                ram_left,
                Placement::default(),
                sup,
            )?;
            return Ok(files);
        }
        #[cfg(not(feature = "sycl"))]
        bail!("built without the `sycl` feature (device {idx})");
    }
    #[cfg(feature = "cuda")]
    {
        let mtp = a.spec.iter().any(|s| s == "mtp");
        let rows: Vec<usize> = match a.idle_batch {
            Some(i) => vec![a.batch.max(i)],
            None => crate::inspect::RESIDENT_BATCHES
                .into_iter()
                .filter(|&r| r > a.batch)
                .chain([a.batch])
                .collect(),
        };
        let (mut model, plan) = crate::gpu::load_with_mtp(&a.gpu, &m, &cfg, mtp, &rows)?;
        // With every expert in VRAM no cached one gives way to a big batch: the plan's size.
        let idle = if plan.options.experts_vram {
            plan.options.max_batch
        } else {
            IDLE_BATCH_CUDA
        };
        // What the plan keeps in RAM (experts, embedding, K/V, Engram rows) comes off the budget.
        let ram_left = a
            .gpu
            .ram_bytes()?
            .map(|b| b.saturating_sub(plan.bytes_in(rustico_moe::Place::Ram)));
        let hybrid = plan.slots_per_layer() < cfg.moe.n_expert as usize;
        let r = serve(
            a,
            &m,
            &mut model,
            t_load,
            ram_left,
            Placement { hybrid, idle },
            sup,
        );
        crate::gpu::finish(&a.gpu, &model, &m)?;
        r?;
        Ok(files)
    }
    #[cfg(not(feature = "cuda"))]
    bail!("built without CUDA: use --cpu")
}

/// Publishes `state` to the multi-model registry (`--config`) or spawns the standalone HTTP
/// server on `addr` (first load only), and returns the status tail for the startup log line.
fn publish_or_serve(sup: &Supervisor, state: AppState, addr: SocketAddr) -> String {
    if let Some(entry) = &sup.entry {
        entry.publish(std::sync::Arc::new(state));
        "ready".to_owned()
    } else {
        let mut guard = sup.server.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(std::thread::spawn(move || {
                rustico_server::serve(state, addr)
            }));
        }
        format!("listening on http://{addr} (Ctrl-C to stop)")
    }
}

fn listening_tail(sup: &Supervisor, addr: SocketAddr) -> String {
    if sup.entry.is_some() {
        "ready".to_owned()
    } else {
        format!("listening on http://{addr} (Ctrl-C to stop)")
    }
}

/// [`session`] for NemoChonk, which runs its own forward on a CUDA, SYCL or Vulkan device: no
/// speculation, vision or Qwen4 options.
fn session_minicpm(a: &Args, sup: &Supervisor, t_load: Instant) -> Result<Vec<PathBuf>> {
    let model_path = a.model_file();
    let m = if a.splits.is_empty() {
        rustico_gguf::GgufModel::open(model_path)
    } else {
        let mut all = vec![model_path.to_path_buf()];
        all.extend_from_slice(&a.splits);
        rustico_gguf::GgufModel::open_files(&all)
    }
    .with_context(|| format!("opening {}", model_path.display()))?;
    let files: Vec<PathBuf> = m.files().iter().map(|f| f.path.clone()).collect();
    let addr: SocketAddr = format!("{}:{}", a.host, a.port)
        .parse()
        .with_context(|| format!("bad address {}:{}", a.host, a.port))?;
    let n_slots = a.gpu.parallel.max(1);
    let mut runner = crate::minicpm::Runner::load(&m, a.gpu.slot_ctx(), a.threads)?;
    let (nl, ne) = (runner.net.config().n_layer, runner.net.config().n_embd);
    if let Some(cv) = a.steering.load(nl, ne)? {
        runner.net.set_control_vector(cv);
    }
    let n_ctx = runner.net.ctx();
    let batch = a.batch.clamp(1, crate::minicpm::MAX_CHUNK);
    let tok = Tokenizer::from_gguf(m.header())?;
    let chat = a.chat_opts.template(m.header(), &tok)?;
    let chat_defaults = a.chat_opts.defaults()?;
    let mut sched = Scheduler::new(
        runner,
        SchedulerConfig {
            n_slots,
            n_ctx,
            prefill_chunk: batch,
            idle_chunk: 0,
            prompt_checkpoints: false,
            max_queue: a.max_queue,
        },
    )?;
    let max_draft = crate::nemochonk::max_draft(&a.spec, a.draft_max)?;
    if max_draft > 0 {
        let use_mtp = a.spec.iter().any(|s| s == "mtp");
        sched.enable_speculative(rustico_engine::SpecConfig {
            max_draft,
            mtp: use_mtp,
            ngram_n: a.ngram_n.max(1),
            force: a.spec_force,
            ..Default::default()
        })?;
    }
    sched.attach(&sup.client);
    let first = sup.entry.is_some()
        || sup
            .server
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_none();
    let listening = if first {
        let name = a.alias.clone().unwrap_or_else(|| {
            model_path
                .file_name()
                .map_or("model".into(), |f| f.to_string_lossy().into_owned())
        });
        let state = AppState::new(
            sup.client.clone(),
            tok,
            chat,
            ServerConfig {
                model_name: name,
                n_ctx,
                n_slots,
                api_key: a.api_key.clone(),
                slot_save_path: a.slot_save_path.clone(),
            },
        )
        .with_model_control(sup.ctl.clone())
        .with_chat_defaults(chat_defaults)
        .with_capture(a.capture_requests)
        .with_device("cpu");
        let state = match &a.ui_dir {
            Some(d) => state.with_ui_dir(d.clone()),
            None => state,
        };
        publish_or_serve(sup, state, addr)
    } else {
        listening_tail(sup, addr)
    };
    eprintln!(
        "loaded in {:.1} s on cpu; {n_slots} slot(s) of {n_ctx} positions; {listening}",
        t_load.elapsed().as_secs_f64()
    );
    sup.ctl
        .set_state(rustico_server::lifecycle::ModelState::Loaded);
    let stats = sched.run();
    eprintln!(
        "served {} requests ({} cancelled, {} failed): {} prompt tokens ({} from the slot \
         cache), {} generated",
        stats.requests_done,
        stats.requests_cancelled,
        stats.requests_failed,
        stats.prompt_tokens,
        stats.cached_tokens,
        stats.generated_tokens
    );
    Ok(files)
}

fn session_deepseek41(a: &Args, sup: &Supervisor, t_load: Instant) -> Result<Vec<PathBuf>> {
    let model_path = a.model_file();
    let m = if a.splits.is_empty() {
        rustico_gguf::GgufModel::open(model_path)
    } else {
        let mut all = vec![model_path.to_path_buf()];
        all.extend_from_slice(&a.splits);
        rustico_gguf::GgufModel::open_files(&all)
    }
    .with_context(|| format!("opening {}", model_path.display()))?;
    let files: Vec<PathBuf> = m.files().iter().map(|f| f.path.clone()).collect();
    let ple_file = match &a.ple {
        Some(p) => Some(
            rustico_gguf::GgufFile::open(p)
                .with_context(|| format!("opening --ple {}", p.display()))?,
        ),
        None => None,
    };
    if a.cpu {
        session_deepseek41_on(
            a,
            &m,
            ple_file.as_ref(),
            CpuBackend::new(),
            None,
            "cpu",
            sup,
            t_load,
        )?;
        return Ok(files);
    }
    let budget = rustico_moe::parse_budget(&a.gpu.vram_budget)?;
    if let Some(idx) = a.vulkan {
        #[cfg(feature = "vulkan")]
        {
            let lim =
                crate::gpu::device_limit(budget, crate::gpu::device_memory(false, Some(idx), None));
            let dev = rustico_vulkan::VulkanBackend::new(idx)?;
            session_deepseek41_on(a, &m, ple_file.as_ref(), dev, lim, "vulkan", sup, t_load)?;
            return Ok(files);
        }
        #[cfg(not(feature = "vulkan"))]
        bail!("built without the `vulkan` feature (device {idx})");
    }
    if let Some(idx) = a.sycl {
        #[cfg(feature = "sycl")]
        {
            let lim =
                crate::gpu::device_limit(budget, crate::gpu::device_memory(false, None, Some(idx)));
            let dev = rustico_sycl::SyclBackend::new(idx)?;
            session_deepseek41_on(a, &m, ple_file.as_ref(), dev, lim, "sycl", sup, t_load)?;
            return Ok(files);
        }
        #[cfg(not(feature = "sycl"))]
        bail!("built without the `sycl` feature (device {idx})");
    }
    #[cfg(feature = "cuda")]
    {
        let lim = crate::gpu::device_limit(budget, crate::gpu::device_memory(false, None, None));
        let opts = rustico_cuda::CudaOptions::new(lim.unwrap_or(usize::MAX as u64) as usize);
        let dev = rustico_cuda::CudaBackend::with_options(0, opts)?;
        session_deepseek41_on(a, &m, ple_file.as_ref(), dev, lim, "cuda", sup, t_load)?;
        Ok(files)
    }
    #[cfg(not(feature = "cuda"))]
    bail!("built without CUDA: use --cpu, --sycl N or --vulkan N")
}

#[allow(clippy::too_many_arguments)]
fn session_deepseek41_on<B: Backend>(
    a: &Args,
    m: &rustico_gguf::GgufModel,
    ple_file: Option<&rustico_gguf::GgufFile>,
    dev: B,
    vram_budget: Option<u64>,
    backend_label: &str,
    sup: &Supervisor,
    t_load: Instant,
) -> Result<()> {
    let model_path = a.model_file();
    let addr: SocketAddr = format!("{}:{}", a.host, a.port)
        .parse()
        .with_context(|| format!("bad address {}:{}", a.host, a.port))?;
    let n_slots = a.gpu.parallel.max(1);
    let runner = crate::deepseek41::Runner::load(
        m,
        ple_file,
        dev,
        a.gpu.slot_ctx(),
        vram_budget,
        backend_label,
    )?;
    let n_ctx = runner.net.ctx();
    let batch = a.batch.clamp(1, crate::deepseek41::MAX_CHUNK);
    let tok = Tokenizer::from_gguf(m.header())?;
    let chat = a.chat_opts.template(m.header(), &tok)?;
    let chat_defaults = a.chat_opts.defaults()?;
    let mut sched = Scheduler::new(
        runner,
        SchedulerConfig {
            n_slots,
            n_ctx,
            prefill_chunk: batch,
            idle_chunk: 0,
            prompt_checkpoints: false,
            max_queue: a.max_queue,
        },
    )?;
    sched.attach(&sup.client);
    let first = sup.entry.is_some()
        || sup
            .server
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_none();
    let listening = if first {
        let name = a.alias.clone().unwrap_or_else(|| {
            model_path
                .file_name()
                .map_or("model".into(), |f| f.to_string_lossy().into_owned())
        });
        let state = AppState::new(
            sup.client.clone(),
            tok,
            chat,
            ServerConfig {
                model_name: name,
                n_ctx,
                n_slots,
                api_key: a.api_key.clone(),
                slot_save_path: a.slot_save_path.clone(),
            },
        )
        .with_model_control(sup.ctl.clone())
        .with_chat_defaults(chat_defaults)
        .with_capture(a.capture_requests)
        .with_device(backend_label);
        let state = match &a.ui_dir {
            Some(d) => state.with_ui_dir(d.clone()),
            None => state,
        };
        publish_or_serve(sup, state, addr)
    } else {
        listening_tail(sup, addr)
    };
    eprintln!(
        "loaded in {:.1} s on {backend_label}; {n_slots} slot(s) of {n_ctx} positions; {listening}",
        t_load.elapsed().as_secs_f64()
    );
    sup.ctl
        .set_state(rustico_server::lifecycle::ModelState::Loaded);
    let stats = sched.run();
    eprintln!(
        "served {} requests ({} cancelled, {} failed): {} prompt tokens ({} from the slot \
         cache), {} generated",
        stats.requests_done,
        stats.requests_cancelled,
        stats.requests_failed,
        stats.prompt_tokens,
        stats.cached_tokens,
        stats.generated_tokens
    );
    Ok(())
}

fn session_general_moe(a: &Args, sup: &Supervisor, t_load: Instant) -> Result<Vec<PathBuf>> {
    let model_path = a.model_file();
    let m = if a.splits.is_empty() {
        rustico_gguf::GgufModel::open(model_path)
    } else {
        let mut all = vec![model_path.to_path_buf()];
        all.extend_from_slice(&a.splits);
        rustico_gguf::GgufModel::open_files(&all)
    }
    .with_context(|| format!("opening {}", model_path.display()))?;
    let files: Vec<PathBuf> = m.files().iter().map(|f| f.path.clone()).collect();
    let addr: SocketAddr = format!("{}:{}", a.host, a.port)
        .parse()
        .with_context(|| format!("bad address {}:{}", a.host, a.port))?;
    let n_slots = a.gpu.parallel.max(1);
    let mut runner = crate::moe_arch::Runner::load(&m, a.gpu.slot_ctx(), a.threads)?;
    let (nl, ne) = (runner.net.config().n_layer, runner.net.config().n_embd);
    if let Some(cv) = a.steering.load(nl, ne)? {
        runner.net.set_control_vector(cv);
    }
    let n_ctx = runner.net.ctx();
    let batch = a.batch.clamp(1, crate::moe_arch::MAX_CHUNK);
    let tok = Tokenizer::from_gguf(m.header())?;
    let chat = a.chat_opts.template(m.header(), &tok)?;
    let chat_defaults = a.chat_opts.defaults()?;
    let mut sched = Scheduler::new(
        runner,
        SchedulerConfig {
            n_slots,
            n_ctx,
            prefill_chunk: batch,
            idle_chunk: 0,
            prompt_checkpoints: false,
            max_queue: a.max_queue,
        },
    )?;
    let max_draft = crate::nemochonk::max_draft(&a.spec, a.draft_max)?;
    if max_draft > 0 {
        let use_mtp = a.spec.iter().any(|s| s == "mtp");
        sched.enable_speculative(rustico_engine::SpecConfig {
            max_draft,
            mtp: use_mtp,
            ngram_n: a.ngram_n.max(1),
            force: a.spec_force,
            ..Default::default()
        })?;
    }
    sched.attach(&sup.client);
    let first = sup.entry.is_some()
        || sup
            .server
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_none();
    let listening = if first {
        let name = a.alias.clone().unwrap_or_else(|| {
            model_path
                .file_name()
                .map_or("model".into(), |f| f.to_string_lossy().into_owned())
        });
        let state = AppState::new(
            sup.client.clone(),
            tok,
            chat,
            ServerConfig {
                model_name: name,
                n_ctx,
                n_slots,
                api_key: a.api_key.clone(),
                slot_save_path: a.slot_save_path.clone(),
            },
        )
        .with_model_control(sup.ctl.clone())
        .with_chat_defaults(chat_defaults)
        .with_capture(a.capture_requests)
        .with_device("cpu");
        let state = match &a.ui_dir {
            Some(d) => state.with_ui_dir(d.clone()),
            None => state,
        };
        publish_or_serve(sup, state, addr)
    } else {
        listening_tail(sup, addr)
    };
    eprintln!(
        "loaded in {:.1} s on cpu; {n_slots} slot(s) of {n_ctx} positions; {listening}",
        t_load.elapsed().as_secs_f64()
    );
    sup.ctl
        .set_state(rustico_server::lifecycle::ModelState::Loaded);
    let stats = sched.run();
    eprintln!(
        "served {} requests ({} cancelled, {} failed): {} prompt tokens ({} from the slot \
         cache), {} generated",
        stats.requests_done,
        stats.requests_cancelled,
        stats.requests_failed,
        stats.prompt_tokens,
        stats.cached_tokens,
        stats.generated_tokens
    );
    Ok(files)
}

fn session_universal(a: &Args, sup: &Supervisor, t_load: Instant) -> Result<Vec<PathBuf>> {
    let model_path = a.model_file();
    let m = if a.splits.is_empty() {
        rustico_gguf::GgufModel::open(model_path)
    } else {
        let mut all = vec![model_path.to_path_buf()];
        all.extend_from_slice(&a.splits);
        rustico_gguf::GgufModel::open_files(&all)
    }
    .with_context(|| format!("opening {}", model_path.display()))?;
    if a.cpu {
        return session_universal_on(a, &m, CpuBackend::new(), sup, t_load);
    }
    if let Some(idx) = a.vulkan {
        #[cfg(feature = "vulkan")]
        return session_universal_on(a, &m, rustico_vulkan::VulkanBackend::new(idx)?, sup, t_load);
        #[cfg(not(feature = "vulkan"))]
        bail!("built without the `vulkan` feature (device {idx})");
    }
    if let Some(idx) = a.sycl {
        #[cfg(feature = "sycl")]
        {
            if !rustico_sycl::is_stub()
                && rustico_model::Arch::from_header(m.header())
                    .is_some_and(rustico_model::Arch::is_inkling2)
            {
                return session_sycl_inkling2(a, &m, idx, sup, t_load);
            }
            return session_universal_on(a, &m, rustico_sycl::SyclBackend::new(idx)?, sup, t_load);
        }
        #[cfg(not(feature = "sycl"))]
        bail!("built without the `sycl` feature (device {idx})");
    }
    #[cfg(feature = "cuda")]
    {
        session_universal_on(
            a,
            &m,
            rustico_cuda::CudaBackend::new(0, a.gpu.vram_bytes()? as usize)?,
            sup,
            t_load,
        )
    }
    #[cfg(not(feature = "cuda"))]
    session_universal_on(a, &m, CpuBackend::new(), sup, t_load)
}

fn session_universal_on<B: Backend>(
    a: &Args,
    m: &rustico_gguf::GgufModel,
    backend: B,
    sup: &Supervisor,
    t_load: Instant,
) -> Result<Vec<PathBuf>> {
    let model_path = a.model_file();
    let files: Vec<PathBuf> = m.files().iter().map(|f| f.path.clone()).collect();
    let addr: SocketAddr = format!("{}:{}", a.host, a.port)
        .parse()
        .with_context(|| format!("bad address {}:{}", a.host, a.port))?;
    let n_slots = a.gpu.parallel.max(1);
    let mut runner = crate::universal::UniversalRunner::load(backend, m, a.gpu.slot_ctx())?;
    let (nl, ne) = runner.layer_dims();
    if let Some(cv) = a.steering.load(nl, ne)? {
        runner.set_control_vector(cv);
    }
    let media_ok = rustico_engine::Forward::media_supported(&runner);
    let n_ctx = runner.n_ctx;
    let dev = runner.device_name.clone();
    let batch = a.batch.clamp(1, crate::universal::MAX_CHUNK);
    let tok = Tokenizer::from_gguf(m.header())?;
    let chat = a.chat_opts.template(m.header(), &tok)?;
    let chat_defaults = a.chat_opts.defaults()?;
    let sched_cfg = SchedulerConfig {
        n_slots,
        n_ctx,
        prefill_chunk: batch,
        idle_chunk: 0,
        prompt_checkpoints: false,
        max_queue: a.max_queue,
    };
    let first = sup.entry.is_some()
        || sup
            .server
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_none();
    let listening = if first {
        let name = a.alias.clone().unwrap_or_else(|| {
            model_path
                .file_name()
                .map_or("model".into(), |f| f.to_string_lossy().into_owned())
        });
        let state = AppState::new(
            sup.client.clone(),
            tok,
            chat,
            ServerConfig {
                model_name: name,
                n_ctx,
                n_slots,
                api_key: a.api_key.clone(),
                slot_save_path: a.slot_save_path.clone(),
            },
        )
        .with_model_control(sup.ctl.clone())
        .with_chat_defaults(chat_defaults)
        .with_capture(a.capture_requests)
        .with_device(&dev);
        let state = match (&a.mmproj, media_ok) {
            (Some(p), true) => {
                let t = Instant::now();
                let on_cpu = a.cpu || a.vision_device == VisionDevice::Cpu;
                let cache_bytes = rustico_moe::parse_size(&a.vision_cache_ram)? as usize;
                let enc = crate::vision::ImageTower::load(
                    p,
                    !on_cpu,
                    a.sycl.filter(|_| !on_cpu),
                    cache_bytes,
                )?;
                eprintln!(
                    "vision: {} on the {}, loaded in {:.1} s",
                    p.display(),
                    if enc.on_gpu() { "GPU" } else { "CPU" },
                    t.elapsed().as_secs_f64()
                );
                state
                    .with_vision(std::sync::Arc::new(enc))
                    .with_remote_media(a.allow_remote_media)
            }
            (Some(_), false) => {
                eprintln!(
                    "warning: --mmproj ignored (this architecture does not support vision yet)"
                );
                state
            }
            (None, _) => state,
        };
        let state = match &a.ui_dir {
            Some(d) => state.with_ui_dir(d.clone()),
            None => state,
        };
        publish_or_serve(sup, state, addr)
    } else {
        listening_tail(sup, addr)
    };
    eprintln!(
        "loaded in {:.1} s on {dev}; {n_slots} slot(s) of {n_ctx} positions; {listening}",
        t_load.elapsed().as_secs_f64()
    );
    sup.ctl
        .set_state(rustico_server::lifecycle::ModelState::Loaded);
    let stats = if let Some(draft_path) = &a.draft_model {
        let draft_m = rustico_gguf::GgufModel::open(draft_path)
            .with_context(|| format!("opening draft model {}", draft_path.display()))?;
        let use_cpu = a.draft_device == crate::run::DraftDevice::Cpu
            || (a.draft_device == crate::run::DraftDevice::Auto && a.cpu);
        macro_rules! run_draft_sched {
            ($draft:expr) => {{
                let pair = rustico_engine::DraftSpecRunner::new(runner, $draft)
                    .map_err(anyhow::Error::msg)?;
                let mut sched = Scheduler::new(pair, sched_cfg)?;
                sched.enable_speculative(rustico_engine::SpecConfig {
                    max_draft: a.draft_max.max(1),
                    ngram_n: a.ngram_n.max(1),
                    mtp: true,
                    force: a.spec_force,
                    ..Default::default()
                })?;
                sched.attach(&sup.client);
                sched.run()
            }};
        }
        #[cfg(feature = "sycl")]
        if !use_cpu && let Some(idx) = a.sycl {
            let d = crate::universal::UniversalRunner::load(
                rustico_sycl::SyclBackend::new(idx)?,
                &draft_m,
                n_ctx,
            )?;
            let stats = run_draft_sched!(d);
            eprintln!(
                "served {} requests ({} cancelled, {} failed): {} prompt tokens ({} from the slot \
                 cache), {} generated",
                stats.requests_done,
                stats.requests_cancelled,
                stats.requests_failed,
                stats.prompt_tokens,
                stats.cached_tokens,
                stats.generated_tokens
            );
            return Ok(files);
        }
        #[cfg(feature = "cuda")]
        if !use_cpu && !a.cpu && a.sycl.is_none() && a.vulkan.is_none() {
            let d = crate::universal::UniversalRunner::load(
                rustico_cuda::CudaBackend::new(0, a.gpu.vram_bytes()? as usize)?,
                &draft_m,
                n_ctx,
            )?;
            let stats = run_draft_sched!(d);
            eprintln!(
                "served {} requests ({} cancelled, {} failed): {} prompt tokens ({} from the slot \
                 cache), {} generated",
                stats.requests_done,
                stats.requests_cancelled,
                stats.requests_failed,
                stats.prompt_tokens,
                stats.cached_tokens,
                stats.generated_tokens
            );
            return Ok(files);
        }
        if crate::minicpm::is_minicpm(draft_path) {
            let d = crate::minicpm::Runner::load(&draft_m, n_ctx, a.threads)?;
            run_draft_sched!(d)
        } else {
            let d = crate::universal::UniversalRunner::load(CpuBackend::new(), &draft_m, n_ctx)?;
            run_draft_sched!(d)
        }
    } else {
        let mut sched = Scheduler::new(runner, sched_cfg)?;
        let max_draft = crate::nemochonk::max_draft(&a.spec, a.draft_max)?;
        if max_draft > 0 {
            sched.enable_speculative(rustico_engine::SpecConfig {
                max_draft,
                ngram_n: a.ngram_n.max(1),
                force: a.spec_force,
                ..Default::default()
            })?;
        }
        sched.attach(&sup.client);
        sched.run()
    };
    eprintln!(
        "served {} requests ({} cancelled, {} failed): {} prompt tokens ({} from the slot \
         cache), {} generated",
        stats.requests_done,
        stats.requests_cancelled,
        stats.requests_failed,
        stats.prompt_tokens,
        stats.cached_tokens,
        stats.generated_tokens
    );
    Ok(files)
}

#[cfg(feature = "sycl")]
fn session_sycl_inkling2(
    a: &Args,
    m: &rustico_gguf::GgufModel,
    device_idx: usize,
    sup: &Supervisor,
    t_load: Instant,
) -> Result<Vec<PathBuf>> {
    let model_path = a.model_file();
    let files: Vec<PathBuf> = m.files().iter().map(|f| f.path.clone()).collect();
    let addr: SocketAddr = format!("{}:{}", a.host, a.port)
        .parse()
        .with_context(|| format!("bad address {}:{}", a.host, a.port))?;
    let n_slots = a.gpu.parallel.max(1);
    let mut runner = crate::universal::SyclInklingRunner::load(device_idx, m, a.gpu.slot_ctx())?;
    let (nl, ne) = runner.layer_dims();
    if let Some(cv) = a.steering.load(nl, ne)? {
        runner.set_control_vector(&cv)?;
    }
    let n_ctx = runner.n_ctx;
    let dev = runner.device_name.clone();
    let batch = a.batch.clamp(1, crate::universal::MAX_CHUNK);
    let tok = Tokenizer::from_gguf(m.header())?;
    let chat = a.chat_opts.template(m.header(), &tok)?;
    let chat_defaults = a.chat_opts.defaults()?;
    let mut sched = Scheduler::new(
        runner,
        SchedulerConfig {
            n_slots,
            n_ctx,
            prefill_chunk: batch,
            idle_chunk: 0,
            prompt_checkpoints: false,
            max_queue: a.max_queue,
        },
    )?;
    let max_draft = crate::nemochonk::max_draft(&a.spec, a.draft_max)?;
    if max_draft > 0 {
        let use_mtp = a.spec.iter().any(|s| s == "mtp");
        sched.enable_speculative(rustico_engine::SpecConfig {
            max_draft,
            mtp: use_mtp,
            ngram_n: a.ngram_n.max(1),
            force: a.spec_force,
            ..Default::default()
        })?;
    }
    sched.attach(&sup.client);
    let first = sup.entry.is_some()
        || sup
            .server
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_none();
    let listening = if first {
        let name = a.alias.clone().unwrap_or_else(|| {
            model_path
                .file_name()
                .map_or("model".into(), |f| f.to_string_lossy().into_owned())
        });
        let state = AppState::new(
            sup.client.clone(),
            tok,
            chat,
            ServerConfig {
                model_name: name,
                n_ctx,
                n_slots,
                api_key: a.api_key.clone(),
                slot_save_path: a.slot_save_path.clone(),
            },
        )
        .with_model_control(sup.ctl.clone())
        .with_chat_defaults(chat_defaults)
        .with_capture(a.capture_requests)
        .with_device(&dev);
        let state = match &a.mmproj {
            Some(p) => {
                let t = Instant::now();
                let sycl_vis = if a.vision_device == VisionDevice::Cpu {
                    None
                } else {
                    Some(device_idx)
                };
                let cache_bytes = rustico_moe::parse_size(&a.vision_cache_ram)? as usize;
                let enc = crate::vision::ImageTower::load(p, false, sycl_vis, cache_bytes)?;
                eprintln!(
                    "vision: {} on the {}, loaded in {:.1} s",
                    p.display(),
                    if enc.on_gpu() { "GPU" } else { "CPU" },
                    t.elapsed().as_secs_f64()
                );
                state
                    .with_vision(std::sync::Arc::new(enc))
                    .with_remote_media(a.allow_remote_media)
            }
            None => state,
        };
        let state = match &a.ui_dir {
            Some(d) => state.with_ui_dir(d.clone()),
            None => state,
        };
        publish_or_serve(sup, state, addr)
    } else {
        listening_tail(sup, addr)
    };
    eprintln!(
        "loaded in {:.1} s on {dev}; {n_slots} slot(s) of {n_ctx} positions; {listening}",
        t_load.elapsed().as_secs_f64()
    );
    sup.ctl
        .set_state(rustico_server::lifecycle::ModelState::Loaded);
    let stats = sched.run();
    eprintln!(
        "served {} requests ({} cancelled, {} failed): {} prompt tokens ({} from the slot \
         cache), {} generated",
        stats.requests_done,
        stats.requests_cancelled,
        stats.requests_failed,
        stats.prompt_tokens,
        stats.cached_tokens,
        stats.generated_tokens
    );
    Ok(files)
}

#[cfg(any(feature = "cuda", feature = "sycl", feature = "vulkan"))]
fn session_nemochonk(a: &Args, sup: &Supervisor, t_load: Instant) -> Result<Vec<PathBuf>> {
    crate::nemochonk::refuse(&[
        (a.ngram_cache.is_some(), "--ngram-cache"),
        (a.ngram_static.is_some(), "--ngram-static"),
        (a.cpu, "--cpu"),
    ])?;
    if let Some(idx) = a.vulkan {
        #[cfg(feature = "vulkan")]
        return serve_nemochonk(
            a,
            sup,
            t_load,
            rustico_vulkan::nemochonk::VulkanNemo::new(idx)?,
            "vulkan",
        );
        #[cfg(not(feature = "vulkan"))]
        bail!("built without the `vulkan` feature (device {idx})");
    }
    if let Some(idx) = a.sycl {
        #[cfg(feature = "sycl")]
        return serve_nemochonk(a, sup, t_load, rustico_sycl::SyclDevice::new(idx)?, "sycl");
        #[cfg(not(feature = "sycl"))]
        bail!("built without the `sycl` feature (device {idx})");
    }
    #[cfg(feature = "cuda")]
    return serve_nemochonk(
        a,
        sup,
        t_load,
        rustico_cuda::nemochonk::CudaNemo::new(0)?,
        "cuda",
    );
    #[cfg(not(feature = "cuda"))]
    bail!("built without CUDA: add --sycl N or --vulkan N")
}

#[cfg(any(feature = "cuda", feature = "sycl", feature = "vulkan"))]
fn serve_nemochonk<D: rustico_nemochonk::NemoDevice>(
    a: &Args,
    sup: &Supervisor,
    t_load: Instant,
    dev: D,
    device: &str,
) -> Result<Vec<PathBuf>> {
    let model_path = a.model_file();
    let m = if a.splits.is_empty() {
        rustico_gguf::GgufModel::open(model_path)
    } else {
        let mut all = vec![model_path.to_path_buf()];
        all.extend_from_slice(&a.splits);
        rustico_gguf::GgufModel::open_files(&all)
    }
    .with_context(|| format!("opening {}", model_path.display()))?;
    let files: Vec<PathBuf> = m.files().iter().map(|f| f.path.clone()).collect();
    let addr: SocketAddr = format!("{}:{}", a.host, a.port)
        .parse()
        .with_context(|| format!("bad address {}:{}", a.host, a.port))?;
    if a.batch == 0 {
        bail!("--batch must be at least 1");
    }
    let n_slots = a.gpu.parallel.max(1);
    let n_ctx = a.gpu.slot_ctx();
    let threads = a
        .threads
        .unwrap_or_else(|| rustico_cpu::threads::physical_cores().len().max(1));
    let tok = Tokenizer::from_gguf(m.header())?;
    let chat = a.chat_opts.template(m.header(), &tok)?;
    let chat_defaults = a.chat_opts.defaults()?;
    let batch = a.batch.min(crate::nemochonk::MAX_CHUNK);
    let max_draft = crate::nemochonk::max_draft(&a.spec, a.draft_max.min(batch - 1))?;
    let mut runner = crate::nemochonk::load(
        &m,
        &crate::nemochonk::LoadOptions {
            memory: device_memory(a),
            vram_budget: rustico_moe::parse_budget(&a.gpu.vram_budget)?,
            ram_budget: a.gpu.ram_bytes()?,
            ctx: n_ctx,
            n_seq: n_slots,
            chunk: batch,
            threads,
            max_draft,
            usage: Some(crate::nemochonk::usage_path(model_path)),
            adapt: crate::nemochonk::adapts(a.gpu.expert_cache.as_deref())?,
            cache_k: crate::inspect::cache_type(&a.gpu.cache_type_k)?,
            cache_v: crate::inspect::cache_type(&a.gpu.cache_type_v)?,
            adaptive_topk: a.adaptive_topk.then(|| rustico_nemochonk::AdaptiveTopK {
                min_k: a.adaptive_topk_min.max(1),
                cum_mass: a.adaptive_topk_mass,
                ..Default::default()
            }),
            mtp_file: a.drafter.clone(),
            draft_vocab: a.draft_vocab.clone(),
        },
        dev,
    )?;
    let (nl, ne) = runner.layer_dims();
    if let Some(cv) = a.steering.load(nl, ne)? {
        runner.set_control_vector(&cv)?;
    }
    let mut sched = Scheduler::new(
        runner,
        SchedulerConfig {
            n_slots,
            n_ctx,
            prefill_chunk: batch,
            idle_chunk: 0,
            prompt_checkpoints: !a.no_prompt_checkpoints,
            max_queue: a.max_queue,
        },
    )?;
    if max_draft > 0 {
        let use_mtp = a.spec.iter().any(|s| s == "mtp");
        sched.enable_speculative(rustico_engine::SpecConfig {
            max_draft,
            mtp: use_mtp,
            ngram_n: a.ngram_n.max(1),
            force: a.spec_force,
            ..Default::default()
        })?;
    }
    let prefix_ram = rustico_moe::parse_size(&a.prefix_cache_ram)?;
    if prefix_ram > 0 {
        sched.enable_prefix_cache(a.prefix_block, prefix_ram as usize)?;
        if let Some(dir) = &a.kv_disk_cache {
            let max = rustico_moe::parse_size(&a.kv_disk_max)?;
            sched.enable_disk_cache(dir, disk_tag(a, true), max, a.kv_disk_zstd)?;
        }
    } else if a.kv_disk_cache.is_some() {
        bail!("--kv-disk-cache needs --prefix-cache-ram");
    }
    if let Some(dir) = &a.slot_save_path {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        sched.enable_slot_files(disk_tag(a, false), a.kv_disk_zstd)?;
    }
    sched.attach(&sup.client);
    let first = sup.entry.is_some()
        || sup
            .server
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_none();
    let listening = if first {
        let name = a.alias.clone().unwrap_or_else(|| {
            model_path
                .file_name()
                .map_or("model".into(), |f| f.to_string_lossy().into_owned())
        });
        let state = AppState::new(
            sup.client.clone(),
            tok,
            chat,
            ServerConfig {
                model_name: name,
                n_ctx,
                n_slots,
                api_key: a.api_key.clone(),
                slot_save_path: a.slot_save_path.clone(),
            },
        )
        .with_model_control(sup.ctl.clone())
        .with_chat_defaults(chat_defaults)
        .with_capture(a.capture_requests)
        .with_device(device);
        let state = match &a.mmproj {
            Some(p) => {
                let t = Instant::now();
                let on_cpu = a.cpu || a.vision_device == VisionDevice::Cpu;
                let cache_bytes = rustico_moe::parse_size(&a.vision_cache_ram)? as usize;
                let enc = crate::vision::ImageTower::load(
                    p,
                    !on_cpu && a.sycl.is_none(),
                    a.sycl.filter(|_| !on_cpu),
                    cache_bytes,
                )?;
                eprintln!(
                    "vision: {} on the {}, loaded in {:.1} s",
                    p.display(),
                    if enc.on_gpu() { "GPU" } else { "CPU" },
                    t.elapsed().as_secs_f64()
                );
                state
                    .with_vision(std::sync::Arc::new(enc))
                    .with_remote_media(a.allow_remote_media)
            }
            None => state,
        };
        let state = match &a.ui_dir {
            Some(d) => state.with_ui_dir(d.clone()),
            None => state,
        };
        publish_or_serve(sup, state, addr)
    } else {
        listening_tail(sup, addr)
    };
    eprintln!(
        "loaded in {:.1} s on {device}; {n_slots} slot(s) of {n_ctx} positions; {listening}",
        t_load.elapsed().as_secs_f64()
    );
    sup.ctl
        .set_state(rustico_server::lifecycle::ModelState::Loaded);
    let stats = sched.run();
    eprintln!(
        "served {} requests ({} cancelled, {} failed): {} prompt tokens ({} from the slot \
         cache), {} generated",
        stats.requests_done,
        stats.requests_cancelled,
        stats.requests_failed,
        stats.prompt_tokens,
        stats.cached_tokens,
        stats.generated_tokens
    );
    Ok(files)
}

/// Prompt tokens per layer-major super-chunk on CUDA while nothing is generating (`K2.4`).
#[cfg(feature = "cuda")]
const IDLE_BATCH_CUDA: usize = 8192;

/// The state the handlers of one model share: tokenizer, template, defaults, the image tower.
/// `managed`: the model is one of several (`--config`); the registry answers for the API key and
/// CORS, and there is no router.
#[allow(clippy::too_many_arguments)]
fn build_state(
    a: &Args,
    sup: &Supervisor,
    tok: Tokenizer,
    chat: Option<rustico_tokenizer::ChatTemplate>,
    chat_defaults: rustico_server::reasoning::ChatDefaults,
    cfg: &SchedulerConfig,
    device: &str,
    managed: bool,
) -> Result<AppState> {
    let name = a.alias.clone().unwrap_or_else(|| {
        a.model_file()
            .file_name()
            .map_or("model".into(), |f| f.to_string_lossy().into_owned())
    });
    let state = AppState::new(
        sup.client.clone(),
        tok,
        chat,
        ServerConfig {
            model_name: name,
            n_ctx: cfg.n_ctx,
            n_slots: cfg.n_slots,
            api_key: if managed { None } else { a.api_key.clone() },
            slot_save_path: a.slot_save_path.clone(),
        },
    );
    let state = state
        .with_model_control(sup.ctl.clone())
        .with_chat_defaults(chat_defaults)
        .with_capture(a.capture_requests)
        .with_cors_origins(
            a.cors_origin
                .iter()
                .filter(|_| !managed)
                .flat_map(|s| s.split(','))
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect(),
        )
        .with_device(device);
    let state = match &a.ui_dir {
        Some(d) => state.with_ui_dir(d.clone()),
        None => state,
    };
    let state = match &a.mmproj {
        Some(p) => {
            let t = std::time::Instant::now();
            let on_cpu = a.cpu || a.vision_device == VisionDevice::Cpu;
            let enc = crate::vision::ImageTower::load(
                p,
                !on_cpu,
                a.sycl.filter(|_| !on_cpu),
                rustico_moe::parse_size(&a.vision_cache_ram)? as usize,
            )?;
            eprintln!(
                "vision: {} on the {}, loaded in {:.1} s",
                p.display(),
                if enc.on_gpu() { "GPU" } else { "CPU" },
                t.elapsed().as_secs_f64()
            );
            state
                .with_vision(std::sync::Arc::new(enc))
                .with_remote_media(a.allow_remote_media)
        }
        None => state,
    };
    let state = match a.router.as_ref().filter(|_| !managed) {
        Some(p) => {
            let text =
                std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
            let rc = rustico_server::router::RouterConfig::parse(&text)?;
            eprintln!(
                "router: {} upstream(s), {} alias(es)",
                rc.upstreams.len(),
                rc.aliases.len()
            );
            let name = state.cfg.model_name.clone();
            state.with_router(std::sync::Arc::new(rustico_server::router::Router::new(
                rc,
                Some(name),
            )))
        }
        None => state,
    };
    Ok(state)
}

/// What the memory plan of a CUDA model decides for the server.
#[derive(Clone, Copy, Default)]
struct Placement {
    /// Some experts run on the CPU.
    hybrid: bool,
    /// `--idle-batch` when not given.
    idle: usize,
}

fn serve<B: Backend>(
    a: &Args,
    m: &rustico_gguf::GgufModel,
    model: &mut Model<'_, B>,
    t_load: Instant,
    ram_left: Option<u64>,
    placed: Placement,
    sup: &Supervisor,
) -> Result<()>
where
    B::Error: std::error::Error + Send + Sync + 'static,
{
    if let Some(cv) = a
        .steering
        .load(model.dims.layers.len(), model.dims.n_embd)?
    {
        model.set_control_vector(&cv)?;
    }
    let addr: SocketAddr = format!("{}:{}", a.host, a.port)
        .parse()
        .with_context(|| format!("bad address {}:{}", a.host, a.port))?;
    if a.batch == 0 {
        bail!("--batch must be at least 1");
    }
    let mut idle = a.idle_batch.unwrap_or(placed.idle);
    let tok = Tokenizer::from_gguf(m.header())?;
    let chat = a.chat_opts.template(m.header(), &tok)?;
    let mut chat_defaults = a.chat_opts.defaults()?;
    chat_defaults.tool_dialect = chat_defaults.tool_dialect.resolve(
        chat.as_ref().map_or("", |c| c.source()),
        m.header().architecture().unwrap_or(""),
    );
    eprintln!("tool-call syntax: {:?}", chat_defaults.tool_dialect);
    let cfg = SchedulerConfig {
        n_slots: a.gpu.parallel.max(1),
        n_ctx: a.gpu.slot_ctx(),
        prefill_chunk: a.batch,
        idle_chunk: 0,
        prompt_checkpoints: !a.no_prompt_checkpoints,
        max_queue: a.max_queue,
    };
    let block = a.spec.iter().any(|s| s == "dflash2");
    let dfile = match (&a.drafter, block) {
        (Some(p), true) => Some(crate::drafter::open(p)?),
        (None, true) => bail!("--spec dflash2 needs --drafter <gguf>"),
        (Some(_), false) => bail!("--drafter without --spec dflash2"),
        (None, false) => None,
    };
    let dflash = match &dfile {
        Some(f) => Some(crate::drafter::build(f, &model.dims, a.sycl)?),
        None => None,
    };
    let mut runner = if idle > a.batch && dflash.is_none() {
        ModelRunner::new_with_prefill(model, a.batch, a.batch.max(idle))?
    } else {
        match ModelRunner::new(model, a.batch.max(idle)) {
            Ok(r) => r,
            Err(e) if idle > a.batch && a.idle_batch.is_none() => {
                eprintln!(
                    "idle prefill batch {idle}: buffers do not fit ({e}); using --batch {}",
                    a.batch
                );
                idle = a.batch;
                ModelRunner::new(model, a.batch)?
            }
            Err(e) => return Err(e.into()),
        }
    };
    if let Some(d) = &dflash {
        runner = runner.with_drafter(d.as_ref())?;
    }
    let cfg = SchedulerConfig {
        idle_chunk: idle,
        ..cfg
    };
    let mut sched = Scheduler::new(runner, cfg)?;
    let mut prefix_ram = rustico_moe::parse_size(&a.prefix_cache_ram)?;
    if let Some(left) = ram_left
        && prefix_ram > left
    {
        eprintln!(
            "ram budget: prefix cache cut from {} MiB to {} MiB (--ram-budget {})",
            prefix_ram >> 20,
            left >> 20,
            a.gpu.ram_budget
        );
        prefix_ram = left;
    }
    if prefix_ram > 0 {
        sched.enable_prefix_cache(a.prefix_block, prefix_ram as usize)?;
        if let Some(dir) = &a.kv_disk_cache {
            let tag = disk_tag(a, true);
            let max = rustico_moe::parse_size(&a.kv_disk_max)?;
            sched.enable_disk_cache(dir, tag, max, a.kv_disk_zstd)?;
        }
    } else if a.kv_disk_cache.is_some() {
        bail!("--kv-disk-cache needs --prefix-cache-ram");
    }
    if a.ngram_cache.is_some() || a.ngram_static.is_some() {
        use rustico_spec::ngram::{NgramCache, NgramSet};
        let tag = crate::ngram_build::tokenizer_tag(&tok);
        let static_ = match &a.ngram_static {
            Some(p) => Some(NgramCache::load(p, tag).with_context(|| {
                format!(
                    "{}: missing, damaged or for another vocabulary",
                    p.display()
                )
            })?),
            None => None,
        };
        let mut set = NgramSet::new(a.ngram_n.max(1), a.ngram_max, static_);
        if let Some(p) = &a.ngram_cache
            && let Some(c) = NgramCache::load(p, tag).filter(|c| c.n_max() == a.ngram_n.max(1))
        {
            eprintln!("ngram: {} contexts loaded from {}", c.len(), p.display());
            set.dynamic = c;
        }
        sched.enable_ngram(
            set,
            a.ngram_cache.clone().map(|p| (p, tag)),
            a.ngram_save_every,
        );
    }
    if !a.spec.is_empty() {
        for m in &a.spec {
            match m.as_str() {
                "ngram" => {}
                "mtp" => {}
                "dflash2" => {}
                other => bail!("unknown --spec method {other:?} (ngram, mtp, dflash2)"),
            }
        }
        let max_draft = match &dflash {
            Some(d) => a.draft_max.min(d.block() - 1),
            None => a.draft_max,
        };
        sched.enable_speculative(rustico_engine::SpecConfig {
            max_draft,
            block,
            ngram: a.spec.iter().any(|m| m == "ngram"),
            ngram_n: a.ngram_n.max(1),
            force: a.spec_force,
            mtp: a.spec.iter().any(|m| m == "mtp"),
            mtp_min_p: a
                .spec_min_p
                .unwrap_or(if placed.hybrid { 0.5 } else { 0.0 }),
            ..Default::default()
        })?;
    }
    if let Some(dir) = &a.slot_save_path {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        sched.enable_slot_files(disk_tag(a, false), a.kv_disk_zstd)?;
    }
    let engram_file = engram_stats_file(a);
    if let Some(f) = &engram_file {
        let t = Instant::now();
        if let Some(prior) = rustico_kv::engram_stats::load(f, engram_tag(a)) {
            let n = model.engram_warm(&prior);
            eprintln!(
                "engram: {n} hot rows loaded into the row cache from {} ({:.1} s)",
                f.display(),
                t.elapsed().as_secs_f64()
            );
        }
    }
    // The HTTP server and its state are made once and outlive the model: a reload only brings a
    // new scheduler, which takes over the client the handlers hold.
    sched.attach(&sup.client);
    let first = sup
        .server
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_none();
    if let Some(entry) = &sup.entry {
        // One of several models: the registry's server routes to this state while it is loaded.
        let state = build_state(
            a,
            sup,
            tok,
            chat,
            chat_defaults,
            &cfg,
            model.backend().name(),
            true,
        )?;
        entry.publish(std::sync::Arc::new(state));
    } else if first {
        let state = build_state(
            a,
            sup,
            tok,
            chat,
            chat_defaults,
            &cfg,
            model.backend().name(),
            false,
        )?;
        let handle = std::thread::spawn(move || rustico_server::serve(state, addr));
        *sup.server.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
    }
    let listening = match &sup.entry {
        Some(_) => "ready".to_string(),
        None => format!("listening on http://{addr} (Ctrl-C to stop)"),
    };
    eprintln!(
        "loaded in {:.1} s on {}; {} slot(s) of {} positions; {listening}",
        t_load.elapsed().as_secs_f64(),
        model.backend().name(),
        cfg.n_slots,
        cfg.n_ctx
    );
    let client = sup.client.clone();
    let stop = std::sync::atomic::AtomicBool::new(false);
    let stats = std::thread::scope(|sc| {
        if let Some(idle) = sup.ctl.idle_unload() {
            let (stop, client, ctl) = (&stop, &client, &sup.ctl);
            sc.spawn(move || {
                let mut idle_since = Instant::now();
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(100));
                    let t = client.telemetry();
                    if t.load.queued + t.load.prefilling + t.load.decoding > 0 {
                        idle_since = Instant::now();
                    } else if idle_since.elapsed() >= idle && ctl.begin_unload() {
                        eprintln!(
                            "idle for {:.1} s: unloading the model",
                            idle_since.elapsed().as_secs_f64()
                        );
                        client.shutdown();
                        break;
                    }
                }
            });
        }
        sup.ctl
            .set_state(rustico_server::lifecycle::ModelState::Loaded);
        let stats = sched.run();
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        stats
    });
    if let Some(e) = &sup.entry {
        e.unpublish();
    }
    if block {
        crate::drafter::report(&stats);
    } else if stats.spec_verifies > 0 {
        eprintln!(
            "speculation: {} verification passes, {} tokens drafted, {} accepted ({:.0}%), {} rollbacks",
            stats.spec_verifies,
            stats.spec_drafted,
            stats.spec_accepted,
            100.0 * stats.spec_accepted as f64 / stats.spec_drafted.max(1) as f64,
            stats.spec_rollbacks
        );
        eprintln!(
            "speculation time: {:.2} s verifying ({:.1} ms per pass), {:.2} s drafting ({:.2} ms per token), {:.2} s rolling back ({:.1} ms each)",
            stats.spec_verify_time.as_secs_f64(),
            1e3 * stats.spec_verify_time.as_secs_f64() / stats.spec_verifies as f64,
            stats.spec_draft_time.as_secs_f64(),
            1e3 * stats.spec_draft_time.as_secs_f64() / stats.spec_drafted.max(1) as f64,
            stats.spec_rollback_time.as_secs_f64(),
            1e3 * stats.spec_rollback_time.as_secs_f64() / stats.spec_rollbacks.max(1) as f64
        );
    }
    let cm = client.cache_metrics();
    if let Some((p, used, budget)) = cm.prefix {
        eprintln!(
            "prefix cache: {:.1}% of the prompt tokens served from it ({} restores, RAM tier {} of \
             {} lookups hit, {:.1}/{:.1} MiB used, {} blocks evicted)",
            100.0 * cm.prefix_restored_tokens as f64 / cm.prompt_tokens.max(1) as f64,
            cm.prefix_restores,
            p.hits,
            p.lookups,
            used as f64 / 1048576.0,
            budget as f64 / 1048576.0,
            p.evicted_blocks
        );
    }
    if let Some(d) = cm.disk {
        eprintln!(
            "disk tier: {} blocks written ({:.1} MiB), {} reads hit, {} missed, {} files pruned",
            d.written_blocks,
            d.written_bytes as f64 / 1048576.0,
            d.read_hits,
            d.read_misses,
            d.pruned_files
        );
    }
    if let Some(f) = &engram_file {
        let rows = model.engram_hot_rows(ENGRAM_STATS_ROWS);
        if !rows.is_empty() {
            match rustico_kv::engram_stats::save(f, engram_tag(a), &rows) {
                Ok(()) => eprintln!("engram: {} hot rows saved to {}", rows.len(), f.display()),
                Err(e) => eprintln!("engram: cannot save {}: {e}", f.display()),
            }
        }
    }
    eprintln!(
        "served {} requests ({} cancelled, {} failed): {} prompt tokens ({} from the slot \
         cache, {} rewinds to {} prompt checkpoints), {} generated",
        stats.requests_done,
        stats.requests_cancelled,
        stats.requests_failed,
        stats.prompt_tokens,
        stats.cached_tokens,
        stats.rewinds,
        stats.checkpoints,
        stats.generated_tokens
    );
    Ok(())
}

/// Rows of the Engram statistics kept in the file.
const ENGRAM_STATS_ROWS: usize = 1 << 20;

/// The model files: name, size and mtime of each.
fn model_files(a: &Args) -> String {
    std::iter::once(a.model_file())
        .chain(&a.splits)
        .map(|p| {
            let m = std::fs::metadata(p).ok();
            let mtime = m
                .as_ref()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_secs());
            format!(
                "{}:{}:{mtime}",
                p.file_name()
                    .map_or(String::new(), |f| f.to_string_lossy().into()),
                m.map_or(0, |m| m.len())
            )
        })
        .collect::<Vec<_>>()
        .join("|")
}

/// What makes the Engram statistics valid: the model alone.
fn engram_tag(a: &Args) -> u64 {
    rustico_kv::disk::tag_of(&["engram", &model_files(a)])
}

fn engram_stats_file(a: &Args) -> Option<PathBuf> {
    a.engram_stats.clone().or_else(|| {
        a.kv_disk_cache
            .as_ref()
            .map(|d| d.join(format!("engram-{:016x}.stats", engram_tag(a))))
    })
}

/// What makes a cached block valid: the model files, the KV types and the block size when
/// `with_block` (cache blocks; a slot file does not depend on it).
fn disk_tag(a: &Args, with_block: bool) -> u64 {
    rustico_kv::disk::tag_of(&[
        &model_files(a),
        &a.gpu.cache_type_k,
        &a.gpu.cache_type_v,
        &if with_block {
            a.prefix_block.to_string()
        } else {
            String::new()
        },
        if a.cpu { "cpu" } else { "gpu" },
    ])
}

/// How much free device memory may fall short of what the group had when empty before a load
/// is refused (a leak, or something else took the memory).
const VRAM_REFUSE: f64 = 0.90;
/// … and before it is only reported.
const VRAM_WARN: f64 = 0.98;

/// `rustico serve --config models.yaml`: one supervisor thread per model (the loop of
/// [`run`], with the group's token taken before each load), and the registry's HTTP server on
/// this thread.
fn run_config(path: &std::path::Path, cli: &Args, cli_matches: &clap::ArgMatches) -> Result<()> {
    use crate::config_yaml::{Config, Problem};
    use rustico_server::manager::{Entry, Registry, RouteDefaults, SwapGroup};
    use std::sync::Arc;

    let cfg = Config::load(path)?;
    let problems = cfg.validate(true);
    for p in &problems {
        eprintln!("{p}");
    }
    if problems.iter().any(Problem::is_error) {
        bail!(
            "{}: the configuration has errors (see `rustico config check`)",
            path.display()
        );
    }
    if !cfg.upstreams.is_empty() {
        eprintln!("warning: `upstreams` are not served yet (use --router with a single model)");
    }
    for (n, r) in &cfg.routes {
        if r.defaults.tool_parser.is_some() {
            eprintln!("warning: route {n}: `tool_parser` is not applied per route yet");
        }
    }
    let typed = |f: &str| {
        cli_matches
            .value_source(f)
            .is_some_and(|s| s == clap::parser::ValueSource::CommandLine)
    };
    let host = if typed("host") {
        cli.host.clone()
    } else {
        cfg.server.host.clone().unwrap_or_else(|| cli.host.clone())
    };
    let port = if typed("port") {
        cli.port
    } else {
        cfg.server.port.unwrap_or(cli.port)
    };
    let api_key = cli.api_key.clone().or_else(|| cfg.server.api_key.clone());
    let cors_text = if typed("cors_origin") {
        cli.cors_origin.clone()
    } else {
        cfg.server
            .cors_origin
            .clone()
            .or_else(|| cli.cors_origin.clone())
    };
    let cors: Vec<String> = cors_text
        .iter()
        .flat_map(|s| s.split(','))
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .collect();
    let addr: SocketAddr = format!("{host}:{port}")
        .parse()
        .with_context(|| format!("bad address {host}:{port}"))?;
    let drain = Duration::from_secs_f64(cfg.server.drain_timeout_s.unwrap_or(30.0).max(0.0));

    // Models, in the file's (alphabetical) order, with their own arguments.
    let ids: Vec<&String> = cfg.models.keys().collect();
    let mut groups: std::collections::HashMap<String, Arc<SwapGroup>> =
        std::collections::HashMap::new();
    let mut parsed = Vec::new();
    for (idx, id) in ids.iter().enumerate() {
        let m = &cfg.models[*id];
        let (mut args, matches) =
            parse_args(&m.argv(id, &cfg)).with_context(|| format!("model {id}"))?;
        args.config = None;
        let done = apply_profile(&mut args, &matches)?;
        apply_hardware(&mut args, &matches, &done)?;
        let group = match (&m.group, cfg.group_of(m)) {
            (Some(name), Some(g)) if g.swap => Some(
                groups
                    .entry(name.clone())
                    .or_insert_with(|| SwapGroup::new(name, drain))
                    .clone(),
            ),
            _ => None,
        };
        let idle = match args.idle_unload {
            Some(s) if s > 0.0 => Some(Duration::from_secs_f64(s)),
            _ => None,
        };
        let entry = Entry::new(
            idx,
            id,
            m.aliases.clone(),
            group,
            m.pinned,
            idle,
            args.max_queue,
        );
        parsed.push((args, matches, entry));
    }
    if let Some((a, _, _)) = parsed.first() {
        if a.log_lines > 0 {
            rustico_server::logs::install(a.log_lines)?;
        }
        let threads = match a.threads {
            Some(n) => n,
            None => std::thread::available_parallelism()?.get(),
        };
        rustico_cpu::reference::set_threads(threads);
    }
    let entries: Vec<Arc<Entry>> = parsed.iter().map(|p| p.2.clone()).collect();
    let routes: Vec<(String, usize, RouteDefaults)> = cfg
        .routes
        .iter()
        .filter_map(|(n, r)| {
            let idx = ids.iter().position(|i| **i == r.target)?;
            let d = &r.defaults;
            Some((
                n.clone(),
                idx,
                RouteDefaults {
                    temperature: d.temperature,
                    top_p: d.top_p,
                    enable_thinking: d.enable_thinking,
                    system_prompt: d.system_prompt.clone(),
                },
            ))
        })
        .collect();
    let registry = Registry::new(entries, routes, api_key, cors);
    // Hot reload of `models.yaml`: the routes are replaced; whatever else changed needs a restart.
    let snapshot: std::collections::BTreeMap<String, Vec<String>> = ids
        .iter()
        .map(|id| ((*id).clone(), cfg.models[*id].argv(id, &cfg)))
        .collect();
    let route_of = |cfg: &Config, ids: &[String]| -> Vec<(String, usize, RouteDefaults)> {
        cfg.routes
            .iter()
            .filter_map(|(n, r)| {
                let idx = ids.iter().position(|i| *i == r.target)?;
                let d = &r.defaults;
                Some((
                    n.clone(),
                    idx,
                    RouteDefaults {
                        temperature: d.temperature,
                        top_p: d.top_p,
                        enable_thinking: d.enable_thinking,
                        system_prompt: d.system_prompt.clone(),
                    },
                ))
            })
            .collect()
    };
    let ids_owned: Vec<String> = ids.iter().map(|s| (*s).clone()).collect();
    let cfg_path = path.to_path_buf();
    type Dev = (bool, Option<usize>, Option<usize>);
    let group_devices: Vec<(String, Dev)> = {
        let mut v: Vec<(String, Dev)> = Vec::new();
        for (a, _, e) in &parsed {
            if let Some(g) = &e.group
                && !v.iter().any(|x| x.0 == g.name)
            {
                v.push((g.name.clone(), (a.cpu, a.vulkan, a.sycl)));
            }
        }
        v
    };
    registry.set_hooks(rustico_server::manager::Hooks {
        reload: Box::new(move || {
            let new = Config::load(&cfg_path).map_err(|e| format!("{e:#}"))?;
            let problems = new.validate(false);
            if let Some(p) = problems.iter().find(|p| p.is_error()) {
                return Err(format!(
                    "the configuration has errors, nothing changed: {p}"
                ));
            }
            let mut notes = Vec::new();
            for id in new.models.keys() {
                match snapshot.get(id) {
                    None => notes.push(format!("model {id} was added")),
                    Some(old) if *old != new.models[id].argv(id, &new) => {
                        notes.push(format!("model {id}: its options changed"));
                    }
                    _ => {}
                }
            }
            for id in snapshot.keys() {
                if !new.models.contains_key(id) {
                    notes.push(format!("model {id} was removed"));
                }
            }
            Ok(rustico_server::manager::Reload {
                routes: route_of(&new, &ids_owned),
                notes,
            })
        }),
        memory: Box::new(move || {
            group_devices
                .iter()
                .filter_map(|(g, (cpu, vk, sy))| {
                    let (total, free) = crate::gpu::device_memory(*cpu, *vk, *sy)?;
                    Some((g.clone(), total, free))
                })
                .collect()
        }),
    });

    let baselines: std::collections::HashMap<String, Arc<std::sync::atomic::AtomicU64>> = groups
        .keys()
        .map(|k| (k.clone(), Arc::new(std::sync::atomic::AtomicU64::new(0))))
        .collect();
    let mut workers = Vec::new();
    for (args, matches, entry) in parsed {
        let base = entry
            .group
            .as_ref()
            .and_then(|g| baselines.get(&g.name).cloned());
        if entry.pinned {
            entry.control.request_load();
        }
        workers.push(std::thread::spawn(move || {
            supervise(args, matches, entry, base)
        }));
    }
    eprintln!(
        "serving {} model(s) ({} name(s)) on http://{addr} (Ctrl-C to stop)",
        registry.entries.len(),
        rustico_server::manager::describe(&registry).len()
    );
    let r = rustico_server::manager::serve(registry, addr);
    for w in workers {
        let _ = w.join();
    }
    r.context("HTTP server")
}

/// The loop of one model of `--config`: waits to be asked, takes its group's token (so the
/// group's other model has left the device), loads, serves until unloaded, releases the token.
fn supervise(
    a: Args,
    matches: clap::ArgMatches,
    entry: std::sync::Arc<rustico_server::manager::Entry>,
    baseline: Option<std::sync::Arc<std::sync::atomic::AtomicU64>>,
) {
    use rustico_server::lifecycle::{ModelState, Next};
    use std::sync::atomic::Ordering;
    let sup = Supervisor {
        client: entry.client.clone(),
        ctl: entry.control.clone(),
        server: std::sync::Mutex::new(None),
        entry: Some(entry.clone()),
    };
    loop {
        if sup.ctl.wait_next() == Next::Quit {
            break;
        }
        // Loading from here on: requests for the model wait, also while the group is freed.
        sup.ctl.set_state(ModelState::Loading);
        if let Some(g) = &entry.group
            && !g.acquire(entry.idx)
        {
            break;
        }
        let t_load = Instant::now();
        let refused = baseline.as_ref().and_then(|b| {
            let free = device_memory(&a).map(|m| m.1).filter(|f| *f > 0)?;
            let want = b.load(Ordering::Relaxed);
            if want == 0 {
                b.store(free, Ordering::Relaxed);
                return None;
            }
            let ratio = free as f64 / want as f64;
            if ratio < VRAM_WARN {
                eprintln!(
                    "{}: {} MiB of device memory free before the load, {} MiB when the group was empty",
                    entry.id,
                    free >> 20,
                    want >> 20
                );
            }
            (ratio < VRAM_REFUSE).then(|| {
                format!(
                    "only {} MiB of device memory is free, {} MiB when the group was empty: the previous model did not give it back",
                    free >> 20,
                    want >> 20
                )
            })
        });
        let result = match refused {
            Some(why) => Err(anyhow::anyhow!(why)),
            None => session(&a, &matches, &sup, t_load),
        };
        entry.unpublish();
        match result {
            Ok(files) => {
                drop_file_cache(&files);
                if !sup.ctl.quitting() {
                    eprintln!("{}: unloaded; RAM and device memory released", entry.id);
                    sup.ctl.set_state(ModelState::Unloaded);
                }
            }
            Err(e) => {
                eprintln!("{}: loading failed: {e:#}", entry.id);
                sup.ctl.load_failed(format!("{e:#}"));
            }
        }
        if let Some(g) = &entry.group {
            g.release(entry.idx);
        }
        if sup.ctl.quitting() {
            break;
        }
    }
}

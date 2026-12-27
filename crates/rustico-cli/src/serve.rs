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
    /// First (or only) .gguf file of the model.
    #[arg(long)]
    model: PathBuf,
    /// Extra split files with non-standard names (also `RUSTICO_SPLIT`, comma separated).
    #[arg(
        long = "split",
        value_name = "FILE",
        env = "RUSTICO_SPLIT",
        value_delimiter = ','
    )]
    splits: Vec<PathBuf>,
    #[command(flatten)]
    chat_opts: crate::chatopts::ChatArgs,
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
    /// The DFlash 2 drafter (GGUF from `rustico convert-dflash`), for `--spec dflash2`.
    #[arg(long)]
    drafter: Option<PathBuf>,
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
}

pub fn run(mut args: Args, matches: &clap::ArgMatches) -> Result<()> {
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
    if crate::minicpm::is_minicpm(&a.model) {
        return session_minicpm(a, sup, t_load);
    }
    #[cfg(any(feature = "cuda", feature = "sycl", feature = "vulkan"))]
    if crate::nemochonk::is_nemochonk(&a.model) {
        return session_nemochonk(a, sup, t_load);
    }
    let (m, cfg) = crate::load::open(&a.model, &a.splits)?;
    let files: Vec<PathBuf> = m.files().iter().map(|f| f.path.clone()).collect();
    if a.cpu && crate::cpu::reference() {
        let mut model = Model::load(CpuBackend::new(), &m, &cfg)?;
        if a.spec.iter().any(|s| s == "mtp") {
            model.load_mtp(&m)?;
        }
        serve(
            a,
            &m,
            &model,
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
            &model,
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
            serve(a, &m, &model, t_load, ram_left, Placement::default(), sup)?;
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
            serve(a, &m, &model, t_load, ram_left, Placement::default(), sup)?;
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
        let (model, plan) = crate::gpu::load_with_mtp(&a.gpu, &m, &cfg, mtp, &rows)?;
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
            &model,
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

/// [`session`] for NemoChonk, which runs its own forward on a CUDA, SYCL or Vulkan device: no
/// speculation, vision or Qwen4 options.
fn session_minicpm(a: &Args, sup: &Supervisor, t_load: Instant) -> Result<Vec<PathBuf>> {
    let m = if a.splits.is_empty() {
        rustico_gguf::GgufModel::open(&a.model)
    } else {
        let mut all = vec![a.model.clone()];
        all.extend_from_slice(&a.splits);
        rustico_gguf::GgufModel::open_files(&all)
    }
    .with_context(|| format!("opening {}", a.model.display()))?;
    let files: Vec<PathBuf> = m.files().iter().map(|f| f.path.clone()).collect();
    let addr: SocketAddr = format!("{}:{}", a.host, a.port)
        .parse()
        .with_context(|| format!("bad address {}:{}", a.host, a.port))?;
    let n_slots = a.gpu.parallel.max(1);
    let runner = crate::minicpm::Runner::load(&m, a.gpu.slot_ctx(), a.threads)?;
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
    sched.attach(&sup.client);
    let first = sup
        .server
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_none();
    if first {
        let name = a.alias.clone().unwrap_or_else(|| {
            a.model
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
        let handle = std::thread::spawn(move || rustico_server::serve(state, addr));
        *sup.server.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
    }
    eprintln!(
        "loaded in {:.1} s on cpu; {n_slots} slot(s) of {n_ctx} positions; listening on \
         http://{addr} (Ctrl-C to stop)",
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
        (a.drafter.is_some(), "--drafter"),
        (a.mmproj.is_some(), "--mmproj"),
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
    let m = if a.splits.is_empty() {
        rustico_gguf::GgufModel::open(&a.model)
    } else {
        let mut all = vec![a.model.clone()];
        all.extend_from_slice(&a.splits);
        rustico_gguf::GgufModel::open_files(&all)
    }
    .with_context(|| format!("opening {}", a.model.display()))?;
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
    let runner = crate::nemochonk::load(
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
            usage: Some(crate::nemochonk::usage_path(&a.model)),
            adapt: crate::nemochonk::adapts(a.gpu.expert_cache.as_deref())?,
            cache_k: crate::inspect::cache_type(&a.gpu.cache_type_k)?,
            cache_v: crate::inspect::cache_type(&a.gpu.cache_type_v)?,
        },
        dev,
    )?;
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
        sched.enable_speculative(rustico_engine::SpecConfig {
            max_draft,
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
    let first = sup
        .server
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_none();
    if first {
        let name = a.alias.clone().unwrap_or_else(|| {
            a.model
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
        let state = match &a.ui_dir {
            Some(d) => state.with_ui_dir(d.clone()),
            None => state,
        };
        let handle = std::thread::spawn(move || rustico_server::serve(state, addr));
        *sup.server.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
    }
    eprintln!(
        "loaded in {:.1} s on {device}; {n_slots} slot(s) of {n_ctx} positions; listening on \
         http://{addr} (Ctrl-C to stop)",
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
    model: &Model<'_, B>,
    t_load: Instant,
    ram_left: Option<u64>,
    placed: Placement,
    sup: &Supervisor,
) -> Result<()>
where
    B::Error: std::error::Error + Send + Sync + 'static,
{
    let addr: SocketAddr = format!("{}:{}", a.host, a.port)
        .parse()
        .with_context(|| format!("bad address {}:{}", a.host, a.port))?;
    if a.batch == 0 {
        bail!("--batch must be at least 1");
    }
    let mut idle = a.idle_batch.unwrap_or(placed.idle);
    let tok = Tokenizer::from_gguf(m.header())?;
    let chat = a.chat_opts.template(m.header(), &tok)?;
    let chat_defaults = a.chat_opts.defaults()?;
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
    if first {
        let name = a.alias.clone().unwrap_or_else(|| {
            a.model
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
                api_key: a.api_key.clone(),
                slot_save_path: a.slot_save_path.clone(),
            },
        );
        let state = state
            .with_model_control(sup.ctl.clone())
            .with_chat_defaults(chat_defaults)
            .with_capture(a.capture_requests)
            .with_device(model.backend().name());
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
        let state = match &a.router {
            Some(p) => {
                let text = std::fs::read_to_string(p)
                    .with_context(|| format!("reading {}", p.display()))?;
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
        let handle = std::thread::spawn(move || rustico_server::serve(state, addr));
        *sup.server.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
    }
    eprintln!(
        "loaded in {:.1} s on {}; {} slot(s) of {} positions; listening on http://{addr} \
         (Ctrl-C to stop)",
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
    std::iter::once(&a.model)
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

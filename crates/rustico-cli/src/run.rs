//! `rustico run`: one-shot generation on the production graph: on the GPU with the hybrid MoE
//! (placement from `rustico_moe::plan` under `--vram-budget`), or on the CPU reference backend
//! (`--cpu`).

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rustico_backend::Backend;
use rustico_cpu::CpuBackend;
use rustico_engine::scheduler::{Event, Finish, Forward, Request, Scheduler, SchedulerConfig};
use rustico_engine::{ModelRunner, Sampler, SamplerParams, sampler::SEED_RANDOM};
use rustico_model::qwen4exp::Model;
use rustico_tokenizer::Tokenizer;

use crate::gpu::GpuArgs;

/// Where the `--draft-model` runs.
#[derive(clap::ValueEnum, Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum DraftDevice {
    #[default]
    Auto,
    Gpu,
    Cpu,
}

#[derive(clap::Args)]
pub struct Args {
    /// First (or only) .gguf file of the model.
    #[arg(long)]
    model: PathBuf,
    /// Extra split files with non-standard names.
    #[arg(long = "split", value_name = "FILE")]
    splits: Vec<PathBuf>,
    /// External Per-Layer Embedding (Engram) GGUF file for DeepSeek-V4.1 (also `RUSTICO_PLE`).
    #[arg(long, env = "RUSTICO_PLE", value_name = "FILE")]
    ple: Option<PathBuf>,
    /// Prompt; repeat it to run several prompts at the same time (`--parallel` slots).
    #[arg(short, long, required = true)]
    prompt: Vec<String>,
    /// Tokens to generate at most.
    #[arg(short = 'n', long, default_value_t = 64)]
    n_predict: usize,
    /// Wrap the prompt as a user message with the model's chat template.
    #[arg(long)]
    chat: bool,
    #[command(flatten)]
    chat_opts: crate::chatopts::ChatArgs,
    /// Temperature; 0 = greedy.
    #[arg(long, default_value_t = 0.8)]
    temp: f32,
    /// 0 = off.
    #[arg(long, default_value_t = 40)]
    top_k: i32,
    /// 1 = off.
    #[arg(long, default_value_t = 0.95)]
    top_p: f32,
    /// 0 = off.
    #[arg(long, default_value_t = 0.05)]
    min_p: f32,
    /// Random seed (default: from the clock).
    #[arg(long, default_value_t = SEED_RANDOM)]
    seed: u32,
    /// Threads of `--cpu` (default: one per physical core).
    #[arg(short, long)]
    threads: Option<usize>,
    /// Print the generated token ids at the end.
    #[arg(long)]
    ids: bool,
    /// Run on the CPU alone, without a GPU.
    #[arg(long)]
    cpu: bool,
    /// Run on the Vulkan device with this index (see `rustico hw`); needs the `vulkan` feature.
    #[arg(long, value_name = "INDEX")]
    vulkan: Option<usize>,
    /// Run on the SYCL device with this index (`rustico hw`); needs the `sycl` feature (M13: the whole
    /// model on the device).
    #[arg(long, value_name = "INDEX")]
    sycl: Option<usize>,
    /// Hardware profile: starting values for `--ram-budget`, `--ctx`, `--cache-type-k/v` and
    /// `--kv-offload` (see `rustico profiles`); off unless given. Flags you pass always win.
    #[arg(long, value_enum)]
    hardware: Option<crate::hardware::Hardware>,
    /// Speculative decoding for greedy runs (`--temp 0`): `dflash2` drafts with the DFlash 2
    /// block drafter of `--drafter` (CPU reference), `ngram` from the prompt's own text. Empty:
    /// off.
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
    /// the target's vocabulary, e.g. MiniCPM4-0.5B drafting for MiniCPM4.1-8B).
    #[arg(long, value_name = "FILE")]
    draft_model: Option<PathBuf>,
    /// Where `--draft-model` runs: `auto` (same GPU as target, else CPU), `gpu` or `cpu`.
    #[arg(long, value_enum, default_value = "auto", requires = "draft_model")]
    draft_device: DraftDevice,
    /// Most tokens drafted per verification pass. With `mtp`, long drafts are only used where the
    /// answer copies the text of the request: 48 suits editing and rewriting.
    #[arg(long, default_value_t = 7)]
    draft_max: usize,
    /// Draft even when the measured costs say plain decoding is faster.
    #[arg(long)]
    spec_force: bool,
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
    #[command(flatten)]
    gpu: GpuArgs,
}

/// Prompt tokens per forward pass.
const PROMPT_BATCH: usize = 32;
/// Prompt chunk on Vulkan: the tiled GEMM needs wide batches to pay off.
const PROMPT_BATCH_VULKAN: usize = 128;

pub fn run(mut args: Args, matches: &clap::ArgMatches) -> Result<()> {
    if let Some(hw) = args.hardware {
        let dir = crate::profile::cache_dir();
        let t = crate::hardware::Target {
            cpu: args.cpu,
            vulkan: args.vulkan,
            sycl: args.sycl,
        };
        for c in crate::hardware::changes_for(hw, t, matches, &[], &dir) {
            // only the flags `run` has: the caches of the server do not apply here
            if args.gpu.set_flag(c.flag, &c.value)? {
                eprintln!("  --{} {}", c.flag, c.value);
            }
        }
    }
    let a = &args;
    let threads = match a.threads {
        Some(n) => n,
        None => std::thread::available_parallelism()?.get(),
    };
    rustico_cpu::reference::set_threads(threads);

    let t_load = Instant::now();
    if !crate::universal::wants_gpu(a.cpu, a.vulkan, a.sycl) {
        if crate::minicpm::is_minicpm(&a.model) {
            return run_minicpm(a, t_load);
        }
        if crate::moe_arch::is_general_moe(&a.model) {
            return run_general_moe(a, t_load);
        }
    }
    if crate::universal::detect_arch(&a.model).is_some() {
        return run_universal(a, t_load);
    }
    if crate::deepseek41::is_deepseek41(&a.model) {
        return run_deepseek41(a, t_load);
    }
    #[cfg(any(feature = "cuda", feature = "sycl", feature = "vulkan"))]
    if crate::nemochonk::is_nemochonk(&a.model) {
        let nemo_threads = a
            .threads
            .unwrap_or_else(|| rustico_cpu::threads::physical_cores().len().max(1));
        return run_nemochonk(a, t_load, nemo_threads);
    }
    let (m, cfg) = crate::load::open(&a.model, &a.splits)?;
    if a.cpu && crate::cpu::reference() {
        let mut model = Model::load(CpuBackend::new(), &m, &cfg)?;
        return generate(a, &m, &mut model, t_load);
    }
    if a.cpu {
        let mut model = Model::load(crate::cpu::backend(&a.gpu, a.threads)?, &m, &cfg)?;
        return generate(a, &m, &mut model, t_load);
    }
    if let Some(idx) = a.vulkan {
        #[cfg(feature = "vulkan")]
        {
            let need = crate::gpu::device_need(&a.gpu, &m, &cfg, false)?;
            crate::gpu::check_device(
                &a.gpu,
                &need,
                crate::gpu::device_memory(false, Some(idx), None),
            )?;
            let mut model = Model::load(
                rustico_vulkan::VulkanBackend::new(idx)?
                    .with_engram_cache(rustico_moe::parse_size(&a.gpu.engram_cache)? as usize),
                &m,
                &cfg,
            )?;
            return generate(a, &m, &mut model, t_load);
        }
        #[cfg(not(feature = "vulkan"))]
        bail!("built without the `vulkan` feature (device {idx})");
    }
    if let Some(idx) = a.sycl {
        #[cfg(feature = "sycl")]
        {
            let need = crate::gpu::device_need(&a.gpu, &m, &cfg, false)?;
            crate::gpu::check_device(
                &a.gpu,
                &need,
                crate::gpu::device_memory(false, None, Some(idx)),
            )?;
            let mut model = Model::load(
                rustico_sycl::SyclBackend::new(idx)?
                    .with_engram_cache(rustico_moe::parse_size(&a.gpu.engram_cache)? as usize),
                &m,
                &cfg,
            )?;
            return generate(a, &m, &mut model, t_load);
        }
        #[cfg(not(feature = "sycl"))]
        bail!("built without the `sycl` feature (device {idx})");
    }
    #[cfg(feature = "cuda")]
    {
        let (mut model, _plan) = crate::gpu::load(&a.gpu, &m, &cfg, PROMPT_BATCH)?;
        let r = generate(a, &m, &mut model, t_load);
        crate::gpu::finish(&a.gpu, &model, &m)?;
        r
    }
    #[cfg(not(feature = "cuda"))]
    bail!("built without CUDA: use --cpu")
}

/// What every backend needs of the prompts.
struct Prompts {
    tok: Tokenizer,
    texts: Vec<String>,
    inputs: Vec<Vec<u32>>,
    sparams: SamplerParams,
}

fn prepare(a: &Args, m: &rustico_gguf::GgufModel) -> Result<Prompts> {
    let tok = Tokenizer::from_gguf(m.header())?;
    let ct = if a.chat {
        Some(
            a.chat_opts
                .template(m.header(), &tok)?
                .context("model has no chat template")?,
        )
    } else {
        None
    };
    let mut texts = Vec::with_capacity(a.prompt.len());
    let mut inputs = Vec::with_capacity(a.prompt.len());
    for p in &a.prompt {
        let text = match &ct {
            Some(ct) => {
                let vars = a
                    .chat_opts
                    .render_vars(serde_json::json!([{"role": "user", "content": p}]))?;
                ct.render(&vars)?
            }
            None => p.clone(),
        };
        let mut input = tok.encode(&text, true, a.chat);
        if let [x, y, ..] = input[..]
            && x == y
            && tok.bos == Some(x)
        {
            input.remove(0);
        }
        if input.is_empty() {
            bail!("empty prompt");
        }
        texts.push(text);
        inputs.push(input);
    }
    let sparams = SamplerParams {
        temperature: a.temp,
        top_k: a.top_k,
        top_p: a.top_p,
        min_p: a.min_p,
        seed: if a.seed == SEED_RANDOM {
            Sampler::new(SamplerParams::default()).seed()
        } else {
            a.seed
        },
        ..SamplerParams::default()
    };
    Ok(Prompts {
        tok,
        texts,
        inputs,
        sparams,
    })
}

fn generate<B: Backend>(
    a: &Args,
    m: &rustico_gguf::GgufModel,
    model: &mut Model<'_, B>,
    t_load: Instant,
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
    let Prompts {
        tok,
        texts,
        inputs,
        sparams,
    } = prepare(a, m)?;
    let n_slots = a.gpu.parallel.max(1);
    let chunk = if a.vulkan.is_some() {
        PROMPT_BATCH_VULKAN
    } else {
        PROMPT_BATCH
    };
    let cfg = SchedulerConfig {
        n_slots,
        n_ctx: a.gpu.slot_ctx(),
        prefill_chunk: chunk,
        idle_chunk: 0,
        prompt_checkpoints: false,
        max_queue: 0,
    };
    for s in &a.spec {
        if !matches!(s.as_str(), "dflash2" | "ngram") {
            bail!("unknown --spec method {s:?} (dflash2, ngram)");
        }
    }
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
    let mut runner = ModelRunner::new(model, chunk)?;
    if let Some(d) = &dflash {
        runner = runner.with_drafter(d.as_ref())?;
    }
    let mut sched = Scheduler::new(runner, cfg)?;
    if !a.spec.is_empty() {
        let max_draft = match &dflash {
            Some(d) => a.draft_max.min(d.block() - 1),
            None => a.draft_max,
        };
        sched.enable_speculative(rustico_engine::SpecConfig {
            max_draft,
            force: a.spec_force,
            block,
            ..Default::default()
        })?;
    }
    let stop_tokens: Vec<u32> = (0..model.dims.n_vocab as u32)
        .filter(|&t| tok.is_eog(t))
        .collect();
    eprintln!(
        "loaded in {:.1} s on {}; {} prompt(s), {} prompt tokens; {n_slots} slot(s) of {} \
         positions; seed {}",
        t_load.elapsed().as_secs_f64(),
        model.backend().name(),
        inputs.len(),
        inputs.iter().map(Vec::len).sum::<usize>(),
        cfg.n_ctx,
        sparams.seed
    );

    drive(a, sched, &tok, &stop_tokens, &texts, &inputs, sparams)
}

/// Submits the prompts and prints what comes back.
fn drive<F: Forward>(
    a: &Args,
    mut sched: Scheduler<F>,
    tok: &Tokenizer,
    stop_tokens: &[u32],
    texts: &[String],
    inputs: &[Vec<u32>],
    sparams: SamplerParams,
) -> Result<()>
where
    F::Error: std::error::Error + Send + Sync + 'static,
{
    // thinking and call markers are control tokens: hidden, the parts would run together
    let markers: Vec<u32> = ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"]
        .iter()
        .filter_map(|t| tok.token_id(t))
        .collect();
    let client = sched.client();
    let handles = inputs
        .iter()
        .map(|input| {
            client.submit(Request {
                stop_tokens: stop_tokens.to_vec(),
                ..Request::new(input.clone(), a.n_predict, sparams)
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let single = handles.len() == 1;

    let mut out = std::io::stdout().lock();
    if single {
        write!(out, "{}", texts[0])?;
        out.flush()?;
    }
    let mut streams: Vec<Utf8Stream> = (0..handles.len()).map(|_| Utf8Stream::default()).collect();
    let mut generated: Vec<Vec<u32>> = vec![Vec::new(); handles.len()];
    let mut finished: Vec<Option<Finish>> = vec![None; handles.len()];
    let t0 = Instant::now();
    while !sched.idle() {
        sched.step();
        for (k, h) in handles.iter().enumerate() {
            for ev in h.events.try_iter() {
                match ev {
                    Event::Started { .. } | Event::Logprobs { .. } => {}
                    Event::Token(t) => {
                        generated[k].push(t);
                        if !tok.is_eog(t) {
                            let s = streams[k].push(&tok.token_bytes(t, markers.contains(&t)));
                            if single && !s.is_empty() {
                                write!(out, "{s}")?;
                                out.flush()?;
                            }
                        }
                    }
                    Event::Done(f) => finished[k] = Some(f),
                    Event::Error(e) => bail!("request {k}: {e}"),
                }
            }
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    for (k, f) in finished.iter().enumerate() {
        let f = f.context("request did not finish")?;
        let rest = streams[k].finish();
        if single {
            writeln!(out, "{rest}")?;
        } else {
            writeln!(out, "=== [{k}] {}{}{rest}\n", texts[k], streams[k].text)?;
        }
        if a.ids {
            let s: Vec<String> = generated[k].iter().map(u32::to_string).collect();
            eprintln!("[{k}] ids: {}", s.join(" "));
        }
        let pp = f.prefill.as_secs_f64();
        let tg = f.decode.as_secs_f64();
        eprintln!(
            "[{k}] prompt: {} tokens in {pp:.1} s ({:.2} tok/s, queued {:.1} s); generation: {} \
             tokens, {:.2} tok/s after the first; stop: {:?}",
            f.prompt_tokens,
            f.prompt_tokens as f64 / pp,
            f.queued.as_secs_f64(),
            f.generated,
            f.generated.saturating_sub(1) as f64 / tg,
            f.reason,
        );
    }
    crate::drafter::report(&sched.stats());
    if !single {
        let n: usize = generated.iter().map(Vec::len).sum();
        eprintln!(
            "all: {n} tokens generated in {wall:.1} s ({:.2} tok/s overall)",
            n as f64 / wall
        );
    }
    Ok(())
}

/// `run` for NemoChonk, which has its own forward on a CUDA, SYCL or Vulkan device.
fn run_minicpm(a: &Args, t_load: Instant) -> Result<()> {
    let m = if a.splits.is_empty() {
        rustico_gguf::GgufModel::open(&a.model)
    } else {
        let mut all = vec![a.model.clone()];
        all.extend_from_slice(&a.splits);
        rustico_gguf::GgufModel::open_files(&all)
    }
    .with_context(|| format!("opening {}", a.model.display()))?;
    let Prompts {
        tok,
        texts,
        inputs,
        sparams,
    } = prepare(a, &m)?;
    let n_slots = a.gpu.parallel.max(1);
    let mut runner = crate::minicpm::Runner::load(&m, a.gpu.slot_ctx(), a.threads)?;
    let (nl, ne) = (runner.net.config().n_layer, runner.net.config().n_embd);
    if let Some(cv) = a.steering.load(nl, ne)? {
        runner.net.set_control_vector(cv);
    }
    let n_ctx = runner.net.ctx();
    let cfg = SchedulerConfig {
        n_slots,
        n_ctx,
        prefill_chunk: crate::minicpm::MAX_CHUNK,
        idle_chunk: 0,
        prompt_checkpoints: false,
        max_queue: 0,
    };
    let stop_tokens: Vec<u32> = (0..tok.n_vocab() as u32)
        .filter(|&t| tok.is_eog(t))
        .collect();
    eprintln!(
        "loaded in {:.1} s on cpu; {} prompt(s), {} prompt tokens; {n_slots} slot(s) of {n_ctx} \
         positions; seed {}",
        t_load.elapsed().as_secs_f64(),
        inputs.len(),
        inputs.iter().map(Vec::len).sum::<usize>(),
        sparams.seed
    );
    drive_with_optional_draft(a, runner, cfg, &tok, &stop_tokens, &texts, &inputs, sparams)
}

fn run_general_moe(a: &Args, t_load: Instant) -> Result<()> {
    let m = if a.splits.is_empty() {
        rustico_gguf::GgufModel::open(&a.model)
    } else {
        let mut all = vec![a.model.clone()];
        all.extend_from_slice(&a.splits);
        rustico_gguf::GgufModel::open_files(&all)
    }
    .with_context(|| format!("opening {}", a.model.display()))?;
    let Prompts {
        tok,
        texts,
        inputs,
        sparams,
    } = prepare(a, &m)?;
    let n_slots = a.gpu.parallel.max(1);
    let mut runner = crate::moe_arch::Runner::load(&m, a.gpu.slot_ctx(), a.threads)?;
    let (nl, ne) = (runner.net.config().n_layer, runner.net.config().n_embd);
    if let Some(cv) = a.steering.load(nl, ne)? {
        runner.net.set_control_vector(cv);
    }
    let n_ctx = runner.net.ctx();
    let cfg = SchedulerConfig {
        n_slots,
        n_ctx,
        prefill_chunk: crate::moe_arch::MAX_CHUNK,
        idle_chunk: 0,
        prompt_checkpoints: false,
        max_queue: 0,
    };
    let stop_tokens: Vec<u32> = (0..tok.n_vocab() as u32)
        .filter(|&t| tok.is_eog(t))
        .collect();
    eprintln!(
        "loaded in {:.1} s on cpu; {} prompt(s), {} prompt tokens; {n_slots} slot(s) of {n_ctx} \
         positions; seed {}",
        t_load.elapsed().as_secs_f64(),
        inputs.len(),
        inputs.iter().map(Vec::len).sum::<usize>(),
        sparams.seed
    );
    drive_with_optional_draft(a, runner, cfg, &tok, &stop_tokens, &texts, &inputs, sparams)
}

fn run_universal(a: &Args, t_load: Instant) -> Result<()> {
    let m = if a.splits.is_empty() {
        rustico_gguf::GgufModel::open(&a.model)
    } else {
        let mut all = vec![a.model.clone()];
        all.extend_from_slice(&a.splits);
        rustico_gguf::GgufModel::open_files(&all)
    }
    .with_context(|| format!("opening {}", a.model.display()))?;
    if a.cpu {
        return run_universal_on(a, &m, CpuBackend::new(), t_load);
    }
    if let Some(idx) = a.vulkan {
        #[cfg(feature = "vulkan")]
        return run_universal_on(a, &m, rustico_vulkan::VulkanBackend::new(idx)?, t_load);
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
                return run_sycl_inkling2(a, &m, idx, t_load);
            }
            return run_universal_on(a, &m, rustico_sycl::SyclBackend::new(idx)?, t_load);
        }
        #[cfg(not(feature = "sycl"))]
        bail!("built without the `sycl` feature (device {idx})");
    }
    #[cfg(feature = "cuda")]
    {
        run_universal_on(
            a,
            &m,
            rustico_cuda::CudaBackend::new(0, a.gpu.vram_bytes()? as usize)?,
            t_load,
        )
    }
    #[cfg(not(feature = "cuda"))]
    run_universal_on(a, &m, CpuBackend::new(), t_load)
}

fn run_universal_on<B: Backend>(
    a: &Args,
    m: &rustico_gguf::GgufModel,
    backend: B,
    t_load: Instant,
) -> Result<()> {
    let Prompts {
        tok,
        texts,
        inputs,
        sparams,
    } = prepare(a, m)?;
    let n_slots = a.gpu.parallel.max(1);
    let mut runner = crate::universal::UniversalRunner::load(backend, m, a.gpu.slot_ctx())?;
    let (nl, ne) = runner.layer_dims();
    if let Some(cv) = a.steering.load(nl, ne)? {
        runner.set_control_vector(cv);
    }
    let n_ctx = runner.n_ctx;
    let dev = runner.device_name.clone();
    let cfg = SchedulerConfig {
        n_slots,
        n_ctx,
        prefill_chunk: crate::universal::MAX_CHUNK,
        idle_chunk: 0,
        prompt_checkpoints: false,
        max_queue: 0,
    };
    let stop_tokens: Vec<u32> = (0..tok.n_vocab() as u32)
        .filter(|&t| tok.is_eog(t))
        .collect();
    eprintln!(
        "loaded in {:.1} s on {dev}; {} prompt(s), {} prompt tokens; {n_slots} slot(s) of {n_ctx} \
         positions; seed {}",
        t_load.elapsed().as_secs_f64(),
        inputs.len(),
        inputs.iter().map(Vec::len).sum::<usize>(),
        sparams.seed
    );
    drive_with_optional_draft(a, runner, cfg, &tok, &stop_tokens, &texts, &inputs, sparams)
}

#[allow(clippy::too_many_arguments)]
fn drive_with_optional_draft<T: Forward>(
    a: &Args,
    runner: T,
    cfg: SchedulerConfig,
    tok: &Tokenizer,
    stop_tokens: &[u32],
    texts: &[String],
    inputs: &[Vec<u32>],
    sparams: SamplerParams,
) -> Result<()> {
    let Some(draft_path) = &a.draft_model else {
        let mut sched = Scheduler::new(runner, cfg)?;
        let max_draft = crate::nemochonk::max_draft(&a.spec, a.draft_max)?;
        if max_draft > 0 {
            sched.enable_speculative(rustico_engine::SpecConfig {
                max_draft,
                force: a.spec_force,
                ..Default::default()
            })?;
        }
        return drive(a, sched, tok, stop_tokens, texts, inputs, sparams);
    };
    let draft_m = rustico_gguf::GgufModel::open(draft_path)
        .with_context(|| format!("opening draft model {}", draft_path.display()))?;
    let n_ctx = cfg.n_ctx;
    let use_cpu =
        a.draft_device == DraftDevice::Cpu || (a.draft_device == DraftDevice::Auto && a.cpu);

    macro_rules! launch_draft {
        ($draft:expr) => {{
            let pair =
                rustico_engine::DraftSpecRunner::new(runner, $draft).map_err(anyhow::Error::msg)?;
            let mut sched = Scheduler::new(pair, cfg)?;
            sched.enable_speculative(rustico_engine::SpecConfig {
                max_draft: a.draft_max.max(1),
                mtp: true,
                force: a.spec_force,
                ..Default::default()
            })?;
            return drive(a, sched, tok, stop_tokens, texts, inputs, sparams);
        }};
    }

    if !use_cpu {
        #[cfg(feature = "sycl")]
        if let Some(idx) = a.sycl {
            let d = crate::universal::UniversalRunner::load(
                rustico_sycl::SyclBackend::new(idx)?,
                &draft_m,
                n_ctx,
            )?;
            launch_draft!(d);
        }
        #[cfg(feature = "vulkan")]
        if let Some(idx) = a.vulkan {
            let d = crate::universal::UniversalRunner::load(
                rustico_vulkan::VulkanBackend::new(idx)?,
                &draft_m,
                n_ctx,
            )?;
            launch_draft!(d);
        }
        #[cfg(feature = "cuda")]
        if !a.cpu && a.sycl.is_none() && a.vulkan.is_none() {
            let d = crate::universal::UniversalRunner::load(
                rustico_cuda::CudaBackend::new(0, a.gpu.vram_bytes()? as usize)?,
                &draft_m,
                n_ctx,
            )?;
            launch_draft!(d);
        }
    }
    if crate::minicpm::is_minicpm(draft_path) {
        let d = crate::minicpm::Runner::load(&draft_m, n_ctx, a.threads)?;
        launch_draft!(d);
    } else {
        let d = crate::universal::UniversalRunner::load(CpuBackend::new(), &draft_m, n_ctx)?;
        launch_draft!(d);
    }
}

#[cfg(feature = "sycl")]
fn run_sycl_inkling2(
    a: &Args,
    m: &rustico_gguf::GgufModel,
    device_idx: usize,
    t_load: Instant,
) -> Result<()> {
    let Prompts {
        tok,
        texts,
        inputs,
        sparams,
    } = prepare(a, m)?;
    let n_slots = a.gpu.parallel.max(1);
    let mut runner = crate::universal::SyclInklingRunner::load(device_idx, m, a.gpu.slot_ctx())?;
    let (nl, ne) = runner.layer_dims();
    if let Some(cv) = a.steering.load(nl, ne)? {
        runner.set_control_vector(&cv)?;
    }
    let n_ctx = runner.n_ctx;
    let dev = runner.device_name.clone();
    let cfg = SchedulerConfig {
        n_slots,
        n_ctx,
        prefill_chunk: crate::universal::MAX_CHUNK,
        idle_chunk: 0,
        prompt_checkpoints: false,
        max_queue: 0,
    };
    let stop_tokens: Vec<u32> = (0..tok.n_vocab() as u32)
        .filter(|&t| tok.is_eog(t))
        .collect();
    eprintln!(
        "loaded in {:.1} s on {dev}; {} prompt(s), {} prompt tokens; {n_slots} slot(s) of {n_ctx} \
         positions; seed {}",
        t_load.elapsed().as_secs_f64(),
        inputs.len(),
        inputs.iter().map(Vec::len).sum::<usize>(),
        sparams.seed
    );
    drive_with_optional_draft(a, runner, cfg, &tok, &stop_tokens, &texts, &inputs, sparams)
}

#[cfg(any(feature = "cuda", feature = "sycl", feature = "vulkan"))]
fn run_nemochonk(a: &Args, t_load: Instant, threads: usize) -> Result<()> {
    crate::nemochonk::refuse(&[(a.cpu, "--cpu")])?;
    if let Some(idx) = a.vulkan {
        #[cfg(feature = "vulkan")]
        {
            let dev = rustico_vulkan::nemochonk::VulkanNemo::new(idx)?;
            let memory = crate::gpu::device_memory(false, Some(idx), None);
            return run_nemochonk_on(a, t_load, threads, dev, memory, "vulkan");
        }
        #[cfg(not(feature = "vulkan"))]
        bail!("built without the `vulkan` feature (device {idx})");
    }
    if let Some(idx) = a.sycl {
        #[cfg(feature = "sycl")]
        {
            let dev = rustico_sycl::SyclDevice::new(idx)?;
            let memory = crate::gpu::device_memory(false, None, Some(idx));
            return run_nemochonk_on(a, t_load, threads, dev, memory, "sycl");
        }
        #[cfg(not(feature = "sycl"))]
        bail!("built without the `sycl` feature (device {idx})");
    }
    #[cfg(feature = "cuda")]
    {
        let dev = rustico_cuda::nemochonk::CudaNemo::new(0)?;
        let memory = crate::gpu::device_memory(false, None, None);
        run_nemochonk_on(a, t_load, threads, dev, memory, "cuda")
    }
    #[cfg(not(feature = "cuda"))]
    bail!("built without CUDA: add --sycl N or --vulkan N")
}

#[cfg(any(feature = "cuda", feature = "sycl", feature = "vulkan"))]
fn run_nemochonk_on<D: rustico_nemochonk::NemoDevice>(
    a: &Args,
    t_load: Instant,
    threads: usize,
    dev: D,
    memory: Option<(u64, u64)>,
    backend: &str,
) -> Result<()> {
    let m = if a.splits.is_empty() {
        rustico_gguf::GgufModel::open(&a.model)
    } else {
        let mut all = vec![a.model.clone()];
        all.extend_from_slice(&a.splits);
        rustico_gguf::GgufModel::open_files(&all)
    }
    .with_context(|| format!("opening {}", a.model.display()))?;
    let Prompts {
        tok,
        texts,
        inputs,
        sparams,
    } = prepare(a, &m)?;
    let n_slots = a.gpu.parallel.max(1);
    let cfg = SchedulerConfig {
        n_slots,
        n_ctx: a.gpu.slot_ctx(),
        prefill_chunk: crate::nemochonk::MAX_CHUNK,
        idle_chunk: 0,
        prompt_checkpoints: false,
        max_queue: 0,
    };
    let max_draft = crate::nemochonk::max_draft(&a.spec, a.draft_max)?;
    let mut runner = crate::nemochonk::load(
        &m,
        &crate::nemochonk::LoadOptions {
            memory,
            vram_budget: rustico_moe::parse_budget(&a.gpu.vram_budget)?,
            ram_budget: a.gpu.ram_bytes()?,
            ctx: cfg.n_ctx,
            n_seq: n_slots,
            chunk: cfg.prefill_chunk,
            threads,
            max_draft,
            usage: Some(crate::nemochonk::usage_path(&a.model)),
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
    let mut sched = Scheduler::new(runner, cfg)?;
    if max_draft > 0 {
        let use_mtp = a.spec.iter().any(|s| s == "mtp");
        sched.enable_speculative(rustico_engine::SpecConfig {
            max_draft,
            mtp: use_mtp,
            force: a.spec_force,
            ..Default::default()
        })?;
    }
    let stop_tokens: Vec<u32> = (0..tok.n_vocab() as u32)
        .filter(|&t| tok.is_eog(t))
        .collect();
    eprintln!(
        "loaded in {:.1} s on {backend}; {} prompt(s), {} prompt tokens; {n_slots} slot(s) of {} \
         positions; seed {}",
        t_load.elapsed().as_secs_f64(),
        inputs.len(),
        inputs.iter().map(Vec::len).sum::<usize>(),
        cfg.n_ctx,
        sparams.seed
    );
    drive(a, sched, &tok, &stop_tokens, &texts, &inputs, sparams)
}

fn run_deepseek41(a: &Args, t_load: Instant) -> Result<()> {
    let m = if a.splits.is_empty() {
        rustico_gguf::GgufModel::open(&a.model)
    } else {
        let mut all = vec![a.model.clone()];
        all.extend_from_slice(&a.splits);
        rustico_gguf::GgufModel::open_files(&all)
    }
    .with_context(|| format!("opening {}", a.model.display()))?;
    let ple_file = match &a.ple {
        Some(p) => Some(
            rustico_gguf::GgufFile::open(p)
                .with_context(|| format!("opening --ple {}", p.display()))?,
        ),
        None => None,
    };
    if a.cpu {
        return run_deepseek41_on(
            a,
            &m,
            ple_file.as_ref(),
            CpuBackend::new(),
            None,
            "cpu",
            t_load,
        );
    }
    let budget = rustico_moe::parse_budget(&a.gpu.vram_budget)?;
    if let Some(idx) = a.vulkan {
        #[cfg(feature = "vulkan")]
        {
            let lim =
                crate::gpu::device_limit(budget, crate::gpu::device_memory(false, Some(idx), None));
            let dev = rustico_vulkan::VulkanBackend::new(idx)?;
            return run_deepseek41_on(a, &m, ple_file.as_ref(), dev, lim, "vulkan", t_load);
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
            return run_deepseek41_on(a, &m, ple_file.as_ref(), dev, lim, "sycl", t_load);
        }
        #[cfg(not(feature = "sycl"))]
        bail!("built without the `sycl` feature (device {idx})");
    }
    #[cfg(feature = "cuda")]
    {
        let lim = crate::gpu::device_limit(budget, crate::gpu::device_memory(false, None, None));
        let opts = rustico_cuda::CudaOptions::new(lim.unwrap_or(usize::MAX as u64) as usize);
        let dev = rustico_cuda::CudaBackend::with_options(0, opts)?;
        run_deepseek41_on(a, &m, ple_file.as_ref(), dev, lim, "cuda", t_load)
    }
    #[cfg(not(feature = "cuda"))]
    bail!("built without CUDA: use --cpu, --sycl N or --vulkan N")
}

fn run_deepseek41_on<B: Backend>(
    a: &Args,
    m: &rustico_gguf::GgufModel,
    ple_file: Option<&rustico_gguf::GgufFile>,
    dev: B,
    vram_budget: Option<u64>,
    backend_label: &str,
    t_load: Instant,
) -> Result<()> {
    let Prompts {
        tok,
        texts,
        inputs,
        sparams,
    } = prepare(a, m)?;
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
    let cfg = SchedulerConfig {
        n_slots,
        n_ctx,
        prefill_chunk: crate::deepseek41::MAX_CHUNK,
        idle_chunk: 0,
        prompt_checkpoints: false,
        max_queue: 0,
    };
    let sched = Scheduler::new(runner, cfg)?;
    let stop_tokens: Vec<u32> = (0..tok.n_vocab() as u32)
        .filter(|&t| tok.is_eog(t))
        .collect();
    eprintln!(
        "loaded in {:.1} s on {backend_label}; {} prompt(s), {} prompt tokens; {n_slots} slot(s) \
         of {n_ctx} positions; seed {}",
        t_load.elapsed().as_secs_f64(),
        inputs.len(),
        inputs.iter().map(Vec::len).sum::<usize>(),
        sparams.seed
    );
    drive(a, sched, &tok, &stop_tokens, &texts, &inputs, sparams)
}

/// Text from token bytes, released once they form complete UTF-8 characters and also
/// accumulated in `text`.
#[derive(Default)]
struct Utf8Stream {
    pending: Vec<u8>,
    text: String,
}

impl Utf8Stream {
    fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(s) => s.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => self.pending.len(), // invalid bytes: flush them lossily
        };
        let s = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
        self.pending.drain(..valid);
        self.text.push_str(&s);
        s
    }

    fn finish(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

//! `rustico run`: one-shot generation on the production graph: on the GPU with the hybrid MoE
//! (placement from `rustico_moe::plan` under `--vram-budget`), or on the CPU reference backend
//! (`--cpu`).

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rustico_backend::Backend;
use rustico_cpu::CpuBackend;
use rustico_engine::{Sampler, SamplerParams, sampler::SEED_RANDOM};
use rustico_model::qwen4exp::{Logits, Model};
use rustico_tokenizer::{ChatTemplate, Tokenizer};

use crate::gpu::GpuArgs;

#[derive(clap::Args)]
pub struct Args {
    /// First (or only) .gguf file of the model.
    #[arg(long)]
    model: PathBuf,
    /// Extra split files with non-standard names.
    #[arg(long = "split", value_name = "FILE")]
    splits: Vec<PathBuf>,
    #[arg(short, long)]
    prompt: String,
    /// Tokens to generate at most.
    #[arg(short = 'n', long, default_value_t = 64)]
    n_predict: usize,
    /// Wrap the prompt as a user message with the model's chat template.
    #[arg(long)]
    chat: bool,
    /// Reasoning effort passed to the chat template (with --chat).
    #[arg(long)]
    reasoning_effort: Option<String>,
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
    /// Threads for the matrix products (default: all).
    #[arg(short, long)]
    threads: Option<usize>,
    /// Print the generated token ids at the end.
    #[arg(long)]
    ids: bool,
    /// Run on the CPU reference backend (slow) instead of the GPU.
    #[arg(long)]
    cpu: bool,
    #[command(flatten)]
    gpu: GpuArgs,
}

/// Prompt tokens per forward pass.
const PROMPT_BATCH: usize = 32;

pub fn run(a: &Args) -> Result<()> {
    let threads = match a.threads {
        Some(n) => n,
        None => std::thread::available_parallelism()?.get(),
    };
    rustico_cpu::reference::set_threads(threads);

    let t_load = Instant::now();
    let (m, cfg) = crate::load::open(&a.model, &a.splits)?;
    if a.cpu {
        let model = Model::load(CpuBackend::new(), &m, &cfg)?;
        return generate(a, &m, &model, t_load);
    }
    #[cfg(feature = "cuda")]
    {
        let (model, _plan) = crate::gpu::load(&a.gpu, &m, &cfg)?;
        let r = generate(a, &m, &model, t_load);
        crate::gpu::finish(&a.gpu, &model, &m)?;
        r
    }
    #[cfg(not(feature = "cuda"))]
    bail!("built without CUDA: use --cpu")
}

fn generate<B: Backend>(
    a: &Args,
    m: &rustico_gguf::GgufModel,
    model: &Model<'_, B>,
    t_load: Instant,
) -> Result<()>
where
    B::Error: std::error::Error + Send + Sync + 'static,
{
    let tok = Tokenizer::from_gguf(m.header())?;
    let prompt = if a.chat {
        let ct =
            ChatTemplate::from_gguf(m.header(), &tok)?.context("model has no chat template")?;
        let mut vars = serde_json::json!({
            "messages": [{"role": "user", "content": a.prompt}],
            "add_generation_prompt": true,
        });
        if let Some(e) = &a.reasoning_effort {
            vars["reasoning_effort"] = e.as_str().into();
        }
        ct.render(&vars)?
    } else {
        a.prompt.clone()
    };
    let input = tok.encode(&prompt, true, a.chat);
    if input.is_empty() {
        bail!("empty prompt");
    }
    let sparams = SamplerParams {
        temperature: a.temp,
        top_k: a.top_k,
        top_p: a.top_p,
        min_p: a.min_p,
        seed: a.seed,
        ..SamplerParams::default()
    };
    let mut sampler = Sampler::new(sparams);
    eprintln!(
        "loaded in {:.1} s on {}; {} prompt tokens; seed {}",
        t_load.elapsed().as_secs_f64(),
        model.backend().name(),
        input.len(),
        sampler.seed()
    );

    let mut state = model.new_state()?;
    let mut ws = model.workspace(PROMPT_BATCH)?;
    let mut logits = vec![0.0; model.dims.n_vocab];

    let mut out = std::io::stdout().lock();
    write!(out, "{prompt}")?;
    out.flush()?;

    let t_pp = Instant::now();
    let batches = input.chunks(PROMPT_BATCH);
    let n_batches = batches.len();
    for (i, batch) in batches.enumerate() {
        if i + 1 == n_batches {
            model.forward(&mut state, &mut ws, batch, Logits::Last, &mut logits)?;
        } else {
            model.forward(&mut state, &mut ws, batch, Logits::None, &mut [])?;
        }
    }
    let pp = t_pp.elapsed().as_secs_f64();

    // Text is printed once its bytes form complete UTF-8 characters.
    let mut pending: Vec<u8> = Vec::new();
    let mut generated = Vec::new();
    let t_tg = Instant::now();
    let mut stop = "length";
    while generated.len() < a.n_predict {
        let next = sampler.sample(&logits);
        generated.push(next);
        if tok.is_eog(next) {
            stop = "end of generation";
            break;
        }
        pending.extend(tok.token_bytes(next, false));
        let valid = match std::str::from_utf8(&pending) {
            Ok(s) => s.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => pending.len(), // invalid bytes: flush them lossily
        };
        if valid > 0 {
            write!(out, "{}", String::from_utf8_lossy(&pending[..valid]))?;
            out.flush()?;
            pending.drain(..valid);
        }
        if generated.len() < a.n_predict {
            model.forward(&mut state, &mut ws, &[next], Logits::Last, &mut logits)?;
        }
    }
    if !pending.is_empty() {
        write!(out, "{}", String::from_utf8_lossy(&pending))?;
    }
    writeln!(out)?;
    let tg = t_tg.elapsed().as_secs_f64();

    if a.ids {
        let s: Vec<String> = generated.iter().map(u32::to_string).collect();
        eprintln!("ids: {}", s.join(" "));
    }
    eprintln!(
        "prompt: {} tokens in {pp:.1} s ({:.2} tok/s); generation: {} tokens in {tg:.1} s ({:.2} tok/s); stop: {stop}",
        input.len(),
        input.len() as f64 / pp,
        generated.len(),
        generated.len() as f64 / tg,
    );
    Ok(())
}

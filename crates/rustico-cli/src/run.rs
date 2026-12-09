//! `rustico run`: one-shot generation on the CPU reference graph.

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rustico_cpu::reference::model::Model;
use rustico_engine::{Sampler, SamplerParams, sampler::SEED_RANDOM};
use rustico_gguf::GgufModel;
use rustico_model::ModelConfig;
use rustico_tokenizer::{ChatTemplate, Tokenizer};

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
}

pub fn run(a: &Args) -> Result<()> {
    let threads = match a.threads {
        Some(n) => n,
        None => std::thread::available_parallelism()?.get(),
    };
    rustico_cpu::reference::set_threads(threads);

    let t_load = Instant::now();
    let m = if a.splits.is_empty() {
        GgufModel::open(&a.model)
    } else {
        let mut all = vec![a.model.clone()];
        all.extend_from_slice(&a.splits);
        GgufModel::open_files(&all)
    }
    .with_context(|| format!("opening {}", a.model.display()))?;
    let cfg = ModelConfig::from_header(m.header())?;
    cfg.validate_tensors(&m)?;
    let tok = Tokenizer::from_gguf(m.header())?;
    let model = Model::from_model(&m, &cfg)?;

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
        "loaded in {:.1} s; {} prompt tokens; {threads} threads; seed {}",
        t_load.elapsed().as_secs_f64(),
        input.len(),
        sampler.seed()
    );

    let d = &model.dims;
    let mut state = model.new_state();
    let mut h = vec![0.0; d.hc.width()];
    let mut norm = vec![0.0; d.n_embd];
    let mut logits = vec![0.0; d.n_vocab];

    let mut out = std::io::stdout().lock();
    write!(out, "{prompt}")?;
    out.flush()?;

    let t_pp = Instant::now();
    for &t in &input {
        model.forward_token(&mut state, t, &mut h, &mut norm, |_, _| {})?;
    }
    let pp = t_pp.elapsed().as_secs_f64();

    // Text is printed once its bytes form complete UTF-8 characters.
    let mut pending: Vec<u8> = Vec::new();
    let mut generated = Vec::new();
    let t_tg = Instant::now();
    let mut stop = "length";
    while generated.len() < a.n_predict {
        model.logits(&norm, &mut logits)?;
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
            model.forward_token(&mut state, next, &mut h, &mut norm, |_, _| {})?;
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

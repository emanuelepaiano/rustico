//! `rustico perplexity`: llama-perplexity's method on the production graph on the CPU, with the f32
//! reference or (`--fast`) with the backend of `--cpu`.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Result, bail};
use rustico_backend::Backend;
use rustico_cpu::{CpuBackend, FastCpuBackend};
use rustico_engine::perplexity::{Nll, n_chunks, scored_positions};
use rustico_model::qwen4exp::{Logits, Model};
use rustico_tokenizer::Tokenizer;

#[derive(clap::Args)]
pub struct Args {
    /// First (or only) .gguf file of the model.
    #[arg(long)]
    model: PathBuf,
    /// Extra split files with non-standard names.
    #[arg(long = "split", value_name = "FILE")]
    splits: Vec<PathBuf>,
    /// Text file (e.g. wikitext-2 `wiki.test.raw`).
    #[arg(short, long)]
    file: PathBuf,
    /// Tokens per chunk; the second half of each chunk is scored.
    #[arg(short = 'c', long, default_value_t = 512)]
    ctx: usize,
    /// Chunks to evaluate (default: all).
    #[arg(long)]
    chunks: Option<usize>,
    /// Threads in total (default: all); chunks run side by side and share them.
    #[arg(short, long)]
    threads: Option<usize>,
    /// Use the kernels of `--cpu` instead of the f32 reference: far faster, with the activations
    /// rounded to 8 bits as at run time.
    #[arg(long)]
    fast: bool,
}

pub fn run(a: &Args) -> Result<()> {
    if a.ctx < 4 {
        bail!("--ctx must be at least 4");
    }
    let (m, cfg) = crate::load::open(&a.model, &a.splits)?;
    let tok = Tokenizer::from_gguf(m.header())?;
    if a.fast {
        let model = Model::load(FastCpuBackend::new(a.threads), &m, &cfg)?;
        let one = |chunks: &[&[u32]]| {
            chunks
                .iter()
                .map(|c| chunk_nll(&model, &tok, c, BATCH_FAST))
                .collect()
        };
        return score(a, &tok, 1, &one);
    }
    let model = Model::load(CpuBackend::new(), &m, &cfg)?;
    // Chunks are independent: run them side by side (up to one per thread), each splitting its
    // large matrix products over its share of the threads.
    let threads = match a.threads {
        Some(n) => n,
        None => std::thread::available_parallelism()?.get(),
    };
    score(a, &tok, threads, &|chunks| {
        rustico_cpu::reference::set_threads((threads / chunks.len()).max(1));
        std::thread::scope(|sc| {
            let hs: Vec<_> = chunks
                .iter()
                .map(|c| sc.spawn(|| chunk_nll(&model, &tok, c, BATCH)))
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        })
    })
}

/// The scores of some chunks, in order.
type Runner<'a> = dyn Fn(&[&[u32]]) -> Vec<Result<Nll>> + 'a;

/// Scores the file, `parallel` chunks per call of `run`.
fn score(a: &Args, tok: &Tokenizer, parallel: usize, run: &Runner<'_>) -> Result<()> {
    let text = std::fs::read_to_string(&a.file)?;
    let tokens = tok.encode(&text, true, false);
    let n_chunk = n_chunks(tokens.len(), a.ctx, a.chunks);
    if n_chunk == 0 {
        bail!(
            "{} tokens: need at least {} for --ctx {}",
            tokens.len(),
            a.ctx,
            a.ctx
        );
    }
    let parallel = n_chunk.min(parallel);
    eprintln!(
        "{} tokens; {n_chunk} chunks of {} ({} scored each); {parallel} chunks at a time",
        tokens.len(),
        a.ctx,
        scored_positions(a.ctx).len(),
    );

    let t0 = Instant::now();
    let mut per_chunk = vec![Nll::default(); n_chunk];
    for first in (0..n_chunk).step_by(parallel) {
        let last = (first + parallel).min(n_chunk);
        let chunks: Vec<&[u32]> = tokens.chunks(a.ctx).take(last).skip(first).collect();
        let done = run(&chunks);
        for (c, r) in (first..last).zip(done) {
            per_chunk[c] = r?;
        }
        let running: Vec<String> = (first..last)
            .map(|c| {
                let mut t = Nll::default();
                per_chunk[..=c].iter().for_each(|n| t.merge(n));
                format!("[{}]{:.4}", c + 1, t.ppl())
            })
            .collect();
        eprintln!(
            "{}  ({:.0} s)",
            running.join(","),
            t0.elapsed().as_secs_f64()
        );
    }
    let mut total = Nll::default();
    per_chunk.iter().for_each(|n| total.merge(n));
    println!(
        "Final estimate: PPL = {:.4} +/- {:.5}  ({} tokens scored, {:.0} s)",
        total.ppl(),
        total.ppl_err(),
        total.count,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Tokens per forward pass (each chunk running side by side has its own workspace).
const BATCH: usize = 16;
/// The same with `--fast`: one chunk at a time, and a batch reads each weight once.
const BATCH_FAST: usize = 64;

/// One chunk from an empty state; BOS replaces its first token when the model adds one.
fn chunk_nll<B: Backend>(
    model: &Model<'_, B>,
    tok: &Tokenizer,
    chunk: &[u32],
    size: usize,
) -> Result<Nll> {
    let nv = model.dims.n_vocab;
    let mut st = model.new_state()?;
    let mut ws = model.workspace(size)?;
    let mut logits = vec![0.0f32; size * nv];
    let scored = scored_positions(chunk.len());
    let mut input = chunk.to_vec();
    if let (true, Some(bos)) = (tok.add_bos, tok.bos) {
        input[0] = bos;
    }
    let mut nll = Nll::default();
    for (b, batch) in input.chunks(size).enumerate() {
        let first = b * size;
        let range = first..first + batch.len();
        if scored.start >= range.end || scored.end <= range.start {
            model.forward(&mut st, &mut ws, batch, Logits::None, &mut [])?;
            continue;
        }
        let out = &mut logits[..batch.len() * nv];
        model.forward(&mut st, &mut ws, batch, Logits::All, out)?;
        for p in range.filter(|p| scored.contains(p)) {
            nll.add(&out[(p - first) * nv..(p - first + 1) * nv], chunk[p + 1]);
        }
    }
    Ok(nll)
}

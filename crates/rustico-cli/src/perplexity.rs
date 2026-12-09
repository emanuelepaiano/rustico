//! `rustico perplexity`: llama-perplexity's method on the production graph (`CpuBackend` for now).

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Result, bail};
use rustico_cpu::CpuBackend;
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
}

pub fn run(a: &Args) -> Result<()> {
    if a.ctx < 4 {
        bail!("--ctx must be at least 4");
    }
    let (m, cfg) = crate::load::open(&a.model, &a.splits)?;
    let tok = Tokenizer::from_gguf(m.header())?;
    let model = Model::load(CpuBackend::new(), &m, &cfg)?;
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
    let threads = match a.threads {
        Some(n) => n,
        None => std::thread::available_parallelism()?.get(),
    };
    // Chunks are independent: run them side by side (up to one per thread), each splitting its
    // large matrix products over its share of the threads.
    let parallel = n_chunk.min(threads);
    rustico_cpu::reference::set_threads((threads / parallel).max(1));
    eprintln!(
        "{} tokens; {n_chunk} chunks of {} ({} scored each); {parallel} chunks at a time, {} threads each",
        tokens.len(),
        a.ctx,
        scored_positions(a.ctx).len(),
        rustico_cpu::reference::threads()
    );

    let t0 = Instant::now();
    let mut per_chunk = vec![Nll::default(); n_chunk];
    for first in (0..n_chunk).step_by(parallel) {
        let last = (first + parallel).min(n_chunk);
        let done: Vec<Result<Nll>> = std::thread::scope(|sc| {
            let hs: Vec<_> = (first..last)
                .map(|c| {
                    let (model, tok, tokens) = (&model, &tok, &tokens);
                    sc.spawn(move || chunk_nll(model, tok, &tokens[c * a.ctx..(c + 1) * a.ctx]))
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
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

/// One chunk from an empty state; BOS replaces its first token when the model adds one.
fn chunk_nll(model: &Model<CpuBackend>, tok: &Tokenizer, chunk: &[u32]) -> Result<Nll> {
    let nv = model.dims.n_vocab;
    let mut st = model.new_state()?;
    let mut ws = model.workspace(BATCH)?;
    let mut logits = vec![0.0f32; BATCH * nv];
    let scored = scored_positions(chunk.len());
    let mut input = chunk.to_vec();
    if let (true, Some(bos)) = (tok.add_bos, tok.bos) {
        input[0] = bos;
    }
    let mut nll = Nll::default();
    for (b, batch) in input.chunks(BATCH).enumerate() {
        let first = b * BATCH;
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

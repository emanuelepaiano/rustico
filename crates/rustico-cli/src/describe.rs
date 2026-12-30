//! `rustico describe`: one image and a prompt through the vision tower and the model (M15). The
//! tower runs on the CPU reference encoder; its embeddings replace the image placeholder tokens
//! of the prompt, with the Qwen3-VL mRoPE positions. Greedy decoding.

use std::path::PathBuf;
#[cfg(any(feature = "cuda", feature = "sycl"))]
use std::sync::Arc;
#[cfg(any(feature = "cuda", feature = "sycl"))]
use std::time::Instant;

#[cfg(any(feature = "cuda", feature = "sycl"))]
use anyhow::Context;
use anyhow::{Result, bail};
#[cfg(feature = "cuda")]
use rustico_engine::ModelRunner;
#[cfg(any(feature = "cuda", feature = "sycl"))]
use rustico_engine::scheduler::Forward;
#[cfg(any(feature = "cuda", feature = "sycl"))]
use rustico_model::qwen4exp::Media;
#[cfg(any(feature = "cuda", feature = "sycl"))]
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
    /// The multimodal projector (`mmproj-*.gguf`).
    #[arg(long)]
    mmproj: PathBuf,
    /// PNG or JPEG file.
    #[arg(long)]
    image: PathBuf,
    /// Question about the image.
    #[arg(short, long, default_value = "Describe this image.")]
    prompt: String,
    /// Tokens to generate at most.
    #[arg(short = 'n', long, default_value_t = 128)]
    n_predict: usize,
    /// Run on SYCL device N (e.g. `--sycl 0` for Intel Arc Pro B60).
    #[arg(long, value_name = "N")]
    sycl: Option<usize>,
    /// Optional reasoning effort for models that support it (e.g. Inkling 2: none, low, medium, high).
    #[arg(long)]
    effort: Option<String>,
    #[command(flatten)]
    gpu: GpuArgs,
}

/// Prompt tokens per forward pass.
#[cfg(any(feature = "cuda", feature = "sycl"))]
const BATCH: usize = 32;

#[cfg(not(any(feature = "cuda", feature = "sycl")))]
pub fn run(_: &Args) -> Result<()> {
    bail!("rustico describe needs a CUDA or SYCL build")
}

#[cfg(any(feature = "cuda", feature = "sycl"))]
pub fn run(a: &Args) -> Result<()> {
    #[cfg(feature = "sycl")]
    if let Some(sycl_idx) = a.sycl {
        let m = if a.splits.is_empty() {
            rustico_gguf::GgufModel::open(&a.model)
        } else {
            let mut all = vec![a.model.clone()];
            all.extend_from_slice(&a.splits);
            rustico_gguf::GgufModel::open_files(&all)
        }?;
        if !rustico_sycl::is_stub()
            && rustico_model::Arch::from_header(m.header())
                .is_some_and(rustico_model::Arch::is_inkling2)
        {
            return run_sycl_inkling2(a, &m, sycl_idx);
        }
    }
    #[cfg(not(feature = "cuda"))]
    bail!("this model requires CUDA or SYCL Inkling 2 (--sycl N)");
    #[cfg(feature = "cuda")]
    run_cuda_qwen4(a)
}

#[cfg(feature = "sycl")]
fn run_sycl_inkling2(a: &Args, m: &rustico_gguf::GgufModel, sycl_idx: usize) -> Result<()> {
    let t0 = Instant::now();
    // 1. Encode image on SYCL GPU (falls back to CPU if needed).
    let tower = crate::vision::ImageTower::load(&a.mmproj, false, Some(sycl_idx), 0)?;
    let enc = tower.encode(&std::fs::read(&a.image).context("read image")?)?;
    let (gh, gw, embeds) = (enc.gh, enc.gw, enc.embeds);
    eprintln!(
        "image → {gw}×{gh} = {} tokens, on the {} (encoded in {:.2} s)",
        gw * gh,
        if tower.on_gpu() { "GPU" } else { "CPU" },
        t0.elapsed().as_secs_f32()
    );
    drop(tower);

    // 2. Load Inkling 2 on SYCL and render multimodal prompt.
    let mut runner = crate::universal::SyclInklingRunner::load(sycl_idx, m, a.gpu.slot_ctx())?;
    let tok = Tokenizer::from_gguf(m.header())?;
    let ct = ChatTemplate::from_gguf(m.header(), &tok)?.context("model has no chat template")?;
    let mut vars = serde_json::json!({
        "messages": [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": a.prompt},
        ]}],
        "add_generation_prompt": true,
    });
    if let Some(eff) = &a.effort {
        vars["reasoning_effort"] = serde_json::Value::String(eff.clone());
    }
    let text = ct.render(&vars)?;
    let pad = tok
        .token_id("<|unused_200054|>")
        .or_else(|| tok.token_id("<|image_pad|>"))
        .context("no image placeholder token in tokenizer")?;
    let mut tokens = Vec::new();
    let mut start = None;
    for t in tok.encode(&text, true, true) {
        if t == pad {
            if start.is_some() {
                bail!("one image per prompt");
            }
            start = Some(tokens.len());
            tokens.extend(std::iter::repeat_n(pad, gw * gh));
        } else {
            tokens.push(t);
        }
    }
    let start = start.context("the chat template wrote no image placeholder")?;
    eprintln!("prompt: {} tokens (image at {start})", tokens.len());

    // 3. Prefill with image embeddings, then greedy decode.
    let mut st = runner.new_state()?;
    runner.attach_media(
        &mut st,
        &[Media {
            hash: 0,
            start,
            gh,
            gw,
            embeds: Arc::new(embeds),
        }],
    )?;
    let mut logits = vec![0f32; runner.n_vocab()];
    let t1 = Instant::now();
    let chunks: Vec<&[u32]> = tokens.chunks(BATCH).collect();
    for (i, c) in chunks.iter().enumerate() {
        let last = i + 1 == chunks.len();
        runner.forward(&mut st, c, last.then_some(&mut logits[..]))?;
    }
    eprintln!(
        "prefill {:.2} s ({:.1} tok/s)",
        t1.elapsed().as_secs_f32(),
        tokens.len() as f32 / t1.elapsed().as_secs_f32().max(1e-6)
    );
    let argmax = |l: &[f32]| {
        l.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i as u32)
    };
    let mut bytes = Vec::new();
    let t2 = Instant::now();
    let mut n = 0;
    for _ in 0..a.n_predict {
        let t = argmax(&logits);
        if tok.is_eog(t) {
            break;
        }
        bytes.extend(tok.token_bytes(t, false));
        n += 1;
        runner.forward(&mut st, &[t], Some(&mut logits[..]))?;
    }
    println!("{}", String::from_utf8_lossy(&bytes));
    eprintln!(
        "{n} tokens in {:.2} s ({:.1} tok/s)",
        t2.elapsed().as_secs_f32(),
        n as f32 / t2.elapsed().as_secs_f32().max(1e-6)
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn run_cuda_qwen4(a: &Args) -> Result<()> {
    let t0 = Instant::now();
    // 1. The image through the tower.
    let tower = crate::vision::ImageTower::load(&a.mmproj, true, None, 0)?;
    let enc = tower.encode(&std::fs::read(&a.image).context("read image")?)?;
    let (gh, gw, embeds) = (enc.gh, enc.gw, enc.embeds);
    eprintln!(
        "image → {gw}×{gh} = {} tokens, on the {}",
        gw * gh,
        if tower.on_gpu() { "GPU" } else { "CPU" }
    );
    drop(tower);
    eprintln!("encoded in {:.1} s", t0.elapsed().as_secs_f32());

    // 2. The model and the prompt.
    let (m, cfg) = crate::load::open(&a.model, &a.splits)?;
    let (model, _plan) = crate::gpu::load(&a.gpu, &m, &cfg, BATCH)?;
    let tok = Tokenizer::from_gguf(m.header())?;
    let ct = ChatTemplate::from_gguf(m.header(), &tok)?.context("model has no chat template")?;
    let vars = serde_json::json!({
        "messages": [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": a.prompt},
        ]}],
        "add_generation_prompt": true,
    });
    let text = ct.render(&vars)?;
    let pad = tok
        .token_id("<|image_pad|>")
        .context("no <|image_pad|> token")?;
    let mut tokens = Vec::new();
    let mut start = None;
    for t in tok.encode(&text, true, true) {
        if t == pad {
            if start.is_some() {
                bail!("one image per prompt");
            }
            start = Some(tokens.len());
            tokens.extend(std::iter::repeat_n(pad, gw * gh));
        } else {
            tokens.push(t);
        }
    }
    let start = start.context("the chat template wrote no image placeholder")?;
    eprintln!("prompt: {} tokens (image at {start})", tokens.len());

    // 3. Prefill with the image, then greedy decoding.
    let mut runner = ModelRunner::new(&model, BATCH)?;
    let mut st = runner.new_state()?;
    st.push_media(Media {
        hash: 0,
        start,
        gh,
        gw,
        embeds: Arc::new(embeds),
    })
    .map_err(anyhow::Error::msg)?;
    let n_vocab = model.dims.n_vocab;
    let mut logits = vec![0f32; n_vocab];
    let t1 = Instant::now();
    let chunks: Vec<&[u32]> = tokens.chunks(BATCH).collect();
    for (i, c) in chunks.iter().enumerate() {
        let last = i + 1 == chunks.len();
        runner.forward(&mut st, c, last.then_some(&mut logits[..]))?;
    }
    eprintln!("prefill {:.1} s", t1.elapsed().as_secs_f32());
    let argmax = |l: &[f32]| {
        l.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i as u32)
    };
    let mut bytes = Vec::new();
    let t2 = Instant::now();
    let mut n = 0;
    for _ in 0..a.n_predict {
        let t = argmax(&logits);
        if tok.is_eog(t) {
            break;
        }
        bytes.extend(tok.token_bytes(t, false));
        n += 1;
        runner.forward(&mut st, &[t], Some(&mut logits[..]))?;
    }
    println!("{}", String::from_utf8_lossy(&bytes));
    eprintln!(
        "{n} tokens in {:.1} s ({:.1} tok/s)",
        t2.elapsed().as_secs_f32(),
        n as f32 / t2.elapsed().as_secs_f32().max(1e-6)
    );
    crate::gpu::finish(&a.gpu, &model, &m)?;
    Ok(())
}
